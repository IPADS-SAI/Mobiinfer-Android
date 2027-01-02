#include "core/page_cache_reclaim.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#ifdef __linux__
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "core/util.h"
#include "core/weight_prefetch_common.h"

namespace sd {
    namespace {
        constexpr uint64_t kDefaultChunkKiB   = 16384;
        constexpr uint64_t kMinChunkBytes     = 64ULL * 1024ULL;
        constexpr uint64_t kMaxChunkBytes     = 256ULL * 1024ULL * 1024ULL;
        constexpr uint64_t kDefaultSleepEvery = 16;
        constexpr uint64_t kReclaimSleepUs    = 200;

        uint64_t page_bytes() {
#ifdef __linux__
            long page = sysconf(_SC_PAGESIZE);
            return page > 0 ? static_cast<uint64_t>(page) : 4096ULL;
#else
            return 4096ULL;
#endif
        }

        struct ReclaimConfig {
            bool async          = true;
            bool use_madvise    = true;
            bool use_fadvise    = true;
            uint64_t chunk_bytes = kMinChunkBytes;
            uint64_t max_bytes   = 0;
            uint64_t sleep_every = kDefaultSleepEvery;
        };

        ReclaimConfig read_config() {
            ReclaimConfig cfg;
            cfg.async = prefetch::env_flag("SD_PAGE_CACHE_RECLAIM_ASYNC", true);
            cfg.use_madvise = prefetch::env_flag("SD_PAGE_CACHE_RECLAIM_MADVISE", true);
            cfg.use_fadvise = prefetch::env_flag("SD_PAGE_CACHE_RECLAIM_FADVISE", true);
            const uint64_t chunk_kb = prefetch::env_u64("SD_PAGE_CACHE_RECLAIM_CHUNK_KB", kDefaultChunkKiB);
            uint64_t chunk          = chunk_kb * 1024ULL;
            chunk                   = std::max(chunk, kMinChunkBytes);
            chunk                   = std::min(chunk, kMaxChunkBytes);
            chunk &= ~(page_bytes() - 1);
            cfg.chunk_bytes = chunk > 0 ? chunk : kMinChunkBytes;
            cfg.max_bytes   = prefetch::env_u64("SD_PAGE_CACHE_RECLAIM_MAX_MB", 0) * 1024ULL * 1024ULL;
            cfg.sleep_every = prefetch::env_u64("SD_PAGE_CACHE_RECLAIM_SLEEP_EVERY", kDefaultSleepEvery);
            return cfg;
        }

        std::vector<PageCacheReclaimRange> merge_ranges(std::vector<PageCacheReclaimRange> input) {
            const uint64_t page = page_bytes();
            std::vector<PageCacheReclaimRange> aligned;
            aligned.reserve(input.size());
            for (auto& r : input) {
                if (r.path.empty() || r.length == 0) {
                    continue;
                }
                if (r.offset > UINT64_MAX - r.length ||
                    r.offset + r.length > UINT64_MAX - (page - 1)) {
                    continue;
                }
                // Keep the range for posix_fadvise even when it lies beyond the
                // snapshot mapping; only the madvise pass needs the mapping.
                if (r.mapping_size > 0 && r.offset >= static_cast<uint64_t>(r.mapping_size)) {
                    r.mapping.reset();
                    r.mapping_base     = nullptr;
                    r.mapping_size     = 0;
                    r.mapping_writable = false;
                }
                const uint64_t begin = r.offset & ~(page - 1);
                uint64_t end         = (r.offset + r.length + page - 1) & ~(page - 1);
                if (begin >= end) {
                    continue;
                }
                r.offset = begin;
                r.length = end - begin;
                aligned.push_back(std::move(r));
            }
            std::sort(aligned.begin(), aligned.end(), [](const PageCacheReclaimRange& a, const PageCacheReclaimRange& b) {
                if (a.path != b.path) {
                    return a.path < b.path;
                }
                return a.offset < b.offset;
            });
            std::vector<PageCacheReclaimRange> merged;
            merged.reserve(aligned.size());
            for (auto& r : aligned) {
                const bool mapping_compatible =
                    merged.empty() || merged.back().mapping_base == r.mapping_base ||
                    merged.back().mapping_base == nullptr || r.mapping_base == nullptr;
                if (!merged.empty() && merged.back().path == r.path && mapping_compatible &&
                    r.offset <= merged.back().offset + merged.back().length) {
                    const uint64_t prev_end = merged.back().offset + merged.back().length;
                    const uint64_t end      = r.offset + r.length;
                    if (end > prev_end) {
                        merged.back().length = end - merged.back().offset;
                    }
                    if (merged.back().mapping == nullptr && r.mapping != nullptr) {
                        merged.back().mapping          = std::move(r.mapping);
                        merged.back().mapping_base     = r.mapping_base;
                        merged.back().mapping_size     = r.mapping_size;
                        merged.back().mapping_writable = r.mapping_writable;
                    }
                    continue;
                }
                merged.push_back(std::move(r));
            }
            return merged;
        }

        struct ReclaimLog {
            PageCacheReclaimStats& stats;
            bool async;
            std::atomic<bool>* stop;
            std::chrono::steady_clock::time_point start;
            ~ReclaimLog() {
                if (stats.chunks == 0 && stats.madvise_bytes == 0 && stats.bytes == 0) {
                    return;
                }
                const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                const bool stopped = stop != nullptr && stop->load(std::memory_order_relaxed);
                LOG_INFO("page-cache reclaim finished%s%s: %.2f MB in %.2fs (%zu chunks, madvise %.0f ms, fadvise %.0f ms)",
                         async ? " (async)" : "",
                         stopped ? " (stopped early)" : "",
                         static_cast<double>(std::max(stats.bytes, stats.madvise_bytes)) / (1024.0 * 1024.0),
                         sec,
                         stats.chunks,
                         stats.madvise_ns / 1e6,
                         stats.fadvise_ns / 1e6);
            }
        };

        PageCacheReclaimStats run_reclaim(std::vector<PageCacheReclaimRange> ranges,
                                          const ReclaimConfig& cfg,
                                          std::atomic<bool>* stop) {
            PageCacheReclaimStats stats;
            stats.ranges = ranges.size();
#ifdef __linux__
            const uint64_t page = page_bytes();
            uint64_t processed  = 0;

            for (const auto& r : ranges) {
                if (stop != nullptr && stop->load(std::memory_order_relaxed)) {
                    break;
                }
                if (cfg.max_bytes > 0 && processed >= cfg.max_bytes) {
                    break;
                }
                int flags = O_RDONLY;
#ifdef O_CLOEXEC
                flags |= O_CLOEXEC;
#endif
                const int fd = open(r.path.c_str(), flags);
                if (fd < 0) {
                    continue;
                }
                struct stat st;
                uint64_t end = r.offset + r.length;
                if (fstat(fd, &st) == 0 && st.st_size > 0) {
                    end = std::min(end, static_cast<uint64_t>(st.st_size));
                }
                uint64_t begin = r.offset;
                while (begin < end) {
                    if (stop != nullptr && stop->load(std::memory_order_relaxed)) {
                        close(fd);
                        return stats;
                    }
                    if (cfg.max_bytes > 0 && processed >= cfg.max_bytes) {
                        close(fd);
                        return stats;
                    }
                    uint64_t len = std::min(cfg.chunk_bytes, end - begin);
                    if (cfg.max_bytes > 0) {
                        len = std::min(len, cfg.max_bytes - processed);
                    }
                    if (len == 0) {
                        close(fd);
                        return stats;
                    }
                    if (cfg.use_madvise && r.mapping_base != nullptr && !r.mapping_writable &&
                        r.mapping_size > 0 && begin < static_cast<uint64_t>(r.mapping_size)) {
                        uint64_t mlen = std::min(len, static_cast<uint64_t>(r.mapping_size) - begin);
                        mlen &= ~(page - 1);
                        if (mlen > 0) {
                            const auto t0 = std::chrono::steady_clock::now();
                            (void) madvise(const_cast<uint8_t*>(r.mapping_base) + begin,
                                           static_cast<size_t>(mlen), MADV_DONTNEED);
                            stats.madvise_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                    std::chrono::steady_clock::now() - t0)
                                                    .count();
                            stats.madvise_bytes += mlen;
                        }
                    }
                    if (cfg.use_fadvise) {
                        const auto t0 = std::chrono::steady_clock::now();
                        if (posix_fadvise(fd, static_cast<off_t>(begin), static_cast<off_t>(len),
                                          POSIX_FADV_DONTNEED) == 0) {
                            stats.bytes += len;
                        }
                        stats.fadvise_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                std::chrono::steady_clock::now() - t0)
                                                .count();
                    }
                    begin += len;
                    processed += len;
                    ++stats.chunks;
                    if (stop != nullptr && stop->load(std::memory_order_relaxed)) {
                        close(fd);
                        return stats;
                    }
                    // Only the async worker yields/sleeps; the synchronous
                    // fallback keeps the legacy back-to-back syscall timing.
                    if (stop != nullptr) {
                        std::this_thread::yield();
                        if (cfg.sleep_every > 0 && (stats.chunks % cfg.sleep_every) == 0) {
                            std::this_thread::sleep_for(std::chrono::microseconds(kReclaimSleepUs));
                        }
                    }
                }
                close(fd);
            }
#else
            (void) ranges;
            (void) cfg;
            (void) stop;
#endif
            return stats;
        }

        prefetch::WorkerState& reclaim_state() {
            static prefetch::WorkerState state;
            return state;
        }
    }  // namespace

    bool page_cache_reclaim_enabled() {
        const char* env = std::getenv("SD_DROP_RELEASED_PAGE_CACHE");
        return env == nullptr || *env == '\0' || std::atoi(env) != 0;
    }

    bool page_cache_reclaim_async() {
        return prefetch::env_flag("SD_PAGE_CACHE_RECLAIM_ASYNC", true);
    }

    PageCacheReclaimStats drop_page_cache_ranges(std::vector<PageCacheReclaimRange> ranges) {
        PageCacheReclaimStats scheduled;
        if (!page_cache_reclaim_enabled() || ranges.empty()) {
            return scheduled;
        }
        auto merged = merge_ranges(std::move(ranges));
        if (merged.empty()) {
            return scheduled;
        }
        const ReclaimConfig cfg = read_config();
        for (const auto& r : merged) {
            scheduled.bytes += r.length;
        }
        scheduled.ranges = merged.size();

        // Sync path runs inline on the caller and restores the legacy
        // per-range madvise/fadvise pair (no chunking or pacing).
        if (!cfg.async) {
            ReclaimConfig sync_cfg = cfg;
            sync_cfg.chunk_bytes   = UINT64_MAX;
            sync_cfg.sleep_every   = 0;
            PageCacheReclaimStats stats;
            const auto start = std::chrono::steady_clock::now();
            {
                ReclaimLog log{stats, false, nullptr, start};
                stats = run_reclaim(merged, sync_cfg, nullptr);
            }
            return stats;
        }

        reclaim_state().restart([ranges = std::move(merged), cfg](std::shared_ptr<std::atomic<bool>> stop) mutable {
            prefetch::set_idle_ioprio();
            const auto start = std::chrono::steady_clock::now();
            PageCacheReclaimStats stats;
            {
                ReclaimLog log{stats, true, stop.get(), start};
                stats = run_reclaim(std::move(ranges), cfg, stop.get());
            }
        });
        return scheduled;
    }

    void stop_page_cache_reclaim() {
        reclaim_state().join_worker();
    }

    bool sample_file_ranges_residency(const std::vector<FileByteRange>& ranges,
                                      uint64_t max_probes,
                                      double& resident_fraction) {
        resident_fraction = 0.0;
#ifdef __linux__
        if (ranges.empty() || max_probes == 0) {
            return false;
        }
        std::map<std::string, std::vector<FileByteRange>> by_path;
        uint64_t total_bytes = 0;
        for (const auto& r : ranges) {
            if (r.path.empty() || r.length == 0) {
                continue;
            }
            by_path[r.path].push_back(r);
            total_bytes += r.length;
        }
        if (by_path.empty() || total_bytes == 0) {
            return false;
        }
        const uint64_t page = page_bytes();
        uint64_t sampled    = 0;
        uint64_t resident   = 0;
        uint64_t remaining_probes = max_probes;
        for (auto& entry : by_path) {
            if (remaining_probes == 0) {
                break;
            }
            uint64_t path_bytes = 0;
            for (const auto& r : entry.second) {
                path_bytes += r.length;
            }
            if (path_bytes == 0) {
                continue;
            }
            uint64_t share = std::max<uint64_t>(
                1, static_cast<uint64_t>((static_cast<unsigned __int128>(max_probes) * path_bytes +
                                           total_bytes / 2) /
                                          total_bytes));
            share = std::min(share, remaining_probes);
            remaining_probes -= share;
            int flags = O_RDONLY;
#ifdef O_CLOEXEC
            flags |= O_CLOEXEC;
#endif
            const int fd = open(entry.first.c_str(), flags);
            if (fd < 0) {
                continue;
            }
            struct stat st;
            if (fstat(fd, &st) != 0 || st.st_size <= 0) {
                close(fd);
                continue;
            }
            const uint64_t file_size = static_cast<uint64_t>(st.st_size);
            void* base = mmap(nullptr, static_cast<size_t>(file_size), PROT_READ, MAP_SHARED, fd, 0);
            if (base == MAP_FAILED) {
                close(fd);
                continue;
            }
            std::vector<FileByteRange> sorted = entry.second;
            std::sort(sorted.begin(), sorted.end(), [](const FileByteRange& a, const FileByteRange& b) {
                return a.offset < b.offset;
            });
            const uint64_t bucket = path_bytes / share;
            for (uint64_t i = 0; i < share; ++i) {
                uint64_t point = bucket * i + bucket / 2;
                if (i + 1 == share) {
                    point = (bucket * i + path_bytes) / 2;
                }
                if (point >= path_bytes) {
                    point = path_bytes - 1;
                }
                uint64_t acc = 0;
                uint64_t file_offset = 0;
                bool found = false;
                for (const auto& r : sorted) {
                    if (point < acc + r.length) {
                        file_offset = r.offset + (point - acc);
                        found = true;
                        break;
                    }
                    acc += r.length;
                }
                if (!found) {
                    continue;
                }
                file_offset &= ~(page - 1);
                // Includes a partial tail page: mmap rounds the VMA up to a page.
                if (file_offset >= file_size) {
                    continue;
                }
                unsigned char vec = 0;
                if (mincore(static_cast<uint8_t*>(base) + file_offset, static_cast<size_t>(page), &vec) == 0) {
                    ++sampled;
                    if (vec & 1) {
                        ++resident;
                    }
                }
            }
            munmap(base, static_cast<size_t>(file_size));
            close(fd);
        }
        if (sampled == 0) {
            return false;
        }
        resident_fraction = static_cast<double>(resident) / static_cast<double>(sampled);
        return true;
#else
        (void) ranges;
        (void) max_probes;
        return false;
#endif
    }
}  // namespace sd
