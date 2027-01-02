#include "core/vae_weight_prefetch.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <memory>
#include <utility>

#include "core/page_cache_reclaim.h"
#include "core/util.h"
#include "model_loader.h"

#ifdef __linux__
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace sd {
    namespace {
        constexpr uint64_t kDefaultBudgetMiB   = 256;
        constexpr uint64_t kDefaultRateMiBps   = 0;
        constexpr uint64_t kMergeGapBytes      = 4096;
        constexpr uint64_t kPageBytes          = prefetch::kPageBytes;
        constexpr const char* kChunkOverrideEnv = "SD_VAE_PREFETCH_CHUNK_KB";

        using PendingRange = prefetch::PendingRange;
        using prefetch::env_u64;

        bool vae_prefetch_enabled() {
            return prefetch::env_flag("SD_VAE_PREFETCH", true);
        }

        // Turns the decode tensor names into page-aligned file ranges, bounded
        // by max_bytes and sorted/merged in file order like the other weight
        // prefetchers. The byte budget only pays for coalesced gaps while it
        // has room, so the resulting hint volume stays inside the caller's cap.
        std::vector<PendingRange> build_pending_ranges(const ModelLoader& loader,
                                                       const std::map<std::string, ggml_tensor*>& decode_tensors,
                                                       uint64_t max_bytes,
                                                       uint64_t& total_bytes) {
            total_bytes = 0;
            std::vector<PendingRange> ranges;
            if (max_bytes == 0 || decode_tensors.empty()) {
                return ranges;
            }
            const auto& tensors    = loader.get_tensor_storage_map();
            const auto& file_paths = loader.get_file_paths();
            if (tensors.empty() || file_paths.empty()) {
                return ranges;
            }

            struct SourceRange {
                size_t file_index;
                uint64_t offset;
                uint64_t length;
            };
            std::vector<SourceRange> candidates;
            candidates.reserve(decode_tensors.size());
            for (const auto& entry : decode_tensors) {
                auto it = tensors.find(entry.first);
                if (it == tensors.end()) {
                    continue;
                }
                const TensorStorage& ts = it->second;
                if (ts.index_in_zip >= 0 || ts.file_index >= file_paths.size() ||
                    file_paths[ts.file_index].empty()) {
                    continue;
                }
                const int64_t raw_bytes = ts.nbytes_to_read();
                if (raw_bytes <= 0) {
                    continue;
                }
                const uint64_t offset = static_cast<uint64_t>(ts.offset);
                const uint64_t length = static_cast<uint64_t>(raw_bytes);
                if (length > UINT64_MAX - offset || offset + length > UINT64_MAX - (kPageBytes - 1)) {
                    continue;
                }
                const uint64_t aligned_start = offset & ~(kPageBytes - 1);
                const uint64_t aligned_end   = (offset + length + kPageBytes - 1) & ~(kPageBytes - 1);
                candidates.push_back({ts.file_index, aligned_start, aligned_end - aligned_start});
            }
            if (candidates.empty()) {
                return ranges;
            }

            std::sort(candidates.begin(), candidates.end(), [](const SourceRange& a, const SourceRange& b) {
                if (a.file_index != b.file_index) {
                    return a.file_index < b.file_index;
                }
                if (a.offset != b.offset) {
                    return a.offset < b.offset;
                }
                return a.length < b.length;
            });

            std::vector<SourceRange> selected;
            selected.reserve(candidates.size());
            uint64_t used = 0;
            for (const SourceRange& src : candidates) {
                if (used >= max_bytes) {
                    break;
                }
                uint64_t length = std::min(src.length, max_bytes - used);
                length &= ~(kPageBytes - 1);
                if (length == 0) {
                    // A page-aligned cap below one page cannot be honored.
                    break;
                }
                selected.push_back({src.file_index, src.offset, length});
                used += length;
            }
            if (selected.empty()) {
                return ranges;
            }

            const uint64_t gap_budget = max_bytes > used ? max_bytes - used : 0;
            uint64_t gaps_used        = 0;
            for (const SourceRange& src : selected) {
                const std::string& path = file_paths[src.file_index];
                const uint64_t end      = src.offset + src.length;
                if (!ranges.empty() && ranges.back().path == path &&
                    src.offset <= ranges.back().offset + ranges.back().length + kMergeGapBytes) {
                    const uint64_t prev_end = ranges.back().offset + ranges.back().length;
                    const uint64_t gap      = src.offset > prev_end ? src.offset - prev_end : 0;
                    if (gap <= gap_budget - gaps_used) {
                        if (end > prev_end) {
                            ranges.back().length = end - ranges.back().offset;
                        }
                        gaps_used += gap;
                        continue;
                    }
                }
                ranges.push_back({path, src.offset, src.length});
            }
            total_bytes = used;
            return ranges;
        }

        struct IssuedLog {
            uint64_t& issued;
            ~IssuedLog() {
                if (issued > 0) {
                    LOG_INFO("VAE decode weight page-cache prefetch worker finished (%.2f MB issued)",
                             issued / (1024.0 * 1024.0));
                }
            }
        };

        // Trims page-aligned ranges to a smaller byte budget (e.g. when
        // MemAvailable shrinks during denoising) while keeping range order.
        void trim_ranges_to_budget(std::vector<PendingRange>& ranges, uint64_t budget_bytes) {
            uint64_t remaining = budget_bytes;
            size_t out         = 0;
            for (size_t i = 0; i < ranges.size() && remaining >= kPageBytes; ++i) {
                uint64_t length = std::min(ranges[i].length, remaining);
                length &= ~(kPageBytes - 1);
                if (length == 0) {
                    break;
                }
                ranges[out]          = ranges[i];
                ranges[out].length   = length;
                ++out;
                remaining -= length;
            }
            ranges.resize(out);
        }

        void prefetch_worker(std::vector<PendingRange> ranges,
                             uint64_t rate_bytes_per_sec,
                             uint64_t skip_resident_pct,
                             std::shared_ptr<std::atomic<bool>> stop) {
#ifdef __linux__
            uint64_t issued = 0;
            IssuedLog issued_log{issued};
            // The encoder/DiT early prefetchers share one bounded I/O budget.
            // Defer this short tail warm-up if either is still issuing (for
            // example with SD_PREFETCH_DIT_AFTER_DROP=1) so hints never
            // compete with an active start-up stream; stop stays responsive.
            prefetch::PrefetchCoordinator& coordinator = prefetch::PrefetchCoordinator::instance();
            if (!coordinator.wait_for_module_idle(prefetch::kModuleTe, stop) ||
                !coordinator.wait_for_module_idle(prefetch::kModuleDit, stop)) {
                return;
            }
            if (stop->load(std::memory_order_relaxed)) {
                return;
            }
            uint64_t total_bytes = 0;
            for (const PendingRange& range : ranges) {
                total_bytes += range.length;
            }
            // Evaluate the memory and residency gates now, after the denoising
            // stream has shaped the page cache, instead of at arm() time.
            prefetch::MemoryBudgetInfo mem_info;
            const uint64_t budget_bytes = prefetch::cap_budget_to_available_memory(total_bytes, mem_info);
            if (budget_bytes == 0) {
                if (mem_info.capped) {
                    LOG_INFO("skipping VAE decode weight prefetch: MemAvailable %.2f MB <= reserve %.2f MB",
                             mem_info.available_bytes / (1024.0 * 1024.0),
                             mem_info.reserve_bytes / (1024.0 * 1024.0));
                }
                return;
            }
            if (budget_bytes < total_bytes) {
                LOG_INFO("VAE decode weight prefetch budget capped to %.2f MB (MemAvailable %.2f MB, reserve %.2f MB)",
                         budget_bytes / (1024.0 * 1024.0), mem_info.available_bytes / (1024.0 * 1024.0),
                         mem_info.reserve_bytes / (1024.0 * 1024.0));
                trim_ranges_to_budget(ranges, budget_bytes);
                if (ranges.empty()) {
                    return;
                }
            }
            if (prefetch::env_flag("SD_PREFETCH_RESIDENCY_GATE", true) && skip_resident_pct > 0) {
                std::vector<FileByteRange> file_ranges;
                file_ranges.reserve(ranges.size());
                for (const auto& r : ranges) {
                    file_ranges.push_back({r.path, r.offset, r.length});
                }
                double resident_fraction = 0.0;
                if (sample_file_ranges_residency(file_ranges, 64, resident_fraction) &&
                    resident_fraction * 100.0 >= static_cast<double>(skip_resident_pct)) {
                    LOG_INFO("skipping VAE decode weight prefetch: %.0f%% of target ranges already in page cache (threshold %llu%%)",
                             resident_fraction * 100.0, static_cast<unsigned long long>(skip_resident_pct));
                    return;
                }
            }
            if (prefetch::env_flag("SD_VAE_PREFETCH_IDLE_IOPRIO", true)) {
                prefetch::set_idle_ioprio();
            }
            prefetch::Pacer pacer(rate_bytes_per_sec, prefetch::kFallbackChunkBytes);
            for (const PendingRange& range : ranges) {
                if (stop->load(std::memory_order_relaxed)) {
                    return;
                }
                int flags = O_RDONLY;
#ifdef O_CLOEXEC
                flags |= O_CLOEXEC;
#endif
                const int fd = open(range.path.c_str(), flags);
                if (fd < 0) {
                    continue;
                }
                struct stat st;
                uint64_t end = range.offset + range.length;
                if (fstat(fd, &st) == 0 && st.st_size > 0) {
                    const uint64_t file_size = static_cast<uint64_t>(st.st_size);
                    end                      = range.offset >= file_size
                                                   ? range.offset
                                                   : std::min(end, file_size);
                }
                const size_t chunk_bytes = prefetch::chunk_bytes_for_file(range.path, kChunkOverrideEnv);
                uint64_t offset          = range.offset;
                while (offset < end) {
                    if (stop->load(std::memory_order_relaxed)) {
                        close(fd);
                        return;
                    }
                    const size_t len = prefetch::next_chunk_len(offset, end, chunk_bytes);
                    if (len == 0) {
                        break;
                    }
                    (void) posix_fadvise(fd, static_cast<off_t>(offset), static_cast<off_t>(len),
                                         POSIX_FADV_WILLNEED);
                    offset += len;
                    issued += len;
                    pacer.on_bytes(len, stop);
                }
                close(fd);
            }
#else
            (void) ranges;
            (void) rate_bytes_per_sec;
            (void) skip_resident_pct;
            (void) stop;
#endif
        }
    }  // namespace

    VaeDecodePrefetch::~VaeDecodePrefetch() {
        stop_and_join();
    }

    bool VaeDecodePrefetch::configured() {
        return vae_prefetch_enabled() &&
               env_u64("SD_VAE_PREFETCH_MB", kDefaultBudgetMiB) > 0;
    }

    bool VaeDecodePrefetch::arm_ranges(std::vector<prefetch::PendingRange>& ranges,
                                       const ModelLoader& loader,
                                       const std::map<std::string, ggml_tensor*>& decode_tensors) {
        ranges.clear();
        if (!vae_prefetch_enabled()) {
            return false;
        }
        const uint64_t budget_bytes = env_u64("SD_VAE_PREFETCH_MB", kDefaultBudgetMiB) * 1024ULL * 1024ULL;
        if (budget_bytes == 0) {
            return false;
        }
        uint64_t total_bytes = 0;
        ranges               = build_pending_ranges(loader, decode_tensors, budget_bytes, total_bytes);
        if (ranges.empty()) {
            return false;
        }
        const uint64_t rate_mibps = env_u64("SD_VAE_PREFETCH_RATE_MBPS", kDefaultRateMiBps);
        rate_bytes_per_sec_       = rate_mibps * 1024ULL * 1024ULL;
        const size_t chunk_bytes  = prefetch::chunk_bytes_for_file(ranges.front().path, kChunkOverrideEnv);
        LOG_INFO("queued VAE decode weight page-cache prefetch: %zu range%s, %.2f MB, %zu KB chunks, %llu MB/s limit",
                 ranges.size(), ranges.size() == 1 ? "" : "s",
                 total_bytes / (1024.0 * 1024.0),
                 chunk_bytes / 1024,
                 static_cast<unsigned long long>(rate_mibps));
        return true;
    }

    bool VaeDecodePrefetch::arm(const ModelLoader& loader,
                                const std::map<std::string, ggml_tensor*>& decode_tensors) {
        stop_and_join();
        armed_   = false;
        started_ = false;
        ranges_.clear();
        if (!arm_ranges(ranges_, loader, decode_tensors)) {
            return false;
        }
        armed_ = true;
        return true;
    }

    void VaeDecodePrefetch::start() {
        if (started_ || !armed_ || ranges_.empty()) {
            return;
        }
        started_ = true;
        const uint64_t rate_bytes        = rate_bytes_per_sec_;
        const uint64_t skip_resident_pct = env_u64("SD_PREFETCH_SKIP_RESIDENT_PCT", 50);
        worker_.restart([ranges = std::move(ranges_), rate_bytes, skip_resident_pct](
                            std::shared_ptr<std::atomic<bool>> stop) mutable {
            prefetch_worker(std::move(ranges), rate_bytes, skip_resident_pct, std::move(stop));
        });
        ranges_.clear();
    }

    void VaeDecodePrefetch::stop_and_join() {
        worker_.join_worker();
    }
}  // namespace sd
