#include "core/early_weight_prefetch.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "core/util.h"
#include "core/page_cache_reclaim.h"
#include "core/weight_prefetch_common.h"
#include "model_loader.h"

#ifdef __linux__
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace sd {
    namespace {
        // 512 MiB issued in small chunks is a real page-cache footprint (unlike
        // the old 8 MiB WILLNEED calls, which only pulled one 128 KiB window
        // each). At 800 MiB/s it fits in the tail of the ~1.7-2.3 s encoding
        // window and its release without competing with the encoder's own
        // demand reads or crowding the page cache that the diffusion weights
        // need; raise via SD_MMAP_DIT_PREFETCH_MB after checking read_bytes,
        // major_faults and Host non-HTP time.
        constexpr uint64_t kDefaultBudgetMiB    = 512;
        constexpr uint64_t kDefaultRateMiBps    = 800;
        constexpr uint64_t kMergeGapBytes       = 4096;
        constexpr const char* kChunkOverrideEnv = "SD_MMAP_DIT_PREFETCH_CHUNK_KB";

        using PendingRange  = prefetch::PendingRange;
        using PrefetchState = prefetch::WorkerState;
        using prefetch::env_u64;

        PrefetchState& prefetch_state() {
            static PrefetchState state;
            return state;
        }

        bool dit_after_te_enabled() {
            const char* env = std::getenv("SD_PREFETCH_DIT_AFTER_TE");
            return env == nullptr || *env == '\0' || std::atoi(env) != 0;
        }

        bool is_digit_char(char c) {
            return c >= '0' && c <= '9';
        }

        // Tensors inside a repeated numbered transformer block (e.g. "layers.7.")
        // are streamed later than the model-level tensors (embeddings, modulation
        // tower, text branch, output head). Prefer the model-level tensors when
        // the byte budget cannot cover every early tensor: they are the first
        // ones the diffusion forward pass needs and are still cold otherwise.
        bool is_numbered_block_tensor(const std::string& name) {
            constexpr const char* kLayerTag = "layers.";
            constexpr size_t kLayerTagLen   = 7;
            size_t pos                      = name.find(kLayerTag);
            while (pos != std::string::npos) {
                const bool boundary = pos == 0 || name[pos - 1] == '.';
                const size_t next   = pos + kLayerTagLen;
                if (boundary && next < name.size() && is_digit_char(name[next])) {
                    return true;
                }
                pos = name.find(kLayerTag, next);
            }
            return false;
        }

        // Numeric-aware ordering so block tensors line up in execution order
        // (layers.2 before layers.10) instead of lexicographic order.
        bool natural_name_less(const std::string& a, const std::string& b) {
            size_t i = 0;
            size_t j = 0;
            while (i < a.size() && j < b.size()) {
                if (is_digit_char(a[i]) && is_digit_char(b[j])) {
                    const size_t i0 = i;
                    const size_t j0 = j;
                    while (i < a.size() && is_digit_char(a[i])) {
                        ++i;
                    }
                    while (j < b.size() && is_digit_char(b[j])) {
                        ++j;
                    }
                    size_t ia = i0;
                    size_t jb = j0;
                    while (ia + 1 < i && a[ia] == '0') {
                        ++ia;
                    }
                    while (jb + 1 < j && b[jb] == '0') {
                        ++jb;
                    }
                    const size_t la = i - ia;
                    const size_t lb = j - jb;
                    if (la != lb) {
                        return la < lb;
                    }
                    const int cmp = a.compare(ia, la, b, jb, lb);
                    if (cmp != 0) {
                        return cmp < 0;
                    }
                    if ((i - i0) != (j - j0)) {
                        return (i - i0) < (j - j0);
                    }
                    continue;
                }
                const unsigned char ca = static_cast<unsigned char>(a[i]);
                const unsigned char cb = static_cast<unsigned char>(b[j]);
                if (ca != cb) {
                    return ca < cb;
                }
                ++i;
                ++j;
            }
            if (i != a.size() || j != b.size()) {
                return i == a.size();
            }
            return a < b;
        }

        struct IssuedLog {
            uint64_t& issued;
            ~IssuedLog() {
                if (issued > 0) {
                    LOG_INFO("diffusion weight page-cache prefetch worker finished (%.2f MB issued)",
                             issued / (1024.0 * 1024.0));
                }
            }
        };

        void prefetch_worker(std::vector<PendingRange> ranges,
                             uint64_t rate_bytes_per_sec,
                             std::shared_ptr<std::atomic<bool>> stop) {
#ifdef __linux__
            uint64_t issued = 0;
            IssuedLog issued_log{issued};
            if (prefetch::env_flag("SD_DIT_PREFETCH_IDLE_IOPRIO", true)) {
                prefetch::set_idle_ioprio();
            }
            prefetch::PrefetchCoordinator& coordinator = prefetch::PrefetchCoordinator::instance();
            if (dit_after_te_enabled()) {
                const auto wait_start = std::chrono::steady_clock::now();
                if (!coordinator.wait_for_module_idle(prefetch::kModuleTe, stop)) {
                    return;
                }
                const auto waited_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                           std::chrono::steady_clock::now() - wait_start)
                                           .count();
                if (waited_ms > 0) {
                    LOG_DEBUG("diffusion weight page-cache prefetch delayed %.2f s for TE prefetch",
                              waited_ms / 1000.0);
                }
            }
            // Constructed after the optional TE wait so its pacing schedule
            // starts when this worker actually begins issuing hints, and so
            // activation cannot pace an in-flight TE prefetch while waiting.
            prefetch::ModuleScope scope(coordinator, prefetch::kModuleDit);
            prefetch::Pacer pacer(rate_bytes_per_sec, prefetch::kFallbackChunkBytes);
            bool shared_pacing = false;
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
                    if (range.offset >= file_size) {
                        end = range.offset;
                    } else {
                        end = std::min(end, file_size);
                    }
                }
                const size_t chunk_bytes = prefetch::chunk_bytes_for_file(range.path, kChunkOverrideEnv);
                uint64_t offset          = range.offset;
                while (offset < end) {
                    if (stop->load(std::memory_order_relaxed)) {
                        close(fd);
                        return;
                    }
                    const size_t planned = prefetch::next_chunk_len(offset, end, chunk_bytes);
                    const size_t len     = coordinator.consume_total(planned);
                    if (len == 0) {
                        close(fd);
                        return;
                    }
                    (void) posix_fadvise(fd, static_cast<off_t>(offset), static_cast<off_t>(len),
                                         POSIX_FADV_WILLNEED);
                    offset += len;
                    issued += len;
                    if (coordinator.pace_if_shared(len, stop)) {
                        shared_pacing = true;
                    } else {
                        if (shared_pacing) {
                            pacer.restart();
                            shared_pacing = false;
                        }
                        pacer.on_bytes(len, stop);
                    }
                }
                close(fd);
            }
#else
            (void) ranges;
            (void) rate_bytes_per_sec;
            (void) stop;
#endif
        }

        std::vector<PendingRange> build_pending_ranges(const ModelLoader& loader,
                                                       const std::function<bool(const std::string&)>& tensor_filter,
                                                       uint64_t max_bytes) {
            std::vector<PendingRange> ranges;
            const auto& tensors     = loader.get_tensor_storage_map();
            const auto& file_paths  = loader.get_file_paths();
            if (tensors.empty() || file_paths.empty() || max_bytes == 0) {
                return ranges;
            }
            std::vector<const TensorStorage*> candidates;
            candidates.reserve(tensors.size());
            for (const auto& entry : tensors) {
                const TensorStorage& ts = entry.second;
                if (ts.index_in_zip >= 0 || ts.file_index >= file_paths.size() || ts.nbytes_to_read() <= 0) {
                    continue;
                }
                if (tensor_filter && !tensor_filter(entry.first)) {
                    continue;
                }
                candidates.push_back(&ts);
            }
            std::sort(candidates.begin(), candidates.end(), [](const TensorStorage* lhs, const TensorStorage* rhs) {
                const bool lhs_block = is_numbered_block_tensor(lhs->name);
                const bool rhs_block = is_numbered_block_tensor(rhs->name);
                if (lhs_block != rhs_block) {
                    return !lhs_block;
                }
                return natural_name_less(lhs->name, rhs->name);
            });

            uint64_t selected_bytes = 0;
            std::vector<const TensorStorage*> selected;
            for (const TensorStorage* ts : candidates) {
                const uint64_t nbytes = static_cast<uint64_t>(ts->nbytes_to_read());
                if (nbytes > UINT64_MAX - ts->offset) {
                    continue;
                }
                // Stop at the budget instead of overshooting by one tensor, so
                // the paced issue time stays inside the caller's window. A
                // single tensor larger than the whole budget is skipped rather
                // than admitted over budget.
                if (selected_bytes >= max_bytes) {
                    break;
                }
                if (nbytes > max_bytes - selected_bytes) {
                    if (!selected.empty()) {
                        break;
                    }
                    continue;
                }
                selected.push_back(ts);
                selected_bytes += nbytes;
            }
            if (selected.empty()) {
                return ranges;
            }

            for (const TensorStorage* ts : selected) {
                PendingRange range;
                range.path   = file_paths[ts->file_index];
                range.offset = ts->offset;
                range.length = static_cast<uint64_t>(ts->nbytes_to_read());
                if (!range.path.empty() && range.length > 0) {
                    ranges.push_back(std::move(range));
                }
            }
            std::sort(ranges.begin(), ranges.end(), [](const PendingRange& lhs, const PendingRange& rhs) {
                if (lhs.path != rhs.path) {
                    return lhs.path < rhs.path;
                }
                return lhs.offset < rhs.offset;
            });

            uint64_t range_bytes = 0;
            for (const PendingRange& range : ranges) {
                range_bytes += range.length;
            }
            const uint64_t gap_budget = max_bytes > range_bytes ? max_bytes - range_bytes : 0;
            uint64_t gaps_used        = 0;

            std::vector<PendingRange> merged;
            merged.reserve(ranges.size());
            for (const PendingRange& range : ranges) {
                if (!merged.empty() && merged.back().path == range.path &&
                    range.offset <= merged.back().offset + merged.back().length + kMergeGapBytes) {
                    // Coalesce tiny inter-tensor gaps so the kernel sees one
                    // sequential read-ahead stream instead of many short ones,
                    // without letting coalesced gaps push the read-ahead past
                    // the byte budget.
                    const uint64_t cur_end = merged.back().offset + merged.back().length;
                    const uint64_t gap     = range.offset > cur_end ? range.offset - cur_end : 0;
                    if (gap <= gap_budget - gaps_used) {
                        const uint64_t end = range.offset + range.length;
                        if (end > cur_end) {
                            merged.back().length = end - merged.back().offset;
                        }
                        gaps_used += gap;
                        continue;
                    }
                }
                merged.push_back(range);
            }
            return merged;
        }
    }  // namespace

    bool early_weight_prefetch_enabled() {
        const char* env = std::getenv("SD_MMAP_DIT_PREFETCH");
        return env == nullptr || *env == '\0' || std::atoi(env) != 0;
    }

    bool early_weight_prefetch_after_drop() {
        const char* env = std::getenv("SD_PREFETCH_DIT_AFTER_DROP");
        return env != nullptr && *env != '\0' && std::atoi(env) != 0;
    }

    void start_early_weight_prefetch(const ModelLoader& loader,
                                     const std::function<bool(const std::string&)>& tensor_filter) {
        if (!early_weight_prefetch_enabled()) {
            return;
        }
        prefetch::MemoryBudgetInfo mem_info;
        const uint64_t budget_bytes = prefetch::cap_budget_to_available_memory(
            env_u64("SD_MMAP_DIT_PREFETCH_MB", kDefaultBudgetMiB) * 1024ULL * 1024ULL, mem_info);
        const uint64_t rate_bytes = env_u64("SD_MMAP_DIT_PREFETCH_RATE_MBPS", kDefaultRateMiBps) * 1024ULL * 1024ULL;
        if (budget_bytes == 0) {
            if (mem_info.capped) {
                LOG_INFO("skipping diffusion weight prefetch: MemAvailable %.2f MB <= reserve %.2f MB",
                         mem_info.available_bytes / (1024.0 * 1024.0), mem_info.reserve_bytes / (1024.0 * 1024.0));
            }
            return;
        }
        if (mem_info.capped) {
            LOG_INFO("diffusion weight prefetch budget capped to %.2f MB (MemAvailable %.2f MB, reserve %.2f MB)",
                     budget_bytes / (1024.0 * 1024.0), mem_info.available_bytes / (1024.0 * 1024.0),
                     mem_info.reserve_bytes / (1024.0 * 1024.0));
        }
        if (mem_info.known) {
            LOG_DEBUG("diffusion prefetch budget %.2f MB (MemAvailable %.2f MB, reserve %.2f MB)",
                      budget_bytes / (1024.0 * 1024.0), mem_info.available_bytes / (1024.0 * 1024.0),
                      mem_info.reserve_bytes / (1024.0 * 1024.0));
        }
        std::vector<PendingRange> ranges = build_pending_ranges(loader, tensor_filter, budget_bytes);
        if (ranges.empty()) {
            return;
        }
        const uint64_t skip_resident_pct = env_u64("SD_PREFETCH_SKIP_RESIDENT_PCT", 50);
        if (prefetch::env_flag("SD_PREFETCH_RESIDENCY_GATE", true) && skip_resident_pct > 0) {
            std::vector<FileByteRange> file_ranges;
            file_ranges.reserve(ranges.size());
            for (const auto& r : ranges) {
                file_ranges.push_back({r.path, r.offset, r.length});
            }
            double resident_fraction = 0.0;
            if (sample_file_ranges_residency(file_ranges, 64, resident_fraction) &&
                resident_fraction * 100.0 >= static_cast<double>(skip_resident_pct)) {
                LOG_INFO("skipping diffusion weight prefetch: %.0f%% of target ranges already in page cache (threshold %llu%%)",
                         resident_fraction * 100.0, static_cast<unsigned long long>(skip_resident_pct));
                return;
            }
        }
        uint64_t total_bytes = 0;
        for (const PendingRange& range : ranges) {
            total_bytes += range.length;
        }
        const size_t chunk_bytes = prefetch::chunk_bytes_for_file(ranges.front().path, kChunkOverrideEnv);
        LOG_INFO("prefetching diffusion weights into page cache: %zu range%s, %.2f MB, %zu KB chunks, %.0f MB/s limit",
                 ranges.size(), ranges.size() == 1 ? "" : "s",
                 total_bytes / (1024.0 * 1024.0),
                 chunk_bytes / 1024,
                 rate_bytes / (1024.0 * 1024.0));

        prefetch::PrefetchCoordinator::instance().begin_session(prefetch::kModuleDit);
        PrefetchState& state = prefetch_state();
        state.restart([ranges = std::move(ranges), rate_bytes](
                          std::shared_ptr<std::atomic<bool>> stop) mutable {
            prefetch_worker(std::move(ranges), rate_bytes, std::move(stop));
        });
    }

    void stop_early_weight_prefetch() {
        prefetch_state().signal_stop();
    }
}  // namespace sd
