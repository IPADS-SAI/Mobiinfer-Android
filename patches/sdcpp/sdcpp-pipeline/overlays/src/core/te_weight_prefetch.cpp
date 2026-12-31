#include "core/te_weight_prefetch.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits.h>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "core/util.h"
#include "core/page_cache_reclaim.h"
#include "core/weight_prefetch_common.h"
#include "model_loader.h"
#include "name_conversion.h"

#ifdef __linux__
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace sd {
    namespace {
        constexpr uint64_t kDefaultBudgetMiB   = 2048;
        constexpr uint64_t kDefaultRateMiBps   = 0;
        constexpr uint64_t kMergeGapBytes      = 4096;
        constexpr uint64_t kPageBytes          = prefetch::kPageBytes;
        constexpr const char* kChunkOverrideEnv = "SD_TE_PREFETCH_CHUNK_KB";

        using PendingRange  = prefetch::PendingRange;
        using PrefetchState = prefetch::WorkerState;
        using prefetch::chunk_bytes_for_file;
        using prefetch::env_u64;

        PrefetchState& prefetch_state() {
            static PrefetchState state;
            return state;
        }

        bool te_prefetch_enabled() {
            const char* env = std::getenv("SD_MMAP_TE_PREFETCH");
            return env == nullptr || *env == '\0' || std::atoi(env) != 0;
        }

        // Text-encoder files often ship an output projection (lm_head) or
        // vision tower that hidden-state conditioning never touches. Skipping
        // them only avoids useless page-cache hints: the normal loader still
        // loads every registered tensor if a model actually uses it.
        bool skip_te_tensor_name(const std::string& name) {
            if (name.find("tokenizer_json") != std::string::npos) {
                return true;
            }
            auto ends_with = [&](const char* suffix) {
                const size_t n = std::strlen(suffix);
                return name.size() >= n && name.compare(name.size() - n, n, suffix) == 0;
            };
            if (ends_with("output.weight") || ends_with("lm_head.weight")) {
                return true;
            }
            static const char* const kSkipParts[] = {
                ".visual.",
                ".vision_model.",
                ".vision_tower.",
                ".visual_tokenizer.",
                ".multi_modal_projector.",
                ".linear_proj.",
                ".vte.",
            };
            for (const char* part : kSkipParts) {
                if (name.find(part) != std::string::npos) {
                    return true;
                }
            }
            return false;
        }

        std::vector<PendingRange> build_pending_ranges(const ModelLoader& loader,
                                                       uint64_t max_bytes,
                                                       uint64_t& total_bytes) {
            total_bytes = 0;
            std::vector<PendingRange> ranges;
            if (max_bytes == 0) {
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
            candidates.reserve(tensors.size());
            for (const auto& entry : tensors) {
                const TensorStorage& ts = entry.second;
                if (!is_cond_stage_model_name(entry.first) || skip_te_tensor_name(entry.first)) {
                    continue;
                }
                if (ts.index_in_zip >= 0 || ts.file_index >= file_paths.size()) {
                    continue;
                }
                const int64_t raw_bytes = ts.nbytes_to_read();
                if (raw_bytes <= 0) {
                    continue;
                }
                const uint64_t offset = static_cast<uint64_t>(ts.offset);
                const uint64_t length = static_cast<uint64_t>(raw_bytes);
                if (length > UINT64_MAX - offset) {
                    continue;
                }
                const uint64_t end = offset + length;
                const uint64_t aligned_start = offset & ~(kPageBytes - 1);
                if (end > UINT64_MAX - (kPageBytes - 1)) {
                    continue;
                }
                const uint64_t aligned_end = (end + kPageBytes - 1) & ~(kPageBytes - 1);
                candidates.push_back({ts.file_index, aligned_start, aligned_end - aligned_start});
            }
            if (candidates.empty()) {
                return ranges;
            }

            std::sort(candidates.begin(), candidates.end(), [](const SourceRange& a, const SourceRange& b) {
                if (a.file_index != b.file_index) {
                    return a.file_index < b.file_index;
                }
                return a.offset < b.offset;
            });

            std::vector<SourceRange> selected;
            selected.reserve(candidates.size());
            uint64_t used = 0;
            for (const SourceRange& src : candidates) {
                if (used >= max_bytes) {
                    break;
                }
                if (src.file_index >= file_paths.size() || file_paths[src.file_index].empty()) {
                    continue;
                }
                uint64_t length = std::min(src.length, max_bytes - used);
                length &= ~(kPageBytes - 1);
                if (length == 0) {
                    break;
                }
                selected.push_back({src.file_index, src.offset, length});
                used += length;
            }
            if (selected.empty()) {
                return ranges;
            }

            // Coalesce tiny inter-tensor gaps only while the remaining strict
            // byte budget can pay for them.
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
                LOG_INFO("TE weight page-cache prefetch worker finished (%.2f MB issued)",
                         issued / (1024.0 * 1024.0));
            }
        };

        void prefetch_worker(std::vector<PendingRange> ranges,
                             uint64_t rate_bytes_per_sec,
                             size_t chunk_bytes,
                             std::shared_ptr<std::atomic<bool>> stop) {
#ifdef __linux__
            if (prefetch::env_flag("SD_TE_PREFETCH_IDLE_IOPRIO", true)) {
                prefetch::set_idle_ioprio();
            }
            uint64_t issued    = 0;
            IssuedLog issued_log{issued};
            prefetch::PrefetchCoordinator& coordinator = prefetch::PrefetchCoordinator::instance();
            prefetch::ModuleScope scope(coordinator, prefetch::kModuleTe);
            prefetch::Pacer pacer(rate_bytes_per_sec, chunk_bytes);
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
                uint64_t end = range.offset + range.length;
                struct stat st;
                if (fstat(fd, &st) == 0 && st.st_size > 0) {
                    const uint64_t file_size = static_cast<uint64_t>(st.st_size);
                    if (range.offset >= file_size) {
                        end = range.offset;
                    } else {
                        end = std::min(end, file_size);
                    }
                }
                uint64_t offset = range.offset;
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
            (void) chunk_bytes;
            (void) stop;
#endif
        }
    }  // namespace

    void start_te_weight_prefetch(const ModelLoader& loader) {
#ifdef __linux__
        if (!te_prefetch_enabled()) {
            return;
        }
        const uint64_t budget_mb    = env_u64("SD_TE_PREFETCH_MB", kDefaultBudgetMiB);
        prefetch::MemoryBudgetInfo mem_info;
        const uint64_t budget_bytes =
            prefetch::cap_budget_to_available_memory(budget_mb * 1024ULL * 1024ULL, mem_info);
        const uint64_t rate_bytes = env_u64("SD_TE_PREFETCH_RATE_MBPS", kDefaultRateMiBps) * 1024ULL * 1024ULL;
        if (budget_bytes == 0) {
            if (mem_info.capped) {
                LOG_INFO("skipping TE weight prefetch: MemAvailable %.2f MB <= reserve %.2f MB",
                         mem_info.available_bytes / (1024.0 * 1024.0), mem_info.reserve_bytes / (1024.0 * 1024.0));
            }
            return;
        }
        if (mem_info.capped) {
            LOG_INFO("TE weight prefetch budget capped to %.2f MB (MemAvailable %.2f MB, reserve %.2f MB)",
                     budget_bytes / (1024.0 * 1024.0), mem_info.available_bytes / (1024.0 * 1024.0),
                     mem_info.reserve_bytes / (1024.0 * 1024.0));
        }
        if (mem_info.known) {
            LOG_DEBUG("TE prefetch budget %.2f MB (MemAvailable %.2f MB, reserve %.2f MB)",
                      budget_bytes / (1024.0 * 1024.0), mem_info.available_bytes / (1024.0 * 1024.0),
                      mem_info.reserve_bytes / (1024.0 * 1024.0));
        }
        uint64_t total_bytes             = 0;
        std::vector<PendingRange> ranges = build_pending_ranges(loader, budget_bytes, total_bytes);
        if (ranges.empty() || total_bytes == 0) {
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
                LOG_INFO("skipping TE weight prefetch: %.0f%% of target ranges already in page cache (threshold %llu%%)",
                         resident_fraction * 100.0, static_cast<unsigned long long>(skip_resident_pct));
                return;
            }
        }
        const size_t chunk_bytes = chunk_bytes_for_file(ranges.front().path, kChunkOverrideEnv);
        LOG_INFO("prefetching TE weights into page cache: %zu range%s, %.2f MB, %zu KB chunks%s",
                 ranges.size(), ranges.size() == 1 ? "" : "s",
                 total_bytes / (1024.0 * 1024.0),
                 chunk_bytes / 1024,
                 rate_bytes == 0 ? "" : " (rate limited)");

        prefetch::PrefetchCoordinator::instance().begin_session(prefetch::kModuleTe);
        PrefetchState& state = prefetch_state();
        state.restart([ranges = std::move(ranges), rate_bytes, chunk_bytes](
                          std::shared_ptr<std::atomic<bool>> stop) mutable {
            prefetch_worker(std::move(ranges), rate_bytes, chunk_bytes, std::move(stop));
        });
#else
        (void) loader;
#endif
    }

    void stop_te_weight_prefetch() {
#ifdef __linux__
        prefetch_state().join_worker();
#endif
    }
}  // namespace sd
