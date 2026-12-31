#ifndef __SD_CORE_WEIGHT_PREFETCH_COMMON_H__
#define __SD_CORE_WEIGHT_PREFETCH_COMMON_H__

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits.h>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>

#ifdef __linux__
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/sysmacros.h>
#include <unistd.h>
#endif

namespace sd {
    namespace prefetch {
        constexpr size_t kPageBytes          = 4096;
        constexpr size_t kFallbackChunkBytes = 128ULL * 1024ULL;
        constexpr size_t kMinChunkBytes      = 4ULL * 1024ULL;
        constexpr size_t kMaxChunkBytes      = 4ULL * 1024ULL * 1024ULL;

        constexpr int kModuleTe    = 0;
        constexpr int kModuleDit   = 1;
        constexpr int kModuleCount = 2;

        struct PendingRange {
            std::string path;
            uint64_t offset = 0;
            uint64_t length = 0;
        };

        inline uint64_t env_u64(const char* name, uint64_t fallback) {
            const char* value = std::getenv(name);
            if (value == nullptr || *value == '\0') {
                return fallback;
            }
            char* end   = nullptr;
            long long v = std::strtoll(value, &end, 10);
            if (end == value || v < 0) {
                return fallback;
            }
            return static_cast<uint64_t>(v);
        }

        inline bool env_flag(const char* name, bool fallback) {
            const char* value = std::getenv(name);
            if (value == nullptr || *value == '\0') {
                return fallback;
            }
            return std::atoi(value) != 0;
        }

        struct MemoryBudgetInfo {
            bool known               = false;
            uint64_t available_bytes = 0;
            uint64_t reserve_bytes   = 0;
            bool capped              = false;
        };

#ifdef __linux__
        inline bool read_proc_meminfo_kb(const char* field, uint64_t& value_kb) {
            FILE* f = std::fopen("/proc/meminfo", "r");
            if (f == nullptr) {
                return false;
            }
            char line[256];
            const size_t field_len = std::strlen(field);
            bool found             = false;
            while (std::fgets(line, sizeof(line), f) != nullptr) {
                if (std::strncmp(line, field, field_len) == 0 && line[field_len] == ':') {
                    unsigned long long v = 0;
                    if (std::sscanf(line + field_len + 1, "%llu", &v) == 1) {
                        value_kb = static_cast<uint64_t>(v);
                        found    = true;
                    }
                    break;
                }
            }
            std::fclose(f);
            return found;
        }
#endif

        // Bounds a page-cache prefetch budget by MemAvailable minus a reserve so
        // a hint stream does not compete with live working sets or the page
        // cache the next stage depends on. Unknown meminfo leaves the request
        // untouched.
        inline uint64_t cap_budget_to_available_memory(uint64_t requested_bytes, MemoryBudgetInfo& info) {
            info = {};
            const uint64_t reserve_mb = env_u64("SD_PREFETCH_MEM_RESERVE_MB", 1024);
            info.reserve_bytes        = reserve_mb * 1024ULL * 1024ULL;
#ifdef __linux__
            uint64_t available_kb = 0;
            if (!read_proc_meminfo_kb("MemAvailable", available_kb)) {
                return requested_bytes;
            }
            const uint64_t available_bytes = available_kb * 1024ULL;
            info.known                     = true;
            info.available_bytes           = available_bytes;
            if (available_bytes <= info.reserve_bytes) {
                info.capped = requested_bytes > 0;
                return 0;
            }
            const uint64_t headroom = available_bytes - info.reserve_bytes;
            if (requested_bytes > headroom) {
                info.capped = true;
                return headroom;
            }
#endif
            return requested_bytes;
        }

        inline uint64_t bytes_to_nanos(uint64_t bytes, uint64_t rate_bytes_per_sec) {
            if (rate_bytes_per_sec == 0) {
                return 0;
            }
            const uint64_t seconds = bytes / rate_bytes_per_sec;
            const uint64_t rem     = bytes % rate_bytes_per_sec;
            return seconds * 1000000000ULL + (rem * 1000000000ULL) / rate_bytes_per_sec;
        }

        inline void wait_until(std::chrono::steady_clock::time_point target,
                               const std::shared_ptr<std::atomic<bool>>& stop) {
            for (;;) {
                if (stop->load(std::memory_order_relaxed)) {
                    return;
                }
                const auto now = std::chrono::steady_clock::now();
                if (now >= target) {
                    return;
                }
                auto step = std::chrono::duration_cast<std::chrono::nanoseconds>(target - now);
                const auto max_step = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::milliseconds(1));
                if (step > max_step) {
                    step = max_step;
                }
                std::this_thread::sleep_for(step);
            }
        }

        // Smooths issue bursts at small chunk sizes (a 128 KiB chunk at
        // 800 MiB/s is only 160 us apart) while keeping stop latency bounded.
        class Pacer {
        public:
            Pacer(uint64_t rate_bytes_per_sec, size_t chunk_hint)
                : rate_(rate_bytes_per_sec) {
                uint64_t granule = rate_ == 0 ? 0 : std::max<uint64_t>(chunk_hint, rate_ / 500ULL);
                granule_         = granule > 0 ? granule : 1;
                restart();
            }

            void restart() {
                started_   = std::chrono::steady_clock::now();
                issued_    = 0;
                next_pace_ = granule_;
            }

            void on_bytes(uint64_t bytes, const std::shared_ptr<std::atomic<bool>>& stop) {
                if (rate_ == 0) {
                    return;
                }
                issued_ += bytes;
                if (issued_ < next_pace_) {
                    return;
                }
                next_pace_ = issued_ + granule_;
                const auto target = started_ + std::chrono::nanoseconds(bytes_to_nanos(issued_, rate_));
                wait_until(target, stop);
            }

        private:
            uint64_t rate_;
            uint64_t granule_;
            std::chrono::steady_clock::time_point started_;
            uint64_t issued_    = 0;
            uint64_t next_pace_ = 0;
        };

#ifdef __linux__
        inline bool read_sysfs_u64(const std::string& path, uint64_t& value) {
            const int fd = open(path.c_str(), O_RDONLY);
            if (fd < 0) {
                return false;
            }
            char buf[64];
            const ssize_t n = read(fd, buf, sizeof(buf) - 1);
            close(fd);
            if (n <= 0) {
                return false;
            }
            buf[n]        = '\0';
            char* end     = nullptr;
            long long v   = std::strtoll(buf, &end, 10);
            if (end == buf || v < 0) {
                return false;
            }
            value = static_cast<uint64_t>(v);
            return true;
        }
#endif

        // posix_fadvise(WILLNEED) only pulls in the backing device's read-ahead
        // window per call, so size chunks from read_ahead_kb when readable.
        // override_env (KiB, 0 = auto) replaces the sysfs-derived chunk size.
        inline size_t chunk_bytes_for_file(const std::string& file_path,
                                           const char* override_env,
                                           size_t fallback = kFallbackChunkBytes) {
            size_t chunk = fallback;
            const uint64_t override_kb = override_env != nullptr ? env_u64(override_env, 0) : 0;
            if (override_kb > 0) {
                if (override_kb >= kMaxChunkBytes / 1024ULL) {
                    chunk = kMaxChunkBytes;
                } else {
                    chunk = static_cast<size_t>(override_kb * 1024ULL);
                }
            } else {
#ifdef __linux__
                struct stat st;
                if (stat(file_path.c_str(), &st) == 0) {
                    char path[160];
                    std::snprintf(path, sizeof(path), "/sys/class/bdi/%u:%u/read_ahead_kb",
                                  static_cast<unsigned>(major(st.st_dev)),
                                  static_cast<unsigned>(minor(st.st_dev)));
                    uint64_t kb = 0;
                    bool found  = read_sysfs_u64(path, kb) && kb > 0;
                    if (!found) {
                        std::snprintf(path, sizeof(path), "/sys/dev/block/%u:%u",
                                      static_cast<unsigned>(major(st.st_dev)),
                                      static_cast<unsigned>(minor(st.st_dev)));
                        char link[PATH_MAX];
                        const ssize_t n = readlink(path, link, sizeof(link) - 1);
                        if (n > 0) {
                            link[n] = '\0';
                            char resolved[PATH_MAX];
                            const std::string target =
                                link[0] == '/' ? std::string(link) : std::string("/sys/dev/block/") + link;
                            if (realpath(target.c_str(), resolved) != nullptr) {
                                std::string parent(resolved);
                                const size_t slash = parent.find_last_of('/');
                                if (slash != std::string::npos) {
                                    parent.resize(slash);
                                    found = read_sysfs_u64(parent + "/queue/read_ahead_kb", kb) && kb > 0;
                                }
                            }
                        }
                    }
                    if (found) {
                        if (kb >= kMaxChunkBytes / 1024ULL) {
                            chunk = kMaxChunkBytes;
                        } else {
                            chunk = static_cast<size_t>(kb * 1024ULL);
                        }
                    }
                }
#endif
            }
            chunk = std::max(chunk, kMinChunkBytes);
            chunk = std::min(chunk, kMaxChunkBytes);
            chunk &= ~(static_cast<size_t>(kPageBytes) - 1);
            return chunk > 0 ? chunk : kFallbackChunkBytes;
        }

        // Splits [offset, end) sequentially into chunks no larger than
        // chunk_bytes (a page multiple) whose page span stays inside one
        // read-ahead window. The first chunk of an unaligned range is shortened
        // to the next page boundary so its window is not one page too wide.
        inline size_t next_chunk_len(uint64_t offset, uint64_t end, size_t chunk_bytes) {
            if (offset >= end || chunk_bytes == 0) {
                return 0;
            }
            const uint64_t remaining = end - offset;
            size_t len               = remaining < chunk_bytes ? static_cast<size_t>(remaining) : chunk_bytes;
            const uint64_t misalign  = offset & (static_cast<uint64_t>(kPageBytes) - 1ULL);
            if (misalign != 0 && chunk_bytes > misalign) {
                const size_t max_len = chunk_bytes - static_cast<size_t>(misalign);
                if (len > max_len) {
                    len = max_len;
                }
            }
            return len;
        }

        // Request idle-class I/O for the calling thread so demand reads from
        // the active stage stay ahead in the block queue; advisory only.
        inline void set_idle_ioprio() {
#if defined(__linux__) && defined(__NR_ioprio_set)
            constexpr int kIoprioWhoProcess = 1;
            constexpr int kIoprioClassIdle  = 3;
            constexpr int kIoprioClassShift = 13;
            (void) syscall(__NR_ioprio_set, kIoprioWhoProcess, 0, kIoprioClassIdle << kIoprioClassShift);
#endif
        }

        // Owns one background prefetch worker and its stop flag. Startup and
        // shutdown publish under the same mutex so a concurrent stop cannot
        // slip between joining the old worker and publishing the new flag, and
        // two concurrent starts cannot assign over a joinable thread.
        struct WorkerState {
            std::thread worker;
            std::shared_ptr<std::atomic<bool>> stop;
            std::mutex mutex;

            template <typename StartFn>
            void restart(StartFn&& start_fn) {
                std::lock_guard<std::mutex> lock(mutex);
                if (stop) {
                    stop->store(true, std::memory_order_relaxed);
                }
                if (worker.joinable()) {
                    worker.join();
                }
                stop.reset();
                auto new_stop = std::make_shared<std::atomic<bool>>(false);
                stop          = new_stop;
                try {
                    worker = std::thread(std::forward<StartFn>(start_fn), new_stop);
                } catch (...) {
                    stop.reset();
                }
            }

            // Non-blocking: worker observes the flag at the next small chunk.
            void signal_stop() {
                std::lock_guard<std::mutex> lock(mutex);
                if (stop) {
                    stop->store(true, std::memory_order_relaxed);
                }
            }

            void join_worker() {
                std::lock_guard<std::mutex> lock(mutex);
                if (stop) {
                    stop->store(true, std::memory_order_relaxed);
                }
                if (worker.joinable()) {
                    worker.join();
                }
                stop.reset();
            }

            ~WorkerState() {
                join_worker();
            }
        };

        // Coordinates the text-encoder and diffusion prefetchers. When both
        // workers are active their hints share a single issue-rate window
        // (SD_PREFETCH_SHARED_RATE_MBPS, default 800 MiB/s, 0 = independent) so
        // overlapping prefetches cannot double the background I/O budget. An
        // optional session-wide byte cap (SD_PREFETCH_TOTAL_MB, default 0 =
        // per-prefetch budgets only, i.e. TE 2048 + DiT 512 MiB by default)
        // bounds hints issued across both modules of one init+conditioning
        // session; session bytes persist across the gap between the TE and
        // DiT workers until a new session begins. Leaked intentionally to
        // avoid static destruction ordering against worker threads at exit.
        class PrefetchCoordinator {
        public:
            static PrefetchCoordinator& instance() {
                static PrefetchCoordinator* coordinator = new PrefetchCoordinator();
                return *coordinator;
            }

            // Text-encoder prefetch opens a new init+conditioning session;
            // diffusion prefetch joins it when a TE prefetch ran (even if it
            // already finished), otherwise it starts a fresh session of its
            // own (TE disabled, or a later conditioning pass).
            void begin_session(int module) {
                std::lock_guard<std::mutex> lock(mutex_);
                if (module == kModuleTe) {
                    session_bytes_      = 0;
                    te_session_started_ = true;
                    return;
                }
                if (module == kModuleDit) {
                    if (!te_session_started_) {
                        session_bytes_ = 0;
                    }
                    te_session_started_ = false;
                }
            }

            void activate(int module) {
                std::lock_guard<std::mutex> lock(mutex_);
                if (module < 0 || module >= kModuleCount || active_[module]) {
                    return;
                }
                active_[module] = true;
                ++active_count_;
                active_count_atomic_.store(active_count_, std::memory_order_release);
                if (active_count_ >= 2) {
                    shared_start_ = std::chrono::steady_clock::now();
                    shared_bytes_ = 0;
                    shared_valid_ = true;
                }
            }

            void deactivate(int module) {
                std::lock_guard<std::mutex> lock(mutex_);
                if (module < 0 || module >= kModuleCount || !active_[module]) {
                    return;
                }
                active_[module] = false;
                if (active_count_ > 0) {
                    --active_count_;
                }
                active_count_atomic_.store(active_count_, std::memory_order_release);
                if (active_count_ < 2) {
                    shared_valid_ = false;
                    shared_bytes_ = 0;
                }
            }

            // Waits until `module`'s prefetch worker has stopped issuing (or
            // `stop` is signalled). Used to run the diffusion prefetch after
            // the text-encoder prefetch so early-hinted DiT pages are issued
            // close to the release of the encoder's own page-cache footprint.
            bool wait_for_module_idle(int module, const std::shared_ptr<std::atomic<bool>>& stop) {
                if (module < 0 || module >= kModuleCount) {
                    return true;
                }
                for (;;) {
                    if (stop->load(std::memory_order_relaxed)) {
                        return false;
                    }
                    {
                        std::lock_guard<std::mutex> lock(mutex_);
                        if (!active_[module]) {
                            return true;
                        }
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                }
            }

            // Returns true and waits if the shared overlap pacing applied.
            bool pace_if_shared(size_t bytes, const std::shared_ptr<std::atomic<bool>>& stop) {
                if (shared_rate_ == 0 || active_count_atomic_.load(std::memory_order_acquire) < 2) {
                    return false;
                }
                std::chrono::steady_clock::time_point target;
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    if (active_count_ < 2) {
                        return false;
                    }
                    if (!shared_valid_) {
                        shared_start_ = std::chrono::steady_clock::now();
                        shared_bytes_ = 0;
                        shared_valid_ = true;
                    }
                    shared_bytes_ += bytes;
                    target = shared_start_ + std::chrono::nanoseconds(bytes_to_nanos(shared_bytes_, shared_rate_));
                }
                wait_until(target, stop);
                return true;
            }

            // Consumes up to `want` bytes from the optional session budget and
            // returns the number of bytes allowed (== want when unlimited).
            size_t consume_total(size_t want) {
                if (total_cap_ == 0 || want == 0) {
                    return want;
                }
                std::lock_guard<std::mutex> lock(mutex_);
                if (session_bytes_ >= total_cap_) {
                    return 0;
                }
                const uint64_t remaining = total_cap_ - session_bytes_;
                const size_t allowed     = static_cast<size_t>(std::min<uint64_t>(want, remaining));
                session_bytes_ += allowed;
                return allowed;
            }

        private:
            PrefetchCoordinator()
                : shared_rate_(env_u64("SD_PREFETCH_SHARED_RATE_MBPS", 800) * 1024ULL * 1024ULL),
                  total_cap_(env_u64("SD_PREFETCH_TOTAL_MB", 0) * 1024ULL * 1024ULL) {}

            bool active_[kModuleCount] = {false, false};
            int active_count_          = 0;
            std::atomic<int> active_count_atomic_{0};
            bool shared_valid_         = false;
            bool te_session_started_   = false;
            std::chrono::steady_clock::time_point shared_start_;
            uint64_t shared_bytes_  = 0;
            uint64_t session_bytes_ = 0;
            uint64_t shared_rate_;
            uint64_t total_cap_;
            std::mutex mutex_;
        };

        class ModuleScope {
        public:
            ModuleScope(PrefetchCoordinator& coordinator, int module)
                : coordinator_(coordinator),
                  module_(module) {
                coordinator_.activate(module_);
            }

            ~ModuleScope() {
                coordinator_.deactivate(module_);
            }

        private:
            PrefetchCoordinator& coordinator_;
            int module_;
        };
    }  // namespace prefetch
}  // namespace sd

#endif  // __SD_CORE_WEIGHT_PREFETCH_COMMON_H__
