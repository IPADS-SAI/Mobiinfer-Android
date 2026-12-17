// MoE slot runtime: I/O thread pool, non-prime worker affinity, handoff trace,
// O_DIRECT/preadv read engine, read-merging, lookahead prefetch, and wave install.

#include "llama-moe-slot-impl.h"
#include "llama-thread-affinity.h"

#if defined(__linux__)
namespace llama_moe_detail {
namespace {
struct k8_io_rec {
    int32_t layer, expert, slot, slot_use, fam, group, local, per;
    uint64_t iov_base, iov_len, tensor_data, buf_base, buf_size;
};
k8_io_rec g_k8_io_ring[32];
std::atomic<uint32_t> g_k8_io_n{0};
std::atomic_flag g_k8_io_lock = ATOMIC_FLAG_INIT;
std::atomic<bool> g_k8_bt_enabled{false};

void moe_segv_backtrace(int sig, siginfo_t * si, void *) {
    char buf[2048];
    int n = snprintf(buf, sizeof(buf), "\n[moe-segv] sig=%d addr=%p\n", sig, si ? si->si_addr : nullptr);
    (void) !write(2, buf, (size_t) n);
    ggml_print_backtrace();
    uint32_t cnt = g_k8_io_n.load();
    for (uint32_t k = 0; k < 8 && k < cnt; ++k) {
        const auto & r = g_k8_io_ring[(cnt - 1 - k) % 32];
        n = snprintf(buf, sizeof(buf),
            "[moe-segv-k8] L=%d E=%d slot=%d use=%d fam=%d g=%d loc=%d per=%d iov=0x%llx len=%llu data=0x%llx base=0x%llx size=%llu\n",
            r.layer, r.expert, r.slot, r.slot_use, r.fam, r.group, r.local, r.per,
            (unsigned long long) r.iov_base, (unsigned long long) r.iov_len,
            (unsigned long long) r.tensor_data, (unsigned long long) r.buf_base,
            (unsigned long long) r.buf_size);
        (void) !write(2, buf, (size_t) n);
    }
    _exit(128 + sig);
}
} // namespace

bool k8_backtrace_enabled() {
    return g_k8_bt_enabled.load(std::memory_order_relaxed);
}

void k8_io_note(int layer, int expert, int slot, int slot_use, int fam, int group, int local, int per,
                const void * iov, size_t len, const ggml_tensor * t) {
    if (!k8_backtrace_enabled()) return;
    while (g_k8_io_lock.test_and_set(std::memory_order_acquire)) {}
    uint32_t i = g_k8_io_n.fetch_add(1, std::memory_order_relaxed) % 32;
    g_k8_io_ring[i] = { layer, expert, slot, slot_use, fam, group, local, per,
        (uint64_t)(uintptr_t) iov, (uint64_t) len, (uint64_t)(uintptr_t)(t ? t->data : nullptr),
        t && t->buffer ? (uint64_t)(uintptr_t) ggml_backend_buffer_get_base(t->buffer) : 0,
        t && t->buffer ? (uint64_t) ggml_backend_buffer_get_size(t->buffer) : 0 };
    g_k8_io_lock.clear(std::memory_order_release);
}

void moe_install_segv_backtrace(bool enabled) {
    if (!enabled) return;
    g_k8_bt_enabled.store(true, std::memory_order_relaxed);
    static bool installed = false;
    if (installed) return;
    installed = true;
    struct sigaction sa{};
    sa.sa_sigaction = moe_segv_backtrace;
    sa.sa_flags = SA_SIGINFO;
    sigaction(SIGSEGV, &sa, nullptr);
    sigaction(SIGABRT, &sa, nullptr);
}
} // namespace llama_moe_detail
#endif // __linux__

namespace llama_moe_detail {

static llama_moe::slot_manager::evict_policy map_evict_policy(llama_moe::config::evict_policy p) {
    switch (p) {
        case llama_moe::config::evict_policy::lfu:  return llama_moe::slot_manager::evict_policy::lfu;
        case llama_moe::config::evict_policy::lrfu: return llama_moe::slot_manager::evict_policy::lrfu;
        default:                                    return llama_moe::slot_manager::evict_policy::lru;
    }
}

evict_override parse_evict_spec(const char * v, const char * what) {
    const auto parsed = llama_moe::config::parse_evict_spec(v, what);
    if (!parsed.error.empty()) throw std::runtime_error(parsed.error);
    if (!parsed.warning.empty()) moe_log("%s: %s", what, parsed.warning.c_str());
    return {map_evict_policy(parsed.policy), parsed.decay};
}

evict_override evict_policy_from_cfg(const llama_moe_env_config & cfg) {
    return parse_evict_spec(cfg.evict_raw.empty() ? nullptr : cfg.evict_raw.c_str(), "LLAMA_MOE_EVICT");
}

std::unordered_map<int32_t, evict_override> evict_layers_from_cfg(const llama_moe_env_config & cfg) {
    std::unordered_map<int32_t, evict_override> out;
    const auto parsed = llama_moe::config::parse_evict_layers(
        cfg.evict_layers_raw.empty() ? nullptr : cfg.evict_layers_raw.c_str());
    if (!parsed.error.empty()) throw std::runtime_error(parsed.error);
    for (const auto & warning : parsed.warnings) {
        moe_log("LLAMA_MOE_EVICT_LAYERS: %s", warning.c_str());
    }
    for (const auto & kv : parsed.layers) {
        out[kv.first] = {map_evict_policy(kv.second.policy), kv.second.decay};
    }
    return out;
}

std::atomic<bool> g_o_direct_ok{false};

namespace {

// Zero-copy direct-to-target O_DIRECT auto-probe state:
//   0 = untested, 1 = supported (e.g. non-PFNMAP host/anon buffer), 2 = unsupported (e.g. Android GKI ION/dma-heap VM_PFNMAP)
std::atomic<int> g_o_direct_target_state{0};

// Runtime behavior flags synced from llama_moe_env_config for lookahead_expert_prefetch
// without altering llama-moe-slot-impl.h layout.
std::atomic<bool> g_prefetch_cancel_stale{true};
std::atomic<bool> g_io_demand_priority{true};

// Thread-local wave unit count hint for sub-expert split selection.
thread_local int  tl_io_wave_units    = 1;
thread_local bool tl_allow_pool_split = false;

struct scoped_wave_units {
    int prev;
    explicit scoped_wave_units(int units) : prev(tl_io_wave_units) {
        tl_io_wave_units = std::max(1, units);
    }
    ~scoped_wave_units() { tl_io_wave_units = prev; }
};

struct scoped_pool_split {
    bool prev;
    explicit scoped_pool_split(bool allow) : prev(tl_allow_pool_split) {
        tl_allow_pool_split = allow;
    }
    ~scoped_pool_split() { tl_allow_pool_split = prev; }
};

#if defined(__linux__)
// Cached homogeneous Performance non-Prime CPU topology for 3-tier SoCs (Prime > Perf > Little).
// Keeps urgent demand moe-io off Prime cores AND off Little cores so no demand thread
// becomes a chronic Little-core tail straggler.
struct non_prime_perf_topology {
    static constexpr int kMaxCpus = 64;
    cpu_set_t mask;
    int       perf_count = 0;

    non_prime_perf_topology() {
        CPU_ZERO(&mask);
        const long conf_cpus = sysconf(_SC_NPROCESSORS_CONF);
        if (conf_cpus < 6 || conf_cpus > kMaxCpus || conf_cpus > CPU_SETSIZE) {
            return;
        }
        long freqs[kMaxCpus] = { 0 };
        for (int c = 0; c < (int) conf_cpus; ++c) {
            char path[128];
            std::snprintf(path, sizeof(path),
                          "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", c);
            FILE * fp = std::fopen(path, "rb");
            if (!fp) return;
            long f = 0;
            const bool ok = (std::fscanf(fp, "%ld", &f) == 1 && f > 0);
            std::fclose(fp);
            if (!ok) return;
            freqs[c] = f;
        }
        bool is_perf[kMaxCpus] = { false };
        perf_count = llama_classify_non_prime_perf_freqs(freqs, (int) conf_cpus, is_perf);
        if (perf_count > 0) {
            for (int c = 0; c < (int) conf_cpus; ++c) {
                if (is_perf[c]) CPU_SET(c, &mask);
            }
        }
    }
};

void pin_demand_to_non_prime_perf_if_heterogeneous() {
    static const non_prime_perf_topology topo;
    if (topo.perf_count < 3) return;
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) return;
    cpu_set_t effective;
    CPU_ZERO(&effective);
    CPU_AND(&effective, &topo.mask, &allowed);
    if (CPU_COUNT(&effective) >= 3) {
        (void) sched_setaffinity(0, sizeof(effective), &effective);
    }
}
#endif // defined(__linux__)

} // namespace

// Keep MoE UFS I/O & prefetch worker threads off heterogeneous prime cores so
// foreground UI / render threads never get preempted by background flash reads.
// Urgent DSP-blocking demand workers (`moe-io`) run at nice=0 and prefer homogeneous
// non-Prime Performance cores (avoiding Little-core stragglers on 3-tier SoCs), while
// speculative background prefetch workers (`moe-prefetch`) follow LLAMA_MOE_IO_NICE (default 0).
void moe_set_io_demand_priority(bool enabled) {
    g_io_demand_priority.store(enabled, std::memory_order_relaxed);
}

void moe_configure_io_worker_thread(const char * thread_name, bool pin_non_prime, int io_nice) {
    const bool is_demand = thread_name && std::strcmp(thread_name, "moe-io") == 0;
    const bool demand_prio = is_demand && g_io_demand_priority.load(std::memory_order_relaxed);
    const int effective_nice = demand_prio ? 0 : io_nice;
    (void) llama_configure_worker_thread_explicit(thread_name, pin_non_prime, effective_nice);
#if defined(__linux__)
    if (demand_prio && pin_non_prime) {
        pin_demand_to_non_prime_perf_if_heterogeneous();
    }
#endif
}

int64_t now_ns() {
#ifndef _WIN32
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t) ts.tv_sec * 1000000000LL + ts.tv_nsec;
#else
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
#endif
}


// Xcode 能抓住 stderr（和 [MBMtmd] 一样）。llama-cli 的 callback 会吞掉纯 LLAMA_LOG_INFO。
void moe_log(const char * fmt, ...) {
    char buf[2048];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    fprintf(stderr, "[moe-ssd] %s\n", buf);
    fflush(stderr);
    LLAMA_LOG_INFO("[moe-ssd] %s\n", buf);
}

q4_self_io q4_read_self_io() {
    q4_self_io out;
#if defined(__linux__)
    FILE * f = std::fopen("/proc/self/io", "r");
    if (!f) {
        return out;
    }
    char key[32];
    unsigned long long value = 0;
    while (std::fscanf(f, "%31s %llu", key, &value) == 2) {
        if (std::strcmp(key, "rchar:") == 0) out.rchar = (uint64_t) value;
        else if (std::strcmp(key, "read_bytes:") == 0) out.read_bytes = (uint64_t) value;
        else if (std::strcmp(key, "syscr:") == 0) out.syscr = (uint64_t) value;
    }
    std::fclose(f);
    out.ok = true;
#endif
    return out;
}

// K8-PREMAP 专用日志：**单写 stderr**（只 fprintf + fflush，不调 LLAMA_LOG_INFO）。
// moe_log 在默认 log callback 下同一行会在 stderr 出现两次（E1 artifacts 里
// `K8-RECLAIM init` 40 层 = 80 行）；设备 runner（dsh-w80-premap-run.sh）按
// "K8-PREMAP begin 恰好 1 次 / 每个 backing 恰好 1 条 result=1" 解析，双写会被
// 判成 begin=2、dups=320。与 moe_profile_log 同样的单写策略。
LLAMA_ATTRIBUTE_FORMAT(1, 2)
void k8_premap_log(const char * fmt, ...) {
    char buf[768];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    fprintf(stderr, "[moe-ssd] %s\n", buf);
    fflush(stderr);
}

// ── P0 观测：resize 分阶段计时与内存账本（默认关闭）──────────────────────
bool moe_resize_profile() {
    return llama_moe::env::live_resize_profile();
}

void moe_profile_log(const char * fmt, ...) {
    char buf[4096];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    fprintf(stderr, "[moe-p0] %s\n", buf);
    fflush(stderr);
}

// 进程打开的 fd 数（P1a：逐 resize 泄漏观测）。失败返回 -1。
int moe_count_fds() {
#ifndef _WIN32
    DIR * d = opendir("/proc/self/fd");
    if (!d) {
        return -1;
    }
    int n = 0;
    while (readdir(d)) {
        ++n;
    }
    closedir(d);
    // opendir("/proc/self/fd") 的目录 fd 自身 + "."/".." 共 3 项，不属于进程资源。
    return n >= 3 ? n - 3 : n;
#else
    return -1;
#endif
}

// 读 /proc 里的单个数值；失败返回 -1。只在 profile 打开的冷路径调用。
long moe_read_proc_value(const char * path, const char * key) {
    FILE * f = fopen(path, "r");
    if (!f) {
        return -1;
    }
    char line[256];
    long v = -1;
    const size_t klen = strlen(key);
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, key, klen) != 0) {
            continue;
        }
        char * p = strchr(line, ':');
        if (!p) {
            continue;
        }
        v = strtol(p + 1, nullptr, 10);
        break;
    }
    fclose(f);
    return v;
}

// 压力控制器的时钟（微秒）。LLAMA_MOE_TEST_CLOCK_MS=<ms> 覆盖为固定值，只用于
// 主机/设备上的冷却测试（注入"0 和 1 ms 都在冷却内、2 ms 冷却刚过"这类序列）。
int64_t pressure_now_us() {
    int64_t ms = 0;
    if (llama_moe::env::live_test_clock_ms(ms)) {
        return ms * 1000;
    }
    return now_ns() / 1000;
}

// MemAvailable（KB）。LLAMA_MOE_TEST_MEMAVAIL_KB 覆盖 /proc 读数（压力测试）。
long pressure_read_avail_kb() {
    long kb = 0;
    if (llama_moe::env::live_test_memavail_kb(kb)) {
        return kb;
    }
    return moe_read_proc_value("/proc/meminfo", "MemAvailable");
}

thread_local moe_handoff_thread_context handoff_thread = {nullptr, {0, 0, -1, 0, "other"}, -1, -1};

bool probe_o_direct(const std::string & path) {
#ifdef O_DIRECT
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
    if (fd < 0) {
        moe_log("O_DIRECT: off（open %s 失败: %s）", path.c_str(), std::strerror(errno));
        return false;
    }
    void * buf = nullptr;
    if (posix_memalign(&buf, 4096, 4096) != 0) {
        close(fd);
        return false;
    }
    const ssize_t n = pread(fd, buf, 4096, 0);
    const int saved = errno;
    free(buf);
    close(fd);
    if (n != 4096) {
        moe_log("O_DIRECT: off（4 KiB 对齐探测 rc=%zd errno=%s）",
                n, n < 0 ? std::strerror(saved) : "short");
        return false;
    }
    moe_log("O_DIRECT: on（对齐探测通过；读进 4 KiB 对齐 scratch 再 memcpy 到 slot）");
    return true;
#else
    GGML_UNUSED(path);
    moe_log("O_DIRECT: off（平台没有 O_DIRECT）");
    return false;
#endif
}

void lookahead_expert_prefetch::init(int32_t slots, int32_t experts, int32_t last_moe,
          const llama_moe_env_config & env,
          std::function<read_result(int, int, int, bool, llama_moe::slot_manager::ticket)> fn, moe_handoff_trace * trace_sink) {
#if defined(__linux__)
    moe_install_segv_backtrace(env.sigsegv_bt);
#endif
    io_pool.configure(env);
    g_prefetch_cancel_stale.store(env.prefetch_cancel_stale, std::memory_order_relaxed);
    g_io_demand_priority.store(env.io_demand_priority, std::memory_order_relaxed);
    pin_non_prime_cfg = env.pin_non_prime;
    io_nice_cfg       = env.io_nice;
    handoff = trace_sink;
    n_slots = slots;
    n_expert = experts;
    last_moe_layer = last_moe;
    refresh = env.prefetch_refresh();
    refresh_schedule.resize((size_t) last_moe + 1);
    static_assert(kMaxDepth == llama_moe::prefetch_schedule::max_reads, "prefetch budget width changed");
    read_fn = std::move(fn);
    timing_enabled = env.prefetch_timing;
    trace_enabled  = env.prefetch_trace;
    timings.resize((size_t) last_moe + 1);
    ready = true;

    int want = 0;
    if (env.lookahead_prefetch) {
        want = env.lookahead_depth_present ? env.lookahead_depth : 8;
    } else {
        moe_log("lookahead-prefetch: off (LLAMA_MOE_LOOKAHEAD_PREFETCH=%s)",
                env.lookahead_prefetch_raw.empty() ? "unset" : env.lookahead_prefetch_raw.c_str());
    }
    read_n    = env.prefetch_read;
    queue_cap = env.prefetch_queue;
    n_worker  = env.prefetch_workers > 0 ? env.prefetch_workers : env.io_threads;
    set_depth(want);
    if (read_n < 0 || read_n > depth) {
        read_n = depth;                     // 默认与 depth 一致（旧行为）
    }
}


void lookahead_expert_prefetch::set_depth(int32_t want) {
    if (!ready) {
        return;
    }
    const int32_t configured = want;
    want = llama_moe_slot_runtime::normalize_prefetch_depth(n_slots, want);
    if (configured > 0 && want == 0) {
        moe_log("lookahead-prefetch: off, bank %d too small for depth %d", (int) n_slots, (int) configured);
    }
    const int32_t cur = enabled ? depth : 0;
    if (want == cur && (want == 0 || !workers.empty())) {
        return;
    }

    {
        std::unique_lock<std::mutex> lk(mtx);
        cv_done.wait(lk, [this]() { return !queue.empty() ? false : jobs.empty(); });
        arm_layer = -1;
        arm_n = 0;
        if (want > 0) {
            depth = want;
            enabled = true;
        } else {
            enabled = false;
        }
    }

    if (enabled && workers.empty()) {
        quit = false;
        const int32_t n = std::max(1, n_worker);
        try {
            for (int32_t i = 0; i < n; ++i) workers.emplace_back([this]() {
                moe_configure_io_worker_thread("moe-prefetch", pin_non_prime_cfg, io_nice_cfg);
                worker_loop();
            });
        } catch (...) { stop(); throw; }
    }

    if (enabled) {
        moe_log("lookahead-prefetch: on depth=%d reserved=[%d,%d) workers=%d queue_cap=%d",
                (int) depth, (int) slot_floor(), (int) n_slots,
                (int) workers.size(), (int) queue_cap);
    } else {
        moe_log("lookahead-prefetch: off (depth=0)");
    }
}


void lookahead_expert_prefetch::stop() {
    {
        std::lock_guard<std::mutex> lk(mtx);
        quit = true;
    }
    cv_go.notify_all();
    for (auto & t : workers) {
        if (t.joinable()) {
            t.join();
        }
    }
    workers.clear();
    enabled = false;
}


void lookahead_expert_prefetch::drain() {
    if (!enabled) {
        return;
    }
    std::unique_lock<std::mutex> lk(mtx);
    cv_done.wait(lk, [this]() { return queue.empty() && jobs.empty(); });
    arm_layer = -1;
    arm_n = 0;
}


void lookahead_expert_prefetch::report() const {
    if (n_armed.load(std::memory_order_relaxed) == 0) {
        return;
    }
    const uint64_t armed = n_armed.load(std::memory_order_relaxed);
    const uint64_t hits = n_hits.load(std::memory_order_relaxed);
    const uint64_t preds = armed * (uint64_t) depth;
    if (window_mode) {
        // 窗口模式下命中由窗口 LRU 负责统计（cache-summary 的 window_hit），
        // `n_hits` 在这里**结构性恒为 0**（老实现也如此）。打「0.0%」会误导，
        // 所以明确写 n/a 并指向真正的计数器。
        moe_log("lookahead-prefetch: armed=%llu hits=n/a（窗口模式，命中看 cache-summary 的 window_hit）"
                " read=%llu published=%llu",
            (unsigned long long) armed,
            (unsigned long long) n_pred_read.load(),
            (unsigned long long) n_pred_published.load());
        return;
    }
    moe_log("lookahead-prefetch: armed=%llu hits=%llu (%.1f%% of predictions)",
        (unsigned long long) armed,
        (unsigned long long) hits,
        preds ? 100.0 * (double) hits / (double) preds : 0.0);
}


void lookahead_expert_prefetch::observe_demand(int layer, uint64_t epoch, int rows) {
    if (refresh) {
        cancel_refresh_tasks([&](const task & t) {
            return llama_moe::prefetch_schedule::due(t.epoch, t.layer, epoch, layer);
        }, true);
    } else if (enabled && g_prefetch_cancel_stale.load(std::memory_order_relaxed) &&
               queued_count.load(std::memory_order_acquire) > 0) {
        // Even when refresh=0 (default), cancel queued FIFO prefetch tasks that are
        // already due/expired once demand reaches (epoch, layer). Prevents wasted
        // UFS reads and st.mutex contention for layers that have already arrived.
        std::vector<task> removed_managed;
        {
            std::lock_guard<std::mutex> lock(mtx);
            if (!queue.empty()) {
                size_t managed_stale = 0;
                for (const auto & t : queue) {
                    const bool stale = t.to_window
                        ? llama_moe::prefetch_schedule::due(t.epoch, t.layer, epoch, layer)
                        : llama_moe::prefetch_schedule::earlier(t.epoch, t.layer, epoch, layer);
                    if (stale && t.request && cancel_fn) {
                        ++managed_stale;
                    }
                }
                if (managed_stale > 0) {
                    removed_managed.reserve(managed_stale);
                }
                for (auto it = queue.begin(); it != queue.end(); ) {
                    const bool stale = it->to_window
                        ? llama_moe::prefetch_schedule::due(it->epoch, it->layer, epoch, layer)
                        : llama_moe::prefetch_schedule::earlier(it->epoch, it->layer, epoch, layer);
                    if (!stale) {
                        ++it;
                        continue;
                    }
                    const task t = *it;
                    it = queue.erase(it);
                    if (t.request && cancel_fn) {
                        removed_managed.push_back(t);
                    } else {
                        ++refresh_cancelled;
                        ++refresh_expired;
                        n_pred_skipped.fetch_add(1, std::memory_order_relaxed);
                        if (handoff) {
                            handoff->emit("PREFETCH_EXPIRE",
                                handoff_request({t.job, t.epoch, t.layer, t.rows, "prefetch", 0,
                                                 t.to_window ? "window" : "bank"}, t.request),
                                t.expert, t.slot, 0);
                        }
                        auto jit = jobs.find(t.job);
                        if (jit != jobs.end() && --jit->second.remaining == 0) {
                            const auto done = jit->second;
                            jobs.erase(jit);
                            --pending_jobs;
                            if (timing_enabled && done.layer >= 0 && (size_t) done.layer < timings.size()) {
                                ++timings[(size_t) done.layer].jobs;
                            }
                            if (handoff) {
                                handoff->emit("JOB_DONE", {done.id, done.epoch, done.layer, done.rows, "prefetch", 0,
                                                           done.to_window ? "window" : "bank"});
                            }
                            cv_done.notify_all();
                        }
                    }
                }
                sync_queued_count_locked();
            }
        }
        if (!removed_managed.empty()) {
            std::exception_ptr error;
            for (const auto & t : removed_managed) {
                bool cancelled = false;
                try { cancelled = cancel_fn(t.layer, t.request); }
                catch (...) { if (!error) error = std::current_exception(); }
                std::lock_guard<std::mutex> lock(mtx);
                if (cancelled) {
                    ++refresh_cancelled;
                    ++refresh_expired;
                }
                n_pred_skipped.fetch_add(1, std::memory_order_relaxed);
                if (handoff) {
                    handoff->emit("PREFETCH_EXPIRE",
                        handoff_request({t.job, t.epoch, t.layer, t.rows, "prefetch", 0, "window"}, t.request),
                        t.expert, t.request.slot, cancelled ? 0 : -1);
                }
                finish_refresh_task_locked(t);
            }
            if (error) std::rethrow_exception(error);
        }
    }
    if (!timing_enabled || layer < 0 || layer >= (int) timings.size()) return;
    const int64_t demand_ns = now_ns();
    std::lock_guard<std::mutex> lk(mtx);
    auto & t = timings[(size_t) layer];
    if (t.arm_ns > 0 && t.epoch == epoch) {
        // 本层还有 task 没读完 = 迟到（老的判定是「唯一的那个 job 还在跑」，
        // 现在队列里可能有多个 job，所以按**本层**是否还有剩余任务判）。
        bool still_pending = false;
        for (const auto & kv : jobs) {
            if (kv.second.layer == layer) { still_pending = true; break; }
        }
        if (trace_enabled) {
            moe_log("prefetch-demand: layer=%d epoch=%llu rows=%d window_us=%.3f late=%d",
                    layer, (unsigned long long) epoch, rows, (demand_ns - t.arm_ns) / 1000.0,
                    (int) still_pending);
        }
        t.overlap_ns += std::max<int64_t>(0, demand_ns - t.arm_ns);
        t.overlap_n++;
        if (still_pending) t.late_n++;
        t.arm_ns = 0;
    }
}


void lookahead_expert_prefetch::report_completed() const {
    moe_log("prefetch-refresh-summary: enabled=%d plans=%llu near_updates=%llu far_created=%llu near_created=%llu cancelled=%llu expired=%llu queued_reprioritized=%llu",
            (int) refresh, (unsigned long long) refresh_plans, (unsigned long long) refresh_near_updates,
            (unsigned long long) refresh_far_created, (unsigned long long) refresh_near_created,
            (unsigned long long) refresh_cancelled, (unsigned long long) refresh_expired,
            (unsigned long long) refresh_reprioritized);
    moe_log("prefetch-summary: read=%llu published=%llu discarded=%llu skipped=%llu errors=%llu",
            (unsigned long long) n_pred_read.load(),
            (unsigned long long) n_pred_published.load(),
            (unsigned long long) n_pred_discarded.load(),
            (unsigned long long) n_pred_skipped.load(),
            (unsigned long long) n_pred_errors.load());
    if (!timing_enabled) return;
    for (size_t layer = 0; layer < timings.size(); ++layer) {
        const auto & t = timings[layer];
        if (!t.jobs && !t.overlap_n) continue;
        // 口径（老版本没写清，容易被误读）：
        //   overlap_samples = 需求观测次数（**per-hop**，一层一次）
        //   late_demands    = 其中「需求到达时本层还有 task 没读完」的次数（per-hop，
        //                     老实现叫 late_jobs，是 per-job，口径已变）
        //   jobs            = 完成的任务组数（per-job）  read_experts = 实际读的专家数（per-task）
        moe_log("prefetch-timing: layer=%zu overlap_samples=%llu overlap_mean_us=%.3f "
                "late_demands=%llu read_jobs=%llu read_experts=%llu read_us_per_expert=%.3f",
                layer, (unsigned long long) t.overlap_n,
                t.overlap_n ? t.overlap_ns / (1000.0 * t.overlap_n) : 0.0,
                (unsigned long long) t.late_n, (unsigned long long) t.jobs,
                (unsigned long long) t.reads,
                t.reads ? t.read_wall_ns / (1000.0 * t.reads) : 0.0);
    }
}


void lookahead_expert_prefetch::take(int32_t layer, std::vector<hit> & out) {
    if (!enabled || window_mode) {
        // In window_mode, workers publish directly into target layer windows and
        // arm_layer/arm_n are never read, so skip locking lookahead.mtx completely.
        return;
    }
    std::unique_lock<std::mutex> lk(mtx);

    // 乒乓模式：worker 写尾部专用区 [slot_floor, n_slots)，主路径只用
    // [0, slot_floor)（见 process() 里 alloc_hi = slot_floor），两者**不重叠**，
    // 所以不需要等 worker。
    //
    // 以前这里无条件 cv_done.wait()，等的是**整批 K 个专家**（含主路径根本
    // 不需要的那些）。实测代价很大：K=8 时每 token 白等 54.6ms、K=16 时 259ms
    // —— 比整步还长，直接把预读的收益吃光。
    // 现在改成：**只接受已经完成、且正是本层**的预读结果；没好的就跳过，
    // 主路径按未命中正常读（本来也要读）。
    if (!jobs.empty()) {
        // 结果还没好。arm_layer 仍是上一次的值，下面的一致性检查会拦住它。
        return;
    }
    if (arm_layer != layer || arm_n <= 0) {
        arm_layer = -1;
        arm_n = 0;
        return;
    }
    const int32_t base = bank_base(arm_bank);
    for (int k = 0; k < arm_n; ++k) {
        out.push_back({ arm_expert[k], base + k });
    }
    arm_layer = -1;
    arm_n = 0;
}


void lookahead_expert_prefetch::finish_refresh_task_locked(const task & t) {
    auto it = jobs.find(t.job);
    if (it == jobs.end() || it->second.remaining <= 0) throw std::logic_error("unbalanced refreshed prefetch job");
    if (--it->second.remaining) return;
    const auto done = it->second;
    jobs.erase(it); --pending_jobs;
    if (timing_enabled) ++timings[(size_t) done.layer].jobs;
    if (handoff) handoff->emit("JOB_DONE", {t.job, done.epoch, done.layer, done.rows, "prefetch", 0, "window"});
    cv_done.notify_all();
}


void lookahead_expert_prefetch::refreshed_predictions_into(int32_t layer, uint64_t epoch, std::vector<int32_t> & out) {
    std::lock_guard<std::mutex> lock(mtx);
    const auto * p = refresh_schedule.find(layer, epoch);
    if (p) {
        out.assign(p->experts.begin(), p->experts.begin() + p->spent);
    } else {
        out.clear();
    }
}


bool lookahead_expert_prefetch::arm_refreshed(int32_t layer, const std::vector<int32_t> & pred, uint64_t epoch, int rows, bool near,
                                              std::vector<int32_t> * out_armed) {
    auto context = moe_handoff_context{0, epoch, layer, rows, "prefetch", 0, "window"};
    moe_handoff_arm_span arm_span(handoff, context);
    auto fill_out_armed_locked = [&]() {
        if (!out_armed) return;
        const auto * p = refresh_schedule.find(layer, epoch);
        if (p) {
            out_armed->assign(p->experts.begin(), p->experts.begin() + p->spent);
        } else {
            out_armed->clear();
        }
    };
    std::unique_lock<std::mutex> lock(mtx);
    if (near) {
        if (!refresh_schedule.refine(layer, epoch)) return false;
        ++refresh_near_updates;
    } else {
        if (!refresh_schedule.begin(layer, epoch, read_n)) return false;
        ++refresh_plans;
    }
    if (handoff) handoff->emit(near ? "REFRESH_NEAR" : "REFRESH_PLAN", context, -1, -1,
        refresh_schedule.allowance(layer, epoch, near));
    if (near && !queue.empty()) {
        // Check under the existing lock whether any queued task for (layer, epoch) is obsolete;
        // only drop mtx and run cancel_refresh_tasks when an actual cancellation is needed.
        const bool need_cancel = std::any_of(queue.begin(), queue.end(), [&](const task & t) {
            return t.request && t.epoch == epoch && t.layer == layer &&
                   std::find(pred.begin(), pred.end(), t.expert) == pred.end();
        });
        if (need_cancel) {
            lock.unlock();
            cancel_refresh_tasks([&](const task & t) {
                return t.epoch == epoch && t.layer == layer && std::find(pred.begin(), pred.end(), t.expert) == pred.end();
            }, false);
            lock.lock();
        }
    }

    const int32_t limit = refresh_schedule.allowance(layer, epoch, near);
    if (!enabled || quit || !limit || pred.empty()) {
        fill_out_armed_locked();
        return true;
    }
    if (handoff) handoff->emit("ARM_ATTEMPT", context);
    auto existing = std::find_if(jobs.begin(), jobs.end(), [&](const auto & entry) {
        return entry.second.to_window && entry.second.layer == layer && entry.second.epoch == epoch;
    });
    const bool new_job = existing == jobs.end();
    if (new_job && pending_jobs >= std::max(1, queue_cap)) {
        ++n_arm_skipped;
        if (handoff) handoff->emit("ARM_SKIP", context, -1, -1, pending_jobs);
        fill_out_armed_locked();
        return true;
    }
    const uint64_t id = new_job ? next_job++ : existing->first;
    context.job_id = id;
    arm_span.accept();
    const int64_t submitted_ns = timing_enabled || (handoff && handoff->enabled()) ? now_ns() : 0;
    if (new_job) {
        job_meta job; job.layer = layer; job.epoch = epoch; job.rows = rows;
        job.arm_ns = submitted_ns; job.to_window = true;
        job.id = id;
        jobs.emplace(id, job); ++pending_jobs;
        // In refresh mode these two markers carry the admission upper
        // bound, not a byte/task count. REFRESH_ENQUEUE is the actual ledger.
        if (handoff) {
            handoff->emit("ARM_ACCEPT", context, -1, -1, limit);
            handoff->emit("JOB_BEGIN", context, -1, -1, limit);
        }
    }
    // This submission guard prevents a far worker from erasing a job while
    // near registration temporarily releases mtx to enter the layer mutex.
    ++jobs.at(id).remaining;
    const auto * plan = refresh_schedule.find(layer, epoch);
    const auto prior = *plan;
    lock.unlock();

    std::array<task, kMaxDepth> tasks;
    int32_t count = 0;
    try {
        std::array<int32_t, kMaxDepth> seen{};
        int32_t seen_count = 0;
        std::mutex * tgt_mtx = (layer_mutex_fn && enqueue_unlocked_fn) ? layer_mutex_fn(layer) : nullptr;
        std::unique_lock<std::mutex> layer_lk;
        if (tgt_mtx) {
            layer_lk = std::unique_lock<std::mutex>(*tgt_mtx);
        }
        for (int32_t expert : pred) {
            if (count >= limit) break;
            if (expert < 0 || expert >= n_expert ||
                std::find(prior.experts.begin(), prior.experts.begin() + prior.spent, expert) != prior.experts.begin() + prior.spent) continue;
            // The prediction is already deduplicated by the caller; retain
            // this bounded check for direct callers without heap allocation.
            if (std::find(seen.begin(), seen.begin() + seen_count, expert) != seen.begin() + seen_count) continue;
            const auto registered = tgt_mtx
                ? enqueue_unlocked_fn(layer, expert, epoch, id, rows)
                : enqueue_fn(layer, expert, epoch, id, rows);
            if (registered.action != llama_moe::slot_manager::outcome::created) continue;
            seen[(size_t) seen_count++] = expert;
            tasks[(size_t) count++] = task{layer, -1, true, expert, id, submitted_ns, epoch, rows, registered.request};
        }
        if (layer_lk.owns_lock()) {
            layer_lk.unlock();
        }
        lock.lock();
        if (quit) throw std::runtime_error("MoE prefetch stopped during refresh");
        auto & job = jobs.at(id);
        if (job.n + count > kMaxDepth) throw std::logic_error("refreshed prefetch job exceeds its read budget");
        size_t pushed = 0;
        try {
            for (int i = 0; i < count; ++i) {
                queue.push_back(tasks[(size_t) i]); ++pushed;
                if (handoff && handoff->enabled()) {
                    const auto & t = tasks[(size_t) i];
                    handoff->emit("QUEUE_ENQUEUE", handoff_request(context, t.request),
                        t.expert, t.request.slot, (int32_t) queue.size());
                }
            }
        } catch (...) {
            while (pushed) { queue.pop_back(); --pushed; }
            sync_queued_count_locked();
            throw;
        }
        sync_queued_count_locked();
        for (int i = 0; i < count; ++i) {
            const auto & t = tasks[(size_t) i];
            refresh_schedule.created(layer, epoch, t.expert);
            job.expert[job.n++] = t.expert;
            if (handoff) handoff->emit("REFRESH_ENQUEUE", handoff_request(context, t.request),
                t.expert, t.request.slot, near ? 1 : 0);
        }
        job.remaining += count;
        if (near) refresh_near_created += count; else refresh_far_created += count;
        if (timing_enabled) { timings[(size_t) layer].epoch = epoch; timings[(size_t) layer].arm_ns = submitted_ns; }
        ++n_armed;
        finish_refresh_task_locked(task{layer, -1, true, -1, id, submitted_ns, epoch, rows, {}});
        fill_out_armed_locked();
        lock.unlock();
        if (count == 1) {
            cv_go.notify_one();
        } else if (count > 1) {
            cv_go.notify_all();
        }
    } catch (...) {
        const auto error = std::current_exception();
        if (lock.owns_lock()) lock.unlock();
        for (int i = 0; i < count; ++i) {
            try { cancel_fn(layer, tasks[(size_t) i].request); } catch (...) {}
        }
        lock.lock();
        if (handoff) handoff->emit("REFRESH_SUBMIT_FAILED", context, -1, -1, -1);
        finish_refresh_task_locked(task{layer, -1, true, -1, id, submitted_ns, epoch, rows, {}});
        lock.unlock(); cv_done.notify_all();
        std::rethrow_exception(error);
    }
    return true;
}


bool lookahead_expert_prefetch::arm_managed(int32_t layer, const std::vector<int32_t> & pred, uint64_t epoch, int rows) {
    moe_handoff_context context = {0, epoch, layer, rows, "prefetch", 0, "window"};
    if (!enabled || layer < 1 || layer > last_moe_layer || pred.empty()) {
        if (handoff) handoff->emit("ARM_SKIP_INVALID", context);
        return false;
    }
    if (read_n <= 0) {
        ++n_predict_only;
        if (handoff) handoff->emit("ARM_SKIP_PREDICT_ONLY", context);
        return false;
    }
    job_meta job;
    std::unique_lock<std::mutex> lock(mtx);
    if (pending_jobs >= std::max(1, queue_cap)) {
        ++n_arm_skipped;
        if (handoff) handoff->emit("ARM_SKIP", context, -1, -1, pending_jobs);
        return false;
    }
    if (arm_seen.size() != (size_t) n_expert) {
        arm_seen.resize((size_t) n_expert);
    }
    if (!arm_seen.empty()) {
        std::memset(arm_seen.data(), 0, arm_seen.size());
    }
    for (int32_t expert : pred) {
        if (job.n >= read_n) break;
        if (expert < 0 || expert >= n_expert || arm_seen[(size_t) expert]) continue;
        arm_seen[(size_t) expert] = 1; job.expert[job.n++] = expert;
    }
    if (!job.n) return false;
    for (int k = job.n; k < kMaxDepth; ++k) job.expert[k] = -1;
    job.layer = layer; job.epoch = epoch; job.rows = rows; job.to_window = true;
    job.arm_ns = timing_enabled || (handoff && handoff->enabled()) ? now_ns() : 0;
    const uint64_t id = next_job++;
    job.id = id;
    context.job_id = id;
    jobs.emplace(id, job); ++pending_jobs;
    if (handoff) { handoff->emit("ARM_ACCEPT", context, -1, -1, job.n); handoff->emit("JOB_BEGIN", context, -1, -1, job.n); }
    lock.unlock();

    std::array<task, kMaxDepth> tasks;
    int count = 0;
    try {
        // No queue mutex is held while the layer authority registers or
        // coalesces requests. Queued entries reserve no physical memory.
        std::mutex * tgt_mtx = (layer_mutex_fn && enqueue_unlocked_fn) ? layer_mutex_fn(layer) : nullptr;
        std::unique_lock<std::mutex> layer_lk;
        if (tgt_mtx) {
            layer_lk = std::unique_lock<std::mutex>(*tgt_mtx);
        }
        for (int k = 0; k < job.n; ++k) {
            const auto registered = tgt_mtx
                ? enqueue_unlocked_fn(layer, job.expert[k], epoch, id, rows)
                : enqueue_fn(layer, job.expert[k], epoch, id, rows);
            if (registered.action != llama_moe::slot_manager::outcome::created) continue;
            tasks[(size_t) count++] = task{layer, -1, true, job.expert[k], id, job.arm_ns, epoch, rows, registered.request};
        }
        if (layer_lk.owns_lock()) {
            layer_lk.unlock();
        }
        lock.lock();
        if (quit) throw std::runtime_error("MoE prefetch stopped during submission");
        size_t pushed = 0;
        try {
            for (int i = 0; i < count; ++i) {
                queue.push_back(tasks[(size_t) i]); ++pushed;
                if (handoff && handoff->enabled()) {
                    const auto & t = tasks[(size_t) i];
                    handoff->emit("QUEUE_ENQUEUE", handoff_request(context, t.request),
                        t.expert, t.request.slot, (int32_t) queue.size());
                }
            }
        } catch (...) {
            while (pushed) { queue.pop_back(); --pushed; }
            sync_queued_count_locked();
            throw;
        }
        sync_queued_count_locked();
        jobs.at(id).remaining = count;
        if (!count) {
            jobs.erase(id); --pending_jobs;
            if (handoff) handoff->emit("JOB_DONE", context);
            cv_done.notify_all();
        }
        if (timing_enabled) { timings[(size_t) layer].epoch = epoch; timings[(size_t) layer].arm_ns = job.arm_ns; }
        ++n_armed;
        lock.unlock();
        if (count == 1) {
            cv_go.notify_one();
        } else if (count > 1) {
            cv_go.notify_all();
        }
    } catch (...) {
        if (lock.owns_lock()) lock.unlock();
        for (int i = 0; i < count; ++i) cancel_fn(layer, tasks[(size_t) i].request);
        lock.lock();
        if (jobs.erase(id)) --pending_jobs;
        if (handoff) handoff->emit("JOB_CANCEL", context, -1, -1, -1);
        lock.unlock(); cv_done.notify_all();
        throw;
    }
    return true;
}


void lookahead_expert_prefetch::arm(int32_t layer_next, const std::vector<int32_t> & pred, uint64_t epoch, int rows) {
    const moe_handoff_context context = {0, epoch, layer_next, rows, "prefetch", 0, window_mode ? "window" : "bank"};
    moe_handoff_arm_span arm_span(handoff, context);
    if (handoff) handoff->emit("ARM_ATTEMPT", context);
    if (enqueue_fn && window_mode) {
        if (arm_managed(layer_next, pred, epoch, rows)) arm_span.accept();
        return;
    }
    // rows 只用于日志；队列化之后 job 里不再记它（完成时按层聚合）。
    GGML_UNUSED(rows);
    if (!enabled || layer_next < 1 || layer_next > last_moe_layer || pred.empty()) {
        if (handoff) handoff->emit("ARM_SKIP_INVALID", context);
        return;
    }

    // read_n == 0：只要预测、不读盘。这是「缓存 + 预测」的轻量组合形态。
    // 预测本身由调用方（impl::process）存下来供淘汰参考。
    if (read_n <= 0) {
        n_predict_only.fetch_add(1, std::memory_order_relaxed);
        if (handoff) handoff->emit("ARM_SKIP_PREDICT_ONLY", context);
        return;
    }

    job_meta job;
    std::unique_lock<std::mutex> lk(mtx);
    // 队列深度按**job 数**算：窗口模式下允许多层同时在飞（跨层流水的前提），
    // 乒乓模式下只能有 1 个（slot 是 [base, base+depth) 的固定区，两层同奇偶会撞）。
    const int32_t cap = window_mode ? std::max(1, queue_cap) : 1;
    if (pending_jobs >= cap) {
        // 队列满 = 读真的跟不上算。这个计数就是「流水不够深」的直接度量。
        n_arm_skipped.fetch_add(1, std::memory_order_relaxed);
        if (handoff) handoff->emit("ARM_SKIP", context, -1, -1, pending_jobs);
        return;
    }
    std::vector<uint8_t> seen((size_t) n_expert, 0);
    for (int32_t e : pred) {
        if (job.n >= read_n) {   // 只读 read_n 个（<= depth）；read_n==0 已在上面返回
            break;
        }
        if (e < 0 || e >= n_expert || seen[(size_t) e]) {
            continue;
        }
        seen[(size_t) e] = 1;
        job.expert[job.n++] = e;
    }
    if (job.n <= 0) {
        return;
    }
    for (int k = job.n; k < kMaxDepth; ++k) {
        job.expert[k] = -1;
    }
    job.layer     = layer_next;
    job.remaining = job.n;
    job.to_window = window_mode;
    job.arm_ns    = timing_enabled || (handoff && handoff->enabled()) ? now_ns() : 0;
    job.epoch = epoch; job.rows = rows;
    const uint64_t id = next_job++;
    job.id = id;
    jobs.emplace(id, job);
    pending_jobs++;
    arm_span.accept();
    if (handoff) { auto c = context; c.job_id = id; handoff->emit("ARM_ACCEPT", c, -1, -1, job.n); handoff->emit("JOB_BEGIN", c, -1, -1, job.n); }

    // 语义在这里固化：worker 只认 task::to_window，不再回头看全局的 window_mode。
    const int32_t base = bank_base(layer_next & 1);
    auto qctx = context; qctx.job_id = id;
    for (int k = 0; k < job.n; ++k) {
        queue.push_back(task{ layer_next, base + k, window_mode, job.expert[k], id, job.arm_ns, epoch, rows, {} });
        if (handoff && handoff->enabled()) {
            handoff->emit("QUEUE_ENQUEUE", qctx, job.expert[k], -1, (int32_t) queue.size());
        }
    }
    sync_queued_count_locked();
    if (timing_enabled) {
        auto & t = timings[(size_t) layer_next];
        t.epoch = epoch;
        t.arm_ns = job.arm_ns;
    }
    n_armed.fetch_add(1, std::memory_order_relaxed);
    lk.unlock();
    if (job.n == 1) {
        cv_go.notify_one();
    } else if (job.n > 1) {
        cv_go.notify_all();
    }
}


void lookahead_expert_prefetch::run_single(const task & t) {
    scoped_wave_units pf_wave_hint(std::max(1, n_worker));
    const moe_handoff_context task_context = handoff_request({t.job, t.epoch, t.layer, t.rows, "prefetch", 0, t.to_window ? "window" : "bank"}, t.request);
    moe_handoff_scope task_scope(handoff, task_context, t.expert, t.slot);
    if (handoff) handoff->emit("TASK_BEGIN", task_context, t.expert, t.slot);
    const int64_t start_ns = timing_enabled ? now_ns() : 0;
    try {
        const auto result = read_fn(t.layer, t.expert, t.slot, t.to_window, t.request);
        if (handoff) handoff->emit("PF_RESULT", task_context, t.expert, t.slot, (int32_t) result);
        if (result == read_result::skipped) {
            n_pred_skipped.fetch_add(1, std::memory_order_relaxed);
        } else {
            n_pred_read.fetch_add(1, std::memory_order_relaxed);
            if (result == read_result::published) {
                n_pred_published.fetch_add(1, std::memory_order_relaxed);
            } else {
                n_pred_discarded.fetch_add(1, std::memory_order_relaxed);
            }
        }
    } catch (...) {
        if (handoff) handoff->emit("PF_ERROR", task_context, t.expert, t.slot, -1);
        n_pred_errors.fetch_add(1, std::memory_order_relaxed);
    }
    if (handoff) handoff->emit("TASK_DONE", task_context, t.expert, t.slot);

    job_meta done_job;
    bool finished = false;
    {
        std::lock_guard<std::mutex> lk(mtx);
        if (timing_enabled) {
            auto & tm = timings[(size_t) t.layer];
            tm.read_wall_ns += now_ns() - start_ns;
            tm.reads++;
            tm.overlap_ns += std::max<int64_t>(0, start_ns - t.arm_ns);
            tm.overlap_n++;
        }
        auto it = jobs.find(t.job);
        if (it != jobs.end() && --it->second.remaining == 0) {
            done_job = it->second;
            jobs.erase(it);
            pending_jobs--;
            finished = true;
        }
    }
    if (finished) {
        std::lock_guard<std::mutex> lk(mtx);
        if (trace_enabled) {
            moe_log("prefetch-job: layer=%d n=%d", done_job.layer, done_job.n);
        }
        if (timing_enabled) {
            timings[(size_t) done_job.layer].jobs++;
        }
        arm_layer = done_job.layer;
        arm_bank = done_job.layer & 1;
        arm_n = done_job.n;
        memcpy(arm_expert, done_job.expert, sizeof(arm_expert));
        if (handoff) handoff->emit("JOB_DONE", {done_job.id, done_job.epoch, done_job.layer, done_job.rows, "prefetch", 0, done_job.to_window ? "window" : "bank"});
        cv_done.notify_all();
    }
}


void lookahead_expert_prefetch::worker_loop() {
    for (;;) {
        // 默认开关（MERGE_PREFETCH=0）：完全走旧单专家路径，不建 batch。
        if (llama_moe::prefetch_merge::env_mode() == 0 || !read_batch_fn) {
            task t;
            {
                std::unique_lock<std::mutex> lk(mtx);
                const bool wake_trace = handoff && handoff->enabled();
                const int64_t wake_begin_ns = wake_trace ? now_ns() : 0;
                cv_go.wait(lk, [this]() { return quit || !queue.empty(); });
                if (wake_trace) {
                    const int32_t depth = (int32_t) queue.size();
                    moe_handoff_context wake_context = {0, 0, -1, 0, "worker", 0, "prefetch"};
                    if (!queue.empty()) {
                        const task & head = queue.front();
                        wake_context = {head.job, head.epoch, head.layer, head.rows, "worker", 0,
                                        head.to_window ? "window" : "bank"};
                    }
                    handoff->emit("WORKER_WAKE", wake_context,
                        -1, -1, depth, (uint64_t) (now_ns() - wake_begin_ns));
                }
                if (quit && queue.empty()) {
                    return;
                }
                if (refresh) {
                    const auto next = std::min_element(queue.begin(), queue.end(), [](const task & a, const task & b) {
                        return llama_moe::prefetch_schedule::earlier(a.epoch, a.layer, b.epoch, b.layer);
                    });
                    if (next != queue.begin()) ++refresh_reprioritized;
                    t = *next; queue.erase(next);
                } else {
                    t = queue.front(); queue.pop_front();
                }
                sync_queued_count_locked();
            }
            run_single(t);
            continue;
        }
        std::vector<task> batch;
        {
            std::unique_lock<std::mutex> lk(mtx);
            const bool wake_trace = handoff && handoff->enabled();
            const int64_t wake_begin_ns = wake_trace ? now_ns() : 0;
            cv_go.wait(lk, [this]() { return quit || !queue.empty(); });
            if (wake_trace) {
                const int32_t depth = (int32_t) queue.size();
                moe_handoff_context wake_context = {0, 0, -1, 0, "worker", 0, "prefetch"};
                if (!queue.empty()) {
                    const task & head = queue.front();
                    wake_context = {head.job, head.epoch, head.layer, head.rows, "worker", 0,
                                    head.to_window ? "window" : "bank"};
                }
                handoff->emit("WORKER_WAKE", wake_context,
                    -1, -1, depth, (uint64_t) (now_ns() - wake_begin_ns));
            }
            if (quit && queue.empty()) {
                return;
            }
            auto first = queue.begin();
            if (refresh) {
                first = std::min_element(queue.begin(), queue.end(), [](const task & a, const task & b) {
                    return llama_moe::prefetch_schedule::earlier(a.epoch, a.layer, b.epoch, b.layer);
                });
                if (first != queue.begin()) ++refresh_reprioritized;
            }
            const task head = *first;
            batch.push_back(head);
            queue.erase(first);
            // 只收同层同 epoch 的 task：mode=1 只多用它算投影，实际仍逐专家读；
            // mode=0 不进入这个分支（read_batch_fn 为空/模式为 0）。
            {
                for (auto it = queue.begin(); it != queue.end();) {
                    if (it->layer == head.layer && it->epoch == head.epoch &&
                        it->to_window == head.to_window) {
                        batch.push_back(*it);
                        it = queue.erase(it);
                    } else {
                        ++it;
                    }
                }
            }
            sync_queued_count_locked();
        }

        const int64_t start_ns = timing_enabled ? now_ns() : 0;
        scoped_wave_units pf_wave_hint(std::max(1, n_worker));
        std::vector<read_result> results(batch.size(), read_result::skipped);
        bool failed = false;
        if (batch.size() > 1 && read_batch_fn) {
            try {
                results = read_batch_fn(batch);
                if (results.size() != batch.size()) {
                    failed = true;
                }
            } catch (...) {
                failed = true;
            }
        } else {
            const task & t = batch.front();
            const moe_handoff_context task_context = handoff_request({t.job, t.epoch, t.layer, t.rows, "prefetch", 0, t.to_window ? "window" : "bank"}, t.request);
            moe_handoff_scope task_scope(handoff, task_context, t.expert, t.slot);
            if (handoff) handoff->emit("TASK_BEGIN", task_context, t.expert, t.slot);
            try {
                results[0] = read_fn(t.layer, t.expert, t.slot, t.to_window, t.request);
                if (handoff) handoff->emit("PF_RESULT", task_context, t.expert, t.slot, (int32_t) results[0]);
            } catch (...) {
                if (handoff) handoff->emit("PF_ERROR", task_context, t.expert, t.slot, -1);
                failed = true;
            }
            if (handoff) handoff->emit("TASK_DONE", task_context, t.expert, t.slot);
        }

        // 记账 / 结果计数。批量读失败时整批算 error（read_batch_fn 已负责
        // 把 managed request fail 掉；这里只记诊断）。
        for (size_t i = 0; i < batch.size(); ++i) {
            const task & t = batch[i];
            if (batch.size() > 1) {
                const moe_handoff_context task_context = handoff_request({t.job, t.epoch, t.layer, t.rows, "prefetch", 0, t.to_window ? "window" : "bank"}, t.request);
                if (handoff) handoff->emit("TASK_BEGIN", task_context, t.expert, t.slot);
                if (handoff) handoff->emit(failed ? "PF_ERROR" : "PF_RESULT", task_context, t.expert, t.slot,
                    failed ? -1 : (int32_t) results[i]);
                if (handoff) handoff->emit("TASK_DONE", task_context, t.expert, t.slot);
            }
            if (failed) {
                n_pred_errors.fetch_add(1, std::memory_order_relaxed);
            } else if (results[i] == read_result::skipped) {
                n_pred_skipped.fetch_add(1, std::memory_order_relaxed);
            } else {
                n_pred_read.fetch_add(1, std::memory_order_relaxed);
                if (results[i] == read_result::published) {
                    n_pred_published.fetch_add(1, std::memory_order_relaxed);
                } else {
                    n_pred_discarded.fetch_add(1, std::memory_order_relaxed);
                }
            }
        }

        std::vector<job_meta> done_jobs;
        {
            std::lock_guard<std::mutex> lk(mtx);
            const int64_t elapsed = timing_enabled ? now_ns() - start_ns : 0;
            for (const task & t : batch) {
                if (timing_enabled) {
                    auto & tm = timings[(size_t) t.layer];
                    tm.read_wall_ns += elapsed;
                    tm.reads++;
                    tm.overlap_ns += std::max<int64_t>(0, start_ns - t.arm_ns);
                    tm.overlap_n++;
                }
                auto it = jobs.find(t.job);
                if (it != jobs.end() && --it->second.remaining == 0) {
                    done_jobs.push_back(it->second);
                    jobs.erase(it);
                    pending_jobs--;
                }
            }
        }
        for (const auto & done_job : done_jobs) {
            std::lock_guard<std::mutex> lk(mtx);
            if (trace_enabled) {
                moe_log("prefetch-job: layer=%d n=%d", done_job.layer, done_job.n);
            }
            if (timing_enabled) {
                timings[(size_t) done_job.layer].jobs++;
            }
            arm_layer = done_job.layer;
            arm_bank = done_job.layer & 1;
            arm_n = done_job.n;
            memcpy(arm_expert, done_job.expert, sizeof(arm_expert));
            // notify 在锁内，与老实现一致：drain()/set_depth() 的等待方醒来时
            // 已经能看到 arm_* 全部落定。
            if (handoff) handoff->emit("JOB_DONE", {done_job.id, done_job.epoch, done_job.layer, done_job.rows, "prefetch", 0, done_job.to_window ? "window" : "bank"});
            cv_done.notify_all();
        }
    }
}


} // namespace llama_moe_detail

using namespace llama_moe_detail;


/// `data_ready` 只给合并读用：数据已经由一次 preadv 写进 request.slot，这里只补
/// slot_manager 的读计数/预算记账，不再读盘。
int64_t llama_moe_slot_runtime::impl::read_managed_expert(layer_state & state, llama_moe::slot_manager::ticket request,
                           llama_moe::io_admission::origin origin, bool retry,
                           bool data_ready,
                           llama_moe_io_span_timing * io_out) {
    // Policy uses explicit immutable owner/key values even when tracing is
    // disabled. The trace payload is diagnostic only and outlives the lease.
    auto read = [&]() {
        ++manager_reads;
        if (origin == llama_moe::io_admission::origin::demand) ++manager_demand_reads; else ++manager_prefetch_reads;
        if (retry) ++manager_retry_reads;
        if (data_ready) return (int64_t) 0;
        return read_expert_directv(state, request.expert, request.slot, true, io_out);
    };
    if (!io_budget) return read();
    const io_trace_payload payload{handoff_thread.context, request.slot, 0};
    auto permit = io_budget->acquire({(int32_t) (&state - layers.data()), request.expert,
        request.binding, request.generation}, origin, &payload);
    // permit unwinds before callers take the layer mutex to publish/fail.
    return read();
}



lookahead_expert_prefetch::read_result llama_moe_slot_runtime::impl::install_managed_prefetch(int layer, int32_t expert, llama_moe::slot_manager::ticket request) {
    auto & st = layers[(size_t) layer];
    if (st.stage2_hot.load(std::memory_order_acquire) ||
        (env.dsp_slot_map_stage2 && env.dsp_slot_map_stage2_streak == 0)) {
        return lookahead_expert_prefetch::read_result::skipped;
    }
    auto context = handoff_request(handoff_thread.context, request);
    handoff_trace.emit("PF_CLAIM_WAIT", context, expert);
    llama_moe::slot_manager::result r;
    {
        std::lock_guard<std::mutex> lock(st.mutex);
        handoff_trace.emit("PF_CLAIM_LOCKED", context, expert);
        r = st.manager->start_queued(request);
        context = handoff_request(context, r.request ? r.request : request);
        handoff_trace.emit("PF_CLAIM_RESULT", context, expert, r.request.slot, (int32_t) r.action);
        if (r.owner) trace_managed_claim(st, r, context);
    }
    if (!r.owner) {
        if (r.action == llama_moe::slot_manager::outcome::stale) {
            ++manager_stale; handoff_trace.emit("CANCELLED_STALE_TASK", context, expert);
        } else {
            moe_handoff_detail detail;
            const bool quota = r.action == llama_moe::slot_manager::outcome::writer_limit;
            detail.reason = quota ? "writer_limit" : "capacity";
            if (quota) ++manager_quota_skipped; else ++manager_capacity_skipped;
            handoff_trace.emit("REQUEST_CANCELLED", context, expert, -1, (int32_t) r.action, 0, {}, detail);
        }
        return lookahead_expert_prefetch::read_result::skipped;
    }
    context.io_id = handoff_trace.new_io_id();
    moe_handoff_scope scope(handoff_trace.enabled() ? &handoff_trace : nullptr, context, expert, r.request.slot);
    handoff_trace.emit("IO_OWNER", context, expert, r.request.slot, (int32_t) llama_moe::slot_manager::origin::prefetch);
    handoff_trace.emit("PF_READ_SUBMIT", context, expert, r.request.slot);
    try {
        read_managed_expert(st, r.request, llama_moe::io_admission::origin::prefetch);
    } catch (...) {
        std::lock_guard<std::mutex> lock(st.mutex);
        finish_managed(st, r.request, context, false, std::current_exception());
        throw;
    }
    handoff_trace.emit("PF_PUBLISH_WAIT", context, expert, r.request.slot);
    std::lock_guard<std::mutex> lock(st.mutex);
    handoff_trace.emit("PF_PUBLISH_LOCKED", context, expert, r.request.slot);
    const bool accepted = finish_managed(st, r.request, context, true);
    if (accepted) {
        ++st.n_prefetch_published;
        mark_stage2_table_dirty(st);
    }
    handoff_trace.emit("PF_PUBLISH_RESULT", context, expert, r.request.slot, accepted ? 1 : 0);
    return accepted ? lookahead_expert_prefetch::read_result::published : lookahead_expert_prefetch::read_result::discarded;
}



lookahead_expert_prefetch::read_result llama_moe_slot_runtime::impl::install_prefetch_into_window(int layer, int32_t expert) {
    if (layer < 0 || layer >= (int) layers.size() || decode_window <= 0 || prefetch_slots <= 0) {
        return lookahead_expert_prefetch::read_result::skipped;
    }
    auto & st = layers[(size_t) layer];
    if (!st.enabled || expert < 0 || expert >= n_expert) {
        return lookahead_expert_prefetch::read_result::skipped;
    }
    // P2 实验：被整组释放的层没有窗口，预读必须跳过；否则会 claim 一个
    // slot 再走 window 读路径 → 空 order 抛异常，worker 吞掉后遗留 pending。
    if (st.slab_released || st.stage2_hot.load(std::memory_order_acquire) ||
        (env.dsp_slot_map_stage2 && env.dsp_slot_map_stage2_streak == 0)) {
        return lookahead_expert_prefetch::read_result::skipped;
    }

    // 只在**预读暂存区** [window_start + c, window_start + c + K) 里分配。
    // 这一块每步重填，不参与跨 token 的 LRU 淘汰 —— 所以预读**不会**把缓存的
    // 条目换出去。这是「缓存 + 预读」并集覆盖的前提：
    //   预测到的专家已在缓存区 -> 白读（跳过，见下面的检查）
    //   不在缓存区 -> 读进暂存区，本层用时不落关键路径
    // 统一模式下预读可写在整层窗口里（见 prefetch_unified 的说明）。
    auto context = handoff_thread.context; context.io_id = handoff_trace.new_io_id();
    handoff_trace.emit("PF_CLAIM_WAIT", context, expert);
    int32_t slot = -1;
    {
        std::lock_guard<std::mutex> lock(st.mutex);
        handoff_trace.emit("PF_CLAIM_LOCKED", context, expert);
        slot = claim_slot_in_window(st, expert, /*cache_only=*/false, handoff_trace.enabled() ? &context : nullptr);
        handoff_trace.emit("PF_CLAIM_RESULT", context, expert, slot, slot >= 0 ? 1 : 0);
        if (slot >= 0) handoff_trace.emit("LEGACY_SLOT_CLAIM", context, expert, slot);
    }
    if (slot < 0) {
        return lookahead_expert_prefetch::read_result::skipped;
    }

    // 锁外读盘：这一步不再阻塞主线程。
    moe_handoff_scope scope(handoff_trace.enabled() ? &handoff_trace : nullptr, context, expert, slot);
    handoff_trace.emit("IO_OWNER", context, expert, slot, (int32_t) llama_moe::slot_manager::origin::prefetch);
    try { read_expert_directv(st, expert, slot, true); }
    catch (...) { handoff_trace.emit("LEGACY_SLOT_FAILED", context, expert, slot, -1); throw; }

    handoff_trace.emit("PF_PUBLISH_WAIT", context, expert, slot);
    std::lock_guard<std::mutex> lock(st.mutex);
    handoff_trace.emit("PF_PUBLISH_LOCKED", context, expert, slot);
    const bool published = publish_slot_in_window(st, expert, slot);
    handoff_trace.emit("PF_PUBLISH_RESULT", context, expert, slot, published ? 1 : 0);
    handoff_trace.emit(published ? "LEGACY_SLOT_READY" : "LEGACY_SLOT_DISCARDED", context, expert, slot);
    return published ? lookahead_expert_prefetch::read_result::published : lookahead_expert_prefetch::read_result::discarded;
}



void llama_moe_slot_runtime::impl::bind(layer_state & state, ggml_tensor * tensor, int32_t expect_slots,
          std::vector<binding> * out) {
    if (!tensor) {
        return;
    }
    auto k8it = k8_base.find(tensor);
    if (k8it != k8_base.end()) {
        tensor = k8it->second;
    }
    const auto * entry = model.moe_experts_entry(ggml_get_name(tensor));
    if (!entry) {
        throw std::runtime_error(format("missing experts entry for tensor '%s'", ggml_get_name(tensor)));
    }
    // prefill/bank bind（out == nullptr）要求**精确相等**：bank 张量宽度必须等于
    // n_slots。不能只判 ">=" —— 若 env 在 model load 与 context 之间被改过，
    // 宽张量会被静默当成窄窗用（TOCTOU 静默窄窗）。
    // decode bind（out != nullptr）才允许张量比 expect 宽（模型按 c+K 建、运行时
    // 窗口只覆盖前 expect 个 slot），并打一次性 WINDOW-K-MISMATCH 诊断。
    if (!k8_bind_active) {
        const bool decode_bind = out != nullptr;
        const int64_t ne2 = tensor->ne[2];
        const size_t nbytes = ggml_nbytes(tensor);
        const size_t want_bytes = entry->bytes_per_expert * (size_t) expect_slots;
        const bool exact = ne2 == (int64_t) expect_slots && nbytes == want_bytes;
        const bool wide_ok = decode_bind && ne2 > (int64_t) expect_slots && nbytes >= want_bytes;
        if (!exact && !wide_ok) {
            throw std::runtime_error(format("invalid virtual slot tensor '%s'", ggml_get_name(tensor)));
        }
        if (!exact) {
            static std::atomic<bool> mismatch_logged{false};
            if (!mismatch_logged.exchange(true, std::memory_order_relaxed)) {
                moe_log("WINDOW-K-MISMATCH tensor=%s ne2=%lld expect=%d nbytes=%zu want=%zu: "
                        "decode window covers first %d slots only (model K vs runtime K mismatch?)",
                        ggml_get_name(tensor), (long long) ne2, (int) expect_slots,
                        nbytes, want_bytes, (int) expect_slots);
            }
        }
    }
    size_t tiled_bytes = 0;
    if (tensor->buffer) {
        auto dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(tensor->buffer));
        auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        using slot_size_fn = size_t (*)(const ggml_tensor *);
        auto slot_size = reg ? (slot_size_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_moe_expert_slot_size") : nullptr;
        if (slot_size) {
            tiled_bytes = slot_size(tensor);
        } else if (reg) {
            using pack_fn = size_t (*)(void *, const void *, int, int64_t, int64_t);
            auto pack = (pack_fn) ggml_backend_reg_get_proc_address(reg, entry->compact_q3k ?
                "ggml_backend_pack_moe_expert_compact" : "ggml_backend_pack_moe_expert");
            if (pack) {
                tiled_bytes = pack(nullptr, nullptr, tensor->type, tensor->ne[0], tensor->ne[1]);
            }
        }
    }
    if (!env.htp_packed_dir.empty() && !tiled_bytes) {
        throw std::runtime_error(format("backend cannot bind offline tiled expert tensor '%s'", ggml_get_name(tensor)));
    }
    (out ? *out : state.bindings).push_back({ tensor, entry, tiled_bytes });
}



llama_moe_slot_runtime::impl::tiled_span llama_moe_slot_runtime::impl::get_tiled_span(const std::vector<binding> & bindings, const std::vector<size_t> & order,
                          const std::string & raw_path) const {
    if (env.htp_packed_dir.empty() || bindings.empty()) {
        return {};
    }
    if (raw_path.empty() || bindings.size() > 8) {
        throw std::runtime_error("invalid offline tiled expert families");
    }
    tiled_span result;
    result.index = bindings.front().entry->packed.get();
    for (const auto & b : bindings) {
        if (b.entry->packed.get() != result.index) {
            throw std::runtime_error("offline tiled expert families use different checksum indexes");
        }
        if (b.tiled_bytes > SIZE_MAX - result.stride) {
            throw std::runtime_error("offline tiled expert stride overflows");
        }
        result.stride += b.tiled_bytes;
    }
    if (result.index) {
        size_t offset = 0;
        for (const size_t i : order) {
            const auto & entry = *bindings[i].entry;
            if (entry.offset != offset) {
                throw std::runtime_error("offline tiled expert families are not contiguous in the manifest");
            }
            offset += entry.bytes_per_expert;
        }
        if (offset != bindings.front().entry->expert_stride) {
            throw std::runtime_error("offline tiled expert families do not cover the manifest record");
        }
        if (result.stride != result.index->stride) {
            throw std::runtime_error("offline tiled expert stride disagrees with its checksum index");
        }
        result.path = raw_path;
    } else {
        const size_t slash = raw_path.find_last_of("/\\");
        result.path = env.htp_packed_dir + "/" + raw_path.substr(slash == std::string::npos ? 0 : slash + 1);
    }
    return result;
}



void llama_moe_slot_runtime::impl::finalize_pack(std::vector<binding> & bindings, std::vector<size_t> & order,
                          bool & ok, size_t & base, size_t & stride, std::string & path) {
    ok = false;
    if (bindings.empty()) {
        return;
    }
    const std::string & p = bindings[0].entry->path;
    const size_t st = bindings[0].entry->expert_stride;
    if (st == 0) {
        return;
    }
    size_t min_off = (size_t) -1;
    size_t max_end = 0;
    for (const auto & b : bindings) {
        if (b.entry->path != p || b.entry->expert_stride != st) {
            return;
        }
        min_off = std::min(min_off, b.entry->offset);
        max_end = std::max(max_end, b.entry->offset + b.entry->bytes_per_expert);
    }
    if (min_off == (size_t) -1 || max_end <= min_off || (max_end - min_off) > st) {
        return;
    }
    for (const auto & b : bindings) {
        if (b.entry->offset < min_off) {
            return;
        }
        if ((b.entry->offset - min_off) + b.entry->bytes_per_expert > st) {
            return;
        }
    }
    ok = true;
    base = min_off;
    stride = st;
    path = p;

    order.resize(bindings.size());
    for (size_t i = 0; i < bindings.size(); ++i) {
        order[i] = i;
    }
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return bindings[a].entry->offset < bindings[b].entry->offset;
    });
}



void llama_moe_slot_runtime::impl::finalize_pack(layer_state & state) {
    finalize_pack(state.bindings, state.pack_order, state.pack_ok,
                  state.pack_base, state.pack_stride, state.pack_path);
    state.pack_bytes = state.pack_stride;
}



/// 取 fd（按路径缓存）。O_DIRECT 只能在 open() 时指定、不能用 fcntl 改已打开的 fd，
/// 但读法在进程生命周期里是固定的（只有 0/1 两档，没有阶段切换），所以一张表就够。
int llama_moe_slot_runtime::impl::fd_for(const std::string & path) {
    std::lock_guard<std::mutex> lock(fd_mutex);
    const bool direct = moe_o_direct();
    auto & table = fds;
    const auto found = table.find(path);
    if (found != table.end()) {
        return found->second;
    }
#ifdef _WIN32
    const int fd = _open(path.c_str(), _O_RDONLY | _O_BINARY);
#else
    int open_flags = O_RDONLY | O_CLOEXEC;
#ifdef O_DIRECT
    if (direct) {
        open_flags |= O_DIRECT;
    }
#endif
    const int fd = open(path.c_str(), open_flags);
#endif
    if (fd < 0) {
        throw std::runtime_error(format("failed to open MoE experts file '%s': %s", path.c_str(), std::strerror(errno)));
    }
#if defined(__linux__)
    if (env.fadvise_random) {
        const int advice_error = posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
        if (advice_error) moe_log("random-read advice failed: %s", std::strerror(advice_error));
    }
#endif
    table.emplace(path, fd);
    fd_paths.emplace(fd, path);
    return fd;
}



bool llama_moe_slot_runtime::impl::verify_slot_bytes(const std::string & path, size_t offset,
                       const struct iovec * iov, int niov) {
    size_t total = 0;
    for (int i = 0; i < niov; ++i) total += iov[i].iov_len;
    if (!total) return false;
    void * buf = nullptr;
    if (posix_memalign(&buf, 4096, total) != 0) {
        n_verify_bad.fetch_add(1, std::memory_order_relaxed);
        moe_log("VERIFY-SLOT: allocation failed %s offset=%zu bytes=%zu", path.c_str(), offset, total);
        return false;
    }
    size_t done = 0;
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd >= 0) {
        while (done < total) {
            const ssize_t r = pread(fd, (uint8_t *) buf + done, total - done, (off_t) (offset + done));
            if (r <= 0) break;
            done += (size_t) r;
        }
        close(fd);
    }
    int bad = 0;
    size_t at = 0;
    for (int i = 0; i < niov && done == total; ++i) {
        if (memcmp((const uint8_t *) buf + at, iov[i].iov_base, iov[i].iov_len) != 0) bad++;
        at += iov[i].iov_len;
    }
    if (done != total) bad = -1;
    if (bad) {
        n_verify_bad.fetch_add(1, std::memory_order_relaxed);
        moe_log("VERIFY-SLOT: **不一致** %s offset=%zu bytes=%zu 坏段=%d read=%zu",
                path.c_str(), offset, total, bad, done);
    } else {
        n_verify_ok.fetch_add(1, std::memory_order_relaxed);
    }
    free(buf);
    return bad == 0;
}



/// 同一文件的普通（无 O_DIRECT）fd，供非对齐回退使用。
/// O_DIRECT 是 open() 的属性，不能用 fcntl 对已打开的 fd 关掉；所以回退必须
/// 另开一个。只有真正走到非对齐回退时才 open，默认关闭时没有额外开销。
int llama_moe_slot_runtime::impl::buffered_fd_for(int fd) {
    if (!moe_o_direct()) {
        return fd;
    }
    std::lock_guard<std::mutex> lock(fd_mutex);
    const auto path_it = fd_paths.find(fd);
    if (path_it == fd_paths.end()) {
        return fd;   // 不是本对象 fd_for() 打开的（host 测试/外部 fd）：按原样读
    }
    const std::string path = path_it->second;   // 拷贝：下面插入 fd_paths 可能 rehash
    const auto found = buffered_fds.find(path);
    if (found != buffered_fds.end()) {
        return found->second;
    }
    const int bfd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (bfd < 0) {
        throw std::runtime_error(format("failed to open buffered MoE experts file '%s': %s",
                                        path.c_str(), std::strerror(errno)));
    }
    buffered_fds.emplace(path, bfd);
    fd_paths.emplace(bfd, path);
    return bfd;
}



/// 缓冲读（无 O_DIRECT）：O_DIRECT 关闭时的主路径，也是非对齐 O_DIRECT 的
/// 安全回退。这里**只**做 preadv，不再回调 readv_span()（RK-3 的互递归点）。
void llama_moe_slot_runtime::impl::readv_span_buffered(int fd, size_t offset, struct iovec * iov, int niov,
                         llama_moe_io_span_timing * out) {
    size_t total = 0;
    for (int i = 0; i < niov; ++i) {
        total += iov[i].iov_len;
    }
    io_bytes_all.fetch_add(total, std::memory_order_relaxed);
    io_calls_all.fetch_add(1, std::memory_order_relaxed);
    const int buffered_fd = buffered_fd_for(fd);
    moe_handoff_span pread(handoff_trace, "PREAD_BEGIN", "PREAD_DONE", handoff_thread.context,
                           handoff_thread.expert, handoff_thread.slot, total);
    static thread_local std::vector<struct iovec> cur_buf;
#ifdef _WIN32
    std::lock_guard<std::mutex> lock(io_mutex);
#endif
    llama_moe::merge_read_hardening::readv_span_buffered_fd(
        buffered_fd, offset, iov, niov, cur_buf);
    pread.complete();
    if (out) {
        ++out->buffered_ok;
        if (env.q4_io_timing) {
            io_direct.buffered_ok.fetch_add(1, std::memory_order_relaxed);
        }
    }
}



void llama_moe_slot_runtime::impl::readv_span_direct(int fd, size_t offset, struct iovec * iov, int niov,
                       llama_moe_io_span_timing * out) {
    size_t total = 0;
    for (int i = 0; i < niov; ++i) {
        total += iov[i].iov_len;
    }
    if (total == 0) {
        io_calls_all.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    // offset/总长度不是 512B 倍数时不能进 O_DIRECT。只调用缓冲实现，
    // **不得**回到 readv_span()（那里会再次派发到本函数 -> 互递归）。
    if (llama_moe::merge_read_hardening::span_needs_buffered_fallback(true, offset, total)) {
        if (out) ++out->direct_fallback;
        if (env.q4_io_timing) {
            io_direct.direct_fallback.fetch_add(1, std::memory_order_relaxed);
        }
        readv_span_buffered(fd, offset, iov, niov, out);
        return;
    }
    io_bytes_all.fetch_add(total, std::memory_order_relaxed);
    io_calls_all.fetch_add(1, std::memory_order_relaxed);
    llama_moe_io_span_timing io;
    const auto on_error = [&](size_t at, ssize_t result, int err) {
        throw std::runtime_error(format(
            "failed to read MoE experts (O_DIRECT) at offset %zu: %s",
            at, result < 0 ? std::strerror(err) : "short read"));
    };

    // Fast path A: Zero-Copy Direct-to-Target O_DIRECT (no scratch bounce, no memcpy).
    // Auto-probes on the first 4 KiB-aligned target span; if the kernel rejects direct DMA
    // to this VMA (e.g. Android GKI dma-heap/rpcmem VM_PFNMAP returning -EFAULT), latches
    // g_o_direct_target_state=2 once and falls through seamlessly to pipelined scratch bounce.
    bool zerocopy_done = false;
    if (env.io_zerocopy_direct &&
        g_o_direct_target_state.load(std::memory_order_relaxed) != 2 &&
        (offset & 4095u) == 0 &&
        llama_moe_iov_direct_aligned(iov, niov, 4096u)) {
        moe_handoff_span read_span(handoff_trace, "PREAD_BEGIN", "PREAD_DONE", handoff_thread.context,
                                   handoff_thread.expert, handoff_thread.slot, total);
        const auto on_pread_done = [&]() { read_span.complete(); };
        int fb_errno = 0;
        if (llama_moe_preadv_direct_zerocopy(fd, offset, iov, niov, io, on_error, on_pread_done, fb_errno)) {
            int expected = 0;
            if (g_o_direct_target_state.compare_exchange_strong(expected, 1, std::memory_order_relaxed)) {
                moe_log("O_DIRECT direct-to-target: on (4 KiB aligned zero-copy active)");
            }
            zerocopy_done = true;
        } else {
            if (g_o_direct_target_state.exchange(2, std::memory_order_relaxed) != 2) {
                moe_log("O_DIRECT direct-to-target: off (errno=%d %s, e.g. VM_PFNMAP/ION); using aligned scratch bounce",
                        fb_errno, fb_errno ? std::strerror(fb_errno) : "unsupported");
            }
            io = {};
        }
    }

    // Fast path B: Cross-vendor multi-thread sub-expert slicing via already-idle io_pool
    // threads for single-unit demand waves (parallel pread + parallel ION bounce memcpy).
    // Wins on both SM8750 and SM8850 without single-thread libaio QD>=4 serialization.
    bool split_done = false;
    if (!zerocopy_done && tl_allow_pool_split && env.io_subexpert_split > 0 &&
        io_pool.pool_enabled() && (offset & 4095u) == 0 && (total & 4095u) == 0) {
        const int mt_splits = llama_moe_compute_mt_splits(env.io_threads, total);
        if (mt_splits >= 2) {
            size_t chunk_off[8] = {};
            size_t chunk_len[8] = {};
            const int eff = llama_moe_partition_4k_slices(total, mt_splits, chunk_off, chunk_len);
            if (eff >= 2) {
                moe_handoff_span read_span(handoff_trace, "PREAD_BEGIN", "PREAD_DONE", handoff_thread.context,
                                           handoff_thread.expert, handoff_thread.slot, total);
                std::atomic<int> next_slice{0};
                llama_moe_io_span_timing slice_io[8];
                std::exception_ptr slice_err[8];
                const int64_t wall0 = llama_moe_io_now_ns();
                auto slice_work = [&]() {
                    static thread_local uint8_t * slice_scratch = nullptr;
                    static thread_local size_t    slice_cap     = 0;
                    for (;;) {
                        const int s = next_slice.fetch_add(1, std::memory_order_relaxed);
                        if (s >= eff) break;
                        try {
                            const size_t len = chunk_len[s];
                            if (slice_cap < len) {
                                void * aligned = nullptr;
                                if (posix_memalign(&aligned, 4096, len) != 0 || aligned == nullptr) {
                                    throw std::runtime_error("failed to allocate aligned MoE slice read buffer");
                                }
                                if (slice_scratch) free(slice_scratch);
                                slice_scratch = (uint8_t *) aligned;
                                slice_cap = len;
                            }
                            llama_moe_io_span_timing sio;
                            const int64_t t0 = llama_moe_io_now_ns();
                            size_t done = 0;
                            while (done < len) {
                                const ssize_t r = pread(fd, slice_scratch + done, len - done,
                                                        (off_t) (offset + chunk_off[s] + done));
                                ++sio.pread_calls;
                                if (r < 0 && errno == EINTR) continue;
                                if (r <= 0) {
                                    on_error(offset + chunk_off[s] + done, r, errno);
                                }
                                sio.pread_bytes += (uint64_t) r;
                                done += (size_t) r;
                            }
                            const int64_t t1 = llama_moe_io_now_ns();
                            sio.pread_ns = t1 - t0;
                            llama_moe_scatter_slice(iov, niov, chunk_off[s], slice_scratch, len);
                            const int64_t t2 = llama_moe_io_now_ns();
                            sio.copy_ns = t2 - t1;
                            sio.copy_bytes = len;
                            slice_io[s] = sio;
                        } catch (...) {
                            slice_err[s] = std::current_exception();
                        }
                    }
                };
                if (io_pool.run(eff, slice_work)) {
                    const int64_t wall1 = llama_moe_io_now_ns();
                    read_span.complete();
                    for (int s = 0; s < eff; ++s) {
                        if (slice_err[s]) std::rethrow_exception(slice_err[s]);
                        io.pread_calls += slice_io[s].pread_calls;
                        io.pread_bytes += slice_io[s].pread_bytes;
                        io.copy_bytes  += slice_io[s].copy_bytes;
                        io.copy_ns      = std::max(io.copy_ns, slice_io[s].copy_ns);
                    }
                    const int64_t wall_ns = std::max<int64_t>(0, wall1 - wall0);
                    io.pread_ns += std::max<int64_t>(0, wall_ns - io.copy_ns);
                    ++io.direct_ok;
                    split_done = true;
                }
            }
        }
    }

    if (!zerocopy_done && !split_done) {
        static thread_local uint8_t * scratch = nullptr;
        static thread_local size_t scratch_cap = 0;
        const size_t need = (total + 4095) & ~(size_t) 4095;
        if (scratch_cap < need) {
            // aligned_alloc() is API 28+ on Android (minSdk 24); posix_memalign() is available
            // on every supported API level and gives the 4096-byte alignment O_DIRECT needs.
            // 先分配成功再释放旧 buffer：失败时 scratch/scratch_cap 仍指向原 buffer，
            // 不会留下悬空指针（否则同线程下一次调用会 double-free）。
            void * aligned = nullptr;
            if (posix_memalign(&aligned, 4096, need) != 0 || aligned == nullptr) {
                throw std::runtime_error("failed to allocate aligned MoE read buffer");
            }
            if (scratch) {
                free(scratch);
            }
            scratch = (uint8_t *) aligned;
            scratch_cap = need;
        }
        moe_handoff_span read_span(handoff_trace, "PREAD_BEGIN", "PREAD_DONE", handoff_thread.context,
                                   handoff_thread.expert, handoff_thread.slot, total);
        const auto on_pread_done = [&]() { read_span.complete(); };
#if defined(__linux__)
        const int aio_splits = llama_moe_compute_aio_splits(
            env.io_aio_mode, tl_io_wave_units, env.io_threads, total);
        if (aio_splits >= 2 && (offset & 4095u) == 0 && (total & 4095u) == 0) {
            static thread_local llama_moe_aio_context tl_aio_ctx;
            llama_moe_pread_copy_pipelined(fd, offset, iov, niov, scratch, aio_splits,
                                           tl_aio_ctx, io, on_error, on_pread_done);
        } else {
            llama_moe_pread_copy_timed(fd, offset, iov, niov, scratch, io,
                                       on_error, on_pread_done);
        }
#else
        llama_moe_pread_copy_timed(fd, offset, iov, niov, scratch, io,
                                   on_error, on_pread_done);
#endif
    }
    if (env.q4_io_timing) {
        io_direct.pread_calls.fetch_add(io.pread_calls, std::memory_order_relaxed);
        io_direct.pread_bytes.fetch_add(io.pread_bytes, std::memory_order_relaxed);
        io_direct.copy_bytes.fetch_add(io.copy_bytes, std::memory_order_relaxed);
        io_direct.direct_ok.fetch_add(io.direct_ok, std::memory_order_relaxed);
        io_direct.pread_ns.fetch_add(io.pread_ns, std::memory_order_relaxed);
        io_direct.copy_ns.fetch_add(io.copy_ns, std::memory_order_relaxed);
    }
    if (out) {
        *out = io;
    }
}



// read one contiguous file span into several disjoint buffers, adjusting the iovecs on partial reads
void llama_moe_slot_runtime::impl::readv_span(int fd, size_t offset, struct iovec * iov, int niov,
                llama_moe_io_span_timing * out) {
    if (moe_o_direct()) {
        readv_span_direct(fd, offset, iov, niov, out);
        return;
    }
    readv_span_buffered(fd, offset, iov, niov, out);
}



int llama_moe_slot_runtime::impl::readv_span(const std::string & path, size_t offset, struct iovec * iov, int niov,
               llama_moe_io_span_timing * out) {
    const int fd = fd_for(path);
    readv_span(fd, offset, iov, niov, out);
    return fd;
}



namespace {

// One read view for prefill bank vs decode window layout selection. Keeps
// references/pointers only: no path copy or allocation on the hot path.
template <typename Bindings, typename Order, typename Path, typename Tiled, typename Fd>
struct io_layout_view {
    const Bindings * bindings;
    const Order * order;
    const Path * path;
    size_t base;
    size_t stride;
    const Tiled * tiled;
    Fd * tiled_fd;
};

template <typename State>
auto select_io_layout(const State & state, bool window_mode) {
    using Bindings = typename std::remove_cv<typename std::remove_reference<decltype(state.bindings)>::type>::type;
    using Order = typename std::remove_cv<typename std::remove_reference<decltype(state.pack_order)>::type>::type;
    using Path = typename std::remove_cv<typename std::remove_reference<decltype(state.pack_path)>::type>::type;
    using Tiled = typename std::remove_cv<typename std::remove_reference<decltype(state.tiled)>::type>::type;
    using Fd = typename std::remove_cv<typename std::remove_pointer<decltype(&state.dec_tiled_fd)>::type>::type;
    return io_layout_view<Bindings, Order, Path, Tiled, Fd>{
        window_mode ? &state.dec_bindings : &state.bindings,
        window_mode ? &state.dec_pack_order : &state.pack_order,
        window_mode ? &state.dec_pack_path : &state.pack_path,
        window_mode ? state.dec_pack_base : state.pack_base,
        window_mode ? state.dec_pack_stride : state.pack_stride,
        window_mode ? &state.dec_tiled : &state.tiled,
        window_mode ? &state.dec_tiled_fd : &state.tiled_fd,
    };
}

template <typename Layout>
int merge_layout_families(const Layout & layout) {
    const int n_fam = (int) layout.order->size();
    if (n_fam <= 0 || n_fam > 8 || layout.stride == 0 || layout.path->empty()) {
        return -1;
    }
    return n_fam;
}

template <typename PosAt>
bool check_run_positions(int count, PosAt pos_at, int32_t & pos0) {
    pos0 = -1;
    for (int i = 0; i < count; ++i) {
        const int32_t p = pos_at(i);
        if (p < 0) {
            return false;
        }
        if (i == 0) {
            pos0 = p;
        } else if (p != pos0 + i) {
            return false;
        }
    }
    return true;
}

inline bool merge_iov_within_limit(int count, int n_fam) {
    return (size_t) count * (size_t) n_fam <= 1024;   // IOV_MAX
}

template <typename Layout, typename SlotAt>
void plan_raw_zerocopy_iov(const Layout & layout, int count, SlotAt slot_at,
                           std::vector<struct iovec> & iov, size_t & total) {
    const auto & bindings = *layout.bindings;
    const auto & order = *layout.order;
    const int n_fam = (int) order.size();
    for (int e = 0; e < count; ++e) {
        const int32_t slot = slot_at(e);
        for (int f = 0; f < n_fam; ++f) {
            const auto & b = bindings[order[(size_t) f]];
            const size_t bytes = b.entry->bytes_per_expert;
            iov.push_back({ (uint8_t *) b.tensor->data + (size_t) slot * bytes, bytes });
            total += bytes;
        }
    }
}

template <typename Owner, typename Layout>
int tiled_fd_for(Owner & owner, const Layout & layout) {
    auto & cached_fd = *layout.tiled_fd;
    int fd = cached_fd.load(std::memory_order_acquire);
    if (fd < 0) {
        fd = owner.fd_for(layout.tiled->path);
        cached_fd.store(fd, std::memory_order_release);
    }
    return fd;
}

using moe_upload_fn = bool (*)(ggml_tensor *, int32_t, const void *, size_t);

inline moe_upload_fn backend_upload_moe_expert(ggml_tensor * tensor) {
    auto dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(tensor->buffer));
    auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    return reg ? (moe_upload_fn) ggml_backend_reg_get_proc_address(reg,
        "ggml_backend_upload_moe_expert") : nullptr;
}

} // namespace

int64_t llama_moe_slot_runtime::impl::read_expert_directv(const layer_state & state, int32_t expert, int32_t slot,
                            bool window_mode,
                            llama_moe_io_span_timing * io_out) {
    llama_moe_io_span_timing io;
    const int32_t trace_layer = (int32_t) (&state - layers.data());
    auto context = handoff_thread.trace == &handoff_trace ? handoff_thread.context
        : moe_handoff_context{0, 0, trace_layer, 0, "other", 0, window_mode ? "window" : "bank"};
    if (!context.io_id) context.io_id = handoff_trace.new_io_id();
    moe_handoff_scope scope(handoff_trace.enabled() ? &handoff_trace : nullptr, context, expert, slot);
    const bool pf = handoff_trace.enabled() && std::strcmp(context.source, "prefetch") == 0;
    const bool demand = handoff_trace.enabled() && std::strcmp(context.source, "demand") == 0;
    moe_handoff_span reader(handoff_trace, pf ? "PF_READ_BEGIN" : demand ? "DEMAND_READ_BEGIN" : "OTHER_READ_BEGIN",
        pf ? "PF_READ_DONE" : demand ? "DEMAND_READ_DONE" : "OTHER_READ_DONE", context, expert, slot);
    // 诊断三态（dummy/skip）的语义见 read_mode() 上面的长注释；合并读也复用它。
    const int mode = read_mode();

    // decode 阶段读进**本层自己的窗口张量**（base 上的 view），prefill 读进共享那段。
    // 两套的张量、文件偏移、步长都不同，所以整组一起切。
    const auto layout = select_io_layout(state, window_mode);
    const std::vector<binding> & bindings = *layout.bindings;
    const std::vector<size_t>  & order    = *layout.order;
    const std::string          & path     = *layout.path;
    const size_t base   = layout.base;
    const size_t stride = layout.stride;
    const tiled_span & tiled = *layout.tiled;
    if (expert < 0 || (size_t) expert >= state.expert_to_pos.size()) {
        throw std::runtime_error(format("MoE expert id %d is outside the order map", expert));
    }
    // 逻辑 id -> 物理 position。identity 时 position == expert，与改动前完全一致。
    const int32_t expert_pos = state.expert_to_pos[(size_t) expert];
    if (expert_pos < 0) {
        throw std::runtime_error(format("MoE expert %d has a negative packed position", expert));
    }
    const int32_t state_idx = (int32_t) (&state - layers.data());
    const int32_t slot_use = slot;
    auto tensor_for = [&](size_t i) -> ggml_tensor * {
        {
            const int fam0 = (order[i] < state.dec_bind_fams.size()) ? state.dec_bind_fams[order[i]] : (int) order[i];
            if (window_mode && fam0 >= 0 && fam0 < 4 && !k8_view_live((size_t) state_idx)) {
                auto * vp = k8_peers_live((size_t) state_idx, fam0);
                if (vp && vp->size() == (size_t) this->k8_backings) {
                    auto & v = *vp;
                    const int per = (int) v[0]->ne[2];
                    const int g = per > 0 ? slot_use / per : 0;
                    if (g >= 0 && g < this->k8_backings && v[(size_t) g] && v[(size_t) g]->buffer) return v[(size_t) g];
                    throw std::runtime_error("K8 read targeted an absent backing");
                }
            }
        }
        if (window_mode && k8_view_live((size_t) state_idx)) {
            // VIEW 模式：graph 用 view0，但写/upload 必须落到 base（全宽，
            // global slot 0..87）。view0 只有 11 slot，upload_moe_expert 会拒绝。
            const ggml_tensor * bt = bindings[order[i]].tensor;
            auto bit = k8_base.find(const_cast<ggml_tensor *>(bt));
            if (bit != k8_base.end()) return bit->second;
        }
        ggml_tensor * tsel = bindings[order[i]].tensor;
        auto kit = k8_base.find(tsel);
        return kit != k8_base.end() ? kit->second : tsel;
    };

    auto k8_note = [&](size_t i, const void * ptr, size_t len, ggml_tensor * tf) {
        if (!window_mode) return;
        const int fam0 = (order[i] < state.dec_bind_fams.size()) ? state.dec_bind_fams[order[i]] : (int) order[i];
        auto * vp = (fam0 >= 0 && fam0 < 4) ? k8_peers_live((size_t) state_idx, fam0) : nullptr;
        int per = 0, g = 0, local = 0;
        if (!vp || vp->size() != (size_t) this->k8_backings) return;   // 只记录真正的 K8 层目标
        if (!k8_view_live((size_t) state_idx)) {
            per = (int) (*vp)[0]->ne[2];
            g = per > 0 ? slot_use / per : 0;
            local = per > 0 ? slot_use % per : slot_use;
            if (g < 0 || g >= 8 || local < 0 || local >= per) {
                throw std::runtime_error(format("K8 target group/local out of range L=%d g=%d loc=%d per=%d slot=%d",
                        (int) state_idx, g, local, per, slot_use));
            }
            if (tf && tf->buffer && ggml_backend_buffer_is_host_addressable(tf->buffer)) {
                const uintptr_t buf_base = (uintptr_t) ggml_backend_buffer_get_base(tf->buffer);
                const size_t sz = ggml_backend_buffer_get_size(tf->buffer);
                const uintptr_t a = (uintptr_t) ptr;
                if (a < buf_base || a + len > buf_base + sz) {
                    throw std::runtime_error(format("K8 iov out of buffer L=%d addr=0x%llx len=%zu base=0x%llx size=%zu",
                            (int) state_idx, (unsigned long long) a, len,
                            (unsigned long long) buf_base, sz));
                }
            }
        }
#if defined(__linux__)
        k8_io_note((int) state_idx, expert, slot, slot_use, fam0, g, local, per, ptr, len, tf);
#endif
    };

    auto slot_for = [&](size_t i) -> int32_t {
        const int fam0 = (order[i] < state.dec_bind_fams.size()) ? state.dec_bind_fams[order[i]] : (int) order[i];
        if (window_mode && fam0 >= 0 && fam0 < 4 && !k8_view_live((size_t) state_idx)) {
            auto * vp = k8_peers_live((size_t) state_idx, fam0);
            if (vp && vp->size() == (size_t) this->k8_backings && (*vp)[0]->ne[2] > 0) {
                const int per = (int) (*vp)[0]->ne[2];
                return (int32_t) (slot_use % per);
            }
        }
        return slot_use;
    };

    // Optional offline tiled files: retain the raw manifest and compute the
    // backend strides independently. Never feed tiled bytes to raw upload.
    if (tiled.stride && mode == 0) {
        struct iovec packed_iov[8];
        if (order.empty() || order.size() > 8) throw std::runtime_error("invalid packed expert families");
        for (size_t i = 0; i < order.size(); ++i) {
            // K8 split 时每个 backing 只有 per = width/K 个 slot，必须用局部下标，
            // 否则 (slot=87) 会越过 per=11 的 backing 边界。
            const bool shared = window_mode && state.shared_binding_base;
            const int32_t local_slot = shared ? slot_use % state.k8_group_width : slot_for(i);
            const binding & b = bindings[order[i]];
            ggml_tensor * target = shared
                ? window_arenas[(size_t) state_idx]->k8_entries.at(state.shared_pack_order.at(i))
                      .peers.at(slot_use / state.k8_group_width)
                : tensor_for(i);
            if (!target) throw std::runtime_error("shared expert destination is unbound");
            if (local_slot < 0 || local_slot >= target->ne[2]) {
                throw std::runtime_error("offline tiled expert destination slot out of range");
            }
            packed_iov[i] = { (uint8_t *) target->data + (size_t) local_slot * b.tiled_bytes, b.tiled_bytes };
            // PR K8: 校验写入地址确实落在目标层该 family 的 backing 内。
            if (!shared && window_mode && !state.dec_bind_fams.empty()) {
                k8_note(i, packed_iov[i].iov_base, packed_iov[i].iov_len, target);
            }
        }
        const size_t packed_offset = (size_t) expert_pos * tiled.stride;
        const int64_t read_start = now_ns();
        const bool cached = global_slots && packed_slot_copy(state_idx, expert, slot_use, packed_iov, order.size(), false);
        direct_read incoming{*this};
        const bool read_to_chunk = !cached && direct_buft && direct_small &&
                reserve_direct_read(incoming, packed_iov, order.size());
        int packed_fd = -1;
        if (!cached) {
            packed_fd = tiled_fd_for(*this, layout);
            readv_span(packed_fd, packed_offset, packed_iov, (int) order.size(), &io);
        }
        const int64_t read_ns = now_ns() - read_start;
        stats.pread_ns.fetch_add(read_ns, std::memory_order_relaxed);
        if (!cached && tiled.index && verify_crc_enabled()) {
            if (need_crc_verify(state_idx, expert)) {
                const int64_t crc_start = now_ns();
                uint32_t checksum = 0;
                for (size_t i = 0; i < order.size(); ++i) {
                    checksum = llama_moe_expert_crc32(checksum, packed_iov[i].iov_base, packed_iov[i].iov_len);
                }
                stats.crc_ns.fetch_add(now_ns() - crc_start, std::memory_order_relaxed);
                stats.crc_reads.fetch_add(1, std::memory_order_relaxed);
                if (checksum != tiled.index->checksums.at((size_t) expert_pos)) {
                    throw std::runtime_error(format("MoE expert CRC mismatch: %s, expert %d", tiled.path.c_str(), expert));
                }
                note_crc_verified(state_idx, expert);
            } else {
                stats.crc_skipped.fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (verify_slot_enabled() &&
            !verify_slot_bytes(tiled.path, packed_offset, packed_iov, (int) order.size())) {
            throw std::runtime_error("offline tiled expert slot verification failed");
        }
#if defined(__linux__)
        // Once retained in a DSP cache slot, the same expert pages need not
        // occupy Linux page cache too. This advice changes no file bytes.
        if (!cached && packed_fd >= 0 && window_mode && env.drop_cached_expert_pages) {
            const int advice_error = posix_fadvise(packed_fd, packed_offset, tiled.stride, POSIX_FADV_DONTNEED);
            if (advice_error) moe_log("expert page-cache advice failed: %s", std::strerror(advice_error));
        }
#endif
        GGML_UNUSED(packed_fd);
        const int64_t elapsed = now_ns() - read_start;
        io.unit_total_ns = elapsed;
        if (io_out) *io_out = io;
        if (!cached) {
            if (read_to_chunk) finish_direct_read(incoming, state_idx, expert, slot_use);
            else if (global_slots) packed_slot_copy(state_idx, expert, slot_use, packed_iov, order.size(), true);
            stats.n_bytes.fetch_add(tiled.stride, std::memory_order_relaxed);
            stats.n_miss.fetch_add(1, std::memory_order_relaxed);
        }
        reader.complete();
        return elapsed;
    }

    struct iovec iov[8];
    const int n = (int) order.size();
    if (n <= 0 || n > 8) {
        throw std::runtime_error("invalid MoE packed family count for preadv");
    }
    std::vector<moe_upload_fn> uploads((size_t) n, nullptr);
    bool staging = (window_mode && k8_view_live((size_t) state_idx));
    for (int i = 0; i < n; ++i) {
        ggml_tensor * tf = tensor_for((size_t) i);
        if (!tf || !tf->buffer) throw std::runtime_error("K8 target tensor/buffer null");
        uploads[(size_t) i] = backend_upload_moe_expert(tf);
        staging = staging || uploads[(size_t) i] != nullptr;
        const int fami = (order[(size_t) i] < state.dec_bind_fams.size()) ? state.dec_bind_fams[order[(size_t) i]] : (int) order[(size_t) i];
        if (window_mode && k8_view_live((size_t) state_idx)) {
            staging = true;
            if (!uploads[(size_t) i]) {
                moe_log("K8-VIEW-UPLOAD-MISSING tensor=%s fam=%d", ggml_get_name(tf), fami);
                throw std::runtime_error("K8 view target has no upload proc");
            }
        }
        auto * vpi = (fami >= 0 && fami < 4) ? k8_peers_live((size_t) state_idx, fami) : nullptr;
        if (window_mode && vpi && vpi->size() == (size_t) this->k8_backings) {
            staging = true;
            if (!uploads[(size_t) i]) {
                moe_log("K8-UPLOAD-MISSING tensor=%s fam=%d", ggml_get_name(tf), fami);
                throw std::runtime_error("K8 group target has no upload proc");
            }
        } else if (!ggml_backend_buffer_is_host_addressable(tf->buffer)) {
            staging = true;
            if (!uploads[(size_t) i]) {
                throw std::runtime_error(format("target buffer not host-addressable and no upload proc: %s", ggml_get_name(tf)));
            }
        }
    }
    size_t nbytes = 0;
    size_t max_exp = 0;
    for (int i = 0; i < n; ++i) {
        max_exp = std::max(max_exp, bindings[order[(size_t) i]].entry->bytes_per_expert);
    }
    if (mode == 1) {
        // dummy：读进一块常驻 scratch（不碰 GPU 缓冲区）。同样是真读盘，
        // 所以 I/O 量与正常模式一致，差别只有「数据落到哪里」。
        static std::vector<uint8_t> scratch;
        if (scratch.size() < max_exp) {
            scratch.resize(max_exp);
        }
        for (int i = 0; i < n; ++i) {
            const binding & b = bindings[order[(size_t) i]];
            iov[i].iov_base = scratch.data();
            iov[i].iov_len  = b.entry->bytes_per_expert;
            nbytes += b.entry->bytes_per_expert;
        }
    } else if (staging && mode == 0) {
        // HTP consumes tiled weights, so raw disk bytes require backend upload.
        static thread_local std::vector<uint8_t> raw;
        size_t total = 0;
        for (int i = 0; i < n; ++i) total += bindings[order[(size_t) i]].entry->bytes_per_expert;
        raw.resize(total);
        size_t pos = 0;
        for (int i = 0; i < n; ++i) {
            const binding & b = bindings[order[(size_t) i]];
            iov[i].iov_base = raw.data() + pos;
            iov[i].iov_len = b.entry->bytes_per_expert;
            pos += iov[i].iov_len;
        }
        nbytes = total;
    } else {
        for (int i = 0; i < n; ++i) {
            const binding & b = bindings[order[(size_t) i]];
            iov[i].iov_base = (uint8_t *) tensor_for(i)->data + (size_t) slot_for(i) * b.entry->bytes_per_expert;
            iov[i].iov_len  = b.entry->bytes_per_expert;
            k8_note(i, iov[i].iov_base, iov[i].iov_len, tensor_for(i));
            nbytes += b.entry->bytes_per_expert;
        }
    }
    const int fd = fd_for(path);
    const size_t offset = base + (size_t) expert_pos * stride;

    if (mode == 2) {
        // 记账照做（让上层以为读成功了），但不落盘 —— 用于隔离 I/O 与结构开销。
        stats.n_miss.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }

    const int delay_us = read_delay_us();
    if (delay_us > 0) {
        std::this_thread::sleep_for(std::chrono::microseconds(delay_us));
    }

    const int64_t t0 = now_ns();
    readv_span(fd, offset, iov, n, &io);
    if (staging && mode == 0) {
        const int64_t upload0 = now_ns();
        for (int i = 0; i < n; ++i) {
            const binding & b = bindings[order[(size_t) i]];
            if (uploads[(size_t) i]) {
                if (window_mode) {
                    ggml_tensor * ut = tensor_for((size_t) i);
                    moe_log("K8-UPLOAD tf=%s ne2=%lld type=%d nb2=%zu slot=%d view=%d",
                            ggml_get_name(ut), (long long) ut->ne[2], (int) ut->type,
                            (size_t) ut->nb[2], slot_for((size_t) i), (int) (ut->view_src != nullptr));
                }
                if (!uploads[(size_t) i](tensor_for((size_t) i), slot_for((size_t) i), iov[i].iov_base, iov[i].iov_len)) {
                    throw std::runtime_error(format("backend cannot upload MoE expert slot: %s", ggml_get_name(tensor_for((size_t) i))));
                }
            } else {
                memcpy((uint8_t *) tensor_for((size_t) i)->data + (size_t) slot_for((size_t) i) * b.entry->bytes_per_expert, iov[i].iov_base, iov[i].iov_len);
            }
        }
        io.upload_ns += now_ns() - upload0;
        io.upload_bytes += nbytes;
    }
    const int64_t dt = now_ns() - t0;
    io.unit_total_ns = dt;
    if (io_out) *io_out = io;
    stats.pread_ns.fetch_add(dt, std::memory_order_relaxed);
    stats.n_bytes.fetch_add(nbytes, std::memory_order_relaxed);
    stats.n_miss.fetch_add(1, std::memory_order_relaxed);
    reader.complete();
    return dt;
}



/// 一次 preadv 读 k 个物理相邻的专家。返回 false = 布局不支持合并，调用方必须
/// 逐专家回退（`read_expert_directv`）；返回 true 时 out 里是本段的耗时/字节/路径。
///
/// `allow_merge` 由调用方的 `merge_gate::decide()` 给出；本函数不再自己读 env /
/// read_mode，避免同一个门控在两处各写一份布尔式。
bool llama_moe_slot_runtime::impl::read_run_directv(const layer_state & state, const pending_install * items, int k,
                      bool window_mode, bool allow_merge, run_io_outcome & out) {
    if (k <= 1 || !allow_merge) {
        return false;
    }
    const auto layout = select_io_layout(state, window_mode);
    const std::vector<binding> & bindings = *layout.bindings;
    const std::vector<size_t>  & order    = *layout.order;
    const std::string          & path     = *layout.path;
    const size_t base   = layout.base;
    const size_t stride = layout.stride;
    const tiled_span & tiled = *layout.tiled;
    const int n_fam = merge_layout_families(layout);
    if (n_fam < 0) {
        return false;
    }
    int32_t pos0 = -1;
    if (!check_run_positions(k, [&](int i) -> int32_t {
        const int32_t e = items[i].expert;
        return (e < 0 || (size_t) e >= state.expert_to_pos.size() || items[i].slot < 0)
            ? -1 : state.expert_to_pos[(size_t) e];
    }, pos0) || !merge_iov_within_limit(k, n_fam)) {
        return false;
    }

    const int32_t trace_layer = (int32_t) (&state - layers.data());
    auto context = handoff_thread.trace == &handoff_trace ? handoff_thread.context
        : moe_handoff_context{0, 0, trace_layer, 0, "other", 0, window_mode ? "window" : "bank"};
    if (!context.io_id) context.io_id = handoff_trace.new_io_id();
    moe_handoff_scope scope(handoff_trace.enabled() ? &handoff_trace : nullptr, context,
                            items[0].expert, items[0].slot);
    const bool demand = handoff_trace.enabled() && std::strcmp(context.source, "demand") == 0;
    moe_handoff_span reader(handoff_trace, demand ? "DEMAND_READ_BEGIN" : "OTHER_READ_BEGIN",
        demand ? "DEMAND_READ_DONE" : "OTHER_READ_DONE", context, items[0].expert, items[0].slot);
    const int delay_us = read_delay_us();
    if (delay_us > 0) {
        std::this_thread::sleep_for(std::chrono::microseconds(delay_us));
    }

    std::vector<struct iovec> iov;
    iov.reserve((size_t) k * (size_t) n_fam);
    size_t total = 0;
    const int64_t t0 = now_ns();
    llama_moe_io_span_timing io;

    // a) Offline tiled bundle: match read_expert_directv() by keying off
    //    tiled.stride (covers both manifest-discovered App bundles and
    //    LLAMA_MOE_HTP_PACKED_DIR). Supports per-expert CRC32 verification and
    //    shared_binding_base (chunk_pool_share_slots=1) peer addressing.
    if (tiled.stride) {
        if (global_slots || (direct_buft && direct_small) ||
            (window_mode && k8_view_live((size_t) trace_layer))) {
            return false;
        }
        if (tiled.index && verify_crc_enabled() &&
            (size_t) pos0 + (size_t) k > tiled.index->checksums.size()) {
            return false;
        }
        size_t packed_stride = 0;
        for (int f = 0; f < n_fam; ++f) {
            const binding & b = bindings[order[(size_t) f]];
            if (!b.tiled_bytes) {
                return false;
            }
            packed_stride += b.tiled_bytes;
        }
        if (packed_stride != tiled.stride) {
            return false;
        }
        const bool shared = window_mode && state.shared_binding_base != 0;
        if (shared) {
            if (state.k8_group_width <= 0 ||
                (size_t) trace_layer >= window_arenas.size() || !window_arenas[(size_t) trace_layer] ||
                state.shared_pack_order.size() < (size_t) n_fam) {
                return false;
            }
        }
        for (int e = 0; e < k; ++e) {
            const int32_t slot_use = items[e].slot;
            for (int f = 0; f < n_fam; ++f) {
                const binding & b = bindings[order[(size_t) f]];
                ggml_tensor * target = b.tensor;
                int32_t local_slot = slot_use;
                if (shared) {
                    const size_t entry_idx = state.shared_pack_order[(size_t) f];
                    const auto & k8_entries = window_arenas[(size_t) trace_layer]->k8_entries;
                    const int32_t group = slot_use / state.k8_group_width;
                    if (slot_use < 0 || entry_idx >= k8_entries.size() ||
                        group < 0 || (size_t) group >= k8_entries[entry_idx].peers.size()) {
                        return false;
                    }
                    target = k8_entries[entry_idx].peers[(size_t) group];
                    local_slot = slot_use % state.k8_group_width;
                } else if (window_mode) {
                    const int fam0 = (order[(size_t) f] < state.dec_bind_fams.size())
                        ? state.dec_bind_fams[order[(size_t) f]] : (int) order[(size_t) f];
                    auto * vp = (fam0 >= 0 && fam0 < 4) ? k8_peers_live((size_t) trace_layer, fam0) : nullptr;
                    if (vp && vp->size() == (size_t) this->k8_backings && (*vp)[0] && (*vp)[0]->ne[2] > 0) {
                        const int per = (int) (*vp)[0]->ne[2];
                        const int g = slot_use / per;
                        if (g < 0 || g >= this->k8_backings || !(*vp)[(size_t) g] || !(*vp)[(size_t) g]->buffer) {
                            return false;
                        }
                        target = (*vp)[(size_t) g];
                        local_slot = slot_use % per;
                    } else {
                        auto kit = k8_base.find(target);
                        if (kit != k8_base.end()) {
                            target = kit->second;
                        }
                    }
                } else {
                    auto kit = k8_base.find(target);
                    if (kit != k8_base.end()) {
                        target = kit->second;
                    }
                }
                if (!target || !target->data || local_slot < 0 || local_slot >= target->ne[2]) {
                    return false;
                }
                iov.push_back({ (uint8_t *) target->data + (size_t) local_slot * b.tiled_bytes, b.tiled_bytes });
                total += b.tiled_bytes;
            }
        }
        const size_t offset = (size_t) pos0 * tiled.stride;
        if (llama_moe::merge_read_hardening::span_needs_buffered_fallback(
                moe_o_direct(), offset, total)) {
            return false;   // O_DIRECT 非对齐 -> 调用方逐专家回退（RK-3）
        }
        const int packed_fd = tiled_fd_for(*this, layout);
        readv_span(packed_fd, offset, iov.data(), (int) iov.size(), &io);
        if (tiled.index && verify_crc_enabled()) {
            uint64_t verified = 0;
            uint64_t skipped  = 0;
            int64_t  crc_ns_local = 0;
            for (int e = 0; e < k; ++e) {
                if (!need_crc_verify(trace_layer, items[e].expert)) {
                    ++skipped;
                    continue;
                }
                const int64_t crc_start = now_ns();
                uint32_t checksum = 0;
                for (int f = 0; f < n_fam; ++f) {
                    const auto & seg = iov[(size_t) e * (size_t) n_fam + (size_t) f];
                    checksum = llama_moe_expert_crc32(checksum, seg.iov_base, seg.iov_len);
                }
                crc_ns_local += now_ns() - crc_start;
                if (checksum != tiled.index->checksums.at((size_t) (pos0 + e))) {
                    stats.crc_ns.fetch_add(crc_ns_local, std::memory_order_relaxed);
                    stats.crc_reads.fetch_add(verified + 1, std::memory_order_relaxed);
                    if (skipped) stats.crc_skipped.fetch_add(skipped, std::memory_order_relaxed);
                    throw std::runtime_error(format("MoE expert CRC mismatch: %s, expert %d",
                                                    tiled.path.c_str(), items[e].expert));
                }
                note_crc_verified(trace_layer, items[e].expert);
                ++verified;
            }
            if (verified) {
                stats.crc_ns.fetch_add(crc_ns_local, std::memory_order_relaxed);
                stats.crc_reads.fetch_add(verified, std::memory_order_relaxed);
            }
            if (skipped) {
                stats.crc_skipped.fetch_add(skipped, std::memory_order_relaxed);
            }
        }
#if defined(__linux__)
        if (window_mode && env.drop_cached_expert_pages) {
            const int advice_error = posix_fadvise(packed_fd, offset, (off_t) total, POSIX_FADV_DONTNEED);
            if (advice_error) {
                moe_log("expert page-cache advice failed: %s", std::strerror(advice_error));
            }
        }
#endif
        if (verify_slot_enabled() &&
            !verify_slot_bytes(tiled.path, offset, iov.data(), (int) iov.size())) {
            throw std::runtime_error("offline tiled merged expert slot verification failed");
        }
        out.scatter = false;
    } else {
        std::vector<moe_upload_fn> uploads((size_t) n_fam, nullptr);
        bool staging = false;
        size_t sum_bytes = 0;
        for (int f = 0; f < n_fam; ++f) {
            const binding & b = bindings[order[(size_t) f]];
            uploads[(size_t) f] = backend_upload_moe_expert(b.tensor);
            staging = staging || uploads[(size_t) f] != nullptr;
            sum_bytes += b.entry->bytes_per_expert;
        }
        // 文件里每专家 stride 必须等于各 family 字节之和，才能把连续段拼成一组 iovec。
        if (sum_bytes != stride) {
            return false;
        }
        const size_t run_bytes = (size_t) k * stride;
        if (staging) {
            // b) scratch + scatter：先读进复用缓冲，再逐 (专家, family) 落到 slot。
            if (run_bytes > merge_scratch_bytes()) {
                return false;
            }
            static thread_local std::vector<uint8_t> scratch;
            if (scratch.size() < run_bytes) {
                scratch.resize(run_bytes);
            }
            size_t at = 0;
            for (int e = 0; e < k; ++e) {
                for (int f = 0; f < n_fam; ++f) {
                    const size_t bytes = bindings[order[(size_t) f]].entry->bytes_per_expert;
                    iov.push_back({ scratch.data() + at, bytes });
                    at += bytes;
                }
            }
            const size_t run_offset = base + (size_t) pos0 * stride;
            if (llama_moe::merge_read_hardening::span_needs_buffered_fallback(
                    moe_o_direct(), run_offset, run_bytes)) {
                return false;   // O_DIRECT 非对齐 -> 调用方逐专家回退（RK-3）
            }
            const int fd = fd_for(path);
            readv_span(fd, run_offset, iov.data(), (int) iov.size(), &io);
            const int64_t upload0 = now_ns();
            size_t src = 0;
            for (int e = 0; e < k; ++e) {
                for (int f = 0; f < n_fam; ++f) {
                    const binding & b = bindings[order[(size_t) f]];
                    const size_t bytes = b.entry->bytes_per_expert;
                    if (uploads[(size_t) f]) {
                        if (!uploads[(size_t) f](b.tensor, items[e].slot, scratch.data() + src, bytes)) {
                            throw std::runtime_error(format(
                                "backend cannot upload merged MoE expert slot: %s", ggml_get_name(b.tensor)));
                        }
                    } else {
                        memcpy((uint8_t *) b.tensor->data + (size_t) items[e].slot * bytes,
                               scratch.data() + src, bytes);
                    }
                    src += bytes;
                }
            }
            io.upload_ns += now_ns() - upload0;
            io.upload_bytes += run_bytes;
            total = run_bytes;
            out.scatter = true;
        } else {
            // a) zero-copy：每 (专家, family) 直接指向目标 slot。
            plan_raw_zerocopy_iov(layout, k, [&](int e) { return items[e].slot; }, iov, total);
            const size_t run_offset = base + (size_t) pos0 * stride;
            if (llama_moe::merge_read_hardening::span_needs_buffered_fallback(
                    moe_o_direct(), run_offset, total)) {
                return false;   // O_DIRECT 非对齐 -> 调用方逐专家回退（RK-3）
            }
            const int fd = fd_for(path);
            readv_span(fd, run_offset, iov.data(), (int) iov.size(), &io);
            out.scatter = false;
        }
        if (verify_slot_enabled() &&
            !verify_slot_bytes(path, base + (size_t) pos0 * stride, iov.data(), (int) iov.size())) {
            throw std::runtime_error("merged expert slot verification failed");
        }
    }

    out.ns = now_ns() - t0;
    io.unit_total_ns = out.ns;
    out.io = io;
    out.bytes = total;
    stats.pread_ns.fetch_add(out.ns, std::memory_order_relaxed);
    stats.n_bytes.fetch_add(total, std::memory_order_relaxed);
    stats.n_miss.fetch_add((uint64_t) k, std::memory_order_relaxed);
    reader.complete();
    return true;
}



/// ── R4a：预读的批量 preadv ─────────────────────────────────────────────
///
/// 与 read_run_directv（demand/R3）分开：预读有自己的开关 MERGE_PREFETCH，
/// 且只处理**零拷贝可行**的布局（离线 tiled 包 / raw 非 staging）。以下情况
/// 返回 false，调用方必须逐专家回退（并重读整段）：
///   * family stride 与文件布局不一致；
///   * raw staging（需要 upload hook，tiled 字节不能直接落 slot）；
///   * O_DIRECT 下 offset/总长度不是 512 的倍数；
///   * IOV_MAX 超限。
/// slot 不连续**不是**回退条件：iovec 各自带地址，文件顺序才是硬约束。
/// 调用方已经按 `merge_gate::decide().merge_prefetch` 门控；这里只做布局判据，
/// 不再重复读 MERGE_PREFETCH / read_mode。
bool llama_moe_slot_runtime::impl::read_prefetch_run_directv(const layer_state & state,
                               const std::vector<llama_moe::prefetch_merge::item> & items,
                               const std::vector<int> & order,
                               const llama_moe::prefetch_merge::unit & u,
                               bool window_mode, run_io_outcome & out) {
    if (u.count <= 1) {
        return false;
    }
    const auto layout = select_io_layout(state, window_mode);
    const std::vector<binding> & bindings = *layout.bindings;
    const std::vector<size_t>  & fam_order = *layout.order;
    const std::string          & path     = *layout.path;
    const size_t base   = layout.base;
    const size_t stride = layout.stride;
    const int n_fam = merge_layout_families(layout);
    if (n_fam < 0 || !merge_iov_within_limit(u.count, n_fam)) {
        return false;
    }
    int32_t pos0 = -1;
    if (!check_run_positions(u.count, [&](int j) -> int32_t {
        const auto & it = items[(size_t) order[(size_t) (u.first + j)]];
        return (it.slot < 0 || it.pos < 0) ? -1 : it.pos;
    }, pos0)) {
        return false;
    }

    std::vector<struct iovec> iov;
    iov.reserve((size_t) u.count * (size_t) n_fam);
    size_t total = 0;
    const int32_t trace_layer = (int32_t) (&state - layers.data());
    auto context = handoff_thread.trace == &handoff_trace ? handoff_thread.context
        : moe_handoff_context{0, 0, trace_layer, 0, "other", 0, window_mode ? "window" : "bank"};
    if (!context.io_id) context.io_id = handoff_trace.new_io_id();
    moe_handoff_scope scope(handoff_trace.enabled() ? &handoff_trace : nullptr, context,
                            items[(size_t) order[(size_t) u.first]].expert,
                            items[(size_t) order[(size_t) u.first]].slot);
    const bool prefetch = handoff_trace.enabled() && std::strcmp(context.source, "prefetch") == 0;
    moe_handoff_span reader(handoff_trace, prefetch ? "PF_READ_BEGIN" : "OTHER_READ_BEGIN",
        prefetch ? "PF_READ_DONE" : "OTHER_READ_DONE", context,
        items[(size_t) order[(size_t) u.first]].expert,
        items[(size_t) order[(size_t) u.first]].slot);
    const int delay_us = read_delay_us();
    if (delay_us > 0) {
        std::this_thread::sleep_for(std::chrono::microseconds(delay_us));
    }

    const int64_t t0 = now_ns();
    llama_moe_io_span_timing io;
    const tiled_span & tiled = window_mode ? state.dec_tiled : state.tiled;
    if (tiled.stride) {
        if (global_slots || (direct_buft && direct_small) ||
            (window_mode && k8_view_live((size_t) trace_layer))) {
            return false;
        }
        if (tiled.index && verify_crc_enabled() &&
            (size_t) pos0 + (size_t) u.count > tiled.index->checksums.size()) {
            return false;
        }
        size_t packed_stride = 0;
        for (int f = 0; f < n_fam; ++f) {
            const binding & b = bindings[fam_order[(size_t) f]];
            if (!b.tiled_bytes) {
                return false;
            }
            packed_stride += b.tiled_bytes;
        }
        if (packed_stride != tiled.stride) {
            return false;
        }
        const bool shared = window_mode && state.shared_binding_base != 0;
        if (shared) {
            if (state.k8_group_width <= 0 ||
                (size_t) trace_layer >= window_arenas.size() || !window_arenas[(size_t) trace_layer] ||
                state.shared_pack_order.size() < (size_t) n_fam) {
                return false;
            }
        }
        const size_t offset = (size_t) pos0 * tiled.stride;
        for (int j = 0; j < u.count; ++j) {
            const auto & it = items[(size_t) order[(size_t) (u.first + j)]];
            const int32_t slot_use = it.slot;
            for (int f = 0; f < n_fam; ++f) {
                const binding & b = bindings[fam_order[(size_t) f]];
                ggml_tensor * target = b.tensor;
                int32_t local_slot = slot_use;
                if (shared) {
                    const size_t entry_idx = state.shared_pack_order[(size_t) f];
                    const auto & k8_entries = window_arenas[(size_t) trace_layer]->k8_entries;
                    const int32_t group = slot_use / state.k8_group_width;
                    if (slot_use < 0 || entry_idx >= k8_entries.size() ||
                        group < 0 || (size_t) group >= k8_entries[entry_idx].peers.size()) {
                        return false;
                    }
                    target = k8_entries[entry_idx].peers[(size_t) group];
                    local_slot = slot_use % state.k8_group_width;
                } else if (window_mode) {
                    const int fam0 = (fam_order[(size_t) f] < state.dec_bind_fams.size())
                        ? state.dec_bind_fams[fam_order[(size_t) f]] : (int) fam_order[(size_t) f];
                    auto * vp = (fam0 >= 0 && fam0 < 4) ? k8_peers_live((size_t) trace_layer, fam0) : nullptr;
                    if (vp && vp->size() == (size_t) this->k8_backings && (*vp)[0] && (*vp)[0]->ne[2] > 0) {
                        const int per = (int) (*vp)[0]->ne[2];
                        const int g = slot_use / per;
                        if (g < 0 || g >= this->k8_backings || !(*vp)[(size_t) g] || !(*vp)[(size_t) g]->buffer) {
                            return false;
                        }
                        target = (*vp)[(size_t) g];
                        local_slot = slot_use % per;
                    } else {
                        auto kit = k8_base.find(target);
                        if (kit != k8_base.end()) {
                            target = kit->second;
                        }
                    }
                } else {
                    auto kit = k8_base.find(target);
                    if (kit != k8_base.end()) {
                        target = kit->second;
                    }
                }
                if (!target || !target->data || local_slot < 0 || local_slot >= target->ne[2]) {
                    return false;
                }
                iov.push_back({ (uint8_t *) target->data + (size_t) local_slot * b.tiled_bytes, b.tiled_bytes });
                total += b.tiled_bytes;
            }
        }
        if (llama_moe::merge_read_hardening::span_needs_buffered_fallback(
                moe_o_direct(), offset, total)) {
            return false;   // O_DIRECT 对齐不满足 -> 逐专家回退
        }
        auto & cached_fd = window_mode ? state.dec_tiled_fd : state.tiled_fd;
        int packed_fd = cached_fd.load(std::memory_order_acquire);
        if (packed_fd < 0) {
            packed_fd = fd_for(tiled.path);
            cached_fd.store(packed_fd, std::memory_order_release);
        }
        readv_span(packed_fd, offset, iov.data(), (int) iov.size(), &io);
        if (tiled.index && verify_crc_enabled()) {
            uint64_t verified = 0;
            uint64_t skipped  = 0;
            int64_t  crc_ns_local = 0;
            for (int j = 0; j < u.count; ++j) {
                const auto & it = items[(size_t) order[(size_t) (u.first + j)]];
                if (!need_crc_verify(trace_layer, it.expert)) {
                    ++skipped;
                    continue;
                }
                const int64_t crc_start = now_ns();
                uint32_t checksum = 0;
                for (int f = 0; f < n_fam; ++f) {
                    const auto & seg = iov[(size_t) j * (size_t) n_fam + (size_t) f];
                    checksum = llama_moe_expert_crc32(checksum, seg.iov_base, seg.iov_len);
                }
                crc_ns_local += now_ns() - crc_start;
                if (checksum != tiled.index->checksums.at((size_t) (pos0 + j))) {
                    stats.crc_ns.fetch_add(crc_ns_local, std::memory_order_relaxed);
                    stats.crc_reads.fetch_add(verified + 1, std::memory_order_relaxed);
                    if (skipped) stats.crc_skipped.fetch_add(skipped, std::memory_order_relaxed);
                    throw std::runtime_error(format("MoE expert CRC mismatch (prefetch merged): %s, expert %d",
                                                    tiled.path.c_str(), it.expert));
                }
                note_crc_verified(trace_layer, it.expert);
                ++verified;
            }
            if (verified) {
                stats.crc_ns.fetch_add(crc_ns_local, std::memory_order_relaxed);
                stats.crc_reads.fetch_add(verified, std::memory_order_relaxed);
            }
            if (skipped) {
                stats.crc_skipped.fetch_add(skipped, std::memory_order_relaxed);
            }
        }
#if defined(__linux__)
        if (window_mode && env.drop_cached_expert_pages) {
            const int advice_error = posix_fadvise(packed_fd, offset, (off_t) total, POSIX_FADV_DONTNEED);
            if (advice_error) {
                moe_log("expert page-cache advice failed: %s", std::strerror(advice_error));
            }
        }
#endif
        if (verify_slot_enabled() &&
            !verify_slot_bytes(tiled.path, offset, iov.data(), (int) iov.size())) {
            throw std::runtime_error("offline tiled merged prefetch slot verification failed");
        }
        out.scatter = false;
    } else {
        size_t sum_bytes = 0;
        for (int f = 0; f < n_fam; ++f) {
            const binding & b = bindings[fam_order[(size_t) f]];
            if (backend_upload_moe_expert(b.tensor)) {
                return false;   // raw staging/upload-hook：逐专家回退
            }
            sum_bytes += b.entry->bytes_per_expert;
        }
        if (sum_bytes != stride) {
            return false;
        }
        const size_t offset = base + (size_t) pos0 * stride;
        plan_raw_zerocopy_iov(layout, u.count,
            [&](int j) { return items[(size_t) order[(size_t) (u.first + j)]].slot; },
            iov, total);
        if (llama_moe::merge_read_hardening::span_needs_buffered_fallback(
                moe_o_direct(), offset, total)) {
            return false;
        }
        const int fd = fd_for(path);
        readv_span(fd, offset, iov.data(), (int) iov.size(), &io);
        if (verify_slot_enabled() &&
            !verify_slot_bytes(path, offset, iov.data(), (int) iov.size())) {
            throw std::runtime_error("merged prefetch slot verification failed");
        }
        out.scatter = false;
    }

    out.ns = now_ns() - t0;
    io.unit_total_ns = out.ns;
    out.io = io;
    out.bytes = total;
    stats.pread_ns.fetch_add(out.ns, std::memory_order_relaxed);
    stats.n_bytes.fetch_add(total, std::memory_order_relaxed);
    stats.n_miss.fetch_add((uint64_t) u.count, std::memory_order_relaxed);
    reader.complete();
    return true;
}



// ── R4a：预读 batch 的认领 / 排序 / 合并 / 发布 ─────────────────────────
void llama_moe_slot_runtime::impl::record_prefetch_projection(const llama_moe::prefetch_merge::stats & p) {
    if (p.experts <= 0) return;
    pf_proj_runs.fetch_add((uint64_t) p.runs, std::memory_order_relaxed);
    pf_proj_syscalls.fetch_add((uint64_t) p.syscalls, std::memory_order_relaxed);
    pf_proj_experts.fetch_add((uint64_t) p.experts, std::memory_order_relaxed);
    pf_proj_zerocopy.fetch_add((uint64_t) p.zerocopy_runs, std::memory_order_relaxed);
    pf_proj_scatter.fetch_add((uint64_t) p.scatter_runs, std::memory_order_relaxed);
}



void llama_moe_slot_runtime::impl::project_prefetch_tasks(const std::vector<lookahead_expert_prefetch::task> & tasks) {
    // 是否投影已由调用方的 decide().project_prefetch 决定；这里只防空批/单专家。
    if (tasks.size() < 2) return;
    const auto & st = layers[(size_t) tasks.front().layer];
    std::vector<llama_moe::prefetch_merge::item> items;
    items.reserve(tasks.size());
    for (const auto & t : tasks) {
        llama_moe::prefetch_merge::item it;
        it.layer  = t.layer;
        it.expert = t.expert;
        it.slot   = t.to_window ? t.request.slot : t.slot;
        it.pos    = (t.expert >= 0 && (size_t) t.expert < st.expert_to_pos.size())
            ? st.expert_to_pos[(size_t) t.expert] : -1;
        items.push_back(it);
    }
    const auto plan = llama_moe::prefetch_merge::plan_batch(
        items, 1, merge_max_experts(), false);
    record_prefetch_projection(plan.projection);
}



/// 单专家读：与 lookahead.init 里的 read_fn 完全同构（mode=0 / 回退 / mode=1
/// 都走它）。
lookahead_expert_prefetch::read_result llama_moe_slot_runtime::impl::read_prefetch_one(const lookahead_expert_prefetch::task & t) {
    if (direct_prefetch) {
        return prefetch_direct_expert(t.layer, t.expert);
    }
    auto & st = layers[(size_t) t.layer];
    if (t.to_window && st.manager) {
        return install_managed_prefetch(t.layer, t.expert, t.request);
    }
    if (t.to_window) {
        return install_prefetch_into_window(t.layer, t.expert);
    }
    read_expert_directv(st, t.expert, t.slot);
    return lookahead_expert_prefetch::read_result::published;
}



/// 同一层同一 epoch 的一批预读 task。
///
/// mode=0 / 单专家 / io_budget / dummy-skip：逐专家走旧路径（mode=1 先算投影）。
/// mode=2：先按 expert_to_pos 排序再认领 slot（让相邻专家更容易落到相邻 slot），
/// 连续 position 切 run，一次 preadv 落各 slot；成功后逐个 finish/publish。
/// 任何 run 失败都重读**整个 run**（见 execute_plan）。
std::vector<lookahead_expert_prefetch::read_result> llama_moe_slot_runtime::impl::install_prefetch_batch(
    const std::vector<lookahead_expert_prefetch::task> & tasks) {
    using pf_result = lookahead_expert_prefetch::read_result;
    std::vector<pf_result> results(tasks.size(), pf_result::skipped);
    const int n = (int) tasks.size();
    if (n <= 0) return results;
    if (direct_prefetch) {
        for (int i = 0; i < n; ++i) results[(size_t) i] = prefetch_direct_expert(tasks[(size_t) i].layer, tasks[(size_t) i].expert);
        return results;
    }

    // 预读合并的门控统一由纯函数给出：mode=0 / 单专家 / io_budget /
    // dummy-skip 都只走逐专家路径；mode=1 与「运行期被禁用」仍保留投影。
    const llama_moe::merge_gate::decision gate = llama_moe::merge_gate::decide({
        merge_reads_mode(), merge_prefetch_mode(), io_budget ? 1 : 0, read_mode(),
        n, false, true});
    record_merge_gate_prefetch(gate, n);
    if (!gate.project_prefetch) {
        // mode=0，或 n==1（改动前的单专家早退：连投影都不算）。
        for (int i = 0; i < n; ++i) results[(size_t) i] = read_prefetch_one(tasks[(size_t) i]);
        return results;
    }
    // 只统计 / 运行期禁用合并：投影先算，实际仍逐专家。
    if (!gate.merge_prefetch) {
        project_prefetch_tasks(tasks);
        for (int i = 0; i < n; ++i) results[(size_t) i] = read_prefetch_one(tasks[(size_t) i]);
        return results;
    }

    const int32_t layer = tasks.front().layer;
    if (layer < 0 || (size_t) layer >= layers.size()) {
        for (int i = 0; i < n; ++i) results[(size_t) i] = read_prefetch_one(tasks[(size_t) i]);
        return results;
    }
    auto & st = layers[(size_t) layer];
    const bool window_mode = tasks.front().to_window;

    struct claim_state {
        bool active = false;
        bool finished = false;
        llama_moe::slot_manager::ticket request;
        int32_t slot = -1;
    };
    std::vector<claim_state> claims((size_t) n);

    // 先按物理 position 排序再认领：不改数据落点语义，只让 slot 分配更连续。
    std::vector<int> sorted((size_t) n);
    std::iota(sorted.begin(), sorted.end(), 0);
    std::stable_sort(sorted.begin(), sorted.end(), [&](int a, int b) {
        const int32_t ea = tasks[(size_t) a].expert;
        const int32_t eb = tasks[(size_t) b].expert;
        const int32_t pa = (ea >= 0 && (size_t) ea < st.expert_to_pos.size()) ? st.expert_to_pos[(size_t) ea] : INT32_MAX;
        const int32_t pb = (eb >= 0 && (size_t) eb < st.expert_to_pos.size()) ? st.expert_to_pos[(size_t) eb] : INT32_MAX;
        if (pa != pb) return pa < pb;
        return a < b;
    });

    for (int i : sorted) {
        const auto & t = tasks[(size_t) i];
        if (t.expert < 0 || (size_t) t.expert >= st.expert_to_pos.size() ||
            st.expert_to_pos[(size_t) t.expert] < 0) {
            continue;
        }
        if (t.to_window && st.manager) {
            auto context = handoff_request({t.job, t.epoch, t.layer, t.rows, "prefetch", 0, "window"}, t.request);
            handoff_trace.emit("PF_CLAIM_WAIT", context, t.expert);
            llama_moe::slot_manager::result r;
            {
                std::lock_guard<std::mutex> lock(st.mutex);
                handoff_trace.emit("PF_CLAIM_LOCKED", context, t.expert);
                r = st.manager->start_queued(t.request);
                context = handoff_request(context, r.request ? r.request : t.request);
                handoff_trace.emit("PF_CLAIM_RESULT", context, t.expert, r.request.slot, (int32_t) r.action);
                if (r.owner) trace_managed_claim(st, r, context);
            }
            if (!r.owner) {
                if (r.action == llama_moe::slot_manager::outcome::stale) {
                    ++manager_stale; handoff_trace.emit("CANCELLED_STALE_TASK", context, t.expert);
                } else {
                    moe_handoff_detail detail;
                    const bool quota = r.action == llama_moe::slot_manager::outcome::writer_limit;
                    detail.reason = quota ? "writer_limit" : "capacity";
                    if (quota) ++manager_quota_skipped; else ++manager_capacity_skipped;
                    handoff_trace.emit("REQUEST_CANCELLED", context, t.expert, -1, (int32_t) r.action, 0, {}, detail);
                }
                continue;
            }
            claims[(size_t) i].active = true;
            claims[(size_t) i].request = r.request;
            claims[(size_t) i].slot = r.request.slot;
        } else if (t.to_window) {
            auto context = handoff_thread.context; context.io_id = handoff_trace.new_io_id();
            handoff_trace.emit("PF_CLAIM_WAIT", context, t.expert);
            int32_t slot = -1;
            {
                std::lock_guard<std::mutex> lock(st.mutex);
                handoff_trace.emit("PF_CLAIM_LOCKED", context, t.expert);
                slot = claim_slot_in_window(st, t.expert, false, handoff_trace.enabled() ? &context : nullptr);
                handoff_trace.emit("PF_CLAIM_RESULT", context, t.expert, slot, slot >= 0 ? 1 : 0);
                if (slot >= 0) handoff_trace.emit("LEGACY_SLOT_CLAIM", context, t.expert, slot);
            }
            if (slot < 0) {
                continue;
            }
            claims[(size_t) i].active = true;
            claims[(size_t) i].slot = slot;
        } else {
            // 乒乓区：slot 在 arm() 时已固化，且 cap=1，不存在并发重复。
            if (t.slot < 0) continue;
            claims[(size_t) i].active = true;
            claims[(size_t) i].slot = t.slot;
        }
    }

    std::vector<pfmerge::item> items;
    std::vector<int> src;
    items.reserve((size_t) n);
    src.reserve((size_t) n);
    for (int i = 0; i < n; ++i) {
        if (!claims[(size_t) i].active) continue;
        pfmerge::item it;
        it.layer  = layer;
        it.expert = tasks[(size_t) i].expert;
        it.slot   = claims[(size_t) i].slot;
        it.pos    = st.expert_to_pos[(size_t) it.expert];
        items.push_back(it);
        src.push_back(i);
    }
    if (items.empty()) {
        return results;
    }

    const auto plan = pfmerge::plan_batch(items, 2, merge_max_experts(), true);
    record_prefetch_projection(plan.projection);

    auto finish_item = [&](int idx, bool data_ready) {
        const int ti = src[(size_t) idx];
        const auto & t = tasks[(size_t) ti];
        auto & c = claims[(size_t) ti];
        auto context = handoff_request({t.job, t.epoch, t.layer, t.rows, "prefetch", 0,
            t.to_window ? "window" : "bank"}, c.request);
        if (t.to_window && st.manager) {
            moe_handoff_scope scope(handoff_trace.enabled() ? &handoff_trace : nullptr, context,
                                    t.expert, c.slot);
            handoff_trace.emit("PF_READ_SUBMIT", context, t.expert, c.slot);
            (void) read_managed_expert(st, c.request, llama_moe::io_admission::origin::prefetch,
                                       false, data_ready);
            handoff_trace.emit("PF_PUBLISH_WAIT", context, t.expert, c.slot);
            std::lock_guard<std::mutex> lock(st.mutex);
            handoff_trace.emit("PF_PUBLISH_LOCKED", context, t.expert, c.slot);
            const bool accepted = finish_managed(st, c.request, context, true);
            if (accepted) {
                ++st.n_prefetch_published;
                mark_stage2_table_dirty(st);
            }
            results[(size_t) ti] = accepted ? pf_result::published : pf_result::discarded;
        } else {
            if (!data_ready) {
                moe_handoff_scope scope(handoff_trace.enabled() ? &handoff_trace : nullptr, context,
                                        t.expert, c.slot);
                handoff_trace.emit("IO_OWNER", context, t.expert, c.slot,
                    (int32_t) llama_moe::slot_manager::origin::prefetch);
                read_expert_directv(st, t.expert, c.slot, window_mode);
            }
            if (t.to_window) {
                std::lock_guard<std::mutex> lock(st.mutex);
                const bool published = publish_slot_in_window(st, t.expert, c.slot);
                results[(size_t) ti] = published ? pf_result::published : pf_result::discarded;
            } else {
                results[(size_t) ti] = pf_result::published;
            }
        }
        c.finished = true;
    };

    pfmerge::exec_stats exec;
    try {
        exec = pfmerge::execute_plan(plan,
            [&](const std::vector<int> & order, const pfmerge::unit & u) {
                run_io_outcome out;
                return read_prefetch_run_directv(st, items, order, u, window_mode, out);
            },
            [&](int idx) { finish_item(idx, false); },
            [&](const std::vector<int> & order, const pfmerge::unit & u) {
                for (int j = 0; j < u.count; ++j) {
                    finish_item(order[(size_t) (u.first + j)], true);
                }
            });
    } catch (...) {
        const auto error = std::current_exception();
        for (int i = 0; i < n; ++i) {
            auto & c = claims[(size_t) i];
            if (!c.active || c.finished) continue;
            const auto & t = tasks[(size_t) i];
            auto context = handoff_request({t.job, t.epoch, t.layer, t.rows, "prefetch", 0,
                t.to_window ? "window" : "bank"}, c.request);
            if (t.to_window && st.manager) {
                std::lock_guard<std::mutex> lock(st.mutex);
                finish_managed(st, c.request, context, false, error);
            } else if (t.to_window) {
                std::lock_guard<std::mutex> lock(st.mutex);
                if ((size_t) c.slot < st.slot_to_expert.size() &&
                    st.slot_to_expert[(size_t) c.slot] == kSlotPending) {
                    clear_legacy_pf_fresh(st, c.slot, false);
                    st.slot_to_expert[(size_t) c.slot] = kSlotFree;
                }
            }
            c.finished = true;
        }
        throw;
    }

    pf_exec_runs.fetch_add((uint64_t) exec.merged_runs, std::memory_order_relaxed);
    pf_exec_experts.fetch_add((uint64_t) exec.experts, std::memory_order_relaxed);
    pf_exec_zerocopy.fetch_add((uint64_t) exec.zerocopy_runs, std::memory_order_relaxed);
    pf_exec_scatter.fetch_add((uint64_t) exec.scatter_runs, std::memory_order_relaxed);
    pf_exec_fallback.fetch_add((uint64_t) exec.fallback_runs, std::memory_order_relaxed);
    pf_exec_saved.fetch_add((uint64_t) exec.syscalls_saved(), std::memory_order_relaxed);
    return results;
}



void llama_moe_slot_runtime::impl::read_i32_ids(const ggml_tensor * tensor, std::vector<int32_t> & ids) const {
    const int64_t n_ids = tensor->ne[0];
    const int64_t n_tokens = tensor->ne[1];
    const size_t row_bytes = (size_t) n_ids * sizeof(int32_t);
    const size_t total_bytes = (size_t) n_tokens * row_bytes;
    ids.resize((size_t) (n_ids * n_tokens));
    const bool contiguous = tensor->nb[0] == sizeof(int32_t) &&
                            (n_tokens <= 1 || tensor->nb[1] == row_bytes);
    if (const uint8_t * src = host_data(tensor)) {
        if (contiguous) {
            memcpy(ids.data(), src, total_bytes);
            return;
        }
        for (int64_t token = 0; token < n_tokens; ++token) {
            memcpy(ids.data() + token * n_ids, src + (size_t) token * tensor->nb[1], row_bytes);
        }
        return;
    }
    if (contiguous) {
        ggml_backend_tensor_get(tensor, ids.data(), 0, total_bytes);
        return;
    }
    for (int64_t token = 0; token < n_tokens; ++token) {
        ggml_backend_tensor_get(
            tensor,
            ids.data() + token * n_ids,
            (size_t) token * tensor->nb[1],
            row_bytes);
    }
}



void llama_moe_slot_runtime::impl::write_slab_ids(ggml_tensor * tensor, const std::vector<int32_t> & slots, int32_t half) const {
    const int64_t n_ids = tensor->ne[0];
    const int64_t n_tokens = tensor->ne[1];
    if (tensor->ne[2] != 2) throw std::runtime_error("slab ids tensor must have 2 planes");
    if (slots.size() != (size_t) (n_ids * n_tokens)) throw std::runtime_error("slab id count mismatch");
    std::vector<int32_t> ids0((size_t) (n_ids * n_tokens)), ids1((size_t) (n_ids * n_tokens));
    for (size_t i = 0; i < slots.size(); ++i) {
        const int32_t s = slots[i];
        ids0[i] = s < half ? s : half;
        ids1[i] = s >= half ? s - half : half;
    }
    if (uint8_t * dst = host_data(tensor)) {
        const size_t row = (size_t) n_ids * sizeof(int32_t);
        for (int64_t t = 0; t < n_tokens; ++t) {
            memcpy(dst + (size_t) t * tensor->nb[1], ids0.data() + t * n_ids, row);
            memcpy(dst + (size_t) t * tensor->nb[1] + tensor->nb[2], ids1.data() + t * n_ids, row);
        }
        return;
    }
    for (int64_t t = 0; t < n_tokens; ++t) {
        const size_t row = (size_t) n_ids * sizeof(int32_t);
        ggml_backend_tensor_set(tensor, ids0.data() + t * n_ids, (size_t) t * tensor->nb[1], row);
        ggml_backend_tensor_set(tensor, ids1.data() + t * n_ids, (size_t) t * tensor->nb[1] + tensor->nb[2], row);
    }
}



void llama_moe_slot_runtime::impl::write_i32_ids(ggml_tensor * tensor, const std::vector<int32_t> & ids) const {
    const int64_t n_ids = tensor->ne[0];
    const int64_t n_tokens = tensor->ne[1];
    const size_t row_bytes = (size_t) n_ids * sizeof(int32_t);
    const size_t total_bytes = (size_t) n_tokens * row_bytes;
    if (ids.size() != (size_t) (n_ids * n_tokens)) {
        throw std::runtime_error("MoE slot id count does not match tensor shape");
    }
    const bool contiguous = tensor->nb[0] == sizeof(int32_t) &&
                            (n_tokens <= 1 || tensor->nb[1] == row_bytes);
    if (uint8_t * dst = host_data(tensor)) {
        if (contiguous) {
            memcpy(dst, ids.data(), total_bytes);
            return;
        }
        for (int64_t token = 0; token < n_tokens; ++token) {
            memcpy(dst + (size_t) token * tensor->nb[1], ids.data() + token * n_ids, row_bytes);
        }
        return;
    }
    if (contiguous) {
        ggml_backend_tensor_set(tensor, ids.data(), 0, total_bytes);
        return;
    }
    for (int64_t token = 0; token < n_tokens; ++token) {
        ggml_backend_tensor_set(
            tensor,
            ids.data() + token * n_ids,
            (size_t) token * tensor->nb[1],
            row_bytes);
    }
}



void llama_moe_slot_runtime::impl::write_safe_slot_ids(ggml_tensor * tensor) {
    const size_t n = (size_t) tensor->ne[0] * (size_t) tensor->ne[1];
    if (safe_slot_ids.size() != n) {
        safe_slot_ids.resize(n);
    }
    std::fill(safe_slot_ids.begin(), safe_slot_ids.end(), 0);
    write_i32_ids(tensor, safe_slot_ids);
}



// 统计 pending 的「物理连续段」结构，回答「合并相邻专家的读能省多少 syscall」。
//
// 判据必须是**文件里的物理位置**：manifest 带 `expert_order` 时文件位置 =
// `expert_to_pos[逻辑 id]`，逻辑 id 连号不再等于文件地址连号；而 decode 的 pending
// 是 router rank 顺序。所以先按 expert_to_pos 升序排，再数 `pos[j] == pos[j-1]+1`
// 的连续段 —— 修正前按 rank 顺序数出来的段数不能当判据（见任务单 §0）。
//
// 两类：
//   1. 段内目标 slot 也连号 → 一组 iovec 可直接覆盖（统计口径的 zero-copy）
//   2. slot 不连号 → 需要 scratch 中转再散写（scatter）
// `syscalls` 是「按 MERGE_MAX_EXPERTS 切段后一次 preadv 覆盖一段」的投影，
// 即 MERGE=2 下每步的读 syscall 数；MERGE=0/1 的实际 syscall 数仍等于专家数。
llama_moe_slot_runtime::impl::run_stats llama_moe_slot_runtime::impl::accumulate_runs(const std::vector<pending_install> & pending,
                                 const std::vector<int32_t> & expert_to_pos,
                                 int max_experts) {
    run_stats st;
    const size_t n = pending.size();
    if (n == 0) {
        return st;
    }
    struct item_pos {
        int32_t pos  = -1;
        int32_t slot = -1;
    };
    std::vector<item_pos> items(n);
    for (size_t i = 0; i < n; ++i) {
        const int32_t e = pending[i].expert;
        items[i].pos  = (e >= 0 && (size_t) e < expert_to_pos.size()) ? expert_to_pos[(size_t) e] : -1;
        items[i].slot = pending[i].slot;
    }
    std::sort(items.begin(), items.end(), [](const item_pos & a, const item_pos & b) {
        return a.pos < b.pos;
    });
    const int chunk = std::max(1, max_experts);
    size_t i = 0;
    while (i < n) {
        size_t j = i + 1;
        while (j < n && items[j].pos == items[j - 1].pos + 1) {
            ++j;
        }
        const int run_len = (int) (j - i);
        bool slots_consecutive = items[i].slot >= 0;
        for (size_t k = i + 1; k < j && slots_consecutive; ++k) {
            slots_consecutive = items[k].slot == items[k - 1].slot + 1;
        }
        st.n++;
        st.experts += run_len;
        st.max = std::max(st.max, run_len);
        st.syscalls += (run_len + chunk - 1) / chunk;
        if (slots_consecutive) {
            st.ok_n++;
            st.ok_ex += run_len;
        } else {
            st.scatter_n++;
            st.scatter_ex += run_len;
        }
        i = j;
    }
    return st;
}



void llama_moe_slot_runtime::impl::add_runs(run_stats & dst, const run_stats & src) {
    dst.n          += src.n;
    dst.syscalls   += src.syscalls;
    dst.experts    += src.experts;
    dst.max         = std::max(dst.max, src.max);
    dst.ok_n       += src.ok_n;
    dst.ok_ex      += src.ok_ex;
    dst.scatter_n  += src.scatter_n;
    dst.scatter_ex += src.scatter_ex;
}



llama_moe_slot_runtime::impl::install_timing llama_moe_slot_runtime::impl::install_pending(layer_state & state, const std::vector<pending_install> & pending,
                               bool window_mode, bank_pf_state * pf_ready_dst,
                               const std::vector<uint32_t> * expert_priority) {
    install_timing total;
    const int n = (int) pending.size();
    if (n <= 0) {
        return total;
    }

    if (!window_mode && pf_shared_routes_active) {
        return install_pending_shared_pf(state, pending, pf_ready_dst, expert_priority);
    }

    // Prefill RAM-hit path: when decode windows are physically separate (!phase_reuse),
    // any expert already resident in state.dec_bindings can be copied RAM->Bank at ~25-30 GB/s
    // across io_threads instead of hitting SSD!
    const std::vector<pending_install> * ssd_list = &pending;
    std::vector<pending_install> ssd_misses;
    struct ram_hit {
        int32_t src_slot;
        int32_t dst_slot;
    };
    struct fam_pair {
        const uint8_t * src_base;
        uint8_t * dst_base;
        size_t bytes;
        const std::vector<ggml_tensor *> * groups = nullptr;
        int32_t per = 0;
    };
    std::vector<ram_hit> hits;
    std::vector<fam_pair> fams;
    std::atomic<size_t> ram_hit_next{0};
    std::atomic<size_t> ram_hit_copied{0};
    bool ram_hit_overlapped = false;
    int64_t ram_hit_t0 = 0;
    size_t ram_hit_per_exp_bytes = 0;
    struct ram_hit_join_guard {
        moe_io_pool & pool;
        bool & active;
        ~ram_hit_join_guard() {
            if (active) {
                pool.wait();
                active = false;
            }
        }
    } ram_hit_guard{ ram_hit_pool, ram_hit_overlapped };

    const auto ram_hit_ctx = make_prefill_dec_ram_hit_ctx(state, window_mode);
    if (llama_moe::prefill_dec_ram_hit_eligible(ram_hit_ctx)) {
        hits.reserve((size_t) n);
        ssd_misses.reserve((size_t) n);
        {
            std::unique_lock<std::mutex> lk(state.mutex, std::defer_lock);
            if (pf_ready_dst != nullptr) {
                lk.lock();
            }
            for (const auto & item : pending) {
                const bool excl_ok = !state.prefill_hybrid_reuse ||
                    (item.slot == item.expert && item.expert >= 0 && item.expert < 512 &&
                     state.pf_exclusive_resident[(size_t) item.expert].load(std::memory_order_acquire) != 0);
                const int32_t src_slot = excl_ok
                    ? llama_moe::resolve_prefill_dec_ram_hit_slot(
                          ram_hit_ctx, item.expert, [&](int32_t slot) { return state.window_slot_backed(slot); })
                    : -1;
                if (src_slot >= 0) {
                    hits.push_back({ src_slot, item.slot });
                } else {
                    ssd_misses.push_back(item);
                }
            }
        }
        if (!hits.empty()) {
            fams.reserve(state.bindings.size());
            bool ok = true;
            const size_t il_idx = (size_t) (&state - layers.data());
            const bool paging_layer = chunk_paging && pager && chunk_paging_pl(il_idx) >= 0;
            for (size_t bi = 0; bi < state.bindings.size(); ++bi) {
                if (state.prefill_hybrid_reuse &&
                    bi < state.binding_pf_bank_exclusive.size() &&
                    state.binding_pf_bank_exclusive[bi] &&
                    !(bi < state.binding_dec_disjoint.size() && state.binding_dec_disjoint[bi])) {
                    // Exclusive prefill-bank family is already resident in-place at dst_slot == expert.
                    continue;
                }
                const auto & dst = state.bindings[bi];
                auto src = std::find_if(state.dec_bindings.begin(), state.dec_bindings.end(),
                    [&](const binding & b) { return b.entry == dst.entry; });
                if (src == state.dec_bindings.end() || !dst.entry || !src->tensor || !dst.tensor ||
                    !src->tensor->data || !dst.tensor->data || !src->tensor->buffer || !dst.tensor->buffer ||
                    !ggml_backend_buffer_is_host_addressable(src->tensor->buffer) ||
                    !ggml_backend_buffer_is_host_addressable(dst.tensor->buffer) ||
                    src->tiled_bytes != dst.tiled_bytes) {
                    ok = false;
                    break;
                }
                // Use tiled_bytes for HTP tiled expert buffers; using raw bytes_per_expert
                // misaligns slot offsets and truncates the tail of every tiled expert!
                const size_t copy_bytes = dst.tiled_bytes ? dst.tiled_bytes : dst.entry->bytes_per_expert;
                const std::vector<ggml_tensor *> * groups = nullptr;
                int32_t per = 0;
                if (chunk_paging && !state.dec_bind_fams.empty()) {
                    const int fam_idx = std::min<int>((int) std::distance(state.dec_bindings.begin(), src),
                                                      (int) state.dec_bind_fams.size() - 1);
                    const int fam_id = fam_idx >= 0 ? state.dec_bind_fams[(size_t) fam_idx] : -1;
                    if (il_idx < window_arenas.size() && window_arenas[il_idx]) {
                        for (auto & ke : window_arenas[il_idx]->k8_entries) {
                            if (ke.il == il_idx && ke.fam == fam_id &&
                                ke.peers.size() == (size_t) k8_backings && ke.peers[0]) {
                                groups = &ke.peers;
                                per = (int32_t) ke.peers[0]->ne[2];
                                break;
                            }
                        }
                    }
                }
                if (paging_layer && (!groups || per <= 0)) {
                    ok = false;
                    break;
                }
                for (const auto & h : hits) {
                    if (h.dst_slot < 0 || h.dst_slot >= dst.tensor->ne[2]) {
                        ok = false;
                        break;
                    }
                    if (groups && per > 0) {
                        const int32_t g = h.src_slot / per;
                        if (h.src_slot < 0 || g < 0 || (size_t) g >= groups->size() ||
                            !state.window_slot_backed(h.src_slot) ||
                            !(*groups)[(size_t) g] || !(*groups)[(size_t) g]->data ||
                            !(*groups)[(size_t) g]->buffer ||
                            !ggml_backend_buffer_is_host_addressable((*groups)[(size_t) g]->buffer)) {
                            ok = false;
                            break;
                        }
                    } else if (h.src_slot < 0 || h.src_slot >= src->tensor->ne[2]) {
                        ok = false;
                        break;
                    }
                }
                if (!ok) {
                    break;
                }
                fams.push_back({ (const uint8_t *) src->tensor->data,
                                 (uint8_t *) dst.tensor->data,
                                 copy_bytes,
                                 groups,
                                 per });
            }
            if (ok && (!fams.empty() || state.prefill_hybrid_reuse)) {
                ram_hit_t0 = now_ns();
                const size_t nh = hits.size();
                for (const auto & fp : fams) ram_hit_per_exp_bytes += fp.bytes;
                auto work = [&]() {
                    for (;;) {
                        const size_t idx = ram_hit_next.fetch_add(1, std::memory_order_relaxed);
                        if (idx >= nh) break;
                        const auto h = hits[idx];
                        if (pf_ready_dst && pf_ready_dst->demand_known.load(std::memory_order_acquire) &&
                            h.dst_slot >= 0 && h.dst_slot < 512 &&
                            !pf_ready_dst->demand[(size_t) h.dst_slot].load(std::memory_order_relaxed)) {
                            continue;
                        }
                        for (const auto & fp : fams) {
                            const uint8_t * src_ptr = fp.groups && fp.per > 0
                                    ? (const uint8_t *) (*fp.groups)[(size_t) (h.src_slot / fp.per)]->data +
                                      (size_t) (h.src_slot % fp.per) * fp.bytes
                                    : fp.src_base + (size_t) h.src_slot * fp.bytes;
                            std::memcpy(fp.dst_base + (size_t) h.dst_slot * fp.bytes,
                                        src_ptr,
                                        fp.bytes);
                        }
                        ram_hit_copied.fetch_add(1, std::memory_order_relaxed);
                        if (pf_ready_dst && h.dst_slot >= 0 && h.dst_slot < 512) {
                            pf_ready_dst->ready[(size_t) h.dst_slot].store(1, std::memory_order_release);
                            const int c = pf_ready_dst->ready_cnt.fetch_add(1, std::memory_order_release) + 1;
                            if ((c & 15) == 0) {
                                std::lock_guard<std::mutex> lk(prefill_pf_mtx);
                                prefill_pf_cv.notify_all();
                            }
                        }
                    }
                };
                // Overlap RAM->Bank memcpy with UFS O_DIRECT SSD reads whenever both are non-empty!
                if (!ssd_misses.empty() && ram_hit_pool.start((int) std::min<size_t>(4u, nh), work)) {
                    ram_hit_overlapped = true;
                } else {
                    const int nth = (int) std::min<size_t>((size_t) std::max(1, env.io_threads), nh);
                    if (nth > 1) {
                        if (!io_pool.run(nth, work)) {
                            std::vector<std::thread> workers;
                            workers.reserve((size_t) nth);
                            for (int ti = 0; ti < nth; ++ti) {
                                workers.emplace_back(work);
                            }
                            for (auto & w : workers) w.join();
                        }
                    } else {
                        work();
                    }
                    const int64_t dt = now_ns() - ram_hit_t0;
                    const size_t copied_hits = ram_hit_copied.load(std::memory_order_relaxed);
                    const size_t copied_bytes = copied_hits * ram_hit_per_exp_bytes;
                    total.wall_ns += dt;
                    total.n += (int) copied_hits;
                    total.bytes += copied_bytes;
                    total.copy_bytes += copied_bytes;
                    prefill_ram_hits.fetch_add((uint64_t) copied_hits, std::memory_order_relaxed);
                    prefill_ram_bytes.fetch_add((uint64_t) copied_bytes, std::memory_order_relaxed);
                }
                ssd_list = &ssd_misses;
            }
        }
    }

    const int n_ssd = (int) ssd_list->size();
    int n_ssd_actual = 0;
    int64_t ssd_wall_ns = 0;
    for (int offset = 0; offset < n_ssd; offset += kMoeSsdIoChunk) {
        const int n_wave = std::min(kMoeSsdIoChunk, n_ssd - offset);
        std::vector<pending_install> wave(
            ssd_list->begin() + offset, ssd_list->begin() + offset + n_wave);
        const install_timing t = install_packed_wave(state, wave, window_mode, pf_ready_dst);
        ssd_wall_ns += t.wall_ns;
        n_ssd_actual += t.n;
        total.n += t.n;
        total.n_th = std::max(total.n_th, t.n_th);
        total.pack = true;
        total.wall_ns += t.wall_ns;
        total.pread_sum_ns += t.pread_sum_ns;
        total.pread_max_ns = std::max(total.pread_max_ns, t.pread_max_ns);
        total.bytes += t.bytes;
        total.unit_total_sum_ns += t.unit_total_sum_ns;
        total.unit_total_max_ns = std::max(total.unit_total_max_ns, t.unit_total_max_ns);
        total.pread_seg_sum_ns += t.pread_seg_sum_ns;
        total.pread_seg_max_ns = std::max(total.pread_seg_max_ns, t.pread_seg_max_ns);
        total.copy_seg_sum_ns += t.copy_seg_sum_ns;
        total.copy_seg_max_ns = std::max(total.copy_seg_max_ns, t.copy_seg_max_ns);
        total.upload_seg_sum_ns += t.upload_seg_sum_ns;
        total.pread_calls += t.pread_calls;
        total.pread_bytes += t.pread_bytes;
        total.copy_bytes += t.copy_bytes;
        total.direct_ok += t.direct_ok;
        total.direct_fallback += t.direct_fallback;
        total.units += t.units;
    }
    if (!window_mode && pf_ready_dst != nullptr && n_ssd_actual >= 8 && ssd_wall_ns > 0) {
        const int64_t cur_npe = ssd_wall_ns / n_ssd_actual;
        const int64_t prev = pf_ema_ns_per_exp.load(std::memory_order_relaxed);
        const int64_t next = (prev <= 0) ? cur_npe : (int64_t) (0.65 * (double) prev + 0.35 * (double) cur_npe);
        pf_ema_ns_per_exp.store(next, std::memory_order_relaxed);
    }
    if (ram_hit_overlapped) {
        ram_hit_pool.wait();
        ram_hit_overlapped = false;
        const int64_t dt_all = now_ns() - ram_hit_t0;
        const size_t copied_hits = ram_hit_copied.load(std::memory_order_relaxed);
        const size_t copied_bytes = copied_hits * ram_hit_per_exp_bytes;
        if (dt_all > total.wall_ns) total.wall_ns = dt_all;
        total.n += (int) copied_hits;
        total.bytes += copied_bytes;
        total.copy_bytes += copied_bytes;
        prefill_ram_hits.fetch_add((uint64_t) copied_hits, std::memory_order_relaxed);
        prefill_ram_bytes.fetch_add((uint64_t) copied_bytes, std::memory_order_relaxed);
    }
    return total;
}



llama_moe_slot_runtime::impl::install_timing llama_moe_slot_runtime::impl::install_packed_wave(layer_state & state, std::vector<pending_install> & pending,
                                   bool window_mode, bank_pf_state * pf_ready_dst) {
    install_timing t;
    const int n = (int) pending.size();
    if (n <= 0) {
        return t;
    }

    t.n = n;
    t.pack = true;
    t.bytes = (size_t) n * state.pack_bytes;

    // ── R3：按物理位置排序 + 合并相邻读 ─────────────────────────────────
    // 文件里专家的顺序由 pack 决定（manifest expert_order → expert_to_pos）。
    // 每个 wave 内按 position 升序排 pending，连续 position 切成 run；run 长 1 走
    // 原单专家路径，run 长 k>1 走一次 preadv（见 read_run_directv）。
    //
    // MERGE=1 只统计、MERGE=0 完全不变：两者都不改读取顺序，A/B 的变量只有合并。
    // managed（slot_manager）路径的 request 要逐个 finish，故不参与合并。
    const int merge_max  = merge_max_experts();
    bool any_managed = false;
    bool all_managed = true;
    for (const auto & item : pending) {
        any_managed = any_managed || (bool) item.request;
        all_managed = all_managed && (bool) item.request;
    }
    // 门控只在这里算一次：sort_demand 决定是否排序/切 run，merge_demand 决定
    // read_run_directv 是否真的发 preadv。两者都来自纯函数，日志与测试共用同一套语义。
    // During prefill with LLAMA_MOE_PREFILL_SORT_READS=1 (and no explicit
    // LLAMA_MOE_MERGE_READS override), coalesce contiguous LBA runs on the static
    // prefill bank just like the shared-pool prefill installer does.
    const int eff_merge_reads = (!window_mode && env.prefill_sort_reads && !env.merge_reads_present)
        ? 2 : merge_reads_mode();
    const llama_moe::merge_gate::decision gate = llama_moe::merge_gate::decide({
        eff_merge_reads, merge_prefetch_mode(), io_budget ? 1 : 0, read_mode(),
        n, any_managed, all_managed});
    record_merge_gate_demand(gate, n, any_managed, all_managed);
    // managed（slot_manager / READY=1）路径也合并：读完后逐个补 finish_managed。
    // 但 io_budget 打开时不合并 —— 它按 per-expert permit 限流，一次拿 k 个 permit
    // 会改变等待/优先级语义（limit 小于 k 时还会死锁）。
    const bool merge_active = gate.sort_demand;
    if (merge_active && n > 1) {
        std::stable_sort(pending.begin(), pending.end(),
            [&](const pending_install & a, const pending_install & b) {
                return state.expert_to_pos[(size_t) a.expert] <
                       state.expert_to_pos[(size_t) b.expert];
            });
    }

    std::vector<int> unit_first;
    std::vector<int> unit_count;
    unit_first.reserve((size_t) n);
    unit_count.reserve((size_t) n);
    const int eff_merge_max = merge_active
        ? llama_moe_effective_merge_cap(merge_max, n, env.io_threads)
        : 1;
    for (int i = 0; i < n; ) {
        int len = 1;
        if (merge_active) {
            const int32_t p0 = state.expert_to_pos[(size_t) pending[(size_t) i].expert];
            while (i + len < n && len < eff_merge_max &&
                   state.expert_to_pos[(size_t) pending[(size_t) (i + len)].expert] == p0 + len) {
                ++len;
            }
        }
        unit_first.push_back(i);
        unit_count.push_back(len);
        i += len;
    }
    const size_t n_units = unit_first.size();
    std::vector<size_t> unit_order;
    if (merge_active && n_units > 1) {
        llama_moe_lpt_order(unit_count.data(), n_units, unit_order);
    }

    std::vector<std::exception_ptr> errs(n_units);
    std::vector<int64_t> dts(n_units, 0);
    std::vector<uint8_t> merged(n_units, 0);
    std::vector<uint8_t> scattered(n_units, 0);
    std::vector<llama_moe_io_span_timing> unit_io(n_units);
    std::atomic<int> skipped_experts{0};
    // Snapshot on the submitting thread, before the pool starts. Readers
    // must never load the caller's mutable graph_epoch themselves.
    const moe_handoff_context trace_context = {0, graph_epoch, (int32_t) (&state - layers.data()),
        handoff_thread.trace == &handoff_trace ? handoff_thread.context.rows : 0, "demand", 0, window_mode ? "window" : "bank"};
    auto read_unit = [&](size_t u) {
        const int first = unit_first[u];
        const int count = unit_count[u];
        const auto & head = pending[(size_t) first];
        auto request_context = handoff_request(trace_context, head.request);
        request_context.io_id = head.io_id;
        moe_handoff_scope trace_scope(handoff_trace.enabled() ? &handoff_trace : nullptr, request_context);
        // 本 unit 是否含 managed（READY=1 / slot_manager）request。合并失败时
        // managed 保持 fail-all（ownership 语义）；非 managed 才逐专家重读。
        bool unit_managed = false;
        for (int j = 0; j < count; ++j) {
            unit_managed = unit_managed || (bool) pending[(size_t) (first + j)].request;
        }

        // Demand-aware early skip for background prefill prefetch: once the layer's
        // router finishes and publishes `demand[]`, skip queued false-positive
        // speculative experts immediately instead of wasting UFS I/O on them.
        bool partial_demand_skip = false;
        if (!window_mode && pf_ready_dst && !unit_managed &&
            pf_ready_dst->demand_known.load(std::memory_order_acquire)) {
            int n_needed = 0;
            for (int j = 0; j < count; ++j) {
                const int32_t s = pending[(size_t) (first + j)].slot;
                if (s < 0 || s >= 512 || pf_ready_dst->demand[(size_t) s].load(std::memory_order_relaxed)) {
                    ++n_needed;
                }
            }
            if (n_needed == 0) {
                skipped_experts.fetch_add(count, std::memory_order_relaxed);
                return;
            }
            if (count > 1 && n_needed < count) {
                partial_demand_skip = true;
            }
        }

        for (int j = 0; j < count; ++j) {
            const auto & item = pending[(size_t) (first + j)];
            auto c = handoff_request(trace_context, item.request);
            c.io_id = item.io_id;
            handoff_trace.emit("IO_OWNER", c, item.expert, item.slot,
                (int32_t) llama_moe::slot_manager::origin::demand);
        }

        // 逐专家读 + 发布。read_demand_unit() 在合并失败时会对本 unit 的每个
        // 专家调用且只调用一次（RK-2：不能只读第一个，也不能跳过）。
        auto read_one = [&](int j) {
            const auto & item = pending[(size_t) (first + j)];
            auto c = handoff_request(trace_context, item.request);
            c.io_id = item.io_id;
            llama_moe_io_span_timing io;
            dts[u] += item.request ? read_managed_expert(state, item.request,
                llama_moe::io_admission::origin::demand, item.retry, false, &io) :
                read_expert_directv(state, item.expert, item.slot, window_mode, &io);
            unit_io[u].add(io);
            if (item.request) {
                std::lock_guard<std::mutex> lock(state.mutex);
                if (!finish_managed(state, item.request, c, true)) {
                    throw std::runtime_error("demand expert request lost its slot ownership");
                }
            }
            if (!window_mode && state.prefill_hybrid_reuse &&
                item.slot == item.expert && item.expert >= 0 && item.expert < 512) {
                state.pf_exclusive_resident[(size_t) item.expert].store(1, std::memory_order_release);
            }
            handoff_trace.emit("DEMAND_READY", c, item.expert, item.slot);
            if (pf_ready_dst && item.slot >= 0 && item.slot < 512) {
                pf_ready_dst->ready[(size_t) item.slot].store(1, std::memory_order_release);
                const int rc = pf_ready_dst->ready_cnt.fetch_add(1, std::memory_order_release) + 1;
                if ((rc & 15) == 0) {
                    std::lock_guard<std::mutex> lk(prefill_pf_mtx);
                    prefill_pf_cv.notify_all();
                }
            }
        };

        auto on_merged = [&]() {
            for (int j = 0; j < count; ++j) {
                const auto & item = pending[(size_t) (first + j)];
                auto c = handoff_request(trace_context, item.request);
                c.io_id = item.io_id;
                if (item.request) {
                    // 数据已在 read_run_directv 里落进 slot：只补记账，
                    // 然后按原语义发布（失败要回滚这次 lease）。
                    (void) read_managed_expert(state, item.request,
                        llama_moe::io_admission::origin::demand, item.retry, true);
                    std::lock_guard<std::mutex> lock(state.mutex);
                    if (!finish_managed(state, item.request, c, true)) {
                        throw std::runtime_error("demand expert request lost its slot ownership");
                    }
                }
                if (!window_mode && state.prefill_hybrid_reuse &&
                    item.slot == item.expert && item.expert >= 0 && item.expert < 512) {
                    state.pf_exclusive_resident[(size_t) item.expert].store(1, std::memory_order_release);
                }
                handoff_trace.emit("DEMAND_READY", c, item.expert, item.slot);
                if (pf_ready_dst && item.slot >= 0 && item.slot < 512) {
                    pf_ready_dst->ready[(size_t) item.slot].store(1, std::memory_order_release);
                    const int rc = pf_ready_dst->ready_cnt.fetch_add(1, std::memory_order_release) + 1;
                    if ((rc & 15) == 0) {
                        std::lock_guard<std::mutex> lk(prefill_pf_mtx);
                        prefill_pf_cv.notify_all();
                    }
                }
            }
        };

        try {
            if (partial_demand_skip) {
                for (int j = 0; j < count; ++j) {
                    const int32_t s = pending[(size_t) (first + j)].slot;
                    if (s < 0 || s >= 512 || pf_ready_dst->demand[(size_t) s].load(std::memory_order_relaxed)) {
                        read_one(j);
                    } else {
                        skipped_experts.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            } else {
                (void) llama_moe::merge_read_hardening::read_demand_unit(
                    count, unit_managed,
                    [&]() -> bool {
                        if (count <= 1) {
                            return false;
                        }
                        run_io_outcome out;
                        if (!read_run_directv(state, pending.data() + first, count, window_mode,
                                              gate.merge_demand, out)) {
                            return false;
                        }
                        dts[u] = out.ns;
                        unit_io[u].add(out.io);
                        merged[u] = 1;
                        scattered[u] = out.scatter ? 1 : 0;
                        return true;
                    },
                    read_one,
                    on_merged,
                    [&](const char * reason) {
                        // 非 managed：整 run 回退、逐专家重读（与 prefetch 的
                        // pfmerge::execute_plan 同语义）。每个专家只在 read_one 里读一次。
                        n_merge_fallback_runs.fetch_add(1, std::memory_order_relaxed);
                        moe_log("merge-demand-fallback: unmanaged run read failed (%s); "
                                "re-reading %d experts one by one", reason, count);
                    },
                    [&](const char *) {
                        // 原因由下面的 catch 统一打印（此时 unit 范围已知）。
                    });
            }
        } catch (...) {
            errs[u] = std::current_exception();
            if (unit_managed) {
                std::string reason = "unknown";
                try {
                    std::rethrow_exception(errs[u]);
                } catch (const std::exception & e) {
                    reason = e.what();
                } catch (...) {
                }
                // managed ownership：不允许逐专家重读；明确说明 fail-all 的范围与原因，
                // 并把本 unit 的每个 managed request 标失败（下面循环），不留 loading。
                moe_log("merge-demand-fallback: managed fail-all unit_first=%d experts=%d: %s",
                        first, count, reason.c_str());
            }
            for (int j = 0; j < count; ++j) {
                const auto & item = pending[(size_t) (first + j)];
                if (item.request) {
                    std::lock_guard<std::mutex> lock(state.mutex);
                    finish_managed(state, item.request,
                        handoff_request(trace_context, item.request), false, errs[u]);
                }
            }
        }
    };

    const bool demand_pauses_prefetch =
        window_mode && adaptive_lookahead.demand_gate().inflight() > 0;
    const bool bg_prefetch_active = llama_moe_bg_prefetch_active(
        window_mode, lookahead.enabled, demand_pauses_prefetch, env.prefill_prefetch);

    t.n_th = std::max(1, std::min(env.io_threads, (int) n_units));
    const int64_t wall0 = now_ns();
    handoff_trace.emit("DEMAND_WAVE_SUBMIT", trace_context, -1, -1, n, t.bytes);

    bool chunk_steal_done = false;
#ifndef _WIN32
    const bool chunk_steal_policy =
        env.io_chunk_steal > 0 &&
        window_mode &&
        !merge_active &&
        env.io_threads >= 2 &&
        io_pool.pool_enabled() &&
        moe_o_direct() &&
        read_mode() == 0 &&
        read_delay_us() == 0 &&
        !(direct_buft && direct_small) &&
        (!io_budget || n_units == 1) &&
        (env.io_chunk_steal >= 2 || !bg_prefetch_active);

    if (chunk_steal_policy) {
        const auto layout = select_io_layout(state, window_mode);
        const std::vector<binding> & bindings = *layout.bindings;
        const std::vector<size_t>  & order    = *layout.order;
        const tiled_span           & tiled    = *layout.tiled;
        const int32_t state_idx = (int32_t) (&state - layers.data());
        const int n_fam = (int) order.size();
        const int zc_state = env.io_zerocopy_direct
            ? g_o_direct_target_state.load(std::memory_order_relaxed) : 2;
        const int target_splits =
            (tiled.stride > 0 && n_fam > 0 && n_fam <= 8 &&
             !k8_view_live((size_t) state_idx) && zc_state != 1)
                ? llama_moe_compute_chunk_steal_splits(env.io_threads, n_units, tiled.stride)
                : 1;

        bool layout_ok = (target_splits >= 2);
        if (layout_ok) {
            size_t packed_stride = 0;
            for (int f = 0; f < n_fam; ++f) {
                const binding & b = bindings[order[(size_t) f]];
                if (!b.tiled_bytes) {
                    layout_ok = false;
                    break;
                }
                packed_stride += b.tiled_bytes;
            }
            if (packed_stride != tiled.stride) {
                layout_ok = false;
            }
        }
        const bool shared = window_mode && state.shared_binding_base != 0;
        if (layout_ok && shared) {
            if (state.k8_group_width <= 0 ||
                (size_t) state_idx >= window_arenas.size() || !window_arenas[(size_t) state_idx] ||
                state.shared_pack_order.size() < (size_t) n_fam) {
                layout_ok = false;
            }
        }

        struct steal_unit_ctx {
            size_t       wave_unit   = 0;
            int32_t      expert      = -1;
            int32_t      expert_pos  = -1;
            int32_t      slot        = -1;
            size_t       file_offset = 0;
            struct iovec iov[8]      = {};
            bool         has_permit  = false;
            int64_t      done_ns     = 0;
        };

        std::vector<steal_unit_ctx> planned;
        if (layout_ok) {
            // Order experts by ascending file position for flash spatial locality.
            std::vector<size_t> steal_order(n_units);
            std::iota(steal_order.begin(), steal_order.end(), (size_t) 0);
            if (n_units > 1) {
                std::stable_sort(steal_order.begin(), steal_order.end(),
                    [&](size_t a, size_t b) {
                        const int32_t ea = pending[(size_t) unit_first[a]].expert;
                        const int32_t eb = pending[(size_t) unit_first[b]].expert;
                        const int32_t pa = (ea >= 0 && (size_t) ea < state.expert_to_pos.size())
                            ? state.expert_to_pos[(size_t) ea] : -1;
                        const int32_t pb = (eb >= 0 && (size_t) eb < state.expert_to_pos.size())
                            ? state.expert_to_pos[(size_t) eb] : -1;
                        return pa < pb;
                    });
            }

            planned.reserve(n_units);
            for (size_t idx = 0; idx < n_units && layout_ok; ++idx) {
                const size_t u = steal_order[idx];
                if (unit_count[u] != 1) {
                    layout_ok = false;
                    break;
                }
                const auto & item = pending[(size_t) unit_first[u]];
                if (item.expert < 0 || (size_t) item.expert >= state.expert_to_pos.size() || item.slot < 0) {
                    layout_ok = false;
                    break;
                }
                const int32_t expert_pos = state.expert_to_pos[(size_t) item.expert];
                if (expert_pos < 0 ||
                    (tiled.index && verify_crc_enabled() &&
                     (size_t) expert_pos >= tiled.index->checksums.size())) {
                    layout_ok = false;
                    break;
                }
                const size_t packed_offset = (size_t) expert_pos * tiled.stride;
                if ((packed_offset & 4095u) != 0) {
                    layout_ok = false;
                    break;
                }

                steal_unit_ctx ctx;
                ctx.wave_unit   = u;
                ctx.expert      = item.expert;
                ctx.expert_pos  = expert_pos;
                ctx.slot        = item.slot;
                ctx.file_offset = packed_offset;

                for (int f = 0; f < n_fam; ++f) {
                    const binding & b = bindings[order[(size_t) f]];
                    ggml_tensor * target = b.tensor;
                    int32_t local_slot = item.slot;
                    int fam0 = (order[(size_t) f] < state.dec_bind_fams.size())
                        ? state.dec_bind_fams[order[(size_t) f]] : (int) order[(size_t) f];
                    int k8_g = 0, k8_per = 0;
                    bool is_k8_peer = false;
                    if (shared) {
                        const size_t entry_idx = state.shared_pack_order[(size_t) f];
                        const auto & k8_entries = window_arenas[(size_t) state_idx]->k8_entries;
                        const int32_t group = item.slot / state.k8_group_width;
                        if (entry_idx >= k8_entries.size() ||
                            group < 0 || (size_t) group >= k8_entries[entry_idx].peers.size()) {
                            layout_ok = false;
                            break;
                        }
                        target = k8_entries[entry_idx].peers[(size_t) group];
                        local_slot = item.slot % state.k8_group_width;
                    } else {
                        auto * vp = (fam0 >= 0 && fam0 < 4) ? k8_peers_live((size_t) state_idx, fam0) : nullptr;
                        if (vp && vp->size() == (size_t) this->k8_backings && (*vp)[0] && (*vp)[0]->ne[2] > 0) {
                            k8_per = (int) (*vp)[0]->ne[2];
                            k8_g   = item.slot / k8_per;
                            if (k8_g < 0 || k8_g >= this->k8_backings ||
                                !(*vp)[(size_t) k8_g] || !(*vp)[(size_t) k8_g]->buffer) {
                                layout_ok = false;
                                break;
                            }
                            target     = (*vp)[(size_t) k8_g];
                            local_slot = item.slot % k8_per;
                            is_k8_peer = true;
                        } else {
                            auto kit = k8_base.find(target);
                            if (kit != k8_base.end()) {
                                target = kit->second;
                            }
                        }
                    }
                    if (!target || !target->data || local_slot < 0 || local_slot >= target->ne[2]) {
                        layout_ok = false;
                        break;
                    }
                    uint8_t * ptr = (uint8_t *) target->data + (size_t) local_slot * b.tiled_bytes;
                    if (is_k8_peer && target->buffer && ggml_backend_buffer_is_host_addressable(target->buffer)) {
                        const uintptr_t buf_base = (uintptr_t) ggml_backend_buffer_get_base(target->buffer);
                        const size_t sz = ggml_backend_buffer_get_size(target->buffer);
                        const uintptr_t a = (uintptr_t) ptr;
                        if (a < buf_base || a + b.tiled_bytes > buf_base + sz) {
                            layout_ok = false;
                            break;
                        }
                    }
                    ctx.iov[f] = { ptr, b.tiled_bytes };
#if defined(__linux__)
                    if (is_k8_peer && !shared && !state.dec_bind_fams.empty() && k8_backtrace_enabled()) {
                        k8_io_note((int) state_idx, item.expert, item.slot, item.slot,
                                   fam0, k8_g, local_slot, k8_per, ptr, b.tiled_bytes, target);
                    }
#endif
                }
                if (layout_ok) {
                    planned.push_back(ctx);
                }
            }
            // If zero-copy O_DIRECT has not yet been probed on this process and the
            // first unit is 4 KiB-aligned, let one wave run through readv_span_direct
            // so g_o_direct_target_state latches (1=RAM zerocopy, 2=ION bounce).
            if (layout_ok && zc_state == 0 && !planned.empty() &&
                llama_moe_iov_direct_aligned(planned[0].iov, n_fam, 4096u)) {
                layout_ok = false;
            }
        }

        if (layout_ok && !planned.empty()) {
            std::vector<uint8_t> managed_done(n_units, 0);
            std::vector<steal_unit_ctx> active;
            active.reserve(planned.size());
            std::vector<llama_moe_chunk_unit_desc> active_descs;
            active_descs.reserve(planned.size());
            llama_moe::io_admission::permit single_permit;

            try {
                const int packed_fd = tiled_fd_for(*this, layout);
                for (auto & ctx : planned) {
                    const size_t u = ctx.wave_unit;
                    const auto & item = pending[(size_t) unit_first[u]];
                    auto c = handoff_request(trace_context, item.request);
                    c.io_id = item.io_id;
                    handoff_trace.emit("IO_OWNER", c, item.expert, item.slot,
                        (int32_t) llama_moe::slot_manager::origin::demand);
                    if (item.request) {
                        ++manager_reads;
                        ++manager_demand_reads;
                        if (item.retry) ++manager_retry_reads;
                        if (io_budget && n_units == 1) {
                            const io_trace_payload payload{c, item.slot, 0};
                            single_permit = io_budget->acquire(
                                {state_idx, item.request.expert, item.request.binding, item.request.generation},
                                llama_moe::io_admission::origin::demand, &payload);
                            ctx.has_permit = true;
                        }
                    }

                    const int64_t check_start = now_ns();
                    const bool cached = global_slots &&
                        packed_slot_copy(state_idx, item.expert, item.slot, ctx.iov, (size_t) n_fam, false);
                    if (cached) {
                        const int64_t elapsed = now_ns() - check_start;
                        stats.pread_ns.fetch_add(elapsed, std::memory_order_relaxed);
                        dts[u] = elapsed;
                        unit_io[u].unit_total_ns = elapsed;
                        if (ctx.has_permit) {
                            single_permit.reset();
                            ctx.has_permit = false;
                        }
                        if (item.request) {
                            std::lock_guard<std::mutex> lock(state.mutex);
                            if (!finish_managed(state, item.request, c, true)) {
                                throw std::runtime_error("demand expert request lost its slot ownership");
                            }
                            managed_done[u] = 1;
                        }
                        handoff_trace.emit("DEMAND_READY", c, item.expert, item.slot);
                        if (pf_ready_dst && item.slot >= 0 && item.slot < 512) {
                            pf_ready_dst->ready[(size_t) item.slot].store(1, std::memory_order_release);
                            const int rc = pf_ready_dst->ready_cnt.fetch_add(1, std::memory_order_release) + 1;
                            if ((rc & 15) == 0) {
                                std::lock_guard<std::mutex> lk(prefill_pf_mtx);
                                prefill_pf_cv.notify_all();
                            }
                        }
                        continue;
                    }

                    io_bytes_all.fetch_add(tiled.stride, std::memory_order_relaxed);
                    io_calls_all.fetch_add(1, std::memory_order_relaxed);
                    active.push_back(ctx);
                }

                if (active.empty()) {
                    chunk_steal_done = true;
                } else {
                    for (const auto & act : active) {
                        active_descs.push_back({
                            packed_fd, act.file_offset, tiled.stride, act.iov, n_fam
                        });
                    }
                    std::vector<llama_moe_chunk_task> chunk_tasks;
                    std::vector<int> unit_chunks;
                    const size_t total_chunks = llama_moe_build_chunk_tasks(
                        active_descs.data(), active_descs.size(), target_splits, chunk_tasks, unit_chunks);

                    if (total_chunks > 0) {
                        std::vector<llama_moe_io_span_timing> chunk_io;
                        std::vector<std::exception_ptr> active_errs;

                        auto launch_workers = [&](int n_workers, const auto & worker_fn) -> bool {
                            const bool ran = io_pool.run(n_workers, [&]() {
                                try {
                                    worker_fn();
                                } catch (...) {
                                }
                            });
                            if (ran) {
                                return true;
                            }
                            std::vector<std::thread> threads;
                            threads.reserve((size_t) n_workers);
                            try {
                                for (int th = 0; th < n_workers; ++th) {
                                    threads.emplace_back([&]() {
                                        try {
                                            worker_fn();
                                        } catch (...) {
                                        }
                                    });
                                }
                            } catch (...) {
                                for (auto & th : threads) th.join();
                                worker_fn();
                                return true;
                            }
                            for (auto & th : threads) th.join();
                            return true;
                        };

                        auto on_pread_err = [&](size_t at, ssize_t result, int err) {
                            throw std::runtime_error(format(
                                "failed to read MoE experts (O_DIRECT) at offset %zu: %s",
                                at, result < 0 ? std::strerror(err) : "short read"));
                        };

                        auto on_unit_complete = [&](size_t a) {
                            auto & act = active[a];
                            const size_t u = act.wave_unit;
                            const auto & item = pending[(size_t) unit_first[u]];
                            auto c = handoff_request(trace_context, item.request);
                            c.io_id = item.io_id;

                            if (tiled.index && verify_crc_enabled()) {
                                if (need_crc_verify(state_idx, act.expert)) {
                                    const int64_t crc_start = now_ns();
                                    uint32_t checksum = 0;
                                    for (int f = 0; f < n_fam; ++f) {
                                        checksum = llama_moe_expert_crc32(
                                            checksum, act.iov[f].iov_base, act.iov[f].iov_len);
                                    }
                                    stats.crc_ns.fetch_add(now_ns() - crc_start, std::memory_order_relaxed);
                                    stats.crc_reads.fetch_add(1, std::memory_order_relaxed);
                                    if (checksum != tiled.index->checksums.at((size_t) act.expert_pos)) {
                                        throw std::runtime_error(format(
                                            "MoE expert CRC mismatch: %s, expert %d",
                                            tiled.path.c_str(), act.expert));
                                    }
                                    note_crc_verified(state_idx, act.expert);
                                } else {
                                    stats.crc_skipped.fetch_add(1, std::memory_order_relaxed);
                                }
                            }
                            if (verify_slot_enabled() &&
                                !verify_slot_bytes(tiled.path, act.file_offset, act.iov, n_fam)) {
                                throw std::runtime_error("offline tiled expert slot verification failed");
                            }
#if defined(__linux__)
                            if (packed_fd >= 0 && window_mode && env.drop_cached_expert_pages) {
                                const int advice_error = posix_fadvise(
                                    packed_fd, act.file_offset, tiled.stride, POSIX_FADV_DONTNEED);
                                if (advice_error) {
                                    moe_log("expert page-cache advice failed: %s", std::strerror(advice_error));
                                }
                            }
#endif
                            if (global_slots) {
                                packed_slot_copy(state_idx, act.expert, act.slot, act.iov, (size_t) n_fam, true);
                            }
                            stats.n_bytes.fetch_add(tiled.stride, std::memory_order_relaxed);
                            stats.n_miss.fetch_add(1, std::memory_order_relaxed);
                            if (act.has_permit) {
                                single_permit.reset();
                                act.has_permit = false;
                            }
                            if (item.request) {
                                std::lock_guard<std::mutex> lock(state.mutex);
                                if (!finish_managed(state, item.request, c, true)) {
                                    throw std::runtime_error("demand expert request lost its slot ownership");
                                }
                                managed_done[u] = 1;
                            }
                            handoff_trace.emit("DEMAND_READY", c, act.expert, act.slot);
                            if (pf_ready_dst && act.slot >= 0 && act.slot < 512) {
                                pf_ready_dst->ready[(size_t) act.slot].store(1, std::memory_order_release);
                                const int rc = pf_ready_dst->ready_cnt.fetch_add(1, std::memory_order_release) + 1;
                                if ((rc & 15) == 0) {
                                    std::lock_guard<std::mutex> lk(prefill_pf_mtx);
                                    prefill_pf_cv.notify_all();
                                }
                            }
                            act.done_ns = now_ns();
                        };

                        auto on_unit_error = [&](size_t a, std::exception_ptr eptr) {
                            auto & act = active[a];
                            const size_t u = act.wave_unit;
                            const auto & item = pending[(size_t) unit_first[u]];
                            if (act.has_permit) {
                                single_permit.reset();
                                act.has_permit = false;
                            }
                            if (item.request && !managed_done[u]) {
                                std::lock_guard<std::mutex> lock(state.mutex);
                                finish_managed(state, item.request,
                                    handoff_request(trace_context, item.request), false, eptr);
                                managed_done[u] = 1;
                            }
                        };

                        const bool ran_steal = llama_moe_run_chunk_steal(
                            active_descs.data(), active_descs.size(),
                            chunk_tasks, unit_chunks, env.io_threads,
                            launch_workers, on_pread_err, on_unit_complete, on_unit_error,
                            chunk_io, active_errs);

                        if (ran_steal) {
                            for (size_t c = 0; c < total_chunks; ++c) {
                                const size_t u = active[chunk_tasks[c].unit_idx].wave_unit;
                                unit_io[u].pread_ns    += chunk_io[c].pread_ns;
                                unit_io[u].copy_ns     += chunk_io[c].copy_ns;
                                unit_io[u].pread_calls += chunk_io[c].pread_calls;
                                unit_io[u].pread_bytes += chunk_io[c].pread_bytes;
                                unit_io[u].copy_bytes  += chunk_io[c].copy_bytes;
                            }
                            for (size_t a = 0; a < active.size(); ++a) {
                                const size_t u = active[a].wave_unit;
                                if (active_errs[a]) {
                                    errs[u] = active_errs[a];
                                } else {
                                    unit_io[u].direct_ok = 1;
                                    const int64_t thread_read_ns = unit_io[u].pread_ns + unit_io[u].copy_ns;
                                    unit_io[u].unit_total_ns = std::max<int64_t>(0, active[a].done_ns - wall0);
                                    dts[u] = thread_read_ns;
                                    stats.pread_ns.fetch_add(thread_read_ns, std::memory_order_relaxed);
                                    if (env.q4_io_timing) {
                                        io_direct.pread_calls.fetch_add(unit_io[u].pread_calls, std::memory_order_relaxed);
                                        io_direct.pread_bytes.fetch_add(unit_io[u].pread_bytes, std::memory_order_relaxed);
                                        io_direct.copy_bytes.fetch_add(unit_io[u].copy_bytes, std::memory_order_relaxed);
                                        io_direct.direct_ok.fetch_add(1, std::memory_order_relaxed);
                                        io_direct.pread_ns.fetch_add(unit_io[u].pread_ns, std::memory_order_relaxed);
                                        io_direct.copy_ns.fetch_add(unit_io[u].copy_ns, std::memory_order_relaxed);
                                    }
                                }
                            }
                            t.n_th = std::max(1, std::min(env.io_threads, (int) total_chunks));
                            chunk_steal_done = true;
                        }
                    }
                }
            } catch (...) {
                const std::exception_ptr eptr = std::current_exception();
                single_permit.reset();
                for (size_t u = 0; u < n_units; ++u) {
                    const auto & item = pending[(size_t) unit_first[u]];
                    if (item.request && !managed_done[u]) {
                        std::lock_guard<std::mutex> lock(state.mutex);
                        finish_managed(state, item.request,
                            handoff_request(trace_context, item.request), false, eptr);
                        managed_done[u] = 1;
                    }
                }
                errs[0] = eptr;
                chunk_steal_done = true;
            }
        }
    }
#endif // !defined(_WIN32)

    if (chunk_steal_done) {
        // Handled by flat 256-512 KiB sub-expert chunk work-stealing above.
    } else if (t.n_th == 1) {
        scoped_wave_units wave_hint((int) n_units);
        const bool allow_split = env.io_threads >= 2 &&
            (env.io_subexpert_split >= 2 || (env.io_subexpert_split == 1 && !bg_prefetch_active));
        scoped_pool_split pool_split(allow_split);
        for (size_t idx = 0; idx < n_units; ++idx) {
            const size_t u = unit_order.empty() ? idx : unit_order[idx];
            read_unit(u);
        }
    } else {
        std::atomic<size_t> next{0};
        auto work = [&]() {
            scoped_wave_units wave_hint((int) n_units);
            for (;;) {
                const size_t idx = next.fetch_add(1, std::memory_order_relaxed);
                if (idx >= n_units) break;
                const size_t u = unit_order.empty() ? idx : unit_order[idx];
                read_unit(u);
            }
        };
        if (!io_pool.run(t.n_th, work)) {
            std::vector<std::thread> threads;
            threads.reserve((size_t) t.n_th);
            try {
                for (int th = 0; th < t.n_th; ++th) threads.emplace_back(work);
            } catch (...) {
                for (auto & th : threads) th.join();
                throw;
            }
            for (auto & th : threads) th.join();
        }
    }
    t.wall_ns = now_ns() - wall0;
    t.units = (uint64_t) n_units;
    for (size_t u = 0; u < n_units; ++u) {
        if (errs[u]) std::rethrow_exception(errs[u]);
        t.pread_sum_ns += dts[u];
        t.pread_max_ns = std::max(t.pread_max_ns, dts[u]);
        const llama_moe_io_span_timing & io = unit_io[u];
        t.unit_total_sum_ns += io.unit_total_ns;
        t.unit_total_max_ns  = std::max(t.unit_total_max_ns, io.unit_total_ns);
        t.pread_seg_sum_ns  += io.pread_ns;
        t.pread_seg_max_ns   = std::max(t.pread_seg_max_ns, io.pread_ns);
        t.copy_seg_sum_ns   += io.copy_ns;
        t.copy_seg_max_ns    = std::max(t.copy_seg_max_ns, io.copy_ns);
        t.upload_seg_sum_ns += io.upload_ns;
        t.pread_calls       += io.pread_calls;
        t.pread_bytes       += io.pread_bytes;
        t.copy_bytes        += io.copy_bytes;
        t.direct_ok         += io.direct_ok;
        t.direct_fallback   += io.direct_fallback;
        if (merged[u]) {
            n_merge_runs.fetch_add(1, std::memory_order_relaxed);
            n_merge_experts.fetch_add((uint64_t) unit_count[u], std::memory_order_relaxed);
            if (scattered[u]) {
                n_merge_scatter.fetch_add(1, std::memory_order_relaxed);
            } else {
                n_merge_zerocopy.fetch_add(1, std::memory_order_relaxed);
            }
        }
    }
    const int n_skipped = skipped_experts.load(std::memory_order_relaxed);
    if (n_skipped > 0) {
        t.n = std::max(0, t.n - n_skipped);
        t.bytes = (size_t) t.n * state.pack_bytes;
    }

    // 每层一行，字段固定且带 schema/apk_sha。只统计本层 demand 读；
    // pread/copy/bytes 都是“实读”口径，requested_bytes 才是 n*pack_bytes。
    if (env.q4_io_timing) {
        char experts[384];
        size_t used = 0;
        const int id_limit = std::min(n, 40);
        for (int i = 0; i < id_limit && used + 16 < sizeof(experts); ++i) {
            const int w = std::snprintf(experts + used, sizeof(experts) - used,
                                        i ? ",%d" : "%d", pending[(size_t) i].expert);
            if (w < 0) break;
            used += (size_t) w;
        }
        if (n > id_limit && used + 8 < sizeof(experts)) {
            std::snprintf(experts + used, sizeof(experts) - used, ",...");
        }
        const int layer = (int) (&state - layers.data());
        const uint64_t ubatch = cur.n_tokens > 0
            ? (cur.n_tokens <= 1 ? n_decode_step : n_prefill_ubatch)
            : n_decode_step;
        const char * flags = t.direct_fallback > 0 ? "pack,fallback"
            : (t.direct_ok > 0 ? "pack,direct" : "pack,buffered");
        moe_log("q4io-layer schema=1 apk_sha=%s layer=%d ubatch=%llu wall_ns=%lld "
                "unit_total_sum_ns=%lld unit_total_max_ns=%lld pread_sum_ns=%lld pread_max_ns=%lld "
                "copy_sum_ns=%lld copy_max_ns=%lld upload_sum_ns=%lld pread_calls=%llu "
                "pread_bytes=%llu copy_bytes=%llu bytes=%llu requested_bytes=%llu units=%llu "
                "direct_ok=%llu direct_fallback=%llu flags=%s experts=%s",
            env.q4_io_apk_sha.c_str(), layer, (unsigned long long) ubatch,
            (long long) t.wall_ns,
            (long long) t.unit_total_sum_ns, (long long) t.unit_total_max_ns,
            (long long) t.pread_seg_sum_ns, (long long) t.pread_seg_max_ns,
            (long long) t.copy_seg_sum_ns, (long long) t.copy_seg_max_ns,
            (long long) t.upload_seg_sum_ns,
            (unsigned long long) t.pread_calls,
            (unsigned long long) t.pread_bytes, (unsigned long long) t.copy_bytes,
            (unsigned long long) t.pread_bytes, (unsigned long long) t.bytes,
            (unsigned long long) t.units,
            (unsigned long long) t.direct_ok, (unsigned long long) t.direct_fallback,
            flags, experts);
    }
    return t;
}



llama_moe::slot_manager::ticket llama_moe_slot_runtime::impl::wait_managed(layer_state & st, llama_moe::slot_manager::ticket request,
                                            moe_handoff_context context, install_timing & total) {
    {
        moe_handoff_span waiting(handoff_trace, "JOIN_BEGIN", "JOIN_DONE", handoff_request(context, request), request.expert, request.slot);
        try {
            std::unique_lock<std::mutex> lock(st.mutex);
            st.manager->wait(request, lock);
            waiting.complete(); return request;
        } catch (const llama_moe::io_admission_cancelled &) { throw; }
        catch (...) { /* A speculative failure gets one demand retry. */ }
    }
    std::vector<pending_install> retry(1); // allocate before acquiring ownership
    llama_moe::slot_manager::result r;
    {
        std::lock_guard<std::mutex> lock(st.mutex);
        r = st.manager->acquire(request.expert, {context.epoch, 0});
        if (!r.request) throw std::runtime_error("no MoE slot for failed speculative read retry");
        trace_managed_claim(st, r, context);
    }
    if (!r.owner) {
        std::unique_lock<std::mutex> lock(st.mutex); st.manager->wait(r.request, lock); return r.request;
    }
    context = handoff_request(context, r.request);
    context.io_id = handoff_trace.new_io_id();
    handoff_trace.emit("DEMAND_READ_SUBMIT", context, r.request.expert, r.request.slot);
    retry[0] = {r.request.expert, r.request.slot, r.request, context.io_id, true};
    try {
        const auto timing = install_pending(st, retry, true);
        total.n += timing.n; total.n_th = std::max(total.n_th, timing.n_th);
        total.pread_sum_ns += timing.pread_sum_ns; total.pread_max_ns = std::max(total.pread_max_ns, timing.pread_max_ns);
        total.bytes += timing.bytes;
    } catch (...) {
        std::lock_guard<std::mutex> lock(st.mutex); finish_managed(st, r.request, context, false, std::current_exception()); throw;
    }
    return r.request;
}

