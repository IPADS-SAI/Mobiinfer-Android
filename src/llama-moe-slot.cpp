#include "llama-moe-slot.h"
#include "llama-moe-slot-manager.h"
#include "llama-moe-live-union.h"
#include "llama-moe-io-admission.h"
#include "llama-moe-prefetch-schedule.h"
#include "llama-moe-prefetch-merge.h"
#include "llama-moe-merge-read-hardening.h"
#include "llama-moe-merge-gate.h"
#include "llama-moe-io-timing.h"

#include "ggml-backend.h"
#include "llama-impl.h"
#include "llama-model.h"
#include "llama-moe-experts.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdarg>
#include <cerrno>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <new>
#include <map>
#include <mutex>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace pfmerge = llama_moe::prefetch_merge;

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#else
#include <fcntl.h>
#include <sys/uio.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/syscall.h>
#include <sys/mman.h>
#endif
#if defined(__ANDROID__)
#include <sys/system_properties.h>
#endif
#endif

namespace {
// Parallel pread threads per layer wave.
//
// This path is bandwidth-bound (measured: on-device decode time tracks total bytes
// read, not critical-path bytes), so whether the storage can serve more concurrent
// reads decides whether raising this helps at all. It is a tunable rather than a
// constant so it can be swept on device without a rebuild -- set
// LLAMA_MOE_IO_THREADS. Defaults to 4, the value all earlier measurements used.
constexpr int kMoeSsdIoThreadsDefault = 4;

static int moe_ssd_io_threads() {
    static const int n = []() {
        const char * s = std::getenv("LLAMA_MOE_IO_THREADS");
        const int v = s ? std::atoi(s) : 0;
        return (v > 0 && v <= 64) ? v : kMoeSsdIoThreadsDefault;
    }();
    return n;
}

static bool slot_manager_enabled() {
    static const bool enabled = []() {
        const char * value = std::getenv("LLAMA_MOE_EXPERT_READY");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

static void moe_log(const char * fmt, ...);

using evict_override = std::pair<llama_moe::slot_manager::evict_policy, uint32_t>;

/// 窗口淘汰策略：LLAMA_MOE_EVICT = lru（默认）| lfu | lfu<N>
///   lfu    : 按 (专家访问次数, age) 淘汰，计数不衰减
///   lfu<N> : 每 N 次访问把所有计数减半（老化），N 取 0 等价于不衰减
/// 只影响 slot_manager 的常驻堆排序键；默认 lru 与旧行为逐位一致。
/// 解析本身在 llama-moe-config.h（纯函数，host 单测覆盖非法输入）。
static evict_override parse_evict_spec(const char * v, const char * what) {
    const auto parsed = llama_moe::config::parse_evict_spec(v, what);
    if (!parsed.error.empty()) throw std::runtime_error(parsed.error);
    if (!parsed.warning.empty()) moe_log("%s: %s", what, parsed.warning.c_str());
    const auto policy = parsed.policy == llama_moe::config::evict_policy::lfu
        ? llama_moe::slot_manager::evict_policy::lfu
        : llama_moe::slot_manager::evict_policy::lru;
    return {policy, parsed.decay};
}

static evict_override evict_policy_from_env() {
    return parse_evict_spec(std::getenv("LLAMA_MOE_EVICT"), "LLAMA_MOE_EVICT");
}

/// LLAMA_MOE_EVICT_LAYERS="0:lfu512,1:lfu512,39:lfu"：按 MoE 层序号覆盖全局策略；
/// 未列出的层仍用 LLAMA_MOE_EVICT（默认 lru）。手册：首/末几层偏频率、中间层偏最近性。
/// 非法项仍按旧行为抛错；旧实现静默接受的写法（如非数字层号）现在会打一条告警。
static std::unordered_map<int32_t, evict_override> evict_layers_from_env() {
    std::unordered_map<int32_t, evict_override> out;
    const auto parsed = llama_moe::config::parse_evict_layers(std::getenv("LLAMA_MOE_EVICT_LAYERS"));
    if (!parsed.error.empty()) throw std::runtime_error(parsed.error);
    for (const auto & warning : parsed.warnings) {
        moe_log("LLAMA_MOE_EVICT_LAYERS: %s", warning.c_str());
    }
    for (const auto & kv : parsed.layers) {
        const auto policy = kv.second.policy == llama_moe::config::evict_policy::lfu
            ? llama_moe::slot_manager::evict_policy::lfu
            : llama_moe::slot_manager::evict_policy::lru;
        out[kv.first] = {policy, kv.second.decay};
    }
    return out;
}

static bool pf_probation_enabled() {
    static const bool enabled = []() {
        const char * value = std::getenv("LLAMA_MOE_PF_PROBATION");
        if (!value || std::strcmp(value, "0") == 0) return false;
        if (std::strcmp(value, "1") != 0) throw std::runtime_error("LLAMA_MOE_PF_PROBATION must be 0 or 1");
        return true;
    }();
    return enabled;
}

// 准入容量必须按**物理宽度**（decode 窗口 + 预取预留）计算，而不是只按 decode 窗口。
//
// 背景：4 行 verify 的最坏专家并集是 rows×top_k（4×8=32），而统一 LRU 的物理宽度是
// `decode_window + prefetch_slots`（W24 时 24+8=32，W80 时 88）。旧代码用
// `layer_width - prefetch_slots` 与 32 比较，W24/W28 被判"装不下"→ 整批落到 bank 路径
// → decode 从 ~15 t/s 掉到 7.8 t/s（同会话 A/B 见 exps/admission-capacity-20261111）。
//
// 本实现：
//   init：按物理宽度夹批宽（resolve_live_union_rows），保证「最坏并集 + pins <= 物理宽度」；
//   运行期：每层按本批**实际并集**复核（live_union_admit）；不够时先建议淘汰 LRU 常驻，
//         仍不够则让投机预读让位（drain）后重判，不会静默读错权重。
//
// `LLAMA_MOE_LIVE_UNION=0` 可退回旧行为（仅用于对照/回退）。
static bool moe_live_union_enabled() {
    static const bool enabled = []() {
        const char * value = std::getenv("LLAMA_MOE_LIVE_UNION");
        return !(value && *value && std::strcmp(value, "0") == 0);
    }();
    return enabled;
}

static bool h1_front_enabled() {
    static const bool enabled = []() {
        const char * value = std::getenv("LLAMA_MOE_PREFETCH_H1_FRONT");
        if (!value || !*value || std::strcmp(value, "0") == 0) return false;
        if (std::strcmp(value, "1") != 0) throw std::runtime_error("LLAMA_MOE_PREFETCH_H1_FRONT must be 0 or 1");
        return true;
    }();
    return enabled;
}

static bool prefetch_refresh_enabled() {
    static const bool enabled = []() {
        const char * value = std::getenv("LLAMA_MOE_PREFETCH_REFRESH");
        if (!value || !*value || std::strcmp(value, "0") == 0) return false;
        if (std::strcmp(value, "1") != 0) throw std::runtime_error("LLAMA_MOE_PREFETCH_REFRESH must be 0 or 1");
        return true;
    }();
    return enabled;
}

// Parse once, before any candidate IO is submitted. Disabled creates no gate.
static uint32_t expert_io_budget() {
    static const uint32_t value = []() -> uint32_t {
        const char * text = std::getenv("LLAMA_MOE_EXPERT_IO_BUDGET");
        if (!text || !*text) return 0;
        if (*text < '0' || *text > '9') throw std::runtime_error("LLAMA_MOE_EXPERT_IO_BUDGET must be an integer in 0..64");
        char * end = nullptr; errno = 0;
        const unsigned long parsed = std::strtoul(text, &end, 10);
        if (errno || *end || parsed > 64) throw std::runtime_error("LLAMA_MOE_EXPERT_IO_BUDGET must be an integer in 0..64");
        return (uint32_t) parsed;
    }();
    return value;
}

// O_DIRECT：同一个文件、同样 1.5 MiB 随机专家，缓冲读 1.9 GiB/s、O_DIRECT 3.6 GiB/s
// （tools/moe/bench/expert_read_bench.c，见 exps/roofline-saturate-20261105 §4.45）。
// 差 1.87× 的原因是缓冲路径的 readahead 把物理字节放大了 1.88×（phys_read 72192 vs 38400 KiB）。
// 生产路径的 iovec 指向 slot 张量里 gate|up|down 三段，base 不保证 4 KiB 对齐，
// 所以走「对齐 scratch + memcpy」：多一次 1.5 MiB 拷贝，换设备少读 40% 的字节。
// CPU 占用只有 26%（6 核里 1.6 个），这次拷贝是免费的。
static std::atomic<bool> g_o_direct_ok{false};

/// LLAMA_MOE_O_DIRECT 的两种取值：
///   未设 / "0"  → 全程缓冲读（旧行为）
///   "1"         → 全程 O_DIRECT（实测最好，见 exps/roofline §4.48）
///
/// 历史上有过第三档 `:auto`（按阶段切读法：prefill 走 O_DIRECT、decode 走缓冲），
/// 它需要两套 fd 表 + 一个"当前阶段"的全局量，而那个全局量只在 process() 里更新，
/// 预读 worker 从第一个图就开始读 → 行为取决于启动顺序，不可复现。
/// **§3.10 实测 `:auto` 两个阶段都输给全开 O_DIRECT**，所以这一档删掉了：
/// 不是为了修 bug（它语义本身是对的），而是维护成本不值。
/// 老脚本里传 "auto" 会被当成 "1" 并打一次警告。
static int o_direct_mode() {
    static const int m = [] {
        const char * v = std::getenv("LLAMA_MOE_O_DIRECT");
        // 默认**开**：这一步只换读法，不多占一字节内存，且开机先跑一次真实对齐读
        // 探测（probe_o_direct），探不过就整程退回缓冲读。回退用 LLAMA_MOE_O_DIRECT=0。
        if (!v || !*v) {
            return 1;
        }
        if (std::strcmp(v, "0") == 0) {
            return 0;
        }
        if (std::strcmp(v, "auto") == 0) {
            fprintf(stderr, "[moe-ssd] O_DIRECT: \"auto\" 已删除（实测输给全开），按 1 处理\n");
        }
        return 1;
    }();
    return m;
}

static bool moe_o_direct_want() {
    return o_direct_mode() != 0;
}

static bool moe_o_direct() {
    return g_o_direct_ok.load(std::memory_order_relaxed) && o_direct_mode() == 1;
}


// 跨层流水的 horizon：一次提交几层的 gate 预测。
// 1 = 旧行为（只预测下一层）；默认 2；上限 8 —— 再远用 h_il 近似 h_{il+k} 精度会崩，
// 而且预测本身要读 `layers[il+k].ffn_gate_inp` 的全部权重（d_model × 256，很小）。
static int moe_lookahead_horizon() {
    static const int h = []() {
        const char * v = std::getenv("LLAMA_MOE_LOOKAHEAD_HORIZON");
        // **默认 2**：同一份二进制、只改本 env 的对照里 h2 优于 h1 与 h4
        // （数值与命令见 exps/pipe-in-layer-20261105/README.md §3.33；
        //  这里不复制具体 t/s，避免与文档里的口径漂移）。
        // 注意尾部若干层凑不满 horizon 块（il+k 越界），运行期会按实际块数夹紧并计数。
        const int n = v ? std::atoi(v) : 2;
        return std::max(1, std::min(n, 8));
    }();
    return h;
}


// Optional persistent helpers avoid pthread creation for every MoE layer.
// Each caller owns a pool; prefetch never competes with main-path jobs here.
class moe_io_pool {
    std::mutex call_mutex, mutex;
    std::condition_variable go, done;
    std::vector<std::thread> threads;
    std::function<void()> job;
    uint64_t generation = 0;
    int active = 0, remaining = 0;
    int max_threads_cap = 0;
    bool quit = false;
    bool unavailable = false;
    bool async_inflight = false;

    void stop() {
        { std::lock_guard<std::mutex> lock(mutex); quit = true; }
        go.notify_all();
        for (auto & thread : threads) if (thread.joinable()) thread.join();
    }
    bool ensure_threads() {
        if (!threads.empty()) return true;
        const int cap = max_threads_cap > 0 ? std::min(max_threads_cap, moe_ssd_io_threads()) : moe_ssd_io_threads();
        try {
            for (int id = 0; id < cap; ++id) {
                threads.emplace_back([this, id]() {
                    uint64_t seen = 0;
                    std::unique_lock<std::mutex> lock(mutex);
                    for (;;) {
                        go.wait(lock, [&]() { return quit || seen != generation; });
                        if (quit) return;
                        seen = generation;
                        if (id >= active) continue;
                        auto fn = job;
                        lock.unlock();
                        fn();
                        lock.lock();
                        if (--remaining == 0) done.notify_one();
                    }
                });
            }
        } catch (...) { stop(); threads.clear(); unavailable = true; return false; }
        return true;
    }
public:
    explicit moe_io_pool(int cap = 0) : max_threads_cap(cap) {}
    ~moe_io_pool() { stop(); }
    bool run(int count, const std::function<void()> & fn) {
        const char * enabled = std::getenv("LLAMA_MOE_IO_POOL");
        if (!enabled || *enabled != '1') return false;
        std::lock_guard<std::mutex> caller(call_mutex);
        if (unavailable || !ensure_threads()) return false;
        const int n = std::min(count, (int) threads.size());
        if (n <= 0) return false;
        std::unique_lock<std::mutex> lock(mutex);
        active = remaining = n;
        job = fn;
        ++generation;
        go.notify_all();
        done.wait(lock, [&]() { return remaining == 0; });
        job = nullptr;
        return true;
    }
    // Non-blocking launch paired with wait() — single caller only (holds call_mutex until wait()).
    bool start(int count, const std::function<void()> & fn) {
        const char * enabled = std::getenv("LLAMA_MOE_IO_POOL");
        if (!enabled || *enabled != '1') return false;
        call_mutex.lock();
        if (unavailable || !ensure_threads()) {
            call_mutex.unlock();
            return false;
        }
        const int n = std::min(count, (int) threads.size());
        if (n <= 0) {
            call_mutex.unlock();
            return false;
        }
        {
            std::unique_lock<std::mutex> lock(mutex);
            active = remaining = n;
            job = fn;
            ++generation;
            async_inflight = true;
        }
        go.notify_all();
        return true;
    }
    void wait() {
        {
            std::unique_lock<std::mutex> lock(mutex);
            done.wait(lock, [&]() { return remaining == 0; });
            job = nullptr;
            async_inflight = false;
        }
        call_mutex.unlock();
    }
};

// slot_to_expert 的哨兵值。
//   kSlotFree    -1：空位，可分配
//   kSlotPending -2：已被预读 worker **认领**、内容尚未写完。主路径必须跳过它
//                    （既不能覆盖，也不能当成有效缓存条目）。
constexpr int32_t kSlotFree    = -1;
constexpr int32_t kSlotPending = -2;

// One I/O wave per layer. A layer's unique set never exceeds n_slots (<= 256), so this is
// always a single wave: the wave loop only adds a join + thread respawn per boundary, and
// the disk idles across it. Measured 2026-09-12 (paired A/B, 8/8 reps positive): 13 waves ->
// 1 wave is worth +3.65% prefill (261.9 -> 271.2 t/s), at zero memory cost.
// Kept as a named constant (rather than deleting the loop) so the cap stays explicit.
constexpr int kMoeSsdIoChunk = 256;

static int64_t now_ns() {
#ifndef _WIN32
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t) ts.tv_sec * 1000000000LL + ts.tv_nsec;
#else
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
#endif
}

// Xcode 能抓住 stderr（和 [MBMtmd] 一样）。llama-cli 的 callback 会吞掉纯 LLAMA_LOG_INFO。
static void moe_log(const char * fmt, ...) {
    char buf[2048];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    fprintf(stderr, "[moe-ssd] %s\n", buf);
    fflush(stderr);
    LLAMA_LOG_INFO("[moe-ssd] %s\n", buf);
}

// ── Q4 I/O 计时诊断（默认关闭）──────────────────────────────────────────────
// 打开方式：
//   Android: adb shell setprop debug.mobiinfer.q4_io_timing 1（在启动 App 前）
//   host:    LLAMA_Q4_IO_TIMING=1
// 关闭时不打新日志、不做全局 atomic 累加；两条原始读循环的行为不变。
static bool q4_io_timing_enabled() {
    static const bool enabled = [] {
#if defined(__ANDROID__)
        char value[PROP_VALUE_MAX] = {0};
        __system_property_get("debug.mobiinfer.q4_io_timing", value);
        if (value[0]) {
            return value[0] != '0';
        }
#endif
        const char * v = std::getenv("LLAMA_Q4_IO_TIMING");
        return v && *v && *v != '0';
    }();
    return enabled;
}

// 日志行里的 APK 指纹。设备脚本在安装后把实际 APK 的 SHA-256 写进
// debug.mobiinfer.apk_sha；host 上可用 Q4_IO_APK_SHA。未设置时如实打 unset，
// 不把“源码 commit”冒充成 APK SHA。
static const char * q4_io_apk_sha() {
#if defined(__ANDROID__)
    static char value[PROP_VALUE_MAX] = {0};
    static std::once_flag once;
    std::call_once(once, [] {
        __system_property_get("debug.mobiinfer.apk_sha", value);
        if (!value[0]) {
            std::snprintf(value, sizeof(value), "unset");
        }
    });
    return value;
#else
    const char * v = std::getenv("Q4_IO_APK_SHA");
    return (v && *v) ? v : "unset";
#endif
}

struct q4_self_io {
    bool ok = false;
    uint64_t rchar = 0;
    uint64_t read_bytes = 0;
    uint64_t syscr = 0;
};

static q4_self_io q4_read_self_io() {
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

struct moe_handoff_context {
    uint64_t job_id;
    uint64_t epoch;
    int32_t layer;
    int32_t rows;
    const char * source;
    uint64_t generation = 0;
    const char * domain = "unknown";
    uint64_t binding = 0;
    uint64_t io_id = 0; // diagnostic identity; independent of request generations
};

struct moe_handoff_detail {
    const char * reason = "none";
    int32_t related_expert = -1, related_slot = -1;
    uint64_t related_generation = 0;
    int32_t scanned = 0, capacity_slots = 0, free_slots = 0, loading_slots = 0;
    int32_t protected_slots = 0, pinned_slots = 0, eligible_slots = 0;
    uint64_t file_offset = 0, requested_pages = 0;
    int64_t resident_pages = -1, probe_begin_ns = 0, probe_end_ns = 0;
    int32_t probe_errno = 0;
    uint64_t admit_seq = 0;
    const char * admit_class = "none";
    uint32_t admit_active = 0, admit_waiters = 0, admit_capacity = 0;
};

static moe_handoff_context handoff_request(moe_handoff_context context, llama_moe::slot_manager::ticket ticket) {
    context.generation = ticket.generation;
    context.binding = ticket.binding;
    return context;
}

// Diagnostic only: each caller owns its buffer. Producers reserve distinct POD
// entries; the caller flushes only after its prefetch worker has been joined.
class moe_handoff_trace {
    struct event {
        int64_t ns;
        uint64_t tid;
        const char * name;
        moe_handoff_context context;
        moe_handoff_context active;
        int32_t expert;
        int32_t slot;
        int32_t result;
        uint64_t bytes;
        moe_handoff_detail detail;
    };
    static constexpr uint64_t default_capacity = 262144;
    uint64_t capacity = default_capacity;
    std::unique_ptr<event[]> events;
    std::atomic<uint64_t> next{0}, next_io{0};
    std::atomic<uint64_t> lost{0};
    FILE * file = nullptr;
    std::string path;

public:
    moe_handoff_trace() {
        const char * value = std::getenv("LLAMA_MOE_HANDOFF_TRACE");
        if (!value || !*value) return;
        if (const char * count = std::getenv("LLAMA_MOE_HANDOFF_TRACE_CAPACITY")) {
            char * end = nullptr;
            const unsigned long long requested = std::strtoull(count, &end, 10);
            if (*count && end && !*end && requested >= 1024 && requested <= 1048576) capacity = requested;
            else moe_log("handoff-trace: invalid capacity %s; using %llu", count, (unsigned long long) capacity);
        }
        path = value;
        file = std::fopen(path.c_str(), "wx");
        if (!file && errno == EEXIST) {
            // Multiple MoE callers must never share a live buffer or overwrite
            // each other's trace. Keep the requested path for the first caller.
            path += "." + std::to_string((uintptr_t) this) + ".jsonl";
            file = std::fopen(path.c_str(), "wx");
        }
        if (!file) {
            moe_log("handoff-trace: cannot create %s: %s", path.c_str(), std::strerror(errno));
            return;
        }
        events.reset(new (std::nothrow) event[capacity]);
        if (!events) {
            moe_log("handoff-trace: allocation failed for %s", path.c_str());
            std::fclose(file);
            file = nullptr;
            return;
        }
        moe_log("handoff-trace: path=%s capacity=%llu", path.c_str(), (unsigned long long) capacity);
    }

    ~moe_handoff_trace() {
        if (file) std::fclose(file);
    }

    bool enabled() const { return events != nullptr; }
    uint64_t new_io_id() { return events ? next_io.fetch_add(1, std::memory_order_relaxed) + 1 : 0; }

    void emit(const char * name, moe_handoff_context context, int32_t expert = -1,
              int32_t slot = -1, int32_t result = 0, uint64_t bytes = 0,
              moe_handoff_context active = {0, 0, -1, 0, "none"}, moe_handoff_detail detail = {}) {
        if (!events) return;
        const uint64_t index = next.fetch_add(1, std::memory_order_relaxed);
        if (index >= capacity) {
            lost.fetch_add(1, std::memory_order_relaxed);
            return;
        }
#if defined(__linux__)
        static thread_local const uint64_t tid = (uint64_t) syscall(SYS_gettid);
#else
        static thread_local const uint64_t tid = (uint64_t) std::hash<std::thread::id>{}(std::this_thread::get_id());
#endif
        events[index] = {now_ns(), tid, name, context, active, expert, slot, result, bytes, detail};
    }

    // No producer may still be running when this is called.
    void flush() {
        if (!file) return;
        const uint64_t attempted = next.load(std::memory_order_relaxed);
        const uint64_t written = std::min(attempted, capacity);
        std::fprintf(file, "{\"schema\":\"llama.moe.handoff.v2\",\"clock\":\"CLOCK_MONOTONIC\","
                          "\"unit\":\"ns\",\"capacity\":%llu,\"entry_bytes\":%llu,\"buffer_bytes\":%llu,"
                          "\"attempted\":%llu,\"written\":%llu,\"lost\":%llu}\n",
                     (unsigned long long) capacity, (unsigned long long) sizeof(event),
                     (unsigned long long) (capacity * sizeof(event)), (unsigned long long) attempted,
                     (unsigned long long) written, (unsigned long long) lost.load(std::memory_order_relaxed));
        for (uint64_t i = 0; i < written; ++i) {
            const auto & e = events[i];
            std::fprintf(file, "{\"index\":%llu,\"ns\":%lld,\"tid\":%llu,\"event\":\"%s\","
                              "\"source\":\"%s\",\"job_id\":%llu,\"epoch\":%llu,\"layer\":%d,\"rows\":%d,"
                              "\"expert\":%d,\"slot\":%d,\"result\":%d,\"bytes\":%llu,"
                              "\"active_job_id\":%llu,\"active_epoch\":%llu,\"active_layer\":%d,\"active_rows\":%d,"
                              "\"generation\":%llu,\"domain\":\"%s\",\"binding_generation\":%llu,\"io_id\":%llu,\"reason\":\"%s\","
                              "\"related_expert\":%d,\"related_slot\":%d,\"related_generation\":%llu,"
                              "\"scanned\":%d,\"capacity_slots\":%d,\"free_slots\":%d,\"loading_slots\":%d,"
                              "\"protected_slots\":%d,\"pinned_slots\":%d,\"eligible_slots\":%d,"
                              "\"file_offset\":%llu,\"requested_pages\":%llu,\"resident_pages\":%lld,"
                              "\"probe_begin_ns\":%lld,\"probe_end_ns\":%lld,\"probe_errno\":%d,"
                              "\"admit_seq\":%llu,\"admit_class\":\"%s\",\"admit_active\":%u,"
                              "\"admit_waiters\":%u,\"admit_capacity\":%u",
                         (unsigned long long) i, (long long) e.ns, (unsigned long long) e.tid, e.name,
                         e.context.source, (unsigned long long) e.context.job_id,
                         (unsigned long long) e.context.epoch, e.context.layer, e.context.rows, e.expert, e.slot, e.result,
                         (unsigned long long) e.bytes, (unsigned long long) e.active.job_id,
                         (unsigned long long) e.active.epoch, e.active.layer, e.active.rows,
                         (unsigned long long) e.context.generation, e.context.domain, (unsigned long long) e.context.binding, (unsigned long long) e.context.io_id, e.detail.reason,
                         e.detail.related_expert, e.detail.related_slot, (unsigned long long) e.detail.related_generation,
                         e.detail.scanned, e.detail.capacity_slots, e.detail.free_slots, e.detail.loading_slots,
                         e.detail.protected_slots, e.detail.pinned_slots, e.detail.eligible_slots,
                         (unsigned long long) e.detail.file_offset, (unsigned long long) e.detail.requested_pages,
                         (long long) e.detail.resident_pages, (long long) e.detail.probe_begin_ns,
                         (long long) e.detail.probe_end_ns, e.detail.probe_errno,
                         (unsigned long long) e.detail.admit_seq, e.detail.admit_class, e.detail.admit_active,
                         e.detail.admit_waiters, e.detail.admit_capacity);
            // New v1 bubble events add named timing fields. Existing event names
            // keep their exact JSON shape; only new events get the suffix below.
            if (std::strcmp(e.name, "MAP_END") == 0) {
                std::fprintf(file, ",\"map_ns\":%llu}\n", (unsigned long long) e.bytes);
            } else if (std::strcmp(e.name, "ARM_BEGIN") == 0) {
                std::fprintf(file, ",\"layer_next\":%d}\n", e.context.layer);
            } else if (std::strcmp(e.name, "ARM_END") == 0) {
                std::fprintf(file, ",\"arm_ns\":%llu,\"decision\":\"%s\"}\n",
                             (unsigned long long) e.bytes, e.detail.reason);
            } else if (std::strcmp(e.name, "QUEUE_ENQUEUE") == 0) {
                std::fprintf(file, ",\"queue_depth\":%d}\n", e.result);
            } else if (std::strcmp(e.name, "WORKER_WAKE") == 0) {
                std::fprintf(file, ",\"wait_ns\":%llu,\"queue_depth\":%d}\n",
                             (unsigned long long) e.bytes, e.result);
            } else {
                std::fprintf(file, "}\n");
            }
        }
        const bool failed = std::ferror(file) != 0;
        const int close_result = std::fclose(file);
        file = nullptr;
        moe_log("handoff-trace: complete path=%s events=%llu lost=%llu write_error=%d",
                path.c_str(), (unsigned long long) written,
                (unsigned long long) lost.load(std::memory_order_relaxed), (int) (failed || close_result != 0));
    }
};

struct moe_handoff_thread_context {
    moe_handoff_trace * trace;
    moe_handoff_context context;
    int32_t expert;
    int32_t slot;
};
static thread_local moe_handoff_thread_context handoff_thread = {nullptr, {0, 0, -1, 0, "other"}, -1, -1};

struct moe_handoff_scope {
    moe_handoff_thread_context previous;
    moe_handoff_scope(moe_handoff_trace * trace, moe_handoff_context context, int32_t expert = -1, int32_t slot = -1) :
        previous(handoff_thread) {
        handoff_thread = {trace, context, expert, slot};
    }
    ~moe_handoff_scope() { handoff_thread = previous; }
};

struct moe_handoff_span {
    moe_handoff_trace & trace;
    const char * end;
    moe_handoff_context context;
    int32_t expert;
    int32_t slot;
    uint64_t bytes;
    int32_t result = -1;
    moe_handoff_span(moe_handoff_trace & trace, const char * begin, const char * end,
                     moe_handoff_context context, int32_t expert = -1, int32_t slot = -1, uint64_t bytes = 0) :
        trace(trace), end(end), context(context), expert(expert), slot(slot), bytes(bytes) {
        trace.emit(begin, context, expert, slot, 0, bytes);
    }
    ~moe_handoff_span() { trace.emit(end, context, expert, slot, result, bytes); }
    void complete() { result = 0; }
};

// Arm/map spans are diagnostic-only. The constructor checks enabled() before
// touching the clock, so a run without LLAMA_MOE_HANDOFF_TRACE pays one pointer
// check and one predictable branch per arm / MAP_CUSTOM callback.
struct moe_handoff_arm_span {
    moe_handoff_trace * trace = nullptr;
    moe_handoff_context context;
    int64_t begin_ns = 0;
    const char * decision = "skip";
    moe_handoff_arm_span(moe_handoff_trace * candidate, moe_handoff_context context) :
        trace(candidate && candidate->enabled() ? candidate : nullptr), context(context) {
        if (trace) {
            begin_ns = now_ns();
            trace->emit("ARM_BEGIN", context);
        }
    }
    ~moe_handoff_arm_span() {
        if (!trace) return;
        moe_handoff_detail detail;
        detail.reason = decision;
        trace->emit("ARM_END", context, -1, -1, 0, (uint64_t) (now_ns() - begin_ns), {}, detail);
    }
    void accept() { decision = "accept"; }
};

struct moe_handoff_map_span {
    moe_handoff_trace * trace = nullptr;
    moe_handoff_context context;
    int64_t begin_ns = 0;
    moe_handoff_map_span(moe_handoff_trace * candidate, moe_handoff_context context, int64_t begin) :
        trace(candidate && candidate->enabled() ? candidate : nullptr), context(context), begin_ns(begin) {
        if (trace) trace->emit("MAP_BEGIN", context);
    }
    ~moe_handoff_map_span() { if (trace) finish(now_ns()); }
    void finish(int64_t end_ns) {
        if (!trace) return;
        trace->emit("MAP_END", context, -1, -1, 0, (uint64_t) (end_ns - begin_ns));
        trace = nullptr;
    }
};

// Track each held segment separately. IO and condition-variable waits happen
// after release(), so they are never reported as time holding the layer mutex.
struct moe_handoff_lock_scope {
    moe_handoff_trace & trace;
    std::unique_lock<std::mutex> & guard;
    moe_handoff_context context;
    bool success = false;
    moe_handoff_lock_scope(moe_handoff_trace & trace, std::unique_lock<std::mutex> & guard,
                           moe_handoff_context context) : trace(trace), guard(guard), context(context) {
        trace.emit("PROCESS_LOCKED", context);
    }
    ~moe_handoff_lock_scope() {
        if (guard.owns_lock()) trace.emit("PROCESS_LOCK_RELEASING", context, -1, -1, success ? 0 : -1);
    }
    void release() {
        trace.emit("PROCESS_LOCK_RELEASING", context);
        guard.unlock();
    }
    void acquire() {
        if (guard.owns_lock()) return;
        trace.emit("PROCESS_LOCK_WAIT", context);
        guard.lock();
        trace.emit("PROCESS_LOCKED", context);
    }
    void complete() { success = true; }
};


/// O_DIRECT 能不能用，用一次真实的对齐读来判定（不是靠猜）。
/// 判不过就整程退回缓冲读 —— 半路 EINVAL 会让 worker 抛异常，宁可保守。
static bool probe_o_direct(const std::string & path) {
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

static bool park_window_enabled() {
    const char * e = std::getenv("LLAMA_MOE_PARK_WINDOW");
    if (!e || !*e) {
        return true;
    }
    return e[0] != '0';
}

using metal_buf_fn = bool (*)(ggml_backend_buffer_t);

static metal_buf_fn lookup_metal_buf_fn(ggml_backend_buffer_t buf, const char * name) {
    if (!buf) {
        return nullptr;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf);
    if (!buft) {
        return nullptr;
    }
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    if (!dev) {
        return nullptr;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (!reg) {
        return nullptr;
    }
    return (metal_buf_fn) ggml_backend_reg_get_proc_address(reg, name);
}
} // namespace

// Next-layer router × current hidden (attn_post_norm). Decode only. LLAMA_MOE_LOOKAHEAD_PREFETCH=1.
// Predicted ids are preadv'd into a ping-pong tail of the shared bank after install, overlapping
// the current layer's GPU work. Hits remap for free; misses still install on the critical path.
struct lookahead_expert_prefetch {
    static constexpr int32_t kMaxDepth = llama_moe_slot_runtime::max_prefetch_depth;
    enum class read_result { skipped, published, discarded };
    struct layer_timing {
        uint64_t epoch = 0;
        int64_t arm_ns = 0;
        int64_t overlap_ns = 0;
        uint64_t overlap_n = 0;
        uint64_t late_n = 0;
        int64_t read_wall_ns = 0;
        uint64_t reads = 0;
        uint64_t jobs = 0;
    };
    bool timing_enabled = false;
    bool trace_enabled = false;
    std::vector<layer_timing> timings; // protected by mtx until worker is joined

    struct hit {
        int32_t expert;
        int32_t slot;
    };

    bool enabled = false;
    int32_t depth = 8;
    /// 真正**读盘**的专家数；0 = 只算预测、不读盘（把预测用来指导淘汰）。
    /// 由 LLAMA_MOE_PREFETCH_READ 控制，默认 = depth（旧行为）。
    int32_t read_n = 0;
    int32_t n_slots = 0;
    int32_t n_expert = 0;
    int32_t last_moe_layer = -1;

    int32_t slot_floor() const { return n_slots - 2 * depth; }
    int32_t bank_base(int k) const { return slot_floor() + depth * (k & 1); }

    /// 一个待读的专家。**跨层流水的最小调度单位**。
    /// 老实现是「一层一个 job，job 之间互斥」：上一个 job 没跑完时 arm() 直接丢掉
    /// （`n_arm_skipped++`），端到端实测丢掉了 83% 的 arm 机会 —— 被丢掉的那一层只能让
    /// 主路径同步读，IO 全暴露在关键路径上（§4.46 的 75% late_jobs 就是这么来的）。
    /// 现在拆成「每专家一个 task」进 FIFO，由一组常驻线程并行消费：
    ///   - 顺序天然是层号升序（先要的层先读），所以提前 K 层提交的预测会真的排在前面；
    ///   - 并发度 = io_threads 个常驻线程，不再每个 job 现开线程（省 30–50 µs × 任务数）；
    ///   - 只有队列满（默认 4 个 job 的等价深度）才丢，丢了也计数。
    struct task {
        int32_t  layer  = -1;
        int32_t  slot   = -1;    // 乒乓区里的格号（to_window=false 时用）
        /// **读进去要写到哪**：true = 目标层自己的窗口（由窗口 LRU 认领），false = 乒乓区 slot。
        /// 这个语义在 arm() 时**一次性固化**，worker 不再读 lookahead 的全局标志 ——
        /// 全局量在 arm 与真正读盘之间有可能被改（set_depth / resolve_decode_window），
        /// 一旦翻转，乒乓格号就会被当成窗口内偏移写进别的专家的位置（静默读错专家）。
        bool     to_window = true;
        int32_t  expert = -1;
        uint64_t job    = 0;
        int64_t  arm_ns = 0;
        uint64_t epoch = 0;
        int32_t rows = 0;
        llama_moe::slot_manager::ticket request;
    };
    struct job_meta {
        uint64_t id        = 0;
        int32_t  layer     = -1;
        int32_t  n         = 0;
        int32_t  remaining = 0;
        bool     to_window = true;   // 与 task 同语义，只用于 trace/日志
        int64_t  arm_ns    = 0;
        int32_t  expert[kMaxDepth] = {};
        uint64_t epoch = 0;
        int32_t rows = 0;
    };

    std::mutex              mtx;
    std::condition_variable cv_go;     // 兼容旧名字（worker 唤醒）
    std::condition_variable cv_done;   // job/队列全部完成
    bool                    quit = false;
    std::deque<task>        queue;
    std::map<uint64_t, job_meta> jobs;
    uint64_t                next_job    = 1;
    int32_t                 pending_jobs = 0;   // 已入队、未完成的 job 数（队列深度按它算）
    int32_t                 queue_cap    = 4;   // 队列里最多同时存在几个 job
    int32_t                 n_worker     = 8;   // 常驻读线程数（默认 = io_threads）
    std::vector<std::thread> workers;

    int32_t arm_layer = -1;
    int32_t arm_bank = -1;
    int32_t arm_n = 0;
    int32_t arm_expert[kMaxDepth] = {};

    /// 读一个专家。(layer, expert, slot, to_window)：to_window=true 表示写进目标层窗口，
    /// 此时 slot 无意义；false 表示写进乒乓区里的 slot 格。
    std::function<read_result(int, int, int, bool, llama_moe::slot_manager::ticket)> read_fn;
    /// R4a：一次读**同一层同一 epoch** 的一整批专家。只有 merge_prefetch_mode()!=0
    /// 时 worker 才会把 queue 里同层同 epoch 的 task 收成一批交给它；mode=0 时
    /// 永远走上面的 read_fn（逐专家，读顺序也不变）。
    std::function<std::vector<read_result>(const std::vector<task> &)> read_batch_fn;
    std::function<llama_moe::slot_manager::result(int, int, uint64_t, uint64_t, int)> enqueue_fn;
    std::function<std::mutex *(int)> layer_mutex_fn;
    std::function<llama_moe::slot_manager::result(int, int, uint64_t, uint64_t, int)> enqueue_unlocked_fn;
    std::function<bool(int, llama_moe::slot_manager::ticket)> cancel_fn;
    std::vector<uint8_t> arm_seen;
    moe_handoff_trace * handoff = nullptr;
    /// 是否让预读写进窗口。**只在 init 的 resolve_decode_window() 里确定**；
    /// 传给 worker 的是 arm 时固化的 task::to_window，而不是这个字段。
    bool window_mode = false;
    bool refresh = false;
    llama_moe::prefetch_schedule refresh_schedule;
    uint64_t refresh_plans = 0, refresh_near_updates = 0;
    uint64_t refresh_far_created = 0, refresh_near_created = 0;
    uint64_t refresh_cancelled = 0, refresh_expired = 0, refresh_reprioritized = 0;
    std::atomic<uint64_t> n_hits{0};
    std::atomic<uint64_t> n_armed{0};
    // 诊断：预读到底有没有在工作。见 arm()/take()。
    std::atomic<uint64_t> n_arm_skipped{0};   // 因上一个 job 未完成而放弃的次数
    std::atomic<uint64_t> n_waits{0};         // take() 里真的阻塞等待的次数
    std::atomic<int64_t>  n_wait_ns{0};       // 阻塞等待的总时长
    std::atomic<uint64_t> n_pred_read{0};     // worker 实际读进去的专家数
    std::atomic<uint64_t> n_pred_published{0};// 预读发布进窗口（真正变成缓存条目）的次数
    std::atomic<uint64_t> n_pred_discarded{0};
    std::atomic<uint64_t> n_pred_skipped{0};
    std::atomic<uint64_t> n_pred_errors{0};
    std::atomic<uint64_t> n_predict_only{0};  // 只预测不读盘的次数（轻量组合模式）
    std::atomic<uint64_t> n_evict_saved{0};   // 因「预测会用」而被跳过的淘汰次数
    std::atomic<uint64_t> n_evict_forced{0};  // pass0 找不到非预测候选、被迫进入 pass1 的次数
    std::atomic<uint64_t> n_pred_cached{0};   // arm 时因「目标层已有」而被过滤掉的预测数
    std::atomic<uint64_t> n_used_from_pf{0};  // 主路径用到的专家里，落在**预读区**的次数
                                              // （用完不保留，本层结束就被重填冲掉）
    std::atomic<uint64_t> n_evict_total{0};   // 淘汰总次数
    std::atomic<uint64_t> n_pred_bytes{0};    // worker 实际读进去的字节
    bool ready = false;
    moe_io_pool io_pool;

    ~lookahead_expert_prefetch() { stop(); }

    void init(int32_t slots, int32_t experts, int32_t last_moe,
              std::function<read_result(int, int, int, bool, llama_moe::slot_manager::ticket)> fn, moe_handoff_trace * trace_sink) {
        handoff = trace_sink;
        n_slots = slots;
        n_expert = experts;
        last_moe_layer = last_moe;
        refresh = prefetch_refresh_enabled();
        refresh_schedule.resize((size_t) last_moe + 1);
        static_assert(kMaxDepth == llama_moe::prefetch_schedule::max_reads, "prefetch budget width changed");
        read_fn = std::move(fn);
        const char * profile = std::getenv("LLAMA_MOE_PREFETCH_TIMING");
        timing_enabled = profile && *profile && *profile != '0';
        const char * trace = std::getenv("LLAMA_MOE_PREFETCH_TRACE");
        trace_enabled = timing_enabled && trace && *trace && *trace != '0';
        timings.resize((size_t) last_moe + 1);
        ready = true;

        int want = 0;
        const char * on = std::getenv("LLAMA_MOE_LOOKAHEAD_PREFETCH");
        if (on && on[0] != '\0' && on[0] != '0') {
            want = 8;
            if (const char * d = std::getenv("LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH")) {
                want = atoi(d);
            }
        } else {
            // the mechanism was called FATE before this rename; keep the old spellings loud
            if (std::getenv("LLAMA_MOE_FATE") || std::getenv("LLAMA_MOE_FATE_DEPTH")) {
                moe_log("lookahead-prefetch: off, and LLAMA_MOE_FATE* is no longer read; "
                        "use LLAMA_MOE_LOOKAHEAD_PREFETCH[=_DEPTH]");
            } else {
                moe_log("lookahead-prefetch: off (LLAMA_MOE_LOOKAHEAD_PREFETCH=%s)", on ? on : "unset");
            }
        }
        {
            const char * rs = std::getenv("LLAMA_MOE_PREFETCH_READ");
            read_n = rs ? std::atoi(rs) : -1;   // -1 = 跟随 depth
        }
        // 跨层流水：队列里允许多少个 job 同时在飞、多少个常驻读线程。
        {
            const char * q = std::getenv("LLAMA_MOE_PREFETCH_QUEUE");
            const int v = q ? std::atoi(q) : 0;
            queue_cap = (v > 0 && v <= 64) ? v : 4;
            // 预读线程数可以**独立于**主路径的 io_threads 调。
            // 动机：设备是单一串行资源，预读线程越多，主路径的同步读排得越靠后
            // （§4.46 的 75% late_jobs 就是这么来的）。调小它能把时间还给主路径。
            const char * w = std::getenv("LLAMA_MOE_PREFETCH_WORKERS");
            const int vw = w ? std::atoi(w) : 0;
            n_worker = (vw > 0 && vw <= 64) ? vw : moe_ssd_io_threads();
        }
        set_depth(want);
        if (read_n < 0 || read_n > depth) {
            read_n = depth;                     // 默认与 depth 一致（旧行为）
        }
    }

    void set_depth(int32_t want) {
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
                for (int32_t i = 0; i < n; ++i) workers.emplace_back([this]() { worker_loop(); });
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

    void stop() {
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

    void drain() {
        if (!enabled) {
            return;
        }
        std::unique_lock<std::mutex> lk(mtx);
        cv_done.wait(lk, [this]() { return queue.empty() && jobs.empty(); });
        arm_layer = -1;
        arm_n = 0;
    }

    void report() const {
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

    void reset() {
        std::lock_guard<std::mutex> lk(mtx);
        arm_layer = -1;
        arm_n = 0;
    }

    void observe_demand(int layer, uint64_t epoch, int rows) {
        if (refresh) cancel_refresh_tasks([&](const task & t) {
            return llama_moe::prefetch_schedule::due(t.epoch, t.layer, epoch, layer);
        }, true);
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

    // Call only after stop(): the final in-flight job must be included.
    void report_completed() const {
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

    void take(int32_t layer, std::vector<hit> & out) {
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

    // Queue bookkeeping never calls the layer authority while mtx is held.
    // A removed task remains in remaining until its exact queued ticket has
    // been cancelled, just as a popped worker remains counted until return.
    void finish_refresh_task_locked(const task & t) {
        auto it = jobs.find(t.job);
        if (it == jobs.end() || it->second.remaining <= 0) throw std::logic_error("unbalanced refreshed prefetch job");
        if (--it->second.remaining) return;
        const auto done = it->second;
        jobs.erase(it); --pending_jobs;
        if (timing_enabled) ++timings[(size_t) done.layer].jobs;
        if (handoff) handoff->emit("JOB_DONE", {t.job, done.epoch, done.layer, done.rows, "prefetch", 0, "window"});
        cv_done.notify_all();
    }

    template<class Predicate> void cancel_refresh_tasks(Predicate obsolete, bool expired) {
        std::vector<task> removed;
        {
            std::lock_guard<std::mutex> lock(mtx);
            if (std::none_of(queue.begin(), queue.end(), [&](const task & t) { return t.request && obsolete(t); })) return;
            // Reserve before the first erase: allocation failure must not leave
            // an unowned removed task contributing to job.remaining forever.
            removed.reserve(queue.size());
            for (auto it = queue.begin(); it != queue.end();) {
                if (!it->request || !obsolete(*it)) { ++it; continue; }
                removed.push_back(*it); it = queue.erase(it);
            }
        }
        std::exception_ptr error;
        for (const auto & t : removed) {
            bool cancelled = false;
            try { cancelled = cancel_fn(t.layer, t.request); }
            catch (...) { if (!error) error = std::current_exception(); }
            std::lock_guard<std::mutex> lock(mtx);
            if (cancelled) {
                refresh_schedule.refund(t.layer, t.epoch, t.expert);
                ++refresh_cancelled; if (expired) ++refresh_expired;
            }
            auto & job = jobs.at(t.job);
            for (int k = 0; k < job.n; ++k) if (job.expert[k] == t.expert) {
                std::move(job.expert + k + 1, job.expert + job.n, job.expert + k);
                --job.n; break;
            }
            if (handoff) handoff->emit(expired ? "REFRESH_EXPIRE" : "REFRESH_CANCEL",
                handoff_request({t.job, t.epoch, t.layer, t.rows, "prefetch", 0, "window"}, t.request),
                t.expert, t.request.slot, cancelled ? 0 : -1);
            finish_refresh_task_locked(t);
        }
        if (error) std::rethrow_exception(error);
    }

    std::vector<int32_t> refreshed_predictions(int32_t layer, uint64_t epoch) {
        std::vector<int32_t> out;
        refreshed_predictions_into(layer, epoch, out);
        return out;
    }

    void refreshed_predictions_into(int32_t layer, uint64_t epoch, std::vector<int32_t> & out) {
        std::lock_guard<std::mutex> lock(mtx);
        const auto * p = refresh_schedule.find(layer, epoch);
        if (p) {
            out.assign(p->experts.begin(), p->experts.begin() + p->spent);
        } else {
            out.clear();
        }
    }

    bool arm_refreshed(int32_t layer, const std::vector<int32_t> & pred, uint64_t epoch, int rows, bool near) {
        auto context = moe_handoff_context{0, epoch, layer, rows, "prefetch", 0, "window"};
        moe_handoff_arm_span arm_span(handoff, context);
        {
            std::lock_guard<std::mutex> lock(mtx);
            if (near) {
                if (!refresh_schedule.refine(layer, epoch)) return false;
                ++refresh_near_updates;
            } else {
                if (!refresh_schedule.begin(layer, epoch, read_n)) return false;
                ++refresh_plans;
            }
            if (handoff) handoff->emit(near ? "REFRESH_NEAR" : "REFRESH_PLAN", context, -1, -1,
                refresh_schedule.allowance(layer, epoch, near));
        }
        if (near) cancel_refresh_tasks([&](const task & t) {
            return t.epoch == epoch && t.layer == layer && std::find(pred.begin(), pred.end(), t.expert) == pred.end();
        }, false);

        std::unique_lock<std::mutex> lock(mtx);
        const int32_t limit = refresh_schedule.allowance(layer, epoch, near);
        if (!enabled || quit || !limit || pred.empty()) return true;
        if (handoff) handoff->emit("ARM_ATTEMPT", context);
        auto existing = std::find_if(jobs.begin(), jobs.end(), [&](const auto & entry) {
            return entry.second.to_window && entry.second.layer == layer && entry.second.epoch == epoch;
        });
        const bool new_job = existing == jobs.end();
        if (new_job && pending_jobs >= std::max(1, queue_cap)) {
            ++n_arm_skipped;
            if (handoff) handoff->emit("ARM_SKIP", context, -1, -1, pending_jobs);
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
                throw;
            }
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
            lock.unlock(); cv_go.notify_all();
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

    bool arm_managed(int32_t layer, const std::vector<int32_t> & pred, uint64_t epoch, int rows) {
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
                throw;
            }
            jobs.at(id).remaining = count;
            if (!count) {
                jobs.erase(id); --pending_jobs;
                if (handoff) handoff->emit("JOB_DONE", context);
                cv_done.notify_all();
            }
            if (timing_enabled) { timings[(size_t) layer].epoch = epoch; timings[(size_t) layer].arm_ns = job.arm_ns; }
            ++n_armed;
            lock.unlock(); cv_go.notify_all();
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

    void arm(int32_t layer_next, const std::vector<int32_t> & pred, uint64_t epoch, int rows) {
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
        if (timing_enabled) {
            auto & t = timings[(size_t) layer_next];
            t.epoch = epoch;
            t.arm_ns = job.arm_ns;
        }
        n_armed.fetch_add(1, std::memory_order_relaxed);
        lk.unlock();
        cv_go.notify_all();
    }

    /// MERGE_PREFETCH=0 的单专家旧路径。原样保留读顺序 / 计数 / trace，
    /// 不引入任何 batch 分配，保证默认行为（含热路径开销）不变。
    void run_single(const task & t) {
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

    /// 常驻读线程：从 FIFO 取一个 (层, 专家)，读进目标层窗口并发布。
    /// 并发度由线程数决定（默认 = LLAMA_MOE_IO_THREADS），不再是「每 job 现开 n 个线程」。
    ///
    /// R4a：`LLAMA_MOE_MERGE_PREFETCH=1|2` 时，在锁内把 queue 里**同层、同 epoch、
    /// 同落点**的 task 一起取走，交给 read_batch_fn。这样同一预测批次（同一
    /// lookahead step）的请求能一次规划；不会跨层、不会跨 phase（queue 里只有
    /// prefetch task）。mode=0 时仍只取一个，逐专家读、读顺序逐字节不变。
    void worker_loop() {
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
            }

            const int64_t start_ns = timing_enabled ? now_ns() : 0;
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
};

struct llama_moe_slot_runtime::impl {
    struct binding {
        ggml_tensor * tensor = nullptr;
        const llama_moe_experts_entry * entry = nullptr;
    };

    // 一次读取要用的「打包视图」：prefill 和 decode 各有自己的一套张量与文件布局。
    // 抽出来是为了让 read_expert_directv 能按阶段选，不用复制读取逻辑。
    struct pack_view {
        const std::vector<binding> * bindings = nullptr;
        const std::vector<size_t>  * order    = nullptr;
        size_t base = 0;
        size_t stride = 0;
        std::string path;
        bool ok = false;

        bool valid() const { return ok && bindings && order; }
    };

    struct pending_install {
        int32_t expert = -1;
        int32_t slot = -1;
        llama_moe::slot_manager::ticket request;
        uint64_t io_id = 0;
        bool retry = false;
    };

    struct layer_state {
        bool enabled = false;
        bool pack_ok = false;
        int32_t window_start = 0;   // 本层 decode 窗口的起始 slot（0 表示未启用窗口）
        /// 本层窗口的**总宽度**（缓存区 c_il + 预读暂存区 K）。各层可不同 ——
        /// 见 llama_model::moe_layer_windows()：热层给大、冷层给小。
        /// window_start 恒为 0（每层有自己的 decode 张量，slot 空间就是 [0, width)）。
        int32_t window_width = 0;
        size_t pack_base = 0;
        size_t pack_bytes = 0;
        size_t pack_stride = 0;
        std::string pack_path;
        std::vector<binding> bindings;
        std::vector<size_t> pack_order; // bindings sorted by file offset, i.e. experts packed order

        // decode 专用的一套（每层独立窗口，ne[2] = c）。prefill 用上面那套。
        bool dec_pack_ok = false;
        size_t dec_pack_base = 0;
        size_t dec_pack_stride = 0;
        std::string dec_pack_path;
        std::vector<binding> dec_bindings;
        std::vector<size_t> dec_pack_order;

        /// 预读成功发布进本窗口的次数（诊断用；与 n_hits 的区别是后者统计的是
        /// 主路径命中，这里统计 worker 的产出）。
        uint64_t n_prefetch_published = 0;
        std::vector<int32_t> slot_to_expert;
        std::vector<int32_t> expert_to_slot;
        /// 逻辑 expert id -> 打包文件里的 position（identity 时是 0..n-1）。
        /// **只有文件 offset 用它**；slot/LRU/router 仍然全部用逻辑 id。
        std::vector<int32_t> expert_to_pos;
        std::vector<uint64_t> slot_age;
        std::vector<uint8_t> protected_experts;
        /// Persistently pinned hot experts (`LLAMA_MOE_PREWARM`, unless
        /// `LLAMA_MOE_PREWARM_PIN=0`). Unlike `protected_experts` (cleared every
        /// step), these are never evicted, so the resident hot set stays put.
        std::vector<uint8_t> pinned_experts;
        bool dec_warmed_once = false;
        /// True when this layer's decode window physically overlaps the shared
        /// prefill bank(s) in the same base buffer (only early layers under
        /// phase_reuse=1). Non-overlapping layers retain prefill-warm and
        /// prefill RAM-hit acceleration even when phase_reuse=1.
        bool dec_overlaps_prefill = false;
        uint64_t age = 0;
        std::mutex mutex;
        std::unique_ptr<llama_moe::slot_manager> manager;
        std::vector<llama_moe::slot_manager::result> requests;

        // Reusable per-layer scratch buffers for process() (main graph thread only)
        // to eliminate per-layer heap alloc/free churn across 40 layers every decode step.
        std::vector<int32_t> scratch_experts;
        std::vector<int32_t> scratch_slots;
        std::vector<uint8_t> scratch_requested;
        std::vector<uint8_t> scratch_keep;
        std::vector<int32_t> scratch_pred_in;
        std::vector<pending_install> scratch_pending;
        std::vector<int32_t> scratch_all_ids;
        std::vector<int32_t> scratch_pred_out;
        std::vector<uint8_t> scratch_pred_seen;
        std::vector<int32_t> scratch_need_read;
        std::vector<int32_t> scratch_armed;
        std::vector<int32_t> scratch_used;
    };
    struct map_userdata {
        llama_moe_slot_runtime * runtime = nullptr;
        int layer = -1;
    };

    moe_io_pool io_pool;
    moe_io_pool warm_pool{4};
    moe_io_pool ram_hit_pool{4};

    struct install_timing {
        int n = 0;
        int n_th = 0;
        bool pack = false;
        int64_t wall_ns = 0;
        int64_t pread_sum_ns = 0;
        int64_t pread_max_ns = 0;
        size_t bytes = 0;
        // Q4 I/O 计时（见 llama-moe-io-timing.h）。旧字段语义不变：
        // pread_sum_ns/pread_max_ns 仍是“每个读单元 elapsed”的和/最大值。
        int64_t unit_total_sum_ns = 0;
        int64_t unit_total_max_ns = 0;
        int64_t pread_seg_sum_ns = 0;
        int64_t pread_seg_max_ns = 0;
        int64_t copy_seg_sum_ns = 0;
        int64_t copy_seg_max_ns = 0;
        int64_t upload_seg_sum_ns = 0;
        uint64_t pread_calls = 0;
        uint64_t pread_bytes = 0;
        uint64_t copy_bytes = 0;
        uint64_t direct_ok = 0;
        uint64_t direct_fallback = 0;
        uint64_t units = 0;
    };

    // 「合并相邻专家读」可行性统计。见 accumulate_runs() 的注释。
    struct run_stats {
        int n          = 0;   // 物理连续段总数（按 expert_to_pos 排序后数）
        int syscalls   = 0;   // 按 MERGE_MAX_EXPERTS 切段后的 preadv 次数（MERGE=2 的投影）
        int experts    = 0;   // 落在段里的专家数（应等于 miss 总数）
        int max        = 0;   // 最长段
        int ok_n       = 0;   // 段内 slot 也连号的段数（统计口径的零拷贝合并）
        int ok_ex      = 0;   // 这些段覆盖的专家数
        int scatter_n  = 0;   // slot 不连号、需 scratch 中转的段数
        int scatter_ex = 0;
    };

    struct ubatch_acc {
        int n_tokens = 0;
        int n_used = 0;
        int n_layers = 0;
        int unique_sum = 0;
        int miss_sum = 0;
        int n_th = 0;
        int pack_layers = 0;
        int64_t wall_ns = 0;
        int64_t pread_sum_ns = 0;
        size_t bytes = 0;
        run_stats runs;
        // Q4 I/O 计时：本图所有 MoE 层的累计/逐层 max 之和。
        int64_t unit_total_sum_ns = 0;
        int64_t sum_layer_max_read_ns = 0;
        int64_t sum_layer_max_pread_ns = 0;
        int64_t sum_layer_max_copy_ns = 0;
        uint64_t pread_calls = 0;
        uint64_t pread_bytes = 0;
        uint64_t copy_bytes = 0;
        uint64_t units = 0;
    };

    struct io_stats {
        std::atomic<uint64_t> n_miss{0};
        std::atomic<uint64_t> n_bytes{0};
        std::atomic<int64_t>  pread_ns{0};
    };

    /// Q4 I/O 计时全局累计：只在 q4_io_timing_enabled() 时更新，每读单元一次。
    struct io_direct_stats {
        std::atomic<uint64_t> pread_calls{0};
        std::atomic<uint64_t> pread_bytes{0};
        std::atomic<uint64_t> copy_bytes{0};
        std::atomic<uint64_t> direct_ok{0};
        std::atomic<uint64_t> direct_fallback{0};
        std::atomic<uint64_t> buffered_ok{0};
        std::atomic<int64_t>  pread_ns{0};
        std::atomic<int64_t>  copy_ns{0};
        std::atomic<int64_t>  upload_ns{0};
    };

    // R3 合并读的实际执行计数（不是可行性估计）：MERGE=2 时每次合并读记一条。
    std::atomic<uint64_t> n_merge_runs{0};
    std::atomic<uint64_t> n_merge_experts{0};
    std::atomic<uint64_t> n_merge_zerocopy{0};
    std::atomic<uint64_t> n_merge_scatter{0};
    std::atomic<uint64_t> n_merge_fallback_runs{0};   // 非 managed 合并失败后逐专家重读的 unit 数

    // R4a 预读合并：投影计数（MERGE_PREFETCH>=1）与真实执行计数（=2）。
    std::atomic<uint64_t> pf_proj_runs{0};
    std::atomic<uint64_t> pf_proj_syscalls{0};
    std::atomic<uint64_t> pf_proj_experts{0};
    std::atomic<uint64_t> pf_proj_zerocopy{0};
    std::atomic<uint64_t> pf_proj_scatter{0};
    std::atomic<uint64_t> pf_exec_runs{0};
    std::atomic<uint64_t> pf_exec_experts{0};
    std::atomic<uint64_t> pf_exec_zerocopy{0};
    std::atomic<uint64_t> pf_exec_scatter{0};
    std::atomic<uint64_t> pf_exec_fallback{0};
    std::atomic<uint64_t> pf_exec_saved{0};

    /// 每层「下一步预测会用到的专家」列表，由上一层 arm() 写入、本层 process() 消费。
    /// 用途是**零 I/O 成本**地改进淘汰：预测会用的条目不该被换出去。
    /// 每层**被 arm 的那份预测**（保护集，见 process() 的写入处注释）
    std::vector<std::vector<int32_t>> predicted;
    /// 每层紧邻上一层给出的预测（recall 更高，只作额外淘汰提示）
    std::vector<std::vector<int32_t>> pred_hint;
    /// pred_hist[L] = 给层 L 的所有预测，元素是 (提交它的层号, 专家列表)。
    /// 因为 horizon>1 时同一层会被 K 个不同来源各预测一次（层 L-1 猜它、L-2 也猜它…），
    /// 只留最新那份就没法算 recall(k) —— 所以这里保留全部，到层 L 执行时逐条结算。
    std::vector<std::vector<std::pair<int32_t, std::vector<int32_t>>>> pred_hist;
    std::vector<size_t> pred_hist_len;
    uint64_t recall_hit[9]  = {};
    uint64_t recall_pred[9] = {};
    std::mutex pred_mtx;

    // 整个进程的完整 I/O 计量（主路径 + 预读），见 readv_span。
    std::atomic<uint64_t> io_bytes_all{0};
    /// 预读 publish 时 slot 已不属于本专家的次数（应为 0；非 0 = slot 空间混用）
    std::atomic<uint64_t> n_slot_collision{0};
    /// horizon 被按实际块数夹紧的**本 runtime 实例累计次数**（不是全进程；全进程共享的
    /// 只有下面日志限流用的 static clamp_logs 那 16 条额度）。收尾打 horizon-clamp-summary。
    std::atomic<uint64_t> g_n_horizon_clamped{0};
    /// LLAMA_MOE_VERIFY_SLOT 的自检计数
    std::atomic<uint64_t> n_verify_ok{0};
    std::atomic<uint64_t> n_verify_bad{0};
    std::atomic<uint64_t> io_calls_all{0};
    io_direct_stats io_direct;
    // 每张图（round）的起止快照，见 process()。
    bool     io_round_active = false;
    int64_t  io_round_begin_ns = 0;
    q4_self_io io_round_self_start;
    uint64_t io_round_start_pread_calls = 0;
    uint64_t io_round_start_pread_bytes = 0;
    uint64_t io_round_start_copy_bytes = 0;
    uint64_t io_round_start_direct_ok = 0;
    uint64_t io_round_start_direct_fallback = 0;
    uint64_t io_round_start_io_bytes = 0;
    uint64_t io_round_start_io_calls = 0;
    uint64_t last_io_bytes = 0;
    uint64_t last_io_calls = 0;
    int64_t last_io_flush_ns = now_ns();
    // 「图执行期间的专家管理耗时」累计，见 add_process_ns。
    std::atomic<int64_t> process_ns{0};
    // 诊断：把 process() 内部再拆三层，用来定位「记账 3.5 → 19.5 ms」那笔异常。
    // 三者的和是 process_ns 的子集，差值就是其余部分（分配、淘汰、统计等）。
    std::atomic<int64_t> readids_ns{0};
    std::atomic<int64_t> install_ns{0};
    std::atomic<int64_t> writeids_ns{0};
    // 诊断：各层「用到的专家并集」大小之和（= 图里真正要做的 (行,专家) matvec 次数）。
    // 用来区分 ε 是「按并集大小（kernel 次数）」还是「按字节」增长。
    std::atomic<int64_t> unique_sum{0};
    // 诊断：逐层 miss 累计（只统计 decode 步）。用来判断「每层均匀 1.x 个」还是
    // 「少数层很多」—— 前者意味着 40 次串行等待，后者只需解决几层。
    std::vector<uint64_t> miss_per_layer;
    /// miss 在 selected_experts（按分数降序）里的**位置**直方图。
    /// 用来判断能否用「固定尾部预留」代替排序：
    /// 若 miss 集中在末尾几位，就把末尾几位划成第二组，求和顺序不变（可保逐字节一致）。
    /// A2：每层 MoE 的 n_expert_used 里，**末尾**这么多位置允许延后读取。
    ///
    /// 动机：miss 高度集中在分数顺序的末尾（实测 0:0.03 ... 7:0.22）。把这些位置
    /// 的缺失专家延后到「前面那些已驻留专家算完之后」再读，读就与 GPU 计算重叠了。
    /// 固定按位置切（而不是按是否驻留排序切）能保持求和顺序不变 → 输出逐字节一致。
    int32_t matmul_split = 0;

    /// 每层被延后读取的 (expert, slot)，由 phase A 写入、phase B 消费。
    std::vector<std::vector<pending_install>> deferred;

    uint64_t miss_pos[16] = {};
    uint64_t miss_pos_steps = 0;
    uint64_t miss_per_layer_steps = 0;
    int64_t last_process_ns = 0;
    // pmgmt 子项增量基线：只在 flush_ubatch() 里读/更新，与 last_process_ns 同一位置。
    int64_t last_install_ns = 0;
    int64_t last_readids_ns = 0;
    int64_t last_writeids_ns = 0;
    uint64_t last_flush_idx = 0;
    // 预读诊断字段的增量基线，见 flush_ubatch。
    uint64_t last_arm_skipped = 0;
    uint64_t last_wait_count = 0;
    int64_t  last_wait_ns = 0;
    uint64_t last_pred_read = 0;
    uint64_t last_pf_hits = 0;
    uint64_t last_pf_pub = 0;
    uint64_t last_pf_proj_runs = 0;
    uint64_t last_pf_proj_syscalls = 0;

    explicit impl(const llama_model & model) :
        model(model),
        n_expert((int32_t) model.hparams.n_expert),
        n_slots(model.moe_slot_bank_size()),
        layers(model.layers.size()),
        predicted(model.layers.size()),
        pred_hint(model.layers.size()),
        deferred(model.layers.size()),
        miss_per_layer(model.layers.size(), 0),
        userdata(model.layers.size()) {
        for (size_t il = 0; il < model.layers.size(); ++il) {
            auto & state = layers[il];
            const auto & layer = model.layers[il];

            bind(state, layer.ffn_gate_up_exps, n_slots);
            bind(state, layer.ffn_gate_exps,    n_slots);
            bind(state, layer.ffn_up_exps,      n_slots);
            bind(state, layer.ffn_down_exps,    n_slots);

            if (state.bindings.empty()) {
                continue;
            }
            if (!layer.ffn_down_exps ||
                (!layer.ffn_gate_up_exps && (!layer.ffn_gate_exps || !layer.ffn_up_exps))) {
                throw std::runtime_error(format("incomplete MoE slot bindings for layer %zu", il));
            }

            state.enabled = true;
            if (first_moe_layer < 0) first_moe_layer = (int) il;
            finalize_pack(state);
            state.slot_to_expert.assign(n_slots, kSlotFree);
            state.expert_to_slot.assign(n_expert, kSlotFree);
            state.expert_to_pos.resize((size_t) n_expert);
            for (int32_t expert = 0; expert < n_expert; ++expert) {
                state.expert_to_pos[(size_t) expert] = expert;
            }
            if (const std::vector<int32_t> * order = model.moe_experts_order(state.bindings[0].entry->layer)) {
                if (order->size() != (size_t) n_expert) {
                    throw std::runtime_error(format(
                        "MoE expert order for layer %d has %zu entries, expected %d",
                        state.bindings[0].entry->layer, order->size(), n_expert));
                }
                state.expert_to_pos = *order;
            }
            state.protected_experts.assign(n_expert, 0);
            state.pinned_experts.assign(n_expert, 0);
            state.slot_age.assign(n_slots, 0);
            // window_start 不在这里算 —— decode_window 要到 resolve_decode_window()
            // 才确定，此处还是 0。在那边统一赋值，否则所有层会共用窗口起点 [0, W)，
            // 层间互相覆盖（曾经的实际 bug）。
            userdata[il] = { nullptr, (int) il };
            n_enabled++;
            last_moe_layer = (int) il;
            if (state.pack_ok) {
                n_pack_ok++;
            }
            for (const auto & b : state.bindings) {
                if (b.tensor && b.tensor->view_src) {
                    shared_bank = true;
                    break;
                }
            }
        }
        size_t stride0 = 0;
        if (last_moe_layer >= 0) {
            stride0 = layers[(size_t) last_moe_layer].pack_bytes;
            for (const auto & layer : layers) {
                if (layer.enabled && layer.pack_bytes > 0) {
                    stride0 = layer.pack_bytes;
                    break;
                }
            }
        }
        // Experts loading preadv's the packed expert span straight into its slot, which requires both a
        // packed layout and CPU-addressable slot tensors. Do not guess either, and do not silently fall
        // back to an upload path: private Metal buffers (non-unified memory) expose tensor->data as a
        // virtual address that is not writable from the CPU.
        for (const auto & layer : layers) {
            if (layer.enabled && !layer.pack_ok) {
                throw std::runtime_error(
                    "MoE experts layer is not packed; preadv loading requires gate/up/down contiguous per expert");
            }
            for (const auto & b : layer.bindings) {
                if (!b.tensor->buffer || !ggml_backend_buffer_is_host_addressable(b.tensor->buffer)) {
                    throw std::runtime_error(format(
                        "MoE slot tensor '%s' is not CPU-addressable; preadv loading requires host-visible slots",
                        ggml_get_name(b.tensor)));
                }
            }
        }

        moe_log("init pack=%s pack_layers=%d/%d bank=%d shared=%s experts=%d io_threads=%d stride0=%zu preadv=on park_window=%s",
            n_pack_ok == n_enabled && n_enabled > 0 ? "on" : (n_pack_ok > 0 ? "partial" : "off"),
            n_pack_ok, n_enabled, (int) n_slots, shared_bank ? "on" : "off",
            (int) n_expert, moe_ssd_io_threads(), stride0,
            park_window_enabled() ? "on" : "off");

        // recall(k) 的预测历史：按层存「谁在哪层提交的预测」，到该层执行时逐条结算。
        // 在 init() 里定容，避免塞进 ctor 的初始化列表（那边字段顺序很挤，加一项会触发 -Wreorder-ctor）。
        pred_hist.assign(layers.size(), {});
        pred_hist_len.assign(layers.size(), 0);

        if (moe_o_direct_want()) {
            std::string probe_path;
            for (const auto & st : layers) {
                if (!st.enabled) continue;
                probe_path = !st.dec_pack_path.empty() ? st.dec_pack_path : st.pack_path;
                if (!probe_path.empty()) break;
            }
            if (!probe_path.empty() && probe_o_direct(probe_path)) {
                g_o_direct_ok.store(true, std::memory_order_relaxed);
            }
        }

        lookahead.init((int32_t) n_slots, n_expert, last_moe_layer,
            [this](int layer, int expert, int slot, bool to_window, llama_moe::slot_manager::ticket request) {
                if (to_window && layers[(size_t) layer].manager) return install_managed_prefetch(layer, expert, request);
                if (to_window) {
                    return install_prefetch_into_window(layer, expert);
                }
                read_expert_directv(layers[(size_t) layer], expert, slot);
                return lookahead_expert_prefetch::read_result::published;
            }, handoff_trace.enabled() ? &handoff_trace : nullptr);
        lookahead.read_batch_fn = [this](const std::vector<lookahead_expert_prefetch::task> & batch) {
            return install_prefetch_batch(batch);
        };
        resolve_decode_window();
        {
            const char * e = std::getenv("LLAMA_MOE_MATMUL_SPLIT");
            matmul_split = e ? std::atoi(e) : 0;
            if (matmul_split > 0) {
                moe_log("matmul-split: 末尾 %d 个位置的缺失专家延后读取（读与算重叠）",
                        (int) matmul_split);
            }
        }

        // decode 窗口那一套绑定要等 resolve_decode_window() —— 它依赖 shared_bank
        // 和 last_moe_layer，两者都在上面的层循环里才确定。
        if (decode_window > 0) {
            // 模型侧每层张量的宽度是 c_il + K（缓存区 + 预读暂存区），**按层不同**。
            // 见 qwen35moe.cpp 与 install_prefetch_into_window 的分区说明。
            int n_dec = 0;
            std::string fail;
            for (size_t il = 0; il < model.layers.size() && fail.empty(); ++il) {
                auto & state = layers[il];
                if (!state.enabled) {
                    continue;
                }
                const auto & layer = model.layers[il];
                const std::pair<ggml_tensor *, const char *> fam[4] = {
                    { layer.ffn_gate_up_exps_dec, "gate_up" },
                    { layer.ffn_gate_exps_dec,    "gate"    },
                    { layer.ffn_up_exps_dec,      "up"      },
                    { layer.ffn_down_exps_dec,    "down"    },
                };
                for (int k = 0; k < 4 && fail.empty(); ++k) {
                    if (!fam[k].first) {
                        continue;
                    }
                    try {
                        const int32_t expect = layer_width[il] > 0 ? layer_width[il]
                                                                   : decode_window + prefetch_slots;
                        bind(state, fam[k].first, expect, &state.dec_bindings);
                    } catch (const std::exception & e) {
                        ggml_tensor * t = fam[k].first;
                        fail = format("layer %zu family %s: name=%s ne2=%lld nbytes=%zu "
                                      "win=%d :: %s",
                                      il, fam[k].second, ggml_get_name(t),
                                      (long long) t->ne[2], ggml_nbytes(t),
                                      (int) decode_window, e.what());
                    }
                }
                if (fail.empty() && state.dec_bindings.empty()) {
                    fail = format("layer %zu has no decode tensors", il);
                }
                if (fail.empty()) {
                    finalize_pack(state.dec_bindings, state.dec_pack_order, state.dec_pack_ok,
                                  state.dec_pack_base, state.dec_pack_stride, state.dec_pack_path);
                    n_dec++;
                }
            }
            if (!fail.empty()) {
                // 绑不上就退回共享 bank（那是正确路径），但必须**大声**报出来 ——
                // 静默回退会让人以为窗口生效了，测出来的数是假的。
                moe_log("decode-cache: 绑定失败，回退到共享 bank（窗口关闭）。原因: %s",
                        fail.c_str());
                for (auto & st : layers) {
                    st.dec_bindings.clear();
                    st.dec_pack_order.clear();
                    st.dec_pack_ok = false;
                }
                decode_window = 0;
            } else {
                moe_log("decode-cache: %d 层绑定 decode 张量（每层 %d = cache %d + prefetch %d slot，pack %s）",
                        n_dec, (int) (decode_window + prefetch_slots), (int) decode_window,
                        (int) prefetch_slots, layers[0].dec_pack_ok ? "ok" : "off");

                // Compute exact per-layer physical overlap between decode windows
                // and prefill bank(s) in the same base buffer. Store per-tensor
                // intervals (never merge across gaps between distinct families or
                // quant groups sharing one ggml_backend_buffer_t).
                std::unordered_map<ggml_backend_buffer_t, std::vector<std::pair<uintptr_t, uintptr_t>>> pf_ranges;
                for (const auto & st : layers) {
                    if (!st.enabled) continue;
                    for (const auto & b : st.bindings) {
                        if (!b.tensor || !b.tensor->buffer || !b.tensor->data) continue;
                        const uintptr_t lo = (uintptr_t) b.tensor->data;
                        const uintptr_t hi = lo + ggml_nbytes(b.tensor);
                        auto & vec = pf_ranges[b.tensor->buffer];
                        if (std::find(vec.begin(), vec.end(), std::make_pair(lo, hi)) == vec.end()) {
                            vec.emplace_back(lo, hi);
                        }
                    }
                }
                int n_overlap = 0;
                for (auto & st : layers) {
                    if (!st.enabled) continue;
                    st.dec_overlaps_prefill = false;
                    for (const auto & db : st.dec_bindings) {
                        if (!db.tensor || !db.tensor->buffer || !db.tensor->data) continue;
                        auto it = pf_ranges.find(db.tensor->buffer);
                        if (it == pf_ranges.end()) continue;
                        const uintptr_t lo = (uintptr_t) db.tensor->data;
                        const uintptr_t hi = lo + ggml_nbytes(db.tensor);
                        for (const auto & iv : it->second) {
                            if (lo < iv.second && hi > iv.first) {
                                st.dec_overlaps_prefill = true;
                                break;
                            }
                        }
                        if (st.dec_overlaps_prefill) break;
                    }
                    if (st.dec_overlaps_prefill) n_overlap++;
                }
                if (n_overlap > 0) {
                    moe_log("decode-cache: phase-reuse overlap=%d/%d layers (%d disjoint layers keep prefill-warm & RAM-hit)",
                            n_overlap, n_dec, n_dec - n_overlap);
                }
            }
        }
        sweep_init();
        prewarm_init();
        // 必须在 prewarm_init() 之后：pins 会影响「最坏并集还装不装得下」。
        resolve_live_union_rows();
        try { init_slot_managers(); init_io_admission(); init_h1_front(); init_prefetch_refresh(); }
        catch (...) { lookahead.stop(); if (io_budget) io_budget->close(); throw; }
    }

    bool managers_active() const {
        return first_moe_layer >= 0 && layers[(size_t) first_moe_layer].manager != nullptr;
    }

    void init_slot_managers() {
        pf_probation = pf_probation_enabled();
        if (pf_probation && (!slot_manager_enabled() || decode_window <= 0 || matmul_split > 0 || first_moe_layer < 0)) {
            throw std::runtime_error("LLAMA_MOE_PF_PROBATION requires LLAMA_MOE_EXPERT_READY=1, decode window and matmul_split=0");
        }
        if (!slot_manager_enabled() || decode_window <= 0 || matmul_split > 0) return;
        for (auto & st : layers) {
            if (!st.enabled) continue;
            if (st.window_start != 0) throw std::runtime_error("managed MoE requires layer-local window indices");
            const int32_t persistent = (int32_t) std::count(st.pinned_experts.begin(), st.pinned_experts.end(), (uint8_t) 1);
            const int32_t cache = st.window_width - prefetch_slots;
            const int32_t worst_selected = std::min(n_expert - persistent,
                window_max_rows * (int32_t) model.hparams.n_expert_used);
            // Keep the existing K writer reserve even for a unified window.
            // Strict permanent pins cannot consume the demand safety margin.
            //
            // **live-union 例外**：它已经把批宽夹到「最坏并集 + pins <= 物理宽度」，
            // 并且在运行期会先淘汰 LRU、再让预读让位；此时 demand 合法地可以使用
            // 预读暂存区那 K 格（统一 LRU），所以闸门要用 demand_capacity 而不是 c。
            // 闸门本身保留 —— 它防的是 pin 预算把 demand 挤死（那是真会抛的）。
            const int32_t cap = live_union_active && prefetch_unified ? demand_capacity(st) : cache;
            if (persistent + worst_selected > cap) {
                throw std::runtime_error(format("slot-manager: permanent pin budget %d plus worst selected %d exceeds %s %d; reduce prewarm pins",
                    persistent, worst_selected, live_union_active && prefetch_unified ? "live-union capacity" : "cache", cap));
            }
            static const auto evict = evict_policy_from_env();
            static const auto evict_layers = evict_layers_from_env();
            static bool evict_logged = false;
            if (!evict_logged) {
                evict_logged = true;
                auto name = [](std::pair<llama_moe::slot_manager::evict_policy, uint32_t> p) {
                    return p.first == llama_moe::slot_manager::evict_policy::lfu
                        ? (p.second ? format("lfu<%u>", p.second) : std::string("lfu")) : std::string("lru");
                };
                std::string layers_dist;
                if (!evict_layers.empty()) {
                    size_t n_lfu = 0;
                    for (const auto & kv : evict_layers) if (kv.second.first == llama_moe::slot_manager::evict_policy::lfu) ++n_lfu;
                    layers_dist = format("，按层覆盖 %zu 层（其中 %zu 层 lfu）", evict_layers.size(), n_lfu);
                }
                moe_log("evict-policy: 全局 %s%s", name(evict).c_str(), layers_dist.c_str());
            }
            const size_t layer_ix = (size_t) (&st - layers.data());
            const auto override_it = evict_layers.find((int32_t) layer_ix);
            const auto evict_here = override_it != evict_layers.end() ? override_it->second : evict;
            st.manager.reset(new llama_moe::slot_manager(st.mutex, n_expert, st.window_width,
                st.window_width - prefetch_slots, prefetch_unified, prefetch_slots, pf_probation,
                evict_here.first, evict_here.second));
            st.requests.resize((size_t) n_expert);
            for (int32_t e = 0; e < n_expert; ++e) st.manager->set_persistent(e, st.pinned_experts[(size_t) e] != 0);
        }
        lookahead.layer_mutex_fn = [this](int layer) -> std::mutex * {
            return &layers[(size_t) layer].mutex;
        };
        lookahead.enqueue_unlocked_fn = [this](int layer, int expert, uint64_t epoch, uint64_t job, int rows) {
            auto & st = layers[(size_t) layer];
            const auto r = st.manager->enqueue(expert, {epoch, job});
            const auto context = handoff_request({job, epoch, layer, rows, "prefetch", 0, "window"}, r.request);
            handoff_trace.emit(r.action == llama_moe::slot_manager::outcome::created ? "REQUEST_ENQUEUED" :
                               r.action == llama_moe::slot_manager::outcome::coalesced ? "ENQUEUE_COALESCE" : "ENQUEUE_SELECTED_SKIP",
                               context, expert, r.request.slot, (int32_t) r.action);
            if (r.action == llama_moe::slot_manager::outcome::coalesced) ++manager_coalesced;
            return r;
        };
        lookahead.enqueue_fn = [this](int layer, int expert, uint64_t epoch, uint64_t job, int rows) {
            auto & st = layers[(size_t) layer];
            std::lock_guard<std::mutex> lock(st.mutex);
            return lookahead.enqueue_unlocked_fn(layer, expert, epoch, job, rows);
        };
        lookahead.cancel_fn = [this](int layer, llama_moe::slot_manager::ticket request) {
            auto & st = layers[(size_t) layer];
            std::lock_guard<std::mutex> lock(st.mutex);
            const bool cancelled = st.manager->cancel_queued(request);
            if (cancelled) handoff_trace.emit("REQUEST_CANCELLED",
                handoff_request({0, 0, layer, 0, "control", 0, "window"}, request), request.expert, request.slot);
            return cancelled;
        };
    }

    struct io_trace_payload {
        moe_handoff_context context;
        int32_t slot = -1, needed_count = 0;
    };

    static void observe_io_admission(void * data, const llama_moe::io_admission::observation & event) noexcept {
        auto & owner = *static_cast<impl *>(data);
        const auto & payload = *static_cast<const io_trace_payload *>(event.payload);
        auto context = payload.context;
        if (event.request.expert >= 0) {
            context.layer = event.request.layer; context.binding = event.request.binding; context.generation = event.request.generation;
        }
        using action = llama_moe::io_admission::action;
        const char * name = event.event == action::wait ? "IO_ADMIT_WAIT" : event.event == action::grant ? "IO_ADMIT_GRANT" :
            event.event == action::release ? "IO_ADMIT_RELEASE" : event.event == action::cancel ? "IO_ADMIT_CANCEL" :
            event.event == action::boost ? "IO_ADMIT_BOOST" : event.event == action::needed_begin ? "IO_NEEDED_SCOPE_BEGIN" : "IO_NEEDED_SCOPE_END";
        moe_handoff_detail detail;
        detail.admit_seq = event.sequence;
        detail.admit_class = event.category == llama_moe::io_admission::priority::background ? "background" :
            event.category == llama_moe::io_admission::priority::needed_prefetch ? "needed_prefetch" : "demand";
        detail.admit_active = event.active; detail.admit_waiters = event.waiting; detail.admit_capacity = event.capacity;
        owner.handoff_trace.emit(name, context, event.request.expert, payload.slot, payload.needed_count, 0, {}, detail);
    }

    void init_io_admission() {
        const uint32_t limit = expert_io_budget();
        if (!limit) return;
        if (!managers_active() || matmul_split > 0) {
            throw std::runtime_error("LLAMA_MOE_EXPERT_IO_BUDGET requires LLAMA_MOE_EXPERT_READY=1, decode window and matmul_split=0");
        }
        io_needed_snapshot.resize((size_t) n_expert);
        io_budget.reset(new llama_moe::io_admission(limit, (size_t) n_expert,
            handoff_trace.enabled() ? observe_io_admission : nullptr, this));
        moe_log("io-budget: enabled=1 limit=%u scope=ready-window", limit);
    }

    void init_h1_front() {
        h1_front = h1_front_enabled();
        if (!h1_front) return;
        if (!managers_active() || matmul_split > 0 || !lookahead.enabled || !lookahead.window_mode || lookahead.read_n <= 0 || io_budget) {
            throw std::runtime_error("LLAMA_MOE_PREFETCH_H1_FRONT requires Ready window, split=0, active prefetch/read>0 and IO budget=0");
        }
        moe_log("h1-front: enabled=1 first_moe_layer=%d (adds H1 only when actual horizon>1)", first_moe_layer);
    }

    void init_prefetch_refresh() {
        if (!lookahead.refresh) return;
        // 判据在 llama-moe-config.h（纯函数）：每个前置条件一位，逐条 host 单测。
        const unsigned missing = llama_moe::config::prefetch_refresh_missing({
            managers_active(), lookahead.window_mode, matmul_split > 0, lookahead.enabled,
            lookahead.read_n, moe_lookahead_horizon(), io_budget != nullptr, h1_front });
        if (missing) {
            throw std::runtime_error(format(
                "LLAMA_MOE_PREFETCH_REFRESH requires Ready window, split=0, horizon>1, prefetch/read>0 and IO budget/H1 front=0 (missing: %s)",
                llama_moe::config::refresh_missing_text(missing).c_str()));
        }
        moe_log("prefetch-refresh: enabled=1 reserve=%d read=%d deadline=epoch-layer", std::min(2, lookahead.read_n), lookahead.read_n);
    }

    /// `data_ready` 只给合并读用：数据已经由一次 preadv 写进 request.slot，这里只补
    /// slot_manager 的读计数/预算记账，不再读盘。
    int64_t read_managed_expert(layer_state & state, llama_moe::slot_manager::ticket request,
                               llama_moe::io_admission::origin origin, bool retry = false,
                               bool data_ready = false,
                               llama_moe_io_span_timing * io_out = nullptr) {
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

    int32_t cached_slot(layer_state & st, int32_t expert, bool window) {
        return window && st.manager ? st.manager->resident_slot(expert) : st.expert_to_slot[(size_t) expert];
    }

    // ── live-union 准入（`LLAMA_MOE_LIVE_UNION`，见 docs/live-union.md）────────────
    //
    // 准入是**纯判定**：只读计数、不动物理槽位。真正的淘汰仍由既有分配器按 LRU
    // 完成（managed: slot_manager 的 choose()；legacy: process() 的两轮挑选），
    // 所以这里没有"淘汰到一半"的中间态，也就不可能半发布。
    //
    // 语义（与 src/llama-moe-live-union.h 的 decide_admission 一一对应）：
    //   capacity  = 本批可用的槽数（= process() 的 alloc_hi - alloc_lo）
    //   inflight  = 在途写者占住的槽（预读认领 / 等待中的 demand）—— 不可淘汰
    //   hold      = 常驻、受保护、且不属于本批的槽（pin/lease/persistent）—— 不可淘汰
    //   evictable = 常驻、不属于本批、可被 LRU 淘汰的槽
    //   avail     = capacity - inflight - hold - evictable
    //             = 空槽 + 「已经驻留着本批成员」的槽
    //   于是 avail + evictable = 本层最多能同时容纳多少个不同专家。
    struct admission_view {
        int32_t capacity = 0, inflight = 0, hold = 0, evictable = 0;
        int32_t avail() const { return std::max<int32_t>(0, capacity - inflight - hold - evictable); }
    };

    /// 必须在持有该层 mutex 时调用（manager 的计数只能锁内读）。
    admission_view live_union_view(const layer_state & st, const std::vector<uint8_t> & requested) const {
        admission_view v;
        v.capacity = demand_capacity(st);
        if (st.manager) {
            const auto o = st.manager->occupancy_of(requested.data());
            v.inflight  = o.loading;
            v.hold      = o.pinned;
            // 常驻但既不受保护、也不属于本批的，就是可淘汰池。manager 里 loading 的
            // 槽 owner 仍存在但状态不是 resident，已被 occupancy_of 排除。
            v.evictable = o.evictable;
            return v;
        }
        const int32_t hi = std::min<int32_t>(st.window_start + v.capacity, (int32_t) st.slot_to_expert.size());
        for (int32_t k = st.window_start; k < hi; ++k) {
            const int32_t e = st.slot_to_expert[(size_t) k];
            if (e == kSlotPending) { ++v.inflight; continue; }   // 预读 worker 已认领、内容未写完
            if (e == kSlotFree)   { continue; }
            if (e < 0 || e >= n_expert) { continue; }
            if (requested[(size_t) e]) { continue; }             // 本批要用：计入 avail
            if (st.pinned_experts[(size_t) e] || st.protected_experts[(size_t) e]) ++v.hold;
            else ++v.evictable;
        }
        return v;
    }

    /// 让**投机**的预读先让位：它可丢，demand 不可丢。
    /// 必须在层锁**外**等 —— worker 发布时会取目标层 mutex，持锁等待就是锁序反转。
    void yield_prefetch(moe_handoff_lock_scope & scope) {
        scope.release();
        lookahead.reset();
        lookahead.drain();
        scope.acquire();
    }

    /// 返回最终判定，并按需打一行 `live-union: ...`。不改任何槽状态。
    llama_moe::admission_decision live_union_admit(const layer_state & st, int layer, int32_t n_rows,
                                                   int32_t union_size, const std::vector<uint8_t> & requested,
                                                   moe_handoff_lock_scope & scope) {
        using decision = llama_moe::admission_decision;
        admission_view v = live_union_view(st, requested);
        decision d = llama_moe::decide_admission(union_size, v.avail(), v.evictable);
        int32_t yielded = -1;
        if (d.v == decision::verdict::bank) {
            // 装不下：先让在途预读收工（in_flight -> 0），再判一次。
            // 这条路径只在「并集贴边 + 预读还在飞」时才会走到，属于合理的让位。
            yielded = v.inflight;
            yield_prefetch(scope);
            v = live_union_view(st, requested);
            d = llama_moe::decide_admission(union_size, v.avail(), v.evictable);
        }
        lu_decisions.fetch_add(1, std::memory_order_relaxed);
        if (yielded >= 0) lu_yield.fetch_add(1, std::memory_order_relaxed);
        if (d.v == decision::verdict::window) lu_window.fetch_add(1, std::memory_order_relaxed);
        else if (d.v == decision::verdict::evict) lu_evict.fetch_add(1, std::memory_order_relaxed);
        else lu_bank.fetch_add(1, std::memory_order_relaxed);
        // 日志：默认（未开 env）一行都不打。开了以后前 8 条全打，之后只打非常规
        // 判定（evict/bank）且最多到 64 条，避免 4 行 verify 每步 40 层刷屏。
        static std::atomic<int> logged{0};
        const int idx = logged.fetch_add(1, std::memory_order_relaxed);
        const bool unusual = d.v != decision::verdict::window || yielded >= 0;
        if (idx < 8 || (unusual && idx < 64)) {
            const std::string verdict = d.v == decision::verdict::window ? "window" :
                d.v == decision::verdict::evict ? format("evict=%d", (int) d.evict) : "bank";
            moe_log("live-union: layer=%d rows=%d union=%d avail=%d -> %s%s",
                    layer, (int) n_rows, (int) union_size, (int) v.avail(), verdict.c_str(),
                    idx == 63 ? "（后续同类日志已节流）" : "");
            if (yielded > 0) {
                moe_log("live-union: layer=%d 预读让位 in_flight=%d -> %d", layer, (int) yielded, (int) v.inflight);
            }
        }
        return d;
    }

    void trace_managed_claim(layer_state & st, const llama_moe::slot_manager::result & r, moe_handoff_context context) {
        if (r.victim) {
            ++manager_evicted;
            handoff_trace.emit("SLOT_EVICT", handoff_request(context, r.victim), r.victim.expert, r.victim.slot);
            if (r.probation_victim) {
                moe_handoff_detail detail; detail.reason = "unused_prefetch";
                handoff_trace.emit("PF_PROBATION_VICTIM", handoff_request(context, r.victim), r.victim.expert, r.victim.slot, 0, 0, {}, detail);
            }
        }
        if (r.action == llama_moe::slot_manager::outcome::promoted) {
            ++manager_promoted;
            moe_handoff_detail detail; detail.related_generation = r.previous.generation;
            handoff_trace.emit("QUEUED_PROMOTION", handoff_request(context, r.request), r.request.expert, r.request.slot, 0, 0, {}, detail);
        }
        if (r.owner) {
            handoff_trace.emit("SLOT_CLAIM", handoff_request(context, r.request), r.request.expert, r.request.slot);
        }
        GGML_UNUSED(st);
    }

    bool finish_managed(layer_state & st, llama_moe::slot_manager::ticket request,
                        moe_handoff_context context, bool success, std::exception_ptr error = {}) {
        const bool accepted = success ? st.manager->complete(request) : st.manager->fail(request, error);
        handoff_trace.emit(success ? "SLOT_READY" : "SLOT_FAILED", handoff_request(context, request),
                           request.expert, request.slot, accepted ? 0 : -1);
        if (!success && accepted) ++manager_failed;
        if (success && !accepted) ++n_slot_collision;
        return accepted;
    }

    lookahead_expert_prefetch::read_result install_managed_prefetch(int layer, int32_t expert, llama_moe::slot_manager::ticket request) {
        auto & st = layers[(size_t) layer];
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
        if (accepted) ++st.n_prefetch_published;
        handoff_trace.emit("PF_PUBLISH_RESULT", context, expert, r.request.slot, accepted ? 1 : 0);
        return accepted ? lookahead_expert_prefetch::read_result::published : lookahead_expert_prefetch::read_result::discarded;
    }

    /// 预读专用：把一个 expert 读进**目标层自己的窗口**（按窗口 LRU 挑 slot）。
    ///
    /// 与 process() 的安装路径共用同一套 slot 选择规则，所以预读的成果对那层来说
    /// 就是一次普通的缓存命中 —— 不需要乒乓区、也不需要事后搬运。
    ///
    /// 调用时机保证安全：预读在层 L-1 的 process() 里 arm、在层 L 的 process()
    /// 开头 take() 处等它结束，所以 worker 动层 L 的窗口时，层 L 没有在跑。
    /// 清空一层缓存的映射表。
    ///
    /// 保留 `kSlotPending`：那是预读 worker 已认领、正在写的 slot。正常路径上
    /// 清空只发生在 prefill→decode 边界（那时没有 worker 在飞），但保留判断更安全
    /// —— 否则会把 worker 的位置标成空闲，主路径分配过去就撞车了。
    static void clear_layer_cache(layer_state & st) {
        for (auto & e : st.slot_to_expert) {
            if (e != kSlotPending) {
                e = kSlotFree;
            }
        }
        // expert_to_slot 不能整体清：pending 的专家此时还没登记，所以直接全清是安全的。
        std::fill(st.expert_to_slot.begin(), st.expert_to_slot.end(), kSlotFree);
    }

    /// 预读：把一个预测专家读进**目标层自己的窗口**，与缓存共用同一片 slot 池。
    ///
    /// 关键设计：**锁内只做「认领 slot」，读盘在锁外，读完再锁内「发布」**。
    ///
    /// 为什么必须这样：以前这个函数从头到尾持着 `st.mutex` 读盘（每次读 ~1ms），
    /// 而主线程的 `process()` 要拿同一把锁 —— 于是主线程被 worker 的读盘挡住，
    /// 实测每 token 白等 43ms。**这才是「缓存与预读互斥」的真正原因**，
    /// 不是两者本质上冲突。
    ///
    /// 认领期间该 slot 标成 `kSlotPending`：主路径分配/淘汰都会跳过它，
    /// 所以主线程既不会覆盖它、也不会误用未写完的内容。
    /// 认领一个槽位并标 `kSlotPending`（内容尚未写入）。**调用方必须已持 st.mutex**。
    ///
    /// `cache_only` 决定从哪一段挑：
    ///   true  → 只在**缓存区** [window_start, window_start + c_il) 里挑（预热用；
    ///           预热的是「会跨 token 复用」的专家，本就该进缓存区）
    ///   false → 在**预读区**里挑（预读用；统一模式下就是整层窗口）
    ///
    /// 返回 -1 = 该专家已在窗口里，或无处可放。
    int32_t claim_slot_in_window(layer_state & st, int32_t expert, bool cache_only,
                                 const moe_handoff_context * trace_context = nullptr) {
        if (decode_window <= 0 || expert < 0 || expert >= n_expert) {
            return -1;
        }
        if (st.expert_to_slot[(size_t) expert] >= 0) {
            return -1;   // 已经在（缓存区或预读区）—— 白读，跳过
        }
        const int32_t w_il = st.window_width > 0 ? st.window_width : (decode_window + prefetch_slots);
        const int32_t c_il = std::max<int32_t>(1, w_il - prefetch_slots);
        const int32_t lo = st.window_start;
        const int32_t hi = cache_only ? st.window_start + c_il
                                      : st.window_start + w_il;
        const int32_t from = cache_only ? lo
                                        : (prefetch_unified ? lo : st.window_start + c_il);

        int32_t slot = -1;
        for (int32_t cand = from; cand < hi; ++cand) {
            if (st.slot_to_expert[(size_t) cand] == kSlotFree) {
                slot = cand;
                break;
            }
        }
        if (slot < 0) {
            uint64_t oldest = UINT64_MAX;
            for (int32_t cand = from; cand < hi; ++cand) {
                if (st.slot_to_expert[(size_t) cand] == kSlotPending) {
                    continue;
                }
                const int32_t resident = st.slot_to_expert[(size_t) cand];
                if (resident >= 0 && (st.protected_experts[(size_t) resident] ||
                                      st.pinned_experts[(size_t) resident])) continue;
                if (st.slot_age[(size_t) cand] < oldest) {
                    oldest = st.slot_age[(size_t) cand];
                    slot = cand;
                }
            }
        }
        if (slot < 0) {
            return -1;
        }
        const int32_t evicted = st.slot_to_expert[(size_t) slot];
        if (trace_context && evicted >= 0) handoff_trace.emit("LEGACY_SLOT_EVICT", *trace_context, evicted, slot);
        if (evicted >= 0) {
            st.expert_to_slot[(size_t) evicted] = kSlotFree;
        }
        st.slot_to_expert[(size_t) slot] = kSlotPending;   // 认领，内容尚未写入
        return slot;
    }

    /// 读完后登记为有效缓存条目。**调用方必须已持 st.mutex**。
    /// 返回是否真的登记（专家在读盘期间被主路径抢先装好时不登记，丢弃这份）。
    bool publish_slot_in_window(layer_state & st, int32_t expert, int32_t slot) {
        // 读盘期间主路径可能已经把同一个专家装好了（它自己读的），那就丢弃这份。
        if (st.expert_to_slot[(size_t) expert] >= 0) {
            st.slot_to_expert[(size_t) slot] = kSlotFree;
            return false;
        }
        // 不变量：publish 的这个 slot 必须仍是**本专家**认领的 kSlotPending。
        // 如果它变成了别的专家的有效条目（slot 空间混用 / 认领被抢），
        // 这里强行写就会覆盖别人的数据 —— 计一次碰撞并放弃，宁可不缓存。
        // 这条检查是评审指出的「乒乓格号被当成窗口偏移」那一类错误的运行时探针。
        if (st.slot_to_expert[(size_t) slot] != kSlotPending) {
            n_slot_collision++;
            return false;
        }
        st.slot_to_expert[(size_t) slot] = expert;
        st.expert_to_slot[(size_t) expert] = slot;
        st.slot_age[(size_t) slot] = ++st.age;
        st.n_prefetch_published++;
        return true;
    }

    static int prefill_warm_rows() {
        const char * value = std::getenv("LLAMA_MOE_PREFILL_WARM_ROWS");
        return value ? std::max(0, std::min(256, std::atoi(value))) : 0;
    }

    static int resolve_prefill_warm_threads(int env_threads, int io_threads, int n_rows, size_t n_jobs) {
        if (n_jobs == 0) {
            return 0;
        }
        const int max_th = std::min(4, std::max(1, io_threads));
        int want = env_threads;
        if (want <= 0) {
            // Auto: throttle to 1 worker on large prefill chunks (>= 256 tokens) so
            // background RAM->RAM warm memcpy does not contend with HTP MUL_MAT_ID for
            // LPDDR5X bandwidth (and avoids spawning 4 OS threads per layer); allow up
            // to 2 threads on shorter prompts so prefill_warm_drain() does not stall.
            want = (n_rows >= 256) ? 1 : 2;
        }
        want = std::min(max_th, std::max(1, want));
        return (int) std::min<size_t>((size_t) want, n_jobs);
    }

    // Preserve recently used prefill experts in the physically separate decode
    // window. The existing prewarm placement path republishes their mappings
    // when decode begins; no extra file reads or expert allocations are needed.
    // Called with the layer mutex held, after all shared-bank reads completed.
    void warm_from_prefill(layer_state & st, int layer, const std::vector<int32_t> & experts,
                           const std::vector<int32_t> & slots, int n_rows) {
        // Copying into overlapping decode views would corrupt live prefill weights.
        if (st.dec_overlaps_prefill) return;
        const int rows = std::min(prefill_warm_rows(), n_rows);
        if (rows <= 0 || !shared_bank || decode_window <= 0 || st.dec_bindings.empty()) return;
        const int capacity = st.window_width - prefetch_slots;
        const size_t ranks = experts.size() / n_rows;
        if (capacity <= 0 || ranks == 0 || experts.size() != slots.size()) return;
        if (st.manager && (st.manager->writers() || st.manager->pins())) return;

        using pack_fn = size_t (*)(void *, const void *, int, int64_t, int64_t);
        struct family_copy { const binding * src; const binding * dst; size_t bytes; };
        std::vector<family_copy> families;
        for (const auto & src : st.bindings) {
            auto dst = std::find_if(st.dec_bindings.begin(), st.dec_bindings.end(),
                [&](const binding & b) { return b.entry == src.entry; });
            if (dst == st.dec_bindings.end()) throw std::runtime_error("prefill warm family missing");
            auto dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(src.tensor->buffer));
            auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            auto pack = reg ? (pack_fn) ggml_backend_reg_get_proc_address(reg, src.entry->compact_q3k ?
                "ggml_backend_pack_moe_expert_compact" : "ggml_backend_pack_moe_expert") : nullptr;
            // This path is specific to the verified Hexagon tiled layout.
            if (!pack) return;
            if (src.tensor->type != dst->tensor->type || src.tensor->ne[0] != dst->tensor->ne[0] ||
                src.tensor->ne[1] != dst->tensor->ne[1] ||
                !ggml_backend_buffer_is_host_addressable(src.tensor->buffer) ||
                !ggml_backend_buffer_is_host_addressable(dst->tensor->buffer)) {
                throw std::runtime_error("prefill warm incompatible family");
            }
            const size_t bytes = pack(nullptr, nullptr, src.tensor->type, src.tensor->ne[0], src.tensor->ne[1]);
            if (!bytes) throw std::runtime_error("prefill warm unsupported type");
            const uintptr_t src_begin = (uintptr_t) src.tensor->data;
            const uintptr_t dst_begin = (uintptr_t) dst->tensor->data;
            if (src_begin < dst_begin + bytes * dst->tensor->ne[2] &&
                dst_begin < src_begin + bytes * src.tensor->ne[2]) {
                throw std::runtime_error("prefill and decode warm buffers overlap");
            }
            families.push_back({ &src, &*dst, bytes });
        }

        const int64_t start = now_ns();
        std::vector<uint8_t> seen((size_t) n_expert, 0);
        std::vector<prewarm_place> placed;
        size_t copied = 0, verified = 0;
        const bool verify = verify_slot_enabled();
        const char * rank_order = std::getenv("LLAMA_MOE_PREFILL_WARM_RANK_FIRST");
        const bool rank_first = rank_order && *rank_order && *rank_order != '0';
        struct warm_job {
            int expert;
            int src_slot;
            int dst_slot;
            llama_moe::slot_manager::result managed;
            moe_handoff_context ctx;
        };
        std::vector<warm_job> jobs;
        jobs.reserve((size_t) capacity);
        // Slot selection only: required experts and routing weights are unchanged.
        // Default traversal preserves the previous reverse-row order exactly.
        for (size_t candidate = 0; candidate < (size_t) rows * ranks &&
                (int) placed.size() < capacity; ++candidate) {
                const int row = n_rows - 1 - (int) (rank_first ? candidate % rows : candidate / ranks);
                const size_t rank = rank_first ? candidate / rows : candidate % ranks;
                const size_t index = (size_t) row * ranks + rank;
                const int expert = experts[index];
                if (seen[(size_t) expert]) continue;
                seen[(size_t) expert] = 1;
                int dst_slot = (int) placed.size();
                llama_moe::slot_manager::result managed;
                auto warm_context = handoff_thread.context; warm_context.source = "prewarm"; warm_context.domain = "window";
                if (st.manager) {
                    managed = st.manager->acquire(expert, {graph_epoch, 0}, llama_moe::slot_manager::origin::prewarm, true);
                    if (!managed.request) continue;
                    dst_slot = managed.request.slot;
                    if (!managed.owner) { placed.push_back({layer, expert, dst_slot}); continue; }
                    trace_managed_claim(st, managed, warm_context);
                }
                for (const auto & family : families) {
                    if (slots[index] < 0 || slots[index] >= family.src->tensor->ne[2] ||
                        dst_slot >= family.dst->tensor->ne[2]) {
                        if (st.manager && managed.owner) finish_managed(st, managed.request, warm_context, false);
                        throw std::runtime_error("prefill warm slot out of range");
                    }
                }
                jobs.push_back({ expert, slots[index], dst_slot, managed, warm_context });
                placed.push_back({ layer, expert, dst_slot });
        }

        const size_t n_jobs = jobs.size();
        const char * env_warm_th = std::getenv("LLAMA_MOE_PREFILL_WARM_THREADS");
        const int req_warm_th = (env_warm_th && *env_warm_th) ? std::atoi(env_warm_th) : 0;
        const int n_th = resolve_prefill_warm_threads(req_warm_th, moe_ssd_io_threads(), n_rows, n_jobs);
        const char * env_warm_pace = std::getenv("LLAMA_MOE_PREFILL_WARM_PACE_US");
        const int warm_pace_us = (env_warm_pace && *env_warm_pace) ? std::max(0, std::atoi(env_warm_pace)) : 0;
        if (n_th > 1 && !verify) {
            std::atomic<size_t> next_job{0};
            auto work = [&]() {
                for (;;) {
                    const size_t ji = next_job.fetch_add(1, std::memory_order_relaxed);
                    if (ji >= n_jobs) break;
                    const auto & job = jobs[ji];
                    for (const auto & family : families) {
                        std::memcpy((uint8_t *) family.dst->tensor->data + (size_t) job.dst_slot * family.bytes,
                                    (uint8_t *) family.src->tensor->data + (size_t) job.src_slot * family.bytes,
                                    family.bytes);
                    }
                    if (warm_pace_us > 0 && n_rows >= 256 && ((ji + 1) & 3u) == 0) {
                        std::this_thread::sleep_for(std::chrono::microseconds(warm_pace_us));
                    }
                }
            };
            if (!warm_pool.run(n_th, work)) {
                std::vector<std::thread> workers;
                workers.reserve((size_t) n_th);
                for (int ti = 0; ti < n_th; ++ti) {
                    workers.emplace_back(work);
                }
                for (auto & w : workers) w.join();
            }
            for (const auto & family : families) copied += n_jobs * family.bytes;
            if (st.manager) {
                for (auto & job : jobs) {
                    finish_managed(st, job.managed.request, job.ctx, true);
                }
            }
        } else {
            size_t job_idx = 0;
            for (auto & job : jobs) {
                try {
                for (const auto & family : families) {
                    std::memcpy((uint8_t *) family.dst->tensor->data + (size_t) job.dst_slot * family.bytes,
                                (uint8_t *) family.src->tensor->data + (size_t) job.src_slot * family.bytes,
                                family.bytes);
                    copied += family.bytes;
                }
                if (verify) {
                    const char * packed_dir = std::getenv("LLAMA_MOE_HTP_PACKED_DIR");
                    if (!packed_dir || !*packed_dir || !st.dec_pack_ok || st.dec_pack_path.empty() ||
                        st.dec_pack_order.empty() || st.dec_pack_order.size() > 8 ||
                        st.dec_pack_order.size() != families.size()) {
                        throw std::runtime_error("prefill warm verification requires offline tiled experts");
                    }
                    struct iovec iov[8];
                    size_t stride = 0;
                    for (size_t i = 0; i < st.dec_pack_order.size(); ++i) {
                        const auto & dst = st.dec_bindings.at(st.dec_pack_order[i]);
                        const auto family = std::find_if(families.begin(), families.end(),
                            [&](const family_copy & f) { return f.dst == &dst; });
                        if (family == families.end()) throw std::runtime_error("prefill warm verification family missing");
                        iov[i] = { (uint8_t *) dst.tensor->data + (size_t) job.dst_slot * family->bytes, family->bytes };
                        stride += family->bytes;
                    }
                    const size_t slash = st.dec_pack_path.find_last_of("/");
                    const std::string path = std::string(packed_dir) + "/" +
                        st.dec_pack_path.substr(slash == std::string::npos ? 0 : slash + 1);
                    if (!verify_slot_bytes(path, (size_t) st.expert_to_pos.at((size_t) job.expert) * stride,
                                           iov, (int) st.dec_pack_order.size())) {
                        throw std::runtime_error("prefill warm destination verification failed");
                    }
                    verified += stride;
                }
                if (st.manager) finish_managed(st, job.managed.request, job.ctx, true);
                ++job_idx;
                if (warm_pace_us > 0 && !verify && n_rows >= 256 && (job_idx & 3u) == 0 && job_idx < n_jobs) {
                    std::this_thread::sleep_for(std::chrono::microseconds(warm_pace_us));
                }
                } catch (...) {
                    if (verify) moe_log("prefill-warm-verify: layer=%d copied=%zu verified=%zu bad=%zu",
                            layer, copied, verified, copied - verified);
                    if (st.manager && job.managed.owner) finish_managed(st, job.managed.request, job.ctx, false, std::current_exception());
                    throw;
                }
            }
        }
        prewarm_placed.erase(std::remove_if(prewarm_placed.begin(), prewarm_placed.end(),
            [&](const prewarm_place & p) { return p.layer == layer; }), prewarm_placed.end());
        prewarm_placed.insert(prewarm_placed.end(), placed.begin(), placed.end());
        prewarm_ready = !prewarm_placed.empty();
        moe_log("prefill-warm: layer=%d rows=%d rank_first=%d nth=%d experts=%zu copied=%.1fMiB wall=%.3fms",
                layer, rows, (int) rank_first, n_th, placed.size(), mib_of(copied), ms_of(now_ns() - start));
        if (verify) moe_log("prefill-warm-verify: layer=%d copied=%zu verified=%zu bad=%zu",
                layer, copied, verified, copied - verified);
    }

    lookahead_expert_prefetch::read_result install_prefetch_into_window(int layer, int32_t expert) {
        if (layer < 0 || layer >= (int) layers.size() || decode_window <= 0 || prefetch_slots <= 0) {
            return lookahead_expert_prefetch::read_result::skipped;
        }
        auto & st = layers[(size_t) layer];
        if (!st.enabled || expert < 0 || expert >= n_expert) {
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

    /// ── 缓存预热（LLAMA_MOE_PREWARM）───────────────────────────────────
    ///
    /// 每轮生成开始时各层窗口都是空的（进窗口模式时整表清空 / park 后又清）。
    /// 预热把一张**静态表**（每层若干专家 id）读进各层 decode 窗口，让第一步不再是
    /// 「全 miss」。
    ///
    /// 关键：decode 窗口与 prefill 段**物理分离**（见 qwen35moe.cpp 的 base 布局），
    /// 所以只要在 prefill 之前把数据读进去，prefill 不会覆盖它，阶段切换时只需
    /// **重新发布映射**（`publish_prewarm_placed`，纯整数操作），不必重读盘。
    /// 这就是 App 侧「mmproj 卸载后、prefill 之前」调用 `prewarm_experts()` 的意义：
    /// 那笔读完全离开首 token 的关键路径。
    ///
    /// 三段式（与 install_prefetch_into_window 同构，但批量做）：
    ///   1. 认领：逐层持锁，给每个专家在**缓存区**找空位 / 淘汰最老的；
    ///   2. 读盘：不持任何层锁，用 io_threads 个线程并行读；
    ///   3. 发布：逐层持锁，并记下落位（层,专家,slot）供阶段切换重挂。
    ///
    /// `cur_layer` 的锁**已被调用方（process）持有**时传该层号；从公开 API 调用
    /// （此时不持任何层锁）传 -1。`std::mutex` 不可重入，再锁会自死锁。
    void prewarm_managed(int cur_layer) {
        if (!prewarm_enabled) return;
        struct item { int32_t layer; llama_moe::slot_manager::ticket request; std::exception_ptr error; };
        size_t count = 0;
        for (const auto & ids : prewarm_table) count += ids.size();
        std::vector<item> pending; pending.reserve(count);
        const uint64_t epoch = graph_epoch;
        for (size_t layer = 0; layer < layers.size() && layer < prewarm_table.size(); ++layer) {
            auto & st = layers[layer]; if (!st.manager) continue;
            auto claim = [&]() {
                for (int32_t expert : prewarm_table[layer]) {
                    const auto r = st.manager->acquire(expert, {epoch, 0}, llama_moe::slot_manager::origin::prewarm, true);
                    if (!r.owner) continue;
                    trace_managed_claim(st, r, {0, epoch, (int32_t) layer, 0, "prewarm", 0, "window"});
                    pending.push_back({(int32_t) layer, r.request, {}});
                }
            };
            if ((int) layer == cur_layer) claim();
            else { std::lock_guard<std::mutex> lock(st.mutex); claim(); }
        }
        std::atomic<size_t> next{0};
        auto read = [&]() {
            for (;;) {
                const size_t i = next.fetch_add(1, std::memory_order_relaxed); if (i >= pending.size()) return;
                auto & item = pending[i]; auto & st = layers[(size_t) item.layer];
                const auto context = handoff_request({0, epoch, item.layer, 0, "prewarm", 0, "window"}, item.request);
                moe_handoff_scope scope(handoff_trace.enabled() ? &handoff_trace : nullptr, context, item.request.expert, item.request.slot);
                handoff_trace.emit("IO_OWNER", context, item.request.expert, item.request.slot, (int32_t) llama_moe::slot_manager::origin::prewarm);
                try { ++manager_reads; ++manager_prewarm_reads; read_expert_directv(st, item.request.expert, item.request.slot, true); }
                catch (...) { item.error = std::current_exception(); }
            }
        };
        const int threads = std::max(1, std::min(moe_ssd_io_threads(), (int) pending.size()));
        if (threads == 1) read();
        else {
            bool pooled = false;
            try { pooled = io_pool.run(threads, read); }
            catch (...) { /* Submission did not start; retain synchronous fallback. */ }
            if (!pooled) {
            std::vector<std::thread> helpers;
            try { helpers.reserve((size_t) threads); for (int i = 0; i < threads; ++i) helpers.emplace_back(read); }
            catch (...) { read(); }
            for (auto & helper : helpers) helper.join();
            }
        }
        size_t completed = 0;
        for (auto & item : pending) {
            auto & st = layers[(size_t) item.layer];
            auto finish = [&]() {
                const auto context = handoff_request({0, epoch, item.layer, 0, "prewarm", 0, "window"}, item.request);
                if (finish_managed(st, item.request, context, !item.error, item.error) && !item.error) ++completed;
            };
            if (item.layer == cur_layer) finish(); else { std::lock_guard<std::mutex> lock(st.mutex); finish(); }
        }
        prewarm_ready = true;
        moe_log("managed-prewarm: requested=%zu own=%zu completed=%zu", count, pending.size(), completed);
    }

    void prewarm_windows(int cur_layer) {
        if (managers_active()) { prewarm_managed(cur_layer); return; }
        if (!prewarm_enabled || decode_window <= 0) {
            return;
        }
        const int64_t t0 = now_ns();
        struct flat { int layer; int32_t expert; int32_t slot; };

        std::vector<std::vector<std::pair<int32_t, int32_t>>> tasks(layers.size());
        size_t n_req = 0;
        for (size_t il = 0; il < layers.size(); ++il) {
            if (il >= prewarm_table.size() || prewarm_table[il].empty()) {
                continue;
            }
            auto & st = layers[il];
            if (!st.enabled) {
                continue;
            }
            n_req += prewarm_table[il].size();
            auto claim_all = [&]() {
                for (int32_t e : prewarm_table[il]) {
                    const int32_t s = claim_slot_in_window(st, e, /*cache_only=*/true);
                    if (s >= 0) {
                        tasks[il].push_back({ e, s });
                    }
                }
            };
            if ((int) il == cur_layer) {
                claim_all();
            } else {
                std::lock_guard<std::mutex> lk(st.mutex);
                claim_all();
            }
        }

        std::vector<flat> q;
        for (size_t il = 0; il < tasks.size(); ++il) {
            for (const auto & t : tasks[il]) {
                q.push_back({ (int) il, t.first, t.second });
            }
        }
        const int n = (int) q.size();
        const int n_th = std::max(1, std::min(moe_ssd_io_threads(), n));
        std::atomic<int> next{0};
        std::atomic<int> n_read{0};
        std::atomic<int64_t> n_bytes{0};
        auto read_one = [&]() {
            for (;;) {
                const int i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= n) {
                    break;
                }
                auto & st = layers[(size_t) q[i].layer];
                try {
                    read_expert_directv(st, q[i].expert, q[i].slot, true);
                    n_read.fetch_add(1, std::memory_order_relaxed);
                    n_bytes.fetch_add((int64_t) st.pack_bytes, std::memory_order_relaxed);
                } catch (...) {
                    q[i].slot = -1;
                }
            }
        };
        if (n > 0) {
            if (n_th == 1) {
                read_one();
            } else {
                std::vector<std::thread> th;
                th.reserve((size_t) n_th);
                for (int t = 0; t < n_th; ++t) {
                    th.emplace_back(read_one);
                }
                for (auto & h : th) {
                    h.join();
                }
            }
        }

        size_t n_pub = 0;
        std::vector<prewarm_place> placed;
        placed.reserve((size_t) n);
        for (size_t il = 0; il < tasks.size(); ++il) {
            if (tasks[il].empty()) {
                continue;
            }
            auto & st = layers[il];
            auto pub_all = [&]() {
                for (const auto & t : tasks[il]) {
                    if (t.second >= 0 && publish_slot_in_window(st, t.first, t.second)) {
                        placed.push_back({ (int32_t) il, t.first, t.second });
                        n_pub++;
                    }
                }
            };
            if ((int) il == cur_layer) {
                pub_all();
            } else {
                std::lock_guard<std::mutex> lk(st.mutex);
                pub_all();
            }
        }
        // 记下落位：阶段切换（prefill → decode）时用它们「重新发布」映射，不必重读盘。
        prewarm_placed = std::move(placed);
        prewarm_ready = !prewarm_placed.empty();

        moe_log("prewarm: 表 %zu 专家 -> 认领 %d / 读入 %d / 发布 %zu，%.1f MiB，wall=%.1f ms "
                "(%d 线程，缓存区)",
                n_req, n, (int) n_read.load(), n_pub,
                (double) n_bytes.load() / (1024.0 * 1024.0), ms_of(now_ns() - t0), n_th);
    }

    /// 阶段切换（prefill → decode）时用预热落位记录**重新发布**映射。
    ///
    /// 数据本身还在（decode 段与 prefill 段物理分离），只是切换时映射表被清了 ——
    /// 所以这里纯整数操作、不读盘。`cur_layer` 的锁已由调用方持有（同 prewarm_windows）。
    void publish_prewarm_placed(int cur_layer) {
        if (managers_active()) return; // trusted physical Residents already belong to the authority
        for (const auto & p : prewarm_placed) {
            if (p.layer < 0 || p.layer >= (int) layers.size()) {
                continue;
            }
            auto & st = layers[(size_t) p.layer];
            if (!st.enabled) {
                continue;
            }
            if (p.expert < 0 || p.expert >= n_expert ||
                p.slot < 0 || p.slot >= (int32_t) st.slot_to_expert.size()) {
                continue;
            }
            auto do_pub = [&]() {
                // 刚清过映射（全部 kSlotFree），这里直接登记。
                // 若该 slot/专家已被占用（理论上不会），跳过以免制造冲突。
                if (st.slot_to_expert[(size_t) p.slot] == kSlotFree &&
                    st.expert_to_slot[(size_t) p.expert] < 0) {
                    st.slot_to_expert[(size_t) p.slot] = p.expert;
                    st.expert_to_slot[(size_t) p.expert] = p.slot;
                    st.slot_age[(size_t) p.slot] = ++st.age;
                }
            };
            if ((int) p.layer == cur_layer) {
                do_pub();
            } else {
                std::lock_guard<std::mutex> lk(st.mutex);
                do_pub();
            }
        }
    }

    /// 公开入口（`llama_moe_prewarm_experts`）：把静态表读进各层 decode 窗口并登记映射。
    /// 在 prefill 之前、空闲期调用（App：mmproj 卸载后）。调用期间不得有 decode 在飞。
    void prewarm_experts() {
        // Prefill will overwrite the overlapped storage. Static warming, if
        // requested, is deferred until window entry after prefill has completed.
        if (model.moe_phase_reuse()) return;
        if (!prewarm_enabled) {
            return;
        }
        if (managers_active()) lookahead.drain();
        prewarm_windows(-1);   // -1 = 不持任何层锁，全部自取
    }

    /// 决定 decode 缓存的窗口宽度，并把结果打出来。
    ///
    /// 为什么 prefill 用不了窗口：实测 prefill 一层要用 105~215 个专家（`unique/l`），
    /// 而窗口只有 bank/40 个 slot，根本装不下。所以 prefill 必须保持「整块 bank + 逐层清空」，
    /// decode 才切窗口 —— 两者是天然分离的阶段，在 `process()` 里按 `n_tokens == 1` 切换。
    void resolve_decode_window() {
        const char * s = std::getenv("LLAMA_MOE_DECODE_WINDOW");
        if (!s || !*s) {
            moe_log("decode-cache: off（设 LLAMA_MOE_DECODE_WINDOW 开启，留空=按 bank 自动取最大）");
            return;
        }
        if (!shared_bank) {
            moe_log("decode-cache: off（仅共享 bank 模式支持按层窗口）");
            return;
        }
        // 窗口宽度以**模型侧**为唯一来源（`moe_decode_window()`）。
        // 模型加载时按它建了张量布局，运行时若自己另算一遍就会对不上 ——
        // 而且旧的上限（bank / 层数）属于共享张量方案，现在不再成立：
        // 每层有自己的张量，c 只受 RAM 和 ne[2] <= 1024 约束。
        const int32_t want = model.moe_decode_window();
        if (want < 1) {
            moe_log("decode-cache: off（模型侧未开启窗口）");
            return;
        }
        decode_window = want;
        // 预读暂存区大小 = 预读深度（K）。没开预读就是 0，等于退回「只有缓存区」。
        prefetch_slots = lookahead.enabled ? std::max(0, (int32_t) lookahead.depth) : 0;
        {
            // 默认统一 LRU：预读与主路径共用整个窗口 (c+K)。
            // `LLAMA_MOE_PREFETCH_UNIFIED=0` 退回分区模式（只作 A/B 用）。
            const char * u = std::getenv("LLAMA_MOE_PREFETCH_UNIFIED");
            prefetch_unified = !(u && *u && *u == '0');
            moe_log("decode-cache: %s（窗口 %d slot，K=%d）",
                    prefetch_unified ? "预读与缓存共用一个 LRU 窗口" : "预读/缓存分区",
                    (int) (decode_window + prefetch_slots), (int) prefetch_slots);
        }

        // 各层窗口起点**不再是 il*c** —— 现在每层有自己的 decode 张量
        // （base 上的 view），它的 slot 空间就是 [0, 宽度)，所以起点恒为 0。
        // 这一点让运行时更简单：层间天然不冲突。
        //
        // **宽度按层**：模型侧已按 LLAMA_MOE_LAYER_WINDOWS 建好布局（base 容量是
        // 各层宽度之和），这里必须用**同一份**数据，否则张量对不上。
        {
            const std::vector<int32_t> per_layer_c = model.moe_layer_windows();
            layer_width.assign(layers.size(), 0);
            for (size_t il = 0; il < layers.size(); ++il) {
                const int32_t c_il = il < per_layer_c.size() ? per_layer_c[il] : decode_window;
                const int32_t w = c_il + prefetch_slots;
                layers[il].window_start = 0;
                layers[il].window_width = w;
                // Runtime metadata must cover both the prefill bank and the
                // complete per-layer cache/prefetch window.
                const size_t capacity = (size_t) std::max(n_slots, w);
                layers[il].slot_to_expert.resize(capacity, kSlotFree);
                layers[il].slot_age.resize(capacity, 0);
                layer_width[il] = w;
            }
            // 打印一下分布，确认按层生效
            std::string dist;
            for (size_t il = 0; il < layer_width.size() && il < 6; ++il) {
                dist += format("%zu:%d ", il, (int) layer_width[il]);
            }
            moe_log("decode-cache: 按层宽度 %s（前几层 %s）",
                    (getenv("LLAMA_MOE_LAYER_WINDOWS") ? "on" : "off（均匀）"), dist.c_str());
        }

        // ── 窗口覆盖多大的批宽 ──────────────────────────────────────────────
        //
        // 单 token decode 之外，投机验证（DSpark）也会送进批宽 = n_max+1 的小批次。
        // 让它们走窗口，吃的是**跨轮**的专家复用（连续解码同一段文本，路由高度重合）。
        // 上限由**容量**决定：必须保证「该批宽在最坏情况下的专家并集」装得进缓存区。
        //   最坏并集 = min(行数 × top-k, n_expert)——每行最多 top-k 个，全库只有 n_expert 个。
        //
        // 取**各层里最窄的那个**来夹：窗口可逐层不同（LLAMA_MOE_LAYER_WINDOWS），
        // 夹紧必须对最窄的层也成立，否则那一层会在 process() 里抛异常。
        {
            const char * rows_env = std::getenv("LLAMA_MOE_WINDOW_MAX_ROWS");
            const int32_t rows_want = std::max(1, rows_env && *rows_env ? atoi(rows_env) : 1);

            int32_t cache_min = 0;
            for (size_t il = 0; il < layer_width.size() && il < layers.size(); ++il) {
                if (!layers[il].enabled || layer_width[il] <= 0) {
                    continue;
                }
                // A unified LRU still contains slots claimed by in-flight
                // prefetch reads. Demand allocation cannot evict kSlotPending,
                // so reserve that capacity when bounding a graph's worst-case
                // expert union, just as in the partitioned layout.
                const int32_t usable = layer_width[il] - prefetch_slots;
                if (usable > 0 && (cache_min == 0 || usable < cache_min)) {
                    cache_min = usable;
                }
            }
            if (cache_min <= 0) {
                cache_min = decode_window;
            }

            const int32_t n_used = (int32_t) model.hparams.n_expert_used;
            int32_t rows = rows_want;
            while (rows > 1 && cache_min < std::min(rows * n_used, n_expert)) {
                rows--;
            }
            // 图侧硬约束：批宽必须 < 32，否则 mul_mat_id 寻址不到每层 `.dec` 视图。
            rows = std::min(rows, llama_moe::kWindowMaxRowsGraphLimit);
            window_max_rows = rows;

            if (rows != rows_want) {
                moe_log("decode-cache: 缓存区只有 %d 格，装不下 %d 行的最坏并集（%d），"
                        "窗口适用的批宽从 %d 夹到 %d",
                        (int) cache_min, (int) rows_want,
                        (int) std::min(rows_want * n_used, n_expert), (int) rows_want, (int) rows);
            }
            moe_log("decode-cache: 窗口覆盖批宽 1..%d%s", (int) window_max_rows,
                    window_max_rows > 1 ? "（投机验证也走窗口）" : "（只服务单 token decode）");
        }

        // 预读**保留**，并改成写进目标层自己的窗口（见 install_prefetch_into_window）。
        //
        // 为什么不关掉它：预读的字节是在上一层计算期间并发读的，只要
        // `预读字节 / 带宽 <= 单层计算时间` 就完全被隐藏 —— 那部分是白赚的。
        // 真正加在耗时上的是**关键路径**字节（卡住下一层开始的那些）。
        // 缓存的另一个作用正是把预读从「超出预算、部分暴露」压回「完全隐藏」：
        //   无缓存 depth 8: 预读 14.2 MiB/层 → 8.2ms > 6ms 预算  ❌
        //   缓存 24 + K=8 : 预读 6.6 MiB/层 → 3.8ms < 6ms 预算  ✅
        // 所以两者是互补的，不该二选一。
        if (lookahead.enabled && !lookahead.window_mode) {
            lookahead.window_mode = true;
            moe_log("decode-cache: 预读保留，改为写进目标层窗口（depth=%d）",
                    (int) lookahead.depth);
        }

        const int32_t n_moe_layers = model.moe_experts_layer_count();
        const size_t total = (size_t) decode_window * (size_t) n_moe_layers;
        moe_log("decode-cache: on cache=%d + prefetch=%d slots/layer × %d 层 = %zu slots "
                "(%.0f MiB，与 %d-slot 的 prefill 共享 bank 同处一块 base)",
                (int) decode_window, (int) prefetch_slots, (int) n_moe_layers, total,
                (double) total * (double) layers[0].pack_bytes / 1024.0 / 1024.0,
                (int) n_slots);
    }

    /// 本批 demand 能用的槽数 —— 与 process() 里 `alloc_hi - alloc_lo` **同一条公式**：
    /// 统一 LRU 用整层窗口 (c+K)，分区模式只有缓存区 c。
    /// （在 process() 里它就是 capacity；这里只是给 init 的静态夹紧复用同一份定义。）
    int32_t demand_capacity(const layer_state & st) const {
        const int32_t w = st.window_width > 0 ? st.window_width : decode_window + prefetch_slots;
        return prefetch_unified ? w : std::max<int32_t>(0, w - prefetch_slots);
    }

    /// `LLAMA_MOE_LIVE_UNION=1` 的 init 段：把窗口批宽放宽到「最坏并集仍装得进
    /// **物理**窗口」的最大值。
    ///
    /// 旧夹紧（resolve_decode_window 里那个 while）用的是缓存区 `c = 窗口 - K`，
    /// 等于把预读暂存 K 当成**静态预留**扣掉。但 K 只是**在途上限**：实际在途的
    /// 预读写者通常 0~2 个，而且运行期可以让它们让位（见 live_union_admit）。
    /// W24/K8 下旧夹紧把 4 行判成 3 行（4×8=32 > 24），4 行 verify 整批掉到 bank
    /// （实测 8.0 t/s vs 16.1@W32）；按物理 32 算则 4 行成立，且最坏并集 32 ≤ 32。
    ///
    /// 必须满足的不变量（docs/live-union.md 里也写了）：
    ///   min(rows_want, R) × top_k（再与 n_expert 取小）+ pins_max
    ///       <= min over enabled layers of (demand_capacity(il) - pins(il))
    /// 于是每层 |U| + pins <= capacity 恒成立（|U| 只会比最坏并集小），
    /// 所以窗口批次上「装不下」不可达 —— 这也正是**不允许**在运行期临时改槽空间的
    /// 原因：图已经按每层 `.dec` 张量建好了，改槽段就会读错专家权重。
    void resolve_live_union_rows() {
        // 只在 **managed 路径**（slot manager + 无 MATMUL_SPLIT）下放宽。
        // legacy 路径的 deferred 分配不按专家去重（同一专家跨行会各占一个槽，见 process()
        // 的 kSlotPending 分支），准入若用去重并集 |U| 会低估真实物理占用 —— 例如
        // W24/K8=32、4 行 top8、split4：|U|=20 但实际分配 16+4*4=32 槽。
        // 因此 legacy 保持旧的保守夹紧（rows × top_k 原始位置数）。
        if (!moe_live_union_enabled() || !slot_manager_enabled() ||
            decode_window <= 0 || matmul_split > 0) {
            return;
        }
        const char * rows_env = std::getenv("LLAMA_MOE_WINDOW_MAX_ROWS");
        const int32_t rows_want = std::max(1, rows_env && *rows_env ? std::atoi(rows_env) : 1);
        const int32_t n_used = (int32_t) model.hparams.n_expert_used;

        int32_t cap_min = INT32_MAX, pins_max = 0;
        bool any_layer = false;
        for (size_t il = 0; il < layers.size() && il < layer_width.size(); ++il) {
            const auto & st = layers[il];
            if (!st.enabled || layer_width[il] <= 0) {
                continue;
            }
            any_layer = true;
            // 常驻 pin（PREWARM）永远不淘汰，必须先扣掉它们才谈得上最坏并集。
            const int32_t pins = (int32_t) std::count(st.pinned_experts.begin(), st.pinned_experts.end(), (uint8_t) 1);
            cap_min  = std::min(cap_min, demand_capacity(st) - pins);
            pins_max = std::max(pins_max, pins);
        }
        if (!any_layer || cap_min <= 0) {
            moe_log("live-union: off（没有可用的窗口容量：min=%d, pins=%d）",
                    any_layer ? (int) cap_min : 0, (int) pins_max);
            return;
        }

        // 纯函数（src/llama-moe-live-union.h）：最坏并集仍装得进 cap_min 的最大批宽。
        const int32_t rows = llama_moe::live_union_max_rows(rows_want, n_used, n_expert, cap_min);
        const int32_t prev = window_max_rows;
        if (rows <= prev) {
            moe_log("live-union: off（物理容量 min=%d − pins=%d 只够 %d 行（最坏并集 %d），"
                    "不比旧夹紧 %d 宽；保持原样）",
                    (int) cap_min + (int) pins_max, (int) pins_max, (int) rows,
                    (int) std::min(rows * n_used, n_expert), (int) prev);
            return;
        }
        window_max_rows = rows;
        live_union_active = true;
        // 注意日志顺序：`decode-cache: 窗口覆盖批宽 1..N` 是**夹紧后、放宽前**打的
        // （那时 pins 还不知道），所以这里必须明确说"覆盖上面那行"，否则读者会
        // 以为 4 行仍然走 bank。
        moe_log("live-union: on 窗口批宽 1..%d（覆盖上面 decode-cache 的 1..%d；"
                "物理宽度 min=%d，pins=%d，最坏并集 %d；运行期按本批实际并集复核）",
                (int) window_max_rows, (int) prev, (int) cap_min + (int) pins_max, (int) pins_max,
                (int) std::min(rows * n_used, n_expert));
    }

    ~impl() {
        prefill_warm_stop();
        prefill_pf_stop();
        if (cur.n_layers > 0) {
            flush_ubatch(cur.n_tokens <= 1 ? "decode" : "prefill",
                cur.n_tokens <= 1 ? n_decode_step : n_prefill_ubatch);
        }
        if (prefill_ram_hits.load(std::memory_order_relaxed) > 0 ||
            prefill_pf_submitted.load(std::memory_order_relaxed) > 0) {
            moe_log("prefill-accel-summary: dec_ram_hits=%llu (%.1f MiB) pf_submitted=%llu pf_hits=%llu",
                    (unsigned long long) prefill_ram_hits.load(std::memory_order_relaxed),
                    (double) prefill_ram_bytes.load(std::memory_order_relaxed) / (1024.0 * 1024.0),
                    (unsigned long long) prefill_pf_submitted.load(std::memory_order_relaxed),
                    (unsigned long long) prefill_pf_hits.load(std::memory_order_relaxed));
        }
        lookahead.report();
        moe_log("cache-summary: scope=all_graphs_including_initialization "
                "window_unique=%llu window_hit=%llu window_miss=%llu "
                "bank_unique=%llu bank_miss=%llu",
                (unsigned long long) window_unique,
                (unsigned long long) (window_unique - window_miss),
                (unsigned long long) window_miss,
                (unsigned long long) bank_unique,
                (unsigned long long) bank_miss);
        if (miss_pos_steps > 0) {
            std::string s;
            for (int i = 0; i < 16; ++i) {
                if (miss_pos[i] == 0 && i >= 8) break;
                s += format("%d:%.2f ", i, (double) miss_pos[i] / (double) miss_pos_steps);
            }
            moe_log("miss position (score order, avg over %llu steps): %s",
                    (unsigned long long) miss_pos_steps, s.c_str());
        }
        if (miss_per_layer_steps > 0 && decode_window > 0) {
            // 逐层 miss 分布：判断「每层都有几个」还是「少数层很多」。
            std::string s;
            for (size_t il = 0; il < miss_per_layer.size(); ++il) {
                if (miss_per_layer[il] == 0) continue;
                s += format("%zu:%.2f ", il, (double) miss_per_layer[il] / (double) miss_per_layer_steps);
            }
            moe_log("miss/layer (avg over %llu steps): %s",
                    (unsigned long long) miss_per_layer_steps, s.c_str());
        }
        {
            std::string s;
            for (int k = 1; k <= 8; ++k) {
                if (recall_pred[k] == 0) continue;
                s += format("k=%d:%.1f%%(%llu/%llu) ", k,
                            100.0 * (double) recall_hit[k] / (double) recall_pred[k],
                            (unsigned long long) recall_hit[k],
                            (unsigned long long) recall_pred[k]);
            }
            if (!s.empty()) {
                moe_log("horizon-recall: %s", s.c_str());
            }
        }
        lookahead.stop();
        if (io_budget) io_budget->close();
        const auto admission = io_budget ? io_budget->snapshot() : llama_moe::io_admission::statistics{};
        moe_log("io-budget-summary: enabled=%d limit=%u scope=ready-window peak=%u grants=%llu releases=%llu cancelled=%llu "
                "boosted=%llu demand_grants=%llu needed_grants=%llu background_grants=%llu active_final=%u waiters_final=%u",
                (int) (io_budget != nullptr), io_budget ? expert_io_budget() : 0, admission.peak,
                (unsigned long long) admission.grants, (unsigned long long) admission.releases,
                (unsigned long long) admission.cancelled, (unsigned long long) admission.boosted,
                (unsigned long long) admission.demand_grants, (unsigned long long) admission.needed_grants,
                (unsigned long long) admission.background_grants, admission.active, admission.waiting);
        lookahead.report_completed();
        llama_moe::slot_manager::probation_counters probation;
        for (const auto & st : layers) if (st.manager) {
            const auto counts = st.manager->probation_stats();
            probation.promotions += counts.promotions; probation.demand_victims += counts.demand_victims;
        }
        moe_log("pf-probation-summary: enabled=%d promotions=%llu demand_victims=%llu",
                (int) pf_probation, (unsigned long long) probation.promotions, (unsigned long long) probation.demand_victims);
        moe_log("h1-front-summary: enabled=%d eligible=%llu attempted=%llu candidate_ids=%llu",
                (int) h1_front, (unsigned long long) h1_front_eligible,
                (unsigned long long) h1_front_attempted, (unsigned long long) h1_front_candidate_ids);
        moe_log("slot-manager-summary: enabled=%d requested=%d coalesced=%llu promoted=%llu joined=%llu reused=%llu "
                "reads=%llu evicted=%llu stale_tasks=%llu failed=%llu own_reads=%llu retry_reads=%llu pf_reads=%llu prewarm_reads=%llu quota_skipped=%llu capacity_skipped=%llu",
                (int) managers_active(), (int) slot_manager_enabled(),
                (unsigned long long) manager_coalesced.load(), (unsigned long long) manager_promoted.load(),
                (unsigned long long) manager_joined.load(), (unsigned long long) manager_reused.load(),
                (unsigned long long) manager_reads.load(), (unsigned long long) manager_evicted.load(),
                (unsigned long long) manager_stale.load(), (unsigned long long) manager_failed.load(),
                (unsigned long long) manager_demand_reads.load(), (unsigned long long) manager_retry_reads.load(),
                (unsigned long long) manager_prefetch_reads.load(), (unsigned long long) manager_prewarm_reads.load(),
                (unsigned long long) manager_quota_skipped.load(), (unsigned long long) manager_capacity_skipped.load());
        if (live_union_active) {
            moe_log("live-union-summary: decisions=%llu window=%llu evict=%llu yield=%llu bank=%llu",
                    (unsigned long long) lu_decisions.load(), (unsigned long long) lu_window.load(),
                    (unsigned long long) lu_evict.load(), (unsigned long long) lu_yield.load(),
                    (unsigned long long) lu_bank.load());
        }
        handoff_trace.flush();
        if (g_n_horizon_clamped.load()) {
            moe_log("horizon-clamp-summary: 本 runtime 累计夹紧 %llu 次（可见日志条数≠实际次数）",
                    (unsigned long long) g_n_horizon_clamped.load());
        }
        if (n_verify_ok.load() || n_verify_bad.load() || n_slot_collision.load()) {
            moe_log("verify-slot: ok=%llu bad=%llu slot_collision=%llu",
                    (unsigned long long) n_verify_ok.load(),
                    (unsigned long long) n_verify_bad.load(),
                    (unsigned long long) n_slot_collision.load());
        }
        moe_log("io-summary: scope=all_graphs_including_initialization_and_prefetch "
                "requested_bytes=%llu span_requests=%llu",
                (unsigned long long) io_bytes_all.load(std::memory_order_relaxed),
                (unsigned long long) io_calls_all.load(std::memory_order_relaxed));
        log_io("final");
        report_merge();
        if (sweep_fp) {
            fclose(sweep_fp);
            sweep_fp = nullptr;
        }
        for (const auto & item : fds) {
#ifdef _WIN32
            _close(item.second);
#else
            close(item.second);
#endif
        }
        for (const auto & item : buffered_fds) {
#ifdef _WIN32
            _close(item.second);
#else
            close(item.second);
#endif
        }
    }

    void bind(layer_state & state, ggml_tensor * tensor, int32_t expect_slots,
              std::vector<binding> * out = nullptr) {
        if (!tensor) {
            return;
        }
        const auto * entry = model.moe_experts_entry(ggml_get_name(tensor));
        if (!entry) {
            throw std::runtime_error(format("missing experts entry for tensor '%s'", ggml_get_name(tensor)));
        }
        if (tensor->ne[2] != expect_slots ||
            ggml_nbytes(tensor) != entry->bytes_per_expert * (size_t) expect_slots) {
            throw std::runtime_error(format("invalid virtual slot tensor '%s'", ggml_get_name(tensor)));
        }
        (out ? *out : state.bindings).push_back({ tensor, entry });
    }

    using pack_out = layer_state;

    static void finalize_pack(std::vector<binding> & bindings, std::vector<size_t> & order,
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

    static void finalize_pack(layer_state & state) {
        finalize_pack(state.bindings, state.pack_order, state.pack_ok,
                      state.pack_base, state.pack_stride, state.pack_path);
        state.pack_bytes = state.pack_stride;
    }

    /// 取 fd（按路径缓存）。O_DIRECT 只能在 open() 时指定、不能用 fcntl 改已打开的 fd，
    /// 但读法在进程生命周期里是固定的（只有 0/1 两档，没有阶段切换），所以一张表就够。
    int fd_for(const std::string & path) {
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
        const char * random_reads = std::getenv("LLAMA_MOE_FADVISE_RANDOM");
        if (random_reads && *random_reads != '0') {
            const int advice_error = posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
            if (advice_error) moe_log("random-read advice failed: %s", std::strerror(advice_error));
        }
#endif
        table.emplace(path, fd);
        fd_paths.emplace(fd, path);
        return fd;
    }

    /// O_DIRECT 版读：先读进 4096 对齐的 thread-local scratch，再 memcpy 给各 iovec。
    /// 目的地址和长度都不保证对齐（gate|up|down 三段），所以不能直接 preadv 进去。
    /// LLAMA_MOE_VERIFY_SLOT=1：每个专家读完就把 slot 里的字节和文件里的字节比一遍。
    /// 这条检查证明「算出来的文件偏移 → 落到的内存」没错位（评审第 2 条那一类错误的
    /// 可执行判据；md5 对比反而证明不了这个，因为这套运行时本来就不是 bit-exact）。
    static bool verify_slot_enabled() {
        static const bool on = [] {
            const char * v = std::getenv("LLAMA_MOE_VERIFY_SLOT");
            return v && *v && *v != '0';
        }();
        return on;
    }

    bool verify_slot_bytes(const std::string & path, size_t offset,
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
    int buffered_fd_for(int fd) {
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
    void readv_span_buffered(int fd, size_t offset, struct iovec * iov, int niov,
                             llama_moe_io_span_timing * out = nullptr) {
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
            if (q4_io_timing_enabled()) {
                io_direct.buffered_ok.fetch_add(1, std::memory_order_relaxed);
            }
        }
    }

    void readv_span_direct(int fd, size_t offset, struct iovec * iov, int niov,
                           llama_moe_io_span_timing * out = nullptr) {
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
            if (q4_io_timing_enabled()) {
                io_direct.direct_fallback.fetch_add(1, std::memory_order_relaxed);
            }
            readv_span_buffered(fd, offset, iov, niov, out);
            return;
        }
        io_bytes_all.fetch_add(total, std::memory_order_relaxed);
        io_calls_all.fetch_add(1, std::memory_order_relaxed);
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
        llama_moe_io_span_timing io;
        {
            moe_handoff_span read_span(handoff_trace, "PREAD_BEGIN", "PREAD_DONE", handoff_thread.context,
                                   handoff_thread.expert, handoff_thread.slot, total);
            const auto on_error = [&](size_t at, ssize_t result, int err) {
                throw std::runtime_error(format(
                    "failed to read MoE experts (O_DIRECT) at offset %zu: %s",
                    at, result < 0 ? std::strerror(err) : "short read"));
            };
            const auto on_pread_done = [&]() { read_span.complete(); };
            llama_moe_pread_copy_timed(fd, offset, iov, niov, scratch, io,
                                       on_error, on_pread_done);
        }
        if (q4_io_timing_enabled()) {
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
    void readv_span(int fd, size_t offset, struct iovec * iov, int niov,
                    llama_moe_io_span_timing * out = nullptr) {
        if (moe_o_direct()) {
            readv_span_direct(fd, offset, iov, niov, out);
            return;
        }
        readv_span_buffered(fd, offset, iov, niov, out);
    }

    // Reads the packed gate|up|down span (one contiguous run in the experts) with a single preadv,
    // writing each family straight into its own slot. One syscall, one write per byte: no staging
    // buffer and no second copy into the device buffer.
    // 诊断模式（只用于观察耗时，不能互相相减做归因）：
    //   0（默认）正常：preadv 直接写进 slot 张量（GPU 可见）
    //   1 dummy   ：**诊断模式，不是 IO-only 下界**。它跳过 packed/tiled 正常路径
    //               （`packed_dir && mode == 0` 不再成立），改走 raw 路径读进**同一个**
    //               scratch，所有 family 共用一个缓冲区；MoE 图仍然照常计算，
    //               用的是 slot 里的旧数据 ⇒ **输出无效**。
    //               所以它的耗时不能当成"只读不算"的地板（曾被这样误用，见
    //               exps/pipe-in-layer-20261105/README.md §3.34 的更正）。
    //   2 skip    ：完全不读（图仍然照算、slot 里是旧数据）⇒ **同样输出无效**。
    //               **不能**当成"有效推理的算力地板"，只能当"不读盘时的诊断耗时"
    //               （见 exps/pipe-in-layer-20261105/README.md §3.34）。
    // 三种模式**只用于观察耗时**，不能互相相减来归因"成本在写 GPU 缓冲还是 I/O"：
    // 它们走的读取路径不同（dummy/skip 跳过 packed/tiled 分支）、落点不同、
    // 且后两者输出无效、路由与投机接受率都会变 —— 差值没有可比性（§3.34）。
    //
    // 合并读（R3）复用它：只有 mode==0 才走合并路径，否则逐专家回退，保证诊断模式语义不变。
    static int read_mode() {
        static const int mode = [] {
            const char * d = std::getenv("LLAMA_MOE_DUMMY_READ");
            if (d && *d && *d != '0') return 1;
            const char * s = std::getenv("LLAMA_MOE_SKIP_READ");
            if (s && *s && *s != '0') return 2;
            return 0;
        }();
        return mode;
    }

    // LLAMA_MOE_READ_DELAY_US：给每次读加固定延迟。
    // 用来判断「读时间是否 1:1 落在关键路径上」—— 若总时间按 delay × 读次数
    // 等量增长，说明读在关键路径上是线性的；若增长更多，说明有放大效应。
    // 合并读按「每次 syscall」加一次延迟，与单专家路径的每次读一一对应。
    static int read_delay_us() {
        static const int delay_us = [] {
            const char * d = std::getenv("LLAMA_MOE_READ_DELAY_US");
            return d ? std::atoi(d) : 0;
        }();
        return delay_us;
    }

    int64_t read_expert_directv(const layer_state & state, int32_t expert, int32_t slot,
                                bool window_mode = false,
                                llama_moe_io_span_timing * io_out = nullptr) {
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
        const std::vector<binding> & bindings = window_mode ? state.dec_bindings   : state.bindings;
        const std::vector<size_t>  & order    = window_mode ? state.dec_pack_order : state.pack_order;
        const std::string          & path     = window_mode ? state.dec_pack_path : state.pack_path;
        const size_t base   = window_mode ? state.dec_pack_base   : state.pack_base;
        const size_t stride = window_mode ? state.dec_pack_stride : state.pack_stride;
        if (expert < 0 || (size_t) expert >= state.expert_to_pos.size()) {
            throw std::runtime_error(format("MoE expert id %d is outside the order map", expert));
        }
        // 逻辑 id -> 物理 position。identity 时 position == expert，与改动前完全一致。
        const int32_t expert_pos = state.expert_to_pos[(size_t) expert];
        if (expert_pos < 0) {
            throw std::runtime_error(format("MoE expert %d has a negative packed position", expert));
        }

        // Optional offline tiled files: retain the raw manifest and compute the
        // backend strides independently. Never feed tiled bytes to raw upload.
        const char * packed_dir = std::getenv("LLAMA_MOE_HTP_PACKED_DIR");
        if (packed_dir && *packed_dir && mode == 0) {
            using pack_fn = size_t (*)(void *, const void *, int, int64_t, int64_t);
            struct iovec packed_iov[8];
            size_t packed_stride = 0;
            if (order.empty() || order.size() > 8) throw std::runtime_error("invalid packed expert families");
            for (size_t i = 0; i < order.size(); ++i) {
                const binding & b = bindings[order[i]];
                auto dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(b.tensor->buffer));
                auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
                auto pack = reg ? (pack_fn) ggml_backend_reg_get_proc_address(reg, b.entry->compact_q3k ?
                    "ggml_backend_pack_moe_expert_compact" : "ggml_backend_pack_moe_expert") : nullptr;
                if (!pack) throw std::runtime_error("offline tiled experts require the Hexagon backend");
                const size_t bytes = pack(nullptr, nullptr, b.tensor->type, b.tensor->ne[0], b.tensor->ne[1]);
                if (!bytes) throw std::runtime_error("unsupported offline expert type");
                packed_iov[i].iov_base = (uint8_t *) b.tensor->data + (size_t) slot * bytes;
                packed_iov[i].iov_len = bytes;
                packed_stride += bytes;
            }
            const size_t slash = path.find_last_of("/");
            const std::string packed_path = std::string(packed_dir) + "/" + path.substr(slash == std::string::npos ? 0 : slash + 1);
            const int64_t start = now_ns();
            const int packed_fd = fd_for(packed_path);
            const size_t packed_offset = (size_t) expert_pos * packed_stride;
            readv_span(packed_fd, packed_offset, packed_iov, (int) order.size(), &io);
            if (verify_slot_enabled() &&
                !verify_slot_bytes(packed_path, packed_offset, packed_iov, (int) order.size())) {
                throw std::runtime_error("offline tiled expert slot verification failed");
            }
#if defined(__linux__)
            // Once retained in a DSP cache slot, the same expert pages need not
            // occupy Linux page cache too. This advice changes no file bytes.
            const char * drop_pages = std::getenv("LLAMA_MOE_DROP_CACHED_EXPERT_PAGES");
            if (window_mode && drop_pages && *drop_pages != '0') {
                const int advice_error = posix_fadvise(packed_fd, packed_offset, packed_stride, POSIX_FADV_DONTNEED);
                if (advice_error) moe_log("expert page-cache advice failed: %s", std::strerror(advice_error));
            }
#endif
            const int64_t elapsed = now_ns() - start;
            io.unit_total_ns = elapsed;
            if (io_out) *io_out = io;
            stats.pread_ns.fetch_add(elapsed, std::memory_order_relaxed);
            stats.n_bytes.fetch_add(packed_stride, std::memory_order_relaxed);
            stats.n_miss.fetch_add(1, std::memory_order_relaxed);
            reader.complete();
            return elapsed;
        }

        struct iovec iov[8];
        const int n = (int) order.size();
        if (n <= 0 || n > 8) {
            throw std::runtime_error("invalid MoE packed family count for preadv");
        }
        using upload_fn = bool (*)(ggml_tensor *, int32_t, const void *, size_t);
        std::vector<upload_fn> uploads((size_t) n, nullptr);
        bool staging = false;
        for (int i = 0; i < n; ++i) {
            const binding & b = bindings[order[(size_t) i]];
            auto dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(b.tensor->buffer));
            if (dev) {
                auto reg = ggml_backend_dev_backend_reg(dev);
                uploads[(size_t) i] = (upload_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_upload_moe_expert");
                staging = staging || uploads[(size_t) i] != nullptr;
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
                iov[i].iov_base = (uint8_t *) b.tensor->data + (size_t) slot * b.entry->bytes_per_expert;
                iov[i].iov_len  = b.entry->bytes_per_expert;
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
                    if (!uploads[(size_t) i](b.tensor, slot, iov[i].iov_base, iov[i].iov_len)) {
                        throw std::runtime_error(format("backend cannot upload MoE expert slot: %s", ggml_get_name(b.tensor)));
                    }
                } else {
                    memcpy((uint8_t *) b.tensor->data + (size_t) slot * b.entry->bytes_per_expert, iov[i].iov_base, iov[i].iov_len);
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

    // ── R3：合并 preadv ────────────────────────────────────────────────────
    //
    // 专家布局是 expert-major：一个专家的 gate|up|down（tiled 或 raw）在文件里连续。
    // 因此 **物理 position 连续的 k 个专家** 在文件里也是一段连续区间；一次 preadv
    // 就能把整段读完，按「专家外层、family 内层」的 iovec 顺序落到各自的 slot。
    //
    // 两条实现路径（对应任务单 §1 R3 的 a/b）：
    //   a) zero-copy iovec：目标 slot 可直接写（tiled 离线包 / raw 非 staging）时，
    //      每个 (专家, family) 一个 iovec，一次 syscall 写进 slot，不经过中间缓冲。
    //      这里**不要求** slot 连号：iovec 各自带地址，文件顺序才是硬约束。
    //   b) scratch + scatter：后端要求 upload hook（raw 字节 → tiled）时，先 preadv 到
    //      可复用的 k*stride scratch（k ≤ LLAMA_MOE_MERGE_MAX_EXPERTS，scratch 上限
    //      LLAMA_MOE_MERGE_SCRATCH_MB），再逐 (专家, family) upload/memcpy 到 slot。
    //      拷贝的是**原始字节**，不做任何重排，tiled 语义不变。
    //
    // 只在同一次 install（同一 wave / 同一 deferred phase）内合并，绝不像素跨 phase：
    // pending 由 phase A 与 phase B 各自构建，两边的读不会拼在一起。
    struct run_io_outcome {
        int64_t ns = 0;
        size_t bytes = 0;
        bool scatter = false;
        llama_moe_io_span_timing io;
    };

    /// LLAMA_MOE_MERGE_READS: 0=关（默认，行为与改动前逐字节一致）、1=只统计不合并、
    /// 2=合并。非法值夹到 0..2。
    static int merge_reads_mode() {
        static const int mode = [] {
            const char * v = std::getenv("LLAMA_MOE_MERGE_READS");
            const int m = v ? std::atoi(v) : 0;
            return m < 0 ? 0 : (m > 2 ? 2 : m);
        }();
        return mode;
    }

    /// LLAMA_MOE_MERGE_PREFETCH: 0=关（默认，逐专家读、顺序也不变）、1=只统计投影、
    /// 2=真正排序 + 合并。与 LLAMA_MOE_MERGE_READS 正交。
    static int merge_prefetch_mode() {
        static const int mode = llama_moe::prefetch_merge::env_mode();
        return mode;
    }

    /// 单个 run 最多合并几个专家（默认 4）。它同时限制 iovec 数（4*3=12 ≪ IOV_MAX）。
    static int merge_max_experts() {
        static const int n = [] {
            const char * v = std::getenv("LLAMA_MOE_MERGE_MAX_EXPERTS");
            const int n = v ? std::atoi(v) : 4;
            return std::max(1, std::min(n, 64));
        }();
        return n;
    }

    /// scratch + scatter 路径的单次读缓冲上限（默认 16 MiB）。
    static size_t merge_scratch_bytes() {
        static const size_t n = [] {
            const char * v = std::getenv("LLAMA_MOE_MERGE_SCRATCH_MB");
            const long mb = v ? std::atol(v) : 16;
            return (size_t) std::max(1L, std::min(mb, 256L)) * 1024u * 1024u;
        }();
        return n;
    }

    /// 一次 preadv 读 k 个物理相邻的专家。返回 false = 布局不支持合并，调用方必须
    /// 逐专家回退（`read_expert_directv`）；返回 true 时 out 里是本段的耗时/字节/路径。
    ///
    /// `allow_merge` 由调用方的 `merge_gate::decide()` 给出；本函数不再自己读 env /
    /// read_mode，避免同一个门控在两处各写一份布尔式。
    bool read_run_directv(const layer_state & state, const pending_install * items, int k,
                          bool window_mode, bool allow_merge, run_io_outcome & out) {
        if (k <= 1 || !allow_merge) {
            return false;
        }
        const std::vector<binding> & bindings = window_mode ? state.dec_bindings   : state.bindings;
        const std::vector<size_t>  & order    = window_mode ? state.dec_pack_order : state.pack_order;
        const std::string          & path     = window_mode ? state.dec_pack_path : state.pack_path;
        const size_t base   = window_mode ? state.dec_pack_base   : state.pack_base;
        const size_t stride = window_mode ? state.dec_pack_stride : state.pack_stride;
        const int n_fam = (int) order.size();
        if (n_fam <= 0 || n_fam > 8 || stride == 0 || path.empty()) {
            return false;
        }
        int32_t pos0 = -1;
        for (int i = 0; i < k; ++i) {
            const int32_t e = items[i].expert;
            if (e < 0 || (size_t) e >= state.expert_to_pos.size() || items[i].slot < 0) {
                return false;
            }
            const int32_t p = state.expert_to_pos[(size_t) e];
            if (i == 0) {
                pos0 = p;
            } else if (p != pos0 + i) {
                return false;   // 不是物理连续段
            }
        }
        if (pos0 < 0 || (size_t) k * (size_t) n_fam > 1024) {   // IOV_MAX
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

        // a) 离线 tiled 包：每 family 的 tiled 字节数由后端给出；文件里每专家 stride
        //    必须恰好等于各 family tiled 字节之和，否则不是可合并的布局。
        const char * packed_dir = std::getenv("LLAMA_MOE_HTP_PACKED_DIR");
        if (packed_dir && *packed_dir) {
            using pack_fn = size_t (*)(void *, const void *, int, int64_t, int64_t);
            std::vector<size_t> fam_bytes((size_t) n_fam, 0);
            size_t packed_stride = 0;
            for (int f = 0; f < n_fam; ++f) {
                const binding & b = bindings[order[(size_t) f]];
                auto dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(b.tensor->buffer));
                auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
                auto pack = reg ? (pack_fn) ggml_backend_reg_get_proc_address(reg, b.entry->compact_q3k ?
                    "ggml_backend_pack_moe_expert_compact" : "ggml_backend_pack_moe_expert") : nullptr;
                if (!pack) {
                    return false;
                }
                const size_t bytes = pack(nullptr, nullptr, b.tensor->type, b.tensor->ne[0], b.tensor->ne[1]);
                if (!bytes) {
                    return false;
                }
                fam_bytes[(size_t) f] = bytes;
                packed_stride += bytes;
            }
            // 注意：tiled 包的每专家文件 stride = 各 family **tiled** 字节之和，
            // 与 manifest 里的 raw expert_stride（state.*_pack_stride）不是一回事
            // （Q3_K/Q4_K 的 tiled 尺寸都不同）。单专家路径也是用 packed_stride 算
            // 文件 offset 的，这里必须一致。
            if (packed_stride == 0) {
                return false;
            }
            for (int e = 0; e < k; ++e) {
                for (int f = 0; f < n_fam; ++f) {
                    const binding & b = bindings[order[(size_t) f]];
                    iov.push_back({ (uint8_t *) b.tensor->data + (size_t) items[e].slot * fam_bytes[(size_t) f],
                                    fam_bytes[(size_t) f] });
                    total += fam_bytes[(size_t) f];
                }
            }
            const size_t slash = path.find_last_of("/");
            const std::string packed_path = std::string(packed_dir) + "/" +
                path.substr(slash == std::string::npos ? 0 : slash + 1);
            const size_t offset = (size_t) pos0 * packed_stride;
            if (llama_moe::merge_read_hardening::span_needs_buffered_fallback(
                    moe_o_direct(), offset, total)) {
                return false;   // O_DIRECT 非对齐 -> 调用方逐专家回退（RK-3）
            }
            const int fd = fd_for(packed_path);
            readv_span(fd, offset, iov.data(), (int) iov.size(), &io);
#if defined(__linux__)
            const char * drop_pages = std::getenv("LLAMA_MOE_DROP_CACHED_EXPERT_PAGES");
            if (window_mode && drop_pages && *drop_pages != '0') {
                const int advice_error = posix_fadvise(fd, offset, packed_stride * (off_t) k, POSIX_FADV_DONTNEED);
                if (advice_error) {
                    moe_log("expert page-cache advice failed: %s", std::strerror(advice_error));
                }
            }
#endif
            if (verify_slot_enabled() &&
                !verify_slot_bytes(packed_path, offset, iov.data(), (int) iov.size())) {
                throw std::runtime_error("offline tiled merged expert slot verification failed");
            }
            out.scatter = false;
        } else {
            using upload_fn = bool (*)(ggml_tensor *, int32_t, const void *, size_t);
            std::vector<upload_fn> uploads((size_t) n_fam, nullptr);
            bool staging = false;
            size_t sum_bytes = 0;
            for (int f = 0; f < n_fam; ++f) {
                const binding & b = bindings[order[(size_t) f]];
                auto dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(b.tensor->buffer));
                if (dev) {
                    auto reg = ggml_backend_dev_backend_reg(dev);
                    uploads[(size_t) f] = (upload_fn) ggml_backend_reg_get_proc_address(reg,
                        "ggml_backend_upload_moe_expert");
                    staging = staging || uploads[(size_t) f] != nullptr;
                }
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
                for (int e = 0; e < k; ++e) {
                    for (int f = 0; f < n_fam; ++f) {
                        const binding & b = bindings[order[(size_t) f]];
                        const size_t bytes = b.entry->bytes_per_expert;
                        iov.push_back({ (uint8_t *) b.tensor->data + (size_t) items[e].slot * bytes, bytes });
                        total += bytes;
                    }
                }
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
    bool read_prefetch_run_directv(const layer_state & state,
                                   const std::vector<llama_moe::prefetch_merge::item> & items,
                                   const std::vector<int> & order,
                                   const llama_moe::prefetch_merge::unit & u,
                                   bool window_mode, run_io_outcome & out) {
        if (u.count <= 1) {
            return false;
        }
        const std::vector<binding> & bindings = window_mode ? state.dec_bindings   : state.bindings;
        const std::vector<size_t>  & fam_order = window_mode ? state.dec_pack_order : state.pack_order;
        const std::string          & path     = window_mode ? state.dec_pack_path : state.pack_path;
        const size_t base   = window_mode ? state.dec_pack_base   : state.pack_base;
        const size_t stride = window_mode ? state.dec_pack_stride : state.pack_stride;
        const int n_fam = (int) fam_order.size();
        if (n_fam <= 0 || n_fam > 8 || stride == 0 || path.empty()) {
            return false;
        }
        if ((size_t) u.count * (size_t) n_fam > 1024) {   // IOV_MAX
            return false;
        }
        int32_t pos0 = -1;
        for (int j = 0; j < u.count; ++j) {
            const auto & it = items[(size_t) order[(size_t) (u.first + j)]];
            if (it.slot < 0 || it.pos < 0) {
                return false;
            }
            if (j == 0) {
                pos0 = it.pos;
            } else if (it.pos != pos0 + j) {
                return false;   // 调用方传进来的不是连续段
            }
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
        const char * packed_dir = std::getenv("LLAMA_MOE_HTP_PACKED_DIR");
        if (packed_dir && *packed_dir) {
            using pack_fn = size_t (*)(void *, const void *, int, int64_t, int64_t);
            std::vector<size_t> fam_bytes((size_t) n_fam, 0);
            size_t packed_stride = 0;
            for (int f = 0; f < n_fam; ++f) {
                const binding & b = bindings[fam_order[(size_t) f]];
                auto dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(b.tensor->buffer));
                auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
                auto pack = reg ? (pack_fn) ggml_backend_reg_get_proc_address(reg, b.entry->compact_q3k ?
                    "ggml_backend_pack_moe_expert_compact" : "ggml_backend_pack_moe_expert") : nullptr;
                if (!pack) {
                    return false;
                }
                const size_t bytes = pack(nullptr, nullptr, b.tensor->type, b.tensor->ne[0], b.tensor->ne[1]);
                if (!bytes) {
                    return false;
                }
                fam_bytes[(size_t) f] = bytes;
                packed_stride += bytes;
            }
            if (packed_stride == 0) {
                return false;
            }
            const size_t offset = (size_t) pos0 * packed_stride;
            for (int j = 0; j < u.count; ++j) {
                const auto & it = items[(size_t) order[(size_t) (u.first + j)]];
                for (int f = 0; f < n_fam; ++f) {
                    const binding & b = bindings[fam_order[(size_t) f]];
                    iov.push_back({ (uint8_t *) b.tensor->data + (size_t) it.slot * fam_bytes[(size_t) f],
                                    fam_bytes[(size_t) f] });
                    total += fam_bytes[(size_t) f];
                }
            }
            if (llama_moe::merge_read_hardening::span_needs_buffered_fallback(
                    moe_o_direct(), offset, total)) {
                return false;   // O_DIRECT 对齐不满足 -> 逐专家回退
            }
            const size_t slash = path.find_last_of("/");
            const std::string packed_path = std::string(packed_dir) + "/" +
                path.substr(slash == std::string::npos ? 0 : slash + 1);
            const int fd = fd_for(packed_path);
            readv_span(fd, offset, iov.data(), (int) iov.size(), &io);
#if defined(__linux__)
            const char * drop_pages = std::getenv("LLAMA_MOE_DROP_CACHED_EXPERT_PAGES");
            if (window_mode && drop_pages && *drop_pages != '0') {
                const int advice_error = posix_fadvise(fd, offset, packed_stride * (off_t) u.count, POSIX_FADV_DONTNEED);
                if (advice_error) {
                    moe_log("expert page-cache advice failed: %s", std::strerror(advice_error));
                }
            }
#endif
            if (verify_slot_enabled() &&
                !verify_slot_bytes(packed_path, offset, iov.data(), (int) iov.size())) {
                throw std::runtime_error("offline tiled merged prefetch slot verification failed");
            }
            out.scatter = false;
        } else {
            using upload_fn = bool (*)(ggml_tensor *, int32_t, const void *, size_t);
            size_t sum_bytes = 0;
            for (int f = 0; f < n_fam; ++f) {
                const binding & b = bindings[fam_order[(size_t) f]];
                auto dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(b.tensor->buffer));
                auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
                auto upload = reg ? (upload_fn) ggml_backend_reg_get_proc_address(reg,
                    "ggml_backend_upload_moe_expert") : nullptr;
                if (upload) {
                    return false;   // raw staging/upload-hook：逐专家回退
                }
                sum_bytes += b.entry->bytes_per_expert;
            }
            if (sum_bytes != stride) {
                return false;
            }
            const size_t offset = base + (size_t) pos0 * stride;
            for (int j = 0; j < u.count; ++j) {
                const auto & it = items[(size_t) order[(size_t) (u.first + j)]];
                for (int f = 0; f < n_fam; ++f) {
                    const binding & b = bindings[fam_order[(size_t) f]];
                    const size_t bytes = b.entry->bytes_per_expert;
                    iov.push_back({ (uint8_t *) b.tensor->data + (size_t) it.slot * bytes, bytes });
                    total += bytes;
                }
            }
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
    void record_prefetch_projection(const llama_moe::prefetch_merge::stats & p) {
        if (p.experts <= 0) return;
        pf_proj_runs.fetch_add((uint64_t) p.runs, std::memory_order_relaxed);
        pf_proj_syscalls.fetch_add((uint64_t) p.syscalls, std::memory_order_relaxed);
        pf_proj_experts.fetch_add((uint64_t) p.experts, std::memory_order_relaxed);
        pf_proj_zerocopy.fetch_add((uint64_t) p.zerocopy_runs, std::memory_order_relaxed);
        pf_proj_scatter.fetch_add((uint64_t) p.scatter_runs, std::memory_order_relaxed);
    }

    void project_prefetch_tasks(const std::vector<lookahead_expert_prefetch::task> & tasks) {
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
    lookahead_expert_prefetch::read_result read_prefetch_one(const lookahead_expert_prefetch::task & t) {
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
    std::vector<lookahead_expert_prefetch::read_result> install_prefetch_batch(
        const std::vector<lookahead_expert_prefetch::task> & tasks) {
        using pf_result = lookahead_expert_prefetch::read_result;
        std::vector<pf_result> results(tasks.size(), pf_result::skipped);
        const int n = (int) tasks.size();
        if (n <= 0) return results;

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
                if (accepted) ++st.n_prefetch_published;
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

    static const uint8_t * host_data(const ggml_tensor * tensor) {
        if (!tensor || !tensor->data || (tensor->buffer && !ggml_backend_buffer_is_host(tensor->buffer))) {
            return nullptr;
        }
        return (const uint8_t *) tensor->data;
    }

    static uint8_t * host_data(ggml_tensor * tensor) {
        return const_cast<uint8_t *>(host_data((const ggml_tensor *) tensor));
    }

    void read_i32_ids(const ggml_tensor * tensor, std::vector<int32_t> & ids) const {
        const int64_t n_ids = tensor->ne[0];
        const int64_t n_tokens = tensor->ne[1];
        const size_t row_bytes = (size_t) n_ids * sizeof(int32_t);
        ids.resize((size_t) (n_ids * n_tokens));
        if (const uint8_t * src = host_data(tensor)) {
            for (int64_t token = 0; token < n_tokens; ++token) {
                memcpy(ids.data() + token * n_ids, src + (size_t) token * tensor->nb[1], row_bytes);
            }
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

    void write_i32_ids(ggml_tensor * tensor, const std::vector<int32_t> & ids) const {
        const int64_t n_ids = tensor->ne[0];
        const int64_t n_tokens = tensor->ne[1];
        const size_t row_bytes = (size_t) n_ids * sizeof(int32_t);
        if (ids.size() != (size_t) (n_ids * n_tokens)) {
            throw std::runtime_error("MoE slot id count does not match tensor shape");
        }
        if (uint8_t * dst = host_data(tensor)) {
            for (int64_t token = 0; token < n_tokens; ++token) {
                memcpy(dst + (size_t) token * tensor->nb[1], ids.data() + token * n_ids, row_bytes);
            }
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
    static run_stats accumulate_runs(const std::vector<pending_install> & pending,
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

    static void add_runs(run_stats & dst, const run_stats & src) {
        dst.n          += src.n;
        dst.syscalls   += src.syscalls;
        dst.experts    += src.experts;
        dst.max         = std::max(dst.max, src.max);
        dst.ok_n       += src.ok_n;
        dst.ok_ex      += src.ok_ex;
        dst.scatter_n  += src.scatter_n;
        dst.scatter_ex += src.scatter_ex;
    }

    static bool prefill_dec_ram_hit_enabled() {
        const char * v = std::getenv("LLAMA_MOE_PREFILL_DEC_RAM_HIT");
        if (!v || !*v) {
            return true;
        }
        return std::atoi(v) != 0;
    }

    bool prefill_pf_active() const {
        if (!shared_bank || model.moe_prefill_banks() < 2 || n_slots != n_expert) {
            return false;
        }
        const char * v = std::getenv("LLAMA_MOE_PREFILL_PREFETCH");
        return v && *v && std::atoi(v) != 0;
    }

    bool prefill_split_active() const {
        if (!prefill_pf_active() || n_expert > 512) {
            return false;
        }
        const char * v = std::getenv("LLAMA_MOE_PREFILL_SPLIT");
        if (!v || !*v) {
            return false;
        }
        return std::atoi(v) != 0;
    }

    struct bank_pf_state {
        int layer = -1;
        bool complete = false;
        std::array<std::atomic<uint8_t>, 512> ready{};
        std::atomic<int> ready_cnt{0};
        std::vector<uint8_t> planned;

        void reset_for_layer(int l, int n_exp) {
            layer = l;
            complete = false;
            ready_cnt.store(0, std::memory_order_relaxed);
            const int lim = std::min(n_exp, 512);
            for (int i = 0; i < lim; ++i) {
                ready[(size_t) i].store(0, std::memory_order_relaxed);
            }
            planned.assign((size_t) n_exp, 0);
        }
    };

    struct prefill_phase_b_state {
        bool active = false;
        bool has_b = false;
        bool need_warm = false;
        int n_rows = 0;
        std::vector<int32_t> ids_b;
        std::vector<int32_t> experts;
        std::vector<int32_t> full_slots;
    };

    install_timing install_pending(layer_state & state, const std::vector<pending_install> & pending,
                                   bool window_mode, bank_pf_state * pf_ready_dst = nullptr) {
        install_timing total;
        const int n = (int) pending.size();
        if (n <= 0) {
            return total;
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
        };
        std::vector<ram_hit> hits;
        std::vector<fam_pair> fams;
        std::atomic<size_t> ram_hit_next{0};
        bool ram_hit_overlapped = false;
        int64_t ram_hit_t0 = 0;
        size_t ram_hit_bytes_local = 0;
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

        if (!window_mode && !state.dec_overlaps_prefill && !state.dec_bindings.empty() &&
            prefill_dec_ram_hit_enabled() && state.bindings.size() == state.dec_bindings.size()) {
            hits.reserve((size_t) n);
            ssd_misses.reserve((size_t) n);
            for (const auto & item : pending) {
                int32_t src_slot = -1;
                if (state.manager) {
                    const auto o = state.manager->lookup(item.expert);
                    if (o.state == llama_moe::slot_manager::phase::resident && o.request.slot >= 0) {
                        src_slot = o.request.slot;
                    }
                } else {
                    const int32_t s = cached_slot(state, item.expert, true);
                    if (s >= 0) {
                        src_slot = s;
                    }
                }
                if (src_slot >= 0) {
                    hits.push_back({ src_slot, item.slot });
                } else {
                    ssd_misses.push_back(item);
                }
            }
            if (!hits.empty()) {
                fams.reserve(state.bindings.size());
                bool ok = true;
                for (const auto & dst : state.bindings) {
                    auto src = std::find_if(state.dec_bindings.begin(), state.dec_bindings.end(),
                        [&](const binding & b) { return b.entry == dst.entry; });
                    if (src == state.dec_bindings.end() || !dst.entry || !src->tensor->data || !dst.tensor->data) {
                        ok = false;
                        break;
                    }
                    fams.push_back({ (const uint8_t *) src->tensor->data,
                                     (uint8_t *) dst.tensor->data,
                                     dst.entry->bytes_per_expert });
                }
                if (ok) {
                    ram_hit_t0 = now_ns();
                    const size_t nh = hits.size();
                    for (const auto & fp : fams) ram_hit_bytes_local += nh * fp.bytes;
                    auto work = [&]() {
                        for (;;) {
                            const size_t idx = ram_hit_next.fetch_add(1, std::memory_order_relaxed);
                            if (idx >= nh) break;
                            const auto h = hits[idx];
                            for (const auto & fp : fams) {
                                std::memcpy(fp.dst_base + (size_t) h.dst_slot * fp.bytes,
                                            fp.src_base + (size_t) h.src_slot * fp.bytes,
                                            fp.bytes);
                            }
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
                        const int nth = (int) std::min<size_t>((size_t) std::max(1, moe_ssd_io_threads()), nh);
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
                        total.wall_ns += dt;
                        total.n += (int) nh;
                        total.bytes += ram_hit_bytes_local;
                        total.copy_bytes += ram_hit_bytes_local;
                        prefill_ram_hits.fetch_add((uint64_t) nh, std::memory_order_relaxed);
                        prefill_ram_bytes.fetch_add((uint64_t) ram_hit_bytes_local, std::memory_order_relaxed);
                    }
                    ssd_list = &ssd_misses;
                }
            }
        }

        const int n_ssd = (int) ssd_list->size();
        for (int offset = 0; offset < n_ssd; offset += kMoeSsdIoChunk) {
            const int n_wave = std::min(kMoeSsdIoChunk, n_ssd - offset);
            std::vector<pending_install> wave(
                ssd_list->begin() + offset, ssd_list->begin() + offset + n_wave);
            const install_timing t = install_packed_wave(state, wave, window_mode, pf_ready_dst);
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
        if (ram_hit_overlapped) {
            ram_hit_pool.wait();
            ram_hit_overlapped = false;
            const int64_t dt_all = now_ns() - ram_hit_t0;
            if (dt_all > total.wall_ns) total.wall_ns = dt_all;
            total.n += (int) hits.size();
            total.bytes += ram_hit_bytes_local;
            total.copy_bytes += ram_hit_bytes_local;
            prefill_ram_hits.fetch_add((uint64_t) hits.size(), std::memory_order_relaxed);
            prefill_ram_bytes.fetch_add((uint64_t) ram_hit_bytes_local, std::memory_order_relaxed);
        }
        return total;
    }

    install_timing install_packed_wave(layer_state & state, std::vector<pending_install> & pending,
                                       bool window_mode, bank_pf_state * pf_ready_dst = nullptr) {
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
        const llama_moe::merge_gate::decision gate = llama_moe::merge_gate::decide({
            merge_reads_mode(), merge_prefetch_mode(), io_budget ? 1 : 0, read_mode(),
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
        for (int i = 0; i < n; ) {
            int len = 1;
            if (merge_active) {
                const int32_t p0 = state.expert_to_pos[(size_t) pending[(size_t) i].expert];
                while (i + len < n && len < merge_max &&
                       state.expert_to_pos[(size_t) pending[(size_t) (i + len)].expert] == p0 + len) {
                    ++len;
                }
            }
            unit_first.push_back(i);
            unit_count.push_back(len);
            i += len;
        }
        const size_t n_units = unit_first.size();

        std::vector<std::exception_ptr> errs(n_units);
        std::vector<int64_t> dts(n_units, 0);
        std::vector<uint8_t> merged(n_units, 0);
        std::vector<uint8_t> scattered(n_units, 0);
        std::vector<llama_moe_io_span_timing> unit_io(n_units);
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
            for (int j = 0; j < count; ++j) {
                const auto & item = pending[(size_t) (first + j)];
                auto c = handoff_request(trace_context, item.request);
                c.io_id = item.io_id;
                handoff_trace.emit("IO_OWNER", c, item.expert, item.slot,
                    (int32_t) llama_moe::slot_manager::origin::demand);
            }
            // 本 unit 是否含 managed（READY=1 / slot_manager）request。合并失败时
            // managed 保持 fail-all（ownership 语义）；非 managed 才逐专家重读。
            bool unit_managed = false;
            for (int j = 0; j < count; ++j) {
                unit_managed = unit_managed || (bool) pending[(size_t) (first + j)].request;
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

        t.n_th = std::max(1, std::min(moe_ssd_io_threads(), (int) n_units));
        const int64_t wall0 = now_ns();
        handoff_trace.emit("DEMAND_WAVE_SUBMIT", trace_context, -1, -1, n, t.bytes);
        // 注意：单线程不能只调 read_unit(0) —— 那只会装第一个单元，
        // 其余单元被静默跳过，slot 里留着上一层/上一个 token 的旧权重，
        // 模型输出会错但不报错。这条路径只在 io_threads==1 时进入，
        // 默认 4 所以长期潜伏；把它做成可调后才会踩到。
        // 单线程还有个副作用：pending 是按物理 position 升序构建/排序的，而 experts 是
        // expert-major（offset = base + pos * stride），所以单线程等于**严格顺序读文件**，
        // 可能接近顺序读速率（实测比 4 线程的随机交织快）。
        if (t.n_th == 1) {
            for (size_t u = 0; u < n_units; ++u) {
                read_unit(u);
            }
        } else {
            std::atomic<size_t> next{0};
            auto work = [&]() {
                for (;;) {
                    const size_t u = next.fetch_add(1, std::memory_order_relaxed);
                    if (u >= n_units) break;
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

        // 每层一行，字段固定且带 schema/apk_sha。只统计本层 demand 读；
        // pread/copy/bytes 都是“实读”口径，requested_bytes 才是 n*pack_bytes。
        if (q4_io_timing_enabled()) {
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
                q4_io_apk_sha(), layer, (unsigned long long) ubatch,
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

    llama_moe::slot_manager::ticket wait_managed(layer_state & st, llama_moe::slot_manager::ticket request,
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

    static double ms_of(int64_t ns) {
        return ns / 1e6;
    }

    static double mib_of(size_t bytes) {
        return bytes / (1024.0 * 1024.0);
    }

    static double par_of(int64_t sum_ns, int64_t wall_ns) {
        if (wall_ns <= 0) {
            return 0.0;
        }
        return (double) sum_ns / (double) wall_ns;
    }

    bool should_log_ubatch(int n_tokens, uint64_t idx) const {
        // LLAMA_MOE_LOG_EVERY_STEP=1：每步都打，供性能归因用。
        // 稀疏打印时 counter 的累计窗口和 span 容易搞错（实测踩过），
        // 逐步打印后 span 恒为 1，消费方不用做任何归一。
        static const bool every = [] {
            const char * s = std::getenv("LLAMA_MOE_LOG_EVERY_STEP");
            return s && *s && *s != '0';
        }();
        if (every) {
            return true;
        }
        if (idx <= 8) {
            return true;
        }
        if (n_tokens <= 1) {
            return idx <= 4 || (idx % 32) == 0;
        }
        return (idx % 8) == 0;
    }

    /// 只有一个 env 显式存在时才输出 merge-gate 诊断；默认路径一行都不加，
    /// 旧日志因此仍逐字节可比。
    static bool merge_gate_log_enabled() {
        static const bool enabled = [] {
            // 「显式存在」按 getenv 非空指针判断：即使值是空串/0 也算用户设置了，
            // 此时打一行 env_off，方便确认日志开关本身生效。
            return std::getenv("LLAMA_MOE_MERGE_READS") != nullptr ||
                   std::getenv("LLAMA_MOE_MERGE_PREFETCH") != nullptr;
        }();
        return enabled;
    }

    static const char * merge_gate_managed_name(const llama_moe::merge_gate::inputs & in) {
        if (!in.any_managed && in.all_managed) return "none";
        if (in.any_managed && in.all_managed) return "all";
        return "mixed";
    }

    void record_merge_gate_demand(const llama_moe::merge_gate::decision & d, int n,
                                  bool any_managed, bool all_managed) {
        if (!merge_gate_log_enabled()) return;
        std::lock_guard<std::mutex> lock(merge_gate_mutex);
        merge_gate_state.demand_seen = true;
        merge_gate_state.demand_inputs.n = n;
        merge_gate_state.demand_inputs.any_managed = any_managed;
        merge_gate_state.demand_inputs.all_managed = all_managed;
        merge_gate_state.demand_decision = d;
    }

    void record_merge_gate_prefetch(const llama_moe::merge_gate::decision & d, int n) {
        if (!merge_gate_log_enabled()) return;
        std::lock_guard<std::mutex> lock(merge_gate_mutex);
        merge_gate_state.prefetch_seen = true;
        merge_gate_state.prefetch_inputs.n = n;
        merge_gate_state.prefetch_decision = d;
    }

    /// 每步（每个 ubatch）一行。字段固定，方便和手机日志/脚本对照：
    ///   merge-gate: reads=%d prefetch=%d io_budget=%d read_mode=%d managed=%s n=%d
    ///               -> demand=%d prefetch=%d reason=%s
    /// `demand`/`prefetch` 是门控是否允许合并（不表示本步真的发生了合并）；
    /// reason 选 demand 侧最常见的原因，demand 允许时再看 prefetch 侧。
    void log_merge_gate_step() {
        if (!merge_gate_log_enabled()) return;

        merge_gate_step snap;
        {
            std::lock_guard<std::mutex> lock(merge_gate_mutex);
            snap = merge_gate_state;
            merge_gate_state = merge_gate_step{};
        }

        const int reads    = merge_reads_mode();
        const int prefetch = merge_prefetch_mode();
        const int budget   = io_budget ? 1 : 0;
        const int rm       = read_mode();

        const char * managed = "none";
        int n = 0;
        if (snap.demand_seen) {
            n = snap.demand_inputs.n;
            managed = merge_gate_managed_name(snap.demand_inputs);
        } else if (snap.prefetch_seen) {
            n = snap.prefetch_inputs.n;
        }

        const bool demand_merge = snap.demand_seen && snap.demand_decision.merge_demand;
        const bool prefetch_merge = snap.prefetch_seen && snap.prefetch_decision.merge_prefetch;

        llama_moe::merge_gate::reason why = llama_moe::merge_gate::reason::ok;
        if (snap.demand_seen && !snap.demand_decision.merge_demand &&
            snap.demand_decision.why != llama_moe::merge_gate::reason::ok) {
            why = snap.demand_decision.why;
        } else if (snap.prefetch_seen && !snap.prefetch_decision.merge_prefetch &&
                   snap.prefetch_decision.why != llama_moe::merge_gate::reason::ok) {
            why = snap.prefetch_decision.why;
        } else if (!snap.demand_seen && !snap.prefetch_seen) {
            // 本步没有任何 demand/prefetch 批（全部命中）时也要给一个原因。
            why = llama_moe::merge_gate::decide({
                reads, prefetch, budget, rm, 0, false, true}).why;
        }

        moe_log("merge-gate: reads=%d prefetch=%d io_budget=%d read_mode=%d managed=%s "
                "n=%d -> demand=%d prefetch=%d reason=%s",
            reads, prefetch, budget, rm, managed, n,
            demand_merge ? 1 : 0, prefetch_merge ? 1 : 0,
            llama_moe::merge_gate::reason_name(why));
    }

    void flush_ubatch(const char * kind, uint64_t idx) {
        if (cur.n_layers <= 0) {
            return;
        }
        // 本步的**完整** I/O：主路径 + 预读。用全局计数器的增量，避免口径混淆。
        const uint64_t all_now = io_bytes_all.load(std::memory_order_relaxed);
        const uint64_t calls_now = io_calls_all.load(std::memory_order_relaxed);
        const int64_t proc_now = process_ns.load(std::memory_order_relaxed);
        const int64_t install_now = install_ns.load(std::memory_order_relaxed);
        const int64_t readids_now = readids_ns.load(std::memory_order_relaxed);
        const int64_t writeids_now = writeids_ns.load(std::memory_order_relaxed);
        const uint64_t arm_skip_now = lookahead.n_arm_skipped.load(std::memory_order_relaxed);
        const uint64_t wait_now     = lookahead.n_waits.load(std::memory_order_relaxed);
        const int64_t  wait_ns_now  = lookahead.n_wait_ns.load(std::memory_order_relaxed);
        const uint64_t pred_read_now = lookahead.n_pred_read.load(std::memory_order_relaxed);
        const uint64_t pf_hits_now = lookahead.n_hits.load(std::memory_order_relaxed);
        const uint64_t pf_pub_now  = lookahead.n_pred_published.load(std::memory_order_relaxed);
        const uint64_t pf_proj_runs_now = pf_proj_runs.load(std::memory_order_relaxed);
        const uint64_t pf_proj_syscalls_now = pf_proj_syscalls.load(std::memory_order_relaxed);
        const uint64_t all_delta = all_now - last_io_bytes;
        const uint64_t calls_delta = calls_now - last_io_calls;
        const int64_t proc_delta = proc_now - last_process_ns;
        // 子项与 pmgmt 用**同一段**增量（同一 span）。三者是 process_ns 的子集，
        // 差值 pmgmt_other 包含分配/淘汰/LRU/锁等待/统计等其余部分；若子项存在
        // 嵌套/重叠导致差值为负，如实打印负数，不 clamp。
        const int64_t install_delta = install_now - last_install_ns;
        const int64_t readids_delta = readids_now - last_readids_ns;
        const int64_t writeids_delta = writeids_now - last_writeids_ns;
        const int64_t pmgmt_other_delta =
            proc_delta - install_delta - readids_delta - writeids_delta;
        const uint64_t arm_skip_delta = arm_skip_now - last_arm_skipped;
        const uint64_t wait_delta = wait_now - last_wait_count;
        const int64_t wait_ns_delta = wait_ns_now - last_wait_ns;
        const uint64_t pred_read_delta = pred_read_now - last_pred_read;
        const uint64_t pf_hits_delta = pf_hits_now - last_pf_hits;
        const uint64_t pf_pub_delta  = pf_pub_now - last_pf_pub;
        const uint64_t pf_proj_runs_delta = pf_proj_runs_now - last_pf_proj_runs;
        const uint64_t pf_proj_syscalls_delta = pf_proj_syscalls_now - last_pf_proj_syscalls;
        last_io_bytes = all_now;
        last_io_calls = calls_now;
        last_process_ns = proc_now;
        last_install_ns = install_now;
        last_readids_ns = readids_now;
        last_writeids_ns = writeids_now;
        last_arm_skipped = arm_skip_now;
        last_wait_count = wait_now;
        last_wait_ns = wait_ns_now;
        last_pred_read = pred_read_now;
        last_pf_hits = pf_hits_now;
        last_pf_pub  = pf_pub_now;
        last_pf_proj_runs = pf_proj_runs_now;
        last_pf_proj_syscalls = pf_proj_syscalls_now;

        // 这些计数器只在 flush 时前进，而 flush 受 should_log_ubatch 节流。
        // 所以必须把「本次 flush 覆盖了多少步」一起打出来，否则消费方会把
        // 多步累计当成单步值（实测虚报过 24 倍）。`span=` 就是干这个的。
        const uint64_t span = idx > last_flush_idx ? idx - last_flush_idx : 1;
        last_flush_idx = idx;
        const int64_t flush_ns = now_ns();
        const double interval_s = (flush_ns - last_io_flush_ns) / 1e9;
        last_io_flush_ns = flush_ns;
        const double wall_s = cur.wall_ns / 1e9;
        const double mibs = wall_s > 0.0 ? (cur.bytes / (1024.0 * 1024.0)) / wall_s : 0.0;
        const double uniq = cur.n_layers > 0 ? (double) cur.unique_sum / (double) cur.n_layers : 0.0;
        const double avg_run = cur.runs.n > 0 ? (double) cur.runs.experts / (double) cur.runs.n : 0.0;
        // runs/step = cur.runs.n（本 ubatch 一条日志的窗口就是 step 的 span），
        // merge_syscalls/step = 按 MERGE_MAX_EXPERTS 切段后的 preadv 次数投影；
        // MERGE=0/1 的实际 syscall 数仍等于专家数（看同一行的 calls=）。
        const double scatter_pct = cur.runs.experts > 0
            ? 100.0 * (double) cur.runs.scatter_ex / (double) cur.runs.experts : 0.0;
        moe_log("%s #%llu tok=%d used=%d layers=%d unique/l=%.0f miss=%d hit=%d pack=%d/%d nth=%d "
                "pread_wall=%.0fms pread_sum=%.0fms bytes=%.0fMiB par=%.2f io=%.0fMiB/s "
                "readall=%.0fMiB calls=%llu realio=%.0fMiB/s interval_ms=%.1f span=%llu pmgmt=%.1fms "
                "pfskip=%llu pfwait=%llu/%.1fms pfread=%llu pfpub=%llu pfhit=%llu pfpredict=%llu pevsave=%llu pevforced=%llu pfcached=%llu usedpf=%llu "
                "runs=%d merge_syscalls=%d avg_run=%.1f max_run=%d zerocopy=%.0f%% scatter=%.0f%% "
                "prefetch_runs=%llu prefetch_syscalls=%llu prefetch_mode=%d "
                "install=%.1fms readids=%.1fms writeids=%.1fms pmgmt_other=%.1fms",
            kind,
            (unsigned long long) idx,
            cur.n_tokens,
            cur.n_used,
            cur.n_layers,
            uniq,
            cur.miss_sum,
            cur.unique_sum - cur.miss_sum,
            cur.pack_layers,
            cur.n_layers,
            cur.n_th,
            ms_of(cur.wall_ns),
            ms_of(cur.pread_sum_ns),
            mib_of(cur.bytes),
            par_of(cur.pread_sum_ns, cur.wall_ns),
            mibs,
            mib_of(all_delta),
            (unsigned long long) calls_delta,
            // Complete bytes and elapsed time cover the same logging interval.
            // This is process throughput, including compute between callbacks.
            interval_s > 0.0 ? (double) all_delta / (1024.0 * 1024.0) / interval_s : 0.0,
            interval_s * 1000.0,
            (unsigned long long) span,
            ms_of(proc_delta),
            (unsigned long long) arm_skip_delta,
            (unsigned long long) wait_delta,
            ms_of(wait_ns_delta),
            (unsigned long long) pred_read_delta,
            (unsigned long long) pf_pub_delta,
            (unsigned long long) pf_hits_delta,
            (unsigned long long) lookahead.n_predict_only.load(std::memory_order_relaxed),
            (unsigned long long) lookahead.n_evict_saved.load(std::memory_order_relaxed),
            (unsigned long long) lookahead.n_evict_forced.load(std::memory_order_relaxed),
            (unsigned long long) lookahead.n_pred_cached.load(std::memory_order_relaxed),
            (unsigned long long) lookahead.n_used_from_pf.load(std::memory_order_relaxed),
            cur.runs.n,
            cur.runs.syscalls,
            avg_run,
            cur.runs.max,
            cur.runs.experts > 0 ? 100.0 * (double) cur.runs.ok_ex / (double) cur.runs.experts : 0.0,
            scatter_pct,
            (unsigned long long) pf_proj_runs_delta,
            (unsigned long long) pf_proj_syscalls_delta,
            merge_prefetch_mode(),
            ms_of(install_delta),
            ms_of(readids_delta),
            ms_of(writeids_delta),
            ms_of(pmgmt_other_delta));
        cur = ubatch_acc{};
    }

    /// 整个进程的「合并读」汇总：先答「形状」（物理连续段多少、平均多长、多少要
    /// scratch 散写），再答「实际执行」（MERGE=2 下合并了多少次、省了多少 syscall）。
    /// 形状统计与 MERGE 开关无关（MERGE=0/1/2 都会算），所以可以直接对照 identity /
    /// ordered 两种 pack；执行计数只在 MERGE=2 时非零。
    void report_merge() {
        // R4a：预读合并的投影/执行计数。MERGE_PREFETCH=0 时明确标 disabled，
        // 不产生任何非零计数，旧日志解析不受影响。
        const int pmode = merge_prefetch_mode();
        if (pmode == 0) {
            moe_log("merge-prefetch-exec: disabled merge_prefetch=0");
        } else {
            const uint64_t pe = pf_proj_experts.load(std::memory_order_relaxed);
            if (pe > 0) {
                moe_log("merge-prefetch-scan: experts=%llu runs=%llu syscalls=%llu zerocopy_runs=%llu scatter_runs=%llu merge_prefetch=%d",
                    (unsigned long long) pe,
                    (unsigned long long) pf_proj_runs.load(std::memory_order_relaxed),
                    (unsigned long long) pf_proj_syscalls.load(std::memory_order_relaxed),
                    (unsigned long long) pf_proj_zerocopy.load(std::memory_order_relaxed),
                    (unsigned long long) pf_proj_scatter.load(std::memory_order_relaxed), pmode);
            }
            moe_log("merge-prefetch-exec: runs=%llu syscalls_saved=%llu zerocopy_runs=%llu scatter_runs=%llu "
                    "experts=%llu fallback_runs=%llu merge_prefetch=%d",
                (unsigned long long) pf_exec_runs.load(std::memory_order_relaxed),
                (unsigned long long) pf_exec_saved.load(std::memory_order_relaxed),
                (unsigned long long) pf_exec_zerocopy.load(std::memory_order_relaxed),
                (unsigned long long) pf_exec_scatter.load(std::memory_order_relaxed),
                (unsigned long long) pf_exec_experts.load(std::memory_order_relaxed),
                (unsigned long long) pf_exec_fallback.load(std::memory_order_relaxed), pmode);
        }
        if (g_runs.experts <= 0) {
            return;
        }
        const double avg_run = (double) g_runs.experts / (double) g_runs.n;
        const double zc_pct  = 100.0 * (double) g_runs.ok_ex / (double) g_runs.experts;
        const double sc_pct  = 100.0 * (double) g_runs.scatter_ex / (double) g_runs.experts;
        // 全合并（按 MERGE_MAX_EXPERTS 切段）后 syscall 数占「每专家一次」的比例。
        const double syscall_ratio = (double) g_runs.syscalls / (double) g_runs.experts;
        const uint64_t mr = n_merge_runs.load(std::memory_order_relaxed);
        const uint64_t me = n_merge_experts.load(std::memory_order_relaxed);
        const uint64_t mz = n_merge_zerocopy.load(std::memory_order_relaxed);
        const uint64_t ms = n_merge_scatter.load(std::memory_order_relaxed);
        const uint64_t mf = n_merge_fallback_runs.load(std::memory_order_relaxed);
        moe_log("merge-scan: experts=%d runs=%d avg_run=%.2f max_run=%d "
                "zerocopy=%.1f%% scatter_experts=%d (%.1f%%) "
                "syscalls=%d (%.1f%% of current, avg read = %.2f experts) merge=%d",
            g_runs.experts, g_runs.n, avg_run, g_runs.max,
            zc_pct, g_runs.scatter_ex, sc_pct,
            g_runs.syscalls, 100.0 * syscall_ratio, avg_run, merge_reads_mode());
        if (mr > 0 || mf > 0) {
            moe_log("merge-exec: runs=%llu experts=%llu zerocopy_runs=%llu scatter_runs=%llu "
                    "fallback_runs=%llu syscalls_saved=%llu",
                (unsigned long long) mr, (unsigned long long) me,
                (unsigned long long) mz, (unsigned long long) ms,
                (unsigned long long) mf,
                (unsigned long long) (me > mr ? me - mr : 0));
        }
    }

    void log_io(const char * tag) {        const uint64_t miss = stats.n_miss.load(std::memory_order_relaxed);
        if (miss == 0) {
            return;
        }
        const int64_t pread_ns = stats.pread_ns.load(std::memory_order_relaxed);
        const uint64_t bytes = stats.n_bytes.load(std::memory_order_relaxed);
        moe_log("total[%s]: miss=%llu bytes=%.1f MiB pread=%.0fms",
            tag,
            (unsigned long long) miss,
            mib_of((size_t) bytes),
            pread_ns / 1e6);
    }

    const llama_model & model;
    int32_t n_expert;
    int32_t n_slots;
    int n_enabled = 0;
    int n_pack_ok = 0;
    bool shared_bank = false;
    // 按层 decode 缓存：每层分到 [layer*W, (layer+1)*W) 一段私有 slot 窗口，
    // 窗口内 LRU 跨 token 保留。prefill 不用窗口（一层要用 100+ 专家，装不下 W），
    // 仍然是「整块 bank + 每层清空」。
    //
    // W = 0 表示关闭（退回原行为：所有层共享全部 slot、每层清空）。
    int32_t decode_window = 0;
    /// 窗口适用的最大批宽（行数）。1 = 只服务单 token decode（旧行为）；更大的值让
    /// 投机验证（DSpark，批宽 = n_max+1）这类**小批次**也走窗口，靠跨轮专家复用省读盘。
    ///
    /// 由 LLAMA_MOE_WINDOW_MAX_ROWS 给出想要值，再由 resolve_decode_window() 按
    /// 缓存区容量夹紧 —— 夹紧是必须的：装不下时 process() 是抛异常（运行期崩），
    /// 不是降级。上限另外受「批宽 < 32」约束：再大就走 mul_mat_id 路径，寻址不到
    /// 每层的 `.dec` 视图。
    int32_t window_max_rows = 1;
    /// `LLAMA_MOE_LIVE_UNION` 是否**真的**放宽了批宽（= 静态不变量成立，
    /// 见 resolve_live_union_rows）。false 时运行期复核一律跳过，
    /// 行为与未开该 env 时完全一致（包括没有任何 live-union 日志）。
    bool live_union_active = false;
    /// live-union 诊断计数（只在开关**生效**时累加；默认全 0，不打日志）。
    /// 为什么要它：日志会节流，跑 bench 时光看开头几行判断不出"到底淘汰了多少次"。
    std::atomic<uint64_t> lu_decisions{0}, lu_window{0}, lu_evict{0}, lu_yield{0}, lu_bank{0};
    /// 每层**预读暂存区**的 slot 数（= 预读深度 K）。
    ///
    /// 为什么单列一块：预读的条目是「下一步可能用到」，与「跨 token 复用」是两种
    /// 不同的价值。共用一个 LRU 时，预读会在窗口满时**把跨 token 的缓存条目淘汰掉**
    /// —— 等于预读破坏缓存。分区之后两者互不干扰，覆盖变成**并集**：
    ///   缓存区 [window_start, window_start + c)          跨 token LRU
    ///   预读区 [window_start + c, window_start + c + K)  每步重填，不参与 LRU 淘汰
    int32_t prefetch_slots = 0;
    /// 每层窗口的总宽度（c_il + K），下标 = layer index。见 layer_state::window_width。
    std::vector<int32_t> layer_width;
    /// 统一 LRU：预读与主路径共用**整个窗口**（不分区）。**默认开启**。
    ///
    /// 为什么分区反而慢（实测，每 24 步）：
    ///   分区   miss 53 | 预读写入 3022 | 用到的专家来自预读区 4568 | pmgmt 174ms
    ///   统一   miss 29 | 预读写入 1932 | 用到的专家来自预读区  888 | pmgmt 101ms
    /// 分区下预读区只保留 ~3 步（每步被重填），而 78% 被用到的专家都落在那里 ——
    /// 于是「热专家」用完就被冲掉、下次重读。统一 LRU 让它们自然进入跨 token LRU。
    ///
    /// 分区当初是为了防「预读把缓存成批挤出去」，但那个前提已被 arm 时的过滤消掉：
    /// 预读每层每步只新增约 2.4 个（而不是 8 个），不会造成成批淘汰。
    bool prefetch_unified = true;
    bool pf_probation = false;
    bool was_window = false;
    int protected_layer = -1;
    int last_moe_layer = -1;
    int first_moe_layer = -1;
    uint64_t graph_epoch = 0;
    bool h1_front = false;
    uint64_t h1_front_eligible = 0, h1_front_attempted = 0, h1_front_candidate_ids = 0;
    uint64_t n_prefill_ubatch = 0;
    uint64_t n_decode_step = 0;
    uint64_t window_unique = 0;
    uint64_t window_miss = 0;
    uint64_t bank_unique = 0;
    uint64_t bank_miss = 0;
    ubatch_acc cur;
    // 本 ubatch（一步）内最后一次 demand / prefetch 门控判定的快照。只在
    // LLAMA_MOE_MERGE_READS / MERGE_PREFETCH 显式设置时更新；prefetch worker 与
    // 主线程都会写，用独立 mutex 保护（不碰 state.mutex，避免热路径争用）。
    struct merge_gate_step {
        bool demand_seen = false;
        llama_moe::merge_gate::inputs demand_inputs;
        llama_moe::merge_gate::decision demand_decision;
        bool prefetch_seen = false;
        llama_moe::merge_gate::inputs prefetch_inputs;
        llama_moe::merge_gate::decision prefetch_decision;
    };
    merge_gate_step merge_gate_state;
    std::mutex merge_gate_mutex;
    run_stats g_runs;   // 整进程累计；process() 只在 ith==0 上跑，单线程，无需原子
    std::vector<layer_state> layers;
    std::vector<map_userdata> userdata;
    std::unordered_map<std::string, int> fds;         // 按路径缓存的 fd（缓冲或 O_DIRECT，全进程一致）
    std::unordered_map<std::string, int> buffered_fds; // 非对齐 O_DIRECT 回退用的普通 fd（懒打开）
    std::unordered_map<int, std::string> fd_paths;    // fd -> 路径，回退时据此换普通 fd
    std::mutex fd_mutex;
    std::mutex io_mutex;
    io_stats stats;
    moe_handoff_trace handoff_trace;
    std::atomic<uint64_t> manager_coalesced{0}, manager_promoted{0}, manager_joined{0}, manager_reused{0};
    std::atomic<uint64_t> manager_reads{0}, manager_evicted{0}, manager_stale{0}, manager_failed{0};
    std::atomic<uint64_t> manager_demand_reads{0}, manager_prefetch_reads{0}, manager_prewarm_reads{0}, manager_retry_reads{0};
    std::atomic<uint64_t> manager_quota_skipped{0}, manager_capacity_skipped{0};
    // Must outlive lookahead workers, including constructor unwinding.
    std::unique_ptr<llama_moe::io_admission> io_budget;
    std::vector<llama_moe::io_admission::key> io_needed_snapshot;
    lookahead_expert_prefetch lookahead;
    ggml_tensor * lookahead_pending = nullptr;

    std::atomic<bool> parked{false};
    std::mutex park_mutex;

    // ── 命中率扫描（诊断，默认关闭）──────────────────────────────────────
    // LLAMA_MOE_SWEEP=<path> 打开，把每个 decode 步、每一层的原始记录写成一行：
    //
    //   L<layer> E:<本层真实用的专家> P:<上一层给本层预测的专家（按分数降序）>
    //
    // 为什么 dump 原始数据而不是在 C++ 里算表：命中率只取决于路由本身，与硬件无关，
    // 所以可以在 Mac 上跑一次、把文件拿来随便分析。dump 之后 cap / K 想怎么扫都行，
    // 不用为每个组合重编译。分析脚本见项目文档里的 analyze_hits.py。
    FILE * sweep_fp = nullptr;
    std::vector<std::vector<int32_t>> sweep_pred;   // sweep_pred[L] = 给层 L 的预测（来自层 L-1）

    // ── 缓存预热表（LLAMA_MOE_PREWARM=<path>）────────────────────────────
    // 文件：每行一层，行号 = 模型层号（与 sweep dump 的 `L<layer>` 同一编号），
    // 行内是逗号/空白分隔的专家 id（`#` 起注释，空行/注释行不占层号）。
    // 第一行 = 层 0，第二行 = 层 1……
    std::vector<std::vector<int32_t>> prewarm_table;
    bool prewarm_enabled = false;
    bool prefill_warm_enabled = false;

    // ── 2-Bank Ping-Pong Prefill Lookahead Prefetcher ─────────────────────
    std::mutex prefill_pf_mtx;
    std::condition_variable prefill_pf_cv;
    std::thread prefill_pf_worker;
    bool prefill_pf_stop_flag = false;
    bool prefill_pf_busy = false;
    std::atomic<bool> prefill_pf_has_state{false};
    int prefill_pf_target = -1;
    std::vector<int32_t> prefill_pf_req;
    int prefill_pf_extra_layer = -1;
    std::vector<int32_t> prefill_pf_extra;
    int prefill_pf_next_target = -1;
    std::vector<int32_t> prefill_pf_next_req;
    int prefill_pf_done_layer = -1;
    std::vector<uint8_t> prefill_pf_done_mask;
    bank_pf_state bank_pf[2];
    std::vector<prefill_phase_b_state> phase_b_states;
    std::atomic<uint64_t> prefill_ram_hits{0};
    std::atomic<uint64_t> prefill_ram_bytes{0};
    std::atomic<uint64_t> prefill_pf_submitted{0};
    std::atomic<uint64_t> prefill_pf_hits{0};
    std::atomic<uint64_t> prefill_split_phase_a_slots{0};
    std::atomic<uint64_t> prefill_split_phase_b_slots{0};
    std::atomic<int64_t>  prefill_split_wait_a_ns{0};
    std::atomic<int64_t>  prefill_split_wait_b_ns{0};

    void prefill_pf_ensure_started() {
        if (prefill_pf_worker.joinable()) {
            return;
        }
        prefill_pf_stop_flag = false;
        prefill_pf_worker = std::thread([this]() {
            for (;;) {
                int target = -1;
                std::vector<int32_t> req;
                bool is_extra = false;
                {
                    std::unique_lock<std::mutex> lk(prefill_pf_mtx);
                    prefill_pf_cv.wait(lk, [&]() {
                        return prefill_pf_stop_flag ||
                               prefill_pf_target >= 0 ||
                               (prefill_pf_extra_layer >= 0 && !prefill_pf_extra.empty()) ||
                               (prefill_pf_next_target >= 0 && !prefill_pf_next_req.empty());
                    });
                    if (prefill_pf_stop_flag) {
                        return;
                    }
                    prefill_pf_busy = true;
                    if (prefill_pf_target >= 0) {
                        target = prefill_pf_target;
                        req = std::move(prefill_pf_req);
                        prefill_pf_req.clear();
                        prefill_pf_target = -1;
                    } else if (prefill_pf_extra_layer >= 0 && !prefill_pf_extra.empty()) {
                        target = prefill_pf_extra_layer;
                        req = std::move(prefill_pf_extra);
                        prefill_pf_extra.clear();
                        prefill_pf_extra_layer = -1;
                        is_extra = true;
                    } else if (prefill_pf_next_target >= 0 && !prefill_pf_next_req.empty()) {
                        target = prefill_pf_next_target;
                        req = std::move(prefill_pf_next_req);
                        prefill_pf_next_req.clear();
                        prefill_pf_next_target = -1;
                        auto & bp = bank_pf[target & 1];
                        bp.reset_for_layer(target, n_expert);
                        for (int32_t e : req) {
                            if (e >= 0 && e < n_expert) {
                                bp.planned[(size_t) e] = 1;
                            }
                        }
                        prefill_pf_cv.notify_all();
                    }
                }
                if (target >= 0 && target < (int) layers.size() && layers[(size_t) target].enabled && !req.empty()) {
                    auto & bp = bank_pf[target & 1];
                    try {
                        std::vector<pending_install> pf_pending;
                        pf_pending.reserve(req.size());
                        for (int32_t e : req) {
                            if (e >= 0 && e < n_expert &&
                                !bp.ready[(size_t) e].load(std::memory_order_relaxed)) {
                                pf_pending.push_back({ e, e, {}, 0 });
                            }
                        }
                        if (!pf_pending.empty()) {
                            if (!is_extra && pf_pending.size() > 64) {
                                const size_t mid = pf_pending.size() / 2;
                                std::vector<pending_install> w1(pf_pending.begin(), pf_pending.begin() + (ptrdiff_t) mid);
                                std::vector<pending_install> w2(pf_pending.begin() + (ptrdiff_t) mid, pf_pending.end());
                                install_pending(layers[(size_t) target], w1, /*window_mode=*/false, &bp);
                                {
                                    std::lock_guard<std::mutex> lk(prefill_pf_mtx);
                                    prefill_pf_cv.notify_all();
                                }
                                install_pending(layers[(size_t) target], w2, /*window_mode=*/false, &bp);
                            } else {
                                install_pending(layers[(size_t) target], pf_pending, /*window_mode=*/false, &bp);
                            }
                        }
                    } catch (const std::exception & ex) {
                        moe_log("prefill-pf-error: target=%d what=%s", target, ex.what());
                    } catch (...) {
                        moe_log("prefill-pf-error: target=%d unknown exception", target);
                    }
                    // Drain any extra misses appended for `target` while Wave 1/2 ran before marking complete.
                    for (;;) {
                        std::vector<int32_t> more;
                        {
                            std::lock_guard<std::mutex> lk(prefill_pf_mtx);
                            if (prefill_pf_extra_layer == target && !prefill_pf_extra.empty()) {
                                more = std::move(prefill_pf_extra);
                                prefill_pf_extra.clear();
                                prefill_pf_extra_layer = -1;
                            } else {
                                bp.complete = true;
                                prefill_pf_done_layer = target;
                                prefill_pf_done_mask.assign((size_t) n_expert, 0);
                                const int lim = std::min(n_expert, 512);
                                for (int e = 0; e < lim; ++e) {
                                    if (bp.ready[(size_t) e].load(std::memory_order_relaxed)) {
                                        prefill_pf_done_mask[(size_t) e] = 1;
                                    }
                                }
                                if (prefill_pf_target < 0 &&
                                    (prefill_pf_extra_layer < 0 || prefill_pf_extra.empty()) &&
                                    (prefill_pf_next_target < 0 || prefill_pf_next_req.empty())) {
                                    prefill_pf_busy = false;
                                }
                                break;
                            }
                        }
                        if (!more.empty()) {
                            try {
                                std::vector<pending_install> ep;
                                ep.reserve(more.size());
                                for (int32_t e : more) {
                                    if (e >= 0 && e < n_expert &&
                                        !bp.ready[(size_t) e].load(std::memory_order_relaxed)) {
                                        ep.push_back({ e, e, {}, 0 });
                                    }
                                }
                                if (!ep.empty()) {
                                    install_pending(layers[(size_t) target], ep, /*window_mode=*/false, &bp);
                                }
                            } catch (const std::exception & ex) {
                                moe_log("prefill-pf-extra-error: target=%d what=%s", target, ex.what());
                            } catch (...) {
                                moe_log("prefill-pf-extra-error: target=%d unknown exception", target);
                            }
                        }
                    }
                    prefill_pf_cv.notify_all();
                } else {
                    std::lock_guard<std::mutex> lk(prefill_pf_mtx);
                    if (prefill_pf_target < 0 &&
                        (prefill_pf_extra_layer < 0 || prefill_pf_extra.empty()) &&
                        (prefill_pf_next_target < 0 || prefill_pf_next_req.empty())) {
                        prefill_pf_busy = false;
                    }
                    prefill_pf_cv.notify_all();
                }
            }
        });
    }

    void prefill_pf_drain(bool invalidate_done) {
        if (!prefill_pf_has_state.load(std::memory_order_acquire)) {
            return;
        }
        std::unique_lock<std::mutex> lk(prefill_pf_mtx);
        prefill_pf_cv.wait(lk, [&]() {
            return !prefill_pf_busy &&
                   prefill_pf_target < 0 &&
                   (prefill_pf_extra_layer < 0 || prefill_pf_extra.empty()) &&
                   (prefill_pf_next_target < 0 || prefill_pf_next_req.empty());
        });
        if (invalidate_done) {
            prefill_pf_done_layer = -1;
            bank_pf[0].layer = -1;
            bank_pf[0].complete = false;
            bank_pf[1].layer = -1;
            bank_pf[1].complete = false;
            prefill_pf_has_state.store(false, std::memory_order_release);
        }
    }

    void prefill_pf_submit(int target, std::vector<int32_t> && experts) {
        if (experts.empty() || target < 0 || target >= (int) layers.size() || !layers[(size_t) target].enabled) {
            return;
        }
        prefill_pf_ensure_started();
        const size_t n_sub = experts.size();
        {
            std::unique_lock<std::mutex> lk(prefill_pf_mtx);
            prefill_pf_cv.wait(lk, [&]() {
                return !prefill_pf_busy &&
                       prefill_pf_target < 0 &&
                       (prefill_pf_extra_layer < 0 || prefill_pf_extra.empty()) &&
                       (prefill_pf_next_target < 0 || prefill_pf_next_req.empty());
            });
            auto & bp = bank_pf[target & 1];
            bp.reset_for_layer(target, n_expert);
            for (int32_t e : experts) {
                if (e >= 0 && e < n_expert) {
                    bp.planned[(size_t) e] = 1;
                }
            }
            prefill_pf_target = target;
            prefill_pf_req = std::move(experts);
            prefill_pf_done_layer = -1;
            prefill_pf_busy = true;
            prefill_pf_has_state.store(true, std::memory_order_release);
        }
        prefill_pf_submitted.fetch_add((uint64_t) n_sub, std::memory_order_relaxed);
        prefill_pf_cv.notify_one();
    }

    void prefill_pf_stop() {
        {
            std::lock_guard<std::mutex> lk(prefill_pf_mtx);
            prefill_pf_stop_flag = true;
        }
        prefill_pf_cv.notify_all();
        if (prefill_pf_worker.joinable()) {
            prefill_pf_worker.join();
        }
    }

    // Async prefill->decode RAM warm worker: overlaps ~5.5 ms/layer RAM->RAM warm_from_prefill
    // with the ~55 ms DSP execution of the current layer on bank[layer % 2].
    // Always drained at the start of the next process() call (and park/destructor), so bank[layer % 2]
    // is never overwritten and dec_bindings is never raced.
    std::mutex prefill_warm_mtx;
    std::condition_variable prefill_warm_cv;
    std::thread prefill_warm_worker;
    bool prefill_warm_stop_flag = false;
    bool prefill_warm_busy = false;
    std::atomic<bool> prefill_warm_active{false};
    int prefill_warm_layer = -1;
    std::vector<int32_t> prefill_warm_experts;
    std::vector<int32_t> prefill_warm_slots;
    int prefill_warm_n_rows = 0;

    void prefill_warm_ensure_started() {
        if (prefill_warm_worker.joinable()) {
            return;
        }
        prefill_warm_stop_flag = false;
        prefill_warm_worker = std::thread([this]() {
            for (;;) {
                int target = -1;
                std::vector<int32_t> exps;
                std::vector<int32_t> slts;
                int nrows = 0;
                {
                    std::unique_lock<std::mutex> lk(prefill_warm_mtx);
                    prefill_warm_cv.wait(lk, [&]() { return prefill_warm_stop_flag || prefill_warm_busy; });
                    if (prefill_warm_stop_flag) {
                        return;
                    }
                    target = prefill_warm_layer;
                    exps = std::move(prefill_warm_experts);
                    slts = std::move(prefill_warm_slots);
                    nrows = prefill_warm_n_rows;
                    prefill_warm_experts.clear();
                    prefill_warm_slots.clear();
                }
                if (target >= 0 && target < (int) layers.size()) {
                    try {
                        warm_from_prefill(layers[(size_t) target], target, exps, slts, nrows);
                        layers[(size_t) target].dec_warmed_once = true;
                    } catch (...) {
                    }
                }
                {
                    std::lock_guard<std::mutex> lk(prefill_warm_mtx);
                    prefill_warm_busy = false;
                    prefill_warm_active.store(false, std::memory_order_release);
                }
                prefill_warm_cv.notify_all();
            }
        });
    }

    void prefill_warm_drain() {
        if (!prefill_warm_active.load(std::memory_order_acquire)) {
            return;
        }
        std::unique_lock<std::mutex> lk(prefill_warm_mtx);
        prefill_warm_cv.wait(lk, [&]() { return !prefill_warm_busy; });
    }

    void prefill_warm_submit(int target, std::vector<int32_t> && exps, std::vector<int32_t> && slts, int nrows) {
        prefill_warm_ensure_started();
        {
            std::unique_lock<std::mutex> lk(prefill_warm_mtx);
            prefill_warm_cv.wait(lk, [&]() { return !prefill_warm_busy; });
            prefill_warm_layer = target;
            prefill_warm_experts = std::move(exps);
            prefill_warm_slots = std::move(slts);
            prefill_warm_n_rows = nrows;
            prefill_warm_busy = true;
            prefill_warm_active.store(true, std::memory_order_release);
        }
        prefill_warm_cv.notify_one();
    }

    void prefill_warm_stop() {
        {
            std::lock_guard<std::mutex> lk(prefill_warm_mtx);
            prefill_warm_stop_flag = true;
        }
        prefill_warm_cv.notify_all();
        if (prefill_warm_worker.joinable()) {
            prefill_warm_worker.join();
        }
    }

    /// 预热读入后的落位记录（层、专家、窗口内 slot 下标）。
    /// 阶段切换时用它「重新发布」映射 —— 数据没被 prefill 碰（物理分离），只有映射被清。
    struct prewarm_place { int32_t layer; int32_t expert; int32_t slot; };
    std::vector<prewarm_place> prewarm_placed;
    /// 是否已读入且尚未被阶段切换消费。consumed 时置回 false（一次性），
    /// park（每轮结束）也会清掉 —— 下一轮必须重新 prewarm_experts()。
    bool prewarm_ready = false;

    void prewarm_init() {
        const char * path = std::getenv("LLAMA_MOE_PREWARM");
        if (!path || !*path) {
            return;
        }
        FILE * fp = std::fopen(path, "r");
        if (!fp) {
            moe_log("prewarm: 打不开表文件 %s", path);
            return;
        }
        prewarm_table.assign(layers.size(), {});
        char buf[16384];
        int li = 0;
        int total = 0;
        while (li < (int) layers.size() && std::fgets(buf, sizeof(buf), fp)) {
            const char * p = buf;
            while (*p == ' ' || *p == '\t') {
                ++p;
            }
            if (*p == '#' || *p == '\n' || *p == '\r' || *p == '\0') {
                continue;   // 注释 / 空行不占层号
            }
            std::vector<int32_t> ids;
            while (*p) {
                while (*p == ' ' || *p == '\t' || *p == ',') {
                    ++p;
                }
                if (!*p || *p == '\n' || *p == '\r' || *p == '#') {
                    break;
                }
                char * end = nullptr;
                const long v = std::strtol(p, &end, 10);
                if (end == p) {
                    ++p;
                    continue;
                }
                if (v >= 0 && v < n_expert) {
                    ids.push_back((int32_t) v);
                }
                p = end;
            }
            prewarm_table[(size_t) li] = std::move(ids);
            total += (int) prewarm_table[(size_t) li].size();
            li++;
        }
        std::fclose(fp);
        prewarm_enabled = total > 0 && decode_window > 0;
        moe_log("prewarm: 表 %s -> %d 层 / %d 个专家, decode_window=%d, enabled=%s",
                path, li, total, (int) decode_window, prewarm_enabled ? "on" : "off");
        if (decode_window <= 0) {
            moe_log("prewarm: 窗口未开（LLAMA_MOE_DECODE_WINDOW=0），预热不会生效");
        }
        // 持久 pin：把热表钉进窗口，LRU 永不淘汰（`LLAMA_MOE_PREWARM_PIN=0` 可关）。
        // 与每步清的 protected_experts 不同，这份是常驻的。
        if (prewarm_enabled) {
            const char * pv = std::getenv("LLAMA_MOE_PREWARM_PIN");
            const bool pin = !(pv && *pv && *pv == '0');
            int n_pin_layers = 0, n_pin_total = 0;
            for (size_t il = 0; il < prewarm_table.size() && il < layers.size(); ++il) {
                auto & st = layers[il];
                std::fill(st.pinned_experts.begin(), st.pinned_experts.end(), 0);
                if (!pin) {
                    continue;
                }
                int n_pin = 0;
                for (int32_t e : prewarm_table[il]) {
                    if (e >= 0 && e < (int32_t) st.pinned_experts.size() && !st.pinned_experts[(size_t) e]) {
                        st.pinned_experts[(size_t) e] = 1;
                        ++n_pin;
                    }
                }
                const int32_t cap = st.window_width > 0 ? st.window_width - prefetch_slots : 0;
                if (cap > 0 && n_pin > cap) {
                    moe_log("prewarm: layer %zu 的 pin %d 超过容量 %d，本层不 pin", il, n_pin, (int) cap);
                    std::fill(st.pinned_experts.begin(), st.pinned_experts.end(), 0);
                    n_pin = 0;
                }
                if (n_pin > 0) {
                    ++n_pin_layers;
                    n_pin_total += n_pin;
                }
            }
            moe_log("prewarm: pin %s（%d 层 / %d 个专家常驻，LRU 不淘汰）",
                    pin ? "on" : "off", n_pin_layers, n_pin_total);
        }
    }

    void sweep_init() {
        const char * path = std::getenv("LLAMA_MOE_SWEEP");
        if (!path || !*path) {
            return;
        }
        sweep_fp = fopen(path, "w");
        if (!sweep_fp) {
            moe_log("sweep: 无法打开 %s", path);
            return;
        }
        sweep_pred.assign(layers.size(), {});
        fprintf(sweep_fp, "# layer real_experts | predicted_experts(desc)\n");
        moe_log("sweep: 记录到 %s（每 decode 步每层一行）", path);
    }

    void sweep_write(int layer, const std::vector<int32_t> & used, const std::vector<int32_t> & pred) {
        if (!sweep_fp) {
            return;
        }
        fprintf(sweep_fp, "L%d E:", layer);
        for (size_t i = 0; i < used.size(); ++i) {
            fprintf(sweep_fp, "%s%d", i ? "," : "", used[i]);
        }
        fprintf(sweep_fp, " P:");
        for (size_t i = 0; i < pred.size(); ++i) {
            fprintf(sweep_fp, "%s%d", i ? "," : "", pred[i]);
        }
        fprintf(sweep_fp, "\n");
    }

    /// prefill 时记录**最后一个 token** 用的专家（`P<layer> E:...`）。
    ///
    /// 用途：验证「prefill 能否给 decode 留一份初始缓存」。
    /// prefill 每层要用 100+ 个专家，装不进按层窗口（c=24），所以 prefill 必须用
    /// 整块 bank、逐层清空 —— 结束时 bank 里只剩最后一层的数据。但**最后一个 token
    /// 用的 8 个专家是 decode 第一步最可能的邻居**，可以单独留下来当种子。
    void sweep_write_prefill(int layer, const int32_t * ids, int n_ids, int n_tokens) {
        if (!sweep_fp || n_tokens <= 0) {
            return;
        }
        const int32_t * last = ids + (size_t) (n_tokens - 1) * n_ids;
        fprintf(sweep_fp, "P%d E:", layer);
        for (int i = 0; i < n_ids; ++i) {
            fprintf(sweep_fp, "%s%d", i ? "," : "", last[i]);
        }
        fprintf(sweep_fp, "\n");
    }

    std::vector<ggml_backend_buffer_t> expert_buffers() const {
        std::set<ggml_backend_buffer_t> uniq;
        auto add = [&](const std::vector<binding> & bs) {
            for (const auto & b : bs) {
                ggml_tensor * t = b.tensor;
                if (!t) {
                    continue;
                }
                ggml_backend_buffer_t buf = t->buffer;
                if (!buf && t->view_src) {
                    buf = t->view_src->buffer;
                }
                if (buf) {
                    uniq.insert(buf);
                }
            }
        };
        for (const auto & st : layers) {
            add(st.bindings);
            add(st.dec_bindings);
        }
        return { uniq.begin(), uniq.end() };
    }

    void park_expert_memory() {
        if (!park_window_enabled()) {
            return;
        }
        prefill_warm_drain();
        prefill_pf_drain(true);
        lookahead.drain();
        std::lock_guard<std::mutex> lk(park_mutex);
        if (parked.load(std::memory_order_relaxed)) {
            return;
        }
        // 一轮结束：窗口数据随本轮 decode churn 过，落位记录作废。
        prewarm_ready = false;
        prewarm_placed.clear();
        int n_ok = 0;
        for (ggml_backend_buffer_t buf : expert_buffers()) {
            metal_buf_fn fn = lookup_metal_buf_fn(buf, "ggml_backend_metal_buffer_park");
            if (fn && fn(buf)) {
                n_ok++;
            }
        }
        for (auto & st : layers) {
            if (st.enabled) {
                std::lock_guard<std::mutex> state_lock(st.mutex);
                st.dec_warmed_once = false;
                if (st.manager) {
                    st.manager->release_selected(); st.manager->reset_binding();
                    handoff_trace.emit("BINDING_RESET", {0, graph_epoch, (int32_t) (&st - layers.data()), 0, "control", 0,
                        "window", st.manager->binding_generation()});
                }
                clear_layer_cache(st);
            }
        }
        protected_layer = -1;
        was_window = false;
        parked.store(true, std::memory_order_release);
        moe_log("park expert memory: %d metal buffer(s)", n_ok);
    }

    void ensure_unparked() {
        if (!parked.load(std::memory_order_acquire)) {
            return;
        }
        std::lock_guard<std::mutex> lk(park_mutex);
        if (!parked.load(std::memory_order_relaxed)) {
            return;
        }
        for (ggml_backend_buffer_t buf : expert_buffers()) {
            metal_buf_fn fn = lookup_metal_buf_fn(buf, "ggml_backend_metal_buffer_unpark");
            if (fn && !fn(buf)) {
                throw std::runtime_error("failed to unpark MoE expert Metal buffer");
            }
        }
        parked.store(false, std::memory_order_release);
        moe_log("unparked expert memory");
    }
};

void llama_moe_slot_runtime::map_custom(
        ggml_tensor * dst,
        const ggml_tensor * src,
        int ith,
        int nth,
        void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    auto * data = static_cast<llama_moe_slot_runtime::impl::map_userdata *>(userdata);
    // 这里在**图执行期间**被调用（CPU 自定义 op），所以这段耗时直接落在关键路径上。
    // 每层一次、每 token 40 次，量出来才能知道它是不是瓶颈。
    const int64_t t0 = now_ns();
    // process() 在 first_moe_layer 上会递增 graph_epoch；MAP_BEGIN/END 必须带同一个
    // epoch，否则每 verify 的第一层会被记到上一轮。
    auto * pimpl = data->runtime->pimpl.get();
    const uint64_t epoch = pimpl->graph_epoch + (data->layer == pimpl->first_moe_layer ? 1 : 0);
    const moe_handoff_context map_context = {0, epoch, data->layer, (int32_t) src->ne[1], "graph", 0, "graph"};
    moe_handoff_map_span map_span(&pimpl->handoff_trace, map_context, t0);
    data->runtime->process(data->layer, src, dst);
    const int64_t t1 = now_ns();
    data->runtime->add_process_ns(t1 - t0);
    map_span.finish(t1);
}

void llama_moe_slot_runtime::map_custom_lookahead(
        ggml_tensor * dst,
        const ggml_tensor * a,
        const ggml_tensor * b,
        int ith,
        int nth,
        void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    auto * data = static_cast<llama_moe_slot_runtime::impl::map_userdata *>(userdata);
    const int64_t t0 = now_ns();
    auto * pimpl = data->runtime->pimpl.get();
    const uint64_t epoch = pimpl->graph_epoch + (data->layer == pimpl->first_moe_layer ? 1 : 0);
    const moe_handoff_context map_context = {0, epoch, data->layer, (int32_t) a->ne[1], "graph", 0, "graph"};
    moe_handoff_map_span map_span(&pimpl->handoff_trace, map_context, t0);
    data->runtime->process(data->layer, a, dst, b);
    const int64_t t1 = now_ns();
    data->runtime->add_process_ns(t1 - t0);
    map_span.finish(t1);
}

void llama_moe_slot_runtime::map_custom_prefill_a(
        ggml_tensor * dst,
        const ggml_tensor * src,
        int ith,
        int nth,
        void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    auto * data = static_cast<llama_moe_slot_runtime::impl::map_userdata *>(userdata);
    const int64_t t0 = now_ns();
    data->runtime->process(data->layer, src, dst, /*deferred=*/true, nullptr);
    data->runtime->add_process_ns(now_ns() - t0);
}

void llama_moe_slot_runtime::map_custom_prefill_a_lookahead(
        ggml_tensor * dst,
        const ggml_tensor * a,
        const ggml_tensor * b,
        int ith,
        int nth,
        void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    auto * data = static_cast<llama_moe_slot_runtime::impl::map_userdata *>(userdata);
    const int64_t t0 = now_ns();
    data->runtime->process(data->layer, a, dst, /*deferred=*/true, b);
    data->runtime->add_process_ns(now_ns() - t0);
}

void llama_moe_slot_runtime::map_custom_prefill_b(
        ggml_tensor * dst,
        const ggml_tensor * a,
        const ggml_tensor * b,
        int ith,
        int nth,
        void * userdata) {
    GGML_UNUSED(a);
    GGML_UNUSED(b);
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    auto * data = static_cast<llama_moe_slot_runtime::impl::map_userdata *>(userdata);
    const int64_t t0 = now_ns();
    data->runtime->process_prefill_phase_b(data->layer, dst);
    data->runtime->add_process_ns(now_ns() - t0);
}

llama_moe_slot_runtime::llama_moe_slot_runtime(const llama_model & model) :
    pimpl(std::make_unique<impl>(model)) {
    for (auto & item : pimpl->userdata) {
        item.runtime = this;
    }
}

llama_moe_slot_runtime::~llama_moe_slot_runtime() = default;

// Compatibility shims for the A2 graph-error hooks merged from main. The
// branch records failures through its own deferred/list path; keep the public
// contract (never report a stale error) and drop any pending deferred reads.
bool llama_moe_slot_runtime::graph_failed() const {
    return false;
}

bool llama_moe_slot_runtime::clear_graph_error() {
    return false;
}

void llama_moe_slot_runtime::discard_deferred() {
    for (auto & pending : pimpl->deferred) {
        pending.clear();
    }
}

bool llama_moe_slot_runtime::uses_layer(int layer) const {
    return layer >= 0 && layer < (int) pimpl->layers.size() && pimpl->layers[layer].enabled;
}

int llama_moe_slot_runtime::matmul_split() const {
    return pimpl->matmul_split;
}

/// A2 的 phase B 节点：把 slot_ids 拷一份作为输出（这样本节点自然依赖 phase A），
/// 同时依赖前段专家的 matmul 输出 `b` —— 于是调度器会把它排在前段算完之后、
/// 后段 matmul 之前执行。
void llama_moe_slot_runtime::map_custom_deferred(
        ggml_tensor * dst, const ggml_tensor * a, const ggml_tensor * b,
        int ith, int nth, void * userdata) {
    GGML_UNUSED(nth);
    GGML_UNUSED(b);
    if (ith != 0) {
        return;
    }
    auto * data = static_cast<llama_moe_slot_runtime::impl::map_userdata *>(userdata);
    memcpy(dst->data, a->data, ggml_nbytes(a));
    data->runtime->process_deferred(data->layer);
}

ggml_tensor * llama_moe_slot_runtime::build_deferred_trigger(
        ggml_context * ctx, ggml_tensor * slot_ids, ggml_tensor * dep, int layer) {
    return ggml_map_custom2(ctx, slot_ids, dep, map_custom_deferred, 1, &pimpl->userdata[(size_t) layer]);
}

ggml_tensor * llama_moe_slot_runtime::build_prefill_phase_a(
        ggml_context * ctx, ggml_tensor * expert_ids, int layer) {
    if (!uses_layer(layer)) {
        return expert_ids;
    }
    ggml_tensor * pred = pimpl->lookahead_pending;
    pimpl->lookahead_pending = nullptr;
    if ((pimpl->lookahead.enabled || prefill_prefetch_enabled()) && pred) {
        return ggml_map_custom2(ctx, expert_ids, pred, map_custom_prefill_a_lookahead, 1, &pimpl->userdata[(size_t) layer]);
    }
    return ggml_map_custom1(ctx, expert_ids, map_custom_prefill_a, 1, &pimpl->userdata[(size_t) layer]);
}

ggml_tensor * llama_moe_slot_runtime::build_prefill_phase_b(
        ggml_context * ctx, ggml_tensor * ids_a, ggml_tensor * dep, int layer) {
    return ggml_map_custom2(ctx, ids_a, dep, map_custom_prefill_b, 1, &pimpl->userdata[(size_t) layer]);
}

void llama_moe_slot_runtime::process_prefill_phase_b(int layer, ggml_tensor * ids_b) {
    if (layer < 0 || layer >= (int) pimpl->layers.size()) {
        return;
    }
    if ((size_t) layer >= pimpl->phase_b_states.size() || !pimpl->phase_b_states[(size_t) layer].active) {
        const size_t n = (size_t) ids_b->ne[0] * (size_t) ids_b->ne[1];
        std::vector<int32_t> empty_ids(n, -1);
        pimpl->write_i32_ids(ids_b, empty_ids);
        return;
    }
    auto & pbs = pimpl->phase_b_states[(size_t) layer];
    auto & state = pimpl->layers[(size_t) layer];
    if (pbs.has_b) {
        const int64_t tw0 = now_ns();
        auto & bp = pimpl->bank_pf[layer & 1];
        std::unique_lock<std::mutex> lk(pimpl->prefill_pf_mtx);
        pimpl->prefill_pf_cv.wait(lk, [&]() {
            return bp.layer != layer || bp.complete || pimpl->prefill_pf_stop_flag;
        });
        const int64_t dw = now_ns() - tw0;
        pimpl->prefill_split_wait_b_ns.fetch_add(dw, std::memory_order_relaxed);
        int not_ready = 0;
        for (int32_t e : pbs.experts) {
            if (e >= 0 && e < 512 && !bp.ready[(size_t) e].load(std::memory_order_acquire)) {
                not_ready++;
            }
        }
        if (not_ready > 0 || bp.layer != layer) {
            moe_log("prefill-phase-b-ERROR: layer=%d bp.layer=%d bp.complete=%d not_ready=%d",
                    layer, bp.layer, bp.complete ? 1 : 0, not_ready);
        }
    }
    {
        const int64_t t0 = now_ns();
        pimpl->write_i32_ids(ids_b, pbs.ids_b);
        pimpl->writeids_ns.fetch_add(now_ns() - t0, std::memory_order_relaxed);
    }
    if (pbs.need_warm && pimpl->prefill_warm_rows() > 0 && !state.dec_overlaps_prefill) {
        if (!pimpl->verify_slot_enabled()) {
            pimpl->prefill_warm_submit(layer, std::move(pbs.experts), std::move(pbs.full_slots), pbs.n_rows);
        } else {
            pimpl->warm_from_prefill(state, layer, pbs.experts, pbs.full_slots, pbs.n_rows);
            state.dec_warmed_once = true;
        }
    }
    pbs.active = false;
    pbs.ids_b.clear();
    pbs.experts.clear();
    pbs.full_slots.clear();
}

void llama_moe_slot_runtime::add_process_ns(int64_t ns) {
    pimpl->process_ns.fetch_add(ns, std::memory_order_relaxed);
}

bool llama_moe_slot_runtime::lookahead_prefetch_enabled() const {
    return pimpl->lookahead.enabled;
}

bool llama_moe_slot_runtime::prefill_prefetch_enabled() const {
    return pimpl->prefill_pf_active();
}

bool llama_moe_slot_runtime::prefill_split_overlap_enabled() const {
    return pimpl->prefill_split_active();
}

bool llama_moe_slot_runtime::prefill_cache_warmed() const {
    for (const auto & st : pimpl->layers) {
        if (st.enabled && !st.dec_overlaps_prefill) {
            return st.dec_warmed_once;
        }
    }
    return false;
}

void llama_moe_slot_runtime::prefetch_first_layer(int n_rows) {
    if (n_rows <= lookahead_prefetch_max_rows() || !pimpl->prefill_pf_active()) {
        return;
    }
    const int l0 = pimpl->first_moe_layer;
    if (l0 < 0 || (size_t) l0 >= pimpl->layers.size() || !pimpl->layers[(size_t) l0].enabled) {
        return;
    }
    ensure_unparked();
    if (pimpl->lookahead.enabled) {
        pimpl->lookahead.reset();
        pimpl->lookahead.drain();
    }
    pimpl->prefill_warm_drain();
    pimpl->prefill_pf_drain(true);
    if (pimpl->protected_layer >= 0) {
        auto & previous = pimpl->layers[(size_t) pimpl->protected_layer];
        std::lock_guard<std::mutex> release(previous.mutex);
        if (previous.manager) {
            previous.manager->release_selected();
        } else {
            std::fill(previous.protected_experts.begin(), previous.protected_experts.end(), 0);
        }
        pimpl->protected_layer = -1;
    }
    if (pimpl->model.moe_phase_reuse()) {
        for (auto & st : pimpl->layers) {
            if (!st.enabled || !st.dec_overlaps_prefill) continue;
            std::lock_guard<std::mutex> lk(st.mutex);
            if (st.manager) st.manager->reset_binding();
            llama_moe_slot_runtime::impl::clear_layer_cache(st);
        }
    }
    std::vector<int32_t> pf_all((size_t) pimpl->n_expert);
    for (int32_t e = 0; e < pimpl->n_expert; ++e) {
        pf_all[(size_t) e] = e;
    }
    pimpl->prefill_pf_submit(l0, std::move(pf_all));
}

int llama_moe_slot_runtime::lookahead_prefetch_depth() const {
    return pimpl->lookahead.enabled ? (int) pimpl->lookahead.depth : 0;
}

/// 跨层流水 horizon：一次性把接下来 horizon 层的 gate 都算出来（都用当前层的
/// attn_post_norm 当 hidden 的近似），于是读盘可以提前 horizon 层发起。
/// **默认 2**；1 = 旧行为；上限 8（再多预测精度会崩，见 exps/pipe-in-layer 的 recall(k)）。
int llama_moe_slot_runtime::lookahead_horizon() const {
    // 这里**直接给值**，不再看 pimpl->lookahead.enabled。
    //
    // 原因（2026-11-05 由独立评审纠正过一次）：**在启用预取且 depth 有效时**，
    // `enabled` 在构造期就由 init() → set_depth() 置 true（见 `:424` → `:451`），
    // 建图时早已是 true；env 关掉预取、或 bank 太小导致 depth 归一化为 0 时才是 false。
    // 而唯一调用方 qwen35moe 外层已经用 `lookahead_prefetch_enabled()`（= 同一个 enabled）
    // 闸过一遍：它为 false 时**一块预测都不建**。所以原来的 `if (!enabled) return 1;`
    // 在可达路径上不可达，删掉它是去冗余检查，**不是** bug 修复 —— 曾一度误当成
    // 「horizon 从未生效」的证据，已更正（exps/pipe-in-layer-20261105/README.md §3.33）。
    // 保留这条约束的语义：建不建块由调用方判，这里只负责给值。
    return moe_lookahead_horizon();
}

// Opt-in: speculative verification can overlap next-layer expert I/O too.
// Clamp to the established window capacity so prefill stays on its shared bank.
int llama_moe_slot_runtime::lookahead_prefetch_max_rows() const {
    const char * value = std::getenv("LLAMA_MOE_PREFETCH_MAX_ROWS");
    const int requested = value ? std::atoi(value) : 1;
    return std::max(1, std::min(requested, (int) pimpl->window_max_rows));
}

int llama_moe_slot_runtime::decode_window() const {
    return (int) pimpl->decode_window;
}

int llama_moe_slot_runtime::window_max_rows() const {
    return (int) pimpl->window_max_rows;
}

void llama_moe_slot_runtime::park_expert_memory() {
    pimpl->park_expert_memory();
}

void llama_moe_slot_runtime::ensure_unparked() {
    pimpl->ensure_unparked();
}

void llama_moe_slot_runtime::set_prefill_warm_enabled(bool enabled) {
    pimpl->prefill_warm_enabled = enabled;
}

void llama_moe_slot_runtime::prewarm_experts() {
    pimpl->prewarm_experts();
}

llama_moe_slot_runtime::counters llama_moe_slot_runtime::counters_snapshot() const {
    counters c;
    c.process  = pimpl->process_ns.load(std::memory_order_relaxed);
    c.readids  = pimpl->readids_ns.load(std::memory_order_relaxed);
    c.install  = pimpl->install_ns.load(std::memory_order_relaxed);
    c.writeids = pimpl->writeids_ns.load(std::memory_order_relaxed);
    c.miss     = (int64_t) pimpl->stats.n_miss.load(std::memory_order_relaxed);
    c.bytes    = (int64_t) pimpl->stats.n_bytes.load(std::memory_order_relaxed);
    c.unique   = pimpl->unique_sum.load(std::memory_order_relaxed);
    return c;
}

void llama_moe_slot_runtime::set_lookahead_prefetch_depth(int depth) {
    if (pimpl->managers_active()) {
        if (depth > 0 && (!pimpl->lookahead.window_mode || depth > pimpl->prefetch_slots)) {
            moe_log("slot-manager: reject depth=%d (reserved=%d window=%d); tensor layout rebuild required",
                    depth, pimpl->prefetch_slots, (int) pimpl->lookahead.window_mode);
            return;
        }
        // A phase/depth mutation never races an old task writing its binding.
        pimpl->lookahead.drain();
        if (depth <= 0) for (auto & state : pimpl->layers) {
            if (!state.manager) continue;
            std::lock_guard<std::mutex> lock(state.mutex); state.manager->set_hints({});
        }
    }
    pimpl->lookahead.set_depth(depth);
    if (pimpl->managers_active()) for (auto & state : pimpl->layers) {
        if (!state.manager) continue;
        std::lock_guard<std::mutex> lock(state.mutex);
        state.manager->set_prefetch_limit(pimpl->lookahead.enabled ? pimpl->lookahead.depth : 0);
    }
}

void llama_moe_slot_runtime::set_lookahead_pred(ggml_tensor * pred_ids) {
    pimpl->lookahead_pending = pred_ids;
}

ggml_tensor * llama_moe_slot_runtime::build_slot_ids_tensor(
        ggml_context * ctx,
        ggml_tensor * expert_ids,
        int layer) {
    if (!uses_layer(layer)) {
        return expert_ids;
    }
    ggml_tensor * pred = pimpl->lookahead_pending;
    pimpl->lookahead_pending = nullptr;
    if ((pimpl->lookahead.enabled || prefill_prefetch_enabled()) && pred) {
        return ggml_map_custom2(ctx, expert_ids, pred, map_custom_lookahead, 1, &pimpl->userdata[(size_t) layer]);
    }
    return ggml_map_custom1(ctx, expert_ids, map_custom, 1, &pimpl->userdata[layer]);
}

void llama_moe_slot_runtime::process(
        int layer,
        const ggml_tensor * expert_ids,
        ggml_tensor * slot_ids,
        const ggml_tensor * lookahead_pred) {
    process(layer, expert_ids, slot_ids, /*deferred=*/false, lookahead_pred);
}

void llama_moe_slot_runtime::process(
        int layer,
        const ggml_tensor * expert_ids,
        ggml_tensor * slot_ids,
        bool deferred,
        const ggml_tensor * lookahead_pred) {
    pimpl->ensure_unparked();
    if (!uses_layer(layer) ||
        expert_ids->type != GGML_TYPE_I32 ||
        slot_ids->type != GGML_TYPE_I32 ||
        expert_ids->ne[0] != slot_ids->ne[0] ||
        expert_ids->ne[1] != slot_ids->ne[1]) {
        throw std::runtime_error(format(
            "invalid MoE slot map tensors at layer %d type=%s/%s shape=%lldx%lld vs %lldx%lld",
            layer,
            ggml_type_name(expert_ids ? expert_ids->type : GGML_TYPE_COUNT),
            ggml_type_name(slot_ids ? slot_ids->type : GGML_TYPE_COUNT),
            expert_ids ? (long long) expert_ids->ne[0] : -1,
            expert_ids ? (long long) expert_ids->ne[1] : -1,
            slot_ids ? (long long) slot_ids->ne[0] : -1,
            slot_ids ? (long long) slot_ids->ne[1] : -1));
    }

    if (layer == pimpl->first_moe_layer) pimpl->graph_epoch++;
    // 每张图的 I/O 计时窗口：从第一个 MoE 层进入 process() 到最后一个 MoE 层结束。
    // 只用于诊断，不改变任何读路径/调度。
    if (q4_io_timing_enabled() && layer == pimpl->first_moe_layer) {
        pimpl->io_round_active = true;
        pimpl->io_round_begin_ns = now_ns();
        pimpl->io_round_self_start = q4_read_self_io();
        pimpl->io_round_start_pread_calls = pimpl->io_direct.pread_calls.load(std::memory_order_relaxed);
        pimpl->io_round_start_pread_bytes = pimpl->io_direct.pread_bytes.load(std::memory_order_relaxed);
        pimpl->io_round_start_copy_bytes  = pimpl->io_direct.copy_bytes.load(std::memory_order_relaxed);
        pimpl->io_round_start_direct_ok   = pimpl->io_direct.direct_ok.load(std::memory_order_relaxed);
        pimpl->io_round_start_direct_fallback = pimpl->io_direct.direct_fallback.load(std::memory_order_relaxed);
        pimpl->io_round_start_io_bytes = pimpl->io_bytes_all.load(std::memory_order_relaxed);
        pimpl->io_round_start_io_calls = pimpl->io_calls_all.load(std::memory_order_relaxed);
    }
    const moe_handoff_context trace_context = {0, pimpl->graph_epoch, layer, (int32_t) expert_ids->ne[1], "demand", 0,
        pimpl->decode_window > 0 && expert_ids->ne[1] <= pimpl->window_max_rows ? "window" : "bank"};
    moe_handoff_scope process_scope(pimpl->handoff_trace.enabled() ? &pimpl->handoff_trace : nullptr, trace_context);
    moe_handoff_span callback(pimpl->handoff_trace, "CALLBACK_BEGIN", "CALLBACK_DONE", trace_context);
    pimpl->lookahead.observe_demand(layer, pimpl->graph_epoch, (int) expert_ids->ne[1]);

    // This callback depends on the preceding layer output, so the previous
    // layer weights are no longer in use. Keep current weights protected from
    // late prefetch eviction until the next dependent callback is reached.
    if (pimpl->protected_layer >= 0) {
        auto & previous = pimpl->layers[(size_t) pimpl->protected_layer];
        std::lock_guard<std::mutex> release(previous.mutex);
        if (previous.manager) {
            if (pimpl->handoff_trace.enabled()) {
                auto c = trace_context; c.layer = pimpl->protected_layer; c.domain = "window";
                for (size_t i = 0; i < previous.manager->selected_size(); ++i) {
                    const int32_t e = previous.manager->selected_ids()[i]; const auto resident = previous.manager->lookup(e);
                    pimpl->handoff_trace.emit("LEASE_RELEASE", handoff_request(c, resident.request), e, resident.request.slot);
                }
            }
            previous.manager->release_selected();
        } else std::fill(previous.protected_experts.begin(), previous.protected_experts.end(), 0);
        pimpl->protected_layer = -1;
    }
    auto & state = pimpl->layers[layer];

    const int32_t n_rows = (int32_t) expert_ids->ne[1];

    const bool decode = n_rows == 1;
    // 窗口也覆盖投机验证这类**小批次**（批宽 = n_max+1）：它们与单 token decode 走
    // 同一条 mul_mv_id 路径、同一套每层 `.dec` 张量，跨轮复用同一批专家。
    // 大批次（prefill）不走 —— 它拿的是 prefill 共享视图，只能用 [0, prefill_cap) 那段。
    //
    // 上限由 window_max_rows 按缓存区容量夹紧（见 resolve_decode_window），
    // 「并集装不下」的风险在那里就被消掉，不会落到这里的运行期。
    const bool window_mode = pimpl->decode_window > 0 && n_rows <= pimpl->window_max_rows;
    const bool managed = window_mode && state.manager != nullptr;
    const bool phase_reuse = pimpl->model.moe_phase_reuse();
    const bool lookahead_step = pimpl->lookahead.enabled && n_rows <= lookahead_prefetch_max_rows() &&
                                (!phase_reuse || window_mode);

    // **只在窗口模式下**需要在加锁之前等预读收工。
    //
    // 窗口模式里预读 worker 会锁**目标层**的 mutex 去写它的窗口；若本函数已持
    // state.mutex 再等 worker，就成了锁序反转 → 死锁（实际踩到过）。
    // 非窗口模式 worker 只写尾部乒乓区、不碰任何层锁，所以照旧在锁后 take 取结果。
    if (lookahead_step && window_mode) {
        std::vector<lookahead_expert_prefetch::hit> ignored;   // 窗口模式不返回 hit
        pimpl->lookahead.take(layer, ignored);
    }

    pimpl->prefill_warm_drain();
    const bool prefill_pf_mode = !window_mode && pimpl->prefill_pf_active();
    const bool prefill_split_mode = deferred && prefill_pf_mode && pimpl->prefill_split_active();
    if (window_mode) {
        pimpl->prefill_pf_drain(true);
    } else if (prefill_pf_mode && !prefill_split_mode) {
        pimpl->prefill_pf_drain(false);
    }

    if (pimpl->managers_active() && window_mode != pimpl->was_window) {
        pimpl->lookahead.reset(); pimpl->lookahead.drain();
        if (phase_reuse) {
            for (size_t il = 0; il < pimpl->layers.size(); ++il) {
                auto & old = pimpl->layers[il];
                if (!old.manager || !old.dec_overlaps_prefill) continue;
                std::lock_guard<std::mutex> reset(old.mutex); old.manager->reset_binding();
                auto c = trace_context; c.layer = (int32_t) il; c.binding = old.manager->binding_generation(); c.domain = "window";
                pimpl->handoff_trace.emit("BINDING_RESET", c);
            }
        }
    }

    const bool need_ram_cache_warm = !window_mode && !state.dec_overlaps_prefill &&
        pimpl->prefill_dec_ram_hit_enabled() && !state.dec_bindings.empty() &&
        n_rows > 8 && pimpl->prefill_warm_rows() > 0 && !state.dec_warmed_once;
    if (!window_mode && (((pimpl->prefill_warm_enabled || need_ram_cache_warm) && pimpl->prefill_warm_rows() > 0) || phase_reuse) && pimpl->lookahead.enabled) {
        // Drain before taking a layer lock: the worker also locks its target.
        pimpl->lookahead.reset();
        pimpl->lookahead.drain();
    }

    if (phase_reuse && !window_mode) {
        // Bank writes only invalidate placement snapshots for layers whose
        // decode window physically overlaps the prefill bank(s). Never resurrect
        // prewarm_ready once it has already been consumed by an earlier decode.
        pimpl->prewarm_placed.erase(
            std::remove_if(pimpl->prewarm_placed.begin(), pimpl->prewarm_placed.end(),
                [&](const llama_moe_slot_runtime::impl::prewarm_place & p) {
                    return p.layer < 0 || p.layer >= (int) pimpl->layers.size() ||
                           pimpl->layers[(size_t) p.layer].dec_overlaps_prefill;
                }),
            pimpl->prewarm_placed.end());
        pimpl->prewarm_ready = pimpl->prewarm_ready && !pimpl->prewarm_placed.empty();
    }

    // Read expert_ids into layer-local reusable scratch buffer BEFORE locking state.mutex
    // so in-flight prefetch workers can finish publishing into this layer while HTP readback runs.
    auto & experts = state.scratch_experts;
    {
        const int64_t t0 = now_ns();
        pimpl->read_i32_ids(expert_ids, experts);
        pimpl->readids_ns.fetch_add(now_ns() - t0, std::memory_order_relaxed);
    }
    const size_t count = experts.size();
    auto & slots = state.scratch_slots;
    slots.resize(count);
    auto & requested = state.scratch_requested;
    if (requested.size() != (size_t) pimpl->n_expert) {
        requested.resize((size_t) pimpl->n_expert);
    }
    if (!requested.empty()) {
        std::memset(requested.data(), 0, requested.size());
    }

    pimpl->handoff_trace.emit("PROCESS_LOCK_WAIT", trace_context);
    std::unique_lock<std::mutex> lock(state.mutex);
    moe_handoff_lock_scope process_lock(pimpl->handoff_trace, lock, trace_context);

    // 阶段切换：prefill 用的是整块 bank / prefill 共享视图，与每层窗口在物理上可能
    // 落在同一块内存，所以**进入窗口阶段时**必须把每层的映射整表清空。
    //
    // 只清窗口内那 W 个 slot 是不够的：prefill 留下的 `expert_to_slot` 里还有大量
    // 指向**窗口之外**的陈旧映射，那些专家会被 process() 误判成「已在内存」而跳过安装，
    // 于是 matmul 读到的是别的专家权重 —— 输出错但不报错。（这是实际踩到的 bug。）
    if (window_mode && !pimpl->was_window) {
        for (auto & st : pimpl->layers) {
            if (!st.enabled) {
                continue;
            }
            // 当前层（layer 0）的 mutex 已经被上面那个 lock_guard 持有了，
            // 再锁一次会**自死锁**（std::mutex 不可重入）。它由下面那段直接清。
            if (&st == &state) {
                continue;
            }
            std::lock_guard<std::mutex> lk(st.mutex);
            llama_moe_slot_runtime::impl::clear_layer_cache(st);
        }
        // 当前层自己在锁内清（不用再锁）
        llama_moe_slot_runtime::impl::clear_layer_cache(state);

        // 缓存预热：窗口刚开、缓存刚清空（每轮生成都会走到这里一次）。
        //
        // 若这轮已经在 prefill 之前调过 `prewarm_experts()`（App 的正常路径），
        // 那批专家**已经读进窗口**且 prefill 碰不到它（decode 段与 prefill 段物理分离），
        // 这里只需**重新发布映射**（纯整数操作、零 I/O）；否则退回「现在读」的老路径。
        // 此刻 layer 0 的锁已被本函数持有，两个函数对当前层都不再加锁。
        if (pimpl->prewarm_ready) {
            const size_t n_before = pimpl->prewarm_placed.size();
            pimpl->publish_prewarm_placed(layer);
            moe_log("prewarm: 重挂 %zu 个已预热专家（无 I/O，数据活过 prefill）", n_before);
        } else {
            pimpl->prewarm_windows(layer);
        }
        // Both paths have installed live mappings. Window computation can now
        // evict these slots, so their placement snapshot must not be republished
        // after a later prefill (including the initialization seq-rm probe).
        pimpl->prewarm_ready = false;
        pimpl->prewarm_placed.clear();
    }
    // 阶段判据必须是 `window_mode` 而不是 `decode`：投机验证（批宽 = n_max+1）与
    // 单 token decode 属于**同一个阶段**，它们之间不能清缓存 —— 否则窗口每步都被
    // 清空，跨轮复用无从谈起（实测那样会让窗口命中率归零）。
    pimpl->was_window = window_mode;

    if (pimpl->shared_bank && !window_mode) {
        llama_moe_slot_runtime::impl::clear_layer_cache(state);
    }

    // 诊断：这个 token 里哪些**位置**会 miss（该位置还不在缓存里）。
    // 注意此时槽位分配还没做，所以只用 expert_to_slot 判断「已驻留」。
    if (window_mode && expert_ids->ne[1] == 1) {
        pimpl->miss_pos_steps++;
        for (size_t i = 0; i < count && i < 16; ++i) {
            if (experts[i] >= 0 && experts[i] < pimpl->n_expert &&
                pimpl->cached_slot(state, experts[i], window_mode) < 0) {
                pimpl->miss_pos[i]++;
            }
        }
    }

    int32_t resident_at_lookup = 0;
    for (size_t i = 0; i < count; ++i) {
        if (experts[i] < 0 || experts[i] >= pimpl->n_expert) {
            throw std::runtime_error("MoE expert id is out of range");
        }
        if (pimpl->handoff_trace.enabled()) pimpl->handoff_trace.emit("DEMAND_ROUTE", trace_context, experts[i], -1, (int32_t) i);
        if (!requested[(size_t) experts[i]]) {
            if (managed) {
                state.requests[(size_t) experts[i]] = {};
                resident_at_lookup += state.manager->resident_slot(experts[i]) >= 0 ? 1 : 0;
            }
            if (pimpl->handoff_trace.enabled()) {
                const auto o = managed ? state.manager->lookup(experts[i]) : llama_moe::slot_manager::observation{};
                const int32_t slot = pimpl->cached_slot(state, experts[i], window_mode);
                const auto name = slot >= 0 ? "LOOKUP_READY" : managed && o.state == llama_moe::slot_manager::phase::queued ? "LOOKUP_QUEUED" :
                    managed && o.state == llama_moe::slot_manager::phase::loading ? "LOOKUP_LOADING" : "LOOKUP_MISS";
                pimpl->handoff_trace.emit(name, handoff_request(trace_context, o.request), experts[i], slot >= 0 ? slot : o.request.slot);
            }
        }
        requested[experts[i]] = 1;
    }

    if (prefill_split_mode) {
        // Release layer mutex before touching prefill_pf_mtx / waiting on I/O worker.
        process_lock.release();

        int n_unique = 0;
        std::vector<uint32_t> req_freq((size_t) pimpl->n_expert, 0);
        for (size_t i = 0; i < count; ++i) {
            req_freq[(size_t) experts[i]]++;
        }
        for (int32_t e = 0; e < pimpl->n_expert; ++e) {
            if (requested[(size_t) e]) {
                n_unique++;
            }
        }
        pimpl->unique_sum.fetch_add(n_unique, std::memory_order_relaxed);
        pimpl->bank_unique += (uint64_t) n_unique;

        // Prepare next-layer lookahead request (ordered by descending hotness so Wave 1 = top 50% hot experts)
        // BEFORE taking prefill_pf_mtx so read_i32_ids never holds the mutex.
        // Stop prefill lookahead prefetch at `last_moe_layer - 1` (Layer 38 on Qwen4-35B):
        // the final transformer layer slices to `inp_out_ids` (0 or 1 token) before FFN, so
        // prefetching 256 experts for Layer 39 wastes ~250 MiB UFS I/O and stalls the next
        // chunk's `prefetch_first_layer()` drain by ~55-65 ms!
        const int last_prefill_layer = pimpl->last_moe_layer > pimpl->first_moe_layer
            ? (pimpl->last_moe_layer - 1) : pimpl->last_moe_layer;
        int next_target = -1;
        std::vector<int32_t> next_req;
        if (layer + 1 <= last_prefill_layer) {
            if (lookahead_pred) {
                std::vector<int32_t> pf_ids;
                pimpl->read_i32_ids(lookahead_pred, pf_ids);
                std::vector<uint32_t> pf_freq((size_t) pimpl->n_expert, 0);
                for (int32_t e : pf_ids) {
                    if (e >= 0 && e < pimpl->n_expert) {
                        pf_freq[(size_t) e]++;
                    }
                }
                next_req.reserve((size_t) pimpl->n_expert);
                for (int32_t e = 0; e < pimpl->n_expert; ++e) {
                    if (pf_freq[(size_t) e] > 0) {
                        next_req.push_back(e);
                    }
                }
                std::sort(next_req.begin(), next_req.end(), [&](int32_t a, int32_t b) {
                    if (pf_freq[(size_t) a] != pf_freq[(size_t) b]) {
                        return pf_freq[(size_t) a] > pf_freq[(size_t) b];
                    }
                    return a < b;
                });
                if (!next_req.empty()) {
                    next_target = layer + 1;
                }
            } else {
                const char * env_pf_all = std::getenv("LLAMA_MOE_PREFILL_PREFETCH_ALL_ROWS");
                const int pf_all_rows = (env_pf_all && *env_pf_all) ? std::atoi(env_pf_all) : 512;
                if (pf_all_rows > 0 && n_rows >= pf_all_rows) {
                    next_req.resize((size_t) pimpl->n_expert);
                    for (int32_t e = 0; e < pimpl->n_expert; ++e) {
                        next_req[(size_t) e] = e;
                    }
                    next_target = layer + 1;
                }
            }
        }

        pimpl->prefill_pf_ensure_started();
        const int bank = layer & 1;
        auto & bp = pimpl->bank_pf[bank];
        int n_miss = 0;
        {
            const int64_t tw0 = now_ns();
            std::unique_lock<std::mutex> lk(pimpl->prefill_pf_mtx);
            if (pimpl->prefill_pf_next_target == layer) {
                pimpl->prefill_pf_cv.wait(lk, [&]() {
                    return bp.layer == layer || pimpl->prefill_pf_next_target != layer || pimpl->prefill_pf_stop_flag;
                });
            }
            if (bp.layer != layer) {
                // No prefetch was started for this layer yet: wait for any stale work, then submit
                // requested experts sorted by descending hotness so Wave 1 feeds Phase A immediately.
                pimpl->prefill_pf_cv.wait(lk, [&]() {
                    return !pimpl->prefill_pf_busy &&
                           pimpl->prefill_pf_target < 0 &&
                           (pimpl->prefill_pf_extra_layer < 0 || pimpl->prefill_pf_extra.empty()) &&
                           (pimpl->prefill_pf_next_target < 0 || pimpl->prefill_pf_next_req.empty());
                });
                bp.reset_for_layer(layer, pimpl->n_expert);
                std::vector<int32_t> req_now;
                req_now.reserve((size_t) n_unique);
                for (int32_t e = 0; e < pimpl->n_expert; ++e) {
                    if (requested[(size_t) e]) {
                        req_now.push_back(e);
                        bp.planned[(size_t) e] = 1;
                    }
                }
                std::sort(req_now.begin(), req_now.end(), [&](int32_t a, int32_t b) {
                    if (req_freq[(size_t) a] != req_freq[(size_t) b]) {
                        return req_freq[(size_t) a] > req_freq[(size_t) b];
                    }
                    return a < b;
                });
                n_miss = (int) req_now.size();
                pimpl->prefill_pf_target = layer;
                pimpl->prefill_pf_req = std::move(req_now);
                pimpl->prefill_pf_busy = true;
                pimpl->prefill_pf_has_state.store(true, std::memory_order_release);
            } else {
                // Prefetch already running or done for `layer`: enqueue any unpredicted misses into extra queue.
                std::vector<int32_t> extra;
                for (int32_t e = 0; e < pimpl->n_expert; ++e) {
                    if (!requested[(size_t) e]) continue;
                    if ((size_t) e < bp.planned.size() && bp.planned[(size_t) e]) {
                        pimpl->prefill_pf_hits.fetch_add(1, std::memory_order_relaxed);
                    } else {
                        if ((size_t) e < bp.planned.size()) bp.planned[(size_t) e] = 1;
                        extra.push_back(e);
                    }
                }
                n_miss = (int) extra.size();
                if (!extra.empty()) {
                    bp.complete = false;
                    if (pimpl->prefill_pf_extra_layer != layer) {
                        pimpl->prefill_pf_extra.clear();
                        pimpl->prefill_pf_extra_layer = layer;
                    }
                    pimpl->prefill_pf_extra.insert(pimpl->prefill_pf_extra.end(), extra.begin(), extra.end());
                    pimpl->prefill_pf_busy = true;
                    pimpl->prefill_pf_has_state.store(true, std::memory_order_release);
                }
            }

            // Chain next layer's prefetch directly into the worker so Bank[(L+1)%2] begins streaming
            // the instant Layer L finishes — zero idle UFS bubbles between layers!
            if (next_target >= 0 && !next_req.empty()) {
                pimpl->prefill_pf_submitted.fetch_add((uint64_t) next_req.size(), std::memory_order_relaxed);
                pimpl->prefill_pf_next_target = next_target;
                pimpl->prefill_pf_next_req = std::move(next_req);
                pimpl->prefill_pf_busy = true;
                pimpl->prefill_pf_has_state.store(true, std::memory_order_release);
            }
            pimpl->prefill_pf_cv.notify_one();

            // Wait only until enough requested experts are ready to launch Phase A (or layer complete).
            const int min_ready = std::max(1, (n_unique * 45) / 100);
            auto count_ready = [&]() -> int {
                int r = 0;
                for (int32_t e = 0; e < pimpl->n_expert; ++e) {
                    if (requested[(size_t) e] && bp.ready[(size_t) e].load(std::memory_order_acquire)) {
                        ++r;
                    }
                }
                return r;
            };
            if (!bp.complete && count_ready() < min_ready) {
                pimpl->prefill_pf_cv.wait(lk, [&]() {
                    return bp.complete || pimpl->prefill_pf_stop_flag || count_ready() >= min_ready;
                });
            }
            pimpl->prefill_split_wait_a_ns.fetch_add(now_ns() - tw0, std::memory_order_relaxed);
        }

        // Snapshot ready experts and split `(r, t)` into Phase A (`ids_A`) and Phase B (`ids_B`).
        uint8_t ready_now[512] = {0};
        for (int32_t e = 0; e < pimpl->n_expert; ++e) {
            if (requested[(size_t) e]) {
                ready_now[(size_t) e] = bp.ready[(size_t) e].load(std::memory_order_acquire);
            }
        }
        std::vector<int32_t> ids_a(count, -1);
        std::vector<int32_t> ids_b(count, -1);
        uint64_t cnt_a = 0, cnt_b = 0;
        for (size_t i = 0; i < count; ++i) {
            const int32_t e = experts[i];
            slots[i] = e;
            if (ready_now[(size_t) e]) {
                ids_a[i] = e;
                cnt_a++;
            } else {
                ids_b[i] = e;
                cnt_b++;
            }
        }
        pimpl->prefill_split_phase_a_slots.fetch_add(cnt_a, std::memory_order_relaxed);
        pimpl->prefill_split_phase_b_slots.fetch_add(cnt_b, std::memory_order_relaxed);
        pimpl->bank_miss += (uint64_t) n_miss;

        if (pimpl->phase_b_states.size() < pimpl->layers.size()) {
            pimpl->phase_b_states.resize(pimpl->layers.size());
        }
        auto & pbs = pimpl->phase_b_states[(size_t) layer];
        pbs.active     = true;
        pbs.has_b      = (cnt_b > 0);
        pbs.need_warm  = (pimpl->prefill_warm_enabled || need_ram_cache_warm);
        pbs.n_rows     = n_rows;
        pbs.ids_b      = std::move(ids_b);
        pbs.experts    = std::move(experts);
        pbs.full_slots = std::move(slots);

        {
            const int64_t t0 = now_ns();
            pimpl->write_i32_ids(slot_ids, ids_a);
            pimpl->writeids_ns.fetch_add(now_ns() - t0, std::memory_order_relaxed);
        }

        if (layer == last_prefill_layer && n_rows > 8) {
            const uint64_t sa = pimpl->prefill_split_phase_a_slots.exchange(0, std::memory_order_relaxed);
            const uint64_t sb = pimpl->prefill_split_phase_b_slots.exchange(0, std::memory_order_relaxed);
            const int64_t  wa = pimpl->prefill_split_wait_a_ns.exchange(0, std::memory_order_relaxed);
            const int64_t  wb = pimpl->prefill_split_wait_b_ns.exchange(0, std::memory_order_relaxed);
            moe_log("prefill-accel-chunk: tok=%d dec_ram_hits=%llu (%.1f MiB) pf_submitted=%llu pf_hits=%llu "
                    "split_a=%llu split_b=%llu wait_a=%.1fms wait_b=%.1fms",
                    n_rows,
                    (unsigned long long) pimpl->prefill_ram_hits.load(std::memory_order_relaxed),
                    (double) pimpl->prefill_ram_bytes.load(std::memory_order_relaxed) / (1024.0 * 1024.0),
                    (unsigned long long) pimpl->prefill_pf_submitted.load(std::memory_order_relaxed),
                    (unsigned long long) pimpl->prefill_pf_hits.load(std::memory_order_relaxed),
                    (unsigned long long) sa, (unsigned long long) sb,
                    (double) wa / 1e6, (double) wb / 1e6);
        }
        callback.complete();
        return;
    }

    // ── live-union 准入（默认开启；`LLAMA_MOE_LIVE_UNION=0` 可回退旧行为）──
    //
    // 放在这里的原因：位置在「并集已知」之后、`pin_selected`/任何槽位变更之前 ——
    // 所以判定失败时**还没有发布任何槽**，不存在半发布。
    //
    // 单 token decode 也要判：init 放宽后 persistent pins 可以占用原本给预读预留的容量
    // （见 init_slot_managers 的 demand_capacity 闸门），"top_k <= 物理宽度" 不再单独
    // 构成保证 —— 在途预读写者 + pins 可能把可用格压到 top_k 以下。判一次只是扫
    // <= top_k 个 bit，相对一层 FFN 的开销可以忽略；判完需要时照常让位/淘汰。
    if (pimpl->live_union_active && window_mode) {
        const int32_t union_size = (int32_t) std::count(requested.begin(), requested.end(), (uint8_t) 1);
        const auto decision = pimpl->live_union_admit(state, layer, n_rows, union_size, requested, process_lock);
        if (decision.v == llama_moe::admission_decision::verdict::bank) {
            // **按静态不变量不可达**：resolve_live_union_rows() 保证
            //   min(window_max_rows × top_k, n_expert) + pins <= 每层物理容量，
            // 而 |U| <= min(rows × top_k, n_expert)、在途预读也已经在上面让位了。
            // 真到了这里说明不变量被破坏（例如运行期改了窗口宽度/预读深度）。
            // 此时**不能**退到 bank：图已经按每层 `.dec` 张量建好，改槽段会静默
            // 读错专家权重。宁可在这里干净地停下 —— 位置在发布之前，没有半发布。
            throw std::runtime_error(format(
                "live-union: layer %d rows %d union %d cannot fit the window (%d slots); "
                "the graph was built with per-layer decode tensors, so falling back to the bank "
                "would read the wrong expert weights. Reduce LLAMA_MOE_WINDOW_MAX_ROWS or pins.",
                layer, (int) n_rows, (int) union_size, (int) pimpl->demand_capacity(state)));
        }
    }

    if (managed) {
        state.manager->pin_selected(experts.data(), experts.size());
        pimpl->protected_layer = layer;
    }
    struct selected_cleanup {
        llama_moe_slot_runtime::impl & owner;
        llama_moe_slot_runtime::impl::layer_state & state;
        moe_handoff_lock_scope & lock;
        const std::vector<int32_t> & experts;
        moe_handoff_context context;
        bool active, success = false;
        ~selected_cleanup() {
            if (!active || success) return;
            lock.acquire();
            for (int32_t e : experts) {
                const auto & r = state.requests[(size_t) e];
                if (r.owner) owner.finish_managed(state, r.request, context, false, {});
            }
            state.manager->release_selected(); owner.protected_layer = -1;
        }
    } selected_guard{*pimpl, state, process_lock, experts, trace_context, managed};

    // ── recall(k)：这份预测是提前 k 层提交的，命中了多少 ────────────────
    // 只有实测才知道 horizon 能推到几层：k 越大，用 h_il 近似 h_{il+k} 越失真。
    if (pimpl->lookahead.enabled && layer < (int) pimpl->pred_hist.size()) {
        std::lock_guard<std::mutex> lk(pimpl->pred_mtx);
        const auto & hist = pimpl->pred_hist[(size_t) layer];
        const size_t hlen = pimpl->pred_hist_len[(size_t) layer];
        for (size_t hi = 0; hi < hlen; ++hi) {
            const auto & entry = hist[hi];
            const int32_t k = layer - entry.first;
            if (k < 1 || k > 8) {
                continue;
            }
            uint64_t hit = 0;
            for (int32_t e : entry.second) {
                if (e >= 0 && e < pimpl->n_expert && requested[(size_t) e]) {
                    hit++;
                }
            }
            pimpl->recall_hit[k]  += hit;
            pimpl->recall_pred[k] += entry.second.size();
        }
        pimpl->pred_hist_len[(size_t) layer] = 0;
    }

    if (pimpl->lookahead.enabled && !lookahead_step) {
        pimpl->lookahead.reset();
    }
    // 非窗口模式：在这里取预读结果（命中已在乒乓区，需搬到目标 slot）。
    // 窗口模式的结果由 worker 直接写进目标窗口了，这里无事可做。
    if (lookahead_step && !window_mode) {
        std::vector<lookahead_expert_prefetch::hit> hits;
        pimpl->lookahead.take(layer, hits);
        for (const auto & h : hits) {
            if (h.expert < 0 || h.expert >= pimpl->n_expert) {
                continue;
            }
            if (!requested[(size_t) h.expert] || state.expert_to_slot[h.expert] >= 0) {
                continue;
            }
            state.slot_to_expert[h.slot] = h.expert;
            state.expert_to_slot[h.expert] = h.slot;
            state.slot_age[h.slot] = ++state.age;
            pimpl->lookahead.n_hits.fetch_add(1, std::memory_order_relaxed);
        }
    }

    // 分配范围。窗口模式下只在**本层窗口**内找空位 / 淘汰 —— 这是整个机制的要点：
    // 每层有独立的 slot 段，所以层间的 LRU 互不干扰，缓存能跨 token 存活。
    // 非窗口模式仍是整块 bank（预读开启时让出尾部乒乓区）。
    int32_t alloc_lo = 0;
    int32_t alloc_hi = pimpl->n_slots;
    if (window_mode) {
        alloc_lo = state.window_start;
        // 分区模式：主路径只从缓存区分配，暂存区留给预读（互不挤占）。
        // 统一模式：主路径也可用整个窗口 —— 用到的专家因此天然进入跨 token LRU，
        // 不会被「预读区每步重填」冲掉。
        // 边界用**本层宽度**（各层不同，见 layer_state::window_width）。
        const int32_t w_il = state.window_width > 0
            ? state.window_width : (pimpl->decode_window + pimpl->prefetch_slots);
        alloc_hi = state.window_start + w_il -
                   (pimpl->prefetch_unified ? 0 : pimpl->prefetch_slots);
    } else if (lookahead_step && !pimpl->lookahead.window_mode) {
        alloc_hi = pimpl->lookahead.slot_floor();
    }

    // 「缓存 + 预测」的结合点（零 I/O 成本）：
    // 上一层给出的预测里，有些专家本层这次没用到、但**下一步**会用。淘汰时必须
    // 避开它们 —— 否则「刚被预测会用」的条目恰好是最老的，正好被换出去。
    //
    // 这不是预读（不读任何字节），只是把已有的预测信号用来改进淘汰决策。
    auto & keep = state.scratch_keep;
    bool has_keep = false;
    if (window_mode && pimpl->lookahead.enabled) {
        auto & pred = state.scratch_pred_in;
        pred.clear();
        {
            std::lock_guard<std::mutex> lk(pimpl->pred_mtx);
            auto & armed = pimpl->predicted[(size_t) layer];
            auto & hint  = pimpl->pred_hint[(size_t) layer];
            if (!armed.empty()) {
                pred.insert(pred.end(), armed.begin(), armed.end());
                armed.clear();             // 用完即清且保留容量
            }
            if (!hint.empty()) {
                pred.insert(pred.end(), hint.begin(), hint.end());
                hint.clear();              // 用完即清且保留容量
            }
        }
        if (managed) state.manager->set_hints(pred);
        if (!managed && !pred.empty()) {
            if (keep.size() != (size_t) pimpl->n_expert) {
                keep.resize((size_t) pimpl->n_expert);
            }
            if (!keep.empty()) {
                std::memset(keep.data(), 0, keep.size());
            }
            for (int32_t e : pred) {
                if (e >= 0 && e < pimpl->n_expert) {
                    keep[(size_t) e] = 1;
                }
            }
            has_keep = true;
        }
    }

    auto & pending = state.scratch_pending;
    pending.clear();
    const size_t pending_cap = (size_t) std::min(managed ? alloc_hi - alloc_lo : (int32_t) pimpl->n_slots, pimpl->n_expert);
    if (pending.capacity() < pending_cap) {
        pending.reserve(pending_cap);
    }

    // A2：按**名次**决定「现在读」还是「延后读」。末尾 matmul_split 个**名次**的
    // 缺失专家延后到 phase B —— 实测 miss 高度集中在尾部（名次 7 的 miss 是名次 0
    // 的 7 倍），那里最可能真的有东西要读。
    //
    // 按**固定名次**切而不是按「是否驻留」排序切，是为了保持求和顺序不变 ——
    // 输出因此可以逐字节校验。
    //
    // 判据必须用**名次**（`pos % n_used`）而不是线性下标：展平顺序是
    // `pos = 名次 + n_used * 行号`（ne[0] 变化最快，见 read_i32_ids），所以
    // 「末尾 K 个线性下标」多行时只覆盖最后 K/n_used 行的**全部**名次；而图侧的切分
    // （build_moe_ffn 的 slice_ids）切的是**所有行**的名次 [split_at, n_used)。
    // 两边对不上，phase A 就会读到 phase B 还没写入的槽位（静默读错专家权重）。
    // 单 token 时 pos == 名次，两种写法等价。
    auto & defer_list = pimpl->deferred[(size_t) layer];
    defer_list.clear();
    const int32_t n_used_row = (int32_t) expert_ids->ne[0];
    const int32_t split_at   = n_used_row - pimpl->matmul_split;
    const bool defer_by_rank = window_mode && pimpl->matmul_split > 0 && split_at > 0;

    for (size_t pos = 0; pos < count; ++pos) {
        const int32_t expert = experts[pos];
        if (prefill_pf_mode) {
            // Identity slot mapping in Bank (layer % 2) when n_slots == n_expert.
            if (state.expert_to_slot[expert] >= 0) {
                slots[pos] = state.expert_to_slot[expert];
                continue;
            }
            const int32_t slot = expert;
            state.slot_to_expert[slot] = expert;
            state.expert_to_slot[expert] = slot;
            state.slot_age[slot] = ++state.age;
            slots[pos] = slot;
            if (pimpl->prefill_pf_done_layer == layer &&
                (size_t) expert < pimpl->prefill_pf_done_mask.size() &&
                pimpl->prefill_pf_done_mask[(size_t) expert]) {
                pimpl->prefill_pf_hits.fetch_add(1, std::memory_order_relaxed);
            } else {
                pending.push_back({ expert, slot, {}, 0 });
            }
            continue;
        }
        if (managed) {
            auto & r = state.requests[(size_t) expert];
            if (!r.request) {
                r = state.manager->acquire(expert, {pimpl->graph_epoch, 0});
                if (!r.request) {
                    pimpl->handoff_trace.emit("SLOT_CAPACITY_FAIL", trace_context, expert);
                    throw std::runtime_error("selected MoE experts exceed unpinned managed window capacity");
                }
                pimpl->trace_managed_claim(state, r, trace_context);
                const auto c = handoff_request(trace_context, r.request);
                if (r.owner) {
                    auto submitted = c; submitted.io_id = pimpl->handoff_trace.new_io_id();
                    pending.push_back({expert, r.request.slot, r.request, submitted.io_id});
                    pimpl->handoff_trace.emit("DEMAND_READ_SUBMIT", submitted, expert, r.request.slot);
                } else if (r.action == llama_moe::slot_manager::outcome::joined) {
                    ++pimpl->manager_joined; pimpl->handoff_trace.emit("JOIN_LOADING", c, expert, r.request.slot);
                } else { ++pimpl->manager_reused; pimpl->handoff_trace.emit("RESIDENT_REUSE", c, expert, r.request.slot); }
            }
            slots[pos] = r.request.slot; continue;
        }
        if (state.expert_to_slot[expert] >= 0) {
            slots[pos] = state.expert_to_slot[expert];   // 已驻留，无需读取
            continue;
        }

        int32_t slot = -1;
        for (int32_t candidate = alloc_lo; candidate < alloc_hi; ++candidate) {
            if (state.slot_to_expert[candidate] == kSlotFree) {
                slot = candidate;
                break;
            }
        }
        if (slot < 0) {
            // 淘汰时跳过 kSlotPending：那是预读 worker 正在写的 slot，
            // 动它会让 worker 把内容写到一个已经属于别人的位置。
            //
            // 两轮挑选：第一轮只考虑「预测下一步不会用」的条目（keep[]==0），
            // 第二轮才放宽。这样预测会用的条目能多留一步 —— 零 I/O 成本的收益。
            for (int pass = 0; pass < 2 && slot < 0; ++pass) {
                uint64_t oldest = UINT64_MAX;
                for (int32_t candidate = alloc_lo; candidate < alloc_hi; ++candidate) {
                    const int32_t resident = state.slot_to_expert[candidate];
                    if (resident == kSlotPending) {
                        continue;
                    }
                    if (resident == kSlotFree) {
                        slot = candidate;
                        break;
                    }
                    if (resident < 0 || resident >= pimpl->n_expert) {
                        throw std::runtime_error("invalid resident expert in MoE eviction");
                    }
                    if (pass == 0 && has_keep && keep[(size_t) resident]) {
                        continue;   // 预测下一步要用，先不动它
                    }
                    if (!requested[resident] && state.slot_age[candidate] < oldest) {
                        oldest = state.slot_age[candidate];
                        slot = candidate;
                    }
                }
                if (pass == 0) {
                    if (slot >= 0) {
                        pimpl->lookahead.n_evict_saved.fetch_add(1, std::memory_order_relaxed);
                    } else {
                        // pass0 一个都没找到 —— 说明候选**全在预测集里**，
                        // 也就是「保护预测条目」这个策略真的起了约束作用。
                        pimpl->lookahead.n_evict_forced.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
        }
        if (slot < 0) {
            throw std::runtime_error(format(
                "layer %d requires more than %d unique experts in one graph; reduce ubatch or increase --moe-slot-bank",
                layer, alloc_hi - alloc_lo));
        }

        auto submitted = trace_context; submitted.io_id = pimpl->handoff_trace.new_io_id();
        const int32_t evicted = state.slot_to_expert[slot];
        if (evicted >= 0) {
            pimpl->handoff_trace.emit("LEGACY_SLOT_EVICT", submitted, evicted, slot);
            state.expert_to_slot[evicted] = kSlotFree;
        }
        state.slot_age[slot] = ++state.age;
        slots[pos] = slot;
        const bool defer_this = defer_by_rank &&
            (int32_t) (pos % (size_t) n_used_row) >= split_at;
        if (defer_this) {
            // 延后：槽位标 kSlotPending 占住（别处不会动它），phase B 读完再发布。
            state.slot_to_expert[slot] = kSlotPending;
            defer_list.push_back({ expert, slot, {} });
        } else {
            state.slot_to_expert[slot] = expert;
            state.expert_to_slot[expert] = slot;
            pending.push_back({ expert, slot, {}, submitted.io_id });
            pimpl->handoff_trace.emit("DEMAND_READ_SUBMIT", submitted, expert, slot);
            pimpl->handoff_trace.emit("LEGACY_MAPPING_VISIBLE", submitted, expert, slot);
        }
    }

    if (managed && pimpl->handoff_trace.enabled()) {
        for (size_t i = 0; i < state.manager->selected_size(); ++i) {
            const int32_t expert = state.manager->selected_ids()[i];
            const auto request = state.requests[(size_t) expert].request;
            pimpl->handoff_trace.emit("LEASE_ACQUIRE", handoff_request(trace_context, request), expert, request.slot);
        }
    }
    size_t io_needed_count = 0;
    llama_moe_slot_runtime::impl::io_trace_payload needed_trace{trace_context, -1, 0};
    if (managed && pimpl->io_budget) {
        needed_trace.context.binding = state.manager->binding_generation();
        for (size_t i = 0; i < state.manager->selected_size(); ++i) {
            const int32_t expert = state.manager->selected_ids()[i]; const auto & r = state.requests[(size_t) expert];
            if (r.action != llama_moe::slot_manager::outcome::joined) continue;
            pimpl->io_needed_snapshot[io_needed_count++] = {layer, expert, r.request.binding, r.request.generation};
        }
        needed_trace.needed_count = (int32_t) io_needed_count;
    }
    int n_unique = 0;
    for (int32_t expert = 0; expert < pimpl->n_expert; ++expert) {
        if (requested[expert]) {
            n_unique++;
        }
    }
    pimpl->unique_sum.fetch_add(n_unique, std::memory_order_relaxed);

    // Reading in expert-file order changes only the I/O schedule. Slot assignments
    // and router rank order remain untouched, so the matmul reduction is identical.
    static const bool sort_prefill_reads = [] {
        const char * value = std::getenv("LLAMA_MOE_PREFILL_SORT_READS");
        return value && *value && *value != '0';
    }();
    if (!window_mode && sort_prefill_reads) {
        std::sort(pending.begin(), pending.end(), [](const auto & a, const auto & b) {
            return a.expert < b.expert;
        });
    }

    llama_moe_slot_runtime::impl::install_timing timing;
    {
        moe_handoff_span loading(pimpl->handoff_trace, "LOAD_WAIT_BEGIN", "LOAD_WAIT_END", trace_context);
        const int64_t begin = now_ns();
        if (managed) {
            process_lock.release();
            try {
                {
                    auto needed = pimpl->io_budget ? pimpl->io_budget->begin_needed(pimpl->io_needed_snapshot.data(), io_needed_count, &needed_trace) :
                        llama_moe::io_admission::needed_scope{};
                    timing = pimpl->install_pending(state, pending, true);
                    // All own misses are in flight/completed before joining only the
                    // selected Loading generations; queued PF was stolen above.
                    for (size_t i = 0; i < state.manager->selected_size(); ++i) {
                        const int32_t expert = state.manager->selected_ids()[i];
                        auto & r = state.requests[(size_t) expert];
                        if (r.action == llama_moe::slot_manager::outcome::joined) r.request = pimpl->wait_managed(state, r.request, trace_context, timing);
                    }
                } // Needed scope is cleared before taking L, including exceptions.
                process_lock.acquire();
                for (size_t pos = 0; pos < count; ++pos) {
                    const int32_t expert = experts[pos]; const auto o = state.manager->lookup(expert);
                    if (o.state != llama_moe::slot_manager::phase::resident) throw std::runtime_error("selected MoE request did not become Resident");
                    slots[pos] = o.request.slot;
                }
            } catch (...) { process_lock.acquire(); throw; }
            timing.wall_ns = now_ns() - begin;
        } else timing = pimpl->install_pending(state, pending, window_mode);
        loading.complete();
    }
    pimpl->install_ns.fetch_add(timing.wall_ns, std::memory_order_relaxed);

    // slots[] 已在分配循环里按位置填好（被延后的也有有效槽位地址）。这里趁仍持 state.mutex
    // 完成 LRU/slot_age 更新与非托管保护，随后在 window_mode 下立即释放 state.mutex，
    // 避免在 lookahead 预测、日志和 write_i32_ids 期间继续占锁或同时持两层锁。
    for (size_t i = 0; i < count; ++i) {
        if (slots[i] < 0) {
            throw std::runtime_error("MoE expert was not installed");
        }
        if (managed) {
            const bool promoted = state.manager->touch(experts[i]);
            if (promoted && pimpl->handoff_trace.enabled()) {
                const auto request = state.manager->lookup(experts[i]).request;
                pimpl->handoff_trace.emit("PF_PROBATION_PROMOTE", handoff_request(trace_context, request), experts[i], request.slot);
            }
        } else state.slot_age[(size_t) slots[i]] = ++state.age;
        // 诊断：这个专家来自预读区吗？预读区每步重填，所以它**用完就没了** ——
        // 下次再需要就得重读。理想情况应该把它升格到缓存区。
        if (window_mode && pimpl->prefetch_slots > 0 &&
            slots[i] >= state.window_start + (state.window_width > 0
                        ? state.window_width - pimpl->prefetch_slots : pimpl->decode_window)) {
            pimpl->lookahead.n_used_from_pf.fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (window_mode && !managed) {
        state.protected_experts = requested;
        pimpl->protected_layer = layer;
    }
    if (window_mode) {
        process_lock.release();
    }

    if (!pending.empty()) {
        // 仅统计，不影响读取路径。按层取增量，避免 cur 累计后重复计数。
        const auto st = llama_moe_slot_runtime::impl::accumulate_runs(
            pending, state.expert_to_pos, llama_moe_slot_runtime::impl::merge_max_experts());
        llama_moe_slot_runtime::impl::add_runs(pimpl->cur.runs, st);
        llama_moe_slot_runtime::impl::add_runs(pimpl->g_runs, st);
    }

    if (lookahead_step && lookahead_pred) {
        // pred 的形状是 [horizon*depth, rows]：ne0 上连着 horizon 个目标层，
        // 第 kb 块（0 基）= 目标层 `layer + kb + 1`。horizon==1 时与旧行为完全一致。
        const int32_t ranks_total = (int32_t) lookahead_pred->ne[0];
        const int32_t rows        = (int32_t) lookahead_pred->ne[1];
        const int32_t depth       = std::max(1, pimpl->lookahead.depth);
        const int32_t horizon_env = moe_lookahead_horizon();
        // 建图侧按 depth 插了 H 块、运行侧按 horizon 切块；两边不一致会**沿 ne0 切错**，
        // 把第 A 层的分数当成第 B 层的。所以这里以**张量实际宽度**为准夹紧：
        // ranks_total 必须是 depth 的整数倍，horizon 不能超过实际块数。
        int32_t horizon = std::max(1, std::min(horizon_env, ranks_total / depth));
        if (ranks_total % depth != 0) {
            // 预测张量宽度不是 depth 的整数倍 —— 只能按 1 块处理（防御）。
            horizon = 1;
        }
        if (horizon != horizon_env) {
            // 出现这种夹紧有**两种正常来源**，不能笼统解释成"尾部层现象"：
            //   1. qwen35moe 的建图循环 `k <= horizon && il + k < n_layer` —— 靠后的层
            //      能建出的块数依次是 H-1、H-2……（H=8 时尾部 7…1 块）；
            //   2. qwen3moe 等只建 1 块预测的路径 —— **每一层**都会退到 1 块。
            // 日志带 layer，且只打前 16 条；**限流后可见条数不等于实际次数**，
            // 所以另有 per-runtime 的累计计数 g_n_horizon_clamped，收尾打一行 summary。
            static std::atomic<int> clamp_logs{0};
            pimpl->g_n_horizon_clamped.fetch_add(1, std::memory_order_relaxed);
            const int n_logged = clamp_logs.fetch_add(1, std::memory_order_relaxed);
            if (n_logged < 16) {   // 量化前 16 条，避免每层每步刷屏
                moe_log("lookahead-horizon: layer=%d 只建出 %d 块（请求 %d，depth=%d），夹到 %d%s",
                        (int) layer, (int) (ranks_total / depth), (int) horizon_env, (int) depth,
                        (int) horizon, n_logged == 15 ? "（后续同类日志已节流）" : "");
            }
        }

        auto & all_ids = state.scratch_all_ids;
        {
            auto c = trace_context; c.source = "prediction";
            moe_handoff_span get(pimpl->handoff_trace, "PRED_GET_BEGIN", "PRED_GET_DONE", c);
            pimpl->read_i32_ids(lookahead_pred, all_ids); get.complete();
        }

        for (int32_t kb = 0; kb < horizon; ++kb) {
            const int32_t target = layer + kb + 1;
            if (target > pimpl->last_moe_layer) {
                break;
            }
            const bool extra_h1_front = pimpl->h1_front && layer == pimpl->first_moe_layer && kb == 0 && horizon > 1;
            if (extra_h1_front) ++pimpl->h1_front_eligible;
            const int32_t width = ranks_total / horizon;   // 本块的 rank 数（= depth）
            if (pimpl->handoff_trace.enabled()) {
                auto c = trace_context; c.layer = target; c.source = "prediction";
                for (int32_t row = 0; row < rows; ++row) for (int32_t rank = 0; rank < width; ++rank) {
                    pimpl->handoff_trace.emit("PRED_CANDIDATE", c, all_ids[(size_t) row * ranks_total + kb * width + rank], row, rank);
                }
            }
            auto & pred = state.scratch_pred_out;
            pred.clear();
            const size_t pred_cap = (size_t) width * (size_t) rows;
            if (pred.capacity() < pred_cap) {
                pred.reserve(pred_cap);
            }
            // all_ids 是 [ranks_total, rows] 的列主序：index = row*ranks_total + j。
            if (rows > 1) {
                // 多行（投机验证）按 rank 交替，去掉重复，让有限的读深度先服务多个候选 token。
                auto & seen = state.scratch_pred_seen;
                if (seen.size() != (size_t) pimpl->n_expert) {
                    seen.resize((size_t) pimpl->n_expert);
                }
                if (!seen.empty()) {
                    std::memset(seen.data(), 0, seen.size());
                }
                for (int32_t rank = 0; rank < width; ++rank) {
                    for (int32_t row = 0; row < rows; ++row) {
                        const int32_t expert = all_ids[(size_t) row * ranks_total + kb * width + rank];
                        if (expert >= 0 && expert < pimpl->n_expert && !seen[(size_t) expert]) {
                            seen[(size_t) expert] = 1;
                            pred.push_back(expert);
                        }
                    }
                }
            } else {
                for (int32_t rank = 0; rank < width; ++rank) {
                    const int32_t expert = all_ids[(size_t) kb * width + rank];
                    if (expert >= 0 && expert < pimpl->n_expert) {
                        pred.push_back(expert);
                    }
                }
            }
            if (pred.empty()) {
                continue;
            }

            // 「缓存 + 预测」的结合点（零 I/O）：把预测留给**目标层**，
            // 它下一步淘汰时可以避开这些条目。不是预读 —— 不读任何字节。
            //
            // **两份预测，语义不同，必须分开存**（评审指出过这里曾经混在一起）：
            //   - `predicted[L]`  = **真正被 arm 的那一份**（来自 L-horizon，recall ≈71.6%）
            //     → 这是"已经读进缓存、绝不能又被淘汰出去"的集合，保护集必须与它一致；
            //   - `pred_hint[L]`  = 紧邻上一层给的预测（来自 L-1，recall ≈83%）
            //     → 精度更高，但不是我们读的那一份，只作为额外的淘汰提示。
            // 只用一个槽位时，后写覆盖先写（L-1 那份），保护集就和 arm 集分家了
            // —— 被读进来的专家反而没有保护，这正是白读的来源。
            {
                std::lock_guard<std::mutex> lk(pimpl->pred_mtx);
                if (kb + 1 == horizon) {
                    pimpl->predicted[(size_t) target].assign(pred.begin(), pred.end());
                }
                if (kb == 0) {
                    pimpl->pred_hint[(size_t) target].assign(pred.begin(), pred.end());
                }
                auto & hist = pimpl->pred_hist[(size_t) target];
                size_t & hlen = pimpl->pred_hist_len[(size_t) target];
                if (hlen < hist.size()) {
                    hist[hlen].first = layer;
                    hist[hlen].second.assign(pred.begin(), pred.end());
                } else {
                    hist.emplace_back(layer, pred);
                }
                ++hlen;
            }
            // **只给最远那一层 arm**。这一条是量出来的关键：
            //   每个目标层会被 K 个来源各预测一次（层 T-1 猜它=1 层提前、T-2 猜它=2 层…），
            //   如果每块都 arm，目标层实际读到的是 K 份预测的**并集**，密度远高于单份 →
            //   总字节上涨（实测 h4q4 比 h1q1 多读 28%），而带宽是瓶颈，于是更慢。
            //   只 arm 最远那份（k=horizon），每个目标层就只读一份预测，字节数与
            //   horizon=1 相同，但**发起时刻提前了 horizon 层** —— 这正是流水要的。
            // Optional first-layer coverage only: the original farthest job
            // keeps its read budget and still follows H1 in the existing loop.
            const bool refresh_far = pimpl->lookahead.refresh && horizon > 1 && kb + 1 == horizon && target < pimpl->last_moe_layer;
            const bool refresh_near = pimpl->lookahead.refresh && horizon > 1 && kb == 0 && target < pimpl->last_moe_layer;
            if (refresh_far || refresh_near) {
                // An empty need_read still closes/refines the near stage. The
                // manager is authoritative for coalesced/Loading/Resident IDs.
                if (pimpl->lookahead.arm_refreshed(target, pred, pimpl->graph_epoch, n_rows, refresh_near)) {
                    auto & armed = state.scratch_armed;
                    pimpl->lookahead.refreshed_predictions_into(target, pimpl->graph_epoch, armed);
                    std::lock_guard<std::mutex> lk(pimpl->pred_mtx);
                    pimpl->predicted[(size_t) target].assign(armed.begin(), armed.end());
                }
            } else if (kb + 1 == horizon || extra_h1_front) {
                // arm 前先去掉**目标层缓存里已有**的预测专家。
                // 它们本来就不需要读（worker 也会查表跳过），但会让批次看起来更大、
                // worker 跑得更久 —— 而队列满时 arm 是直接丢的。
                auto & need_read = state.scratch_need_read;
                need_read.clear();
                if (need_read.capacity() < pred.size()) {
                    need_read.reserve(pred.size());
                }
                {
                    auto & tgt = pimpl->layers[(size_t) target];
                    std::lock_guard<std::mutex> lk(tgt.mutex);
                    for (int32_t e : pred) {
                        if (e >= 0 && e < pimpl->n_expert && pimpl->cached_slot(tgt, e, true) < 0) {
                            need_read.push_back(e);
                        }
                    }
                }
                pimpl->lookahead.n_pred_cached.fetch_add(pred.size() - need_read.size(),
                                                         std::memory_order_relaxed);
                if (!need_read.empty()) {
                    if (extra_h1_front) {
                        ++pimpl->h1_front_attempted;
                        pimpl->h1_front_candidate_ids += need_read.size();
                        {
                            std::lock_guard<std::mutex> lk(pimpl->pred_mtx);
                            pimpl->predicted[(size_t) target].assign(pred.begin(), pred.end());
                        }
                        auto c = trace_context; c.layer = target; c.source = "prefetch";
                        pimpl->handoff_trace.emit("H1_FRONT_ARM", c, -1, -1, (int32_t) need_read.size());
                    }
                    pimpl->lookahead.arm(target, need_read, pimpl->graph_epoch, n_rows);
                }
            }
            // 记下 horizon 内各目标层的预测，供该层做 recall(k) 统计与扫描记录。
            if (pimpl->sweep_fp && target < (int) pimpl->sweep_pred.size()) {
                pimpl->sweep_pred[target] = pred;
            }
        }
    }

    // 命中率扫描：decode 记录整批的 E（真实用到）；prefill 只记**最后一个 token** 的 E
    // （用于判断 prefill 能否给 decode 留初始缓存）。
    if (pimpl->sweep_fp) {
        if (decode) {
            auto & used = state.scratch_used;
            used.clear();
            if (used.capacity() < 32) {
                used.reserve(32);
            }
            for (int32_t e = 0; e < pimpl->n_expert; ++e) {
                if (requested[e]) {
                    used.push_back(e);
                }
            }
            pimpl->sweep_write(layer, used, pimpl->sweep_pred[layer]);
        } else {
            pimpl->sweep_write_prefill(layer, experts.data(),
                                       (int) expert_ids->ne[0], (int) expert_ids->ne[1]);
        }
    }

    const int n_tokens = (int) expert_ids->ne[1];
    const int n_used = (int) expert_ids->ne[0];
    const int n_miss = (int) pending.size();
    const int n_hit = n_unique - n_miss;
    // Count every layer and batch, including multi-token draft verification.
    // Periodic ubatch diagnostics sample batches and cannot establish this rate.
    if (window_mode) {
        pimpl->window_unique += (uint64_t) n_unique;
        pimpl->window_miss += (uint64_t) (managed ? n_unique - resident_at_lookup : n_miss);
    } else {
        pimpl->bank_unique += (uint64_t) n_unique;
        pimpl->bank_miss += (uint64_t) n_miss;
    }

    if (layer == 0) {
        if (pimpl->cur.n_layers > 0) {
            pimpl->flush_ubatch(pimpl->cur.n_tokens <= 1 ? "decode" : "prefill",
                pimpl->cur.n_tokens <= 1 ? pimpl->n_decode_step : pimpl->n_prefill_ubatch);
        }
        if (n_tokens <= 1) {
            pimpl->n_decode_step++;
            pimpl->miss_per_layer_steps++;   // 每 decode 步一次（不是每层）
        } else {
            pimpl->n_prefill_ubatch++;
        }
        pimpl->cur.n_tokens = n_tokens;
        pimpl->cur.n_used = n_used;
    }

    pimpl->cur.n_layers++;
    pimpl->cur.unique_sum += n_unique;
    pimpl->cur.miss_sum += n_miss;
    pimpl->cur.n_th = std::max(pimpl->cur.n_th, timing.n_th);
    pimpl->cur.pack_layers += state.pack_ok ? 1 : 0;
    pimpl->cur.wall_ns += timing.wall_ns;
    pimpl->cur.pread_sum_ns += timing.pread_sum_ns;
    pimpl->cur.bytes += timing.bytes;
    pimpl->cur.unit_total_sum_ns += timing.unit_total_sum_ns;
    pimpl->cur.sum_layer_max_read_ns += timing.unit_total_max_ns;
    pimpl->cur.sum_layer_max_pread_ns += timing.pread_seg_max_ns;
    pimpl->cur.sum_layer_max_copy_ns += timing.copy_seg_max_ns;
    pimpl->cur.pread_calls += timing.pread_calls;
    pimpl->cur.pread_bytes += timing.pread_bytes;
    pimpl->cur.copy_bytes += timing.copy_bytes;
    pimpl->cur.units += timing.units;
    if (window_mode && n_tokens <= 1 && layer < (int) pimpl->miss_per_layer.size()) {
        pimpl->miss_per_layer[(size_t) layer] += (uint64_t) n_miss;
    }

    const uint64_t ubatch_idx = n_tokens <= 1 ? pimpl->n_decode_step : pimpl->n_prefill_ubatch;
    const bool sample_layer = (layer == 0 || layer == 1 ||
        layer == pimpl->last_moe_layer / 2 || layer == pimpl->last_moe_layer);
    if (ubatch_idx <= 2 && sample_layer && (n_miss > 0 || layer == 0)) {
        moe_log("layer l=%d tok=%d used=%d unique=%d miss=%d hit=%d pack=%d nth=%d "
                "pread_wall=%.1fms pread_sum=%.1fms pread_max=%.1fms bytes=%.1fMiB par=%.2f",
            layer, n_tokens, n_used, n_unique, n_miss, n_hit,
            timing.pack ? 1 : 0, timing.n_th,
            llama_moe_slot_runtime::impl::ms_of(timing.wall_ns),
            llama_moe_slot_runtime::impl::ms_of(timing.pread_sum_ns),
            llama_moe_slot_runtime::impl::ms_of(timing.pread_max_ns),
            llama_moe_slot_runtime::impl::mib_of(timing.bytes),
            llama_moe_slot_runtime::impl::par_of(timing.pread_sum_ns, timing.wall_ns));
    }

    if (q4_io_timing_enabled() && pimpl->io_round_active && layer == pimpl->last_moe_layer) {
        const int64_t round_wall = now_ns() - pimpl->io_round_begin_ns;
        const q4_self_io self_end = q4_read_self_io();
        const uint64_t pread_calls = pimpl->io_direct.pread_calls.load(std::memory_order_relaxed)
            - pimpl->io_round_start_pread_calls;
        const uint64_t pread_bytes = pimpl->io_direct.pread_bytes.load(std::memory_order_relaxed)
            - pimpl->io_round_start_pread_bytes;
        const uint64_t copy_bytes = pimpl->io_direct.copy_bytes.load(std::memory_order_relaxed)
            - pimpl->io_round_start_copy_bytes;
        const uint64_t direct_ok = pimpl->io_direct.direct_ok.load(std::memory_order_relaxed)
            - pimpl->io_round_start_direct_ok;
        const uint64_t direct_fallback = pimpl->io_direct.direct_fallback.load(std::memory_order_relaxed)
            - pimpl->io_round_start_direct_fallback;
        const uint64_t all_bytes = pimpl->io_bytes_all.load(std::memory_order_relaxed)
            - pimpl->io_round_start_io_bytes;
        const uint64_t all_calls = pimpl->io_calls_all.load(std::memory_order_relaxed)
            - pimpl->io_round_start_io_calls;
        const bool self_ok = pimpl->io_round_self_start.ok && self_end.ok;
        const uint64_t self_rchar = self_ok ? self_end.rchar - pimpl->io_round_self_start.rchar : 0;
        const uint64_t self_read = self_ok ? self_end.read_bytes - pimpl->io_round_self_start.read_bytes : 0;
        const uint64_t self_syscr = self_ok ? self_end.syscr - pimpl->io_round_self_start.syscr : 0;
        moe_log("q4io-round schema=1 apk_sha=%s round=%llu kind=%s layers=%d wall_ns=%lld "
                "unit_total_sum_ns=%lld sum_max_read_ns=%lld sum_max_pread_ns=%lld sum_max_copy_ns=%lld "
                "syscalls=%llu bytes=%llu copy_bytes=%llu direct_ok=%llu direct_fallback=%llu "
                "self_io_ok=%d self_io_rchar=%llu self_io_read_bytes=%llu self_io_syscr=%llu "
                "io_bytes_all=%llu io_calls=%llu",
            q4_io_apk_sha(),
            (unsigned long long) (n_tokens <= 1 ? pimpl->n_decode_step : pimpl->n_prefill_ubatch),
            n_tokens <= 1 ? "decode" : "prefill", pimpl->cur.n_layers,
            (long long) round_wall,
            (long long) pimpl->cur.unit_total_sum_ns,
            (long long) pimpl->cur.sum_layer_max_read_ns,
            (long long) pimpl->cur.sum_layer_max_pread_ns,
            (long long) pimpl->cur.sum_layer_max_copy_ns,
            (unsigned long long) pread_calls,
            (unsigned long long) pread_bytes,
            (unsigned long long) copy_bytes,
            (unsigned long long) direct_ok,
            (unsigned long long) direct_fallback,
            self_ok ? 1 : 0,
            (unsigned long long) self_rchar,
            (unsigned long long) self_read,
            (unsigned long long) self_syscr,
            (unsigned long long) all_bytes,
            (unsigned long long) all_calls);
        pimpl->io_round_active = false;
    }

    if (layer == pimpl->last_moe_layer - 1 && n_tokens > 8 &&
        (pimpl->prefill_ram_hits.load(std::memory_order_relaxed) > 0 ||
         pimpl->prefill_pf_submitted.load(std::memory_order_relaxed) > 0)) {
        moe_log("prefill-accel-chunk: tok=%d dec_ram_hits=%llu (%.1f MiB) pf_submitted=%llu pf_hits=%llu",
                n_tokens,
                (unsigned long long) pimpl->prefill_ram_hits.load(std::memory_order_relaxed),
                (double) pimpl->prefill_ram_bytes.load(std::memory_order_relaxed) / (1024.0 * 1024.0),
                (unsigned long long) pimpl->prefill_pf_submitted.load(std::memory_order_relaxed),
                (unsigned long long) pimpl->prefill_pf_hits.load(std::memory_order_relaxed));
    }
    if (layer == pimpl->last_moe_layer) {
        const char * kind = n_tokens <= 1 ? "decode" : "prefill";
        const uint64_t idx = n_tokens <= 1 ? pimpl->n_decode_step : pimpl->n_prefill_ubatch;
        if (pimpl->should_log_ubatch(n_tokens, idx)) {
            pimpl->flush_ubatch(kind, idx);
        } else {
            pimpl->cur = llama_moe_slot_runtime::impl::ubatch_acc{};
        }
        if (n_tokens > 8 && (pimpl->prefill_ram_hits.load(std::memory_order_relaxed) > 0 ||
                             pimpl->prefill_pf_submitted.load(std::memory_order_relaxed) > 0)) {
            moe_log("prefill-accel-chunk: tok=%d dec_ram_hits=%llu (%.1f MiB) pf_submitted=%llu pf_hits=%llu",
                    n_tokens,
                    (unsigned long long) pimpl->prefill_ram_hits.load(std::memory_order_relaxed),
                    (double) pimpl->prefill_ram_bytes.load(std::memory_order_relaxed) / (1024.0 * 1024.0),
                    (unsigned long long) pimpl->prefill_pf_submitted.load(std::memory_order_relaxed),
                    (unsigned long long) pimpl->prefill_pf_hits.load(std::memory_order_relaxed));
        }
        // 显式设置 MERGE_READS / MERGE_PREFETCH 时每步一行；默认关闭时零开销、零新行。
        pimpl->log_merge_gate_step();
        if (idx == 8 || (idx > 8 && (idx % 8) == 0)) {
            pimpl->log_io(kind);
        }
    }

    {
        const int64_t t0 = now_ns();
        pimpl->write_i32_ids(slot_ids, slots);
        pimpl->writeids_ns.fetch_add(now_ns() - t0, std::memory_order_relaxed);
    }
    const int last_prefill_layer = pimpl->last_moe_layer > pimpl->first_moe_layer
        ? (pimpl->last_moe_layer - 1) : pimpl->last_moe_layer;
    if (prefill_pf_mode && layer + 1 <= last_prefill_layer) {
        if (lookahead_pred) {
            std::vector<int32_t> pf_ids;
            pimpl->read_i32_ids(lookahead_pred, pf_ids);
            std::vector<uint8_t> pf_seen((size_t) pimpl->n_expert, 0);
            std::vector<int32_t> pf_unique;
            pf_unique.reserve((size_t) pimpl->n_expert);
            for (int32_t e : pf_ids) {
                if (e >= 0 && e < pimpl->n_expert && !pf_seen[(size_t) e]) {
                    pf_seen[(size_t) e] = 1;
                    pf_unique.push_back(e);
                }
            }
            if (!pf_unique.empty()) {
                pimpl->prefill_pf_submit(layer + 1, std::move(pf_unique));
            }
        } else {
            const char * env_pf_all = std::getenv("LLAMA_MOE_PREFILL_PREFETCH_ALL_ROWS");
            const int pf_all_rows = (env_pf_all && *env_pf_all) ? std::atoi(env_pf_all) : 512;
            if (pf_all_rows > 0 && n_rows >= pf_all_rows) {
                std::vector<int32_t> pf_unique((size_t) pimpl->n_expert);
                for (int32_t e = 0; e < pimpl->n_expert; ++e) {
                    pf_unique[(size_t) e] = e;
                }
                pimpl->prefill_pf_submit(layer + 1, std::move(pf_unique));
            }
        }
    }
    if (!window_mode && !state.dec_overlaps_prefill && (pimpl->prefill_warm_enabled || need_ram_cache_warm) && pimpl->prefill_warm_rows() > 0) {
        if (!pimpl->verify_slot_enabled()) {
            pimpl->prefill_warm_submit(layer, std::move(experts), std::move(slots), n_rows);
        } else {
            pimpl->warm_from_prefill(state, layer, experts, slots, n_rows);
            state.dec_warmed_once = true;
        }
    }
    selected_guard.success = true;
    process_lock.complete(); callback.complete();
}

/// A2 的 phase B：把 phase A 里被延后的缺失专家读进来，并发布到窗口。
///
/// 调用时机：**在「前段专家（位置 < n - matmul_split）已经算完」之后**。
/// 那时 GPU 正在算那些已驻留的专家，这里的读就与它重叠了 —— 这是整个 A2 的收益来源。
///
/// 锁：读盘不持锁（槽位在 phase A 已标 kSlotPending，别处不会动它）；只有发布
/// （写 expert_to_slot / slot_to_expert）才持层锁，和预读 worker 的写法一致。
// Compatibility overloads for the A2 call sites merged from main. The branch
// implementation keeps its own deferred list; ignore the phase flag.
ggml_tensor * llama_moe_slot_runtime::build_slot_ids_tensor(
        ggml_context * ctx,
        ggml_tensor * expert_ids,
        int layer, bool deferred) {
    (void) deferred;
    return build_slot_ids_tensor(ctx, expert_ids, layer);
}

void llama_moe_slot_runtime::process_deferred(int layer) {
    if (layer < 0 || layer >= (int) pimpl->deferred.size()) {
        return;
    }
    auto & list = pimpl->deferred[(size_t) layer];
    if (list.empty()) {
        return;
    }
    auto & st = pimpl->layers[(size_t) layer];
    if (!st.enabled) {
        list.clear();
        return;
    }

    // R3：deferred phase 内也按物理 position 排序后合并相邻读。
    // 这条路径**只**含本层 phase B 的条目（phase A 的 pending 已经读完），所以不存在
    // 跨 phase 合并；matmul_split 的求和顺序因此不受影响。
    std::vector<llama_moe_slot_runtime::impl::pending_install> items(list.begin(), list.end());
    const int merge_max  = llama_moe_slot_runtime::impl::merge_max_experts();
    // deferred 只含 unmanaged 条目（managed 在 phase A 直接走 request 路径），
    // 所以这里 io_budget 传 0 —— 与改动前 `merge_mode==2 && n>1` 的实际行为一致。
    const llama_moe::merge_gate::decision gate = llama_moe::merge_gate::decide({
        llama_moe_slot_runtime::impl::merge_reads_mode(), 0, 0,
        llama_moe_slot_runtime::impl::read_mode(), (int) items.size(), false, true});
    if (gate.sort_demand) {
        std::stable_sort(items.begin(), items.end(), [&st](const auto & a, const auto & b) {
            return st.expert_to_pos[(size_t) a.expert] < st.expert_to_pos[(size_t) b.expert];
        });
        for (size_t i = 0; i < items.size(); ) {
            size_t len = 1;
            const int32_t p0 = st.expert_to_pos[(size_t) items[i].expert];
            while (i + len < items.size() && (int) len < merge_max &&
                   st.expert_to_pos[(size_t) items[i + len].expert] == p0 + (int32_t) len) {
                ++len;
            }
            llama_moe_slot_runtime::impl::run_io_outcome out;
            if (len > 1 && pimpl->read_run_directv(st, items.data() + i, (int) len, true,
                                                   gate.merge_demand, out)) {
                pimpl->n_merge_runs.fetch_add(1, std::memory_order_relaxed);
                pimpl->n_merge_experts.fetch_add((uint64_t) len, std::memory_order_relaxed);
                if (out.scatter) {
                    pimpl->n_merge_scatter.fetch_add(1, std::memory_order_relaxed);
                } else {
                    pimpl->n_merge_zerocopy.fetch_add(1, std::memory_order_relaxed);
                }
                i += len;
                continue;
            }
            pimpl->read_expert_directv(st, items[i].expert, items[i].slot, true);
            ++i;
        }
    } else {
        for (const auto & d : list) {
            pimpl->read_expert_directv(st, d.expert, d.slot, true);
        }
    }
    {
        std::lock_guard<std::mutex> lk(st.mutex);
        for (const auto & d : list) {
            st.slot_to_expert[(size_t) d.slot] = d.expert;
            st.expert_to_slot[(size_t) d.expert] = d.slot;
        }
        st.n_prefetch_published += list.size();
    }
    list.clear();
}
