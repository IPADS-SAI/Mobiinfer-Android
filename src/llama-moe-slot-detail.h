#pragma once

// Internal detail types, I/O thread pool, handoff trace, prefetch queue,
// and window arena shared across the llama-moe-slot-* translation units.

#include "llama-moe-slot.h"
#include "llama.h"
#include "ggml-hexagon.h"
#include "llama-moe-env.h"
#include "llama-moe-slot-manager.h"
#include "llama-moe-shared-cache.h"
#include "llama-moe-live-union.h"
#include "llama-moe-crc-cache.h"
#include "llama-moe-io-admission.h"
#include "llama-moe-prefetch-schedule.h"
#include "llama-moe-adaptive-prefetch.h"
#include "llama-moe-prefetch-merge.h"
#include "llama-moe-merge-read-hardening.h"
#include "llama-moe-merge-gate.h"
#include "llama-moe-io-timing.h"
#include "llama-moe-unmap-state.h"
#include "llama-moe-chunk-pager.h"
#include "llama-moe-progressive-boot.h"
#include "llama-moe-packed-directory.h"
#include "llama-moe-pool-publish.h"
#include "llama-moe-global-slot-pool.h"
#include "llama-moe-pool-plan.h"
#include "llama-moe-pool-ledger.h"
#include "llama-moe-reclaim-policy.h"
#include "llama-moe-shared-pf-pool.h"
#include "llama-moe-full-resident-policy.h"
#include "llama-moe-prefill-io.h"

#include "ggml-backend.h"
#include "llama-impl.h"
#include "llama-model.h"
#include "llama-moe-bindings.h"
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
#include <csignal>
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
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace pfmerge = llama_moe::prefetch_merge;

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#else
#include <fcntl.h>
#include <dirent.h>
#include <sys/uio.h>
#include <unistd.h>
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/mman.h>
extern "C" void ggml_print_backtrace(void);
#endif
#if defined(__ANDROID__)
#include <sys/system_properties.h>
#endif
#endif // _WIN32

namespace llama_moe_detail {

using moe_slab_bind_sparse_fn = bool (*)(ggml_tensor *, ggml_tensor **, int32_t);
moe_slab_bind_sparse_fn moe_slab_bind_sparse_proc(ggml_tensor * t);
bool   moe_mark_compact_if_needed(ggml_backend_buffer_type_t buft, ggml_tensor * t, bool compact_q3k);
void   moe_unmark_compact(ggml_backend_buffer_type_t buft, ggml_tensor * t);
void   moe_unmark_compact_all(ggml_backend_buffer_type_t buft, const std::vector<ggml_tensor *> & tensors);
size_t moe_packed_slot_bytes(ggml_backend_buffer_type_t buft, const ggml_tensor * src, bool compact_q3k);

#if defined(__linux__)
bool k8_backtrace_enabled();
void k8_io_note(int layer, int expert, int slot, int slot_use, int fam, int group, int local, int per,
                const void * iov, size_t len, const ggml_tensor * t);
void moe_install_segv_backtrace(bool enabled);
#endif // __linux__

using evict_override = std::pair<llama_moe::slot_manager::evict_policy, uint32_t>;
evict_override parse_evict_spec(const char * v, const char * what);
evict_override evict_policy_from_cfg(const llama_moe_env_config & cfg);
std::unordered_map<int32_t, evict_override> evict_layers_from_cfg(const llama_moe_env_config & cfg);

extern std::atomic<bool> g_o_direct_ok;
// Zero-copy direct-to-target O_DIRECT auto-probe state:
//   0 = untested, 1 = supported, 2 = unsupported (e.g. VM_PFNMAP/ION)
extern std::atomic<int> g_o_direct_target_state;

void moe_set_io_demand_priority(bool enabled);
void moe_configure_io_worker_thread(const char * thread_name, bool pin_non_prime, int io_nice);

// Thread-local wave unit count hint for sub-expert split selection.
extern thread_local int tl_io_wave_units;

struct scoped_wave_units {
    int prev;
    explicit scoped_wave_units(int units) : prev(tl_io_wave_units) {
        tl_io_wave_units = std::max(1, units);
    }
    ~scoped_wave_units() { tl_io_wave_units = prev; }
};

// Thread-local pool-split hint for sub-expert split selection.
extern thread_local bool tl_allow_pool_split;

struct scoped_pool_split {
    bool prev;
    explicit scoped_pool_split(bool allow) : prev(tl_allow_pool_split) {
        tl_allow_pool_split = allow;
    }
    ~scoped_pool_split() { tl_allow_pool_split = prev; }
};

// Optional persistent helpers avoid pthread creation for every MoE layer.
// Each caller owns a pool; prefetch never competes with main-path jobs here.
class moe_io_pool {
    std::mutex call_mutex, mutex;
    std::condition_variable go, done, idle;
    std::vector<std::thread> threads;
    std::vector<std::function<void()>> jobs;
    uint64_t generation = 0;
    int active = 0, remaining = 0;
    int max_threads_cap = 0;
    int io_threads_cfg = 4;
    bool enabled_cfg = true;
    bool pin_non_prime_cfg = false;
    int io_nice_cfg = 0;
    bool quit = false;
    bool unavailable = false;

    void stop() {
        { std::lock_guard<std::mutex> lock(mutex); quit = true; }
        go.notify_all();
        for (auto & thread : threads) if (thread.joinable()) thread.join();
    }
    bool ensure_threads() {
        if (!threads.empty()) return true;
        const int cap = max_threads_cap > 0 ? std::min(max_threads_cap, io_threads_cfg) : io_threads_cfg;
        const bool pin = pin_non_prime_cfg;
        const int nice = io_nice_cfg;
        try {
            for (int id = 0; id < cap; ++id) {
                threads.emplace_back([this, id, pin, nice]() {
                    moe_configure_io_worker_thread("moe-io", pin, nice);
                    uint64_t seen = 0;
                    std::unique_lock<std::mutex> lock(mutex);
                    for (;;) {
                        go.wait(lock, [&]() { return quit || seen != generation; });
                        if (quit) return;
                        seen = generation;
                        if (id >= active) continue;
                        auto fn = std::move(jobs[(size_t) id]);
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
    void configure(const llama_moe_env_config & env) {
        io_threads_cfg    = env.io_threads;
        enabled_cfg       = env.io_pool;
        pin_non_prime_cfg = env.pin_non_prime;
        io_nice_cfg       = env.io_nice;
    }
    ~moe_io_pool() { stop(); }
    bool pool_enabled() const { return enabled_cfg; }
    bool run(int count, const std::function<void()> & fn) {
        if (!start(count, fn)) return false;
        wait();
        return true;
    }
    // Pair each successful start with one wait. A decode abort can join the
    // generation on a different thread, so no mutex stays locked across calls.
    bool start(int count, const std::function<void()> & fn) {
        if (!pool_enabled()) return false;
        std::lock_guard<std::mutex> caller(call_mutex);
        if (unavailable || !ensure_threads()) return false;
        const int n = std::min(count, (int) threads.size());
        if (n <= 0) return false;
        {
            std::unique_lock<std::mutex> lock(mutex);
            // Only one submitter can wait here. The previous generation belongs
            // to its caller until wait() consumes it, even after the last worker exits.
            idle.wait(lock, [&]() { return jobs.empty(); });
            // Prepare independent callbacks before publishing the generation. Only the
            // caller can see allocation/copy failures. Workers take their job by move.
            jobs.reserve((size_t) n);
            try {
                for (int i = 0; i < n; ++i) jobs.emplace_back(fn);
            } catch (...) {
                jobs.clear();
                throw;
            }
            active = remaining = n;
            ++generation;
        }
        go.notify_all();
        return true;
    }
    void wait() {
        std::unique_lock<std::mutex> lock(mutex);
        done.wait(lock, [&]() { return remaining == 0; });
        jobs.clear();
        lock.unlock();
        idle.notify_one();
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


int64_t now_ns();
void    moe_log(const char * fmt, ...);

struct q4_self_io {
    bool ok = false;
    uint64_t rchar = 0;
    uint64_t read_bytes = 0;
    uint64_t syscr = 0;
};

q4_self_io q4_read_self_io();
LLAMA_ATTRIBUTE_FORMAT(1, 2)
void    k8_premap_log(const char * fmt, ...);
bool    moe_resize_profile();
void    moe_profile_log(const char * fmt, ...);
int     moe_count_fds();
long    moe_read_proc_value(const char * path, const char * key);
int64_t pressure_now_us();
long    pressure_read_avail_kb();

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


inline moe_handoff_context handoff_request(moe_handoff_context context, llama_moe::slot_manager::ticket ticket) {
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
    explicit moe_handoff_trace(const llama_moe_env_config & env) {
        if (env.handoff_trace_path.empty()) return;
        if (!env.handoff_trace_capacity_raw.empty()) {
            const char * count = env.handoff_trace_capacity_raw.c_str();
            char * end = nullptr;
            const unsigned long long requested = std::strtoull(count, &end, 10);
            if (*count && end && !*end && requested >= 1024 && requested <= 1048576) capacity = requested;
            else moe_log("handoff-trace: invalid capacity %s; using %llu", count, (unsigned long long) capacity);
        }
        path = env.handoff_trace_path;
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
extern thread_local moe_handoff_thread_context handoff_thread;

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


bool probe_o_direct(const std::string & path);

using metal_buf_fn = bool (*)(ggml_backend_buffer_t);
metal_buf_fn lookup_metal_buf_fn(ggml_backend_buffer_t buf, const char * name);

// ── B fixed-VA（task-23）runtime 侧 helper ──────────────────────────────────
// runtime 只通过 backend test-only proc 操作固定 VA（env-gated，默认不调用）。
using fixedva_reserve_fn   = bool (*)(ggml_backend_buffer_t, uint64_t, uint64_t *);
using fixedva_unreserve_fn = bool (*)(ggml_backend_buffer_t, uint64_t, uint64_t);
using fixedva_set_fn       = bool (*)(ggml_backend_buffer_t, uint64_t);
using fixedva_premap_fn    = bool (*)(ggml_backend_buffer_t);
using fixedva_hapmap_fn    = bool (*)(ggml_backend_buffer_t);
using fixedva_mapsize_fn   = uint64_t (*)(ggml_backend_buffer_t);
/// task-44: 撤销 fixed VA 的 DSP HAP 映射 + host fastrpc_munmap，**保留 reservation**。
/// 必须在释放 fixed arena（buffer free / window_arenas[g].reset()）之前调用，
/// 否则 reserved VA 上残留旧 HAP 映射，restore 用新 fd remap 同一 VA 会
/// fastrpc_mmap err 0x1a（task-32 B8+3GiB / B24 复现）。
using fixedva_unmap_fn     = bool (*)(ggml_backend_buffer_t, uint64_t, uint64_t);
/// task-44/task-48: 普通（unfixed）extended buffer 的 DSP HAP unmap + host best-effort。
/// 空指针 = 旧 backend，保持原行为（仅 sbuf->unmap()）。
using extended_unmap_fn    = bool (*)(ggml_backend_buffer_t);
using buffer_sync_fn       = bool (*)(ggml_backend_buffer_t);

struct fixedva_procs {
    fixedva_reserve_fn   reserve     = nullptr;
    fixedva_unreserve_fn unreserve   = nullptr;
    fixedva_set_fn       set         = nullptr;
    fixedva_premap_fn    premap      = nullptr;
    fixedva_hapmap_fn    hapmap      = nullptr;
    fixedva_mapsize_fn   map_size    = nullptr;
    fixedva_unmap_fn     unmap       = nullptr;
    extended_unmap_fn    ext_unmap   = nullptr;
    fixedva_premap_fn    ext_prepare = nullptr;
    buffer_sync_fn       buffer_sync = nullptr;
};

fixedva_procs lookup_fixedva_procs(ggml_backend_buffer_t buf);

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
    bool cancel_stale = true;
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
    bool pin_non_prime_cfg = false;
    int  io_nice_cfg = 0;
    int  merge_prefetch_mode = 0;

    ~lookahead_expert_prefetch() { stop(); }

    void init(int32_t slots, int32_t experts, int32_t last_moe,
              const llama_moe_env_config & env,
              std::function<read_result(int, int, int, bool, llama_moe::slot_manager::ticket)> fn, moe_handoff_trace * trace_sink);

    void set_depth(int32_t want);

    void stop();

    void drain();

    void report() const;

    void reset() {
        std::lock_guard<std::mutex> lk(mtx);
        arm_layer = -1;
        arm_n = 0;
    }

    void observe_demand(int layer, uint64_t epoch, int rows);

    // Call only after stop(): the final in-flight job must be included.
    void report_completed() const;

    void take(int32_t layer, std::vector<hit> & out);

    // Queue bookkeeping never calls the layer authority while mtx is held.
    // A removed task remains in remaining until its exact queued ticket has
    // been cancelled, just as a popped worker remains counted until return.
    std::atomic<size_t> queued_count{0};
    void sync_queued_count_locked() {
        queued_count.store(queue.size(), std::memory_order_release);
    }
    void finish_refresh_task_locked(const task & t);

    template<class Predicate> void cancel_refresh_tasks(Predicate obsolete, bool expired) {
        if (queued_count.load(std::memory_order_acquire) == 0) {
            return;
        }
        std::vector<task> removed;
        {
            std::lock_guard<std::mutex> lock(mtx);
            if (queue.empty() || std::none_of(queue.begin(), queue.end(), [&](const task & t) { return t.request && obsolete(t); })) return;
            // Reserve before the first erase: allocation failure must not leave
            // an unowned removed task contributing to job.remaining forever.
            removed.reserve(queue.size());
            for (auto it = queue.begin(); it != queue.end();) {
                if (!it->request || !obsolete(*it)) { ++it; continue; }
                removed.push_back(*it); it = queue.erase(it);
            }
            sync_queued_count_locked();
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

    void refreshed_predictions_into(int32_t layer, uint64_t epoch, std::vector<int32_t> & out);

    bool arm_refreshed(int32_t layer, const std::vector<int32_t> & pred, uint64_t epoch, int rows, bool near,
                       std::vector<int32_t> * out_armed = nullptr);

    bool arm_managed(int32_t layer, const std::vector<int32_t> & pred, uint64_t epoch, int rows);

    void arm(int32_t layer_next, const std::vector<int32_t> & pred, uint64_t epoch, int rows);

    void finish_task(const task & t, read_result result, bool failed, int64_t start_ns);

    /// MERGE_PREFETCH=0 的单专家旧路径。原样保留读顺序 / 计数 / trace，
    /// 不引入任何 batch 分配，保证默认行为（含热路径开销）不变。
    void run_single(const task & t);

    /// 常驻读线程：从 FIFO 取一个 (层, 专家)，读进目标层窗口并发布。
    /// 并发度由线程数决定（默认 = LLAMA_MOE_IO_THREADS），不再是「每 job 现开 n 个线程」。
    ///
    /// R4a：`LLAMA_MOE_MERGE_PREFETCH=1|2` 时，在锁内把 queue 里**同层、同 epoch、
    /// 同落点**的 task 一起取走，交给 read_batch_fn。这样同一预测批次（同一
    /// lookahead step）的请求能一次规划；不会跨层、不会跨 phase（queue 里只有
    /// prefetch task）。mode=0 时仍只取一个，逐专家读、读顺序逐字节不变。
    void worker_loop();
};

struct moe_window_arena {
    struct part {
        ggml_backend_buffer_type_t buft = nullptr;
        ggml_context *             ctx  = nullptr;
        ggml_backend_buffer_t      buf  = nullptr;
        std::vector<ggml_tensor *> tensors;
        size_t                     bytes = 0;
        /// LLAMA_MOE_K8_PREMAP：该 backing 由 opt-in premap 在 init 做过
        /// host 注册 + DSP HAP map，且 unmap 尚未被确认。
        /// 身份必须挂在 **part 实例** 上，不能用"buffer 指针的全局集合"：
        /// k8_release_one() free 后 `*p = {}`，k8_restore_layer() 可能在
        /// 同一地址分配新 backing（指针复用），指针集合会把从未 premap 的
        /// backing 误判成 premap 成员（地址复用导致的假阳性泄漏/错误归属）。
        bool premap_backing = false;
        bool evictable_mapping = false;
        /// 同一 part 的 DSP 映射只撤一次；重复 unmap 会在 backend 侧
        /// 触摸已释放的 shared_buffer（G=40 teardown UAF，2026-11-26）。
        bool unmap_done = false;
        /// multi part 的 leaf 级记账：成功的 leaf 不重复 unmap，失败的 leaf
        /// 保留身份以便下一次安全点重试（partial failure，2026-11-26 review）。
        llama_moe::unmap_leaf_state unmap_leaves;
    };

    std::vector<part> parts;
    size_t bytes = 0;
    int    width = 0;
    int    prefetch = 0;

    /// P1b: 两阶段发布用。create() 只建张量/分配 buffer，不改 context 的
    /// dec_bindings；全部成功后调用 publish_dec_bindings() 才切换，保证局部
    /// resize 分配失败时旧窗口的指针/缓存原样保留。
    struct dec_entry {
        size_t        il = 0;
        int           fam = 0;
        ggml_tensor * t = nullptr;
    };
    struct k8_entry {
        size_t il;
        int fam;
        bool compact_q3k = false;
        ggml_tensor * base = nullptr;
        ggml_tensor * view = nullptr;
        std::vector<ggml_tensor *> peers;
        size_t raw_nb1 = 0, raw_nb2 = 0, raw_nb3 = 0;
    };
    std::vector<dec_entry> entries;
    std::vector<k8_entry> k8_entries;
    bool k8_view = false;

    void publish_dec_bindings(llama_moe_detail::moe_dynamic_dec_bindings & bindings) const;

    moe_window_arena() = default;
    moe_window_arena(const moe_window_arena &) = delete;
    moe_window_arena & operator=(const moe_window_arena &) = delete;

    ~moe_window_arena() { destroy(); }

    void destroy();

    static std::unique_ptr<moe_window_arena> create(
            const llama_model & model, const llama_moe_env_config & env,
            const std::vector<int32_t> & widths, int prefetch,
            size_t il_begin = 0, size_t il_end = (size_t) -1, bool publish = true,
            bool is_resize = false, const std::vector<char> * split_layers = nullptr,
            bool chunk_paging = false, int32_t chunk_slots = 0,
            int32_t paging_base_chunks = 1);
};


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

} // namespace llama_moe_detail
