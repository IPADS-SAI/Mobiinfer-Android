#include "q4-trace.h"
#include "common-runtime-config.h"
#include "log.h"

#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

#if defined(__ANDROID__)
#include <android/log.h>
#endif

namespace {

std::once_flag g_init_once;
bool g_trace = false;
bool g_ckpt  = false;

std::atomic<uint64_t> g_target_graphs{0};
std::atomic<uint64_t> g_decode_graphs{0};
std::atomic<uint64_t> g_recompute_graphs{0};
std::atomic<uint64_t> g_draft_calls{0};
std::atomic<uint64_t> g_draft_tokens{0};
std::atomic<uint64_t> g_update_tgt{0};
std::atomic<uint64_t> g_load_tgt{0};
std::atomic<uint64_t> g_update_bytes{0};
std::atomic<uint64_t> g_load_bytes{0};

bool env_on(const char * name) {
    const char * v = common_runtime_config::raw_env(name);
    return v != nullptr && *v != '\0' && std::strcmp(v, "0") != 0;
}

void do_init() {
    g_trace = env_on("LLAMA_Q4_TRACE");
    g_ckpt  = g_trace || env_on("LLAMA_Q4_CKPT_TRACE");
    if (g_trace) {
        std::fprintf(stderr, "Q4TRACE init trace=1 ckpt_trace=%d\n", g_ckpt ? 1 : 0);
        std::fflush(stderr);
    }
}

void emit(const char * fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);

#if defined(__ANDROID__)
    // Keep the "Q4TRACE " marker in the logcat message itself, not only in
    // the tag, so `adb logcat -s Qwen4Trace` output is directly greppable.
    __android_log_print(ANDROID_LOG_INFO, "Qwen4Trace", "Q4TRACE %s", buf);
    // The App persists the common logger to runtime.log. Keep a durable
    // copy of counters when the device logcat snapshot omits native lines.
    LOG_INF("Q4TRACE %s\n", buf);
#endif
    std::fprintf(stderr, "Q4TRACE %s\n", buf);
    std::fflush(stderr);
}

} // namespace

namespace q4trace {

void init_from_env() {
    std::call_once(g_init_once, do_init);
}

bool enabled() {
    init_from_env();
    return g_trace;
}

bool ckpt_enabled() {
    init_from_env();
    return g_ckpt;
}

void target_graph(const char * phase, int n_tokens, int n_rs_seq, bool recompute, int ret, int64_t wall_us) {
    if (!enabled()) {
        return;
    }
    g_target_graphs.fetch_add(1, std::memory_order_relaxed);
    if (phase != nullptr && std::strcmp(phase, "decode") == 0) {
        g_decode_graphs.fetch_add(1, std::memory_order_relaxed);
    }
    if (recompute) {
        g_recompute_graphs.fetch_add(1, std::memory_order_relaxed);
    }
    emit("graph phase=%s n_tokens=%d n_rs_seq=%d recompute=%d ret=%d wall_us=%lld "
         "target_graphs=%llu decode_graphs=%llu recompute_graphs=%llu "
         "draft_calls=%llu draft_tokens=%llu update_tgt=%llu update_bytes=%llu "
         "load_tgt=%llu load_bytes=%llu",
         phase != nullptr ? phase : "unknown", n_tokens, n_rs_seq, recompute ? 1 : 0, ret,
         (long long) wall_us,
         (unsigned long long) g_target_graphs.load(std::memory_order_relaxed),
         (unsigned long long) g_decode_graphs.load(std::memory_order_relaxed),
         (unsigned long long) g_recompute_graphs.load(std::memory_order_relaxed),
         (unsigned long long) g_draft_calls.load(std::memory_order_relaxed),
         (unsigned long long) g_draft_tokens.load(std::memory_order_relaxed),
         (unsigned long long) g_update_tgt.load(std::memory_order_relaxed),
         (unsigned long long) g_update_bytes.load(std::memory_order_relaxed),
         (unsigned long long) g_load_tgt.load(std::memory_order_relaxed),
         (unsigned long long) g_load_bytes.load(std::memory_order_relaxed));
}

void draft_call(int n_draft, int n_rs_seq) {
    if (!enabled()) {
        return;
    }
    g_draft_calls.fetch_add(1, std::memory_order_relaxed);
    g_draft_tokens.fetch_add((uint64_t) (n_draft > 0 ? n_draft : 0), std::memory_order_relaxed);
    emit("draft call=%llu n_draft=%d n_rs_seq=%d draft_calls=%llu draft_tokens=%llu",
         (unsigned long long) g_draft_calls.load(std::memory_order_relaxed), n_draft, n_rs_seq,
         (unsigned long long) g_draft_calls.load(std::memory_order_relaxed),
         (unsigned long long) g_draft_tokens.load(std::memory_order_relaxed));
}

void ckpt_update(size_t bytes, int64_t us, int n_rs_seq) {
    if (!ckpt_enabled()) {
        return;
    }
    g_update_tgt.fetch_add(1, std::memory_order_relaxed);
    g_update_bytes.fetch_add((uint64_t) bytes, std::memory_order_relaxed);
    std::fprintf(stderr, "[q4-ckpt] update_tgt size=%zu us=%lld\n", bytes, (long long) us);
    std::fflush(stderr);
    emit("ckpt op=update_tgt size=%zu us=%lld n_rs_seq=%d update_tgt=%llu update_bytes=%llu "
         "load_tgt=%llu load_bytes=%llu",
         bytes, (long long) us, n_rs_seq,
         (unsigned long long) g_update_tgt.load(std::memory_order_relaxed),
         (unsigned long long) g_update_bytes.load(std::memory_order_relaxed),
         (unsigned long long) g_load_tgt.load(std::memory_order_relaxed),
         (unsigned long long) g_load_bytes.load(std::memory_order_relaxed));
}

void ckpt_load(size_t bytes, int64_t us, int n_rs_seq) {
    if (!ckpt_enabled()) {
        return;
    }
    g_load_tgt.fetch_add(1, std::memory_order_relaxed);
    g_load_bytes.fetch_add((uint64_t) bytes, std::memory_order_relaxed);
    std::fprintf(stderr, "[q4-ckpt] load_tgt size=%zu us=%lld\n", bytes, (long long) us);
    std::fflush(stderr);
    emit("ckpt op=load_tgt size=%zu us=%lld n_rs_seq=%d update_tgt=%llu update_bytes=%llu "
         "load_tgt=%llu load_bytes=%llu",
         bytes, (long long) us, n_rs_seq,
         (unsigned long long) g_update_tgt.load(std::memory_order_relaxed),
         (unsigned long long) g_update_bytes.load(std::memory_order_relaxed),
         (unsigned long long) g_load_tgt.load(std::memory_order_relaxed),
         (unsigned long long) g_load_bytes.load(std::memory_order_relaxed));
}

void summary(const char * where) {
    if (!enabled()) {
        return;
    }
    emit("summary where=%s target_graphs=%llu decode_graphs=%llu recompute_graphs=%llu "
         "draft_calls=%llu draft_tokens=%llu update_tgt=%llu update_bytes=%llu "
         "load_tgt=%llu load_bytes=%llu",
         where != nullptr ? where : "unknown",
         (unsigned long long) g_target_graphs.load(std::memory_order_relaxed),
         (unsigned long long) g_decode_graphs.load(std::memory_order_relaxed),
         (unsigned long long) g_recompute_graphs.load(std::memory_order_relaxed),
         (unsigned long long) g_draft_calls.load(std::memory_order_relaxed),
         (unsigned long long) g_draft_tokens.load(std::memory_order_relaxed),
         (unsigned long long) g_update_tgt.load(std::memory_order_relaxed),
         (unsigned long long) g_update_bytes.load(std::memory_order_relaxed),
         (unsigned long long) g_load_tgt.load(std::memory_order_relaxed),
         (unsigned long long) g_load_bytes.load(std::memory_order_relaxed));
}

} // namespace q4trace
