// Host and device regression test: Issue #28 B10 non-paging restore-wait idle pool reclaim.
//
// Verifies against the real production libllama + external expert fixture:
//   * non-paging slab fallback pool: while pressure_step is in its restore
//     waiting period, an idle fallback_pool entry is trimmed when
//     avail_mb >= low_mb + pool_trim_mb; the call returns 0 but window_bytes
//     and pool_bytes drop by one fallback arena (generation unchanged);
//   * the trim is gated by the watermark and by pool_base_depth, and the
//     non-paging path still performs real llama_decode before/after restore;
//   * injected arena allocation failures roll back release/restore state;
//   * the same pressure sequence is run against the baseless global slot pool
//     (host chunks) for comparison (no restore-wait idle trim, no restore);
//   * the paged comparator checks backend capability and runs the same
//     sequence only when the backend exposes the chunk-paging procs;
//   * the read-only T0031 qwen3moe fixture exercises the static-window
//     negative path (pressure_step cannot shrink a non-dynamic window).
//
// Standalone build/run from the repository root (no shared build edits):
//   g++ -std=c++17 -O2 -DNDEBUG -Wall -Wextra -Werror -Iinclude -Iggml/include tests/test-moe-pressure-idle-pool.cpp -L<lib-dir> -Wl,-rpath,<lib-dir> -lllama -lggml -lggml-base -o test-moe-pressure-idle-pool
//   LD_LIBRARY_PATH=<lib-dir> ./test-moe-pressure-idle-pool <qwen35moe.gguf> <qwen35moe_experts> [<t0031.gguf> <t0031_experts>]
//
// On a Hexagon device with a matching skel and HTP-tiled model, run each
// comparison in a new process:
//   ./test-moe-pressure-idle-pool --htp-global <model.gguf> <experts-htp-tiled>
//   ./test-moe-pressure-idle-pool --htp-paging <model.gguf> <experts-htp-tiled>
//
// The primary fixture is the tiny dynamic-window qwen35moe fixture derived
// for the B10 pressure tests (3 layers, 4 experts, top-k 2, F32).  The second
// pair is the read-only T0031 qwen3moe fixture.  Missing primary fixture files
// return 77 (SKIP) after printing "SKIP:".  Missing optional T0031 files print
// an explicit SKIP line and do not fail the dynamic-window checks.
//
// Test injection uses LLAMA_MOE_TEST_CLOCK_MS (inner pressure_step clock) and
// LLAMA_MOE_TEST_NOW_MS (outer KV-first clock) plus
// LLAMA_MOE_TEST_MEMAVAIL_KB.  All checks are plain control flow (no assert),
// so they remain active with -DNDEBUG.  No absolute paths are embedded here.

#include "ggml-backend.h"
#include "llama.h"
#include "../src/llama-ext.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <sys/stat.h>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
extern char ** environ;
#endif

namespace {

constexpr int kSkipReturnCode = 77;
constexpr int32_t kDecodeWindow = 16;
constexpr int32_t kFallbackWidth = 4;
constexpr int32_t kLowMb = 1000;
constexpr int32_t kHighMb = 2000;
constexpr int32_t kNeedMb = 200;
constexpr int32_t kCooldownMs = 500;
constexpr int32_t kPoolTrimMb = 768;
constexpr int64_t kRestoreStepBytes = 1LL << 20;
constexpr int32_t kGlobalPoolChunks = 10;

int g_checks = 0;
int g_fail = 0;
int g_skipped = 0;
bool g_dynamic_skipped = false;

#define CHECK(cond, ...) do { \
    ++g_checks; \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s: ", __func__); \
        std::fprintf(stderr, __VA_ARGS__); \
        std::fprintf(stderr, " [%s]\n", #cond); \
        ++g_fail; \
    } \
} while (0)

bool path_is_file(const std::string & path) {
    struct stat st = {};
    return !path.empty() && stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

bool fixture_exists(const char * model, const char * experts) {
    if (!model || !experts) return false;
    const std::string manifest = std::string(experts) + "/manifest.json";
    return path_is_file(model) && path_is_file(manifest);
}

void clear_env() {
#ifndef _WIN32
    std::vector<std::string> names;
    for (char ** e = environ; e && *e; ++e) {
        const char * eq = std::strchr(*e, '=');
        if (!eq) continue;
        const size_t n = (size_t) (eq - *e);
        if ((n >= 10 && std::strncmp(*e, "LLAMA_MOE_", 10) == 0) ||
            (n >= 9  && std::strncmp(*e, "LLAMA_KV_", 9) == 0) ||
            (n >= 6  && std::strncmp(*e, "Q4_IO_", 6) == 0)) {
            names.emplace_back(*e, n);
        }
    }
    for (const auto & name : names) {
        unsetenv(name.c_str());
    }
#endif
}

void set_env(const char * name, const char * value) {
    if (setenv(name, value, 1) != 0) {
        ++g_fail;
        std::fprintf(stderr, "FAIL setenv(%s=%s)\n", name, value);
    }
}

void set_clock_ms(long long ms) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%lld", ms);
    set_env("LLAMA_MOE_TEST_CLOCK_MS", buf);
    set_env("LLAMA_MOE_TEST_NOW_MS", buf);
}

void set_avail_kb(long kb) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%ld", kb);
    set_env("LLAMA_MOE_TEST_MEMAVAIL_KB", buf);
}

struct BackendGuard {
    BackendGuard() {
        ggml_backend_load_all();
        llama_backend_init();
    }
    ~BackendGuard() { llama_backend_free(); }
    BackendGuard(const BackendGuard &) = delete;
    BackendGuard & operator=(const BackendGuard &) = delete;
};

struct ModelGuard {
    llama_model * p = nullptr;
    explicit ModelGuard(llama_model * v) : p(v) {}
    ~ModelGuard() { if (p) llama_model_free(p); }
    ModelGuard(const ModelGuard &) = delete;
    ModelGuard & operator=(const ModelGuard &) = delete;
};

struct ContextGuard {
    llama_context * p = nullptr;
    explicit ContextGuard(llama_context * v) : p(v) {}
    ~ContextGuard() { if (p) llama_free(p); }
    ContextGuard(const ContextGuard &) = delete;
    ContextGuard & operator=(const ContextGuard &) = delete;
};

llama_model * load_model(const char * model_path, const char * experts_path,
                         ggml_backend_dev_t * devices = nullptr) {
    llama_model_params mp = llama_model_default_params();
    mp.moe_experts_path = experts_path;
    if (devices) {
        set_env("LLAMA_MOE_HTP_PACKED_DIR", experts_path);
        set_env("LLAMA_MOE_O_DIRECT", "1");
        set_env("LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH", "0");
        mp.devices = devices;
        mp.n_gpu_layers = 99;
        mp.moe_slot_bank = 256;
        return llama_model_load_from_file(model_path, mp);
    }
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    mp.use_mmap = false;
    mp.use_extra_bufts = false;
    mp.moe_slot_bank = 4;
    return llama_model_load_from_file(model_path, mp);
}

llama_context * make_context(llama_model * model, bool htp = false) {
    llama_context_params cp = llama_context_default_params();
    if (htp) {
        cp.n_ctx = 2048;
        cp.n_batch = 512;
        cp.n_ubatch = 128;
        cp.n_threads = 4;
        cp.n_threads_batch = 4;
        return llama_init_from_model(model, cp);
    }
    cp.n_ctx = 64;
    cp.n_batch = 4;
    cp.n_ubatch = 4;
    cp.n_threads = 2;
    cp.n_threads_batch = 2;
    cp.offload_kqv = false;
    cp.op_offload = false;
    return llama_init_from_model(model, cp);
}

std::string model_arch(llama_model * model) {
    char buf[64] = {0};
    if (llama_model_meta_val_str(model, "general.architecture", buf, sizeof(buf)) > 0) {
        return std::string(buf);
    }
    return {};
}

struct DecodeResult {
    int32_t rc = -1;
    std::vector<llama_token> tokens;
    uint64_t logits_hash = 1469598103934665603ULL;
    int64_t unique_delta = 0;
    int64_t miss_delta = 0;
    int64_t unique_final = 0;
    int64_t miss_final = 0;
};

bool read_last_logits(llama_context * ctx, int32_t vocab, llama_token & out_tok,
                      uint64_t & hash) {
    const float * logits = llama_get_logits_ith(ctx, -1);
    if (!logits) {
        return false;
    }
    llama_token best = 0;
    float best_val = -std::numeric_limits<float>::infinity();
    for (int32_t i = 0; i < vocab; ++i) {
        const float v = logits[i];
        if (!std::isfinite(v)) {
            return false;
        }
        uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        for (int b = 0; b < 4; ++b) {
            hash ^= (uint64_t) ((bits >> (8 * b)) & 0xffu);
            hash *= 1099511628211ULL;
        }
        if (i == 0 || v > best_val) {
            best_val = v;
            best = (llama_token) i;
        }
    }
    out_tok = best;
    return true;
}

DecodeResult run_decode_sequence(llama_context * ctx, int32_t vocab, int n_steps) {
    DecodeResult res;
    const int64_t u0 = llama_moe_total_unique(ctx);
    const int64_t m0 = llama_moe_total_miss(ctx);

    llama_token prompt[2] = { 1, 2 };
    int32_t rc = llama_decode(ctx, llama_batch_get_one(prompt, 2));
    if (rc != 0) {
        res.rc = rc;
        return res;
    }
    llama_token tok = 0;
    if (!read_last_logits(ctx, vocab, tok, res.logits_hash)) {
        res.rc = -1;
        return res;
    }
    res.tokens.push_back(tok);
    for (int step = 0; step < n_steps; ++step) {
        llama_token cur = tok;
        rc = llama_decode(ctx, llama_batch_get_one(&cur, 1));
        if (rc != 0) {
            res.rc = rc;
            return res;
        }
        if (!read_last_logits(ctx, vocab, tok, res.logits_hash)) {
            res.rc = -1;
            return res;
        }
        res.tokens.push_back(tok);
    }
    res.rc = 0;
    res.unique_final = llama_moe_total_unique(ctx);
    res.miss_final = llama_moe_total_miss(ctx);
    res.unique_delta = res.unique_final - u0;
    res.miss_delta = res.miss_final - m0;
    return res;
}

void log_decode(const char * mode, const char * tag, const DecodeResult & r) {
    std::printf("DECODE mode=%s tag=%s rc=%d tokens=", mode, tag, (int) r.rc);
    for (size_t i = 0; i < r.tokens.size(); ++i) {
        std::printf("%s%d", i ? "," : "", (int) r.tokens[i]);
    }
    std::printf(" logits_hash=%016llx du=%lld dm=%lld unique=%lld miss=%lld\n",
                (unsigned long long) r.logits_hash,
                (long long) r.unique_delta, (long long) r.miss_delta,
                (long long) r.unique_final, (long long) r.miss_final);
    std::fflush(stdout);
}

struct Snapshot {
    size_t window_bytes = 0;
    size_t pool_bytes = 0;
    size_t mapped_bytes = 0;
    size_t paging_mapped_bytes = 0;
    size_t full_bytes = 0;
    int32_t width = 0;
    int32_t resident_chunks = -1;
    uint64_t generation = 0;
    std::vector<int32_t> cached;
};

Snapshot take_snapshot(const llama_context * ctx, int32_t n_layers) {
    Snapshot s;
    s.window_bytes = llama_moe_window_bytes(ctx);
    s.pool_bytes = llama_moe_pool_bytes(ctx);
    s.mapped_bytes = llama_moe_chunk_mapped_bytes(ctx);
    s.paging_mapped_bytes = llama_moe_chunk_paging_mapped_bytes(ctx);
    s.full_bytes = llama_moe_pressure_full_bytes(ctx);
    s.width = llama_moe_window_width(ctx);
    s.resident_chunks = llama_moe_chunk_resident_chunks(ctx);
    s.generation = llama_moe_window_generation(ctx);
    s.cached.resize((size_t) n_layers);
    for (int32_t i = 0; i < n_layers; ++i) {
        s.cached[(size_t) i] = llama_moe_layer_cached_experts(ctx, i);
    }
    return s;
}

struct PressureCall {
    const char * tag;
    long long now_ms;
    long avail_kb;
    int32_t low_mb;
    int32_t high_mb;
    int32_t need_mb;
    int32_t cooldown_ms;
};

struct StepResult {
    int64_t rc = 0;
    Snapshot snap;
};

StepResult apply_step(llama_context * ctx, int32_t n_layers, const PressureCall & c) {
    set_clock_ms(c.now_ms);
    set_avail_kb(c.avail_kb);
    StepResult r;
    r.rc = llama_moe_pressure_step(ctx, c.low_mb, c.high_mb, c.need_mb, c.cooldown_ms);
    r.snap = take_snapshot(ctx, n_layers);
    return r;
}

void log_step(const char * mode, const PressureCall & c, int64_t rc,
              const Snapshot & s, const char * reason) {
    std::printf("PRESSURE-STEP mode=%s tag=%s now_ms=%lld avail_mb=%ld "
                "low_mb=%d high_mb=%d need_mb=%d cooldown_ms=%d rc=%lld "
                "width=%d window_bytes=%zu pool_bytes=%zu mapped_bytes=%zu "
                "paging_mapped_bytes=%zu resident_chunks=%d full_bytes=%zu "
                "generation=%llu cached=",
                mode, c.tag, c.now_ms, c.avail_kb / 1024,
                c.low_mb, c.high_mb, c.need_mb, c.cooldown_ms,
                (long long) rc, (int) s.width, s.window_bytes, s.pool_bytes,
                s.mapped_bytes, s.paging_mapped_bytes, (int) s.resident_chunks,
                s.full_bytes, (unsigned long long) s.generation);
    for (size_t i = 0; i < s.cached.size(); ++i) {
        std::printf("%s%d", i ? "," : "", (int) s.cached[i]);
    }
    std::printf(" reason=%s\n", reason);
    std::fflush(stdout);
}

StepResult run_logged(llama_context * ctx, int32_t n_layers, const char * mode,
                      const PressureCall & c, const char * reason) {
    StepResult r = apply_step(ctx, n_layers, c);
    log_step(mode, c, r.rc, r.snap, reason);
    return r;
}

bool same_snapshot(const Snapshot & a, const Snapshot & b) {
    return a.window_bytes == b.window_bytes &&
           a.pool_bytes == b.pool_bytes &&
           a.mapped_bytes == b.mapped_bytes &&
           a.paging_mapped_bytes == b.paging_mapped_bytes &&
           a.full_bytes == b.full_bytes &&
           a.width == b.width &&
           a.resident_chunks == b.resident_chunks &&
           a.generation == b.generation &&
           a.cached == b.cached;
}

void configure_nonpaging() {
    clear_env();
    set_env("LLAMA_MOE_DYNAMIC_WINDOW", "1");
    set_env("LLAMA_MOE_DECODE_WINDOW", "16");
    set_env("LLAMA_MOE_OWNERSHIP_GROUP", "1");
    set_env("LLAMA_MOE_SLAB_EXPERIMENT", "1");
    set_env("LLAMA_MOE_SLAB_FALLBACK_W", "4");
    set_env("LLAMA_MOE_SLAB_POOL", "1");
    set_env("LLAMA_MOE_SLAB_POOL_TRIM_MB", "768");
    set_env("LLAMA_MOE_SLAB_POOL_PRELOW_MB", "0");
    set_env("LLAMA_MOE_SLAB_RESTORE_STEP_MB", "1");
    set_env("LLAMA_MOE_SLAB_RESTORE_GAP_MS", "500");
    set_env("LLAMA_MOE_SLAB_RESTORE_DELAY_MS", "0");
    set_env("LLAMA_MOE_LOOKAHEAD_PREFETCH", "0");
    set_env("LLAMA_MOE_LOOKAHEAD_ADAPTIVE", "0");
    set_env("LLAMA_MOE_IO_THREADS", "2");
    set_env("LLAMA_MOE_WINDOW_MAX_ROWS", "1");
    set_env("LLAMA_MOE_LIVE_UNION", "0");
    set_env("LLAMA_MOE_SHARED_DECODE", "0");
    set_env("LLAMA_MOE_EXPERT_READY", "0");
    set_env("LLAMA_MOE_KV_FIRST_PRESSURE", "0");
    set_env("LLAMA_KV_FIRST_PRESSURE", "0");
}

void configure_global_pool() {
    clear_env();
    set_env("LLAMA_MOE_DYNAMIC_WINDOW", "0");
    set_env("LLAMA_MOE_BASELESS_POOL", "1");
    set_env("LLAMA_MOE_BASELESS_DIRECT", "0");
    set_env("LLAMA_MOE_BASELESS_PREFETCH", "0");
    set_env("LLAMA_MOE_BASELESS_RESERVE", "0");
    set_env("LLAMA_MOE_CHUNK_SLOTS", "2");
    set_env("LLAMA_MOE_CHUNK_POOL_CHUNKS", "10");
    set_env("LLAMA_MOE_CHUNK_SHRINK_LOW_MB", "1000");
    set_env("LLAMA_MOE_CHUNK_GROW_HIGH_MB", "2000");
    set_env("LLAMA_MOE_LOOKAHEAD_PREFETCH", "0");
    set_env("LLAMA_MOE_IO_THREADS", "2");
    set_env("LLAMA_MOE_SHARED_DECODE", "0");
    set_env("LLAMA_MOE_EXPERT_READY", "0");
    set_env("LLAMA_MOE_KV_FIRST_PRESSURE", "0");
    set_env("LLAMA_KV_FIRST_PRESSURE", "0");
}

void configure_paging() {
    clear_env();
    set_env("LLAMA_MOE_DYNAMIC_WINDOW", "1");
    set_env("LLAMA_MOE_DECODE_WINDOW", "16");
    set_env("LLAMA_MOE_OWNERSHIP_GROUP", "1");
    set_env("LLAMA_MOE_CHUNK_PAGING", "1");
    set_env("LLAMA_MOE_CHUNK_SLOTS", "2");
    set_env("LLAMA_MOE_K8_BACKINGS", "8");
    set_env("LLAMA_MOE_LOOKAHEAD_PREFETCH", "0");
    set_env("LLAMA_MOE_IO_THREADS", "2");
    set_env("LLAMA_MOE_WINDOW_MAX_ROWS", "1");
    set_env("LLAMA_MOE_LIVE_UNION", "0");
    set_env("LLAMA_MOE_SHARED_DECODE", "0");
    set_env("LLAMA_MOE_EXPERT_READY", "0");
    set_env("LLAMA_MOE_KV_FIRST_PRESSURE", "0");
    set_env("LLAMA_KV_FIRST_PRESSURE", "0");
}

void configure_t0031_static() {
    clear_env();
    set_env("LLAMA_MOE_DECODE_WINDOW", "0");
    set_env("LLAMA_MOE_DYNAMIC_WINDOW", "0");
    set_env("LLAMA_MOE_LOOKAHEAD_PREFETCH", "0");
    set_env("LLAMA_MOE_IO_THREADS", "2");
    set_env("LLAMA_MOE_SHARED_DECODE", "0");
    set_env("LLAMA_MOE_EXPERT_READY", "0");
    set_env("LLAMA_MOE_KV_FIRST_PRESSURE", "0");
    set_env("LLAMA_KV_FIRST_PRESSURE", "0");
}

std::vector<PressureCall> make_sequence() {
    return {
        { "invalid_low_zero",              900,   999L  * 1024,     0, 2000, 200, 500 },
        { "invalid_high_eq_low",           900,   999L  * 1024,  1000, 1000, 200, 500 },
        { "low_release_1",                1000,   999L  * 1024,  1000, 2000, 200, 500 },
        { "high_wait_hold_1",             1001,  4000L  * 1024,  1000, 2000, 200, 500 },
        { "low_release_2",                1500,   999L  * 1024,  1000, 2000, 200, 500 },
        { "high_wait_hold_2",             1501,  4000L  * 1024,  1000, 2000, 200, 500 },
        { "restore_slice_at_cooldown",    2000,  4000L  * 1024,  1000, 2000, 200, 500 },
        { "trim_wait_below_watermark",    2001,  1767L  * 1024,  1000, 2000, 200, 500 },
        { "trim_wait_high_blocked",       2002,  4000L  * 1024,  1000, 2000, 200, 500 },
        { "trim_wait_repeat",             2003,  4000L  * 1024,  1000, 2000, 200, 500 },
        { "restore_final_at_cooldown",    2500,  4000L  * 1024,  1000, 2000, 200, 500 },
        { "before_trim_deadline",         2501,  4000L  * 1024,  1000, 2000, 200, 500 },
        { "trim_after_final_restore",     2502,  4000L  * 1024,  1000, 2000, 200, 500 },
    };
}

void run_nonpaging_idle_pool(const char * model_path, const char * experts_path) {
    configure_nonpaging();
    set_clock_ms(0);
    set_avail_kb(8192L * 1024L);

    ModelGuard model(load_model(model_path, experts_path));
    if (!model.p) {
        CHECK(false, "load primary model %s", model_path);
        return;
    }
    const std::string arch = model_arch(model.p);
    if (arch != "qwen35moe" && arch != "qwen4exp") {
        std::printf("SKIP: primary fixture arch=%s is not a dynamic-window MoE architecture\n",
                    arch.c_str());
        g_dynamic_skipped = true;
        return;
    }
    const int32_t n_layers = llama_model_n_layer(model.p);
    ContextGuard ctx(make_context(model.p));
    if (!ctx.p) {
        CHECK(false, "init non-paging context arch=%s", arch.c_str());
        return;
    }
    const int32_t vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.p));
    CHECK(vocab == 32, "expected fixture vocab=32 got %d", (int) vocab);
    if (g_fail) return;

    DecodeResult baseline = run_decode_sequence(ctx.p, vocab, 2);
    log_decode("nonpaging", "baseline", baseline);
    CHECK(baseline.rc == 0, "baseline decode rc=%d", (int) baseline.rc);
    CHECK(baseline.unique_delta > 0 && baseline.miss_delta > 0,
          "baseline slot counters did not advance du=%lld dm=%lld",
          (long long) baseline.unique_delta, (long long) baseline.miss_delta);
    if (baseline.rc != 0) return;

    Snapshot s_init = take_snapshot(ctx.p, n_layers);
    int32_t enabled_layers = 0;
    for (int32_t v : s_init.cached) {
        if (v >= 0) ++enabled_layers;
    }
    CHECK(enabled_layers >= 2, "expected >=2 enabled MoE layers, got %d", (int) enabled_layers);
    CHECK(s_init.width == kDecodeWindow, "initial width=%d expected=%d",
          (int) s_init.width, (int) kDecodeWindow);
    CHECK(s_init.window_bytes > 0 && s_init.window_bytes % (size_t) enabled_layers == 0,
          "initial window=%zu layers=%d", s_init.window_bytes, (int) enabled_layers);
    const size_t layer_full = s_init.window_bytes /
            (size_t) std::max(1, enabled_layers);
    CHECK(layer_full % (size_t) kDecodeWindow == 0,
          "layer_full=%zu not divisible by width=%d", layer_full, (int) kDecodeWindow);
    const size_t slot_bytes = layer_full / (size_t) kDecodeWindow;
    const size_t layer_small = slot_bytes * (size_t) kFallbackWidth;
    const size_t release_freed = layer_full - layer_small;
    CHECK(s_init.pool_bytes == 0, "initial pool=%zu expected 0 (not preallocated)",
          s_init.pool_bytes);
    CHECK(s_init.mapped_bytes == 0 && s_init.paging_mapped_bytes == 0,
          "initial mapped=%zu paging_mapped=%zu",
          s_init.mapped_bytes, s_init.paging_mapped_bytes);
    CHECK(s_init.resident_chunks == -1, "non-paging resident_chunks=%d expected -1",
          (int) s_init.resident_chunks);
    CHECK(s_init.full_bytes == 0, "initial full=%zu expected 0", s_init.full_bytes);
    CHECK(s_init.generation == 0, "initial generation=%llu",
          (unsigned long long) s_init.generation);

    std::vector<PressureCall> seq = make_sequence();

    // Negative cases: invalid watermarks must not alter any state.
    StepResult r_inv0 = run_logged(ctx.p, n_layers, "nonpaging", seq[0], "invalid_watermark");
    CHECK(r_inv0.rc == 0, "invalid low rc=%lld", (long long) r_inv0.rc);
    CHECK(same_snapshot(r_inv0.snap, s_init), "invalid low changed state");
    StepResult r_inv1 = run_logged(ctx.p, n_layers, "nonpaging", seq[1], "invalid_watermark");
    CHECK(r_inv1.rc == 0, "invalid high rc=%lld", (long long) r_inv1.rc);
    CHECK(same_snapshot(r_inv1.snap, s_init), "invalid high changed state");

    // Release layer 1 at t=1000ms, avail=999MB (< low=1000MB).
    StepResult r1 = run_logged(ctx.p, n_layers, "nonpaging", seq[2], "positive_release");
    Snapshot s1 = r1.snap;
    CHECK(r1.rc == (int64_t) release_freed,
          "release1 rc=%lld expected=%zu", (long long) r1.rc, release_freed);
    CHECK(s1.window_bytes == s_init.window_bytes - release_freed,
          "release1 window=%zu expected=%zu", s1.window_bytes,
          s_init.window_bytes - release_freed);
    CHECK(s1.pool_bytes == layer_small, "release1 pool=%zu expected=%zu",
          s1.pool_bytes, layer_small);
    CHECK(s1.full_bytes == s_init.window_bytes, "release1 full=%zu expected=%zu",
          s1.full_bytes, s_init.window_bytes);
    CHECK(s1.generation == 1, "release1 generation=%llu expected=1",
          (unsigned long long) s1.generation);
    CHECK(s1.mapped_bytes == 0 && s1.resident_chunks == -1,
          "release1 mapped=%zu chunks=%d", s1.mapped_bytes, (int) s1.resident_chunks);

    // Inside restore wait (next_restore=t=1500ms), high watermark must hold.
    StepResult r2 = run_logged(ctx.p, n_layers, "nonpaging", seq[3], "restore_wait_hold");
    CHECK(r2.rc == 0, "high wait1 rc=%lld", (long long) r2.rc);
    CHECK(same_snapshot(r2.snap, s1), "high wait1 changed state");

    // Second release at exact release cooldown expiry t=1500ms.
    StepResult r3 = run_logged(ctx.p, n_layers, "nonpaging", seq[4], "positive_release");
    Snapshot s3 = r3.snap;
    CHECK(r3.rc == (int64_t) release_freed,
          "release2 rc=%lld expected=%zu", (long long) r3.rc, release_freed);
    CHECK(s3.window_bytes == s_init.window_bytes - 2 * release_freed,
          "release2 window=%zu expected=%zu", s3.window_bytes,
          s_init.window_bytes - 2 * release_freed);
    CHECK(s3.pool_bytes == 2 * layer_small, "release2 pool=%zu expected=%zu",
          s3.pool_bytes, 2 * layer_small);
    CHECK(s3.generation == 2, "release2 generation=%llu expected=2",
          (unsigned long long) s3.generation);

    StepResult r4 = run_logged(ctx.p, n_layers, "nonpaging", seq[5], "restore_wait_hold");
    CHECK(r4.rc == 0, "high wait2 rc=%lld", (long long) r4.rc);
    CHECK(same_snapshot(r4.snap, s3), "high wait2 changed state");

    // At t=2000ms restore wait expires; restore_step_mb=1 restores k of 2 layers.
    const int32_t restored_now = std::min<int32_t>(2,
            (int32_t) std::max<size_t>(1, ((size_t) kRestoreStepBytes + layer_full - 1) / layer_full));
    StepResult r5 = run_logged(ctx.p, n_layers, "nonpaging", seq[6], "restore_slice");
    Snapshot s5 = r5.snap;
    CHECK(r5.rc == -(int64_t) ((size_t) restored_now * layer_full),
          "restore slice rc=%lld expected=%lld", (long long) r5.rc,
          -(long long) ((size_t) restored_now * layer_full));
    CHECK(s5.window_bytes == s3.window_bytes + (size_t) restored_now * layer_full,
          "restore slice window=%zu expected=%zu", s5.window_bytes,
          s3.window_bytes + (size_t) restored_now * layer_full);
    CHECK(s5.pool_bytes == 2 * layer_small, "restore slice pool=%zu expected=%zu",
          s5.pool_bytes, 2 * layer_small);
    CHECK(s5.generation == 3, "restore slice generation=%llu expected=3",
          (unsigned long long) s5.generation);
    CHECK(s5.full_bytes == s_init.window_bytes, "restore slice full=%zu", s5.full_bytes);

    // Restore wait active; avail=1767MB is one MB below low+trim=1768 -> no trim.
    StepResult r6 = run_logged(ctx.p, n_layers, "nonpaging", seq[7], "trim_below_watermark");
    CHECK(r6.rc == 0, "below watermark rc=%lld", (long long) r6.rc);
    CHECK(same_snapshot(r6.snap, s5), "below watermark changed state");

    // Still in restore wait (next_restore=2500ms), high watermark blocked, but
    // idle fallback_pool entries are trimmed down to pool_base_depth=0. Return is 0.
    StepResult r7 = run_logged(ctx.p, n_layers, "nonpaging", seq[8],
                               "restore_wait_idle_pool_trim");
    Snapshot s7 = r7.snap;
    CHECK(r7.rc == 0, "idle trim rc=%lld expected=0", (long long) r7.rc);
    CHECK(s7.window_bytes == s5.window_bytes - (size_t) restored_now * layer_small,
          "idle trim window=%zu expected=%zu", s7.window_bytes,
          s5.window_bytes - (size_t) restored_now * layer_small);
    CHECK(s7.pool_bytes == 2 * layer_small - (size_t) restored_now * layer_small,
          "idle trim pool=%zu expected=%zu", s7.pool_bytes,
          2 * layer_small - (size_t) restored_now * layer_small);
    CHECK(s7.generation == s5.generation,
          "idle trim generation=%llu expected unchanged=%llu",
          (unsigned long long) s7.generation, (unsigned long long) s5.generation);
    CHECK(s7.full_bytes == s_init.window_bytes, "idle trim full=%zu", s7.full_bytes);
    CHECK(s7.mapped_bytes == 0 && s7.resident_chunks == -1,
          "idle trim mapped=%zu chunks=%d", s7.mapped_bytes, (int) s7.resident_chunks);

    // Repeated call while idle pool is at base depth does nothing.
    StepResult r8 = run_logged(ctx.p, n_layers, "nonpaging", seq[9], "idle_pool_empty");
    CHECK(r8.rc == 0, "repeat trim rc=%lld", (long long) r8.rc);
    CHECK(same_snapshot(r8.snap, s7), "repeat trim changed state");

    const int32_t remaining_active = 2 - restored_now;
    StepResult r9 = run_logged(ctx.p, n_layers, "nonpaging", seq[10], "restore_remaining");
    Snapshot s9 = r9.snap;
    if (remaining_active > 0) {
        CHECK(r9.rc == -(int64_t) ((size_t) remaining_active * layer_full),
              "final restore rc=%lld expected=%lld", (long long) r9.rc,
              -(long long) ((size_t) remaining_active * layer_full));
        CHECK(s9.window_bytes == s7.window_bytes + (size_t) remaining_active * layer_full,
              "final restore window=%zu expected=%zu", s9.window_bytes,
              s7.window_bytes + (size_t) remaining_active * layer_full);
        CHECK(s9.pool_bytes == (size_t) remaining_active * layer_small,
              "final restore pool=%zu expected=%zu", s9.pool_bytes,
              (size_t) remaining_active * layer_small);
    } else {
        CHECK(r9.rc == 0, "final restore rc=%lld expected=0", (long long) r9.rc);
        CHECK(s9.window_bytes == s7.window_bytes,
              "final restore window=%zu expected=%zu", s9.window_bytes, s7.window_bytes);
        CHECK(s9.pool_bytes == 0, "final restore pool=%zu expected=0", s9.pool_bytes);
    }
    CHECK(s9.generation == s7.generation + (remaining_active > 0 ? 1 : 0),
          "final restore generation=%llu expected=%llu",
          (unsigned long long) s9.generation,
          (unsigned long long) (s7.generation + (remaining_active > 0 ? 1 : 0)));
    CHECK(s9.full_bytes == s_init.window_bytes, "final restore full=%zu", s9.full_bytes);

    // The preceding trim at 2002 ms starts its own 500 ms cooldown.
    StepResult held = run_logged(ctx.p, n_layers, "nonpaging", seq[11], "trim_cooldown");
    CHECK(held.rc == 0 && same_snapshot(held.snap, s9), "idle pool trimmed before its deadline");
    StepResult r10 = run_logged(ctx.p, n_layers, "nonpaging", seq[12],
                                "restore_wait_idle_pool_trim");
    Snapshot s10 = r10.snap;
    CHECK(r10.rc == 0, "final trim rc=%lld expected=0", (long long) r10.rc);
    CHECK(s10.window_bytes == s_init.window_bytes,
          "final trim window=%zu expected=%zu", s10.window_bytes, s_init.window_bytes);
    CHECK(s10.pool_bytes == 0, "final trim pool=%zu expected=0", s10.pool_bytes);
    CHECK(s10.generation == s9.generation, "final trim changed generation");

    // Rollback/restore functional check: clear KV and decode the same prompt.
    llama_memory_clear(llama_get_memory(ctx.p), true);
    DecodeResult after = run_decode_sequence(ctx.p, vocab, 2);
    log_decode("nonpaging", "after_restore", after);
    CHECK(after.rc == 0, "post-restore decode rc=%d", (int) after.rc);
    CHECK(after.tokens == baseline.tokens, "post-restore tokens differ from baseline");
    CHECK(after.logits_hash == baseline.logits_hash,
          "post-restore logits hash=%016llx baseline=%016llx",
          (unsigned long long) after.logits_hash,
          (unsigned long long) baseline.logits_hash);
    CHECK(after.unique_delta == baseline.unique_delta &&
          after.miss_delta == baseline.miss_delta,
          "post-restore counters du/dm=%lld/%lld baseline=%lld/%lld",
          (long long) after.unique_delta, (long long) after.miss_delta,
          (long long) baseline.unique_delta, (long long) baseline.miss_delta);
}

void run_nonpaging_failure_rollback(const char * model_path, const char * experts_path) {
    configure_nonpaging();
    set_clock_ms(0);
    set_avail_kb(8192L * 1024L);

    ModelGuard model(load_model(model_path, experts_path));
    if (!model.p) {
        CHECK(false, "load rollback model");
        return;
    }
    const int32_t n_layers = llama_model_n_layer(model.p);
    ContextGuard ctx(make_context(model.p));
    if (!ctx.p) {
        CHECK(false, "init rollback context");
        return;
    }
    const int32_t vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.p));
    DecodeResult baseline = run_decode_sequence(ctx.p, vocab, 2);
    CHECK(baseline.rc == 0, "rollback baseline decode rc=%d", (int) baseline.rc);
    if (baseline.rc != 0) return;

    Snapshot s0 = take_snapshot(ctx.p, n_layers);
    int32_t enabled_layers = 0;
    for (int32_t v : s0.cached) {
        if (v >= 0) ++enabled_layers;
    }
    CHECK(enabled_layers >= 2, "rollback expected >=2 enabled MoE layers, got %d",
          (int) enabled_layers);
    const size_t layer_full = s0.window_bytes /
            (size_t) std::max(1, enabled_layers);
    const size_t layer_small = layer_full * (size_t) kFallbackWidth / (size_t) kDecodeWindow;
    const size_t release_freed = layer_full - layer_small;

    std::vector<PressureCall> seq = make_sequence();

    // Inject release arena failure: release must return 0 and keep the old window.
    set_env("LLAMA_MOE_TEST_FAIL_ARENA_RESIZE", "1");
    StepResult f1 = run_logged(ctx.p, n_layers, "nonpaging-fail", seq[2],
                               "release_alloc_failed_rollback");
    CHECK(f1.rc == 0, "failed release rc=%lld", (long long) f1.rc);
    CHECK(f1.snap.window_bytes == s0.window_bytes,
          "failed release window=%zu expected=%zu", f1.snap.window_bytes, s0.window_bytes);
    CHECK(f1.snap.pool_bytes == 0, "failed release pool=%zu", f1.snap.pool_bytes);
    CHECK(f1.snap.generation == s0.generation, "failed release changed generation");
    CHECK(f1.snap.full_bytes == s0.window_bytes,
          "failed release full=%zu expected=%zu", f1.snap.full_bytes, s0.window_bytes);

    // Failed release pushes the release clock to t=1500ms; retry succeeds there.
    unsetenv("LLAMA_MOE_TEST_FAIL_ARENA_RESIZE");
    StepResult f2 = run_logged(ctx.p, n_layers, "nonpaging-fail", seq[4],
                               "release_retry_after_failure");
    CHECK(f2.rc == (int64_t) release_freed,
          "release retry rc=%lld expected=%zu", (long long) f2.rc, release_freed);
    CHECK(f2.snap.window_bytes == s0.window_bytes - release_freed,
          "release retry window=%zu expected=%zu", f2.snap.window_bytes,
          s0.window_bytes - release_freed);
    CHECK(f2.snap.pool_bytes == layer_small, "release retry pool=%zu expected=%zu",
          f2.snap.pool_bytes, layer_small);
    CHECK(f2.snap.generation == s0.generation + 1, "release retry generation");

    // Inject restore arena failure: restore must return 0 and keep fallback window.
    set_env("LLAMA_MOE_TEST_FAIL_ARENA_RESIZE", "1");
    StepResult f3 = run_logged(ctx.p, n_layers, "nonpaging-fail", seq[6],
                               "restore_alloc_failed_rollback");
    CHECK(f3.rc == 0, "failed restore rc=%lld", (long long) f3.rc);
    CHECK(same_snapshot(f3.snap, f2.snap), "failed restore changed state");

    // Failed restore did not consume the gate; clear injection and retry succeeds.
    unsetenv("LLAMA_MOE_TEST_FAIL_ARENA_RESIZE");
    PressureCall retry_restore = { "restore_retry_after_failure", 2001,
                                   4000L * 1024, kLowMb, kHighMb, kNeedMb, kCooldownMs };
    StepResult f4 = run_logged(ctx.p, n_layers, "nonpaging-fail", retry_restore,
                               "restore_retry_after_failure");
    CHECK(f4.rc == -(int64_t) layer_full,
          "restore retry rc=%lld expected=%lld", (long long) f4.rc, -(long long) layer_full);
    CHECK(f4.snap.window_bytes == s0.window_bytes + layer_small,
          "restore retry window=%zu expected=%zu", f4.snap.window_bytes,
          s0.window_bytes + layer_small);
    CHECK(f4.snap.pool_bytes == layer_small, "restore retry pool=%zu expected=%zu",
          f4.snap.pool_bytes, layer_small);
    CHECK(f4.snap.generation == f2.snap.generation + 1, "restore retry generation");

    // Restore wait trim recovers to the initial byte layout.
    PressureCall trim = { "trim_after_restore_retry", 2002,
                          4000L * 1024, kLowMb, kHighMb, kNeedMb, kCooldownMs };
    StepResult f5 = run_logged(ctx.p, n_layers, "nonpaging-fail", trim,
                               "restore_wait_idle_pool_trim");
    CHECK(f5.rc == 0, "trim after retry rc=%lld", (long long) f5.rc);
    CHECK(f5.snap.window_bytes == s0.window_bytes,
          "trim after retry window=%zu expected=%zu", f5.snap.window_bytes, s0.window_bytes);
    CHECK(f5.snap.pool_bytes == 0, "trim after retry pool=%zu", f5.snap.pool_bytes);
    CHECK(f5.snap.generation == f4.snap.generation, "trim after retry generation changed");

    llama_memory_clear(llama_get_memory(ctx.p), true);
    DecodeResult after = run_decode_sequence(ctx.p, vocab, 2);
    CHECK(after.rc == 0 && after.tokens == baseline.tokens &&
          after.logits_hash == baseline.logits_hash,
          "rollback recovery decode mismatch rc=%d", (int) after.rc);
}

void run_global_pool(const char * model_path, const char * experts_path, ggml_backend_dev_t * devices = nullptr) {
    configure_global_pool();
    if (devices) {
        set_env("LLAMA_MOE_CHUNK_PAGING", "0");
        set_env("LLAMA_MOE_CHUNK_SLOTS", "10");
        set_env("LLAMA_MOE_WINDOW_MAX_ROWS", "1");
    }
    set_clock_ms(0);
    set_avail_kb(8192L * 1024L);

    ModelGuard model(load_model(model_path, experts_path, devices));
    if (!model.p) {
        CHECK(false, "load global pool model");
        return;
    }
    const int32_t n_layers = llama_model_n_layer(model.p);
    // The global pool needs packed expert storage. The CPU fixture uses raw
    // weights, so distinguish that exact rejection from a broken context.
    struct LogProbe {
        ggml_log_callback previous = nullptr;
        void * data = nullptr;
        bool missing_layout = false;
    } probe;
    llama_log_get(&probe.previous, &probe.data);
    llama_log_set([](enum ggml_log_level level, const char * text, void * opaque) {
        auto & log = *static_cast<LogProbe *>(opaque);
        if (std::strstr(text, "baseless pool requires equal packed expert strides")) {
            log.missing_layout = true;
        }
        if (log.previous) log.previous(level, text, log.data);
    }, &probe);
    ContextGuard ctx(make_context(model.p, devices != nullptr));
    llama_log_set(probe.previous, probe.data);
    if (!ctx.p && probe.missing_layout) {
        ++g_skipped;
        std::printf("SKIP: global pool comparator requires packed experts with equal strides\n");
        return;
    }
    if (!ctx.p) {
        CHECK(false, "init global pool context (baseless_pool=1, direct=0)");
        return;
    }
    const int32_t vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.p));
    DecodeResult baseline = run_decode_sequence(ctx.p, vocab, 2);
    log_decode("global-pool", "baseline", baseline);
    CHECK(baseline.rc == 0, "global baseline decode rc=%d", (int) baseline.rc);
    if (baseline.rc != 0) return;

    Snapshot s0 = take_snapshot(ctx.p, n_layers);
    CHECK(s0.full_bytes > 0, "global full_bytes=%zu expected >0", s0.full_bytes);
    CHECK(s0.full_bytes % (size_t) kGlobalPoolChunks == 0,
          "global full=%zu not divisible by pool chunks=%d",
          s0.full_bytes, (int) kGlobalPoolChunks);
    const size_t chunk_bytes = s0.full_bytes / (size_t) kGlobalPoolChunks;
    CHECK(s0.resident_chunks > 0, "global chunks=%d expected >0 after decode",
          (int) s0.resident_chunks);
    CHECK(s0.pool_bytes == (size_t) s0.resident_chunks * chunk_bytes,
          "global pool=%zu expected chunks*chunk=%zu",
          s0.pool_bytes, (size_t) s0.resident_chunks * chunk_bytes);
    CHECK(s0.window_bytes == 0 && s0.width == 0,
          "global window=%zu width=%d expected 0", s0.window_bytes, (int) s0.width);
    CHECK(s0.mapped_bytes == 0 && s0.paging_mapped_bytes == 0,
          "global mapped=%zu paging_mapped=%zu expected 0 on CPU non-direct chunks",
          s0.mapped_bytes, s0.paging_mapped_bytes);
    CHECK(s0.generation == 0, "global generation=%llu expected 0",
          (unsigned long long) s0.generation);

    std::vector<PressureCall> seq = make_sequence();
    Snapshot prev = s0;

    StepResult r_inv0 = run_logged(ctx.p, n_layers, "global-pool", seq[0], "invalid_watermark");
    CHECK(r_inv0.rc == 0 && same_snapshot(r_inv0.snap, prev), "global invalid low changed state");
    StepResult r_inv1 = run_logged(ctx.p, n_layers, "global-pool", seq[1], "invalid_watermark");
    CHECK(r_inv1.rc == 0 && same_snapshot(r_inv1.snap, prev), "global invalid high changed state");

    for (size_t i = 2; i < seq.size(); ++i) {
        const PressureCall & c = seq[i];
        const bool is_low = c.avail_kb < (long) c.low_mb * 1024L;
        StepResult r = run_logged(ctx.p, n_layers, "global-pool", c,
                                  is_low ? "packed_pressure_release" : "packed_pressure_hold_status");
        if (is_low) {
            const size_t deficit = (size_t) ((int64_t) c.low_mb * 1024 - (int64_t) c.avail_kb) * 1024;
            const int32_t need_chunks = (int32_t) ((deficit + chunk_bytes - 1) / chunk_bytes);
            const int32_t current_chunks = std::max(0, (int32_t) prev.resident_chunks);
            const int32_t release_chunks = std::min(current_chunks, need_chunks);
            const int32_t after_chunks = current_chunks - release_chunks;
            const int64_t exp_rc = (int64_t) release_chunks * (int64_t) chunk_bytes;
            CHECK(r.rc == exp_rc, "global %s rc=%lld expected=%lld",
                  c.tag, (long long) r.rc, (long long) exp_rc);
            CHECK(r.snap.resident_chunks == after_chunks,
                  "global %s chunks=%d expected=%d", c.tag,
                  (int) r.snap.resident_chunks, (int) after_chunks);
            CHECK(r.snap.pool_bytes == (size_t) after_chunks * chunk_bytes,
                  "global %s pool=%zu expected=%zu", c.tag, r.snap.pool_bytes,
                  (size_t) after_chunks * chunk_bytes);
        } else {
            CHECK(r.rc == 0, "global %s rc=%lld expected=0", c.tag, (long long) r.rc);
            CHECK(r.snap.resident_chunks == prev.resident_chunks &&
                  r.snap.pool_bytes == prev.pool_bytes,
                  "global %s changed chunks/pool on high/invalid step", c.tag);
        }
        CHECK(r.snap.window_bytes == 0 && r.snap.width == 0,
              "global %s changed window/width", c.tag);
        CHECK(r.snap.mapped_bytes == 0 && r.snap.paging_mapped_bytes == 0,
              "global %s changed mapped bytes", c.tag);
        CHECK(r.snap.generation == 0, "global %s changed generation", c.tag);
        prev = r.snap;
    }

    // Global pressure_step has no restore-wait path: after the sequence the
    // chunk count is already reduced and no idle pool trim/restore occurred.
    CHECK(prev.resident_chunks <= s0.resident_chunks,
          "global chunks grew during sequence: %d -> %d",
          (int) s0.resident_chunks, (int) prev.resident_chunks);
    CHECK(prev.pool_bytes <= s0.pool_bytes,
          "global pool grew during sequence: %zu -> %zu", s0.pool_bytes, prev.pool_bytes);

    llama_memory_clear(llama_get_memory(ctx.p), true);
    DecodeResult after = run_decode_sequence(ctx.p, vocab, 2);
    log_decode("global-pool", "after_pressure", after);
    CHECK(after.rc == 0, "global post-pressure decode rc=%d", (int) after.rc);
    CHECK(after.tokens == baseline.tokens && after.logits_hash == baseline.logits_hash,
          "global post-pressure decode differs from baseline");
}

bool backend_has_paging_procs(ggml_backend_dev_t dev) {
    if (!dev) return false;
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (!reg) return false;
    return ggml_backend_reg_get_proc_address(reg, "ggml_backend_slab_bind_sparse") != nullptr &&
           ggml_backend_reg_get_proc_address(reg, "ggml_backend_extended_prepare_buffer") != nullptr &&
           ggml_backend_reg_get_proc_address(reg, "ggml_backend_extended_unmap_buffer") != nullptr;
}

void run_paging_comparator(const char * model_path, const char * experts_path, ggml_backend_dev_t * devices = nullptr) {
    const bool has_procs = backend_has_paging_procs(
        devices ? devices[0] : ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));
    configure_paging();
    if (devices) {
        // Fit the eight routed experts in each backing on the 35B model.
        set_env("LLAMA_MOE_DECODE_WINDOW", "60");
        set_env("LLAMA_MOE_CHUNK_SLOTS", "10");
        set_env("LLAMA_MOE_K8_BACKINGS", "6");
    }
    set_clock_ms(0);
    set_avail_kb(8192L * 1024L);

    ModelGuard model(load_model(model_path, experts_path, devices));
    if (!model.p) {
        CHECK(false, "load paging comparator model");
        return;
    }
    const int32_t n_layers = llama_model_n_layer(model.p);
    ContextGuard ctx(make_context(model.p, devices != nullptr));

    if (!has_procs) {
        CHECK(ctx.p == nullptr,
              "paging context unexpectedly initialized without chunk-paging backend procs");
        std::printf("SKIP: paging comparator needs backend procs "
                    "ggml_backend_slab_bind_sparse/extended_prepare_buffer/"
                    "extended_unmap_buffer; context init rejected on this backend\n");
        ++g_skipped;
        return;
    }
    if (!ctx.p) {
        CHECK(false, "paging context init failed on backend with chunk-paging procs");
        return;
    }

    const int32_t vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.p));
    DecodeResult baseline = run_decode_sequence(ctx.p, vocab, 2);
    log_decode("paging", "baseline", baseline);
    CHECK(baseline.rc == 0, "paging baseline decode rc=%d", (int) baseline.rc);
    if (baseline.rc != 0) return;

    Snapshot s0 = take_snapshot(ctx.p, n_layers);
    CHECK(s0.width > 0 && s0.window_bytes > 0, "paging width=%d window=%zu",
          (int) s0.width, s0.window_bytes);
    CHECK(s0.resident_chunks >= 0, "paging resident_chunks=%d", (int) s0.resident_chunks);
    CHECK(s0.paging_mapped_bytes > 0, "paging mapped=%zu expected >0",
          s0.paging_mapped_bytes);
    CHECK(s0.mapped_bytes == s0.paging_mapped_bytes,
          "paging mapped getters differ: %zu vs %zu",
          s0.mapped_bytes, s0.paging_mapped_bytes);

    std::vector<PressureCall> seq = make_sequence();
    Snapshot prev = s0;
    for (size_t i = 0; i < seq.size(); ++i) {
        const PressureCall & c = seq[i];
        StepResult r = run_logged(ctx.p, n_layers, "paging", c, "paging_comparator");
        if (i < 2) {
            CHECK(r.rc == 0 && same_snapshot(r.snap, prev),
                  "paging invalid step %s changed state", c.tag);
        }
        CHECK(r.snap.window_bytes > 0, "paging %s window=%zu", c.tag, r.snap.window_bytes);
        CHECK(r.snap.mapped_bytes == r.snap.paging_mapped_bytes,
              "paging %s mapped getters differ", c.tag);
        const int64_t released = (int64_t) prev.mapped_bytes - (int64_t) r.snap.mapped_bytes;
        CHECK(r.rc == released, "paging %s rc=%lld mapped delta=%lld",
              c.tag, (long long) r.rc, (long long) released);
        prev = r.snap;
    }

    llama_memory_clear(llama_get_memory(ctx.p), true);
    DecodeResult after = run_decode_sequence(ctx.p, vocab, 2);
    log_decode("paging", "after_pressure", after);
    CHECK(after.rc == 0, "paging post-pressure decode rc=%d", (int) after.rc);
    CHECK(after.tokens == baseline.tokens && after.logits_hash == baseline.logits_hash,
          "paging post-pressure decode differs from baseline");
}

void run_t0031_static(const char * model_path, const char * experts_path) {
    configure_t0031_static();
    set_clock_ms(0);
    set_avail_kb(8192L * 1024L);

    ModelGuard model(load_model(model_path, experts_path));
    if (!model.p) {
        CHECK(false, "load T0031 fixture model=%s", model_path);
        return;
    }
    const std::string arch = model_arch(model.p);
    CHECK(arch == "qwen3moe", "T0031 fixture arch=%s expected qwen3moe", arch.c_str());
    const int32_t n_layers = llama_model_n_layer(model.p);
    ContextGuard ctx(make_context(model.p));
    if (!ctx.p) {
        CHECK(false, "init T0031 static context");
        return;
    }
    const int32_t vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.p));
    CHECK(vocab == 32, "T0031 fixture vocab=%d expected 32", (int) vocab);
    if (g_fail) return;

    DecodeResult d = run_decode_sequence(ctx.p, vocab, 4);
    log_decode("t0031-static", "baseline", d);
    CHECK(d.rc == 0, "T0031 baseline decode rc=%d", (int) d.rc);
    const std::vector<llama_token> expected = { 16, 31, 31, 31, 31 };
    CHECK(d.tokens == expected, "T0031 expected tokens 16,31,31,31,31");
    CHECK(d.unique_final == 10 && d.miss_final == 10,
          "T0031 counters unique=%lld miss=%lld expected 10/10",
          (long long) d.unique_final, (long long) d.miss_final);

    Snapshot s0 = take_snapshot(ctx.p, n_layers);
    CHECK(s0.width == 0 && s0.window_bytes == 0 && s0.pool_bytes == 0,
          "T0031 static layout width=%d window=%zu pool=%zu expected 0",
          (int) s0.width, s0.window_bytes, s0.pool_bytes);
    CHECK(s0.mapped_bytes == 0 && s0.paging_mapped_bytes == 0,
          "T0031 mapped=%zu/%zu expected 0",
          s0.mapped_bytes, s0.paging_mapped_bytes);
    CHECK(s0.resident_chunks == -1, "T0031 resident_chunks=%d expected -1",
          (int) s0.resident_chunks);
    CHECK(s0.generation == 0, "T0031 generation=%llu expected 0",
          (unsigned long long) s0.generation);

    std::vector<PressureCall> seq = make_sequence();
    StepResult r = run_logged(ctx.p, n_layers, "t0031-static", seq[2],
                              "static_window_no_release");
    CHECK(r.rc == 0, "T0031 static pressure rc=%lld expected 0", (long long) r.rc);
    CHECK(same_snapshot(r.snap, s0), "T0031 static pressure changed state");
}

} // namespace

int main(int argc, char ** argv) {
    if (argc == 4 && (std::strcmp(argv[1], "--htp-global") == 0 ||
                      std::strcmp(argv[1], "--htp-paging") == 0)) {
        if (!fixture_exists(argv[2], argv[3])) {
            std::fprintf(stderr, "SKIP: missing HTP model or tiled expert manifest\n");
            return kSkipReturnCode;
        }
        clear_env();
        BackendGuard backend;
        ggml_backend_dev_t devices[] = {ggml_backend_dev_by_name("HTP0"), nullptr};
        if (!devices[0]) {
            std::fprintf(stderr, "SKIP: HTP0 unavailable\n");
            return kSkipReturnCode;
        }
        if (std::strcmp(argv[1], "--htp-global") == 0) {
            run_global_pool(argv[2], argv[3], devices);
        } else {
            run_paging_comparator(argv[2], argv[3], devices);
        }
        std::printf("HTP-PRESSURE %s checks=%d failures=%d skipped=%d\n", argv[1], g_checks, g_fail, g_skipped);
        return g_fail ? 1 : (g_skipped ? kSkipReturnCode : 0);
    }
    if (argc != 3 && argc != 5) {
        std::fprintf(stderr, "usage: %s <qwen35moe.gguf> <experts_dir> "
                             "[<t0031.gguf> <t0031_experts_dir>]\n",
                     argc > 0 ? argv[0] : "test-moe-pressure-idle-pool");
        return 2;
    }
    const char * model_path = argv[1];
    const char * experts_path = argv[2];
    if (!fixture_exists(model_path, experts_path)) {
        std::fprintf(stderr, "SKIP: primary fixture missing model=%s manifest=%s/manifest.json\n",
                     model_path, experts_path);
        return kSkipReturnCode;
    }

    clear_env();
    BackendGuard backend;

    run_nonpaging_idle_pool(model_path, experts_path);
    if (g_dynamic_skipped) {
        return kSkipReturnCode;
    }
    run_nonpaging_failure_rollback(model_path, experts_path);
    run_global_pool(model_path, experts_path);
    run_paging_comparator(model_path, experts_path);

    if (argc == 5) {
        if (!fixture_exists(argv[3], argv[4])) {
            std::printf("SKIP: optional T0031 fixture missing model=%s manifest=%s/manifest.json\n",
                        argv[3], argv[4]);
            ++g_skipped;
        } else {
            run_t0031_static(argv[3], argv[4]);
        }
    } else {
        std::printf("SKIP: optional T0031 fixture not provided on command line\n");
        ++g_skipped;
    }

    std::printf("MOE-PRESSURE-IDLE-POOL %s checks=%d failures=%d skipped=%d\n",
                g_fail == 0 ? "PASS" : "FAIL", g_checks, g_fail, g_skipped);
    return g_fail == 0 ? 0 : 1;
}
