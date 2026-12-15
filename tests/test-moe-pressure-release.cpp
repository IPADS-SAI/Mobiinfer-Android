// Host regression test: Issue #28 B10 non-paging pressure_step low-watermark
// release + cooldown boundaries with real model/external expert decode.
//
// The T0031 read-only fixture is qwen3moe, whose llama_model::moe_dynamic_window()
// is false; the non-paging release/restore path in src/llama-moe-slot-pressure.cpp
// requires a dynamic per-layer decode window (qwen35moe/qwen4exp).  This test
// therefore loads a tiny deterministic qwen35moe GGUF + matching external expert
// pack (same gguf-py / tools/moe/experts.py extraction format as T0031), runs a
// real CPU llama_decode, then drives llama_moe_pressure_step() with injected
// LLAMA_MOE_TEST_CLOCK_MS and LLAMA_MOE_TEST_MEMAVAIL_KB.
//
// Standalone build/run from repository root (no shared CMake/build edits):
//   g++ -std=c++17 -O2 -DNDEBUG -Wall -Wextra -Werror
//       -Iinclude -Iggml/include tests/test-moe-pressure-release.cpp
//       -L$LLAMA_LIB_DIR -Wl,-rpath,$LLAMA_LIB_DIR
//       -lllama -lggml -lggml-base -o $OUT/test-moe-pressure-release
//   LD_LIBRARY_PATH=$LLAMA_LIB_DIR
//       $OUT/test-moe-pressure-release <qwen35moe-tiny.gguf> <experts_dir>
//
// The test sets LLAMA_MOE_DYNAMIC_WINDOW=1, LLAMA_MOE_DECODE_WINDOW=16,
// LLAMA_MOE_OWNERSHIP_GROUP=1, LLAMA_MOE_SLAB_EXPERIMENT=1,
// LLAMA_MOE_SLAB_FALLBACK_W=4, LLAMA_MOE_KV_FIRST_PRESSURE=0 internally and
// clears interfering MoE/paging env.  Missing fixture => SKIP (exit 77).
// All checks are plain control flow, so they stay active with -DNDEBUG.

#include "llama.h"
#include "ggml-backend.h"
#include "../src/llama-ext.h"

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <sys/stat.h>
#include <vector>

namespace {

int g_checks = 0;
int g_fail = 0;

#define CHECK(cond, ...) do { \
    ++g_checks; \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s | ", __FILE__, __LINE__, #cond); \
        std::fprintf(stderr, __VA_ARGS__); \
        std::fprintf(stderr, "\n"); \
        ++g_fail; \
    } \
} while (0)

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

bool file_exists(const char * path) {
    struct stat st = {};
    return path && stat(path, &st) == 0 && S_ISREG(st.st_mode);
}

void set_env(const char * name, const char * value) {
    if (setenv(name, value, 1) != 0) {
        std::fprintf(stderr, "FAIL setenv(%s=%s): %s\n", name, value, std::strerror(errno));
        ++g_fail;
    }
}

void set_clock_ms(long long ms) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%lld", ms);
    set_env("LLAMA_MOE_TEST_CLOCK_MS", buf);
}

void set_avail_kb(long kb) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%ld", kb);
    set_env("LLAMA_MOE_TEST_MEMAVAIL_KB", buf);
}

int64_t step_pressure(llama_context * ctx, int32_t low, int32_t high,
                      int32_t need, int32_t cooldown) {
    return llama_moe_pressure_step(ctx, low, high, need, cooldown);
}

struct Snapshot {
    size_t window_bytes = 0;
    size_t pool_bytes = 0;
    size_t mapped_bytes = 0;
    size_t full_bytes = 0;
    int32_t window_width = 0;
    int32_t resident_chunks = 0;
    uint64_t generation = 0;
    std::vector<int32_t> cached;
};

Snapshot take_snapshot(const llama_context * ctx) {
    Snapshot s;
    s.window_bytes = llama_moe_window_bytes(ctx);
    s.pool_bytes = llama_moe_pool_bytes(ctx);
    s.mapped_bytes = llama_moe_chunk_mapped_bytes(ctx);
    s.full_bytes = llama_moe_pressure_full_bytes(ctx);
    s.window_width = llama_moe_window_width(ctx);
    s.resident_chunks = llama_moe_chunk_resident_chunks(ctx);
    s.generation = llama_moe_window_generation(ctx);
    s.cached.resize(3);
    for (int i = 0; i < 3; ++i) {
        s.cached[(size_t) i] = llama_moe_layer_cached_experts(ctx, i);
    }
    return s;
}

void log_step(const char * tag, const char * reason,
              int32_t low, int32_t high, int32_t need, int32_t cooldown,
              long long now_ms, long avail_mb, int64_t rc, const Snapshot & s) {
    std::printf("PRESSURE-STEP tag=%s low_mb=%d high_mb=%d need_mb=%d cooldown_ms=%d "
                "now_ms=%lld avail_mb=%ld rc=%lld window_width=%d window_bytes=%zu "
                "pool_bytes=%zu mapped_bytes=%zu resident_chunks=%d full_bytes=%zu "
                "generation=%llu cached=%d,%d,%d reason=%s\n",
                tag, (int) low, (int) high, (int) need, (int) cooldown,
                now_ms, avail_mb, (long long) rc,
                (int) s.window_width, s.window_bytes, s.pool_bytes, s.mapped_bytes,
                (int) s.resident_chunks, s.full_bytes,
                (unsigned long long) s.generation,
                (int) s.cached[0], (int) s.cached[1], (int) s.cached[2],
                reason);
    std::fflush(stdout);
}

int count_zero_cached(const Snapshot & s) {
    int n = 0;
    for (int32_t v : s.cached) {
        if (v == 0) ++n;
    }
    return n;
}

bool select_greedy(llama_context * ctx, int32_t vocab, llama_token & out) {
    const float * logits = llama_get_logits_ith(ctx, -1);
    if (!logits) return false;
    llama_token best = 0;
    float best_val = -std::numeric_limits<float>::infinity();
    for (int32_t i = 0; i < vocab; ++i) {
        const float v = logits[i];
        if (!std::isfinite(v)) return false;
        if (i == 0 || v > best_val) {
            best_val = v;
            best = (llama_token) i;
        }
    }
    out = best;
    return true;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <model.gguf> <experts_dir>\n",
                     argc > 0 ? argv[0] : "test-moe-pressure-release");
        return 2;
    }
    const char * model_path = argv[1];
    const char * experts_path = argv[2];
    std::string manifest_path = std::string(experts_path) + "/manifest.json";
    if (!file_exists(model_path) || !file_exists(manifest_path.c_str())) {
        std::printf("SKIP: fixture missing model=%s manifest=%s\n",
                    model_path, manifest_path.c_str());
        return 77;
    }

    // Pin the exact non-paging dynamic-window path under test.
    set_env("LLAMA_MOE_DYNAMIC_WINDOW", "1");
    set_env("LLAMA_MOE_DECODE_WINDOW", "16");
    set_env("LLAMA_MOE_OWNERSHIP_GROUP", "1");
    set_env("LLAMA_MOE_SLAB_EXPERIMENT", "1");
    set_env("LLAMA_MOE_SLAB_FALLBACK_W", "4");
    set_env("LLAMA_MOE_LOOKAHEAD_PREFETCH", "0");
    set_env("LLAMA_MOE_LOOKAHEAD_ADAPTIVE", "0");
    set_env("LLAMA_MOE_IO_THREADS", "2");
    set_env("LLAMA_MOE_KV_FIRST_PRESSURE", "0");
    set_env("LLAMA_MOE_SHARED_DECODE", "0");
    // Ensure unrelated paths do not take over the non-paging branch.
    unsetenv("LLAMA_MOE_CHUNK_PAGING");
    unsetenv("LLAMA_MOE_SLAB_POOL");
    unsetenv("LLAMA_MOE_SLAB_POOL_PREALLOC");
    unsetenv("LLAMA_MOE_SLAB_POOL_BUDGET_MB");
    unsetenv("LLAMA_MOE_GLOBAL_POOL");
    unsetenv("LLAMA_MOE_BASELESS_POOL");
    unsetenv("LLAMA_MOE_K8_RECLAIM");
    unsetenv("LLAMA_MOE_K8_VIEW");
    unsetenv("LLAMA_MOE_K8_SPLIT_LAYERS");
    unsetenv("LLAMA_MOE_K8_LAYER");
    unsetenv("LLAMA_MOE_TEST_CLOCK_MS");
    unsetenv("LLAMA_MOE_TEST_MEMAVAIL_KB");
    unsetenv("LLAMA_MOE_TEST_BUSY");

    BackendGuard backend;

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    mparams.load_mode = LLAMA_LOAD_MODE_NONE;
    mparams.use_mmap = false;
    mparams.use_extra_bufts = false;
    mparams.moe_experts_path = experts_path;
    mparams.moe_slot_bank = 4;

    ModelGuard model(llama_model_load_from_file(model_path, mparams));
    if (!model.p) {
        std::fprintf(stderr, "FAIL: llama_model_load_from_file(%s, %s)\n",
                     model_path, experts_path);
        return 1;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 64;
    cparams.n_batch = 4;
    cparams.n_ubatch = 4;
    cparams.n_threads = 2;
    cparams.n_threads_batch = 2;
    cparams.offload_kqv = false;
    cparams.op_offload = false;

    ContextGuard ctx(llama_init_from_model(model.p, cparams));
    if (!ctx.p) {
        std::fprintf(stderr, "FAIL: llama_init_from_model returned null\n");
        return 1;
    }

    const int32_t vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.p));
    CHECK(vocab == 32, "vocab=%d", (int) vocab);
    if (g_fail) { return 1; }

    // Real production decode: prompt [1, 2] then two greedy single-token steps.
    const llama_token prompt[2] = { 1, 2 };
    llama_batch batch = llama_batch_get_one(const_cast<llama_token *>(prompt), 2);
    int8_t logits_all[2] = { 1, 1 };
    batch.logits = logits_all;
    int32_t rc = llama_decode(ctx.p, batch);
    CHECK(rc == 0, "initial llama_decode rc=%d", (int) rc);
    if (g_fail) { return 1; }
    llama_token tok = 0;
    CHECK(select_greedy(ctx.p, vocab, tok), "initial greedy selection failed");
    if (g_fail) { return 1; }
    std::vector<llama_token> generated = { tok };
    const int64_t unique_after_prompt = llama_moe_total_unique(ctx.p);
    const int64_t miss_after_prompt = llama_moe_total_miss(ctx.p);
    CHECK(unique_after_prompt > 0, "unique_after_prompt=%lld", (long long) unique_after_prompt);
    CHECK(miss_after_prompt > 0, "miss_after_prompt=%lld", (long long) miss_after_prompt);
    for (int step = 0; step < 2; ++step) {
        llama_token cur = tok;
        llama_batch one = llama_batch_get_one(&cur, 1);
        int8_t one_logit[1] = { 1 };
        one.logits = one_logit;
        rc = llama_decode(ctx.p, one);
        CHECK(rc == 0, "decode step=%d rc=%d", step, (int) rc);
        if (g_fail) { return 1; }
        CHECK(select_greedy(ctx.p, vocab, tok), "greedy failed step=%d", step);
        if (g_fail) { return 1; }
        generated.push_back(tok);
    }
    CHECK(llama_moe_total_unique(ctx.p) > unique_after_prompt,
          "unique did not grow: %lld -> %lld", (long long) unique_after_prompt,
          (long long) llama_moe_total_unique(ctx.p));
    CHECK(llama_moe_total_miss(ctx.p) > miss_after_prompt,
          "miss did not grow: %lld -> %lld", (long long) miss_after_prompt,
          (long long) llama_moe_total_miss(ctx.p));
    std::printf("DECODE tokens=%d,%d,%d unique=%lld miss=%lld\n",
                (int) generated[0], (int) generated[1], (int) generated[2],
                (long long) llama_moe_total_unique(ctx.p),
                (long long) llama_moe_total_miss(ctx.p));

    // Non-paging window layout: 3 layers x 16 slots x (3 families x 32768 B).
    const size_t kInitialBytes = 4718592;
    const size_t kStepBytes = 1179648; // one layer 16 -> 4 slots
    const size_t kOneLayerBytes = 1572864;
    const int32_t kLowMb = 1000;
    const int32_t kHighMb = 2000;
    const int32_t kNeedMb = 200;
    const int32_t kCooldownMs = 500;

    Snapshot s0 = take_snapshot(ctx.p);
    std::printf("INITIAL bytes=%zu width=%d pool=%zu mapped=%zu chunks=%d gen=%llu cached=%d,%d,%d\n",
                s0.window_bytes, (int) s0.window_width, s0.pool_bytes, s0.mapped_bytes,
                (int) s0.resident_chunks, (unsigned long long) s0.generation,
                (int) s0.cached[0], (int) s0.cached[1], (int) s0.cached[2]);
    CHECK(s0.window_width == 16, "initial width=%d", (int) s0.window_width);
    CHECK(s0.window_bytes == kInitialBytes, "initial bytes=%zu expected=%zu",
          s0.window_bytes, kInitialBytes);
    CHECK(s0.pool_bytes == 0, "initial pool_bytes=%zu", s0.pool_bytes);
    CHECK(s0.mapped_bytes == 0, "initial mapped_bytes=%zu", s0.mapped_bytes);
    CHECK(s0.resident_chunks == -1, "non-paging resident_chunks=%d expected=-1",
          (int) s0.resident_chunks);
    for (int i = 0; i < 3; ++i) {
        CHECK(s0.cached[(size_t) i] >= 2, "initial layer %d cached=%d",
              i, (int) s0.cached[(size_t) i]);
    }

    // --- Zero reasons: invalid watermarks must not touch window/clocks. ---
    set_clock_ms(900);
    set_avail_kb(999L * 1024L); // avail_mb = 999 < low_mb
    int64_t rc_bad1 = step_pressure(ctx.p, 0, kHighMb, kNeedMb, kCooldownMs);
    int64_t rc_bad2 = step_pressure(ctx.p, kLowMb, kLowMb, kNeedMb, kCooldownMs);
    Snapshot s_bad = take_snapshot(ctx.p);
    log_step("invalid_low_zero", "invalid_watermark", 0, kHighMb, kNeedMb, kCooldownMs,
             900, 999, rc_bad1, s_bad);
    log_step("invalid_high_eq_low", "invalid_watermark", kLowMb, kLowMb, kNeedMb, kCooldownMs,
             900, 999, rc_bad2, s_bad);
    CHECK(rc_bad1 == 0 && rc_bad2 == 0, "invalid rc=%lld,%lld",
          (long long) rc_bad1, (long long) rc_bad2);
    CHECK(s_bad.window_bytes == kInitialBytes, "invalid changed bytes=%zu", s_bad.window_bytes);
    CHECK(s_bad.generation == s0.generation, "invalid changed gen=%llu",
          (unsigned long long) s_bad.generation);

    // --- First low-watermark release at t=1000 ms, avail=999 MB (deficit 1 MiB). ---
    set_clock_ms(1000);
    set_avail_kb(999L * 1024L);
    const int64_t rc_rel1 = step_pressure(ctx.p, kLowMb, kHighMb, kNeedMb, kCooldownMs);
    Snapshot s1 = take_snapshot(ctx.p);
    log_step("low_release_1", "positive_release", kLowMb, kHighMb, kNeedMb, kCooldownMs,
             1000, 999, rc_rel1, s1);
    CHECK(rc_rel1 == (int64_t) kStepBytes, "release1 rc=%lld expected=%zu",
          (long long) rc_rel1, kStepBytes);
    CHECK(s1.window_bytes == kInitialBytes - kStepBytes, "release1 bytes=%zu expected=%zu",
          s1.window_bytes, kInitialBytes - kStepBytes);
    CHECK(s1.pool_bytes == 0 && s1.mapped_bytes == 0,
          "release1 pool=%zu mapped=%zu", s1.pool_bytes, s1.mapped_bytes);
    CHECK(s1.resident_chunks == -1, "release1 resident_chunks=%d", (int) s1.resident_chunks);
    CHECK(s1.full_bytes == kInitialBytes, "release1 full_bytes=%zu expected=%zu",
          s1.full_bytes, kInitialBytes);
    CHECK(s1.generation == s0.generation + 1, "release1 gen=%llu expected=%llu",
          (unsigned long long) s1.generation, (unsigned long long) (s0.generation + 1));
    CHECK(count_zero_cached(s1) == 1, "release1 zero_cached=%d expected=1",
          count_zero_cached(s1));
    int64_t cached_sum_after_rel1 = 0;
    for (int i = 0; i < 3; ++i) cached_sum_after_rel1 += s1.cached[(size_t) i];
    CHECK(cached_sum_after_rel1 > 0, "release1 all layers empty");

    // --- Sustained low watermark inside cooldown: t=1001 and boundary-1 t=1499 ms. ---
    for (long long t : { 1001LL, 1499LL }) {
        set_clock_ms(t);
        set_avail_kb(999L * 1024L);
        const int64_t rc_hold = step_pressure(ctx.p, kLowMb, kHighMb, kNeedMb, kCooldownMs);
        Snapshot sh = take_snapshot(ctx.p);
        log_step(t == 1499LL ? "cooldown_hold_1499" : "cooldown_hold_1001",
                 "cooldown_hold", kLowMb, kHighMb, kNeedMb, kCooldownMs,
                 t, 999, rc_hold, sh);
        CHECK(rc_hold == 0, "cooldown t=%lld rc=%lld", t, (long long) rc_hold);
        CHECK(sh.window_bytes == s1.window_bytes, "cooldown t=%lld bytes=%zu expected=%zu",
              t, sh.window_bytes, s1.window_bytes);
        CHECK(sh.generation == s1.generation, "cooldown t=%lld gen=%llu expected=%llu",
              t, (unsigned long long) sh.generation, (unsigned long long) s1.generation);
        CHECK(sh.cached == s1.cached, "cooldown t=%lld changed cached", t);
    }

    // --- Cooldown expiry at exact boundary t=1500 ms: second release. ---
    set_clock_ms(1500);
    set_avail_kb(999L * 1024L);
    const int64_t rc_rel2 = step_pressure(ctx.p, kLowMb, kHighMb, kNeedMb, kCooldownMs);
    Snapshot s2 = take_snapshot(ctx.p);
    log_step("low_release_2_at_expiry", "positive_release", kLowMb, kHighMb, kNeedMb,
             kCooldownMs, 1500, 999, rc_rel2, s2);
    CHECK(rc_rel2 == (int64_t) kStepBytes, "release2 rc=%lld expected=%zu",
          (long long) rc_rel2, kStepBytes);
    CHECK(s2.window_bytes == kInitialBytes - 2 * kStepBytes,
          "release2 bytes=%zu expected=%zu", s2.window_bytes,
          kInitialBytes - 2 * kStepBytes);
    CHECK(s2.generation == s1.generation + 1, "release2 gen=%llu expected=%llu",
          (unsigned long long) s2.generation, (unsigned long long) (s1.generation + 1));
    CHECK(count_zero_cached(s2) == 2, "release2 zero_cached=%d expected=2",
          count_zero_cached(s2));
    CHECK(s2.full_bytes == kInitialBytes, "release2 full_bytes=%zu", s2.full_bytes);

    // --- Next cooldown holds again (t=1501). ---
    set_clock_ms(1501);
    set_avail_kb(999L * 1024L);
    const int64_t rc_hold2 = step_pressure(ctx.p, kLowMb, kHighMb, kNeedMb, kCooldownMs);
    Snapshot sh2 = take_snapshot(ctx.p);
    log_step("cooldown_hold_after_release2", "cooldown_hold", kLowMb, kHighMb, kNeedMb,
             kCooldownMs, 1501, 999, rc_hold2, sh2);
    CHECK(rc_hold2 == 0, "hold2 rc=%lld", (long long) rc_hold2);
    CHECK(sh2.window_bytes == s2.window_bytes, "hold2 bytes=%zu expected=%zu",
          sh2.window_bytes, s2.window_bytes);
    CHECK(sh2.generation == s2.generation, "hold2 gen changed");

    // --- After expiry (t=2000) only one full group remains: keep-one-full => 0. ---
    set_clock_ms(2000);
    set_avail_kb(999L * 1024L);
    const int64_t rc_keep = step_pressure(ctx.p, kLowMb, kHighMb, kNeedMb, kCooldownMs);
    Snapshot s_keep = take_snapshot(ctx.p);
    log_step("low_keep_one_full", "no_shrinkable_group_keep_one_full",
             kLowMb, kHighMb, kNeedMb, kCooldownMs, 2000, 999, rc_keep, s_keep);
    CHECK(rc_keep == 0, "keep-one-full rc=%lld", (long long) rc_keep);
    CHECK(s_keep.window_bytes == s2.window_bytes, "keep-one-full bytes=%zu expected=%zu",
          s_keep.window_bytes, s2.window_bytes);
    CHECK(s_keep.generation == s2.generation, "keep-one-full gen changed");
    CHECK(count_zero_cached(s_keep) == 2, "keep-one-full zero_cached=%d",
          count_zero_cached(s_keep));
    CHECK(s_keep.window_bytes >= kOneLayerBytes, "keep-one-full left=%zu < one layer=%zu",
          s_keep.window_bytes, kOneLayerBytes);

    // Zero-release still pushes release cooldown (t=2001 hold).
    set_clock_ms(2001);
    set_avail_kb(999L * 1024L);
    const int64_t rc_hold3 = step_pressure(ctx.p, kLowMb, kHighMb, kNeedMb, kCooldownMs);
    Snapshot sh3 = take_snapshot(ctx.p);
    log_step("cooldown_after_zero_release", "cooldown_hold_after_zero_release",
             kLowMb, kHighMb, kNeedMb, kCooldownMs, 2001, 999, rc_hold3, sh3);
    CHECK(rc_hold3 == 0, "hold3 rc=%lld", (long long) rc_hold3);
    CHECK(sh3.window_bytes == s2.window_bytes, "hold3 bytes changed");

    // --- High-watermark restore returns negative bytes and re-arms release clock. ---
    set_clock_ms(2500);
    set_avail_kb(4000L * 1024L); // >= high+need = 2200 MB
    const int64_t rc_restore = step_pressure(ctx.p, kLowMb, kHighMb, kNeedMb, kCooldownMs);
    Snapshot sr = take_snapshot(ctx.p);
    log_step("high_restore", "negative_bytes_allocated", kLowMb, kHighMb, kNeedMb,
             kCooldownMs, 2500, 4000, rc_restore, sr);
    CHECK(rc_restore == -(int64_t) (2 * kStepBytes), "restore rc=%lld expected=%lld",
          (long long) rc_restore, -(long long) (2 * kStepBytes));
    CHECK(sr.window_bytes == kInitialBytes, "restore bytes=%zu expected=%zu",
          sr.window_bytes, kInitialBytes);
    CHECK(sr.generation == s_keep.generation + 1, "restore gen=%llu expected=%llu",
          (unsigned long long) sr.generation, (unsigned long long) (s_keep.generation + 1));
    CHECK(sr.resident_chunks == -1 && sr.pool_bytes == 0 && sr.mapped_bytes == 0,
          "restore counters chunks=%d pool=%zu mapped=%zu",
          (int) sr.resident_chunks, sr.pool_bytes, sr.mapped_bytes);

    // Restore sets next_release = now + cooldown (target=0 uses cooldown_ms).
    set_clock_ms(2999);
    set_avail_kb(999L * 1024L);
    const int64_t rc_post_hold = step_pressure(ctx.p, kLowMb, kHighMb, kNeedMb, kCooldownMs);
    Snapshot sph = take_snapshot(ctx.p);
    log_step("post_restore_gap_2999", "cooldown_hold_after_restore",
             kLowMb, kHighMb, kNeedMb, kCooldownMs, 2999, 999, rc_post_hold, sph);
    CHECK(rc_post_hold == 0, "post_restore_hold rc=%lld", (long long) rc_post_hold);
    CHECK(sph.window_bytes == kInitialBytes, "post_restore_hold bytes=%zu", sph.window_bytes);

    set_clock_ms(3000);
    set_avail_kb(999L * 1024L);
    const int64_t rc_rel3 = step_pressure(ctx.p, kLowMb, kHighMb, kNeedMb, kCooldownMs);
    Snapshot s3 = take_snapshot(ctx.p);
    log_step("low_release_after_restore_at_3000", "positive_release", kLowMb, kHighMb,
             kNeedMb, kCooldownMs, 3000, 999, rc_rel3, s3);
    CHECK(rc_rel3 == (int64_t) kStepBytes, "release3 rc=%lld expected=%zu",
          (long long) rc_rel3, kStepBytes);
    CHECK(s3.window_bytes == kInitialBytes - kStepBytes,
          "release3 bytes=%zu expected=%zu", s3.window_bytes, kInitialBytes - kStepBytes);

    std::printf("MOE-PRESSURE-RELEASE %s checks=%d failures=%d\n",
                g_fail == 0 ? "PASS" : "FAIL", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
