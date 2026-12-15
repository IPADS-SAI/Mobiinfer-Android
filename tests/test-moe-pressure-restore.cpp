// Host regression test: Issue #28 B10 high-watermark duration and restore
// timing for the non-paging slab-fallback pressure path.  It loads a tiny
// qwen35moe GGUF plus matching external expert pack, performs a real CPU
// llama_decode, shrinks the dynamic per-layer window via
// llama_moe_pressure_step(), then drives brief and sustained high-watermark
// phases with the injected test clock and injected MemAvailable.
//
// The T0031 qwen3moe fixture only exercises static windows
// (llama_model::moe_dynamic_window() is false), so this test expects a
// qwen35moe dynamic-window fixture produced with the same gguf-py /
// tools/moe/experts.py pairing format.
//
// Standalone build/run from repository root (no shared CMake/build edits):
//   g++ -std=c++17 -O2 -DNDEBUG -Wall -Wextra -Werror
//       -Iinclude -Iggml/include tests/test-moe-pressure-restore.cpp
//       -L$LLAMA_LIB_DIR -Wl,-rpath,$LLAMA_LIB_DIR
//       -lllama -lggml -lggml-base -o $OUT/test-moe-pressure-restore
//   LD_LIBRARY_PATH=$LLAMA_LIB_DIR
//       $OUT/test-moe-pressure-restore <qwen35moe.gguf> <experts_dir>
//
// The test sets the non-paging dynamic-window configuration internally,
// including LLAMA_MOE_SLAB_RESTORE_DELAY_MS=300.  Missing fixture => SKIP
// (exit 77).  All checks are plain control flow, so they remain active with
// -DNDEBUG.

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
              int32_t restore_delay_ms, long long now_ms, long avail_mb,
              int64_t rc, const Snapshot & s) {
    std::printf("PRESSURE-STEP tag=%s low_mb=%d high_mb=%d need_mb=%d "
                "cooldown_ms=%d restore_delay_ms=%d now_ms=%lld avail_mb=%ld "
                "rc=%lld window_width=%d window_bytes=%zu pool_bytes=%zu "
                "mapped_bytes=%zu resident_chunks=%d full_bytes=%zu "
                "generation=%llu cached=%d,%d,%d reason=%s\n",
                tag, (int) low, (int) high, (int) need, (int) cooldown,
                (int) restore_delay_ms, now_ms, avail_mb, (long long) rc,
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
                     argc > 0 ? argv[0] : "test-moe-pressure-restore");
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

    // Pin the exact non-paging dynamic-window slab-fallback path under test.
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
    set_env("LLAMA_MOE_SLAB_RESTORE_DELAY_MS", "300");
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
    unsetenv("LLAMA_MOE_TEST_FAIL_ARENA_RESIZE");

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

    // Real production decode baseline: prompt [1, 2] then two greedy steps.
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
    CHECK(unique_after_prompt > 0, "unique_after_prompt=%lld",
          (long long) unique_after_prompt);
    CHECK(miss_after_prompt > 0, "miss_after_prompt=%lld",
          (long long) miss_after_prompt);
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

    // 3 layers x 16 slots x 98,304 B per slot; fallback width 4.
    const size_t kInitialBytes = 4718592;
    const size_t kStepBytes = 1179648; // one layer 16 -> 4 slots
    const int32_t kLowMb = 1000;
    const int32_t kHighMb = 2000;
    const int32_t kNeedMb = 200;
    const int32_t kCooldownMs = 500;
    const int32_t kRestoreDelayMs = 300;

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

    // Negative watermark inputs: must return 0 without touching window/clocks.
    set_clock_ms(900);
    set_avail_kb(999L * 1024L);
    const int64_t rc_bad1 = step_pressure(ctx.p, 0, kHighMb, kNeedMb, kCooldownMs);
    const int64_t rc_bad2 = step_pressure(ctx.p, kLowMb, kLowMb, kNeedMb, kCooldownMs);
    Snapshot s_bad = take_snapshot(ctx.p);
    log_step("invalid_low_zero", "invalid_watermark", 0, kHighMb, kNeedMb, kCooldownMs,
             kRestoreDelayMs, 900, 999, rc_bad1, s_bad);
    log_step("invalid_high_eq_low", "invalid_watermark", kLowMb, kLowMb, kNeedMb,
             kCooldownMs, kRestoreDelayMs, 900, 999, rc_bad2, s_bad);
    CHECK(rc_bad1 == 0 && rc_bad2 == 0, "invalid rc=%lld,%lld",
          (long long) rc_bad1, (long long) rc_bad2);
    CHECK(s_bad.window_bytes == kInitialBytes, "invalid changed bytes=%zu", s_bad.window_bytes);
    CHECK(s_bad.generation == s0.generation, "invalid changed gen=%llu",
          (unsigned long long) s_bad.generation);

    // Shrink once at t=1000 ms: one full layer goes 16 -> 4 slots.
    set_clock_ms(1000);
    set_avail_kb(999L * 1024L);
    const int64_t rc_rel1 = step_pressure(ctx.p, kLowMb, kHighMb, kNeedMb, kCooldownMs);
    Snapshot s1 = take_snapshot(ctx.p);
    log_step("low_release_1", "positive_release", kLowMb, kHighMb, kNeedMb, kCooldownMs,
             kRestoreDelayMs, 1000, 999, rc_rel1, s1);
    CHECK(rc_rel1 == (int64_t) kStepBytes, "release1 rc=%lld expected=%zu",
          (long long) rc_rel1, kStepBytes);
    CHECK(s1.window_bytes == kInitialBytes - kStepBytes, "release1 bytes=%zu expected=%zu",
          s1.window_bytes, kInitialBytes - kStepBytes);
    CHECK(s1.full_bytes == kInitialBytes, "release1 full_bytes=%zu expected=%zu",
          s1.full_bytes, kInitialBytes);
    CHECK(s1.generation == s0.generation + 1, "release1 gen=%llu expected=%llu",
          (unsigned long long) s1.generation, (unsigned long long) (s0.generation + 1));
    CHECK(count_zero_cached(s1) == 1, "release1 zero_cached=%d expected=1",
          count_zero_cached(s1));
    CHECK(s1.pool_bytes == 0 && s1.mapped_bytes == 0 && s1.resident_chunks == -1,
          "release1 non-paging counters pool=%zu mapped=%zu chunks=%d",
          s1.pool_bytes, s1.mapped_bytes, (int) s1.resident_chunks);

    // Sustained high watermark across release cooldown (ends t=1500) and then
    // restore delay (300 ms): first restore must occur at t=1800, not 1500.
    for (long long t : { 1001LL, 1499LL, 1500LL, 1799LL }) {
        set_clock_ms(t);
        set_avail_kb(4000L * 1024L);
        const int64_t rc_hold = step_pressure(ctx.p, kLowMb, kHighMb, kNeedMb, kCooldownMs);
        Snapshot sh = take_snapshot(ctx.p);
        const char * tag = t == 1499LL ? "sustained_high_1499" :
                           t == 1500LL ? "sustained_high_at_release_expiry_1500" :
                           t == 1799LL ? "sustained_high_delay_pre_1799" :
                                         "sustained_high_in_cooldown_1001";
        const char * reason = t < 1500LL ? "release_cooldown_hold" :
                              t < 1800LL ? "restore_delay_hold" : "hold";
        log_step(tag, reason, kLowMb, kHighMb, kNeedMb, kCooldownMs,
                 kRestoreDelayMs, t, 4000, rc_hold, sh);
        CHECK(rc_hold == 0, "sustained high t=%lld rc=%lld", t, (long long) rc_hold);
        CHECK(sh.window_bytes == s1.window_bytes, "sustained high t=%lld bytes=%zu expected=%zu",
              t, sh.window_bytes, s1.window_bytes);
        CHECK(sh.generation == s1.generation, "sustained high t=%lld gen=%llu expected=%llu",
              t, (unsigned long long) sh.generation, (unsigned long long) s1.generation);
        CHECK(sh.cached == s1.cached, "sustained high t=%lld changed cached", t);
    }

    set_clock_ms(1800);
    set_avail_kb(4000L * 1024L);
    const int64_t rc_restore1 = step_pressure(ctx.p, kLowMb, kHighMb, kNeedMb, kCooldownMs);
    Snapshot sr1 = take_snapshot(ctx.p);
    log_step("sustained_high_first_restore_1800", "negative_bytes_allocated",
             kLowMb, kHighMb, kNeedMb, kCooldownMs, kRestoreDelayMs,
             1800, 4000, rc_restore1, sr1);
    CHECK(rc_restore1 == -(int64_t) kStepBytes, "restore1 rc=%lld expected=%lld",
          (long long) rc_restore1, -(long long) kStepBytes);
    CHECK(sr1.window_bytes == kInitialBytes, "restore1 bytes=%zu expected=%zu",
          sr1.window_bytes, kInitialBytes);
    const size_t grow1 = sr1.window_bytes - s1.window_bytes;
    CHECK(grow1 == (size_t) -rc_restore1, "restore1 grow=%zu neg_rc=%lld",
          grow1, (long long) -rc_restore1);
    CHECK(sr1.generation == s1.generation + 1, "restore1 gen=%llu expected=%llu",
          (unsigned long long) sr1.generation, (unsigned long long) (s1.generation + 1));
    CHECK(sr1.resident_chunks == -1 && sr1.pool_bytes == 0 && sr1.mapped_bytes == 0,
          "restore1 non-paging counters chunks=%d pool=%zu mapped=%zu",
          (int) sr1.resident_chunks, sr1.pool_bytes, sr1.mapped_bytes);
    std::printf("RESTORE-RESULT case=sustained1 first_ms=1800 release_ms=1000 "
                "cooldown_ms=%d delay_ms=%d rc=%lld grow=%zu window_bytes=%zu "
                "generation=%llu\n",
                (int) kCooldownMs, (int) kRestoreDelayMs, (long long) rc_restore1,
                grow1, sr1.window_bytes, (unsigned long long) sr1.generation);

    // Restore also arms release cooldown (next_release = 1800 + 500 = 2300).
    set_clock_ms(2299);
    set_avail_kb(999L * 1024L);
    const int64_t rc_post_gap = step_pressure(ctx.p, kLowMb, kHighMb, kNeedMb, kCooldownMs);
    Snapshot spg = take_snapshot(ctx.p);
    log_step("post_restore_release_gap_2299", "cooldown_hold_after_restore",
             kLowMb, kHighMb, kNeedMb, kCooldownMs, kRestoreDelayMs,
             2299, 999, rc_post_gap, spg);
    CHECK(rc_post_gap == 0, "post-restore gap rc=%lld", (long long) rc_post_gap);
    CHECK(spg.window_bytes == sr1.window_bytes && spg.generation == sr1.generation,
          "post-restore gap changed window");

    set_clock_ms(2300);
    set_avail_kb(999L * 1024L);
    const int64_t rc_rel2 = step_pressure(ctx.p, kLowMb, kHighMb, kNeedMb, kCooldownMs);
    Snapshot s2 = take_snapshot(ctx.p);
    log_step("low_release_2_at_2300", "positive_release", kLowMb, kHighMb, kNeedMb,
             kCooldownMs, kRestoreDelayMs, 2300, 999, rc_rel2, s2);
    CHECK(rc_rel2 == (int64_t) kStepBytes, "release2 rc=%lld expected=%zu",
          (long long) rc_rel2, kStepBytes);
    CHECK(s2.window_bytes == kInitialBytes - kStepBytes, "release2 bytes=%zu expected=%zu",
          s2.window_bytes, kInitialBytes - kStepBytes);
    CHECK(s2.generation == sr1.generation + 1, "release2 gen=%llu expected=%llu",
          (unsigned long long) s2.generation, (unsigned long long) (sr1.generation + 1));
    CHECK(count_zero_cached(s2) == 1, "release2 zero_cached=%d expected=1",
          count_zero_cached(s2));

    // Brief high watermark: gate opens at release expiry t=2800, restore delay
    // would fire at t=3100 if high watermark persisted.  It drops to the
    // hysteresis band at t=2900 and rises again at t=3100. No restore may
    // happen.  Low pressure at t=3200 then shrinks a second layer and resets
    // the restore settle timer.
    for (long long t : { 2400LL, 2799LL, 2800LL, 2899LL, 2900LL, 3100LL, 3101LL }) {
        set_clock_ms(t);
        const bool high = t <= 2899LL || t >= 3100LL;
        const long avail_mb = high ? 4000L : 1500L;
        set_avail_kb(avail_mb * 1024L);
        const int64_t rc_brief = step_pressure(ctx.p, kLowMb, kHighMb, kNeedMb, kCooldownMs);
        Snapshot sb = take_snapshot(ctx.p);
        const char * tag = t == 2799LL ? "brief_high_2799" :
                           t == 2800LL ? "brief_high_release_expiry_2800" :
                           t == 2899LL ? "brief_high_delay_pre_2899" :
                           t == 2900LL ? "brief_high_drop_hysteresis_2900" :
                           t == 3100LL ? "brief_high_would_be_deadline_3100" :
                           t == 3101LL ? "brief_high_after_deadline_3101" :
                                         "brief_high_in_cooldown_2400";
        const char * reason = !high ? "hysteresis_hold" :
                              t < 2800LL ? "release_cooldown_hold" : "restore_delay_hold";
        log_step(tag, reason, kLowMb, kHighMb, kNeedMb, kCooldownMs,
                 kRestoreDelayMs, t, avail_mb, rc_brief, sb);
        CHECK(rc_brief == 0, "brief high t=%lld rc=%lld", t, (long long) rc_brief);
        CHECK(sb.window_bytes == s2.window_bytes, "brief high t=%lld bytes=%zu expected=%zu",
              t, sb.window_bytes, s2.window_bytes);
        CHECK(sb.generation == s2.generation, "brief high t=%lld gen=%llu expected=%llu",
              t, (unsigned long long) sb.generation, (unsigned long long) s2.generation);
    }

    set_clock_ms(3200);
    set_avail_kb(999L * 1024L);
    const int64_t rc_rel3 = step_pressure(ctx.p, kLowMb, kHighMb, kNeedMb, kCooldownMs);
    Snapshot s3 = take_snapshot(ctx.p);
    log_step("low_release_3_after_brief_high_3200", "positive_release",
             kLowMb, kHighMb, kNeedMb, kCooldownMs, kRestoreDelayMs,
             3200, 999, rc_rel3, s3);
    CHECK(rc_rel3 == (int64_t) kStepBytes, "release3 rc=%lld expected=%zu",
          (long long) rc_rel3, kStepBytes);
    CHECK(s3.window_bytes == kInitialBytes - 2 * kStepBytes,
          "release3 bytes=%zu expected=%zu", s3.window_bytes,
          kInitialBytes - 2 * kStepBytes);
    CHECK(s3.generation == s2.generation + 1, "release3 gen=%llu expected=%llu",
          (unsigned long long) s3.generation, (unsigned long long) (s2.generation + 1));
    CHECK(count_zero_cached(s3) == 2, "release3 zero_cached=%d expected=2",
          count_zero_cached(s3));

    // Sustained high after second shrink: release cooldown ends t=3700,
    // restore delay ends t=4000; first restore is at t=4000 with -2 layers.
    for (long long t : { 3300LL, 3699LL, 3700LL, 3999LL }) {
        set_clock_ms(t);
        set_avail_kb(4000L * 1024L);
        const int64_t rc_sus2 = step_pressure(ctx.p, kLowMb, kHighMb, kNeedMb, kCooldownMs);
        Snapshot sh = take_snapshot(ctx.p);
        const char * tag = t == 3699LL ? "sustained2_high_3699" :
                           t == 3700LL ? "sustained2_high_at_release_expiry_3700" :
                           t == 3999LL ? "sustained2_high_delay_pre_3999" :
                                         "sustained2_high_in_cooldown_3300";
        const char * reason = t < 3700LL ? "release_cooldown_hold" : "restore_delay_hold";
        log_step(tag, reason, kLowMb, kHighMb, kNeedMb, kCooldownMs,
                 kRestoreDelayMs, t, 4000, rc_sus2, sh);
        CHECK(rc_sus2 == 0, "sustained2 high t=%lld rc=%lld", t, (long long) rc_sus2);
        CHECK(sh.window_bytes == s3.window_bytes && sh.generation == s3.generation,
              "sustained2 high t=%lld changed window", t);
    }

    set_clock_ms(4000);
    set_avail_kb(4000L * 1024L);
    const int64_t rc_restore2 = step_pressure(ctx.p, kLowMb, kHighMb, kNeedMb, kCooldownMs);
    Snapshot sr2 = take_snapshot(ctx.p);
    log_step("sustained2_high_first_restore_4000", "negative_bytes_allocated",
             kLowMb, kHighMb, kNeedMb, kCooldownMs, kRestoreDelayMs,
             4000, 4000, rc_restore2, sr2);
    const size_t kRestore2Bytes = 2 * kStepBytes;
    CHECK(rc_restore2 == -(int64_t) kRestore2Bytes, "restore2 rc=%lld expected=%lld",
          (long long) rc_restore2, -(long long) kRestore2Bytes);
    CHECK(sr2.window_bytes == kInitialBytes, "restore2 bytes=%zu expected=%zu",
          sr2.window_bytes, kInitialBytes);
    const size_t grow2 = sr2.window_bytes - s3.window_bytes;
    CHECK(grow2 == (size_t) -rc_restore2, "restore2 grow=%zu neg_rc=%lld",
          grow2, (long long) -rc_restore2);
    CHECK(sr2.generation == s3.generation + 1, "restore2 gen=%llu expected=%llu",
          (unsigned long long) sr2.generation, (unsigned long long) (s3.generation + 1));
    std::printf("RESTORE-RESULT case=sustained2 first_ms=4000 release_ms=3200 "
                "cooldown_ms=%d delay_ms=%d rc=%lld grow=%zu window_bytes=%zu "
                "generation=%llu\n",
                (int) kCooldownMs, (int) kRestoreDelayMs, (long long) rc_restore2,
                grow2, sr2.window_bytes, (unsigned long long) sr2.generation);

    // Restore arms release cooldown (next_release = 4000 + 500 = 4500).
    set_clock_ms(4499);
    set_avail_kb(999L * 1024L);
    const int64_t rc_gap2 = step_pressure(ctx.p, kLowMb, kHighMb, kNeedMb, kCooldownMs);
    Snapshot sg2 = take_snapshot(ctx.p);
    log_step("post_restore2_release_gap_4499", "cooldown_hold_after_restore",
             kLowMb, kHighMb, kNeedMb, kCooldownMs, kRestoreDelayMs,
             4499, 999, rc_gap2, sg2);
    CHECK(rc_gap2 == 0, "post-restore2 gap rc=%lld", (long long) rc_gap2);
    CHECK(sg2.window_bytes == sr2.window_bytes && sg2.generation == sr2.generation,
          "post-restore2 gap changed window");

    set_clock_ms(4500);
    set_avail_kb(999L * 1024L);
    const int64_t rc_rel4 = step_pressure(ctx.p, kLowMb, kHighMb, kNeedMb, kCooldownMs);
    Snapshot s4 = take_snapshot(ctx.p);
    log_step("low_release_4_at_4500", "positive_release", kLowMb, kHighMb, kNeedMb,
             kCooldownMs, kRestoreDelayMs, 4500, 999, rc_rel4, s4);
    CHECK(rc_rel4 == (int64_t) kStepBytes, "release4 rc=%lld expected=%zu",
          (long long) rc_rel4, kStepBytes);
    CHECK(s4.window_bytes == kInitialBytes - kStepBytes, "release4 bytes=%zu expected=%zu",
          s4.window_bytes, kInitialBytes - kStepBytes);
    CHECK(s4.generation == sr2.generation + 1, "release4 gen=%llu expected=%llu",
          (unsigned long long) s4.generation, (unsigned long long) (sr2.generation + 1));

    // Fault case: restore hit injected resize allocation failure at t=5300.
    // Must return 0 and keep the shrunken window; clearing the fault lets the
    // retained high-water settling clock retry at t=5301.
    for (long long t : { 4600LL, 5000LL, 5299LL }) {
        set_clock_ms(t);
        set_avail_kb(4000L * 1024L);
        const int64_t rc_pre = step_pressure(ctx.p, kLowMb, kHighMb, kNeedMb, kCooldownMs);
        Snapshot spp = take_snapshot(ctx.p);
        const char * tag = t == 5000LL ? "fault_high_release_expiry_5000" :
                           t == 5299LL ? "fault_high_delay_pre_5299" :
                                         "fault_high_in_cooldown_4600";
        const char * reason = t < 5000LL ? "release_cooldown_hold" : "restore_delay_hold";
        log_step(tag, reason, kLowMb, kHighMb, kNeedMb, kCooldownMs,
                 kRestoreDelayMs, t, 4000, rc_pre, spp);
        CHECK(rc_pre == 0, "fault pre-restore t=%lld rc=%lld", t, (long long) rc_pre);
        CHECK(spp.window_bytes == s4.window_bytes && spp.generation == s4.generation,
              "fault pre-restore t=%lld changed window", t);
    }

    set_clock_ms(5300);
    set_avail_kb(4000L * 1024L);
    set_env("LLAMA_MOE_TEST_FAIL_ARENA_RESIZE", "1");
    const int64_t rc_restore_fail = step_pressure(ctx.p, kLowMb, kHighMb, kNeedMb, kCooldownMs);
    Snapshot srf = take_snapshot(ctx.p);
    unsetenv("LLAMA_MOE_TEST_FAIL_ARENA_RESIZE");
    log_step("restore_failure_injected_5300", "restore_failure_keeps_window",
             kLowMb, kHighMb, kNeedMb, kCooldownMs, kRestoreDelayMs,
             5300, 4000, rc_restore_fail, srf);
    CHECK(rc_restore_fail == 0, "restore failure rc=%lld", (long long) rc_restore_fail);
    CHECK(srf.window_bytes == s4.window_bytes, "restore failure bytes=%zu expected=%zu",
          srf.window_bytes, s4.window_bytes);
    CHECK(srf.generation == s4.generation, "restore failure gen=%llu expected=%llu",
          (unsigned long long) srf.generation, (unsigned long long) s4.generation);

    set_clock_ms(5301);
    set_avail_kb(4000L * 1024L);
    const int64_t rc_restore_retry = step_pressure(ctx.p, kLowMb, kHighMb, kNeedMb, kCooldownMs);
    Snapshot srr = take_snapshot(ctx.p);
    log_step("restore_retry_after_failure_5301", "negative_bytes_allocated",
             kLowMb, kHighMb, kNeedMb, kCooldownMs, kRestoreDelayMs,
             5301, 4000, rc_restore_retry, srr);
    CHECK(rc_restore_retry == -(int64_t) kStepBytes,
          "restore retry rc=%lld expected=%lld",
          (long long) rc_restore_retry, -(long long) kStepBytes);
    CHECK(srr.window_bytes == kInitialBytes, "restore retry bytes=%zu expected=%zu",
          srr.window_bytes, kInitialBytes);
    const size_t grow_retry = srr.window_bytes - s4.window_bytes;
    CHECK(grow_retry == (size_t) -rc_restore_retry, "restore retry grow=%zu neg_rc=%lld",
          grow_retry, (long long) -rc_restore_retry);
    CHECK(srr.generation == s4.generation + 1, "restore retry gen=%llu expected=%llu",
          (unsigned long long) srr.generation, (unsigned long long) (s4.generation + 1));
    std::printf("RESTORE-RESULT case=fault_retry first_ms=5301 fail_ms=5300 "
                "release_ms=4500 cooldown_ms=%d delay_ms=%d rc=%lld grow=%zu "
                "window_bytes=%zu generation=%llu\n",
                (int) kCooldownMs, (int) kRestoreDelayMs,
                (long long) rc_restore_retry, grow_retry, srr.window_bytes,
                (unsigned long long) srr.generation);

    // Real production decode after the full window is restored: confirms the
    // restored dynamic arena remains usable end-to-end.
    const int64_t unique_before_final = llama_moe_total_unique(ctx.p);
    const int64_t miss_before_final = llama_moe_total_miss(ctx.p);
    llama_batch final_batch = llama_batch_get_one(const_cast<llama_token *>(prompt), 2);
    int8_t final_logits[2] = { 1, 1 };
    final_batch.logits = final_logits;
    rc = llama_decode(ctx.p, final_batch);
    CHECK(rc == 0, "post-restore decode rc=%d", (int) rc);
    if (g_fail) { return 1; }
    llama_token final_tok = 0;
    CHECK(select_greedy(ctx.p, vocab, final_tok), "post-restore greedy selection failed");
    if (g_fail) { return 1; }
    const int64_t unique_after_final = llama_moe_total_unique(ctx.p);
    const int64_t miss_after_final = llama_moe_total_miss(ctx.p);
    CHECK(unique_after_final > unique_before_final,
          "post-restore unique did not grow: %lld -> %lld",
          (long long) unique_before_final, (long long) unique_after_final);
    CHECK(miss_after_final >= miss_before_final,
          "post-restore miss decreased: %lld -> %lld",
          (long long) miss_before_final, (long long) miss_after_final);
    std::printf("DECODE-RESTORE rc=%d token=%d unique=%lld miss=%lld "
                "window_bytes=%zu generation=%llu\n",
                (int) rc, (int) final_tok,
                (long long) unique_after_final, (long long) miss_after_final,
                llama_moe_window_bytes(ctx.p),
                (unsigned long long) llama_moe_window_generation(ctx.p));

    std::printf("MOE-PRESSURE-RESTORE %s checks=%d failures=%d\n",
                g_fail == 0 ? "PASS" : "FAIL", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
