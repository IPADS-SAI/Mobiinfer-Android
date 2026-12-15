// Production libllama regression for Issue #28 B04/B11 (C01/C17):
// decode-time cancellation via llama_set_abort_callback during a split
// microbatch, retained prefix, cleanup, and recovery continuation.
//
// Uses the T0006 production decode fixture and parameters (tiny one-layer
// qwen3moe GGUF + matching external expert pack; decode_window=0,
// lookahead_prefetch=0, io_threads=2, shared_decode=0, bank=4) and runs real
// llama_decode() against the production libllama / CPU backend.  The split
// cases set n_ubatch=1 with n_batch=4 so a two-token batch is processed as two
// real microbatches; the baseline case keeps T0006's n_ubatch=4.
//
// This test cancels a decode context after it has been initialized.  It does
// not test model-loading cancellation (T0015).
//
// Standalone build + run from repository root (no shared CMake/build edits):
//   g++ -std=c++17 -O2 -DNDEBUG -Wall -Wextra -Werror
//       -Iinclude -Iggml/include tests/test-moe-graph-recovery-abort.cpp
//       -L"$LLAMA_LIB_DIR" -Wl,-rpath,"$LLAMA_LIB_DIR"
//       -lllama -lggml -lggml-base -o "$OUT/test-moe-graph-recovery-abort"
//   LD_LIBRARY_PATH="$LLAMA_LIB_DIR" "$OUT/test-moe-graph-recovery-abort"
//       <tiny-full.gguf> <experts_dir>
//
// Fixture selection order:
//   1. argv[1] <model.gguf> argv[2] <experts_dir>
//   2. MOE_PROD_DECODE_MODEL / MOE_PROD_DECODE_EXPERTS
// Missing fixture files/directories print SKIP and return 77.  All checks are
// plain control flow, so they stay active when built with -DNDEBUG.

#include "ggml-backend.h"
#include "llama.h"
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

#ifndef _WIN32
#include <unistd.h>
extern char ** environ;
#endif

namespace {

constexpr int kSkipReturnCode = 77;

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

bool path_is_file(const std::string & path) {
    struct stat st {};
    return !path.empty() && stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

bool path_is_dir(const std::string & path) {
    struct stat st {};
    return !path.empty() && stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

std::string join_path(const std::string & dir, const char * leaf) {
    if (dir.empty()) {
        return {};
    }
    if (dir.back() == '/') {
        return dir + leaf;
    }
    return dir + "/" + leaf;
}

std::string env_path(const char * name) {
    const char * value = std::getenv(name);
    if (value != nullptr && value[0] != '\0') {
        return value;
    }
    return "";
}

bool set_env(const char * name, const char * value) {
    if (setenv(name, value, 1) != 0) {
        std::fprintf(stderr, "FAIL setenv(%s=%s): %s\n", name, value, std::strerror(errno));
        ++g_fail;
        return false;
    }
    return true;
}

void clear_moe_env() {
#ifndef _WIN32
    std::vector<std::string> names;
    for (char ** e = environ; e != nullptr && *e != nullptr; ++e) {
        const char * eq = std::strchr(*e, '=');
        if (eq == nullptr) {
            continue;
        }
        const size_t n = static_cast<size_t>(eq - *e);
        if ((n >= 10 && std::strncmp(*e, "LLAMA_MOE_", 10) == 0) ||
            (n >= 6 && std::strncmp(*e, "Q4_IO_", 6) == 0)) {
            names.emplace_back(*e, n);
        }
    }
    for (const auto & name : names) {
        unsetenv(name.c_str());
    }
#endif
}

bool configure_run_env() {
    clear_moe_env();
    bool ok = true;
    ok = set_env("LLAMA_MOE_DECODE_WINDOW", "0") && ok;
    ok = set_env("LLAMA_MOE_LOOKAHEAD_PREFETCH", "0") && ok;
    ok = set_env("LLAMA_MOE_IO_THREADS", "2") && ok;
    ok = set_env("LLAMA_MOE_SHARED_DECODE", "0") && ok;
    return ok;
}

struct BackendGuard {
    BackendGuard() {
        ggml_backend_load_all();
        llama_backend_init();
    }
    ~BackendGuard() {
        llama_backend_free();
    }
    BackendGuard(const BackendGuard &) = delete;
    BackendGuard & operator=(const BackendGuard &) = delete;
};

struct ModelGuard {
    llama_model * ptr = nullptr;
    explicit ModelGuard(llama_model * p) : ptr(p) {}
    ~ModelGuard() {
        if (ptr != nullptr) {
            llama_model_free(ptr);
        }
    }
    ModelGuard(const ModelGuard &) = delete;
    ModelGuard & operator=(const ModelGuard &) = delete;
};

struct ContextGuard {
    llama_context * ptr = nullptr;
    explicit ContextGuard(llama_context * p) : ptr(p) {}
    ~ContextGuard() {
        if (ptr != nullptr) {
            llama_free(ptr);
        }
    }
    ContextGuard(const ContextGuard &) = delete;
    ContextGuard & operator=(const ContextGuard &) = delete;
};

llama_context_params make_context_params(uint32_t n_ubatch) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 64;
    cparams.n_batch = 4;
    cparams.n_ubatch = n_ubatch;
    cparams.n_threads = 2;
    cparams.n_threads_batch = 2;
    cparams.offload_kqv = false;
    cparams.op_offload = false;
    return cparams;
}

// Abort callback state. abort_at <= 0 counts invocations without aborting.
struct AbortState {
    int64_t calls = 0;
    int64_t abort_at = -1;
    int64_t abort_true_returns = 0;
};

void reset_abort_state(AbortState & state, int64_t abort_at) {
    state.calls = 0;
    state.abort_at = abort_at;
    state.abort_true_returns = 0;
}

bool abort_callback_fn(void * data) {
    auto * state = static_cast<AbortState *>(data);
    ++state->calls;
    if (state->abort_at > 0 && state->calls >= state->abort_at) {
        ++state->abort_true_returns;
        return true;
    }
    return false;
}

bool select_greedy_token(llama_context * ctx, int32_t vocab_size, llama_token & out_token) {
    const float * logits = llama_get_logits_ith(ctx, -1);
    if (logits == nullptr) {
        std::fprintf(stderr, "FAIL: llama_get_logits_ith(ctx, -1) returned null\n");
        ++g_fail;
        return false;
    }

    llama_token best_id = 0;
    float best_val = -std::numeric_limits<float>::infinity();
    for (int32_t i = 0; i < vocab_size; ++i) {
        const float v = logits[i];
        if (!std::isfinite(v)) {
            std::fprintf(stderr, "FAIL: non-finite logit at index %d: %f\n", i, v);
            ++g_fail;
            return false;
        }
        if (i == 0 || v > best_val) {
            best_val = v;
            best_id = static_cast<llama_token>(i);
        }
    }

    out_token = best_id;
    return true;
}

struct Snapshot {
    int32_t window_width = 0;
    size_t window_bytes = 0;
    size_t pool_bytes = 0;
    size_t chunk_mapped_bytes = 0;
    int32_t resident_chunks = 0;
    uint64_t window_generation = 0;
    size_t pressure_full_bytes = 0;
    int32_t layer0_cached = 0;
    uint64_t layer0_generation = 0;
    uint64_t layer0_digest = 0;
    int64_t unique = 0;
    int64_t miss = 0;
};

Snapshot take_snapshot(const llama_context * ctx) {
    Snapshot s;
    s.window_width = llama_moe_window_width(ctx);
    s.window_bytes = llama_moe_window_bytes(ctx);
    s.pool_bytes = llama_moe_pool_bytes(ctx);
    s.chunk_mapped_bytes = llama_moe_chunk_mapped_bytes(ctx);
    s.resident_chunks = llama_moe_chunk_resident_chunks(ctx);
    s.window_generation = llama_moe_window_generation(ctx);
    s.pressure_full_bytes = llama_moe_pressure_full_bytes(ctx);
    s.layer0_cached = llama_moe_layer_cached_experts(ctx, 0);
    s.layer0_generation = llama_moe_layer_generation(ctx, 0);
    s.layer0_digest = llama_moe_layer_cache_digest(ctx, 0);
    s.unique = llama_moe_total_unique(ctx);
    s.miss = llama_moe_total_miss(ctx);
    return s;
}

void log_snapshot(const char * tag, const Snapshot & s) {
    std::printf("SNAPSHOT tag=%s width=%d window_bytes=%zu pool_bytes=%zu "
                "chunk_mapped=%zu resident_chunks=%d window_gen=%llu full_bytes=%zu "
                "layer0_cached=%d layer0_gen=%llu layer0_digest=%llu unique=%lld miss=%lld\n",
                tag, static_cast<int>(s.window_width), s.window_bytes, s.pool_bytes,
                s.chunk_mapped_bytes, static_cast<int>(s.resident_chunks),
                static_cast<unsigned long long>(s.window_generation), s.pressure_full_bytes,
                static_cast<int>(s.layer0_cached),
                static_cast<unsigned long long>(s.layer0_generation),
                static_cast<unsigned long long>(s.layer0_digest),
                static_cast<long long>(s.unique), static_cast<long long>(s.miss));
    std::fflush(stdout);
}

void check_capacity_same(const Snapshot & a, const Snapshot & b, const char * label) {
    CHECK(a.window_width == b.window_width, "%s width %d -> %d", label,
          static_cast<int>(a.window_width), static_cast<int>(b.window_width));
    CHECK(a.window_bytes == b.window_bytes, "%s window_bytes %zu -> %zu", label,
          a.window_bytes, b.window_bytes);
    CHECK(a.pool_bytes == b.pool_bytes, "%s pool_bytes %zu -> %zu", label,
          a.pool_bytes, b.pool_bytes);
    CHECK(a.chunk_mapped_bytes == b.chunk_mapped_bytes, "%s chunk_mapped %zu -> %zu", label,
          a.chunk_mapped_bytes, b.chunk_mapped_bytes);
    CHECK(a.resident_chunks == b.resident_chunks, "%s resident_chunks %d -> %d", label,
          static_cast<int>(a.resident_chunks), static_cast<int>(b.resident_chunks));
    CHECK(a.window_generation == b.window_generation, "%s window_gen %llu -> %llu", label,
          static_cast<unsigned long long>(a.window_generation),
          static_cast<unsigned long long>(b.window_generation));
    CHECK(a.pressure_full_bytes == b.pressure_full_bytes, "%s full_bytes %zu -> %zu", label,
          a.pressure_full_bytes, b.pressure_full_bytes);
}

void log_tokens(const char * tag, const std::vector<llama_token> & tokens) {
    std::printf("%s tokens:", tag);
    for (llama_token id : tokens) {
        std::printf(" %d", static_cast<int>(id));
    }
    std::printf("\n");
    std::fflush(stdout);
}

void check_tokens_equal(const char * label, const std::vector<llama_token> & got,
                        const llama_token * expected, size_t n) {
    CHECK(got.size() == n, "%s token count %zu expected %zu", label, got.size(), n);
    if (got.size() != n) {
        return;
    }
    for (size_t i = 0; i < n; ++i) {
        CHECK(got[i] == expected[i], "%s token[%zu] expected %d got %d", label, i,
              static_cast<int>(expected[i]), static_cast<int>(got[i]));
    }
}

} // namespace

int main(int argc, char ** argv) {
    if (argc != 1 && argc != 3) {
        std::fprintf(stderr,
            "usage: %s [<model.gguf> <experts_dir>]\n"
            "  or set MOE_PROD_DECODE_MODEL / MOE_PROD_DECODE_EXPERTS\n",
            argc > 0 ? argv[0] : "test-moe-graph-recovery-abort");
        return 2;
    }

    std::string model_path;
    std::string experts_path;
    if (argc == 3) {
        model_path = argv[1];
        experts_path = argv[2];
    } else {
        model_path = env_path("MOE_PROD_DECODE_MODEL");
        experts_path = env_path("MOE_PROD_DECODE_EXPERTS");
    }

    const std::string manifest_path = join_path(experts_path, "manifest.json");
    if (!path_is_file(model_path) ||
        !path_is_dir(experts_path) ||
        !path_is_file(manifest_path)) {
        std::fprintf(stderr,
            "SKIP: production MoE decode fixture not available "
            "(model='%s' file=%d, experts='%s' dir=%d, manifest=%d)\n",
            model_path.c_str(), path_is_file(model_path) ? 1 : 0,
            experts_path.c_str(), path_is_dir(experts_path) ? 1 : 0,
            path_is_file(manifest_path) ? 1 : 0);
        return kSkipReturnCode;
    }

    if (!configure_run_env()) {
        return 1;
    }

    std::printf("fixture_model=%s\n", model_path.c_str());
    std::printf("fixture_experts=%s\n", experts_path.c_str());
    std::printf("params=decode_window=0 lookahead_prefetch=0 io_threads=2 shared_decode=0 "
                "n_ctx=64 n_batch=4 baseline_ubatch=4 split_ubatch=1 n_threads=2 "
                "n_gpu_layers=0 load_mode=none use_mmap=false moe_slot_bank=4\n");

    BackendGuard backend;

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    mparams.load_mode = LLAMA_LOAD_MODE_NONE;
    mparams.use_mmap = false;
    mparams.use_extra_bufts = false;
    mparams.moe_experts_path = experts_path.c_str();
    mparams.moe_slot_bank = 4;

    ModelGuard model(llama_model_load_from_file(model_path.c_str(), mparams));
    if (model.ptr == nullptr) {
        std::fprintf(stderr, "FAIL: failed to load model from %s\n", model_path.c_str());
        return 1;
    }

    const int32_t vocab_size = llama_vocab_n_tokens(llama_model_get_vocab(model.ptr));
    CHECK(vocab_size == 32, "vocab=%d expected=32", static_cast<int>(vocab_size));
    if (g_fail != 0) {
        return 1;
    }

    constexpr size_t kExpectedCount = 5;
    const llama_token kExpectedTokens[kExpectedCount] = { 16, 31, 31, 31, 31 };

    // Baseline: exact T0006 production decode parameters (n_batch=4, n_ubatch=4).
    {
        ContextGuard ctx(llama_init_from_model(model.ptr, make_context_params(4)));
        CHECK(ctx.ptr != nullptr, "baseline context init failed");
        if (ctx.ptr == nullptr) {
            return 1;
        }
        llama_set_abort_callback(ctx.ptr, nullptr, nullptr);

        const Snapshot init = take_snapshot(ctx.ptr);
        log_snapshot("baseline_init", init);
        CHECK(init.unique == 0 && init.miss == 0, "baseline initial counters unique=%lld miss=%lld",
              static_cast<long long>(init.unique), static_cast<long long>(init.miss));
        CHECK(init.window_width == 0, "baseline window_width=%d expected=0",
              static_cast<int>(init.window_width));
        CHECK(init.pool_bytes == 0, "baseline pool_bytes=%zu expected=0", init.pool_bytes);

        llama_token prompt[2] = { 1, 2 };
        int32_t rc = llama_decode(ctx.ptr, llama_batch_get_one(prompt, 2));
        CHECK(rc == 0, "baseline prompt decode rc=%d", static_cast<int>(rc));
        if (rc != 0) {
            return 1;
        }

        std::vector<llama_token> generated;
        llama_token next_token = 0;
        if (!select_greedy_token(ctx.ptr, vocab_size, next_token)) {
            return 1;
        }
        generated.push_back(next_token);

        for (int step = 0; step < 4; ++step) {
            llama_token cur = next_token;
            rc = llama_decode(ctx.ptr, llama_batch_get_one(&cur, 1));
            CHECK(rc == 0, "baseline decode step=%d rc=%d", step, static_cast<int>(rc));
            if (rc != 0) {
                return 1;
            }
            if (!select_greedy_token(ctx.ptr, vocab_size, next_token)) {
                return 1;
            }
            generated.push_back(next_token);
        }

        log_tokens("baseline", generated);
        check_tokens_equal("baseline", generated, kExpectedTokens, kExpectedCount);
        const Snapshot fin = take_snapshot(ctx.ptr);
        log_snapshot("baseline_final", fin);
        CHECK(fin.unique == 10, "baseline final unique=%lld expected=10",
              static_cast<long long>(fin.unique));
        CHECK(fin.miss == 10, "baseline final miss=%lld expected=10",
              static_cast<long long>(fin.miss));
        CHECK(llama_memory_seq_pos_min(llama_get_memory(ctx.ptr), 0) == 0,
              "baseline seq_pos_min mismatch");
        CHECK(llama_memory_seq_pos_max(llama_get_memory(ctx.ptr), 0) == 5,
              "baseline seq_pos_max mismatch");
        if (g_fail != 0) {
            return 1;
        }
    }

    // Calibrate callback count for one freshly decoded single-token ubatch.
    int64_t calib_first_calls = 0;
    int64_t calib_second_calls = 0;
    {
        ContextGuard ctx(llama_init_from_model(model.ptr, make_context_params(1)));
        CHECK(ctx.ptr != nullptr, "calibration context init failed");
        if (ctx.ptr == nullptr) {
            return 1;
        }
        AbortState state;
        reset_abort_state(state, -1);
        llama_set_abort_callback(ctx.ptr, abort_callback_fn, &state);

        llama_token tok1 = 1;
        int32_t rc = llama_decode(ctx.ptr, llama_batch_get_one(&tok1, 1));
        CHECK(rc == 0, "calibration token1 decode rc=%d", static_cast<int>(rc));
        if (rc != 0) {
            return 1;
        }
        calib_first_calls = state.calls;
        CHECK(calib_first_calls > 0, "calibration first calls=%lld",
              static_cast<long long>(calib_first_calls));

        state.calls = 0;
        llama_token tok2 = 2;
        rc = llama_decode(ctx.ptr, llama_batch_get_one(&tok2, 1));
        CHECK(rc == 0, "calibration token2 decode rc=%d", static_cast<int>(rc));
        if (rc != 0) {
            return 1;
        }
        calib_second_calls = state.calls;
        CHECK(calib_second_calls > 0, "calibration second calls=%lld",
              static_cast<long long>(calib_second_calls));
        std::printf("CALLBACK-CALIBRATION first_token_calls=%lld second_token_calls=%lld\n",
                    static_cast<long long>(calib_first_calls),
                    static_cast<long long>(calib_second_calls));
        if (g_fail != 0) {
            return 1;
        }
    }

    // Split control: n_ubatch=1 turns prompt [1,2] into two microbatches.
    // A non-aborting callback counts per-ubatch graph node callbacks and the
    // generated tokens must match the T0006 baseline.
    {
        ContextGuard ctx(llama_init_from_model(model.ptr, make_context_params(1)));
        CHECK(ctx.ptr != nullptr, "split control context init failed");
        if (ctx.ptr == nullptr) {
            return 1;
        }
        AbortState state;
        reset_abort_state(state, -1);
        llama_set_abort_callback(ctx.ptr, abort_callback_fn, &state);

        llama_token prompt[2] = { 1, 2 };
        // Match the single-token calibration. Without an explicit output,
        // the last-layer MoE for the prefix can be pruned before cancellation.
        int8_t outputs[2] = { 1, 1 };
        llama_batch split_prompt = llama_batch_get_one(prompt, 2);
        split_prompt.logits = outputs;
        int32_t rc = llama_decode(ctx.ptr, split_prompt);
        CHECK(rc == 0, "split control prompt decode rc=%d", static_cast<int>(rc));
        if (rc != 0) {
            return 1;
        }
        const int64_t prompt_calls = state.calls;
        CHECK(prompt_calls == calib_first_calls + calib_second_calls,
              "split control prompt callbacks=%lld expected=%lld+%lld",
              static_cast<long long>(prompt_calls),
              static_cast<long long>(calib_first_calls),
              static_cast<long long>(calib_second_calls));
        std::printf("SPLIT-CONTROL prompt_callbacks=%lld\n",
                    static_cast<long long>(prompt_calls));

        std::vector<llama_token> generated;
        llama_token next_token = 0;
        if (!select_greedy_token(ctx.ptr, vocab_size, next_token)) {
            return 1;
        }
        generated.push_back(next_token);

        for (int step = 0; step < 4; ++step) {
            llama_token cur = next_token;
            const int64_t before = state.calls;
            rc = llama_decode(ctx.ptr, llama_batch_get_one(&cur, 1));
            CHECK(rc == 0, "split control decode step=%d rc=%d", step, static_cast<int>(rc));
            if (rc != 0) {
                return 1;
            }
            const int64_t delta = state.calls - before;
            CHECK(delta > 0, "split control step=%d callbacks=%lld",
                  step, static_cast<long long>(delta));
            if (!select_greedy_token(ctx.ptr, vocab_size, next_token)) {
                return 1;
            }
            generated.push_back(next_token);
        }

        log_tokens("split-control", generated);
        check_tokens_equal("split-control", generated, kExpectedTokens, kExpectedCount);
        const Snapshot fin = take_snapshot(ctx.ptr);
        log_snapshot("split_control_final", fin);
        CHECK(fin.unique > 0 && fin.miss > 0, "split control counters unique=%lld miss=%lld",
              static_cast<long long>(fin.unique), static_cast<long long>(fin.miss));
        if (g_fail != 0) {
            return 1;
        }
    }

    // Abort during the second microbatch of prompt [1,2]:
    // the first calibration-count callbacks finish ubatch 1; abort at call
    // calib_first_calls + 1 inside ubatch 2.  Verify return 2, committed
    // prefix pos 0, cleanup, negative persistence, and recovered tokens.
    {
        ContextGuard ctx(llama_init_from_model(model.ptr, make_context_params(1)));
        CHECK(ctx.ptr != nullptr, "abort context init failed");
        if (ctx.ptr == nullptr) {
            return 1;
        }
        AbortState state;
        reset_abort_state(state, calib_first_calls + 1);
        llama_set_abort_callback(ctx.ptr, abort_callback_fn, &state);

        const Snapshot init = take_snapshot(ctx.ptr);
        log_snapshot("abort_init", init);
        CHECK(init.unique == 0 && init.miss == 0, "abort initial counters unique=%lld miss=%lld",
              static_cast<long long>(init.unique), static_cast<long long>(init.miss));

        llama_memory_t mem = llama_get_memory(ctx.ptr);
        CHECK(mem != nullptr, "abort context memory is null");
        if (mem == nullptr) {
            return 1;
        }

        llama_token prompt[2] = { 1, 2 };
        // Match the single-token calibration. Without an explicit output,
        // the last-layer MoE for the prefix can be pruned before cancellation.
        int8_t outputs[2] = { 1, 1 };
        llama_batch split_prompt = llama_batch_get_one(prompt, 2);
        split_prompt.logits = outputs;
        int32_t rc = llama_decode(ctx.ptr, split_prompt);
        std::printf("ABORT-SECOND-UBATCH rc=%d callbacks=%lld abort_true=%lld "
                    "committed_min=%d committed_max=%d\n",
                    static_cast<int>(rc),
                    static_cast<long long>(state.calls),
                    static_cast<long long>(state.abort_true_returns),
                    static_cast<int>(llama_memory_seq_pos_min(mem, 0)),
                    static_cast<int>(llama_memory_seq_pos_max(mem, 0)));
        CHECK(rc == 2, "abort second ubatch rc=%d expected=2", static_cast<int>(rc));
        CHECK(state.calls == calib_first_calls + 1,
              "abort second ubatch callbacks=%lld expected=%lld",
              static_cast<long long>(state.calls),
              static_cast<long long>(calib_first_calls + 1));
        CHECK(state.abort_true_returns == 1,
              "abort second ubatch true_returns=%lld expected=1",
              static_cast<long long>(state.abort_true_returns));
        CHECK(llama_memory_seq_pos_min(mem, 0) == 0,
              "abort committed prefix min=%d expected=0",
              static_cast<int>(llama_memory_seq_pos_min(mem, 0)));
        CHECK(llama_memory_seq_pos_max(mem, 0) == 0,
              "abort committed prefix max=%d expected=0",
              static_cast<int>(llama_memory_seq_pos_max(mem, 0)));

        const Snapshot after_abort = take_snapshot(ctx.ptr);
        log_snapshot("abort_after_second_ubatch", after_abort);
        check_capacity_same(init, after_abort, "abort capacity");
        CHECK(after_abort.unique > 0 && after_abort.miss > 0,
              "abort counters did not advance unique=%lld miss=%lld",
              static_cast<long long>(after_abort.unique),
              static_cast<long long>(after_abort.miss));
        if (g_fail != 0) {
            return 1;
        }

        // Negative persistence: keep the callback armed and abort immediately
        // on the next decode; the retained prefix must stay unchanged.
        llama_token tok2 = 2;
        reset_abort_state(state, 1);
        rc = llama_decode(ctx.ptr, llama_batch_get_one(&tok2, 1));
        std::printf("ABORT-PERSIST rc=%d callbacks=%lld abort_true=%lld "
                    "committed_min=%d committed_max=%d\n",
                    static_cast<int>(rc),
                    static_cast<long long>(state.calls),
                    static_cast<long long>(state.abort_true_returns),
                    static_cast<int>(llama_memory_seq_pos_min(mem, 0)),
                    static_cast<int>(llama_memory_seq_pos_max(mem, 0)));
        CHECK(rc == 2, "abort persistence rc=%d expected=2", static_cast<int>(rc));
        CHECK(state.calls == 1, "abort persistence callbacks=%lld expected=1",
              static_cast<long long>(state.calls));
        CHECK(state.abort_true_returns == 1,
              "abort persistence true_returns=%lld expected=1",
              static_cast<long long>(state.abort_true_returns));
        CHECK(llama_memory_seq_pos_min(mem, 0) == 0,
              "abort persistence min=%d expected=0",
              static_cast<int>(llama_memory_seq_pos_min(mem, 0)));
        CHECK(llama_memory_seq_pos_max(mem, 0) == 0,
              "abort persistence max=%d expected=0",
              static_cast<int>(llama_memory_seq_pos_max(mem, 0)));

        const Snapshot after_abort2 = take_snapshot(ctx.ptr);
        log_snapshot("abort_after_persistence", after_abort2);
        check_capacity_same(init, after_abort2, "abort persistence capacity");
        if (g_fail != 0) {
            return 1;
        }

        // Disarm the callback and continue from the same retained prefix:
        // re-feed the aborted token 2 at pos 1, then greedy-decode 4 steps.
        llama_set_abort_callback(ctx.ptr, nullptr, nullptr);
        rc = llama_decode(ctx.ptr, llama_batch_get_one(&tok2, 1));
        std::printf("RECOVERY refeed_rc=%d committed_min=%d committed_max=%d\n",
                    static_cast<int>(rc),
                    static_cast<int>(llama_memory_seq_pos_min(mem, 0)),
                    static_cast<int>(llama_memory_seq_pos_max(mem, 0)));
        CHECK(rc == 0, "recovery refeed rc=%d expected=0", static_cast<int>(rc));
        if (rc != 0) {
            return 1;
        }
        CHECK(llama_memory_seq_pos_min(mem, 0) == 0,
              "recovery min=%d expected=0",
              static_cast<int>(llama_memory_seq_pos_min(mem, 0)));
        CHECK(llama_memory_seq_pos_max(mem, 0) == 1,
              "recovery max=%d expected=1",
              static_cast<int>(llama_memory_seq_pos_max(mem, 0)));

        std::vector<llama_token> recovered;
        llama_token next_token = 0;
        if (!select_greedy_token(ctx.ptr, vocab_size, next_token)) {
            return 1;
        }
        recovered.push_back(next_token);

        for (int step = 0; step < 4; ++step) {
            llama_token cur = next_token;
            rc = llama_decode(ctx.ptr, llama_batch_get_one(&cur, 1));
            CHECK(rc == 0, "recovery decode step=%d rc=%d", step, static_cast<int>(rc));
            if (rc != 0) {
                return 1;
            }
            if (!select_greedy_token(ctx.ptr, vocab_size, next_token)) {
                return 1;
            }
            recovered.push_back(next_token);
        }

        log_tokens("recovery", recovered);
        check_tokens_equal("recovery", recovered, kExpectedTokens, kExpectedCount);
        CHECK(llama_memory_seq_pos_min(mem, 0) == 0,
              "recovery final min=%d expected=0",
              static_cast<int>(llama_memory_seq_pos_min(mem, 0)));
        CHECK(llama_memory_seq_pos_max(mem, 0) == 5,
              "recovery final max=%d expected=5",
              static_cast<int>(llama_memory_seq_pos_max(mem, 0)));

        const Snapshot fin = take_snapshot(ctx.ptr);
        log_snapshot("recovery_final", fin);
        check_capacity_same(init, fin, "recovery capacity");
        CHECK(fin.unique > after_abort2.unique,
              "recovery unique did not grow after abort: %lld -> %lld",
              static_cast<long long>(after_abort2.unique),
              static_cast<long long>(fin.unique));
        CHECK(fin.miss > after_abort2.miss,
              "recovery miss did not grow after abort: %lld -> %lld",
              static_cast<long long>(after_abort2.miss),
              static_cast<long long>(fin.miss));
        if (g_fail != 0) {
            return 1;
        }
    }

    // Negative case: abort on the very first node of the first microbatch.
    // No prefix is committed; clearing the callback and retrying the full
    // prompt from empty memory must recover the normal token sequence.
    {
        ContextGuard ctx(llama_init_from_model(model.ptr, make_context_params(1)));
        CHECK(ctx.ptr != nullptr, "first-ubatch abort context init failed");
        if (ctx.ptr == nullptr) {
            return 1;
        }
        AbortState state;
        reset_abort_state(state, 1);
        llama_set_abort_callback(ctx.ptr, abort_callback_fn, &state);

        const Snapshot init = take_snapshot(ctx.ptr);
        log_snapshot("abort_first_init", init);

        llama_memory_t mem = llama_get_memory(ctx.ptr);
        CHECK(mem != nullptr, "first-ubatch abort memory is null");
        if (mem == nullptr) {
            return 1;
        }

        llama_token prompt[2] = { 1, 2 };
        int32_t rc = llama_decode(ctx.ptr, llama_batch_get_one(prompt, 2));
        std::printf("ABORT-FIRST-UBATCH rc=%d callbacks=%lld abort_true=%lld "
                    "committed_min=%d committed_max=%d\n",
                    static_cast<int>(rc),
                    static_cast<long long>(state.calls),
                    static_cast<long long>(state.abort_true_returns),
                    static_cast<int>(llama_memory_seq_pos_min(mem, 0)),
                    static_cast<int>(llama_memory_seq_pos_max(mem, 0)));
        CHECK(rc == 2, "abort first ubatch rc=%d expected=2", static_cast<int>(rc));
        CHECK(state.calls == 1, "abort first ubatch callbacks=%lld expected=1",
              static_cast<long long>(state.calls));
        CHECK(state.abort_true_returns == 1,
              "abort first ubatch true_returns=%lld expected=1",
              static_cast<long long>(state.abort_true_returns));
        CHECK(llama_memory_seq_pos_min(mem, 0) == -1,
              "abort first ubatch min=%d expected=-1",
              static_cast<int>(llama_memory_seq_pos_min(mem, 0)));
        CHECK(llama_memory_seq_pos_max(mem, 0) == -1,
              "abort first ubatch max=%d expected=-1",
              static_cast<int>(llama_memory_seq_pos_max(mem, 0)));

        const Snapshot after_abort = take_snapshot(ctx.ptr);
        log_snapshot("abort_first_after", after_abort);
        check_capacity_same(init, after_abort, "first abort capacity");
        if (g_fail != 0) {
            return 1;
        }

        llama_set_abort_callback(ctx.ptr, nullptr, nullptr);
        rc = llama_decode(ctx.ptr, llama_batch_get_one(prompt, 2));
        CHECK(rc == 0, "first-ubatch full retry rc=%d expected=0", static_cast<int>(rc));
        if (rc != 0) {
            return 1;
        }
        CHECK(llama_memory_seq_pos_min(mem, 0) == 0,
              "first-ubatch retry min=%d expected=0",
              static_cast<int>(llama_memory_seq_pos_min(mem, 0)));
        CHECK(llama_memory_seq_pos_max(mem, 0) == 1,
              "first-ubatch retry max=%d expected=1",
              static_cast<int>(llama_memory_seq_pos_max(mem, 0)));

        std::vector<llama_token> retried;
        llama_token next_token = 0;
        if (!select_greedy_token(ctx.ptr, vocab_size, next_token)) {
            return 1;
        }
        retried.push_back(next_token);
        for (int step = 0; step < 4; ++step) {
            llama_token cur = next_token;
            rc = llama_decode(ctx.ptr, llama_batch_get_one(&cur, 1));
            CHECK(rc == 0, "first-ubatch retry step=%d rc=%d", step, static_cast<int>(rc));
            if (rc != 0) {
                return 1;
            }
            if (!select_greedy_token(ctx.ptr, vocab_size, next_token)) {
                return 1;
            }
            retried.push_back(next_token);
        }

        log_tokens("first_ubatch_retry", retried);
        check_tokens_equal("first_ubatch_retry", retried, kExpectedTokens, kExpectedCount);
        CHECK(llama_memory_seq_pos_min(mem, 0) == 0,
              "first-ubatch retry final min=%d expected=0",
              static_cast<int>(llama_memory_seq_pos_min(mem, 0)));
        CHECK(llama_memory_seq_pos_max(mem, 0) == 5,
              "first-ubatch retry final max=%d expected=5",
              static_cast<int>(llama_memory_seq_pos_max(mem, 0)));

        const Snapshot fin = take_snapshot(ctx.ptr);
        log_snapshot("abort_first_retry_final", fin);
        check_capacity_same(init, fin, "first abort retry capacity");
        CHECK(fin.unique > 0 && fin.miss > 0,
              "first-ubatch retry counters unique=%lld miss=%lld",
              static_cast<long long>(fin.unique), static_cast<long long>(fin.miss));
        if (g_fail != 0) {
            return 1;
        }
    }

    if (g_fail != 0) {
        std::fprintf(stderr, "RESULT: FAIL checks=%d failures=%d\n", g_checks, g_fail);
        return 1;
    }
    std::printf("RESULT: PASS checks=%d\n", g_checks);
    return 0;
}
