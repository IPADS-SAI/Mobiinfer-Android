// Production-interface regression tests for MoE per-layer decode-window resize
// boundaries (Issue #28 / B09, C05/C07/C08).
//
// Standalone build + run against the existing production libllama (no build-file edits):
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror
//       -I <release>/include tests/test-moe-resize-widths.cpp
//       -L <release>/lib -Wl,-rpath,<release>/lib
//       -lllama -lggml -lggml-base -o test-moe-resize-widths
//   LD_LIBRARY_PATH=<release>/lib ./test-moe-resize-widths <model.gguf> <experts_dir>
//
// The same executable is intended to be run with:
//   * the matching qwen3moe T0031 fixture (static window path; dynamic resize
//     is structurally unsupported and must be rejected with state preserved);
//   * the two-layer all-local qwen35moe fixture generated with gguf-py +
//     tools/moe/experts.py (dynamic window path; exercises real per-layer
//     resize, clamping, shared-pool fallback, and both failure-recovery paths).
// Registry checks are explicit (never NDEBUG-gated).

#include "ggml-backend.h"
#include "llama.h"
#include "../src/llama-ext.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "test-moe-resize-common.h"

namespace {
using namespace resize_test;

static int g_failures = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __func__, __LINE__, #cond); \
        ++g_failures; \
    } \
} while (0)

static void check_unsupported_metadata(const llama_context * ctx, int32_t layers) {
    CHECK(llama_moe_chunk_resident_chunks(ctx) == -1);
    CHECK(llama_moe_chunk_mapped_bytes(ctx) == llama_moe_chunk_paging_mapped_bytes(ctx));
    CHECK(llama_moe_pool_bytes(ctx) == 0);
    CHECK(llama_moe_pressure_full_bytes(ctx) == 0);
    CHECK(llama_moe_window_generation(ctx) == 0);
    CHECK(llama_moe_window_width(ctx) == 4);
    CHECK(llama_moe_window_bytes(ctx) == 0);
    for (int32_t il = 0; il < layers; ++il) {
        CHECK(llama_moe_layer_generation(ctx, il) == 0);
    }
}

// The static qwen3moe fixture has no dynamic arena; its sentinel metadata
// and failed resize requests must leave the existing decode path usable.
// Every request must return -1, preserve width/generation/bytes, and leave the
// next decode functional on the existing static/shared-bank window path.
static void run_static_rejection(const char * model_path, const char * experts_dir) {
    setup_env(4, 0);
    Fixture f = load_fixture(model_path, experts_dir);
    CHECK(f.ok());
    if (!f.ok()) return;
    std::printf("MODEL arch=%s layers=%d n_expert=%d n_used=%d dynamic_path=0\n",
                f.arch.c_str(), f.layers, f.n_expert, f.n_used);
    CHECK(f.layers == 1);
    CHECK(f.n_expert == 4);
    CHECK(f.n_used == 2);
    check_unsupported_metadata(f.ctx.get(), f.layers);

    const llama_token prompt[2] = {1, 2};
    const DecodeObs d0 = decode_tokens(f.ctx.get(), prompt, 2);
    log_decode("static_prompt", d0, f.ctx.get());
    CHECK(d0.rc == 0);
    CHECK(d0.token >= 0);
    CHECK(d0.unique_after > d0.unique_before);
    CHECK(d0.miss_after >= d0.miss_before);
    CHECK(llama_moe_window_width(f.ctx.get()) == 4);
    CHECK(llama_moe_window_bytes(f.ctx.get()) == 0);

    const std::vector<std::vector<int32_t>> requests = {
        {0},
        {4},
        {1},
        {2000},
        {-1},
        {4, 4},
        {},
    };
    for (size_t i = 0; i < requests.size(); ++i) {
        const ResizeObs r = resize_layers(f.ctx.get(), f.layers, requests[i]);
        const std::string tag = "static_" + std::to_string(i);
        log_resize(tag.c_str(), requests[i], r);
        CHECK(r.rc == -1);
        CHECK(r.width_after == 4);
        CHECK(r.bytes_after == 0);
        CHECK(r.gen_after == r.gen_before);
        CHECK(r.layer_gen_after == r.layer_gen_before);
        CHECK(r.chunks_after == -1);
        CHECK(r.pool_after == 0);
        CHECK(r.mapped_after == 0);
        CHECK(r.paging_mapped_after == 0);
    }

    llama_token cur = d0.token;
    std::vector<llama_token> seq;
    seq.push_back(d0.token);
    for (int step = 1; step <= 3; ++step) {
        const DecodeObs d = decode_tokens(f.ctx.get(), &cur, 1);
        log_decode(("static_step" + std::to_string(step)).c_str(), d, f.ctx.get());
        CHECK(d.rc == 0);
        CHECK(d.token >= 0);
        CHECK(d.unique_after >= d.unique_before);
        CHECK(d.miss_after >= d.miss_before);

        CHECK(llama_moe_window_width(f.ctx.get()) == 4);
        CHECK(llama_moe_window_bytes(f.ctx.get()) == 0);
        cur = d.token;
        seq.push_back(d.token);
    }
    const std::vector<llama_token> expected = {16, 31, 31, 31};
    std::printf("STATIC_RESULT tokens=");
    for (size_t i = 0; i < seq.size(); ++i) std::printf("%s%d", i ? "," : "", (int) seq[i]);
    std::printf(" failures=%d\n", g_failures);
    CHECK(seq == expected);
}

static std::vector<llama_token> collect_control(const char * model_path, const char * experts_dir, int n_steps) {
    setup_env(4, 1);
    Fixture f = load_fixture(model_path, experts_dir);
    std::vector<llama_token> out;
    CHECK(f.ok());
    if (!f.ok()) return out;
    const llama_token prompt[2] = {1, 2};
    const DecodeObs d0 = decode_tokens(f.ctx.get(), prompt, 2);
    log_decode("control_prompt", d0, f.ctx.get());
    CHECK(d0.rc == 0 && d0.token >= 0);
    out.push_back(d0.token);

    llama_token cur = d0.token;
    for (int step = 1; step <= n_steps; ++step) {
        const DecodeObs d = decode_tokens(f.ctx.get(), &cur, 1);
        log_decode(("control_step" + std::to_string(step)).c_str(), d, f.ctx.get());
        CHECK(d.rc == 0 && d.token >= 0);
        CHECK(d.unique_after >= d.unique_before);
        CHECK(d.miss_after >= d.miss_before);

        out.push_back(d.token);

        cur = d.token;
    }
    return out;
}

static void run_dynamic_algebra(const char * model_path, const char * experts_dir,
                                const std::vector<llama_token> & ctl) {
    setup_env(4, 1);
    Fixture f = load_fixture(model_path, experts_dir);
    CHECK(f.ok());
    if (!f.ok()) return;

    std::printf("MODEL arch=%s layers=%d n_expert=%d n_used=%d dynamic_path=%d\n",
                f.arch.c_str(), f.layers, f.n_expert, f.n_used, (int) f.dynamic_arch);
    CHECK(f.arch == "qwen35moe");
    CHECK(f.layers == 2);
    CHECK(f.n_expert == 4);
    CHECK(f.n_used == 2);
    CHECK(llama_moe_window_width(f.ctx.get()) == 4);
    CHECK(llama_moe_window_bytes(f.ctx.get()) > 0);
    CHECK(llama_moe_chunk_resident_chunks(f.ctx.get()) == -1);
    CHECK(llama_moe_chunk_mapped_bytes(f.ctx.get()) == llama_moe_chunk_paging_mapped_bytes(f.ctx.get()));
    CHECK(llama_moe_chunk_mapped_bytes(f.ctx.get()) == 0);
    CHECK(llama_moe_pool_bytes(f.ctx.get()) == 0);

    size_t control_idx = 0;
    const llama_token prompt[2] = {1, 2};
    const DecodeObs d0 = decode_tokens(f.ctx.get(), prompt, 2);
    log_decode("dynamic_prompt", d0, f.ctx.get());
    CHECK(d0.rc == 0 && d0.token >= 0);
    CHECK(d0.unique_after > d0.unique_before);
    CHECK(d0.miss_after >= d0.miss_before);

    CHECK(match_control(ctl, control_idx++, d0));
    CHECK(llama_moe_layer_cached_experts(f.ctx.get(), 0) > 0);
    CHECK(llama_moe_layer_cached_experts(f.ctx.get(), 1) > 0);

    llama_token cur = d0.token;
    auto decode_and_match = [&](const char * tag) {
        const DecodeObs d = decode_tokens(f.ctx.get(), &cur, 1);
        log_decode(tag, d, f.ctx.get());
        CHECK(d.rc == 0 && d.token >= 0);
        CHECK(d.unique_after >= d.unique_before);
        CHECK(d.miss_after >= d.miss_before);

        CHECK(llama_moe_chunk_resident_chunks(f.ctx.get()) == -1);
        CHECK(llama_moe_chunk_mapped_bytes(f.ctx.get()) == llama_moe_chunk_paging_mapped_bytes(f.ctx.get()));
        if (!match_control(ctl, control_idx++, d)) ++g_failures;
        cur = d.token;
    };

    // 1) Unchanged request: no generation/layer-generation/byte movement.
    {
        const auto req = std::vector<int32_t>{4, 4};
        const ResizeObs r = resize_layers(f.ctx.get(), f.layers, req);
        log_resize("unchanged_initial", req, r);
        CHECK(r.rc == 0);
        CHECK(r.width_after == 4);
        CHECK(r.bytes_after == r.bytes_before);
        CHECK(r.gen_after == r.gen_before);
        CHECK(r.layer_gen_after == r.layer_gen_before);
        CHECK(r.pool_after == 0);
        CHECK(r.full_after == 0);
        CHECK(r.mapped_after == 0);
        CHECK(r.paging_mapped_after == 0);
        CHECK(r.chunks_after == -1);
    }
    decode_and_match("after_unchanged");

    // 2) Mixed zero/positive while active: rejected, exact old state retained.
    {
        const auto req = std::vector<int32_t>{4, 0};
        const ResizeObs r = resize_layers(f.ctx.get(), f.layers, req);
        log_resize("mixed_zero_active", req, r);
        CHECK(r.rc == -1);
        CHECK(r.width_after == 4);
        CHECK(r.bytes_after == r.bytes_before);
        CHECK(r.gen_after == r.gen_before);
        CHECK(r.layer_gen_after == r.layer_gen_before);
    }
    decode_and_match("after_mixed_zero_active");

    // 3) Wrong layer counts (short/long/null) and negative width: rejected.
    {
        const auto req1 = std::vector<int32_t>{4};
        const ResizeObs r1 = resize_layers(f.ctx.get(), f.layers, req1);
        log_resize("wrong_count_short", req1, r1);
        CHECK(r1.rc == -1 && r1.width_after == 4 && r1.gen_after == r1.gen_before);

        const auto req3 = std::vector<int32_t>{4, 4, 4};
        const ResizeObs r3 = resize_layers(f.ctx.get(), f.layers, req3);
        log_resize("wrong_count_long", req3, r3);
        CHECK(r3.rc == -1 && r3.width_after == 4 && r3.gen_after == r3.gen_before);

        const std::vector<int32_t> empty;
        const ResizeObs rn = resize_layers(f.ctx.get(), f.layers, empty);
        log_resize("wrong_count_null", empty, rn);
        CHECK(rn.rc == -1 && rn.width_after == 4 && rn.gen_after == rn.gen_before);

        const auto reqn = std::vector<int32_t>{-1, 2};
        const ResizeObs rneg = resize_layers(f.ctx.get(), f.layers, reqn);
        log_resize("negative_width", reqn, rneg);
        CHECK(rneg.rc == -1 && rneg.width_after == 4 && rneg.gen_after == rneg.gen_before);
    }
    decode_and_match("after_invalid_inputs");

    // 4) Lower bound: requested 1 clamps to n_expert_used=2 on both layers.
    {
        const auto req = std::vector<int32_t>{1, 1};
        const ResizeObs r = resize_layers(f.ctx.get(), f.layers, req);
        log_resize("lower_clamp", req, r);
        CHECK(r.rc == 0);
        CHECK(r.width_before == 4 && r.width_after == 2);
        CHECK(r.bytes_after > 0 && r.bytes_after <= r.bytes_before);
        CHECK(r.gen_after > r.gen_before);
        for (int32_t il = 0; il < f.layers; ++il) {
            CHECK(r.layer_gen_after[(size_t) il] > r.layer_gen_before[(size_t) il]);
        }
    }
    decode_and_match("after_lower_clamp");

    // 5) Per-layer asymmetric widths [4,2], layer 1 untouched (group=1):
    //    only layer 0 generation advances and layer 1 cached experts survive.
    {
        const int32_t cached_l0_before = llama_moe_layer_cached_experts(f.ctx.get(), 0);
        const int32_t cached_l1_before = llama_moe_layer_cached_experts(f.ctx.get(), 1);
        CHECK(cached_l0_before > 0 && cached_l1_before > 0);
        const auto req = std::vector<int32_t>{4, 2};
        const ResizeObs r = resize_layers(f.ctx.get(), f.layers, req);
        log_resize("per_layer_4_2", req, r);
        CHECK(r.rc == 0);
        CHECK(r.width_after == 4); // max(4,2)
        CHECK(r.bytes_after >= r.bytes_before);
        CHECK(r.gen_after > r.gen_before);
        CHECK(r.layer_gen_after[0] > r.layer_gen_before[0]);
        CHECK(r.layer_gen_after[1] == r.layer_gen_before[1]); // untouched layer
        CHECK(llama_moe_layer_cached_experts(f.ctx.get(), 0) >= 0 &&
              llama_moe_layer_cached_experts(f.ctx.get(), 0) <= 4);
        CHECK(llama_moe_layer_cached_experts(f.ctx.get(), 1) == cached_l1_before);
    }
    decode_and_match("after_per_layer_4_2");

    // 6) Unchanged [4,2]: no-op.
    {
        const auto req = std::vector<int32_t>{4, 2};
        const ResizeObs r = resize_layers(f.ctx.get(), f.layers, req);
        log_resize("unchanged_4_2", req, r);
        CHECK(r.rc == 0);
        CHECK(r.width_after == 4);
        CHECK(r.bytes_after == r.bytes_before);
        CHECK(r.gen_after == r.gen_before);
        CHECK(r.layer_gen_after == r.layer_gen_before);
    }
    decode_and_match("after_unchanged_4_2");

    // 7) An oversized request is bounded and becomes a stable no-op when repeated.
    {
        const auto req = std::vector<int32_t>{2000, 2000};
        const ResizeObs r = resize_layers(f.ctx.get(), f.layers, req);
        log_resize("upper_clamp", req, r);
        CHECK(r.rc == 0);
        CHECK(r.width_after >= f.n_used && r.width_after <= 2000);
        const ResizeObs repeated = resize_layers(f.ctx.get(), f.layers, req);
        CHECK(repeated.rc == 0 && repeated.width_after == r.width_after);
        CHECK(repeated.bytes_after == r.bytes_after);
        CHECK(repeated.gen_after == repeated.gen_before);
        CHECK(r.bytes_after >= r.bytes_before);
        CHECK(r.gen_after > r.gen_before);
    }
    decode_and_match("after_upper_clamp");

    // 8) All-zero layers: success, return to shared pool/bank-only.
    {
        const auto req = std::vector<int32_t>{0, 0};
        const ResizeObs r = resize_layers(f.ctx.get(), f.layers, req);
        log_resize("all_zero_fallback", req, r);
        CHECK(r.rc == 0);
        CHECK(r.width_before >= f.n_used && r.width_after == 0);
        CHECK(r.bytes_before > 0);
        CHECK(r.bytes_after == 0);
        CHECK(r.gen_after > r.gen_before);
        for (int32_t il = 0; il < f.layers; ++il) {
            CHECK(r.layer_gen_after[(size_t) il] > r.layer_gen_before[(size_t) il]);
            CHECK(llama_moe_layer_cached_experts(f.ctx.get(), il) == 0);
        }
        CHECK(r.pool_after == 0);
        CHECK(r.full_after == 0);
        CHECK(r.mapped_after == 0);
        CHECK(r.paging_mapped_after == 0);
        CHECK(r.chunks_after == -1);
    }
    decode_and_match("after_all_zero_shared_pool");

    // 9) Mixed zero from bank-only: rejected, stays bank-only.
    {
        const auto req = std::vector<int32_t>{0, 2};
        const ResizeObs r = resize_layers(f.ctx.get(), f.layers, req);
        log_resize("mixed_zero_bank_only", req, r);
        CHECK(r.rc == -1);
        CHECK(r.width_after == 0);
        CHECK(r.bytes_after == 0);
        CHECK(r.gen_after == r.gen_before);
        CHECK(r.layer_gen_after == r.layer_gen_before);
    }
    decode_and_match("after_mixed_zero_bank_only");

    // 10) Recover from shared pool to asymmetric [2,3].
    {
        const auto req = std::vector<int32_t>{2, 3};
        const ResizeObs r = resize_layers(f.ctx.get(), f.layers, req);
        log_resize("recover_2_3", req, r);
        CHECK(r.rc == 0);
        CHECK(r.width_after == 3);
        CHECK(r.bytes_after > 0);
        CHECK(r.gen_after > r.gen_before);
        for (int32_t il = 0; il < f.layers; ++il) {
            CHECK(r.layer_gen_after[(size_t) il] > r.layer_gen_before[(size_t) il]);
        }
        CHECK(r.pool_after == 0);
        CHECK(r.full_after == 0);
        CHECK(r.mapped_after == 0);
        CHECK(r.paging_mapped_after == 0);
        CHECK(r.chunks_after == -1);
    }
    decode_and_match("after_recover_2_3");
    std::printf("DYNAMIC_RESULT tokens=%zu control_consumed=%zu failures=%d\n",
                ctl.size(), control_idx, g_failures);
}

// Full-window rebuild failure (ownership_group=all -> non-atomic release then
// allocation fails) must fall back to bank-only, return -1, and next decode
// must continue on the shared pool with identical tokens.
static void run_failure_full_fallback(const char * model_path, const char * experts_dir,
                                      const std::vector<llama_token> & ctl) {
    setup_env(4, 0); // default ownership group = all layers -> full rebuild/non-atomic
    Fixture f = load_fixture(model_path, experts_dir);
    CHECK(f.ok());
    if (!f.ok()) return;
    CHECK(f.layers == 2);
    CHECK(llama_moe_window_width(f.ctx.get()) == 4);
    const size_t initial_bytes = llama_moe_window_bytes(f.ctx.get());
    CHECK(initial_bytes > 0);

    const llama_token prompt[2] = {1, 2};
    DecodeObs d = decode_tokens(f.ctx.get(), prompt, 2);
    log_decode("fallback_prompt", d, f.ctx.get());
    CHECK(d.rc == 0);
    CHECK(match_control(ctl, 0, d));
    llama_token cur = d.token;
    d = decode_tokens(f.ctx.get(), &cur, 1);
    log_decode("fallback_step1", d, f.ctx.get());
    CHECK(d.rc == 0);
    CHECK(match_control(ctl, 1, d));
    cur = d.token;

    setenv("LLAMA_MOE_TEST_FAIL_ARENA_RESIZE", "1", 1);
    const auto req = std::vector<int32_t>{2, 2};
    const ResizeObs r = resize_layers(f.ctx.get(), f.layers, req);
    unsetenv("LLAMA_MOE_TEST_FAIL_ARENA_RESIZE");
    log_resize("fail_full_nonatomic", req, r);
    CHECK(r.rc == -1);
    CHECK(r.width_before == 4 && r.width_after == 0);
    CHECK(r.bytes_before == initial_bytes && r.bytes_after == 0);
    CHECK(r.gen_after > r.gen_before);
    for (int32_t il = 0; il < f.layers; ++il) {
        CHECK(r.layer_gen_after[(size_t) il] > r.layer_gen_before[(size_t) il]);
    }
    CHECK(r.pool_after == 0);
    CHECK(r.full_after == 0);
    CHECK(r.mapped_after == 0);
    CHECK(r.paging_mapped_after == 0);
    CHECK(r.chunks_after == -1);

    d = decode_tokens(f.ctx.get(), &cur, 1);
    log_decode("fallback_next_decode", d, f.ctx.get());
    CHECK(d.rc == 0);
    CHECK(match_control(ctl, 2, d));
    cur = d.token;

    // Recover from the failed fallback back into a real dynamic window.
    const auto req_ok = std::vector<int32_t>{4, 4};
    const ResizeObs r_ok = resize_layers(f.ctx.get(), f.layers, req_ok);
    log_resize("fallback_recover", req_ok, r_ok);
    CHECK(r_ok.rc == 0);
    CHECK(r_ok.width_after == 4);
    CHECK(r_ok.bytes_after == initial_bytes);
    CHECK(r_ok.gen_after > r_ok.gen_before);

    d = decode_tokens(f.ctx.get(), &cur, 1);
    log_decode("fallback_recover_next_decode", d, f.ctx.get());
    CHECK(d.rc == 0);
    CHECK(match_control(ctl, 3, d));
}

// Partial layer rebuild failure (ownership_group=1, only layer 0 changes ->
// atomic local replace) must keep the old window and restore layer bindings,
// return -1, leave width/generation/cache intact, and continue identically.
static void run_failure_atomic_keep_old(const char * model_path, const char * experts_dir,
                                        const std::vector<llama_token> & ctl) {
    setup_env(4, 1);
    Fixture f = load_fixture(model_path, experts_dir);
    CHECK(f.ok());
    if (!f.ok()) return;
    CHECK(f.layers == 2);

    const llama_token prompt[2] = {1, 2};
    DecodeObs d = decode_tokens(f.ctx.get(), prompt, 2);
    log_decode("atomic_prompt", d, f.ctx.get());
    CHECK(d.rc == 0);
    CHECK(match_control(ctl, 0, d));
    llama_token cur = d.token;
    d = decode_tokens(f.ctx.get(), &cur, 1);
    log_decode("atomic_step1", d, f.ctx.get());
    CHECK(d.rc == 0);
    CHECK(match_control(ctl, 1, d));
    cur = d.token;
    const int32_t cached0 = llama_moe_layer_cached_experts(f.ctx.get(), 0);
    const int32_t cached1 = llama_moe_layer_cached_experts(f.ctx.get(), 1);
    CHECK(cached0 > 0 && cached1 > 0);

    setenv("LLAMA_MOE_TEST_FAIL_ARENA_RESIZE", "1", 1);
    const auto req_fail = std::vector<int32_t>{2, 4};
    const ResizeObs r = resize_layers(f.ctx.get(), f.layers, req_fail);
    unsetenv("LLAMA_MOE_TEST_FAIL_ARENA_RESIZE");
    log_resize("fail_partial_atomic", req_fail, r);
    CHECK(r.rc == -1);
    CHECK(r.width_before == 4 && r.width_after == 4);
    CHECK(r.bytes_before > 0 && r.bytes_after == r.bytes_before);
    CHECK(r.gen_after == r.gen_before);
    CHECK(r.layer_gen_after == r.layer_gen_before);
    CHECK(llama_moe_layer_cached_experts(f.ctx.get(), 0) == cached0);
    CHECK(llama_moe_layer_cached_experts(f.ctx.get(), 1) == cached1);

    d = decode_tokens(f.ctx.get(), &cur, 1);
    log_decode("atomic_after_failure_decode", d, f.ctx.get());
    CHECK(d.rc == 0);
    CHECK(match_control(ctl, 2, d));
    cur = d.token;

    // The same partial resize succeeds after injection is cleared.
    const int32_t cached1_before_ok = llama_moe_layer_cached_experts(f.ctx.get(), 1);
    CHECK(cached1_before_ok > 0);
    const auto req_ok = std::vector<int32_t>{2, 4};
    const ResizeObs r_ok = resize_layers(f.ctx.get(), f.layers, req_ok);
    log_resize("atomic_recover_partial", req_ok, r_ok);
    CHECK(r_ok.rc == 0);
    CHECK(r_ok.width_after == 4);
    CHECK(r_ok.bytes_after > 0 && r_ok.bytes_after <= r_ok.bytes_before);
    CHECK(r_ok.gen_after > r_ok.gen_before);
    CHECK(r_ok.layer_gen_after[0] > r_ok.layer_gen_before[0]);
    CHECK(r_ok.layer_gen_after[1] == r_ok.layer_gen_before[1]);
    CHECK(llama_moe_layer_cached_experts(f.ctx.get(), 0) >= 0 &&
          llama_moe_layer_cached_experts(f.ctx.get(), 0) <= 2);
    CHECK(llama_moe_layer_cached_experts(f.ctx.get(), 1) == cached1_before_ok);

    d = decode_tokens(f.ctx.get(), &cur, 1);
    log_decode("atomic_recover_next_decode", d, f.ctx.get());
    CHECK(d.rc == 0);
    CHECK(match_control(ctl, 3, d));
}

// C08 checks runtime route-count readback; production-decode covers Top-1 decode.
static void run_n_expert_used(const char * model_path, const char * experts_dir) {
    setup_env(4, 0);
    Fixture f = load_fixture(model_path, experts_dir);
    CHECK(f.ok());
    if (!f.ok()) return;
    CHECK(f.n_used == 2);
    llama_set_n_expert_used(f.ctx.get(), -3);
    const int32_t after_neg = llama_n_expert_used(f.ctx.get());
    llama_set_n_expert_used(f.ctx.get(), 0);
    const int32_t after_zero = llama_n_expert_used(f.ctx.get());
    llama_set_n_expert_used(f.ctx.get(), 1);
    const int32_t after_one = llama_n_expert_used(f.ctx.get());
    llama_set_n_expert_used(f.ctx.get(), 99);
    const int32_t after_over = llama_n_expert_used(f.ctx.get());
    llama_set_n_expert_used(f.ctx.get(), 2);
    const int32_t after_two = llama_n_expert_used(f.ctx.get());
    llama_set_n_expert_used(f.ctx.get(), 0);
    const int32_t after_restore = llama_n_expert_used(f.ctx.get());
    std::printf("N_EXPERT_USED default=2 neg=%d zero=%d one=%d over=%d two=%d restore=%d\n",
                after_neg, after_zero, after_one, after_over, after_two, after_restore);
    CHECK(after_neg == 2);
    CHECK(after_zero == 2);
    CHECK(after_one == 1);
    CHECK(after_over == 2);
    CHECK(after_two == 2);
    CHECK(after_restore == 2);

    const llama_token prompt[2] = {1, 2};
    const DecodeObs d0 = decode_tokens(f.ctx.get(), prompt, 2);
    log_decode("n_used_default_prompt", d0, f.ctx.get());
    CHECK(d0.rc == 0 && d0.token >= 0);
    CHECK(d0.unique_after > d0.unique_before);
    CHECK(d0.miss_after >= d0.miss_before);

    CHECK(llama_n_expert_used(f.ctx.get()) == 2);
}
} // namespace

int main(int argc, char ** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s <model.gguf> <experts_dir>\n", argv[0]);
        return 2;
    }
    const char * model_path = argv[1];
    const char * experts_dir = argv[2];

    BackendGuard backend;

    // Detect architecture once with the default production env.
    setup_env(4, 0);
    Fixture probe = load_fixture(model_path, experts_dir);
    CHECK(probe.ok());
    if (!probe.ok()) {
        std::fprintf(stderr, "RESULT: FAIL (model load)\n");
        return 1;
    }
    const std::string arch = probe.arch;
    const int32_t layers = probe.layers;
    const bool dynamic_arch = probe.dynamic_arch;
    std::printf("FIXTURE arch=%s layers=%d dynamic_arch=%d\n",
                arch.c_str(), layers, (int) dynamic_arch);
    // destroy probe before scenarios (dynamic window has single-owner claim)
    probe.ctx.reset();
    probe.model.reset();

    if (dynamic_arch && layers == 2) {
        const std::vector<llama_token> ctl = collect_control(model_path, experts_dir, 12);
        const std::vector<llama_token> expected_control = {
            29, 9, 2, 17, 12, 7, 24, 15, 13, 21, 24, 17, 27
        };
        CHECK(ctl == expected_control);
        run_dynamic_algebra(model_path, experts_dir, ctl);
        run_failure_full_fallback(model_path, experts_dir, ctl);
        run_failure_atomic_keep_old(model_path, experts_dir, ctl);
    } else {
        run_static_rejection(model_path, experts_dir);
    }
    run_n_expert_used(model_path, experts_dir);

    if (g_failures != 0) {
        std::fprintf(stderr, "RESULT: FAIL failures=%d\n", g_failures);
        return 1;
    }
    std::printf("RESULT: PASS\n");
    return 0;
}
