// Production-interface regression test for MoE full-window rebuild failure
// falling back to the shared slot bank (Issue #28 / B09, C05/C07/C17).
//
// Scope: only the non-atomic full-window rebuild path. With all layers in one
// ownership group, production releases the old decode window before allocating
// the replacement. LLAMA_MOE_TEST_FAIL_ARENA_RESIZE makes that real allocation
// fail, so the old window is gone, the runtime drops to bank-only (shared bank),
// returns -1, advances the window/layer generations, and the next decode still
// produces the control tokens. This test also checks a no-injection negative
// (the same full-window rebuild succeeds) and the static qwen3moe rejection
// guard using the T0031 fixture.
//
// Standalone build + run against the existing production libllama (no shared
// build-file edits; model/expert paths are passed on the command line):
//   g++ -std=c++17 -O2 -DNDEBUG -Wall -Wextra -Werror
//       -I <prod_lib>/include tests/test-moe-resize-rebuild-failure.cpp
//       -L <prod_lib>/lib -Wl,-rpath,<prod_lib>/lib
//       -lllama -lggml -lggml-base -o <out>/test-moe-resize-rebuild-failure
//
//   LD_LIBRARY_PATH=<prod_lib>/lib
//     <out>/test-moe-resize-rebuild-failure control  <qwen35_model> <experts>
//   LD_LIBRARY_PATH=<prod_lib>/lib
//     <out>/test-moe-resize-rebuild-failure negative <qwen35_model> <experts>
//   LD_LIBRARY_PATH=<prod_lib>/lib LLAMA_MOE_TEST_FAIL_ARENA_RESIZE=1
//     <out>/test-moe-resize-rebuild-failure fail-full <qwen35_model> <experts>
//   LD_LIBRARY_PATH=<prod_lib>/lib
//     <out>/test-moe-resize-rebuild-failure static   <qwen3_model> <experts>
//
// Run each mode in its own process; fail-full requires the fault-injection
// variable in its isolated environment. Missing fixture returns 77 (SKIP).
// All checks are explicit control flow (never compiled out by NDEBUG).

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

#include "test-moe-resize-common.h"

namespace {
using namespace resize_test;

int g_checks = 0;
int g_fail = 0;

#define CHECK(cond, ...) do { \
    ++g_checks; \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s | ", __func__, __LINE__, #cond); \
        std::fprintf(stderr, __VA_ARGS__); \
        std::fprintf(stderr, "\n"); \
        ++g_fail; \
    } \
} while (0)

bool file_exists(const char * path) {
    struct stat st = {};
    return path && stat(path, &st) == 0 && S_ISREG(st.st_mode);
}

bool env_is_one(const char * name) {
    const char * v = std::getenv(name);
    return v && std::strcmp(v, "1") == 0;
}

bool token_matches(const char * tag, const DecodeObs & d,
                   llama_token want_token) {
    if (d.token != want_token) {
        std::fprintf(stderr, "FAIL tag=%s token=%d expected=%d\n",
                     tag, (int) d.token, (int) want_token);
        return false;
    }
    return true;
}

void check_dynamic_initial(const Fixture & f) {
    CHECK(f.arch == "qwen35moe", "arch=%s", f.arch.c_str());
    CHECK(f.layers == 2, "layers=%d", (int) f.layers);
    CHECK(f.n_expert == 4, "n_expert=%d", (int) f.n_expert);
    CHECK(f.n_used == 2, "n_used=%d", (int) f.n_used);
    CHECK(llama_moe_window_width(f.ctx.get()) == 4, "width=%d", (int) llama_moe_window_width(f.ctx.get()));
    CHECK(llama_moe_window_bytes(f.ctx.get()) > 0, "window must have backing storage");
    CHECK(llama_moe_chunk_resident_chunks(f.ctx.get()) == -1,
          "chunks=%d", (int) llama_moe_chunk_resident_chunks(f.ctx.get()));
    CHECK(llama_moe_chunk_mapped_bytes(f.ctx.get()) == llama_moe_chunk_paging_mapped_bytes(f.ctx.get()),
          "mapped=%zu paging_mapped=%zu",
          llama_moe_chunk_mapped_bytes(f.ctx.get()), llama_moe_chunk_paging_mapped_bytes(f.ctx.get()));
    CHECK(llama_moe_chunk_mapped_bytes(f.ctx.get()) == 0, "mapped=%zu",
          llama_moe_chunk_mapped_bytes(f.ctx.get()));
    CHECK(llama_moe_pool_bytes(f.ctx.get()) == 0, "pool=%zu", llama_moe_pool_bytes(f.ctx.get()));
    CHECK(llama_moe_pressure_full_bytes(f.ctx.get()) == 0, "full=%zu",
          llama_moe_pressure_full_bytes(f.ctx.get()));
}

// Control sequence on the 2-layer qwen35moe dynamic fixture without resizing.
void run_control(const char * model_path, const char * experts_dir) {
    std::printf("MODE control\n");
    setup_env(4, 2);
    Fixture f = load_fixture(model_path, experts_dir);
    CHECK(f.ok(), "model/context load failed");
    if (!f.ok()) return;
    check_dynamic_initial(f);
    const size_t initial_bytes = llama_moe_window_bytes(f.ctx.get());

    const llama_token prompt[2] = {1, 2};
    DecodeObs d = decode_tokens(f.ctx.get(), prompt, 2);
    log_decode("control_prompt", d, f.ctx.get());
    CHECK(d.rc == 0 && d.token >= 0, "prompt rc=%d token=%d", (int) d.rc, (int) d.token);

    CHECK(d.token == 29,
          "unexpected control prompt output");
    CHECK(d.unique_after > d.unique_before, "du=%lld",
          (long long) (d.unique_after - d.unique_before));
    CHECK(d.miss_after >= d.miss_before, "dm=%lld",
          (long long) (d.miss_after - d.miss_before));
    CHECK(llama_moe_layer_cached_experts(f.ctx.get(), 0) > 0, "layer 0 cached=%d",
          (int) llama_moe_layer_cached_experts(f.ctx.get(), 0));
    CHECK(llama_moe_layer_cached_experts(f.ctx.get(), 1) > 0, "layer 1 cached=%d",
          (int) llama_moe_layer_cached_experts(f.ctx.get(), 1));

    const llama_token want_tokens[3] = {9, 2, 17};
    llama_token cur = d.token;
    for (int step = 0; step < 3; ++step) {
        d = decode_tokens(f.ctx.get(), &cur, 1);
        const std::string tag = "control_step" + std::to_string(step + 1);
        log_decode(tag.c_str(), d, f.ctx.get());
        CHECK(d.rc == 0 && d.token >= 0, "step=%d rc=%d token=%d",
              step, (int) d.rc, (int) d.token);

        CHECK(d.token == want_tokens[step],
              "control token mismatch step=%d", step);
        CHECK(d.unique_after >= d.unique_before, "unique regressed at step=%d", step);
        CHECK(d.miss_after >= d.miss_before, "miss regressed at step=%d", step);

        CHECK(llama_moe_window_width(f.ctx.get()) == 4, "width changed at step=%d", step);
        CHECK(llama_moe_window_bytes(f.ctx.get()) == initial_bytes, "bytes changed at step=%d", step);
        cur = d.token;
    }
}

// Isolated process: external LLAMA_MOE_TEST_FAIL_ARENA_RESIZE=1 makes the
// real full-window allocation throw after production already released the old
// window. Assert bank-only fallback, byte/generation accounting, next decode,
// then recover the dynamic window and verify the subsequent token.
void run_fail_full(const char * model_path, const char * experts_dir) {
    std::printf("MODE fail-full\n");
    setup_env(4, 2);
    set_env("LLAMA_MOE_TEST_FAIL_ARENA_RESIZE", "1");
    Fixture f = load_fixture(model_path, experts_dir);
    CHECK(f.ok(), "model/context load failed");
    if (!f.ok()) return;
    check_dynamic_initial(f);
    const size_t initial_bytes = llama_moe_window_bytes(f.ctx.get());

    const llama_token prompt[2] = {1, 2};
    DecodeObs d = decode_tokens(f.ctx.get(), prompt, 2);
    log_decode("fail_prompt", d, f.ctx.get());
    CHECK(d.rc == 0 && d.token >= 0, "prompt rc=%d token=%d", (int) d.rc, (int) d.token);
    CHECK(token_matches("fail_prompt", d, 29),
          "unexpected fail prompt output");
    CHECK(llama_moe_layer_cached_experts(f.ctx.get(), 0) > 0, "layer 0 cached before failure=%d",
          (int) llama_moe_layer_cached_experts(f.ctx.get(), 0));
    CHECK(llama_moe_layer_cached_experts(f.ctx.get(), 1) > 0, "layer 1 cached before failure=%d",
          (int) llama_moe_layer_cached_experts(f.ctx.get(), 1));

    llama_token cur = d.token;
    d = decode_tokens(f.ctx.get(), &cur, 1);
    log_decode("fail_step1", d, f.ctx.get());
    CHECK(d.rc == 0 && token_matches("fail_step1", d, 9),
          "step1 rc=%d token=%d", (int) d.rc, (int) d.token);
    cur = d.token;

    CHECK(env_is_one("LLAMA_MOE_TEST_FAIL_ARENA_RESIZE"),
          "fault injection env must stay set before resize");
    const std::vector<int32_t> req = {2, 2};
    const ResizeObs r = resize_layers(f.ctx.get(), f.layers, req);
    log_resize("fail_full_window_rebuild", req, r);
    CHECK(r.rc == -1, "full rebuild failure rc=%d expected=-1", (int) r.rc);
    CHECK(r.width_before == 4 && r.width_after == 0,
          "width=%d->%d expected 4->0", (int) r.width_before, (int) r.width_after);
    CHECK(r.bytes_before == initial_bytes && r.bytes_after == 0,
          "failed rebuild must release window bytes");
    CHECK(r.gen_after > r.gen_before,
          "gen=%llu->%llu expected advancement",
          (unsigned long long) r.gen_before, (unsigned long long) r.gen_after);
    for (int32_t il = 0; il < f.layers; ++il) {
        CHECK(r.layer_gen_after[(size_t) il] > r.layer_gen_before[(size_t) il],
              "layer=%d gen=%llu->%llu expected advancement", (int) il,
              (unsigned long long) r.layer_gen_before[(size_t) il],
              (unsigned long long) r.layer_gen_after[(size_t) il]);
        CHECK(r.cached_before[(size_t) il] > 0, "layer=%d cached_before=%d",
              (int) il, (int) r.cached_before[(size_t) il]);
        CHECK(r.cached_after[(size_t) il] == 0, "layer=%d cached_after=%d expected=0",
              (int) il, (int) r.cached_after[(size_t) il]);
    }
    CHECK(r.pool_after == 0, "pool=%zu expected=0", r.pool_after);
    CHECK(r.full_after == 0, "full=%zu expected=0", r.full_after);
    CHECK(r.mapped_after == 0, "mapped=%zu expected=0", r.mapped_after);
    CHECK(r.paging_mapped_after == 0, "paging_mapped=%zu expected=0", r.paging_mapped_after);
    CHECK(r.chunks_after == -1, "chunks=%d expected=-1", (int) r.chunks_after);
    CHECK(llama_moe_window_width(f.ctx.get()) == 0, "post-fail width=%d",
          (int) llama_moe_window_width(f.ctx.get()));
    CHECK(llama_moe_window_bytes(f.ctx.get()) == 0, "post-fail bytes=%zu",
          llama_moe_window_bytes(f.ctx.get()));

    unsetenv("LLAMA_MOE_TEST_FAIL_ARENA_RESIZE");

    // Next decode runs on the shared bank fallback.
    d = decode_tokens(f.ctx.get(), &cur, 1);
    log_decode("fail_fallback_next_decode", d, f.ctx.get());
    CHECK(d.rc == 0 && d.token >= 0, "fallback decode rc=%d token=%d", (int) d.rc, (int) d.token);
    CHECK(token_matches("fail_fallback_next_decode", d, 2),
          "fallback next token mismatch");
    CHECK(d.unique_after > d.unique_before, "fallback du=%lld",
          (long long) (d.unique_after - d.unique_before));
    CHECK(d.miss_after >= d.miss_before, "fallback dm=%lld",
          (long long) (d.miss_after - d.miss_before));
    CHECK(llama_moe_window_width(f.ctx.get()) == 0, "width after fallback decode=%d",
          (int) llama_moe_window_width(f.ctx.get()));
    CHECK(llama_moe_window_generation(f.ctx.get()) == r.gen_after, "gen changed after fallback decode");
    CHECK(llama_moe_window_bytes(f.ctx.get()) == 0, "bytes after fallback decode=%zu",
          llama_moe_window_bytes(f.ctx.get()));
    cur = d.token;

    // Recover from the failed bank-only state back to a full dynamic window.
    const std::vector<int32_t> recover = {4, 4};
    const ResizeObs rr = resize_layers(f.ctx.get(), f.layers, recover);
    log_resize("fail_fallback_recover", recover, rr);
    CHECK(rr.rc == 0, "recover rc=%d expected=0", (int) rr.rc);
    CHECK(rr.width_before == 0 && rr.width_after == 4,
          "recover width=%d->%d expected 0->4", (int) rr.width_before, (int) rr.width_after);
    CHECK(rr.bytes_before == 0 && rr.bytes_after == initial_bytes,
          "restoring the same widths must restore storage accounting");
    CHECK(rr.gen_after > rr.gen_before,
          "recover gen=%llu->%llu expected advancement",
          (unsigned long long) rr.gen_before, (unsigned long long) rr.gen_after);
    for (int32_t il = 0; il < f.layers; ++il) {
        CHECK(rr.layer_gen_after[(size_t) il] > rr.layer_gen_before[(size_t) il],
              "recover layer=%d gen not advanced", (int) il);
        CHECK(rr.cached_after[(size_t) il] >= 0 && rr.cached_after[(size_t) il] <= rr.width_after,
              "recover layer=%d cached=%d outside effective width",
              (int) il, (int) rr.cached_after[(size_t) il]);
    }
    CHECK(rr.pool_after == 0 && rr.full_after == 0 && rr.mapped_after == 0 &&
          rr.paging_mapped_after == 0 && rr.chunks_after == -1,
          "recover ancillary counters pool=%zu full=%zu mapped=%zu paging=%zu chunks=%d",
          rr.pool_after, rr.full_after, rr.mapped_after, rr.paging_mapped_after,
          (int) rr.chunks_after);

    d = decode_tokens(f.ctx.get(), &cur, 1);
    log_decode("fail_recover_next_decode", d, f.ctx.get());
    CHECK(d.rc == 0 && d.token >= 0, "recover decode rc=%d token=%d", (int) d.rc, (int) d.token);
    CHECK(token_matches("fail_recover_next_decode", d, 17),
          "recover next token mismatch");
    CHECK(d.unique_after > d.unique_before, "recover du=%lld",
          (long long) (d.unique_after - d.unique_before));
    CHECK(d.miss_after >= d.miss_before, "recover dm=%lld",
          (long long) (d.miss_after - d.miss_before));
    CHECK(llama_moe_window_width(f.ctx.get()) == 4, "width after recover decode=%d",
          (int) llama_moe_window_width(f.ctx.get()));
    CHECK(llama_moe_window_bytes(f.ctx.get()) == initial_bytes, "bytes after recover decode=%zu",
          llama_moe_window_bytes(f.ctx.get()));
    CHECK(llama_moe_window_generation(f.ctx.get()) == rr.gen_after, "gen changed after recover decode");
}

// Negative control: the identical full-window rebuild request succeeds when
// fault injection is absent, proving the failure path above is injection-driven.
void run_negative(const char * model_path, const char * experts_dir) {
    std::printf("MODE negative\n");
    setup_env(4, 2);
    CHECK(!env_is_one("LLAMA_MOE_TEST_FAIL_ARENA_RESIZE"),
          "negative mode must run without LLAMA_MOE_TEST_FAIL_ARENA_RESIZE=1");
    Fixture f = load_fixture(model_path, experts_dir);
    CHECK(f.ok(), "model/context load failed");
    if (!f.ok()) return;
    check_dynamic_initial(f);
    const size_t initial_bytes = llama_moe_window_bytes(f.ctx.get());

    const llama_token prompt[2] = {1, 2};
    DecodeObs d = decode_tokens(f.ctx.get(), prompt, 2);
    log_decode("negative_prompt", d, f.ctx.get());
    CHECK(d.rc == 0 && token_matches("negative_prompt", d, 29),
          "negative prompt rc=%d token=%d", (int) d.rc, (int) d.token);
    llama_token cur = d.token;
    d = decode_tokens(f.ctx.get(), &cur, 1);
    log_decode("negative_step1", d, f.ctx.get());
    CHECK(d.rc == 0 && token_matches("negative_step1", d, 9),
          "negative step1 rc=%d token=%d", (int) d.rc, (int) d.token);
    cur = d.token;

    const std::vector<int32_t> req = {2, 2};
    const ResizeObs r = resize_layers(f.ctx.get(), f.layers, req);
    log_resize("negative_full_window_rebuild", req, r);
    CHECK(r.rc == 0, "negative rebuild rc=%d expected=0", (int) r.rc);
    CHECK(r.width_before == 4 && r.width_after == 2,
          "negative width=%d->%d expected 4->2", (int) r.width_before, (int) r.width_after);
    CHECK(r.bytes_before == initial_bytes && r.bytes_after > 0 && r.bytes_after <= r.bytes_before,
          "smaller widths must retain nonzero bounded storage");
    CHECK(r.gen_after > r.gen_before,
          "negative gen=%llu->%llu expected advancement",
          (unsigned long long) r.gen_before, (unsigned long long) r.gen_after);
    for (int32_t il = 0; il < f.layers; ++il) {
        CHECK(r.layer_gen_after[(size_t) il] > r.layer_gen_before[(size_t) il],
              "negative layer=%d gen not advanced", (int) il);
        CHECK(r.cached_after[(size_t) il] >= 0 && r.cached_after[(size_t) il] <= r.width_after,
              "negative layer=%d cached=%d outside effective width",
              (int) il, (int) r.cached_after[(size_t) il]);
    }
    CHECK(r.pool_after == 0 && r.full_after == 0 && r.mapped_after == 0 &&
          r.paging_mapped_after == 0 && r.chunks_after == -1,
          "negative ancillary counters pool=%zu full=%zu mapped=%zu paging=%zu chunks=%d",
          r.pool_after, r.full_after, r.mapped_after, r.paging_mapped_after,
          (int) r.chunks_after);

    d = decode_tokens(f.ctx.get(), &cur, 1);
    log_decode("negative_next_decode", d, f.ctx.get());
    CHECK(d.rc == 0 && token_matches("negative_next_decode", d, 2),
          "negative next token mismatch rc=%d token=%d", (int) d.rc, (int) d.token);
    CHECK(d.unique_after > d.unique_before, "negative du=%lld",
          (long long) (d.unique_after - d.unique_before));
    CHECK(d.miss_after >= d.miss_before, "negative dm=%lld",
          (long long) (d.miss_after - d.miss_before));
    CHECK(llama_moe_window_width(f.ctx.get()) == 2, "negative width after decode=%d",
          (int) llama_moe_window_width(f.ctx.get()));
    CHECK(llama_moe_window_bytes(f.ctx.get()) == r.bytes_after, "negative bytes after decode=%zu",
          llama_moe_window_bytes(f.ctx.get()));
    CHECK(llama_moe_window_generation(f.ctx.get()) == r.gen_after,
          "negative gen changed after decode");
}

// The static qwen3moe fixture reports unsupported-arena sentinels. Rejected
// dynamic resize must preserve that metadata and normal shared-bank decoding.
void run_static(const char * model_path, const char * experts_dir) {
    std::printf("MODE static\n");
    setup_env(4, 0);
    CHECK(!env_is_one("LLAMA_MOE_TEST_FAIL_ARENA_RESIZE"),
          "static mode must run without LLAMA_MOE_TEST_FAIL_ARENA_RESIZE=1");
    Fixture f = load_fixture(model_path, experts_dir);
    CHECK(f.ok(), "model/context load failed");
    if (!f.ok()) return;

    CHECK(f.arch == "qwen3moe", "arch=%s", f.arch.c_str());
    CHECK(f.layers == 1, "layers=%d", (int) f.layers);
    CHECK(f.n_expert == 4, "n_expert=%d", (int) f.n_expert);
    CHECK(f.n_used == 2, "n_used=%d", (int) f.n_used);
    CHECK(llama_moe_window_width(f.ctx.get()) == 4, "width=%d",
          (int) llama_moe_window_width(f.ctx.get()));
    CHECK(llama_moe_window_bytes(f.ctx.get()) == 0, "bytes=%zu expected=0",
          llama_moe_window_bytes(f.ctx.get()));
    CHECK(llama_moe_window_generation(f.ctx.get()) == 0, "gen=%llu expected=0",
          (unsigned long long) llama_moe_window_generation(f.ctx.get()));
    CHECK(llama_moe_chunk_resident_chunks(f.ctx.get()) == -1, "chunks=%d",
          (int) llama_moe_chunk_resident_chunks(f.ctx.get()));
    CHECK(llama_moe_chunk_mapped_bytes(f.ctx.get()) == llama_moe_chunk_paging_mapped_bytes(f.ctx.get()),
          "mapped=%zu paging=%zu", llama_moe_chunk_mapped_bytes(f.ctx.get()),
          llama_moe_chunk_paging_mapped_bytes(f.ctx.get()));
    CHECK(llama_moe_pool_bytes(f.ctx.get()) == 0, "pool=%zu", llama_moe_pool_bytes(f.ctx.get()));
    CHECK(llama_moe_pressure_full_bytes(f.ctx.get()) == 0, "full=%zu",
          llama_moe_pressure_full_bytes(f.ctx.get()));
    CHECK(llama_moe_layer_generation(f.ctx.get(), 0) == 0, "layer_gen=%llu",
          (unsigned long long) llama_moe_layer_generation(f.ctx.get(), 0));

    const llama_token prompt[2] = {1, 2};
    DecodeObs d = decode_tokens(f.ctx.get(), prompt, 2);
    log_decode("static_prompt", d, f.ctx.get());
    CHECK(d.rc == 0 && d.token == 16, "static prompt rc=%d token=%d expected=16",
          (int) d.rc, (int) d.token);
    CHECK(d.unique_after > d.unique_before, "static du=%lld",
          (long long) (d.unique_after - d.unique_before));
    CHECK(d.miss_after >= d.miss_before, "static dm=%lld",
          (long long) (d.miss_after - d.miss_before));
    llama_token cur = d.token;

    // Dynamic resize must be rejected for static qwen3moe and preserve state.
    const std::vector<int32_t> req = {0};
    const ResizeObs r = resize_layers(f.ctx.get(), f.layers, req);
    log_resize("static_reject_bank_only", req, r);
    CHECK(r.rc == -1, "static reject rc=%d expected=-1", (int) r.rc);
    CHECK(r.width_after == 4, "static width=%d expected=4", (int) r.width_after);
    CHECK(r.bytes_after == 0, "static bytes=%zu expected=0", r.bytes_after);
    CHECK(r.gen_after == r.gen_before, "static gen advanced %llu->%llu",
          (unsigned long long) r.gen_before, (unsigned long long) r.gen_after);
    CHECK(r.layer_gen_after[0] == r.layer_gen_before[0], "static layer gen advanced");

    // Generation continues on the static shared bank after the rejection.
    const llama_token want_tokens[3] = {31, 31, 31};
    for (int step = 0; step < 3; ++step) {
        // Token output and preserved static metadata remain observable after rejection.
        DecodeObs dd = decode_tokens(f.ctx.get(), &cur, 1);
        const std::string tag = "static_step" + std::to_string(step + 1);
        log_decode(tag.c_str(), dd, f.ctx.get());
        CHECK(dd.rc == 0 && dd.token >= 0, "static step=%d rc=%d token=%d",
              step, (int) dd.rc, (int) dd.token);
        CHECK(dd.token == want_tokens[step], "static step=%d token=%d expected=%d",
              step, (int) dd.token, (int) want_tokens[step]);
        CHECK(llama_moe_window_width(f.ctx.get()) == 4, "static width changed step=%d", step);
        CHECK(llama_moe_window_bytes(f.ctx.get()) == 0, "static bytes changed step=%d", step);
        cur = dd.token;
    }
}

} // namespace

int main(int argc, char ** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: %s <control|negative|fail-full|static> "
                             "<model.gguf> <experts_dir>\n",
                     argc > 0 ? argv[0] : "test-moe-resize-rebuild-failure");
        return 2;
    }
    const std::string mode = argv[1];
    const char * model_path = argv[2];
    const char * experts_dir = argv[3];
    std::string manifest_path = std::string(experts_dir) + "/manifest.json";
    if (!file_exists(model_path) || !file_exists(manifest_path.c_str())) {
        std::printf("SKIP: fixture missing model=%s manifest=%s\n",
                    model_path, manifest_path.c_str());
        return 77;
    }

    const bool external_fail_env = env_is_one("LLAMA_MOE_TEST_FAIL_ARENA_RESIZE");
    BackendGuard backend;

    if (mode == "control") {
        CHECK(!external_fail_env, "control must not inherit fault injection env");
        run_control(model_path, experts_dir);
    } else if (mode == "negative") {
        CHECK(!external_fail_env, "negative must not inherit fault injection env");
        run_negative(model_path, experts_dir);
    } else if (mode == "fail-full") {
        CHECK(external_fail_env,
              "fail-full requires isolated env LLAMA_MOE_TEST_FAIL_ARENA_RESIZE=1");
        run_fail_full(model_path, experts_dir);
    } else if (mode == "static") {
        CHECK(!external_fail_env, "static must not inherit fault injection env");
        run_static(model_path, experts_dir);
    } else {
        std::fprintf(stderr, "unknown mode: %s\n", mode.c_str());
        return 2;
    }

    if (g_fail != 0) {
        std::fprintf(stderr, "RESULT: FAIL mode=%s checks=%d failures=%d\n",
                     mode.c_str(), g_checks, g_fail);
        return 1;
    }
    std::printf("RESULT: PASS mode=%s checks=%d\n", mode.c_str(), g_checks);
    return 0;
}
