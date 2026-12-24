// Production-interface regression test for the atomic partial-replacement
// path of llama_moe_resize_window_layers() (Issue #28 / B09, C05/C17).
//
/* Standalone build + run against the existing production libllama (no build-file edits):
 *   g++ -std=c++17 -O2 -DNDEBUG -Wall -Wextra -Werror -I <release>/include
 *       tests/test-moe-resize-partial-failure.cpp
 *       -L <release>/lib -Wl,-rpath,<release>/lib
 *       -lllama -lggml -lggml-base -o test-moe-resize-partial-failure
 *   LD_LIBRARY_PATH=<release>/lib ./test-moe-resize-partial-failure <model.gguf> <experts_dir>
 */
//
// Run the same source with -O0 -g and the debug production library as well.
// The fixture must be the two-layer qwen35moe CPU fixture with per-layer
// dynamic arenas (ownership_group=1, decode_window=2). Missing fixtures print
// SKIP: and return 77; a static fixture skips this dynamic-only case because the partial
// replacement branch is gated on qwen35moe/qwen4exp dynamic windows.
// Assertions are explicit control flow (never disabled by -DNDEBUG).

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

static int g_checks = 0;
static int g_failures = 0;

#define CHECK(cond) do { \
    ++g_checks; \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __func__, __LINE__, #cond); \
        ++g_failures; \
    } \
} while (0)

static std::vector<llama_token> collect_plain_control(const char * model_path, const char * experts_dir,
                                           int n_tokens) {
    std::vector<llama_token> out;
    setup_env(2, 1);
    Fixture f = load_fixture(model_path, experts_dir);
    CHECK(f.ok());
    if (!f.ok()) return out;

    const llama_token prompt[2] = {1, 2};
    DecodeObs d = decode_tokens(f.ctx.get(), prompt, 2);
    log_decode("plain_prompt", d, f.ctx.get());
    CHECK(d.rc == 0 && d.token >= 0);
    CHECK(d.unique_after > d.unique_before);
    CHECK(d.miss_after >= d.miss_before);

    out.push_back(d.token);

    llama_token cur = d.token;
    for (int idx = 1; idx < n_tokens; ++idx) {
        d = decode_tokens(f.ctx.get(), &cur, 1);
        log_decode(("plain_step" + std::to_string(idx)).c_str(), d, f.ctx.get());
        CHECK(d.rc == 0 && d.token >= 0);
        CHECK(d.unique_after >= d.unique_before);
        CHECK(d.miss_after >= d.miss_before);

        out.push_back(d.token);
        cur = d.token;
    }
    return out;
}

// No-fault partial resize control: same [4,2] request at the same point, but
// without injection. The next tokens must match the plain continuation.
static void run_no_fault_partial_control(const char * model_path, const char * experts_dir,
                                         const std::vector<llama_token> & plain) {
    setup_env(2, 1);
    Fixture f = load_fixture(model_path, experts_dir);
    CHECK(f.ok());
    if (!f.ok()) return;

    const llama_token prompt[2] = {1, 2};
    DecodeObs d = decode_tokens(f.ctx.get(), prompt, 2);
    log_decode("nofault_prompt", d, f.ctx.get());
    CHECK(d.rc == 0 && d.token >= 0);
    CHECK(match_control(plain, 0, d));
    llama_token cur = d.token;
    d = decode_tokens(f.ctx.get(), &cur, 1);
    log_decode("nofault_step1", d, f.ctx.get());
    CHECK(d.rc == 0 && d.token >= 0);
    CHECK(match_control(plain, 1, d));
    cur = d.token;
    const int32_t cached1_before = llama_moe_layer_cached_experts(f.ctx.get(), 1);
    CHECK(cached1_before > 0);

    const std::vector<int32_t> req = {4, 2};
    const ResizeObs r = resize_layers(f.ctx.get(), f.layers, req);
    log_resize("nofault_growth_4_2", req, r);
    CHECK(r.rc == 0);
    CHECK(r.width_before == 2 && r.width_after == 4);
    CHECK(r.bytes_before > 0);
    CHECK(r.bytes_after >= r.bytes_before);
    CHECK(r.gen_after > r.gen_before);
    CHECK(r.layer_gen_after[0] > r.layer_gen_before[0]);
    CHECK(r.layer_gen_after[1] == r.layer_gen_before[1]);
    CHECK(llama_moe_layer_cached_experts(f.ctx.get(), 0) >= 0 &&
          llama_moe_layer_cached_experts(f.ctx.get(), 0) <= 4);
    CHECK(llama_moe_layer_cached_experts(f.ctx.get(), 1) == cached1_before);
    CHECK(r.pool_after == 0 && r.full_after == 0);
    CHECK(r.mapped_after == 0 && r.paging_mapped_after == 0);
    CHECK(r.chunks_after == -1);

    d = decode_tokens(f.ctx.get(), &cur, 1);
    log_decode("nofault_after_resize", d, f.ctx.get());
    CHECK(d.rc == 0 && d.token >= 0);
    CHECK(match_control(plain, 2, d));
    cur = d.token;
    d = decode_tokens(f.ctx.get(), &cur, 1);
    log_decode("nofault_after_resize2", d, f.ctx.get());
    CHECK(d.rc == 0 && d.token >= 0);
    CHECK(match_control(plain, 3, d));
    CHECK(llama_moe_window_width(f.ctx.get()) == 4);
    CHECK(llama_moe_window_bytes(f.ctx.get()) == r.bytes_after);
    CHECK(llama_moe_window_generation(f.ctx.get()) == r.gen_after);
}

// Target scenario: ownership_group=1, request [4,2] changes only layer 0 ->
// allow_atomic=true. LLAMA_MOE_TEST_FAIL_ARENA_RESIZE makes arena allocation
// throw; the partial-replacement branch must return -1 and preserve the old
// window (width/bytes/generation/layer generations/cached experts/bindings).
static void run_injected_partial_failure(const char * model_path, const char * experts_dir,
                                         const std::vector<llama_token> & plain) {
    setup_env(2, 1);
    Fixture f = load_fixture(model_path, experts_dir);
    CHECK(f.ok());
    if (!f.ok()) return;

    std::printf("MODEL arch=%s layers=%d n_expert=%d n_used=%d dynamic_path=%d ownership_group=1\n",
                f.arch.c_str(), f.layers, f.n_expert, f.n_used, (int) f.dynamic_arch);
    CHECK(f.arch == "qwen35moe");
    CHECK(f.layers == 2);
    CHECK(f.n_expert == 4);
    CHECK(f.n_used == 2);
    CHECK(f.dynamic_arch);
    const size_t initial_bytes = llama_moe_window_bytes(f.ctx.get());
    CHECK(initial_bytes > 0);
    CHECK(llama_moe_window_width(f.ctx.get()) == 2);
    CHECK(llama_moe_pool_bytes(f.ctx.get()) == 0);
    CHECK(llama_moe_pressure_full_bytes(f.ctx.get()) == 0);
    CHECK(llama_moe_chunk_mapped_bytes(f.ctx.get()) == 0);
    CHECK(llama_moe_chunk_paging_mapped_bytes(f.ctx.get()) == 0);
    CHECK(llama_moe_chunk_resident_chunks(f.ctx.get()) == -1);

    const llama_token prompt[2] = {1, 2};
    DecodeObs d = decode_tokens(f.ctx.get(), prompt, 2);
    log_decode("injected_prompt", d, f.ctx.get());
    CHECK(d.rc == 0 && d.token >= 0);
    CHECK(match_control(plain, 0, d));
    llama_token cur = d.token;
    d = decode_tokens(f.ctx.get(), &cur, 1);
    log_decode("injected_step1", d, f.ctx.get());
    CHECK(d.rc == 0 && d.token >= 0);
    CHECK(match_control(plain, 1, d));
    cur = d.token;

    const int32_t cached0 = llama_moe_layer_cached_experts(f.ctx.get(), 0);
    const int32_t cached1 = llama_moe_layer_cached_experts(f.ctx.get(), 1);
    CHECK(cached0 > 0);
    CHECK(cached1 > 0);

    setenv("LLAMA_MOE_TEST_FAIL_ARENA_RESIZE", "1", 1);
    const std::vector<int32_t> req_fail = {4, 2};
    const ResizeObs r = resize_layers(f.ctx.get(), f.layers, req_fail);
    unsetenv("LLAMA_MOE_TEST_FAIL_ARENA_RESIZE");
    log_resize("injected_partial_failure", req_fail, r);
    CHECK(r.rc == -1);
    CHECK(r.width_before == 2 && r.width_after == 2);
    CHECK(r.bytes_before == initial_bytes);
    CHECK(r.bytes_after == r.bytes_before);
    CHECK(r.gen_after == r.gen_before);
    CHECK(r.layer_gen_after[0] == r.layer_gen_before[0]);
    CHECK(r.layer_gen_after[1] == r.layer_gen_before[1]);
    CHECK(r.pool_after == 0 && r.full_after == 0);
    CHECK(r.mapped_after == 0 && r.paging_mapped_after == 0);
    CHECK(r.chunks_after == -1);
    CHECK(llama_moe_layer_cached_experts(f.ctx.get(), 0) == cached0);
    CHECK(llama_moe_layer_cached_experts(f.ctx.get(), 1) == cached1);
    CHECK(llama_moe_window_width(f.ctx.get()) == 2);
    CHECK(llama_moe_window_bytes(f.ctx.get()) == initial_bytes);
    CHECK(llama_moe_window_generation(f.ctx.get()) == r.gen_after);

    // Fault-free continuation on the retained old window.
    d = decode_tokens(f.ctx.get(), &cur, 1);
    log_decode("after_failed_partial_decode", d, f.ctx.get());
    CHECK(d.rc == 0 && d.token >= 0);
    CHECK(d.unique_after >= d.unique_before);
    CHECK(d.miss_after >= d.miss_before);

    CHECK(match_control(plain, 2, d));
    CHECK(llama_moe_window_width(f.ctx.get()) == 2);
    CHECK(llama_moe_window_bytes(f.ctx.get()) == initial_bytes);
    CHECK(llama_moe_window_generation(f.ctx.get()) == r.gen_after);
    CHECK(llama_moe_layer_generation(f.ctx.get(), 0) == r.layer_gen_after[0]);
    CHECK(llama_moe_layer_generation(f.ctx.get(), 1) == r.layer_gen_after[1]);
    cur = d.token;

    // Same partial request now succeeds; layer 0 is rebuilt, layer 1 preserved.
    const int32_t cached1_before_ok = llama_moe_layer_cached_experts(f.ctx.get(), 1);
    CHECK(cached1_before_ok > 0);
    const std::vector<int32_t> req_ok = {4, 2};
    const ResizeObs r_ok = resize_layers(f.ctx.get(), f.layers, req_ok);
    log_resize("recovered_growth_4_2", req_ok, r_ok);
    CHECK(r_ok.rc == 0);
    CHECK(r_ok.width_before == 2 && r_ok.width_after == 4);
    CHECK(r_ok.bytes_before == initial_bytes);
    CHECK(r_ok.bytes_after >= r_ok.bytes_before);
    CHECK(r_ok.gen_after > r_ok.gen_before);
    CHECK(r_ok.layer_gen_after[0] > r_ok.layer_gen_before[0]);
    CHECK(r_ok.layer_gen_after[1] == r_ok.layer_gen_before[1]);
    CHECK(r_ok.pool_after == 0 && r_ok.full_after == 0);
    CHECK(r_ok.mapped_after == 0 && r_ok.paging_mapped_after == 0);
    CHECK(r_ok.chunks_after == -1);
    CHECK(llama_moe_layer_cached_experts(f.ctx.get(), 0) >= 0 &&
          llama_moe_layer_cached_experts(f.ctx.get(), 0) <= 4);
    CHECK(llama_moe_layer_cached_experts(f.ctx.get(), 1) == cached1_before_ok);
    CHECK(llama_moe_window_width(f.ctx.get()) == 4);
    CHECK(llama_moe_window_bytes(f.ctx.get()) == r_ok.bytes_after);
    CHECK(llama_moe_window_generation(f.ctx.get()) == r_ok.gen_after);

    // Fault-free continuation after recovery, compared against plain control.
    d = decode_tokens(f.ctx.get(), &cur, 1);
    log_decode("after_recovered_partial_decode", d, f.ctx.get());
    CHECK(d.rc == 0 && d.token >= 0);
    CHECK(d.unique_after >= d.unique_before);
    CHECK(d.miss_after >= d.miss_before);

    CHECK(match_control(plain, 3, d));
    CHECK(llama_moe_window_width(f.ctx.get()) == 4);
    CHECK(llama_moe_window_bytes(f.ctx.get()) == r_ok.bytes_after);
    CHECK(llama_moe_window_generation(f.ctx.get()) == r_ok.gen_after);
    cur = d.token;

    d = decode_tokens(f.ctx.get(), &cur, 1);
    log_decode("after_recovered_partial_decode2", d, f.ctx.get());
    CHECK(d.rc == 0 && d.token >= 0);
    CHECK(d.unique_after >= d.unique_before);
    CHECK(d.miss_after >= d.miss_before);

    CHECK(match_control(plain, 4, d));
}

static bool file_readable(const std::string & path) {
    FILE * fp = std::fopen(path.c_str(), "rb");
    if (!fp) return false;
    std::fclose(fp);
    return true;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s <model.gguf> <experts_dir>\n", argv[0]);
        return 2;
    }
    const char * model_path = argv[1];
    const char * experts_dir = argv[2];
    const std::string manifest = std::string(experts_dir) + "/manifest.json";
    if (!file_readable(model_path) || !file_readable(manifest)) {
        std::printf("SKIP: partial-resize fixture not available: %s / %s\n",
                    model_path, manifest.c_str());
        return 77;
    }

    BackendGuard backend;

    {
        setup_env(2, 1);
        Fixture probe = load_fixture(model_path, experts_dir);
        CHECK(probe.ok());
        if (!probe.ok()) {
            std::fprintf(stderr, "RESULT: FAIL (model load)\n");
            return 1;
        }
        std::printf("FIXTURE arch=%s layers=%d n_expert=%d n_used=%d dynamic_arch=%d\n",
                    probe.arch.c_str(), probe.layers, probe.n_expert, probe.n_used,
                    (int) probe.dynamic_arch);
        if (!probe.dynamic_arch || probe.layers != 2) {
            std::printf("SKIP: partial-resize test requires the 2-layer qwen35moe dynamic fixture\n");
            return 77;
        }
    }

    const std::vector<llama_token> plain = collect_plain_control(model_path, experts_dir, 6);
    const std::vector<llama_token> expected_prefix = {29, 9, 2, 17, 12};
    CHECK(plain.size() >= expected_prefix.size());
    if (plain.size() >= expected_prefix.size()) {
        for (size_t i = 0; i < expected_prefix.size(); ++i) {
            CHECK(plain[i] == expected_prefix[i]);
        }
    }
    run_no_fault_partial_control(model_path, experts_dir, plain);
    run_injected_partial_failure(model_path, experts_dir, plain);

    if (g_failures != 0) {
        std::fprintf(stderr, "RESULT: FAIL checks=%d failures=%d\n", g_checks, g_failures);
        return 1;
    }
    std::printf("RESULT: PASS checks=%d failures=0\n", g_checks);
    return 0;
}
