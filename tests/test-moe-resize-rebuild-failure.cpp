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

#ifndef _WIN32
#include <unistd.h>
extern char ** environ;
#endif

namespace {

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

struct BackendGuard {
    BackendGuard() {
        ggml_backend_load_all();
        llama_backend_init();
    }
    ~BackendGuard() { llama_backend_free(); }
    BackendGuard(const BackendGuard &) = delete;
    BackendGuard & operator=(const BackendGuard &) = delete;
};

struct Fixture {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    std::string arch;
    int32_t layers = 0;
    int32_t n_expert = 0;
    int32_t n_used = 0;

    Fixture() = default;
    ~Fixture() {
        if (ctx) llama_free(ctx);
        if (model) llama_model_free(model);
    }
    Fixture(const Fixture &) = delete;
    Fixture & operator=(const Fixture &) = delete;
    bool ok() const { return model != nullptr && ctx != nullptr; }
};

bool file_exists(const char * path) {
    struct stat st = {};
    return path && stat(path, &st) == 0 && S_ISREG(st.st_mode);
}

bool env_is_one(const char * name) {
    const char * v = std::getenv(name);
    return v && std::strcmp(v, "1") == 0;
}

void set_env(const char * name, const char * value) {
    if (setenv(name, value, 1) != 0) {
        std::fprintf(stderr, "FAIL setenv(%s=%s): %s\n", name, value, std::strerror(errno));
        ++g_fail;
    }
}

void clear_moe_env() {
#ifndef _WIN32
    std::vector<std::string> names;
    for (char ** e = environ; e && *e; ++e) {
        const char * eq = std::strchr(*e, '=');
        if (!eq) continue;
        const size_t n = (size_t) (eq - *e);
        if ((n >= 10 && std::strncmp(*e, "LLAMA_MOE_", 10) == 0) ||
            (n >= 6 && std::strncmp(*e, "Q4_IO_", 6) == 0)) {
            names.emplace_back(*e, n);
        }
    }
    for (const auto & name : names) unsetenv(name.c_str());
#endif
}

// ownership_group is pinned explicitly for the dynamic fixture: 2 layers in
// one group makes every rebuilt request a full-window rebuild (non-atomic).
void setup_env(bool dynamic_window, int ownership_group) {
    clear_moe_env();
    set_env("LLAMA_MOE_DECODE_WINDOW", "4");
    set_env("LLAMA_MOE_DYNAMIC_WINDOW", dynamic_window ? "1" : "0");
    set_env("LLAMA_MOE_LOOKAHEAD_PREFETCH", "0");
    set_env("LLAMA_MOE_LOOKAHEAD_ADAPTIVE", "0");
    set_env("LLAMA_MOE_IO_THREADS", "2");
    set_env("LLAMA_MOE_WINDOW_MAX_ROWS", "1");
    set_env("LLAMA_MOE_LIVE_UNION", "0");
    set_env("LLAMA_MOE_SHARED_DECODE", "0");
    set_env("LLAMA_MOE_EXPERT_READY", "0");
    if (ownership_group > 0) {
        const std::string v = std::to_string(ownership_group);
        set_env("LLAMA_MOE_OWNERSHIP_GROUP", v.c_str());
    }
}

void load_fixture(Fixture & f, const char * model_path, const char * experts_dir) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    mp.use_mmap = false;
    mp.use_extra_bufts = false;
    mp.moe_experts_path = experts_dir;
    mp.moe_slot_bank = 4;

    f.model = llama_model_load_from_file(model_path, mp);
    if (!f.model) {
        std::fprintf(stderr, "ERROR: failed to load model %s with experts %s\n",
                     model_path, experts_dir);
        return;
    }

    char buf[128] = {0};
    if (llama_model_meta_val_str(f.model, "general.architecture", buf, sizeof(buf)) > 0) {
        f.arch = buf;
    }
    f.layers = llama_model_n_layer(f.model);
    f.n_expert = llama_model_n_expert(f.model);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 64;
    cp.n_batch = 4;
    cp.n_ubatch = 4;
    cp.n_threads = 2;
    cp.n_threads_batch = 2;
    cp.offload_kqv = false;
    cp.op_offload = false;
    f.ctx = llama_init_from_model(f.model, cp);
    if (!f.ctx) {
        std::fprintf(stderr, "ERROR: failed to create context for %s\n", model_path);
        return;
    }
    f.n_used = llama_n_expert_used(f.ctx);
}

struct DecodeObs {
    int32_t rc = -1;
    llama_token token = -1;
    uint64_t logits_hash = 0;
    int64_t unique_before = 0;
    int64_t unique_after = 0;
    int64_t miss_before = 0;
    int64_t miss_after = 0;
};

DecodeObs decode_tokens(llama_context * ctx, const llama_token * toks, int n_tokens) {
    DecodeObs o;
    o.unique_before = llama_moe_total_unique(ctx);
    o.miss_before = llama_moe_total_miss(ctx);
    llama_batch batch = llama_batch_get_one(const_cast<llama_token *>(toks), n_tokens);
    o.rc = llama_decode(ctx, batch);
    o.unique_after = llama_moe_total_unique(ctx);
    o.miss_after = llama_moe_total_miss(ctx);
    if (o.rc != 0) return o;

    const int32_t kvocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    if (kvocab != 32) {
        std::fprintf(stderr, "Expected a 32-token fixture vocabulary, got %d\n", (int) kvocab);
        o.rc = -1;
        return o;
    }
    const float * logits = llama_get_logits_ith(ctx, -1);
    if (!logits) {
        o.token = -1;
        o.rc = -1;
        return o;
    }
    float best = -std::numeric_limits<float>::infinity();
    for (int32_t i = 0; i < kvocab; ++i) {
        const float v = logits[(size_t) i];
        if (!std::isfinite(v)) {
            o.token = -1;
            o.rc = -1;
            return o;
        }
        uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        for (int b = 0; b < 4; ++b) {
            o.logits_hash ^= (bits >> (8 * b)) & 0xffu;
            o.logits_hash *= 1099511628211ULL;
        }
        if (i == 0 || v > best) {
            best = v;
            o.token = (llama_token) i;
        }
    }
    return o;
}

void log_decode(const char * tag, const DecodeObs & o, const llama_context * ctx) {
    const int32_t layers = llama_model_n_layer(llama_get_model(ctx));
    std::printf("DECODE tag=%s rc=%d token=%d logits=%016llx du=%lld dm=%lld "
                "width=%d gen=%llu bytes=%zu pool=%zu full=%zu mapped=%zu "
                "paging_mapped=%zu chunks=%d cached=",
                tag, (int) o.rc, (int) o.token, (unsigned long long) o.logits_hash,
                (long long) (o.unique_after - o.unique_before),
                (long long) (o.miss_after - o.miss_before),
                (int) llama_moe_window_width(ctx),
                (unsigned long long) llama_moe_window_generation(ctx),
                llama_moe_window_bytes(ctx), llama_moe_pool_bytes(ctx),
                llama_moe_pressure_full_bytes(ctx), llama_moe_chunk_mapped_bytes(ctx),
                llama_moe_chunk_paging_mapped_bytes(ctx),
                (int) llama_moe_chunk_resident_chunks(ctx));
    for (int32_t il = 0; il < layers; ++il) {
        std::printf("%s%d", il ? "," : "[", (int) llama_moe_layer_cached_experts(ctx, il));
    }
    std::printf("]\n");
    std::fflush(stdout);
}

struct ResizeObs {
    int32_t rc = -1;
    int32_t width_before = 0;
    int32_t width_after = 0;
    size_t bytes_before = 0;
    size_t bytes_after = 0;
    uint64_t gen_before = 0;
    uint64_t gen_after = 0;
    size_t pool_after = 0;
    size_t full_after = 0;
    size_t mapped_after = 0;
    size_t paging_mapped_after = 0;
    int32_t chunks_after = 0;
    std::vector<uint64_t> layer_gen_before;
    std::vector<uint64_t> layer_gen_after;
    std::vector<int32_t> cached_before;
    std::vector<int32_t> cached_after;
};

ResizeObs resize_layers(llama_context * ctx, int32_t layers, const std::vector<int32_t> & req) {
    ResizeObs o;
    o.width_before = llama_moe_window_width(ctx);
    o.bytes_before = llama_moe_window_bytes(ctx);
    o.gen_before = llama_moe_window_generation(ctx);
    o.layer_gen_before.resize((size_t) layers);
    o.cached_before.resize((size_t) layers);
    for (int32_t il = 0; il < layers; ++il) {
        o.layer_gen_before[(size_t) il] = llama_moe_layer_generation(ctx, il);
        o.cached_before[(size_t) il] = llama_moe_layer_cached_experts(ctx, il);
    }
    o.rc = llama_moe_resize_window_layers(ctx, req.empty() ? nullptr : req.data(),
                                          (int32_t) req.size());
    o.width_after = llama_moe_window_width(ctx);
    o.bytes_after = llama_moe_window_bytes(ctx);
    o.gen_after = llama_moe_window_generation(ctx);
    o.pool_after = llama_moe_pool_bytes(ctx);
    o.full_after = llama_moe_pressure_full_bytes(ctx);
    o.mapped_after = llama_moe_chunk_mapped_bytes(ctx);
    o.paging_mapped_after = llama_moe_chunk_paging_mapped_bytes(ctx);
    o.chunks_after = llama_moe_chunk_resident_chunks(ctx);
    o.layer_gen_after.resize((size_t) layers);
    o.cached_after.resize((size_t) layers);
    for (int32_t il = 0; il < layers; ++il) {
        o.layer_gen_after[(size_t) il] = llama_moe_layer_generation(ctx, il);
        o.cached_after[(size_t) il] = llama_moe_layer_cached_experts(ctx, il);
    }
    return o;
}

void log_resize(const char * tag, const std::vector<int32_t> & req, const ResizeObs & o) {
    std::printf("RESIZE tag=%s n=%zu req=", tag, req.size());
    for (size_t i = 0; i < req.size(); ++i) {
        std::printf("%s%d", i ? "," : "[", (int) req[(size_t) i]);
    }
    std::printf("%s rc=%d width=%d->%d bytes=%zu->%zu gen=%llu->%llu layer_gen=",
                req.empty() ? "[]" : "]", o.rc, (int) o.width_before, (int) o.width_after,
                o.bytes_before, o.bytes_after,
                (unsigned long long) o.gen_before, (unsigned long long) o.gen_after);
    for (size_t i = 0; i < o.layer_gen_before.size(); ++i) {
        std::printf("%s%llu->%llu", i ? "," : "[",
                    (unsigned long long) o.layer_gen_before[i],
                    (unsigned long long) o.layer_gen_after[i]);
    }
    std::printf("] cached=");
    for (size_t i = 0; i < o.cached_before.size(); ++i) {
        std::printf("%s%d->%d", i ? "," : "[",
                    (int) o.cached_before[i], (int) o.cached_after[i]);
    }
    std::printf("] pool=%zu full=%zu mapped=%zu paging_mapped=%zu chunks=%d\n",
                o.pool_after, o.full_after, o.mapped_after, o.paging_mapped_after,
                (int) o.chunks_after);
    std::fflush(stdout);
}

bool token_matches(const char * tag, const DecodeObs & d,
                   llama_token want_token, uint64_t want_hash) {
    if (d.token != want_token) {
        std::fprintf(stderr, "FAIL tag=%s token=%d expected=%d (hash=%016llx expected=%016llx)\n",
                     tag, (int) d.token, (int) want_token,
                     (unsigned long long) d.logits_hash, (unsigned long long) want_hash);
        return false;
    }
    if (d.logits_hash != want_hash) {
        std::fprintf(stderr, "FAIL tag=%s hash=%016llx expected=%016llx\n",
                     tag, (unsigned long long) d.logits_hash, (unsigned long long) want_hash);
        return false;
    }
    return true;
}

void check_dynamic_initial(const Fixture & f) {
    CHECK(f.arch == "qwen35moe", "arch=%s", f.arch.c_str());
    CHECK(f.layers == 2, "layers=%d", (int) f.layers);
    CHECK(f.n_expert == 4, "n_expert=%d", (int) f.n_expert);
    CHECK(f.n_used == 2, "n_used=%d", (int) f.n_used);
    CHECK(llama_moe_window_width(f.ctx) == 4, "width=%d", (int) llama_moe_window_width(f.ctx));
    CHECK(llama_moe_window_bytes(f.ctx) == 2 * 4 * 12288,
          "bytes=%zu expected=%zu", llama_moe_window_bytes(f.ctx), (size_t) (2 * 4 * 12288));
    CHECK(llama_moe_window_generation(f.ctx) == 0,
          "gen=%llu", (unsigned long long) llama_moe_window_generation(f.ctx));
    CHECK(llama_moe_chunk_resident_chunks(f.ctx) == -1,
          "chunks=%d", (int) llama_moe_chunk_resident_chunks(f.ctx));
    CHECK(llama_moe_chunk_mapped_bytes(f.ctx) == llama_moe_chunk_paging_mapped_bytes(f.ctx),
          "mapped=%zu paging_mapped=%zu",
          llama_moe_chunk_mapped_bytes(f.ctx), llama_moe_chunk_paging_mapped_bytes(f.ctx));
    CHECK(llama_moe_chunk_mapped_bytes(f.ctx) == 0, "mapped=%zu",
          llama_moe_chunk_mapped_bytes(f.ctx));
    CHECK(llama_moe_pool_bytes(f.ctx) == 0, "pool=%zu", llama_moe_pool_bytes(f.ctx));
    CHECK(llama_moe_pressure_full_bytes(f.ctx) == 0, "full=%zu",
          llama_moe_pressure_full_bytes(f.ctx));
    for (int32_t il = 0; il < f.layers; ++il) {
        CHECK(llama_moe_layer_generation(f.ctx, il) == 0, "layer=%d gen=%llu",
              (int) il, (unsigned long long) llama_moe_layer_generation(f.ctx, il));
    }
}

// Control sequence on the 2-layer qwen35moe dynamic fixture without resizing.
void run_control(const char * model_path, const char * experts_dir, uint64_t (&hashes)[4]) {
    std::printf("MODE control\n");
    setup_env(true, 2);
    Fixture f;
    load_fixture(f, model_path, experts_dir);
    CHECK(f.ok(), "model/context load failed");
    if (!f.ok()) return;
    check_dynamic_initial(f);

    const llama_token prompt[2] = {1, 2};
    DecodeObs d = decode_tokens(f.ctx, prompt, 2);
    log_decode("control_prompt", d, f.ctx);
    CHECK(d.rc == 0 && d.token >= 0, "prompt rc=%d token=%d", (int) d.rc, (int) d.token);
    hashes[0] = d.logits_hash;
    CHECK(d.token == 7,
          "unexpected control prompt output");
    CHECK(d.unique_after == d.unique_before + 7, "du=%lld expected=7",
          (long long) (d.unique_after - d.unique_before));
    CHECK(d.miss_after == d.miss_before + 7, "dm=%lld expected=7",
          (long long) (d.miss_after - d.miss_before));
    CHECK(llama_moe_layer_cached_experts(f.ctx, 0) > 0, "layer 0 cached=%d",
          (int) llama_moe_layer_cached_experts(f.ctx, 0));
    CHECK(llama_moe_layer_cached_experts(f.ctx, 1) > 0, "layer 1 cached=%d",
          (int) llama_moe_layer_cached_experts(f.ctx, 1));

    const llama_token want_tokens[3] = {10, 4, 7};
    llama_token cur = d.token;
    for (int step = 0; step < 3; ++step) {
        d = decode_tokens(f.ctx, &cur, 1);
        const std::string tag = "control_step" + std::to_string(step + 1);
        log_decode(tag.c_str(), d, f.ctx);
        CHECK(d.rc == 0 && d.token >= 0, "step=%d rc=%d token=%d",
              step, (int) d.rc, (int) d.token);
        hashes[step + 1] = d.logits_hash;
        CHECK(d.token == want_tokens[step],
              "control token mismatch step=%d", step);
        CHECK(d.unique_after >= d.unique_before, "unique regressed at step=%d", step);
        CHECK(d.miss_after >= d.miss_before, "miss regressed at step=%d", step);
        CHECK(d.unique_after >= d.miss_after, "unique < miss at step=%d", step);
        CHECK(llama_moe_window_width(f.ctx) == 4, "width changed at step=%d", step);
        CHECK(llama_moe_window_bytes(f.ctx) == 2 * 4 * 12288, "bytes changed at step=%d", step);
        cur = d.token;
    }
}

// Isolated process: external LLAMA_MOE_TEST_FAIL_ARENA_RESIZE=1 makes the
// real full-window allocation throw after production already released the old
// window. Assert bank-only fallback, byte/generation accounting, next decode,
// then recover the dynamic window and verify the subsequent token.
void run_fail_full(const char * model_path, const char * experts_dir, const uint64_t (&hashes)[4]) {
    std::printf("MODE fail-full\n");
    setup_env(true, 2);
    set_env("LLAMA_MOE_TEST_FAIL_ARENA_RESIZE", "1");
    Fixture f;
    load_fixture(f, model_path, experts_dir);
    CHECK(f.ok(), "model/context load failed");
    if (!f.ok()) return;
    check_dynamic_initial(f);

    const llama_token prompt[2] = {1, 2};
    DecodeObs d = decode_tokens(f.ctx, prompt, 2);
    log_decode("fail_prompt", d, f.ctx);
    CHECK(d.rc == 0 && d.token >= 0, "prompt rc=%d token=%d", (int) d.rc, (int) d.token);
    CHECK(token_matches("fail_prompt", d, 7, hashes[0]),
          "unexpected fail prompt output");
    CHECK(llama_moe_layer_cached_experts(f.ctx, 0) > 0, "layer 0 cached before failure=%d",
          (int) llama_moe_layer_cached_experts(f.ctx, 0));
    CHECK(llama_moe_layer_cached_experts(f.ctx, 1) > 0, "layer 1 cached before failure=%d",
          (int) llama_moe_layer_cached_experts(f.ctx, 1));

    llama_token cur = d.token;
    d = decode_tokens(f.ctx, &cur, 1);
    log_decode("fail_step1", d, f.ctx);
    CHECK(d.rc == 0 && token_matches("fail_step1", d, 10, hashes[1]),
          "step1 rc=%d token=%d", (int) d.rc, (int) d.token);
    cur = d.token;

    CHECK(env_is_one("LLAMA_MOE_TEST_FAIL_ARENA_RESIZE"),
          "fault injection env must stay set before resize");
    const std::vector<int32_t> req = {2, 2};
    const ResizeObs r = resize_layers(f.ctx, f.layers, req);
    log_resize("fail_full_window_rebuild", req, r);
    CHECK(r.rc == -1, "full rebuild failure rc=%d expected=-1", (int) r.rc);
    CHECK(r.width_before == 4 && r.width_after == 0,
          "width=%d->%d expected 4->0", (int) r.width_before, (int) r.width_after);
    CHECK(r.bytes_before == 2 * 4 * 12288 && r.bytes_after == 0,
          "bytes=%zu->%zu expected %zu->0", r.bytes_before, r.bytes_after,
          (size_t) (2 * 4 * 12288));
    CHECK(r.gen_after == r.gen_before + 1,
          "gen=%llu->%llu expected +1",
          (unsigned long long) r.gen_before, (unsigned long long) r.gen_after);
    for (int32_t il = 0; il < f.layers; ++il) {
        CHECK(r.layer_gen_after[(size_t) il] == r.layer_gen_before[(size_t) il] + 1,
              "layer=%d gen=%llu->%llu expected +1", (int) il,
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
    CHECK(llama_moe_window_width(f.ctx) == 0, "post-fail width=%d",
          (int) llama_moe_window_width(f.ctx));
    CHECK(llama_moe_window_bytes(f.ctx) == 0, "post-fail bytes=%zu",
          llama_moe_window_bytes(f.ctx));

    unsetenv("LLAMA_MOE_TEST_FAIL_ARENA_RESIZE");

    // Next decode runs on the shared bank fallback.
    d = decode_tokens(f.ctx, &cur, 1);
    log_decode("fail_fallback_next_decode", d, f.ctx);
    CHECK(d.rc == 0 && d.token >= 0, "fallback decode rc=%d token=%d", (int) d.rc, (int) d.token);
    CHECK(token_matches("fail_fallback_next_decode", d, 4, hashes[2]),
          "fallback next token/hash mismatch");
    CHECK(d.unique_after == d.unique_before + 4, "fallback du=%lld expected=4",
          (long long) (d.unique_after - d.unique_before));
    CHECK(d.miss_after == d.miss_before + 4, "fallback dm=%lld expected=4",
          (long long) (d.miss_after - d.miss_before));
    CHECK(llama_moe_window_width(f.ctx) == 0, "width after fallback decode=%d",
          (int) llama_moe_window_width(f.ctx));
    CHECK(llama_moe_window_generation(f.ctx) == r.gen_after, "gen changed after fallback decode");
    CHECK(llama_moe_window_bytes(f.ctx) == 0, "bytes after fallback decode=%zu",
          llama_moe_window_bytes(f.ctx));
    cur = d.token;

    // Recover from the failed bank-only state back to a full dynamic window.
    const std::vector<int32_t> recover = {4, 4};
    const ResizeObs rr = resize_layers(f.ctx, f.layers, recover);
    log_resize("fail_fallback_recover", recover, rr);
    CHECK(rr.rc == 0, "recover rc=%d expected=0", (int) rr.rc);
    CHECK(rr.width_before == 0 && rr.width_after == 4,
          "recover width=%d->%d expected 0->4", (int) rr.width_before, (int) rr.width_after);
    CHECK(rr.bytes_before == 0 && rr.bytes_after == 2 * 4 * 12288,
          "recover bytes=%zu->%zu expected 0->%zu", rr.bytes_before, rr.bytes_after,
          (size_t) (2 * 4 * 12288));
    CHECK(rr.gen_after == rr.gen_before + 1,
          "recover gen=%llu->%llu expected +1",
          (unsigned long long) rr.gen_before, (unsigned long long) rr.gen_after);
    for (int32_t il = 0; il < f.layers; ++il) {
        CHECK(rr.layer_gen_after[(size_t) il] == rr.layer_gen_before[(size_t) il] + 1,
              "recover layer=%d gen not advanced", (int) il);
        CHECK(rr.cached_after[(size_t) il] == 0, "recover layer=%d cached=%d expected=0",
              (int) il, (int) rr.cached_after[(size_t) il]);
    }
    CHECK(rr.pool_after == 0 && rr.full_after == 0 && rr.mapped_after == 0 &&
          rr.paging_mapped_after == 0 && rr.chunks_after == -1,
          "recover ancillary counters pool=%zu full=%zu mapped=%zu paging=%zu chunks=%d",
          rr.pool_after, rr.full_after, rr.mapped_after, rr.paging_mapped_after,
          (int) rr.chunks_after);

    d = decode_tokens(f.ctx, &cur, 1);
    log_decode("fail_recover_next_decode", d, f.ctx);
    CHECK(d.rc == 0 && d.token >= 0, "recover decode rc=%d token=%d", (int) d.rc, (int) d.token);
    CHECK(token_matches("fail_recover_next_decode", d, 7, hashes[3]),
          "recover next token/hash mismatch");
    CHECK(d.unique_after == d.unique_before + 4, "recover du=%lld expected=4",
          (long long) (d.unique_after - d.unique_before));
    CHECK(d.miss_after == d.miss_before + 4, "recover dm=%lld expected=4",
          (long long) (d.miss_after - d.miss_before));
    CHECK(llama_moe_window_width(f.ctx) == 4, "width after recover decode=%d",
          (int) llama_moe_window_width(f.ctx));
    CHECK(llama_moe_window_bytes(f.ctx) == 2 * 4 * 12288, "bytes after recover decode=%zu",
          llama_moe_window_bytes(f.ctx));
    CHECK(llama_moe_window_generation(f.ctx) == rr.gen_after, "gen changed after recover decode");
}

// Negative control: the identical full-window rebuild request succeeds when
// fault injection is absent, proving the failure path above is injection-driven.
void run_negative(const char * model_path, const char * experts_dir, const uint64_t (&hashes)[4]) {
    std::printf("MODE negative\n");
    setup_env(true, 2);
    CHECK(!env_is_one("LLAMA_MOE_TEST_FAIL_ARENA_RESIZE"),
          "negative mode must run without LLAMA_MOE_TEST_FAIL_ARENA_RESIZE=1");
    Fixture f;
    load_fixture(f, model_path, experts_dir);
    CHECK(f.ok(), "model/context load failed");
    if (!f.ok()) return;
    check_dynamic_initial(f);

    const llama_token prompt[2] = {1, 2};
    DecodeObs d = decode_tokens(f.ctx, prompt, 2);
    log_decode("negative_prompt", d, f.ctx);
    CHECK(d.rc == 0 && token_matches("negative_prompt", d, 7, hashes[0]),
          "negative prompt rc=%d token=%d", (int) d.rc, (int) d.token);
    llama_token cur = d.token;
    d = decode_tokens(f.ctx, &cur, 1);
    log_decode("negative_step1", d, f.ctx);
    CHECK(d.rc == 0 && token_matches("negative_step1", d, 10, hashes[1]),
          "negative step1 rc=%d token=%d", (int) d.rc, (int) d.token);
    cur = d.token;

    const std::vector<int32_t> req = {2, 2};
    const ResizeObs r = resize_layers(f.ctx, f.layers, req);
    log_resize("negative_full_window_rebuild", req, r);
    CHECK(r.rc == 0, "negative rebuild rc=%d expected=0", (int) r.rc);
    CHECK(r.width_before == 4 && r.width_after == 2,
          "negative width=%d->%d expected 4->2", (int) r.width_before, (int) r.width_after);
    CHECK(r.bytes_before == 2 * 4 * 12288 && r.bytes_after == 2 * 2 * 12288,
          "negative bytes=%zu->%zu expected %zu->%zu", r.bytes_before, r.bytes_after,
          (size_t) (2 * 4 * 12288), (size_t) (2 * 2 * 12288));
    CHECK(r.gen_after == r.gen_before + 1,
          "negative gen=%llu->%llu expected +1",
          (unsigned long long) r.gen_before, (unsigned long long) r.gen_after);
    for (int32_t il = 0; il < f.layers; ++il) {
        CHECK(r.layer_gen_after[(size_t) il] == r.layer_gen_before[(size_t) il] + 1,
              "negative layer=%d gen not advanced", (int) il);
        CHECK(r.cached_after[(size_t) il] == 0, "negative layer=%d cached=%d expected=0",
              (int) il, (int) r.cached_after[(size_t) il]);
    }
    CHECK(r.pool_after == 0 && r.full_after == 0 && r.mapped_after == 0 &&
          r.paging_mapped_after == 0 && r.chunks_after == -1,
          "negative ancillary counters pool=%zu full=%zu mapped=%zu paging=%zu chunks=%d",
          r.pool_after, r.full_after, r.mapped_after, r.paging_mapped_after,
          (int) r.chunks_after);

    d = decode_tokens(f.ctx, &cur, 1);
    log_decode("negative_next_decode", d, f.ctx);
    CHECK(d.rc == 0 && token_matches("negative_next_decode", d, 4, hashes[2]),
          "negative next token/hash mismatch rc=%d token=%d", (int) d.rc, (int) d.token);
    CHECK(d.unique_after == d.unique_before + 4, "negative du=%lld expected=4",
          (long long) (d.unique_after - d.unique_before));
    CHECK(d.miss_after == d.miss_before + 4, "negative dm=%lld expected=4",
          (long long) (d.miss_after - d.miss_before));
    CHECK(llama_moe_window_width(f.ctx) == 2, "negative width after decode=%d",
          (int) llama_moe_window_width(f.ctx));
    CHECK(llama_moe_window_bytes(f.ctx) == 2 * 2 * 12288, "negative bytes after decode=%zu",
          llama_moe_window_bytes(f.ctx));
    CHECK(llama_moe_window_generation(f.ctx) == r.gen_after,
          "negative gen changed after decode");
}

// Static T0031 qwen3moe fixture: dynamic resize must be rejected with state
// unchanged and normal bank-only generation still works.
void run_static(const char * model_path, const char * experts_dir) {
    std::printf("MODE static\n");
    setup_env(true, 0);
    CHECK(!env_is_one("LLAMA_MOE_TEST_FAIL_ARENA_RESIZE"),
          "static mode must run without LLAMA_MOE_TEST_FAIL_ARENA_RESIZE=1");
    Fixture f;
    load_fixture(f, model_path, experts_dir);
    CHECK(f.ok(), "model/context load failed");
    if (!f.ok()) return;

    CHECK(f.arch == "qwen3moe", "arch=%s", f.arch.c_str());
    CHECK(f.layers == 1, "layers=%d", (int) f.layers);
    CHECK(f.n_expert == 4, "n_expert=%d", (int) f.n_expert);
    CHECK(f.n_used == 2, "n_used=%d", (int) f.n_used);
    CHECK(llama_moe_window_width(f.ctx) == 4, "width=%d",
          (int) llama_moe_window_width(f.ctx));
    CHECK(llama_moe_window_bytes(f.ctx) == 0, "bytes=%zu expected=0",
          llama_moe_window_bytes(f.ctx));
    CHECK(llama_moe_window_generation(f.ctx) == 0, "gen=%llu expected=0",
          (unsigned long long) llama_moe_window_generation(f.ctx));
    CHECK(llama_moe_chunk_resident_chunks(f.ctx) == -1, "chunks=%d",
          (int) llama_moe_chunk_resident_chunks(f.ctx));
    CHECK(llama_moe_chunk_mapped_bytes(f.ctx) == llama_moe_chunk_paging_mapped_bytes(f.ctx),
          "mapped=%zu paging=%zu", llama_moe_chunk_mapped_bytes(f.ctx),
          llama_moe_chunk_paging_mapped_bytes(f.ctx));
    CHECK(llama_moe_pool_bytes(f.ctx) == 0, "pool=%zu", llama_moe_pool_bytes(f.ctx));
    CHECK(llama_moe_pressure_full_bytes(f.ctx) == 0, "full=%zu",
          llama_moe_pressure_full_bytes(f.ctx));
    CHECK(llama_moe_layer_generation(f.ctx, 0) == 0, "layer_gen=%llu",
          (unsigned long long) llama_moe_layer_generation(f.ctx, 0));

    const llama_token prompt[2] = {1, 2};
    DecodeObs d = decode_tokens(f.ctx, prompt, 2);
    log_decode("static_prompt", d, f.ctx);
    CHECK(d.rc == 0 && d.token == 16, "static prompt rc=%d token=%d expected=16",
          (int) d.rc, (int) d.token);
    CHECK(d.unique_after == d.unique_before + 2, "static du=%lld expected=2",
          (long long) (d.unique_after - d.unique_before));
    CHECK(d.miss_after == d.miss_before + 2, "static dm=%lld expected=2",
          (long long) (d.miss_after - d.miss_before));
    llama_token cur = d.token;

    // Dynamic resize must be rejected for static qwen3moe and preserve state.
    const std::vector<int32_t> req = {0};
    const ResizeObs r = resize_layers(f.ctx, f.layers, req);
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
        // The static fixture's logits hash is not pinned for these steps; the
        // token and window state are the regression contract here.
        DecodeObs dd = decode_tokens(f.ctx, &cur, 1);
        const std::string tag = "static_step" + std::to_string(step + 1);
        log_decode(tag.c_str(), dd, f.ctx);
        CHECK(dd.rc == 0 && dd.token >= 0, "static step=%d rc=%d token=%d",
              step, (int) dd.rc, (int) dd.token);
        CHECK(dd.token == want_tokens[step], "static step=%d token=%d expected=%d",
              step, (int) dd.token, (int) want_tokens[step]);
        CHECK(llama_moe_window_width(f.ctx) == 4, "static width changed step=%d", step);
        CHECK(llama_moe_window_bytes(f.ctx) == 0, "static bytes changed step=%d", step);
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

    // Record a clean reference using this build and CPU. Drop the reference
    // context before reloading the same input for the isolated failure.
    uint64_t hashes[4] = {};
    if (mode == "negative" || mode == "fail-full") {
        run_control(model_path, experts_dir, hashes);
        if (g_fail) return 1;
    }
    if (mode == "control") {
        CHECK(!external_fail_env, "control must not inherit fault injection env");
        run_control(model_path, experts_dir, hashes);
    } else if (mode == "negative") {
        CHECK(!external_fail_env, "negative must not inherit fault injection env");
        run_negative(model_path, experts_dir, hashes);
    } else if (mode == "fail-full") {
        CHECK(external_fail_env,
              "fail-full requires isolated env LLAMA_MOE_TEST_FAIL_ARENA_RESIZE=1");
        run_fail_full(model_path, experts_dir, hashes);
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
