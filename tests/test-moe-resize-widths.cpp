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

#ifndef _WIN32
#include <unistd.h>
extern char ** environ;
#endif

namespace {

static int g_failures = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __func__, __LINE__, #cond); \
        ++g_failures; \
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
    llama_model * ptr = nullptr;
    ModelGuard() = default;
    ~ModelGuard() { if (ptr) llama_model_free(ptr); }
    ModelGuard(const ModelGuard &) = delete;
    ModelGuard & operator=(const ModelGuard &) = delete;
};

struct ContextGuard {
    llama_context * ptr = nullptr;
    ContextGuard() = default;
    ~ContextGuard() { if (ptr) llama_free(ptr); }
    ContextGuard(const ContextGuard &) = delete;
    ContextGuard & operator=(const ContextGuard &) = delete;
};

struct Fixture {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    std::string arch;
    int32_t layers = 0;
    int32_t n_expert = 0;
    int32_t n_used = 0;
    bool dynamic_arch = false;

    Fixture() = default;
    ~Fixture() {
        if (ctx) llama_free(ctx);
        if (model) llama_model_free(model);
    }
    Fixture(const Fixture &) = delete;
    Fixture & operator=(const Fixture &) = delete;
    Fixture(Fixture && o) noexcept : model(o.model), ctx(o.ctx), arch(std::move(o.arch)),
        layers(o.layers), n_expert(o.n_expert), n_used(o.n_used), dynamic_arch(o.dynamic_arch) {
        o.model = nullptr;
        o.ctx = nullptr;
    }
    Fixture & operator=(Fixture &&) = delete;
    bool ok() const { return model != nullptr && ctx != nullptr; }
};

static void clear_moe_env() {
#ifndef _WIN32
    std::vector<std::string> names;
    for (char ** e = environ; e && *e; ++e) {
        const char * eq = std::strchr(*e, '=');
        if (!eq) continue;
        const size_t n = (size_t) (eq - *e);
        if (n >= 10 && std::strncmp(*e, "LLAMA_MOE_", 10) == 0) {
            names.emplace_back(*e, n);
        } else if (n >= 5 && std::strncmp(*e, "Q4_IO_", 6) == 0) {
            names.emplace_back(*e, n);
        }
    }
    for (const auto & name : names) unsetenv(name.c_str());
#endif
}

static void setup_env(bool dynamic_window, int ownership_group) {
    clear_moe_env();
    setenv("LLAMA_MOE_DECODE_WINDOW", "4", 1);
    setenv("LLAMA_MOE_DYNAMIC_WINDOW", dynamic_window ? "1" : "0", 1);
    setenv("LLAMA_MOE_LOOKAHEAD_PREFETCH", "0", 1);
    setenv("LLAMA_MOE_IO_THREADS", "2", 1);
    setenv("LLAMA_MOE_WINDOW_MAX_ROWS", "1", 1);
    setenv("LLAMA_MOE_LIVE_UNION", "0", 1);
    setenv("LLAMA_MOE_SHARED_DECODE", "0", 1);
    setenv("LLAMA_MOE_EXPERT_READY", "0", 1);
    if (ownership_group > 0) {
        const std::string value = std::to_string(ownership_group);
        setenv("LLAMA_MOE_OWNERSHIP_GROUP", value.c_str(), 1);
    }
}

static Fixture load_fixture(const char * model_path, const char * experts_dir) {
    Fixture f;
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
        return f;
    }

    char buf[128] = {0};
    if (llama_model_meta_val_str(f.model, "general.architecture", buf, sizeof(buf)) > 0) {
        f.arch = buf;
    }
    f.layers = llama_model_n_layer(f.model);
    f.n_expert = llama_model_n_expert(f.model);
    f.dynamic_arch = (f.arch == "qwen35moe" || f.arch == "qwen4exp");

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
        return f;
    }
    f.n_used = llama_n_expert_used(f.ctx);
    return f;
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

static DecodeObs decode_tokens(llama_context * ctx, const llama_token * toks, int n_tokens) {
    DecodeObs o;
    o.unique_before = llama_moe_total_unique(ctx);
    o.miss_before = llama_moe_total_miss(ctx);
    llama_batch batch = llama_batch_get_one(const_cast<llama_token *>(toks), n_tokens);
    o.rc = llama_decode(ctx, batch);
    o.unique_after = llama_moe_total_unique(ctx);
    o.miss_after = llama_moe_total_miss(ctx);
    if (o.rc == 0) {
        const int32_t kVocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
        if (kVocab != 32) {
            std::fprintf(stderr, "Expected a 32-token fixture vocabulary, got %d\n", kVocab);
            o.rc = -1;
            return o;
        }
        const float * logits = llama_get_logits_ith(ctx, -1);
        if (logits) {
            float best = -std::numeric_limits<float>::infinity();
            for (int32_t i = 0; i < kVocab; ++i) {
                const float v = logits[(size_t) i];
                if (!std::isfinite(v)) {
                    o.token = -1;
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
        } else {
            o.token = -1;
        }
    }
    return o;
}

static void log_decode(const char * tag, const DecodeObs & o, const llama_context * ctx) {
    std::printf("DECODE tag=%s rc=%d token=%d logits=%016llx du=%lld dm=%lld "
                "width=%d gen=%llu bytes=%zu pool=%zu full=%zu mapped=%zu paging_mapped=%zu chunks=%d\n",
                tag, o.rc, (int) o.token, (unsigned long long) o.logits_hash,
                (long long) (o.unique_after - o.unique_before),
                (long long) (o.miss_after - o.miss_before),
                llama_moe_window_width(ctx),
                (unsigned long long) llama_moe_window_generation(ctx),
                llama_moe_window_bytes(ctx), llama_moe_pool_bytes(ctx),
                llama_moe_pressure_full_bytes(ctx), llama_moe_chunk_mapped_bytes(ctx),
                llama_moe_chunk_paging_mapped_bytes(ctx),
                llama_moe_chunk_resident_chunks(ctx));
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
};

static ResizeObs resize_layers(llama_context * ctx, int32_t layers, const std::vector<int32_t> & req) {
    ResizeObs o;
    o.width_before = llama_moe_window_width(ctx);
    o.bytes_before = llama_moe_window_bytes(ctx);
    o.gen_before = llama_moe_window_generation(ctx);
    o.layer_gen_before.resize((size_t) layers);
    for (int32_t il = 0; il < layers; ++il) {
        o.layer_gen_before[(size_t) il] = llama_moe_layer_generation(ctx, il);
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
    for (int32_t il = 0; il < layers; ++il) {
        o.layer_gen_after[(size_t) il] = llama_moe_layer_generation(ctx, il);
    }
    return o;
}

static void log_resize(const char * tag, const std::vector<int32_t> & req, const ResizeObs & o) {
    std::printf("RESIZE tag=%s n=%zu req=", tag, req.size());
    for (size_t i = 0; i < req.size(); ++i) {
        std::printf("%s%d", i ? "," : "[", req[(size_t) i]);
    }
    std::printf("%s rc=%d width=%d->%d bytes=%zu->%zu gen=%llu->%llu "
                "layer_gen=",
                req.empty() ? "[]" : "]", o.rc, o.width_before, o.width_after,
                o.bytes_before, o.bytes_after,
                (unsigned long long) o.gen_before, (unsigned long long) o.gen_after);
    for (size_t i = 0; i < o.layer_gen_before.size(); ++i) {
        std::printf("%s%llu->%llu", i ? "," : "[",
                    (unsigned long long) o.layer_gen_before[i],
                    (unsigned long long) o.layer_gen_after[i]);
    }
    std::printf("] pool=%zu full=%zu mapped=%zu paging_mapped=%zu chunks=%d\n",
                o.pool_after, o.full_after, o.mapped_after, o.paging_mapped_after, o.chunks_after);
    std::fflush(stdout);
}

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

// Static qwen3moe fixture: dynamic-window resize is structurally unsupported.
// Every request must return -1, preserve width/generation/bytes, and leave the
// next decode functional on the existing static/shared-bank window path.
static void run_static_rejection(const char * model_path, const char * experts_dir) {
    setup_env(true, 0);
    Fixture f = load_fixture(model_path, experts_dir);
    CHECK(f.ok());
    if (!f.ok()) return;
    std::printf("MODEL arch=%s layers=%d n_expert=%d n_used=%d dynamic_path=0\n",
                f.arch.c_str(), f.layers, f.n_expert, f.n_used);
    CHECK(f.layers == 1);
    CHECK(f.n_expert == 4);
    CHECK(f.n_used == 2);
    check_unsupported_metadata(f.ctx, f.layers);

    const llama_token prompt[2] = {1, 2};
    const DecodeObs d0 = decode_tokens(f.ctx, prompt, 2);
    log_decode("static_prompt", d0, f.ctx);
    CHECK(d0.rc == 0);
    CHECK(d0.token >= 0);
    CHECK(d0.unique_after == d0.unique_before + 2);
    CHECK(d0.miss_after == d0.miss_before + 2);
    CHECK(llama_moe_window_width(f.ctx) == 4);
    CHECK(llama_moe_window_bytes(f.ctx) == 0);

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
        const ResizeObs r = resize_layers(f.ctx, f.layers, requests[i]);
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
        const DecodeObs d = decode_tokens(f.ctx, &cur, 1);
        log_decode(("static_step" + std::to_string(step)).c_str(), d, f.ctx);
        CHECK(d.rc == 0);
        CHECK(d.token >= 0);
        CHECK(d.unique_after >= d.unique_before);
        CHECK(d.miss_after >= d.miss_before);
        CHECK(d.unique_after >= d.miss_after);
        CHECK(llama_moe_window_width(f.ctx) == 4);
        CHECK(llama_moe_window_bytes(f.ctx) == 0);
        cur = d.token;
        seq.push_back(d.token);
    }
    const std::vector<llama_token> expected = {16, 31, 31, 31};
    std::printf("STATIC_RESULT tokens=");
    for (size_t i = 0; i < seq.size(); ++i) std::printf("%s%d", i ? "," : "", (int) seq[i]);
    std::printf(" failures=%d\n", g_failures);
    CHECK(seq == expected);
}

struct ControlTokens {
    std::vector<llama_token> tokens;
    std::vector<uint64_t> hashes;
};

static ControlTokens collect_control(const char * model_path, const char * experts_dir, int n_steps) {
    setup_env(true, 1);
    Fixture f = load_fixture(model_path, experts_dir);
    ControlTokens out;
    CHECK(f.ok());
    if (!f.ok()) return out;
    const llama_token prompt[2] = {1, 2};
    const DecodeObs d0 = decode_tokens(f.ctx, prompt, 2);
    log_decode("control_prompt", d0, f.ctx);
    CHECK(d0.rc == 0 && d0.token >= 0);
    out.tokens.push_back(d0.token);
    out.hashes.push_back(d0.logits_hash);
    llama_token cur = d0.token;
    for (int step = 1; step <= n_steps; ++step) {
        const DecodeObs d = decode_tokens(f.ctx, &cur, 1);
        log_decode(("control_step" + std::to_string(step)).c_str(), d, f.ctx);
        CHECK(d.rc == 0 && d.token >= 0);
        CHECK(d.unique_after >= d.unique_before);
        CHECK(d.miss_after >= d.miss_before);
        CHECK(d.unique_after >= d.miss_after);
        out.tokens.push_back(d.token);
        out.hashes.push_back(d.logits_hash);
        cur = d.token;
    }
    return out;
}

static bool match_control_token(const ControlTokens & ctl, size_t idx, const DecodeObs & d) {
    if (idx >= ctl.tokens.size()) {
        std::fprintf(stderr, "ERROR: control index %zu out of range\n", idx);
        return false;
    }
    if (d.token != ctl.tokens[idx]) {
        std::fprintf(stderr, "FAIL: token mismatch at %zu: got %d want %d (hash got %016llx want %016llx)\n",
                     idx, (int) d.token, (int) ctl.tokens[idx],
                     (unsigned long long) d.logits_hash, (unsigned long long) ctl.hashes[idx]);
        return false;
    }
    if (d.logits_hash != ctl.hashes[idx]) {
        std::fprintf(stderr, "FAIL: logits hash mismatch at %zu: got %016llx want %016llx\n",
                     idx, (unsigned long long) d.logits_hash,
                     (unsigned long long) ctl.hashes[idx]);
        return false;
    }
    return true;
}

// Two-layer qwen35moe fixture with LLAMA_MOE_DYNAMIC_WINDOW=1 and
// LLAMA_MOE_OWNERSHIP_GROUP=1: real per-layer dynamic arena lifecycle.
static void run_dynamic_algebra(const char * model_path, const char * experts_dir,
                                const ControlTokens & ctl) {
    setup_env(true, 1);
    Fixture f = load_fixture(model_path, experts_dir);
    CHECK(f.ok());
    if (!f.ok()) return;

    constexpr size_t kBytesPerSlot = 12288; // 3 families * 4096 B/expert for this fixture
    std::printf("MODEL arch=%s layers=%d n_expert=%d n_used=%d dynamic_path=%d\n",
                f.arch.c_str(), f.layers, f.n_expert, f.n_used, (int) f.dynamic_arch);
    CHECK(f.arch == "qwen35moe");
    CHECK(f.layers == 2);
    CHECK(f.n_expert == 4);
    CHECK(f.n_used == 2);
    CHECK(llama_moe_window_width(f.ctx) == 4);
    CHECK(llama_moe_window_bytes(f.ctx) == (size_t) f.layers * 4 * kBytesPerSlot);
    CHECK(llama_moe_window_generation(f.ctx) == 0);
    CHECK(llama_moe_chunk_resident_chunks(f.ctx) == -1);
    CHECK(llama_moe_chunk_mapped_bytes(f.ctx) == llama_moe_chunk_paging_mapped_bytes(f.ctx));
    CHECK(llama_moe_chunk_mapped_bytes(f.ctx) == 0);
    CHECK(llama_moe_pool_bytes(f.ctx) == 0);
    for (int32_t il = 0; il < f.layers; ++il) {
        CHECK(llama_moe_layer_generation(f.ctx, il) == 0);
    }

    size_t control_idx = 0;
    const llama_token prompt[2] = {1, 2};
    const DecodeObs d0 = decode_tokens(f.ctx, prompt, 2);
    log_decode("dynamic_prompt", d0, f.ctx);
    CHECK(d0.rc == 0 && d0.token >= 0);
    CHECK(d0.unique_after > d0.unique_before);
    CHECK(d0.miss_after > d0.miss_before);
    CHECK(d0.unique_after >= d0.miss_after);
    CHECK(match_control_token(ctl, control_idx++, d0));
    CHECK(llama_moe_layer_cached_experts(f.ctx, 0) > 0);
    CHECK(llama_moe_layer_cached_experts(f.ctx, 1) > 0);

    llama_token cur = d0.token;
    auto decode_and_match = [&](const char * tag) {
        const DecodeObs d = decode_tokens(f.ctx, &cur, 1);
        log_decode(tag, d, f.ctx);
        CHECK(d.rc == 0 && d.token >= 0);
        CHECK(d.unique_after >= d.unique_before);
        CHECK(d.miss_after >= d.miss_before);
        CHECK(d.unique_after >= d.miss_after);
        CHECK(llama_moe_chunk_resident_chunks(f.ctx) == -1);
        CHECK(llama_moe_chunk_mapped_bytes(f.ctx) == llama_moe_chunk_paging_mapped_bytes(f.ctx));
        if (!match_control_token(ctl, control_idx++, d)) ++g_failures;
        cur = d.token;
    };

    // 1) Unchanged request: no generation/layer-generation/byte movement.
    {
        const auto req = std::vector<int32_t>{4, 4};
        const ResizeObs r = resize_layers(f.ctx, f.layers, req);
        log_resize("unchanged_initial", req, r);
        CHECK(r.rc == 0);
        CHECK(r.width_after == 4);
        CHECK(r.bytes_after == 2 * 4 * kBytesPerSlot);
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
        const ResizeObs r = resize_layers(f.ctx, f.layers, req);
        log_resize("mixed_zero_active", req, r);
        CHECK(r.rc == -1);
        CHECK(r.width_after == 4);
        CHECK(r.bytes_after == 2 * 4 * kBytesPerSlot);
        CHECK(r.gen_after == r.gen_before);
        CHECK(r.layer_gen_after == r.layer_gen_before);
    }
    decode_and_match("after_mixed_zero_active");

    // 3) Wrong layer counts (short/long/null) and negative width: rejected.
    {
        const auto req1 = std::vector<int32_t>{4};
        const ResizeObs r1 = resize_layers(f.ctx, f.layers, req1);
        log_resize("wrong_count_short", req1, r1);
        CHECK(r1.rc == -1 && r1.width_after == 4 && r1.gen_after == r1.gen_before);

        const auto req3 = std::vector<int32_t>{4, 4, 4};
        const ResizeObs r3 = resize_layers(f.ctx, f.layers, req3);
        log_resize("wrong_count_long", req3, r3);
        CHECK(r3.rc == -1 && r3.width_after == 4 && r3.gen_after == r3.gen_before);

        const std::vector<int32_t> empty;
        const ResizeObs rn = resize_layers(f.ctx, f.layers, empty);
        log_resize("wrong_count_null", empty, rn);
        CHECK(rn.rc == -1 && rn.width_after == 4 && rn.gen_after == rn.gen_before);

        const auto reqn = std::vector<int32_t>{-1, 2};
        const ResizeObs rneg = resize_layers(f.ctx, f.layers, reqn);
        log_resize("negative_width", reqn, rneg);
        CHECK(rneg.rc == -1 && rneg.width_after == 4 && rneg.gen_after == rneg.gen_before);
    }
    decode_and_match("after_invalid_inputs");

    // 4) Lower bound: requested 1 clamps to n_expert_used=2 on both layers.
    {
        const auto req = std::vector<int32_t>{1, 1};
        const ResizeObs r = resize_layers(f.ctx, f.layers, req);
        log_resize("lower_clamp", req, r);
        CHECK(r.rc == 0);
        CHECK(r.width_before == 4 && r.width_after == 2);
        CHECK(r.bytes_after == 2 * 2 * kBytesPerSlot);
        CHECK(r.gen_after == r.gen_before + 1);
        for (int32_t il = 0; il < f.layers; ++il) {
            CHECK(r.layer_gen_after[(size_t) il] == r.layer_gen_before[(size_t) il] + 1);
        }
    }
    decode_and_match("after_lower_clamp");

    // 5) Per-layer asymmetric widths [4,2], layer 1 untouched (group=1):
    //    only layer 0 generation advances and layer 1 cached experts survive.
    {
        const int32_t cached_l0_before = llama_moe_layer_cached_experts(f.ctx, 0);
        const int32_t cached_l1_before = llama_moe_layer_cached_experts(f.ctx, 1);
        CHECK(cached_l0_before > 0 && cached_l1_before > 0);
        const auto req = std::vector<int32_t>{4, 2};
        const ResizeObs r = resize_layers(f.ctx, f.layers, req);
        log_resize("per_layer_4_2", req, r);
        CHECK(r.rc == 0);
        CHECK(r.width_after == 4); // max(4,2)
        CHECK(r.bytes_after == (4 + 2) * kBytesPerSlot); // algebraic sum = 6 slots
        CHECK(r.gen_after == r.gen_before + 1);
        CHECK(r.layer_gen_after[0] == r.layer_gen_before[0] + 1);
        CHECK(r.layer_gen_after[1] == r.layer_gen_before[1]); // untouched layer
        CHECK(llama_moe_layer_cached_experts(f.ctx, 0) == 0); // rebuilt layer
        CHECK(llama_moe_layer_cached_experts(f.ctx, 1) == cached_l1_before);
    }
    decode_and_match("after_per_layer_4_2");

    // 6) Unchanged [4,2]: no-op.
    {
        const auto req = std::vector<int32_t>{4, 2};
        const ResizeObs r = resize_layers(f.ctx, f.layers, req);
        log_resize("unchanged_4_2", req, r);
        CHECK(r.rc == 0);
        CHECK(r.width_after == 4);
        CHECK(r.bytes_after == (4 + 2) * kBytesPerSlot);
        CHECK(r.gen_after == r.gen_before);
        CHECK(r.layer_gen_after == r.layer_gen_before);
    }
    decode_and_match("after_unchanged_4_2");

    // 7) Upper bound: 2000 clamps to 1024 on both layers.
    {
        const auto req = std::vector<int32_t>{2000, 2000};
        const ResizeObs r = resize_layers(f.ctx, f.layers, req);
        log_resize("upper_clamp", req, r);
        CHECK(r.rc == 0);
        CHECK(r.width_after == 1024);
        CHECK(r.bytes_after == 2 * 1024 * kBytesPerSlot);
        CHECK(r.gen_after == r.gen_before + 1);
    }
    decode_and_match("after_upper_clamp");

    // 8) All-zero layers: success, return to shared pool/bank-only.
    {
        const auto req = std::vector<int32_t>{0, 0};
        const ResizeObs r = resize_layers(f.ctx, f.layers, req);
        log_resize("all_zero_fallback", req, r);
        CHECK(r.rc == 0);
        CHECK(r.width_before == 1024 && r.width_after == 0);
        CHECK(r.bytes_before == 2 * 1024 * kBytesPerSlot);
        CHECK(r.bytes_after == 0);
        CHECK(r.gen_after == r.gen_before + 1);
        for (int32_t il = 0; il < f.layers; ++il) {
            CHECK(r.layer_gen_after[(size_t) il] == r.layer_gen_before[(size_t) il] + 1);
            CHECK(llama_moe_layer_cached_experts(f.ctx, il) == 0);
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
        const ResizeObs r = resize_layers(f.ctx, f.layers, req);
        log_resize("mixed_zero_bank_only", req, r);
        CHECK(r.rc == -1);
        CHECK(r.width_after == 0);
        CHECK(r.bytes_after == 0);
        CHECK(r.gen_after == r.gen_before);
        CHECK(r.layer_gen_after == r.layer_gen_before);
    }
    decode_and_match("after_mixed_zero_bank_only");

    // 10) Recover from shared pool to asymmetric [2,3] (sum=5 slots).
    {
        const auto req = std::vector<int32_t>{2, 3};
        const ResizeObs r = resize_layers(f.ctx, f.layers, req);
        log_resize("recover_2_3", req, r);
        CHECK(r.rc == 0);
        CHECK(r.width_after == 3);
        CHECK(r.bytes_after == (2 + 3) * kBytesPerSlot);
        CHECK(r.gen_after == r.gen_before + 1);
        for (int32_t il = 0; il < f.layers; ++il) {
            CHECK(r.layer_gen_after[(size_t) il] == r.layer_gen_before[(size_t) il] + 1);
        }
        CHECK(r.pool_after == 0);
        CHECK(r.full_after == 0);
        CHECK(r.mapped_after == 0);
        CHECK(r.paging_mapped_after == 0);
        CHECK(r.chunks_after == -1);
    }
    decode_and_match("after_recover_2_3");
    std::printf("DYNAMIC_RESULT tokens=%zu control_consumed=%zu failures=%d\n",
                ctl.tokens.size(), control_idx, g_failures);
}

// Full-window rebuild failure (ownership_group=all -> non-atomic release then
// allocation fails) must fall back to bank-only, return -1, and next decode
// must continue on the shared pool with identical tokens.
static void run_failure_full_fallback(const char * model_path, const char * experts_dir,
                                      const ControlTokens & ctl) {
    setup_env(true, 0); // default ownership group = all layers -> full rebuild/non-atomic
    Fixture f = load_fixture(model_path, experts_dir);
    CHECK(f.ok());
    if (!f.ok()) return;
    CHECK(f.layers == 2);
    CHECK(llama_moe_window_width(f.ctx) == 4);
    CHECK(llama_moe_window_bytes(f.ctx) == 2 * 4 * 12288);

    const llama_token prompt[2] = {1, 2};
    DecodeObs d = decode_tokens(f.ctx, prompt, 2);
    log_decode("fallback_prompt", d, f.ctx);
    CHECK(d.rc == 0);
    CHECK(match_control_token(ctl, 0, d));
    llama_token cur = d.token;
    d = decode_tokens(f.ctx, &cur, 1);
    log_decode("fallback_step1", d, f.ctx);
    CHECK(d.rc == 0);
    CHECK(match_control_token(ctl, 1, d));
    cur = d.token;

    setenv("LLAMA_MOE_TEST_FAIL_ARENA_RESIZE", "1", 1);
    const auto req = std::vector<int32_t>{2, 2};
    const ResizeObs r = resize_layers(f.ctx, f.layers, req);
    unsetenv("LLAMA_MOE_TEST_FAIL_ARENA_RESIZE");
    log_resize("fail_full_nonatomic", req, r);
    CHECK(r.rc == -1);
    CHECK(r.width_before == 4 && r.width_after == 0);
    CHECK(r.bytes_before == 2 * 4 * 12288 && r.bytes_after == 0);
    CHECK(r.gen_after == r.gen_before + 1);
    for (int32_t il = 0; il < f.layers; ++il) {
        CHECK(r.layer_gen_after[(size_t) il] == r.layer_gen_before[(size_t) il] + 1);
    }
    CHECK(r.pool_after == 0);
    CHECK(r.full_after == 0);
    CHECK(r.mapped_after == 0);
    CHECK(r.paging_mapped_after == 0);
    CHECK(r.chunks_after == -1);

    d = decode_tokens(f.ctx, &cur, 1);
    log_decode("fallback_next_decode", d, f.ctx);
    CHECK(d.rc == 0);
    CHECK(match_control_token(ctl, 2, d));
    cur = d.token;

    // Recover from the failed fallback back into a real dynamic window.
    const auto req_ok = std::vector<int32_t>{4, 4};
    const ResizeObs r_ok = resize_layers(f.ctx, f.layers, req_ok);
    log_resize("fallback_recover", req_ok, r_ok);
    CHECK(r_ok.rc == 0);
    CHECK(r_ok.width_after == 4);
    CHECK(r_ok.bytes_after == 2 * 4 * 12288);
    CHECK(r_ok.gen_after == r_ok.gen_before + 1);

    d = decode_tokens(f.ctx, &cur, 1);
    log_decode("fallback_recover_next_decode", d, f.ctx);
    CHECK(d.rc == 0);
    CHECK(match_control_token(ctl, 3, d));
}

// Partial layer rebuild failure (ownership_group=1, only layer 0 changes ->
// atomic local replace) must keep the old window and restore layer bindings,
// return -1, leave width/generation/cache intact, and continue identically.
static void run_failure_atomic_keep_old(const char * model_path, const char * experts_dir,
                                        const ControlTokens & ctl) {
    setup_env(true, 1);
    Fixture f = load_fixture(model_path, experts_dir);
    CHECK(f.ok());
    if (!f.ok()) return;
    CHECK(f.layers == 2);

    const llama_token prompt[2] = {1, 2};
    DecodeObs d = decode_tokens(f.ctx, prompt, 2);
    log_decode("atomic_prompt", d, f.ctx);
    CHECK(d.rc == 0);
    CHECK(match_control_token(ctl, 0, d));
    llama_token cur = d.token;
    d = decode_tokens(f.ctx, &cur, 1);
    log_decode("atomic_step1", d, f.ctx);
    CHECK(d.rc == 0);
    CHECK(match_control_token(ctl, 1, d));
    cur = d.token;
    const int32_t cached0 = llama_moe_layer_cached_experts(f.ctx, 0);
    const int32_t cached1 = llama_moe_layer_cached_experts(f.ctx, 1);
    CHECK(cached0 > 0 && cached1 > 0);

    setenv("LLAMA_MOE_TEST_FAIL_ARENA_RESIZE", "1", 1);
    const auto req_fail = std::vector<int32_t>{2, 4};
    const ResizeObs r = resize_layers(f.ctx, f.layers, req_fail);
    unsetenv("LLAMA_MOE_TEST_FAIL_ARENA_RESIZE");
    log_resize("fail_partial_atomic", req_fail, r);
    CHECK(r.rc == -1);
    CHECK(r.width_before == 4 && r.width_after == 4);
    CHECK(r.bytes_before == 2 * 4 * 12288 && r.bytes_after == 2 * 4 * 12288);
    CHECK(r.gen_after == r.gen_before);
    CHECK(r.layer_gen_after == r.layer_gen_before);
    CHECK(llama_moe_layer_cached_experts(f.ctx, 0) == cached0);
    CHECK(llama_moe_layer_cached_experts(f.ctx, 1) == cached1);

    d = decode_tokens(f.ctx, &cur, 1);
    log_decode("atomic_after_failure_decode", d, f.ctx);
    CHECK(d.rc == 0);
    CHECK(match_control_token(ctl, 2, d));
    cur = d.token;

    // The same partial resize succeeds after injection is cleared.
    const int32_t cached1_before_ok = llama_moe_layer_cached_experts(f.ctx, 1);
    CHECK(cached1_before_ok > 0);
    const auto req_ok = std::vector<int32_t>{2, 4};
    const ResizeObs r_ok = resize_layers(f.ctx, f.layers, req_ok);
    log_resize("atomic_recover_partial", req_ok, r_ok);
    CHECK(r_ok.rc == 0);
    CHECK(r_ok.width_after == 4);
    CHECK(r_ok.bytes_after == (2 + 4) * 12288);
    CHECK(r_ok.gen_after == r_ok.gen_before + 1);
    CHECK(r_ok.layer_gen_after[0] == r_ok.layer_gen_before[0] + 1);
    CHECK(r_ok.layer_gen_after[1] == r_ok.layer_gen_before[1]);
    CHECK(llama_moe_layer_cached_experts(f.ctx, 0) == 0);
    CHECK(llama_moe_layer_cached_experts(f.ctx, 1) == cached1_before_ok);

    d = decode_tokens(f.ctx, &cur, 1);
    log_decode("atomic_recover_next_decode", d, f.ctx);
    CHECK(d.rc == 0);
    CHECK(match_control_token(ctl, 3, d));
}

// C08: runtime n_expert_used clamp/readback boundaries + decode at default.
// Note: the readback/clamp path is exercised across negative, sentinel 0,
// below-metadata 1, and over-limit values. Decoding with an effective count
// below the model metadata is intentionally not asserted here: the frozen
// baseline aborts in build_moe_ffn (view past n_expert_used); the separate
// probe raw log is retained in evidence as an out-of-scope production defect.
static void run_n_expert_used(const char * model_path, const char * experts_dir) {
    setup_env(true, 0);
    Fixture f = load_fixture(model_path, experts_dir);
    CHECK(f.ok());
    if (!f.ok()) return;
    CHECK(f.n_used == 2);
    llama_set_n_expert_used(f.ctx, -3);
    const int32_t after_neg = llama_n_expert_used(f.ctx);
    llama_set_n_expert_used(f.ctx, 0);
    const int32_t after_zero = llama_n_expert_used(f.ctx);
    llama_set_n_expert_used(f.ctx, 1);
    const int32_t after_one = llama_n_expert_used(f.ctx);
    llama_set_n_expert_used(f.ctx, 99);
    const int32_t after_over = llama_n_expert_used(f.ctx);
    llama_set_n_expert_used(f.ctx, 2);
    const int32_t after_two = llama_n_expert_used(f.ctx);
    llama_set_n_expert_used(f.ctx, 0);
    const int32_t after_restore = llama_n_expert_used(f.ctx);
    std::printf("N_EXPERT_USED default=2 neg=%d zero=%d one=%d over=%d two=%d restore=%d\n",
                after_neg, after_zero, after_one, after_over, after_two, after_restore);
    CHECK(after_neg == 2);
    CHECK(after_zero == 2);
    CHECK(after_one == 1);
    CHECK(after_over == 2);
    CHECK(after_two == 2);
    CHECK(after_restore == 2);

    const llama_token prompt[2] = {1, 2};
    const DecodeObs d0 = decode_tokens(f.ctx, prompt, 2);
    log_decode("n_used_default_prompt", d0, f.ctx);
    CHECK(d0.rc == 0 && d0.token >= 0);
    CHECK(d0.unique_after > d0.unique_before);
    CHECK(d0.miss_after > d0.miss_before);
    CHECK(d0.unique_after >= d0.miss_after);
    CHECK(llama_n_expert_used(f.ctx) == 2);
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
    setup_env(true, 0);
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
    if (probe.ctx) { llama_free(probe.ctx); probe.ctx = nullptr; }
    if (probe.model) { llama_model_free(probe.model); probe.model = nullptr; }

    if (dynamic_arch && layers == 2) {
        const ControlTokens ctl = collect_control(model_path, experts_dir, 12);
        const std::vector<llama_token> expected_control = {
            7, 10, 4, 7, 10, 4, 23, 10, 4, 23, 10, 4, 23
        };
        CHECK(ctl.tokens == expected_control);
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
