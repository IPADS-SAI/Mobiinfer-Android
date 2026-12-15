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
// SKIP: and return 77; a non-dynamic fixture also skips, because the partial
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

#ifndef _WIN32
#include <unistd.h>
extern char ** environ;
#endif

namespace {

static int g_checks = 0;
static int g_failures = 0;

#define CHECK(cond) do { \
    ++g_checks; \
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
        } else if (n >= 6 && std::strncmp(*e, "Q4_IO_", 6) == 0) {
            names.emplace_back(*e, n);
        }
    }
    for (const auto & name : names) unsetenv(name.c_str());
#endif
}

static void setup_env() {
    clear_moe_env();
    setenv("LLAMA_MOE_DECODE_WINDOW", "2", 1);
    setenv("LLAMA_MOE_DYNAMIC_WINDOW", "1", 1);
    setenv("LLAMA_MOE_LOOKAHEAD_PREFETCH", "0", 1);
    setenv("LLAMA_MOE_IO_THREADS", "2", 1);
    setenv("LLAMA_MOE_WINDOW_MAX_ROWS", "1", 1);
    setenv("LLAMA_MOE_LIVE_UNION", "0", 1);
    setenv("LLAMA_MOE_SHARED_DECODE", "0", 1);
    setenv("LLAMA_MOE_EXPERT_READY", "0", 1);
    setenv("LLAMA_MOE_OWNERSHIP_GROUP", "1", 1);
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
    if (o.rc != 0) return o;

    const int32_t kVocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    if (kVocab != 32) {
        std::fprintf(stderr, "ERROR: expected 32-token fixture vocabulary, got %d\n", kVocab);
        o.rc = -1;
        return o;
    }
    const float * logits = llama_get_logits_ith(ctx, -1);
    if (!logits) {
        o.token = -1;
        return o;
    }
    float best = -std::numeric_limits<float>::infinity();
    uint64_t hash = 1469598103934665603ULL;
    for (int32_t i = 0; i < kVocab; ++i) {
        const float v = logits[(size_t) i];
        if (!std::isfinite(v)) {
            o.token = -1;
            return o;
        }
        uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        for (int b = 0; b < 4; ++b) {
            hash ^= (bits >> (8 * b)) & 0xffu;
            hash *= 1099511628211ULL;
        }
        if (i == 0 || v > best) {
            best = v;
            o.token = (llama_token) i;
        }
    }
    o.logits_hash = hash;
    return o;
}

static void log_decode(const char * tag, size_t index, const DecodeObs & o,
                       const llama_context * ctx) {
    std::printf("DECODE tag=%s idx=%zu rc=%d token=%d logits=%016llx du=%lld dm=%lld "
                "width=%d gen=%llu bytes=%zu layer_gen=[%llu,%llu] cached=[%d,%d]\n",
                tag, index, o.rc, (int) o.token, (unsigned long long) o.logits_hash,
                (long long) (o.unique_after - o.unique_before),
                (long long) (o.miss_after - o.miss_before),
                llama_moe_window_width(ctx),
                (unsigned long long) llama_moe_window_generation(ctx),
                llama_moe_window_bytes(ctx),
                (unsigned long long) llama_moe_layer_generation(ctx, 0),
                (unsigned long long) llama_moe_layer_generation(ctx, 1),
                llama_moe_layer_cached_experts(ctx, 0),
                llama_moe_layer_cached_experts(ctx, 1));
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
    uint64_t layer_gen_before[2] = {0, 0};
    uint64_t layer_gen_after[2] = {0, 0};
};

static ResizeObs resize_layers(llama_context * ctx, int32_t layers, const std::vector<int32_t> & req) {
    ResizeObs o;
    o.width_before = llama_moe_window_width(ctx);
    o.bytes_before = llama_moe_window_bytes(ctx);
    o.gen_before = llama_moe_window_generation(ctx);
    for (int32_t il = 0; il < 2; ++il) {
        o.layer_gen_before[il] = llama_moe_layer_generation(ctx, il);
    }
    o.rc = llama_moe_resize_window_layers(ctx, req.data(), (int32_t) req.size());
    o.width_after = llama_moe_window_width(ctx);
    o.bytes_after = llama_moe_window_bytes(ctx);
    o.gen_after = llama_moe_window_generation(ctx);
    o.pool_after = llama_moe_pool_bytes(ctx);
    o.full_after = llama_moe_pressure_full_bytes(ctx);
    o.mapped_after = llama_moe_chunk_mapped_bytes(ctx);
    o.paging_mapped_after = llama_moe_chunk_paging_mapped_bytes(ctx);
    o.chunks_after = llama_moe_chunk_resident_chunks(ctx);
    for (int32_t il = 0; il < layers && il < 2; ++il) {
        o.layer_gen_after[il] = llama_moe_layer_generation(ctx, il);
    }
    return o;
}

static void log_resize(const char * tag, const std::vector<int32_t> & req, const ResizeObs & o) {
    std::printf("RESIZE tag=%s n=%zu req=[", tag, req.size());
    for (size_t i = 0; i < req.size(); ++i) {
        std::printf("%s%d", i ? "," : "", req[i]);
    }
    std::printf("] rc=%d width=%d->%d bytes=%zu->%zu gen=%llu->%llu "
                "layer_gen=[%llu->%llu,%llu->%llu] "
                "pool=%zu full=%zu mapped=%zu paging_mapped=%zu chunks=%d\n",
                o.rc, o.width_before, o.width_after, o.bytes_before, o.bytes_after,
                (unsigned long long) o.gen_before, (unsigned long long) o.gen_after,
                (unsigned long long) o.layer_gen_before[0],
                (unsigned long long) o.layer_gen_after[0],
                (unsigned long long) o.layer_gen_before[1],
                (unsigned long long) o.layer_gen_after[1],
                o.pool_after, o.full_after, o.mapped_after,
                o.paging_mapped_after, o.chunks_after);
    std::fflush(stdout);
}

struct ControlTokens {
    std::vector<llama_token> tokens;
    std::vector<uint64_t> hashes;
};

static void append_decode(ControlTokens & out, const DecodeObs & d) {
    out.tokens.push_back(d.token);
    out.hashes.push_back(d.logits_hash);
}

static bool match_control(const ControlTokens & ctl, size_t idx, const DecodeObs & d) {
    if (idx >= ctl.tokens.size()) {
        std::fprintf(stderr, "ERROR: control index %zu out of range\n", idx);
        return false;
    }
    if (d.token != ctl.tokens[idx] || d.logits_hash != ctl.hashes[idx]) {
        std::fprintf(stderr,
                     "FAIL: control mismatch idx=%zu got token=%d hash=%016llx want token=%d hash=%016llx\n",
                     idx, (int) d.token, (unsigned long long) d.logits_hash,
                     (int) ctl.tokens[idx], (unsigned long long) ctl.hashes[idx]);
        return false;
    }
    return true;
}

// No-fault plain continuation with no resize: deterministic reference tokens.
static ControlTokens collect_plain_control(const char * model_path, const char * experts_dir,
                                           int n_tokens) {
    ControlTokens out;
    setup_env();
    Fixture f = load_fixture(model_path, experts_dir);
    CHECK(f.ok());
    if (!f.ok()) return out;

    const llama_token prompt[2] = {1, 2};
    DecodeObs d = decode_tokens(f.ctx, prompt, 2);
    log_decode("plain_prompt", 0, d, f.ctx);
    CHECK(d.rc == 0 && d.token >= 0);
    CHECK(d.unique_after > d.unique_before);
    CHECK(d.miss_after > d.miss_before);
    CHECK(d.unique_after >= d.miss_after);
    append_decode(out, d);

    llama_token cur = d.token;
    for (int idx = 1; idx < n_tokens; ++idx) {
        d = decode_tokens(f.ctx, &cur, 1);
        log_decode(("plain_step" + std::to_string(idx)).c_str(), (size_t) idx, d, f.ctx);
        CHECK(d.rc == 0 && d.token >= 0);
        CHECK(d.unique_after >= d.unique_before);
        CHECK(d.miss_after >= d.miss_before);
        CHECK(d.unique_after >= d.miss_after);
        append_decode(out, d);
        cur = d.token;
    }
    return out;
}

// No-fault partial resize control: same [4,2] request at the same point, but
// without injection. The next tokens must match the plain continuation.
static void run_no_fault_partial_control(const char * model_path, const char * experts_dir,
                                         const ControlTokens & plain) {
    constexpr size_t kBytesPerSlot = 12288;
    setup_env();
    Fixture f = load_fixture(model_path, experts_dir);
    CHECK(f.ok());
    if (!f.ok()) return;

    const llama_token prompt[2] = {1, 2};
    DecodeObs d = decode_tokens(f.ctx, prompt, 2);
    log_decode("nofault_prompt", 0, d, f.ctx);
    CHECK(d.rc == 0 && d.token >= 0);
    CHECK(match_control(plain, 0, d));
    llama_token cur = d.token;
    d = decode_tokens(f.ctx, &cur, 1);
    log_decode("nofault_step1", 1, d, f.ctx);
    CHECK(d.rc == 0 && d.token >= 0);
    CHECK(match_control(plain, 1, d));
    cur = d.token;
    const int32_t cached1_before = llama_moe_layer_cached_experts(f.ctx, 1);
    CHECK(cached1_before > 0);

    const std::vector<int32_t> req = {4, 2};
    const ResizeObs r = resize_layers(f.ctx, f.layers, req);
    log_resize("nofault_growth_4_2", req, r);
    CHECK(r.rc == 0);
    CHECK(r.width_before == 2 && r.width_after == 4);
    CHECK(r.bytes_before == 2 * 2 * kBytesPerSlot);
    CHECK(r.bytes_after == (4 + 2) * kBytesPerSlot);
    CHECK(r.gen_before == 0 && r.gen_after == 1);
    CHECK(r.layer_gen_before[0] == 0 && r.layer_gen_after[0] == 1);
    CHECK(r.layer_gen_before[1] == 0 && r.layer_gen_after[1] == 0);
    CHECK(llama_moe_layer_cached_experts(f.ctx, 0) == 0);
    CHECK(llama_moe_layer_cached_experts(f.ctx, 1) == cached1_before);
    CHECK(r.pool_after == 0 && r.full_after == 0);
    CHECK(r.mapped_after == 0 && r.paging_mapped_after == 0);
    CHECK(r.chunks_after == -1);

    d = decode_tokens(f.ctx, &cur, 1);
    log_decode("nofault_after_resize", 2, d, f.ctx);
    CHECK(d.rc == 0 && d.token >= 0);
    CHECK(match_control(plain, 2, d));
    cur = d.token;
    d = decode_tokens(f.ctx, &cur, 1);
    log_decode("nofault_after_resize2", 3, d, f.ctx);
    CHECK(d.rc == 0 && d.token >= 0);
    CHECK(match_control(plain, 3, d));
    CHECK(llama_moe_window_width(f.ctx) == 4);
    CHECK(llama_moe_window_bytes(f.ctx) == (4 + 2) * kBytesPerSlot);
    CHECK(llama_moe_window_generation(f.ctx) == 1);
}

// Target scenario: ownership_group=1, request [4,2] changes only layer 0 ->
// allow_atomic=true. LLAMA_MOE_TEST_FAIL_ARENA_RESIZE makes arena allocation
// throw; the partial-replacement branch must return -1 and preserve the old
// window (width/bytes/generation/layer generations/cached experts/bindings).
static void run_injected_partial_failure(const char * model_path, const char * experts_dir,
                                         const ControlTokens & plain) {
    constexpr size_t kBytesPerSlot = 12288;
    setup_env();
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
    CHECK(llama_moe_window_width(f.ctx) == 2);
    CHECK(llama_moe_window_bytes(f.ctx) == 2 * 2 * kBytesPerSlot);
    CHECK(llama_moe_window_generation(f.ctx) == 0);
    CHECK(llama_moe_layer_generation(f.ctx, 0) == 0);
    CHECK(llama_moe_layer_generation(f.ctx, 1) == 0);
    CHECK(llama_moe_pool_bytes(f.ctx) == 0);
    CHECK(llama_moe_pressure_full_bytes(f.ctx) == 0);
    CHECK(llama_moe_chunk_mapped_bytes(f.ctx) == 0);
    CHECK(llama_moe_chunk_paging_mapped_bytes(f.ctx) == 0);
    CHECK(llama_moe_chunk_resident_chunks(f.ctx) == -1);

    const llama_token prompt[2] = {1, 2};
    DecodeObs d = decode_tokens(f.ctx, prompt, 2);
    log_decode("injected_prompt", 0, d, f.ctx);
    CHECK(d.rc == 0 && d.token >= 0);
    CHECK(match_control(plain, 0, d));
    llama_token cur = d.token;
    d = decode_tokens(f.ctx, &cur, 1);
    log_decode("injected_step1", 1, d, f.ctx);
    CHECK(d.rc == 0 && d.token >= 0);
    CHECK(match_control(plain, 1, d));
    cur = d.token;

    const int32_t cached0 = llama_moe_layer_cached_experts(f.ctx, 0);
    const int32_t cached1 = llama_moe_layer_cached_experts(f.ctx, 1);
    CHECK(cached0 > 0);
    CHECK(cached1 > 0);

    setenv("LLAMA_MOE_TEST_FAIL_ARENA_RESIZE", "1", 1);
    const std::vector<int32_t> req_fail = {4, 2};
    const ResizeObs r = resize_layers(f.ctx, f.layers, req_fail);
    unsetenv("LLAMA_MOE_TEST_FAIL_ARENA_RESIZE");
    log_resize("injected_partial_failure", req_fail, r);
    CHECK(r.rc == -1);
    CHECK(r.width_before == 2 && r.width_after == 2);
    CHECK(r.bytes_before == 2 * 2 * kBytesPerSlot);
    CHECK(r.bytes_after == 2 * 2 * kBytesPerSlot);
    CHECK(r.gen_before == 0 && r.gen_after == 0);
    CHECK(r.layer_gen_before[0] == 0 && r.layer_gen_after[0] == 0);
    CHECK(r.layer_gen_before[1] == 0 && r.layer_gen_after[1] == 0);
    CHECK(r.pool_after == 0 && r.full_after == 0);
    CHECK(r.mapped_after == 0 && r.paging_mapped_after == 0);
    CHECK(r.chunks_after == -1);
    CHECK(llama_moe_layer_cached_experts(f.ctx, 0) == cached0);
    CHECK(llama_moe_layer_cached_experts(f.ctx, 1) == cached1);
    CHECK(llama_moe_window_width(f.ctx) == 2);
    CHECK(llama_moe_window_bytes(f.ctx) == 2 * 2 * kBytesPerSlot);
    CHECK(llama_moe_window_generation(f.ctx) == 0);

    // Fault-free continuation on the retained old window.
    d = decode_tokens(f.ctx, &cur, 1);
    log_decode("after_failed_partial_decode", 2, d, f.ctx);
    CHECK(d.rc == 0 && d.token >= 0);
    CHECK(d.unique_after >= d.unique_before);
    CHECK(d.miss_after >= d.miss_before);
    CHECK(d.unique_after >= d.miss_after);
    CHECK(match_control(plain, 2, d));
    CHECK(llama_moe_window_width(f.ctx) == 2);
    CHECK(llama_moe_window_bytes(f.ctx) == 2 * 2 * kBytesPerSlot);
    CHECK(llama_moe_window_generation(f.ctx) == 0);
    CHECK(llama_moe_layer_generation(f.ctx, 0) == 0);
    CHECK(llama_moe_layer_generation(f.ctx, 1) == 0);
    cur = d.token;

    // Same partial request now succeeds; layer 0 is rebuilt, layer 1 preserved.
    const int32_t cached1_before_ok = llama_moe_layer_cached_experts(f.ctx, 1);
    CHECK(cached1_before_ok > 0);
    const std::vector<int32_t> req_ok = {4, 2};
    const ResizeObs r_ok = resize_layers(f.ctx, f.layers, req_ok);
    log_resize("recovered_growth_4_2", req_ok, r_ok);
    CHECK(r_ok.rc == 0);
    CHECK(r_ok.width_before == 2 && r_ok.width_after == 4);
    CHECK(r_ok.bytes_before == 2 * 2 * kBytesPerSlot);
    CHECK(r_ok.bytes_after == (4 + 2) * kBytesPerSlot);
    CHECK(r_ok.gen_before == 0 && r_ok.gen_after == 1);
    CHECK(r_ok.layer_gen_before[0] == 0 && r_ok.layer_gen_after[0] == 1);
    CHECK(r_ok.layer_gen_before[1] == 0 && r_ok.layer_gen_after[1] == 0);
    CHECK(r_ok.pool_after == 0 && r_ok.full_after == 0);
    CHECK(r_ok.mapped_after == 0 && r_ok.paging_mapped_after == 0);
    CHECK(r_ok.chunks_after == -1);
    CHECK(llama_moe_layer_cached_experts(f.ctx, 0) == 0);
    CHECK(llama_moe_layer_cached_experts(f.ctx, 1) == cached1_before_ok);
    CHECK(llama_moe_window_width(f.ctx) == 4);
    CHECK(llama_moe_window_bytes(f.ctx) == (4 + 2) * kBytesPerSlot);
    CHECK(llama_moe_window_generation(f.ctx) == 1);

    // Fault-free continuation after recovery, compared against plain control.
    d = decode_tokens(f.ctx, &cur, 1);
    log_decode("after_recovered_partial_decode", 3, d, f.ctx);
    CHECK(d.rc == 0 && d.token >= 0);
    CHECK(d.unique_after >= d.unique_before);
    CHECK(d.miss_after >= d.miss_before);
    CHECK(d.unique_after >= d.miss_after);
    CHECK(match_control(plain, 3, d));
    CHECK(llama_moe_window_width(f.ctx) == 4);
    CHECK(llama_moe_window_bytes(f.ctx) == (4 + 2) * kBytesPerSlot);
    CHECK(llama_moe_window_generation(f.ctx) == 1);
    cur = d.token;

    d = decode_tokens(f.ctx, &cur, 1);
    log_decode("after_recovered_partial_decode2", 4, d, f.ctx);
    CHECK(d.rc == 0 && d.token >= 0);
    CHECK(d.unique_after >= d.unique_before);
    CHECK(d.miss_after >= d.miss_before);
    CHECK(d.unique_after >= d.miss_after);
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
        setup_env();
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

    const ControlTokens plain = collect_plain_control(model_path, experts_dir, 6);
    const std::vector<llama_token> expected_prefix = {7, 10, 4, 7, 10};
    CHECK(plain.tokens.size() >= expected_prefix.size());
    if (plain.tokens.size() >= expected_prefix.size()) {
        for (size_t i = 0; i < expected_prefix.size(); ++i) {
            CHECK(plain.tokens[i] == expected_prefix[i]);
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
