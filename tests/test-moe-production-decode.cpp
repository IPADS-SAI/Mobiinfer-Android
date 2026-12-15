// Production libllama decode regression for an external-expert fixture.
//
// The fixture is a synthetic one-layer qwen3moe CPU model plus a matching
// external-expert bundle. This test links the production libllama, calls
// llama_decode() on fixed token ids, verifies the deterministic greedy output,
// and verifies that the real MoE expert-slot path ran and advanced its counters.
//
// Fixture selection order:
//   1. argv[1] <model.gguf> argv[2] <experts_dir>
//   2. MOE_PROD_DECODE_MODEL / MOE_PROD_DECODE_EXPERTS
// Missing fixture files/directories are reported explicitly and skipped with
// exit code 77 (registered as CTest SKIP_RETURN_CODE).
#include "ggml-backend.h"
#include "llama.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

namespace {

constexpr int kSkipReturnCode = 77;

std::string env_path(const char * name) {
    const char * value = std::getenv(name);
    return value ? value : "";
}

bool set_env(const char * name, const char * value) {
#ifdef _WIN32
    return _putenv_s(name, value) == 0;
#else
    return setenv(name, value, 1) == 0;
#endif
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

bool select_greedy_token(llama_context * ctx, int32_t vocab_size, llama_token & out_token) {
    const float * logits = llama_get_logits_ith(ctx, -1);
    if (logits == nullptr) {
        std::fprintf(stderr, "error: llama_get_logits_ith(ctx, -1) returned null\n");
        return false;
    }

    llama_token best_id = 0;
    float best_val = -std::numeric_limits<float>::infinity();
    for (int32_t i = 0; i < vocab_size; ++i) {
        const float v = logits[i];
        if (!std::isfinite(v)) {
            std::fprintf(stderr, "error: non-finite logit at index %d: %f\n", i, v);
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

struct MoECounters {
    int64_t unique = 0;
    int64_t miss = 0;
};

MoECounters read_counters(const llama_context * ctx) {
    MoECounters c;
    c.unique = llama_moe_total_unique(ctx);
    c.miss   = llama_moe_total_miss(ctx);
    return c;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc != 1 && argc != 3) {
        std::fprintf(stderr,
            "usage: %s [<model.gguf> <experts_dir>]\n"
            "  or set MOE_PROD_DECODE_MODEL / MOE_PROD_DECODE_EXPERTS\n",
            argc > 0 ? argv[0] : "test-moe-production-decode");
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

    namespace fs = std::filesystem;
    std::error_code ec;
    if (model_path.empty() || experts_path.empty() ||
            !fs::is_regular_file(model_path, ec) ||
            !fs::is_regular_file(fs::path(experts_path) / "manifest.json", ec)) {
        std::fprintf(stderr, "SKIP: missing production decode fixture (model='%s', experts='%s')\n",
                model_path.c_str(), experts_path.c_str());
        return kSkipReturnCode;
    }

    if (!set_env("LLAMA_MOE_DECODE_WINDOW", "0") ||
            !set_env("LLAMA_MOE_LOOKAHEAD_PREFETCH", "0") ||
            !set_env("LLAMA_MOE_IO_THREADS", "2") ||
            !set_env("LLAMA_MOE_SHARED_DECODE", "0")) {
        std::fprintf(stderr, "Cannot set MoE test environment\n");
        return 1;
    }

    std::printf("fixture_model=%s\n", model_path.c_str());
    std::printf("fixture_experts=%s\n", experts_path.c_str());
    std::printf("params=decode_window=0 lookahead_prefetch=0 io_threads=2 shared_decode=0 "
                "n_ctx=64 n_batch=4 n_ubatch=4 n_threads=2 n_gpu_layers=0 load_mode=none "
                "use_mmap=false moe_slot_bank=4\n");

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
        std::fprintf(stderr, "error: failed to load model from %s\n", model_path.c_str());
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

    ContextGuard ctx(llama_init_from_model(model.ptr, cparams));
    if (ctx.ptr == nullptr) {
        std::fprintf(stderr, "error: failed to initialize llama context\n");
        return 1;
    }

    const int32_t kVocabSize = llama_vocab_n_tokens(llama_model_get_vocab(model.ptr));
    if (kVocabSize != 32) {
        std::fprintf(stderr, "Expected a 32-token fixture vocabulary, got %d\n", kVocabSize);
        return 1;
    }
    constexpr int kDecodeSteps = 4;
    const llama_token kExpectedTokens[] = { 16, 31, 31, 31, 31 };

    MoECounters prev = read_counters(ctx.ptr);
    std::printf("slot_counters initial unique=%lld miss=%lld\n",
            (long long) prev.unique, (long long) prev.miss);
    if (prev.unique != 0 || prev.miss != 0) {
        std::fprintf(stderr, "error: expected zero slot counters before first decode, got unique=%lld miss=%lld\n",
                (long long) prev.unique, (long long) prev.miss);
        return 1;
    }

    llama_token prompt[2] = { 1, 2 };
    int32_t rc = llama_decode(ctx.ptr, llama_batch_get_one(prompt, 2));
    if (rc != 0) {
        std::fprintf(stderr, "error: initial llama_decode failed with rc=%d\n", rc);
        return 1;
    }

    {
        const MoECounters now = read_counters(ctx.ptr);
        const int64_t du = now.unique - prev.unique;
        const int64_t dm = now.miss - prev.miss;
        std::printf("slot_counters phase=prompt unique_before=%lld unique_after=%lld delta_unique=%lld "
                    "miss_before=%lld miss_after=%lld delta_miss=%lld\n",
                (long long) prev.unique, (long long) now.unique, (long long) du,
                (long long) prev.miss, (long long) now.miss, (long long) dm);
        if (du <= 0 || dm <= 0) {
            std::fprintf(stderr, "error: prompt decode did not advance real expert-slot counters "
                    "(delta_unique=%lld delta_miss=%lld)\n",
                    (long long) du, (long long) dm);
            return 1;
        }
        prev = now;
    }

    llama_token next_token = 0;
    if (!select_greedy_token(ctx.ptr, kVocabSize, next_token)) {
        return 1;
    }

    std::vector<llama_token> generated_ids;
    generated_ids.reserve(kDecodeSteps + 1);
    generated_ids.push_back(next_token);

    for (int step = 0; step < kDecodeSteps; ++step) {
        llama_token cur = next_token;
        rc = llama_decode(ctx.ptr, llama_batch_get_one(&cur, 1));
        if (rc != 0) {
            std::fprintf(stderr, "error: llama_decode failed at step %d with rc=%d\n", step, rc);
            return 1;
        }

        const MoECounters now = read_counters(ctx.ptr);
        const int64_t du = now.unique - prev.unique;
        const int64_t dm = now.miss - prev.miss;
        std::printf("slot_counters phase=decode step=%d unique_before=%lld unique_after=%lld delta_unique=%lld "
                    "miss_before=%lld miss_after=%lld delta_miss=%lld\n",
                step,
                (long long) prev.unique, (long long) now.unique, (long long) du,
                (long long) prev.miss, (long long) now.miss, (long long) dm);
        if (du <= 0 || dm <= 0) {
            std::fprintf(stderr, "error: decode step %d did not advance real expert-slot counters "
                    "(delta_unique=%lld delta_miss=%lld)\n",
                    step, (long long) du, (long long) dm);
            return 1;
        }
        prev = now;

        if (!select_greedy_token(ctx.ptr, kVocabSize, next_token)) {
            return 1;
        }
        generated_ids.push_back(next_token);
    }

    const MoECounters final_counters = read_counters(ctx.ptr);
    std::printf("slot_counters final unique=%lld miss=%lld window_width=%d pool_bytes=%zu\n",
            (long long) final_counters.unique, (long long) final_counters.miss,
            llama_moe_window_width(ctx.ptr), llama_moe_pool_bytes(ctx.ptr));

    std::printf("tokens:");
    for (llama_token id : generated_ids) {
        std::printf(" %d", id);
    }
    std::printf("\n");

    if (generated_ids.size() != sizeof(kExpectedTokens) / sizeof(kExpectedTokens[0])) {
        std::fprintf(stderr, "error: unexpected generated token count %zu\n", generated_ids.size());
        return 1;
    }
    for (size_t i = 0; i < generated_ids.size(); ++i) {
        if (generated_ids[i] != kExpectedTokens[i]) {
            std::fprintf(stderr, "error: token mismatch at index %zu: expected %d, got %d\n",
                    i, kExpectedTokens[i], generated_ids[i]);
            return 1;
        }
    }

    if (final_counters.unique <= 0 || final_counters.miss <= 0) {
        std::fprintf(stderr, "error: expected positive slot counters, got unique=%lld miss=%lld\n",
                (long long) final_counters.unique, (long long) final_counters.miss);
        return 1;
    }

    // Changing the route count must invalidate the graph and change the number
    // of selected experts on the next single-token decode. Zero restores the
    // fixture's two-expert default.
    for (int requested : { 1, 0 }) {
        const int expected = requested == 0 ? 2 : requested;
        llama_set_n_expert_used(ctx.ptr, requested);
        const int64_t before = llama_moe_total_unique(ctx.ptr);
        llama_token token = next_token;
        if (llama_n_expert_used(ctx.ptr) != expected ||
                llama_decode(ctx.ptr, llama_batch_get_one(&token, 1)) != 0 ||
                !select_greedy_token(ctx.ptr, kVocabSize, next_token)) {
            std::fprintf(stderr, "decode failed after setting Top-K to %d\n", requested);
            return 1;
        }
        const int64_t routed = llama_moe_total_unique(ctx.ptr) - before;
        if (routed != expected) {
            std::fprintf(stderr, "expected %d routed experts, got %lld\n", expected, (long long) routed);
            return 1;
        }
    }

    std::printf("RESULT: PASS tokens=16,31,31,31,31 unique=%lld miss=%lld\n",
            (long long) final_counters.unique, (long long) final_counters.miss);
    return 0;
}
