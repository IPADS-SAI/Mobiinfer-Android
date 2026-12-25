// Production CPU decode and runtime Top-K changes on a one-layer Qwen3MoE fixture.
#include "test-moe-fixture.h"

#include <filesystem>

namespace {

bool set_env(const char * name, const char * value) {
#ifdef _WIN32
    return _putenv_s(name, value) == 0;
#else
    return setenv(name, value, 1) == 0;
#endif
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
        model_path = moe_test::env_path("MOE_PROD_DECODE_MODEL");
        experts_path = moe_test::env_path("MOE_PROD_DECODE_EXPERTS");
    }

    namespace fs = std::filesystem;
    std::error_code ec;
    if (model_path.empty() || experts_path.empty() ||
            !fs::is_regular_file(model_path, ec) ||
            !fs::is_regular_file(fs::path(experts_path) / "manifest.json", ec)) {
        std::fprintf(stderr, "SKIP: missing production decode fixture (model='%s', experts='%s')\n",
                model_path.c_str(), experts_path.c_str());
        return 77;
    }

    if (!set_env("LLAMA_MOE_DECODE_WINDOW", "0") ||
            !set_env("LLAMA_MOE_LOOKAHEAD_PREFETCH", "0") ||
            !set_env("LLAMA_MOE_IO_THREADS", "2") ||
            !set_env("LLAMA_MOE_SHARED_DECODE", "0")) {
        std::fprintf(stderr, "Cannot set MoE test environment\n");
        return 1;
    }

    moe_test::BackendGuard backend;
    llama_model_ptr model(llama_model_load_from_file(model_path.c_str(), moe_test::cpu_model_params(experts_path.c_str())));
    if (!model) {
        std::fprintf(stderr, "Failed to load %s\n", model_path.c_str());
        return 1;
    }

    llama_context_ptr ctx(llama_init_from_model(model.get(), moe_test::cpu_context_params()));
    llama_token next_token = -1;
    if (!ctx || !moe_test::check_qwen3_decode(ctx.get(), next_token)) {
        std::fprintf(stderr, "Failed to decode fixture\n");
        return 1;
    }

    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    // On a single token the one routed layer must use exactly the requested
    // number of experts. Zero restores the fixture's two-expert default.
    for (int requested : { 1, 0 }) {
        const int expected = requested == 0 ? 2 : requested;
        llama_set_n_expert_used(ctx.get(), requested);
        const int64_t before = llama_moe_total_unique(ctx.get());
        llama_token token = next_token;
        if (llama_n_expert_used(ctx.get()) != expected ||
                llama_decode(ctx.get(), llama_batch_get_one(&token, 1)) != 0 ||
                !moe_test::select_greedy_token(ctx.get(), vocab, next_token)) {
            std::fprintf(stderr, "decode failed after setting Top-K to %d\n", requested);
            return 1;
        }
        const int64_t routed = llama_moe_total_unique(ctx.get()) - before;
        if (routed != expected) {
            std::fprintf(stderr, "expected %d routed experts, got %lld\n", expected, (long long) routed);
            return 1;
        }
    }

    return 0;
}
