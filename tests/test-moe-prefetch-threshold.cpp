// Standalone probe for test-moe-prefetch-threshold-config.py. Each invocation
// runs one input with a fresh context and process-local prefetch settings.
#include "test-moe-fixture.h"

#include <vector>

int main(int argc, char ** argv) {
    if (argc != 6) {
        std::fprintf(stderr, "usage: %s <model.gguf> <experts> <bank> <rows> <warm:0|1>\n", argv[0]);
        return 2;
    }
    const int bank = std::atoi(argv[3]);
    const int rows = std::atoi(argv[4]);
    const bool warm = std::atoi(argv[5]) != 0;
    if (bank <= 0 || rows <= 0 || rows > 2048 - (warm ? 16 : 0)) {
        return 2;
    }

    moe_test::BackendGuard backend;
    llama_model_ptr model(llama_model_load_from_file(argv[1], moe_test::cpu_model_params(argv[2], bank)));
    if (!model) {
        return 1;
    }
    auto params = moe_test::cpu_context_params();
    params.n_ctx = 2048;
    params.n_batch = params.n_ubatch = std::max(64, rows);
    llama_context_ptr ctx(llama_init_from_model(model.get(), params));
    if (!ctx) {
        return 1;
    }

    auto decode = [&](int n, llama_token token) {
        std::vector<llama_token> input(n, token);
        return llama_decode(ctx.get(), llama_batch_get_one(input.data(), n));
    };
    if (warm && decode(16, 2) != 0) {
        std::fprintf(stderr, "Warmup failed\n");
        return 1;
    }

    const auto before = llama_moe_total_unique(ctx.get());
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    if (decode(rows, 1) != 0 || llama_moe_total_unique(ctx.get()) <= before) {
        std::fprintf(stderr, "Target batch did not decode with external experts\n");
        return 1;
    }
    llama_token token = -1;
    if (!moe_test::select_greedy_token(ctx.get(), vocab, token)) {
        return 1;
    }
    // The driver compares numerical outputs for identical inputs. Cache and
    // prefetch counts are diagnostic and can vary independently of routing.
    std::fprintf(stderr, "greedy=%d routed=%lld misses=%lld\n", token,
                 (long long) (llama_moe_total_unique(ctx.get()) - before),
                 (long long) llama_moe_total_miss(ctx.get()));
    const float * logits = llama_get_logits_ith(ctx.get(), -1);
    for (int i = 0; i < vocab; ++i) {
        std::printf("%.9g%c", logits[i], i == vocab - 1 ? '\n' : ' ');
    }
    return 0;
}
