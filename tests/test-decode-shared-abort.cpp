#include "llama.h"

#include <cstdio>

static bool abort_decode(void *) {
    return true;
}

static bool check_positions(llama_context * ctx, llama_pos expected_min, llama_pos expected_max,
        int n_sequences, const char * stage) {
    const llama_memory_t memory = llama_get_memory(ctx);
    bool ok = true;
    for (llama_seq_id seq = 0; seq < n_sequences; ++seq) {
        const llama_pos actual_min = llama_memory_seq_pos_min(memory, seq);
        const llama_pos actual_max = llama_memory_seq_pos_max(memory, seq);
        if (actual_min != expected_min || actual_max != expected_max) {
            std::fprintf(stderr, "%s: sequence %d positions [%d, %d], expected [%d, %d]\n",
                    stage, seq, actual_min, actual_max, expected_min, expected_max);
            ok = false;
        }
    }
    return ok;
}

static void prepare_batch(llama_batch & batch, int n_tokens, llama_pos start,
        int n_sequences, llama_seq_id first_sequence) {
    batch.n_tokens = n_tokens;
    for (int i = 0; i < n_tokens; ++i) {
        batch.token[i] = i + 1;
        batch.pos[i] = start + i;
        batch.logits[i] = i == n_tokens - 1;
        batch.n_seq_id[i] = n_sequences;
        batch.seq_id[i][0] = first_sequence;
        if (n_sequences == 2) {
            batch.seq_id[i][1] = 1 - first_sequence;
        }
    }
}

static bool test_abort(llama_model * model, int n_sequences, llama_seq_id first_sequence, int prefix_tokens) {
    auto params = llama_context_default_params();
    params.n_ctx = 512;
    params.n_batch = 128;
    params.n_ubatch = 64;
    params.n_seq_max = 2;
    params.kv_unified = true;
    params.n_threads = 2;
    params.n_threads_batch = 2;
    llama_context * ctx = llama_init_from_model(model, params);
    if (ctx == nullptr) {
        std::fprintf(stderr, "failed to create context\n");
        return false;
    }

    llama_batch batch = llama_batch_init(3, 0, 2);
    bool ok = true;
    if (prefix_tokens > 0) {
        prepare_batch(batch, prefix_tokens, 0, n_sequences, first_sequence);
        const int rc = llama_decode(ctx, batch);
        if (rc != 0) {
            std::fprintf(stderr, "prefix decode returned %d\n", rc);
            ok = false;
        }
    }

    const llama_pos prefix_min = prefix_tokens > 0 ? 0 : -1;
    const llama_pos prefix_max = prefix_tokens - 1;
    ok = check_positions(ctx, prefix_min, prefix_max, n_sequences, "before abort") && ok;

    prepare_batch(batch, 2, prefix_tokens, n_sequences, first_sequence);
    llama_set_abort_callback(ctx, abort_decode, nullptr);
    const int abort_rc = llama_decode(ctx, batch);
    llama_set_abort_callback(ctx, nullptr, nullptr);
    if (abort_rc != 2) {
        std::fprintf(stderr, "cancelled decode returned %d, expected 2\n", abort_rc);
        ok = false;
    }
    ok = check_positions(ctx, prefix_min, prefix_max, n_sequences, "after abort") && ok;

    // Retry exactly the failed batch after disabling cancellation. The prefix must survive.
    const int retry_rc = llama_decode(ctx, batch);
    if (retry_rc != 0) {
        std::fprintf(stderr, "retry returned %d, expected 0\n", retry_rc);
        ok = false;
    }
    ok = check_positions(ctx, 0, prefix_tokens + 1, n_sequences, "after retry") && ok;

    std::fprintf(stderr, "%s sequences=%d first=%d prefix=%d\n",
            ok ? "PASS" : "FAIL", n_sequences, first_sequence, prefix_tokens);
    llama_batch_free(batch);
    llama_free(ctx);
    return ok;
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s model.gguf\n", argv[0]);
        return 2;
    }
    llama_backend_init();
    auto params = llama_model_default_params();
    params.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], params);
    if (model == nullptr) {
        std::fprintf(stderr, "failed to load model\n");
        llama_backend_free();
        return 1;
    }

    bool ok = true;
    const int prefix_lengths[] = {0, 3};
    for (int prefix_tokens : prefix_lengths) {
        ok = test_abort(model, 1, 0, prefix_tokens) && ok;
        ok = test_abort(model, 2, 0, prefix_tokens) && ok;
        ok = test_abort(model, 2, 1, prefix_tokens) && ok;
    }
    llama_model_free(model);
    llama_backend_free();
    return ok ? 0 : 1;
}
