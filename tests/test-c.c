// Exercise the installed C interface without linking any common or private headers.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <assert.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "ggml.h"
#include "llama.h"

static void count_pair_errors(enum ggml_log_level level, const char * text, void * data) {
    if (level == GGML_LOG_LEVEL_ERROR && text && strstr(text, "experts path and slot bank")) {
        ++*(int *) data;
    }
}

static void test_batches(void) {
    llama_token tokens[] = { 1, 2 };
    struct llama_batch view = llama_batch_get_one(tokens, 2);
    assert(view.n_tokens == 2 && view.token == tokens && !view.embd);

    struct llama_batch batch = llama_batch_init(2, 0, 2);
    assert(batch.n_tokens == 0 && batch.token && !batch.embd);
    assert(batch.pos && batch.logits && batch.n_seq_id && batch.seq_id);
    batch.token[1] = tokens[1];
    batch.seq_id[1][1] = 1;
    llama_batch_free(batch);

    batch = llama_batch_init(2, 4, 1);
    assert(!batch.token && batch.embd);
    batch.embd[7] = 1.0f;
    llama_batch_free(batch);
}

static void test_load(const char * path) {
    struct llama_model_params params = llama_model_default_params();
    assert(params.load_mode == LLAMA_LOAD_MODE_AUTO);
    assert(!params.moe_experts_path && params.moe_slot_bank == 0);
    assert(llama_context_default_params().n_rs_seq == 0);

    ggml_log_callback previous;
    void * previous_data;
    llama_log_get(&previous, &previous_data);
    int errors = 0;
    llama_log_set(count_pair_errors, &errors);

    // A real GGUF avoids mistaking an invalid model path for a rejected MoE pair.
    params.vocab_only = true;
    params.n_gpu_layers = 0;
    params.moe_slot_bank = 1;
    struct llama_model * model = llama_model_load_from_file(path, params);
    assert(!model && errors > 0);

    errors = 0;
    params.moe_slot_bank = 0;
    params.moe_experts_path = path;
    model = llama_model_load_from_file(path, params);
    assert(!model && errors > 0);

    params.moe_experts_path = NULL;
    model = llama_model_load_from_file(path, params);
    assert(model);
    const struct llama_vocab * vocab = llama_model_get_vocab(model);
    llama_token tokens[16];
    int32_t needed = llama_tokenize(vocab, "test", 4, NULL, 0, false, false);
    assert(needed < 0 && needed >= -16);
    int32_t count = llama_tokenize(vocab, "test", 4, tokens, -needed, false, false);
    assert(count == -needed);
    llama_model_free(model);
    llama_log_set(previous, previous_data);
}

int main(int argc, char ** argv) {
    assert(argc == 2);
    printf("llama_model_params %zu %zu %zu %zu %zu\n", sizeof(struct llama_model_params),
           _Alignof(struct llama_model_params), offsetof(struct llama_model_params, load_mode),
           offsetof(struct llama_model_params, moe_experts_path), offsetof(struct llama_model_params, moe_slot_bank));
    printf("llama_context_params %zu %zu %zu\n", sizeof(struct llama_context_params),
           _Alignof(struct llama_context_params), offsetof(struct llama_context_params, n_rs_seq));
    printf("llama_batch %zu %zu\n", sizeof(struct llama_batch), _Alignof(struct llama_batch));
    test_batches();
    test_load(argv[1]);
    return 0;
}
