#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "llama-ext.h"
#include "llama.h"

#include "../src/llama-arch.h"
#include "../src/llama-model-saver.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kVocab = 32;
int g_failures = 0;

void check(bool condition, const char * expression, int line) {
    if (!condition) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expression);
        ++g_failures;
    }
}

#define CHECK(condition) check((condition), #condition, __LINE__)

bool silent_progress(float, void *) {
    return true;
}

void set_tensor_data(ggml_tensor * tensor, void * userdata) {
    const size_t seed = *static_cast<const size_t *>(userdata);
    std::mt19937 generator(static_cast<uint32_t>(seed + std::hash<std::string>{}(tensor->name)));
    std::normal_distribution<float> distribution(0.0f, 0.15f);
    const int64_t elements = ggml_nelements(tensor);

    if (tensor->type == GGML_TYPE_F32) {
        std::vector<float> values(static_cast<size_t>(elements));
        for (float & value : values) {
            value = distribution(generator);
        }
        ggml_backend_tensor_set(tensor, values.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> values(static_cast<size_t>(elements));
        for (ggml_fp16_t & value : values) {
            value = ggml_fp32_to_fp16(distribution(generator));
        }
        ggml_backend_tensor_set(tensor, values.data(), 0, ggml_nbytes(tensor));
    } else {
        std::vector<uint8_t> values(ggml_nbytes(tensor), 0);
        for (size_t i = 0; i < values.size(); ++i) {
            values[i] = static_cast<uint8_t>(generator() & 0xffu);
        }
        ggml_backend_tensor_set(tensor, values.data(), 0, values.size());
    }
}

void add_vocab(gguf_context * gguf, llama_model_saver & saver) {
    saver.add_kv(LLM_KV_VOCAB_SIZE, kVocab);
    saver.add_kv(LLM_KV_TOKENIZER_MODEL, "llama");
    saver.add_kv(LLM_KV_TOKENIZER_BOS_ID, static_cast<uint32_t>(1));
    saver.add_kv(LLM_KV_TOKENIZER_EOS_ID, static_cast<uint32_t>(2));
    saver.add_kv(LLM_KV_TOKENIZER_UNK_ID, static_cast<uint32_t>(0));

    std::vector<std::string> strings(kVocab);
    std::vector<const char *> pointers(kVocab);
    std::vector<float> scores(kVocab, 0.0f);
    std::vector<int32_t> types(kVocab, 1);
    strings[0] = "<unk>";
    strings[1] = "<s>";
    strings[2] = "</s>";
    types[0] = 2;
    types[1] = types[2] = 3;
    for (uint32_t i = 3; i < kVocab; ++i) {
        strings[i] = "t" + std::to_string(i);
    }
    for (uint32_t i = 0; i < kVocab; ++i) {
        pointers[i] = strings[i].c_str();
    }
    gguf_set_arr_str(gguf, "tokenizer.ggml.tokens", pointers.data(), pointers.size());
    gguf_set_arr_data(gguf, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
    gguf_set_arr_data(gguf, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
}

llama_model_ptr make_model() {
    gguf_context_ptr gguf(gguf_init_empty());
    llama_model_saver saver(LLM_ARCH_LLAMA, gguf.get());
    saver.add_kv(LLM_KV_GENERAL_ARCHITECTURE, llm_arch_name(LLM_ARCH_LLAMA));
    saver.add_kv(LLM_KV_CONTEXT_LENGTH, static_cast<uint32_t>(128));
    saver.add_kv(LLM_KV_EMBEDDING_LENGTH, static_cast<uint32_t>(64));
    saver.add_kv(LLM_KV_BLOCK_COUNT, static_cast<uint32_t>(1));
    saver.add_kv(LLM_KV_FEED_FORWARD_LENGTH, static_cast<uint32_t>(128));
    saver.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, static_cast<uint32_t>(4));
    saver.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, static_cast<uint32_t>(2));
    saver.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
    saver.add_kv(LLM_KV_ROPE_FREQ_BASE, 10000.0f);
    add_vocab(gguf.get(), saver);

    llama_model_params params = llama_model_default_params();
    params.progress_callback = silent_progress;
    std::vector<ggml_backend_dev_t> devices;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t device = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            devices.push_back(device);
            break;
        }
    }
    devices.push_back(nullptr);
    params.devices = devices.data();
    size_t seed = 20261227;
    return llama_model_ptr(llama_model_init_from_user(gguf.get(), set_tensor_data, &seed, params));
}

llama_context_ptr make_context(llama_model * model, bool kv_unified) {
    llama_context_params params = llama_context_default_params();
    params.n_ctx = 128;
    params.n_batch = 32;
    params.n_ubatch = 8;
    params.n_seq_max = 4;
    params.n_threads = 1;
    params.n_threads_batch = 1;
    params.kv_unified = kv_unified;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    return llama_context_ptr(llama_init_from_model(model, params));
}

int decode_streams(llama_context * ctx, const std::vector<std::vector<llama_token>> & streams) {
    llama_batch batch = llama_batch_init(32, 0, 4);
    int32_t row = 0;
    for (size_t seq = 0; seq < streams.size(); ++seq) {
        for (size_t pos = 0; pos < streams[seq].size(); ++pos) {
            batch.token[row] = streams[seq][pos];
            batch.pos[row] = static_cast<llama_pos>(pos);
            batch.n_seq_id[row] = 1;
            batch.seq_id[row][0] = static_cast<llama_seq_id>(seq);
            batch.logits[row] = 1;
            ++row;
        }
    }
    batch.n_tokens = row;
    const int result = llama_decode(ctx, batch);
    llama_batch_free(batch);
    return result;
}

} // namespace

int main() {
    CHECK(!llama_model_is_dspine(nullptr));
    CHECK(llama_model_dspine_num_proposals(nullptr) == 0);
    uint32_t target_count = 99;
    CHECK(llama_model_dspine_qsa_target_layers(nullptr, &target_count) == nullptr);
    CHECK(target_count == 0);
    CHECK(llama_dspine_warmup(nullptr) == false);
    CHECK(llama_dspine_draft_step(nullptr, nullptr, nullptr, 1) < 0);

    llama_model_ptr model = make_model();
    CHECK(model != nullptr);
    if (model == nullptr) {
        return EXIT_FAILURE;
    }

    CHECK(!llama_model_is_dspine(model.get()));
    CHECK(llama_model_dspine_num_proposals(model.get()) == 0);
    target_count = 99;
    CHECK(llama_model_dspine_qsa_target_layers(model.get(), &target_count) == nullptr);
    CHECK(target_count == 0);

    llama_context_ptr streams = make_context(model.get(), false);
    CHECK(streams != nullptr);
    if (streams == nullptr) {
        return EXIT_FAILURE;
    }

    const std::vector<std::vector<llama_token>> input = {
        { 1, 3, 7, 11 },
        { 1, 5, 9 },
        { 1, 4, 8, 12, 16 },
        { 1, 6 },
    };
    CHECK(decode_streams(streams.get(), input) == 0);
    CHECK(llama_get_logits_ith(streams.get(), 0) != nullptr);
    CHECK(llama_get_logits_ith(streams.get(), 1) != nullptr);
    CHECK(llama_get_logits_ith(streams.get(), 2) != nullptr);
    CHECK(llama_get_logits_ith(streams.get(), 3) != nullptr);

    llama_dspine_step_input invalid_input{};
    llama_token draft_token = 0;
    CHECK(llama_dspine_draft_step(streams.get(), &invalid_input, &draft_token, 1) < 0);

    llama_memory_t memory = llama_get_memory(streams.get());
    CHECK(llama_memory_seq_rm(memory, 1, 2, -1));
    const std::vector<std::vector<llama_token>> replacement = {
        { 17 },
    };
    llama_batch replacement_batch = llama_batch_init(4, 0, 4);
    replacement_batch.token[0] = replacement[0][0];
    replacement_batch.pos[0] = 2;
    replacement_batch.n_seq_id[0] = 1;
    replacement_batch.seq_id[0][0] = 1;
    replacement_batch.logits[0] = 1;
    replacement_batch.n_tokens = 1;
    CHECK(llama_decode(streams.get(), replacement_batch) == 0);
    llama_batch_free(replacement_batch);

    llama_context_ptr tree = make_context(model.get(), true);
    CHECK(tree != nullptr);
    if (tree != nullptr) {
        const std::vector<std::vector<llama_token>> prefix = { { 1, 3, 7 } };
        CHECK(decode_streams(tree.get(), prefix) == 0);

        const int8_t parents[] = { -1, 0, 1, 1 };
        CHECK(llama_set_tree_verify(tree.get(), parents, 4));
        llama_batch verify = llama_batch_init(8, 0, 4);
        const llama_token tokens[] = { 11, 13, 17, 19 };
        const llama_pos positions[] = { 3, 4, 4, 5 };
        for (int32_t i = 0; i < 4; ++i) {
            verify.token[i] = tokens[i];
            verify.pos[i] = positions[i];
            verify.n_seq_id[i] = 1;
            verify.seq_id[i][0] = 0;
            verify.logits[i] = 1;
        }
        verify.n_tokens = 4;
        CHECK(llama_decode(tree.get(), verify) == 0);
        for (int32_t i = 0; i < 4; ++i) {
            const float * logits = llama_get_logits_ith(tree.get(), i);
            CHECK(logits != nullptr);
            if (logits != nullptr) {
                CHECK(std::isfinite(logits[0]));
            }
        }
        // Reject the final branch cell before the follow-up decode.  This is
        // the public rollback path used when a deferred verify row loses.
        CHECK(llama_memory_seq_rm(llama_get_memory(tree.get()), 0, 5, -1));
        llama_batch_free(verify);

        CHECK(llama_set_tree_verify(tree.get(), nullptr, 0));
        llama_batch empty_draft = llama_batch_init(4, 0, 1);
        empty_draft.token[0] = 23;
        empty_draft.pos[0] = 5;
        empty_draft.n_seq_id[0] = 1;
        empty_draft.seq_id[0][0] = 0;
        empty_draft.logits[0] = 1;
        empty_draft.n_tokens = 1;
        CHECK(llama_decode(tree.get(), empty_draft) == 0);
        llama_batch_free(empty_draft);
    }

    return g_failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
