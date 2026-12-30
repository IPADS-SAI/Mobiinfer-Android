#pragma once

#include "ggml-cpp.h"
#include "llama-cpp.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

inline llama_model_ptr make_duplex_hybrid_model() {
    gguf_context_ptr gguf(gguf_init_empty());
    gguf_set_val_str(gguf.get(), "general.architecture", "qwen35moe");
    const std::pair<const char *, uint32_t> dimensions[] = {
        {"context_length", 4096}, {"embedding_length", 32},
        {"block_count", 4}, {"full_attention_interval", 4}, {"feed_forward_length", 64},
        {"attention.head_count", 2}, {"attention.head_count_kv", 1},
        {"attention.key_length", 16}, {"attention.value_length", 16},
        {"rope.dimension_count", 16}, {"expert_feed_forward_length", 32},
        {"expert_shared_feed_forward_length", 32}, {"expert_count", 2}, {"expert_used_count", 1},
        {"ssm.conv_kernel", 4}, {"ssm.state_size", 16}, {"ssm.time_step_rank", 2},
        {"ssm.inner_size", 32}, {"ssm.group_count", 1},
    };
    for (const auto & entry : dimensions) {
        const std::string key = std::string("qwen35moe.") + entry.first;
        gguf_set_val_u32(gguf.get(), key.c_str(), entry.second);
    }
    gguf_set_val_f32(gguf.get(), "qwen35moe.attention.layer_norm_rms_epsilon", 1e-5f);
    const uint32_t sections[] = {4, 2, 2, 0};
    gguf_set_arr_data(gguf.get(), "qwen35moe.rope.dimension_sections", GGUF_TYPE_UINT32, sections, 4);
    gguf_set_val_str(gguf.get(), "tokenizer.ggml.model", "llama");
    std::vector<const char *> tokens = {"<unk>", "<s>", "</s>", "▁", "a", "b", "c", "<|im_start|>", "<|im_end|>"};
    std::vector<int32_t> types = {2, 3, 3, 1, 1, 1, 1, 3, 3};
    std::array<std::array<char, 7>, 256> bytes{};
    for (unsigned i = 0; i < bytes.size(); ++i) {
        std::snprintf(bytes[i].data(), bytes[i].size(), "<0x%02X>", i);
        tokens.push_back(bytes[i].data());
        types.push_back(6);
    }
    const std::vector<float> scores(tokens.size(), 0.0f);
    gguf_set_val_u32(gguf.get(), "qwen35moe.vocab_size", tokens.size());
    gguf_set_arr_str(gguf.get(), "tokenizer.ggml.tokens", tokens.data(), tokens.size());
    gguf_set_arr_data(gguf.get(), "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
    gguf_set_arr_data(gguf.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    gguf_set_val_u32(gguf.get(), "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(gguf.get(), "tokenizer.ggml.eos_token_id", 2);
    gguf_set_val_u32(gguf.get(), "tokenizer.ggml.unknown_token_id", 0);

    ggml_backend_dev_t devices[] = {nullptr};
    auto params = llama_model_default_params();
    params.devices = devices;
    params.n_gpu_layers = 0;
    uint32_t rng = 12345;
    return llama_model_ptr(llama_model_init_from_user(gguf.get(),
        [](ggml_tensor * tensor, void * data) {
            auto & rng = *static_cast<uint32_t *>(data);
            std::vector<float> weights(ggml_nelements(tensor));
            for (auto & weight : weights) {
                rng = 1664525u * rng + 1013904223u;
                weight = (int(rng >> 24) - 128) * 0.001f;
            }
            ggml_backend_tensor_set(tensor, weights.data(), 0, ggml_nbytes(tensor));
        }, &rng, params));
}
