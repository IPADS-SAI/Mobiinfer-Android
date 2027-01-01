#pragma once

#include "llama.h"

#include <cstring>

namespace portable_moe {

// The direct Vulkan plan leaves these tensors file-backed for sparse reads.
inline constexpr char expert_pattern[] = R"(^blk\.[0-9]+\.ffn_(gate_up|gate|up|down)_exps\.weight$)";
inline constexpr char ple_pattern[] = R"(^per_layer_token_embd\.weight$)";

inline bool demand_page_hybrid(const llama_model_params & p, ggml_backend_buffer_type_t cpu,
                               const char * device) {
    const auto * rules = p.tensor_buft_overrides;
    return p.load_mode == LLAMA_LOAD_MODE_MMAP && p.no_host && !p.use_extra_bufts &&
           p.n_gpu_layers > 0 && device && std::strncmp(device, "Vulkan", 6) == 0 &&
           cpu && rules && rules[0].pattern && rules[0].buft == cpu &&
           std::strcmp(rules[0].pattern, expert_pattern) == 0 &&
           rules[1].pattern && rules[1].buft == cpu &&
           std::strcmp(rules[1].pattern, ple_pattern) == 0 && !rules[2].pattern;
}

} // namespace portable_moe
