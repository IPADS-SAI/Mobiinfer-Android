#pragma once

// Graph-side MoE compute contract shared by the native graph builder and the
// LoRA adapter. No runtime state, heap, or backend dependencies.

#include <cstdint>
#include <cstring>

struct ggml_tensor;

namespace llama_moe {

// Every weight role declares which index space its expert axis consumes.
// Full expert tables (bias/scale/LoRA A/B) use logical IDs; windowed main
// matrices use the current slot IDs; tensors without an expert axis use none.
enum class moe_index_domain : uint8_t {
    MOE_INDEX_DOMAIN_NONE    = 0,
    MOE_INDEX_DOMAIN_LOGICAL = 1,
    MOE_INDEX_DOMAIN_SLOT    = 2,
};

enum class moe_expert_role : uint8_t {
    MOE_EXPERT_ROLE_UP,
    MOE_EXPERT_ROLE_GATE,
    MOE_EXPERT_ROLE_DOWN,
    MOE_EXPERT_ROLE_GATE_UP,
    MOE_EXPERT_ROLE_UP_BIAS,
    MOE_EXPERT_ROLE_GATE_BIAS,
    MOE_EXPERT_ROLE_DOWN_BIAS,
    MOE_EXPERT_ROLE_GATE_UP_BIAS,
    MOE_EXPERT_ROLE_UP_SCALE,
    MOE_EXPERT_ROLE_GATE_SCALE,
    MOE_EXPERT_ROLE_DOWN_SCALE,
};

inline moe_index_domain moe_role_index_domain(moe_expert_role role) {
    switch (role) {
        case moe_expert_role::MOE_EXPERT_ROLE_UP:
        case moe_expert_role::MOE_EXPERT_ROLE_GATE:
        case moe_expert_role::MOE_EXPERT_ROLE_DOWN:
        case moe_expert_role::MOE_EXPERT_ROLE_GATE_UP:
            return moe_index_domain::MOE_INDEX_DOMAIN_SLOT;
        case moe_expert_role::MOE_EXPERT_ROLE_UP_BIAS:
        case moe_expert_role::MOE_EXPERT_ROLE_GATE_BIAS:
        case moe_expert_role::MOE_EXPERT_ROLE_DOWN_BIAS:
        case moe_expert_role::MOE_EXPERT_ROLE_GATE_UP_BIAS:
        case moe_expert_role::MOE_EXPERT_ROLE_UP_SCALE:
        case moe_expert_role::MOE_EXPERT_ROLE_GATE_SCALE:
        case moe_expert_role::MOE_EXPERT_ROLE_DOWN_SCALE:
            return moe_index_domain::MOE_INDEX_DOMAIN_LOGICAL;
    }
    return moe_index_domain::MOE_INDEX_DOMAIN_NONE;
}

struct moe_role_binding {
    ggml_tensor * tensor = nullptr;
    moe_index_domain domain = moe_index_domain::MOE_INDEX_DOMAIN_NONE;
    // Canonical GGUF weight name (e.g. blk.3.ffn_up_exps.weight) used to bind
    // LoRA A/B. Never derived from a view's name (which may carry .dec).
    const char * weight_name = nullptr;
};

inline moe_role_binding moe_bind_role(moe_expert_role role, ggml_tensor * tensor) {
    moe_role_binding binding;
    binding.tensor = tensor;
    binding.domain = moe_role_index_domain(role);
    return binding;
}

struct moe_weight_bindings {
    moe_role_binding up;
    moe_role_binding gate;
    moe_role_binding down;
    moe_role_binding gate_up;
    moe_role_binding up_bias;
    moe_role_binding gate_bias;
    moe_role_binding down_bias;
    moe_role_binding gate_up_bias;
    moe_role_binding up_scale;
    moe_role_binding gate_scale;
    moe_role_binding down_scale;
};

// Raw role pointers as passed by the model layer. Kept separate from the
// resolved bindings so the existing build_moe_ffn entry points do not grow.
struct moe_weight_tensors {
    ggml_tensor * up = nullptr;
    ggml_tensor * up_bias = nullptr;
    ggml_tensor * up_scale = nullptr;
    ggml_tensor * gate = nullptr;
    ggml_tensor * gate_bias = nullptr;
    ggml_tensor * gate_scale = nullptr;
    ggml_tensor * down = nullptr;
    ggml_tensor * down_bias = nullptr;
    ggml_tensor * down_scale = nullptr;
    ggml_tensor * gate_up = nullptr;
    ggml_tensor * gate_up_bias = nullptr;
};

// Standard routed-expert result: logical IDs and weights in the model's rank
// order. Slot IDs are resolved by the executor, never stored in the result.
struct moe_route_result {
    int layer = -1;
    ggml_tensor * expert_ids = nullptr; // I32 [K_active, n_rows]
    ggml_tensor * weights = nullptr;    // F32 [1, K_active, n_rows]
    int64_t n_expert = 0;
    int64_t n_expert_used = 0;          // K_active
    int64_t n_rows = 0;
    int64_t n_reduce = 0;               // capped reduction ranks (warmup)
    bool weight_before_ffn = false;
};

struct moe_rank_range {
    int64_t begin = 0;
    int64_t end = 0;

    int64_t width() const { return end > begin ? end - begin : 0; }
};

// matmul_split: ranks [0, K - split) run in phase A and ranks
// [K - split, K) run in phase B. Concatenating A then B restores the original
// model rank order; the caller must reduce only once after concatenation.
inline void moe_matmul_split_ranges(int64_t k, int64_t split, moe_rank_range & a, moe_rank_range & b) {
    if (split < 0) {
        split = 0;
    }
    if (split > k) {
        split = k;
    }
    a.begin = 0;
    a.end = k - split;
    b.begin = k - split;
    b.end = k;
}

inline ggml_tensor * moe_binding_ids(const moe_role_binding & binding,
                                     ggml_tensor * logical_ids,
                                     ggml_tensor * slot_ids) {
    switch (binding.domain) {
        case moe_index_domain::MOE_INDEX_DOMAIN_SLOT:
            return slot_ids;
        case moe_index_domain::MOE_INDEX_DOMAIN_LOGICAL:
            return logical_ids;
        case moe_index_domain::MOE_INDEX_DOMAIN_NONE:
            return nullptr;
    }
    return nullptr;
}

} // namespace llama_moe
