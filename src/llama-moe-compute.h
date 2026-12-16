#pragma once

// Graph-side MoE compute contract and explicit Logical / File-Position / Slot ID
// decoupling primitives. No runtime state, heap, or backend dependencies.
//
// Invariant (3 disjoint index domains):
//   1. Logical expert ID (`moe_logical_id`): router / model expert index in
//      [0, n_expert). Consumed by router output, LRU/LFU policy, lookahead
//      history, full-table biases/scales, and LoRA adapters.
//   2. File record position (`moe_file_pos`): physical expert record index in
//      a shard file in [0, n_expert), derived from `moe_logical_id` through an
//      optional per-layer `expert_order` bijection. Consumed ONLY by storage
//      I/O offset calculation and packed shard checksum/materialization lookup.
//   3. Resident slot ID (`moe_slot_id`): physical slot index inside a layer's
//      prefill bank or decode window arena in [0, capacity). Consumed ONLY by
//      windowed main weight tensors (gate, up, down, gate_up).

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

struct ggml_tensor;

namespace llama_moe {

template <typename Tag>
struct moe_typed_id {
    int32_t value = -1;

    constexpr moe_typed_id() = default;
    constexpr explicit moe_typed_id(int32_t v) : value(v) {}

    constexpr bool valid() const { return value >= 0; }
    constexpr bool valid_for(int32_t limit) const { return value >= 0 && value < limit; }

    constexpr bool operator==(const moe_typed_id & other) const { return value == other.value; }
    constexpr bool operator!=(const moe_typed_id & other) const { return value != other.value; }
    constexpr bool operator< (const moe_typed_id & other) const { return value <  other.value; }
};

struct moe_logical_id_tag {};
struct moe_file_pos_tag   {};
struct moe_slot_id_tag    {};

using moe_logical_id = moe_typed_id<moe_logical_id_tag>;
using moe_file_pos   = moe_typed_id<moe_file_pos_tag>;
using moe_slot_id    = moe_typed_id<moe_slot_id_tag>;

// Map a logical expert ID to its physical file record position via an optional
// logical -> position permutation table. Returns an invalid moe_file_pos when
// the input or table entry is out of range.
inline moe_file_pos resolve_file_pos(
        moe_logical_id logical,
        const std::vector<int32_t> * logical_to_pos,
        int32_t n_expert) {
    if (n_expert <= 0 || !logical.valid_for(n_expert)) {
        return moe_file_pos{};
    }
    if (!logical_to_pos) {
        return moe_file_pos{ logical.value };
    }
    if ((size_t) logical.value >= logical_to_pos->size()) {
        return moe_file_pos{};
    }
    const int32_t pos = (*logical_to_pos)[(size_t) logical.value];
    if (pos < 0 || pos >= n_expert) {
        return moe_file_pos{};
    }
    return moe_file_pos{ pos };
}

// Compute the byte offset of a tensor family record within a shard file from
// its physical file position. Throws std::invalid_argument on invalid inputs
// or std::overflow_error on size_t overflow.
inline size_t file_record_offset(
        moe_file_pos pos,
        size_t expert_stride,
        size_t family_offset) {
    if (!pos.valid() || expert_stride == 0) {
        throw std::invalid_argument("invalid MoE file position or expert stride");
    }
    const size_t idx = (size_t) pos.value;
    if (idx > (std::numeric_limits<size_t>::max() - family_offset) / expert_stride) {
        throw std::overflow_error("MoE file record offset overflow");
    }
    return idx * expert_stride + family_offset;
}

// Every weight role declares which index domain its expert axis consumes.
// Full expert tables (bias/scale/LoRA A/B) use LOGICAL; windowed main matrices
// use SLOT; storage I/O uses FILE_POS (never bound as a graph tensor index);
// tensors without an expert axis use NONE.
enum class moe_index_domain : uint8_t {
    MOE_INDEX_DOMAIN_NONE     = 0,
    MOE_INDEX_DOMAIN_LOGICAL  = 1,
    MOE_INDEX_DOMAIN_FILE_POS = 2,
    MOE_INDEX_DOMAIN_SLOT     = 3,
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

// Raw role pointers as passed by the model layer.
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
    if (k < 0) {
        k = 0;
    }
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
        case moe_index_domain::MOE_INDEX_DOMAIN_FILE_POS:
        case moe_index_domain::MOE_INDEX_DOMAIN_NONE:
            return nullptr;
    }
    return nullptr;
}

} // namespace llama_moe
