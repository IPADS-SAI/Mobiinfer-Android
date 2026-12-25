#pragma once

#include "llama-arch.h"
#include "llama-moe-compute.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace llama_moe {

// Routed expert weight families present in one layer of an external manifest.
enum moe_expert_family_bit : uint8_t {
    MOE_EXPERT_FAMILY_BIT_GATE    = 1u << 0,
    MOE_EXPERT_FAMILY_BIT_UP      = 1u << 1,
    MOE_EXPERT_FAMILY_BIT_DOWN    = 1u << 2,
    MOE_EXPERT_FAMILY_BIT_GATE_UP = 1u << 3,
};

// Reject empty paths, root/drive paths, backslashes, embedded NULs, trailing
// or repeated slashes, and '.' / '..' segments.
inline bool valid_shard_path(const std::filesystem::path & name) {
    const auto & raw = name.native();
    if (raw.empty() || name.has_root_path() || name.has_root_name()) {
        return false;
    }
    using char_t = std::filesystem::path::value_type;
    size_t start = 0;
    while (true) {
        size_t sep = start;
        while (sep < raw.size() && raw[sep] != (char_t) '/') {
            if (raw[sep] == (char_t) '\0' || raw[sep] == (char_t) '\\') {
                return false;
            }
            ++sep;
        }
        const size_t len = sep - start;
        if (len == 0) {
            return false; // leading, trailing, or repeated '/'
        }
        if (len == 1 && raw[start] == (char_t) '.') {
            return false;
        }
        if (len == 2 && raw[start] == (char_t) '.' && raw[start + 1] == (char_t) '.') {
            return false;
        }
        if (sep == raw.size()) {
            break;
        }
        start = sep + 1;
    }
    return true;
}

struct moe_expert_family {
    moe_expert_role role;
    uint8_t bit;
    llm_tensor tensor;
    const char * name;
};

inline constexpr std::array<moe_expert_family, 4> expert_families = {{
#define LLAMA_MOE_EXPERT_ROLE(role, key) \
    { moe_expert_role::MOE_EXPERT_ROLE_##key, MOE_EXPERT_FAMILY_BIT_##key, LLM_TENSOR_FFN_##key##_EXPS, "ffn_" #role "_exps" },
#include "llama-moe-expert-roles.inc"
#undef LLAMA_MOE_EXPERT_ROLE
}};

inline int expert_family_index(uint8_t bit) {
    for (size_t i = 0; i < expert_families.size(); ++i) {
        if (expert_families[i].bit == bit) {
            return (int) i;
        }
    }
    throw std::invalid_argument("invalid MoE tensor role");
}

inline uint8_t routed_family_bit(const std::string & family) {
    for (const auto & role : expert_families) {
        if (family == role.name) {
            return role.bit;
        }
    }
    return 0;
}

inline constexpr uint8_t moe_expert_family_split =
    MOE_EXPERT_FAMILY_BIT_GATE | MOE_EXPERT_FAMILY_BIT_UP | MOE_EXPERT_FAMILY_BIT_DOWN;
inline constexpr uint8_t moe_expert_family_fused =
    MOE_EXPERT_FAMILY_BIT_GATE_UP | MOE_EXPERT_FAMILY_BIT_DOWN;
inline constexpr uint8_t moe_expert_family_no_gate =
    MOE_EXPERT_FAMILY_BIT_UP | MOE_EXPERT_FAMILY_BIT_DOWN;

inline bool moe_expert_layout_valid(uint8_t families) {
    return families == moe_expert_family_split || families == moe_expert_family_fused;
}

inline const char * moe_expert_layout_name(uint8_t families) {
    if (families == moe_expert_family_split) {
        return "split(gate,up,down)";
    }
    if (families == moe_expert_family_fused) {
        return "fused(gate_up,down)";
    }
    if (families == moe_expert_family_no_gate) {
        return "no-gate(up,down)";
    }
    return "invalid";
}

// Physical on-disk expert pack layout declared by manifest `backend_layout`.
enum class moe_pack_layout : uint8_t {
    MOE_PACK_LAYOUT_RAW = 0,
    MOE_PACK_LAYOUT_HEXAGON_TILED_V1 = 1,
    MOE_PACK_LAYOUT_HEXAGON_TILED_Q3K_COMPACT_V1 = 2,
    MOE_PACK_LAYOUT_UNKNOWN = 255,
};

inline moe_pack_layout parse_moe_pack_layout(const std::string & backend_layout) {
    if (backend_layout.empty()) {
        return moe_pack_layout::MOE_PACK_LAYOUT_RAW;
    }
    if (backend_layout == "hexagon-tiled-v1") {
        return moe_pack_layout::MOE_PACK_LAYOUT_HEXAGON_TILED_V1;
    }
    if (backend_layout == "hexagon-tiled-q3k-compact-v1") {
        return moe_pack_layout::MOE_PACK_LAYOUT_HEXAGON_TILED_Q3K_COMPACT_V1;
    }
    return moe_pack_layout::MOE_PACK_LAYOUT_UNKNOWN;
}

inline const char * moe_pack_layout_name(moe_pack_layout layout) {
    switch (layout) {
        case moe_pack_layout::MOE_PACK_LAYOUT_RAW:
            return "raw";
        case moe_pack_layout::MOE_PACK_LAYOUT_HEXAGON_TILED_V1:
            return "hexagon-tiled-v1";
        case moe_pack_layout::MOE_PACK_LAYOUT_HEXAGON_TILED_Q3K_COMPACT_V1:
            return "hexagon-tiled-q3k-compact-v1";
        case moe_pack_layout::MOE_PACK_LAYOUT_UNKNOWN:
            break;
    }
    return "unknown";
}

inline bool moe_pack_is_tiled(moe_pack_layout layout) {
    return layout == moe_pack_layout::MOE_PACK_LAYOUT_HEXAGON_TILED_V1 ||
           layout == moe_pack_layout::MOE_PACK_LAYOUT_HEXAGON_TILED_Q3K_COMPACT_V1;
}

inline bool moe_pack_requires_checksums(moe_pack_layout layout) {
    return layout == moe_pack_layout::MOE_PACK_LAYOUT_HEXAGON_TILED_Q3K_COMPACT_V1;
}

inline bool moe_pack_is_compact_q3k(moe_pack_layout layout, ggml_type type) {
    return layout == moe_pack_layout::MOE_PACK_LAYOUT_HEXAGON_TILED_Q3K_COMPACT_V1 &&
           type == GGML_TYPE_Q3_K;
}

enum moe_model_layout_bit : uint8_t {
    MOE_MODEL_LAYOUT_BIT_SPLIT   = 1u << 0,
    MOE_MODEL_LAYOUT_BIT_FUSED   = 1u << 1,
    MOE_MODEL_LAYOUT_BIT_NO_GATE = 1u << 2,
};

// Logical layer roles are independent of the physical family layout and of
// the execution path chosen for a particular backend/context.
enum class moe_layer_stage : uint8_t {
    MOE_LAYER_STAGE_TRUNK = 0,
    MOE_LAYER_STAGE_MTP   = 1,
};

enum class moe_layer_ffn : uint8_t {
    MOE_LAYER_FFN_DENSE  = 0,
    MOE_LAYER_FFN_ROUTED = 1,
};

struct moe_layer_decl {
    moe_layer_stage stage = moe_layer_stage::MOE_LAYER_STAGE_TRUNK;
    moe_layer_ffn ffn = moe_layer_ffn::MOE_LAYER_FFN_ROUTED;
    bool has_router = true;
    bool has_gate = true;        // routed Gate projection; false describes an up->act->down layer
    bool has_shared = false;     // shared expert branch on the same layer
    uint8_t allowed_layouts = 0; // MOE_MODEL_LAYOUT_BIT_* legal for this layer
};

struct moe_model_spec {
    bool external_experts = false;
    bool dynamic_window = false;
    bool phase_reuse = false;
    bool shared_pf_dec_pool = false;
    bool chunk_paging = false;
    bool hybrid_gdn = false;
    bool prefill_acceleration = false;
    uint8_t expert_layouts = 0;
    bool mtp = false;
};

inline uint8_t moe_model_layout_bit_for(uint8_t families) {
    if (families == moe_expert_family_split) {
        return MOE_MODEL_LAYOUT_BIT_SPLIT;
    }
    if (families == moe_expert_family_fused) {
        return MOE_MODEL_LAYOUT_BIT_FUSED;
    }
    if (families == moe_expert_family_no_gate) {
        return MOE_MODEL_LAYOUT_BIT_NO_GATE;
    }
    return 0;
}

inline bool moe_model_supports_layout(const moe_model_spec & spec, uint8_t families) {
    const uint8_t bit = moe_model_layout_bit_for(families);
    return bit != 0 && (spec.expert_layouts & bit) != 0;
}

inline bool moe_model_supports_layer_layout(const moe_layer_decl & layer, uint8_t families) {
    const uint8_t bit = moe_model_layout_bit_for(families);
    return bit != 0 && (layer.allowed_layouts & bit) != 0;
}

struct moe_model_meta {
    uint32_t n_layer = 0;
    uint32_t nextn_predict_layers = 0;
    uint32_t n_expert = 0;
    uint32_t n_expert_used = 0;
    int64_t n_embd = 0;
    int64_t n_ff_exp = 0;
    uint32_t n_layer_dense_lead = 0;
};

inline std::pair<int64_t, int64_t> moe_expert_shape(uint8_t family_bit, const moe_model_meta & meta) {
    if (meta.n_embd <= 0 || meta.n_ff_exp <= 0 ||
        meta.n_ff_exp > std::numeric_limits<int64_t>::max() / 2) {
        throw std::invalid_argument("MoE expert shape mismatch: invalid model dimensions");
    }
    switch (family_bit) {
        case MOE_EXPERT_FAMILY_BIT_DOWN:
            return { meta.n_ff_exp, meta.n_embd };
        case MOE_EXPERT_FAMILY_BIT_GATE_UP:
            return { meta.n_embd, meta.n_ff_exp * 2 };
        case MOE_EXPERT_FAMILY_BIT_GATE:
        case MOE_EXPERT_FAMILY_BIT_UP:
            return { meta.n_embd, meta.n_ff_exp };
        default:
            throw std::invalid_argument("invalid MoE tensor family bit");
    }
}

inline size_t moe_expert_bytes_expected(ggml_type type, int64_t cols, int64_t rows) {
    if ((int) type < 0 || type >= GGML_TYPE_COUNT || cols <= 0 || rows <= 0) {
        return 0;
    }
    const int64_t block = ggml_blck_size(type);
    const size_t type_bytes = ggml_type_size(type);
    if (block <= 0 || type_bytes == 0 || (cols % block) != 0) {
        return 0;
    }
    const uint64_t blocks_per_row = (uint64_t) (cols / block);
    if (blocks_per_row > std::numeric_limits<size_t>::max() / type_bytes) {
        return 0;
    }
    const size_t row_bytes = (size_t) blocks_per_row * type_bytes;
    if ((uint64_t) rows > std::numeric_limits<size_t>::max() / row_bytes) {
        return 0;
    }
    return row_bytes * (size_t) rows;
}

inline bool moe_expert_bytes_valid(ggml_type type, int64_t cols, int64_t rows, size_t bytes_per_expert) {
    const size_t expected = moe_expert_bytes_expected(type, cols, rows);
    return expected != 0 && expected == bytes_per_expert;
}

struct moe_model_declaration {
    llm_arch arch = LLM_ARCH_UNKNOWN;
    moe_model_spec spec;
    moe_model_meta meta;
    std::vector<moe_layer_decl> layers;

    const moe_layer_decl * at(uint32_t il) const {
        return il < layers.size() ? &layers[il] : nullptr;
    }

    uint32_t routed_layer_count() const {
        uint32_t count = 0;
        for (const auto & layer : layers) {
            if (layer.ffn == moe_layer_ffn::MOE_LAYER_FFN_ROUTED) {
                ++count;
            }
        }
        return count;
    }

    uint32_t trunk_routed_layer_count() const {
        uint32_t count = 0;
        for (const auto & layer : layers) {
            if (layer.stage == moe_layer_stage::MOE_LAYER_STAGE_TRUNK &&
                layer.ffn == moe_layer_ffn::MOE_LAYER_FFN_ROUTED) {
                ++count;
            }
        }
        return count;
    }
};

struct moe_model_registration {
    llm_arch arch = LLM_ARCH_UNKNOWN;
    moe_model_spec spec;
    moe_layer_decl trunk;
    moe_layer_decl mtp;
    // Optional fixed per-layer overrides (e.g. dense leading blocks or mixed
    // router layers). Indices refer to absolute layer numbers in [0, n_layer).
    std::vector<std::pair<uint32_t, moe_layer_decl>> overrides;
};

inline moe_model_registration qwen3_registration(llm_arch arch) {
    moe_model_registration reg;
    reg.arch = arch;
    reg.spec.external_experts = true;
    reg.spec.expert_layouts = MOE_MODEL_LAYOUT_BIT_SPLIT;
    reg.trunk.allowed_layouts = reg.spec.expert_layouts;
    return reg;
}

inline moe_model_registration qwen_hybrid_registration(llm_arch arch) {
    auto reg = qwen3_registration(arch);
    auto & spec = reg.spec;
    spec.dynamic_window = true;
    spec.phase_reuse = true;
    spec.shared_pf_dec_pool = true;
    spec.chunk_paging = true;
    spec.hybrid_gdn = true;
    spec.prefill_acceleration = true;
    spec.mtp = true;
    spec.expert_layouts |= MOE_MODEL_LAYOUT_BIT_FUSED;
    reg.trunk.has_shared = true;
    reg.trunk.allowed_layouts = spec.expert_layouts;
    reg.mtp = reg.trunk;
    reg.mtp.stage = moe_layer_stage::MOE_LAYER_STAGE_MTP;
    return reg;
}

inline moe_model_registration minicpm5_moe_registration(llm_arch arch) {
    auto reg = qwen3_registration(arch);
    auto & spec = reg.spec;
    spec.dynamic_window = true;
    spec.phase_reuse = true;
    spec.shared_pf_dec_pool = true;
    spec.chunk_paging = true;
    spec.prefill_acceleration = true;
    spec.expert_layouts |= MOE_MODEL_LAYOUT_BIT_FUSED;
    reg.trunk.has_shared = true;
    reg.trunk.allowed_layouts = spec.expert_layouts;
    return reg;
}

inline moe_model_registration deepseek2_registration(llm_arch arch) {
    auto reg = qwen3_registration(arch);
    reg.trunk.has_shared = true;
    return reg;
}

inline const moe_model_registration * moe_model_registration_for(llm_arch arch) {
    switch (arch) {
#define LLAMA_MOE_MODEL(id, cls, describe) \
        case id: { static const auto entry = describe(id); return &entry; }
#include "models/moe-registry.inc"
#undef LLAMA_MOE_MODEL
        default:
            return nullptr;
    }
}

inline moe_model_spec moe_model_spec_for(llm_arch arch) {
    const auto * reg = moe_model_registration_for(arch);
    return reg ? reg->spec : moe_model_spec{};
}

inline const char * moe_chunk_paging_arch_rejection(llm_arch arch) {
    if (!moe_model_spec_for(arch).chunk_paging) {
        return "architecture does not declare chunk_paging support in moe_model_spec";
    }
    return nullptr;
}

inline moe_model_declaration moe_model_build_declaration(
        const moe_model_registration & reg, const moe_model_meta & meta) {
    if (meta.n_layer == 0) {
        throw std::invalid_argument("MoE model declaration requires n_layer > 0");
    }
    if (meta.nextn_predict_layers >= meta.n_layer) {
        throw std::invalid_argument("MoE model nextn_predict_layers must be smaller than n_layer");
    }
    if (meta.nextn_predict_layers > 0 && !reg.spec.mtp) {
        throw std::invalid_argument("MoE model does not declare MTP layers");
    }

    moe_model_declaration out;
    out.arch = reg.arch;
    out.spec = reg.spec;
    out.meta = meta;
    const uint32_t first_mtp = meta.n_layer - meta.nextn_predict_layers;
    if (meta.n_layer_dense_lead > first_mtp) {
        throw std::invalid_argument("MoE model n_layer_dense_lead exceeds trunk layers");
    }
    out.layers.assign(first_mtp, reg.trunk);
    out.layers.resize(meta.n_layer, reg.mtp);
    for (uint32_t il = 0; il < meta.n_layer_dense_lead; ++il) {
        out.layers[il].ffn = moe_layer_ffn::MOE_LAYER_FFN_DENSE;
        out.layers[il].has_shared = false;
        out.layers[il].allowed_layouts = 0;
    }
    for (const auto & entry : reg.overrides) {
        if (entry.first >= meta.n_layer) {
            throw std::invalid_argument("MoE layer override out of range");
        }
        out.layers[entry.first] = entry.second;
    }
    for (uint32_t il = 0; il < meta.n_layer; ++il) {
        auto & layer = out.layers[il];
        layer.stage = il < first_mtp
            ? moe_layer_stage::MOE_LAYER_STAGE_TRUNK
            : moe_layer_stage::MOE_LAYER_STAGE_MTP;
    }
    return out;
}

inline moe_model_declaration moe_model_declare(
        llm_arch arch, const moe_model_meta & meta, const moe_model_registration * reg) {
    if (!reg) {
        moe_model_declaration out;
        out.arch = arch;
        out.meta = meta;
        return out;
    }
    if (reg->arch != arch) {
        throw std::invalid_argument("MoE adapter and model architecture disagree");
    }
    return moe_model_build_declaration(*reg, meta);
}

inline moe_model_declaration moe_model_declare(llm_arch arch, const moe_model_meta & meta) {
    return moe_model_declare(arch, meta, moe_model_registration_for(arch));
}

} // namespace llama_moe
