#pragma once

#include "llama-moe-model-spec.h"

namespace llama_moe {

// Static access constraints. Row counts, LoRA and device readiness are checked
// against the live graph/context after this model-level plan has been built.
enum class moe_path_limit : uint8_t {
    MOE_PATH_LIMIT_NONE,
    MOE_PATH_LIMIT_NATIVE_GGUF,
    MOE_PATH_LIMIT_DENSE_LAYER,
    MOE_PATH_LIMIT_MTP_LAYER,
    MOE_PATH_LIMIT_UNSUPPORTED_MODEL,
    MOE_PATH_LIMIT_SPLIT_LAYOUT_REQUIRED,
};

struct moe_layer_execution {
    uint8_t families = 0;
    bool slots = false;
    bool standard_split = false;
    bool paging = false;
    moe_path_limit paging_limit = moe_path_limit::MOE_PATH_LIMIT_NATIVE_GGUF;

    const char * paging_reason() const {
        switch (paging_limit) {
            case moe_path_limit::MOE_PATH_LIMIT_NONE:
                return "eligible";
            case moe_path_limit::MOE_PATH_LIMIT_NATIVE_GGUF:
                return "ordinary GGUF uses native expert tensors";
            case moe_path_limit::MOE_PATH_LIMIT_DENSE_LAYER:
                return "dense layer has no routed experts";
            case moe_path_limit::MOE_PATH_LIMIT_MTP_LAYER:
                return "MTP is outside the main expert slot context";
            case moe_path_limit::MOE_PATH_LIMIT_UNSUPPORTED_MODEL:
                return "model does not declare chunk paging";
            case moe_path_limit::MOE_PATH_LIMIT_SPLIT_LAYOUT_REQUIRED:
                return "chunk paging requires separate gate/up/down families";
        }
        return "invalid MoE execution plan";
    }
};

inline moe_layer_execution compile_moe_layer_execution(
        const moe_model_spec & spec,
        const moe_layer_decl & layer,
        uint8_t families,
        bool external) {
    moe_layer_execution out;
    out.families = families;
    if (!external) {
        return out;
    }
    if (layer.ffn != moe_layer_ffn::MOE_LAYER_FFN_ROUTED) {
        out.paging_limit = moe_path_limit::MOE_PATH_LIMIT_DENSE_LAYER;
        return out;
    }
    if (layer.stage != moe_layer_stage::MOE_LAYER_STAGE_TRUNK) {
        out.paging_limit = moe_path_limit::MOE_PATH_LIMIT_MTP_LAYER;
        return out;
    }
    out.slots = moe_expert_layout_valid(families);
    out.standard_split = families == moe_expert_family_split;
    out.paging = out.slots && out.standard_split && spec.chunk_paging;
    out.paging_limit = !spec.chunk_paging
        ? moe_path_limit::MOE_PATH_LIMIT_UNSUPPORTED_MODEL
        : (!out.standard_split
            ? moe_path_limit::MOE_PATH_LIMIT_SPLIT_LAYOUT_REQUIRED
            : moe_path_limit::MOE_PATH_LIMIT_NONE);
    return out;
}

inline const char * paging_rejection(const std::vector<moe_layer_execution> & plan) {
    bool routed = false;
    for (const auto & layer : plan) {
        if (!layer.slots) {
            continue;
        }
        routed = true;
        if (!layer.paging) {
            return layer.paging_reason();
        }
    }
    return routed ? nullptr : "no external routed layers";
}

} // namespace llama_moe
