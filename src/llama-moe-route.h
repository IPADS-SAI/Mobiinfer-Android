#pragma once

// Pure graph-side routing topology, lookahead targets, and execution-path
// predicates shared with the MoE slot scheduler. No ggml/llama dependencies.

#include <cstdint>
#include <vector>

namespace llama_moe {
namespace route {

inline int32_t active_layer_count(int32_t total_layers, int32_t nextn_predict_layers) {
    if (total_layers <= 0) {
        return 0;
    }
    if (nextn_predict_layers <= 0 || nextn_predict_layers >= total_layers) {
        return total_layers;
    }
    return total_layers - nextn_predict_layers;
}

inline bool is_decode_window(int64_t n_rows, int32_t decode_window, int32_t window_max_rows) {
    return decode_window > 0 && n_rows > 0 && n_rows <= (int64_t) window_max_rows;
}

// Upper bound of llama_moe_env_config::lookahead_horizon.
inline constexpr int32_t max_lookahead_horizon = 8;

// ordinal[packed block] is the original zero-based horizon. The graph may
// omit resident targets, but history, H1 and refresh use the original distance.
struct prediction_blocks {
    int32_t count = 0;
    uint8_t ordinal[max_lookahead_horizon] = {};

    bool matches(int64_t cols, int64_t rows, int32_t width, int32_t n_rows, bool logits) const {
        if (width <= 0 || n_rows <= 0) {
            return false;
        }
        return logits
            ? (cols == width && rows == int64_t(n_rows) * (1 + count))
            : (count > 0 && cols == int64_t(width) * count && rows == n_rows);
    }

    uint8_t mask() const {
        uint8_t result = 0;
        for (int i = 0; i < count; ++i) {
            result |= (uint8_t) (1u << ordinal[i]);
        }
        return result;
    }
};

struct lookahead_targets {
    int32_t count = 0;
    int32_t layers[max_lookahead_horizon] = {};

    template <class Keep>
    prediction_blocks select(Keep keep) const {
        prediction_blocks out;
        for (int i = 0; i < count; ++i) {
            if (keep(layers[i])) {
                out.ordinal[out.count++] = (uint8_t) i;
            }
        }
        return out;
    }

    // A two-bank reader may never overwrite its live source bank. The
    // final routed layer is served by the existing demand path.
    int32_t prefill_target(int32_t source, int32_t last_routed) const {
        return count > 0 && layers[0] < last_routed && ((source ^ layers[0]) & 1)
            ? layers[0]
            : -1;
    }
};

// Consecutive routed layers after `source`, stopping at the first dense layer
// (no router) or at the effective trunk boundary. `source` itself must route.
template <typename HasRouterFn>
inline lookahead_targets build_lookahead_targets(
        int32_t source,
        int32_t end_layer,
        int32_t horizon,
        HasRouterFn && has_router,
        const std::vector<int32_t> * explicit_edges = nullptr) {
    lookahead_targets out;
    if (source < 0 || end_layer <= 0 || source >= end_layer || !has_router(source)) {
        return out;
    }
    const int32_t h = horizon <= 0 ? 0
        : (horizon > max_lookahead_horizon ? max_lookahead_horizon : horizon);
    if (explicit_edges) {
        int32_t prev = source;
        for (int32_t target : *explicit_edges) {
            if (target <= prev || target >= end_layer || !has_router(target)) {
                return {};
            }
            if (out.count < h) {
                out.layers[out.count++] = target;
            }
            prev = target;
        }
        return out;
    }
    for (int32_t k = 1; k <= h; ++k) {
        const int32_t target = source + k;
        if (target >= end_layer || !has_router(target)) {
            break;
        }
        out.layers[out.count++] = target;
    }
    return out;
}

enum class exec_path : uint8_t {
    EXEC_PATH_NONE = 0,
    EXEC_PATH_PREFILL_SPLIT,    // 1. two-bank prefill split overlap
    EXEC_PATH_DSP_ALL_RESIDENT, // 2. all-resident DSP GET_ROWS slot table
    EXEC_PATH_DSP_STAGE2,       // 3. partial-resident DSP MOE_MAP_SLOTS
    EXEC_PATH_DECODE_SPLIT,     // 4. decode Phase A/B overlap
    EXEC_PATH_SLOT_MAP,         // 5. regular slot mapping (optional matmul split)
};

inline bool can_split_experts(bool decode_window, bool split_layout, int32_t matmul_split,
                              int64_t n_expert_used) {
    return decode_window && split_layout && matmul_split > 0 && n_expert_used > matmul_split;
}

inline bool prefill_split_allowed(bool decode_window, bool split_layout, bool enabled,
                                  int64_t n_rows, int32_t lookahead_max_rows) {
    return !decode_window && split_layout && enabled &&
           n_rows > (int64_t) lookahead_max_rows;
}

inline bool decode_split_allowed(bool decode_window, bool split_experts, bool split_layout,
                                 bool is_step35, bool has_lora) {
    return decode_window && !split_experts && split_layout && !is_step35 && !has_lora;
}

inline exec_path decide_layer_exec(bool has_slots,
                                   bool prefill_split_enabled,
                                   bool split_experts,
                                   bool dsp_slot_table,
                                   bool dsp_stage2_eligible,
                                   bool decode_split_enabled) {
    if (!has_slots) {
        return exec_path::EXEC_PATH_NONE;
    }
    if (prefill_split_enabled) {
        return exec_path::EXEC_PATH_PREFILL_SPLIT;
    }
    if (!split_experts) {
        if (dsp_slot_table) {
            return exec_path::EXEC_PATH_DSP_ALL_RESIDENT;
        }
        if (dsp_stage2_eligible) {
            return exec_path::EXEC_PATH_DSP_STAGE2;
        }
        if (decode_split_enabled) {
            return exec_path::EXEC_PATH_DECODE_SPLIT;
        }
    }
    return exec_path::EXEC_PATH_SLOT_MAP;
}

} // namespace route
} // namespace llama_moe
