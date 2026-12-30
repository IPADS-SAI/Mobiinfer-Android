#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace llama_moe {

struct dsp_slot_layer_req {
    size_t layer_index = 0;
    void * buft_key    = nullptr;
    bool   want_s1     = false;
    bool   want_s2     = false;
};

struct dsp_slot_buft_group {
    void *              buft_key = nullptr;
    size_t              n_s1     = 0;
    size_t              n_s2     = 0;
    std::vector<size_t> layer_indices;
};

// Group eligible MoE layers by their target backend buffer type (preserving
// first-seen device order) so Multi-HTP allocates each layer's DSP slot table
// on the exact HTP session that owns its `.dec` expert tensors.
inline std::vector<dsp_slot_buft_group> group_dsp_slot_layers_by_buft(
        const std::vector<dsp_slot_layer_req> & reqs) {
    std::vector<dsp_slot_buft_group> groups;
    for (const auto & r : reqs) {
        if (!r.buft_key || (!r.want_s1 && !r.want_s2)) {
            continue;
        }
        dsp_slot_buft_group * grp = nullptr;
        for (auto & g : groups) {
            if (g.buft_key == r.buft_key) {
                grp = &g;
                break;
            }
        }
        if (!grp) {
            groups.push_back({r.buft_key, 0, 0, {}});
            grp = &groups.back();
        }
        grp->layer_indices.push_back(r.layer_index);
        if (r.want_s1) { ++grp->n_s1; }
        if (r.want_s2) { ++grp->n_s2; }
    }
    return groups;
}

// Allocate per-group device-local resources with strict fail-closed semantics:
// if any group allocation fails (e.g. second HTP session OOM), invoke
// `fail_closed()` immediately so all earlier group allocations and per-layer
// bindings are torn down cleanly without leaving partial state.
inline bool allocate_dsp_slot_groups_fail_closed(
        const std::vector<dsp_slot_buft_group> & groups,
        const std::function<bool(const dsp_slot_buft_group &)> & alloc_group,
        const std::function<void()> & fail_closed) {
    if (groups.empty()) {
        return false;
    }
    for (const auto & grp : groups) {
        if (!alloc_group(grp)) {
            fail_closed();
            return false;
        }
    }
    return true;
}

struct stage2_residency_input {
    bool     chunk_paging          = false;
    int32_t  pager_budget_chunks   = 0; // 0 = unlimited (full window)
    int32_t  pager_resident_chunks = 0; // actual backed chunks across layers (after prealloc / shrink)
    int32_t  pager_slots_per_chunk = 0;
    int32_t  pager_n_layers        = 0;
    int64_t  sum_window_slots      = 0; // sum of enabled layers' window_width
    int32_t  n_enabled_layers      = 0;
    uint32_t partial_res_num       = 0; // actual backed slots across partial-resident layers
    uint32_t partial_res_den       = 0; // n_expert * count(partial-resident layers)
    int32_t  n_expert              = 0;
};

// Compute conservative physical average backed slots/layer:
//   - Under chunk_paging, pager_budget_chunks == 0 means unlimited (bounded by
//     the full window), NOT zero residency.
//   - Whenever actual backed residency (pager_resident_chunks or partial_res_num)
//     is lower than the configured budget (e.g. partial prealloc or runtime
//     memory-pressure shrink), the actual backed residency caps the estimate.
inline int32_t resolve_stage2_phys_avg_slots(const stage2_residency_input & in) {
    if (in.n_enabled_layers <= 0) {
        return 0;
    }
    int32_t eff = (int32_t) (in.sum_window_slots / (int64_t) in.n_enabled_layers);
    if (in.chunk_paging && in.pager_n_layers > 0 && in.pager_slots_per_chunk > 0) {
        if (in.pager_budget_chunks > 0) {
            const int32_t budget_avg = (int32_t) (((int64_t) in.pager_budget_chunks *
                                                   (int64_t) in.pager_slots_per_chunk) /
                                                  (int64_t) in.pager_n_layers);
            if (budget_avg < eff) {
                eff = budget_avg;
            }
        }
        const int32_t resident_avg = (int32_t) (((int64_t) in.pager_resident_chunks *
                                                 (int64_t) in.pager_slots_per_chunk) /
                                                (int64_t) in.pager_n_layers);
        if (resident_avg < eff) {
            eff = resident_avg;
        }
    }
    if (in.partial_res_den > 0 && in.n_expert > 0) {
        const int32_t actual_avg = (int32_t) (((uint64_t) in.partial_res_num * (uint64_t) in.n_expert) /
                                              (uint64_t) in.partial_res_den);
        if (actual_avg < eff) {
            eff = actual_avg;
        }
    }
    return eff > 0 ? eff : 0;
}

// Minimum window width (and backed slots under chunk paging) required for
// adaptive paged Stage-2 DSP slot mapping (FIXED_WINDOW=0). Small windows
// (e.g. W=16 low-RAM video mode) miss too frequently for DSP-side mapping
// to outperform CPU lookahead + decode-split I/O overlap.
inline constexpr int32_t kStage2AdaptivePagedMinWindow = 32;

inline bool stage2_window_meets_floor(
        bool    chunk_paging,
        bool    fixed_window,
        int32_t window_width,
        int32_t backed_slots = -1) {
    if (window_width <= 0) {
        return false;
    }
    if (chunk_paging && !fixed_window) {
        if (window_width < kStage2AdaptivePagedMinWindow) {
            return false;
        }
        if (backed_slots >= 0 && backed_slots < kStage2AdaptivePagedMinWindow) {
            return false;
        }
    }
    return true;
}

// Single source of truth for whether Stage-2 DSP slot mapping should bypass
// speculative lookahead I/O for a layer on a step of `step_n_rows` rows.
// Multi-row steps exceeding `effective_max_rows` (e.g. DFlash2 M=6 when Stage-2
// is capped to max_rows=1) MUST NOT bypass lookahead prefetch I/O.
inline bool stage2_bypasses_lookahead(
        bool    stage2_enabled,
        bool    has_stage2_tables,
        bool    layer_stage2_hot,
        int32_t stage2_streak,
        int32_t effective_max_rows,
        int32_t step_n_rows,
        bool    window_meets_floor = true) {
    if (!stage2_enabled || !has_stage2_tables || !window_meets_floor || effective_max_rows <= 0) {
        return false;
    }
    if (step_n_rows <= 0 || step_n_rows > effective_max_rows) {
        return false;
    }
    return layer_stage2_hot || stage2_streak == 0;
}

struct stage2_policy_input {
    bool    explicit_stage2            = false;
    bool    env_stage2                 = false;
    bool    explicit_streak            = false;
    int32_t env_streak                 = 6;
    bool    explicit_warm              = false;
    bool    env_warm                   = false;
    bool    allow_auto                 = false; // default OFF: require explicit LLAMA_MOE_DSP_SLOT_MAP_STAGE2=1
    bool    backend_supports_custom_op = true;  // single-HTP GGML_OP_CUSTOM support (false on multi-HTP)
    int32_t htp_buft_groups            = 1;     // distinct target buffer-type groups (>1 = multi-HTP split)
    int32_t n_expert                   = 0;
    int32_t phys_avg_slots             = 0;     // actual backed avg slots/layer from resolve_stage2_phys_avg_slots()
    int32_t decode_split_layers        = 0;     // MoE layers with DECODE_SPLIT active
    bool    shared_decode              = false;
    bool    direct_buft                = false;
    int32_t matmul_split               = 0;
};

struct stage2_policy_result {
    bool    enabled       = false;
    int32_t streak        = 6;
    bool    warm_promote  = false;
    bool    auto_selected = false;
    int32_t max_rows      = 0; // 0 = full window_max_rows; >0 = cap Stage-2 to n_rows <= max_rows
};

// Resolve Stage-2 DSP slot-map policy:
//   - Explicit LLAMA_MOE_DSP_SLOT_MAP_STAGE2=0/1 always wins (kill-switch safe,
//     max_rows=0 allows full 1..window_max_rows when explicitly enabled).
//   - Automatic selection stays OFF by default (allow_auto == false).
//   - Even when allow_auto == true, auto selection requires single-session
//     backend GGML_OP_CUSTOM support, actual backed residency >= 65% of
//     n_expert, 0 DECODE_SPLIT layers, and caps Stage-2 to single-row decode
//     (max_rows = 1) so multi-row verify keeps full lookahead prefetch overlap.
inline stage2_policy_result resolve_stage2_policy(const stage2_policy_input & in) {
    stage2_policy_result out{};
    out.enabled      = in.env_stage2;
    out.streak       = in.env_streak;
    out.warm_promote = in.env_warm;
    out.max_rows     = 0;

    if (in.explicit_stage2) {
        return out;
    }

    if (!in.allow_auto ||
        !in.backend_supports_custom_op ||
        in.htp_buft_groups != 1 ||
        in.n_expert <= 0 || in.phys_avg_slots <= 0 ||
        in.phys_avg_slots >= in.n_expert ||
        in.decode_split_layers > 0 ||
        in.shared_decode || in.direct_buft || in.matmul_split > 0) {
        out.enabled = false;
        return out;
    }

    const int64_t phys_pct_100 = (int64_t) in.phys_avg_slots * 100;
    const int64_t e            = (int64_t) in.n_expert;
    if (phys_pct_100 >= e * 65) {
        out.enabled       = true;
        out.auto_selected = true;
        out.streak        = in.explicit_streak ? in.env_streak : 0;
        out.warm_promote  = in.explicit_warm ? in.env_warm : false;
        out.max_rows      = 1;
        return out;
    }

    out.enabled = false;
    return out;
}

} // namespace llama_moe
