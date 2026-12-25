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

struct stage2_policy_input {
    bool    explicit_stage2     = false;
    bool    env_stage2          = false;
    bool    explicit_streak     = false;
    int32_t env_streak          = 6;
    bool    explicit_warm       = false;
    bool    env_warm            = false;
    int32_t n_expert            = 0;
    int32_t phys_avg_slots      = 0;     // true physical avg backed slots/layer (accounts for chunk_paging budget)
    int32_t decode_split_layers = 0;     // MoE layers with DECODE_SPLIT active
    bool    shared_decode       = false;
    bool    direct_buft         = false;
    int32_t matmul_split        = 0;
};

struct stage2_policy_result {
    bool    enabled       = false;
    int32_t streak        = 6;
    bool    warm_promote  = false;
    bool    auto_selected = false;
    int32_t max_rows      = 0; // 0 = full window_max_rows; >0 = cap Stage-2 to n_rows <= max_rows
};

// Resolve Stage-2 DSP slot-map policy from explicit user overrides or true
// physical residency:
//   - Explicit LLAMA_MOE_DSP_SLOT_MAP_STAGE2=0/1 always wins (kill-switch safe,
//     max_rows=0 allows full 1..window_max_rows when explicitly enabled).
//   - When unset (auto), never competes with DECODE_SPLIT or full-resident Stage-1:
//       * phys_avg >= 65% of n_expert (e.g. 16 GB Qwen4 W_avg=192/256):
//           enabled=true, streak=0, max_rows=1 (single-row decode reaches ~90-99%
//           layer hit rate and saves ~4-7 ms/step, while multi-row speculative
//           verify stays on lookahead prefetch to avoid exposed UFS miss stalls).
//       * phys_avg < 65% or DECODE_SPLIT active: enabled=false (preserves lookahead
//           overlap on 12 GB / constrained-RAM devices).
inline stage2_policy_result resolve_stage2_policy(const stage2_policy_input & in) {
    stage2_policy_result out{};
    out.enabled      = in.env_stage2;
    out.streak       = in.env_streak;
    out.warm_promote = in.env_warm;
    out.max_rows     = 0;

    if (in.explicit_stage2) {
        return out;
    }

    if (in.n_expert <= 0 || in.phys_avg_slots <= 0 ||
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
