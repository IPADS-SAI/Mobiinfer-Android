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

} // namespace llama_moe
