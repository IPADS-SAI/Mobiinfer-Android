#pragma once

// Pure startup-preload and full-resident-identity eligibility policy for MoE slot runtime.
// Shared between runtime initialization (src/llama-moe-slot.cpp) and host unit tests so
// non-paged and elastic chunk_paging=1 preload / graduation / eviction rules stay verified
// deterministically without requiring live DSP hardware.

#include <cstddef>
#include <cstdint>
#include <vector>

namespace llama_moe {

struct full_resident_runtime_desc {
    bool    dsp_slot_fastpath        = false;
    int32_t decode_window            = 0;
    int32_t n_expert                 = 0;
    bool    shared_decode_cache      = false;
    bool    direct_buft              = false;
    int32_t matmul_split             = 0;
    bool    chunk_paging             = false;
    bool    chunk_pool_shared        = false;
    bool    progressive_boot_pending = false;
    bool    phase_reuse              = false;
    bool    verify_slot              = false;
    int32_t first_moe_layer          = -1;
    bool    has_k8_split             = false;
    bool    k8_view                  = false;
};

struct full_resident_layer_desc {
    bool    enabled            = false;
    bool    slab_released      = false;
    bool    is_chunk_paged     = false;
    bool    uses_shared_chunks = false;
    bool    has_dsp_slot_table = false;
    bool    dec_overlaps_pf    = false;
    uint8_t k8_missing         = 0;
    int32_t window_start       = 0;
    int32_t window_width       = 0;
    int32_t backed_slots       = 0;
    bool    bindings_valid     = false;
};

enum class startup_preload_mode : uint8_t {
    none                   = 0,
    full_resident_identity = 1, // All enabled layers have 0..n_expert-1 backed -> 1-split identity bypass
    partial_chunk_fastpath = 2, // chunk_paging=1 subset of layers full -> preload + Stage-1 DSP fastpath only
};

inline bool runtime_allows_full_resident_preload(const full_resident_runtime_desc & rt) {
    if (!rt.dsp_slot_fastpath || rt.decode_window <= 0 || rt.n_expert <= 0 ||
        rt.shared_decode_cache || rt.direct_buft || rt.matmul_split > 0 ||
        rt.verify_slot || rt.first_moe_layer < 0 ||
        rt.has_k8_split || rt.k8_view) {
        return false;
    }
    if (rt.chunk_paging && rt.chunk_pool_shared) {
        return false;
    }
    return true;
}

inline bool layer_can_preload_full_resident(
        const full_resident_runtime_desc & rt,
        const full_resident_layer_desc & l) {
    if (!runtime_allows_full_resident_preload(rt)) {
        return false;
    }
    if (!l.enabled || l.slab_released || l.k8_missing != 0 ||
        l.window_start != 0 || l.window_width < rt.n_expert ||
        l.backed_slots < rt.n_expert || !l.bindings_valid ||
        l.uses_shared_chunks) {
        return false;
    }
    return true;
}

inline startup_preload_mode decide_startup_preload(
        const full_resident_runtime_desc & rt,
        const std::vector<full_resident_layer_desc> & layers,
        std::vector<size_t> & out_eligible_layers) {
    out_eligible_layers.clear();
    if (!runtime_allows_full_resident_preload(rt) || rt.progressive_boot_pending) {
        return startup_preload_mode::none;
    }

    size_t n_enabled = 0;
    out_eligible_layers.reserve(layers.size());
    for (size_t il = 0; il < layers.size(); ++il) {
        const auto & l = layers[il];
        if (!l.enabled) {
            continue;
        }
        ++n_enabled;
        if (layer_can_preload_full_resident(rt, l)) {
            out_eligible_layers.push_back(il);
        }
    }
    if (n_enabled == 0 || out_eligible_layers.empty()) {
        out_eligible_layers.clear();
        return startup_preload_mode::none;
    }
    if (out_eligible_layers.size() == n_enabled) {
        return startup_preload_mode::full_resident_identity;
    }

    // Under elastic chunk_paging=1 with a partial physical RAM cap, preload and graduate
    // only the fully-backed layers to Stage-1 DSP fastpath (keep full_resident_identity OFF
    // so partial layers continue using shared prefill routes and Stage-2/slot-map decode).
    if (!rt.chunk_paging || rt.phase_reuse) {
        out_eligible_layers.clear();
        return startup_preload_mode::none;
    }

    std::vector<size_t> stage1_layers;
    stage1_layers.reserve(out_eligible_layers.size());
    for (size_t il : out_eligible_layers) {
        const auto & l = layers[il];
        if (l.is_chunk_paged && l.has_dsp_slot_table && !l.dec_overlaps_pf) {
            stage1_layers.push_back(il);
        }
    }
    out_eligible_layers.swap(stage1_layers);
    return out_eligible_layers.empty()
        ? startup_preload_mode::none
        : startup_preload_mode::partial_chunk_fastpath;
}

} // namespace llama_moe
