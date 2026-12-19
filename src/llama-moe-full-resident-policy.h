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
    bool    no_alloc                 = false;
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
        rt.has_k8_split || rt.k8_view || rt.no_alloc) {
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

// Whether elastic_compute_grow should borrow (evict) chunk_paging slabs before
// allocating a temporary wide-prefill compute buffer of `extra_bytes`.
//
// - Non-FRID (partial-resident chunk_paging): always lend (preserves tight-RAM
//   coexistence behavior on 8-12 GB devices).
// - FRID active (`full_resident_identity == true`): preserve 1-split identity
//   residency when host MemAvailable has safe headroom above `reserve_kib + extra_bytes`
//   (avoids unnecessary chunk unmap/remap/reload churn and FRID exit on normal turns),
//   while still lending immediately when MemAvailable is unknown (< 0) or under RAM pressure.
inline bool should_lend_chunks_for_elastic_compute(
        bool    full_resident_identity,
        size_t  extra_bytes,
        int64_t mem_avail_kib,
        int64_t reserve_kib) {
    if (extra_bytes == 0) {
        return false;
    }
    if (!full_resident_identity) {
        return true;
    }
    if (mem_avail_kib < 0) {
        return true;
    }
    const uint64_t extra_kib = (uint64_t) (extra_bytes / 1024u) + (extra_bytes % 1024u != 0u ? 1u : 0u);
    const int64_t floor_kib = reserve_kib > 0 ? reserve_kib : (int64_t) 1536 * 1024;
    if (mem_avail_kib < floor_kib) {
        return true;
    }
    return (uint64_t) (mem_avail_kib - floor_kib) < extra_kib;
}

// Whether pressure-recovery restore (`execute_paging_restore`) should attempt
// FRID re-entry once non-pool chunk_paging finishes refilling to `full_budget`.
inline bool should_try_frid_reentry_after_pressure_restore(
        size_t  alloc_bytes,
        bool    pool_mode,
        bool    full_resident_identity,
        int32_t resident_chunks,
        int32_t full_budget) {
    return alloc_bytes > 0 && !pool_mode && !full_resident_identity &&
           full_budget > 0 && resident_chunks >= full_budget;
}

// Whether idle `progressive_boot_step()` completion (`!in_shared_tick`) should
// attempt FRID re-entry (in-tick completion is handled by `chunk_paging_tick`).
inline bool should_try_frid_reentry_after_progressive_boot(
        bool completed_now,
        bool ram_stopped,
        bool in_shared_tick,
        bool full_resident_identity) {
    return completed_now && !ram_stopped && !in_shared_tick && !full_resident_identity;
}

// O(1) decode-boundary tick bypass while full_resident_identity is active under
// chunk_paging=1: all chunks are already resident across every layer, so no
// rebalance or shortage growth can run unless tracing, shared-slot pool, global
// spare refill, forced test shortage, or an active budget shrink applies.
inline bool chunk_paging_frid_can_skip_tick(
        bool    full_resident_identity,
        bool    trace,
        bool    share_slots,
        int32_t global_spare_target,
        bool    test_force_shortage,
        int32_t budget,
        int32_t resident_chunks) {
    if (!full_resident_identity) {
        return false;
    }
    if (trace || share_slots || global_spare_target > 0 || test_force_shortage) {
        return false;
    }
    if (budget != 0 && resident_chunks > budget) {
        return false;
    }
    return true;
}

enum class frid_layer_reentry_action : uint8_t {
    already_identity      = 0, // Every expert e in [0, n_expert) is already resident at slot == e (0 I/O)
    fill_missing_identity = 1, // All currently resident experts sit at slot == e; load only missing experts
    reset_and_reload      = 2, // At least one resident expert moved to slot != e; reset layer and reload 0..n_expert-1
};

// Classify what I/O work a fully-backed layer needs to restore exact identity
// placement (`slot[e] == e` for all `e in [0, n_expert)`) after chunk regrow.
inline frid_layer_reentry_action plan_frid_layer_reentry(
        int32_t n_expert,
        const int32_t * expert_to_slot,
        std::vector<int32_t> & out_missing_experts) {
    out_missing_experts.clear();
    if (n_expert <= 0 || !expert_to_slot) {
        return frid_layer_reentry_action::reset_and_reload;
    }
    out_missing_experts.reserve((size_t) n_expert);
    for (int32_t e = 0; e < n_expert; ++e) {
        const int32_t s = expert_to_slot[e];
        if (s < 0) {
            out_missing_experts.push_back(e);
        } else if (s != e) {
            out_missing_experts.resize((size_t) n_expert);
            for (int32_t i = 0; i < n_expert; ++i) {
                out_missing_experts[(size_t) i] = i;
            }
            return frid_layer_reentry_action::reset_and_reload;
        }
    }
    return out_missing_experts.empty()
        ? frid_layer_reentry_action::already_identity
        : frid_layer_reentry_action::fill_missing_identity;
}

} // namespace llama_moe
