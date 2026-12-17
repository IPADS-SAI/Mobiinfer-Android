// Backend-agnostic planner, zero-evict router, and reclaimable delta-chunk ledger
// for the Shared Zero-Evict Prefill/Decode MoE Expert Pool.
//
// Architecture (Design A+):
//   - Prefill uses HTP_OP_MUL_MAT_ID_CHUNKS / HTP_OP_MUL_MAT_ID_CHUNKS_NX with
//     HTP_CHUNK_ROUTES_FLAG_WIDE to address each logical expert (0..n_expert-1)
//     via a 2 KiB/family per-slot (fd, byte_offset) route table.
//   - Decode-resident experts (already in layer L's chunk_paging base/growth chunks)
//     are routed IN-PLACE -> 0 SSD I/O, 0 RAM->RAM memcpy, 0 eviction.
//   - Cold missing experts (when Decode layer L still has empty backed cache slots)
//     are read from SSD DIRECTLY into Decode's free slots and published ->
//     0 warm_from_prefill memcpy, 0 eviction.
//   - Only the remaining `n_miss <= n_expert - W_backed_cache` missing experts
//     stream into reclaimable delta chunks (`pf_delta_pool`), borrowing idle
//     `chunk_pool` free chunks first and allocating temporary chunks lazily.
//   - On Prefill -> Decode transition (quiescent boundary), ALL delta chunks are
//     returned/unmapped so Decode pays ~0 MiB idle prefill bank RAM (only a 1-slot
//     descriptor stub per bank for tensor metadata).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace llama_moe {

struct shared_pf_pool_plan {
    int32_t n_expert                    = 0;
    int32_t cache_slots                 = 0;
    int32_t base_slots                  = 0;
    int32_t chunk_slots                 = 0;
    int32_t prefill_banks               = 1;
    int32_t steady_delta_slots          = 0;  // worst-case misses per layer at full cache_slots
    int32_t shrink_delta_slots          = 0;  // worst-case misses per layer when shrunk to base_slots
    int32_t steady_delta_chunks_per_bank = 0;
    int64_t stub_bytes                  = 0;  // permanent descriptor stub (1 slot/bank)
    int64_t steady_delta_bytes          = 0;  // temporary delta chunks active ONLY during Prefill
    int64_t legacy_bank_bytes           = 0;  // old dedicated full 256-slot bank(s)
    int64_t decode_ram_saved_bytes      = 0;  // RAM freed during Decode (legacy - stub)
    int64_t peak_ram_saved_bytes        = 0;  // peak Prefill RAM saved (legacy - (stub + steady_delta))
    int32_t extra_decode_slots_peak     = 0;  // additional per-layer slots gained under strict peak budget
    int32_t extra_decode_slots_decode   = 0;  // additional per-layer slots equivalent to freed Decode RAM
};

inline shared_pf_pool_plan plan_shared_pf_pool(
        int32_t n_expert,
        int32_t cache_slots,
        int32_t base_slots,
        int32_t chunk_slots,
        int32_t prefill_banks,
        int64_t expert_bytes,
        int32_t n_layers) {
    shared_pf_pool_plan p{};
    if (n_expert <= 0 || expert_bytes <= 0 || n_layers <= 0) {
        return p;
    }
    const int32_t eff_banks = std::max<int32_t>(1, prefill_banks);
    const int32_t eff_cache = std::clamp<int32_t>(cache_slots, 0, n_expert);
    const int32_t eff_base  = std::clamp<int32_t>(base_slots, 0, eff_cache);
    const int32_t steady_d  = std::max<int32_t>(1, n_expert - eff_cache);
    const int32_t shrink_d  = std::max<int32_t>(1, n_expert - eff_base);
    const int32_t cs        = (chunk_slots > 0) ? chunk_slots : steady_d;
    const int32_t chunks_pb = (steady_d + cs - 1) / cs;

    p.n_expert                     = n_expert;
    p.cache_slots                  = eff_cache;
    p.base_slots                   = eff_base;
    p.chunk_slots                  = cs;
    p.prefill_banks                = eff_banks;
    p.steady_delta_slots           = steady_d;
    p.shrink_delta_slots           = shrink_d;
    p.steady_delta_chunks_per_bank = chunks_pb;
    p.stub_bytes                   = (int64_t) eff_banks * expert_bytes;
    p.steady_delta_bytes           = (int64_t) chunks_pb * (int64_t) cs * expert_bytes * (int64_t) eff_banks;
    p.legacy_bank_bytes            = (int64_t) n_expert * expert_bytes * (int64_t) eff_banks;
    p.decode_ram_saved_bytes       = std::max<int64_t>(0, p.legacy_bank_bytes - p.stub_bytes);
    p.peak_ram_saved_bytes         = std::max<int64_t>(0, p.legacy_bank_bytes - (p.stub_bytes + p.steady_delta_bytes));
    const int64_t all_layer_slot   = (int64_t) n_layers * expert_bytes;
    p.extra_decode_slots_peak      = (int32_t) (p.peak_ram_saved_bytes / all_layer_slot);
    p.extra_decode_slots_decode    = (int32_t) (p.decode_ram_saved_bytes / all_layer_slot);
    return p;
}

// Single routed expert placement produced by plan_shared_prefill_layer().
struct shared_pf_placement {
    int32_t expert      = -1;
    int32_t logical_slot = -1; // slot index in ids / chunk_routes (typically == expert)
    int32_t target_slot  = -1; // dec_slot (for hit / cold_fill) or delta_slot (for delta_miss)
};

struct shared_pf_route_plan {
    // 1. Already resident in Decode chunks -> zero-copy in-place route (0 SSD, 0 memcpy, 0 eviction)
    std::vector<shared_pf_placement> in_place_hits;
    // 2. Missing, and Decode has an empty backed cache slot -> read SSD directly into Decode (0 warm memcpy, 0 eviction)
    std::vector<shared_pf_placement> cold_dec_fills;
    // 3. Missing, and Decode cache is full -> stream into delta bank/chunks (0 eviction)
    std::vector<shared_pf_placement> delta_misses;

    int32_t next_delta_cursor = 0;

    size_t total_experts() const {
        return in_place_hits.size() + cold_dec_fills.size() + delta_misses.size();
    }
};

// Partition a prefill layer's pending experts into the 3 zero-evict buckets:
//   - `pending_experts`: list of (expert_id, logical_slot) pairs (must be unique experts).
//   - `dec_resident_slot`: array of size >= n_expert; >= 0 if resident in Decode, < 0 otherwise.
//   - `free_dec_slots`: list of genuinely empty backed Decode cache slots (ordered by priority).
//   - `delta_cursor_start`: starting slot index in this bank's delta staging pool.
//   - `expert_priority`: optional per-expert frequency/priority weights; when provided and
//     `misses.size() > free_dec_slots.size()`, the top `free_dec_slots.size()` misses by
//     descending priority (deterministic ascending expert_id tie-break) receive `cold_dec_fills`
//     instead of arbitrary arrival order. Downstream UFS I/O still sorts all jobs by physical
//     disk offset so sequential coalescing is unaffected.
//
// Invariants guaranteed:
//   - Zero eviction: no resident expert in `dec_resident_slot` is ever displaced.
//   - Zero copy: `in_place_hits` and `cold_dec_fills` perform 0 RAM-to-RAM memcpy.
//   - Pigeonhole bound: if `pending_experts` is a subset of [0, n_expert) and `free_dec_slots`
//     holds all empty backed slots of a W-slot Decode cache, `delta_misses.size() <= n_expert - W`.
inline shared_pf_route_plan plan_shared_prefill_layer(
        const std::vector<std::pair<int32_t, int32_t>> & pending_experts,
        const std::vector<int32_t> & dec_resident_slot,
        const std::vector<int32_t> & free_dec_slots,
        int32_t delta_cursor_start = 0,
        bool allow_cold_fill = true,
        const std::vector<uint32_t> * expert_priority = nullptr) {
    shared_pf_route_plan plan{};
    plan.in_place_hits.reserve(pending_experts.size());
    plan.cold_dec_fills.reserve(allow_cold_fill ? free_dec_slots.size() : 0);
    plan.delta_misses.reserve(pending_experts.size());

    size_t free_idx = 0;
    int32_t delta_cursor = std::max<int32_t>(0, delta_cursor_start);

    // Pass 1: route all already-resident Decode experts in-place first so we never
    // accidentally consume a free slot for an expert that is already resident.
    std::vector<std::pair<int32_t, int32_t>> misses;
    misses.reserve(pending_experts.size());
    for (const auto & item : pending_experts) {
        const int32_t e = item.first;
        const int32_t logical = item.second;
        if (e >= 0 && (size_t) e < dec_resident_slot.size() && dec_resident_slot[(size_t) e] >= 0) {
            plan.in_place_hits.push_back({ e, logical, dec_resident_slot[(size_t) e] });
        } else {
            misses.push_back(item);
        }
    }

    // Pass 2: rank misses by descending priority when fewer free Decode cache slots
    // exist than misses, so heavy-hitter experts enter Decode RAM first.
    if (allow_cold_fill &&
        expert_priority != nullptr &&
        !free_dec_slots.empty() &&
        misses.size() > free_dec_slots.size()) {
        auto prio_of = [expert_priority](int32_t e) -> uint32_t {
            return (e >= 0 && (size_t) e < expert_priority->size()) ? (*expert_priority)[(size_t) e] : 0u;
        };
        std::partial_sort(
            misses.begin(),
            misses.begin() + (ptrdiff_t) free_dec_slots.size(),
            misses.end(),
            [&](const std::pair<int32_t, int32_t> & a, const std::pair<int32_t, int32_t> & b) {
                const uint32_t pa = prio_of(a.first);
                const uint32_t pb = prio_of(b.first);
                if (pa != pb) {
                    return pa > pb;
                }
                return a.first < b.first;
            });
    }

    // Assign misses to empty Decode cache slots first (zero-evict cold fill),
    // spilling any overflow into the delta staging pool.
    for (const auto & item : misses) {
        const int32_t e = item.first;
        const int32_t logical = item.second;
        if (allow_cold_fill && free_idx < free_dec_slots.size()) {
            plan.cold_dec_fills.push_back({ e, logical, free_dec_slots[free_idx++] });
        } else {
            plan.delta_misses.push_back({ e, logical, delta_cursor++ });
        }
    }

    plan.next_delta_cursor = delta_cursor;
    return plan;
}

// Initialize a per-family (fd, byte_offset) wide chunk route table.
// In stub_mode (1-slot prefill bank), unpopulated entries MUST use fd=-2, off=-1
// so ALL logical slots 0..n_slots-1 (including slot 0!) fail closed on the DSP
// instead of silently reading slot 0 of the 1-slot stub.
// In non-stub full-bank mode, (-1, -1) selects legacy identity indexing into the bank.
inline void reset_pf_route_pairs(int32_t * pairs, size_t n_slots, bool stub_mode) {
    if (!pairs || n_slots == 0) return;
    const int32_t empty_fd  = stub_mode ? -2 : -1;
    const int32_t empty_off = -1;
    for (size_t s = 0; s < n_slots; ++s) {
        pairs[2 * s]     = empty_fd;
        pairs[2 * s + 1] = empty_off;
    }
}

// Decide whether a layer entry should release the Prefill delta pool.
// Gated strictly to first_moe_layer entering window/decode mode while delta chunks
// are active, preventing Qwen4's last-layer inp_out_ids slice (Layer 39, n_rows==1)
// from thrashing delta allocation/unmap on every prefill chunk while still
// guaranteeing release at Decode Step 1 Layer 0 even if Layer 39 flipped was_window.
inline bool should_release_pf_delta_on_layer(
        int32_t layer, int32_t first_moe_layer, bool phase_window, bool pf_delta_in_use) {
    return pf_delta_in_use && phase_window && first_moe_layer >= 0 && layer == first_moe_layer;
}

// Reclaimable delta-chunk pool ledger (backend-agnostic state machine).
// Tracks chunks borrowed from Decode's free chunk_pool list vs chunks allocated
// dynamically for Prefill, isolated per (bank_id, quant_group) and guaranteeing
// 0 retained delta chunks during Decode.
struct pf_delta_bank_ledger {
    struct chunk_ref {
        bool    borrowed = false; // true = borrowed from chunk_pool_ledger.free; false = temp-owned
        int32_t pool_idx = -1;    // index in chunk_pool (when borrowed) or temp list (when owned)
        int32_t group_id = 0;     // quant/layout group id (PR #63 chunk_pool_groups isolation)
    };

    int32_t                active_layer = -1;
    uint64_t               active_epoch = 0;
    int32_t                cursor       = 0;
    std::vector<chunk_ref> chunks;

    // Begin routing for `(layer, epoch)`. Resets `cursor = 0` whenever either
    // `layer` or `epoch` changes (fixing same-layer re-entry across chunks/graphs).
    // Returns true if a new layer/epoch started (caller should reset route tables).
    bool begin_layer(int32_t layer, uint64_t epoch = 0) {
        if (active_layer != layer || active_epoch != epoch) {
            active_layer = layer;
            active_epoch = epoch;
            cursor = 0;
            return true;
        }
        return false;
    }

    // Reset layer/cursor state without releasing allocated/borrowed chunks (e.g. chunk boundary).
    void reset_cursor() {
        active_layer = -1;
        active_epoch = 0;
        cursor = 0;
    }

    // Number of chunks required to back `slot_idx` (0-based) with `chunk_slots` per chunk.
    static int32_t required_chunks_for_slot(int32_t slot_idx, int32_t chunk_slots) {
        if (slot_idx < 0 || chunk_slots <= 0) return 0;
        return (slot_idx / chunk_slots) + 1;
    }

    void reset_all() {
        active_layer = -1;
        active_epoch = 0;
        cursor = 0;
        chunks.clear();
    }
};

// Target delta chunks per bank for async prefill delta-bank preallocation:
// backs the worst-case uncached experts `n_expert - cache_cap` per layer.
inline int32_t compute_pf_delta_prealloc_chunks(
        int32_t n_expert, int32_t cache_cap, int32_t chunk_slots) {
    if (n_expert <= 0 || chunk_slots <= 0) {
        return 0;
    }
    const int32_t clamped_cap = std::clamp<int32_t>(cache_cap, 0, n_expert);
    const int32_t uncached    = n_expert - clamped_cap;
    if (uncached <= 0) {
        return 0;
    }
    return pf_delta_bank_ledger::required_chunks_for_slot(uncached - 1, chunk_slots);
}

// Remaining delta chunks needed for a bank to reach `target_chunks` (0 when full).
// Enables incremental top-up after partial cancellation (e.g. progressive_boot_step)
// while keeping already-full banks a zero-spawn no-op.
inline int32_t pf_delta_prealloc_deficit(int32_t current_chunks, int32_t target_chunks) {
    if (target_chunks <= 0 || current_chunks >= target_chunks) {
        return 0;
    }
    return target_chunks - std::max<int32_t>(0, current_chunks);
}

// Conservative MemAvailable guard for speculative async delta-chunk preallocation.
// Returns true when `avail_kb <= 0` (probe unavailable on non-Linux hosts) or when
// `avail_kb` remains at or above `floor_kb` after reserving `chunk_kb`.
inline bool pf_delta_prealloc_mem_allows(
        int64_t avail_kb, int64_t floor_kb, int64_t chunk_kb) {
    if (avail_kb <= 0) {
        return true;
    }
    return avail_kb >= std::max<int64_t>(0, floor_kb) + std::max<int64_t>(0, chunk_kb);
}

} // namespace llama_moe
