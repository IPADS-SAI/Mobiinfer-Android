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
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace llama_moe {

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
        const std::vector<uint32_t> * expert_priority = nullptr,
        bool rank_all_misses = false) {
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
    // exist than misses (or for all misses when `rank_all_misses` is requested for
    // Wave-1 tail-warm promotion), so heavy-hitter experts enter Decode RAM first.
    if (allow_cold_fill && expert_priority != nullptr) {
        auto prio_of = [expert_priority](int32_t e) -> uint32_t {
            return (e >= 0 && (size_t) e < expert_priority->size()) ? (*expert_priority)[(size_t) e] : 0u;
        };
        auto prio_cmp = [&](const std::pair<int32_t, int32_t> & a, const std::pair<int32_t, int32_t> & b) {
            const uint32_t pa = prio_of(a.first);
            const uint32_t pb = prio_of(b.first);
            if (pa != pb) {
                return pa > pb;
            }
            return a.first < b.first;
        };
        if (rank_all_misses && misses.size() > 1) {
            std::sort(misses.begin(), misses.end(), prio_cmp);
        } else if (!free_dec_slots.empty() && misses.size() > free_dec_slots.size()) {
            std::partial_sort(
                misses.begin(),
                misses.begin() + (ptrdiff_t) free_dec_slots.size(),
                misses.end(),
                prio_cmp);
        }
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

// Snapshot a layer's prior-chunk uint16 expert frequencies into a standalone
// uint32 priority vector for lock-free handoff to prefill worker threads.
// Returns an empty vector when the layer has no non-zero prior-chunk history.
inline std::vector<uint32_t> snapshot_prev_chunk_priority(
        const std::vector<uint16_t> & prev_freq, int32_t n_expert) {
    std::vector<uint32_t> out;
    if (n_expert <= 0 || prev_freq.size() != (size_t) n_expert) {
        return out;
    }
    bool any_nonzero = false;
    out.resize((size_t) n_expert);
    for (int32_t e = 0; e < n_expert; ++e) {
        const uint32_t f = prev_freq[(size_t) e];
        out[(size_t) e] = f;
        any_nonzero = any_nonzero || (f > 0u);
    }
    if (!any_nonzero) {
        out.clear();
    }
    return out;
}

// Tail-chunk priority ranking and selective demotion of stale Decode residents.
// Sorts `plan.in_place_hits` by descending `expert_priority` (deterministic
// ascending expert_id tie-break) so reverse-order touch() lands the hottest hit
// at MRU head. When `plan.delta_misses` (already ranked descending via
// `rank_all_misses=true`) contains misses that strictly outrank the lowest-
// priority residents beyond `free_evict_budget`, pops those stale residents
// into `demoted_hits_out` (preserving each expert's original Decode `target_slot`
// so the caller can keep un-evicted hits in-place or RAM->RAM copy evicted hits
// into delta chunks before eviction overwrites the Decode slot).
inline size_t apply_shared_pf_tail_demotion(
        shared_pf_route_plan & plan,
        int32_t backed_dec_cache,
        const std::vector<uint32_t> * expert_priority,
        std::vector<shared_pf_placement> & demoted_hits_out) {
    demoted_hits_out.clear();
    if (expert_priority == nullptr || plan.in_place_hits.empty()) {
        return 0;
    }
    auto prio_of = [expert_priority](int32_t e) -> uint32_t {
        return (e >= 0 && (size_t) e < expert_priority->size()) ? (*expert_priority)[(size_t) e] : 0u;
    };
    std::sort(plan.in_place_hits.begin(), plan.in_place_hits.end(),
              [&](const shared_pf_placement & a, const shared_pf_placement & b) {
                  const uint32_t pa = prio_of(a.expert);
                  const uint32_t pb = prio_of(b.expert);
                  if (pa != pb) return pa > pb;
                  return a.expert < b.expert;
              });
    if (plan.delta_misses.empty() || backed_dec_cache <= 0) {
        return 0;
    }
    const int32_t free_evict_budget = std::max<int32_t>(
        0, backed_dec_cache - (int32_t) plan.in_place_hits.size() - (int32_t) plan.cold_dec_fills.size());
    const size_t orig_dm_size = plan.delta_misses.size();
    size_t dm_idx = (size_t) free_evict_budget;
    while (dm_idx < orig_dm_size && !plan.in_place_hits.empty()) {
        const uint32_t miss_prio = prio_of(plan.delta_misses[dm_idx].expert);
        const uint32_t hit_prio  = prio_of(plan.in_place_hits.back().expert);
        if (miss_prio <= hit_prio) {
            break;
        }
        demoted_hits_out.push_back(plan.in_place_hits.back());
        plan.in_place_hits.pop_back();
        ++dm_idx;
    }
    return demoted_hits_out.size();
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
// When `pf_delta_retain` is enabled (e.g. full-duplex sessions with frequent
// prefill<->decode turns) and live MemAvailable is comfortably above `soft_floor_kb`
// (or probe unavailable on non-Linux hosts), skip Decode Step 1 release while still
// releasing immediately on memory pressure, park, reset, or teardown.
inline bool should_release_pf_delta_on_layer(
        int32_t layer,
        int32_t first_moe_layer,
        bool phase_window,
        bool pf_delta_in_use,
        bool pf_delta_retain = false,
        int64_t avail_kb = 0,
        int64_t soft_floor_kb = 0) {
    if (!(pf_delta_in_use && phase_window && first_moe_layer >= 0 && layer == first_moe_layer)) {
        return false;
    }
    if (pf_delta_retain && (avail_kb <= 0 || avail_kb >= std::max<int64_t>(0, soft_floor_kb))) {
        return false;
    }
    return true;
}

// Same decision as should_release_pf_delta_on_layer(), but reads MemAvailable
// and the soft floor only when this layer can release the pool: only the first
// MoE layer of a window phase can, so other layers must not pay for a
// /proc/meminfo read.
template <typename AvailFn, typename FloorFn>
inline bool should_release_pf_delta_on_layer_lazy(
        int32_t layer,
        int32_t first_moe_layer,
        bool phase_window,
        bool pf_delta_in_use,
        bool pf_delta_retain,
        AvailFn && read_avail_kb,
        FloorFn && soft_floor_kb) {
    if (!(pf_delta_in_use && phase_window && first_moe_layer >= 0 && layer == first_moe_layer)) {
        return false;
    }
    if (!pf_delta_retain) {
        return true;
    }
    return should_release_pf_delta_on_layer(
            layer, first_moe_layer, phase_window, true, true, read_avail_kb(), soft_floor_kb());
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

    // Recycle all chunks from `other` (e.g. Bank 1 -> Bank 0 when collapsing to
    // single-bank delta mode under low memory) with zero new ION allocations.
    // Caller MUST synchronize DSP and drain prefill workers first.
    size_t adopt_chunks_from(pf_delta_bank_ledger & other) {
        const size_t moved = other.chunks.size();
        if (moved == 0) {
            other.reset_all();
            return 0;
        }
        chunks.reserve(chunks.size() + moved);
        for (const auto & ref : other.chunks) {
            chunks.push_back(ref);
        }
        other.reset_all();
        return moved;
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

// Per-layer worst-case delta chunks needed when routing through the shared
// prefill/decode pool. Matches `shared_pf_installer::snapshot_decode_state()`:
// when `allow_cold_fill` is false (unmanaged layer or LLAMA_MOE_VERIFY_SLOT=1)
// or `backed_dec_cache == 0`, all `n_expert` experts may spill into delta chunks.
inline int32_t compute_pf_delta_layer_target_chunks(
        int32_t n_expert, int32_t backed_dec_cache, bool allow_cold_fill, int32_t chunk_slots) {
    const int32_t eff_cap = allow_cold_fill ? std::max<int32_t>(0, backed_dec_cache) : 0;
    return compute_pf_delta_prealloc_chunks(n_expert, eff_cap, chunk_slots);
}

// Action governing synchronous FastRPC `htp_iface_mmap_extended()` (`ext_prepare`)
// for a newly allocated temporary delta chunk. `htp_iface.idl` requires a quiesced
// HTP dspqueue; calling `htp_iface_mmap_extended()` concurrently with in-flight
// HTP compute ops deadlocks CDSP0 (10,000 ms watchdog `0x2e` + `0x27` quarantine).
enum class pf_delta_ext_map_action {
    allow_direct,  // DSP is already quiesced -> safe to map immediately
    sync_then_map, // Main compute thread fallback -> must sync_pf_dsp() first
    refuse,        // Background worker while graph is in flight -> refuse ext_prepare
};

inline pf_delta_ext_map_action decide_pf_delta_ext_map_action(
        bool graph_in_flight, bool caller_may_sync_dsp) {
    if (!graph_in_flight) {
        return pf_delta_ext_map_action::allow_direct;
    }
    return caller_may_sync_dsp
        ? pf_delta_ext_map_action::sync_then_map
        : pf_delta_ext_map_action::refuse;
}

// Quiesced pre-graph lifecycle plan executed at `begin_graph_step()` BEFORE
// `ggml_backend_sched_graph_compute_async()` submits any ops to HTP:
//   - Always joins any active background `pf_delta_prealloc_thread` (cancel on
//     decode, wait-to-finish on prefill) so startup or `prefetch_first_layer()`
//     prealloc NEVER overlaps with HTP compute.
//   - On prefill steps with `pf_delta_pool_active`, checks for any remaining
//     delta-chunk deficit (e.g. Turn 2+ short/medium prefill < 192 tokens after
//     Decode called `release_pf_delta_pool()`, or partial cancel / prealloc off)
//     and synchronously pre-maps while HTP is quiesced (`sync_pf_dsp()`).
//   - Marks `graph_in_flight = true` under `pf_delta_alloc_mtx` as a barrier
//     against any Layer-0 prefill worker before graph submission begins.
struct pf_delta_graph_entry_plan {
    bool join_prealloc        = false;
    bool cancel_prealloc      = false;
    bool sync_and_premap      = false;
    bool mark_graph_in_flight = false;
};

inline pf_delta_graph_entry_plan decide_pf_delta_graph_entry(
        bool pf_delta_pool_active, bool is_prefill, bool prealloc_active) {
    pf_delta_graph_entry_plan plan{};
    plan.join_prealloc        = prealloc_active;
    plan.cancel_prealloc      = prealloc_active && !is_prefill;
    plan.sync_and_premap      = pf_delta_pool_active && is_prefill;
    plan.mark_graph_in_flight = pf_delta_pool_active;
    return plan;
}

// Classify a completed background prefill worker result for the main compute
// thread: a mid-graph ext_prepare refusal (`bp_needs_main_sync`) is recoverable
// via main-thread fallback with `allow_dsp_sync=true`, whereas `bp_failed`
// represents an unrecoverable I/O, CRC, OOM hard-floor, or fatal DSP error.
enum class pf_delta_worker_handoff {
    none,             // Worker finished normally; no fallback needed
    main_thread_sync, // Recoverable deferral -> main thread installs remaining with allow_dsp_sync=true
    fatal_error,      // Unrecoverable error -> abort step
};

inline pf_delta_worker_handoff classify_pf_delta_worker_result(
        bool bp_failed, bool bp_needs_main_sync, bool has_unready_experts) {
    if (bp_failed) {
        return pf_delta_worker_handoff::fatal_error;
    }
    if (bp_needs_main_sync && has_unready_experts) {
        return pf_delta_worker_handoff::main_thread_sync;
    }
    return pf_delta_worker_handoff::none;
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

// Only the first delta bank is mandatory. At a quiescent prefill boundary,
// both banks can contribute because their chunks are reusable on collapse.
// A small batch can route at most n_rows * top_k distinct experts per layer.
inline int32_t pf_delta_missing_chunks(
        int32_t base_target, int32_t chunk_slots, int32_t n_rows, int32_t top_k,
        int32_t bank0, int32_t bank1) {
    if (base_target <= 0 || chunk_slots <= 0 || n_rows <= 0 || top_k <= 0) {
        return 0;
    }
    const int64_t max_selected = int64_t(n_rows) * top_k;
    const int32_t target = int32_t(std::min<int64_t>(
        base_target, (max_selected + chunk_slots - 1) / chunk_slots));
    return pf_delta_prealloc_deficit(bank1, pf_delta_prealloc_deficit(bank0, target));
}

// Reserve the hard floor plus the *missing* backing for one bank. A failed
// MemAvailable probe must never cause an eviction. Zero means no release
// (release_window_slabs(0) has the different meaning "release one slab").
inline size_t pf_delta_reclaim_bytes(int64_t avail_kb, int64_t hard_floor_kb, int64_t missing_kb) {
    if (avail_kb <= 0 || hard_floor_kb <= 0 || missing_kb <= 0 ||
            missing_kb > std::numeric_limits<int64_t>::max() - hard_floor_kb) {
        return 0;
    }
    const int64_t deficit = hard_floor_kb + missing_kb - avail_kb;
    if (deficit <= 0 || uint64_t(deficit) > std::numeric_limits<size_t>::max() / 1024) {
        return 0;
    }
    return size_t(deficit) * 1024;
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

// Effective MemAvailable floor for speculative async prefill delta preallocation.
// Honors both chunk_paging_grow_floor_kb and the device's shrink_low_kb watermark
// (e.g. 1200 MiB on 16 GB devices) so speculative prefill prealloc never drives
// MemAvailable into OEM low-memory killer territory while still retaining a 512 MiB
// floor when watermarks are unset.
inline int64_t pf_delta_prealloc_safety_floor_kb(
        int64_t grow_floor_kb, int64_t shrink_low_kb) {
    return std::max<int64_t>({
        grow_floor_kb,
        shrink_low_kb,
        (int64_t) 512 * 1024
    });
}

// Hard MemAvailable floor enforced on synchronous on-demand delta chunk
// allocations (`ensure_pf_delta_chunks`). Never passes 0: preserves ~256 MiB
// hysteresis below the soft single-bank collapse floor (`soft_floor_kb`) and
// clamps into [min(512 MiB, soft_kb), 1024 MiB] so 12 GB / split-screen
// devices have margin to finish the in-flight layer and collapse to single-bank
// cleanly before hard-aborting, while 16 GB+ devices still block allocations
// before exhausting RAM and crashing CDSP (0x8000040d). Zero-byte
// chunk_pool_ledger.free borrows remain permitted regardless of this floor.
inline int64_t pf_delta_sync_hard_floor_kb(
        int64_t grow_floor_kb, int64_t shrink_low_kb) {
    const int64_t soft_kb     = pf_delta_prealloc_safety_floor_kb(grow_floor_kb, shrink_low_kb);
    const int64_t k_hyst_kb   = (int64_t) 256 * 1024;
    const int64_t k_min_kb    = (int64_t) 512 * 1024;
    const int64_t k_cap_kb    = (int64_t) 1024 * 1024;
    const int64_t lowered_kb  = (soft_kb > k_hyst_kb) ? (soft_kb - k_hyst_kb) : 0;
    const int64_t floor_lo_kb = std::min<int64_t>(k_min_kb, soft_kb);
    return std::min<int64_t>(k_cap_kb, std::max<int64_t>(floor_lo_kb, lowered_kb));
}

// Return true when available RAM is too tight to sustain a 2nd ping-pong delta
// bank (cutting peak temporary delta ION RAM in half by collapsing to Bank 0).
inline bool pf_delta_should_collapse_single_bank(
        int64_t avail_kb, int64_t soft_floor_kb, int64_t chunk_kb) {
    return !pf_delta_prealloc_mem_allows(avail_kb, soft_floor_kb, chunk_kb);
}

// Speculative eviction guard for shared prefill/decode pools:
// Only allow evicting tail_refresh on exact main-thread demand (`!async_locking`).
// Background speculative lookahead (`async_locking == true`) has ~40-50%
// false-positive predictions; letting it evict warm Decode LRU residents
// pollutes Decode Step 1 without improving prefill.
inline bool pf_shared_allow_tail_refresh(
        bool async_locking,
        bool is_first_wave,
        int32_t delta_cursor_start,
        bool allow_cold_fill,
        bool has_manager,
        bool has_pins,
        bool verify_slot,
        bool warm_policy_allows) {
    return !async_locking && is_first_wave && (delta_cursor_start == 0) &&
           allow_cold_fill && has_manager && !has_pins && !verify_slot &&
           warm_policy_allows;
}

// Effective shrink_low watermark (KiB) for prefill delta-pool soft/hard floors.
// When the caller did NOT explicitly set LLAMA_MOE_CHUNK_SHRINK_LOW_MB, match
// chunk_paging's own default prealloc reserve (`prealloc_reserve_kb`, e.g.
// 1200 MiB) instead of the unconfigured 1536 MiB struct default; otherwise
// 16 GB devices whose startup chunk prealloc legitimately settled at
// ~1350-1500 MiB MemAvailable collapse to single-bank immediately on chunk 0.
inline int64_t pf_delta_effective_shrink_low_kb(
        bool shrink_low_explicit,
        int64_t shrink_low_kb,
        int64_t prealloc_reserve_kb) {
    if (shrink_low_explicit && shrink_low_kb > 0) {
        return shrink_low_kb;
    }
    return prealloc_reserve_kb > 0 ? prealloc_reserve_kb : shrink_low_kb;
}

// Aggregate per-layer worst-case delta chunk counts for one delta group into a
// bounded per-bank preallocation target derived from actual prefill demand:
//   - Single-bank mode (`n_banks <= 1`): cover the worst-case layer (`max`) so
//     the mandatory single bank never stalls mid-graph on any shrunk layer.
//   - Dual-bank mode (`n_banks > 1`): take the 90th-percentile layer target
//     across layers that need delta chunks (`sorted[n - 1 - n / 10]`, ignoring
//     up to floor(10%) outlier shrunk layers such as 1-4 layers temporarily
//     lent to elastic_compute) instead of a fixed chunk constant. This scales
//     automatically with `chunk_slots` and uncached expert count across quants
//     (e.g. Q4_0 cs=23 40L@8 -> 8/bank instead of starving at 2/bank; Q2_K
//     cs=60 38L@2 + 2L@4 -> 2/bank instead of bloating to 4/bank).
//   - When `n_rows > 0`, `top_k > 0`, and `chunk_slots > 0` are known at graph
//     entry, clamp by expected uncached unique experts (or `n_rows * top_k` when
//     `n_expert == 0`) so small batches (e.g. duplex 27-tok audio / 66-tok video)
//     do not over-allocate full 256-expert delta banks, while keeping 10% safety
//     headroom and safe dynamic expansion for rare outlier layers.
inline int32_t pf_delta_prealloc_bank_target(
        const std::vector<int32_t> & layer_targets,
        int n_banks,
        int32_t chunk_slots = 0,
        int32_t n_rows = 0,
        int32_t top_k = 0,
        int32_t n_expert = 0,
        int32_t resident_dec_slots = 0) {
    int32_t target = 0;
    if (n_banks <= 1) {
        for (int32_t t : layer_targets) {
            if (t > target) {
                target = t;
            }
        }
    } else {
        std::vector<int32_t> positive;
        positive.reserve(layer_targets.size());
        for (int32_t t : layer_targets) {
            if (t > 0) {
                positive.push_back(t);
            }
        }
        if (!positive.empty()) {
            std::sort(positive.begin(), positive.end());
            const size_t n = positive.size();
            const size_t idx = n - 1u - (n / 10u);
            target = positive[idx];
        }
    }
    if (target > 0 && chunk_slots > 0 && n_rows > 0 && top_k > 0) {
        const int64_t max_selected = int64_t(n_rows) * top_k;
        int64_t est_misses = max_selected;
        if (n_expert > 0) {
            const int32_t res = std::max<int32_t>(0, std::min<int32_t>(resident_dec_slots, n_expert));
            const int32_t uncached = n_expert - res;
            if (uncached <= 0) {
                est_misses = 0;
            } else if (top_k >= n_expert) {
                est_misses = uncached;
            } else {
                const double p_miss_1tok = 1.0 - (double) top_k / (double) n_expert;
                const double p_hit_batch = 1.0 - std::pow(p_miss_1tok, (double) n_rows);
                const double exp_unique  = (double) n_expert * p_hit_batch;
                const double exp_misses  = std::max(0.0, exp_unique * (1.0 - (double) res / (double) n_expert));
                const int64_t padded     = (int64_t) std::ceil(exp_misses * 1.10);
                est_misses = std::min<int64_t>({ max_selected, (int64_t) uncached, std::max<int64_t>(1, padded) });
            }
        }
        const int32_t batch_cap = (int32_t) std::min<int64_t>(
            target, (est_misses + chunk_slots - 1) / chunk_slots);
        target = std::max<int32_t>(0, batch_cap);
    }
    return target;
}

// Resolve the effective `n_rows` hint passed to `compute_pf_delta_target_chunks()`:
// when interleaved dual-bank prealloc or `pf_delta_retain` (duplex) is active,
// propagate positive `n_rows` so Turn 2+ pre-mapping & async prealloc stay
// tightened to actual batch demand instead of allocating full 256-expert banks;
// otherwise return 0 to preserve legacy non-duplex sizing unchanged.
inline int32_t pf_delta_resolve_target_rows(
        bool interleaved, bool pf_delta_retain, int32_t n_rows) {
    return (interleaved || pf_delta_retain) && n_rows > 0 ? n_rows : 0;
}

// Whether `progressive_boot_step()` should release retained/in-use prefill delta
// chunks (and return any `chunk_pool_ledger.pf_borrowed` chunks) before checking
// MemAvailable against `boot_reserve_kb`. When `in_shared_tick` is true, the
// caller (`chunk_paging_tick`) releases `pf_delta_pool` right before calling
// `progressive_boot_step()`.
inline bool pf_delta_should_release_for_progressive_boot(
        bool in_shared_tick,
        bool pf_delta_in_use,
        bool pf_delta_prealloc_active,
        bool has_pf_borrowed) {
    return !in_shared_tick && (pf_delta_in_use || pf_delta_prealloc_active || has_pf_borrowed);
}

// Whether chunk-paging maintenance (`chunk_paging_tick`, `k8_release_chunk`,
// `chunk_paging_alloc_next`) must release `pf_delta_pool` or may keep already-
// mapped owned delta chunks (canceling/joining async prealloc only):
//   - Always release when `pf_delta_retain` is disabled (legacy non-duplex path).
//   - Always release when any chunks are borrowed from `chunk_pool_ledger.free`
//     so pool alloc/free can reclaim them.
//   - Always release when live MemAvailable is known and below `soft_floor_kb`.
//   - Otherwise (`pf_delta_retain=1`, no borrowed pool chunks, healthy RAM),
//     retain owned delta chunks across Decode online rebalancing / paging ticks
//     so Turn 2+ duplex prefills avoid repeated ION alloc + FastRPC mmap churn.
inline bool pf_delta_should_release_for_chunk_paging_op(
        bool pf_delta_retain,
        bool has_pf_borrowed,
        int64_t avail_kb,
        int64_t soft_floor_kb) {
    if (!pf_delta_retain || has_pf_borrowed) {
        return true;
    }
    return avail_kb > 0 && avail_kb < std::max<int64_t>(0, soft_floor_kb);
}

// After `pressure_step()` / `execute_paging_release()` frees retained delta ION
// chunks (`pf_delta_freed > 0`) and refreshes `MemAvailable`, return true when
// pressure is already resolved (`refreshed_avail_kb >= low_eff_kb`) so resident
// Decode MoE chunks are not evicted unnecessarily.
inline bool pf_delta_pressure_resolved_after_release(
        size_t pf_delta_freed,
        int64_t refreshed_avail_kb,
        int64_t low_eff_kb) {
    return pf_delta_freed > 0 && refreshed_avail_kb >= low_eff_kb;
}

// Minimum per-bank chunk floor required to sustain dual-bank ping-pong overlap
// after hitting soft_floor_kb during interleaved pre-mapping:
//   min_dual = ceil(target_chunks / 2) = (target_chunks + 1) / 2.
// Scales proportionally with the actual prefill target (Q2_K cs=60 target=2 ->
// 1; Q2_K cs=40 target=3 -> 2; Q4_0 cs=23 target=8 -> 4; 12 GB Q4_0 cs=13
// target=16 -> 8), preventing small-chunk profiles from staying dual-bank at
// 1+1 under low RAM and guaranteeing that a later collapse (Bank 1 adopted into
// Bank 0) immediately provides >= 2 * ceil(target/2) >= target chunks with zero
// additional allocations.
inline int32_t pf_delta_min_dual_bank_chunks(int32_t target_chunks) {
    if (target_chunks <= 0) {
        return 0;
    }
    return (target_chunks + 1) / 2;
}

// Decide whether a soft-floor stop during interleaved dual-bank delta prealloc
// should collapse to single-bank mode or stop speculative prealloc cleanly
// while keeping dual-bank overlap active.
//   - If Bank 0 hit hard_floor (`bank0_mem_stopped`), collapse immediately.
//   - If Bank 1 holds fewer than `min_dual_chunks` (= max(1, ceil(target/2))),
//     collapse cleanly to single-bank so Bank 0 can adopt Bank 1's chunks and
//     back single-bank demand within low-RAM headroom.
//   - Once Bank 1 already holds >= min_dual_chunks, hitting soft_floor on
//     further iterations caps speculative prealloc without destroying dual-bank.
inline bool pf_delta_bank_prealloc_should_collapse(
        int32_t bank1_chunks, int32_t target_chunks, bool bank0_mem_stopped) {
    if (bank0_mem_stopped) {
        return true;
    }
    const int32_t min_dual = std::max<int32_t>(1, pf_delta_min_dual_bank_chunks(target_chunks));
    return bank1_chunks < min_dual;
}

// Decide whether on-demand sync delta allocation (`ensure_pf_delta_chunks`)
// should request single-bank collapse:
//   - While Bank 1 holds fewer than `min_dual_chunks` (= max(1, ceil(target/2))),
//     collapse once MemAvailable drops below soft_floor_kb (preserves low-RAM
//     safety and prevents tiny-chunk profiles from growing both banks below
//     soft_floor before dual-bank is viably backed).
//   - Once Bank 1 holds >= min_dual_chunks, keep dual-bank alive as long as
//     MemAvailable retains >= 2 chunks of headroom above hard_floor_kb so a
//     single cold/shrunk layer's extra chunk does not collapse dual-bank for an
//     entire multi-chunk prefill while still leaving >= 2 chunks margin before
//     hard_floor_kb (and collapse adoption yields >= target chunks on Bank 0).
inline bool pf_delta_sync_should_collapse(
        int32_t bank1_chunks,
        int32_t target_chunks,
        int64_t avail_kb,
        int64_t soft_floor_kb,
        int64_t hard_floor_kb,
        int64_t chunk_kb) {
    const int32_t min_dual = std::max<int32_t>(1, pf_delta_min_dual_bank_chunks(target_chunks));
    if (bank1_chunks < min_dual) {
        return pf_delta_should_collapse_single_bank(avail_kb, soft_floor_kb, chunk_kb);
    }
    if (avail_kb <= 0) {
        return false;
    }
    const int64_t clamped_chunk = std::max<int64_t>(0, chunk_kb);
    const int64_t guard_kb = std::max<int64_t>(0, hard_floor_kb) + 2 * clamped_chunk;
    return avail_kb < guard_kb;
}

// Borrow existing mappings only in the interval where extra allocations
// would violate the soft floor but there is no need to release RAM yet.
// An unknown system budget must not trigger speculative eviction.
inline bool pf_delta_may_lend(int64_t available_kb, int64_t hard_kb, int64_t soft_kb,
                              int64_t required_kb, int64_t resident_kb, bool must_drain = false) {
    // A mandatory pager shrink drains even a completely preallocated
    // pair of ledgers. Do not credit those buffers across the shrink.
    return available_kb > 0 && available_kb >= hard_kb &&
           (must_drain || (resident_kb < required_kb &&
                          available_kb - (required_kb - resident_kb) < soft_kb));
}

// Merge a layer's layout into a per-buffer-type shared prefill delta group.
// Owned temporary delta chunks are untyped raw ION byte buffers shared across all
// layers on the same (buft, bank_id) ping-pong bank, sized to the maximum expert
// stride so mixed-precision MoE models allocate O(banks) instead of O(groups * banks)
// delta buffers. Typed Decode chunk_pool borrowing (`pool_gid >= 0`) stays enabled
// ONLY when every layer in the group shares identical quant geometry.
template <typename TypeT>
inline void pf_delta_group_merge_layer(
        int32_t & group_pool_gid,
        size_t & group_max_stride,
        size_t group_n_fam,
        const TypeT * group_fam_types,
        const size_t * group_fam_bytes,
        int32_t layer_pool_gid,
        size_t layer_stride,
        size_t layer_n_fam,
        const TypeT * layer_fam_types,
        const size_t * layer_fam_bytes) {
    bool uniform = (group_pool_gid >= 0 &&
                    layer_pool_gid == group_pool_gid &&
                    layer_stride == group_max_stride &&
                    layer_n_fam == group_n_fam);
    if (uniform) {
        for (size_t i = 0; i < group_n_fam; ++i) {
            if (group_fam_types[i] != layer_fam_types[i] ||
                group_fam_bytes[i] != layer_fam_bytes[i]) {
                uniform = false;
                break;
            }
        }
    }
    if (!uniform) {
        group_pool_gid = -1;
    }
    if (layer_stride > group_max_stride) {
        group_max_stride = layer_stride;
    }
}

// Synchronize one representative buffer per distinct backend buffer type (or
// per distinct buffer when buffer_type is null) across all candidate buffers,
// ensuring multi-HTP setups (e.g. HTP0 + HTP1) quiesce EVERY active DSP device
// rather than only the first MoE layer's device.
template <typename BufferT, typename BuftOfFn, typename SyncFn>
inline size_t sync_distinct_device_buffers(
        const std::vector<BufferT> & candidates,
        BuftOfFn && buft_of,
        SyncFn && sync_fn) {
    using BuftT = decltype(buft_of(std::declval<BufferT>()));
    std::vector<BufferT> seen_bufs;
    std::vector<BuftT>   seen_bufts;
    seen_bufs.reserve(candidates.size());
    size_t n_synced = 0;
    for (BufferT buf : candidates) {
        if (!buf) {
            continue;
        }
        if (std::find(seen_bufs.begin(), seen_bufs.end(), buf) != seen_bufs.end()) {
            continue;
        }
        BuftT buft = buft_of(buf);
        if (buft && std::find(seen_bufts.begin(), seen_bufts.end(), buft) != seen_bufts.end()) {
            seen_bufs.push_back(buf);
            continue;
        }
        sync_fn(buf);
        ++n_synced;
        seen_bufs.push_back(buf);
        if (buft) {
            seen_bufts.push_back(buft);
        }
    }
    return n_synced;
}

// Decision contract for baseless-direct (`LLAMA_MOE_BASELESS_DIRECT=1`) mid-graph
// packed chunk allocation (`allocate_packed_chunk`):
//   - CPU-only (`!has_direct_buft`) never maps on DSP and can allocate on any thread.
//   - With a Hexagon `direct_buft`, `ext_prepare()` requires a quiesced DSP queue:
//     only the main graph-eval thread (`can_sync_dsp == true`) may synchronize the
//     target buffer's DSP session (`buffer_sync`) before invoking `ext_prepare()`.
//     Worker/background threads (`io_pool`, `lookahead`, `prewarm`) MUST fail closed
//     without invoking `ext_prepare()` mid-graph.
enum class direct_chunk_prepare_action {
    cpu_alloc,
    sync_then_ext_prepare,
    refuse_worker_thread,
    refuse_growth_failed,
};

inline direct_chunk_prepare_action decide_direct_chunk_prepare(
        bool has_direct_buft, bool direct_growth_failed, bool can_sync_dsp) {
    if (!has_direct_buft) {
        return direct_chunk_prepare_action::cpu_alloc;
    }
    if (direct_growth_failed) {
        return direct_chunk_prepare_action::refuse_growth_failed;
    }
    if (!can_sync_dsp) {
        return direct_chunk_prepare_action::refuse_worker_thread;
    }
    return direct_chunk_prepare_action::sync_then_ext_prepare;
}

} // namespace llama_moe
