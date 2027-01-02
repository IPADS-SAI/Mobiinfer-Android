#pragma once

// Centralized environment variable parsing and configuration for the MoE slot runtime.
//
// Design goals:
//   1. Single source of truth for all LLAMA_MOE_* (and diagnostic Q4 I/O) env vars.
//   2. Per-instance snapshot via llama_moe_env_config::from_env() — NO process-level
//      static caching of mutable config, so unit tests and multi-model switches in a
//      single process always observe the active environment cleanly.
//   3. Zero std::getenv() calls on hot paths (expert read, layer process, prefill loops).
//   4. Conditional strict validators preserve exact legacy error messages and throw timing.
//   5. Live test-injection helpers (clock/memavail/fault hooks) read on demand so tests
//      that toggle env vars mid-runtime continue to work identically.

#include "llama-moe-decode-split.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <set>
#include <string>
#include <vector>

namespace llama_moe {
namespace env {

// ── Unified parsing primitives ───────────────────────────────────────────────

// Returns true iff std::getenv(name) != nullptr (even if empty string).
bool present(const char * name);

// Returns true iff std::getenv(name) is non-null and non-empty.
bool nonempty(const char * name);

// Raw string value (empty string if unset).
std::string str(const char * name, const char * default_val = "");

// Single Android system-property lookup point for MoE runtime and lookahead config.
std::string read_android_prop(const char * prop_name);

// Flexible boolean flag:
//   unset / empty -> default_val
//   "0" / "false" / "off" (case-insensitive) -> false
//   "1" / "true" / "on" (case-insensitive) -> true
//   any other non-empty string -> true (backward-compatible with `v && *v && *v != '0'`)
bool flag(const char * name, bool default_val);

// Strict "0" | "1" validator on a pre-captured raw string.
// Unset / empty -> default_val; anything other than "0" or "1" throws std::runtime_error.
bool parse_strict_bool(const char * name, const std::string & raw, bool default_val);

// Clamped integer parser (checked std::strtol with [min_val, max_val] clamp;
// returns default_val on unset, empty, non-integer, trailing garbage, or overflow).
int int_clamped(const char * name, int default_val, int min_val, int max_val);

// Strict integer parser on a pre-captured raw string using std::strtol with full consumption
// and range [min_val, max_val]; throws std::runtime_error(err_msg) on invalid input.
int32_t parse_strict_int32(const std::string & raw, int32_t default_val,
                           int32_t min_val, int32_t max_val, const char * err_msg);

int64_t parse_strict_int64(const std::string & raw, int64_t default_val,
                           int64_t min_val, int64_t max_val, const char * err_msg);

// Double parser with [min_val, max_val] validation; returns default_val on unset/invalid.
double dbl(const char * name, double default_val, double min_val, double max_val);

// True unless LLAMA_MOE_EXPERT_ORDER is explicitly set to "0".
bool expert_order_enabled();

// ── Live (mid-runtime mutable) diagnostic & test-injection hooks ─────────────
// These are intentionally read on demand because unit/pressure tests update them
// between calls on an already-constructed runtime instance.

bool    live_resize_profile();
bool    live_test_clock_ms(int64_t & out_ms);
bool    live_test_memavail_kb(long & out_kb);
bool    live_test_fail_arena(bool is_resize);
bool    live_test_fail_bind();
bool    live_test_fail_chunk_map();
bool    live_test_fail_k8_map();
bool    live_test_fail_pool_unmap();
bool    live_test_fail_defer_alloc();
bool    live_test_force_chunk_shortage();
bool    live_test_no_tick_grow();
int     live_test_unmap_passes();
bool    live_test_unmap_fail_enabled();
size_t  live_test_unmap_fail_leaf();
size_t  live_test_unmap_fail_part();
int     live_test_unmap_fail_group();
bool    live_test_unmap_fail_persist();

} // namespace env
} // namespace llama_moe

// ── Categorized per-instance MoE runtime environment snapshot ────────────────

struct llama_moe_env_config {
    // ── 1. Core Production ───────────────────────────────────────────────────
    bool        decode_window_set        = false; // LLAMA_MOE_DECODE_WINDOW (non-empty)
    bool        layer_windows_present    = false; // LLAMA_MOE_LAYER_WINDOWS (present)
    int32_t     window_max_rows          = 1;     // LLAMA_MOE_WINDOW_MAX_ROWS (>= 1)
    std::string htp_packed_dir;                   // LLAMA_MOE_HTP_PACKED_DIR
    bool        expert_order             = true;  // LLAMA_MOE_EXPERT_ORDER (false iff "0")
    int         io_threads               = 4;     // LLAMA_MOE_IO_THREADS [1..64]
    bool        io_pool                  = true;  // LLAMA_MOE_IO_POOL
    int         o_direct_mode            = 1;     // LLAMA_MOE_O_DIRECT (0=buffered, 1=direct)
    bool        o_direct_auto_warn       = false; // true if LLAMA_MOE_O_DIRECT="auto"
    bool        io_zerocopy_direct       = true;  // LLAMA_MOE_IO_ZEROCOPY_DIRECT (auto-probe direct O_DIRECT to target)
    int         io_subexpert_split       = 1;     // LLAMA_MOE_IO_SUBEXPERT_SPLIT (0=off, 1=auto when prefetch inactive, 2=always)
    int         io_chunk_steal           = 1;     // LLAMA_MOE_IO_CHUNK_STEAL (0=off, 1=auto flat 256-512 KiB chunk work-steal, 2=force)
    int         io_aio_mode              = 0;     // LLAMA_MOE_IO_AIO (0=off [cross-vendor safe default], 1=auto pipelined libaio, 2..8=explicit splits)
    bool        io_demand_priority       = true;  // LLAMA_MOE_IO_DEMAND_PRIORITY (demand nice=0 + homogeneous non-prime Perf affinity)
    bool        prefetch_cancel_stale    = true;  // LLAMA_MOE_PREFETCH_CANCEL_STALE (cancel queued <=L prefetch tasks even when refresh=0)
    bool        pin_non_prime            = false; // LLAMA_MOE_PIN_NON_PRIME (default on Android: true)
    int         io_nice                  = 0;     // LLAMA_MOE_IO_NICE (default: 0)
    bool        expert_ready             = false; // LLAMA_MOE_EXPERT_READY == "1"
    std::string expert_ready_raw;                 // raw for reject_inert_slot_manager_env
    std::string evict_raw;                        // LLAMA_MOE_EVICT
    std::string evict_layers_raw;                 // LLAMA_MOE_EVICT_LAYERS
    std::string pf_probation_raw;                 // LLAMA_MOE_PF_PROBATION
    bool        live_union               = true;  // LLAMA_MOE_LIVE_UNION
    bool        live_union_indexed       = true;  // LLAMA_MOE_LIVE_UNION_INDEXED
    std::string prefetch_h1_front_raw;            // LLAMA_MOE_PREFETCH_H1_FRONT
    std::string prefetch_refresh_raw;             // LLAMA_MOE_PREFETCH_REFRESH
    std::string expert_io_budget_raw;             // LLAMA_MOE_EXPERT_IO_BUDGET
    bool        lookahead_prefetch       = false; // LLAMA_MOE_LOOKAHEAD_PREFETCH
    std::string lookahead_prefetch_raw;           // raw for startup log
    bool        lookahead_depth_present  = false; // LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH
    int         lookahead_depth          = 8;
    int         lookahead_horizon        = 2;     // LLAMA_MOE_LOOKAHEAD_HORIZON [1..8]
    bool        lookahead_adaptive       = true;  // LLAMA_MOE_LOOKAHEAD_ADAPTIVE (residency/utility adaptive depth)
    int32_t     lookahead_adaptive_window        = 4;  // LLAMA_MOE_LOOKAHEAD_ADAPTIVE_WINDOW [2..32]
    int32_t     lookahead_adaptive_min_residency = 60; // LLAMA_MOE_LOOKAHEAD_ADAPTIVE_MIN_RESIDENCY [0..100] (%)
    int         prefetch_read            = -1;    // LLAMA_MOE_PREFETCH_READ (-1 = follow depth)
    int         prefetch_queue           = 4;     // LLAMA_MOE_PREFETCH_QUEUE [1..64]
    int         prefetch_workers         = 0;     // LLAMA_MOE_PREFETCH_WORKERS (0 = follow io_threads)
    int         prefetch_max_rows        = 1;     // LLAMA_MOE_PREFETCH_MAX_ROWS
    bool        prefetch_unified         = true;  // LLAMA_MOE_PREFETCH_UNIFIED
    int         matmul_split             = 0;     // LLAMA_MOE_MATMUL_SPLIT
    bool        ownership_group_present  = false; // LLAMA_MOE_OWNERSHIP_GROUP explicitly set
    int32_t     ownership_group          = 0;     // LLAMA_MOE_OWNERSHIP_GROUP (0 = all layers)
    int32_t     ownership_max_mib        = 0;     // LLAMA_MOE_OWNERSHIP_MAX_MIB (0 = disabled; >0 caps per-arena group size)
    bool        park_window              = true;  // LLAMA_MOE_PARK_WINDOW
    std::string prewarm_path;                     // LLAMA_MOE_PREWARM
    bool        prewarm_pin              = true;  // LLAMA_MOE_PREWARM_PIN
    bool        prewarm_fill_empty       = false; // LLAMA_MOE_PREWARM_FILL_EMPTY
    std::string hot_cache_path;                   // LLAMA_MOE_HOT_CACHE_PATH
    int32_t     shrunk_pf_cap            = 8;     // LLAMA_MOE_SHRUNK_PF_CAP
    bool        spec_demote              = false; // LLAMA_MOE_SPEC_DEMOTE
    int         merge_reads              = 0;     // LLAMA_MOE_MERGE_READS [0..2]
    bool        merge_reads_present      = false;
    int         merge_prefetch           = 0;     // LLAMA_MOE_MERGE_PREFETCH [0..2]
    bool        merge_prefetch_present   = false;
    int         merge_max_experts        = 4;     // LLAMA_MOE_MERGE_MAX_EXPERTS [1..64]
    size_t      merge_scratch_bytes      = 16u * 1024u * 1024u; // LLAMA_MOE_MERGE_SCRATCH_MB [1..256]
    bool        fadvise_random           = false; // LLAMA_MOE_FADVISE_RANDOM
    bool        drop_cached_expert_pages = false; // LLAMA_MOE_DROP_CACHED_EXPERT_PAGES
    bool        dsp_slot_fastpath        = true;  // LLAMA_MOE_DSP_SLOT_FASTPATH (all-resident DSP table lookup)
    bool        dsp_slot_map_stage2      = false; // LLAMA_MOE_DSP_SLOT_MAP_STAGE2 (HTP_OP_MOE_MAP_SLOTS + miss resume)
    bool        dsp_stage2_fixed_window = false; // LLAMA_MOE_DSP_STAGE2_FIXED_WINDOW
    bool        dsp_slot_map_stage2_explicit = false; // true when LLAMA_MOE_DSP_SLOT_MAP_STAGE2 / prop explicitly set
    int32_t     dsp_slot_map_stage2_streak = 6;   // LLAMA_MOE_DSP_STAGE2_STREAK (0=immediate, 1..32=0-miss streak to graduate)
    bool        dsp_slot_map_stage2_streak_explicit = false;
    bool        dsp_slot_map_stage2_warm_promote = false; // LLAMA_MOE_DSP_STAGE2_WARM_PROMOTE (opt-in: promote partial layers when adaptive depth hits 0)
    bool        dsp_slot_map_stage2_warm_promote_explicit = false;
    llama_moe::decode_split::mode decode_split_overlap = llama_moe::decode_split::mode::auto_mode; // LLAMA_MOE_DECODE_SPLIT_OVERLAP (0=off, 1=on, auto)
    bool        decode_split_defer_lookahead = true;  // LLAMA_MOE_DECODE_SPLIT_DEFER_LOOKAHEAD (1=overlap lookahead pred with Phase B UFS wait)
    bool        decode_split_profile         = false; // LLAMA_MOE_DECODE_SPLIT_PROFILE (opt-in per-phase breakdown summary)

    // ── 2. Prefill & Shared Pool ─────────────────────────────────────────────
    bool        prefill_prefetch          = false; // LLAMA_MOE_PREFILL_PREFETCH
    bool        prefill_split             = false; // LLAMA_MOE_PREFILL_SPLIT
    bool        prefill_dec_ram_hit       = true;  // LLAMA_MOE_PREFILL_DEC_RAM_HIT
    double      prefill_pf_budget_mult    = 1.15;  // LLAMA_MOE_PREFILL_PF_BUDGET
    bool        prefill_sort_reads        = false; // LLAMA_MOE_PREFILL_SORT_READS
    bool        prefill_profile           = false; // LLAMA_MOE_PREFILL_PROFILE (opt-in per-layer UFS/HTP overlap trace)
    bool        prefill_adaptive_io       = true;  // LLAMA_MOE_PREFILL_ADAPTIVE_IO (UFS-aware all_rows/topk + early L0)
    bool        prefill_delta_prealloc    = true;  // LLAMA_MOE_PREFILL_DELTA_PREALLOC (async ION delta-bank prealloc)
    bool        prefill_delta_interleaved = false; // LLAMA_MOE_PREFILL_DELTA_INTERLEAVED (opt-in interleaved target-bounded dual-bank prealloc)
    bool        pf_delta_retain           = false; // LLAMA_MOE_PF_DELTA_RETAIN (retain prefill delta pool across decode steps when MemAvailable >= soft_floor)
    bool        prefill_all_rows_present  = false; // LLAMA_MOE_PREFILL_PREFETCH_ALL_ROWS explicit override
    int         prefill_all_rows_val      = 512;
    bool        prefill_pf_topk_present   = false; // LLAMA_MOE_PREFILL_PREFETCH_TOPK explicit override
    int         prefill_pf_topk_val       = 0;
    int         prefill_max_run_experts   = 8;     // LLAMA_MOE_PREFILL_MAX_RUN_EXP
    int         prefill_max_run_mb        = 8;     // LLAMA_MOE_PREFILL_MAX_RUN_MB
    bool        prefill_zero_copy         = false; // LLAMA_MOE_PREFILL_ZERO_COPY
    bool        prefill_warm_rows_present = false; // LLAMA_MOE_PREFILL_WARM_ROWS
    int         prefill_warm_rows_val     = 0;
    bool        prefill_warm_rank_first   = false; // LLAMA_MOE_PREFILL_WARM_RANK_FIRST
    int         prefill_warm_threads      = 0;     // LLAMA_MOE_PREFILL_WARM_THREADS
    int         prefill_warm_pace_us      = 0;     // LLAMA_MOE_PREFILL_WARM_PACE_US

    // ── 3. Paging, Pool & Pressure ───────────────────────────────────────────
    std::string chunk_paging_raw;                  // LLAMA_MOE_CHUNK_PAGING
    std::string chunk_slots_raw;                   // LLAMA_MOE_CHUNK_SLOTS
    std::string chunk_budget_mb_raw;               // LLAMA_MOE_CHUNK_BUDGET_MB
    std::string chunk_budget_chunks_raw;           // LLAMA_MOE_CHUNK_BUDGET_CHUNKS
    std::string chunk_hot_age_raw;                 // LLAMA_MOE_CHUNK_HOT_AGE
    bool        chunk_trace              = false;  // LLAMA_MOE_CHUNK_TRACE
    std::string chunk_ops_max_raw;                 // LLAMA_MOE_CHUNK_OPS_MAX
    std::string chunk_max_maps_raw;                // LLAMA_MOE_CHUNK_MAX_MAPS
    bool        chunk_prealloc           = false;  // LLAMA_MOE_CHUNK_PREALLOC
    bool        chunk_progressive_boot   = false;  // LLAMA_MOE_PROGRESSIVE_BOOT
    std::string chunk_boot_window_raw;             // LLAMA_MOE_BOOT_WINDOW
    std::string chunk_boot_step_chunks_raw;        // LLAMA_MOE_BOOT_STEP_CHUNKS
    std::string chunk_grow_burst_raw;              // LLAMA_MOE_CHUNK_GROW_BURST
    std::string chunk_tick_ms_raw;                 // LLAMA_MOE_CHUNK_TICK_MS
    std::string chunk_grow_floor_mb_raw;           // LLAMA_MOE_CHUNK_GROW_FLOOR_MB
    bool        chunk_grow_headroom      = false;  // LLAMA_MOE_CHUNK_GROW_HEADROOM
    std::string chunk_grow_high_mb_raw;            // LLAMA_MOE_CHUNK_GROW_HIGH_MB
    std::string chunk_shrink_low_mb_raw;           // LLAMA_MOE_CHUNK_SHRINK_LOW_MB
    bool        chunk_inline_map         = false;  // LLAMA_MOE_CHUNK_INLINE_MAP (rejected)
    std::string chunk_pool_chunks_raw;             // LLAMA_MOE_CHUNK_POOL_CHUNKS
    std::string chunk_map_reserve_raw;             // LLAMA_MOE_CHUNK_MAP_RESERVE
    bool        chunk_pool_unmap_only    = false;  // LLAMA_MOE_CHUNK_POOL_UNMAP_ONLY
    bool        chunk_pool_trim_present  = false;  // LLAMA_MOE_CHUNK_POOL_TRIM
    bool        chunk_pool_trim          = false;
    std::string chunk_pool_floor_raw;              // LLAMA_MOE_CHUNK_POOL_FLOOR
    int64_t     chunk_pool_release_compact_hot_age = 64;    // LLAMA_MOE_CHUNK_POOL_RELEASE_COMPACT_HOT_AGE
    bool        chunk_pool_debug         = false;  // LLAMA_MOE_CHUNK_POOL_DEBUG
    bool        chunk_pool_churn         = true;   // LLAMA_MOE_CHUNK_POOL_CHURN
    bool        global_pool_present      = false;  // LLAMA_MOE_GLOBAL_POOL
    bool        global_pool              = false;
    std::string global_floor_raw;                  // LLAMA_MOE_GLOBAL_FLOOR
    bool        chunk_pool_share_slots_present = false; // LLAMA_MOE_CHUNK_POOL_SHARE_SLOTS
    bool        chunk_pool_share_slots         = false;
    bool        global_spare_slots_present     = false; // LLAMA_MOE_GLOBAL_SPARE_SLOTS
    std::string global_spare_slots_raw;
    bool        advance_spare            = false;  // LLAMA_MOE_ADVANCE_SPARE
    bool        audit_spare              = false;  // LLAMA_MOE_AUDIT_SPARE
    bool        global_pressure_present  = false;  // LLAMA_MOE_GLOBAL_PRESSURE
    bool        global_pressure          = false;
    std::string chunk_evict_weights;               // LLAMA_MOE_CHUNK_EVICT_WEIGHTS
    bool        chunk_near_prefetch      = false;  // LLAMA_MOE_CHUNK_NEAR_PREFETCH
    bool        chunk_online_rebalance   = true;   // LLAMA_MOE_CHUNK_ONLINE_REBALANCE

    // Legacy / experimental pool & window paths (preserved 100% backward-compatible)
    std::string k8_backings_raw;                   // LLAMA_MOE_K8_BACKINGS
    std::string k8_extended_backings_raw;          // LLAMA_MOE_K8_EXTENDED_BACKINGS
    std::string k8_premap_raw;                     // LLAMA_MOE_K8_PREMAP
    bool        k8_reclaim_present       = false;  // LLAMA_MOE_K8_RECLAIM
    bool        k8_reclaim               = false;
    bool        k8_view_present          = false;  // LLAMA_MOE_K8_VIEW
    bool        k8_view                  = false;
    std::string k8_layers_raw;                     // LLAMA_MOE_K8_LAYERS
    std::string k8_split_layers_raw;               // LLAMA_MOE_K8_SPLIT_LAYERS
    std::string k8_layer_raw;                      // LLAMA_MOE_K8_LAYER
    std::string fixedva_layers_raw;                // LLAMA_MOE_FIXEDVA_LAYERS
    bool        fixedva_strict           = false;  // LLAMA_MOE_FIXEDVA_STRICT
    bool        slab_experiment_present  = false;  // LLAMA_MOE_SLAB_EXPERIMENT
    bool        slab_experiment          = false;
    int32_t     slab_fallback_w          = 0;      // LLAMA_MOE_SLAB_FALLBACK_W
    bool        slab_pool_present        = false;  // LLAMA_MOE_SLAB_POOL
    bool        slab_pool                = false;
    bool        slab_profile_present     = false;  // LLAMA_MOE_SLAB_PROFILE
    std::string slab_profile;
    int         slab_pool_prelow_mb      = -1;     // LLAMA_MOE_SLAB_POOL_PRELOW_MB (-1 = unset)
    int         slab_restore_step_mb     = -1;     // LLAMA_MOE_SLAB_RESTORE_STEP_MB
    int         slab_restore_gap_ms      = -1;     // LLAMA_MOE_SLAB_RESTORE_GAP_MS
    int         slab_restore_delay_ms    = -1;     // LLAMA_MOE_SLAB_RESTORE_DELAY_MS
    int         slab_pool_trim_mb        = -1;     // LLAMA_MOE_SLAB_POOL_TRIM_MB
    bool        slab_pool_prealloc_present = false;// LLAMA_MOE_SLAB_POOL_PREALLOC
    int         slab_pool_prealloc       = 0;
    bool        slab_pool_budget_mb_present = false;// LLAMA_MOE_SLAB_POOL_BUDGET_MB
    std::string slab_pool_budget_mb_raw;
    bool        baseless_pool            = false;  // LLAMA_MOE_BASELESS_POOL == "1"
    bool        baseless_reserve         = false;  // LLAMA_MOE_BASELESS_RESERVE == "1"
    bool        baseless_direct          = false;  // LLAMA_MOE_BASELESS_DIRECT == "1"
    bool        baseless_prefetch        = false;  // LLAMA_MOE_BASELESS_PREFETCH == "1"

    // ── 4. Diagnostics, Debug & Test Injection ───────────────────────────────
    bool        timing                   = false;  // LLAMA_MOE_TIMING
    bool        q4_io_timing             = false;  // LLAMA_Q4_IO_TIMING / prop
    std::string q4_io_apk_sha;                     // Q4_IO_APK_SHA / prop
    bool        debug_parts              = false;  // LLAMA_MOE_DEBUG_PARTS
    bool        sigsegv_bt               = false;  // LLAMA_MOE_SIGSEGV_BT
    std::string handoff_trace_path;                // LLAMA_MOE_HANDOFF_TRACE
    std::string handoff_trace_capacity_raw;        // LLAMA_MOE_HANDOFF_TRACE_CAPACITY
    bool        prefetch_timing          = false;  // LLAMA_MOE_PREFETCH_TIMING
    bool        prefetch_trace           = false;  // LLAMA_MOE_PREFETCH_TRACE
    bool        log_every_step           = false;  // LLAMA_MOE_LOG_EVERY_STEP
    std::string sweep_path;                        // LLAMA_MOE_SWEEP
    bool        verify_slot              = false;  // LLAMA_MOE_VERIFY_SLOT
    bool        verify_crc               = true;   // LLAMA_MOE_VERIFY_CRC
    bool        verify_crc_once          = true;   // LLAMA_MOE_VERIFY_CRC_ONCE (skip redundant CRC32 after 1st verified read)
    bool        verify_slab_release      = false;  // LLAMA_MOE_VERIFY_SLAB_RELEASE
    int         read_mode                = 0;      // 0=normal, 1=DUMMY_READ, 2=SKIP_READ
    int         read_delay_us            = 0;      // LLAMA_MOE_READ_DELAY_US
    bool        test_busy                = false;  // LLAMA_MOE_TEST_BUSY
    bool        test_live_trim           = false;  // LLAMA_MOE_TEST_LIVE_TRIM
    int32_t     test_fail_pool_publish   = 0;      // LLAMA_MOE_TEST_FAIL_POOL_PUBLISH

    using lookup_fn      = std::function<const char *(const char *)>;
    using prop_lookup_fn = std::function<std::string(const char *)>;

    // Snapshot all MoE environment variables once for a runtime instance.
    static llama_moe_env_config from_env();
    static llama_moe_env_config from_lookup(const lookup_fn & lookup, const prop_lookup_fn & prop_lookup = {});

    // Concise deterministic summary of non-default runtime settings (empty when all default).
    std::string format_summary() const;

    // ── Conditional strict validating accessors ──────────────────────────────
    int         k8_backings() const;
    int         k8_extended_backings() const;
    bool        k8_premap() const;
    bool        pf_probation() const;
    bool        prefetch_h1_front() const;
    bool        prefetch_refresh() const;
    uint32_t    expert_io_budget() const;
    bool        chunk_paging_enabled() const;
    int32_t     chunk_slots(bool default_global) const;
    int32_t     chunk_budget_mb() const;
    int32_t     chunk_budget_chunks() const;
    int64_t     chunk_hot_age() const;
    int32_t     chunk_ops_max(bool default_global) const;
    int32_t     chunk_max_maps() const;
    int32_t     chunk_grow_burst(bool default_global) const;
    int32_t     chunk_tick_ms(bool default_global) const;
    int32_t     chunk_grow_floor_mb() const;
    int32_t     chunk_boot_window() const;
    int32_t     chunk_boot_step_chunks() const;
    int32_t     chunk_grow_high_mb() const;
    int32_t     chunk_shrink_low_mb() const;
    void        check_chunk_inline_map() const;
    int32_t     chunk_pool_chunks(bool default_global) const;
    int32_t     chunk_map_reserve() const;
    int32_t     chunk_pool_floor() const;
    int32_t     global_floor() const;
    bool        chunk_pool_dormant_trim() const;
    bool        has_legacy_paging_blocker() const;
    const char * first_incompatible_slab_env() const;

    std::set<int32_t>  fixedva_layers() const;
    std::vector<char>  k8_split_layers(size_t count) const;

    void reject_inert_slot_manager_env() const;
};
