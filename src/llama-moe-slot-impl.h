#pragma once

// Internal implementation header for llama_moe_slot_runtime.
// Shared across the modular compilation units:
//   - src/llama-moe-slot-detail.h         (detail helpers, moe_io_pool, handoff trace, prefetch queue, window arena)
//   - src/llama-moe-slot.cpp              (lifecycle, window resolution, map_custom callbacks, public C++ API)
//   - src/llama-moe-slot-process.cpp      (per-layer demand slot planning, pending build/install, process())
//   - src/llama-moe-slot-decode.cpp       (decode split-overlap Phase A/B, A2 deferred execution)
//   - src/llama-moe-slot-prefill-exec.cpp (prefill split-overlap Phase A/B, chained prefill prefetch)
//   - src/llama-moe-slot-lookahead.cpp    (L0 anchor/LUT/lookahead arming, momentum & prediction engine)
//   - src/llama-moe-slot-step.cpp         (graph-step FIFO lifecycle, error rollback, spec_feedback, telemetry)
//   - src/llama-moe-slot-io.cpp           (I/O thread affinity, O_DIRECT/preadv read engine, directv reads)
//   - src/llama-moe-slot-io-wave.cpp      (prefetch batch projection, slot-ID tensor I/O, wave install)
//   - src/llama-moe-slot-prefetch.cpp     (background lookahead_expert_prefetch worker & queue)
//   - src/llama-moe-slot-arena.cpp        (window arena, decode tensor binding, fixedva, build/free arenas)
//   - src/llama-moe-slot-arena-resize.cpp (per-layer decode window resize, legacy K8 reclaim/premap/restore)
//   - src/llama-moe-slot-pool.cpp         (chunk_paging config/init, chunk_pool_groups, refresh/touch/shortage)
//   - src/llama-moe-slot-pool-pager.cpp   (runtime chunk alloc/release/steal, global_pool spare borrowing, tick/boot)
//   - src/llama-moe-slot-pf-delta.cpp     (shared zero-evict Prefill/Decode routes, pf_delta_pool)
//   - src/llama-moe-slot-pressure.cpp     (pressure_step, slab_experiment, baseless_pool, release/restore)
//   - src/llama-moe-slot-prefill.cpp      (zero-copy shared Prefill/Decode installer, prefill pf/warm workers)
//   - src/llama-moe-slot-cache.cpp        (slot_manager & live_union admission, warm_from_prefill, prewarm, sweep)
//   - src/llama-moe-slot-dsp.cpp          (DSP Stage-1/Stage-2 slot tables, full-resident identity preload/re-entry)

#include "llama-moe-slot-detail.h"
#include "llama-engram.h"
#include "llama-moe-dsp-slot-plan.h"
#include "llama-moe-hot-cache.h"

struct llama_moe_slot_runtime::impl {
    using moe_io_pool = llama_moe_detail::moe_io_pool;
    using moe_handoff_trace = llama_moe_detail::moe_handoff_trace;
    using moe_handoff_context = llama_moe_detail::moe_handoff_context;
    using moe_handoff_detail = llama_moe_detail::moe_handoff_detail;
    using moe_handoff_lock_scope = llama_moe_detail::moe_handoff_lock_scope;
    using moe_handoff_span = llama_moe_detail::moe_handoff_span;
    using lookahead_expert_prefetch = llama_moe_detail::lookahead_expert_prefetch;
    using moe_window_arena = llama_moe_detail::moe_window_arena;
    using q4_self_io = llama_moe_detail::q4_self_io;
    // Per-instance snapshot of all LLAMA_MOE_* environment variables (parsed once at ctor).
    llama_moe_env_config env = llama_moe_env_config::from_env();
    bool moe_o_direct() const {
        return llama_moe_detail::g_o_direct_ok.load(std::memory_order_relaxed) && env.o_direct_mode == 1;
    }
    bool slot_manager_enabled() const {
        return env.expert_ready;
    }

    // task-47：view0(dec) -> base(width=w) 映射；写入/绑定用 base，graph 用 view0。
    std::map<ggml_tensor *, ggml_tensor *> k8_base;
    bool k8_bind_active = false;
    std::vector<char> k8_split_layers;
    std::vector<size_t> k8_reclaim_layers;
    size_t k8_restore_cursor = 0;
    bool k8_restore_quarantined = false;
    /// B4：opt-in premap 生效时，**restore 自己 prepared 的 backing** 也按同一
    /// per-instance fail-closed 规则记账。只在 `init_k8_reclaim()` 里解析一次
    /// （premap=0 → false → restore/teardown 行为与 V2 之前完全一致）。
    bool premap_watch_enabled = false;
    /// B3：`LLAMA_MOE_TEST_FAIL_K8_MAP` 的注入标记只打一次（每个 runtime 实例）。
    bool k8_premap_fault_marker_logged = false;

    // ── LLAMA_MOE_CHUNK_PAGING chunk 分页状态 ─────────────────────
    /// env 解析结果（init 权力的唯一来源）。false 时下面所有字段都不参与任何路径。
    bool chunk_paging = false;
    /// 一个 chunk 的 slot 数（LLAMA_MOE_CHUNK_SLOTS，默认 10）。窗口宽度必须整除它。
    int32_t chunk_slots = 10;
    /// pager layer index -> model layer index（只含 enabled 的窗口层）。
    std::vector<int32_t> chunk_paging_layers;
    /// model layer index -> pager layer index（-1 = 不参与分页）。
    std::vector<int32_t> chunk_paging_layer_slot;
    /// 纯逻辑页表/分类/预算账本（backend 无关）。只在 decode 边界串行调用。
    std::unique_ptr<llama_moe::chunk_pager> pager;
    /// 单调递增的边界 age（每个 tick/压力步 +1）。pager 的 hot_age 判据用它。
    int64_t chunk_paging_age = 0;
    /// 全窗（所有 chunk 都常驻）的字节数，用于压力路径的"恢复到多少"账本。
    size_t chunk_paging_full_bytes = 0;
    /// LLAMA_MOE_CHUNK_BUDGET_MB 换算出的常驻 chunk 上限（0 = 不限）。
    int32_t chunk_paging_budget_chunks = 0;
    int32_t chunk_paging_full_budget_chunks = 0;
    int32_t chunk_paging_budget_mb = 0;
    int32_t chunk_paging_budget_chunks_cfg = 0;
    int64_t chunk_paging_hot_age = 0;
    bool chunk_paging_trace = false;
    bool chunk_paging_prealloc = false;
    bool chunk_paging_progressive_boot = false;
    int32_t chunk_paging_boot_window = 64;
    int32_t chunk_paging_boot_step_chunks = 8;
    llama_moe::progressive_boot_state progressive_boot;
    bool chunk_paging_shrink_low_explicit = false;
    bool chunk_paging_grow_high_explicit = false;
    /// 连续 alloc 失败次数；达到阈值后暂停增长（frees 仍可做），避免每 token 重试。
    int32_t chunk_paging_alloc_failures = 0;
    std::atomic<bool> chunk_paging_alloc_blocked{false};
    /// 压力恢复的轮转游标（pager layer index）。
    size_t chunk_paging_restore_cursor = 0;
    /// 每个边界最多做几个 chunk 事务 / 最多花多少毫秒（env，见 moe_chunk_paging_*）。
    int32_t chunk_paging_ops_max = 4;
    bool default_global = false;
    int32_t chunk_paging_grow_burst = 2;
    int32_t chunk_paging_max_maps = 224;
    int32_t chunk_paging_tick_ms = 8;
    // ── P1/P2：批宽（投机解码）与内存富余度 ──────────────────────────────
    /// 每层 base chunk 数（P1）：= ceil(min(rows × top_k, n_expert) / chunk_slots)。
    /// rows == 1 时恒为 1（与旧实现一致）。base chunk 常驻、永不回收。
    int32_t chunk_paging_base_chunks = 1;
    /// P2 内存富余门限（KB；0 = 关闭）。alloc 后 MemAvailable 不得低于它。
    int64_t chunk_paging_grow_floor_kb = 0;
    /// P2 headroom 增长开关：没有 shortage 时也按内存富余主动长。
    bool    chunk_paging_grow_headroom = false;
    /// 本 tick 读到的 MemAvailable（KB；-1 = 未知/未读到）。
    /// 门限关闭时恒为 -1，即完全不读 /proc（默认路径零开销、零行为变化）。
    int64_t chunk_paging_memavail_kb = -1;
    /// P2 统一水位判定：参数与滞回方向（-1 释放 / +1 增长 / 0 无历史）。
    llama_moe::chunk_pager::watermarks chunk_paging_watermarks;
    int8_t  chunk_paging_last_dir = 0;
    /// 释放下限被 SHRINK_LOW_MB 抬高时的解释日志只打一次（避免每个边界刷屏）。
    bool    chunk_paging_low_override_logged = false;
    // ── 半全局池 ────────────────────────────────────────────────────────────
    int32_t chunk_paging_pool_chunks = 0;      // env 原值（0 = 关闭）
    int32_t chunk_paging_pool_chunks_eff = 0;  // clamp 后实际池大小
    bool    chunk_paging_pool_churn = false;   // 池满后是否允许 free→alloc 重平衡
    bool    chunk_paging_global_pool = false;  // v1 全局池：可跨层 re-own
    int32_t chunk_paging_global_floor = 2;     // 每层最少常驻 chunk（含 base）
    uint64_t chunk_paging_global_steals = 0;   // 成功跨层 re-own 次数
    std::recursive_mutex chunk_pool_mutex;      // free/owner/pager 事务串行化
    bool    chunk_paging_pool_debug = false;   // 池调试日志
    bool chunk_pool_share_slots = false;
    int32_t global_spare_target = 0;
    bool advance_spare = false;
    bool global_pressure = false;
    // Both modes share the directory. Direct chunks are mapped for DSP consumption.
    std::unique_ptr<llama_moe::global_slot_pool> global_slots;
    ggml_backend_buffer_type_t direct_buft = nullptr;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> route_ctx{nullptr, ggml_free};
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> route_buf{nullptr, ggml_backend_buffer_free};
    int (*chunk_fd)(ggml_backend_buffer_t) = nullptr;
    std::unordered_map<ggml_tensor *, ggml_tensor *> route_tables;
    std::vector<llama_moe::global_slot_pool::location> graph_pins;
    bool direct_small = false;
    bool direct_prefetch = false;
    size_t packed_prefetched = 0;
    bool direct_growth_failed = false;
    size_t direct_hits = 0;
    struct packed_chunk {
        std::unique_ptr<uint8_t[]> data;
        std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer{nullptr, ggml_backend_buffer_free};
        int fd = -1;
        bool quarantined = false;
        uint64_t last_use = 0;
    };
    std::unordered_map<uint32_t, packed_chunk> packed_chunks;
    std::mutex packed_mutex;
    size_t packed_stride = 0;
    size_t packed_chunk_bytes = 0;
    size_t packed_reserve_slots = 0;
    size_t packed_limit = 0;
    size_t packed_target = 0;
    size_t packed_auto_target = 0;
    int32_t packed_high_mb = 0;
    int32_t packed_low_mb = 0;
    int64_t packed_next_sample_ns = 0;
    uint32_t packed_next_id = 0;
    uint64_t packed_clock = 0;
    int64_t packed_growth_retry_ns = 0;
    unsigned packed_allocation_backoff = 0;
    unsigned packed_growth_low_memory = 0;
    unsigned packed_growth_alloc_failures = 0;
    unsigned packed_backing_failures = 0;
    unsigned packed_mapping_failures = 0;
    unsigned packed_fd_failures = 0;
    int64_t packed_growth_alloc_us = 0;
    uint64_t packed_hits = 0, packed_misses = 0;
    int64_t packed_restore_ns = 0;
    int64_t packed_store_ns = 0;
    int64_t packed_wait_ns = 0;

    std::vector<int32_t> suspended_layer_width;
    int32_t suspended_decode_window = 0;
    int32_t suspended_prefetch = 0;
    int32_t suspended_rows = 0;
    size_t suspended_base_bytes = 0;
    std::atomic<size_t> paging_quarantined_bytes{0};
    int pressure_restore_chunks = 0;
    bool audit_spare = false;
    bool in_shared_tick = false;
    std::atomic<uint64_t> global_access_age{0};
    struct chunk_pool_group {
        std::array<ggml_tensor *, 3>     src{};
        std::array<bool, 3>              compact{};
        std::array<size_t, 3>            slot_bytes{};
        ggml_backend_buffer_type_t       buft = nullptr;
        size_t                           chunk_bytes = 0; // per-chunk bytes for this layout group
        int32_t                          n_layers = 0;    // paging layers belonging to this group
        int32_t                          init_target = 0; // full partitioned pool target
        int32_t                          target = 0;      // current target (shrinks/restores under pressure)
        int32_t                          alive = 0;       // alive growth entries in this group
        int32_t                          floor = 0;       // pressure trim floor for this group
    };
    struct chunk_pool_entry {
        ggml_context *             ctx = nullptr;
        ggml_backend_buffer_t      buf = nullptr;
        std::array<ggml_tensor *, 3> tensors{};
        size_t                     bytes = 0;   // 该 chunk 的 3 family buffer 字节
        std::unique_ptr<llama_moe::shared_chunk_slots> slots;
        int32_t                    group = 0;   // layout partition id in chunk_pool_groups
        bool                       unmap_failed = false;  // DSP unmap 未确认：quarantine
        bool                       unmapped_only = false; // unmap-only 诊断：buffer 仍在
    };
    std::vector<chunk_pool_entry>    chunk_pool;
    std::vector<chunk_pool_group>    chunk_pool_groups;
    std::vector<int32_t>             chunk_pool_layer_group;       // [il] -> group id (-1 if not paging)
    llama_moe::pool_ledger           chunk_pool_ledger;           // free / vacant / [layer][chunk] owner
    size_t                           chunk_pool_bytes = 0;         // 池总映射字节（DSP mapped）
    size_t                           chunk_pool_host_retained_bytes = 0; // unmap-only：DSP 已 unmap、host buffer 仍保留
    int32_t                          chunk_pool_target = 0;        // init 目标池大小
    int32_t                          chunk_pool_alive = 0;         // 尚未释放的池 entry 数（含 free、bound、unmapped 和 quarantined）
    bool                             chunk_paging_pool_unmap_only = false;
    bool                             chunk_paging_pool_dormant = false;  // 只 trim 空闲 free-list，不 unassign
    int32_t                          chunk_pool_budget_cap = 0;    // churn 时 pager 的原始预算上限
    int32_t                          chunk_pool_floor = 0;         // 压力 trim 的保留下限
    bool                             chunk_paging_pool_trim = true;
    int32_t                          chunk_paging_map_reserve = 8;   // MAX_MAPS 之外的 scoped 余量
    /// 当前实际映射的 chunk 字节和（账本口径：window_bytes 保持"配置全窗"不变，
    /// 这里是 paging 的独立统计；llama_moe_decode_window_bytes 仍是配置全窗）。
    llama_engram_resource engram;
    bool physical_mode = false;
    bool physical_verify = false;
    std::vector<std::shared_ptr<llama_physical::frame>> frames;
    void clamp_pager_budget();
    std::shared_ptr<llama_physical::frame> borrow_frame(ggml_backend_buffer_type_t bt);
    size_t drop_frame(llama_physical::frame & frame);
    llama_physical::frame * capture_frame = nullptr;
    llama_physical::frame * return_frame = nullptr;
    size_t window_budget = 0;
    size_t window_backing_bytes(size_t kv) const;
    size_t window_excess(size_t kv) const;
    bool can_grow_window(size_t bytes) const;
    // Published at a synchronized graph boundary under pf_delta_alloc_mtx.
    llama_unified::bank_window window_banks;
    size_t window_unit = 0;
    int window_ceiling = 0;
    const llama_memory_hybrid_idx * unified_cache = nullptr;
    size_t window_index_bytes() const;
    size_t chunk_paging_mapped_bytes = 0;
    /// 一个 chunk 的 backend buffer 字节（= base_bytes / 层数；payload 口径，
    /// 不含 HAP size-class 放大/guard 对齐部分）。用于固定预算下的 pressure 口径。
    size_t chunk_paging_chunk_bytes = 0;
    /// decode 边界序号（每个 chunk_paging_tick() +1；trace 的 `tick` 字段）。
    int64_t chunk_paging_tick_seq = 0;
    /// LLAMA_MOE_TEST_FAIL_CHUNK_MAP 的注入标记只打一次。
    bool chunk_paging_fail_map_marker_logged = false;
    bool chunk_paging_test_no_tick_grow = false;
    bool chunk_paging_test_force_shortage = false;
    int32_t chunk_paging_test_fail_pool_publish = 0;

    // ── Shared Zero-Evict Prefill/Decode Pool (Design A+) ────────────────────
    // Routes Decode-resident experts in-place during Prefill via wide
    // HTP_OP_MUL_MAT_ID_CHUNKS(_NX) tables (0 RAM->RAM memcpy, 0 eviction),
    // fills empty Decode cache slots directly from SSD (0 warm_from_prefill
    // memcpy), and streams only missing experts through reclaimable delta
    // chunks that are released/returned on Prefill -> Decode transition.
    bool pf_shared_routes_active = false;
    bool pf_delta_pool_active    = false;
    std::atomic<bool>     pf_delta_in_use{false};
    std::atomic<uint64_t> pf_chunk_gen{0};
    int  (*pf_chunk_fd)(ggml_backend_buffer_t)    = nullptr;
    bool (*pf_routes_unbind)(ggml_tensor *)       = nullptr;
    bool (*pf_buffer_sync)(ggml_backend_buffer_t) = nullptr;
    ggml_context_ptr pf_route_ctx;
    ggml_backend_buffer_ptr pf_route_buf;
    // Stage-1 & Stage-2 DSP resident slot-table fast-path:
    //   Stage-1: per-layer [1, n_expert] I32 table for all-resident layers (GET_ROWS)
    //   Stage-2: per-layer [n_expert] I16 table + [stage2_max_ids] I32 hit log
    //            for partial-resident layers (HTP_OP_MOE_MAP_SLOTS + miss resume)
    // Allocated per distinct HTP device buffer type (e.g. HTP0 for L0..19, HTP1
    // for L20..39 on dual-HTP SM8750) so every layer's tables stay device-local.
    std::vector<ggml_context_ptr> dsp_slot_ctxs;
    std::vector<ggml_backend_buffer_ptr> dsp_slot_bufs;
    std::atomic<uint64_t> dsp_fastpath_gen{0};
    std::atomic<bool>     full_resident_identity_active{false};
    llama_moe_slot_runtime * owner_runtime = nullptr;
    static constexpr int32_t k_stage2_max_hit_log_ids = 1024;
    int32_t stage2_max_ids = 0;
    int32_t stage2_n_tables = 0;
    int32_t stage2_auto_max_rows = 0;
    std::atomic<int32_t> active_step_n_rows{0};

    int32_t stage2_effective_max_rows() const {
        const int32_t max_rows = window_max_rows.load(std::memory_order_relaxed);
        if (max_rows <= 0) {
            return 0;
        }
        return (stage2_auto_max_rows > 0)
            ? std::min(max_rows, stage2_auto_max_rows)
            : max_rows;
    }

    bool stage2_rows_allowed(int32_t n_rows) const {
        const int32_t max_r = stage2_effective_max_rows();
        if (n_rows <= 0 || max_r <= 0 || n_rows > max_r) {
            return false;
        }
        const int64_t n_ids = (int64_t) model.hparams.n_expert_used * (int64_t) n_rows;
        return n_ids > 0 && n_ids <= (int64_t) stage2_max_ids;
    }

    std::atomic<bool> stage2_step_active{false};
    int32_t stage2_step_n_rows = 0;
    bool stage2_prev_step_active = false;
    // Atomics permit reporting from the CPU custom-op worker as well as teardown.
    std::atomic<uint64_t> stage2_graph_reasons[(size_t) llama_moe::stage2_reason::count]{};
    std::atomic<uint64_t> stage2_step_checks{0}, stage2_steps_completed{0};
    std::atomic<uint64_t> stage2_cpu_fallbacks{0}, stage2_miss_callbacks{0};
    void report_stage2_attribution() const;
    uint64_t stage2_attrib_flushes = 0; // flush_ubatch runs on the decode thread only
    uint64_t stage2_steps_run = 0;
    uint64_t stage2_decode_steps = 0;
    uint64_t stage2_last_grad_step = 0;
    uint64_t stage2_graph_flips = 0;
    std::atomic<bool> stage2_flip_pending{false};
    std::atomic<uint64_t> stage2_dsp_hits{0};
    std::atomic<uint64_t> stage2_dsp_misses{0};

    // Adaptive lookahead depth controller & per-step telemetry (main thread except atomic eff_depth).
    llama_moe::adaptive_lookahead_controller adaptive_lookahead;
    std::atomic<int32_t> adaptive_eff_depth{0};
    int32_t lookahead_configured_read_n = 0;
    llama_moe::adaptive_step_telemetry step_telemetry;
    uint64_t adaptive_prev_pf_pub = 0;
    std::atomic<uint64_t> legacy_pf_wasted_evict{0};
    std::atomic<uint64_t> legacy_pf_used{0};

    int32_t effective_lookahead_depth() const {
        if (!lookahead.enabled) {
            return 0;
        }
        return adaptive_lookahead.enabled()
            ? adaptive_eff_depth.load(std::memory_order_acquire)
            : lookahead.depth;
    }

    size_t compute_median_pack_bytes() const {
        std::vector<size_t> vals;
        vals.reserve(layers.size());
        for (const auto & st : layers) {
            if (st.enabled && st.pack_bytes > 0) {
                vals.push_back(st.pack_bytes);
            }
        }
        return llama_moe::compute_median_pack_bytes(vals);
    }

    double compute_current_residency_pct() const {
        uint32_t res_num = 0;
        uint32_t res_den = 0;
        compute_partial_residency(res_num, res_den);
        if (res_den > 0) {
            return 100.0 * (double) res_num / (double) res_den;
        }
        if (decode_window > 0 && n_expert > 0) {
            return 100.0 * (double) std::min<int32_t>(decode_window + prefetch_slots, n_expert) / (double) n_expert;
        }
        return 0.0;
    }

    void configure_adaptive_lookahead(int32_t configured_depth) {
        llama_moe::adaptive_lookahead_config acfg;
        acfg.enabled               = env.lookahead_adaptive;
        acfg.window_steps          = env.lookahead_adaptive_window;
        acfg.min_residency_pct     = env.lookahead_adaptive_min_residency;
        acfg.pack_bytes_per_expert = compute_median_pack_bytes();
        acfg.initial_residency_pct = compute_current_residency_pct();
        adaptive_lookahead.configure(configured_depth, acfg);
        const int32_t eff = adaptive_lookahead.enabled() ? adaptive_lookahead.effective_depth() : configured_depth;
        adaptive_eff_depth.store(eff, std::memory_order_release);
        adaptive_prev_pf_pub = lookahead.n_pred_published.load(std::memory_order_relaxed);
    }

    void reset_step_telemetry(bool keep_cleared = false) {
        step_telemetry.reset(keep_cleared);
    }
    std::unordered_map<ggml_tensor *, ggml_tensor *> pf_route_tables;

    struct pf_delta_group {
        int32_t                    pool_gid        = -1; // matching chunk_pool_groups index (-1 if no pool)
        int32_t                    base_target     = 0;  // one bank with only non-evictable Decode chunks
        int32_t                    prealloc_target = 0;  // last resolved per-bank prealloc target
        ggml_backend_buffer_type_t buft            = nullptr;
        size_t                     expert_stride = 0;
        std::array<ggml_type, 4>   fam_types{};
        std::array<size_t, 4>      fam_bytes{};
        size_t                     n_fam         = 0;
        std::array<llama_moe::pf_delta_bank_ledger, 2> ledgers;
    };
    struct pf_delta_chunk {
        int32_t               home_layer = -1;
        int32_t               home_chunk = -1;
        ggml_backend_buffer_t buf = nullptr;
        int                   fd  = -1;
        size_t                bytes = 0;
        int32_t               group_id = 0;
        bool                  quarantined = false;
    };
    std::mutex pf_delta_alloc_mtx;
    // Guarded by pf_delta_alloc_mtx. True once begin_graph_step() closes the
    // quiesced-DSP window before graph_compute(); cleared only after
    // sync_pf_dsp() confirms HTP is quiesced at a graph boundary.
    bool pf_delta_graph_in_flight = false;
    std::mutex pf_delta_mutex;
    std::mutex pf_delta_prealloc_mtx;
    std::thread pf_delta_prealloc_thread;
    std::atomic<bool> pf_delta_prealloc_cancel{false};
    std::atomic<bool> pf_delta_prealloc_active{false};
    // Low-memory single-bank fallback: requested as soon as async prealloc or
    // sync delta alloc hits the soft MemAvailable floor; activated at the next
    // quiescent layer boundary (after DSP sync + Bank 1 chunk adoption) so peak
    // temporary delta ION RAM is cut in half.
    std::atomic<bool> pf_delta_single_bank_requested{false};
    std::atomic<bool> pf_delta_single_bank_active{false};
    // Latched step error from prefill_pf_thread or map_custom callbacks so
    // llama_context::process_ubatch fails cleanly with GGML_STATUS_FAILED
    // instead of spinning or dereferencing unpopulated slots.
    std::atomic<bool> step_error_flag{false};
    std::mutex        step_error_mtx;
    std::string       step_error_msg;
    std::vector<pf_delta_group> pf_delta_groups;
    std::vector<int32_t>        pf_delta_layer_group; // [il] -> index in pf_delta_groups (-1 if none)
    std::vector<pf_delta_chunk> pf_delta_owned;
    int32_t pf_delta_chunk_slots   = 0;
    std::atomic<uint64_t> pf_zero_copy_hits{0};
    std::atomic<uint64_t> pf_zero_copy_bytes{0};
    std::atomic<uint64_t> pf_direct_cold_fills{0};
    std::atomic<uint64_t> pf_delta_streamed{0};

    struct binding {
        ggml_tensor * tensor = nullptr;
        const llama_moe_experts_entry * entry = nullptr;
        size_t tiled_bytes = 0;
        ggml_tensor * chunk_routes = nullptr;
    };

    // 一次读取要用的「打包视图」：prefill 和 decode 各有自己的一套张量与文件布局。
    // 抽出来是为了让 read_expert_directv 能按阶段选，不用复制读取逻辑。
    struct pack_view {
        const std::vector<binding> * bindings = nullptr;
        const std::vector<size_t>  * order    = nullptr;
        size_t base = 0;
        size_t stride = 0;
        std::string path;
        bool ok = false;

        bool valid() const { return ok && bindings && order; }
    };

    struct pending_install {
        int32_t expert = -1;
        int32_t slot = -1;
        llama_moe::slot_manager::ticket request;
        uint64_t io_id = 0;
        bool retry = false;
    };

    /// P0 resize 分阶段计时累加器（LLAMA_MOE_RESIZE_PROFILE=1）。
    /// 字段为 -1 表示本次没发生该阶段（例如 shrink 没有 alloc/bind）。
    struct resize_phase_acc {
        int64_t begin_ns = 0;
        int64_t drain_ns = -1, drop_state_ns = -1, free_ns = -1, state_ns = -1;
        int64_t alloc_ns = -1, bind_ns = -1, manager_ns = -1, publish_ns = -1;
        /// 失败后回滚（再次 drop）的耗时；成功路径为 -1。
        int64_t rollback_ns = -1;
        int64_t total_ns = -1;
        /// 账本快照 + /proc 读取耗时（不含 fprintf/fflush）。它发生在 total 之后、
        /// API 返回之前，属于观测开销；API 墙钟与 total 的差值 = synchronize +
        /// observer + API 入口。
        int64_t observer_ns = -1;
        size_t freed_bytes = 0, alloc_bytes = 0;
        size_t rollback_freed_bytes = 0;
        int32_t from_w = 0, to_w = 0;
        // P1b：ownership 信息（init/resize 都填）
        int32_t ownership_group = 0, groups_total = 0, groups_rebuilt = 0, layers_rebuilt = 0;
        /// 1 = 先分配新组再释放旧组（局部、原子）；0 = 先释放后分配（全窗/内存不足）。
        int32_t atomic = -1;
    };
    /// MoE prefill bank 的模型 buffer 字节（4 个 family 的 prefill tensor 之和）。
    /// 这部分在 model 自己的 buffer 里，P0 阶段不可回收，账本单列。
    size_t prefill_bank_bytes = 0;

    struct tiled_span {
        size_t stride = 0;
        std::string path;
        const llama_moe_packed_shard * index = nullptr;
    };

    struct layer_state {
        bool enabled = false;
        bool pack_ok = false;
        /// P2 实验：该层被整组释放（无窗口、走 bank 回退）。仅 slab 实验使用。
        bool slab_released = false;
        int32_t window_start = 0;   // 本层 decode 窗口的起始 slot（0 表示未启用窗口）
        /// 本层窗口的**总宽度**（缓存区 c_il + 预读暂存区 K）。各层可不同 ——
        /// 见 llama_model::moe_layer_windows()：热层给大、冷层给小。
        /// window_start 恒为 0（每层有自己的 decode 张量，slot 空间就是 [0, width)）。
        int32_t window_width = 0;
        uint8_t k8_missing = 0;
        int32_t k8_group_width = 0;
        int32_t k8_backings = 8;

        std::array<llama_moe::shared_chunk_slots *, 8> shared_chunks{};
        // One offset is guaranteed to each attached borrower until detach.
        // Store offset+1 so a zero-initialized layer means no reservation.
        std::array<int32_t, 8> shared_reservation{};
        struct cold_offer {
            int group, offset, owner, expert;
            uint64_t age;
        };
        std::vector<cold_offer> cold_offers;
        bool needs_spare = false;
        uint8_t shared_shortages = 0;
        int32_t shared_binding_base = 0;
        // Post-verify speculative miss tracking: experts newly missed solely by rows > 0.
        static constexpr size_t kMaxSpecMiss = 64;
        std::array<int32_t, kMaxSpecMiss> spec_miss_exp{};
        std::array<uint8_t, kMaxSpecMiss> spec_miss_min_row{};
        uint8_t spec_miss_count = 0;
        std::array<size_t, 3> shared_pack_order{};
        const uint8_t * placement_classes = nullptr;
        bool preferred_slot(int slot, int expert) const {
            if (!placement_classes) return false;
            auto * shared = shared_chunks[(size_t)(slot / k8_group_width)];
            if (!shared) return false;
            // The physical primary identifies a base backing even when borrowed.
            // Growth backings prefer cold rows; base groups span all three classes.
            int g = shared->primary ? (shared->primary - 1) % 8 : 7;
            return placement_classes[expert] == (g < 3 ? 2 : g < 6 ? 1 : 0);
        }
        std::atomic<int32_t> spare_base_slots{0};

        bool claim_physical_slot(int32_t slot) const {
            if (!shared_binding_base) return true;
            const int32_t group = slot / k8_group_width;
            auto * shared = shared_chunks[(size_t) group];
            if (!shared) return true;
            return shared->claim((size_t) (slot % k8_group_width), shared_binding_base + group);
        }

        bool window_slot_backed(int32_t slot) const {
            if (!k8_missing) return true;
            const int32_t group = slot < 0 ? -1 : slot / k8_group_width;
            return group >= 0 && group < k8_backings && !(k8_missing & (1u << group));
        }

        int32_t backed_window_slots() const {
            if (window_width <= 0) {
                return 0;
            }
            if (!k8_missing || k8_backings <= 0 || k8_group_width <= 0) {
                return window_width;
            }
            int32_t backed = 0;
            for (int32_t g = 0; g < k8_backings; ++g) {
                if ((k8_missing & (1u << g)) != 0u) {
                    continue;
                }
                const int32_t lo = g * k8_group_width;
                if (lo >= window_width) {
                    break;
                }
                const int32_t hi = std::min<int32_t>(window_width, lo + k8_group_width);
                backed += (hi - lo);
            }
            return backed;
        }
        // Called with the layer lock by both demand and prefetch. Bank-mode
        // slots do not use decode-window backing metadata.
        int32_t first_free_slot(int32_t from, int32_t end, bool window_mode, int expert) const {
            if (window_mode && placement_classes) {
                for (int s = from; s < end; ++s)
                    if (slot_to_expert[(size_t)s] == llama_moe_detail::kSlotFree && window_slot_backed(s) &&
                        preferred_slot(s, expert) && claim_physical_slot(s)) return s;
            }
            for (int32_t slot = from; slot < end; ++slot) {
                if (slot_to_expert[(size_t) slot] == llama_moe_detail::kSlotFree &&
                    (!window_mode || (window_slot_backed(slot) && claim_physical_slot(slot)))) {
                    return slot;
                }
            }
            return -1;
        }

        size_t pack_base = 0;
        size_t pack_bytes = 0;
        size_t pack_stride = 0;
        std::string pack_path;
        std::vector<binding> bindings;
        std::vector<size_t> pack_order; // bindings sorted by file offset, i.e. experts packed order
        tiled_span tiled;
        mutable std::atomic<int> tiled_fd{-1};

        // decode 专用的一套（每层独立窗口，ne[2] = c）。prefill 用上面那套。
        bool dec_pack_ok = false;
        size_t dec_pack_base = 0;
        size_t dec_pack_stride = 0;
        std::string dec_pack_path;
        std::vector<binding> dec_bindings;
        std::vector<size_t> dec_pack_order;
        std::vector<int> dec_bind_fams; // binding index -> family
        tiled_span dec_tiled;
        mutable std::atomic<int> dec_tiled_fd{-1};

        /// 预读成功发布进本窗口的次数（诊断用；与 n_hits 的区别是后者统计的是
        /// 主路径命中，这里统计 worker 的产出）。
        uint64_t n_prefetch_published = 0;
        std::vector<int32_t> slot_to_expert;
        std::vector<uint8_t> slot_pf_fresh;
        std::vector<int32_t> expert_to_slot;
        /// 逻辑 expert id -> 打包文件里的 position（identity 时是 0..n-1）。
        /// **只有文件 offset 用它**；slot/LRU/router 仍然全部用逻辑 id。
        std::vector<int32_t> expert_to_pos;
        std::vector<uint64_t> slot_age;
        std::vector<uint8_t> protected_experts;
        /// Persistently pinned hot experts (`LLAMA_MOE_PREWARM`, unless
        /// `LLAMA_MOE_PREWARM_PIN=0`). Unlike `protected_experts` (cleared every
        /// step), these are never evicted, so the resident hot set stays put.
        std::vector<uint8_t> pinned_experts;
        /// Per-expert session usage counts for persistent hot-expert history
        /// (`LLAMA_MOE_HOT_CACHE_PATH`). Populated only when `hot_cache_active`.
        std::vector<uint32_t> hot_expert_hits;
        std::atomic<bool> dec_warmed_once{false};
        /// True once a wide prefill chunk (>= 256 rows) has frequency-warmed
        /// this layer's decode RAM cache in the current prefill phase. Reset
        /// when entering Decode so a subsequent turn refreshes with the new
        /// document's hot experts while preserving existing RAM hits on Chunk 1.
        std::atomic<bool> dec_warmed_wide{false};
        /// Per-expert activation counts from the previous wide prefill chunk
        /// (>= 256 rows) on this layer; cleared on entering Decode / park.
        std::vector<uint16_t> pf_prev_chunk_freq;
        /// True when this layer's decode window physically overlaps the shared
        /// prefill bank(s) in the same base buffer (e.g. tail layers or small
        /// mixed-quant groups under phase_reuse=1). Non-overlapping layers
        /// retain prefill-warm and prefill RAM-hit acceleration even when
        /// phase_reuse=1.
        bool dec_overlaps_prefill = false;
        /// True when `dec_overlaps_prefill` is true ONLY because of one or more
        /// exclusive prefill-bank families while all remaining families have
        /// physically disjoint decode windows (e.g. L0/L1 Q5_K down + Q3_K
        /// gate/up under phase_reuse=1 with 2 banks).
        bool prefill_hybrid_reuse = false;
        std::vector<uint8_t> binding_dec_disjoint;
        std::vector<uint8_t> binding_pf_bank_exclusive;
        /// Per-expert residency mask for exclusive prefill-bank families across
        /// consecutive prefill chunks (identity slot == expert). Cleared on any
        /// transition into/out of decode (`clear_layer_cache`), park, or rebind.
        std::array<std::atomic<uint8_t>, 512> pf_exclusive_resident{};
        void clear_pf_exclusive_resident() {
            for (auto & f : pf_exclusive_resident) {
                f.store(0, std::memory_order_relaxed);
            }
        }
        uint64_t age = 0;
        std::atomic<uint64_t> * global_clock = nullptr;
        uint64_t touch_age() {
            return global_clock ? age = 1 + global_clock->fetch_add(1, std::memory_order_relaxed) : ++age;
        }
        std::mutex mutex;
        std::unique_ptr<llama_moe::slot_manager> manager;
        std::vector<llama_moe::slot_manager::result> requests;
        llama_moe::slot_manager::evict_policy unmanaged_evict_policy = llama_moe::slot_manager::evict_policy::lru;
        llama_moe::lrfu_tracker unmanaged_lrfu;
        bool unmanaged_evict_better(int32_t cand, int32_t cur_best) const {
            if (cur_best < 0) return true;
            const bool c_dem = (slot_age[(size_t) cand] == 0);
            const bool b_dem = (slot_age[(size_t) cur_best] == 0);
            if (c_dem != b_dem) return c_dem;
            if (unmanaged_evict_policy == llama_moe::slot_manager::evict_policy::lrfu) {
                const int32_t ec = slot_to_expert[(size_t) cand];
                const int32_t eb = slot_to_expert[(size_t) cur_best];
                const double lc = unmanaged_lrfu.score(ec);
                const double lb = unmanaged_lrfu.score(eb);
                if (lc != lb) return lc < lb;
            }
            if (slot_age[(size_t) cand] != slot_age[(size_t) cur_best]) {
                return slot_age[(size_t) cand] < slot_age[(size_t) cur_best];
            }
            return cand < cur_best;
        }

        // Reusable per-layer scratch buffers for process() (main graph thread only)
        // to eliminate per-layer heap alloc/free churn across 40 layers every decode step.
        std::vector<int32_t> scratch_experts;
        std::vector<int32_t> scratch_slots;
        std::vector<uint8_t> scratch_requested;
        std::vector<int32_t> scratch_union_ids;

        // Stage-1 DSP resident slot-table fast-path (non-null once initialized).
        ggml_tensor * dsp_slot_table = nullptr;
        std::atomic<bool> dsp_fastpath_ready{false};
        std::atomic<bool> full_resident_identity_ready{false};
        // Stage-2 DSP int16 slot table + hit log + persistent op descriptor.
        ggml_tensor * stage2_slot_table = nullptr;
        ggml_tensor * stage2_hit_log    = nullptr;
        std::atomic<bool> stage2_table_dirty{true};
        std::atomic<bool> stage2_hot{false};
        std::atomic<bool> stage2_want_hot{false};
        int32_t stage2_hit_streak  = 0;
        int32_t stage2_miss_streak = 0;
        ggml_hexagon_moe_slot_map_desc stage2_desc{};
        std::vector<uint8_t> scratch_keep;
        std::vector<int32_t> scratch_pred_in;
        std::vector<pending_install> scratch_pending;
        std::vector<int32_t> scratch_all_ids;
        std::vector<int32_t> scratch_pred_out;
        std::vector<uint8_t> scratch_pred_seen;
        std::vector<int32_t> scratch_need_read;
        std::vector<int32_t> scratch_armed;
        std::vector<int32_t> scratch_used;
        std::vector<uint8_t> scratch_is_miss;
        std::vector<int32_t> scratch_joined_experts;
        std::vector<int32_t> scratch_ids_a;
        std::vector<int32_t> scratch_ids_b;
        std::vector<int32_t> scratch_pf_ids;
        std::vector<uint32_t> scratch_pf_freq;
    };
    struct map_userdata {
        llama_moe_slot_runtime * runtime = nullptr;
        int layer = -1;
        bool deferred = false;
    };

    moe_io_pool io_pool;
    moe_io_pool warm_pool{4};
    moe_io_pool ram_hit_pool{4};
    moe_io_pool decode_split_driver{1};

    struct install_timing {
        int n = 0;
        int n_th = 0;
        bool pack = false;
        int64_t wall_ns = 0;
        int64_t pread_sum_ns = 0;
        int64_t pread_max_ns = 0;
        size_t bytes = 0;
        // Q4 I/O 计时（见 llama-moe-io-timing.h）。旧字段语义不变：
        // pread_sum_ns/pread_max_ns 仍是“每个读单元 elapsed”的和/最大值。
        int64_t unit_total_sum_ns = 0;
        int64_t unit_total_max_ns = 0;
        int64_t pread_seg_sum_ns = 0;
        int64_t pread_seg_max_ns = 0;
        int64_t copy_seg_sum_ns = 0;
        int64_t copy_seg_max_ns = 0;
        int64_t upload_seg_sum_ns = 0;
        uint64_t pread_calls = 0;
        uint64_t pread_bytes = 0;
        uint64_t copy_bytes = 0;
        uint64_t direct_ok = 0;
        uint64_t direct_fallback = 0;
        uint64_t units = 0;
    };

    // 「合并相邻专家读」可行性统计。见 accumulate_runs() 的注释。
    struct run_stats {
        int n          = 0;   // 物理连续段总数（按 expert_to_pos 排序后数）
        int syscalls   = 0;   // 按 MERGE_MAX_EXPERTS 切段后的 preadv 次数（MERGE=2 的投影）
        int experts    = 0;   // 落在段里的专家数（应等于 miss 总数）
        int max        = 0;   // 最长段
        int ok_n       = 0;   // 段内 slot 也连号的段数（统计口径的零拷贝合并）
        int ok_ex      = 0;   // 这些段覆盖的专家数
        int scatter_n  = 0;   // slot 不连号、需 scratch 中转的段数
        int scatter_ex = 0;
    };

    struct ubatch_acc {
        int n_tokens = 0;
        int n_used = 0;
        int n_layers = 0;
        int unique_sum = 0;
        int miss_sum = 0;
        int n_th = 0;
        int pack_layers = 0;
        int64_t wall_ns = 0;
        int64_t pread_sum_ns = 0;
        size_t bytes = 0;
        run_stats runs;
        // Q4 I/O 计时：本图所有 MoE 层的累计/逐层 max 之和。
        int64_t unit_total_sum_ns = 0;
        int64_t sum_layer_max_read_ns = 0;
        int64_t sum_layer_max_pread_ns = 0;
        int64_t sum_layer_max_copy_ns = 0;
        uint64_t pread_calls = 0;
        uint64_t pread_bytes = 0;
        uint64_t copy_bytes = 0;
        uint64_t units = 0;
    };

    struct io_stats {
        std::atomic<uint64_t> n_miss{0};
        std::atomic<uint64_t> n_bytes{0};
        std::atomic<int64_t>  pread_ns{0};
        std::atomic<int64_t>  crc_ns{0};
        std::atomic<uint64_t> crc_reads{0};
        std::atomic<uint64_t> crc_skipped{0};
    };
    llama_moe::verified_crc_bitmap crc_verified;

    /// Q4 I/O 计时全局累计：只在 q4_io_timing_enabled() 时更新，每读单元一次。
    struct io_direct_stats {
        std::atomic<uint64_t> pread_calls{0};
        std::atomic<uint64_t> pread_bytes{0};
        std::atomic<uint64_t> copy_bytes{0};
        std::atomic<uint64_t> direct_ok{0};
        std::atomic<uint64_t> direct_fallback{0};
        std::atomic<uint64_t> buffered_ok{0};
        std::atomic<int64_t>  pread_ns{0};
        std::atomic<int64_t>  copy_ns{0};
        std::atomic<int64_t>  upload_ns{0};
    };

    // R3 合并读的实际执行计数（不是可行性估计）：MERGE=2 时每次合并读记一条。
    std::atomic<uint64_t> n_merge_runs{0};
    std::atomic<uint64_t> n_merge_experts{0};
    std::atomic<uint64_t> n_merge_zerocopy{0};
    std::atomic<uint64_t> n_merge_scatter{0};
    std::atomic<uint64_t> n_merge_fallback_runs{0};   // 非 managed 合并失败后逐专家重读的 unit 数

    // R4a 预读合并：投影计数（MERGE_PREFETCH>=1）与真实执行计数（=2）。
    std::atomic<uint64_t> pf_proj_runs{0};
    std::atomic<uint64_t> pf_proj_syscalls{0};
    std::atomic<uint64_t> pf_proj_experts{0};
    std::atomic<uint64_t> pf_proj_zerocopy{0};
    std::atomic<uint64_t> pf_proj_scatter{0};
    std::atomic<uint64_t> pf_exec_runs{0};
    std::atomic<uint64_t> pf_exec_experts{0};
    std::atomic<uint64_t> pf_exec_zerocopy{0};
    std::atomic<uint64_t> pf_exec_scatter{0};
    std::atomic<uint64_t> pf_exec_fallback{0};
    std::atomic<uint64_t> pf_exec_saved{0};

    /// 每层「下一步预测会用到的专家」列表，由上一层 arm() 写入、本层 process() 消费。
    /// 用途是**零 I/O 成本**地改进淘汰：预测会用的条目不该被换出去。
    /// 每层**被 arm 的那份预测**（保护集，见 process() 的写入处注释）
    std::vector<std::vector<int32_t>> predicted;
    /// 每层紧邻上一层给出的预测（recall 更高，只作额外淘汰提示）
    std::vector<std::vector<int32_t>> pred_hint;
    /// pred_hist[L] = 给层 L 的所有预测，元素是 (提交它的层号, 专家列表)。
    /// 因为 horizon>1 时同一层会被 K 个不同来源各预测一次（层 L-1 猜它、L-2 也猜它…），
    /// 只留最新那份就没法算 recall(k) —— 所以这里保留全部，到层 L 执行时逐条结算。
    std::vector<std::vector<std::pair<int32_t, std::vector<int32_t>>>> pred_hist;
    std::vector<size_t> pred_hist_len;
    uint64_t recall_hit[9]  = {};
    uint64_t recall_pred[9] = {};
    std::mutex pred_mtx;

    // 整个进程的完整 I/O 计量（主路径 + 预读），见 readv_span。
    std::atomic<uint64_t> io_bytes_all{0};
    /// 预读 publish 时 slot 已不属于本专家的次数（应为 0；非 0 = slot 空间混用）
    std::atomic<uint64_t> n_slot_collision{0};
    /// horizon 被按实际块数夹紧的**本 runtime 实例累计次数**（不是全进程；全进程共享的
    /// 只有下面日志限流用的 static clamp_logs 那 16 条额度）。收尾打 horizon-clamp-summary。
    std::atomic<uint64_t> g_n_horizon_clamped{0};
    /// LLAMA_MOE_VERIFY_SLOT 的自检计数
    std::atomic<int> decode_active{0};
    std::atomic<uint64_t> n_verify_ok{0};
    std::atomic<uint64_t> n_verify_bad{0};
    std::atomic<uint64_t> io_calls_all{0};
    io_direct_stats io_direct;
    // 每张图（round）的起止快照，见 process()。
    bool     io_round_active = false;
    int64_t  io_round_begin_ns = 0;
    q4_self_io io_round_self_start;
    uint64_t io_round_start_pread_calls = 0;
    uint64_t io_round_start_pread_bytes = 0;
    uint64_t io_round_start_copy_bytes = 0;
    uint64_t io_round_start_direct_ok = 0;
    uint64_t io_round_start_direct_fallback = 0;
    uint64_t io_round_start_io_bytes = 0;
    uint64_t io_round_start_io_calls = 0;
    uint64_t last_io_bytes = 0;
    uint64_t last_io_calls = 0;
    int64_t last_io_flush_ns = llama_moe_detail::now_ns();
    // 「图执行期间的专家管理耗时」累计，见 add_process_ns。
    std::atomic<int64_t> process_ns{0};
    // 诊断：把 process() 内部再拆三层，用来定位「记账 3.5 → 19.5 ms」那笔异常。
    // 三者的和是 process_ns 的子集，差值就是其余部分（分配、淘汰、统计等）。
    std::atomic<int64_t> readids_ns{0};
    std::atomic<int64_t> install_ns{0};
    std::atomic<int64_t> writeids_ns{0};
    // 诊断：各层「用到的专家并集」大小之和（= 图里真正要做的 (行,专家) matvec 次数）。
    // 用来区分 ε 是「按并集大小（kernel 次数）」还是「按字节」增长。
    std::atomic<int64_t> unique_sum{0};
    std::atomic<uint64_t> demand_miss_sum{0};
    // 诊断：逐层 miss 累计（只统计 decode 步）。用来判断「每层均匀 1.x 个」还是
    // 「少数层很多」—— 前者意味着 40 次串行等待，后者只需解决几层。
    std::vector<uint64_t> miss_per_layer;
    /// miss 在 selected_experts（按分数降序）里的**位置**直方图。
    /// 用来判断能否用「固定尾部预留」代替排序：
    /// 若 miss 集中在末尾几位，就把末尾几位划成第二组，求和顺序不变（可保逐字节一致）。
    /// A2：每层 MoE 的 n_expert_used 里，**末尾**这么多位置允许延后读取。
    ///
    /// 动机：miss 高度集中在分数顺序的末尾（实测 0:0.03 ... 7:0.22）。把这些位置
    /// 的缺失专家延后到「前面那些已驻留专家算完之后」再读，读就与 GPU 计算重叠了。
    /// 固定按位置切（而不是按是否驻留排序切）能保持求和顺序不变 → 输出逐字节一致。
    int32_t matmul_split = 0;

    /// 每层被延后读取的 (expert, slot)，由 phase A 写入、phase B 消费。
    std::vector<std::vector<pending_install>> deferred;

    uint64_t miss_pos[16] = {};
    uint64_t miss_pos_steps = 0;
    uint64_t miss_per_layer_steps = 0;
    int64_t last_process_ns = 0;
    // pmgmt 子项增量基线：只在 flush_ubatch() 里读/更新，与 last_process_ns 同一位置。
    int64_t last_install_ns = 0;
    int64_t last_readids_ns = 0;
    int64_t last_writeids_ns = 0;
    uint64_t last_flush_idx = 0;
    // 预读诊断字段的增量基线，见 flush_ubatch。
    uint64_t last_arm_skipped = 0;
    uint64_t last_wait_count = 0;
    int64_t  last_wait_ns = 0;
    uint64_t last_pred_read = 0;
    uint64_t last_pf_hits = 0;
    uint64_t last_pf_pub = 0;
    uint64_t last_pf_proj_runs = 0;
    uint64_t last_pf_proj_syscalls = 0;
    int32_t  k8_backings = 8;
    int32_t  shrunk_pf_cap = 8;
    bool     spec_demote_enabled = false;
    explicit impl(const llama_model & model);

    bool managers_active() const {
        return first_moe_layer >= 0 && layers[(size_t) first_moe_layer].manager != nullptr;
    }
    void map_k8_bases(moe_window_arena & arena);
    bool k8_view_live(size_t il);
    std::vector<ggml_tensor *> * k8_peers_live(size_t il, int fam);
    struct staged_layer {
        llama_moe_routed_views views;
        std::vector<binding> bindings;
        std::vector<int> bind_fams;
        std::vector<size_t> pack_order;
        bool pack_ok = false;
        size_t pack_base = 0;
        size_t pack_stride = 0;
        std::string pack_path;
        std::unique_ptr<llama_moe::slot_manager> manager;
        std::vector<int32_t> staged_slots;
        std::vector<uint64_t> staged_age;
        std::vector<llama_moe::slot_manager::result> requests;

        void prepare(size_t capacity, size_t experts);
        void publish(layer_state & state) noexcept;
    };
    using arena_set = std::map<int32_t, std::unique_ptr<moe_window_arena>>;
    using staged_layers = std::map<size_t, staged_layer>;
    staged_layers stage_window_layers(const arena_set & arenas,
                                      const std::vector<int32_t> & widths,
                                      int32_t prefetch,
                                      resize_phase_acc * profile = nullptr);
    bool bind_decode_tensors(std::string & fail, const std::vector<char> * only = nullptr);
    void recompute_dec_overlaps_prefill();
    void clear_dec_bindings();
    void commit_step_transitions(const llama_moe::step_runtime_state & captured);
    void compute_partial_residency(uint32_t & res_num, uint32_t & res_den) const;
    int32_t compute_window_max_rows_for(const std::vector<int32_t> & widths, int32_t prefetch) const;
    void compute_window_max_rows();
    void cache_snapshot(std::string & occupied, std::string & widths) const;
    void log_resize_profile(const char * ev, const char * tag, resize_phase_acc & p) const;
    bool has_k8_split() const;
    int32_t resolve_ownership_group() const;
    int32_t layer_to_group(size_t il) const;
    size_t group_begin(int32_t g) const;
    size_t group_end(int32_t g) const;
    void plan_arena_groups();
    bool group_has_width(int32_t g) const;
    bool fixedva_apply_group(moe_window_arena & arena, int32_t g, const char * phase);
    bool fixedva_unmap_group(int32_t g);
    static std::vector<ggml_backend_buffer_t> part_leaf_buffers(const moe_window_arena::part & p);
    static bool part_is_multi(const moe_window_arena::part & p);
    bool extended_unmap_group(int32_t g, bool quarantine_premap = false, size_t * quarantined = nullptr);
    void build_arenas();
    void free_arenas();
    const char * first_arena_buft_name() const;
    size_t layer_window_bytes_per_slot(size_t il) const;
    bool manager_budget_ok(const std::vector<char> & affected,
                           const std::vector<int32_t> & target, int32_t staged_prefetch,
                           std::string & why) const;
    void drop_layer_state_locked(size_t il);
    void clear_layer_dec_pointers(size_t il);
    void drop_decode_window_locked(resize_phase_acc * prof = nullptr);
    int32_t collect_resize_rebuild_groups(std::vector<char> & affected,
                                          std::set<int32_t> & rebuild_groups) const;
    bool resize_decode_window_layers(const std::vector<int32_t> & widths);
    void recompute_window_bytes();

    using k8_sparse_bind_fn = bool (*)(ggml_tensor *, ggml_tensor **, int32_t);
    static k8_sparse_bind_fn k8_sparse_bind(ggml_tensor * t);
    void init_k8_reclaim();

    /// 一次 premap 尝试的记账项（layer/group 只用于日志与回滚定位）。
    struct k8_premap_entry {
        size_t layer = 0;
        size_t group = 0;
        ggml_backend_buffer_t buf = nullptr;
    };
    moe_window_arena::part * find_arena_part(ggml_backend_buffer_t buf);
    void k8_premap_rollback(const std::vector<k8_premap_entry> & tried);
    void premap_k8_backings();
    static bool k8_change_peers(moe_window_arena & arena, size_t g,
                                const std::array<ggml_tensor *, 3> & replacement);

    struct k8_retained_snapshot {
        uint64_t digest = 1469598103934665603ull;
        size_t bytes = 0;
    };
    k8_retained_snapshot k8_snapshot(const layer_state & st, const moe_window_arena & arena, size_t skip) const;
    void k8_check_retained(const layer_state & st, const moe_window_arena & arena, size_t skip,
                           k8_retained_snapshot before, const char * action) const;

    struct k8_victim {
        int group = -1;
        int live = 0;
        uint64_t stale = 0;
    };
    k8_victim k8_pick_victim(const layer_state & st) const;
    size_t k8_release_one();
    size_t k8_restore_one();
    size_t k8_restore_layer(size_t il);
    void chunk_paging_init_config();
    int32_t pool_group_of(size_t il) const;
    int32_t find_free_pos_for_group(int32_t gid) const;
    bool has_free_for_group(int32_t gid) const;
    int32_t select_group_for_restore(int32_t preferred_gid) const;
    int32_t select_group_for_target_grow() const;
    void sync_pool_group_targets_to_alive();
    void restore_pool_group_targets_full();
    bool make_pool_entry(chunk_pool_entry & pc, int32_t gid);
    size_t trim_chunk_pool_one(int32_t preferred_idx = -1);
    size_t restore_chunk_pool_one(int64_t pressure_reserve_kib = 0, int32_t preferred_gid = -1);
    void pool_check_invariants(const char * where);
    void sync_pool_pager_budget();
    void init_chunk_pool(int64_t pressure_reserve_kib = 0);
    void free_chunk_pool();
    void clear_chunk_paging_state();
    void disable_chunk_paging_after_window_loss(const std::string & why, const char * stage);
    size_t chunk_paging_base_bytes_from_arenas() const;
    bool chunk_paging_auto_byte_gate();
    void init_chunk_paging(bool restoring_at_boundary = false);
    void premap_chunk_paging_base(bool restoring_at_boundary);
    int32_t chunk_paging_pl(size_t il) const;
    void chunk_paging_trace_line(const char * op, size_t il, int32_t chunk, size_t bytes,
                                 const char * cls, int uncertain = -1, int unmapped = -1,
                                 const char * reason = "-", int64_t elapsed_us = -1 );
    void chunk_paging_refresh();
    void chunk_paging_touch(int32_t layer, int32_t slot);

    /// 批内容量不足信号（发生了 slot 级淘汰）。只有该层确实还有 absent chunk 时
    /// 才记账 —— 否则 shortage 永远消费不掉，next() 会在预算内反复 free/alloc 抖动。
    uint64_t chunk_paging_shortage_notes = 0;
    uint64_t chunk_paging_install_seen = 0;
    uint64_t chunk_paging_install_no_evict = 0;
    void chunk_paging_note_shortage(int32_t layer);
    bool chunk_paging_shortage_allocatable() const;
    void pool_clear_chunk_slots(layer_state & st, size_t il, int32_t chunk);
    bool k8_steal_global_pool_chunk(size_t target_il);
    size_t k8_alloc_pool_chunk(size_t il, int32_t pl, int32_t chunk);
    size_t global_spare_slots() const;
    bool borrow_cold_slot(size_t il, int group, int & index, int & offset);
    void publish_cold_offers();
    int take_cold_offer(int il, int lo, int hi, uint64_t local_age);
    bool prepare_spare(int il);
    bool expand_shared_binding(size_t il);
    size_t k8_release_pool_chunk(size_t il, int32_t chunk);
    size_t k8_alloc_chunk(size_t il, int32_t chunk, const char * reason);
    size_t k8_alloc_chunk_impl(size_t il, int32_t chunk);
    size_t k8_release_chunk(size_t il, int32_t chunk);
    size_t chunk_paging_free_next();
    size_t chunk_paging_alloc_next();
    bool chunk_paging_needs_tick() const;
    int64_t chunk_paging_tick(int64_t sync_us);
    bool progressive_boot_pending() const;
    int64_t progressive_boot_step(int32_t max_chunks, int32_t max_ms);

    bool slab_experiment_enabled() const {
        return env.slab_experiment;
    }

    /// P2 fallback 池（`LLAMA_MOE_SLAB_POOL=1`，仅 G=1）：
    /// 每层最多一个 active 小窗口 + 一个 restore 后缓存的小窗口；后续 release 复用，
    /// 避免缩容时再次分配。
    std::vector<std::unique_ptr<moe_window_arena>> fallback_active;
    std::vector<std::unique_ptr<moe_window_arena>> fallback_pool;

    /// P2 fallback-window 模式：把整组缩到小窗口（复用 P1b 局部 resize），
    /// 净释放 = 旧组字节 − 新组字节；未选中组缓存保留。`LLAMA_MOE_SLAB_FALLBACK_W`
    /// 是每层总 slot 数（cache+K）；0/未设 = 旧的 bank 释放路径。
    int32_t fallback_width_profile = 0;
    int32_t fallback_width_env() const;
    bool pool_enabled() const;
    bool compatible_fallback(const moe_window_arena & arena, size_t il) const;
    void sort_cold_windows(std::vector<int32_t> & candidates, bool groups);
    void publish_pressure_layers(staged_layers & staged, arena_set & arenas,
                                 const std::vector<int32_t> & widths, bool to_pool);
    size_t release_pool(size_t target_bytes);
    size_t restore_pool(size_t target_bytes = 0);
    size_t grow_pool_to(int32_t target);
    size_t pool_budget_bytes = 0;
    size_t release_with_fallback(size_t target_bytes);
    size_t restore_from_fallback(size_t target_bytes = 0);
    int64_t reclaim_growth_pages(int count);
    size_t current_pressure_target() const;
    void restore_layer_window_layout();
    void init_global_slot_pool();
    void init_direct_chunks();
    void release_graph_pins_locked();
    static const impl * set_direct_eval_thread(const impl * owner) noexcept;
    bool is_direct_eval_thread() const noexcept;
    void begin_direct_layer(const layer_state & state, int rows, int experts_per_row);
    bool allocate_packed_chunk(packed_chunk & chunk, bool can_sync_dsp);
    void discard_unattached_packed_chunk(std::unordered_map<uint32_t, packed_chunk>::iterator it);
    void grow_packed_chunk(int64_t locked, bool can_sync_dsp);
    bool acquire_packed_slot(llama_moe::global_slot_pool::location & loc, int64_t locked, bool can_sync_dsp);

    struct direct_read {
        impl & owner;
        llama_moe::global_slot_pool::location loc{};
        bool pending = false;
        ~direct_read() {
            if (pending) {
                std::lock_guard<std::mutex> lock(owner.packed_mutex);
                owner.global_slots->cancel(loc);
            }
        }
    };
    bool reserve_direct_read(direct_read & read, struct iovec * iov, size_t count, bool allow_growth = true);
    lookahead_expert_prefetch::read_result prefetch_direct_expert(int layer, int expert);
    void publish_direct_route(int layer, int slot, uint32_t offset, const packed_chunk & chunk);
    void route_resident_experts(int layer, std::vector<pending_install> & pending);
    void finish_direct_read(direct_read & read, int layer, int expert, int slot);
    bool packed_slot_copy(int layer, int expert, int bank_slot, struct iovec * iov, size_t count, bool store);
    int64_t packed_pressure(long avail_kb, int32_t low_mb, int64_t high_mb, size_t & target, bool synchronized = false);
    void sample_packed_pressure();
    int64_t pressure_step(int32_t low_mb, int32_t high_mb, int32_t need_mb, int32_t cooldown_ms);
    size_t release_window_slabs(size_t target_bytes);
    size_t restore_window_slabs(size_t target_bytes);
    bool resize_decode_window(int32_t new_width);
    std::unique_ptr<llama_moe::slot_manager> make_slot_manager(size_t il, int32_t window_width,
            int32_t prefetch, int32_t rows, std::string & why) const;
    void init_slot_managers(const std::vector<char> * only = nullptr);

    struct io_trace_payload {
        moe_handoff_context context;
        int32_t slot = -1, needed_count = 0;
    };
    static void observe_io_admission(void * data, const llama_moe::io_admission::observation & event) noexcept;
    void init_io_admission();
    void init_h1_front();
    void init_prefetch_refresh();
    int64_t read_managed_expert(layer_state & state, llama_moe::slot_manager::ticket request,
                               llama_moe::io_admission::origin origin, bool retry = false,
                               bool data_ready = false,
                               llama_moe_io_span_timing * io_out = nullptr);
    int32_t cached_slot(layer_state & st, int32_t expert, bool window);

    // ── live-union 准入（`LLAMA_MOE_LIVE_UNION`，见 docs/live-union.md）────────────
    //
    // 准入是**纯判定**：只读计数、不动物理槽位。真正的淘汰仍由既有分配器按 LRU
    // 完成（managed: slot_manager 的 choose()；legacy: process() 的两轮挑选），
    // 所以这里没有"淘汰到一半"的中间态，也就不可能半发布。
    //
    // 语义（与 src/llama-moe-live-union.h 的 decide_admission 一一对应）：
    //   capacity  = 本批可用的槽数（= process() 的 alloc_hi - alloc_lo）
    //   inflight  = 在途写者占住的槽（预读认领 / 等待中的 demand）—— 不可淘汰
    //   hold      = 常驻、受保护、且不属于本批的槽（pin/lease/persistent）—— 不可淘汰
    //   evictable = 常驻、不属于本批、可被 LRU 淘汰的槽
    //   avail     = capacity - inflight - hold - evictable
    //             = 空槽 + 「已经驻留着本批成员」的槽
    //   于是 avail + evictable = 本层最多能同时容纳多少个不同专家。
    struct admission_view {
        int32_t capacity = 0, inflight = 0, hold = 0, evictable = 0;
        int32_t avail() const { return std::max<int32_t>(0, capacity - inflight - hold - evictable); }
    };
    admission_view live_union_view(const layer_state & st, const std::vector<uint8_t> & requested) const;
    void yield_prefetch(moe_handoff_lock_scope & scope);
    llama_moe::admission_decision live_union_admit(const layer_state & st, int layer, int32_t n_rows,
                                                   int32_t union_size, const std::vector<uint8_t> & requested,
                                                   moe_handoff_lock_scope & scope);
    void trace_managed_claim(layer_state & st, const llama_moe::slot_manager::result & r, moe_handoff_context context);
    bool finish_managed(layer_state & st, llama_moe::slot_manager::ticket request,
                        moe_handoff_context context, bool success, std::exception_ptr error = {});
    lookahead_expert_prefetch::read_result install_managed_prefetch(int layer, int32_t expert, llama_moe::slot_manager::ticket request);
    void clear_layer_cache(layer_state & st);
    void clear_legacy_pf_fresh(layer_state & st, int32_t slot, bool count_wasted) {
        if (llama_moe::clear_legacy_pf_fresh_slot(st.slot_pf_fresh, slot, count_wasted)) {
            legacy_pf_wasted_evict.fetch_add(1, std::memory_order_relaxed);
        }
    }
    int32_t claim_slot_in_window(layer_state & st, int32_t expert, bool cache_only,
                                 const moe_handoff_context * trace_context = nullptr);
    bool publish_slot_in_window(layer_state & st, int32_t expert, int32_t slot, bool mark_pf_fresh = true);

    int prefill_warm_rows() const {
        if (env.prefill_warm_rows_present) {
            return env.prefill_warm_rows_val;
        }
        if (default_global || (decode_window > 0 && shared_bank)) {
            return 512;
        }
        return 0;
    }
    void sync_pf_dsp();
    void reset_pf_delta_cursors();
    void init_dsp_slot_tables();
    bool layer_stage2_window_meets_floor(const layer_state & st, bool check_backed = true) const {
        return llama_moe::stage2_window_meets_floor(
            chunk_paging,
            env.dsp_stage2_fixed_window,
            st.window_width,
            check_backed ? st.backed_window_slots() : -1);
    }
    llama_moe::startup_preload_mode plan_startup_preload(std::vector<size_t> & out_eligible_layers) const;
    bool can_full_resident_identity() const;
    bool try_preload_full_resident_identity();
    bool try_reenter_full_resident_identity();
    bool should_lend_for_elastic_compute(size_t extra_bytes) const;
    void sync_stage2_slot_table_locked(layer_state & st);
    void mark_stage2_table_dirty(layer_state & st);
    void mark_all_stage2_tables_dirty();
    bool layer_stage2_bypasses_lookahead(const layer_state & st, int32_t step_n_rows) const;
    bool probe_stage2_backend_custom_support(ggml_backend_dev_t dev, int32_t max_ids) const;
    void release_protected_layer_locked();
    void invalidate_dsp_fastpath_layer(layer_state & st);
    void invalidate_dsp_stage1_preserve_stage2_layer(layer_state & st, bool stage2_floor_was_met = true);
    void invalidate_all_dsp_fastpath();
    bool try_activate_dsp_fastpath_locked(layer_state & st, int layer);
    void init_shared_pf_routes();
    size_t release_pf_delta_pool(bool recycle = false);
    bool lend_prefill_banks(int32_t target);
    void release_or_quiesce_pf_delta_for_paging_op();
    void teardown_shared_pf_routes();
    bool publish_pf_route_to_decode(layer_state & st, size_t il, int32_t logical_slot, int32_t dec_slot);
    std::vector<int32_t> compute_pf_delta_target_chunks(bool base_only = false, int n_banks = 1, int32_t n_rows = 0) const;
    int64_t effective_pf_delta_shrink_low_kb() const;
    void prepare_pf_delta_for_graph(bool is_prefill, int32_t n_rows = 0);
    bool ensure_pf_delta_one_chunk(int32_t dgid, int bank_id, int32_t target_chunks,
                                   int64_t safety_floor_kb, bool allow_borrow,
                                   const std::atomic<bool> * cancel_flag = nullptr,
                                   bool * allocated_new = nullptr, bool * mem_stopped = nullptr,
                                   bool caller_may_sync_dsp = false,
                                   bool * refused_in_flight = nullptr,
                                   int64_t * stopped_avail_kb = nullptr);
    bool ensure_pf_delta_chunks(int32_t dgid, int bank_id, int32_t need_slots,
                                bool allow_dsp_sync, bool * refused_in_flight,
                                llama_moe_prefill_error & memory);
    int  effective_pf_delta_bank(size_t il) const;
    void maybe_activate_pf_delta_single_bank();
    void record_step_error(int layer, const std::string & msg);
    void record_step_error_cstr(int layer, const char * msg) noexcept;
    void clear_step_error();
    bool has_step_error() const;
    std::string step_error_message();
    bool layer_supports_negative_slot_id(int layer, bool partial_scatter) const noexcept;
    void fill_i32_ids_noexcept(ggml_tensor * tensor, int32_t value) const noexcept;
    void write_error_slot_ids(int layer, ggml_tensor * tensor, bool partial_scatter) const noexcept;
    void rollback_deferred_layer_locked(int layer) noexcept;
    void rollback_deferred_layer(int layer) noexcept;
    void rollback_unmanaged_pending_locked(
            int layer, layer_state & state,
            const std::vector<pending_install> & pending,
            bool window_mode) noexcept;
    void discard_layer_transient_state(int layer) noexcept;
    void prealloc_pf_delta_pool_async(int32_t n_rows = 0);
    void join_pf_delta_prealloc(bool cancel);
    bool resolve_pf_delta_slot_locked(
            const layer_state & st, size_t il, int32_t dgid, int bank_id, int32_t delta_slot,
            struct iovec * iov_out, int32_t * fd_out, int32_t * off_out, ggml_tensor ** routes_out);
    void warm_from_prefill(layer_state & st, int layer, const std::vector<int32_t> & experts,
                           const std::vector<int32_t> & slots, int n_rows, bool is_tail_warm = false);
    lookahead_expert_prefetch::read_result install_prefetch_into_window(int layer, int32_t expert);
    void prewarm_managed(int cur_layer);
    void prewarm_windows(int cur_layer);
    void prewarm_fill_empty_slots(int cur_layer = -1);
    void publish_prewarm_placed(int cur_layer);
    void prewarm_experts();
    void record_hot_expert_hits_locked(layer_state & st, const int32_t * ids, size_t count, uint32_t weight);
    bool maybe_save_hot_cache(bool force) noexcept;
    void resolve_decode_window();
    int32_t demand_capacity(const layer_state & st) const;
    void resolve_live_union_rows();
    ~impl();
    void bind(layer_state & state, ggml_tensor * tensor, int32_t expect_slots,
              std::vector<binding> * out = nullptr);
    tiled_span get_tiled_span(const std::vector<binding> & bindings, const std::vector<size_t> & order,
                              const std::string & raw_path) const;

    using pack_out = layer_state;
    static void finalize_pack(std::vector<binding> & bindings, std::vector<size_t> & order,
                              bool & ok, size_t & base, size_t & stride, std::string & path);
    static void finalize_pack(layer_state & state);
    int fd_for(const std::string & path);

    /// O_DIRECT 版读：先读进 4096 对齐的 thread-local scratch，再 memcpy 给各 iovec。
    /// 目的地址和长度都不保证对齐（gate|up|down 三段），所以不能直接 preadv 进去。
    /// LLAMA_MOE_VERIFY_SLOT=1：每个专家读完就把 slot 里的字节和文件里的字节比一遍。
    /// 这条检查证明「算出来的文件偏移 → 落到的内存」没错位（评审第 2 条那一类错误的
    /// 可执行判据；md5 对比反而证明不了这个，因为这套运行时本来就不是 bit-exact）。
    bool verify_slot_enabled() const {
        return env.verify_slot;
    }

    bool verify_crc_enabled() const {
        return env.verify_crc;
    }

    bool verify_crc_once_enabled() const {
        return env.verify_crc_once;
    }

    bool need_crc_verify(int32_t layer, int32_t expert) const noexcept {
        return !(env.verify_crc_once && crc_verified.is_verified(layer, expert));
    }

    void note_crc_verified(int32_t layer, int32_t expert) noexcept {
        if (env.verify_crc_once) {
            crc_verified.mark_verified(layer, expert);
        }
    }
    bool verify_slot_bytes(const std::string & path, size_t offset,
                           const struct iovec * iov, int niov);
    int buffered_fd_for(int fd);
    void readv_span_buffered(int fd, size_t offset, struct iovec * iov, int niov,
                             llama_moe_io_span_timing * out = nullptr);
    void readv_span_direct(int fd, size_t offset, struct iovec * iov, int niov,
                           llama_moe_io_span_timing * out = nullptr);
    void readv_span(int fd, size_t offset, struct iovec * iov, int niov,
                    llama_moe_io_span_timing * out = nullptr);
    int readv_span(const std::string & path, size_t offset, struct iovec * iov, int niov,
                   llama_moe_io_span_timing * out = nullptr);

    // Reads the packed gate|up|down span (one contiguous run in the experts) with a single preadv,
    // writing each family straight into its own slot. One syscall, one write per byte: no staging
    // buffer and no second copy into the device buffer.
    // 诊断模式（只用于观察耗时，不能互相相减做归因）：
    //   0（默认）正常：preadv 直接写进 slot 张量（GPU 可见）
    //   1 dummy   ：**诊断模式，不是 IO-only 下界**。它跳过 packed/tiled 正常路径
    //               （`packed_dir && mode == 0` 不再成立），改走 raw 路径读进**同一个**
    //               scratch，所有 family 共用一个缓冲区；MoE 图仍然照常计算，
    //               用的是 slot 里的旧数据 ⇒ **输出无效**。
    //               所以它的耗时不能当成"只读不算"的地板（曾被这样误用，见
    //               exps/pipe-in-layer-20261105/README.md §3.34 的更正）。
    //   2 skip    ：完全不读（图仍然照算、slot 里是旧数据）⇒ **同样输出无效**。
    //               **不能**当成"有效推理的算力地板"，只能当"不读盘时的诊断耗时"
    //               （见 exps/pipe-in-layer-20261105/README.md §3.34）。
    // 三种模式**只用于观察耗时**，不能互相相减来归因"成本在写 GPU 缓冲还是 I/O"：
    // 它们走的读取路径不同（dummy/skip 跳过 packed/tiled 分支）、落点不同、
    // 且后两者输出无效、路由与投机接受率都会变 —— 差值没有可比性（§3.34）。
    //
    // 合并读（R3）复用它：只有 mode==0 才走合并路径，否则逐专家回退，保证诊断模式语义不变。
    int read_mode() const {
        return env.read_mode;
    }

    int read_delay_us() const {
        return env.read_delay_us;
    }
    int64_t read_expert_directv(const layer_state & state, int32_t expert, int32_t slot,
                                bool window_mode = false,
                                llama_moe_io_span_timing * io_out = nullptr);

    // ── R3：合并 preadv ────────────────────────────────────────────────────
    //
    // 专家布局是 expert-major：一个专家的 gate|up|down（tiled 或 raw）在文件里连续。
    // 因此 **物理 position 连续的 k 个专家** 在文件里也是一段连续区间；一次 preadv
    // 就能把整段读完，按「专家外层、family 内层」的 iovec 顺序落到各自的 slot。
    //
    // 两条实现路径（对应任务单 §1 R3 的 a/b）：
    //   a) zero-copy iovec：目标 slot 可直接写（tiled 离线包 / raw 非 staging）时，
    //      每个 (专家, family) 一个 iovec，一次 syscall 写进 slot，不经过中间缓冲。
    //      这里**不要求** slot 连号：iovec 各自带地址，文件顺序才是硬约束。
    //   b) scratch + scatter：后端要求 upload hook（raw 字节 → tiled）时，先 preadv 到
    //      可复用的 k*stride scratch（k ≤ LLAMA_MOE_MERGE_MAX_EXPERTS，scratch 上限
    //      LLAMA_MOE_MERGE_SCRATCH_MB），再逐 (专家, family) upload/memcpy 到 slot。
    //      拷贝的是**原始字节**，不做任何重排，tiled 语义不变。
    //
    // 只在同一次 install（同一 wave / 同一 deferred phase）内合并，绝不像素跨 phase：
    // pending 由 phase A 与 phase B 各自构建，两边的读不会拼在一起。
    struct run_io_outcome {
        int64_t ns = 0;
        size_t bytes = 0;
        bool scatter = false;
        llama_moe_io_span_timing io;
    };

    /// LLAMA_MOE_MERGE_READS: 0=关（默认，行为与改动前逐字节一致）、1=只统计不合并、
    /// 2=合并。非法值夹到 0..2。
    int merge_reads_mode() const {
        return env.merge_reads;
    }

    int merge_prefetch_mode() const {
        return env.merge_prefetch;
    }

    int merge_max_experts() const {
        return env.merge_max_experts;
    }

    size_t merge_scratch_bytes() const {
        return env.merge_scratch_bytes;
    }
    bool read_run_directv(const layer_state & state, const pending_install * items, int k,
                          bool window_mode, bool allow_merge, run_io_outcome & out);
    bool read_prefetch_run_directv(const layer_state & state,
                                   const std::vector<llama_moe::prefetch_merge::item> & items,
                                   const std::vector<int> & order,
                                   const llama_moe::prefetch_merge::unit & u,
                                   bool window_mode, run_io_outcome & out);
    void record_prefetch_projection(const llama_moe::prefetch_merge::stats & p);
    void project_prefetch_tasks(const std::vector<lookahead_expert_prefetch::task> & tasks);
    lookahead_expert_prefetch::read_result read_prefetch_one(const lookahead_expert_prefetch::task & t);
    std::vector<lookahead_expert_prefetch::read_result> install_prefetch_batch(
        const std::vector<lookahead_expert_prefetch::task> & tasks);

    static const uint8_t * host_data(const ggml_tensor * tensor) {
        if (!tensor || !tensor->data || (tensor->buffer && !ggml_backend_buffer_is_host(tensor->buffer))) {
            return nullptr;
        }
        return (const uint8_t *) tensor->data;
    }

    static uint8_t * host_data(ggml_tensor * tensor) {
        return const_cast<uint8_t *>(host_data((const ggml_tensor *) tensor));
    }
    void read_i32_ids(const ggml_tensor * tensor, std::vector<int32_t> & ids) const;
    void write_slab_ids(ggml_tensor * tensor, const std::vector<int32_t> & slots, int32_t half) const;
    void write_i32_ids(ggml_tensor * tensor, const std::vector<int32_t> & ids) const;

    std::vector<int32_t> safe_slot_ids;
    void write_safe_slot_ids(ggml_tensor * tensor);
    static run_stats accumulate_runs(const std::vector<pending_install> & pending,
                                     const std::vector<int32_t> & expert_to_pos,
                                     int max_experts);
    static void add_runs(run_stats & dst, const run_stats & src);

    bool prefill_dec_ram_hit_enabled() const {
        return env.prefill_dec_ram_hit;
    }
    llama_moe::prefill_dec_ram_hit_context make_prefill_dec_ram_hit_ctx(
            const layer_state & st, bool window_mode) const;
    bool prefill_dec_ram_hit_eligible(const layer_state & st, bool window_mode = false) const;
    bool prefill_pf_active() const;
    bool prefill_split_active() const;
    int  prefill_prefetch_all_rows_effective() const;
    int  prefill_prefetch_topk_effective(int32_t n_rows, int32_t n_expert_used) const;

    struct bank_pf_state {
        int layer = -1;
        bool complete = false;
        bool failed = false;
        bool needs_main_sync = false;
        std::string error_msg;
        std::array<std::atomic<uint8_t>, 512> ready{};
        std::atomic<int> ready_cnt{0};
        std::vector<uint8_t> planned;
        std::atomic<bool> demand_known{false};
        std::array<std::atomic<uint8_t>, 512> demand{};

        void reset_for_layer(int l, int n_exp) {
            layer = l;
            complete = false;
            failed = false;
            needs_main_sync = false;
            error_msg.clear();
            ready_cnt.store(0, std::memory_order_relaxed);
            demand_known.store(false, std::memory_order_relaxed);
            const int lim = std::min(n_exp, 512);
            for (int i = 0; i < lim; ++i) {
                ready[(size_t) i].store(0, std::memory_order_relaxed);
                demand[(size_t) i].store(0, std::memory_order_relaxed);
            }
            planned.assign((size_t) n_exp, 0);
        }
    };
    /// Active expert mask observed on `first_moe_layer` during the previous wide
    /// prefill chunk (>= 192 tokens), used to focus `prefetch_first_layer()` on
    /// hot L0 experts instead of blindly reading all 256 experts on Chunk 2+.
    std::vector<uint8_t> pf_l0_last_mask;
    /// Token count of the currently executing ubatch (set by begin_ubatch()).
    /// Used to distinguish a final-layer output slice (`L=last`, `n_rows=1..W`
    /// inside a multi-token prefill ubatch) from a true Decode step so L39's
    /// 1-row output slice does not falsely reset hybrid L0/L1 prefill caches.
    int32_t cur_ubatch_tokens = 0;

    struct prefill_phase_b_state {
        bool active = false;
        bool has_b = false;
        bool need_warm = false;
        bool is_tail_warm = false;
        int n_rows = 0;
        std::vector<int32_t> ids_b;
        std::vector<int32_t> experts;
        std::vector<int32_t> full_slots;
    };

    struct decode_phase_b_state {
        bool active = false;
        bool has_b = false;
        bool async_launched = false;
        bool managed = false;
        bool paging_evicted = false;
        bool has_exp_min_row = false;
        int32_t n_rows = 0;
        int32_t n_used = 0;
        int32_t n_unique = 0;
        int32_t resident_at_lookup = 0;
        int32_t alloc_lo = 0;
        int32_t alloc_hi = 0;
        int32_t eff_pf_depth = 0;
        size_t  io_needed_count = 0;
        int64_t io_begin_ns = 0;
        int64_t io_done_ns = 0;
        std::array<uint8_t, 512> exp_min_row{};
        moe_handoff_context trace_context{};
        io_trace_payload needed_trace{};
        std::vector<llama_moe::io_admission::key> io_needed_copy;
        std::vector<pending_install> pending;
        std::vector<int32_t> joined_experts;
        std::vector<uint8_t> is_miss;
        std::vector<int32_t> ids_b;
        bool has_lookahead_pred = false;
        ggml_type lookahead_type = GGML_TYPE_F32;
        int64_t lookahead_ne0 = 0;
        int64_t lookahead_ne1 = 0;
        std::vector<float> lookahead_f32;
        std::vector<int32_t> lookahead_i32;
        install_timing timing{};
        std::exception_ptr io_err;
    };
    install_timing install_pending_shared_pf(
            layer_state & state, const std::vector<pending_install> & pending,
            bank_pf_state * pf_ready_dst,
            const std::vector<uint32_t> * expert_priority = nullptr,
            bool allow_dsp_sync = true);
    install_timing install_pending(layer_state & state, const std::vector<pending_install> & pending,
                                   bool window_mode, bank_pf_state * pf_ready_dst = nullptr,
                                   const std::vector<uint32_t> * expert_priority = nullptr,
                                   bool allow_dsp_sync = true);
    install_timing install_packed_wave(layer_state & state, std::vector<pending_install> & pending,
                                       bool window_mode, bank_pf_state * pf_ready_dst = nullptr);
    llama_moe::slot_manager::ticket wait_managed(layer_state & st, llama_moe::slot_manager::ticket request,
                                                moe_handoff_context context, install_timing & total);

    static double ms_of(int64_t ns) {
        return ns / 1e6;
    }

    static double mib_of(size_t bytes) {
        return bytes / (1024.0 * 1024.0);
    }

    static double par_of(int64_t sum_ns, int64_t wall_ns) {
        if (wall_ns <= 0) {
            return 0.0;
        }
        return (double) sum_ns / (double) wall_ns;
    }
    bool should_log_ubatch(int n_tokens, uint64_t idx) const;

    // ── process() 阶段实现（无持久状态；只用参数、层状态和原有 scratch）──
    struct safe_slot_ids_guard {
        impl * owner = nullptr;
        ggml_tensor * dst = nullptr;
        int layer = -1;
        bool partial_scatter = false;
        bool committed = false;
        safe_slot_ids_guard(impl * o, ggml_tensor * d, int l = -1, bool ps = false)
            : owner(o), dst(d), layer(l), partial_scatter(ps) {}
        ~safe_slot_ids_guard();
        void commit(const std::vector<int32_t> & ids);
    };
    void process_begin_round();
    void process_release_previous_protected(const moe_handoff_context & trace_context);
    void process_prepare_prefill_pf(int layer, int64_t t_enter_ns, int32_t n_rows,
                                    bool window_mode, bool phase_window, bool prefill_pf_mode,
                                    bool prefill_split_mode, bool prefill_pf_chained);
    bool process_prepare_layer_phase(int layer, layer_state & state, int32_t n_rows,
                                     bool phase_window, bool phase_reuse, bool window_mode,
                                     bool lookahead_step, bool prefill_tail_output_layer,
                                     const moe_handoff_context & trace_context);
    void process_enter_window_phase(int layer, layer_state & state);
    void process_clear_shared_decode(layer_state & state, int32_t n_rows);
    void process_record_window_miss(layer_state & state);
    int process_build_demand_request(
        int layer, layer_state & state, bool window_mode, bool managed,
        llama_moe::shared_slot_cache * shared_decode, int32_t n_used,
        std::array<uint8_t, 512> * exp_min_row, int32_t & resident_at_lookup,
        const moe_handoff_context & trace_context);
    void process_prefill_split(
        int layer, layer_state & state, int32_t n_rows, int n_unique,
        const ggml_tensor * expert_ids, const ggml_tensor * lookahead_pred,
        moe_handoff_lock_scope & process_lock, moe_handoff_span & callback,
        safe_slot_ids_guard & safe_slots, bool need_ram_cache_warm);
    void process_prefill_chained(
        int layer, layer_state & state, int32_t n_rows, int n_unique,
        const ggml_tensor * expert_ids, const ggml_tensor * lookahead_pred,
        moe_handoff_lock_scope & process_lock, moe_handoff_span & callback,
        safe_slot_ids_guard & safe_slots, bool need_ram_cache_warm);
    void process_live_union_admit(
        int layer, layer_state & state, int32_t n_rows, int32_t union_size,
        moe_handoff_lock_scope & process_lock);
    void process_record_recall(int layer, const std::vector<uint8_t> & requested);
    void process_take_lookahead_hits(int layer, layer_state & state);
    std::pair<int32_t, int32_t> process_compute_alloc_range(
        const layer_state & state, bool window_mode, bool lookahead_step);
    bool process_prepare_keep_hints(int layer, layer_state & state, bool managed);
    bool process_record_recall_and_prepare_keep_hints(
        int layer, layer_state & state, bool managed, bool do_recall, bool do_keep,
        const std::vector<uint8_t> & requested);
    void process_build_pending(
        int layer, layer_state & state, bool window_mode, bool managed,
        bool prefill_pf_mode, bool allow_defer, llama_moe::shared_slot_cache * shared_decode,
        int32_t n_used_row, int32_t alloc_lo, int32_t alloc_hi, bool has_keep,
        bool & paging_evicted, const moe_handoff_context & trace_context);
    size_t process_prepare_install_budget(int layer, layer_state & state,
                                          const moe_handoff_context & trace_context,
                                          io_trace_payload & needed_trace);
    install_timing process_install_demand(
        int layer, layer_state & state, bool managed, bool window_mode,
        moe_handoff_lock_scope & process_lock, const moe_handoff_context & trace_context,
        io_trace_payload & needed_trace, size_t io_needed_count);
    void process_post_install_paging(
        int layer, layer_state & state, int32_t n_rows, int32_t alloc_lo,
        int32_t alloc_hi, bool managed, bool paging_evicted);
    void process_finish_window_layer(
        int layer, layer_state & state, bool window_mode, bool managed,
        const std::array<uint8_t, 512> * exp_min_row, int n_unique, int32_t n_rows, int32_t n_used,
        bool shared_decode, int32_t eff_pf_depth, size_t io_needed_count,
        const moe_handoff_context & trace_context, moe_handoff_lock_scope & process_lock);
    void process_accumulate_pending_runs(const layer_state & state);
    void process_lookahead_predictions(int layer, layer_state & state,
                                       const ggml_tensor * lookahead_pred, int32_t eff_pf_depth,
                                       int32_t n_rows, const moe_handoff_context & trace_context);
    void snapshot_lookahead_pred_for_phase_b(const ggml_tensor * lookahead_pred,
                                             decode_phase_b_state & ds);
    void process_lookahead_predictions_from_snapshot(int layer, layer_state & state,
                                                     decode_phase_b_state & ds);
    void process_lookahead_predictions_core(int layer, layer_state & state,
                                            int32_t eff_pf_depth, int32_t n_rows,
                                            const moe_handoff_context & trace_context,
                                            const ggml_tensor * lookahead_pred,
                                            const decode_phase_b_state * snap);
    void process_record_and_log_layer(
        int layer, layer_state & state, const ggml_tensor * expert_ids, int n_unique,
        int32_t resident_at_lookup, bool window_mode, bool managed, const install_timing & timing);
    void process_publish_tail(
        int layer, layer_state & state, const ggml_tensor * lookahead_pred,
        int32_t n_rows, bool window_mode, bool prefill_pf_mode, bool need_ram_cache_warm,
        llama_moe::shared_slot_cache * shared_decode, safe_slot_ids_guard & safe_slots);

    /// 只有一个 env 显式存在时才输出 merge-gate 诊断；默认路径一行都不加，
    /// 旧日志因此仍逐字节可比。
    bool merge_gate_log_enabled() const {
        return env.merge_reads_present || env.merge_prefetch_present;
    }
    static const char * merge_gate_managed_name(const llama_moe::merge_gate::inputs & in);
    void record_merge_gate_demand(const llama_moe::merge_gate::decision & d, int n,
                                  bool any_managed, bool all_managed);
    void record_merge_gate_prefetch(const llama_moe::merge_gate::decision & d, int n);
    void log_merge_gate_step();
    void flush_ubatch(const char * kind, uint64_t idx);
    void report_merge();
    void log_io(const char * tag);

    const llama_model & model;
    int32_t n_expert;
    int32_t n_slots;
    int n_enabled = 0;
    int n_pack_ok = 0;
    bool shared_bank = false;
    // 按层 decode 缓存：每层分到 [layer*W, (layer+1)*W) 一段私有 slot 窗口，
    // 窗口内 LRU 跨 token 保留。prefill 不用窗口（一层要用 100+ 专家，装不下 W），
    // 仍然是「整块 bank + 每层清空」。
    //
    // W = 0 表示关闭（退回原行为：所有层共享全部 slot、每层清空）。
    // Geometry scalars also serve concurrent I/O telemetry readers.
    std::atomic<int32_t> decode_window{0};
    /// 窗口适用的最大批宽（行数）。1 = 只服务单 token decode（旧行为）；更大的值让
    /// 投机验证（DSpark，批宽 = n_max+1）这类**小批次**也走窗口，靠跨轮专家复用省读盘。
    ///
    /// 由 LLAMA_MOE_WINDOW_MAX_ROWS 给出想要值，再由 resolve_decode_window() 按
    /// 缓存区容量夹紧 —— 夹紧是必须的：装不下时 process() 是抛异常（运行期崩），
    /// 不是降级。上限另外受「批宽 < 32」约束：再大就走 mul_mat_id 路径，寻址不到
    /// 每层的 `.dec` 视图。
    std::atomic<int32_t> window_max_rows{1};
    /// `LLAMA_MOE_LIVE_UNION` 是否**真的**放宽了批宽（= 静态不变量成立，
    /// 见 resolve_live_union_rows）。false 时运行期复核一律跳过，
    /// 行为与未开该 env 时完全一致（包括没有任何 live-union 日志）。
    bool live_union_active = false;
    /// live-union 诊断计数（只在开关**生效**时累加；默认全 0，不打日志）。
    /// 为什么要它：日志会节流，跑 bench 时光看开头几行判断不出"到底淘汰了多少次"。
    std::atomic<uint64_t> lu_decisions{0}, lu_window{0}, lu_evict{0}, lu_yield{0}, lu_bank{0};
    /// 每层**预读暂存区**的 slot 数（= 预读深度 K）。
    ///
    /// 为什么单列一块：预读的条目是「下一步可能用到」，与「跨 token 复用」是两种
    /// 不同的价值。共用一个 LRU 时，预读会在窗口满时**把跨 token 的缓存条目淘汰掉**
    /// —— 等于预读破坏缓存。分区之后两者互不干扰，覆盖变成**并集**：
    ///   缓存区 [window_start, window_start + c)          跨 token LRU
    ///   预读区 [window_start + c, window_start + c + K)  每步重填，不参与 LRU 淘汰
    int32_t prefetch_slots = 0;
    /// Dynamic-window mode: the decode tensors live in `window_arenas` (one per
    /// ownership group), not in
    /// the model's prefill-bank buffers.  `configured_prefetch` is the K to use
    /// when the window is re-created after a shrink.
    bool dynamic_window = false;
    int32_t configured_prefetch = 0;
    /// P1b：decode arena 按层组切分（LLAMA_MOE_OWNERSHIP_GROUP 层/组）。
    /// 默认 ownership_group = 层数 → 整窗一个 arena（与 P0/P1a 行为一致）。
    std::vector<std::unique_ptr<moe_window_arena>> window_arenas;
    /// 层→组 index（-1 = 该层没有 arena/未启用）
    std::vector<int32_t> layer_arena;
    /// P1b：每层 generation。局部 resize 只递增被重建组内层的 generation，
    /// harness 用它区分「合法重建」与「缓存丢失」。
    std::vector<uint64_t> layer_generation;
    /// 所有组 arena 的 backend 请求字节之和（llama_moe_window_bytes 的口径）
    size_t window_bytes = 0;
    int32_t ownership_group = 1;
    int32_t n_arena_groups = 0;
    std::vector<std::pair<size_t, size_t>> arena_group_ranges;

    // B fixed-VA（task-23，env-gated；默认空 = off）：
    //   fixedva_layers：启用的层（layer id）；group=layer 时 group 的 arena 固定 VA。
    //   fixedva_res：group -> 保留的 extended VA（bytes 必须与 arena buffer 一致）。
    // release 只 free arena，reservation 保留；restore 的新 arena 复用同一 VA。
    std::set<int32_t> fixedva_layers;
    struct fixedva_reservation { uint64_t va = 0; uint64_t bytes = 0; };
    std::map<int32_t, fixedva_reservation> fixedva_res;
    uint64_t window_generation = 0;
    // P3 控制器状态（llama_moe_pressure_step）
    size_t   pressure_full_bytes = 0;
    int32_t  pool_target_depth = 0;
    int32_t  pool_base_depth = 0;
    int64_t  pressure_next_pregrow_us = 0;
    int32_t  pool_prelow_mb = 1024;
    int32_t  pool_trim_mb = 768;
    int32_t  restore_step_mb = 0;
    int32_t  restore_gap_ms = 100;
    int32_t  restore_delay_ms = 0;
    int64_t  pressure_high_since_us = 0;
    int64_t  pressure_next_trim_us = 0;
    int64_t  pressure_next_release_us = 0;
    int64_t  pressure_next_restore_us = 0;
    std::mutex resize_mutex;
    /// 每层窗口的总宽度（c_il + K），下标 = layer index。见 layer_state::window_width。
    std::vector<int32_t> layer_width;
    // Preserve the actual per-layer plan while pressure temporarily shrinks
    // or releases groups.
    std::vector<int32_t> slab_widths;
    /// 统一 LRU：预读与主路径共用**整个窗口**（不分区）。**默认开启**。
    ///
    /// 为什么分区反而慢（实测，每 24 步）：
    ///   分区   miss 53 | 预读写入 3022 | 用到的专家来自预读区 4568 | pmgmt 174ms
    ///   统一   miss 29 | 预读写入 1932 | 用到的专家来自预读区  888 | pmgmt 101ms
    /// 分区下预读区只保留 ~3 步（每步被重填），而 78% 被用到的专家都落在那里 ——
    /// 于是「热专家」用完就被冲掉、下次重读。统一 LRU 让它们自然进入跨 token LRU。
    ///
    /// 分区当初是为了防「预读把缓存成批挤出去」，但那个前提已被 arm 时的过滤消掉：
    /// 预读每层每步只新增约 2.4 个（而不是 8 个），不会造成成批淘汰。
    bool prefetch_unified = true;
    bool pf_probation = false;
    bool evict_logged = false;
    std::atomic<bool> was_window{false};
    int protected_layer = -1;
    int last_moe_layer = -1;
    int first_moe_layer = -1;
    uint64_t graph_epoch = 0;
    const bool near_fill = env.chunk_near_prefetch;
    bool h1_front = false;
    uint64_t h1_front_eligible = 0, h1_front_attempted = 0, h1_front_candidate_ids = 0;
    uint64_t n_prefill_ubatch = 0;
    uint64_t n_decode_step = 0;
    uint64_t window_unique = 0;
    uint64_t window_miss = 0;
    uint64_t bank_unique = 0;
    uint64_t bank_miss = 0;
    ubatch_acc cur;
    // 本 ubatch（一步）内最后一次 demand / prefetch 门控判定的快照。只在
    // LLAMA_MOE_MERGE_READS / MERGE_PREFETCH 显式设置时更新；prefetch worker 与
    // 主线程都会写，用独立 mutex 保护（不碰 state.mutex，避免热路径争用）。
    struct merge_gate_step {
        bool demand_seen = false;
        llama_moe::merge_gate::inputs demand_inputs;
        llama_moe::merge_gate::decision demand_decision;
        bool prefetch_seen = false;
        llama_moe::merge_gate::inputs prefetch_inputs;
        llama_moe::merge_gate::decision prefetch_decision;
    };
    merge_gate_step merge_gate_state;
    std::mutex merge_gate_mutex;
    run_stats g_runs;   // 整进程累计；process() 只在 ith==0 上跑，单线程，无需原子
    std::vector<layer_state> layers;
    std::vector<map_userdata> userdata;
    std::vector<map_userdata> userdata_deferred;
    std::unordered_map<std::string, int> fds;         // 按路径缓存的 fd（缓冲或 O_DIRECT，全进程一致）
    std::unordered_map<std::string, int> buffered_fds; // 非对齐 O_DIRECT 回退用的普通 fd（懒打开）
    std::unordered_map<int, std::string> fd_paths;    // fd -> 路径，回退时据此换普通 fd
    std::mutex fd_mutex;
    std::mutex io_mutex;
    io_stats stats;
    moe_handoff_trace handoff_trace;
    std::atomic<uint64_t> manager_coalesced{0}, manager_promoted{0}, manager_joined{0}, manager_reused{0};
    std::atomic<uint64_t> manager_reads{0}, manager_evicted{0}, manager_stale{0}, manager_failed{0};
    std::atomic<uint64_t> manager_demand_reads{0}, manager_prefetch_reads{0}, manager_prewarm_reads{0}, manager_retry_reads{0};
    std::atomic<uint64_t> manager_quota_skipped{0}, manager_capacity_skipped{0};
    // Must outlive lookahead workers, including constructor unwinding.
    std::unique_ptr<llama_moe::io_admission> io_budget;
    std::vector<llama_moe::io_admission::key> io_needed_snapshot;
    lookahead_expert_prefetch lookahead;
    ggml_tensor * lookahead_pending = nullptr;
    ggml_context_ptr pred_ctx;
    ggml_backend_buffer_ptr pred_buf;
    ggml_tensor * pred_state = nullptr;
    uint64_t pred_step = 0;

    std::unique_ptr<const llama_model, void (*)(const llama_model *)> shared_decode_owner{
        nullptr, [](const llama_model * model) { model->release_moe_shared_bank(); }
    };
    std::unique_ptr<llama_moe::shared_slot_cache> shared_decode_cache;
    bool shared_decode_active = false;
    bool warned_multi_row_shared = false;
    void init_shared_decode();
    void clear_shared_decode() noexcept;

    std::atomic<bool> parked{false};
    std::mutex park_mutex;

    // ── 命中率扫描（诊断，默认关闭）──────────────────────────────────────
    // LLAMA_MOE_SWEEP=<path> 打开，把每个 decode 步、每一层的原始记录写成一行：
    //
    //   L<layer> E:<本层真实用的专家> P:<上一层给本层预测的专家（按分数降序）>
    //
    // 为什么 dump 原始数据而不是在 C++ 里算表：命中率只取决于路由本身，与硬件无关，
    // 所以可以在 Mac 上跑一次、把文件拿来随便分析。dump 之后 cap / K 想怎么扫都行，
    // 不用为每个组合重编译。分析脚本见项目文档里的 analyze_hits.py。
    FILE * sweep_fp = nullptr;
    std::vector<std::vector<int32_t>> sweep_pred;   // sweep_pred[L] = 给层 L 的预测（来自层 L-1）

    // ── 缓存预热表（LLAMA_MOE_PREWARM=<path>）────────────────────────────
    // 文件：每行一层，行号 = 模型层号（与 sweep dump 的 `L<layer>` 同一编号），
    // 行内是逗号/空白分隔的专家 id（`#` 起注释，空行/注释行不占层号）。
    // 第一行 = 层 0，第二行 = 层 1……
    std::vector<std::vector<int32_t>> prewarm_table;
    std::vector<std::vector<int32_t>> hot_cache_loaded;
    bool prewarm_enabled = false;
    bool hot_cache_active = false;
    std::atomic<uint64_t> hot_cache_tokens{0};
    int64_t hot_cache_last_save_ns = 0;
    uint64_t hot_cache_last_saved_tokens = 0;
    std::mutex hot_cache_save_mtx;
    std::atomic<bool> prefill_warm_enabled{false};
    // Cumulative prefill tokens processed since the last Decode phase (reset on Decode entry).
    // Used to distinguish short Turn-2+ follow-ups (<= warm_rows, zero-evict) from long
    // multi-chunk prompts (> warm_rows, tail refresh allowed to evict stale Chunk-0 slots).
    std::atomic<int64_t> prefill_turn_tokens{0};

    // ── 2-Bank Ping-Pong Prefill Lookahead Prefetcher ─────────────────────
    std::mutex prefill_pf_mtx;
    std::condition_variable prefill_pf_cv;
    std::thread prefill_pf_worker;
    bool prefill_pf_stop_flag = false;
    bool prefill_pf_busy = false;
    std::atomic<bool> prefill_pf_has_state{false};
    int prefill_pf_target = -1;
    std::vector<int32_t> prefill_pf_req;
    std::vector<uint32_t> prefill_pf_req_prio;
    int prefill_pf_extra_layer = -1;
    std::vector<int32_t> prefill_pf_extra;
    std::vector<uint32_t> prefill_pf_extra_prio;
    int prefill_pf_next_target = -1;
    std::vector<int32_t> prefill_pf_next_req;
    std::vector<uint32_t> prefill_pf_next_prio;
    // Projected turn_tokens (= prefill_turn_tokens + current chunk n_rows) written by
    // prefetch_first_layer() before process_prepare_layer_phase(first_moe_layer) updates
    // prefill_turn_tokens. Layer 0 takes max(prefill_turn_tokens, hint) so concurrent
    // read/update never double-counts n_rows.
    std::atomic<int64_t> prefill_pf_l0_turn_tokens_hint{0};
    int prefill_pf_done_layer = -1;
    std::vector<uint8_t> prefill_pf_done_mask;
    bank_pf_state bank_pf[2];
    std::vector<prefill_phase_b_state> phase_b_states;
    std::vector<decode_phase_b_state> decode_split_states;
    int active_decode_split_layer = -1;
    bool any_decode_split_active = false;
    struct decode_split_prof_acc {
        uint64_t layers          = 0;
        uint64_t split_layers    = 0;
        int64_t  a_pre_lock_ns   = 0;
        int64_t  a_lock_wait_ns  = 0;
        int64_t  a_plan_ns       = 0;
        int64_t  a_launch_ns     = 0;
        int64_t  a_lookahead_ns  = 0;
        int64_t  a_commit_ns     = 0;
        int64_t  b_lookahead_ns  = 0;
        int64_t  b_wait_ns       = 0;
        int64_t  b_finish_ns     = 0;
        int64_t  b_write_ns      = 0;
    } decode_split_prof;
    std::atomic<uint64_t> decode_split_layers_total{0};
    std::atomic<uint64_t> decode_split_layers_split{0};
    std::atomic<uint64_t> decode_split_layers_all_hit{0};
    std::atomic<uint64_t> decode_split_layers_all_miss{0};
    std::atomic<uint64_t> decode_split_phase_a_slots{0};
    std::atomic<uint64_t> decode_split_phase_b_slots{0};
    std::atomic<int64_t>  decode_split_io_ns{0};
    std::atomic<int64_t>  decode_split_wait_b_ns{0};
    std::atomic<int64_t>  decode_split_hidden_ns{0};
    bool decode_split_layer_enabled(int layer, int n_rows, int batch_rows) const;
    size_t layer_expert_bytes(const layer_state & st) const;
    void abort_decode_split_layer(int layer);
    void abort_all_decode_split();
    std::atomic<uint64_t> prefill_ram_hits{0};
    std::atomic<uint64_t> prefill_ram_bytes{0};
    std::atomic<uint64_t> prefill_pf_submitted{0};
    std::atomic<uint64_t> prefill_pf_hits{0};
    std::atomic<uint64_t> prefill_split_phase_a_slots{0};
    std::atomic<uint64_t> prefill_split_phase_b_slots{0};
    std::atomic<int64_t>  prefill_split_wait_a_ns{0};
    std::atomic<int64_t>  prefill_split_wait_b_ns{0};
    std::atomic<int64_t>  prefill_pf_wait_ns{0};
    struct pf_prof_chunk_acc {
        int64_t  chunk_idx       = 0;
        int64_t  chunk_start_ns  = 0;
        int64_t  l0_wait_ns      = 0;
        int64_t  htp_gap_ns_sum  = 0;
        uint64_t extra_miss_sum  = 0;
        bool     chunk_reset_by_l0 = false;
        std::atomic<int64_t>  io_wall_ns_sum{0};
        std::atomic<int64_t>  prep_ns_sum{0};
        std::atomic<int64_t>  commit_ns_sum{0};
        std::atomic<int64_t>  pread_ns_sum{0};
        std::atomic<int64_t>  copy_ns_sum{0};
        std::atomic<int64_t>  crc_ns_sum{0};
        std::atomic<uint64_t> ufs_bytes_sum{0};
        std::atomic<uint64_t> ram_hits_sum{0};
        std::atomic<uint64_t> cold_fills_sum{0};
        std::atomic<uint64_t> delta_misses_sum{0};
        std::atomic<uint64_t> io_runs_sum{0};
        std::atomic<uint64_t> io_th_sum{0};
        void reset_chunk() {
            chunk_start_ns = 0;
            l0_wait_ns     = 0;
            htp_gap_ns_sum = 0;
            extra_miss_sum = 0;
            io_wall_ns_sum.store(0, std::memory_order_relaxed);
            prep_ns_sum.store(0, std::memory_order_relaxed);
            commit_ns_sum.store(0, std::memory_order_relaxed);
            pread_ns_sum.store(0, std::memory_order_relaxed);
            copy_ns_sum.store(0, std::memory_order_relaxed);
            crc_ns_sum.store(0, std::memory_order_relaxed);
            ufs_bytes_sum.store(0, std::memory_order_relaxed);
            ram_hits_sum.store(0, std::memory_order_relaxed);
            cold_fills_sum.store(0, std::memory_order_relaxed);
            delta_misses_sum.store(0, std::memory_order_relaxed);
            io_runs_sum.store(0, std::memory_order_relaxed);
            io_th_sum.store(0, std::memory_order_relaxed);
        }
    } pf_prof;
    llama_moe::prefill_io::chunk_io_telemetry_acc pf_io_telemetry;
    int64_t               pf_prev_exit_ns = 0;
    int                   pf_prev_layer = -1;
    int                   pf_prev_nrows = 0;
    double                pf_ema_htp_ns = 0.0;
    llama_moe::prefill_io::htp_shadow_ema pf_htp_shadow;
    std::atomic<int64_t>  pf_ema_ns_per_exp{0};
    bool                  prefill_pf_first_layer_primed = false;
    void drain_prefill_workers(bool invalidate_pf = true);
    std::vector<int32_t> build_prefill_pf_request(
            int target,
            const ggml_tensor * lookahead_pred,
            int n_used_row,
            int n_rows,
            size_t pack_bytes,
            bool sort_by_hotness,
            std::vector<uint32_t> * priority_out = nullptr);
    void prefill_pf_ensure_started();
    void prefill_pf_drain(bool invalidate_done);
    void prefill_pf_submit(int target, std::vector<int32_t> && experts,
                           std::vector<uint32_t> && priority = {});
    void prefill_pf_stop();

    // Async prefill->decode RAM warm worker: overlaps ~5.5 ms/layer RAM->RAM warm_from_prefill
    // with the ~55 ms DSP execution of the current layer on bank[layer % 2].
    // Always drained at the start of the next process() call (and park/destructor), so bank[layer % 2]
    // is never overwritten and dec_bindings is never raced.
    std::mutex prefill_warm_mtx;
    std::condition_variable prefill_warm_cv;
    std::thread prefill_warm_worker;
    bool prefill_warm_stop_flag = false;
    bool prefill_warm_busy = false;
    std::atomic<bool> prefill_warm_active{false};
    int prefill_warm_layer = -1;
    std::vector<int32_t> prefill_warm_experts;
    std::vector<int32_t> prefill_warm_slots;
    int prefill_warm_n_rows = 0;
    bool prefill_warm_is_tail = false;
    void prefill_warm_ensure_started();
    void prefill_warm_drain();
    void prefill_warm_submit(int target, std::vector<int32_t> && exps, std::vector<int32_t> && slts, int nrows, bool is_tail_warm);
    void prefill_warm_stop();

    /// 预热读入后的落位记录（层、专家、窗口内 slot 下标）。
    /// 阶段切换时用它「重新发布」映射 —— 数据没被 prefill 碰（物理分离），只有映射被清。
    struct prewarm_place { int32_t layer; int32_t expert; int32_t slot; };
    std::vector<prewarm_place> prewarm_placed;
    /// 是否已读入且尚未被阶段切换消费。consumed 时置回 false（一次性），
    /// park（每轮结束）也会清掉 —— 下一轮必须重新 prewarm_experts()。
    bool prewarm_ready = false;
    void prewarm_init();
    void sweep_init();
    void sweep_write(int layer, const std::vector<int32_t> & used, const std::vector<int32_t> & pred);
    void sweep_write_prefill(int layer, const int32_t * ids, int n_ids, int n_tokens);
    std::vector<ggml_backend_buffer_t> expert_buffers() const;
    void park_expert_memory();
    void ensure_unparked();

    llama_moe_detail::moe_dynamic_dec_bindings dec_bindings;
    uint64_t active_step_epoch = 0;
};

