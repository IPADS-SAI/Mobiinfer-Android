#pragma once

#include "llama-unified-reclaim.h"
#include "llama-physical-frame.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "llama-moe-config.h"
#include "llama-moe-step.h"
#include "llama-moe-stage2-attribution.h"

#include <memory>
#include <vector>

class llama_kv_cache;
class llama_kv_cache_context;
class llama_memory_hybrid_idx;
struct llama_ubatch;
struct llama_model;
struct llama_moe_routed_views;

namespace llama_moe {
struct lookahead_momentum_state;
}

class llama_moe_slot_runtime {
public:
    static constexpr int max_prefetch_depth = llama_moe::config::max_prefetch_depth;
    // Model allocation and runtime must reserve the same number of slots.
    // 纯函数实现见 llama-moe-config.h（host 单测覆盖负 depth / bank 太小）。
    static int normalize_prefetch_depth(int bank, int requested) {
        return llama_moe::config::normalize_prefetch_depth(bank, requested);
    }
    explicit llama_moe_slot_runtime(const llama_model & model);
    ~llama_moe_slot_runtime();

    bool uses_layer(int layer) const;
    bool lookahead_prefetch_enabled() const;
    bool lookahead_momentum_enabled() const;
    bool prefill_prefetch_enabled() const;
    bool prefill_split_overlap_enabled() const;
    bool decode_split_overlap_enabled(int layer, int n_rows, int batch_rows) const;
    bool prefill_cache_warmed() const;
    bool has_prefill_l0_mask() const;
    void prefetch_first_layer(int n_rows);
    void cancel_first_layer_prefetch();
    void prealloc_pf_delta_pool_async();
    void begin_ubatch(const int32_t * tokens, const int32_t * pos, int32_t n_tokens,
                      bool single_seq = true, int32_t seq_id = 0);
    void prefetch_anchor(const int32_t * tokens, int32_t n_tokens);
    int  lookahead_prefetch_depth() const;
    /// 提前**几层**提交 gate 预测（跨层流水的 horizon）。1 = 只预测下一层（旧行为）。
    /// 建图时按它插 horizon 个 gate，process() 时按它逐个 arm 目标层。
    int  lookahead_horizon() const;
    int  lookahead_prefetch_max_rows() const;
    /// 每层 decode 窗口宽度（slot 数）。0 = 未启用按层窗口。
    int  decode_window() const;
    uint64_t window_generation() const;
    bool resize_decode_window(int width);
    bool resize_decode_window_layers(const std::vector<int32_t> & widths);
    /// 窗口覆盖的最大批宽（行数）。1 = 只服务单 token decode；>1 时投机验证
    /// （DSpark，批宽 = n_max+1）这类小批次也走窗口。
    ///
    /// **必须与 process() 的 window_mode 用同一个数**：它还决定建图时用哪套 slot
    /// 张量（每层 `.dec` 视图 vs prefill 共享视图），见 llama-context 的
    /// `moe_decode_phase`。两处判据不一致 → 张量所指的槽段与实际写入的槽段错位。
    int  window_max_rows() const;
    size_t decode_window_bytes() const;
    bool chunk_paging_enabled() const;
    bool chunk_paging_needs_tick() const;
    int64_t chunk_paging_tick(int64_t sync_us = -1);
    bool unified_window_init(llama_memory_hybrid_idx & cache, size_t cap, bool verify);
    bool unified_window_step(size_t headroom, const llama_ubatch & ubatch, const llama_kv_cache_context * attn,
                             uint32_t staging_tokens, size_t & shortfall);
    size_t release_unused_frames(size_t target = SIZE_MAX);
    size_t shared_kv_bytes() const;
    size_t window_backing_bytes() const;
    size_t resident_window_kv_bytes() const;
    bool admit_window_restore(size_t resident_kv);
    std::shared_ptr<llama_physical::slice> physical_kv(ggml_backend_buffer_type_t bt, size_t bytes);
    bool physical_engram() const;
    void physical_gather(const ggml_tensor * src, const std::vector<int32_t> & idx, float * out);
    void engram_begin_turn();
    void engram_finish_admission(bool accepted);
    const std::vector<int32_t> * engram_indices() const;
    void engram_barrier(bool prefill, bool after);
    size_t chunk_paging_mapped_bytes() const;
    int32_t chunk_paging_resident_chunks() const;
    int32_t layer_cached_experts(int32_t layer) const;
    uint64_t layer_generation(int32_t layer) const;
    uint64_t layer_cache_digest(int32_t layer) const;
    /// True when ALL enabled MoE layers have all [0, n_expert) experts preloaded
    /// in identity slots (slot[e] == e) and are neither shrunk nor parked.
    /// While active, every batch size (prefill, decode, multi-row speculative verify)
    /// binds per-layer `.dec` identity tensors directly with zero CPU slot-map splits.
    bool full_resident_identity() const;
    bool layer_full_resident_identity(int layer) const;
    /// True when elastic_compute_grow should borrow chunk_paging slabs before
    /// growing the temporary wide-prefill compute buffer by `extra_bytes`.
    bool should_lend_for_elastic_compute(size_t extra_bytes) const;
    /// Probe without changing mappings. Recheck after synchronizing backends,
    /// before any graph binding, L0 prefetch, or elastic compute loan.
    size_t prefill_reclaim_bytes(int32_t n_rows) const;
    size_t reclaim_for_prefill(int32_t n_rows);
    /// Returns a device-resident [1, n_expert] I32 slot lookup table tensor when
    /// `layer` is eligible for zero-CPU-split DSP slot translation (all experts
    /// resident in the decode window for `n_rows`). Returns nullptr otherwise.
    ggml_tensor * layer_dsp_slot_table(int layer, int n_rows) const;
    /// Stage-2: true when `layer` can run HTP_OP_MOE_MAP_SLOTS on DSP with
    /// early-break/resume on miss (partial-resident decode window, e.g. W < n_expert).
    bool layer_dsp_stage2_eligible(int layer, int n_rows) const;
    llama_moe::stage2_reason layer_dsp_stage2_reason(int layer, int n_rows) const;
    void record_stage2_graph_reason(llama_moe::stage2_reason reason);
    void record_stage2_callback(bool dsp_miss);
    ggml_tensor * build_stage2_slot_ids_tensor(
        ggml_context * ctx,
        ggml_tensor * expert_ids,
        int layer);
    /// Context-owned dynamic Decode views for `layer`, or nullptr when static/bank-only.
    const llama_moe_routed_views * dec_views(int layer) const;

    /// Per-submission graph step lifecycle for FIFO delayed settlement in llama_context.
    bool begin_graph_step(uint64_t epoch, int n_rows);
    void capture_step_state(llama_moe::step_runtime_state & out);
    bool finish_graph_step(uint64_t epoch, bool committed, llama_moe::step_runtime_state & captured);
    bool has_step_error() const;
    void clear_step_error();
    std::string step_error_message() const;
    // C-ABI exception containment hook for all ggml_map_custom* / Stage-2 miss
    // trampolines (invoked across pure-C ggml-cpu.c without C++ unwind tables).
    void handle_custom_op_exception(int layer, ggml_tensor * dst, bool partial_scatter,
                                    const char * op_name, const char * what) noexcept;

    /// Stage-2 decode-step lifecycle hooks around graph compute.
    bool begin_stage2_step(int n_rows);
    void end_stage2_step(bool ok);
    void commit_stage2_transitions();
    /// Single-point Stage-2 DSP int16 slot-table invalidation & publish helpers
    /// (for external prefetchers such as Draft-window async expert prefetch).
    /// Pass `layer < 0` to mark all Stage-2 layers dirty.
    /// `sync_stage2_slot_tables()` MUST only be called on the main compute thread
    /// at quiescent graph boundaries (when no HTP graph is in flight).
    void mark_stage2_slot_table_dirty(int layer = -1);
    void sync_stage2_slot_tables();
    uint64_t dsp_fastpath_generation() const;
    int32_t  dsp_fastpath_layer_count() const;
    size_t release_window_slabs(size_t target_bytes);
    size_t restore_window_slabs(size_t target_bytes);
    int64_t pressure_step(int32_t low_mb, int32_t high_mb, int32_t need_mb, int32_t cooldown_ms);
    size_t  reclaim_growth_for_reset(int32_t low_mb);
    bool    progressive_boot_pending() const;
    int64_t progressive_boot_step(int32_t max_chunks, int32_t max_ms);
    bool decode_in_flight() const;
    size_t pool_bytes() const;
    int64_t total_unique() const;
    int64_t total_miss() const;
    int64_t total_demand_miss() const;
    int64_t total_wait_ns() const;
    int64_t total_pread_bytes() const;
    size_t pressure_full_bytes() const;
    bool pressure_shrunk() const;
    static void map_custom_deferred(ggml_tensor * dst, const ggml_tensor * a, const ggml_tensor * b,
                                    int ith, int nth, void * userdata);
    // 0 = off (no next-layer predict / prefetch). 1..16 = predicted experts per layer.
    // Safe between llama_decode calls; in-flight prefetch is drained first.
    void set_lookahead_prefetch_depth(int depth);
    void set_lookahead_pred(ggml_tensor * pred_ids);
    /// Per-context 2-bank state for optional trained expert predictor `_prev`
    /// terms (e.g. minicpm5_moe). Lazily allocated in `buft` and zero-filled.
    ggml_tensor * predictor_state(int64_t ne0, int64_t ne1, ggml_backend_buffer_type_t buft);
    uint64_t & predictor_step();
    ggml_tensor * build_slot_ids_tensor(
        ggml_context * ctx,
        ggml_tensor * expert_ids,
        int layer, bool deferred);
    // Non-deferred overload for callers that do not emit a matmul_split Phase B trigger.
    ggml_tensor * build_slot_ids_tensor(
        ggml_context * ctx,
        ggml_tensor * expert_ids,
        int layer);
    void process(int layer, const ggml_tensor * expert_ids, ggml_tensor * slot_ids,
                 bool deferred, const ggml_tensor * lookahead_pred = nullptr);
    void process(int layer, const ggml_tensor * expert_ids, ggml_tensor * slot_ids,
                 const ggml_tensor * lookahead_pred = nullptr);

    void discard_deferred();

    /// 累加「图执行期间的专家管理耗时」（`map_custom` 回调内）。
    ///
    /// 为什么单独量它：`process()` 是 CPU 自定义 op，跑在图执行中间，
    /// 每层一次、每 token 40 次，且前后都要 GPU/CPU 同步。它占总时间的比例
    /// 决定了「缓存在端上为什么不下速度」—— 是读得慢，还是这段结构本身贵。
    void add_process_ns(int64_t ns);

    /// 诊断计数快照（累计值，纳秒）。调用方在**一次前向**的前后各取一次做差，
    /// 就得到这次前向的分解，不必依赖 flush 的节流窗口去反推。
    ///
    /// 为什么要把 process() 再拆开：实测 1 行步的「非 I/O 记账」是 3.5 ms，
    /// 3 行步却涨到 19.5 ms（5.5×），而 I/O 只涨 1.72×。要定位这笔异常，
    /// 必须知道它是花在「回读 expert_ids」「读盘」还是「写回 slot_ids」上。
    struct counters {
        int64_t process;    // 整个 process() 回调（= 下列各项 + 其余）
        int64_t readids;    // read_i32_ids：从计算后端回读 expert_ids
        int64_t install;    // install_pending：读盘 + 写进 GPU 可见的槽位
        int64_t writeids;   // write_i32_ids：把 slot_ids 写回计算后端
        int64_t miss;       // 本次前向真正 miss 的 (行, 专家) 次数（各层累计）
        int64_t bytes;      // 本次前向真正读到的字节（各层累计）
        int64_t unique;     // 本次前向各层专家**并集**大小之和（= 实际要做的 matvec 次数）
    };
    counters counters_snapshot() const;

    /// A2 phase B：执行被延后的专家读取（见 process_deferred 实现）。
    void process_deferred(int layer);
    /// 建 A2 的 phase B 节点：输出是 `slot_ids` 的副本，同时依赖 `dep`
    /// （前段专家的 matmul 输出）—— 保证它排在前段算完之后执行。
    ggml_tensor * build_deferred_trigger(ggml_context * ctx, ggml_tensor * slot_ids,
                                         ggml_tensor * dep, int layer);
    ggml_tensor * build_prefill_phase_a(ggml_context * ctx, ggml_tensor * expert_ids, int layer);
    ggml_tensor * build_prefill_phase_b(ggml_context * ctx, ggml_tensor * ids_a,
                                        ggml_tensor * dep, int layer);
    void process_prefill_phase_b(int layer, ggml_tensor * ids_b);
    ggml_tensor * build_decode_phase_a(ggml_context * ctx, ggml_tensor * expert_ids, int layer);
    ggml_tensor * build_decode_phase_b(ggml_context * ctx, ggml_tensor * ids_a,
                                       ggml_tensor * dep, int layer);
    void process_decode_phase_a(int layer, const ggml_tensor * expert_ids, ggml_tensor * ids_a,
                                const ggml_tensor * lookahead_pred = nullptr);
    void process_decode_phase_b(int layer, ggml_tensor * ids_b);
    /// 末尾保留多少个位置用于「延后读取」。0 = 关闭 A2。
    int  matmul_split() const;

    /// 一轮完整生成结束后拆掉专家缓存的 Metal 包装，丢掉宿主物理页。
    /// 下次 process() / llama_decode 会自动再包。页内容作废，必须清 LRU。
    void park_expert_memory();
    void ensure_unparked();

    /// 在 prefill 之前、空闲期把静态预热表读进各层 decode 窗口（见 LLAMA_MOE_PREWARM）。
    /// decode 段与 prefill 段物理分离，所以这笔读能活过 prefill，阶段切换只重挂映射。
    /// 调用期间不得有 decode 在飞（App：mmproj 卸载后、prefill 前）。
    void prewarm_experts();
    bool save_hot_cache(bool force = false) noexcept;
    int32_t prefill_warm_rows() const;
    bool prefill_warm_enabled() const;
    void set_prefill_warm_enabled(bool enabled);
    void reset_prefill_turn_tokens();
    // Post-verify feedback: demote newly-missed experts loaded solely for rejected speculative rows (> n_accepted).
    void spec_feedback(int32_t n_accepted);

    static constexpr int default_prefill_prefetch_all_rows =
            llama_moe::config::default_prefill_prefetch_all_rows;
    static int parse_prefill_prefetch_all_rows(const char * env_value) {
        return llama_moe::config::parse_prefill_prefetch_all_rows(env_value);
    }
    static int prefill_prefetch_all_rows_threshold() {
        return llama_moe::config::prefill_prefetch_all_rows_threshold();
    }
    static bool should_prefill_prefetch_all(int32_t n_rows, int threshold) {
        return llama_moe::config::should_prefill_prefetch_all(n_rows, threshold);
    }
    int  prefill_prefetch_all_rows_for_chunk() const;
    int  prefill_prefetch_topk_for_chunk(int32_t n_rows, int32_t n_expert_used) const;
    bool prefill_adaptive_io_enabled() const;

private:
    static void map_custom_slab(
            ggml_tensor * dst,
            const ggml_tensor * ids_unused,
            const ggml_tensor * expert_ids,
            int ith,
            int nth,
            void * userdata);
    static void map_custom(
        ggml_tensor * dst,
        const ggml_tensor * src,
        int ith,
        int nth,
        void * userdata);
    static void map_custom_lookahead(
        ggml_tensor * dst,
        const ggml_tensor * a,
        const ggml_tensor * b,
        int ith,
        int nth,
        void * userdata);
    static void map_custom_prefill_a(
        ggml_tensor * dst,
        const ggml_tensor * src,
        int ith,
        int nth,
        void * userdata);
    static void map_custom_prefill_a_lookahead(
        ggml_tensor * dst,
        const ggml_tensor * a,
        const ggml_tensor * b,
        int ith,
        int nth,
        void * userdata);
    static void map_custom_prefill_b(
        ggml_tensor * dst,
        const ggml_tensor * a,
        const ggml_tensor * b,
        int ith,
        int nth,
        void * userdata);
    static void map_custom_decode_a(
        ggml_tensor * dst,
        const ggml_tensor * src,
        int ith,
        int nth,
        void * userdata);
    static void map_custom_decode_a_lookahead(
        ggml_tensor * dst,
        const ggml_tensor * a,
        const ggml_tensor * b,
        int ith,
        int nth,
        void * userdata);
    static void map_custom_decode_b(
        ggml_tensor * dst,
        const ggml_tensor * a,
        const ggml_tensor * b,
        int ith,
        int nth,
        void * userdata);

    void observe_l0_experts(const int32_t * expert_ids, int32_t n_rows, int32_t stride);
    bool arm_l0_lut(const int32_t * tokens, int32_t n_tokens, int32_t max_reads_cap);
    bool arm_l0_lookahead(int32_t layer, const std::vector<int32_t> & pred, uint64_t epoch, int32_t rows);

    friend struct llama_moe_slot_test_access;

    struct impl;
    // Destroy pimpl (and its worker threads) before momentum_state.
    std::unique_ptr<llama_moe::lookahead_momentum_state> momentum_state;
    std::unique_ptr<impl> pimpl;
};
