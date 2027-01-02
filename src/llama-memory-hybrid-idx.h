#pragma once

#include "llama-memory-hybrid.h"

#include <map>
#include <memory>
#include <optional>
#include <unordered_map>
#include <vector>

//
// llama_memory_hybrid_idx
//

// llama_memory_hybrid plus a third cache with one indexer key per token, for block-sparse attention (qwen4exp QSA)
// the indexer is a side buffer over the attention cells: same size, padding, streams and slots, so cell j is one token in both

class llama_memory_hybrid_idx : public llama_memory_hybrid {
public:
    llama_memory_hybrid_idx(
        const llama_model & model,
                            /* attn */
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                 uint32_t   kv_size,
                 uint32_t   n_pad,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
                            /* recurrent */
                ggml_type   type_r,
                ggml_type   type_s,
                 uint32_t   rs_size,
                            /* common */
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   offload,
                     bool   unified,
                            /* layer filters */
    const layer_filter_cb & filter_attn,
    const layer_filter_cb & filter_recr,
                            /* the indexer cache exists only if this is given */
    const layer_filter_cb & filter_idx,
    llama_kv_paged_params   paged = {});

    ~llama_memory_hybrid_idx() = default;

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    void clear(bool data) override;
    size_t trim() override;
    bool reserve(uint32_t min_cells) override;
    void set_sync_cb(sync_cb_t cb) override;
    uint32_t get_used_cells_max_p1() const override;
    uint32_t get_n_kv_alloc() const override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    bool seq_commit_tree(llama_seq_id seq_id, llama_pos anchor_pos, const int32_t * path_nodes, int32_t path_len) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    size_t   release_buffers()          override;
    bool     ensure_buffers()           override;
    bool     is_evicted()         const override;
    uint64_t buffer_generation()  const override;
    uint64_t clear_generation()   const override;

    // state write/load

    uint32_t state_seq_min_kv_cells(llama_seq_id seq_id) const override {
        const uint32_t n_attn = llama_memory_hybrid::state_seq_min_kv_cells(seq_id);
        return mem_idx ? std::min(n_attn, mem_idx->state_seq_min_kv_cells(seq_id)) : n_attn;
    }

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0)       override;

    //
    // llama_memory_hybrid_idx specific API
    //

    llama_kv_cache * get_mem_idx() const;   // nullptr when the model carries no indexer

    // Persistent pooled QSA block-key cache (F16 by default, lazy-grown with paged KV).
    // Once a compress_ratio-token block has all r tokens written, its
    // mean_pool -> RMSNorm -> M-RoPE block key [idx_dim] is immutable until invalidated.
    bool      has_blk_cache() const;
    bool      has_blk_cache_layer(int32_t il) const;
    ggml_type get_blk_cache_type() const;
    uint32_t  get_blk_kv_alloc() const;
    uint32_t  get_blk_n_blocks_alloc(uint32_t ratio) const;
    uint32_t  get_indexer_top_k() const;
    uint64_t  get_blk_storage_gen() const;
    size_t    get_blk_cache_bytes() const;
    uint64_t  get_blk_cache_valid_count(uint32_t ratio) const;
    uint64_t  get_blk_cache_updates_total() const;

    // Build ops to scatter newly-completed block keys into blk_k and read [idx_dim, n_blocks, 1] view.
    ggml_tensor * cpy_blk_k(ggml_context * ctx, ggml_tensor * k_blk_cur, ggml_tensor * blk_idxs, int32_t il) const;
    ggml_tensor * get_blk_k(ggml_context * ctx, int32_t il, uint32_t n_blocks) const;

    // Internal cache lifecycle & validity helpers (used by llama_memory_hybrid_idx_context)
    void sync_blk_cache_capacity();
    void blk_invalidate_all();
    void blk_reset_contiguous_prefix();
    void blk_invalidate_range(llama_seq_id seq_id, llama_pos p0, llama_pos p1);
    void blk_invalidate_ubatch(const llama_ubatch & ubatch, const llama_kv_cache::slot_info * sinfo = nullptr);
    void blk_mark_valid(uint32_t ratio, const std::vector<int32_t> & blocks, uint32_t contiguous_verified_blks = 0);
    void blk_advance_contiguous_prefix(uint32_t ratio, uint32_t contiguous_verified_blks);
    bool blk_is_valid(uint32_t ratio, uint32_t b) const;
    const std::vector<uint32_t> & get_blk_ratios() const;

    // Direct read-only view of a ratio's validity array + verified contiguous prefix for O(ubatch) planning.
    struct blk_valid_view {
        const uint8_t * valid             = nullptr;
        uint32_t        n_blocks_max      = 0;
        uint32_t        valid_prefix_blks = 0;
    };
    blk_valid_view get_blk_valid_view(uint32_t ratio) const;

    // Reusable scratch vectors owned by the cache to eliminate per-step heap churn at 32K..1M.
    std::vector<uint32_t> & scratch_qsa_plan_filled() const    { return qsa_plan_filled; }
    std::vector<uint8_t>  & scratch_qsa_plan_slot_mask() const { return qsa_plan_slot_mask; }
    std::vector<int32_t>  & scratch_qsa_input_blk_of() const   { return qsa_input_blk_of; }
    std::vector<int32_t>  & scratch_qsa_input_filled() const   { return qsa_input_filled; }
    std::vector<uint8_t>  & scratch_qsa_topk_slot_mask() const { return qsa_topk_slot_mask; }

    // Incremental dense-identity prefix [0, n_cells) verified across BOTH mem_attn and mem_idx
    // for a single sequence (every j in [0, n_cells) has !empty, sole seq==seq_id, pos_attn==pos_idx==j).
    // Lets qsa_can_use_block_topk() and llm_graph_input_qsa::set_input() scan only O(ubatch) tail cells.
    void     qsa_id_prefix_reset();
    void     qsa_id_prefix_invalidate_range(llama_seq_id seq_id, llama_pos p0, llama_pos p1);
    void     update_qsa_identity_prefix(
            const llama_ubatch & ubatch,
            const llama_kv_cache::slot_info & sinfo_attn,
            const llama_kv_cache::slot_info & sinfo_idx,
            uint32_t n_stream);
    uint32_t get_qsa_identity_prefix_cells(llama_seq_id seq_id) const;
    const int32_t * get_qsa_identity_iota(uint32_t n_cells) const;

private:
    // forget seq_id (all of it if seq_id < 0) in every cache at once, so a failed restore cannot leave the caches out of step
    // seq_id < 0 drops the whole context, as the caches themselves do on a failed restore
    void state_drop(llama_seq_id seq_id);

    struct blk_layer {
        uint32_t il       = 0;
        uint32_t ratio    = 0;
        uint32_t n_embd_k = 0;
        ggml_backend_buffer_type_t buft = nullptr;
        ggml_tensor * k   = nullptr; // [n_embd_k, n_blocks_alloc] (2D for n_stream == 1)
    };

    struct blk_storage_group {
        ggml_backend_buffer_type_t buft = nullptr;
        std::vector<uint32_t>      layer_indices;
        ggml_context_ptr           ctx;
        ggml_backend_buffer_ptr    buf;
    };

    struct blk_ratio_state {
        uint32_t ratio             = 0;
        uint32_t n_blocks_max      = 0;
        uint32_t valid_max_p1      = 0; // invariant: every b >= valid_max_p1 has valid[b] == 0
        uint32_t valid_prefix_blks = 0; // conservative prefix: blocks [0, valid_prefix_blks) are valid==1 and dense-contiguous pos[j]==j
        std::vector<uint8_t> valid;     // [n_blocks_max], 1 iff cached blk_k[b] is up-to-date
    };

    void init_blk_cache(const llama_model & model);
    bool blk_resize_storage(uint32_t new_kv_alloc);
    void disable_blk_cache_on_oom();

    // the indexer cache holds one key head per layer, so it needs its own hparams:
    // llama_kv_cache keeps a reference to what it is given
    llama_hparams hparams_idx;

    const std::unique_ptr<llama_kv_cache> mem_idx;

    // QSA cached pooled block keys (resident on the same backend buft as mem_idx)
    bool      blk_cache_enabled = false;
    bool      blk_evicted       = false;
    bool      blk_no_alloc      = false;
    ggml_type blk_type          = GGML_TYPE_F16;
    uint32_t  blk_kv_max        = 0;
    uint32_t  blk_kv_alloc      = 0;
    uint32_t  blk_indexer_top_k = 0;
    uint64_t  blk_storage_gen   = 0;
    uint64_t  blk_buf_gen       = 0;
    uint64_t  blk_updates_total = 0;
    sync_cb_t blk_sync_cb;

    std::vector<blk_layer>               blk_layers;
    std::unordered_map<int32_t, uint32_t> blk_map_layer_ids;
    std::vector<blk_storage_group>       blk_groups;
    std::map<uint32_t, blk_ratio_state>  blk_states;
    std::vector<uint32_t>                blk_ratios;

    friend class llama_memory_hybrid_idx_context;
    friend struct llama_context;
    friend struct llama_context_test_access;
    bool unified_window = false;

    struct qsa_identity_prefix_state {
        llama_seq_id seq_id  = -1;
        uint32_t     n_cells = 0;
    };
    qsa_identity_prefix_state            qsa_id_prefix;

    mutable std::vector<uint32_t>        qsa_plan_filled;
    mutable std::vector<uint8_t>         qsa_plan_slot_mask;
    mutable std::vector<int32_t>         qsa_input_blk_of;
    mutable std::vector<int32_t>         qsa_input_filled;
    mutable std::vector<uint8_t>         qsa_topk_slot_mask;
    mutable std::vector<int32_t>         qsa_identity_iota;
};

class llama_memory_hybrid_idx_context : public llama_memory_hybrid_context {
public:
    using slot_info_vec_t = llama_kv_cache::slot_info_vec_t;

    // used for errors
    explicit llama_memory_hybrid_idx_context(llama_memory_status status);

    // used to create a full-cache context
    explicit llama_memory_hybrid_idx_context(llama_memory_hybrid_idx * mem);

    // used to create an update context
    llama_memory_hybrid_idx_context(
            llama_memory_hybrid_idx * mem,
                      llama_context * lctx,
                               bool   optimize);

    // used to create a batch processing context from a batch
    llama_memory_hybrid_idx_context(
            llama_memory_hybrid_idx * mem,
                    slot_info_vec_t   sinfos_attn,
                    slot_info_vec_t   sinfos_idx,
          std::vector<llama_ubatch>   ubatches);

    ~llama_memory_hybrid_idx_context() = default;

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;
    uint64_t get_storage_gen() const override;
    void commit_apply() override;
    bool revert_apply() override;
    void on_compute_success() override;

    //
    // llama_memory_hybrid_idx_context specific API
    //

    // nullptr with no indexer, and for the update context, which builds no sparse graph
    const llama_kv_cache_context * get_idx() const;

    // streams in the current slot info, the `ns` of get_k/get_v; 1 if unified
    uint32_t get_n_stream() const;

    // QSA pooled block-key cache query & graph-build helpers
    bool can_use_blk_cache(int32_t il, uint32_t ratio, int64_t n_kv, int64_t n_stream, bool tree_dirty) const;
    bool can_use_blk_cache_for_ratio(uint32_t ratio, int64_t n_kv, int64_t n_stream, bool tree_dirty) const;
    int64_t get_qsa_upd_bucket(uint32_t ratio, int64_t n_tps, int64_t n_blocks) const;

    // Verified dense-identity prefix blocks [0, prefix_blks) where every cell j in [0, prefix_blks * ratio)
    // is non-empty in both attn & idx, belongs solely to seq_id, and satisfies pos_attn(j) == pos_idx(j) == j.
    int64_t get_qsa_identity_prefix_blks(llama_seq_id seq_id, uint32_t ratio, int64_t n_kv) const;
    const int32_t * get_qsa_identity_iota(uint32_t n_cells) const;
    std::vector<uint8_t> & scratch_qsa_topk_slot_mask() const;
    std::vector<int32_t> & scratch_qsa_input_filled() const;

    ggml_tensor * cpy_blk_k(ggml_context * ctx, ggml_tensor * k_blk_cur, ggml_tensor * blk_idxs, int32_t il) const;
    ggml_tensor * get_blk_k(ggml_context * ctx, int32_t il, uint32_t n_blocks) const;

    // Populate the dirty-block update inputs for the cached QSA block-key path:
    //   upd_blk_cells I32 [ratio * n_upd, 1]
    //   upd_blk_pos   I32 [4 * n_upd]
    //   upd_blk_idxs  I64 [n_upd]
    void set_input_qsa_upd(
            ggml_tensor * upd_blk_cells,
            ggml_tensor * upd_blk_pos,
            ggml_tensor * upd_blk_idxs,
            uint32_t      ratio) const;

    // block-compressed sparse attention (qwen4exp QSA) over the cells of the indexer cache.
    // Blocks cut the position line, not the cell array, so no caller assumes a contiguous layout:
    //   cell_blk  I32 [n_kv, ns]           block each cell belongs to
    //   blk_cells I32 [ratio*n_blocks, ns] cells making up each block (nullptr when using blk_k cache)
    //   blk_pos   I32 [4*n_blocks*ns]      mrope position rows of each block's first token (nullptr when using blk_k cache)
    //   bias      F32 [n_kv, n_tokens/ns, ns] -inf where invisible, large where always visible
    // blk_bias asks for the bias per block instead: [n_blocks, n_tokens/ns, ns]
    // the caller then adds the attention mask, the only part of the bias that varies within a block
    void set_input_qsa(ggml_tensor * cell_blk, ggml_tensor * blk_cells, ggml_tensor * blk_pos,
                       ggml_tensor * bias, const llama_ubatch * ubatch, uint32_t ratio,
                       bool blk_bias,
                       ggml_tensor * dirty_blk_cells = nullptr,
                       ggml_tensor * dirty_blk_pos   = nullptr,
                       ggml_tensor * dirty_bias      = nullptr) const;

private:
    struct qsa_step_plan {
        bool     can_use_cache            = false;
        bool     tree_active              = false;
        bool     submitted                = false;
        int64_t  n_kv                     = 0;
        int64_t  n_blocks                 = 0;
        int64_t  n_upd_bucket             = 0;
        uint32_t contiguous_verified_blks = 0;
        std::vector<int32_t> dirty_blks;  // [n_dirty]
        std::vector<int32_t> dirty_cells; // [n_dirty * ratio]
    };

    void prepare_qsa_step_plans();
    bool align_kv_width();

    llama_memory_hybrid_idx * mem = nullptr;
    bool is_full_ctx = false;

    // streams per ubatch, read from the slot infos before ctx_idx takes them
    // declared first, so it is initialised while sinfos_idx is still intact
    const std::vector<uint32_t> ns_ubatch;

    // null unless the model has an indexer and this is a batch or full context
    const llama_memory_context_ptr ctx_idx;

    struct applied_state {
        llama_kv_cache::append_state attn, idx;
        llama_memory_recurrent::slot_state recurrent;
        llama_memory_hybrid_idx::qsa_identity_prefix_state prefix;
        bool captured = false;
    };
    std::optional<applied_state> before_apply;

    // mirrors the base class's ubatch cursor, which is private there
    size_t i_cur = 0;

    // per-ratio dirty block update plan computed during apply() for the current ubatch
    mutable std::map<uint32_t, qsa_step_plan> step_plans;
};
