#pragma once

#include "llama-batch.h"
#include "llama-graph.h"
#include "llama-memory.h"

#include <map>
#include <set>
#include <vector>

//
// llama_memory_recurrent
//

// TODO: extract the cache state used for graph computation into llama_memory_recurrent_context_i
//       see the implementation of llama_kv_cache_context_i for an example how to do it
class llama_memory_recurrent : public llama_memory_i {
public:
    llama_memory_recurrent(
            const llama_model & model,
                    ggml_type   type_r,
                    ggml_type   type_s,
                         bool   offload,
                     uint32_t   mem_size,
                     uint32_t   n_seq_max,
                     uint32_t   n_rs_seq,
        const layer_filter_cb & filter);

    ~llama_memory_recurrent() = default;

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

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    bool can_commit_tree(llama_seq_id seq_id, const int32_t * path_nodes, int32_t path_len) const;
    bool seq_commit_tree(llama_seq_id seq_id, llama_pos anchor_pos, const int32_t * path_nodes, int32_t path_len) override;
    bool seq_select_snapshot(llama_seq_id seq_id, uint32_t node_idx, llama_pos new_pos);
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    size_t   release_buffers()          override;
    bool     ensure_buffers()           override;
    bool     is_evicted()         const override;
    uint64_t buffer_generation()  const override;
    uint64_t clear_generation()   const override;

    bool prepare(const std::vector<llama_ubatch> & ubatches);

    // find a contiguous slot of memory cells and emplace the ubatch there
    bool find_slot(const llama_ubatch & ubatch);

    bool get_can_shift() const override;
    bool get_can_seq_rm_part() const override;

    // state write/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    bool state_read_rejected_without_mutation() const {
        return state_read_rejected_without_mutation_;
    }

    uint32_t head = 0; // the location where the batch will be placed in the cache (see find_slot())
    uint32_t size = 0; // total number of cells, shared across all sequences
    uint32_t used = 0; // used cells (i.e. at least one seq_id)

    // number of recurrent-state snapshots per seq for rollback; tensors are widened to (1 + n_rs_seq) groups
    uint32_t n_rs_seq = 0;

    // Single-slot deferred-commit GDN mode: s_l holds only 1 FP32 live row (no s_snap_l ring),
    // while multi-token verify steps record tiny (k, v, g, b) replay tapes and defer advancing s_l
    // until the exact accepted token count is known.
    bool deferred_gdn_commit = false;
    bool a4_gdn_dbg_enabled  = false;

    // Per-ubatch transaction for llama_decode failure semantics.
    // The batch context's apply() opens it right before find_slot(). The llama_context
    // discards it once the ubatch succeeds, or rolls it back when the ubatch fails.
    void ubatch_tx_begin();
    void ubatch_tx_discard() { ubatch_tx.active = false; }
    // Restore the metadata (cells, head, used, rs_idx, pending GDN commit) captured by
    // ubatch_tx_begin(). If the graph may already have written state rows (data_written),
    // sequences whose pre-ubatch state lived in the rows the ubatch writes can no longer
    // be restored. They are appended to `lost`, and the caller must remove them entirely.
    // Returns false if no transaction was open (the failure happened before apply()).
    bool ubatch_tx_rollback(bool data_written, std::vector<llama_seq_id> & lost);

    bool is_deferred_gdn_commit() const { return deferred_gdn_commit; }
    bool has_pending_gdn_commit() const { return deferred_gdn_commit && pending_gdn_commit && pending_gdn_commit_tokens > 0; }
    uint32_t get_pending_gdn_commit_tokens() const { return pending_gdn_commit_tokens; }
    void clear_pending_gdn_commit() {
        pending_gdn_commit        = false;
        pending_gdn_total_tokens  = 0;
        pending_gdn_commit_tokens = 0;
    }

    // QWEN4EXP writes rollback snapshots only on verify-sized graphs (T <= K)
    // and keeps the K=1 main path on prefill.  For those archs a prefill graph
    // leaves only slot 0 valid; seq_rm must refuse a rollback instead of
    // reading a stale snapshot.  Other archs keep the historical behaviour
    // (their prefill still writes all K slots).
    bool strict_snapshots = false;

    // per-seq rollback index
    std::vector<uint32_t> rs_idx;

    void set_rs_idx(llama_seq_id seq_id, uint32_t idx);

    // Find the live state cell index for seq_id in s_l (or -1 if absent).
    int32_t find_seq_cell(llama_seq_id seq_id) const {
        if (deferred_gdn_commit) {
            for (uint32_t i = 0; i < cells.size(); ++i) {
                if (cells[i].has_seq_id(seq_id)) {
                    return 0;
                }
            }
            return -1;
        }
        const uint32_t base = (seq_id >= 0 && (size_t) seq_id < rs_idx.size()) ? rs_idx[seq_id] * size : 0;
        for (uint32_t i = 0; i < cells.size(); ++i) {
            if (cells[i].has_seq_id(seq_id)) {
                return (int32_t) (base + i);
            }
        }
        return -1;
    }

    // computed before each graph build
    uint32_t n = 0;

    // first zero-ed state
    int32_t rs_z = -1;

    // TODO: optimize for recurrent state needs
    struct mem_cell {
        llama_pos pos  = -1;
        int32_t   src  = -1; // used to know where states should be copied from
        int32_t   src0 = -1; // like src, but only used when setting the inputs (allowing to copy once)
        uint32_t  rs0  = 0;  // rollback plane to read src0 from, staged together with src0
        int32_t   tail = -1;

        // number of valid rollback planes produced by the last graph for this
        // sequence: slot r is readable when r < n_snapshots.  1 means only the
        // current state (slot 0) is valid, so no rollback is possible.
        uint32_t  n_snapshots = 0;

        // true when snapshot planes 0..n_snapshots-1 are indexed by tree node id
        // (written by a single-sequence tree-verify graph) rather than linear rollback offset.
        bool      tree_snapshots = false;

        std::set<llama_seq_id> seq_id;

        bool has_seq_id(const llama_seq_id & id) const {
            return seq_id.find(id) != seq_id.end();
        }

        bool is_empty() const {
            return seq_id.empty();
        }

        bool is_same_seq(const mem_cell & other) const {
            return seq_id == other.seq_id;
        }
    };

    std::vector<mem_cell> cells;

    // Everything find_slot mutates. No tensor data or recurrent planes are
    // touched until the graph receives its inputs.
    struct slot_state {
        std::vector<mem_cell> cells;
        std::vector<uint32_t> rs_idx;
        uint32_t used, head, n;
        int32_t rs_z;
        bool pending;
        uint32_t total_tokens, commit_tokens;
    };
    slot_state save_slot_state() const;
    void restore_slot_state(slot_state && state);

    // per layer
    std::vector<ggml_tensor *> r_l;
    std::vector<ggml_tensor *> s_l;
    // optional FP16 rollback snapshot planes (1..n_rs_seq) when slot 0 stays FP32 in s_l
    std::vector<ggml_tensor *> s_snap_l;
    // optional deferred-commit replay tape tensors per GDN layer (allocated only when deferred_gdn_commit is active)
    std::vector<ggml_tensor *> s_tape_k_l;
    std::vector<ggml_tensor *> s_tape_v_l;
    std::vector<ggml_tensor *> s_tape_g_l;
    std::vector<ggml_tensor *> s_tape_b_l;
    // a second conv history that must stay replicated across devices, so it cannot share the r row
    std::vector<ggml_tensor *> p_l;

private:
    struct ubatch_tx_state {
        bool                  active = false;
        std::vector<mem_cell> cells;
        std::vector<uint32_t> rs_idx;
        uint32_t              head = 0;
        uint32_t              used = 0;
        uint32_t              n    = 0;
        int32_t               rs_z = -1;
        bool                  pending_gdn_commit        = false;
        uint32_t              pending_gdn_total_tokens  = 0;
        uint32_t              pending_gdn_commit_tokens = 0;
    } ubatch_tx;

    bool     state_read_rejected_without_mutation_ = false;
    bool     pending_gdn_commit        = false;
    uint32_t pending_gdn_total_tokens  = 0;
    uint32_t pending_gdn_commit_tokens = 0;
    //const llama_model & model;
    const llama_hparams & hparams;

    const uint32_t n_seq_max = 1;

    // ggml contexts for the RS cache along with the allocated backend buffers:
    struct ctx_buf_entry {
        ggml_backend_buffer_type_t buft = nullptr;
        ggml_context_ptr           ctx;
        ggml_backend_buffer_ptr    buf;
    };
    std::vector<ctx_buf_entry> ctxs_bufs;

    bool     evicted   = false;
    uint64_t buf_gen   = 0;
    uint64_t clear_gen = 0;

    size_t total_size() const;

    size_t size_r_bytes() const;
    size_t size_s_bytes() const;
    size_t size_p_bytes() const;

    void state_write_meta(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges, llama_seq_id seq_id = -1) const;
    void state_write_data(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges, llama_state_seq_flags flags = 0) const;

    bool state_read_meta(llama_io_read_i & io, uint32_t cell_count, llama_seq_id dest_seq_id = -1);
    bool state_read_data(llama_io_read_i & io, uint32_t cell_count, llama_state_seq_flags flags = 0);
};

class llama_memory_recurrent_context : public llama_memory_context_i {
public:
    // used for errors
    llama_memory_recurrent_context(llama_memory_status status);

    // used to create a full-cache or update context
    llama_memory_recurrent_context(
            llama_memory_recurrent * mem);

    // used to create a batch processing context from a batch
    llama_memory_recurrent_context(
            llama_memory_recurrent * mem,
            std::vector<llama_ubatch> ubatches);

    virtual ~llama_memory_recurrent_context();

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    llama_memory_status  get_status() const override;
    const llama_ubatch & get_ubatch() const override;

    //
    // llama_memory_recurrent_context specific API
    //

    uint32_t get_n_rs() const;
    uint32_t get_head() const;
    int32_t  get_rs_z() const;
    uint32_t get_size() const;

    ggml_tensor * get_r_l(int32_t il) const;
    ggml_tensor * get_s_l(int32_t il) const;
    ggml_tensor * get_s_snap_l(int32_t il) const;
    ggml_tensor * get_s_tape_k_l(int32_t il) const;
    ggml_tensor * get_s_tape_v_l(int32_t il) const;
    ggml_tensor * get_s_tape_g_l(int32_t il) const;
    ggml_tensor * get_s_tape_b_l(int32_t il) const;
    ggml_tensor * get_p_l(int32_t il) const;
    bool          is_deferred_gdn_commit() const;

    int32_t s_copy(int i) const;

private:
    const llama_memory_status status;

    llama_memory_recurrent * mem;

    size_t i_next = 0;

    std::vector<llama_ubatch> ubatches;

    //
    // data needed for building the compute graph for the current ubatch:
    // TODO: extract all the state like `head` and `n` here
    //

    const bool is_full = false;
};
