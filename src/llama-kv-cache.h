#pragma once

#include "llama-batch.h"
#include "llama-physical-frame.h"
#include "llama-graph.h"
#include "llama-kv-cells.h"
#include "llama-kv-config.h"
#include "llama-memory.h"
#include "llama-qwen4-kv-streamer.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

struct llama_cparams;
struct llama_hparams;
struct llama_model;
struct llama_context;

//
// llama_kv_cache
//

class llama_kv_cache : public llama_memory_i {
public:
    struct stream_copy_info {
        bool empty() const {
            assert(ssrc.size() == sdst.size());
            return ssrc.empty();
        }

        std::vector<uint32_t> ssrc;
        std::vector<uint32_t> sdst;
    };

    // for each ubatch, create a slot_info that contains information about where the ubatch should be inserted in the
    //   KV cells. for example, cell indices for each token, such that: token[i] -> goes to cells[idxs[i]]
    struct slot_info {
        // data for ggml_set_rows
        using idx_vec_t = std::vector<uint32_t>;

        // number of streams: ns = s1 - s0 + 1
        uint32_t s0;
        uint32_t s1;

        std::vector<llama_seq_id> strm; // [ns]
        std::vector<idx_vec_t>    idxs; // [ns]

        uint32_t head() const {
            GGML_ASSERT(idxs.size() == 1);
            GGML_ASSERT(!idxs[0].empty());

            return idxs[0][0];
        }

        void resize(size_t n) {
            strm.resize(n);
            idxs.resize(n);
        }

        size_t size() const {
            GGML_ASSERT(idxs.size() == strm.size());
            GGML_ASSERT(!idxs.empty());

            return idxs[0].size();
        }

        size_t n_stream() const {
            return strm.size();
        }

        bool empty() const {
            return idxs.empty();
        }

        void clear() {
            idxs.clear();
        }

        // check if indices are contiguous starting from head()
        bool is_contiguous() const {
            if (idxs.empty() || idxs[0].empty()) {
                return true;
            }
            if (idxs.size() > 1) {
                return false;
            }
            const uint32_t h = idxs[0][0];
            for (size_t i = 0; i < idxs[0].size(); ++i) {
                if (idxs[0][i] != h + i) {
                    return false;
                }
            }
            return true;
        }
    };

    using slot_info_vec_t = std::vector<slot_info>;

    // With no sliding window, find_slot() returns only empty cells. Keep the
    // small amount of metadata an append replaces, never the backing buffers.
    struct append_state {
        std::vector<uint32_t> heads;
        std::vector<uint32_t> tree_cells;
        llama_seq_id tree_seq_id;
        llama_pos    tree_anchor;
        uint32_t     reserved, allocated;
    };
    bool can_revert_append() const { return swa_type == LLAMA_SWA_TYPE_NONE; }
    append_state save_append_state() const;
    void revert_append(const slot_info & sinfo, append_state && before);
    void release_append_growth(uint32_t old_pages);

    // TODO: refactor the memory instances to not depend on `llama_model`
    //       instead pass all necessary info (e.g. hparams, dev layers, arch, etc.) directly
    //       likely through `struct llama_memory_params`
    llama_kv_cache(
            const llama_model & model,
            const llama_hparams & hparams,
                    ggml_type   type_k,
                    ggml_type   type_v,
                         bool   v_trans,
                         bool   offload,
                         bool   unified,
                     uint32_t   kv_size,
                     uint32_t   n_seq_max,
                     uint32_t   n_pad,
                     uint32_t   n_swa,
               llama_swa_type   swa_type,
        const layer_filter_cb & filter,
        const  layer_reuse_cb & reuse,
        // a model can hold more than one cache, so the tensor names have to stay unique
                 const char *   name_tag = "",
        llama_kv_paged_params   paged = {},
                         bool   allow_attn_rot = true,
                     uint32_t   n_swa_sink = 0);

    ~llama_kv_cache();

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    bool get_can_shift() const override;
    bool get_allow_pos_gap() const override { return n_swa_sink > 0; }

    void clear(bool data) override;

    size_t trim() override;
    bool   reserve(uint32_t min_cells) override;

    llama_moe_slot_runtime * physical_pool = nullptr;
    // Include transient slab growth for the next read when planning a graph.
    // total_size() remains a backend-only metric.
    uint32_t unified_staging_tokens(uint32_t live, uint32_t qsa_min, uint32_t n_kv) const;
    size_t unified_bytes(size_t * evictable_qsa = nullptr, uint32_t staging_tokens = 0) const;
    bool   reserve_unified_staging(uint32_t staging_tokens);
    size_t set_unified_qsa_limit(size_t available);
    bool   full_kv_fits_unified_window() const;
    void set_sync_cb(sync_cb_t cb) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    bool can_commit_tree(llama_seq_id seq_id, llama_pos anchor_pos, const int32_t * path_nodes, int32_t path_len) const;
    bool can_compact_tree() const;
    bool can_compact_tree(llama_seq_id seq_id, const int32_t * path_nodes, int32_t path_len) const;
    bool seq_commit_tree(llama_seq_id seq_id, llama_pos anchor_pos, const int32_t * path_nodes, int32_t path_len) override;
    bool seq_commit_tree_ex(llama_seq_id seq_id, llama_pos anchor_pos, const int32_t * path_nodes, int32_t path_len, bool allow_compact);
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

    // state write/load

    uint32_t state_seq_min_kv_cells(llama_seq_id seq_id) const override {
        if (seq_id < 0 || (size_t) seq_id >= seq_to_stream.size()) {
            return 0;
        }
        return v_cells[seq_to_stream[seq_id]].seq_cell_count(seq_id);
    }

    bool state_needs_shift(llama_seq_id seq_id, llama_state_seq_flags flags) const override;

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    //
    // llama_kv_cache specific API
    //

    uint32_t get_size()     const;
    uint32_t get_alloc_size() const;
    uint32_t get_n_stream() const;
    uint32_t get_used_cells_max_p1() const override;
    uint32_t get_n_kv_alloc() const override { return paged_enabled ? (n_pages_alloc * page_size) : get_size(); }
    size_t   get_storage_group_count() const { return storage_groups.size(); }
    const std::vector<uint32_t> & get_last_tree_cells() const { return last_tree_cells; }

    //
    // Active Flash KV Streaming (Tier 2 — 1-layer backend staging + 2-slot async 3:1 / QSA streamer)
    //
    bool   is_flash_streaming() const { return flash_streaming.load(std::memory_order_acquire); }
    bool   can_enable_flash_streaming() const;
    size_t estimate_flash_streaming_savings() const;
    size_t enable_flash_streaming(const std::string & backing_path);
    bool   disable_flash_streaming();
    struct stream_usage {
        size_t backend_saved = 0; // full FA allocation minus the single backend staging layer
        size_t host          = 0; // live staging and QSA payload, excluding unused LRU capacity
        size_t saved() const { return backend_saved > host ? backend_saved - host : 0; }
    };
    stream_usage flash_streaming_usage() const;
    size_t flash_streaming_saved_bytes() const { return flash_streaming_usage().saved(); }
    size_t flash_streaming_host_bytes() const { return flash_streaming_usage().host; }
    size_t flash_streaming_restore_peak_bytes() const; // owner thread only
    size_t flash_streaming_qsa_cache_bytes() const;
    size_t flash_streaming_qsa_cache_capacity_bytes() const;
    size_t flash_streaming_qsa_cache_default_bytes() const;
    size_t flash_streaming_qsa_cache_restore_bytes() const;
    uint32_t flash_streaming_staging_cap_tokens() const;
    size_t release_flash_qsa_cache();
    size_t restore_flash_qsa_cache(bool require_window = false);
    llama_qwen4_kv_streamer::stats flash_streaming_stats(stream_usage * usage = nullptr) const;

    bool has_layer_id(int32_t il) const { return map_layer_ids.find(il) != map_layer_ids.end(); }
    bool stream_is_b2_layer(int32_t il) const;
    bool stream_is_pre_done(int32_t il) const;
    bool stream_is_post_done(int32_t il) const;
    void stream_begin_ubatch(
            const slot_info & sinfo,
            uint32_t          n_live_before,
            const ggml_cgraph * gf,
            uint32_t          ubatch_n_tokens,
            bool              qsa_stream_topk,
            const llama_hparams & hp);
    bool stream_on_pre_attn(int32_t il);
    bool stream_on_qsa_topk(int32_t il, ggml_tensor * top_k);
    bool stream_on_post_attn(int32_t il);
    void stream_end_ubatch();
    bool stream_has_io_error() const { return stream_io_error; }

    bool     is_paged()        const;
    uint32_t get_page_size()   const;
    uint32_t get_n_pages_alloc() const;
    uint32_t get_n_pages_max() const;
    uint32_t get_n_pages_reserved() const { return n_pages_reserved; }
    uint64_t get_storage_gen() const;
    uint64_t get_stat_grow_count()        const { return stat_grow_count; }
    uint64_t get_stat_shrink_count()      const { return stat_shrink_count; }
    uint64_t get_stat_resize_copy_bytes() const { return stat_resize_copy_bytes; }
    uint64_t get_stat_resize_copy_cells() const { return stat_resize_copy_cells; }

    bool ensure_capacity_for_cells(uint32_t required_cells);
    bool ensure_capacity_for_restore(uint32_t cell_count);
    bool ensure_capacity_for_sinfo(const slot_info & sinfo);
    bool ensure_capacity_for_sinfos(const slot_info_vec_t & sinfos);

    // returns true if order-preserving page compaction keeps every stream's padded n_kv > max_pos
    bool can_compact_preserving_pos() const;

    // reclaim trailing empty pages without moving any live cells
    size_t reclaim_trailing_pages(uint32_t min_free_pages_to_shrink);

    bool get_has_shift() const;

    ggml_type type_k() const;
    ggml_type type_v() const;

    std::vector<uint32_t> get_layer_ids() const;
    ggml_tensor * get_k_storage(int32_t il) const;

    const llama_kv_cells & get_cells(llama_seq_id seq_id) const;

    // state_read, plus the cells the restored tokens were placed in
    // a cache that mirrors another one (the qwen4exp indexer) must not search for its own cells: two searches agree only by luck
    //   sinfos_out: if set, filled with the layout used; a stream with no cells leaves an empty entry
    //   sinfos_in : if set, the layout to use instead of searching. one entry per stream, cell count must match the blob
    void state_read_sinfo(
            llama_io_read_i & io,
               llama_seq_id   seq_id,
      llama_state_seq_flags   flags,
          slot_info_vec_t *   sinfos_out,
    const slot_info_vec_t *   sinfos_in);

    //
    // graph_build API
    //

    uint32_t get_n_kv(const slot_info & sinfo) const;

    // get views of the current state of the cache
    ggml_tensor * get_k(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const;
    ggml_tensor * get_v(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const;

    // read-only raw tensor & cell accessors for CLSM cross-model readers (e.g. DSpine2)
    ggml_tensor * get_k_raw(int32_t il) const;
    ggml_tensor * get_v_raw(int32_t il) const;
    bool          get_v_trans() const { return v_trans; }
    bool          get_attn_rot_k() const { return attn_rot_k; }
    bool          get_attn_rot_v() const { return attn_rot_v; }
    int32_t       get_attn_rot_k_n() const;
    int32_t       get_attn_rot_v_n() const;
    const float * get_attn_rot_hadamard(int64_t n_rot) const;
    uint32_t      get_kv_alloc_size() const { return get_alloc_size(); }
    uint64_t      get_edit_gen() const { return edit_gen; }
    // True iff any KV mutation since `since_gen` could have modified or removed cells
    // belonging to `seq_id` at positions <= `max_pos` (conservative on ring overflow).
    bool          has_edit_since(uint64_t since_gen, llama_seq_id seq_id, llama_pos max_pos) const {
        if (edit_gen == since_gen) {
            return false;
        }
        if (edit_gen < since_gen || (edit_gen - since_gen) > k_edit_ring_size) {
            return true;
        }
        for (uint64_t g = since_gen + 1; g <= edit_gen; ++g) {
            const auto & ev = edit_ring[(size_t) (g % k_edit_ring_size)];
            if (ev.gen != g) {
                return true;
            }
            if ((ev.seq_id < 0 || ev.seq_id == seq_id) && ev.p0 <= max_pos) {
                return true;
            }
        }
        return false;
    }
    uint32_t      get_seq_stream(llama_seq_id seq_id) const {
        return (seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()) ? seq_to_stream[seq_id] : 0u;
    }
    void          get_seq_cells(llama_seq_id seq_id, std::vector<int32_t> & out_cells) const;

    // store k_cur and v_cur in the cache based on the provided head location
    ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il, const slot_info & sinfo) const;
    ggml_tensor * cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il, const slot_info & sinfo) const;

    //
    // preparation API
    //

    // find places for the provided ubatches in the cache, returns the slot infos
    // return empty vector on failure
    slot_info_vec_t prepare(const std::vector<llama_ubatch> & ubatches);

    bool update(llama_context * lctx, bool do_shift);

    // find a slot of kv cells that can hold the ubatch
    // if cont == true, then the slot must be continuous
    // return empty slot_info on failure
    slot_info find_slot(const llama_ubatch & ubatch, bool cont) const;

    // emplace the ubatch context into slot: [sinfo.idxs[0...ubatch.n_tokens - 1]]
    void apply_ubatch(const slot_info & sinfo, const llama_ubatch & ubatch);

    //
    // input API
    //

    ggml_tensor * build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;
    ggml_tensor * build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;

    ggml_tensor * build_input_k_rot(ggml_context * ctx) const;
    ggml_tensor * build_input_v_rot(ggml_context * ctx) const;

    void set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const;
    void set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const;

    void set_input_k_shift(ggml_tensor * dst) const;

    void set_input_kq_mask   (ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn) const;
    void set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const;

    void set_input_k_rot(ggml_tensor * dst) const;
    void set_input_v_rot(ggml_tensor * dst) const;

    // true if llama_kv_cell_ext holds information that has to survive a state save/restore
    bool has_cell_ext() const;

    // for every token of the ubatch, the ids of the n tokens that precede it in its sequence
    // example for M-RoPE image case: tokens A B X X X C, where X is a 3-token image at pos 2 spanning positions 2..4:
    //   tok: A B X X X C
    //   pos: 0 1 2 2 2 5
    //   prev, n=2: A -> [NULL, NULL], B -> [NULL, A], 3rd X -> [X, X], C -> [X, X]
    // note: used by n-gram input embeddings
    void get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const;

private:
    const llama_model & model;
    const llama_hparams & hparams;
    llama_kv_runtime_config kv_cfg;

    struct kv_layer {
        // layer index in the model
        // note: can be different from the layer index in the KV cache
        uint32_t il;
        uint32_t n_embd_k_gqa = 0;
        uint32_t n_embd_v_gqa = 0;
        bool     has_k        = true;
        bool     has_v        = true;

        ggml_backend_buffer_type_t buft = nullptr;

        ggml_tensor * k;
        ggml_tensor * v;

        std::vector<ggml_tensor *> k_stream;
        std::vector<ggml_tensor *> v_stream;
    };

    struct kv_storage_group {
        ggml_backend_buffer_type_t buft = nullptr;
        std::vector<uint32_t>      layer_indices; // indices into `layers`
        ggml_context_ptr           ctx;
        llama_physical::storage    buf;
    };

    ggml_type type_k_cfg = GGML_TYPE_F16;
    ggml_type type_v_cfg = GGML_TYPE_F16;

    std::string name_tag_str;

    bool v_trans = true;  // the value tensor is transposed

    // on-demand paged KV cache state
    bool     paged_enabled = false;
    uint32_t kv_size_max   = 0; // logical capacity per stream (= v_cells[s].size())
    uint32_t kv_size_alloc = 0; // physically allocated capacity per stream (= k->ne[1])
    uint32_t page_size     = 0; // tokens per physical page (multiple of max(n_pad, 256))
    uint32_t n_pages_max      = 0;
    uint32_t n_pages_min      = 1;
    uint32_t n_pages_alloc    = 0;
    uint32_t n_pages_reserved = 0;
    uint64_t storage_gen      = 0;

    uint64_t stat_grow_count        = 0;
    uint64_t stat_shrink_count      = 0;
    uint64_t stat_compact_pages     = 0;
    uint64_t stat_resize_copy_bytes = 0;
    uint64_t stat_resize_copy_cells = 0;
    uint32_t stat_peak_pages        = 0;

    // true while prepare() is dry-running apply_ubatch(); prevents physical buffer mutation
    bool in_prepare = false;

    // physical cell indices of the most recent single-sequence tree-verify ubatch
    std::vector<uint32_t> last_tree_cells;
    llama_seq_id          last_tree_seq_id = -1;
    llama_pos             last_tree_anchor = -1;

    // backend synchronization callback invoked before physical KV buffers are modified/freed
    sync_cb_t sync_cb;

    const uint32_t n_seq_max = 1;
    const uint32_t n_stream  = 1;

    // required padding
    const uint32_t n_pad = 1;

    // SWA
    const uint32_t n_swa      = 0;
    const uint32_t n_swa_sink = 0;

    // env: LLAMA_ATTN_ROT_DISABLE
    bool attn_rot_k = false;
    bool attn_rot_v = false;

    // if all layers participating in the cache have constant head size, the value is stored here
    // otherwise the value is -1
    int32_t n_embd_head_k_all = 0;
    int32_t n_embd_head_v_all = 0;

    // pre-computed hadamard martrices
    std::unordered_map<int64_t, std::vector<float>> attn_rot_hadamard;

    // env: LLAMA_KV_CACHE_DEBUG
    int debug = 0;

    // this is the SWA type of the cache - not to be confused with the model SWA type
    const llama_swa_type swa_type = LLAMA_SWA_TYPE_NONE;

    // ggml contexts for the KV cache along with the allocated backend buffers (legacy non-paged mode):
    struct ctx_buf_entry {
        ggml_backend_buffer_type_t buft = nullptr;
        ggml_context_ptr           ctx;
        ggml_backend_buffer_ptr    buf;
    };
    std::vector<ctx_buf_entry> ctxs_bufs;

    bool     evicted   = false;
    uint64_t buf_gen   = 0;
    uint64_t clear_gen = 0;

    struct kv_edit_event {
        uint64_t     gen    = 0;
        llama_seq_id seq_id = -1; // -1 = all sequences
        llama_pos    p0     = 0;  // lowest affected position
    };
    static constexpr size_t                     k_edit_ring_size = 64;
    uint64_t                                    edit_gen         = 0;
    std::array<kv_edit_event, k_edit_ring_size> edit_ring        = {};

    void record_edit(llama_seq_id seq_id, llama_pos p0) {
        const uint64_t g = ++edit_gen;
        edit_ring[(size_t) (g % k_edit_ring_size)] = { g, seq_id, std::max<llama_pos>(0, p0) };
    }

    // Active Flash KV Streaming state (1 shared backend staging layer split into K + V buffers
    // so each stays <= 544 MiB at 1M Q8_0 below Hexagon's 1 GiB static mbuf ceiling,
    // plus 2-slot async disk streamer)
    mutable std::mutex                       flash_streamer_mu;
    std::atomic<bool>                        flash_streaming{ false };
    std::unique_ptr<llama_qwen4_kv_streamer> flash_streamer;
    std::string                              flash_backing_path;
    ggml_backend_buffer_type_t               stream_buft        = nullptr;
    ggml_context_ptr                         stream_ctx_k;
    ggml_backend_buffer_ptr                  stream_buf_k;
    ggml_context_ptr                         stream_ctx_v;
    ggml_backend_buffer_ptr                  stream_buf_v;
    ggml_tensor *                            stream_k           = nullptr;
    ggml_tensor *                            stream_v           = nullptr;
    ggml_tensor *                            stream_k_view      = nullptr;
    ggml_tensor *                            stream_v_view      = nullptr;
    uint32_t                                 stream_k_row_bytes = 0;
    uint32_t                                 stream_v_row_bytes = 0;
    size_t                                   qsa_cache_default_bytes     = 0;
    static constexpr uint32_t                kMaxQsaGatherTokens         = 16384u;
    size_t                                   qsa_window_limit_bytes      = SIZE_MAX;
    bool                                     qsa_cache_env_disabled      = false;
    bool                                     qsa_cache_pressure_released = false;
    size_t                                   stream_backend_saved = 0; // guarded by flash_streamer_mu
    llama_qwen4_kv_streamer::stats           accum_stream_stats{};

    // Saved original non-paged layer tensor pointers for clean disable_flash_streaming()
    struct saved_layer_ptrs {
        ggml_tensor * k = nullptr;
        ggml_tensor * v = nullptr;
        std::vector<ggml_tensor *> k_stream;
        std::vector<ggml_tensor *> v_stream;
    };
    std::vector<saved_layer_ptrs>            stream_orig_layers;

    // Per-ubatch transient state while streaming executes inside ggml_backend_sched
    struct stream_cell_run {
        uint32_t pos = 0;
        uint32_t len = 0;
    };
    uint32_t                     stream_active_n_live_before   = 0;
    uint32_t                     stream_active_ubatch_n_tokens = 0;
    std::vector<stream_cell_run> stream_active_written_runs;
    std::vector<uint32_t>        stream_active_written_set;
    std::vector<bool>            stream_active_b2_layers;
    std::vector<bool>            stream_active_pre_done;
    std::vector<bool>            stream_active_post_done;
    std::vector<int32_t>         stream_active_b1_next;
    std::vector<uint8_t>         stream_wb_k;
    std::vector<uint8_t>         stream_wb_v;
    std::vector<int32_t>         stream_topk_buf;
    std::vector<uint64_t>        stream_hist_bitset;
    bool                         stream_io_error = false;

    size_t stream_backend_bytes() const;
    size_t compute_default_qsa_cache_bytes(uint32_t k_row, uint32_t v_row, uint32_t block_tokens) const;
    bool allocate_stream_staging(
            uint32_t                   alloc_cells,
            ggml_backend_buffer_type_t buft,
            ggml_context_ptr         & out_ctx_k,
            ggml_backend_buffer_ptr  & out_buf_k,
            ggml_context_ptr         & out_ctx_v,
            ggml_backend_buffer_ptr  & out_buf_v,
            ggml_tensor             *& out_k,
            ggml_tensor             *& out_v,
            ggml_tensor             *& out_k_view,
            ggml_tensor             *& out_v_view) const;
    void teardown_flash_streamer_files();

    // per-buft layer groups for on-demand paged KV storage (low peak RAM during resize + bounded rpcmem FD count):
    std::vector<kv_storage_group> storage_groups;

    // the current index from where we start searching for a free slot in the ring buffer of KV cells (see find_slot())
    // note: this is not part of the KV state and it's only used to speed-up the find_slot() method
    std::vector<uint32_t> v_heads;

    std::vector<llama_kv_cells> v_cells;

    // maps from a sequence id to a stream id
    std::vector<uint32_t> seq_to_stream;

    // Pending copies must complete before decode or a single-sequence restore.
    stream_copy_info sc_info;
    void apply_stream_copies();

    std::vector<kv_layer> layers;

    // model layer id -> KV cache layer id
    std::unordered_map<int32_t, int32_t> map_layer_ids;

    size_t total_size() const;

    size_t size_k_bytes() const;
    size_t size_v_bytes() const;

    bool   seq_rm_cells(llama_seq_id seq_id, llama_pos p0, llama_pos p1, bool allow_reclaim);

    bool   resize_storage(uint32_t new_n_pages, uint32_t skip_zero_cells = 0);
    bool   resize_storage_group(kv_storage_group & group, uint32_t old_alloc_cells, uint32_t new_alloc_cells, uint32_t copy_cells, uint32_t skip_zero_cells, std::vector<uint8_t> & staging, uint64_t * out_copy_bytes = nullptr);
    bool   rollback_storage_group(kv_storage_group & group, uint32_t cur_alloc_cells, uint32_t target_alloc_cells, uint32_t copy_cells, std::vector<uint8_t> & staging);
    size_t compact_pages();

    ggml_tensor * build_rope_shift(
            const llama_cparams & cparams,
                   ggml_context * ctx,
                    ggml_tensor * cur,
                    ggml_tensor * shift,
                    ggml_tensor * rot,
                    ggml_tensor * factors,
                          float   freq_base,
                          float   freq_scale,
                       uint32_t   il) const;

    ggml_cgraph * build_graph_shift(
               llm_graph_result * res,
                  llama_context * lctx) const;

    struct cell_ranges_t {
        uint32_t strm;

        std::vector<std::pair<uint32_t, uint32_t>> data; // ranges, from inclusive, to exclusive
    };

    void state_write_meta(llama_io_write_i & io, const cell_ranges_t & cr, llama_seq_id seq_id = -1) const;
    void state_write_data(llama_io_write_i & io, const cell_ranges_t & cr, bool count_after_shift) const;

    // sinfo_in, when set, replaces the find_slot call: the cells are given by the caller
    bool state_read_meta(llama_io_read_i & io, uint32_t strm, uint32_t cell_count,       slot_info & sinfo, llama_seq_id dest_seq_id = -1, const slot_info * sinfo_in = nullptr);
    bool state_read_data(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, const slot_info & sinfo);
};

class llama_kv_cache_context : public llama_memory_context_i {
public:
    // some shorthands
    using slot_info_vec_t  = llama_kv_cache::slot_info_vec_t;

    // used for errors
    llama_kv_cache_context(llama_memory_status status);

    // used to create a full-cache context
    llama_kv_cache_context(
            llama_kv_cache * kv);

    // used to create an update context
    llama_kv_cache_context(
            llama_kv_cache * kv,
            llama_context * lctx,
            bool do_shift,
            bool has_copy);

    // used to create a batch processing context from a batch
    llama_kv_cache_context(
            llama_kv_cache * kv,
            slot_info_vec_t sinfos,
            std::vector<llama_ubatch> ubatches);

    virtual ~llama_kv_cache_context();

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    llama_memory_status  get_status() const override;
    const llama_ubatch & get_ubatch() const override;
    uint64_t             get_storage_gen() const override;

    //
    // llama_kv_cache_context specific API
    //

    uint32_t get_n_kv() const;
    void limit_n_kv(uint32_t limit) { if (limit < get_n_kv()) n_kv = (int32_t) limit; }
    llama_kv_cache * get_kv() const { return kv; }
    const llama_kv_cache::slot_info & get_current_sinfo() const { return sinfos[i_cur]; }
    void get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const {
        kv->get_prev_tokens(ubatch, n, res);
    }

    ggml_type type_k() const;
    ggml_type type_v() const;

    // get views of the current state of the cache
    ggml_tensor * get_k(ggml_context * ctx, int32_t il) const;
    ggml_tensor * get_v(ggml_context * ctx, int32_t il) const;

    // store k_cur and v_cur in the cache based on the provided head location
    // note: the heads in k_cur and v_cur should be laid out contiguously in memory
    //   - k_cur  [n_embd_head_k, n_head_k, n_tokens]
    //   - k_idxs [n_tokens]
    //   - v_cur  [n_embd_head_v, n_head_v, n_tokens]
    //   - v_idxs [n_tokens] or [n_tokens*n_embd_v_gqa] depending if V cache is transposed
    ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il) const;
    ggml_tensor * cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il) const;

    // create destination indices for each head of the current batch for where it would be written in the KV cache
    // the indices address the global KV cache (not per stream) - this is not relevant for the user of this API, but
    //   helps understand the implementation logic of cpy_k and cpy_v
    ggml_tensor * build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;
    ggml_tensor * build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;

    ggml_tensor * build_input_k_rot(ggml_context * ctx) const;
    ggml_tensor * build_input_v_rot(ggml_context * ctx) const;

    void set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const;
    void set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const;

    void set_input_k_shift   (ggml_tensor * dst) const;
    void set_input_kq_mask   (ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn) const;
    void set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const;

    void set_input_k_rot(ggml_tensor * dst) const;
    void set_input_v_rot(ggml_tensor * dst) const;

private:
    llama_memory_status status;

    llama_kv_cache * kv;
    llama_context * lctx;

    //
    // update context
    //

    bool do_shift = false;

    //
    // batch processing context
    //

    // the index of the cur ubatch to process
    size_t i_cur = 0;

    slot_info_vec_t sinfos;

    std::vector<llama_ubatch> ubatches;

    //
    // data needed for building the compute graph for the current ubatch:
    //

    // a heuristic, to avoid attending the full cache if it is not yet utilized
    // as the cache gets filled, the benefit from this heuristic disappears
    int32_t n_kv;
};
