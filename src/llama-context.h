#pragma once

#include "llama.h"
#include "llama-ext.h"
#include "llama-cparams.h"
#include "llama-context-config.h"
#include "llama-model-config.h"
#include "llama-decode-progress.h"
#include "llama-graph.h"
#include "llama-memory.h"
#include "llama-adapter.h"
#include "llama-impl.h"
#include "llama-moe-step.h"
#include "llama-kv-block-index.h"
#include "llama-qwen4-kv-streamer.h"

#include "ggml-cpp.h"
#include "ggml-opt.h"

#include <atomic>
#include <condition_variable>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

struct llama_model;
class llama_moe_slot_runtime;
class llama_batch_allocr;

class llama_io_read_i;
class llama_io_write_i;

// Mutable per-decode state of the DFlash draft-pool (A4) arm. Owned by the draft context so that
// two contexts cannot observe or terminate each other's arm, and so that the graph builder never
// reads process-global mutable state.
struct llama_dflash_a4_state {
    bool    armed       = false;
    bool    decode_active = false; // set for the single draft decode that owns this A4 block
    bool    pool_mode   = false;
    int32_t n_pool      = 0;
    int32_t head_k      = 0;
    int32_t aux_rows    = 0;
    int32_t block_rows  = 0;
    int32_t anchor      = -1;
    llama_seq_id seq_id = -1;

    std::vector<int32_t> ids_first;  // [n_pool] vocab rows of the first-candidate pool
    std::vector<int32_t> ids_shared; // [n_pool] vocab rows of the shared 2nd/3rd pool
};

// Mutable per-step state of DSpine2 draft execution, owned by the draft context.
struct llama_dspine_step_state {
    bool         active        = false;
    int32_t      n_seq         = 1;
    bool         valid_prev    = false;
    int32_t      anc_tok       = 0;
    int32_t      anc_pos       = 0;
    llama_seq_id seq_id        = 0;
    int32_t      tail_steps    = 7;
    int32_t      pass1_topk    = 1024;
    bool         no_bridge     = false;
    bool         use_selector  = false;
    bool         use_minitail  = false;
    int32_t      sel_topk      = 16;
    bool         use_host_embd = false;
    bool         use_ext_clsm  = false;
    bool         capture_debug = false;
    int32_t      n_prop_active = 0;
    int32_t      qsa_n_kv      = 0;
    int32_t      qsa_n_kv_cap  = 0;
    bool         has_gdn_state = false;
    bool         gdn_from_snap = false;
    int32_t      gdn_cell      = -1;
    int32_t      qsa_fa_mode   = 1;
    int32_t      qsa_rot_k_n   = 0;
    int32_t      qsa_rot_v_n   = 0;
    uint64_t     tgt_kv_gen      = 0;
    uint64_t     tgt_recr_gen    = 0;
    uint32_t     tgt_kv_alloc    = 0;
    uint32_t     tgt_kv_n_stream = 0;

    // Persistent QSA Hadamard rotation matrices staged once on draft layer-0 backend
    // (0 bytes when target KV cache has attn_rot_k == false && attn_rot_v == false)
    ggml_context_ptr             qsa_rot_ctx;
    ggml_backend_buffer_ptr      qsa_rot_buf;
    ggml_tensor *                t_qsa_rot_k        = nullptr; // F32 [nrot_k, nrot_k]
    ggml_tensor *                t_qsa_rot_v        = nullptr; // F32 [nrot_v, nrot_v]
    int32_t                      qsa_rot_cached_k_n = 0;
    int32_t                      qsa_rot_cached_v_n = 0;
    const class llama_kv_cache * qsa_rot_tgt_kv     = nullptr;

    // Persistent QSP-Bridge core tables materialized once on draft weight backend (zero per-step gather/transpose)
    ggml_context_ptr        core_ctx;
    ggml_backend_buffer_ptr core_buf;
    ggml_tensor *           t_lm_core      = nullptr; // [n_embd, core_k]
    ggml_tensor *           t_emb_core_t   = nullptr; // [core_k, n_embd]
    const llama_model *     core_tgt_model = nullptr;
    ggml_type               core_type      = GGML_TYPE_COUNT;

    // Cached environment-variable knobs (parsed once per draft context via llama_dspine_env_config)
    using env_config = llama_dspine_env_config;
    env_config env_cfg;

    bool flash_stream_warned = false;

    // Optional device-resident mirror of target token_embd (flat, un-tiled) when draft runs on an
    // accelerator backend (e.g. Hexagon HTP) while target token_embd resides on CPU host RAM.
    // Eliminates CPU<->HTP graph splits on every bridge/tail embedding lookup.
    ggml_context_ptr        emb_ctx;
    ggml_backend_buffer_ptr emb_buf;
    ggml_tensor *           t_tok_embd_dev = nullptr;
    const llama_model *     emb_tgt_model  = nullptr;

    std::vector<float> anc_embd_host; // [n_embd] host-dequantized anchor embedding (zero-ION path)
    std::vector<float> layer_fusion_probs_host; // [6 * n_layer] precomputed softmax(layer_fusion_weights)
    bool               layer_fusion_probs_loaded = false;
    std::vector<float> h_prev;        // [n_embd]
    std::vector<float> aux_prev;      // [n_embd * 5]
    std::vector<float> gdn_bnd_34;    // [n_embd * 3]
    std::vector<float> gdn_bnd_38;    // [n_embd * 3]
    int32_t            gdn_bnd_valid[3] = { 0, 0, 0 };

    std::array<std::vector<int32_t>, 5> qsa_sel_slots;
    std::array<const float *, 5>        qsa_k_ext = {};
    std::array<const float *, 5>        qsa_v_ext = {};
    std::array<const float *, 2>        gdn_s_ext = {};

    // Host shortlist cache (used when shortlist_ids resides on a non-host buffer)
    std::vector<int32_t> shortlist_host;
    bool                 shortlist_host_loaded = false;

    // Host Markov selector scratch buffers (zero per-step heap allocations)
    std::vector<int32_t> sel_cand;
    std::vector<float>   sel_unary;
    std::vector<float>   sel_gate;
    std::vector<float>   sel_prev_buf;
    std::vector<float>   sel_next_buf;
    std::vector<float>   sel_cond_buf;
    std::vector<float>   sel_prefix_state_buf;
    std::vector<float>   sel_decay_buf;
    std::vector<float>   sel_one_m_decay_buf;
    const ggml_tensor *  sel_decay_cached_tensor = nullptr;
    std::vector<float>   sel_scores_buf;
    std::vector<int32_t> sel_cands_buf;
    int64_t              sel_walk_calls = 0;
    int64_t              sel_walk_us    = 0;
    int64_t              step_calls     = 0;
    int64_t              step_us        = 0;

    // Block-Mean & Quest Key Proxy Sparse Selector state (LLAMA_DSPINE_FALLBACK_MODE=2..5, 0 bytes when unused)
    struct block_mean_proxy_state {
        struct layer_q_cache {
            const llama_model * tgt_model          = nullptr;
            int32_t             tgt_lid            = -1;
            int32_t             aux_tap_idx        = -1;
            int32_t             n_embd             = 0;
            int32_t             n_head             = 0;
            int32_t             n_head_kv          = 0;
            int32_t             n_hd               = 0;
            int32_t             n_rot              = 0;
            float               eps                = 1e-6f;
            float               freq_base          = 5000000.0f;
            bool                rope_neox          = true;
            bool                has_q_norm         = false;
            bool                valid              = false;
            ggml_type           wq_type            = GGML_TYPE_COUNT;
            size_t              wq_row_bytes       = 0;
            std::vector<float>  attn_norm;
            std::vector<float>  q_norm;
            std::vector<float>  inv_freq; // [n_rot / 2] precomputed RoPE inverse frequencies
            std::vector<uint8_t> wq_raw;  // [n_head * n_hd, wq_row_bytes] row-major quantized W_q (native or Q8_0)
            std::vector<float>  wq;       // fallback row-major F32 when CPU vec_dot is unavailable
        };
        struct layer_k_cache {
            const llama_kv_cache * tgt_kv          = nullptr;
            ggml_type              k_type          = GGML_TYPE_COUNT;
            llama_seq_id           seq_id            = -1;
            uint64_t               kv_gen            = 0;
            uint64_t               clear_gen         = 0;
            uint64_t               edit_gen          = 0;
            llama_pos              cached_mid_hi_pos = -1;
            int32_t                tgt_lid           = -1;
            int32_t                stream_off      = 0;
            int32_t                last_anc_pos    = -1;
            int32_t                cached_n_cells  = 0;
            int32_t                cached_n_sink   = 0;
            int32_t                cached_w_loc    = 0;
            int32_t                sink_cell0      = -1;
            int32_t                sink_cell_last  = -1;
            int32_t                n_k_dim         = 0;
            int32_t                n_full_blocks   = 0;
            std::vector<float>     sink_mean;
            std::vector<float>     blk_means; // [n_full_blocks * n_k_dim]
            std::vector<int32_t>   blk_cell0; // [n_full_blocks]
        };
        std::array<layer_q_cache, 5>        q_cache;
        std::array<layer_k_cache, 5>        k_cache;
        std::array<llama_kv_block_index, 5> quest_index;
        std::vector<uint8_t>         raw_k_buf;
        std::vector<float>           deq_k_buf;
        std::vector<float>           x_norm_buf;
        std::vector<uint8_t>         x_q_buf;
        std::vector<float>           q_vec_buf;
        std::vector<float>           cos_r_buf;
        std::vector<float>           sin_r_buf;
        std::vector<float>           loc_mean_buf;
        std::vector<float>           tail_mean_buf;
        std::vector<float>           block_scores_buf;
        std::vector<float>           head_scores_buf; // [n_head * n_blocks] for lock-free parallel scoring
        std::vector<int32_t>         order_buf;
        std::vector<std::pair<int32_t, int32_t>> chosen_buf; // (block_idx, n_cells_to_take)
        int64_t                      prof_calls      = 0;
        int64_t                      prof_dma_us     = 0;
        int64_t                      prof_q_us       = 0;
        int64_t                      prof_sc_us      = 0;
        int64_t                      prof_tot_us     = 0;
        size_t                       last_dma_calls  = 0;
        size_t                       last_dma_bytes  = 0;
    } bm_proxy;

    // Host MiniTail-GRU + lm_head reranker scratch buffers (zero per-step heap allocations)
    std::vector<float>   mt_h_raw;          // [n_embd * n_prop]
    std::vector<float>   mt_h_proj_all;     // [d_mt * n_prop]
    std::vector<float>   mt_emb_buf;        // [n_embd]
    std::vector<uint8_t> mt_emb_raw_buf;    // fallback row bytes for non-host tok_embd
    std::vector<float>   mt_emb_proj_buf;   // [d_mt]
    std::vector<float>   mt_x_buf;          // [d_mt]
    std::vector<float>   mt_gru_h;          // [d_mt]
    std::vector<float>   mt_gru_ih;         // [3 * d_mt]
    std::vector<float>   mt_gru_hh;         // [3 * d_mt]
    std::vector<float>   mt_h_norm;         // [d_mt]
    std::vector<float>   mt_u_buf;          // [n_embd]
    std::vector<uint8_t> mt_q_buf;          // quantized input vector scratch (batch or single)
    std::vector<uint8_t> mt_lm_row_buf;     // fallback row bytes for non-host / tiled lm_head
    std::vector<float>   mt_lm_f32_buf;     // fallback dequantized lm_head row
    std::vector<int32_t> mt_local_cands_buf;// [top_k] local row indices into lm_head_p1
    std::vector<const uint8_t *> mt_lm_row_ptrs; // [top_k] resolved raw quantized row pointers for slot rerank
    int64_t              mt_walk_calls  = 0;
    int64_t              mt_walk_us     = 0;
    int64_t              mt_lm_get_us   = 0;
    int64_t              mt_lm_dot_us   = 0;

    // Bounded host raw-row cache for non-host (e.g. HTP0 tiled) lm_head candidate rows.
    // Stores exact raw quantized row bytes (zero double-quantization loss, zero extra HTP ION).
    // Two-tier layout when shortlist is active:
    //   [0 .. n_prefix)                 : direct-indexed hot prefix (top frequency-sorted shortlist rows)
    //   [n_prefix .. n_prefix+2*n_sets) : 2-way set-associative cache for tail / prompt-specific rows
    // When no shortlist is active, all slots form a 2-way set-associative cache.
    struct mt_lm_cache_state {
        const ggml_tensor         * tensor        = nullptr;
        const ggml_backend_buffer * buffer        = nullptr;
        const void                * data          = nullptr;
        const void                * extra         = nullptr;
        ggml_type                   type          = GGML_TYPE_COUNT;
        int64_t               ne0           = 0;
        int64_t               ne1           = 0;
        bool                  has_shortlist = false;
        size_t                row_bytes     = 0;
        size_t                row_stride    = 0; // 64B-aligned stride per cached row (zero false sharing)
        int32_t               n_prefix      = 0;
        int32_t               n_sets        = 0; // power of 2 (0 if fully covered by prefix)
        std::vector<int32_t>  tags;              // size = n_prefix + 2 * n_sets (-1 = empty)
        std::vector<uint8_t>  set_lru;           // size = n_sets (0 or 1: next way to evict)
        std::vector<uint8_t>  rows;              // size = tags.size() * row_stride
        std::vector<int32_t>  step_miss_ids;     // deduplicated miss local_ids for current step
        std::vector<int32_t>  step_miss_slots;   // disjoint target cache slots for current step
        std::vector<uint32_t> slot_epoch;        // per-slot pin epoch for current step
        uint32_t              cur_epoch     = 0;
        int64_t               hits          = 0;
        int64_t               misses        = 0;
    } mt_lm_cache;

    // Lightweight persistent work-stealing micro-pool for MiniTail-GRU matvecs: wakes workers
    // once per 7-slot walk, steals 64-row chunks lock-free with a non-blocking entry gate
    // (zero convoy if a worker is preempted or still waking from cv), and sleeps immediately on exit.
    struct mt_pool_state {
        std::mutex                  mtx;
        std::condition_variable     cv;
        std::vector<std::thread>    workers;
        std::atomic<bool>           stop        { false };
        std::atomic<bool>           in_walk     { false };
        std::atomic<uint64_t>       gen         { 0 };
        std::atomic<uint32_t>       gate_state  { 0 }; // bit 0 = open, bits 1..31 = active_workers
        std::atomic<int32_t>        next_row    { 0 };
        int32_t                     n_workers   = 0;
        int32_t                     n_items     = 0;
        int32_t                     chunk_rows  = 64;
        void                     (* task_fn)(void *, int32_t, int32_t) = nullptr;
        void                      * task_ctx    = nullptr;

        ~mt_pool_state() {
            {
                std::lock_guard<std::mutex> lock(mtx);
                stop.store(true, std::memory_order_release);
                in_walk.store(false, std::memory_order_release);
            }
            cv.notify_all();
            for (auto & th : workers) {
                if (th.joinable()) {
                    th.join();
                }
            }
        }
    };
    std::unique_ptr<mt_pool_state> mt_pool;

    std::vector<int32_t> out_tokens;
    std::vector<float>   out_probs;
    std::vector<float>   debug_h_raw;
    std::vector<float>   debug_p1_logits;

    // Batched multi-sequence staging state (only populated when n_seq > 1; zero footprint for n_seq == 1)
    struct batch_seq_entry {
        bool          valid_prev       = false;
        int32_t       anc_tok          = 0;
        int32_t       anc_pos          = 0;
        llama_seq_id  seq_id           = 0;
        int32_t       qsa_n_kv         = 0;
        int32_t       kv_stream_off    = 0;
        bool          has_gdn_state    = false;
        int32_t       gdn_cell         = -1;
        int32_t       gdn_bnd_valid[3] = { 0, 0, 0 };
        const float * h_prev           = nullptr;
        const float * aux_prev         = nullptr;
        const float * gdn_bnd_34       = nullptr;
        const float * gdn_bnd_38       = nullptr;
        std::array<std::vector<int32_t>, 5> qsa_sel_slots;
    };
    std::vector<batch_seq_entry> batch_seqs;
    std::vector<float>           batch_anc_embd_host; // [n_seq * n_embd]
    std::vector<float>           batch_anc_rms_host;  // [n_seq]
};

// "memory" as in abstract memory for the context
struct llama_memory_i;
struct llama_memory_context_i;

// stores copy of the memory in device buffer. used for fast state save/load
struct llama_memory_buffer {
    int n_tensors = 0;
    size_t total_size = 0;

    ggml_backend_buffer_ptr buf;

    ggml_context_ptr ctx;

    std::vector<ggml_tensor *> org;
    std::vector<ggml_tensor *> cpy;
};

using llama_memory_buffers = std::map<ggml_backend_buffer_type_t, llama_memory_buffer>;

class llama_memory_recurrent;

struct llama_context {
    // init scheduler and compute buffers, reserve worst-case graphs
    llama_context(
            const llama_model & model,
                  llama_context_params params);

    ~llama_context();

    // reserve a new backend scheduler (if needed)
    // for example, when:
    //   - changing loras
    //   - changing samplers
    //   - changing attention type
    //   - etc.
    void sched_reserve();

    void synchronize();

    // Drain pending backend work (main scheduler, deferred GDN commit scheduler,
    // and MoE step ledger) without flushing perf accounting counters. Use for
    // internal mid-decode/mid-encode barriers after t_compute_start_us and
    // n_queued_tokens have been armed for the in-flight batch.
    bool sync_backends_no_perf();

    const llama_model   & get_model()   const;
    const llama_cparams & get_cparams() const;

    ggml_backend_sched_t get_sched() const;

    bool is_deferred_gdn_commit() const;
    [[nodiscard]] bool flush_pending_gdn_commit(bool sync_after = false);
    void reset_gdn_commit_cache();

    uint32_t n_ctx()     const;
    uint32_t n_ctx_seq() const;
    uint32_t n_batch()   const;
    uint32_t n_ubatch()  const;
    uint32_t effective_ubatch_for_n_kv(uint32_t n_kv) const;
    uint32_t n_seq_max() const;

    uint32_t n_threads()       const;
    uint32_t n_threads_batch() const;

    llama_memory_t get_memory() const;

    // return true if the memory was updated
    bool memory_update(bool optimize);

    enum llama_pooling_type pooling_type() const;

    float * get_logits();
    float * get_logits_ith(int32_t i);

    float * get_embeddings();
    float * get_embeddings_ith(int32_t i);
    float * get_embeddings_seq(llama_seq_id seq_id);

    float * get_embeddings_pre_norm();
    float * get_embeddings_pre_norm_ith(int32_t i);
    bool    pre_norm_valid() const { return embd_pre_norm_valid; }

    float * get_embeddings_layer_inp(uint32_t lid);

    llama_token * get_sampled_tokens() const;
    llama_token   get_sampled_token_ith(int32_t idx);

    float * get_sampled_logits_ith(int32_t idx);
    size_t  get_sampled_logits_count(int32_t idx);

    float * get_sampled_probs_ith(int32_t idx);
    size_t  get_sampled_probs_count(int32_t idx);

    const llama_token * get_sampled_candidates_ith(int32_t idx);
    size_t get_sampled_candidates_count(int32_t idx);

    void attach_threadpool(
            ggml_threadpool_t threadpool,
            ggml_threadpool_t threadpool_batch);

    void detach_threadpool();

    void set_n_threads(int32_t n_threads, int32_t n_threads_batch);

    void set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data);

    void set_embeddings (bool value);
    void set_embeddings_masked(bool value);
    void set_embeddings_pre_norm(bool value, bool masked);
    void set_embeddings_layer_inp(uint32_t lid, bool enable);
    void set_embeddings_layer_inp_post_hc(bool enable);
    void set_embeddings_layer_inp_tail_rows(uint32_t max_tail_rows);
    uint32_t get_embeddings_layer_inp_row_offset() const { return embd_layer_inp_row_offset; }
    void set_embeddings_layer_inp_skip(bool skip) { embeddings_layer_inp_skip = skip; }
    void set_greedy_argmax(bool enable) { greedy_argmax_enabled = enable; }
    bool get_greedy_argmax() const { return greedy_argmax_enabled; }
    bool get_embeddings_layer_inp_skip() const { return embeddings_layer_inp_skip; }

    void            set_qsa_topk_capture(uint32_t lid, bool enable);
    const int32_t * get_qsa_topk_ith    (uint32_t lid, int32_t i, uint32_t * out_width);
    void            get_kv_attn_rot_dims(int32_t * out_rot_k, int32_t * out_rot_v) const;

    // target aux LM-head rows (draft-pool A4, see llama-ext.h):
    // enable n_rows extra head rows per sequence (0 = disable), upload one sequence's rows and
    // read back the aux logits of the last decode. the aux rows never enter the batch.
    // the graph is rebuilt/reserved when n_rows changes.
    void set_aux_head(uint32_t n_rows);
    bool set_aux_hidden(llama_seq_id seq_id, const float * data);
    void clear_aux_seq(llama_seq_id seq_id);
    uint32_t n_aux_rows() const;
    float * get_aux_logits(llama_seq_id seq_id);

    // T20: device top-k over the aux rows (ids + shared-pool candidate values only)
    void            set_aux_top_k(uint32_t k);
    uint32_t        n_aux_top_k() const;
    const int32_t * get_aux_top_k_ids(llama_seq_id seq_id);
    const float   * get_aux_top_k_vals(llama_seq_id seq_id);

    // DFlash draft-pool A4 state, owned by this (draft) context (see src/models/dflash.cpp)
    llama_dflash_a4_state       & dflash_a4()       { return dflash_a4_state; }
    const llama_dflash_a4_state & dflash_a4() const { return dflash_a4_state; }

    // DSpine2 per-step draft state & runner
    llama_dspine_step_state       & dspine_step()       { return dspine_step_state; }
    const llama_dspine_step_state & dspine_step() const { return dspine_step_state; }
    bool    dspine_ensure_core_cache(const llama_model * model_tgt);
    bool    dspine_ensure_tok_embd_dev(const llama_model * model_tgt);
    bool    dspine_ensure_qsa_rot_tensors(const class llama_kv_cache * tgt_kv);
    int32_t dspine_draft_step(const llama_dspine_step_input * inp, llama_token * out_tokens, int32_t max_out);
    int32_t dspine_draft_batch(
            int32_t                         n_seqs,
            const llama_dspine_step_input * inps,
            llama_token                  ** out_tokens,
            const int32_t                 * max_out_per_seq,
            int32_t                       * out_counts,
            float                        ** out_probs);

    // DFlash2 direct host chain selector
    int32_t dflash_selector_decode_chain(
            int32_t       block_idx,
            llama_token   anchor_token,
            float         p_min,
            llama_token * out_tokens,
            int32_t       max_tokens,
            int32_t       n_base = 0,
            float         p_min_ext = 0.0f);

    // DFlash2 direct host conditional step scorer (for DDTree Best-First expansion)
    int32_t dflash_selector_score_step(
            int32_t       block_idx,
            int32_t       step_pos,
            llama_token   pred_token,
            llama_token * out_tokens,
            float       * out_scores,
            int32_t       max_k);

    void set_dflash_fused_inject(bool enable) { dflash_fused_inject = enable; }
    bool get_dflash_fused_inject() const { return dflash_fused_inject; }
    void set_dflash_fused_inject_denoise(const float * features, int32_t n_inject) {
        dflash_fused_inject_feat = (features && n_inject > 0) ? features : nullptr;
        dflash_fused_inject_n    = (features && n_inject > 0) ? n_inject : 0;
    }

    void moe_spec_feedback(int32_t n_accepted);
    void moe_prefetch_anchor(const llama_token * tokens, int32_t n_tokens);

    void set_causal_attn(bool value);
    void set_warmup(bool value);
    void set_moe_lookahead_prefetch_depth(int32_t depth);
    int32_t get_moe_lookahead_prefetch_depth() const;
    void park_moe_expert_memory();
    void prewarm_moe_experts();
    bool save_moe_hot_cache(bool force = false);
    int32_t moe_prefill_warm_rows() const;
    void set_moe_prefill_final(bool value);
    llama_moe_prefill_error last_moe_prefill_error{};
    size_t last_unified_window_shortfall = 0;
    int32_t moe_window_width() const;
    uint64_t moe_window_generation() const;
    size_t moe_window_bytes() const;
    size_t moe_chunk_paging_mapped_bytes() const;
    int32_t moe_chunk_paging_resident_chunks() const;
    size_t moe_pool_bytes() const;
    int64_t moe_total_unique() const;
    int64_t moe_total_miss() const;
    int32_t moe_window_max_rows() const;
    bool    moe_get_io_telemetry(llama_moe_io_telemetry * out) const;
    size_t moe_pressure_full_bytes() const;
    bool moe_resize_window(int32_t width);
    bool moe_resize_window_layers(const int32_t * widths, int32_t n_widths);
    int32_t moe_layer_cached_experts(int32_t layer) const;
    uint64_t moe_layer_generation(int32_t layer) const;
    uint64_t moe_layer_cache_digest(int32_t layer) const;
    size_t moe_release_window_slabs(size_t target_bytes);
    size_t moe_restore_window_slabs(size_t target_bytes);
    int64_t moe_pressure_step(int32_t low_mb, int32_t high_mb, int32_t need_mb, int32_t cooldown_ms);
    size_t  moe_reclaim_growth(int32_t low_mb);
    bool    moe_progressive_boot_pending() const;
    int64_t moe_progressive_boot_step(int32_t max_chunks, int32_t max_ms);
    void    set_kv_offload_dir(const char * dir);
    void    set_pressure_idle(bool idle);
    void    set_kv_restore_priority(bool prioritize_over_moe);
    llama_pressure_stats get_pressure_stats() const;
    bool    can_restore_qsa_cache(int64_t headroom_kb) const;
    size_t  kv_flash_offload(bool idle_full_evict, bool already_synced = false);
    bool    kv_flash_restore(bool already_synced = false);
    bool    ensure_kv_resident_from_idle_offload();
    bool    kv_restore_streaming_if_unpinned(bool already_synced = false);

    // Internal/test-only hook: when moe_slots is absent (host unit tests without packed experts),
    // tests can attach a Tier-3 MoE delegate to verify strict Tier 1->2->3 ordering and reverse restore.
    struct moe_pressure_test_delegate {
        std::function<int64_t(int32_t, int32_t, int32_t, int32_t)> step;
        std::function<bool()>                                      is_shrunk;
        std::function<std::pair<int32_t, int32_t>()>               slots;
    };
    void set_moe_pressure_test_delegate(moe_pressure_test_delegate delegate);
    // 0 restores hparams top-k. Clamped to [1, hparams.n_expert_used].
    void set_n_expert_used(int32_t n);
    int32_t n_expert_used() const;

    void set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end);

    // process a single ubatch with a specific graph type
    // if memory_context is provided, it will be applied first to the context's memory
    // ret contains the status of the graph computation
    // returns nullptr only if ret != GGML_STATUS_SUCCESS
    llm_graph_result * process_ubatch(
                const llama_ubatch & ubatch,
                    llm_graph_type   gtype,
            llama_memory_context_i * mctx,
                       ggml_status & ret);

    int encode(const llama_batch & batch_inp);
    bool unified_window_enabled() const { return runtime_cfg.unified_window_mib > 0; }
    void unified_begin_prompt();
    int decode(const llama_batch & batch_inp);
    int decode(const llama_batch & batch_inp, llama_decode_progress_callback callback, void * data, int prompt_phase = -1);
    bool set_tree_verify(const int8_t * parent_idx, int32_t n_nodes);

    //
    // state save/load
    //

    size_t state_get_size();
    size_t state_get_data(      uint8_t * dst, size_t size);
    size_t state_set_data(const uint8_t * src, size_t size);

    size_t state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags);

    size_t state_seq_get_data(llama_seq_id seq_id,       uint8_t * dst, size_t size, llama_state_seq_flags flags);
    size_t state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags);

    bool state_load_file(
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    bool state_save_file(
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    size_t state_seq_load_file(
          llama_seq_id   seq_id,
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out,
 llama_state_seq_flags   flags = 0,
                  bool   already_synced = false);

    size_t state_seq_save_file(
          llama_seq_id   seq_id,
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count,
 llama_state_seq_flags   flags = 0,
                size_t   prealloc_bytes = 0,
                  bool   atomic_rename = true,
                  bool   already_synced = false);

    //
    // perf
    //

    llama_perf_context_data perf_get_data() const;
    void perf_reset();

    llama_memory_breakdown memory_breakdown() const;

    //
    // training
    //

    void opt_init(struct llama_model * model, struct llama_opt_params lopt_params);

    // TODO: more flexible combinations of logical/physical batch size and context size
    void opt_epoch(
            ggml_opt_dataset_t      dataset,
            ggml_opt_result_t       result_train,
            ggml_opt_result_t       result_eval,
            int64_t                 idata_split,
            ggml_opt_epoch_callback callback_train,
            ggml_opt_epoch_callback callback_eval);

    void opt_epoch_iter(
            ggml_opt_dataset_t               dataset,
            ggml_opt_result_t                result,
            const std::vector<llama_token> & tokens,
            const std::vector<llama_token> & labels_sparse,
            llama_batch                    & batch,
            ggml_opt_epoch_callback          callback,
            bool                             train,
            int64_t                          idata_in_loop,
            int64_t                          ndata_in_loop,
            int64_t                          t_loop_start);

private:
    //
    // output
    //

    // Make sure enough space is available for outputs.
    // Returns max number of outputs for which space was reserved.
    uint32_t output_reserve(int32_t n_outputs);

    void output_reorder();

    // map the output row index `i` to batch index
    int64_t output_resolve_row(int32_t i) const;

    // stack-only decode stage state (no per-context members)
    struct decode_tree_verify {
        uint8_t n_nodes = 0;
        int8_t  parent[8] = { -1, -1, -1, -1, -1, -1, -1, -1 };
    };

    struct decode_batch_info {
        uint32_t n_tokens_all  = 0;
        uint32_t n_outputs_all = 0;
        bool     has_samplers  = false;
    };

    void decode_consume_tree_verify(decode_tree_verify & armed);
    int  decode_apply_tree_verify(const decode_tree_verify & armed, const llama_batch & batch_inp);
    int  decode_prepare_input(const llama_batch & batch_inp, const decode_tree_verify & armed, decode_batch_info & info);
    int  decode_prepare_memory(const llama_batch & batch_inp, uint32_t n_tokens_all, std::unique_ptr<llama_memory_context_i> & mctx);
    int  decode_run(const llama_batch & batch_inp, const decode_tree_verify & armed,
                    llama_decode_progress_callback callback, void * data);
    int  decode_run_ubatches(llama_memory_context_i * mctx, const decode_batch_info & info,
                             llama_decode_progress_callback callback, void * data);
    int  decode_rollback_ubatch(const llama_ubatch & ubatch, ggml_status status);
    int  decode_extract_outputs(const llm_graph_result * res, const llama_ubatch & ubatch,
                                int64_t n_outputs_prev, int64_t n_tokens_prev,
                                int64_t n_outputs, int64_t n_outputs_all, bool has_samplers);
    int  decode_extract_logits(const llm_graph_result * res, const llama_ubatch & ubatch,
                               int64_t n_outputs_prev, int64_t n_outputs, int64_t n_outputs_all);
    void decode_extract_aux(const llm_graph_result * res, const llama_ubatch & ubatch, int64_t n_outputs);
    void decode_extract_embeddings(ggml_tensor * t_embd, const llama_ubatch & ubatch,
                                   int64_t n_outputs_prev, int64_t n_outputs, int64_t n_outputs_all);
    void decode_extract_pre_norm(ggml_tensor * t_h_pre_norm, const llama_ubatch & ubatch,
                                 int64_t n_outputs_prev, int64_t n_tokens_prev, int64_t n_outputs);
    void decode_copy_sampling(const llm_graph_result * res, const llama_ubatch & ubatch,
                              int64_t n_outputs_prev, bool has_samplers);
    void decode_publish_outputs(uint32_t n_outputs_all);
    void decode_tick_paging();

    // async-copy enabled layer-input tensors (per cparams.output_layer_inp)
    // from backend into host-side embd_layer_inp buffers
    void extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens);
    void extract_qsa_topk(const llm_graph_result * res, const llama_ubatch & ubatch,
                          int64_t n_outputs_prev, int64_t n_outputs, int64_t n_outputs_all);

    // discard pending aux uploads/outputs after a failed/cancelled decode
    void aux_decode_abort();
    // async-copy the aux head logits (if any) of this ubatch from the backend into aux_head.logits
    void extract_aux_logits(const llm_graph_result * res, const llama_ubatch & ubatch);
    // T20: async-copy the per-row aux top-k ids and the shared-pool candidate values
    void extract_aux_top_k(const llm_graph_result * res, const llama_ubatch & ubatch);
    // DFlash2 direct host chain selector readback
    bool extract_dflash_sel(const llm_graph_result * res, const llama_ubatch & ubatch, size_t n_tokens_prev);
    bool extract_dspark_sl (const llm_graph_result * res, const llama_ubatch & ubatch, int64_t n_outputs, int64_t n_outputs_prev, int64_t n_outputs_all);

    //
    // graph
    //

public:
    uint32_t graph_max_nodes(uint32_t n_tokens) const;

    // can reuse the llm_graph_result instance of the context (for example to update a memory module)
    llm_graph_result * get_gf_res_reserve() const;

    // returns the result of ggml_backend_sched_graph_compute_async execution
    ggml_status graph_compute(ggml_cgraph * gf, bool batched);

    // reserve a graph with a dummy ubatch of the specified size
    ggml_cgraph * graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only = false, size_t * sizes = nullptr);

    bool set_sampler(llama_seq_id seq_id, llama_sampler * sampler);

private:
    bool moe_prefill_final = false;
    bool moe_prefill_final_explicit = false;

    llm_graph_params graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype,
                          bool             reserve = false) const;

    llm_graph_cb graph_get_cb() const;

    // MoE step transaction: records are created when a slot runtime is active;
    // settlement runs in strict FIFO submission order at completion boundaries.
    void settle_moe_steps(bool drained);

    // TODO: read/write lora adapters and cvec
    void apply_state_shifts(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags);
    size_t state_write_data(llama_io_write_i & io);
    size_t state_read_data (llama_io_read_i  & io);

    size_t state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags);
    size_t state_seq_read_data (llama_io_read_i  & io, llama_seq_id seq_id, llama_state_seq_flags flags);

    //
    // members
    //

    const llama_model & model;
    std::unique_ptr<llama_moe_slot_runtime> moe_slots;
    llama_moe::step_ledger<16> moe_step_ledger;

    llama_cparams cparams;

    llama_adapter_cvec_ptr  cvec;
    llama_adapter_loras_ptr loras;

    llama_cross cross; // TODO: tmp for handling cross-attention - need something better probably

    std::unique_ptr<llama_memory_i> memory;

    // decode output (2-dimensional array: [n_outputs][n_vocab])
    buffer_view<float> logits = {nullptr, 0};

    // embeddings output (2-dimensional array: [n_outputs][n_embd])
    // populated only when pooling_type == LLAMA_POOLING_TYPE_NONE
    buffer_view<float> embd = {nullptr, 0};

    // hidden state before the final output norm (2-dimensional array: [n_outputs][n_embd])
    // populated only when cparams.embeddings_pre_norm is enabled and the model graph
    // sets llm_graph_result::t_h_pre_norm
    buffer_view<float> embd_pre_norm = {nullptr, 0};
    bool embd_pre_norm_valid = false; // this decode actually wrote the pre-norm channel
    bool ubatch_graph_submitted = false; // process_ubatch() reached graph_compute() for the current ubatch

    // host buffers for output layer input embeddings, per layer
    // populated when cparams.output_layer_inp[il] is true
    std::vector<buffer_view<float>> embd_layer_inp;
    uint32_t embd_layer_inp_row_offset = 0;

    struct qsa_topk_layer_out {
        std::vector<int32_t> data;   // [n_outputs_all * width]
        uint32_t             width  = 0;
        uint32_t             n_rows = 0;
    };
    std::vector<qsa_topk_layer_out> qsa_topk_out;

    // target aux LM-head rows (draft-pool A4). Extra rows for the output head, uploaded from the
    // host and returned in a channel fully separate from logits/embd. The rows are not batch
    // tokens: no KV entry, no position, no output_ids entry.
    struct aux_head_info {
        uint32_t n_rows = 0; // rows per sequence; 0 = disabled

        // host-side input rows, F32 [n_seq_max][n_rows][n_embd] (seq-major)
        std::vector<float> hidden;

        // set for sequences with a hidden upload that has not been consumed by a decode yet.
        // An aux-logits readback is only valid for a sequence whose rows were uploaded for *this*
        // verify; prefill decodes (or a stale upload from an earlier request) must not publish a
        // pool source.
        std::vector<uint8_t> hidden_valid;

        // host-side aux logits of the last decode, F32 [n_seq_max][n_rows][n_vocab] (seq-major)
        buffer_view<float> logits = {nullptr, 0};

        // set for sequences whose aux logits were computed by the last decode
        std::vector<uint8_t> logits_valid;

        // T20: device top-k channel - ids [3*k] + shared-candidate values [4*k] per sequence
        uint32_t             top_k = 0;
        std::vector<int32_t> top_k_ids;   // [n_seq_max][3*k]
        std::vector<float>   top_k_vals;  // [n_seq_max][4*k]
        std::vector<uint8_t> top_k_valid; // [n_seq_max]
    };

    aux_head_info aux_head;

    // consolidated runtime configuration parsed once from environment in constructor
    llama_context_runtime_config runtime_cfg;

    // last observed unified layout epoch (invalidates cached graph on any sched/mem/MoE/Flash/elastic transition)
    llama_graph_layout_epoch last_layout_epoch{};

    // Three-tier KV-First pressure ladder & Flash KV offload state
    struct kv_pressure_state {
        std::string           offload_dir;
        std::string           idle_file_path;
        llama_kv_offload_mode mode                           = LLAMA_KV_OFFLOAD_MODE_NONE;
        bool                  pressure_idle                  = false;
        bool                  prioritize_kv_restore_over_moe = false;
        size_t                idle_window_kv_bytes     = 0;
        size_t                offloaded_bytes          = 0;
        uint64_t              offload_clear_gen        = 0;
        int32_t               last_tier                = LLAMA_PRESSURE_TIER_NONE;
        uint64_t              kv_trimmed_total         = 0;
        uint64_t              last_kv_trimmed          = 0;
        uint64_t              last_kv_offloaded        = 0;
        uint64_t              last_moe_freed           = 0;
        uint64_t              last_step_us             = 0;
        int64_t               kv_restore_high_since_us = 0;
        moe_pressure_test_delegate     moe_test_delegate;
    };
    mutable std::mutex pressure_stats_mu;
    kv_pressure_state  kv_pressure;

    class llama_kv_cache * get_attn_kv_cache() const;
    std::string            resolve_kv_offload_dir() const;
    bool                   should_auto_enable_kv_streaming() const;
    bool                   maybe_auto_enable_kv_streaming();
    size_t                 sync_live_kv_offload_state();
    int64_t                run_tier3_moe_step(int32_t low_mb, int32_t high_mb, int32_t need_mb, int32_t cooldown_ms);
    bool                   is_tier3_moe_shrunk() const;

    // draft-pool A4 arm/graph state, owned by this context
    llama_dflash_a4_state dflash_a4_state;
    llama_dspine_step_state dspine_step_state;

    struct dflash_sel_info {
        std::vector<int32_t> cand;
        std::vector<float>   unary;
        std::vector<float>   gate;
        std::vector<float>   prev_buf;
        std::vector<float>   next_buf;
        std::vector<float>   cond_buf;
        std::vector<float>   scores_buf;
        std::vector<llama_token> cands_buf;
        int32_t n_sel_tokens  = 0;
        int32_t sel_per_block = 0;
        int32_t n_blocks      = 0;
        int32_t block_size    = 0;
        int32_t pos_offset    = 0;
        float   logit_scale   = 0.0f;
        bool    valid         = false;
        bool    async_pending = false;
    };

    dflash_sel_info dflash_sel;
    bool            dflash_fused_inject = false;
    const float *   dflash_fused_inject_feat = nullptr;
    int32_t         dflash_fused_inject_n = 0;
    bool            embeddings_layer_inp_skip = false;
    bool            greedy_argmax_enabled = false;

    struct greedy_argmax_info {
        std::vector<llama_token> tokens;
        bool valid         = false;
        bool async_pending = false;
    };
    greedy_argmax_info greedy_argmax;

    struct dspark_sl_info {
        std::vector<llama_token> tokens;
        std::vector<float>       logits;
        std::vector<float>       probs;
        bool valid         = false;
        bool async_pending = false;
    };

    dspark_sl_info dspark_sl;

    struct sampling_info {
        // !samplers.empty() to check if any samplers are active
        std::map<llama_seq_id, llama_sampler *> samplers;

        buffer_view<float>       logits     = {nullptr, 0};
        buffer_view<llama_token> sampled    = {nullptr, 0};
        buffer_view<float>       probs      = {nullptr, 0};
        buffer_view<llama_token> candidates = {nullptr, 0};

        std::vector<uint32_t> logits_count;
        std::vector<uint32_t> probs_count;
        std::vector<uint32_t> candidates_count;

        // optimization
        std::vector<llama_token> token_ids_full_vocab;
    };

    sampling_info sampling;

    // sequence embeddings output (map of [n_embd] vectors)
    // populated only when pooling_type != LLAMA_POOLING_TYPE_NONE
    std::map<llama_seq_id, std::vector<float>> embd_seq;

    // reuse the batch_allocr to avoid unnecessary memory allocations
    std::unique_ptr<llama_batch_allocr> balloc;

    uint32_t n_outputs = 0; // number of actually-used outputs in the current ubatch or last logical batch

    std::vector<int32_t> output_ids; // map batch token positions to ids of the logits and embd buffers

    struct swap_info {
        uint32_t i0;
        uint32_t i1;
    };

    std::vector<swap_info> output_swaps;

    ggml_backend_sched_ptr sched;

    // Lightweight dedicated scheduler & cached graphs for single-slot deferred-commit GDN replay
    struct gdn_commit_graph_entry {
        std::vector<uint8_t> meta;
        ggml_context_ptr     ctx;
        ggml_cgraph *        gf = nullptr;
    };
    ggml_backend_sched_ptr                     gdn_commit_sched;
    uint64_t                                   gdn_commit_buf_gen = 0;
    uint32_t                                   gdn_commit_last_n  = 0;
    std::map<uint32_t, gdn_commit_graph_entry> gdn_commit_graphs;

    llama_memory_recurrent * get_memory_recurrent() const;

    bool sched_need_reserve = true;
    bool elastic_compute_grown = false;
    size_t elastic_compute_lent_bytes = 0;
    uint32_t last_effective_ubatch = 0;

    uint32_t elastic_compute_cap() const;
    static bool is_wide_elastic_compute_for_cap(bool has_qsa, uint32_t ec_cap, uint32_t n_tokens, uint32_t n_kv);
    bool is_wide_elastic_compute(uint32_t n_tokens, uint32_t n_kv) const;
    uint32_t estimate_upcoming_n_kv(const llama_batch & batch_inp, uint32_t n_tokens_all) const;
    size_t shrink_elastic_compute(const char * reason, bool restore_chunks = true, bool already_synced = false);
    friend struct llama_context_test_access;

    ggml_backend_t backend_cpu = nullptr;
    std::vector<ggml_backend_ptr> backends;

    // training
    ggml_opt_context_t opt_ctx = nullptr;

    ggml_threadpool_t threadpool       = nullptr;
    ggml_threadpool_t threadpool_batch = nullptr;

    ggml_abort_callback abort_callback      = nullptr;
    void *              abort_callback_data = nullptr;

    std::vector<std::pair<ggml_backend_t, ggml_backend_set_n_threads_t>> set_n_threads_fns;

    // pointers and buffer types used for the compute buffer of each backend
    std::vector<ggml_backend_t>             backend_ptrs;
    std::vector<ggml_backend_buffer_type_t> backend_buft;
    std::vector<size_t>                     backend_buf_exp_size; // expected buffer sizes

    struct graph_cache_entry {
        llm_graph_result_ptr            res;
        ggml_backend_sched_graph_slot_t sched_slot   = nullptr; // nullptr for active_graph_slot (state lives in sched)
        llama_graph_layout_epoch        layout_epoch = {};
        uint64_t                        last_used    = 0;
        bool                            valid        = false;
    };

    llama_graph_layout_epoch current_layout_epoch() const;
    void graph_cache_init(size_t max_nodes);
    llama_memory_status memory_update_status(bool optimize);
    void graph_cache_invalidate();
    void graph_cache_clear();
    void graph_cache_activate(int idx);

    std::vector<graph_cache_entry> graph_cache;
    int                            active_graph_slot     = 0;
    size_t                         graph_cache_max_nodes = 0;
    int                            graph_cache_cap       = 8;
    uint64_t                       graph_cache_tick      = 0;
    mutable llm_graph_result_ptr   gf_res_reserve;

    // host buffer for the model output (logits and embeddings)
    ggml_backend_buffer_ptr buf_output;

    // keep copies of the per-sequence memory on the device
    std::map<llama_seq_id, llama_memory_buffers> mem_storage;

    bool has_evaluated_once = false;

    // env: LLAMA_GRAPH_REUSE_DISABLE
    bool graph_reuse_disable = false;

    // optional one-shot single-sequence tree-verify topology consumed by the next decode()
    uint8_t tree_verify_n_nodes   = 0;
    int8_t  tree_verify_parent[8] = { -1, -1, -1, -1, -1, -1, -1, -1 };

    // perf
    mutable int64_t t_start_us  = 0;
    mutable int64_t t_load_us   = 0;
    mutable int64_t t_p_eval_us = 0;
    mutable int64_t t_eval_us   = 0;

    mutable int64_t t_compute_start_us = 0;
    mutable int64_t n_queued_tokens    = 0;

    mutable int32_t n_p_eval = 0; // number of tokens in eval calls for the prompt (with batch size > 1)
    mutable int32_t n_eval   = 0; // number of eval calls

    mutable int32_t n_reused = 0; // number of times the previous graph was reused
};
