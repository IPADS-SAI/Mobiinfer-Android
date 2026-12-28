#pragma once

// this is a staging header for new llama.cpp API
// breaking changes and C++ are allowed. everything here should be considered WIP

#include "llama.h"

#include <cstdint>
#include <map>

// Reserve a new compute graph. It is valid until the next call to llama_graph_reserve.
LLAMA_API struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs);

// Get the default ggml_type for a given ftype.
LLAMA_API ggml_type llama_ftype_get_default_type(llama_ftype ftype);

struct quantize_state_impl;

LLAMA_API quantize_state_impl * llama_quant_init(
        const llama_model * model,
        const llama_model_quantize_params * params);

LLAMA_API void llama_quant_free(quantize_state_impl * qs);

// Descriptor for constructing a mock model for quantization testing.
struct llama_quant_model_desc {
    const char * architecture;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t n_layer;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_expert;
    uint32_t n_embd_head_k;
    uint32_t n_embd_head_v;
};

// Create a mock model from a metadata descriptor (for testing).
// The returned model must be freed with llama_model_free().
LLAMA_API llama_model * llama_quant_model_from_metadata(const llama_quant_model_desc * desc);

// Returns true if this tensor should be quantized (based on name, dims, params).
LLAMA_API bool llama_quant_tensor_allows_quantization(
        const quantize_state_impl * qs,
        const ggml_tensor * tensor);

// Compute quantization type assignments for a list of tensors.
// All tensors should be quantizable (use llama_quant_tensor_allows_quantization to filter).
// result_types: caller-allocated array of n_tensors elements, filled with assigned types.
LLAMA_API void llama_quant_compute_types(
        quantize_state_impl * qs,
        llama_ftype ftype,
        ggml_tensor ** tensors,
        ggml_type * result_types,
        size_t n_tensors);

//
// device memory querying
//

// "memory" as in physical memory for a buffer type, in bytes
struct llama_memory_breakdown_data {
    size_t model   = 0; // memory allocated for the model
    size_t context = 0; // memory allocated for the context
    size_t compute = 0; // memory allocated for temporary compute buffers

    size_t total() const {
        return model + context + compute;
    }
};

struct llama_device_memory_data {
    int64_t total;
    int64_t free;
    llama_memory_breakdown_data mb;
};

// TODO: convert to C-style data structure
using llama_memory_breakdown = std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data>;

LLAMA_API int32_t llama_model_n_expert (const struct llama_model * model);
LLAMA_API int32_t llama_model_n_devices(const struct llama_model * model);

LLAMA_API ggml_backend_dev_t llama_model_get_device(const struct llama_model * model, int i);

LLAMA_API llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx);

//
// MoE decode-window residency (elastic window, P1b/P2/P3)
//
LLAMA_API int32_t  llama_moe_layer_cached_experts(const struct llama_context * ctx, int32_t layer);
LLAMA_API uint64_t llama_moe_layer_generation(const struct llama_context * ctx, int32_t layer);
LLAMA_API uint64_t llama_moe_layer_cache_digest(const struct llama_context * ctx, int32_t layer);
LLAMA_API size_t   llama_moe_release_window_slabs(struct llama_context * ctx, size_t target_bytes);
LLAMA_API size_t   llama_moe_restore_window_slabs(struct llama_context * ctx, size_t target_bytes);
LLAMA_API int64_t  llama_moe_pressure_step(struct llama_context * ctx, int32_t low_mb,
                                           int32_t high_mb, int32_t need_mb, int32_t cooldown_ms);

// Set whether the context outputs post-norm embeddings only for tokens with batch.logits != 0
// (unlike llama_set_embeddings, this does NOT force output_all = true across intermediate prefill chunks).
LLAMA_API void llama_set_embeddings_masked(struct llama_context * ctx, bool value);

//
// pre-norm embeddings (hidden state before the final output norm)
//

// Set whether the context outputs pre-norm embeddings or not
// If masked == true,  output the embeddings only for the tokens with batch.logits != 0
// If masked == false, output the embeddings for all tokens in the batch regardless of batch.logits
LLAMA_API void llama_set_embeddings_pre_norm(struct llama_context * ctx, bool value, bool masked);

// mirrors:
// LLAMA_API float * llama_get_embeddings(struct llama_context * ctx);
LLAMA_API float * llama_get_embeddings_pre_norm    (struct llama_context * ctx);

// LLAMA_API float * llama_get_embeddings_ith(struct llama_context * ctx, int32_t i);
LLAMA_API float * llama_get_embeddings_pre_norm_ith(struct llama_context * ctx, int32_t i);
LLAMA_API bool    llama_pre_norm_valid             (const struct llama_context * ctx);

// Set whether the context outputs the input embeddings of a specific layer
LLAMA_API void llama_set_embeddings_layer_inp(struct llama_context * ctx, uint32_t lid, bool value);

// Capture post-hc_attn_mix activations (instead of pre-HC stream mean) in t_layer_inp (for Qwen4 DSpine2)
LLAMA_API void llama_set_embeddings_layer_inp_post_hc(struct llama_context * ctx, bool value);

// Cap embeddings_layer_inp and qsa_topk_capture to only the last max_tail_rows rows of each decode batch
// (0 = full batch). Eliminates full-ubatch compute/output ION bloat for zero-KV DSpine2/CLSM-DFlash.
LLAMA_API void     llama_set_embeddings_layer_inp_tail_rows (struct llama_context * ctx, uint32_t max_tail_rows);
LLAMA_API uint32_t llama_get_embeddings_layer_inp_row_offset(const struct llama_context * ctx);

// Temporarily skip building & extracting embeddings_layer_inp tensors for a decode batch
// without freeing the pre-allocated output buffers (used for lossless SWA-masked prompt prefixes).
LLAMA_API void llama_set_embeddings_layer_inp_skip(struct llama_context * ctx, bool skip);

// Enable only for pure greedy batches with no other consumers of full logits.
// The setting persists until changed and defaults to false. When a decode skips
// the full logits copy, read token IDs with llama_get_sampled_token_ith().
// Both llama_get_logits() and llama_get_logits_ith() return nullptr for that
// output, even if the setting has since been disabled.
LLAMA_API void llama_set_greedy_argmax(struct llama_context * ctx, bool enable);
LLAMA_API bool llama_get_greedy_argmax(const struct llama_context * ctx);

// True iff every layer of the model uses standard sliding-window attention (n_swa > 0).
LLAMA_API bool llama_model_is_all_swa(const struct llama_model * model);

// Number of attention-sink prefix tokens permanently retained by standard SWA (0 = disabled).
LLAMA_API int32_t llama_model_n_swa_sink(const struct llama_model * model);

// Flush any pending scheduler buffer reservation (e.g. after configuring layer_inp during init)
LLAMA_API void llama_sched_reserve(struct llama_context * ctx);

// Returns nullptr if lid is out of range or no layer input buffer is available.
LLAMA_API float * llama_get_embeddings_layer_inp(struct llama_context * ctx, uint32_t lid);

LLAMA_API llama_context * llama_get_ctx_other(struct llama_context * ctx);

//
// target aux LM-head rows (draft-pool A4)
//
// The target LM head can project a few extra hidden rows in a channel separate from the verify
// rows, e.g. the draft-pool A4 scheme where the draft publishes the post-norm hidden of its
// block rows 4,5,6. The verify rows always keep the exact baseline LM-head path; the aux rows are
// projected independently while the phone pool-arm divergence is investigated.
//
// These rows are NOT batch tokens: they never enter the batch/ubatch, the KV cache, the
// positions or output_ids, and they do not change n_tokens, llama_get_logits() or
// llama_get_logits_ith(). The aux logits come back in a separate host channel.
//
// Layouts (row-major, "ggml order", i.e. ne0 is contiguous):
//   aux hidden  F32 [n_rows][n_embd]   per sequence, rows r0..r_(n_rows-1) = draft block rows 4,5,6
//                                      (already post-norm on the draft side - the target does NOT
//                                      apply its output norm to them, only the aux head MUL_MAT)
//   aux logits  F32 [n_rows][n_vocab]  per sequence, same row order as the uploaded hidden
//
// The caller is expected to:
//   1) llama_set_aux_head(ctx_tgt, 3) once when the draft/aux channel is set up
//   2) after the draft decode, llama_set_aux_hidden(ctx_tgt, seq_id, rows) for every sequence
//   3) run the normal target verify decode (batch unchanged)
//   4) after the decode, llama_get_aux_logits(ctx_tgt, seq_id) to read the aux rows
//

// the maximum number of aux rows per sequence supported by this channel
#define LLAMA_MAX_AUX_ROWS 32

// Enable/disable the aux head rows. n_rows is per sequence, 0 disables the channel and restores
// the exact baseline graph. Changing n_rows rebuilds/reserves the compute graphs.
LLAMA_API void llama_set_aux_head(struct llama_context * ctx, uint32_t n_rows);

// Upload the aux hidden rows of one sequence: data is F32 [n_rows][n_embd], row-major.
// data == nullptr clears the sequence's rows. Returns false if the channel is disabled or the
// sequence id is invalid. Must be called after the draft decode and before the target decode.
LLAMA_API bool llama_set_aux_hidden(struct llama_context * ctx, llama_seq_id seq_id, const float * data);

// Number of aux rows per sequence currently configured (0 = disabled).
LLAMA_API uint32_t llama_n_aux_rows(const struct llama_context * ctx);

// Invalidate all aux channel state (pending upload, F32 logits, device top-k) for one sequence.
// Used at request boundaries so a new request cannot consume a previous request's hidden/logits.
LLAMA_API void llama_aux_clear_seq(struct llama_context * ctx, llama_seq_id seq_id);

// Aux head logits of the last decode for one sequence: F32 [n_rows][n_vocab], row-major.
// Returns nullptr if the channel is disabled or if this sequence did not get aux logits from the
// last decode. Like llama_get_logits(), the pointer is only valid for the most recent decode
// (this call synchronizes the context).
LLAMA_API float * llama_get_aux_logits(struct llama_context * ctx, llama_seq_id seq_id);

//
// aux head device top-k (G2-A4 draft-pool, T20)
//
// Goal: keep the [n_rows][n_vocab] F32 aux logits on the device. With k > 0 the target graph runs
// one top_k per aux row on the backend (per row on purpose: the HTP top_k layout solver takes the
// fast chunked path only for rows == 1) and also gathers the F32 values of the shared-pool
// candidate union (aux rows 1,2), so only ids + values are copied back:
//   ids  I32 [3*k]  : row0 top-k, then row1 top-k, then row2 top-k      (~6 KB for k=512)
//   vals F32 [4*k]  : values of (ids_row1 || ids_row2) on row1, then on row2 (~8 KB for k=512)
// The caller can then rebuild the exact `top_k(max(row1,row2))` shared pool on the host (the union
// of the two per-row top-k lists always contains it).
// With k > 0 the F32 `llama_get_aux_logits` channel is not filled any more (returns nullptr).
LLAMA_API void           llama_set_aux_top_k (struct llama_context * ctx, uint32_t k);
LLAMA_API uint32_t       llama_n_aux_top_k   (const struct llama_context * ctx);
LLAMA_API const int32_t * llama_aux_top_k_ids (struct llama_context * ctx, llama_seq_id seq_id);
LLAMA_API const float   * llama_aux_top_k_vals(struct llama_context * ctx, llama_seq_id seq_id);

//
// DFlash draft-pool A4 arm (G2-A4)
//
// These functions are called from common/speculative.cpp and defined by the dflash model graph.
// They live in this shared header (C++ linkage) so that both the CLI/server side and the model
// side use one LLAMA_API declaration; hidden-visibility shared builds need the export attribute.
//
// llama_dflash_a4_supported() reports whether the draft model actually loaded the DSpark Markov
// weights. Selecting the `draft-dspark` enum alone is not enough: a plain DFlash GGUF would pass
// the enum check and only fail later in the pool graph.
LLAMA_API bool llama_model_dflash_a4_supported(const struct llama_model * model);
LLAMA_API bool llama_dflash_a4_supported(const struct llama_context * ctx_dft);

// Arm/disarm the A4 draft graph topology on a draft context. Sizes are per decode block.
LLAMA_API void llama_dflash_a4_arm(struct llama_context * ctx_dft, int32_t n_pool, int32_t head_k,
                                   int32_t aux_rows, int32_t block_rows);
LLAMA_API void llama_dflash_a4_disarm(struct llama_context * ctx_dft);

// Per-decode pool contents (pool ids, anchor token, pool/full mode) for one drafting sequence.
// set_pool also marks the next decode as the A4 draft block; clear_decode must be called after
// that decode (success or failure) so ordinary decodes fall back to the legacy head.
LLAMA_API void llama_dflash_a4_set_pool(struct llama_context * ctx_dft, llama_seq_id seq_id,
                                        const int32_t * ids_first, const int32_t * ids_shared,
                                        int32_t n_pool, int32_t anchor, bool pool_mode);
LLAMA_API void llama_dflash_a4_clear_decode(struct llama_context * ctx_dft);

//
// model/context data extraction
//

LLAMA_API int32_t llama_model_dflash_selector_top_k(const struct llama_model * model);

// Direct host chain decode for DFlash2 selector when LLAMA_Q4_DFLASH_SEL_CPU=1 avoids the
// 35-node CPU graph split. Returns number of drafted tokens written to out_tokens (>= 0),
// or -1 if this decode produced a full lattice on t_h_pre_norm instead.
LLAMA_API int32_t llama_dflash_selector_decode_chain(
        struct llama_context * ctx,
        int32_t                block_idx,
        llama_token            anchor_token,
        float                  p_min,
        llama_token          * out_tokens,
        int32_t                max_tokens);

// Extended host chain decode with stricter cumulative threshold p_min_ext for extension
// positions strictly beyond n_base (0 = disable extension threshold).
LLAMA_API int32_t llama_dflash_selector_decode_chain_ex(
        struct llama_context * ctx,
        int32_t                block_idx,
        llama_token            anchor_token,
        float                  p_min,
        int32_t                n_base,
        float                  p_min_ext,
        llama_token          * out_tokens,
        int32_t                max_tokens);

// Score one conditional step of the DFlash2 host selector (when LLAMA_Q4_DFLASH_SEL_CPU=1).
// Given 1-based `step_pos` within the draft block (1 = direct child of anchor) and `pred_token`,
// writes up to `max_k` candidate (token_id, raw conditional logit) pairs into out_tokens/out_scores.
// Returns number of candidates written (> 0), 0 if step_pos is out of block range, or -1 if the
// host selector buffer is unavailable (caller falls back to device lattice on t_h_pre_norm).
LLAMA_API int32_t llama_dflash_selector_score_step(
        struct llama_context * ctx,
        int32_t                block_idx,
        int32_t                step_pos,
        llama_token            pred_token,
        llama_token          * out_tokens,
        float                * out_scores,
        int32_t                max_k);

// Enable/disable fused target-feature encode + KV cache injection inside llama_decode()
// for LLM_ARCH_DFLASH embd batches (eliminates the separate llama_encode RPC & D2H/H2D roundtrip).
LLAMA_API void llama_dflash_set_fused_inject(struct llama_context * ctx, bool enable);

// Arm single-pass fused KV-injection + noise-block denoise inside llama_decode()
// for LLM_ARCH_DFLASH token batches (eliminates the 2nd ctx_dft llama_decode roundtrip).
LLAMA_API void llama_dflash_set_fused_inject_denoise(
        struct llama_context * ctx,
        const float          * features,
        int32_t                n_inject);

// Post-verify feedback to MoE expert slot cache: demotes newly-missed experts that were
// only requested by rejected speculative rows (> n_accepted) so they are evicted before
// genuinely hot experts. Safe no-op on non-MoE contexts.
LLAMA_API void llama_moe_spec_feedback(struct llama_context * ctx, int32_t n_accepted);

// Asynchronous early-layer MoE anchor-token prefetch (e.g. during speculative draft
// execution while flash I/O is idle). Safe no-op on non-MoE contexts.
LLAMA_API void llama_moe_prefetch_anchor(
        struct llama_context * ctx,
        const llama_token    * tokens,
        int32_t                n_tokens);

// returns pointer to the target-model layer indices
LLAMA_API const int32_t * llama_model_target_layer_ids  (const struct llama_model * model);
// returns the number of extracted layers from target model
LLAMA_API uint32_t        llama_model_target_layer_ids_n(const struct llama_model * model);

//
// DSpine2 (CLSM + QSP-Bridge + CausalTailCorrector) draft execution API
//
LLAMA_API bool    llama_model_is_dspine          (const struct llama_model * model);
LLAMA_API bool    llama_model_dspine_has_selector(const struct llama_model * model);
LLAMA_API bool    llama_model_dspine_has_minitail(const struct llama_model * model);
LLAMA_API int32_t llama_model_dspine_num_proposals(const struct llama_model * model);
LLAMA_API const int32_t * llama_model_dspine_qsa_target_layers(const struct llama_model * model, uint32_t * out_n);
LLAMA_API const int32_t * llama_model_dspine_gdn_target_layers(const struct llama_model * model, uint32_t * out_n);
// Eagerly stage persistent device-resident token_embd mirror and QSP-Bridge core tables at init.
LLAMA_API bool    llama_dspine_warmup            (struct llama_context * ctx_dft);

struct llama_dspine_step_input {
    llama_token  anc_tok        = 0;
    llama_pos    anc_pos        = 0;
    llama_seq_id seq_id         = 0;
    bool         valid_prev     = true;
    int32_t      tail_steps     = -1;    // -1 = model default (num_proposals); 0..num_proposals overrides tail walk
    bool         no_bridge      = false; // ablation knob: bypass inter-layer QSP-Bridge hops
    bool         no_selector    = false; // ablation knob: bypass DFlash2 Markov selector walk
    int32_t      pass1_topk     = 0;     // 0 = model default (1024)
    bool         capture_debug  = false; // also copy back h_raw [7*H] and p1_logits [7*V]

    const float * h_prev        = nullptr; // [H] target final hidden at anc_pos-1
    const float * aux_prev      = nullptr; // [5*H] target post-HC taps at anc_pos-1
    const float * gdn_bnd_34    = nullptr; // [3*H] target layer-34 pre-GDN activations (oldest..newest)
    const float * gdn_bnd_38    = nullptr; // [3*H] target layer-38 pre-GDN activations (oldest..newest)
    int32_t       gdn_bnd_valid[3] = { 0, 0, 0 };

    // Optional explicit prefix KV cell lists per QSA layer (nullptr => auto-collect from target KV cache)
    int32_t         qsa_n_kv       = -1; // -1 = auto from target KV cache; >=0 = explicit count
    const int32_t * qsa_sel_slots[5] = { nullptr, nullptr, nullptr, nullptr, nullptr };

    // Optional external raw CLSM buffers for standalone parity verification without a target context
    bool          use_ext_clsm   = false;
    const float * qsa_k_ext[5]   = { nullptr, nullptr, nullptr, nullptr, nullptr }; // each [256*2*qsa_n_kv]
    const float * qsa_v_ext[5]   = { nullptr, nullptr, nullptr, nullptr, nullptr }; // each [256*2*qsa_n_kv]
    const float * gdn_s_ext[2]   = { nullptr, nullptr }; // [0]=layer34, [1]=layer38, each [128*128*32] GGML K-last tiled
};

// Run one DSpine2 draft step (5-layer CLSM backbone + 4x QSP-Bridge + Pass-1 + TailCorrector).
// Writes up to max_out drafted tokens into out_tokens and returns the number written (< 0 on error).
LLAMA_API int32_t llama_dspine_draft_step(
        struct llama_context          * ctx_dft,
        const llama_dspine_step_input * inp,
        llama_token                   * out_tokens,
        int32_t                         max_out);

// Run one batched multi-sequence DSpine2 draft step across n_seqs active sequences in a single
// ggml graph pass (reading draft weights once across all sequences).
// For each b in [0, n_seqs), writes up to max_out_per_seq[b] tokens into out_tokens[b], stores the
// count written into out_counts[b], and optionally writes per-slot top-1 selector probabilities
// into out_probs[b] (if out_probs != nullptr && out_probs[b] != nullptr).
// When n_seqs == 1, routes directly to llama_dspine_draft_step() with zero overhead.
// Returns n_seqs on success, or < 0 on fatal error.
LLAMA_API int32_t llama_dspine_draft_batch(
        struct llama_context          * ctx_dft,
        int32_t                         n_seqs,
        const llama_dspine_step_input * inps,
        llama_token                  ** out_tokens,
        const int32_t                 * max_out_per_seq,
        int32_t                       * out_counts,
        float                        ** out_probs);

// Debug parity readback (valid after llama_dspine_draft_step with inp->capture_debug = true)
LLAMA_API const float * llama_dspine_get_debug_h_raw    (const struct llama_context * ctx_dft, size_t * out_n);
LLAMA_API const float * llama_dspine_get_debug_p1_logits(const struct llama_context * ctx_dft, size_t * out_n);

// Per-slot top-1 selector probabilities from the most recent llama_dspine_draft_step()
// (normalized over the top-k selector candidates; 1.0f fallback when selector is bypassed).
LLAMA_API const float * llama_dspine_get_last_probs     (const struct llama_context * ctx_dft, size_t * out_n);

// Target QSA indexer top-k cell index capture (for DSpine2 long-context L_c > 2048 CLSM QSA readers).
// When enabled on target QSA layers (e.g. 23, 27, 31, 35, 39), captures the sparse indexer top-k
// KV cell IDs for output rows whenever sparse QSA runs (returns nullptr with *out_width=0 in dense mode).
LLAMA_API void            llama_set_qsa_topk_capture(struct llama_context * ctx, uint32_t lid, bool enable);
LLAMA_API const int32_t * llama_get_qsa_topk_ith    (struct llama_context * ctx, uint32_t lid, int32_t i, uint32_t * out_width);

// Query effective Walsh-Hadamard KV cache rotation matrix dimensions (0 when disabled).
LLAMA_API void llama_kv_attn_rot_dims(const struct llama_context * ctx, int32_t * out_rot_k, int32_t * out_rot_v);
