#include "speculative-internal.h"

#include "sampling.h"
#include "../src/llama-dflash-fused-plan.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <unordered_set>
#include <vector>

namespace {

// DFlash: block-diffusion drafting with a draft-side KV cache injection
struct common_speculative_impl_draft_dflash : public common_speculative_impl {
    // G2-A4 freezes the confidence truncation off (p_min == 0): a fixed-size block with a
    // truncated candidate list would desync the proposal count from the block layout.
    bool p_min_is_greedy() const { return params.p_min == 0.0f; }

    common_params_speculative_draft params;

    llama_batch batch;        // noise tokens
    llama_batch batch_inject; // target features for KV cache injection

    std::vector<common_sampler_ptr> smpls;

    int32_t n_embd_dec = 0;  // draft hidden size
    int32_t n_embd_enc = 0;  // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;  // target model hidden size

    int32_t     block_size    = 0;
    llama_token mask_token_id = 0;

    bool is_mrope = false;

    // draft-dspark: the draft carries a Markov head and uses an anchor-first block layout
    int32_t selector_top_k = 0;
    const bool is_dspark;

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // scratch buffer for concatenated target features [n_tokens, n_embd_enc]
    std::vector<float> features_buf;

    // dynamic adaptive speculative length / confidence state (non-A4 DFlash2 / DSpark)
    common_speculative_adaptive_config              adapt_cfg;
    std::vector<common_speculative_adaptive_state>  adapt_state;
    std::vector<common_speculative_step_plan>       adapt_plan;

    // Intra-step entropy-adaptive verify length (LLAMA_SPEC_ADAPTIVE_LEN, default OFF)
    common_speculative_adaptive_len_config          adapt_len_cfg;
    common_speculative_adaptive_len_stats           adapt_len_stats;

    // MoE I/O-aware online adaptive speculative depth controller (LLAMA_SPEC_IO_ADAPTIVE, default ON for MoE)
    common_speculative_io_adaptive_config io_adapt_cfg;
    common_speculative_io_tracker         io;

    // Zero-cost prompt N-gram pre-matcher (LLAMA_SPEC_NGRAM_PREMATCH, default OFF)
    common_speculative_ngram_config                 ngram_cfg;
    std::vector<common_speculative_ngram_state>     ngram_state;
    std::vector<uint8_t>                            ngram_last_step;

    // Conditional Dynamic DDTree (LLAMA_SPEC_DDTREE, default OFF)
    common_speculative_ddtree_config                ddtree_cfg;
    bool                                            ddtree_active = false;
    common_speculative_ddtree_stats                 ddtree_stats;

    // per-instance cached env flags (evaluated once in constructor, avoiding per-step getenv)
    bool use_fused_inject_cfg     = true;
    bool defer_process_cfg        = true;
    bool fused_inject_denoise_cfg = false;

    struct pending_inject_state {
        std::vector<float>     features;
        std::vector<llama_pos> pos;
        int32_t                n_inj = 0;
        void clear() {
            n_inj = 0;
            features.clear();
            pos.clear();
        }
    };
    std::vector<pending_inject_state> pending_inject;
    std::vector<bool>                 seq_begun;

    // Flushes any deferred target-feature injection rows into ctx_dft via standalone
    // fused_inject decode. Always clears pending_inject[seq_id] so a failed flush
    // never leaves stale state blocking a follow-up retry.
    bool flush_pending_inject(llama_seq_id seq_id) {
        if (seq_id < 0 || seq_id >= (llama_seq_id) pending_inject.size()) {
            return true;
        }
        auto & pend = pending_inject[(size_t) seq_id];
        if (pend.n_inj <= 0) {
            return true;
        }
        const int32_t n_inj = pend.n_inj;
        llama_batch flush_b = batch_inject;
        flush_b.n_tokens    = n_inj;
        flush_b.embd        = pend.features.data();
        for (int32_t j = 0; j < n_inj; ++j) {
            const llama_pos p = pend.pos[(size_t) j];
            flush_b.pos[j] = p;
            if (is_mrope) {
                for (int32_t axis = 1; axis < 4; ++axis) {
                    flush_b.pos[axis * n_inj + j] = (axis == 3 ? 0 : p);
                }
            }
            flush_b.n_seq_id[j]  = 1;
            flush_b.seq_id[j][0] = seq_id;
            flush_b.logits[j]    = false;
        }
        struct fused_inject_guard {
            llama_context * ctx;
            ~fused_inject_guard() { llama_dflash_set_fused_inject(ctx, false); }
        } guard{ params.ctx_dft };
        llama_dflash_set_fused_inject(params.ctx_dft, true);
        const int32_t rc = llama_decode(params.ctx_dft, flush_b);
        pend.clear();
        if (rc != 0) {
            ctx_guard_suspended[seq_id] = true;
            llama_memory_seq_rm(llama_get_memory(params.ctx_dft), seq_id, -1, -1);
            LOG_WRN("%s: deferred fused_inject flush failed rc=%d (seq=%d, n_inj=%d), suspending draft\n",
                    __func__, rc, (int) seq_id, (int) n_inj);
            return false;
        }
        return true;
    }

    // per-seq guard: true once sequence exceeds draft safe context and falls back to target-only decoding
    std::vector<bool> ctx_guard_suspended;

    // -----------------------------------------------------------------------
    // G2-A4 (draft-pool) state
    // -----------------------------------------------------------------------
    struct a4_seq_state {
        int32_t last_accepted = -1; // accepted drafts of the last verify (-1 = none yet)
        int32_t last_n_draft  = 0;  // drafts proposed in the last cycle (may be < proposal_k when the budget/ctx is tight)
        bool    have_pool     = false;
        bool    pool_from_target = false; // true if the pool logits came from the target aux head

        std::vector<int32_t> pool_first;  // [pool_size] vocab ids, first-candidate pool
        std::vector<int32_t> pool_shared; // [pool_size] vocab ids, shared 2nd/3rd pool

        // draft post-norm hidden of the lookahead rows, [aux_rows * n_embd_dec], row-major
        std::vector<float> aux_hidden;
    };

    int32_t a4_block_rows  = 0;
    int32_t a4_proposal_k  = 0;
    int32_t a4_head_k      = 0;
    int32_t a4_aux_rows    = 0;
    int32_t a4_pool_size   = 0;
    bool    a4_armed       = false;

    std::vector<a4_seq_state> a4;

    // cycle statistics (prototype observability: proves the pool/full switching happens)
    // T13 consumes the LLAMA_SPEC_A4_STATS=1 per-cycle lines:
    //   A4STAT seq=.. cycle=.. mode=pool|full n_draft=.. a_k=.. committed=.. trunc=.. src=target|draft
    bool    a4_stats = false;
    bool    a4_timing = false;           // LLAMA_SPEC_A4_TIMING=1: per-cycle stage timings (A4TIME lines)
    int64_t a4_n_pool_cycles = 0;
    int64_t a4_n_full_cycles = 0;
    int64_t a4_n_pool_target = 0;        // pool cycles whose logits came from the target aux head
    int64_t a4_n_trunc_cycles = 0;       // cycles where the caller truncated the draft (budget/ctx)
    int64_t a4_n_valid_cycles = 0;       // completed, non-truncated verify cycles
    int64_t a4_n_empty_cycles = 0;       // cycles that produced no proposal and never called accept()
    int64_t a4_sum_a_valid   = 0;        // accepted tokens, only for non-truncated cycles
    std::vector<int64_t> a4_hist_a_k;    // [proposal_k+1]
    std::vector<int64_t> a4_hist_n_draft;// [proposal_k+1]
    // pending per-cycle record, filled by draft() and emitted by accept() (which gets a_k)
    int64_t a4_last_pool_us = 0;         // pool construction (aux logits read + top-k), set by a4_prepare

    // Per-instance snapshot of MobiInfer common/ speculative runtime knobs.
    common_runtime_config rt_cfg;

    // ---- task-22 roadmap knobs (both default OFF) -------------------------------------------
    // (1a) LLAMA_A4_RESYNC_AFTER_REJECT=1: after an all-reject cycle (last_accepted == 0) emit no
    //      proposals for the next cycle, so that the next commit is decided by a 1-row decode
    //      (numerically identical to the plain sync decode).
    // (2)  LLAMA_A4_GUARD_TAU=<float>: read the target's verify-row margins (already on the host) and
    //      if min(top1-top2) over rows 0..3 is below tau, emit no proposals this cycle and force a
    //      full (no-pool) draft next cycle. tau = 0 disables the guard.
    bool a4_resync_after_reject() const { return rt_cfg.a4_resync_after_reject; }
    bool a4_guard_log() const           { return rt_cfg.a4_guard_log; }
    float a4_guard_tau() const          { return rt_cfg.a4_guard_tau; }
    bool a4_allow_htp_pool() const      { return rt_cfg.a4_allow_htp_pool; }

    int64_t a4_last_nospec_cycle = -100; // last cycle where we emitted 0 proposals (anti-stickiness)
    bool a4_guard_force_full = false;    // pending full request for the NEXT draft(), set by the guard
    bool a4_force_full_cycle = false;    // effective full request for THIS draft(), consumed from the pending flag
    bool a4_guard_unsafe     = false;    // set by the guard for THIS cycle (emit no proposals)
    bool a4_warned_htp_pool  = false;    // instance-local warning throttle (no cross-context races)
    bool a4_warned_htp_env   = false;    // invalid LLAMA_A4_ALLOW_HTP_POOL value warned once
    bool a4_warned_aux_logits = false;   // instance-local warning throttle
    bool a4_have_verify      = false;    // a target verify batch with output rows was processed
    std::vector<int32_t> a4_verify_rows; // batch token indices that actually have logits this verify
    int64_t a4_last_draft_end_us = 0;    // end of the previous draft(): the next entry measures the caller gap
    // per-mode cumulative stage sums for the A4TIME means
    int64_t a4tm_n_pool = 0, a4tm_n_full = 0;
    int64_t a4tm_draft_pool = 0, a4tm_draft_full = 0;
    int64_t a4tm_target_pool = 0, a4tm_target_full = 0;
    int64_t a4tm_pool_us_sum = 0, a4tm_aux_pool = 0, a4tm_aux_full = 0, a4tm_full_us_sum = 0;
    std::vector<int32_t> a4_pend_mode;     // [n_seq]
    std::vector<int32_t> a4_pend_ndraft;   // [n_seq] proposals produced by draft()
    std::vector<int32_t> a4_pend_verified; // [n_seq] proposals actually sent to the verifier

    int32_t a4_n_vocab = 0;              // target vocab size (pool ids / aux logits width)
    bool    a4_htp = false;              // HTP backend: the pool graph has a known divergence
    bool    a4_ctx_armed = false;        // the borrowed contexts were modified (needs restore)
    std::vector<float>   a4_merged_buf;  // [n_vocab] per-token max scratch

    // Reusable per-draft() sequence bookkeeping vectors (avoid 4 heap allocs per speculative step).
    std::vector<int32_t> draft_i_block_beg;
    std::vector<int32_t> draft_n_block;
    std::vector<int32_t> draft_a4_block_idx;
    std::vector<uint8_t> draft_a4_pool_mode;

    bool a4_active() const { return a4_armed; }

    common_speculative_impl_draft_dflash(const common_params_speculative & params, uint32_t n_seq,
            common_speculative_type type = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)
        : common_speculative_impl(type, n_seq)
        , params(params.draft)
        , is_dspark(type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK)
        , rt_cfg(common_runtime_config::from_env())
    {
        // If anything below throws after the A4 arm touched the borrowed contexts, undo it before
        // the object is considered constructed (the destructor will not run in that case).
        struct a4_arm_guard {
            common_speculative_impl_draft_dflash * self;
            bool committed = false;
            ~a4_arm_guard() {
                if (!committed) {
                    self->a4_restore_contexts();
                }
            }
        } a4_guard{this};

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "DFlash requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        // Validate A4 model eligibility before touching target_layer_ids: a plain GGUF paired
        // with draft-dspark must fail with a diagnostic, not a GGML_ASSERT during construction.
        if (this->params.a4()) {
            if (!is_dspark) {
                throw std::invalid_argument("G2-A4 (--spec-block-rows > 0) requires the DSpark Markov head");
            }
            if (!llama_dflash_a4_supported(ctx_dft)) {
                throw std::invalid_argument("G2-A4: the draft model did not load DSpark Markov weights "
                        "(a plain GGUF/DFlash model cannot run the pool chain)");
            }
        }

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        if (target_layer_ids_n == 0) {
            throw std::invalid_argument("DFlash draft model has no target_layer_ids metadata "
                    "(not a DFlash/DSpark draft)");
        }
        if (this->params.a4()) {
            const int32_t n_layer_tgt = common_a4_target_layer_limit(model_tgt);
            for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
                const int32_t id = target_layer_ids[k];
                if (id < 0 || id >= n_layer_tgt) {
                    throw std::invalid_argument("G2-A4: draft target_layer_ids[" + std::to_string(k) +
                            "]=" + std::to_string(id) + " is outside target layer range [0, " +
                            std::to_string(n_layer_tgt) + ") - the draft does not match this target");
                }
            }
        }

        n_embd_tgt    = llama_model_n_embd(model_tgt);
        n_embd_dec    = llama_model_n_embd(model_dft);
        n_embd_enc    = (int32_t) target_layer_ids_n * n_embd_tgt;

        selector_top_k = llama_model_dflash_selector_top_k(model_dft);
        if (selector_top_k && is_dspark) {
            throw std::invalid_argument("DFlash2 requires the dflash speculative type");
        }

        // read the trained block size from GGUF metadata. Keep causal_attn=false
        // by default because Hexagon HTP DFlash2 attention currently drops ~12 pp
        // when causal_attn=true; opt in via LLAMA_DFLASH_CAUSAL=1 for diagnostics.
        block_size = 16;
        bool causal_attn = false;
        {
            char buf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.block_size", buf, sizeof(buf)) >= 0) {
                int32_t parsed_bs = 0;
                if (common_runtime_config::parse_i32_env(buf, parsed_bs) && parsed_bs > 0) {
                    block_size = parsed_bs;
                }
            }
            if (rt_cfg.dflash_causal) {
                if (llama_model_meta_val_str(model_dft, "dflash.attention.causal", buf, sizeof(buf)) >= 0) {
                    causal_attn = std::strcmp(buf, "true") == 0 || std::strcmp(buf, "1") == 0;
                }
            }
        }
        mask_token_id = llama_vocab_mask(llama_model_get_vocab(model_dft));

        LOG_INF("%s: adding speculative implementation '%s'\n", __func__, common_speculative_type_to_str(type).c_str());
        LOG_INF("%s: - n_max=%d, n_min=%d, p_min=%.2f\n", __func__, this->params.n_max, this->params.n_min, this->params.p_min);
        LOG_INF("%s: - block_size=%d, causal_attn=%d, mask_token_id=%d, n_extract=%u\n",
                __func__, block_size, causal_attn ? 1 : 0, mask_token_id, target_layer_ids_n);
        if (const std::string cfg_summary = rt_cfg.format_summary(); !cfg_summary.empty()) {
            LOG_INF("[spec-cfg] %s\n", cfg_summary.c_str());
        }

        // DFlash input is [id_last, <mask> * (block_size-1)]: in-place denoising yields at most
        // block_size-1 draft tokens, DSpark yield a full block_size draft tokens
        const int32_t n_draft_max = is_dspark ? block_size : block_size - 1;
        if (this->params.n_max > n_draft_max || this->params.n_min > n_draft_max) {
            LOG_WRN("%s: requested draft size (n_max=%d, n_min=%d) exceeds the trained block size %d -- clamping to %d\n",
                    __func__, this->params.n_max, this->params.n_min, block_size, n_draft_max);
            this->params.n_max = std::min(this->params.n_max, n_draft_max);
            this->params.n_min = std::min(this->params.n_min, n_draft_max);
        }

        // -------------------------------------------------------------------
        // G2-A4 (draft-pool): split of the runtime knobs
        //   block_rows=7 [anchor, MASK x 6] / proposal_k=3 / head_k=3 / aux_rows=3,
        //   pool_size=256. The block is decoded in a single ubatch and only the first
        //   proposal_k rows are read as candidates.
        // -------------------------------------------------------------------
        if (this->params.a4()) {
            if (!p_min_is_greedy()) {
                throw std::invalid_argument("G2-A4 fixes p_min = 0 (confidence truncation is frozen off)");
            }
            if (n_embd_dec != n_embd_tgt) {
                throw std::invalid_argument("G2-A4: aux hidden needs the draft hidden size == target n_embd");
            }
            if (n_seq != 1 || llama_n_seq_max(ctx_dft) != 1) {
                throw std::invalid_argument("G2-A4: the draft-pool arm supports exactly one drafting "
                        "sequence (use --parallel 1)");
            }

            char arch_tgt[64] = {};
            if (llama_model_meta_val_str(model_tgt, "general.architecture", arch_tgt, sizeof(arch_tgt)) < 0 ||
                std::strcmp(arch_tgt, "qwen35moe") != 0) {
                throw std::invalid_argument(std::string("G2-A4: the aux head is only implemented for the "
                        "qwen35moe target graph (target arch = ") + arch_tgt + ")");
            }

            const int32_t n_vocab_tgt = (int32_t) llama_vocab_n_tokens(llama_model_get_vocab(model_tgt));
            const int32_t n_vocab_dft = (int32_t) llama_vocab_n_tokens(llama_model_get_vocab(model_dft));
            if (n_vocab_tgt != n_vocab_dft) {
                throw std::invalid_argument("G2-A4: target and draft vocab sizes must be identical "
                        "(the target pool ids are used verbatim in the draft gathers): " +
                        std::to_string(n_vocab_tgt) + " != " + std::to_string(n_vocab_dft));
            }

            // Resolve the final shape before validating it. In particular, clamp block_rows to the
            // trained block size FIRST and derive aux_rows from that final value, otherwise a
            // clamped block can pass validation with stale derived dimensions.
            const int32_t block_rows = std::min(this->params.block_rows, n_draft_max);
            if (block_rows != this->params.block_rows) {
                LOG_WRN("%s: A4 block_rows=%d exceeds the trained block size %d -- clamping to %d\n",
                        __func__, this->params.block_rows, n_draft_max, block_rows);
            }

            // The raw shape was already validated during argument parsing / need_n_rs_seq; resolve
            // it again against the *clamped* trained block size. Both paths use the same helper, so
            // proposal/head/aux and the 2*head_k test cannot drift apart.
            common_a4_shape shape;
            try {
                shape = common_a4_resolve_shape(this->params, block_rows, this->params.n_max);
            } catch (const std::invalid_argument & err) {
                throw std::invalid_argument(std::string("G2-A4 invalid shape after block clamp: ") + err.what());
            }
            const int32_t proposal_k = shape.proposal_k;
            const int32_t head_k     = shape.head_k;
            const int32_t aux_rows   = shape.aux_rows;
            const int32_t pool_size  = this->params.pool_size;

            auto invalid = [&](const char * why) {
                throw std::invalid_argument(std::string("G2-A4 invalid shape (") +
                        "block_rows=" + std::to_string(block_rows) +
                        ", proposal_k=" + std::to_string(proposal_k) +
                        ", head_k=" + std::to_string(head_k) +
                        ", aux_rows=" + std::to_string(aux_rows) + "): " + why);
            };
            if (aux_rows > LLAMA_MAX_AUX_ROWS) {
                invalid("aux_rows exceeds LLAMA_MAX_AUX_ROWS");
            }
            if (pool_size > n_embd_dec) {
                invalid("pool larger than n_embd cannot be published");
            }
            if (pool_size > n_vocab_tgt) {
                invalid("pool larger than the vocabulary (pool ids would be out of range)");
            }

            a4_block_rows = block_rows;
            a4_proposal_k = proposal_k;
            a4_head_k     = head_k;
            a4_aux_rows   = aux_rows;
            a4_pool_size  = pool_size;

            // n_max is the legacy "candidate count"; keep it aligned with proposal_k
            this->params.n_max = a4_proposal_k;
            this->params.n_min = std::min(this->params.n_min, a4_proposal_k);

            a4_armed = true;

            // The real A4 arm builds the pool from the target aux head logits (T10). The former
            // DEV ONLY draft-logits fallback is no longer available because the A4 full head only
            // covers head_k rows; warn if explicitly requested.
            const bool dev_pool_requested =
                this->params.pool_src == COMMON_SPECULATIVE_POOL_SRC_DRAFT ||
                (this->params.pool_src == COMMON_SPECULATIVE_POOL_SRC_AUTO && rt_cfg.dspark_a4_dev_pool);
            if (dev_pool_requested) {
                LOG_WRN("%s: G2-A4: the DEV ONLY draft-logits pool source is no longer available "
                        "(the full head only covers head_k rows) - using the target aux channel\n", __func__);
            }

            a4.resize(n_seq);
            for (auto & s : a4) {
                s.pool_first .assign(a4_pool_size, 0);
                s.pool_shared.assign(a4_pool_size, 0);
                s.aux_hidden.assign((size_t) a4_aux_rows * n_embd_dec, 0.0f);
            }
            a4_n_vocab = (int32_t) llama_vocab_n_tokens(llama_model_get_vocab(model_tgt));
            a4_htp = common_speculative_model_is_htp(model_tgt) || common_speculative_model_is_htp(model_dft);
            if (!rt_cfg.a4_allow_htp_pool_raw.empty() && !rt_cfg.a4_allow_htp_pool && !a4_warned_htp_env) {
                a4_warned_htp_env = true;
                LOG_WRN("%s: LLAMA_A4_ALLOW_HTP_POOL='%s' is not exactly '1' - HTP pool stays "
                        "disabled\n", __func__, rt_cfg.a4_allow_htp_pool_raw.c_str());
            }
            a4_merged_buf.assign(a4_n_vocab, 0.0f);

            a4_stats  = rt_cfg.spec_a4_stats;
            a4_timing = rt_cfg.spec_a4_timing;
            a4_hist_a_k    .assign(a4_proposal_k + 1, 0);
            a4_hist_n_draft.assign(a4_proposal_k + 1, 0);
            a4_pend_mode    .assign(n_seq, 0);
            a4_pend_ndraft  .assign(n_seq, -1);
            a4_pend_verified.assign(n_seq, -1);
            if (a4_stats) {
                LOG_INF("%s: G2-A4 per-cycle stats enabled (LLAMA_SPEC_A4_STATS)\n", __func__);
            }

            LOG_INF("%s: G2-A4 draft-pool arm: n_rs_seq=%u (LLAMA_A4_RS_SEQ override = %s)\n", __func__,
                    llama_n_rs_seq(ctx_tgt), rt_cfg.a4_rs_seq_present ? rt_cfg.a4_rs_seq_raw.c_str() : "-");
            LOG_INF("%s: G2-A4 draft-pool arm: block_rows=%d proposal_k=%d head_k=%d aux_rows=%d pool_size=%d mode=%s src=%s\n",
                    __func__, a4_block_rows, a4_proposal_k, a4_head_k, a4_aux_rows, a4_pool_size,
                    this->params.pool_mode == COMMON_SPECULATIVE_POOL_MODE_POOL ? "pool" :
                    this->params.pool_mode == COMMON_SPECULATIVE_POOL_MODE_FULL ? "full" : "auto",
                    this->params.pool_src  == COMMON_SPECULATIVE_POOL_SRC_TARGET ? "target" :
                    this->params.pool_src  == COMMON_SPECULATIVE_POOL_SRC_DRAFT  ? "draft(DEV ONLY)" : "auto");

            llama_dflash_a4_arm(ctx_dft, a4_pool_size, a4_head_k, a4_aux_rows, a4_block_rows);
            a4_ctx_armed = true;

            // reserve the aux rows on the target context (T10)
            llama_set_aux_head(ctx_tgt, (uint32_t) a4_aux_rows);

            // T20 (device top-k over the aux rows) is a measured **NO-GO** on the phone: the HTP
            // TOP_K whole-row select/sort moves the cost into the target decode
            // (dev-host per-pair +1.4/+4.7/+2.2/+5.4/+6.7/+9.9 ms => +5.05 +- 3.25 ms/cycle,
            //  target_us +4.88, pool_us -1.54, total +3.45) - it does NOT pay for the 3 MB D2H it
            // removes. Default is therefore the host top-k path; the device channel stays behind an
            // explicit opt-in for reproduction only.
            const bool aux_topk_dev  = rt_cfg.aux_topk_dev;
            const bool aux_topk_host = rt_cfg.aux_topk_host; // legacy override: force the host path
            // the device channel is only defined for 3 aux rows and k <= 4096 - anything else must
            // explicitly fall back to the host F32 channel instead of hitting the setter assert
            const bool dev_topk_supported = a4_aux_rows == 3 && a4_pool_size <= 4096;
            const bool use_dev_topk = aux_topk_dev && !aux_topk_host && dev_topk_supported;
            if (aux_topk_dev && !aux_topk_host && !dev_topk_supported) {
                LOG_WRN("%s: G2-A4: LLAMA_AUX_TOPK_DEV ignored (aux_rows=%d, pool_size=%d; the "
                        "device channel needs aux_rows == 3 and k <= 4096) - using host top-k\n",
                        __func__, a4_aux_rows, a4_pool_size);
            }
            if (use_dev_topk) {
                llama_set_aux_top_k(ctx_tgt, (uint32_t) a4_pool_size);
            }
            LOG_INF("%s: G2-A4 pool source: %s (top_k channel = %u)\n", __func__,
                    use_dev_topk ? "device top-k ids+vals [T20 NO-GO, opt-in]" : "host top-k over F32 aux logits (default)",
                    llama_n_aux_top_k(ctx_tgt));

            if (a4_htp) {
                LOG_WRN("%s: G2-A4: HTP backend detected - the pool graph has an unexplained output "
                        "divergence there, so pool cycles fall back to the full-vocab head "
                        "(set LLAMA_A4_ALLOW_HTP_POOL=1 only for experiments)\n", __func__);
            }
        }

        batch        = llama_batch_init(llama_n_batch(ctx_dft), 0,          n_seq);
        batch_inject = llama_batch_init(llama_n_batch(ctx_dft), n_embd_dec, n_seq);

        // embd batches on an M-RoPE draft need 4 position rows per token
        is_mrope = llama_model_rope_type(model_dft) == LLAMA_ROPE_TYPE_MROPE;
        if (is_mrope) {
            free(batch_inject.pos);
            batch_inject.pos = (llama_pos *) malloc(sizeof(llama_pos) * 4 * llama_n_batch(ctx_dft));
        }

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 1;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(model_dft, sparams));
        }

        // turn on extraction of the target layers' input embeddings
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
        }
        llama_sched_reserve(ctx_tgt);

        // A4 publishes aux hidden / z through the pre-norm channel for *all* block rows, but the copy
        // length of the masked mode is n_outputs (only the head_k rows request logits) -> use the
        // unmasked mode for A4 so every block row shows up in the channel.
        llama_set_embeddings_pre_norm(ctx_dft, true, /*masked*/ !a4_armed && !selector_top_k);
        llama_set_causal_attn(ctx_dft, causal_attn);
        llama_sched_reserve(ctx_dft);

        // Cache per-instance runtime flags once at construction time.
        use_fused_inject_cfg = !rt_cfg.q4_rs_rows && rt_cfg.dflash_fused_inject;
        defer_process_cfg    = rt_cfg.dflash_defer_process;
        // Only a standalone DFlash-2 selector receives accepted rows here.
        // A second speculator (e.g. n-gram) can force pre-verification processing.
        fused_inject_denoise_cfg = rt_cfg.dflash_fused_inject_denoise && use_fused_inject_cfg &&
                                  selector_top_k > 0 && n_seq == 1 && params.types.size() == 1 && can_defer_process();
        pending_inject.resize(n_seq);
        seq_begun.assign(n_seq, false);

        // Resolve MoE I/O-aware adaptive speculative depth config first so unified
        // LLAMA_SPEC_DEPTH_MODE (auto|io|legacy|off) governs both outer controllers cleanly.
        io_adapt_cfg = common_speculative_resolve_io_adaptive_config();
        if (a4_armed || this->params.n_max < 1) {
            io_adapt_cfg.enabled = false;
        }

        // Configure dynamic adaptive speculative length controller (non-A4 DFlash2 / DSpark).
        bool adapt_on = this->params.adaptive;
        if (rt_cfg.spec_adaptive >= 0) {
            adapt_on = rt_cfg.spec_adaptive != 0;
        }
        if (io_adapt_cfg.depth_mode_explicit) {
            if (io_adapt_cfg.depth_mode == COMMON_SPEC_DEPTH_MODE_LEGACY) {
                adapt_on = true;
            } else if (io_adapt_cfg.depth_mode == COMMON_SPEC_DEPTH_MODE_OFF) {
                adapt_on = false;
            }
        }
        adapt_cfg.enabled     = adapt_on && !a4_armed && this->params.n_max >= 2;
        adapt_cfg.n_max_cap   = std::max<int32_t>(1, this->params.n_max);
        adapt_cfg.n_base      = this->params.n_base > 0
            ? std::clamp(this->params.n_base, 1, adapt_cfg.n_max_cap)
            : adapt_cfg.n_max_cap;
        adapt_cfg.n_min_adapt = std::min<int32_t>(3, adapt_cfg.n_base);
        adapt_cfg.p_min_base  = this->params.p_min;
        adapt_cfg.p_min_low   = std::max(this->params.p_min, selector_top_k ? 0.25f : 0.40f);
        adapt_cfg.p_min_ext   = this->params.p_min_ext >= 0.0f
            ? this->params.p_min_ext
            : (selector_top_k ? 0.40f : 0.45f);
        adapt_state.resize(n_seq);
        adapt_plan.resize(n_seq);
        for (auto & st : adapt_state) {
            st.reset(adapt_cfg);
        }
        if (adapt_cfg.enabled) {
            LOG_INF("%s: - adaptive spec enabled: n_min=%d, n_base=%d, n_max_cap=%d, p_min_base=%.2f, p_min_low=%.2f, p_min_ext=%.2f\n",
                    __func__, adapt_cfg.n_min_adapt, adapt_cfg.n_base, adapt_cfg.n_max_cap,
                    adapt_cfg.p_min_base, adapt_cfg.p_min_low, adapt_cfg.p_min_ext);
        }

        // Configure intra-step entropy-adaptive verify length (non-A4 DFlash2 / DSpark, default OFF).
        adapt_len_cfg = common_speculative_resolve_adaptive_len_config();
        if (a4_armed || this->params.n_max < 2) {
            adapt_len_cfg.enabled = false;
        }
        if (adapt_len_cfg.enabled) {
            LOG_INF("%s: - entropy-adaptive verify length enabled: min_draft=%d, max_draft=%d, p_surv_min=%.3f, row_cost=%.3f, buckets=0x%x\n",
                    __func__, adapt_len_cfg.min_draft, adapt_len_cfg.effective_max_draft(this->params.n_max),
                    (double) adapt_len_cfg.effective_p_surv_min(), (double) adapt_len_cfg.effective_row_cost_ratio(),
                    adapt_len_cfg.allowed_k_mask);
        }

        // Initialize MoE I/O-aware adaptive speculative depth state (complete no-op on non-MoE models).
        const int32_t n_tgt_expert = llama_model_n_expert(llama_get_model(this->params.ctx_tgt));
        io.init(n_seq, n_tgt_expert);
        common_speculative_log_io_adaptive_init(__func__, this->params.ctx_tgt, io_adapt_cfg);

        // Configure zero-cost prompt N-gram pre-matcher (non-A4 DFlash2 / DSpark, default OFF).
        ngram_cfg = common_speculative_resolve_ngram_prematch_config();
        if (a4_armed || this->params.n_max < 1) {
            ngram_cfg.enabled = false;
        }
        ngram_state.resize(n_seq);
        ngram_last_step.assign(n_seq, 0);
        common_speculative_log_ngram_init(__func__, ngram_cfg);

        // Configure Stage-3 Conditional Dynamic DDTree (default OFF, gated on LLAMA_SPEC_DDTREE=1).
        ddtree_cfg = common_speculative_resolve_ddtree_config(this->params);
        if (ddtree_cfg.enabled) {
            if (a4_armed) {
                LOG_WRN("%s: LLAMA_SPEC_DDTREE=1 ignored because G2-A4 pool mode is active\n", __func__);
            } else if (!selector_top_k) {
                LOG_WRN("%s: LLAMA_SPEC_DDTREE=1 requested on non-selector draft model; keeping linear chain drafting\n",
                        __func__);
            } else if (common_speculative_ddtree::can_use_single_seq_tree(
                    model_tgt, ctx_tgt, ddtree_cfg.effective_max_rows())) {
                ddtree_active = true;
                if (adapt_len_cfg.enabled) {
                    LOG_INF("%s: LLAMA_SPEC_DDTREE=1 + LLAMA_SPEC_ADAPTIVE_LEN=1 both set; "
                            "DDTree takes precedence on DFlash2 steps (adaptive-len bypassed during tree expansion)\n",
                            __func__);
                }
                LOG_INF("%s: - DFlash2 DDTree active: max_rows=%d, temp=%.2f, top_k=%d, max_depth=%d, min_prob=%.3f\n",
                        __func__, ddtree_cfg.effective_max_rows(), (double) ddtree_cfg.effective_temp(),
                        ddtree_cfg.effective_top_k(), ddtree_cfg.effective_max_depth(),
                        (double) ddtree_cfg.min_cum_prob);
            }
        }
        ctx_guard_suspended.assign(n_seq, false);

        a4_guard.committed = true;
    }

    // Undo everything the A4 arm changed on the borrowed target/draft contexts. Called both from
    // the destructor and from the constructor's failure path, so a failed arm cannot leave the
    // target with the aux LM-head shape or the device top-k channel configured.
    void a4_restore_contexts() {
        if (!a4_ctx_armed) {
            return;
        }
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        if (ctx_tgt != nullptr) {
            // top_k first: it may still hold host buffers tied to the aux row count
            llama_set_aux_top_k(ctx_tgt, 0);
            llama_set_aux_head (ctx_tgt, 0);
        }
        if (ctx_dft != nullptr) {
            llama_dflash_a4_disarm(ctx_dft);
            // restore the legacy masked pre-norm channel (A4 had switched it to unmasked)
            llama_set_embeddings_pre_norm(ctx_dft, true, true);
        }
        a4_ctx_armed = false;
    }

    ~common_speculative_impl_draft_dflash() override {
        // emit the summary of the trailing (partial) 8-cycle batch, otherwise a short run that
        // stops between two summary points would report nothing
        if (a4_armed && a4_stats) {
            const int64_t n_cycles = a4_n_pool_cycles + a4_n_full_cycles;
            if (n_cycles > 0 && n_cycles % 8 != 0) {
                a4_emit_summary(n_cycles);
            }
        }
        a4_restore_contexts();

        llama_batch_free(batch);
        llama_batch_free(batch_inject);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        // An empty begin follows KV removal or replacement in the server.
        // The old rows belong to the previous request, and the next short
        // prefill must be committed before it can be checkpointed.
        if (prompt.empty()) {
            pending_inject[seq_id].clear();
        }
        seq_begun[seq_id] = !prompt.empty();
        adapt_state[seq_id].reset(adapt_cfg);
        io.reset_seq((size_t) seq_id);
        ngram_last_step[seq_id] = 0;
        if (ngram_cfg.enabled) {
            ngram_state[seq_id].reset(ngram_cfg, prompt);
        }

        // Reset all per-request A4 state even for a BOS-only prompt (prompt.size() == 0): the
        // guard/resync/verify-row state must never leak into the next request.
        if (a4_armed) {
            a4_guard_force_full = false;
            a4_force_full_cycle = false;
            a4_guard_unsafe     = false;
            a4_have_verify      = false;
            a4_verify_rows.clear();
            a4_last_nospec_cycle = -100;
            a4_pend_mode    [seq_id] = 0;
            a4_pend_ndraft  [seq_id] = -1;
            a4_pend_verified[seq_id] = -1;
            // discard any pending aux upload / readback from the previous request
            llama_aux_clear_seq(params.ctx_tgt, seq_id);

            // a new generation invalidates the pool and the acceptance history of this sequence
            auto & st = a4[seq_id];
            st.last_accepted  = -1;
            st.have_pool      = false;
            st.pool_from_target = false;
            llama_dflash_a4_set_pool(params.ctx_dft, seq_id,
                    st.pool_first.data(), st.pool_shared.data(), a4_pool_size, -1, false);
            // begin() only resets the pool contents; the preceding prompt/feature decodes are not
            // the A4 draft block, so do not leave the per-decode marker armed.
            llama_dflash_a4_clear_decode(params.ctx_dft);
        }

        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            ctx_guard_suspended[seq_id] = false;
            return;
        }

        // A non-empty begin can follow a short final chunk of this sequence.
        if (pending_inject[seq_id].n_inj > 0 && !flush_pending_inject(seq_id)) {
            return;
        }

        const int32_t safe_ctx = common_speculative_draft_safe_ctx(params.ctx_dft);
        const int32_t block_need = a4_armed ? a4_block_rows : (params.n_max + (is_dspark ? 0 : 1));
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(params.ctx_dft), seq_id);
        if (ctx_guard_suspended[seq_id]) {
            if (N + block_need <= safe_ctx && pos_max >= N - 1) {
                ctx_guard_suspended[seq_id] = false;
            } else {
                return;
            }
        }

        if (pos_max < N - 1) {
            LOG_WRN("%s: ctx_dft pos_max=%d < N-1=%d - process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    __func__, (int) pos_max, N - 1);
        }
    }

    bool finish(llama_seq_id seq_id) override {
        if (!fused_inject_denoise_cfg || seq_id != 0) {
            return true;
        }
        seq_begun[seq_id] = false;
        if (ctx_guard_suspended[seq_id]) {
            return false;
        }
        const auto & pending = pending_inject[seq_id];
        if (pending.n_inj > 0 &&
                pending.pos.back() != llama_memory_seq_pos_max(llama_get_memory(params.ctx_tgt), seq_id)) {
            // A partial rollback invalidates the queued tail. Do not cache it.
            LOG_WRN("%s: deferred DFlash rows do not match the target prefix (seq=%d)\n", __func__, (int) seq_id);
            pending_inject[seq_id].clear();
            return false;
        }
        return flush_pending_inject(seq_id);
    }

    bool process(const llama_batch & batch_in) override {
        return process_rows(batch_in, nullptr);
    }

    bool process_rows(const llama_batch & batch_in, const int32_t * src_rows) override {
        if (batch_in.n_tokens <= 0) {
            return true;
        }

        const bool media_features_enabled = rt_cfg.dspark_media_features;
        // A vision model with mmproj prefills even text prompts as one embedding
        // batch ("route A"). DFlash must process those too, otherwise its KV is
        // never populated during prefill (ctx_dft pos_max == -1) and drafting
        // degrades / llama_decode fails. The injection logic below only uses
        // media_features to pick the M-RoPE position rows, so it is valid for
        // both DFlash and DSpark.
        const bool media_features = media_features_enabled &&
            batch_in.token == nullptr && batch_in.embd != nullptr;
        if (!media_features && (batch_in.token == nullptr || batch_in.embd != nullptr)) {
            return true;
        }

        // Remember which rows of the target verify batch actually requested logits. The next
        // draft() may only query those indices; llama_get_logits_ith() aborts on a valid-looking
        // but non-output index in Debug builds.
        if (a4_armed) {
            a4_record_verify_batch(batch_in);
        }

        const int32_t n_tokens = batch_in.n_tokens;

        // per-seq inclusive batch range (assumes each seq's tokens are contiguous in the batch)
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int32_t k = 0; k < n_tokens; ++k) {
            GGML_ASSERT(batch_in.n_seq_id[k] == 1);
            const llama_seq_id seq_id = batch_in.seq_id[k][0];
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const int32_t n_ubatch = (int32_t) llama_n_ubatch(ctx_dft);
        const int32_t safe_ctx = common_speculative_draft_safe_ctx(ctx_dft);
        const int32_t block_need = a4_armed ? a4_block_rows : (this->params.n_max + (is_dspark ? 0 : 1));

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_beg[seq_id] < 0) {
                continue;
            }
            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;

            llama_pos min_pos = std::numeric_limits<llama_pos>::max();
            llama_pos max_pos = std::numeric_limits<llama_pos>::min();
            for (int32_t k = i_batch_beg[seq_id]; k <= i_batch_end[seq_id]; ++k) {
                if (batch_in.seq_id && batch_in.seq_id[k][0] != seq_id) {
                    continue;
                }
                min_pos = std::min(min_pos, batch_in.pos[k]);
                max_pos = std::max(max_pos, batch_in.pos[k]);
            }
            if (min_pos > max_pos) {
                continue;
            }
            const llama_pos dft_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
            // A failed deferred flush clears the draft KV. A later target suffix
            // cannot rebuild its lost prefix, so wait for a fresh prefill.
            const bool can_resume_from_reset = min_pos == 0 || (dft_pos_max < 0 && !fused_inject_denoise_cfg);
            const bool can_resume_contiguous = (dft_pos_max >= 0 && dft_pos_max + 1 == min_pos);
            if ((can_resume_from_reset || can_resume_contiguous) &&
                ctx_guard_suspended[seq_id] && max_pos + 1 + block_need <= safe_ctx) {
                ctx_guard_suspended[seq_id] = false;
                LOG_INF("[spec] %s seq %d %s at pos %d; resuming speculative decoding\n",
                        is_dspark ? "draft-dspark" : "draft-dflash", (int) seq_id,
                        can_resume_contiguous ? "resumed contiguously" : "restarted",
                        (int) min_pos);
            }
            if (ctx_guard_suspended[seq_id] || max_pos + 1 + block_need > safe_ctx) {
                if (!ctx_guard_suspended[seq_id]) {
                    LOG_WRN("[spec] %s seq %d pos %d (+%d) exceeds draft safe context (%d); "
                            "suspending draft and falling back to lossless target decoding\n",
                            is_dspark ? "draft-dspark" : "draft-dflash",
                            (int) seq_id, (int) max_pos, block_need, safe_ctx);
                    ctx_guard_suspended[seq_id] = true;
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, -1, -1);
                }
                continue;
            }

            for (int32_t offset = 0; offset < n_rows; offset += n_ubatch) {
                const int32_t n_chunk = std::min(n_ubatch, n_rows - offset);

                // gather this chunk's target features, interleaved by extract layer
                features_buf.resize((size_t) n_chunk * n_embd_enc);
                for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
                    const float * layer = llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k]);
                    if (!layer) {
                        LOG_ERR("%s: DFlash target layer %d input not extracted\n", __func__, target_layer_ids[k]);
                        return false;
                    }
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        const int32_t batch_row = i_batch_beg[seq_id] + offset + i;
                        const int32_t feat_row  = src_rows ? src_rows[batch_row] : batch_row;
                        GGML_ASSERT(feat_row >= 0);
                        float       * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                        const float * src = layer + (size_t) feat_row * n_embd_tgt;
                        std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
                    }
                }

                // Fused target-feature encode (fc + output_norm_enc) + KV cache injection in one
                // llama_decode() call, avoiding the separate llama_encode RPC, D2H readback of inp_g,
                // CPU memcpy, and H2D re-upload. Keep the legacy 2-step path when LLAMA_Q4_RS_ROWS=1
                // (diagnostic hash logging needs intermediate inp_g) or LLAMA_DFLASH_FUSED_INJECT=0.
                const bool use_fused_inject = use_fused_inject_cfg;

                if (use_fused_inject) {
                    if (pending_inject[seq_id].n_inj > 0 && !flush_pending_inject(seq_id)) {
                        break;
                    }
                    if (llama_dflash::can_defer_fused_inject(
                            fused_inject_denoise_cfg, seq_begun[(size_t) seq_id],
                            n_seq, a4_armed, media_features,
                            n_chunk, offset, n_rows, pending_inject[(size_t) seq_id].n_inj)) {
                        auto & pend = pending_inject[(size_t) seq_id];
                        pend.n_inj = n_chunk;
                        pend.features.assign(features_buf.data(),
                                features_buf.data() + (size_t) n_chunk * (size_t) n_embd_enc);
                        pend.pos.resize((size_t) n_chunk);
                        for (int32_t i = 0; i < n_chunk; ++i) {
                            pend.pos[(size_t) i] = batch_in.pos[i_batch_beg[seq_id] + offset + i];
                        }
                        continue;
                    }

                    llama_batch fused_batch = batch_inject;
                    fused_batch.n_tokens    = n_chunk;
                    fused_batch.embd        = features_buf.data();

                    for (int32_t i = 0; i < n_chunk; ++i) {
                        const int32_t row = i_batch_beg[seq_id] + offset + i;
                        const llama_pos p = batch_in.pos[row];
                        fused_batch.pos[i] = p;
                        if (is_mrope) {
                            for (int32_t axis = 1; axis < 4; ++axis) {
                                fused_batch.pos[axis * n_chunk + i] = media_features
                                    ? batch_in.pos[axis * n_tokens + row]
                                    : (axis == 3 ? 0 : p);
                            }
                        }
                        fused_batch.n_seq_id[i]  = 1;
                        fused_batch.seq_id[i][0] = seq_id;
                        fused_batch.logits[i]    = false;
                    }

                    struct fused_inject_guard {
                        llama_context * ctx;
                        ~fused_inject_guard() { llama_dflash_set_fused_inject(ctx, false); }
                    } guard{ctx_dft};
                    llama_dflash_set_fused_inject(ctx_dft, true);

                    const int32_t rc = llama_decode(ctx_dft, fused_batch);
                    if (rc != 0) {
                        LOG_WRN("%s: fused llama_decode(ctx_dft) failed rc=%d (seq=%d, n_tokens=%d, offset=%d); "
                                "suspending draft and falling back to lossless target decoding\n",
                                __func__, rc, (int) seq_id, (int) n_chunk, (int) offset);
                        ctx_guard_suspended[seq_id] = true;
                        llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, -1, -1);
                        break;
                    }
                    if (media_features) {
                        LOG_INF("DSpark: fused-injected %d media target-feature rows for seq %d (%d position rows)\n",
                                n_chunk, seq_id, is_mrope ? 4 : 1);
                    }
                    continue;
                }

                // fuse extracted features through DFlash encoder
                // M-RoPE drafts read 4 position rows per token from embd batches, so pass them explicitly
                std::vector<llama_pos> enc_pos;
                if (is_mrope) {
                    enc_pos.resize((size_t) 4 * n_chunk);
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        const int32_t row = i_batch_beg[seq_id] + offset + i;
                        const llama_pos p = batch_in.pos[row];
                        // Embedding media batches carry section-major M-RoPE
                        // coordinates. Text token batches carry one scalar row.
                        for (int32_t axis = 0; axis < 4; ++axis) {
                            enc_pos[axis * n_chunk + i] = media_features
                                ? batch_in.pos[axis * n_tokens + row]
                                : (axis == 3 ? 0 : p);
                        }
                    }
                }

                llama_batch enc_batch = {
                    /*.n_tokens =*/ n_chunk,
                    /*.token    =*/ nullptr,
                    /*.embd     =*/ features_buf.data(),
                    /*.pos      =*/ is_mrope ? enc_pos.data() : nullptr,
                    /*.n_seq_id =*/ nullptr,
                    /*.seq_id   =*/ nullptr,
                    /*.logits   =*/ nullptr,
                };

                int32_t rc = llama_encode(ctx_dft, enc_batch);
                if (rc != 0) {
                    LOG_WRN("%s: llama_encode(ctx_dft) failed rc=%d (seq=%d, n_tokens=%d, offset=%d); "
                            "suspending draft and falling back to lossless target decoding\n",
                            __func__, rc, (int) seq_id, (int) n_chunk, (int) offset);
                    ctx_guard_suspended[seq_id] = true;
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, -1, -1);
                    break;
                }

                const float * inp_g = llama_get_embeddings_pre_norm(ctx_dft);
                GGML_ASSERT(inp_g && "DFlash encoder produced no output.");

                if (rt_cfg.q4_rs_rows) {
                    const auto hash_row = [](const float * data, size_t count) {
                        const auto * bytes = reinterpret_cast<const unsigned char *>(data);
                        uint64_t hash = 14695981039346656037ULL;
                        for (size_t byte = 0; byte < count * sizeof(float); ++byte) {
                            hash = (hash ^ bytes[byte]) * 1099511628211ULL;
                        }
                        return hash;
                    };
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        const int32_t row = i_batch_beg[seq_id] + offset + i;
                        if (batch_in.pos[row] < 271 || batch_in.pos[row] > 768) {
                            continue;
                        }
                        LOG_INF("Q4RSROW seq=%d pos=%d token=%d target_rows=%d enc_rows=%d "
                                "features=%016" PRIx64 " encoded=%016" PRIx64 "\n",
                                seq_id, batch_in.pos[row], batch_in.token ? batch_in.token[row] : -1,
                                n_tokens, n_chunk,
                                hash_row(features_buf.data() + (size_t) i * n_embd_enc, n_embd_enc),
                                hash_row(inp_g + (size_t) i * n_embd_dec, n_embd_dec));
                    }
                }

                // inject the DFlash decoder K/V cache at the tokens' target positions
                batch_inject.n_tokens = n_chunk;
                std::memcpy(batch_inject.embd, inp_g, (size_t) n_chunk * n_embd_dec * sizeof(float));

                for (int32_t i = 0; i < n_chunk; ++i) {
                    const int32_t row = i_batch_beg[seq_id] + offset + i;
                    const llama_pos p = batch_in.pos[row];
                    batch_inject.pos[i] = p;
                    if (is_mrope) {
                        for (int32_t axis = 1; axis < 4; ++axis) {
                            batch_inject.pos[axis * n_chunk + i] = media_features
                                ? batch_in.pos[axis * n_tokens + row]
                                : (axis == 3 ? 0 : p);
                        }
                    }
                    batch_inject.n_seq_id[i]  = 1;
                    batch_inject.seq_id[i][0] = seq_id;
                    batch_inject.logits[i]    = false;
                }
                rc = llama_decode(ctx_dft, batch_inject);
                if (rc != 0) {
                    LOG_WRN("%s: llama_decode(ctx_dft) failed rc=%d (seq=%d, n_tokens=%d, offset=%d); "
                            "suspending draft and falling back to lossless target decoding\n",
                            __func__, rc, (int) seq_id, (int) n_chunk, (int) offset);
                    ctx_guard_suspended[seq_id] = true;
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, -1, -1);
                    break;
                }
                if (media_features) {
                    LOG_INF("DSpark: injected %d media target-feature rows for seq %d (%d position rows)\n",
                            n_chunk, seq_id, is_mrope ? 4 : 1);
                }
            }
        }

        return true;
    }

    // -----------------------------------------------------------------------
    // G2-A4 helpers
    //
    // pool = top-`pool_size` vocab ids. The id order is the contract with the draft
    // graph: the same vector is used for the lm_head row gather, the W2 row gather and
    // the host-side index -> token mapping, so all three are in the same order.
    // -----------------------------------------------------------------------
    // Top-k vocab ids of one logits row.
    // note: a single sequential pass + a size-k min-heap is ~10-20x faster than
    // std::partial_sort over n_vocab index entries (the indirect v[] lookups made it the host
    // hotspot: ~248k random accesses per pool, twice per cycle).
    void a4_top_k(const float * v, int32_t k, std::vector<int32_t> & out) {
        GGML_ASSERT(k <= a4_n_vocab);
        out.clear();
        out.reserve(k);

        // Full order: higher value first, then smaller token id. The heap must use the same
        // order as the final sort, otherwise a tie at the k-th boundary keeps an arbitrary id
        // (e.g. [0,0,1], k=2 used to return [2,1] instead of [2,0]).
        auto better = [v](int32_t a, int32_t b) {
            return v[a] > v[b] || (v[a] == v[b] && a < b);
        };
        // min-heap w.r.t. `better`: out.front() is the worst kept id (lowest value, then
        // largest id), so replacing it keeps the best k under the same full order.
        for (int32_t i = 0; i < a4_n_vocab; ++i) {
            if ((int32_t) out.size() < k) {
                out.push_back(i);
                std::push_heap(out.begin(), out.end(), better);
            } else if (better(i, out.front())) {
                std::pop_heap(out.begin(), out.end(), better);
                out.back() = i;
                std::push_heap(out.begin(), out.end(), better);
            }
        }

        std::sort(out.begin(), out.end(), better);
    }

    // T20: rebuild the pools from the device top-k channel.
    //   ids  = [row0 top-k | row1 top-k | row2 top-k]   (3k)
    //   vals = [values of (ids1||ids2) on row1 | on row2] (4k)
    // The shared pool is the exact top_k(max(row1,row2)): that set is always contained in the union
    // of the two per-row top-k lists, and every union member has both values -> exact merge.
    void a4_build_pool_from_topk(const int32_t * ids, const float * vals, a4_seq_state & st) {
        const int32_t k = a4_pool_size;

        // first-candidate pool = aux row 0 top-k (already sorted by the device)
        std::copy(ids, ids + k, st.pool_first.begin());

        struct cand { float v; int32_t id; };
        std::vector<cand> cs;
        cs.reserve(2*k);
        for (int32_t j = 0; j < 2*k; ++j) {
            const float v1 = vals[j];
            const float v2 = vals[2*k + j];
            cs.push_back({ v1 > v2 ? v1 : v2, ids[k + j] });
        }
        std::sort(cs.begin(), cs.end(), [](const cand & a, const cand & b) {
            return a.v > b.v || (a.v == b.v && a.id < b.id);
        });

        // dedupe (keep the highest-scoring copy), then pad by repeating the last id (gathering the
        // same row twice is harmless for the draft graph)
        std::unordered_set<int32_t> seen;
        seen.reserve(2*k);
        int32_t n = 0;
        for (const auto & c : cs) {
            if (n >= k) {
                break;
            }
            if (seen.insert(c.id).second) {
                st.pool_shared[n++] = c.id;
            }
        }
        GGML_ASSERT(n > 0);
        for (int32_t j = n; j < k; ++j) {
            st.pool_shared[j] = st.pool_shared[n - 1];
        }

        st.have_pool = true;
    }

    // rows[0] -> first-candidate pool, per-token max of rows[1..] -> shared 2nd/3rd pool
    void a4_build_pool(const std::vector<const float *> & rows, a4_seq_state & st) {
        GGML_ASSERT(!rows.empty() && (int32_t) rows.size() == a4_aux_rows);

        a4_top_k(rows[0], a4_pool_size, st.pool_first);

        if (rows.size() == 1) {
            st.pool_shared = st.pool_first;
        } else {
            GGML_ASSERT((int32_t) a4_merged_buf.size() == a4_n_vocab);
            std::copy(rows[1], rows[1] + a4_n_vocab, a4_merged_buf.begin());
            for (size_t r = 2; r < rows.size(); ++r) {
                for (int32_t i = 0; i < a4_n_vocab; ++i) {
                    a4_merged_buf[i] = std::max(a4_merged_buf[i], rows[r][i]);
                }
            }
            a4_top_k(a4_merged_buf.data(), a4_pool_size, st.pool_shared);
        }

        st.have_pool = true;
    }

    // refresh the pool (if a source is available) and decide the draft head mode of this cycle
    void a4_prepare(llama_seq_id seq_id, llama_token id_last, llama_context * ctx_dft, bool & pool_mode) {
        auto & st = a4[seq_id];
        int64_t t_pool_us = 0;
        a4_last_pool_us = 0;

        // "fully accepted" = the target accepted every token we proposed last cycle. The proposal
        // count can be < proposal_k when the caller truncated the draft (context/budget limit).
        // A real aux pool is only valid after the previous verify actually accepted every one of
        // the proposal_k rows. A caller-truncated "full" (last_n_draft < proposal_k) or a partial
        // acceptance is not row-aligned with the lookahead rows.
        const bool a4_pool_aligned   = a4_head_k == a4_proposal_k;
        const bool fully_accepted_last = st.last_accepted >= a4_proposal_k &&
            st.last_n_draft >= a4_proposal_k;

        // Decide FIRST whether this cycle can use a pool, and only then pay for building it.
        // Previously the aux-logits fetch + two full-vocab top-k ran unconditionally, i.e. a full
        // cycle (rejection or forced-full) wasted ~3 MB of DMA and 2 x top-256 for a pool it never used.
        // task-22 experiment: LLAMA_A4_FORCE_POOL_CYCLE=K forces the pool graph on exactly one cycle
        // (A4STAT 1-based index). By default the forced cycle builds the REAL pool (aux-derived ids) so
        // the accept pattern stays comparable to the baseline; set LLAMA_A4_POOL_STATIC=1 to use fixed
        // ids instead (which makes every proposal garbage -> a_k=0 -> different chunking).
        // accepts a single cycle or a comma separated list, e.g. "41,42,43" (multi-point injection)
        const int64_t cycle_1based = a4_n_pool_cycles + a4_n_full_cycles + 1;
        const bool force_this = rt_cfg.a4_force_pool_cycles.count(cycle_1based) != 0;

        bool want_pool = false;
        switch (this->params.pool_mode) {
            case COMMON_SPECULATIVE_POOL_MODE_FULL: want_pool = false; break;
            case COMMON_SPECULATIVE_POOL_MODE_POOL:
            default:                                want_pool = fully_accepted_last && a4_pool_aligned; break;
        }

        if (a4_force_full_cycle) {
            want_pool = false; // one-shot guard request from the previous draft()
        }
        if (force_this) {
            want_pool = true; // request only: the protections below can still veto it
        }

        // Pool admission is decided here, after the force request. Two conditions are mandatory:
        //   * the backend is not HTP unless the experiment explicitly allows the divergent graph
        //   * the packed layout needs 2*head_k <= block_rows (a full-only shape can be smaller)
        // Force must not bypass either one; otherwise it can run the known-divergent graph or
        // trip the packing assertion in dflash.cpp.
        const bool pool_shape_ok = a4_head_k <= a4_block_rows/2;
        const bool pool_htp_ok   = !a4_htp || a4_allow_htp_pool();
        if (want_pool && (!a4_pool_aligned || !fully_accepted_last)) {
            if (force_this) {
                LOG_WRN("%s: A4FORCE skipped: pool needs head_k == proposal_k (%d/%d) and a fully "
                        "accepted previous verify (accepted=%d n_draft=%d proposal_k=%d) - staying "
                        "on the full-vocab head\n", __func__, a4_head_k, a4_proposal_k,
                        (int) st.last_accepted, (int) st.last_n_draft, a4_proposal_k);
            }
            want_pool = false;
        }
        if (want_pool && !pool_shape_ok) {
            if (force_this) {
                LOG_WRN("%s: A4FORCE skipped: pool layout needs 2*head_k <= block_rows "
                        "(block_rows=%d head_k=%d) - staying on the full-vocab head\n",
                        __func__, a4_block_rows, a4_head_k);
            }
            want_pool = false;
        }
        if (want_pool && !pool_htp_ok) {
            if (!a4_warned_htp_pool) {
                a4_warned_htp_pool = true;
                LOG_WRN("%s: G2-A4: HTP pool graph disabled (known divergence) - falling back to "
                        "the full-vocab head; set LLAMA_A4_ALLOW_HTP_POOL=1 for experiments\n", __func__);
            }
            if (force_this) {
                LOG_WRN("%s: A4FORCE skipped: HTP pool graph is not allowed without "
                        "LLAMA_A4_ALLOW_HTP_POOL=1 - staying on the full-vocab head\n", __func__);
            }
            want_pool = false;
        }
        if (force_this && want_pool) {
            LOG_INF("%s: A4FORCE: pool graph forced on cycle=%d committed=%" PRId64 " (one shot)\n",
                    __func__, (int) cycle_1based, a4_committed_tokens);
        }

        // real A4 arm: the pool comes from the target aux head logits of the previous verify
        if (want_pool && !st.have_pool) {
            const int64_t t0 = ggml_time_us();

            // T20: preferred path - the target graph already computed per-row top_k on the device
            const uint32_t kdev = llama_n_aux_top_k(params.ctx_tgt);
            const int32_t * ids  = kdev == (uint32_t) a4_pool_size ? llama_aux_top_k_ids (params.ctx_tgt, seq_id) : nullptr;
            const float   * vals = kdev == (uint32_t) a4_pool_size ? llama_aux_top_k_vals(params.ctx_tgt, seq_id) : nullptr;

            if (ids != nullptr && vals != nullptr) {
                a4_build_pool_from_topk(ids, vals, st);
                st.pool_from_target = true;
                t_pool_us = ggml_time_us() - t0;
                a4_last_pool_us = t_pool_us;
            } else {
            const float * aux_logits = llama_get_aux_logits(params.ctx_tgt, seq_id); // [aux_rows][n_vocab]
            if (aux_logits != nullptr) {
                std::vector<const float *> rows(a4_aux_rows);
                for (int32_t r = 0; r < a4_aux_rows; ++r) {
                    rows[r] = aux_logits + (size_t) r * a4_n_vocab;
                }
                a4_build_pool(rows, st);
                st.pool_from_target = true;
                t_pool_us = ggml_time_us() - t0;
                a4_last_pool_us = t_pool_us;
            } else {
                if (st.last_accepted >= 0 && !a4_warned_aux_logits) {
                    a4_warned_aux_logits = true;
                    LOG_WRN("%s: G2-A4: target aux logits unavailable (neither the top-k channel nor "
                            "llama_get_aux_logits) -> staying on the full-vocab draft head\n", __func__);
                }
            }
            }
        }

        // task-22 experiment: decouple the pool CONTENT from the pool GRAPH.
        // K512/K256/K32 produce bit-identical diverging output on the phone, i.e. the proposals do not
        // matter but "a pool cycle happened" does. Static ids answer: is it the aux->pool data path,
        // or merely the presence of the pool graph in the draft decode?
        if (want_pool && rt_cfg.a4_pool_static) {
            for (int32_t i = 0; i < a4_pool_size; ++i) {
                st.pool_first [i] = (llama_token) ((i*7919 +   11) % a4_n_vocab);
                st.pool_shared[i] = (llama_token) ((i*7919 + 4099) % a4_n_vocab);
            }
            st.have_pool = true;
        }

        pool_mode = want_pool && st.have_pool;

        // hand the pool to the draft graph (process-level slot: prototype, --parallel 1)
        llama_dflash_a4_set_pool(ctx_dft, seq_id,
                st.pool_first.data(), st.pool_shared.data(), a4_pool_size,
                (int32_t) id_last, pool_mode);

        if (pool_mode) {
            a4_n_pool_cycles++;
            if (st.pool_from_target) {
                a4_n_pool_target++;
            }
            // consumed: a fresh cycle has to rebuild it (the target aux path rebuilds it above)
            st.have_pool = false;
        } else {
            a4_n_full_cycles++;
        }

        const int64_t n_cycles = a4_n_pool_cycles + a4_n_full_cycles;
        if (n_cycles % 8 == 0) {
            LOG_INF("%s: G2-A4 cycles=%" PRId64 " pool=%" PRId64 " (from_target=%" PRId64 ") full=%" PRId64 "\n",
                    __func__, n_cycles, a4_n_pool_cycles, a4_n_pool_target, a4_n_full_cycles);
        }
    }

    // task-22: hash of the TARGET sequence state (attention KV + recurrent/GDN snapshots) once per
    // cycle, so two arms can be compared AT THE SAME COMMITTED OFFSET. If the hashes differ, the
    // target state really diverged (and the first differing offset localises the cycle); if they are
    // equal while the logits differ, the divergence is in the weights/buffers instead.
    //   LLAMA_A4_STATE_HASH=1  ->  A4STATE cycle=.. committed=.. bytes=.. hash=..
    bool a4_state_hash_on() const {
        return rt_cfg.a4_state_hash;
    }

    void a4_state_hash(llama_seq_id seq_id, int64_t cycle, int64_t committed) {
        const size_t sz = llama_state_seq_get_size(params.ctx_tgt, seq_id);
        if (sz == 0) {
            LOG_INF("A4STATE seq=%d cycle=%" PRId64 " committed=%" PRId64 " bytes=0\n",
                    (int) seq_id, cycle, committed);
            return;
        }
        a4_state_buf.resize(sz);
        const size_t got = llama_state_seq_get_data(params.ctx_tgt, a4_state_buf.data(), sz, seq_id);
        uint64_t h = 1469598103934665603ull; // FNV-1a
        for (size_t i = 0; i < got; ++i) {
            h ^= (uint8_t) a4_state_buf[i];
            h *= 1099511628211ull;
        }
        LOG_INF("A4STATE seq=%d cycle=%" PRId64 " committed=%" PRId64 " bytes=%zu hash=%016" PRIx64 "\n",
                (int) seq_id, cycle, committed, got, h);
    }

    std::vector<uint8_t> a4_state_buf;
    int64_t a4_committed_tokens = 0; // committed tokens seen through accept() (A4STATE alignment)

    // Record the output rows of a successful target verify batch. Only a batch that follows a
    // draft() (a4_pend_ndraft[0] >= 0) is a verify; prompt/prefill batches must not become the
    // margin/anchor source. Rows without a logits flag are deliberately excluded.
    void a4_record_verify_batch(const llama_batch & b) {
        a4_have_verify = false;
        a4_verify_rows.clear();
        if (!a4_armed || n_seq != 1 || a4_pend_verified.empty() || a4_pend_verified[0] <= 0) {
            return;
        }
        if (b.n_tokens <= 0 || b.n_tokens > a4_proposal_k + 1 || b.logits == nullptr) {
            return;
        }
        for (int32_t i = 0; i < b.n_tokens; ++i) {
            if (b.logits[i]) {
                a4_verify_rows.push_back(i);
            }
        }
        a4_have_verify = !a4_verify_rows.empty();
    }

    // Only rows recorded from the last successful target verify are safe to query: in a Debug
    // build llama_get_logits_ith() aborts on an index that did not request logits.
    const float * a4_verify_logits(int32_t df_arg) const {
        if (!a4_have_verify || df_arg < 0 || df_arg >= (int32_t) a4_verify_rows.size()) {
            return nullptr;
        }
        return llama_get_logits_ith(params.ctx_tgt, a4_verify_rows[df_arg]);
    }

    // H1/H2 diagnostic (task-22): dump the target's verify-row margins of the LAST decode.
    // Rationale: with the merged (verify+aux) head the verify rows are computed by a different M
    // matmul than the baseline (M=7 vs M=4), which can flip an argmax on a near tie. If the A4 / A4-off
    // arms produce different committed tokens, this dump shows whether the ids differ (H1: row
    // mapping) or only the margins are tiny (H2: numeric near tie).
    //   LLAMA_SPEC_MARGIN_DBG=1  -> one line per cycle, one entry per verify row
    void a4_margin_dbg(llama_seq_id seq_id) {
        const int n_vocab = a4_n_vocab;
        std::string line;
        char buf[160];
        for (size_t k = 0; k < a4_verify_rows.size(); ++k) {
            const int32_t row_idx = a4_verify_rows[k];
            const float * lg = a4_verify_logits((int32_t) k);
            if (lg == nullptr) {
                line += " row" + std::to_string(row_idx) + "=null";
                continue;
            }
            int32_t b1 = 0, b2 = -1;
            for (int32_t v = 1; v < n_vocab; ++v) {
                if (lg[v] > lg[b1]) { b2 = b1; b1 = v; }
                else if (b2 < 0 || lg[v] > lg[b2]) { b2 = v; }
            }
            snprintf(buf, sizeof(buf), " row%d=%d(%.6f)/%d(%.6f)/gap=%.2e",
                    (int) row_idx, b1, lg[b1], b2, b2 < 0 ? 0.0f : lg[b2],
                    b2 < 0 ? 0.0f : (double) (lg[b1] - lg[b2]));
            line += buf;
        }
        LOG_INF("SPECMARGIN seq=%d rows=%zu %s\n", (int) seq_id, a4_verify_rows.size(), line.c_str());
    }


    void apply_adaptive_len_trunc(
            llama_seq_id seq_id,
            const common_speculative_adaptive_len_config & step_adapt_len_cfg,
            const std::vector<float> & cand_probs,
            int32_t max_lim,
            float step_obs_p_geo,
            llama_tokens & result) {
        if (!step_adapt_len_cfg.enabled || cand_probs.empty() || cand_probs.size() != result.size()) {
            return;
        }
        const auto dec = common_speculative_adaptive_len_select(
                step_adapt_len_cfg, cand_probs.data(), (int32_t) cand_probs.size(), max_lim,
                /*probs_are_cumulative=*/false, step_obs_p_geo);
        adapt_len_stats.record(dec);
        if (dec.k_selected >= 0 && (size_t) dec.k_selected < result.size()) {
            if (std::isfinite(dec.pruned_pos_prob) && dec.pruned_pos_prob >= 0.0f) {
                io.step_pruned_prob[seq_id] = std::min(1.0f, std::max(0.0f, dec.pruned_pos_prob));
            }
            result.resize((size_t) dec.k_selected);
        }
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        common_batch_clear(batch);

        // Consume the one-shot guard request at the start of the draft it applies to. The guard
        // below may set a new pending request for the *next* cycle; it must not leak further.
        a4_force_full_cycle = a4_guard_force_full;
        a4_guard_force_full = false;

        // build one batch holding every drafting sequence's noise block into a single decode)
        // record where each block starts and its size
        draft_i_block_beg .assign(n_seq, -1);
        draft_n_block     .assign(n_seq,  0);
        // G2-A4: block index inside the single ubatch + draft head mode of this cycle
        draft_a4_block_idx.assign(n_seq, -1);
        draft_a4_pool_mode.assign(n_seq,  0);
        auto & i_block_beg  = draft_i_block_beg;
        auto & n_block      = draft_n_block;
        auto & a4_block_idx = draft_a4_block_idx;
        auto & a4_pool_mode = draft_a4_pool_mode;
        int32_t n_blocks_added = 0;

        // A4TIME: the time between the end of the previous draft() and now is everything the caller
        // does in between: the target verify decode + host sampling + batch build. The impl does not
        // own the target decode call, so this gap is the closest host-side "target_us".

        if (a4_armed) {
            if (rt_cfg.spec_margin_dbg && a4_have_verify) {
                a4_margin_dbg(0);
            }
            if (rt_cfg.a4_state_hash) {
                a4_state_hash(0, a4_n_pool_cycles + a4_n_full_cycles, a4_committed_tokens);
            }
        }
        // roadmap (2): margin guard. The verify logits of the last target decode are already on the host,
        // so top1/top2 can be scanned here. min gap < tau  =>  emit no proposals (1-row commit) and
        // force the next cycle to full.
        a4_guard_unsafe = false;
        // LLAMA_A4_GUARD_LOG=1 is a pure probe: log the per-cycle min gap WITHOUT changing behaviour
        // (that gives the gap distribution and the gap at the exact cycle where an unguarded run
        // diverges -> that is what determines the required tau).
        if (a4_armed && (a4_guard_tau() > 0.0f || a4_guard_log()) && a4_have_verify) {
            const int n_vocab = a4_n_vocab;
            float gap_min = std::numeric_limits<float>::infinity();
            int32_t row_min = -1;
            for (size_t k = 0; k < a4_verify_rows.size(); ++k) {
                const int32_t row_idx = a4_verify_rows[k];
                const float * lg = a4_verify_logits((int32_t) k);
                if (lg == nullptr) {
                    continue;
                }
                int32_t b1 = 0, b2 = -1;
                for (int32_t v = 1; v < n_vocab; ++v) {
                    if (lg[v] > lg[b1]) { b2 = b1; b1 = v; }
                    else if (b2 < 0 || lg[v] > lg[b2]) { b2 = v; }
                }
                const float gap = b2 < 0 ? std::numeric_limits<float>::infinity() : lg[b1] - lg[b2];
                if (gap < gap_min) {
                    gap_min = gap;
                    row_min = row_idx;
                }
            }
            if (a4_guard_log()) {
                LOG_INF("%s: A4GAP cycle=%" PRId64 " committed=%" PRId64 " row=%d min_gap=%.6e tau=%.3f\n",
                        __func__, a4_n_pool_cycles + a4_n_full_cycles + 1, a4_committed_tokens,
                        (int) row_min, (double) gap_min, (double) a4_guard_tau());
            }
            if (a4_guard_tau() > 0.0f && gap_min < a4_guard_tau()) {
                a4_guard_unsafe     = true;
                a4_guard_force_full = true;
                LOG_INF("%s: A4GUARD: min gap %.3e < tau %.3f -> no proposals this cycle, full next\n",
                        __func__, (double) gap_min, (double) a4_guard_tau());
            }
        }

        const int64_t t_enter_us = a4_timing ? ggml_time_us() : 0;
        const int64_t t_target_us = (a4_timing && a4_last_draft_end_us > 0 && t_enter_us > a4_last_draft_end_us)
            ? (t_enter_us - a4_last_draft_end_us) : 0;

        // G2-A4 pre-flight: the batch is allocated with the draft context's n_batch, and the A4
        // block must also land in one ubatch. Check BOTH capacities before common_batch_add()
        // writes the block, otherwise a block larger than the batch overruns the arrays and the
        // later post-fill check is too late.
        if (a4_armed) {
            int32_t n_block_tokens_total = 0;
            for (const auto & dp : dparams) {
                if (dp.drafting) {
                    n_block_tokens_total += a4_block_rows;
                }
            }
            const int32_t n_batch_dft  = (int32_t) llama_n_batch(ctx_dft);
            const int32_t n_ubatch_dft = (int32_t) llama_n_ubatch(ctx_dft);
            if (n_block_tokens_total > n_batch_dft || n_block_tokens_total > n_ubatch_dft) {
                LOG_WRN("%s: G2-A4 needs the whole %d-row block in the batch (n_batch=%d) and in one "
                        "ubatch (n_ubatch=%d) -- skipping the draft\n",
                        __func__, n_block_tokens_total, n_batch_dft, n_ubatch_dft);
                for (auto & dp : dparams) {
                    if (dp.drafting) {
                        dp.result->clear();
                    }
                }
                return;
            }
        }

        const int32_t safe_ctx = common_speculative_draft_safe_ctx(ctx_dft);
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            ngram_last_step[seq_id] = 0;
            if (dp.ddtree_result != nullptr) {
                dp.ddtree_result->clear();
            }
            if (!dp.drafting) {
                io.step_active[seq_id]      = 0;
                io.zero_step_active[seq_id] = 0;
                io.step_pruned_prob[seq_id] = -1.0f;
                continue;
            }

            int32_t n = (int32_t) dp.n_past;
            {
                // Multimodal M-RoPE token count can exceed the target's logical max position
                // (pos_next < token_count). Always follow the accepted target position when
                // it diverges below dp.n_past (or whenever dspark_target_positions is active).
                const llama_pos last = llama_memory_seq_pos_max(llama_get_memory(params.ctx_tgt), seq_id);
                if (last >= 0 && (last + 1 < n || (is_dspark && rt_cfg.dspark_target_positions))) {
                    n = last + 1;
                    if (n != dp.n_past) {
                        LOG_DBG("%s: target draft position seq=%d pos=%d token_count=%d\n",
                                is_dspark ? "DSpark" : "DFlash", seq_id, n, (int) dp.n_past);
                    }
                }
            }

            llama_moe_io_telemetry io_snap{};
            const bool have_io_telem = io_adapt_cfg.enabled &&
                    llama_moe_get_io_telemetry(params.ctx_tgt, &io_snap);
            const bool use_io_adapt = have_io_telem && n_seq == 1;
            const bool det_spec     = common_speculative_io_tracker::is_deterministic_active(
                    io_adapt_cfg, dp.deterministic);

            if (use_io_adapt) {
                io.settle_zero_step(io_adapt_cfg, io_snap, (size_t) seq_id, dp.deterministic,
                        std::max<int32_t>(0, n));
            } else {
                io.step_active[seq_id]        = 0;
                io.zero_step_active[seq_id]   = 0;
                io.step_deterministic[seq_id] = 0;
            }

            // Feature #2: Zero-cost prompt N-gram pre-matcher runs BEFORE DFlash2/DSpark draft
            // trunk (and still runs as a zero-cost fallback when io_adapt contracts neural draft
            // to k=0). Respects MoE window_max_rows safety cap and long-context precision gating,
            // and keeps io_adapt EMAs / k=0 tracking 100% isolated from 0 ms N-gram hits.
            if (ngram_cfg.enabled && !a4_armed && !ctx_guard_suspended[seq_id] && dp.prompt != nullptr) {
                const int32_t raw_cap = dp.n_max > 0 ? std::min(dp.n_max, params.n_max) : params.n_max;
                int32_t ngram_cap = raw_cap;
                common_speculative_ngram_context ng_ctx{};
                ng_ctx.n_kv = std::max<int32_t>(
                        std::max<int32_t>(0, n),
                        static_cast<int32_t>(dp.prompt->size()));
                io.populate_ngram_ctx(io_adapt_cfg, io_snap, have_io_telem, type,
                        (size_t) seq_id, raw_cap, ng_ctx, ngram_cap);
                if (ngram_cap > 0 &&
                    ngram_state[seq_id].try_draft(ngram_cfg, *dp.prompt, dp.id_last, ngram_cap, *dp.result, ng_ctx)) {
                    ngram_last_step[seq_id] = 1;
                    io.clear_step_for_ngram_hit((size_t) seq_id);
                    continue;
                }
            }

            // When the principled MoE I/O-aware controller owns n_max (single-seq), it is the
            // sole authoritative owner of plan.n_max and receives the caller's unshrunk cap
            // directly, while preserving adapt_cfg's p_min/p_min_ext confidence policy.
            // Multi-sequence batches and non-MoE models retain legacy adapt_state length control.
            common_speculative_step_plan plan{};
            if (use_io_adapt) {
                const int64_t now_us = det_spec ? 0 : ggml_time_us();
                int32_t caller_cap = 0;
                plan = common_speculative_plan_step_io_adaptive(
                        adapt_cfg, io_adapt_cfg, io.state[seq_id],
                        dp.n_max, dp.p_min,
                        io_snap.window_width, io_snap.window_max_rows,
                        &caller_cap);
                io.step_start_us[seq_id]      = now_us;
                io.step_snap[seq_id]          = io_snap;
                io.step_caller_cap[seq_id]    = caller_cap;
                io.step_k_planned[seq_id]     = plan.n_max;
                io.step_pruned_prob[seq_id]   = -1.0f;
                io.last_verified[seq_id]      = 0;
                io.step_draft_ms[seq_id]      = 0.0f;
                io.step_n_kv[seq_id]          = std::max<int32_t>(0, n);
                io.step_deterministic[seq_id] = det_spec ? 1 : 0;
                io.step_active[seq_id]        = 1;
                if (plan.n_max <= 0) {
                    io.step_active[seq_id]      = 0;
                    io.zero_step_active[seq_id] = 1;
                    dp.result->clear();
                    continue;
                }
            } else {
                plan = adapt_state[seq_id].plan_step(
                        adapt_cfg, dp.n_max, dp.p_min,
                        dp.eff_window_slots, dp.window_pressure_shrunk);
                io.step_active[seq_id]        = 0;
                io.zero_step_active[seq_id]   = 0;
                io.step_deterministic[seq_id] = 0;
                io.step_k_planned[seq_id]     = plan.n_max;
                io.step_pruned_prob[seq_id]   = -1.0f;
                io.last_verified[seq_id]      = 0;
            }
            // For multi-sequence batches, keep the draft block size uniform across sequences so
            // DFlash2/DSpark block-reshape invariants hold; per-sequence truncation still applies.
            const int32_t n_draft = (n_seq == 1) ? plan.n_max : params.n_max;

            // G2-A4: the block is [anchor, MASK x (block_rows-1)]; only the first proposal_k
            // rows are read back as candidates, the trailing rows are lookahead rows.
            const int32_t n_block_tokens = a4_armed ? a4_block_rows : n_draft + (is_dspark ? 0 : 1);
            // Check suspension / safe context BEFORE mutating sampler or A4 pool/decode state.
            if (ctx_guard_suspended[seq_id] || n + n_block_tokens > safe_ctx) {
                if (!ctx_guard_suspended[seq_id]) {
                    LOG_WRN("[spec] %s seq %d pos %d (+%d) exceeds draft safe context (%d); "
                            "suspending draft and falling back to lossless target decoding\n",
                            is_dspark ? "draft-dspark" : "draft-dflash",
                            (int) seq_id, (int) n, n_block_tokens, safe_ctx);
                    ctx_guard_suspended[seq_id] = true;
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, -1, -1);
                }
                io.clear_step_for_ngram_hit((size_t) seq_id);
                dp.result->clear();
                continue;
            }

            if (!selector_top_k) {
                common_sampler_reset(smpls[seq_id].get());
            }
            adapt_plan[seq_id] = plan;

            // G2-A4: pick the draft head mode + refresh the candidate pool of this cycle
            if (a4_armed) {
                bool pool_mode = false;
                a4_prepare(seq_id, dp.id_last, ctx_dft, pool_mode);
                a4_pool_mode[seq_id] = pool_mode ? 1 : 0;
            }

            if (a4_state_hash_on()) {
                LOG_INF("A4CYCLE seq=%d committed=%" PRId64 " n_past=%d anchor=%d n_draft_max=%d\n",
                        (int) seq_id, a4_committed_tokens, (int) dp.n_past, (int) dp.id_last, (int) dp.n_max);
            }
            int32_t fused_inj_n = 0;
            const float * fused_inj_feat = nullptr;
            if (pending_inject[(size_t) seq_id].n_inj > 0) {
                auto & pend = pending_inject[(size_t) seq_id];
                if (n_seq == 1 && !a4_armed &&
                    pend.n_inj + n_block_tokens <= (int32_t) llama_n_ubatch(ctx_dft)) {
                    for (int32_t j = 0; j < pend.n_inj; ++j) {
                        common_batch_add(batch, 0, pend.pos[(size_t) j], { seq_id }, false);
                    }
                    fused_inj_n    = pend.n_inj;
                    fused_inj_feat = pend.features.data();
                    pend.n_inj     = 0;
                } else {
                    if (!flush_pending_inject(seq_id)) {
                        dp.result->clear();
                        continue;
                    }
                }
            }
            i_block_beg[seq_id] = batch.n_tokens;
            n_block    [seq_id] = n_block_tokens;
            a4_block_idx[seq_id] = n_blocks_added++;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                // G2-A4: the draft head only produces head_k logits rows (the lookahead rows never go
                // through it), so only those rows may request outputs - n_outputs drives the logits
                // copy in llama_context::decode(), which must not exceed the tensor size.
                const bool want_logits = !selector_top_k && (!a4_armed || i < a4_head_k);
                common_batch_add(batch, i == 0 ? dp.id_last : mask_token_id, n + i, { seq_id }, want_logits);
            }
            if (fused_inj_n > 0) {
                llama_dflash_set_fused_inject_denoise(ctx_dft, fused_inj_feat, fused_inj_n);
            }
        }

        if (batch.n_tokens == 0) {
            llama_dflash_set_fused_inject_denoise(ctx_dft, nullptr, 0);
            return;
        }

        // decode all sequence's noise block in a single batch
        // note: trunk (7 rows) + pool/full head + chain all live in this one decode - a per-op split
        //       needs cparams.cb_eval (a context-creation parameter, not reachable from common/).
        //       T17's 4-arm zero-code decomposition provides the trunk/head/chain split; A4TIME gives
        //       the surrounding host stages.
        // note: there is deliberately no process-global backend knob here (the old
        //       LLAMA_A4_POOL_NOFUSE wrote the non-atomic ggml-hexagon opt_opfusion global, which
        //       could race with other contexts building/reading it).

        const int64_t t_draft_io0 = io_adapt_cfg.enabled ? ggml_time_us() : 0;
        const int64_t t_draft0 = a4_timing ? ggml_time_us() : 0;
        int ret = llama_decode(ctx_dft, batch);
        llama_dflash_set_fused_inject_denoise(ctx_dft, nullptr, 0);
        if (a4_armed) {
            // consume the per-decode A4 marker even when the decode failed, so a later ordinary
            // decode on this context cannot inherit the A4 graph shape
            llama_dflash_a4_clear_decode(ctx_dft);
        }

        const int64_t t_draft_us = a4_timing ? ggml_time_us() - t_draft0 : 0;
        if (ret != 0) {
            LOG_WRN("%s: llama_decode returned %d; suspending draft and falling back to lossless target decoding\n", __func__, ret);
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_block_beg[seq_id] >= 0) {
                    ctx_guard_suspended[seq_id] = true;
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, -1, -1);
                    dparams[seq_id].result->clear();
                }
            }
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto * smpl = smpls[seq_id].get();

            auto & result = *dp.result;

            common_speculative_adaptive_len_config step_adapt_len_cfg = adapt_len_cfg;
            const float step_obs_p_geo = (io.state[seq_id].acc_samples >= 3u)
                    ? io.state[seq_id].p_geo()
                    : -1.0f;
            if (step_adapt_len_cfg.enabled &&
                std::isfinite(step_adapt_len_cfg.bypass_p_geo) && step_adapt_len_cfg.bypass_p_geo > 0.0f &&
                std::isfinite(step_obs_p_geo) && step_obs_p_geo >= step_adapt_len_cfg.bypass_p_geo) {
                step_adapt_len_cfg.enabled = false;
            }
            if (step_adapt_len_cfg.enabled && step_adapt_len_cfg.couple_outer_row_cost &&
                !step_adapt_len_cfg.row_cost_explicit && io.step_active[seq_id]) {
                step_adapt_len_cfg.row_cost_ratio = common_speculative_coupled_row_cost_ratio(
                        step_adapt_len_cfg.row_cost_ratio, step_adapt_len_cfg.row_cost_explicit,
                        io_adapt_cfg, io.state[seq_id], io.step_n_kv[seq_id]);
            }

            if (a4_armed) {
                // -----------------------------------------------------------
                // G2-A4: publish the lookahead hidden rows to the target aux head and
                // read back the proposals.
                //
                // The draft graph publishes, per block, through the masked pre-norm channel:
                //   slot 0 .. aux_rows-1              -> post-final-norm hidden of block rows
                //                                        head_k+1 .. block_rows-1
                //   slot head_k .. head_k+aux_rows-1  -> z[0..pool_size) padded to n_embd (pool arm)
                // and the proposals are either argmax(z) mapped through the pool ids (pool arm)
                // or the sampled chained logits of block rows 0..proposal_k-1 (full arm).
                // -----------------------------------------------------------
                auto & st = a4[seq_id];

                const int32_t b    = a4_block_idx[seq_id];
                const size_t  row0 = (size_t) b * a4_block_rows; // prototype: one block per ubatch

                const float * chan = llama_get_embeddings_pre_norm(ctx_dft);
                if (chan == nullptr || !llama_pre_norm_valid(ctx_dft)) {
                    // A non-NONE pooling mode (or a graph that did not emit t_h_pre_norm) skips the
                    // readback; the buffer address alone cannot prove this cycle wrote fresh rows.
                    LOG_WRN("%s: A4 pre-norm channel was not written this decode (pooling=%d) - "
                            "dropping this cycle instead of uploading stale/zero aux hidden\n",
                            __func__, (int) llama_pooling_type(ctx_dft));
                    result.clear();
                    continue;
                }

                // aux hidden = block rows head_k+1 .. block_rows-1, packed at slot 0..aux_rows-1
                std::memcpy(st.aux_hidden.data(),
                        chan + row0 * n_embd_dec,
                        (size_t) a4_aux_rows * n_embd_dec * sizeof(float));

                // hand them to the target context (T10)
                const int64_t t_aux0 = a4_timing ? ggml_time_us() : 0;
                llama_set_aux_hidden(params.ctx_tgt, seq_id, st.aux_hidden.data());
                const int64_t t_aux_us = a4_timing ? ggml_time_us() - t_aux0 : 0;

                int64_t t_full_us = 0;
                if (a4_pool_mode[seq_id] != 0) {
                    // pool arm: candidate i = pool_i[argmax(z_i)], z published at slot head_k+i
                    // (the graph already ran the chain over the pool, so the argmax here matches it)
                    for (int32_t i = 0; i < a4_proposal_k; ++i) {
                        const float * z = chan + (row0 + a4_head_k + i) * n_embd_dec;
                        const std::vector<int32_t> & pool = i == 0 ? st.pool_first : st.pool_shared;

                        int32_t best = 0;
                        for (int32_t j = 1; j < a4_pool_size; ++j) {
                            // ggml_argmax keeps the first maximum. The graph uses that same pool
                            // index to gather the next W1 row, so the host must not re-tie-break
                            // by vocab id here; otherwise the emitted token and the Markov
                            // condition can diverge.
                            if (z[j] > z[best]) {
                                best = j;
                            }
                        }
                        result.push_back((llama_token) pool[best]);
                    }
                    if (rt_cfg.spec_margin_dbg) {
                        // log exactly the candidates produced by this cycle; proposal_k can be
                        // smaller than 3 (e.g. --spec-proposal-k 1), so indexing the last
                        // three entries would underflow the result vector.
                        std::string cands;
                        for (int32_t i = 0; i < a4_proposal_k; ++i) {
                            if (i > 0) {
                                cands += ' ';
                            }
                            cands += std::to_string((int) result[result.size() - a4_proposal_k + i]);
                        }
                        LOG_INF("A4POOL seq=%d n=%d cands=[%s]\n", (int) seq_id,
                                (int) result.size(), cands.c_str());
                    }
                } else {
                    const int64_t t_full0 = a4_timing ? ggml_time_us() : 0;
                    // full arm: read the chained logits of the proposal rows only
                    for (int32_t i = 0; i < a4_proposal_k; ++i) {
                        common_sampler_sample(smpl, ctx_dft, beg + i, true);

                        const auto * cur_p = common_sampler_get_candidates(smpl, true);
                        const llama_token id = cur_p->data[0].id;

                        common_sampler_accept(smpl, id, true);
                        result.push_back(id);
                    }

                    // note: the former DEV ONLY draft-logits pool source is gone - the A4 full head
                    // only produces head_k logits rows, so the lookahead rows are only reachable
                    // through the target aux head
                    t_full_us = a4_timing ? ggml_time_us() - t_full0 : 0;
                }

                // task-22 grouping control: LLAMA_A4_FORCE_REJECT_CYCLE=N keeps the pool graph and the
                // REAL pool ids, but replaces the proposals with deliberately wrong tokens so the caller
                // rejects all of them (a_k=0, one token committed). Isolates "all-reject grouping" from
                // "pool graph execution" (the latter is clean per the B43r control).
                // a4_prepare() already counted THIS cycle, so the current index is `counters` (no +1).
                // (the FORCE knob matches before that increment, where +1 is correct -> hence the two
                //  different expressions; always cross-check with the A4CYCLE committed value.)
                const int64_t cyc_now = a4_n_pool_cycles + a4_n_full_cycles;

                // roadmap (1a)/(2): drop all proposals for this cycle -> the caller decodes a single row
                if (a4_armed && !result.empty()) {
                    // note: require that the previous cycle actually PROPOSED something - otherwise a
                    // 0-proposal cycle (n_draft == 0) would look like "all rejected" and the resync
                    // would stick forever, turning the whole run into non-speculative decoding.
                    const bool resync = a4_resync_after_reject() &&
                        a4[seq_id].last_n_draft > 0 && a4[seq_id].last_accepted == 0 &&
                        cyc_now != a4_last_nospec_cycle + 1; // never two resync cycles in a row
                    if (resync || a4_guard_unsafe) {
                        LOG_INF("%s: A4NOSPEC: cycle=%" PRId64 " (%s) -> 0 proposals (last_accepted=%d)\n",
                                __func__, cyc_now, resync ? "resync after reject" : "margin guard",
                                (int) a4[seq_id].last_accepted);
                        result.clear();
                        // the target will decode only the committed row; do not leave this
                        // cycle's aux upload pending for that non-verify decode
                        llama_set_aux_hidden(params.ctx_tgt, seq_id, nullptr);
                        a4_last_nospec_cycle = cyc_now;
                    }
                }
                if (a4_armed && rt_cfg.a4_force_reject_cycles.count(cyc_now) != 0 && !result.empty()) {
                    for (size_t i = 0; i < result.size(); ++i) {
                        // ids 7,8,9,... : valid tokens, effectively never the target argmax here
                        result[i] = (llama_token) (7 + (int) (i % 8));
                    }
                    LOG_INF("%s: A4REJECT: proposals overridden on cycle=%d committed=%" PRId64 " (forcing a_k=0)\n",
                            __func__, (int) cyc_now, a4_committed_tokens);
                }

                if (a4_timing) {
                    // A4TIME: host/backend stages of one cycle (us).
                    //   draft_us  = the whole draft decode (7-row trunk + pool/full head + chain)
                    //   target_us = caller gap since the previous draft() end, i.e. target verify
                    //               decode + host sampling + batch build (the impl does not call the
                    //               target decode itself, so this is the host-side proxy)
                    const bool pool_now = a4_pool_mode[seq_id] != 0;
                    if (pool_now) {
                        a4tm_n_pool++; a4tm_draft_pool += t_draft_us; a4tm_target_pool += t_target_us;
                        a4tm_aux_pool += t_aux_us; a4tm_pool_us_sum += a4_last_pool_us;
                    } else {
                        a4tm_n_full++; a4tm_draft_full += t_draft_us; a4tm_target_full += t_target_us;
                        a4tm_aux_full += t_aux_us; a4tm_full_us_sum += t_full_us;
                    }
                    const int64_t t_total = t_target_us + t_draft_us + t_aux_us + a4_last_pool_us + t_full_us;
                    LOG_INF("A4TIME seq=%d cycle=%" PRId64 " mode=%s target_us=%" PRId64 " draft_us=%" PRId64
                            " aux_us=%" PRId64 " pool_us=%" PRId64 " full_us=%" PRId64 " total_us=%" PRId64
                            " | mean_pool target=%" PRId64 " draft=%" PRId64 " aux=%" PRId64 " pool=%" PRId64
                            " | mean_full target=%" PRId64 " draft=%" PRId64 " aux=%" PRId64 " full=%" PRId64 "\n",
                            (int) seq_id, a4_n_pool_cycles + a4_n_full_cycles, pool_now ? "pool" : "full",
                            t_target_us, t_draft_us, t_aux_us, a4_last_pool_us, t_full_us, t_total,
                            a4tm_n_pool ? a4tm_target_pool/a4tm_n_pool : 0, a4tm_n_pool ? a4tm_draft_pool/a4tm_n_pool : 0,
                            a4tm_n_pool ? a4tm_aux_pool/a4tm_n_pool : 0, a4tm_n_pool ? a4tm_pool_us_sum/a4tm_n_pool : 0,
                            a4tm_n_full ? a4tm_target_full/a4tm_n_full : 0, a4tm_n_full ? a4tm_draft_full/a4tm_n_full : 0,
                            a4tm_n_full ? a4tm_aux_full/a4tm_n_full : 0, a4tm_n_full ? a4tm_full_us_sum/a4tm_n_full : 0);
                }

                // T13 instrumentation: remember this cycle's mode + proposal count; accept() adds a_k
                a4_pend_mode    [seq_id] = a4_pool_mode[seq_id] ? 1 : 0;
                a4_pend_ndraft  [seq_id] = (int32_t) result.size();
                a4_pend_verified[seq_id] = (int32_t) result.size();
                if (result.empty()) {
                    llama_set_aux_hidden(params.ctx_tgt, seq_id, nullptr);
                    a4_pend_ndraft[seq_id] = -1;
                    a4_pend_verified[seq_id] = -1;
                }
                st.last_n_draft = dp.n_max > 0 ? std::min((int32_t) result.size(), (int32_t) dp.n_max)
                                               : (int32_t) result.size();
                if (a4_timing) {
                    a4_last_draft_end_us = ggml_time_us();
                }
            } else if (selector_top_k) {
                const auto & plan = adapt_plan[seq_id];
                const float eff_p_min     = plan.p_min;
                const float eff_p_min_ext = plan.p_min_ext;
                const int32_t n_base_pos  = plan.n_base_pos;
                const int32_t max_emit    = std::min<int32_t>(std::max<int32_t>(0, n_block_tokens - 1), plan.n_max);

                if (ddtree_active && dp.ddtree_result != nullptr && max_emit >= 1) {
                    const llama_model * model_tgt = llama_get_model(params.ctx_tgt);
                    int32_t row_cap = std::min<int32_t>({ ddtree_cfg.effective_max_rows(), 8, max_emit + 1 });
                    if (llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt)) {
                        row_cap = std::min<int32_t>(row_cap, (int32_t) llama_n_rs_seq(params.ctx_tgt) + 1);
                    }
                    if (row_cap >= 2) {
                        common_speculative_ddtree_config step_cfg = ddtree_cfg;
                        step_cfg.max_rows  = row_cap;
                        step_cfg.max_depth = std::min<int32_t>(ddtree_cfg.effective_max_depth(), max_emit);

                        auto & tree = *dp.ddtree_result;
                        const float temp = step_cfg.effective_temp();
                        const int32_t top_k = step_cfg.effective_top_k();

                        std::vector<llama_token> step_toks((size_t) selector_top_k);
                        std::vector<float>       step_scores((size_t) selector_top_k);

                        // Prefer direct host selector (LLAMA_Q4_DFLASH_SEL_CPU=1) to avoid the 35-node
                        // HTP->CPU graph split; fall back to device lattice (t_h_pre_norm) when unavailable.
                        std::vector<llama_token> probe_toks((size_t) selector_top_k);
                        std::vector<float>       probe_scores((size_t) selector_top_k);
                        const int32_t n_probe = llama_dflash_selector_score_step(
                                ctx_dft, a4_block_idx[seq_id], /*step_pos=*/1, dp.id_last,
                                probe_toks.data(), probe_scores.data(), selector_top_k);

                        bool expanded = false;
                        if (n_probe >= 0) {
                            expanded = true;
                            tree.expand_conditional(dp.id_last, step_cfg,
                                [&](int32_t child_depth, llama_token parent_tok, int32_t,
                                    std::vector<common_speculative_ddtree_cand> & out) {
                                    if (child_depth <= 0 || child_depth > max_emit) {
                                        return;
                                    }
                                    if (child_depth == 1 && parent_tok == dp.id_last) {
                                        if (n_probe > 0) {
                                            common_speculative_ddtree_topk_from_subset(
                                                probe_toks.data(), probe_scores.data(), n_probe, temp, top_k, out);
                                        }
                                        return;
                                    }
                                    const int32_t nk = llama_dflash_selector_score_step(
                                            ctx_dft, a4_block_idx[seq_id], child_depth, parent_tok,
                                            step_toks.data(), step_scores.data(), selector_top_k);
                                    if (nk > 0) {
                                        common_speculative_ddtree_topk_from_subset(
                                            step_toks.data(), step_scores.data(), nk, temp, top_k, out);
                                    }
                                });
                        } else {
                            const float * lattice = llama_get_embeddings_pre_norm(ctx_dft);
                            if (lattice && llama_pre_norm_valid(ctx_dft)) {
                                expanded = true;
                                const int32_t lim = std::min<int32_t>(n_block_tokens, max_emit + 1);
                                tree.expand_conditional(dp.id_last, step_cfg,
                                    [&](int32_t child_depth, llama_token parent_tok, int32_t,
                                        std::vector<common_speculative_ddtree_cand> & out) {
                                        if (child_depth <= 0 || child_depth >= lim) {
                                            return;
                                        }
                                        int32_t pred_rank = 0;
                                        if (child_depth >= 2) {
                                            const float * prev_row = lattice + (size_t) (beg + child_depth - 1) * n_embd_dec;
                                            pred_rank = -1;
                                            for (int32_t k = 0; k < selector_top_k; ++k) {
                                                if ((llama_token) prev_row[k] == parent_tok) {
                                                    pred_rank = k;
                                                    break;
                                                }
                                            }
                                            if (pred_rank < 0) {
                                                return;
                                            }
                                        }
                                        const float * row = lattice + (size_t) (beg + child_depth) * n_embd_dec;
                                        const float * scores = row + selector_top_k + (size_t) pred_rank * selector_top_k;
                                        for (int32_t k = 0; k < selector_top_k; ++k) {
                                            step_toks[(size_t) k] = (llama_token) row[k];
                                        }
                                        common_speculative_ddtree_topk_from_subset(
                                            step_toks.data(), scores, selector_top_k, temp, top_k, out);
                                    });
                            } else {
                                LOG_WRN("%s: DFlash2 DDTree got neither host selector nor valid lattice; skipping draft\n", __func__);
                                tree.clear();
                                continue;
                            }
                        }

                        if (expanded) {
                            ddtree_stats.n_calls++;
                            ddtree_stats.n_total_nodes  += (uint64_t) tree.size();
                            ddtree_stats.n_total_leaves += (uint64_t) tree.n_leaves();

                            if (tree.size() <= 1) {
                                tree.clear();
                                result.clear();
                            } else if (tree.n_leaves() == 1) {
                                // Zero-overhead pure-chain fast path: clear tree so server-context takes the
                                // existing linear q4_fused_verify path (tree_verify = false, 0.00 ms tree overhead).
                                ddtree_stats.n_chain_fastpath++;
                                result = tree.extract_primary_chain();
                                tree.clear();
                            } else {
                                // Genuine branching tree (n_leaves() > 1): expose tree in *dp.ddtree_result
                                // and populate *dp.result with draft tokens [1..m-1] for uniform bookkeeping.
                                ddtree_stats.n_tree_steps++;
                                result.clear();
                                result.reserve((size_t) tree.n_draft_nodes());
                                for (int32_t u = 1; u < tree.size(); ++u) {
                                    result.push_back(tree.nodes[(size_t) u].token);
                                }
                            }
                            continue;
                        }
                    }
                }

                const int32_t call_max_emit = step_adapt_len_cfg.enabled
                    ? std::min<int32_t>(max_emit, step_adapt_len_cfg.effective_max_draft(max_emit))
                    : max_emit;
                const int32_t call_n_base = step_adapt_len_cfg.enabled
                    ? step_adapt_len_cfg.effective_min_draft(call_max_emit)
                    : n_base_pos;
                const float call_p_min_ext = step_adapt_len_cfg.enabled
                    ? std::max(eff_p_min_ext, step_adapt_len_cfg.effective_selector_cutoff())
                    : eff_p_min_ext;
                llama_token chain_stack[64];
                std::vector<llama_token> chain_heap;
                llama_token * chain_ptr = chain_stack;
                if (call_max_emit > 64) {
                    chain_heap.resize((size_t) call_max_emit);
                    chain_ptr = chain_heap.data();
                }
                const int32_t n_chain = llama_dflash_selector_decode_chain_ex(
                        ctx_dft, a4_block_idx[seq_id], dp.id_last, eff_p_min,
                        call_n_base, call_p_min_ext,
                        chain_ptr, call_max_emit);
                if (n_chain >= 0) {
                    const int32_t n_emit = step_adapt_len_cfg.enabled
                        ? common_speculative_adaptive_len_snap_down(step_adapt_len_cfg, n_chain, max_emit)
                        : n_chain;
                    if (step_adapt_len_cfg.enabled && max_emit > 0) {
                        adapt_len_stats.record(max_emit, n_emit, /*fallback_invalid=*/false);
                    }
                    result.insert(result.end(), chain_ptr, chain_ptr + n_emit);
                } else {
                    const float * lattice = llama_get_embeddings_pre_norm(ctx_dft);
                    if (!lattice || !llama_pre_norm_valid(ctx_dft)) {
                        LOG_WRN("%s: DFlash2 selector produced neither host chain nor valid lattice; skipping draft\n", __func__);
                        continue;
                    }

                    int32_t predecessor = 0;
                    float cum_p = 1.0f;
                    const int32_t lim = std::min<int32_t>(n_block_tokens, max_emit + 1);
                    std::vector<float> cand_probs;
                    if (adapt_len_cfg.enabled) {
                        cand_probs.reserve((size_t) std::max<int32_t>(0, lim - 1));
                    }
                    for (int32_t i = 1; i < lim; ++i) {
                        const float * row = lattice + (size_t) (beg + i) * n_embd_dec;
                        const float * scores = row + selector_top_k + (size_t) predecessor * selector_top_k;

                        predecessor = (int32_t) std::distance(scores,
                                std::max_element(scores, scores + selector_top_k));
                        float p_step = 1.0f;
                        if (eff_p_min > 0.0f || eff_p_min_ext > 0.0f || adapt_len_cfg.enabled) {
                            // Cumulative joint survival probability prod_{j=1..i} softmax(scores_j)[argmax].
                            // Token i is only accepted if tokens 1..i-1 are also accepted, so gating on the
                            // running product yields higher acceptance rate at matched accepted length than
                            // marginal per-step p_sel. Keep position 1 un-pruned so confidence truncation
                            // never collapses a decode step to 0-draft verification.
                            float sum = 0.0f;
                            for (int32_t k = 0; k < selector_top_k; ++k) {
                                sum += std::exp(scores[k] - scores[predecessor]);
                            }
                            p_step = (sum > 0.0f && std::isfinite(sum)) ? (1.0f / sum) : 0.0f;
                            cum_p *= p_step;
                            if (i >= 2 && (eff_p_min > 0.0f || eff_p_min_ext > 0.0f)) {
                                const float thr = (n_base_pos > 0 && i > n_base_pos && eff_p_min_ext > 0.0f)
                                    ? std::max(eff_p_min, eff_p_min_ext)
                                    : eff_p_min;
                                if (thr > 0.0f && cum_p < thr) {
                                    if (std::isfinite(p_step)) {
                                        io.step_pruned_prob[seq_id] = std::min(1.0f, std::max(0.0f, p_step));
                                    }
                                    break;
                                }
                            }
                        }
                        if (adapt_len_cfg.enabled) {
                            cand_probs.push_back(p_step);
                        }
                        result.push_back((llama_token) row[predecessor]);
                    }
                    apply_adaptive_len_trunc(seq_id, step_adapt_len_cfg, cand_probs, max_emit, step_obs_p_geo, result);
                }

            } else if (is_dspark) {
                // DSpark predicts the next token from position 0 and optionally truncates
                // at the first position below the confidence threshold (with stricter cumulative
                // survival gating for adaptive extension positions beyond n_base_pos).
                const auto & plan = adapt_plan[seq_id];
                const auto confidence_override = [&dp]() -> std::optional<float> {
                    float value;
                    if (dp.duplex_first_row_p_min_cal && common_runtime_config::parse_f32_env(
                            common_runtime_config::raw_env("OMNI_DSPARK_CONF_THRESHOLD"), value)) {
                        return std::clamp(value, 0.0f, 0.99f);
                    }
                    return std::nullopt;
                }();
                const float eff_p_min     = confidence_override.value_or(plan.p_min);
                const float eff_p_min_ext = plan.p_min_ext;
                float first_p_min = eff_p_min;
                if (!confidence_override && dp.duplex_first_row_p_min_cal &&
                    rt_cfg.dspark_media_features && plan.p_min == 0.50f) {
                    // A single proposal pays for B=2 once its acceptance clears
                    // the verify/B=1 cost ratio. Keep extension rows conservative.
                    const int window = dp.eff_window_slots;
                    first_p_min = window >= 56 ? 0.30f : window > 0 && window < 48 ? 0.40f : 0.35f;
                }
                const int32_t n_base_pos  = plan.n_base_pos;
                const float * raw_conf = (eff_p_min > 0.0f || eff_p_min_ext > 0.0f || adapt_len_cfg.enabled)
                    ? llama_get_embeddings_pre_norm(ctx_dft)
                    : nullptr;
                const float * conf = (raw_conf && llama_pre_norm_valid(ctx_dft)) ? raw_conf : nullptr;
                const int32_t lim = std::min<int32_t>(n_block_tokens, plan.n_max);
                float cum_p = 1.0f;
                std::vector<float> cand_probs;
                if (adapt_len_cfg.enabled) {
                    cand_probs.reserve((size_t) std::max<int32_t>(0, lim));
                }

                for (int32_t i = 0; i < lim; ++i) {
                    const int32_t idx = beg + i;
                    float p_step = -1.0f;

                    if (conf) {
                        const float c = std::clamp(conf[(size_t) idx * n_embd_dec], 0.0f, 1.0f);
                        p_step = c;
                        cum_p *= c;
                        const float cutoff = i == 0 ? first_p_min : eff_p_min;
                        if (cutoff > 0.0f && c < cutoff) {
                            dp.first_row_confidence_rejected |= (i == 0);
                            io.step_pruned_prob[seq_id] = c;
                            break;
                        }
                        if (n_base_pos > 0 && i >= n_base_pos && eff_p_min_ext > 0.0f && cum_p < eff_p_min_ext) {
                            io.step_pruned_prob[seq_id] = c;
                            break;
                        }
                    }

                    common_sampler_sample(smpl, ctx_dft, idx, true);

                    const auto * cur_p = common_sampler_get_candidates(smpl, true);

                    for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                        LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                                seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                                common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                    }

                    const llama_token id = cur_p->data[0].id;

                    common_sampler_accept(smpl, id, true);

                    if (adapt_len_cfg.enabled) {
                        cand_probs.push_back(p_step >= 0.0f ? p_step : cur_p->data[0].p);
                    }
                    result.push_back(id);
                }
                apply_adaptive_len_trunc(seq_id, step_adapt_len_cfg, cand_probs, lim, step_obs_p_geo, result);
            } else {
                // greedily read the predicted block at this sequence's noise positions 1..n_block_tokens-1
                const auto & plan = adapt_plan[seq_id];
                const int32_t lim = std::min<int32_t>(n_block_tokens, plan.n_max + 1);
                std::vector<float> cand_probs;
                if (adapt_len_cfg.enabled) {
                    cand_probs.reserve((size_t) std::max<int32_t>(0, lim - 1));
                }
                for (int32_t i = 1; i < lim; ++i) {
                    common_sampler_sample(smpl, ctx_dft, beg + i, true);

                    const auto * cur_p = common_sampler_get_candidates(smpl, true);

                    for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                        LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                                seq_id, k, i - 1, cur_p->data[k].id, cur_p->data[k].p,
                                common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                    }

                    const llama_token id = cur_p->data[0].id;
                    const float eff_p_min = plan.p_min;

                    if (cur_p->data[0].p < eff_p_min) {
                        if (std::isfinite(cur_p->data[0].p)) {
                            io.step_pruned_prob[seq_id] = std::min(1.0f, std::max(0.0f, cur_p->data[0].p));
                        }
                        break;
                    }

                    common_sampler_accept(smpl, id, true);

                    if (adapt_len_cfg.enabled) {
                        cand_probs.push_back(cur_p->data[0].p);
                    }
                    result.push_back(id);
                }
                apply_adaptive_len_trunc(seq_id, step_adapt_len_cfg, cand_probs, plan.n_max, step_obs_p_geo, result);
            }
        }
        if (io_adapt_cfg.enabled && t_draft_io0 > 0) {
            const float draft_ms = std::max(0.0f, (float) (ggml_time_us() - t_draft_io0) / 1000.0f);
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_block_beg[seq_id] >= 0 && io.step_active[seq_id]) {
                    io.step_draft_ms[seq_id] = draft_ms;
                }
            }
        }
    }

    void set_verified(llama_seq_id seq_id, uint16_t n_verified) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (ngram_last_step[seq_id]) {
            ngram_state[seq_id].on_verified((int32_t) n_verified);
        } else if (io.step_active[seq_id]) {
            io.last_verified[seq_id] = (int32_t) n_verified;
        } else {
            io.last_verified[seq_id] = (int32_t) n_verified;
            adapt_state[seq_id].on_verified((int32_t) n_verified);
        }
        if (!a4_armed) {
            return;
        }
        if (n_verified == 0) {
            llama_set_aux_hidden(params.ctx_tgt, seq_id, nullptr);
            a4_pend_ndraft[seq_id] = -1;
            a4_pend_verified[seq_id] = -1;
            a4[seq_id].last_n_draft = 0;
            return;
        }
        a4_pend_verified[seq_id] = (int32_t) n_verified;
        // pool admission must see the number actually sent to the verifier, not the untruncated
        // draft() result
        a4[seq_id].last_n_draft = (int32_t) n_verified;
    }

    void draft_empty(llama_seq_id seq_id) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (ngram_last_step[seq_id]) {
            ngram_state[seq_id].on_verified(0);
            ngram_last_step[seq_id] = 0;
        }
        adapt_state[seq_id].last_n_verified = 0;
        io.clear_step_on_empty((size_t) seq_id);
        if (!a4_armed) {
            return;
        }
        a4_n_empty_cycles++;
        llama_set_aux_hidden(params.ctx_tgt, seq_id, nullptr);
        a4_pend_ndraft[seq_id] = -1;
        a4_pend_verified[seq_id] = -1;
        if (a4_stats) {
            const int64_t cycle = a4_n_pool_cycles + a4_n_full_cycles;
            LOG_INF("A4STAT seq=%d cycle=%" PRId64 " mode=none n_draft=0 a_k=0 committed=0 "
                    "trunc=0 empty=1 src=none\n", (int) seq_id, cycle);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (!is_other) {
            if (ngram_last_step[seq_id]) {
                ngram_state[seq_id].on_accept(ngram_cfg, (int32_t) n_accepted);
                ngram_last_step[seq_id] = 0;
            } else if (io_adapt_cfg.enabled && io.step_active[seq_id]) {
                io.observe_accept(io_adapt_cfg, params.ctx_tgt, (size_t) seq_id, (int32_t) n_accepted);
            } else {
                adapt_state[seq_id].on_accept(adapt_cfg, 0, (int32_t) n_accepted);
                if (!a4_armed && io.last_verified[seq_id] > 0) {
                    // Multi-seq (--parallel >= 2) or non-MoE path: keep lightweight per-seq p_geo EMA live
                    // so LLAMA_SPEC_PRUNE_BYPASS_P_GEO works symmetrically with draft-dspine.
                    io.state[seq_id].observe_acceptance_only(
                            io.last_verified[seq_id], (int32_t) n_accepted,
                            io.step_k_planned[seq_id], io.step_pruned_prob[seq_id]);
                }
            }
            io.clear_step_after_accept((size_t) seq_id);
        }
        if (!a4_armed) {
            return;
        }
        // remember how many drafts the target accepted: a full acceptance unlocks the pool arm
        // on the next cycle (PLAN §3 "pool 仅当上一轮全接受")
        a4[seq_id].last_accepted = (int32_t) n_accepted;
        a4_committed_tokens += (int64_t) n_accepted + 1;

        if (!a4_stats) {
            a4_pend_verified[seq_id] = -1;
            a4_pend_ndraft[seq_id] = -1;
            return;
        }
        const int32_t n_verified = a4_pend_verified[seq_id] >= 0
            ? a4_pend_verified[seq_id] : a4_pend_ndraft[seq_id];
        if (n_verified <= 0) {
            a4_pend_verified[seq_id] = -1;
            return; // empty cycles are reported by draft_empty(), not accept()
        }
        const int32_t n_draft = std::min(n_verified, a4_proposal_k);
        const int32_t a_k   = std::min<int32_t>((int32_t) n_accepted, n_draft);
        const int32_t mode  = a4_pend_mode[seq_id];
        const bool    trunc = n_verified < a4_proposal_k;

        if (trunc) {
            a4_n_trunc_cycles++;
        } else {
            a4_n_valid_cycles++;
            a4_sum_a_valid += a_k;
        }
        a4_hist_a_k    [a_k]++;
        a4_hist_n_draft[n_draft]++;

        const int64_t cycle = a4_n_pool_cycles + a4_n_full_cycles;
        // frozen semantics: the `src` field describes *this* cycle's pool, so a full cycle is "none"
        // (previously the stale pool_from_target flag leaked "target" into full rows - T13 caught it)
        const char * src = (mode && a4[seq_id].pool_from_target) ? "target" : "none";
        LOG_INF("A4STAT seq=%d cycle=%" PRId64 " mode=%s n_draft=%d a_k=%d committed=%d trunc=%d src=%s\n",
                (int) seq_id, cycle, mode ? "pool" : "full", n_draft, a_k, a_k + 1, trunc ? 1 : 0, src);

        a4_pend_verified[seq_id] = -1;
        a4_pend_ndraft  [seq_id] = -1;

        // every 8 cycles: short runs (n=64 -> ~20-30 cycles) must also produce at least one summary
        if (cycle > 0 && cycle % 8 == 0) {
            a4_emit_summary(cycle);
        }
    }

    // cumulative A4STAT snapshot (also emitted from the destructor for the trailing partial batch)
    void a4_emit_summary(int64_t cycle) {
        std::string a_k_hist;
        std::string n_draft_hist;
        for (int32_t i = 0; i <= a4_proposal_k; ++i) {
            if (a4_hist_a_k[i] > 0) {
                a_k_hist += (a_k_hist.empty() ? "" : ",") + std::to_string(i) + ":" + std::to_string(a4_hist_a_k[i]);
            }
            if (a4_hist_n_draft[i] > 0) {
                n_draft_hist += (n_draft_hist.empty() ? "" : ",") + std::to_string(i) + ":" + std::to_string(a4_hist_n_draft[i]);
            }
        }
        // TPC numerator and denominator use the same non-truncated, verified cycles; empty
        // (zero-proposal) cycles are reported separately and never enter either side.
        LOG_INF("A4STAT summary cycles=%" PRId64 " pool=%" PRId64 " full=%" PRId64 " target=%" PRId64
                " trunc=%" PRId64 " valid=%" PRId64 " empty=%" PRId64
                " a_k_hist=%s n_draft_hist=%s tpc=%.4f\n",
                cycle, a4_n_pool_cycles, a4_n_full_cycles, a4_n_pool_target, a4_n_trunc_cycles,
                a4_n_valid_cycles, a4_n_empty_cycles,
                a_k_hist.empty() ? "-" : a_k_hist.c_str(),
                n_draft_hist.empty() ? "-" : n_draft_hist.c_str(),
                a4_n_valid_cycles > 0 ? 1.0 + (double) a4_sum_a_valid / (double) a4_n_valid_cycles : 0.0);
    }

    bool need_embd() const override {
        return false;
    }

    bool need_target_logits() const override {
        // The next draft reads the margins from this verify batch.
        return a4_armed && (a4_guard_tau() > 0.0f || a4_guard_log() || rt_cfg.spec_margin_dbg);
    }

    bool can_defer_process() const override {
        if (a4_armed) {
            return false;
        }
        return defer_process_cfg;
    }

    void record_ddtree_branch_win() override {
        ddtree_stats.n_branch_accepted++;
    }

    void print_extra_stats() const override {
        const char * name = is_dspark ? "draft-dspark" : "draft-dflash";
        if (ddtree_stats.n_calls > 0) {
            const double chain_pct = 100.0 * (double) ddtree_stats.n_chain_fastpath / (double) ddtree_stats.n_calls;
            const double avg_nodes = (double) ddtree_stats.n_total_nodes / (double) ddtree_stats.n_calls;
            const double avg_leaves = (double) ddtree_stats.n_total_leaves / (double) ddtree_stats.n_calls;
            LOG_INF("statistics %16s: ddtree calls=%" PRIu64 " chain_fastpath=%" PRIu64 " (%.1f%%) "
                    "tree_steps=%" PRIu64 " avg_nodes=%.2f avg_leaves=%.2f branch_wins=%" PRIu64 "\n",
                    name,
                    ddtree_stats.n_calls, ddtree_stats.n_chain_fastpath, chain_pct,
                    ddtree_stats.n_tree_steps, avg_nodes, avg_leaves, ddtree_stats.n_branch_accepted);
        }
        common_speculative_print_adaptive_len_stats(name, adapt_len_cfg, adapt_len_stats);
        io.print_stats(name, io_adapt_cfg);
        common_speculative_print_ngram_stats(name, ngram_cfg, ngram_state, /*include_neural_preempt=*/true);
    }
};

} // namespace

std::unique_ptr<common_speculative_impl> common_speculative_make_draft_dflash(
        const common_params_speculative & params, uint32_t n_seq, common_speculative_type type) {
    return std::make_unique<common_speculative_impl_draft_dflash>(params, n_seq, type);
}
