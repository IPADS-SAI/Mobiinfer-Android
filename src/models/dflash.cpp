#include "models.h"

#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include "llama-context.h" // context-owned DFlash A4 state (llama_dflash_a4_state)
#include "llama-ext.h" // T10 aux head channel: llama_set_aux_head / llama_get_aux_logits (C++ linkage)
#include "llama-model-config.h"

#include <algorithm>
#include <cmath>
#include <vector>

// ===========================================================================
// G2-A4 (draft-pool) support
//
// The A4 arm keeps the 4-row target verify batch unchanged and only replaces the
// *draft* side full-vocab LM head with a restricted one:
//
//   block  = 7 rows [anchor, MASK x 6] at positions q..q+6, one ubatch
//   rows 0..head_k-1   -> candidates (propagated by the Markov chain)
//   rows head_k+1..    -> lookahead rows, their post-norm hidden goes to the
//                         target aux head, whose logits build the next pool
//
// In pool mode the graph
//   * gathers n_pool lm_head rows per pool (first + shared) and applies them to the
//     head_k candidate hidden rows -> base logits [n_pool, head_k]
//   * runs the Markov chain inside that restricted space
//       z_i = base_i[pool_i] + W2[pool_i] . W1[prev_i],  prev_0 = anchor token
//     where W1 is gathered full (all vocab rows) and W2 only for the pool rows
//   * publishes z through the masked pre-norm channel (see the layout note below)
//
// PLUMBING:
//   * the arm topology (block/head/aux rows, pool size) is owned by the draft
//     context and copied into llm_graph_params, so it participates in graph
//     reuse and cannot leak between two contexts
//   * the per-decode pool ids / anchor / mode stay in the context-owned state and
//     are read by the graph input at set_input() (still one drafting sequence per
//     draft context, matching --parallel 1)
//   * the aux hidden rows and z are published by *reusing* the masked pre-norm
//     channel (llama_get_embeddings_pre_norm) instead of a dedicated graph output;
//     layout per block of block_rows:  slot 0..aux_rows-1 = aux hidden rows,
//                                     slot head_k..head_k+aux_rows-1 = z[0..n_pool) padded
//   * the dev-only pool source (draft's own full-vocab rows) is not the A4 arm
// ===========================================================================

namespace {

// vocab-id ordered pool -> the ids are used verbatim for both the lm_head gather and
// the W2 gather, so the two gathers are guaranteed to be in the same order.
bool a4_ids_valid(const std::vector<int32_t> & ids, int32_t n_vocab) {
    for (int32_t id : ids) {
        if (id < 0 || id >= n_vocab) {
            return false;
        }
    }
    return true;
}

} // namespace

// `llama_dflash_a4_*` are declared (with LLAMA_API) in llama-ext.h. C++ linkage there and here.

// whether the loaded draft model really carries the DSpark Markov head. Selecting the
// `draft-dspark` speculative type is not proof: a plain DFlash GGUF would pass that check and
// then abort in the pool graph.
bool llama_model_dflash_a4_supported(const struct llama_model * model) {
    if (model == nullptr || model->arch != LLM_ARCH_DFLASH) {
        return false;
    }
    const auto * model_dflash = static_cast<const llama_model_dflash *>(model);
    return model_dflash->dspark_markov_w1 != nullptr &&
           model_dflash->dspark_markov_w2 != nullptr &&
           model_dflash->dflash_shortlist_ids == nullptr;
}

bool llama_dflash_a4_supported(const struct llama_context * ctx_dft) {
    return ctx_dft != nullptr && llama_model_dflash_a4_supported(llama_get_model(ctx_dft));
}

// arm the A4 draft graph for a single draft context (called from common/speculative.cpp)
void llama_dflash_a4_arm(
        struct llama_context * ctx_dft,
        int32_t n_pool, int32_t head_k, int32_t aux_rows, int32_t block_rows) {
    auto & st = ctx_dft->dflash_a4();
    st.armed      = n_pool > 0 && head_k > 0 && block_rows > head_k;
    st.n_pool     = n_pool;
    st.head_k     = head_k;
    st.aux_rows   = aux_rows;
    st.block_rows = block_rows;
    st.pool_mode  = false;
    st.decode_active = false;
    st.seq_id     = -1;
    st.anchor     = -1;
    st.ids_first.assign(n_pool > 0 ? n_pool : 0, 0);
    st.ids_shared.assign(n_pool > 0 ? n_pool : 0, 0);
}

// release the A4 graph state when its owning speculative implementation is destroyed
void llama_dflash_a4_disarm(struct llama_context * ctx_dft) {
    ctx_dft->dflash_a4() = {};
}

// clear the per-decode A4 marker after the draft decode (success or failure)
void llama_dflash_a4_clear_decode(struct llama_context * ctx_dft) {
    ctx_dft->dflash_a4().decode_active = false;
}

// fill the per-decode pool state (called right before the draft llama_decode)
void llama_dflash_a4_set_pool(
        struct llama_context * ctx_dft, llama_seq_id seq_id,
        const int32_t * ids_first, const int32_t * ids_shared, int32_t n_pool,
        int32_t anchor, bool pool_mode) {
    auto & st = ctx_dft->dflash_a4();
    GGML_ASSERT(st.armed && "G2-A4: set_pool() before arm()");
    GGML_ASSERT(n_pool == st.n_pool && "G2-A4: pool size changed between arm and set_pool");

    if (st.seq_id >= 0 && st.seq_id != seq_id) {
        // a different sequence is drafting -> the previous pool cannot be reused
        GGML_ABORT("%s: G2-A4 prototype supports a single drafting sequence (seq %d -> %d)\n",
                __func__, (int) st.seq_id, (int) seq_id);
    }

    st.seq_id    = seq_id;
    st.anchor    = anchor;
    st.pool_mode = pool_mode;
    // mark exactly this decode as the A4 draft block; an ordinary decode on the same context
    // (same token count, all logits) must not be mistaken for it
    st.decode_active = true;
    if (pool_mode && n_pool > 0) {
        GGML_ASSERT(ids_first && ids_shared && "G2-A4: missing pool ids");
        st.ids_first .assign(ids_first,  ids_first  + n_pool);
        st.ids_shared.assign(ids_shared, ids_shared + n_pool);

        const llama_model * model   = llama_get_model(ctx_dft);
        const int32_t       n_vocab = (int32_t) llama_vocab_n_tokens(llama_model_get_vocab(model));
        GGML_ASSERT(n_vocab > 0);
        GGML_ASSERT(a4_ids_valid(st.ids_first,  n_vocab) &&
                    a4_ids_valid(st.ids_shared, n_vocab) &&
                    "G2-A4: pool id outside of the vocabulary");
    }
}

namespace {

// graph inputs of the A4 pool arm: pool ids, anchor token and the block row indices
class llm_graph_input_a4_pool : public llm_graph_input_i {
public:
    llm_graph_input_a4_pool(const llama_dflash_a4_state * state,
            int32_t n_pool, int32_t block_rows, int32_t head_k, int32_t aux_rows, bool pool_mode) :
        state(state), n_pool(n_pool), block_rows(block_rows), head_k(head_k), aux_rows(aux_rows),
        pool_mode(pool_mode) {}

    void set_input(const llama_ubatch * ubatch) override {
        // single block per ubatch (prototype): block rows are contiguous, block-major
        GGML_ASSERT(ubatch->n_seqs_unq == 1);
        GGML_ASSERT((int32_t) ubatch->n_tokens == block_rows);

        if (pool_mode) {
            GGML_ASSERT(state != nullptr && state->armed && state->pool_mode);
            GGML_ASSERT(state->ids_first.size()  == (size_t) n_pool);
            GGML_ASSERT(ids_first != nullptr);
            // ids_shared only exists when there is more than one candidate row (head_k > 1); a
            // graph input that is never used is not allocated and writing it would crash.
            GGML_ASSERT(ids_shared == nullptr || state->ids_shared.size() == (size_t) n_pool);

            ggml_backend_tensor_set(ids_first,  state->ids_first .data(), 0, sizeof(int32_t)*n_pool);
            if (ids_shared != nullptr) {
                ggml_backend_tensor_set(ids_shared, state->ids_shared.data(), 0, sizeof(int32_t)*n_pool);
            }

            GGML_ASSERT(anchor != nullptr);
            const int32_t anchor_v = state->anchor;
            ggml_backend_tensor_set(anchor, &anchor_v, 0, sizeof(int32_t));
        } else if (ids_first != nullptr) {
            // task-22 diagnostic (LLAMA_A4_FAKEGATHER): the full arm may carry the same cross-context
            // get_rows as the pool arm; keep the ids in range even when no real pool was built.
            std::vector<int32_t> ids(n_pool);
            const bool have = state != nullptr && state->ids_first.size() == (size_t) n_pool;
            for (int32_t i = 0; i < n_pool; ++i) {
                ids[i] = have ? state->ids_first[i] : (int32_t) i; // ids < n_pool <= n_embd < n_vocab
            }
            ggml_backend_tensor_set(ids_first,  ids.data(), 0, sizeof(int32_t)*n_pool);
            if (ids_shared != nullptr) {
                ggml_backend_tensor_set(ids_shared, ids.data(), 0, sizeof(int32_t)*n_pool);
            }
        }

        // candidate rows 0..head_k-1 (pool arm only) and aux (lookahead) rows head_k+1..block_rows-1
        if (idx_cand != nullptr) {
            std::vector<int32_t> idx_c(head_k);
            for (int32_t i = 0; i < head_k; ++i) {
                idx_c[i] = i;
            }
            ggml_backend_tensor_set(idx_cand, idx_c.data(), 0, sizeof(int32_t)*head_k);
        }

        if (idx_aux != nullptr) {
            std::vector<int32_t> idx_a(aux_rows);
            for (int32_t i = 0; i < aux_rows; ++i) {
                idx_a[i] = head_k + 1 + i;
            }
            ggml_backend_tensor_set(idx_aux, idx_a.data(), 0, sizeof(int32_t)*aux_rows);
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        const uint64_t expected_mask = head_k >= 64 ? ~(uint64_t) 0 : ((uint64_t) 1 << head_k) - 1;
        return params.a4_armed && params.a4_decode &&
            llama_graph_a4_output_mask(params.ubatch, block_rows) == expected_mask &&
            params.ubatch.n_tokens   == (uint32_t) block_rows &&
            params.ubatch.n_seqs_unq == 1 &&
            // the pool arm and the full arm have a different topology -> never reuse across modes
            pool_mode == params.a4_pool_mode &&
            n_pool    == params.a4_n_pool    &&
            head_k    == params.a4_head_k    &&
            aux_rows  == params.a4_aux_rows  &&
            block_rows == params.a4_block_rows;
    }

    const llama_dflash_a4_state * state;
    const int32_t n_pool;
    const int32_t block_rows;
    const int32_t head_k;
    const int32_t aux_rows;
    const bool    pool_mode;

    ggml_tensor * ids_first  = nullptr; // I32 [n_pool]
    ggml_tensor * ids_shared = nullptr; // I32 [n_pool]
    ggml_tensor * anchor     = nullptr; // I32 [1]
    ggml_tensor * idx_cand   = nullptr; // I32 [head_k]
    ggml_tensor * idx_aux    = nullptr; // I32 [aux_rows]
};

// pre-norm channel packing: [n_embd, block_rows] per block
//   slot 0..aux_rows-1            -> draft post-norm hidden of block rows head_k+1..block_rows-1
//   slot head_k..head_k+aux_rows-1-> z[0..n_pool) padded to n_embd (pool mode only)
//   remaining slots               -> zero padding
// Reusing the masked pre-norm channel is a prototype transfer hack: llama_get_embeddings_pre_norm()
// hands exactly n_outputs rows of n_embd floats back to the host.
ggml_tensor * a4_pack_hidden(
        llm_graph_context & g, ggml_tensor * h_aux, ggml_tensor * z_pad,
        int32_t n_embd, int32_t block_rows, int32_t head_k) {
    ggml_context * ctx0 = g.ctx0;

    // layout contract (shared with the reader in common/speculative.cpp):
    //   slot 0 .. aux_rows-1              -> aux hidden (block rows head_k+1 .. block_rows-1)
    //   slot head_k .. head_k+aux_rows-1  -> z[0..pool_size) (pool arm only)
    // The z block therefore starts at head_k, NOT at aux_rows: pad the aux part up to head_k first,
    // otherwise any aux_rows != head_k (i.e. block_rows != 2*head_k+1) would silently misalign z.
    ggml_tensor * packed = h_aux; // [n_embd, aux_rows]
    GGML_ASSERT(h_aux->ne[1] <= block_rows && "G2-A4: aux rows must fit in the block");
    GGML_ASSERT(head_k >= h_aux->ne[1] && "G2-A4: head_k must be >= aux_rows (see the config validation)");
    if (h_aux->ne[1] < head_k) {
        packed = ggml_pad(ctx0, packed, 0, (int) (head_k - h_aux->ne[1]), 0, 0);
    }

    if (z_pad != nullptr) {
        packed = ggml_concat(ctx0, packed, z_pad, 1);
    }
    if (packed->ne[1] < block_rows) {
        packed = ggml_pad(ctx0, packed, 0, (int) (block_rows - packed->ne[1]), 0, 0);
    }
    GGML_ASSERT(packed->ne[1] == block_rows && packed->ne[0] == n_embd &&
                "G2-A4: packed hidden must cover exactly block_rows (head_k + max(aux_rows, head_k) <= block_rows)");
    return packed;
}

} // namespace

void llama_model_dflash::load_arch_hparams(llama_model_loader & ml) {

    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_LOGIT_SCALE,                 hparams.f_logit_scale, false);
    hparams.f_final_logit_softcapping = 0.0f;
    ml.get_key(LLM_KV_FINAL_LOGIT_SOFTCAPPING,     hparams.f_final_logit_softcapping, false);

    ml.get_key(LLM_KV_DFLASH_BLOCK_SIZE,       hparams.dflash_block_size,       false);
    ml.get_key(LLM_KV_DFLASH_CONV_KERNEL_SIZE, hparams.dflash_conv_kernel_size, false);
    ml.get_key(LLM_KV_DFLASH_CONV_GROUP_SIZE,  hparams.dflash_conv_group_size,  false);
    ml.get_key(LLM_KV_DFLASH_SELECTOR_RANK,    hparams.dflash_selector_rank,    false);
    ml.get_key(LLM_KV_DFLASH_SELECTOR_TOP_K,   hparams.dflash_selector_top_k,   false);

    // drafts for M-RoPE targets carry degenerate sections [n_rot/2, 0, 0, 0]
    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS, hparams.rope_sections, 4, false);

    if (!ml.get_arr(LLM_KV_TARGET_LAYERS, target_layer_ids, false)) {
        throw std::runtime_error("DFlash model requires 'target_layers' in GGUF metadata");
    }

    hparams.n_embd_inp_enc_impl = (uint32_t) target_layer_ids.size() * hparams.n_embd;

    LLAMA_LOG_INFO("%s: DFlash extract_layers = [", __func__);
    for (size_t i = 0; i < target_layer_ids.size(); ++i) {
        LLAMA_LOG_INFO("%d%s", target_layer_ids[i], i + 1 < target_layer_ids.size() ? ", " : "");
    }
    LLAMA_LOG_INFO("]\n");

    // optional interleaved sliding-window attention with per-layer pattern array.
    // DFlash has a single rope, so the SWA rope == main rope.
    if (ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW, hparams.n_swa, false) && hparams.n_swa > 0) {
        hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
        ml.get_key_or_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.swa_layers, hparams.n_layer);
        hparams.rope_freq_base_train_swa  = hparams.rope_freq_base_train;
        hparams.rope_freq_scale_train_swa = hparams.rope_freq_scale_train;
    }

    type = LLM_TYPE_UNKNOWN;
}

void llama_model_dflash::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    const int64_t n_embd_inp = hparams.n_embd_inp_enc();

    // DSpark = DFlash + a semi-autoregressive Markov head and Confidence head
    //
    // TODO: only Qwen3-style backbones are supported for now; other backbones (e.g. Gemma4)
    //       need their own conversion path and graph tweaks
    const struct ggml_tensor * markov_meta   = ml->get_tensor_meta("markov_w1.weight");
    const struct ggml_tensor * selector_meta = ml->get_tensor_meta("selector_hidden.weight");
    if (markov_meta && selector_meta) {
        throw std::runtime_error("DFlash model cannot carry both DSpark Markov head and DFlash2 selector weights");
    }

    if (markov_meta) {
        const int64_t dspark_markov_rank = markov_meta->ne[0];
        if (dspark_markov_rank <= 0) {
            throw std::runtime_error("DSpark markov_w1.weight has invalid rank");
        }

        // Create markov_w1 first so llama_model_base::create_tensor knows this is a DSpark model
        // and keeps dflash_shortlist_ids on the output device (avoiding per-step host/device splits).
        dspark_markov_w1 = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_W1, "weight"), { dspark_markov_rank, n_vocab }, 0);

        const struct ggml_tensor * sl_meta = ml->get_tensor_meta("dflash_shortlist.ids");
        int64_t n_w2_vocab = n_vocab;
        if (sl_meta != nullptr) {
            if (sl_meta->type != GGML_TYPE_I32 ||
                    sl_meta->ne[0] <= 0 || sl_meta->ne[0] > n_vocab ||
                    sl_meta->ne[1] != 1 || sl_meta->ne[2] != 1 || sl_meta->ne[3] != 1) {
                throw std::runtime_error("DSpark dflash_shortlist.ids must be 1D I32 with 1 <= ne[0] <= n_vocab");
            }
            const int64_t n_sl = sl_meta->ne[0];
            dflash_shortlist_ids = create_tensor(tn(LLM_TENSOR_DFLASH_SHORTLIST_IDS, "ids"), { n_sl }, 0);
            output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_sl }, 0);
            n_w2_vocab = n_sl;
            LLAMA_LOG_INFO("%s: DSpark shortlist draft head: %lld / %lld vocab\n", __func__,
                    (long long) n_sl, (long long) n_vocab);
        } else if (ml->get_tensor_meta("output.weight") != nullptr) {
            output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab }, 0);
            LLAMA_LOG_INFO("%s: DSpark dedicated full-vocab draft head loaded (%lld vocab)\n", __func__,
                    (long long) n_vocab);
        }

        dspark_markov_w2 = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_W2, "weight"), { dspark_markov_rank, n_w2_vocab }, 0);

        const auto it_has_conf = gguf_kv.find("dflash.has_confidence_head");
        const bool conf_optional = (it_has_conf != gguf_kv.end() &&
                (it_has_conf->second == "false" || it_has_conf->second == "0"));
        dspark_conf_proj   = create_tensor(tn(LLM_TENSOR_DSPARK_CONF_PROJ, "weight"),
                { n_embd + dspark_markov_rank, 1 }, conf_optional ? TENSOR_NOT_REQUIRED : 0);
        dspark_conf_proj_b = create_tensor(tn(LLM_TENSOR_DSPARK_CONF_PROJ, "bias"),   { 1 },             TENSOR_NOT_REQUIRED);

        LLAMA_LOG_INFO("%s: DFlash with DSpark markov head (rank = %lld, w2_vocab = %lld)\n", __func__,
                (long long) dspark_markov_rank, (long long) n_w2_vocab);
    }

    if (selector_meta) {
        const int64_t rank = hparams.dflash_selector_rank;
        if (rank <= 0 || hparams.dflash_block_size <= 0 || hparams.dflash_selector_top_k <= 0 ||
                hparams.dflash_conv_kernel_size <= 0 || hparams.dflash_conv_group_size <= 0) {
            throw std::runtime_error("DFlash2 model is missing conv/selector metadata");
        }
        if (n_embd % hparams.dflash_conv_group_size != 0) {
            throw std::runtime_error("DFlash2 hidden size must be divisible by conv_group_size");
        }
        if (n_embd < hparams.dflash_selector_top_k * (hparams.dflash_selector_top_k + 1)) {
            throw std::runtime_error("DFlash2 hidden size is too small for the selector lattice");
        }

        dflash_selector_prev   = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_PREV,   "weight"), { rank, n_vocab }, 0);
        dflash_selector_next   = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_NEXT,   "weight"), { rank, n_vocab }, 0);
        dflash_selector_hidden = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_HIDDEN, "weight"), { n_embd, rank }, 0);

        const struct ggml_tensor * sl_meta = ml->get_tensor_meta("dflash_shortlist.ids");
        if (sl_meta && sl_meta->ne[0] > 0) {
            const int64_t n_sl = sl_meta->ne[0];
            dflash_shortlist_ids = create_tensor(tn(LLM_TENSOR_DFLASH_SHORTLIST_IDS, "ids"), { n_sl }, 0);
            output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_sl }, 0);
            LLAMA_LOG_INFO("%s: DFlash2 shortlist draft head: %lld / %lld vocab\n", __func__,
                    (long long) n_sl, (long long) n_vocab);
        } else if (ml->get_tensor_meta("output.weight") != nullptr) {
            output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab }, 0);
            LLAMA_LOG_INFO("%s: DFlash2 dedicated full-vocab draft head loaded (%lld vocab)\n", __func__,
                    (long long) n_vocab);
        }

        LLAMA_LOG_INFO("%s: DFlash2 conv kernel = %u, group = %u, selector rank = %u, top-k = %u\n", __func__,
                hparams.dflash_conv_kernel_size, hparams.dflash_conv_group_size,
                hparams.dflash_selector_rank, hparams.dflash_selector_top_k);
    }

    fc              = create_tensor(tn(LLM_TENSOR_FC,              "weight"), { n_embd_inp, n_embd }, 0);
    output_norm_enc = create_tensor(tn(LLM_TENSOR_ENC_OUTPUT_NORM, "weight"), { n_embd }, 0); // encoder hidden_norm (after fc)
    output_norm     = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,    "weight"), { n_embd }, 0); // decoder final norm

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), { n_embd }, 0);

        layer.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", i), { n_embd, n_embd_head_k * n_head }, 0);
        layer.wk = create_tensor(tn(LLM_TENSOR_ATTN_K,   "weight", i), { n_embd, n_embd_k_gqa }, 0);
        layer.wv = create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", i), { n_embd, n_embd_v_gqa }, 0);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), { n_embd_head_k * n_head, n_embd }, 0);

        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), { n_embd_head_k }, 0);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), { n_embd_head_k }, 0);

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), { n_embd }, 0);
        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), { n_embd, n_ff }, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), { n_ff, n_embd }, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), { n_embd, n_ff }, 0);

        if (selector_meta) {
            const int64_t kernel = hparams.dflash_conv_kernel_size;
            const int64_t groups = n_embd / hparams.dflash_conv_group_size;
            const int64_t projected = 2 * kernel * groups;
            layer.dflash_attn_conv_base = create_tensor(tn(LLM_TENSOR_DFLASH_ATTN_CONV_BASE, i), { n_embd, kernel, 2 }, 0);
            layer.dflash_attn_conv_proj = create_tensor(tn(LLM_TENSOR_DFLASH_ATTN_CONV_PROJ, "weight", i), { n_embd, projected }, 0);
            layer.dflash_ffn_conv_base  = create_tensor(tn(LLM_TENSOR_DFLASH_FFN_CONV_BASE, i), { n_embd, kernel, 2 }, 0);
            layer.dflash_ffn_conv_proj  = create_tensor(tn(LLM_TENSOR_DFLASH_FFN_CONV_PROJ,  "weight", i), { n_embd, projected }, 0);
        }
    }
}

std::unique_ptr<llm_graph_context> llama_model_dflash::build_arch_graph(const llm_graph_params & params) const {
    switch (params.gtype) {
        case LLM_GRAPH_TYPE_ENCODER:
            return std::make_unique<graph<true>>(*this, params);
        case LLM_GRAPH_TYPE_DEFAULT:
        case LLM_GRAPH_TYPE_DECODER:
            return std::make_unique<graph<false>>(*this, params);
        default:
            GGML_ABORT("invalid graph type");
    };
}

template <>
ggml_tensor * llama_model_dflash::graph<true>::build_inp_embd_enc() const {
    auto inp_target = std::make_unique<llm_graph_input_embd>(hparams.n_embd_inp_enc());

    inp_target->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp_enc(), n_tokens);
    ggml_set_input(inp_target->embd);

    ggml_tensor * cur = inp_target->embd;
    cb(cur, "inp_embd", -1);

    res->add_input(std::move(inp_target));

    return cur;
}

// DFlash Encoder: processes target model features through feature fusion layer
// Experimental provenance labels for callback boundaries and local fusion bisection.
static void q4_dflash_tag_graph(ggml_cgraph * graph, const char * prefix) {
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        ggml_tensor * node = ggml_graph_node(graph, i);
        const std::string original = node->name;
        // FA auto-selection inspects the original __fattn__ prefix during
        // reserve. Keep that prefix intact for local no-fusion provenance.
        if (strcmp(prefix, "q4_nf/") == 0) {
            ggml_format_name(node, "%s/q4_nf", original.c_str());
        } else {
            ggml_format_name(node, "%s%s", prefix, original.c_str());
        }
    }
}

template <>
llama_model_dflash::graph<true>::graph(const llama_model & model, const llm_graph_params & params) : llm_graph_context(params) {
    ggml_tensor * cur = build_inp_embd_enc();

    cur = build_lora_mm(model.fc, cur);
    cb(cur, "fc_out", -1);

    cur = build_norm(cur, model.output_norm_enc, NULL, LLM_NORM_RMS, -1);
    cb(cur, "enc_norm_out", -1);

    ggml_set_output(cur);
    res->t_h_pre_norm = cur;

    ggml_build_forward_expand(gf, cur);
    const llama_model_config mcfg = llama_model_config::from_env();
    if (mcfg.dflash_tag_enc()) q4_dflash_tag_graph(gf, "q4_enc/");
    if (mcfg.dflash_tag_nf())  q4_dflash_tag_graph(gf, "q4_nf/");
}

// DSpark (DFlash + Markov & Confidence head): Markov bias on the draft logits, chained per block position
// G2-A4: n_chain > 0 restricts the Markov chain to the first n_chain block rows
// (the proposal rows); the remaining rows keep their unbiased base logits so that they
// can be used as "base" pool logits. n_chain == 0 keeps the legacy full-block chain
// (and the confidence broadcast channel).
// n_block_rows: real ubatch rows per block (7 for the A4 block). When the head only consumes the
// head_k candidate rows, base->ne[1] is smaller than the block, so the anchor view must use this.
static void build_dspark_markov_head(
        llm_graph_context & g, const llama_model & model, ggml_tensor * tokens,
        ggml_tensor * base_logits,
        int64_t n_chain, bool conf_channel, int64_t n_block_rows = 0) {
    ggml_context * ctx0 = g.ctx0;
    auto         & res  = g.res;

    ggml_tensor * w1     = model.dspark_markov_w1;
    ggml_tensor * w2     = model.dspark_markov_w2;
    ggml_tensor * sl_ids = model.dflash_shortlist_ids;
    const bool use_shortlist = sl_ids != nullptr;
    GGML_ASSERT(w1 && w2 && "DSpark markov weights not loaded");
    const bool emit_conf = conf_channel && model.dspark_conf_proj != nullptr;

    ggml_tensor * base = base_logits; // [n_head_vocab, n_tokens]
    GGML_ASSERT(base != nullptr);
    const int64_t n_head_vocab = base->ne[0];
    const int64_t n_tok        = base->ne[1];
    const int64_t n_vocab      = (int64_t) model.vocab.n_tokens();

    GGML_ASSERT(w1->ne[1] == n_vocab && "DSpark markov_w1 must cover full vocab");
    if (use_shortlist) {
        GGML_ASSERT(n_chain == 0 && "DSpark shortlist head does not support partial A4 chains");
        GGML_ASSERT(sl_ids->type == GGML_TYPE_I32);
        GGML_ASSERT(sl_ids->ne[0] > 0 && sl_ids->ne[0] <= n_vocab);
        GGML_ASSERT(sl_ids->ne[1] == 1 && sl_ids->ne[2] == 1 && sl_ids->ne[3] == 1);
        GGML_ASSERT(n_head_vocab == sl_ids->ne[0] && "DSpark shortlist logits dim mismatch");
        GGML_ASSERT(w2->ne[1]    == sl_ids->ne[0] && "DSpark shortlist markov_w2 dim mismatch");
    } else {
        GGML_ASSERT(n_head_vocab == n_vocab);
        GGML_ASSERT(w2->ne[1]    == n_vocab);
    }

    const auto it = model.gguf_kv.find("dflash.block_size");
    GGML_ASSERT(it != model.gguf_kv.end() && "DSpark draft requires 'dflash.block_size' in GGUF metadata");
    const int64_t block_size = std::stoi(it->second);
    GGML_ASSERT(block_size > 0);

    const int64_t n_blocks = g.ubatch.n_seqs_unq;
    GGML_ASSERT(n_blocks > 0 && n_tok % n_blocks == 0 && "DSpark markov head requires equal-size blocks");
    // runtime tokens per block in this ubatch (anchor + drafted positions), bounded by training block_size
    const int64_t block_drafts = n_tok / n_blocks;
    if (block_drafts > block_size) {
        return;
    }

    // anchor (committed last) token of every block: token 0 of each block, i.e. a strided view
    const int64_t n_rows_blk   = n_block_rows > 0 ? n_block_rows : block_drafts;
    const size_t  token_stride = (size_t) n_rows_blk * tokens->nb[0];
    const size_t  base_stride  = (size_t) block_drafts * base->nb[1];

    ggml_tensor * prev = ggml_view_2d(ctx0, tokens, 1, n_blocks, token_stride, 0);
    prev = ggml_cont_1d(ctx0, prev, n_blocks);

    // confidence head input: predicts per-position acceptance
    ggml_tensor * conf_inp = res->t_embd; // [n_embd, n_tok]
    ggml_tensor * sl_2d    = use_shortlist ? ggml_reshape_2d(ctx0, sl_ids, 1, n_head_vocab) : nullptr;

    ggml_tensor * cat        = nullptr;
    ggml_tensor * cat_conf   = nullptr;
    ggml_tensor * cat_ids    = nullptr;
    ggml_tensor * cat_logits = nullptr;

    // TODO: the in-graph chain is greedy (argmax); sampling params affect only the final
    //       token pick, not the Markov conditioning path
    const int64_t n_chained = n_chain > 0 ? std::min<int64_t>(n_chain, block_drafts) : block_drafts;

    for (int64_t i = 0; i < block_drafts; ++i) {
        // position i of every block: strided view [n_head_vocab, n_blocks]
        ggml_tensor * base_i = ggml_view_2d(ctx0, base, n_head_vocab, n_blocks, base_stride, i*base->nb[1]);

        // G2-A4: rows beyond the proposal rows keep their unbiased base logits (pool "base" rows)
        if (i >= n_chained) {
            cat = cat ? ggml_concat(ctx0, cat, base_i, 1) : base_i;
            continue;
        }

        ggml_tensor * w1_prev = ggml_get_rows(ctx0, w1, prev);   // [R, n_blocks]
        ggml_tensor * bias    = ggml_mul_mat(ctx0, w2, w1_prev); // [n_head_vocab, n_blocks]
        ggml_tensor * col     = ggml_add(ctx0, base_i, bias);

        if (emit_conf) {
            // conf(i) = sigmoid(conf_proj . [conf_inp(i); markov_w1[prev(i)]] + b)  -- [1, n_blocks]
            ggml_tensor * conf_inp_i = ggml_view_2d(ctx0, conf_inp, conf_inp->ne[0], n_blocks,
                                                    (size_t) block_drafts * conf_inp->nb[1], i*conf_inp->nb[1]);
            ggml_tensor * feat = ggml_concat(ctx0, ggml_cont(ctx0, conf_inp_i), w1_prev, 0);
            ggml_tensor * conf = ggml_mul_mat(ctx0, model.dspark_conf_proj, feat);
            if (model.dspark_conf_proj_b) {
                conf = ggml_add(ctx0, conf, model.dspark_conf_proj_b);
            }
            conf = ggml_sigmoid(ctx0, conf);

            cat_conf = cat_conf ? ggml_concat(ctx0, cat_conf, conf, 1) : conf;
        }

        if (use_shortlist) {
            // Map local shortlist argmax [0, n_sl) back to global vocab IDs [0, n_vocab)
            // for both the next step's full-vocab markov_w1 lookup and the compact token output.
            ggml_tensor * local_idx  = ggml_argmax(ctx0, col); // I32 [n_blocks]
            ggml_tensor * global_id  = ggml_reshape_1d(ctx0, ggml_get_rows(ctx0, sl_2d, local_idx), n_blocks);
            ggml_tensor * col_rows   = ggml_reshape_3d(ctx0, col, 1, n_head_vocab, n_blocks);
            ggml_tensor * best_logit = ggml_reshape_1d(ctx0,
                    ggml_get_rows(ctx0, col_rows, ggml_reshape_2d(ctx0, local_idx, 1, n_blocks)), n_blocks);
            // Keep the winner reduction together before the global ID lookup for the next position.
            ggml_build_forward_expand(g.gf, best_logit);

            ggml_tensor * gid_col   = ggml_reshape_2d(ctx0, global_id,  1, n_blocks);
            ggml_tensor * logit_col = ggml_reshape_2d(ctx0, best_logit, 1, n_blocks);
            cat_ids    = cat_ids    ? ggml_concat(ctx0, cat_ids,    gid_col,   0) : gid_col;
            cat_logits = cat_logits ? ggml_concat(ctx0, cat_logits, logit_col, 0) : logit_col;

            if (i + 1 < n_chained) {
                prev = global_id;
            }
        } else {
            cat = cat ? ggml_concat(ctx0, cat, col, 1) : col;

            if (i + 1 < n_chained) {
                prev = ggml_argmax(ctx0, col);
            }
        }
    }

    if (emit_conf) {
        GGML_ASSERT(cat_conf != nullptr);
        ggml_tensor * conf = ggml_reshape_3d(ctx0, cat_conf, 1, n_blocks, block_drafts);
        conf = ggml_cont(ctx0, ggml_permute(ctx0, conf, 0, 2, 1, 3));
        conf = ggml_reshape_2d(ctx0, conf, 1, n_tok);

        // note: broadcast the [1, n_tok] confidences to n_embd-wide rows to be able to reuse `llama_get_embeddings_nextn`
        conf = ggml_repeat(ctx0, conf, res->t_embd);
        res->t_h_pre_norm = conf;
        ggml_build_forward_expand(g.gf, conf);
    }

    if (use_shortlist) {
        GGML_ASSERT(cat_ids != nullptr && cat_logits != nullptr);
        // cat_ids / cat_logits have shape [block_drafts, n_blocks]: position varies fastest,
        // which is already ubatch block-major order when flattened to [n_tok].
        ggml_tensor * out_ids    = ggml_reshape_1d(ctx0, cat_ids,    n_tok);
        ggml_tensor * out_logits = ggml_reshape_1d(ctx0, cat_logits, n_tok);
        res->t_logits           = nullptr;
        res->t_dspark_sl_tokens = out_ids;
        res->t_dspark_sl_logits = out_logits;
        ggml_build_forward_expand(g.gf, out_ids);
        ggml_build_forward_expand(g.gf, out_logits);
    } else {
        // cat is position-major; restore ubatch block-major order
        ggml_tensor * out = ggml_reshape_3d(ctx0, cat, n_head_vocab, n_blocks, block_drafts);
        out = ggml_cont(ctx0, ggml_permute(ctx0, out, 0, 2, 1, 3)); // [n_vocab, block_drafts, n_blocks]
        out = ggml_reshape_2d(ctx0, out, n_head_vocab, n_tok);

        res->t_logits = out;
        ggml_build_forward_expand(g.gf, out);
    }
}

// G2-A4 pool arm: restricted draft LM head + in-pool Markov chain.
//
//   base_i = lm_head[pool_i] . h_i          -> [n_pool, 1]  (only the pool rows are gathered)
//   z_i    = base_i + W2[pool_i] . W1[prev_i]
//   prev_0 = anchor token (block row 0),  prev_{i+1} = pool_i[argmax(z_i)]
//
// W1 is gathered for every pool row (and once for the anchor), W2 only for the pool rows,
// so the lm_head gather and the W2 gather always use the same vocab-id ordering.
// The candidates are z[0..n_pool) per proposal row; they are published through the masked
// pre-norm channel together with the aux hidden rows (see a4_pack_hidden).
static void build_dspark_pool_head(
        llm_graph_context & g, const llama_model & model,
        ggml_tensor * output,
        ggml_tensor * output_s,
        const llm_graph_input_a4_pool * inp,
        int32_t n_embd) {
    ggml_context * ctx0 = g.ctx0;
    auto         & res  = g.res;

    ggml_tensor * w1 = model.dspark_markov_w1;
    ggml_tensor * w2 = model.dspark_markov_w2;
    GGML_ASSERT(w1 && w2 && "DSpark pool arm requires the Markov weights");

    const int32_t n_pool     = inp->n_pool;
    const int32_t head_k     = inp->head_k;
    const int32_t aux_rows   = inp->aux_rows;
    const int32_t block_rows = inp->block_rows;

    GGML_ASSERT(n_pool <= n_embd && "G2-A4: pool larger than n_embd is not supported by the packing channel");

    ggml_tensor * h = res->t_embd; // [n_embd, block_rows] post final-norm draft hidden
    GGML_ASSERT(h != nullptr && h->ne[0] == n_embd && h->ne[1] == block_rows);

    ggml_tensor * h_c = ggml_get_rows(ctx0, h, inp->idx_cand); // [n_embd, head_k]
    ggml_tensor * h_a = ggml_get_rows(ctx0, h, inp->idx_aux);  // [n_embd, aux_rows]
    GGML_ASSERT(h_a->ne[1] == aux_rows && "G2-A4: aux rows must be the trailing lookahead rows");

    // restricted lm_head + chain weights, in vocab-id pool order.
    // The shared pool rows are only consumed by candidate rows 1..head_k-1; with head_k == 1 the
    // gather would not feed the graph, so do not create (or upload) it at all.
    const bool need_shared = head_k > 1;

    ggml_tensor * lm_first  = ggml_get_rows(ctx0, output, inp->ids_first);  // [n_embd, n_pool]
    ggml_tensor * lm_shared = need_shared ? ggml_get_rows(ctx0, output, inp->ids_shared) : nullptr;

    ggml_tensor * w1_first  = ggml_get_rows(ctx0, w1, inp->ids_first);  // [R, n_pool]
    ggml_tensor * w1_shared = need_shared ? ggml_get_rows(ctx0, w1, inp->ids_shared) : nullptr;
    ggml_tensor * w2_first  = ggml_get_rows(ctx0, w2, inp->ids_first);  // [R, n_pool]
    ggml_tensor * w2_shared = need_shared ? ggml_get_rows(ctx0, w2, inp->ids_shared) : nullptr;

    // prev_0 = anchor (block row 0 token): W1 is gathered full, only a single row is read
    ggml_tensor * prev = ggml_get_rows(ctx0, w1, inp->anchor); // [R, 1]

    ggml_tensor * cat = nullptr; // [n_pool, head_k]
    for (int32_t i = 0; i < head_k; ++i) {
        const bool first = (i == 0);

        ggml_tensor * lm_i = first ? lm_first  : lm_shared;
        ggml_tensor * w2_i = first ? w2_first  : w2_shared;
        ggml_tensor * w1_i = first ? w1_first  : w1_shared;

        ggml_tensor * h_i  = ggml_view_2d(ctx0, h_c, n_embd, 1, h_c->nb[1], (size_t) i*h_c->nb[1]);
        ggml_tensor * base = ggml_mul_mat(ctx0, lm_i, h_i);                    // [n_pool, 1]
        if (output_s != nullptr) {
            // same scale semantics as the full A4 arm (build_lora_mm(..., output_s)) and the target
            // aux head, otherwise the Markov bias would get a different relative weight.
            base = ggml_mul(ctx0, base, output_s);
        }
        ggml_tensor * z_i  = ggml_add(ctx0, base, ggml_mul_mat(ctx0, w2_i, prev));

        cat = cat ? ggml_concat(ctx0, cat, z_i, 1) : z_i;

        if (i + 1 < head_k) {
            ggml_tensor * idx_prev = ggml_argmax(ctx0, z_i);       // [1]
            prev = ggml_get_rows(ctx0, w1_i, idx_prev);            // [R, 1]
        }
    }

    ggml_tensor * z = ggml_cont(ctx0, cat); // [n_pool, head_k]
    ggml_tensor * z_pad = z;
    if (n_pool < n_embd) {
        z_pad = ggml_pad(ctx0, z, (int) (n_embd - n_pool), 0, 0, 0); // [n_embd, head_k], first n_pool cols = z
    }

    ggml_tensor * packed = a4_pack_hidden(g, h_a, z_pad, n_embd, block_rows, head_k);
    res->t_h_pre_norm = packed;
    ggml_build_forward_expand(g.gf, packed);

    // no full-vocab logits in the pool arm
    res->t_logits = nullptr;
}

static ggml_tensor * build_dflash2_conv(
        llm_graph_context & g,
        ggml_tensor * hidden,
        ggml_tensor * dynamic,
        ggml_tensor * base,
        int side) {
    const auto & hparams = g.hparams;
    const int64_t hidden_size = hidden->ne[0];
    const int64_t n_tokens    = hidden->ne[1];
    const int64_t n_blocks    = g.ubatch.n_seqs_unq;
    const int64_t kernel_size = hparams.dflash_conv_kernel_size;
    const int64_t group_size  = hparams.dflash_conv_group_size;
    const int64_t n_groups    = hidden_size / group_size;

    GGML_ASSERT(n_blocks > 0 && n_tokens % n_blocks == 0);
    GGML_ASSERT(dynamic && base && side >= 0 && side < 2);

    const int64_t block_size = n_tokens / n_blocks;
    ggml_context * ctx0 = g.ctx0;
    // ggml_cont copies even when the tensor is already contiguous
    if (!ggml_is_contiguous(hidden) || hidden->ne[1] != n_tokens) {
        hidden = ggml_cont_2d(ctx0, hidden, hidden_size, n_tokens);
    }
    if (!ggml_is_contiguous(dynamic) || dynamic->ne[1] != n_tokens) {
        dynamic = ggml_cont_2d(ctx0, dynamic, dynamic->ne[0], n_tokens);
    }
    // Emit hidden and dynamic (e.g., side-0 conv_proj MUL_MAT) before tap 0 so the
    // conv tap ops stay contiguous in topological order for HTP DFLASH2_CONV fusion.
    ggml_build_forward_expand(g.gf, hidden);
    ggml_build_forward_expand(g.gf, dynamic);
    ggml_tensor * blocks = ggml_reshape_3d(ctx0, hidden, hidden_size, block_size, n_blocks);
    ggml_tensor * coeffs = ggml_reshape_4d(ctx0, dynamic, n_groups, kernel_size, 2, n_tokens);

    ggml_tensor * result = nullptr;
    for (int64_t tap = 0; tap < kernel_size; ++tap) {
        ggml_tensor * values = blocks;
        if (tap > 0) {
            ggml_tensor * zeros = ggml_fill(ctx0,
                    ggml_new_tensor_3d(ctx0, hidden->type, hidden_size, std::min(tap, block_size), n_blocks), 0.0f);
            if (tap < block_size) {
                ggml_tensor * previous = ggml_view_3d(ctx0, blocks, hidden_size, block_size - tap, n_blocks,
                        blocks->nb[1], blocks->nb[2], 0);
                values = ggml_concat(ctx0, zeros, previous, 1);
            } else {
                values = zeros;
            }
        }
        ggml_tensor * values_3d = ggml_reshape_3d(ctx0, values, group_size, n_groups, n_tokens);

        ggml_tensor * base_tap = ggml_reshape_3d(ctx0,
                ggml_view_1d(ctx0, base, hidden_size, side * base->nb[2] + tap * base->nb[1]),
                group_size, n_groups, 1);

        ggml_tensor * coeff_tap = ggml_reshape_3d(ctx0,
                ggml_cont(ctx0, ggml_view_2d(ctx0, coeffs, n_groups, n_tokens,
                        coeffs->nb[3], side * coeffs->nb[2] + tap * coeffs->nb[1])),
                1, n_groups, n_tokens);

        // (base + coeff) * values via native broadcast MUL (avoids 20x expensive REPEAT ops)
        ggml_tensor * term = ggml_add(ctx0,
                ggml_mul(ctx0, values_3d, base_tap),
                ggml_mul(ctx0, values_3d, coeff_tap));
        result = result ? ggml_add(ctx0, result, term) : term;
    }
    return ggml_reshape_2d(ctx0, result, hidden_size, n_tokens);
}

// DFlash2 selector: top-k candidates per block position plus the pairwise
// transition scores, packed into the nextn output slot for the CPU-side walk.
// When pos_offset == 1, logits_in and embd_in contain only the active selector
// positions [1 .. block_size - 1] per block (row 0 / anchor is never read).
// When deferred_logit_scale > 0, positive f_logit_scale is applied to unary
// logits after GET_ROWS (strictly order-preserving for TOP_K).
static bool dflash_host_table_ok(const ggml_tensor * t) {
    if (t == nullptr || t->buffer == nullptr || t->data == nullptr || t->extra != nullptr) {
        return false;
    }
    if (!ggml_backend_buffer_is_host(t->buffer) || !ggml_is_contiguous(t)) {
        return false;
    }
    if (t->type == GGML_TYPE_F32) {
        return true;
    }
    const auto * traits = ggml_get_type_traits(t->type);
    return traits != nullptr && traits->to_float != nullptr;
}

static bool dflash_host_shortlist_ok(const ggml_tensor * t) {
    return t == nullptr ||
           (t->buffer != nullptr &&
            t->data != nullptr &&
            t->extra == nullptr &&
            t->type == GGML_TYPE_I32 &&
            ggml_is_contiguous(t) &&
            ggml_backend_buffer_is_host(t->buffer));
}

// Host-side embedding gather for DFlash2 noise blocks when tok_embd is host-resident:
// dequantizes unique token rows (caching repeated rows such as the 5x MASK token) and uploads
// F32 [n_embd, n_tokens] directly into the device input tensor, eliminating the CPU GET_ROWS
// graph split and cross-backend copy barrier.
class llm_graph_input_dflash_embd : public llm_graph_input_i {
public:
    llm_graph_input_dflash_embd(const ggml_tensor * tok_embd, int64_t n_embd, int64_t token_offset = 0)
        : tok_embd(tok_embd), n_embd(n_embd), token_offset(token_offset) {}

    void set_input(const llama_ubatch * ubatch) override {
        GGML_ASSERT(ubatch->token != nullptr && embd != nullptr);
        const int64_t n_noise = (int64_t) ubatch->n_tokens - token_offset;
        GGML_ASSERT(n_noise > 0 && embd->ne[0] == n_embd && embd->ne[1] == n_noise);

        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        scratch.resize((size_t) n_noise * (size_t) n_embd);
        float * dst = scratch.data();

        const auto * traits = tok_embd->type == GGML_TYPE_F32 ? nullptr : ggml_get_type_traits(tok_embd->type);
        const uint8_t * base = (const uint8_t *) tok_embd->data;
        const size_t nb1 = tok_embd->nb[1];
        const int64_t n_vocab = tok_embd->ne[1];

        for (int64_t i = 0; i < n_noise; ++i) {
            const int32_t tid = ubatch->token[token_offset + i];
            GGML_ASSERT(tid >= 0 && tid < n_vocab);
            float * out_row = dst + (size_t) i * (size_t) n_embd;

            if (tid == cached_tid && (int64_t) cached_row.size() == n_embd) {
                std::memcpy(out_row, cached_row.data(), row_bytes);
                continue;
            }
            if (i > 0 && tid == ubatch->token[token_offset + i - 1]) {
                std::memcpy(out_row, dst + (size_t) (i - 1) * (size_t) n_embd, row_bytes);
                if (cached_tid != tid) {
                    cached_tid = tid;
                    cached_row.assign(out_row, out_row + n_embd);
                }
                continue;
            }

            const uint8_t * src_row = base + (size_t) tid * nb1;
            if (tok_embd->type == GGML_TYPE_F32) {
                std::memcpy(out_row, src_row, row_bytes);
            } else {
                traits->to_float(src_row, out_row, n_embd);
            }
        }

        ggml_backend_tensor_set(embd, dst, 0, (size_t) n_noise * row_bytes);
    }

    bool can_reuse(const llm_graph_params & params) override {
        return params.ubatch.token != nullptr && !params.ubatch.embd &&
               embd != nullptr && (int64_t) params.ubatch.n_tokens - token_offset == embd->ne[1];
    }

    ggml_tensor * embd = nullptr; // F32 [n_embd, n_noise]

private:
    const ggml_tensor * tok_embd     = nullptr;
    const int64_t       n_embd       = 0;
    const int64_t       token_offset = 0;
    int32_t             cached_tid   = -1;
    std::vector<float>  cached_row;
    std::vector<float>  scratch;
};

class llm_graph_input_dflash_fused_feat : public llm_graph_input_i {
public:
    llm_graph_input_dflash_fused_feat(const float * const * feat_ptr, int64_t n_embd_enc, int64_t n_inj)
        : feat_ptr(feat_ptr), n_embd_enc(n_embd_enc), n_inj(n_inj) {}

    void set_input(const llama_ubatch * /*ubatch*/) override {
        GGML_ASSERT(feat_ptr != nullptr && *feat_ptr != nullptr && feat != nullptr);
        ggml_backend_tensor_set(feat, *feat_ptr, 0, (size_t) n_inj * (size_t) n_embd_enc * sizeof(float));
    }

    bool can_reuse(const llm_graph_params & params) override {
        return params.dflash_fused_inject_n == n_inj &&
               params.dflash_fused_inject_feat == feat_ptr &&
               feat != nullptr && feat->ne[1] == n_inj;
    }

    ggml_tensor * feat = nullptr; // F32 [n_embd_enc, n_inj]

private:
    const float * const * feat_ptr   = nullptr;
    const int64_t         n_embd_enc = 0;
    const int64_t         n_inj      = 0;
};

// DFlash2 bilinear chain selector: builds top-k candidate shortlist and predecessor-conditioned
// score lattice on the draft graph (or hands off minimal device tensors to the host chain).
static void build_dflash2_selector(
        llm_graph_context & g,
        const llama_model & model,
        const llama_model_config & mcfg,
        ggml_tensor * tokens,
        ggml_tensor * logits_in,
        ggml_tensor * embd_in,
        int64_t pos_offset = 0,
        float deferred_logit_scale = 0.0f,
        ggml_tensor * gate_in = nullptr,
        int64_t n_noise_tokens = -1) {
    ggml_context * ctx0 = g.ctx0;
    auto         & res  = g.res;

    const auto & hparams = g.hparams;
    const int64_t n_tokens = n_noise_tokens > 0 ? n_noise_tokens : g.n_tokens;
    const int64_t n_embd   = g.n_embd;

    const int64_t top_k    = hparams.dflash_selector_top_k;
    const int64_t rank     = hparams.dflash_selector_rank;
    const int64_t n_blocks = g.ubatch.n_seqs_unq;
    GGML_ASSERT(n_blocks > 0 && n_tokens % n_blocks == 0);

    const bool sel_cpu = mcfg.dflash_sel_cpu;
    const bool host_chain_ok = sel_cpu &&
            dflash_host_table_ok(model.dflash_selector_prev) &&
            dflash_host_table_ok(model.dflash_selector_next) &&
            dflash_host_shortlist_ok(model.dflash_shortlist_ids);
    if (!tokens && !host_chain_ok) {
        return;
    }

    const int selector_begin = ggml_graph_n_nodes(g.gf);
    const bool tag_selector = mcfg.dflash_tag_selector();

    const int64_t tokens_per_block = n_tokens / n_blocks;
    const int64_t block_size = std::min<int64_t>(tokens_per_block, hparams.dflash_block_size);
    const int64_t row_used   = top_k + top_k * top_k;

    GGML_ASSERT(pos_offset == 0 || (pos_offset == 1 && block_size > 1));
    const int64_t sel_per_block = pos_offset > 0 ? (block_size - pos_offset) : tokens_per_block;
    const int64_t n_sel_tokens  = sel_per_block * n_blocks;
    GGML_ASSERT(logits_in != nullptr && logits_in->ne[1] == n_sel_tokens);
    GGML_ASSERT(embd_in   != nullptr && embd_in->ne[1]   == n_sel_tokens);

    ggml_tensor * local_cand  = ggml_top_k(ctx0, logits_in, top_k);
    ggml_tensor * logits_rows = ggml_reshape_3d(ctx0, logits_in, 1, logits_in->ne[0], n_sel_tokens);
    ggml_tensor * unary_raw   = ggml_get_rows(ctx0, logits_rows, local_cand);
    ggml_tensor * gate        = gate_in ? gate_in : g.build_lora_mm(model.dflash_selector_hidden, embd_in);

    if (host_chain_ok) {
        // Direct host chain selector: keep only TOP_K + GET_ROWS + selector_hidden on the
        // device graph (zero HTP->CPU 35-node graph split), and evaluate the greedy predecessor
        // chain directly on host (~5 prev-row lookups instead of 65).
        ggml_build_forward_expand(g.gf, local_cand);
        ggml_build_forward_expand(g.gf, unary_raw);
        ggml_build_forward_expand(g.gf, gate);
        res->t_dflash_sel_cand      = local_cand;
        res->t_dflash_sel_unary     = unary_raw;
        res->t_dflash_sel_gate      = gate;
        res->dflash_sel_pos_offset  = (int32_t) pos_offset;
        res->dflash_sel_block_size  = (int32_t) block_size;
        res->dflash_sel_logit_scale = deferred_logit_scale;
        res->t_h_pre_norm           = nullptr;
        if (tag_selector) {
            for (int i = selector_begin; i < ggml_graph_n_nodes(g.gf); ++i) {
                ggml_tensor * node = ggml_graph_node(g.gf, i);
                const std::string original = node->name;
                ggml_format_name(node, "q4_sel/%s", original.c_str());
            }
        }
        return;
    }

    ggml_tensor * unary = ggml_reshape_2d(ctx0, unary_raw, top_k, n_sel_tokens);
    int selector_cpu_begin = selector_begin;
    if (sel_cpu) {
        ggml_build_forward_expand(g.gf, local_cand);
        ggml_build_forward_expand(g.gf, unary);
        ggml_build_forward_expand(g.gf, gate);
        selector_cpu_begin = ggml_graph_n_nodes(g.gf);
    }

    if (deferred_logit_scale != 0.0f) {
        unary = ggml_scale(ctx0, unary, deferred_logit_scale);
    }

    ggml_tensor * candidates = local_cand;
    if (model.dflash_shortlist_ids != nullptr) {
        ggml_tensor * sl_2d = ggml_reshape_2d(ctx0, model.dflash_shortlist_ids, 1, model.dflash_shortlist_ids->ne[0]);
        candidates = ggml_reshape_2d(ctx0,
                ggml_get_rows(ctx0, sl_2d, ggml_reshape_1d(ctx0, local_cand, top_k * n_sel_tokens)),
                top_k, n_sel_tokens);
    }

    // Everything below indexes [.., sel_per_block, n_blocks]: the block
    // position varies fastest, sequences are the outer dimension.
    ggml_tensor * cand_blk  = ggml_reshape_3d(ctx0, candidates, top_k, sel_per_block, n_blocks);
    ggml_tensor * unary_blk = ggml_reshape_3d(ctx0, unary,      top_k, sel_per_block, n_blocks);
    ggml_tensor * gate_blk  = ggml_reshape_3d(ctx0, gate,       rank,  sel_per_block, n_blocks);

    // a position's score reads only the candidate sets at pos-1 and pos, so a run
    // of positions has no internal dependency and scores in one batched matmul
    auto score_run = [&](int64_t beg_pos, int64_t n_pos, ggml_tensor * pred_ids) {
        const int64_t sel_beg = beg_pos - pos_offset;
        GGML_ASSERT(sel_beg >= 0 && sel_beg + n_pos <= sel_per_block);
        ggml_tensor * cand_run = ggml_cont(ctx0, ggml_view_3d(ctx0, cand_blk, top_k, n_pos, n_blocks,
                    cand_blk->nb[1], cand_blk->nb[2], sel_beg * cand_blk->nb[1]));
        ggml_tensor * unary_run = ggml_cont(ctx0, ggml_view_3d(ctx0, unary_blk, top_k, n_pos, n_blocks,
                    unary_blk->nb[1], unary_blk->nb[2], sel_beg * unary_blk->nb[1]));
        ggml_tensor * gate_run = ggml_cont(ctx0, ggml_view_3d(ctx0, gate_blk, rank, n_pos, n_blocks,
                    gate_blk->nb[1], gate_blk->nb[2], sel_beg * gate_blk->nb[1]));

        const int64_t n_pred = pred_ids->ne[0] / (n_pos * n_blocks);

        ggml_tensor * successor = ggml_reshape_4d(ctx0,
                ggml_get_rows(ctx0, model.dflash_selector_next, ggml_reshape_1d(ctx0, cand_run, top_k * n_pos * n_blocks)),
                rank, top_k, n_pos, n_blocks);
        ggml_tensor * predecessor = ggml_reshape_4d(ctx0,
                ggml_get_rows(ctx0, model.dflash_selector_prev, pred_ids),
                rank, n_pred, n_pos, n_blocks);

        ggml_tensor * gate_bcast = ggml_reshape_4d(ctx0, gate_run, rank, 1, n_pos, n_blocks);
        ggml_tensor * cond  = ggml_mul(ctx0, predecessor, ggml_repeat(ctx0, gate_bcast, predecessor));
        ggml_tensor * score = ggml_mul_mat(ctx0, successor, cond);
        if (n_pred == 1) {
            score = ggml_repeat_4d(ctx0, score, top_k, top_k, n_pos, n_blocks);
        }
        ggml_tensor * unary_bcast = ggml_reshape_4d(ctx0, unary_run, top_k, 1, n_pos, n_blocks);
        score = ggml_add(ctx0, score, ggml_repeat(ctx0, unary_bcast, score));

        ggml_tensor * row = ggml_concat(ctx0,
                ggml_cast(ctx0, cand_run, GGML_TYPE_F32),
                ggml_reshape_3d(ctx0, score, top_k * top_k, n_pos, n_blocks), 0);
        return ggml_pad(ctx0, row, n_embd - row_used, 0, 0, 0);
    };

    ggml_tensor * packed = ggml_fill(ctx0,
            ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, 1, n_blocks), 0.0f);

    if (block_size > 1) {
        // Position 1 alone: its predecessor is the anchor token, one id per
        // sequence rather than a candidate set.
        ggml_tensor * anchor_ids = ggml_cont_1d(ctx0,
                ggml_view_2d(ctx0, tokens, 1, n_blocks, tokens_per_block * tokens->nb[0], 0), n_blocks);
        packed = ggml_concat(ctx0, packed, score_run(1, 1, anchor_ids), 1);
    }
    if (block_size > 2) {
        const int64_t prev_beg = 1 - pos_offset;
        ggml_tensor * prev_ids = ggml_reshape_1d(ctx0,
                ggml_cont(ctx0, ggml_view_3d(ctx0, cand_blk, top_k, block_size - 2, n_blocks,
                        cand_blk->nb[1], cand_blk->nb[2], prev_beg * cand_blk->nb[1])),
                top_k * (block_size - 2) * n_blocks);
        packed = ggml_concat(ctx0, packed, score_run(2, block_size - 2, prev_ids), 1);
    }

    packed = ggml_reshape_2d(ctx0, packed, n_embd, block_size * n_blocks);
    g.cb(packed, "dflash2_lattice", -1);
    res->t_h_pre_norm = packed;
    ggml_build_forward_expand(g.gf, packed);
    if (tag_selector || sel_cpu) {
        for (int i = selector_begin; i < ggml_graph_n_nodes(g.gf); ++i) {
            ggml_tensor * node = ggml_graph_node(g.gf, i);
            const std::string original = node->name;
            if (sel_cpu && i >= selector_cpu_begin) {
                ggml_format_name(node, "q4_sel_cpu/%s", original.c_str());
            } else if (tag_selector) {
                ggml_format_name(node, "q4_sel/%s", original.c_str());
            }
        }
    }
}

// DFlash decoder, dual-mode by batch type:
//   * embd batch  -> fused target features: project + inject K/V into the cache.
//   * token batch -> noise-block diffusion: attend over [committed, MASK...] to generate draft tokens
template <>
llama_model_dflash::graph<false>::graph(const llama_model & model, const llm_graph_params & params) : llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    ggml_tensor * inp_pos  = build_inp_pos();

    // optional iSWA: pick the matching attention input
    const bool use_iswa = hparams.swa_type != LLAMA_SWA_TYPE_NONE;

    llm_graph_input_attn_kv      * inp_attn      = nullptr;
    llm_graph_input_attn_kv_iswa * inp_attn_iswa = nullptr;
    if (use_iswa) {
        inp_attn_iswa = build_attn_inp_kv_iswa();
    } else {
        inp_attn = build_attn_inp_kv();
    }

    const float kq_scale = 1.0f/sqrtf(float(n_embd_head));

    // drafts for M-RoPE targets use degenerate sections (temporal dim only)
    int sections[4];
    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);

    auto build_rope = [&](ggml_tensor * cur, ggml_tensor * pos) {
        return rope_type == GGML_ROPE_TYPE_MROPE
            ? ggml_rope_multi(ctx0, cur, pos, nullptr,
                    n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow)
            : ggml_rope_ext(ctx0, cur, pos, nullptr,
                    n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow);
    };

    const llama_model_config mcfg = llama_model_config::from_env();

    // KV cache injection (either pre-encoded inp_g or fused raw concatenated target features)
    if (ubatch.embd) {
        ggml_tensor * inp_g = nullptr;
        if (params.dflash_fused_inject) {
            auto inp = std::make_unique<llm_graph_input_embd>(hparams.n_embd_inp_enc());

            inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp_enc(), n_tokens);
            ggml_set_input(inp->embd);

            ggml_tensor * cur = inp->embd;
            cb(cur, "inp_embd", -1);

            res->add_input(std::move(inp));

            cur = build_lora_mm(model.fc, cur);
            cb(cur, "fc_out", -1);

            inp_g = build_norm(cur, model.output_norm_enc, NULL, LLM_NORM_RMS, -1);
            cb(inp_g, "enc_norm_out", -1);
        } else {
            auto inp = std::make_unique<llm_graph_input_embd>(n_embd);

            inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
            ggml_set_input(inp->embd);

            inp_g = inp->embd;
            cb(inp_g, "inp_g_embeddings", -1);

            res->add_input(std::move(inp));
        }

        for (int il = 0; il < n_layer; ++il) {
            const auto & layer = model.layers[il];

            ggml_tensor * Kcur = build_lora_mm(layer.wk, inp_g);
            ggml_tensor * Vcur = build_lora_mm(layer.wv, inp_g);

            Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
            Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

            Kcur = build_norm(Kcur, layer.attn_k_norm, NULL, LLM_NORM_RMS, il);
            Kcur = build_rope(Kcur, inp_pos);
            cb(Kcur, "Kcur_injected", il);
            cb(Vcur, "Vcur_injected", il);

            if (use_iswa) {
                // route each layer's K/V to its sub-cache: SWA layers -> sliding cache, full -> dense
                const bool    is_swa = hparams.is_swa(il);
                const auto  * kv     = is_swa ? inp_attn_iswa->mctx->get_swa() : inp_attn_iswa->mctx->get_base();
                ggml_tensor * k_idxs = is_swa ? inp_attn_iswa->get_k_idxs_swa() : inp_attn_iswa->get_k_idxs();
                ggml_tensor * v_idxs = is_swa ? inp_attn_iswa->get_v_idxs_swa() : inp_attn_iswa->get_v_idxs();
                ggml_tensor * k_rot  = is_swa ? inp_attn_iswa->self_k_rot_swa : inp_attn_iswa->self_k_rot;
                ggml_tensor * v_rot  = is_swa ? inp_attn_iswa->self_v_rot_swa : inp_attn_iswa->self_v_rot;
                if (k_rot) {
                    Kcur = llama_mul_mat_hadamard(ctx0, Kcur, k_rot);
                }
                if (v_rot) {
                    Vcur = llama_mul_mat_hadamard(ctx0, Vcur, v_rot);
                }
                ggml_build_forward_expand(gf, kv->cpy_k(ctx0, Kcur, k_idxs, il));
                ggml_build_forward_expand(gf, kv->cpy_v(ctx0, Vcur, v_idxs, il));
            } else {
                if (inp_attn->self_k_rot) {
                    Kcur = llama_mul_mat_hadamard(ctx0, Kcur, inp_attn->self_k_rot);
                }
                if (inp_attn->self_v_rot) {
                    Vcur = llama_mul_mat_hadamard(ctx0, Vcur, inp_attn->self_v_rot);
                }
                ggml_build_forward_expand(gf, inp_attn->mctx->cpy_k(ctx0, Kcur, inp_attn->get_k_idxs(), il));
                ggml_build_forward_expand(gf, inp_attn->mctx->cpy_v(ctx0, Vcur, inp_attn->get_v_idxs(), il));
            }
        }

        res->t_embd = inp_g;

        ggml_build_forward_expand(gf, inp_g);
        if (mcfg.dflash_tag_enc()) q4_dflash_tag_graph(gf, "q4_enc/");
        if (mcfg.dflash_tag_nf())  q4_dflash_tag_graph(gf, "q4_nf/");
        return;
    }

    // tok_embd from the target model (shared via ctx_other)
    auto * tok_embd = model.tok_embd;
    if (tok_embd == nullptr) {
        GGML_ASSERT(cparams.ctx_other != nullptr);
        const auto * model_other = llama_get_model(cparams.ctx_other);

        GGML_ASSERT(model_other->tok_embd != nullptr && "DFlash decoder requires the target model's token embeddings");
        tok_embd = model_other->tok_embd;
    }

    const bool sel_cpu = mcfg.dflash_sel_cpu;
    const bool dflash_use_host_embd =
            ubatch.token != nullptr &&
            ubatch.embd == nullptr &&
            model.dflash_selector_hidden != nullptr &&
            model.dspark_markov_w1 == nullptr &&
            sel_cpu &&
            tok_embd->ne[0] == n_embd &&
            dflash_host_table_ok(tok_embd) &&
            dflash_host_table_ok(model.dflash_selector_prev) &&
            dflash_host_table_ok(model.dflash_selector_next) &&
            dflash_host_shortlist_ok(model.dflash_shortlist_ids);

    const bool fused_inj_denoise =
            params.dflash_fused_inject_n > 0 &&
            params.dflash_fused_inject_feat != nullptr &&
            ubatch.token != nullptr &&
            params.dflash_fused_inject_n < n_tokens;
    const int64_t n_inj   = fused_inj_denoise ? (int64_t) params.dflash_fused_inject_n : 0;
    const int64_t n_noise = n_tokens - n_inj;

    ggml_tensor * inp_g_fused   = nullptr;
    ggml_tensor * inp_pos_inj   = nullptr;
    ggml_tensor * inp_pos_noise = inp_pos;
    if (fused_inj_denoise) {
        auto inp_f = std::make_unique<llm_graph_input_dflash_fused_feat>(
                params.dflash_fused_inject_feat, hparams.n_embd_inp_enc(), n_inj);
        inp_f->feat = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp_enc(), n_inj);
        ggml_set_input(inp_f->feat);
        ggml_tensor * f_cur = build_lora_mm(model.fc, inp_f->feat);
        inp_g_fused = build_norm(f_cur, model.output_norm_enc, NULL, LLM_NORM_RMS, -1);
        res->add_input(std::move(inp_f));

        if (rope_type == GGML_ROPE_TYPE_MROPE) {
            ggml_tensor * pos_2d = ggml_reshape_2d(ctx0, inp_pos, n_tokens, 4);
            inp_pos_inj = ggml_reshape_1d(ctx0,
                    ggml_cont(ctx0, ggml_view_2d(ctx0, pos_2d, n_inj, 4, pos_2d->nb[1], 0)),
                    n_inj * 4);
            inp_pos_noise = ggml_reshape_1d(ctx0,
                    ggml_cont(ctx0, ggml_view_2d(ctx0, pos_2d, n_noise, 4, pos_2d->nb[1], (size_t) n_inj * pos_2d->nb[0])),
                    n_noise * 4);
        } else {
            inp_pos_inj   = ggml_view_1d(ctx0, inp_pos, n_inj, 0);
            inp_pos_noise = ggml_view_1d(ctx0, inp_pos, n_noise, (size_t) n_inj * inp_pos->nb[0]);
        }
    }

    ggml_tensor * inp_tokens = nullptr;
    ggml_tensor * inpL       = nullptr;
    if (dflash_use_host_embd) {
        auto inp = std::make_unique<llm_graph_input_dflash_embd>(tok_embd, n_embd, n_inj);

        inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_noise);
        ggml_set_input(inp->embd);

        inpL = inp->embd;
        cb(inpL, "inp_noise_embd", -1);

        res->add_input(std::move(inp));
    } else {
        auto inp = std::make_unique<llm_graph_input_embd>(n_embd);

        inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
        ggml_set_input(inp->tokens);
        res->t_inp_tokens = inp->tokens;

        inp_tokens = fused_inj_denoise
            ? ggml_view_1d(ctx0, inp->tokens, n_noise, (size_t) n_inj * inp->tokens->nb[0])
            : inp->tokens;

        inpL = ggml_get_rows(ctx0, tok_embd, inp_tokens);
        cb(inpL, "inp_noise_embd", -1);

        res->add_input(std::move(inp));
    }

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        ggml_tensor * noise_norm = build_norm(inpL, layer.attn_norm, NULL, LLM_NORM_RMS, il);
        cb(noise_norm, "noise_norm", il);

        ggml_tensor * attn_dynamic = nullptr;
        if (layer.dflash_attn_conv_proj) {
            attn_dynamic = build_lora_mm(layer.dflash_attn_conv_proj, noise_norm);
            noise_norm = build_dflash2_conv(*this, noise_norm, attn_dynamic, layer.dflash_attn_conv_base, 0);
            cb(noise_norm, "attn_conv_in", il);
        }

        ggml_tensor * Qcur = build_lora_mm(layer.wq, noise_norm);
        ggml_tensor * Kcur = build_lora_mm(layer.wk, noise_norm);
        ggml_tensor * Vcur = build_lora_mm(layer.wv, noise_norm);

        Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head, n_head,    n_noise);
        Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_noise);
        Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_noise);

        Qcur = build_norm(Qcur, layer.attn_q_norm, NULL, LLM_NORM_RMS, il);
        Kcur = build_norm(Kcur, layer.attn_k_norm, NULL, LLM_NORM_RMS, il);

        Qcur = build_rope(Qcur, inp_pos_noise);
        Kcur = build_rope(Kcur, inp_pos_noise);
        cb(Qcur, "Qcur", il);
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);

        // cache-aware, non-causal attention
        ggml_tensor * cur = nullptr;
        if (fused_inj_denoise) {
            ggml_tensor * Kcur_inj = build_lora_mm(layer.wk, inp_g_fused);
            ggml_tensor * Vcur_inj = build_lora_mm(layer.wv, inp_g_fused);
            Kcur_inj = ggml_reshape_3d(ctx0, Kcur_inj, n_embd_head, n_head_kv, n_inj);
            Vcur_inj = ggml_reshape_3d(ctx0, Vcur_inj, n_embd_head, n_head_kv, n_inj);
            Kcur_inj = build_norm(Kcur_inj, layer.attn_k_norm, NULL, LLM_NORM_RMS, il);
            Kcur_inj = build_rope(Kcur_inj, inp_pos_inj);

            ggml_tensor * Kcur_all = ggml_concat(ctx0, Kcur_inj, Kcur, 2);
            ggml_tensor * Vcur_all = ggml_concat(ctx0, Vcur_inj, Vcur, 2);

            const bool is_swa = use_iswa && hparams.is_swa(il);
            const auto * kv = use_iswa
                ? (is_swa ? inp_attn_iswa->mctx->get_swa() : inp_attn_iswa->mctx->get_base())
                : inp_attn->mctx;
            ggml_tensor * k_idxs = use_iswa
                ? (is_swa ? inp_attn_iswa->get_k_idxs_swa() : inp_attn_iswa->get_k_idxs())
                : inp_attn->get_k_idxs();
            ggml_tensor * v_idxs = use_iswa
                ? (is_swa ? inp_attn_iswa->get_v_idxs_swa() : inp_attn_iswa->get_v_idxs())
                : inp_attn->get_v_idxs();
            ggml_tensor * kq_mask = use_iswa
                ? (is_swa ? inp_attn_iswa->get_kq_mask_swa() : inp_attn_iswa->get_kq_mask())
                : inp_attn->get_kq_mask();
            ggml_tensor * k_rot = use_iswa
                ? (is_swa ? inp_attn_iswa->self_k_rot_swa : inp_attn_iswa->self_k_rot)
                : inp_attn->self_k_rot;
            ggml_tensor * v_rot = use_iswa
                ? (is_swa ? inp_attn_iswa->self_v_rot_swa : inp_attn_iswa->self_v_rot)
                : inp_attn->self_v_rot;

            if (k_rot) {
                Qcur     = llama_mul_mat_hadamard(ctx0, Qcur,     k_rot);
                Kcur_all = llama_mul_mat_hadamard(ctx0, Kcur_all, k_rot);
            }
            if (v_rot) {
                Vcur_all = llama_mul_mat_hadamard(ctx0, Vcur_all, v_rot);
            }
            ggml_build_forward_expand(gf, Qcur);
            ggml_build_forward_expand(gf, Vcur_all);
            ggml_build_forward_expand(gf, Kcur_all);
            ggml_build_forward_expand(gf, kv->cpy_k(ctx0, Kcur_all, k_idxs, il));
            ggml_build_forward_expand(gf, kv->cpy_v(ctx0, Vcur_all, v_idxs, il));

            ggml_tensor * kq_mask_noise = ggml_view_2d(
                    ctx0, kq_mask, kq_mask->ne[0], n_noise, kq_mask->nb[1], (size_t) n_inj * kq_mask->nb[1]);
            cur = build_attn_mha(
                    Qcur,
                    kv->get_k(ctx0, il),
                    kv->get_v(ctx0, il),
                    nullptr, kq_mask_noise, nullptr, nullptr, kq_scale, il);
            if (v_rot) {
                cur = llama_mul_mat_hadamard(ctx0, cur, v_rot);
            }
            if (layer.wo) {
                cur = build_lora_mm(layer.wo, cur, NULL);
            }
        } else {
            cur = use_iswa
                ? build_attn(inp_attn_iswa, layer.wo, NULL, NULL, Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il)
                : build_attn(inp_attn,      layer.wo, NULL, NULL, Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
        }

        if (attn_dynamic) {
            cur = build_dflash2_conv(*this, cur, attn_dynamic, layer.dflash_attn_conv_base, 1);
            cb(cur, "attn_conv_out", il);
        }

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpL);
        cb(ffn_inp, "ffn_inp", il);

        cur = build_norm(ffn_inp, layer.ffn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        ggml_tensor * ffn_dynamic = nullptr;
        if (layer.dflash_ffn_conv_proj) {
            ffn_dynamic = build_lora_mm(layer.dflash_ffn_conv_proj, cur);
            cur = build_dflash2_conv(*this, cur, ffn_dynamic, layer.dflash_ffn_conv_base, 0);
            cb(cur, "ffn_conv_in", il);
        }

        cur = build_ffn(cur,
                layer.ffn_up,   NULL, NULL,
                layer.ffn_gate, NULL, NULL,
                layer.ffn_down, NULL, NULL,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);

        if (ffn_dynamic) {
            cur = build_dflash2_conv(*this, cur, ffn_dynamic, layer.dflash_ffn_conv_base, 1);
            cb(cur, "ffn_conv_out", il);
        }

        cur = ggml_add(ctx0, cur, ffn_inp);
        cb(cur, "l_out", il);

        inpL = cur;
    }

    ggml_tensor * cur = build_norm(inpL, model.output_norm, NULL, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);

    res->t_embd = cur;

    // lm_head from the target model (shared via ctx_other)
    auto * output = model.output;
    ggml_tensor * output_s = model.output_s;
    if (output == nullptr) {
        GGML_ASSERT(cparams.ctx_other != nullptr);
        const auto * model_other = llama_get_model(cparams.ctx_other);
        GGML_ASSERT(model_other->output != nullptr && "DFlash decoder requires the target model's output projection");
        output = model_other->output;
        // G2-A4: the target output scale (LLM_TENSOR_OUTPUT/"scale") must be applied here as well,
        // otherwise the draft logits differ from the target head for any non-unit output_s.
        // TODO(G2-A4): the target's LoRA adapters are still not applied here (the draft context
        //              has its own lora set).
        output_s = model_other->output_s;

    }

    // The A4 layout only applies to the noise-block decode ([anchor, MASK x (block_rows-1)],
    // one block per sequence), and only when the caller explicitly marked *this* decode via
    // llama_dflash_a4_set_pool(). A normal token decode with the same token count (e.g. a
    // 7-token caller batch with all logits) must keep the legacy head/chain. The output mask is
    // part of the identity: only the first head_k rows may request logits.
    const uint64_t a4_mask = llama_graph_a4_output_mask(ubatch, params.a4_block_rows);
    const uint64_t a4_expected_mask = params.a4_head_k >= 64
        ? ~(uint64_t) 0 : ((uint64_t) 1 << params.a4_head_k) - 1;
    const bool a4_out_mask = ubatch.token != nullptr && a4_mask == a4_expected_mask;
    const bool a4_arm = params.a4_armed && params.a4_decode && a4_out_mask &&
        ubatch.n_seqs_unq == 1 && (int32_t) ubatch.n_tokens == params.a4_block_rows;
    if (params.a4_decode && !a4_arm) {
        // A marked A4 decode must never silently fall back to the legacy head: the caller still
        // unpacks pre-norm rows using the A4 layout, so a mismatched batch would corrupt the
        // aux/pool channel.
        GGML_ABORT("%s: A4 decode marked but batch does not match the A4 layout "
                "(tokens=%u block_rows=%d n_seqs=%u mask=0x%llx expected=0x%llx)\n",
                __func__, ubatch.n_tokens, params.a4_block_rows, ubatch.n_seqs_unq,
                (unsigned long long) a4_mask, (unsigned long long) a4_expected_mask);
    }
    // The pool contents (ids/anchor/mode) are per-decode state owned by the same context. The
    // graph input keeps a stable pointer and reads it at set_input(); the topology is fixed in
    // params and checked by allow_reuse().
    const llama_dflash_a4_state * a4_state = params.ctx != nullptr ? &params.ctx->dflash_a4() : nullptr;

    // G2-A4 pool arm: restricted head + in-pool chain. No full-vocab logits are produced.
    if (a4_arm && params.a4_pool_mode) {
        auto inp_a4 = std::make_unique<llm_graph_input_a4_pool>(
                a4_state, params.a4_n_pool, params.a4_block_rows, params.a4_head_k, params.a4_aux_rows,
                /*pool_mode=*/ true);

        inp_a4->ids_first  = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, params.a4_n_pool);
        // only candidate rows 1..head_k-1 read the shared pool; with head_k == 1 the tensor would
        // be an unused graph input (not allocated -> set_input would crash)
        inp_a4->ids_shared = params.a4_head_k > 1
            ? ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, params.a4_n_pool)
            : nullptr;
        inp_a4->anchor     = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 1);
        inp_a4->idx_cand   = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, params.a4_head_k);
        inp_a4->idx_aux    = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, params.a4_aux_rows);
        for (ggml_tensor * t : { inp_a4->ids_first, inp_a4->ids_shared, inp_a4->anchor,
                                 inp_a4->idx_cand, inp_a4->idx_aux }) {
            if (t != nullptr) {
                ggml_set_input(t);
            }
        }

        build_dspark_pool_head(*this, model, output, output_s, inp_a4.get(), (int32_t) n_embd);

        res->add_input(std::move(inp_a4));
        return;
    }

    // G2-A4 full arm: the full-vocab head is only needed for the head_k candidate rows. The
    // lookahead rows (head_k+1 .. block_rows-1) never go through the draft head - their logits come
    // from the target aux head. Applying the head to all 7 rows only added compute + 4 x 992 KB of
    // logits writes (the Q6_K weight traffic is the same for M=3 and M=7).
    auto inp_a4 = std::make_unique<llm_graph_input_a4_pool>(
            a4_state, params.a4_n_pool, params.a4_block_rows, params.a4_head_k, params.a4_aux_rows,
            /*pool_mode=*/ false);

    ggml_tensor * selector_logits         = nullptr;
    ggml_tensor * selector_embd           = res->t_embd;
    ggml_tensor * selector_gate           = nullptr;
    int64_t       selector_pos_offset     = 0;
    float         selector_deferred_scale = 0.0f;
    if (a4_arm) {
        inp_a4->idx_cand = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, params.a4_head_k);
        inp_a4->idx_aux  = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, params.a4_aux_rows);
        ggml_set_input(inp_a4->idx_cand);
        ggml_set_input(inp_a4->idx_aux);

        ggml_tensor * h_c = ggml_get_rows(ctx0, res->t_embd, inp_a4->idx_cand); // [n_embd, head_k]

        cur = build_lora_mm(output, h_c, output_s); // [n_vocab, head_k]
        cb(cur, "result_output", -1);
        res->t_logits = cur;
        ggml_build_forward_expand(gf, cur);

        // task-22 diagnostic (LLAMA_A4_FAKEGATHER=1): run exactly the pool arm's cross-context gathers
        // on the FULL arm. If the full arm then starts to drift like the pool arm, that op has a side
        // effect on the target's weight/device buffers; if it stays lossless, the pool arm's other ops
        // (3x MUL_MAT / pad / concat) or the extra graph shape are to blame.
        if (mcfg.a4_fake_gather) {
            inp_a4->ids_first  = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, params.a4_n_pool);
            inp_a4->ids_shared = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, params.a4_n_pool);
            ggml_set_input(inp_a4->ids_first);
            ggml_set_input(inp_a4->ids_shared);

            ggml_tensor * f1 = ggml_get_rows(ctx0, output, inp_a4->ids_first);  // cross-context Q6_K gather
            ggml_tensor * f2 = ggml_get_rows(ctx0, output, inp_a4->ids_shared);
            ggml_format_name(f1, "a4_fakegather_0");
            ggml_format_name(f2, "a4_fakegather_1");
            ggml_set_output(f1); // must be materialised (never read on the host)
            ggml_set_output(f2);
            ggml_build_forward_expand(gf, f1);
            ggml_build_forward_expand(gf, f2);
        }
    } else {
        // Default-ON kill switch (set LLAMA_Q4_DFLASH_SLICE_OPT=0 to disable for A/B bisection).
        const bool dflash2_slice_opt = mcfg.dflash_slice_opt;
        const int64_t n_blocks = ubatch.n_seqs_unq;
        const int64_t tokens_per_block = (n_blocks > 0 && n_noise % n_blocks == 0) ? (n_noise / n_blocks) : 0;
        const int64_t dflash2_block_size = std::min<int64_t>(tokens_per_block, (int64_t) hparams.dflash_block_size);

        // When DFlash2 runs selector-only (n_outputs == 0, the standard speculative decode path):
        //  1. Row 0 (anchor) and any rows >= dflash_block_size are never read by the selector;
        //     slice cur to active rows [1 .. dflash2_block_size - 1] per block before LM head / TOP_K.
        //  2. Positive f_logit_scale (without final_logit_softcapping) is strictly order-preserving
        //     for TOP_K, so defer scaling until after GET_ROWS (top_k * n_sel_tokens floats instead
        //     of n_vocab * n_tokens floats).
        const bool dflash2_slice_rows = model.dflash_selector_hidden != nullptr &&
                dflash2_slice_opt && n_outputs == 0 && dflash2_block_size > 1;
        const bool dflash2_defer_scale = model.dflash_selector_hidden != nullptr &&
                dflash2_slice_opt && n_outputs == 0 &&
                std::isfinite(hparams.f_logit_scale) && hparams.f_logit_scale > 0.0f &&
                hparams.f_final_logit_softcapping == 0.0f;

        ggml_tensor * head_inp = cur;
        if (dflash2_slice_rows) {
            const int64_t n_sel_pos = dflash2_block_size - 1;
            if (n_blocks == 1) {
                head_inp = ggml_view_2d(ctx0, cur, n_embd, n_sel_pos, cur->nb[1], cur->nb[1]);
            } else {
                ggml_tensor * cur_blk = ggml_reshape_3d(ctx0, cur, n_embd, tokens_per_block, n_blocks);
                head_inp = ggml_cont_2d(ctx0,
                        ggml_view_3d(ctx0, cur_blk, n_embd, n_sel_pos, n_blocks,
                                cur_blk->nb[1], cur_blk->nb[2], cur_blk->nb[1]),
                        n_embd, n_sel_pos * n_blocks);
            }
            selector_embd       = head_inp;
            selector_pos_offset = 1;
        }

        // Hoist the selector hidden projection into the body batch (before result_output):
        // it depends only on selector_embd (not logits/TOP_K/GET_ROWS), eliminating a
        // standalone host<->DSP sync round-trip when selector ops are isolated.
        if (model.dflash_selector_hidden && (inp_tokens || dflash_use_host_embd) && selector_embd) {
            selector_gate = build_lora_mm(model.dflash_selector_hidden, selector_embd);
            ggml_build_forward_expand(gf, selector_gate);
        }

        // keep the legacy (pre-A4) head for non-A4 decodes: adding output_s here would silently
        // change default dspark behaviour, so the scale stays an A4-only change.
        cur = build_lora_mm(output, head_inp, model.dflash_selector_hidden ? output_s : nullptr);
        // DFlash2 feeds these logits to the selector, so they need the target's output
        // transforms; DFlash1 and DSpark read them through the sampler instead
        if (model.dflash_selector_hidden) {
            if (dflash2_defer_scale) {
                selector_deferred_scale = hparams.f_logit_scale;
            } else if (hparams.f_logit_scale != 0.0f) {
                cur = ggml_scale(ctx0, cur, hparams.f_logit_scale);
            }
            if (hparams.f_final_logit_softcapping > 0.0f) {
                cur = ggml_scale(ctx0, cur, 1.0f / hparams.f_final_logit_softcapping);
                cur = ggml_tanh(ctx0, cur);
                cur = ggml_scale(ctx0, cur, hparams.f_final_logit_softcapping);
            }
        }
        cb(cur, "result_output", -1);
        selector_logits = cur;
        if (!dflash2_slice_rows && !dflash2_defer_scale && model.dflash_shortlist_ids == nullptr) {
            res->t_logits = cur;
        }
        ggml_build_forward_expand(gf, cur);
    }

    // DSpark: bias the draft logits with the Markov head
    if (model.dspark_markov_w1) {
        // G2-A4: only the proposal rows run the chain (in the A4 full arm the head above already
        // only produced those rows), and the pre-norm channel is repurposed for the aux-hidden/z
        // packing instead of the confidence broadcast.
        ggml_tensor * dspark_base = a4_arm ? res->t_logits : selector_logits;
        build_dspark_markov_head(*this, model, inp_tokens, dspark_base,
                a4_arm ? params.a4_head_k : 0, /*conf_channel=*/ !a4_arm,
                a4_arm ? params.a4_block_rows : 0);
    }

    if (a4_arm) {
        // publish the lookahead rows (block rows head_k+1..block_rows-1) for the target aux head;
        // they leave the draft context through the pre-norm channel
        ggml_tensor * h_a = ggml_get_rows(ctx0, res->t_embd, inp_a4->idx_aux); // [n_embd, aux_rows]

        ggml_tensor * packed = a4_pack_hidden(*this, h_a, nullptr, (int32_t) n_embd,
                                              params.a4_block_rows, params.a4_head_k);

        res->t_h_pre_norm = packed;
        ggml_build_forward_expand(gf, packed);
    }

    if (a4_arm || inp_a4->idx_aux != nullptr) {
        res->add_input(std::move(inp_a4));
    }

    if (model.dflash_selector_hidden) {
        if (mcfg.dflash_tag_nf()) q4_dflash_tag_graph(gf, "q4_nf/");
        build_dflash2_selector(*this, model, mcfg, inp_tokens,
                selector_logits ? selector_logits : res->t_logits,
                selector_embd, selector_pos_offset, selector_deferred_scale, selector_gate, n_noise);
    }
}
