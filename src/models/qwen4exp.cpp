#include "models.h"
#include "llama-moe-slot.h"
#include "llama-engram.h"
#include "../llama-residual-proj.h"
#include "llama-impl.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"
#include "q4-rs-dump.h"
#include "q4-rs-ring.h"
#include "qwen4-ple-prefetch.h"

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

void llama_model_qwen4exp::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,        hparams.n_ff_exp, false);
    ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);

    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS,    hparams.rope_sections, 4, true);

    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);
    GGML_ASSERT(hparams.ssm_d_conv  > 0 && hparams.ssm_d_inner > 0 && hparams.ssm_d_state > 0 &&
                hparams.ssm_dt_rank > 0 && hparams.ssm_n_group > 0);

    // HC; low_rank is qwen4exp-specific, DeepSeek-V4 leaves it absent (full rank)
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,    hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    GGML_ASSERT(hparams.dsv4_hc_mult > 0 && hparams.hc_low_rank > 0);
    hparams.n_embd_out_impl = hparams.dsv4_hc_mult * hparams.n_embd;

    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    GGML_ASSERT(hparams.indexer_n_head > 0
             && hparams.indexer_head_size > 0
             && hparams.indexer_top_k > 0);
    ml.get_key_or_arr(LLM_KV_ATTENTION_COMPRESS_RATIOS, hparams.dsv4_compress_ratios, hparams.n_layer, false);

    // PLE n-gram hash embeddings; if the key group is absent every field stays zero
    hparams.is_ple_impl.reset();
    hparams.ple_n_heads = 0;

    uint32_t n_ple = 0;
    ml.get_arr_n(LLM_KV_PLE_LAYERS, n_ple, false);
    if (n_ple > 0) {
        std::vector<uint32_t> ple_layers;
        ml.get_arr(LLM_KV_PLE_LAYERS, ple_layers);
        GGML_ASSERT(n_ple == 1 && "qwen4exp supports only one PLE layer");
        for (uint32_t il : ple_layers) {
            if (il >= hparams.n_layer) {
                throw std::runtime_error(format("PLE layer %u is out of range", il));
            }
            hparams.is_ple_impl.set(il);
        }

        ml.get_key(LLM_KV_PLE_NGRAM_SIZE,      hparams.ple_ngram_size);
        ml.get_key(LLM_KV_PLE_HEADS_PER_NGRAM, hparams.ple_heads_per_ngram);
        ml.get_key(LLM_KV_PLE_CONV_KERNEL,     hparams.ple_conv_kernel);
        ml.get_key(LLM_KV_PLE_EOS_TOKEN_ID,    hparams.ple_eos_token_id);
        // optional: files written before this key fall back to the EOS token
        ml.get_key(LLM_KV_PLE_IMAGE_TOKEN_ID,  hparams.ple_image_token_id, false);
        ml.get_key(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, hparams.n_embd_per_layer);
        GGML_ASSERT(hparams.ple_conv_kernel > 0 && hparams.n_embd_per_layer > 0);

        hparams.ple_n_heads  = (hparams.ple_ngram_size - 1) * hparams.ple_heads_per_ngram;
        hparams.ple_head_dim = hparams.n_embd_per_layer;
        if (hparams.ple_ngram_size < 2 || hparams.ple_ngram_size > LLAMA_MAX_PLE_NGRAM) {
            throw std::runtime_error(format("PLE n-gram size %u is out of range", hparams.ple_ngram_size));
        }
        if (hparams.ple_n_heads == 0 || hparams.ple_n_heads > LLAMA_MAX_PLE_HEADS) {
            throw std::runtime_error(format("PLE head count %u is out of range", hparams.ple_n_heads));
        }

        ml.get_arr(LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_layer_multipliers);

        // the file stores the head ranges as uint64, so read at that width and narrow to the int32 the gather uses
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_offsets     = {};
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_vocab_sizes = {};
        ml.get_arr(LLM_KV_PLE_HEAD_OFFSETS,     head_offsets);
        ml.get_arr(LLM_KV_PLE_HEAD_VOCAB_SIZES, head_vocab_sizes);
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            if (head_vocab_sizes[h] == 0 ||
                head_offsets[h]     > INT32_MAX ||
                head_vocab_sizes[h] > INT32_MAX ||
                head_offsets[h] + head_vocab_sizes[h] > INT32_MAX) {
                throw std::runtime_error(format("PLE head %u range does not fit the int32 row index", h));
            }
            hparams.ple_head_offsets[h]     = (uint32_t) head_offsets[h];
            hparams.ple_head_vocab_sizes[h] = (uint32_t) head_vocab_sizes[h];
        }
    }

    ml.get_key(LLM_KV_NEXTN_PREDICT_LAYERS, hparams.nextn_predict_layers, false);
    GGML_ASSERT(hparams.nextn_predict_layers < hparams.n_layer);

    // linear attention everywhere except every full_attention_interval-th layer
    std::array<uint32_t, LLAMA_MAX_LAYERS> recurrent{};
    if (ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, recurrent, hparams.n_layer, false)) {
        std::copy_n(recurrent.begin(), hparams.n_layer, hparams.recurrent_layer_arr.begin());
    } else {
        uint32_t full_attn_interval = 4;
        ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
        GGML_ASSERT(full_attn_interval > 0);
        for (uint32_t i = 0; i < hparams.n_layer; ++i) {
            hparams.recurrent_layer_arr[i] = (i < (hparams.n_layer - hparams.nextn_predict_layers)) && ((i + 1) % full_attn_interval != 0);
        }
    }

    switch (hparams.n_layer - hparams.nextn_predict_layers) {
        case 40: type = LLM_TYPE_35B_A3B; break;
        case 48: type = LLM_TYPE_A3B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_qwen4exp::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t hc_lr  = hparams.hc_low_rank;

    const int n_main = n_layer - hparams.nextn_predict_layers;
    const bool mtp_only = (hparams.nextn_predict_layers > 0) &&
        !ml.get_tensor_meta(tn(LLM_TENSOR_HC_ATTN_NORM, "weight", 0).str().c_str());
    const int trunk_flags = mtp_only ? TENSOR_NOT_REQUIRED : 0;
    const int mtp_flags   = mtp_only ? 0 : TENSOR_SKIP;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, 0);

    // there is no output_norm: the final hyper-connection mixer carries it
    hc_head_norm = create_tensor(tn(LLM_TENSOR_HC_HEAD_NORM, "weight"), { hc_dim }, trunk_flags);
    hc_head_down = create_tensor(tn(LLM_TENSOR_HC_HEAD_DOWN, "weight"), { hc_dim, hc_lr }, trunk_flags);
    hc_head_up   = create_tensor(tn(LLM_TENSOR_HC_HEAD_UP,   "weight"), { hc_lr, hc_dim }, trunk_flags);

    output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
    }

    // flat [ple_head_dim, n_rows] gather target; n_rows is padded, so read it back
    if (hparams.ple_n_heads > 0 && !mtp_only) {
        const std::string ple_name = tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight").str();
        int64_t ple_rows = 0;
        if (const auto * ple_w = ml.get_weight(ple_name.c_str())) {
            ple_rows = ple_w->tensor->ne[1];
        } else if (ml.set_tensor_data != nullptr) {
            for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
                ple_rows = std::max<int64_t>(ple_rows,
                        (int64_t) hparams.ple_head_offsets[h] + hparams.ple_head_vocab_sizes[h]);
            }
        } else {
            ple_rows = ml.require_weight(ple_name.c_str()).tensor->ne[1];
        }

        // sanity check
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            if ((int64_t) hparams.ple_head_offsets[h] + hparams.ple_head_vocab_sizes[h] > ple_rows) {
                throw std::runtime_error(format("PLE head %u range exceeds the %" PRId64 " table rows", h, ple_rows));
            }
        }
        per_layer_tok_embd = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight"),
                                           { hparams.ple_head_dim, ple_rows }, 0);
    }

    for (int il = 0; il < n_layer; ++il) {
        const bool is_mtp = il >= n_main;
        const int flags = is_mtp ? mtp_flags : trunk_flags;
        auto & layer = layers[il];
        if (is_mtp) {
            layer.nextn.eh_proj      = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,      "weight", il), { 2*n_embd, n_embd }, flags);
            layer.nextn.enorm        = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,        "weight", il), { n_embd }, flags);
            layer.nextn.hnorm        = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,        "weight", il), { hc_dim }, flags);
            layer.nextn.hc_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_NORM, "weight", il), { hc_dim }, flags);
            layer.nextn.hc_head_down = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_DOWN, "weight", il), { hc_dim, hc_lr }, flags);
            layer.nextn.hc_head_up   = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_UP,   "weight", il), { hc_lr, hc_dim }, flags);
        }

        const int64_t n_ff_exp   = hparams.n_ff_exp   ? hparams.n_ff_exp   : n_ff / n_expert_used;
        const int64_t n_ff_shexp = hparams.n_ff_shexp ? hparams.n_ff_shexp : n_ff;

        const int64_t head_k_dim = hparams.ssm_d_state;
        const int64_t head_v_dim = hparams.ssm_d_state;
        const int64_t n_k_heads  = hparams.ssm_n_group;
        const int64_t n_v_heads  = hparams.ssm_dt_rank;
        const int64_t key_dim    = head_k_dim * n_k_heads;
        const int64_t value_dim  = head_v_dim * n_v_heads;
        const int64_t conv_dim   = key_dim * 2 + value_dim;

        auto create_merged = [&](llm_tensor t_merged, llm_tensor t_a, llm_tensor t_b, int64_t n_in, int64_t n_a, int64_t n_b,
                ggml_tensor *& merged, ggml_tensor *& a, ggml_tensor *& b) {
            if (flags & TENSOR_SKIP) {
                const int skip = TENSOR_NOT_REQUIRED | TENSOR_SKIP;
                create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, skip | TENSOR_SKIP_IF_VIRTUAL);
                create_tensor(tn(t_a,      "weight", il), { n_in, n_a },       skip);
                create_tensor(tn(t_b,      "weight", il), { n_in, n_b },       skip);
                return;
            }
            merged = create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, flags | TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
            if (!merged) {
                a = create_tensor(tn(t_a, "weight", il), { n_in, n_a }, flags);
                b = create_tensor(tn(t_b, "weight", il), { n_in, n_b }, flags);
            }
        };

        // two HC modules per layer: before the token mixer, before the MoE
        layer.hc_attn_norm   = create_tensor(tn(LLM_TENSOR_HC_ATTN_NORM,   "weight", il), { hc_dim }, flags);
        layer.hc_attn_up     = create_tensor(tn(LLM_TENSOR_HC_ATTN_UP,     "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_ATTN_DOWN_INJECT, LLM_TENSOR_HC_ATTN_DOWN, LLM_TENSOR_HC_ATTN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_attn_down_inject, layer.hc_attn_down, layer.hc_attn_inject);
        layer.hc_ffn_norm    = create_tensor(tn(LLM_TENSOR_HC_FFN_NORM,    "weight", il), { hc_dim }, flags);
        layer.hc_ffn_up      = create_tensor(tn(LLM_TENSOR_HC_FFN_UP,      "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_FFN_DOWN_INJECT, LLM_TENSOR_HC_FFN_DOWN, LLM_TENSOR_HC_FFN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_ffn_down_inject, layer.hc_ffn_down, layer.hc_ffn_inject);

        if (!hparams.is_recurrent(il)) {
            // full attention: wq holds [q|gate] interleaved per head
            create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, flags);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { n_embd_head_k * n_head, n_embd }, flags);

            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, flags);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, flags);

            const int64_t idx_dim = hparams.indexer_head_size;
            layer.index_q_proj = create_tensor(tn(LLM_TENSOR_INDEXER_Q_PROJ, "weight", il), { n_embd, hparams.indexer_n_head * idx_dim }, flags);
            layer.index_k_proj = create_tensor(tn(LLM_TENSOR_INDEXER_K_PROJ, "weight", il), { n_embd, idx_dim }, flags);
            layer.index_q_norm = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM, "weight", il), { idx_dim }, flags);
            layer.index_k_norm = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM, "weight", il), { idx_dim }, flags);
        } else {
            create_merged(LLM_TENSOR_ATTN_QKV_GATE, LLM_TENSOR_ATTN_QKV, LLM_TENSOR_ATTN_GATE, n_embd, key_dim * 2 + value_dim, value_dim,
                    layer.wqkv_z, layer.wqkv, layer.wqkv_gate);
            layer.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D, "weight", il), { hparams.ssm_d_conv, conv_dim }, flags);
            layer.ssm_dt     = create_tensor(tn(LLM_TENSOR_SSM_DT,     "bias",   il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,         il), { hparams.ssm_dt_rank }, flags);
            create_merged(LLM_TENSOR_SSM_BETA_ALPHA_CAT, LLM_TENSOR_SSM_BETA, LLM_TENSOR_SSM_ALPHA, n_embd, n_v_heads, n_v_heads,
                    layer.ssm_beta_alpha_cat, layer.ssm_beta, layer.ssm_alpha);
            layer.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,   "weight", il), { head_v_dim }, flags);
            layer.ssm_out    = create_tensor(tn(LLM_TENSOR_SSM_OUT,    "weight", il), { value_dim, n_embd }, flags);
        }

        if (hparams.is_ple(il)) {
            layer.ple_key        = create_tensor(tn(LLM_TENSOR_PLE_KEY,        "weight", il), { n_embd, hc_dim }, flags);
            layer.ple_value      = create_tensor(tn(LLM_TENSOR_PLE_VALUE,      "weight", il), { n_embd, n_embd }, flags);
            layer.ple_norm_key   = create_tensor(tn(LLM_TENSOR_PLE_NORM_KEY,   "weight", il), { hc_dim }, flags);
            layer.ple_norm_query = create_tensor(tn(LLM_TENSOR_PLE_NORM_QUERY, "weight", il), { hc_dim }, flags);
            layer.ple_norm_conv  = create_tensor(tn(LLM_TENSOR_PLE_NORM_CONV,  "weight", il), { hc_dim }, flags);
            layer.ple_conv1d     = create_tensor(tn(LLM_TENSOR_PLE_CONV1D,     "weight", il), { hparams.ple_conv_kernel, hc_dim }, flags);
        }

        layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", il), { n_embd, n_expert }, flags);
        if (!moe_slot_bank_enabled() || mtp_only || is_mtp) {
            const int expert_flags = (flags & TENSOR_SKIP) ? (flags | TENSOR_NOT_REQUIRED) : flags;
            layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { n_ff_exp, n_embd, n_expert }, expert_flags);
            create_tensor_gate_up_exps(layer, il, n_embd, n_ff_exp, n_expert, expert_flags);
        }

        layer.ffn_gate_inp_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", il), { n_embd }, flags);
        layer.ffn_gate_shexp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP,     "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_up_shexp       = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,       "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_down_shexp     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,     "weight", il), { n_ff_shexp, n_embd }, flags);
    }

    if (!mtp_only && moe_slot_bank_enabled()) {
        load_routed_expert_tensors(ml, n_main, n_main, 0);
    }
}

std::unique_ptr<llm_graph_context> llama_model_qwen4exp::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(*this, params);
    }
    return std::make_unique<graph>(*this, params);
}

// DFlash drafters read the layer inputs as [n_embd, T] rows, so collapse the streams
static ggml_tensor * hc_stream_mean(ggml_context * ctx, ggml_tensor * x) {
    const int64_t n_embd = x->ne[0];
    const int64_t hc     = x->ne[1];
    const int64_t nt     = x->ne[2];

    ggml_tensor * acc = ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], 0);
    for (int64_t s = 1; s < hc; ++s) {
        acc = ggml_add(ctx, acc, ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], s*x->nb[1]));
    }

    return ggml_scale(ctx, acc, 1.0f / (float) hc);
}

// GGML_OP_DSV4_HC_PRE / GGML_OP_DSV4_HC_POST are implemented only in ggml-cpu and ggml-hexagon.
// On non-HTP GPU/accelerator backends (CUDA, Vulkan, Metal, etc.), auto-disable fused HC ops
// unless explicitly overridden via LLAMA_Q4_HC_FUSED=1, avoiding CPU-fallback graph splits.
static bool q4_layer_supports_hc_fused(
        const llama_model        & model,
        int                        il,
        const llama_model_config & mcfg,
        const ggml_tensor        * fallback_tensor = nullptr) {
    if (!mcfg.q4_hc_fused) {
        return false;
    }
    if (mcfg.q4_hc_fused_explicit) {
        return true;
    }
    ggml_backend_dev_t dev = (il >= 0 && il < (int) model.hparams.n_layer)
        ? model.dev_layer(il)
        : model.dev_output();
    if (dev == nullptr && fallback_tensor != nullptr && fallback_tensor->buffer != nullptr) {
        if (ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(fallback_tensor->buffer)) {
            dev = ggml_backend_buft_get_device(buft);
        }
    }
    if (dev == nullptr) {
        return true;
    }
    return mcfg.should_use_q4_hc_fused(ggml_backend_dev_type(dev), ggml_backend_dev_name(dev));
}

// Hyper-connections keep hc parallel residual streams [n_embd, hc, T] in place of layer norms.
// Returns the mixed [n_embd, T] stream; `inject` gets the [hc, T] scatter weights.
ggml_tensor * llama_model_qwen4exp::graph::build_hc_mix(
        ggml_tensor *  x,
        ggml_tensor *  w_norm,
        ggml_tensor *  w_down,
        ggml_tensor *  w_up,
        ggml_tensor *  w_inject,
        ggml_tensor *  w_down_inject,
        ggml_tensor ** inject,
        int            il) {
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t nt     = x->ne[2];

    // grouped RMSNorm: reduce over one stream, then scale all streams with the [hc_dim] gamma
    // the converter folded each gamma to (1 + w)
    ggml_tensor * xn = ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps);
    const bool hc_fused     = q4_layer_supports_hc_fused(model, il, mcfg, w_norm);
    const int  hc_norm_mode = mcfg.q4_hc_group_norm;
    if (hc_norm_mode) {
        ggml_format_name(xn, "hc_group_rms-%d%s", il, hc_norm_mode == 1 ? "/q4_nf" : "");
        // Legal graph broadcast: gamma repeats over tokens while every stream
        // still has an independent RMS reduction over n_embd elements.
        ggml_tensor * gamma = ggml_reshape_3d(ctx0, w_norm, n_embd, hc, 1);
        xn = ggml_mul_inplace(ctx0, xn, gamma);
        ggml_format_name(xn, "hc_group_scaled-%d", il);
        xn = ggml_reshape_2d(ctx0, xn, hc_dim, nt);
    } else {
        xn = ggml_reshape_2d(ctx0, xn, hc_dim, nt);
        xn = ggml_mul(ctx0, xn, w_norm);
    }
    cb(xn, "hc_norm", il);

    ggml_tensor * lo;
    if (w_down_inject) {
        ggml_tensor * both = build_lora_mm(w_down_inject, xn);
        const int64_t rank = both->ne[0] - hc;
        lo = ggml_cont(ctx0, ggml_view_2d(ctx0, both, rank, nt, both->nb[1], 0));
        *inject = ggml_cont(ctx0, ggml_view_2d(ctx0, both, hc, nt, both->nb[1], ggml_row_size(both->type, rank)));
    } else {
        lo = build_lora_mm(w_down, xn);
        if (inject && w_inject) {
            // Keep w_inject adjacent to w_down on the same input xn so HTP MUL_MAT_NX can fuse them.
            *inject = build_lora_mm(w_inject, xn);
            cb(*inject, "hc_inject", il);
            ggml_build_forward_expand(gf, lo);
            ggml_build_forward_expand(gf, *inject);
        }
    }
    lo = ggml_silu(ctx0, ggml_scale(ctx0, lo, 1.0f / (float) hc));
    ggml_tensor * gate_logits = build_lora_mm(w_up, lo);

    ggml_tensor * mixed;
    if (hc_fused && hc == 4 && (n_embd % 32) == 0) {
        ggml_tensor * xn_3d = ggml_reshape_3d(ctx0, xn, n_embd, hc, nt);
        ggml_tensor * g_3d  = ggml_reshape_3d(ctx0, gate_logits, n_embd, hc, nt);
        mixed = ggml_dsv4_hc_pre(ctx0, xn_3d, g_3d, 1.0f / (float) hc, /*gated=*/true);
        cb(mixed, "hc_mixed", il);
    } else {
        ggml_tensor * gate = ggml_sigmoid(ctx0, gate_logits);
        cb(gate, "hc_gate", il);

        ggml_tensor * gated = ggml_mul(ctx0, xn, gate);
        gated = ggml_reshape_3d(ctx0, gated, n_embd, hc, nt);

        // collapse the streams by their mean
        mixed = ggml_view_2d(ctx0, gated, n_embd, nt,
                ggml_row_size(gated->type, n_embd) * hc, 0);
        mixed = ggml_cont(ctx0, mixed);
        for (int64_t c = 1; c < hc; ++c) {
            ggml_tensor * s = ggml_view_2d(ctx0, gated, n_embd, nt,
                    ggml_row_size(gated->type, n_embd) * hc,
                    ggml_row_size(gated->type, n_embd) * c);
            mixed = ggml_add(ctx0, mixed, s);
        }
        mixed = ggml_scale(ctx0, mixed, 1.0f / (float) hc);
        cb(mixed, "hc_mixed", il);
    }

    return mixed;
}

ggml_tensor * llama_model_qwen4exp::graph::build_hc_combine(
        ggml_tensor * residual,
        ggml_tensor * block_out,
        ggml_tensor * inject,
        int           il) {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = residual->ne[2];
    const ggml_tensor * fallback_w = (il >= 0 && (size_t) il < model.layers.size())
        ? model.layers[il].hc_ffn_norm
        : nullptr;
    const bool hc_fused = q4_layer_supports_hc_fused(model, il, mcfg, fallback_w);

    // 2*sigmoid centres the scatter weights on 1, so a zero injection is a plain residual add
    ggml_tensor * w = ggml_sigmoid(ctx0, ggml_scale(ctx0, inject, 1.0f / (float) hc));
    w = ggml_scale(ctx0, w, 2.0f);

    if (hc_fused && hc == 4 && (n_embd % 32) == 0 && block_out->ne[2] == 1 && block_out->ne[3] == 1) {
        ggml_tensor * cur = ggml_dsv4_hc_post(ctx0, block_out, residual, w, nullptr);
        cb(cur, "hc_combine", il);
        return cur;
    }

    w = ggml_reshape_3d(ctx0, w, 1, hc, nt);

    ggml_tensor * b = ggml_reshape_3d(ctx0, block_out, n_embd, 1, nt);
    b = ggml_repeat_4d(ctx0, b, n_embd, hc, nt, 1);

    ggml_tensor * cur = ggml_add(ctx0, residual, ggml_mul(ctx0, b, w));
    cb(cur, "hc_combine", il);

    return cur;
}

// LLAMA_QWEN4_PLE_HOIST is parsed via llama_model_config::should_hoist_ple().

llama_model_qwen4exp::graph::graph(const llama_model & model, const llm_graph_params & params) :
    llm_build_delta_net_base(params),
    model(model),
    capture_qsa_topk(!params.embeddings_layer_inp_skip && params.n_outputs > 0),
    layer_inp_tail_rows(params.embeddings_layer_inp_tail_rows) {
    const int64_t hc = hparams.dsv4_hc_mult;

    GGML_ASSERT(hparams.n_embd_head_v() == hparams.n_embd_head_k());

    int sections[4];
    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);

    ggml_tensor * inpL = build_inp_embd(model.tok_embd);
    cb(inpL, "model.input_embed", -1);

    auto * inp = build_inp_mem_hybrid();

    // qwen4exp always builds llama_memory_hybrid_idx, so this downcast is safe
    // the indexer cache inside it is absent when the GGUF has no indexer tensors
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx);

    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();
    if (mctx_idx) {
        GGML_ASSERT(mctx_idx->get_n_kv() == inp->mctx->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
    }

    const int n_main = n_layer - hparams.nextn_predict_layers;

    // Hoist PLE GET_ROWS before Layer 0 when enabled so the CPU gather merges
    // into Split 0 with tok_embd instead of forcing an HTP -> CPU -> HTP split
    // bounce at Layer 1. Registering llm_graph_input_ple early also starts
    // MADV_WILLNEED prefetch before remaining graph inputs and tok_embd gather.
    ggml_tensor * hoisted_ple_embd = nullptr;
    int ple_il = -1;
    for (int il = 0; il < n_main; ++il) {
        if (hparams.is_ple(il)) {
            ple_il = il;
            break;
        }
    }
    if (ple_il >= 0 && model.per_layer_tok_embd != nullptr) {
        const int64_t ple_rows_total = (int64_t) hparams.ple_n_heads * n_tokens;
        if (mcfg.should_hoist_ple(ple_rows_total)) {
            hoisted_ple_embd = build_ple_embd(mctx_hyb, ple_il, /* sync_prefetch = */ ple_rows_total > 256);
            ggml_build_forward_expand(gf, hoisted_ple_embd);
        }
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // the wide residual starts as hc identical copies of the embedding
    ggml_tensor * res_hc = ggml_repeat_4d(ctx0,
            ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens),
            n_embd, hc, n_tokens, 1);
    cb(res_hc, "hc_init", -1);

    for (int il = 0; il < n_main; ++il) {
        if (!cparams.embeddings_layer_inp_post_hc &&
            !params.embeddings_layer_inp_skip &&
            (size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il]) {
            res->t_layer_inp[il] = hc_stream_mean(ctx0, res_hc);
            cb(res->t_layer_inp[il], "layer_inp", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        }

        if (hparams.is_ple(il)) {
            res_hc = build_ple(inp->get_recr(), mctx_hyb, res_hc, il, hoisted_ple_embd);
        }

        ggml_tensor * inject = nullptr;
        ggml_tensor * cur = build_hc_mix(res_hc,
                model.layers[il].hc_attn_norm,
                model.layers[il].hc_attn_down,
                model.layers[il].hc_attn_up,
                model.layers[il].hc_attn_inject, model.layers[il].hc_attn_down_inject,
                &inject, il);

        if (cparams.embeddings_layer_inp_post_hc &&
            !params.embeddings_layer_inp_skip &&
            (size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il]) {
            ggml_tensor * cap = cur;
            const uint32_t tail_cap = layer_inp_tail_rows;
            if (tail_cap > 0 && n_tokens > (int64_t) tail_cap && cur->ne[0] == n_embd && cur->ne[1] == n_tokens) {
                const size_t row0 = (size_t) (n_tokens - (int64_t) tail_cap);
                cap = ggml_cont(ctx0, ggml_view_2d(ctx0, cur, n_embd, (int64_t) tail_cap, cur->nb[1], row0 * cur->nb[1]));
            }
            res->t_layer_inp[il] = cap;
            cb(res->t_layer_inp[il], "layer_inp_post_hc", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        }

        ggml_build_forward_expand(gf, cur);

        if (hparams.is_recurrent(il)) {
            cur = build_layer_attn_linear(inp->get_recr(), cur, il);
        } else {
            cur = build_layer_attn(inp->get_attn(), mctx_hyb, cur, inp_pos, sections, il);
        }
        if (params.residual_proj && params.residual_proj_scale != 0.0f) {
            cur = params.residual_proj->apply_attn(ctx0, cur, il, params.residual_proj_scale);
        }

        const bool need_all_h = cparams.embeddings_pre_norm && !cparams.embeddings_pre_norm_masked;
        if (il == n_main - 1 && inp_out_ids && !need_all_h) {
            // everything below is per token, so drop the rows that produce no output
            cur    = ggml_get_rows(ctx0, cur,    inp_out_ids);
            inject = ggml_get_rows(ctx0, inject, inp_out_ids);

            res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
            res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
            res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
        }

        res_hc = build_hc_combine(res_hc, cur, inject, il);

        cur = build_hc_mix(res_hc,
                model.layers[il].hc_ffn_norm,
                model.layers[il].hc_ffn_down,
                model.layers[il].hc_ffn_up,
                model.layers[il].hc_ffn_inject, model.layers[il].hc_ffn_down_inject,
                &inject, il);

        ggml_tensor * router_logits = build_expert_lookahead(model, cur, il, n_main, model.layers[il].ffn_gate_inp);
        cur = build_layer_ffn(cur, il, router_logits);
        if (params.residual_proj && params.residual_proj_scale != 0.0f) {
            cur = params.residual_proj->apply_ffn(ctx0, cur, il, params.residual_proj_scale);
        }
        cb(cur, "ffn_out", il);

        res_hc = build_hc_combine(res_hc, cur, inject, il);

        // "l_last" is the layer output name that build_cvec and imatrix look for
        cb(res_hc, "l_last", il);
    }

    // MTP head reads the hc-wide residual before the final mixer
    if (cparams.embeddings_pre_norm) {
        ggml_tensor * flat = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
        res->t_h_pre_norm = (cparams.embeddings_pre_norm_masked && inp_out_ids)
            ? ggml_get_rows(ctx0, flat, inp_out_ids)
            : flat;
        cb(res->t_h_pre_norm, "h_pre_norm", -1);
        ggml_build_forward_expand(gf, res->t_h_pre_norm);
    }

    if (inp_out_ids && cparams.embeddings_pre_norm && !cparams.embeddings_pre_norm_masked) {
        res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
        res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
        res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
    }

    // the final mixer is the output norm: there is no separate one
    ggml_tensor * cur = build_hc_mix(res_hc,
            model.hc_head_norm, model.hc_head_down, model.hc_head_up,
            nullptr, nullptr, nullptr, -1);

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur, model.output_s);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}

llama_model_qwen4exp::graph_mtp::graph_mtp(const llama_model & model, const llm_graph_params & params) :
    graph(model, params, no_build{}) {
    GGML_ASSERT(hparams.nextn_predict_layers == 1 && "qwen4exp MTP has a single block");

    const int64_t hc = hparams.dsv4_hc_mult;
    GGML_ASSERT(hparams.n_embd_out() == (uint32_t) (n_embd * hc) && "qwen4exp MTP hidden width mismatch");

    const int il = (int) hparams.n_layer - (int) hparams.nextn_predict_layers;
    const auto & layer = model.layers[il];

    GGML_ASSERT(layer.nextn.eh_proj && layer.nextn.enorm && layer.nextn.hnorm && layer.nextn.hc_head_norm &&
            "MTP block missing, load the model with MTP enabled");

    int sections[4];
    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);

    auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd_inp(), hparams.n_embd_out());

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
    ggml_set_input(inp->embd);

    inp->h = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_out(), n_tokens);
    ggml_set_input(inp->h);
    ggml_set_name(inp->h, "mtp_h_input");

    ggml_tensor * tok_embd;
    if (ubatch.token) {
        tok_embd = ggml_get_rows(ctx0, model.tok_embd, inp->tokens);
    } else {
        tok_embd = inp->embd;
    }
    cb(tok_embd, "mtp_tok_embd", il);

    ggml_tensor * h = inp->h;
    res->add_input(std::move(inp));

    auto * inp_hyb = build_inp_mem_hybrid();
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp_hyb->mctx);

    // the draft memory has no recurrent layer, but its input still has to be allocated
    ggml_build_forward_expand(gf, inp_hyb->get_recr()->s_copy);

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    ggml_tensor * h_norm = build_norm(h, layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    h_norm = ggml_reshape_3d(ctx0, h_norm, n_embd, hc, n_tokens);
    cb(h_norm, "mtp_hnorm", il);

    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    e_norm = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, e_norm, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);
    cb(e_norm, "mtp_enorm", il);

    ggml_tensor * eh_in  = ggml_concat(ctx0, e_norm, h_norm, 0); // [2*n_embd, hc, n_tokens]
    ggml_tensor * res_hc = build_lora_mm(layer.nextn.eh_proj, ggml_reshape_2d(ctx0, eh_in, 2*n_embd, hc*n_tokens));
    res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, n_tokens);
    cb(res_hc, "mtp_eh_proj", il);

    ggml_tensor * inject = nullptr;
    ggml_tensor * cur = build_hc_mix(res_hc,
            layer.hc_attn_norm, layer.hc_attn_down, layer.hc_attn_up,
            layer.hc_attn_inject, layer.hc_attn_down_inject, &inject, il);
    cur    = build_layer_attn(inp_hyb->get_attn(), mctx_hyb, cur, inp_pos, sections, il);
    res_hc = build_hc_combine(res_hc, cur, inject, il);

    cur = build_hc_mix(res_hc,
            layer.hc_ffn_norm, layer.hc_ffn_down, layer.hc_ffn_up,
            layer.hc_ffn_inject, layer.hc_ffn_down_inject, &inject, il);
    cur    = build_layer_ffn(cur, il);
    res_hc = build_hc_combine(res_hc, cur, inject, il);

    // the next draft step reads this residual as its h
    ggml_tensor * flat     = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, n_tokens);
    ggml_tensor * flat_out = inp_out_ids ? ggml_get_rows(ctx0, flat, inp_out_ids) : flat;
    res->t_h_pre_norm = cparams.embeddings_pre_norm_masked ? flat_out : flat;
    cb(res->t_h_pre_norm, "h_pre_norm", il);
    ggml_build_forward_expand(gf, res->t_h_pre_norm);

    cur = build_hc_mix(ggml_reshape_3d(ctx0, flat_out, n_embd, hc, flat_out->ne[1]),
            layer.nextn.hc_head_norm, layer.nextn.hc_head_down, layer.nextn.hc_head_up,
            nullptr, nullptr, nullptr, il);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur, model.output_s);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}

std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen4exp::graph::build_qkvz(
                ggml_tensor * input,
                        int   il) {
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    if (model.layers[il].wqkv_z) {
        // qkv and z read the same input: one matmul, then the qkv rows and the z rows
        ggml_tensor * qkvz = build_lora_mm(model.layers[il].wqkv_z, input);
        cb(qkvz, "linear_attn_qkvz", il);

        const int64_t n_z   = hparams.ssm_d_state * hparams.ssm_dt_rank;
        const int64_t n_qkv = qkvz->ne[0] - n_z;

        ggml_tensor * qkv_mixed = ggml_view_3d(ctx0, qkvz, n_qkv, n_seq_tokens, n_seqs, qkvz->nb[1], qkvz->nb[1] * n_seq_tokens, 0);
        cb(qkv_mixed, "linear_attn_qkv_mixed", il);

        ggml_tensor * z = ggml_view_2d(ctx0, qkvz, n_z, n_seq_tokens * n_seqs, qkvz->nb[1], ggml_row_size(qkvz->type, n_qkv));
        cb(z, "z", il);

        return { ggml_cont(ctx0, qkv_mixed), ggml_cont(ctx0, z) };
    }

    ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input, model.layers[il].wqkv_s);
    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);
    cb(qkv_mixed, "linear_attn_qkv_mixed", il);

    ggml_tensor * z = build_lora_mm(model.layers[il].wqkv_gate, input, model.layers[il].wqkv_gate_s);
    cb(z, "z", il);

    return { qkv_mixed, z };
}

ggml_tensor * llama_model_qwen4exp::graph::build_norm_gated(
        ggml_tensor * input,
        ggml_tensor * weights,
        ggml_tensor * gate,
        int           layer) {
    // the one numerical difference from Qwen3.5's GDN: sigmoid output gate, not silu
    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);
    ggml_tensor * gated = ggml_sigmoid(ctx0, gate);

    return ggml_mul(ctx0, normalized, gated);
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn_linear(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il) {
    const auto * mctx_cur = inp->mctx;

    const int64_t d_inner      = hparams.ssm_d_inner;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t head_k_dim   = hparams.ssm_d_state;
    const int64_t num_k_heads  = hparams.ssm_n_group;
    const int64_t num_v_heads  = hparams.ssm_dt_rank;
    const int64_t head_v_dim   = hparams.ssm_d_state;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);
    GGML_ASSERT(head_v_dim * num_v_heads == d_inner);

    auto qkvz = build_qkvz(cur, il);
    ggml_tensor * qkv_mixed = qkvz.first;
    ggml_tensor * z         = qkvz.second;

    ggml_tensor * beta    = nullptr;
    ggml_tensor * alpha   = nullptr;
    ggml_tensor * beta_mm = nullptr;
    ggml_tensor * alpha_mm = nullptr;
    if (model.layers[il].ssm_beta_alpha_cat) {
        // beta and alpha read the same input: one matmul, then the beta rows and the alpha rows
        ggml_tensor * ba = build_lora_mm(model.layers[il].ssm_beta_alpha_cat, cur);
        cb(ba, "beta_alpha", il);

        beta  = ggml_view_4d(ctx0, ba, 1, num_v_heads, n_seq_tokens, n_seqs,
                ggml_element_size(ba), ba->nb[1], ba->nb[1] * n_seq_tokens, 0);
        alpha = ggml_view_3d(ctx0, ba, num_v_heads, n_seq_tokens, n_seqs,
                ba->nb[1], ba->nb[1] * n_seq_tokens, ggml_row_size(ba->type, num_v_heads));
    } else {
        beta_mm = build_lora_mm(model.layers[il].ssm_beta, cur, model.layers[il].ssm_beta_s);
        beta = ggml_reshape_4d(ctx0, beta_mm, 1, num_v_heads, n_seq_tokens, n_seqs);

        alpha_mm = build_lora_mm(model.layers[il].ssm_alpha, cur, model.layers[il].ssm_alpha_s);
        alpha = ggml_reshape_3d(ctx0, alpha_mm, num_v_heads, n_seq_tokens, n_seqs);

        // Emit beta_mm and alpha_mm before gate/beta elementwise prep so HTP can fuse
        // (beta_mm, alpha_mm) -> MUL_MAT_NX and (ADD+SOFTPLUS+MUL, SIGMOID) -> GDN_GATE_BETA.
        ggml_build_forward_expand(gf, beta_mm);
        ggml_build_forward_expand(gf, alpha_mm);
    }
    cb(beta, "beta", il);
    cb(alpha, "alpha", il);

    ggml_tensor * alpha_biased   = ggml_add(ctx0, alpha, model.layers[il].ssm_dt);
    ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
    cb(alpha_softplus, "a_softplus", il);

    ggml_tensor * gate = ggml_mul(ctx0, alpha_softplus, model.layers[il].ssm_a);  // -A_log.exp() * softplus
    cb(gate, "gate", il);

    gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs);

    beta = ggml_sigmoid(ctx0, beta);
    cb(beta, "beta_sigmoid", il);

    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
    ggml_tensor * ssm_states_all  = mctx_cur->get_s_l(il);

    ggml_tensor * conv_kernel      = model.layers[il].ssm_conv1d;
    const int64_t conv_kernel_size = conv_kernel->ne[0];

    // the channels must match how load_arch_tensors sizes wqkv, not ssm_d_inner
    const int64_t conv_channels    = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;

    std::vector<ggml_tensor *> deferred_conv_cpys;
    ggml_tensor * conv_output_proper = nullptr;
    if (ubatch.n_tree_nodes > 0 && n_seqs == 1 && n_seq_tokens == (int64_t) ubatch.n_tree_nodes) {
        const int64_t state_cols = conv_kernel_size - 1;
        const int64_t row_total  = conv_states_all->ne[0];
        auto it = rs_rows.find(conv_states_all);
        if (it == rs_rows.end()) {
            it = rs_rows.emplace(conv_states_all, build_rs(inp, conv_states_all, row_total, n_seqs)).first;
        }
        conv_output_proper = build_conv_tree_and_snaps(inp, conv_states_all, qkv_mixed, conv_kernel,
                state_cols, /*dilation=*/ 1, conv_channels, il, &deferred_conv_cpys, it->second);
    } else {
        ggml_tensor * conv_input = build_conv_state_at(inp, conv_states_all, qkv_mixed,
                conv_kernel_size - 1, conv_channels, il, &deferred_conv_cpys);
        conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
    }
    cb(conv_output_proper, "conv_output_raw", il);

    ggml_tensor * conv_output_silu = ggml_silu_inplace(ctx0, conv_output_proper);
    cb(conv_output_silu, "conv_output_silu", il);

    if (!deferred_conv_cpys.empty()) {
        ggml_build_forward_expand(gf, conv_output_silu);
        for (ggml_tensor * cpy : deferred_conv_cpys) {
            ggml_build_forward_expand(gf, cpy);
        }
    }

    ggml_tensor * state = nullptr;
    if (mctx_cur->is_deferred_gdn_commit()) {
        // Single-slot deferred-commit GDN: ssm_states_all holds only row 0 (up-to-date live
        // FP32 state, flushed before this graph), while conv states still use rs_idx > 0.
        // Zero row 0 if starting a fresh sequence (rs_z >= 0), then view row 0 directly.
        const int32_t rs_zero = mctx_cur->get_rs_z();
        ggml_tensor * states_2d = ggml_reshape_2d(ctx0, ssm_states_all, hparams.n_embd_s(), ssm_states_all->ne[1]);
        ggml_tensor * state_zero = ggml_view_1d(ctx0, states_2d,
                hparams.n_embd_s() * (rs_zero >= 0),
                rs_zero * states_2d->nb[1] * (rs_zero >= 0));
        ggml_build_forward_expand(gf, ggml_scale_inplace(ctx0, state_zero, 0));
        state = ggml_reshape_4d(ctx0, states_2d, head_v_dim, head_v_dim, num_v_heads, n_seqs);
    } else {
        state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);
        state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
    }
    cb(state, "state_predelta", il);

    ggml_tensor * conv_qkv_mix = conv_output_silu;

    int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, conv_channels);

    // Extract the convolved Q, K, V from conv_output
    ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            0);

    ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            head_k_dim * num_k_heads * ggml_element_size(conv_qkv_mix));

    ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_v_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            ggml_row_size(conv_qkv_mix->type, 2 * head_k_dim * num_k_heads));

    cb(q_conv, "q_conv", il);
    cb(k_conv, "k_conv", il);
    cb(v_conv, "v_conv", il);

    ggml_tensor * k_raw = k_conv;
    const float eps_norm = hparams.f_norm_rms_eps;

    q_conv = ggml_l2_norm(ctx0, q_conv, eps_norm);
    k_conv = ggml_l2_norm(ctx0, k_conv, eps_norm);

    // repeat to match shapes when head keys != value keys; unneeded with the fused GDN
    if (num_k_heads != num_v_heads && (!cparams.fused_gdn_ar || !cparams.fused_gdn_ch)) {
        GGML_ASSERT(num_v_heads % num_k_heads == 0);
        q_conv = ggml_repeat_4d(ctx0, q_conv, head_k_dim, num_v_heads, n_seq_tokens, n_seqs);
        k_conv = ggml_repeat_4d(ctx0, k_conv, head_k_dim, num_v_heads, n_seq_tokens, n_seqs);
    }

    cb(q_conv, "q_conv_predelta", il);
    cb(k_conv, "k_conv_predelta", il);
    cb(v_conv, "v_conv_predelta", il);

    ggml_tensor * output = build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il, k_raw);

    ggml_tensor * z_2d = ggml_reshape_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs);

    // gated normalization, as self.norm(core_attn_out, z) in the reference
    ggml_tensor * attn_out_norm = build_norm_gated(output, model.layers[il].ssm_norm, z_2d, il);

    ggml_tensor * final_output = ggml_reshape_3d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens, n_seqs);
    cb(final_output, "final_output", il);

    cur = build_lora_mm(model.layers[il].ssm_out, final_output, model.layers[il].ssm_out_s);
    cb(cur, "linear_attn_out", il);

    cur = ggml_reshape_2d(ctx0, cur, n_embd, n_seq_tokens * n_seqs);

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_ffn(ggml_tensor * cur, const int il, ggml_tensor * router_logits) {
    GGML_ASSERT(model.layers[il].ffn_gate_inp != nullptr);

    const bool use_dec_window = use_moe_decode_window(cur);
    const auto views = moe_routed_views(model, il, use_dec_window);
    ggml_tensor * p_up   = views.up;
    ggml_tensor * p_gate = views.gate;
    ggml_tensor * p_down = views.down;
    ggml_tensor * p_gu   = views.gate_up;

    // Schedule shared expert before build_moe_ffn so its compute overlaps with
    // Layer L MoE prefill prefetch AND its gate+add sits right after ffn_moe_out
    // for HTP WSUM_SHEXP fusion (eliminates ffn_moe_out DDR round-trip).
    ggml_tensor * ffn_shexp   = nullptr;
    ggml_tensor * shared_gate = nullptr;
    if (model.layers[il].ffn_up_shexp != nullptr) {
        ffn_shexp =
            build_ffn(cur,
                model.layers[il].ffn_up_shexp, NULL, model.layers[il].ffn_up_shexp_s,
                model.layers[il].ffn_gate_shexp, NULL, model.layers[il].ffn_gate_shexp_s,
                model.layers[il].ffn_down_shexp, NULL, model.layers[il].ffn_down_shexp_s,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "ffn_shexp", il);

        // shared expert has its own sigmoided gate (ffn_gate_inp_shexp, one value per token)
        shared_gate = build_lora_mm(model.layers[il].ffn_gate_inp_shexp, cur);
        cb(shared_gate, "shared_expert_gate", il);

        shared_gate = ggml_sigmoid(ctx0, shared_gate);
        cb(shared_gate, "shared_expert_gate_sigmoid", il);

        ggml_build_forward_expand(gf, ffn_shexp);
        ggml_build_forward_expand(gf, shared_gate);
    }

    ggml_tensor * moe_out =
        build_moe_ffn(cur,
            model.layers[il].ffn_gate_inp,
            p_up,
            p_gate,
            p_down,
            nullptr,
            n_expert, n_expert_used,
            LLM_FFN_SILU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
            router_logits, p_gu,
            model.layers[il].ffn_up_exps_s,
            model.layers[il].ffn_gate_exps_s,
            model.layers[il].ffn_down_exps_s);
    cb(moe_out, "ffn_moe_out", il);

    // shared experts, as in the Qwen3Next reference
    if (ffn_shexp != nullptr) {
        ffn_shexp = ggml_mul(ctx0, ffn_shexp, shared_gate);
        cb(ffn_shexp, "ffn_shexp_gated", il);

        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);
    } else {
        cur = moe_out;
    }

    return cur;
}

#if defined(__linux__)
// Prefetch PLE rows via MADV_WILLNEED before ggml_get_rows touches them.
// Same rows, same bytes, same values; only moves the I/O earlier and raises QD.
static void ple_prefetch_rows(
        const ggml_tensor * table,
        const std::vector<int32_t> & idx,
        q4_ple_madvise_pool * pool = nullptr,
        bool async_prefill = false,
        bool enabled = true) {
    if (!enabled || table == nullptr || table->data == nullptr || idx.empty()) {
        return;
    }

    // Counters are only touched on the enabled path.  Logging is intentionally
    // rare: one line on the first call and then every 512 calls.  The old
    // per-call LLAMA_LOG_DEBUG line was removed because it evaluated the
    // format arguments on every decode step even when debug logging was off.
    static uint64_t calls = 0;
    static uint64_t total_rows = 0;
    static uint64_t total_pages = 0;
    static uint64_t total_advice = 0;

    const long page = sysconf(_SC_PAGESIZE);
    if (page <= 0) {
        return;
    }
    // ggml_get_rows steps by nb[1], which may include row padding; use the
    // same stride here so the advice lands on the rows the gather will read.
    const size_t row_bytes  = ggml_row_size(table->type, table->ne[0]);
    const size_t row_stride = table->nb[1] != 0 ? table->nb[1] : row_bytes;
    const size_t table_bytes = ggml_nbytes(table);
    if (row_bytes == 0 || row_stride == 0 || table_bytes == 0) {
        return;
    }

    if (idx.size() > 256) {
        // Prefill path: thousands of scattered rows in the 11.5 GiB mmap'd PLE table.
        // Without parallel prefetch, Layer 1 stalls ~700ms on serial QD=1 page faults.
        // Coalesce unique pages and submit MADV_WILLNEED to the persistent worker pool
        // (async when overlapping Layer 0 DSP execution, or sync when PLE GET_ROWS is
        // hoisted before Layer 0), avoiding per-ubatch std::thread spawn/join churn.
        const size_t cap = std::min<size_t>(idx.size() * 2 + 16, 65536);
        std::vector<uintptr_t> pages(cap);
        std::vector<q4_ple_prefetch_span> spans(cap);
        const q4_ple_prefetch_plan plan = q4_ple_prefetch_compute(
                reinterpret_cast<uintptr_t>(table->data), table_bytes,
                row_bytes, row_stride, idx.data(), idx.size(), (size_t) page,
                pages.data(), pages.size(), spans.data(), spans.size());
        if (plan.n_spans > 0) {
            spans.resize(plan.n_spans);
            int used_threads = 1;
            const bool ran_async = async_prefill && pool != nullptr;
            if (ran_async) {
                used_threads = pool->submit_async(std::move(spans));
            } else if (pool != nullptr) {
                used_threads = pool->run_sync(spans.data(), plan.n_spans);
            } else {
                for (size_t i = 0; i < plan.n_spans; ++i) {
                    (void) madvise(reinterpret_cast<void *>(spans[i].begin), spans[i].bytes, MADV_WILLNEED);
                }
            }
            LLAMA_LOG_INFO("%s: prefill rows=%zu pages=%zu madvise=%zu threads=%d async=%d\n",
                    __func__, idx.size(), plan.n_pages, plan.n_spans, used_threads, ran_async ? 1 : 0);
        }
        return;
    }

    std::array<uintptr_t, 512> pages{};
    std::array<q4_ple_prefetch_span, 512> spans{};
    const q4_ple_prefetch_plan plan = q4_ple_prefetch_compute(
            reinterpret_cast<uintptr_t>(table->data), table_bytes,
            row_bytes, row_stride, idx.data(), idx.size(), (size_t) page,
            pages.data(), pages.size(), spans.data(), spans.size());
    if (plan.n_spans == 0) {
        return;
    }

    if (pool != nullptr && plan.n_spans >= 16) {
        pool->run_sync(spans.data(), plan.n_spans);
    } else {
        for (size_t i = 0; i < plan.n_spans; ++i) {
            (void) madvise(reinterpret_cast<void *>(spans[i].begin), spans[i].bytes, MADV_WILLNEED);
        }
    }

    ++calls;
    total_rows   += idx.size();
    total_pages  += plan.n_pages;
    total_advice += plan.n_spans;
    if (calls == 1 || calls % 512 == 0) {
        LLAMA_LOG_INFO("%s: enabled calls=%" PRIu64 " last rows=%zu pages=%zu madvise=%zu"
                " | totals rows=%" PRIu64 " pages=%" PRIu64 " madvise=%" PRIu64 "\n",
                __func__, calls, idx.size(), plan.n_pages, plan.n_spans,
                total_rows, total_pages, total_advice);
    }
}
#else
static void ple_prefetch_rows(const ggml_tensor *, const std::vector<int32_t> &, q4_ple_madvise_pool * = nullptr, bool = false, bool = true) {}
#endif

// PLE n-gram hash embedding: each token gathers ple_n_heads rows of a shared table.
//   mixed_n = (t[p]*m[0]) ^ ... ^ (t[p-n+1]*m[n-1]);  row = mixed_n % vocab[h] + offset[h]
// The hash runs host-side because ggml has no int64 and no xor. EOS resets the window.

class llm_graph_input_ple : public llm_graph_input_i {
public:
    llama_moe_slot_runtime * slots;
    llm_graph_input_ple(llama_moe_slot_runtime * slots, const llama_model_qwen4exp & pmodel,
                        const llama_kv_cache_context * mctx,
                        bool sync_prefetch = false,
                        bool prefetch_enabled = true) :
        slots(slots), pmodel(pmodel), mctx(mctx), sync_prefetch(sync_prefetch), prefetch_enabled(prefetch_enabled) {}
    virtual ~llm_graph_input_ple() {
        madvise_pool.drain();
    }

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx)->get_attn();
        if (slots != mctx->get_kv()->physical_pool || (slots && slots->physical_engram() != bool(gathered))) return false;
        if (gathered) return gathered->ne[1] == (int64_t) pmodel.hparams.ple_n_heads * params.ubatch.n_tokens;
        return rows->ne[0] == (int64_t) pmodel.hparams.ple_n_heads * params.ubatch.n_tokens;
    }

    ggml_tensor * gathered = nullptr;
    std::vector<float> host_rows;
    ggml_tensor * rows = nullptr;   // I32 [ple_n_heads * n_tokens]

    const llama_model_qwen4exp & pmodel;

    // the predecessor tokens live in the attention KV cells (ext.tok)
    const llama_kv_cache_context * mctx;

    // when PLE GET_ROWS is hoisted before Layer 0 on prefill (> 256 rows),
    // finish parallel MADV_WILLNEED before returning from set_input() so CPU
    // GET_ROWS in Split 0 does not race ahead of async prefetch workers.
    bool sync_prefetch    = false;
    bool prefetch_enabled = true;

    // scratch, reused across set_input() calls
    std::vector<llama_token> prev;
    q4_ple_madvise_pool      madvise_pool;
};

std::vector<int32_t> llama_qwen4_ple_indices(const llama_hparams & hp, const llama_ubatch * ubatch,
        const llama_kv_cache_context * mctx, std::vector<int32_t> & prev) {

    // an image arrives as an embd batch, so ubatch->token is null, but every position still needs a row for ggml_get_rows
    // stand in the image token id that the reference hashes, or EOS if the file has no such key
    // gemma3n and gemma4 do the same with a hardcoded row 0 of per_layer_token_embd.
    const llama_token img_tok = hp.ple_image_token_id != 0
        ? (llama_token) hp.ple_image_token_id
        : (llama_token) hp.ple_eos_token_id;
    auto tok_of = [&](int64_t k) -> llama_token {
        return ubatch->token ? ubatch->token[k] : img_tok;
    };

    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t n_gram   = hp.ple_ngram_size;
    const int64_t n_heads  = hp.ple_n_heads;
    const int64_t per_gram = hp.ple_heads_per_ngram;
    const int64_t eos      = hp.ple_eos_token_id;
    const int64_t n_prev   = n_gram - 1;

    std::vector<int32_t> idx(n_heads * n_tokens);

    GGML_ASSERT(mctx != nullptr);

    for (int64_t i = 0; i < n_tokens; ++i) {
        // the preceding tokens would be ambiguous, see get_prev_tokens()
        GGML_ASSERT(ubatch->n_seq_id[i] == 1 && "PLE n-gram embeddings do not support tokens shared by multiple sequences");
    }

    // predecessors come from the KV cells (ext.tok); apply_ubatch() already stored this ubatch, so its own tokens count too
    mctx->get_prev_tokens(*ubatch, n_prev, prev);

    const bool tree_verify = (ubatch->n_tree_nodes > 0 && (int64_t) ubatch->n_tree_nodes == n_tokens);

    for (int64_t i = 0; i < n_tokens; ++i) {
        // an EOS in the window resets everything at or before it
        // a missing predecessor (before the sequence start, or no cached cell) reads as EOS
        // the EOS of the token itself does not cut its own context, as in the reference
        std::vector<int64_t> ctx(n_gram);
        ctx[0] = tok_of(i);
        bool cut = false;
        for (int64_t s = 1; s < n_gram; ++s) {
            // predecessor s positions back; prev[] is oldest-first, missing entries are LLAMA_TOKEN_NULL
            llama_token t = LLAMA_TOKEN_NULL;
            if (!cut) {
                if (tree_verify) {
                    int32_t cur = (int32_t) i;
                    int64_t rem = s;
                    while (rem > 0 && cur >= 0) {
                        cur = ubatch->tree_parent[cur];
                        --rem;
                    }
                    if (cur >= 0) {
                        t = tok_of(cur);
                    } else {
                        // stepped (rem + 1) positions before root 0 -> read pre-anchor prefix of node 0
                        const int64_t pre_off = n_prev - (rem + 1);
                        t = (pre_off >= 0 && pre_off < n_prev) ? prev[pre_off] : LLAMA_TOKEN_NULL;
                    }
                } else {
                    t = prev[i*n_prev + (n_prev - s)];
                }
            }
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }

        for (int64_t n = 2; n <= n_gram; ++n) {
            uint64_t mixed = (uint64_t) ctx[0] * hp.ple_layer_multipliers[0];
            for (int64_t j = 1; j < n; ++j) {
                mixed ^= (uint64_t) ctx[j] * hp.ple_layer_multipliers[j];
            }
            const int64_t base = (n - 2) * per_gram;
            for (int64_t g = 0; g < per_gram; ++g) {
                const int64_t h_i = base + g;
                idx[i * n_heads + h_i] =
                    (int32_t) (mixed % hp.ple_head_vocab_sizes[h_i] + hp.ple_head_offsets[h_i]);
            }
        }
    }

    return idx;
}

void llm_graph_input_ple::set_input(const llama_ubatch * ubatch) {
    const auto & hp = pmodel.hparams;
    const auto * prepared = slots ? slots->engram_indices() : nullptr;
    std::vector<int32_t> local;
    if (!prepared) {
        local = llama_qwen4_ple_indices(hp, ubatch, mctx, prev);
    }
    const auto & idx = prepared ? *prepared : local;

    // The PLE table is a multi-GiB file mapping: each hash-selected row is a
    // random page and costs a synchronous major fault when GET_ROWS touches it.
    // Start those reads now, before the scheduler reaches the gather, so they
    // overlap the first HTP splits (or complete synchronously when hoisted on
    // prefill).  Same rows, same bytes, same values.
    ple_prefetch_rows(pmodel.per_layer_tok_embd, idx, &madvise_pool, /*async_prefill=*/!sync_prefetch, prefetch_enabled);

    if (gathered) {
        host_rows.resize(idx.size()*hp.ple_head_dim);
        slots->physical_gather(pmodel.per_layer_tok_embd, idx, host_rows.data());
        ggml_backend_tensor_set(gathered, host_rows.data(), 0, host_rows.size()*sizeof(float));
        return;
    }
    ggml_backend_tensor_set(rows, idx.data(), 0, idx.size()*ggml_element_size(rows));
}

// Read a conv history out of its own recurrent row and write the new tail back.
// The shared build_conv_state cannot do this: qwen4exp has two such rows per layer.
ggml_tensor * llama_model_qwen4exp::graph::build_conv_state_at(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        x,
        int64_t              state_cols,
        int64_t              channels,
        int                  il,
        std::vector<ggml_tensor *> * deferred_cpys) {
    const auto * mctx_cur = inp->mctx;

    const auto kv_head = mctx_cur->get_head();

    const int64_t n_seqs    = ubatch.n_seqs;
    const int64_t row_total = conv_states_all->ne[0];

    // the row is exactly this convolution's state, so the gather is reused as a whole
    GGML_ASSERT(state_cols * channels == row_total);

    auto it = rs_rows.find(conv_states_all);
    if (it == rs_rows.end()) {
        it = rs_rows.emplace(conv_states_all, build_rs(inp, conv_states_all, row_total, n_seqs)).first;
    }
    ggml_tensor * rows = it->second;

    ggml_tensor * state = ggml_reshape_3d(ctx0, rows, state_cols, channels, n_seqs);
    cb(state, "conv_state_at", il);

    ggml_tensor * conv_input = ggml_concat(ctx0, state, ggml_transpose(ctx0, x), 0);

    // keep the last state_cols columns for the next ubatch
    const size_t row_size = ggml_row_size(conv_states_all->type, row_total);

    // A prefill graph (T > K) writes only the current state (slot 0), exactly
    // like RS=0, so its graph and numerical path are unchanged.  Rollback
    // snapshots are produced only by verify-sized graphs (T <= K), which is
    // where the server consumes them.  llama_memory_recurrent marks the slot
    // as non-rollbackable after a prefill graph.
    const int64_t K         = q4_rs_ring::slot_count(cparams.n_rs_seq);
    const int64_t n_tokens  = conv_input->ne[0] - state_cols;
    const bool    snapshots = cparams.n_rs_seq > 0 && n_tokens <= K;
    const uint32_t mem_size = mctx_cur->get_size();

    const int64_t n_slots = snapshots ? n_tokens : 1;
    // The same helper serves delta-net conv (r_l) and PLE conv (p_l); keep the
    // readback labels apart so a device log identifies which tensor is wrong.
    // p_l is only allocated for the PLE layer (llama-memory-recurrent.cpp:134).
    const char * dump_kind = (conv_states_all == mctx_cur->get_p_l(il)) ? "conv_ple" : "conv_dn";
    if (deferred_cpys != nullptr && !snapshots && n_tokens >= state_cols && n_tokens >= 16) {
        // Prefill fast path: stage the last state_cols rows from untransposed x [channels, n_tokens]
        // (96 KB instead of striding over 32 MiB conv_input) BEFORE ssm_conv can overwrite x in-place,
        // and defer copying into conv_states_all until AFTER ssm_conv has read the old conv state.
        // This leaves conv_input single-use so HTP fuses CONCAT + SSM_CONV + SILU in one pass.
        ggml_tensor * x_tail = ggml_view_3d(ctx0, x,
                channels, state_cols, n_seqs,
                x->nb[1], x->nb[2],
                (size_t) (n_tokens - state_cols) * x->nb[1]);
        ggml_tensor * tail = ggml_transpose(ctx0, x_tail);
        ggml_tensor * src = ggml_cont(ctx0, tail);
        ggml_build_forward_expand(gf, src);

        const size_t row = (size_t) kv_head * row_size;
        ggml_tensor * dst = ggml_view_2d(ctx0, conv_states_all,
                state_cols * channels, n_seqs,
                conv_states_all->nb[1],
                row);

        deferred_cpys->push_back(ggml_cpy(ctx0, src, dst));
        return conv_input;
    }
    const bool defer_snaps = deferred_cpys != nullptr && snapshots && n_seqs == 1 &&
                             state_cols == 3 && n_tokens >= 2 && n_tokens <= 15 && !q4rsdump::enabled();
    for (int64_t s_slot = 0; s_slot < n_slots; ++s_slot) {
        // slot 0 is the state after all T tokens; slot s is the state after
        // the first T-s new tokens (rollback by s).
        const int64_t s_idx = snapshots ? q4_rs_ring::conv_src_col(n_tokens, s_slot)
                                        : n_tokens;

        ggml_tensor * tail = ggml_view_3d(ctx0, conv_input,
                state_cols, channels, n_seqs,
                conv_input->nb[1], conv_input->nb[2],
                ggml_row_size(conv_input->type, s_idx));

        const size_t row = ((size_t) s_slot * mem_size + kv_head) * row_size;

        ggml_tensor * dst = ggml_view_2d(ctx0, conv_states_all,
                state_cols * channels, n_seqs,
                conv_states_all->nb[1],
                row);

        ggml_tensor * src = ggml_cont(ctx0, tail);
        ggml_tensor * cpy = ggml_cpy(ctx0, src, dst);
        if (defer_snaps) {
            deferred_cpys->push_back(cpy);
        } else {
            ggml_build_forward_expand(gf, cpy);
        }

        if (s_slot > 0) {
            q4rsdump::add_plane(dump_kind, dst, src, il, (int32_t) s_slot,
                    state_cols * channels * n_seqs, s_idx);
        }
    }

    return conv_input;
}

ggml_tensor * llama_model_qwen4exp::graph::build_ple_embd(
        const llama_memory_hybrid_idx_context * mctx_hyb,
        int il,
        bool sync_prefetch) {
    const int64_t n_heads = hparams.ple_n_heads;

    // the attention cells see every ubatch regardless of the layer types
    auto * window = mctx_hyb->get_attn()->get_kv()->physical_pool;
    auto ple_inp = std::make_unique<llm_graph_input_ple>(window,
            static_cast<const llama_model_qwen4exp &>(model), mctx_hyb->get_attn(),
            sync_prefetch, mcfg.qwen4_ple_prefetch);

    if (window && window->physical_engram()) {
        auto * values = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.ple_head_dim, n_heads*n_tokens);
        ggml_set_input(values);
        ple_inp->gathered = values;
        res->add_input(std::move(ple_inp));
        auto * emb = ggml_reshape_2d(ctx0, values, hparams.ple_head_dim*n_heads, n_tokens);
        cb(emb, "ple_embd", il);
        return emb;
    }
    ple_inp->rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_heads * n_tokens);
    ggml_set_input(ple_inp->rows);
    ggml_tensor * rows = ple_inp->rows;
    res->add_input(std::move(ple_inp));

    // gather then flatten the heads: get_rows lays the head dimension out slowest, as the reference does
    ggml_tensor * emb = ggml_get_rows(ctx0, model.per_layer_tok_embd, rows);
    emb = ggml_reshape_2d(ctx0, emb, hparams.ple_head_dim * n_heads, n_tokens);
    cb(emb, "ple_embd", il);
    return emb;
}

ggml_tensor * llama_model_qwen4exp::graph::build_ple(
        llm_graph_input_rs * inp,
        const llama_memory_hybrid_idx_context * mctx_hyb,
        ggml_tensor *        hidden,
        int                  il,
        ggml_tensor *        precomputed_emb) {
    const int64_t hc      = hparams.dsv4_hc_mult;
    const int64_t hc_dim  = hc * n_embd;

    ggml_tensor * emb = precomputed_emb != nullptr
        ? precomputed_emb
        : build_ple_embd(mctx_hyb, il, /* sync_prefetch = */ false);

    ggml_tensor * key   = build_lora_mm(model.layers[il].ple_key,   emb);
    ggml_tensor * value = build_lora_mm(model.layers[il].ple_value, emb);

    // both norms group over one hc stream, with a weight over the whole hc*n_embd layout.
    // Keep the [n_embd, hc, n_tokens] shape through ggml_mul with a [n_embd, hc, 1] weight view
    // (bit-exact element mapping) so HTP fuses RMS_NORM_MUL and DSV4_HC_POST_IDENTITY_RMS_MUL.
    auto grouped_norm = [&](ggml_tensor * x, ggml_tensor * w) {
        ggml_tensor * t  = ggml_reshape_3d(ctx0, x, n_embd, hc, n_tokens);
        t = ggml_rms_norm(ctx0, t, hparams.f_norm_rms_eps);
        ggml_tensor * w3 = ggml_reshape_3d(ctx0, w, n_embd, hc, 1);
        return ggml_mul(ctx0, t, w3);
    };

    key = grouped_norm(key, model.layers[il].ple_norm_key);
    ggml_tensor * query = grouped_norm(hidden, model.layers[il].ple_norm_query);

    // per-stream dot product, then a signed square root before the sigmoid
    ggml_tensor * s = ggml_sum_rows(ctx0, ggml_mul(ctx0, key, query));
    s = ggml_scale(ctx0, s, 1.0f / sqrtf((float) n_embd));

    ggml_tensor * mag  = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, s), 1e-6f, INFINITY));
    ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_mul(ctx0, ggml_sgn(ctx0, s), mag));
    cb(gate, "ple_gate", il);

    // [n_embd, 1, T] value broadcast across the hc streams, scaled by the gate
    ggml_tensor * v3 = ggml_reshape_3d(ctx0, value, n_embd, 1, n_tokens);
    v3 = ggml_repeat_4d(ctx0, v3, n_embd, hc, n_tokens, 1);

    ggml_tensor * gated = ggml_mul(ctx0, v3, gate);
    cb(gated, "ple_gated_value", il);

    ggml_tensor * normalized = grouped_norm(
            ggml_reshape_2d(ctx0, gated, hc_dim, n_tokens),
            model.layers[il].ple_norm_conv);
    normalized = ggml_reshape_2d(ctx0, normalized, hc_dim, n_tokens);

    // depthwise causal conv, dilated by the n-gram size, as a sum of shifted copies
    // ggml_conv_1d_dw is documented as unreliable:
    //   out[c, t] = sum_k w[k, c] * x[c, t - (K-1-k)*dilation]
    // The history of the earlier ubatches is prepended, so a chunked prefill matches a single-shot one.
    const int64_t kern = hparams.ple_conv_kernel;
    const int64_t dil  = hparams.ple_ngram_size;
    const int64_t hist = (kern - 1) * dil;

    // the conv history is per sequence, so the input carries the sequence axis too
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    ggml_tensor * conv_out = nullptr;
    std::vector<ggml_tensor *> deferred_ple_cpys;
    if (ubatch.n_tree_nodes > 0 && n_seqs == 1 && n_seq_tokens == (int64_t) ubatch.n_tree_nodes) {
        ggml_tensor * p_states_all = inp->mctx->get_p_l(il);
        const int64_t row_total    = p_states_all->ne[0];
        auto it = rs_rows.find(p_states_all);
        if (it == rs_rows.end()) {
            it = rs_rows.emplace(p_states_all, build_rs(inp, p_states_all, row_total, n_seqs)).first;
        }
        conv_out = build_conv_tree_and_snaps(inp, p_states_all,
                ggml_reshape_3d(ctx0, normalized, hc_dim, n_seq_tokens, n_seqs),
                model.layers[il].ple_conv1d, hist, dil, hc_dim, il, &deferred_ple_cpys, it->second);
    } else {
        // [hist + n_seq_tokens, hc_dim, n_seqs], tokens on ne[0]
        ggml_tensor * padded = build_conv_state_at(inp, inp->mctx->get_p_l(il),
                ggml_reshape_3d(ctx0, normalized, hc_dim, n_seq_tokens, n_seqs),
                hist, hc_dim, il);

        for (int64_t k = 0; k < kern; ++k) {
            // tap k reads (kern-1-k)*dilation positions back
            const int64_t start = hist - (kern - 1 - k) * dil;

            ggml_tensor * shifted = ggml_cont(ctx0,
                    ggml_transpose(ctx0,
                            ggml_view_3d(ctx0, padded, n_seq_tokens, hc_dim, n_seqs,
                                    padded->nb[1], padded->nb[2],
                                    ggml_row_size(padded->type, start))));

            // column k of the [kern, hc_dim] kernel is one weight per channel
            ggml_tensor * wk = ggml_cont(ctx0,
                    ggml_view_2d(ctx0, model.layers[il].ple_conv1d, 1, hc_dim,
                            model.layers[il].ple_conv1d->nb[1],
                            k * model.layers[il].ple_conv1d->nb[0]));
            // this kernel keeps the file type, so cast it before it multiplies an f32 activation
            wk = ggml_reshape_1d(ctx0, wk, hc_dim);
            if (wk->type != GGML_TYPE_F32) {
                wk = ggml_cast(ctx0, wk, GGML_TYPE_F32);
            }

            ggml_tensor * term = ggml_mul(ctx0, shifted, wk);
            conv_out = conv_out ? ggml_add(ctx0, conv_out, term) : term;
        }
    }

    conv_out = ggml_silu(ctx0, conv_out);
    if (!deferred_ple_cpys.empty()) {
        ggml_build_forward_expand(gf, conv_out);
        for (ggml_tensor * cpy : deferred_ple_cpys) {
            ggml_build_forward_expand(gf, cpy);
        }
    }
    conv_out = ggml_reshape_3d(ctx0, conv_out, n_embd, hc, n_tokens);
    cb(conv_out, "ple_conv_out", il);

    return ggml_add(ctx0, hidden, ggml_add(ctx0, gated, conv_out));
}
