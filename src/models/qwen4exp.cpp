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
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <condition_variable>
#include <mutex>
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

// Check whether single-sequence causal QSA can use compact delta-scattered masks
// (O(n_kv + n_tps^2) inputs instead of monolithic O(n_kv * n_tps) F16 kq_mask and F32 bias)
// so dynamic compute scratch stays <= 320 MiB through 1M context without shrinking MoE ubatch.
static bool qsa_can_use_compact_mask(
        const llama_memory_hybrid_idx_context * mctx_hyb,
        const llama_ubatch &                    ubatch,
        int64_t                                 n_kv,
        int64_t                                 r,
        int64_t                                 n_stream,
        bool                                    blk_bias,
        bool                                    tree_dirty,
        bool                                    has_swa) {
    if (!blk_bias || tree_dirty || has_swa || n_stream != 1 || r <= 0 || n_kv <= 0) {
        return false;
    }
    const int64_t n_tps = (int64_t) ubatch.n_tokens / n_stream;
    // Keep <= 32K @ u1024 and <= 1M @ u1..u16 on the zero-overhead standard path,
    // while switching > 32M pairs (or >= 32M pairs above 256K, e.g. 1M @ u32) to
    // compact delta-scattered masks so monolithic kq_mask + bias never blow scratch.
    const int64_t compact_pair_threshold = 32LL * 1024LL * 1024LL;
    if (n_tps <= 16 ||
        (n_kv * n_tps < compact_pair_threshold) ||
        (n_kv * n_tps == compact_pair_threshold && n_kv <= 262144)) {
        return false;
    }
    if (ubatch.n_seqs_unq != 1 || ubatch.pos == nullptr || ubatch.seq_id == nullptr || ubatch.n_seq_id == nullptr) {
        return false;
    }
    if (ubatch.n_seq_id[0] != 1 || ubatch.seq_id[0] == nullptr) {
        return false;
    }
    const llama_seq_id seq0 = ubatch.seq_id[0][0];
    if (ubatch.equal_seqs()) {
        if (ubatch.n_seqs != 1) {
            return false;
        }
    } else {
        for (int64_t i = 0; i < n_tps; ++i) {
            if (ubatch.n_seq_id[i] != 1 || ubatch.seq_id[i] == nullptr || ubatch.seq_id[i][0] != seq0) {
                return false;
            }
        }
    }

    llama_pos p_min = ubatch.pos[0];
    llama_pos p_max = ubatch.pos[0];
    for (int64_t i = 1; i < n_tps; ++i) {
        if (ubatch.pos[i] < p_min) p_min = ubatch.pos[i];
        if (ubatch.pos[i] > p_max) p_max = ubatch.pos[i];
    }
    if (p_min < 0 || (int64_t) p_max - (int64_t) p_min >= n_tps) {
        return false;
    }

    const auto * attn_ctx = mctx_hyb ? mctx_hyb->get_attn() : nullptr;
    const auto * idx_ctx  = mctx_hyb ? mctx_hyb->get_idx()  : nullptr;
    if (!attn_ctx || !idx_ctx || !attn_ctx->get_kv() || !idx_ctx->get_kv()) {
        return false;
    }

    const auto & attn_cells = attn_ctx->get_kv()->get_cells(seq0);
    const int64_t n_check = std::min<int64_t>(n_kv, (int64_t) attn_cells.size());
    int64_t u_cnt = 0;
    for (int64_t j = 0; j < n_check; ++j) {
        if (!attn_cells.is_empty(j) && attn_cells.seq_has(j, seq0)) {
            const llama_pos p = attn_cells.pos_get(j);
            if (p >= p_min && p <= p_max) {
                ++u_cnt;
                if (u_cnt > n_tps) {
                    return false;
                }
            }
        }
    }

    const int64_t b_min = ((int64_t) p_min + 1) / r;
    const int64_t b_max = ((int64_t) p_max + 1) / r;
    const int64_t m_blk = (n_tps + r - 1) / r + 1;
    if (b_max - b_min > m_blk) {
        return false;
    }

    return true;
}

// Block-level QSA top-k selects k_blk = ceil(width / r) + 1 blocks directly on [n_blocks, s_len]
// (4x smaller than [n_kv, s_len]), sorts those k_blk block IDs descending, expands them through
// blk_cells [r, n_blocks], and picks exact `width` cells via pick_idx — 100% lossless across all
// t_rem in [0, r-1] whenever all cells in [0, n_kv) belong to seq0 with unique synced attn/idx
// positions, at least k_blk complete blocks precede b_min, and each query's partial tail block
// has no missing slots.
static bool qsa_can_use_block_topk(
        const llama_memory_hybrid_idx_context * mctx_hyb,
        const llama_ubatch &                    ubatch,
        int64_t                                 n_kv,
        int64_t                                 r,
        int64_t                                 width,
        int64_t                                 n_stream,
        bool                                    blk_bias,
        bool                                    tree_dirty,
        bool                                    has_swa,
        bool                                    block_topk_enabled) {
    if (!block_topk_enabled) {
        return false;
    }
    if (!blk_bias || tree_dirty || has_swa || n_stream != 1 || r <= 1 || r > 8 || n_kv <= 0 || width <= 0) {
        return false;
    }
    const int64_t n_blocks = (n_kv + r - 1) / r;
    const int64_t k_blk    = (width + r - 1) / r + 1;
    if (n_blocks < k_blk) {
        return false;
    }

    const int64_t n_tps = (int64_t) ubatch.n_tokens / n_stream;
    if (n_tps <= 0 || ubatch.n_seqs_unq != 1 ||
        ubatch.pos == nullptr || ubatch.seq_id == nullptr || ubatch.n_seq_id == nullptr ||
        ubatch.n_seq_id[0] != 1 || ubatch.seq_id[0] == nullptr) {
        return false;
    }
    const llama_seq_id seq0 = ubatch.seq_id[0][0];
    if (ubatch.equal_seqs()) {
        if (ubatch.n_seqs != 1) {
            return false;
        }
    } else {
        for (int64_t i = 0; i < n_tps; ++i) {
            if (ubatch.n_seq_id[i] != 1 || ubatch.seq_id[i] == nullptr || ubatch.seq_id[i][0] != seq0) {
                return false;
            }
        }
    }

    const bool is_pos_2d = ubatch.is_pos_2d();
    llama_pos p_min = ubatch.pos[0];
    for (int64_t i = 0; i < n_tps; ++i) {
        const llama_pos p1 = ubatch.pos[i];
        if (p1 < 0) {
            return false;
        }
        if (is_pos_2d) {
            // Pure-text M-RoPE (n_pos == 4) broadcasts pos[i] across (t, y, x) sections.
            // True 2D image/video tokens have divergent y/x coordinates and require the full 2D kq_mask.
            const llama_pos p1_y = ubatch.pos[i + n_tps];
            const llama_pos p1_x = ubatch.pos[i + 2 * n_tps];
            if (p1_y != p1 || p1_x != p1) {
                return false;
            }
        }
        if (p1 < p_min) {
            p_min = p1;
        }
    }
    const int64_t b_min = ((int64_t) p_min + 1) / r;
    if (b_min < k_blk) {
        return false;
    }

    const auto * attn_ctx = mctx_hyb ? mctx_hyb->get_attn() : nullptr;
    const auto * idx_ctx  = mctx_hyb ? mctx_hyb->get_idx()  : nullptr;
    if (!attn_ctx || !idx_ctx || !attn_ctx->get_kv() || !idx_ctx->get_kv()) {
        return false;
    }

    const auto & attn_cells = attn_ctx->get_kv()->get_cells(seq0);
    const auto & idx_cells  = idx_ctx->get_kv()->get_cells(seq0);
    if ((int64_t) attn_cells.size() < n_kv || (int64_t) idx_cells.size() < n_kv) {
        return false;
    }

    const uint8_t full_mask = (uint8_t) ((1u << r) - 1u);
    // Fast-path: blocks [0, prefix_blks) are already verified dense-identity across both
    // attn_cells and idx_cells for seq0 (pos_attn(j) == pos_idx(j) == j, !empty, sole seq0),
    // so steady-state decode only scans the trailing O(ubatch) cells in [prefix_cells, used_p1).
    const int64_t prefix_blks  = std::min<int64_t>(
            n_blocks, mctx_hyb->get_qsa_identity_prefix_blks(seq0, (uint32_t) r, n_kv));
    const int64_t prefix_cells = prefix_blks * r;
    const int64_t tail_blocks  = n_blocks - prefix_blks;
    const int64_t used_p1      = std::min<int64_t>(
            n_kv, (int64_t) std::max(attn_cells.used_max_p1(), idx_cells.used_max_p1()));

    auto & tail_slot_mask = mctx_hyb->scratch_qsa_topk_slot_mask();
    tail_slot_mask.assign((size_t) tail_blocks, 0u);
    for (int64_t j = prefix_cells; j < used_p1; ++j) {
        const bool a_empty = attn_cells.is_empty(j);
        const bool i_empty = idx_cells.is_empty(j);
        if (a_empty != i_empty) {
            return false;
        }
        if (a_empty) {
            continue;
        }
        if (!attn_cells.seq_has(j, seq0)) {
            return false;
        }
        const llama_pos pa = attn_cells.pos_get(j);
        const llama_pos pi = idx_cells.pos_get(j);
        if (pa != pi || pa < 0) {
            return false;
        }
        const int64_t b = (int64_t) pa / r;
        if (b < prefix_blks || b >= n_blocks) {
            // b < prefix_blks collides with an already-full identity prefix block.
            return false;
        }
        const size_t  tb  = (size_t) (b - prefix_blks);
        const uint8_t bit = (uint8_t) (1u << ((int64_t) pa % r));
        if (tail_slot_mask[tb] & bit) {
            return false;
        }
        if (is_pos_2d && pa >= p_min && attn_cells.ext_get((uint32_t) j).is_2d_gt(pa, pa)) {
            return false;
        }
        tail_slot_mask[tb] |= bit;
    }

    const int64_t b_min_clamped = std::min<int64_t>(b_min, n_blocks);
    int64_t n_complete_before_bmin = std::min<int64_t>(b_min_clamped, prefix_blks);
    for (int64_t b = prefix_blks; b < b_min_clamped; ++b) {
        if (tail_slot_mask[(size_t) (b - prefix_blks)] == full_mask) {
            ++n_complete_before_bmin;
        }
    }
    if (n_complete_before_bmin < k_blk) {
        return false;
    }

    for (int64_t i = 0; i < n_tps; ++i) {
        const int64_t p1     = (int64_t) ubatch.pos[i];
        if (is_pos_2d && p1 < prefix_cells &&
            !attn_cells.is_empty((uint32_t) p1) &&
            attn_cells.ext_get((uint32_t) p1).is_2d_gt((llama_pos) p1, (llama_pos) p1)) {
            return false;
        }
        const int64_t b_tail = (p1 + 1) / r;
        const int64_t t_rem  = (p1 + 1) % r;
        if (t_rem > 0) {
            if (b_tail >= n_blocks) {
                return false;
            }
            if (b_tail >= prefix_blks) {
                const uint8_t need_mask = (uint8_t) ((1u << t_rem) - 1u);
                if ((tail_slot_mask[(size_t) (b_tail - prefix_blks)] & need_mask) != need_mask) {
                    return false;
                }
            }
        }
    }

    return true;
}

// QSA attends to a budget of whole blocks of compress_ratio tokens, plus the incomplete tail
// one mean-pooled indexer key scores each block; set_input resolves the cache layout
class llama_model_qwen4exp::llm_graph_input_qsa : public llm_graph_input_i {
public:
    llm_graph_input_qsa(
            const llama_memory_hybrid_idx_context * mctx,
            uint32_t ratio,
            bool     blk_bias,
            int64_t  dense_limit   = 0,
            bool     compact_mask  = false,
            bool     has_swa       = false,
            bool     use_blk_cache = false,
            int64_t  upd_n_blocks  = 0,
            bool     block_topk    = false,
            int64_t  n_kv_in       = 0,
            int64_t  width_in      = 0) :
        mctx(mctx), ratio(ratio), blk_bias(blk_bias), dense_limit(dense_limit),
        compact_mask(compact_mask), has_swa(has_swa),
        use_blk_cache(use_blk_cache), upd_n_blocks(upd_n_blocks),
        block_topk(block_topk), n_kv_val(n_kv_in), width_val(width_in) {}
    virtual ~llm_graph_input_qsa() = default;

    void set_input(const llama_ubatch * ubatch) override {
        mctx->get_idx()->set_input_k_idxs(k_idxs, ubatch);
        if (dense_limit > 0) {
            return;
        }
        if (block_topk) {
            GGML_ASSERT(blk_cells != nullptr && ggml_backend_buffer_is_host(blk_cells->buffer));
            GGML_ASSERT(pick_idx  != nullptr && ggml_backend_buffer_is_host(pick_idx->buffer));
            if (zero_f32 != nullptr && zero_f32->buffer != nullptr) {
                GGML_ASSERT(ggml_backend_buffer_is_host(zero_f32->buffer));
                *(float *) zero_f32->data = 0.0f;
            }

            const int64_t n_kv     = n_kv_val;
            const int64_t r        = (int64_t) ratio;
            const int64_t n_blocks = (n_kv + r - 1) / r;
            const int64_t n_tps    = (int64_t) ubatch->n_tokens;
            const int64_t width    = width_val;
            const llama_seq_id seq0 = ubatch->seq_id[0][0];

            int32_t * dst_blk_cells = (int32_t *) blk_cells->data;
            int32_t * dst_blk_pos   = blk_pos != nullptr ? (int32_t *) blk_pos->data : nullptr;
            int32_t * dst_pick_idx  = (int32_t *) pick_idx->data;

            if (dst_blk_pos != nullptr) {
                for (int64_t sec = 0; sec < 4; ++sec) {
                    for (int64_t b = 0; b < n_blocks; ++b) {
                        dst_blk_pos[sec * n_blocks + b] = (int32_t) (b * r);
                    }
                }
            }

            const auto & idx_cells = mctx->get_idx()->get_kv()->get_cells(seq0);
            const int64_t idx_used_p1 = std::min<int64_t>(n_kv, (int64_t) idx_cells.used_max_p1());
            int64_t prefix_blks = std::min<int64_t>(
                    n_blocks, mctx->get_qsa_identity_prefix_blks(seq0, ratio, n_kv));
            auto & tail_filled = mctx->scratch_qsa_input_filled();

            bool oor = false;
            bool need_full_scan = (prefix_blks == 0);
            if (!need_full_scan) {
                const int64_t prefix_cells = prefix_blks * r;
                std::memcpy(dst_blk_cells, mctx->get_qsa_identity_iota((uint32_t) prefix_cells),
                        (size_t) prefix_cells * sizeof(int32_t));
                if (r * n_blocks > prefix_cells) {
                    std::memset(dst_blk_cells + prefix_cells, 0,
                            (size_t) (r * n_blocks - prefix_cells) * sizeof(int32_t));
                }
                tail_filled.assign((size_t) (n_blocks - prefix_blks), 0);
                for (int64_t j = prefix_cells; j < idx_used_p1; ++j) {
                    if (idx_cells.is_empty(j)) {
                        continue;
                    }
                    const llama_pos p = idx_cells.pos_get(j);
                    const int64_t   b = (int64_t) p / r;
                    if (b >= n_blocks) {
                        oor = true;
                        continue;
                    }
                    if (b < prefix_blks) {
                        need_full_scan = true;
                        break;
                    }
                    dst_blk_cells[b * r + ((int64_t) p % r)] = (int32_t) j;
                    tail_filled[(size_t) (b - prefix_blks)]++;
                }
            }
            if (need_full_scan) {
                prefix_blks = 0;
                oor = false;
                tail_filled.assign((size_t) n_blocks, 0);
                std::memset(dst_blk_cells, 0, (size_t) (r * n_blocks) * sizeof(int32_t));
                for (int64_t j = 0; j < idx_used_p1; ++j) {
                    if (idx_cells.is_empty(j)) {
                        continue;
                    }
                    const llama_pos p = idx_cells.pos_get(j);
                    const int64_t   b = (int64_t) p / r;
                    if (b >= n_blocks) {
                        oor = true;
                        continue;
                    }
                    dst_blk_cells[b * r + ((int64_t) p % r)] = (int32_t) j;
                    tail_filled[(size_t) b]++;
                }
            }
            GGML_ASSERT(!oor && "qsa: cell position runs past the cell window");

            auto blk_is_complete = [&](int64_t b) -> bool {
                return b < prefix_blks || tail_filled[(size_t) (b - prefix_blks)] == r;
            };

            if (use_blk_cache && upd_n_blocks > 0) {
                mctx->set_input_qsa_upd(upd_blk_cells, upd_blk_pos, upd_blk_idxs, ratio);
            }

            // Per-query exact pick indices into cand_cells [k_blk * r] (ordered: b_tail first if t_rem > 0).
            for (int64_t i = 0; i < n_tps; ++i) {
                const int64_t t_rem = ((int64_t) ubatch->pos[i] + 1) % r;
                int32_t * prow = dst_pick_idx + i * width;
                if (t_rem == 0) {
                    for (int64_t k = 0; k < width; ++k) {
                        prow[k] = (int32_t) k;
                    }
                } else {
                    const int64_t skip = r - t_rem;
                    for (int64_t k = 0; k < t_rem; ++k) {
                        prow[k] = (int32_t) k;
                    }
                    for (int64_t k = t_rem; k < width; ++k) {
                        prow[k] = (int32_t) (k + skip);
                    }
                }
            }

            if (!compact_mask) {
                GGML_ASSERT(bias != nullptr && ggml_backend_buffer_is_host(bias->buffer));
                float * dst_bias = (float *) bias->data;
                for (int64_t i = 0; i < n_tps; ++i) {
                    const int64_t b_tail = ((int64_t) ubatch->pos[i] + 1) / r;
                    const int64_t t_rem  = ((int64_t) ubatch->pos[i] + 1) % r;
                    float * brow = dst_bias + i * n_blocks;
                    const int64_t b_lim  = std::min<int64_t>(b_tail, n_blocks);
                    const int64_t b_zero = std::min<int64_t>(b_lim, prefix_blks);
                    if (b_zero > 0) {
                        std::memset(brow, 0, (size_t) b_zero * sizeof(float));
                    }
                    for (int64_t b = b_zero; b < b_lim; ++b) {
                        brow[b] = blk_is_complete(b) ? 0.0f : -INFINITY;
                    }
                    if (b_tail < n_blocks) {
                        brow[b_tail] = t_rem > 0 ? 1e9f : -INFINITY;
                        for (int64_t b = b_tail + 1; b < n_blocks; ++b) {
                            brow[b] = -INFINITY;
                        }
                    }
                }
                return;
            }

            // Compact block-level causal bias + resident all-zero mask row for Pass 2.
            GGML_ASSERT(zero_mask_row != nullptr && ggml_backend_buffer_is_host(zero_mask_row->buffer));
            std::memset(zero_mask_row->data, 0, ggml_nbytes(zero_mask_row));

            const int64_t m_blk = u_blk_idxs->ne[0];
            float   * dst_base_blk_bias = (float   *) base_blk_bias->data;
            int32_t * dst_u_blk_idxs    = (int32_t *) u_blk_idxs->data;
            float   * dst_u_blk_vals    = (float   *) u_blk_vals->data;

            llama_pos p_min = ubatch->pos[0];
            llama_pos p_max = ubatch->pos[0];
            for (int64_t i = 1; i < n_tps; ++i) {
                if (ubatch->pos[i] < p_min) p_min = ubatch->pos[i];
                if (ubatch->pos[i] > p_max) p_max = ubatch->pos[i];
            }

            const int64_t b_min      = ((int64_t) p_min + 1) / r;
            const int64_t b_end_excl = std::min<int64_t>(((int64_t) p_max + 1) / r + 1, n_blocks);
            const int64_t b_zero     = std::min<int64_t>({ b_min, prefix_blks, n_blocks });
            if (b_zero > 0) {
                std::memset(dst_base_blk_bias, 0, (size_t) b_zero * sizeof(float));
            }
            for (int64_t b = b_zero; b < n_blocks; ++b) {
                dst_base_blk_bias[b] = (b < b_min && blk_is_complete(b)) ? 0.0f : -INFINITY;
            }

            const int64_t n_delta_blk = std::max<int64_t>(0, b_end_excl - b_min);
            if (n_delta_blk == 0) {
                for (int64_t d = 0; d < m_blk; ++d) {
                    dst_u_blk_idxs[d] = 0;
                }
                const float b0_val = dst_base_blk_bias[0];
                for (int64_t i = 0; i < n_tps; ++i) {
                    float * row = dst_u_blk_vals + i * m_blk;
                    for (int64_t d = 0; d < m_blk; ++d) {
                        row[d] = b0_val;
                    }
                }
            } else {
                GGML_ASSERT(n_delta_blk <= m_blk);
                for (int64_t d = 0; d < m_blk; ++d) {
                    dst_u_blk_idxs[d] = (int32_t) (b_min + std::min<int64_t>(d, n_delta_blk - 1));
                }
                for (int64_t i = 0; i < n_tps; ++i) {
                    const int64_t b_tail = ((int64_t) ubatch->pos[i] + 1) / r;
                    const int64_t t_rem  = ((int64_t) ubatch->pos[i] + 1) % r;
                    float * row = dst_u_blk_vals + i * m_blk;
                    for (int64_t d = 0; d < m_blk; ++d) {
                        const int64_t b = dst_u_blk_idxs[d];
                        if (b < b_tail) {
                            row[d] = blk_is_complete(b) ? 0.0f : -INFINITY;
                        } else if (b == b_tail && t_rem > 0) {
                            row[d] = 1e9f;
                        } else {
                            row[d] = -INFINITY;
                        }
                    }
                }
            }
            return;
        }
        if (!compact_mask) {
            if (zero_f32 != nullptr && zero_f32->buffer != nullptr) {
                GGML_ASSERT(ggml_backend_buffer_is_host(zero_f32->buffer));
                *(float *) zero_f32->data = 0.0f;
            }
            mctx->set_input_qsa(cell_blk, blk_cells, blk_pos, bias, ubatch, ratio, blk_bias,
                    dirty_blk_cells, dirty_blk_pos, dirty_bias);
            if (use_blk_cache && upd_n_blocks > 0) {
                mctx->set_input_qsa_upd(upd_blk_cells, upd_blk_pos, upd_blk_idxs, ratio);
            }
            return;
        }

        // Compact delta-scattered inputs: 100% bit-identical to set_input_qsa + set_input_kq_mask
        // while shrinking persistent mask/bias memory from O(n_kv * n_tps) to O(n_kv + n_tps^2).
        GGML_ASSERT(ggml_backend_buffer_is_host(cell_blk->buffer));
        GGML_ASSERT(ggml_backend_buffer_is_host(base_mask->buffer));
        if (zero_f32 != nullptr && zero_f32->buffer != nullptr) {
            GGML_ASSERT(ggml_backend_buffer_is_host(zero_f32->buffer));
            *(float *) zero_f32->data = 0.0f;
        }

        const int64_t n_kv     = cell_blk->ne[0];
        const int64_t r        = (int64_t) ratio;
        const int64_t n_blocks = (n_kv + r - 1) / r;
        const int64_t n_tps    = (int64_t) ubatch->n_tokens;
        const int64_t m_blk    = u_blk_idxs->ne[0];
        const llama_seq_id seq0 = ubatch->seq_id[0][0];

        int32_t * dst_cell_blk      = (int32_t *) cell_blk->data;
        int32_t * dst_blk_cells     = blk_cells != nullptr ? (int32_t *) blk_cells->data : nullptr;
        int32_t * dst_blk_pos       = blk_pos   != nullptr ? (int32_t *) blk_pos->data   : nullptr;
        float   * dst_base_blk_bias = (float   *) base_blk_bias->data;
        int32_t * dst_u_blk_idxs    = (int32_t *) u_blk_idxs->data;
        float   * dst_u_blk_vals    = (float   *) u_blk_vals->data;
        int32_t * dst_u_mask_idxs   = (int32_t *) u_mask_idxs->data;

        if (dst_blk_pos != nullptr) {
            for (int64_t sec = 0; sec < 4; ++sec) {
                for (int64_t b = 0; b < n_blocks; ++b) {
                    dst_blk_pos[sec * n_blocks + b] = (int32_t) (b * r);
                }
            }
        }

        llama_pos p_min = ubatch->pos[0];
        llama_pos p_max = ubatch->pos[0];
        for (int64_t i = 1; i < n_tps; ++i) {
            if (ubatch->pos[i] < p_min) p_min = ubatch->pos[i];
            if (ubatch->pos[i] > p_max) p_max = ubatch->pos[i];
        }

        // 1. Indexer block mapping + compact block bias (mirrors llama-memory-hybrid-idx.cpp:502-620).
        const auto & idx_cells = mctx->get_idx()->get_kv()->get_cells(seq0);
        std::vector<int32_t> blk_of((size_t) n_kv, -1);
        std::vector<int32_t> filled((size_t) n_blocks, 0);
        if (dst_blk_cells != nullptr) {
            std::fill(dst_blk_cells, dst_blk_cells + r * n_blocks, 0);
        }

        bool oor = false;
        for (int64_t j = 0; j < n_kv; ++j) {
            if (idx_cells.is_empty(j)) {
                continue;
            }
            const llama_pos p = idx_cells.pos_get(j);
            const int64_t   b = (int64_t) p / r;
            if (b >= n_blocks) {
                oor = true;
                continue;
            }
            blk_of[(size_t) j] = (int32_t) b;
            if (dst_blk_cells != nullptr) {
                dst_blk_cells[b * r + ((int64_t) p % r)] = (int32_t) j;
            }
            filled[(size_t) b]++;
        }
        GGML_ASSERT(!oor && "qsa: cell position runs past the cell window");

        for (int64_t j = 0; j < n_kv; ++j) {
            dst_cell_blk[j] = blk_of[(size_t) j] < 0 ? 0 : blk_of[(size_t) j];
        }

        if (use_blk_cache && upd_n_blocks > 0) {
            mctx->set_input_qsa_upd(upd_blk_cells, upd_blk_pos, upd_blk_idxs, ratio);
        }

        const int64_t b_min       = ((int64_t) p_min + 1) / r;
        const int64_t b_max_clamp = std::min<int64_t>(((int64_t) p_max + 1) / r, n_blocks);
        for (int64_t b = 0; b < n_blocks; ++b) {
            dst_base_blk_bias[b] = (b >= b_min) ? 1e9f : (filled[(size_t) b] < r ? -INFINITY : 0.0f);
        }

        const int64_t n_delta_blk = std::max<int64_t>(0, b_max_clamp - b_min);
        if (n_delta_blk == 0) {
            for (int64_t d = 0; d < m_blk; ++d) {
                dst_u_blk_idxs[d] = 0;
            }
            const float b0_val = dst_base_blk_bias[0];
            for (int64_t i = 0; i < n_tps; ++i) {
                float * row = dst_u_blk_vals + i * m_blk;
                for (int64_t d = 0; d < m_blk; ++d) {
                    row[d] = b0_val;
                }
            }
        } else {
            for (int64_t d = 0; d < m_blk; ++d) {
                dst_u_blk_idxs[d] = (int32_t) (b_min + std::min<int64_t>(d, n_delta_blk - 1));
            }
            for (int64_t i = 0; i < n_tps; ++i) {
                const int64_t tail_start = (((int64_t) ubatch->pos[i] + 1) / r) * r;
                float * row = dst_u_blk_vals + i * m_blk;
                for (int64_t d = 0; d < m_blk; ++d) {
                    const int64_t b = dst_u_blk_idxs[d];
                    row[d] = (b * r >= tail_start) ? 1e9f : (filled[(size_t) b] < r ? -INFINITY : 0.0f);
                }
            }
        }

        // 2. Causal attention mask base + per-query unmasked ubatch cells (mirrors set_input_kq_mask_impl).
        const auto & attn_cells = mctx->get_attn()->get_kv()->get_cells(seq0);
        std::vector<int32_t> u_cells;
        u_cells.reserve((size_t) n_tps);
        int32_t first_past_cell = -1;

        if (base_mask->type == GGML_TYPE_F16) {
            ggml_fp16_t * dst_bm = (ggml_fp16_t *) base_mask->data;
            const ggml_fp16_t keep_h = ggml_fp32_to_fp16(0.0f);
            const ggml_fp16_t drop_h = ggml_fp32_to_fp16(-INFINITY);
            for (int64_t j = 0; j < n_kv; ++j) {
                if (!attn_cells.is_empty(j) && attn_cells.seq_has(j, seq0)) {
                    const llama_pos p0 = attn_cells.pos_get(j);
                    if (p0 < p_min) {
                        dst_bm[j] = keep_h;
                        if (first_past_cell < 0) {
                            first_past_cell = (int32_t) j;
                        }
                        continue;
                    }
                    if (p0 <= p_max) {
                        u_cells.push_back((int32_t) j);
                    }
                }
                dst_bm[j] = drop_h;
            }
        } else {
            float * dst_bm = (float *) base_mask->data;
            for (int64_t j = 0; j < n_kv; ++j) {
                if (!attn_cells.is_empty(j) && attn_cells.seq_has(j, seq0)) {
                    const llama_pos p0 = attn_cells.pos_get(j);
                    if (p0 < p_min) {
                        dst_bm[j] = 0.0f;
                        if (first_past_cell < 0) {
                            first_past_cell = (int32_t) j;
                        }
                        continue;
                    }
                    if (p0 <= p_max) {
                        u_cells.push_back((int32_t) j);
                    }
                }
                dst_bm[j] = -INFINITY;
            }
        }

        GGML_ASSERT((int64_t) u_cells.size() <= n_tps);
        const bool is_2d = ubatch->is_pos_2d();
        for (int64_t i = 0; i < n_tps; ++i) {
            const llama_pos p1   = ubatch->pos[i];
            const llama_pos p1_x = is_2d ? ubatch->pos[i + n_tps * 2] : 0;
            const llama_pos p1_y = is_2d ? ubatch->pos[i + n_tps]     : 0;
            int32_t * row = dst_u_mask_idxs + i * n_tps;
            int64_t cnt = 0;
            for (int32_t j : u_cells) {
                const llama_pos p0 = attn_cells.pos_get(j);
                if (p0 > p1) {
                    continue;
                }
                if (is_2d && p0 == p1 && attn_cells.ext_get(j).is_2d_gt(p1_x, p1_y)) {
                    continue;
                }
                row[cnt++] = j;
            }
            const int32_t pad = (cnt > 0) ? row[cnt - 1] : (first_past_cell >= 0 ? first_past_cell : 0);
            for (int64_t c = cnt; c < n_tps; ++c) {
                row[c] = pad;
            }
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx);

        const auto * idx = mctx->get_idx();
        if (idx == nullptr) {
            return false;
        }

        const int64_t n_kv = idx->get_n_kv();
        if (dense_limit > 0) {
            return k_idxs->ne[0] == params.ubatch.n_tokens && n_kv <= dense_limit;
        }
        const int64_t n_stream = mctx->get_n_stream();
        const int64_t n_blocks = (n_kv + ratio - 1)/ratio;

        bool res = true;

        res &= params.ubatch.n_tokens % n_stream == 0;
        const int64_t n_tps = (int64_t) params.ubatch.n_tokens / n_stream;

        res &= k_idxs->ne[0] == params.ubatch.n_tokens;
        res &= n_kv == n_kv_val;

        const bool want_tree_dirty = blk_bias && params.ubatch.n_tree_nodes > 0 && n_stream == 1 &&
            (int64_t) params.ubatch.n_tree_nodes == n_tps;
        const bool want_blk_cache = mctx->can_use_blk_cache_for_ratio(ratio, n_kv, n_stream, want_tree_dirty);
        res &= (use_blk_cache == want_blk_cache);

        const bool want_block_topk = qsa_can_use_block_topk(
                mctx, params.ubatch, n_kv, (int64_t) ratio, width_val, n_stream, blk_bias, want_tree_dirty, has_swa,
                llama_model_config::qsa_block_topk_from_env());
        res &= (block_topk == want_block_topk);

        if (block_topk) {
            res &= cell_blk == nullptr;
            res &= blk_cells != nullptr && blk_cells->ne[0] == (int64_t) ratio * n_blocks && blk_cells->ne[1] == 1;
            res &= pick_idx  != nullptr && pick_idx->ne[0]  == width_val && pick_idx->ne[1] == n_tps;
        } else {
            res &= cell_blk != nullptr && cell_blk->ne[0] == n_kv && cell_blk->ne[1] == n_stream;
            res &= pick_idx == nullptr;
        }

        if (use_blk_cache) {
            if (want_blk_cache) {
                const int64_t want_upd = mctx->get_qsa_upd_bucket(ratio, n_tps, n_blocks);
                res &= (upd_n_blocks == want_upd);
                if (upd_n_blocks > 0) {
                    res &= upd_blk_cells != nullptr && upd_blk_cells->ne[0] == (int64_t) ratio * upd_n_blocks;
                    res &= upd_blk_pos   != nullptr && upd_blk_pos->ne[0]   == 4 * upd_n_blocks;
                    res &= upd_blk_idxs  != nullptr && upd_blk_idxs->ne[0]  == upd_n_blocks;
                } else {
                    res &= upd_blk_cells == nullptr && upd_blk_pos == nullptr && upd_blk_idxs == nullptr;
                }
            }
        } else {
            res &= blk_cells != nullptr && blk_cells->ne[0] == (int64_t) ratio * n_blocks;
            res &= blk_pos   != nullptr && blk_pos->ne[0]   == 4 * n_blocks * n_stream;
        }

        const bool want_compact = qsa_can_use_compact_mask(
                mctx, params.ubatch, n_kv, (int64_t) ratio, n_stream, blk_bias, want_tree_dirty, has_swa);
        res &= (compact_mask == want_compact);

        if (compact_mask) {
            const int64_t m_blk = (n_tps + (int64_t) ratio - 1) / (int64_t) ratio + 1;
            if (block_topk) {
                res &= zero_mask_row != nullptr && zero_mask_row->ne[0] == n_kv;
            } else {
                res &= base_mask != nullptr     && base_mask->ne[0] == n_kv;
                res &= u_mask_idxs != nullptr   && u_mask_idxs->ne[0] == n_tps && u_mask_idxs->ne[1] == n_tps;
            }
            res &= base_blk_bias != nullptr && base_blk_bias->ne[0] == n_blocks;
            res &= u_blk_idxs != nullptr    && u_blk_idxs->ne[0] == m_blk;
            res &= u_blk_vals != nullptr    && u_blk_vals->ne[1] == m_blk && u_blk_vals->ne[2] == n_tps;
            return res;
        }

        res &= bias != nullptr;
        if (bias != nullptr) {
            res &= bias->ne[0] == (blk_bias ? n_blocks : n_kv);
            res &= bias->ne[1] == n_tps;
        }

        res &= (dirty_blk_cells != nullptr) == want_tree_dirty;
        if (dirty_blk_cells != nullptr && want_tree_dirty) {
            const int64_t n_dirty = (n_tps + (int64_t) ratio - 2) / (int64_t) ratio + 1;
            res &= dirty_bias->ne[0] == n_dirty && dirty_bias->ne[1] == n_tps;
        }

        return res;
    }

    // per stream: a cell index names a different token in each stream
    ggml_tensor * k_idxs          = nullptr;   // I32/I64 [n_tokens]
    ggml_tensor * cell_blk        = nullptr;   // I32 [n_kv, n_stream]
    ggml_tensor * blk_cells       = nullptr;   // I32 [ratio*n_blocks, n_stream] (uncached fallback only)
    ggml_tensor * blk_pos         = nullptr;   // I32 [4*n_blocks*n_stream]      (uncached fallback only)
    // cached pooled block-key update inputs (only allocated when use_blk_cache && upd_n_blocks > 0)
    ggml_tensor * upd_blk_cells   = nullptr;   // I32 [ratio*upd_n_blocks, 1]
    ggml_tensor * upd_blk_pos     = nullptr;   // I32 [4*upd_n_blocks]
    ggml_tensor * upd_blk_idxs    = nullptr;   // I64 [upd_n_blocks]
    ggml_tensor * bias            = nullptr;   // F32 [n_blocks or n_kv, n_tokens/n_stream, n_stream]
    // optional per-query dirty block inputs for single-sequence tree verification
    ggml_tensor * dirty_blk_cells = nullptr;   // I32 [ratio*n_dirty*n_tps, 1]
    ggml_tensor * dirty_blk_pos   = nullptr;   // I32 [4*n_dirty*n_tps]
    ggml_tensor * dirty_bias      = nullptr;   // F32 [n_dirty, n_tps, 1]
    // compact delta-scattered mask/bias inputs for long-context single-sequence prefill (>32M pairs)
    ggml_tensor * base_mask       = nullptr;   // F16/F32 [n_kv, 1, 1, 1]
    ggml_tensor * u_mask_idxs     = nullptr;   // I32 [n_tps, n_tps, 1, 1]
    ggml_tensor * base_blk_bias   = nullptr;   // F32 [n_blocks, 1, 1]
    ggml_tensor * u_blk_idxs      = nullptr;   // I32 [m_blk, 1, 1, 1]
    ggml_tensor * u_blk_vals      = nullptr;   // F32 [1, m_blk, n_tps, 1]
    ggml_tensor * zero_f32        = nullptr;   // F32 [1, 1, 1, 1] = 0.0f (shared 4B scalar)
    // block-level QSA top-k inputs (4x smaller TOP_K on n_blocks + resident zero mask row for Pass 2)
    ggml_tensor * pick_idx        = nullptr;   // I32 [width, n_tps]
    ggml_tensor * zero_mask_row   = nullptr;   // F16/F32 [n_kv, 1, 1, 1] = 0.0f

    const llama_memory_hybrid_idx_context * mctx;
    const uint32_t ratio;

    // the per-cell half of the bias is the attention mask, so only the per-block half is uploaded
    const bool blk_bias;
    // >0 when n_kv <= indexer_top_k + ratio - 1: top-k selects every KV cell so QSA masking is a no-op
    const int64_t dense_limit;
    const bool    compact_mask;
    const bool    has_swa;
    const bool    use_blk_cache;
    const int64_t upd_n_blocks;
    const bool    block_topk;
    const int64_t n_kv_val;
    const int64_t width_val;
};

static ggml_tensor * qsa_build_slice_causal_mask(
        ggml_context * ctx0,
        ggml_tensor *  base_mask,
        ggml_tensor *  u_mask_idxs,
        ggml_tensor *  zero_f32,
        int64_t        n_kv,
        int64_t        n_tps,
        int64_t        t0,
        int64_t        s_len) {
    ggml_tensor * m_s = ggml_repeat_4d(ctx0, base_mask, n_kv, s_len, 1, 1);
    ggml_tensor * m_s_4d = ggml_view_4d(ctx0, m_s, 1, n_kv, s_len, 1,
            m_s->nb[0], m_s->nb[1], m_s->nb[2], 0);
    ggml_tensor * u_mi_s = ggml_view_4d(ctx0, u_mask_idxs, n_tps, s_len, 1, 1,
            u_mask_idxs->nb[1], u_mask_idxs->nb[2], u_mask_idxs->nb[3],
            (size_t) t0 * u_mask_idxs->nb[1]);
    ggml_tensor * u_z_s = ggml_repeat_4d(ctx0, zero_f32, 1, n_tps, s_len, 1);
    m_s_4d = ggml_set_rows(ctx0, m_s_4d, u_z_s, u_mi_s);
    return ggml_view_4d(ctx0, m_s_4d, n_kv, s_len, 1, 1,
            m_s_4d->nb[2], m_s_4d->nb[3], m_s_4d->nb[3], 0);
}

static int64_t qsa_compact_slice_step(int64_t n_kv, int64_t n_tps, int64_t pair_cap, int64_t max_slices) {
    int64_t s_step = pair_cap / std::max<int64_t>(1, n_kv);
    if (s_step >= 32) {
        s_step &= ~31LL;
    } else if (s_step >= 8) {
        s_step &= ~7LL;
    } else {
        s_step = std::max<int64_t>(1, s_step);
    }
    const int64_t min_for_nodes = (n_tps + max_slices - 1) / max_slices;
    s_step = std::max<int64_t>(s_step, min_for_nodes);
    return std::min<int64_t>(s_step, n_tps);
}

ggml_tensor * llama_model_qwen4exp::graph::build_qsa_top_k(
        const llama_memory_hybrid_idx_context * mctx_hyb,
        ggml_tensor *                           cur,
        ggml_tensor *                           inp_pos,
        ggml_tensor *                           kq_mask,
        int *                                   sections,
        int                                     il) {
    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();

    const int64_t idx_dim  = hparams.indexer_head_size;
    const int64_t n_idx_h  = hparams.indexer_n_head;
    const int64_t r        = hparams.dsv4_compress_ratios[il];
    const int64_t n_kv     = mctx_idx->get_n_kv();

    GGML_ASSERT(r > 0);

    const int64_t dense_limit = (int64_t) hparams.indexer_top_k + r - 1;
    const bool dense_skip = (n_kv <= dense_limit);
    const int64_t width = std::min<int64_t>(n_kv, dense_limit);

    const int64_t n_blocks = (n_kv + r - 1)/r;

    // build_attn_qsa and the KQ mask need the tokens to divide evenly across the streams
    const int64_t n_stream = mctx_hyb->get_n_stream();
    GGML_ASSERT(n_tokens % n_stream == 0);
    const int64_t n_tps = n_tokens/n_stream;

    // only the "which block is visible" half of the bias varies per block
    // the rest is the visible/not test the attention mask already carries, so upload the per-block half only: 1/ratio of the cells
    // alibi writes distances instead of a mask and non-causal keeps future cells, so both opt out
    // the mask also holds an mrope rule for the query's own position, but only 2d image positions can differ there
    const bool blk_bias = kq_mask != nullptr &&
        kq_mask->ne[0] == n_kv && kq_mask->ne[1] == n_tps && kq_mask->ne[3] == n_stream &&
        cparams.causal_attn && !hparams.use_alibi;

    const bool tree_dirty = !dense_skip && blk_bias &&
        ubatch.n_tree_nodes > 0 && n_stream == 1 && (int64_t) ubatch.n_tree_nodes == n_tps;
    const int64_t n_dirty = tree_dirty ? ((n_tps + r - 2) / r + 1) : 0;

    const bool has_swa = (hparams.swa_type != LLAMA_SWA_TYPE_NONE);
    const bool compact_mask = !dense_skip && qsa_can_use_compact_mask(
            mctx_hyb, ubatch, n_kv, r, n_stream, blk_bias, tree_dirty, has_swa);
    const int64_t m_blk = compact_mask ? ((n_tps + r - 1) / r + 1) : 0;

    const bool block_topk = !dense_skip && qsa_can_use_block_topk(
            mctx_hyb, ubatch, n_kv, r, width, n_stream, blk_bias, tree_dirty, has_swa, mcfg.qsa_block_topk);

    const bool use_blk_cache = !dense_skip &&
        mctx_hyb->can_use_blk_cache(il, (uint32_t) r, n_kv, n_stream, tree_dirty);
    const int64_t n_upd = use_blk_cache ? mctx_hyb->get_qsa_upd_bucket((uint32_t) r, n_tps, n_blocks) : 0;

    // nothing above depends on the layer, so the layers sharing a ratio share one input set
    llm_graph_input_qsa * inp = nullptr;

    const auto it = qsa_inps.find((uint32_t) r);
    if (it != qsa_inps.end()) {
        inp = it->second;
    } else {
        auto qsa = std::make_unique<llm_graph_input_qsa>(
                mctx_hyb, (uint32_t) r, blk_bias, dense_skip ? dense_limit : 0, compact_mask, has_swa,
                use_blk_cache, n_upd, block_topk, n_kv, width);

        qsa->k_idxs    = mctx_idx->build_input_k_idxs(ctx0, ubatch);
        if (!dense_skip) {
            if (!block_topk) {
                qsa->cell_blk = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_kv, n_stream);
                ggml_set_input(qsa->cell_blk);
            } else {
                qsa->pick_idx = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, width, n_tps);
                ggml_set_name(qsa->pick_idx, "qsa_block_pick_idx");
                ggml_set_input(qsa->pick_idx);
            }

            if (use_blk_cache) {
                if (n_upd > 0) {
                    qsa->upd_blk_cells = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, r * n_upd, 1);
                    qsa->upd_blk_pos   = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4 * n_upd);
                    qsa->upd_blk_idxs  = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_upd);

                    ggml_set_input(qsa->upd_blk_cells);
                    ggml_set_input(qsa->upd_blk_pos);
                    ggml_set_input(qsa->upd_blk_idxs);
                }
                if (block_topk) {
                    qsa->blk_cells = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, r * n_blocks, 1);
                    ggml_set_input(qsa->blk_cells);
                }
            } else {
                qsa->blk_cells = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, r*n_blocks, n_stream);
                qsa->blk_pos   = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4*n_blocks*n_stream);

                ggml_set_input(qsa->blk_cells);
                ggml_set_input(qsa->blk_pos);
            }

            qsa->zero_f32 = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 1, 1, 1, 1);
            ggml_set_input(qsa->zero_f32);

            if (compact_mask) {
                if (block_topk) {
                    qsa->zero_mask_row = ggml_new_tensor_4d(ctx0, kq_mask->type, n_kv, 1, 1, 1);
                    ggml_set_input(qsa->zero_mask_row);
                } else {
                    qsa->base_mask   = ggml_new_tensor_4d(ctx0, kq_mask->type, n_kv, 1, 1, 1);
                    qsa->u_mask_idxs = ggml_new_tensor_4d(ctx0, GGML_TYPE_I32, n_tps, n_tps, 1, 1);
                    ggml_set_input(qsa->base_mask);
                    ggml_set_input(qsa->u_mask_idxs);
                }
                qsa->base_blk_bias = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_blocks, 1, 1);
                qsa->u_blk_idxs    = ggml_new_tensor_4d(ctx0, GGML_TYPE_I32, m_blk, 1, 1, 1);
                qsa->u_blk_vals    = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 1, m_blk, n_tps, 1);

                ggml_set_input(qsa->base_blk_bias);
                ggml_set_input(qsa->u_blk_idxs);
                ggml_set_input(qsa->u_blk_vals);
            } else {
                qsa->bias = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, blk_bias ? n_blocks : n_kv, n_tps, n_stream);
                ggml_set_input(qsa->bias);

                if (tree_dirty) {
                    qsa->dirty_blk_cells = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, r*n_dirty*n_tps, 1);
                    qsa->dirty_blk_pos   = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4*n_dirty*n_tps);
                    qsa->dirty_bias      = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_dirty, n_tps, 1);

                    ggml_set_input(qsa->dirty_blk_cells);
                    ggml_set_input(qsa->dirty_blk_pos);
                    ggml_set_input(qsa->dirty_bias);
                }
            }
        }

        inp = qsa.get();
        res->add_input(std::move(qsa));
        qsa_inps.emplace((uint32_t) r, inp);
    }

    // cached indexer keys are raw: pooling precedes norm and rotation, so apply neither
    ggml_tensor * k_raw = build_lora_mm(model.layers[il].index_k_proj, cur);
    ggml_tensor * q_raw = !dense_skip ? build_lora_mm(model.layers[il].index_q_proj, cur) : nullptr;
    if (q_raw) {
        // Keep index_k_proj and index_q_proj strictly adjacent on the same `cur` input so
        // HTP MUL_MAT_NX fuses them into a single activation-stationary matmul (1x cur load).
        ggml_build_forward_expand(gf, k_raw);
        ggml_build_forward_expand(gf, q_raw);
    }
    k_raw = ggml_reshape_3d(ctx0, k_raw, idx_dim, 1, n_tokens);
    cb(k_raw, "indexer_k_raw", il);

    ggml_build_forward_expand(gf, mctx_idx->cpy_k(ctx0, k_raw, inp->k_idxs, il));

    if (dense_skip) {
        return nullptr;
    }

    // Compute indexer queries first so chunked K-pooling (>128K) can immediately score each
    // K chunk without ever materializing a monolithic 128 MiB pooled tensor or 256 MiB concat.
    ggml_tensor * q = ggml_reshape_3d(ctx0, q_raw, idx_dim, n_idx_h, n_tokens);
    q = build_norm(q, model.layers[il].index_q_norm, nullptr, LLM_NORM_RMS, il);
    q = ggml_rope_multi(ctx0, q, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);
    cb(q, "indexer_q", il);

    auto score_slice_chunk = [&](ggml_tensor * k_chunk, ggml_tensor * q_flat, int64_t b_len, int64_t s_len) -> ggml_tensor * {
        ggml_tensor * sc = ggml_mul_mat(ctx0, k_chunk, q_flat);
        sc = ggml_reshape_4d(ctx0, sc, b_len, n_idx_h, s_len, 1);
        sc = ggml_relu_inplace(ctx0, sc);
        sc = ggml_cont(ctx0, ggml_permute(ctx0, sc, 1, 0, 2, 3));
        sc = ggml_sum_rows(ctx0, sc);
        return ggml_reshape_3d(ctx0, sc, b_len, s_len, 1);
    };

    ggml_tensor * k_all = nullptr;
    auto get_k_all = [&]() -> ggml_tensor * {
        if (!k_all) {
            // one key head, so rows are contiguous. get_k gives [idx_dim, n_head_kv, n_kv, n_stream].
            k_all = mctx_idx->get_k(ctx0, il);
            k_all = ggml_view_3d(ctx0, k_all, idx_dim, n_kv, n_stream, k_all->nb[2], k_all->nb[3], 0);
        }
        return k_all;
    };

    // Block-chunk K mean-pooling + RMSNorm + M-RoPE + immediate block scoring when members
    // [idx_dim, r*n_blocks] exceeds 26M floats (104 MiB, i.e., n_kv > 208K at idx_dim=128).
    // When use_blk_cache is active, completed block keys already live in persistent blk_k_cache,
    // so only newly-completed dirty blocks (typically 0..2 on decode, u/4 on prefill) are pooled.
    const int64_t k_pool_elems_cap = 26LL * 1024LL * 1024LL;
    const int64_t k_pool_elems     = idx_dim * r * n_blocks;
    const bool    chunk_k_pool     = !use_blk_cache &&
        (n_stream == 1 && !tree_dirty && n_blocks > 1 && k_pool_elems > k_pool_elems_cap);

    ggml_tensor * pooled = nullptr;
    std::vector<ggml_tensor *> sc_chunks;
    if (use_blk_cache) {
        if (n_upd > 0) {
            ggml_tensor * k_src = get_k_all();
            // Chunk rare large rebuilds (e.g., dense->sparse transition or post-shift/state_read at 1M)
            // at <= 16384 blocks (<= 32 MiB members + 8 MiB pooled) so compute scratch stays bounded.
            constexpr int64_t k_max_upd_chunk = 16384;
            for (int64_t u0 = 0; u0 < n_upd; u0 += k_max_upd_chunk) {
                const int64_t u_len = std::min<int64_t>(k_max_upd_chunk, n_upd - u0);
                ggml_tensor * bc_u = (u0 == 0 && u_len == n_upd)
                    ? inp->upd_blk_cells
                    : ggml_view_2d(ctx0, inp->upd_blk_cells, r * u_len, 1,
                            inp->upd_blk_cells->nb[1], (size_t) (r * u0) * inp->upd_blk_cells->nb[0]);
                ggml_tensor * mem_u = ggml_get_rows(ctx0, k_src, bc_u);
                mem_u = ggml_reshape_4d(ctx0, mem_u, idx_dim, r, u_len, 1);

                ggml_tensor * p_u = nullptr;
                for (int64_t i = 0; i < r; ++i) {
                    ggml_tensor * sl = ggml_cont(ctx0,
                            ggml_view_3d(ctx0, mem_u, idx_dim, u_len, 1,
                                    mem_u->nb[2], mem_u->nb[3], (size_t) i * mem_u->nb[1]));
                    p_u = p_u ? ggml_add(ctx0, p_u, sl) : sl;
                }
                p_u = ggml_scale(ctx0, p_u, 1.0f / (float) r);
                p_u = ggml_reshape_3d(ctx0, p_u, idx_dim, 1, u_len);

                ggml_tensor * bp_u = (u0 == 0 && u_len == n_upd)
                    ? inp->upd_blk_pos
                    : ggml_reshape_1d(ctx0, ggml_cont(ctx0,
                            ggml_view_2d(ctx0, inp->upd_blk_pos, u_len, 4,
                                    (size_t) n_upd * inp->upd_blk_pos->nb[0],
                                    (size_t) u0 * inp->upd_blk_pos->nb[0])), 4 * u_len);

                p_u = build_norm(p_u, model.layers[il].index_k_norm, nullptr, LLM_NORM_RMS, il);
                p_u = ggml_rope_multi(ctx0, p_u, bp_u, nullptr,
                        n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
                        ext_factor, attn_factor, beta_fast, beta_slow);

                ggml_tensor * idx_u = (u0 == 0 && u_len == n_upd)
                    ? inp->upd_blk_idxs
                    : ggml_view_1d(ctx0, inp->upd_blk_idxs, u_len, (size_t) u0 * inp->upd_blk_idxs->nb[0]);

                ggml_build_forward_expand(gf, mctx_hyb->cpy_blk_k(ctx0, p_u, idx_u, il));
            }
        }
        pooled = mctx_hyb->get_blk_k(ctx0, il, (uint32_t) n_blocks);
        cb(pooled, "indexer_k", il);
    } else if (!chunk_k_pool) {
        // gathers per stream: blk_cells row s indexes stream s's own cells
        ggml_tensor * members = ggml_get_rows(ctx0, get_k_all(), inp->blk_cells);
        members = ggml_reshape_4d(ctx0, members, idx_dim, r, n_blocks, n_stream);

        // mean over the block members; r is small, so summing slices beats a transpose plus sum_rows
        for (int64_t i = 0; i < r; ++i) {
            ggml_tensor * slice = ggml_cont(ctx0,
                    ggml_view_3d(ctx0, members, idx_dim, n_blocks, n_stream,
                            members->nb[2], members->nb[3], (size_t) i * members->nb[1]));
            pooled = pooled ? ggml_add(ctx0, pooled, slice) : slice;
        }
        pooled = ggml_scale(ctx0, pooled, 1.0f/(float) r);
        cb(pooled, "indexer_k_pooled", il);

        // rope wants [n_dims, n_head, n_tokens]: lay every stream's blocks flat, split after.
        pooled = ggml_reshape_3d(ctx0, pooled, idx_dim, 1, n_blocks*n_stream);
        pooled = build_norm(pooled, model.layers[il].index_k_norm, nullptr, LLM_NORM_RMS, il);
        pooled = ggml_rope_multi(ctx0, pooled, inp->blk_pos, nullptr,
                n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
                ext_factor, attn_factor, beta_fast, beta_slow);
        pooled = ggml_reshape_3d(ctx0, pooled, idx_dim, n_blocks, n_stream);
        cb(pooled, "indexer_k", il);
    } else {
        ggml_tensor * k_src = get_k_all();
        const int64_t n_k_chunks = std::min<int64_t>(5, (k_pool_elems + k_pool_elems_cap - 1) / k_pool_elems_cap);
        const int64_t blk_chunk  = (n_blocks + n_k_chunks - 1) / n_k_chunks;
        const int64_t mm_cap     = 12LL * 1024LL * 1024LL; // <= 48 MiB mul_mat + 48 MiB permute
        sc_chunks.reserve((size_t) n_k_chunks);

        for (int64_t b0 = 0; b0 < n_blocks; b0 += blk_chunk) {
            const int64_t b_len = std::min<int64_t>(blk_chunk, n_blocks - b0);
            ggml_tensor * bc_s = ggml_view_2d(
                    ctx0, inp->blk_cells, r * b_len, 1,
                    inp->blk_cells->nb[1], (size_t) (r * b0) * inp->blk_cells->nb[0]);
            ggml_tensor * mem_s = ggml_get_rows(ctx0, k_src, bc_s);
            mem_s = ggml_reshape_4d(ctx0, mem_s, idx_dim, r, b_len, 1);

            ggml_tensor * p_s = nullptr;
            for (int64_t i = 0; i < r; ++i) {
                ggml_tensor * sl = ggml_cont(ctx0,
                        ggml_view_3d(ctx0, mem_s, idx_dim, b_len, 1,
                                mem_s->nb[2], mem_s->nb[3], (size_t) i * mem_s->nb[1]));
                p_s = p_s ? ggml_add(ctx0, p_s, sl) : sl;
            }
            p_s = ggml_scale(ctx0, p_s, 1.0f / (float) r);
            p_s = ggml_reshape_3d(ctx0, p_s, idx_dim, 1, b_len);

            // blk_pos stores 4 mrope sections of n_blocks contiguous I32s each.
            ggml_tensor * bp_s = ggml_cont(ctx0,
                    ggml_view_2d(ctx0, inp->blk_pos, b_len, 4,
                            (size_t) n_blocks * inp->blk_pos->nb[0],
                            (size_t) b0 * inp->blk_pos->nb[0]));
            bp_s = ggml_reshape_1d(ctx0, bp_s, 4 * b_len);

            p_s = build_norm(p_s, model.layers[il].index_k_norm, nullptr, LLM_NORM_RMS, il);
            p_s = ggml_rope_multi(ctx0, p_s, bp_s, nullptr,
                    n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow);
            p_s = ggml_reshape_3d(ctx0, p_s, idx_dim, b_len, 1);

            // Immediately score p_s against all queries (splitting queries if b_len*n_idx_h*n_tps > 8M)
            // so mem_s and p_s are freed before the next K chunk.
            const int64_t q_step_raw = mm_cap / std::max<int64_t>(1, b_len * n_idx_h);
            const int64_t q_step = std::min<int64_t>(n_tps, std::max<int64_t>(1, q_step_raw));
            ggml_tensor * sc_c = nullptr;
            for (int64_t qt0 = 0; qt0 < n_tps; qt0 += q_step) {
                const int64_t q_len = std::min<int64_t>(q_step, n_tps - qt0);
                ggml_tensor * q_s = ggml_view_3d(ctx0, q, idx_dim, n_idx_h, q_len,
                        q->nb[1], q->nb[2], (size_t) qt0 * q->nb[2]);
                ggml_tensor * q_flat = ggml_reshape_3d(ctx0, ggml_cont(ctx0, q_s), idx_dim, n_idx_h * q_len, 1);
                ggml_tensor * sc_part = score_slice_chunk(p_s, q_flat, b_len, q_len);
                ggml_build_forward_expand(gf, sc_part);
                sc_c = sc_c ? ggml_concat(ctx0, sc_c, sc_part, 1) : sc_part;
            }
            ggml_build_forward_expand(gf, sc_c);
            sc_chunks.push_back(sc_c);
        }
    }

    const int64_t k_blk = (width + r - 1) / r + 1;

    auto run_block_topk = [&](ggml_tensor * sc_in, int64_t t0, int64_t s_len) -> ggml_tensor * {
        // sc_in: contiguous F32 [n_blocks, s_len, 1, 1] already carrying causal block bias.
        // Step 1: 4x smaller block-level TOP_K directly on n_blocks (k_blk = ceil(width/r) + 1).
        ggml_tensor * top_blk = ggml_top_k(ctx0, sc_in, (int) k_blk);
        // Preserve lower block IDs through both selection and reordering on CPU.
        top_blk->op_params[0] = GGML_TOP_K_CPU_PREFER_LOW_INDEX | GGML_TOP_K_CPU_SORT_SELECTED;

        // Step 2: Sort the k_blk selected block IDs descending by their causal score so
        // b_tail (+1e9f when t_rem > 0) is guaranteed at index 0 and the boundary block is
        // guaranteed last, independent of backend TOP_K output ordering.
        ggml_tensor * sc_3d      = ggml_reshape_3d(ctx0, sc_in, 1, n_blocks, s_len);
        ggml_tensor * top_blk_2d = ggml_reshape_2d(ctx0, top_blk, k_blk, s_len);
        ggml_tensor * top_scores = ggml_get_rows(ctx0, sc_3d, top_blk_2d);
        top_scores = ggml_reshape_2d(ctx0, top_scores, k_blk, s_len);

        ggml_tensor * order          = ggml_argsort(ctx0, top_scores, GGML_SORT_ORDER_DESC);
        order->op_params[1] = GGML_ARGSORT_CPU_STABLE;
        ggml_tensor * top_blk_3d     = ggml_reshape_3d(ctx0, top_blk, 1, k_blk, s_len);
        ggml_tensor * top_blk_sorted = ggml_get_rows(ctx0, top_blk_3d, order);
        top_blk_sorted = ggml_reshape_1d(ctx0, top_blk_sorted, k_blk * s_len);

        // Step 3: Expand k_blk blocks -> k_blk*r candidate cell IDs and pick exact `width` cells.
        ggml_tensor * blk_cells_2d = ggml_reshape_2d(ctx0, inp->blk_cells, r, n_blocks);
        ggml_tensor * cand_cells   = ggml_get_rows(ctx0, blk_cells_2d, top_blk_sorted);
        cand_cells = ggml_reshape_3d(ctx0, cand_cells, 1, k_blk * r, s_len);

        ggml_tensor * pick_s = (t0 == 0 && s_len == n_tps)
            ? inp->pick_idx
            : ggml_view_2d(ctx0, inp->pick_idx, width, s_len,
                    inp->pick_idx->nb[1], (size_t) t0 * inp->pick_idx->nb[1]);
        ggml_tensor * tk = ggml_get_rows(ctx0, cand_cells, pick_s);
        return ggml_reshape_3d(ctx0, tk, width, s_len, 1);
    };

    auto run_expand_and_topk = [&](ggml_tensor * sc_in, ggml_tensor * mask_in, int64_t s_tps, bool emit_cb) -> ggml_tensor * {
        ggml_tensor * exp = ggml_get_rows(ctx0,
                ggml_cont(ctx0, ggml_permute(ctx0, sc_in, 1, 0, 2, 3)), inp->cell_blk);
        exp = ggml_cont(ctx0, ggml_permute(ctx0, exp, 1, 0, 2, 3));

        if (blk_bias) {
            // flash attention keeps the mask in f16; the scores are f32
            // exp is freshly materialized by ggml_cont(permute), so in-place add
            // avoids a second concurrent [n_kv, s_tps] F32 allocation.
            ggml_tensor * mask = mask_in->type == GGML_TYPE_F32 ? mask_in : ggml_cast(ctx0, mask_in, GGML_TYPE_F32);
            exp = ggml_add_inplace(ctx0, exp, ggml_reshape_3d(ctx0, mask, n_kv, s_tps, n_stream));
        } else {
            exp = ggml_add_inplace(ctx0, exp, mask_in);
        }
        if (emit_cb) {
            cb(exp, "indexer_score_tokens", il);
        }
        ggml_tensor * picks = ggml_top_k(ctx0, exp, width);
        if (r > 1) {
            // Match the leading cells picked by the block fast path when the
            // last selected block only partly fits (e.g. DDTree verification).
            picks->op_params[0] = GGML_TOP_K_CPU_PREFER_LOW_INDEX;
        }
        return ggml_cont(ctx0, picks);
    };

    if (compact_mask) {
        // Pass 1 (delta-scattered sliced QSA): compute lightning indexer score + block bias +
        // top-k in <= 16 token slices so peak dynamic scratch stays bounded even at 1M context
        // while keeping global MoE/GDN ubatch wide. When block_topk is active, skip Pass-1
        // causal mask materialization & EXPAND_ADD and run 4x smaller TOP_K on n_blocks directly.
        const int64_t mm_elems_cap = 8LL * 1024LL * 1024LL;
        const int64_t slice_denom  = block_topk ? std::max<int64_t>(n_blocks * n_idx_h, n_blocks) : n_kv;
        const int64_t s_step       = qsa_compact_slice_step(slice_denom, n_tps, mm_elems_cap, 16);

        ggml_tensor * top_k = nullptr;
        for (int64_t t0 = 0; t0 < n_tps; t0 += s_step) {
            const int64_t s_len = std::min<int64_t>(s_step, n_tps - t0);

            // Build & expand bias_s BEFORE score_slice_chunk so trailing ADD_INPLACE(sc_s, bias_s)
            // stays immediately adjacent to HTP_OP_LIGHTNING_INDEXER for stage-2 mask fusion.
            ggml_tensor * bias_s = ggml_repeat_4d(ctx0, inp->base_blk_bias, n_blocks, s_len, 1, 1);
            ggml_tensor * bias_s_4d = ggml_view_4d(ctx0, bias_s, 1, n_blocks, s_len, 1,
                    bias_s->nb[0], bias_s->nb[1], bias_s->nb[2], 0);
            ggml_tensor * u_bv_s = ggml_view_4d(ctx0, inp->u_blk_vals, 1, m_blk, s_len, 1,
                    inp->u_blk_vals->nb[1], inp->u_blk_vals->nb[2], inp->u_blk_vals->nb[3],
                    (size_t) t0 * inp->u_blk_vals->nb[2]);
            bias_s_4d = ggml_set_rows(ctx0, bias_s_4d, u_bv_s, inp->u_blk_idxs);
            bias_s = ggml_view_3d(ctx0, bias_s_4d, n_blocks, s_len, 1, bias_s_4d->nb[2], bias_s_4d->nb[3], 0);
            ggml_build_forward_expand(gf, bias_s);

            ggml_tensor * sc_s = nullptr;
            if (chunk_k_pool) {
                // Zero-copy slice [t0, t0+s_len) out of each K-chunk score and concat only the small slice.
                for (ggml_tensor * sc_c : sc_chunks) {
                    ggml_tensor * sc_cv = ggml_view_3d(ctx0, sc_c, sc_c->ne[0], s_len, 1,
                            sc_c->nb[1], (size_t) s_len * sc_c->nb[1],
                            (size_t) t0 * sc_c->nb[1]);
                    sc_s = sc_s ? ggml_concat(ctx0, sc_s, sc_cv, 0) : sc_cv;
                }
                if (sc_chunks.size() == 1) {
                    sc_s = ggml_cont(ctx0, sc_s);
                }
            } else {
                ggml_tensor * q_s = ggml_view_3d(ctx0, q, idx_dim, n_idx_h, s_len,
                        q->nb[1], q->nb[2], (size_t) t0 * q->nb[2]);
                ggml_tensor * q_flat = ggml_reshape_3d(ctx0, ggml_cont(ctx0, q_s), idx_dim, n_idx_h * s_len, 1);
                if (n_blocks * n_idx_h * s_len <= mm_elems_cap || n_blocks <= 1) {
                    sc_s = score_slice_chunk(pooled, q_flat, n_blocks, s_len);
                } else {
                    const int64_t b_step_raw = std::max<int64_t>(1, mm_elems_cap / std::max<int64_t>(1, n_idx_h * s_len));
                    const int64_t b_step = b_step_raw >= 64 ? (b_step_raw & ~63LL) : b_step_raw;
                    for (int64_t b0 = 0; b0 < n_blocks; b0 += b_step) {
                        const int64_t b_len = std::min<int64_t>(b_step, n_blocks - b0);
                        ggml_tensor * kb = ggml_view_3d(ctx0, pooled, idx_dim, b_len, 1,
                                pooled->nb[1], pooled->nb[2], (size_t) b0 * pooled->nb[1]);
                        ggml_tensor * sc_b = score_slice_chunk(kb, q_flat, b_len, s_len);
                        ggml_build_forward_expand(gf, sc_b);
                        sc_s = sc_s ? ggml_concat(ctx0, sc_s, sc_b, 0) : sc_b;
                    }
                }
            }

            sc_s = ggml_add_inplace(ctx0, sc_s, bias_s);

            ggml_tensor * tk_s = nullptr;
            if (block_topk) {
                tk_s = run_block_topk(sc_s, t0, s_len);
            } else {
                ggml_tensor * m_s = qsa_build_slice_causal_mask(
                        ctx0, inp->base_mask, inp->u_mask_idxs, inp->zero_f32, n_kv, n_tps, t0, s_len);
                tk_s = run_expand_and_topk(sc_s, m_s, s_len, /*emit_cb=*/false);
            }
            // Force sequential evaluation so ggml-alloc reuses slice scratch across slices.
            ggml_build_forward_expand(gf, tk_s);
            top_k = top_k ? ggml_concat(ctx0, top_k, tk_s, 1) : tk_s;
        }

        top_k = ggml_reshape_4d(ctx0, top_k, width, n_tps, 1, 1);
        cb(top_k, "indexer_top_k", il);
        return top_k;
    }

    // rectify each head dot product before the sum, as in the DeepSeek lightning indexer
    // mul_mat matches ne[2], so the queries of stream s only meet the blocks of stream s
    ggml_tensor * score = nullptr;
    if (chunk_k_pool) {
        for (ggml_tensor * sc_c : sc_chunks) {
            score = score ? ggml_concat(ctx0, score, sc_c, 0) : sc_c;
        }
    } else {
        const int64_t mm_noncompact_cap = 12LL * 1024LL * 1024LL; // <= 48 MiB mul_mat + 48 MiB permute
        ggml_tensor * q_flat = ggml_reshape_3d(ctx0, ggml_cont(ctx0, q), idx_dim, n_idx_h*n_tps, n_stream);
        if (n_stream == 1 && n_blocks > 1 && n_blocks * n_idx_h * n_tps > mm_noncompact_cap) {
            const int64_t b_step_raw = std::max<int64_t>(1, mm_noncompact_cap / std::max<int64_t>(1, n_idx_h * n_tps));
            const int64_t b_step = b_step_raw >= 64 ? (b_step_raw & ~63LL) : b_step_raw;
            for (int64_t b0 = 0; b0 < n_blocks; b0 += b_step) {
                const int64_t b_len = std::min<int64_t>(b_step, n_blocks - b0);
                ggml_tensor * kb = ggml_view_3d(ctx0, pooled, idx_dim, b_len, 1,
                        pooled->nb[1], pooled->nb[2], (size_t) b0 * pooled->nb[1]);
                ggml_tensor * sc_b = score_slice_chunk(kb, q_flat, b_len, n_tps);
                ggml_build_forward_expand(gf, sc_b);
                score = score ? ggml_concat(ctx0, score, sc_b, 0) : sc_b;
            }
        } else {
            score = ggml_mul_mat(ctx0, pooled, q_flat);
            score = ggml_reshape_4d(ctx0, score, n_blocks, n_idx_h, n_tps, n_stream);
            score = ggml_relu_inplace(ctx0, score);
            score = ggml_cont(ctx0, ggml_permute(ctx0, score, 1, 0, 2, 3));
            score = ggml_sum_rows(ctx0, score);
            score = ggml_reshape_3d(ctx0, score, n_blocks, n_tps, n_stream);
        }
    }
    cb(score, "indexer_score", il);

    // one value per block, so it is cheaper to bias here than after the cells are expanded
    if (blk_bias) {
        score = ggml_add(ctx0, score, inp->bias);
    }

    if (tree_dirty) {
        // Blocks overlapping speculative tree branches have per-query ancestor members:
        // pool and score just those n_dirty <= ceil(m/r)+1 blocks per tree node and append
        // them to `score` so cell_blk routes dirty cells to their exact branch block score.
        ggml_tensor * members_d = ggml_get_rows(ctx0, get_k_all(), inp->dirty_blk_cells);
        members_d = ggml_reshape_4d(ctx0, members_d, idx_dim, r, n_dirty, n_tps);

        ggml_tensor * pooled_d = nullptr;
        for (int64_t i = 0; i < r; ++i) {
            ggml_tensor * slice = ggml_cont(ctx0,
                    ggml_view_3d(ctx0, members_d, idx_dim, n_dirty, n_tps,
                            members_d->nb[2], members_d->nb[3], (size_t) i * members_d->nb[1]));
            pooled_d = pooled_d ? ggml_add(ctx0, pooled_d, slice) : slice;
        }
        pooled_d = ggml_scale(ctx0, pooled_d, 1.0f/(float) r);
        pooled_d = ggml_reshape_3d(ctx0, pooled_d, idx_dim, 1, n_dirty*n_tps);
        pooled_d = build_norm(pooled_d, model.layers[il].index_k_norm, nullptr, LLM_NORM_RMS, il);
        pooled_d = ggml_rope_multi(ctx0, pooled_d, inp->dirty_blk_pos, nullptr,
                n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
                ext_factor, attn_factor, beta_fast, beta_slow);
        pooled_d = ggml_reshape_3d(ctx0, pooled_d, idx_dim, n_dirty, n_tps);

        ggml_tensor * score_d = ggml_mul_mat(ctx0, pooled_d, q);
        score_d = ggml_relu_inplace(ctx0, score_d);
        score_d = ggml_cont(ctx0, ggml_permute(ctx0, score_d, 1, 0, 2, 3));
        score_d = ggml_sum_rows(ctx0, score_d);
        score_d = ggml_reshape_3d(ctx0, score_d, n_dirty, n_tps, 1);
        score_d = ggml_add(ctx0, score_d, inp->dirty_bias);

        score = ggml_concat(ctx0, score, score_d, 0);
    }

    // Compute QSA token expansion + top-k. When n_kv * n_tps exceeds 8M pairs on a single
    // non-tree stream (e.g. 32K @ u1024, 64K @ u512, 128K @ u256, 1M @ u32), slice along n_tps
    // into contiguous sub-batches of <= 8M pairs so the F32 expanded + mask_cast working set stays
    // capped at <= 64 MiB (100% bit-exact, preserves HTP_GET_ROWS_KERNEL_EXPAND_ADD fusion).
    const int64_t qsa_slice_pair_cap = 8LL * 1024LL * 1024LL;
    const int64_t raw_slice = qsa_slice_pair_cap / std::max<int64_t>(1, n_kv);
    const int64_t slice_tok = raw_slice >= 32
        ? (raw_slice & ~31LL)
        : (raw_slice >= 8 ? (raw_slice & ~7LL) : std::max<int64_t>(1, raw_slice));
    const bool slice_qsa = (n_stream == 1 && !tree_dirty && n_tps > slice_tok &&
                            n_kv * n_tps > qsa_slice_pair_cap);

    ggml_tensor * top_k = nullptr;
    if (block_topk) {
        // Slice at <= 512 queries so pick_idx [width, s_len] I32 stays <= 4.0 MiB (fits 8 MiB VTCM).
        constexpr int64_t k_blk_topk_max_rows = 512;
        if (n_tps <= k_blk_topk_max_rows) {
            top_k = run_block_topk(score, 0, n_tps);
        } else {
            for (int64_t t0 = 0; t0 < n_tps; t0 += k_blk_topk_max_rows) {
                const int64_t s_len = std::min<int64_t>(k_blk_topk_max_rows, n_tps - t0);
                ggml_tensor * sc_s = ggml_view_3d(
                        ctx0, score, n_blocks, s_len, 1,
                        score->nb[1], (size_t) s_len * score->nb[1],
                        (size_t) t0 * score->nb[1]);
                ggml_tensor * tk_s = run_block_topk(sc_s, t0, s_len);
                ggml_build_forward_expand(gf, tk_s);
                top_k = top_k ? ggml_concat(ctx0, top_k, tk_s, 1) : tk_s;
            }
        }
    } else if (!slice_qsa) {
        top_k = run_expand_and_topk(score, blk_bias ? kq_mask : inp->bias, n_tps, /*emit_cb=*/true);
    } else {
        ggml_tensor * mask_src = blk_bias ? kq_mask : inp->bias;
        for (int64_t t0 = 0; t0 < n_tps; t0 += slice_tok) {
            const int64_t s_len = std::min<int64_t>(slice_tok, n_tps - t0);
            ggml_tensor * sc_s = ggml_view_3d(
                    ctx0, score, score->ne[0], s_len, 1,
                    score->nb[1], (size_t) s_len * score->nb[1],
                    (size_t) t0 * score->nb[1]);
            ggml_tensor * m_s = blk_bias
                ? ggml_view_4d(
                        ctx0, mask_src, n_kv, s_len, 1, 1,
                        mask_src->nb[1], (size_t) s_len * mask_src->nb[1],
                        (size_t) s_len * mask_src->nb[1],
                        (size_t) t0 * mask_src->nb[1])
                : ggml_view_3d(
                        ctx0, mask_src, n_kv, s_len, 1,
                        mask_src->nb[1], (size_t) s_len * mask_src->nb[1],
                        (size_t) t0 * mask_src->nb[1]);
            ggml_tensor * tk_s = run_expand_and_topk(sc_s, m_s, s_len, /*emit_cb=*/false);
            // Force sequential evaluation so ggml-alloc reuses the slice scratch across slices.
            ggml_build_forward_expand(gf, tk_s);
            top_k = top_k ? ggml_concat(ctx0, top_k, tk_s, 1) : tk_s;
        }
    }

    // build_attn_qsa reads [n_top_k, n_batch, 1, n_stream], matching the KQ mask.
    top_k = ggml_reshape_4d(ctx0, top_k, width, n_tps, 1, n_stream);
    cb(top_k, "indexer_top_k", il);

    return top_k;
}

// Dense GQA self-attention restricted to the cells that top_k names.
// The mask build below copies the MLA sparse path in llm_graph_context::build_attn.
ggml_tensor * llama_model_qwen4exp::graph::build_attn_qsa(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             q_cur,
        ggml_tensor *             k_cur,
        ggml_tensor *             v_cur,
        ggml_tensor *             top_k,
        float                     kq_scale,
        int                       il) {
    // rotate q/k/v before they reach a quantized cache, as the dense path does. the indexer
    // has already scored with its own query in build_qsa_top_k, so top_k is unaffected.
    if (inp->self_k_rot) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, inp->self_k_rot);
        k_cur = llama_mul_mat_hadamard(ctx0, k_cur, inp->self_k_rot);
    }

    if (inp->self_v_rot) {
        v_cur = llama_mul_mat_hadamard(ctx0, v_cur, inp->self_v_rot);
    }

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    const auto * mctx_cur = inp->mctx;

    // store to KV cache
    {
        const auto & k_idxs = inp->get_k_idxs();
        const auto & v_idxs = inp->get_v_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
    }

    // Expand top_k before building the sparse KQ mask so the 4 mask ops
    // (FILL(0), FILL(-inf), SET_ROWS, ADD) are emitted adjacently for
    // HTP_OP_TOP_K_MASK fusion instead of interleaving the indexer subgraph
    // between FILL(0) and FILL(-inf). Also triggers B2 streaming KV gather once per layer.
    ggml_build_forward_expand(gf, top_k);

    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = mctx_cur->get_v(ctx0, il);

    const uint32_t r = hparams.dsv4_compress_ratios[il];
    const auto qsa_it = qsa_inps.find(r);
    llm_graph_input_qsa * qsa_inp = (qsa_it != qsa_inps.end()) ? qsa_it->second : nullptr;

    ggml_tensor * cur = nullptr;
    if (qsa_inp != nullptr && qsa_inp->compact_mask) {
        // Pass 2 (sliced FlashAttention): run TOP_K_MASK + FLASH_ATTN_EXT in <= 4 slices
        // (<= 32M pairs = <= 64 MiB per mask) so monolithic [n_kv, n_tokens] kq_mask is never
        // allocated in the compute buffer. When block_topk is active, every top_k cell is
        // guaranteed valid and causally visible, so skip per-slice causal mask reconstruction
        // and pass the 1-row resident zero_mask_row directly into HTP_OP_TOP_K_MASK.
        const bool    use_zero_row = qsa_inp->block_topk && qsa_inp->zero_mask_row != nullptr;
        const int64_t n_kv         = use_zero_row ? qsa_inp->zero_mask_row->ne[0] : qsa_inp->base_mask->ne[0];
        const int64_t n_tps        = top_k->ne[1];
        const int64_t width        = top_k->ne[0];
        const int64_t s_step_fa    = qsa_compact_slice_step(n_kv, n_tps, 32LL * 1024LL * 1024LL, 4);

        for (int64_t t0 = 0; t0 < n_tps; t0 += s_step_fa) {
            const int64_t s_len = std::min<int64_t>(s_step_fa, n_tps - t0);

            ggml_tensor * tmpl_s     = use_zero_row
                ? ggml_repeat_4d(ctx0, qsa_inp->zero_mask_row, n_kv, s_len, 1, 1)
                : qsa_build_slice_causal_mask(
                        ctx0, qsa_inp->base_mask, qsa_inp->u_mask_idxs, qsa_inp->zero_f32, n_kv, n_tps, t0, s_len);
            ggml_tensor * mask_add   = use_zero_row ? qsa_inp->zero_mask_row : tmpl_s;
            ggml_tensor * zeros_base = ggml_repeat_4d(ctx0, qsa_inp->zero_f32, 1, width, s_len, 1);
            // Expand tmpl_s and zeros_base before the 4-op TOP_K_MASK pattern so FILL(-inf),
            // FILL(0), SET_ROWS, ADD remain strictly adjacent for HTP_OP_TOP_K_MASK fusion
            // (which also absorbs the dead REPEAT templates when use_zero_row is active).
            ggml_build_forward_expand(gf, tmpl_s);
            ggml_build_forward_expand(gf, zeros_base);

            ggml_tensor * kq_mask_all = ggml_fill(ctx0, tmpl_s, -INFINITY);
            kq_mask_all = ggml_view_4d(ctx0, kq_mask_all, 1, kq_mask_all->ne[0], kq_mask_all->ne[1], 1,
                    kq_mask_all->nb[0], kq_mask_all->nb[1], kq_mask_all->nb[2], 0);

            ggml_tensor * top_k_3d = ggml_view_4d(ctx0, top_k, width, s_len, 1, 1,
                    top_k->nb[1], (size_t) s_len * top_k->nb[1], (size_t) s_len * top_k->nb[1],
                    (size_t) t0 * top_k->nb[1]);

            ggml_tensor * zeros = ggml_fill(ctx0, zeros_base, 0.0f);

            ggml_tensor * kq_mask_top_k = ggml_set_rows(ctx0, kq_mask_all, zeros, top_k_3d);
            kq_mask_top_k = ggml_view_4d(ctx0, kq_mask_top_k, kq_mask_top_k->ne[1], kq_mask_top_k->ne[2], 1, 1,
                    kq_mask_top_k->nb[2], kq_mask_top_k->nb[3], kq_mask_top_k->nb[3], 0);
            kq_mask_top_k = ggml_add_inplace(ctx0, kq_mask_top_k, mask_add);

            ggml_tensor * q_s = ggml_view_3d(ctx0, q, q->ne[0], q->ne[1], s_len,
                    q->nb[1], q->nb[2], (size_t) t0 * q->nb[2]);

            ggml_tensor * attn_s = build_attn_mha(q_s, k, v, nullptr, kq_mask_top_k, nullptr, nullptr, kq_scale, il);
            // Force sequential evaluation so ggml-alloc frees tmpl_s & kq_mask_all before next slice.
            ggml_build_forward_expand(gf, attn_s);
            cur = cur ? ggml_concat(ctx0, cur, attn_s, 1) : attn_s;
        }
    } else {
        ggml_tensor * kq_mask = inp->get_kq_mask();

        // prepare new kq mask - starts filled with -INFINITY
        ggml_tensor * kq_mask_all = ggml_fill(ctx0, kq_mask, -INFINITY);

        // reshape KQ mask into tensor with rows of size 1:
        // [n_kv, n_batch, 1, n_stream] -> [1, n_kv, n_batch, n_stream]
        kq_mask_all = ggml_view_4d(ctx0, kq_mask_all, 1, kq_mask_all->ne[0], kq_mask_all->ne[1], kq_mask_all->ne[3], kq_mask_all->nb[0], kq_mask_all->nb[1], kq_mask_all->nb[2], 0);

        // reshape top_k indices: [n_top_k, n_batch, 1, n_stream] -> [n_top_k, n_batch, n_stream, 1]
        ggml_tensor * top_k_3d = ggml_view_4d(ctx0, top_k, top_k->ne[0], top_k->ne[1], top_k->ne[3], 1, top_k->nb[1], top_k->nb[2], top_k->ne[3]*top_k->nb[3], 0);

        // prepare zero-filled tensor with rows of size 1: [1, n_top_k, n_batch, n_stream]
        // build from shared 4B zero_f32 via repeat so ggml-alloc frees it after each layer
        // instead of pinning 10x permanent leaf buffers across full-attention layers.
        ggml_tensor * zeros_base = (qsa_inp != nullptr && qsa_inp->zero_f32 != nullptr)
            ? ggml_repeat_4d(ctx0, qsa_inp->zero_f32, 1, top_k_3d->ne[0], top_k_3d->ne[1], top_k_3d->ne[2])
            : ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 1, top_k_3d->ne[0], top_k_3d->ne[1], top_k_3d->ne[2]);
        if (qsa_inp != nullptr && qsa_inp->zero_f32 != nullptr) {
            ggml_build_forward_expand(gf, zeros_base);
        }
        ggml_tensor * zeros = ggml_fill(ctx0, zeros_base, 0.0f);

        // modify KQ mask by unmasking elements that are in top_k indices
        // ggml_set_rows([1, n_kv, n_batch, n_stream], [1, n_top_k, n_batch, n_stream], [n_top_k, n_batch, n_stream, 1])
        ggml_tensor * kq_mask_top_k = ggml_set_rows(ctx0, kq_mask_all, zeros, top_k_3d);

        // reshape to restore the original shape of KQ mask:
        // [1, n_kv, n_batch, n_stream] -> [n_kv, n_batch, 1, n_stream]
        kq_mask_top_k = ggml_view_4d(ctx0, kq_mask_top_k, kq_mask_top_k->ne[1], kq_mask_top_k->ne[2], 1, kq_mask_top_k->ne[3], kq_mask_top_k->nb[2], kq_mask_top_k->nb[3], kq_mask_top_k->nb[3], 0);

        // combine with the original kq mask in-place on kq_mask_all (avoids a second concurrent
        // [n_kv, n_batch] F16 buffer = saves 64 MiB at 32K@u1024 / 64K@u512 / 128K@u256,
        // while keeping HTP_OP_TOP_K_MASK fusion intact).
        kq_mask_top_k = ggml_add_inplace(ctx0, kq_mask_top_k, kq_mask);

        cur = build_attn_mha(q, k, v, nullptr, kq_mask_top_k, nullptr, nullptr, kq_scale, il);
    }
    cb(cur, "kqv_out", il);

    // the rotation is its own inverse, so undo it on the value side of the output
    if (inp->self_v_rot) {
        cur = llama_mul_mat_hadamard(ctx0, cur, inp->self_v_rot);
    }

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn(
        llm_graph_input_attn_kv * inp,
        const llama_memory_hybrid_idx_context * mctx_hyb,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int *                     sections,
        int                       il) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // indexer reads the same block input as q/k/v; no cache or no ratio means dense
    const bool qsa = mctx_hyb->get_idx() != nullptr && hparams.dsv4_compress_ratios[il] > 0;

    ggml_tensor * top_k = qsa ? build_qsa_top_k(mctx_hyb, cur, inp_pos, inp->get_kq_mask(), sections, il) : nullptr;
    ggml_tensor * tk_cap_tail = nullptr;
    if (top_k != nullptr && capture_qsa_topk &&
        (size_t) il < cparams.qsa_topk_capture.size() && cparams.qsa_topk_capture[il]) {
        ggml_tensor * tk_cap = top_k;
        const uint32_t tail_cap = layer_inp_tail_rows;
        if (tail_cap > 0 && top_k->ne[2] == 1 && top_k->ne[3] == 1 &&
            top_k->ne[1] == n_tokens && top_k->ne[1] > (int64_t) tail_cap) {
            const size_t row0 = (size_t) (top_k->ne[1] - (int64_t) tail_cap);
            tk_cap = ggml_cont(ctx0, ggml_view_2d(ctx0, top_k, top_k->ne[0], (int64_t) tail_cap, top_k->nb[1], row0 * top_k->nb[1]));
            tk_cap_tail = tk_cap;
        }
        // Do not expand top_k eagerly before Q/K/V: build_attn_qsa() expands top_k
        // right before TOP_K_MASK so the block-pick subgraph stays strictly adjacent
        // for fused HTP_TOP_K_MASK_EMIT_TOPK on captured QSA layers.
        res->t_qsa_topk[il] = tk_cap;
    }

    // Qwen3Next uses a single Q projection that outputs query + gate
    ggml_tensor * Qcur_full = build_lora_mm(model.layers[il].wq, cur, model.layers[il].wq_s); // [ (n_embd_head * 2) * n_head, n_tokens ]
    cb(Qcur_full, "Qcur_full", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    cb(Qcur, "Qcur_reshaped", il);

    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    ggml_tensor * Kcur = build_lora_mm(model.layers[il].wk, cur, model.layers[il].wk_s);
    cb(Kcur, "Kcur", il);

    ggml_tensor * Vcur = build_lora_mm(model.layers[il].wv, cur, model.layers[il].wv_s);
    cb(Vcur, "Vcur", il);

    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
        ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cb(gate, "gate_reshaped", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    // Apply IMRoPE
    Qcur = ggml_rope_multi(
            ctx0, Qcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow
            );

    Kcur = ggml_rope_multi(
            ctx0, Kcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow
            );

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    if (top_k) {
        cur = build_attn_qsa(inp, Qcur, Kcur, Vcur, top_k, kq_scale, il);
        if (tk_cap_tail != nullptr) {
            ggml_build_forward_expand(gf, tk_cap_tail);
        }
    } else {
        cur = build_attn(inp,
                    nullptr, nullptr, nullptr,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    }
    cb(cur, "attn_pregate", il);

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);

    cur = ggml_mul(ctx0, cur, gate_sigmoid);
    cb(cur, "attn_gated", il);

    cur = build_lora_mm(model.layers[il].wo, cur, model.layers[il].wo_s);
    cb(cur, "attn_output", il);

    return cur;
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
        if (slots && slots->physical_engram() != bool(gathered)) return false;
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
    auto ple_inp = std::make_unique<llm_graph_input_ple>(moe_slots,
            static_cast<const llama_model_qwen4exp &>(model), mctx_hyb->get_attn(),
            sync_prefetch, mcfg.qwen4_ple_prefetch);

    if (moe_slots && moe_slots->physical_engram()) {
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
