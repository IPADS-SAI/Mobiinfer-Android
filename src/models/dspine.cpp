#include "dspine-internal.h"

#include "llama-ext.h"
#include "llama-impl.h"

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace llama_dspine_detail {

bool dspine_same_htp_dev(const ggml_tensor * a, const ggml_tensor * b) {
    auto htp_dev_name = [](const ggml_tensor * t) -> const char * {
        if (!t || !t->buffer) return nullptr;
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(t->buffer);
        ggml_backend_dev_t dev = buft ? ggml_backend_buft_get_device(buft) : nullptr;
        const char * name = dev ? ggml_backend_dev_name(dev) : nullptr;
        return (name != nullptr && std::strncmp(name, "HTP", 3) == 0) ? name : nullptr;
    };
    const char * na = htp_dev_name(a);
    const char * nb = htp_dev_name(b);
    return na != nullptr && nb != nullptr && std::strcmp(na, nb) == 0;
}

int32_t resolve_dspine_gdn_lid0(const std::vector<int32_t> & gdn_target_layers) {
    for (int32_t lid : gdn_target_layers) {
        if (lid >= 0) {
            return lid;
        }
    }
    return 34;
}

bool dspine_model_uses_gdn(const llama_model & model) {
    for (int32_t m : model.dspine.gdn_modes) {
        if (m > 0) {
            return true;
        }
    }
    return false;
}

bool dspine_tensor_is_htp_dev(const ggml_tensor * t) {
    if (!t || !t->buffer) {
        return false;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(t->buffer);
    ggml_backend_dev_t dev = buft ? ggml_backend_buft_get_device(buft) : nullptr;
    const char * name = dev ? ggml_backend_dev_name(dev) : nullptr;
    return name != nullptr && std::strncmp(name, "HTP", 3) == 0;
}

} // namespace llama_dspine_detail

using namespace llama_dspine_detail;

namespace {

void ensure_dspine_env_loaded(llama_dspine_step_state & st) {
    if (!st.env_cfg.loaded) {
        st.env_cfg = llama_dspine_env_config::from_env();
    }
}

} // namespace

void llama_model_dspine::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);

    ml.get_key(LLM_KV_DFLASH_BLOCK_SIZE,       hparams.dflash_block_size,       false);
    ml.get_key(LLM_KV_DFLASH_CONV_KERNEL_SIZE, hparams.dflash_conv_kernel_size, false);
    ml.get_key(LLM_KV_DFLASH_CONV_GROUP_SIZE,  hparams.dflash_conv_group_size,  false);
    ml.get_key(LLM_KV_DFLASH_SELECTOR_RANK,    hparams.dflash_selector_rank,    false);
    if (!ml.get_key(LLM_KV_DSPINE_SELECTOR_TOP_K, hparams.dflash_selector_top_k, false)) {
        ml.get_key(LLM_KV_DFLASH_SELECTOR_TOP_K,  hparams.dflash_selector_top_k, false);
    }

    {
        std::string mt_type_str;
        if (ml.get_key(LLM_KV_DSPINE_MINITAIL_TYPE, mt_type_str, false)) {
            if (mt_type_str == "gru") {
                hparams.dspine_minitail_type = LLAMA_DSPINE_MINITAIL_TYPE_GRU;
            } else if (mt_type_str.empty() || mt_type_str == "none") {
                hparams.dspine_minitail_type = LLAMA_DSPINE_MINITAIL_TYPE_NONE;
            } else {
                throw std::runtime_error("Unsupported dspine.minitail.type: '" + mt_type_str + "'");
            }
        }
        ml.get_key(LLM_KV_DSPINE_MINITAIL_DIM,   hparams.dspine_minitail_dim,   false);
        ml.get_key(LLM_KV_DSPINE_MINITAIL_TOP_K, hparams.dspine_minitail_top_k, false);
    }

    if (hparams.dflash_block_size == 0) {
        hparams.dflash_block_size = 8;
    }
    if (hparams.dflash_conv_kernel_size == 0) {
        hparams.dflash_conv_kernel_size = 2;
    }
    if (hparams.dflash_conv_group_size == 0) {
        hparams.dflash_conv_group_size = 16;
    }

    hparams.dspine_bridge_hops = UINT32_MAX;
    hparams.dspine_tail_steps  = UINT32_MAX;
    ml.get_key(LLM_KV_DSPINE_BRIDGE_HOPS,            hparams.dspine_bridge_hops,            false);
    ml.get_key(LLM_KV_DSPINE_TAIL_STEPS,             hparams.dspine_tail_steps,             false);
    ml.get_key(LLM_KV_DSPINE_AUX_FUSION_RANK,        hparams.dspine_aux_fusion_rank,        false);
    ml.get_key(LLM_KV_DSPINE_CTX_SLOT_RANK,          hparams.dspine_ctx_slot_rank,          false);
    ml.get_key(LLM_KV_DSPINE_QSP_CORE_K,             hparams.dspine_qsp_core_k,             false);
    ml.get_key(LLM_KV_DSPINE_QSP_NUM_CLUSTERS,       hparams.dspine_qsp_num_clusters,       false);
    ml.get_key(LLM_KV_DSPINE_QSP_CLUSTER_CAP,        hparams.dspine_qsp_cluster_cap,        false);
    ml.get_key(LLM_KV_DSPINE_QSP_TOP_CLUSTERS,       hparams.dspine_qsp_top_clusters,       false);
    ml.get_key(LLM_KV_DSPINE_QSP_TRANSLATOR_RANK,    hparams.dspine_qsp_translator_rank,    false);
    ml.get_key(LLM_KV_DSPINE_QSP_SPINE_DIM,          hparams.dspine_qsp_spine_dim,          false);
    ml.get_key(LLM_KV_DSPINE_QSP_NUM_HEADS,          hparams.dspine_qsp_num_heads,          false);
    ml.get_key(LLM_KV_DSPINE_TAIL_INTERMEDIATE_SIZE, hparams.dspine_tail_intermediate_size, false);
    ml.get_key(LLM_KV_DSPINE_TAIL_NUM_HEADS,         hparams.dspine_tail_num_heads,         false);
    ml.get_key(LLM_KV_DSPINE_PASS1_TOPK_CAND,        hparams.dspine_pass1_topk_cand,        false);
    ml.get_key(LLM_KV_DSPINE_K_SEL,                  hparams.dspine_k_sel,                  false);
    ml.get_key(LLM_KV_DSPINE_W_LOC,                  hparams.dspine_w_loc,                  false);

    if (!ml.get_arr(LLM_KV_TARGET_LAYERS, target_layer_ids, false)) {
        throw std::runtime_error("DSpine2 model requires 'dspine.target_layers' in GGUF metadata");
    }
    if (!ml.get_arr(LLM_KV_DSPINE_QSA_TARGET_LAYERS, dspine.qsa_target_layers, false)) {
        throw std::runtime_error("DSpine2 model requires 'dspine.qsa_target_layers' in GGUF metadata");
    }
    if (!ml.get_arr(LLM_KV_DSPINE_GDN_TARGET_LAYERS, dspine.gdn_target_layers, false)) {
        dspine.gdn_target_layers.assign(hparams.n_layer, -1);
    }
    if (!ml.get_arr(LLM_KV_DSPINE_GDN_MODES, dspine.gdn_modes, false)) {
        dspine.gdn_modes.assign(hparams.n_layer, 0);
    }

    if (dspine.qsa_target_layers.size() != hparams.n_layer ||
        dspine.gdn_target_layers.size() != hparams.n_layer ||
        dspine.gdn_modes.size()         != hparams.n_layer) {
        throw std::runtime_error("DSpine2 per-layer target maps must match block_count");
    }

    if (hparams.n_layer == 0 || hparams.n_layer > 5) {
        throw std::runtime_error("DSpine2 / CLSM-DFlash supports 1..5 layers");
    }

    LLAMA_LOG_INFO("%s: DSpine2/CLSM-DFlash block_size = %u (proposals = %u), n_layer = %u, k_sel = %u, w_loc = %u, sel_rank = %u, sel_topk = %u, minitail = %s (dim=%u, top_k=%u)\n",
            __func__, hparams.dflash_block_size, hparams.dflash_block_size - 1,
            hparams.n_layer, hparams.dspine_k_sel, hparams.dspine_w_loc,
            hparams.dflash_selector_rank, hparams.dflash_selector_top_k,
            hparams.dspine_minitail_type == LLAMA_DSPINE_MINITAIL_TYPE_GRU ? "gru" : "none",
            hparams.dspine_minitail_dim, hparams.dspine_minitail_top_k);

    type = LLM_TYPE_UNKNOWN;
}

void llama_model_dspine::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t n_aux        = (int64_t) target_layer_ids.size();
    const int64_t n_proposals  = (int64_t) hparams.dflash_block_size - 1;
    const int64_t n_tail_slots = n_proposals - 1;
    const int64_t aux_rank     = (int64_t) hparams.dspine_aux_fusion_rank;
    const int64_t slot_rank    = (int64_t) hparams.dspine_ctx_slot_rank;
    const int64_t core_k       = (int64_t) hparams.dspine_qsp_core_k;
    const int64_t n_clusters   = (int64_t) hparams.dspine_qsp_num_clusters;
    const int64_t cluster_cap  = (int64_t) hparams.dspine_qsp_cluster_cap;
    const int64_t trans_rank   = (int64_t) hparams.dspine_qsp_translator_rank;
    const int64_t spine_dim    = (int64_t) hparams.dspine_qsp_spine_dim;
    const int64_t tail_ff      = (int64_t) hparams.dspine_tail_intermediate_size;
    const int64_t conv_kernel  = (int64_t) hparams.dflash_conv_kernel_size;
    const int64_t conv_groups  = n_embd / (int64_t) hparams.dflash_conv_group_size;
    const int64_t conv_proj_d  = 2 * conv_kernel * conv_groups;

    // Resolve bridge hops and tail steps before create_tensor() so llama_model_base::create_tensor()
    // can place dspine_shortlist.ids on host CPU when tail_steps == 0 (zero-overhead CLSM-DFlash path).
    const int64_t n_hops = (hparams.dspine_bridge_hops != UINT32_MAX)
            ? (int64_t) hparams.dspine_bridge_hops
            : (ml.get_tensor_meta("bridge_core_ids") != nullptr ? (n_layer - 1) : 0);
    const int64_t tail_steps = (hparams.dspine_tail_steps != UINT32_MAX)
            ? (int64_t) hparams.dspine_tail_steps
            : (ml.get_tensor_meta("tail_h_norm.weight") != nullptr ? n_proposals : 0);
    hparams.dspine_bridge_hops = (uint32_t) std::max<int64_t>(0, n_hops);
    hparams.dspine_tail_steps  = (uint32_t) std::max<int64_t>(0, tail_steps);

    // Resolve MiniTail activation before creating output.weight so CPU-only runs keep output.weight
    // in plain host CPU layout (zero-copy row dots instead of opaque CPU_REPACK).
    const struct ggml_tensor * mt_meta = ml.get_tensor_meta("minitail.h_proj.weight");
    if (hparams.dspine_minitail_type == LLAMA_DSPINE_MINITAIL_TYPE_GRU && mt_meta == nullptr) {
        throw std::runtime_error("DSpine2 dspine.minitail.type='gru' requires 'minitail.h_proj.weight'");
    }
    std::string mt_type_kv;
    const bool mt_type_explicit = ml.get_key(LLM_KV_DSPINE_MINITAIL_TYPE, mt_type_kv, false);
    const bool load_minitail = (mt_meta != nullptr) &&
            (hparams.dspine_minitail_type == LLAMA_DSPINE_MINITAIL_TYPE_GRU || !mt_type_explicit);
    if (load_minitail) {
        hparams.dspine_minitail_type = LLAMA_DSPINE_MINITAIL_TYPE_GRU;
    }

    // Optional dedicated / shortlist Pass-1 LM head (shares target lm_head when absent)
    const struct ggml_tensor * sl_meta = ml.get_tensor_meta("dspine_shortlist.ids");
    if (sl_meta != nullptr) {
        if (sl_meta->type != GGML_TYPE_I32 || sl_meta->ne[0] <= 0 || sl_meta->ne[0] > n_vocab) {
            throw std::runtime_error("DSpine2 dspine_shortlist.ids must be 1D I32 with 1 <= ne[0] <= n_vocab");
        }
        const int64_t n_sl = sl_meta->ne[0];
        dspine.shortlist_ids = create_tensor(tn(LLM_TENSOR_DSPINE_SHORTLIST_IDS, "ids"), { n_sl }, 0);
        output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_sl }, 0);
        LLAMA_LOG_INFO("%s: DSpine2/CLSM-DFlash shortlist Pass-1 head: %lld / %lld vocab\n", __func__,
                (long long) n_sl, (long long) n_vocab);
    } else if (ml.get_tensor_meta("output.weight") != nullptr) {
        output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab }, 0);
    }

    // Optional DFlash2 rank-R Markov Selector (codebooks stay on host CPU; hidden_proj on draft device)
    const struct ggml_tensor * sel_meta = ml.get_tensor_meta("selector_hidden.weight");
    if (sel_meta != nullptr) {
        if (hparams.dflash_selector_rank == 0) {
            hparams.dflash_selector_rank = (uint32_t) sel_meta->ne[1];
        }
        if (hparams.dflash_selector_top_k == 0) {
            hparams.dflash_selector_top_k = 16;
        }
        const int64_t sel_rank = (int64_t) hparams.dflash_selector_rank;
        dflash_selector_prev   = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_PREV,   "weight"), { sel_rank, n_vocab }, 0);
        dflash_selector_next   = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_NEXT,   "weight"), { sel_rank, n_vocab }, 0);
        dflash_selector_hidden = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_HIDDEN, "weight"), { n_embd, sel_rank }, 0);
        if (ml.get_tensor_meta("selector_decay_logit") != nullptr) {
            dflash_selector_decay = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_DECAY), { sel_rank }, 0);
        }
        LLAMA_LOG_INFO("%s: CLSM-DFlash Markov Selector loaded: rank = %u, top_k = %u, prefix_recurrent = %s\n",
                __func__, hparams.dflash_selector_rank, hparams.dflash_selector_top_k,
                dflash_selector_decay != nullptr ? "on" : "off");
    }

    // Optional CLSM-DFlash MiniTail-GRU reranker (ALL CPU host RAM — 0 MiB HTP0 ION;
    // supports both Pure MiniTail without Markov tables and Hybrid MiniTail + Markov)
    if (load_minitail) {
        if (hparams.dspine_minitail_dim == 0) {
            hparams.dspine_minitail_dim = (uint32_t) mt_meta->ne[1];
        }
        if (hparams.dspine_minitail_top_k == 0) {
            hparams.dspine_minitail_top_k = 32;
        }
        const int64_t d_mt = (int64_t) hparams.dspine_minitail_dim;
        dspine.minitail_h_proj   = create_tensor(tn(LLM_TENSOR_DSPINE_MINITAIL_H_PROJ,   "weight"), { n_embd, d_mt },     0);
        dspine.minitail_emb_proj = create_tensor(tn(LLM_TENSOR_DSPINE_MINITAIL_EMB_PROJ, "weight"), { n_embd, d_mt },     0);
        dspine.minitail_in_norm  = create_tensor(tn(LLM_TENSOR_DSPINE_MINITAIL_IN_NORM,  "weight"), { d_mt },             0);
        dspine.minitail_gru_ih_w = create_tensor(tn(LLM_TENSOR_DSPINE_MINITAIL_GRU_IH,   "weight"), { d_mt, 3 * d_mt },   0);
        dspine.minitail_gru_ih_b = create_tensor(tn(LLM_TENSOR_DSPINE_MINITAIL_GRU_IH,   "bias"),   { 3 * d_mt },         0);
        dspine.minitail_gru_hh_w = create_tensor(tn(LLM_TENSOR_DSPINE_MINITAIL_GRU_HH,   "weight"), { d_mt, 3 * d_mt },   0);
        dspine.minitail_gru_hh_b = create_tensor(tn(LLM_TENSOR_DSPINE_MINITAIL_GRU_HH,   "bias"),   { 3 * d_mt },         0);
        dspine.minitail_out_norm = create_tensor(tn(LLM_TENSOR_DSPINE_MINITAIL_OUT_NORM, "weight"), { d_mt },             0);
        dspine.minitail_out_proj = create_tensor(tn(LLM_TENSOR_DSPINE_MINITAIL_OUT_PROJ, "weight"), { d_mt, n_embd },     0);
        dspine.minitail_alpha    = create_tensor(tn(LLM_TENSOR_DSPINE_MINITAIL_ALPHA),              { 1 },                0);
        LLAMA_LOG_INFO("%s: CLSM-DFlash MiniTail-GRU loaded: dim = %u, top_k = %u, mode = %s (CPU host RAM, 0 MiB ION)\n",
                __func__, hparams.dspine_minitail_dim, hparams.dspine_minitail_top_k,
                dflash_selector_hidden != nullptr ? "hybrid" : "pure");
    }

    // Entry & 5-layer target context conditioning
    dspine.aux_fusion_norm = create_tensor(tn(LLM_TENSOR_DSPINE_AUX_FUSION_NORM, "weight"), { n_embd, n_aux }, 0);
    dspine.aux_fusion_down = create_tensor(tn(LLM_TENSOR_DSPINE_AUX_FUSION_DOWN, "weight"), { n_embd * n_aux, aux_rank }, 0);
    dspine.aux_fusion_up   = create_tensor(tn(LLM_TENSOR_DSPINE_AUX_FUSION_UP,   "weight"), { aux_rank, n_embd }, 0);

    dspine.mtp_slot0_enorm   = create_tensor(tn(LLM_TENSOR_DSPINE_MTP_SLOT0_ENORM,   "weight"), { n_embd }, 0);
    dspine.mtp_slot0_hnorm   = create_tensor(tn(LLM_TENSOR_DSPINE_MTP_SLOT0_HNORM,   "weight"), { n_embd }, 0);
    dspine.mtp_slot0_eh_proj = create_tensor(tn(LLM_TENSOR_DSPINE_MTP_SLOT0_EH_PROJ, "weight"), { 2 * n_embd, n_embd }, 0);
    dspine.mtp_slot0_gate    = create_tensor(tn(LLM_TENSOR_DSPINE_MTP_SLOT0_GATE),              { n_embd }, 0);

    dspine.slot_init_enorm = create_tensor(tn(LLM_TENSOR_DSPINE_SLOT_INIT_ENORM, "weight"), { n_embd }, 0);
    dspine.slot_init_hnorm = create_tensor(tn(LLM_TENSOR_DSPINE_SLOT_INIT_HNORM, "weight"), { n_embd }, 0);
    dspine.slot_init_down  = create_tensor(tn(LLM_TENSOR_DSPINE_SLOT_INIT_DOWN,  "weight"), { 2 * n_embd, n_tail_slots * slot_rank }, 0);
    dspine.slot_init_up    = create_tensor(tn(LLM_TENSOR_DSPINE_SLOT_INIT_UP,    "weight"), { slot_rank, n_embd, n_tail_slots }, 0);
    dspine.slot_init_embed = create_tensor(tn(LLM_TENSOR_DSPINE_SLOT_INIT_EMBED),           { n_embd, n_tail_slots }, 0);

    fc                          = create_tensor(tn(LLM_TENSOR_FC,              "weight"), { (n_aux + 1) * n_embd, n_embd }, 0);
    output_norm_enc             = create_tensor(tn(LLM_TENSOR_ENC_OUTPUT_NORM, "weight"), { n_embd }, 0);
    dspine.layer_fusion_weights = create_tensor(tn(LLM_TENSOR_DSPINE_LAYER_FUSION_WEIGHTS), { n_aux + 1, n_layer }, 0);
    output_norm                 = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,     "weight"), { n_embd }, 0);

    // Per-layer decoder & CLSM reader weights
    const bool minimal_spine_mode = (n_hops > 0 && ml.get_tensor_meta("bridge_cluster_tok_ids") == nullptr);
    int64_t    n_minimal_hops     = 0;
    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];
        auto & dl    = layer.dspine;

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), { n_embd }, 0);
        layer.ffn_norm  = create_tensor(tn(LLM_TENSOR_FFN_NORM,  "weight", i), { n_embd }, 0);

        dl.ctx_inject_proj = create_tensor(tn(LLM_TENSOR_DSPINE_CTX_INJECT_PROJ, "weight", i), { n_embd, n_embd }, 0);
        dl.ctx_inject_gate = create_tensor(tn(LLM_TENSOR_DSPINE_CTX_INJECT_GATE, i),           { n_embd }, 0);

        layer.dflash_attn_conv_base = create_tensor(tn(LLM_TENSOR_DFLASH_ATTN_CONV_BASE, i),           { n_embd, conv_kernel, 2 }, 0);
        layer.dflash_attn_conv_proj = create_tensor(tn(LLM_TENSOR_DFLASH_ATTN_CONV_PROJ, "weight", i), { n_embd, conv_proj_d }, 0);
        layer.dflash_ffn_conv_base  = create_tensor(tn(LLM_TENSOR_DFLASH_FFN_CONV_BASE,  i),           { n_embd, conv_kernel, 2 }, 0);
        layer.dflash_ffn_conv_proj  = create_tensor(tn(LLM_TENSOR_DFLASH_FFN_CONV_PROJ,  "weight", i), { n_embd, conv_proj_d }, 0);

        layer.wq          = create_tensor(tn(LLM_TENSOR_ATTN_Q,      "weight", i), { n_embd, n_embd_head_k * n_head * 2 }, 0);
        layer.wk          = create_tensor(tn(LLM_TENSOR_ATTN_K,      "weight", i), { n_embd, n_embd_k_gqa }, 0);
        layer.wv          = create_tensor(tn(LLM_TENSOR_ATTN_V,      "weight", i), { n_embd, n_embd_v_gqa }, 0);
        layer.wo          = create_tensor(tn(LLM_TENSOR_ATTN_OUT,    "weight", i), { n_embd_head_k * n_head, n_embd }, 0);
        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), { n_embd_head_k }, 0);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), { n_embd_head_k }, 0);
        layer.attn_sinks  = create_tensor(tn(LLM_TENSOR_ATTN_SINKS,  "weight", i), { n_head }, 0);

        dl.qsa_q_scale     = create_tensor(tn(LLM_TENSOR_DSPINE_QSA_Q_SCALE, i),               { n_embd_head_k, n_head }, 0);
        dl.qsa_oadapt_down = create_tensor(tn(LLM_TENSOR_DSPINE_QSA_OADAPT_DOWN, "weight", i), { n_embd, 256 }, 0);
        dl.qsa_oadapt_up   = create_tensor(tn(LLM_TENSOR_DSPINE_QSA_OADAPT_UP,   "weight", i), { 256, n_embd }, 0);

        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), { n_embd, n_ff }, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), { n_embd, n_ff }, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), { n_ff, n_embd }, 0);

        const int32_t gmode = dspine.gdn_modes[i];
        if (gmode > 0) {
            constexpr int64_t gdn_k_dim   = 16 * 128;
            constexpr int64_t gdn_v_dim   = 32 * 128;
            constexpr int64_t gdn_v_heads = 32;
            constexpr int64_t gdn_hd      = 128;
            constexpr int64_t gdn_conv_k  = 4;
            constexpr int64_t clsm_rank   = 128;

            dl.gdn_q_proj    = create_tensor(tn(LLM_TENSOR_DSPINE_GDN_Q_PROJ,    "weight", i), { n_embd, gdn_k_dim }, 0);
            dl.gdn_conv_q    = create_tensor(tn(LLM_TENSOR_DSPINE_GDN_CONV_Q,    i),           { gdn_conv_k, gdn_k_dim }, 0);
            dl.gdn_in_proj_z = create_tensor(tn(LLM_TENSOR_DSPINE_GDN_IN_PROJ_Z, "weight", i), { n_embd, gdn_v_dim }, 0);
            dl.gdn_norm      = create_tensor(tn(LLM_TENSOR_DSPINE_GDN_NORM,      "weight", i), { gdn_hd }, 0);
            dl.gdn_out_proj  = create_tensor(tn(LLM_TENSOR_DSPINE_GDN_OUT_PROJ,  "weight", i), { gdn_v_dim, n_embd }, 0);

            if (gmode == 2) {
                dl.gdn_kv_proj   = create_tensor(tn(LLM_TENSOR_DSPINE_GDN_KV_PROJ,   "weight", i), { n_embd, gdn_k_dim + gdn_v_dim }, 0);
                dl.gdn_conv_kv   = create_tensor(tn(LLM_TENSOR_DSPINE_GDN_CONV_KV,   i),           { gdn_conv_k, gdn_k_dim + gdn_v_dim }, 0);
                dl.gdn_in_proj_a = create_tensor(tn(LLM_TENSOR_DSPINE_GDN_IN_PROJ_A, "weight", i), { n_embd, gdn_v_heads }, 0);
                dl.gdn_in_proj_b = create_tensor(tn(LLM_TENSOR_DSPINE_GDN_IN_PROJ_B, "weight", i), { n_embd, gdn_v_heads }, 0);
                dl.gdn_dt_bias   = create_tensor(tn(LLM_TENSOR_DSPINE_GDN_DT_BIAS,   i),           { gdn_v_heads }, 0);
                dl.gdn_a         = create_tensor(tn(LLM_TENSOR_DSPINE_GDN_A,         i),           { gdn_v_heads }, 0);
            }

            dl.clsm_base_scale = create_tensor(tn(LLM_TENSOR_DSPINE_CLSM_BASE_SCALE, i),           { n_embd }, 0);
            dl.clsm_h_down     = create_tensor(tn(LLM_TENSOR_DSPINE_CLSM_H_DOWN,     "weight", i), { n_embd, clsm_rank }, TENSOR_NOT_REQUIRED);
            dl.clsm_s_down     = create_tensor(tn(LLM_TENSOR_DSPINE_CLSM_S_DOWN,     "weight", i), { 2 * n_head, clsm_rank }, TENSOR_NOT_REQUIRED);
            dl.clsm_s_down_b   = create_tensor(tn(LLM_TENSOR_DSPINE_CLSM_S_DOWN,     "bias",   i), { clsm_rank }, TENSOR_NOT_REQUIRED);
            dl.clsm_gate_up    = create_tensor(tn(LLM_TENSOR_DSPINE_CLSM_GATE_UP,    "weight", i), { clsm_rank, n_embd }, TENSOR_NOT_REQUIRED);
        }

        const bool layer_has_bridge = minimal_spine_mode
                ? (ml.get_tensor_meta(tn(LLM_TENSOR_DSPINE_BRIDGE_READ_NORM, "weight", i).str().c_str()) != nullptr)
                : (i < n_hops);
        if (layer_has_bridge) {
            if (minimal_spine_mode) {
                ++n_minimal_hops;
            }
            dl.bridge_read_norm  = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_READ_NORM,  "weight", i), { n_embd }, 0);
            dl.bridge_read_gate  = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_READ_GATE,  "weight", i), { n_embd, trans_rank }, 0);
            dl.bridge_read_down  = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_READ_DOWN,  "weight", i), { n_embd, trans_rank }, 0);
            dl.bridge_read_up    = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_READ_UP,    "weight", i), { trans_rank, n_embd }, 0);
            dl.bridge_emb_norm   = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_EMB_NORM,   "weight", i), { n_embd }, 0);
            dl.bridge_state_norm = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_STATE_NORM, "weight", i), { n_embd }, 0);
            dl.bridge_write_proj = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_WRITE_PROJ, "weight", i), { spine_dim, n_embd }, 0);
            if (!minimal_spine_mode) {
                dl.bridge_router     = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_ROUTER,     "weight", i), { n_embd, n_clusters }, 0);
                dl.bridge_ctx_mod    = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_CTX_MOD,    "weight", i), { n_embd, spine_dim }, 0);
                dl.bridge_steer_e    = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_STEER_E,    "weight", i), { n_embd, spine_dim }, 0);
                dl.bridge_steer_out  = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_STEER_OUT,  "weight", i), { 2 * spine_dim, n_embd }, 0);
            }
        }
    }

    if (n_hops > 0) {
        if (minimal_spine_mode && n_minimal_hops > n_hops) {
            throw std::runtime_error(format(
                    "dspine minimal_spine per-layer bridge count (%" PRId64 ") exceeds dspine.bridge.hops (%" PRId64 ")",
                    n_minimal_hops, n_hops));
        }
        dspine.bridge_core_ids       = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_CORE_IDS),       { core_k }, 0);
        dspine.bridge_pfx_q          = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_PFX_Q, "weight"), { n_embd, spine_dim }, 0);
        dspine.bridge_pfx_k          = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_PFX_K, "weight"), { n_embd, spine_dim }, 0);
        dspine.bridge_pfx_v          = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_PFX_V, "weight"), { n_embd, spine_dim }, 0);
        dspine.bridge_raw_inv_temp   = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_RAW_INV_TEMP),   { n_hops }, 0);
        dspine.bridge_read_res_scale = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_READ_RES_SCALE), { n_hops }, 0);
        dspine.bridge_write_scale    = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_WRITE_SCALE),    { n_hops }, 0);
        if (!minimal_spine_mode) {
            dspine.bridge_cluster_toks   = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_CLUSTER_TOKS),   { cluster_cap, n_clusters }, 0);
            dspine.bridge_cluster_mask   = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_CLUSTER_MASK),   { cluster_cap, n_clusters }, 0);
            dspine.bridge_adj_v          = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_ADJ_V, "weight"), { n_embd, spine_dim }, 0);
            dspine.bridge_gate_q         = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_GATE_Q, "weight"), { n_embd, spine_dim }, 0);
            dspine.bridge_gate_e         = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_GATE_E, "weight"), { n_embd, spine_dim }, 0);
            dspine.bridge_gate_biases    = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_GATE_BIASES),    { spine_dim, n_hops }, 0);
            if (n_hops > 1) {
                dspine.bridge_rec_biases = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_REC_BIASES),     { spine_dim, n_hops - 1 }, 0);
            }
            dspine.bridge_steer_scale    = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_STEER_SCALE),    { n_hops }, 0);
            dspine.bridge_innov_norm     = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_INNOV_NORM, "weight"), { n_embd }, 0);
            dspine.bridge_spine_norm     = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_SPINE_NORM, "weight"), { spine_dim }, 0);
            dspine.bridge_innov_down     = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_INNOV_DOWN, "weight"), { n_embd + spine_dim, trans_rank }, 0);
            dspine.bridge_innov_up       = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_INNOV_UP,   "weight"), { trans_rank, n_embd }, 0);
        }
    }

    if (tail_steps > 0) {
        const bool tail_has_lm  = (ml.get_tensor_meta("tail_lm_norm.weight") != nullptr);
        const bool tail_has_pfx = (ml.get_tensor_meta("tail_pfx_q.weight")   != nullptr);
        const int64_t tail_in_dim = (tail_has_lm ? 3 : 2) * n_embd;
        dspine.tail_h_norm     = create_tensor(tn(LLM_TENSOR_DSPINE_TAIL_H_NORM,     "weight"), { n_embd }, 0);
        dspine.tail_embed_norm = create_tensor(tn(LLM_TENSOR_DSPINE_TAIL_EMBED_NORM, "weight"), { n_embd }, 0);
        if (tail_has_lm) {
            dspine.tail_lm_norm = create_tensor(tn(LLM_TENSOR_DSPINE_TAIL_LM_NORM,   "weight"), { n_embd }, 0);
        }
        dspine.tail_gate_proj  = create_tensor(tn(LLM_TENSOR_DSPINE_TAIL_GATE_PROJ,  "weight"), { tail_in_dim, tail_ff }, 0);
        dspine.tail_up_proj    = create_tensor(tn(LLM_TENSOR_DSPINE_TAIL_UP_PROJ,    "weight"), { tail_in_dim, tail_ff }, 0);
        dspine.tail_down_proj  = create_tensor(tn(LLM_TENSOR_DSPINE_TAIL_DOWN_PROJ,  "weight"), { tail_ff, n_embd }, 0);
        if (tail_has_pfx) {
            dspine.tail_pfx_norm = create_tensor(tn(LLM_TENSOR_DSPINE_TAIL_PFX_NORM, "weight"), { n_embd }, 0);
            dspine.tail_pfx_q    = create_tensor(tn(LLM_TENSOR_DSPINE_TAIL_PFX_Q,    "weight"), { n_embd, n_embd }, 0);
            dspine.tail_pfx_k    = create_tensor(tn(LLM_TENSOR_DSPINE_TAIL_PFX_K,    "weight"), { n_embd, n_embd }, 0);
            dspine.tail_pfx_v    = create_tensor(tn(LLM_TENSOR_DSPINE_TAIL_PFX_V,    "weight"), { n_embd, n_embd }, 0);
            dspine.tail_pfx_o    = create_tensor(tn(LLM_TENSOR_DSPINE_TAIL_PFX_O,    "weight"), { n_embd, n_embd }, 0);
        }
    }

    LLAMA_LOG_INFO("%s: DSpine2/CLSM-DFlash config: n_layer = %lld, bridge_hops = %lld, tail_steps = %lld, selector = %s, minitail = %s\n",
            __func__, (long long) n_layer, (long long) n_hops, (long long) tail_steps,
            dflash_selector_hidden != nullptr ? "on" : "off",
            dspine.minitail_h_proj != nullptr ? "gru" : "off");
}

std::unique_ptr<llm_graph_context> llama_model_dspine::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}

// ===========================================================================
// Public C++ API (declared in llama-ext.h)
// ===========================================================================

bool llama_model_is_dspine(const struct llama_model * model) {
    return model != nullptr && model->arch == LLM_ARCH_DSPINE;
}

bool llama_model_dspine_has_minitail(const struct llama_model * model) {
    return llama_model_is_dspine(model) &&
           model->hparams.dspine_minitail_type == LLAMA_DSPINE_MINITAIL_TYPE_GRU &&
           model->dspine.minitail_h_proj   != nullptr &&
           model->dspine.minitail_emb_proj != nullptr &&
           model->dspine.minitail_in_norm  != nullptr &&
           model->dspine.minitail_gru_ih_w != nullptr &&
           model->dspine.minitail_gru_ih_b != nullptr &&
           model->dspine.minitail_gru_hh_w != nullptr &&
           model->dspine.minitail_gru_hh_b != nullptr &&
           model->dspine.minitail_out_norm != nullptr &&
           model->dspine.minitail_out_proj != nullptr &&
           model->dspine.minitail_alpha    != nullptr;
}

bool llama_model_dspine_has_selector(const struct llama_model * model) {
    const bool has_markov = llama_model_is_dspine(model) &&
                            model->dflash_selector_hidden != nullptr &&
                            model->dflash_selector_prev != nullptr &&
                            model->dflash_selector_next != nullptr;
    return has_markov || llama_model_dspine_has_minitail(model);
}

int32_t llama_model_dspine_num_proposals(const struct llama_model * model) {
    if (!llama_model_is_dspine(model)) {
        return 0;
    }
    return std::max<int32_t>(1, (int32_t) model->hparams.dflash_block_size - 1);
}

const int32_t * llama_model_dspine_qsa_target_layers(const struct llama_model * model, uint32_t * out_n) {
    if (!llama_model_is_dspine(model)) {
        if (out_n) *out_n = 0;
        return nullptr;
    }
    if (out_n) *out_n = (uint32_t) model->dspine.qsa_target_layers.size();
    return model->dspine.qsa_target_layers.data();
}

const int32_t * llama_model_dspine_gdn_target_layers(const struct llama_model * model, uint32_t * out_n) {
    if (!llama_model_is_dspine(model)) {
        if (out_n) *out_n = 0;
        return nullptr;
    }
    if (out_n) *out_n = (uint32_t) model->dspine.gdn_target_layers.size();
    return model->dspine.gdn_target_layers.data();
}

bool llama_context::dspine_ensure_core_cache(const llama_model * model_tgt) {
    auto & st = dspine_step_state;
    const auto & ds = model.dspine;
    const bool need_emb_core_t = (ds.bridge_cluster_toks != nullptr);
    if (!model_tgt || !model_tgt->output || !ds.bridge_core_ids || (need_emb_core_t && !model_tgt->tok_embd)) {
        return false;
    }

    // Determine desired persistent core dtype:
    // - Quantized drafts (e.g. Q4_0) default to Q4_0 (~18 MiB total for lm_core + emb_core_t, or ~9 MiB for minimal_spine)
    // - Full-precision drafts (F16/BF16/F32) default to F16 (~64 MiB total, or ~32 MiB for minimal_spine)
    // - LLAMA_DSPINE_CORE_TYPE=off|f16|q8_0|q4_0 overrides cleanly for A/B benchmarking.
    ensure_dspine_env_loaded(st);
    const ggml_type wq_type = (!model.layers.empty() && model.layers[0].wq) ? model.layers[0].wq->type : GGML_TYPE_F16;
    const bool draft_is_fp = (wq_type == GGML_TYPE_F16 || wq_type == GGML_TYPE_BF16 || wq_type == GGML_TYPE_F32);
    ggml_type want_type = draft_is_fp ? GGML_TYPE_F16 : GGML_TYPE_Q4_0;

    if (st.env_cfg.core_cache_off) {
        if (st.t_lm_core != nullptr || st.core_buf != nullptr) {
            synchronize();
            graph_cache_invalidate();
        }
        st.t_lm_core      = nullptr;
        st.t_emb_core_t   = nullptr;
        st.core_buf.reset();
        st.core_ctx.reset();
        st.core_tgt_model = nullptr;
        st.core_type      = GGML_TYPE_COUNT;
        return false;
    }
    if (st.env_cfg.core_type_ovr != GGML_TYPE_COUNT) {
        want_type = st.env_cfg.core_type_ovr;
    }

    if (st.t_lm_core != nullptr && (!need_emb_core_t || st.t_emb_core_t != nullptr) &&
        st.core_tgt_model == model_tgt && st.core_type == want_type) {
        return true;
    }

    const int64_t t_start = ggml_time_us();
    const int64_t H       = model.hparams.n_embd;
    const int64_t core_k  = ds.bridge_core_ids->ne[0];

    // Materialize lm_core [H, core_k] (and emb_core_t [core_k, H] for full QSP-Bridge only) once via a
    // short-lived local ggml_backend_sched so F32 scratch is freed immediately on return instead of
    // permanently high-water-marking ctx_dft->sched's compute buffer.
    synchronize();

    std::vector<float> lm_host((size_t) H * (size_t) core_k);
    std::vector<float> emb_t_host;
    if (need_emb_core_t) {
        emb_t_host.resize((size_t) core_k * (size_t) H);
    }
    {
        ggml_backend_sched_ptr tmp_sched(ggml_backend_sched_new(
                backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(),
                32, /*parallel=*/ false, /*op_offload=*/ false));
        if (!tmp_sched) {
            LLAMA_LOG_WARN("%s: failed to create temporary scheduler for persistent core tables\n", __func__);
            return false;
        }

        const size_t meta_bytes = ggml_tensor_overhead() * 16 + ggml_graph_overhead_custom(16, false);
        std::vector<uint8_t> meta_buf(meta_bytes);
        ggml_init_params init_p = { meta_buf.size(), meta_buf.data(), /*no_alloc=*/ true };
        ggml_context_ptr tmp_ctx(ggml_init(init_p));
        if (!tmp_ctx) {
            return false;
        }

        ggml_cgraph * gf = ggml_new_graph_custom(tmp_ctx.get(), 16, false);
        ggml_tensor * lm_f32    = ggml_get_rows(tmp_ctx.get(), model_tgt->output, ds.bridge_core_ids); // [H, core_k]
        ggml_set_output(lm_f32);
        ggml_build_forward_expand(gf, lm_f32);

        ggml_tensor * emb_t_f32 = nullptr;
        if (need_emb_core_t) {
            ggml_tensor * src_emb = (st.t_tok_embd_dev != nullptr) ? st.t_tok_embd_dev : model_tgt->tok_embd;
            ggml_tensor * emb_f32 = ggml_get_rows(tmp_ctx.get(), src_emb, ds.bridge_core_ids); // [H, core_k]
            emb_t_f32 = ggml_cont(tmp_ctx.get(), ggml_transpose(tmp_ctx.get(), emb_f32));      // [core_k, H]
            ggml_set_output(emb_t_f32);
            ggml_build_forward_expand(gf, emb_t_f32);
        }

        if (!ggml_backend_sched_alloc_graph(tmp_sched.get(), gf)) {
            LLAMA_LOG_WARN("%s: failed to allocate helper graph for persistent core tables; falling back to per-step gather\n", __func__);
            return false;
        }

        if (backend_cpu != nullptr) {
            auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
            auto * set_n_threads = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
            if (set_n_threads) {
                set_n_threads(backend_cpu, cparams.n_threads);
            }
        }

        const ggml_status status = ggml_backend_sched_graph_compute(tmp_sched.get(), gf);
        ggml_backend_sched_synchronize(tmp_sched.get());
        if (status != GGML_STATUS_SUCCESS) {
            LLAMA_LOG_WARN("%s: helper graph compute failed (%d); falling back to per-step gather\n", __func__, (int) status);
            return false;
        }

        ggml_backend_tensor_get(lm_f32, lm_host.data(), 0, lm_host.size() * sizeof(float));
        if (need_emb_core_t) {
            ggml_backend_tensor_get(emb_t_f32, emb_t_host.data(), 0, emb_t_host.size() * sizeof(float));
        }
    }

    // Allocate persistent device weight tensors on the draft layer-0 backend (auto-repacked on Hexagon HTP)
    ggml_backend_dev_t dev = model.dev_layer(0);
    ggml_backend_buffer_type_t buft = dev
        ? ggml_backend_dev_buffer_type(dev)
        : ((!model.layers.empty() && model.layers[0].wq && model.layers[0].wq->buffer)
            ? ggml_backend_buffer_get_type(model.layers[0].wq->buffer)
            : ggml_backend_cpu_buffer_type());

    if (st.t_lm_core != nullptr || st.core_buf != nullptr) {
        graph_cache_invalidate();
    }
    st.t_lm_core    = nullptr;
    st.t_emb_core_t = nullptr;
    st.core_buf.reset();
    st.core_ctx.reset();

    ggml_init_params core_init = { ggml_tensor_overhead() * 4, nullptr, /*no_alloc=*/ true };
    st.core_ctx.reset(ggml_init(core_init));
    if (!st.core_ctx) {
        return false;
    }

    ggml_tensor * t_lm  = ggml_new_tensor_2d(st.core_ctx.get(), want_type, H, core_k);
    ggml_set_name(t_lm,  "dspine.bridge_lm_core");
    ggml_tensor * t_emb = nullptr;
    if (need_emb_core_t) {
        t_emb = ggml_new_tensor_2d(st.core_ctx.get(), want_type, core_k, H);
        ggml_set_name(t_emb, "dspine.bridge_emb_core_t");
    }

    st.core_buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(st.core_ctx.get(), buft));
    if (!st.core_buf) {
        st.core_ctx.reset();
        LLAMA_LOG_WARN("%s: failed to allocate persistent core buffer on %s\n", __func__, ggml_backend_buft_name(buft));
        return false;
    }

    auto upload_converted = [&](ggml_tensor * dst, const std::vector<float> & src, int64_t nrows, int64_t ncols) {
        if (want_type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> tmp(src.size());
            for (size_t i = 0; i < src.size(); ++i) {
                tmp[i] = ggml_fp32_to_fp16(src[i]);
            }
            ggml_backend_tensor_set(dst, tmp.data(), 0, tmp.size() * sizeof(ggml_fp16_t));
        } else {
            const size_t nbytes = ggml_row_size(want_type, ncols) * (size_t) nrows;
            std::vector<uint8_t> qbuf(nbytes);
            ggml_quantize_chunk(want_type, src.data(), qbuf.data(), 0, nrows, ncols, nullptr);
            ggml_backend_tensor_set(dst, qbuf.data(), 0, nbytes);
        }
    };

    upload_converted(t_lm, lm_host, core_k, H);
    if (need_emb_core_t) {
        upload_converted(t_emb, emb_t_host, H, core_k);
    }

    st.t_lm_core      = t_lm;
    st.t_emb_core_t   = t_emb;
    st.core_tgt_model = model_tgt;
    st.core_type      = want_type;

    const double mb = (double) ggml_backend_buffer_get_size(st.core_buf.get()) / (1024.0 * 1024.0);
    const double ms = (double) (ggml_time_us() - t_start) / 1000.0;
    if (need_emb_core_t) {
        LLAMA_LOG_INFO("%s: materialized persistent lm_core [%" PRId64 ", %" PRId64 "] + emb_core_t [%" PRId64 ", %" PRId64 "] "
                "(type=%s, buft=%s, %.2f MiB) in %.1f ms\n",
                __func__, H, core_k, core_k, H, ggml_type_name(want_type), ggml_backend_buft_name(buft), mb, ms);
    } else {
        LLAMA_LOG_INFO("%s: materialized persistent lm_core [%" PRId64 ", %" PRId64 "] (minimal_spine: skipped unused emb_core_t, "
                "type=%s, buft=%s, %.2f MiB) in %.1f ms\n",
                __func__, H, core_k, ggml_type_name(want_type), ggml_backend_buft_name(buft), mb, ms);
    }
    return true;
}

bool llama_context::dspine_ensure_tok_embd_dev(const llama_model * model_tgt) {
    auto & st = dspine_step_state;
    if (!model_tgt || !model_tgt->tok_embd) {
        return false;
    }

    ensure_dspine_env_loaded(st);
    if (!st.env_cfg.emb_on_dev) {
        if (st.t_tok_embd_dev != nullptr || st.emb_buf != nullptr) {
            synchronize();
            graph_cache_invalidate();
        }
        st.t_tok_embd_dev = nullptr;
        st.emb_buf.reset();
        st.emb_ctx.reset();
        st.emb_tgt_model = nullptr;
        return false;
    }

    if (st.t_tok_embd_dev != nullptr && st.emb_tgt_model == model_tgt) {
        return true;
    }

    ggml_backend_dev_t dev = model.dev_layer(0);
    if (!dev) {
        return false;
    }
    ggml_backend_buffer_type_t dev_buft = ggml_backend_dev_buffer_type(dev);
    if (!dev_buft || ggml_backend_buft_is_host(dev_buft)) {
        // Draft already executes on host CPU; share target tok_embd directly with zero extra RAM.
        return false;
    }

    ggml_tensor * src_emb = model_tgt->tok_embd;
    if (src_emb->buffer != nullptr) {
        ggml_backend_buffer_type_t src_buft = ggml_backend_buffer_get_type(src_emb->buffer);
        if (src_buft && !ggml_backend_buft_is_host(src_buft) && ggml_backend_buft_get_device(src_buft) == dev) {
            // Target tok_embd already resides on the same accelerator device.
            return false;
        }
    }

    const int64_t t_start = ggml_time_us();
    if (st.t_tok_embd_dev != nullptr || st.emb_buf != nullptr) {
        synchronize();
        graph_cache_invalidate();
    }
    st.t_tok_embd_dev = nullptr;
    st.emb_buf.reset();
    st.emb_ctx.reset();

    ggml_init_params emb_init = { ggml_tensor_overhead() * 2, nullptr, /*no_alloc=*/ true };
    st.emb_ctx.reset(ggml_init(emb_init));
    if (!st.emb_ctx) {
        return false;
    }

    ggml_tensor * t_emb = ggml_new_tensor_2d(st.emb_ctx.get(), src_emb->type, src_emb->ne[0], src_emb->ne[1]);
    // Prefix with "cache_" so backends that auto-tile weight tensors keep this lookup table flat
    // (contiguous per-row GET_ROWS with zero repack latency and zero tile padding).
    ggml_set_name(t_emb, "cache_dspine_tok_embd");

    // Verify device backend natively supports GET_ROWS on this flat tensor before committing memory
    ggml_tensor dummy_idx = {};
    dummy_idx.type  = GGML_TYPE_I32;
    dummy_idx.ne[0] = 1; dummy_idx.ne[1] = 1; dummy_idx.ne[2] = 1; dummy_idx.ne[3] = 1;
    dummy_idx.nb[0] = sizeof(int32_t); dummy_idx.nb[1] = sizeof(int32_t);
    dummy_idx.nb[2] = sizeof(int32_t); dummy_idx.nb[3] = sizeof(int32_t);
    ggml_tensor dummy_op = {};
    dummy_op.op     = GGML_OP_GET_ROWS;
    dummy_op.type   = GGML_TYPE_F32;
    dummy_op.ne[0]  = t_emb->ne[0]; dummy_op.ne[1] = 1; dummy_op.ne[2] = 1; dummy_op.ne[3] = 1;
    dummy_op.nb[0]  = sizeof(float);
    dummy_op.nb[1]  = (size_t) t_emb->ne[0] * sizeof(float);
    dummy_op.nb[2]  = dummy_op.nb[1];
    dummy_op.nb[3]  = dummy_op.nb[1];
    dummy_op.src[0] = t_emb;
    dummy_op.src[1] = &dummy_idx;
    if (!ggml_backend_dev_supports_op(dev, &dummy_op)) {
        st.emb_ctx.reset();
        LLAMA_LOG_WARN("%s: device %s does not support flat GET_ROWS on %s; keeping host tok_embd\n",
                __func__, ggml_backend_dev_name(dev), ggml_type_name(src_emb->type));
        return false;
    }

    st.emb_buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(st.emb_ctx.get(), dev_buft));
    if (!st.emb_buf) {
        st.emb_ctx.reset();
        LLAMA_LOG_WARN("%s: failed to allocate %.2f MiB on %s for device tok_embd mirror\n",
                __func__, (double) ggml_nbytes(t_emb) / (1024.0 * 1024.0), ggml_backend_buft_name(dev_buft));
        return false;
    }

    const size_t nbytes = ggml_nbytes(src_emb);
    if (src_emb->data != nullptr && src_emb->buffer != nullptr &&
        ggml_backend_buft_is_host(ggml_backend_buffer_get_type(src_emb->buffer))) {
        ggml_backend_tensor_set(t_emb, src_emb->data, 0, nbytes);
    } else {
        std::vector<uint8_t> raw(nbytes);
        ggml_backend_tensor_get(src_emb, raw.data(), 0, nbytes);
        ggml_backend_tensor_set(t_emb, raw.data(), 0, nbytes);
    }

    st.t_tok_embd_dev = t_emb;
    st.emb_tgt_model  = model_tgt;

    const double mb = (double) ggml_backend_buffer_get_size(st.emb_buf.get()) / (1024.0 * 1024.0);
    const double ms = (double) (ggml_time_us() - t_start) / 1000.0;
    LLAMA_LOG_INFO("%s: staged persistent %s [%" PRId64 ", %" PRId64 "] (type=%s, buft=%s, %.2f MiB) in %.1f ms\n",
            __func__, t_emb->name, t_emb->ne[0], t_emb->ne[1], ggml_type_name(t_emb->type),
            ggml_backend_buft_name(dev_buft), mb, ms);
    return true;
}

bool llama_context::dspine_ensure_qsa_rot_tensors(const llama_kv_cache * tgt_kv) {
    auto & st = dspine_step_state;
    const int32_t want_k_n = tgt_kv ? tgt_kv->get_attn_rot_k_n() : 0;
    const int32_t want_v_n = tgt_kv ? tgt_kv->get_attn_rot_v_n() : 0;

    if (want_k_n <= 0 && want_v_n <= 0) {
        if (st.t_qsa_rot_k != nullptr || st.t_qsa_rot_v != nullptr || st.qsa_rot_buf != nullptr) {
            synchronize();
            graph_cache_invalidate();
            st.t_qsa_rot_k        = nullptr;
            st.t_qsa_rot_v        = nullptr;
            st.qsa_rot_buf.reset();
            st.qsa_rot_ctx.reset();
            st.qsa_rot_cached_k_n = 0;
            st.qsa_rot_cached_v_n = 0;
            st.qsa_rot_tgt_kv     = nullptr;
        }
        return true;
    }

    const int64_t n_hd = model.hparams.n_embd_head_k();
    if ((want_k_n > 0 && (n_hd % want_k_n != 0)) ||
        (want_v_n > 0 && (n_hd % want_v_n != 0))) {
        LLAMA_LOG_ERROR("%s: target KV Hadamard rotation size (k=%d, v=%d) does not divide draft n_embd_head=%" PRId64 "\n",
                __func__, want_k_n, want_v_n, n_hd);
        return false;
    }

    if (st.qsa_rot_tgt_kv == tgt_kv &&
        st.qsa_rot_cached_k_n == want_k_n &&
        st.qsa_rot_cached_v_n == want_v_n &&
        (want_k_n == 0 || st.t_qsa_rot_k != nullptr) &&
        (want_v_n == 0 || st.t_qsa_rot_v != nullptr)) {
        return true;
    }

    const float * h_k = (want_k_n > 0) ? tgt_kv->get_attn_rot_hadamard(want_k_n) : nullptr;
    const float * h_v = (want_v_n > 0) ? tgt_kv->get_attn_rot_hadamard(want_v_n) : nullptr;
    if ((want_k_n > 0 && h_k == nullptr) || (want_v_n > 0 && h_v == nullptr)) {
        LLAMA_LOG_ERROR("%s: missing precomputed Hadamard matrix in target KV cache (k=%d, v=%d)\n",
                __func__, want_k_n, want_v_n);
        return false;
    }

    if (st.t_qsa_rot_k != nullptr || st.t_qsa_rot_v != nullptr || st.qsa_rot_buf != nullptr) {
        synchronize();
        graph_cache_invalidate();
    }
    st.t_qsa_rot_k        = nullptr;
    st.t_qsa_rot_v        = nullptr;
    st.qsa_rot_buf.reset();
    st.qsa_rot_ctx.reset();
    st.qsa_rot_cached_k_n = 0;
    st.qsa_rot_cached_v_n = 0;
    st.qsa_rot_tgt_kv     = nullptr;

    ggml_backend_dev_t dev = model.dev_layer(0);
    ggml_backend_buffer_type_t buft = dev
        ? ggml_backend_dev_buffer_type(dev)
        : ((!model.layers.empty() && model.layers[0].wq && model.layers[0].wq->buffer)
            ? ggml_backend_buffer_get_type(model.layers[0].wq->buffer)
            : ggml_backend_cpu_buffer_type());

    ggml_init_params rot_init = { ggml_tensor_overhead() * 4, nullptr, /*no_alloc=*/ true };
    st.qsa_rot_ctx.reset(ggml_init(rot_init));
    if (!st.qsa_rot_ctx) {
        return false;
    }

    ggml_tensor * tk = nullptr;
    ggml_tensor * tv = nullptr;
    if (want_k_n > 0) {
        tk = ggml_new_tensor_2d(st.qsa_rot_ctx.get(), GGML_TYPE_F32, want_k_n, want_k_n);
        // Prefix with "cache_" so backends that auto-tile weights keep this flat F32.
        ggml_set_name(tk, "cache_dspine_qsa_rot_k");
    }
    if (want_v_n > 0) {
        if (want_v_n == want_k_n && tk != nullptr) {
            tv = tk;
        } else {
            tv = ggml_new_tensor_2d(st.qsa_rot_ctx.get(), GGML_TYPE_F32, want_v_n, want_v_n);
            ggml_set_name(tv, "cache_dspine_qsa_rot_v");
        }
    }

    st.qsa_rot_buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(st.qsa_rot_ctx.get(), buft));
    if (!st.qsa_rot_buf) {
        st.qsa_rot_ctx.reset();
        LLAMA_LOG_ERROR("%s: failed to allocate QSA Hadamard rotation buffer on %s\n",
                __func__, ggml_backend_buft_name(buft));
        return false;
    }
    ggml_backend_buffer_set_usage(st.qsa_rot_buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    if (tk != nullptr) {
        ggml_backend_tensor_set(tk, h_k, 0, ggml_nbytes(tk));
    }
    if (tv != nullptr && tv != tk) {
        ggml_backend_tensor_set(tv, h_v, 0, ggml_nbytes(tv));
    }

    st.t_qsa_rot_k        = tk;
    st.t_qsa_rot_v        = tv;
    st.qsa_rot_cached_k_n = want_k_n;
    st.qsa_rot_cached_v_n = want_v_n;
    st.qsa_rot_tgt_kv     = tgt_kv;

    LLAMA_LOG_INFO("%s: staged persistent QSA Hadamard rotation tensors (k=%d, v=%d, buft=%s, %.1f KiB)\n",
            __func__, want_k_n, want_v_n, ggml_backend_buft_name(buft),
            (double) ggml_backend_buffer_get_size(st.qsa_rot_buf.get()) / 1024.0);
    return true;
}

int32_t llama_context::dspine_draft_step(
        const llama_dspine_step_input * inp,
        llama_token                   * out_tokens,
        int32_t                         max_out) {
    if (model.arch != LLM_ARCH_DSPINE || inp == nullptr || out_tokens == nullptr || max_out <= 0) {
        return -1;
    }

    const int64_t H       = model.hparams.n_embd;
    const int32_t n_layer = (int32_t) model.hparams.n_layer;
    const int32_t n_prop  = std::max<int32_t>(1, (int32_t) model.hparams.dflash_block_size - 1);

    const bool model_has_bridge   = (model.hparams.dspine_bridge_hops > 0 && model.dspine.bridge_core_ids != nullptr);
    const bool model_has_tail     = (model.hparams.dspine_tail_steps > 0 && model.dspine.tail_h_norm != nullptr);
    const bool model_has_sel      = (model.dflash_selector_hidden != nullptr &&
                                     model.dflash_selector_prev   != nullptr &&
                                     model.dflash_selector_next   != nullptr);
    const bool model_has_minitail = llama_model_dspine_has_minitail(&model);

    auto & st = dspine_step_state;
    ensure_dspine_env_loaded(st);
    const int64_t t_step0 = st.env_cfg.profile_sel ? ggml_time_us() : 0;
    st.active        = true;
    st.n_seq         = 1;
    st.valid_prev    = inp->valid_prev;
    st.anc_tok       = inp->anc_tok;
    st.anc_pos       = inp->anc_pos;
    st.seq_id        = inp->seq_id;
    st.no_bridge     = !model_has_bridge || inp->no_bridge || st.env_cfg.no_bridge_ovr;
    st.use_ext_clsm  = inp->use_ext_clsm;
    st.capture_debug = inp->capture_debug;

    const int32_t ts_base = inp->tail_steps >= 0 ? inp->tail_steps : (model_has_tail ? n_prop : 0);
    const int32_t ts      = st.env_cfg.tail_steps_ovr >= 0 ? st.env_cfg.tail_steps_ovr : ts_base;
    st.tail_steps   = model_has_tail ? std::clamp<int32_t>(ts, 0, n_prop) : 0;
    const bool bypass_rerank = inp->no_selector || st.env_cfg.no_selector_ovr;
    st.use_selector = (st.tail_steps == 0) && model_has_sel && !bypass_rerank;
    st.use_minitail = (st.tail_steps == 0) && model_has_minitail && !bypass_rerank && !st.env_cfg.no_minitail_ovr;
    const int32_t meta_sel_topk = st.use_minitail
            ? (model.hparams.dspine_minitail_top_k > 0
                    ? (int32_t) model.hparams.dspine_minitail_top_k
                    : (model.hparams.dflash_selector_top_k > 0 ? (int32_t) model.hparams.dflash_selector_top_k : 32))
            : (model.hparams.dflash_selector_top_k > 0 ? (int32_t) model.hparams.dflash_selector_top_k : 16);
    st.sel_topk     = st.env_cfg.sel_topk_ovr > 0 ? st.env_cfg.sel_topk_ovr : meta_sel_topk;

    const int32_t k_meta    = (int32_t) model.hparams.dspine_pass1_topk_cand;
    const int32_t k_default = inp->pass1_topk > 0 ? inp->pass1_topk
            : (inp->capture_debug ? k_meta : std::min<int32_t>(k_meta, 256));
    st.pass1_topk = st.env_cfg.topk_cand_ovr > 0 ? st.env_cfg.topk_cand_ovr : k_default;

    // QSA Flash-Attention mode: 0 = explicit, 1 = FLASH_ATTN_EXT+sinks on non-GDN layers + exact lse_kv on GDN layers,
    // 2 (default when flash_attn enabled) = FLASH_ATTN_EXT on all layers (dual-FA norm-ratio lse_kv recovery on GDN layers).
    const int32_t default_fa_mode = cparams.flash_attn ? 2 : 0;
    const int32_t raw_fa_mode     = st.env_cfg.qsa_fa_ovr >= 0 ? st.env_cfg.qsa_fa_ovr : default_fa_mode;
    st.qsa_fa_mode = std::clamp<int32_t>(raw_fa_mode, 0, 2);

    // Zero-overhead CLSM-DFlash anchor embedding lookup: when bridge & tail are disabled, only ONE
    // embedding row (anc_tok) is read per step. Dequantize it directly on host (8 KB) instead of
    // mirroring the entire 286-541 MiB token_embd table onto accelerator ION/DMA-BUF RAM.
    st.use_host_embd = false;
    if (cparams.ctx_other != nullptr) {
        const llama_model * model_tgt = llama_get_model(cparams.ctx_other);
        const bool can_host_embd = st.no_bridge && st.tail_steps == 0 &&
                model_tgt != nullptr && dspine_host_table_readable(model_tgt->tok_embd) &&
                model_tgt->tok_embd->ne[0] == H &&
                inp->anc_tok >= 0 && inp->anc_tok < model_tgt->tok_embd->ne[1];
        if (can_host_embd) {
            st.use_host_embd = true;
            st.anc_embd_host.resize((size_t) H);
            const float * row_ptr = dspine_dequant_row(model_tgt->tok_embd, (int32_t) inp->anc_tok, st.anc_embd_host);
            if (row_ptr != st.anc_embd_host.data()) {
                std::memcpy(st.anc_embd_host.data(), row_ptr, (size_t) H * sizeof(float));
            }
        } else {
            dspine_ensure_tok_embd_dev(model_tgt);
            if (!st.no_bridge) {
                dspine_ensure_core_cache(model_tgt);
            }
        }
    }

    // Precompute softmax(layer_fusion_weights) once on host (30 floats) to eliminate
    // 5 small DSP ops (SOFT_MAX + CONT(TRANSPOSE) + MUL_MAT) on every draft step.
    if (!st.layer_fusion_probs_loaded && model.dspine.layer_fusion_weights != nullptr &&
        model.dspine.layer_fusion_weights->type == GGML_TYPE_F32 &&
        model.dspine.layer_fusion_weights->ne[0] == 6 &&
        model.dspine.layer_fusion_weights->ne[1] == n_layer) {
        std::vector<float> w_raw((size_t) (6 * n_layer));
        if (dspine_host_table_readable(model.dspine.layer_fusion_weights)) {
            std::memcpy(w_raw.data(), model.dspine.layer_fusion_weights->data, w_raw.size() * sizeof(float));
        } else {
            ggml_backend_tensor_get(model.dspine.layer_fusion_weights, w_raw.data(), 0, w_raw.size() * sizeof(float));
        }
        st.layer_fusion_probs_host.resize(w_raw.size());
        for (int32_t li = 0; li < n_layer; ++li) {
            const float * src = w_raw.data() + (size_t) li * 6;
            float *       dst = st.layer_fusion_probs_host.data() + (size_t) li * 6;
            float mx = src[0];
            for (int k = 1; k < 6; ++k) mx = std::max(mx, src[k]);
            float sum = 0.0f;
            for (int k = 0; k < 6; ++k) {
                dst[k] = std::exp(src[k] - mx);
                sum += dst[k];
            }
            const float inv = (sum > 0.0f) ? (1.0f / sum) : (1.0f / 6.0f);
            for (int k = 0; k < 6; ++k) dst[k] *= inv;
        }
        st.layer_fusion_probs_loaded = true;
    }

    if (inp->h_prev != nullptr) {
        st.h_prev.assign(inp->h_prev, inp->h_prev + H);
    } else {
        st.h_prev.assign(H, 0.0f);
    }
    if (inp->aux_prev != nullptr) {
        st.aux_prev.assign(inp->aux_prev, inp->aux_prev + 5 * H);
    } else {
        st.aux_prev.assign(5 * H, 0.0f);
    }
    if (inp->gdn_bnd_34 != nullptr) {
        st.gdn_bnd_34.assign(inp->gdn_bnd_34, inp->gdn_bnd_34 + 3 * H);
    } else {
        st.gdn_bnd_34.assign(3 * H, 0.0f);
    }
    if (inp->gdn_bnd_38 != nullptr) {
        st.gdn_bnd_38.assign(inp->gdn_bnd_38, inp->gdn_bnd_38 + 3 * H);
    } else {
        st.gdn_bnd_38.assign(3 * H, 0.0f);
    }
    for (int t = 0; t < 3; ++t) {
        st.gdn_bnd_valid[t] = inp->gdn_bnd_valid[t];
    }

    if (inp->use_ext_clsm) {
        st.qsa_n_kv = std::max<int32_t>(0, inp->qsa_n_kv);
        for (int li = 0; li < n_layer; ++li) {
            st.qsa_k_ext[li] = inp->qsa_k_ext[li];
            st.qsa_v_ext[li] = inp->qsa_v_ext[li];
        }
        st.gdn_s_ext[0]  = inp->gdn_s_ext[0];
        st.gdn_s_ext[1]  = inp->gdn_s_ext[1];
        st.has_gdn_state = (inp->gdn_s_ext[0] != nullptr || inp->gdn_s_ext[1] != nullptr);
        st.gdn_from_snap = false;
        st.gdn_cell      = 0;
        st.qsa_rot_k_n   = 0;
        st.qsa_rot_v_n   = 0;
        st.tgt_kv_gen      = 0;
        st.tgt_recr_gen    = 0;
        st.tgt_kv_alloc    = 0;
        st.tgt_kv_n_stream = 0;
    } else {
        GGML_ASSERT(cparams.ctx_other != nullptr);
        // Ensure target deferred GDN state is flushed before reading s_l
        if (!cparams.ctx_other->flush_pending_gdn_commit(true)) {
            st.active = false;
            return -1;
        }
        cparams.ctx_other->synchronize();

        const llama_kv_cache         * tgt_kv         = nullptr;
        const llama_memory_recurrent * tgt_recr       = nullptr;
        bool                           has_hybrid_idx = false;
        dspine_resolve_target_memory(cparams.ctx_other->get_memory(), tgt_kv, tgt_recr, has_hybrid_idx);
        const bool uses_gdn = dspine_model_uses_gdn(model);
        if (tgt_kv == nullptr || (uses_gdn && tgt_recr == nullptr)) {
            st.active = false;
            return 0;
        }
        if (tgt_kv->is_flash_streaming()) {
            // Tier-2 Active Flash KV Streaming keeps KV pages on disk rather than resident in
            // device RAM, so raw target K/V tensor pointers are unsafe for live CLSM reads.
            if (!st.flash_stream_warned) {
                LLAMA_LOG_WARN("%s: target KV cache is in flash-streaming mode; skipping live DSpine2 CLSM draft step\n", __func__);
                st.flash_stream_warned = true;
            }
            st.active = false;
            return 0;
        }

        if (!dspine_ensure_qsa_rot_tensors(tgt_kv)) {
            st.active = false;
            return -1;
        }
        st.qsa_rot_k_n  = tgt_kv->get_attn_rot_k_n();
        st.qsa_rot_v_n  = tgt_kv->get_attn_rot_v_n();
        st.tgt_kv_gen      = tgt_kv->get_storage_gen();
        st.tgt_recr_gen    = tgt_recr ? tgt_recr->buffer_generation() : 0;
        st.tgt_kv_alloc    = tgt_kv->get_kv_alloc_size();
        st.tgt_kv_n_stream = std::max<uint32_t>(1u, tgt_kv->get_n_stream());

        const uint32_t seq_stream   = tgt_kv->get_seq_stream(inp->seq_id);
        GGML_ASSERT(seq_stream < st.tgt_kv_n_stream);
        const int64_t kv_tot_i64    = (int64_t) st.tgt_kv_alloc * (int64_t) st.tgt_kv_n_stream;
        const int64_t stream_off64  = (int64_t) seq_stream * (int64_t) st.tgt_kv_alloc;
        GGML_ASSERT(kv_tot_i64 <= (int64_t) INT32_MAX);
        const int32_t kv_stream_off = (int32_t) stream_off64;

        bool have_explicit_qsa = (inp->qsa_n_kv >= 0);
        for (int li = 0; have_explicit_qsa && li < n_layer; ++li) {
            if (inp->qsa_n_kv > 0 && inp->qsa_sel_slots[li] == nullptr) {
                have_explicit_qsa = false;
            }
        }
        if (have_explicit_qsa) {
            st.qsa_n_kv = inp->qsa_n_kv;
            for (int li = 0; li < n_layer; ++li) {
                if (st.qsa_n_kv > 0) {
                    st.qsa_sel_slots[li].assign(inp->qsa_sel_slots[li], inp->qsa_sel_slots[li] + st.qsa_n_kv);
                    for (int32_t & c_idx : st.qsa_sel_slots[li]) {
                        GGML_ASSERT(c_idx >= 0 && (uint32_t) c_idx < st.tgt_kv_alloc);
                        c_idx += kv_stream_off;
                    }
                } else {
                    st.qsa_sel_slots[li].clear();
                }
            }
        } else {
            std::vector<int32_t> cells;
            tgt_kv->get_seq_cells(inp->seq_id, cells);
            const int32_t k_sel = st.env_cfg.k_sel_ovr > 0
                    ? st.env_cfg.k_sel_ovr
                    : (int32_t) model.hparams.dspine_k_sel;
            if ((st.env_cfg.fallback_mode >= 2 && st.env_cfg.fallback_mode <= 5) &&
                k_sel > 0 && (int32_t) cells.size() > k_sel && !model.dspine.qsa_target_layers.empty()) {
                const llama_model * model_tgt = llama_get_model(cparams.ctx_other);
                const bool use_quest = (st.env_cfg.fallback_mode == 4 || st.env_cfg.fallback_mode == 5);
                const bool per_layer = (st.env_cfg.fallback_mode == 3 || st.env_cfg.fallback_mode == 5);
                auto run_sparse_sel = [&](int32_t slot_idx, int32_t tgt_lid, std::vector<int32_t> & sel) {
                    if (use_quest) {
                        dspine_select_quest_kv_cells(
                                model, model_tgt, tgt_kv, st, slot_idx, tgt_lid,
                                inp->seq_id, kv_stream_off, (int32_t) inp->anc_pos,
                                inp->aux_prev, inp->valid_prev, cells, k_sel, st.env_cfg.fallback_wloc,
                                (int32_t) cparams.n_threads, sel);
                    } else {
                        dspine_select_block_mean_kv_cells(
                                model, model_tgt, tgt_kv, st, slot_idx, tgt_lid,
                                inp->seq_id, kv_stream_off, (int32_t) inp->anc_pos,
                                inp->aux_prev, inp->valid_prev, cells, k_sel, st.env_cfg.fallback_wloc,
                                (int32_t) cparams.n_threads, sel);
                    }
                };
                if (per_layer) {
                    int32_t min_sz = INT32_MAX;
                    for (int li = 0; li < n_layer; ++li) {
                        std::vector<int32_t> sel;
                        run_sparse_sel(li, model.dspine.qsa_target_layers[li], sel);
                        for (int32_t & c_idx : sel) {
                            GGML_ASSERT(c_idx >= 0 && (uint32_t) c_idx < st.tgt_kv_alloc);
                            c_idx += kv_stream_off;
                        }
                        min_sz = std::min<int32_t>(min_sz, (int32_t) sel.size());
                        st.qsa_sel_slots[li].swap(sel);
                    }
                    st.qsa_n_kv = (min_sz == INT32_MAX) ? 0 : min_sz;
                    for (int li = 0; li < n_layer; ++li) {
                        if ((int32_t) st.qsa_sel_slots[li].size() > st.qsa_n_kv) {
                            const int32_t drop = (int32_t) st.qsa_sel_slots[li].size() - st.qsa_n_kv;
                            // Preserve the sink prefix and local tail if sizes ever diverge.
                            const int32_t erase_pos = std::min<int32_t>(64, st.qsa_n_kv);
                            st.qsa_sel_slots[li].erase(
                                    st.qsa_sel_slots[li].begin() + erase_pos,
                                    st.qsa_sel_slots[li].begin() + erase_pos + drop);
                        }
                    }
                } else {
                    const int32_t ref_lid = model.dspine.qsa_target_layers.back();
                    std::vector<int32_t> sel;
                    run_sparse_sel(0, ref_lid, sel);
                    for (int32_t & c_idx : sel) {
                        GGML_ASSERT(c_idx >= 0 && (uint32_t) c_idx < st.tgt_kv_alloc);
                        c_idx += kv_stream_off;
                    }
                    st.qsa_n_kv = (int32_t) sel.size();
                    for (int li = 0; li < n_layer; ++li) {
                        st.qsa_sel_slots[li] = sel;
                    }
                }
            } else {
                const int32_t w_loc = llama_dspine_env_config::resolve_fallback_w_loc(
                        k_sel,
                        (int32_t) model.hparams.dspine_w_loc,
                        st.env_cfg.fallback_wloc,
                        has_hybrid_idx);
                llama_dspine_env_config::select_fallback_kv_cells(
                        cells, k_sel, w_loc, st.env_cfg.fallback_mode);
                for (int32_t & c_idx : cells) {
                    GGML_ASSERT(c_idx >= 0 && (uint32_t) c_idx < st.tgt_kv_alloc);
                    c_idx += kv_stream_off;
                }
                st.qsa_n_kv = (int32_t) cells.size();
                for (int li = 0; li < n_layer; ++li) {
                    st.qsa_sel_slots[li] = cells;
                }
            }
        }

        if (uses_gdn && tgt_recr != nullptr) {
            const int32_t gdn_lid_0 = resolve_dspine_gdn_lid0(model.dspine.gdn_target_layers);
            st.gdn_cell      = tgt_recr->find_seq_cell(inp->seq_id);
            st.has_gdn_state = (st.gdn_cell >= 0 && inp->valid_prev);
            ggml_tensor * s0_all  = ((size_t) gdn_lid_0 < tgt_recr->s_l.size())      ? tgt_recr->s_l[gdn_lid_0]      : nullptr;
            ggml_tensor * s0_snap = ((size_t) gdn_lid_0 < tgt_recr->s_snap_l.size()) ? tgt_recr->s_snap_l[gdn_lid_0] : nullptr;
            const bool direct_slot = st.has_gdn_state && s0_all != nullptr &&
                                     dspine_same_htp_dev(model.layers[0].wq, s0_all);
            // When HTP direct-slot GDN is active, a single runtime slot tensor selects both FP32 s_l[0]
            // and FP16 s_snap_l[slot-1] without changing graph topology between call 1 and call 2.
            st.gdn_from_snap = !direct_slot && (st.has_gdn_state && st.gdn_cell > 0 && s0_snap != nullptr);
        } else {
            st.gdn_cell      = -1;
            st.has_gdn_state = false;
            st.gdn_from_snap = false;
        }
    }

    const bool can_shrink_b = st.no_bridge && (st.tail_steps == 0) && !st.capture_debug;
    auto bucket_active_proposals = [&](int32_t req_out) -> int32_t {
        if (!can_shrink_b || n_prop <= 1 || req_out >= n_prop) {
            return n_prop;
        }
        const int32_t n_need = std::min<int32_t>(n_prop, std::max<int32_t>(1, req_out));
        // Causal active-slot buckets {1, 2, 6, n_prop}:
        //  1    -> 1 (single-pass 32x1 HVX GEMV; skips slot_init_* & t_anc_rms)
        //  2    -> 2 (single-pass 32x2 HVX; skips dead conv taps >= 2)
        //  3..6 -> 6 (stays on single-tile HMX across v79/v81/v85 — avoiding v79's
        //             slower 32x4 HVX path at m=3..4 under thermal throttle — while
        //             dropping the dead 7th slot when n_prop == 7 and keeping only 3
        //             graph-cache variants)
        if (n_need <= 1) return 1;
        if (n_need <= 2) return std::min<int32_t>(2, n_prop);
        if (n_need <= 6) return std::min<int32_t>(6, n_prop);
        return n_prop;
    };
    const int32_t n_prop_eff = bucket_active_proposals(max_out);
    st.n_prop_active = n_prop_eff;

    // Bucket QSA prefix KV capacity into fixed power-of-two total-KV tiers so graph reuse hits ~99%
    // across decoding steps instead of rebuilding/reallocating every step as L_c increments.
    auto bucket_qsa_n_kv = [&](int32_t n_kv) -> int32_t {
        if (inp->use_ext_clsm || n_kv <= 0 || !st.env_cfg.qsa_bucket) {
            return n_kv;
        }
        static constexpr int32_t k_tot_buckets[] = { 64, 128, 256, 512, 1024 };
        for (int32_t tot : k_tot_buckets) {
            const int32_t cap = tot - n_prop_eff;
            if (cap > 0 && n_kv <= cap) {
                return cap;
            }
        }
        static constexpr int32_t k_large_buckets[] = { 2048, 4096, 8192, 16384 };
        for (int32_t bk : k_large_buckets) {
            if (n_kv <= bk) {
                return bk;
            }
        }
        return n_kv;
    };
    st.qsa_n_kv_cap = bucket_qsa_n_kv(st.qsa_n_kv);

    sched_reserve();

    // Build a 1-token dummy ubatch; all real DSpine2 inputs are uploaded by llm_graph_input_dspine.
    // Keep b_equal_seqs = false so llm_graph_params::allow_reuse() does not require ubatch.data.
    llama_token  dummy_tok  = inp->anc_tok;
    llama_pos    dummy_pos  = inp->anc_pos;
    int32_t      dummy_nseq = 1;
    llama_seq_id dummy_sid  = inp->seq_id;
    llama_seq_id * dummy_sid_ptr = &dummy_sid;
    int8_t       dummy_out  = 0;

    llama_ubatch ubatch = {};
    ubatch.b_equal_seqs = false;
    ubatch.n_tokens     = 1;
    ubatch.n_seq_tokens = 1;
    ubatch.n_seqs       = 1;
    ubatch.n_seqs_unq   = 1;
    ubatch.token        = &dummy_tok;
    ubatch.pos          = &dummy_pos;
    ubatch.n_seq_id     = &dummy_nseq;
    ubatch.seq_id       = &dummy_sid_ptr;
    ubatch.seq_id_unq   = &dummy_sid;
    ubatch.output       = &dummy_out;

    ggml_status status = GGML_STATUS_SUCCESS;
    llm_graph_result * res = process_ubatch(ubatch, LLM_GRAPH_TYPE_DECODER, nullptr, status);
    st.active = false;
    const bool have_markov_out   = (res != nullptr &&
                                    res->get_dspine_sel_cand()  != nullptr &&
                                    res->get_dspine_sel_unary() != nullptr &&
                                    res->get_dspine_sel_gate()  != nullptr);
    const bool have_minitail_out = (res != nullptr &&
                                    st.use_minitail &&
                                    res->get_dspine_sel_cand()  != nullptr &&
                                    res->get_dspine_sel_unary() != nullptr &&
                                    res->get_dspine_h_raw()     != nullptr);
    const bool have_tok_out      = (res != nullptr && res->get_dspine_tokens() != nullptr);
    if (res == nullptr || status != GGML_STATUS_SUCCESS || (!have_markov_out && !have_minitail_out && !have_tok_out)) {
        LLAMA_LOG_ERROR("%s: DSpine2/CLSM-DFlash graph compute failed (status=%d)\n", __func__, (int) status);
        return -1;
    }

    synchronize();

    const int32_t n_copy = std::min<int32_t>(n_prop_eff, max_out);
    st.out_tokens.resize(n_prop_eff);
    st.out_probs.assign((size_t) n_copy, 1.0f);

    // Resolve host shortlist pointer once (zero-copy when already host-resident, one-time copy if device-resident)
    const int32_t * sl_ptr = nullptr;
    int64_t         n_sl   = 0;
    if (const ggml_tensor * sl_t = model.dspine.shortlist_ids) {
        n_sl = sl_t->ne[0];
        if (dspine_host_table_readable(sl_t)) {
            sl_ptr = reinterpret_cast<const int32_t *>(sl_t->data);
        } else {
            if (!st.shortlist_host_loaded) {
                st.shortlist_host.resize((size_t) n_sl);
                ggml_backend_tensor_get(sl_t, st.shortlist_host.data(), 0, (size_t) n_sl * sizeof(int32_t));
                st.shortlist_host_loaded = true;
            }
            sl_ptr = st.shortlist_host.data();
        }
    }

    if (have_minitail_out) {
        ggml_tensor * t_cand  = res->get_dspine_sel_cand();
        ggml_tensor * t_unary = res->get_dspine_sel_unary();
        ggml_tensor * t_h_raw = res->get_dspine_h_raw();
        ggml_tensor * t_gate  = have_markov_out ? res->get_dspine_sel_gate() : nullptr;
        const int32_t top_k = (int32_t) t_cand->ne[0];
        const int32_t rank  = (t_gate != nullptr) ? (int32_t) t_gate->ne[0] : 0;

        st.sel_cand .resize((size_t) top_k * (size_t) n_prop_eff);
        st.sel_unary.resize((size_t) top_k * (size_t) n_prop_eff);
        st.mt_h_raw .resize((size_t) H     * (size_t) n_prop_eff);
        ggml_backend_tensor_get(t_cand,  st.sel_cand .data(), 0, st.sel_cand .size() * sizeof(int32_t));
        ggml_backend_tensor_get(t_unary, st.sel_unary.data(), 0, st.sel_unary.size() * sizeof(float));
        ggml_backend_tensor_get(t_h_raw, st.mt_h_raw .data(), 0, st.mt_h_raw .size() * sizeof(float));
        if (t_gate != nullptr) {
            st.sel_gate.resize((size_t) rank * (size_t) n_prop_eff);
            ggml_backend_tensor_get(t_gate, st.sel_gate.data(), 0, st.sel_gate.size() * sizeof(float));
        }

        const llama_model * model_tgt = (cparams.ctx_other != nullptr) ? llama_get_model(cparams.ctx_other) : nullptr;
        const int64_t t_mt0 = ggml_time_us();
        if (!dspine_run_minitail_walk(model, model_tgt, st, cparams.n_threads, n_prop_eff, n_copy, top_k, rank, sl_ptr, n_sl, (int32_t) inp->anc_tok, st.out_tokens.data(), st.out_probs.data())) {
            LLAMA_LOG_ERROR("%s: CLSM-DFlash host MiniTail-GRU walk failed\n", __func__);
            return -1;
        }
        const int64_t minitail_us = ggml_time_us() - t_mt0;
        st.mt_walk_calls += 1;
        st.mt_walk_us    += minitail_us;
        if (st.env_cfg.profile_sel) {
            const int64_t step_dt = ggml_time_us() - t_step0;
            st.step_calls += 1;
            st.step_us    += step_dt;
            if (st.step_calls <= 5 || (st.step_calls % 20) == 0) {
                const int n_splits = sched ? ggml_backend_sched_get_n_splits(sched.get()) : -1;
                const ggml_tensor * lm_head_t = (model.output != nullptr) ? model.output : (model_tgt ? model_tgt->output : nullptr);
                const int64_t cache_tot = st.mt_lm_cache.hits + st.mt_lm_cache.misses;
                const double  cache_pct = cache_tot > 0 ? (100.0 * (double) st.mt_lm_cache.hits / (double) cache_tot) : 0.0;
                LLAMA_LOG_INFO("%s: [minitail-walk] call=%" PRId64 " t_dft=%.2f ms (avg=%.2f ms) minitail_us=%" PRId64 " (avg=%.3f ms, lm_get=%.3f ms, lm_dot=%.3f ms, cache=%.1f%% [%" PRId64 "/%" PRId64 "]) splits=%d reused=%d/%" PRId64 " b=%d/%d qsa_kv=%d/%d (mode=%s, d_mt=%u, top_k=%d, n_walk=%d, w=%s, lm=%s/%s)\n",
                        __func__, st.step_calls,
                        (double) step_dt / 1000.0, (double) st.step_us / (1000.0 * (double) st.step_calls),
                        minitail_us, (double) st.mt_walk_us / (1000.0 * (double) st.mt_walk_calls),
                        (double) st.mt_lm_get_us / (1000.0 * (double) st.mt_walk_calls),
                        (double) st.mt_lm_dot_us / (1000.0 * (double) st.mt_walk_calls),
                        cache_pct, st.mt_lm_cache.hits, cache_tot,
                        n_splits, n_reused, st.step_calls, n_prop_eff, n_prop, st.qsa_n_kv, st.qsa_n_kv_cap,
                        t_gate != nullptr ? "hybrid" : "pure",
                        model.hparams.dspine_minitail_dim, top_k, n_copy,
                        ggml_type_name(model.dspine.minitail_h_proj->type),
                        lm_head_t ? ggml_type_name(lm_head_t->type) : "none",
                        (lm_head_t && dspine_host_table_readable(lm_head_t)) ? "host" : "get");
            }
        }
    } else if (have_markov_out) {
        ggml_tensor * t_cand  = res->get_dspine_sel_cand();
        ggml_tensor * t_unary = res->get_dspine_sel_unary();
        ggml_tensor * t_gate  = res->get_dspine_sel_gate();
        const int32_t top_k = (int32_t) t_cand->ne[0];
        const int32_t rank  = (int32_t) t_gate->ne[0];

        st.sel_cand .resize((size_t) top_k * (size_t) n_prop_eff);
        st.sel_unary.resize((size_t) top_k * (size_t) n_prop_eff);
        st.sel_gate .resize((size_t) rank  * (size_t) n_prop_eff);
        ggml_backend_tensor_get(t_cand,  st.sel_cand .data(), 0, st.sel_cand .size() * sizeof(int32_t));
        ggml_backend_tensor_get(t_unary, st.sel_unary.data(), 0, st.sel_unary.size() * sizeof(float));
        ggml_backend_tensor_get(t_gate,  st.sel_gate .data(), 0, st.sel_gate .size() * sizeof(float));

        const int64_t t_sel0 = ggml_time_us();
        if (!dspine_run_selector_walk(model, st, n_prop_eff, n_copy, top_k, rank, sl_ptr, n_sl, (int32_t) inp->anc_tok, st.out_tokens.data(), st.out_probs.data())) {
            LLAMA_LOG_ERROR("%s: CLSM-DFlash host Markov selector walk failed\n", __func__);
            return -1;
        }
        const int64_t sel_dt = ggml_time_us() - t_sel0;
        st.sel_walk_calls += 1;
        st.sel_walk_us    += sel_dt;
        if (st.env_cfg.profile_sel) {
            const int64_t step_dt = ggml_time_us() - t_step0;
            st.step_calls += 1;
            st.step_us    += step_dt;
            if (st.step_calls <= 5 || (st.step_calls % 20) == 0) {
                const int n_splits = sched ? ggml_backend_sched_get_n_splits(sched.get()) : -1;
                LLAMA_LOG_INFO("%s: [sel-walk] call=%" PRId64 " t_dft=%.2f ms (avg=%.2f ms) sel=%.3f ms (avg=%.3f ms) splits=%d reused=%d/%" PRId64 " b=%d/%d qsa_kv=%d/%d (top_k=%d, rank=%d, rec=%d, prev=%s, next=%s)\n",
                        __func__, st.step_calls,
                        (double) step_dt / 1000.0, (double) st.step_us / (1000.0 * (double) st.step_calls),
                        (double) sel_dt / 1000.0, (double) st.sel_walk_us / (1000.0 * (double) st.sel_walk_calls),
                        n_splits, n_reused, st.step_calls, n_prop_eff, n_prop, st.qsa_n_kv, st.qsa_n_kv_cap,
                        top_k, rank, model.dflash_selector_decay != nullptr ? 1 : 0,
                        ggml_type_name(model.dflash_selector_prev->type),
                        ggml_type_name(model.dflash_selector_next->type));
            }
        }
    } else {
        ggml_backend_tensor_get(res->get_dspine_tokens(), st.out_tokens.data(), 0, (size_t) n_prop_eff * sizeof(int32_t));
        if (st.tail_steps == 0 && model.dspine.shortlist_ids != nullptr && dspine_host_table_readable(model.dspine.shortlist_ids)) {
            for (int32_t i = 0; i < n_prop_eff; ++i) {
                const int32_t local_id = st.out_tokens[i];
                if (local_id < 0 || local_id >= n_sl) {
                    LLAMA_LOG_ERROR("%s: shortlist argmax local index %d out of range [0, %" PRId64 ")\n",
                            __func__, local_id, n_sl);
                    return -1;
                }
                st.out_tokens[i] = sl_ptr[local_id];
            }
        }
        if (st.env_cfg.profile_sel) {
            const int64_t step_dt = ggml_time_us() - t_step0;
            st.step_calls += 1;
            st.step_us    += step_dt;
            if (st.step_calls <= 5 || (st.step_calls % 20) == 0) {
                const int n_splits = sched ? ggml_backend_sched_get_n_splits(sched.get()) : -1;
                LLAMA_LOG_INFO("%s: [step] call=%" PRId64 " t_dft=%.2f ms (avg=%.2f ms) splits=%d reused=%d/%" PRId64 " b=%d/%d qsa_kv=%d/%d\n",
                        __func__, st.step_calls,
                        (double) step_dt / 1000.0, (double) st.step_us / (1000.0 * (double) st.step_calls),
                        n_splits, n_reused, st.step_calls, n_prop_eff, n_prop, st.qsa_n_kv, st.qsa_n_kv_cap);
            }
        }
    }

    if (inp->capture_debug) {
        if (ggml_tensor * t_h = res->get_dspine_h_raw()) {
            const size_t n = (size_t) ggml_nelements(t_h);
            st.debug_h_raw.resize(n);
            ggml_backend_tensor_get(t_h, st.debug_h_raw.data(), 0, n * sizeof(float));
        }
        if (ggml_tensor * t_p1 = res->get_dspine_p1_logits()) {
            const size_t n = (size_t) ggml_nelements(t_p1);
            st.debug_p1_logits.resize(n);
            ggml_backend_tensor_get(t_p1, st.debug_p1_logits.data(), 0, n * sizeof(float));
        }
    }

    for (int32_t i = 0; i < n_copy; ++i) {
        out_tokens[i] = st.out_tokens[i];
    }
    return n_copy;
}

int32_t llama_context::dspine_draft_batch(
        int32_t                         n_seqs,
        const llama_dspine_step_input * inps,
        llama_token                  ** out_tokens,
        const int32_t                 * max_out_per_seq,
        int32_t                       * out_counts,
        float                        ** out_probs) {
    if (model.arch != LLM_ARCH_DSPINE || n_seqs < 0) {
        return -1;
    }
    if (n_seqs == 0) {
        return 0;
    }
    if (inps == nullptr || out_tokens == nullptr || max_out_per_seq == nullptr || out_counts == nullptr) {
        return -1;
    }

    auto run_serial_fallback = [&]() -> int32_t {
        for (int32_t b = 0; b < n_seqs; ++b) {
            if (out_tokens[b] == nullptr || max_out_per_seq[b] <= 0) {
                out_counts[b] = 0;
                continue;
            }
            const int32_t n_out = dspine_draft_step(&inps[b], out_tokens[b], max_out_per_seq[b]);
            if (n_out < 0) {
                return -1;
            }
            out_counts[b] = n_out;
            if (out_probs != nullptr && out_probs[b] != nullptr && n_out > 0) {
                const auto & probs = dspine_step_state.out_probs;
                for (int32_t i = 0; i < n_out; ++i) {
                    out_probs[b][i] = ((size_t) i < probs.size()) ? probs[i] : 1.0f;
                }
            }
        }
        return n_seqs;
    };

    // Fastpath: N == 1 routes directly to single-sequence dspine_draft_step() (zero overhead, untouched mobile HTP path).
    if (n_seqs == 1) {
        return run_serial_fallback();
    }

    // Check LLAMA_DSPINE_BATCH_MULTI_SEQ toggle (default: enabled on non-HTP backends, disabled on HTP unless explicitly set=1).
    const bool is_htp = !model.layers.empty() && dspine_tensor_is_htp_dev(model.layers[0].wq);
    const bool batch_enabled = llama_dspine_env_config::batch_multi_seq_from_env(is_htp);
    if (!batch_enabled || cparams.ctx_other == nullptr) {
        return run_serial_fallback();
    }

    // Validate eligibility: no external CLSM buffers, valid output buffers, and homogeneous topology flags across the batch.
    for (int32_t b = 0; b < n_seqs; ++b) {
        if (out_tokens[b] == nullptr || max_out_per_seq[b] <= 0 || inps[b].use_ext_clsm) {
            return run_serial_fallback();
        }
        if (b > 0) {
            if (inps[b].no_bridge     != inps[0].no_bridge ||
                inps[b].no_selector   != inps[0].no_selector ||
                inps[b].tail_steps    != inps[0].tail_steps ||
                inps[b].pass1_topk    != inps[0].pass1_topk ||
                inps[b].capture_debug != inps[0].capture_debug) {
                return run_serial_fallback();
            }
        }
    }

    const int64_t H       = model.hparams.n_embd;
    const int32_t n_layer = (int32_t) model.hparams.n_layer;
    const int32_t n_prop  = std::max<int32_t>(1, (int32_t) model.hparams.dflash_block_size - 1);

    const bool model_has_bridge   = (model.hparams.dspine_bridge_hops > 0 && model.dspine.bridge_core_ids != nullptr);
    const bool model_has_tail     = (model.hparams.dspine_tail_steps > 0 && model.dspine.tail_h_norm != nullptr);
    const bool model_has_sel      = (model.dflash_selector_hidden != nullptr &&
                                     model.dflash_selector_prev   != nullptr &&
                                     model.dflash_selector_next   != nullptr);
    const bool model_has_minitail = llama_model_dspine_has_minitail(&model);

    auto & st = dspine_step_state;
    ensure_dspine_env_loaded(st);
    const int64_t t_step0 = st.env_cfg.profile_sel ? ggml_time_us() : 0;

    // Ensure target deferred GDN state is flushed before reading live CLSM KV & recurrent states.
    if (!cparams.ctx_other->flush_pending_gdn_commit(true)) {
        return -1;
    }
    cparams.ctx_other->synchronize();

    const llama_kv_cache         * tgt_kv         = nullptr;
    const llama_memory_recurrent * tgt_recr       = nullptr;
    bool                           has_hybrid_idx = false;
    dspine_resolve_target_memory(cparams.ctx_other->get_memory(), tgt_kv, tgt_recr, has_hybrid_idx);
    const bool uses_gdn = dspine_model_uses_gdn(model);
    if (tgt_kv == nullptr || (uses_gdn && tgt_recr == nullptr) || st.env_cfg.fallback_mode >= 2) {
        return run_serial_fallback();
    }
    if (tgt_kv->is_flash_streaming()) {
        if (!st.flash_stream_warned) {
            LLAMA_LOG_WARN("%s: target KV cache is in flash-streaming mode; skipping live DSpine2 CLSM draft batch\n", __func__);
            st.flash_stream_warned = true;
        }
        for (int32_t b = 0; b < n_seqs; ++b) {
            out_counts[b] = 0;
        }
        return n_seqs;
    }

    if (!dspine_ensure_qsa_rot_tensors(tgt_kv)) {
        return -1;
    }

    const llama_model * model_tgt = llama_get_model(cparams.ctx_other);
    const int32_t gdn_lid_0 = resolve_dspine_gdn_lid0(model.dspine.gdn_target_layers);
    ggml_tensor * s0_all  = (uses_gdn && tgt_recr != nullptr && (size_t) gdn_lid_0 < tgt_recr->s_l.size())      ? tgt_recr->s_l[gdn_lid_0]      : nullptr;
    ggml_tensor * s0_snap = (uses_gdn && tgt_recr != nullptr && (size_t) gdn_lid_0 < tgt_recr->s_snap_l.size()) ? tgt_recr->s_snap_l[gdn_lid_0] : nullptr;
    const int32_t gdn_snap_base = (s0_all != nullptr) ? (int32_t) s0_all->ne[1] : 1;

    // Stage per-sequence metadata & check for mixed s_l / s_snap_l GDN state planes.
    st.batch_seqs.resize((size_t) n_seqs);
    auto clear_batch_seq_ptrs = [&]() {
        for (auto & seq : st.batch_seqs) {
            seq.h_prev     = nullptr;
            seq.aux_prev   = nullptr;
            seq.gdn_bnd_34 = nullptr;
            seq.gdn_bnd_38 = nullptr;
        }
    };
    struct batch_seq_ptr_guard {
        decltype(clear_batch_seq_ptrs) & clear;
        ~batch_seq_ptr_guard() { clear(); }
    } seq_ptr_guard{ clear_batch_seq_ptrs };
    const uint32_t kv_alloc    = tgt_kv->get_kv_alloc_size();
    const uint32_t kv_n_stream = std::max<uint32_t>(1u, tgt_kv->get_n_stream());
    const int64_t  kv_tot_i64  = (int64_t) kv_alloc * (int64_t) kv_n_stream;
    GGML_ASSERT(kv_tot_i64 <= (int64_t) INT32_MAX);

    int32_t max_qsa_n_kv = 0;
    bool any_gdn = false;
    bool all_gdn = true;
    bool any_gdn_snap = false;
    bool any_gdn_main = false;

    for (int32_t b = 0; b < n_seqs; ++b) {
        const auto & src = inps[b];
        auto & dst       = st.batch_seqs[b];
        dst.valid_prev   = src.valid_prev;
        dst.anc_tok      = src.anc_tok;
        dst.anc_pos      = src.anc_pos;
        dst.seq_id       = src.seq_id;
        dst.h_prev       = src.valid_prev ? src.h_prev   : nullptr;
        dst.aux_prev     = src.valid_prev ? src.aux_prev : nullptr;
        dst.gdn_bnd_34   = src.gdn_bnd_34;
        dst.gdn_bnd_38   = src.gdn_bnd_38;
        for (int t = 0; t < 3; ++t) {
            dst.gdn_bnd_valid[t] = src.gdn_bnd_valid[t];
        }

        const uint32_t seq_stream = tgt_kv->get_seq_stream(src.seq_id);
        GGML_ASSERT(seq_stream < kv_n_stream);
        dst.kv_stream_off = (int32_t) ((int64_t) seq_stream * (int64_t) kv_alloc);

        bool have_explicit_qsa = (src.qsa_n_kv >= 0);
        for (int li = 0; have_explicit_qsa && li < n_layer; ++li) {
            if (src.qsa_n_kv > 0 && src.qsa_sel_slots[li] == nullptr) {
                have_explicit_qsa = false;
            }
        }
        if (have_explicit_qsa) {
            dst.qsa_n_kv = src.qsa_n_kv;
            for (int li = 0; li < n_layer; ++li) {
                if (dst.qsa_n_kv > 0) {
                    dst.qsa_sel_slots[li].assign(src.qsa_sel_slots[li], src.qsa_sel_slots[li] + dst.qsa_n_kv);
                    for (int32_t & c_idx : dst.qsa_sel_slots[li]) {
                        GGML_ASSERT(c_idx >= 0 && (uint32_t) c_idx < kv_alloc);
                        c_idx += dst.kv_stream_off;
                    }
                } else {
                    dst.qsa_sel_slots[li].clear();
                }
            }
        } else {
            std::vector<int32_t> cells;
            tgt_kv->get_seq_cells(src.seq_id, cells);
            const int32_t k_sel = st.env_cfg.k_sel_ovr > 0
                    ? st.env_cfg.k_sel_ovr
                    : (int32_t) model.hparams.dspine_k_sel;
            const int32_t w_loc = llama_dspine_env_config::resolve_fallback_w_loc(
                    k_sel,
                    (int32_t) model.hparams.dspine_w_loc,
                    st.env_cfg.fallback_wloc,
                    has_hybrid_idx);
            llama_dspine_env_config::select_fallback_kv_cells(
                    cells, k_sel, w_loc, st.env_cfg.fallback_mode);
            for (int32_t & c_idx : cells) {
                GGML_ASSERT(c_idx >= 0 && (uint32_t) c_idx < kv_alloc);
                c_idx += dst.kv_stream_off;
            }
            dst.qsa_n_kv = (int32_t) cells.size();
            for (int li = 0; li < n_layer; ++li) {
                dst.qsa_sel_slots[li] = cells;
            }
        }
        max_qsa_n_kv = std::max(max_qsa_n_kv, dst.qsa_n_kv);

        if (uses_gdn && tgt_recr != nullptr) {
            dst.gdn_cell      = tgt_recr->find_seq_cell(src.seq_id);
            dst.has_gdn_state = (dst.gdn_cell >= 0 && src.valid_prev);
            if (dst.has_gdn_state) {
                any_gdn = true;
                const bool is_snap = (s0_snap != nullptr && dst.gdn_cell >= gdn_snap_base);
                if (is_snap) any_gdn_snap = true;
                else         any_gdn_main = true;
            } else {
                all_gdn = false;
            }
        } else {
            dst.gdn_cell      = -1;
            dst.has_gdn_state = false;
            all_gdn           = false;
        }
    }

    if (any_gdn_snap && any_gdn_main) {
        // Mixed FP32 main GDN state + FP16 rollback snapshot planes in one batch: fall back safely to serial.
        return run_serial_fallback();
    }

    st.active        = true;
    st.n_seq         = n_seqs;
    st.valid_prev    = any_gdn && all_gdn; // encodes all_gdn_graph for batched cache reuse
    st.no_bridge     = !model_has_bridge || inps[0].no_bridge || st.env_cfg.no_bridge_ovr;
    st.use_ext_clsm  = false;
    st.capture_debug = inps[0].capture_debug;

    const int32_t ts_base = inps[0].tail_steps >= 0 ? inps[0].tail_steps : (model_has_tail ? n_prop : 0);
    const int32_t ts      = st.env_cfg.tail_steps_ovr >= 0 ? st.env_cfg.tail_steps_ovr : ts_base;
    st.tail_steps         = model_has_tail ? std::clamp<int32_t>(ts, 0, n_prop) : 0;
    const bool bypass_rerank = inps[0].no_selector || st.env_cfg.no_selector_ovr;
    st.use_selector       = (st.tail_steps == 0) && model_has_sel && !bypass_rerank;
    st.use_minitail       = (st.tail_steps == 0) && model_has_minitail && !bypass_rerank && !st.env_cfg.no_minitail_ovr;
    const int32_t meta_sel_topk = st.use_minitail
            ? (model.hparams.dspine_minitail_top_k > 0
                    ? (int32_t) model.hparams.dspine_minitail_top_k
                    : (model.hparams.dflash_selector_top_k > 0 ? (int32_t) model.hparams.dflash_selector_top_k : 32))
            : (model.hparams.dflash_selector_top_k > 0 ? (int32_t) model.hparams.dflash_selector_top_k : 16);
    st.sel_topk = st.env_cfg.sel_topk_ovr > 0 ? st.env_cfg.sel_topk_ovr : meta_sel_topk;

    const int32_t k_meta    = (int32_t) model.hparams.dspine_pass1_topk_cand;
    const int32_t k_default = inps[0].pass1_topk > 0 ? inps[0].pass1_topk
            : (inps[0].capture_debug ? k_meta : std::min<int32_t>(k_meta, 256));
    st.pass1_topk = st.env_cfg.topk_cand_ovr > 0 ? st.env_cfg.topk_cand_ovr : k_default;

    const int32_t default_fa_mode = cparams.flash_attn ? 2 : 0;
    const int32_t raw_fa_mode     = st.env_cfg.qsa_fa_ovr >= 0 ? st.env_cfg.qsa_fa_ovr : default_fa_mode;
    st.qsa_fa_mode = std::clamp<int32_t>(raw_fa_mode, 0, 2);

    // Host anchor embedding path when bridge & tail are disabled and tok_embd is host-readable.
    st.use_host_embd = false;
    bool all_tok_valid_host = (st.no_bridge && st.tail_steps == 0 &&
            model_tgt != nullptr && dspine_host_table_readable(model_tgt->tok_embd) &&
            model_tgt->tok_embd->ne[0] == H);
    for (int32_t b = 0; all_tok_valid_host && b < n_seqs; ++b) {
        if (inps[b].anc_tok < 0 || inps[b].anc_tok >= model_tgt->tok_embd->ne[1]) {
            all_tok_valid_host = false;
        }
    }
    if (all_tok_valid_host) {
        st.use_host_embd = true;
        st.batch_anc_embd_host.resize((size_t) n_seqs * (size_t) H);
        st.batch_anc_rms_host.resize((size_t) n_seqs);
        std::vector<float> scratch((size_t) H);
        for (int32_t b = 0; b < n_seqs; ++b) {
            float * dst_row = st.batch_anc_embd_host.data() + (size_t) b * (size_t) H;
            const float * row_ptr = dspine_dequant_row(model_tgt->tok_embd, (int32_t) inps[b].anc_tok, scratch);
            std::memcpy(dst_row, row_ptr, (size_t) H * sizeof(float));
            double ss = 0.0;
            for (int64_t i = 0; i < H; ++i) {
                ss += (double) dst_row[i] * (double) dst_row[i];
            }
            const float mean_sq = std::clamp<float>((float) (ss / (double) H), 1.0e-6f, 1.0e30f);
            st.batch_anc_rms_host[b] = std::sqrt(mean_sq);
        }
    } else if (model_tgt != nullptr) {
        dspine_ensure_tok_embd_dev(model_tgt);
        if (!st.no_bridge) {
            dspine_ensure_core_cache(model_tgt);
        }
    }

    // Ensure softmax(layer_fusion_weights) host table is loaded once.
    if (!st.layer_fusion_probs_loaded && model.dspine.layer_fusion_weights != nullptr &&
        model.dspine.layer_fusion_weights->type == GGML_TYPE_F32 &&
        model.dspine.layer_fusion_weights->ne[0] == 6 &&
        model.dspine.layer_fusion_weights->ne[1] == n_layer) {
        std::vector<float> w_raw((size_t) (6 * n_layer));
        if (dspine_host_table_readable(model.dspine.layer_fusion_weights)) {
            std::memcpy(w_raw.data(), model.dspine.layer_fusion_weights->data, w_raw.size() * sizeof(float));
        } else {
            ggml_backend_tensor_get(model.dspine.layer_fusion_weights, w_raw.data(), 0, w_raw.size() * sizeof(float));
        }
        st.layer_fusion_probs_host.resize(w_raw.size());
        for (int32_t li = 0; li < n_layer; ++li) {
            const float * src = w_raw.data() + (size_t) li * 6;
            float *       dst = st.layer_fusion_probs_host.data() + (size_t) li * 6;
            float mx = src[0];
            for (int k = 1; k < 6; ++k) mx = std::max(mx, src[k]);
            float sum = 0.0f;
            for (int k = 0; k < 6; ++k) {
                dst[k] = std::exp(src[k] - mx);
                sum += dst[k];
            }
            const float inv = (sum > 0.0f) ? (1.0f / sum) : (1.0f / 6.0f);
            for (int k = 0; k < 6; ++k) dst[k] *= inv;
        }
        st.layer_fusion_probs_loaded = true;
    }

    st.qsa_rot_k_n     = tgt_kv->get_attn_rot_k_n();
    st.qsa_rot_v_n     = tgt_kv->get_attn_rot_v_n();
    st.tgt_kv_gen      = tgt_kv->get_storage_gen();
    st.tgt_recr_gen    = tgt_recr ? tgt_recr->buffer_generation() : 0;
    st.tgt_kv_alloc    = kv_alloc;
    st.tgt_kv_n_stream = kv_n_stream;
    st.n_prop_active   = n_prop;
    st.qsa_n_kv        = max_qsa_n_kv;
    st.has_gdn_state   = any_gdn;
    st.gdn_from_snap   = any_gdn_snap;

    auto bucket_qsa_n_kv = [&](int32_t n_kv) -> int32_t {
        if (n_kv <= 0 || !st.env_cfg.qsa_bucket) {
            return n_kv;
        }
        static constexpr int32_t k_buckets[] = { 57, 121, 249, 505, 1017, 2048, 4096, 8192, 16384 };
        for (int32_t bk : k_buckets) {
            if (n_kv <= bk) {
                return bk;
            }
        }
        return n_kv;
    };
    st.qsa_n_kv_cap = bucket_qsa_n_kv(max_qsa_n_kv);

    sched_reserve();

    llama_token  dummy_tok     = inps[0].anc_tok;
    llama_pos    dummy_pos     = inps[0].anc_pos;
    int32_t      dummy_nseq    = 1;
    llama_seq_id dummy_sid     = inps[0].seq_id;
    llama_seq_id * dummy_sid_p = &dummy_sid;
    int8_t       dummy_out     = 0;

    llama_ubatch ubatch = {};
    ubatch.b_equal_seqs = false;
    ubatch.n_tokens     = 1;
    ubatch.n_seq_tokens = 1;
    ubatch.n_seqs       = 1;
    ubatch.n_seqs_unq   = 1;
    ubatch.token        = &dummy_tok;
    ubatch.pos          = &dummy_pos;
    ubatch.n_seq_id     = &dummy_nseq;
    ubatch.seq_id       = &dummy_sid_p;
    ubatch.seq_id_unq   = &dummy_sid;
    ubatch.output       = &dummy_out;

    ggml_status status = GGML_STATUS_SUCCESS;
    llm_graph_result * res = process_ubatch(ubatch, LLM_GRAPH_TYPE_DECODER, nullptr, status);
    st.active = false;
    st.n_seq  = 1;
    clear_batch_seq_ptrs();

    const bool have_markov_out   = (res != nullptr &&
                                    res->get_dspine_sel_cand()  != nullptr &&
                                    res->get_dspine_sel_unary() != nullptr &&
                                    res->get_dspine_sel_gate()  != nullptr);
    const bool have_minitail_out = (res != nullptr &&
                                    st.use_minitail &&
                                    res->get_dspine_sel_cand()  != nullptr &&
                                    res->get_dspine_sel_unary() != nullptr &&
                                    res->get_dspine_h_raw()     != nullptr);
    const bool have_tail_out     = (res != nullptr && !res->get_dspine_tail_tokens().empty());
    const bool have_tok_out      = (res != nullptr && res->get_dspine_tokens() != nullptr);
    if (res == nullptr || status != GGML_STATUS_SUCCESS ||
        (!have_markov_out && !have_minitail_out && !have_tail_out && !have_tok_out)) {
        LLAMA_LOG_ERROR("%s: batched DSpine2 graph compute failed (n_seqs=%d, status=%d)\n",
                __func__, n_seqs, (int) status);
        return -1;
    }

    synchronize();

    // Resolve host shortlist pointer once.
    const int32_t * sl_ptr = nullptr;
    int64_t         n_sl   = 0;
    if (const ggml_tensor * sl_t = model.dspine.shortlist_ids) {
        n_sl = sl_t->ne[0];
        if (dspine_host_table_readable(sl_t)) {
            sl_ptr = reinterpret_cast<const int32_t *>(sl_t->data);
        } else {
            if (!st.shortlist_host_loaded) {
                st.shortlist_host.resize((size_t) n_sl);
                ggml_backend_tensor_get(sl_t, st.shortlist_host.data(), 0, (size_t) n_sl * sizeof(int32_t));
                st.shortlist_host_loaded = true;
            }
            sl_ptr = st.shortlist_host.data();
        }
    }

    const int64_t M = (int64_t) n_prop * (int64_t) n_seqs;
    std::vector<float> tmp_probs((size_t) n_prop, 1.0f);

    if (have_minitail_out) {
        ggml_tensor * t_cand  = res->get_dspine_sel_cand();
        ggml_tensor * t_unary = res->get_dspine_sel_unary();
        ggml_tensor * t_h_raw = res->get_dspine_h_raw();
        ggml_tensor * t_gate  = have_markov_out ? res->get_dspine_sel_gate() : nullptr;
        const int32_t top_k = (int32_t) t_cand->ne[0];
        const int32_t rank  = (t_gate != nullptr) ? (int32_t) t_gate->ne[0] : 0;

        st.sel_cand .resize((size_t) top_k * (size_t) M);
        st.sel_unary.resize((size_t) top_k * (size_t) M);
        st.mt_h_raw .resize((size_t) H     * (size_t) M);
        ggml_backend_tensor_get(t_cand,  st.sel_cand .data(), 0, st.sel_cand .size() * sizeof(int32_t));
        ggml_backend_tensor_get(t_unary, st.sel_unary.data(), 0, st.sel_unary.size() * sizeof(float));
        ggml_backend_tensor_get(t_h_raw, st.mt_h_raw .data(), 0, st.mt_h_raw .size() * sizeof(float));
        if (t_gate != nullptr) {
            st.sel_gate.resize((size_t) rank * (size_t) M);
            ggml_backend_tensor_get(t_gate, st.sel_gate.data(), 0, st.sel_gate.size() * sizeof(float));
        }

        const int64_t t_mt0 = ggml_time_us();
        for (int32_t b = 0; b < n_seqs; ++b) {
            const int32_t n_copy = std::min<int32_t>(n_prop, max_out_per_seq[b]);
            float * p_dst = (out_probs != nullptr && out_probs[b] != nullptr) ? out_probs[b] : tmp_probs.data();
            const int32_t * cand_b  = st.sel_cand .data() + (size_t) b * (size_t) (n_prop * top_k);
            const float   * unary_b = st.sel_unary.data() + (size_t) b * (size_t) (n_prop * top_k);
            const float   * h_raw_b = st.mt_h_raw .data() + (size_t) b * (size_t) (n_prop * H);
            const float   * gate_b  = (t_gate != nullptr) ? (st.sel_gate.data() + (size_t) b * (size_t) (n_prop * rank)) : nullptr;
            const float   * emb_b   = st.use_host_embd ? (st.batch_anc_embd_host.data() + (size_t) b * (size_t) H) : nullptr;
            if (!dspine_run_minitail_walk(model, model_tgt, st, cparams.n_threads, n_prop, n_copy, top_k, rank,
                    sl_ptr, n_sl, (int32_t) inps[b].anc_tok, out_tokens[b], p_dst,
                    cand_b, unary_b, h_raw_b, gate_b, emb_b)) {
                LLAMA_LOG_ERROR("%s: batched MiniTail-GRU walk failed for seq idx %d\n", __func__, b);
                return -1;
            }
            out_counts[b] = n_copy;
        }
        const int64_t mt_dt = ggml_time_us() - t_mt0;
        st.mt_walk_calls += 1;
        st.mt_walk_us    += mt_dt;
        if (st.env_cfg.profile_sel) {
            const int64_t step_dt = ggml_time_us() - t_step0;
            st.step_calls += 1;
            st.step_us    += step_dt;
            if (st.step_calls <= 5 || (st.step_calls % 20) == 0) {
                const int n_splits = sched ? ggml_backend_sched_get_n_splits(sched.get()) : -1;
                LLAMA_LOG_INFO("%s: [batch-minitail] n_seq=%d call=%" PRId64 " t_dft=%.2f ms (avg=%.2f ms) mt=%.3f ms splits=%d reused=%d/%" PRId64 " qsa_kv=%d/%d\n",
                        __func__, n_seqs, st.step_calls,
                        (double) step_dt / 1000.0, (double) st.step_us / (1000.0 * (double) st.step_calls),
                        (double) mt_dt / 1000.0, n_splits, n_reused, st.step_calls, st.qsa_n_kv, st.qsa_n_kv_cap);
            }
        }
    } else if (have_markov_out) {
        ggml_tensor * t_cand  = res->get_dspine_sel_cand();
        ggml_tensor * t_unary = res->get_dspine_sel_unary();
        ggml_tensor * t_gate  = res->get_dspine_sel_gate();
        const int32_t top_k = (int32_t) t_cand->ne[0];
        const int32_t rank  = (int32_t) t_gate->ne[0];

        st.sel_cand .resize((size_t) top_k * (size_t) M);
        st.sel_unary.resize((size_t) top_k * (size_t) M);
        st.sel_gate .resize((size_t) rank  * (size_t) M);
        ggml_backend_tensor_get(t_cand,  st.sel_cand .data(), 0, st.sel_cand .size() * sizeof(int32_t));
        ggml_backend_tensor_get(t_unary, st.sel_unary.data(), 0, st.sel_unary.size() * sizeof(float));
        ggml_backend_tensor_get(t_gate,  st.sel_gate .data(), 0, st.sel_gate .size() * sizeof(float));

        const int64_t t_sel0 = ggml_time_us();
        for (int32_t b = 0; b < n_seqs; ++b) {
            const int32_t n_copy = std::min<int32_t>(n_prop, max_out_per_seq[b]);
            float * p_dst = (out_probs != nullptr && out_probs[b] != nullptr) ? out_probs[b] : tmp_probs.data();
            const int32_t * cand_b  = st.sel_cand .data() + (size_t) b * (size_t) (n_prop * top_k);
            const float   * unary_b = st.sel_unary.data() + (size_t) b * (size_t) (n_prop * top_k);
            const float   * gate_b  = st.sel_gate .data() + (size_t) b * (size_t) (n_prop * rank);
            if (!dspine_run_selector_walk(model, st, n_prop, n_copy, top_k, rank,
                    sl_ptr, n_sl, (int32_t) inps[b].anc_tok, out_tokens[b], p_dst,
                    cand_b, unary_b, gate_b)) {
                LLAMA_LOG_ERROR("%s: batched host Markov selector walk failed for seq idx %d\n", __func__, b);
                return -1;
            }
            out_counts[b] = n_copy;
        }
        const int64_t sel_dt = ggml_time_us() - t_sel0;
        st.sel_walk_calls += 1;
        st.sel_walk_us    += sel_dt;
        if (st.env_cfg.profile_sel) {
            const int64_t step_dt = ggml_time_us() - t_step0;
            st.step_calls += 1;
            st.step_us    += step_dt;
            if (st.step_calls <= 5 || (st.step_calls % 20) == 0) {
                const int n_splits = sched ? ggml_backend_sched_get_n_splits(sched.get()) : -1;
                LLAMA_LOG_INFO("%s: [batch-sel-walk] n_seq=%d call=%" PRId64 " t_dft=%.2f ms (avg=%.2f ms) sel=%.3f ms splits=%d reused=%d/%" PRId64 " qsa_kv=%d/%d (top_k=%d, rank=%d)\n",
                        __func__, n_seqs, st.step_calls,
                        (double) step_dt / 1000.0, (double) st.step_us / (1000.0 * (double) st.step_calls),
                        (double) sel_dt / 1000.0, n_splits, n_reused, st.step_calls, st.qsa_n_kv, st.qsa_n_kv_cap,
                        top_k, rank);
            }
        }
    } else if (have_tail_out) {
        const auto & tail_ts = res->get_dspine_tail_tokens();
        const int32_t n_tail = (int32_t) tail_ts.size();
        std::vector<int32_t> tail_buf((size_t) n_tail * (size_t) n_seqs);
        for (int32_t s = 0; s < n_tail; ++s) {
            ggml_backend_tensor_get(tail_ts[s], tail_buf.data() + (size_t) s * (size_t) n_seqs,
                    0, (size_t) n_seqs * sizeof(int32_t));
        }
        std::vector<int32_t> p1_buf;
        if (n_tail < n_prop && res->get_dspine_tokens() != nullptr) {
            p1_buf.resize((size_t) M);
            ggml_backend_tensor_get(res->get_dspine_tokens(), p1_buf.data(), 0, (size_t) M * sizeof(int32_t));
        }
        if (n_tail < n_prop && p1_buf.size() < (size_t) M) {
            LLAMA_LOG_ERROR("%s: batched tail output incomplete (n_tail=%d < n_prop=%d) without Pass-1 fallback buffer\n",
                    __func__, n_tail, n_prop);
            return -1;
        }
        for (int32_t b = 0; b < n_seqs; ++b) {
            const int32_t n_copy = std::min<int32_t>(n_prop, max_out_per_seq[b]);
            for (int32_t s = 0; s < n_copy; ++s) {
                out_tokens[b][s] = (s < n_tail) ? tail_buf[(size_t) s * (size_t) n_seqs + b]
                                                : p1_buf[(size_t) b * (size_t) n_prop + s];
            }
            out_counts[b] = n_copy;
            if (out_probs != nullptr && out_probs[b] != nullptr) {
                for (int32_t s = 0; s < n_copy; ++s) {
                    out_probs[b][s] = 1.0f;
                }
            }
        }
        if (st.env_cfg.profile_sel) {
            const int64_t step_dt = ggml_time_us() - t_step0;
            st.step_calls += 1;
            st.step_us    += step_dt;
            if (st.step_calls <= 5 || (st.step_calls % 20) == 0) {
                const int n_splits = sched ? ggml_backend_sched_get_n_splits(sched.get()) : -1;
                LLAMA_LOG_INFO("%s: [batch-tail] n_seq=%d call=%" PRId64 " t_dft=%.2f ms (avg=%.2f ms) splits=%d reused=%d/%" PRId64 " qsa_kv=%d/%d tail=%d\n",
                        __func__, n_seqs, st.step_calls,
                        (double) step_dt / 1000.0, (double) st.step_us / (1000.0 * (double) st.step_calls),
                        n_splits, n_reused, st.step_calls, st.qsa_n_kv, st.qsa_n_kv_cap, n_tail);
            }
        }
    } else {
        st.out_tokens.resize((size_t) M);
        ggml_backend_tensor_get(res->get_dspine_tokens(), st.out_tokens.data(), 0, (size_t) M * sizeof(int32_t));
        const bool host_map_sl = (st.tail_steps == 0 && model.dspine.shortlist_ids != nullptr &&
                                  dspine_host_table_readable(model.dspine.shortlist_ids));
        for (int32_t b = 0; b < n_seqs; ++b) {
            const int32_t n_copy = std::min<int32_t>(n_prop, max_out_per_seq[b]);
            for (int32_t s = 0; s < n_copy; ++s) {
                int32_t tok = st.out_tokens[(size_t) b * (size_t) n_prop + s];
                if (host_map_sl) {
                    if (tok < 0 || tok >= n_sl) {
                        LLAMA_LOG_ERROR("%s: batched shortlist argmax local index %d out of range [0, %" PRId64 ")\n",
                                __func__, tok, n_sl);
                        return -1;
                    }
                    tok = sl_ptr[tok];
                }
                out_tokens[b][s] = tok;
            }
            out_counts[b] = n_copy;
            if (out_probs != nullptr && out_probs[b] != nullptr) {
                for (int32_t s = 0; s < n_copy; ++s) {
                    out_probs[b][s] = 1.0f;
                }
            }
        }
        if (st.env_cfg.profile_sel) {
            const int64_t step_dt = ggml_time_us() - t_step0;
            st.step_calls += 1;
            st.step_us    += step_dt;
            if (st.step_calls <= 5 || (st.step_calls % 20) == 0) {
                const int n_splits = sched ? ggml_backend_sched_get_n_splits(sched.get()) : -1;
                LLAMA_LOG_INFO("%s: [batch-step] n_seq=%d call=%" PRId64 " t_dft=%.2f ms (avg=%.2f ms) splits=%d reused=%d/%" PRId64 " qsa_kv=%d/%d\n",
                        __func__, n_seqs, st.step_calls,
                        (double) step_dt / 1000.0, (double) st.step_us / (1000.0 * (double) st.step_calls),
                        n_splits, n_reused, st.step_calls, st.qsa_n_kv, st.qsa_n_kv_cap);
            }
        }
    }

    if (inps[0].capture_debug) {
        if (ggml_tensor * t_h = res->get_dspine_h_raw()) {
            const size_t n = (size_t) ggml_nelements(t_h);
            st.debug_h_raw.resize(n);
            ggml_backend_tensor_get(t_h, st.debug_h_raw.data(), 0, n * sizeof(float));
        }
        if (ggml_tensor * t_p1 = res->get_dspine_p1_logits()) {
            const size_t n = (size_t) ggml_nelements(t_p1);
            st.debug_p1_logits.resize(n);
            ggml_backend_tensor_get(t_p1, st.debug_p1_logits.data(), 0, n * sizeof(float));
        }
    }

    return n_seqs;
}

bool llama_dspine_warmup(struct llama_context * ctx_dft) {
    if (ctx_dft == nullptr || ctx_dft->get_model().arch != LLM_ARCH_DSPINE) {
        return false;
    }
    const auto & cp = ctx_dft->get_cparams();
    if (cp.ctx_other == nullptr) {
        return false;
    }
    const llama_model * model_tgt = llama_get_model(cp.ctx_other);
    if (model_tgt == nullptr) {
        return false;
    }
    const auto & m = ctx_dft->get_model();
    auto & st = ctx_dft->dspine_step();
    ensure_dspine_env_loaded(st);

    const bool has_bridge = (m.hparams.dspine_bridge_hops > 0 && m.dspine.bridge_core_ids != nullptr && !st.env_cfg.no_bridge_ovr);
    const bool has_tail   = (m.hparams.dspine_tail_steps > 0 && m.dspine.tail_h_norm != nullptr && st.env_cfg.tail_steps_ovr != 0);

    // Pre-stage QSA Hadamard rotation matrices if target uses quantized KV with attn_rot enabled
    // (0 bytes when disabled).
    {
        const llama_kv_cache         * tgt_kv = nullptr;
        const llama_memory_recurrent * tgt_recr_unused = nullptr;
        bool has_hyb_unused = false;
        dspine_resolve_target_memory(cp.ctx_other->get_memory(), tgt_kv, tgt_recr_unused, has_hyb_unused);
        if (tgt_kv != nullptr) {
            ctx_dft->dspine_ensure_qsa_rot_tensors(tgt_kv);
        }
    }

    // Zero-overhead CLSM-DFlash path: when both Bridge and Tail are disabled and target tok_embd
    // is host-readable, we dequantize the single anchor row on host (zero ION RAM, zero warmup cost).
    if (!has_bridge && !has_tail && dspine_host_table_readable(model_tgt->tok_embd) &&
        model_tgt->tok_embd->ne[0] == (int64_t) m.hparams.n_embd) {
        LLAMA_LOG_INFO("%s: CLSM-DFlash zero-bridge/zero-tail mode: skipping device tok_embd mirror & bridge core cache (0 MiB extra ION)\n",
                __func__);
        return true;
    }

    bool ok = ctx_dft->dspine_ensure_tok_embd_dev(model_tgt);
    if (has_bridge) {
        ok = ctx_dft->dspine_ensure_core_cache(model_tgt) || ok;
    }
    return ok;
}

int32_t llama_dspine_draft_step(
        struct llama_context          * ctx_dft,
        const llama_dspine_step_input * inp,
        llama_token                   * out_tokens,
        int32_t                         max_out) {
    if (ctx_dft == nullptr) {
        return -1;
    }
    return ctx_dft->dspine_draft_step(inp, out_tokens, max_out);
}

int32_t llama_dspine_draft_batch(
        struct llama_context          * ctx_dft,
        int32_t                         n_seqs,
        const llama_dspine_step_input * inps,
        llama_token                  ** out_tokens,
        const int32_t                 * max_out_per_seq,
        int32_t                       * out_counts,
        float                        ** out_probs) {
    if (ctx_dft == nullptr) {
        return -1;
    }
    return ctx_dft->dspine_draft_batch(n_seqs, inps, out_tokens, max_out_per_seq, out_counts, out_probs);
}

const float * llama_dspine_get_debug_h_raw(const struct llama_context * ctx_dft, size_t * out_n) {
    if (ctx_dft == nullptr) {
        if (out_n) *out_n = 0;
        return nullptr;
    }
    const auto & v = ctx_dft->dspine_step().debug_h_raw;
    if (out_n) *out_n = v.size();
    return v.empty() ? nullptr : v.data();
}

const float * llama_dspine_get_debug_p1_logits(const struct llama_context * ctx_dft, size_t * out_n) {
    if (ctx_dft == nullptr) {
        if (out_n) *out_n = 0;
        return nullptr;
    }
    const auto & v = ctx_dft->dspine_step().debug_p1_logits;
    if (out_n) *out_n = v.size();
    return v.empty() ? nullptr : v.data();
}

const float * llama_dspine_get_last_probs(const struct llama_context * ctx_dft, size_t * out_n) {
    if (ctx_dft == nullptr) {
        if (out_n) *out_n = 0;
        return nullptr;
    }
    const auto & v = ctx_dft->dspine_step().out_probs;
    if (out_n) *out_n = v.size();
    return v.empty() ? nullptr : v.data();
}

