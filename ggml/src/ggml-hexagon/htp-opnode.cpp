#include "htp-opnode.h"

#include "htp/allreduce-ops.h"
#include "htp/argsort-ops.h"
#include "htp/binary-ops.h"
#include "htp/cumsum-ops.h"
#include "htp/diag-ops.h"
#include "htp/dsv4-hc-ops.h"
#include "htp/fill-ops.h"
#include "htp/flash-attn-ops.h"
#include "htp/gated-delta-net-ops.h"
#include "htp/get-rows-ops.h"
#include "htp/glu-ops.h"
#include "htp/lightning-indexer-ops.h"
#include "htp/matmul-ops.h"
#include "htp/pad-ops.h"
#include "htp/repeat-ops.h"
#include "htp/roll-ops.h"
#include "htp/softmax-ops.h"
#include "htp/solve-tri-ops.h"
#include "htp/ssm-conv.h"
#include "htp/sum-rows-ops.h"
#include "htp/top-k-mask-ops.h"
#include "htp/unary-ops.h"
#include "htp/upscale-ops.h"

#include <stdio.h>

std::string htp_opnode::name() const {
    // fused MoE weight normalisation (SUM_ROWS+CLAMP+DIV -> one op, see htp-fusion.cpp). The opcode is
    // HTP_OP_DIV so the generic binary-op naming below would report "DIV_NX", which hides the rewrite.
    if (opcode == HTP_OP_DIV && params[15] == HTP_BINARY_VARIANT_ROWNORM && !fused.empty()) {
        return "SUM_ROWS+CLAMP+DIV";
    }
    if (opcode == HTP_OP_ADD && params[15] == HTP_BINARY_VARIANT_WEIGHTED_SUM && !fused.empty()) {
        return "MUL+ADD_WSUM";
    }
    if (opcode == HTP_OP_ADD && params[15] == HTP_BINARY_VARIANT_MUL_SCALAR_ADD && !fused.empty()) {
        return "MUL_SCALAR+ADD";
    }
    if (opcode == HTP_OP_ADD && params[15] == HTP_BINARY_VARIANT_WEIGHTED_SUM_SHEXP && !fused.empty()) {
        return inputs.size() >= 5 ? "MUL+ADD_WSUM+SHEXP+ADD" : "MUL+ADD_WSUM+SHEXP";
    }
    if (opcode == HTP_OP_ADD && params[15] == HTP_BINARY_VARIANT_DFLASH2_CONV && !fused.empty()) {
        return "DFLASH2_CONV";
    }
    if (opcode == HTP_OP_ADD && params[15] == HTP_BINARY_VARIANT_DFLASH2_CONV_ADD && !fused.empty()) {
        return "DFLASH2_CONV+ADD";
    }
    if (opcode == HTP_OP_GLU_SIGMOID && params[15] == HTP_GLU_VARIANT_RMS_SIGMOID && !fused.empty()) {
        return "RMS_NORM+SIGMOID+MUL";
    }
    if (opcode == HTP_OP_GLU_SWIGLU && params[15] == HTP_GLU_VARIANT_RMS_SIGMOID && !fused.empty()) {
        return "RMS_NORM+SILU+MUL";
    }
    if (opcode == HTP_OP_UNARY_SOFTPLUS && params[15] == HTP_UNARY_VARIANT_ADD_SOFTPLUS && !fused.empty()) {
        return "ADD+SOFTPLUS";
    }
    if (opcode == HTP_OP_UNARY_SOFTPLUS && params[15] == HTP_UNARY_VARIANT_GDN_GATE_PREP && !fused.empty()) {
        return "GDN_GATE_PREP";
    }
    if (opcode == HTP_OP_UNARY_SOFTPLUS && params[15] == HTP_UNARY_VARIANT_GDN_GATE_BETA && !fused.empty()) {
        return "GDN_GATE_BETA_PREP";
    }
    if ((opcode == HTP_OP_MUL_MAT_ID || opcode == HTP_OP_MUL_MAT_ID_SLAB ||
         opcode == HTP_OP_MUL_MAT_ID_SLAB_N || opcode == HTP_OP_MUL_MAT_ID_CHUNKS) &&
        (params[15] == HTP_MM_VARIANT_SWIGLU_MMID ||
         (opcode == HTP_OP_MUL_MAT_ID_SLAB_N && params[15] == HTP_MM_VARIANT_SWIGLU_MMID_COLOCATED)) &&
        !fused.empty()) {
        return opcode == HTP_OP_MUL_MAT_ID_CHUNKS ? "SWIGLU+MUL_MAT_ID_CHUNKS"
             : opcode == HTP_OP_MUL_MAT_ID_SLAB_N ? "SWIGLU+MUL_MAT_ID_SLAB_N"
             : opcode == HTP_OP_MUL_MAT_ID_SLAB   ? "SWIGLU+MUL_MAT_ID_SLAB"
                                                  : "SWIGLU+MUL_MAT_ID";
    }

    if (opcode == HTP_OP_ARGMAX && params[15] == HTP_ARGMAX_FLAG_ADD_LOGIT) {
        return "ADD+ARGMAX+GET_ROWS";
    }

    switch (opcode) {
        case HTP_OP_MDEV_GROUP:    return "MDEV_GROUP";
        case HTP_OP_CPY_FENCE:     return "CPY+FENCE";
        case HTP_OP_FENCE:         return (node && node->op_params[1] == 0) ? "FENCE_WAIT" : "FENCE_SIGNAL";
        case HTP_OP_ALLREDUCE:     return "ALLREDUCE";
        case HTP_OP_ALLREDUCE_ADD: return "ALLREDUCE+ADD";
        case HTP_OP_HADAMARD:      return "MUL_MAT_HADAMARD";
        case HTP_OP_MUL_MAT_NX:    return "MUL_MAT_NX";
        case HTP_OP_MUL_MAT_ID_NX: return "MUL_MAT_ID_NX";
        case HTP_OP_MUL_MAT_ID_SLAB:      return "MUL_MAT_ID_SLAB";
        case HTP_OP_MUL_MAT_ID_SLAB_NX:   return "MUL_MAT_ID_SLAB_NX";
        case HTP_OP_MUL_MAT_ID_SLAB_N:    return "MUL_MAT_ID_SLAB_N";
        case HTP_OP_MUL_MAT_ID_CHUNKS_NX: return "MUL_MAT_ID_CHUNKS_NX";
        case HTP_OP_MUL_MAT_ID_CHUNKS:    return "MUL_MAT_ID_CHUNKS";
        case HTP_OP_MUL_MAT_ID_REGISTRY:  return "MUL_MAT_ID_REGISTRY";
        case HTP_OP_MOE_MAP_SLOTS:        return "MOE_MAP_SLOTS";
        case HTP_OP_TOP_K_MASK:           return "TOP_K_MASK";
        case HTP_OP_ADD:
        case HTP_OP_SUB:
        case HTP_OP_MUL:
        case HTP_OP_DIV:
            if (!fused.empty()) {
                const auto * kp = kparams<htp_binary_kernel_params>();
                if (kp->kernel_type != HTP_BINARY_KERNEL_SCALAR) {
                    switch (opcode) {
                        case HTP_OP_ADD: return "ADD_NX";
                        case HTP_OP_SUB: return "SUB_NX";
                        case HTP_OP_MUL: return "MUL_NX";
                        case HTP_OP_DIV: return "DIV_NX";
                        default: break;
                    }
                }
            }
            break;
        default:
            break;
    }

    if (!node) {
        return "";
    }
    if (htp_is_hadamard(node)) {
        return "MUL_MAT_HADAMARD";
    }

    std::string res = ggml_op_desc(node);
    for (const auto * t : fused) {
        res += "+";
        res += ggml_op_desc(t);
    }
    return res;
}

static const char * format_tensor_name(const struct ggml_tensor * t) {
    return t ? t->name : "NONE";
}

static std::string format_tensor_dims(const struct ggml_tensor * t) {
    if (!t) {
        return "NONE";
    }
    char buf[64];
    if (t->ne[2] == 1 && t->ne[3] == 1) {
        snprintf(buf, sizeof(buf), "%d:%d", (int) t->ne[0], (int) t->ne[1]);
    } else {
        snprintf(buf, sizeof(buf), "%d:%d:%d:%d", (int) t->ne[0], (int) t->ne[1], (int) t->ne[2], (int) t->ne[3]);
    }
    return buf;
}

static const char * format_tensor_type(const struct ggml_tensor * t) {
    return t ? ggml_type_name(t->type) : "NONE";
}

static std::string format_tensor_strides(const struct ggml_tensor * t) {
    if (!t) {
        return "NONE";
    }
    char buf[64];
    const char * c = ggml_is_contiguous(t) ? "" : "!";
    if (t->ne[2] == 1 && t->ne[3] == 1) {
        snprintf(buf, sizeof(buf), "%zu:%zu%s", (size_t) t->nb[0], (size_t) t->nb[1], c);
    } else {
        snprintf(buf, sizeof(buf), "%zu:%zu:%zu:%zu%s", (size_t) t->nb[0], (size_t) t->nb[1], (size_t) t->nb[2], (size_t) t->nb[3], c);
    }
    return buf;
}

static const char * format_tensor_buff(const struct ggml_tensor * t) {
    if (t && t->buffer) {
        return ggml_backend_buffer_name(t->buffer);
    }
    return "NONE";
}

template <typename Fn>
static std::string format_op_tensors(const htp_opnode & node, Fn fn) {
    std::string res;
    const auto & inputs  = node.get_inputs();
    const auto & outputs = node.get_outputs();

    if (!inputs.empty()) {
        for (size_t i = 0; i < inputs.size(); i++) {
            if (i > 0) res += " x ";
            res += fn(inputs[i]);
        }
        res += " -> ";
    }

    if (outputs.empty()) {
        res += fn(node.dst());
    } else {
        for (size_t i = 0; i < outputs.size(); i++) {
            if (i > 0) res += " x ";
            res += fn(outputs[i]);
        }
    }
    return res;
}

static std::string format_kernel_params(const htp_opnode & node) {
    char str[128];
    const size_t max_size = sizeof(str);

    if (node.opcode == HTP_OP_MUL_MAT || node.opcode == HTP_OP_MUL_MAT_ID ||
        node.opcode == HTP_OP_MUL_MAT_NX || node.opcode == HTP_OP_MUL_MAT_ID_NX ||
        node.opcode == HTP_OP_MUL_MAT_ADD || node.opcode == HTP_OP_MUL_MAT_ID_SLAB ||
        node.opcode == HTP_OP_MUL_MAT_ID_SLAB_NX || node.opcode == HTP_OP_MUL_MAT_ID_SLAB_N ||
        node.opcode == HTP_OP_MUL_MAT_ID_CHUNKS || node.opcode == HTP_OP_MUL_MAT_ID_CHUNKS_NX ||
        node.opcode == HTP_OP_MUL_MAT_ID_REGISTRY) {
        const auto * kparams = node.kparams<htp_mm_kernel_params>();
        const char * path = "unknown";
        int32_t type = kparams->kernel_type;
        if (type == HTP_MM_KERNEL_HMX_2D_HC_PRE) {
            path = "hmx-hc-pre";
        } else if (type == HTP_MM_KERNEL_HVX_2D_HC_PRE) {
            path = "hvx-hc-pre";
        } else if (type == HTP_MM_KERNEL_HMX_2D || type == HTP_MM_KERNEL_HMX_BATCHED) {
            path = (kparams->tile_size > 0) ? "hmx-tiled" : "hmx-flat";
        } else if (type == HTP_MM_KERNEL_HVX_F16_F16_VTCM || type == HTP_MM_KERNEL_HVX_F32_F32_VTCM ||
                   type == HTP_MM_KERNEL_HVX_BF16_F32_VTCM) {
            path = "hvx-flat";
        } else if (type == HTP_MM_KERNEL_HVX_QUANT_ROW || type == HTP_MM_KERNEL_HVX_QUANT_BLOCK) {
            path = "hvx-tiled";
        }
        snprintf(str, max_size, "%s nhvx %u vtcm %u", path, (unsigned int) kparams->n_hvx, (unsigned int) kparams->vtcm_size);
    } else if (node.opcode == HTP_OP_FLASH_ATTN_EXT) {
        const auto * kparams = node.kparams<htp_fa_kernel_params>();
        const char * path = "unknown";
        int32_t type = kparams->kernel_type;
        if (type == HTP_FA_KERNEL_HMX) {
            if ((kparams->flags & HTP_FA_FLAG_QSA_GATHER) != 0) {
                path = kparams->u.hmx.pipeline ? "hmx-pipe+qsa-gather" : "hmx-seq+qsa-gather";
            } else {
                path = kparams->u.hmx.pipeline ? "hmx-pipe" : "hmx-seq";
            }
        } else if (type == HTP_FA_KERNEL_HVX) {
            path = "hvx";
        }
        snprintf(str, max_size, "%s nhvx %u vtcm %u Br %u Bc %u blocks %u", path,
                 (unsigned int) kparams->n_hvx, (unsigned int) kparams->vtcm_size,
                 (unsigned int) kparams->Br, (unsigned int) kparams->Bc, (unsigned int) kparams->n_kv_blocks);
    } else if (htp_op_is_unary(node.opcode)) {
        const auto * kparams = node.kparams<htp_unary_kernel_params>();
        snprintf(str, max_size, "%s nhvx %u vtcm %u", kparams->col_tile ? "wide-row" : "row-block",
                 (unsigned int) kparams->n_hvx, (unsigned int) kparams->vtcm_size);
    } else if (node.opcode == HTP_OP_MDEV_GROUP && node.node) {
        snprintf(str, max_size, "idx %d count %d", (int) node.node->op_params[0], (int) node.dst()->ne[1]);
    } else if (node.opcode == HTP_OP_MOE_MAP_SLOTS) {
        snprintf(str, max_size, "layer %d node %d slots %d ids %d",
                 (int) node.params[0], (int) node.params[1], (int) node.params[2], (int) node.params[3]);
    } else if ((node.opcode == HTP_OP_FENCE || node.opcode == HTP_OP_CPY_FENCE) && node.node) {
        snprintf(str, max_size, "seq 0x%x", (uint32_t) node.node->op_params[0]);
    } else if (node.opcode == HTP_OP_ALLREDUCE && node.node) {
        snprintf(str, max_size, "seq 0x%x -> 0x%x", (uint32_t) node.node->op_params[0], (uint32_t) node.node->op_params[1]);
    } else if (node.opcode == HTP_OP_SSM_CONV) {
        const auto * kparams = node.kparams<htp_ssm_conv_kernel_params>();
        const char * mode = kparams->direct ? "direct" : (kparams->n_t == 1 ? "decode" : "prefill");
        snprintf(str, max_size, "%s nhvx %u vtcm %u", mode,
                 (unsigned int) kparams->n_hvx, (unsigned int) kparams->vtcm_size);
    } else if (node.opcode == HTP_OP_SOFTMAX) {
        const auto * kparams = node.kparams<htp_softmax_kernel_params>();
        snprintf(str, max_size, "k%d nhvx %u vtcm %u", (int) kparams->kernel_type,
                 (unsigned int) kparams->n_hvx, (unsigned int) kparams->vtcm_size);
    } else if (node.opcode == HTP_OP_GATED_DELTA_NET) {
        const auto * kparams = node.kparams<htp_gdn_kernel_params>();
        const char * path = (kparams->kernel_type == HTP_GDN_KERNEL_HMX_CHUNKED) ? "hmx-chunked" : "hvx-recurrent";
        snprintf(str, max_size, "%s-%s%s nhvx %u vtcm %u", path, kparams->kda ? "kda" : "scalar",
                 kparams->l2_norm_qk ? "-l2" : "",
                 (unsigned int) kparams->n_hvx, (unsigned int) kparams->vtcm_size);
    } else if (node.opcode == HTP_OP_DSV4_HC_PRE) {
        const auto * kparams = node.kparams<htp_dsv4_hc_pre_kernel_params>();
        const char * ktype_str = kparams->kernel_type == HTP_DSV4_HC_PRE_KERNEL_GATED ? "gated" : "plain";
        snprintf(str, max_size, "%s nhvx %u vtcm %u", ktype_str,
                 (unsigned int) kparams->n_hvx, (unsigned int) kparams->vtcm_size);
    } else if (node.opcode == HTP_OP_DSV4_HC_POST) {
        const auto * kparams = node.kparams<htp_dsv4_hc_post_kernel_params>();
        const char * ktype_str = kparams->kernel_type == HTP_DSV4_HC_POST_KERNEL_COMB ? "comb" :
                                 kparams->kernel_type == HTP_DSV4_HC_POST_KERNEL_IDENTITY_RMS_MUL ? "identity-rms-mul" :
                                 kparams->kernel_type == HTP_DSV4_HC_POST_KERNEL_IDENTITY_RMS ? "identity-rms" : "identity";
        snprintf(str, max_size, "%s%s nhvx %u vtcm %u", ktype_str,
                 kparams->post_sigmoid ? "-sig" : "",
                 (unsigned int) kparams->n_hvx, (unsigned int) kparams->vtcm_size);
    } else if (node.opcode == HTP_OP_LIGHTNING_INDEXER) {
        const auto * kparams = node.kparams<htp_lid_kernel_params>();
        snprintf(str, max_size, "%s f0x%x nhvx %u tok %u bc %u vtcm %u",
                 kparams->kernel_type == HTP_LID_KERNEL_HMX ? "hmx" : "hvx",
                 (unsigned int) kparams->flags,
                 (unsigned int) kparams->n_hvx, (unsigned int) kparams->n_tokens_tile,
                 (unsigned int) kparams->kv_block, (unsigned int) kparams->vtcm_size);
    } else if (node.opcode == HTP_OP_MUL || node.opcode == HTP_OP_ADD || node.opcode == HTP_OP_ADD_ID ||
               node.opcode == HTP_OP_SUB || node.opcode == HTP_OP_DIV) {
        const auto * kparams = node.kparams<htp_binary_kernel_params>();
        snprintf(str, max_size, "nhvx %u vtcm %u", (unsigned int) kparams->n_hvx, (unsigned int) kparams->vtcm_size);
    } else if (node.opcode == HTP_OP_ARGSORT || node.opcode == HTP_OP_TOP_K) {
        const auto * kparams = node.kparams<htp_sort_kernel_params>();
        snprintf(str, max_size, "%s nhvx %u nchk %u chk %u vtcm %u",
                 node.opcode == HTP_OP_TOP_K ? "top_k" : "argsort",
                 (unsigned int) kparams->n_hvx, (unsigned int) kparams->n_chunks,
                 (unsigned int) kparams->chunk_elems, (unsigned int) kparams->vtcm_size);
    } else if (node.opcode == HTP_OP_GET_ROWS) {
        const auto * kparams = node.kparams<htp_get_rows_kernel_params>();
        const char * ktype_str = "unknown";
        switch (kparams->kernel_type) {
            case HTP_GET_ROWS_KERNEL_SAMETYPE:   ktype_str = "sametype";   break;
            case HTP_GET_ROWS_KERNEL_TILED:      ktype_str = "tiled";      break;
            case HTP_GET_ROWS_KERNEL_FLAT:       ktype_str = "flat";       break;
            case HTP_GET_ROWS_KERNEL_MEAN_POOL:  ktype_str = "mean-pool";  break;
            case HTP_GET_ROWS_KERNEL_EXPAND_ADD: ktype_str = "expand-add"; break;
            case HTP_GET_ROWS_KERNEL_TRANSPOSE:  ktype_str = "transpose";  break;
            case HTP_GET_ROWS_KERNEL_HEAD_SPLIT_F16:
                ktype_str = (kparams->flags & HTP_GET_ROWS_FLAG_HEAD_SPLIT_CONCAT) ? "head-split-f16+cat" : "head-split-f16";
                break;
            case HTP_GET_ROWS_KERNEL_HEAD_SPLIT_Q8_0:
                ktype_str = (kparams->flags & HTP_GET_ROWS_FLAG_HEAD_SPLIT_CONCAT) ? "head-split-q8_0+cat" : "head-split-q8_0";
                break;
            case HTP_GET_ROWS_KERNEL_HEAD_SPLIT_Q4_0:
                ktype_str = (kparams->flags & HTP_GET_ROWS_FLAG_HEAD_SPLIT_CONCAT) ? "head-split-q4_0+cat" : "head-split-q4_0";
                break;
            case HTP_GET_ROWS_KERNEL_HEAD_SPLIT_TQ4_0:
                ktype_str = (kparams->flags & HTP_GET_ROWS_FLAG_HEAD_SPLIT_CONCAT) ? "head-split-tq4_0+cat" : "head-split-tq4_0";
                break;
            case HTP_GET_ROWS_KERNEL_HEAD_SPLIT_TQ3_0:
                ktype_str = (kparams->flags & HTP_GET_ROWS_FLAG_HEAD_SPLIT_CONCAT) ? "head-split-tq3_0+cat" : "head-split-tq3_0";
                break;
        }
        snprintf(str, max_size, "%s nhvx %u vtcm %u", ktype_str, (unsigned int) kparams->n_hvx, (unsigned int) kparams->vtcm_size);
    } else if (htp_op_is_glu(node.opcode)) {
        const auto * kparams = node.kparams<htp_glu_kernel_params>();
        snprintf(str, max_size, "nhvx %u vtcm %u", (unsigned int) kparams->n_hvx, (unsigned int) kparams->vtcm_size);
    } else if (node.opcode == HTP_OP_PAD) {
        const auto * kparams = node.kparams<htp_pad_kernel_params>();
        snprintf(str, max_size, "k%d nhvx %u vtcm %u", (int) kparams->kernel_type, (unsigned int) kparams->n_hvx, (unsigned int) kparams->vtcm_size);
    } else if (node.opcode == HTP_OP_CUMSUM) {
        const auto * kparams = node.kparams<htp_cumsum_kernel_params>();
        snprintf(str, max_size, "%s nhvx %u vtcm %u", kparams->use_dma ? "dma" : "hvx", (unsigned int) kparams->n_hvx, (unsigned int) kparams->vtcm_size);
    } else if (node.opcode == HTP_OP_TOP_K_MASK) {
        const auto * kparams = node.kparams<htp_top_k_mask_kernel_params>();
        const char * ktype_str = "?";
        switch (kparams->kernel_type) {
            case HTP_TOP_K_MASK_KERNEL_ROWS:  ktype_str = "rows"; break;
            case HTP_TOP_K_MASK_KERNEL_PICKS: ktype_str = "picks"; break;
        }
        snprintf(str, max_size, "%s nhvx %u tile %u x%u vtcm %u", ktype_str, (unsigned int) kparams->n_hvx, (unsigned int) kparams->tile_cols, (unsigned int) kparams->n_col_tiles, (unsigned int) kparams->vtcm_size);
    } else if (node.opcode == HTP_OP_FILL) {
        const auto * kparams = node.kparams<htp_fill_kernel_params>();
        snprintf(str, max_size, "%s nhvx %u", kparams->kernel_type == HTP_FILL_KERNEL_CONTIGUOUS ? "contig" : "strided", (unsigned int) kparams->n_hvx);
    } else if (node.opcode == HTP_OP_ROLL) {
        const auto * kparams = node.kparams<htp_roll_kernel_params>();
        snprintf(str, max_size, "k%d nhvx %u", (int) kparams->kernel_type, (unsigned int) kparams->n_hvx);
    } else if (node.opcode == HTP_OP_DIAG) {
        const auto * kparams = node.kparams<htp_diag_kernel_params>();
        snprintf(str, max_size, "%s nhvx %u vtcm %u", kparams->use_dma ? "dma" : "hvx", (unsigned int) kparams->n_hvx, (unsigned int) kparams->vtcm_size);
    } else if (node.opcode == HTP_OP_SOLVE_TRI) {
        const auto * kparams = node.kparams<htp_solve_tri_kernel_params>();
        snprintf(str, max_size, "%s nhvx %u", kparams->batched ? "batched" : "chunked", (unsigned int) kparams->n_hvx);
    } else if (node.opcode == HTP_OP_UPSCALE) {
        const auto * kparams = node.kparams<htp_upscale_kernel_params>();
        const char * ktype_str = "unknown";
        switch (kparams->kernel_type) {
            case HTP_UPSCALE_KERNEL_NEAREST:     ktype_str = "nearest";     break;
            case HTP_UPSCALE_KERNEL_NEAREST_2X:  ktype_str = "nearest-2x";  break;
            case HTP_UPSCALE_KERNEL_NEAREST_4X:  ktype_str = "nearest-4x";  break;
            case HTP_UPSCALE_KERNEL_BILINEAR:    ktype_str = kparams->align_corners ? "bilinear-ac" : "bilinear"; break;
            case HTP_UPSCALE_KERNEL_BILINEAR_2X: ktype_str = "bilinear-2x"; break;
            case HTP_UPSCALE_KERNEL_BILINEAR_AA: ktype_str = "bilinear-aa"; break;
            case HTP_UPSCALE_KERNEL_BICUBIC:     ktype_str = "bicubic";     break;
        }
        snprintf(str, max_size, "%s nhvx %u chk %u vtcm %u", ktype_str, (unsigned int) kparams->n_hvx, (unsigned int) kparams->dst_nrows_per_chunk, (unsigned int) kparams->vtcm_size);
    } else {
        snprintf(str, max_size, "----");
    }
    return str;
}

static void append_section(std::string & res, const std::string & sec) {
    if (!res.empty()) {
        res += "|";
    }
    res += sec;
}

std::string htp_format_tensor(const ggml_tensor * t, uint32_t flags) {
    std::string res;
    if (flags & HTP_OPFMT_NAMES)   append_section(res, format_tensor_name(t));
    if (flags & HTP_OPFMT_DIMS)    append_section(res, format_tensor_dims(t));
    if (flags & HTP_OPFMT_TYPES)   append_section(res, format_tensor_type(t));
    if (flags & HTP_OPFMT_STRIDES) append_section(res, format_tensor_strides(t));
    if (flags & HTP_OPFMT_BUFFS)   append_section(res, format_tensor_buff(t));
    return res;
}

std::string htp_format_op(const htp_opnode & node, uint32_t flags) {
    std::string res;
    if (flags & HTP_OPFMT_OP)      append_section(res, node.name());
    if (flags & HTP_OPFMT_NAMES)   append_section(res, format_op_tensors(node, format_tensor_name));
    if (flags & HTP_OPFMT_DIMS)    append_section(res, format_op_tensors(node, format_tensor_dims));
    if (flags & HTP_OPFMT_TYPES)   append_section(res, format_op_tensors(node, format_tensor_type));
    if (flags & HTP_OPFMT_STRIDES) append_section(res, format_op_tensors(node, format_tensor_strides));
    if (flags & HTP_OPFMT_BUFFS)   append_section(res, format_op_tensors(node, format_tensor_buff));
    if (flags & HTP_OPFMT_KPARAMS) append_section(res, format_kernel_params(node));
    return res;
}
