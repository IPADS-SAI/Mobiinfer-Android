#define _USE_MATH_DEFINES

#include "htp-kparams.h"
#include "ggml-hexagon-config.h"
#include "htp-caps.h"
#include "ggml-hexagon-elastic.h"
#include "htp/htp-moe-slot-map.h"
#include "htp-mm-dispatch.h"
#include "htp-opnode.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdlib>

#ifndef M_LOG2E
#    define M_LOG2E 1.44269504088896340736
#endif

bool opt_hmx_smallm_pipeline  = true;
bool opt_disable_vec_dot_32x4 = false;
int  opt_q4_fa_numerics       = 0;
int  opt_q4_fa_fixed_bc       = 0;
int  opt_q4_indexer_numerics  = 0;

htp_op_code htp_op_remap(const struct ggml_tensor * t) {
    switch (t->op) {
        case GGML_OP_FLASH_ATTN_EXT:  return HTP_OP_FLASH_ATTN_EXT;
        case GGML_OP_MUL_MAT:         return htp_is_hadamard(t) ? HTP_OP_HADAMARD : HTP_OP_MUL_MAT;
        case GGML_OP_MUL_MAT_ID:      return HTP_OP_MUL_MAT_ID;
        case GGML_OP_MUL:             return HTP_OP_MUL;
        case GGML_OP_ADD:             return HTP_OP_ADD;
        case GGML_OP_ADD_ID:          return HTP_OP_ADD_ID;
        case GGML_OP_SUB:             return HTP_OP_SUB;
        case GGML_OP_DIV:             return HTP_OP_DIV;
        case GGML_OP_DUP:
        case GGML_OP_CPY:
        case GGML_OP_CONT:            return HTP_OP_CPY;
        case GGML_OP_GET_ROWS:        return HTP_OP_GET_ROWS;
        case GGML_OP_SET_ROWS:        return HTP_OP_SET_ROWS;
        case GGML_OP_SUM:             return HTP_OP_SUM;
        case GGML_OP_SUM_ROWS:        return HTP_OP_SUM_ROWS;
        case GGML_OP_POOL_2D:         return HTP_OP_POOL_2D;
        case GGML_OP_POOL_1D:         return HTP_OP_POOL_1D;
        case GGML_OP_ARGSORT:         return HTP_OP_ARGSORT;
        case GGML_OP_TOP_K:           return HTP_OP_TOP_K;
        case GGML_OP_ARGMAX:          return HTP_OP_ARGMAX;
        case GGML_OP_NORM:            return HTP_OP_NORM;
        case GGML_OP_L2_NORM:         return HTP_OP_L2_NORM;
        case GGML_OP_RMS_NORM:        return HTP_OP_RMS_NORM;
        case GGML_OP_CONCAT:          return HTP_OP_CONCAT;
        case GGML_OP_SCALE:           return HTP_OP_SCALE;
        case GGML_OP_CLAMP:           return HTP_OP_CLAMP;
        case GGML_OP_LEAKY_RELU:      return HTP_OP_LEAKY_RELU;
        case GGML_OP_SQR:             return HTP_OP_SQR;
        case GGML_OP_SQRT:            return HTP_OP_SQRT;
        case GGML_OP_LOG:             return HTP_OP_UNARY_LOG;
        case GGML_OP_SOFT_MAX:        return HTP_OP_SOFTMAX;
        case GGML_OP_SSM_CONV:        return HTP_OP_SSM_CONV;
        case GGML_OP_GATED_DELTA_NET: return HTP_OP_GATED_DELTA_NET;
        case GGML_OP_DSV4_HC_PRE:     return HTP_OP_DSV4_HC_PRE;
        case GGML_OP_DSV4_HC_POST:    return HTP_OP_DSV4_HC_POST;
        case GGML_OP_ROPE:            return HTP_OP_ROPE;
        case GGML_OP_REPEAT:          return HTP_OP_REPEAT;
        case GGML_OP_CUMSUM:          return HTP_OP_CUMSUM;
        case GGML_OP_FILL:            return HTP_OP_FILL;
        case GGML_OP_DIAG:            return HTP_OP_DIAG;
        case GGML_OP_SOLVE_TRI:       return HTP_OP_SOLVE_TRI;
        case GGML_OP_TRI:             return HTP_OP_TRI;
        case GGML_OP_PAD:             return HTP_OP_PAD;
        case GGML_OP_IM2COL:          return HTP_OP_IM2COL;
        case GGML_OP_IM2COL_3D:       return HTP_OP_IM2COL_3D;
        case GGML_OP_CONV_2D:         return HTP_OP_CONV_2D;
        case GGML_OP_CONV_2D_DW:      return HTP_OP_CONV_2D_DW;
        case GGML_OP_CONV_3D:         return HTP_OP_CONV_3D;
        case GGML_OP_ROLL:            return HTP_OP_ROLL;
        case GGML_OP_UPSCALE:         return HTP_OP_UPSCALE;
        case GGML_OP_CUSTOM:
            return ggml_hexagon_is_moe_slot_map_op(t) ? HTP_OP_MOE_MAP_SLOTS : HTP_OP_INVALID;

        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(t)) {
                case GGML_UNARY_OP_SILU:       return HTP_OP_UNARY_SILU;
                case GGML_UNARY_OP_GELU:       return HTP_OP_UNARY_GELU;
                case GGML_UNARY_OP_GELU_QUICK: return HTP_OP_UNARY_GELU_QUICK;
                case GGML_UNARY_OP_GELU_ERF:   return HTP_OP_UNARY_GELU_ERF;
                case GGML_UNARY_OP_SIGMOID:    return HTP_OP_UNARY_SIGMOID;
                case GGML_UNARY_OP_NEG:        return HTP_OP_UNARY_NEG;
                case GGML_UNARY_OP_EXP:        return HTP_OP_UNARY_EXP;
                case GGML_UNARY_OP_SOFTPLUS:   return HTP_OP_UNARY_SOFTPLUS;
                case GGML_UNARY_OP_TANH:       return HTP_OP_UNARY_TANH;
                case GGML_UNARY_OP_ABS:        return HTP_OP_UNARY_ABS;
                case GGML_UNARY_OP_RELU:       return HTP_OP_UNARY_RELU;
                case GGML_UNARY_OP_STEP:       return HTP_OP_UNARY_STEP;
                case GGML_UNARY_OP_CEIL:       return HTP_OP_UNARY_CEIL;
                case GGML_UNARY_OP_SGN:        return HTP_OP_UNARY_SGN;
                default:                       break;
            }
            break;

        case GGML_OP_GLU:
            switch (ggml_get_glu_op(t)) {
                case GGML_GLU_OP_REGLU:        return HTP_OP_GLU_REGLU;
                case GGML_GLU_OP_SWIGLU:       return HTP_OP_GLU_SWIGLU;
                case GGML_GLU_OP_SWIGLU_OAI:   return HTP_OP_GLU_SWIGLU_OAI;
                case GGML_GLU_OP_SWIGLU_CLAMP: return HTP_OP_GLU_SWIGLU_CLAMP;
                case GGML_GLU_OP_GEGLU:        return HTP_OP_GLU_GEGLU;
                case GGML_GLU_OP_GEGLU_QUICK:  return HTP_OP_GLU_GEGLU_QUICK;
                case GGML_GLU_OP_GEGLU_ERF:    return HTP_OP_GLU_GEGLU_ERF;
                default:                       break;
            }
            break;

        default:
            break;
    }
    return HTP_OP_INVALID;
}

bool htp_rows_stride(const int64_t * ne, const size_t * nb, size_t * stride) {
    size_t s = 0, next = 0;
    for (int i = 1; i < GGML_MAX_DIMS; i++) {
        if (ne[i] == 1) continue;
        if (s == 0) { s = nb[i]; next = s * ne[i]; continue; }
        if (nb[i] != next) return false;
        next *= ne[i];
    }
    *stride = s ? s : nb[1];
    return true;
}

bool htp_matmul_can_collapse(const struct ggml_tensor * src0, const struct ggml_tensor * src1, const struct ggml_tensor * dst) {
    size_t s1, sd;
    return (dst->op == GGML_OP_MUL_MAT || dst->op == GGML_OP_ADD) &&
           src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] * src1->ne[3] > 1 &&
           src1->nb[0] == ggml_type_size(src1->type) && htp_rows_stride(src1->ne, src1->nb, &s1) &&
           dst->nb[0] == ggml_type_size(dst->type) && htp_rows_stride(dst->ne, dst->nb, &sd);
}

ggml_tensor htp_tensor_collapse_rows(const struct ggml_tensor * t) {
    size_t stride = 0;
    htp_rows_stride(t->ne, t->nb, &stride);
    ggml_tensor c = *t;
    c.ne[1] = t->ne[1] * t->ne[2] * t->ne[3];
    c.ne[2] = 1;
    c.ne[3] = 1;
    c.nb[1] = stride;
    c.nb[2] = c.nb[1] * c.ne[1];
    c.nb[3] = c.nb[2];
    return c;
}

bool htp_kparams_solve_allreduce(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * dst,
    uint32_t rank,
    uint32_t n_ranks,
    bool has_add,
    bool is_row_bcast,
    bool is_shard_ok,
    struct htp_allreduce_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));
    kparams->rank         = (int32_t) rank;
    kparams->n_ranks      = (int32_t) n_ranks;
    kparams->is_row_bcast = (has_add && is_row_bcast) ? 1 : 0;

    const uint32_t max_hvx     = htp_session_n_hvx(sess);
    const size_t   vtcm_size   = htp_session_vtcm_size(sess);

    const uint32_t nelem     = (uint32_t) ggml_nelements(dst);
    const uint32_t elem_size = (dst->type == GGML_TYPE_F16) ? sizeof(ggml_fp16_t) : sizeof(float);
    const bool is_contiguous = ggml_is_contiguous(dst);

    const uint32_t ne0 = (uint32_t) dst->ne[0];
    const uint32_t ne1 = (uint32_t) (dst->ne[1] * dst->ne[2] * dst->ne[3]);
    kparams->ne0 = (int32_t) ne0;
    kparams->ne1 = (int32_t) ne1;

    const bool use_1d = is_contiguous && !(has_add && is_row_bcast && ne1 > 1);

    if (has_add) {
        if (opt_ar_scatter && is_shard_ok && use_1d && !is_row_bcast) {
            const uint32_t rank_chunk_elems = hex_round_up((nelem + n_ranks - 1) / n_ranks, 128);
            const uint32_t rank_elem_start  = (std::min)(rank * rank_chunk_elems, nelem);
            const uint32_t rank_elem_end    = (std::min)(rank_elem_start + rank_chunk_elems, nelem);
            kparams->n_dsts          = (int32_t) n_ranks;
            kparams->rank_elem_start = (int32_t) rank_elem_start;
            kparams->rank_nelem      = (int32_t) (rank_elem_end - rank_elem_start);
        } else if (use_1d) {
            kparams->n_dsts          = 1;
            kparams->rank_elem_start = 0;
            kparams->rank_nelem      = (int32_t) nelem;
        } else {
            kparams->n_dsts          = 1;
            kparams->rank_elem_start = 0;
            kparams->rank_nelem      = (int32_t) ne1;
        }
    } else {
        kparams->n_dsts = (int32_t) n_ranks;
        if (use_1d) {
            const uint32_t rank_chunk_elems = hex_round_up((nelem + n_ranks - 1) / n_ranks, 128);
            const uint32_t rank_elem_start  = (std::min)(rank * rank_chunk_elems, nelem);
            const uint32_t rank_elem_end    = (std::min)(rank_elem_start + rank_chunk_elems, nelem);
            const uint32_t rank_nelem       = rank_elem_end - rank_elem_start;
            kparams->rank_elem_start        = (int32_t) rank_elem_start;
            kparams->rank_nelem             = (int32_t) rank_nelem;
        } else {
            const uint32_t rank_chunk_rows = (ne1 + n_ranks - 1) / n_ranks;
            const uint32_t rank_r0         = (std::min)(rank * rank_chunk_rows, ne1);
            const uint32_t rank_r1         = (std::min)(rank_r0 + rank_chunk_rows, ne1);
            const uint32_t rank_nrows      = rank_r1 - rank_r0;
            kparams->rank_elem_start       = (int32_t) rank_r0;
            kparams->rank_nelem            = (int32_t) rank_nrows;
        }
    }

    kparams->mode = (kparams->n_dsts > 1) ? HTP_ALLREDUCE_SHARDED_FANOUT : HTP_ALLREDUCE_FULL;

    if (use_1d) {
        const uint32_t rank_nelem = (uint32_t) kparams->rank_nelem;
        const uint32_t n_hvx      = (std::min)(max_hvx, (std::max)(1u, rank_nelem / 128));
        kparams->n_hvx = n_hvx;
        const size_t n_vtcm_buffers = htp_allreduce_vtcm_buffer_count(n_ranks, n_hvx, has_add, is_row_bcast);

        uint32_t block_elems = 65536;
        if (block_elems > rank_nelem / n_hvx && rank_nelem / n_hvx > 128) {
            block_elems = hex_round_up(rank_nelem / (n_hvx * 2), 128);
        }
        block_elems = (std::max)(128u, block_elems);

        kparams->block_elems          = block_elems;
        kparams->vtcm_size_per_hvx    = 2 * block_elems * elem_size;
        kparams->vtcm_size            = n_vtcm_buffers * kparams->vtcm_size_per_hvx;

        while ((size_t) kparams->vtcm_size > vtcm_size && block_elems > 128) {
            const size_t max_bytes_per_buf = vtcm_size / (n_vtcm_buffers * 2);
            block_elems = (uint32_t) hex_align_down((size_t) (max_bytes_per_buf / elem_size), 128);
            if (block_elems < 128) break;
            kparams->block_elems          = block_elems;
            kparams->vtcm_size_per_hvx    = 2 * block_elems * elem_size;
            kparams->vtcm_size            = n_vtcm_buffers * kparams->vtcm_size_per_hvx;
        }

        if (vtcm_size < (size_t) kparams->vtcm_size || block_elems < 128) {
            HEX_VERBOSE("ggml-hex: %s allreduce 1D solver failed to fit VTCM (%d > %zu)\n",
                        htp_session_name(sess), kparams->vtcm_size, vtcm_size);
            return false;
        }

        kparams->elems_per_hvx    = hex_round_up((rank_nelem + n_hvx - 1) / n_hvx, block_elems);
        kparams->kernel_type      = HTP_ALLREDUCE_KERNEL_DMA_1D;
        return true;
    } else {
        const uint32_t rank_nrows = (uint32_t) kparams->rank_nelem;
        const uint32_t n_hvx      = (std::min)(max_hvx, (std::max)(1u, rank_nrows));
        kparams->n_hvx = n_hvx;
        const size_t n_vtcm_buffers = htp_allreduce_vtcm_buffer_count(n_ranks, n_hvx, has_add, is_row_bcast);

        const uint32_t row_bytes = ne0 * elem_size;
        const uint32_t row_size_aligned = (uint32_t) hex_align_up(row_bytes, 128);
        kparams->row_size_aligned = row_size_aligned;

        const uint32_t nrows_per_hvx = (rank_nrows + n_hvx - 1) / n_hvx;
        uint32_t block_rows = (std::min)(128u, nrows_per_hvx);
        block_rows = (std::max)(1u, block_rows);
        kparams->block_elems = block_rows;

        kparams->vtcm_size_per_hvx = 2 * (block_rows * row_size_aligned);
        kparams->vtcm_size         = n_vtcm_buffers * kparams->vtcm_size_per_hvx;

        while ((size_t) kparams->vtcm_size > vtcm_size && block_rows > 1) {
            const size_t max_rows_per_buf = vtcm_size / (n_vtcm_buffers * 2 * row_size_aligned);
            block_rows = (std::max)(1u, (uint32_t) max_rows_per_buf);
            kparams->block_elems          = block_rows;
            kparams->vtcm_size_per_hvx    = 2 * (block_rows * row_size_aligned);
            kparams->vtcm_size            = n_vtcm_buffers * kparams->vtcm_size_per_hvx;
            if (max_rows_per_buf == 0) break;
        }

        if (vtcm_size < (size_t) kparams->vtcm_size || block_rows < 1) {
            HEX_VERBOSE("ggml-hex: %s allreduce 2D solver failed to fit VTCM (%d > %zu)\n",
                        htp_session_name(sess), kparams->vtcm_size, vtcm_size);
            return false;
        }

        kparams->elems_per_hvx    = nrows_per_hvx;
        kparams->kernel_type      = HTP_ALLREDUCE_KERNEL_DMA_2D;
        return true;
    }
}

static bool htp_flash_attn_is_hmx_eligible(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * q,
    const struct ggml_tensor * k,
    const struct ggml_tensor * v,
    const struct ggml_tensor * mask,
    const struct ggml_tensor * sinks
) {
    // Diagnostic: preserve prefill and all other shapes for byte-identical
    // inputs at the first target layer-3 four-row attention capture.
    if (opt_q4_fa_numerics == 2 &&
        std::strncmp(q->name, "Qcur-3 (", 8) == 0 &&
        q->ne[0] == 256 && q->ne[1] == 4 && q->ne[2] == 16 && q->ne[3] == 1 &&
        k->ne[0] == 256 && k->ne[1] == 512 && k->ne[2] == 2 && k->ne[3] == 1) {
        return false;
    }
    if (htp_session_n_hmx(sess) == 0 || opt_fa_select < 2) {
        return false;
    }

    if ((k->type != GGML_TYPE_F16 && k->type != GGML_TYPE_Q8_0) ||
        (v->type != GGML_TYPE_F16 && v->type != GGML_TYPE_Q8_0)) {
        return false;
    }

    const uint32_t DK = q->ne[0];
    const uint32_t DV = v->ne[0];

    if (DK % 8 != 0 || DV % 8 != 0) {
        return false;
    }

    GGML_UNUSED(sinks);

    if (opt_fa_select > 2) {
        return true;
    }

    const uint32_t M             = q->ne[1];
    const uint32_t n_hvx         = htp_session_n_hvx(sess);
    const uint32_t n_head        = q->ne[2];
    const uint32_t n_kv_heads    = k->ne[2];
    const uint32_t G             = n_kv_heads > 0 ? n_head / n_kv_heads : 1;
    const uint32_t S             = k->ne[1];
    const uint32_t total_threads = n_hvx * htp_session_mdev_count(sess);

    // DK > 256 or DK == 256 with wide DV / small n_kv_heads (e.g. Qwen4/Qwen3.5 16/2 D=256):
    // HMX excels for both M == 1 and M > 1.
    if (DK > 256 || (DK == 256 && (DV > 256 || n_kv_heads < total_threads))) {
        return true;
    }

    // For M > 1, allow narrow-batch speculative verify (M <= 4, eff_G = M * G <= FA_HVX_G_MAX)
    // to compete on HVX KV-group/Split-K instead of unconditionally forcing HMX at <= 25% tile
    // utilization. Larger batches (prefill or eff_G > 8 where HMX tile util >= 50%) stay on HMX.
    if (M > 1) {
        const bool hvx_narrow_ok =
            (M <= 4) &&
            (q->ne[3] == 1) &&
            (n_kv_heads > 0 && n_kv_heads == (uint32_t) v->ne[2]) &&
            ((uint64_t) M * G <= FA_HVX_G_MAX) &&
            (DK <= 128 && DV <= 128) &&
            (mask == nullptr || (mask->ne[2] == 1 && mask->ne[3] == 1 &&
                                 mask->ne[1] >= M && mask->nb[1] <= 0xFFFFu));
        if (!hvx_narrow_ok) {
            return true;
        }
    }

    const uint32_t eff_G = M * G;

    // Effective HMX tile row utilization scales with eff_G = M * G (out of 32 rows).
    // When eff_G <= 4 (<= 12.5% HMX tile util: e.g. 16/8 M=1/2, 32/8 M=1, 16/4 M=1),
    // HVX KV-group/Split-K runs at 1.00x DDR bandwidth with zero tile padding waste and
    // beats HMX across short, medium, and long decode contexts.
    if (DK <= 128 && eff_G <= 4) {
        const uint32_t s_cross_low_g = (eff_G <= 2)
            ? ((n_hvx >= 6) ? 16384u : 4096u)
            : ((n_hvx >= 6) ? 8192u : 2048u);
        return S >= s_cross_low_g;
    }

    const bool is_tile_aligned = (G > 0 && (32 % G == 0));
    if (!is_tile_aligned) {
        if (M == 1 && n_hvx >= 6) {
            // Non-power-of-2 G (G=6, 7: 12/2, 28/4, 14/2 D64): HVX Split-K wins through
            // S <= 1024, while HMX wins at long S >= 2048 on both 6-HVX (v79) and 8-HVX (v81).
            return S >= 2048u;
        }
        return S >= 1024;
    }

    // eff_G in [5..8] (e.g. 32/4 M=1, 16/2 M=1, 32/8 M=2, 16/8 M=4, 16/4 M=2):
    // HMX tile utilization is 25% (8/32 rows). Real-silicon ABBA on both v79 (6-HVX) and
    // v81 (8-HVX) places the DK=128 HVX->HMX crossover at S == 1024.
    uint32_t s_cross = 512;
    if (DK == 256) {
        s_cross = 4096;
    } else if (DK <= 64) {
        s_cross = (n_hvx >= 8) ? 2048 : ((n_hvx >= 6) ? 1024 : 512);
    } else {
        s_cross = (n_hvx >= 6) ? 1024 : 512;
    }

    return S >= s_cross;
}

static bool htp_kparams_solve_flash_attn(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_fa_kernel_params * kparams
) {
    if (opt_fa_select < 1) {
        return false;
    }

    // K/V row lists (ggml_flash_attn_ext_rows) are not supported
    if (op->src[5] != nullptr) {
        return false;
    }

    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * q     = op->src[0];
    const struct ggml_tensor * k     = op->src[1];
    const struct ggml_tensor * v     = op->src[2];
    const struct ggml_tensor * mask  = op->src[3];
    const struct ggml_tensor * sinks = op->src[4];
    const struct ggml_tensor * dst   = op;

    if ((q->type != GGML_TYPE_F16 && q->type != GGML_TYPE_F32) ||
        (k->type != GGML_TYPE_F16 && k->type != GGML_TYPE_Q8_0) ||
        (v->type != GGML_TYPE_F16 && v->type != GGML_TYPE_Q8_0)) {
        return false;
    }
    if (mask && mask->type != GGML_TYPE_F16) {
        return false;
    }
    if (sinks && sinks->type != GGML_TYPE_F32) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_F16) {
        return false;
    }

    const uint32_t n_hvx     = htp_session_n_hvx(sess);
    const size_t   vtcm_size = htp_session_vtcm_size(sess);

    const uint32_t neq0 = q->ne[0];
    const uint32_t neq1 = q->ne[1];
    const uint32_t neq2 = q->ne[2];
    const uint32_t nek1 = k->ne[1];
    const uint32_t nev0 = v->ne[0];

    const uint32_t DK = neq0;
    const uint32_t DV = nev0;

    const uint32_t n_kv_heads = k->ne[2];
    const uint32_t G          = neq2 / n_kv_heads;

    float scale         = 1.0f;
    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&scale,         &op->op_params[0], sizeof(float));
    memcpy(&max_bias,      &op->op_params[1], sizeof(float));
    memcpy(&logit_softcap, &op->op_params[2], sizeof(float));

    if (logit_softcap != 0.0f) {
        scale /= logit_softcap;
    }

    kparams->scale         = scale;
    kparams->max_bias      = max_bias;
    kparams->logit_softcap = logit_softcap;
    kparams->head_split    = (opt_fa_split != 0) ? 1 : 0;
    kparams->flags         = 0;
    kparams->G             = G;

    // team-split only when a team has >1 member (n_kv_heads < N_cores)
    uint32_t fa_teams = 1, fa_team_size = 1;
    const uint32_t mdev_count = htp_session_mdev_count(sess);
    if (opt_fa_split && mdev_count > 1) {
        htp_fa_mdev_teams(n_kv_heads, mdev_count, kparams->head_split != 0, &fa_teams, &fa_team_size);
        if (fa_team_size > 1) {
            kparams->flags |= HTP_FA_FLAG_TEAM_SPLIT;
        }
    }

    const uint32_t n_head = q->ne[2];
    kparams->n_head_log2 = 1u << (uint32_t) std::floor(std::log2(n_head));
    kparams->m0 = std::pow(2.0f, -(max_bias) / kparams->n_head_log2);
    kparams->m1 = std::pow(2.0f, -(max_bias / 2.0f) / kparams->n_head_log2);

    if (htp_flash_attn_is_hmx_eligible(sess, q, k, v, mask, sinks)) {
        const uint32_t DK_pad = hex_round_up(DK, 32);
        const uint32_t DV_pad = hex_round_up(DV, 32);
        const bool has_mask = (mask != nullptr);
        size_t Br = 0, Bc = 0;
        int ret = hmx_fa_find_chunk_size(&Br, &Bc, G, DK_pad, DV_pad, neq1, nek1, vtcm_size, n_hvx, (q->type == GGML_TYPE_F32), has_mask, sinks != nullptr, n_head, fa_team_size);
        if (ret == 0) {
            if (opt_q4_fa_fixed_bc == 128 &&
                std::strncmp(q->name, "Qcur-", 5) == 0 && DK == 256 && DV == 256 &&
                neq1 > 0 && neq1 <= 4 && q->ne[2] == 16 && k->ne[2] == 2 && nek1 >= 256) {
                const size_t fixed = 128;
                const bool pipeline = (nek1 + fixed - 1) / fixed >= 3 && n_hvx >= 2;
                if (hmx_fa_compute_vtcm_usage(G, DK_pad, DV_pad, Br, fixed, n_hvx,
                        pipeline, q->type == GGML_TYPE_F32, has_mask, sinks != nullptr, n_head) <= vtcm_size) {
                    Bc = fixed;
                }
            }
            const uint32_t hmx_kv_blocks = (uint32_t) ((nek1 + Bc - 1) / Bc);
            if (hmx_kv_blocks <= FA_MAX_KV_BLOCKS) {
                kparams->kernel_type = HTP_FA_KERNEL_HMX;
                if (logit_softcap == 0.0f) {
                    kparams->scale         = scale * (float) M_LOG2E;
                    kparams->logit_softcap = 0.0f;
                } else {
                    kparams->scale         = scale;
                    kparams->logit_softcap = logit_softcap * (float) M_LOG2E;
                }
                kparams->Br                  = Br;
                kparams->Bc                  = Bc;
                kparams->n_kv_blocks         = (uint16_t) hmx_kv_blocks;
                const bool fa_pipeline       = (kparams->n_kv_blocks >= 3 && n_hvx >= 2);
                uint32_t   fa_n_hvx          = n_hvx;
                size_t     fa_vtcm           = hmx_fa_compute_vtcm_usage(G, DK_pad, DV_pad, Br, Bc, fa_n_hvx, fa_pipeline, (q->type == GGML_TYPE_F32), has_mask, sinks != nullptr, n_head);
                if (fa_vtcm > vtcm_size && fa_n_hvx > 1) {
                    fa_n_hvx = 1;
                    fa_vtcm  = hmx_fa_compute_vtcm_usage(G, DK_pad, DV_pad, Br, Bc, fa_n_hvx, fa_pipeline, (q->type == GGML_TYPE_F32), has_mask, sinks != nullptr, n_head);
                }
                kparams->n_hvx               = (uint8_t) fa_n_hvx;
                kparams->u.hmx.g_br          = hex_align_up(G * Br, 32);
                kparams->u.hmx.pipeline      = fa_pipeline ? 1 : 0;
                kparams->vtcm_size           = (uint32_t) fa_vtcm;
                kparams->u.hmx.mask_broadcast = (mask != nullptr && mask->ne[2] == 1) ? 1 : 0;
                kparams->u.hmx.div_G         = init_fastdiv_values(G);
                if (mask) {
                    kparams->src3_div2 = init_fastdiv_values(mask->ne[2]);
                    kparams->src3_div3 = init_fastdiv_values(mask->ne[3]);
                }
                return true;
            }
        }
    }

    const uint32_t hvx_kv_blocks = (uint32_t) ((k->ne[1] + 64 - 1) / 64);
    if (hvx_kv_blocks > FA_MAX_KV_BLOCKS) {
        HEX_VERBOSE("ggml-hex: skip flash_attn_ext because n_kv_blocks (%u) > FA_MAX_KV_BLOCKS (%u)\n",
                    hvx_kv_blocks, (uint32_t) FA_MAX_KV_BLOCKS);
        return false;
    }

    kparams->kernel_type = HTP_FA_KERNEL_HVX;
    kparams->Br          = 1;
    kparams->Bc          = 64;
    kparams->n_kv_blocks = (uint16_t) hvx_kv_blocks;
    kparams->n_hvx       = n_hvx;

    const size_t size_q_row_padded = hex_round_up(q->ne[0] * ((q->type == GGML_TYPE_F32) ? 4 : 2), 128);
    const size_t size_k_row_padded = hex_round_up(k->ne[0] * 2, 128);
    const size_t size_v_row_padded = hex_round_up(v->ne[0] * 2, 128);

    kparams->vtcm_size = hvx_fa_compute_vtcm_usage(DK, DV, (q->type == GGML_TYPE_F32), mask != nullptr, sinks != nullptr, n_head, n_hvx);
    if ((size_t) kparams->vtcm_size > vtcm_size) {
        HEX_VERBOSE("ggml-hex: skip flash_attn_ext because VTCM needed (%d) > budget (%zu)\n",
                    kparams->vtcm_size, vtcm_size);
        return false;
    }

    kparams->u.hvx.size_q_row_padded = size_q_row_padded;
    kparams->u.hvx.size_k_row_padded = size_k_row_padded;
    kparams->u.hvx.size_v_row_padded = size_v_row_padded;
    kparams->u.hvx.src0_div21        = init_fastdiv_values(q->ne[2] * q->ne[1]);
    kparams->u.hvx.src0_div1         = init_fastdiv_values(q->ne[1]);
    kparams->broadcast_rk2           = init_fastdiv_values(q->ne[2] / k->ne[2]);
    kparams->broadcast_rk3           = init_fastdiv_values(q->ne[3] / k->ne[3]);
    kparams->broadcast_rv2           = init_fastdiv_values(q->ne[2] / v->ne[2]);
    kparams->broadcast_rv3           = init_fastdiv_values(q->ne[3] / v->ne[3]);
    if (mask) {
        kparams->src3_div2 = init_fastdiv_values(mask->ne[2]);
        kparams->src3_div3 = init_fastdiv_values(mask->ne[3]);
    }

    return true;
}

static bool htp_kparams_solve_gated_delta_net(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_gdn_kernel_params * kparams
) {
    if (opt_gdn_select < 1) {
        return false;
    }

    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * q     = op->src[0];
    const struct ggml_tensor * k     = op->src[1];
    const struct ggml_tensor * v     = op->src[2];
    const struct ggml_tensor * g     = op->src[3];
    const struct ggml_tensor * beta  = op->src[4];
    const struct ggml_tensor * state    = op->src[5];
    const struct ggml_tensor * slot_idx = op->src[6];
    const struct ggml_tensor * snap_in  = op->src[7];
    const struct ggml_tensor * dst      = op;

    if (q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F32 || v->type != GGML_TYPE_F32 ||
        g->type != GGML_TYPE_F32 || beta->type != GGML_TYPE_F32 || state->type != GGML_TYPE_F32 ||
        dst->type != GGML_TYPE_F32) {
        return false;
    }

    if (!ggml_is_contiguous_rows(q) || !ggml_is_contiguous_rows(k) || !ggml_is_contiguous_rows(v) ||
        !ggml_is_contiguous(g) || !ggml_is_contiguous(beta) || !ggml_is_contiguous(state) ||
        !ggml_is_contiguous(dst)) {
        return false;
    }

    const int64_t S_v          = v->ne[0];
    const int64_t H            = v->ne[1];
    const int64_t n_tokens     = v->ne[2];
    const int64_t n_seqs       = v->ne[3];
    const int64_t K            = ggml_get_op_params_i32(op, 0);
    const int32_t n_tree_nodes = ggml_get_op_params_i32(op, 3);
    const int32_t extra_flags  = ggml_get_op_params_i32(op, 6);
    const bool    tree_verify    = (n_tree_nodes > 0);
    const bool    no_state_out   = (extra_flags & 1) != 0;
    const bool    readonly_query = (extra_flags & 2) != 0;
    if ((no_state_out || readonly_query) && (tree_verify || K > 1)) {
        return false;
    }
    if (readonly_query && S_v != 128) {
        return false;
    }

    if (S_v <= 0 || S_v > 128 || H <= 0 || n_tokens <= 0 || n_seqs <= 0) {
        return false;
    }
    int8_t tree_parent[8] = { -1, -1, -1, -1, -1, -1, -1, -1 };
    if (tree_verify) {
        if (n_tree_nodes != n_tokens || n_tree_nodes > 8 || n_seqs != 1 || K < n_tokens) {
            return false;
        }
        const int32_t w0 = ggml_get_op_params_i32(op, 4);
        const int32_t w1 = ggml_get_op_params_i32(op, 5);
        memcpy(&tree_parent[0], &w0, sizeof(w0));
        memcpy(&tree_parent[4], &w1, sizeof(w1));
        if (tree_parent[0] != -1) {
            return false;
        }
        for (int32_t t = 1; t < n_tree_nodes; ++t) {
            if (tree_parent[t] < 0 || tree_parent[t] >= t) {
                return false;
            }
        }
    }
    if (q->ne[0] != S_v || k->ne[0] != S_v || q->ne[1] <= 0 || k->ne[1] <= 0 ||
        q->ne[2] != n_tokens || k->ne[2] != n_tokens || q->ne[3] <= 0 || k->ne[3] <= 0 ||
        (n_seqs % q->ne[3]) != 0 || (n_seqs % k->ne[3]) != 0) {
        return false;
    }
    if ((g->ne[0] != 1 && g->ne[0] != S_v) || beta->ne[0] != 1) {
        return false;
    }

    const int64_t D = S_v * S_v * H;
    uint32_t gdn_flags = 0;
    uint32_t state_seq_stride = 0;

    if (slot_idx != nullptr) {
        if (n_seqs != 1 || slot_idx->type != GGML_TYPE_I32 || !ggml_is_contiguous(slot_idx) ||
            ggml_nelements(slot_idx) != 1) {
            return false;
        }
        if (state->ne[0] != D || state->ne[1] < 1 || state->ne[2] != 1 || state->ne[3] != 1) {
            return false;
        }
        gdn_flags |= HTP_GDN_FLAG_DIRECT_SLOT;
        state_seq_stride = (uint32_t) D;
    } else {
        if (state->ne[0] != S_v || state->ne[1] != S_v || state->ne[2] != H || state->ne[3] != n_seqs) {
            return false;
        }
        state_seq_stride = (uint32_t) (state->nb[3] / sizeof(float));
    }

    if (snap_in != nullptr) {
        if (n_seqs != 1 || snap_in->type != GGML_TYPE_F16 || !ggml_is_contiguous(snap_in) ||
            snap_in->ne[0] != D || snap_in->ne[1] < 1 || snap_in->ne[2] != 1 || snap_in->ne[3] != 1) {
            return false;
        }
        gdn_flags |= HTP_GDN_FLAG_FP16_SNAP_IN;
    }

    const int64_t expected_full_ne1 = n_tokens * n_seqs + S_v * n_seqs * K;
    const bool    valid_dst_ne1     = (dst->ne[1] == expected_full_ne1) ||
                                      ((no_state_out || readonly_query) && dst->ne[1] == n_tokens * n_seqs);
    if (dst->ne[0] != S_v * H || !valid_dst_ne1 || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }

    if (tree_verify) {
        gdn_flags |= HTP_GDN_FLAG_TREE_VERIFY;
    }
    if (no_state_out) {
        gdn_flags |= HTP_GDN_FLAG_NO_STATE_OUT;
    }
    if (readonly_query) {
        gdn_flags |= HTP_GDN_FLAG_READONLY_QUERY;
    }

    const uint32_t rq3        = (uint32_t) (n_seqs / q->ne[3]);
    const uint32_t rk3        = (uint32_t) (n_seqs / k->ne[3]);
    const uint32_t total_rows = (uint32_t) (H * n_seqs);
    const uint32_t n_hvx      = (std::min)(htp_session_n_hvx(sess), total_rows);
    const size_t   vtcm_size  = htp_session_vtcm_size(sess);

    const bool can_use_hmx = !tree_verify &&
                             !readonly_query &&
                             !no_state_out &&
                             (opt_gdn_select >= 2) &&
                             (htp_session_n_hmx(sess) > 0) &&
                             (S_v % 64 == 0) &&
                             (n_tokens >= HTP_GDN_MIN_TOKENS) &&
                             (g->ne[0] == 1) &&
                             (K == 1);

    struct htp_gdn_hmx_vtcm_layout hmx_layout;
    struct htp_gdn_vtcm_layout hvx_layout;
    uint32_t n_heads_batch = 1;

    if (can_use_hmx && htp_gdn_hmx_solve_layout(&hmx_layout, (uint32_t) S_v, HTP_GDN_CHUNK_SIZE, total_rows, vtcm_size, n_hvx, true, &n_heads_batch)) {
        kparams->kernel_type   = HTP_GDN_KERNEL_HMX_CHUNKED;
        kparams->pipeline      = hmx_layout.pipeline ? 1 : 0;
        kparams->chunk_size    = HTP_GDN_CHUNK_SIZE;
        kparams->n_chunks      = ((uint32_t) n_tokens + HTP_GDN_CHUNK_SIZE - 1) / HTP_GDN_CHUNK_SIZE;
        kparams->n_heads_batch = (uint16_t) n_heads_batch;
        kparams->vtcm_size     = (uint32_t) hmx_layout.total_bytes;
    } else {
        htp_gdn_vtcm_layout_build(&hvx_layout, (uint32_t) S_v, n_hvx);
        size_t req_vtcm = hvx_layout.total_bytes;
        if (readonly_query) {
            if (g->ne[0] != 1) {
                return false;
            }
            req_vtcm = hex_round_up(hvx_layout.total_bytes, 128) + (size_t) n_hvx * 24576u;
        }
        if (req_vtcm > vtcm_size) {
            return false;
        }
        kparams->kernel_type   = HTP_GDN_KERNEL_HVX_RECURRENT;
        kparams->pipeline      = 0;
        kparams->n_heads_batch = 1;
        kparams->vtcm_size     = (uint32_t) req_vtcm;
    }

    kparams->n_hvx               = n_hvx;
    kparams->S_v                 = (uint32_t) S_v;
    kparams->H                   = (uint32_t) H;
    kparams->n_tokens            = (uint32_t) n_tokens;
    kparams->n_seqs              = (uint32_t) n_seqs;
    kparams->K                   = (uint32_t) K;
    kparams->total_rows          = total_rows;
    kparams->kda                 = (g->ne[0] == S_v) ? 1 : 0;
    kparams->state_seq_stride    = state_seq_stride;
    kparams->state_size_per_snap = (uint32_t) (S_v * S_v * H * n_seqs);
    kparams->scale               = 1.0f / sqrtf((float) S_v);
    kparams->flags               = gdn_flags;
    memcpy(kparams->tree_parent, tree_parent, sizeof(kparams->tree_parent));

    if (H > 0)        kparams->div_H   = init_fastdiv_values((uint32_t) H);
    if (q->ne[1] > 0) kparams->div_q1  = init_fastdiv_values((uint32_t) q->ne[1]);
    if (k->ne[1] > 0) kparams->div_k1  = init_fastdiv_values((uint32_t) k->ne[1]);
    if (rq3 > 0)      kparams->div_rq3 = init_fastdiv_values(rq3);
    if (rk3 > 0)      kparams->div_rk3 = init_fastdiv_values(rk3);
    return true;
}

static int htp_matmul_dense_hvx_override() {
    return ggml_hexagon_cfg_resolve_mm_dense_hvx_max_rows(opt_mm_dense_hvx_max_rows);
}

static bool htp_matmul_is_hmx_eligible(
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst,
    bool is_matmul_id,
    bool is_batched,
    int dense_hmx_min_rows = HTP_MM_HMX_MIN_NROWS
) {
    if (src1->type != GGML_TYPE_F32 && (src1->type != GGML_TYPE_F16 || is_matmul_id)) {
        return false;
    }

    const int ne00  = src0->ne[0];
    const int ne01  = src0->ne[1];
    const int ne11  = src1->ne[1];
    const int ne12  = src1->ne[2];
    const int wtype = src0->type;

    if (ggml_hexagon_tensor_is_q3k_compact(src0) &&
            (!is_matmul_id || ne00 > (int) HTP_MM_HMX_ROUTED_MAX_K ||
             src1->view_offs % 128 != 0 || src1->nb[0] != sizeof(float) ||
             (ne11 > 1 && src1->nb[1] % 128 != 0) || src1->nb[2] % 128 != 0 ||
             (dst && dst->view_offs % 128 != 0))) {
        return false;
    }

    if (ne01 % HTP_TENSOR_TILE_N_ROWS != 0 && is_matmul_id) {
        return false;
    }

    if (!htp_is_tiled_weight_type((ggml_type) wtype)) {
        return false;
    }

    const bool is_tiled = ggml_hexagon_tensor_will_tile(src0);
    if (ne00 % HTP_TENSOR_TILE_N_COLS != 0 &&
            (!is_tiled || ggml_is_quantized((ggml_type) wtype) || is_matmul_id)) {
        return false;
    }

    // Default-off numerical probe: only the first attention layer's T4
    // indexer score shape. Wide prefill and warmup T2 retain their dispatch.
    if (opt_q4_indexer_numerics == 2 && !is_matmul_id && std::strcmp(src0->name, "indexer_k-3") == 0 &&
            std::strncmp(src1->name, "indexer_q-3", 11) == 0 && ne00 == 128 && ne11 == 16) {
        return false;
    }

    if (ggml_is_quantized((ggml_type) wtype) && !is_tiled) {
        return false;
    }
    if (!is_matmul_id && is_batched && is_tiled) {
        return false;
    }

    if (src0->nb[0] > src0->nb[1] || src1->nb[0] > src1->nb[1]) {
        return false;
    }

    // Single-row untiled weights (e.g. shared-expert gate [K, 1] F32) suffer severe
    // 32x32 HMX tile padding waste and prevent HVX MUL_MAT+SIGMOID / FFN_SWIGLU_SGATE fusion.
    if (!is_matmul_id && !is_tiled && ne01 == 1) {
        return false;
    }

    const int m = is_matmul_id ? ne12 : ne11;
    // Quantized HVX matmul kernels only implement F32->Q8 activation packing, so
    // dense tiled quantized matmuls with F16 activations must be eligible for HMX
    // down to m == 1 (or declined when HMX is unavailable).
    const bool force_hmx_quant_f16 = !is_matmul_id && is_tiled &&
                                     src1->type == GGML_TYPE_F16 &&
                                     ggml_is_quantized((ggml_type) wtype);
    const int min_rows = is_matmul_id ? HTP_MM_HMX_MIN_NROWS : dense_hmx_min_rows;
    if (!force_hmx_quant_f16 && m <= min_rows) {
        return false;
    }

    return true;
}

static bool htp_kparams_solve_hmx_mm(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * act,
    const struct ggml_tensor * dst,
    int wtype,
    int ne00_padded,
    int ne01_padded,
    int ne02,
    int ne11,
    int ne12,
    int ne11_padded,
    bool is_matmul_id,
    bool is_batched,
    size_t src2_size,
    size_t vtcm_budget,
    struct htp_mm_kernel_params * kparams
) {
    const bool     is_tiled          = ggml_hexagon_tensor_will_tile(src0);
    const int      aligned_tile_size = is_tiled ? htp_tensor_get_tile_padded_size(wtype) : 0;
    const int      n_hvx             = (int) htp_session_n_hvx(sess);
    const uint32_t mdev_count        = htp_session_mdev_count(sess);
    const int      ne10              = act->ne[0];

    int m_for_solver        = ne11;
    int m_for_solver_padded = ne11_padded;
    if (!is_matmul_id && mdev_count > 1 && ((uint32_t) ne11 >= mdev_count)) {
        const bool dst_row_split = dst ? htp_can_row_partition(dst) : true;
        const bool act_row_split = htp_can_row_partition(act);
        if (dst_row_split && act_row_split) {
            m_for_solver        = (ne11 + (int) mdev_count - 1) / (int) mdev_count;
            m_for_solver_padded = hex_round_up(std::max(m_for_solver, 32), 32);
        }
    }
    bool pipeline             = is_matmul_id ? false : htp_mm_hmx_pipeline(m_for_solver);
    const bool is_batched_val = is_matmul_id ? false : is_batched;
    const int  group_size     = (ne02 > 0 ? ne12 / ne02 : 1);

    size_t m_chunk = 0;
    size_t n_chunk = 0;
    size_t vtcm_size = 0;
    bool use_grouped = false;
    int act_hvx_selected = 0;

    if (is_batched_val && wtype == GGML_TYPE_F16 && !is_tiled && group_size > 1) {
        if (htp_mm_hmx_solve_batched_params(wtype, ne00_padded, ne01_padded, m_for_solver, group_size, n_hvx, pipeline, src2_size, vtcm_budget, &m_chunk, &n_chunk, &act_hvx_selected, &vtcm_size)) {
            use_grouped = true;
        }
    }

    if (is_matmul_id && ggml_hexagon_tensor_is_q3k_compact(src0)) {
        // Routed chunks are selected from the actual expert counts on the DSP.
        // Admission and the DSP fallback share the same minimum serial layout.
        m_chunk = HTP_MM_HMX_TILE_N_ROWS;
        n_chunk = HTP_MM_HMX_TILE_N_COLS;
        act_hvx_selected = n_hvx;
        vtcm_size = htp_mm_hmx_get_2d_vtcm_size(wtype, ne00_padded, m_chunk, n_chunk,
                                               false, 0, aligned_tile_size, 0);
        if (act_hvx_selected <= 0 || vtcm_size > vtcm_budget) {
            return false;
        }
    } else if (!use_grouped) {
        // Enable double-buffered DMA/dequant/HMX/store pipelining for small-M dense HMX (T=5..32)
        // when it fits VTCM, with automatic fallback to serial HMX if VTCM is insufficient.
        if (!is_matmul_id && !pipeline) {
            if (opt_hmx_smallm_pipeline) {
                pipeline = true;
            }
        }
        int m_id_rows = 0;
        if (dst && is_matmul_id) {
            const int n_experts = ne02 > 0 ? ne02 : 1;
            const size_t total_expert_rows = (size_t) dst->ne[1] * dst->ne[2];
            int m_per_expert = (int) ((total_expert_rows + n_experts - 1) / n_experts);
            if (mdev_count > 1 && htp_can_row_partition(dst)) {
                m_per_expert = (m_per_expert + (int) mdev_count - 1) / (int) mdev_count;
            }
            m_id_rows = hex_round_up(std::max(m_per_expert, 32), 32);
        }
        size_t solve_vtcm_budget = vtcm_budget;
        // On >8 MiB VTCM devices (e.g. 12 MiB v85), narrow-M (<= 32) pipelined
        // dense HMX ops with K >= 2048 suffer oversized A0 prologue chunks and
        // starve VTCM pinning headroom when n_chunk expands to fill all 12 MiB
        // (e.g. ffn_down K=6144 gets n_chunk=352..384 < 512 so nc0 shrink never
        // triggers, and N=256 K=8192 Q2_K collapses to 1 serial chunk). Capping
        // to 3.5 MiB for narrow-N (<= 512) at K >= 8192 keeps 4 chunks in flight
        // (n_chunk=64), while 6 MiB caps K >= 2048 wider-N up to 16384 (leaving
        // wide lm_head N > 16384 uncapped at full 12 MiB steady-state throughput).
        if (!is_matmul_id && pipeline && m_for_solver <= 32 &&
                ne00_padded >= 2048 && ne01_padded <= 16384 &&
                vtcm_budget > 8u * 1024u * 1024u) {
            solve_vtcm_budget = (ne00_padded >= 8192 && ne01_padded <= 512)
                ? (3u * 1024u * 1024u + 512u * 1024u)
                : (6u * 1024u * 1024u);
        }
        const uint32_t cost_m = is_matmul_id ? (uint32_t) m_id_rows : (uint32_t) m_for_solver;
        if (!htp_mm_hmx_solve_2d_params(wtype, ne00_padded, m_id_rows, ne01_padded, m_for_solver_padded, cost_m, n_hvx, pipeline, is_matmul_id, aligned_tile_size, src2_size, solve_vtcm_budget, &m_chunk, &n_chunk, &act_hvx_selected, &vtcm_size)) {
            if (solve_vtcm_budget < vtcm_budget &&
                    htp_mm_hmx_solve_2d_params(wtype, ne00_padded, m_id_rows, ne01_padded, m_for_solver_padded, cost_m, n_hvx, pipeline, is_matmul_id, aligned_tile_size, src2_size, vtcm_budget, &m_chunk, &n_chunk, &act_hvx_selected, &vtcm_size)) {
                // fallback to full vtcm_budget succeeded
            } else if (!pipeline || is_matmul_id || m_for_solver > 32) {
                return false;
            } else {
                pipeline = false;
                if (!htp_mm_hmx_solve_2d_params(wtype, ne00_padded, m_id_rows, ne01_padded, m_for_solver_padded, cost_m, n_hvx, false, is_matmul_id, aligned_tile_size, src2_size, vtcm_budget, &m_chunk, &n_chunk, &act_hvx_selected, &vtcm_size)) {
                    return false;
                }
            }
        }
    }

    kparams->n_hmx              = 1;
    const bool moe_hmx_pipe     = ggml_hexagon_cfg_resolve_moe_hmx_pipeline(opt_moe_hmx_pipeline);
    kparams->pipeline           = pipeline || (is_matmul_id && moe_hmx_pipe);
    // Opt-in only, default off: lets the DSP fall back to the legacy serial HMX
    // skeleton for compact Q3_K experts (GGML_HEXAGON_MOE_HMX_SERIAL=1).
    kparams->moe_hmx_serial     = (is_matmul_id && opt_moe_hmx_serial) ? 1 : 0;
    kparams->m_chunk            = m_chunk;
    kparams->n_chunk            = n_chunk;
    kparams->n_hvx              = n_hvx;
    kparams->n_act_hvx          = act_hvx_selected;
    kparams->tile_size          = is_tiled ? htp_tensor_get_tile_size(wtype) : 0;
    kparams->aligned_tile_size  = aligned_tile_size;
    kparams->act_row_size       = htp_mm_tiled_act_row_size(wtype, ne10);
    kparams->vtcm_size          = vtcm_size;
    kparams->div_n_act_hvx      = init_fastdiv_values(act_hvx_selected);
    kparams->div_ne00_padded    = init_fastdiv_values(ne00_padded);
    kparams->vtcm_bias_size     = (int32_t) src2_size;
    kparams->kernel_type        = (is_batched && !is_matmul_id) ? HTP_MM_KERNEL_HMX_BATCHED : HTP_MM_KERNEL_HMX_2D;
    return true;
}

// On >=10 MiB VTCM devices (e.g. 12 MiB v85), allow deeper HVX weight prefetch rings
// up to HTP_MM_MAX_PREFETCH (32) while reserving >=1 MiB headroom for VTCM pinning.
// Strictly preserves 16-deep ring on <=8 MiB VTCM (v73/v75/v79/v81).
static inline uint32_t htp_hvx_max_prefetch_for_vtcm(size_t vtcm_budget) {
    return (vtcm_budget >= 10u * 1024u * 1024u) ? (uint32_t) HTP_MM_MAX_PREFETCH : 16u;
}

static inline size_t htp_hvx_prefetch_vtcm_cap(size_t vtcm_budget, uint32_t d) {
    if (d > 16u && vtcm_budget > 1024u * 1024u) {
        return vtcm_budget - 1024u * 1024u;
    }
    return vtcm_budget;
}

static void htp_kparams_solve_hvx_mm(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst,
    int wtype,
    bool is_tiled,
    int ne02,
    int ne03,
    int ne10,
    int ne11,
    int ne12,
    int ne13,
    bool is_matmul_id,
    const size_t src2_row_size,
    size_t vtcm_budget,
    struct htp_mm_kernel_params * kparams
) {
    if (opt_mm_select < 1) {
        kparams->kernel_type = HTP_MM_KERNEL_UNSUPPORTED;
        return;
    }

    const uint32_t n_hvx = htp_session_n_hvx(sess);
    kparams->n_hmx     = 0;
    kparams->n_hvx     = n_hvx;

    const int src1_nrows     = ne11 * ne12 * ne13;
    // Per-weight-slice activation rows: for 1:1 batched 3D/4D matmuls (ne02 == ne12,
    // e.g. slot_init_up [512, 2048, 6] x [512, 1, 6]), each weight slice is only
    // multiplied against ne11 rows (1-row matvec), so use rows_per_slice rather than
    // flattened src1_nrows to decide whether deep weight prefetch is needed.
    const int rows_per_slice = (ne02 > 0 && ne03 > 0 && ne12 >= ne02 && ne13 >= ne03 &&
                                (ne12 % ne02) == 0 && (ne13 % ne03) == 0)
                             ? (ne11 * (ne12 / ne02) * (ne13 / ne03))
                             : src1_nrows;

    if (is_tiled) {
        if (src1->type == GGML_TYPE_F16 && wtype != GGML_TYPE_F16) {
            // Quantized tiled HVX kernels only support F32 activations (F32->Q8 packing).
            kparams->kernel_type = HTP_MM_KERNEL_UNSUPPORTED;
            return;
        }
        kparams->tile_size         = htp_tensor_get_tile_size(wtype);
        kparams->aligned_tile_size = htp_tensor_get_tile_padded_size(wtype);

        const bool k_align = (ne10 % htp_tensor_get_tile_k(wtype) == 0) || (wtype == GGML_TYPE_F16);

        if (is_matmul_id) {
            kparams->kernel_type  = (src1_nrows < (int) n_hvx)
                                  ? HTP_MM_KERNEL_HVX_QUANT_BLOCK : HTP_MM_KERNEL_HVX_QUANT_ROW;
            kparams->act_row_size = htp_mm_tiled_act_row_size(wtype, ne10);

            struct htp_mm_hvx_vtcm_layout L;
            uint32_t max_prefetch    = (src1_nrows > 1024) ? 2 : htp_hvx_max_prefetch_for_vtcm(vtcm_budget);
            uint32_t best_n_prefetch = 2;
            for (uint32_t d = max_prefetch; d >= 2; d /= 2) {
                htp_mm_hvx_vtcm_layout_build(
                    &L, kparams->kernel_type, wtype, ne10, src1_nrows, n_hvx,
                    0, src0->nb[1], kparams->act_row_size, 0, d, true, false
                );
                if (L.total_bytes <= htp_hvx_prefetch_vtcm_cap(vtcm_budget, d)) {
                    best_n_prefetch = d;
                    break;
                }
            }
            if (L.total_bytes > vtcm_budget) {
                kparams->kernel_type = HTP_MM_KERNEL_UNSUPPORTED;
                return;
            }
            kparams->n_prefetch     = best_n_prefetch;
            kparams->vtcm_size      = L.total_bytes;
            kparams->vtcm_bias_size = 0;
            return;
        } else {
            if (k_align && opt_mm_select >= 1) {
                kparams->act_row_size = htp_mm_tiled_act_row_size(wtype, ne10);
                kparams->kernel_type  = (src1_nrows < (int) n_hvx)
                                      ? HTP_MM_KERNEL_HVX_QUANT_BLOCK : HTP_MM_KERNEL_HVX_QUANT_ROW;

                struct htp_mm_hvx_vtcm_layout L;
                uint32_t max_prefetch    = (rows_per_slice > HTP_MM_HMX_MIN_NROWS) ? 2 : htp_hvx_max_prefetch_for_vtcm(vtcm_budget);
                uint32_t best_n_prefetch = 2;
                for (uint32_t d = max_prefetch; d >= 2; d /= 2) {
                    htp_mm_hvx_vtcm_layout_build(
                        &L, kparams->kernel_type, wtype, ne10, src1_nrows, n_hvx,
                        dst->nb[1], src0->nb[1], src1->nb[1], src2_row_size, d, false, false
                    );
                    if (L.total_bytes <= htp_hvx_prefetch_vtcm_cap(vtcm_budget, d)) {
                        best_n_prefetch = d;
                        break;
                    }
                }

                uint32_t m_chunk = 0;
                if (htp_mm_hvx_solve_vtcm_params(
                        kparams->kernel_type, wtype, ne10, src1_nrows, n_hvx,
                        dst->nb[1], src0->nb[1], src1->nb[1], src2_row_size, best_n_prefetch, vtcm_budget,
                        &L, &m_chunk)) {
                    kparams->n_prefetch     = best_n_prefetch;
                    kparams->m_chunk        = (m_chunk < (uint32_t) src1_nrows) ? m_chunk : 0;
                    kparams->vtcm_size      = L.total_bytes;
                    kparams->vtcm_bias_size = L.bias_bytes;
                    return;
                }
            }

            kparams->kernel_type = HTP_MM_KERNEL_UNSUPPORTED;
            return;
        }
    } else if (is_matmul_id) {
        kparams->kernel_type = HTP_MM_KERNEL_UNSUPPORTED;
        return;
    } else if (wtype == GGML_TYPE_F16 || wtype == GGML_TYPE_F32 || wtype == GGML_TYPE_BF16) {
        if (src1->type == GGML_TYPE_F16 && wtype != GGML_TYPE_F16) {
            kparams->kernel_type = HTP_MM_KERNEL_UNSUPPORTED;
            return;
        }
        int32_t ktype = HTP_MM_KERNEL_HVX_F16_F16_VTCM;
        int32_t act_elem = 2;
        if (wtype == GGML_TYPE_F32) {
            ktype    = HTP_MM_KERNEL_HVX_F32_F32_VTCM;
            act_elem = 4;
        } else if (wtype == GGML_TYPE_BF16) {
            ktype    = HTP_MM_KERNEL_HVX_BF16_F32_VTCM;
            act_elem = 4;
        }
        struct htp_mm_hvx_vtcm_layout L;
        uint32_t m_chunk = 0;
        const uint32_t flat_prefetch = (src0->ne[1] <= 2) ? 2u : 16u;
        if (htp_mm_hvx_solve_vtcm_params(
                ktype, wtype, ne10, src1_nrows, n_hvx,
                dst->nb[1], src0->nb[1], src1->nb[1], src2_row_size, flat_prefetch, vtcm_budget,
                &L, &m_chunk)) {
            kparams->kernel_type    = ktype;
            kparams->m_chunk        = (m_chunk < (uint32_t) src1_nrows) ? m_chunk : 0;
            kparams->act_row_size   = hex_round_up(ne10 * act_elem, 128);
            kparams->vtcm_size      = L.total_bytes;
            kparams->vtcm_bias_size = L.bias_bytes;
            kparams->n_prefetch     = flat_prefetch;
            return;
        }
    }

    kparams->kernel_type = HTP_MM_KERNEL_UNSUPPORTED;
}

// MoE (MUL_MAT_ID) HVX-first window policy - the single place that maps a session's HVX
// context count to the largest token count we still try HVX first on. Callers: the kparams
// solver below and the session-open log in ggml-hexagon.cpp, so a device log always shows
// the window the solver actually uses.
int htp_moe_hvx_first_window(uint32_t n_hvx) {
    const int override_nrows = ggml_hexagon_cfg_resolve_moe_hvx_first_max_nrows(opt_mm_moe_hvx_first_max_nrows);
    if (override_nrows > 0) {
        return override_nrows;
    }
    return n_hvx >= HTP_MOE_HVX_WINDOW_NHVX_PLATEAU ? HTP_MOE_HVX_WINDOW_PLATEAU : HTP_MM_MOE_HMX_MIN_NROWS;
}

static inline uint8_t htp_mm_disable_vec_dot_32x4() {
    return opt_disable_vec_dot_32x4 ? 1 : 0;
}

static bool htp_kparams_solve_matmul_impl(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst,
    const size_t src2_row_size,
    const size_t src2_size,
    struct htp_mm_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const int ne00 = src0->ne[0];
    const int ne01 = src0->ne[1];
    const int ne02 = src0->ne[2];
    const int ne03 = src0->ne[3];

    const int ne10 = src1->ne[0];
    const int ne11 = src1->ne[1];
    const int ne12 = src1->ne[2];
    const int ne13 = src1->ne[3];

    const bool is_tiled    = ggml_hexagon_tensor_will_tile(src0);
    const int  wtype       = (is_tiled && (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16)) ? GGML_TYPE_F16 : src0->type;
    const int  ne00_padded = is_tiled ? hex_round_up(ne00, htp_tensor_get_tile_k(wtype)) : ne00;
    const int  ne11_padded = hex_round_up(ne11, 32);
    const int  ne01_tiled  = hex_round_up(ne01, 32);

    const bool   is_matmul_id = (dst->op == GGML_OP_MUL_MAT_ID);
    const bool   is_batched   = (ne02 * ne03 > 1 || ne12 * ne13 > 1);
    const size_t vtcm_budget  = htp_session_vtcm_size(sess);

    const int dense_hvx_override = htp_matmul_dense_hvx_override();
    const int dense_hmx_min_rows = htp_mm_dispatch_dense_hmx_min_rows_for_arch(
            opt_arch, (int) htp_session_n_hvx(sess), dense_hvx_override);
    const bool hmx_enabled  = (htp_session_n_hmx(sess) > 0) && (opt_mm_select >= 2);
    const bool hmx_eligible = hmx_enabled && htp_matmul_is_hmx_eligible(
            src0, src1, dst, is_matmul_id, is_batched, dense_hmx_min_rows);

    // MoE (MUL_MAT_ID) small-batch preference.
    //
    // For MUL_MAT_ID, `ne12` is the number of tokens (src1 is [K, n_expert_used, n_tokens, 1]).
    // HMX pads every expert's M to the hard 32-row tile (HTP_MM_HMX_TILE_N_ROWS), while a
    // decode/verify batch gives each expert only ~1-2 rows, so the padded work dominates.
    // Single-op measurements on vivo SM8850 (see exps/hmx-threshold-20261106/README.md):
    // HVX is 3.9x faster at n=5 and 4.4x at n=12.
    //
    // The window is the largest n_tokens for which HVX is *tried first*; whether a concrete
    // shape actually fits the session VTCM budget is decided by the HVX layout solve below
    // (an UNSUPPORTED verdict falls back to HMX), and shapes above the window keep the
    // previous HMX-first order. The cap scales with the number of HVX contexts, so it is
    // derived from the session (v79/SM8750: 6 HVX -> 32, n=18/32 -76.1%/-67.4% vs HMX-first
    // in the same-binary A/B; v81/SM8850: 8 HVX -> 32) and can be forced with
    // GGML_HEXAGON_MOE_HVX_FIRST_MAX_NROWS for one-binary sweeps.
    //
    // When both kernels are possible, try HVX first and keep HMX as the fallback for shapes
    // HVX cannot serve (wide batch with large K). n > window keeps the previous HMX-first order.
    // The window only widens where HMX is otherwise eligible (n > 4), and an HVX "unsupported"
    // verdict still falls through to the HMX solve below, so that fallback stays intact.
    const int moe_hvx_max = htp_moe_hvx_first_window(htp_session_n_hvx(sess));
    // Dense (MUL_MAT / MUL_MAT+ADD) narrow-batch preference: for 5 <= m <= max_rows,
    // try HVX before HMX. max_rows is derived from arch/n_hvx by htp-mm-dispatch.h
    // (v81/v85 / 8 HVX -> 3, i.e. HMX from m >= 4; v79 / 6 HVX -> 4), and the
    // same binary can sweep it with GGML_HEXAGON_MM_DENSE_HVX_MAX_ROWS
    // (-1 = auto, 0 = legacy m>=5 HMX, 1..8 = explicit m limit). MUL_MAT_ID never takes this branch:
    // it has the MoE window above.
    const bool moe_hvx_first = is_matmul_id && ne12 <= moe_hvx_max;
    const bool dense_hvx_first = !is_matmul_id && htp_mm_dispatch_dense_prefer_hvx_for_arch(
            opt_arch, (int) htp_session_n_hvx(sess), dense_hvx_override, ne11,
            (ne01 + HTP_TENSOR_TILE_N_ROWS - 1) / HTP_TENSOR_TILE_N_ROWS);
    if (hmx_eligible && (moe_hvx_first || dense_hvx_first)) {
        htp_kparams_solve_hvx_mm(sess, src0, src1, dst, wtype, is_tiled, ne02, ne03, ne10, ne11, ne12, ne13,
                                 is_matmul_id, src2_row_size, vtcm_budget, kparams);
        if (kparams->kernel_type != HTP_MM_KERNEL_UNSUPPORTED) {
            goto finalize;
        }
        // HVX cannot serve this shape - retry with HMX below.
        memset(kparams, 0, sizeof(*kparams));
    }

    if (hmx_eligible) {
        int hmx_ne02 = ne02;
        if (is_matmul_id) {
            ggml_hexagon_slab_meta slab_meta;
            if (ggml_hexagon_slab_meta_get(src0, &slab_meta) && (int) slab_meta.n_slots > hmx_ne02) {
                hmx_ne02 = (int) slab_meta.n_slots;
            }
        }
        if (htp_kparams_solve_hmx_mm(sess, src0, src1, dst, wtype, ne00_padded, ne01_tiled, hmx_ne02, ne11, ne12, ne11_padded, is_matmul_id, is_batched, src2_size, vtcm_budget, kparams)) {
            goto finalize;
        }
    }

    htp_kparams_solve_hvx_mm(sess, src0, src1, dst, wtype, is_tiled, ne02, ne03, ne10, ne11, ne12, ne13, is_matmul_id, src2_row_size, vtcm_budget, kparams);

finalize:
    kparams->div_ne12_ne1         = init_fastdiv_values(ne12 * ne11);
    kparams->div_ne1              = init_fastdiv_values(ne11);
    kparams->div_r2               = init_fastdiv_values((ne02 > 0 && ne12 >= ne02) ? (ne12 / ne02) : 1);
    kparams->div_r3               = init_fastdiv_values((ne03 > 0 && ne13 >= ne03) ? (ne13 / ne03) : 1);
    kparams->div_ne12             = init_fastdiv_values(ne12);
    kparams->disable_vec_dot_32x4 = htp_mm_disable_vec_dot_32x4();

    if (kparams->kernel_type == HTP_MM_KERNEL_UNSUPPORTED || (size_t) kparams->vtcm_size > vtcm_budget) {
        HEX_VERBOSE("ggml-hex: %s supported %s VTCM size needed (%d) > budget (%zu)\n",
                    htp_session_name(sess), is_matmul_id ? "MUL_MAT_ID" : "MUL_MAT", kparams->vtcm_size, vtcm_budget);
        return false;
    }
    return true;
}

static bool htp_matmul_check_types(
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst
) {
    const bool is_matmul_id = (dst->op == GGML_OP_MUL_MAT_ID);

    if (dst->type != GGML_TYPE_F32) {
        return false;
    }

    if (is_matmul_id) {
        const struct ggml_tensor * src2 = dst->src[2];
        if (src1->type != GGML_TYPE_F32 || !src2 || src2->type != GGML_TYPE_I32) {
            return false;
        }
        if (ggml_get_op_params_i32(dst, 3) == GGML_PREC_BF16 || ggml_get_op_params_i32(dst, 3) == GGML_PREC_F32) {
            return false;
        }
        switch (src0->type) {
            case GGML_TYPE_Q1_0:
            case GGML_TYPE_Q2_0:
            case GGML_TYPE_IQ2_NL:
            case GGML_TYPE_IQ3_NL:
            case GGML_TYPE_IQ2_NL_G16:
            case GGML_TYPE_IQ3_NL_G16:
            case GGML_TYPE_IQ5_NL_G16:
            case GGML_TYPE_Q4_0:
            case GGML_TYPE_Q4_1:
            case GGML_TYPE_Q5_0:
            case GGML_TYPE_Q5_1:
            case GGML_TYPE_Q8_0:
            case GGML_TYPE_IQ3_XXS:
            case GGML_TYPE_IQ4_NL:
            case GGML_TYPE_MXFP4:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q2_K:
                if (!ggml_is_contiguous(src0) || ggml_is_permuted(src0)) {
                    return false;
                }
                if (ggml_is_view(src0) && !ggml_hexagon_tensor_is_tiled(src0)) {
                    // Runtime MoE slot banks expose each layer as a view over the
                    // shared slot bank. Those views are flagged as tiled when they
                    // are allocated (see the alloc-only buft); a plain raw view
                    // must not be silently consumed as tiled.
                    return false;
                }
                if (src0->ne[0] % ggml_blck_size(src0->type) != 0) {
                    return false;
                }
                if (src0->ne[0] % (int64_t) htp_tensor_get_tile_k(src0->type) != 0) {
                    return false;
                }
                return true;

            case GGML_TYPE_F16:
            case GGML_TYPE_F32:
            case GGML_TYPE_BF16:
                if (!ggml_is_contiguous(src0) || ggml_is_permuted(src0)) {
                    return false;
                }
                return src0->ne[0] % 32 == 0;

            default:
                return false;
        }
    }

    if (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16) {
        return false;
    }
    if (src1->ne[2] < src0->ne[2] || src1->ne[3] < src0->ne[3] ||
        src1->ne[2] % src0->ne[2] != 0 || src1->ne[3] % src0->ne[3] != 0) {
        return false;
    }

    switch (src0->type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_IQ2_NL:
        case GGML_TYPE_IQ3_NL:
        case GGML_TYPE_IQ2_NL_G16:
        case GGML_TYPE_IQ3_NL_G16:
        case GGML_TYPE_IQ5_NL_G16:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q2_K:
            if (!ggml_is_contiguous(src0) || ggml_is_permuted(src0) || ggml_is_view(src0)) {
                return false;
            }
            return src0->ne[0] % ggml_blck_size(src0->type) == 0 &&
                   src0->ne[0] % (int64_t) htp_tensor_get_tile_k(src0->type) == 0;

        case GGML_TYPE_F32:
            if (src1->type != GGML_TYPE_F32) {
                return false;
            }
            return src0->nb[1] >= src0->nb[0];

        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
            return src0->nb[1] >= src0->nb[0];

        default:
            return false;
    }
}

static bool htp_kparams_solve_matmul(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_mm_kernel_params * kparams
) {
    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    const struct ggml_tensor * dst  = op;

    if (!htp_matmul_check_types(src0, src1, dst)) {
        return false;
    }
    if (htp_matmul_can_collapse(src0, src1, dst)) {
        const ggml_tensor src1_collapsed = htp_tensor_collapse_rows(src1);
        const ggml_tensor dst_collapsed  = htp_tensor_collapse_rows(dst);
        return htp_kparams_solve_matmul_impl(sess, src0, &src1_collapsed, &dst_collapsed, 0, 0, kparams);
    }
    return htp_kparams_solve_matmul_impl(sess, src0, src1, dst, 0, 0, kparams);
}

bool htp_matmul_add_can_collapse(
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * src2,
    const struct ggml_tensor * dst
) {
    if (!htp_matmul_can_collapse(src0, src1, dst)) {
        return false;
    }
    if (!src2) {
        return true;
    }
    const int64_t src2_nrows = src2->ne[1] * src2->ne[2] * src2->ne[3];
    if (src2_nrows == 1) {
        return true;
    }
    size_t s2;
    return src2->nb[0] == ggml_type_size(src2->type) &&
           ggml_are_same_shape(src2, dst) &&
           htp_rows_stride(src2->ne, src2->nb, &s2);
}

bool htp_kparams_solve_matmul_add(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * src2,
    const struct ggml_tensor * dst,
    struct htp_mm_kernel_params * kparams
) {
    if (htp_matmul_add_can_collapse(src0, src1, src2, dst)) {
        const ggml_tensor src1_collapsed = htp_tensor_collapse_rows(src1);
        const ggml_tensor dst_collapsed  = htp_tensor_collapse_rows(dst);
        const ggml_tensor src2_collapsed = (src2 && (src2->ne[1] * src2->ne[2] * src2->ne[3] > 1))
                                           ? htp_tensor_collapse_rows(src2)
                                           : (src2 ? *src2 : ggml_tensor{});
        const struct ggml_tensor * p_src2 = src2 ? &src2_collapsed : nullptr;
        const size_t src2_size = p_src2 ? hex_round_up(ggml_nbytes(p_src2), 128) : 0;
        return htp_kparams_solve_matmul_impl(sess, src0, &src1_collapsed, &dst_collapsed, p_src2 ? p_src2->nb[1] : 0, src2_size, kparams);
    }
    const size_t src2_size = src2 ? hex_round_up(ggml_nbytes(src2), 128) : 0;
    return htp_kparams_solve_matmul_impl(sess, src0, src1, dst, src2 ? src2->nb[1] : 0, src2_size, kparams);
}

bool htp_kparams_solve_mmnx(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * act,
    int32_t n_weights,
    struct htp_mm_kernel_params * kparams
) {
    const uint32_t n_hvx       = htp_session_n_hvx(sess);
    const uint32_t n_hmx       = htp_session_n_hmx(sess);
    const size_t   vtcm_budget = htp_session_vtcm_size(sess);

    memset(kparams, 0, sizeof(*kparams));
    kparams->n_hvx = n_hvx;

    const int ne00 = src0->ne[0];
    const int ne01 = src0->ne[1];
    const int ne02 = src0->ne[2];
    const int ne03 = src0->ne[3];

    const int ne10 = act->ne[0];
    const int ne11 = act->ne[1];
    const int ne12 = act->ne[2];
    const int ne13 = act->ne[3];

    const bool is_tiled    = ggml_hexagon_tensor_will_tile(src0);
    const int  wtype       = (is_tiled && (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16)) ? GGML_TYPE_F16 : src0->type;
    const int  ne00_padded = is_tiled ? hex_round_up(ne00, 32) : ne00;
    const int  ne11_padded = hex_round_up(ne11, 32);
    const int  ne01_tiled  = hex_round_up(ne01, 32);
    const bool is_batched  = (ne02 * ne03 > 1 || ne12 * ne13 > 1);

    const int dense_hvx_override = htp_matmul_dense_hvx_override();
    const int dense_hmx_min_rows = htp_mm_dispatch_dense_hmx_min_rows_for_arch(
            opt_arch, n_hvx, dense_hvx_override);
    const bool dense_hvx_first = htp_mm_dispatch_dense_prefer_hvx_for_arch(
            opt_arch, n_hvx, dense_hvx_override, ne11,
            (ne01 + HTP_TENSOR_TILE_N_ROWS - 1) / HTP_TENSOR_TILE_N_ROWS);
    const bool hmx_enabled = (n_hmx > 0) && (opt_mm_select >= 2);
    const bool force_hmx_quant_f16 = is_tiled && act->type == GGML_TYPE_F16 &&
                                     ggml_is_quantized((ggml_type) wtype);
    if (hmx_enabled && (!dense_hvx_first || force_hmx_quant_f16) &&
            htp_matmul_is_hmx_eligible(src0, act, nullptr, false, is_batched, dense_hmx_min_rows)) {
        if (htp_kparams_solve_hmx_mm(sess, src0, act, nullptr, wtype, ne00_padded, ne01_tiled, ne02, ne11, ne12, ne11_padded, false, is_batched, 0, vtcm_budget, kparams)) {
            kparams->n_weights = n_weights;
            goto finalize;
        }
    }

    if (!is_tiled || act->type != GGML_TYPE_F32 || ne10 % 32 != 0) {
        kparams->kernel_type = HTP_MM_KERNEL_UNSUPPORTED;
        return false;
    }

    {
        const int    act_nrows      = ne11 * ne12 * ne13;
        const int    rows_per_slice = (ne02 > 0 && ne03 > 0 && ne12 >= ne02 && ne13 >= ne03 &&
                                       (ne12 % ne02) == 0 && (ne13 % ne03) == 0)
                                    ? (ne11 * (ne12 / ne02) * (ne13 / ne03))
                                    : act_nrows;
        const size_t act_row_size   = htp_mm_tiled_act_row_size(wtype, ne10);
        const size_t src0_row_size  = src0->nb[1];

        const uint32_t max_prefetch = (rows_per_slice > HTP_MM_HMX_MIN_NROWS) ? 2 : htp_hvx_max_prefetch_for_vtcm(vtcm_budget);
        uint32_t best_n_prefetch = 2;
        for (uint32_t d = max_prefetch; d >= 2; d /= 2) {
            struct htp_mm_hvx_vtcm_layout L;
            htp_mm_hvx_vtcm_layout_build(
                &L, HTP_MM_KERNEL_HVX_QUANT_ROW, wtype, ne10, act_nrows, n_hvx,
                0, src0_row_size, act_row_size, 0, d, false, true
            );
            if (L.total_bytes <= htp_hvx_prefetch_vtcm_cap(vtcm_budget, d)) {
                best_n_prefetch = d;
                break;
            }
        }

        struct htp_mm_hvx_vtcm_layout L;
        htp_mm_hvx_vtcm_layout_build(
            &L, HTP_MM_KERNEL_HVX_QUANT_ROW, wtype, ne10, act_nrows, n_hvx,
            0, src0_row_size, act_row_size, 0, best_n_prefetch, false, true
        );

        if (opt_mm_select >= 1 && L.total_bytes <= vtcm_budget) {
            kparams->kernel_type       = HTP_MM_KERNEL_HVX_QUANT_ROW;
            kparams->tile_size         = htp_tensor_get_tile_size(wtype);
            kparams->aligned_tile_size = htp_tensor_get_tile_padded_size(wtype);
            kparams->act_row_size      = act_row_size;
            kparams->vtcm_bias_size    = 0;
            kparams->vtcm_size         = L.total_bytes;
            kparams->n_prefetch        = best_n_prefetch;
            kparams->n_weights         = n_weights;
        } else {
            kparams->kernel_type = HTP_MM_KERNEL_UNSUPPORTED;
            return false;
        }
    }

finalize:
    kparams->div_ne12_ne1         = init_fastdiv_values(ne12 * ne11);
    kparams->div_ne1              = init_fastdiv_values(ne11);
    kparams->div_r2               = init_fastdiv_values((ne02 > 0 && ne12 >= ne02) ? (ne12 / ne02) : 1);
    kparams->div_r3               = init_fastdiv_values((ne03 > 0 && ne13 >= ne03) ? (ne13 / ne03) : 1);
    kparams->div_ne12             = init_fastdiv_values(ne12);
    kparams->disable_vec_dot_32x4 = htp_mm_disable_vec_dot_32x4();
    return (size_t) kparams->vtcm_size <= vtcm_budget;
}

bool htp_kparams_solve_mmidnx(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * act,
    const struct ggml_tensor * dst,
    int32_t n_weights,
    struct htp_mm_kernel_params * kparams
) {
    const bool ok = htp_kparams_solve_matmul_impl(sess, src0, act, dst, 0, 0, kparams);
    kparams->n_weights = n_weights;
    return ok;
}

static bool htp_kparams_solve_binary(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op_tensor,
    struct htp_binary_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const uint32_t op = htp_op_remap(op_tensor);
    const struct ggml_tensor * src0 = op_tensor->src[0];
    const struct ggml_tensor * src1 = op_tensor->src[1];
    const struct ggml_tensor * src2 = (op == HTP_OP_ADD_ID) ? op_tensor->src[2] : nullptr;
    const struct ggml_tensor * dst  = op_tensor;

    const bool is_add_id = (op == HTP_OP_ADD_ID);
    if (is_add_id) {
        if (!src2) {
            return false;
        }
        if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || src2->type != GGML_TYPE_I32) {
            return false;
        }
        if (!ggml_are_same_shape(src0, dst)) {
            return false;
        }
        if (src1->ne[0] != src0->ne[0] || src1->ne[2] != 1 || src1->ne[3] != 1) {
            return false;
        }
        if (src2->ne[0] != src0->ne[1] || src2->ne[1] != src0->ne[2]) {
            return false;
        }
        if (src0->nb[0] != sizeof(float) || src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) || src2->nb[0] != sizeof(int32_t)) {
            return false;
        }
        if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
            return false;
        }
        if (src2->nb[1] < src2->ne[0] * sizeof(int32_t)) {
            return false;
        }
    } else {
        if ((src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16) ||
            src1->type != src0->type || dst->type != src0->type) {
            return false;
        }
        if (ggml_is_permuted(src0) || ggml_is_permuted(dst) || !ggml_are_same_shape(src0, dst)) {
            return false;
        }
        if (!ggml_can_repeat(src1, src0) || ggml_is_permuted(src1)) {
            return false;
        }
    }

    const uint32_t max_hvx_sess     = htp_session_n_hvx(sess);
    const size_t   vtcm_size        = htp_session_vtcm_size(sess);

    const size_t elem_size     = ggml_type_size(src0->type);
    const size_t src0_row_size = src0->ne[0] * elem_size;
    const size_t src1_row_size = src1->ne[0] * elem_size;
    const size_t dst_row_size  = dst->ne[0]  * elem_size;

    const size_t src0_row_size_aligned = hex_round_up(src0_row_size, 128);
    const size_t src1_row_size_aligned = hex_round_up(src1_row_size, 128);
    const size_t dst_row_size_aligned  = hex_round_up(dst_row_size,  128);

    if (!htp_binary_strides_safe(src0, src1, dst, elem_size)) {
        return false;
    }

    const bool is_scalar = !is_add_id && src1->ne[0] == 1;
    const bool is_row_bcast = !is_add_id && !is_scalar &&
        src1->ne[0] == src0->ne[0] &&
        (src0->ne[1] > 1 || src0->ne[2] > 1 || src0->ne[3] > 1) &&
        src1->ne[1] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1;
    const bool is_same_shape = !is_add_id && !is_scalar &&
        src1->ne[0] == src0->ne[0] &&
        src1->ne[1] == src0->ne[1] &&
        (src1->ne[2] == src0->ne[2] || src1->ne[2] == 1) &&
        (src1->ne[3] == src0->ne[3] || src1->ne[3] == 1);
    const bool is_complex          = !is_add_id && !is_scalar && !is_same_shape && !is_row_bcast && (src1->ne[0] == src0->ne[0]);
    const bool is_contig           = ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst);
    const bool is_scalar_broadcast = !is_add_id && (ggml_nelements(src1) == 1);

    if (!is_add_id && is_contig && (ggml_are_same_shape(src0, src1) || is_scalar_broadcast)) {
        const uint32_t total_elems        = (uint32_t) ggml_nelements(src0);
        const uint32_t max_chunk_elems    = 32768 / elem_size;
        const uint32_t min_chunk_elems    = 256;
        const uint32_t target_chunk_elems = hex_round_up((total_elems + (2 * max_hvx_sess) - 1) / (2 * max_hvx_sess), 32);
        const uint32_t chunk_size         = (std::min)(max_chunk_elems, (std::max)(target_chunk_elems, min_chunk_elems));
        const uint32_t chunk_bytes        = hex_round_up(chunk_size * elem_size, 128);
        const uint32_t total_chunks       = (total_elems + chunk_size - 1) / chunk_size;
        const uint32_t n_hvx              = (total_chunks >= 2) ? (std::min)(max_hvx_sess, total_chunks) : 1;

        kparams->kernel_type           = HTP_BINARY_KERNEL_CHUNKED;
        kparams->n_hvx                 = n_hvx;
        kparams->n_srcs                = 2;
        kparams->rows_per_buffer       = 1;
        kparams->src0_row_size_aligned = src0_row_size_aligned;
        kparams->src1_row_size_aligned = is_scalar_broadcast ? 0 : src1_row_size_aligned;
        kparams->dst_row_size_aligned  = dst_row_size_aligned;
        kparams->src1_size             = 0;
        kparams->chunk_size            = chunk_size;
        kparams->chunk_bytes           = chunk_bytes;
        kparams->is_scalar             = is_scalar_broadcast ? 1 : 0;

        struct htp_binary_vtcm_layout L;
        htp_binary_vtcm_layout_build(&L, kparams, vtcm_size);
        if (L.total_bytes == 0 || L.total_bytes > vtcm_size) {
            return false;
        }

        kparams->vtcm_size = L.total_bytes;
        return true;
    }

    enum htp_binary_kernel_type kernel_type;
    size_t src1_size = 0;
    size_t src2_size = 0;

    if (is_add_id) {
        kernel_type = HTP_BINARY_KERNEL_ADD_ID;
        src1_size   = hex_round_up(src1->ne[1] * src1_row_size_aligned, 128);
        src2_size   = hex_round_up(ggml_nelements(src2) * sizeof(int32_t), 128);
        if (src1_size + src2_size > vtcm_size) {
            return false;
        }
    } else if (is_row_bcast) {
        kernel_type = HTP_BINARY_KERNEL_ROW_BCAST;
        src1_size   = src1_row_size_aligned;
    } else if (is_scalar) {
        src1_size = hex_round_up(ggml_nelements(src1) * elem_size, 128);
        if (src1_size > vtcm_size) {
            return false;
        }
        kernel_type           = HTP_BINARY_KERNEL_SCALAR;
        kparams->src1_strided = !ggml_is_contiguous(src1) ? 1 : 0;
    } else if (is_same_shape) {
        kernel_type = HTP_BINARY_KERNEL_SAME_SHAPE;
    } else if (is_complex) {
        src1_size = hex_round_up(ggml_nelements(src1) * elem_size + 128, 128);
        if (src1_size > vtcm_size) {
            return false;
        }
        kernel_type           = HTP_BINARY_KERNEL_COMPLEX;
        kparams->src1_strided = !ggml_is_contiguous(src1) ? 1 : 0;
    } else {
        src1_size = hex_round_up(ggml_nelements(src1) * elem_size + 128, 128);
        if (src1_size > vtcm_size) {
            return false;
        }
        kernel_type           = HTP_BINARY_KERNEL_REPEAT;
        kparams->src1_strided = !ggml_is_contiguous(src1) ? 1 : 0;
    }

    const uint32_t src0_nrows          = src0->ne[1] * src0->ne[2] * src0->ne[3];
    const uint32_t min_rows_per_hvx    = (uint32_t) (std::max<size_t>(1, (128 + dst_row_size - 1) / dst_row_size));
    const uint32_t max_hvx             = (std::max)(1u, src0_nrows / min_rows_per_hvx);

    kparams->kernel_type           = kernel_type;
    kparams->n_hvx                 = (std::min)(max_hvx_sess, max_hvx);
    kparams->n_srcs                = 2;
    kparams->src0_row_size_aligned = src0_row_size_aligned;
    kparams->src1_row_size_aligned = src1_row_size_aligned;
    kparams->dst_row_size_aligned  = dst_row_size_aligned;
    kparams->src1_size             = src1_size;
    kparams->src2_size             = src2_size;

    const bool src0_contig_dim1 = (src0->nb[2] == src0->ne[1] * src0->nb[1]);
    const bool src1_contig_dim1 = (src1->nb[2] == src1->ne[1] * src1->nb[1]);
    const bool dst_contig_dim1  = (dst->nb[2]  == src0->ne[1] * dst->nb[1]);

    const bool src0_contig_dim2 = (src0->nb[3] == src0->ne[2] * src0->nb[2]);
    const bool src1_contig_dim2 = (src1->nb[3] == src1->ne[2] * src1->nb[2]);
    const bool dst_contig_dim2  = (dst->nb[3]  == src0->ne[2] * dst->nb[2]);

    bool split_at_ne01 = false;
    if (src0->ne[2] > 1) {
        if (kernel_type == HTP_BINARY_KERNEL_SAME_SHAPE) {
            split_at_ne01 = (src1->ne[2] != src0->ne[2]) || !src0_contig_dim1 || !src1_contig_dim1 || !dst_contig_dim1;
        } else if (kernel_type == HTP_BINARY_KERNEL_ROW_BCAST) {
            split_at_ne01 = !src0_contig_dim1 || !dst_contig_dim1;
        } else {
            split_at_ne01 = true;
        }
    }
    kparams->split_at_ne01 = split_at_ne01 ? 1 : 0;

    bool split_at_ne02 = false;
    if (src0->ne[3] > 1) {
        if (kernel_type == HTP_BINARY_KERNEL_SAME_SHAPE) {
            split_at_ne02 = (src1->ne[3] != src0->ne[3]) || !src0_contig_dim2 || !src1_contig_dim2 || !dst_contig_dim2;
        } else if (kernel_type == HTP_BINARY_KERNEL_ROW_BCAST) {
            split_at_ne02 = !src0_contig_dim2 || !dst_contig_dim2;
        } else {
            split_at_ne02 = true;
        }
    }
    kparams->split_at_ne02 = split_at_ne02 ? 1 : 0;

    kparams->div_ne01  = init_fastdiv_values((uint32_t) src0->ne[1]);
    kparams->div_ne02  = init_fastdiv_values((uint32_t) src0->ne[2]);
    kparams->div_ne012 = init_fastdiv_values((uint32_t) (src0->ne[1] * src0->ne[2]));
    kparams->div_ne11  = init_fastdiv_values((uint32_t) src1->ne[1]);
    kparams->div_ne12  = init_fastdiv_values((uint32_t) src1->ne[2]);
    kparams->div_ne13  = init_fastdiv_values((uint32_t) src1->ne[3]);

    struct htp_binary_vtcm_layout L;
    htp_binary_vtcm_layout_build(&L, kparams, vtcm_size);
    if (L.rows_per_buffer == 0 || L.total_bytes > vtcm_size) {
        if (!is_add_id && is_contig && (ggml_are_same_shape(src0, src1) || is_scalar_broadcast)) {
            const uint32_t total_elems = (uint32_t) ggml_nelements(src0);
            return htp_binary_solve_chunked(&L, kparams, total_elems, (uint32_t) elem_size,
                                            max_hvx_sess, 2, is_scalar_broadcast, vtcm_size);
        }
        return false;
    }

    kparams->rows_per_buffer = L.rows_per_buffer;
    kparams->vtcm_size       = L.total_bytes;

    return true;
}

// collapse contiguous dims of elementwise ops so that rows fill at least one HVX vector
static void htp_collapse_dims(struct ggml_tensor ** tensors, size_t n_tensors, size_t elem_size, uint32_t n_hvx) {
    if (n_tensors == 0 || !tensors[0]) {
        return;
    }
    for (size_t t = 0; t < n_tensors; t++) {
        if (!tensors[t] || tensors[t]->nb[0] != elem_size) {
            return;
        }
        if (t > 0 && !ggml_are_same_shape(tensors[0], tensors[t])) {
            return;
        }
    }

    struct ggml_tensor * t0 = tensors[0];

    while (t0->ne[1] > 1 || t0->ne[2] > 1 || t0->ne[3] > 1) {
        const size_t row_size = (size_t) t0->ne[0] * elem_size;
        bool rows_contig = true;
        for (size_t t = 0; t < n_tensors; t++) {
            if (tensors[t]->nb[1] != (size_t) tensors[t]->ne[0] * elem_size) {
                rows_contig = false;
                break;
            }
        }
        bool all_ne1_one = true;
        for (size_t t = 0; t < n_tensors; t++) {
            if (tensors[t]->ne[1] != 1) {
                all_ne1_one = false;
                break;
            }
        }
        const bool can_merge = all_ne1_one ||
                               (rows_contig && (t0->ne[0] == 1 || (row_size < 128 && row_size * t0->ne[1] <= 2048)));
        if (!can_merge) {
            break;
        }
        for (size_t t = 0; t < n_tensors; t++) {
            tensors[t]->ne[0] *= tensors[t]->ne[1];
            tensors[t]->ne[1]  = tensors[t]->ne[2];
            tensors[t]->ne[2]  = tensors[t]->ne[3];
            tensors[t]->ne[3]  = 1;
            tensors[t]->nb[1]  = tensors[t]->nb[2];
            tensors[t]->nb[2]  = tensors[t]->nb[3];
            tensors[t]->nb[3]  = tensors[t]->nb[2] * tensors[t]->ne[2];
        }
    }

    // ne1 too big to merge in full: merge it in chunks of k rows (k divides ne1)
    const size_t row_size = (size_t) t0->ne[0] * elem_size;
    bool rows_contig = true;
    for (size_t t = 0; t < n_tensors; t++) {
        if (tensors[t]->nb[1] != row_size) {
            rows_contig = false;
            break;
        }
    }
    if (t0->ne[1] > 1 && row_size < 128 && rows_contig) {
        int64_t k = 2048 / row_size;
        while (k > 1 && t0->ne[1] % k != 0) {
            k--;
        }
        if (k > 1) {
            for (size_t t = 0; t < n_tensors; t++) {
                tensors[t]->ne[0] *= k;
                tensors[t]->ne[1] /= k;
                tensors[t]->nb[1] *= k;
                tensors[t]->nb[2]  = tensors[t]->nb[1] * tensors[t]->ne[1];
                tensors[t]->nb[3]  = tensors[t]->nb[2] * tensors[t]->ne[2];
            }
        }
    }

    // nrows too small to saturate threads: split ne0 into k rows (k divides ne0)
    const size_t   row_size_curr = (size_t) t0->ne[0] * elem_size;
    const uint32_t nrows         = (uint32_t) (t0->ne[1] * t0->ne[2] * t0->ne[3]);
    rows_contig = true;
    for (size_t t = 0; t < n_tensors; t++) {
        if (tensors[t]->ne[1] != 1 && tensors[t]->nb[1] != row_size_curr) {
            rows_contig = false;
            break;
        }
    }
    if (nrows < n_hvx && rows_contig && row_size_curr >= 4096) {
        const size_t vec_elems = 128 / elem_size;
        int64_t k = std::max<int64_t>(row_size_curr / 16384, (n_hvx * 4 + nrows - 1) / nrows);
        k = std::min<int64_t>(k, row_size_curr / 2048);
        while (k > 1 && t0->ne[0] % (k * vec_elems) != 0) {
            k--;
        }
        if (k > 1) {
            for (size_t t = 0; t < n_tensors; t++) {
                tensors[t]->ne[0] /= k;
                tensors[t]->ne[1] *= k;
                tensors[t]->nb[1]  = tensors[t]->ne[0] * elem_size;
                tensors[t]->nb[2]  = tensors[t]->nb[1] * tensors[t]->ne[1];
                tensors[t]->nb[3]  = tensors[t]->nb[2] * tensors[t]->ne[2];
            }
        }
    }
}

static bool htp_kparams_solve_unary_impl(
    const struct ggml_hexagon_session * sess,
    uint32_t op,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst,
    struct htp_unary_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    if (!htp_op_is_unary((htp_op_code) op)) {
        return false;
    }

    if (op == HTP_OP_HADAMARD) {
        const int64_t n = src0->ne[0];
        if (n < 32 || (n & (n - 1)) != 0) {
            return false;
        }
        if (!dst->src[0] || dst->src[0]->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16)) {
            return false;
        }
    } else {
        if ((src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16) || dst->type != src0->type) {
            return false;
        }
        if (op == HTP_OP_TRI && (src0->type != GGML_TYPE_F32 || !ggml_is_contiguous(src0))) {
            return false;
        }
        if (src0->type == GGML_TYPE_F16) {
            switch (op) {
                case HTP_OP_NORM:
                case HTP_OP_RMS_NORM:
                case HTP_OP_L2_NORM:
                case HTP_OP_SCALE:
                case HTP_OP_CLAMP:
                case HTP_OP_SQR:
                case HTP_OP_SQRT:
                case HTP_OP_UNARY_LOG:
                case HTP_OP_UNARY_ABS:
                case HTP_OP_UNARY_STEP:
                case HTP_OP_UNARY_CEIL:
                case HTP_OP_UNARY_SGN:
                    break;
                default:
                    return false;
            }
        }
    }

    if (!ggml_is_contiguous_rows(src0) || !ggml_is_contiguous(dst) || !ggml_are_same_shape(src0, dst)) {
        return false;
    }

    const size_t elem_size = ggml_type_size(src0->type);

    const size_t dst_data_row_size  = dst->ne[0]  * ggml_type_size(dst->type);

    const uint32_t src0_nrows          = src0->ne[1] * src0->ne[2] * src0->ne[3];
    const uint32_t min_rows_per_hvx    = (uint32_t) (std::max<size_t>(1, (128 + dst_data_row_size - 1) / dst_data_row_size));
    const uint32_t max_hvx             = (std::max)(1u, src0_nrows / min_rows_per_hvx);
    const uint32_t n_hvx               = (std::min)(htp_session_n_hvx(sess), max_hvx);
    const size_t   vtcm_size           = htp_session_vtcm_size(sess);

    kparams->n_hvx = n_hvx;

    const bool has_weight       = (op == HTP_OP_RMS_NORM_MUL || op == HTP_OP_RMS_NORM_MUL_ADD);
    const bool broadcast_weight = has_weight && (src1->ne[1] * src1->ne[2] * src1->ne[3] == 1);
    if (op == HTP_OP_RMS_NORM_MUL_ADD && !broadcast_weight) {
        return false;
    }
    kparams->broadcast_weight   = broadcast_weight;

    const bool     src0_contig        = ggml_is_contiguous_1(src0);
    const bool     src1_contig        = (has_weight && !broadcast_weight) ? ggml_is_contiguous_1(src1) : true;
    const uint32_t src0_nrows_per_hvx = (src0_nrows + n_hvx - 1) / n_hvx;
    const uint32_t min_block_rows     = (uint32_t) (std::max<size_t>(1, 2048 / dst_data_row_size));
    uint32_t       max_block          = (src0_contig && src1_contig) ? src0_nrows : (uint32_t) src0->ne[1];
    if (src0_nrows_per_hvx >= 2 * min_block_rows) {
        max_block = (std::min)(max_block, (std::max)(min_block_rows, src0_nrows_per_hvx / 4));
    }

    kparams->src0_contig = src0_contig ? 1 : 0;
    kparams->src1_contig = src1_contig ? 1 : 0;

    struct htp_unary_vtcm_layout L;
    uint32_t col_tile            = 0;
    uint32_t vtcm_row_per_hvx    = 0;

    htp_unary_solve_layout(&L, op, src0->ne[0], dst->ne[0],
                           has_weight ? src1->ne[0] : 0,
                           max_block, broadcast_weight, n_hvx, vtcm_size, elem_size,
                           &col_tile, &vtcm_row_per_hvx);

    kparams->col_tile  = col_tile;
    kparams->vtcm_size = L.total_bytes;
    kparams->block     = col_tile ? 0 : vtcm_row_per_hvx;

    const uint32_t tiles_per_row = col_tile > 0 ? (src0->ne[0] + col_tile - 1) / col_tile : 1;
    kparams->tiles_per_row       = tiles_per_row;
    kparams->div_ne01            = init_fastdiv_values(src0->ne[1]);
    kparams->div_ne02            = init_fastdiv_values(src0->ne[2]);
    kparams->div_ne012           = init_fastdiv_values(src0->ne[1] * src0->ne[2]);
    kparams->div_tpr             = init_fastdiv_values(tiles_per_row);

    return (col_tile > 0 || vtcm_row_per_hvx > 0) && L.total_bytes <= vtcm_size;
}

static bool htp_kparams_solve_unary(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_unary_kernel_params * kparams
) {
    const htp_op_code opcode = htp_op_remap(op);
    const struct ggml_tensor * src0 = (opcode == HTP_OP_HADAMARD) ? op->src[1] : op->src[0];
    const struct ggml_tensor * src1 = (opcode == HTP_OP_HADAMARD) ? nullptr    : op->src[1];
    return htp_kparams_solve_unary_impl(sess, opcode, src0, src1, op, kparams);
}

bool htp_kparams_solve_rms_norm_mul(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst,
    struct htp_unary_kernel_params * kparams
) {
    return htp_kparams_solve_unary_impl(sess, HTP_OP_RMS_NORM_MUL, src0, src1, dst, kparams);
}

bool htp_kparams_solve_rms_norm_mul_add(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst,
    struct htp_unary_kernel_params * kparams
) {
    return htp_kparams_solve_unary_impl(sess, HTP_OP_RMS_NORM_MUL_ADD, src0, src1, dst, kparams);
}

bool htp_kparams_solve_repeat_get_rows(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst,
    struct htp_get_rows_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    if (src0->type != GGML_TYPE_F32  && src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_BF16 && src0->type != GGML_TYPE_I32  &&
        src0->type != GGML_TYPE_Q1_0 && src0->type != GGML_TYPE_Q2_0 &&
        src0->type != GGML_TYPE_IQ2_NL && src0->type != GGML_TYPE_IQ3_NL &&
        src0->type != GGML_TYPE_IQ2_NL_G16 && src0->type != GGML_TYPE_IQ3_NL_G16 && src0->type != GGML_TYPE_IQ5_NL_G16 &&
        src0->type != GGML_TYPE_Q4_0 && src0->type != GGML_TYPE_IQ4_NL &&
        src0->type != GGML_TYPE_Q5_0 && src0->type != GGML_TYPE_Q5_1 &&
        src0->type != GGML_TYPE_Q8_0 && src0->type != GGML_TYPE_Q4_K && src0->type != GGML_TYPE_Q5_K && src0->type != GGML_TYPE_Q6_K) {
        return false;
    }

    if (!ggml_is_contiguous_rows(src0) || !ggml_is_contiguous_rows(src1) || !ggml_is_contiguous_rows(dst)) {
        return false;
    }

    if (src1->type != GGML_TYPE_I32 && src1->type != GGML_TYPE_I64) {
        return false;
    }

    if (src0->type == dst->type) {
        if (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_I32 && src0->type != GGML_TYPE_F16) {
            return false;
        }
    } else if (src0->type == GGML_TYPE_I32) {
        return false;
    } else if (dst->type != GGML_TYPE_F32) {
        return false;
    }

    const uint32_t ne00 = src0->ne[0];
    const uint32_t ne02 = src0->ne[2];
    const uint32_t ne03 = src0->ne[3];

    const uint32_t ne10 = src1->ne[0];
    const uint32_t ne11 = src1->ne[1];
    const uint32_t ne12 = src1->ne[2];
    const uint32_t nr   = ne10 * ne11 * ne12;

    const bool tiled = ggml_hexagon_tensor_is_tiled(src0);
    if (!tiled && ggml_hexagon_tensor_has_tiled_base(src0)) {
        // Raw view into a tiled base tensor cannot be read by the flat GET_ROWS kernel.
        return false;
    }
    const int  wtype = (tiled && (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16)) ? GGML_TYPE_F16 : src0->type;

    if (tiled) {
        kparams->kernel_type = HTP_GET_ROWS_KERNEL_TILED;
    } else if (src0->type == dst->type) {
        kparams->kernel_type = HTP_GET_ROWS_KERNEL_SAMETYPE;
    } else {
        kparams->kernel_type = HTP_GET_ROWS_KERNEL_FLAT;
    }

    const uint32_t total_tasks          = nr;
    const uint32_t min_tasks_per_hvx    = (uint32_t) (std::max<size_t>(1, (128 + dst->nb[1] - 1) / dst->nb[1]));
    const uint32_t max_hvx              = (std::max)(1u, total_tasks / min_tasks_per_hvx);
    const size_t   vtcm_size            = htp_session_vtcm_size(sess);

    kparams->n_hvx = (std::min)(htp_session_n_hvx(sess), max_hvx);

    struct htp_get_rows_vtcm_layout vtcm_layout = {};
    while (kparams->n_hvx > 0) {
        htp_get_rows_vtcm_layout_build(&vtcm_layout, kparams->kernel_type, wtype, ne00, total_tasks, src1->type, kparams->n_hvx);
        if (vtcm_layout.total_bytes <= vtcm_size) {
            break;
        }
        --kparams->n_hvx;
    }

    if (kparams->n_hvx == 0 && total_tasks > 0) {
        htp_get_rows_vtcm_layout_build(&vtcm_layout, kparams->kernel_type, wtype, ne00, total_tasks, src1->type, 1);
    }

    kparams->vtcm_size   = (total_tasks == 0) ? 0 : vtcm_layout.total_bytes;
    kparams->total_tasks = total_tasks;

    kparams->div_ne10      = ne10 > 0 ? init_fastdiv_values(ne10) : fastdiv_values{0, 0};
    kparams->div_ne10_ne11 = (ne10 * ne11) > 0 ? init_fastdiv_values(ne10 * ne11) : fastdiv_values{0, 0};
    kparams->div_ne02      = ne02 > 0 ? init_fastdiv_values(ne02) : fastdiv_values{0, 0};
    kparams->div_ne03      = ne03 > 0 ? init_fastdiv_values(ne03) : fastdiv_values{0, 0};

    if (total_tasks == 0) {
        return true;
    }
    return kparams->n_hvx > 0 && (size_t) kparams->vtcm_size <= vtcm_size;
}

static bool htp_kparams_solve_get_rows(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_get_rows_kernel_params * kparams
) {
    return htp_kparams_solve_repeat_get_rows(sess, op->src[0], op->src[1], op, kparams);
}

static bool htp_kparams_solve_set_rows(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_set_rows_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    const struct ggml_tensor * dst  = op->src[2] ? op->src[2] : op;

    if (dst->type == GGML_TYPE_Q8_0 && src0->ne[0] < 32) {
        return false;
    }
    if (src0->type != GGML_TYPE_F32) {
        return false;
    }
    if (src1->type != GGML_TYPE_I32 && src1->type != GGML_TYPE_I64) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_F16 && dst->type != GGML_TYPE_Q8_0) {
        return false;
    }

    const uint32_t nr = src0->ne[1];

    kparams->n_hvx       = (std::min)(htp_session_n_hvx(sess), nr);
    kparams->total_tasks = nr;

    struct htp_set_rows_vtcm_layout vtcm_layout;
    htp_set_rows_vtcm_layout_build(&vtcm_layout, dst->type, src0->ne[0], kparams->n_hvx);
    kparams->vtcm_size = vtcm_layout.total_bytes;

    return vtcm_layout.total_bytes <= htp_session_vtcm_size(sess);
}

static bool htp_kparams_solve_softmax(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_softmax_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    const struct ggml_tensor * src2 = op->src[2];
    const struct ggml_tensor * dst  = op;

    if (src2) {
        return false;
    }
    if (src0->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || src0->ne[2] > 512) {
        return false;
    }
    if (src1) {
        if ((src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16) ||
            src0->ne[0] != src1->ne[0] || src1->ne[1] < src0->ne[1] ||
            src0->ne[2] % src1->ne[2] != 0 || src0->ne[3] % src1->ne[3] != 0 ||
            !ggml_is_contiguous(src1)) {
            return false;
        }
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(dst)) {
        return false;
    }

    const uint32_t src0_nrows          = src0->ne[1] * src0->ne[2] * src0->ne[3];
    const size_t   dst_data_row_size   = op->ne[0] * ggml_type_size(op->type);
    const uint32_t min_rows_per_hvx    = (uint32_t) (std::max<size_t>(1, (128 + dst_data_row_size - 1) / dst_data_row_size));
    const uint32_t max_hvx             = (std::max)(1u, src0_nrows / min_rows_per_hvx);
    const uint32_t n_hvx               = (std::min)(htp_session_n_hvx(sess), max_hvx);

    float scale    = 1.0f;
    float max_bias = 0.0f;
    memcpy(&scale,    &op->op_params[0], sizeof(float));
    memcpy(&max_bias, &op->op_params[1], sizeof(float));

    kparams->scale    = scale;
    kparams->max_bias = max_bias;

    const uint32_t n_head      = src0->ne[2];
    const uint32_t n_head_log2 = 1u << (uint32_t) floor(log2(n_head));
    kparams->n_head      = n_head;
    kparams->n_head_log2 = n_head_log2;

    if (max_bias > 0.0f && n_head_log2 > 0) {
        kparams->m0 = powf(2.0f, -(max_bias) / n_head_log2);
        kparams->m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);
    } else {
        kparams->m0 = 1.0f;
        kparams->m1 = 1.0f;
    }

    kparams->use_src1 = (src1 != nullptr) ? 1 : 0;
    kparams->use_f16  = (src1 != nullptr && src1->type == GGML_TYPE_F16) ? 1 : 0;

    const uint32_t ne00 = src0->ne[0];
    const uint32_t ne10 = src1 ? src1->ne[0] : 1;

    struct htp_softmax_vtcm_layout layout;
    htp_softmax_vtcm_layout_build(&layout, ne00, ne10, kparams->use_src1 != 0, kparams->use_f16 != 0, n_hvx);
    if (layout.total_bytes > htp_session_vtcm_size(sess)) {
        return false;
    }

    kparams->n_hvx     = n_hvx;
    kparams->vtcm_size = (uint32_t) layout.total_bytes;

    if (!kparams->use_src1) {
        kparams->kernel_type = HTP_SOFTMAX_KERNEL_NOMASK;
    } else if (kparams->use_f16) {
        kparams->kernel_type = HTP_SOFTMAX_KERNEL_MASK_F16;
    } else {
        kparams->kernel_type = HTP_SOFTMAX_KERNEL_MASK_F32;
    }

    if (src0->ne[1] > 0) kparams->div_ne01 = init_fastdiv_values(src0->ne[1]);
    if (src0->ne[2] > 0) kparams->div_ne02 = init_fastdiv_values(src0->ne[2]);
    const uint32_t ne12 = src1 ? src1->ne[2] : 1;
    const uint32_t ne13 = src1 ? src1->ne[3] : 1;
    if (ne12 > 0) kparams->div_ne12 = init_fastdiv_values(ne12);
    if (ne13 > 0) kparams->div_ne13 = init_fastdiv_values(ne13);

    return true;
}

static bool htp_kparams_solve_rope(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_rope_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    const struct ggml_tensor * src2 = op->src[2];
    const struct ggml_tensor * dst  = op;

    // NOTE: our core has no `truncate` rope option; it always uses the
    // truncating behaviour, so there is nothing to reject here.

    if (!ggml_are_same_shape(src0, dst)) {
        return false;
    }
    if (src0->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_I32) {
        return false;
    }
    if (src0->ne[0] <= 0) {
        return false;
    }

    const uint32_t src0_nrows = src0->ne[1] * src0->ne[2] * src0->ne[3];
    if (src0_nrows == 0) {
        return false;
    }

    const int32_t * op_params = &op->op_params[0];
    const int n_dims = op_params[1];
    const int mode   = op_params[2];
    const int n_offs = op_params[15];

    if (n_dims < 0 || n_dims % 2 != 0) {
        return false;
    }
    if (n_offs < 0 || (n_offs % 32 != 0) || (n_offs + n_dims > src0->ne[0])) {
        return false;
    }

    float freq_base;
    memcpy(&freq_base, op_params + 5, sizeof(float));
    if (freq_base < 0.0f) {
        return false;
    }

    if (mode != GGML_ROPE_TYPE_NORMAL &&
        mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE &&
        mode != GGML_ROPE_TYPE_VISION &&
        mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    const bool is_mrope = (mode & GGML_ROPE_TYPE_MROPE) != 0;

    if (mode == GGML_ROPE_TYPE_VISION && (n_dims != (int) (src0->ne[0] / 2) || n_offs != 0)) {
        return false;
    }
    if (is_mrope) {
        const int32_t * sections = op_params + 11;
        if (sections[0] <= 0 && sections[1] <= 0 && sections[2] <= 0) {
            return false;
        }
    }

    const int64_t min_pos_len = (is_mrope || mode == GGML_ROPE_TYPE_VISION) ? src0->ne[2] * 4 : src0->ne[2];
    if (src1->ne[0] < min_pos_len || !ggml_is_contiguous(src1)) {
        return false;
    }

    if (src2) {
        if (src2->type != GGML_TYPE_F32 || !ggml_is_contiguous(src2) || src2->ne[0] < (n_dims / 2)) {
            return false;
        }
    }

    if (src0->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) ||
        src0->nb[1] < src0->ne[0] * sizeof(float) || dst->nb[1] < dst->ne[0] * sizeof(float)) {
        return false;
    }

    const uint32_t n_hvx          = (std::min)(htp_session_n_hvx(sess), src0_nrows);
    const uint32_t n_freq_factors = src2 ? (uint32_t) src2->ne[0] : 0;

    struct htp_rope_vtcm_layout layout;
    htp_rope_vtcm_layout_build(&layout, src0->ne[0], n_hvx, n_freq_factors);
    if (layout.total_bytes > htp_session_vtcm_size(sess)) {
        return false;
    }

    kparams->n_hvx        = n_hvx;
    kparams->vtcm_size    = (uint32_t) layout.total_bytes;
    kparams->div_ne2_ne1  = init_fastdiv_values(dst->ne[2] * dst->ne[1]);
    kparams->div_ne1      = init_fastdiv_values(dst->ne[1]);

    return true;
}

static bool htp_kparams_solve_sum_rows(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_sum_rows_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * dst  = op;

    if (src0->type != GGML_TYPE_F32) {
        return false;
    }
    if (op->op == GGML_OP_ARGMAX) {
        if (dst->type != GGML_TYPE_I32) {
            return false;
        }
    } else if (dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(dst)) {
        return false;
    }

    const uint32_t ne00             = src0->ne[0];
    const uint32_t src0_nrows       = src0->ne[1] * src0->ne[2] * src0->ne[3];
    const uint32_t max_hvx_sess     = htp_session_n_hvx(sess);

    if (op->op == GGML_OP_SUM) {
        const uint32_t total_elems = (uint32_t) ggml_nelements(src0);
        const uint32_t n_hvx       = (total_elems >= 1024) ? max_hvx_sess : 1;
        const uint32_t raw_chunk   = (total_elems + n_hvx - 1) / n_hvx;

        kparams->n_hvx         = n_hvx;
        kparams->elems_per_hvx = hex_round_up(raw_chunk, 32);
    } else if (op->op == GGML_OP_ARGMAX && src0_nrows <= 1) {
        const uint32_t n_hvx     = (ne00 >= 1024) ? max_hvx_sess : 1;
        const uint32_t raw_chunk = (ne00 + n_hvx - 1) / n_hvx;

        kparams->n_hvx         = n_hvx;
        kparams->elems_per_hvx = hex_round_up(raw_chunk, 32);
    } else {
        const uint32_t min_rpt     = (src0->nb[1] < 1024) ? 32 : 1;
        const uint32_t max_hvx     = (std::max)(1u, src0_nrows / min_rpt);

        kparams->n_hvx = (std::min)(max_hvx_sess, max_hvx);
    }

    return true;
}

bool htp_kparams_solve_unary_mul_glu(
    const struct ggml_hexagon_session * sess,
    uint32_t op,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst,
    struct htp_glu_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    if (!htp_op_is_glu((htp_op_code) op)) {
        return false;
    }
    if ((src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16) || dst->type != src0->type) {
        return false;
    }
    if ((op == HTP_OP_GLU_GEGLU_QUICK || op == HTP_OP_GLU_GEGLU_ERF) && src0->type != GGML_TYPE_F32) {
        return false;
    }

    const size_t elem_size = ggml_type_size(src0->type);
    const auto is_valid_src = [elem_size](const struct ggml_tensor * t) {
        return ggml_is_contiguous_1(t) && t->nb[0] == elem_size &&
               (t->ne[1] <= 1 || t->nb[1] >= (size_t) t->ne[0] * elem_size);
    };

    if (!is_valid_src(src0) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (src1 && (src1->type != src0->type || !ggml_are_same_shape(src0, src1) || !is_valid_src(src1))) {
        return false;
    }

    const size_t   dst_row_size        = dst->ne[0] * elem_size;
    const uint32_t src0_nrows          = src0->ne[1] * src0->ne[2] * src0->ne[3];
    const uint32_t min_rows_per_hvx    = (uint32_t) (std::max<size_t>(1, (128 + dst_row_size - 1) / dst_row_size));
    const uint32_t max_hvx             = (std::max)(1u, src0_nrows / min_rows_per_hvx);
    const uint32_t n_hvx               = (std::min)(htp_session_n_hvx(sess), max_hvx);
    const size_t   vtcm_size           = htp_session_vtcm_size(sess);

    const size_t   row_size_aligned    = hex_round_up(dst_row_size, 128);
    uint32_t       vtcm_row_per_hvx    = (uint32_t) (vtcm_size / (n_hvx * 3 * row_size_aligned));
    if (vtcm_row_per_hvx < 2) {
        return false;
    }

    const uint32_t src0_nrows_per_hvx = (src0_nrows + n_hvx - 1) / n_hvx;
    if (src0_nrows_per_hvx >= 2 && vtcm_row_per_hvx > src0_nrows_per_hvx) {
        uint32_t target_rpt = (src0_nrows_per_hvx >= 4) ? (src0_nrows_per_hvx / 2) & ~1u : 2;
        vtcm_row_per_hvx    = (std::max)(2u, (std::min)(vtcm_row_per_hvx, target_rpt));
    }

    struct htp_glu_vtcm_layout L;
    htp_glu_vtcm_layout_build(&L, dst_row_size, n_hvx, vtcm_row_per_hvx);

    kparams->n_hvx               = n_hvx;
    kparams->vtcm_row_per_hvx    = L.vtcm_row_per_hvx;
    kparams->vtcm_size           = (uint32_t) L.total_bytes;

    return true;
}

static bool htp_kparams_solve_glu(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_glu_kernel_params * kparams
) {
    return htp_kparams_solve_unary_mul_glu(sess, htp_op_remap(op), op->src[0], op->src[1], op, kparams);
}

static bool htp_kparams_solve_repeat(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_repeat_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * dst  = op;

    if ((src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16) || src0->type != dst->type) {
        return false;
    }
    if (!ggml_can_repeat(src0, dst) || ggml_is_transposed(src0) || ggml_is_transposed(dst)) {
        return false;
    }

    const uint32_t total_dst_rows      = dst->ne[1] * dst->ne[2] * dst->ne[3];
    const size_t   dst_row_size        = dst->ne[0] * ggml_type_size(dst->type);
    const uint32_t min_rows_per_hvx    = (uint32_t) (std::max<size_t>(1, (128 + dst_row_size - 1) / dst_row_size));
    const uint32_t max_hvx             = (std::max)(1u, total_dst_rows / min_rows_per_hvx);
    const uint32_t n_hvx               = (std::min)(htp_session_n_hvx(sess), max_hvx);

    kparams->n_hvx     = n_hvx;
    kparams->nr0       = dst->ne[0] / src0->ne[0];
    kparams->nr1       = dst->ne[1] / src0->ne[1];
    kparams->nr2       = dst->ne[2] / src0->ne[2];
    kparams->nr3       = dst->ne[3] / src0->ne[3];

    kparams->div_ne1  = init_fastdiv_values(dst->ne[1]);
    kparams->div_ne12 = init_fastdiv_values(dst->ne[1] * dst->ne[2]);
    kparams->div_ne01 = init_fastdiv_values(src0->ne[1]);
    kparams->div_ne02 = init_fastdiv_values(src0->ne[2]);
    kparams->div_ne03 = init_fastdiv_values(src0->ne[3]);

    return true;
}

static bool htp_kparams_solve_ssm_conv(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_ssm_conv_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    const struct ggml_tensor * dst  = op;

    if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 || dst->ne[3] != 1) {
        return false;
    }

    const int64_t d_conv_64  = src1->ne[0];
    const int64_t d_inner_64 = src0->ne[1];
    const int64_t n_t_64     = dst->ne[1];
    const int64_t n_s_64     = dst->ne[2];

    if (d_conv_64 <= 0 || d_conv_64 > 32 || d_inner_64 <= 0) {
        return false;
    }
    if (src0->ne[0] != d_conv_64 - 1 + n_t_64 || src0->ne[1] != d_inner_64 || src0->ne[2] != n_s_64) {
        return false;
    }
    if (src1->ne[0] != d_conv_64 || src1->ne[1] != d_inner_64) {
        return false;
    }
    if (dst->ne[0] != d_inner_64 || dst->ne[1] != n_t_64 || dst->ne[2] != n_s_64) {
        return false;
    }
    if (src0->nb[0] != sizeof(float) || src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) {
        return false;
    }
    if (src0->nb[1] != src0->ne[0] * sizeof(float) || src1->nb[1] != src1->ne[0] * sizeof(float)) {
        return false;
    }

    const uint32_t d_conv  = (uint32_t) d_conv_64;
    const uint32_t d_inner = (uint32_t) d_inner_64;
    const uint32_t n_t     = (uint32_t) n_t_64;
    const uint32_t n_s     = (uint32_t) n_s_64;
    const uint32_t ncs     = (uint32_t) src0->ne[0];

    const int32_t n_tree_nodes = ggml_get_op_params_i32(op, 0);
    const bool    tree_verify  = (n_tree_nodes > 0);
    int8_t tree_parent[8] = { -1, -1, -1, -1, -1, -1, -1, -1 };
    if (tree_verify) {
        if (n_tree_nodes != (int32_t) n_t || n_tree_nodes > 8 || n_s != 1) {
            return false;
        }
        const int32_t w0 = ggml_get_op_params_i32(op, 1);
        const int32_t w1 = ggml_get_op_params_i32(op, 2);
        memcpy(&tree_parent[0], &w0, sizeof(w0));
        memcpy(&tree_parent[4], &w1, sizeof(w1));
        if (tree_parent[0] != -1) {
            return false;
        }
        for (int32_t t = 1; t < n_tree_nodes; ++t) {
            if (tree_parent[t] < 0 || tree_parent[t] >= t) {
                return false;
            }
        }
    }

    const uint32_t n_hvx     = (std::min)(htp_session_n_hvx(sess), (d_inner + 31) / 32);
    const size_t   vtcm_size = htp_session_vtcm_size(sess);

    kparams->n_hvx     = n_hvx;
    kparams->d_conv    = d_conv;
    kparams->d_inner   = d_inner;
    kparams->n_t       = n_t;
    kparams->n_s       = n_s;
    kparams->flags     = tree_verify ? HTP_SSM_CONV_FLAG_TREE_VERIFY : 0u;
    memcpy(kparams->tree_parent, tree_parent, sizeof(kparams->tree_parent));

    const uint32_t raw_rpt         = (d_inner + n_hvx - 1) / n_hvx;
    const uint32_t d_inner_per_hvx = hex_round_up(raw_rpt, 32);

    if (n_t == 1) {
        kparams->d_inner_tile = d_inner_per_hvx;
    } else {
        const uint32_t src1_raw_bytes    = hex_round_up(d_inner_per_hvx * d_conv * sizeof(float), 128) + 128;
        const uint32_t src1_T_bytes      = hex_round_up(d_conv * d_inner_per_hvx * sizeof(float), 128);
        const uint32_t vtcm_src1_per_hvx = src1_raw_bytes + src1_T_bytes;

        const size_t   vtcm_budget     = (vtcm_size > 0 ? vtcm_size / n_hvx : (1024 * 1024));
        const uint32_t src0_block_T    = hex_round_up(ncs * 32 * sizeof(float), 128);
        const size_t   fixed_bytes     = vtcm_src1_per_hvx + src0_block_T;
        const size_t   avail_for_tiles = vtcm_budget > fixed_bytes ? vtcm_budget - fixed_bytes : (128 * 1024);

        uint32_t target_max_tile = hex_round_up((d_inner_per_hvx + 3) / 4, 32);
        target_max_tile          = (std::max)(target_max_tile, 32u);
        target_max_tile          = (std::min)(target_max_tile, 128u);

        const size_t raw_stride_bytes = ncs * sizeof(float) + sizeof(float);
        uint32_t d_inner_tile = (uint32_t) (avail_for_tiles / (2 * (raw_stride_bytes + n_t * sizeof(float))));
        d_inner_tile          = (d_inner_tile / 32) * 32;
        if (d_inner_tile == 0) {
            d_inner_tile = 32;
        }
        if (d_inner_tile > target_max_tile) {
            d_inner_tile = target_max_tile;
        }
        if (d_inner_tile > d_inner_per_hvx) {
            d_inner_tile = d_inner_per_hvx;
        }
        kparams->d_inner_tile = d_inner_tile;
    }

    struct htp_ssm_conv_vtcm_layout L;
    htp_ssm_conv_vtcm_layout_build(&L, d_inner_per_hvx, d_conv, n_t, kparams->d_inner_tile, n_hvx);

    kparams->vtcm_size        = (uint32_t) L.total_bytes;
    kparams->div_d_inner_tile = init_fastdiv_values(kparams->d_inner_tile);

    return L.total_bytes <= vtcm_size;
}

static bool htp_kparams_solve_sort(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_sort_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * dst  = op;
    const bool is_top_k             = (op->op == GGML_OP_TOP_K);

    if (src0->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_I32) {
        return false;
    }

    const uint32_t total_rows    = src0->ne[1] * src0->ne[2] * src0->ne[3];
    const uint32_t ne00          = src0->ne[0];
    const uint32_t k             = dst->ne[0];
    const uint32_t n_hvx_max     = htp_session_n_hvx(sess) > 0 ? htp_session_n_hvx(sess) : 4;
    const size_t   vtcm_budget   = htp_session_vtcm_size(sess) > 0 ? htp_session_vtcm_size(sess) : (8 * 1024 * 1024);

    int32_t order = GGML_SORT_ORDER_DESC;
    if (!is_top_k) {
        order = ((const int32_t *) op->op_params)[0];
    }

    struct htp_sort_vtcm_layout layout;
    if (!htp_sort_solve_layout(&layout, ne00, total_rows, k, n_hvx_max, vtcm_budget, is_top_k)) {
        return false;
    }
    if (layout.tiled_mode && (src0->nb[0] != sizeof(float) || dst->nb[0] != sizeof(int32_t))) {
        return false;
    }

    kparams->n_hvx         = layout.n_hvx;
    kparams->order         = (uint32_t) order;
    kparams->is_top_k      = is_top_k ? 1 : 0;
    kparams->chunk_elems   = layout.chunk_elems;
    kparams->n_chunks      = layout.n_chunks;
    kparams->vtcm_size     = (uint32_t) layout.total_bytes;
    kparams->merge_elems   = layout.merge_elems;
    kparams->n_slots       = layout.n_slots;
    kparams->div_ne01      = init_fastdiv_values((uint32_t) src0->ne[1]);
    kparams->div_ne01_ne02 = init_fastdiv_values((uint32_t) (src0->ne[1] * src0->ne[2]));
    kparams->tiled_mode    = layout.tiled_mode;

    return true;
}

static void htp_pool_interior_range(
    uint32_t src_x, uint32_t dst_x, uint32_t kernel_x, uint32_t stride_x, int32_t pad_x,
    uint32_t * ox_lo, uint32_t * ox_hi
) {
    const uint32_t lo_raw = ((uint32_t) pad_x + stride_x - 1) / stride_x;
    *ox_lo = (lo_raw < dst_x) ? lo_raw : dst_x;

    const int32_t numer_hi = (int32_t) src_x - (int32_t) kernel_x + pad_x;
    if (numer_hi < 0) {
        *ox_hi = 0;
    } else {
        const uint32_t hi_raw = (uint32_t) numer_hi / stride_x + 1;
        *ox_hi = (hi_raw < dst_x) ? hi_raw : dst_x;
    }
    if (*ox_hi < *ox_lo) {
        *ox_hi = *ox_lo;
    }
}

static bool htp_kparams_solve_pool_2d(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_pool_2d_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * dst  = op;
    const bool is_pool_1d           = (op->op == GGML_OP_POOL_1D);

    const int32_t * params = dst->op_params;
    if (params[0] != GGML_OP_POOL_AVG && params[0] != GGML_OP_POOL_MAX) {
        return false;
    }
    if (src0->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (ggml_nbytes(src0) > UINT32_MAX - 256 || ggml_nbytes(dst) > UINT32_MAX - 256) {
        return false;
    }

    const int32_t kernel_x = params[1];
    const int32_t kernel_y = is_pool_1d ? 1 : params[2];
    const int32_t stride_x = params[is_pool_1d ? 2 : 3];
    const int32_t stride_y = is_pool_1d ? 1 : params[4];
    const int32_t pad_x    = params[is_pool_1d ? 3 : 5];
    const int32_t pad_y    = is_pool_1d ? 0 : params[6];

    if (kernel_x <= 0 || kernel_y <= 0 || stride_x <= 0 || stride_y <= 0 ||
        pad_x < 0 || pad_y < 0) {
        return false;
    }

    const uint32_t src_x            = (uint32_t) src0->ne[0];
    const uint32_t src_y            = is_pool_1d ? 1 : (uint32_t) src0->ne[1];
    const uint32_t dst_x            = (uint32_t) dst->ne[0];
    const uint32_t dst_y            = is_pool_1d ? 1 : (uint32_t) dst->ne[1];
    const uint32_t dst_plane_bytes  = dst_x * dst_y * sizeof(float);
    const uint32_t planes           = (uint32_t) (is_pool_1d
        ? (uint64_t) src0->ne[1] * (uint64_t) src0->ne[2] * (uint64_t) src0->ne[3]
        : (uint64_t) src0->ne[2] * (uint64_t) src0->ne[3]);
    const uint32_t n_hvx            = (std::min)(htp_session_n_hvx(sess), planes > 0 ? planes : 1);
    const uint32_t planes_per_chunk = (dst_plane_bytes > 0) ? (HEX_L2_LINE_SIZE / hex_gcd_u32(dst_plane_bytes, HEX_L2_LINE_SIZE)) : 1;

    struct htp_pool_vtcm_layout layout;
    if (!htp_pool_solve_layout(&layout, src_x, src_y, dst_x, dst_y, n_hvx, htp_session_vtcm_size(sess))) {
        return false;
    }

    kparams->src_x            = src_x;
    kparams->src_y            = src_y;
    kparams->dst_x            = dst_x;
    kparams->dst_y            = dst_y;
    kparams->kernel_x         = (uint32_t) kernel_x;
    kparams->kernel_y         = (uint32_t) kernel_y;
    kparams->stride_x         = (uint32_t) stride_x;
    kparams->stride_y         = (uint32_t) stride_y;
    kparams->pad_x            = pad_x;
    kparams->pad_y            = pad_y;
    kparams->n_hvx            = n_hvx;
    kparams->planes           = planes;
    kparams->planes_per_chunk = planes_per_chunk;
    kparams->pool_op          = (uint32_t) params[0];

    const bool exact_tiling = (kparams->pad_x == 0 && kparams->pad_y == 0 &&
                               kparams->stride_x == kparams->kernel_x && kparams->stride_y == kparams->kernel_y);
    const bool fast_ok      = exact_tiling && (kparams->kernel_x == 1 || kparams->kernel_x == 2);
    const bool narrow_ok    = fast_ok && ((uint64_t) kparams->dst_x * kparams->kernel_x <= 32);
    const bool global_ok    = exact_tiling &&
                              kparams->kernel_x == kparams->src_x && kparams->kernel_y == kparams->src_y &&
                              kparams->dst_x == 1 && kparams->dst_y == 1;
    const bool block_ok     = exact_tiling &&
                              kparams->kernel_y == 1 && kparams->stride_y == 1 &&
                              kparams->kernel_x >= 32;

    if (global_ok) {
        kparams->kernel_type = HTP_POOL_KERNEL_GLOBAL;
    } else if (block_ok) {
        kparams->kernel_type = HTP_POOL_KERNEL_BLOCK;
    } else if (narrow_ok) {
        kparams->kernel_type = HTP_POOL_KERNEL_HVX_NARROW;
    } else if (fast_ok) {
        kparams->kernel_type = HTP_POOL_KERNEL_HVX;
    } else {
        kparams->kernel_type = HTP_POOL_KERNEL_GENERAL;
    }

    kparams->avg_divide_count = (is_pool_1d && kparams->pool_op == GGML_OP_POOL_AVG) ? 1 : 0;
    htp_pool_interior_range(kparams->src_x, kparams->dst_x, kparams->kernel_x,
                            kparams->stride_x, kparams->pad_x,
                            &kparams->ox_lo, &kparams->ox_hi);
    kparams->inv_kernel_area = 1.0f / (float) (kparams->kernel_x * kparams->kernel_y);

    return true;
}

bool htp_kparams_solve_upscale(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * dst,
    struct htp_upscale_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    if (src0->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }

    const uint32_t src_x = (uint32_t) src0->ne[0];
    const uint32_t src_y = (uint32_t) src0->ne[1];
    const uint32_t src_z = (uint32_t) src0->ne[2];
    const uint32_t src_w = (uint32_t) src0->ne[3];

    const uint32_t dst_x = (uint32_t) dst->ne[0];
    const uint32_t dst_y = (uint32_t) dst->ne[1];
    const uint32_t dst_z = (uint32_t) dst->ne[2];
    const uint32_t dst_w = (uint32_t) dst->ne[3];

    if (src_x == 0 || src_y == 0 || src_z == 0 || src_w == 0 ||
        dst_x == 0 || dst_y == 0 || dst_z == 0 || dst_w == 0) {
        return false;
    }

    const bool is_src_contig_row = (src0->nb[0] == sizeof(float));
    const bool is_src_strided_2d = (src0->nb[0] > sizeof(float)) &&
                                   (src0->nb[0] % sizeof(float) == 0) &&
                                   (src0->nb[1] == (size_t) src_x * src0->nb[0]) &&
                                   ((size_t) src_x * src_y <= 0xFFFFu);

    if ((!is_src_contig_row && !is_src_strided_2d) || dst->nb[0] != sizeof(float)) {
        return false;
    }

    const int32_t mode_flags = dst->op_params[0];
    const uint32_t mode_raw  = (uint32_t) (mode_flags & 0xFF);
    if (mode_raw >= GGML_SCALE_MODE_COUNT) {
        return false;
    }

    const bool align_corners = (mode_flags & GGML_SCALE_FLAG_ALIGN_CORNERS) != 0;
    const bool antialias     = (mode_flags & GGML_SCALE_FLAG_ANTIALIAS) != 0;

    float sf0 = (float) dst_x / (float) src_x;
    float sf1 = (float) dst_y / (float) src_y;
    float sf2 = (float) dst_z / (float) src_z;
    float sf3 = (float) dst_w / (float) src_w;
    float pixel_offset = 0.5f;

    if (align_corners) {
        pixel_offset = 0.0f;
        sf0 = (dst_x > 1 && src_x > 1) ? (float) (dst_x - 1) / (float) (src_x - 1) : sf0;
        sf1 = (dst_y > 1 && src_y > 1) ? (float) (dst_y - 1) / (float) (src_y - 1) : sf1;
    }

    const float inv_sf0 = 1.0f / sf0;
    const float inv_sf1 = 1.0f / sf1;
    const float inv_sf2 = 1.0f / sf2;
    const float inv_sf3 = 1.0f / sf3;

    const float filter_radius0 = antialias ? (std::max)(1.0f, inv_sf0) : 0.0f;
    const float filter_radius1 = antialias ? (std::max)(1.0f, inv_sf1) : 0.0f;
    const float invscale0      = antialias ? (1.0f / filter_radius0) : 0.0f;
    const float invscale1      = antialias ? (1.0f / filter_radius1) : 0.0f;

    const uint32_t total_slices = dst_z * dst_w;
    uint32_t       n_hvx        = htp_session_n_hvx(sess);

    struct htp_upscale_vtcm_layout layout;
    uint32_t dst_nrows_per_chunk = 0;
    while (n_hvx > 0) {
        if (htp_upscale_solve_layout(&layout, src_x, src_y, dst_x, dst_y, inv_sf1, filter_radius1, n_hvx,
                                     htp_session_vtcm_size(sess), &dst_nrows_per_chunk)) {
            break;
        }
        n_hvx--;
    }
    if (n_hvx == 0) {
        return false;
    }

    size_t lut_x_size = 0;
    size_t elem_y_sz  = sizeof(uint32_t);
    if (mode_raw == HTP_UPSCALE_MODE_BICUBIC) {
        lut_x_size = hex_round_up(dst_x * sizeof(struct upscale_bicubic_x), 128);
        elem_y_sz  = sizeof(struct upscale_bicubic_y);
    } else if (antialias) {
        lut_x_size = hex_round_up(dst_x * sizeof(struct upscale_antialias_x), 128);
        elem_y_sz  = sizeof(struct upscale_antialias_y);
    } else if (mode_raw == HTP_UPSCALE_MODE_BILINEAR) {
        const uint32_t n_chunks = (dst_x + 31) / 32;
        lut_x_size = hex_round_up(n_chunks * sizeof(struct upscale_bilinear_x_chunk), 128);
        elem_y_sz  = sizeof(struct upscale_bilinear_y);
    } else {
        lut_x_size = hex_round_up(dst_x * sizeof(uint32_t), 128);
    }
    const size_t total_lut_size = lut_x_size + hex_round_up(dst_y * elem_y_sz, 128);
    if (total_lut_size > HTP_DDR_SPAD_SIZE) {
        return false;
    }

    const uint32_t chunks_per_slice = (dst_y + dst_nrows_per_chunk - 1) / dst_nrows_per_chunk;
    const uint32_t total_chunks     = total_slices * chunks_per_slice;

    n_hvx = (std::min)(n_hvx, total_chunks > 0 ? total_chunks : 1);
    htp_upscale_vtcm_layout_build(&layout, src_x, src_y, dst_x, dst_y, dst_nrows_per_chunk, inv_sf1, filter_radius1, n_hvx);

    const uint32_t slice_dst_bytes = dst_x * dst_y * sizeof(float);
    const uint32_t chunk_dst_bytes = dst_x * dst_nrows_per_chunk * sizeof(float);
    const bool     dst_contig      = (dst->nb[1] == (size_t) dst_x * sizeof(float)) &&
                                     (dst_z <= 1 || dst->nb[2] == (size_t) dst_y * dst->nb[1]) &&
                                     (dst_w <= 1 || dst->nb[3] == (size_t) dst_z * dst->nb[2]);

    uint32_t chunks_per_group = 0;
    if (dst_contig) {
        const uint32_t slices_per_group = (slice_dst_bytes > 0)
            ? (HEX_L2_LINE_SIZE / hex_gcd_u32(slice_dst_bytes, HEX_L2_LINE_SIZE))
            : 1;
        if (slices_per_group == 1 && (chunk_dst_bytes % HEX_L2_LINE_SIZE == 0)) {
            chunks_per_group = 1;
        } else {
            chunks_per_group = slices_per_group * chunks_per_slice;
        }
    }

    uint8_t kernel_type = HTP_UPSCALE_KERNEL_BILINEAR;
    if (mode_raw == HTP_UPSCALE_MODE_NEAREST) {
        if (dst_x == 2 * src_x && dst_y == 2 * src_y && !align_corners) {
            kernel_type = HTP_UPSCALE_KERNEL_NEAREST_2X;
        } else if (dst_x == 4 * src_x && dst_y == 4 * src_y && !align_corners) {
            kernel_type = HTP_UPSCALE_KERNEL_NEAREST_4X;
        } else {
            kernel_type = HTP_UPSCALE_KERNEL_NEAREST;
        }
    } else if (mode_raw == HTP_UPSCALE_MODE_BICUBIC) {
        kernel_type = HTP_UPSCALE_KERNEL_BICUBIC;
    } else if (antialias) {
        kernel_type = HTP_UPSCALE_KERNEL_BILINEAR_AA;
    } else if (dst_x == 2 * src_x && dst_y == 2 * src_y && !align_corners && (src_x % 32 == 0)) {
        kernel_type = HTP_UPSCALE_KERNEL_BILINEAR_2X;
    } else {
        kernel_type = HTP_UPSCALE_KERNEL_BILINEAR;
    }

    kparams->kernel_type          = kernel_type;
    kparams->mode                 = (uint8_t) mode_raw;
    kparams->align_corners        = align_corners ? 1 : 0;
    kparams->antialias            = antialias ? 1 : 0;

    kparams->inv_sf0              = inv_sf0;
    kparams->inv_sf1              = inv_sf1;
    kparams->inv_sf2              = inv_sf2;
    kparams->inv_sf3              = inv_sf3;
    kparams->pixel_offset         = pixel_offset;

    kparams->filter_radius0       = filter_radius0;
    kparams->filter_radius1       = filter_radius1;
    kparams->invscale0            = invscale0;
    kparams->invscale1            = invscale1;

    kparams->n_hvx                = n_hvx;
    kparams->chunks_per_group     = chunks_per_group;

    kparams->dst_nrows_per_chunk  = dst_nrows_per_chunk;
    kparams->chunks_per_slice     = chunks_per_slice;
    kparams->total_chunks         = total_chunks;
    kparams->vtcm_size            = (uint32_t) layout.total_bytes;

    kparams->div_chunks_per_slice = init_fastdiv_values(chunks_per_slice > 0 ? chunks_per_slice : 1);
    kparams->div_dst_z            = init_fastdiv_values(dst_z > 0 ? dst_z : 1);

    return true;
}

static bool htp_kparams_solve_concat(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_concat_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));
    kparams->kernel_type = HTP_CONCAT_KERNEL_UNSUPPORTED;

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    const struct ggml_tensor * dst  = op;

    if (!src0 || !src1 || !dst) {
        return false;
    }

    int dim = ((const int32_t *) op->op_params)[0];
    if (dim < 0 || dim >= GGML_MAX_DIMS) {
        return false;
    }
    kparams->dim = dim;

    if (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_F16 && dst->type != GGML_TYPE_I32 &&
        !(dst->type == GGML_TYPE_Q8_0 && dim >= 1 && (dst->ne[0] % 32) == 0)) {
        return false;
    }
    if (src0->type != dst->type || src1->type != dst->type) {
        return false;
    }

    const uint32_t type_size  = ggml_type_size(dst->type);
    const uint32_t n_hvx      = htp_session_n_hvx(sess);
    const uint32_t mdev_count = htp_session_mdev_count(sess);
    const size_t   vtcm_size  = htp_session_vtcm_size(sess);

    for (int d = 0; d < GGML_MAX_DIMS; d++) {
        const int64_t ne_d = (d == dim) ? src0->ne[d] + src1->ne[d] : src0->ne[d];
        if (dst->ne[d] != ne_d || (d != dim && src1->ne[d] != dst->ne[d])) {
            return false;
        }
    }

    const uint32_t max_gather_ne0 = 128 / type_size;
    const uint32_t total_rows     = (uint32_t) (dst->ne[1] * dst->ne[2] * dst->ne[3]);
    const bool     b_dense        = (src1->nb[0] == type_size);
    const bool     gather_strides_ok =
        src0->nb[1] >= (size_t) src0->ne[0] * type_size &&
        (b_dense ? src1->nb[1] >= (size_t) src1->ne[0] * type_size
                 : src1->nb[0] >= (size_t) src1->ne[1] * type_size);

    if (dim == 0 &&
        (dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_F16) &&
        dst->ne[0] <= max_gather_ne0 &&
        dst->nb[0] == type_size && dst->nb[1] == (size_t) dst->ne[0] * type_size &&
        src0->nb[0] == type_size &&
        (src1->nb[0] == type_size || src1->nb[1] == type_size) &&
        gather_strides_ok &&
        htp_gather_rows_tensor_outer_contiguous(dst) &&
        htp_gather_rows_tensor_outer_contiguous(src0) &&
        htp_gather_rows_tensor_outer_contiguous(src1)) {

        if (htp_gather_rows_solve_layout(&kparams->u.gather,
                                         (uint32_t) src0->ne[0], (uint32_t) src0->nb[1],
                                         (uint32_t) src1->ne[0], (uint32_t) src1->nb[1], b_dense,
                                         type_size, total_rows,
                                         n_hvx, mdev_count, vtcm_size)) {
            kparams->kernel_type = HTP_CONCAT_KERNEL_GATHER_ROWS;
            kparams->n_hvx       = (uint8_t) n_hvx;
            kparams->vtcm_size   = kparams->u.gather.slice * n_hvx;
            return true;
        }
    }

    const bool dma_strides_ok = (src0->nb[0] == type_size && src1->nb[0] == type_size && dst->nb[0] == type_size);
    if (dma_strides_ok) {
        kparams->kernel_type = HTP_CONCAT_KERNEL_REGULAR;
        kparams->n_hvx       = 1;
        return true;
    }

    const bool is_src1_transposed = (src1->nb[0] > src1->nb[1]);
    const bool is_src0_transposed = (src0->nb[0] > src0->nb[1]);
    const bool transposed_rows_ok = (src0->nb[0] == type_size && src1->nb[1] == type_size && dst->nb[0] == type_size);

    if (dim == 0 && is_src1_transposed && !is_src0_transposed && transposed_rows_ok &&
        (dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_F16)) {

        const uint32_t nth = n_hvx > 0 ? n_hvx : 8;
        struct htp_concat_transposed_vtcm_layout layout;
        htp_concat_transposed_vtcm_layout_build(&layout, (uint32_t) src0->ne[0], (uint32_t) src1->ne[0], type_size, nth);

        if (vtcm_size > 0 && layout.total_bytes > vtcm_size) {
            return false;
        }

        kparams->kernel_type          = HTP_CONCAT_KERNEL_TRANSPOSED;
        kparams->n_hvx                = nth;
        kparams->vtcm_size            = layout.total_bytes;
        kparams->u.transposed.div_ne2 = init_fastdiv_values((uint32_t) dst->ne[2]);
        return true;
    }

    return false;
}

// Permuted copy with strided dim 0 (e.g. channel-first <-> channel-last)
static bool htp_kparams_solve_cpy_transpose(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * dst,
    uint32_t type_size,
    struct htp_copy_kernel_params * kparams) {

    // View contiguous dst with src shape to support CPY with reshape
    const bool dst_cont = ggml_is_contiguous(dst);
    if (!dst_cont && !ggml_are_same_shape(src0, dst)) {
        return false;
    }

    // Drop size-1 dims and merge dims adjacent in both tensors
    size_t ne[GGML_MAX_DIMS];
    size_t nbs[GGML_MAX_DIMS];
    size_t nbd[GGML_MAX_DIMS];
    size_t dst_stride = type_size;
    int    n          = 0;
    for (int d = 0; d < GGML_MAX_DIMS; d++) {
        const size_t sd = dst_cont ? dst_stride : dst->nb[d];
        dst_stride *= (size_t) src0->ne[d];
        if (src0->ne[d] == 1) {
            continue;
        }
        if (n > 0 && src0->nb[d] == nbs[n - 1] * ne[n - 1] && sd == nbd[n - 1] * ne[n - 1]) {
            ne[n - 1] *= (size_t) src0->ne[d];
            continue;
        }
        ne[n]  = (size_t) src0->ne[d];
        nbs[n] = src0->nb[d];
        nbd[n] = sd;
        n++;
    }

    // Fold leading dense dim into element block
    size_t es = type_size;
    for (int i = 0; i < n; i++) {
        if (nbs[i] == type_size && nbd[i] == type_size) {
            es *= ne[i];
            for (int j = i; j + 1 < n; j++) {
                ne[j]  = ne[j + 1];
                nbs[j] = nbs[j + 1];
                nbd[j] = nbd[j + 1];
            }
            n--;
            break;
        }
    }
    if (es > 128 || (es & (es - 1)) != 0) {
        return false;
    }

    // Transpose axes: dim a dense in dst, dim k dense in src
    int a = -1;
    int k = -1;
    for (int i = 0; i < n; i++) {
        if (a < 0 && nbd[i] == es) {
            a = i;
        }
        if (k < 0 && nbs[i] == es) {
            k = i;
        }
    }
    if (a < 0 || k < 0 || a == k) {
        return false;
    }

    struct htp_copy_transpose_params tp = {};
    tp.elem_size = (uint8_t) es;
    tp.ne[0]     = (uint32_t) ne[a];
    tp.ne[1]     = (uint32_t) ne[k];
    tp.ne[2]     = 1;
    tp.src_nb[0] = (uint32_t) nbs[a];
    tp.dst_nb[0] = (uint32_t) nbd[k];
    tp.packed    = nbd[k] == ne[a] * es && ne[a] * es < 128 && 128 % (ne[a] * es) == 0;

    size_t ne3 = 1;
    int    m   = 0;
    for (int i = 0; i < n; i++) {
        if (i == a || i == k) {
            continue;
        }
        if (m == 0) {
            tp.ne[2] = (uint32_t) ne[i];
        } else {
            ne3 = ne[i];
        }
        tp.src_nb[1 + m] = (uint32_t) nbs[i];
        tp.dst_nb[1 + m] = (uint32_t) nbd[i];
        m++;
    }

    const uint32_t n_hvx     = htp_session_n_hvx(sess);
    const size_t   vtcm_size = htp_session_vtcm_size(sess);
    uint64_t       vtcm      = 0;
    for (uint32_t blk_bytes = HTP_COPY_TRANSPOSE_BLK_BYTES; ; blk_bytes /= 2) {
        if (!htp_copy_transpose_layout_build(&tp, blk_bytes)) {
            return false;
        }
        vtcm = (uint64_t) n_hvx * 2 * (tp.in_buf_size + tp.out_buf_size);
        if (vtcm <= vtcm_size) {
            break;
        }
    }

    const uint64_t total_tiles = (uint64_t) tp.n0b * tp.nkb * tp.ne[2] * ne3;
    if (total_tiles > UINT32_MAX) {
        return false;
    }
    tp.total_tiles = (uint32_t) total_tiles;
    tp.div_nkb     = init_fastdiv_values(tp.nkb);
    tp.div_n0b     = init_fastdiv_values(tp.n0b);
    tp.div_ne2     = init_fastdiv_values(tp.ne[2]);

    kparams->kernel_type = HTP_COPY_KERNEL_TRANSPOSE;
    kparams->n_hvx       = (uint8_t) n_hvx;
    kparams->vtcm_size   = (uint32_t) vtcm;
    kparams->u.transpose = tp;
    return true;
}

static bool htp_kparams_solve_cpy(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_copy_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));
    kparams->kernel_type = HTP_COPY_KERNEL_UNSUPPORTED;

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * dst  = op;

    if (!src0 || !dst) {
        return false;
    }

    if (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_I32) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_F16 && dst->type != GGML_TYPE_I32 &&
        !(src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_Q8_0 && src0->ne[0] > 0 && (src0->ne[0] % 32) == 0)) {
        return false;
    }

    const int64_t nelem_src = ggml_nelements(src0);
    const int64_t nelem_dst = ggml_nelements(dst);
    if (nelem_src != nelem_dst || nelem_src < 0) {
        return false;
    }

    const uint32_t src_type_size = ggml_type_size(src0->type);
    const uint32_t dst_type_size = ggml_type_size(dst->type);

    kparams->src0_type_size = (uint8_t) src_type_size;
    kparams->dst_type_size  = (uint8_t) dst_type_size;
    kparams->total_elems    = (uint32_t) nelem_src;

    if (nelem_src == 0) {
        kparams->kernel_type = HTP_COPY_KERNEL_1D_CONTIG;
        return true;
    }

    if (nelem_src == 1) {
        if (src0->type == dst->type) {
            kparams->kernel_type = HTP_COPY_KERNEL_SCALAR;
            return true;
        }
        if ((src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_I32) ||
            (src0->type == GGML_TYPE_I32 && dst->type == GGML_TYPE_F32) ||
            (src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F16) ||
            (src0->type == GGML_TYPE_F16 && dst->type == GGML_TYPE_F32)) {
            kparams->kernel_type = HTP_COPY_KERNEL_SCALAR;
            return true;
        }
        return false;
    }

    const bool sametype = (src0->type == dst->type);
    const bool same_extents = ggml_are_same_shape(src0, dst);

    const size_t src_row_bytes = ggml_row_size(src0->type, src0->ne[0]);
    const size_t dst_row_bytes = ggml_row_size(dst->type,  dst->ne[0]);
    const bool transposed = (src0->nb[0] > src0->nb[1])    || (dst->nb[0] > dst->nb[1]) ||
                            (src0->nb[0] != src_type_size) || (dst->nb[0] != dst_type_size) ||
                            (src0->nb[1] < src_row_bytes)  || (dst->nb[1] < dst_row_bytes);
    const bool sameshape  = same_extents && !transposed;

    const bool src_is_contiguous = ggml_is_contiguous(src0);
    const bool dst_is_contiguous = ggml_is_contiguous(dst);

    const uint32_t n_hvx      = htp_session_n_hvx(sess);
    const uint32_t mdev_count = htp_session_mdev_count(sess);
    const size_t   vtcm_size  = htp_session_vtcm_size(sess);

    if (sametype) {
        if (src_is_contiguous && dst_is_contiguous) {
            kparams->kernel_type = HTP_COPY_KERNEL_1D_CONTIG;
            return true;
        }

        const uint32_t max_gather_ne0 = 128 / src_type_size;
        const uint32_t total_rows     = (uint32_t) (src0->ne[1] * src0->ne[2] * src0->ne[3]);
        if ((src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) &&
            dst_is_contiguous && !src_is_contiguous &&
            src0->nb[0] == src_type_size && src0->ne[0] <= max_gather_ne0 &&
            src0->nb[1] >= (size_t) src0->ne[0] * src_type_size &&
            total_rows > 1 &&
            htp_gather_rows_tensor_outer_contiguous(src0)) {

            if (htp_gather_rows_solve_layout(&kparams->u.gather,
                                             (uint32_t) src0->ne[0], (uint32_t) src0->nb[1],
                                             0, 0, false,
                                             src_type_size, total_rows,
                                             n_hvx, mdev_count, vtcm_size)) {
                kparams->kernel_type = HTP_COPY_KERNEL_GATHER_ROWS;
                kparams->n_hvx       = (uint8_t) n_hvx;
                kparams->vtcm_size   = kparams->u.gather.slice * n_hvx;
                return true;
            }
        }

        if (htp_kparams_solve_cpy_transpose(sess, src0, dst, src_type_size, kparams)) {
            return true;
        }

        if (sameshape) {
            kparams->kernel_type = HTP_COPY_KERNEL_SAMESHAPE_SAMETYPE;
            kparams->total_rows  = (uint32_t) (src0->ne[1] * src0->ne[2] * src0->ne[3]);
            return true;
        }

        kparams->kernel_type = HTP_COPY_KERNEL_RESHAPE;
        kparams->n_hvx       = n_hvx > 0 ? (uint8_t) n_hvx : 4;
        kparams->u.reshape.div_ne0            = init_fastdiv_values((uint32_t) dst->ne[0]);
        kparams->u.reshape.div_ne1_ne0        = init_fastdiv_values((uint32_t) (dst->ne[1] * dst->ne[0]));
        kparams->u.reshape.div_ne2_ne1_ne0    = init_fastdiv_values((uint32_t) (dst->ne[2] * dst->ne[1] * dst->ne[0]));
        kparams->u.reshape.div_ne00           = init_fastdiv_values((uint32_t) src0->ne[0]);
        kparams->u.reshape.div_ne01_ne00      = init_fastdiv_values((uint32_t) (src0->ne[1] * src0->ne[0]));
        kparams->u.reshape.div_ne02_ne01_ne00 = init_fastdiv_values((uint32_t) (src0->ne[2] * src0->ne[1] * src0->ne[0]));
        return true;
    }

    if (!sameshape) {
        return false;
    }

    const bool valid_conversion = (src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F16) ||
                                  (src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_Q8_0 && (src0->ne[0] % 32) == 0) ||
                                  (src0->type == GGML_TYPE_F16 && dst->type == GGML_TYPE_F32) ||
                                  (src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_I32) ||
                                  (src0->type == GGML_TYPE_I32 && dst->type == GGML_TYPE_F32);
    if (!valid_conversion) {
        return false;
    }

    uint32_t nth = n_hvx > 0 ? n_hvx : 4;
    struct htp_copy_convert_vtcm_layout layout;
    htp_copy_convert_solve_layout(&layout, (uint32_t) src0->ne[0], (uint32_t) src0->ne[1], src_type_size, dst_type_size, nth);

    while (nth > 1 && vtcm_size > 0 && layout.total_bytes > vtcm_size) {
        --nth;
        htp_copy_convert_solve_layout(&layout, (uint32_t) src0->ne[0], (uint32_t) src0->ne[1], src_type_size, dst_type_size, nth);
    }

    if (vtcm_size > 0 && layout.total_bytes > vtcm_size) {
        return false;
    }

    kparams->kernel_type             = HTP_COPY_KERNEL_SAMESHAPE_CONVERT;
    kparams->total_rows              = (uint32_t) (src0->ne[1] * src0->ne[2] * src0->ne[3]);
    kparams->n_hvx                   = (uint8_t) nth;
    kparams->vtcm_size               = (uint32_t) layout.total_bytes;
    kparams->u.convert.blk_rows      = layout.blk_rows;
    kparams->u.convert.div_ne01      = init_fastdiv_values((uint32_t) src0->ne[1]);
    kparams->u.convert.div_ne02_ne01 = init_fastdiv_values((uint32_t) (src0->ne[2] * src0->ne[1]));

    return true;
}

static bool im2col_3d_calc_output_size(
    uint32_t input, uint32_t kernel, int32_t stride, int32_t padding, int32_t dilation, uint32_t * output
) {
    if (stride <= 0 || padding < 0 || dilation <= 0 || kernel == 0) {
        return false;
    }

    const int64_t numerator = (int64_t) input + 2LL * padding - (int64_t) dilation * (kernel - 1) - 1;
    if (numerator < 0) {
        return false;
    }

    const uint64_t size = (uint64_t) (numerator / stride) + 1;
    if (size == 0 || size > UINT32_MAX) {
        return false;
    }

    *output = (uint32_t) size;
    return true;
}

static bool htp_kparams_solve_im2col(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_im2col_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));
    kparams->kernel_type = HTP_IM2COL_KERNEL_UNSUPPORTED;

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    const struct ggml_tensor * dst  = op;

    if (!src0 || !src1 || !dst) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || (dst->type != GGML_TYPE_F16 && dst->type != GGML_TYPE_F32)) {
        return false;
    }
    if (src1->nb[0] != sizeof(float) || !ggml_is_contiguous(dst)) {
        return false;
    }

    const int32_t * op_params = (const int32_t *) op->op_params;
    const int32_t s0 = op_params[0];
    const int32_t s1 = op_params[1];
    const int32_t p0 = op_params[2];
    const int32_t p1 = op_params[3];
    const int32_t d0 = op_params[4];
    const int32_t d1 = op_params[5];
    const bool is_2D = (op_params[6] == 1);

    if (s0 <= 0 || d0 <= 0 || p0 < 0) {
        return false;
    }
    if (is_2D && (s1 <= 0 || d1 <= 0 || p1 < 0)) {
        return false;
    }

    const uint32_t N  = is_2D ? (uint32_t) src1->ne[3] : (uint32_t) src1->ne[2];
    const uint32_t IC = is_2D ? (uint32_t) src1->ne[2] : (uint32_t) src1->ne[1];
    const uint32_t IH = is_2D ? (uint32_t) src1->ne[1] : 1;
    const uint32_t IW = (uint32_t) src1->ne[0];
    const uint32_t KH = is_2D ? (uint32_t) src0->ne[1] : 1;
    const uint32_t KW = (uint32_t) src0->ne[0];
    const uint32_t OH = is_2D ? (uint32_t) dst->ne[2] : 1;
    const uint32_t OW = (uint32_t) dst->ne[1];

    if (KW == 0 || KH == 0 || IW == 0 || IH == 0 || IC == 0 || OW == 0 || OH == 0 || N == 0) {
        return false;
    }

    const uint64_t patch_stride_64 = (uint64_t) IC * KH * KW;
    const uint64_t total_rows_64   = (uint64_t) N * OH;
    if (patch_stride_64 > UINT32_MAX || total_rows_64 > UINT32_MAX) {
        return false;
    }
    const uint32_t patch_stride = (uint32_t) patch_stride_64;
    const uint32_t total_rows   = (uint32_t) total_rows_64;

    if (dst->ne[0] != patch_stride || dst->ne[1] != OW || (is_2D && dst->ne[2] != OH)) {
        return false;
    }

    const uint32_t dst_elem = (dst->type == GGML_TYPE_F16) ? sizeof(ggml_fp16_t) : sizeof(float);

    bool is_patchembed = ggml_is_contiguous(src1) && (s0 == (int32_t) KW && p0 == 0 && d0 == 1);
    if (is_2D) {
        is_patchembed = is_patchembed && (s1 == (int32_t) KH && p1 == 0 && d1 == 1);
    }

    const uint32_t max_hvx        = (sess && htp_session_n_hvx(sess) > 0) ? htp_session_n_hvx(sess) : 8;
    const uint32_t n_hvx          = (total_rows < max_hvx) ? total_rows : max_hvx;
    const uint32_t vtcm_size      = (sess && htp_session_vtcm_size(sess) > 0) ? (uint32_t) htp_session_vtcm_size(sess) : 0;
    const uint32_t row_size       = (uint32_t) dst->nb[2];
    const uint32_t rows_per_chunk = (row_size > 0) ? (HEX_L2_LINE_SIZE / hex_gcd_u32(row_size, HEX_L2_LINE_SIZE)) : 1;

    if (is_patchembed) {
        const uint64_t src_row_bytes_raw = (uint64_t) IC * KH * IW * sizeof(float);
        const uint64_t dst_row_bytes_raw = (uint64_t) OW * patch_stride * dst_elem;
        if (src_row_bytes_raw <= UINT32_MAX && dst_row_bytes_raw <= UINT32_MAX) {
            const uint32_t src_row_bytes = hex_round_up((uint32_t) src_row_bytes_raw, 256);
            const uint32_t dst_row_bytes = hex_round_up((uint32_t) dst_row_bytes_raw, 256);

            struct htp_im2col_vtcm_layout layout;
            htp_im2col_vtcm_layout_build(&layout, src_row_bytes, dst_row_bytes, n_hvx,
                                         htp_im2col_scratch_bytes(HTP_IM2COL_KERNEL_PATCHEMBED_DMA, KH, patch_stride));

            if (vtcm_size == 0 || layout.total_bytes <= vtcm_size) {
                kparams->kernel_type          = HTP_IM2COL_KERNEL_PATCHEMBED_DMA;
                kparams->n_hvx                = (uint8_t) n_hvx;
                kparams->vtcm_size            = (uint32_t) layout.total_bytes;
                kparams->src_row_bytes        = src_row_bytes;
                kparams->dst_row_bytes        = dst_row_bytes;
                kparams->owb                  = OW;
                kparams->wb                   = IW;
                kparams->nbpr                 = 1;
                kparams->N                    = N;
                kparams->IC                   = IC;
                kparams->ID                   = 1;
                kparams->IH                   = IH;
                kparams->IW                   = IW;
                kparams->KD                   = 1;
                kparams->KH                   = KH;
                kparams->KW                   = KW;
                kparams->OD                   = 1;
                kparams->OH                   = OH;
                kparams->OW                   = OW;
                kparams->patch_stride         = patch_stride;
                kparams->total_rows           = total_rows;
                kparams->rows_per_chunk       = rows_per_chunk;
                kparams->div_OH               = init_fastdiv_values(OH);
                kparams->div_OD               = init_fastdiv_values(1);
                return true;
            }
        }
    }

    for (uint32_t owb = (OW < 256 ? OW : 256); owb >= 1; owb--) {
        const uint64_t Wb = (uint64_t) (owb - 1) * s0 + (uint64_t) (KW - 1) * d0 + 1;
        if (Wb > UINT32_MAX) {
            if (owb == 1) break;
            continue;
        }

        const uint64_t src_row_bytes_raw = (uint64_t) IC * KH * Wb * sizeof(float);
        const uint64_t dst_row_bytes_raw = (uint64_t) owb * patch_stride * dst_elem;
        if (src_row_bytes_raw > UINT32_MAX || dst_row_bytes_raw > UINT32_MAX) {
            if (owb == 1) break;
            continue;
        }

        const uint32_t src_row_bytes = hex_round_up((uint32_t) src_row_bytes_raw, 256);
        const uint32_t dst_row_bytes = hex_round_up((uint32_t) dst_row_bytes_raw, 256);

        // threads work on output-col blocks, so a single output row (1D) can use them all
        const uint32_t nbpr        = (OW + owb - 1) / owb;
        const uint64_t nblocks     = (uint64_t) total_rows * nbpr;
        const uint32_t blk_threads = (uint32_t) (nblocks < max_hvx ? nblocks : max_hvx);

        struct htp_im2col_vtcm_layout layout;
        htp_im2col_vtcm_layout_build(&layout, src_row_bytes, dst_row_bytes, blk_threads,
                                     htp_im2col_scratch_bytes(HTP_IM2COL_KERNEL_BLOCKED_DMA, KH, patch_stride));

        if (vtcm_size == 0 || layout.total_bytes <= vtcm_size) {
            kparams->kernel_type          = HTP_IM2COL_KERNEL_BLOCKED_DMA;
            kparams->n_hvx                = (uint8_t) blk_threads;
            kparams->vtcm_size            = (uint32_t) layout.total_bytes;
            kparams->src_row_bytes        = src_row_bytes;
            kparams->dst_row_bytes        = dst_row_bytes;
            kparams->owb                  = owb;
            kparams->wb                   = (uint32_t) Wb;
            kparams->nbpr                 = nbpr;
            kparams->N                    = N;
            kparams->IC                   = IC;
            kparams->ID                   = 1;
            kparams->IH                   = IH;
            kparams->IW                   = IW;
            kparams->KD                   = 1;
            kparams->KH                   = KH;
            kparams->KW                   = KW;
            kparams->OD                   = 1;
            kparams->OH                   = OH;
            kparams->OW                   = OW;
            kparams->patch_stride         = patch_stride;
            kparams->total_rows           = total_rows;
            kparams->rows_per_chunk       = rows_per_chunk;
            kparams->div_OH               = init_fastdiv_values(OH);
            kparams->div_OD               = init_fastdiv_values(1);
            kparams->div_nbpr             = init_fastdiv_values(nbpr);
            return true;
        }
        if (owb == 1) break;
    }

    return false;
}

static bool htp_kparams_solve_im2col_3d(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_im2col_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));
    kparams->kernel_type = HTP_IM2COL_KERNEL_UNSUPPORTED;

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    const struct ggml_tensor * dst  = op;

    if (!src0 || !src1 || !dst) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || (dst->type != GGML_TYPE_F16 && dst->type != GGML_TYPE_F32)) {
        return false;
    }
    if (src1->nb[0] != sizeof(float) || !ggml_is_contiguous(dst)) {
        return false;
    }

    const int32_t * params = (const int32_t *) op->op_params;
    const int32_t s0 = params[0], s1 = params[1], s2 = params[2];
    const int32_t p0 = params[3], p1 = params[4], p2 = params[5];
    const int32_t d0 = params[6], d1 = params[7], d2 = params[8];
    const int32_t ic = params[9];

    if (s0 <= 0 || s1 <= 0 || s2 <= 0 ||
        p0 < 0  || p1 < 0  || p2 < 0  ||
        d0 <= 0 || d1 <= 0 || d2 <= 0 || ic <= 0) {
        return false;
    }
    if (src1->ne[3] % ic != 0) {
        return false;
    }

    const uint32_t IC = (uint32_t) ic;
    const uint32_t N  = (uint32_t) (src1->ne[3] / IC);
    if (N == 0) {
        return false;
    }

    uint32_t OW, OH, OD;
    if (!im2col_3d_calc_output_size(src1->ne[0], src0->ne[0], s0, p0, d0, &OW) ||
        !im2col_3d_calc_output_size(src1->ne[1], src0->ne[1], s1, p1, d1, &OH) ||
        !im2col_3d_calc_output_size(src1->ne[2], src0->ne[2], s2, p2, d2, &OD)) {
        return false;
    }

    const uint32_t KD = (uint32_t) src0->ne[2];
    const uint32_t KH = (uint32_t) src0->ne[1];
    const uint32_t KW = (uint32_t) src0->ne[0];
    const uint32_t ID = (uint32_t) src1->ne[2];
    const uint32_t IH = (uint32_t) src1->ne[1];
    const uint32_t IW = (uint32_t) src1->ne[0];

    const uint64_t patch_stride_64 = (uint64_t) IC * KD * KH * KW;
    const uint64_t total_rows_64   = (uint64_t) N * OD * OH;
    const uint64_t dst_ne3_64      = (uint64_t) OD * N;

    if (patch_stride_64 > UINT32_MAX || total_rows_64 > UINT32_MAX || dst_ne3_64 > UINT32_MAX) {
        return false;
    }
    const uint32_t patch_stride = (uint32_t) patch_stride_64;
    const uint32_t total_rows   = (uint32_t) total_rows_64;
    const uint32_t dst_ne3      = (uint32_t) dst_ne3_64;

    if (dst->ne[0] != patch_stride || dst->ne[1] != OW || dst->ne[2] != OH || dst->ne[3] != dst_ne3) {
        return false;
    }

    const uint32_t dst_elem = (dst->type == GGML_TYPE_F16) ? sizeof(ggml_fp16_t) : sizeof(float);

    const bool is_patchembed = ggml_is_contiguous(src1) &&
                               (s0 == (int32_t) KW && s1 == (int32_t) KH && s2 == (int32_t) KD &&
                                p0 == 0 && p1 == 0 && p2 == 0 &&
                                d0 == 1 && d1 == 1 && d2 == 1);

    const uint32_t max_hvx        = (sess && htp_session_n_hvx(sess) > 0) ? htp_session_n_hvx(sess) : 8;
    const uint32_t n_hvx          = (total_rows < max_hvx) ? total_rows : max_hvx;
    const uint32_t vtcm_size      = (sess && htp_session_vtcm_size(sess) > 0) ? (uint32_t) htp_session_vtcm_size(sess) : 0;
    const uint32_t row_size       = (uint32_t) dst->nb[2];
    const uint32_t rows_per_chunk = (row_size > 0) ? (HEX_L2_LINE_SIZE / hex_gcd_u32(row_size, HEX_L2_LINE_SIZE)) : 1;

    if (is_patchembed) {
        const uint64_t src_row_bytes_raw = (uint64_t) IC * KD * KH * IW * sizeof(float);
        const uint64_t dst_row_bytes_raw = (uint64_t) OW * patch_stride * dst_elem;
        if (src_row_bytes_raw <= UINT32_MAX && dst_row_bytes_raw <= UINT32_MAX) {
            const uint32_t src_row_bytes = hex_round_up((uint32_t) src_row_bytes_raw, 256);
            const uint32_t dst_row_bytes = hex_round_up((uint32_t) dst_row_bytes_raw, 256);

            struct htp_im2col_vtcm_layout layout;
            htp_im2col_vtcm_layout_build(&layout, src_row_bytes, dst_row_bytes, n_hvx, 256);

            if (vtcm_size == 0 || layout.total_bytes <= vtcm_size) {
                kparams->kernel_type          = HTP_IM2COL_KERNEL_PATCHEMBED_DMA;
                kparams->n_hvx                = (uint8_t) n_hvx;
                kparams->vtcm_size            = (uint32_t) layout.total_bytes;
                kparams->src_row_bytes        = src_row_bytes;
                kparams->dst_row_bytes        = dst_row_bytes;
                kparams->owb                  = OW;
                kparams->wb                   = IW;
                kparams->nbpr                 = 1;
                kparams->N                    = N;
                kparams->IC                   = IC;
                kparams->ID                   = ID;
                kparams->IH                   = IH;
                kparams->IW                   = IW;
                kparams->KD                   = KD;
                kparams->KH                   = KH;
                kparams->KW                   = KW;
                kparams->OD                   = OD;
                kparams->OH                   = OH;
                kparams->OW                   = OW;
                kparams->patch_stride         = patch_stride;
                kparams->total_rows           = total_rows;
                kparams->rows_per_chunk       = rows_per_chunk;
                kparams->div_OH               = init_fastdiv_values(OH);
                kparams->div_OD               = init_fastdiv_values(OD);
                return true;
            }
        }
    }

    for (uint32_t owb = (OW < 256 ? OW : 256); owb >= 1; owb--) {
        const uint64_t Wb = (uint64_t) (owb - 1) * s0 + (uint64_t) (KW - 1) * d0 + 1;
        if (Wb > UINT32_MAX) {
            if (owb == 1) break;
            continue;
        }

        const uint64_t src_row_bytes_raw = (uint64_t) IC * KD * KH * Wb * sizeof(float);
        const uint64_t dst_row_bytes_raw = (uint64_t) owb * patch_stride * dst_elem;
        if (src_row_bytes_raw > UINT32_MAX || dst_row_bytes_raw > UINT32_MAX) {
            if (owb == 1) break;
            continue;
        }

        const uint32_t src_row_bytes = hex_round_up((uint32_t) src_row_bytes_raw, 256);
        const uint32_t dst_row_bytes = hex_round_up((uint32_t) dst_row_bytes_raw, 256);

        struct htp_im2col_vtcm_layout layout;
        htp_im2col_vtcm_layout_build(&layout, src_row_bytes, dst_row_bytes, n_hvx, 256);

        if (vtcm_size == 0 || layout.total_bytes <= vtcm_size) {
            kparams->kernel_type          = HTP_IM2COL_KERNEL_BLOCKED_DMA;
            kparams->n_hvx                = (uint8_t) n_hvx;
            kparams->vtcm_size            = (uint32_t) layout.total_bytes;
            kparams->src_row_bytes        = src_row_bytes;
            kparams->dst_row_bytes        = dst_row_bytes;
            kparams->owb                  = owb;
            kparams->wb                   = (uint32_t) Wb;
            kparams->nbpr                 = (OW + owb - 1) / owb;
            kparams->N                    = N;
            kparams->IC                   = IC;
            kparams->ID                   = ID;
            kparams->IH                   = IH;
            kparams->IW                   = IW;
            kparams->KD                   = KD;
            kparams->KH                   = KH;
            kparams->KW                   = KW;
            kparams->OD                   = OD;
            kparams->OH                   = OH;
            kparams->OW                   = OW;
            kparams->patch_stride         = patch_stride;
            kparams->total_rows           = total_rows;
            kparams->rows_per_chunk       = rows_per_chunk;
            kparams->div_OH               = init_fastdiv_values(OH);
            kparams->div_OD               = init_fastdiv_values(OD);
            return true;
        }
        if (owb == 1) break;
    }

    return false;
}

static bool htp_kparams_solve_pad(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_pad_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * dst  = op;

    if (src0->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }

    const int32_t lp0      = ((const int32_t *) op->op_params)[0];
    const int32_t rp0      = ((const int32_t *) op->op_params)[1];
    const bool    circular = (((const int32_t *) op->op_params)[8] != 0);

    if (circular && (lp0 > src0->ne[0] || rp0 > src0->ne[0])) {
        return false;
    }

    const uint32_t type_size      = (uint32_t) ggml_type_size(src0->type);
    const uint32_t total_dst_rows = (uint32_t) (dst->ne[1] * dst->ne[2] * dst->ne[3]);
    const uint32_t max_hvx        = (std::max)(1u, total_dst_rows);
    const uint32_t n_hvx          = (std::min)(htp_session_n_hvx(sess), max_hvx);

    struct htp_pad_vtcm_layout layout;
    htp_pad_vtcm_layout_build(&layout, (uint32_t) src0->ne[0] * type_size, (uint32_t) dst->ne[0] * type_size, n_hvx);

    const bool use_dma = (src0->nb[0] == type_size) && (src0->ne[0] >= 512) &&
                         (htp_session_vtcm_size(sess) >= layout.total_bytes);

    kparams->n_hvx      = n_hvx;
    kparams->total_rows = total_dst_rows;
    kparams->use_dma    = use_dma ? 1 : 0;
    kparams->elem_size  = type_size;
    kparams->vtcm_size  = use_dma ? (uint32_t) layout.total_bytes : 0;

    if (circular && use_dma) {
        kparams->kernel_type = HTP_PAD_KERNEL_HVX_CIRCULAR_DMA;
    } else if (circular) {
        kparams->kernel_type = HTP_PAD_KERNEL_HVX_CIRCULAR;
    } else if (use_dma) {
        kparams->kernel_type = HTP_PAD_KERNEL_HVX_DMA;
    } else {
        kparams->kernel_type = HTP_PAD_KERNEL_HVX;
    }

    kparams->div_ne1     = init_fastdiv_values((uint32_t) dst->ne[1]);
    kparams->div_ne1_ne2 = init_fastdiv_values((uint32_t) (dst->ne[1] * dst->ne[2]));
    kparams->div_ne01    = init_fastdiv_values((uint32_t) src0->ne[1]);
    kparams->div_ne02    = init_fastdiv_values((uint32_t) src0->ne[2]);
    kparams->div_ne03    = init_fastdiv_values((uint32_t) src0->ne[3]);

    return true;
}

static bool htp_kparams_solve_cumsum(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_cumsum_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * dst  = op;

    if (src0->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(dst)) {
        return false;
    }

    const uint32_t total_rows  = (uint32_t) (src0->ne[1] * src0->ne[2] * src0->ne[3]);
    const uint32_t max_hvx     = (std::max)(1u, total_rows);
    const uint32_t n_hvx       = (std::min)(htp_session_n_hvx(sess), max_hvx);

    struct htp_cumsum_vtcm_layout layout;
    htp_cumsum_vtcm_layout_build(&layout, (uint32_t) src0->nb[1], (uint32_t) dst->nb[1], n_hvx);

    const bool use_dma = (htp_session_vtcm_size(sess) >= layout.total_bytes);

    kparams->n_hvx      = n_hvx;
    kparams->total_rows = total_rows;
    kparams->use_dma    = use_dma ? 1 : 0;
    kparams->vtcm_size  = use_dma ? (uint32_t) layout.total_bytes : 0;

    return true;
}

// Shrink until the layout fits: halve tile_cols down to 1024 columns, then drop threads. False below the VTCM floor.
static bool htp_top_k_mask_search(struct htp_top_k_mask_vtcm_layout * L, const struct htp_top_k_mask_shape * S, uint32_t kernel_type,
                                  size_t vtcm_size, uint32_t * n_hvx, uint32_t * tile_cols) {
    const uint32_t min_cols = 1024;
    while (true) {
        htp_top_k_mask_vtcm_layout_build(L, S, kernel_type, *n_hvx, *tile_cols);
        if (L->total_bytes <= vtcm_size) {
            return true;
        }
        if (*tile_cols > min_cols) {
            *tile_cols = (std::max)(min_cols, (uint32_t) hex_round_up(*tile_cols / 2, 64));
        } else if (*n_hvx > 1) {
            (*n_hvx)--;
        } else {
            return false;
        }
    }
}

// Row r of t (same ne[1..3] as dst) is at r * nb[1]: the NPU needs one stride per input.
// A mask broadcasts by i mod ne: its rows are dense above nb[1], the divisors and dst ne[1..2] fit 16 bits.
static bool htp_top_k_mask_mask_ok(const struct ggml_tensor * m, const struct ggml_tensor * dst) {
    return m->ne[1] <= UINT16_MAX && m->ne[2] <= UINT16_MAX && m->ne[3] <= UINT16_MAX && dst->ne[1] <= UINT16_MAX && dst->ne[2] <= UINT16_MAX &&
           (m->ne[2] == 1 || m->nb[2] == m->nb[1] * m->ne[1]) &&
           (m->ne[3] == 1 || m->nb[3] == m->nb[1] * m->ne[1] * m->ne[2]);
}

static bool htp_top_k_mask_row_flat(const struct ggml_tensor * t, const struct ggml_tensor * dst) {
    return t->ne[1] == dst->ne[1] && t->ne[2] == dst->ne[2] && t->ne[3] == dst->ne[3] &&
           (t->ne[2] == 1 || t->nb[2] == t->nb[1] * t->ne[1]) &&
           (t->ne[3] == 1 || t->nb[3] == t->nb[1] * t->ne[1] * t->ne[2]);
}

bool htp_kparams_solve_top_k_mask(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * mask,
    const struct ggml_tensor * top_k,
    const struct ggml_tensor * score,
    const struct ggml_tensor * blocks,
    const struct ggml_tensor * extra,
    const struct ggml_tensor * dst,
    struct htp_top_k_mask_kernel_params * kparams,
    bool block_pick
) {
    memset(kparams, 0, sizeof(*kparams));

    if (!mask || !top_k || !dst) {
        return false;
    }

    if ((mask->type != GGML_TYPE_F16 && mask->type != GGML_TYPE_F32) || dst->type != mask->type) {
        return false;
    }
    const size_t elem_size = ggml_type_size(dst->type);
    if (mask->nb[0] != elem_size || dst->nb[0] != elem_size || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (top_k->type != GGML_TYPE_I32 || top_k->nb[0] != 4) {
        return false;
    }
    if (score && (score->type != GGML_TYPE_F32 || score->nb[0] != 4)) {
        return false;
    }
    if (extra && (extra->type != GGML_TYPE_I32 || extra->nb[0] != 4)) {
        return false;
    }
    // flat row addressing: inputs follow the dst rows, a mask with more than one row too
    if (!htp_top_k_mask_row_flat(top_k, dst) || (score && !htp_top_k_mask_row_flat(score, dst)) ||
        (extra && !htp_top_k_mask_row_flat(extra, dst)) || (ggml_nrows(mask) > 1 && !htp_top_k_mask_mask_ok(mask, dst))) {
        return false;
    }
    // the kernel scales block ids by blocks->nb[1] with a 16-bit vector multiply
    if (blocks && (blocks->type != GGML_TYPE_I32 || blocks->nb[0] != 4 || blocks->nb[1] != (size_t) blocks->ne[0] * 4 || blocks->nb[1] > INT16_MAX)) {
        return false;
    }

    struct htp_top_k_mask_shape S = {};
    S.n_kv          = (uint32_t) dst->ne[0];
    S.elem_size     = (uint32_t) elem_size;
    S.n_top         = (uint32_t) top_k->ne[0];
    S.n_blk         = blocks ? (uint32_t) blocks->ne[0] : 0;
    S.n_pick        = (uint32_t) (blocks ? blocks->ne[1] : score ? score->ne[0] : dst->ne[0]);
    S.n_extra       = extra ? (uint32_t) extra->ne[0] : 0;
    const uint32_t total_rows = (uint32_t) ggml_nrows(dst);
    S.has_score     = score  ? 1 : 0;
    S.has_blocks    = blocks ? 1 : 0;
    S.mask_resident = ggml_nrows(mask) == 1 ? 1 : 0;
    S.block_pick    = block_pick ? 1 : 0;

    // empty inputs would give out-of-range gathers and zero-length DMA rows: leave them to the CPU
    if (S.n_kv == 0 || total_rows == 0 || S.n_pick == 0 || S.n_top == 0 || (blocks && S.n_blk == 0) || (extra && S.n_extra == 0)) {
        return false;
    }
    if (block_pick) {
        if (!score || !blocks || !extra) {
            return false;
        }
        if ((uint32_t) score->ne[0] != S.n_pick || S.n_blk < 2u || S.n_blk > 8u || S.n_extra < S.n_blk) {
            return false;
        }
        const uint32_t expect_k_blk = (S.n_extra + S.n_blk - 1u) / S.n_blk + 1u;
        if (S.n_top != expect_k_blk || S.n_top < 3u) {
            return false;
        }
    }

    // PICKS for one row with a resident mask when its single row tile fits, ROWS otherwise
    const uint32_t sess_threads = (std::max)(1u, htp_session_n_hvx(sess));
    const uint64_t u16_max      = (uint64_t) UINT16_MAX * HTP_TOP_K_MASK_UNIT;
    const size_t   vtcm_size    = (std::min)(htp_session_vtcm_size(sess), (size_t) u16_max);

    uint32_t kernel_type = HTP_TOP_K_MASK_KERNEL_ROWS;
    uint32_t n_hvx       = sess_threads;
    uint32_t tile_cols   = 0;

    struct htp_top_k_mask_vtcm_layout L;
    bool found = false;
    if (total_rows == 1 && S.mask_resident && sess_threads > 1) {
        kernel_type = HTP_TOP_K_MASK_KERNEL_PICKS;
        tile_cols   = hex_round_up(S.n_kv, 64);
        htp_top_k_mask_vtcm_layout_build(&L, &S, kernel_type, n_hvx, tile_cols);
        found       = L.total_bytes <= vtcm_size;
    }
    if (!found) {
        kernel_type = HTP_TOP_K_MASK_KERNEL_ROWS;
        n_hvx       = (std::max)(1u, (std::min)(sess_threads, total_rows));
        tile_cols   = hex_round_up(S.n_kv, 64);
        found       = htp_top_k_mask_search(&L, &S, kernel_type, vtcm_size, &n_hvx, &tile_cols);
    }
    if (!found) {
        return false;
    }

    // compact kernel_params fields: sizes and offsets in HTP_TOP_K_MASK_UNIT bytes as u16, all multiples of the unit
    const uint32_t extra_vtcm = block_pick ? 32u : S.n_extra;
    const uint64_t off_extra  = htp_top_k_mask_rowin_off_extra(S.n_top);
    const uint64_t off_score  = htp_top_k_mask_rowin_off_score(S.n_top, extra_vtcm);
    if (L.rowin_bytes > u16_max || L.tile_bytes > u16_max || off_extra > u16_max || off_score > u16_max || L.off_scratch > u16_max) {
        return false;
    }
    const auto units = [](uint64_t bytes) { return (uint16_t) (bytes / HTP_TOP_K_MASK_UNIT); };

    kparams->n_hvx        = (uint8_t) n_hvx;
    kparams->kernel_type  = (uint8_t) kernel_type;
    kparams->flags        = (dst->type == GGML_TYPE_F16 ? HTP_TOP_K_MASK_F16 : 0) |
                            (score  ? HTP_TOP_K_MASK_HAS_SCORE  : 0) |
                            (blocks ? HTP_TOP_K_MASK_HAS_BLOCKS : 0) |
                            ((extra && !block_pick) ? HTP_TOP_K_MASK_HAS_EXTRA : 0) |
                            (S.mask_resident ? HTP_TOP_K_MASK_MASK_RESIDENT : 0) |
                            (block_pick ? HTP_TOP_K_MASK_BLOCK_PICK : 0);
    kparams->elem_size    = (uint8_t) elem_size;
    kparams->vtcm_size    = (uint32_t) L.total_bytes;
    kparams->n_kv         = S.n_kv;
    kparams->n_top        = S.n_top;
    kparams->n_pick       = S.n_pick;
    kparams->n_extra      = S.n_extra;
    kparams->ninf         = dst->type == GGML_TYPE_F16 ? 0xfc00fc00u : 0xff800000u;
    kparams->blocks_bytes = (uint32_t) L.blocks_bytes;
    kparams->score_bytes  = score ? S.n_pick * 4 : 0;
    kparams->tile_cols    = tile_cols;
    kparams->n_col_tiles  = (S.n_kv + tile_cols - 1) / tile_cols;
    kparams->n_blk        = (uint16_t) S.n_blk;
    kparams->blocks_nb1   = (uint16_t) (blocks ? blocks->nb[1] : 0);
    kparams->off_blocks_u  = units(L.off_blocks);
    kparams->off_mask_u    = units(L.off_mask);
    kparams->off_rowin_u   = units(L.off_rowin);
    kparams->off_tiles_u   = units(L.off_tiles);
    kparams->off_mtiles_u  = units(L.off_mtiles);
    kparams->off_scratch_u = units(L.off_scratch);
    kparams->rowin_units     = units(L.rowin_bytes);
    kparams->tile_units      = units(L.tile_bytes);
    kparams->off_extra_units = units(off_extra);
    kparams->off_score_units = units(off_score);

    if (kernel_type == HTP_TOP_K_MASK_KERNEL_PICKS) {
        // per thread slices of the static copies and of the flag clear, a multiple of the unit
        const auto slice = [&](uint64_t n) { return units(hex_round_up((n + n_hvx - 1) / n_hvx, HTP_TOP_K_MASK_UNIT)); };
        kparams->u.picks.picks_per_hvx    = (uint32_t) hex_round_up((S.n_top + n_hvx - 1) / n_hvx, 32);
        kparams->u.picks.blocks_slice_u   = slice(L.blocks_bytes);
        kparams->u.picks.top_slice_u      = slice((uint64_t) S.n_top * 4);
        kparams->u.picks.extra_slice_u    = slice((uint64_t) (block_pick ? S.n_blk : S.n_extra) * 4);
        kparams->u.picks.score_slice_u    = slice(kparams->score_bytes);
        kparams->u.picks.flags_slice_u    = slice(L.tile_bytes);
    } else {
        kparams->u.rows.total_rows       = total_rows;
        kparams->u.rows.rs_top           = (uint32_t) top_k->nb[1];
        kparams->u.rows.rs_extra         = extra ? (uint32_t) extra->nb[1] : 0;
        kparams->u.rows.rs_score         = score ? (uint32_t) score->nb[1] : 0;
        kparams->u.rows.rs_dst           = (uint32_t) dst->nb[1];
        kparams->u.rows.mask_nb1         = (uint32_t) mask->nb[1];
        if (S.mask_resident) {
            kparams->u.rows.m.mask_bytes = (uint32_t) L.mask_bytes;
        } else {
            const int64_t d[5] = { dst->ne[1], dst->ne[2], mask->ne[1], mask->ne[2], mask->ne[3] };
            for (int k = 0; k < 5; k++) {
                const struct fastdiv_values fd = init_fastdiv_values((uint32_t) d[k]);
                kparams->u.rows.m.dec.mp[k] = fd.mp;
                kparams->u.rows.m.dec.l[k]  = (uint8_t) fd.l;
                kparams->u.rows.m.dec.ne[k] = (uint16_t) d[k];
            }
        }
    }

    return true;
}

static bool htp_kparams_solve_top_k_mask_op(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_top_k_mask_kernel_params * kparams
) {
    return htp_kparams_solve_top_k_mask(sess, op->src[0], op->src[1], op->src[2], op->src[3], op->src[4], op, kparams);
}

static bool htp_kparams_solve_fill(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_fill_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * dst = op;

    if (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_F16) {
        return false;
    }
    if (!ggml_is_contiguous_rows(dst) || ggml_is_permuted(dst)) {
        return false;
    }

    const uint32_t ne1 = (uint32_t) dst->ne[1];
    const uint32_t ne2 = (uint32_t) dst->ne[2];
    const uint32_t ne3 = (uint32_t) dst->ne[3];
    const uint32_t nb1 = (uint32_t) dst->nb[1];

    const uint32_t total_rows     = ne1 * ne2 * ne3;
    const uint32_t max_hvx        = (std::max)(1u, total_rows);
    const uint32_t n_hvx          = (std::min)(htp_session_n_hvx(sess), max_hvx);
    const uint32_t elem_size      = (uint32_t) ggml_type_size(dst->type);
    const uint32_t rows_per_chunk = (nb1 > 0) ? (HEX_L2_LINE_SIZE / hex_gcd_u32(nb1, HEX_L2_LINE_SIZE)) : 1;

    kparams->n_hvx          = n_hvx;
    kparams->total_rows     = total_rows;
    kparams->elem_size      = elem_size;
    kparams->kernel_type    = ggml_is_contiguous(dst) ? HTP_FILL_KERNEL_CONTIGUOUS : HTP_FILL_KERNEL_STRIDED;
    kparams->rows_per_chunk = rows_per_chunk;
    kparams->div_ne1        = init_fastdiv_values(ne1);
    kparams->div_ne1_ne2    = init_fastdiv_values(ne1 * ne2);

    return true;
}

static bool htp_kparams_solve_roll(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_roll_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * dst  = op;

    if (src0->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_are_same_shape(src0, dst)) {
        return false;
    }
    if (!ggml_is_contiguous_rows(src0) || !ggml_is_contiguous(dst)) {
        return false;
    }

    const uint32_t ne0 = (uint32_t) dst->ne[0];
    const uint32_t ne1 = (uint32_t) dst->ne[1];
    const uint32_t ne2 = (uint32_t) dst->ne[2];
    const uint32_t ne3 = (uint32_t) dst->ne[3];

    const int32_t s0 = ((const int32_t *) op->op_params)[0];
    uint32_t i0_src0 = 0;
    if (-s0 < 0) {
        i0_src0 = (uint32_t) (-s0 + (int32_t) ne0);
    } else if ((uint32_t) (-s0) >= ne0) {
        i0_src0 = (uint32_t) (-s0) - ne0;
    } else {
        i0_src0 = (uint32_t) (-s0);
    }

    const uint32_t total_rows  = ne1 * ne2 * ne3;
    const uint32_t max_hvx     = (std::max)(1u, total_rows);
    const uint32_t n_hvx       = (std::min)(htp_session_n_hvx(sess), max_hvx);

    kparams->n_hvx      = n_hvx;
    kparams->total_rows = total_rows;
    kparams->i0_src0    = i0_src0;
    kparams->n0         = ne0 - i0_src0;

    if (htp_session_mdev_count(sess) <= 1) {
        if (ggml_is_contiguous(src0) && ggml_is_contiguous(dst)) {
            kparams->kernel_type = HTP_ROLL_KERNEL_DMA_CONTIGUOUS;
        } else {
            kparams->kernel_type = HTP_ROLL_KERNEL_DMA_STRIDED;
        }
    } else {
        kparams->kernel_type = HTP_ROLL_KERNEL_HVX;
    }

    kparams->div_ne1     = init_fastdiv_values(ne1);
    kparams->div_ne2_ne1 = init_fastdiv_values(ne2 * ne1);

    return true;
}

static bool htp_kparams_solve_diag(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_diag_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * dst  = op;

    if (src0->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src0->ne[1] != 1 || dst->ne[0] != dst->ne[1] || dst->ne[0] != src0->ne[0]) {
        return false;
    }
    if (!ggml_is_contiguous_rows(src0) || !ggml_is_contiguous_rows(dst) ||
        ggml_is_permuted(src0) || ggml_is_permuted(dst)) {
        return false;
    }

    const uint32_t total_batches  = (uint32_t) (src0->ne[2] * src0->ne[3]);
    const uint32_t max_hvx        = (std::max)(1u, total_batches);
    const uint32_t n_hvx          = (std::min)(htp_session_n_hvx(sess), max_hvx);
    const uint32_t dst_batch_size = (uint32_t) (dst->ne[1] * dst->nb[1]);

    bool can_split = (dst->ne[0] == 1 || dst->nb[0] == sizeof(float)) && !ggml_is_permuted(dst);
    uint32_t batches_per_chunk = 1;
    if (can_split) {
        if (dst->ne[2] > 1 && (dst->nb[2] & (HEX_L2_LINE_SIZE - 1)) == 0 &&
            (dst->ne[3] <= 1 || (dst->nb[3] & (HEX_L2_LINE_SIZE - 1)) == 0)) {
            batches_per_chunk = 1;
        } else if (dst->nb[2] == dst_batch_size &&
                   (dst->ne[3] <= 1 || dst->nb[3] == dst->nb[2] * dst->ne[2])) {
            batches_per_chunk = (dst_batch_size > 0) ? (HEX_L2_LINE_SIZE / hex_gcd_u32(dst_batch_size, HEX_L2_LINE_SIZE)) : 1;
        } else {
            can_split = false;
        }
    }

    const uint32_t src_batch_size = (uint32_t) (src0->ne[0] * sizeof(float));
    const uint32_t dst_row_size   = (uint32_t) (dst->ne[0] * sizeof(float));

    struct htp_diag_vtcm_layout layout;
    htp_diag_vtcm_layout_build(&layout, src_batch_size, dst_row_size, n_hvx);

    const bool use_dma = (htp_session_vtcm_size(sess) >= layout.total_bytes);

    kparams->n_hvx             = n_hvx;
    kparams->total_batches     = total_batches;
    kparams->use_dma           = use_dma ? 1 : 0;
    kparams->can_split         = can_split ? 1 : 0;
    kparams->batches_per_chunk = batches_per_chunk;
    kparams->vtcm_size         = use_dma ? (uint32_t) layout.total_bytes : 0;
    kparams->div_ne02          = init_fastdiv_values((uint32_t) src0->ne[2]);

    return true;
}

static bool htp_kparams_solve_solve_tri(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_solve_tri_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    const struct ggml_tensor * dst  = op;

    if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src0->ne[0] != src0->ne[1] || src0->ne[1] != src1->ne[1] ||
        src0->ne[2] != src1->ne[2] || src0->ne[3] != src1->ne[3] ||
        !ggml_are_same_shape(src1, dst)) {
        return false;
    }

    const uint32_t max_hvx_sess      = htp_session_n_hvx(sess);
    const uint32_t k                 = (uint32_t) src1->ne[0];
    const uint32_t col_block         = 32;
    const uint32_t k_chunks          = (k + col_block - 1) / col_block;
    const uint32_t total_batches     = (uint32_t) (src0->ne[2] * src0->ne[3]);
    const bool     batched           = total_batches >= max_hvx_sess;
    const uint32_t total_jobs        = batched ? total_batches : (total_batches * k_chunks);
    const uint32_t max_hvx           = (std::max)(1u, total_jobs);
    const uint32_t n_hvx             = (std::min)(max_hvx_sess, max_hvx);
    const uint32_t batch_size        = (uint32_t) dst->nb[2];
    const uint32_t batches_per_chunk = (batch_size > 0) ? (HEX_L2_LINE_SIZE / hex_gcd_u32(batch_size, HEX_L2_LINE_SIZE)) : 1;

    kparams->n_hvx             = n_hvx;
    kparams->total_batches     = total_batches;
    kparams->total_jobs        = total_jobs;
    kparams->k_chunks          = k_chunks;
    kparams->col_block         = col_block;
    kparams->batched           = batched ? 1 : 0;
    kparams->batches_per_chunk = batches_per_chunk;
    kparams->div_ne02          = init_fastdiv_values((uint32_t) src0->ne[2]);
    kparams->div_k_chunks      = init_fastdiv_values(k_chunks > 0 ? k_chunks : 1);

    return true;
}

// Implicit GEMM over sliding windows of fp16 input croutons (HMX activation:single), no im2col
static bool htp_kparams_conv2d_win(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * dst,
    struct htp_conv2d_kernel_params * kp
) {
    if (htp_session_n_hmx(sess) == 0) {
        return false;
    }

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const int32_t s0 = ggml_get_op_params_i32(dst, 0);
    const int32_t s1 = ggml_get_op_params_i32(dst, 1);
    const int32_t p0 = ggml_get_op_params_i32(dst, 2);
    const int32_t p1 = ggml_get_op_params_i32(dst, 3);
    const int32_t d0 = ggml_get_op_params_i32(dst, 4);
    const int32_t d1 = ggml_get_op_params_i32(dst, 5);

    const uint32_t KW   = src0->ne[0];
    const uint32_t KH   = src0->ne[1];
    const uint32_t Cin  = src0->ne[2];
    const uint32_t Cout = src0->ne[3];
    const uint32_t IW   = src1->ne[0];
    const uint32_t IH   = src1->ne[1];
    const uint32_t OW   = dst->ne[0];
    const uint32_t OH   = dst->ne[1];
    const uint32_t N    = dst->ne[3];
    const size_t   es   = ggml_type_size(src0->type);

    if (s0 != 1 || s1 != 1 || p0 < 0 || p1 < 0 || dst->nb[0] != sizeof(float)) {
        return false;
    }
    if (dst->nb[1] < OW * sizeof(float) || (Cout > 1 && dst->nb[2] < OW * sizeof(float))) {
        return false;
    }

    const bool whcn = src1->nb[0] == sizeof(float) && src1->nb[1] >= IW * sizeof(float) && (Cin == 1 || src1->nb[2] >= IH * src1->nb[1]);
    const bool cwhn = !whcn && src1->nb[2] == sizeof(float) && src1->nb[0] == Cin * sizeof(float) && src1->nb[1] >= IW * src1->nb[0];
    if (!whcn && !cwhn) {
        return false;
    }

    const bool w_rows = src0->nb[0] == es && (KH == 1 || src0->nb[1] == KW * es) && (Cin == 1 || src0->nb[2] == KW * KH * es);
    const bool co_c   = (Cout == 1 || src0->nb[3] == es) && (Cin == 1 || src0->nb[2] >= (std::min)(Cout, 32u) * es);
    if (!w_rows && !co_c) {
        return false;
    }

    // short output rows: fold the kw taps into channels so the virtual row is OW wide and output rows are contiguous
    const bool fold = (whcn || (cwhn && d0 == 1)) && KW > 1 && KW * Cin <= 32 && OW < 64 && KW * KH <= 16 && Cout >= 16;

    const uint32_t T     = KW * KH;
    const uint32_t n_ch  = fold ? KW * Cin : Cin;
    const uint32_t n_cc  = (n_ch + 31) / 32;
    const uint32_t rem   = n_ch - (n_cc - 1) * 32;
    const uint32_t stop  = (rem + 7) / 8 * 8 - 1;
    const uint32_t SR    = fold ? OW : IW + 2 * p0;
    const uint32_t IHS   = IH + 2 * p1;
    const uint32_t n_wt  = fold ? KH : T;
    const uint32_t moff  = (KH - 1) * d1 * SR + (fold ? 0 : (KW - 1) * d0);
    const uint32_t halo  = moff / 32 + 1;
    const uint32_t n_rt  = (Cout + 31) / 32;
    const uint64_t n_q   = (uint64_t) (N * IHS - (IHS - OH) - 1) * SR + OW;
    const uint32_t nth   = kp->n_hvx;
    const size_t   tile  = 2048;

    if ((uint64_t) N * IHS * SR + moff + 64 >= (1ull << 31)) {
        return false;
    }
    const uint32_t n_tiles = (uint32_t) ((n_q + 31) / 32);

    // weight packing scratch
    uint32_t w_cs  = 0;
    size_t   wraw  = 0;
    size_t   wscr  = 0;
    if (w_rows) {
        const uint32_t kpw = es == 2 ? 64 : 32;
        for (uint32_t cs = 32; cs >= 2; cs /= 2) {
            w_cs = cs;
            wraw = (size_t) 32 * ((cs * T + kpw - 1) / kpw) * 128;
            if (3 * wraw + 64 * 128 <= 256 * 1024 || (fold && cs == 32)) {
                break;
            }
        }
        // enough packing units for all threads
        const uint32_t kpw2 = es == 2 ? 64 : 32;
        while (!fold && w_cs > 2 && n_rt * ((Cin + 31) / 32) * (32 / w_cs) < kp->n_hvx) {
            w_cs /= 2;
        }
        wraw = (std::min)(wraw, (size_t) 32 * ((w_cs * T + kpw2 - 1) / kpw2) * 128);
        wscr = 3 * wraw + 64 * 128 + 128;
    } else {
        w_cs = fold ? KW : (std::min)(T, 16u);
        while (!fold && w_cs > 1 && n_rt * ((Cin + 31) / 32) * ((T + w_cs - 1) / w_cs) < kp->n_hvx) {
            w_cs = (w_cs + 1) / 2;
        }
        wscr = 2 * (size_t) w_cs * 32 * 128;
    }

    uint32_t rt_block = n_rt;
    uint32_t ct       = (std::max)(4 * halo, (n_tiles + 3) / 4);
    ct = (std::min)((std::max)(ct, 8u), 512u);
    ct = (std::min)(ct, n_tiles);
    uint32_t seg_b = 8;
    // longer output rows make the output DMA more efficient
    uint32_t seg_t = (std::min)(32u, (std::max)(8u, (OW + 31) / 32));

    while (rt_block > 1 && (size_t) rt_block * n_wt * n_cc * tile > htp_session_vtcm_size(sess) / 2) {
        rt_block = (rt_block + 1) / 2;
    }

    size_t stage = 0, thr = 0, act = 0, out = 0, w_size = 0, total = 0;
    uint32_t n_bc = 0;
    while (true) {
        n_bc   = ct + halo;
        stage  = cwhn ? (size_t) seg_b * 32 * Cin * sizeof(float) + 256 : (size_t) n_ch * seg_b * 32 * sizeof(float);
        if (fold) {
            // raw input rows of the staged pixels with 128 bytes of read slack on both sides
            stage = (size_t) Cin * ((seg_b * 32 + OW - 1) / OW + 1) * IW * sizeof(float) + 256;
        }
        stage  = hex_round_up(stage, 128);
        thr    = hex_round_up((std::max)(2 * stage + (size_t) HTP_CONV2D_WIN_OBUF * 32 * seg_t * 32 * sizeof(float), wscr), tile);
        w_size = (size_t) rt_block * n_wt * n_cc * tile;
        act    = (size_t) n_cc * n_bc * tile;
        out    = (size_t) rt_block * ct * tile;
        struct htp_conv2d_vtcm_layout L;
        htp_conv2d_vtcm_layout_build(&L, rt_block, w_size, act, out, thr, nth);
        total  = L.total_bytes;
        if (total <= htp_session_vtcm_size(sess)) {
            break;
        }
        if (ct > 64) {
            ct /= 2;
        } else if (rt_block > 1) {
            rt_block = (rt_block + 1) / 2;
        } else if (seg_b > 1 || seg_t > 1) {
            seg_b = (std::max)(seg_b / 2, 1u);
            seg_t = (std::max)(seg_t / 2, 1u);
        } else if (ct > 1) {
            ct /= 2;
        } else {
            return false;
        }
    }

    uint32_t n_hvx = nth;
    // Keep the fold schedule, where output traffic can dominate input packing.
    if (!fold && rt_block < n_rt && ct > 0 && nth > 0) {
        const uint32_t old_rt  = rt_block;
        const uint32_t ct_max  = (std::min)((std::min)((std::max)(4 * halo, (n_tiles + 3) / 4), 512u), n_tiles);
        const size_t   budget  = htp_session_vtcm_size(sess);
        // Approximate chunk overhead in input crouton work units.
        const size_t   c_chunk = 8;
        const uint32_t tail    = n_tiles % ct;
        const size_t   work =
            (size_t) (n_tiles / ct) * ((ct + halo + nth - 1) / nth) + (tail ? (tail + halo + nth - 1) / nth : 0);
        size_t best_cost =
            (size_t) ((n_rt + rt_block - 1) / rt_block) * (n_cc * work + c_chunk * (n_tiles / ct + (tail != 0)));
        bool found = false;

        // Keep output DMA segments. Try larger kernel blocks to avoid rebuilding input croutons.
        for (uint32_t rb = n_rt; rb > old_rt && !found; rb = (rb + 1) / 2) {
            for (uint32_t nt = nth; nt > 0; nt /= 2) {
                for (uint32_t sb = 8; sb > 0; sb /= 2) {
                    const size_t input_stage = hex_round_up(cwhn ? (size_t) sb * 32 * Cin * sizeof(float) + 256 : (size_t) n_ch * sb * 32 * sizeof(float), 128);
                    const size_t scratch = hex_round_up(
                        (std::max)(2 * input_stage + (size_t) HTP_CONV2D_WIN_OBUF * 32 * seg_t * 32 * sizeof(float),
                                   wscr),
                        tile);
                    if (n_cc == 0 || n_wt > budget / tile / n_cc / rb || halo > budget / tile / n_cc ||
                        scratch > budget / nt) {
                        continue;
                    }
                    const size_t weights = (size_t) rb * n_wt * n_cc * tile;
                    htp_conv2d_vtcm_layout fixed;
                    htp_conv2d_vtcm_layout_build(&fixed, rb, weights, (size_t) n_cc * halo * tile, 0, scratch, nt);
                    if (fixed.total_bytes >= budget) {
                        continue;
                    }
                    const size_t   per_ct        = 2 * ((size_t) n_cc + rb) * tile;
                    const uint32_t cap           = (uint32_t) (std::min)((size_t) ct_max, (budget - fixed.total_bytes) / per_ct);
                    const uint32_t aligned       = (cap + halo) / nt * nt;
                    const uint32_t candidates[2] = { cap, aligned > halo ? aligned - halo : 0 };
                    for (uint32_t i = 0; i < 2; i++) {
                        const uint32_t candidate = candidates[i];
                        if (candidate == 0 || (i > 0 && candidate == cap)) {
                            continue;
                        }
                        if (hex_round_up((size_t) T * sizeof(uint32_t), 128) + 2 * hex_round_up((size_t) candidate, 128) > HTP_DDR_SPAD_SIZE) {
                            continue;
                        }
                        const uint32_t rem        = n_tiles % candidate;
                        const size_t   input_work = (size_t) (n_tiles / candidate) * ((candidate + halo + nt - 1) / nt) + (rem ? (rem + halo + nt - 1) / nt : 0);
                        const size_t   chunks     = n_tiles / candidate + (rem != 0);
                        const size_t   cost       = (size_t) ((n_rt + rb - 1) / rb) * (n_cc * input_work + c_chunk * chunks);
                        if (cost < best_cost) {
                            const size_t input  = (size_t) n_cc * (candidate + halo) * tile;
                            const size_t output = (size_t) rb * candidate * tile;
                            htp_conv2d_vtcm_layout L;
                            htp_conv2d_vtcm_layout_build(&L, rb, weights, input, output, scratch, nt);
                            if (L.total_bytes > budget) {
                                continue;
                            }
                            found     = true;
                            best_cost = cost;
                            rt_block  = rb;
                            ct        = candidate;
                            seg_b     = sb;
                            n_hvx     = nt;
                            stage     = input_stage;
                            thr       = scratch;
                            act       = input;
                            out       = output;
                            w_size    = weights;
                            total     = L.total_bytes;
                            n_bc      = candidate + halo;
                        }
                    }
                }
            }
        }
    }

    if (hex_round_up((size_t) T * sizeof(uint32_t), 128) + 2 * hex_round_up((size_t) ct, 128) > HTP_DDR_SPAD_SIZE) {
        return false;
    }

    const uint32_t TG   = w_cs;
    const uint32_t CS   = w_cs;
    const uint32_t n_tg = (T + TG - 1) / TG;
    const uint32_t n_cs = (32 + CS - 1) / CS;

    kp->kernel_type        = (uint8_t) HTP_CONV2D_KERNEL_HMX_WINDOW;
    kp->n_hvx              = (uint8_t) n_hvx;
    kp->cwhn               = cwhn ? 1 : 0;
    kp->w_kmajor           = !w_rows ? 1 : 0;
    kp->n_row_tiles        = n_rt;
    kp->ct_chunk           = ct;
    kp->rt_block           = rt_block;
    kp->stage_size         = stage;
    kp->thr_size           = thr;
    kp->vtcm_size          = total;
    kp->window.fold        = fold;
    kp->window.n_cc        = n_cc;
    kp->window.act_rt_last = 0x780 | 0x2 | (stop << 2);
    kp->window.sr          = SR;
    kp->window.ihs         = IHS;
    kp->window.max_off     = moff;
    kp->window.n_bc        = n_bc;
    kp->window.seg_b       = seg_b;
    kp->window.seg_t       = seg_t;
    kp->window.w_cs        = w_cs;
    kp->window.div_sr      = init_fastdiv_values(SR);
    kp->window.div_ihs     = init_fastdiv_values(IHS);
    kp->window.div_kw      = init_fastdiv_values(KW);
    kp->window.div_tg      = init_fastdiv_values(n_tg);
    kp->window.div_cc      = init_fastdiv_values(n_cc);
    kp->window.div_cs      = init_fastdiv_values(n_cs);
    return true;
}

struct htp_conv_norm_geom {
    uint32_t KW, KH, Cin, Cout;
    uint32_t OW, OH, N;
    int32_t  s0, d0;
    size_t   es;
    bool     is3d;
};

static bool htp_conv_normalize_geom(const struct ggml_tensor * dst, struct htp_conv_norm_geom * g) {
    const struct ggml_tensor * src0 = dst->src[0];
    const bool is3d = dst->op == GGML_OP_CONV_3D;
    const int32_t s0 = ggml_get_op_params_i32(dst, 0);
    const int32_t d0 = ggml_get_op_params_i32(dst, is3d ? 6 : 4);

    const int64_t kh_w  = is3d ? src0->ne[2] * src0->ne[1] : src0->ne[1];
    const int64_t cin_w = is3d ? ggml_get_op_params_i32(dst, 9) : src0->ne[2];
    const int64_t oh_w  = is3d ? dst->ne[2] * dst->ne[1] : dst->ne[1];
    const int64_t n_w   = is3d ? ggml_get_op_params_i32(dst, 10) : dst->ne[3];
    const int64_t k_w   = src0->ne[0] * kh_w * cin_w;
    const int64_t ct_w  = n_w * oh_w * ((dst->ne[0] + 31) / 32);

    if (kh_w < 1 || kh_w > 255 || k_w < 1 || k_w > (1 << 24) || ct_w < 1 || ct_w > UINT32_MAX) {
        return false;
    }
    if (s0 <= 0 || d0 <= 0 || dst->nb[0] != sizeof(float)) {
        return false;
    }

    *g = {
        /* .KW   = */ (uint32_t) src0->ne[0],
        /* .KH   = */ (uint32_t) kh_w,
        /* .Cin  = */ (uint32_t) cin_w,
        /* .Cout = */ (uint32_t) (is3d ? ggml_get_op_params_i32(dst, 11) : src0->ne[3]),
        /* .OW   = */ (uint32_t) dst->ne[0],
        /* .OH   = */ (uint32_t) oh_w,
        /* .N    = */ (uint32_t) n_w,
        /* .s0   = */ s0,
        /* .d0   = */ d0,
        /* .es   = */ ggml_type_size(src0->type),
        /* .is3d = */ is3d,
    };
    return true;
}

// Tiled implicit GEMM, MMA on HMX if available, else HVX
static bool htp_kparams_conv2d_tiled(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * dst,
    struct htp_conv2d_kernel_params * kp
) {
    if (htp_session_n_hmx(sess) == 0) {
        return false;
    }

    struct htp_conv_norm_geom g;
    if (!htp_conv_normalize_geom(dst, &g)) {
        return false;
    }

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    // kernel k order must match the staged input: (cin, kh, kw) for WHCN input, (kh, kw, cin) for CWHN input.
    // Kernel is either k-contiguous rows per cout (WHCN only) or cout-contiguous with a uniform k stride.
    const bool   whcn   = g.is3d || src1->nb[0] == sizeof(float);
    const bool   cwhn   = !whcn && src1->nb[2] == sizeof(float) && src1->nb[0] == g.Cin * sizeof(float);
    const bool   co_c   = g.Cout == 1 || src0->nb[3] == g.es;
    const bool   w_rows = g.is3d || (whcn && src0->nb[0] == g.es && (g.KH == 1 || src0->nb[1] == g.KW * g.es) && (g.Cin == 1 || src0->nb[2] == g.KW * g.KH * g.es));
    const size_t ks     = whcn ? src0->nb[0] : src0->nb[2];
    bool         kmajor = false;
    if (whcn) {
        kmajor = co_c && ks >= g.Cout * g.es && (g.KH == 1 || src0->nb[1] == g.KW * ks) && (g.Cin == 1 || src0->nb[2] == g.KW * g.KH * ks);
    } else if (cwhn) {
        kmajor = co_c && ks >= g.Cout * g.es && src0->nb[0] == g.Cin * ks && (g.KH == 1 || src0->nb[1] == g.KW * g.Cin * ks);
    }
    if (!w_rows && !kmajor) {
        return false;
    }
    kmajor = kmajor && !w_rows;

    const uint32_t K     = g.KW * g.KH * g.Cin;
    const uint32_t kg    = !cwhn ? K : g.d0 == 1 ? g.KW * g.Cin : g.Cin;
    const uint32_t n_grp = K / kg;
    const uint32_t kg_p  = hex_round_up(kg, 32);
    const uint32_t k_pad = hex_round_up(n_grp * kg_p, 64);
    const uint32_t n_kt  = k_pad / 32;
    const uint32_t n_rt  = (g.Cout + 31) / 32;
    const uint32_t n_owt = (g.OW + 31) / 32;
    const uint32_t n_ct  = g.N * g.OH * n_owt;
    const uint32_t wk    = (std::min)(k_pad, 512u);
    const uint32_t max_hvx = htp_session_n_hvx(sess);
    const size_t   tile  = 2048;

    uint32_t rt_block = n_rt;
    uint32_t ct       = 0;
    uint32_t seg      = 0;
    uint32_t nth      = 0;
    uint32_t n_stage  = 1;
    uint32_t sr       = 0;
    size_t       stage     = 0, thr_size = 0;
    size_t       best_cost = SIZE_MAX;
    const size_t wpack     = kmajor ? 2 * (size_t) wk * 64 * sizeof(float) + 96 * 128 : 2 * (size_t) 32 * wk * (sizeof(float) + sizeof(uint16_t));
    const size_t budget    = htp_session_vtcm_size(sess);
    // Approximate chunk overhead in patch K-tile work units.
    const size_t c_chunk   = 8;

    // Keep the kernel resident to avoid regenerating the input for each rt block.
    // Balance patch work per thread and chunk overhead before reducing rt.
    for (uint32_t rb = n_rt; rb > 0 && ct == 0; rb = rb > 1 ? (rb + 1) / 2 : 0) {
        for (uint32_t nt = max_hvx; nt > 0; nt /= 2) {
            for (uint32_t sg = (std::min)(8u, n_owt); sg > 0; --sg) {
                // Keep the unused final stride lane for full-vector loads during packing.
                const uint64_t wb = (uint64_t) 32 * sg * g.s0 + (uint64_t) (g.KW - 1) * g.d0;
                if (wb > budget / sizeof(float) || wb > INT32_MAX) {
                    continue;
                }
                const uint64_t width = cwhn ? wb * g.Cin : wb;
                if (width > budget / sizeof(float) || width > UINT32_MAX - 63) {
                    continue;
                }
                const uint32_t row  = hex_round_up((uint32_t) width, cwhn ? 64 : 32);
                const uint64_t rows = cwhn ? g.KH : (uint64_t) g.Cin * g.KH;
                if (rows > budget / ((uint64_t) row * sizeof(float))) {
                    continue;
                }
                const size_t input_stage  = cwhn ? (size_t) g.KH * row * sizeof(float) : (size_t) g.Cin * g.KH * row * sizeof(float);
                const size_t output_stage = 2 * 32 * (size_t) sg * 32 * sizeof(float);
                const size_t transpose    = cwhn ? input_stage / 2 + 256 + 64 * 128 : 0;
                const size_t scratch      = hex_round_up((std::max)(input_stage + output_stage + transpose, wpack), tile);
                htp_conv2d_vtcm_layout fixed;
                htp_conv2d_vtcm_layout_build(&fixed, rb, (size_t) rb * n_kt * tile, 0, 0, scratch, nt);
                if (fixed.total_bytes >= budget) {
                    continue;
                }

                // Each spatial tile adds two activation tiles and two output tiles per rt.
                const size_t   per_ct        = 2 * ((size_t) n_kt + rb) * tile;
                const uint32_t nc            = (uint32_t) (std::min)((size_t) (std::min)(n_ct, 64u), (budget - fixed.total_bytes) / per_ct);
                const uint32_t candidates[2] = { nc, nc / nt * nt };
                for (uint32_t i = 0; i < 2; i++) {
                    const uint32_t candidate = candidates[i];
                    if (candidate == 0 || (i > 0 && candidate == candidates[0])) {
                        continue;
                    }
                    const uint32_t per_hvx = (candidate + nt - 1) / nt;
                    if (sg > per_hvx) {
                        continue;
                    }
                    const size_t work   = (size_t) (n_ct / candidate) * per_hvx + (n_ct % candidate + nt - 1) / nt;
                    const size_t chunks = n_ct / candidate + (n_ct % candidate != 0);
                    const size_t cost   = work * n_kt + c_chunk * chunks;
                    if (cost < best_cost) {
                        best_cost = cost;
                        rt_block  = rb;
                        ct        = candidate;
                        seg       = sg;
                        nth       = nt;
                        sr        = row;
                        stage     = input_stage;
                        thr_size  = scratch;
                    }
                }
            }
        }
    }
    if (ct == 0) {
        return false;
    }

    const size_t w_size   = (size_t) rt_block * n_kt * tile;
    const size_t act_size = (size_t) ct * n_kt * tile;
    const size_t out_size = (size_t) rt_block * ct * tile;
    const size_t ostage   = 2 * 32 * (size_t) seg * 32 * sizeof(float);
    const size_t prow     = cwhn ? stage / 2 + 256 + 64 * 128 : 0;
    struct htp_conv2d_vtcm_layout L;
    htp_conv2d_vtcm_layout_build(&L, rt_block, w_size, act_size, out_size, thr_size, nth);
    size_t total = L.total_bytes;

    // Second stage buffer: DMA of the next segment overlaps HVX pack of this one.
    // Skip large stages. They already fill VTCM, and the extra DMA slows HMX.
    {
        const size_t thr2 = hex_round_up((std::max)(2 * stage + ostage + prow, wpack), tile);
        struct htp_conv2d_vtcm_layout L2;
        htp_conv2d_vtcm_layout_build(&L2, rt_block, w_size, act_size, out_size, thr2, nth);
        if (stage <= 128 * 1024 && 2 * g.KH <= 255 && L2.total_bytes <= htp_session_vtcm_size(sess)) {
            n_stage  = 2;
            thr_size = thr2;
            total    = L2.total_bytes;
        }
    }

    kp->kernel_type        = (uint8_t) HTP_CONV2D_KERNEL_HMX_TILED;
    kp->n_hvx              = (uint8_t) nth;
    kp->cwhn               = cwhn ? 1 : 0;
    kp->w_kmajor           = kmajor ? 1 : 0;
    kp->n_row_tiles        = n_rt;
    kp->ct_chunk           = ct;
    kp->rt_block           = rt_block;
    kp->stage_size         = stage;
    kp->thr_size           = thr_size;
    kp->vtcm_size          = total;
    kp->tiled.w_kstride    = ks;
    kp->tiled.k_size       = K;
    kp->tiled.k_group      = kg;
    kp->tiled.k_group_pad  = kg_p;
    kp->tiled.n_groups     = n_grp;
    kp->tiled.n_k_tiles    = n_kt;
    kp->tiled.n_ow_tiles   = n_owt;
    kp->tiled.seg_tiles    = seg;
    kp->tiled.stage_row    = sr;
    kp->tiled.n_stage      = n_stage;
    kp->tiled.wk_chunk     = wk;
    kp->tiled.div_ow_tiles = init_fastdiv_values(n_owt);
    kp->tiled.div_oh       = init_fastdiv_values(g.OH);
    kp->tiled.div_khr      = init_fastdiv_values(src0->ne[1]);
    kp->tiled.div_ohr      = init_fastdiv_values(dst->ne[1]);
    return true;
}

static bool htp_kparams_solve_conv2d_unchecked(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * dst,
    struct htp_conv2d_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const uint32_t total_rows = (uint32_t) (dst->ne[1] * dst->ne[2] * dst->ne[3]);
    kparams->total_rows = total_rows;
    kparams->n_hvx      = total_rows == 0 ? 1 : (std::min)((uint32_t) htp_session_n_hvx(sess), total_rows);

    if (htp_kparams_conv2d_win(sess, dst, kparams)) {
        return true;
    }

    return htp_kparams_conv2d_tiled(sess, dst, kparams);
}

static bool htp_kparams_solve_conv2d(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_conv2d_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    const struct ggml_tensor * dst  = op;

    if ((src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_F32) ||
        src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }

    if (src0->ne[2] != src1->ne[2]) {
        return false;
    }

    const int32_t s0 = ggml_get_op_params_i32(op, 0);
    const int32_t s1 = ggml_get_op_params_i32(op, 1);
    const int32_t p0 = ggml_get_op_params_i32(op, 2);
    const int32_t p1 = ggml_get_op_params_i32(op, 3);
    const int32_t d0 = ggml_get_op_params_i32(op, 4);
    const int32_t d1 = ggml_get_op_params_i32(op, 5);

    if (s0 <= 0 || s1 <= 0 || d0 <= 0 || d1 <= 0) {
        return false;
    }

    const int64_t ow = (src1->ne[0] + 2 * p0 - d0 * (src0->ne[0] - 1) - 1) / s0 + 1;
    const int64_t oh = (src1->ne[1] + 2 * p1 - d1 * (src0->ne[1] - 1) - 1) / s1 + 1;
    if (ow != dst->ne[0] || oh != dst->ne[1] || src0->ne[3] != dst->ne[2] || src1->ne[3] != dst->ne[3]) {
        return false;
    }

    return htp_kparams_solve_conv2d_unchecked(sess, op, kparams);
}

static bool htp_kparams_solve_conv2d_dw(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_conv2d_dw_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    const struct ggml_tensor * dst  = op;

    if ((src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_F32) ||
        src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }

    if (src0->ne[2] != 1 || src0->ne[3] != src1->ne[2]) {
        return false;
    }

    if (src0->ne[0] * src0->ne[1] > 64) {
        return false;
    }

    const int32_t s0 = ggml_get_op_params_i32(op, 0);
    const int32_t s1 = ggml_get_op_params_i32(op, 1);
    const int32_t p0 = ggml_get_op_params_i32(op, 2);
    const int32_t p1 = ggml_get_op_params_i32(op, 3);
    const int32_t d0 = ggml_get_op_params_i32(op, 4);
    const int32_t d1 = ggml_get_op_params_i32(op, 5);

    if (s0 <= 0 || s1 <= 0 || d0 <= 0 || d1 <= 0) {
        return false;
    }

    const int64_t ow = (src1->ne[0] + 2 * p0 - d0 * (src0->ne[0] - 1) - 1) / s0 + 1;
    const int64_t oh = (src1->ne[1] + 2 * p1 - d1 * (src0->ne[1] - 1) - 1) / s1 + 1;
    if (ow != dst->ne[0] || oh != dst->ne[1] || dst->ne[2] != src1->ne[2] || dst->ne[3] != src1->ne[3]) {
        return false;
    }

    const bool cwhn = ggml_is_contiguous_channels(src1);
    if (!cwhn && !ggml_is_contiguous(src1)) {
        return false;
    }

    if (!cwhn && (d0 != 1 || (s0 != 1 && s0 != 2))) {
        return false;
    }

    const uint32_t c  = (uint32_t) src1->ne[2];
    const uint32_t n  = (uint32_t) src1->ne[3];
    const uint32_t w  = (uint32_t) src1->ne[0];
    const uint32_t h  = (uint32_t) src1->ne[1];
    const uint32_t kw = (uint32_t) src0->ne[0];
    const uint32_t kh = (uint32_t) src0->ne[1];
    const uint32_t ow_u = (uint32_t) ow;
    const uint32_t oh_u = (uint32_t) oh;

    const uint32_t row_src_bytes = cwhn
        ? (w * c * (uint32_t) sizeof(float))
        : (w * (uint32_t) sizeof(float));
    const uint32_t row_dst_bytes = cwhn
        ? (ow_u * c * (uint32_t) sizeof(float))
        : (ow_u * (uint32_t) sizeof(float));

    uint8_t kernel_type = HTP_CONV2D_DW_KERNEL_UNSUPPORTED;
    if (cwhn) {
        kernel_type = HTP_CONV2D_DW_KERNEL_CWHN;
    } else if ((w & 31) == 0 && kw == 3 && kh == 3 && p0 == 1 && p1 == 1 && d0 == 1 && d1 == 1 && s0 == 1 && s1 == 1) {
        kernel_type = HTP_CONV2D_DW_KERNEL_WHCN_S1_K3X3;
    } else if ((w & 31) == 0 && kw == 3 && kh == 3 && p0 == 1 && p1 == 1 && d0 == 1 && d1 == 1 && s0 == 2 && s1 == 2) {
        if (w == 32 && ow_u == 16) {
            kernel_type = HTP_CONV2D_DW_KERNEL_WHCN_S2_K3X3_W32;
        } else if (w == 64 && ow_u == 32) {
            kernel_type = HTP_CONV2D_DW_KERNEL_WHCN_S2_K3X3_W64;
        } else {
            kernel_type = HTP_CONV2D_DW_KERNEL_WHCN_S2_K3X3;
        }
    } else if (s0 == 1) {
        kernel_type = HTP_CONV2D_DW_KERNEL_WHCN_S1;
    } else {
        kernel_type = HTP_CONV2D_DW_KERNEL_WHCN_S2;
    }

    const bool     fast_k3x3      = kernel_type >= HTP_CONV2D_DW_KERNEL_WHCN_S1_K3X3;
    const uint32_t pad_rows       = fast_k3x3 ? 4 : 0;
    const uint32_t pad_top_stride = fast_k3x3 ? w : 0;

    const size_t vtcm_budget = (sess && htp_session_vtcm_size(sess) > 0) ? htp_session_vtcm_size(sess) : 0;
    if (vtcm_budget == 0) {
        return false;
    }

    const uint32_t w_size = (uint32_t) (kw * kh * c * ggml_type_size(src0->type));

    uint32_t max_hvx_sess = (uint32_t) htp_session_n_hvx(sess);
    uint32_t oh_chunk = oh_u;

    uint32_t n_hvx = max_hvx_sess;
    struct htp_conv2d_dw_vtcm_layout layout;

    while (true) {
        const uint32_t max_ih_chunk = (std::min)(h, (oh_chunk - 1) * (uint32_t) s1 + (kh - 1) * (uint32_t) d1 + 1);
        const uint32_t max_src_bytes = (max_ih_chunk + pad_rows) * row_src_bytes + 128;
        const uint32_t max_dst_bytes = oh_chunk * row_dst_bytes + 128;

        htp_conv2d_dw_vtcm_layout_build(&layout, max_src_bytes, max_dst_bytes, w_size, n_hvx);

        if (layout.total_bytes <= vtcm_budget && layout.total_bytes > 0) {
            break;
        }

        if (oh_chunk > 1) {
            oh_chunk = (oh_chunk + 1) / 2;
        } else if (n_hvx > 1) {
            n_hvx--;
        } else {
            return false;
        }
    }

    const uint32_t n_chunks = (oh_u + oh_chunk - 1) / oh_chunk;
    const uint32_t total_tasks = cwhn ? (n * n_chunks) : (c * n * n_chunks);
    n_hvx = (std::min)(n_hvx, total_tasks);
    if (n_hvx == 0) {
        n_hvx = 1;
    }

    const uint32_t max_ih_chunk = (std::min)(h, (oh_chunk - 1) * (uint32_t) s1 + (kh - 1) * (uint32_t) d1 + 1);
    const uint32_t max_src_bytes = (max_ih_chunk + pad_rows) * row_src_bytes + 128;
    const uint32_t max_dst_bytes = oh_chunk * row_dst_bytes + 128;
    htp_conv2d_dw_vtcm_layout_build(&layout, max_src_bytes, max_dst_bytes, w_size, n_hvx);

    kparams->kernel_type    = kernel_type;
    kparams->n_hvx          = (uint8_t) n_hvx;
    kparams->cwhn           = cwhn ? 1 : 0;
    kparams->is_f16         = (src0->type == GGML_TYPE_F16) ? 1 : 0;
    kparams->total_tasks    = total_tasks;
    kparams->vtcm_size      = (uint32_t) layout.total_bytes;
    kparams->w              = w;
    kparams->h              = h;
    kparams->c              = c;
    kparams->n              = n;
    kparams->kw             = kw;
    kparams->kh             = kh;
    kparams->ow             = ow_u;
    kparams->oh             = oh_u;
    kparams->s0             = s0;
    kparams->s1             = s1;
    kparams->p0             = p0;
    kparams->p1             = p1;
    kparams->d0             = d0;
    kparams->d1             = d1;
    kparams->oh_chunk       = oh_chunk;
    kparams->n_chunks       = n_chunks;
    kparams->row_src_bytes  = row_src_bytes;
    kparams->row_dst_bytes  = row_dst_bytes;
    kparams->pad_top_stride = pad_top_stride;
    kparams->div_c          = init_fastdiv_values(c);
    kparams->div_n_chunks   = init_fastdiv_values(n_chunks > 0 ? n_chunks : 1);

    return true;
}

static bool htp_kparams_solve_conv3d(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_conv2d_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    const struct ggml_tensor * dst  = op;

    if ((src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_F32) ||
        src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }

    const int32_t IC = ggml_get_op_params_i32(op, 9);
    const int32_t N  = ggml_get_op_params_i32(op, 10);
    const int32_t OC = ggml_get_op_params_i32(op, 11);
    if (IC <= 0 || N <= 0 || OC <= 0 || src0->ne[3] != (int64_t) IC * OC || src1->ne[3] != (int64_t) IC * N ||
        dst->ne[3] != (int64_t) OC * N) {
        return false;
    }

    for (int i = 0; i < 3; i++) {
        const int32_t s = ggml_get_op_params_i32(op, i);
        const int32_t p = ggml_get_op_params_i32(op, 3 + i);
        const int32_t d = ggml_get_op_params_i32(op, 6 + i);
        if (s <= 0 || d <= 0 || p < 0 || src0->ne[i] <= 0) {
            return false;
        }
        const int64_t o = (src1->ne[i] + 2 * p - d * (src0->ne[i] - 1) - 1) / s + 1;
        if (o != dst->ne[i]) {
            return false;
        }
    }

    const size_t es     = ggml_type_size(src0->type);
    const bool   w_rows = src0->nb[0] == es && src0->nb[1] == src0->ne[0] * es && src0->nb[2] == src0->ne[1] * src0->nb[1] &&
                          ((int64_t) IC * OC == 1 || src0->nb[3] == src0->ne[2] * src0->nb[2]);
    if (!w_rows || src1->nb[0] != sizeof(float) || dst->nb[2] != dst->ne[1] * dst->nb[1]) {
        return false;
    }

    const int64_t total_rows = dst->ne[1] * dst->ne[2] * dst->ne[3];
    if (total_rows > UINT32_MAX) {
        return false;
    }
    kparams->total_rows = (uint32_t) total_rows;
    kparams->n_hvx      = total_rows == 0 ? 1 : (std::min)((uint32_t) htp_session_n_hvx(sess), (uint32_t) total_rows);

    return htp_kparams_conv2d_tiled(sess, op, kparams);
}

static bool htp_dsv4_hc_pre_can_collapse(
    const struct ggml_tensor * x,
    const struct ggml_tensor * weights,
    const struct ggml_tensor * dst
) {
    if (!x || !weights || !dst) {
        return false;
    }
    if (x->type != GGML_TYPE_F32 || weights->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (x->nb[0] != sizeof(float) || weights->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) {
        return false;
    }
    if (x->ne[1] != 4 || dst->ne[0] != x->ne[0]) {
        return false;
    }

    const bool gated = ggml_get_op_params_i32(dst, 1) != 0;
    const int64_t x_tokens = x->ne[2] * x->ne[3];
    const int64_t d_tokens = dst->ne[1] * dst->ne[2] * dst->ne[3];
    const int64_t w_tokens = gated ? (weights->ne[2] * weights->ne[3]) : (weights->ne[1] * weights->ne[2] * weights->ne[3]);

    if (x_tokens != d_tokens || x_tokens != w_tokens) {
        return false;
    }

    if (x->ne[3] == 1 && dst->ne[2] == 1 && dst->ne[3] == 1 &&
        (gated ? (weights->ne[3] == 1) : (weights->ne[2] == 1 && weights->ne[3] == 1))) {
        return false;
    }

    if (x->ne[3] > 1 && x->nb[3] != x->ne[2] * x->nb[2]) return false;

    if (dst->ne[2] > 1 && dst->nb[2] != dst->ne[1] * dst->nb[1]) return false;
    if (dst->ne[3] > 1 && dst->nb[3] != dst->ne[2] * dst->nb[2]) return false;

    if (gated) {
        if (weights->ne[3] > 1 && weights->nb[3] != weights->ne[2] * weights->nb[2]) return false;
    } else {
        if (weights->ne[2] > 1 && weights->nb[2] != weights->ne[1] * weights->nb[1]) return false;
        if (weights->ne[3] > 1 && weights->nb[3] != weights->ne[2] * weights->nb[2]) return false;
    }

    return true;
}

static void htp_dsv4_hc_pre_collapse_tensors(
    const struct ggml_tensor * x,
    const struct ggml_tensor * weights,
    const struct ggml_tensor * dst,
    struct ggml_tensor * x_c,
    struct ggml_tensor * w_c,
    struct ggml_tensor * d_c
) {
    const int64_t n_tokens = x->ne[2] * x->ne[3];
    const bool gated = ggml_get_op_params_i32(dst, 1) != 0;

    *x_c = *x;
    x_c->ne[2] = n_tokens;
    x_c->ne[3] = 1;
    x_c->nb[3] = x_c->ne[2] * x_c->nb[2];

    *d_c = *dst;
    d_c->ne[1] = n_tokens;
    d_c->ne[2] = 1;
    d_c->ne[3] = 1;
    d_c->nb[2] = d_c->ne[1] * d_c->nb[1];
    d_c->nb[3] = d_c->nb[2];

    *w_c = *weights;
    if (gated) {
        w_c->ne[2] = n_tokens;
        w_c->ne[3] = 1;
        w_c->nb[3] = w_c->ne[2] * w_c->nb[2];
    } else {
        w_c->ne[1] = n_tokens;
        w_c->ne[2] = 1;
        w_c->ne[3] = 1;
        w_c->nb[2] = w_c->ne[1] * w_c->nb[1];
        w_c->nb[3] = w_c->nb[2];
    }
}

static bool htp_kparams_solve_dsv4_hc_pre_impl(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * x,
    const struct ggml_tensor * weights,
    const struct ggml_tensor * dst,
    struct htp_dsv4_hc_pre_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    if (x->type != GGML_TYPE_F32 || weights->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (x->ne[1] != 4 || x->ne[3] != 1) {
        return false;
    }
    if (x->ne[0] % HTP_DSV4_HC_CHUNK_ELEMS != 0) {
        return false;
    }
    if (dst->ne[0] != x->ne[0] || dst->ne[1] != x->ne[2] || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }
    if (x->nb[0] != sizeof(float) || weights->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) {
        return false;
    }
    if (ggml_is_permuted(x) || ggml_is_permuted(weights) || ggml_is_permuted(dst)) {
        return false;
    }

    const bool gated = ggml_get_op_params_i32(dst, 1) != 0;
    if (gated) {
        if (weights->ne[0] != x->ne[0] || weights->ne[1] != x->ne[1] || weights->ne[2] != x->ne[2] || weights->ne[3] != 1) {
            return false;
        }
    } else {
        if (weights->ne[0] != x->ne[1] || weights->ne[1] != x->ne[2] || weights->ne[2] != 1 || weights->ne[3] != 1) {
            return false;
        }
    }

    const uint32_t n_tokens = (uint32_t) x->ne[2];
    kparams->kernel_type    = gated ? HTP_DSV4_HC_PRE_KERNEL_GATED : HTP_DSV4_HC_PRE_KERNEL_PLAIN;

    kparams->n_chunks   = ((uint32_t) x->ne[0] + HTP_DSV4_HC_CHUNK_ELEMS - 1) / HTP_DSV4_HC_CHUNK_ELEMS;
    kparams->total_jobs = n_tokens * kparams->n_chunks;
    if (kparams->total_jobs == 0) {
        return true;
    }
    kparams->n_hvx        = (std::min)(htp_session_n_hvx(sess), kparams->total_jobs);
    kparams->jobs_per_hvx = (kparams->total_jobs + kparams->n_hvx - 1) / kparams->n_hvx;

    const size_t vtcm_budget = htp_session_vtcm_size(sess);
    const uint32_t n_rows    = gated ? HTP_DSV4_HC_PRE_GATED_ROWS : HTP_DSV4_HC_PRE_PLAIN_ROWS;
    uint32_t block_chunks    = (std::min)((uint32_t) HTP_DSV4_HC_MAX_CHUNKS, kparams->n_chunks);
    while (block_chunks > 16) {
        const uint32_t stride = block_chunks * 128;
        const uint32_t buf_sz = n_rows * stride;
        if (2 * buf_sz * kparams->n_hvx <= vtcm_budget) {
            break;
        }
        block_chunks /= 2;
    }

    kparams->dma_block_chunks = block_chunks;
    kparams->dma_row_stride   = block_chunks * 128;
    kparams->dma_buffer_size  = n_rows * kparams->dma_row_stride;
    kparams->vtcm_size        = 2 * kparams->dma_buffer_size * kparams->n_hvx;
    if (kparams->vtcm_size > vtcm_budget) {
        return false;
    }

    kparams->div_n_chunks  = init_fastdiv_values(kparams->n_chunks);
    kparams->div_n_hvx     = init_fastdiv_values(kparams->n_hvx);

    return true;
}

static inline bool htp_kparams_solve_dsv4_hc_pre(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_dsv4_hc_pre_kernel_params * kparams
) {
    if (htp_dsv4_hc_pre_can_collapse(op->src[0], op->src[1], op)) {
        struct ggml_tensor x_c, w_c, d_c;
        htp_dsv4_hc_pre_collapse_tensors(op->src[0], op->src[1], op, &x_c, &w_c, &d_c);
        return htp_kparams_solve_dsv4_hc_pre_impl(sess, &x_c, &w_c, &d_c, kparams);
    }
    return htp_kparams_solve_dsv4_hc_pre_impl(sess, op->src[0], op->src[1], op, kparams);
}

static bool htp_dsv4_hc_post_can_collapse(
    const struct ggml_tensor * x,
    const struct ggml_tensor * residual,
    const struct ggml_tensor * post,
    const struct ggml_tensor * comb,
    const struct ggml_tensor * dst
) {
    if (!x || !residual || !post || !dst) {
        return false;
    }
    if (x->type != GGML_TYPE_F32 || residual->type != GGML_TYPE_F32 || post->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (comb && comb->type != GGML_TYPE_F32) {
        return false;
    }
    if (x->nb[0] != sizeof(float) || residual->nb[0] != sizeof(float) || post->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) {
        return false;
    }
    if (comb && comb->nb[0] != sizeof(float)) {
        return false;
    }
    if (residual->ne[0] != x->ne[0] || residual->ne[1] != 4 || dst->ne[0] != x->ne[0] || dst->ne[1] != 4 || post->ne[0] != 4) {
        return false;
    }
    if (comb && (comb->ne[0] != 4 || comb->ne[1] != 4)) {
        return false;
    }

    const int64_t x_tokens = x->ne[1] * x->ne[2] * x->ne[3];
    const int64_t r_tokens = residual->ne[2] * residual->ne[3];
    const int64_t p_tokens = post->ne[1] * post->ne[2] * post->ne[3];
    const int64_t d_tokens = dst->ne[2] * dst->ne[3];
    if (x_tokens != r_tokens || x_tokens != p_tokens || x_tokens != d_tokens) {
        return false;
    }
    if (comb && (comb->ne[2] * comb->ne[3] != x_tokens)) {
        return false;
    }

    if (x->ne[2] == 1 && x->ne[3] == 1 &&
        residual->ne[3] == 1 &&
        post->ne[2] == 1 && post->ne[3] == 1 &&
        dst->ne[3] == 1 &&
        (!comb || comb->ne[3] == 1)) {
        return false;
    }

    if (x->ne[2] > 1 && x->nb[2] != x->ne[1] * x->nb[1]) return false;
    if (x->ne[3] > 1 && x->nb[3] != x->ne[2] * x->nb[2]) return false;

    if (residual->ne[3] > 1 && residual->nb[3] != residual->ne[2] * residual->nb[2]) return false;
    if (dst->ne[3] > 1 && dst->nb[3] != dst->ne[2] * dst->nb[2]) return false;

    if (post->ne[2] > 1 && post->nb[2] != post->ne[1] * post->nb[1]) return false;
    if (post->ne[3] > 1 && post->nb[3] != post->ne[2] * post->nb[2]) return false;

    if (comb && comb->ne[3] > 1 && comb->nb[3] != comb->ne[2] * comb->nb[2]) return false;

    return true;
}

static void htp_dsv4_hc_post_collapse_tensors(
    const struct ggml_tensor * x,
    const struct ggml_tensor * residual,
    const struct ggml_tensor * post,
    const struct ggml_tensor * comb,
    const struct ggml_tensor * dst,
    struct ggml_tensor * x_c,
    struct ggml_tensor * r_c,
    struct ggml_tensor * p_c,
    struct ggml_tensor * c_c,
    struct ggml_tensor * d_c
) {
    const int64_t n_tokens = x->ne[1] * x->ne[2] * x->ne[3];

    *x_c = *x;
    x_c->ne[1] = n_tokens;
    x_c->ne[2] = 1;
    x_c->ne[3] = 1;
    x_c->nb[2] = x_c->ne[1] * x_c->nb[1];
    x_c->nb[3] = x_c->nb[2];

    *r_c = *residual;
    r_c->ne[2] = n_tokens;
    r_c->ne[3] = 1;
    r_c->nb[3] = r_c->ne[2] * r_c->nb[2];

    *d_c = *dst;
    d_c->ne[2] = n_tokens;
    d_c->ne[3] = 1;
    d_c->nb[3] = d_c->ne[2] * d_c->nb[2];

    *p_c = *post;
    p_c->ne[1] = n_tokens;
    p_c->ne[2] = 1;
    p_c->ne[3] = 1;
    p_c->nb[2] = p_c->ne[1] * p_c->nb[1];
    p_c->nb[3] = p_c->nb[2];

    if (comb && c_c) {
        *c_c = *comb;
        c_c->ne[2] = n_tokens;
        c_c->ne[3] = 1;
        c_c->nb[3] = c_c->ne[2] * c_c->nb[2];
    }
}

static bool htp_kparams_solve_dsv4_hc_post_impl(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * x,
    const struct ggml_tensor * residual,
    const struct ggml_tensor * post,
    const struct ggml_tensor * comb,
    const struct ggml_tensor * dst,
    struct htp_dsv4_hc_post_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    if (x->type != GGML_TYPE_F32 || residual->type != GGML_TYPE_F32 || post->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (comb && comb->type != GGML_TYPE_F32) {
        return false;
    }
    if (x->ne[2] != 1 || x->ne[3] != 1) {
        return false;
    }
    if (x->ne[0] % HTP_DSV4_HC_CHUNK_ELEMS != 0) {
        return false;
    }
    if (residual->ne[0] != x->ne[0] || residual->ne[1] != 4 || residual->ne[2] != x->ne[1] || residual->ne[3] != 1) {
        return false;
    }
    if (post->ne[0] != 4 || post->ne[1] != x->ne[1] || post->ne[2] != 1 || post->ne[3] != 1) {
        return false;
    }
    if (comb && (comb->ne[0] != 4 || comb->ne[1] != 4 || comb->ne[2] != x->ne[1] || comb->ne[3] != 1)) {
        return false;
    }
    if (dst->ne[0] != x->ne[0] || dst->ne[1] != 4 || dst->ne[2] != x->ne[1] || dst->ne[3] != 1) {
        return false;
    }
    if (x->nb[0] != sizeof(float) || residual->nb[0] != sizeof(float) || post->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) {
        return false;
    }
    if (comb && comb->nb[0] != sizeof(float)) {
        return false;
    }
    if (ggml_is_permuted(x) || ggml_is_permuted(residual) || ggml_is_permuted(post) || ggml_is_permuted(dst) || (comb && ggml_is_permuted(comb))) {
        return false;
    }

    const uint32_t n_tokens = (uint32_t) x->ne[1];

    kparams->has_comb    = comb != nullptr;
    kparams->kernel_type = kparams->has_comb ? HTP_DSV4_HC_POST_KERNEL_COMB : HTP_DSV4_HC_POST_KERNEL_IDENTITY;
    kparams->n_chunks    = ((uint32_t) x->ne[0] + HTP_DSV4_HC_CHUNK_ELEMS - 1) / HTP_DSV4_HC_CHUNK_ELEMS;
    kparams->total_jobs  = n_tokens * kparams->n_chunks;
    if (kparams->total_jobs == 0) {
        return true;
    }
    kparams->n_hvx        = (std::min)(htp_session_n_hvx(sess), kparams->total_jobs);
    kparams->jobs_per_hvx = (kparams->total_jobs + kparams->n_hvx - 1) / kparams->n_hvx;

    const size_t vtcm_budget = htp_session_vtcm_size(sess);
    uint32_t block_chunks    = (std::min)((uint32_t) HTP_DSV4_HC_MAX_CHUNKS, kparams->n_chunks);
    while (block_chunks > 16) {
        const uint32_t stride = block_chunks * 128;
        const uint32_t buf_sz = HTP_DSV4_HC_POST_ROWS * stride;
        if (2 * buf_sz * kparams->n_hvx <= vtcm_budget) {
            break;
        }
        block_chunks /= 2;
    }

    kparams->dma_block_chunks = block_chunks;
    kparams->dma_row_stride   = block_chunks * 128;
    kparams->dma_buffer_size  = HTP_DSV4_HC_POST_ROWS * kparams->dma_row_stride;
    kparams->vtcm_size        = 2 * kparams->dma_buffer_size * kparams->n_hvx;
    if (kparams->vtcm_size > vtcm_budget) {
        return false;
    }

    kparams->div_n_chunks  = init_fastdiv_values(kparams->n_chunks);
    kparams->div_n_hvx     = init_fastdiv_values(kparams->n_hvx);

    return true;
}

static inline bool htp_kparams_solve_dsv4_hc_post(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_dsv4_hc_post_kernel_params * kparams
) {
    if (htp_dsv4_hc_post_can_collapse(op->src[0], op->src[1], op->src[2], op->src[3], op)) {
        struct ggml_tensor x_c, r_c, p_c, c_c, d_c;
        htp_dsv4_hc_post_collapse_tensors(op->src[0], op->src[1], op->src[2], op->src[3], op, &x_c, &r_c, &p_c, op->src[3] ? &c_c : nullptr, &d_c);
        return htp_kparams_solve_dsv4_hc_post_impl(sess, &x_c, &r_c, &p_c, op->src[3] ? &c_c : nullptr, &d_c, kparams);
    }
    return htp_kparams_solve_dsv4_hc_post_impl(sess, op->src[0], op->src[1], op->src[2], op->src[3], op, kparams);
}

static bool htp_lightning_indexer_can_collapse(
    const struct ggml_tensor * q,
    const struct ggml_tensor * k,
    const struct ggml_tensor * w,
    const struct ggml_tensor * m,
    const struct ggml_tensor * dst
) {
    if (!q || !k || !w || !m || !dst) {
        return false;
    }

    // 2D K normalization: ne[1] is n_kv, ne[2] is 1
    const bool can_collapse_k = (k->ne[1] > 1 && k->ne[2] == 1);

    // Stream-to-token collapse across q, w, dst (and m)
    bool can_collapse_stream = false;
    if (q->ne[3] > 1 && k->ne[3] == 1) {
        const bool q_ok = (q->nb[3] == (size_t) q->ne[2] * q->nb[2]);
        const bool dst_ok = (dst->ne[3] == q->ne[3] && dst->ne[2] == 1 && dst->ne[1] == q->ne[2] &&
                             dst->nb[3] == (size_t) dst->ne[1] * dst->nb[1]);
        const bool w_ok = (w->ne[3] == q->ne[3] && w->ne[2] == 1 && w->ne[1] == q->ne[2] &&
                           w->nb[3] == (size_t) w->ne[1] * w->nb[1]) ||
                          (w->ne[3] == 1 && w->ne[1] == q->ne[2] * q->ne[3]);
        const bool m_ok = (m->ne[3] == q->ne[3] && m->ne[2] == 1 && m->ne[1] == q->ne[2] &&
                           m->nb[3] == (size_t) m->ne[1] * m->nb[1]) ||
                          (m->ne[3] == 1 && m->ne[1] == q->ne[2] * q->ne[3]);
        can_collapse_stream = q_ok && dst_ok && w_ok && m_ok;
    }

    return can_collapse_k || can_collapse_stream;
}

static void htp_lightning_indexer_collapse_tensors(
    const struct ggml_tensor * q,
    const struct ggml_tensor * k,
    const struct ggml_tensor * w,
    const struct ggml_tensor * m,
    const struct ggml_tensor * dst,
    struct ggml_tensor * q_c,
    struct ggml_tensor * k_c,
    struct ggml_tensor * w_c,
    struct ggml_tensor * m_c,
    struct ggml_tensor * dst_c
) {
    *q_c   = *q;
    *k_c   = *k;
    *w_c   = *w;
    *m_c   = *m;
    *dst_c = *dst;

    if (k->ne[1] > 1 && k->ne[2] == 1) {
        k_c->ne[2] = k->ne[1];
        k_c->ne[1] = 1;
        k_c->nb[1] = k->nb[1];
        k_c->nb[2] = k->nb[1];
        k_c->nb[3] = k->nb[2];
    }

    if (q->ne[3] > 1 && k->ne[3] == 1) {
        const int64_t n_tokens_collapsed = (int64_t) q->ne[2] * q->ne[3];

        q_c->ne[2] = n_tokens_collapsed;
        q_c->ne[3] = 1;
        q_c->nb[3] = (size_t) q_c->ne[2] * q_c->nb[2];

        if (w->ne[3] == q->ne[3]) {
            w_c->ne[1] = n_tokens_collapsed;
            w_c->ne[3] = 1;
            w_c->nb[2] = (size_t) w_c->ne[1] * w_c->nb[1];
            w_c->nb[3] = w_c->nb[2];
        }

        dst_c->ne[1] = n_tokens_collapsed;
        dst_c->ne[3] = 1;
        dst_c->nb[2] = (size_t) dst_c->ne[1] * dst_c->nb[1];
        dst_c->nb[3] = dst_c->nb[2];

        if (m->ne[3] == q->ne[3] && m->ne[1] == q->ne[2]) {
            m_c->ne[1] = n_tokens_collapsed;
            m_c->ne[3] = 1;
            m_c->nb[2] = (size_t) m_c->ne[1] * m_c->nb[1];
            m_c->nb[3] = m_c->nb[2];
        }
    }
}

static bool htp_kparams_solve_lightning_indexer_impl(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * q,
    const struct ggml_tensor * k,
    const struct ggml_tensor * w,
    const struct ggml_tensor * m,
    const struct ggml_tensor * op,
    uint8_t flags,
    struct htp_lid_kernel_params * kparams
) {
    if (opt_li_select < 1) {
        return false;
    }

    if (!q || !k || !op) {
        return false;
    }
    const bool has_w = (flags & HTP_LID_FLAG_UNIT_WEIGHTS) == 0;
    const bool has_m = (flags & HTP_LID_FLAG_NO_MASK) == 0;
    if ((has_w && !w) || (has_m && !m)) {
        return false;
    }

    if (q->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
        return false;
    }
    if (k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_F16 && k->type != GGML_TYPE_Q8_0 && k->type != GGML_TYPE_Q4_0) {
        return false;
    }
    if (has_w && w->type != GGML_TYPE_F32) {
        return false;
    }
    if (has_m) {
        const enum ggml_type want_m_type = (flags & HTP_LID_FLAG_MASK_F32) ? GGML_TYPE_F32 : GGML_TYPE_F16;
        if (m->type != want_m_type) {
            return false;
        }
    }

    if (q->ne[0] % 32 != 0 ||
        !ggml_is_contiguous_rows(q) || !ggml_is_contiguous_rows(k) ||
        (has_w && !ggml_is_contiguous_rows(w)) || (has_m && !ggml_is_contiguous_rows(m)) ||
        !ggml_is_contiguous_rows(op)) {
        return false;
    }
    if (k->ne[0] != q->ne[0] || k->ne[1] != 1 || k->ne[3] != q->ne[3] ||
        op->ne[0] != k->ne[2] || op->ne[1] != q->ne[2] || op->ne[2] != 1 || op->ne[3] != q->ne[3]) {
        return false;
    }
    if (has_m && (m->ne[0] != k->ne[2] || m->ne[1] != q->ne[2] || m->ne[2] != 1 || m->ne[3] <= 0)) {
        return false;
    }

    const uint32_t n_kv_blocks = (k->ne[2] + HTP_LID_KV_BLOCK - 1) / HTP_LID_KV_BLOCK;
    if (n_kv_blocks == 0 || q->ne[1] <= 0 || q->ne[2] <= 0 || q->ne[3] <= 0) {
        return false;
    }

    const uint32_t D          = q->ne[0];
    const uint32_t n_head     = q->ne[1];
    const uint32_t n_tokens   = q->ne[2];
    const size_t   k_row_size = ggml_row_size(k->type, D);

    memset(kparams, 0, sizeof(*kparams));
    kparams->flags      = flags;
    kparams->k_row_size = (uint32_t) k_row_size;
    kparams->div_n_head = init_fastdiv_values(n_head);
    kparams->div_m_ne3  = init_fastdiv_values(has_m ? (uint32_t) m->ne[3] : 1u);

    if (opt_li_select >= 2 && htp_session_n_hmx(sess) > 0 && D % HMX_FP16_TILE_N_COLS == 0) {
        const uint32_t n_hvx     = htp_session_n_hvx(sess);
        const uint32_t n_stream  = q->ne[3];
        const uint32_t n_dot     = D / HMX_FP16_TILE_N_COLS;

        auto vtcm_usage = [&](uint32_t n_tok, uint32_t kv_block, uint32_t n_qsets) {
            return htp_lid_hmx_compute_vtcm_usage_ex(D, n_head, n_tok, kv_block, n_qsets, n_hvx, k_row_size, flags);
        };

        uint32_t n_tok = (std::min)(n_tokens, (uint32_t) HTP_LID_HMX_TOKENS_MAX);
        while (n_tok > 32 && vtcm_usage(n_tok, 64, 1) > htp_session_vtcm_size(sess)) {
            n_tok /= 2;
        }

        uint32_t n_qsets = n_tok == n_tokens ? (std::min)(n_stream, (uint32_t) HTP_LID_HMX_MAX_QSETS) : 1;
        while (n_qsets > 1 && vtcm_usage(n_tok, 64, n_qsets) > htp_session_vtcm_size(sess)) {
            n_qsets /= 2;
        }

        uint32_t n_qbuf = 1;
        if (n_qsets == 1 && n_head >= 16 && n_stream * ((n_tokens + n_tok - 1) / n_tok) > 1) {
            uint32_t nt2 = n_tok;
            while (nt2 > 32 && vtcm_usage(nt2, 64, 2) > htp_session_vtcm_size(sess)) {
                nt2 /= 2;
            }
            const size_t q_bytes = (size_t) nt2 * n_head * D * sizeof(float);
            const size_t k_bytes = (size_t) k->ne[2] * ggml_row_size(k->type, D);
            if (vtcm_usage(nt2, 64, 2) <= htp_session_vtcm_size(sess) && q_bytes >= k_bytes) {
                n_tok  = nt2;
                n_qbuf = 2;
            }
        }

        const uint32_t n_ch   = (n_tok * n_head + 31) / 32;
        const uint32_t kv_seg = hex_round_up(k->ne[2], 64);
        const uint32_t n_rows = n_qsets * kv_seg;
        const uint32_t bc_max = n_rows <= 512 ? n_rows : (std::max)(256u, n_rows / 4);
        uint32_t kv_block = 64;
        while (kv_block < HTP_LID_HMX_KV_BLOCK_MAX && kv_block < bc_max && (kv_block / 32) * n_ch * (n_dot + 1) < 256 &&
               vtcm_usage(n_tok, kv_block * 2, n_qsets * n_qbuf) <= htp_session_vtcm_size(sess)) {
            kv_block *= 2;
        }

        const size_t vtcm_size = vtcm_usage(n_tok, kv_block, n_qsets * n_qbuf);
        if (vtcm_size <= htp_session_vtcm_size(sess)) {
            const uint32_t n_tt = (n_tokens + n_tok - 1) / n_tok;
            kparams->kernel_type       = HTP_LID_KERNEL_HMX;
            kparams->n_hvx             = n_hvx;
            kparams->n_tokens_tile     = n_tok;
            kparams->n_kv_blocks       = (n_rows + kv_block - 1) / kv_block;
            kparams->blocks_per_hvx    = 0;
            kparams->kv_block          = kv_block;
            kparams->n_qsets           = n_qsets;
            kparams->n_qbuf            = n_qbuf;
            kparams->kv_seg            = kv_seg;
            kparams->n_tt              = n_tt;
            kparams->vtcm_size         = (uint32_t) vtcm_size;
            kparams->div_kv_seg        = init_fastdiv_values(kv_seg);
            kparams->div_n_tt          = init_fastdiv_values(n_tt);
            kparams->div_n_ch          = init_fastdiv_values(n_ch);
            return true;
        }
    }

    const uint32_t n_hvx = (std::min)(htp_session_n_hvx(sess), n_kv_blocks);
    uint32_t n_tok = (std::min)((uint32_t) q->ne[2], (uint32_t) HTP_LID_TOKENS_MAX);
    while (n_tok > 1 && htp_lid_compute_vtcm_usage_ex(D, n_head, n_tok, n_hvx, k_row_size, flags) > htp_session_vtcm_size(sess)) {
        n_tok /= 2;
    }

    const size_t vtcm_size = htp_lid_compute_vtcm_usage_ex(D, n_head, n_tok, n_hvx, k_row_size, flags);
    if (vtcm_size > htp_session_vtcm_size(sess)) {
        return false;
    }

    kparams->kernel_type       = HTP_LID_KERNEL_HVX;
    kparams->n_hvx             = n_hvx;
    kparams->n_tokens_tile     = n_tok;
    kparams->n_kv_blocks       = n_kv_blocks;
    kparams->blocks_per_hvx    = (n_kv_blocks + n_hvx - 1) / n_hvx;
    kparams->kv_block          = HTP_LID_KV_BLOCK;
    kparams->n_qsets           = 1;
    kparams->n_qbuf            = 1;
    kparams->kv_seg            = 0;
    kparams->n_tt              = 0;
    kparams->vtcm_size         = (uint32_t) vtcm_size;

    return true;
}

bool htp_kparams_solve_lightning_indexer_ex(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * q,
    const struct ggml_tensor * k,
    const struct ggml_tensor * w,
    const struct ggml_tensor * m,
    const struct ggml_tensor * dst,
    uint8_t flags,
    struct htp_lid_kernel_params * kparams
) {
    return htp_kparams_solve_lightning_indexer_impl(sess, q, k, w, m, dst, flags, kparams);
}

static bool htp_kparams_solve_lightning_indexer(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_lid_kernel_params * kparams
) {
    if (htp_lightning_indexer_can_collapse(op->src[0], op->src[1], op->src[2], op->src[3], op)) {
        struct ggml_tensor q_c, k_c, w_c, m_c, d_c;
        htp_lightning_indexer_collapse_tensors(op->src[0], op->src[1], op->src[2], op->src[3], op,
                                               &q_c, &k_c, &w_c, &m_c, &d_c);
        return htp_kparams_solve_lightning_indexer_impl(sess, &q_c, &k_c, &w_c, &m_c, &d_c, 0, kparams);
    }
    return htp_kparams_solve_lightning_indexer_impl(sess, op->src[0], op->src[1], op->src[2], op->src[3], op, 0, kparams);
}

bool htp_kparams_solve_get_rows_mean_pool(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst,
    uint32_t pool_ratio,
    float pool_scale,
    struct htp_get_rows_kernel_params * kparams
) {
    if (!src0 || !src1 || !dst || !kparams) {
        return false;
    }
    if (htp_session_mdev_count(sess) > 1) {
        return false;
    }
    if (ggml_hexagon_tensor_is_tiled(src0) || ggml_hexagon_tensor_has_tiled_base(src0)) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 || (src1->type != GGML_TYPE_I32 && src1->type != GGML_TYPE_I64)) {
        return false;
    }
    switch (src0->type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_IQ2_NL:
        case GGML_TYPE_IQ3_NL:
        case GGML_TYPE_IQ2_NL_G16:
        case GGML_TYPE_IQ3_NL_G16:
        case GGML_TYPE_IQ5_NL_G16:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
            break;
        default:
            return false;
    }
    if (pool_ratio == 0 || pool_ratio > HTP_QSA_POOL_MAX_R) {
        return false;
    }
    if (src0->ne[0] <= 0 || src0->ne[1] <= 0 || src0->ne[2] <= 0 || src0->ne[3] != 1 ||
        src1->ne[0] <= 0 || src1->ne[1] <= 0 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
        (src1->ne[0] % pool_ratio) != 0) {
        return false;
    }
    const size_t src0_row_size = htp_tensor_get_row_size((int) src0->type, (uint32_t) src0->ne[0]);
    if (src0_row_size == 0 || !ggml_is_contiguous_rows(src0) || src0->nb[1] < src0_row_size) {
        return false;
    }
    if (!ggml_is_contiguous_rows(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }
    const uint32_t blocks_per_stream = (uint32_t) (src1->ne[0] / pool_ratio);
    const uint32_t total_blocks      = blocks_per_stream * (uint32_t) src1->ne[1];
    if (total_blocks == 0 || dst->ne[0] != src0->ne[0] ||
        (uint64_t) dst->ne[1] * (uint64_t) dst->ne[2] * (uint64_t) dst->ne[3] != (uint64_t) total_blocks) {
        return false;
    }

    const size_t   vtcm_budget = htp_session_vtcm_size(sess);
    const uint32_t max_hvx     = htp_session_n_hvx(sess);
    uint32_t       n_hvx       = (std::min)(max_hvx, total_blocks);
    struct htp_get_rows_mean_pool_vtcm_layout layout;
    while (n_hvx > 1) {
        htp_get_rows_mean_pool_vtcm_layout_build(&layout, (int) src0->type, (uint32_t) src0->ne[0], pool_ratio, (int) src1->type, n_hvx);
        if (layout.total_bytes <= vtcm_budget) {
            break;
        }
        n_hvx--;
    }
    htp_get_rows_mean_pool_vtcm_layout_build(&layout, (int) src0->type, (uint32_t) src0->ne[0], pool_ratio, (int) src1->type, n_hvx);
    if (n_hvx == 0 || layout.total_bytes == 0 || layout.total_bytes > vtcm_budget) {
        return false;
    }

    memset(kparams, 0, sizeof(*kparams));
    kparams->kernel_type = HTP_GET_ROWS_KERNEL_MEAN_POOL;
    kparams->n_hvx       = n_hvx;
    kparams->total_tasks = total_blocks;
    kparams->vtcm_size   = (uint32_t) layout.total_bytes;
    kparams->div_ne10    = init_fastdiv_values(blocks_per_stream);
    kparams->div_ne02    = init_fastdiv_values((uint32_t) src0->ne[2]);
    kparams->pool_ratio  = pool_ratio;
    kparams->pool_scale  = pool_scale;
    return true;
}

bool htp_kparams_solve_get_rows_transpose(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst,
    struct htp_get_rows_kernel_params * kparams
) {
    if (!src0 || !src1 || !dst || !kparams) {
        return false;
    }
    if (htp_session_mdev_count(sess) > 1) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst)) {
        return false;
    }
    if ((src1->type != GGML_TYPE_I32 && src1->type != GGML_TYPE_I64) || !ggml_is_contiguous_rows(src1)) {
        return false;
    }
    if (!ggml_is_contiguous_rows(src0)) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || dst->ne[3] != 1) {
        return false;
    }

    const int64_t D  = src0->ne[0];
    const int64_t N0 = dst->ne[0];
    const int64_t B  = dst->ne[2];
    if (D <= 0 || (D & 31) != 0 || src0->ne[1] <= 0 ||
        N0 <= 0 || (N0 & 31) != 0 || dst->ne[1] != D || B <= 0) {
        return false;
    }
    const size_t max_2d_stride = (opt_arch >= 75) ? 0x00FFFFFFu : 0xFFFFu;
    if (dst->nb[1] > max_2d_stride) {
        return false;
    }
    const int64_t total_tasks64 = N0 * B;
    if (total_tasks64 <= 0 || total_tasks64 > UINT32_MAX || total_tasks64 != ggml_nelements(src1)) {
        return false;
    }

    const bool tiled = ggml_hexagon_tensor_is_tiled(src0);
    if (!tiled && ggml_hexagon_tensor_has_tiled_base(src0)) {
        return false;
    }
    const int  wtype = (tiled && (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16)) ? GGML_TYPE_F16 : src0->type;
    if (tiled) {
        if (wtype != GGML_TYPE_F16  && wtype != GGML_TYPE_Q1_0 && wtype != GGML_TYPE_Q2_0 &&
            wtype != GGML_TYPE_IQ2_NL && wtype != GGML_TYPE_IQ3_NL &&
            wtype != GGML_TYPE_IQ2_NL_G16 && wtype != GGML_TYPE_IQ3_NL_G16 && wtype != GGML_TYPE_IQ5_NL_G16 &&
            wtype != GGML_TYPE_Q8_0 && wtype != GGML_TYPE_Q4_0 && wtype != GGML_TYPE_IQ4_NL &&
            wtype != GGML_TYPE_Q5_0 && wtype != GGML_TYPE_Q5_1 &&
            wtype != GGML_TYPE_Q4_K && wtype != GGML_TYPE_Q5_K && wtype != GGML_TYPE_Q6_K) {
            return false;
        }
    } else {
        if (wtype != GGML_TYPE_F32  && wtype != GGML_TYPE_F16  && wtype != GGML_TYPE_BF16 &&
            wtype != GGML_TYPE_Q1_0 && wtype != GGML_TYPE_Q2_0 &&
            wtype != GGML_TYPE_IQ2_NL && wtype != GGML_TYPE_IQ3_NL &&
            wtype != GGML_TYPE_IQ2_NL_G16 && wtype != GGML_TYPE_IQ3_NL_G16 && wtype != GGML_TYPE_IQ5_NL_G16 &&
            wtype != GGML_TYPE_Q8_0 &&
            wtype != GGML_TYPE_Q4_0 && wtype != GGML_TYPE_IQ4_NL && wtype != GGML_TYPE_Q4_K &&
            wtype != GGML_TYPE_Q5_0 && wtype != GGML_TYPE_Q5_1 &&
            wtype != GGML_TYPE_Q5_K && wtype != GGML_TYPE_Q6_K) {
            return false;
        }
    }

    const size_t   vtcm_budget = htp_session_vtcm_size(sess);
    const uint32_t max_hvx     = htp_session_n_hvx(sess);
    const uint32_t total_tasks = (uint32_t) total_tasks64;

    static const uint32_t kCandMTiles[] = { 128u, 64u, 32u };
    uint32_t best_m_tile = 0u;
    uint32_t best_n_hvx  = 0u;
    size_t   best_vtcm   = 0u;

    // Prefer largest m_tile that keeps all HVX threads busy (total_tiles >= max_hvx) and fits VTCM.
    for (uint32_t pass = 0u; pass < 2u && best_m_tile == 0u; ++pass) {
        for (uint32_t mt : kCandMTiles) {
            if ((N0 % mt) != 0) {
                continue;
            }
            const uint32_t n_m_per_b   = (uint32_t) (N0 / mt);
            const uint32_t total_tiles = n_m_per_b * (uint32_t) B;
            if (pass == 0u && total_tiles < max_hvx) {
                continue;
            }
            uint32_t nth = (std::min)(max_hvx, total_tiles);
            struct htp_get_rows_transpose_vtcm_layout L;
            if (pass == 0u) {
                htp_get_rows_transpose_vtcm_layout_build(&L, wtype, tiled, (uint32_t) D, total_tasks, (int) src1->type, mt, nth);
                if (L.total_bytes <= vtcm_budget) {
                    best_m_tile = mt;
                    best_n_hvx  = nth;
                    best_vtcm   = L.total_bytes;
                    break;
                }
            } else {
                while (nth > 1u) {
                    htp_get_rows_transpose_vtcm_layout_build(&L, wtype, tiled, (uint32_t) D, total_tasks, (int) src1->type, mt, nth);
                    if (L.total_bytes <= vtcm_budget) {
                        break;
                    }
                    nth--;
                }
                htp_get_rows_transpose_vtcm_layout_build(&L, wtype, tiled, (uint32_t) D, total_tasks, (int) src1->type, mt, nth);
                if (nth > 0u && L.total_bytes <= vtcm_budget) {
                    best_m_tile = mt;
                    best_n_hvx  = nth;
                    best_vtcm   = L.total_bytes;
                    break;
                }
            }
        }
    }

    if (best_m_tile == 0u || best_n_hvx == 0u || best_vtcm == 0u || best_vtcm > vtcm_budget) {
        return false;
    }

    memset(kparams, 0, sizeof(*kparams));
    kparams->kernel_type = HTP_GET_ROWS_KERNEL_TRANSPOSE;
    kparams->flags       = tiled ? HTP_GET_ROWS_FLAG_TRANSPOSE_TILED : 0u;
    kparams->n_hvx       = best_n_hvx;
    kparams->total_tasks = total_tasks;
    kparams->vtcm_size   = (uint32_t) best_vtcm;
    kparams->pool_ratio  = best_m_tile;
    kparams->div_ne10    = init_fastdiv_values((uint32_t) (N0 / best_m_tile));
    return true;
}

bool htp_kparams_solve_get_rows_head_split_f16(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * src_tail,
    const struct ggml_tensor * dst,
    struct htp_get_rows_kernel_params * kparams
) {
    if (!src0 || !src1 || !dst || !kparams) {
        return false;
    }
    if (htp_session_mdev_count(sess) > 1) {
        return false;
    }
    if (ggml_hexagon_tensor_is_tiled(src0)) {
        return false;
    }
    if (src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_Q8_0) {
        return false;
    }
    if (src1->type != GGML_TYPE_I32 && src1->type != GGML_TYPE_I64) {
        return false;
    }
    const bool is_q8_out = (dst->type == GGML_TYPE_Q8_0 && src0->type == GGML_TYPE_Q8_0);
    if ((dst->type != GGML_TYPE_F16 && !is_q8_out) || !ggml_is_contiguous(dst)) {
        return false;
    }

    const int64_t D     = dst->ne[0];
    const int64_t N_tot = dst->ne[1];
    const int64_t H     = dst->ne[2];
    const int64_t N     = src1->ne[0];
    if (D <= 0 || (D & 31) != 0 || H <= 0 || H > (int64_t) HTP_GET_ROWS_HEAD_SPLIT_MAX_HEADS ||
        dst->ne[3] != 1 || N <= 0 || src1->ne[1] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    if (src0->ne[0] != D * H || src0->ne[1] <= 0 || src0->ne[2] != 1 || src0->ne[3] != 1) {
        return false;
    }
    if (src0->nb[0] != ggml_type_size(src0->type)) {
        return false;
    }
    const size_t src0_row_bytes = ggml_row_size(src0->type, src0->ne[0]);
    if (src0_row_bytes == 0 || src0->nb[1] < src0_row_bytes) {
        return false;
    }
    if (src1->nb[0] != ggml_type_size(src1->type)) {
        return false;
    }

    const int64_t B = src_tail ? src_tail->ne[1] : 0;
    if (src_tail != nullptr) {
        if (src_tail->type != dst->type || !ggml_is_contiguous(src_tail) ||
            src_tail->ne[0] != D || B <= 0 || src_tail->ne[2] != H || src_tail->ne[3] != 1) {
            return false;
        }
    }
    if (N + B != N_tot) {
        return false;
    }

    const size_t   vtcm_budget = htp_session_vtcm_size(sess);
    const uint32_t max_hvx     = htp_session_n_hvx(sess);
    const uint32_t total_tasks = (uint32_t) N;
    const uint32_t max_threads = (std::min)(max_hvx, (std::max)((uint32_t) N, (uint32_t) (src_tail ? H : 1)));

    static const uint32_t kCandChunks[] = { 64u, 32u, 16u, 8u, 4u, 2u, 1u };
    uint32_t best_chunk = 0u;
    uint32_t best_n_hvx = 0u;
    size_t   best_vtcm  = 0u;

    for (uint32_t pass = 0u; pass < 2u && best_chunk == 0u; ++pass) {
        for (uint32_t mc : kCandChunks) {
            if (pass == 0u && (uint32_t) N >= max_hvx && ((uint32_t) N + mc - 1u) / mc < max_hvx) {
                continue;
            }
            uint32_t nth = max_threads;
            if (nth == 0u) nth = 1u;
            struct htp_get_rows_head_split_vtcm_layout L;
            if (pass == 0u) {
                htp_get_rows_head_split_vtcm_layout_build_ex(
                    &L, (int) src0->type, (int) dst->type, (uint32_t) D, (uint32_t) H, total_tasks, (int) src1->type, mc, nth);
                if (L.total_bytes <= vtcm_budget) {
                    best_chunk = mc;
                    best_n_hvx = nth;
                    best_vtcm  = L.total_bytes;
                    break;
                }
            } else {
                while (nth > 1u) {
                    htp_get_rows_head_split_vtcm_layout_build_ex(
                        &L, (int) src0->type, (int) dst->type, (uint32_t) D, (uint32_t) H, total_tasks, (int) src1->type, mc, nth);
                    if (L.total_bytes <= vtcm_budget) {
                        break;
                    }
                    nth--;
                }
                htp_get_rows_head_split_vtcm_layout_build_ex(
                    &L, (int) src0->type, (int) dst->type, (uint32_t) D, (uint32_t) H, total_tasks, (int) src1->type, mc, nth);
                if (nth > 0u && L.total_bytes <= vtcm_budget) {
                    best_chunk = mc;
                    best_n_hvx = nth;
                    best_vtcm  = L.total_bytes;
                    break;
                }
            }
        }
    }

    if (best_chunk == 0u || best_n_hvx == 0u || best_vtcm == 0u || best_vtcm > vtcm_budget) {
        return false;
    }

    memset(kparams, 0, sizeof(*kparams));
    kparams->kernel_type = is_q8_out ? HTP_GET_ROWS_KERNEL_HEAD_SPLIT_Q8_0 : HTP_GET_ROWS_KERNEL_HEAD_SPLIT_F16;
    kparams->flags       = (src_tail != nullptr) ? HTP_GET_ROWS_FLAG_HEAD_SPLIT_CONCAT : 0u;
    kparams->n_hvx       = best_n_hvx;
    kparams->total_tasks = total_tasks;
    kparams->vtcm_size   = (uint32_t) best_vtcm;
    kparams->pool_ratio  = best_chunk;
    return true;
}

bool htp_kparams_solve_get_rows_expand_add(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * score,
    const struct ggml_tensor * cell_blk,
    const struct ggml_tensor * mask,
    const struct ggml_tensor * dst,
    struct htp_get_rows_kernel_params * kparams
) {
    if (!score || !cell_blk || !mask || !dst || !kparams) {
        return false;
    }
    if (htp_session_mdev_count(sess) > 1) {
        return false;
    }
    if (score->type != GGML_TYPE_F32 || cell_blk->type != GGML_TYPE_I32 || dst->type != GGML_TYPE_F32 ||
        (mask->type != GGML_TYPE_F32 && mask->type != GGML_TYPE_F16)) {
        return false;
    }
    if (!ggml_is_contiguous_rows(score) || !ggml_is_contiguous_rows(cell_blk) ||
        !ggml_is_contiguous_rows(mask)  || !ggml_is_contiguous_rows(dst)) {
        return false;
    }
    const int64_t n_blk    = score->ne[0];
    const int64_t n_tps    = score->ne[1];
    const int64_t n_stream = score->ne[2];
    const int64_t n_kv     = dst->ne[0];
    if (n_blk <= 0 || n_tps <= 0 || n_stream <= 0 || n_kv <= 0 ||
        score->ne[3] != 1 || cell_blk->ne[2] != 1 || cell_blk->ne[3] != 1 ||
        mask->ne[3] != 1 || dst->ne[3] != 1 ||
        cell_blk->ne[0] != n_kv || cell_blk->ne[1] != n_stream ||
        mask->ne[0] != n_kv || mask->ne[1] != n_tps || mask->ne[2] != n_stream ||
        dst->ne[1]  != n_tps || dst->ne[2]  != n_stream) {
        return false;
    }

    const size_t   vtcm_budget  = htp_session_vtcm_size(sess);
    const uint32_t max_hvx      = htp_session_n_hvx(sess);
    const uint32_t n_rows       = (uint32_t) (n_tps * n_stream);

    struct htp_get_rows_expand_add_vtcm_layout layout;
    uint32_t parallel_rows = 0;
    uint32_t n_hvx         = 0;
    uint32_t chunk_elems   = HTP_QSA_EXPAND_CHUNK;

    // Mode 1 (row-parallel with shared VTCM cblk tile): use when n_tps >= max_hvx (prefill / large batch)
    // so every HVX core gets full rows while cblk is DMA'd from DDR only once per stream/tile.
    if ((uint32_t) n_tps >= max_hvx) {
        chunk_elems = HTP_QSA_EXPAND_CHUNK;
        uint32_t nh = (std::min)(max_hvx, (uint32_t) n_tps);
        while (nh > 1) {
            htp_get_rows_expand_add_vtcm_layout_build(
                &layout, (uint32_t) n_blk, (uint32_t) n_tps, (uint32_t) n_kv, (int) mask->type, chunk_elems, 1u, nh);
            if (layout.total_bytes <= vtcm_budget) {
                break;
            }
            nh--;
        }
        htp_get_rows_expand_add_vtcm_layout_build(
            &layout, (uint32_t) n_blk, (uint32_t) n_tps, (uint32_t) n_kv, (int) mask->type, chunk_elems, 1u, nh);
        if (nh >= 2 && layout.total_bytes <= vtcm_budget) {
            parallel_rows = 1u;
            n_hvx         = nh;
        }
    }

    // Mode 0 (chunk-parallel across all HVX cores with batched score rows sharing one cblk DMA per chunk):
    // optimal for decode (n_tps == 1) and speculative verify (n_tps = 2..6). Use smaller chunk_elems
    // at <=16K so each HVX thread gets >= 2..4 chunks for full 3-way DMA double-buffering overlap.
    if (n_hvx == 0) {
        chunk_elems = (n_kv <= 16384) ? HTP_QSA_EXPAND_CHUNK_SMALL : HTP_QSA_EXPAND_CHUNK_MED;
        const uint32_t chunks_total = (uint32_t) ((n_kv + chunk_elems - 1) / chunk_elems);
        uint32_t nh = (std::min)(max_hvx, chunks_total);
        while (nh > 1) {
            htp_get_rows_expand_add_vtcm_layout_build(
                &layout, (uint32_t) n_blk, (uint32_t) n_tps, (uint32_t) n_kv, (int) mask->type, chunk_elems, 0u, nh);
            if (layout.total_bytes <= vtcm_budget) {
                break;
            }
            nh--;
        }
        htp_get_rows_expand_add_vtcm_layout_build(
            &layout, (uint32_t) n_blk, (uint32_t) n_tps, (uint32_t) n_kv, (int) mask->type, chunk_elems, 0u, nh);
        if (nh == 0 || layout.total_bytes == 0 || layout.total_bytes > vtcm_budget) {
            return false;
        }
        parallel_rows = 0u;
        n_hvx         = nh;
    }

    memset(kparams, 0, sizeof(*kparams));
    kparams->kernel_type = HTP_GET_ROWS_KERNEL_EXPAND_ADD;
    kparams->flags       = parallel_rows ? HTP_GET_ROWS_FLAG_EXPAND_PAR_ROWS : 0u;
    kparams->n_hvx       = n_hvx;
    kparams->total_tasks = n_rows;
    kparams->vtcm_size   = (uint32_t) layout.total_bytes;
    kparams->div_ne10    = init_fastdiv_values((uint32_t) n_tps);
    kparams->pool_ratio  = chunk_elems;
    return true;
}
template <auto SolveFn>
static inline bool htp_kparams_invoke(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    void * kparams
) {
    using KParams = decltype(htp_kparams_type(SolveFn));
    KParams tmp;
    return SolveFn(sess, op, kparams ? (KParams *) kparams : &tmp);
}

void htp_opnode_collapse(const struct ggml_hexagon_session * sess, htp_opnode & node) {
    const uint32_t n_hvx = htp_session_n_hvx(sess);

    if (htp_op_is_unary(node.opcode) && htp_unary_is_elementwise(node.opcode)) {
        if (node.inputs.empty() || !node.inputs[0] || node.outputs.empty() || !node.outputs[0]) {
            return;
        }
        if (!ggml_are_same_shape(node.inputs[0], node.outputs[0])) {
            return;
        }
        // Preserve [1, M] shape on fuseable MUL_MAT-fed SIGMOID (e.g. shared_expert_gate)
        // so fuse_mul_mat_sigmoid() matches [1, M] and unlocks FFN_SWIGLU_SGATE fusion.
        if (node.opcode == HTP_OP_UNARY_SIGMOID &&
            node.inputs[0]->ne[0] == 1 && node.inputs[0]->ne[1] > 1 &&
            node.inputs[0]->ne[2] == 1 && node.inputs[0]->ne[3] == 1 &&
            ggml_hexagon_tensor_is_fuseable(node.inputs[0]) &&
            node.node && node.node->src[0] && node.node->src[0]->op == GGML_OP_MUL_MAT) {
            return;
        }
        const size_t elem_size = ggml_type_size(node.inputs[0]->type);
        struct ggml_tensor src0_c = *node.inputs[0];
        struct ggml_tensor dst_c  = *node.outputs[0];
        struct ggml_tensor * tensors[2] = { &src0_c, &dst_c };
        htp_collapse_dims(tensors, 2, elem_size, n_hvx);
        if (src0_c.ne[0] != node.inputs[0]->ne[0] || src0_c.ne[1] != node.inputs[0]->ne[1]) {
            node.inputs[0]  = node.add_dummy(src0_c);
            node.outputs[0] = node.add_dummy(dst_c);
        }
        return;
    }

    if (htp_op_is_glu(node.opcode)) {
        if (node.inputs.size() < 2 || !node.inputs[0] || !node.inputs[1] || node.outputs.empty() || !node.outputs[0]) {
            return;
        }
        if (!ggml_are_same_shape(node.inputs[0], node.outputs[0]) ||
            !ggml_are_same_shape(node.inputs[1], node.outputs[0])) {
            return;
        }
        const size_t elem_size = ggml_type_size(node.inputs[0]->type);
        struct ggml_tensor src0_c = *node.inputs[0];
        struct ggml_tensor src1_c = *node.inputs[1];
        struct ggml_tensor dst_c  = *node.outputs[0];
        struct ggml_tensor * tensors[3] = { &src0_c, &src1_c, &dst_c };
        htp_collapse_dims(tensors, 3, elem_size, n_hvx);
        if (src0_c.ne[0] != node.inputs[0]->ne[0] || src0_c.ne[1] != node.inputs[0]->ne[1]) {
            node.inputs[0]  = node.add_dummy(src0_c);
            node.inputs[1]  = node.add_dummy(src1_c);
            node.outputs[0] = node.add_dummy(dst_c);
        }
        return;
    }

    if (node.opcode == HTP_OP_MUL_MAT) {
        if (node.inputs.size() < 2 || !node.inputs[0] || !node.inputs[1] || node.outputs.empty() || !node.outputs[0]) {
            return;
        }
        const struct ggml_tensor * src0 = node.inputs[0];
        const struct ggml_tensor * src1 = node.inputs[1];
        const struct ggml_tensor * dst  = node.outputs[0];
        if (htp_matmul_can_collapse(src0, src1, dst)) {
            node.inputs[1]  = node.add_dummy(htp_tensor_collapse_rows(src1));
            node.outputs[0] = node.add_dummy(htp_tensor_collapse_rows(dst));
        }
        return;
    }

    if (node.opcode == HTP_OP_MUL_MAT_ADD) {
        if (node.inputs.size() < 2 || !node.inputs[0] || !node.inputs[1] || node.outputs.empty() || !node.outputs[0]) {
            return;
        }
        const struct ggml_tensor * src0 = node.inputs[0];
        const struct ggml_tensor * src1 = node.inputs[1];
        const struct ggml_tensor * src2 = node.inputs.size() > 2 ? node.inputs[2] : nullptr;
        const struct ggml_tensor * dst  = node.outputs[0];
        if (htp_matmul_add_can_collapse(src0, src1, src2, dst)) {
            node.inputs[1]  = node.add_dummy(htp_tensor_collapse_rows(src1));
            node.outputs[0] = node.add_dummy(htp_tensor_collapse_rows(dst));
            if (src2 && (src2->ne[1] * src2->ne[2] * src2->ne[3] > 1)) {
                node.inputs[2] = node.add_dummy(htp_tensor_collapse_rows(src2));
            }
        }
        return;
    }

    if (node.opcode == HTP_OP_UPSCALE) {
        if (node.inputs.empty() || !node.inputs[0] || node.outputs.empty() || !node.outputs[0]) {
            return;
        }
        const struct ggml_tensor * src0 = node.inputs[0];
        const struct ggml_tensor * dst  = node.outputs[0];

        if ((src0->ne[3] > 1 || dst->ne[3] > 1) &&
            src0->ne[2] == dst->ne[2] && src0->ne[3] == dst->ne[3] &&
            src0->nb[3] == (size_t) src0->ne[2] * src0->nb[2] &&
            dst->nb[3]  == (size_t) dst->ne[2]  * dst->nb[2]) {
            struct ggml_tensor src0_c = *src0;
            struct ggml_tensor dst_c  = *dst;
            src0_c.ne[2] *= src0_c.ne[3];
            src0_c.ne[3] = 1;
            src0_c.nb[3] = (size_t) src0_c.ne[2] * src0_c.nb[2];
            dst_c.ne[2]  *= dst_c.ne[3];
            dst_c.ne[3]  = 1;
            dst_c.nb[3]  = (size_t) dst_c.ne[2] * dst_c.nb[2];
            node.inputs[0]  = node.add_dummy(src0_c);
            node.outputs[0] = node.add_dummy(dst_c);
        }
        return;
    }

    if (node.opcode == HTP_OP_DSV4_HC_PRE) {
        if (node.inputs.size() < 2 || !node.inputs[0] || !node.inputs[1] || node.outputs.empty() || !node.outputs[0]) {
            return;
        }
        const struct ggml_tensor * x       = node.inputs[0];
        const struct ggml_tensor * weights = node.inputs[1];
        const struct ggml_tensor * dst     = node.outputs[0];

        if (htp_dsv4_hc_pre_can_collapse(x, weights, dst)) {
            struct ggml_tensor x_c, w_c, d_c;
            htp_dsv4_hc_pre_collapse_tensors(x, weights, dst, &x_c, &w_c, &d_c);
            node.inputs[0]  = node.add_dummy(x_c);
            node.inputs[1]  = node.add_dummy(w_c);
            node.outputs[0] = node.add_dummy(d_c);
        }
        return;
    }

    if (node.opcode == HTP_OP_DSV4_HC_POST) {
        if (node.inputs.size() < 3 || !node.inputs[0] || !node.inputs[1] || !node.inputs[2] || node.outputs.empty() || !node.outputs[0]) {
            return;
        }
        const struct ggml_tensor * x        = node.inputs[0];
        const struct ggml_tensor * residual = node.inputs[1];
        const struct ggml_tensor * post     = node.inputs[2];
        const struct ggml_tensor * comb     = node.inputs.size() > 3 ? node.inputs[3] : nullptr;
        const struct ggml_tensor * dst      = node.outputs[0];

        if (htp_dsv4_hc_post_can_collapse(x, residual, post, comb, dst)) {
            struct ggml_tensor x_c, r_c, p_c, c_c, d_c;
            htp_dsv4_hc_post_collapse_tensors(x, residual, post, comb, dst, &x_c, &r_c, &p_c, comb ? &c_c : nullptr, &d_c);
            node.inputs[0]  = node.add_dummy(x_c);
            node.inputs[1]  = node.add_dummy(r_c);
            node.inputs[2]  = node.add_dummy(p_c);
            if (comb) {
                node.inputs[3] = node.add_dummy(c_c);
            }
            node.outputs[0] = node.add_dummy(d_c);
        }
        return;
    }

    if (node.opcode == HTP_OP_LIGHTNING_INDEXER) {
        if (node.inputs.size() < 4 || !node.inputs[0] || !node.inputs[1] || !node.inputs[2] || !node.inputs[3] || node.outputs.empty() || !node.outputs[0]) {
            return;
        }
        const struct ggml_tensor * q   = node.inputs[0];
        const struct ggml_tensor * k   = node.inputs[1];
        const struct ggml_tensor * w   = node.inputs[2];
        const struct ggml_tensor * m   = node.inputs[3];
        const struct ggml_tensor * dst = node.outputs[0];

        if (htp_lightning_indexer_can_collapse(q, k, w, m, dst)) {
            struct ggml_tensor q_c, k_c, w_c, m_c, d_c;
            htp_lightning_indexer_collapse_tensors(q, k, w, m, dst, &q_c, &k_c, &w_c, &m_c, &d_c);
            node.inputs[0]  = node.add_dummy(q_c);
            node.inputs[1]  = node.add_dummy(k_c);
            node.inputs[2]  = node.add_dummy(w_c);
            node.inputs[3]  = node.add_dummy(m_c);
            node.outputs[0] = node.add_dummy(d_c);
        }
        return;
    }
}

bool htp_kparams_solve(
    const struct ggml_hexagon_session * sess,
    htp_opnode & node
) {
    htp_opnode_collapse(sess, node);

    const ggml_tensor * src0 = node.inputs.empty() ? nullptr : node.inputs[0];
    const ggml_tensor * src1 = node.inputs.size() > 1 ? node.inputs[1] : nullptr;
    const ggml_tensor * dst  = node.dst();

    if (htp_op_is_unary(node.opcode)) {
        return htp_kparams_solve_unary_impl(sess, node.opcode, src0, src1, dst, node.kparams<htp_unary_kernel_params>());
    }
    if (htp_op_is_glu(node.opcode)) {
        return htp_kparams_solve_unary_mul_glu(sess, node.opcode, src0, src1, dst, node.kparams<htp_glu_kernel_params>());
    }
    if (node.opcode == HTP_OP_MUL_MAT) {
        if (!htp_matmul_check_types(src0, src1, dst)) {
            return false;
        }
        return htp_kparams_solve_matmul_impl(sess, src0, src1, dst, 0, 0, node.kparams<htp_mm_kernel_params>());
    }
    if (node.opcode == HTP_OP_MUL_MAT_ADD) {
        const ggml_tensor * src2 = node.inputs.size() > 2 ? node.inputs[2] : nullptr;
        const size_t src2_size = src2 ? hex_round_up(ggml_nbytes(src2), 128) : 0;
        return htp_kparams_solve_matmul_impl(sess, src0, src1, dst, src2 ? src2->nb[1] : 0, src2_size, node.kparams<htp_mm_kernel_params>());
    }
    if (node.opcode == HTP_OP_UPSCALE) {
        return htp_kparams_solve_upscale(sess, src0, dst, node.kparams<htp_upscale_kernel_params>());
    }
    if (node.opcode == HTP_OP_DSV4_HC_PRE) {
        return htp_kparams_solve_dsv4_hc_pre_impl(sess, src0, src1, dst, node.kparams<htp_dsv4_hc_pre_kernel_params>());
    }
    if (node.opcode == HTP_OP_DSV4_HC_POST) {
        const ggml_tensor * src2 = node.inputs.size() > 2 ? node.inputs[2] : nullptr;
        const ggml_tensor * src3 = node.inputs.size() > 3 ? node.inputs[3] : nullptr;
        return htp_kparams_solve_dsv4_hc_post_impl(sess, src0, src1, src2, src3, dst, node.kparams<htp_dsv4_hc_post_kernel_params>());
    }
    if (node.opcode == HTP_OP_LIGHTNING_INDEXER) {
        const auto * kp = node.kparams<htp_lid_kernel_params>();
        const uint8_t flags = kp->flags;
        const ggml_tensor * w = (flags & HTP_LID_FLAG_UNIT_WEIGHTS) ? nullptr : (node.inputs.size() > 2 ? node.inputs[2] : nullptr);
        const ggml_tensor * m = (flags & HTP_LID_FLAG_NO_MASK) ? nullptr :
                                ((flags & HTP_LID_FLAG_UNIT_WEIGHTS) ? (node.inputs.size() > 2 ? node.inputs[2] : nullptr)
                                                                     : (node.inputs.size() > 3 ? node.inputs[3] : nullptr));
        return htp_kparams_solve_lightning_indexer_impl(sess, src0, src1, w, m, dst, flags, node.kparams<htp_lid_kernel_params>());
    }
    if (node.opcode == HTP_OP_TOP_K_MASK) {
        const ggml_tensor * src2 = node.inputs.size() > 2 ? node.inputs[2] : nullptr;
        const ggml_tensor * src3 = node.inputs.size() > 3 ? node.inputs[3] : nullptr;
        const ggml_tensor * src4 = node.inputs.size() > 4 ? node.inputs[4] : nullptr;
        const ggml_tensor * dst0 = node.outputs.empty() ? node.node : node.outputs[0];
        const bool block_pick    = (node.params[0] != 0);
        const bool emit_topk     = block_pick && node.outputs.size() > 1 && node.outputs[1] != nullptr;
        auto * kp                = node.kparams<htp_top_k_mask_kernel_params>();
        if (!htp_kparams_solve_top_k_mask(sess, src0, src1, src2, src3, src4, dst0, kp, block_pick)) {
            return false;
        }
        if (emit_topk) {
            if (htp_session_mdev_count(sess) > 1 || htp_session_tensor_is_extended(sess, node.outputs[1])) {
                return false;
            }
            kp->flags |= HTP_TOP_K_MASK_EMIT_TOPK;
        }
        return true;
    }

    return htp_kparams_solve(sess, node.node, node.kernel_params);
}

bool htp_kparams_solve(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    void * kparams
) {
    const htp_op_code opcode = htp_op_remap(op);
    if (htp_op_is_unary(opcode) || htp_op_is_glu(opcode) || opcode == HTP_OP_UPSCALE) {
        htp_opnode tmp(opcode, op);
        if (!htp_kparams_solve(sess, tmp)) {
            return false;
        }
        if (kparams) {
            memcpy(kparams, tmp.kernel_params, sizeof(tmp.kernel_params));
        }
        return true;
    }

    switch (opcode) {
        case HTP_OP_MUL_MAT:
        case HTP_OP_MUL_MAT_ID:
            return htp_kparams_invoke<htp_kparams_solve_matmul>(sess, op, kparams);

        case HTP_OP_MUL:
        case HTP_OP_ADD:
        case HTP_OP_ADD_ID:
        case HTP_OP_SUB:
        case HTP_OP_DIV:
            return htp_kparams_invoke<htp_kparams_solve_binary>(sess, op, kparams);

        case HTP_OP_FLASH_ATTN_EXT:
            return htp_kparams_invoke<htp_kparams_solve_flash_attn>(sess, op, kparams);

        case HTP_OP_GET_ROWS:
            return htp_kparams_invoke<htp_kparams_solve_get_rows>(sess, op, kparams);

        case HTP_OP_SET_ROWS:
            return htp_kparams_invoke<htp_kparams_solve_set_rows>(sess, op, kparams);

        case HTP_OP_ROPE:
            return htp_kparams_invoke<htp_kparams_solve_rope>(sess, op, kparams);

        case HTP_OP_SSM_CONV:
            return htp_kparams_invoke<htp_kparams_solve_ssm_conv>(sess, op, kparams);

        case HTP_OP_SOFTMAX:
            return htp_kparams_invoke<htp_kparams_solve_softmax>(sess, op, kparams);

        case HTP_OP_GATED_DELTA_NET:
            return htp_kparams_invoke<htp_kparams_solve_gated_delta_net>(sess, op, kparams);

        case HTP_OP_ARGSORT:
        case HTP_OP_TOP_K:
            return htp_kparams_invoke<htp_kparams_solve_sort>(sess, op, kparams);

        case HTP_OP_POOL_2D:
        case HTP_OP_POOL_1D:
            return htp_kparams_invoke<htp_kparams_solve_pool_2d>(sess, op, kparams);

        case HTP_OP_CONCAT:
            return htp_kparams_invoke<htp_kparams_solve_concat>(sess, op, kparams);

        case HTP_OP_CPY:
        case HTP_OP_CPY_FENCE:
            return htp_kparams_invoke<htp_kparams_solve_cpy>(sess, op, kparams);

        case HTP_OP_IM2COL:
            return htp_kparams_invoke<htp_kparams_solve_im2col>(sess, op, kparams);

        case HTP_OP_IM2COL_3D:
            return htp_kparams_invoke<htp_kparams_solve_im2col_3d>(sess, op, kparams);

        case HTP_OP_CONV_2D:
            return htp_kparams_invoke<htp_kparams_solve_conv2d>(sess, op, kparams);

        case HTP_OP_CONV_2D_DW:
            return htp_kparams_invoke<htp_kparams_solve_conv2d_dw>(sess, op, kparams);

        case HTP_OP_CONV_3D:
            return htp_kparams_invoke<htp_kparams_solve_conv3d>(sess, op, kparams);

        case HTP_OP_SUM_ROWS:
        case HTP_OP_SUM:
        case HTP_OP_ARGMAX:
            return htp_kparams_invoke<htp_kparams_solve_sum_rows>(sess, op, kparams);

        case HTP_OP_REPEAT:
            return htp_kparams_invoke<htp_kparams_solve_repeat>(sess, op, kparams);

        case HTP_OP_PAD:
            return htp_kparams_invoke<htp_kparams_solve_pad>(sess, op, kparams);

        case HTP_OP_CUMSUM:
            return htp_kparams_invoke<htp_kparams_solve_cumsum>(sess, op, kparams);

        case HTP_OP_TOP_K_MASK:
            return htp_kparams_invoke<htp_kparams_solve_top_k_mask_op>(sess, op, kparams);

        case HTP_OP_FILL:
            return htp_kparams_invoke<htp_kparams_solve_fill>(sess, op, kparams);

        case HTP_OP_ROLL:
            return htp_kparams_invoke<htp_kparams_solve_roll>(sess, op, kparams);

        case HTP_OP_LIGHTNING_INDEXER:
            return htp_kparams_invoke<htp_kparams_solve_lightning_indexer>(sess, op, kparams);

        case HTP_OP_DIAG:
            return htp_kparams_invoke<htp_kparams_solve_diag>(sess, op, kparams);

        case HTP_OP_SOLVE_TRI:
            return htp_kparams_invoke<htp_kparams_solve_solve_tri>(sess, op, kparams);

        case HTP_OP_DSV4_HC_PRE:
            return htp_kparams_invoke<htp_kparams_solve_dsv4_hc_pre>(sess, op, kparams);

        case HTP_OP_DSV4_HC_POST:
            return htp_kparams_invoke<htp_kparams_solve_dsv4_hc_post>(sess, op, kparams);

        case HTP_OP_MOE_MAP_SLOTS: {
            if (!sess || htp_session_mdev_count(sess) > 1 ||
                !htp_session_has_capability(sess, HTP_CAP_MOE_MAP_SLOTS)) {
                return false;
            }
            const auto * desc = ggml_hexagon_get_moe_slot_map_desc(op);
            if (!desc || !op->src[0] || !op->src[1] || op->src[3] != nullptr) {
                return false;
            }
            const ggml_tensor * table_t = op->src[0];
            const ggml_tensor * ids_t   = op->src[1];
            const ggml_tensor * log_t   = op->src[2];
            const int64_t n_ids = ggml_nelements(op);
            if (table_t->type != GGML_TYPE_I16 ||
                ids_t->type   != GGML_TYPE_I32 ||
                op->type      != GGML_TYPE_I32 ||
                !ggml_is_contiguous(table_t) ||
                !ggml_is_contiguous(ids_t)   ||
                !ggml_is_contiguous(op)      ||
                table_t->ne[2] != 1 || table_t->ne[3] != 1 ||
                table_t->ne[0] * table_t->ne[1] <= 0 ||
                n_ids <= 0 || n_ids > (int64_t) HTP_MOE_SLOT_MAP_MAX_IDS ||
                ggml_nelements(ids_t) != n_ids) {
                return false;
            }
            if (log_t != nullptr) {
                if (log_t->type != GGML_TYPE_I32 ||
                    !ggml_is_contiguous(log_t) ||
                    ggml_nelements(log_t) < n_ids) {
                    return false;
                }
            }
            if (kparams) {
                memset(kparams, 0, sizeof(int32_t) * HTP_OP_MAX_KERN_PARAMS);
            }
            return true;
        }

        default:
            if (htp_op_is_unary(opcode)) {
                return htp_kparams_invoke<htp_kparams_solve_unary>(sess, op, kparams);
            }
            if (htp_op_is_glu(opcode)) {
                return htp_kparams_invoke<htp_kparams_solve_glu>(sess, op, kparams);
            }
            return false;
    }
}

bool htp_kparams_refresh_dynamic_tree(struct htp_opnode * nodes, size_t n_nodes) {
    if (!nodes || n_nodes == 0) {
        return true;
    }
    for (size_t i = 0; i < n_nodes; ++i) {
        htp_opnode & op = nodes[i];
        if (op.node == nullptr) {
            continue;
        }
        if (op.opcode == HTP_OP_GATED_DELTA_NET) {
            auto * kp = op.kparams<htp_gdn_kernel_params>();
            if ((kp->flags & HTP_GDN_FLAG_TREE_VERIFY) != 0u) {
                const int32_t n_tree_nodes = ggml_get_op_params_i32(op.node, 3);
                if (n_tree_nodes != (int32_t) kp->n_tokens || n_tree_nodes < 1 || n_tree_nodes > 8) {
                    return false;
                }
                int8_t tp[8] = { -1, -1, -1, -1, -1, -1, -1, -1 };
                const int32_t w0 = ggml_get_op_params_i32(op.node, 4);
                const int32_t w1 = ggml_get_op_params_i32(op.node, 5);
                memcpy(&tp[0], &w0, sizeof(w0));
                memcpy(&tp[4], &w1, sizeof(w1));
                if (tp[0] != -1) {
                    return false;
                }
                for (int32_t t = 1; t < n_tree_nodes; ++t) {
                    if (tp[t] < 0 || tp[t] >= t) {
                        return false;
                    }
                }
                memcpy(kp->tree_parent, tp, sizeof(tp));
            }
        } else if (op.opcode == HTP_OP_SSM_CONV) {
            auto * kp = op.kparams<htp_ssm_conv_kernel_params>();
            if ((kp->flags & HTP_SSM_CONV_FLAG_TREE_VERIFY) != 0u) {
                const int32_t n_tree_nodes = ggml_get_op_params_i32(op.node, 0);
                if (n_tree_nodes != (int32_t) kp->n_t || n_tree_nodes < 1 || n_tree_nodes > 8) {
                    return false;
                }
                int8_t tp[8] = { -1, -1, -1, -1, -1, -1, -1, -1 };
                const int32_t w0 = ggml_get_op_params_i32(op.node, 1);
                const int32_t w1 = ggml_get_op_params_i32(op.node, 2);
                memcpy(&tp[0], &w0, sizeof(w0));
                memcpy(&tp[4], &w1, sizeof(w1));
                if (tp[0] != -1) {
                    return false;
                }
                for (int32_t t = 1; t < n_tree_nodes; ++t) {
                    if (tp[t] < 0 || tp[t] >= t) {
                        return false;
                    }
                }
                memcpy(kp->tree_parent, tp, sizeof(tp));
            }
        }
    }
    return true;
}
