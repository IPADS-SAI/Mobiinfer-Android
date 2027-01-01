#include "htp-kparams-internal.h"
#include "htp-caps.h"
#include "htp/htp-moe-slot-map.h"
#include "htp-opnode.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cstring>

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

    if (!src0 || !src1 || !dst) {
        return false;
    }
    if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src0->ne[0] <= 0 || src1->ne[0] <= 0 || src0->ne[2] <= 0 || src0->ne[3] <= 0) {
        return false;
    }
    if (src0->ne[0] > UINT32_MAX || src1->ne[0] > (int64_t) (UINT32_MAX - 31u)) {
        return false;
    }
    if (src0->ne[0] != src0->ne[1] || src0->ne[1] != src1->ne[1] ||
        src0->ne[2] != src1->ne[2] || src0->ne[3] != src1->ne[3] ||
        !ggml_are_same_shape(src1, dst)) {
        return false;
    }
    if (ggml_is_permuted(src0) || ggml_is_permuted(src1) || ggml_is_permuted(dst) ||
        !ggml_is_contiguous_rows(src0) || !ggml_is_contiguous_rows(src1) || !ggml_is_contiguous_rows(dst) ||
        src0->nb[0] != sizeof(float) || src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) ||
        (src0->ne[1] > 1 && src0->nb[1] != (size_t) src0->ne[0] * sizeof(float)) ||
        (src1->ne[1] > 1 && src1->nb[1] != (size_t) src1->ne[0] * sizeof(float)) ||
        (dst->ne[1]  > 1 && dst->nb[1]  != (size_t) dst->ne[0]  * sizeof(float))) {
        return false;
    }
    if (htp_session_tensor_is_extended(sess, src0) ||
        htp_session_tensor_is_extended(sess, src1) ||
        htp_session_tensor_is_extended(sess, dst)) {
        return false;
    }

    const uint32_t max_hvx_sess = htp_session_n_hvx(sess);
    if (max_hvx_sess == 0) {
        return false;
    }

    const uint64_t total_batches_64 = (uint64_t) src0->ne[2] * (uint64_t) src0->ne[3];
    if (total_batches_64 == 0 || total_batches_64 > UINT32_MAX) {
        return false;
    }

    const uint32_t k                 = (uint32_t) src1->ne[0];
    const uint32_t col_block         = 32;
    const uint32_t k_chunks          = (k + col_block - 1) / col_block;
    const uint32_t total_batches     = (uint32_t) total_batches_64;
    const bool     batched           = total_batches >= max_hvx_sess;
    const uint64_t total_jobs_64     = batched ? total_batches_64 : (total_batches_64 * (uint64_t) k_chunks);
    if (total_jobs_64 == 0 || total_jobs_64 > UINT32_MAX) {
        return false;
    }
    const uint32_t total_jobs        = (uint32_t) total_jobs_64;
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

bool htp_prepare_cpy_opnode(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src,
    struct ggml_tensor * dst,
    const struct ggml_tensor * sync_tensor,
    uint32_t fence_seq,
    struct htp_opnode & out_node,
    bool * out_skip_empty
) {
    if (out_skip_empty) {
        *out_skip_empty = false;
    }
    if (!src || !dst) {
        return false;
    }
    if (ggml_hexagon_tensor_find_tiled_base(src, nullptr) != nullptr ||
        ggml_hexagon_tensor_find_tiled_base(dst, nullptr) != nullptr) {
        return false;
    }

    const bool with_fence = sync_tensor != nullptr;
    out_node = htp_opnode(with_fence ? HTP_OP_CPY_FENCE : HTP_OP_CPY);

    ggml_tensor * node = out_node.add_dummy(*dst);
    node->op     = GGML_OP_CPY;
    node->src[0] = const_cast<ggml_tensor *>(src);
    node->src[1] = with_fence ? out_node.add_dummy(*sync_tensor) : nullptr;
    if (with_fence) {
        node->op_params[0] = (int32_t) fence_seq;
    }

    out_node.init(node);
    if (!htp_kparams_solve(sess, node, out_node.kernel_params)) {
        return false;
    }
    if (!with_fence && out_node.kparams<htp_copy_kernel_params>()->total_elems == 0) {
        if (out_skip_empty) {
            *out_skip_empty = true;
        }
    }
    return true;
}
