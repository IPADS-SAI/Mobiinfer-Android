#ifndef HTP_UNARY_OPS_H
#define HTP_UNARY_OPS_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>

#include "hex-common.h"
#include "hex-fastdiv.h"
#include "htp-ops.h"
#include "htp-vtcm.h"

// Optional affine scale fusion flags carried in op_params[15] for UNARY_SILU / UNARY_SIGMOID:
//   PRE_SCALE:  x' = pre_scale * x  (float in op_params[1])
//   POST_SCALE: y' = post_scale * y (float in op_params[2])
#define HTP_UNARY_FLAG_PRE_SCALE  (1 << 0)
#define HTP_UNARY_FLAG_POST_SCALE (1 << 1)

// Opt-in fused variants selected via op_params[15] for UNARY_SOFTPLUS
// (ggml zeroes op_params[1..15] for GGML_OP_UNARY).
#define HTP_UNARY_VARIANT_NONE           0
#define HTP_UNARY_VARIANT_ADD_SOFTPLUS   1  // dst = softplus(src0 + src1_bcast)
#define HTP_UNARY_VARIANT_GDN_GATE_PREP  2  // dst = softplus(src0 + src1_bcast) * src2_bcast
#define HTP_UNARY_VARIANT_GDN_GATE_BETA  3  // dst0 = softplus(src0 + src1_bcast) * src2_bcast; dst1 = sigmoid(src3)

// Opt-in fused affine LayerNorm variants selected via op_params[15] for HTP_OP_NORM
// (ggml_norm only sets op_params[0] = eps and zeroes op_params[1..15]).
#define HTP_NORM_VARIANT_NONE             0
#define HTP_NORM_VARIANT_MUL              1  // dst0 = norm(src0) * src1_bcast
#define HTP_NORM_VARIANT_MUL_ADD          2  // dst0 = norm(src0) * src1_bcast + src2_bcast
#define HTP_NORM_VARIANT_ADD_NORM         3  // dst0 = src0 + src1; dst1 = norm(dst0)
#define HTP_NORM_VARIANT_ADD_NORM_MUL     4  // dst0 = src0 + src1; dst1 = norm(dst0) * src2_bcast
#define HTP_NORM_VARIANT_ADD_NORM_MUL_ADD 5  // dst0 = src0 + src1; dst1 = norm(dst0) * src2_bcast + src3_bcast

// Opt-in fused CLSM dynamic gate variant selected via op_params[15] for HTP_OP_UNARY_TANH:
//   dst = src3 + src2 * (src1_bcast + scale * tanh(src0))
//   op_params[1] = scale (float bits), src0=dyn_g [C, M], src1=base_scale [C, 1],
//   src2=go [C, M], src3=ao [C, M], dst=out [C, M].
#define HTP_TANH_VARIANT_NONE       0
#define HTP_TANH_VARIANT_CLSM_GATE  1

// Op-specific struct for precomputed unary params
struct htp_unary_kernel_params {
    uint32_t  n_hvx;
    uint32_t  col_tile;
    uint32_t  block;
    uint32_t  broadcast_weight;

    uint32_t  src0_contig;
    uint32_t  src1_contig;

    uint32_t  vtcm_size;
    uint32_t  tiles_per_row;

    // Fastdiv helpers
    struct fastdiv_values div_ne01;
    struct fastdiv_values div_ne02;
    struct fastdiv_values div_ne012;
    struct fastdiv_values div_tpr;
};

#if defined(__cplusplus)
static_assert(sizeof(struct htp_unary_kernel_params) <= 128, "htp_unary_kernel_params is too large for kernel_params blob");
#else
_Static_assert(sizeof(struct htp_unary_kernel_params) <= 128, "htp_unary_kernel_params is too large for kernel_params blob");
#endif

static inline bool htp_op_is_unary(uint32_t opcode) {
    switch (opcode) {
        case HTP_OP_CLAMP:
        case HTP_OP_LEAKY_RELU:
        case HTP_OP_NORM:
        case HTP_OP_RMS_NORM:
        case HTP_OP_RMS_NORM_MUL:
        case HTP_OP_RMS_NORM_MUL_ADD:
        case HTP_OP_SCALE:
        case HTP_OP_SQR:
        case HTP_OP_SQRT:
        case HTP_OP_UNARY_NEG:
        case HTP_OP_UNARY_EXP:
        case HTP_OP_UNARY_SIGMOID:
        case HTP_OP_UNARY_SILU:
        case HTP_OP_UNARY_GELU:
        case HTP_OP_UNARY_GELU_QUICK:
        case HTP_OP_UNARY_GELU_ERF:
        case HTP_OP_UNARY_SOFTPLUS:
        case HTP_OP_UNARY_TANH:
        case HTP_OP_UNARY_ABS:
        case HTP_OP_UNARY_LOG:
        case HTP_OP_UNARY_RELU:
        case HTP_OP_UNARY_STEP:
        case HTP_OP_UNARY_CEIL:
        case HTP_OP_UNARY_SGN:
        case HTP_OP_L2_NORM:
        case HTP_OP_TRI:
        case HTP_OP_HADAMARD:
            return true;
        default:
            return false;
    }
}

static inline bool htp_unary_is_elementwise(uint32_t opcode) {
    if (!htp_op_is_unary(opcode)) {
        return false;
    }
    switch (opcode) {
        case HTP_OP_NORM:
        case HTP_OP_RMS_NORM:
        case HTP_OP_RMS_NORM_MUL:
        case HTP_OP_RMS_NORM_MUL_ADD:
        case HTP_OP_L2_NORM:
        case HTP_OP_HADAMARD:
        case HTP_OP_TRI:
            return false;
        default:
            return true;
    }
}

struct htp_unary_vtcm_layout {
    size_t total_bytes;
    size_t off_src0;
    size_t off_src1;
    size_t off_src2;
    size_t off_dst;

    size_t src0_row_size_aligned;
    size_t src1_row_size_aligned;
    size_t dst_row_size_aligned;

    size_t src0_bytes;
    size_t src1_bytes;
    size_t src2_bytes;
    size_t dst_bytes;
};

static inline void htp_unary_vtcm_layout_build(
    struct htp_unary_vtcm_layout * L,
    uint32_t op,
    size_t src0_data_row_size,
    size_t dst_data_row_size,
    size_t src1_data_row_size,
    size_t elem_size,
    uint32_t col_tile,
    uint32_t block,
    bool broadcast_weight,
    uint32_t n_hvx
) {
    const bool has_weight = (op == HTP_OP_RMS_NORM_MUL || op == HTP_OP_RMS_NORM_MUL_ADD);

    L->src0_row_size_aligned = hex_round_up(src0_data_row_size, 128);
    L->dst_row_size_aligned  = hex_round_up(dst_data_row_size,  128);
    L->src1_row_size_aligned = has_weight ? hex_round_up(src1_data_row_size, 128) : 0;

    if (col_tile > 0) {
        const size_t col_tile_bytes = col_tile * elem_size;
        L->src0_bytes = col_tile_bytes * 2;
        L->dst_bytes  = col_tile_bytes * 2;
        L->src1_bytes = 0;
        L->src2_bytes = 0;
    } else {
        L->src0_bytes = L->src0_row_size_aligned * block * 2;
        L->src2_bytes = (op == HTP_OP_RMS_NORM_MUL_ADD) ? L->src0_bytes : 0;
        L->dst_bytes  = L->dst_row_size_aligned  * block * 2;
        if (has_weight) {
            L->src1_bytes = broadcast_weight ? L->src1_row_size_aligned : (L->src1_row_size_aligned * block * 2);
        } else {
            L->src1_bytes = 0;
        }
    }

    size_t off = 0;
    VTCM_LAYOUT_ALLOC(off, off_src0, L->src0_bytes * n_hvx);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_src1, L->src1_bytes * n_hvx, L->src1_bytes > 0);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_src2, L->src2_bytes * n_hvx, L->src2_bytes > 0);
    VTCM_LAYOUT_ALLOC(off, off_dst,  L->dst_bytes * n_hvx);
    L->total_bytes = off;
}

static inline void htp_unary_solve_layout(
    struct htp_unary_vtcm_layout * L,
    uint32_t op,
    uint32_t ne00,
    uint32_t ne10,
    uint32_t ne11,
    uint32_t max_block,
    bool broadcast_weight,
    uint32_t n_hvx,
    size_t vtcm_size,
    size_t elem_size,
    uint32_t * out_col_tile,
    uint32_t * out_vtcm_row_per_hvx
) {
    const bool has_weight = (op == HTP_OP_RMS_NORM_MUL || op == HTP_OP_RMS_NORM_MUL_ADD);

    const size_t dst_elem_size      = (op == HTP_OP_HADAMARD) ? sizeof(float) : elem_size;
    const size_t src0_data_row_size = ne00 * elem_size;
    const size_t dst_data_row_size  = ne10 * dst_elem_size;
    const size_t src1_data_row_size = has_weight ? (ne11 * sizeof(float)) : 0;

    const size_t src0_row_size_aligned = hex_round_up(src0_data_row_size, 128);
    const size_t dst_row_size_aligned  = hex_round_up(dst_data_row_size,  128);
    const size_t src1_row_size_aligned = has_weight ? hex_round_up(src1_data_row_size, 128) : 0;

    size_t vtcm_size_per_row = 0;
    size_t vtcm_row_per_hvx = 0;

    if (op == HTP_OP_RMS_NORM_MUL_ADD) {
        size_t src1_vtcm_total = n_hvx * src1_row_size_aligned;
        size_t available_vtcm  = (vtcm_size > src1_vtcm_total) ? (vtcm_size - src1_vtcm_total) : 0;
        vtcm_size_per_row      = 2 * (2 * src0_row_size_aligned + dst_row_size_aligned);
        vtcm_row_per_hvx       = available_vtcm / (n_hvx * vtcm_size_per_row);
    } else if (op == HTP_OP_RMS_NORM_MUL) {
        if (broadcast_weight) {
            size_t available_vtcm = vtcm_size;
            size_t src1_vtcm_total = n_hvx * src1_row_size_aligned;
            if (available_vtcm > src1_vtcm_total) {
                available_vtcm -= src1_vtcm_total;
            } else {
                available_vtcm = 0;
            }
            vtcm_size_per_row = 2 * (src0_row_size_aligned + dst_row_size_aligned);
            vtcm_row_per_hvx = available_vtcm / (n_hvx * vtcm_size_per_row);
        } else {
            vtcm_size_per_row = 2 * (src0_row_size_aligned + dst_row_size_aligned + src1_row_size_aligned);
            vtcm_row_per_hvx = vtcm_size / (n_hvx * vtcm_size_per_row);
        }
    } else {
        vtcm_size_per_row   = 2 * (src0_row_size_aligned + dst_row_size_aligned);
        vtcm_row_per_hvx    = vtcm_size / (n_hvx * vtcm_size_per_row);
    }

    if (max_block > 0 && vtcm_row_per_hvx > max_block) {
        vtcm_row_per_hvx = max_block;
    }

    const bool is_reduction = (op == HTP_OP_NORM || op == HTP_OP_RMS_NORM ||
                               op == HTP_OP_RMS_NORM_MUL || op == HTP_OP_RMS_NORM_MUL_ADD ||
                               op == HTP_OP_L2_NORM || op == HTP_OP_HADAMARD);
    // The tiled fallback path below only has F32 task functions (unary_task_f32_tiled_*);
    // F16 has no tiled kernels, so it must stay on the row-block path like reduction ops.
    // NOTE: if F16 ends up with vtcm_row_per_hvx == 0 here (row too large for the VTCM
    // budget), execute_op_unary() will see BLOCK == 0 and skip computation for that op
    // (logged via FARF(ERROR, ...)) since there is no F16 tiled fallback. This is a known
    // limitation; supporting it would require adding F16 tiled kernels.
    const bool is_f16 = (elem_size == sizeof(uint16_t));
    uint32_t col_tile = 0;

    if (vtcm_row_per_hvx == 0 && !is_reduction && !is_f16) {
        const size_t per_hvx_budget = vtcm_size / n_hvx;
        const size_t col_tile_bytes = hex_align_down(per_hvx_budget / 4, 128);
        col_tile = (uint32_t) (col_tile_bytes / elem_size);
    }

    const uint32_t block = col_tile ? 0 : (uint32_t) vtcm_row_per_hvx;
    htp_unary_vtcm_layout_build(L, op, src0_data_row_size, dst_data_row_size, src1_data_row_size,
                                elem_size, col_tile, block, broadcast_weight, n_hvx);

    *out_col_tile = col_tile;
    *out_vtcm_row_per_hvx = (uint32_t) vtcm_row_per_hvx;
}

// Validate that a 4D F32 tensor is a flat 2D array of (ne1 * ne2 * ne3) rows of ne0 contiguous
// floats with a single constant row stride <= 0xFFFF bytes (fits a single 2D DMA descriptor on
// all Hexagon archs). Used by both host fusion matching and DSP execution for GDN gate/beta prep.
static inline bool htp_unary_gdn_extract_row_stride_f32(
    uint32_t ne0, uint32_t ne1, uint32_t ne2, uint32_t ne3,
    size_t nb0, size_t nb1, size_t nb2, size_t nb3,
    uint32_t * out_nrows, size_t * out_row_stride
) {
    if (ne0 == 0 || ne1 == 0 || ne2 == 0 || ne3 == 0) {
        return false;
    }
    if (nb0 != sizeof(float)) {
        return false;
    }
    const size_t row_bytes = (size_t) ne0 * sizeof(float);
    const uint64_t nrows64 = (uint64_t) ne1 * (uint64_t) ne2 * (uint64_t) ne3;
    if (nrows64 == 0 || nrows64 > 0xFFFFFFFFu) {
        return false;
    }

    size_t stride = row_bytes;
    bool have_stride = false;
    if (ne1 > 1) {
        if (nb1 < row_bytes) {
            return false;
        }
        stride = nb1;
        have_stride = true;
    }
    if (ne2 > 1) {
        if (have_stride) {
            if (nb2 != stride * (size_t) ne1) {
                return false;
            }
        } else {
            if (nb2 < row_bytes) {
                return false;
            }
            stride = nb2;
            have_stride = true;
        }
    }
    if (ne3 > 1) {
        if (have_stride) {
            if (nb3 != stride * (size_t) ne1 * (size_t) ne2) {
                return false;
            }
        } else {
            if (nb3 < row_bytes) {
                return false;
            }
            stride = nb3;
            have_stride = true;
        }
    }
    if (stride > 0xFFFFu) {
        return false;
    }

    *out_nrows      = (uint32_t) nrows64;
    *out_row_stride = stride;
    return true;
}

struct htp_unary_gdn_layout {
    uint32_t n_hvx;
    uint32_t block_rows;
    size_t   row_bytes;
    size_t   row_aligned;
    size_t   hdr_bytes;
    size_t   slot_bytes;
    size_t   hvx_stride;
    size_t   total_bytes;
};

static inline bool htp_unary_gdn_solve_layout(
    struct htp_unary_gdn_layout * L,
    uint32_t H,
    uint32_t nrows,
    bool     has_scale,
    bool     has_beta,
    uint32_t max_hvx,
    size_t   vtcm_size
) {
    memset(L, 0, sizeof(*L));
    if (H == 0 || nrows == 0 || max_hvx == 0) {
        return false;
    }

    const size_t row_bytes   = (size_t) H * sizeof(float);
    const size_t row_aligned = hex_round_up(row_bytes, 128);
    if (row_aligned > 0xFFFFu) {
        return false;
    }

    const size_t hdr_bytes     = row_aligned * (has_scale ? 2u : 1u);
    const size_t bufs_per_slot = has_beta ? 4u : 2u;
    if (vtcm_size <= hdr_bytes) {
        return false;
    }

    // Require at least ~2048 bytes of work per HVX thread to amortize work_queue_run sync.
    // For H=32 (128B rows), nrows < 16 runs inline on thread 0 (zero thread wakeups).
    const uint32_t min_rows_per_hvx = (row_bytes >= 2048u) ? 1u : (uint32_t) ((2048u + row_bytes - 1u) / row_bytes);
    uint32_t n_hvx = nrows / min_rows_per_hvx;
    if (n_hvx < 1u)      n_hvx = 1u;
    if (n_hvx > max_hvx) n_hvx = max_hvx;
    if (n_hvx > nrows)   n_hvx = nrows;

    const size_t avail = vtcm_size - hdr_bytes;
    while (n_hvx > 1u && (size_t) n_hvx * 2u * bufs_per_slot * row_aligned > avail) {
        n_hvx--;
    }

    const size_t max_block_vtcm = avail / ((size_t) n_hvx * 2u * bufs_per_slot * row_aligned);
    if (max_block_vtcm == 0) {
        return false;
    }

    const uint32_t rows_per_hvx = (nrows + n_hvx - 1u) / n_hvx;
    uint32_t block_rows = rows_per_hvx;
    if (rows_per_hvx > 16u) {
        uint32_t half = rows_per_hvx / 2u;
        if (half > 32u) {
            half = 32u;
        }
        block_rows = half;
    }
    if ((size_t) block_rows > max_block_vtcm) {
        block_rows = (uint32_t) max_block_vtcm;
    }
    if (block_rows > 0xFFFFu) {
        block_rows = 0xFFFFu;
    }
    if (block_rows == 0) {
        return false;
    }

    L->n_hvx       = n_hvx;
    L->block_rows  = block_rows;
    L->row_bytes   = row_bytes;
    L->row_aligned = row_aligned;
    L->hdr_bytes   = hdr_bytes;
    L->slot_bytes  = (size_t) block_rows * row_aligned;
    L->hvx_stride  = 2u * bufs_per_slot * L->slot_bytes;
    L->total_bytes = hdr_bytes + (size_t) n_hvx * L->hvx_stride;
    return L->total_bytes <= vtcm_size;
}

#endif /* HTP_UNARY_OPS_H */
