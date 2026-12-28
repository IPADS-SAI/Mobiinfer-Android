#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-but-set-variable"

#include <HAP_farf.h>
#include <HAP_perf.h>

#include <math.h>
#include <string.h>

#include "dma-queue.h"
#include "hvx-reduce.h"
#include "hvx-residual-proj.h"
#include "hvx-utils.h"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "hex-common.h"
#include "htp-trace.h"
#include "binary-ops.h"
#include "moe-down.h"
#include "htp-ctx.h"
#include "htp-ops.h"
#include "htp-tensor.h"

#ifndef MIN
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#endif

// Context for binary operations
struct htp_binary_context {
    struct htp_ops_context * octx;
    struct htp_binary_vtcm_layout vtcm_layout;
    uint8_t * vtcm_base;

    struct fastdiv_values src0_dim1_div; // ne01
    struct fastdiv_values src0_dim2_div; // ne02
    struct fastdiv_values src0_dim12_div;// ne03

    struct fastdiv_values src1_dim1_div; // ne11
    struct fastdiv_values src1_dim2_div; // ne12
    struct fastdiv_values src1_dim3_div; // ne13

    uint32_t block_max;
    uint32_t nrows_per_hvx;
    uint32_t total_rows;
    uint32_t row_start;
    uint32_t n_srcs;
    size_t   src0_row_size_aligned;
    size_t   src1_row_size_aligned;
    size_t   dst_row_size_aligned;
    size_t   row_size_bytes;

    bool split_at_ne01;
    bool split_at_ne02;

    void * compute;
};

#define htp_binary_preamble                        \
    const struct htp_tensor * src0 = octx->src[0]; \
    const struct htp_tensor * src1 = octx->src[1]; \
    const struct htp_tensor * dst  = octx->dst;    \
                                                   \
    const uint32_t ne00 = src0->ne[0];             \
    const uint32_t ne01 = src0->ne[1];             \
    const uint32_t ne02 = src0->ne[2];             \
    const uint32_t ne03 = src0->ne[3];             \
                                                   \
    const uint32_t ne10 = src1->ne[0];             \
    const uint32_t ne11 = src1->ne[1];             \
    const uint32_t ne12 = src1->ne[2];             \
    const uint32_t ne13 = src1->ne[3];             \
                                                   \
    const uint32_t nb01 = src0->nb[1];             \
    const uint32_t nb02 = src0->nb[2];             \
    const uint32_t nb03 = src0->nb[3];             \
                                                   \
    const uint32_t nb11 = src1->nb[1];             \
    const uint32_t nb12 = src1->nb[2];             \
    const uint32_t nb13 = src1->nb[3];             \
                                                   \
    const uint32_t nb1 = dst->nb[1];               \
    const uint32_t nb2 = dst->nb[2];               \
    const uint32_t nb3 = dst->nb[3];

static inline uint32_t calc_block_size(struct htp_binary_context * bctx, uint32_t ir, uint32_t end_row, uint32_t ne01, uint32_t ne02) {
    uint32_t i03, i02, i01, rem;
    i03 = fastdiv(ir, &bctx->src0_dim12_div);
    rem = ir - i03 * (ne02 * ne01);
    i02 = fastdiv(rem, &bctx->src0_dim1_div);
    i01 = rem - i02 * ne01;

    uint32_t rows_left = end_row - ir;
    uint32_t block_limit = rows_left;

    if (bctx->split_at_ne01) {
        block_limit = MIN(block_limit, ne01 - i01);
    }
    if (bctx->split_at_ne02) {
         uint32_t rows_in_plane = (ne02 * ne01) - rem;
         block_limit = MIN(block_limit, rows_in_plane);
    }

    return MIN(bctx->block_max, block_limit);
}

// Out-of-line compute micro-kernels

typedef void (*compute_scalar_t)(
    uint8_t * dst, const uint8_t * src0, const void * s1_table,
    uint32_t cur_i11, uint32_t ne11, uint32_t n_rows,
    size_t dst_stride, size_t src0_stride, uint32_t ne00);

#define DEFINE_COMPUTE_SCALAR(NAME, TYPE, HVX_STMT)             \
static void compute_scalar_##NAME(                              \
    uint8_t * dst, const uint8_t * src0, const void * s1_table, \
    uint32_t cur_i11, uint32_t ne11, uint32_t n_rows,           \
    size_t dst_stride, size_t src0_stride, uint32_t ne00) {     \
    const TYPE * table = (const TYPE *) s1_table;               \
    for (uint32_t r = 0; r < n_rows; r++) {                     \
        uint8_t * r_dst = dst + r * dst_stride;                 \
        const uint8_t * r_src0 = src0 + r * src0_stride;        \
        TYPE val = table[cur_i11];                              \
        HVX_STMT;                                               \
        if (ne11 > 1 && ++cur_i11 == ne11) {                    \
            cur_i11 = 0;                                        \
        }                                                       \
    }                                                           \
}

DEFINE_COMPUTE_SCALAR(add_f32, float,    hvx_add_scalar_f32_aa(r_dst, r_src0, val, ne00))
DEFINE_COMPUTE_SCALAR(add_f16, _Float16, hvx_add_scalar_f16_aa(r_dst, r_src0, val, ne00))
DEFINE_COMPUTE_SCALAR(sub_f32, float,    hvx_sub_scalar_f32_aa(r_dst, r_src0, val, ne00))
DEFINE_COMPUTE_SCALAR(sub_f16, _Float16, hvx_sub_scalar_f16_aa(r_dst, r_src0, val, ne00))
DEFINE_COMPUTE_SCALAR(mul_f32, float,    hvx_mul_scalar_f32_aa(r_dst, r_src0, val, ne00))
DEFINE_COMPUTE_SCALAR(mul_f16, _Float16, hvx_mul_scalar_f16_aa(r_dst, r_src0, val, ne00))
DEFINE_COMPUTE_SCALAR(div_f32, float,    hvx_mul_scalar_f32_aa(r_dst, r_src0, 1.0f / (val), ne00))
DEFINE_COMPUTE_SCALAR(div_f16, _Float16, hvx_div_scalar_f16_aa(r_dst, r_src0, val, ne00))

typedef void (*compute_same_shape_t)(
    uint8_t * dst, const uint8_t * src0, const uint8_t * src1,
    uint32_t n_rows, size_t dst_stride, size_t src0_stride, size_t src1_stride, uint32_t ne00);

#define DEFINE_COMPUTE_SAME_SHAPE(NAME, HVX_FN)                                                  \
static void compute_same_shape_##NAME(                                                           \
    uint8_t * dst, const uint8_t * src0, const uint8_t * src1,                                   \
    uint32_t n_rows, size_t dst_stride, size_t src0_stride, size_t src1_stride, uint32_t ne00) { \
    for (uint32_t r = 0; r < n_rows; r++) {                                                      \
        HVX_FN(dst + r * dst_stride, src0 + r * src0_stride, src1 + r * src1_stride, ne00);      \
    }                                                                                            \
}

DEFINE_COMPUTE_SAME_SHAPE(add_f32, hvx_add_f32_aaa)
DEFINE_COMPUTE_SAME_SHAPE(add_f16, hvx_add_f16_aaa)
DEFINE_COMPUTE_SAME_SHAPE(sub_f32, hvx_sub_f32_aaa)
DEFINE_COMPUTE_SAME_SHAPE(sub_f16, hvx_sub_f16_aaa)
DEFINE_COMPUTE_SAME_SHAPE(mul_f32, hvx_mul_f32_aaa)
DEFINE_COMPUTE_SAME_SHAPE(mul_f16, hvx_mul_f16_aaa)
DEFINE_COMPUTE_SAME_SHAPE(div_f32, hvx_div_f32_aaa)
DEFINE_COMPUTE_SAME_SHAPE(div_f16, hvx_div_f16_aaa)

typedef void (*compute_row_bcast_t)(
    uint8_t * dst, const uint8_t * src0, const uint8_t * src1,
    uint32_t n_rows, size_t dst_stride, size_t src0_stride, uint32_t ne00);

#define DEFINE_COMPUTE_ROW_BCAST(NAME, HVX_FN)                                               \
static void compute_row_bcast_##NAME(                                                        \
    uint8_t * dst, const uint8_t * src0, const uint8_t * src1,                               \
    uint32_t n_rows, size_t dst_stride, size_t src0_stride, uint32_t ne00) {                 \
    for (uint32_t r = 0; r < n_rows; r++) {                                                  \
        HVX_FN(dst + r * dst_stride, src0 + r * src0_stride, src1, ne00);                    \
    }                                                                                        \
}

DEFINE_COMPUTE_ROW_BCAST(add_f32, hvx_add_f32_aaa)
DEFINE_COMPUTE_ROW_BCAST(add_f16, hvx_add_f16_aaa)
DEFINE_COMPUTE_ROW_BCAST(sub_f32, hvx_sub_f32_aaa)
DEFINE_COMPUTE_ROW_BCAST(sub_f16, hvx_sub_f16_aaa)
DEFINE_COMPUTE_ROW_BCAST(mul_f32, hvx_mul_f32_aaa)
DEFINE_COMPUTE_ROW_BCAST(mul_f16, hvx_mul_f16_aaa)
DEFINE_COMPUTE_ROW_BCAST(div_f32, hvx_div_f32_aaa)
DEFINE_COMPUTE_ROW_BCAST(div_f16, hvx_div_f16_aaa)

typedef void (*compute_complex_t)(
    uint8_t * dst, const uint8_t * src0, const uint8_t * src1_plane,
    uint32_t i01, uint32_t ne11, const struct fastdiv_values * div11, uint32_t src1_stride,
    uint32_t n_rows, size_t dst_stride, size_t src0_stride, uint32_t ne00);

#define DEFINE_COMPUTE_COMPLEX(NAME, HVX_FN)                                                 \
static void compute_complex_##NAME(                                                          \
    uint8_t * dst, const uint8_t * src0, const uint8_t * src1_plane,                         \
    uint32_t i01, uint32_t ne11, const struct fastdiv_values * div11, uint32_t src1_stride,  \
    uint32_t n_rows, size_t dst_stride, size_t src0_stride, uint32_t ne00) {                 \
    for (uint32_t r = 0; r < n_rows; r++) {                                                  \
        uint32_t i11 = fastmodulo(i01 + r, ne11, div11);                                     \
        const uint8_t * r_src1 = src1_plane + i11 * src1_stride;                             \
        HVX_FN(dst + r * dst_stride, src0 + r * src0_stride, r_src1, ne00);                  \
    }                                                                                        \
}

DEFINE_COMPUTE_COMPLEX(add_f32, hvx_add_f32_aau)
DEFINE_COMPUTE_COMPLEX(add_f16, hvx_add_f16_aau)
DEFINE_COMPUTE_COMPLEX(sub_f32, hvx_sub_f32_aau)
DEFINE_COMPUTE_COMPLEX(sub_f16, hvx_sub_f16_aau)
DEFINE_COMPUTE_COMPLEX(mul_f32, hvx_mul_f32_aau)
DEFINE_COMPUTE_COMPLEX(mul_f16, hvx_mul_f16_aau)
DEFINE_COMPUTE_COMPLEX(div_f32, hvx_div_f32_aau)
DEFINE_COMPUTE_COMPLEX(div_f16, hvx_div_f16_aau)

typedef void (*compute_repeat_t)(
    uint8_t * dst, const uint8_t * src0, const uint8_t * src1_plane,
    uint32_t i01, uint32_t ne11, const struct fastdiv_values * div11, uint32_t src1_stride,
    uint32_t n_rows, size_t dst_stride, size_t src0_stride, uint32_t ne00, uint32_t ne10);

#define DEFINE_COMPUTE_REPEAT(NAME, TYPE, HVX_FN)                                            \
static void compute_repeat_##NAME(                                                           \
    uint8_t * dst, const uint8_t * src0, const uint8_t * src1_plane,                         \
    uint32_t i01, uint32_t ne11, const struct fastdiv_values * div11, uint32_t src1_stride,  \
    uint32_t n_rows, size_t dst_stride, size_t src0_stride, uint32_t ne00, uint32_t ne10) {  \
    for (uint32_t r = 0; r < n_rows; r++) {                                                  \
        uint32_t i11 = fastmodulo(i01 + r, ne11, div11);                                     \
        const uint8_t * r_src1_row = src1_plane + i11 * src1_stride;                         \
        uint8_t * r_dst = dst + r * dst_stride;                                              \
        const uint8_t * r_src0 = src0 + r * src0_stride;                                     \
        for (uint32_t c = 0; c < ne00; c += ne10) {                                          \
            uint32_t len = MIN(ne10, ne00 - c);                                              \
            HVX_FN(r_dst + c * sizeof(TYPE), r_src0 + c * sizeof(TYPE), r_src1_row, len);    \
        }                                                                                    \
    }                                                                                        \
}

DEFINE_COMPUTE_REPEAT(add_f32, float,    hvx_add_f32_uuu)
DEFINE_COMPUTE_REPEAT(add_f16, _Float16, hvx_add_f16_uuu)
DEFINE_COMPUTE_REPEAT(sub_f32, float,    hvx_sub_f32_uuu)
DEFINE_COMPUTE_REPEAT(sub_f16, _Float16, hvx_sub_f16_uuu)
DEFINE_COMPUTE_REPEAT(mul_f32, float,    hvx_mul_f32_uuu)
DEFINE_COMPUTE_REPEAT(mul_f16, _Float16, hvx_mul_f16_uuu)
DEFINE_COMPUTE_REPEAT(div_f32, float,    hvx_div_f32_uuu)
DEFINE_COMPUTE_REPEAT(div_f16, _Float16, hvx_div_f16_uuu)

typedef void (*compute_add_id_t)(
    uint8_t * dst, const uint8_t * src0, const uint8_t * src1_data, const int32_t * src2_ids,
    uint32_t i01, uint32_t i02, uint32_t ne01, uint32_t src1_stride,
    uint32_t n_rows, size_t dst_stride, size_t src0_stride, uint32_t ne00);

static void compute_add_id_f32(
    uint8_t * dst, const uint8_t * src0, const uint8_t * src1_data, const int32_t * src2_ids,
    uint32_t i01, uint32_t i02, uint32_t ne01, uint32_t src1_stride,
    uint32_t n_rows, size_t dst_stride, size_t src0_stride, uint32_t ne00) {
    for (uint32_t r = 0; r < n_rows; r++) {
        uint32_t r_i01 = i01 + r;
        const int32_t idx = src2_ids[i02 * ne01 + r_i01];
        if (idx < 0) {
            memcpy(dst + r * dst_stride, src0 + r * src0_stride, ne00 * sizeof(float));
            continue;
        }
        const uint8_t * r_src1 = src1_data + idx * src1_stride;
        const uint8_t * r_src0 = src0 + r * src0_stride;
        uint8_t * r_dst = dst + r * dst_stride;
        hvx_add_f32_aaa(r_dst, r_src0, r_src1, ne00);
    }
}

// 1. Scalar src1 in VTCM via DMA (ne10 == 1)
static void binary_thread_scalar(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct htp_binary_context * bctx = (struct htp_binary_context *) data;
    struct htp_ops_context * octx = bctx->octx;
    htp_binary_preamble;

    const uint32_t elem_size = (src0->type == HTP_TYPE_F32) ? sizeof(float) : sizeof(_Float16);
    const size_t plane_stride = (size_t) ne12 * ne11 * elem_size;
    const size_t row_stride   = (size_t) ne11 * elem_size;

    const uint32_t row_size_bytes = bctx->row_size_bytes;
    const uint32_t start_row = bctx->row_start + bctx->nrows_per_hvx * ith;
    const uint32_t end_row   = MIN(start_row + bctx->nrows_per_hvx, bctx->row_start + bctx->total_rows);
    if (start_row >= end_row) return;

    FARF(HIGH, "binary-scalar: %d/%d (%u:%u) row-size %u (%u)",
         ith, nth, start_row, end_row, nb01, bctx->dst_row_size_aligned);

    const struct htp_binary_vtcm_layout * layout = &bctx->vtcm_layout;
    uint8_t * src0_spad_base = VTCM_LAYOUT_PTR(uint8_t, bctx->vtcm_base, layout->off_src0) + (ith * layout->src0_bytes_per_hvx);
    uint8_t * dst_spad_base  = VTCM_LAYOUT_PTR(uint8_t, bctx->vtcm_base, layout->off_dst)  + (ith * layout->dst_bytes_per_hvx);
    size_t src0_spad_half    = layout->src0_spad_half_size;
    size_t dst_spad_half     = layout->dst_spad_half_size;
    const void * s1_table    = VTCM_LAYOUT_PTR(const void, bctx->vtcm_base, layout->off_src1);

    dma_queue * dma_q = th->dma_q;
    uint32_t ir_prefetch = start_row;
    int spad_idx = 0;

    for (int k = 0; k < 2 && ir_prefetch < end_row; k++) {
        uint32_t current_block_size = calc_block_size(bctx, ir_prefetch, end_row, ne01, ne02);
        uint32_t i03, i02, i01, rem;
        i03 = fastdiv(ir_prefetch, &bctx->src0_dim12_div);
        rem = ir_prefetch - i03 * (ne02 * ne01);
        i02 = fastdiv(rem, &bctx->src0_dim1_div);
        i01 = rem - i02 * ne01;

        dma_addr_t src0_curr = src0->data + i03 * nb03 + i02 * nb02 + i01 * nb01;
        dma_addr_t dst_curr  = dst->data  + i03 * nb3  + i02 * nb2  + i01 * nb1;

        uint8_t * s0_spad = src0_spad_base + spad_idx * src0_spad_half;
        uint8_t * d_spad  = dst_spad_base  + spad_idx * dst_spad_half;

        dma_queue_push(dma_q, dma_make_data(dst_curr, d_spad), nb1, bctx->dst_row_size_aligned, row_size_bytes, 0);
        dma_queue_push(dma_q, dma_make_data(s0_spad, src0_curr), bctx->src0_row_size_aligned, nb01, row_size_bytes,
                                                             current_block_size);
        ir_prefetch += current_block_size;
        spad_idx ^= 1;
    }

    struct htp_thread_trace * tr = th->trace;
    compute_scalar_t compute = (compute_scalar_t) bctx->compute;

    for (uint32_t ir = start_row; ir < end_row; ) {
        uint32_t current_block_size = calc_block_size(bctx, ir, end_row, ne01, ne02);

        uint8_t * d_spad  = (uint8_t *) dma_queue_pop(dma_q).src;
        uint8_t * s0_spad = (uint8_t *) dma_queue_pop(dma_q).dst;

        uint32_t i03, i02, i01, rem;
        i03 = fastdiv(ir, &bctx->src0_dim12_div);
        rem = ir - i03 * (ne02 * ne01);
        i02 = fastdiv(rem, &bctx->src0_dim1_div);
        i01 = rem - i02 * ne01;

        uint32_t i13 = fastmodulo(i03, ne13, &bctx->src1_dim3_div);
        uint32_t i12 = fastmodulo(i02, ne12, &bctx->src1_dim2_div);
        uint32_t i11 = fastmodulo(i01, ne11, &bctx->src1_dim1_div);
        const uint8_t * scalar_table = (const uint8_t *) s1_table +
            i13 * plane_stride + i12 * row_stride;

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) ir);
        compute(d_spad, s0_spad, scalar_table, i11, ne11, current_block_size,
                bctx->dst_row_size_aligned, bctx->src0_row_size_aligned, ne00);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) ir);

        dma_addr_t dst_curr = dst->data + i03 * nb3 + i02 * nb2 + i01 * nb1;
        dma_queue_push(dma_q, dma_make_data(dst_curr, d_spad), nb1, bctx->dst_row_size_aligned, row_size_bytes,
                                                                current_block_size);

        if (ir_prefetch < end_row) {
            uint32_t next_block_size = calc_block_size(bctx, ir_prefetch, end_row, ne01, ne02);
            uint32_t p03, p02, p01, prem;
            p03 = fastdiv(ir_prefetch, &bctx->src0_dim12_div);
            prem = ir_prefetch - p03 * (ne02 * ne01);
            p02 = fastdiv(prem, &bctx->src0_dim1_div);
            p01 = prem - p02 * ne01;
            dma_addr_t s0_next = src0->data + p03 * nb03 + p02 * nb02 + p01 * nb01;
            dma_queue_push(dma_q, dma_make_data(s0_spad, s0_next), bctx->src0_row_size_aligned, nb01, row_size_bytes,
                                                               next_block_size);
            ir_prefetch += next_block_size;
        }
        ir += current_block_size;
    }

    dma_queue_flush(dma_q);
}

// 2. Vector Same Shape (ne1x == ne0x) or Simple Broadcast
static void binary_thread_vector_same_shape(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct htp_binary_context * bctx = (struct htp_binary_context *) data;
    struct htp_ops_context * octx = bctx->octx;
    htp_binary_preamble;

    const uint32_t row_size_bytes = bctx->row_size_bytes;
    const uint32_t start_row = bctx->row_start + bctx->nrows_per_hvx * ith;
    const uint32_t end_row   = MIN(start_row + bctx->nrows_per_hvx, bctx->row_start + bctx->total_rows);
    if (start_row >= end_row) return;

    FARF(HIGH, "binary-same-shape: %d/%d (%u:%u) row-size %u (%u)",
         ith, nth, start_row, end_row, nb01, bctx->dst_row_size_aligned);

    const struct htp_binary_vtcm_layout * layout = &bctx->vtcm_layout;
    uint8_t * src0_spad_base = VTCM_LAYOUT_PTR(uint8_t, bctx->vtcm_base, layout->off_src0) + (ith * layout->src0_bytes_per_hvx);
    uint8_t * src1_spad_base = VTCM_LAYOUT_PTR(uint8_t, bctx->vtcm_base, layout->off_src1) + (ith * layout->src1_bytes_per_hvx);
    uint8_t * dst_spad_base  = VTCM_LAYOUT_PTR(uint8_t, bctx->vtcm_base, layout->off_dst)  + (ith * layout->dst_bytes_per_hvx);

    size_t src0_spad_half = layout->src0_spad_half_size;
    size_t src1_spad_half = layout->src1_spad_half_size;
    size_t dst_spad_half  = layout->dst_spad_half_size;

    dma_queue * dma_q = th->dma_q;
    const uint32_t n_srcs = bctx->n_srcs;
    uint32_t ir_prefetch = start_row;
    int spad_idx = 0;

    for (int k = 0; k < 2 && ir_prefetch < end_row; k++) {
        uint32_t current_block_size = calc_block_size(bctx, ir_prefetch, end_row, ne01, ne02);
        uint32_t i03, i02, i01, rem;
        i03 = fastdiv(ir_prefetch, &bctx->src0_dim12_div);
        rem = ir_prefetch - i03 * (ne02 * ne01);
        i02 = fastdiv(rem, &bctx->src0_dim1_div);
        i01 = rem - i02 * ne01;

        dma_addr_t src0_curr = src0->data + i03 * nb03 + i02 * nb02 + i01 * nb01;
        dma_addr_t dst_curr  = dst->data  + i03 * nb3  + i02 * nb2  + i01 * nb1;

        uint8_t * s0_spad = src0_spad_base + spad_idx * src0_spad_half;
        uint8_t * s1_spad = src1_spad_base + spad_idx * src1_spad_half;
        uint8_t * d_spad  = dst_spad_base  + spad_idx * dst_spad_half;

        dma_queue_push(dma_q, dma_make_data(dst_curr, d_spad), nb1, bctx->dst_row_size_aligned, row_size_bytes, 0);
        dma_queue_push(dma_q, dma_make_data(s0_spad, src0_curr), bctx->src0_row_size_aligned, nb01, row_size_bytes, current_block_size);
        for (uint32_t s = 1; s < n_srcs; s++) {
            const struct htp_tensor * src_s = octx->src[s];
            uint32_t is3 = (src_s->ne[3] == 1) ? 0 : i03;
            uint32_t is2 = (src_s->ne[2] == 1) ? 0 : i02;
            uint32_t is1 = (src_s->ne[1] == 1) ? 0 : i01;
            dma_addr_t s_curr = src_s->data + is3 * src_s->nb[3] + is2 * src_s->nb[2] + is1 * src_s->nb[1];
            uint8_t * s_spad = s1_spad + (s - 1) * 2 * src1_spad_half;
            dma_queue_push(dma_q, dma_make_data(s_spad, s_curr), bctx->src1_row_size_aligned, src_s->nb[1], row_size_bytes, current_block_size);
        }
        ir_prefetch += current_block_size;
        spad_idx ^= 1;
    }

    struct htp_thread_trace * tr = th->trace;
    compute_same_shape_t compute = (compute_same_shape_t) bctx->compute;

    for (uint32_t ir = start_row; ir < end_row; ) {
        uint32_t current_block_size = calc_block_size(bctx, ir, end_row, ne01, ne02);
        uint8_t * d_spad  = (uint8_t *) dma_queue_pop(dma_q).src;
        uint8_t * s0_spad = (uint8_t *) dma_queue_pop(dma_q).dst;
        uint8_t * s1_spad = (uint8_t *) dma_queue_pop(dma_q).dst;

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) ir);
        compute(d_spad, s0_spad, s1_spad, current_block_size,
                bctx->dst_row_size_aligned, bctx->src0_row_size_aligned, bctx->src1_row_size_aligned, ne00);
        for (uint32_t s = 2; s < n_srcs; s++) {
            uint8_t * ss_spad = (uint8_t *) dma_queue_pop(dma_q).dst;
            compute(d_spad, d_spad, ss_spad, current_block_size,
                    bctx->dst_row_size_aligned, bctx->dst_row_size_aligned, bctx->src1_row_size_aligned, ne00);
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) ir);

        uint32_t i03, i02, i01, rem;
        i03 = fastdiv(ir, &bctx->src0_dim12_div);
        rem = ir - i03 * (ne02 * ne01);
        i02 = fastdiv(rem, &bctx->src0_dim1_div);
        i01 = rem - i02 * ne01;
        dma_addr_t dst_curr = dst->data + i03 * nb3 + i02 * nb2 + i01 * nb1;
        dma_queue_push(dma_q, dma_make_data(dst_curr, d_spad), nb1, bctx->dst_row_size_aligned, row_size_bytes, current_block_size);

        if (ir_prefetch < end_row) {
            uint32_t next_block_size = calc_block_size(bctx, ir_prefetch, end_row, ne01, ne02);
            uint32_t p03, p02, p01, prem;
            p03 = fastdiv(ir_prefetch, &bctx->src0_dim12_div);
            prem = ir_prefetch - p03 * (ne02 * ne01);
            p02 = fastdiv(prem, &bctx->src0_dim1_div);
            p01 = prem - p02 * ne01;

            dma_addr_t s0_next = src0->data + p03 * nb03 + p02 * nb02 + p01 * nb01;
            dma_queue_push(dma_q, dma_make_data(s0_spad, s0_next), bctx->src0_row_size_aligned, nb01, row_size_bytes, next_block_size);

            for (uint32_t s = 1; s < n_srcs; s++) {
                const struct htp_tensor * src_s = octx->src[s];
                uint32_t ps3 = (src_s->ne[3] == 1) ? 0 : p03;
                uint32_t ps2 = (src_s->ne[2] == 1) ? 0 : p02;
                uint32_t ps1 = (src_s->ne[1] == 1) ? 0 : p01;
                dma_addr_t s_next = src_s->data + ps3 * src_s->nb[3] + ps2 * src_s->nb[2] + ps1 * src_s->nb[1];
                uint8_t * s_spad = s1_spad + (s - 1) * 2 * src1_spad_half;
                dma_queue_push(dma_q, dma_make_data(s_spad, s_next), bctx->src1_row_size_aligned, src_s->nb[1], row_size_bytes, next_block_size);
            }

            ir_prefetch += next_block_size;
        }
        ir += current_block_size;
    }

    dma_queue_flush(dma_q);
}

// 3. Row Broadcast (ne11 == 1, ne12 == 1, single row src1)
static void binary_thread_vector_row_broadcast(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct htp_binary_context * bctx = (struct htp_binary_context *) data;
    struct htp_ops_context * octx = bctx->octx;
    htp_binary_preamble;

    const uint32_t row_size_bytes = bctx->row_size_bytes;
    const uint32_t start_row = bctx->row_start + bctx->nrows_per_hvx * ith;
    const uint32_t end_row   = MIN(start_row + bctx->nrows_per_hvx, bctx->row_start + bctx->total_rows);
    if (start_row >= end_row) return;

    FARF(HIGH, "binary-row-bcast: %d/%d (%u:%u) row-size %u (%u)",
         ith, nth, start_row, end_row, nb01, bctx->dst_row_size_aligned);

    const struct htp_binary_vtcm_layout * layout = &bctx->vtcm_layout;
    uint8_t * src0_spad_base = VTCM_LAYOUT_PTR(uint8_t, bctx->vtcm_base, layout->off_src0) + (ith * layout->src0_bytes_per_hvx);
    uint8_t * dst_spad_base  = VTCM_LAYOUT_PTR(uint8_t, bctx->vtcm_base, layout->off_dst)  + (ith * layout->dst_bytes_per_hvx);

    size_t src0_spad_half = layout->src0_spad_half_size;
    size_t dst_spad_half  = layout->dst_spad_half_size;

    dma_queue * dma_q = th->dma_q;
    uint32_t ir_prefetch = start_row;
    int spad_idx = 0;

    void * s1_ptr = VTCM_LAYOUT_PTR(void, bctx->vtcm_base, layout->off_src1);

    for (int k = 0; k < 2 && ir_prefetch < end_row; k++) {
        uint32_t current_block_size = calc_block_size(bctx, ir_prefetch, end_row, ne01, ne02);
        uint32_t i03 = fastdiv(ir_prefetch, &bctx->src0_dim12_div);
        uint32_t rem = ir_prefetch - i03 * (ne02 * ne01);
        uint32_t i02 = fastdiv(rem, &bctx->src0_dim1_div);
        uint32_t i01 = rem - i02 * ne01;

        dma_addr_t src0_curr = src0->data + i03 * nb03 + i02 * nb02 + i01 * nb01;
        dma_addr_t dst_curr  = dst->data  + i03 * nb3  + i02 * nb2  + i01 * nb1;

        uint8_t * s0_spad = src0_spad_base + spad_idx * src0_spad_half;
        uint8_t * d_spad  = dst_spad_base  + spad_idx * dst_spad_half;

        dma_queue_push(dma_q, dma_make_data(dst_curr, d_spad), nb1, bctx->dst_row_size_aligned, row_size_bytes, 0);
        dma_queue_push(dma_q, dma_make_data(s0_spad, src0_curr), bctx->src0_row_size_aligned, nb01, row_size_bytes, current_block_size);
        ir_prefetch += current_block_size;
        spad_idx ^= 1;
    }

    struct htp_thread_trace * tr = th->trace;
    compute_row_bcast_t compute = (compute_row_bcast_t) bctx->compute;

    for (uint32_t ir = start_row; ir < end_row; ) {
        uint32_t current_block_size = calc_block_size(bctx, ir, end_row, ne01, ne02);
        uint8_t * d_spad  = (uint8_t *) dma_queue_pop(dma_q).src;
        uint8_t * s0_spad = (uint8_t *) dma_queue_pop(dma_q).dst;

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) ir);
        compute(d_spad, s0_spad, (const uint8_t *)s1_ptr, current_block_size,
                bctx->dst_row_size_aligned, bctx->src0_row_size_aligned, ne00);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) ir);

        uint32_t i03 = fastdiv(ir, &bctx->src0_dim12_div);
        uint32_t rem = ir - i03 * (ne02 * ne01);
        uint32_t i02 = fastdiv(rem, &bctx->src0_dim1_div);
        uint32_t i01 = rem - i02 * ne01;
        dma_addr_t dst_curr = dst->data + i03 * nb3 + i02 * nb2 + i01 * nb1;
        dma_queue_push(dma_q, dma_make_data(dst_curr, d_spad), nb1, bctx->dst_row_size_aligned, row_size_bytes, current_block_size);

        if (ir_prefetch < end_row) {
            uint32_t next_block_size = calc_block_size(bctx, ir_prefetch, end_row, ne01, ne02);
            uint32_t p03, p02, p01, prem;
            p03  = fastdiv(ir_prefetch, &bctx->src0_dim12_div);
            prem = ir_prefetch - p03 * (ne02 * ne01);
            p02  = fastdiv(prem, &bctx->src0_dim1_div);
            p01  = prem - p02 * ne01;
            dma_addr_t s0_next = src0->data + p03 * nb03 + p02 * nb02 + p01 * nb01;
            dma_queue_push(dma_q, dma_make_data(s0_spad, s0_next), bctx->src0_row_size_aligned, nb01, row_size_bytes, next_block_size);
            ir_prefetch += next_block_size;
        }
        ir += current_block_size;
    }

    dma_queue_flush(dma_q);
}

// 4. Vector Complex (ne10 == ne00, complex broadcast)
static void binary_thread_vector_complex(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct htp_binary_context * bctx = (struct htp_binary_context *) data;
    struct htp_ops_context * octx = bctx->octx;
    htp_binary_preamble;

    const uint32_t row_size_bytes = bctx->row_size_bytes;
    const uint32_t start_row = bctx->row_start + bctx->nrows_per_hvx * ith;
    const uint32_t end_row   = MIN(start_row + bctx->nrows_per_hvx, bctx->row_start + bctx->total_rows);
    if (start_row >= end_row) return;

    FARF(HIGH, "binary-complex: %d/%d (%u:%u) row-size %u (%u)",
         ith, nth, start_row, end_row, nb01, bctx->dst_row_size_aligned);

    const struct htp_binary_vtcm_layout * layout = &bctx->vtcm_layout;
    uint8_t * src0_spad_base = VTCM_LAYOUT_PTR(uint8_t, bctx->vtcm_base, layout->off_src0) + (ith * layout->src0_bytes_per_hvx);
    uint8_t * dst_spad_base  = VTCM_LAYOUT_PTR(uint8_t, bctx->vtcm_base, layout->off_dst)  + (ith * layout->dst_bytes_per_hvx);
    size_t src0_spad_half    = layout->src0_spad_half_size;
    size_t dst_spad_half     = layout->dst_spad_half_size;
    const uint8_t * vtcm_src1 = VTCM_LAYOUT_PTR(const uint8_t, bctx->vtcm_base, layout->off_src1);

    const uint32_t elem_size = (src0->type == HTP_TYPE_F32) ? sizeof(float) : sizeof(_Float16);
    const size_t vtcm_row_stride   = (size_t) ne10 * elem_size;
    const size_t vtcm_plane_stride = (size_t) ne11 * vtcm_row_stride;
    const size_t vtcm_vol_stride   = (size_t) ne12 * vtcm_plane_stride;

    dma_queue * dma_q = th->dma_q;
    uint32_t ir_prefetch = start_row;
    int spad_idx = 0;

    for (int k = 0; k < 2 && ir_prefetch < end_row; k++) {
        uint32_t current_block_size = calc_block_size(bctx, ir_prefetch, end_row, ne01, ne02);
        uint32_t i03 = fastdiv(ir_prefetch, &bctx->src0_dim12_div);
        uint32_t rem = ir_prefetch - i03 * (ne02 * ne01);
        uint32_t i02 = fastdiv(rem, &bctx->src0_dim1_div);
        uint32_t i01 = rem - i02 * ne01;

        dma_addr_t src0_curr = src0->data + i03 * nb03 + i02 * nb02 + i01 * nb01;
        dma_addr_t dst_curr  = dst->data  + i03 * nb3  + i02 * nb2  + i01 * nb1;

        uint8_t * s0_spad = src0_spad_base + spad_idx * src0_spad_half;
        uint8_t * d_spad  = dst_spad_base  + spad_idx * dst_spad_half;

        dma_queue_push(dma_q, dma_make_data(dst_curr, d_spad), nb1, bctx->dst_row_size_aligned, row_size_bytes, 0);
        dma_queue_push(dma_q, dma_make_data(s0_spad, src0_curr), bctx->src0_row_size_aligned, nb01, row_size_bytes, current_block_size);
        ir_prefetch += current_block_size;
        spad_idx ^= 1;
    }

    struct htp_thread_trace * tr = th->trace;
    compute_complex_t compute = (compute_complex_t) bctx->compute;

    for (uint32_t ir = start_row; ir < end_row; ) {
        uint32_t current_block_size = calc_block_size(bctx, ir, end_row, ne01, ne02);
        uint8_t * d_spad = (uint8_t *) dma_queue_pop(dma_q).src;
        uint8_t * s0_spad = (uint8_t *) dma_queue_pop(dma_q).dst;

        uint32_t i03 = fastdiv(ir, &bctx->src0_dim12_div);
        uint32_t rem = ir - i03 * (ne02 * ne01);
        uint32_t i02 = fastdiv(rem, &bctx->src0_dim1_div);
        uint32_t i01 = rem - i02 * ne01;

        uint32_t i13 = fastmodulo(i03, ne13, &bctx->src1_dim3_div);
        uint32_t i12 = fastmodulo(i02, ne12, &bctx->src1_dim2_div);
        const uint8_t * src1_plane = vtcm_src1 + i13 * vtcm_vol_stride + i12 * vtcm_plane_stride;

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) ir);
        compute(d_spad, s0_spad, src1_plane, i01, ne11, &bctx->src1_dim1_div, vtcm_row_stride,
                current_block_size, bctx->dst_row_size_aligned, bctx->src0_row_size_aligned, ne00);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) ir);

        dma_addr_t dst_curr = dst->data + i03 * nb3 + i02 * nb2 + i01 * nb1;
        dma_queue_push(dma_q, dma_make_data(dst_curr, d_spad), nb1, bctx->dst_row_size_aligned, row_size_bytes, current_block_size);

        if (ir_prefetch < end_row) {
            uint32_t next_block_size = calc_block_size(bctx, ir_prefetch, end_row, ne01, ne02);
            uint32_t p03, p02, p01, prem;
            p03  = fastdiv(ir_prefetch, &bctx->src0_dim12_div);
            prem = ir_prefetch - p03 * (ne02 * ne01);
            p02  = fastdiv(prem, &bctx->src0_dim1_div);
            p01  = prem - p02 * ne01;
            dma_addr_t s0_next = src0->data + p03 * nb03 + p02 * nb02 + p01 * nb01;
            dma_queue_push(dma_q, dma_make_data(s0_spad, s0_next), bctx->src0_row_size_aligned, nb01, row_size_bytes, next_block_size);
            ir_prefetch += next_block_size;
        }
        ir += current_block_size;
    }

    dma_queue_flush(dma_q);
}

// 5. Element Repeat (ne10 != ne00)
static void binary_thread_element_repeat(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct htp_binary_context * bctx = (struct htp_binary_context *) data;
    struct htp_ops_context * octx = bctx->octx;
    htp_binary_preamble;

    const uint32_t row_size_bytes = bctx->row_size_bytes;
    const uint32_t start_row = bctx->row_start + bctx->nrows_per_hvx * ith;
    const uint32_t end_row   = MIN(start_row + bctx->nrows_per_hvx, bctx->row_start + bctx->total_rows);
    if (start_row >= end_row) return;

    const struct htp_binary_vtcm_layout * layout = &bctx->vtcm_layout;
    uint8_t * src0_spad_base = VTCM_LAYOUT_PTR(uint8_t, bctx->vtcm_base, layout->off_src0) + (ith * layout->src0_bytes_per_hvx);
    uint8_t * dst_spad_base  = VTCM_LAYOUT_PTR(uint8_t, bctx->vtcm_base, layout->off_dst)  + (ith * layout->dst_bytes_per_hvx);
    size_t src0_spad_half    = layout->src0_spad_half_size;
    size_t dst_spad_half     = layout->dst_spad_half_size;
    const uint8_t * vtcm_src1 = VTCM_LAYOUT_PTR(const uint8_t, bctx->vtcm_base, layout->off_src1);

    const uint32_t elem_size = (src0->type == HTP_TYPE_F32) ? sizeof(float) : sizeof(_Float16);
    const size_t vtcm_row_stride   = (size_t) ne10 * elem_size;
    const size_t vtcm_plane_stride = (size_t) ne11 * vtcm_row_stride;
    const size_t vtcm_vol_stride   = (size_t) ne12 * vtcm_plane_stride;

    FARF(HIGH, "binary-repeat: %d/%d (%u:%u) row-size %u (%u)",
         ith, nth, start_row, end_row, nb01, bctx->dst_row_size_aligned);

    dma_queue * dma_q = th->dma_q;
    uint32_t ir_prefetch = start_row;
    int spad_idx = 0;

    for (int k = 0; k < 2 && ir_prefetch < end_row; k++) {
        uint32_t current_block_size = calc_block_size(bctx, ir_prefetch, end_row, ne01, ne02);
        uint32_t i03 = fastdiv(ir_prefetch, &bctx->src0_dim12_div);
        uint32_t rem = ir_prefetch - i03 * (ne02 * ne01);
        uint32_t i02 = fastdiv(rem, &bctx->src0_dim1_div);
        uint32_t i01 = rem - i02 * ne01;

        dma_addr_t src0_curr = src0->data + i03 * nb03 + i02 * nb02 + i01 * nb01;
        dma_addr_t dst_curr  = dst->data  + i03 * nb3  + i02 * nb2  + i01 * nb1;

        uint8_t * s0_spad = src0_spad_base + spad_idx * src0_spad_half;
        uint8_t * d_spad  = dst_spad_base  + spad_idx * dst_spad_half;

        dma_queue_push(dma_q, dma_make_data(dst_curr, d_spad), nb1, bctx->dst_row_size_aligned, row_size_bytes, 0);
        dma_queue_push(dma_q, dma_make_data(s0_spad, src0_curr), bctx->src0_row_size_aligned, nb01, row_size_bytes, current_block_size);
        ir_prefetch += current_block_size;
        spad_idx ^= 1;
    }

    struct htp_thread_trace * tr = th->trace;
    compute_repeat_t compute = (compute_repeat_t) bctx->compute;

    for (uint32_t ir = start_row; ir < end_row; ) {
        uint32_t current_block_size = calc_block_size(bctx, ir, end_row, ne01, ne02);
        uint8_t * d_spad  = (uint8_t *) dma_queue_pop(dma_q).src;
        uint8_t * s0_spad = (uint8_t *) dma_queue_pop(dma_q).dst;

        uint32_t i03 = fastdiv(ir, &bctx->src0_dim12_div);
        uint32_t rem = ir - i03 * (ne02 * ne01);
        uint32_t i02 = fastdiv(rem, &bctx->src0_dim1_div);
        uint32_t i01 = rem - i02 * ne01;

        uint32_t i13 = fastmodulo(i03, ne13, &bctx->src1_dim3_div);
        uint32_t i12 = fastmodulo(i02, ne12, &bctx->src1_dim2_div);
        const uint8_t * src1_plane = vtcm_src1 + i13 * vtcm_vol_stride + i12 * vtcm_plane_stride;

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) ir);
        compute(d_spad, s0_spad, src1_plane, i01, ne11, &bctx->src1_dim1_div, vtcm_row_stride,
                current_block_size, bctx->dst_row_size_aligned, bctx->src0_row_size_aligned, ne00, ne10);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) ir);

        dma_addr_t dst_curr = dst->data + i03 * nb3 + i02 * nb2 + i01 * nb1;
        dma_queue_push(dma_q, dma_make_data(dst_curr, d_spad), nb1, bctx->dst_row_size_aligned, row_size_bytes, current_block_size);

        if (ir_prefetch < end_row) {
            uint32_t next_block_size = calc_block_size(bctx, ir_prefetch, end_row, ne01, ne02);
            uint32_t p03, p02, p01, prem;
            p03  = fastdiv(ir_prefetch, &bctx->src0_dim12_div);
            prem = ir_prefetch - p03 * (ne02 * ne01);
            p02  = fastdiv(prem, &bctx->src0_dim1_div);
            p01  = prem - p02 * ne01;
            dma_addr_t s0_next = src0->data + p03 * nb03 + p02 * nb02 + p01 * nb01;
            dma_queue_push(dma_q, dma_make_data(s0_spad, s0_next), bctx->src0_row_size_aligned, nb01, row_size_bytes, next_block_size);
            ir_prefetch += next_block_size;
        }
        ir += current_block_size;
    }

    dma_queue_flush(dma_q);
}

// 6. ADD_ID (src1 gathered via src2 indices)
static void binary_thread_add_id_f32(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct htp_binary_context * bctx = (struct htp_binary_context *) data;
    struct htp_ops_context * octx = bctx->octx;

    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * src1 = octx->src[1];
    const struct htp_tensor * dst  = octx->dst;

    const uint32_t ne00 = src0->ne[0];
    const uint32_t ne01 = src0->ne[1];
    const uint32_t ne02 = src0->ne[2];
    const uint32_t ne03 = src0->ne[3];

    const uint32_t nb01 = src0->nb[1];
    const uint32_t nb02 = src0->nb[2];
    const uint32_t nb03 = src0->nb[3];
    const uint32_t src1_stride = bctx->src1_row_size_aligned;

    const uint32_t nb1 = dst->nb[1];
    const uint32_t nb2 = dst->nb[2];
    const uint32_t nb3 = dst->nb[3];

    const uint32_t row_size_bytes = bctx->row_size_bytes;
    const uint32_t start_row = bctx->row_start + bctx->nrows_per_hvx * ith;
    const uint32_t end_row   = MIN(start_row + bctx->nrows_per_hvx, bctx->row_start + bctx->total_rows);
    if (start_row >= end_row) return;

    const struct htp_binary_vtcm_layout * layout = &bctx->vtcm_layout;
    uint8_t * src0_spad_base = VTCM_LAYOUT_PTR(uint8_t, bctx->vtcm_base, layout->off_src0) + (ith * layout->src0_bytes_per_hvx);
    uint8_t * dst_spad_base  = VTCM_LAYOUT_PTR(uint8_t, bctx->vtcm_base, layout->off_dst)  + (ith * layout->dst_bytes_per_hvx);
    const uint8_t * vtcm_src1 = VTCM_LAYOUT_PTR(const uint8_t, bctx->vtcm_base, layout->off_src1);
    const int32_t * vtcm_src2 = VTCM_LAYOUT_PTR(const int32_t, bctx->vtcm_base, layout->off_src2);
    size_t src0_spad_half    = layout->src0_spad_half_size;
    size_t dst_spad_half     = layout->dst_spad_half_size;

    dma_queue * dma_q = th->dma_q;
    uint32_t ir_prefetch = start_row;
    int spad_idx = 0;

    for (int k = 0; k < 2 && ir_prefetch < end_row; k++) {
        uint32_t current_block_size = calc_block_size(bctx, ir_prefetch, end_row, ne01, ne02);
        uint32_t i03 = fastdiv(ir_prefetch, &bctx->src0_dim12_div);
        uint32_t rem = ir_prefetch - i03 * (ne02 * ne01);
        uint32_t i02 = fastdiv(rem, &bctx->src0_dim1_div);
        uint32_t i01 = rem - i02 * ne01;

        dma_addr_t src0_curr = src0->data + i03 * nb03 + i02 * nb02 + i01 * nb01;
        dma_addr_t dst_curr  = dst->data  + i03 * nb3  + i02 * nb2  + i01 * nb1;

        uint8_t * s0_spad = src0_spad_base + spad_idx * src0_spad_half;
        uint8_t * d_spad  = dst_spad_base  + spad_idx * dst_spad_half;

        dma_queue_push(dma_q, dma_make_data(dst_curr, d_spad), nb1, bctx->dst_row_size_aligned, row_size_bytes, 0);
        dma_queue_push(dma_q, dma_make_data(s0_spad, src0_curr), bctx->src0_row_size_aligned, nb01, row_size_bytes, current_block_size);
        ir_prefetch += current_block_size;
        spad_idx ^= 1;
    }

    struct htp_thread_trace * tr = th->trace;

    for (uint32_t ir = start_row; ir < end_row; ) {
        uint32_t current_block_size = calc_block_size(bctx, ir, end_row, ne01, ne02);
        uint8_t * d_spad = (uint8_t *) dma_queue_pop(dma_q).src;
        uint8_t * s0_spad = (uint8_t *) dma_queue_pop(dma_q).dst;

        uint32_t i03 = fastdiv(ir, &bctx->src0_dim12_div);
        uint32_t rem = ir - i03 * (ne02 * ne01);
        uint32_t i02 = fastdiv(rem, &bctx->src0_dim1_div);
        uint32_t i01 = rem - i02 * ne01;

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) ir);
        compute_add_id_t compute = (compute_add_id_t) bctx->compute;
        compute(d_spad, s0_spad, vtcm_src1, vtcm_src2,
                i01, i02, ne01, src1_stride,
                current_block_size, bctx->dst_row_size_aligned, bctx->src0_row_size_aligned, ne00);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) ir);

        dma_addr_t dst_curr = dst->data + i03 * nb3 + i02 * nb2 + i01 * nb1;
        dma_queue_push(dma_q, dma_make_data(dst_curr, d_spad), nb1, bctx->dst_row_size_aligned, row_size_bytes, current_block_size);

        if (ir_prefetch < end_row) {
             uint32_t next_block_size = calc_block_size(bctx, ir_prefetch, end_row, ne01, ne02);
             uint32_t p03, p02, p01, prem;
             p03  = fastdiv(ir_prefetch, &bctx->src0_dim12_div);
             prem = ir_prefetch - p03 * (ne02 * ne01);
             p02  = fastdiv(prem, &bctx->src0_dim1_div);
             p01  = prem - p02 * ne01;
             dma_addr_t s0_next = src0->data + p03 * nb03 + p02 * nb02 + p01 * nb01;
             dma_queue_push(dma_q, dma_make_data(s0_spad, s0_next), bctx->src0_row_size_aligned, nb01, row_size_bytes, next_block_size);
             ir_prefetch += next_block_size;
        }
        ir += current_block_size;
    }

    dma_queue_flush(dma_q);
}

static inline void hvx_div_scalar_f32(uint8_t * restrict dst, const uint8_t * restrict src, const float val, const uint32_t num_elems) {
    hvx_mul_scalar_f32(dst, src, 1.0f / val, num_elems);
}

static inline void hvx_div_scalar_f16(uint8_t * restrict dst, const uint8_t * restrict src, const _Float16 val, const uint32_t num_elems) {
    hvx_div_scalar_f16_aa(dst, src, val, num_elems);
}

typedef void (*compute_binary_chunked_t)(
    uint8_t * restrict dst,
    const uint8_t * restrict src0,
    const uint8_t * restrict src1,
    const uint32_t num_elems
);

typedef void (*compute_binary_scalar_chunked_f32_t)(
    uint8_t * restrict dst,
    const uint8_t * restrict src0,
    const float val,
    const uint32_t num_elems
);

typedef void (*compute_binary_scalar_chunked_f16_t)(
    uint8_t * restrict dst,
    const uint8_t * restrict src0,
    const _Float16 val,
    const uint32_t num_elems
);

struct binary_chunked_context {
    struct htp_ops_context * octx;
    struct htp_binary_vtcm_layout vtcm_layout;
    uint8_t *                vtcm_base;
    uint32_t                 elem_start;
    uint32_t                 nelem;
    uint32_t                 chunk_size;
    uint32_t                 chunks_per_hvx;
    uint32_t                 total_chunks;
    uint32_t                 n_srcs;
    bool                     is_scalar;
    float                    scalar_f32;
    _Float16                 scalar_f16;
    compute_binary_chunked_t compute;
    compute_binary_scalar_chunked_f32_t compute_scalar_f32;
    compute_binary_scalar_chunked_f16_t compute_scalar_f16;
};

static void binary_thread_chunked(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct binary_chunked_context * ctx = (struct binary_chunked_context *) data;
    struct htp_ops_context * octx = ctx->octx;
    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * dst  = octx->dst;

    const uint32_t start_chunk = ctx->chunks_per_hvx * ith;
    const uint32_t end_chunk   = MIN(start_chunk + ctx->chunks_per_hvx, ctx->total_chunks);
    if (start_chunk >= end_chunk) {
        return;
    }

    const uint32_t src0_type   = src0->type;
    const size_t   elem_size   = (src0_type == HTP_TYPE_F32) ? sizeof(float) : sizeof(_Float16);
    const uint32_t chunk_size  = ctx->chunk_size;
    const size_t   chunk_bytes = ctx->vtcm_layout.src0_spad_half_size;

    FARF(HIGH, "binary-chunked: %d/%d (%u:%u) chunks %u elems %u",
         ith, nth, start_chunk, end_chunk, ctx->total_chunks, ctx->nelem);

    const struct htp_binary_vtcm_layout * layout = &ctx->vtcm_layout;
    uint8_t * src0_spad_base = VTCM_LAYOUT_PTR(uint8_t, ctx->vtcm_base, layout->off_src0) + (ith * layout->src0_bytes_per_hvx);
    uint8_t * src1_spad_base = ctx->is_scalar ? NULL : (VTCM_LAYOUT_PTR(uint8_t, ctx->vtcm_base, layout->off_src1) + (ith * layout->src1_bytes_per_hvx));
    uint8_t * dst_spad_base  = VTCM_LAYOUT_PTR(uint8_t, ctx->vtcm_base, layout->off_dst)  + (ith * layout->dst_bytes_per_hvx);

    dma_queue * dma_q = th->dma_q;
    const uint32_t n_srcs = ctx->n_srcs;
    uint32_t prefetch_chunk = start_chunk;
    int spad_idx = 0;

    for (int k = 0; k < 2 && prefetch_chunk < end_chunk; k++) {
        const uint32_t c_start   = ctx->elem_start + prefetch_chunk * chunk_size;
        const uint32_t c_end     = MIN(c_start + chunk_size, ctx->elem_start + ctx->nelem);
        const uint32_t cur_elems = c_end - c_start;
        const uint32_t cur_bytes = cur_elems * elem_size;

        dma_addr_t s0_curr = src0->data + (size_t) c_start * elem_size;
        dma_addr_t d_curr  = dst->data  + (size_t) c_start * elem_size;

        uint8_t * s0_spad = src0_spad_base + spad_idx * chunk_bytes;
        uint8_t * d_spad  = dst_spad_base  + spad_idx * chunk_bytes;

        dma_queue_push(dma_q, dma_make_data(d_curr, d_spad), chunk_bytes, chunk_bytes, cur_bytes, 0);
        dma_queue_push(dma_q, dma_make_data(s0_spad, s0_curr), chunk_bytes, chunk_bytes, cur_bytes, 1);
        if (!ctx->is_scalar) {
            uint8_t * s1_spad = src1_spad_base + spad_idx * chunk_bytes;
            for (uint32_t s = 1; s < n_srcs; s++) {
                dma_addr_t s_curr = octx->src[s]->data + (size_t) c_start * elem_size;
                uint8_t * s_spad  = s1_spad + (s - 1) * 2 * chunk_bytes;
                dma_queue_push(dma_q, dma_make_data(s_spad, s_curr), chunk_bytes, chunk_bytes, cur_bytes, 1);
            }
        }

        prefetch_chunk++;
        spad_idx ^= 1;
    }

    struct htp_thread_trace * tr = th->trace;

    for (uint32_t c = start_chunk; c < end_chunk; c++) {
        const uint32_t c_start   = ctx->elem_start + c * chunk_size;
        const uint32_t c_end     = MIN(c_start + chunk_size, ctx->elem_start + ctx->nelem);
        const uint32_t cur_elems = c_end - c_start;
        const uint32_t cur_bytes = cur_elems * elem_size;

        uint8_t * d_spad  = (uint8_t *) dma_queue_pop(dma_q).src;
        uint8_t * s0_spad = (uint8_t *) dma_queue_pop(dma_q).dst;
        uint8_t * s1_spad = ctx->is_scalar ? NULL : (uint8_t *) dma_queue_pop(dma_q).dst;

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) c);
        if (ctx->is_scalar) {
            if (src0_type == HTP_TYPE_F32) {
                ctx->compute_scalar_f32(d_spad, s0_spad, ctx->scalar_f32, cur_elems);
            } else {
                ctx->compute_scalar_f16(d_spad, s0_spad, ctx->scalar_f16, cur_elems);
            }
        } else {
            ctx->compute(d_spad, s0_spad, s1_spad, cur_elems);
            for (uint32_t s = 2; s < n_srcs; s++) {
                uint8_t * s_spad = (uint8_t *) dma_queue_pop(dma_q).dst;
                ctx->compute(d_spad, d_spad, s_spad, cur_elems);
            }
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) c);

        dma_addr_t dst_curr = dst->data + (size_t) c_start * elem_size;
        dma_queue_push(dma_q, dma_make_data(dst_curr, d_spad), chunk_bytes, chunk_bytes, cur_bytes, 1);

        if (prefetch_chunk < end_chunk) {
            const uint32_t pc_start  = ctx->elem_start + prefetch_chunk * chunk_size;
            const uint32_t pc_end    = MIN(pc_start + chunk_size, ctx->elem_start + ctx->nelem);
            const uint32_t p_elems   = pc_end - pc_start;
            const uint32_t p_bytes   = p_elems * elem_size;

            dma_addr_t s0_next = src0->data + (size_t) pc_start * elem_size;
            dma_queue_push(dma_q, dma_make_data(s0_spad, s0_next), chunk_bytes, chunk_bytes, p_bytes, 1);
            if (!ctx->is_scalar) {
                for (uint32_t s = 1; s < n_srcs; s++) {
                    dma_addr_t s_next = octx->src[s]->data + (size_t) pc_start * elem_size;
                    uint8_t * s_spad  = s1_spad + (s - 1) * 2 * chunk_bytes;
                    dma_queue_push(dma_q, dma_make_data(s_spad, s_next), chunk_bytes, chunk_bytes, p_bytes, 1);
                }
            }

            prefetch_chunk++;
        }
    }

    dma_queue_flush(dma_q);
}


static int execute_op_binary(struct htp_ops_context * octx) {
    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * src1 = octx->src[1];
    const struct htp_tensor * dst  = octx->dst;
    const struct htp_binary_kernel_params * kparams = (const struct htp_binary_kernel_params *) octx->kernel_params;
    const uint32_t n_srcs = kparams->n_srcs > 2 ? kparams->n_srcs : 2;

    const uint32_t src0_nrows = src0->ne[1] * src0->ne[2] * src0->ne[3];

    // Use packed row sizes for VTCM allocation and alignment
    const uint32_t src0_type = octx->src[0]->type;
    const size_t elem_size = (src0_type == HTP_TYPE_F32) ? sizeof(float) : sizeof(_Float16);
    const size_t src0_row_size = src0->ne[0] * elem_size;
    const size_t src1_row_size = src1->ne[0] * elem_size;
    const size_t dst_row_size  = dst->ne[0]  * elem_size;

    if (kparams->kernel_type == HTP_BINARY_KERNEL_CHUNKED) {
        const bool is_scalar = kparams->is_scalar;

        compute_binary_chunked_t compute = NULL;
        compute_binary_scalar_chunked_f32_t compute_scalar_f32 = NULL;
        compute_binary_scalar_chunked_f16_t compute_scalar_f16 = NULL;

        if (is_scalar) {
            if (src0_type == HTP_TYPE_F32) {
                switch (octx->op) {
                    case HTP_OP_ADD: compute_scalar_f32 = hvx_add_scalar_f32; break;
                    case HTP_OP_SUB: compute_scalar_f32 = hvx_sub_scalar_f32; break;
                    case HTP_OP_MUL: compute_scalar_f32 = hvx_mul_scalar_f32; break;
                    case HTP_OP_DIV: compute_scalar_f32 = hvx_div_scalar_f32; break;
                    default: break;
                }
            } else if (src0_type == HTP_TYPE_F16) {
                switch (octx->op) {
                    case HTP_OP_ADD: compute_scalar_f16 = hvx_add_scalar_f16; break;
                    case HTP_OP_SUB: compute_scalar_f16 = hvx_sub_scalar_f16; break;
                    case HTP_OP_MUL: compute_scalar_f16 = hvx_mul_scalar_f16; break;
                    case HTP_OP_DIV: compute_scalar_f16 = hvx_div_scalar_f16; break;
                    default: break;
                }
            }
            if (!compute_scalar_f32 && !compute_scalar_f16) {
                return HTP_STATUS_NO_SUPPORT;
            }
        } else {
            if (src0_type == HTP_TYPE_F32) {
                switch (octx->op) {
                    case HTP_OP_ADD: compute = hvx_add_f32; break;
                    case HTP_OP_SUB: compute = hvx_sub_f32; break;
                    case HTP_OP_MUL: compute = hvx_mul_f32; break;
                    case HTP_OP_DIV: compute = hvx_div_f32; break;
                    default: break;
                }
            } else if (src0_type == HTP_TYPE_F16) {
                switch (octx->op) {
                    case HTP_OP_ADD: compute = hvx_add_f16; break;
                    case HTP_OP_SUB: compute = hvx_sub_f16; break;
                    case HTP_OP_MUL: compute = hvx_mul_f16; break;
                    case HTP_OP_DIV: compute = hvx_div_f16; break;
                    default: break;
                }
            }
            if (!compute) {
                return HTP_STATUS_NO_SUPPORT;
            }
        }

        const uint32_t total_elems = (uint32_t) (src0->ne[0] * src0->ne[1] * src0->ne[2] * src0->ne[3]);
        if (total_elems == 0) {
            return HTP_STATUS_OK;
        }

        uint32_t elem_start = 0;
        uint32_t nelem      = total_elems;
        const uint32_t elems_per_line = (src0_type == HTP_TYPE_F32) ? 32 : 64;

        if (octx->ctx->mdev.count > 1) {
            bool can_split = htp_tensor_mdev_data_aligned(dst) &&
                             htp_tensor_mdev_data_aligned(src0) &&
                             (is_scalar || htp_tensor_mdev_data_aligned(src1)) &&
                             htp_tensor_is_contiguous(dst, elem_size) &&
                             htp_tensor_is_contiguous(src0, elem_size) &&
                             (is_scalar || htp_tensor_is_contiguous(src1, elem_size));
            for (uint32_t s = 2; can_split && s < n_srcs; s++) {
                can_split = htp_tensor_mdev_data_aligned(octx->src[s]) &&
                            htp_tensor_is_contiguous(octx->src[s], elem_size);
            }
            const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(
                total_elems, can_split ? elems_per_line : 0,
                octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
            elem_start = range.start;
            nelem      = range.count;
        }

        if (nelem == 0) {
            return HTP_STATUS_OK;
        }

        if (!htp_ops_context_set_n_hvx(octx, kparams->n_hvx)) {
            return HTP_STATUS_INVAL_PARAMS;
        }

        struct htp_binary_vtcm_layout vtcm_layout;
        htp_binary_vtcm_layout_build(&vtcm_layout, kparams, octx->ctx->vtcm_size);
        if (vtcm_layout.total_bytes == 0 || vtcm_layout.total_bytes > octx->ctx->vtcm_size) {
            return HTP_STATUS_VTCM_TOO_SMALL;
        }

        const uint32_t chunk_size = kparams->chunk_size;
        const uint32_t total_chunks = (nelem + chunk_size - 1) / chunk_size;
        const uint32_t n_hvx = (total_chunks >= 2) ? MIN(octx->n_hvx, total_chunks) : 1;
        const uint32_t chunks_per_hvx = (total_chunks + n_hvx - 1) / n_hvx;

        float scalar_f32 = 0.0f;
        _Float16 scalar_f16 = 0;
        if (is_scalar) {
            uint8_t * vtcm_src1 = VTCM_LAYOUT_PTR(uint8_t, octx->ctx->vtcm_base, vtcm_layout.off_src1);
            dma_queue * dma_q = octx->ctx->dma[0];
            dma_queue_push(dma_q, dma_make_data(vtcm_src1, src1->data), 128, 0, elem_size, 1);
            dma_queue_pop(dma_q);

            if (src0_type == HTP_TYPE_F32) {
                scalar_f32 = ((const float *) vtcm_src1)[0];
            } else {
                scalar_f16 = ((const _Float16 *) vtcm_src1)[0];
            }
        }

        struct binary_chunked_context cctx = {
            .octx                = octx,
            .vtcm_layout         = vtcm_layout,
            .vtcm_base           = (uint8_t *) octx->ctx->vtcm_base,
            .elem_start          = elem_start,
            .nelem               = nelem,
            .chunk_size          = chunk_size,
            .chunks_per_hvx      = chunks_per_hvx,
            .total_chunks        = total_chunks,
            .n_srcs              = n_srcs,
            .is_scalar           = is_scalar,
            .scalar_f32          = scalar_f32,
            .scalar_f16          = scalar_f16,
            .compute             = compute,
            .compute_scalar_f32  = compute_scalar_f32,
            .compute_scalar_f16  = compute_scalar_f16,
        };

        work_queue_run(octx->ctx->hvx_queue, binary_thread_chunked, &cctx, n_hvx);
        return HTP_STATUS_OK;
    }

    uint32_t row_start = 0;
    uint32_t nrows     = src0_nrows;

    if (octx->ctx->mdev.count > 1) {
        uint32_t rows_per_chunk = 0;
        htp_tensor_mdev_rows_per_chunk(dst, (uint32_t) elem_size, (uint32_t) dst_row_size, &rows_per_chunk);
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(src0_nrows, rows_per_chunk,
                                                       octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        row_start = range.start;
        nrows     = range.count;
    }

    if (nrows == 0) {
        return HTP_STATUS_OK;
    }

    if (!htp_ops_context_set_n_hvx(octx, kparams->n_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const uint32_t n_hvx = octx->n_hvx;
    const size_t src0_row_size_aligned = kparams->src0_row_size_aligned;
    const size_t src1_row_size_aligned = kparams->src1_row_size_aligned;
    const size_t dst_row_size_aligned  = kparams->dst_row_size_aligned;

    struct htp_binary_context bctx;
    bctx.vtcm_base = (uint8_t *) octx->ctx->vtcm_base;
    htp_binary_vtcm_layout_build(&bctx.vtcm_layout, kparams, octx->ctx->vtcm_size);

    if (bctx.vtcm_layout.rows_per_buffer == 0 || bctx.vtcm_layout.total_bytes > octx->ctx->vtcm_size) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    work_queue_func_t worker_func = NULL;
    void * compute_func = NULL;

    switch (kparams->kernel_type) {
        case HTP_BINARY_KERNEL_SAME_SHAPE:
            worker_func = binary_thread_vector_same_shape;
            if (src0_type == HTP_TYPE_F32) {
                switch (octx->op) {
                    case HTP_OP_ADD: compute_func = compute_same_shape_add_f32; break;
                    case HTP_OP_SUB: compute_func = compute_same_shape_sub_f32; break;
                    case HTP_OP_MUL: compute_func = compute_same_shape_mul_f32; break;
                    case HTP_OP_DIV: compute_func = compute_same_shape_div_f32; break;
                    default: break;
                }
            } else if (src0_type == HTP_TYPE_F16) {
                switch (octx->op) {
                    case HTP_OP_ADD: compute_func = compute_same_shape_add_f16; break;
                    case HTP_OP_SUB: compute_func = compute_same_shape_sub_f16; break;
                    case HTP_OP_MUL: compute_func = compute_same_shape_mul_f16; break;
                    case HTP_OP_DIV: compute_func = compute_same_shape_div_f16; break;
                    default: break;
                }
            }
            break;
        case HTP_BINARY_KERNEL_ROW_BCAST:
            worker_func = binary_thread_vector_row_broadcast;
            if (src0_type == HTP_TYPE_F32) {
                switch (octx->op) {
                    case HTP_OP_ADD: compute_func = compute_row_bcast_add_f32; break;
                    case HTP_OP_SUB: compute_func = compute_row_bcast_sub_f32; break;
                    case HTP_OP_MUL: compute_func = compute_row_bcast_mul_f32; break;
                    case HTP_OP_DIV: compute_func = compute_row_bcast_div_f32; break;
                    default: break;
                }
            } else if (src0_type == HTP_TYPE_F16) {
                switch (octx->op) {
                    case HTP_OP_ADD: compute_func = compute_row_bcast_add_f16; break;
                    case HTP_OP_SUB: compute_func = compute_row_bcast_sub_f16; break;
                    case HTP_OP_MUL: compute_func = compute_row_bcast_mul_f16; break;
                    case HTP_OP_DIV: compute_func = compute_row_bcast_div_f16; break;
                    default: break;
                }
            }
            break;
        case HTP_BINARY_KERNEL_SCALAR:
            worker_func = binary_thread_scalar;
            if (src0_type == HTP_TYPE_F32) {
                switch (octx->op) {
                    case HTP_OP_ADD: compute_func = compute_scalar_add_f32; break;
                    case HTP_OP_SUB: compute_func = compute_scalar_sub_f32; break;
                    case HTP_OP_MUL: compute_func = compute_scalar_mul_f32; break;
                    case HTP_OP_DIV: compute_func = compute_scalar_div_f32; break;
                    default: break;
                }
            } else if (src0_type == HTP_TYPE_F16) {
                switch (octx->op) {
                    case HTP_OP_ADD: compute_func = compute_scalar_add_f16; break;
                    case HTP_OP_SUB: compute_func = compute_scalar_sub_f16; break;
                    case HTP_OP_MUL: compute_func = compute_scalar_mul_f16; break;
                    case HTP_OP_DIV: compute_func = compute_scalar_div_f16; break;
                    default: break;
                }
            }
            break;
        case HTP_BINARY_KERNEL_COMPLEX:
            worker_func = binary_thread_vector_complex;
            if (src0_type == HTP_TYPE_F32) {
                switch (octx->op) {
                    case HTP_OP_ADD: compute_func = compute_complex_add_f32; break;
                    case HTP_OP_SUB: compute_func = compute_complex_sub_f32; break;
                    case HTP_OP_MUL: compute_func = compute_complex_mul_f32; break;
                    case HTP_OP_DIV: compute_func = compute_complex_div_f32; break;
                    default: break;
                }
            } else if (src0_type == HTP_TYPE_F16) {
                switch (octx->op) {
                    case HTP_OP_ADD: compute_func = compute_complex_add_f16; break;
                    case HTP_OP_SUB: compute_func = compute_complex_sub_f16; break;
                    case HTP_OP_MUL: compute_func = compute_complex_mul_f16; break;
                    case HTP_OP_DIV: compute_func = compute_complex_div_f16; break;
                    default: break;
                }
            }
            break;
        case HTP_BINARY_KERNEL_REPEAT:
            worker_func = binary_thread_element_repeat;
            if (src0_type == HTP_TYPE_F32) {
                switch (octx->op) {
                    case HTP_OP_ADD: compute_func = compute_repeat_add_f32; break;
                    case HTP_OP_SUB: compute_func = compute_repeat_sub_f32; break;
                    case HTP_OP_MUL: compute_func = compute_repeat_mul_f32; break;
                    case HTP_OP_DIV: compute_func = compute_repeat_div_f32; break;
                    default: break;
                }
            } else if (src0_type == HTP_TYPE_F16) {
                switch (octx->op) {
                    case HTP_OP_ADD: compute_func = compute_repeat_add_f16; break;
                    case HTP_OP_SUB: compute_func = compute_repeat_sub_f16; break;
                    case HTP_OP_MUL: compute_func = compute_repeat_mul_f16; break;
                    case HTP_OP_DIV: compute_func = compute_repeat_div_f16; break;
                    default: break;
                }
            }
            break;
        case HTP_BINARY_KERNEL_ADD_ID:
            if (octx->op == HTP_OP_ADD_ID && src0_type == HTP_TYPE_F32) {
                worker_func = binary_thread_add_id_f32;
                compute_func = (void *) compute_add_id_f32;
            }
            break;
        default: break;
    }

    if (!worker_func || !compute_func) {
        return HTP_STATUS_NO_SUPPORT;
    }

    dma_queue * dma_q = octx->ctx->dma[0];
    uint8_t * vtcm_src1 = VTCM_LAYOUT_PTR(uint8_t, bctx.vtcm_base, bctx.vtcm_layout.off_src1);
    if (kparams->kernel_type == HTP_BINARY_KERNEL_ROW_BCAST) {
        dma_queue_push(dma_q, dma_make_data(vtcm_src1, src1->data), bctx.vtcm_layout.src1_size, 0, src1->ne[0] * elem_size, 1);
    } else if (kparams->kernel_type == HTP_BINARY_KERNEL_SCALAR ||
               kparams->kernel_type == HTP_BINARY_KERNEL_REPEAT ||
               kparams->kernel_type == HTP_BINARY_KERNEL_COMPLEX) {
        if (!kparams->src1_strided) {
            const size_t src1_bytes = (size_t) src1->ne[0] * src1->ne[1] * src1->ne[2] * src1->ne[3] * elem_size;
            dma_queue_push(dma_q, dma_make_data(vtcm_src1, src1->data), bctx.vtcm_layout.src1_size, 0, src1_bytes, 1);
            if (kparams->kernel_type == HTP_BINARY_KERNEL_SCALAR && octx->src[2] != NULL) {
                uint8_t * vtcm_src2 = VTCM_LAYOUT_PTR(uint8_t, bctx.vtcm_base, bctx.vtcm_layout.off_src2);
                dma_queue_push(dma_q, dma_make_data(vtcm_src2, octx->src[2]->data), bctx.vtcm_layout.src2_size, 0, src1_bytes, 1);
            }
        } else {
            const uint32_t ne11 = src1->ne[1];
            const uint32_t ne12 = src1->ne[2];
            const uint32_t ne13 = src1->ne[3];
            const size_t row_bytes = src1->ne[0] * elem_size;
            for (uint32_t i13 = 0; i13 < ne13; i13++) {
                for (uint32_t i12 = 0; i12 < ne12; i12++) {
                    dma_addr_t src_addr = src1->data + i13 * src1->nb[3] + i12 * src1->nb[2];
                    uint8_t * dst_ptr = vtcm_src1 + (i13 * ne12 * ne11 + i12 * ne11) * row_bytes;
                    while (!dma_queue_push(dma_q, dma_make_data(dst_ptr, src_addr),
                                           row_bytes, src1->nb[1], row_bytes, ne11)) {
                        dma_queue_pop(dma_q);
                    }
                }
            }
        }
    } else if (kparams->kernel_type == HTP_BINARY_KERNEL_ADD_ID) {
        const struct htp_tensor * src2 = octx->src[2];
        uint8_t * vtcm_src2 = VTCM_LAYOUT_PTR(uint8_t, bctx.vtcm_base, bctx.vtcm_layout.off_src2);
        dma_queue_push(dma_q, dma_make_data(vtcm_src1, src1->data),
                       kparams->src1_row_size_aligned, src1->nb[1],
                       src1->ne[0] * elem_size, src1->ne[1]);
        const size_t src2_row_bytes = src2->ne[0] * sizeof(int32_t);
        dma_queue_push(dma_q, dma_make_data(vtcm_src2, src2->data),
                       src2_row_bytes, src2->nb[1],
                       src2_row_bytes, src2->ne[1]);
    }

    bctx.octx                  = octx;
    bctx.nrows_per_hvx         = fastdiv(nrows + n_hvx - 1, &octx->n_hvx_div);
    bctx.total_rows            = nrows;
    bctx.row_start             = row_start;
    bctx.n_srcs                = n_srcs;
    bctx.block_max             = bctx.vtcm_layout.rows_per_buffer;
    bctx.src0_row_size_aligned = src0_row_size_aligned;
    bctx.src1_row_size_aligned = src1_row_size_aligned;
    bctx.dst_row_size_aligned  = dst_row_size_aligned;
    bctx.row_size_bytes        = src0_row_size;

    bctx.src0_dim1_div  = kparams->div_ne01;
    bctx.src0_dim2_div  = kparams->div_ne02;
    bctx.src0_dim12_div = kparams->div_ne012;

    bctx.src1_dim1_div  = kparams->div_ne11;
    bctx.src1_dim2_div  = kparams->div_ne12;
    bctx.src1_dim3_div  = kparams->div_ne13;

    bctx.split_at_ne01  = kparams->split_at_ne01;
    bctx.split_at_ne02  = kparams->split_at_ne02;
    bctx.compute        = compute_func;

    if (kparams->kernel_type == HTP_BINARY_KERNEL_ROW_BCAST ||
        kparams->kernel_type == HTP_BINARY_KERNEL_SCALAR ||
        kparams->kernel_type == HTP_BINARY_KERNEL_REPEAT ||
        kparams->kernel_type == HTP_BINARY_KERNEL_COMPLEX ||
        kparams->kernel_type == HTP_BINARY_KERNEL_ADD_ID) {
        dma_queue_flush(dma_q);
        if (kparams->kernel_type == HTP_BINARY_KERNEL_SCALAR && octx->src[2] != NULL && octx->op == HTP_OP_MUL) {
            uint8_t * vtcm_src2 = VTCM_LAYOUT_PTR(uint8_t, bctx.vtcm_base, bctx.vtcm_layout.off_src2);
            const uint32_t n_scalars = src1->ne[0] * src1->ne[1] * src1->ne[2] * src1->ne[3];
            if (src0_type == HTP_TYPE_F32) {
                hvx_mul_f32_aaa(vtcm_src1, vtcm_src1, vtcm_src2, n_scalars);
            } else if (src0_type == HTP_TYPE_F16) {
                hvx_mul_f16_aaa(vtcm_src1, vtcm_src1, vtcm_src2, n_scalars);
            }
        }
    }

    work_queue_run(octx->ctx->hvx_queue, worker_func, &bctx, n_hvx);

    return HTP_STATUS_OK;
}


// --- MoE top-k weight normalisation (fused SUM_ROWS + CLAMP + DIV, opt-in) --------------------
//
// The MoE router graph builds:
//     weights = get_rows(probs, ids)                      // (k, n_tokens)
//     s       = clamp(sum_rows(weights), min, max)        // (1, n_tokens)
//     out     = weights / s
// Two fusions (htp-fusion.cpp: fuse_sum_rows_clamp + fuse_rows_norm_div) collapse the last three
// ops into this one, which recomputes the column sum itself and therefore does not need the
// intermediate (1, n_tokens) tensor at all.
//
// op_params[15] == HTP_BINARY_VARIANT_ROWNORM (see binary-ops.h) selects this path; op_params[0]/[1]
// carry the clamp min/max as f32 bit patterns (copied from the CLAMP node's op_params by the fusion).
// Numerics are bit-identical to the unfused chain: same reduce (hvx_reduce_sum_f32) and same
// per-element IEEE division (hvx_div_scalar_f32).

struct binop_rows_norm_ctx {
    struct htp_ops_context * octx;
    float                    cmin;
    float                    cmax;
    uint32_t                 col_start;
    uint32_t                 ncols;
};

static void binop_rows_norm_thread(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const struct binop_rows_norm_ctx * c = (const struct binop_rows_norm_ctx *) data;
    const struct htp_tensor * src = c->octx->src[0];
    const struct htp_tensor * dst = c->octx->dst;

    const uint32_t k     = src->ne[0];
    const uint32_t ncols = c->ncols;
    const uint32_t per   = (ncols + nth - 1) / nth;
    const uint32_t t0    = c->col_start + ith * per;
    const uint32_t t1    = MIN(t0 + per, c->col_start + ncols);
    if (t0 >= t1) {
        return;
    }

    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) t0);

    for (uint32_t t = t0; t < t1; t++) {
        const float * s = (const float *) ((const uint8_t *) src->data + (size_t) t * src->nb[1]);
        float *       d = (float *)       ((uint8_t *)       dst->data + (size_t) t * dst->nb[1]);

        float sum = hvx_reduce_sum_f32((const uint8_t *) s, k);
        if (sum < c->cmin) {
            sum = c->cmin;
        } else if (sum > c->cmax) {
            sum = c->cmax;
        }
        hvx_div_scalar_f32((uint8_t *) d, (const uint8_t *) s, sum, k);
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) t0);
}

static int op_binary_rows_norm(struct htp_ops_context * octx) {
    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * dst  = octx->dst;

    if (!src0 || !dst) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    if (src0->type != HTP_TYPE_F32 || dst->type != HTP_TYPE_F32) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src0->ne[0] == 0 || src0->ne[0] > 64 || src0->ne[0] != dst->ne[0]) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (dst->ne[1] != src0->ne[1]) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (!htp_tensor_is_contiguous(src0, (uint32_t) sizeof(float)) ||
        !htp_tensor_is_contiguous(dst, (uint32_t) sizeof(float))) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (htp_tensor_is_extended(src0) || htp_tensor_is_extended(dst)) {
        return HTP_STATUS_NO_SUPPORT;
    }

    struct binop_rows_norm_ctx ctx;
    ctx.octx = octx;
    memcpy(&ctx.cmin, &octx->op_params[0], sizeof(float));
    memcpy(&ctx.cmax, &octx->op_params[1], sizeof(float));
    ctx.col_start = 0;
    ctx.ncols     = src0->ne[1];

    // Match the regular binary DIV row partition. Each MDEV rank owns a disjoint, cache-line
    // aligned range of columns; without this every rank would write the full destination.
    if (octx->ctx->mdev.count > 1) {
        uint32_t cols_per_chunk = 0;
        htp_tensor_mdev_rows_per_chunk(dst, sizeof(float), src0->ne[0] * sizeof(float), &cols_per_chunk);
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(
            src0->ne[1], cols_per_chunk, octx->ctx->mdev.idx, octx->ctx->mdev.count,
            &octx->ctx->mdev.count_div);
        ctx.col_start = range.start;
        ctx.ncols     = range.count;
    }

    if (ctx.ncols == 0) {
        return HTP_STATUS_OK;
    }

    const uint32_t max_hvx = octx->ctx->n_hvx > 0 ? octx->ctx->n_hvx : 1;
    const uint32_t n_hvx   = ctx.ncols < max_hvx ? ctx.ncols : max_hvx;

    if (!htp_ops_context_set_n_hvx(octx, n_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    work_queue_run(octx->ctx->hvx_queue, binop_rows_norm_thread, &ctx, n_hvx);
    return HTP_STATUS_OK;
}

// --- Fused MoE weighted sum: dst[D, T] = sum_{k=0..K-1} src0[D, K, T] * src1[1, K, T] --------
// Collapses MUL(ffn_moe_down, weights) + 7x ADD (ADD_NX) into a single DMA-pipelined HVX pass,
// cutting DDR traffic from 200 MiB/layer to 72 MiB/layer (2.78x reduction) and working with DMA64.

struct binop_weighted_sum_ctx {
    struct htp_ops_context * octx;
    uint8_t * vtcm_base;
    const float * vtcm_w;
    uint32_t tok_start;
    uint32_t n_tokens;
    uint32_t batch_toks;
    size_t   in_slot_bytes;
    size_t   out_slot_bytes;
    size_t   hvx_stride_bytes;
};

// Keep the original row addresses for overlap handling. Gather the
// first half of each row into a contiguous, half-width VTCM block.
static inline void wsum_load_experts(dma_queue * q,
                                     uint8_t *   dst,
                                     dma_addr_t  src,
                                     size_t      cap,
                                     size_t      bytes,
                                     bool        half) {
    if (half) {
        const size_t row = HTP_MOE_DOWN_WIDTH * sizeof(__fp16);
        dma_queue_push(q, dma_make_data(dst, src), row, 2 * row, row, bytes / row);
    } else {
        dma_queue_push(q, dma_make_data(dst, src), cap, bytes, bytes, 1);
    }
}

static inline __attribute__((always_inline)) HVX_VectorPair wsum_f16_pair(HVX_Vector x,
                                                                          HVX_Vector y,
                                                                          HVX_Vector wx,
                                                                          HVX_Vector wy) {
    HVX_VectorPair a = hvx_vec_f16_to_f32(x), b = hvx_vec_f16_to_f32(y);
    HVX_Vector     s =
        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(a), wx), Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(b), wy));
    HVX_Vector t =
        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(a), wx), Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(b), wy));
    return Q6_W_vcombine_VV(t, s);
}

static inline __attribute__((always_inline)) HVX_VectorPair wsum_add_pair(HVX_VectorPair x, HVX_VectorPair y) {
    HVX_Vector s = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(x), Q6_V_lo_W(y));
    HVX_Vector t = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(x), Q6_V_hi_W(y));
    return Q6_W_vcombine_VV(t, s);
}

static inline __attribute__((always_inline)) HVX_Vector wsum_finish_f32(HVX_Vector         z,
                                                                        const HVX_Vector * sh,
                                                                        const HVX_Vector * res,
                                                                        HVX_Vector         g,
                                                                        int                col) {
    HVX_Vector out = Q6_Vsf_equals_Vqf32(z);
    if (sh) {
        HVX_Vector prod = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(sh[col], g));
        out             = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(out, prod));
        if (res) {
            out = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(out, res[col]));
        }
    }
    return out;
}

// Widen the HMX outputs at the point of use. Match both F32 kernels'
// pairwise accumulation order and rounding before the optional shared
// expert and residual. There is no additional quantization here.
static __attribute__((noinline)) void hvx_wsum_tok_f16(float * restrict dst,
                                                       const void * restrict src,
                                                       const float * restrict wt,
                                                       const float * restrict sh,
                                                       const float * restrict res,
                                                       float sg) {
    const HVX_Vector * x = (const HVX_Vector *) src;
    const HVX_Vector * s = (const HVX_Vector *) sh;
    const HVX_Vector * r = (const HVX_Vector *) res;
    HVX_Vector *       o = (HVX_Vector *) dst;
    HVX_Vector         g = hvx_vec_splat_f32(sg);

    enum { nvec = HTP_MOE_DOWN_WIDTH * sizeof(__fp16) / sizeof(HVX_Vector) };

    HVX_Vector w[HTP_MOE_DOWN_ROUTES];
#pragma unroll(8)
    for (int i = 0; i < HTP_MOE_DOWN_ROUTES; i++) {
        w[i] = hvx_vec_splat_f32(wt[i]);
    }
#pragma clang loop unroll(disable)
    for (int v = 0; v < nvec; v++) {
        HVX_VectorPair a = wsum_f16_pair(x[v], x[v + nvec], w[0], w[1]);
        HVX_VectorPair b = wsum_f16_pair(x[v + 2 * nvec], x[v + 3 * nvec], w[2], w[3]);
        HVX_VectorPair c = wsum_f16_pair(x[v + 4 * nvec], x[v + 5 * nvec], w[4], w[5]);
        HVX_VectorPair d = wsum_f16_pair(x[v + 6 * nvec], x[v + 7 * nvec], w[6], w[7]);
        HVX_VectorPair z = wsum_add_pair(wsum_add_pair(a, b), wsum_add_pair(c, d));
        o[v * 2]         = wsum_finish_f32(Q6_V_lo_W(z), s, r, g, v * 2);
        o[v * 2 + 1]     = wsum_finish_f32(Q6_V_hi_W(z), s, r, g, v * 2 + 1);
    }
}

static inline void hvx_weighted_sum_tok_f32(float * restrict out, const float * restrict in,
                                            const float * restrict w, uint32_t D, uint32_t K) {
    const uint32_t n_vecs = D / 32;
    HVX_Vector * restrict vout = (HVX_Vector *) out;
    if (K == 8) {
        const HVX_Vector * restrict x0 = (const HVX_Vector *) (in + (size_t) 0 * D);
        const HVX_Vector * restrict x1 = (const HVX_Vector *) (in + (size_t) 1 * D);
        const HVX_Vector * restrict x2 = (const HVX_Vector *) (in + (size_t) 2 * D);
        const HVX_Vector * restrict x3 = (const HVX_Vector *) (in + (size_t) 3 * D);
        const HVX_Vector * restrict x4 = (const HVX_Vector *) (in + (size_t) 4 * D);
        const HVX_Vector * restrict x5 = (const HVX_Vector *) (in + (size_t) 5 * D);
        const HVX_Vector * restrict x6 = (const HVX_Vector *) (in + (size_t) 6 * D);
        const HVX_Vector * restrict x7 = (const HVX_Vector *) (in + (size_t) 7 * D);

        const HVX_Vector w0 = hvx_vec_splat_f32(w[0]);
        const HVX_Vector w1 = hvx_vec_splat_f32(w[1]);
        const HVX_Vector w2 = hvx_vec_splat_f32(w[2]);
        const HVX_Vector w3 = hvx_vec_splat_f32(w[3]);
        const HVX_Vector w4 = hvx_vec_splat_f32(w[4]);
        const HVX_Vector w5 = hvx_vec_splat_f32(w[5]);
        const HVX_Vector w6 = hvx_vec_splat_f32(w[6]);
        const HVX_Vector w7 = hvx_vec_splat_f32(w[7]);

        for (uint32_t v = 0; v < n_vecs; ++v) {
            HVX_Vector a0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x0[v], w0),
                                                     Q6_Vqf32_vmpy_VsfVsf(x1[v], w1));
            HVX_Vector a1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x2[v], w2),
                                                     Q6_Vqf32_vmpy_VsfVsf(x3[v], w3));
            HVX_Vector a2 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x4[v], w4),
                                                     Q6_Vqf32_vmpy_VsfVsf(x5[v], w5));
            HVX_Vector a3 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x6[v], w6),
                                                     Q6_Vqf32_vmpy_VsfVsf(x7[v], w7));
            HVX_Vector s0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, a1);
            HVX_Vector s1 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, a3);
            vout[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(s0, s1));
        }
    } else {
        HVX_Vector wv[16];
        for (uint32_t e = 0; e < K; ++e) {
            wv[e] = hvx_vec_splat_f32(w[e]);
        }
        for (uint32_t v = 0; v < n_vecs; ++v) {
            HVX_Vector acc = Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(in + (size_t) v * 32), wv[0]);
            for (uint32_t e = 1; e < K; ++e) {
                const HVX_Vector xe = *(const HVX_Vector *)(in + (size_t) e * D + (size_t) v * 32);
                acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(xe, wv[e]));
            }
            vout[v] = Q6_Vsf_equals_Vqf32(acc);
        }
    }
}

static void binop_weighted_sum_thread(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const struct binop_weighted_sum_ctx * c = (const struct binop_weighted_sum_ctx *) data;
    const struct htp_tensor * src0 = c->octx->src[0];
    const struct htp_tensor * dst  = c->octx->dst;

    const uint32_t D = src0->ne[0];
    const uint32_t K = src0->ne[1];
    const uint32_t B = c->batch_toks;

    const uint32_t per = (c->n_tokens + nth - 1) / nth;
    const uint32_t t0  = c->tok_start + ith * per;
    const uint32_t t1  = MIN(t0 + per, c->tok_start + c->n_tokens);
    if (t0 >= t1) {
        return;
    }

    const uint32_t nt = t1 - t0;
    const uint32_t n_steps = (nt + B - 1) / B;

    const size_t in_tok_bytes  = (size_t) K * D * sizeof(float);
    const bool   half_down     = c->octx->moe_down == HTP_MOE_DOWN_CONSUME;
    const size_t input_bytes   = half_down ? in_tok_bytes / 2 : in_tok_bytes;
    const size_t out_tok_bytes = (size_t) D * sizeof(float);

    uint8_t * hbase = c->vtcm_base + (size_t) ith * c->hvx_stride_bytes;
    uint8_t * v_in[2]  = { hbase, hbase + c->in_slot_bytes };
    uint8_t * v_out[2] = { hbase + 2 * c->in_slot_bytes, hbase + 2 * c->in_slot_bytes + c->out_slot_bytes };

    dma_queue * dma_q = th->dma_q;
    struct htp_thread_trace * tr = th->trace;

    for (uint32_t s = 0; s < n_steps && s < 2; ++s) {
        const uint32_t tok = t0 + s * B;
        const uint32_t cb  = MIN(B, t1 - tok);
        const size_t   in_b  = (size_t) cb * input_bytes;
        const size_t   out_b = (size_t) cb * out_tok_bytes;
        dma_queue_push(dma_q, dma_make_data(dst->data, v_out[s]), out_b, c->out_slot_bytes, out_b, 0);
        wsum_load_experts(dma_q, v_in[s], src0->data + (size_t) tok * in_tok_bytes, c->in_slot_bytes, in_b, half_down);
    }

    for (uint32_t step = 0; step < n_steps; ++step) {
        const uint32_t s   = step & 1;
        const uint32_t tok = t0 + step * B;
        const uint32_t cb  = MIN(B, t1 - tok);

        dma_queue_pop(dma_q); /* prev writeback of v_out[s] */
        dma_queue_pop(dma_q); /* read of v_in[s] */

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) tok);
        for (uint32_t b = 0; b < cb; ++b) {
            const float * in_ptr  = (const float *) (v_in[s]  + (size_t) b * input_bytes);
            float       * out_ptr = (float *)       (v_out[s] + (size_t) b * out_tok_bytes);
            const float * w_ptr   = c->vtcm_w + (size_t) (tok + b) * K;
            if (half_down) {
                hvx_wsum_tok_f16(out_ptr, in_ptr, w_ptr, NULL, NULL, 0.0f);
            } else {
                hvx_weighted_sum_tok_f32(out_ptr, in_ptr, w_ptr, D, K);
            }
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) tok);

        const size_t out_b = (size_t) cb * out_tok_bytes;
        dma_queue_push(dma_q, dma_make_data(dst->data + (size_t) tok * out_tok_bytes, v_out[s]),
                       out_b, c->out_slot_bytes, out_b, 1);

        if (step + 2 < n_steps) {
            const uint32_t ntok = t0 + (step + 2) * B;
            const uint32_t ncb  = MIN(B, t1 - ntok);
            const size_t   nin_b = (size_t) ncb * input_bytes;
            wsum_load_experts(dma_q, v_in[s], src0->data + (size_t) ntok * in_tok_bytes, c->in_slot_bytes, nin_b, half_down);
        }
    }

    dma_queue_flush(dma_q);
}

struct binop_weighted_sum_save_ctx {
    struct htp_ops_context * octx;
    uint8_t * vtcm_base;
    uint8_t * vtcm_saved;
    const float * vtcm_w;
    uint32_t tok_start;
    uint32_t n_tokens;
    uint32_t batch_toks;
    size_t   in_slot_bytes;
    size_t   hvx_stride_bytes;
};

static void binop_weighted_sum_save_thread(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const struct binop_weighted_sum_save_ctx * c = (const struct binop_weighted_sum_save_ctx *) data;
    const struct htp_tensor * src0 = c->octx->src[0];

    const uint32_t D = src0->ne[0];
    const uint32_t K = src0->ne[1];
    const uint32_t B = c->batch_toks;

    const uint32_t per = (c->n_tokens + nth - 1) / nth;
    const uint32_t t0  = c->tok_start + ith * per;
    const uint32_t t1  = MIN(t0 + per, c->tok_start + c->n_tokens);
    if (t0 >= t1) {
        return;
    }

    const uint32_t nt = t1 - t0;
    const uint32_t n_steps = (nt + B - 1) / B;

    const size_t in_tok_bytes  = (size_t) K * D * sizeof(float);
    const bool   half_down     = c->octx->moe_down == HTP_MOE_DOWN_CONSUME;
    const size_t input_bytes   = half_down ? in_tok_bytes / 2 : in_tok_bytes;
    const size_t out_tok_bytes = (size_t) D * sizeof(float);

    uint8_t * hbase   = c->vtcm_base + (size_t) ith * c->hvx_stride_bytes;
    uint8_t * v_in[2] = { hbase, hbase + c->in_slot_bytes };

    dma_queue * dma_q = th->dma_q;
    struct htp_thread_trace * tr = th->trace;

    for (uint32_t s = 0; s < n_steps && s < 2; ++s) {
        const uint32_t tok  = t0 + s * B;
        const uint32_t cb   = MIN(B, t1 - tok);
        const size_t   in_b = (size_t) cb * input_bytes;
        wsum_load_experts(dma_q, v_in[s], src0->data + (size_t) tok * in_tok_bytes, c->in_slot_bytes, in_b, half_down);
    }

    for (uint32_t step = 0; step < n_steps; ++step) {
        const uint32_t s   = step & 1;
        const uint32_t tok = t0 + step * B;
        const uint32_t cb  = MIN(B, t1 - tok);

        dma_queue_pop(dma_q); /* read of v_in[s] */

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) tok);
        for (uint32_t b = 0; b < cb; ++b) {
            const float * in_ptr  = (const float *) (v_in[s] + (size_t) b * input_bytes);
            float       * out_ptr = (float *)       (c->vtcm_saved + (size_t) (tok + b - c->tok_start) * out_tok_bytes);
            const float * w_ptr   = c->vtcm_w + (size_t) (tok + b) * K;
            if (half_down) {
                hvx_wsum_tok_f16(out_ptr, in_ptr, w_ptr, NULL, NULL, 0.0f);
            } else {
                hvx_weighted_sum_tok_f32(out_ptr, in_ptr, w_ptr, D, K);
            }
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) tok);

        if (step + 2 < n_steps) {
            const uint32_t ntok  = t0 + (step + 2) * B;
            const uint32_t ncb   = MIN(B, t1 - ntok);
            const size_t   nin_b = (size_t) ncb * input_bytes;
            wsum_load_experts(dma_q, v_in[s], src0->data + (size_t) ntok * in_tok_bytes, c->in_slot_bytes, nin_b, half_down);
        }
    }

    dma_queue_flush(dma_q);
}

static int op_binary_weighted_sum_run_range(
    struct htp_ops_context * octx,
    uint8_t * vtcm_root,
    size_t w_vtcm_size,
    uint32_t tok_start,
    uint32_t n_tokens,
    size_t in_tok_b,
    size_t out_tok_b
) {
    if (n_tokens == 0) {
        return HTP_STATUS_OK;
    }
    const uint32_t max_hvx = octx->ctx->n_hvx > 0 ? octx->ctx->n_hvx : 1;
    const uint32_t n_hvx   = n_tokens < max_hvx ? n_tokens : max_hvx;
    const size_t per_tok_2s = 2 * (in_tok_b + out_tok_b);

    if (w_vtcm_size + (size_t) n_hvx * per_tok_2s > octx->ctx->vtcm_size) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    const size_t avail_vtcm = octx->ctx->vtcm_size - w_vtcm_size;
    uint32_t batch_toks = (uint32_t) (avail_vtcm / ((size_t) n_hvx * per_tok_2s));
    if (batch_toks > 4) batch_toks = 4;
    if (batch_toks < 1) batch_toks = 1;
    const uint32_t max_per_hvx = (n_tokens + n_hvx - 1) / n_hvx;
    if (batch_toks > max_per_hvx) batch_toks = max_per_hvx;

    if (!htp_ops_context_set_n_hvx(octx, n_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    struct binop_weighted_sum_ctx ctx;
    ctx.octx             = octx;
    ctx.vtcm_w           = (const float *) vtcm_root;
    ctx.vtcm_base        = vtcm_root + w_vtcm_size;
    ctx.tok_start        = tok_start;
    ctx.n_tokens         = n_tokens;
    ctx.batch_toks       = batch_toks;
    ctx.in_slot_bytes    = ((size_t) batch_toks * in_tok_b  + 255u) & ~255u;
    ctx.out_slot_bytes   = ((size_t) batch_toks * out_tok_b + 255u) & ~255u;
    ctx.hvx_stride_bytes = 2 * (ctx.in_slot_bytes + ctx.out_slot_bytes);

    if (w_vtcm_size + (size_t) n_hvx * ctx.hvx_stride_bytes > octx->ctx->vtcm_size) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    work_queue_run(octx->ctx->hvx_queue, binop_weighted_sum_thread, &ctx, n_hvx);
    return HTP_STATUS_OK;
}

static int op_binary_weighted_sum(struct htp_ops_context * octx) {
    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * src1 = octx->src[1];
    const struct htp_tensor * dst  = octx->dst;

    if (!src0 || !src1 || !dst) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    if (src0->type != HTP_TYPE_F32 || src1->type != HTP_TYPE_F32 || dst->type != HTP_TYPE_F32) {
        return HTP_STATUS_NO_SUPPORT;
    }
    const uint32_t D = src0->ne[0];
    const uint32_t K = src0->ne[1];
    const uint32_t T = src0->ne[2];
    if (D == 0 || (D & 31u) != 0 || K < 2 || K > 16 || T == 0 || src0->ne[3] != 1) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (src1->ne[0] != 1 || src1->ne[1] != K || src1->ne[2] != T || src1->ne[3] != 1) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (dst->ne[0] != D || dst->ne[1] != T || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (!htp_tensor_is_contiguous(src0, (uint32_t) sizeof(float)) ||
        !htp_tensor_is_contiguous(src1, (uint32_t) sizeof(float)) ||
        !htp_tensor_is_contiguous(dst,  (uint32_t) sizeof(float))) {
        return HTP_STATUS_NO_SUPPORT;
    }

    uint32_t tok_start = 0;
    uint32_t n_tokens  = T;
    if (octx->ctx->mdev.count > 1) {
        uint32_t rows_per_chunk = 0;
        htp_tensor_mdev_rows_per_chunk(dst, sizeof(float), D * sizeof(float), &rows_per_chunk);
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(
            T, rows_per_chunk, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        tok_start = range.start;
        n_tokens  = range.count;
    }
    if (n_tokens == 0) {
        return HTP_STATUS_OK;
    }

    const size_t w_bytes     = (size_t) K * T * sizeof(float);
    const size_t w_vtcm_size = (w_bytes + 255u) & ~255u;
    const size_t in_tok_b    = (size_t) K * D * sizeof(float);
    const size_t out_tok_b   = (size_t) D * sizeof(float);

    if (w_vtcm_size >= octx->ctx->vtcm_size) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    uint8_t * vtcm_root = (uint8_t *) octx->ctx->vtcm_base;
    dma_queue * dma0 = octx->ctx->dma[0];
    dma_queue_push(dma0, dma_make_data(vtcm_root, src1->data), w_vtcm_size, w_bytes, w_bytes, 1);
    dma_queue_flush(dma0);

    // Check if dst overlaps src0 (ggml buffer reuse). When it does, compute the overlapping
    // src0 tokens (~T/K <= 129 tokens) into VTCM first, barrier, flush to dst, then stream the rest.
    const uint64_t s0 = (uint64_t) src0->data;
    const uint64_t s1 = s0 + (uint64_t) T * in_tok_b;
    const uint64_t d0 = (uint64_t) dst->data;
    const uint64_t d1 = d0 + (uint64_t) T * out_tok_b;
    const bool overlaps = (d0 < s1) && (s0 < d1);

    if (!overlaps) {
        return op_binary_weighted_sum_run_range(octx, vtcm_root, w_vtcm_size, tok_start, n_tokens, in_tok_b, out_tok_b);
    }

    if (octx->ctx->mdev.count > 1) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const uint64_t ov0 = d0 > s0 ? (d0 - s0) : 0;
    const uint64_t ov1 = d1 < s1 ? (d1 - s0) : (uint64_t) T * in_tok_b;
    const uint32_t t_ov_start = (uint32_t) (ov0 / in_tok_b);
    const uint32_t t_ov_end   = MIN(T, (uint32_t) ((ov1 + in_tok_b - 1) / in_tok_b));
    const uint32_t n_ov       = (t_ov_end > t_ov_start) ? (t_ov_end - t_ov_start) : 0;

    if (n_ov > 0) {
        const size_t saved_bytes = ((size_t) n_ov * out_tok_b + 255u) & ~255u;
        const uint32_t max_hvx   = octx->ctx->n_hvx > 0 ? octx->ctx->n_hvx : 1;
        const uint32_t n_hvx     = n_ov < max_hvx ? n_ov : max_hvx;
        const size_t fixed_vtcm  = w_vtcm_size + saved_bytes;
        const size_t per_tok_in2 = 2 * in_tok_b;
        if (fixed_vtcm + (size_t) n_hvx * per_tok_in2 > octx->ctx->vtcm_size) {
            return HTP_STATUS_VTCM_TOO_SMALL;
        }
        uint32_t batch_toks = (uint32_t) ((octx->ctx->vtcm_size - fixed_vtcm) / ((size_t) n_hvx * per_tok_in2));
        if (batch_toks > 4) batch_toks = 4;
        if (batch_toks < 1) batch_toks = 1;
        const uint32_t max_per_hvx = (n_ov + n_hvx - 1) / n_hvx;
        if (batch_toks > max_per_hvx) batch_toks = max_per_hvx;

        if (!htp_ops_context_set_n_hvx(octx, n_hvx)) {
            return HTP_STATUS_INVAL_PARAMS;
        }

        struct binop_weighted_sum_save_ctx sctx;
        sctx.octx             = octx;
        sctx.vtcm_w           = (const float *) vtcm_root;
        sctx.vtcm_saved       = vtcm_root + w_vtcm_size;
        sctx.vtcm_base        = vtcm_root + fixed_vtcm;
        sctx.tok_start        = t_ov_start;
        sctx.n_tokens         = n_ov;
        sctx.batch_toks       = batch_toks;
        sctx.in_slot_bytes    = ((size_t) batch_toks * in_tok_b + 255u) & ~255u;
        sctx.hvx_stride_bytes = 2 * sctx.in_slot_bytes;

        if (fixed_vtcm + (size_t) n_hvx * sctx.hvx_stride_bytes > octx->ctx->vtcm_size) {
            return HTP_STATUS_VTCM_TOO_SMALL;
        }

        // Phase 1: compute all overlapping src0 tokens into VTCM before writing any dst byte
        work_queue_run(octx->ctx->hvx_queue, binop_weighted_sum_save_thread, &sctx, n_hvx);

        // Phase 2: flush saved overlapping outputs to dst
        const size_t ov_out_b = (size_t) n_ov * out_tok_b;
        dma_queue_push(dma0, dma_make_data(dst->data + (size_t) t_ov_start * out_tok_b, sctx.vtcm_saved),
                       ov_out_b, saved_bytes, ov_out_b, 1);
        dma_queue_flush(dma0);
    }

    // Phase 3: stream non-overlapping prefix and suffix tokens directly to dst
    if (t_ov_start > 0) {
        int rc = op_binary_weighted_sum_run_range(octx, vtcm_root, w_vtcm_size, 0, t_ov_start, in_tok_b, out_tok_b);
        if (rc != HTP_STATUS_OK) return rc;
    }
    if (t_ov_end < T) {
        int rc = op_binary_weighted_sum_run_range(octx, vtcm_root, w_vtcm_size, t_ov_end, T - t_ov_end, in_tok_b, out_tok_b);
        if (rc != HTP_STATUS_OK) return rc;
    }
    return HTP_STATUS_OK;
}

// Fused shared-expert gate + residual add: dst[D, T] = src0[D, T] + src1[D, T] * src2[1, T]
// Eliminates the intermediate [D, T] DDR write/read (~16 MB/layer on 1024t prefill).
struct binop_mul_scalar_add_ctx {
    struct htp_ops_context * octx;
    const float *            vtcm_s;
    uint8_t *                vtcm_base;
    uint32_t                 tok_start;
    uint32_t                 n_tokens;
    uint32_t                 batch_rows;
    size_t                   slot_bytes;
    size_t                   hvx_stride_bytes;
};

static __attribute__((noinline)) void hvx_mul_scalar_add_row_f32(
        HVX_Vector * restrict vd,
        const HVX_Vector * restrict v0,
        const HVX_Vector * restrict v1,
        const HVX_Vector v_s,
        const uint32_t nvec) {
    #pragma unroll(4)
    for (uint32_t j = 0; j < nvec; ++j) {
        HVX_Vector prod = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v1[j], v_s));
        vd[j]           = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v0[j], prod));
    }
}

static void binop_mul_scalar_add_thread(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const struct binop_mul_scalar_add_ctx * c = (const struct binop_mul_scalar_add_ctx *) data;
    struct htp_ops_context * octx = c->octx;
    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * src1 = octx->src[1];
    const struct htp_tensor * dst  = octx->dst;
    struct htp_thread_trace * tr   = th->trace;

    const uint32_t D         = src0->ne[0];
    const uint32_t nvec      = D / 32u;
    const size_t   row_bytes = (size_t) D * sizeof(float);

    const uint32_t per_hvx = (c->n_tokens + nth - 1u) / nth;
    const uint32_t t0      = c->tok_start + ith * per_hvx;
    const uint32_t t1      = MIN(t0 + per_hvx, c->tok_start + c->n_tokens);
    if (t0 >= t1) {
        return;
    }

    const uint32_t B       = c->batch_rows;
    const uint32_t n_steps = (t1 - t0 + B - 1u) / B;

    uint8_t * my_vtcm = c->vtcm_base + (size_t) ith * c->hvx_stride_bytes;
    uint8_t * v_s0[2]  = { my_vtcm + 0 * c->slot_bytes, my_vtcm + 1 * c->slot_bytes };
    uint8_t * v_s1[2]  = { my_vtcm + 2 * c->slot_bytes, my_vtcm + 3 * c->slot_bytes };
    uint8_t * v_dst[2] = { my_vtcm + 4 * c->slot_bytes, my_vtcm + 5 * c->slot_bytes };

    dma_queue * dma_q = th->dma_q;

    for (uint32_t step = 0; step < 2 && step < n_steps; ++step) {
        const uint32_t tok  = t0 + step * B;
        const uint32_t cb   = MIN(B, t1 - tok);
        const size_t   xfer = (size_t) cb * row_bytes;
        const size_t   off  = (size_t) tok * row_bytes;
        dma_queue_push(dma_q, dma_make_data(v_s0[step], src0->data + off), c->slot_bytes, xfer, xfer, 1);
        dma_queue_push(dma_q, dma_make_data(v_s1[step], src1->data + off), c->slot_bytes, xfer, xfer, 1);
    }

    for (uint32_t step = 0; step < n_steps; ++step) {
        const uint32_t s   = step & 1u;
        const uint32_t tok = t0 + step * B;
        const uint32_t cb  = MIN(B, t1 - tok);

        // Wait for both input chunks for this step (and wait for previous output DMA on same slot if step >= 2)
        if (step >= 2) {
            dma_queue_pop(dma_q);
        }
        const uint8_t * p0 = (const uint8_t *) dma_queue_pop(dma_q).dst;
        const uint8_t * p1 = (const uint8_t *) dma_queue_pop(dma_q).dst;
        uint8_t * pd       = v_dst[s];

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) tok);
        for (uint32_t r = 0; r < cb; ++r) {
            const HVX_Vector v_s = hvx_vec_splat_f32(c->vtcm_s[tok + r]);
            hvx_mul_scalar_add_row_f32(
                (HVX_Vector *) (pd + (size_t) r * row_bytes),
                (const HVX_Vector *) (p0 + (size_t) r * row_bytes),
                (const HVX_Vector *) (p1 + (size_t) r * row_bytes),
                v_s, nvec);
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) tok);

        const size_t xfer = (size_t) cb * row_bytes;
        const size_t off  = (size_t) tok * row_bytes;
        dma_queue_push(dma_q, dma_make_data(dst->data + off, pd), xfer, c->slot_bytes, xfer, 1);

        if (step + 2 < n_steps) {
            const uint32_t ntok  = t0 + (step + 2) * B;
            const uint32_t ncb   = MIN(B, t1 - ntok);
            const size_t   nxfer = (size_t) ncb * row_bytes;
            const size_t   noff  = (size_t) ntok * row_bytes;
            dma_queue_push(dma_q, dma_make_data(v_s0[s], src0->data + noff), c->slot_bytes, nxfer, nxfer, 1);
            dma_queue_push(dma_q, dma_make_data(v_s1[s], src1->data + noff), c->slot_bytes, nxfer, nxfer, 1);
        }
    }

    dma_queue_flush(dma_q);
}

static int op_binary_mul_scalar_add(struct htp_ops_context * octx) {
    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * src1 = octx->src[1];
    const struct htp_tensor * src2 = octx->src[2];
    const struct htp_tensor * dst  = octx->dst;

    if (!src0 || !src1 || !src2 || !dst) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    if (src0->type != HTP_TYPE_F32 || src1->type != HTP_TYPE_F32 ||
        src2->type != HTP_TYPE_F32 || dst->type != HTP_TYPE_F32) {
        return HTP_STATUS_NO_SUPPORT;
    }
    const uint32_t D = src0->ne[0];
    const uint32_t T = src0->ne[1];
    if (D == 0 || (D & 31u) != 0 || T == 0 || src0->ne[2] != 1 || src0->ne[3] != 1) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (src1->ne[0] != D || src1->ne[1] != T || src1->ne[2] != 1 || src1->ne[3] != 1 ||
        src2->ne[0] != 1 || src2->ne[1] != T || src2->ne[2] != 1 || src2->ne[3] != 1 ||
        dst->ne[0]  != D || dst->ne[1]  != T || dst->ne[2]  != 1 || dst->ne[3]  != 1) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (!htp_tensor_is_contiguous(src0, (uint32_t) sizeof(float)) ||
        !htp_tensor_is_contiguous(src1, (uint32_t) sizeof(float)) ||
        !htp_tensor_is_contiguous(src2, (uint32_t) sizeof(float)) ||
        !htp_tensor_is_contiguous(dst,  (uint32_t) sizeof(float))) {
        return HTP_STATUS_NO_SUPPORT;
    }

    uint32_t tok_start = 0;
    uint32_t n_tokens  = T;
    if (octx->ctx->mdev.count > 1) {
        uint32_t rows_per_chunk = 0;
        htp_tensor_mdev_rows_per_chunk(dst, sizeof(float), D * sizeof(float), &rows_per_chunk);
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(
            T, rows_per_chunk, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        tok_start = range.start;
        n_tokens  = range.count;
    }
    if (n_tokens == 0) {
        return HTP_STATUS_OK;
    }

    const size_t s_bytes     = (size_t) T * sizeof(float);
    const size_t s_vtcm_size = (s_bytes + 255u) & ~255u;
    const size_t row_bytes   = (size_t) D * sizeof(float);
    const uint32_t max_hvx   = octx->ctx->n_hvx > 0 ? octx->ctx->n_hvx : 1u;
    const uint32_t n_hvx     = n_tokens < max_hvx ? n_tokens : max_hvx;

    const size_t per_row_6s  = 6u * row_bytes;
    if (s_vtcm_size + (size_t) n_hvx * per_row_6s > octx->ctx->vtcm_size) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    const size_t avail_vtcm = octx->ctx->vtcm_size - s_vtcm_size;
    uint32_t batch_rows = (uint32_t) (avail_vtcm / ((size_t) n_hvx * per_row_6s));
    if (batch_rows > 16u) batch_rows = 16u;
    if (batch_rows < 1u)  batch_rows = 1u;
    const uint32_t max_per_hvx = (n_tokens + n_hvx - 1u) / n_hvx;
    if (batch_rows > max_per_hvx) batch_rows = max_per_hvx;

    if (!htp_ops_context_set_n_hvx(octx, n_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    uint8_t * vtcm_root = (uint8_t *) octx->ctx->vtcm_base;
    dma_queue * dma0 = octx->ctx->dma[0];
    dma_queue_push(dma0, dma_make_data(vtcm_root, src2->data), s_vtcm_size, s_bytes, s_bytes, 1);
    dma_queue_flush(dma0);

    struct binop_mul_scalar_add_ctx ctx;
    ctx.octx             = octx;
    ctx.vtcm_s           = (const float *) vtcm_root;
    ctx.vtcm_base        = vtcm_root + s_vtcm_size;
    ctx.tok_start        = tok_start;
    ctx.n_tokens         = n_tokens;
    ctx.batch_rows       = batch_rows;
    ctx.slot_bytes       = ((size_t) batch_rows * row_bytes + 255u) & ~255u;
    ctx.hvx_stride_bytes = 6u * ctx.slot_bytes;

    if (s_vtcm_size + (size_t) n_hvx * ctx.hvx_stride_bytes > octx->ctx->vtcm_size) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    work_queue_run(octx->ctx->hvx_queue, binop_mul_scalar_add_thread, &ctx, n_hvx);
    return HTP_STATUS_OK;
}

// Fused MoE weighted sum + shared-expert gate + add (+ optional residual add in src[4]):
//   dst[D, T] = sum_{e=0}^{K-1}(experts[D, e, t] * weights[e, t]) + shexp[D, t] * s_gate[t] (+ res[D, t])
// Eliminates the intermediate ffn_moe_out [D, T] DDR write/read (~16 MB/layer on 1024t prefill)
// and (when src[4] != NULL) the trailing residual ADD dispatch on Qwen3.5-MoE (-40 ops/step).
struct binop_wsum_shexp_ctx {
    struct htp_ops_context * octx;
    uint8_t *                vtcm_base;
    const float *            vtcm_w;
    const float *            vtcm_sg;
    uint32_t                 tok_start;
    uint32_t                 n_tokens;
    uint32_t                 batch_toks;
    size_t                   in_slot_bytes;
    size_t                   sh_slot_bytes;
    size_t                   res_slot_bytes;
    size_t                   out_slot_bytes;
    size_t                   hvx_stride_bytes;
};

static inline void hvx_wsum_shexp_tok_f32(
        float * restrict out,
        const float * restrict in,
        const float * restrict w,
        const float * restrict sh,
        const float * restrict res,
        const float sg,
        uint32_t D,
        uint32_t K) {
    const uint32_t n_vecs      = D / 32u;
    HVX_Vector * restrict vout = (HVX_Vector *) out;
    const HVX_Vector * restrict xsh  = (const HVX_Vector *) sh;
    const HVX_Vector * restrict xres = (const HVX_Vector *) res;
    const HVX_Vector v_sg      = hvx_vec_splat_f32(sg);

    if (K == 8) {
        const HVX_Vector * restrict x0 = (const HVX_Vector *) (in + (size_t) 0 * D);
        const HVX_Vector * restrict x1 = (const HVX_Vector *) (in + (size_t) 1 * D);
        const HVX_Vector * restrict x2 = (const HVX_Vector *) (in + (size_t) 2 * D);
        const HVX_Vector * restrict x3 = (const HVX_Vector *) (in + (size_t) 3 * D);
        const HVX_Vector * restrict x4 = (const HVX_Vector *) (in + (size_t) 4 * D);
        const HVX_Vector * restrict x5 = (const HVX_Vector *) (in + (size_t) 5 * D);
        const HVX_Vector * restrict x6 = (const HVX_Vector *) (in + (size_t) 6 * D);
        const HVX_Vector * restrict x7 = (const HVX_Vector *) (in + (size_t) 7 * D);

        const HVX_Vector w0 = hvx_vec_splat_f32(w[0]);
        const HVX_Vector w1 = hvx_vec_splat_f32(w[1]);
        const HVX_Vector w2 = hvx_vec_splat_f32(w[2]);
        const HVX_Vector w3 = hvx_vec_splat_f32(w[3]);
        const HVX_Vector w4 = hvx_vec_splat_f32(w[4]);
        const HVX_Vector w5 = hvx_vec_splat_f32(w[5]);
        const HVX_Vector w6 = hvx_vec_splat_f32(w[6]);
        const HVX_Vector w7 = hvx_vec_splat_f32(w[7]);

        for (uint32_t v = 0; v < n_vecs; ++v) {
            HVX_Vector a0   = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x0[v], w0),
                                                       Q6_Vqf32_vmpy_VsfVsf(x1[v], w1));
            HVX_Vector a1   = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x2[v], w2),
                                                       Q6_Vqf32_vmpy_VsfVsf(x3[v], w3));
            HVX_Vector a2   = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x4[v], w4),
                                                       Q6_Vqf32_vmpy_VsfVsf(x5[v], w5));
            HVX_Vector a3   = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x6[v], w6),
                                                       Q6_Vqf32_vmpy_VsfVsf(x7[v], w7));
            HVX_Vector s0   = Q6_Vqf32_vadd_Vqf32Vqf32(a0, a1);
            HVX_Vector s1   = Q6_Vqf32_vadd_Vqf32Vqf32(a2, a3);
            HVX_Vector moe  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(s0, s1));
            HVX_Vector prod = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xsh[v], v_sg));
            HVX_Vector sum  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(moe, prod));
            if (xres) {
                sum = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(sum, xres[v]));
            }
            vout[v] = sum;
        }
    } else {
        HVX_Vector wv[16];
        for (uint32_t e = 0; e < K; ++e) {
            wv[e] = hvx_vec_splat_f32(w[e]);
        }
        for (uint32_t v = 0; v < n_vecs; ++v) {
            HVX_Vector acc = Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *) (in + (size_t) v * 32), wv[0]);
            for (uint32_t e = 1; e < K; ++e) {
                const HVX_Vector xe = *(const HVX_Vector *) (in + (size_t) e * D + (size_t) v * 32);
                acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(xe, wv[e]));
            }
            HVX_Vector moe  = Q6_Vsf_equals_Vqf32(acc);
            HVX_Vector prod = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xsh[v], v_sg));
            HVX_Vector sum  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(moe, prod));
            if (xres) {
                sum = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(sum, xres[v]));
            }
            vout[v] = sum;
        }
    }
}

static void binop_wsum_shexp_thread(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const struct binop_wsum_shexp_ctx * c = (const struct binop_wsum_shexp_ctx *) data;
    const struct htp_tensor * src0 = c->octx->src[0];
    const struct htp_tensor * src2 = c->octx->src[2];
    const struct htp_tensor * src4 = c->octx->src[4];
    const struct htp_tensor * dst  = c->octx->dst;
    const bool has_res = (src4 != NULL);

    const uint32_t D = src0->ne[0];
    const uint32_t K = src0->ne[1];
    const uint32_t B = c->batch_toks;

    const uint32_t per = (c->n_tokens + nth - 1u) / nth;
    const uint32_t t0  = c->tok_start + ith * per;
    const uint32_t t1  = MIN(t0 + per, c->tok_start + c->n_tokens);
    if (t0 >= t1) {
        return;
    }

    const uint32_t nt      = t1 - t0;
    const uint32_t n_steps = (nt + B - 1u) / B;

    const size_t in_tok_bytes  = (size_t) K * D * sizeof(float);
    const bool   half_down     = c->octx->moe_down == HTP_MOE_DOWN_CONSUME;
    const size_t input_bytes   = half_down ? in_tok_bytes / 2 : in_tok_bytes;
    const size_t sh_tok_bytes  = (size_t) D * sizeof(float);
    const size_t out_tok_bytes = (size_t) D * sizeof(float);

    uint8_t * hbase    = c->vtcm_base + (size_t) ith * c->hvx_stride_bytes;
    uint8_t * v_in[2]  = { hbase, hbase + c->in_slot_bytes };
    uint8_t * v_sh[2]  = { hbase + 2u * c->in_slot_bytes,
                           hbase + 2u * c->in_slot_bytes + c->sh_slot_bytes };
    uint8_t * v_res[2] = { hbase + 2u * c->in_slot_bytes + 2u * c->sh_slot_bytes,
                           hbase + 2u * c->in_slot_bytes + 2u * c->sh_slot_bytes + c->res_slot_bytes };
    uint8_t * v_out[2] = { hbase + 2u * c->in_slot_bytes + 2u * c->sh_slot_bytes + 2u * c->res_slot_bytes,
                           hbase + 2u * c->in_slot_bytes + 2u * c->sh_slot_bytes + 2u * c->res_slot_bytes + c->out_slot_bytes };

    dma_queue * dma_q = th->dma_q;
    struct htp_thread_trace * tr = th->trace;

    for (uint32_t s = 0; s < n_steps && s < 2u; ++s) {
        const uint32_t tok   = t0 + s * B;
        const uint32_t cb    = MIN(B, t1 - tok);
        const size_t   in_b  = (size_t) cb * input_bytes;
        const size_t   sh_b  = (size_t) cb * sh_tok_bytes;
        const size_t   out_b = (size_t) cb * out_tok_bytes;
        dma_queue_push(dma_q, dma_make_data(dst->data, v_out[s]), out_b, c->out_slot_bytes, out_b, 0);
        wsum_load_experts(dma_q, v_in[s], src0->data + (size_t) tok * in_tok_bytes, c->in_slot_bytes, in_b, half_down);
        dma_queue_push(dma_q, dma_make_data(v_sh[s], src2->data + (size_t) tok * sh_tok_bytes),
                       c->sh_slot_bytes, sh_b, sh_b, 1);
        if (has_res) {
            dma_queue_push(dma_q, dma_make_data(v_res[s], src4->data + (size_t) tok * sh_tok_bytes),
                           c->res_slot_bytes, sh_b, sh_b, 1);
        }
    }

    for (uint32_t step = 0; step < n_steps; ++step) {
        const uint32_t s   = step & 1u;
        const uint32_t tok = t0 + step * B;
        const uint32_t cb  = MIN(B, t1 - tok);

        dma_queue_pop(dma_q); /* prev writeback of v_out[s] */
        dma_queue_pop(dma_q); /* read of v_in[s] */
        dma_queue_pop(dma_q); /* read of v_sh[s] */
        if (has_res) {
            dma_queue_pop(dma_q); /* read of v_res[s] */
        }

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) tok);
        for (uint32_t b = 0; b < cb; ++b) {
            const float * in_ptr  = (const float *) (v_in[s]  + (size_t) b * input_bytes);
            const float * sh_ptr  = (const float *) (v_sh[s]  + (size_t) b * sh_tok_bytes);
            const float * res_ptr = has_res ? (const float *) (v_res[s] + (size_t) b * sh_tok_bytes) : NULL;
            float       * out_ptr = (float *)       (v_out[s] + (size_t) b * out_tok_bytes);
            const float * w_ptr   = c->vtcm_w + (size_t) (tok + b) * K;
            const float   sg_val  = c->vtcm_sg[tok + b];
            if (half_down) {
                hvx_wsum_tok_f16(out_ptr, in_ptr, w_ptr, sh_ptr, res_ptr, sg_val);
            } else {
                hvx_wsum_shexp_tok_f32(out_ptr, in_ptr, w_ptr, sh_ptr, res_ptr, sg_val, D, K);
            }
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) tok);

        const size_t out_b = (size_t) cb * out_tok_bytes;
        dma_queue_push(dma_q, dma_make_data(dst->data + (size_t) tok * out_tok_bytes, v_out[s]),
                       out_b, c->out_slot_bytes, out_b, 1);

        if (step + 2u < n_steps) {
            const uint32_t ntok  = t0 + (step + 2u) * B;
            const uint32_t ncb   = MIN(B, t1 - ntok);
            const size_t   nin_b = (size_t) ncb * input_bytes;
            const size_t   nsh_b = (size_t) ncb * sh_tok_bytes;
            wsum_load_experts(dma_q, v_in[s], src0->data + (size_t) ntok * in_tok_bytes, c->in_slot_bytes, nin_b, half_down);
            dma_queue_push(dma_q, dma_make_data(v_sh[s], src2->data + (size_t) ntok * sh_tok_bytes),
                           c->sh_slot_bytes, nsh_b, nsh_b, 1);
            if (has_res) {
                dma_queue_push(dma_q, dma_make_data(v_res[s], src4->data + (size_t) ntok * sh_tok_bytes),
                               c->res_slot_bytes, nsh_b, nsh_b, 1);
            }
        }
    }

    dma_queue_flush(dma_q);
}

struct binop_wsum_shexp_save_ctx {
    struct htp_ops_context * octx;
    uint8_t *                vtcm_base;
    uint8_t *                vtcm_saved;
    const float *            vtcm_w;
    const float *            vtcm_sg;
    uint32_t                 tok_start;
    uint32_t                 n_tokens;
    uint32_t                 batch_toks;
    size_t                   in_slot_bytes;
    size_t                   sh_slot_bytes;
    size_t                   res_slot_bytes;
    size_t                   hvx_stride_bytes;
};

static void binop_wsum_shexp_save_thread(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const struct binop_wsum_shexp_save_ctx * c = (const struct binop_wsum_shexp_save_ctx *) data;
    const struct htp_tensor * src0 = c->octx->src[0];
    const struct htp_tensor * src2 = c->octx->src[2];
    const struct htp_tensor * src4 = c->octx->src[4];
    const bool has_res = (src4 != NULL);

    const uint32_t D = src0->ne[0];
    const uint32_t K = src0->ne[1];
    const uint32_t B = c->batch_toks;

    const uint32_t per = (c->n_tokens + nth - 1u) / nth;
    const uint32_t t0  = c->tok_start + ith * per;
    const uint32_t t1  = MIN(t0 + per, c->tok_start + c->n_tokens);
    if (t0 >= t1) {
        return;
    }

    const uint32_t nt      = t1 - t0;
    const uint32_t n_steps = (nt + B - 1u) / B;

    const size_t in_tok_bytes  = (size_t) K * D * sizeof(float);
    const bool   half_down     = c->octx->moe_down == HTP_MOE_DOWN_CONSUME;
    const size_t input_bytes   = half_down ? in_tok_bytes / 2 : in_tok_bytes;
    const size_t sh_tok_bytes  = (size_t) D * sizeof(float);
    const size_t out_tok_bytes = (size_t) D * sizeof(float);

    uint8_t * hbase    = c->vtcm_base + (size_t) ith * c->hvx_stride_bytes;
    uint8_t * v_in[2]  = { hbase, hbase + c->in_slot_bytes };
    uint8_t * v_sh[2]  = { hbase + 2u * c->in_slot_bytes,
                           hbase + 2u * c->in_slot_bytes + c->sh_slot_bytes };
    uint8_t * v_res[2] = { hbase + 2u * c->in_slot_bytes + 2u * c->sh_slot_bytes,
                           hbase + 2u * c->in_slot_bytes + 2u * c->sh_slot_bytes + c->res_slot_bytes };

    dma_queue * dma_q = th->dma_q;
    struct htp_thread_trace * tr = th->trace;

    for (uint32_t s = 0; s < n_steps && s < 2u; ++s) {
        const uint32_t tok  = t0 + s * B;
        const uint32_t cb   = MIN(B, t1 - tok);
        const size_t   in_b = (size_t) cb * input_bytes;
        const size_t   sh_b = (size_t) cb * sh_tok_bytes;
        wsum_load_experts(dma_q, v_in[s], src0->data + (size_t) tok * in_tok_bytes, c->in_slot_bytes, in_b, half_down);
        dma_queue_push(dma_q, dma_make_data(v_sh[s], src2->data + (size_t) tok * sh_tok_bytes),
                       c->sh_slot_bytes, sh_b, sh_b, 1);
        if (has_res) {
            dma_queue_push(dma_q, dma_make_data(v_res[s], src4->data + (size_t) tok * sh_tok_bytes),
                           c->res_slot_bytes, sh_b, sh_b, 1);
        }
    }

    for (uint32_t step = 0; step < n_steps; ++step) {
        const uint32_t s   = step & 1u;
        const uint32_t tok = t0 + step * B;
        const uint32_t cb  = MIN(B, t1 - tok);

        dma_queue_pop(dma_q); /* read of v_in[s] */
        dma_queue_pop(dma_q); /* read of v_sh[s] */
        if (has_res) {
            dma_queue_pop(dma_q); /* read of v_res[s] */
        }

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) tok);
        for (uint32_t b = 0; b < cb; ++b) {
            const float * in_ptr  = (const float *) (v_in[s] + (size_t) b * input_bytes);
            const float * sh_ptr  = (const float *) (v_sh[s] + (size_t) b * sh_tok_bytes);
            const float * res_ptr = has_res ? (const float *) (v_res[s] + (size_t) b * sh_tok_bytes) : NULL;
            float       * out_ptr = (float *)       (c->vtcm_saved + (size_t) (tok + b - c->tok_start) * out_tok_bytes);
            const float * w_ptr   = c->vtcm_w + (size_t) (tok + b) * K;
            const float   sg_val  = c->vtcm_sg[tok + b];
            if (half_down) {
                hvx_wsum_tok_f16(out_ptr, in_ptr, w_ptr, sh_ptr, res_ptr, sg_val);
            } else {
                hvx_wsum_shexp_tok_f32(out_ptr, in_ptr, w_ptr, sh_ptr, res_ptr, sg_val, D, K);
            }
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) tok);

        if (step + 2u < n_steps) {
            const uint32_t ntok  = t0 + (step + 2u) * B;
            const uint32_t ncb   = MIN(B, t1 - ntok);
            const size_t   nin_b = (size_t) ncb * input_bytes;
            const size_t   nsh_b = (size_t) ncb * sh_tok_bytes;
            wsum_load_experts(dma_q, v_in[s], src0->data + (size_t) ntok * in_tok_bytes, c->in_slot_bytes, nin_b, half_down);
            dma_queue_push(dma_q, dma_make_data(v_sh[s], src2->data + (size_t) ntok * sh_tok_bytes),
                           c->sh_slot_bytes, nsh_b, nsh_b, 1);
            if (has_res) {
                dma_queue_push(dma_q, dma_make_data(v_res[s], src4->data + (size_t) ntok * sh_tok_bytes),
                               c->res_slot_bytes, nsh_b, nsh_b, 1);
            }
        }
    }

    dma_queue_flush(dma_q);
}

static int op_binary_wsum_shexp_run_range(
        struct htp_ops_context * octx,
        uint8_t * vtcm_root,
        size_t w_vtcm_size,
        size_t sg_vtcm_size,
        uint32_t tok_start,
        uint32_t n_tokens,
        size_t in_tok_b,
        size_t sh_tok_b,
        size_t out_tok_b) {
    if (n_tokens == 0) {
        return HTP_STATUS_OK;
    }
    const bool     has_res    = (octx->src[4] != NULL);
    const size_t   hdr_vtcm   = w_vtcm_size + sg_vtcm_size;
    const uint32_t max_hvx    = octx->ctx->n_hvx > 0 ? octx->ctx->n_hvx : 1u;
    const uint32_t n_hvx      = n_tokens < max_hvx ? n_tokens : max_hvx;
    const size_t   in_slot1   = (in_tok_b  + 255u) & ~255u;
    const size_t   sh_slot1   = (sh_tok_b  + 255u) & ~255u;
    const size_t   res_slot1  = has_res ? sh_slot1 : 0u;
    const size_t   out_slot1  = (out_tok_b + 255u) & ~255u;
    const size_t   per_tok_2s = 2u * (in_slot1 + sh_slot1 + res_slot1 + out_slot1);

    if (hdr_vtcm + (size_t) n_hvx * per_tok_2s > octx->ctx->vtcm_size) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    const size_t avail_vtcm = octx->ctx->vtcm_size - hdr_vtcm;
    uint32_t batch_toks = (uint32_t) (avail_vtcm / ((size_t) n_hvx * per_tok_2s));
    if (batch_toks > 4u) batch_toks = 4u;
    if (batch_toks < 1u) batch_toks = 1u;
    const uint32_t max_per_hvx = (n_tokens + n_hvx - 1u) / n_hvx;
    if (batch_toks > max_per_hvx) batch_toks = max_per_hvx;

    while (batch_toks > 1u) {
        const size_t isb = ((size_t) batch_toks * in_tok_b  + 255u) & ~255u;
        const size_t ssb = ((size_t) batch_toks * sh_tok_b  + 255u) & ~255u;
        const size_t rsb = has_res ? ssb : 0u;
        const size_t osb = ((size_t) batch_toks * out_tok_b + 255u) & ~255u;
        if (hdr_vtcm + (size_t) n_hvx * 2u * (isb + ssb + rsb + osb) <= octx->ctx->vtcm_size) {
            break;
        }
        --batch_toks;
    }

    if (!htp_ops_context_set_n_hvx(octx, n_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    struct binop_wsum_shexp_ctx ctx;
    ctx.octx             = octx;
    ctx.vtcm_w           = (const float *) vtcm_root;
    ctx.vtcm_sg          = (const float *) (vtcm_root + w_vtcm_size);
    ctx.vtcm_base        = vtcm_root + hdr_vtcm;
    ctx.tok_start        = tok_start;
    ctx.n_tokens         = n_tokens;
    ctx.batch_toks       = batch_toks;
    ctx.in_slot_bytes    = ((size_t) batch_toks * in_tok_b  + 255u) & ~255u;
    ctx.sh_slot_bytes    = ((size_t) batch_toks * sh_tok_b  + 255u) & ~255u;
    ctx.res_slot_bytes   = has_res ? ctx.sh_slot_bytes : 0u;
    ctx.out_slot_bytes   = ((size_t) batch_toks * out_tok_b + 255u) & ~255u;
    ctx.hvx_stride_bytes = 2u * (ctx.in_slot_bytes + ctx.sh_slot_bytes + ctx.res_slot_bytes + ctx.out_slot_bytes);

    if (hdr_vtcm + (size_t) n_hvx * ctx.hvx_stride_bytes > octx->ctx->vtcm_size) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    work_queue_run(octx->ctx->hvx_queue, binop_wsum_shexp_thread, &ctx, n_hvx);
    return HTP_STATUS_OK;
}

static int op_binary_weighted_sum_shexp(struct htp_ops_context * octx) {
    const struct htp_tensor * src0 = octx->src[0]; // experts [D, K, T]
    const struct htp_tensor * src1 = octx->src[1]; // weights [1, K, T]
    const struct htp_tensor * src2 = octx->src[2]; // shexp   [D, T]
    const struct htp_tensor * src3 = octx->src[3]; // s_gate  [1, T]
    const struct htp_tensor * src4 = octx->src[4]; // optional res_in [D, T]
    const struct htp_tensor * dst  = octx->dst;    // dst     [D, T]

    if (!src0 || !src1 || !src2 || !src3 || !dst) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    if (src0->type != HTP_TYPE_F32 || src1->type != HTP_TYPE_F32 ||
        src2->type != HTP_TYPE_F32 || src3->type != HTP_TYPE_F32 ||
        dst->type  != HTP_TYPE_F32) {
        return HTP_STATUS_NO_SUPPORT;
    }
    const uint32_t D = src0->ne[0];
    const uint32_t K = src0->ne[1];
    const uint32_t T = src0->ne[2];
    if (D == 0 || (D & 31u) != 0 || K < 2 || K > 16 || T == 0 || src0->ne[3] != 1) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (src1->ne[0] != 1 || src1->ne[1] != K || src1->ne[2] != T || src1->ne[3] != 1) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (src2->ne[0] != D || src2->ne[1] != T || src2->ne[2] != 1 || src2->ne[3] != 1 ||
        src3->ne[0] != 1 || src3->ne[1] != T || src3->ne[2] != 1 || src3->ne[3] != 1 ||
        dst->ne[0]  != D || dst->ne[1]  != T || dst->ne[2]  != 1 || dst->ne[3]  != 1) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (!htp_tensor_is_contiguous(src0, (uint32_t) sizeof(float)) ||
        !htp_tensor_is_contiguous(src1, (uint32_t) sizeof(float)) ||
        !htp_tensor_is_contiguous(src2, (uint32_t) sizeof(float)) ||
        !htp_tensor_is_contiguous(src3, (uint32_t) sizeof(float)) ||
        !htp_tensor_is_contiguous(dst,  (uint32_t) sizeof(float))) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (src4) {
        if (src4->type != HTP_TYPE_F32 ||
            src4->ne[0] != D || src4->ne[1] != T || src4->ne[2] != 1 || src4->ne[3] != 1 ||
            !htp_tensor_is_contiguous(src4, (uint32_t) sizeof(float)) ||
            htp_tensor_is_extended(src4)) {
            return HTP_STATUS_NO_SUPPORT;
        }
    }

    uint32_t tok_start = 0;
    uint32_t n_tokens  = T;
    if (octx->ctx->mdev.count > 1) {
        uint32_t rows_per_chunk = 0;
        htp_tensor_mdev_rows_per_chunk(dst, sizeof(float), D * sizeof(float), &rows_per_chunk);
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(
            T, rows_per_chunk, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        tok_start = range.start;
        n_tokens  = range.count;
    }
    if (n_tokens == 0) {
        return HTP_STATUS_OK;
    }

    const size_t w_bytes      = (size_t) K * T * sizeof(float);
    const size_t w_vtcm_size  = (w_bytes + 255u) & ~255u;
    const size_t sg_bytes     = (size_t) T * sizeof(float);
    const size_t sg_vtcm_size = (sg_bytes + 255u) & ~255u;
    const size_t hdr_vtcm     = w_vtcm_size + sg_vtcm_size;
    const size_t in_tok_b     = (size_t) K * D * sizeof(float);
    const size_t sh_tok_b     = (size_t) D * sizeof(float);
    const size_t out_tok_b    = (size_t) D * sizeof(float);

    if (hdr_vtcm >= octx->ctx->vtcm_size) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    uint8_t * vtcm_root = (uint8_t *) octx->ctx->vtcm_base;
    dma_queue * dma0 = octx->ctx->dma[0];
    dma_queue_push(dma0, dma_make_data(vtcm_root, src1->data), w_vtcm_size, w_bytes, w_bytes, 1);
    dma_queue_push(dma0, dma_make_data(vtcm_root + w_vtcm_size, src3->data), sg_vtcm_size, sg_bytes, sg_bytes, 1);
    dma_queue_flush(dma0);

    const uint64_t s0 = (uint64_t) src0->data;
    const uint64_t s1 = s0 + (uint64_t) T * in_tok_b;
    const uint64_t d0 = (uint64_t) dst->data;
    const uint64_t d1 = d0 + (uint64_t) T * out_tok_b;
    const bool overlaps = (d0 < s1) && (s0 < d1);

    if (!overlaps) {
        return op_binary_wsum_shexp_run_range(
            octx, vtcm_root, w_vtcm_size, sg_vtcm_size, tok_start, n_tokens, in_tok_b, sh_tok_b, out_tok_b);
    }

    if (octx->ctx->mdev.count > 1) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const uint64_t ov0        = d0 > s0 ? (d0 - s0) : 0;
    const uint64_t ov1        = d1 < s1 ? (d1 - s0) : (uint64_t) T * in_tok_b;
    const uint32_t t_ov_start = (uint32_t) (ov0 / in_tok_b);
    const uint32_t t_ov_end   = MIN(T, (uint32_t) ((ov1 + in_tok_b - 1) / in_tok_b));
    const uint32_t n_ov       = (t_ov_end > t_ov_start) ? (t_ov_end - t_ov_start) : 0;

    if (n_ov > 0) {
        const bool     has_res     = (src4 != NULL);
        const size_t   saved_bytes = ((size_t) n_ov * out_tok_b + 255u) & ~255u;
        const uint32_t max_hvx     = octx->ctx->n_hvx > 0 ? octx->ctx->n_hvx : 1u;
        const uint32_t n_hvx       = n_ov < max_hvx ? n_ov : max_hvx;
        const size_t   fixed_vtcm  = hdr_vtcm + saved_bytes;
        const size_t   in_slot1    = (in_tok_b + 255u) & ~255u;
        const size_t   sh_slot1    = (sh_tok_b + 255u) & ~255u;
        const size_t   res_slot1   = has_res ? sh_slot1 : 0u;
        const size_t   per_tok_in2 = 2u * (in_slot1 + sh_slot1 + res_slot1);
        if (fixed_vtcm + (size_t) n_hvx * per_tok_in2 > octx->ctx->vtcm_size) {
            return HTP_STATUS_VTCM_TOO_SMALL;
        }
        uint32_t batch_toks = (uint32_t) ((octx->ctx->vtcm_size - fixed_vtcm) / ((size_t) n_hvx * per_tok_in2));
        if (batch_toks > 4u) batch_toks = 4u;
        if (batch_toks < 1u) batch_toks = 1u;
        const uint32_t max_per_hvx = (n_ov + n_hvx - 1u) / n_hvx;
        if (batch_toks > max_per_hvx) batch_toks = max_per_hvx;

        while (batch_toks > 1u) {
            const size_t isb = ((size_t) batch_toks * in_tok_b + 255u) & ~255u;
            const size_t ssb = ((size_t) batch_toks * sh_tok_b + 255u) & ~255u;
            const size_t rsb = has_res ? ssb : 0u;
            if (fixed_vtcm + (size_t) n_hvx * 2u * (isb + ssb + rsb) <= octx->ctx->vtcm_size) {
                break;
            }
            --batch_toks;
        }

        if (!htp_ops_context_set_n_hvx(octx, n_hvx)) {
            return HTP_STATUS_INVAL_PARAMS;
        }

        struct binop_wsum_shexp_save_ctx sctx;
        sctx.octx             = octx;
        sctx.vtcm_w           = (const float *) vtcm_root;
        sctx.vtcm_sg          = (const float *) (vtcm_root + w_vtcm_size);
        sctx.vtcm_saved       = vtcm_root + hdr_vtcm;
        sctx.vtcm_base        = vtcm_root + fixed_vtcm;
        sctx.tok_start        = t_ov_start;
        sctx.n_tokens         = n_ov;
        sctx.batch_toks       = batch_toks;
        sctx.in_slot_bytes    = ((size_t) batch_toks * in_tok_b + 255u) & ~255u;
        sctx.sh_slot_bytes    = ((size_t) batch_toks * sh_tok_b + 255u) & ~255u;
        sctx.res_slot_bytes   = has_res ? sctx.sh_slot_bytes : 0u;
        sctx.hvx_stride_bytes = 2u * (sctx.in_slot_bytes + sctx.sh_slot_bytes + sctx.res_slot_bytes);

        if (fixed_vtcm + (size_t) n_hvx * sctx.hvx_stride_bytes > octx->ctx->vtcm_size) {
            return HTP_STATUS_VTCM_TOO_SMALL;
        }

        work_queue_run(octx->ctx->hvx_queue, binop_wsum_shexp_save_thread, &sctx, n_hvx);

        const size_t ov_out_b = (size_t) n_ov * out_tok_b;
        dma_queue_push(dma0, dma_make_data(dst->data + (size_t) t_ov_start * out_tok_b, sctx.vtcm_saved),
                       ov_out_b, saved_bytes, ov_out_b, 1);
        dma_queue_flush(dma0);
    }

    if (t_ov_start > 0) {
        int rc = op_binary_wsum_shexp_run_range(
            octx, vtcm_root, w_vtcm_size, sg_vtcm_size, 0, t_ov_start, in_tok_b, sh_tok_b, out_tok_b);
        if (rc != HTP_STATUS_OK) return rc;
    }
    if (t_ov_end < T) {
        int rc = op_binary_wsum_shexp_run_range(
            octx, vtcm_root, w_vtcm_size, sg_vtcm_size, t_ov_end, T - t_ov_end, in_tok_b, sh_tok_b, out_tok_b);
        if (rc != HTP_STATUS_OK) return rc;
    }
    return HTP_STATUS_OK;
}

// Fused DFlash2 dynamic grouped causal 1D convolution:
//   dst[c, p, b] = sum_{tap=0}^{min(K-1, p)} (x[c, p-tap, b] * base[c, tap] + x[c, p-tap, b] * dyn[g, tap, t])
// where c = g * group_size + j, t = b * block_size + p, H = group_size * n_groups, T = block_size * n_blocks.
// Replaces the 10-op (K=2) or 4+6*(K-1)-op chain per conv site (20x per DFlash2 decode) with a single HTP op.
struct binop_dflash2_conv_ctx {
    struct htp_ops_context * octx;
    const uint8_t *          vtcm_base;
    const uint8_t *          vtcm_dyn;
    const uint8_t *          vtcm_x;
    uint8_t *                vtcm_y;
    const uint8_t *          vtcm_res;
    uint32_t                 H;
    uint32_t                 T;
    uint32_t                 group_size;
    uint32_t                 n_groups;
    uint32_t                 K;
    uint32_t                 block_size;
    size_t                   row_bytes;
    size_t                   dyn_row_aligned;
};

static inline HVX_Vector dflash2_hvx_add_f32(HVX_Vector a, HVX_Vector b) {
#if __HVX_ARCH__ < 79
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a, b));
#else
    return Q6_Vsf_vadd_VsfVsf(a, b);
#endif
}

static inline HVX_Vector dflash2_hvx_mul_f32(HVX_Vector a, HVX_Vector b) {
#if __HVX_ARCH__ < 79
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a, b));
#else
    return Q6_Vsf_vmpy_VsfVsf(a, b);
#endif
}

static inline HVX_Vector dflash2_pack_group_coeff(
        const float * restrict dyn_tap,
        uint32_t elem_start,
        uint32_t group_size) {
    if (group_size == 16u) {
        const uint32_t g = elem_start >> 4;
        return Q6_V_vmux_QVV(Q6_Q_vsetq_R(64), hvx_vec_splat_f32(dyn_tap[g]), hvx_vec_splat_f32(dyn_tap[g + 1u]));
    }
    if (group_size == 8u) {
        const uint32_t g = elem_start >> 3;
        HVX_Vector v01 = Q6_V_vmux_QVV(Q6_Q_vsetq_R(32), hvx_vec_splat_f32(dyn_tap[g + 0u]), hvx_vec_splat_f32(dyn_tap[g + 1u]));
        HVX_Vector v23 = Q6_V_vmux_QVV(Q6_Q_vsetq_R(96), hvx_vec_splat_f32(dyn_tap[g + 2u]), hvx_vec_splat_f32(dyn_tap[g + 3u]));
        return Q6_V_vmux_QVV(Q6_Q_vsetq_R(64), v01, v23);
    }
    if (group_size == 4u) {
        const uint32_t g = elem_start >> 2;
        HVX_Vector v  = *(const HVX_UVector *) (dyn_tap + g);
        HVX_Vector v2 = Q6_V_lo_W(Q6_W_vshuff_VVR(v, v, -4));
        return Q6_V_lo_W(Q6_W_vshuff_VVR(v2, v2, -4));
    }
    if (group_size == 2u) {
        const uint32_t g = elem_start >> 1;
        HVX_Vector v = *(const HVX_UVector *) (dyn_tap + g);
        return Q6_V_lo_W(Q6_W_vshuff_VVR(v, v, -4));
    }
    if (group_size == 1u) {
        return *(const HVX_UVector *) (dyn_tap + elem_start);
    }
    float __attribute__((aligned(128))) cbuf[32];
    uint32_t g   = elem_start / group_size;
    uint32_t rem = group_size - (elem_start - g * group_size);
    float val    = dyn_tap[g];
    for (uint32_t j = 0; j < 32u; ++j) {
        if (rem == 0u) {
            ++g;
            val = dyn_tap[g];
            rem = group_size;
        }
        cbuf[j] = val;
        --rem;
    }
    return *(const HVX_Vector *) cbuf;
}

static __attribute__((noinline)) void hvx_dflash2_conv_tok_k2_aligned(
        HVX_Vector * restrict vd,
        const HVX_Vector * restrict vx0,
        const HVX_Vector * restrict vx1,
        const HVX_Vector * restrict vb0,
        const HVX_Vector * restrict vb1,
        const float * restrict dyn0,
        const float * restrict dyn1,
        uint32_t n_groups,
        uint32_t vecs_per_group,
        const HVX_Vector * restrict vres) {
    for (uint32_t g = 0; g < n_groups; ++g) {
        const uint32_t v0   = g * vecs_per_group;
        const HVX_Vector c0 = hvx_vec_splat_f32(dyn0[g]);
        const HVX_Vector c1 = hvx_vec_splat_f32(dyn1[g]);
        const HVX_Vector * restrict x0 = vx0 + v0;
        const HVX_Vector * restrict x1 = vx1 + v0;
        const HVX_Vector * restrict b0 = vb0 + v0;
        const HVX_Vector * restrict b1 = vb1 + v0;
        HVX_Vector * restrict out      = vd  + v0;
        if (vres) {
            const HVX_Vector * restrict r = vres + v0;
            #pragma unroll(2)
            for (uint32_t j = 0; j < vecs_per_group; ++j) {
                HVX_Vector p0b = dflash2_hvx_mul_f32(x0[j], b0[j]);
                HVX_Vector p0d = dflash2_hvx_mul_f32(x0[j], c0);
                HVX_Vector t0  = dflash2_hvx_add_f32(p0b, p0d);

                HVX_Vector p1b = dflash2_hvx_mul_f32(x1[j], b1[j]);
                HVX_Vector p1d = dflash2_hvx_mul_f32(x1[j], c1);
                HVX_Vector t1  = dflash2_hvx_add_f32(p1b, p1d);

                out[j] = dflash2_hvx_add_f32(dflash2_hvx_add_f32(t0, t1), r[j]);
            }
        } else {
            #pragma unroll(2)
            for (uint32_t j = 0; j < vecs_per_group; ++j) {
                HVX_Vector p0b = dflash2_hvx_mul_f32(x0[j], b0[j]);
                HVX_Vector p0d = dflash2_hvx_mul_f32(x0[j], c0);
                HVX_Vector t0  = dflash2_hvx_add_f32(p0b, p0d);

                HVX_Vector p1b = dflash2_hvx_mul_f32(x1[j], b1[j]);
                HVX_Vector p1d = dflash2_hvx_mul_f32(x1[j], c1);
                HVX_Vector t1  = dflash2_hvx_add_f32(p1b, p1d);

                out[j] = dflash2_hvx_add_f32(t0, t1);
            }
        }
    }
}

static __attribute__((noinline)) void hvx_dflash2_conv_tok_t0_aligned(
        HVX_Vector * restrict vd,
        const HVX_Vector * restrict vx0,
        const HVX_Vector * restrict vb0,
        const float * restrict dyn0,
        uint32_t n_groups,
        uint32_t vecs_per_group,
        const HVX_Vector * restrict vres) {
    for (uint32_t g = 0; g < n_groups; ++g) {
        const uint32_t v0   = g * vecs_per_group;
        const HVX_Vector c0 = hvx_vec_splat_f32(dyn0[g]);
        const HVX_Vector * restrict x0 = vx0 + v0;
        const HVX_Vector * restrict b0 = vb0 + v0;
        HVX_Vector * restrict out      = vd  + v0;
        if (vres) {
            const HVX_Vector * restrict r = vres + v0;
            #pragma unroll(2)
            for (uint32_t j = 0; j < vecs_per_group; ++j) {
                HVX_Vector p0b = dflash2_hvx_mul_f32(x0[j], b0[j]);
                HVX_Vector p0d = dflash2_hvx_mul_f32(x0[j], c0);
                out[j] = dflash2_hvx_add_f32(dflash2_hvx_add_f32(p0b, p0d), r[j]);
            }
        } else {
            #pragma unroll(2)
            for (uint32_t j = 0; j < vecs_per_group; ++j) {
                HVX_Vector p0b = dflash2_hvx_mul_f32(x0[j], b0[j]);
                HVX_Vector p0d = dflash2_hvx_mul_f32(x0[j], c0);
                out[j] = dflash2_hvx_add_f32(p0b, p0d);
            }
        }
    }
}

// Fast HVX specialization for group_size == 16 (each 32-float HVX vector holds exactly 2 groups).
static __attribute__((noinline)) void hvx_dflash2_conv_tok_k2_g16(
        HVX_Vector * restrict vd,
        const HVX_Vector * restrict vx0,
        const HVX_Vector * restrict vx1,
        const HVX_Vector * restrict vb0,
        const HVX_Vector * restrict vb1,
        const float * restrict dyn0,
        const float * restrict dyn1,
        uint32_t nvec,
        const HVX_Vector * restrict vres) {
    const HVX_VectorPred q_lo16 = Q6_Q_vsetq_R(64);
    if (vres) {
        for (uint32_t v = 0; v < nvec; ++v) {
            const uint32_t g0 = v << 1;
            const HVX_Vector c0  = Q6_V_vmux_QVV(q_lo16, hvx_vec_splat_f32(dyn0[g0]), hvx_vec_splat_f32(dyn0[g0 + 1u]));
            const HVX_Vector p0b = dflash2_hvx_mul_f32(vx0[v], vb0[v]);
            const HVX_Vector p0d = dflash2_hvx_mul_f32(vx0[v], c0);
            const HVX_Vector t0  = dflash2_hvx_add_f32(p0b, p0d);

            const HVX_Vector c1  = Q6_V_vmux_QVV(q_lo16, hvx_vec_splat_f32(dyn1[g0]), hvx_vec_splat_f32(dyn1[g0 + 1u]));
            const HVX_Vector p1b = dflash2_hvx_mul_f32(vx1[v], vb1[v]);
            const HVX_Vector p1d = dflash2_hvx_mul_f32(vx1[v], c1);
            const HVX_Vector t1  = dflash2_hvx_add_f32(p1b, p1d);

            vd[v] = dflash2_hvx_add_f32(dflash2_hvx_add_f32(t0, t1), vres[v]);
        }
    } else {
        for (uint32_t v = 0; v < nvec; ++v) {
            const uint32_t g0 = v << 1;
            const HVX_Vector c0  = Q6_V_vmux_QVV(q_lo16, hvx_vec_splat_f32(dyn0[g0]), hvx_vec_splat_f32(dyn0[g0 + 1u]));
            const HVX_Vector p0b = dflash2_hvx_mul_f32(vx0[v], vb0[v]);
            const HVX_Vector p0d = dflash2_hvx_mul_f32(vx0[v], c0);
            const HVX_Vector t0  = dflash2_hvx_add_f32(p0b, p0d);

            const HVX_Vector c1  = Q6_V_vmux_QVV(q_lo16, hvx_vec_splat_f32(dyn1[g0]), hvx_vec_splat_f32(dyn1[g0 + 1u]));
            const HVX_Vector p1b = dflash2_hvx_mul_f32(vx1[v], vb1[v]);
            const HVX_Vector p1d = dflash2_hvx_mul_f32(vx1[v], c1);
            const HVX_Vector t1  = dflash2_hvx_add_f32(p1b, p1d);

            vd[v] = dflash2_hvx_add_f32(t0, t1);
        }
    }
}

static __attribute__((noinline)) void hvx_dflash2_conv_tok_t0_g16(
        HVX_Vector * restrict vd,
        const HVX_Vector * restrict vx0,
        const HVX_Vector * restrict vb0,
        const float * restrict dyn0,
        uint32_t nvec,
        const HVX_Vector * restrict vres) {
    const HVX_VectorPred q_lo16 = Q6_Q_vsetq_R(64);
    if (vres) {
        for (uint32_t v = 0; v < nvec; ++v) {
            const uint32_t g0 = v << 1;
            const HVX_Vector c0  = Q6_V_vmux_QVV(q_lo16, hvx_vec_splat_f32(dyn0[g0]), hvx_vec_splat_f32(dyn0[g0 + 1u]));
            const HVX_Vector p0b = dflash2_hvx_mul_f32(vx0[v], vb0[v]);
            const HVX_Vector p0d = dflash2_hvx_mul_f32(vx0[v], c0);
            vd[v] = dflash2_hvx_add_f32(dflash2_hvx_add_f32(p0b, p0d), vres[v]);
        }
    } else {
        for (uint32_t v = 0; v < nvec; ++v) {
            const uint32_t g0 = v << 1;
            const HVX_Vector c0  = Q6_V_vmux_QVV(q_lo16, hvx_vec_splat_f32(dyn0[g0]), hvx_vec_splat_f32(dyn0[g0 + 1u]));
            const HVX_Vector p0b = dflash2_hvx_mul_f32(vx0[v], vb0[v]);
            const HVX_Vector p0d = dflash2_hvx_mul_f32(vx0[v], c0);
            vd[v] = dflash2_hvx_add_f32(p0b, p0d);
        }
    }
}

static __attribute__((noinline)) void hvx_dflash2_conv_tok_multi_aligned(
        HVX_Vector * restrict vd,
        const uint8_t * vtcm_x,
        const uint8_t * vtcm_base,
        size_t row_bytes,
        uint32_t tok,
        uint32_t active_taps,
        const float * dyn_tok,
        uint32_t n_groups,
        uint32_t vecs_per_group,
        uint32_t nvec,
        const HVX_Vector * restrict vres) {
    const HVX_Vector * vx0 = (const HVX_Vector *) (vtcm_x + (size_t) tok * row_bytes);
    const HVX_Vector * vb0 = (const HVX_Vector *) vtcm_base;
    hvx_dflash2_conv_tok_t0_aligned(vd, vx0, vb0, dyn_tok, n_groups, vecs_per_group, NULL);
    for (uint32_t tap = 1u; tap < active_taps; ++tap) {
        const HVX_Vector * vxt = (const HVX_Vector *) (vtcm_x + (size_t) (tok - tap) * row_bytes);
        const HVX_Vector * vbt = (const HVX_Vector *) (vtcm_base + (size_t) tap * row_bytes);
        const float * dynt     = dyn_tok + (size_t) tap * n_groups;
        for (uint32_t g = 0; g < n_groups; ++g) {
            const uint32_t v0   = g * vecs_per_group;
            const HVX_Vector ct = hvx_vec_splat_f32(dynt[g]);
            const HVX_Vector * xt = vxt + v0;
            const HVX_Vector * bt = vbt + v0;
            HVX_Vector * out      = vd  + v0;
            for (uint32_t j = 0; j < vecs_per_group; ++j) {
                HVX_Vector pb = dflash2_hvx_mul_f32(xt[j], bt[j]);
                HVX_Vector pd = dflash2_hvx_mul_f32(xt[j], ct);
                HVX_Vector tm = dflash2_hvx_add_f32(pb, pd);
                out[j]        = dflash2_hvx_add_f32(out[j], tm);
            }
        }
    }
    if (vres) {
        for (uint32_t v = 0; v < nvec; ++v) {
            vd[v] = dflash2_hvx_add_f32(vd[v], vres[v]);
        }
    }
}

static __attribute__((noinline)) void hvx_dflash2_conv_tok_general(
        HVX_Vector * restrict vd,
        const uint8_t * vtcm_x,
        const uint8_t * vtcm_base,
        size_t row_bytes,
        uint32_t tok,
        uint32_t active_taps,
        const float * dyn_tok,
        uint32_t n_groups,
        uint32_t group_size,
        uint32_t nvec,
        const HVX_Vector * restrict vres) {
    const HVX_Vector * vx0 = (const HVX_Vector *) (vtcm_x + (size_t) tok * row_bytes);
    const HVX_Vector * vb0 = (const HVX_Vector *) vtcm_base;
    for (uint32_t v = 0; v < nvec; ++v) {
        const uint32_t elem = v * 32u;
        HVX_Vector c0  = dflash2_pack_group_coeff(dyn_tok, elem, group_size);
        HVX_Vector p0b = dflash2_hvx_mul_f32(vx0[v], vb0[v]);
        HVX_Vector p0d = dflash2_hvx_mul_f32(vx0[v], c0);
        HVX_Vector acc = dflash2_hvx_add_f32(p0b, p0d);
        for (uint32_t tap = 1u; tap < active_taps; ++tap) {
            const HVX_Vector * vxt = (const HVX_Vector *) (vtcm_x + (size_t) (tok - tap) * row_bytes);
            const HVX_Vector * vbt = (const HVX_Vector *) (vtcm_base + (size_t) tap * row_bytes);
            HVX_Vector ct = dflash2_pack_group_coeff(dyn_tok + (size_t) tap * n_groups, elem, group_size);
            HVX_Vector pb = dflash2_hvx_mul_f32(vxt[v], vbt[v]);
            HVX_Vector pd = dflash2_hvx_mul_f32(vxt[v], ct);
            HVX_Vector tm = dflash2_hvx_add_f32(pb, pd);
            acc           = dflash2_hvx_add_f32(acc, tm);
        }
        vd[v] = vres ? dflash2_hvx_add_f32(acc, vres[v]) : acc;
    }
}

static void binop_dflash2_conv_thread(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const struct binop_dflash2_conv_ctx * c = (const struct binop_dflash2_conv_ctx *) data;
    struct htp_ops_context * octx = c->octx;
    const struct htp_tensor * dst = octx->dst;
    struct htp_thread_trace * tr  = th->trace;

    const uint32_t T          = c->T;
    const uint32_t H          = c->H;
    const uint32_t nvec       = H / 32u;
    const uint32_t group_size = c->group_size;
    const uint32_t n_groups   = c->n_groups;
    const uint32_t K          = c->K;
    const uint32_t block_size = c->block_size;
    const size_t   row_bytes  = c->row_bytes;

    const uint32_t per_hvx = (T + nth - 1u) / nth;
    const uint32_t t0      = ith * per_hvx;
    const uint32_t t1      = MIN(t0 + per_hvx, T);
    if (t0 >= t1) {
        return;
    }

    const bool aligned_group = (group_size & 31u) == 0u;
    const bool group_16      = (group_size == 16u);
    const uint32_t vecs_per_group = group_size >> 5;
    const HVX_Vector * vb0 = (const HVX_Vector *) (c->vtcm_base);
    const HVX_Vector * vb1 = (const HVX_Vector *) (c->vtcm_base + row_bytes);

    // Stage each token's dynamic coefficients (K * n_groups floats, e.g. 2 * 128 = 1024 B) from
    // uncached VTCM into L1-cached stack via HVX vector loads so per-group scalar reads hit L1
    // in 1 cycle instead of paying uncached scalar VTCM load stalls. Reserve a 128 B (+32 float)
    // zeroed guard pad so trailing HVX_UVector loads in dflash2_pack_group_coeff (group_size 2/4)
    // never read past the stack buffer.
    float __attribute__((aligned(128))) dyn_l1[512 + 32];
    const uint32_t dyn_floats   = K * n_groups;
    const bool     stage_dyn_l1 = (dyn_floats <= 512u);
    const uint32_t dyn_nvec     = (dyn_floats + 31u) >> 5;
    if (stage_dyn_l1) {
        ((HVX_Vector *) dyn_l1)[dyn_nvec] = Q6_V_vzero();
    }

    uint32_t p = t0 % block_size;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) t0);
    for (uint32_t tok = t0; tok < t1; ++tok) {
        const HVX_Vector * vx0  = (const HVX_Vector *) (c->vtcm_x + (size_t) tok * row_bytes);
        HVX_Vector       * vd   = (HVX_Vector *)       (c->vtcm_y + (size_t) tok * row_bytes);
        const HVX_Vector * vres = c->vtcm_res ? (const HVX_Vector *) (c->vtcm_res + (size_t) tok * row_bytes) : NULL;
        const float * dyn_tok   = (const float *)      (c->vtcm_dyn + (size_t) tok * c->dyn_row_aligned);
        if (stage_dyn_l1) {
            const HVX_Vector * vdyn_src = (const HVX_Vector *) dyn_tok;
            HVX_Vector       * vdyn_dst = (HVX_Vector *) dyn_l1;
            for (uint32_t dv = 0; dv < dyn_nvec; ++dv) {
                vdyn_dst[dv] = vdyn_src[dv];
            }
            dyn_tok = dyn_l1;
        }
        const uint32_t active_taps = (p + 1u < K) ? (p + 1u) : K;

        if (group_16 && active_taps <= 2u) {
            if (active_taps == 1u) {
                hvx_dflash2_conv_tok_t0_g16(vd, vx0, vb0, dyn_tok, nvec, vres);
            } else {
                const HVX_Vector * vx1 = (const HVX_Vector *) (c->vtcm_x + (size_t) (tok - 1u) * row_bytes);
                hvx_dflash2_conv_tok_k2_g16(vd, vx0, vx1, vb0, vb1, dyn_tok, dyn_tok + n_groups, nvec, vres);
            }
        } else if (aligned_group) {
            if (active_taps == 1u) {
                hvx_dflash2_conv_tok_t0_aligned(vd, vx0, vb0, dyn_tok, n_groups, vecs_per_group, vres);
            } else if (active_taps == 2u) {
                const HVX_Vector * vx1 = (const HVX_Vector *) (c->vtcm_x + (size_t) (tok - 1u) * row_bytes);
                hvx_dflash2_conv_tok_k2_aligned(vd, vx0, vx1, vb0, vb1, dyn_tok, dyn_tok + n_groups, n_groups, vecs_per_group, vres);
            } else {
                hvx_dflash2_conv_tok_multi_aligned(vd, c->vtcm_x, c->vtcm_base, row_bytes, tok, active_taps,
                                                   dyn_tok, n_groups, vecs_per_group, nvec, vres);
            }
        } else {
            // General path for group_size not divisible by 32 (e.g., 1, 2, 4, 8, or g16 with K > 2) with (H & 31) == 0.
            hvx_dflash2_conv_tok_general(vd, c->vtcm_x, c->vtcm_base, row_bytes, tok, active_taps,
                                         dyn_tok, n_groups, group_size, nvec, vres);
        }

        if (++p == block_size) {
            p = 0;
        }
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) t1);

    const size_t out_off   = (size_t) t0 * row_bytes;
    const size_t out_bytes = (size_t) (t1 - t0) * row_bytes;
    dma_queue_push(th->dma_q, dma_make_data(dst->data + out_off, c->vtcm_y + out_off),
                   (uint32_t) out_bytes, (uint32_t) out_bytes, (uint32_t) out_bytes, 1);
    dma_queue_flush(th->dma_q);
}

static int op_binary_dflash2_conv(struct htp_ops_context * octx, bool has_residual) {
    const struct htp_tensor * src0 = octx->src[0]; // hidden [H, T]
    const struct htp_tensor * src1 = octx->src[1]; // base_side [H, K]
    const struct htp_tensor * src2 = octx->src[2]; // dyn_side [G, K, T] (strided in dim 2)
    const struct htp_tensor * src3 = has_residual ? octx->src[3] : NULL; // optional residual [H, T]
    const struct htp_tensor * dst  = octx->dst;    // result [H, T] (or [group_size, G, T])

    if (!src0 || !src1 || !src2 || !dst || (has_residual && !src3)) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    if (octx->ctx->mdev.count > 1) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (src0->type != HTP_TYPE_F32 || src1->type != HTP_TYPE_F32 ||
        src2->type != HTP_TYPE_F32 || dst->type != HTP_TYPE_F32 ||
        (has_residual && src3->type != HTP_TYPE_F32)) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const uint32_t H          = src0->ne[0];
    const uint32_t T          = src0->ne[1];
    const uint32_t group_size = (uint32_t) octx->op_params[0];
    const uint32_t n_groups   = (uint32_t) octx->op_params[1];
    const uint32_t K          = (uint32_t) octx->op_params[2];
    const uint32_t block_size = (uint32_t) octx->op_params[3];
    const uint32_t n_blocks   = (uint32_t) octx->op_params[4];

    if (H == 0u || (H & 31u) != 0u || T == 0u ||
        group_size == 0u || n_groups == 0u || group_size * n_groups != H ||
        K < 2u || K > HTP_DFLASH2_CONV_MAX_KERNEL ||
        block_size == 0u || n_blocks == 0u || block_size * n_blocks != T) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    if (src1->ne[0] != H || src1->ne[1] != K ||
        src2->ne[0] != n_groups || src2->ne[1] != K || src2->ne[2] != T ||
        src0->nb[0] != sizeof(float) || src0->nb[1] != (uint32_t) H * sizeof(float) ||
        src1->nb[0] != sizeof(float) || src1->nb[1] != (uint32_t) H * sizeof(float) ||
        src2->nb[0] != sizeof(float) || src2->nb[1] != (uint32_t) n_groups * sizeof(float) ||
        src2->nb[2] < (uint32_t) K * n_groups * sizeof(float)) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    if (has_residual) {
        if (src3->nb[0] != sizeof(float) ||
            src3->nb[1] != (uint32_t) src3->ne[0] * sizeof(float) ||
            src3->nb[2] != (uint32_t) src3->ne[1] * src3->nb[1] ||
            src3->nb[3] != (uint32_t) src3->ne[2] * src3->nb[2]) {
            return HTP_STATUS_INVAL_PARAMS;
        }
        const uint64_t res_elems = (uint64_t) src3->ne[0] * src3->ne[1] * src3->ne[2] * src3->ne[3];
        if (res_elems != (uint64_t) H * T) {
            return HTP_STATUS_INVAL_PARAMS;
        }
    }
    if (dst->nb[0] != sizeof(float) ||
        dst->nb[1] != (uint32_t) dst->ne[0] * sizeof(float) ||
        dst->nb[2] != (uint32_t) dst->ne[1] * dst->nb[1] ||
        dst->nb[3] != (uint32_t) dst->ne[2] * dst->nb[2]) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    const uint64_t dst_elems = (uint64_t) dst->ne[0] * dst->ne[1] * dst->ne[2] * dst->ne[3];
    if (dst_elems != (uint64_t) H * T) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    struct htp_dflash2_conv_vtcm_layout L;
    if (has_residual) {
        htp_dflash2_conv_add_vtcm_layout_build(&L, H, n_groups, K, T);
    } else {
        htp_dflash2_conv_vtcm_layout_build(&L, H, n_groups, K, T);
    }
    if (L.total_bytes == 0 || L.total_bytes > octx->ctx->vtcm_size) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    const uint32_t max_hvx = octx->ctx->n_hvx > 0 ? octx->ctx->n_hvx : 1u;
    const uint32_t n_hvx   = T < max_hvx ? T : max_hvx;
    if (!htp_ops_context_set_n_hvx(octx, n_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    uint8_t * vtcm_root = (uint8_t *) octx->ctx->vtcm_base;
    uint8_t * vtcm_base = vtcm_root + L.off_base;
    uint8_t * vtcm_dyn  = vtcm_root + L.off_dyn;
    uint8_t * vtcm_x    = vtcm_root + L.off_x;
    uint8_t * vtcm_y    = vtcm_root + L.off_y;
    uint8_t * vtcm_res  = has_residual ? (vtcm_root + L.off_res) : NULL;

    const uint32_t base_bytes = (uint32_t) ((size_t) K * L.row_bytes);
    const uint32_t x_bytes    = (uint32_t) ((size_t) T * L.row_bytes);

    dma_queue * dma0 = octx->ctx->dma[0];
    dma_queue_push(dma0, dma_make_data(vtcm_base, src1->data), base_bytes, base_bytes, base_bytes, 1);
    dma_queue_push(dma0, dma_make_data(vtcm_dyn,  src2->data),
                   (uint32_t) L.dyn_row_aligned, src2->nb[2], (uint32_t) L.dyn_row_bytes, T);
    dma_queue_push(dma0, dma_make_data(vtcm_x,    src0->data), x_bytes, x_bytes, x_bytes, 1);
    if (has_residual) {
        dma_queue_push(dma0, dma_make_data(vtcm_res, src3->data), x_bytes, x_bytes, x_bytes, 1);
    }
    dma_queue_flush(dma0);

    struct binop_dflash2_conv_ctx cctx;
    cctx.octx            = octx;
    cctx.vtcm_base       = vtcm_base;
    cctx.vtcm_dyn        = vtcm_dyn;
    cctx.vtcm_x          = vtcm_x;
    cctx.vtcm_y          = vtcm_y;
    cctx.vtcm_res        = vtcm_res;
    cctx.H               = H;
    cctx.T               = T;
    cctx.group_size      = group_size;
    cctx.n_groups        = n_groups;
    cctx.K               = K;
    cctx.block_size      = block_size;
    cctx.row_bytes       = L.row_bytes;
    cctx.dyn_row_aligned = L.dyn_row_aligned;

    work_queue_run(octx->ctx->hvx_queue, binop_dflash2_conv_thread, &cctx, n_hvx);
    return HTP_STATUS_OK;
}

// --- Fused low-rank residual projection: dst[D, T] = src0[D, T] + alpha * B @ (B^T @ src0) ---
// Collapses MUL_MAT(B, cur) + SCALE(alpha) + MUL_MAT(B_t, proj) + ADD(cur, delta) into a single
// VTCM-resident HVX pass (B stays pinned in VTCM, cur/dst double-buffered via DMA).
// op_params[15] == HTP_BINARY_VARIANT_RESIDUAL_PROJ; op_params[0] = float alpha.

struct binop_residual_proj_ctx {
    struct htp_ops_context * octx;
    const float            * vtcm_B;
    uint8_t                * vtcm_work;
    float                    alpha;
    uint32_t                 D;
    uint32_t                 r;
    uint32_t                 tok_start;
    uint32_t                 n_tokens;
    uint32_t                 batch_toks;
    uint32_t                 b_row_stride_f32;
    size_t                   row_bytes;
    size_t                   slot_bytes;
    size_t                   hvx_stride_bytes;
};

static void binop_residual_proj_thread(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const struct binop_residual_proj_ctx * c    = (const struct binop_residual_proj_ctx *) data;
    const struct htp_tensor              * src0 = c->octx->src[0];
    const struct htp_tensor              * dst  = c->octx->dst;

    const uint32_t D         = c->D;
    const uint32_t r         = c->r;
    const uint32_t B_toks    = c->batch_toks;
    const size_t   row_bytes = c->row_bytes;

    const uint32_t per = (c->n_tokens + nth - 1u) / nth;
    const uint32_t t0  = c->tok_start + ith * per;
    const uint32_t t1  = MIN(t0 + per, c->tok_start + c->n_tokens);
    if (t0 >= t1) {
        return;
    }

    const uint32_t nt      = t1 - t0;
    const uint32_t n_steps = (nt + B_toks - 1u) / B_toks;

    uint8_t * hbase    = c->vtcm_work + (size_t) ith * c->hvx_stride_bytes;
    uint8_t * v_in[2]  = { hbase,                       hbase + c->slot_bytes };
    uint8_t * v_out[2] = { hbase + 2u * c->slot_bytes,  hbase + 3u * c->slot_bytes };

    dma_queue               * dma_q = th->dma_q;
    struct htp_thread_trace * tr    = th->trace;

    for (uint32_t s = 0; s < n_steps && s < 2u; ++s) {
        const uint32_t tok = t0 + s * B_toks;
        const uint32_t cb  = MIN(B_toks, t1 - tok);
        const size_t   nb  = (size_t) cb * row_bytes;
        dma_queue_push(dma_q, dma_make_data(dst->data, v_out[s]), (uint32_t) nb, (uint32_t) c->slot_bytes, (uint32_t) nb, 0);
        dma_queue_push(dma_q, dma_make_data(v_in[s], src0->data + (size_t) tok * row_bytes),
                       (uint32_t) c->slot_bytes, (uint32_t) nb, (uint32_t) nb, 1);
    }

    for (uint32_t step = 0; step < n_steps; ++step) {
        const uint32_t s   = step & 1u;
        const uint32_t tok = t0 + step * B_toks;
        const uint32_t cb  = MIN(B_toks, t1 - tok);

        dma_queue_pop(dma_q); /* prev writeback of v_out[s] */
        dma_queue_pop(dma_q); /* read of v_in[s] */

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) tok);
        for (uint32_t b = 0; b < cb; ++b) {
            const float * in_ptr  = (const float *) (v_in[s]  + (size_t) b * row_bytes);
            float       * out_ptr = (float *)       (v_out[s] + (size_t) b * row_bytes);
            hvx_residual_proj_row_f32(out_ptr, in_ptr, c->vtcm_B, D, r, c->b_row_stride_f32, c->alpha);
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) tok);

        const size_t nb = (size_t) cb * row_bytes;
        dma_queue_push(dma_q, dma_make_data(dst->data + (size_t) tok * row_bytes, v_out[s]),
                       (uint32_t) nb, (uint32_t) c->slot_bytes, (uint32_t) nb, 1);

        if (step + 2u < n_steps) {
            const uint32_t ntok = t0 + (step + 2u) * B_toks;
            const uint32_t ncb  = MIN(B_toks, t1 - ntok);
            const size_t   nnb  = (size_t) ncb * row_bytes;
            dma_queue_push(dma_q, dma_make_data(v_in[s], src0->data + (size_t) ntok * row_bytes),
                           (uint32_t) c->slot_bytes, (uint32_t) nnb, (uint32_t) nnb, 1);
        }
    }

    dma_queue_flush(dma_q);
}

static int op_binary_residual_proj(struct htp_ops_context * octx) {
    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * src1 = octx->src[1];
    const struct htp_tensor * dst  = octx->dst;

    if (octx->op != HTP_OP_ADD || !src0 || !src1 || !dst) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (src0->type != HTP_TYPE_F32 || src1->type != HTP_TYPE_F32 || dst->type != HTP_TYPE_F32) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (src0->ne[2] != 1u || src0->ne[3] != 1u ||
        src1->ne[2] != 1u || src1->ne[3] != 1u ||
        dst->ne[2]  != 1u || dst->ne[3]  != 1u) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const uint32_t D = src0->ne[0];
    const uint32_t T = src0->ne[1];
    const uint32_t r = src1->ne[1];
    if (D == 0u || T == 0u || r == 0u || r > HTP_RESIDUAL_PROJ_MAX_RANK) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (src1->ne[0] != D || dst->ne[0] != D || dst->ne[1] != T) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (!htp_tensor_is_contiguous(src0, (uint32_t) sizeof(float)) ||
        !htp_tensor_is_contiguous(src1, (uint32_t) sizeof(float)) ||
        !htp_tensor_is_contiguous(dst,  (uint32_t) sizeof(float))) {
        return HTP_STATUS_NO_SUPPORT;
    }

    float alpha = 0.0f;
    memcpy(&alpha, &octx->op_params[0], sizeof(float));
    if (!isfinite(alpha)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    uint32_t tok_start = 0u;
    uint32_t n_tokens  = T;
    if (octx->ctx->mdev.count > 1u) {
        uint32_t rows_per_chunk = 0u;
        htp_tensor_mdev_rows_per_chunk(dst, sizeof(float), (size_t) D * sizeof(float), &rows_per_chunk);
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(
                T, rows_per_chunk, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        tok_start = range.start;
        n_tokens  = range.count;
    }
    if (n_tokens == 0u) {
        return HTP_STATUS_OK;
    }

    if (D > (uint32_t) (DMA_MAX_2D_ROW_SIZE / sizeof(float))) {
        return HTP_STATUS_NO_SUPPORT;
    }
    const size_t   row_bytes   = (size_t) D * sizeof(float);
    const size_t   row_aligned = (row_bytes + 127u) & ~127u;
    if (row_aligned > DMA_MAX_2D_ROW_SIZE || src1->nb[1] > DMA_MAX_2D_STRIDE) {
        return HTP_STATUS_NO_SUPPORT;
    }
    const size_t   b_bytes     = ((size_t) r * row_aligned + 255u) & ~255u;
    const uint32_t max_hvx     = octx->ctx->n_hvx > 0u ? octx->ctx->n_hvx : 1u;
    uint32_t       n_hvx       = n_tokens < max_hvx ? n_tokens : max_hvx;

    uint32_t batch_toks = 1u;
    if ((D & 31u) == 0u && n_tokens > n_hvx) {
        const uint32_t per_thr = (n_tokens + n_hvx - 1u) / n_hvx;
        const uint32_t want    = per_thr >= 8u ? 4u : (per_thr >= 4u ? 2u : 1u);
        for (uint32_t cand = want; cand >= 1u; cand >>= 1) {
            if (htp_residual_proj_vtcm_bytes(D, r, n_hvx, cand) <= octx->ctx->vtcm_size) {
                batch_toks = cand;
                break;
            }
        }
    }

    while (n_hvx > 1u && htp_residual_proj_vtcm_bytes(D, r, n_hvx, batch_toks) > octx->ctx->vtcm_size) {
        n_hvx--;
    }
    if (htp_residual_proj_vtcm_bytes(D, r, n_hvx, batch_toks) > octx->ctx->vtcm_size) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    if (!htp_ops_context_set_n_hvx(octx, n_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    uint8_t * vtcm_B    = (uint8_t *) octx->ctx->vtcm_base;
    uint8_t * vtcm_work = vtcm_B + b_bytes;

    // DMA all r rows of basis B into VTCM once (128-byte aligned per row).
    dma_queue * dma0 = octx->ctx->dma[0];
    dma_queue_push(dma0, dma_make_data(vtcm_B, src1->data),
                   (uint32_t) row_aligned, src1->nb[1], (uint32_t) row_bytes, r);
    dma_queue_flush(dma0);

    const size_t slot_bytes = ((size_t) batch_toks * row_aligned + 255u) & ~255u;

    struct binop_residual_proj_ctx cctx;
    cctx.octx             = octx;
    cctx.vtcm_B           = (const float *) vtcm_B;
    cctx.vtcm_work        = vtcm_work;
    cctx.alpha            = alpha;
    cctx.D                = D;
    cctx.r                = r;
    cctx.tok_start        = tok_start;
    cctx.n_tokens         = n_tokens;
    cctx.batch_toks       = batch_toks;
    cctx.b_row_stride_f32 = (uint32_t) (row_aligned / sizeof(float));
    cctx.row_bytes        = row_bytes;
    cctx.slot_bytes       = slot_bytes;
    cctx.hvx_stride_bytes = 4u * slot_bytes;

    work_queue_run(octx->ctx->hvx_queue, binop_residual_proj_thread, &cctx, n_hvx);
    return HTP_STATUS_OK;
}

int op_binary(struct htp_ops_context * octx) {
    // fused low-rank residual projection (MUL_MAT + SCALE + MUL_MAT + ADD) - see htp-fusion.cpp
    if (octx->op_params[15] == HTP_BINARY_VARIANT_RESIDUAL_PROJ) {
        return op_binary_residual_proj(octx);
    }
    // fused MoE weight normalisation (SUM_ROWS + CLAMP + DIV) - see htp-fusion.cpp
    if (octx->op_params[15] == HTP_BINARY_VARIANT_ROWNORM) {
        return op_binary_rows_norm(octx);
    }
    // fused MoE weighted expert sum (MUL + ADD_NX) - see htp-fusion.cpp
    if (octx->op_params[15] == HTP_BINARY_VARIANT_WEIGHTED_SUM) {
        return op_binary_weighted_sum(octx);
    }
    // fused shared-expert gate + residual add (MUL scalar + ADD) - see htp-fusion.cpp
    if (octx->op_params[15] == HTP_BINARY_VARIANT_MUL_SCALAR_ADD) {
        return op_binary_mul_scalar_add(octx);
    }
    // fused MoE weighted sum + shared-expert gate + add - see htp-fusion.cpp
    if (octx->op_params[15] == HTP_BINARY_VARIANT_WEIGHTED_SUM_SHEXP) {
        return op_binary_weighted_sum_shexp(octx);
    }
    // fused DFlash2 dynamic grouped causal 1D conv (+ optional residual ADD) - see htp-fusion.cpp
    if (octx->op_params[15] == HTP_BINARY_VARIANT_DFLASH2_CONV) {
        return op_binary_dflash2_conv(octx, false);
    }
    if (octx->op_params[15] == HTP_BINARY_VARIANT_DFLASH2_CONV_ADD) {
        return op_binary_dflash2_conv(octx, true);
    }

    const uint32_t src0_type = octx->src[0]->type;
    if ((src0_type == HTP_TYPE_F32) || (src0_type == HTP_TYPE_F16)) {
        return execute_op_binary(octx);
    }

    return HTP_STATUS_NO_SUPPORT;
}
