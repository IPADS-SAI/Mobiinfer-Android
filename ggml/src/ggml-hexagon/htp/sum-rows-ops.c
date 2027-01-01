#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-but-set-variable"

#include <HAP_farf.h>
#include <HAP_perf.h>

#include <string.h>
#include <math.h>

#include "dma-queue.h"
#include "hvx-utils.h"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "hex-common.h"
#include "htp-trace.h"
#include "htp-ctx.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "sum-rows-ops.h"

#define sum_rows_preamble                         \
    const struct htp_tensor *src0 = octx->src[0]; \
    const struct htp_tensor *dst  = octx->dst;    \
                                                  \
    const uint32_t ne00 = src0->ne[0];            \
    const uint32_t ne01 = src0->ne[1];            \
    const uint32_t ne02 = src0->ne[2];            \
    const uint32_t ne03 = src0->ne[3];            \
                                                  \
    const uint32_t nb00 = src0->nb[0];            \
    const uint32_t nb01 = src0->nb[1];            \
    const uint32_t nb02 = src0->nb[2];            \
    const uint32_t nb03 = src0->nb[3];            \
                                                  \
    const uint32_t  ne0 = dst->ne[0];             \
    const uint32_t  ne1 = dst->ne[1];             \
    const uint32_t  ne2 = dst->ne[2];             \
    const uint32_t  ne3 = dst->ne[3];             \
                                                  \
    const uint32_t  nb0 = dst->nb[0];             \
    const uint32_t  nb1 = dst->nb[1];             \
    const uint32_t  nb2 = dst->nb[2];             \
    const uint32_t  nb3 = dst->nb[3];             \

struct sum_rows_context {
    struct htp_ops_context * octx;
    const uint8_t * src_data;
    uint8_t       * dst_data;
    dma_addr_t      src_addr;
    dma_addr_t      dst_addr;
    uint32_t        ne00;
    size_t          src_stride;
    size_t          dst_stride;
    uint32_t        rows_per_hvx;
    uint32_t        total_rows;
    uint32_t        block_rows;
    // opt-in: clamp the summed value (fused SUM_ROWS + CLAMP, see htp-fusion.cpp). Default off.
    uint32_t        clamp;
    float           cmin;
    float           cmax;
};

static __attribute__((noinline)) void sum_rows_ne4_block_hvx(
        const float * restrict src_vtcm,
        float * restrict dst_vtcm,
        uint32_t cnt,
        bool do_clamp,
        float cmin,
        float cmax) {
    const uint32_t n_vec32 = cnt >> 5;
    const HVX_Vector * restrict vsrc = (const HVX_Vector *) src_vtcm;
    HVX_Vector * restrict vdst       = (HVX_Vector *) dst_vtcm;

    if (do_clamp) {
        const HVX_Vector v_cmin = hvx_vec_splat_f32(cmin);
        const HVX_Vector v_cmax = hvx_vec_splat_f32(cmax);
        _Pragma("clang loop unroll(disable)")
        for (uint32_t j = 0; j < n_vec32; ++j) {
            const HVX_Vector v0 = vsrc[j * 4u + 0u];
            const HVX_Vector v1 = vsrc[j * 4u + 1u];
            const HVX_Vector v2 = vsrc[j * 4u + 2u];
            const HVX_Vector v3 = vsrc[j * 4u + 3u];

            const HVX_VectorPair p0 = Q6_W_vdeal_VVR(v1, v0, -4);
            const HVX_VectorPair p1 = Q6_W_vdeal_VVR(v3, v2, -4);

            const HVX_Vector s01_23_a = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(p0), Q6_V_hi_W(p0)));
            const HVX_Vector s01_23_b = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(p1), Q6_V_hi_W(p1)));

            const HVX_VectorPair q = Q6_W_vdeal_VVR(s01_23_b, s01_23_a, -4);
            HVX_Vector sum = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(q), Q6_V_hi_W(q)));
            sum = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(sum, v_cmin), v_cmax);
            vdst[j] = sum;
        }
    } else {
        _Pragma("clang loop unroll(disable)")
        for (uint32_t j = 0; j < n_vec32; ++j) {
            const HVX_Vector v0 = vsrc[j * 4u + 0u];
            const HVX_Vector v1 = vsrc[j * 4u + 1u];
            const HVX_Vector v2 = vsrc[j * 4u + 2u];
            const HVX_Vector v3 = vsrc[j * 4u + 3u];

            const HVX_VectorPair p0 = Q6_W_vdeal_VVR(v1, v0, -4);
            const HVX_VectorPair p1 = Q6_W_vdeal_VVR(v3, v2, -4);

            const HVX_Vector s01_23_a = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(p0), Q6_V_hi_W(p0)));
            const HVX_Vector s01_23_b = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(p1), Q6_V_hi_W(p1)));

            const HVX_VectorPair q = Q6_W_vdeal_VVR(s01_23_b, s01_23_a, -4);
            vdst[j] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(q), Q6_V_hi_W(q)));
        }
    }

    _Pragma("clang loop vectorize(disable)")
    for (uint32_t i = n_vec32 << 5; i < cnt; ++i) {
        const float * r = src_vtcm + (size_t) i * 4u;
        float sum = (r[0] + r[1]) + (r[2] + r[3]);
        if (do_clamp) {
            sum = sum < cmin ? cmin : (sum > cmax ? cmax : sum);
        }
        dst_vtcm[i] = sum;
    }
}

static void sum_rows_ne4_dma_thread_f32(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    const struct sum_rows_context * smctx = (const struct sum_rows_context *) data;

    const uint32_t start_row = smctx->rows_per_hvx * ith;
    const uint32_t end_row   = MIN(start_row + smctx->rows_per_hvx, smctx->total_rows);
    if (start_row >= end_row) {
        return;
    }

    const uint32_t n_rows     = end_row - start_row;
    const uint32_t block_rows = smctx->block_rows;
    const size_t   src_blk_b  = (size_t) block_rows * 4u * sizeof(float);
    const size_t   dst_blk_b  = (size_t) block_rows * sizeof(float);
    const size_t   th_vtcm_b  = 2u * (src_blk_b + dst_blk_b);

    uint8_t * const vtcm_th = (uint8_t *) smctx->octx->ctx->vtcm_base + (size_t) ith * th_vtcm_b;
    float * const src_buf[2] = {
        (float *) vtcm_th,
        (float *) (vtcm_th + src_blk_b),
    };
    float * const dst_buf[2] = {
        (float *) (vtcm_th + 2u * src_blk_b),
        (float *) (vtcm_th + 2u * src_blk_b + dst_blk_b),
    };

    const dma_addr_t src_base = smctx->src_addr + (uint64_t) start_row * 4u * sizeof(float);
    const dma_addr_t dst_base = smctx->dst_addr + (uint64_t) start_row * sizeof(float);
    const bool  do_clamp = smctx->clamp != 0u;
    const float cmin     = smctx->cmin;
    const float cmax     = smctx->cmax;
    dma_queue * dma_q    = th->dma_q;

    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) start_row);

    const uint32_t cnt0  = MIN(block_rows, n_rows);
    const size_t   s0_b  = (size_t) cnt0 * 4u * sizeof(float);
    const size_t   d0_b  = (size_t) cnt0 * sizeof(float);
    dma_queue_push(dma_q, dma_make_data(src_buf[0], src_base), s0_b, s0_b, s0_b, 1u);
    dma_queue_pop(dma_q);

    if (cnt0 < n_rows) {
        const uint32_t cnt1 = MIN(block_rows, n_rows - cnt0);
        const size_t   s1_b = (size_t) cnt1 * 4u * sizeof(float);
        dma_queue_push(dma_q, dma_make_data(src_buf[1], src_base + (uint64_t) cnt0 * 4u * sizeof(float)), s1_b, s1_b, s1_b, 1u);
    }

    sum_rows_ne4_block_hvx(src_buf[0], dst_buf[0], cnt0, do_clamp, cmin, cmax);
    dma_queue_push(dma_q, dma_make_data(dst_base, dst_buf[0]), d0_b, d0_b, d0_b, 1u);

    uint32_t bi = 1u;
    for (uint32_t base = cnt0; base < n_rows; base += block_rows, ++bi) {
        const uint32_t slot = bi & 1u;
        const uint32_t cnt  = MIN(block_rows, n_rows - base);
        const size_t   d_b  = (size_t) cnt * sizeof(float);

        dma_queue_pop(dma_q); // read of block bi into src_buf[slot] finished
        dma_queue_pop(dma_q); // write of block bi-1 from dst_buf[slot^1] finished

        const uint32_t next_base = base + cnt;
        if (next_base < n_rows) {
            const uint32_t next_cnt = MIN(block_rows, n_rows - next_base);
            const size_t   ns_b     = (size_t) next_cnt * 4u * sizeof(float);
            dma_queue_push(dma_q, dma_make_data(src_buf[slot ^ 1u], src_base + (uint64_t) next_base * 4u * sizeof(float)),
                           ns_b, ns_b, ns_b, 1u);
        }

        sum_rows_ne4_block_hvx(src_buf[slot], dst_buf[slot], cnt, do_clamp, cmin, cmax);
        dma_queue_push(dma_q, dma_make_data(dst_base + (uint64_t) base * sizeof(float), dst_buf[slot]), d_b, d_b, d_b, 1u);
    }

    dma_queue_flush(dma_q);
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) start_row);
}

static void sum_rows_thread_f32(const htp_thread_t * th, unsigned int nth, unsigned int ith, void *data) {
    const struct sum_rows_context * smctx = (const struct sum_rows_context *) data;

    const uint32_t rows_per_hvx    = smctx->rows_per_hvx;
    const uint32_t total_rows      = smctx->total_rows;

    const uint32_t start_row = rows_per_hvx * ith;
    const uint32_t end_row   = MIN(start_row + rows_per_hvx, total_rows);

    if (start_row >= end_row) {
        return;
    }

    const size_t   src_stride = smctx->src_stride;
    const size_t   dst_stride = smctx->dst_stride;
    const uint32_t ne00       = smctx->ne00;

    const float * restrict src_th = (const float *) (smctx->src_data + (start_row * src_stride));
    float       * restrict dst_th = (float *)       (smctx->dst_data + (start_row * dst_stride));

    // Calculate actual number of rows for this thread
    const uint32_t n_rows = end_row - start_row;

    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) start_row);

    if (ne00 <= 16 && src_stride == (size_t) ne00 * sizeof(float) && dst_stride == sizeof(float)) {
        const bool  do_clamp = smctx->clamp != 0;
        const float cmin     = smctx->cmin;
        const float cmax     = smctx->cmax;
        const uint32_t block_rows = 256;
        for (uint32_t base = 0; base < n_rows; base += block_rows) {
            const uint32_t cnt = MIN(block_rows, n_rows - base);
            if (base + block_rows < n_rows) {
                const uint32_t next_cnt = MIN(block_rows, n_rows - (base + block_rows));
                hex_l2fetch_block((const uint8_t *) (src_th + (size_t)(base + block_rows) * ne00),
                                  (size_t) next_cnt * src_stride);
            }
            const float * restrict s = src_th + (size_t) base * ne00;
            float       * restrict d = dst_th + base;
            if (ne00 == 4) {
                _Pragma("clang loop vectorize(disable)")
                for (uint32_t i = 0; i < cnt; ++i) {
                    const float * r = s + (size_t) i * 4;
                    float sum = (r[0] + r[1]) + (r[2] + r[3]);
                    if (do_clamp) {
                        sum = sum < cmin ? cmin : (sum > cmax ? cmax : sum);
                    }
                    d[i] = sum;
                }
            } else {
                _Pragma("clang loop vectorize(disable)")
                for (uint32_t i = 0; i < cnt; ++i) {
                    const float * r = s + (size_t) i * ne00;
                    float sum = 0.0f;
                    for (uint32_t k = 0; k < ne00; ++k) {
                        sum += r[k];
                    }
                    if (do_clamp) {
                        sum = sum < cmin ? cmin : (sum > cmax ? cmax : sum);
                    }
                    d[i] = sum;
                }
            }
        }
    } else {
        for (uint32_t ir = 0; ir < n_rows; ir++) {
            const float * restrict src_local = (const float *) ((const uint8_t *) src_th + ir * src_stride);
            float       * restrict dst_local = (float *)       ((uint8_t *)       dst_th + ir * dst_stride);

            if (ir + 1 < n_rows) {
                hex_l2fetch((const uint8_t *) src_local + src_stride, src_stride, src_stride, 1);
            }

            float sum = hvx_reduce_sum_f32((const uint8_t *) src_local, ne00);
            if (smctx->clamp) {
                sum = sum < smctx->cmin ? smctx->cmin : (sum > smctx->cmax ? smctx->cmax : sum);
            }
            *dst_local = sum;
        }
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) start_row);
}

int op_sum_rows(struct htp_ops_context * octx) {
    sum_rows_preamble;

    if (octx->src[0]->type != HTP_TYPE_F32) {
        return HTP_STATUS_NO_SUPPORT;
    }

    if (htp_tensor_is_extended(src0) || htp_tensor_is_extended(dst)) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const struct htp_sum_rows_kernel_params * kparams =
        (const struct htp_sum_rows_kernel_params *) octx->kernel_params;

    if (!htp_ops_context_set_n_hvx(octx, kparams->n_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const uint32_t src0_nrows      = ne01 * ne02 * ne03;
    const size_t dst_data_row_size = dst->ne[0] * sizeof(float);

    uint32_t row_start = 0;
    uint32_t nrows     = src0_nrows;

    if (octx->ctx->mdev.count > 1) {
        uint32_t rows_per_chunk = 0;
        htp_tensor_mdev_rows_per_chunk(dst, sizeof(float), (uint32_t) dst_data_row_size, &rows_per_chunk);
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(src0_nrows, rows_per_chunk, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        row_start = range.start;
        nrows     = range.count;
    }

    if (nrows == 0) {
        return HTP_STATUS_OK;
    }

    const uint32_t n_hvx        = octx->n_hvx;
    const uint32_t rows_per_hvx = fastdiv(nrows + n_hvx - 1, &octx->n_hvx_div);

    struct sum_rows_context smctx = {
        .octx            = octx,
        .src_data        = (const uint8_t *) src0->data + row_start * nb01,
        .dst_data        = (uint8_t *) dst->data + row_start * nb1,
        .src_addr        = src0->data + (uint64_t) row_start * nb01,
        .dst_addr        = dst->data + (uint64_t) row_start * nb1,
        .ne00            = ne00,
        .src_stride      = nb01,
        .dst_stride      = nb1,
        .rows_per_hvx    = rows_per_hvx,
        .total_rows      = nrows,
        .block_rows      = 0u,
        .clamp           = 0,
        .cmin            = 0.0f,
        .cmax            = 0.0f,
    };

    // opt-in: fused SUM_ROWS + CLAMP. op_params[15] is 0 for a plain SUM_ROWS (ggml zeroes op_params),
    // so the default path below is unchanged.
    if (octx->op_params[15] == HTP_SUM_ROWS_FLAG_CLAMP) {
        memcpy(&smctx.cmin, &octx->op_params[0], sizeof(float));
        memcpy(&smctx.cmax, &octx->op_params[1], sizeof(float));
        smctx.clamp = 1;
    }

    const bool ne4_dma_ok =
        ne00 == 4u &&
        nb01 == 4u * sizeof(float) &&
        nb1  == sizeof(float) &&
        nrows >= 64u &&
        octx->ctx->vtcm_base != NULL &&
        src0->size > 0u && dst->size > 0u &&
        ((src0->data + src0->size <= dst->data) || (dst->data + dst->size <= src0->data));

    if (ne4_dma_ok) {
        const size_t vtcm_per_hvx = octx->ctx->vtcm_size / (2u * (size_t) n_hvx);
        // Each thread uses 2 * block_rows * (16 + 4) = 40 * block_rows bytes of VTCM.
        uint32_t block_rows = (uint32_t) hex_align_down(vtcm_per_hvx / 40u, 32u);
        if (block_rows > 1024u) {
            block_rows = 1024u;
        }
        if (block_rows >= 32u && (size_t) block_rows * 16u <= DMA_MAX_2D_ROW_SIZE) {
            smctx.rows_per_hvx = (uint32_t) hex_align_up((size_t) (nrows + n_hvx - 1u) / n_hvx, 32u);
            smctx.block_rows   = block_rows;
            work_queue_run(octx->ctx->hvx_queue, sum_rows_ne4_dma_thread_f32, &smctx, n_hvx);
            return HTP_STATUS_OK;
        }
    }

    work_queue_run(octx->ctx->hvx_queue, sum_rows_thread_f32, &smctx, n_hvx);

    return HTP_STATUS_OK;
}

struct sum_context {
    struct htp_ops_context * octx;
    const float            * src_data;
    float                    partial_sums[HTP_MAX_NHVX];
    uint32_t                 total_elems;
    uint32_t                 elems_per_hvx;
};

static void sum_thread_f32(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct sum_context * sctx = (struct sum_context *) data;
    const uint32_t start = sctx->elems_per_hvx * ith;
    const uint32_t end   = MIN(start + sctx->elems_per_hvx, sctx->total_elems);

    if (start >= end) {
        sctx->partial_sums[ith] = 0.0f;
        return;
    }

    const uint32_t n = end - start;
    const float * src = sctx->src_data + start;

    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) start);

    hex_l2fetch_block((const void *) src, n * sizeof(float));

    sctx->partial_sums[ith] = hvx_reduce_sum_f32((const uint8_t *) src, n);

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) start);
}

int op_sum(struct htp_ops_context * octx) {
    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * dst  = octx->dst;

    if (src0->type != HTP_TYPE_F32) {
        return HTP_STATUS_NO_SUPPORT;
    }

    if (htp_tensor_is_extended(src0) || htp_tensor_is_extended(dst)) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const struct htp_sum_rows_kernel_params * kparams =
        (const struct htp_sum_rows_kernel_params *) octx->kernel_params;

    if (!htp_ops_context_set_n_hvx(octx, kparams->n_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    if (octx->ctx->mdev.count > 1 && octx->ctx->mdev.idx > 0) {
        return HTP_STATUS_OK;
    }

    const uint32_t total_elems = (uint32_t) (src0->ne[0] * src0->ne[1] * src0->ne[2] * src0->ne[3]);
    if (total_elems == 0) {
        ((float *) dst->data)[0] = 0.0f;
        return HTP_STATUS_OK;
    }

    const uint32_t n_hvx         = octx->n_hvx;
    const uint32_t elems_per_hvx = kparams->elems_per_hvx;

    struct sum_context sctx = {
        .octx             = octx,
        .src_data         = (const float *) src0->data,
        .total_elems      = total_elems,
        .elems_per_hvx    = elems_per_hvx,
    };

    work_queue_run(octx->ctx->hvx_queue, sum_thread_f32, &sctx, n_hvx);

    float sum = 0.0f;
    for (uint32_t i = 0; i < n_hvx; i++) {
        sum += sctx.partial_sums[i];
    }
    ((float *) dst->data)[0] = sum;

    return HTP_STATUS_OK;
}

static inline void argmax_slice_f32(
    const float * restrict src,
    uint32_t n,
    uint32_t offset,
    float * out_val,
    int32_t * out_idx
) {
    hvx_argmax_f32(src, n, offset, out_val, out_idx);
}

// Mirrors the aligned path in hvx_argmax_f32. Use the same HVX ADD as the
// binary kernel (including the pre-v79 qf32 conversion), and preserve the
// index even if no lane beats the initial -Inf.
static inline void argmax_add_slice_f32(
        const float * base, const float * bias, uint32_t n, uint32_t offset,
        float * out_val, int32_t * out_idx, float * out_logit) {
    static const int32_t lanes[32] __attribute__((aligned(128))) = {
         0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15,
        16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
    };

    const HVX_Vector * a = (const HVX_Vector *) base;
    const HVX_Vector * b = (const HVX_Vector *) bias;
    const HVX_Vector step = Q6_V_vsplat_R(32);
    HVX_Vector current = *(const HVX_Vector *) lanes;
    HVX_Vector max_idx = current;
    HVX_Vector max_val = hvx_vec_splat_f32(-INFINITY);

    for (uint32_t v = 0; v < n / 32; ++v) {
        const HVX_Vector sum = hvx_vec_add_f32_f32(a[v], b[v]);
        const HVX_VectorPred better = Q6_Q_vcmp_gt_VsfVsf(sum, max_val);
        max_val = Q6_V_vmux_QVV(better, sum, max_val);
        max_idx = Q6_V_vmux_QVV(better, current, max_idx);
        current = Q6_Vw_vadd_VwVw(current, step);
    }

    HVX_VectorAlias vals = { .v = max_val };
    HVX_VectorAlias idxs = { .v = max_idx };
    float best_val = vals.fp32[0];
    uint32_t best_idx = idxs.w[0];
    for (uint32_t lane = 1; lane < 32; ++lane) {
        if (vals.fp32[lane] > best_val || (vals.fp32[lane] == best_val && idxs.w[lane] < best_idx)) {
            best_val = vals.fp32[lane];
            best_idx = idxs.w[lane];
        }
    }

    *out_val = best_val;
    *out_idx = (int32_t) (offset + best_idx);
    // The reduction key can be the initial -Inf even when the winning sum
    // is a NaN. Recompute just the winning vector with the same ADD.
    const uint32_t v = best_idx / 32;
    HVX_VectorAlias winner = { .v = hvx_vec_add_f32_f32(a[v], b[v]) };
    *out_logit = winner.fp32[best_idx % 32];
}

struct argmax_context {
    const float            * src_data;
    const float            * bias_data;
    int32_t                * dst_data;
    float                  * logit_data;
    uint32_t                 ne00;
    uint32_t                 src_stride;
    uint32_t                 dst_stride;
    uint32_t                 row_start;
    uint32_t                 nrows;
    uint32_t                 rows_per_hvx;
    uint32_t                 elems_per_hvx;

    float                    partial_max[HTP_MAX_NHVX];
    float                    partial_logit[HTP_MAX_NHVX];
    int32_t                  partial_idx[HTP_MAX_NHVX];
};

static void argmax_thread_single_row(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct argmax_context * actx = (struct argmax_context *) data;
    const uint32_t start = actx->elems_per_hvx * ith;
    const uint32_t end   = MIN(start + actx->elems_per_hvx, actx->ne00);

    if (start >= end) {
        actx->partial_max[ith] = -INFINITY;
        actx->partial_idx[ith] = 0;
        return;
    }

    const uint32_t n = end - start;
    const float * src = actx->src_data + start;

    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) start);

    hex_l2fetch_block((const void *) src, n * sizeof(float));

    float max_val;
    int32_t max_idx;
    if (actx->bias_data) {
        const float * bias = actx->bias_data + start;
        hex_l2fetch_block(bias, n * sizeof(float));
        argmax_add_slice_f32(src, bias, n, start, &max_val, &max_idx, &actx->partial_logit[ith]);
    } else {
        argmax_slice_f32(src, n, start, &max_val, &max_idx);
    }

    actx->partial_max[ith] = max_val;
    actx->partial_idx[ith] = max_idx;

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) start);
}

static void argmax_thread_multi_row(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct argmax_context * actx = (struct argmax_context *) data;
    const uint32_t r0 = actx->row_start + actx->rows_per_hvx * ith;
    const uint32_t r1 = MIN(r0 + actx->rows_per_hvx, actx->row_start + actx->nrows);

    if (r0 >= r1) {
        return;
    }

    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) r0);

    for (uint32_t r = r0; r < r1; r++) {
        const float * src_row = (const float *) ((const uint8_t *) actx->src_data + r * actx->src_stride);
        int32_t * dst_val     = (int32_t *) ((uint8_t *) actx->dst_data + r * actx->dst_stride);

        hex_l2fetch_block((const void *) src_row, actx->ne00 * sizeof(float));

        float max_val;
        int32_t max_idx;
        if (actx->bias_data) {
            const float * bias = actx->bias_data + (size_t) r * actx->ne00;
            hex_l2fetch_block(bias, actx->ne00 * sizeof(float));
            argmax_add_slice_f32(src_row, bias, actx->ne00, 0, &max_val, &max_idx, &actx->logit_data[r]);
        } else {
            argmax_slice_f32(src_row, actx->ne00, 0, &max_val, &max_idx);
        }

        *dst_val = max_idx;
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) r0);
}

int op_argmax(struct htp_ops_context * octx) {
    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * dst  = octx->dst;

    if (src0->type != HTP_TYPE_F32 || dst->type != HTP_TYPE_I32) {
        return HTP_STATUS_NO_SUPPORT;
    }

    if (htp_tensor_is_extended(src0) || htp_tensor_is_extended(dst)) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const struct htp_sum_rows_kernel_params * kparams =
        (const struct htp_sum_rows_kernel_params *) octx->kernel_params;

    if (!htp_ops_context_set_n_hvx(octx, kparams->n_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const uint32_t ne00 = src0->ne[0];
    const uint32_t src0_nrows = src0->ne[1] * src0->ne[2] * src0->ne[3];
    const struct htp_tensor * bias  = NULL;
    const struct htp_tensor * logit = NULL;
    if (octx->op_params[15] == HTP_ARGMAX_FLAG_ADD_LOGIT) {
        bias  = octx->src[1];
        logit = octx->dsts[1];
        if (!bias || !logit || octx->ctx->mdev.count > 1 ||
            bias->type != HTP_TYPE_F32 || logit->type != HTP_TYPE_F32 ||
            htp_tensor_is_extended(bias) || htp_tensor_is_extended(logit) ||
            src0->ne[2] != 1 || src0->ne[3] != 1 || ne00 < 32 || ne00 % 32 != 0 ||
            src0->nb[0] != sizeof(float) || src0->nb[1] < ne00 * sizeof(float) || src0->nb[1] % 128 != 0 ||
            (src0->data | bias->data) % 128 != 0 ||
            memcmp(src0->ne, bias->ne, sizeof(src0->ne)) != 0 ||
            !htp_tensor_is_contiguous(bias, sizeof(float)) ||
            !htp_tensor_is_contiguous(dst, sizeof(int32_t)) ||
            !htp_tensor_is_contiguous(logit, sizeof(float)) ||
            dst->ne[0] != src0_nrows || logit->ne[0] != 1 || logit->ne[1] != 1 ||
            logit->ne[2] != src0_nrows || logit->ne[3] != 1 ||
            (src0_nrows == 1 && (kparams->elems_per_hvx == 0 || kparams->elems_per_hvx % 32 != 0))) {
            return HTP_STATUS_INVAL_PARAMS;
        }
    }

    if (ne00 == 0 || src0_nrows == 0) {
        return HTP_STATUS_OK;
    }

    if (src0_nrows == 1) {
        if (octx->ctx->mdev.count > 1 && octx->ctx->mdev.idx > 0) {
            return HTP_STATUS_OK;
        }

        if (ne00 == 1) {
            ((int32_t *) dst->data)[0] = 0;
            return HTP_STATUS_OK;
        }

        const uint32_t n_hvx         = octx->n_hvx;
        const uint32_t elems_per_hvx = kparams->elems_per_hvx;

        struct argmax_context actx = {
            .src_data         = (const float *) src0->data,
            .bias_data        = bias ? (const float *) bias->data : NULL,
            .dst_data         = (int32_t *) dst->data,
            .ne00             = ne00,
            .src_stride       = src0->nb[1] > 0 ? (uint32_t) src0->nb[1] : (uint32_t) (ne00 * sizeof(float)),
            .dst_stride       = dst->nb[0] > 0 ? (uint32_t) dst->nb[0] : (uint32_t) sizeof(int32_t),
            .row_start        = 0,
            .nrows            = 1,
            .rows_per_hvx     = 1,
            .elems_per_hvx    = elems_per_hvx,
        };

        work_queue_run(octx->ctx->hvx_queue, argmax_thread_single_row, &actx, n_hvx);

        float best_val = actx.partial_max[0];
        uint32_t best_worker = 0;
        for (uint32_t i = 1; i < n_hvx; i++) {
            if (actx.partial_max[i] > best_val) {
                best_val = actx.partial_max[i];
                best_worker = i;
            }
        }
        ((int32_t *) dst->data)[0] = actx.partial_idx[best_worker];
        if (logit) {
            ((float *) logit->data)[0] = actx.partial_logit[best_worker];
        }
        return HTP_STATUS_OK;
    }

    uint32_t row_start = 0;
    uint32_t nrows     = src0_nrows;

    if (octx->ctx->mdev.count > 1) {
        const bool can_split = htp_tensor_mdev_data_aligned(dst) &&
                               htp_tensor_is_contiguous(dst, sizeof(int32_t));
        const uint32_t elems_per_chunk = can_split ? 32 : 0;
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(
            src0_nrows, elems_per_chunk, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        row_start = range.start;
        nrows     = range.count;
    }

    if (nrows == 0) {
        return HTP_STATUS_OK;
    }

    const uint32_t n_hvx        = octx->n_hvx;
    const uint32_t rows_per_hvx = fastdiv(nrows + n_hvx - 1, &octx->n_hvx_div);

    struct argmax_context actx = {
        .src_data         = (const float *) src0->data,
        .bias_data        = bias ? (const float *) bias->data : NULL,
        .dst_data         = (int32_t *) dst->data,
        .logit_data       = logit ? (float *) logit->data : NULL,
        .ne00             = ne00,
        .src_stride       = src0->nb[1] > 0 ? (uint32_t) src0->nb[1] : (uint32_t) (ne00 * sizeof(float)),
        .dst_stride       = dst->nb[0] > 0 ? (uint32_t) dst->nb[0] : (uint32_t) sizeof(int32_t),
        .row_start        = row_start,
        .nrows            = nrows,
        .rows_per_hvx     = rows_per_hvx,
        .elems_per_hvx    = 0,
    };

    work_queue_run(octx->ctx->hvx_queue, argmax_thread_multi_row, &actx, n_hvx);
    return HTP_STATUS_OK;
}
