#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wunused-function"

#include <HAP_farf.h>

#include <stdint.h>
#include <string.h>
#include <math.h>

#include "dma-queue.h"
#include "hex-common.h"
#include "htp-trace.h"
#include "htp-ctx.h"
#include "htp-tensor.h"
#include "hvx-utils.h"
#include "hvx-norm.h"
#include "dsv4-hc-ops.h"

// ---------------------------------------------------------------------------
// DSV4_HC_PRE
// ---------------------------------------------------------------------------

// hvx_vec_fast_sigmoid_f32_guard_2it with fewer live constants and predicates
static inline HVX_Vector dsv4_hc_sigmoid_f32(HVX_Vector v, HVX_Vector max_exp, HVX_Vector min_exp) {
    v = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(v, min_exp), max_exp);
    v = Q6_Vqf32_vmpy_VsfVsf(v, hvx_vec_splat_f32(0.5f * 1.442695022f));

    HVX_Vector in_int = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(v));
    HVX_Vector x      = Q6_Vqf32_vsub_Vqf32Vsf(v, Q6_Vsf_equals_Vw(in_int));
    HVX_Vector xx     = Q6_Vqf32_vmpy_Vqf32Vqf32(x, x);

    HVX_Vector v1 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(xx), Q6_V_vsplat_R(FAST_SIGMOID_C2));
    v1            = Q6_Vqf32_vadd_Vqf32Vsf(v1, Q6_V_vsplat_R(FAST_SIGMOID_LOG2F));

    HVX_Vector v2 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(x), Q6_V_vsplat_R(FAST_SIGMOID_C1));
    v2            = Q6_Vqf32_vmpy_Vqf32Vqf32(v2, xx);
    v2            = Q6_Vqf32_vadd_Vqf32Vqf32(v2, x);

    HVX_Vector v3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(v2, v1));
    v3            = Q6_Vw_vaslacc_VwVwR(v3, in_int, 24);

    HVX_Vector v4 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(v2, v1));
    HVX_Vector v5 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(v3, v4));

    // Newton-Raphson with 2 iterations
    HVX_Vector r = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7EEEEBB3), v5);
    for (int i = 0; i < 2; ++i) {
        const HVX_Vector rv = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r, v5));
        r = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(r, r), Q6_Vqf32_vmpy_VsfVsf(r, rv)));
    }

    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v3, r));
}

struct dsv4_hc_pre_context {
    struct htp_ops_context * octx;
    const struct htp_dsv4_hc_pre_kernel_params * kparams;
    uint32_t token_start;
    uint32_t n_chunks;
    uint32_t total_jobs;
    uint32_t jobs_per_hvx;
    float scale;
    uint8_t * vtcm;
    uint32_t dma_block_chunks;
    uint32_t dma_row_stride;
    uint32_t dma_buffer_size;
};

struct dsv4_hc_block {
    uint32_t it;
    uint32_t chunk;
    uint32_t count;
};

static inline struct dsv4_hc_block dsv4_hc_pre_block_make(
        const struct dsv4_hc_pre_context * dctx,
        uint32_t job,
        uint32_t end) {
    const uint32_t local_token = fastdiv(job, &dctx->kparams->div_n_chunks);
    const uint32_t chunk       = job - local_token*dctx->n_chunks;
    const uint32_t count       = hex_smin(dctx->dma_block_chunks, hex_smin(dctx->n_chunks - chunk, end - job));
    return (struct dsv4_hc_block) {
        .it    = dctx->token_start + local_token,
        .chunk = chunk,
        .count = count,
    };
}

static inline void dsv4_hc_pre_push_plain(
        dma_queue * dma_q,
        const struct dsv4_hc_pre_context * dctx,
        const struct dsv4_hc_block * block,
        uint8_t * spad) {
    const struct htp_tensor * x       = dctx->octx->src[0];
    const struct htp_tensor * weights = dctx->octx->src[1];
    const uint32_t row_stride         = dctx->dma_row_stride;
    const uint32_t row_size           = block->count * VLEN;

    dma_queue_push(dma_q, dma_make_data(spad, x->data + (block->it*x->nb[2] + block->chunk*VLEN)), row_stride, x->nb[1], row_size, 4);
    dma_queue_push(dma_q, dma_make_data(spad + 5*row_stride, weights->data + (block->it*weights->nb[1])), 16, 16, 16, 1);
}

static inline void dsv4_hc_pre_push_gated(
        dma_queue * dma_q,
        const struct dsv4_hc_pre_context * dctx,
        const struct dsv4_hc_block * block,
        uint8_t * spad) {
    const struct htp_tensor * x       = dctx->octx->src[0];
    const struct htp_tensor * g       = dctx->octx->src[1];
    const uint32_t row_stride         = dctx->dma_row_stride;
    const uint32_t row_size           = block->count * VLEN;

    dma_queue_push(dma_q, dma_make_data(spad, x->data + (block->it*x->nb[2] + block->chunk*VLEN)), row_stride, x->nb[1], row_size, 4);
    dma_queue_push(dma_q, dma_make_data(spad + 4*row_stride, g->data + (block->it*g->nb[2] + block->chunk*VLEN)), row_stride, g->nb[1], row_size, 4);
}

static __attribute__((noinline)) void dsv4_hc_pre_plain_block_f32(
        const struct dsv4_hc_pre_context * dctx,
        const struct dsv4_hc_block * block,
        const uint8_t * x_spad,
        uint8_t * d_spad,
        const float * wb) {
    const uint32_t row_stride = dctx->dma_row_stride;
    const HVX_Vector scale_v  = hvx_vec_splat_f32(dctx->scale);
    const HVX_Vector w0       = hvx_vec_splat_f32(wb[0]);
    const HVX_Vector w1       = hvx_vec_splat_f32(wb[1]);
    const HVX_Vector w2       = hvx_vec_splat_f32(wb[2]);
    const HVX_Vector w3       = hvx_vec_splat_f32(wb[3]);

    for (uint32_t c = 0; c < block->count; ++c) {
        const uint8_t * xb = x_spad + c*VLEN;

        HVX_Vector x0 = *(const HVX_Vector *) xb;
        HVX_Vector x1 = *(const HVX_Vector *) (xb + row_stride);
        HVX_Vector x2 = *(const HVX_Vector *) (xb + 2*row_stride);
        HVX_Vector x3 = *(const HVX_Vector *) (xb + 3*row_stride);

        HVX_Vector acc = hvx_vec_mul_f32_f32(x0, w0);
        acc = hvx_vec_add_f32_f32(acc, hvx_vec_mul_f32_f32(x1, w1));
        acc = hvx_vec_add_f32_f32(acc, hvx_vec_mul_f32_f32(x2, w2));
        acc = hvx_vec_add_f32_f32(acc, hvx_vec_mul_f32_f32(x3, w3));

        *(HVX_Vector *) (d_spad + c*VLEN) = hvx_vec_mul_f32_f32(acc, scale_v);
    }
}

static __attribute__((noinline)) void dsv4_hc_pre_gated_block_f32(
        const struct dsv4_hc_pre_context * dctx,
        const struct dsv4_hc_block * block,
        const uint8_t * restrict x_spad,
        const uint8_t * restrict g_spad,
        uint8_t * restrict d_spad) {
    const uint32_t row_stride = dctx->dma_row_stride;
    const HVX_Vector scale_v  = hvx_vec_splat_f32(dctx->scale);
    // Clamp to [-85, 85] because Q6_Vw_equals_Vsf rounds to nearest: g in (86.6434, 87.0]
    // yields round(g*0.5*log2(e))==63 -> biased exp 253 -> subnormal NR seed flushed to 0 by HVX FTZ.
    const HVX_Vector max_exp  = hvx_vec_splat_f32(85.0f);
    const HVX_Vector min_exp  = hvx_vec_splat_f32(-85.0f);
    const HVX_Vector v_hl2    = hvx_vec_splat_f32(0.5f * 1.442695022f);
    const HVX_Vector v_c2     = Q6_V_vsplat_R(FAST_SIGMOID_C2);
    const HVX_Vector v_l2     = Q6_V_vsplat_R(FAST_SIGMOID_LOG2F);
    const HVX_Vector v_c1     = Q6_V_vsplat_R(FAST_SIGMOID_C1);
    const HVX_Vector v_magic  = Q6_V_vsplat_R(0x7EEEEBB3);

    // 4-way ILP interleaved sigmoid across all 4 HC streams hides QF32 pipeline latency
    for (uint32_t c = 0; c < block->count; ++c) {
        const uint8_t * xb = x_spad + c*VLEN;
        const uint8_t * gb = g_spad + c*VLEN;

        HVX_Vector g0 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(*(const HVX_Vector *) (gb + 0*row_stride), min_exp), max_exp);
        HVX_Vector g1 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(*(const HVX_Vector *) (gb + 1*row_stride), min_exp), max_exp);
        HVX_Vector g2 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(*(const HVX_Vector *) (gb + 2*row_stride), min_exp), max_exp);
        HVX_Vector g3 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(*(const HVX_Vector *) (gb + 3*row_stride), min_exp), max_exp);

        g0 = Q6_Vqf32_vmpy_VsfVsf(g0, v_hl2);
        g1 = Q6_Vqf32_vmpy_VsfVsf(g1, v_hl2);
        g2 = Q6_Vqf32_vmpy_VsfVsf(g2, v_hl2);
        g3 = Q6_Vqf32_vmpy_VsfVsf(g3, v_hl2);

        HVX_Vector i0 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(g0));
        HVX_Vector i1 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(g1));
        HVX_Vector i2 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(g2));
        HVX_Vector i3 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(g3));

        HVX_Vector x0 = Q6_Vqf32_vsub_Vqf32Vsf(g0, Q6_Vsf_equals_Vw(i0));
        HVX_Vector x1 = Q6_Vqf32_vsub_Vqf32Vsf(g1, Q6_Vsf_equals_Vw(i1));
        HVX_Vector x2 = Q6_Vqf32_vsub_Vqf32Vsf(g2, Q6_Vsf_equals_Vw(i2));
        HVX_Vector x3 = Q6_Vqf32_vsub_Vqf32Vsf(g3, Q6_Vsf_equals_Vw(i3));

        HVX_Vector xx0 = Q6_Vqf32_vmpy_Vqf32Vqf32(x0, x0);
        HVX_Vector xx1 = Q6_Vqf32_vmpy_Vqf32Vqf32(x1, x1);
        HVX_Vector xx2 = Q6_Vqf32_vmpy_Vqf32Vqf32(x2, x2);
        HVX_Vector xx3 = Q6_Vqf32_vmpy_Vqf32Vqf32(x3, x3);

        HVX_Vector a0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(xx0), v_c2), v_l2);
        HVX_Vector a1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(xx1), v_c2), v_l2);
        HVX_Vector a2 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(xx2), v_c2), v_l2);
        HVX_Vector a3 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(xx3), v_c2), v_l2);

        HVX_Vector b0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(x0), v_c1), xx0), x0);
        HVX_Vector b1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(x1), v_c1), xx1), x1);
        HVX_Vector b2 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(x2), v_c1), xx2), x2);
        HVX_Vector b3 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(x3), v_c1), xx3), x3);

        HVX_Vector p0 = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(b0, a0)), i0, 24);
        HVX_Vector p1 = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(b1, a1)), i1, 24);
        HVX_Vector p2 = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(b2, a2)), i2, 24);
        HVX_Vector p3 = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(b3, a3)), i3, 24);

        HVX_Vector d0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(p0, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(b0, a0))));
        HVX_Vector d1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(p1, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(b1, a1))));
        HVX_Vector d2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(p2, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(b2, a2))));
        HVX_Vector d3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(p3, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(b3, a3))));

        HVX_Vector r0 = Q6_Vw_vsub_VwVw(v_magic, d0);
        HVX_Vector r1 = Q6_Vw_vsub_VwVw(v_magic, d1);
        HVX_Vector r2 = Q6_Vw_vsub_VwVw(v_magic, d2);
        HVX_Vector r3 = Q6_Vw_vsub_VwVw(v_magic, d3);

        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            HVX_Vector rv0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r0, d0));
            HVX_Vector rv1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r1, d1));
            HVX_Vector rv2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r2, d2));
            HVX_Vector rv3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r3, d3));
            r0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(r0, r0), Q6_Vqf32_vmpy_VsfVsf(r0, rv0)));
            r1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(r1, r1), Q6_Vqf32_vmpy_VsfVsf(r1, rv1)));
            r2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(r2, r2), Q6_Vqf32_vmpy_VsfVsf(r2, rv2)));
            r3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(r3, r3), Q6_Vqf32_vmpy_VsfVsf(r3, rv3)));
        }

        HVX_Vector s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(p0, r0));
        HVX_Vector s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(p1, r1));
        HVX_Vector s2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(p2, r2));
        HVX_Vector s3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(p3, r3));

        HVX_Vector acc = hvx_vec_mul_f32_f32(*(const HVX_Vector *) (xb + 0*row_stride), s0);
        acc = hvx_vec_add_f32_f32(acc, hvx_vec_mul_f32_f32(*(const HVX_Vector *) (xb + 1*row_stride), s1));
        acc = hvx_vec_add_f32_f32(acc, hvx_vec_mul_f32_f32(*(const HVX_Vector *) (xb + 2*row_stride), s2));
        acc = hvx_vec_add_f32_f32(acc, hvx_vec_mul_f32_f32(*(const HVX_Vector *) (xb + 3*row_stride), s3));

        *(HVX_Vector *) (d_spad + c*VLEN) = hvx_vec_mul_f32_f32(acc, scale_v);
    }
}

static void dsv4_hc_pre_thread_plain_f32(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct dsv4_hc_pre_context * dctx = (struct dsv4_hc_pre_context *) data;
    struct htp_ops_context *     octx = dctx->octx;

    const struct htp_tensor * dst    = octx->dst;
    const uint64_t            d_data = dst->data;

    const uint32_t row_stride  = dctx->dma_row_stride;
    const uint32_t buffer_size = dctx->dma_buffer_size;
    const uint32_t start       = dctx->jobs_per_hvx * ith;
    const uint32_t end         = hex_smin(start + dctx->jobs_per_hvx, dctx->total_jobs);
    if (start >= end) {
        return;
    }

    uint8_t * spad[2] = {
        dctx->vtcm + 2*buffer_size*ith,
        dctx->vtcm + 2*buffer_size*ith + buffer_size,
    };

    dma_queue * dma_q = th->dma_q;
    uint32_t prefetch_job = start;
    for (uint32_t i = 0; i < 2 && prefetch_job < end; ++i) {
        const struct dsv4_hc_block block = dsv4_hc_pre_block_make(dctx, prefetch_job, end);
        // empty dst writeback keeps pop order dst, x, weights in loop
        dma_queue_push(dma_q, dma_make_data(d_data, spad[i] + 4*row_stride), block.count*VLEN, block.count*VLEN, 0, 0);
        dsv4_hc_pre_push_plain(dma_q, dctx, &block, spad[i]);
        prefetch_job += block.count;
    }

    struct htp_thread_trace * tr = th->trace;

    uint32_t job  = start;
    uint32_t curr = 0;
    while (job < end) {
        const struct dsv4_hc_block block = dsv4_hc_pre_block_make(dctx, job, end);

        dma_queue_pop(dma_q);
        dma_queue_pop(dma_q);
        dma_queue_pop(dma_q);

        const float * wb = (const float *) (spad[curr] + 5*row_stride);
        uint8_t * d_spad = spad[curr] + 4*row_stride;

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) block.it);
        dsv4_hc_pre_plain_block_f32(dctx, &block, spad[curr], d_spad, wb);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) block.it);

        const uint64_t d_dst = d_data + (block.it*dst->nb[1] + block.chunk*VLEN);
        dma_queue_push(dma_q, dma_make_data(d_dst, d_spad), block.count*VLEN, block.count*VLEN, block.count*VLEN, 1);

        if (prefetch_job < end) {
            const struct dsv4_hc_block next = dsv4_hc_pre_block_make(dctx, prefetch_job, end);
            dsv4_hc_pre_push_plain(dma_q, dctx, &next, spad[curr]);
            prefetch_job += next.count;
        }

        job += block.count;
        curr ^= 1;
    }

    dma_queue_flush(dma_q);

    (void) nth;
}

static void dsv4_hc_pre_thread_gated_f32(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct dsv4_hc_pre_context * dctx = (struct dsv4_hc_pre_context *) data;
    struct htp_ops_context *     octx = dctx->octx;

    const struct htp_tensor * dst    = octx->dst;
    const uint64_t            d_data = dst->data;

    const uint32_t row_stride  = dctx->dma_row_stride;
    const uint32_t buffer_size = dctx->dma_buffer_size;
    const uint32_t start       = dctx->jobs_per_hvx * ith;
    const uint32_t end         = hex_smin(start + dctx->jobs_per_hvx, dctx->total_jobs);
    if (start >= end) {
        return;
    }

    uint8_t * spad[2] = {
        dctx->vtcm + 2*buffer_size*ith,
        dctx->vtcm + 2*buffer_size*ith + buffer_size,
    };

    dma_queue * dma_q = th->dma_q;
    uint32_t prefetch_job = start;
    for (uint32_t i = 0; i < 2 && prefetch_job < end; ++i) {
        const struct dsv4_hc_block block = dsv4_hc_pre_block_make(dctx, prefetch_job, end);
        // empty dst writeback keeps pop order dst, x, g in loop
        dma_queue_push(dma_q, dma_make_data(d_data, spad[i] + 8*row_stride), block.count*VLEN, block.count*VLEN, 0, 0);
        dsv4_hc_pre_push_gated(dma_q, dctx, &block, spad[i]);
        prefetch_job += block.count;
    }

    struct htp_thread_trace * tr = th->trace;

    uint32_t job  = start;
    uint32_t curr = 0;
    while (job < end) {
        const struct dsv4_hc_block block = dsv4_hc_pre_block_make(dctx, job, end);

        dma_queue_pop(dma_q);
        dma_queue_pop(dma_q);
        dma_queue_pop(dma_q);

        uint8_t * d_spad = spad[curr] + 8*row_stride;

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) block.it);
        dsv4_hc_pre_gated_block_f32(dctx, &block, spad[curr], spad[curr] + 4*row_stride, d_spad);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) block.it);

        const uint64_t d_dst = d_data + (block.it*dst->nb[1] + block.chunk*VLEN);
        dma_queue_push(dma_q, dma_make_data(d_dst, d_spad), block.count*VLEN, block.count*VLEN, block.count*VLEN, 1);

        if (prefetch_job < end) {
            const struct dsv4_hc_block next = dsv4_hc_pre_block_make(dctx, prefetch_job, end);
            dsv4_hc_pre_push_gated(dma_q, dctx, &next, spad[curr]);
            prefetch_job += next.count;
        }

        job += block.count;
        curr ^= 1;
    }

    dma_queue_flush(dma_q);

    (void) nth;
}

int op_dsv4_hc_pre(struct htp_ops_context * octx) {
    const struct htp_tensor * x       = octx->src[0];
    const struct htp_tensor * weights = octx->src[1];
    const struct htp_tensor * dst     = octx->dst;

    const struct htp_dsv4_hc_pre_kernel_params * kparams =
        (const struct htp_dsv4_hc_pre_kernel_params *) octx->kernel_params;

    const uint32_t n_hvx = kparams->n_hvx;
    if (!htp_ops_context_set_n_hvx_div(octx, n_hvx, kparams->div_n_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    uint32_t token_start     = 0;
    uint32_t n_tokens        = x->ne[2];
    uint32_t total_jobs      = kparams->total_jobs;
    uint32_t jobs_per_hvx    = kparams->jobs_per_hvx;
    if (octx->ctx->mdev.count > 1) {
        const bool can_split = htp_tensor_mdev_data_aligned(dst) && ((dst->nb[1] & (HTP_TENSOR_MDEV_LINE_SIZE - 1)) == 0);
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(n_tokens, can_split ? 1 : 0, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        token_start     = range.start;
        n_tokens        = range.count;
        total_jobs      = n_tokens * kparams->n_chunks;
        jobs_per_hvx    = fastdiv(total_jobs + n_hvx - 1, &kparams->div_n_hvx);
    }

    if (n_tokens == 0) {
        return HTP_STATUS_OK;
    }

    float scale;
    memcpy(&scale, octx->op_params, sizeof(scale));

    struct dsv4_hc_pre_context dctx = {
        .octx             = octx,
        .kparams          = kparams,
        .token_start      = token_start,
        .n_chunks         = kparams->n_chunks,
        .total_jobs       = total_jobs,
        .jobs_per_hvx     = jobs_per_hvx,
        .scale            = scale,
        .vtcm             = (uint8_t *) octx->ctx->vtcm_base,
        .dma_block_chunks = kparams->dma_block_chunks,
        .dma_row_stride   = kparams->dma_row_stride,
        .dma_buffer_size  = kparams->dma_buffer_size,
    };

    work_queue_func_t worker = NULL;
    switch (kparams->kernel_type) {
        case HTP_DSV4_HC_PRE_KERNEL_PLAIN: worker = dsv4_hc_pre_thread_plain_f32; break;
        case HTP_DSV4_HC_PRE_KERNEL_GATED: worker = dsv4_hc_pre_thread_gated_f32; break;
        default: return HTP_STATUS_INVAL_PARAMS;
    }

    FARF(HIGH, "dsv4-hc-pre: (%ux%ux%u) -> (%ux%u) : ktype %u tokens %u:%u nhvx %u\n",
         x->ne[0], x->ne[1], x->ne[2], dst->ne[0], dst->ne[1], kparams->kernel_type,
         token_start, token_start + n_tokens, n_hvx);

    work_queue_run(octx->ctx->hvx_queue, worker, &dctx, n_hvx);
    return HTP_STATUS_OK;
}

// ---------------------------------------------------------------------------
// DSV4_HC_POST
// ---------------------------------------------------------------------------

struct dsv4_hc_post_context {
    struct htp_ops_context * octx;
    const struct htp_dsv4_hc_post_kernel_params * kparams;
    uint32_t token_start;
    uint32_t post_tok0;
    uint32_t total_jobs;
    uint32_t jobs_per_hvx;
    uint8_t * vtcm;
    uint8_t * gamma_vtcm;
    uint8_t * post_vtcm;
    uint8_t * x_vtcm;
    uint32_t  x_vtcm_tok0;
    uint32_t  rms_batch_tokens;
    uint32_t  rms_slot_stride;
    bool      rms_contig_dma;
    // Stream-sharded fast path fields (single-device small-n_tokens fused RMS)
    uint32_t  stream_n_tokens;
    uint32_t  stream_chunk_toks;
    uint32_t  stream_streams_per_th;
    size_t    stream_th_stride;
    size_t    stream_gamma_alloc;
    size_t    stream_slot_bytes;
};

static inline struct dsv4_hc_block dsv4_hc_post_block_make(
        const struct dsv4_hc_post_context * dctx,
        uint32_t job,
        uint32_t end,
        uint32_t block_chunks) {
    const uint32_t local_token = fastdiv(job, &dctx->kparams->div_n_chunks);
    const uint32_t chunk       = job - local_token*dctx->kparams->n_chunks;
    const uint32_t count       = hex_smin(block_chunks, hex_smin(dctx->kparams->n_chunks - chunk, end - job));
    return (struct dsv4_hc_block) {
        .it    = dctx->token_start + local_token,
        .chunk = chunk,
        .count = count,
    };
}

static __attribute__((noinline)) void dsv4_hc_post_identity_block_f32(
        const uint8_t * restrict xb,
        const uint8_t * restrict rb,
        size_t r_stride,
        uint8_t * restrict db,
        size_t d_stride,
        uint32_t count,
        const float * p) {
    // 4-stream interleaved: load xv[i] once across all 4 streams and hide QF32 pipeline latency.
    const HVX_Vector p0 = hvx_vec_splat_f32(p[0]);
    const HVX_Vector p1 = hvx_vec_splat_f32(p[1]);
    const HVX_Vector p2 = hvx_vec_splat_f32(p[2]);
    const HVX_Vector p3 = hvx_vec_splat_f32(p[3]);

    const HVX_Vector * restrict xv  = (const HVX_Vector *) xb;
    const HVX_Vector * restrict rv0 = (const HVX_Vector *) (rb + 0 * r_stride);
    const HVX_Vector * restrict rv1 = (const HVX_Vector *) (rb + 1 * r_stride);
    const HVX_Vector * restrict rv2 = (const HVX_Vector *) (rb + 2 * r_stride);
    const HVX_Vector * restrict rv3 = (const HVX_Vector *) (rb + 3 * r_stride);
    HVX_Vector * restrict       dv0 = (HVX_Vector *) (db + 0 * d_stride);
    HVX_Vector * restrict       dv1 = (HVX_Vector *) (db + 1 * d_stride);
    HVX_Vector * restrict       dv2 = (HVX_Vector *) (db + 2 * d_stride);
    HVX_Vector * restrict       dv3 = (HVX_Vector *) (db + 3 * d_stride);

    #pragma clang loop unroll(disable)
    for (uint32_t i = 0; i < count; ++i) {
        const HVX_Vector xi = xv[i];
        dv0[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(xi, p0), rv0[i]));
        dv1[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(xi, p1), rv1[i]));
        dv2[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(xi, p2), rv2[i]));
        dv3[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(xi, p3), rv3[i]));
    }
}

static __attribute__((noinline)) void dsv4_hc_post_comb_block_f32(
        const uint8_t * xb,
        const uint8_t * rb,
        size_t r_stride,
        uint8_t * db,
        size_t d_stride,
        uint32_t count,
        const float * p,
        const float * c) {
    for (uint32_t id = 0; id < 4; ++id) {
        const HVX_Vector pv = hvx_vec_splat_f32(p[id]);
        const HVX_Vector c0 = hvx_vec_splat_f32(c[id]);
        const HVX_Vector c1 = hvx_vec_splat_f32(c[4 + id]);
        const HVX_Vector c2 = hvx_vec_splat_f32(c[8 + id]);
        const HVX_Vector c3 = hvx_vec_splat_f32(c[12 + id]);
        uint8_t * dd = db + id*d_stride;

        for (uint32_t i = 0; i < count; ++i) {
            const uint8_t * r = rb + i*VLEN;
            HVX_Vector acc = hvx_vec_mul_f32_f32(*(const HVX_Vector *) (xb + i*VLEN), pv);
            acc = hvx_vec_add_f32_f32(acc, hvx_vec_mul_f32_f32(*(const HVX_Vector *) r, c0));
            acc = hvx_vec_add_f32_f32(acc, hvx_vec_mul_f32_f32(*(const HVX_Vector *) (r + r_stride), c1));
            acc = hvx_vec_add_f32_f32(acc, hvx_vec_mul_f32_f32(*(const HVX_Vector *) (r + 2*r_stride), c2));
            acc = hvx_vec_add_f32_f32(acc, hvx_vec_mul_f32_f32(*(const HVX_Vector *) (r + 3*r_stride), c3));
            *(HVX_Vector *) (dd + i*VLEN) = acc;
        }
    }
}

static inline void dsv4_hc_post_push_identity(
        dma_queue * dma_q,
        const struct dsv4_hc_post_context * dctx,
        const struct dsv4_hc_block * block,
        uint8_t * spad) {
    const struct htp_tensor * x        = dctx->octx->src[0];
    const struct htp_tensor * residual = dctx->octx->src[1];
    const struct htp_tensor * post     = dctx->octx->src[2];
    const uint32_t row_stride          = dctx->kparams->dma_row_stride;
    const uint32_t row_size            = block->count * VLEN;

    dma_queue_push(dma_q, dma_make_data(spad, residual->data + (block->it*residual->nb[2] + block->chunk*VLEN)),
                   row_stride, residual->nb[1], row_size, 4);
    dma_queue_push(dma_q, dma_make_data(spad + 4*row_stride, x->data + (block->it*x->nb[1] + block->chunk*VLEN)),
                   row_stride, row_size, row_size, 1);
    if (dctx->post_vtcm == NULL) {
        dma_queue_push(dma_q, dma_make_data(spad + 9*row_stride, post->data + (block->it*post->nb[1])),
                       16, 16, 16, 1);
    }
}

static inline HVX_Vector dsv4_hc_post_sigmoid_1vec_f32(HVX_Vector x) {
    const HVX_Vector max_exp  = hvx_vec_splat_f32(85.0f);
    const HVX_Vector min_exp  = hvx_vec_splat_f32(-85.0f);
    const HVX_Vector v_hl2    = hvx_vec_splat_f32(0.5f * 1.442695022f);
    const HVX_Vector v_zero   = Q6_V_vzero();
    const HVX_Vector v_c2_qf  = Q6_Vqf32_vadd_VsfVsf(Q6_V_vsplat_R(FAST_SIGMOID_C2), v_zero);
    const HVX_Vector v_l2     = Q6_V_vsplat_R(FAST_SIGMOID_LOG2F);
    const HVX_Vector v_c1_qf  = Q6_Vqf32_vadd_VsfVsf(Q6_V_vsplat_R(FAST_SIGMOID_C1), v_zero);
    const HVX_Vector v_magic  = Q6_V_vsplat_R(0x7EEEEBB3);
    const HVX_Vector v_two_qf = Q6_Vqf32_vadd_VsfVsf(hvx_vec_splat_f32(2.0f), v_zero);

    const HVX_Vector g  = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(x, min_exp), max_exp), v_hl2);
    const HVX_Vector iv = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(g));
    const HVX_Vector f  = Q6_Vqf32_vsub_Vqf32Vsf(g, Q6_Vsf_equals_Vw(iv));
    const HVX_Vector ff = Q6_Vqf32_vmpy_Vqf32Vqf32(f, f);
    const HVX_Vector a  = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(ff, v_c2_qf), v_l2);
    const HVX_Vector b  = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(f, v_c1_qf), ff), f);
    const HVX_Vector p_sf = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(b, a)), iv, 24);
#if __HVX_ARCH__ >= 79
    const HVX_Vector p_qf = Q6_Vqf32_vadd_VsfVsf(p_sf, v_zero);
    const HVX_Vector d_qf = Q6_Vqf32_vsub_Vqf32Vqf32(p_qf, Q6_Vqf32_vsub_Vqf32Vqf32(b, a));
    HVX_Vector r = Q6_Vqf32_vadd_VsfVsf(Q6_Vw_vsub_VwVw(v_magic, Q6_Vsf_equals_Vqf32(d_qf)), v_zero);
    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        r = Q6_Vqf32_vmpy_Vqf32Vqf32(r, Q6_Vqf32_vsub_Vqf32Vqf32(v_two_qf, Q6_Vqf32_vmpy_Vqf32Vqf32(r, d_qf)));
    }
    const HVX_Vector s = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(p_qf, r));
#else
    const HVX_Vector d = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(p_sf, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(b, a))));
    HVX_Vector r = Q6_Vw_vsub_VwVw(v_magic, d);
    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        const HVX_Vector t = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(v_two_qf, Q6_Vqf32_vmpy_VsfVsf(r, d)));
        r = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r, t));
    }
    const HVX_Vector s = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(p_sf, r));
#endif
    return Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x, min_exp), s, v_zero);
}

static void dsv4_hc_post_apply_sigmoid_f32(
        uint8_t * buf,
        uint32_t n_elems,
        float pre_scale,
        float post_scale) {
    HVX_Vector * restrict vbuf = (HVX_Vector *) buf;

    const bool do_pre         = (pre_scale != 1.0f);
    const bool do_post        = (post_scale != 1.0f);
    const HVX_Vector v_pre    = hvx_vec_splat_f32(pre_scale);
    const HVX_Vector v_post   = hvx_vec_splat_f32(post_scale);
    // Clamp to [-85, 85] because Q6_Vw_equals_Vsf rounds to nearest: g in (86.6434, 87.0]
    // yields round(g*0.5*log2(e))==63 -> biased exp 253 -> subnormal NR seed flushed to 0 by HVX FTZ.
    // At ±85, |round| <= 61 (normal NR seed) and sigmoid(+85)==1.0f exact, sigmoid(-85)~1.2e-37.
    const HVX_Vector max_exp  = hvx_vec_splat_f32(85.0f);
    const HVX_Vector min_exp  = hvx_vec_splat_f32(-85.0f);
    const HVX_Vector v_hl2    = hvx_vec_splat_f32(0.5f * 1.442695022f);
    const HVX_Vector v_zero   = Q6_V_vzero();
    const HVX_Vector v_c2_qf  = Q6_Vqf32_vadd_VsfVsf(Q6_V_vsplat_R(FAST_SIGMOID_C2), v_zero);
    const HVX_Vector v_l2     = Q6_V_vsplat_R(FAST_SIGMOID_LOG2F);
    const HVX_Vector v_c1_qf  = Q6_Vqf32_vadd_VsfVsf(Q6_V_vsplat_R(FAST_SIGMOID_C1), v_zero);
    const HVX_Vector v_magic  = Q6_V_vsplat_R(0x7EEEEBB3);
    const HVX_Vector v_two_qf = Q6_Vqf32_vadd_VsfVsf(hvx_vec_splat_f32(2.0f), v_zero);

    const uint32_t nvec = n_elems / VLEN_FP32;
    const uint32_t nloe = n_elems % VLEN_FP32;

    // 4-way ILP interleaved pure-qf32 sigmoid with 3 Newton-Raphson iterations (<1.2e-6 max error vs fp64)
    uint32_t i = 0;
    for (; i + 4u <= nvec; i += 4u) {
        HVX_Vector x0 = vbuf[i + 0];
        HVX_Vector x1 = vbuf[i + 1];
        HVX_Vector x2 = vbuf[i + 2];
        HVX_Vector x3 = vbuf[i + 3];

        if (do_pre) {
            x0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x0, v_pre));
            x1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x1, v_pre));
            x2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x2, v_pre));
            x3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x3, v_pre));
        }

        const HVX_Vector g0 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(x0, min_exp), max_exp), v_hl2);
        const HVX_Vector g1 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(x1, min_exp), max_exp), v_hl2);
        const HVX_Vector g2 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(x2, min_exp), max_exp), v_hl2);
        const HVX_Vector g3 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(x3, min_exp), max_exp), v_hl2);

        const HVX_Vector i0 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(g0));
        const HVX_Vector i1 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(g1));
        const HVX_Vector i2 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(g2));
        const HVX_Vector i3 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(g3));

        const HVX_Vector f0 = Q6_Vqf32_vsub_Vqf32Vsf(g0, Q6_Vsf_equals_Vw(i0));
        const HVX_Vector f1 = Q6_Vqf32_vsub_Vqf32Vsf(g1, Q6_Vsf_equals_Vw(i1));
        const HVX_Vector f2 = Q6_Vqf32_vsub_Vqf32Vsf(g2, Q6_Vsf_equals_Vw(i2));
        const HVX_Vector f3 = Q6_Vqf32_vsub_Vqf32Vsf(g3, Q6_Vsf_equals_Vw(i3));

        const HVX_Vector ff0 = Q6_Vqf32_vmpy_Vqf32Vqf32(f0, f0);
        const HVX_Vector ff1 = Q6_Vqf32_vmpy_Vqf32Vqf32(f1, f1);
        const HVX_Vector ff2 = Q6_Vqf32_vmpy_Vqf32Vqf32(f2, f2);
        const HVX_Vector ff3 = Q6_Vqf32_vmpy_Vqf32Vqf32(f3, f3);

        const HVX_Vector a0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(ff0, v_c2_qf), v_l2);
        const HVX_Vector a1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(ff1, v_c2_qf), v_l2);
        const HVX_Vector a2 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(ff2, v_c2_qf), v_l2);
        const HVX_Vector a3 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(ff3, v_c2_qf), v_l2);

        const HVX_Vector b0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(f0, v_c1_qf), ff0), f0);
        const HVX_Vector b1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(f1, v_c1_qf), ff1), f1);
        const HVX_Vector b2 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(f2, v_c1_qf), ff2), f2);
        const HVX_Vector b3 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(f3, v_c1_qf), ff3), f3);

        const HVX_Vector p0_sf = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(b0, a0)), i0, 24);
        const HVX_Vector p1_sf = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(b1, a1)), i1, 24);
        const HVX_Vector p2_sf = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(b2, a2)), i2, 24);
        const HVX_Vector p3_sf = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(b3, a3)), i3, 24);

#if __HVX_ARCH__ >= 79
        const HVX_Vector p0_qf = Q6_Vqf32_vadd_VsfVsf(p0_sf, v_zero);
        const HVX_Vector p1_qf = Q6_Vqf32_vadd_VsfVsf(p1_sf, v_zero);
        const HVX_Vector p2_qf = Q6_Vqf32_vadd_VsfVsf(p2_sf, v_zero);
        const HVX_Vector p3_qf = Q6_Vqf32_vadd_VsfVsf(p3_sf, v_zero);

        const HVX_Vector d0_qf = Q6_Vqf32_vsub_Vqf32Vqf32(p0_qf, Q6_Vqf32_vsub_Vqf32Vqf32(b0, a0));
        const HVX_Vector d1_qf = Q6_Vqf32_vsub_Vqf32Vqf32(p1_qf, Q6_Vqf32_vsub_Vqf32Vqf32(b1, a1));
        const HVX_Vector d2_qf = Q6_Vqf32_vsub_Vqf32Vqf32(p2_qf, Q6_Vqf32_vsub_Vqf32Vqf32(b2, a2));
        const HVX_Vector d3_qf = Q6_Vqf32_vsub_Vqf32Vqf32(p3_qf, Q6_Vqf32_vsub_Vqf32Vqf32(b3, a3));

        HVX_Vector r0 = Q6_Vqf32_vadd_VsfVsf(Q6_Vw_vsub_VwVw(v_magic, Q6_Vsf_equals_Vqf32(d0_qf)), v_zero);
        HVX_Vector r1 = Q6_Vqf32_vadd_VsfVsf(Q6_Vw_vsub_VwVw(v_magic, Q6_Vsf_equals_Vqf32(d1_qf)), v_zero);
        HVX_Vector r2 = Q6_Vqf32_vadd_VsfVsf(Q6_Vw_vsub_VwVw(v_magic, Q6_Vsf_equals_Vqf32(d2_qf)), v_zero);
        HVX_Vector r3 = Q6_Vqf32_vadd_VsfVsf(Q6_Vw_vsub_VwVw(v_magic, Q6_Vsf_equals_Vqf32(d3_qf)), v_zero);

        #pragma unroll
        for (int it = 0; it < 3; ++it) {
            r0 = Q6_Vqf32_vmpy_Vqf32Vqf32(r0, Q6_Vqf32_vsub_Vqf32Vqf32(v_two_qf, Q6_Vqf32_vmpy_Vqf32Vqf32(r0, d0_qf)));
            r1 = Q6_Vqf32_vmpy_Vqf32Vqf32(r1, Q6_Vqf32_vsub_Vqf32Vqf32(v_two_qf, Q6_Vqf32_vmpy_Vqf32Vqf32(r1, d1_qf)));
            r2 = Q6_Vqf32_vmpy_Vqf32Vqf32(r2, Q6_Vqf32_vsub_Vqf32Vqf32(v_two_qf, Q6_Vqf32_vmpy_Vqf32Vqf32(r2, d2_qf)));
            r3 = Q6_Vqf32_vmpy_Vqf32Vqf32(r3, Q6_Vqf32_vsub_Vqf32Vqf32(v_two_qf, Q6_Vqf32_vmpy_Vqf32Vqf32(r3, d3_qf)));
        }

        HVX_Vector s0 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x0, min_exp), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(p0_qf, r0)), v_zero);
        HVX_Vector s1 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x1, min_exp), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(p1_qf, r1)), v_zero);
        HVX_Vector s2 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x2, min_exp), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(p2_qf, r2)), v_zero);
        HVX_Vector s3 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x3, min_exp), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(p3_qf, r3)), v_zero);
#else
        const HVX_Vector d0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(p0_sf, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(b0, a0))));
        const HVX_Vector d1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(p1_sf, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(b1, a1))));
        const HVX_Vector d2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(p2_sf, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(b2, a2))));
        const HVX_Vector d3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(p3_sf, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(b3, a3))));

        HVX_Vector r0 = Q6_Vw_vsub_VwVw(v_magic, d0);
        HVX_Vector r1 = Q6_Vw_vsub_VwVw(v_magic, d1);
        HVX_Vector r2 = Q6_Vw_vsub_VwVw(v_magic, d2);
        HVX_Vector r3 = Q6_Vw_vsub_VwVw(v_magic, d3);

        #pragma unroll
        for (int it = 0; it < 3; ++it) {
            const HVX_Vector t0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(v_two_qf, Q6_Vqf32_vmpy_VsfVsf(r0, d0)));
            const HVX_Vector t1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(v_two_qf, Q6_Vqf32_vmpy_VsfVsf(r1, d1)));
            const HVX_Vector t2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(v_two_qf, Q6_Vqf32_vmpy_VsfVsf(r2, d2)));
            const HVX_Vector t3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(v_two_qf, Q6_Vqf32_vmpy_VsfVsf(r3, d3)));
            r0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r0, t0));
            r1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r1, t1));
            r2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r2, t2));
            r3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r3, t3));
        }

        HVX_Vector s0 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x0, min_exp), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(p0_sf, r0)), v_zero);
        HVX_Vector s1 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x1, min_exp), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(p1_sf, r1)), v_zero);
        HVX_Vector s2 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x2, min_exp), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(p2_sf, r2)), v_zero);
        HVX_Vector s3 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x3, min_exp), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(p3_sf, r3)), v_zero);
#endif

        if (do_post) {
            s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s0, v_post));
            s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s1, v_post));
            s2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s2, v_post));
            s3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s3, v_post));
        }

        vbuf[i + 0] = s0;
        vbuf[i + 1] = s1;
        vbuf[i + 2] = s2;
        vbuf[i + 3] = s3;
    }

    for (; i < nvec; ++i) {
        HVX_Vector v = vbuf[i];
        if (do_pre) {
            v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v, v_pre));
        }
        v = dsv4_hc_post_sigmoid_1vec_f32(v);
        if (do_post) {
            v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v, v_post));
        }
        vbuf[i] = v;
    }
    if (nloe) {
        HVX_Vector v = vbuf[nvec];
        if (do_pre) {
            v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v, v_pre));
        }
        v = dsv4_hc_post_sigmoid_1vec_f32(v);
        if (do_post) {
            v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v, v_post));
        }
        hvx_vec_store_a((void *) &vbuf[nvec], nloe * sizeof(float), v);
    }
}

static inline void dsv4_hc_post_push_comb(
        dma_queue * dma_q,
        const struct dsv4_hc_post_context * dctx,
        const struct dsv4_hc_block * block,
        uint8_t * spad) {
    const struct htp_tensor * comb = dctx->octx->src[3];
    const uint32_t row_stride      = dctx->kparams->dma_row_stride;

    dsv4_hc_post_push_identity(dma_q, dctx, block, spad);
    dma_queue_push(dma_q, dma_make_data(spad + 9*row_stride + 64, comb->data + (block->it*comb->nb[2])),
                   16, comb->nb[1], 16, 4);
}

static void dsv4_hc_post_thread_identity_f32(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct dsv4_hc_post_context * dctx = (struct dsv4_hc_post_context *) data;
    struct htp_ops_context *      octx = dctx->octx;

    const struct htp_tensor * dst    = octx->dst;
    const uint64_t            d_data = dst->data;

    const uint32_t block_chunks = dctx->kparams->dma_block_chunks;
    const uint32_t row_stride   = dctx->kparams->dma_row_stride;
    const uint32_t buffer_size  = dctx->kparams->dma_buffer_size;
    const uint32_t start        = dctx->jobs_per_hvx * ith;
    const uint32_t end          = hex_smin(start + dctx->jobs_per_hvx, dctx->total_jobs);
    if (start >= end) {
        return;
    }

    uint8_t * spad[2] = {
        dctx->vtcm + 2*buffer_size*ith,
        dctx->vtcm + 2*buffer_size*ith + buffer_size,
    };

    dma_queue * dma_q = th->dma_q;
    uint32_t prefetch_job = start;
    for (uint32_t i = 0; i < 2 && prefetch_job < end; ++i) {
        const struct dsv4_hc_block block = dsv4_hc_post_block_make(dctx, prefetch_job, end, block_chunks);
        // empty dst writeback keeps pop order dst, residual, x, post in loop
        dma_queue_push(dma_q, dma_make_data(d_data, spad[i] + 5*row_stride), dst->nb[1], row_stride, 0, 0);
        dsv4_hc_post_push_identity(dma_q, dctx, &block, spad[i]);
        prefetch_job += block.count;
    }

    struct htp_thread_trace * tr = th->trace;

    uint32_t job  = start;
    uint32_t curr = 0;
    while (job < end) {
        const struct dsv4_hc_block block = dsv4_hc_post_block_make(dctx, job, end, block_chunks);

        dma_queue_pop(dma_q);
        dma_queue_pop(dma_q);
        dma_queue_pop(dma_q);
        if (dctx->post_vtcm == NULL) {
            dma_queue_pop(dma_q);
        }

        const float * p      = dctx->post_vtcm
                               ? (const float *) (dctx->post_vtcm + (size_t) (block.it - dctx->post_tok0) * 16u)
                               : (const float *) (spad[curr] + 9*row_stride);
        uint8_t *     d_spad = spad[curr] + 5*row_stride;

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) block.it);
        dsv4_hc_post_identity_block_f32(spad[curr] + 4*row_stride, spad[curr], row_stride, d_spad, row_stride, block.count, p);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) block.it);

        const uint64_t d_dst = d_data + (block.it*dst->nb[2] + block.chunk*VLEN);
        dma_queue_push(dma_q, dma_make_data(d_dst, d_spad), dst->nb[1], row_stride, block.count*VLEN, 4);

        if (prefetch_job < end) {
            const struct dsv4_hc_block next = dsv4_hc_post_block_make(dctx, prefetch_job, end, block_chunks);
            dsv4_hc_post_push_identity(dma_q, dctx, &next, spad[curr]);
            prefetch_job += next.count;
        }

        job += block.count;
        curr ^= 1;
    }

    dma_queue_flush(dma_q);

    (void) nth;
}

static void dsv4_hc_post_thread_comb_f32(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct dsv4_hc_post_context * dctx = (struct dsv4_hc_post_context *) data;
    struct htp_ops_context *      octx = dctx->octx;

    const struct htp_tensor * dst    = octx->dst;
    const uint64_t            d_data = dst->data;

    const uint32_t block_chunks = dctx->kparams->dma_block_chunks;
    const uint32_t row_stride   = dctx->kparams->dma_row_stride;
    const uint32_t buffer_size  = dctx->kparams->dma_buffer_size;
    const uint32_t start        = dctx->jobs_per_hvx * ith;
    const uint32_t end          = hex_smin(start + dctx->jobs_per_hvx, dctx->total_jobs);
    if (start >= end) {
        return;
    }

    uint8_t * spad[2] = {
        dctx->vtcm + 2*buffer_size*ith,
        dctx->vtcm + 2*buffer_size*ith + buffer_size,
    };

    dma_queue * dma_q = th->dma_q;
    uint32_t prefetch_job = start;
    for (uint32_t i = 0; i < 2 && prefetch_job < end; ++i) {
        const struct dsv4_hc_block block = dsv4_hc_post_block_make(dctx, prefetch_job, end, block_chunks);
        // empty dst writeback keeps pop order dst, residual, x, post, comb in loop
        dma_queue_push(dma_q, dma_make_data(d_data, spad[i] + 5*row_stride), dst->nb[1], row_stride, 0, 0);
        dsv4_hc_post_push_comb(dma_q, dctx, &block, spad[i]);
        prefetch_job += block.count;
    }

    struct htp_thread_trace * tr = th->trace;

    uint32_t job  = start;
    uint32_t curr = 0;
    while (job < end) {
        const struct dsv4_hc_block block = dsv4_hc_post_block_make(dctx, job, end, block_chunks);

        dma_queue_pop(dma_q);
        dma_queue_pop(dma_q);
        dma_queue_pop(dma_q);
        dma_queue_pop(dma_q);
        dma_queue_pop(dma_q);

        const float * p      = (const float *) (spad[curr] + 9*row_stride);
        const float * c      = (const float *) (spad[curr] + 9*row_stride + 64);
        uint8_t *     d_spad = spad[curr] + 5*row_stride;

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) block.it);
        dsv4_hc_post_comb_block_f32(spad[curr] + 4*row_stride, spad[curr], row_stride, d_spad, row_stride, block.count, p, c);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) block.it);

        const uint64_t d_dst = d_data + (block.it*dst->nb[2] + block.chunk*VLEN);
        dma_queue_push(dma_q, dma_make_data(d_dst, d_spad), dst->nb[1], row_stride, block.count*VLEN, 4);

        if (prefetch_job < end) {
            const struct dsv4_hc_block next = dsv4_hc_post_block_make(dctx, prefetch_job, end, block_chunks);
            dsv4_hc_post_push_comb(dma_q, dctx, &next, spad[curr]);
            prefetch_job += next.count;
        }

        job += block.count;
        curr ^= 1;
    }

    dma_queue_flush(dma_q);

    (void) nth;
}

static __attribute__((noinline)) void dsv4_hc_post_identity_rms_block_f32(
        const uint8_t * restrict xb,
        const uint8_t * restrict rb,
        size_t r_stride,
        uint8_t * restrict db,
        uint8_t * restrict nb,
        const uint8_t * restrict gb,
        uint32_t count,
        const float * p,
        HVX_Vector denom_v,
        HVX_Vector epsilon_v,
        bool has_gamma,
        uint32_t stream_rot) {
    // Pass 1: 4-stream interleaved residual update + sum-of-squares.
    // Loads xb[i] once across all 4 streams and keeps 4 independent QF32 accumulators.
    const HVX_Vector p0 = hvx_vec_splat_f32(p[0]);
    const HVX_Vector p1 = hvx_vec_splat_f32(p[1]);
    const HVX_Vector p2 = hvx_vec_splat_f32(p[2]);
    const HVX_Vector p3 = hvx_vec_splat_f32(p[3]);

    const HVX_Vector * restrict xv  = (const HVX_Vector *) xb;
    const HVX_Vector * restrict rv0 = (const HVX_Vector *) (rb + 0 * r_stride);
    const HVX_Vector * restrict rv1 = (const HVX_Vector *) (rb + 1 * r_stride);
    const HVX_Vector * restrict rv2 = (const HVX_Vector *) (rb + 2 * r_stride);
    const HVX_Vector * restrict rv3 = (const HVX_Vector *) (rb + 3 * r_stride);
    HVX_Vector * restrict       dv0 = (HVX_Vector *) (db + 0 * r_stride);
    HVX_Vector * restrict       dv1 = (HVX_Vector *) (db + 1 * r_stride);
    HVX_Vector * restrict       dv2 = (HVX_Vector *) (db + 2 * r_stride);
    HVX_Vector * restrict       dv3 = (HVX_Vector *) (db + 3 * r_stride);

    HVX_Vector sum0 = Q6_V_vzero();
    HVX_Vector sum1 = Q6_V_vzero();
    HVX_Vector sum2 = Q6_V_vzero();
    HVX_Vector sum3 = Q6_V_vzero();

    #pragma clang loop unroll(disable)
    for (uint32_t i = 0; i < count; ++i) {
        const HVX_Vector xi = xv[i];

        const HVX_Vector o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(xi, p0), rv0[i]));
        const HVX_Vector o1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(xi, p1), rv1[i]));
        const HVX_Vector o2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(xi, p2), rv2[i]));
        const HVX_Vector o3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(xi, p3), rv3[i]));

        dv0[i] = o0;
        dv1[i] = o1;
        dv2[i] = o2;
        dv3[i] = o3;

        sum0 = Q6_Vqf32_vadd_Vqf32Vqf32(sum0, Q6_Vqf32_vmpy_VsfVsf(o0, o0));
        sum1 = Q6_Vqf32_vadd_Vqf32Vqf32(sum1, Q6_Vqf32_vmpy_VsfVsf(o1, o1));
        sum2 = Q6_Vqf32_vadd_Vqf32Vqf32(sum2, Q6_Vqf32_vmpy_VsfVsf(o2, o2));
        sum3 = Q6_Vqf32_vadd_Vqf32Vqf32(sum3, Q6_Vqf32_vmpy_VsfVsf(o3, o3));
    }

    // Batched 4-stream reduction + single vectorized rsqrt across all 4 streams
    HVX_Vector_x4 sums_x4;
    sums_x4.v[0] = Q6_Vsf_equals_Vqf32(sum0);
    sums_x4.v[1] = Q6_Vsf_equals_Vqf32(sum1);
    sums_x4.v[2] = Q6_Vsf_equals_Vqf32(sum2);
    sums_x4.v[3] = Q6_Vsf_equals_Vqf32(sum3);

    const HVX_Vector sum4      = hvx_vec_reduce_sum_f32x4(sums_x4);
    const HVX_Vector mean4     = Q6_Vqf32_vmpy_VsfVsf(sum4, denom_v);
    const HVX_Vector mean_eps4 = Q6_Vqf32_vadd_Vqf32Vsf(mean4, epsilon_v);
    const HVX_Vector scale4    = hvx_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(mean_eps4));

    int32_t scales[4];
    scales[0] = Q6_R_vextract_VR(scale4, 0);
    scales[1] = Q6_R_vextract_VR(scale4, 4);
    scales[2] = Q6_R_vextract_VR(scale4, 8);
    scales[3] = Q6_R_vextract_VR(scale4, 12);

    // Pass 2: rotate stream order per thread to spread shared gamma_vtcm bank traffic
    if (has_gamma) {
        for (uint32_t s = 0; s < 4u; ++s) {
            const uint32_t id              = (s + stream_rot) & 3u;
            const HVX_Vector scale_v       = Q6_V_vsplat_R(scales[id]);
            const HVX_Vector * restrict dv = (const HVX_Vector *) (db + id * r_stride);
            const HVX_Vector * restrict gv = (const HVX_Vector *) (gb + id * r_stride);
            HVX_Vector * restrict       nv = (HVX_Vector *) (nb + id * r_stride);
            #pragma unroll(4)
            for (uint32_t i = 0; i < count; ++i) {
                const HVX_Vector v3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(dv[i], scale_v));
                nv[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v3, gv[i]));
            }
        }
    } else {
        for (uint32_t s = 0; s < 4u; ++s) {
            const uint32_t id              = (s + stream_rot) & 3u;
            const HVX_Vector scale_v       = Q6_V_vsplat_R(scales[id]);
            const HVX_Vector * restrict dv = (const HVX_Vector *) (db + id * r_stride);
            HVX_Vector * restrict       nv = (HVX_Vector *) (nb + id * r_stride);
            #pragma unroll(4)
            for (uint32_t i = 0; i < count; ++i) {
                nv[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(dv[i], scale_v));
            }
        }
    }
}

static inline void dsv4_hc_post_push_identity_rms_batch(
        dma_queue * dma_q,
        const struct dsv4_hc_post_context * dctx,
        uint32_t tok,
        uint32_t cnt,
        uint8_t * spad,
        uint32_t batch) {
    const struct htp_tensor * x        = dctx->octx->src[0];
    const struct htp_tensor * residual = dctx->octx->src[1];
    const uint32_t row_stride          = dctx->kparams->dma_row_stride;
    const uint32_t row_size            = dctx->kparams->n_chunks * VLEN;
    uint8_t *      x_spad              = spad + (size_t) (4u * batch) * row_stride;

    if (dctx->rms_contig_dma) {
        const size_t r_bytes = (size_t) cnt * 4u * row_size;
        dma_queue_push(dma_q, dma_make_data(spad, residual->data + (size_t) tok * residual->nb[2]),
                       r_bytes, r_bytes, r_bytes, 1u);
        if (dctx->x_vtcm != NULL) {
            dma_queue_push(dma_q, dma_make_data(x_spad, x->data), row_stride, row_size, 0u, 0u);
        } else {
            const size_t x_bytes = (size_t) cnt * row_size;
            dma_queue_push(dma_q, dma_make_data(x_spad, x->data + (size_t) tok * x->nb[1]),
                           x_bytes, x_bytes, x_bytes, 1u);
        }
    } else {
        dma_queue_push(dma_q, dma_make_data(spad, residual->data + (size_t) tok * residual->nb[2]),
                       row_stride, residual->nb[1], row_size, 4u);
        if (dctx->x_vtcm != NULL) {
            dma_queue_push(dma_q, dma_make_data(x_spad, x->data), row_stride, row_size, 0u, 0u);
        } else {
            dma_queue_push(dma_q, dma_make_data(x_spad, x->data + (size_t) tok * x->nb[1]),
                           row_stride, row_size, row_size, 1u);
        }
    }
}

static void dsv4_hc_post_thread_identity_rms_f32(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct dsv4_hc_post_context * dctx = (struct dsv4_hc_post_context *) data;
    struct htp_ops_context *      octx = dctx->octx;

    const struct htp_tensor * dst0 = octx->dsts[0];
    const struct htp_tensor * dst1 = octx->dsts[1];
    const uint64_t d0_data = dst0->data;
    const uint64_t d1_data = dst1->data;

    const uint32_t n_chunks    = dctx->kparams->n_chunks;
    const uint32_t row_size    = n_chunks * VLEN;
    const uint32_t row_stride  = dctx->kparams->dma_row_stride;
    const uint32_t batch       = dctx->rms_batch_tokens;
    const uint32_t slot_stride = dctx->rms_slot_stride;
    const bool     contig_dma  = dctx->rms_contig_dma;
    const bool     has_gamma   = (dctx->kparams->kernel_type == HTP_DSV4_HC_POST_KERNEL_IDENTITY_RMS_MUL);

    // Balanced token partition across nth threads (eliminates idle-thread tail imbalance)
    const uint32_t base      = dctx->total_jobs / nth;
    const uint32_t rem       = dctx->total_jobs - base * nth;
    const uint32_t tok_count = base + (ith < rem ? 1u : 0u);
    const uint32_t tok_start = dctx->token_start + base * ith + (ith < rem ? ith : rem);
    const uint32_t tok_end   = tok_start + tok_count;
    if (tok_start >= tok_end) {
        return;
    }

    // Hoist constant inverse(num_elems) and epsilon once per thread instead of per token
    const HVX_Vector denom_v   = hvx_vec_inverse_f32(hvx_vec_splat_f32((float) (n_chunks * VLEN_FP32)));
    const HVX_Vector epsilon_v = hvx_vec_splat_f32(dctx->kparams->rms_eps);

    uint8_t * spad[2] = {
        dctx->vtcm + (size_t) 2u * slot_stride * ith,
        dctx->vtcm + (size_t) 2u * slot_stride * ith + slot_stride,
    };

    const size_t x_off = (size_t) (4u * batch) * row_stride;
    const size_t d_off = (size_t) (5u * batch) * row_stride;
    const size_t n_off = (size_t) (9u * batch) * row_stride;

    dma_queue * dma_q = th->dma_q;
    uint32_t prefetch_tok = tok_start;
    for (uint32_t i = 0; i < 2u && prefetch_tok < tok_end; ++i) {
        const uint32_t cnt = hex_smin(batch, tok_end - prefetch_tok);
        // 2 dummy writebacks + 2 reads keep strict 4-pop FIFO order per block
        dma_queue_push(dma_q, dma_make_data(d0_data, spad[i] + d_off), dst0->nb[1], row_stride, 0u, 0u);
        dma_queue_push(dma_q, dma_make_data(d1_data, spad[i] + n_off), dst1->nb[1], row_stride, 0u, 0u);
        dsv4_hc_post_push_identity_rms_batch(dma_q, dctx, prefetch_tok, cnt, spad[i], batch);
        prefetch_tok += cnt;
    }

    struct htp_thread_trace * tr = th->trace;
    uint32_t curr = 0;
    for (uint32_t it = tok_start; it < tok_end; ) {
        const uint32_t cnt = hex_smin(batch, tok_end - it);

        dma_queue_pop(dma_q);
        dma_queue_pop(dma_q);
        dma_queue_pop(dma_q);
        dma_queue_pop(dma_q);

        uint8_t * x_base = spad[curr] + x_off;
        uint8_t * d_base = spad[curr] + d_off;
        uint8_t * n_base = spad[curr] + n_off;

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) it);
        for (uint32_t k = 0; k < cnt; ++k) {
            const uint32_t  tok_k = it + k;
            const float *   p     = (const float *) (dctx->post_vtcm + (size_t) (tok_k - dctx->post_tok0) * 16u);
            const uint8_t * xb    = dctx->x_vtcm ? (dctx->x_vtcm + (size_t) (tok_k - dctx->x_vtcm_tok0) * row_stride)
                                                 : (x_base + (size_t) k * row_stride);
            const uint8_t * rb    = spad[curr] + (size_t) k * 4u * row_stride;
            uint8_t *       db    = d_base     + (size_t) k * 4u * row_stride;
            uint8_t *       nb    = n_base     + (size_t) k * 4u * row_stride;

            dsv4_hc_post_identity_rms_block_f32(
                xb, rb, row_stride,
                db, nb, dctx->gamma_vtcm, n_chunks, p, denom_v, epsilon_v, has_gamma, ith);
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) it);

        if (contig_dma) {
            const size_t out_bytes = (size_t) cnt * 4u * row_size;
            dma_queue_push(dma_q, dma_make_data(d0_data + (size_t) it * dst0->nb[2], d_base),
                           out_bytes, out_bytes, out_bytes, 1u);
            dma_queue_push(dma_q, dma_make_data(d1_data + (size_t) it * dst1->nb[2], n_base),
                           out_bytes, out_bytes, out_bytes, 1u);
        } else {
            dma_queue_push(dma_q, dma_make_data(d0_data + (size_t) it * dst0->nb[2], d_base),
                           dst0->nb[1], row_stride, row_size, 4u);
            dma_queue_push(dma_q, dma_make_data(d1_data + (size_t) it * dst1->nb[2], n_base),
                           dst1->nb[1], row_stride, row_size, 4u);
        }

        if (prefetch_tok < tok_end) {
            const uint32_t next_cnt = hex_smin(batch, tok_end - prefetch_tok);
            dsv4_hc_post_push_identity_rms_batch(dma_q, dctx, prefetch_tok, next_cnt, spad[curr], batch);
            prefetch_tok += next_cnt;
        }

        it += cnt;
        curr ^= 1u;
    }

    dma_queue_flush(dma_q);
}

// Stream-sharded multi-token fused IDENTITY_RMS(_MUL) chunk kernel (cnt in 1..3 tokens of stream s).
// Updates r_buf in-place into dst0 (d_buf == r_buf), computes batched RMSNorm across all cnt tokens
// with a single rsqrt, and reuses thread-private gamma[s] once per cnt tokens (zero VTCM bank contention).
static __attribute__((noinline)) void dsv4_hc_post_stream_rms_chunk_f32(
        const uint8_t * restrict x_base,
        uint8_t * restrict rd_buf,
        uint8_t * restrict n_buf,
        const uint8_t * restrict g_buf,
        size_t r_stride,
        uint32_t count,
        uint32_t cnt,
        const float * post_vtcm,
        uint32_t tok0,
        uint32_t stream_id,
        HVX_Vector denom_v,
        HVX_Vector epsilon_v,
        bool has_gamma) {
    const HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector_x4 sums_x4;
    sums_x4.v[0] = v_zero;
    sums_x4.v[1] = v_zero;
    sums_x4.v[2] = v_zero;
    sums_x4.v[3] = v_zero;

    if (cnt == 3u) {
        const HVX_Vector p0 = hvx_vec_splat_f32(post_vtcm[(tok0 + 0u) * 4u + stream_id]);
        const HVX_Vector p1 = hvx_vec_splat_f32(post_vtcm[(tok0 + 1u) * 4u + stream_id]);
        const HVX_Vector p2 = hvx_vec_splat_f32(post_vtcm[(tok0 + 2u) * 4u + stream_id]);

        const HVX_Vector * restrict xv0 = (const HVX_Vector *) (x_base + 0u * r_stride);
        const HVX_Vector * restrict xv1 = (const HVX_Vector *) (x_base + 1u * r_stride);
        const HVX_Vector * restrict xv2 = (const HVX_Vector *) (x_base + 2u * r_stride);
        HVX_Vector * restrict       dv0 = (HVX_Vector *) (rd_buf + 0u * r_stride);
        HVX_Vector * restrict       dv1 = (HVX_Vector *) (rd_buf + 1u * r_stride);
        HVX_Vector * restrict       dv2 = (HVX_Vector *) (rd_buf + 2u * r_stride);

        HVX_Vector sum0 = v_zero, sum1 = v_zero, sum2 = v_zero;
        #pragma clang loop unroll(disable)
        for (uint32_t i = 0; i < count; ++i) {
            const HVX_Vector o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(xv0[i], p0), dv0[i]));
            const HVX_Vector o1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(xv1[i], p1), dv1[i]));
            const HVX_Vector o2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(xv2[i], p2), dv2[i]));
            dv0[i] = o0;
            dv1[i] = o1;
            dv2[i] = o2;
            sum0 = Q6_Vqf32_vadd_Vqf32Vqf32(sum0, Q6_Vqf32_vmpy_VsfVsf(o0, o0));
            sum1 = Q6_Vqf32_vadd_Vqf32Vqf32(sum1, Q6_Vqf32_vmpy_VsfVsf(o1, o1));
            sum2 = Q6_Vqf32_vadd_Vqf32Vqf32(sum2, Q6_Vqf32_vmpy_VsfVsf(o2, o2));
        }

        sums_x4.v[0] = Q6_Vsf_equals_Vqf32(sum0);
        sums_x4.v[1] = Q6_Vsf_equals_Vqf32(sum1);
        sums_x4.v[2] = Q6_Vsf_equals_Vqf32(sum2);

        const HVX_Vector sum4      = hvx_vec_reduce_sum_f32x4(sums_x4);
        const HVX_Vector mean4     = Q6_Vqf32_vmpy_VsfVsf(sum4, denom_v);
        const HVX_Vector mean_eps4 = Q6_Vqf32_vadd_Vqf32Vsf(mean4, epsilon_v);
        const HVX_Vector scale4    = hvx_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(mean_eps4));

        const HVX_Vector sc0 = Q6_V_vsplat_R(Q6_R_vextract_VR(scale4, 0));
        const HVX_Vector sc1 = Q6_V_vsplat_R(Q6_R_vextract_VR(scale4, 4));
        const HVX_Vector sc2 = Q6_V_vsplat_R(Q6_R_vextract_VR(scale4, 8));

        HVX_Vector * restrict nv0 = (HVX_Vector *) (n_buf + 0u * r_stride);
        HVX_Vector * restrict nv1 = (HVX_Vector *) (n_buf + 1u * r_stride);
        HVX_Vector * restrict nv2 = (HVX_Vector *) (n_buf + 2u * r_stride);

        if (has_gamma) {
            const HVX_Vector * restrict gv = (const HVX_Vector *) g_buf;
            #pragma unroll(2)
            for (uint32_t i = 0; i < count; ++i) {
                const HVX_Vector gi = Q6_Vqf32_vadd_VsfVsf(gv[i], v_zero);
                nv0[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(dv0[i], sc0), gi));
                nv1[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(dv1[i], sc1), gi));
                nv2[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(dv2[i], sc2), gi));
            }
        } else {
            #pragma unroll(2)
            for (uint32_t i = 0; i < count; ++i) {
                nv0[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(dv0[i], sc0));
                nv1[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(dv1[i], sc1));
                nv2[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(dv2[i], sc2));
            }
        }
    } else if (cnt == 2u) {
        const HVX_Vector p0 = hvx_vec_splat_f32(post_vtcm[(tok0 + 0u) * 4u + stream_id]);
        const HVX_Vector p1 = hvx_vec_splat_f32(post_vtcm[(tok0 + 1u) * 4u + stream_id]);

        const HVX_Vector * restrict xv0 = (const HVX_Vector *) (x_base + 0u * r_stride);
        const HVX_Vector * restrict xv1 = (const HVX_Vector *) (x_base + 1u * r_stride);
        HVX_Vector * restrict       dv0 = (HVX_Vector *) (rd_buf + 0u * r_stride);
        HVX_Vector * restrict       dv1 = (HVX_Vector *) (rd_buf + 1u * r_stride);

        HVX_Vector sum0 = v_zero, sum1 = v_zero;
        #pragma unroll(2)
        for (uint32_t i = 0; i < count; ++i) {
            const HVX_Vector o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(xv0[i], p0), dv0[i]));
            const HVX_Vector o1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(xv1[i], p1), dv1[i]));
            dv0[i] = o0;
            dv1[i] = o1;
            sum0 = Q6_Vqf32_vadd_Vqf32Vqf32(sum0, Q6_Vqf32_vmpy_VsfVsf(o0, o0));
            sum1 = Q6_Vqf32_vadd_Vqf32Vqf32(sum1, Q6_Vqf32_vmpy_VsfVsf(o1, o1));
        }

        sums_x4.v[0] = Q6_Vsf_equals_Vqf32(sum0);
        sums_x4.v[1] = Q6_Vsf_equals_Vqf32(sum1);

        const HVX_Vector sum4      = hvx_vec_reduce_sum_f32x4(sums_x4);
        const HVX_Vector mean4     = Q6_Vqf32_vmpy_VsfVsf(sum4, denom_v);
        const HVX_Vector mean_eps4 = Q6_Vqf32_vadd_Vqf32Vsf(mean4, epsilon_v);
        const HVX_Vector scale4    = hvx_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(mean_eps4));

        const HVX_Vector sc0 = Q6_V_vsplat_R(Q6_R_vextract_VR(scale4, 0));
        const HVX_Vector sc1 = Q6_V_vsplat_R(Q6_R_vextract_VR(scale4, 4));

        HVX_Vector * restrict nv0 = (HVX_Vector *) (n_buf + 0u * r_stride);
        HVX_Vector * restrict nv1 = (HVX_Vector *) (n_buf + 1u * r_stride);

        if (has_gamma) {
            const HVX_Vector * restrict gv = (const HVX_Vector *) g_buf;
            #pragma unroll(2)
            for (uint32_t i = 0; i < count; ++i) {
                const HVX_Vector gi = Q6_Vqf32_vadd_VsfVsf(gv[i], v_zero);
                nv0[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(dv0[i], sc0), gi));
                nv1[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(dv1[i], sc1), gi));
            }
        } else {
            #pragma unroll(2)
            for (uint32_t i = 0; i < count; ++i) {
                nv0[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(dv0[i], sc0));
                nv1[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(dv1[i], sc1));
            }
        }
    } else {
        // cnt == 1 (e.g. single-token decode across 4 HVX streams, or remainder token)
        const HVX_Vector p0 = hvx_vec_splat_f32(post_vtcm[tok0 * 4u + stream_id]);
        const HVX_Vector * restrict xv0 = (const HVX_Vector *) x_base;
        HVX_Vector * restrict       dv0 = (HVX_Vector *) rd_buf;
        HVX_Vector * restrict       nv0 = (HVX_Vector *) n_buf;

        HVX_Vector sum0 = v_zero, sum1 = v_zero;
        uint32_t i = 0;
        for (; i + 2u <= count; i += 2u) {
            const HVX_Vector o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(xv0[i + 0], p0), dv0[i + 0]));
            const HVX_Vector o1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(xv0[i + 1], p0), dv0[i + 1]));
            dv0[i + 0] = o0;
            dv0[i + 1] = o1;
            sum0 = Q6_Vqf32_vadd_Vqf32Vqf32(sum0, Q6_Vqf32_vmpy_VsfVsf(o0, o0));
            sum1 = Q6_Vqf32_vadd_Vqf32Vqf32(sum1, Q6_Vqf32_vmpy_VsfVsf(o1, o1));
        }
        for (; i < count; ++i) {
            const HVX_Vector o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(xv0[i], p0), dv0[i]));
            dv0[i] = o0;
            sum0 = Q6_Vqf32_vadd_Vqf32Vqf32(sum0, Q6_Vqf32_vmpy_VsfVsf(o0, o0));
        }

        sums_x4.v[0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(sum0, sum1));
        const HVX_Vector sum4      = hvx_vec_reduce_sum_f32x4(sums_x4);
        const HVX_Vector mean4     = Q6_Vqf32_vmpy_VsfVsf(sum4, denom_v);
        const HVX_Vector mean_eps4 = Q6_Vqf32_vadd_Vqf32Vsf(mean4, epsilon_v);
        const HVX_Vector scale4    = hvx_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(mean_eps4));
        const HVX_Vector sc0       = Q6_V_vsplat_R(Q6_R_vextract_VR(scale4, 0));

        if (has_gamma) {
            const HVX_Vector * restrict gv = (const HVX_Vector *) g_buf;
            #pragma unroll(4)
            for (uint32_t j = 0; j < count; ++j) {
                const HVX_Vector v3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(dv0[j], sc0));
                nv0[j] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v3, gv[j]));
            }
        } else {
            #pragma unroll(4)
            for (uint32_t j = 0; j < count; ++j) {
                nv0[j] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(dv0[j], sc0));
            }
        }
    }
}

static void dsv4_hc_post_thread_stream_rms_f32(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    const struct dsv4_hc_post_context * dctx = (const struct dsv4_hc_post_context *) data;
    const struct htp_ops_context *      octx = dctx->octx;

    const struct htp_tensor * residual = octx->src[1];
    const struct htp_tensor * dst0     = octx->dsts[0];
    const struct htp_tensor * dst1     = octx->dsts[1];

    const uint32_t n_chunks       = dctx->kparams->n_chunks;
    const uint32_t row_size       = n_chunks * VLEN;
    const uint32_t row_stride     = dctx->kparams->dma_row_stride;
    const uint32_t n_tokens       = dctx->stream_n_tokens;
    const uint32_t chunk_toks     = dctx->stream_chunk_toks;
    const uint32_t streams_per_th = dctx->stream_streams_per_th;
    const bool     has_gamma      = (dctx->kparams->kernel_type == HTP_DSV4_HC_POST_KERNEL_IDENTITY_RMS_MUL);

    const uint32_t s_start = ith * streams_per_th;
    if (s_start >= 4u) {
        return;
    }

    const uint32_t chunks_per_stream = (n_tokens + chunk_toks - 1u) / chunk_toks;
    const uint32_t total_jobs        = streams_per_th * chunks_per_stream;

    uint8_t * th_base = dctx->vtcm + (size_t) ith * dctx->stream_th_stride;
    uint8_t * g_base  = th_base;
    uint8_t * slot[2] = {
        th_base + dctx->stream_gamma_alloc,
        th_base + dctx->stream_gamma_alloc + dctx->stream_slot_bytes,
    };
    const size_t n_off = (size_t) chunk_toks * row_stride;

    const HVX_Vector denom_v   = hvx_vec_inverse_f32(hvx_vec_splat_f32((float) (n_chunks * VLEN_FP32)));
    const HVX_Vector epsilon_v = hvx_vec_splat_f32(dctx->kparams->rms_eps);
    const float *    post_vtcm = (const float *) dctx->post_vtcm;

    dma_queue * dma_q = th->dma_q;
    struct htp_thread_trace * tr = th->trace;

    // Helper macro to push a 2D read of residual[tok..tok+cnt-1, s] into slot_ptr
    #define PUSH_STREAM_READ(job_idx, slot_ptr)                                                     \
        do {                                                                                        \
            const uint32_t _si  = (job_idx) / chunks_per_stream;                                    \
            const uint32_t _ci  = (job_idx) - _si * chunks_per_stream;                              \
            const uint32_t _s   = s_start + _si;                                                    \
            const uint32_t _tok = _ci * chunk_toks;                                                 \
            const uint32_t _cnt = hex_smin(chunk_toks, n_tokens - _tok);                            \
            const uint64_t _src = residual->data + (size_t) _tok * residual->nb[2] +                \
                                  (size_t) _s * residual->nb[1];                                    \
            dma_queue_push(dma_q, dma_make_data((slot_ptr), _src),                                  \
                           row_stride, residual->nb[2], row_size, _cnt);                            \
        } while (0)

    // 1. Pipeline thread-private gamma[s] DMA alongside initial residual chunk DMAs (zero main-thread gamma stall)
    if (has_gamma) {
        const struct htp_tensor * gamma = octx->src[3];
        dma_queue_push(dma_q, dma_make_data(g_base, gamma->data + (size_t) s_start * gamma->nb[1]),
                       row_stride, gamma->nb[1], row_size, streams_per_th);
    }

    PUSH_STREAM_READ(0u, slot[0]);
    if (total_jobs > 1u) {
        PUSH_STREAM_READ(1u, slot[1]);
    }
    if (has_gamma) {
        dma_queue_pop(dma_q); // gamma ready before first compute
    }

    // 2. Zero-dummy-DMA double-buffered stream loop:
    //    Invariant before job j >= 1: queue holds [R_j, W_{j-1}_d0, W_{j-1}_d1].
    for (uint32_t j = 0; j < total_jobs; ++j) {
        const uint32_t curr = j & 1u;
        const uint32_t si   = j / chunks_per_stream;
        const uint32_t ci   = j - si * chunks_per_stream;
        const uint32_t s    = s_start + si;
        const uint32_t tok  = ci * chunk_toks;
        const uint32_t cnt  = hex_smin(chunk_toks, n_tokens - tok);

        dma_queue_pop(dma_q); // R_j

        uint8_t * rd_buf = slot[curr];
        uint8_t * n_buf  = slot[curr] + n_off;
        const uint8_t * x_base = dctx->x_vtcm + (size_t) tok * row_stride;
        const uint8_t * g_buf  = has_gamma ? (g_base + (size_t) si * row_stride) : NULL;

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) (s * 64u + tok));
        dsv4_hc_post_stream_rms_chunk_f32(
            x_base, rd_buf, n_buf, g_buf, row_stride, n_chunks, cnt,
            post_vtcm, tok, s, denom_v, epsilon_v, has_gamma);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) (s * 64u + tok));

        if (j >= 1u && j + 1u < total_jobs) {
            // Drain previous slot's writebacks so slot[curr ^ 1] is free for R_{j+1}
            dma_queue_pop(dma_q); // W_{j-1}_d0
            dma_queue_pop(dma_q); // W_{j-1}_d1
            PUSH_STREAM_READ(j + 1u, slot[curr ^ 1u]);
        }

        const uint64_t d0_addr = dst0->data + (size_t) tok * dst0->nb[2] + (size_t) s * dst0->nb[1];
        const uint64_t d1_addr = dst1->data + (size_t) tok * dst1->nb[2] + (size_t) s * dst1->nb[1];
        dma_queue_push(dma_q, dma_make_data(d0_addr, rd_buf), dst0->nb[2], row_stride, row_size, cnt);
        dma_queue_push(dma_q, dma_make_data(d1_addr, n_buf),  dst1->nb[2], row_stride, row_size, cnt);
    }

    dma_queue_flush(dma_q);
    #undef PUSH_STREAM_READ
}

static inline void dsv4_hc_post_choose_rms_batch(
        struct dsv4_hc_post_context * dctx,
        uint32_t phase_tokens,
        uint32_t n_hvx,
        size_t avail_vtcm) {
    const uint32_t buf_size = dctx->kparams->dma_buffer_size;
    uint32_t batch = 1u;
    if (dctx->rms_contig_dma && n_hvx > 0u) {
        const uint32_t tok_per_hvx = phase_tokens / n_hvx;
        if (tok_per_hvx >= 16u && (uint64_t) 8u * buf_size * n_hvx <= (uint64_t) avail_vtcm) {
            batch = 4u;
        } else if (tok_per_hvx >= 6u && (uint64_t) 4u * buf_size * n_hvx <= (uint64_t) avail_vtcm) {
            batch = 2u;
        }
    }
    const uint32_t slot_bytes = batch * buf_size;
    uint32_t slot_stride = slot_bytes;
    if ((uint64_t) 2u * (slot_bytes + VLEN) * n_hvx <= (uint64_t) avail_vtcm) {
        slot_stride = slot_bytes + VLEN;
    }
    dctx->rms_batch_tokens = batch;
    dctx->rms_slot_stride  = slot_stride;
}

int op_dsv4_hc_post(struct htp_ops_context * octx) {
    const struct htp_tensor * x        = octx->src[0];
    const struct htp_tensor * residual = octx->src[1];
    const struct htp_tensor * dst      = octx->dst;

    const struct htp_dsv4_hc_post_kernel_params * kparams =
        (const struct htp_dsv4_hc_post_kernel_params *) octx->kernel_params;

    const uint32_t n_hvx = kparams->n_hvx;
    if (!htp_ops_context_set_n_hvx_div(octx, n_hvx, kparams->div_n_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    uint32_t token_start     = 0;
    uint32_t n_tokens        = x->ne[1];
    uint32_t total_jobs      = kparams->total_jobs;
    uint32_t jobs_per_hvx    = kparams->jobs_per_hvx;
    if (octx->ctx->mdev.count > 1) {
        const bool can_split = htp_tensor_mdev_data_aligned(dst) && ((dst->nb[2] & (HTP_TENSOR_MDEV_LINE_SIZE - 1)) == 0);
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(n_tokens, can_split ? 1 : 0, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        token_start     = range.start;
        n_tokens        = range.count;
        total_jobs      = n_tokens * kparams->n_chunks;
        jobs_per_hvx    = fastdiv(total_jobs + n_hvx - 1, &kparams->div_n_hvx);
    }

    if (n_tokens == 0) {
        return HTP_STATUS_OK;
    }

    const bool is_rms_fused     = (kparams->kernel_type == HTP_DSV4_HC_POST_KERNEL_IDENTITY_RMS ||
                                   kparams->kernel_type == HTP_DSV4_HC_POST_KERNEL_IDENTITY_RMS_MUL);
    const bool has_post_sigmoid = (kparams->post_sigmoid != 0);
    const bool load_gamma       = (kparams->kernel_type == HTP_DSV4_HC_POST_KERNEL_IDENTITY_RMS_MUL);

    // Fast stream-sharded path for single-device small-n_tokens fused IDENTITY_RMS(_MUL):
    // - Uses all 4 HVX cores evenly (1 stream/thread) for every n_tokens (1, 2, ..., 16).
    // - Preloads x[0..n_tokens-1] once on dma0 (overlaps post_sigmoid, eliminates multi-phase overlaps_x barriers).
    // - Each worker DMAs only its own 1/4 slice of gamma (eliminates main-thread gamma stall & VTCM bank contention).
    if (is_rms_fused && octx->ctx->mdev.count <= 1u && n_tokens >= 1u && n_tokens <= 16u && octx->ctx->n_hvx >= 2u) {
        if (!octx->dsts[1] || (load_gamma && !octx->src[3])) {
            return HTP_STATUS_INVAL_PARAMS;
        }
        const struct htp_tensor * dst0 = octx->dsts[0];
        const struct htp_tensor * dst1 = octx->dsts[1];
        const uint32_t row_size   = kparams->n_chunks * VLEN;
        const uint32_t row_stride = kparams->dma_row_stride;

        if (residual->nb[2]     <= DMA_MAX_2D_STRIDE &&
            dst0->nb[2]         <= DMA_MAX_2D_STRIDE &&
            dst1->nb[2]         <= DMA_MAX_2D_STRIDE &&
            x->nb[1]            <= DMA_MAX_2D_STRIDE &&
            octx->src[2]->nb[1] <= DMA_MAX_2D_STRIDE &&
            row_stride          <= DMA_MAX_2D_STRIDE &&
            (!load_gamma || octx->src[3]->nb[1] <= DMA_MAX_2D_STRIDE)) {
            const uint32_t stream_nth     = (octx->ctx->n_hvx >= 4u) ? 4u : 2u;
            const uint32_t streams_per_th = 4u / stream_nth;
            const size_t   post_alloc     = ((size_t) n_tokens * 16u + 127u) & ~(size_t) 127u;
            const size_t   x_alloc        = (size_t) n_tokens * row_stride;
            const size_t   gamma_alloc    = load_gamma ? (size_t) streams_per_th * row_stride : 0u;

            uint32_t chunk_toks = (n_tokens <= 3u) ? n_tokens : ((n_tokens == 4u) ? 2u : 3u);
            uint32_t n_slots    = (n_tokens <= 3u && streams_per_th == 1u) ? 1u : 2u;
            size_t   slot_bytes = (size_t) 2u * chunk_toks * row_stride;
            size_t   th_stride  = gamma_alloc + (size_t) n_slots * slot_bytes;
            size_t   total_need = post_alloc + x_alloc + (size_t) stream_nth * th_stride;

            if (total_need > octx->ctx->vtcm_size && chunk_toks > 1u) {
                chunk_toks = 1u;
                n_slots    = (n_tokens == 1u && streams_per_th == 1u) ? 1u : 2u;
                slot_bytes = (size_t) 2u * row_stride;
                th_stride  = gamma_alloc + (size_t) n_slots * slot_bytes;
                total_need = post_alloc + x_alloc + (size_t) stream_nth * th_stride;
            }

            if (total_need <= octx->ctx->vtcm_size) {
                // Stagger per-thread VTCM regions by 128B when spare VTCM allows to reduce bank conflicts
                if (total_need + (size_t) stream_nth * VLEN <= octx->ctx->vtcm_size) {
                    th_stride += VLEN;
                }

                uint8_t * vtcm_base = (uint8_t *) octx->ctx->vtcm_base;
                uint8_t * post_vtcm = vtcm_base;
                uint8_t * x_vtcm    = vtcm_base + post_alloc;
                uint8_t * work_vtcm = x_vtcm + x_alloc;

                dma_queue * dma0 = octx->ctx->dma[0];
                const struct htp_tensor * post = octx->src[2];
                const uint32_t post_bytes = n_tokens * 16u;
                if (post->nb[1] == 16u) {
                    dma_queue_push(dma0, dma_make_data(post_vtcm, post->data), post_bytes, post_bytes, post_bytes, 1u);
                } else {
                    dma_queue_push(dma0, dma_make_data(post_vtcm, post->data), 16u, post->nb[1], 16u, n_tokens);
                }
                if (x->nb[1] == row_size && row_stride == row_size) {
                    const size_t x_bytes = (size_t) n_tokens * row_size;
                    dma_queue_push(dma0, dma_make_data(x_vtcm, x->data), x_bytes, x_bytes, x_bytes, 1u);
                } else {
                    dma_queue_push(dma0, dma_make_data(x_vtcm, x->data), row_stride, x->nb[1], row_size, n_tokens);
                }

                // Pop post first so post_sigmoid overlaps with x[0..n_tokens-1] DMA
                dma_queue_pop(dma0);
                if (has_post_sigmoid) {
                    dsv4_hc_post_apply_sigmoid_f32(post_vtcm, n_tokens * 4u, kparams->post_pre_scale, kparams->post_post_scale);
                }
                dma_queue_pop(dma0); // x_vtcm ready (also guarantees overlaps_x safety in 1 pass)

                struct dsv4_hc_post_context dctx = {
                    .octx                  = octx,
                    .kparams               = kparams,
                    .token_start           = 0u,
                    .post_tok0             = 0u,
                    .total_jobs            = n_tokens,
                    .jobs_per_hvx          = 0u,
                    .vtcm                  = work_vtcm,
                    .gamma_vtcm            = NULL,
                    .post_vtcm             = post_vtcm,
                    .x_vtcm                = x_vtcm,
                    .x_vtcm_tok0           = 0u,
                    .rms_batch_tokens      = chunk_toks,
                    .rms_slot_stride       = 0u,
                    .rms_contig_dma        = false,
                    .stream_n_tokens       = n_tokens,
                    .stream_chunk_toks     = chunk_toks,
                    .stream_streams_per_th = streams_per_th,
                    .stream_th_stride      = th_stride,
                    .stream_gamma_alloc    = gamma_alloc,
                    .stream_slot_bytes     = slot_bytes,
                };

                work_queue_run(octx->ctx->hvx_queue, dsv4_hc_post_thread_stream_rms_f32, &dctx, stream_nth);
                return HTP_STATUS_OK;
            }
        }
    }

    const bool preload_post     = is_rms_fused || has_post_sigmoid;
    uint8_t * vtcm_work  = (uint8_t *) octx->ctx->vtcm_base;
    uint8_t * gamma_vtcm = NULL;
    uint8_t * post_vtcm  = NULL;
    if (preload_post) {
        if (is_rms_fused && !octx->dsts[1]) {
            return HTP_STATUS_INVAL_PARAMS;
        }
        if (load_gamma && !octx->src[3]) {
            return HTP_STATUS_INVAL_PARAMS;
        }
        if (kparams->vtcm_size > octx->ctx->vtcm_size) {
            return HTP_STATUS_VTCM_TOO_SMALL;
        }
        dma_queue * dma0 = octx->ctx->dma[0];
        const struct htp_tensor * post = octx->src[2];
        const uint32_t post_bytes = n_tokens * 16u;
        post_vtcm = vtcm_work;
        vtcm_work += (post_bytes + 127u) & ~127u;
        if (post->nb[1] == 16u) {
            dma_queue_push(dma0, dma_make_data(post_vtcm, post->data + (size_t) token_start * 16u),
                           post_bytes, post_bytes, post_bytes, 1u);
        } else {
            dma_queue_push(dma0, dma_make_data(post_vtcm, post->data + (size_t) token_start * post->nb[1]),
                           16u, post->nb[1], 16u, n_tokens);
        }
        if (load_gamma) {
            const struct htp_tensor * gamma = octx->src[3];
            const uint32_t row_stride = kparams->dma_row_stride;
            const uint32_t row_size   = kparams->n_chunks * VLEN;
            gamma_vtcm = vtcm_work;
            vtcm_work += 4 * row_stride;
            dma_queue_push(dma0, dma_make_data(gamma_vtcm, gamma->data),
                           row_stride, gamma->nb[1], row_size, 4);
        }
        // Pop post first so post_sigmoid overlaps with gamma DMA
        dma_queue_pop(dma0);
        if (has_post_sigmoid) {
            dsv4_hc_post_apply_sigmoid_f32(post_vtcm, n_tokens * 4u, kparams->post_pre_scale, kparams->post_post_scale);
        }
        if (load_gamma) {
            dma_queue_flush(dma0);
        }
    }

    struct dsv4_hc_post_context dctx = {
        .octx             = octx,
        .kparams          = kparams,
        .token_start      = token_start,
        .post_tok0        = token_start,
        .total_jobs       = total_jobs,
        .jobs_per_hvx     = jobs_per_hvx,
        .vtcm             = vtcm_work,
        .gamma_vtcm       = gamma_vtcm,
        .post_vtcm        = post_vtcm,
        .x_vtcm           = NULL,
        .x_vtcm_tok0      = 0,
        .rms_batch_tokens = 1u,
        .rms_slot_stride  = kparams->dma_buffer_size,
        .rms_contig_dma   = false,
    };

    work_queue_func_t worker = NULL;
    switch (kparams->kernel_type) {
        case HTP_DSV4_HC_POST_KERNEL_IDENTITY:         worker = dsv4_hc_post_thread_identity_f32;     break;
        case HTP_DSV4_HC_POST_KERNEL_COMB:             worker = dsv4_hc_post_thread_comb_f32;         break;
        case HTP_DSV4_HC_POST_KERNEL_IDENTITY_RMS:
        case HTP_DSV4_HC_POST_KERNEL_IDENTITY_RMS_MUL: worker = dsv4_hc_post_thread_identity_rms_f32; break;
        default: return HTP_STATUS_INVAL_PARAMS;
    }

    if (is_rms_fused) {
        const struct htp_tensor * dst0 = octx->dsts[0];
        const struct htp_tensor * dst1 = octx->dsts[1];
        const uint32_t row_size   = kparams->n_chunks * VLEN;
        const uint32_t row_stride = kparams->dma_row_stride;
        dctx.rms_contig_dma =
            (row_stride == row_size) &&
            (residual->nb[1] == row_size) && (residual->nb[2] == 4u * row_size) &&
            (x->nb[1] == row_size) &&
            (dst0->nb[1] == row_size) && (dst0->nb[2] == 4u * row_size) &&
            (dst1->nb[1] == row_size) && (dst1->nb[2] == 4u * row_size);

        const size_t vtcm_used  = (size_t) (vtcm_work - (uint8_t *) octx->ctx->vtcm_base);
        const size_t avail_vtcm = (octx->ctx->vtcm_size > vtcm_used) ? (octx->ctx->vtcm_size - vtcm_used) : 0u;

        const uint64_t x0  = (uint64_t) x->data;
        const uint64_t x1  = x0 + (uint64_t) n_tokens * x->nb[1];
        const uint64_t d10 = (uint64_t) dst1->data;
        const uint64_t d11 = d10 + (uint64_t) n_tokens * dst1->nb[2];
        const bool overlaps_x = (d10 < x1) && (x0 < d11);
        if (overlaps_x) {
            if (octx->ctx->mdev.count > 1) {
                return HTP_STATUS_NO_SUPPORT;
            }
            const uint64_t d1_tok_b   = dst1->nb[2];
            const uint64_t ov0        = x0 > d10 ? (x0 - d10) : 0;
            const uint64_t ov1        = x1 < d11 ? (x1 - d10) : (uint64_t) n_tokens * d1_tok_b;
            const uint32_t t_ov_start = (uint32_t) (ov0 / d1_tok_b);
            const uint32_t t_ov_end   = hex_smin(n_tokens, (uint32_t) ((ov1 + d1_tok_b - 1u) / d1_tok_b));
            const uint32_t n_ov       = (t_ov_end > t_ov_start) ? (t_ov_end - t_ov_start) : 0;

            // Phase 1: run non-overlapping prefix and suffix tokens (dst1 writes never touch x)
            if (t_ov_start > 0) {
                dctx.token_start  = 0;
                dctx.total_jobs   = t_ov_start;
                dctx.jobs_per_hvx = (t_ov_start + n_hvx - 1u) / n_hvx;
                dsv4_hc_post_choose_rms_batch(&dctx, t_ov_start, n_hvx, avail_vtcm);
                work_queue_run(octx->ctx->hvx_queue, worker, &dctx, n_hvx);
            }
            if (t_ov_end < n_tokens) {
                const uint32_t tail_n = n_tokens - t_ov_end;
                dctx.token_start  = t_ov_end;
                dctx.total_jobs   = tail_n;
                dctx.jobs_per_hvx = (tail_n + n_hvx - 1u) / n_hvx;
                dsv4_hc_post_choose_rms_batch(&dctx, tail_n, n_hvx, avail_vtcm);
                work_queue_run(octx->ctx->hvx_queue, worker, &dctx, n_hvx);
            }

            // Phase 2: copy remaining x[t_ov_start..t_ov_end) into free VTCM, then run overlapping tokens
            if (n_ov > 0) {
                const size_t x_need = (size_t) n_ov * row_stride;
                if (x_need > avail_vtcm || (uint64_t) 2u * kparams->dma_buffer_size * n_hvx + x_need > avail_vtcm) {
                    return HTP_STATUS_VTCM_TOO_SMALL;
                }
                dsv4_hc_post_choose_rms_batch(&dctx, n_ov, n_hvx, avail_vtcm - x_need);
                uint8_t * x_vtcm = vtcm_work + (size_t) 2u * dctx.rms_slot_stride * n_hvx;
                dma_queue * dma0 = octx->ctx->dma[0];
                dma_queue_push(dma0, dma_make_data(x_vtcm, x->data + (size_t) t_ov_start * x->nb[1]),
                               row_stride, x->nb[1], row_size, n_ov);
                dma_queue_flush(dma0);

                dctx.token_start  = t_ov_start;
                dctx.total_jobs   = n_ov;
                dctx.jobs_per_hvx = (n_ov + n_hvx - 1u) / n_hvx;
                dctx.x_vtcm       = x_vtcm;
                dctx.x_vtcm_tok0  = t_ov_start;
                work_queue_run(octx->ctx->hvx_queue, worker, &dctx, n_hvx);
            }
            return HTP_STATUS_OK;
        }

        dsv4_hc_post_choose_rms_batch(&dctx, n_tokens, n_hvx, avail_vtcm);
    }

    FARF(HIGH, "dsv4-hc-post: (%ux%u) (%ux%ux%u) -> (%ux%ux%u) : ktype %u tokens %u:%u nhvx %u batch %u\n",
         x->ne[0], x->ne[1], residual->ne[0], residual->ne[1], residual->ne[2],
         dst->ne[0], dst->ne[1], dst->ne[2], kparams->kernel_type,
         token_start, token_start + n_tokens, n_hvx, dctx.rms_batch_tokens);

    work_queue_run(octx->ctx->hvx_queue, worker, &dctx, n_hvx);
    return HTP_STATUS_OK;
}
