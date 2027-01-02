#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-but-set-variable"

#include <HAP_farf.h>
#include <HAP_perf.h>

#include <math.h>
#include <string.h>

#include "dma-queue.h"
#include "work-queue.h"
#include "hvx-utils.h"
#include "hex-utils.h"
#include "hvx-copy.h"
#include "hvx-quant.h"
#include "hvx-turboquant.h"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"

#include "hex-common.h"
#include "htp-ctx.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "htp/set-rows-ops.h"

#define set_rows_preamble                      \
    const uint32_t ne00 = octx->src[0]->ne[0]; \
    const uint32_t ne01 = octx->src[0]->ne[1]; \
    const uint32_t ne02 = octx->src[0]->ne[2]; \
    const uint32_t ne03 = octx->src[0]->ne[3]; \
                                               \
    const uint32_t ne10 = octx->src[1]->ne[0]; \
    const uint32_t ne11 = octx->src[1]->ne[1]; \
    const uint32_t ne12 = octx->src[1]->ne[2]; \
    const uint32_t ne13 = octx->src[1]->ne[3]; \
                                               \
    const uint32_t nb01 = octx->src[0]->nb[1]; \
    const uint32_t nb02 = octx->src[0]->nb[2]; \
    const uint32_t nb03 = octx->src[0]->nb[3]; \
                                               \
    const uint32_t nb10 = octx->src[1]->nb[0]; \
    const uint32_t nb11 = octx->src[1]->nb[1]; \
    const uint32_t nb12 = octx->src[1]->nb[2]; \
                                               \
    const uint32_t nb1 = octx->dst->nb[1];     \
    const uint32_t nb2 = octx->dst->nb[2];     \
    const uint32_t nb3 = octx->dst->nb[3];     \
                                               \
    const uint32_t ne0 = octx->dst->ne[0];     \
    const uint32_t ne1 = octx->dst->ne[1];     \
    const uint32_t ne2 = octx->dst->ne[2];     \
    const uint32_t ne3 = octx->dst->ne[3];     \
                                               \
    const uint32_t nr  = ne01;

struct set_rows_context {
    struct htp_ops_context * octx;
    const struct htp_set_rows_kernel_params * kparams;
    struct htp_set_rows_vtcm_layout vtcm_layout;
    uint8_t * vtcm_base;
    uint32_t task_start;
    uint32_t tasks;
    uint32_t tasks_per_hvx;
};

#define SET_ROWS_THREAD_DMA_FN(TYPE_NAME, IDX_TYPE, COMPUTE_EXPR)                                                \
static void set_rows_thread_dma_##TYPE_NAME##_##IDX_TYPE(const htp_thread_t * th, unsigned int nth,              \
                                                         unsigned int ith, void *data) {                         \
    struct set_rows_context * srctx = (struct set_rows_context *)data;                                           \
    struct htp_ops_context * octx = srctx->octx;                                                                 \
    const struct htp_set_rows_kernel_params * kparams = srctx->kparams;                                          \
    set_rows_preamble;                                                                                           \
    struct htp_thread_trace * tr = th->trace;                                                                    \
    const uint32_t dr  = srctx->tasks_per_hvx;                                                                   \
    const uint32_t ir0 = srctx->task_start + dr * ith;                                                           \
    if (ir0 >= srctx->task_start + srctx->tasks) {                                                               \
        return;                                                                                                  \
    }                                                                                                            \
    const uint32_t ir1 = MIN(ir0 + dr, srctx->task_start + srctx->tasks);                                        \
    dma_queue * dma_q = th->dma_q;                                                                               \
    const struct htp_set_rows_vtcm_layout * vtcm_layout = &srctx->vtcm_layout;                                   \
    uint8_t * vtcm_src0 = VTCM_LAYOUT_PTR(uint8_t, srctx->vtcm_base, vtcm_layout->off_src0) +                    \
                          ith * vtcm_layout->src0_bytes_per_hvx;                                                 \
    uint8_t * vtcm_dst  = VTCM_LAYOUT_PTR(uint8_t, srctx->vtcm_base, vtcm_layout->off_dst) +                     \
                          ith * vtcm_layout->dst_bytes_per_hvx;                                                  \
    const uint32_t src0_row_size = ne00 * sizeof(float);                                                         \
    const uint32_t dst_row_size  = htp_tensor_get_row_size(octx->dst->type, ne00);                               \
    const uint32_t nrows_per_hvx = ir1 - ir0;                                                                    \
    const uint32_t total_steps = ne03 * ne02 * nrows_per_hvx;                                                    \
    uint32_t pi_step = 0;                                                                                        \
    uint32_t pi02 = 0;                                                                                           \
    uint32_t pi03 = 0;                                                                                           \
    for (uint32_t step = 0, spad_idx = 0; step < total_steps && spad_idx < 2; ++step, spad_idx++) {              \
        uint32_t i = ir0 + pi_step;                                                                              \
        const dma_addr_t src0_data = octx->src[0]->data + i*nb01 + pi02*nb02 + pi03*nb03;                        \
        dma_queue_push(dma_q,                                                                                    \
                       dma_make_data(octx->dst->data,                                                            \
                                     vtcm_dst + spad_idx * vtcm_layout->dst_spad_half_size),                     \
                       dst_row_size, vtcm_layout->dst_spad_half_size, dst_row_size, 0);                          \
        dma_queue_push(dma_q,                                                                                    \
                       dma_make_data(vtcm_src0 + spad_idx * vtcm_layout->src0_spad_half_size,                    \
                                     src0_data),                                                                 \
                       vtcm_layout->src0_spad_half_size, src0_row_size, src0_row_size, 1);                       \
        pi_step++;                                                                                               \
        if (pi_step == nrows_per_hvx) {                                                                          \
            pi_step = 0;                                                                                         \
            pi02++;                                                                                              \
            if (pi02 == ne02) {                                                                                  \
                pi02 = 0;                                                                                        \
                pi03++;                                                                                          \
            }                                                                                                    \
        }                                                                                                        \
    }                                                                                                            \
    uint32_t ci_step = 0;                                                                                        \
    uint32_t ci02 = 0;                                                                                           \
    uint32_t ci03 = 0;                                                                                           \
    uint32_t ci11_base = 0;                                                                                      \
    uint32_t ci12_base = 0;                                                                                      \
    for (uint32_t step = 0; step < total_steps; ++step) {                                                        \
        void * dst_spad = (void *) dma_queue_pop(dma_q).src;                                                     \
        void * src_spad = (void *) dma_queue_pop(dma_q).dst;                                                     \
        uint32_t i = ir0 + ci_step;                                                                              \
        const uintptr_t src1_addr = octx->src[1]->data + i*nb10 + ci11_base*nb11 + ci12_base*nb12;               \
        const IDX_TYPE i1 = *(const IDX_TYPE *)src1_addr;                                                        \
        const bool valid_i1 = ((uint64_t)i1 < (uint64_t)ne1);                                                    \
        const uint32_t target_i1 = (uint32_t)i1;                                                                 \
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, step);                                                 \
        if (valid_i1) {                                                                                          \
            COMPUTE_EXPR;                                                                                        \
        }                                                                                                        \
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, step);                                                  \
        if (valid_i1) {                                                                                          \
            const dma_addr_t dst_data = octx->dst->data + target_i1*nb1 + ci02*nb2 + ci03*nb3;                   \
            dma_queue_push(dma_q,                                                                                \
                           dma_make_data(dst_data, dst_spad),                                                    \
                           dst_row_size, vtcm_layout->dst_spad_half_size, dst_row_size, 1);                      \
        } else {                                                                                                 \
            dma_queue_push(dma_q,                                                                                \
                           dma_make_data(octx->dst->data, dst_spad),                                             \
                           dst_row_size, vtcm_layout->dst_spad_half_size, dst_row_size, 0);                      \
        }                                                                                                        \
        const uint32_t next_step = step + 2;                                                                     \
        if (next_step < total_steps) {                                                                           \
            uint32_t ni = ir0 + pi_step;                                                                         \
            const dma_addr_t psrc0_data = octx->src[0]->data + ni*nb01 + pi02*nb02 + pi03*nb03;                  \
            dma_queue_push(dma_q,                                                                                \
                           dma_make_data(src_spad, psrc0_data),                                                  \
                           vtcm_layout->src0_spad_half_size, src0_row_size, src0_row_size, 1);                   \
            pi_step++;                                                                                           \
            if (pi_step == nrows_per_hvx) {                                                                      \
                pi_step = 0;                                                                                     \
                pi02++;                                                                                          \
                if (pi02 == ne02) {                                                                              \
                    pi02 = 0;                                                                                    \
                    pi03++;                                                                                      \
                }                                                                                                \
            }                                                                                                    \
        }                                                                                                        \
        ci_step++;                                                                                               \
        if (ci_step == nrows_per_hvx) {                                                                          \
            ci_step = 0;                                                                                         \
            ci02++;                                                                                              \
            ci11_base++;                                                                                         \
            if (ci11_base == ne11) {                                                                             \
                ci11_base = 0;                                                                                   \
            }                                                                                                    \
            if (ci02 == ne02) {                                                                                  \
                ci02 = 0;                                                                                        \
                ci03++;                                                                                          \
                ci12_base++;                                                                                     \
                if (ci12_base == ne12) {                                                                         \
                    ci12_base = 0;                                                                               \
                }                                                                                                \
            }                                                                                                    \
        }                                                                                                        \
    }                                                                                                            \
    dma_queue_flush(dma_q);                                                                                      \
}

SET_ROWS_THREAD_DMA_FN(f32,  int32_t, { hvx_copy_f32_uu((uint8_t *)dst_spad, (const uint8_t *)src_spad, ne00); })
SET_ROWS_THREAD_DMA_FN(f32,  int64_t, { hvx_copy_f32_uu((uint8_t *)dst_spad, (const uint8_t *)src_spad, ne00); })

SET_ROWS_THREAD_DMA_FN(f16,  int32_t, { hvx_copy_f16_f32_uu((uint8_t *)dst_spad, (const uint8_t *)src_spad, ne00); })
SET_ROWS_THREAD_DMA_FN(f16,  int64_t, { hvx_copy_f16_f32_uu((uint8_t *)dst_spad, (const uint8_t *)src_spad, ne00); })

SET_ROWS_THREAD_DMA_FN(q8_0, int32_t, { hvx_quantize_row_q8_0_f32(dst_spad, (const float *)src_spad, ne00); })
SET_ROWS_THREAD_DMA_FN(q8_0, int64_t, { hvx_quantize_row_q8_0_f32(dst_spad, (const float *)src_spad, ne00); })

SET_ROWS_THREAD_DMA_FN(q4_0, int32_t, { hvx_quantize_row_q4_0_f32(dst_spad, (const float *)src_spad, ne00); })
SET_ROWS_THREAD_DMA_FN(q4_0, int64_t, { hvx_quantize_row_q4_0_f32(dst_spad, (const float *)src_spad, ne00); })

SET_ROWS_THREAD_DMA_FN(tq4_0, int32_t, { hvx_quantize_row_tq4_0_f32(dst_spad, (const float *)src_spad, ne00); })
SET_ROWS_THREAD_DMA_FN(tq4_0, int64_t, { hvx_quantize_row_tq4_0_f32(dst_spad, (const float *)src_spad, ne00); })

SET_ROWS_THREAD_DMA_FN(tq3_0, int32_t, { hvx_quantize_row_tq3_0_f32(dst_spad, (const float *)src_spad, ne00); })
SET_ROWS_THREAD_DMA_FN(tq3_0, int64_t, { hvx_quantize_row_tq3_0_f32(dst_spad, (const float *)src_spad, ne00); })

// Fast bulk VTCM-DMA path for scalar-element rows (ne00 == 1, e.g. sparse attention top-k masks).
// Replaces millions of 2B/4B DMA descriptors with 3 bulk 1D DMAs per ci02 row (works with DMA64).
// Uses 3 dst VTCM slots and 2 src0 VTCM slots so every writeback completes before its dst slot is reused.
struct set_rows_bulk_context {
    struct htp_ops_context * octx;
    uint8_t * vtcm_base;
    size_t    src0_slot_bytes;
    size_t    dst_slot_bytes;
    size_t    f16_tmp_bytes;
    size_t    hvx_stride_bytes;
};

#define SET_ROWS_THREAD_BULK_SCALAR_FN(TYPE_NAME, DST_CTYPE, IDX_TYPE, IS_F16)                                   \
static void set_rows_thread_bulk_scalar_##TYPE_NAME##_##IDX_TYPE(const htp_thread_t * th, unsigned int nth,      \
                                                                 unsigned int ith, void * data) {                \
    struct set_rows_bulk_context * bctx = (struct set_rows_bulk_context *) data;                                 \
    struct htp_ops_context       * octx = bctx->octx;                                                            \
    set_rows_preamble;                                                                                           \
    const uint32_t c_per_hvx = (ne02 + nth - 1) / nth;                                                           \
    const uint32_t c0 = c_per_hvx * ith;                                                                         \
    if (c0 >= ne02) {                                                                                            \
        return;                                                                                                  \
    }                                                                                                            \
    const uint32_t c1 = MIN(c0 + c_per_hvx, ne02);                                                               \
    const uint32_t nc = c1 - c0;                                                                                 \
    const uint32_t total_steps = ne03 * nc;                                                                      \
    dma_queue * dma_q = th->dma_q;                                                                               \
    uint8_t * hbase = bctx->vtcm_base + (size_t) ith * bctx->hvx_stride_bytes;                                   \
    uint8_t * v_dst[3] = {                                                                                       \
        hbase,                                                                                                   \
        hbase + bctx->dst_slot_bytes,                                                                            \
        hbase + 2 * bctx->dst_slot_bytes                                                                         \
    };                                                                                                           \
    uint8_t * v_src0[2] = {                                                                                      \
        hbase + 3 * bctx->dst_slot_bytes,                                                                        \
        hbase + 3 * bctx->dst_slot_bytes + bctx->src0_slot_bytes                                                 \
    };                                                                                                           \
    uint8_t * v_f16_tmp = hbase + 3 * bctx->dst_slot_bytes + 2 * bctx->src0_slot_bytes;                          \
    const uint32_t src0_slice_bytes = ne01 * (uint32_t) sizeof(float);                                           \
    const uint32_t dst_slice_bytes  = ne1  * (uint32_t) sizeof(DST_CTYPE);                                       \
    const uint8_t * s1_root = (const uint8_t *) octx->src[1]->data;                                              \
    const bool s1_contig = (nb10 == sizeof(IDX_TYPE));                                                           \
    uint32_t p_ic = 0, p_i03 = 0;                                                                                \
    for (uint32_t s = 0; s < total_steps && s < 2; ++s) {                                                        \
        const uint32_t pi02 = c0 + p_ic;                                                                         \
        const dma_addr_t d_ddr = octx->dst->data    + (size_t) pi02 * nb2  + (size_t) p_i03 * nb3;               \
        const dma_addr_t s_ddr = octx->src[0]->data + (size_t) pi02 * nb02 + (size_t) p_i03 * nb03;              \
        dma_queue_push(dma_q, dma_make_data(v_dst[s],  d_ddr), bctx->dst_slot_bytes,  dst_slice_bytes,  dst_slice_bytes,  1); \
        dma_queue_push(dma_q, dma_make_data(v_src0[s], s_ddr), bctx->src0_slot_bytes, src0_slice_bytes, src0_slice_bytes, 1); \
        if (++p_ic == nc) { p_ic = 0; p_i03++; }                                                                 \
    }                                                                                                            \
    uint32_t c_ic = 0, c_i03 = 0;                                                                                \
    uint32_t ds = 0, next_ds = 2;                                                                                \
    for (uint32_t step = 0; step < total_steps; ++step) {                                                        \
        const uint32_t ss = step & 1;                                                                            \
        dma_queue_pop(dma_q); /* dst read into v_dst[ds] */                                                      \
        dma_queue_pop(dma_q); /* src0 read into v_src0[ss] */                                                    \
        const uint32_t ci02 = c0 + c_ic;                                                                         \
        const uint32_t ci11 = ci02 % ne11;                                                                       \
        const uint32_t ci12 = c_i03 % ne12;                                                                      \
        const uint8_t * s1_base = s1_root + (size_t) ci11 * nb11 + (size_t) ci12 * nb12;                         \
        if (s1_contig) {                                                                                         \
            hex_l2fetch_block(s1_base, (size_t) ne01 * sizeof(IDX_TYPE));                                        \
        }                                                                                                        \
        const DST_CTYPE * restrict ps0;                                                                          \
        if (IS_F16) {                                                                                            \
            hvx_copy_f16_f32_uu(v_f16_tmp, v_src0[ss], ne01);                                                    \
            ps0 = (const DST_CTYPE *) v_f16_tmp;                                                                 \
        } else {                                                                                                 \
            ps0 = (const DST_CTYPE *) v_src0[ss];                                                                \
        }                                                                                                        \
        DST_CTYPE * restrict pd = (DST_CTYPE *) v_dst[ds];                                                       \
        if (s1_contig) {                                                                                         \
            const IDX_TYPE * restrict ps1 = (const IDX_TYPE *) s1_base;                                          \
            if (IS_F16 && sizeof(IDX_TYPE) == sizeof(int32_t) && ne1 <= 32767u) {                                \
                const uint32_t mu = dst_slice_bytes - 1u;                                                        \
                const HVX_Vector v_ne1  = Q6_V_vsplat_R((int32_t) ne1);                                          \
                const HVX_Vector v_one  = Q6_V_vsplat_R(1);                                                      \
                const HVX_Vector v_zero = Q6_V_vzero();                                                          \
                const HVX_Vector v_h1   = Q6_Vh_vsplat_R(1);                                                     \
                uint32_t i = 0;                                                                                  \
                for (; i + 64u <= ne01; i += 64u) {                                                              \
                    HVX_Vector v_i0 = hvx_vmemu(ps1 + i);                                                        \
                    HVX_Vector v_i1 = hvx_vmemu(ps1 + i + 32u);                                                  \
                    HVX_VectorPred q0 = Q6_Q_vcmp_gt_VuwVuw(v_ne1, v_i0);                                        \
                    HVX_VectorPred q1 = Q6_Q_vcmp_gt_VuwVuw(v_ne1, v_i1);                                        \
                    HVX_Vector v_off = Q6_Vh_vpacke_VwVw(Q6_Vw_vasl_VwR(v_i1, 1), Q6_Vw_vasl_VwR(v_i0, 1));      \
                    HVX_Vector v_val = *(const HVX_Vector *) (ps0 + i);                                          \
                    HVX_Vector v_ok  = Q6_Vh_vpacke_VwVw(Q6_V_vmux_QVV(q1, v_one, v_zero),                       \
                                                         Q6_V_vmux_QVV(q0, v_one, v_zero));                      \
                    HVX_VectorPred q_ok = Q6_Q_vcmp_eq_VhVh(v_ok, v_h1);                                         \
                    Q6_vscatter_QRMVhV(q_ok, (size_t) pd, mu, v_off, v_val);                                     \
                }                                                                                                \
                hvx_gather_sync(pd);                                                                             \
                for (; i < ne01; ++i) {                                                                          \
                    const IDX_TYPE i1 = ps1[i];                                                                  \
                    if ((uint64_t) i1 < (uint64_t) ne1) {                                                        \
                        pd[(uint32_t) i1] = ps0[i];                                                              \
                    }                                                                                            \
                }                                                                                                \
            } else {                                                                                             \
                for (uint32_t i = 0; i < ne01; ++i) {                                                            \
                    const IDX_TYPE i1 = ps1[i];                                                                  \
                    if ((uint64_t) i1 < (uint64_t) ne1) {                                                        \
                        pd[(uint32_t) i1] = ps0[i];                                                              \
                    }                                                                                            \
                }                                                                                                \
            }                                                                                                    \
        } else {                                                                                                 \
            for (uint32_t i = 0; i < ne01; ++i) {                                                                \
                const IDX_TYPE i1 = *(const IDX_TYPE *)(s1_base + (size_t) i * nb10);                            \
                if ((uint64_t) i1 < (uint64_t) ne1) {                                                            \
                    pd[(uint32_t) i1] = ps0[i];                                                                  \
                }                                                                                                \
            }                                                                                                    \
        }                                                                                                        \
        if (step >= 1) {                                                                                         \
            dma_queue_pop(dma_q); /* drain previous writeback W_{step-1} so v_dst[next_ds] is free */            \
        }                                                                                                        \
        const dma_addr_t w_ddr = octx->dst->data + (size_t) ci02 * nb2 + (size_t) c_i03 * nb3;                   \
        dma_queue_push(dma_q, dma_make_data(w_ddr, v_dst[ds]), dst_slice_bytes, bctx->dst_slot_bytes, dst_slice_bytes, 1); \
        if (step + 2 < total_steps) {                                                                            \
            const uint32_t pi02 = c0 + p_ic;                                                                     \
            const dma_addr_t d_ddr = octx->dst->data    + (size_t) pi02 * nb2  + (size_t) p_i03 * nb3;           \
            const dma_addr_t s_ddr = octx->src[0]->data + (size_t) pi02 * nb02 + (size_t) p_i03 * nb03;          \
            dma_queue_push(dma_q, dma_make_data(v_dst[next_ds], d_ddr), bctx->dst_slot_bytes,  dst_slice_bytes,  dst_slice_bytes,  1); \
            dma_queue_push(dma_q, dma_make_data(v_src0[ss],     s_ddr), bctx->src0_slot_bytes, src0_slice_bytes, src0_slice_bytes, 1); \
            if (++p_ic == nc) { p_ic = 0; p_i03++; }                                                             \
        }                                                                                                        \
        if (++c_ic == nc) { c_ic = 0; c_i03++; }                                                                 \
        ds = (ds == 2) ? 0 : (ds + 1);                                                                           \
        next_ds = (next_ds == 2) ? 0 : (next_ds + 1);                                                            \
    }                                                                                                            \
    dma_queue_flush(dma_q);                                                                                      \
}

SET_ROWS_THREAD_BULK_SCALAR_FN(f32, uint32_t, int32_t, 0)
SET_ROWS_THREAD_BULK_SCALAR_FN(f32, uint32_t, int64_t, 0)
SET_ROWS_THREAD_BULK_SCALAR_FN(f16, uint16_t, int32_t, 1)
SET_ROWS_THREAD_BULK_SCALAR_FN(f16, uint16_t, int64_t, 1)

int op_set_rows(struct htp_ops_context * octx) {
    const struct htp_set_rows_kernel_params * kparams = (const struct htp_set_rows_kernel_params *)octx->kernel_params;
    set_rows_preamble;

    if (htp_tensor_is_extended(octx->src[1])) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const struct htp_tensor * dst = octx->dst;
    const uint32_t total_tasks    = kparams->total_tasks;

    uint32_t task_start = 0;
    uint32_t tasks      = total_tasks;

    if (octx->ctx->mdev.count > 1) {
        const bool can_split = htp_tensor_mdev_data_aligned(dst) && (dst->nb[1] & (HTP_TENSOR_MDEV_LINE_SIZE - 1)) == 0 && !htp_tensor_is_permuted(dst);
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(total_tasks, can_split ? 1 : 0, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        task_start = range.start;
        tasks      = range.count;
    }

    if (tasks == 0) {
        return HTP_STATUS_OK;
    }

    if (!htp_ops_context_set_n_hvx(octx, (uint32_t) kparams->n_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const uint32_t n_hvx = octx->n_hvx;

    // l2fetch the src1 (indices) tensor in the main thread
    hex_l2fetch_block((const void *)octx->src[1]->data, octx->src[1]->ne[3] * octx->src[1]->nb[3]);

    const bool is_i32 = (octx->src[1]->type == HTP_TYPE_I32);
    uint32_t bulk_n_hvx = (ne02 < n_hvx) ? ne02 : n_hvx;
    const size_t dst_elem_size = (octx->dst->type == HTP_TYPE_F16) ? sizeof(uint16_t) : sizeof(uint32_t);
    const size_t src0_slot_bytes  = ((size_t) ne01 * sizeof(float) + 255u) & ~255u;
    const size_t dst_slot_bytes   = ((size_t) ne1  * dst_elem_size + 255u) & ~255u;
    const size_t f16_tmp_bytes    = (octx->dst->type == HTP_TYPE_F16) ? (((size_t) ne01 * sizeof(uint16_t) + 255u) & ~255u) : 0u;
    const size_t hvx_stride_bytes = 3 * dst_slot_bytes + 2 * src0_slot_bytes + f16_tmp_bytes;
    while (bulk_n_hvx > 1u && (size_t) bulk_n_hvx * hvx_stride_bytes > octx->ctx->vtcm_size) {
        bulk_n_hvx--;
    }
    const size_t bulk_vtcm_needed = (size_t) bulk_n_hvx * hvx_stride_bytes;

    const bool use_bulk_scalar = (ne00 == 1) &&
                                 (octx->ctx->mdev.count <= 1) &&
                                 (bulk_n_hvx >= 1) &&
                                 (ne01 > 0) && (ne1 > 0) &&
                                 (nb01 == sizeof(float)) &&
                                 (nb1 == dst_elem_size) &&
                                 (nb2 >= (size_t) ne1 * dst_elem_size) &&
                                 (octx->dst->type == HTP_TYPE_F16 || octx->dst->type == HTP_TYPE_F32) &&
                                 (bulk_vtcm_needed <= octx->ctx->vtcm_size);

    if (use_bulk_scalar) {
        struct set_rows_bulk_context bctx;
        bctx.octx             = octx;
        bctx.vtcm_base        = (uint8_t *) octx->ctx->vtcm_base;
        bctx.src0_slot_bytes  = src0_slot_bytes;
        bctx.dst_slot_bytes   = dst_slot_bytes;
        bctx.f16_tmp_bytes    = f16_tmp_bytes;
        bctx.hvx_stride_bytes = hvx_stride_bytes;

        work_queue_func_t q_func = NULL;
        switch (octx->dst->type) {
            case HTP_TYPE_F32: q_func = is_i32 ? set_rows_thread_bulk_scalar_f32_int32_t : set_rows_thread_bulk_scalar_f32_int64_t; break;
            case HTP_TYPE_F16: q_func = is_i32 ? set_rows_thread_bulk_scalar_f16_int32_t : set_rows_thread_bulk_scalar_f16_int64_t; break;
            default:           return HTP_STATUS_NO_SUPPORT;
        }
        work_queue_run(octx->ctx->hvx_queue, q_func, &bctx, bulk_n_hvx);
        return HTP_STATUS_OK;
    }

    struct set_rows_context srctx;
    srctx.octx = octx;
    srctx.kparams = kparams;
    srctx.task_start = task_start;
    srctx.tasks = tasks;
    srctx.tasks_per_hvx = fastdiv(tasks + n_hvx - 1, &octx->n_hvx_div);

    htp_set_rows_vtcm_layout_build(&srctx.vtcm_layout, octx->dst->type, ne00, n_hvx);
    srctx.vtcm_base = (uint8_t *)octx->ctx->vtcm_base;

    work_queue_func_t q_func = NULL;
    switch (octx->dst->type) {
        case HTP_TYPE_F32:  q_func = is_i32 ? set_rows_thread_dma_f32_int32_t  : set_rows_thread_dma_f32_int64_t;  break;
        case HTP_TYPE_F16:  q_func = is_i32 ? set_rows_thread_dma_f16_int32_t  : set_rows_thread_dma_f16_int64_t;  break;
        case HTP_TYPE_Q8_0:
            if (ne00 < 32u || (ne00 & 31u) != 0u) return HTP_STATUS_NO_SUPPORT;
            q_func = is_i32 ? set_rows_thread_dma_q8_0_int32_t : set_rows_thread_dma_q8_0_int64_t;
            break;
        case HTP_TYPE_Q4_0:
            if (ne00 < 32u || (ne00 & 31u) != 0u) return HTP_STATUS_NO_SUPPORT;
            q_func = is_i32 ? set_rows_thread_dma_q4_0_int32_t : set_rows_thread_dma_q4_0_int64_t;
            break;
        case HTP_TYPE_TQ4_0:
            if (ne00 < 128u || (ne00 & 127u) != 0u) return HTP_STATUS_NO_SUPPORT;
            q_func = is_i32 ? set_rows_thread_dma_tq4_0_int32_t : set_rows_thread_dma_tq4_0_int64_t;
            break;
        case HTP_TYPE_TQ3_0:
            if (ne00 < 128u || (ne00 & 127u) != 0u) return HTP_STATUS_NO_SUPPORT;
            q_func = is_i32 ? set_rows_thread_dma_tq3_0_int32_t : set_rows_thread_dma_tq3_0_int64_t;
            break;
        default:            return HTP_STATUS_NO_SUPPORT;
    }

    if (srctx.vtcm_layout.total_bytes == 0u) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (octx->ctx->vtcm_size < srctx.vtcm_layout.total_bytes) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    FARF(HIGH, "set-rows: (%ux%ux%ux%u) x (%ux%ux%ux%u) -> (%ux%ux%ux%u) : src0-vtcm-size %zu dst-vtcm-size %zu n-hvx %d\n",
         octx->src[0]->ne[0], octx->src[0]->ne[1], octx->src[0]->ne[2], octx->src[0]->ne[3],
         octx->src[1]->ne[0], octx->src[1]->ne[1], octx->src[1]->ne[2], octx->src[1]->ne[3],
         octx->dst->ne[0], octx->dst->ne[1], octx->dst->ne[2], octx->dst->ne[3],
         srctx.vtcm_layout.src0_bytes_per_hvx * n_hvx,
         srctx.vtcm_layout.dst_bytes_per_hvx  * n_hvx,
         n_hvx);

    work_queue_run(octx->ctx->hvx_queue, q_func, &srctx, n_hvx);

    return HTP_STATUS_OK;
}
