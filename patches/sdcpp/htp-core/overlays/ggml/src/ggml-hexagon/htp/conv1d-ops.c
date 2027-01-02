#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-but-set-variable"

#include <HAP_farf.h>
#include <string.h>

#include "dma-queue.h"
#include "hex-profile.h"
#include "hvx-utils.h"
#include "hvx-reduce.h"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "htp-ctx.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "hvx-mm-kernels-float.h"
#include "work-queue.h"
#include "conv1d-ops.h"

// The production vec_dot kernels are called through volatile function
// pointers so they stay out of line (identical codegen to the baseline
// matmul function-pointer calls).  Inlining them into the fused thread loop
// increases register pressure and produces pre-v81 `vN.cur = vmem` +
// qf32 same-packet spills (see audit-htp-safety.py).
typedef void (*conv1d_dot_1x1_fn)(const uint32_t, float * restrict, const void * restrict, const void * restrict);
typedef void (*conv1d_dot_2x1_fn)(const uint32_t, float * restrict, const void * restrict, const void * restrict, const void * restrict);
typedef void (*conv1d_dot_2x2_fn)(const uint32_t, float * restrict, float * restrict, const void * restrict, const void * restrict, const void * restrict, const void * restrict);
static conv1d_dot_1x1_fn volatile g_conv1d_dot_1x1 = vec_dot_f16_f16_aa_1x1;
static conv1d_dot_2x1_fn volatile g_conv1d_dot_2x1 = vec_dot_f16_f16_aa_2x1;
static conv1d_dot_2x2_fn volatile g_conv1d_dot_2x2 = vec_dot_f16_f16_aa_2x2;

struct htp_conv1d_context {
    struct htp_ops_context * octx;
    const struct htp_conv1d_kernel_params * kparams;
    dma_addr_t data_x;
    dma_addr_t data_w;
    dma_addr_t data_dst;
};

// Per-row gather offset tables.  Vector v of a row covers the flattened patch
// indices q = 64*v + l (q = ic*KW + kw); table entry l is the byte offset
// 2*(ic*W + kw*dilation) into the converted window row.  Lanes past K use
// offset 0 (in bounds) and are masked by the matvec tail predicate.
// Two output rows x four output columns.  Each output element follows the
// exact instruction sequence of the production vec_dot_f16_f16_aa_2x2
// (vpmyacc over the ceil(K/64) vectors in ascending order, lo+hi qf32 add,
// reduce_sum_f32x2 over the row pair and an 8-byte store), but the eight
// independent accumulators are interleaved to hide the reduction latency and
// the two row vectors are loaded once for all four columns instead of once
// per column pair.  Both row and weight buffers carry +0 in the vector lanes
// past K, so the unmasked tail multiply-accumulate contributes the same +0
// products as the baseline masked tail.
static __attribute__((noinline)) void conv1d_dot_pair4(
    uint32_t nvec,
    const uint8_t * restrict x0,
    const uint8_t * restrict x1,
    const uint8_t * restrict y0,
    const uint8_t * restrict y1,
    const uint8_t * restrict y2,
    const uint8_t * restrict y3,
    float * restrict s0,
    float * restrict s1,
    float * restrict s2,
    float * restrict s3) {
    const HVX_Vector * restrict px0 = (const HVX_Vector *) x0;
    const HVX_Vector * restrict px1 = (const HVX_Vector *) x1;
    const HVX_Vector * restrict py0 = (const HVX_Vector *) y0;
    const HVX_Vector * restrict py1 = (const HVX_Vector *) y1;
    const HVX_Vector * restrict py2 = (const HVX_Vector *) y2;
    const HVX_Vector * restrict py3 = (const HVX_Vector *) y3;

    HVX_VectorPair a00 = Q6_W_vzero(), a01 = Q6_W_vzero(), a02 = Q6_W_vzero(), a03 = Q6_W_vzero();
    HVX_VectorPair a10 = Q6_W_vzero(), a11 = Q6_W_vzero(), a12 = Q6_W_vzero(), a13 = Q6_W_vzero();

    for (uint32_t i = 0; i < nvec; i++) {
        const HVX_Vector xv0 = px0[i];
        const HVX_Vector xv1 = px1[i];
        HVX_Vector yv = py0[i];
        a00 = hvx_vec_mpyacc_f32_f16(a00, xv0, yv);
        a10 = hvx_vec_mpyacc_f32_f16(a10, xv1, yv);
        yv = py1[i];
        a01 = hvx_vec_mpyacc_f32_f16(a01, xv0, yv);
        a11 = hvx_vec_mpyacc_f32_f16(a11, xv1, yv);
        yv = py2[i];
        a02 = hvx_vec_mpyacc_f32_f16(a02, xv0, yv);
        a12 = hvx_vec_mpyacc_f32_f16(a12, xv1, yv);
        yv = py3[i];
        a03 = hvx_vec_mpyacc_f32_f16(a03, xv0, yv);
        a13 = hvx_vec_mpyacc_f32_f16(a13, xv1, yv);
    }

    const HVX_Vector r00 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(a00), Q6_V_hi_W(a00)));
    const HVX_Vector r10 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(a10), Q6_V_hi_W(a10)));
    const HVX_Vector r01 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(a01), Q6_V_hi_W(a01)));
    const HVX_Vector r11 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(a11), Q6_V_hi_W(a11)));
    const HVX_Vector r02 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(a02), Q6_V_hi_W(a02)));
    const HVX_Vector r12 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(a12), Q6_V_hi_W(a12)));
    const HVX_Vector r03 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(a03), Q6_V_hi_W(a03)));
    const HVX_Vector r13 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(a13), Q6_V_hi_W(a13)));

    hvx_vec_store_u(s0, 8u, hvx_vec_reduce_sum_f32x2(r00, r10));
    hvx_vec_store_u(s1, 8u, hvx_vec_reduce_sum_f32x2(r01, r11));
    hvx_vec_store_u(s2, 8u, hvx_vec_reduce_sum_f32x2(r02, r12));
    hvx_vec_store_u(s3, 8u, hvx_vec_reduce_sum_f32x2(r03, r13));
}

static __attribute__((noinline)) void conv1d_prepare_tables(const struct htp_conv1d_kernel_params * kp, uint8_t * tables) {
    const uint32_t d0 = kp->dilation;
    const uint32_t IC = kp->ic, KW = kp->kw, W = kp->x_win;
    const uint32_t P = IC * KW;
    const uint32_t nvec = kp->gather_period;
    union {
        int16_t    h[64];
        HVX_Vector v;
    } __attribute__((aligned(128))) buf;
    // Track (ic, t) incrementally instead of dividing by the runtime KW: clang
    // expands runtime integer division on Hexagon into __hexagon_udivsi3 calls
    // and fully unrolls the 64-lane loop into a ~10 KB block of call sites plus
    // hundreds of spilled vector registers, producing a ~35 KB DSP stack frame
    // (far above the 16 KiB worker / 32 KiB main thread stacks).  No division
    // keeps the frame tiny; vectorization is disabled explicitly for the same
    // reason.
    uint32_t ic = 0, t = 0;
#pragma clang loop unroll(disable) vectorize(disable) interleave(disable)
    for (uint32_t p = 0; p < nvec; p++) {
        const uint32_t base_q = 64u * p;
#pragma clang loop unroll(disable) vectorize(disable) interleave(disable)
        for (uint32_t l = 0; l < 64; l++) {
            const uint32_t q = base_q + l;
            int16_t off = 0;
            if (q < P) {
                off = (int16_t) ((ic * W + t * d0) * 2u);
                if (++t == KW) {
                    t = 0;
                    ic++;
                }
            }
            buf.h[l] = off;
        }
        *(HVX_Vector *) (tables + 128u * p) = buf.v;
    }
}

// Runtime-length FP32->FP16 conversion kept out of line so the codegen matches
// the production im2col / matmul conversion sites (chunked or
// inlined conversion loops can be software-pipelined into a same-packet
// `vN.cur = vmem` load consumed as `.sf` by a qf32 op, which mis-rounds on
// pre-v81 silicon).
static __attribute__((noinline)) void conv1d_f32_to_f16(uint8_t * restrict dst,
                                                        const uint8_t * restrict src,
                                                        uint32_t n) {
    hvx_copy_f16_f32_au(dst, src, n);
}

// Weight rows (K contiguous F32 values each) are rounded through FP16 with the
// same conversion call the baseline matmul activation quantizer uses.
static __attribute__((noinline)) void conv1d_convert_weight(struct htp_conv1d_context * rctx) {
    struct htp_ops_context * const octx = rctx->octx;
    const struct htp_conv1d_kernel_params * const kp = rctx->kparams;
    const uint32_t K = kp->ic * kp->kw;
    struct htp_conv1d_vtcm_layout L;
    htp_conv1d_vtcm_layout_build(kp, &L);
    uint8_t * const base = (uint8_t *) octx->ctx->vtcm_base;
    uint8_t * const act  = base;
    uint8_t * const wraw = base + L.act_bytes;
    dma_queue * const q  = octx->ctx->dma[0];
    const uint32_t pad_elems = (64u - (K & 63u)) & 63u;
    for (uint32_t oc = 0; oc < kp->oc; oc++) {
        const dma_addr_t src = rctx->data_w + (dma_addr_t) ((size_t) oc * kp->w_oc_stride);
        const uint32_t bytes = K * 4u;
        dma_queue_push(q, dma_make_data(wraw, src), bytes, bytes, bytes, 1);
        dma_queue_pop(q);
        uint8_t * const dst = act + (size_t) oc * L.act_row_stride;
        conv1d_f32_to_f16(dst, wraw, K);
        if (pad_elems) {
            hvx_splat_u16_u(dst + (size_t) K * 2u, 0, pad_elems);
        }
    }
    dma_queue_flush(q);
}

static void conv1d_thread(unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct htp_conv1d_context * rctx = (struct htp_conv1d_context *) data;
    struct htp_ops_context * const octx = rctx->octx;
    const struct htp_conv1d_kernel_params * const kp = rctx->kparams;

    struct htp_conv1d_vtcm_layout L;
    htp_conv1d_vtcm_layout_build(kp, &L);

    const uint32_t K = kp->ic * kp->kw;
    const uint32_t nvec_row = kp->gather_period;
    const uint32_t xwin = kp->x_win;
    const uint32_t IC = kp->ic, KW = kp->kw;
    const uint32_t IW = kp->iw, OC = kp->oc;
    const uint32_t s0 = kp->stride, d0 = kp->dilation, pad = kp->pad;
    const uint32_t n_threads = kp->n_threads;
    const uint32_t row_stride = (uint32_t) L.row_stride;
    const uint32_t act_row_stride = (uint32_t) L.act_row_stride;
    const uint32_t mu = (uint32_t) L.x_c16_bytes;
    const size_t x_ch_stride = kp->x_ch_stride;
    const size_t dst_oc_stride = kp->dst_oc_stride;

    uint8_t * const base   = (uint8_t *) octx->ctx->vtcm_base;
    const uint8_t * const act = base;
    uint8_t * const tbase  = base + L.act_bytes + (size_t) ith * L.per_thread;
    float    * const xraw   = (float *)   (tbase + L.off_xraw);
    uint8_t  * const c16    = (uint8_t *) (tbase + L.off_c16);
    uint8_t  * const tables = (uint8_t *) (tbase + L.off_tables);
    uint8_t  * const rows   = (uint8_t *) (tbase + L.off_rows);
    dma_queue * const q = octx->ctx->dma[ith];

    const uint32_t ntiles = (kp->ow + kp->tile_out - 1u) / kp->tile_out;
    const uint32_t task_begin = (uint32_t) (((uint64_t) ntiles * ith) / n_threads);
    const uint32_t task_end   = (uint32_t) (((uint64_t) ntiles * (ith + 1u)) / n_threads);
    if (task_begin >= task_end) {
        return;
    }

    conv1d_prepare_tables(kp, tables);

    for (uint32_t task = task_begin; task < task_end; task++) {
        const uint32_t t0 = task * kp->tile_out;
        const uint32_t nout = MIN(kp->tile_out, kp->ow - t0);
        const int64_t win0 = (int64_t) t0 * (int64_t) s0 - (int64_t) pad;

        // Stage the F32 input window [IC][xwin] with a single 2D DMA.
        int64_t lo_v = win0 < 0 ? -win0 : 0;
        int64_t hi_v = (int64_t) IW - win0;
        if (lo_v > (int64_t) xwin) lo_v = xwin;
        if (hi_v < 0) hi_v = 0;
        if (hi_v > (int64_t) xwin) hi_v = xwin;
        if (hi_v > lo_v) {
            const uint32_t lo = (uint32_t) lo_v;
            const uint32_t cpw = (uint32_t) (hi_v - lo_v);
            float * const vdst = xraw + lo;
            const dma_addr_t vsrc = rctx->data_x + (dma_addr_t) ((win0 + (int64_t) lo) * 4);
            dma_queue_push(q, dma_make_data(vdst, vsrc),
                           (size_t) xwin * 4u, x_ch_stride,
                           (size_t) cpw * 4u, IC);
            dma_queue_pop(q);
        }

        // Round the staged block through FP16 exactly like the production conv
        // im2col fast path (single runtime-length unaligned-source call), then
        // zero the padded input positions per channel row.
        conv1d_f32_to_f16(c16, (const uint8_t *) xraw, IC * xwin);
        if (lo_v >= hi_v) {
            for (uint32_t ic = 0; ic < IC; ic++) {
                hvx_splat_u16_u(c16 + (size_t) ic * xwin * 2u, 0, xwin);
            }
        } else if (lo_v > 0 || hi_v < (int64_t) xwin) {
            const uint32_t lo = (uint32_t) lo_v;
            const uint32_t hi = (uint32_t) hi_v;
            for (uint32_t ic = 0; ic < IC; ic++) {
                uint16_t * row = (uint16_t *) (c16 + (size_t) ic * xwin * 2u);
                if (lo > 0) {
                    hvx_splat_u16_u(row, 0, lo);
                }
                if (hi < xwin) {
                    hvx_splat_u16_u(row + hi, 0, xwin - hi);
                }
            }
        }

        // Gather the im2col rows directly at the 128-byte padded row stride
        // expected by the production vec_dot kernels.
        for (uint32_t r = 0; r < nout; r++) {
            const size_t src_off = (size_t) r * s0 * 2u;
            uint8_t * const dst = rows + (size_t) r * row_stride;
            for (uint32_t v = 0; v < nvec_row; v++) {
                const HVX_Vector offv = *(const HVX_Vector *) (tables + 128u * v);
                Q6_vgather_ARMVh((HVX_Vector *) (dst + 128u * v),
                                 (size_t) (c16 + src_off), (size_t) mu, offv);
            }
        }
        hvx_gather_sync(rows);
        const uint32_t row_tail_lanes = K & 63u;
        if (row_tail_lanes) {
            const HVX_VectorPred keep = Q6_Q_vsetq_R(row_tail_lanes * 2u);
            uint8_t * const tail_off = rows + (size_t) (nvec_row - 1u) * 128u;
            for (uint32_t r = 0; r < nout; r++) {
                HVX_Vector * const p = (HVX_Vector *) (tail_off + (size_t) r * row_stride);
                *p = Q6_V_vand_QV(keep, *p);
            }
        }
        asm volatile("" ::: "memory");

        // Baseline matvec pairing: even-aligned row pairs use the x2 reduction
        // tree (2x2 / 2x1); an odd trailing row uses the 1x1 tree.  Complete
        // column groups of four use the interleaved pair4 kernel; remaining
        // columns keep the production vec_dot calls (same bits).
        const uint32_t nvec_full = (K + 63u) >> 6;
        uint32_t o = 0;
        for (; o + 4u <= OC; o += 4u) {
            const uint8_t * const a0 = act + (size_t) o * act_row_stride;
            const uint8_t * const a1 = a0 + act_row_stride;
            const uint8_t * const a2 = a1 + act_row_stride;
            const uint8_t * const a3 = a2 + act_row_stride;
            float * const d0base = (float *) ((uint8_t *) rctx->data_dst + (size_t) o * dst_oc_stride) + t0;
            float * const d1base = (float *) ((uint8_t *) rctx->data_dst + (size_t) (o + 1u) * dst_oc_stride) + t0;
            float * const d2base = (float *) ((uint8_t *) rctx->data_dst + (size_t) (o + 2u) * dst_oc_stride) + t0;
            float * const d3base = (float *) ((uint8_t *) rctx->data_dst + (size_t) (o + 3u) * dst_oc_stride) + t0;
            for (uint32_t r = 0; r + 1u < nout; r += 2u) {
                const uint8_t * const x0 = rows + (size_t) r * row_stride;
                const uint8_t * const x1 = x0 + row_stride;
                conv1d_dot_pair4(nvec_full, x0, x1, a0, a1, a2, a3,
                                 &d0base[r], &d1base[r], &d2base[r], &d3base[r]);
            }
        }
        if (o + 2u <= OC) {
            const uint8_t * const a0 = act + (size_t) o * act_row_stride;
            const uint8_t * const a1 = a0 + act_row_stride;
            float * const d0base = (float *) ((uint8_t *) rctx->data_dst + (size_t) o * dst_oc_stride) + t0;
            float * const d1base = (float *) ((uint8_t *) rctx->data_dst + (size_t) (o + 1u) * dst_oc_stride) + t0;
            for (uint32_t r = 0; r + 1u < nout; r += 2u) {
                const uint8_t * const x0 = rows + (size_t) r * row_stride;
                const uint8_t * const x1 = x0 + row_stride;
                g_conv1d_dot_2x2(K, &d0base[r], &d1base[r], x0, x1, a0, a1);
            }
            o += 2u;
        }
        if (o < OC) {
            const uint8_t * const a0 = act + (size_t) o * act_row_stride;
            float * const d0base = (float *) ((uint8_t *) rctx->data_dst + (size_t) o * dst_oc_stride) + t0;
            for (uint32_t r = 0; r + 1u < nout; r += 2u) {
                const uint8_t * const x0 = rows + (size_t) r * row_stride;
                const uint8_t * const x1 = x0 + row_stride;
                g_conv1d_dot_2x1(K, &d0base[r], x0, x1, a0);
            }
        }
        if (nout & 1u) {
            const uint32_t r = nout - 1u;
            const uint8_t * const x0 = rows + (size_t) r * row_stride;
            for (uint32_t c = 0; c < OC; c++) {
                const uint8_t * const ac = act + (size_t) c * act_row_stride;
                float * const dc = (float *) ((uint8_t *) rctx->data_dst + (size_t) c * dst_oc_stride) + t0;
                g_conv1d_dot_1x1(K, &dc[r], x0, ac);
            }
        }
    }
    dma_queue_flush(q);
}

int op_conv1d(struct htp_ops_context * octx) {
    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * src1 = octx->src[1];
    const struct htp_tensor * dst  = octx->dst;

    if (!src0 || !src1 || !dst) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    if (src0->type != HTP_TYPE_F32 || src1->type != HTP_TYPE_F32 || dst->type != HTP_TYPE_F32) {
        return HTP_STATUS_NO_SUPPORT;
    }
    // conv1d_thread writes outputs directly via 32-bit DDR pointers (byte-predicated
    // hvx_vec_store_u; main.c handles 64B dcache flush/dirty tracking across dst).
    // Extended (40-bit DMA64) destination buffers cannot be dereferenced directly.
    if (htp_tensor_is_extended(dst)) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (src0->data == 0 || src1->data == 0 || dst->data == 0 || (dst->data & 3u) != 0u) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const struct htp_conv1d_kernel_params * kp =
        (const struct htp_conv1d_kernel_params *) octx->kernel_params;

    if (kp->n_threads == 0 || kp->ic < 2 || kp->ic > 0xFFFFu || kp->oc == 0 || kp->kw == 0 || kp->kw > 32 ||
        kp->iw == 0 || kp->ow == 0 || kp->stride == 0 || kp->dilation == 0 ||
        kp->tile_out == 0 || (kp->tile_out & (HTP_CONV1D_TILE_STEP - 1u)) != 0 ||
        kp->x_win == 0 ||
        (kp->gather_mode != 1u && kp->gather_mode != 2u) ||
        kp->gather_period == 0 || kp->gather_period > 64u) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    if ((kp->x_ch_stride & 3u) != 0u || (kp->w_oc_stride & 3u) != 0u || (kp->dst_oc_stride & 3u) != 0u) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const uint64_t kdim64 = (uint64_t) kp->ic * (uint64_t) kp->kw;
    if (kdim64 == 0 || kdim64 > 0x0FFFFFFFu) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    if (kp->gather_period != (uint32_t) ((kdim64 + 63u) >> 6)) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    if ((uint64_t) kp->x_ch_stride < (uint64_t) kp->iw * 4u || kp->x_ch_stride > 0x00FFFFFFu ||
        (uint64_t) kp->w_oc_stride < kdim64 * 4u || kp->w_oc_stride > 0x00FFFFFFu ||
        (uint64_t) kp->dst_oc_stride < (uint64_t) kp->ow * 4u) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const int64_t num = (int64_t) kp->iw + 2 * (int64_t) kp->pad -
                        (int64_t) kp->dilation * (int64_t) (kp->kw - 1u) - 1;
    if (num < 0 || (uint64_t) (num / (int64_t) kp->stride + 1) != (uint64_t) kp->ow) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const uint32_t eff_tile = kp->tile_out < kp->ow ? kp->tile_out : kp->ow;
    const uint64_t win64 = (uint64_t) (eff_tile - 1u) * (uint64_t) kp->stride +
                           (uint64_t) (kp->kw - 1u) * (uint64_t) kp->dilation + 1u;
    if ((uint64_t) kp->x_win < win64 || (uint64_t) kp->x_win * 4u > 0x00FFFFFFu ||
        (uint64_t) kp->ic * (uint64_t) kp->x_win > (UINT64_C(1) << 28)) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    const uint64_t max_off = (uint64_t) (kp->ic - 1u) * (uint64_t) kp->x_win +
                             (uint64_t) (kp->kw - 1u) * (uint64_t) kp->dilation;
    if (max_off * 2u > HTP_CONV1D_MAX_TABLE_OFF_BYTES) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const uint64_t dst_span = (uint64_t) (kp->oc - 1u) * (uint64_t) kp->dst_oc_stride + (uint64_t) kp->ow * 4u;
    const uint64_t x_span   = (uint64_t) (kp->ic - 1u) * (uint64_t) kp->x_ch_stride   + (uint64_t) kp->iw * 4u;
    const uint64_t w_span   = (uint64_t) (kp->oc - 1u) * (uint64_t) kp->w_oc_stride   + kdim64 * 4u;
    if (dst_span > (uint64_t) dst->size || dst->data > (uint64_t) UINT32_MAX ||
        dst->data + dst_span > (uint64_t) UINT32_MAX + 1ull) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    if ((src0->size > 0 && x_span > (uint64_t) src0->size) ||
        (src1->size > 0 && w_span > (uint64_t) src1->size)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    if (!htp_ops_context_set_n_threads(octx, kp->n_threads)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    struct htp_conv1d_vtcm_layout L;
    htp_conv1d_vtcm_layout_build(kp, &L);
    if ((uint64_t) L.x_c16_bytes > UINT16_MAX) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    const uint64_t vtcm_avail = (uint64_t) octx->ctx->vtcm_size;
    const uint64_t total64    = (uint64_t) L.act_bytes + (uint64_t) L.per_thread * (uint64_t) kp->n_threads;
    if ((uint64_t) L.act_bytes > vtcm_avail || (uint64_t) L.per_thread > vtcm_avail ||
        (uint64_t) kp->vtcm_total > vtcm_avail || total64 > vtcm_avail) {
        FARF(ERROR, "conv1d : VTCM %zu < needed %llu\n", octx->ctx->vtcm_size, (unsigned long long) total64);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    struct htp_conv1d_context rctx = {
        .octx     = octx,
        .kparams  = kp,
        .data_x   = (dma_addr_t) src0->data,
        .data_w   = (dma_addr_t) src1->data,
        .data_dst = (dma_addr_t) dst->data,
    };

    conv1d_convert_weight(&rctx);
    work_queue_run(octx->ctx->work_queue, conv1d_thread, &rctx, octx->n_threads);

    octx->status = HTP_STATUS_OK;
    return HTP_STATUS_OK;
}
