#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-but-set-variable"

#include <HAP_farf.h>
#include <string.h>

#include "dma-queue.h"
#include "hex-profile.h"
#include "hvx-utils.h"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "htp-ctx.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "dwconv1d-ops.h"
#include "work-queue.h"

struct htp_dwconv1d_context {
    struct htp_ops_context * octx;
    const struct htp_dwconv1d_kernel_params * kparams;
    dma_addr_t data_x;
    dma_addr_t data_filter;
    dma_addr_t data_dst;
};

static inline HVX_Vector dw_qf32_add_sf(HVX_Vector a, HVX_Vector b) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a, b));
}

static inline HVX_Vector dw_sf_add(HVX_Vector a, HVX_Vector b) {
#if defined(__HVX_ARCH__) && __HVX_ARCH__ >= 79
    return Q6_Vsf_vadd_VsfVsf(a, b);
#else
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a, b));
#endif
}

// Load 32 consecutive F32 lanes starting at element offset `off` from a
// 256B-aligned base, using aligned loads + valign.
static inline HVX_Vector dw_load_f32_any(const float * base, uint32_t off) {
    const uint32_t blk = off & ~31u;
    const uint32_t rem = off & 31u;
    const HVX_Vector v0 = *(const HVX_Vector *) (base + blk);
    if (rem == 0) {
        return v0;
    }
    const HVX_Vector v1 = *(const HVX_Vector *) (base + blk + 32u);
    return Q6_V_valign_VVR(v1, v0, rem * 4u);
}

// Round a 64-float block through FP16 exactly like the production F32->F16
// im2col conversion (hvx_vec_f32_to_f16) and widen back.
static inline void dw_round_f16x2(HVX_Vector * v0, HVX_Vector * v1) {
    const HVX_Vector pk = hvx_vec_f32_to_f16(*v0, *v1);
    const HVX_VectorPair wp = hvx_vec_f16_to_f32(pk);
    *v0 = Q6_V_lo_W(wp);
    *v1 = Q6_V_hi_W(wp);
    __asm__ __volatile__("" ::: "memory");
}

static inline HVX_Vector dw_load_tap(const float * xe, const float * xo, uint32_t stride,
                                     uint32_t ib, uint32_t k) {
    if (stride == 1u) {
        return *(const HVX_UVector *) (xe + ib + k);
    }
    const float * const base = (k & 1u) ? xo : xe;
    return *(const HVX_UVector *) (base + ib + (k >> 1));
}

// Compute r_j = qf32_add_sf(p_{2j}, p_{2j+1}) for one pair of taps.  Missing
// taps contribute exact +0, matching the masked F16 matvec lanes.
static inline HVX_Vector dw_pair(const float * xe, const float * xo,
                                 uint32_t stride, uint32_t K,
                                 uint32_t k0, uint32_t k1,
                                 uint32_t ib, const float * fvals,
                                 HVX_Vector vzero) {
    HVX_Vector pa = vzero;
    HVX_Vector pb = vzero;
    if (k0 < K) {
        const HVX_Vector xv = dw_load_tap(xe, xo, stride, ib, k0);
        pa = hvx_vec_mul_f32_f32(xv, hvx_vec_splat_f32(fvals[k0]));
    }
    if (k1 < K) {
        const HVX_Vector xv = dw_load_tap(xe, xo, stride, ib, k1);
        pb = hvx_vec_mul_f32_f32(xv, hvx_vec_splat_f32(fvals[k1]));
    }
    return dw_qf32_add_sf(pa, pb);
}

// Stage the FP32 input span [t0*stride - pad, ... + span) for one task.
// pad_mode 0 zeros the halo outside [0, iw); pad_mode 1 clamps it to
// x[0] / x[iw-1] (replicate padding, exact FP32 copies rounded through FP16 by
// the caller like every other element).  Kept out of line so the hot compute
// loop keeps the A7 instruction schedule.
static __attribute__((noinline)) void dwconv1d_stage_input(
        dma_queue * q,
        float * raw,
        float * out_scratch,
        uint32_t raw_floats,
        uint32_t t0,
        uint32_t nout_r,
        uint32_t c,
        const struct htp_dwconv1d_context * rctx,
        const struct htp_dwconv1d_kernel_params * kp) {
    const uint32_t K = kp->kernel;
    const uint32_t stride = kp->stride;
    const int64_t abs_lo = (int64_t) t0 * (int64_t) stride - (int64_t) kp->pad;
    const uint32_t span = (stride == 1u) ? (nout_r + K - 1u) : (2u * nout_r + K - 1u);
    uint32_t s_lo = 0;
    uint32_t s_hi = span;
    if (abs_lo < 0) {
        const int64_t v = -abs_lo;
        s_lo = (v > (int64_t) span) ? span : (uint32_t) v;
    }
    {
        const int64_t hi_v = (int64_t) kp->iw - abs_lo;
        if (hi_v <= 0) {
            s_hi = 0;
        } else if (hi_v < (int64_t) s_hi) {
            s_hi = (uint32_t) hi_v;
        }
    }
    if (s_lo > s_hi) {
        s_lo = s_hi;
    }
    if (kp->pad_mode == 0u) {
        if (s_lo > 0) {
            hvx_splat_f32_u(raw, 0.0f, s_lo);
        }
        if (s_hi < raw_floats) {
            hvx_splat_f32_u(raw + s_hi, 0.0f, raw_floats - s_hi);
        }
        if (s_hi > s_lo) {
            const uint32_t cnt = s_hi - s_lo;
            const uint32_t bytes = cnt * 4u;
            const dma_addr_t xaddr = rctx->data_x + (dma_addr_t) c * kp->x_ch_stride +
                                     (dma_addr_t) (abs_lo + (int64_t) s_lo) * 4u;
            dma_queue_push(q, dma_make_data(raw + s_lo, xaddr), bytes, bytes, bytes, 1);
            dma_queue_pop(q);
        }
        return;
    }

    float edge_tmp[32] __attribute__((aligned(128)));
    if (s_hi > s_lo) {
        const uint32_t cnt = s_hi - s_lo;
        const uint32_t bytes = cnt * 4u;
        const dma_addr_t xaddr = rctx->data_x + (dma_addr_t) c * kp->x_ch_stride +
                                 (dma_addr_t) (abs_lo + (int64_t) s_lo) * 4u;
        dma_queue_push(q, dma_make_data(raw + s_lo, xaddr), bytes, bytes, bytes, 1);
        dma_queue_pop(q);
    }
    if (s_lo > 0) {
        float lv;
        if (s_hi > s_lo) {
            // Valid DMA starts at x[0], which sits at raw[s_lo].
            const uint32_t blk = s_lo & ~31u;
            const HVX_Vector ev = *(const HVX_Vector *) (raw + blk);
            hvx_vec_store_u(edge_tmp, 128, ev);
            lv = edge_tmp[s_lo & 31u];
        } else {
            // Whole span lies left of x[0]: fetch it explicitly.
            dma_queue_push(q, dma_make_data(out_scratch, rctx->data_x + (dma_addr_t) c * kp->x_ch_stride),
                           4u, 4u, 4u, 1);
            dma_queue_pop(q);
            const HVX_Vector ev = *(const HVX_Vector *) out_scratch;
            hvx_vec_store_u(edge_tmp, 128, ev);
            lv = edge_tmp[0];
        }
        hvx_splat_f32_u(raw, lv, s_lo);
    }
    if (s_hi < raw_floats) {
        float rv;
        if (s_hi > s_lo) {
            // Valid DMA ends at x[iw-1], which sits at raw[s_hi-1].
            const uint32_t idx = s_hi - 1u;
            const uint32_t blk = idx & ~31u;
            const HVX_Vector ev = *(const HVX_Vector *) (raw + blk);
            hvx_vec_store_u(edge_tmp, 128, ev);
            rv = edge_tmp[idx & 31u];
        } else {
            const dma_addr_t eaddr = rctx->data_x + (dma_addr_t) c * kp->x_ch_stride +
                                     (dma_addr_t) (kp->iw - 1u) * 4u;
            dma_queue_push(q, dma_make_data(out_scratch, eaddr), 4u, 4u, 4u, 1);
            dma_queue_pop(q);
            const HVX_Vector ev = *(const HVX_Vector *) out_scratch;
            hvx_vec_store_u(edge_tmp, 128, ev);
            rv = edge_tmp[0];
        }
        hvx_splat_f32_u(raw + s_hi, rv, raw_floats - s_hi);
    }
}


// Runtime-length FP32->FP16 conversion kept out of line so the codegen
// matches the production im2col/conv conversion sites (inlined or
// chunked conversion loops can be software-pipelined into a same-packet
// `vN.cur = vmem` load consumed as `.sf` by a qf32 op, which mis-rounds on
// pre-v81 silicon).
static __attribute__((noinline)) void dwconv1d_f32_to_f16(
        uint8_t * restrict dst, const uint8_t * restrict src, uint32_t n) {
    hvx_copy_f16_f32_au(dst, src, n);
}

// Stride-2 tap-pair tile kernel.  For output lane m of tap pair j = (2j, 2j+1)
// the staged natural-order F16 span holds x16[2*(ib+j+m)] and
// x16[2*(ib+j+m)+1] as one adjacent half pair.  Two aligned 128-byte loads of
// the span plus valign shifts (4*j bytes) build all pair vectors; a single Vhf
// multiply yields lo[m] = p(2j, m) and hi[m] = p(2j+1, m) (adjacent half-lane
// products), the baseline vec_dot_f16_f16_aa_* product pairing; missing taps
// are masked to +0 or replaced by a +0 pair, and the reduction tree is
// unchanged.  Specialized per K so the inner loop has no tap-size branches.
#define DW_S2_PAIR(KC, J, RJ) \
    do { \
        if ((2 * (J) + 1) < (KC)) { \
            const HVX_Vector vx_ = ((J) == 0) ? xA : Q6_V_valign_VVR(xB, xA, 4u * (uint32_t) (J)); \
            const HVX_VectorPair vp_ = hvx_vec_mpyacc_f32_f16(vzerop, vx_, vw##J); \
            RJ = dw_sf_add(Q6_V_lo_W(vp_), Q6_V_hi_W(vp_)); \
        } else if ((2 * (J)) < (KC)) { \
            const HVX_Vector vx_ = Q6_V_vand_VV(((J) == 0) ? xA : Q6_V_valign_VVR(xB, xA, 4u * (uint32_t) (J)), vodd); \
            const HVX_VectorPair vp_ = hvx_vec_mpyacc_f32_f16(vzerop, vx_, vw##J); \
            RJ = dw_sf_add(Q6_V_lo_W(vp_), Q6_V_hi_W(vp_)); \
        } else { \
            RJ = vzero; \
        } \
    } while (0)

#define DW_S2_BLOCK(KC, X1_CODE) \
    { \
        for (uint32_t ib = 0; ib < nout_r; ib += 32u) { \
            const HVX_Vector xA = *(const HVX_Vector *) (x16 + 2u * ib); \
            const HVX_Vector xB = *(const HVX_Vector *) (x16 + 2u * ib + 64u); \
            HVX_Vector r0, r1, r2, r3, r4, r5, r6, r7; \
            DW_S2_PAIR(KC, 0, r0); \
            DW_S2_PAIR(KC, 1, r1); \
            DW_S2_PAIR(KC, 2, r2); \
            DW_S2_PAIR(KC, 3, r3); \
            DW_S2_PAIR(KC, 4, r4); \
            DW_S2_PAIR(KC, 5, r5); \
            DW_S2_PAIR(KC, 6, r6); \
            DW_S2_PAIR(KC, 7, r7); \
            const HVX_Vector u0 = dw_sf_add(r0, r1); \
            const HVX_Vector u1 = dw_sf_add(r2, r3); \
            const HVX_Vector u2 = dw_sf_add(r4, r5); \
            const HVX_Vector u3 = dw_sf_add(r6, r7); \
            HVX_Vector res = dw_sf_add(dw_sf_add(u0, u2), dw_sf_add(u1, u3)); \
            res = dw_sf_add(res, vzero); \
            X1_CODE \
            *(HVX_Vector *) (out + ib) = res; \
            __asm__ __volatile__("" ::: "memory"); \
        } \
    }

#define DW_S2_X1_CODE \
    { \
        const uint32_t blk_t0 = t0 + ib; \
        if (special_t >= blk_t0 && special_t < blk_t0 + 32u) { \
            HVX_Vector x1 = dw_sf_add(dw_sf_add(u0, u1), dw_sf_add(u2, u3)); \
            x1 = dw_sf_add(x1, vzero); \
            const HVX_Vector diff = Q6_V_vxor_VV(x1, res); \
            res = Q6_V_vxor_VV(res, Q6_V_vand_VV(diff, vmask)); \
        } \
    }

#define DW_S2_SETUP \
    const HVX_Vector vzero = hvx_vec_splat_f32(0.0f); \
    const HVX_Vector vodd = Q6_V_vsplat_R(0x0000FFFFu); \
    HVX_VectorPair vzerop = Q6_W_vzero(); \
    const HVX_Vector vw0 = Q6_V_vsplat_R(fw[0]); \
    const HVX_Vector vw1 = Q6_V_vsplat_R(fw[1]); \
    const HVX_Vector vw2 = Q6_V_vsplat_R(fw[2]); \
    const HVX_Vector vw3 = Q6_V_vsplat_R(fw[3]); \
    const HVX_Vector vw4 = Q6_V_vsplat_R(fw[4]); \
    const HVX_Vector vw5 = Q6_V_vsplat_R(fw[5]); \
    const HVX_Vector vw6 = Q6_V_vsplat_R(fw[6]); \
    const HVX_Vector vw7 = Q6_V_vsplat_R(fw[7]); \
    (void) vodd; (void) vzerop; (void) vzero; \
    (void) vw0; (void) vw1; (void) vw2; (void) vw3; \
    (void) vw4; (void) vw5; (void) vw6; (void) vw7;

#define DW_S2_CASE_NX1(KC) case (KC): { DW_S2_SETUP DW_S2_BLOCK(KC, ) } break;
#define DW_S2_CASE_X1(KC)  case (KC): { DW_S2_SETUP const HVX_Vector vmask = *(const HVX_Vector *) mask_words; (void) vmask; DW_S2_BLOCK(KC, DW_S2_X1_CODE) } break;

static __attribute__((noinline)) void dwconv1d_stride2_tile(
        const uint16_t * restrict x16,
        float * restrict out,
        uint32_t K,
        uint32_t nout_r,
        uint32_t t0,
        uint32_t special_t,
        uint32_t special_channel,
        const uint32_t * restrict fw,
        const uint32_t * restrict mask_words) {
    if (!special_channel) {
        switch (K) {
            DW_S2_CASE_NX1(1)  DW_S2_CASE_NX1(2)  DW_S2_CASE_NX1(3)  DW_S2_CASE_NX1(4)
            DW_S2_CASE_NX1(5)  DW_S2_CASE_NX1(6)  DW_S2_CASE_NX1(7)  DW_S2_CASE_NX1(8)
            DW_S2_CASE_NX1(9)  DW_S2_CASE_NX1(10) DW_S2_CASE_NX1(11) DW_S2_CASE_NX1(12)
            DW_S2_CASE_NX1(13) DW_S2_CASE_NX1(14) DW_S2_CASE_NX1(15) DW_S2_CASE_NX1(16)
            default: break;
        }
    } else {
        switch (K) {
            DW_S2_CASE_X1(1)  DW_S2_CASE_X1(2)  DW_S2_CASE_X1(3)  DW_S2_CASE_X1(4)
            DW_S2_CASE_X1(5)  DW_S2_CASE_X1(6)  DW_S2_CASE_X1(7)  DW_S2_CASE_X1(8)
            DW_S2_CASE_X1(9)  DW_S2_CASE_X1(10) DW_S2_CASE_X1(11) DW_S2_CASE_X1(12)
            DW_S2_CASE_X1(13) DW_S2_CASE_X1(14) DW_S2_CASE_X1(15) DW_S2_CASE_X1(16)
            default: break;
        }
    }
}

static void dwconv1d_thread(unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct htp_dwconv1d_context * rctx = (struct htp_dwconv1d_context *) data;
    struct htp_ops_context * const octx = rctx->octx;
    const struct htp_dwconv1d_kernel_params * const kp = rctx->kparams;

    struct htp_dwconv1d_vtcm_layout L;
    htp_dwconv1d_vtcm_layout_build(kp, &L);

    uint8_t * const tbase = (uint8_t *) octx->ctx->vtcm_base + (size_t) ith * kp->vtcm_per_thread;
    float * const flt = (float *) (tbase + L.flt);
    float * const raw = (float *) (tbase + L.raw);
    float * const xq  = (float *) (tbase + L.xq);
    float * const out = (float *) (tbase + L.out);
    dma_queue * const q = octx->ctx->dma[ith];

    const uint32_t K = kp->kernel;
    const uint32_t stride = kp->stride;
    const uint32_t raw_floats = htp_dwconv1d_raw_floats(kp);
    float * const xe = xq;
    float * const xo = (float *) ((uint8_t *) xq + L.xq_half_bytes);

    // Preload + convert the entire filter (contiguous [C][K] F32) once per
    // thread when the host selected preload mode.  Stride 2 keeps the raw
    // F32 filter and converts the current channel row directly to F16.
    if (kp->filter_preload) {
        const uint32_t fb = kp->filter_bytes;
        dma_queue_push(q, dma_make_data(flt, rctx->data_filter), fb, fb, fb, 1);
        dma_queue_pop(q);
        if (stride == 1u) {
            const uint32_t nfl = fb / 4u;
            for (uint32_t i = 0; i < nfl; i += 64u) {
                HVX_Vector v0 = *(const HVX_Vector *) (flt + i);
                HVX_Vector v1 = *(const HVX_Vector *) (flt + i + 32u);
                dw_round_f16x2(&v0, &v1);
                *(HVX_Vector *) (flt + i) = v0;
                *(HVX_Vector *) (flt + i + 32u) = v1;
            }
        }
    }

    // Task grid: (channel, output tile).  Contiguous task ranges per thread.
    const uint32_t ntiles = (kp->ow + kp->tile_out - 1u) / kp->tile_out;
    const uint64_t total_tasks64 = (uint64_t) kp->channels * (uint64_t) ntiles;
    const uint32_t total_tasks = (uint32_t) total_tasks64;
    const uint32_t task_begin = (uint32_t) (((uint64_t) total_tasks * ith) / kp->n_threads);
    const uint32_t task_end   = (uint32_t) (((uint64_t) total_tasks * (ith + 1u)) / kp->n_threads);
    if (task_begin >= task_end) {
        return;
    }

    const uint32_t x1_lane = (kp->ow - 1u) & 31u;
    uint32_t mask_words[32] __attribute__((aligned(128)));
    for (uint32_t i = 0; i < 32u; i++) {
        mask_words[i] = (i == x1_lane) ? 0xFFFFFFFFu : 0u;
    }
    const HVX_Vector vmask = *(const HVX_Vector *) mask_words;
    const HVX_Vector vzero = hvx_vec_splat_f32(0.0f);

    float fvals[32] __attribute__((aligned(128)));
    uint16_t f16w[64] __attribute__((aligned(128)));
    uint32_t fwords[8] __attribute__((aligned(128))) = {0};
    uint32_t cur_c = 0xFFFFFFFFu;

    for (uint32_t task = task_begin; task < task_end; task++) {
        const uint32_t c = task / ntiles;
        const uint32_t tile = task - c * ntiles;
        const uint32_t t0 = tile * kp->tile_out;
        const uint32_t nout = MIN(kp->tile_out, kp->ow - t0);
        const uint32_t nout_r = (nout + 31u) & ~31u;

        // (Re)load the filter row for this channel.
        if (cur_c == 0xFFFFFFFFu || (c != cur_c && kp->filter_ch_stride != 0u)) {
            cur_c = c;
            const uint32_t f_off_floats = (kp->filter_preload && kp->filter_ch_stride)
                ? (uint32_t) (((uint64_t) c * kp->filter_ch_stride) / 4u)
                : 0u;
            if (!kp->filter_preload) {
                const dma_addr_t faddr = rctx->data_filter +
                    (dma_addr_t) (kp->filter_ch_stride ? (uint64_t) c * kp->filter_ch_stride : 0u);
                const uint32_t fb = K * 4u;
                dma_queue_push(q, dma_make_data(flt, faddr), fb, fb, fb, 1);
                dma_queue_pop(q);
            }
            if (stride == 1u) {
                if (!kp->filter_preload) {
                    HVX_Vector v0 = *(const HVX_Vector *) flt;
                    HVX_Vector v1 = *(const HVX_Vector *) (flt + 32u);
                    dw_round_f16x2(&v0, &v1);
                    *(HVX_Vector *) flt = v0;
                    *(HVX_Vector *) (flt + 32u) = v1;
                }
                const HVX_Vector fv = dw_load_f32_any(flt, f_off_floats);
                hvx_vec_store_u(fvals, 128, fv);
            } else {
                dwconv1d_f32_to_f16((uint8_t *) f16w, (const uint8_t *) (flt + f_off_floats), 64u);
                for (uint32_t j = 0; j < 8u; j++) {
                    const uint32_t idx = 2u * j;
                    uint32_t w = 0;
                    if (idx < K) {
                        w = (uint32_t) f16w[idx];
                        if (idx + 1u < K) {
                            w |= ((uint32_t) f16w[idx + 1u]) << 16;
                        }
                    }
                    fwords[j] = w;
                }
            }
        }

        // Stage the input span (zero halo, or edge-replicated for pad_mode 1).
        dwconv1d_stage_input(q, raw, out, raw_floats, t0, nout_r, c, rctx, kp);

        if (stride == 1u) {
            // Round the staged span through FP16 (identical to the im2col
            // conversion).
            for (uint32_t i = 0; i < raw_floats; i += 64u) {
                HVX_Vector v0 = *(const HVX_Vector *) (raw + i);
                HVX_Vector v1 = *(const HVX_Vector *) (raw + i + 32u);
                dw_round_f16x2(&v0, &v1);
                *(HVX_Vector *) (xq + i) = v0;
                *(HVX_Vector *) (xq + i + 32u) = v1;
            }

            const uint32_t special_t = kp->ow - 1u;
            const bool special_channel = (kp->x1_mode == 1u) ||
                                         (kp->x1_mode == 2u && c == kp->channels - 1u);
            for (uint32_t ib = 0; ib < nout_r; ib += 32u) {
                const HVX_Vector r0 = dw_pair(xe, xo, stride, K,  0u,  1u, ib, fvals, vzero);
                const HVX_Vector r1 = dw_pair(xe, xo, stride, K,  2u,  3u, ib, fvals, vzero);
                const HVX_Vector r2 = dw_pair(xe, xo, stride, K,  4u,  5u, ib, fvals, vzero);
                const HVX_Vector r3 = dw_pair(xe, xo, stride, K,  6u,  7u, ib, fvals, vzero);
                const HVX_Vector r4 = dw_pair(xe, xo, stride, K,  8u,  9u, ib, fvals, vzero);
                const HVX_Vector r5 = dw_pair(xe, xo, stride, K, 10u, 11u, ib, fvals, vzero);
                const HVX_Vector r6 = dw_pair(xe, xo, stride, K, 12u, 13u, ib, fvals, vzero);
                const HVX_Vector r7 = dw_pair(xe, xo, stride, K, 14u, 15u, ib, fvals, vzero);

                const HVX_Vector u0 = dw_sf_add(r0, r1);
                const HVX_Vector u1 = dw_sf_add(r2, r3);
                const HVX_Vector u2 = dw_sf_add(r4, r5);
                const HVX_Vector u3 = dw_sf_add(r6, r7);

                // Paired-row reduction (reduce_sum_f32x2) tree.
                HVX_Vector res = dw_sf_add(dw_sf_add(u0, u2), dw_sf_add(u1, u3));
                res = dw_sf_add(res, vzero);

                if (special_channel) {
                    const uint32_t blk_t0 = t0 + ib;
                    if (special_t >= blk_t0 && special_t < blk_t0 + 32u) {
                        // Unpaired-row reduction (reduce_sum_f32) tree.
                        HVX_Vector x1 = dw_sf_add(dw_sf_add(u0, u1), dw_sf_add(u2, u3));
                        x1 = dw_sf_add(x1, vzero);
                        const HVX_Vector diff = Q6_V_vxor_VV(x1, res);
                        res = Q6_V_vxor_VV(res, Q6_V_vand_VV(diff, vmask));
                    }
                }
                *(HVX_Vector *) (out + ib) = res;
            }
        } else {
            uint16_t * const x16 = (uint16_t *) xq;
            dwconv1d_f32_to_f16((uint8_t *) x16, (const uint8_t *) raw, raw_floats);

            const uint32_t special_t = kp->ow - 1u;
            const uint32_t special_channel = (uint32_t) ((kp->x1_mode == 1u) ||
                                         (kp->x1_mode == 2u && c == kp->channels - 1u));
            dwconv1d_stride2_tile(x16, out, K, nout_r, t0, special_t, special_channel,
                                  fwords, mask_words);
        }

        {
            const uint32_t obytes = nout * 4u;
            const dma_addr_t daddr = rctx->data_dst + (dma_addr_t) c * kp->out_ch_stride +
                                     (dma_addr_t) t0 * 4u;
            dma_queue_push(q, dma_make_data(daddr, out), obytes, obytes, obytes, 1);
            dma_queue_pop(q);
        }
    }
    dma_queue_flush(q);
}

int op_dwconv1d(struct htp_ops_context * octx) {
    if (__HVX_ARCH__ < 79) {
        return HTP_STATUS_NO_SUPPORT;
    }
    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * src1 = octx->src[1];
    const struct htp_tensor * dst  = octx->dst;

    if (!src0 || !src1 || !dst) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    if (src0->type != HTP_TYPE_F32 || src1->type != HTP_TYPE_F32 || dst->type != HTP_TYPE_F32) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (src0->data == 0 || src1->data == 0 || dst->data == 0) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const struct htp_dwconv1d_kernel_params * kp =
        (const struct htp_dwconv1d_kernel_params *) octx->kernel_params;

    if (kp->n_threads == 0 || kp->kernel == 0 || kp->kernel > HTP_DWCONV1D_MAX_KERNEL ||
        kp->iw == 0 || kp->ow == 0 || kp->channels == 0 ||
        (kp->stride != 1u && kp->stride != 2u) || kp->pad_mode > 1u ||
        kp->tile_out == 0 || (kp->tile_out & 31u) != 0 || kp->x1_mode > 2u ||
        kp->filter_preload > 1u) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    if ((kp->x_ch_stride & 3u) != 0u || (kp->filter_ch_stride & 3u) != 0u || (kp->out_ch_stride & 3u) != 0u) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    if ((uint64_t) kp->x_ch_stride < (uint64_t) kp->iw * 4u || kp->x_ch_stride > HTP_DWCONV1D_DMA_MAX_24B ||
        (uint64_t) kp->out_ch_stride < (uint64_t) kp->ow * 4u || kp->out_ch_stride > HTP_DWCONV1D_DMA_MAX_24B) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    if (kp->filter_ch_stride != 0u && (uint64_t) kp->filter_ch_stride < (uint64_t) kp->kernel * 4u) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    if (kp->filter_preload) {
        if ((kp->filter_bytes & 3u) != 0u || kp->filter_bytes == 0u || kp->filter_bytes > HTP_DWCONV1D_DMA_MAX_24B) {
            return HTP_STATUS_INVAL_PARAMS;
        }
        const uint64_t min_fb = (kp->filter_ch_stride == 0u)
            ? ((uint64_t) kp->kernel * 4u)
            : ((uint64_t) (kp->channels - 1u) * (uint64_t) kp->filter_ch_stride + (uint64_t) kp->kernel * 4u);
        if ((uint64_t) kp->filter_bytes < min_fb ||
            (src1->size > 0 && (uint64_t) kp->filter_bytes > (uint64_t) src1->size)) {
            return HTP_STATUS_INVAL_PARAMS;
        }
    }

    const uint64_t ntiles64 = ((uint64_t) kp->ow + (uint64_t) kp->tile_out - 1u) / (uint64_t) kp->tile_out;
    const uint64_t total_tasks64 = (uint64_t) kp->channels * ntiles64;
    if (total_tasks64 == 0 || total_tasks64 > UINT32_MAX) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    if (!htp_ops_context_set_n_threads(octx, kp->n_threads)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    struct htp_dwconv1d_vtcm_layout L;
    htp_dwconv1d_vtcm_layout_build(kp, &L);
    if ((uint64_t) kp->vtcm_per_thread < (uint64_t) L.total) {
        FARF(ERROR, "dwconv1d : vtcm_per_thread %u < layout %zu\n", kp->vtcm_per_thread, L.total);
        return HTP_STATUS_INVAL_PARAMS;
    }
    const uint64_t vtcm_avail = (uint64_t) octx->ctx->vtcm_size;
    const uint64_t vtcm_need  = (uint64_t) kp->vtcm_per_thread * (uint64_t) kp->n_threads;
    if ((uint64_t) kp->vtcm_bytes > vtcm_avail || vtcm_need > vtcm_avail) {
        FARF(ERROR, "dwconv1d : VTCM %zu < needed %llu\n", octx->ctx->vtcm_size, (unsigned long long) vtcm_need);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    struct htp_dwconv1d_context rctx = {
        .octx        = octx,
        .kparams     = kp,
        .data_x      = (dma_addr_t) src0->data,
        .data_filter = (dma_addr_t) src1->data,
        .data_dst    = (dma_addr_t) dst->data,
    };

    work_queue_run(octx->ctx->work_queue, dwconv1d_thread, &rctx, octx->n_threads);

    octx->status = HTP_STATUS_OK;
    return HTP_STATUS_OK;
}
