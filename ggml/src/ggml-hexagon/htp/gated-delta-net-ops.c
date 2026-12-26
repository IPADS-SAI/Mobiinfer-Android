#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>
#include <HAP_farf.h>

#include "hvx-base.h"
#include "hvx-copy.h"
#include "hvx-reduce.h"
#include "hvx-exp.h"
#include "hvx-norm.h"
#include "dma-queue.h"
#include "ggml-common.h"
#include "htp-ctx.h"
#include "htp-tensor.h"
#include "htp-vtcm.h"
#include "hmx-utils.h"
#include "hmx-fa-kernels.h"
#include "hmx-queue.h"
#include "gated-delta-net-ops.h"

#ifndef MIN
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#endif

// Per-thread VTCM scratchpad for multi-token FP32 WY verify/decode (S_v == 128, B <= 8):
//   W[16][4]    ( 8192 B): normalized K[0..B-1] and Q[0..B-1]
//   M[16][4]    ( 8192 B): Pass-1 products S0*K and S0*Q
//   tmp[64]     ( 8192 B): 2-col x 32-row reduction buffer
#define GDN_WY_MAX_BLOCK     8u
#define GDN_WY_SCRATCH_BYTES 24576u

struct htp_gdn_context {
    struct htp_ops_context * octx;
    const struct htp_gdn_kernel_params * kparams;
    struct htp_gdn_vtcm_layout layout;
    uint8_t * vtcm_base;
    uint32_t row_start;
    uint32_t nrows;
    uint32_t dma_snap_max;
    size_t   dma_snap_stride;
    size_t   wy_scratch_off;
    size_t   state_f16_aligned;
    size_t   snap_slot_aligned;
    dma_addr_t state_in_dma_base;
    dma_addr_t state_out_dma_base;
    dma_addr_t snap_out_dma_base;
    bool     state_in_is_f16;
    bool     snap_out_is_f16;
    bool     wy_enabled;
};

static inline void gdn_convert_f32_to_f16_clamped_a(uint8_t * restrict dst_f16, const float * restrict src_f32, uint32_t n) {
    assert(((uintptr_t) dst_f16 & 127u) == 0);
    assert(((uintptr_t) src_f32 & 127u) == 0);
    const HVX_Vector vmin = hvx_vec_splat_f32(-65504.0f);
    const HVX_Vector vmax = hvx_vec_splat_f32( 65504.0f);
    const HVX_Vector * restrict sv = (const HVX_Vector *) src_f32;
    HVX_Vector * restrict dv = (HVX_Vector *) dst_f16;
    const uint32_t nvec = n / 64u;
    const uint32_t nrem = n % 64u;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector v0 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(sv[2 * i + 0], vmin), vmax);
        HVX_Vector v1 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(sv[2 * i + 1], vmin), vmax);
        dv[i] = hvx_vec_f32_to_f16(v0, v1);
    }
    if (nrem) {
        HVX_Vector v0 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(sv[2 * nvec + 0], vmin), vmax);
        HVX_Vector v1 = (nrem > 32u) ? Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(sv[2 * nvec + 1], vmin), vmax) : Q6_V_vzero();
        HVX_Vector vh = hvx_vec_f32_to_f16(v0, v1);
        hvx_vec_store_a((void *) &dv[nvec], nrem * sizeof(__fp16), vh);
    }
}

static inline void gdn_convert_f32_to_f16_clamped_ua(uint8_t * restrict dst_f16, const float * restrict src_f32, uint32_t n) {
    assert(((uintptr_t) src_f32 & 127u) == 0);
    const HVX_Vector vmin = hvx_vec_splat_f32(-65504.0f);
    const HVX_Vector vmax = hvx_vec_splat_f32( 65504.0f);
    const HVX_Vector * restrict sv = (const HVX_Vector *) src_f32;
    HVX_UVector * restrict dv = (HVX_UVector *) dst_f16;
    const uint32_t nvec = n / 64u;
    const uint32_t nrem = n % 64u;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector v0 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(sv[2 * i + 0], vmin), vmax);
        HVX_Vector v1 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(sv[2 * i + 1], vmin), vmax);
        dv[i] = hvx_vec_f32_to_f16(v0, v1);
    }
    if (nrem) {
        HVX_Vector v0 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(sv[2 * nvec + 0], vmin), vmax);
        HVX_Vector v1 = (nrem > 32u) ? Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(sv[2 * nvec + 1], vmin), vmax) : Q6_V_vzero();
        HVX_Vector vh = hvx_vec_f32_to_f16(v0, v1);
        hvx_vec_store_u((void *) &dv[nvec], nrem * sizeof(__fp16), vh);
    }
}

// In-place F16 -> F32 upcast within a single 128B-aligned VTCM state scratchpad.
// Caller places src_f16 at (uint8_t *) dst_f32 + (state_aligned - state_f16_aligned),
// which guarantees strictly non-overlapping forward expansion for all n >= 1.
static inline void gdn_convert_f16_to_f32_inplace_a(float * dst_f32, const uint8_t * src_f16, uint32_t n) {
    assert(((uintptr_t) dst_f32 & 127u) == 0);
    assert(((uintptr_t) src_f16 & 127u) == 0);
    const HVX_Vector * vsrc = (const HVX_Vector *) src_f16;
    HVX_Vector * vdst       = (HVX_Vector *) dst_f32;
    const uint32_t nvec = n / 64u;
    const uint32_t nrem = n % 64u;
    for (uint32_t i = 0; i < nvec; ++i) {
        const HVX_Vector vh = vsrc[i];
        const HVX_VectorPair p = hvx_vec_f16_to_f32(vh);
        vdst[2 * i + 0] = Q6_V_lo_W(p);
        vdst[2 * i + 1] = Q6_V_hi_W(p);
    }
    if (nrem) {
        const HVX_Vector vh = vsrc[nvec];
        const HVX_VectorPair p = hvx_vec_f16_to_f32(vh);
        uint32_t out_i = 2u * nvec;
        uint32_t rem   = nrem;
        if (rem >= 32u) {
            vdst[out_i++] = Q6_V_lo_W(p);
            rem -= 32u;
            if (rem > 0u) {
                hvx_vec_store_a((void *) &vdst[out_i], rem * sizeof(float), Q6_V_hi_W(p));
            }
        } else {
            hvx_vec_store_a((void *) &vdst[out_i], rem * sizeof(float), Q6_V_lo_W(p));
        }
    }
}

static inline void gdn_convert_f16_to_f32_ua(float * dst_f32, const uint8_t * src_f16, uint32_t n) {
    assert(((uintptr_t) dst_f32 & 127u) == 0);
    const HVX_UVector * vsrc = (const HVX_UVector *) src_f16;
    HVX_Vector * vdst        = (HVX_Vector *) dst_f32;
    const uint32_t nvec = n / 64u;
    const uint32_t nrem = n % 64u;
    for (uint32_t i = 0; i < nvec; ++i) {
        const HVX_Vector vh = vsrc[i];
        const HVX_VectorPair p = hvx_vec_f16_to_f32(vh);
        vdst[2 * i + 0] = Q6_V_lo_W(p);
        vdst[2 * i + 1] = Q6_V_hi_W(p);
    }
    if (nrem) {
        const HVX_Vector vh = vsrc[nvec];
        const HVX_VectorPair p = hvx_vec_f16_to_f32(vh);
        uint32_t out_i = 2u * nvec;
        uint32_t rem   = nrem;
        if (rem >= 32u) {
            vdst[out_i++] = Q6_V_lo_W(p);
            rem -= 32u;
            if (rem > 0u) {
                hvx_vec_store_a((void *) &vdst[out_i], rem * sizeof(float), Q6_V_hi_W(p));
            }
        } else {
            hvx_vec_store_a((void *) &vdst[out_i], rem * sizeof(float), Q6_V_lo_W(p));
        }
    }
}

static inline void gdn_dma_push_state_in(
    dma_queue * dma_q,
    float * dst_s_work,
    const struct htp_gdn_context * gctx,
    uint32_t piv1,
    uint32_t piv3
) {
    const uint32_t S_v              = gctx->kparams->S_v;
    const uint32_t state_seq_stride = gctx->kparams->state_seq_stride;
    const uint64_t head_elems       = (uint64_t) piv3 * state_seq_stride + (uint64_t) piv1 * S_v * S_v;
    if (gctx->state_in_is_f16) {
        const size_t f16_in_off = gctx->layout.state_aligned - gctx->state_f16_aligned;
        const dma_addr_t ps_in  = gctx->state_in_dma_base + head_elems * sizeof(__fp16);
        const uint32_t   nbytes = S_v * S_v * sizeof(__fp16);
        dma_queue_push(dma_q, dma_make_data((uint8_t *) dst_s_work + f16_in_off, ps_in),
                       nbytes, nbytes, nbytes, 1u);
    } else {
        const dma_addr_t ps_in  = gctx->state_in_dma_base + head_elems * sizeof(float);
        const uint32_t   nbytes = S_v * S_v * sizeof(float);
        dma_queue_push(dma_q, dma_make_data(dst_s_work, ps_in),
                       nbytes, nbytes, nbytes, 1u);
    }
}

static inline HVX_Vector gdn_mul_dot_f32(float * restrict dst, const HVX_Vector * restrict mul, const HVX_Vector * restrict dot, uint32_t n) {
    HVX_Vector acc = Q6_V_vzero();
    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vd   = hvx_vmemu(dst + i * epv);
        HVX_Vector vm   = mul[i];
        HVX_Vector vdot = dot[i];
        HVX_Vector out  = hvx_vec_mul_f32_f32(vd, vm);
        hvx_vmemu(dst + i * epv) = out;
        acc = hvx_vec_add_f32_f32(acc, hvx_vec_mul_f32_f32(out, vdot));
    }

    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_Vector vm = mul[nvec];
        HVX_Vector vdot = dot[nvec];
        HVX_VectorPred mask = Q6_Q_vsetq2_R(nloe * sizeof(float));
        HVX_Vector zero = Q6_V_vzero();

        HVX_Vector out = hvx_vec_mul_f32_f32(hvx_vmemu(dst + off), vm);
        hvx_vec_store_u(dst + off, nloe * sizeof(float), out);
        acc = hvx_vec_add_f32_f32(acc, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out, vdot), zero));
    }

    return hvx_vec_reduce_sum_f32(acc);
}

static inline HVX_Vector gdn_mul_scalar_dot_f32(float * restrict dst, HVX_Vector vmul, const HVX_Vector * restrict dot, uint32_t n) {
    HVX_Vector acc = Q6_V_vzero();
    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vd   = hvx_vmemu(dst + i * epv);
        HVX_Vector vdot = dot[i];
        HVX_Vector out  = hvx_vec_mul_f32_f32(vd, vmul);
        hvx_vmemu(dst + i * epv) = out;
        acc = hvx_vec_add_f32_f32(acc, hvx_vec_mul_f32_f32(out, vdot));
    }

    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_Vector vdot = dot[nvec];
        HVX_VectorPred mask = Q6_Q_vsetq2_R(nloe * sizeof(float));
        HVX_Vector zero = Q6_V_vzero();

        HVX_Vector out = hvx_vec_mul_f32_f32(hvx_vmemu(dst + off), vmul);
        hvx_vec_store_u(dst + off, nloe * sizeof(float), out);
        acc = hvx_vec_add_f32_f32(acc, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out, vdot), zero));
    }

    return hvx_vec_reduce_sum_f32(acc);
}

static inline HVX_Vector gdn_add_scaled_dot_f32(float * restrict dst, const HVX_Vector * restrict src,
        HVX_Vector vscale, const HVX_Vector * restrict dot, uint32_t n) {
    HVX_Vector acc = Q6_V_vzero();
    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vd   = hvx_vmemu(dst + i * epv);
        HVX_Vector vs   = src[i];
        HVX_Vector vdot = dot[i];
        HVX_Vector out  = hvx_vec_add_f32_f32(vd, hvx_vec_mul_f32_f32(vs, vscale));
        hvx_vmemu(dst + i * epv) = out;
        acc = hvx_vec_add_f32_f32(acc, hvx_vec_mul_f32_f32(out, vdot));
    }

    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_Vector vs   = src[nvec];
        HVX_Vector vdot = dot[nvec];
        HVX_VectorPred mask = Q6_Q_vsetq2_R(nloe * sizeof(float));
        HVX_Vector zero = Q6_V_vzero();

        HVX_Vector out = hvx_vec_add_f32_f32(hvx_vmemu(dst + off), hvx_vec_mul_f32_f32(vs, vscale));
        hvx_vec_store_u(dst + off, nloe * sizeof(float), out);
        acc = hvx_vec_add_f32_f32(acc, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out, vdot), zero));
    }

    return hvx_vec_reduce_sum_f32(acc);
}

static inline HVX_Vector gdn_mul_dot4_f32(float * restrict dst0, float * restrict dst1,
        float * restrict dst2, float * restrict dst3,
        const HVX_Vector * restrict mul, const HVX_Vector * restrict dot, uint32_t n) {
    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector acc1 = Q6_V_vzero();
    HVX_Vector acc2 = Q6_V_vzero();
    HVX_Vector acc3 = Q6_V_vzero();

    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vm   = mul[i];
        HVX_Vector vdot = dot[i];

        HVX_Vector out0 = hvx_vec_mul_f32_f32(hvx_vmemu(dst0 + i * epv), vm);
        HVX_Vector out1 = hvx_vec_mul_f32_f32(hvx_vmemu(dst1 + i * epv), vm);
        HVX_Vector out2 = hvx_vec_mul_f32_f32(hvx_vmemu(dst2 + i * epv), vm);
        HVX_Vector out3 = hvx_vec_mul_f32_f32(hvx_vmemu(dst3 + i * epv), vm);

        hvx_vmemu(dst0 + i * epv) = out0;
        hvx_vmemu(dst1 + i * epv) = out1;
        hvx_vmemu(dst2 + i * epv) = out2;
        hvx_vmemu(dst3 + i * epv) = out3;

        acc0 = hvx_vec_add_f32_f32(acc0, hvx_vec_mul_f32_f32(out0, vdot));
        acc1 = hvx_vec_add_f32_f32(acc1, hvx_vec_mul_f32_f32(out1, vdot));
        acc2 = hvx_vec_add_f32_f32(acc2, hvx_vec_mul_f32_f32(out2, vdot));
        acc3 = hvx_vec_add_f32_f32(acc3, hvx_vec_mul_f32_f32(out3, vdot));
    }

    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_Vector vm = mul[nvec];
        HVX_Vector vdot = dot[nvec];
        HVX_VectorPred mask = Q6_Q_vsetq2_R(nloe * sizeof(float));
        HVX_Vector zero = Q6_V_vzero();

        HVX_Vector out0 = hvx_vec_mul_f32_f32(hvx_vmemu(dst0 + off), vm);
        HVX_Vector out1 = hvx_vec_mul_f32_f32(hvx_vmemu(dst1 + off), vm);
        HVX_Vector out2 = hvx_vec_mul_f32_f32(hvx_vmemu(dst2 + off), vm);
        HVX_Vector out3 = hvx_vec_mul_f32_f32(hvx_vmemu(dst3 + off), vm);

        hvx_vec_store_u(dst0 + off, nloe * sizeof(float), out0);
        hvx_vec_store_u(dst1 + off, nloe * sizeof(float), out1);
        hvx_vec_store_u(dst2 + off, nloe * sizeof(float), out2);
        hvx_vec_store_u(dst3 + off, nloe * sizeof(float), out3);

        acc0 = hvx_vec_add_f32_f32(acc0, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out0, vdot), zero));
        acc1 = hvx_vec_add_f32_f32(acc1, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out1, vdot), zero));
        acc2 = hvx_vec_add_f32_f32(acc2, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out2, vdot), zero));
        acc3 = hvx_vec_add_f32_f32(acc3, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out3, vdot), zero));
    }

    HVX_Vector_x4 acc = { .v = { acc0, acc1, acc2, acc3 } };
    return hvx_vec_reduce_sum_f32x4(acc);
}

static inline HVX_Vector gdn_mul_scalar_dot4_f32(float * restrict dst0, float * restrict dst1,
        float * restrict dst2, float * restrict dst3,
        HVX_Vector vmul, const HVX_Vector * restrict dot, uint32_t n) {
    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector acc1 = Q6_V_vzero();
    HVX_Vector acc2 = Q6_V_vzero();
    HVX_Vector acc3 = Q6_V_vzero();

    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vdot = dot[i];

        HVX_Vector out0 = hvx_vec_mul_f32_f32(hvx_vmemu(dst0 + i * epv), vmul);
        HVX_Vector out1 = hvx_vec_mul_f32_f32(hvx_vmemu(dst1 + i * epv), vmul);
        HVX_Vector out2 = hvx_vec_mul_f32_f32(hvx_vmemu(dst2 + i * epv), vmul);
        HVX_Vector out3 = hvx_vec_mul_f32_f32(hvx_vmemu(dst3 + i * epv), vmul);

        hvx_vmemu(dst0 + i * epv) = out0;
        hvx_vmemu(dst1 + i * epv) = out1;
        hvx_vmemu(dst2 + i * epv) = out2;
        hvx_vmemu(dst3 + i * epv) = out3;

        acc0 = hvx_vec_add_f32_f32(acc0, hvx_vec_mul_f32_f32(out0, vdot));
        acc1 = hvx_vec_add_f32_f32(acc1, hvx_vec_mul_f32_f32(out1, vdot));
        acc2 = hvx_vec_add_f32_f32(acc2, hvx_vec_mul_f32_f32(out2, vdot));
        acc3 = hvx_vec_add_f32_f32(acc3, hvx_vec_mul_f32_f32(out3, vdot));
    }

    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_Vector vdot = dot[nvec];
        HVX_VectorPred mask = Q6_Q_vsetq2_R(nloe * sizeof(float));
        HVX_Vector zero = Q6_V_vzero();

        HVX_Vector out0 = hvx_vec_mul_f32_f32(hvx_vmemu(dst0 + off), vmul);
        HVX_Vector out1 = hvx_vec_mul_f32_f32(hvx_vmemu(dst1 + off), vmul);
        HVX_Vector out2 = hvx_vec_mul_f32_f32(hvx_vmemu(dst2 + off), vmul);
        HVX_Vector out3 = hvx_vec_mul_f32_f32(hvx_vmemu(dst3 + off), vmul);

        hvx_vec_store_u(dst0 + off, nloe * sizeof(float), out0);
        hvx_vec_store_u(dst1 + off, nloe * sizeof(float), out1);
        hvx_vec_store_u(dst2 + off, nloe * sizeof(float), out2);
        hvx_vec_store_u(dst3 + off, nloe * sizeof(float), out3);

        acc0 = hvx_vec_add_f32_f32(acc0, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out0, vdot), zero));
        acc1 = hvx_vec_add_f32_f32(acc1, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out1, vdot), zero));
        acc2 = hvx_vec_add_f32_f32(acc2, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out2, vdot), zero));
        acc3 = hvx_vec_add_f32_f32(acc3, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out3, vdot), zero));
    }

    HVX_Vector_x4 acc = { .v = { acc0, acc1, acc2, acc3 } };
    return hvx_vec_reduce_sum_f32x4(acc);
}

static inline HVX_Vector gdn_add_scaled_dot4_f32(float * restrict dst0, float * restrict dst1,
        float * restrict dst2, float * restrict dst3,
        const HVX_Vector * restrict src, const float * restrict scale,
        const HVX_Vector * restrict dot, uint32_t n) {
    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector acc1 = Q6_V_vzero();
    HVX_Vector acc2 = Q6_V_vzero();
    HVX_Vector acc3 = Q6_V_vzero();
    const HVX_Vector scale0 = hvx_vec_splat_f32(scale[0]);
    const HVX_Vector scale1 = hvx_vec_splat_f32(scale[1]);
    const HVX_Vector scale2 = hvx_vec_splat_f32(scale[2]);
    const HVX_Vector scale3 = hvx_vec_splat_f32(scale[3]);

    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vs   = src[i];
        HVX_Vector vdot = dot[i];

        HVX_Vector out0 = hvx_vec_add_f32_f32(hvx_vmemu(dst0 + i * epv), hvx_vec_mul_f32_f32(vs, scale0));
        HVX_Vector out1 = hvx_vec_add_f32_f32(hvx_vmemu(dst1 + i * epv), hvx_vec_mul_f32_f32(vs, scale1));
        HVX_Vector out2 = hvx_vec_add_f32_f32(hvx_vmemu(dst2 + i * epv), hvx_vec_mul_f32_f32(vs, scale2));
        HVX_Vector out3 = hvx_vec_add_f32_f32(hvx_vmemu(dst3 + i * epv), hvx_vec_mul_f32_f32(vs, scale3));

        hvx_vmemu(dst0 + i * epv) = out0;
        hvx_vmemu(dst1 + i * epv) = out1;
        hvx_vmemu(dst2 + i * epv) = out2;
        hvx_vmemu(dst3 + i * epv) = out3;

        acc0 = hvx_vec_add_f32_f32(acc0, hvx_vec_mul_f32_f32(out0, vdot));
        acc1 = hvx_vec_add_f32_f32(acc1, hvx_vec_mul_f32_f32(out1, vdot));
        acc2 = hvx_vec_add_f32_f32(acc2, hvx_vec_mul_f32_f32(out2, vdot));
        acc3 = hvx_vec_add_f32_f32(acc3, hvx_vec_mul_f32_f32(out3, vdot));
    }

    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_Vector vs   = src[nvec];
        HVX_Vector vdot = dot[nvec];
        HVX_VectorPred mask = Q6_Q_vsetq2_R(nloe * sizeof(float));
        HVX_Vector zero = Q6_V_vzero();

        HVX_Vector out0 = hvx_vec_add_f32_f32(hvx_vmemu(dst0 + off), hvx_vec_mul_f32_f32(vs, scale0));
        HVX_Vector out1 = hvx_vec_add_f32_f32(hvx_vmemu(dst1 + off), hvx_vec_mul_f32_f32(vs, scale1));
        HVX_Vector out2 = hvx_vec_add_f32_f32(hvx_vmemu(dst2 + off), hvx_vec_mul_f32_f32(vs, scale2));
        HVX_Vector out3 = hvx_vec_add_f32_f32(hvx_vmemu(dst3 + off), hvx_vec_mul_f32_f32(vs, scale3));

        hvx_vec_store_u(dst0 + off, nloe * sizeof(float), out0);
        hvx_vec_store_u(dst1 + off, nloe * sizeof(float), out1);
        hvx_vec_store_u(dst2 + off, nloe * sizeof(float), out2);
        hvx_vec_store_u(dst3 + off, nloe * sizeof(float), out3);

        acc0 = hvx_vec_add_f32_f32(acc0, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out0, vdot), zero));
        acc1 = hvx_vec_add_f32_f32(acc1, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out1, vdot), zero));
        acc2 = hvx_vec_add_f32_f32(acc2, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out2, vdot), zero));
        acc3 = hvx_vec_add_f32_f32(acc3, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out3, vdot), zero));
    }

    HVX_Vector_x4 acc = { .v = { acc0, acc1, acc2, acc3 } };
    return hvx_vec_reduce_sum_f32x4(acc);
}

static inline HVX_Vector gdn_mul_dot8_f32(float * restrict dst0, float * restrict dst1,
        float * restrict dst2, float * restrict dst3, float * restrict dst4,
        float * restrict dst5, float * restrict dst6, float * restrict dst7,
        const HVX_Vector * restrict mul, const HVX_Vector * restrict dot, uint32_t n) {
    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector acc1 = Q6_V_vzero();
    HVX_Vector acc2 = Q6_V_vzero();
    HVX_Vector acc3 = Q6_V_vzero();
    HVX_Vector acc4 = Q6_V_vzero();
    HVX_Vector acc5 = Q6_V_vzero();
    HVX_Vector acc6 = Q6_V_vzero();
    HVX_Vector acc7 = Q6_V_vzero();

    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vm   = mul[i];
        HVX_Vector vdot = dot[i];

        HVX_Vector out0 = hvx_vec_mul_f32_f32(hvx_vmemu(dst0 + i * epv), vm);
        HVX_Vector out1 = hvx_vec_mul_f32_f32(hvx_vmemu(dst1 + i * epv), vm);
        HVX_Vector out2 = hvx_vec_mul_f32_f32(hvx_vmemu(dst2 + i * epv), vm);
        HVX_Vector out3 = hvx_vec_mul_f32_f32(hvx_vmemu(dst3 + i * epv), vm);
        HVX_Vector out4 = hvx_vec_mul_f32_f32(hvx_vmemu(dst4 + i * epv), vm);
        HVX_Vector out5 = hvx_vec_mul_f32_f32(hvx_vmemu(dst5 + i * epv), vm);
        HVX_Vector out6 = hvx_vec_mul_f32_f32(hvx_vmemu(dst6 + i * epv), vm);
        HVX_Vector out7 = hvx_vec_mul_f32_f32(hvx_vmemu(dst7 + i * epv), vm);

        hvx_vmemu(dst0 + i * epv) = out0;
        hvx_vmemu(dst1 + i * epv) = out1;
        hvx_vmemu(dst2 + i * epv) = out2;
        hvx_vmemu(dst3 + i * epv) = out3;
        hvx_vmemu(dst4 + i * epv) = out4;
        hvx_vmemu(dst5 + i * epv) = out5;
        hvx_vmemu(dst6 + i * epv) = out6;
        hvx_vmemu(dst7 + i * epv) = out7;

        acc0 = hvx_vec_add_f32_f32(acc0, hvx_vec_mul_f32_f32(out0, vdot));
        acc1 = hvx_vec_add_f32_f32(acc1, hvx_vec_mul_f32_f32(out1, vdot));
        acc2 = hvx_vec_add_f32_f32(acc2, hvx_vec_mul_f32_f32(out2, vdot));
        acc3 = hvx_vec_add_f32_f32(acc3, hvx_vec_mul_f32_f32(out3, vdot));
        acc4 = hvx_vec_add_f32_f32(acc4, hvx_vec_mul_f32_f32(out4, vdot));
        acc5 = hvx_vec_add_f32_f32(acc5, hvx_vec_mul_f32_f32(out5, vdot));
        acc6 = hvx_vec_add_f32_f32(acc6, hvx_vec_mul_f32_f32(out6, vdot));
        acc7 = hvx_vec_add_f32_f32(acc7, hvx_vec_mul_f32_f32(out7, vdot));
    }

    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_Vector vm = mul[nvec];
        HVX_Vector vdot = dot[nvec];
        HVX_VectorPred mask = Q6_Q_vsetq2_R(nloe * sizeof(float));
        HVX_Vector zero = Q6_V_vzero();

        HVX_Vector out0 = hvx_vec_mul_f32_f32(hvx_vmemu(dst0 + off), vm);
        HVX_Vector out1 = hvx_vec_mul_f32_f32(hvx_vmemu(dst1 + off), vm);
        HVX_Vector out2 = hvx_vec_mul_f32_f32(hvx_vmemu(dst2 + off), vm);
        HVX_Vector out3 = hvx_vec_mul_f32_f32(hvx_vmemu(dst3 + off), vm);
        HVX_Vector out4 = hvx_vec_mul_f32_f32(hvx_vmemu(dst4 + off), vm);
        HVX_Vector out5 = hvx_vec_mul_f32_f32(hvx_vmemu(dst5 + off), vm);
        HVX_Vector out6 = hvx_vec_mul_f32_f32(hvx_vmemu(dst6 + off), vm);
        HVX_Vector out7 = hvx_vec_mul_f32_f32(hvx_vmemu(dst7 + off), vm);

        hvx_vec_store_u(dst0 + off, nloe * sizeof(float), out0);
        hvx_vec_store_u(dst1 + off, nloe * sizeof(float), out1);
        hvx_vec_store_u(dst2 + off, nloe * sizeof(float), out2);
        hvx_vec_store_u(dst3 + off, nloe * sizeof(float), out3);
        hvx_vec_store_u(dst4 + off, nloe * sizeof(float), out4);
        hvx_vec_store_u(dst5 + off, nloe * sizeof(float), out5);
        hvx_vec_store_u(dst6 + off, nloe * sizeof(float), out6);
        hvx_vec_store_u(dst7 + off, nloe * sizeof(float), out7);

        acc0 = hvx_vec_add_f32_f32(acc0, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out0, vdot), zero));
        acc1 = hvx_vec_add_f32_f32(acc1, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out1, vdot), zero));
        acc2 = hvx_vec_add_f32_f32(acc2, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out2, vdot), zero));
        acc3 = hvx_vec_add_f32_f32(acc3, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out3, vdot), zero));
        acc4 = hvx_vec_add_f32_f32(acc4, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out4, vdot), zero));
        acc5 = hvx_vec_add_f32_f32(acc5, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out5, vdot), zero));
        acc6 = hvx_vec_add_f32_f32(acc6, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out6, vdot), zero));
        acc7 = hvx_vec_add_f32_f32(acc7, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out7, vdot), zero));
    }

    HVX_Vector_x4 accA = { .v = { acc0, acc1, acc2, acc3 } };
    HVX_Vector_x4 accB = { .v = { acc4, acc5, acc6, acc7 } };
    HVX_Vector rA = hvx_vec_reduce_sum_f32x4(accA);
    HVX_Vector rB = hvx_vec_reduce_sum_f32x4(accB);
    HVX_VectorPred q16 = Q6_Q_vsetq2_R(16);
    return Q6_V_vmux_QVV(q16, rA, Q6_V_vror_VR(rB, 128 - 16));
}

static inline HVX_Vector gdn_mul_scalar_dot8_f32(float * restrict dst0, float * restrict dst1,
        float * restrict dst2, float * restrict dst3, float * restrict dst4,
        float * restrict dst5, float * restrict dst6, float * restrict dst7,
        HVX_Vector vmul, const HVX_Vector * restrict dot, uint32_t n) {
    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector acc1 = Q6_V_vzero();
    HVX_Vector acc2 = Q6_V_vzero();
    HVX_Vector acc3 = Q6_V_vzero();
    HVX_Vector acc4 = Q6_V_vzero();
    HVX_Vector acc5 = Q6_V_vzero();
    HVX_Vector acc6 = Q6_V_vzero();
    HVX_Vector acc7 = Q6_V_vzero();

    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vdot = dot[i];

        HVX_Vector out0 = hvx_vec_mul_f32_f32(hvx_vmemu(dst0 + i * epv), vmul);
        HVX_Vector out1 = hvx_vec_mul_f32_f32(hvx_vmemu(dst1 + i * epv), vmul);
        HVX_Vector out2 = hvx_vec_mul_f32_f32(hvx_vmemu(dst2 + i * epv), vmul);
        HVX_Vector out3 = hvx_vec_mul_f32_f32(hvx_vmemu(dst3 + i * epv), vmul);
        HVX_Vector out4 = hvx_vec_mul_f32_f32(hvx_vmemu(dst4 + i * epv), vmul);
        HVX_Vector out5 = hvx_vec_mul_f32_f32(hvx_vmemu(dst5 + i * epv), vmul);
        HVX_Vector out6 = hvx_vec_mul_f32_f32(hvx_vmemu(dst6 + i * epv), vmul);
        HVX_Vector out7 = hvx_vec_mul_f32_f32(hvx_vmemu(dst7 + i * epv), vmul);

        hvx_vmemu(dst0 + i * epv) = out0;
        hvx_vmemu(dst1 + i * epv) = out1;
        hvx_vmemu(dst2 + i * epv) = out2;
        hvx_vmemu(dst3 + i * epv) = out3;
        hvx_vmemu(dst4 + i * epv) = out4;
        hvx_vmemu(dst5 + i * epv) = out5;
        hvx_vmemu(dst6 + i * epv) = out6;
        hvx_vmemu(dst7 + i * epv) = out7;

        acc0 = hvx_vec_add_f32_f32(acc0, hvx_vec_mul_f32_f32(out0, vdot));
        acc1 = hvx_vec_add_f32_f32(acc1, hvx_vec_mul_f32_f32(out1, vdot));
        acc2 = hvx_vec_add_f32_f32(acc2, hvx_vec_mul_f32_f32(out2, vdot));
        acc3 = hvx_vec_add_f32_f32(acc3, hvx_vec_mul_f32_f32(out3, vdot));
        acc4 = hvx_vec_add_f32_f32(acc4, hvx_vec_mul_f32_f32(out4, vdot));
        acc5 = hvx_vec_add_f32_f32(acc5, hvx_vec_mul_f32_f32(out5, vdot));
        acc6 = hvx_vec_add_f32_f32(acc6, hvx_vec_mul_f32_f32(out6, vdot));
        acc7 = hvx_vec_add_f32_f32(acc7, hvx_vec_mul_f32_f32(out7, vdot));
    }

    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_Vector vdot = dot[nvec];
        HVX_VectorPred mask = Q6_Q_vsetq2_R(nloe * sizeof(float));
        HVX_Vector zero = Q6_V_vzero();

        HVX_Vector out0 = hvx_vec_mul_f32_f32(hvx_vmemu(dst0 + off), vmul);
        HVX_Vector out1 = hvx_vec_mul_f32_f32(hvx_vmemu(dst1 + off), vmul);
        HVX_Vector out2 = hvx_vec_mul_f32_f32(hvx_vmemu(dst2 + off), vmul);
        HVX_Vector out3 = hvx_vec_mul_f32_f32(hvx_vmemu(dst3 + off), vmul);
        HVX_Vector out4 = hvx_vec_mul_f32_f32(hvx_vmemu(dst4 + off), vmul);
        HVX_Vector out5 = hvx_vec_mul_f32_f32(hvx_vmemu(dst5 + off), vmul);
        HVX_Vector out6 = hvx_vec_mul_f32_f32(hvx_vmemu(dst6 + off), vmul);
        HVX_Vector out7 = hvx_vec_mul_f32_f32(hvx_vmemu(dst7 + off), vmul);

        hvx_vec_store_u(dst0 + off, nloe * sizeof(float), out0);
        hvx_vec_store_u(dst1 + off, nloe * sizeof(float), out1);
        hvx_vec_store_u(dst2 + off, nloe * sizeof(float), out2);
        hvx_vec_store_u(dst3 + off, nloe * sizeof(float), out3);
        hvx_vec_store_u(dst4 + off, nloe * sizeof(float), out4);
        hvx_vec_store_u(dst5 + off, nloe * sizeof(float), out5);
        hvx_vec_store_u(dst6 + off, nloe * sizeof(float), out6);
        hvx_vec_store_u(dst7 + off, nloe * sizeof(float), out7);

        acc0 = hvx_vec_add_f32_f32(acc0, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out0, vdot), zero));
        acc1 = hvx_vec_add_f32_f32(acc1, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out1, vdot), zero));
        acc2 = hvx_vec_add_f32_f32(acc2, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out2, vdot), zero));
        acc3 = hvx_vec_add_f32_f32(acc3, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out3, vdot), zero));
        acc4 = hvx_vec_add_f32_f32(acc4, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out4, vdot), zero));
        acc5 = hvx_vec_add_f32_f32(acc5, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out5, vdot), zero));
        acc6 = hvx_vec_add_f32_f32(acc6, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out6, vdot), zero));
        acc7 = hvx_vec_add_f32_f32(acc7, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out7, vdot), zero));
    }

    HVX_Vector_x4 accA = { .v = { acc0, acc1, acc2, acc3 } };
    HVX_Vector_x4 accB = { .v = { acc4, acc5, acc6, acc7 } };
    HVX_Vector rA = hvx_vec_reduce_sum_f32x4(accA);
    HVX_Vector rB = hvx_vec_reduce_sum_f32x4(accB);
    HVX_VectorPred q16 = Q6_Q_vsetq2_R(16);
    return Q6_V_vmux_QVV(q16, rA, Q6_V_vror_VR(rB, 128 - 16));
}

static inline HVX_Vector gdn_add_scaled_dot8_f32(float * restrict dst0, float * restrict dst1,
        float * restrict dst2, float * restrict dst3, float * restrict dst4,
        float * restrict dst5, float * restrict dst6, float * restrict dst7,
        const HVX_Vector * restrict src, const float * restrict scale,
        const HVX_Vector * restrict dot, uint32_t n) {
    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector acc1 = Q6_V_vzero();
    HVX_Vector acc2 = Q6_V_vzero();
    HVX_Vector acc3 = Q6_V_vzero();
    HVX_Vector acc4 = Q6_V_vzero();
    HVX_Vector acc5 = Q6_V_vzero();
    HVX_Vector acc6 = Q6_V_vzero();
    HVX_Vector acc7 = Q6_V_vzero();
    const HVX_Vector scale0 = hvx_vec_splat_f32(scale[0]);
    const HVX_Vector scale1 = hvx_vec_splat_f32(scale[1]);
    const HVX_Vector scale2 = hvx_vec_splat_f32(scale[2]);
    const HVX_Vector scale3 = hvx_vec_splat_f32(scale[3]);
    const HVX_Vector scale4 = hvx_vec_splat_f32(scale[4]);
    const HVX_Vector scale5 = hvx_vec_splat_f32(scale[5]);
    const HVX_Vector scale6 = hvx_vec_splat_f32(scale[6]);
    const HVX_Vector scale7 = hvx_vec_splat_f32(scale[7]);

    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vs   = src[i];
        HVX_Vector vdot = dot[i];

        HVX_Vector out0 = hvx_vec_add_f32_f32(hvx_vmemu(dst0 + i * epv), hvx_vec_mul_f32_f32(vs, scale0));
        HVX_Vector out1 = hvx_vec_add_f32_f32(hvx_vmemu(dst1 + i * epv), hvx_vec_mul_f32_f32(vs, scale1));
        HVX_Vector out2 = hvx_vec_add_f32_f32(hvx_vmemu(dst2 + i * epv), hvx_vec_mul_f32_f32(vs, scale2));
        HVX_Vector out3 = hvx_vec_add_f32_f32(hvx_vmemu(dst3 + i * epv), hvx_vec_mul_f32_f32(vs, scale3));
        HVX_Vector out4 = hvx_vec_add_f32_f32(hvx_vmemu(dst4 + i * epv), hvx_vec_mul_f32_f32(vs, scale4));
        HVX_Vector out5 = hvx_vec_add_f32_f32(hvx_vmemu(dst5 + i * epv), hvx_vec_mul_f32_f32(vs, scale5));
        HVX_Vector out6 = hvx_vec_add_f32_f32(hvx_vmemu(dst6 + i * epv), hvx_vec_mul_f32_f32(vs, scale6));
        HVX_Vector out7 = hvx_vec_add_f32_f32(hvx_vmemu(dst7 + i * epv), hvx_vec_mul_f32_f32(vs, scale7));

        hvx_vmemu(dst0 + i * epv) = out0;
        hvx_vmemu(dst1 + i * epv) = out1;
        hvx_vmemu(dst2 + i * epv) = out2;
        hvx_vmemu(dst3 + i * epv) = out3;
        hvx_vmemu(dst4 + i * epv) = out4;
        hvx_vmemu(dst5 + i * epv) = out5;
        hvx_vmemu(dst6 + i * epv) = out6;
        hvx_vmemu(dst7 + i * epv) = out7;

        acc0 = hvx_vec_add_f32_f32(acc0, hvx_vec_mul_f32_f32(out0, vdot));
        acc1 = hvx_vec_add_f32_f32(acc1, hvx_vec_mul_f32_f32(out1, vdot));
        acc2 = hvx_vec_add_f32_f32(acc2, hvx_vec_mul_f32_f32(out2, vdot));
        acc3 = hvx_vec_add_f32_f32(acc3, hvx_vec_mul_f32_f32(out3, vdot));
        acc4 = hvx_vec_add_f32_f32(acc4, hvx_vec_mul_f32_f32(out4, vdot));
        acc5 = hvx_vec_add_f32_f32(acc5, hvx_vec_mul_f32_f32(out5, vdot));
        acc6 = hvx_vec_add_f32_f32(acc6, hvx_vec_mul_f32_f32(out6, vdot));
        acc7 = hvx_vec_add_f32_f32(acc7, hvx_vec_mul_f32_f32(out7, vdot));
    }

    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_Vector vs   = src[nvec];
        HVX_Vector vdot = dot[nvec];
        HVX_VectorPred mask = Q6_Q_vsetq2_R(nloe * sizeof(float));
        HVX_Vector zero = Q6_V_vzero();

        HVX_Vector out0 = hvx_vec_add_f32_f32(hvx_vmemu(dst0 + off), hvx_vec_mul_f32_f32(vs, scale0));
        HVX_Vector out1 = hvx_vec_add_f32_f32(hvx_vmemu(dst1 + off), hvx_vec_mul_f32_f32(vs, scale1));
        HVX_Vector out2 = hvx_vec_add_f32_f32(hvx_vmemu(dst2 + off), hvx_vec_mul_f32_f32(vs, scale2));
        HVX_Vector out3 = hvx_vec_add_f32_f32(hvx_vmemu(dst3 + off), hvx_vec_mul_f32_f32(vs, scale3));
        HVX_Vector out4 = hvx_vec_add_f32_f32(hvx_vmemu(dst4 + off), hvx_vec_mul_f32_f32(vs, scale4));
        HVX_Vector out5 = hvx_vec_add_f32_f32(hvx_vmemu(dst5 + off), hvx_vec_mul_f32_f32(vs, scale5));
        HVX_Vector out6 = hvx_vec_add_f32_f32(hvx_vmemu(dst6 + off), hvx_vec_mul_f32_f32(vs, scale6));
        HVX_Vector out7 = hvx_vec_add_f32_f32(hvx_vmemu(dst7 + off), hvx_vec_mul_f32_f32(vs, scale7));

        hvx_vec_store_u(dst0 + off, nloe * sizeof(float), out0);
        hvx_vec_store_u(dst1 + off, nloe * sizeof(float), out1);
        hvx_vec_store_u(dst2 + off, nloe * sizeof(float), out2);
        hvx_vec_store_u(dst3 + off, nloe * sizeof(float), out3);
        hvx_vec_store_u(dst4 + off, nloe * sizeof(float), out4);
        hvx_vec_store_u(dst5 + off, nloe * sizeof(float), out5);
        hvx_vec_store_u(dst6 + off, nloe * sizeof(float), out6);
        hvx_vec_store_u(dst7 + off, nloe * sizeof(float), out7);

        acc0 = hvx_vec_add_f32_f32(acc0, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out0, vdot), zero));
        acc1 = hvx_vec_add_f32_f32(acc1, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out1, vdot), zero));
        acc2 = hvx_vec_add_f32_f32(acc2, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out2, vdot), zero));
        acc3 = hvx_vec_add_f32_f32(acc3, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out3, vdot), zero));
        acc4 = hvx_vec_add_f32_f32(acc4, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out4, vdot), zero));
        acc5 = hvx_vec_add_f32_f32(acc5, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out5, vdot), zero));
        acc6 = hvx_vec_add_f32_f32(acc6, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out6, vdot), zero));
        acc7 = hvx_vec_add_f32_f32(acc7, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out7, vdot), zero));
    }

    HVX_Vector_x4 accA = { .v = { acc0, acc1, acc2, acc3 } };
    HVX_Vector_x4 accB = { .v = { acc4, acc5, acc6, acc7 } };
    HVX_Vector rA = hvx_vec_reduce_sum_f32x4(accA);
    HVX_Vector rB = hvx_vec_reduce_sum_f32x4(accB);
    HVX_VectorPred q16 = Q6_Q_vsetq2_R(16);
    return Q6_V_vmux_QVV(q16, rA, Q6_V_vror_VR(rB, 128 - 16));
}

static inline void gdn_step_kda_f32(
    float * restrict s_work,
    float * restrict attn_out,
    const float * restrict q_t,
    const float * restrict k_t,
    const float * restrict v_t,
    const float * restrict g_t,
    float beta_val,
    float scale,
    uint32_t S_v
) {
    const uint32_t epv  = 128 / sizeof(float);
    const uint32_t nvec = S_v / epv;
    const uint32_t nloe = S_v % epv;

    HVX_Vector vq[4];
    HVX_Vector vk[4];
    HVX_Vector vg[4];

    for (uint32_t i = 0; i < nvec; ++i) {
        vq[i] = hvx_vmemu(q_t + i * epv);
        vk[i] = hvx_vmemu(k_t + i * epv);
        vg[i] = hvx_vec_exp_f32(hvx_vmemu(g_t + i * epv));
    }
    if (nloe) {
        vq[nvec] = hvx_vmemu(q_t + nvec * epv);
        vk[nvec] = hvx_vmemu(k_t + nvec * epv);
        vg[nvec] = hvx_vec_exp_f32(hvx_vmemu(g_t + nvec * epv));
    }

    const HVX_Vector vbeta  = hvx_vec_splat_f32(beta_val);
    const HVX_Vector vscale = hvx_vec_splat_f32(scale);

    float delta[8] __attribute__((aligned(128)));

    uint32_t j = 0;
    for (; j + 8 <= S_v; j += 8) {
        float * row0 = s_work + (uint64_t) (j + 0) * S_v;
        float * row1 = s_work + (uint64_t) (j + 1) * S_v;
        float * row2 = s_work + (uint64_t) (j + 2) * S_v;
        float * row3 = s_work + (uint64_t) (j + 3) * S_v;
        float * row4 = s_work + (uint64_t) (j + 4) * S_v;
        float * row5 = s_work + (uint64_t) (j + 5) * S_v;
        float * row6 = s_work + (uint64_t) (j + 6) * S_v;
        float * row7 = s_work + (uint64_t) (j + 7) * S_v;

        HVX_Vector vsums = gdn_mul_dot8_f32(row0, row1, row2, row3, row4, row5, row6, row7,
                                            vg, vk, S_v);

        HVX_Vector vv_t   = hvx_vmemu(v_t + j);
        HVX_Vector diff   = hvx_vec_sub_f32_f32(vv_t, vsums);
        HVX_Vector vdelta = hvx_vec_mul_f32_f32(diff, vbeta);
        hvx_vec_store_u(delta, 8 * sizeof(float), vdelta);

        HVX_Vector vattn = gdn_add_scaled_dot8_f32(row0, row1, row2, row3, row4, row5, row6, row7,
                                                   vk, delta, vq, S_v);

        HVX_Vector res_attn = hvx_vec_mul_f32_f32(vattn, vscale);
        hvx_vec_store_u(attn_out + j, 8 * sizeof(float), res_attn);
    }
    for (; j + 4 <= S_v; j += 4) {
        float * row0 = s_work + (uint64_t) (j + 0) * S_v;
        float * row1 = s_work + (uint64_t) (j + 1) * S_v;
        float * row2 = s_work + (uint64_t) (j + 2) * S_v;
        float * row3 = s_work + (uint64_t) (j + 3) * S_v;

        HVX_Vector vsums = gdn_mul_dot4_f32(row0, row1, row2, row3, vg, vk, S_v);

        HVX_Vector vv_t   = hvx_vmemu(v_t + j);
        HVX_Vector diff   = hvx_vec_sub_f32_f32(vv_t, vsums);
        HVX_Vector vdelta = hvx_vec_mul_f32_f32(diff, vbeta);
        hvx_vec_store_u(delta, 4 * sizeof(float), vdelta);

        HVX_Vector vattn = gdn_add_scaled_dot4_f32(row0, row1, row2, row3, vk, delta, vq, S_v);

        HVX_Vector res_attn = hvx_vec_mul_f32_f32(vattn, vscale);
        hvx_vec_store_u(attn_out + j, 4 * sizeof(float), res_attn);
    }
    for (; j < S_v; ++j) {
        float * row = s_work + (uint64_t) j * S_v;
        HVX_Vector vsum = gdn_mul_dot_f32(row, vg, vk, S_v);
        HVX_Vector vv_t = hvx_vec_splat_f32(v_t[j]);
        HVX_Vector vdj  = hvx_vec_mul_f32_f32(hvx_vec_sub_f32_f32(vv_t, vsum), vbeta);
        HVX_Vector vres = gdn_add_scaled_dot_f32(row, vk, vdj, vq, S_v);
        attn_out[j] = hvx_vec_get_f32(hvx_vec_mul_f32_f32(vres, vscale));
    }
}

static __attribute__((noinline)) void gdn_step_scalar_128_rows_f32(
    float * restrict s_work,
    float * restrict attn_out,
    const HVX_Vector * restrict q_l1,
    const HVX_Vector * restrict k_l1,
    const HVX_Vector * restrict v_l1,
    HVX_Vector vgate,
    HVX_Vector vbeta,
    HVX_Vector vscale,
    uint8_t * restrict snap_f16_dst
) {
    if (snap_f16_dst) {
#if __HVX_ARCH__ == 79
        // On HVX v79, storing decayed rows back to VTCM/L1 s_work (2 KiB per 4-row
        // iteration) frees 16 state registers so 4-row snap runs with 0 loop0 spill
        // stores, 0 cur_qf32 reloads, and 0-ULP snap==nosnap parity (1.26x-1.49x faster
        // than 2-row snap on v79).
        const HVX_Vector vf16_max = hvx_vec_splat_f32(65504.0f);
        const HVX_Vector vf16_min = hvx_vec_splat_f32(-65504.0f);
        const HVX_Vector vk0 = k_l1[0];
        const HVX_Vector vk1 = k_l1[1];
        const HVX_Vector vk2 = k_l1[2];
        const HVX_Vector vk3 = k_l1[3];
        const HVX_Vector vq0 = q_l1[0];
        const HVX_Vector vq1 = q_l1[1];
        const HVX_Vector vq2 = q_l1[2];
        const HVX_Vector vq3 = q_l1[3];

        for (uint32_t j = 0u; j < 128u; j += 4u) {
            HVX_Vector * restrict row0 = (HVX_Vector *) (s_work + (uint64_t) (j + 0u) * 128u);
            HVX_Vector * restrict row1 = (HVX_Vector *) (s_work + (uint64_t) (j + 1u) * 128u);
            HVX_Vector * restrict row2 = (HVX_Vector *) (s_work + (uint64_t) (j + 2u) * 128u);
            HVX_Vector * restrict row3 = (HVX_Vector *) (s_work + (uint64_t) (j + 3u) * 128u);

            HVX_Vector r0 = hvx_vec_mul_f32_f32(row0[0], vgate);
            HVX_Vector r1 = hvx_vec_mul_f32_f32(row1[0], vgate);
            HVX_Vector r2 = hvx_vec_mul_f32_f32(row2[0], vgate);
            HVX_Vector r3 = hvx_vec_mul_f32_f32(row3[0], vgate);
            row0[0] = r0; row1[0] = r1; row2[0] = r2; row3[0] = r3;
            HVX_Vector acc0 = Q6_Vqf32_vmpy_VsfVsf(r0, vk0);
            HVX_Vector acc1 = Q6_Vqf32_vmpy_VsfVsf(r1, vk0);
            HVX_Vector acc2 = Q6_Vqf32_vmpy_VsfVsf(r2, vk0);
            HVX_Vector acc3 = Q6_Vqf32_vmpy_VsfVsf(r3, vk0);

            r0 = hvx_vec_mul_f32_f32(row0[1], vgate);
            r1 = hvx_vec_mul_f32_f32(row1[1], vgate);
            r2 = hvx_vec_mul_f32_f32(row2[1], vgate);
            r3 = hvx_vec_mul_f32_f32(row3[1], vgate);
            row0[1] = r0; row1[1] = r1; row2[1] = r2; row3[1] = r3;
            acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_Vqf32_vmpy_VsfVsf(r0, vk1));
            acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_Vqf32_vmpy_VsfVsf(r1, vk1));
            acc2 = Q6_Vqf32_vadd_Vqf32Vqf32(acc2, Q6_Vqf32_vmpy_VsfVsf(r2, vk1));
            acc3 = Q6_Vqf32_vadd_Vqf32Vqf32(acc3, Q6_Vqf32_vmpy_VsfVsf(r3, vk1));

            r0 = hvx_vec_mul_f32_f32(row0[2], vgate);
            r1 = hvx_vec_mul_f32_f32(row1[2], vgate);
            r2 = hvx_vec_mul_f32_f32(row2[2], vgate);
            r3 = hvx_vec_mul_f32_f32(row3[2], vgate);
            row0[2] = r0; row1[2] = r1; row2[2] = r2; row3[2] = r3;
            acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_Vqf32_vmpy_VsfVsf(r0, vk2));
            acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_Vqf32_vmpy_VsfVsf(r1, vk2));
            acc2 = Q6_Vqf32_vadd_Vqf32Vqf32(acc2, Q6_Vqf32_vmpy_VsfVsf(r2, vk2));
            acc3 = Q6_Vqf32_vadd_Vqf32Vqf32(acc3, Q6_Vqf32_vmpy_VsfVsf(r3, vk2));

            r0 = hvx_vec_mul_f32_f32(row0[3], vgate);
            r1 = hvx_vec_mul_f32_f32(row1[3], vgate);
            r2 = hvx_vec_mul_f32_f32(row2[3], vgate);
            r3 = hvx_vec_mul_f32_f32(row3[3], vgate);
            row0[3] = r0; row1[3] = r1; row2[3] = r2; row3[3] = r3;
            acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_Vqf32_vmpy_VsfVsf(r0, vk3));
            acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_Vqf32_vmpy_VsfVsf(r1, vk3));
            acc2 = Q6_Vqf32_vadd_Vqf32Vqf32(acc2, Q6_Vqf32_vmpy_VsfVsf(r2, vk3));
            acc3 = Q6_Vqf32_vadd_Vqf32Vqf32(acc3, Q6_Vqf32_vmpy_VsfVsf(r3, vk3));

            // Keep decayed rows in VTCM/L1 instead of letting GVN pin 16 vectors across reduce_sum/f32_to_f16.
            __asm__("" : "+r"(row0), "+r"(row1), "+r"(row2), "+r"(row3) : : "memory");

            HVX_Vector_x4 acc4 = { .v = {
                Q6_Vsf_equals_Vqf32(acc0), Q6_Vsf_equals_Vqf32(acc1),
                Q6_Vsf_equals_Vqf32(acc2), Q6_Vsf_equals_Vqf32(acc3)
            } };
            HVX_Vector vsums  = hvx_vec_reduce_sum_f32x4(acc4);
            HVX_Vector vv_j   = Q6_V_vror_VR(v_l1[j >> 5], (j & 31u) * sizeof(float));
            HVX_Vector vdelta = hvx_vec_mul_f32_f32(hvx_vec_sub_f32_f32(vv_j, vsums), vbeta);

            HVX_Vector d0 = hvx_vec_repl4(vdelta);
            HVX_Vector d1 = hvx_vec_repl4(Q6_V_vror_VR(vdelta, 4));
            HVX_Vector d2 = hvx_vec_repl4(Q6_V_vror_VR(vdelta, 8));
            HVX_Vector d3 = hvx_vec_repl4(Q6_V_vror_VR(vdelta, 12));

            uint8_t * snap_rows = snap_f16_dst + (uint64_t) j * 128u * sizeof(__fp16);
            HVX_Vector * restrict sn0 = (HVX_Vector *) (snap_rows + 0u * 128u * sizeof(__fp16));
            HVX_Vector * restrict sn1 = (HVX_Vector *) (snap_rows + 1u * 128u * sizeof(__fp16));
            HVX_Vector * restrict sn2 = (HVX_Vector *) (snap_rows + 2u * 128u * sizeof(__fp16));
            HVX_Vector * restrict sn3 = (HVX_Vector *) (snap_rows + 3u * 128u * sizeof(__fp16));

            #define GDN_SP_PAIR0(ROW, SN, D, ACC) do {                                           \
                HVX_Vector _a = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vk0, (D)), (ROW)[0])); \
                HVX_Vector _b = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vk1, (D)), (ROW)[1])); \
                (ROW)[0] = _a; (ROW)[1] = _b;                                                    \
                (ACC) = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(_a, vq0),                  \
                                                 Q6_Vqf32_vmpy_VsfVsf(_b, vq1));                 \
                (SN)[0] = hvx_vec_f32_to_f16(                                                    \
                    Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(_a, vf16_min), vf16_max),              \
                    Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(_b, vf16_min), vf16_max));             \
            } while (0)
            GDN_SP_PAIR0(row0, sn0, d0, acc0);
            GDN_SP_PAIR0(row1, sn1, d1, acc1);
            GDN_SP_PAIR0(row2, sn2, d2, acc2);
            GDN_SP_PAIR0(row3, sn3, d3, acc3);
            #undef GDN_SP_PAIR0

            #define GDN_SP_PAIR1(ROW, SN, D, ACC) do {                                           \
                HVX_Vector _a = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vk2, (D)), (ROW)[2])); \
                HVX_Vector _b = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vk3, (D)), (ROW)[3])); \
                (ROW)[2] = _a; (ROW)[3] = _b;                                                    \
                (ACC) = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32((ACC),                 \
                            Q6_Vqf32_vmpy_VsfVsf(_a, vq2)), Q6_Vqf32_vmpy_VsfVsf(_b, vq3));      \
                (SN)[1] = hvx_vec_f32_to_f16(                                                    \
                    Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(_a, vf16_min), vf16_max),              \
                    Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(_b, vf16_min), vf16_max));             \
            } while (0)
            GDN_SP_PAIR1(row0, sn0, d0, acc0);
            GDN_SP_PAIR1(row1, sn1, d1, acc1);
            GDN_SP_PAIR1(row2, sn2, d2, acc2);
            GDN_SP_PAIR1(row3, sn3, d3, acc3);
            #undef GDN_SP_PAIR1

            HVX_Vector_x4 oacc = { .v = {
                Q6_Vsf_equals_Vqf32(acc0), Q6_Vsf_equals_Vqf32(acc1),
                Q6_Vsf_equals_Vqf32(acc2), Q6_Vsf_equals_Vqf32(acc3)
            } };
            HVX_Vector vattn = hvx_vec_reduce_sum_f32x4(oacc);
            hvx_vec_store_u(attn_out + j, 4u * sizeof(float), hvx_vec_mul_f32_f32(vattn, vscale));
        }
#elif __HVX_ARCH__ < 79
        // On HVX v73/v75, keeping only vdelta (1 reg instead of d0..d3) and splatting
        // vf16_max/min in Pass 2 lets 1-pass 4-row snap run with 0 loop0 spill stores,
        // 0 cur_qf32 reloads, and 0-ULP snap==nosnap parity (1.43x faster than 2-row snap).
        const int32_t f16_max_bits = 0x477fe000;          //  65504.0f
        const int32_t f16_min_bits = (int32_t) 0xc77fe000; // -65504.0f

        for (uint32_t j = 0u; j < 128u; j += 4u) {
            HVX_Vector * restrict row0 = (HVX_Vector *) (s_work + (uint64_t) (j + 0u) * 128u);
            HVX_Vector * restrict row1 = (HVX_Vector *) (s_work + (uint64_t) (j + 1u) * 128u);
            HVX_Vector * restrict row2 = (HVX_Vector *) (s_work + (uint64_t) (j + 2u) * 128u);
            HVX_Vector * restrict row3 = (HVX_Vector *) (s_work + (uint64_t) (j + 3u) * 128u);

            HVX_Vector vk0  = k_l1[0];
            HVX_Vector r0_0 = hvx_vec_mul_f32_f32(row0[0], vgate);
            HVX_Vector r1_0 = hvx_vec_mul_f32_f32(row1[0], vgate);
            HVX_Vector r2_0 = hvx_vec_mul_f32_f32(row2[0], vgate);
            HVX_Vector r3_0 = hvx_vec_mul_f32_f32(row3[0], vgate);
            HVX_Vector acc0 = hvx_vec_mul_f32_f32(r0_0, vk0);
            HVX_Vector acc1 = hvx_vec_mul_f32_f32(r1_0, vk0);
            HVX_Vector acc2 = hvx_vec_mul_f32_f32(r2_0, vk0);
            HVX_Vector acc3 = hvx_vec_mul_f32_f32(r3_0, vk0);

            HVX_Vector vk1  = k_l1[1];
            HVX_Vector r0_1 = hvx_vec_mul_f32_f32(row0[1], vgate);
            HVX_Vector r1_1 = hvx_vec_mul_f32_f32(row1[1], vgate);
            HVX_Vector r2_1 = hvx_vec_mul_f32_f32(row2[1], vgate);
            HVX_Vector r3_1 = hvx_vec_mul_f32_f32(row3[1], vgate);
            acc0 = hvx_vec_add_f32_f32(acc0, hvx_vec_mul_f32_f32(r0_1, vk1));
            acc1 = hvx_vec_add_f32_f32(acc1, hvx_vec_mul_f32_f32(r1_1, vk1));
            acc2 = hvx_vec_add_f32_f32(acc2, hvx_vec_mul_f32_f32(r2_1, vk1));
            acc3 = hvx_vec_add_f32_f32(acc3, hvx_vec_mul_f32_f32(r3_1, vk1));

            HVX_Vector vk2  = k_l1[2];
            HVX_Vector r0_2 = hvx_vec_mul_f32_f32(row0[2], vgate);
            HVX_Vector r1_2 = hvx_vec_mul_f32_f32(row1[2], vgate);
            HVX_Vector r2_2 = hvx_vec_mul_f32_f32(row2[2], vgate);
            HVX_Vector r3_2 = hvx_vec_mul_f32_f32(row3[2], vgate);
            acc0 = hvx_vec_add_f32_f32(acc0, hvx_vec_mul_f32_f32(r0_2, vk2));
            acc1 = hvx_vec_add_f32_f32(acc1, hvx_vec_mul_f32_f32(r1_2, vk2));
            acc2 = hvx_vec_add_f32_f32(acc2, hvx_vec_mul_f32_f32(r2_2, vk2));
            acc3 = hvx_vec_add_f32_f32(acc3, hvx_vec_mul_f32_f32(r3_2, vk2));

            HVX_Vector vk3  = k_l1[3];
            HVX_Vector r0_3 = hvx_vec_mul_f32_f32(row0[3], vgate);
            HVX_Vector r1_3 = hvx_vec_mul_f32_f32(row1[3], vgate);
            HVX_Vector r2_3 = hvx_vec_mul_f32_f32(row2[3], vgate);
            HVX_Vector r3_3 = hvx_vec_mul_f32_f32(row3[3], vgate);
            acc0 = hvx_vec_add_f32_f32(acc0, hvx_vec_mul_f32_f32(r0_3, vk3));
            acc1 = hvx_vec_add_f32_f32(acc1, hvx_vec_mul_f32_f32(r1_3, vk3));
            acc2 = hvx_vec_add_f32_f32(acc2, hvx_vec_mul_f32_f32(r2_3, vk3));
            acc3 = hvx_vec_add_f32_f32(acc3, hvx_vec_mul_f32_f32(r3_3, vk3));

            HVX_Vector_x4 acc4 = { .v = { acc0, acc1, acc2, acc3 } };
            HVX_Vector vsums  = hvx_vec_reduce_sum_f32x4(acc4);
            HVX_Vector vv_j   = Q6_V_vror_VR(v_l1[j >> 5], (j & 31u) * sizeof(float));
            HVX_Vector vdelta = hvx_vec_mul_f32_f32(hvx_vec_sub_f32_f32(vv_j, vsums), vbeta);

            uint8_t * snap_rows = snap_f16_dst + (uint64_t) j * 128u * sizeof(__fp16);
            HVX_Vector * restrict sn0 = (HVX_Vector *) (snap_rows + 0u * 128u * sizeof(__fp16));
            HVX_Vector * restrict sn1 = (HVX_Vector *) (snap_rows + 1u * 128u * sizeof(__fp16));
            HVX_Vector * restrict sn2 = (HVX_Vector *) (snap_rows + 2u * 128u * sizeof(__fp16));
            HVX_Vector * restrict sn3 = (HVX_Vector *) (snap_rows + 3u * 128u * sizeof(__fp16));

            int32_t mx_b = f16_max_bits, mn_b = f16_min_bits;
            __asm__("" : "+r"(mx_b), "+r"(mn_b));
            const HVX_Vector vf16_max = Q6_V_vsplat_R(mx_b);
            const HVX_Vector vf16_min = Q6_V_vsplat_R(mn_b);

            vk0 = k_l1[0]; vk1 = k_l1[1];
            HVX_Vector vq0 = q_l1[0]; HVX_Vector vq1 = q_l1[1];
            #define GDN_SP_PAIR0(RA, RB, ROW, SN, DROT, ACC) do {                                \
                HVX_Vector _d = hvx_vec_repl4(Q6_V_vror_VR(vdelta, (DROT)));                     \
                HVX_Vector _a = hvx_vec_add_f32_f32((RA), hvx_vec_mul_f32_f32(vk0, _d));         \
                HVX_Vector _b = hvx_vec_add_f32_f32((RB), hvx_vec_mul_f32_f32(vk1, _d));         \
                (ROW)[0] = _a; (ROW)[1] = _b;                                                    \
                (ACC) = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(_a, vq0),                        \
                                            hvx_vec_mul_f32_f32(_b, vq1));                       \
                (SN)[0] = hvx_vec_f32_to_f16(                                                    \
                    Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(_a, vf16_min), vf16_max),              \
                    Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(_b, vf16_min), vf16_max));             \
            } while (0)
            GDN_SP_PAIR0(r0_0, r0_1, row0, sn0,  0, acc0);
            GDN_SP_PAIR0(r1_0, r1_1, row1, sn1,  4, acc1);
            GDN_SP_PAIR0(r2_0, r2_1, row2, sn2,  8, acc2);
            GDN_SP_PAIR0(r3_0, r3_1, row3, sn3, 12, acc3);
            #undef GDN_SP_PAIR0

            vk2 = k_l1[2]; vk3 = k_l1[3];
            HVX_Vector vq2 = q_l1[2]; HVX_Vector vq3 = q_l1[3];
            #define GDN_SP_PAIR1(RA, RB, ROW, SN, DROT, ACC) do {                                \
                HVX_Vector _d = hvx_vec_repl4(Q6_V_vror_VR(vdelta, (DROT)));                     \
                HVX_Vector _a = hvx_vec_add_f32_f32((RA), hvx_vec_mul_f32_f32(vk2, _d));         \
                HVX_Vector _b = hvx_vec_add_f32_f32((RB), hvx_vec_mul_f32_f32(vk3, _d));         \
                (ROW)[2] = _a; (ROW)[3] = _b;                                                    \
                (ACC) = hvx_vec_add_f32_f32(hvx_vec_add_f32_f32((ACC),                           \
                            hvx_vec_mul_f32_f32(_a, vq2)), hvx_vec_mul_f32_f32(_b, vq3));        \
                (SN)[1] = hvx_vec_f32_to_f16(                                                    \
                    Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(_a, vf16_min), vf16_max),              \
                    Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(_b, vf16_min), vf16_max));             \
            } while (0)
            GDN_SP_PAIR1(r0_2, r0_3, row0, sn0,  0, acc0);
            GDN_SP_PAIR1(r1_2, r1_3, row1, sn1,  4, acc1);
            GDN_SP_PAIR1(r2_2, r2_3, row2, sn2,  8, acc2);
            GDN_SP_PAIR1(r3_2, r3_3, row3, sn3, 12, acc3);
            #undef GDN_SP_PAIR1

            HVX_Vector_x4 oacc = { .v = { acc0, acc1, acc2, acc3 } };
            HVX_Vector vattn = hvx_vec_reduce_sum_f32x4(oacc);
            hvx_vec_store_u(attn_out + j, 4u * sizeof(float), hvx_vec_mul_f32_f32(vattn, vscale));
        }
#else
        const HVX_Vector vf16_max = hvx_vec_splat_f32(65504.0f);
        const HVX_Vector vf16_min = hvx_vec_splat_f32(-65504.0f);

        for (uint32_t j = 0u; j < 128u; j += 4u) {
            HVX_Vector * restrict row0 = (HVX_Vector *) (s_work + (uint64_t) (j + 0u) * 128u);
            HVX_Vector * restrict row1 = (HVX_Vector *) (s_work + (uint64_t) (j + 1u) * 128u);
            HVX_Vector * restrict row2 = (HVX_Vector *) (s_work + (uint64_t) (j + 2u) * 128u);
            HVX_Vector * restrict row3 = (HVX_Vector *) (s_work + (uint64_t) (j + 3u) * 128u);

            HVX_Vector vk0  = k_l1[0];
            HVX_Vector r0_0 = hvx_vec_mul_f32_f32(row0[0], vgate);
            HVX_Vector r1_0 = hvx_vec_mul_f32_f32(row1[0], vgate);
            HVX_Vector r2_0 = hvx_vec_mul_f32_f32(row2[0], vgate);
            HVX_Vector r3_0 = hvx_vec_mul_f32_f32(row3[0], vgate);
            HVX_Vector acc0 = hvx_vec_mul_f32_f32(r0_0, vk0);
            HVX_Vector acc1 = hvx_vec_mul_f32_f32(r1_0, vk0);
            HVX_Vector acc2 = hvx_vec_mul_f32_f32(r2_0, vk0);
            HVX_Vector acc3 = hvx_vec_mul_f32_f32(r3_0, vk0);

            HVX_Vector vk1  = k_l1[1];
            HVX_Vector r0_1 = hvx_vec_mul_f32_f32(row0[1], vgate);
            HVX_Vector r1_1 = hvx_vec_mul_f32_f32(row1[1], vgate);
            HVX_Vector r2_1 = hvx_vec_mul_f32_f32(row2[1], vgate);
            HVX_Vector r3_1 = hvx_vec_mul_f32_f32(row3[1], vgate);
            acc0 = hvx_vec_add_f32_f32(acc0, hvx_vec_mul_f32_f32(r0_1, vk1));
            acc1 = hvx_vec_add_f32_f32(acc1, hvx_vec_mul_f32_f32(r1_1, vk1));
            acc2 = hvx_vec_add_f32_f32(acc2, hvx_vec_mul_f32_f32(r2_1, vk1));
            acc3 = hvx_vec_add_f32_f32(acc3, hvx_vec_mul_f32_f32(r3_1, vk1));

            HVX_Vector vk2  = k_l1[2];
            HVX_Vector r0_2 = hvx_vec_mul_f32_f32(row0[2], vgate);
            HVX_Vector r1_2 = hvx_vec_mul_f32_f32(row1[2], vgate);
            HVX_Vector r2_2 = hvx_vec_mul_f32_f32(row2[2], vgate);
            HVX_Vector r3_2 = hvx_vec_mul_f32_f32(row3[2], vgate);
            acc0 = hvx_vec_add_f32_f32(acc0, hvx_vec_mul_f32_f32(r0_2, vk2));
            acc1 = hvx_vec_add_f32_f32(acc1, hvx_vec_mul_f32_f32(r1_2, vk2));
            acc2 = hvx_vec_add_f32_f32(acc2, hvx_vec_mul_f32_f32(r2_2, vk2));
            acc3 = hvx_vec_add_f32_f32(acc3, hvx_vec_mul_f32_f32(r3_2, vk2));

            HVX_Vector vk3  = k_l1[3];
            HVX_Vector r0_3 = hvx_vec_mul_f32_f32(row0[3], vgate);
            HVX_Vector r1_3 = hvx_vec_mul_f32_f32(row1[3], vgate);
            HVX_Vector r2_3 = hvx_vec_mul_f32_f32(row2[3], vgate);
            HVX_Vector r3_3 = hvx_vec_mul_f32_f32(row3[3], vgate);
            acc0 = hvx_vec_add_f32_f32(acc0, hvx_vec_mul_f32_f32(r0_3, vk3));
            acc1 = hvx_vec_add_f32_f32(acc1, hvx_vec_mul_f32_f32(r1_3, vk3));
            acc2 = hvx_vec_add_f32_f32(acc2, hvx_vec_mul_f32_f32(r2_3, vk3));
            acc3 = hvx_vec_add_f32_f32(acc3, hvx_vec_mul_f32_f32(r3_3, vk3));

            HVX_Vector_x4 acc4 = { .v = { acc0, acc1, acc2, acc3 } };
            HVX_Vector vsums  = hvx_vec_reduce_sum_f32x4(acc4);
            HVX_Vector vv_j   = Q6_V_vror_VR(v_l1[j >> 5], (j & 31u) * sizeof(float));
            HVX_Vector vdelta = hvx_vec_mul_f32_f32(hvx_vec_sub_f32_f32(vv_j, vsums), vbeta);

            HVX_Vector d0 = hvx_vec_repl4(vdelta);
            HVX_Vector d1 = hvx_vec_repl4(Q6_V_vror_VR(vdelta, 4));
            HVX_Vector d2 = hvx_vec_repl4(Q6_V_vror_VR(vdelta, 8));
            HVX_Vector d3 = hvx_vec_repl4(Q6_V_vror_VR(vdelta, 12));

            uint8_t * snap_rows = snap_f16_dst + (uint64_t) j * 128u * sizeof(__fp16);
            HVX_Vector * restrict sn0 = (HVX_Vector *) (snap_rows + 0u * 128u * sizeof(__fp16));
            HVX_Vector * restrict sn1 = (HVX_Vector *) (snap_rows + 1u * 128u * sizeof(__fp16));
            HVX_Vector * restrict sn2 = (HVX_Vector *) (snap_rows + 2u * 128u * sizeof(__fp16));
            HVX_Vector * restrict sn3 = (HVX_Vector *) (snap_rows + 3u * 128u * sizeof(__fp16));

            vk0 = k_l1[0]; vk1 = k_l1[1];
            HVX_Vector vq0 = q_l1[0]; HVX_Vector vq1 = q_l1[1];
            #define GDN_SP_PAIR0(RA, RB, ROW, SN, D, ACC) do {                                   \
                HVX_Vector _a = hvx_vec_add_f32_f32((RA), hvx_vec_mul_f32_f32(vk0, (D)));        \
                HVX_Vector _b = hvx_vec_add_f32_f32((RB), hvx_vec_mul_f32_f32(vk1, (D)));        \
                (ROW)[0] = _a; (ROW)[1] = _b;                                                    \
                (ACC) = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(_a, vq0),                        \
                                            hvx_vec_mul_f32_f32(_b, vq1));                       \
                (SN)[0] = hvx_vec_f32_to_f16(                                                    \
                    Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(_a, vf16_min), vf16_max),              \
                    Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(_b, vf16_min), vf16_max));             \
            } while (0)
            GDN_SP_PAIR0(r0_0, r0_1, row0, sn0, d0, acc0);
            GDN_SP_PAIR0(r1_0, r1_1, row1, sn1, d1, acc1);
            GDN_SP_PAIR0(r2_0, r2_1, row2, sn2, d2, acc2);
            GDN_SP_PAIR0(r3_0, r3_1, row3, sn3, d3, acc3);
            #undef GDN_SP_PAIR0

            vk2 = k_l1[2]; vk3 = k_l1[3];
            HVX_Vector vq2 = q_l1[2]; HVX_Vector vq3 = q_l1[3];
            #define GDN_SP_PAIR1(RA, RB, ROW, SN, D, ACC) do {                                   \
                HVX_Vector _a = hvx_vec_add_f32_f32((RA), hvx_vec_mul_f32_f32(vk2, (D)));        \
                HVX_Vector _b = hvx_vec_add_f32_f32((RB), hvx_vec_mul_f32_f32(vk3, (D)));        \
                (ROW)[2] = _a; (ROW)[3] = _b;                                                    \
                (ACC) = hvx_vec_add_f32_f32((ACC), hvx_vec_add_f32_f32(                          \
                            hvx_vec_mul_f32_f32(_a, vq2), hvx_vec_mul_f32_f32(_b, vq3)));        \
                (SN)[1] = hvx_vec_f32_to_f16(                                                    \
                    Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(_a, vf16_min), vf16_max),              \
                    Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(_b, vf16_min), vf16_max));             \
            } while (0)
            GDN_SP_PAIR1(r0_2, r0_3, row0, sn0, d0, acc0);
            GDN_SP_PAIR1(r1_2, r1_3, row1, sn1, d1, acc1);
            GDN_SP_PAIR1(r2_2, r2_3, row2, sn2, d2, acc2);
            GDN_SP_PAIR1(r3_2, r3_3, row3, sn3, d3, acc3);
            #undef GDN_SP_PAIR1

            HVX_Vector_x4 oacc = { .v = { acc0, acc1, acc2, acc3 } };
            HVX_Vector vattn = hvx_vec_reduce_sum_f32x4(oacc);
            hvx_vec_store_u(attn_out + j, 4u * sizeof(float), hvx_vec_mul_f32_f32(vattn, vscale));
        }
#endif
    } else {
        for (uint32_t j = 0u; j < 128u; j += 4u) {
            HVX_Vector * restrict row0 = (HVX_Vector *) (s_work + (uint64_t) (j + 0u) * 128u);
            HVX_Vector * restrict row1 = (HVX_Vector *) (s_work + (uint64_t) (j + 1u) * 128u);
            HVX_Vector * restrict row2 = (HVX_Vector *) (s_work + (uint64_t) (j + 2u) * 128u);
            HVX_Vector * restrict row3 = (HVX_Vector *) (s_work + (uint64_t) (j + 3u) * 128u);

            HVX_Vector vk0  = k_l1[0];
            HVX_Vector r0_0 = hvx_vec_mul_f32_f32(row0[0], vgate);
            HVX_Vector r1_0 = hvx_vec_mul_f32_f32(row1[0], vgate);
            HVX_Vector r2_0 = hvx_vec_mul_f32_f32(row2[0], vgate);
            HVX_Vector r3_0 = hvx_vec_mul_f32_f32(row3[0], vgate);
            HVX_Vector acc0 = hvx_vec_mul_f32_f32(r0_0, vk0);
            HVX_Vector acc1 = hvx_vec_mul_f32_f32(r1_0, vk0);
            HVX_Vector acc2 = hvx_vec_mul_f32_f32(r2_0, vk0);
            HVX_Vector acc3 = hvx_vec_mul_f32_f32(r3_0, vk0);

            HVX_Vector vk1  = k_l1[1];
            HVX_Vector r0_1 = hvx_vec_mul_f32_f32(row0[1], vgate);
            HVX_Vector r1_1 = hvx_vec_mul_f32_f32(row1[1], vgate);
            HVX_Vector r2_1 = hvx_vec_mul_f32_f32(row2[1], vgate);
            HVX_Vector r3_1 = hvx_vec_mul_f32_f32(row3[1], vgate);
            acc0 = hvx_vec_add_f32_f32(acc0, hvx_vec_mul_f32_f32(r0_1, vk1));
            acc1 = hvx_vec_add_f32_f32(acc1, hvx_vec_mul_f32_f32(r1_1, vk1));
            acc2 = hvx_vec_add_f32_f32(acc2, hvx_vec_mul_f32_f32(r2_1, vk1));
            acc3 = hvx_vec_add_f32_f32(acc3, hvx_vec_mul_f32_f32(r3_1, vk1));

            HVX_Vector vk2  = k_l1[2];
            HVX_Vector r0_2 = hvx_vec_mul_f32_f32(row0[2], vgate);
            HVX_Vector r1_2 = hvx_vec_mul_f32_f32(row1[2], vgate);
            HVX_Vector r2_2 = hvx_vec_mul_f32_f32(row2[2], vgate);
            HVX_Vector r3_2 = hvx_vec_mul_f32_f32(row3[2], vgate);
            acc0 = hvx_vec_add_f32_f32(acc0, hvx_vec_mul_f32_f32(r0_2, vk2));
            acc1 = hvx_vec_add_f32_f32(acc1, hvx_vec_mul_f32_f32(r1_2, vk2));
            acc2 = hvx_vec_add_f32_f32(acc2, hvx_vec_mul_f32_f32(r2_2, vk2));
            acc3 = hvx_vec_add_f32_f32(acc3, hvx_vec_mul_f32_f32(r3_2, vk2));

            HVX_Vector vk3  = k_l1[3];
            HVX_Vector r0_3 = hvx_vec_mul_f32_f32(row0[3], vgate);
            HVX_Vector r1_3 = hvx_vec_mul_f32_f32(row1[3], vgate);
            HVX_Vector r2_3 = hvx_vec_mul_f32_f32(row2[3], vgate);
            HVX_Vector r3_3 = hvx_vec_mul_f32_f32(row3[3], vgate);
            acc0 = hvx_vec_add_f32_f32(acc0, hvx_vec_mul_f32_f32(r0_3, vk3));
            acc1 = hvx_vec_add_f32_f32(acc1, hvx_vec_mul_f32_f32(r1_3, vk3));
            acc2 = hvx_vec_add_f32_f32(acc2, hvx_vec_mul_f32_f32(r2_3, vk3));
            acc3 = hvx_vec_add_f32_f32(acc3, hvx_vec_mul_f32_f32(r3_3, vk3));

            HVX_Vector_x4 acc4 = { .v = { acc0, acc1, acc2, acc3 } };
            HVX_Vector vsums  = hvx_vec_reduce_sum_f32x4(acc4);
            HVX_Vector vv_j   = Q6_V_vror_VR(v_l1[j >> 5], (j & 31u) * sizeof(float));
            HVX_Vector vdelta = hvx_vec_mul_f32_f32(hvx_vec_sub_f32_f32(vv_j, vsums), vbeta);

            HVX_Vector d0 = hvx_vec_repl4(vdelta);
            HVX_Vector d1 = hvx_vec_repl4(Q6_V_vror_VR(vdelta, 4));
            HVX_Vector d2 = hvx_vec_repl4(Q6_V_vror_VR(vdelta, 8));
            HVX_Vector d3 = hvx_vec_repl4(Q6_V_vror_VR(vdelta, 12));

            #define GDN_SP_CHUNK(IDX, R0, R1, R2, R3, FIRST) do {                                \
                HVX_Vector _vk = k_l1[(IDX)];                                                    \
                HVX_Vector _vq = q_l1[(IDX)];                                                    \
                HVX_Vector _o0 = hvx_vec_add_f32_f32((R0), hvx_vec_mul_f32_f32(_vk, d0));        \
                HVX_Vector _o1 = hvx_vec_add_f32_f32((R1), hvx_vec_mul_f32_f32(_vk, d1));        \
                HVX_Vector _o2 = hvx_vec_add_f32_f32((R2), hvx_vec_mul_f32_f32(_vk, d2));        \
                HVX_Vector _o3 = hvx_vec_add_f32_f32((R3), hvx_vec_mul_f32_f32(_vk, d3));        \
                row0[(IDX)] = _o0; row1[(IDX)] = _o1; row2[(IDX)] = _o2; row3[(IDX)] = _o3;      \
                if (FIRST) {                                                                     \
                    acc0 = hvx_vec_mul_f32_f32(_o0, _vq);                                        \
                    acc1 = hvx_vec_mul_f32_f32(_o1, _vq);                                        \
                    acc2 = hvx_vec_mul_f32_f32(_o2, _vq);                                        \
                    acc3 = hvx_vec_mul_f32_f32(_o3, _vq);                                        \
                } else {                                                                         \
                    acc0 = hvx_vec_add_f32_f32(acc0, hvx_vec_mul_f32_f32(_o0, _vq));             \
                    acc1 = hvx_vec_add_f32_f32(acc1, hvx_vec_mul_f32_f32(_o1, _vq));             \
                    acc2 = hvx_vec_add_f32_f32(acc2, hvx_vec_mul_f32_f32(_o2, _vq));             \
                    acc3 = hvx_vec_add_f32_f32(acc3, hvx_vec_mul_f32_f32(_o3, _vq));             \
                }                                                                                \
            } while (0)
            GDN_SP_CHUNK(0, r0_0, r1_0, r2_0, r3_0, 1);
            GDN_SP_CHUNK(1, r0_1, r1_1, r2_1, r3_1, 0);
            GDN_SP_CHUNK(2, r0_2, r1_2, r2_2, r3_2, 0);
            GDN_SP_CHUNK(3, r0_3, r1_3, r2_3, r3_3, 0);
            #undef GDN_SP_CHUNK

            HVX_Vector_x4 oacc = { .v = { acc0, acc1, acc2, acc3 } };
            HVX_Vector vattn = hvx_vec_reduce_sum_f32x4(oacc);
            hvx_vec_store_u(attn_out + j, 4u * sizeof(float), hvx_vec_mul_f32_f32(vattn, vscale));
        }
    }
}

static inline void gdn_step_scalar_128_f32(
    float * restrict s_work,
    float * restrict attn_out,
    const float * restrict q_t,
    const float * restrict k_t,
    const float * restrict v_t,
    const float * restrict g_t,
    float beta_val,
    float scale,
    uint8_t * restrict snap_f16_dst,
    uint32_t l2_norm_mode,
    float l2_eps
) {
    assert(((uintptr_t) s_work & 127u) == 0);
    assert(snap_f16_dst == NULL || ((uintptr_t) snap_f16_dst & 127u) == 0);

    HVX_Vector q_l1[4] __attribute__((aligned(128)));
    HVX_Vector k_l1[4] __attribute__((aligned(128)));
    HVX_Vector v_l1[4] __attribute__((aligned(128)));

    HVX_Vector vq0 = hvx_vmemu(q_t +  0u);
    HVX_Vector vq1 = hvx_vmemu(q_t + 32u);
    HVX_Vector vq2 = hvx_vmemu(q_t + 64u);
    HVX_Vector vq3 = hvx_vmemu(q_t + 96u);
    HVX_Vector vk0 = hvx_vmemu(k_t +  0u);
    HVX_Vector vk1 = hvx_vmemu(k_t + 32u);
    HVX_Vector vk2 = hvx_vmemu(k_t + 64u);
    HVX_Vector vk3 = hvx_vmemu(k_t + 96u);

    if (l2_norm_mode != HTP_GDN_L2_NORM_NONE) {
        // Exact match with standalone hvx_fast_l2_norm_f32 (mode 1) or RMS_NORM(eps/128)*1/sqrt(128) (mode 2)
        const HVX_Vector v_eps = hvx_vec_splat_f32(l2_eps);

        HVX_Vector sq_q = Q6_V_vzero();
        sq_q = Q6_Vqf32_vadd_Vqf32Vqf32(sq_q, Q6_Vqf32_vmpy_VsfVsf(vq0, vq0));
        sq_q = Q6_Vqf32_vadd_Vqf32Vqf32(sq_q, Q6_Vqf32_vmpy_VsfVsf(vq1, vq1));
        sq_q = Q6_Vqf32_vadd_Vqf32Vqf32(sq_q, Q6_Vqf32_vmpy_VsfVsf(vq2, vq2));
        sq_q = Q6_Vqf32_vadd_Vqf32Vqf32(sq_q, Q6_Vqf32_vmpy_VsfVsf(vq3, vq3));
        HVX_Vector sum_q = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(sq_q));
        HVX_Vector sc_q  = (l2_norm_mode == HTP_GDN_L2_NORM_RMS_SCALE)
            ? hvx_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(sum_q, v_eps)))
            : hvx_vec_inverse_f32(Q6_Vsf_vmax_VsfVsf(hvx_vec_inverse_f32(hvx_vec_rsqrt_f32(sum_q)), v_eps));

        HVX_Vector sq_k = Q6_V_vzero();
        sq_k = Q6_Vqf32_vadd_Vqf32Vqf32(sq_k, Q6_Vqf32_vmpy_VsfVsf(vk0, vk0));
        sq_k = Q6_Vqf32_vadd_Vqf32Vqf32(sq_k, Q6_Vqf32_vmpy_VsfVsf(vk1, vk1));
        sq_k = Q6_Vqf32_vadd_Vqf32Vqf32(sq_k, Q6_Vqf32_vmpy_VsfVsf(vk2, vk2));
        sq_k = Q6_Vqf32_vadd_Vqf32Vqf32(sq_k, Q6_Vqf32_vmpy_VsfVsf(vk3, vk3));
        HVX_Vector sum_k = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(sq_k));
        HVX_Vector sc_k  = (l2_norm_mode == HTP_GDN_L2_NORM_RMS_SCALE)
            ? hvx_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(sum_k, v_eps)))
            : hvx_vec_inverse_f32(Q6_Vsf_vmax_VsfVsf(hvx_vec_inverse_f32(hvx_vec_rsqrt_f32(sum_k)), v_eps));

        vq0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vq0, sc_q));
        vq1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vq1, sc_q));
        vq2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vq2, sc_q));
        vq3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vq3, sc_q));
        vk0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vk0, sc_k));
        vk1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vk1, sc_k));
        vk2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vk2, sc_k));
        vk3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vk3, sc_k));
    }

    q_l1[0] = vq0; q_l1[1] = vq1; q_l1[2] = vq2; q_l1[3] = vq3;
    k_l1[0] = vk0; k_l1[1] = vk1; k_l1[2] = vk2; k_l1[3] = vk3;
    v_l1[0] = hvx_vmemu(v_t +  0u);
    v_l1[1] = hvx_vmemu(v_t + 32u);
    v_l1[2] = hvx_vmemu(v_t + 64u);
    v_l1[3] = hvx_vmemu(v_t + 96u);

    const HVX_Vector vgate  = hvx_vec_exp_f32(hvx_vec_splat_f32(g_t[0]));
    const HVX_Vector vbeta  = hvx_vec_splat_f32(beta_val);
    const HVX_Vector vscale = hvx_vec_splat_f32(scale);

    gdn_step_scalar_128_rows_f32(s_work, attn_out, q_l1, k_l1, v_l1, vgate, vbeta, vscale, snap_f16_dst);
}

static inline void gdn_step_scalar_f32(
    float * restrict s_work,
    float * restrict attn_out,
    const float * restrict q_t,
    const float * restrict k_t,
    const float * restrict v_t,
    const float * restrict g_t,
    float beta_val,
    float scale,
    uint32_t S_v,
    uint32_t l2_norm_mode,
    float l2_eps
) {
    if (S_v == 128u && ((uintptr_t) s_work & 127u) == 0) {
        gdn_step_scalar_128_f32(s_work, attn_out, q_t, k_t, v_t, g_t, beta_val, scale, NULL, l2_norm_mode, l2_eps);
        return;
    }
    assert(l2_norm_mode == HTP_GDN_L2_NORM_NONE);
    (void) l2_norm_mode;
    (void) l2_eps;
    const uint32_t epv  = 128 / sizeof(float);
    const uint32_t nvec = S_v / epv;
    const uint32_t nloe = S_v % epv;

    HVX_Vector vq[4];
    HVX_Vector vk[4];

    for (uint32_t i = 0; i < nvec; ++i) {
        vq[i] = hvx_vmemu(q_t + i * epv);
        vk[i] = hvx_vmemu(k_t + i * epv);
    }
    if (nloe) {
        vq[nvec] = hvx_vmemu(q_t + nvec * epv);
        vk[nvec] = hvx_vmemu(k_t + nvec * epv);
    }

    const HVX_Vector vgate  = hvx_vec_exp_f32(hvx_vec_splat_f32(g_t[0]));
    const HVX_Vector vbeta  = hvx_vec_splat_f32(beta_val);
    const HVX_Vector vscale = hvx_vec_splat_f32(scale);

    float delta[8] __attribute__((aligned(128)));

    uint32_t j = 0;
    for (; j + 8 <= S_v; j += 8) {
        float * row0 = s_work + (uint64_t) (j + 0) * S_v;
        float * row1 = s_work + (uint64_t) (j + 1) * S_v;
        float * row2 = s_work + (uint64_t) (j + 2) * S_v;
        float * row3 = s_work + (uint64_t) (j + 3) * S_v;
        float * row4 = s_work + (uint64_t) (j + 4) * S_v;
        float * row5 = s_work + (uint64_t) (j + 5) * S_v;
        float * row6 = s_work + (uint64_t) (j + 6) * S_v;
        float * row7 = s_work + (uint64_t) (j + 7) * S_v;

        HVX_Vector vsums = gdn_mul_scalar_dot8_f32(row0, row1, row2, row3, row4, row5, row6, row7,
                                                   vgate, vk, S_v);

        HVX_Vector vv_t   = hvx_vmemu(v_t + j);
        HVX_Vector diff   = hvx_vec_sub_f32_f32(vv_t, vsums);
        HVX_Vector vdelta = hvx_vec_mul_f32_f32(diff, vbeta);
        hvx_vec_store_u(delta, 8 * sizeof(float), vdelta);

        HVX_Vector vattn = gdn_add_scaled_dot8_f32(row0, row1, row2, row3, row4, row5, row6, row7,
                                                   vk, delta, vq, S_v);

        HVX_Vector res_attn = hvx_vec_mul_f32_f32(vattn, vscale);
        hvx_vec_store_u(attn_out + j, 8 * sizeof(float), res_attn);
    }
    for (; j + 4 <= S_v; j += 4) {
        float * row0 = s_work + (uint64_t) (j + 0) * S_v;
        float * row1 = s_work + (uint64_t) (j + 1) * S_v;
        float * row2 = s_work + (uint64_t) (j + 2) * S_v;
        float * row3 = s_work + (uint64_t) (j + 3) * S_v;

        HVX_Vector vsums = gdn_mul_scalar_dot4_f32(row0, row1, row2, row3, vgate, vk, S_v);

        HVX_Vector vv_t   = hvx_vmemu(v_t + j);
        HVX_Vector diff   = hvx_vec_sub_f32_f32(vv_t, vsums);
        HVX_Vector vdelta = hvx_vec_mul_f32_f32(diff, vbeta);
        hvx_vec_store_u(delta, 4 * sizeof(float), vdelta);

        HVX_Vector vattn = gdn_add_scaled_dot4_f32(row0, row1, row2, row3, vk, delta, vq, S_v);

        HVX_Vector res_attn = hvx_vec_mul_f32_f32(vattn, vscale);
        hvx_vec_store_u(attn_out + j, 4 * sizeof(float), res_attn);
    }
    for (; j < S_v; ++j) {
        float * row = s_work + (uint64_t) j * S_v;
        HVX_Vector vsum = gdn_mul_scalar_dot_f32(row, vgate, vk, S_v);
        HVX_Vector vv_t = hvx_vec_splat_f32(v_t[j]);
        HVX_Vector vdj  = hvx_vec_mul_f32_f32(hvx_vec_sub_f32_f32(vv_t, vsum), vbeta);
        HVX_Vector vres = gdn_add_scaled_dot_f32(row, vk, vdj, vq, S_v);
        attn_out[j] = hvx_vec_get_f32(hvx_vec_mul_f32_f32(vres, vscale));
    }
}

// ============================================================================
// Multi-token (B = 2..8) FP32 WY Low-Rank 2-Pass HVX Kernel for S_v == 128
// ============================================================================
// Unrolling the scalar-gate DeltaNet recurrence over a block of B <= 8 tokens:
//   S_{t+1} = gamma_t * S_t + d_t * k_t^T,   gamma_t = exp(g_t)
// yields the exact division-free WY representation (safe for gamma_t == 0):
//   Pass 1: M_K[t] = S_0 * k_t, M_Q[t] = S_0 * q_t  (single batched matvec)
//   Step 2: Solve B-step recurrence in L1D using kk/kq dots -> d_t and attn_t
//   Pass 2: Update S_0 -> S_B in Vqf32 (emitting FP16 snapshots directly from
//           live Vqf32 when needed, or fusing into 1 decay + B rank-1 updates
//           when K == 1).

static inline HVX_Vector gdn_wy_qf32_to_f16_clamped(
    HVX_Vector q0, HVX_Vector q1, HVX_Vector vh_min, HVX_Vector vh_max
) {
    HVX_Vector vh = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0));
    vh = Q6_Vhf_vmin_VhfVhf(Q6_Vhf_vmax_VhfVhf(vh, vh_min), vh_max);
    return Q6_Vh_vdeal_Vh(vh);
}

__attribute__((noinline)) static void gdn_wy_dot_2col_32rows(
    const HVX_Vector * restrict s_rows,
    const HVX_Vector * restrict w0,
    const HVX_Vector * restrict w1,
    HVX_Vector * restrict t0,
    HVX_Vector * restrict t1
) {
    const HVX_Vector w0_0 = w0[0], w0_1 = w0[1], w0_2 = w0[2], w0_3 = w0[3];
    const HVX_Vector w1_0 = w1[0], w1_1 = w1[1], w1_2 = w1[2], w1_3 = w1[3];
#if __HVX_ARCH__ >= 81
    for (uint32_t r = 0u; r < 32u; r += 2u) {
        const HVX_Vector * restrict ra = s_rows + (size_t) (r + 0u) * 4u;
        const HVX_Vector * restrict rb = s_rows + (size_t) (r + 1u) * 4u;
        HVX_Vector s0 = ra[0], s1 = ra[1], s2 = ra[2], s3 = ra[3];
        t0[r + 0u] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s0, w0_0), Q6_Vqf32_vmpy_VsfVsf(s1, w0_1)),
            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s2, w0_2), Q6_Vqf32_vmpy_VsfVsf(s3, w0_3))));
        t1[r + 0u] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s0, w1_0), Q6_Vqf32_vmpy_VsfVsf(s1, w1_1)),
            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s2, w1_2), Q6_Vqf32_vmpy_VsfVsf(s3, w1_3))));
        s0 = rb[0]; s1 = rb[1]; s2 = rb[2]; s3 = rb[3];
        t0[r + 1u] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s0, w0_0), Q6_Vqf32_vmpy_VsfVsf(s1, w0_1)),
            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s2, w0_2), Q6_Vqf32_vmpy_VsfVsf(s3, w0_3))));
        t1[r + 1u] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s0, w1_0), Q6_Vqf32_vmpy_VsfVsf(s1, w1_1)),
            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s2, w1_2), Q6_Vqf32_vmpy_VsfVsf(s3, w1_3))));
    }
#else
    for (uint32_t r = 0u; r < 32u; ++r) {
        const HVX_Vector * restrict sr = s_rows + (size_t) r * 4u;
        HVX_Vector s  = sr[0];
        HVX_Vector a0 = Q6_Vqf32_vmpy_VsfVsf(s, w0_0);
        HVX_Vector a1 = Q6_Vqf32_vmpy_VsfVsf(s, w1_0);
        s = sr[1];
        a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(s, w0_1));
        a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_VsfVsf(s, w1_1));
        s = sr[2];
        a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(s, w0_2));
        a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_VsfVsf(s, w1_2));
        s = sr[3];
        a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(s, w0_3));
        a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_VsfVsf(s, w1_3));
        t0[r] = Q6_Vsf_equals_Vqf32(a0);
        t1[r] = Q6_Vsf_equals_Vqf32(a1);
    }
#endif
}

__attribute__((noinline)) static HVX_Vector gdn_wy_reduce_sum_32x32_f32(const HVX_Vector * restrict v) {
    HVX_Vector a[16];
    for (int i = 0; i < 16; ++i) {
        HVX_VectorPair p = Q6_W_vshuff_VVR(v[2 * i + 1], v[2 * i], 4);
        a[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(p), Q6_V_hi_W(p)));
    }
    HVX_Vector b[8];
    for (int i = 0; i < 8; ++i) {
        HVX_VectorPair p = Q6_W_vshuff_VVR(a[2 * i + 1], a[2 * i], 8);
        b[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(p), Q6_V_hi_W(p)));
    }
    HVX_Vector c[4];
    for (int i = 0; i < 4; ++i) {
        HVX_VectorPair p = Q6_W_vshuff_VVR(b[2 * i + 1], b[2 * i], 16);
        c[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(p), Q6_V_hi_W(p)));
    }
    HVX_Vector d[2];
    for (int i = 0; i < 2; ++i) {
        HVX_VectorPair p = Q6_W_vshuff_VVR(c[2 * i + 1], c[2 * i], 32);
        d[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(p), Q6_V_hi_W(p)));
    }
    HVX_VectorPair p = Q6_W_vshuff_VVR(d[1], d[0], 64);
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(p), Q6_V_hi_W(p)));
}

static inline void gdn_wy_pass1_dots_128(
    const float * restrict s_work,
    const HVX_Vector (* restrict W)[4],
    uint32_t n_cols,
    HVX_Vector (* restrict M)[4],
    HVX_Vector * restrict tmp64
) {
    const HVX_Vector * restrict s_vec = (const HVX_Vector *) s_work;
    for (uint32_t jb = 0u; jb < 4u; ++jb) {
        const HVX_Vector * restrict s_rows = s_vec + (size_t) jb * 128u;
        for (uint32_t c = 0u; c < n_cols; c += 2u) {
            gdn_wy_dot_2col_32rows(s_rows, W[c], W[c + 1u], tmp64, tmp64 + 32u);
            M[c + 0u][jb] = gdn_wy_reduce_sum_32x32_f32(tmp64);
            M[c + 1u][jb] = gdn_wy_reduce_sum_32x32_f32(tmp64 + 32u);
        }
    }
}

#define GDN_WY_P2_SNAP_STEP(T, DO_SNAP) do {                                                        \
    const HVX_Vector _vg  = Q6_Vqf32_vadd_VsfVsf(hvx_vec_splat_f32(gamma_cur[(T)]), vzero);         \
    const HVX_Vector _vd0 = hvx_vec_splat_f32(D[(T)][j + 0u]);                                      \
    const HVX_Vector _vd1 = hvx_vec_splat_f32(D[(T)][j + 1u]);                                      \
    const HVX_Vector * restrict _kt = K_cur[(T)];                                                   \
    const HVX_Vector _k0 = _kt[0], _k1 = _kt[1], _k2 = _kt[2], _k3 = _kt[3];                        \
    s0_0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(s0_0, _vg), Q6_Vqf32_vmpy_VsfVsf(_k0, _vd0)); \
    s1_0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(s1_0, _vg), Q6_Vqf32_vmpy_VsfVsf(_k0, _vd1)); \
    s0_1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(s0_1, _vg), Q6_Vqf32_vmpy_VsfVsf(_k1, _vd0)); \
    s1_1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(s1_1, _vg), Q6_Vqf32_vmpy_VsfVsf(_k1, _vd1)); \
    s0_2 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(s0_2, _vg), Q6_Vqf32_vmpy_VsfVsf(_k2, _vd0)); \
    s1_2 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(s1_2, _vg), Q6_Vqf32_vmpy_VsfVsf(_k2, _vd1)); \
    s0_3 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(s0_3, _vg), Q6_Vqf32_vmpy_VsfVsf(_k3, _vd0)); \
    s1_3 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(s1_3, _vg), Q6_Vqf32_vmpy_VsfVsf(_k3, _vd1)); \
    if (DO_SNAP) {                                                                                  \
        HVX_Vector * restrict _sn = (HVX_Vector *) (snap_ptrs[(T)] + snap_off);                     \
        _sn[0] = gdn_wy_qf32_to_f16_clamped(s0_0, s0_1, vh_min, vh_max);                            \
        _sn[1] = gdn_wy_qf32_to_f16_clamped(s0_2, s0_3, vh_min, vh_max);                            \
        _sn[2] = gdn_wy_qf32_to_f16_clamped(s1_0, s1_1, vh_min, vh_max);                            \
        _sn[3] = gdn_wy_qf32_to_f16_clamped(s1_2, s1_3, vh_min, vh_max);                            \
    }                                                                                               \
} while (0)

#define GDN_WY_DEFINE_P2_SNAP_B(N, STEPS)                                                           \
__attribute__((noinline)) static void gdn_wy_pass2_snap_b##N(                                       \
    float * restrict s_work,                                                                        \
    const HVX_Vector (* restrict K)[4],                                                             \
    const float (* restrict D)[128],                                                                \
    const float * restrict gamma,                                                                   \
    uint8_t * const * restrict snap_ptrs                                                            \
) {                                                                                                 \
    const HVX_Vector vh_min = Q6_Vh_vsplat_R(0xFBFF);                                               \
    const HVX_Vector vh_max = Q6_Vh_vsplat_R(0x7BFF);                                               \
    const HVX_Vector vzero  = Q6_V_vzero();                                                         \
    for (uint32_t j = 0u; j < 128u; j += 2u) {                                                      \
        const HVX_Vector (* K_cur)[4] = K;                                                          \
        const float * gamma_cur       = gamma;                                                      \
        asm volatile("" : "+r"(K_cur), "+r"(gamma_cur));                                            \
        HVX_Vector * restrict r0 = (HVX_Vector *) (s_work + (uint64_t) (j + 0u) * 128u);            \
        HVX_Vector * restrict r1 = (HVX_Vector *) (s_work + (uint64_t) (j + 1u) * 128u);            \
        HVX_Vector s0_0 = Q6_Vqf32_vadd_VsfVsf(r0[0], vzero), s0_1 = Q6_Vqf32_vadd_VsfVsf(r0[1], vzero); \
        HVX_Vector s0_2 = Q6_Vqf32_vadd_VsfVsf(r0[2], vzero), s0_3 = Q6_Vqf32_vadd_VsfVsf(r0[3], vzero); \
        HVX_Vector s1_0 = Q6_Vqf32_vadd_VsfVsf(r1[0], vzero), s1_1 = Q6_Vqf32_vadd_VsfVsf(r1[1], vzero); \
        HVX_Vector s1_2 = Q6_Vqf32_vadd_VsfVsf(r1[2], vzero), s1_3 = Q6_Vqf32_vadd_VsfVsf(r1[3], vzero); \
        const size_t snap_off = (size_t) j * 256u;                                                  \
        STEPS                                                                                       \
        r0[0] = Q6_Vsf_equals_Vqf32(s0_0); r0[1] = Q6_Vsf_equals_Vqf32(s0_1);                       \
        r0[2] = Q6_Vsf_equals_Vqf32(s0_2); r0[3] = Q6_Vsf_equals_Vqf32(s0_3);                       \
        r1[0] = Q6_Vsf_equals_Vqf32(s1_0); r1[1] = Q6_Vsf_equals_Vqf32(s1_1);                       \
        r1[2] = Q6_Vsf_equals_Vqf32(s1_2); r1[3] = Q6_Vsf_equals_Vqf32(s1_3);                       \
    }                                                                                               \
}

GDN_WY_DEFINE_P2_SNAP_B(2, GDN_WY_P2_SNAP_STEP(0, 1); GDN_WY_P2_SNAP_STEP(1, 0);)
GDN_WY_DEFINE_P2_SNAP_B(3, GDN_WY_P2_SNAP_STEP(0, 1); GDN_WY_P2_SNAP_STEP(1, 1); GDN_WY_P2_SNAP_STEP(2, 0);)
GDN_WY_DEFINE_P2_SNAP_B(4, GDN_WY_P2_SNAP_STEP(0, 1); GDN_WY_P2_SNAP_STEP(1, 1); GDN_WY_P2_SNAP_STEP(2, 1); GDN_WY_P2_SNAP_STEP(3, 0);)
GDN_WY_DEFINE_P2_SNAP_B(5, GDN_WY_P2_SNAP_STEP(0, 1); GDN_WY_P2_SNAP_STEP(1, 1); GDN_WY_P2_SNAP_STEP(2, 1); GDN_WY_P2_SNAP_STEP(3, 1); GDN_WY_P2_SNAP_STEP(4, 0);)
GDN_WY_DEFINE_P2_SNAP_B(6, GDN_WY_P2_SNAP_STEP(0, 1); GDN_WY_P2_SNAP_STEP(1, 1); GDN_WY_P2_SNAP_STEP(2, 1); GDN_WY_P2_SNAP_STEP(3, 1); GDN_WY_P2_SNAP_STEP(4, 1); GDN_WY_P2_SNAP_STEP(5, 0);)
GDN_WY_DEFINE_P2_SNAP_B(7, GDN_WY_P2_SNAP_STEP(0, 1); GDN_WY_P2_SNAP_STEP(1, 1); GDN_WY_P2_SNAP_STEP(2, 1); GDN_WY_P2_SNAP_STEP(3, 1); GDN_WY_P2_SNAP_STEP(4, 1); GDN_WY_P2_SNAP_STEP(5, 1); GDN_WY_P2_SNAP_STEP(6, 0);)
GDN_WY_DEFINE_P2_SNAP_B(8, GDN_WY_P2_SNAP_STEP(0, 1); GDN_WY_P2_SNAP_STEP(1, 1); GDN_WY_P2_SNAP_STEP(2, 1); GDN_WY_P2_SNAP_STEP(3, 1); GDN_WY_P2_SNAP_STEP(4, 1); GDN_WY_P2_SNAP_STEP(5, 1); GDN_WY_P2_SNAP_STEP(6, 1); GDN_WY_P2_SNAP_STEP(7, 0);)

#undef GDN_WY_DEFINE_P2_SNAP_B
#undef GDN_WY_P2_SNAP_STEP

__attribute__((noinline)) static void gdn_wy_pass2_snap_generic_128(
    float * restrict s_work,
    const HVX_Vector (* restrict K)[4],
    const float (* restrict D)[128],
    const float * restrict gamma,
    uint8_t * const * restrict snap_ptrs,
    uint32_t B,
    uint32_t snap_start,
    uint32_t snap_end
) {
    const HVX_Vector vh_min = Q6_Vh_vsplat_R(0xFBFF);
    const HVX_Vector vh_max = Q6_Vh_vsplat_R(0x7BFF);
    const HVX_Vector vzero  = Q6_V_vzero();
    for (uint32_t j = 0u; j < 128u; j += 2u) {
        HVX_Vector * restrict r0 = (HVX_Vector *) (s_work + (uint64_t) (j + 0u) * 128u);
        HVX_Vector * restrict r1 = (HVX_Vector *) (s_work + (uint64_t) (j + 1u) * 128u);
        HVX_Vector s0_0 = Q6_Vqf32_vadd_VsfVsf(r0[0], vzero), s0_1 = Q6_Vqf32_vadd_VsfVsf(r0[1], vzero);
        HVX_Vector s0_2 = Q6_Vqf32_vadd_VsfVsf(r0[2], vzero), s0_3 = Q6_Vqf32_vadd_VsfVsf(r0[3], vzero);
        HVX_Vector s1_0 = Q6_Vqf32_vadd_VsfVsf(r1[0], vzero), s1_1 = Q6_Vqf32_vadd_VsfVsf(r1[1], vzero);
        HVX_Vector s1_2 = Q6_Vqf32_vadd_VsfVsf(r1[2], vzero), s1_3 = Q6_Vqf32_vadd_VsfVsf(r1[3], vzero);
        const size_t snap_off = (size_t) j * 256u;
        for (uint32_t t = 0u; t < snap_start; ++t) {
            const HVX_Vector vg  = Q6_Vqf32_vadd_VsfVsf(hvx_vec_splat_f32(gamma[t]), vzero);
            const HVX_Vector vd0 = hvx_vec_splat_f32(D[t][j + 0u]);
            const HVX_Vector vd1 = hvx_vec_splat_f32(D[t][j + 1u]);
            const HVX_Vector * restrict kt = K[t];
            const HVX_Vector k0 = kt[0], k1 = kt[1], k2 = kt[2], k3 = kt[3];
            s0_0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(s0_0, vg), Q6_Vqf32_vmpy_VsfVsf(k0, vd0));
            s1_0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(s1_0, vg), Q6_Vqf32_vmpy_VsfVsf(k0, vd1));
            s0_1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(s0_1, vg), Q6_Vqf32_vmpy_VsfVsf(k1, vd0));
            s1_1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(s1_1, vg), Q6_Vqf32_vmpy_VsfVsf(k1, vd1));
            s0_2 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(s0_2, vg), Q6_Vqf32_vmpy_VsfVsf(k2, vd0));
            s1_2 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(s1_2, vg), Q6_Vqf32_vmpy_VsfVsf(k2, vd1));
            s0_3 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(s0_3, vg), Q6_Vqf32_vmpy_VsfVsf(k3, vd0));
            s1_3 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(s1_3, vg), Q6_Vqf32_vmpy_VsfVsf(k3, vd1));
        }
        for (uint32_t t = snap_start; t < snap_end; ++t) {
            const HVX_Vector vg  = Q6_Vqf32_vadd_VsfVsf(hvx_vec_splat_f32(gamma[t]), vzero);
            const HVX_Vector vd0 = hvx_vec_splat_f32(D[t][j + 0u]);
            const HVX_Vector vd1 = hvx_vec_splat_f32(D[t][j + 1u]);
            const HVX_Vector * restrict kt = K[t];
            const HVX_Vector k0 = kt[0], k1 = kt[1], k2 = kt[2], k3 = kt[3];
            s0_0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(s0_0, vg), Q6_Vqf32_vmpy_VsfVsf(k0, vd0));
            s1_0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(s1_0, vg), Q6_Vqf32_vmpy_VsfVsf(k0, vd1));
            s0_1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(s0_1, vg), Q6_Vqf32_vmpy_VsfVsf(k1, vd0));
            s1_1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(s1_1, vg), Q6_Vqf32_vmpy_VsfVsf(k1, vd1));
            s0_2 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(s0_2, vg), Q6_Vqf32_vmpy_VsfVsf(k2, vd0));
            s1_2 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(s1_2, vg), Q6_Vqf32_vmpy_VsfVsf(k2, vd1));
            s0_3 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(s0_3, vg), Q6_Vqf32_vmpy_VsfVsf(k3, vd0));
            s1_3 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(s1_3, vg), Q6_Vqf32_vmpy_VsfVsf(k3, vd1));
            HVX_Vector * restrict sn = (HVX_Vector *) (snap_ptrs[t] + snap_off);
            sn[0] = gdn_wy_qf32_to_f16_clamped(s0_0, s0_1, vh_min, vh_max);
            sn[1] = gdn_wy_qf32_to_f16_clamped(s0_2, s0_3, vh_min, vh_max);
            sn[2] = gdn_wy_qf32_to_f16_clamped(s1_0, s1_1, vh_min, vh_max);
            sn[3] = gdn_wy_qf32_to_f16_clamped(s1_2, s1_3, vh_min, vh_max);
        }
        for (uint32_t t = snap_end; t < B; ++t) {
            const HVX_Vector vg  = Q6_Vqf32_vadd_VsfVsf(hvx_vec_splat_f32(gamma[t]), vzero);
            const HVX_Vector vd0 = hvx_vec_splat_f32(D[t][j + 0u]);
            const HVX_Vector vd1 = hvx_vec_splat_f32(D[t][j + 1u]);
            const HVX_Vector * restrict kt = K[t];
            const HVX_Vector k0 = kt[0], k1 = kt[1], k2 = kt[2], k3 = kt[3];
            s0_0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(s0_0, vg), Q6_Vqf32_vmpy_VsfVsf(k0, vd0));
            s1_0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(s1_0, vg), Q6_Vqf32_vmpy_VsfVsf(k0, vd1));
            s0_1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(s0_1, vg), Q6_Vqf32_vmpy_VsfVsf(k1, vd0));
            s1_1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(s1_1, vg), Q6_Vqf32_vmpy_VsfVsf(k1, vd1));
            s0_2 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(s0_2, vg), Q6_Vqf32_vmpy_VsfVsf(k2, vd0));
            s1_2 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(s1_2, vg), Q6_Vqf32_vmpy_VsfVsf(k2, vd1));
            s0_3 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(s0_3, vg), Q6_Vqf32_vmpy_VsfVsf(k3, vd0));
            s1_3 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(s1_3, vg), Q6_Vqf32_vmpy_VsfVsf(k3, vd1));
        }
        r0[0] = Q6_Vsf_equals_Vqf32(s0_0); r0[1] = Q6_Vsf_equals_Vqf32(s0_1);
        r0[2] = Q6_Vsf_equals_Vqf32(s0_2); r0[3] = Q6_Vsf_equals_Vqf32(s0_3);
        r1[0] = Q6_Vsf_equals_Vqf32(s1_0); r1[1] = Q6_Vsf_equals_Vqf32(s1_1);
        r1[2] = Q6_Vsf_equals_Vqf32(s1_2); r1[3] = Q6_Vsf_equals_Vqf32(s1_3);
    }
}

#define GDN_WY_P2_NS_STEP(T) do {                                                                   \
    const HVX_Vector _d0 = hvx_vec_splat_f32(D[(T)][j + 0u]);                                       \
    const HVX_Vector _d1 = hvx_vec_splat_f32(D[(T)][j + 1u]);                                       \
    const HVX_Vector * restrict _kt = K_cur[(T)];                                                   \
    const HVX_Vector _k0 = _kt[0], _k1 = _kt[1], _k2 = _kt[2], _k3 = _kt[3];                        \
    s0_0 = Q6_Vqf32_vadd_Vqf32Vqf32(s0_0, Q6_Vqf32_vmpy_VsfVsf(_k0, _d0));                          \
    s1_0 = Q6_Vqf32_vadd_Vqf32Vqf32(s1_0, Q6_Vqf32_vmpy_VsfVsf(_k0, _d1));                          \
    s0_1 = Q6_Vqf32_vadd_Vqf32Vqf32(s0_1, Q6_Vqf32_vmpy_VsfVsf(_k1, _d0));                          \
    s1_1 = Q6_Vqf32_vadd_Vqf32Vqf32(s1_1, Q6_Vqf32_vmpy_VsfVsf(_k1, _d1));                          \
    s0_2 = Q6_Vqf32_vadd_Vqf32Vqf32(s0_2, Q6_Vqf32_vmpy_VsfVsf(_k2, _d0));                          \
    s1_2 = Q6_Vqf32_vadd_Vqf32Vqf32(s1_2, Q6_Vqf32_vmpy_VsfVsf(_k2, _d1));                          \
    s0_3 = Q6_Vqf32_vadd_Vqf32Vqf32(s0_3, Q6_Vqf32_vmpy_VsfVsf(_k3, _d0));                          \
    s1_3 = Q6_Vqf32_vadd_Vqf32Vqf32(s1_3, Q6_Vqf32_vmpy_VsfVsf(_k3, _d1));                          \
} while (0)

#define GDN_WY_DEFINE_P2_NS_B(N, STEPS)                                                             \
__attribute__((noinline)) static void gdn_wy_pass2_nosnap_b##N(                                     \
    float * restrict s_work,                                                                        \
    const HVX_Vector (* restrict K)[4],                                                             \
    const float (* restrict D)[128],                                                                \
    float gamma_tot                                                                                 \
) {                                                                                                 \
    const HVX_Vector vg = hvx_vec_splat_f32(gamma_tot);                                             \
    for (uint32_t j = 0u; j < 128u; j += 2u) {                                                      \
        const HVX_Vector (* K_cur)[4] = K;                                                          \
        asm volatile("" : "+r"(K_cur));                                                             \
        HVX_Vector * restrict r0 = (HVX_Vector *) (s_work + (uint64_t) (j + 0u) * 128u);            \
        HVX_Vector * restrict r1 = (HVX_Vector *) (s_work + (uint64_t) (j + 1u) * 128u);            \
        HVX_Vector s0_0 = Q6_Vqf32_vmpy_VsfVsf(r0[0], vg), s0_1 = Q6_Vqf32_vmpy_VsfVsf(r0[1], vg);  \
        HVX_Vector s0_2 = Q6_Vqf32_vmpy_VsfVsf(r0[2], vg), s0_3 = Q6_Vqf32_vmpy_VsfVsf(r0[3], vg);  \
        HVX_Vector s1_0 = Q6_Vqf32_vmpy_VsfVsf(r1[0], vg), s1_1 = Q6_Vqf32_vmpy_VsfVsf(r1[1], vg);  \
        HVX_Vector s1_2 = Q6_Vqf32_vmpy_VsfVsf(r1[2], vg), s1_3 = Q6_Vqf32_vmpy_VsfVsf(r1[3], vg);  \
        STEPS                                                                                       \
        r0[0] = Q6_Vsf_equals_Vqf32(s0_0); r0[1] = Q6_Vsf_equals_Vqf32(s0_1);                       \
        r0[2] = Q6_Vsf_equals_Vqf32(s0_2); r0[3] = Q6_Vsf_equals_Vqf32(s0_3);                       \
        r1[0] = Q6_Vsf_equals_Vqf32(s1_0); r1[1] = Q6_Vsf_equals_Vqf32(s1_1);                       \
        r1[2] = Q6_Vsf_equals_Vqf32(s1_2); r1[3] = Q6_Vsf_equals_Vqf32(s1_3);                       \
    }                                                                                               \
}

GDN_WY_DEFINE_P2_NS_B(2, GDN_WY_P2_NS_STEP(0); GDN_WY_P2_NS_STEP(1);)
GDN_WY_DEFINE_P2_NS_B(3, GDN_WY_P2_NS_STEP(0); GDN_WY_P2_NS_STEP(1); GDN_WY_P2_NS_STEP(2);)
GDN_WY_DEFINE_P2_NS_B(4, GDN_WY_P2_NS_STEP(0); GDN_WY_P2_NS_STEP(1); GDN_WY_P2_NS_STEP(2); GDN_WY_P2_NS_STEP(3);)
GDN_WY_DEFINE_P2_NS_B(5, GDN_WY_P2_NS_STEP(0); GDN_WY_P2_NS_STEP(1); GDN_WY_P2_NS_STEP(2); GDN_WY_P2_NS_STEP(3); GDN_WY_P2_NS_STEP(4);)
GDN_WY_DEFINE_P2_NS_B(6, GDN_WY_P2_NS_STEP(0); GDN_WY_P2_NS_STEP(1); GDN_WY_P2_NS_STEP(2); asm volatile("" : "+r"(K_cur)); GDN_WY_P2_NS_STEP(3); GDN_WY_P2_NS_STEP(4); GDN_WY_P2_NS_STEP(5);)
GDN_WY_DEFINE_P2_NS_B(7, GDN_WY_P2_NS_STEP(0); GDN_WY_P2_NS_STEP(1); GDN_WY_P2_NS_STEP(2); asm volatile("" : "+r"(K_cur)); GDN_WY_P2_NS_STEP(3); GDN_WY_P2_NS_STEP(4); asm volatile("" : "+r"(K_cur)); GDN_WY_P2_NS_STEP(5); GDN_WY_P2_NS_STEP(6);)
GDN_WY_DEFINE_P2_NS_B(8, GDN_WY_P2_NS_STEP(0); GDN_WY_P2_NS_STEP(1); GDN_WY_P2_NS_STEP(2); asm volatile("" : "+r"(K_cur)); GDN_WY_P2_NS_STEP(3); GDN_WY_P2_NS_STEP(4); asm volatile("" : "+r"(K_cur)); GDN_WY_P2_NS_STEP(5); GDN_WY_P2_NS_STEP(6); GDN_WY_P2_NS_STEP(7);)

#undef GDN_WY_DEFINE_P2_NS_B
#undef GDN_WY_P2_NS_STEP

static inline HVX_Vector gdn_wy_dot_4vec_sf(const HVX_Vector * restrict a, const HVX_Vector * restrict b) {
    HVX_Vector s0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(a[0], b[0]), Q6_Vqf32_vmpy_VsfVsf(a[1], b[1]));
    HVX_Vector s1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(a[2], b[2]), Q6_Vqf32_vmpy_VsfVsf(a[3], b[3]));
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(s0, s1));
}

static inline void gdn_wy_dots_into_l1(
    const HVX_Vector (* restrict K)[4],
    uint32_t count,
    const HVX_Vector * restrict target,
    float * restrict out
) {
    HVX_Vector_x4 x0;
    x0.v[0] = (count > 0u) ? gdn_wy_dot_4vec_sf(K[0], target) : Q6_V_vzero();
    x0.v[1] = (count > 1u) ? gdn_wy_dot_4vec_sf(K[1], target) : Q6_V_vzero();
    x0.v[2] = (count > 2u) ? gdn_wy_dot_4vec_sf(K[2], target) : Q6_V_vzero();
    x0.v[3] = (count > 3u) ? gdn_wy_dot_4vec_sf(K[3], target) : Q6_V_vzero();
    HVX_Vector r0 = hvx_vec_reduce_sum_f32x4(x0);
    hvx_vec_store_u(out, 4u * sizeof(float), r0);
    if (count > 4u) {
        HVX_Vector_x4 x1;
        x1.v[0] = gdn_wy_dot_4vec_sf(K[4], target);
        x1.v[1] = (count > 5u) ? gdn_wy_dot_4vec_sf(K[5], target) : Q6_V_vzero();
        x1.v[2] = (count > 6u) ? gdn_wy_dot_4vec_sf(K[6], target) : Q6_V_vzero();
        x1.v[3] = (count > 7u) ? gdn_wy_dot_4vec_sf(K[7], target) : Q6_V_vzero();
        HVX_Vector r1 = hvx_vec_reduce_sum_f32x4(x1);
        hvx_vec_store_u(out + 4u, 4u * sizeof(float), r1);
    }
}

// Returns true if WY executed the block; returns false (leaving s_work untouched)
// if any decay gate is non-finite or > 2.0f so caller can fall back sequentially.
__attribute__((noinline)) static bool gdn_wy_step_block_128(
    float * restrict s_work,
    float * const * restrict attn_ptrs,
    const float * const * restrict q_ptrs,
    const float * const * restrict k_ptrs,
    const float * const * restrict v_ptrs,
    const float * restrict g_vals,
    const float * restrict beta_vals,
    uint8_t * const * restrict snap_ptrs,
    uint32_t B,
    uint32_t snap_start,
    uint32_t snap_end,
    float scale,
    uint32_t l2_norm_mode,
    float l2_eps,
    bool no_state_out,
    uint8_t * restrict vtcm_scratch
) {
    assert(B >= 2u && B <= GDN_WY_MAX_BLOCK);
    assert(snap_start <= snap_end && snap_end <= B);
    assert(((uintptr_t) s_work & 127u) == 0);
    assert(((uintptr_t) vtcm_scratch & 127u) == 0);

    HVX_VectorAlias g_buf;
    HVX_VectorAlias gamma;
    for (uint32_t t = 0u; t < 32u; ++t) {
        g_buf.fp32[t] = (t < B) ? g_vals[t] : 0.0f;
    }
    gamma.v = hvx_vec_exp_f32(g_buf.v);

    for (uint32_t t = 0u; t < B; ++t) {
        if (!(gamma.fp32[t] >= 0.0f && gamma.fp32[t] <= 2.0f)) {
            return false;
        }
    }

    HVX_Vector (* W)[4] = (HVX_Vector (*)[4]) (vtcm_scratch + 0u);
    HVX_Vector (* M)[4] = (HVX_Vector (*)[4]) (vtcm_scratch + 8192u);
    HVX_Vector *  tmp64 = (HVX_Vector *)      (vtcm_scratch + 16384u);

    const HVX_Vector veps = hvx_vec_splat_f32(l2_eps);
    for (uint32_t t = 0u; t < B; ++t) {
        HVX_Vector k0 = hvx_vmemu(k_ptrs[t] +  0u), k1 = hvx_vmemu(k_ptrs[t] + 32u);
        HVX_Vector k2 = hvx_vmemu(k_ptrs[t] + 64u), k3 = hvx_vmemu(k_ptrs[t] + 96u);
        HVX_Vector q0 = hvx_vmemu(q_ptrs[t] +  0u), q1 = hvx_vmemu(q_ptrs[t] + 32u);
        HVX_Vector q2 = hvx_vmemu(q_ptrs[t] + 64u), q3 = hvx_vmemu(q_ptrs[t] + 96u);
        if (l2_norm_mode != HTP_GDN_L2_NORM_NONE) {
            HVX_Vector sk = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(k0, k0), Q6_Vqf32_vmpy_VsfVsf(k1, k1)),
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(k2, k2), Q6_Vqf32_vmpy_VsfVsf(k3, k3))));
            HVX_Vector sq = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(q0, q0), Q6_Vqf32_vmpy_VsfVsf(q1, q1)),
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(q2, q2), Q6_Vqf32_vmpy_VsfVsf(q3, q3))));
            HVX_Vector_x4 xnorm;
            xnorm.v[0] = sk;
            xnorm.v[1] = sq;
            xnorm.v[2] = Q6_V_vzero();
            xnorm.v[3] = Q6_V_vzero();
            HVX_Vector vsum2 = hvx_vec_reduce_sum_f32x4(xnorm);
            HVX_Vector vinv  = (l2_norm_mode == HTP_GDN_L2_NORM_RMS_SCALE)
                ? hvx_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vsum2, veps)))
                : hvx_vec_inverse_f32(Q6_Vsf_vmax_VsfVsf(hvx_vec_inverse_f32(hvx_vec_rsqrt_f32(vsum2)), veps));
            HVX_Vector vinv_k = hvx_vec_repl4(vinv);
            HVX_Vector vinv_q = hvx_vec_repl4(Q6_V_vror_VR(vinv, 4));
            k0 = hvx_vec_mul_f32_f32(k0, vinv_k); k1 = hvx_vec_mul_f32_f32(k1, vinv_k);
            k2 = hvx_vec_mul_f32_f32(k2, vinv_k); k3 = hvx_vec_mul_f32_f32(k3, vinv_k);
            q0 = hvx_vec_mul_f32_f32(q0, vinv_q); q1 = hvx_vec_mul_f32_f32(q1, vinv_q);
            q2 = hvx_vec_mul_f32_f32(q2, vinv_q); q3 = hvx_vec_mul_f32_f32(q3, vinv_q);
        }
        W[t][0]     = k0; W[t][1]     = k1; W[t][2]     = k2; W[t][3]     = k3;
        W[B + t][0] = q0; W[B + t][1] = q1; W[B + t][2] = q2; W[B + t][3] = q3;
    }

    // Pass 1: M[0..B-1] = S0 * K, M[B..2B-1] = S0 * Q
    gdn_wy_pass1_dots_128(s_work, (const HVX_Vector (*)[4]) W, 2u * B, M, tmp64);

    // Precompute all kk[t][0..t-1] and kq[t][0..t] into L1D before scalar reads
    float kk[GDN_WY_MAX_BLOCK][GDN_WY_MAX_BLOCK] __attribute__((aligned(128)));
    float kq[GDN_WY_MAX_BLOCK][GDN_WY_MAX_BLOCK] __attribute__((aligned(128)));
    for (uint32_t t = 1u; t < B; ++t) {
        gdn_wy_dots_into_l1((const HVX_Vector (*)[4]) W, t, W[t], kk[t]);
    }
    for (uint32_t t = 0u; t < B; ++t) {
        gdn_wy_dots_into_l1((const HVX_Vector (*)[4]) W, t + 1u, W[B + t], kq[t]);
    }

    // Step 2: WY recurrence on L1D stack -> D.f[0..B-1][128] and attn_out[0..B-1][128]
    union {
        HVX_Vector v[GDN_WY_MAX_BLOCK][4];
        float      f[GDN_WY_MAX_BLOCK][128];
    } D __attribute__((aligned(128)));
    float gpow[GDN_WY_MAX_BLOCK][GDN_WY_MAX_BLOCK];
    float gpref[GDN_WY_MAX_BLOCK];
    const HVX_Vector vscale = hvx_vec_splat_f32(scale);

    for (uint32_t t = 0u; t < B; ++t) {
        const float gt = gamma.fp32[t];
        gpref[t]       = (t == 0u) ? gt : (gpref[t - 1u] * gt);
        gpow[t][t]     = 1.0f;
        for (uint32_t u = 0u; u < t; ++u) {
            gpow[t][u] = gpow[t - 1u][u] * gt;
        }

        const HVX_Vector vg_pref = hvx_vec_splat_f32(gpref[t]);
        HVX_Vector kv0 = Q6_Vqf32_vmpy_VsfVsf(M[t][0], vg_pref);
        HVX_Vector kv1 = Q6_Vqf32_vmpy_VsfVsf(M[t][1], vg_pref);
        HVX_Vector kv2 = Q6_Vqf32_vmpy_VsfVsf(M[t][2], vg_pref);
        HVX_Vector kv3 = Q6_Vqf32_vmpy_VsfVsf(M[t][3], vg_pref);
        for (uint32_t u = 0u; u < t; ++u) {
            const HVX_Vector vc = hvx_vec_splat_f32(gpow[t][u] * kk[t][u]);
            kv0 = Q6_Vqf32_vadd_Vqf32Vqf32(kv0, Q6_Vqf32_vmpy_VsfVsf(D.v[u][0], vc));
            kv1 = Q6_Vqf32_vadd_Vqf32Vqf32(kv1, Q6_Vqf32_vmpy_VsfVsf(D.v[u][1], vc));
            kv2 = Q6_Vqf32_vadd_Vqf32Vqf32(kv2, Q6_Vqf32_vmpy_VsfVsf(D.v[u][2], vc));
            kv3 = Q6_Vqf32_vadd_Vqf32Vqf32(kv3, Q6_Vqf32_vmpy_VsfVsf(D.v[u][3], vc));
        }

        const HVX_Vector vbeta = hvx_vec_splat_f32(beta_vals[t]);
        HVX_Vector v0 = hvx_vmemu(v_ptrs[t] +  0u), v1 = hvx_vmemu(v_ptrs[t] + 32u);
        HVX_Vector v2 = hvx_vmemu(v_ptrs[t] + 64u), v3 = hvx_vmemu(v_ptrs[t] + 96u);
        D.v[t][0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(v0, Q6_Vsf_equals_Vqf32(kv0))), vbeta));
        D.v[t][1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(v1, Q6_Vsf_equals_Vqf32(kv1))), vbeta));
        D.v[t][2] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(v2, Q6_Vsf_equals_Vqf32(kv2))), vbeta));
        D.v[t][3] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(v3, Q6_Vsf_equals_Vqf32(kv3))), vbeta));

        HVX_Vector o0 = Q6_Vqf32_vmpy_VsfVsf(M[B + t][0], vg_pref);
        HVX_Vector o1 = Q6_Vqf32_vmpy_VsfVsf(M[B + t][1], vg_pref);
        HVX_Vector o2 = Q6_Vqf32_vmpy_VsfVsf(M[B + t][2], vg_pref);
        HVX_Vector o3 = Q6_Vqf32_vmpy_VsfVsf(M[B + t][3], vg_pref);
        for (uint32_t u = 0u; u <= t; ++u) {
            const HVX_Vector vc = hvx_vec_splat_f32(gpow[t][u] * kq[t][u]);
            o0 = Q6_Vqf32_vadd_Vqf32Vqf32(o0, Q6_Vqf32_vmpy_VsfVsf(D.v[u][0], vc));
            o1 = Q6_Vqf32_vadd_Vqf32Vqf32(o1, Q6_Vqf32_vmpy_VsfVsf(D.v[u][1], vc));
            o2 = Q6_Vqf32_vadd_Vqf32Vqf32(o2, Q6_Vqf32_vmpy_VsfVsf(D.v[u][2], vc));
            o3 = Q6_Vqf32_vadd_Vqf32Vqf32(o3, Q6_Vqf32_vmpy_VsfVsf(D.v[u][3], vc));
        }
        hvx_vec_store_u(attn_ptrs[t] +  0u, 128u, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(o0), vscale)));
        hvx_vec_store_u(attn_ptrs[t] + 32u, 128u, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(o1), vscale)));
        hvx_vec_store_u(attn_ptrs[t] + 64u, 128u, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(o2), vscale)));
        hvx_vec_store_u(attn_ptrs[t] + 96u, 128u, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(o3), vscale)));
    }

    if (no_state_out) {
        return true;
    }

    // Pass 2: update recurrent state S_0 -> S_B (and emit FP16 snapshots if requested)
    if (snap_start < snap_end) {
        if (snap_start == 0u && snap_end == B - 1u) {
            switch (B) {
                case 2u: gdn_wy_pass2_snap_b2(s_work, (const HVX_Vector (*)[4]) W, (const float (*)[128]) D.f, gamma.fp32, snap_ptrs); break;
                case 3u: gdn_wy_pass2_snap_b3(s_work, (const HVX_Vector (*)[4]) W, (const float (*)[128]) D.f, gamma.fp32, snap_ptrs); break;
                case 4u: gdn_wy_pass2_snap_b4(s_work, (const HVX_Vector (*)[4]) W, (const float (*)[128]) D.f, gamma.fp32, snap_ptrs); break;
                case 5u: gdn_wy_pass2_snap_b5(s_work, (const HVX_Vector (*)[4]) W, (const float (*)[128]) D.f, gamma.fp32, snap_ptrs); break;
                case 6u: gdn_wy_pass2_snap_b6(s_work, (const HVX_Vector (*)[4]) W, (const float (*)[128]) D.f, gamma.fp32, snap_ptrs); break;
                case 7u: gdn_wy_pass2_snap_b7(s_work, (const HVX_Vector (*)[4]) W, (const float (*)[128]) D.f, gamma.fp32, snap_ptrs); break;
                case 8u: gdn_wy_pass2_snap_b8(s_work, (const HVX_Vector (*)[4]) W, (const float (*)[128]) D.f, gamma.fp32, snap_ptrs); break;
                default: break;
            }
        } else {
            gdn_wy_pass2_snap_generic_128(s_work, (const HVX_Vector (*)[4]) W, (const float (*)[128]) D.f, gamma.fp32, snap_ptrs, B, snap_start, snap_end);
        }
    } else {
        for (uint32_t u = 0u; u + 1u < B; ++u) {
            const HVX_Vector vc = hvx_vec_splat_f32(gpow[B - 1u][u]);
            D.v[u][0] = hvx_vec_mul_f32_f32(D.v[u][0], vc);
            D.v[u][1] = hvx_vec_mul_f32_f32(D.v[u][1], vc);
            D.v[u][2] = hvx_vec_mul_f32_f32(D.v[u][2], vc);
            D.v[u][3] = hvx_vec_mul_f32_f32(D.v[u][3], vc);
        }
        switch (B) {
            case 2u: gdn_wy_pass2_nosnap_b2(s_work, (const HVX_Vector (*)[4]) W, (const float (*)[128]) D.f, gpref[B - 1u]); break;
            case 3u: gdn_wy_pass2_nosnap_b3(s_work, (const HVX_Vector (*)[4]) W, (const float (*)[128]) D.f, gpref[B - 1u]); break;
            case 4u: gdn_wy_pass2_nosnap_b4(s_work, (const HVX_Vector (*)[4]) W, (const float (*)[128]) D.f, gpref[B - 1u]); break;
            case 5u: gdn_wy_pass2_nosnap_b5(s_work, (const HVX_Vector (*)[4]) W, (const float (*)[128]) D.f, gpref[B - 1u]); break;
            case 6u: gdn_wy_pass2_nosnap_b6(s_work, (const HVX_Vector (*)[4]) W, (const float (*)[128]) D.f, gpref[B - 1u]); break;
            case 7u: gdn_wy_pass2_nosnap_b7(s_work, (const HVX_Vector (*)[4]) W, (const float (*)[128]) D.f, gpref[B - 1u]); break;
            case 8u: gdn_wy_pass2_nosnap_b8(s_work, (const HVX_Vector (*)[4]) W, (const float (*)[128]) D.f, gpref[B - 1u]); break;
            default: break;
        }
    }
    return true;
}

// Readonly batched query against S_0 (S_v == 128, B = 1..8): attn_out[t] = scale * S_0 @ norm(q[t]).
// Reuses gdn_wy_pass1_dots_128 directly on VTCM state (no recurrence, no Pass 2, no state writeback).
__attribute__((noinline)) static void gdn_readonly_query_block_128(
    const float * restrict s_work,
    float * const * restrict attn_ptrs,
    const float * const * restrict q_ptrs,
    uint32_t B,
    float scale,
    uint32_t l2_norm_mode,
    float l2_eps,
    uint8_t * restrict vtcm_scratch
) {
    assert(B >= 1u && B <= GDN_WY_MAX_BLOCK);
    assert(((uintptr_t) s_work & 127u) == 0);
    assert(((uintptr_t) vtcm_scratch & 127u) == 0);

    HVX_Vector (* W)[4] = (HVX_Vector (*)[4]) (vtcm_scratch + 0u);
    HVX_Vector (* M)[4] = (HVX_Vector (*)[4]) (vtcm_scratch + 8192u);
    HVX_Vector *  tmp64 = (HVX_Vector *)      (vtcm_scratch + 16384u);

    const HVX_Vector veps = hvx_vec_splat_f32(l2_eps);
    for (uint32_t t = 0u; t < B; ++t) {
        HVX_Vector q0 = hvx_vmemu(q_ptrs[t] +  0u), q1 = hvx_vmemu(q_ptrs[t] + 32u);
        HVX_Vector q2 = hvx_vmemu(q_ptrs[t] + 64u), q3 = hvx_vmemu(q_ptrs[t] + 96u);
        if (l2_norm_mode != HTP_GDN_L2_NORM_NONE) {
            HVX_Vector sq = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(q0, q0), Q6_Vqf32_vmpy_VsfVsf(q1, q1)),
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(q2, q2), Q6_Vqf32_vmpy_VsfVsf(q3, q3))));
            HVX_Vector_x4 xnorm;
            xnorm.v[0] = sq;
            xnorm.v[1] = Q6_V_vzero();
            xnorm.v[2] = Q6_V_vzero();
            xnorm.v[3] = Q6_V_vzero();
            HVX_Vector vsum2 = hvx_vec_reduce_sum_f32x4(xnorm);
            HVX_Vector vinv  = (l2_norm_mode == HTP_GDN_L2_NORM_RMS_SCALE)
                ? hvx_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vsum2, veps)))
                : hvx_vec_inverse_f32(Q6_Vsf_vmax_VsfVsf(hvx_vec_inverse_f32(hvx_vec_rsqrt_f32(vsum2)), veps));
            HVX_Vector vinv_q = hvx_vec_repl4(vinv);
            q0 = hvx_vec_mul_f32_f32(q0, vinv_q); q1 = hvx_vec_mul_f32_f32(q1, vinv_q);
            q2 = hvx_vec_mul_f32_f32(q2, vinv_q); q3 = hvx_vec_mul_f32_f32(q3, vinv_q);
        }
        W[t][0] = q0; W[t][1] = q1; W[t][2] = q2; W[t][3] = q3;
    }

    uint32_t n_cols = B;
    if (n_cols & 1u) {
        W[n_cols][0] = Q6_V_vzero(); W[n_cols][1] = Q6_V_vzero();
        W[n_cols][2] = Q6_V_vzero(); W[n_cols][3] = Q6_V_vzero();
        n_cols++;
    }

    gdn_wy_pass1_dots_128(s_work, (const HVX_Vector (*)[4]) W, n_cols, M, tmp64);

    const HVX_Vector vscale = hvx_vec_splat_f32(scale);
    for (uint32_t t = 0u; t < B; ++t) {
        hvx_vec_store_u(attn_ptrs[t] +  0u, 128u, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(M[t][0], vscale)));
        hvx_vec_store_u(attn_ptrs[t] + 32u, 128u, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(M[t][1], vscale)));
        hvx_vec_store_u(attn_ptrs[t] + 64u, 128u, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(M[t][2], vscale)));
        hvx_vec_store_u(attn_ptrs[t] + 96u, 128u, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(M[t][3], vscale)));
    }
}

static void gated_delta_net_f32_pp_thread(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct htp_gdn_context * gctx = (struct htp_gdn_context *) data;
    struct htp_ops_context * octx = gctx->octx;
    const struct htp_gdn_kernel_params * kparams = gctx->kparams;

    const struct htp_tensor * q     = octx->src[0];
    const struct htp_tensor * k     = octx->src[1];
    const struct htp_tensor * v     = octx->src[2];
    const struct htp_tensor * g     = octx->src[3];
    const struct htp_tensor * beta  = octx->src[4];
    const struct htp_tensor * dst   = octx->dst;

    const uint32_t S_v      = kparams->S_v;
    const uint32_t H        = kparams->H;
    const uint32_t n_tokens = kparams->n_tokens;
    const uint32_t K        = kparams->K;
    const uint32_t row_end  = gctx->row_start + gctx->nrows;

    if (ith >= gctx->nrows) {
        return;
    }

    const float scale = kparams->scale;
    float * dst_base  = (float *) (uintptr_t) dst->data;

    dma_queue * dma_q = th->dma_q;
    const struct htp_gdn_vtcm_layout * layout = &gctx->layout;
    float * s_work[2];
    s_work[0] = (float *) (gctx->vtcm_base + layout->bytes_per_hvx * ith);
    s_work[1] = s_work[0] + layout->state_aligned / sizeof(float);

    const struct fastdiv_values * fd_H   = &kparams->div_H;
    const struct fastdiv_values * fd_q1  = &kparams->div_q1;
    const struct fastdiv_values * fd_k1  = &kparams->div_k1;
    const struct fastdiv_values * fd_rq3 = &kparams->div_rq3;
    const struct fastdiv_values * fd_rk3 = &kparams->div_rk3;

    const uint64_t state_size_per_snap = (uint64_t) kparams->state_size_per_snap;
    const dma_addr_t state_out_dma_base = gctx->state_out_dma_base;
    const dma_addr_t snap_out_dma_base  = gctx->snap_out_dma_base;
    const size_t f16_in_off = layout->state_aligned - gctx->state_f16_aligned;

    struct htp_thread_trace * tr = th->trace;
    const bool tree_verify    = (kparams->flags & HTP_GDN_FLAG_TREE_VERIFY)    != 0;
    const bool no_state_out   = (kparams->flags & HTP_GDN_FLAG_NO_STATE_OUT)   != 0;
    const bool readonly_query = (kparams->flags & HTP_GDN_FLAG_READONLY_QUERY) != 0;

    if (gctx->dma_snap_max > 0) {
        const size_t   sa         = layout->state_aligned;
        const size_t   snap_sa    = gctx->snap_slot_aligned;
        const uint32_t max_snaps  = gctx->dma_snap_max;
        const uint32_t state_vecs = (S_v * S_v) / (128u / sizeof(float));
        uint8_t * th_vtcm         = (uint8_t *) octx->ctx->vtcm_base + (size_t) ith * gctx->dma_snap_stride;
        float * s_work3[3] = {
            (float *) (th_vtcm + 0 * sa),
            (float *) (th_vtcm + 1 * sa),
            (float *) (th_vtcm + 2 * sa),
        };
        float * tree_root_f32[2] = {
            (float *) (th_vtcm + 3 * sa),
            (float *) (th_vtcm + 4 * sa),
        };
        const size_t snap_bank_off = tree_verify ? (5u * sa) : (3u * sa);
        uint8_t * snap_bank[2] = {
            th_vtcm + snap_bank_off,
            th_vtcm + snap_bank_off + (size_t) max_snaps * snap_sa,
        };

        uint32_t ir_prefetch = gctx->row_start + ith;
        if (ir_prefetch < row_end) {
            const uint32_t piv1 = fastmodulo(ir_prefetch, H, fd_H);
            const uint32_t piv3 = fastdiv(ir_prefetch, fd_H);
            gdn_dma_push_state_in(dma_q, s_work3[0], gctx, piv1, piv3);
            ir_prefetch += nth;
        }

        uint32_t pending_writes[2] = { 0, 0 };
        uint32_t head_idx = 0;

        for (uint32_t ir = gctx->row_start + ith; ir < row_end; ir += nth, ++head_idx) {
            const uint32_t bank = head_idx & 1u;
            const uint32_t widx = head_idx % 3u;

            if (head_idx >= 2u) {
                for (uint32_t pw = 0; pw < pending_writes[bank]; ++pw) {
                    dma_queue_pop(dma_q);
                }
                pending_writes[bank] = 0;
            }

            // Wait for input state fetch of this head
            dma_queue_pop(dma_q);

            // Prefetch next head into the free work slot (widx + 1) % 3
            if (ir_prefetch < row_end) {
                const uint32_t next_widx = (widx == 2u) ? 0u : (widx + 1u);
                const uint32_t piv1 = fastmodulo(ir_prefetch, H, fd_H);
                const uint32_t piv3 = fastdiv(ir_prefetch, fd_H);
                gdn_dma_push_state_in(dma_q, s_work3[next_widx], gctx, piv1, piv3);
                ir_prefetch += nth;
            }

            float * s_work_curr = s_work3[widx];
            if (gctx->state_in_is_f16) {
                gdn_convert_f16_to_f32_inplace_a(s_work_curr, (const uint8_t *) s_work_curr + f16_in_off, S_v * S_v);
            }

            const uint32_t iv1 = fastmodulo(ir, H, fd_H);
            const uint32_t iv3 = fastdiv(ir, fd_H);
            const uint32_t iq1 = fastmodulo(iv1, q->ne[1], fd_q1);
            const uint32_t ik1 = fastmodulo(iv1, k->ne[1], fd_k1);
            const uint32_t iq3 = fastdiv(iv3, fd_rq3);
            const uint32_t ik3 = fastdiv(iv3, fd_rk3);

            const uint64_t head_elems = ((uint64_t) iv3 * H + iv1) * S_v * S_v;
            dma_addr_t s_out = state_out_dma_base + head_elems * sizeof(float);
            float * attn_data = dst_base + ((uint64_t) iv3 * n_tokens * H + iv1) * S_v;

            uint32_t snap_used = 0;
            uint32_t n_writes  = 0;

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) ir);
            if (gctx->wy_enabled && !tree_verify && !kparams->kda && S_v == 128u &&
                gctx->snap_out_is_f16 && ((uintptr_t) s_work_curr & 127u) == 0) {
                uint8_t * wy_scratch = th_vtcm + gctx->wy_scratch_off;
                const uint8_t * q_head_base = (const uint8_t *) (uintptr_t) q->data +
                        (uint64_t) iq3 * q->nb[3] + (uint64_t) iq1 * q->nb[1];
                const uint8_t * k_head_base = (const uint8_t *) (uintptr_t) k->data +
                        (uint64_t) ik3 * k->nb[3] + (uint64_t) ik1 * k->nb[1];
                const uint8_t * v_head_base = (const uint8_t *) (uintptr_t) v->data +
                        (uint64_t) iv3 * v->nb[3] + (uint64_t) iv1 * v->nb[1];
                const uint8_t * g_head_base = (const uint8_t *) (uintptr_t) g->data +
                        (uint64_t) iv3 * g->nb[3] + (uint64_t) iv1 * g->nb[1];
                const uint8_t * b_head_base = (const uint8_t *) (uintptr_t) beta->data +
                        (uint64_t) iv3 * beta->nb[3] + (uint64_t) iv1 * beta->nb[1];

                uint32_t t0 = 0u;
                while (t0 < n_tokens) {
                    const uint32_t B = MIN(GDN_WY_MAX_BLOCK, n_tokens - t0);
                    bool did_wy = false;
                    if (B >= 2u) {
                        const float * q_ptrs[GDN_WY_MAX_BLOCK];
                        const float * k_ptrs[GDN_WY_MAX_BLOCK];
                        const float * v_ptrs[GDN_WY_MAX_BLOCK];
                        float *       a_ptrs[GDN_WY_MAX_BLOCK];
                        uint8_t *     s_ptrs[GDN_WY_MAX_BLOCK];
                        float         g_vals[GDN_WY_MAX_BLOCK];
                        float         b_vals[GDN_WY_MAX_BLOCK];
                        uint32_t      snap_start = B;
                        uint32_t      snap_end   = B;
                        uint32_t      snap_local = snap_used;

                        for (uint32_t bi = 0u; bi < B; ++bi) {
                            const uint32_t t = t0 + bi;
                            q_ptrs[bi] = (const float *) (q_head_base + (uint64_t) t * q->nb[2]);
                            k_ptrs[bi] = (const float *) (k_head_base + (uint64_t) t * k->nb[2]);
                            v_ptrs[bi] = (const float *) (v_head_base + (uint64_t) t * v->nb[2]);
                            g_vals[bi] = *(const float *) (g_head_base + (uint64_t) t * g->nb[2]);
                            b_vals[bi] = *(const float *) (b_head_base + (uint64_t) t * beta->nb[2]);
                            a_ptrs[bi] = attn_data + (uint64_t) bi * S_v * H;

                            const int64_t target_slot = (int64_t) n_tokens - 1 - (int64_t) t;
                            if (target_slot > 0 && target_slot < (int64_t) K) {
                                if (snap_start == B) {
                                    snap_start = bi;
                                }
                                snap_end   = bi + 1u;
                                s_ptrs[bi] = snap_bank[bank] + (size_t) snap_local * snap_sa;
                                snap_local++;
                            } else {
                                s_ptrs[bi] = NULL;
                            }
                        }

                        if (gdn_wy_step_block_128(s_work_curr, a_ptrs, q_ptrs, k_ptrs, v_ptrs,
                                                  g_vals, b_vals, s_ptrs, B, snap_start, snap_end,
                                                  scale, kparams->l2_norm_qk, kparams->l2_eps, false, wy_scratch)) {
                            for (uint32_t bi = snap_start; bi < snap_end; ++bi) {
                                const int64_t target_slot = (int64_t) n_tokens - 1 - (int64_t) (t0 + bi);
                                dma_addr_t curr_state_dma = snap_out_dma_base +
                                        ((uint64_t) (target_slot - 1) * state_size_per_snap + head_elems) * sizeof(__fp16);
                                dma_queue_push(dma_q, dma_make_data(curr_state_dma, s_ptrs[bi]),
                                               S_v * sizeof(__fp16), S_v * sizeof(__fp16),
                                               S_v * sizeof(__fp16), S_v);
                                snap_used++;
                                n_writes++;
                            }
                            attn_data += (uint64_t) B * S_v * H;
                            did_wy = true;
                        }
                    }

                    if (!did_wy) {
                        for (uint32_t bi = 0u; bi < B; ++bi) {
                            const uint32_t t = t0 + bi;
                            const float * q_t = (const float *) (q_head_base + (uint64_t) t * q->nb[2]);
                            const float * k_t = (const float *) (k_head_base + (uint64_t) t * k->nb[2]);
                            const float * v_t = (const float *) (v_head_base + (uint64_t) t * v->nb[2]);
                            const float * g_t = (const float *) (g_head_base + (uint64_t) t * g->nb[2]);
                            const float beta_val = *(const float *) (b_head_base + (uint64_t) t * beta->nb[2]);

                            const int64_t target_slot = (int64_t) n_tokens - 1 - (int64_t) t;
                            const bool save_snap = (target_slot > 0 && target_slot < (int64_t) K);
                            uint8_t * sdst = save_snap ? (snap_bank[bank] + (size_t) snap_used * snap_sa) : NULL;

                            gdn_step_scalar_128_f32(s_work_curr, attn_data, q_t, k_t, v_t, g_t, beta_val, scale, sdst,
                                                    kparams->l2_norm_qk, kparams->l2_eps);
                            if (save_snap) {
                                dma_addr_t curr_state_dma = snap_out_dma_base +
                                        ((uint64_t) (target_slot - 1) * state_size_per_snap + head_elems) * sizeof(__fp16);
                                dma_queue_push(dma_q, dma_make_data(curr_state_dma, sdst),
                                               S_v * sizeof(__fp16), S_v * sizeof(__fp16),
                                               S_v * sizeof(__fp16), S_v);
                                snap_used++;
                                n_writes++;
                            }
                            attn_data += (uint64_t) S_v * H;
                        }
                    }
                    t0 += B;
                }
            } else {
            for (uint32_t t = 0; t < n_tokens; ++t) {
                if (tree_verify && t > 0u) {
                    const int8_t p = kparams->tree_parent[t];
                    if (p != (int8_t) (t - 1u)) {
                        if (p == 0) {
                            const HVX_Vector * restrict sv = (const HVX_Vector *) tree_root_f32[bank];
                            HVX_Vector * restrict dv       = (HVX_Vector *) s_work_curr;
                            for (uint32_t v_i = 0; v_i < state_vecs; ++v_i) {
                                dv[v_i] = sv[v_i];
                            }
                        } else {
                            const uint8_t * psrc = snap_bank[bank] + (size_t) (p - 1) * snap_sa;
                            if (gctx->snap_out_is_f16) {
                                gdn_convert_f16_to_f32_inplace_a(s_work_curr, psrc, S_v * S_v);
                            } else {
                                const HVX_Vector * restrict sv = (const HVX_Vector *) psrc;
                                HVX_Vector * restrict dv       = (HVX_Vector *) s_work_curr;
                                for (uint32_t v_i = 0; v_i < state_vecs; ++v_i) {
                                    dv[v_i] = sv[v_i];
                                }
                            }
                        }
                    }
                }

                const float * q_t = (const float *) ((const uint8_t *) (uintptr_t) q->data +
                        (uint64_t) iq3 * q->nb[3] + (uint64_t) t * q->nb[2] + (uint64_t) iq1 * q->nb[1]);
                const float * k_t = (const float *) ((const uint8_t *) (uintptr_t) k->data +
                        (uint64_t) ik3 * k->nb[3] + (uint64_t) t * k->nb[2] + (uint64_t) ik1 * k->nb[1]);
                const float * v_t = (const float *) ((const uint8_t *) (uintptr_t) v->data +
                        (uint64_t) iv3 * v->nb[3] + (uint64_t) t * v->nb[2] + (uint64_t) iv1 * v->nb[1]);
                const float * g_t = (const float *) ((const uint8_t *) (uintptr_t) g->data +
                        (uint64_t) iv3 * g->nb[3] + (uint64_t) t * g->nb[2] + (uint64_t) iv1 * g->nb[1]);
                const float beta_val = *(const float *) ((const uint8_t *) (uintptr_t) beta->data +
                        (uint64_t) iv3 * beta->nb[3] + (uint64_t) t * beta->nb[2] + (uint64_t) iv1 * beta->nb[1]);

                const int64_t target_slot = tree_verify ? (int64_t) t : ((int64_t) n_tokens - 1 - (int64_t) t);
                const bool save_snap = (target_slot > 0 && target_slot < (int64_t) K);
                uint8_t * sdst = save_snap
                    ? (snap_bank[bank] + (size_t) (tree_verify ? (t - 1u) : snap_used) * snap_sa)
                    : NULL;
                const bool fused_f16_snap = save_snap && gctx->snap_out_is_f16 &&
                                            !kparams->kda && S_v == 128u &&
                                            ((uintptr_t) s_work_curr & 127u) == 0 &&
                                            ((uintptr_t) sdst & 127u) == 0;

                if (kparams->kda) {
                    gdn_step_kda_f32(s_work_curr, attn_data, q_t, k_t, v_t, g_t, beta_val, scale, S_v);
                } else if (fused_f16_snap) {
                    gdn_step_scalar_128_f32(s_work_curr, attn_data, q_t, k_t, v_t, g_t, beta_val, scale, sdst,
                                            kparams->l2_norm_qk, kparams->l2_eps);
                } else {
                    gdn_step_scalar_f32(s_work_curr, attn_data, q_t, k_t, v_t, g_t, beta_val, scale, S_v,
                                        kparams->l2_norm_qk, kparams->l2_eps);
                }

                if (tree_verify && t == 0u) {
                    // Preserve root (node 0) in FP32 VTCM for branching children and write live slot 0.
                    const HVX_Vector * restrict sv = (const HVX_Vector *) s_work_curr;
                    HVX_Vector * restrict dv       = (HVX_Vector *) tree_root_f32[bank];
                    for (uint32_t v_i = 0; v_i < state_vecs; ++v_i) {
                        dv[v_i] = sv[v_i];
                    }
                    dma_queue_push(dma_q, dma_make_data(s_out, tree_root_f32[bank]),
                                   S_v * sizeof(float), S_v * sizeof(float),
                                   S_v * sizeof(float), S_v);
                    n_writes++;
                }

                if (save_snap) {
                    if (gctx->snap_out_is_f16) {
                        if (!fused_f16_snap) {
                            gdn_convert_f32_to_f16_clamped_a(sdst, s_work_curr, S_v * S_v);
                        }
                        dma_addr_t curr_state_dma = snap_out_dma_base +
                                ((uint64_t) (target_slot - 1) * state_size_per_snap + head_elems) * sizeof(__fp16);
                        dma_queue_push(dma_q, dma_make_data(curr_state_dma, sdst),
                                       S_v * sizeof(__fp16), S_v * sizeof(__fp16),
                                       S_v * sizeof(__fp16), S_v);
                    } else {
                        const HVX_Vector * restrict sv = (const HVX_Vector *) s_work_curr;
                        HVX_Vector * restrict dv = (HVX_Vector *) sdst;
                        for (uint32_t v_i = 0; v_i < state_vecs; ++v_i) {
                            dv[v_i] = sv[v_i];
                        }
                        dma_addr_t curr_state_dma = snap_out_dma_base +
                                ((uint64_t) target_slot * state_size_per_snap + head_elems) * sizeof(float);
                        dma_queue_push(dma_q, dma_make_data(curr_state_dma, sdst),
                                       S_v * sizeof(float), S_v * sizeof(float),
                                       S_v * sizeof(float), S_v);
                    }
                    snap_used++;
                    n_writes++;
                }

                attn_data += (uint64_t) S_v * H;
            }
            }
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) ir);

            if (!tree_verify) {
                // Final head state writeback (slot 0 — always FP32)
                dma_queue_push(dma_q, dma_make_data(s_out, s_work_curr),
                               S_v * sizeof(float), S_v * sizeof(float),
                               S_v * sizeof(float), S_v);
                n_writes++;
            }
            pending_writes[bank] = n_writes;
        }
        dma_queue_flush(dma_q);
        return;
    }

    uint32_t ir_prefetch = gctx->row_start + ith;
    int spad_idx = 0;

    // Prefetch preamble (up to 2 steps)
    for (int step = 0; step < 2 && ir_prefetch < row_end; step++) {
        const uint32_t piv1 = fastmodulo(ir_prefetch, H, fd_H);
        const uint32_t piv3 = fastdiv(ir_prefetch, fd_H);
        dma_addr_t ps_out = state_out_dma_base + ((uint64_t) piv3 * H + piv1) * S_v * S_v * sizeof(float);

        // Push dummy write-back
        dma_queue_push(dma_q, dma_make_data(ps_out, s_work[spad_idx]),
                       S_v * sizeof(float), S_v * sizeof(float),
                       S_v * sizeof(float), 0);

        // Push fetch
        gdn_dma_push_state_in(dma_q, s_work[spad_idx], gctx, piv1, piv3);

        ir_prefetch += nth;
        spad_idx ^= 1;
    }

    int curr_spad_idx = 0;
    for (uint32_t ir = gctx->row_start + ith; ir < row_end; ir += nth) {
        dma_queue_pop(dma_q);
        dma_queue_pop(dma_q);

        float * s_work_curr = s_work[curr_spad_idx];
        if (gctx->state_in_is_f16) {
            gdn_convert_f16_to_f32_inplace_a(s_work_curr, (const uint8_t *) s_work_curr + f16_in_off, S_v * S_v);
        }

        const uint32_t iv1 = fastmodulo(ir, H, fd_H);
        const uint32_t iv3 = fastdiv(ir, fd_H);

        const uint32_t iq1 = fastmodulo(iv1, q->ne[1], fd_q1);
        const uint32_t ik1 = fastmodulo(iv1, k->ne[1], fd_k1);
        const uint32_t iq3 = fastdiv(iv3, fd_rq3);
        const uint32_t ik3 = fastdiv(iv3, fd_rk3);

        const uint64_t head_elems = ((uint64_t) iv3 * H + iv1) * S_v * S_v;
        dma_addr_t s_out  = state_out_dma_base + head_elems * sizeof(float);
        float * attn_data = dst_base + ((uint64_t) iv3 * n_tokens * H + iv1) * S_v;

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) ir);
        if (readonly_query && gctx->wy_enabled && S_v == 128u && ((uintptr_t) s_work_curr & 127u) == 0) {
            uint8_t * wy_scratch = (uint8_t *) octx->ctx->vtcm_base + gctx->wy_scratch_off +
                                   (size_t) ith * GDN_WY_SCRATCH_BYTES;
            const uint8_t * q_head_base = (const uint8_t *) (uintptr_t) q->data +
                    (uint64_t) iq3 * q->nb[3] + (uint64_t) iq1 * q->nb[1];
            uint32_t t0 = 0u;
            while (t0 < n_tokens) {
                const uint32_t B = MIN(GDN_WY_MAX_BLOCK, n_tokens - t0);
                const float * q_ptrs[GDN_WY_MAX_BLOCK];
                float *       a_ptrs[GDN_WY_MAX_BLOCK];
                for (uint32_t bi = 0u; bi < B; ++bi) {
                    const uint32_t t = t0 + bi;
                    q_ptrs[bi] = (const float *) (q_head_base + (uint64_t) t * q->nb[2]);
                    a_ptrs[bi] = attn_data + (uint64_t) bi * S_v * H;
                }
                gdn_readonly_query_block_128(s_work_curr, a_ptrs, q_ptrs, B,
                                             scale, kparams->l2_norm_qk, kparams->l2_eps, wy_scratch);
                attn_data += (uint64_t) B * S_v * H;
                t0 += B;
            }
        } else if (gctx->wy_enabled && !tree_verify && !kparams->kda && S_v == 128u && K <= 1u &&
            ((uintptr_t) s_work_curr & 127u) == 0) {
            uint8_t * wy_scratch = (uint8_t *) octx->ctx->vtcm_base + gctx->wy_scratch_off +
                                   (size_t) ith * GDN_WY_SCRATCH_BYTES;
            const uint8_t * q_head_base = (const uint8_t *) (uintptr_t) q->data +
                    (uint64_t) iq3 * q->nb[3] + (uint64_t) iq1 * q->nb[1];
            const uint8_t * k_head_base = (const uint8_t *) (uintptr_t) k->data +
                    (uint64_t) ik3 * k->nb[3] + (uint64_t) ik1 * k->nb[1];
            const uint8_t * v_head_base = (const uint8_t *) (uintptr_t) v->data +
                    (uint64_t) iv3 * v->nb[3] + (uint64_t) iv1 * v->nb[1];
            const uint8_t * g_head_base = (const uint8_t *) (uintptr_t) g->data +
                    (uint64_t) iv3 * g->nb[3] + (uint64_t) iv1 * g->nb[1];
            const uint8_t * b_head_base = (const uint8_t *) (uintptr_t) beta->data +
                    (uint64_t) iv3 * beta->nb[3] + (uint64_t) iv1 * beta->nb[1];

            uint32_t t0 = 0u;
            while (t0 < n_tokens) {
                const uint32_t B = MIN(GDN_WY_MAX_BLOCK, n_tokens - t0);
                bool did_wy = false;
                if (B >= 2u) {
                    const float * q_ptrs[GDN_WY_MAX_BLOCK];
                    const float * k_ptrs[GDN_WY_MAX_BLOCK];
                    const float * v_ptrs[GDN_WY_MAX_BLOCK];
                    float *       a_ptrs[GDN_WY_MAX_BLOCK];
                    uint8_t *     s_ptrs[GDN_WY_MAX_BLOCK];
                    float         g_vals[GDN_WY_MAX_BLOCK];
                    float         b_vals[GDN_WY_MAX_BLOCK];

                    for (uint32_t bi = 0u; bi < B; ++bi) {
                        const uint32_t t = t0 + bi;
                        q_ptrs[bi] = (const float *) (q_head_base + (uint64_t) t * q->nb[2]);
                        k_ptrs[bi] = (const float *) (k_head_base + (uint64_t) t * k->nb[2]);
                        v_ptrs[bi] = (const float *) (v_head_base + (uint64_t) t * v->nb[2]);
                        g_vals[bi] = *(const float *) (g_head_base + (uint64_t) t * g->nb[2]);
                        b_vals[bi] = *(const float *) (b_head_base + (uint64_t) t * beta->nb[2]);
                        a_ptrs[bi] = attn_data + (uint64_t) bi * S_v * H;
                        s_ptrs[bi] = NULL;
                    }

                    const bool wy_skip_p2 = no_state_out && (t0 + B >= n_tokens);
                    if (gdn_wy_step_block_128(s_work_curr, a_ptrs, q_ptrs, k_ptrs, v_ptrs,
                                              g_vals, b_vals, s_ptrs, B, 0u, 0u,
                                              scale, kparams->l2_norm_qk, kparams->l2_eps, wy_skip_p2, wy_scratch)) {
                        attn_data += (uint64_t) B * S_v * H;
                        did_wy = true;
                    }
                }

                if (!did_wy) {
                    for (uint32_t bi = 0u; bi < B; ++bi) {
                        const uint32_t t = t0 + bi;
                        const float * q_t = (const float *) (q_head_base + (uint64_t) t * q->nb[2]);
                        const float * k_t = (const float *) (k_head_base + (uint64_t) t * k->nb[2]);
                        const float * v_t = (const float *) (v_head_base + (uint64_t) t * v->nb[2]);
                        const float * g_t = (const float *) (g_head_base + (uint64_t) t * g->nb[2]);
                        const float beta_val = *(const float *) (b_head_base + (uint64_t) t * beta->nb[2]);

                        gdn_step_scalar_128_f32(s_work_curr, attn_data, q_t, k_t, v_t, g_t, beta_val, scale, NULL,
                                                kparams->l2_norm_qk, kparams->l2_eps);
                        attn_data += (uint64_t) S_v * H;
                    }
                }
                t0 += B;
            }
        } else {
        for (uint32_t t = 0; t < n_tokens; ++t) {
            if (tree_verify && t > 0u) {
                const int8_t p = kparams->tree_parent[t];
                if (p != (int8_t) (t - 1u)) {
                    if (p == 0) {
                        hvx_copy_f32_uu((uint8_t *) s_work_curr, (const uint8_t *) (uintptr_t) s_out, S_v * S_v);
                    } else if (gctx->snap_out_is_f16) {
                        const uint8_t * psrc = (const uint8_t *) (uintptr_t) snap_out_dma_base +
                                ((uint64_t) (p - 1) * state_size_per_snap + head_elems) * sizeof(__fp16);
                        gdn_convert_f16_to_f32_ua(s_work_curr, psrc, S_v * S_v);
                    } else {
                        const uint8_t * psrc = (const uint8_t *) ((const float *) (uintptr_t) snap_out_dma_base +
                                (uint64_t) p * state_size_per_snap + head_elems);
                        hvx_copy_f32_uu((uint8_t *) s_work_curr, psrc, S_v * S_v);
                    }
                }
            }

            const float * q_t = (const float *) ((const uint8_t *) (uintptr_t) q->data +
                    (uint64_t) iq3 * q->nb[3] + (uint64_t) t * q->nb[2] + (uint64_t) iq1 * q->nb[1]);
            const float * k_t = (const float *) ((const uint8_t *) (uintptr_t) k->data +
                    (uint64_t) ik3 * k->nb[3] + (uint64_t) t * k->nb[2] + (uint64_t) ik1 * k->nb[1]);
            const float * v_t = (const float *) ((const uint8_t *) (uintptr_t) v->data +
                    (uint64_t) iv3 * v->nb[3] + (uint64_t) t * v->nb[2] + (uint64_t) iv1 * v->nb[1]);
            const float * g_t = (const float *) ((const uint8_t *) (uintptr_t) g->data +
                    (uint64_t) iv3 * g->nb[3] + (uint64_t) t * g->nb[2] + (uint64_t) iv1 * g->nb[1]);
            const float beta_val = *(const float *) ((const uint8_t *) (uintptr_t) beta->data +
                    (uint64_t) iv3 * beta->nb[3] + (uint64_t) t * beta->nb[2] + (uint64_t) iv1 * beta->nb[1]);

            if (kparams->kda) {
                gdn_step_kda_f32(s_work_curr, attn_data, q_t, k_t, v_t, g_t, beta_val, scale, S_v);
            } else {
                gdn_step_scalar_f32(s_work_curr, attn_data, q_t, k_t, v_t, g_t, beta_val, scale, S_v,
                                    kparams->l2_norm_qk, kparams->l2_eps);
            }

            if (tree_verify && t == 0u) {
                hvx_copy_f32_uu((uint8_t *) (uintptr_t) s_out, (const uint8_t *) s_work_curr, S_v * S_v);
            }

            if (K > 1) {
                const int64_t target_slot = tree_verify ? (int64_t) t : ((int64_t) n_tokens - 1 - (int64_t) t);
                if (target_slot > 0 && target_slot < (int64_t) K) {
                    if (gctx->snap_out_is_f16) {
                        uint8_t * curr_state_o = (uint8_t *) (uintptr_t) snap_out_dma_base +
                                ((uint64_t) (target_slot - 1) * state_size_per_snap + head_elems) * sizeof(__fp16);
                        gdn_convert_f32_to_f16_clamped_ua(curr_state_o, s_work_curr, S_v * S_v);
                    } else {
                        float * curr_state_o = (float *) (uintptr_t) snap_out_dma_base +
                                (uint64_t) target_slot * state_size_per_snap + head_elems;
                        hvx_copy_f32_uu((uint8_t *) curr_state_o, (const uint8_t *) s_work_curr, S_v * S_v);
                    }
                }
            }

            attn_data += (uint64_t) S_v * H;
        }
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) ir);

        // Push real write-back (or 0-height dummy in tree_verify/no_state_out/readonly_query)
        dma_queue_push(dma_q, dma_make_data(s_out, s_work_curr),
                       S_v * sizeof(float), S_v * sizeof(float),
                       S_v * sizeof(float), (tree_verify || no_state_out || readonly_query) ? 0u : S_v);

        // Prefetch next block (if any)
        if (ir_prefetch < row_end) {
            const uint32_t piv1 = fastmodulo(ir_prefetch, H, fd_H);
            const uint32_t piv3 = fastdiv(ir_prefetch, fd_H);

            gdn_dma_push_state_in(dma_q, s_work[spad_idx], gctx, piv1, piv3);

            ir_prefetch += nth;
            spad_idx ^= 1;
        }

        curr_spad_idx ^= 1;
    }
    dma_queue_flush(dma_q);
}

static void gated_delta_net_f32_tg_thread(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct htp_gdn_context * gctx = (struct htp_gdn_context *) data;
    struct htp_ops_context * octx = gctx->octx;
    const struct htp_gdn_kernel_params * kparams = gctx->kparams;

    const struct htp_tensor * q     = octx->src[0];
    const struct htp_tensor * k     = octx->src[1];
    const struct htp_tensor * v     = octx->src[2];
    const struct htp_tensor * g     = octx->src[3];
    const struct htp_tensor * beta  = octx->src[4];
    const struct htp_tensor * dst   = octx->dst;

    const uint32_t S_v      = kparams->S_v;
    const uint32_t H        = kparams->H;
    const uint32_t row_end  = gctx->row_start + gctx->nrows;

    if (ith >= gctx->nrows) {
        return;
    }

    const float scale = kparams->scale;
    float * dst_base  = (float *) (uintptr_t) dst->data;

    dma_queue * dma_q = th->dma_q;
    const struct htp_gdn_vtcm_layout * layout = &gctx->layout;
    float * s_work[2];
    s_work[0] = (float *) (gctx->vtcm_base + layout->bytes_per_hvx * ith);
    s_work[1] = s_work[0] + layout->state_aligned / sizeof(float);

    const struct fastdiv_values * fd_H   = &kparams->div_H;
    const struct fastdiv_values * fd_q1  = &kparams->div_q1;
    const struct fastdiv_values * fd_k1  = &kparams->div_k1;
    const struct fastdiv_values * fd_rq3 = &kparams->div_rq3;
    const struct fastdiv_values * fd_rk3 = &kparams->div_rk3;

    const dma_addr_t state_out_dma_base = gctx->state_out_dma_base;
    const size_t f16_in_off = layout->state_aligned - gctx->state_f16_aligned;

    uint32_t ir_prefetch = gctx->row_start + ith;
    int spad_idx = 0;

    // Prefetch preamble (up to 2 steps)
    for (int step = 0; step < 2 && ir_prefetch < row_end; step++) {
        const uint32_t piv1 = fastmodulo(ir_prefetch, H, fd_H);
        const uint32_t piv3 = fastdiv(ir_prefetch, fd_H);
        dma_addr_t ps_out = state_out_dma_base + ((uint64_t) piv3 * H + piv1) * S_v * S_v * sizeof(float);

        // Push dummy write-back
        dma_queue_push(dma_q, dma_make_data(ps_out, s_work[spad_idx]),
                       S_v * sizeof(float), S_v * sizeof(float),
                       S_v * sizeof(float), 0);

        // Push fetch
        gdn_dma_push_state_in(dma_q, s_work[spad_idx], gctx, piv1, piv3);

        ir_prefetch += nth;
        spad_idx ^= 1;
    }

    struct htp_thread_trace * tr = th->trace;

    int curr_spad_idx = 0;
    for (uint32_t ir = gctx->row_start + ith; ir < row_end; ir += nth) {
        dma_queue_pop(dma_q);
        dma_queue_pop(dma_q);

        float * s_work_curr = s_work[curr_spad_idx];
        if (gctx->state_in_is_f16) {
            gdn_convert_f16_to_f32_inplace_a(s_work_curr, (const uint8_t *) s_work_curr + f16_in_off, S_v * S_v);
        }

        const uint32_t iv1 = fastmodulo(ir, H, fd_H);
        const uint32_t iv3 = fastdiv(ir, fd_H);

        const uint32_t iq1 = fastmodulo(iv1, q->ne[1], fd_q1);
        const uint32_t ik1 = fastmodulo(iv1, k->ne[1], fd_k1);
        const uint32_t iq3 = fastdiv(iv3, fd_rq3);
        const uint32_t ik3 = fastdiv(iv3, fd_rk3);

        dma_addr_t s_out  = state_out_dma_base + ((uint64_t) iv3 * H + iv1) * S_v * S_v * sizeof(float);
        float * attn_data = dst_base + ((uint64_t) iv3 * H + iv1) * S_v;

        const float * q_t = (const float *) ((const uint8_t *) (uintptr_t) q->data +
                (uint64_t) iq3 * q->nb[3] + (uint64_t) iq1 * q->nb[1]);
        const float * k_t = (const float *) ((const uint8_t *) (uintptr_t) k->data +
                (uint64_t) ik3 * k->nb[3] + (uint64_t) ik1 * k->nb[1]);
        const float * v_t = (const float *) ((const uint8_t *) (uintptr_t) v->data +
                (uint64_t) iv3 * v->nb[3] + (uint64_t) iv1 * v->nb[1]);
        const float * g_t = (const float *) ((const uint8_t *) (uintptr_t) g->data +
                (uint64_t) iv3 * g->nb[3] + (uint64_t) iv1 * g->nb[1]);
        const float beta_val = *(const float *) ((const uint8_t *) (uintptr_t) beta->data +
                (uint64_t) iv3 * beta->nb[3] + (uint64_t) iv1 * beta->nb[1]);

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) ir);
        if (kparams->kda) {
            gdn_step_kda_f32(s_work_curr, attn_data, q_t, k_t, v_t, g_t, beta_val, scale, S_v);
        } else {
            gdn_step_scalar_f32(s_work_curr, attn_data, q_t, k_t, v_t, g_t, beta_val, scale, S_v,
                                kparams->l2_norm_qk, kparams->l2_eps);
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) ir);

        // Push real write-back (0-height dummy when NO_STATE_OUT is set so compact dst is never written OOB)
        const bool no_state_out = (kparams->flags & HTP_GDN_FLAG_NO_STATE_OUT) != 0;
        dma_queue_push(dma_q, dma_make_data(s_out, s_work_curr),
                       S_v * sizeof(float), S_v * sizeof(float),
                       S_v * sizeof(float), no_state_out ? 0u : S_v);

        // Prefetch next block (if any)
        if (ir_prefetch < row_end) {
            const uint32_t piv1 = fastmodulo(ir_prefetch, H, fd_H);
            const uint32_t piv3 = fastdiv(ir_prefetch, fd_H);

            gdn_dma_push_state_in(dma_q, s_work[spad_idx], gctx, piv1, piv3);

            ir_prefetch += nth;
            spad_idx ^= 1;
        }

        curr_spad_idx ^= 1;
    }
    dma_queue_flush(dma_q);
}

struct htp_gdn_hmx_gemm_task {
    const __fp16 * row_tiles;
    const __fp16 * col_tiles;
    __fp16 *       out_tiles;
    uint32_t       n_row_tiles;
    uint32_t       n_col_tiles;
    uint32_t       n_dot_tiles;
    uint32_t       dot_stride;
    uint32_t       col_c_stride;
    uint32_t       col_k_stride;
    uint8_t *      hmx_scales;
};

static void htp_gdn_hmx_gemm_worker(const htp_thread_t * th, void * data) {
    (void) th;
    struct htp_gdn_hmx_gemm_task * task = (struct htp_gdn_hmx_gemm_task *) data;
    asm volatile(HMX_SET_BIAS("%0") :: "r"((unsigned int)task->hmx_scales));

    const size_t dot_stride   = task->dot_stride;
    const size_t col_c_stride = task->col_c_stride;
    const size_t col_k_stride = task->col_k_stride;

    if (col_k_stride == HMX_FP16_TILE_N_ELMS) {
        for (uint32_t r = 0; r < task->n_row_tiles; ++r) {
            const __fp16 * r_tiles = task->row_tiles + r * dot_stride;
            const __fp16 * c_tiles = task->col_tiles;
            __fp16 *       o_tile  = task->out_tiles + r * task->n_col_tiles * HMX_FP16_TILE_N_ELMS;

            for (uint32_t c = 0; c < task->n_col_tiles; ++c) {
                hmx_fa_qk_dot_tile(r_tiles, c_tiles, o_tile, task->n_dot_tiles);
                c_tiles += col_c_stride;
                o_tile  += HMX_FP16_TILE_N_ELMS;
            }
        }
    } else if (task->n_dot_tiles == 2) {
        for (uint32_t r = 0; r < task->n_row_tiles; ++r) {
            const __fp16 * r_tiles = task->row_tiles + r * dot_stride;
            const __fp16 * c_tiles = task->col_tiles;
            __fp16 *       o_tile  = task->out_tiles + r * task->n_col_tiles * HMX_FP16_TILE_N_ELMS;

            for (uint32_t c = 0; c < task->n_col_tiles; ++c) {
                asm volatile(
                    HMX_LOAD_MPY_F16("%1", "%2", "%0")
                    HMX_LOAD_MPY_F16("%3", "%4", "%0")
                    :
                    : "r"(2047),
                      "r"(r_tiles + 0 * HMX_FP16_TILE_N_ELMS), "r"(c_tiles),
                      "r"(r_tiles + 1 * HMX_FP16_TILE_N_ELMS), "r"(c_tiles + col_k_stride)
                );
                asm volatile(
                    HMX_STORE_AFTER_F16("%0", "%1")
                    :
                    : "r"(o_tile), "r"(0)
                    : "memory"
                );
                c_tiles += col_c_stride;
                o_tile  += HMX_FP16_TILE_N_ELMS;
            }
        }
    } else {
        for (uint32_t r = 0; r < task->n_row_tiles; ++r) {
            const __fp16 * r_tiles = task->row_tiles + r * dot_stride;
            const __fp16 * c_tiles = task->col_tiles;
            __fp16 *       o_tile  = task->out_tiles + r * task->n_col_tiles * HMX_FP16_TILE_N_ELMS;

            for (uint32_t c = 0; c < task->n_col_tiles; ++c) {
                const __fp16 * rt = r_tiles;
                const __fp16 * ct = c_tiles;
                for (uint32_t k = 0; k < task->n_dot_tiles; ++k) {
                    asm volatile(
                        HMX_LOAD_MPY_F16("%1", "%2", "%0")
                        :
                        : "r"(2047), "r"(rt), "r"(ct)
                    );
                    rt += HMX_FP16_TILE_N_ELMS;
                    ct += col_k_stride;
                }
                asm volatile(
                    HMX_STORE_AFTER_F16("%0", "%1")
                    :
                    : "r"(o_tile), "r"(0)
                    : "memory"
                );
                c_tiles += col_c_stride;
                o_tile  += HMX_FP16_TILE_N_ELMS;
            }
        }
    }
}

static inline void htp_gdn_push_hmx_gemm_task(
    hmx_queue_t q,
    struct htp_gdn_hmx_gemm_task * task,
    const __fp16 * row_tiles,
    const __fp16 * col_tiles,
    __fp16 * out_tiles,
    uint32_t n_row_tiles,
    uint32_t n_col_tiles,
    uint32_t n_dot_tiles,
    uint8_t * scales
) {
    task->row_tiles    = row_tiles;
    task->col_tiles    = col_tiles;
    task->out_tiles    = out_tiles;
    task->n_row_tiles  = n_row_tiles;
    task->n_col_tiles  = n_col_tiles;
    task->n_dot_tiles  = n_dot_tiles;
    task->dot_stride   = n_dot_tiles * HMX_FP16_TILE_N_ELMS;
    task->col_c_stride = n_dot_tiles * HMX_FP16_TILE_N_ELMS;
    task->col_k_stride = HMX_FP16_TILE_N_ELMS;
    task->hmx_scales   = scales;

    hmx_queue_push(q, hmx_queue_make_desc(htp_gdn_hmx_gemm_worker, task));
}

// Read col_tiles directly from a row-major tile layout [n_dot_tiles, n_col_tiles]
// without transposing tiles in VTCM (e.g. delta_tiles or k_row_tiles).
static inline void htp_gdn_push_hmx_gemm_task_rowmajor_b(
    hmx_queue_t q,
    struct htp_gdn_hmx_gemm_task * task,
    const __fp16 * row_tiles,
    const __fp16 * b_row_tiles,
    __fp16 * out_tiles,
    uint32_t n_row_tiles,
    uint32_t n_col_tiles,
    uint32_t n_dot_tiles,
    uint8_t * scales
) {
    task->row_tiles    = row_tiles;
    task->col_tiles    = b_row_tiles;
    task->out_tiles    = out_tiles;
    task->n_row_tiles  = n_row_tiles;
    task->n_col_tiles  = n_col_tiles;
    task->n_dot_tiles  = n_dot_tiles;
    task->dot_stride   = n_dot_tiles * HMX_FP16_TILE_N_ELMS;
    task->col_c_stride = HMX_FP16_TILE_N_ELMS;
    task->col_k_stride = n_col_tiles * HMX_FP16_TILE_N_ELMS;
    task->hmx_scales   = scales;

    hmx_queue_push(q, hmx_queue_make_desc(htp_gdn_hmx_gemm_worker, task));
}

static inline void gdn_f32_to_hmx_tiles(
    __fp16 * restrict dst_tiles,
    __fp16 * restrict dst_prime_tiles,
    __fp16 * restrict dst_col_tiles,
    const float * restrict src,
    const __fp16 * restrict scale_per_row,
    uint32_t n_rows,
    uint32_t n_cols,
    uint32_t l2_norm_mode,
    float l2_eps
) {
    const uint32_t   n_col_tiles = n_cols / 32;
    const HVX_Vector v_scat_base = hvx_vmem(hmx_transpose_scatter_offsets);
    const HVX_Vector v_scat_step = Q6_V_vsplat_R(4);
    const size_t     pair_region = (size_t) (2 * HMX_FP16_TILE_SIZE - 1);

    // Stage scale_per_row (64 fp16 = 128B) in L1D stack to avoid scalar VTCM load stalls.
    HVX_VectorAlias local_scale;
    if (dst_prime_tiles && scale_per_row) {
        local_scale.v = hvx_vmem(scale_per_row);
    } else {
        local_scale.v = Q6_V_vsplat_R(0x3c003c00u);
    }
    const uint32_t * scale_pairs = local_scale.w;

    if (l2_norm_mode != HTP_GDN_L2_NORM_NONE && n_cols == 128) {
        const bool is_rms_scale = (l2_norm_mode == HTP_GDN_L2_NORM_RMS_SCALE);
        const float eps_safe    = (l2_eps > 0.0f) ? l2_eps : 1e-6f;
        const float eps_sq_val  = (eps_safe * eps_safe > 1e-30f) ? (eps_safe * eps_safe) : 1e-30f;
        const HVX_Vector v_eps     = hvx_vec_splat_f32(eps_safe);
        const HVX_Vector v_eps_sq  = hvx_vec_splat_f32(eps_sq_val);
        const HVX_Vector v_inv_eps = hvx_vec_splat_f32(1.0f / eps_safe);
        const HVX_Vector v_scat_row2 = Q6_V_vsplat_R(8);

        // Pass 1: 4-row batched sum-of-squares + vectorized rsqrt (2 rsqrt calls for 64 rows vs 32)
        float    row_sums[64]   __attribute__((aligned(128)));
        uint32_t inv_scales[64] __attribute__((aligned(128)));
        if (n_rows == 64u) {
            for (uint32_t r = 0; r < 64u; r += 4u) {
                const float * p0 = src + (r + 0u) * 128u;
                const float * p1 = src + (r + 1u) * 128u;
                const float * p2 = src + (r + 2u) * 128u;
                const float * p3 = src + (r + 3u) * 128u;

                HVX_Vector a0 = hvx_vmem(p0 +  0), a1 = hvx_vmem(p0 + 32);
                HVX_Vector a2 = hvx_vmem(p0 + 64), a3 = hvx_vmem(p0 + 96);
                HVX_Vector sq0 = Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(a0, a0), Q6_Vqf32_vmpy_VsfVsf(a1, a1)),
                    Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(a2, a2), Q6_Vqf32_vmpy_VsfVsf(a3, a3)));

                HVX_Vector b0 = hvx_vmem(p1 +  0), b1 = hvx_vmem(p1 + 32);
                HVX_Vector b2 = hvx_vmem(p1 + 64), b3 = hvx_vmem(p1 + 96);
                HVX_Vector sq1 = Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(b0, b0), Q6_Vqf32_vmpy_VsfVsf(b1, b1)),
                    Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(b2, b2), Q6_Vqf32_vmpy_VsfVsf(b3, b3)));

                HVX_Vector c0 = hvx_vmem(p2 +  0), c1 = hvx_vmem(p2 + 32);
                HVX_Vector c2 = hvx_vmem(p2 + 64), c3 = hvx_vmem(p2 + 96);
                HVX_Vector sq2 = Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(c0, c0), Q6_Vqf32_vmpy_VsfVsf(c1, c1)),
                    Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(c2, c2), Q6_Vqf32_vmpy_VsfVsf(c3, c3)));

                HVX_Vector d0 = hvx_vmem(p3 +  0), d1 = hvx_vmem(p3 + 32);
                HVX_Vector d2 = hvx_vmem(p3 + 64), d3 = hvx_vmem(p3 + 96);
                HVX_Vector sq3 = Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(d0, d0), Q6_Vqf32_vmpy_VsfVsf(d1, d1)),
                    Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(d2, d2), Q6_Vqf32_vmpy_VsfVsf(d3, d3)));

                HVX_Vector_x4 sqx4 = { .v = { Q6_Vsf_equals_Vqf32(sq0), Q6_Vsf_equals_Vqf32(sq1),
                                              Q6_Vsf_equals_Vqf32(sq2), Q6_Vsf_equals_Vqf32(sq3) } };
                hvx_vec_store_u(row_sums + r, 16u, hvx_vec_reduce_sum_f32x4(sqx4));
            }
            const HVX_Vector s0 = hvx_vmem(row_sums +  0);
            const HVX_Vector s1 = hvx_vmem(row_sums + 32);
            hvx_vmem(inv_scales +  0) = is_rms_scale
                ? hvx_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(s0, v_eps)))
                : Q6_Vsf_vmin_VsfVsf(hvx_vec_rsqrt_f32(Q6_Vsf_vmax_VsfVsf(s0, v_eps_sq)), v_inv_eps);
            hvx_vmem(inv_scales + 32) = is_rms_scale
                ? hvx_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(s1, v_eps)))
                : Q6_Vsf_vmin_VsfVsf(hvx_vec_rsqrt_f32(Q6_Vsf_vmax_VsfVsf(s1, v_eps_sq)), v_inv_eps);

            // Pass 2: convert, scale, and scatter using precomputed inv_scales (zero rsqrt in loop)
            for (uint32_t r0 = 0; r0 < 2u; ++r0) {
                __fp16 * r_base = dst_tiles + (size_t) r0 * 4u * HMX_FP16_TILE_N_ELMS;
                __fp16 * p_base = dst_prime_tiles ? (dst_prime_tiles + (size_t) r0 * 4u * HMX_FP16_TILE_N_ELMS) : NULL;
                __fp16 * c_base = dst_col_tiles   ? (dst_col_tiles   + (size_t) r0 * 4u * HMX_FP16_TILE_N_ELMS) : NULL;
                HVX_Vector v_off0 = v_scat_base;
                HVX_Vector v_off1 = Q6_Vw_vadd_VwVw(v_scat_base, v_scat_step);

                for (uint32_t r1 = 0; r1 < 16u; ++r1) {
                    const uint32_t r  = r0 * 32u + 2u * r1;
                    const float *  p0 = src + (r + 0u) * 128u;
                    const float *  p1 = src + (r + 1u) * 128u;

                    const HVX_Vector sc0 = Q6_V_vsplat_R(inv_scales[r + 0u]);
                    const HVX_Vector sc1 = Q6_V_vsplat_R(inv_scales[r + 1u]);

                    HVX_Vector vh0 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
                        Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p1 +  0), sc1), Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p0 +  0), sc0)));
                    HVX_Vector vh1 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
                        Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p1 + 32), sc1), Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p0 + 32), sc0)));
                    HVX_Vector vh2 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
                        Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p1 + 64), sc1), Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p0 + 64), sc0)));
                    HVX_Vector vh3 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
                        Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p1 + 96), sc1), Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p0 + 96), sc0)));

                    ((HVX_Vector *) (r_base + 0 * HMX_FP16_TILE_N_ELMS))[r1] = vh0;
                    ((HVX_Vector *) (r_base + 1 * HMX_FP16_TILE_N_ELMS))[r1] = vh1;
                    ((HVX_Vector *) (r_base + 2 * HMX_FP16_TILE_N_ELMS))[r1] = vh2;
                    ((HVX_Vector *) (r_base + 3 * HMX_FP16_TILE_N_ELMS))[r1] = vh3;

                    if (p_base) {
                        const HVX_Vector v_scale = Q6_V_vsplat_R(scale_pairs[r >> 1]);
                        ((HVX_Vector *) (p_base + 0 * HMX_FP16_TILE_N_ELMS))[r1] = hvx_vec_mul_f16_f16(vh0, v_scale);
                        ((HVX_Vector *) (p_base + 1 * HMX_FP16_TILE_N_ELMS))[r1] = hvx_vec_mul_f16_f16(vh1, v_scale);
                        ((HVX_Vector *) (p_base + 2 * HMX_FP16_TILE_N_ELMS))[r1] = hvx_vec_mul_f16_f16(vh2, v_scale);
                        ((HVX_Vector *) (p_base + 3 * HMX_FP16_TILE_N_ELMS))[r1] = hvx_vec_mul_f16_f16(vh3, v_scale);
                    }

                    if (c_base) {
                        HVX_VectorPair vp01 = Q6_W_vdeal_VVR(vh1, vh0, -2);
                        Q6_vscatter_RMVwV((size_t) (c_base + 0 * HMX_FP16_TILE_N_ELMS), pair_region, v_off0, Q6_V_lo_W(vp01));
                        Q6_vscatter_RMVwV((size_t) (c_base + 0 * HMX_FP16_TILE_N_ELMS), pair_region, v_off1, Q6_V_hi_W(vp01));

                        HVX_VectorPair vp23 = Q6_W_vdeal_VVR(vh3, vh2, -2);
                        Q6_vscatter_RMVwV((size_t) (c_base + 2 * HMX_FP16_TILE_N_ELMS), pair_region, v_off0, Q6_V_lo_W(vp23));
                        Q6_vscatter_RMVwV((size_t) (c_base + 2 * HMX_FP16_TILE_N_ELMS), pair_region, v_off1, Q6_V_hi_W(vp23));

                        v_off0 = Q6_Vw_vadd_VwVw(v_off0, v_scat_row2);
                        v_off1 = Q6_Vw_vadd_VwVw(v_off1, v_scat_row2);
                    }
                }
            }
            if (dst_col_tiles) {
                hvx_gather_sync(dst_col_tiles);
            }
            return;
        }

        for (uint32_t r = 0; r < n_rows; r += 2) {
            const uint32_t r0      = r / 32;
            const uint32_t local_r = r % 32;
            const uint32_t r1      = local_r / 2;
            const float *  p0      = src + (r + 0) * 128u;
            const float *  p1      = src + (r + 1) * 128u;

            HVX_Vector a0 = hvx_vmem(p0 +  0);
            HVX_Vector a1 = hvx_vmem(p0 + 32);
            HVX_Vector a2 = hvx_vmem(p0 + 64);
            HVX_Vector a3 = hvx_vmem(p0 + 96);

            HVX_Vector b0 = hvx_vmem(p1 +  0);
            HVX_Vector b1 = hvx_vmem(p1 + 32);
            HVX_Vector b2 = hvx_vmem(p1 + 64);
            HVX_Vector b3 = hvx_vmem(p1 + 96);

            HVX_Vector sq0 = Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(a0, a0), Q6_Vqf32_vmpy_VsfVsf(a1, a1)),
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(a2, a2), Q6_Vqf32_vmpy_VsfVsf(a3, a3)));
            HVX_Vector sq1 = Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(b0, b0), Q6_Vqf32_vmpy_VsfVsf(b1, b1)),
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(b2, b2), Q6_Vqf32_vmpy_VsfVsf(b3, b3)));

            HVX_Vector sums     = hvx_vec_reduce_sum_f32x2(Q6_Vsf_equals_Vqf32(sq0), Q6_Vsf_equals_Vqf32(sq1));
            HVX_Vector inv_norm = is_rms_scale
                ? hvx_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(sums, v_eps)))
                : Q6_Vsf_vmin_VsfVsf(hvx_vec_rsqrt_f32(Q6_Vsf_vmax_VsfVsf(sums, v_eps_sq)), v_inv_eps);
            HVX_Vector sc0      = hvx_vec_repl4(inv_norm);
            HVX_Vector sc1      = hvx_vec_repl4(Q6_V_vror_VR(inv_norm, 4));

            HVX_Vector vh0 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vmpy_VsfVsf(b0, sc1), Q6_Vqf32_vmpy_VsfVsf(a0, sc0)));
            HVX_Vector vh1 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vmpy_VsfVsf(b1, sc1), Q6_Vqf32_vmpy_VsfVsf(a1, sc0)));
            HVX_Vector vh2 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vmpy_VsfVsf(b2, sc1), Q6_Vqf32_vmpy_VsfVsf(a2, sc0)));
            HVX_Vector vh3 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vmpy_VsfVsf(b3, sc1), Q6_Vqf32_vmpy_VsfVsf(a3, sc0)));

            __fp16 * r_base = dst_tiles + (size_t) r0 * 4u * HMX_FP16_TILE_N_ELMS;
            ((HVX_Vector *) (r_base + 0 * HMX_FP16_TILE_N_ELMS))[r1] = vh0;
            ((HVX_Vector *) (r_base + 1 * HMX_FP16_TILE_N_ELMS))[r1] = vh1;
            ((HVX_Vector *) (r_base + 2 * HMX_FP16_TILE_N_ELMS))[r1] = vh2;
            ((HVX_Vector *) (r_base + 3 * HMX_FP16_TILE_N_ELMS))[r1] = vh3;

            if (dst_prime_tiles) {
                HVX_Vector v_scale = Q6_V_vsplat_R(scale_pairs[r / 2]);
                __fp16 *   p_base  = dst_prime_tiles + (size_t) r0 * 4u * HMX_FP16_TILE_N_ELMS;
                ((HVX_Vector *) (p_base + 0 * HMX_FP16_TILE_N_ELMS))[r1] = hvx_vec_mul_f16_f16(vh0, v_scale);
                ((HVX_Vector *) (p_base + 1 * HMX_FP16_TILE_N_ELMS))[r1] = hvx_vec_mul_f16_f16(vh1, v_scale);
                ((HVX_Vector *) (p_base + 2 * HMX_FP16_TILE_N_ELMS))[r1] = hvx_vec_mul_f16_f16(vh2, v_scale);
                ((HVX_Vector *) (p_base + 3 * HMX_FP16_TILE_N_ELMS))[r1] = hvx_vec_mul_f16_f16(vh3, v_scale);
            }

            if (dst_col_tiles) {
                HVX_Vector v_off0 = Q6_Vw_vadd_VwVw(v_scat_base, Q6_V_vsplat_R(local_r * 4));
                HVX_Vector v_off1 = Q6_Vw_vadd_VwVw(v_off0, v_scat_step);
                __fp16 *   c_base = dst_col_tiles + (size_t) r0 * 4u * HMX_FP16_TILE_N_ELMS;

                HVX_VectorPair vp01 = Q6_W_vdeal_VVR(vh1, vh0, -2);
                Q6_vscatter_RMVwV((size_t) (c_base + 0 * HMX_FP16_TILE_N_ELMS), pair_region, v_off0, Q6_V_lo_W(vp01));
                Q6_vscatter_RMVwV((size_t) (c_base + 0 * HMX_FP16_TILE_N_ELMS), pair_region, v_off1, Q6_V_hi_W(vp01));

                HVX_VectorPair vp23 = Q6_W_vdeal_VVR(vh3, vh2, -2);
                Q6_vscatter_RMVwV((size_t) (c_base + 2 * HMX_FP16_TILE_N_ELMS), pair_region, v_off0, Q6_V_lo_W(vp23));
                Q6_vscatter_RMVwV((size_t) (c_base + 2 * HMX_FP16_TILE_N_ELMS), pair_region, v_off1, Q6_V_hi_W(vp23));
            }
        }
        if (dst_col_tiles) {
            hvx_gather_sync(dst_col_tiles);
        }
        return;
    }

    for (uint32_t r = 0; r < n_rows; r += 2) {
        const uint32_t r0      = r / 32;
        const uint32_t local_r = r % 32;
        const uint32_t r1      = local_r / 2;
        const float *  p0      = src + (r + 0) * n_cols;
        const float *  p1      = src + (r + 1) * n_cols;

        HVX_Vector v_scale = Q6_V_vzero();
        if (dst_prime_tiles) {
            v_scale = Q6_V_vsplat_R(scale_pairs[r / 2]);
        }

        HVX_Vector v_off0 = Q6_V_vzero();
        HVX_Vector v_off1 = Q6_V_vzero();
        __fp16 *   c_base = NULL;
        if (dst_col_tiles) {
            v_off0 = Q6_Vw_vadd_VwVw(v_scat_base, Q6_V_vsplat_R(local_r * 4));
            v_off1 = Q6_Vw_vadd_VwVw(v_off0, v_scat_step);
            c_base = dst_col_tiles + (size_t) r0 * n_col_tiles * HMX_FP16_TILE_N_ELMS;
        }

        for (uint32_t c = 0; c < n_col_tiles; c += 2) {
            HVX_Vector v0_0 = hvx_vmem(p0 + (c + 0) * 32);
            HVX_Vector v1_0 = hvx_vmem(p1 + (c + 0) * 32);
            HVX_Vector v0_1 = hvx_vmem(p0 + (c + 1) * 32);
            HVX_Vector v1_1 = hvx_vmem(p1 + (c + 1) * 32);

            HVX_Vector vh0 = hvx_vec_f32_to_f16_shuff(v0_0, v1_0);
            HVX_Vector vh1 = hvx_vec_f32_to_f16_shuff(v0_1, v1_1);
            __fp16 * tile0 = dst_tiles + (r0 * n_col_tiles + c + 0) * HMX_FP16_TILE_N_ELMS;
            __fp16 * tile1 = dst_tiles + (r0 * n_col_tiles + c + 1) * HMX_FP16_TILE_N_ELMS;
            ((HVX_Vector *) tile0)[r1] = vh0;
            ((HVX_Vector *) tile1)[r1] = vh1;

            if (dst_prime_tiles) {
                HVX_Vector vh0_s = hvx_vec_mul_f16_f16(vh0, v_scale);
                HVX_Vector vh1_s = hvx_vec_mul_f16_f16(vh1, v_scale);
                __fp16 * tile0_s = dst_prime_tiles + (r0 * n_col_tiles + c + 0) * HMX_FP16_TILE_N_ELMS;
                __fp16 * tile1_s = dst_prime_tiles + (r0 * n_col_tiles + c + 1) * HMX_FP16_TILE_N_ELMS;
                ((HVX_Vector *) tile0_s)[r1] = vh0_s;
                ((HVX_Vector *) tile1_s)[r1] = vh1_s;
            }

            if (dst_col_tiles) {
                HVX_VectorPair vp01 = Q6_W_vdeal_VVR(vh1, vh0, -2);
                Q6_vscatter_RMVwV((size_t) (c_base + c * HMX_FP16_TILE_N_ELMS), pair_region, v_off0, Q6_V_lo_W(vp01));
                Q6_vscatter_RMVwV((size_t) (c_base + c * HMX_FP16_TILE_N_ELMS), pair_region, v_off1, Q6_V_hi_W(vp01));
            }
        }
    }
    if (dst_col_tiles) {
        hvx_gather_sync(dst_col_tiles);
    }
}

// 2-way ILP interleaved exp2(x) in FP16 for decay matrix rows (degree-4 Horner: <= 0.5 ULP in FP16,
// 0 HVX stack spills across v73-v85, avoids LLVM 21 raw-qf16 constant miscompilation).
static inline void gdn_exp2_f16x2(
    HVX_Vector x0, HVX_Vector x1,
    HVX_Vector * restrict out0, HVX_Vector * restrict out1
) {
    const HVX_Vector zero_v      = Q6_V_vzero();
    const HVX_Vector half_hf_v   = Q6_Vh_vsplat_R(0x3800);
    const HVX_Vector v_clamp_min = hvx_vec_splat_f16(-24.0f);
    // IEEE fp16 Horner coefficients for 2^xf on |xf| <= 0.5 (ln(2)^k / k! for k=4..0; |ln(2)*0.5|^5/120 = 4.2e-5 << 1 ULP fp16)
    const HVX_Vector c_e3_hf     = Q6_Vh_vsplat_R(0x20ed);
    const HVX_Vector c_e2        = Q6_Vh_vsplat_R(0x2b1b);
    const HVX_Vector c_e1        = Q6_Vh_vsplat_R(0x33b0);
    const HVX_Vector c_e0        = Q6_Vh_vsplat_R(0x398c);
    const HVX_Vector c_one       = Q6_Vh_vsplat_R(0x3c00);

    x0 = Q6_Vhf_vmax_VhfVhf(v_clamp_min, x0);
    x1 = Q6_Vhf_vmax_VhfVhf(v_clamp_min, x1);

    HVX_Vector k0 = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(x0, half_hf_v)));
    HVX_Vector k1 = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(x1, half_hf_v)));

    HVX_Vector f0 = Q6_Vhf_equals_Vh(k0);
    HVX_Vector f1 = Q6_Vhf_equals_Vh(k1);

    HVX_Vector xf0 = Q6_Vqf16_vsub_VhfVhf(x0, f0);
    HVX_Vector xf1 = Q6_Vqf16_vsub_VhfVhf(x1, f1);

    HVX_Vector y0 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(xf0, c_e3_hf), c_e2);
    HVX_Vector y1 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(xf1, c_e3_hf), c_e2);

    y0 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y0, xf0), c_e1);
    y1 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y1, xf1), c_e1);

    y0 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y0, xf0), c_e0);
    y1 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y1, xf1), c_e0);

    y0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y0, xf0), c_one));
    y1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y1, xf1), c_one));

    HVX_Vector ye0 = Q6_Vh_vadd_VhVh(k0, Q6_Vuh_vlsr_VuhR(Q6_Vh_vasl_VhR(y0, 1), 11));
    HVX_Vector ye1 = Q6_Vh_vadd_VhVh(k1, Q6_Vuh_vlsr_VuhR(Q6_Vh_vasl_VhR(y1, 1), 11));

    HVX_VectorPred u0 = Q6_Q_vcmp_gt_VhVh(zero_v, ye0);
    HVX_VectorPred u1 = Q6_Q_vcmp_gt_VhVh(zero_v, ye1);

    y0 = Q6_Vh_vadd_VhVh(y0, Q6_Vh_vasl_VhR(k0, 10));
    y1 = Q6_Vh_vadd_VhVh(y1, Q6_Vh_vasl_VhR(k1, 10));

    *out0 = Q6_V_vmux_QVV(u0, zero_v, y0);
    *out1 = Q6_V_vmux_QVV(u1, zero_v, y1);
}

// Fused delta_tiles unpack + decay_last scale + 32x32 word transpose directly into d_row_tiles.
static inline void gdn_delta_tiles_to_d_row_tiles(
    __fp16 * restrict dst_d_row_tiles,
    const __fp16 * restrict src_delta_tiles,
    const uint16_t * restrict decay_last,
    uint32_t S_v,
    HVX_Vector * restrict m,
    HVX_Vector * restrict tmp
) {
    const uint32_t   n_sv_tiles = S_v / 32;

    for (uint32_t col_half = 0; col_half < S_v / 64; ++col_half) {
        const uint32_t r0_base = col_half * 2;
        for (uint32_t c0 = 0; c0 < 2; ++c0) {
            const HVX_Vector * t0_in = (const HVX_Vector *) (src_delta_tiles + (c0 * n_sv_tiles + 2 * col_half + 0) * HMX_FP16_TILE_N_ELMS);
            const HVX_Vector * t1_in = (const HVX_Vector *) (src_delta_tiles + (c0 * n_sv_tiles + 2 * col_half + 1) * HMX_FP16_TILE_N_ELMS);

            // Stage 0+1: unpack delta_tiles, branchless decay_last scale, and first 32x32 transpose shuffle (-4) into tmp.
            for (uint32_t r = 0; r < 16; ++r) {
                const uint32_t s0   = c0 * 32 + 2 * r;
                const uint32_t s1   = s0 + 1;
                const uint16_t raw0 = decay_last[s0];
                const uint16_t raw1 = decay_last[s1];
                const uint32_t m0   = -((uint32_t) ((raw0 & 0x7fffu) != 0u));
                const uint32_t m1   = -((uint32_t) ((raw1 & 0x7fffu) != 0u));

                HVX_VectorPair vp01 = Q6_W_vdeal_VVR(t1_in[r], t0_in[r], -2);
                HVX_Vector d0 = Q6_V_vand_VV(hvx_vec_mul_f16_f16(Q6_V_lo_W(vp01), Q6_Vh_vsplat_R(raw0)), Q6_V_vsplat_R(m0));
                HVX_Vector d1 = Q6_V_vand_VV(hvx_vec_mul_f16_f16(Q6_V_hi_W(vp01), Q6_Vh_vsplat_R(raw1)), Q6_V_vsplat_R(m1));

                HVX_VectorPair p = Q6_W_vshuff_VVR(d1, d0, -4);
                tmp[2 * r + 0] = Q6_V_lo_W(p);
                tmp[2 * r + 1] = Q6_V_hi_W(p);
            }

            // Stage 2: tmp -> m (-8)
            for (int b = 0; b < 32; b += 4) {
                HVX_VectorPair p0 = Q6_W_vshuff_VVR(tmp[b + 2], tmp[b + 0], -8);
                HVX_VectorPair p1 = Q6_W_vshuff_VVR(tmp[b + 3], tmp[b + 1], -8);
                m[b + 0] = Q6_V_lo_W(p0); m[b + 1] = Q6_V_hi_W(p0);
                m[b + 2] = Q6_V_lo_W(p1); m[b + 3] = Q6_V_hi_W(p1);
            }

            // Stage 3: m -> tmp (-16)
            for (int b = 0; b < 32; b += 8) {
                for (int i = 0; i < 4; ++i) {
                    HVX_VectorPair p = Q6_W_vshuff_VVR(m[b + i + 4], m[b + i], -16);
                    tmp[b + 2 * i + 0] = Q6_V_lo_W(p);
                    tmp[b + 2 * i + 1] = Q6_V_hi_W(p);
                }
            }

            // Stage 4: tmp -> m (-32)
            for (int b = 0; b < 32; b += 16) {
                for (int i = 0; i < 8; ++i) {
                    HVX_VectorPair p = Q6_W_vshuff_VVR(tmp[b + i + 8], tmp[b + i], -32);
                    m[b + 2 * i + 0] = Q6_V_lo_W(p);
                    m[b + 2 * i + 1] = Q6_V_hi_W(p);
                }
            }

            // Stage 5: m -> d_row_tiles directly (-64)
            HVX_Vector * t0_out = (HVX_Vector *) (dst_d_row_tiles + ((r0_base + 0) * 2 + c0) * HMX_FP16_TILE_N_ELMS);
            HVX_Vector * t1_out = (HVX_Vector *) (dst_d_row_tiles + ((r0_base + 1) * 2 + c0) * HMX_FP16_TILE_N_ELMS);
            for (int i = 0; i < 8; ++i) {
                HVX_VectorPair p0 = Q6_W_vshuff_VVR(m[i + 16], m[i], -64);
                t0_out[2 * i + 0] = Q6_V_lo_W(p0);
                t0_out[2 * i + 1] = Q6_V_hi_W(p0);

                HVX_VectorPair p1 = Q6_W_vshuff_VVR(m[i + 24], m[i + 8], -64);
                t1_out[2 * i + 0] = Q6_V_lo_W(p1);
                t1_out[2 * i + 1] = Q6_V_hi_W(p1);
            }
        }
    }
}

static __attribute__((noinline)) void gdn_build_inv_l_blocks(
    __fp16 * restrict inv_row_tiles,
    const __fp16 * restrict kk_tiles,
    const __fp16 * restrict decay_m,
    const float * restrict beta,
    __fp16 * restrict l10_tile,
    __fp16 * restrict neg_a11_tile
) {
    const HVX_Vector     v_one_f16 = hvx_vec_splat_f16(1.0f);
    const HVX_Vector     vzero     = Q6_V_vzero();
    const HVX_VectorPred q_mask64  = Q6_Q_vsetq2_R(64);

    uint16_t beta_u16[64] __attribute__((aligned(128)));
    uint32_t l01[32][32]  __attribute__((aligned(128)));

    HVX_Vector * restrict p_l01      = (HVX_Vector *) l01;
    HVX_Vector * restrict p_l10_tile = (HVX_Vector *) l10_tile;

    const HVX_Vector * restrict kk00 = (const HVX_Vector *) (kk_tiles + 0 * HMX_FP16_TILE_N_ELMS);
    const HVX_Vector * restrict kk01 = (const HVX_Vector *) (kk_tiles + 1 * HMX_FP16_TILE_N_ELMS);
    const HVX_Vector * restrict kk10 = (const HVX_Vector *) (kk_tiles + 2 * HMX_FP16_TILE_N_ELMS);
    const HVX_Vector * restrict kk11 = (const HVX_Vector *) (kk_tiles + 3 * HMX_FP16_TILE_N_ELMS);

    HVX_Vector * restrict tile00    = (HVX_Vector *) (inv_row_tiles + 0 * HMX_FP16_TILE_N_ELMS);
    HVX_Vector * restrict tile01    = (HVX_Vector *) (inv_row_tiles + 1 * HMX_FP16_TILE_N_ELMS);
    HVX_Vector * restrict tile11    = (HVX_Vector *) (inv_row_tiles + 3 * HMX_FP16_TILE_N_ELMS);
    HVX_Vector * restrict p_neg_a11 = (HVX_Vector *) neg_a11_tile;

    hvx_vmem(beta_u16) = hvx_vec_f32_to_f16(hvx_vmem(beta + 0), hvx_vmem(beta + 32));

    for (uint32_t r = 0; r < 16; ++r) {
        tile01[r] = vzero;
    }

    // Build L00, L10, and L11 together, interleaving (L00[t][k], L11[t][k]) into l01[t][k]
    // so both 32x32 triangular inversions execute simultaneously across all 64 FP16 lanes.
    for (uint32_t r = 0; r < 16; ++r) {
        const uint32_t t0_lo = 2 * r;
        const uint32_t t1_lo = t0_lo + 1;
        const uint32_t t0_hi = 32 + 2 * r;
        const uint32_t t1_hi = t0_hi + 1;

        HVX_VectorPair vp0 = Q6_W_vdeal_VVR(kk01[r], kk00[r], -2);
        HVX_Vector r0_lo = hvx_vec_mul_f16_f16(hvx_vec_mul_f16_f16(Q6_V_lo_W(vp0), hvx_vmem(decay_m + t0_lo * 64)), Q6_Vh_vsplat_R(beta_u16[t0_lo]));
        HVX_Vector r1_lo = hvx_vec_mul_f16_f16(hvx_vec_mul_f16_f16(Q6_V_hi_W(vp0), hvx_vmem(decay_m + t1_lo * 64)), Q6_Vh_vsplat_R(beta_u16[t1_lo]));
        HVX_Vector v_l00 = Q6_V_vmux_QVV(q_mask64, r0_lo, Q6_V_vror_VR(r1_lo, 64));

        HVX_VectorPair vp1 = Q6_W_vdeal_VVR(kk11[r], kk10[r], -2);
        HVX_Vector r0_hi = hvx_vec_mul_f16_f16(hvx_vec_mul_f16_f16(Q6_V_lo_W(vp1), hvx_vmem(decay_m + t0_hi * 64)), Q6_Vh_vsplat_R(beta_u16[t0_hi]));
        HVX_Vector r1_hi = hvx_vec_mul_f16_f16(hvx_vec_mul_f16_f16(Q6_V_hi_W(vp1), hvx_vmem(decay_m + t1_hi * 64)), Q6_Vh_vsplat_R(beta_u16[t1_hi]));

        HVX_VectorPair vp_l10 = Q6_W_vshuff_VVR(r1_hi, r0_hi, -2);
        p_l10_tile[r] = Q6_V_lo_W(vp_l10);
        HVX_Vector v_l11 = Q6_V_vmux_QVV(q_mask64, Q6_V_vror_VR(r0_hi, 64), r1_hi);

        HVX_VectorPair vp_l01 = Q6_W_vshuff_VVR(v_l11, v_l00, -2);
        p_l01[2 * r + 0] = Q6_V_lo_W(vp_l01);
        p_l01[2 * r + 1] = Q6_V_hi_W(vp_l01);
    }

    // Unified 64-element, 2-row-fused dual 32x32 triangular solve: even halfwords = A00, odd halfwords = A11.
    // Processes rows (t, t+1) together so each prior a_rows[k] vector is loaded once for both rows.
    HVX_Vector a_rows[32];
    a_rows[0] = Q6_V_vand_QV(Q6_Q_vsetq2_R(4), v_one_f16);
    {
        HVX_Vector     s1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_vsplat_R(l01[1][0]), a_rows[0]));
        HVX_VectorPred q1 = Q6_Q_and_QQn(Q6_Q_vsetq2_R(8), Q6_Q_vsetq2_R(4));
        a_rows[1] = Q6_V_vmux_QVV(q1, v_one_f16, hvx_vec_sub_f16_f16(vzero, s1));
    }
    for (uint32_t t = 2; t < 32; t += 2) {
        const uint32_t * restrict lk0 = l01[t];
        const uint32_t * restrict lk1 = l01[t + 1];
        HVX_Vector acc0a = vzero;
        HVX_Vector acc0b = vzero;
        HVX_Vector acc1a = vzero;
        HVX_Vector acc1b = vzero;
        for (uint32_t k = 0; k < t; k += 2) {
            HVX_Vector ak0 = a_rows[k + 0];
            HVX_Vector ak1 = a_rows[k + 1];
            acc0a = Q6_Vqf16_vadd_Vqf16Vqf16(acc0a, Q6_Vqf16_vmpy_VhfVhf(Q6_V_vsplat_R(lk0[k + 0]), ak0));
            acc1a = Q6_Vqf16_vadd_Vqf16Vqf16(acc1a, Q6_Vqf16_vmpy_VhfVhf(Q6_V_vsplat_R(lk1[k + 0]), ak0));
            acc0b = Q6_Vqf16_vadd_Vqf16Vqf16(acc0b, Q6_Vqf16_vmpy_VhfVhf(Q6_V_vsplat_R(lk0[k + 1]), ak1));
            acc1b = Q6_Vqf16_vadd_Vqf16Vqf16(acc1b, Q6_Vqf16_vmpy_VhfVhf(Q6_V_vsplat_R(lk1[k + 1]), ak1));
        }
        HVX_Vector     sum0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(acc0a, acc0b));
        HVX_VectorPred q0   = Q6_Q_and_QQn(Q6_Q_vsetq2_R(4 * (t + 1)), Q6_Q_vsetq2_R(4 * t));
        HVX_Vector     at   = Q6_V_vmux_QVV(q0, v_one_f16, hvx_vec_sub_f16_f16(vzero, sum0));
        a_rows[t] = at;

        HVX_Vector     sum1_q = Q6_Vqf16_vadd_Vqf16Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(acc1a, acc1b),
                                                         Q6_Vqf16_vmpy_VhfVhf(Q6_V_vsplat_R(lk1[t]), at));
        HVX_Vector     sum1   = Q6_Vhf_equals_Vqf16(sum1_q);
        HVX_VectorPred q1     = Q6_Q_and_QQn(Q6_Q_vsetq2_R(4 * (t + 2)), Q6_Q_vsetq2_R(4 * (t + 1)));
        a_rows[t + 1] = Q6_V_vmux_QVV(q1, v_one_f16, hvx_vec_sub_f16_f16(vzero, sum1));
    }

    // Deinterleave even/odd halfwords back into HMX row-pair tiles tile00 and tile11.
    for (uint32_t r = 0; r < 16; ++r) {
        HVX_VectorPair d   = Q6_W_vdeal_VVR(a_rows[2 * r + 1], a_rows[2 * r + 0], -2);
        HVX_Vector     a00 = Q6_V_lo_W(d);
        HVX_Vector     a11 = Q6_V_hi_W(d);
        tile00[r]          = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_vror_VR(a00, 64), a00, -2));
        HVX_Vector     t11 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_vror_VR(a11, 64), a11, -2));
        tile11[r]          = t11;
        p_neg_a11[r]       = hvx_vec_sub_f16_f16(vzero, t11);
    }
}


static inline void gdn_dma_push_chunk_inputs(
    dma_queue * dma_q,
    float * vtcm_q,
    float * vtcm_k,
    float * vtcm_v,
    const struct htp_tensor * q,
    const struct htp_tensor * k,
    const struct htp_tensor * v,
    uint32_t iq3, uint32_t iq1,
    uint32_t ik3, uint32_t ik1,
    uint32_t iv3, uint32_t iv1,
    uint32_t t_chunk,
    uint32_t chunk_size,
    uint32_t S_v
) {
    const dma_addr_t q_dma = q->data + (uint64_t) iq3 * q->nb[3] + (uint64_t) t_chunk * q->nb[2] + (uint64_t) iq1 * q->nb[1];
    const dma_addr_t k_dma = k->data + (uint64_t) ik3 * k->nb[3] + (uint64_t) t_chunk * k->nb[2] + (uint64_t) ik1 * k->nb[1];
    const dma_addr_t v_dma = v->data + (uint64_t) iv3 * v->nb[3] + (uint64_t) t_chunk * v->nb[2] + (uint64_t) iv1 * v->nb[1];

    dma_queue_push(dma_q, dma_make_data(vtcm_q, q_dma), S_v * sizeof(float), q->nb[2], S_v * sizeof(float), chunk_size);
    dma_queue_push(dma_q, dma_make_data(vtcm_k, k_dma), S_v * sizeof(float), k->nb[2], S_v * sizeof(float), chunk_size);
    dma_queue_push(dma_q, dma_make_data(vtcm_v, v_dma), S_v * sizeof(float), v->nb[2], S_v * sizeof(float), chunk_size);
}

static inline void gdn_dma_push_chunk_gb(
    dma_queue * dma_q,
    float * vtcm_g_raw,
    float * vtcm_b_raw,
    const struct htp_tensor * g,
    const struct htp_tensor * beta,
    uint32_t iv3,
    uint32_t iv1,
    uint32_t t_chunk,
    uint32_t chunk_size,
    uint32_t n_batch
) {
    const dma_addr_t g_dma    = g->data + (uint64_t) iv3 * g->nb[3] + (uint64_t) t_chunk * g->nb[2] + (uint64_t) iv1 * g->nb[1];
    const dma_addr_t beta_dma = beta->data + (uint64_t) iv3 * beta->nb[3] + (uint64_t) t_chunk * beta->nb[2] + (uint64_t) iv1 * beta->nb[1];
    const uint32_t row_bytes  = n_batch * sizeof(float);
    const uint32_t dst_stride = (n_batch > 1) ? row_bytes + sizeof(float) : row_bytes;

    dma_queue_push(dma_q, dma_make_data(vtcm_g_raw, g_dma), dst_stride, g->nb[2], row_bytes, chunk_size);
    dma_queue_push(dma_q, dma_make_data(vtcm_b_raw, beta_dma), dst_stride, beta->nb[2], row_bytes, chunk_size);
}

// Convert F32 state directly to transposed HMX col-tiles in 1 pass (no s_f16 VTCM roundtrip).
static inline void gdn_pack_s_col_tiles_direct(
    __fp16 * restrict vtcm_s_col_tiles,
    const float * restrict vtcm_s_state,
    uint32_t S_v
) {
    const uint32_t   n_tiles     = S_v / 32;
    const HVX_Vector v_scat_base = hvx_vmem(hmx_transpose_scatter_offsets);
    const HVX_Vector v_scat_step = Q6_V_vsplat_R(4);
    const size_t     pair_region = (size_t) (2 * HMX_FP16_TILE_SIZE - 1);

    for (uint32_t r0 = 0; r0 < n_tiles; ++r0) {
        __fp16 * tile_base = vtcm_s_col_tiles + (size_t) r0 * n_tiles * HMX_FP16_TILE_N_ELMS;
        for (uint32_t r = 0; r < 16; ++r) {
            const uint32_t   local_r = 2 * r;
            const HVX_Vector v_off0  = Q6_Vw_vadd_VwVw(v_scat_base, Q6_V_vsplat_R(local_r * 4));
            const HVX_Vector v_off1  = Q6_Vw_vadd_VwVw(v_off0, v_scat_step);
            const float *    p0      = vtcm_s_state + (size_t) (r0 * 32 + local_r + 0) * S_v;
            const float *    p1      = vtcm_s_state + (size_t) (r0 * 32 + local_r + 1) * S_v;

            for (uint32_t d = 0; d < S_v / 64; ++d) {
                HVX_Vector vh0 = hvx_vec_f32_to_f16(hvx_vmem(p0 + d * 64 + 0), hvx_vmem(p0 + d * 64 + 32));
                HVX_Vector vh1 = hvx_vec_f32_to_f16(hvx_vmem(p1 + d * 64 + 0), hvx_vmem(p1 + d * 64 + 32));
                __fp16 *   tb  = tile_base + (size_t) (2 * d) * HMX_FP16_TILE_N_ELMS;
                Q6_vscatter_RMVwV((size_t) tb, pair_region, v_off0, vh0);
                Q6_vscatter_RMVwV((size_t) tb, pair_region, v_off1, vh1);
            }
        }
    }
    hvx_gather_sync(vtcm_s_col_tiles);
}

struct htp_gdn_head_ptrs {
    float *  s_state;
    __fp16 * s_f16;
    __fp16 * s_col_tiles;
    __fp16 * s_update_tiles;

    float * q_f32[2];
    float * k_f32[2];
    float * v_f32[2];
    float * g_f32[2];
    float * b_f32[2];
    float * o_f32[2];

    __fp16 * q_row_tiles;
    __fp16 * q_prime_row_tiles;
    __fp16 * k_row_tiles[2];
    __fp16 * k_col_tiles;
    __fp16 * k_prime_row_tiles;
    __fp16 * kk_tiles;
    __fp16 * qk_tiles;
    __fp16 * v_inter_tiles;
    __fp16 * o_inter_tiles;
    __fp16 * inv_row_tiles;
    __fp16 * a_row_tiles;
    __fp16 * v_prime_col_tiles;
    __fp16 * delta_tiles;
    __fp16 * o_intra_tiles;
    __fp16 * d_row_tiles;

    __fp16 * gamma[2];
    float *  lambda_init[2];
    __fp16 * lambda_init_f16[2];
    __fp16 * decay_m;
    __fp16 * decay_a;

    HVX_Vector * vtcm_m;
    HVX_Vector * vtcm_tmp;

    uint32_t iv1;
    uint32_t iv3;
    uint32_t iq1;
    uint32_t ik1;
    uint32_t iq3;
    uint32_t ik3;
    dma_addr_t state_in_dma;
    dma_addr_t state_out_dma;
};

static inline void gdn_init_head_ptrs(
    struct htp_gdn_head_ptrs * head,
    const struct htp_gdn_hmx_vtcm_layout * L,
    uint8_t * vtcm_base,
    uint32_t h,
    uint32_t base_iv1,
    uint32_t iv3,
    const struct htp_tensor * q,
    const struct htp_tensor * k,
    const struct htp_tensor * v,
    dma_addr_t state_in_dma_base,
    bool state_in_is_f16,
    const struct htp_tensor * dst,
    const struct htp_tensor * dst_cache,
    const struct htp_gdn_kernel_params * kparams,
    uint32_t S_v,
    uint32_t H,
    uint32_t n_tokens,
    uint32_t chunk_size
) {
    const size_t dma_scalar_sz = hex_round_up(chunk_size * sizeof(float), 128);
    const size_t decay_sz      = 64 * 64 * sizeof(__fp16);

    head->s_state        = VTCM_LAYOUT_PTR(float, vtcm_base, L->off_s_state + h * L->state_f32_bytes);
    head->s_f16          = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_s_f16 + h * L->state_f16_bytes);
    head->s_col_tiles    = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_s_col_tiles + h * L->state_tiles_bytes);
    head->s_update_tiles = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_s_update_tiles + h * L->state_tiles_bytes);

    head->q_f32[0] = VTCM_LAYOUT_PTR(float, vtcm_base, L->off_q_f32[0] + h * L->dma_chunk_bytes);
    head->q_f32[1] = L->pipeline ? VTCM_LAYOUT_PTR(float, vtcm_base, L->off_q_f32[1] + h * L->dma_chunk_bytes) : head->q_f32[0];
    head->k_f32[0] = VTCM_LAYOUT_PTR(float, vtcm_base, L->off_k_f32[0] + h * L->dma_chunk_bytes);
    head->k_f32[1] = L->pipeline ? VTCM_LAYOUT_PTR(float, vtcm_base, L->off_k_f32[1] + h * L->dma_chunk_bytes) : head->k_f32[0];
    head->v_f32[0] = VTCM_LAYOUT_PTR(float, vtcm_base, L->off_v_f32[0] + h * L->dma_chunk_bytes);
    head->v_f32[1] = L->pipeline ? VTCM_LAYOUT_PTR(float, vtcm_base, L->off_v_f32[1] + h * L->dma_chunk_bytes) : head->v_f32[0];
    head->g_f32[0] = VTCM_LAYOUT_PTR(float, vtcm_base, L->off_g_f32[0] + h * dma_scalar_sz);
    head->g_f32[1] = L->pipeline ? VTCM_LAYOUT_PTR(float, vtcm_base, L->off_g_f32[1] + h * dma_scalar_sz) : head->g_f32[0];
    head->b_f32[0] = VTCM_LAYOUT_PTR(float, vtcm_base, L->off_b_f32[0] + h * dma_scalar_sz);
    head->b_f32[1] = L->pipeline ? VTCM_LAYOUT_PTR(float, vtcm_base, L->off_b_f32[1] + h * dma_scalar_sz) : head->b_f32[0];
    head->o_f32[0] = VTCM_LAYOUT_PTR(float, vtcm_base, L->off_o_f32[0] + h * L->dma_chunk_bytes);
    head->o_f32[1] = L->pipeline ? VTCM_LAYOUT_PTR(float, vtcm_base, L->off_o_f32[1] + h * L->dma_chunk_bytes) : head->o_f32[0];

    head->q_row_tiles        = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_q_row_tiles + h * L->tile_64xSv_bytes);
    head->q_prime_row_tiles  = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_q_prime_row_tiles + h * L->tile_64xSv_bytes);
    head->k_row_tiles[0]     = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_k_row_tiles[0] + h * L->tile_64xSv_bytes);
    head->k_row_tiles[1]     = L->pipeline ? VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_k_row_tiles[1] + h * L->tile_64xSv_bytes) : head->k_row_tiles[0];
    head->k_col_tiles        = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_k_col_tiles + h * L->tile_64xSv_bytes);
    head->k_prime_row_tiles  = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_k_prime_row_tiles + h * L->tile_64xSv_bytes);
    head->kk_tiles           = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_kk_tiles + h * L->tile_64x64_bytes);
    head->qk_tiles           = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_qk_tiles + h * L->tile_64x64_bytes);
    head->v_inter_tiles      = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_v_inter_tiles + h * L->tile_64xSv_bytes);
    head->o_inter_tiles      = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_o_inter_tiles + h * L->tile_64xSv_bytes);
    head->inv_row_tiles      = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_inv_row_tiles + h * L->tile_64x64_bytes);
    head->a_row_tiles        = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_a_row_tiles + h * L->tile_64x64_bytes);
    head->v_prime_col_tiles  = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_v_prime_col_tiles + h * L->tile_64xSv_bytes);
    head->delta_tiles        = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_delta_tiles + h * L->tile_64xSv_bytes);
    head->o_intra_tiles      = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_o_intra_tiles + h * L->tile_64xSv_bytes);
    head->d_row_tiles        = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_d_row_tiles + h * L->tile_64xSv_bytes);

    head->gamma[0]           = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_gamma[0] + h * dma_scalar_sz);
    head->gamma[1]           = L->pipeline ? VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_gamma[1] + h * dma_scalar_sz) : head->gamma[0];
    head->lambda_init_f16[0] = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_gamma[0] + h * dma_scalar_sz + 128);
    head->lambda_init_f16[1] = L->pipeline ? VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_gamma[1] + h * dma_scalar_sz + 128) : head->lambda_init_f16[0];
    head->lambda_init[0]     = VTCM_LAYOUT_PTR(float, vtcm_base, L->off_lambda_init[0] + h * dma_scalar_sz);
    head->lambda_init[1]     = L->pipeline ? VTCM_LAYOUT_PTR(float, vtcm_base, L->off_lambda_init[1] + h * dma_scalar_sz) : head->lambda_init[0];
    head->decay_m            = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_decay_m + h * decay_sz);
    head->decay_a            = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_decay_a + h * decay_sz);

    head->vtcm_m   = VTCM_LAYOUT_PTR(HVX_Vector, vtcm_base, L->off_hvx_scratch + h * (64 * 128));
    head->vtcm_tmp = head->vtcm_m + 32;

    head->iv1 = base_iv1 + h;
    head->iv3 = iv3;
    head->iq1 = fastmodulo(head->iv1, q->ne[1], &kparams->div_q1);
    head->ik1 = fastmodulo(head->iv1, k->ne[1], &kparams->div_k1);
    head->iq3 = fastdiv(head->iv3, &kparams->div_rq3);
    head->ik3 = fastdiv(head->iv3, &kparams->div_rk3);

    const size_t state_in_elem_sz = state_in_is_f16 ? sizeof(__fp16) : sizeof(float);
    head->state_in_dma = state_in_dma_base +
        ((uint64_t) head->iv3 * kparams->state_seq_stride + (uint64_t) head->iv1 * S_v * S_v) * state_in_elem_sz;

    head->state_out_dma = dst_cache ?
        (dst_cache->data + ((uint64_t) head->iv3 * H + head->iv1) * S_v * S_v * sizeof(float)) :
        (dst->data + ((uint64_t) S_v * H * n_tokens * kparams->n_seqs + (uint64_t) (head->iv3 * H + head->iv1) * S_v * S_v) * sizeof(float));
}

struct htp_gdn_batch_context {
    struct htp_gdn_head_ptrs * heads;
    const float *              vtcm_g_raw;
    const float *              vtcm_b_raw;
    const float *              vtcm_g_raw_next;
    const float *              vtcm_b_raw_next;
    uint32_t                   curr_buf;
    uint32_t                   c;
    uint32_t                   n_batch;
    uint32_t                   S_v;
    float                      scale;
    bool                       state_in_is_f16;
    bool                       run_next_phase1a;
    struct htp_ops_context *   octx;
    const struct htp_gdn_kernel_params * kparams;
};

static void gdn_hvx_init_state_worker(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    (void) n;
    struct htp_gdn_batch_context * bctx = (struct htp_gdn_batch_context *) data;
    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, 0);

    struct htp_gdn_head_ptrs * head = &bctx->heads[i];
    if (bctx->state_in_is_f16) {
        hvx_copy_f32_f16_aa((uint8_t *) head->s_state, (const uint8_t *) head->s_f16, bctx->S_v * bctx->S_v);
        hmx_interleave_rows_to_tiles(head->s_col_tiles, head->s_f16, bctx->S_v, bctx->S_v, bctx->S_v, 0, bctx->S_v);
    } else {
        gdn_pack_s_col_tiles_direct(head->s_col_tiles, head->s_state, bctx->S_v);
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, 0);
}

static inline __attribute__((unused)) HVX_Vector hvx_clamp_neg20_0(HVX_Vector v, HVX_Vector v_zero, HVX_Vector v_neg20) {
    HVX_VectorPred p_gt = Q6_Q_vcmp_gt_VsfVsf(v, v_zero);
    v = Q6_V_vmux_QVV(p_gt, v_zero, v);
    HVX_VectorPred p_lt = Q6_Q_vcmp_gt_VsfVsf(v_neg20, v);
    return Q6_V_vmux_QVV(p_lt, v_neg20, v);
}

static inline HVX_Vector hvx_prefix_scan_f32(HVX_Vector v, HVX_Vector carry_in) {
    const HVX_Vector zero = Q6_V_vzero();

    v = hvx_vec_add_f32_f32(v, Q6_V_vlalign_VVR(v, zero,  4));
    v = hvx_vec_add_f32_f32(v, Q6_V_vlalign_VVR(v, zero,  8));
    v = hvx_vec_add_f32_f32(v, Q6_V_vlalign_VVR(v, zero, 16));
    v = hvx_vec_add_f32_f32(v, Q6_V_vlalign_VVR(v, zero, 32));
    v = hvx_vec_add_f32_f32(v, Q6_V_vlalign_VVR(v, zero, 64));
    v = hvx_vec_add_f32_f32(v, carry_in);

    return v;
}

static inline HVX_Vector hvx_splat_last_f32(HVX_Vector v) {
    return hvx_vec_repl4(Q6_V_vror_VR(v, 124));
}

static __attribute__((noinline)) void gdn_hvx_phase1a_head(
    struct htp_gdn_batch_context * bctx,
    unsigned int i,
    uint32_t chunk_idx,
    uint32_t buf_idx,
    const float * vtcm_g_raw,
    const float * vtcm_b_raw
) {
    struct htp_gdn_head_ptrs * head = &bctx->heads[i];
    const uint32_t S_v = bctx->S_v;
    const uint32_t n_batch = bctx->n_batch;

    if (n_batch == 1) {
        hvx_vmem(head->g_f32[buf_idx] + 0)  = hvx_vmem(vtcm_g_raw + 0);
        hvx_vmem(head->g_f32[buf_idx] + 32) = hvx_vmem(vtcm_g_raw + 32);
        hvx_vmem(head->b_f32[buf_idx] + 0)  = hvx_vmem(vtcm_b_raw + 0);
        hvx_vmem(head->b_f32[buf_idx] + 32) = hvx_vmem(vtcm_b_raw + 32);
    } else {
        const uint32_t vtcm_stride = (n_batch + 1) * sizeof(float);
        const HVX_Vector vv = hvx_vec_gather_offsets_w(vtcm_stride);
        const size_t rt_g = (size_t) ((const uint8_t *) vtcm_g_raw + i * sizeof(float));
        const size_t rt_b = (size_t) ((const uint8_t *) vtcm_b_raw + i * sizeof(float));
        const size_t mu   = 64 * vtcm_stride;

        Q6_vgather_ARMVw((HVX_Vector *) (head->g_f32[buf_idx] + 0),  rt_g, mu, vv);
        Q6_vgather_ARMVw((HVX_Vector *) (head->g_f32[buf_idx] + 32), rt_g + 32 * vtcm_stride, mu, vv);
        Q6_vgather_ARMVw((HVX_Vector *) (head->b_f32[buf_idx] + 0),  rt_b, mu, vv);
        Q6_vgather_ARMVw((HVX_Vector *) (head->b_f32[buf_idx] + 32), rt_b + 32 * vtcm_stride, mu, vv);
    }

    const uint32_t t_chunk = chunk_idx * 64;
    const uint32_t valid_tokens = hex_smin(64, bctx->kparams->n_tokens - t_chunk);
    if (valid_tokens < 64) {
        for (uint32_t t = valid_tokens; t < 64; ++t) {
            head->g_f32[buf_idx][t] = 0.0f;
            head->b_f32[buf_idx][t] = 0.0f;
        }
        const HVX_Vector vzero = Q6_V_vzero();
        for (uint32_t t = valid_tokens; t < 64; ++t) {
            for (uint32_t j = 0; j < S_v; j += 32) {
                hvx_vmem(head->q_f32[buf_idx] + t * S_v + j) = vzero;
                hvx_vmem(head->k_f32[buf_idx] + t * S_v + j) = vzero;
                hvx_vmem(head->v_f32[buf_idx] + t * S_v + j) = vzero;
            }
        }
    }

    const HVX_Vector v_g0 = hvx_vmem(head->g_f32[buf_idx] + 0);
    const HVX_Vector v_g1 = hvx_vmem(head->g_f32[buf_idx] + 32);

    HVX_Vector v_gamma0 = hvx_prefix_scan_f32(v_g0, Q6_V_vzero());
    HVX_Vector v_carry  = hvx_splat_last_f32(v_gamma0);
    HVX_Vector v_gamma1 = hvx_prefix_scan_f32(v_g1, v_carry);

    const HVX_Vector v_zero  = Q6_V_vzero();
    const HVX_Vector v_neg20 = hvx_vec_splat_f32(-20.0f);

    hvx_vmem(head->gamma[buf_idx]) = hvx_vec_f32_to_f16(v_gamma0, v_gamma1);

    HVX_Vector v_l0 = hvx_vec_exp_f32(hvx_clamp_neg20_0(v_gamma0, v_zero, v_neg20));
    HVX_Vector v_l1 = hvx_vec_exp_f32(hvx_clamp_neg20_0(v_gamma1, v_zero, v_neg20));

    hvx_vmem(head->lambda_init[buf_idx] + 0)  = v_l0;
    hvx_vmem(head->lambda_init[buf_idx] + 32) = v_l1;
    hvx_vmem(head->lambda_init_f16[buf_idx])  = hvx_vec_f32_to_f16(v_l0, v_l1);

    const uint32_t fused_l2 = (S_v == 128) ? bctx->kparams->l2_norm_qk : HTP_GDN_L2_NORM_NONE;
    if (bctx->kparams->l2_norm_qk == HTP_GDN_L2_NORM_CLAMP && fused_l2 == HTP_GDN_L2_NORM_NONE) {
        const float eps = bctx->kparams->l2_eps;
        for (uint32_t t = 0; t < valid_tokens; ++t) {
            uint8_t * kp = (uint8_t *) (head->k_f32[buf_idx] + t * S_v);
            hvx_fast_l2_norm_f32(kp, kp, (int) S_v, eps);
        }
    }

    gdn_f32_to_hmx_tiles(head->k_row_tiles[buf_idx], head->k_prime_row_tiles, head->k_col_tiles,
                         head->k_f32[buf_idx], head->lambda_init_f16[buf_idx], 64, S_v,
                         fused_l2, bctx->kparams->l2_eps);
}

static void gdn_hvx_phase1a_worker(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    (void) n;
    struct htp_gdn_batch_context * bctx = (struct htp_gdn_batch_context *) data;
    struct htp_thread_trace * tr = th->trace;
    const uint16_t info = (uint16_t) bctx->c;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_PREP, info);

    gdn_hvx_phase1a_head(bctx, i, bctx->c, bctx->curr_buf, bctx->vtcm_g_raw, bctx->vtcm_b_raw);

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_PREP, info);
}

static __attribute__((noinline)) void gdn_hvx_phase1b_l2_norm_rows(
        float * q_f32, uint32_t valid_tokens, uint32_t S_v, float eps) {
    const int nvec = (int) (S_v / VLEN_FP32);
    const int nloe = (int) (S_v % VLEN_FP32);
    const HVX_Vector v_eps = hvx_vec_splat_f32(eps);

    for (uint32_t t = 0; t < valid_tokens; ++t) {
        float * row = q_f32 + (uint64_t) t * S_v;
        HVX_Vector sum_v = Q6_V_vzero();
        for (int i = 0; i < nvec; ++i) {
            HVX_Vector v1 = hvx_vmemu(row + i * VLEN_FP32);
            sum_v = Q6_Vqf32_vadd_Vqf32Vqf32(sum_v, Q6_Vqf32_vmpy_VsfVsf(v1, v1));
        }
        if (nloe > 0) {
            HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * 4);
            HVX_Vector v1 = Q6_V_vand_QV(bmask, hvx_vmemu(row + nvec * VLEN_FP32));
            sum_v = Q6_Vqf32_vadd_Vqf32Vqf32(sum_v, Q6_Vqf32_vmpy_VsfVsf(v1, v1));
        }
        HVX_Vector sum_sf  = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(sum_v));
        HVX_Vector sqrt_v  = hvx_vec_inverse_f32(hvx_vec_rsqrt_f32(sum_sf));
        HVX_Vector scale_v = hvx_vec_inverse_f32(Q6_Vsf_vmax_VsfVsf(sqrt_v, v_eps));
        for (int i = 0; i < nvec; ++i) {
            HVX_Vector v1 = hvx_vmemu(row + i * VLEN_FP32);
            hvx_vmemu(row + i * VLEN_FP32) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v1, scale_v));
        }
        if (nloe > 0) {
            HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * 4);
            HVX_Vector v1 = Q6_V_vand_QV(bmask, hvx_vmemu(row + nvec * VLEN_FP32));
            HVX_Vector res = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v1, scale_v));
            hvx_vec_store_u(row + nvec * VLEN_FP32, nloe * 4, res);
        }
    }
}

static void gdn_hvx_phase1b_worker(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    (void) n;
    struct htp_gdn_batch_context * bctx = (struct htp_gdn_batch_context *) data;
    struct htp_thread_trace * tr = th->trace;
    const uint16_t info = (uint16_t) bctx->c;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_PREP, info);

    struct htp_gdn_head_ptrs * head = &bctx->heads[i];
    const uint32_t curr_buf = bctx->curr_buf;
    const uint32_t S_v = bctx->S_v;

    const uint32_t fused_l2 = (S_v == 128) ? bctx->kparams->l2_norm_qk : HTP_GDN_L2_NORM_NONE;
    if (bctx->kparams->l2_norm_qk == HTP_GDN_L2_NORM_CLAMP && fused_l2 == HTP_GDN_L2_NORM_NONE) {
        const uint32_t t_chunk = bctx->c * 64;
        const uint32_t valid_tokens = hex_smin(64, bctx->kparams->n_tokens - t_chunk);
        gdn_hvx_phase1b_l2_norm_rows(head->q_f32[curr_buf], valid_tokens, S_v, bctx->kparams->l2_eps);
    }

    gdn_f32_to_hmx_tiles(head->q_row_tiles, head->q_prime_row_tiles, NULL,
                         head->q_f32[curr_buf], head->lambda_init_f16[curr_buf], 64, S_v,
                         fused_l2, bctx->kparams->l2_eps);

    const uint16_t * gamma_u16   = (const uint16_t *) head->gamma[curr_buf];
    const HVX_Vector v_gamma     = hvx_vmem(head->gamma[curr_buf]);
    const HVX_Vector v_zero_f16  = Q6_V_vzero();
    const HVX_Vector v_neg20_f16 = hvx_vec_splat_f16(-20.0f);
    const HVX_Vector v_log2e_f16 = hvx_vec_splat_f16(1.4426950408889634f);
    const HVX_Vector v_one_f16   = hvx_vec_splat_f16(1.0f);

    hvx_vmem(head->decay_m + 0) = v_zero_f16;
    hvx_vmem(head->decay_a + 0) = Q6_V_vand_QV(Q6_Q_vsetq2_R(2), v_one_f16);

    // Rows t = 1..30 only use columns 0..t-1 (< 32): pack two rows into the low/high
    // 32-halfword halves of each HVX vector (15 vectors instead of 30) with 0-spill 2-way exp2.
    const HVX_VectorPred q_mask64   = Q6_Q_vsetq2_R(64);
    const HVX_Vector     v_gamma_lo = Q6_V_vmux_QVV(q_mask64, v_gamma, Q6_V_vror_VR(v_gamma, 64));

    for (uint32_t t = 1; t <= 25; t += 4) {
        const uint32_t t0 = t + 0, t1 = t + 1, t2 = t + 2, t3 = t + 3;

        HVX_Vector gt01 = Q6_V_vmux_QVV(q_mask64, Q6_Vh_vsplat_R(gamma_u16[t0]), Q6_Vh_vsplat_R(gamma_u16[t1]));
        HVX_Vector gt23 = Q6_V_vmux_QVV(q_mask64, Q6_Vh_vsplat_R(gamma_u16[t2]), Q6_Vh_vsplat_R(gamma_u16[t3]));

        HVX_Vector d01 = Q6_Vhf_vmax_VhfVhf(v_neg20_f16, Q6_Vhf_vmin_VhfVhf(v_zero_f16, hvx_vec_sub_f16_f16(gt01, v_gamma_lo)));
        HVX_Vector d23 = Q6_Vhf_vmax_VhfVhf(v_neg20_f16, Q6_Vhf_vmin_VhfVhf(v_zero_f16, hvx_vec_sub_f16_f16(gt23, v_gamma_lo)));

        HVX_Vector e01, e23;
        gdn_exp2_f16x2(hvx_vec_mul_f16_f16(d01, v_log2e_f16),
                       hvx_vec_mul_f16_f16(d23, v_log2e_f16), &e01, &e23);

        HVX_Vector e1 = Q6_V_vror_VR(e01, 64);
        HVX_Vector e3 = Q6_V_vror_VR(e23, 64);

        HVX_VectorPred mlt0 = Q6_Q_vsetq2_R(2 * t0);
        HVX_VectorPred mlt1 = Q6_Q_vsetq2_R(2 * t1);
        HVX_VectorPred mlt2 = Q6_Q_vsetq2_R(2 * t2);
        HVX_VectorPred mlt3 = Q6_Q_vsetq2_R(2 * t3);

        HVX_Vector vm0 = Q6_V_vand_QV(mlt0, e01);
        HVX_Vector vm1 = Q6_V_vand_QV(mlt1, e1);
        HVX_Vector vm2 = Q6_V_vand_QV(mlt2, e23);
        HVX_Vector vm3 = Q6_V_vand_QV(mlt3, e3);

        hvx_vmem(head->decay_m + t0 * 64) = vm0;
        hvx_vmem(head->decay_a + t0 * 64) = Q6_V_vmux_QVV(Q6_Q_and_QQn(Q6_Q_vsetq2_R(2 * (t0 + 1)), mlt0), v_one_f16, vm0);
        hvx_vmem(head->decay_m + t1 * 64) = vm1;
        hvx_vmem(head->decay_a + t1 * 64) = Q6_V_vmux_QVV(Q6_Q_and_QQn(Q6_Q_vsetq2_R(2 * (t1 + 1)), mlt1), v_one_f16, vm1);
        hvx_vmem(head->decay_m + t2 * 64) = vm2;
        hvx_vmem(head->decay_a + t2 * 64) = Q6_V_vmux_QVV(Q6_Q_and_QQn(Q6_Q_vsetq2_R(2 * (t2 + 1)), mlt2), v_one_f16, vm2);
        hvx_vmem(head->decay_m + t3 * 64) = vm3;
        hvx_vmem(head->decay_a + t3 * 64) = Q6_V_vmux_QVV(Q6_Q_and_QQn(Q6_Q_vsetq2_R(2 * (t3 + 1)), mlt3), v_one_f16, vm3);
    }

    // Remaining half-width rows t = 29, 30 packed + row t = 31 (columns 0..30 < 32)
    {
        HVX_Vector gt29_30 = Q6_V_vmux_QVV(q_mask64, Q6_Vh_vsplat_R(gamma_u16[29]), Q6_Vh_vsplat_R(gamma_u16[30]));
        HVX_Vector d29_30  = Q6_Vhf_vmax_VhfVhf(v_neg20_f16, Q6_Vhf_vmin_VhfVhf(v_zero_f16, hvx_vec_sub_f16_f16(gt29_30, v_gamma_lo)));
        HVX_Vector d31     = Q6_Vhf_vmax_VhfVhf(v_neg20_f16, Q6_Vhf_vmin_VhfVhf(v_zero_f16, hvx_vec_sub_f16_f16(Q6_Vh_vsplat_R(gamma_u16[31]), v_gamma)));

        HVX_Vector e29_30, e31;
        gdn_exp2_f16x2(hvx_vec_mul_f16_f16(d29_30, v_log2e_f16),
                       hvx_vec_mul_f16_f16(d31,    v_log2e_f16), &e29_30, &e31);

        HVX_Vector e30 = Q6_V_vror_VR(e29_30, 64);

        HVX_VectorPred mlt29 = Q6_Q_vsetq2_R(2 * 29);
        HVX_VectorPred mlt30 = Q6_Q_vsetq2_R(2 * 30);
        HVX_VectorPred mlt31 = Q6_Q_vsetq2_R(2 * 31);

        HVX_Vector vm29 = Q6_V_vand_QV(mlt29, e29_30);
        HVX_Vector vm30 = Q6_V_vand_QV(mlt30, e30);
        HVX_Vector vm31 = Q6_V_vand_QV(mlt31, e31);

        hvx_vmem(head->decay_m + 29 * 64) = vm29;
        hvx_vmem(head->decay_a + 29 * 64) = Q6_V_vmux_QVV(Q6_Q_and_QQn(Q6_Q_vsetq2_R(2 * 30), mlt29), v_one_f16, vm29);
        hvx_vmem(head->decay_m + 30 * 64) = vm30;
        hvx_vmem(head->decay_a + 30 * 64) = Q6_V_vmux_QVV(Q6_Q_and_QQn(Q6_Q_vsetq2_R(2 * 31), mlt30), v_one_f16, vm30);
        hvx_vmem(head->decay_m + 31 * 64) = vm31;
        hvx_vmem(head->decay_a + 31 * 64) = Q6_V_vmux_QVV(Q6_Q_and_QQn(Q6_Q_vsetq2_R(2 * 32), mlt31), v_one_f16, vm31);
    }

    // Full-width rows t = 32..61 in 2-way zero-spill exp2
    for (uint32_t t = 32; t <= 60; t += 2) {
        const uint32_t t0 = t + 0;
        const uint32_t t1 = t + 1;

        HVX_Vector d0 = Q6_Vhf_vmax_VhfVhf(v_neg20_f16, Q6_Vhf_vmin_VhfVhf(v_zero_f16, hvx_vec_sub_f16_f16(Q6_Vh_vsplat_R(gamma_u16[t0]), v_gamma)));
        HVX_Vector d1 = Q6_Vhf_vmax_VhfVhf(v_neg20_f16, Q6_Vhf_vmin_VhfVhf(v_zero_f16, hvx_vec_sub_f16_f16(Q6_Vh_vsplat_R(gamma_u16[t1]), v_gamma)));

        HVX_Vector e0, e1;
        gdn_exp2_f16x2(hvx_vec_mul_f16_f16(d0, v_log2e_f16),
                       hvx_vec_mul_f16_f16(d1, v_log2e_f16), &e0, &e1);

        HVX_VectorPred mlt0 = Q6_Q_vsetq2_R(2 * t0);
        HVX_VectorPred mlt1 = Q6_Q_vsetq2_R(2 * t1);

        HVX_Vector vm0 = Q6_V_vand_QV(mlt0, e0);
        HVX_Vector vm1 = Q6_V_vand_QV(mlt1, e1);

        hvx_vmem(head->decay_m + t0 * 64) = vm0;
        hvx_vmem(head->decay_a + t0 * 64) = Q6_V_vmux_QVV(Q6_Q_and_QQn(Q6_Q_vsetq2_R(2 * (t0 + 1)), mlt0), v_one_f16, vm0);
        hvx_vmem(head->decay_m + t1 * 64) = vm1;
        hvx_vmem(head->decay_a + t1 * 64) = Q6_V_vmux_QVV(Q6_Q_and_QQn(Q6_Q_vsetq2_R(2 * (t1 + 1)), mlt1), v_one_f16, vm1);
    }

    // Final pair t = 62, 63 (t = 63 diagonal is halfword 63 -> uses all1 mask)
    {
        HVX_Vector d0 = Q6_Vhf_vmax_VhfVhf(v_neg20_f16, Q6_Vhf_vmin_VhfVhf(v_zero_f16, hvx_vec_sub_f16_f16(Q6_Vh_vsplat_R(gamma_u16[62]), v_gamma)));
        HVX_Vector d1 = Q6_Vhf_vmax_VhfVhf(v_neg20_f16, Q6_Vhf_vmin_VhfVhf(v_zero_f16, hvx_vec_sub_f16_f16(Q6_Vh_vsplat_R(gamma_u16[63]), v_gamma)));

        HVX_Vector e0, e1;
        gdn_exp2_f16x2(hvx_vec_mul_f16_f16(d0, v_log2e_f16),
                       hvx_vec_mul_f16_f16(d1, v_log2e_f16), &e0, &e1);

        HVX_VectorPred mlt0 = Q6_Q_vsetq2_R(2 * 62);
        HVX_VectorPred mlt1 = Q6_Q_vsetq2_R(2 * 63);
        HVX_VectorPred all1 = Q6_Q_vcmp_eq_VhVh(v_zero_f16, v_zero_f16);

        HVX_Vector vm0 = Q6_V_vand_QV(mlt0, e0);
        HVX_Vector vm1 = Q6_V_vand_QV(mlt1, e1);

        hvx_vmem(head->decay_m + 62 * 64) = vm0;
        hvx_vmem(head->decay_a + 62 * 64) = Q6_V_vmux_QVV(Q6_Q_and_QQn(Q6_Q_vsetq2_R(2 * 63), mlt0), v_one_f16, vm0);
        hvx_vmem(head->decay_m + 63 * 64) = vm1;
        hvx_vmem(head->decay_a + 63 * 64) = Q6_V_vmux_QVV(Q6_Q_and_QQn(all1, mlt1), v_one_f16, vm1);
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_PREP, info);
}

static void gdn_hvx_phase2_worker(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    (void) n;
    struct htp_gdn_batch_context * bctx = (struct htp_gdn_batch_context *) data;
    struct htp_thread_trace * tr = th->trace;
    const uint16_t info = (uint16_t) bctx->c;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_SOLVE, info);

    struct htp_gdn_head_ptrs * head = &bctx->heads[i];
    const uint32_t curr_buf = bctx->curr_buf;

    gdn_build_inv_l_blocks(
        head->inv_row_tiles,
        head->kk_tiles,
        head->decay_m,
        head->b_f32[curr_buf],
        (__fp16 *) head->vtcm_m,
        (__fp16 *) head->vtcm_m + HMX_FP16_TILE_N_ELMS
    );

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_SOLVE, info);
}

static void gdn_hvx_phase3a_worker(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    (void) n;
    struct htp_gdn_batch_context * bctx = (struct htp_gdn_batch_context *) data;
    struct htp_thread_trace * tr = th->trace;
    const uint16_t info = (uint16_t) bctx->c;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_V_PREP, info);

    struct htp_gdn_head_ptrs * head = &bctx->heads[i];
    const uint32_t curr_buf   = bctx->curr_buf;
    const uint32_t S_v        = bctx->S_v;
    const uint32_t n_sv_tiles = S_v / 32;

    const float * restrict v_in = head->v_f32[curr_buf];
    HVX_VectorAlias local_b[2];
    local_b[0].v = hvx_vmem(head->b_f32[curr_buf] + 0);
    local_b[1].v = hvx_vmem(head->b_f32[curr_buf] + 32);

    for (uint32_t r0 = 0; r0 < 2; ++r0) {
        const float * restrict b_r0 = local_b[r0].fp32;
        for (uint32_t c = 0; c < n_sv_tiles; ++c) {
            const HVX_Vector * restrict t_in  = (const HVX_Vector *) (head->v_inter_tiles + (r0 * n_sv_tiles + c) * HMX_FP16_TILE_N_ELMS);
            HVX_Vector * restrict       t_out = (HVX_Vector *) (head->v_prime_col_tiles + (c * 2 + r0) * HMX_FP16_TILE_N_ELMS);

            for (uint32_t r = 0; r < 16; ++r) {
                const uint32_t t0 = r0 * 32 + 2 * r;
                const uint32_t t1 = t0 + 1;

                HVX_VectorPair vi  = hvx_vec_f16_to_f32_shuff(t_in[r]);
                HVX_Vector     vv0 = hvx_vmem(v_in + t0 * S_v + c * 32);
                HVX_Vector     vv1 = hvx_vmem(v_in + t1 * S_v + c * 32);
                HVX_Vector     vb0 = hvx_vec_splat_f32(b_r0[2 * r + 0]);
                HVX_Vector     vb1 = hvx_vec_splat_f32(b_r0[2 * r + 1]);

                HVX_Vector vp0 = Q6_Vqf32_vmpy_VsfVsf(hvx_vec_sub_f32_f32(vv0, Q6_V_lo_W(vi)), vb0);
                HVX_Vector vp1 = Q6_Vqf32_vmpy_VsfVsf(hvx_vec_sub_f32_f32(vv1, Q6_V_hi_W(vi)), vb1);

                t_out[r] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(vp1, vp0));
            }
        }
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_V_PREP, info);
}

static void gdn_hvx_phase3b_worker(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    (void) n;
    struct htp_gdn_batch_context * bctx = (struct htp_gdn_batch_context *) data;
    struct htp_thread_trace * tr = th->trace;
    const uint16_t info = (uint16_t) bctx->c;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_V_PREP, info);

    struct htp_gdn_head_ptrs * head = &bctx->heads[i];

    const HVX_Vector * restrict qk00 = (const HVX_Vector *) (head->qk_tiles + 0 * HMX_FP16_TILE_N_ELMS);
    const HVX_Vector * restrict qk01 = (const HVX_Vector *) (head->qk_tiles + 1 * HMX_FP16_TILE_N_ELMS);
    const HVX_Vector * restrict qk10 = (const HVX_Vector *) (head->qk_tiles + 2 * HMX_FP16_TILE_N_ELMS);
    const HVX_Vector * restrict qk11 = (const HVX_Vector *) (head->qk_tiles + 3 * HMX_FP16_TILE_N_ELMS);

    HVX_Vector * restrict a00 = (HVX_Vector *) (head->a_row_tiles + 0 * HMX_FP16_TILE_N_ELMS);
    HVX_Vector * restrict a01 = (HVX_Vector *) (head->a_row_tiles + 1 * HMX_FP16_TILE_N_ELMS);
    HVX_Vector * restrict a10 = (HVX_Vector *) (head->a_row_tiles + 2 * HMX_FP16_TILE_N_ELMS);
    HVX_Vector * restrict a11 = (HVX_Vector *) (head->a_row_tiles + 3 * HMX_FP16_TILE_N_ELMS);

    for (uint32_t r = 0; r < 16; ++r) {
        HVX_VectorPair vp0 = Q6_W_vdeal_VVR(qk01[r], qk00[r], -2);
        HVX_Vector r0 = hvx_vec_mul_f16_f16(Q6_V_lo_W(vp0), hvx_vmem(head->decay_a + (2 * r + 0) * 64));
        HVX_Vector r1 = hvx_vec_mul_f16_f16(Q6_V_hi_W(vp0), hvx_vmem(head->decay_a + (2 * r + 1) * 64));
        HVX_VectorPair pa0 = Q6_W_vshuff_VVR(r1, r0, -2);
        a00[r] = Q6_V_lo_W(pa0);
        a01[r] = Q6_V_hi_W(pa0);

        HVX_VectorPair vp1 = Q6_W_vdeal_VVR(qk11[r], qk10[r], -2);
        HVX_Vector r2 = hvx_vec_mul_f16_f16(Q6_V_lo_W(vp1), hvx_vmem(head->decay_a + (32 + 2 * r + 0) * 64));
        HVX_Vector r3 = hvx_vec_mul_f16_f16(Q6_V_hi_W(vp1), hvx_vmem(head->decay_a + (32 + 2 * r + 1) * 64));
        HVX_VectorPair pa1 = Q6_W_vshuff_VVR(r3, r2, -2);
        a10[r] = Q6_V_lo_W(pa1);
        a11[r] = Q6_V_hi_W(pa1);
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_V_PREP, info);
}

static void gdn_hvx_phase4_worker(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    (void) n;
    struct htp_gdn_batch_context * bctx = (struct htp_gdn_batch_context *) data;
    struct htp_thread_trace * tr = th->trace;
    const uint16_t info = (uint16_t) bctx->c;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_D_PREP, info);

    struct htp_gdn_head_ptrs * head = &bctx->heads[i];
    const uint32_t S_v = bctx->S_v;
    HVX_VectorAlias local_decay;
    local_decay.v = hvx_vmem(head->decay_a + 63 * 64);

    gdn_delta_tiles_to_d_row_tiles(head->d_row_tiles, head->delta_tiles, local_decay.h, S_v, head->vtcm_m, head->vtcm_tmp);

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_D_PREP, info);
}

static __attribute__((noinline)) void gdn_hvx_phase5_head(
    struct htp_gdn_batch_context * bctx,
    unsigned int i
) {
    struct htp_gdn_head_ptrs * head = &bctx->heads[i];
    const uint32_t   curr_buf   = bctx->curr_buf;
    const uint32_t   S_v        = bctx->S_v;
    const uint32_t   n_sv_tiles = S_v / 32;
    const HVX_Vector vscale     = hvx_vec_splat_f32(bctx->scale);
    float * restrict o_out      = head->o_f32[curr_buf];

    for (uint32_t r0 = 0; r0 < 2; ++r0) {
        for (uint32_t c = 0; c < n_sv_tiles; ++c) {
            const HVX_Vector * restrict t_inter = (const HVX_Vector *) (head->o_inter_tiles + (r0 * n_sv_tiles + c) * HMX_FP16_TILE_N_ELMS);
            const HVX_Vector * restrict t_intra = (const HVX_Vector *) (head->o_intra_tiles + (r0 * n_sv_tiles + c) * HMX_FP16_TILE_N_ELMS);

            for (uint32_t r = 0; r < 16; ++r) {
                HVX_VectorPair pi = hvx_vec_f16_to_f32_shuff(t_inter[r]);
                HVX_VectorPair pa = hvx_vec_f16_to_f32_shuff(t_intra[r]);

                HVX_Vector o0 = hvx_vec_mul_f32_f32(hvx_vec_add_f32_f32(Q6_V_lo_W(pi), Q6_V_lo_W(pa)), vscale);
                HVX_Vector o1 = hvx_vec_mul_f32_f32(hvx_vec_add_f32_f32(Q6_V_hi_W(pi), Q6_V_hi_W(pa)), vscale);

                hvx_vmem(o_out + (r0 * 32 + 2 * r + 0) * S_v + c * 32) = o0;
                hvx_vmem(o_out + (r0 * 32 + 2 * r + 1) * S_v + c * 32) = o1;
            }
        }
    }
}

static void gdn_hvx_phase5_worker(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    (void) n;
    struct htp_gdn_batch_context * bctx = (struct htp_gdn_batch_context *) data;
    struct htp_thread_trace * tr = th->trace;
    const uint16_t info = (uint16_t) bctx->c;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_OUT, info);

    gdn_hvx_phase5_head(bctx, i);

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_OUT, info);

    if (bctx->run_next_phase1a) {
        const uint32_t next_c   = bctx->c + 1u;
        const uint32_t next_buf = bctx->curr_buf ^ 1u;
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_PREP, (uint16_t) next_c);
        gdn_hvx_phase1a_head(bctx, i, next_c, next_buf, bctx->vtcm_g_raw_next, bctx->vtcm_b_raw_next);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_PREP, (uint16_t) next_c);
    }
}

static void gdn_hvx_phase6_worker(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    (void) n;
    struct htp_gdn_batch_context * bctx = (struct htp_gdn_batch_context *) data;
    struct htp_thread_trace * tr = th->trace;
    const uint16_t info = (uint16_t) bctx->c;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_STATE, info);

    struct htp_gdn_head_ptrs * head = &bctx->heads[i];
    const uint32_t S_v       = bctx->S_v;
    const uint32_t n_tiles   = S_v / 32;
    const uint32_t c         = bctx->c;
    const uint32_t n_chunks  = bctx->kparams->n_chunks;
    const bool     need_pack = (c + 1 < n_chunks);

    HVX_VectorAlias last_lambda;
    last_lambda.v = hvx_vmem(head->lambda_init[bctx->curr_buf] + 32);
    const HVX_Vector v_l_final   = hvx_vec_splat_f32(last_lambda.fp32[31]);
    const HVX_Vector v_scat_base = hvx_vmem(hmx_transpose_scatter_offsets);
    const HVX_Vector v_scat_step = Q6_V_vsplat_R(4);
    const HVX_Vector v_scat_row2 = Q6_V_vsplat_R(8);
    const size_t     pair_region = (size_t) (2 * HMX_FP16_TILE_SIZE - 1);

    float * restrict s_state = head->s_state;

    for (uint32_t r0 = 0; r0 < n_tiles; ++r0) {
        __fp16 * col_r0_base = head->s_col_tiles + (size_t) r0 * n_tiles * HMX_FP16_TILE_N_ELMS;
        for (uint32_t d = 0; d < S_v / 64; ++d) {
            const HVX_Vector * restrict t0 = (const HVX_Vector *) (head->s_update_tiles + (r0 * n_tiles + 2 * d + 0) * HMX_FP16_TILE_N_ELMS);
            const HVX_Vector * restrict t1 = (const HVX_Vector *) (head->s_update_tiles + (r0 * n_tiles + 2 * d + 1) * HMX_FP16_TILE_N_ELMS);
            __fp16 * col_tb = col_r0_base + (size_t) (2 * d) * HMX_FP16_TILE_N_ELMS;

            HVX_Vector v_off0 = v_scat_base;
            HVX_Vector v_off1 = Q6_Vw_vadd_VwVw(v_scat_base, v_scat_step);

            for (uint32_t r = 0; r < 16; ++r) {
                HVX_VectorPair p0 = hvx_vec_f16_to_f32_shuff(t0[r]);
                HVX_VectorPair p1 = hvx_vec_f16_to_f32_shuff(t1[r]);

                float * s0 = s_state + (size_t) (r0 * 32 + 2 * r + 0) * S_v + d * 64;
                float * s1 = s_state + (size_t) (r0 * 32 + 2 * r + 1) * S_v + d * 64;

                HVX_Vector n0_lo_q = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(s0 +  0), v_l_final), Q6_V_lo_W(p0));
                HVX_Vector n0_hi_q = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(s0 + 32), v_l_final), Q6_V_lo_W(p1));
                HVX_Vector n1_lo_q = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(s1 +  0), v_l_final), Q6_V_hi_W(p0));
                HVX_Vector n1_hi_q = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(s1 + 32), v_l_final), Q6_V_hi_W(p1));

                HVX_Vector s0_lo = Q6_Vsf_equals_Vqf32(n0_lo_q);
                HVX_Vector s0_hi = Q6_Vsf_equals_Vqf32(n0_hi_q);
                HVX_Vector s1_lo = Q6_Vsf_equals_Vqf32(n1_lo_q);
                HVX_Vector s1_hi = Q6_Vsf_equals_Vqf32(n1_hi_q);

                hvx_vmem(s0 +  0) = s0_lo;
                hvx_vmem(s0 + 32) = s0_hi;
                hvx_vmem(s1 +  0) = s1_lo;
                hvx_vmem(s1 + 32) = s1_hi;

                if (need_pack) {
                    HVX_Vector vh0 = hvx_vec_f32_to_f16(s0_lo, s0_hi);
                    HVX_Vector vh1 = hvx_vec_f32_to_f16(s1_lo, s1_hi);
                    Q6_vscatter_RMVwV((size_t) col_tb, pair_region, v_off0, vh0);
                    Q6_vscatter_RMVwV((size_t) col_tb, pair_region, v_off1, vh1);
                    v_off0 = Q6_Vw_vadd_VwVw(v_off0, v_scat_row2);
                    v_off1 = Q6_Vw_vadd_VwVw(v_off1, v_scat_row2);
                }
            }
        }
    }

    if (need_pack) {
        hvx_gather_sync(head->s_col_tiles);
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_STATE, info);
}


static int gated_delta_net_f32_hmx_chunked(
    struct htp_ops_context * octx,
    const struct htp_gdn_kernel_params * kparams,
    uint32_t row_start,
    uint32_t nrows,
    dma_addr_t state_in_dma_base,
    bool state_in_is_f16
) {
    const struct htp_tensor * q         = octx->src[0];
    const struct htp_tensor * k         = octx->src[1];
    const struct htp_tensor * v         = octx->src[2];
    const struct htp_tensor * g         = octx->src[3];
    const struct htp_tensor * beta      = octx->src[4];
    const struct htp_tensor * dst       = octx->dst;
    const struct htp_tensor * dst_cache = octx->dsts[1];

    const uint32_t S_v        = kparams->S_v;
    const uint32_t H          = kparams->H;
    const uint32_t n_tokens   = kparams->n_tokens;
    const float    scale      = kparams->scale;
    const uint32_t chunk_size = kparams->chunk_size;
    const uint32_t n_chunks   = kparams->n_chunks;
    const uint32_t n_sv_tiles = S_v / 32;

    struct htp_gdn_hmx_vtcm_layout L;
    htp_gdn_hmx_vtcm_layout_build(&L, S_v, chunk_size, kparams->n_heads_batch, kparams->n_hvx, kparams->pipeline != 0);

    if (L.total_bytes > octx->ctx->vtcm_size) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    uint8_t * const vtcm_base = (uint8_t *) octx->ctx->vtcm_base;

    float * vtcm_g_raw[2] = {
        VTCM_LAYOUT_PTR(float, vtcm_base, L.off_g_raw[0]),
        L.pipeline ? VTCM_LAYOUT_PTR(float, vtcm_base, L.off_g_raw[1]) : VTCM_LAYOUT_PTR(float, vtcm_base, L.off_g_raw[0])
    };
    float * vtcm_b_raw[2] = {
        VTCM_LAYOUT_PTR(float, vtcm_base, L.off_b_raw[0]),
        L.pipeline ? VTCM_LAYOUT_PTR(float, vtcm_base, L.off_b_raw[1]) : VTCM_LAYOUT_PTR(float, vtcm_base, L.off_b_raw[0])
    };

    uint8_t * vtcm_scales_1 = VTCM_LAYOUT_PTR(uint8_t, vtcm_base, L.off_scales_1);
    hmx_init_column_scales(vtcm_scales_1, Q6_V_vsplat_R(0x3c00));

    hmx_queue_t  hmx_q = octx->ctx->hmx_queue;
    dma_queue *  dma_q = octx->ctx->dma[0];
    work_queue_t wp    = octx->ctx->hvx_queue;

    struct htp_gdn_head_ptrs heads[8];
    struct htp_gdn_hmx_gemm_task gemm_tasks[8][9];

    uint32_t n_batch = 1;
    for (uint32_t r = row_start; r < row_start + nrows; r += n_batch) {
        const uint32_t head_in_seq         = fastmodulo(r, H, &kparams->div_H);
        const uint32_t iv3                 = fastdiv(r, &kparams->div_H);
        const uint32_t heads_left_in_seq   = H - head_in_seq;
        const uint32_t heads_left_in_range = (row_start + nrows) - r;
        n_batch = hex_smin((uint32_t) kparams->n_heads_batch, hex_smin(heads_left_in_seq, heads_left_in_range));

        for (uint32_t h = 0; h < n_batch; ++h) {
            gdn_init_head_ptrs(&heads[h], &L, vtcm_base, h, head_in_seq, iv3,
                               q, k, v, state_in_dma_base, state_in_is_f16, dst, dst_cache, kparams, S_v, H, n_tokens, chunk_size);
        }

        struct htp_gdn_batch_context bctx;
        bctx.heads            = heads;
        bctx.vtcm_g_raw       = NULL;
        bctx.vtcm_b_raw       = NULL;
        bctx.vtcm_g_raw_next  = NULL;
        bctx.vtcm_b_raw_next  = NULL;
        bctx.curr_buf         = 0;
        bctx.c                = 0;
        bctx.n_batch          = n_batch;
        bctx.S_v              = S_v;
        bctx.scale            = scale;
        bctx.state_in_is_f16  = state_in_is_f16;
        bctx.run_next_phase1a = false;
        bctx.octx             = octx;
        bctx.kparams          = kparams;

        for (uint32_t h = 0; h < n_batch; ++h) {
            if (state_in_is_f16) {
                dma_queue_push(dma_q, dma_make_data(heads[h].s_f16, heads[h].state_in_dma),
                               S_v * sizeof(__fp16), S_v * sizeof(__fp16), S_v * sizeof(__fp16), S_v);
            } else {
                dma_queue_push(dma_q, dma_make_data(heads[h].s_state, heads[h].state_in_dma),
                               S_v * sizeof(float), S_v * sizeof(float), S_v * sizeof(float), S_v);
            }
        }
        for (uint32_t h = 0; h < n_batch; ++h) {
            dma_queue_pop(dma_q);
        }

        if (n_chunks > 0) {
            work_queue_run(wp, gdn_hvx_init_state_worker, &bctx, n_batch);

            const uint32_t chunk0_tokens = hex_smin(chunk_size, n_tokens);
            for (uint32_t h = 0; h < n_batch; ++h) {
                gdn_dma_push_chunk_inputs(dma_q, heads[h].q_f32[0], heads[h].k_f32[0], heads[h].v_f32[0],
                                          q, k, v, heads[h].iq3, heads[h].iq1, heads[h].ik3, heads[h].ik1,
                                          heads[h].iv3, heads[h].iv1, 0, chunk0_tokens, S_v);
            }
            gdn_dma_push_chunk_gb(dma_q, vtcm_g_raw[0], vtcm_b_raw[0], g, beta, iv3, head_in_seq, 0, chunk0_tokens, n_batch);

            if (L.pipeline) {
                for (uint32_t h = 0; h < n_batch; ++h) {
                    dma_queue_pop(dma_q);
                    dma_queue_pop(dma_q);
                    dma_queue_pop(dma_q);
                }
                dma_queue_pop(dma_q);
                dma_queue_pop(dma_q);

                if (n_chunks > 1) {
                    const uint32_t chunk1_tokens = hex_smin(chunk_size, n_tokens - chunk_size);
                    for (uint32_t h = 0; h < n_batch; ++h) {
                        gdn_dma_push_chunk_inputs(dma_q, heads[h].q_f32[1], heads[h].k_f32[1], heads[h].v_f32[1],
                                                  q, k, v, heads[h].iq3, heads[h].iq1, heads[h].ik3, heads[h].ik1,
                                                  heads[h].iv3, heads[h].iv1, chunk_size, chunk1_tokens, S_v);
                    }
                    gdn_dma_push_chunk_gb(dma_q, vtcm_g_raw[1], vtcm_b_raw[1],
                                          g, beta, iv3, head_in_seq, chunk_size, chunk1_tokens, n_batch);
                }

                bctx.curr_buf   = 0;
                bctx.c          = 0;
                bctx.vtcm_g_raw = vtcm_g_raw[0];
                bctx.vtcm_b_raw = vtcm_b_raw[0];
                work_queue_run(wp, gdn_hvx_phase1a_worker, &bctx, n_batch);
                for (uint32_t h = 0; h < n_batch; ++h) {
                    htp_gdn_push_hmx_gemm_task(hmx_q, &gemm_tasks[h][0], heads[h].k_row_tiles[0], heads[h].k_col_tiles, heads[h].kk_tiles, 2, 2, n_sv_tiles, vtcm_scales_1);
                }
            }
        }

        for (uint32_t c = 0; c < n_chunks; ++c) {
            const uint32_t curr_buf = L.pipeline ? (c & 1u) : 0u;
            const uint32_t next_buf = L.pipeline ? ((c + 1u) & 1u) : 0u;
            const uint32_t t_chunk  = c * chunk_size;
            const bool     has_next = (c + 1u < n_chunks);

            bctx.curr_buf         = curr_buf;
            bctx.c                = c;
            bctx.vtcm_g_raw       = vtcm_g_raw[curr_buf];
            bctx.vtcm_b_raw       = vtcm_b_raw[curr_buf];
            bctx.vtcm_g_raw_next  = vtcm_g_raw[next_buf];
            bctx.vtcm_b_raw_next  = vtcm_b_raw[next_buf];
            bctx.run_next_phase1a = false;

            if (!L.pipeline) {
                for (uint32_t h = 0; h < n_batch; ++h) {
                    dma_queue_pop(dma_q);
                    dma_queue_pop(dma_q);
                    dma_queue_pop(dma_q);
                }
                dma_queue_pop(dma_q);
                dma_queue_pop(dma_q);

                work_queue_run(wp, gdn_hvx_phase1a_worker, &bctx, n_batch);
                for (uint32_t h = 0; h < n_batch; ++h) {
                    htp_gdn_push_hmx_gemm_task(hmx_q, &gemm_tasks[h][0], heads[h].k_row_tiles[0], heads[h].k_col_tiles, heads[h].kk_tiles, 2, 2, n_sv_tiles, vtcm_scales_1);
                }
            }

            for (uint32_t h = 0; h < n_batch; ++h) {
                htp_gdn_push_hmx_gemm_task(hmx_q, &gemm_tasks[h][2], heads[h].k_prime_row_tiles, heads[h].s_col_tiles, heads[h].v_inter_tiles, 2, n_sv_tiles, n_sv_tiles, vtcm_scales_1);
            }

            work_queue_run(wp, gdn_hvx_phase1b_worker, &bctx, n_batch);

            for (uint32_t h = 0; h < n_batch; ++h) {
                hmx_queue_pop(hmx_q);
            }

            for (uint32_t h = 0; h < n_batch; ++h) {
                htp_gdn_push_hmx_gemm_task(hmx_q, &gemm_tasks[h][1], heads[h].q_row_tiles, heads[h].k_col_tiles, heads[h].qk_tiles, 2, 2, n_sv_tiles, vtcm_scales_1);
            }
            for (uint32_t h = 0; h < n_batch; ++h) {
                htp_gdn_push_hmx_gemm_task(hmx_q, &gemm_tasks[h][3], heads[h].q_prime_row_tiles, heads[h].s_col_tiles, heads[h].o_inter_tiles, 2, n_sv_tiles, n_sv_tiles, vtcm_scales_1);
            }

            work_queue_run(wp, gdn_hvx_phase2_worker, &bctx, n_batch);

            for (uint32_t h = 0; h < n_batch; ++h) {
                hmx_queue_pop(hmx_q);
            }
            for (uint32_t h = 0; h < n_batch; ++h) {
                hmx_queue_pop(hmx_q);
            }

            for (uint32_t h = 0; h < n_batch; ++h) {
                htp_gdn_push_hmx_gemm_task(
                    hmx_q, &gemm_tasks[h][7],
                    (__fp16 *) heads[h].vtcm_m,
                    heads[h].inv_row_tiles + 0 * HMX_FP16_TILE_N_ELMS,
                    (__fp16 *) heads[h].vtcm_tmp,
                    1, 1, 1, vtcm_scales_1
                );
            }
            for (uint32_t h = 0; h < n_batch; ++h) {
                htp_gdn_push_hmx_gemm_task(
                    hmx_q, &gemm_tasks[h][8],
                    (__fp16 *) heads[h].vtcm_m + HMX_FP16_TILE_N_ELMS,
                    (__fp16 *) heads[h].vtcm_tmp,
                    heads[h].inv_row_tiles + 2 * HMX_FP16_TILE_N_ELMS,
                    1, 1, 1, vtcm_scales_1
                );
            }

            work_queue_run(wp, gdn_hvx_phase3a_worker, &bctx, n_batch);

            for (uint32_t h = 0; h < n_batch; ++h) {
                hmx_queue_pop(hmx_q);
            }
            for (uint32_t h = 0; h < n_batch; ++h) {
                hmx_queue_pop(hmx_q);
            }
            for (uint32_t h = 0; h < n_batch; ++h) {
                hmx_queue_pop(hmx_q);
            }

            // Push delta = inv * v_prime, overlap with phase3b (a_row_tiles from qk_tiles).
            for (uint32_t h = 0; h < n_batch; ++h) {
                htp_gdn_push_hmx_gemm_task(hmx_q, &gemm_tasks[h][4], heads[h].inv_row_tiles, heads[h].v_prime_col_tiles, heads[h].delta_tiles, 2, n_sv_tiles, 2, vtcm_scales_1);
            }

            work_queue_run(wp, gdn_hvx_phase3b_worker, &bctx, n_batch);

            for (uint32_t h = 0; h < n_batch; ++h) {
                hmx_queue_pop(hmx_q);
            }

            // Push o_intra = a * delta (reading delta_tiles directly in row-major tile order),
            // overlapping completely with phase4 (d_row_tiles from delta_tiles)!
            for (uint32_t h = 0; h < n_batch; ++h) {
                htp_gdn_push_hmx_gemm_task_rowmajor_b(hmx_q, &gemm_tasks[h][5], heads[h].a_row_tiles, heads[h].delta_tiles, heads[h].o_intra_tiles, 2, n_sv_tiles, 2, vtcm_scales_1);
            }

            work_queue_run(wp, gdn_hvx_phase4_worker, &bctx, n_batch);

            for (uint32_t h = 0; h < n_batch; ++h) {
                hmx_queue_pop(hmx_q);
            }

            // Push s_update = d^T * k (reading k_row_tiles[curr_buf] directly in row-major tile order),
            // overlapping with phase5(c) + next chunk's phase1a(c+1) when pipelined!
            for (uint32_t h = 0; h < n_batch; ++h) {
                htp_gdn_push_hmx_gemm_task_rowmajor_b(hmx_q, &gemm_tasks[h][6], heads[h].d_row_tiles, heads[h].k_row_tiles[curr_buf], heads[h].s_update_tiles, n_sv_tiles, n_sv_tiles, 2, vtcm_scales_1);
            }

            if (L.pipeline) {
                if (c > 0) {
                    for (uint32_t h = 0; h < n_batch; ++h) {
                        dma_queue_pop(dma_q); // drain OUT(c-1)
                    }
                }
                if (has_next) {
                    for (uint32_t h = 0; h < n_batch; ++h) {
                        dma_queue_pop(dma_q); // drain IN(c+1)
                        dma_queue_pop(dma_q);
                        dma_queue_pop(dma_q);
                    }
                    dma_queue_pop(dma_q);
                    dma_queue_pop(dma_q);
                    bctx.run_next_phase1a = true;
                }
            }

            work_queue_run(wp, gdn_hvx_phase5_worker, &bctx, n_batch);

            const uint32_t valid_tokens = hex_smin(chunk_size, n_tokens - t_chunk);
            for (uint32_t h = 0; h < n_batch; ++h) {
                const dma_addr_t attn_chunk_dma = dst->data +
                    ((uint64_t) heads[h].iv3 * n_tokens * H + (uint64_t) t_chunk * H + heads[h].iv1) * S_v * sizeof(float);
                dma_queue_push(dma_q, dma_make_data(attn_chunk_dma, heads[h].o_f32[curr_buf]),
                               dst->nb[1], S_v * sizeof(float), S_v * sizeof(float), valid_tokens);
            }

            if (L.pipeline && c + 2u < n_chunks) {
                const uint32_t pref_t_chunk = (c + 2u) * chunk_size;
                const uint32_t pref_tokens  = hex_smin(chunk_size, n_tokens - pref_t_chunk);
                for (uint32_t h = 0; h < n_batch; ++h) {
                    gdn_dma_push_chunk_inputs(dma_q, heads[h].q_f32[curr_buf], heads[h].k_f32[curr_buf], heads[h].v_f32[curr_buf],
                                              q, k, v, heads[h].iq3, heads[h].iq1, heads[h].ik3, heads[h].ik1,
                                              heads[h].iv3, heads[h].iv1, pref_t_chunk, pref_tokens, S_v);
                }
                gdn_dma_push_chunk_gb(dma_q, vtcm_g_raw[curr_buf], vtcm_b_raw[curr_buf],
                                      g, beta, iv3, head_in_seq, pref_t_chunk, pref_tokens, n_batch);
            }

            for (uint32_t h = 0; h < n_batch; ++h) {
                hmx_queue_pop(hmx_q); // s_update(c) done
            }

            if (L.pipeline && has_next) {
                // Launch kk(c+1) on HMX immediately so it overlaps completely with phase6(c)!
                for (uint32_t h = 0; h < n_batch; ++h) {
                    htp_gdn_push_hmx_gemm_task(hmx_q, &gemm_tasks[h][0], heads[h].k_row_tiles[next_buf], heads[h].k_col_tiles, heads[h].kk_tiles, 2, 2, n_sv_tiles, vtcm_scales_1);
                }
            }

            work_queue_run(wp, gdn_hvx_phase6_worker, &bctx, n_batch);

            if (!L.pipeline && has_next) {
                for (uint32_t h = 0; h < n_batch; ++h) {
                    dma_queue_pop(dma_q); // drain OUT(c) before reusing single buffer
                }
                const uint32_t next_t_chunk = (c + 1u) * chunk_size;
                const uint32_t next_tokens  = hex_smin(chunk_size, n_tokens - next_t_chunk);
                for (uint32_t h = 0; h < n_batch; ++h) {
                    gdn_dma_push_chunk_inputs(dma_q, heads[h].q_f32[0], heads[h].k_f32[0], heads[h].v_f32[0],
                                              q, k, v, heads[h].iq3, heads[h].iq1, heads[h].ik3, heads[h].ik1,
                                              heads[h].iv3, heads[h].iv1, next_t_chunk, next_tokens, S_v);
                }
                gdn_dma_push_chunk_gb(dma_q, vtcm_g_raw[0], vtcm_b_raw[0],
                                      g, beta, iv3, head_in_seq, next_t_chunk, next_tokens, n_batch);
            }
        }

        if (n_chunks > 0) {
            for (uint32_t h = 0; h < n_batch; ++h) {
                dma_queue_pop(dma_q);
            }
        }

        for (uint32_t h = 0; h < n_batch; ++h) {
            dma_queue_push(dma_q, dma_make_data(heads[h].state_out_dma, heads[h].s_state),
                           S_v * sizeof(float), S_v * sizeof(float), S_v * sizeof(float), S_v);
        }
        for (uint32_t h = 0; h < n_batch; ++h) {
            dma_queue_pop(dma_q);
        }
    }

    dma_queue_flush(dma_q);
    return HTP_STATUS_OK;
}

int op_gated_delta_net(struct htp_ops_context * octx) {
    const struct htp_tensor * dst = octx->dst;

    for (int i = 0; i < 6; i++) {
        if (htp_tensor_is_extended(octx->src[i])) {
            return HTP_STATUS_NO_SUPPORT;
        }
    }
    if (htp_tensor_is_extended(octx->dst)) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (octx->dsts[1]) {
        const struct htp_tensor * dst_cache = octx->dsts[1];
        if (dst_cache->type != HTP_TYPE_F32 || htp_tensor_is_extended(dst_cache)) {
            return HTP_STATUS_NO_SUPPORT;
        }
    }
    if (octx->dsts[2]) {
        const struct htp_tensor * dst_snap = octx->dsts[2];
        if (dst_snap->type != HTP_TYPE_F16 || htp_tensor_is_extended(dst_snap)) {
            return HTP_STATUS_NO_SUPPORT;
        }
    }

    const struct htp_gdn_kernel_params * kparams = (const struct htp_gdn_kernel_params *) octx->kernel_params;
    if (!htp_ops_context_set_n_hvx(octx, kparams->n_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    dma_addr_t state_in_dma_base = octx->src[5]->data;
    bool       state_in_is_f16   = false;

    if (octx->src[6] != NULL) {
        const struct htp_tensor * idx_t = octx->src[6];
        if (idx_t->type != HTP_TYPE_I32 || htp_tensor_is_extended(idx_t)) {
            return HTP_STATUS_NO_SUPPORT;
        }
        const int32_t raw_slot = *(const int32_t *) (uintptr_t) idx_t->data;
        if (raw_slot < 0) {
            return HTP_STATUS_INVAL_PARAMS;
        }
        const uint32_t slot = (uint32_t) raw_slot;
        const struct htp_tensor * state_t = octx->src[5];
        const struct htp_tensor * snap_t  = octx->src[7];
        if (snap_t != NULL && slot >= state_t->ne[1]) {
            if (snap_t->type != HTP_TYPE_F16 || htp_tensor_is_extended(snap_t)) {
                return HTP_STATUS_NO_SUPPORT;
            }
            const uint32_t snap_row = slot - state_t->ne[1];
            if (snap_row >= snap_t->ne[1]) {
                return HTP_STATUS_INVAL_PARAMS;
            }
            state_in_dma_base = snap_t->data + (uint64_t) snap_row * (uint64_t) snap_t->nb[1];
            state_in_is_f16   = true;
        } else {
            if (slot >= state_t->ne[1]) {
                return HTP_STATUS_INVAL_PARAMS;
            }
            state_in_dma_base = state_t->data + (uint64_t) slot * (uint64_t) state_t->nb[1];
            state_in_is_f16   = false;
        }
    }

    const uint32_t S_v        = kparams->S_v;
    const uint32_t H          = kparams->H;
    const uint32_t n_tokens   = kparams->n_tokens;
    const uint32_t n_seqs     = kparams->n_seqs;
    const uint32_t total_rows = kparams->total_rows;
    const bool     tree_verify = (kparams->flags & HTP_GDN_FLAG_TREE_VERIFY) != 0;
    if (tree_verify) {
        if (n_tokens < 1u || n_tokens > 8u || n_seqs != 1u ||
            kparams->K < n_tokens ||
            kparams->kernel_type == HTP_GDN_KERNEL_HMX_CHUNKED ||
            kparams->tree_parent[0] != -1) {
            return HTP_STATUS_INVAL_PARAMS;
        }
        for (uint32_t t = 1u; t < n_tokens; ++t) {
            const int8_t p = kparams->tree_parent[t];
            if (p < 0 || (uint32_t) p >= t) {
                return HTP_STATUS_INVAL_PARAMS;
            }
        }
    }
    uint32_t row_start = 0;
    uint32_t nrows     = total_rows;

    if (octx->ctx->mdev.count > 1) {
        const bool can_split = htp_tensor_mdev_data_aligned(dst) &&
                               ((dst->nb[1] & (HTP_TENSOR_MDEV_LINE_SIZE - 1)) == 0);
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(
            total_rows,
            can_split ? 1 : 0,
            octx->ctx->mdev.idx,
            octx->ctx->mdev.count,
            &octx->ctx->mdev.count_div
        );
        row_start = range.start;
        nrows     = range.count;
    } else if (octx->op_params[1] != 0) {
        row_start = octx->op_params[1];
        nrows     = octx->op_params[2];
    }

    if (nrows == 0) {
        return HTP_STATUS_OK;
    }

    if (kparams->kernel_type == HTP_GDN_KERNEL_HMX_CHUNKED) {
        return gated_delta_net_f32_hmx_chunked(octx, kparams, row_start, nrows, state_in_dma_base, state_in_is_f16);
    }

    const uint32_t n_hvx = (nrows < octx->n_hvx) ? nrows : octx->n_hvx;
    const struct htp_tensor * dst_cache = octx->dsts[1];
    const struct htp_tensor * dst_snap  = octx->dsts[2];
    const dma_addr_t gdn_tail_dma = dst->data + (uint64_t) S_v * H * n_tokens * n_seqs * sizeof(float);
    const uint32_t n_written = MIN(n_tokens, kparams->K);

    struct htp_gdn_context gctx;
    gctx.octx               = octx;
    gctx.kparams            = kparams;
    gctx.row_start          = row_start;
    gctx.nrows              = nrows;
    gctx.state_in_dma_base  = state_in_dma_base;
    gctx.state_in_is_f16    = state_in_is_f16;
    gctx.state_out_dma_base = dst_cache ? dst_cache->data : gdn_tail_dma;
    gctx.snap_out_is_f16    = (dst_snap != NULL);
    if (dst_snap != NULL) {
        gctx.snap_out_dma_base = dst_snap->data;
    } else if (dst_cache != NULL && dst_cache->ne[2] >= n_written) {
        gctx.snap_out_dma_base = dst_cache->data;
    } else {
        gctx.snap_out_dma_base = gdn_tail_dma;
    }

    htp_gdn_vtcm_layout_build(&gctx.layout, S_v, n_hvx);
    gctx.vtcm_base         = VTCM_LAYOUT_PTR(uint8_t, octx->ctx->vtcm_base, gctx.layout.off_state);
    gctx.state_f16_aligned = hex_round_up((size_t) S_v * S_v * sizeof(__fp16), 128);
    gctx.snap_slot_aligned = gctx.snap_out_is_f16 ? gctx.state_f16_aligned : gctx.layout.state_aligned;
    gctx.dma_snap_max      = 0;
    gctx.dma_snap_stride   = 0;
    gctx.wy_scratch_off    = 0;
    gctx.wy_enabled        = false;

    if (gctx.layout.total_bytes > octx->ctx->vtcm_size) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    const bool readonly_query = (kparams->flags & HTP_GDN_FLAG_READONLY_QUERY) != 0;
    const bool wy_candidate = !tree_verify && !kparams->kda && S_v == 128u &&
                              (readonly_query ? (n_tokens >= 1u) : (n_tokens >= 2u)) &&
                              octx->src[0]->ne[0] == 128u && octx->src[1]->ne[0] == 128u;

    if (kparams->K > 1 && n_tokens > 1 && ((S_v * S_v) % (128u / sizeof(float)) == 0)) {
        const uint32_t max_snaps = MIN(kparams->K - 1, n_tokens - 1);
        const size_t root_extra  = tree_verify ? (2u * gctx.layout.state_aligned) : 0u;
        const size_t snap_stride = 3u * gctx.layout.state_aligned + root_extra +
                                   (size_t) (2u * max_snaps) * gctx.snap_slot_aligned;
        if (max_snaps > 0 && (size_t) n_hvx * snap_stride <= octx->ctx->vtcm_size) {
            gctx.dma_snap_max    = max_snaps;
            gctx.dma_snap_stride = snap_stride;
            if (wy_candidate && gctx.snap_out_is_f16 &&
                (size_t) n_hvx * (snap_stride + GDN_WY_SCRATCH_BYTES) <= octx->ctx->vtcm_size) {
                gctx.wy_enabled      = true;
                gctx.wy_scratch_off  = snap_stride;
                gctx.dma_snap_stride = snap_stride + GDN_WY_SCRATCH_BYTES;
            }
        }
    } else if (wy_candidate && kparams->K <= 1u) {
        const size_t wy_off = hex_round_up(gctx.layout.total_bytes, 128);
        if (wy_off + (size_t) n_hvx * GDN_WY_SCRATCH_BYTES <= octx->ctx->vtcm_size) {
            gctx.wy_enabled     = true;
            gctx.wy_scratch_off = wy_off;
        }
    }
    if (readonly_query && !gctx.wy_enabled) {
        return HTP_STATUS_NO_SUPPORT;
    }

    FARF(HIGH, "gated-delta-net-f32: q(%ux%ux%ux%u) k(%ux%ux%ux%u) v(%ux%ux%ux%u) state(%ux%ux%ux%u) -> (%ux%ux%ux%u) : "
         "vtcm-size %zu n_hvx %u\n",
         octx->src[0]->ne[0], octx->src[0]->ne[1], octx->src[0]->ne[2], octx->src[0]->ne[3],
         octx->src[1]->ne[0], octx->src[1]->ne[1], octx->src[1]->ne[2], octx->src[1]->ne[3],
         octx->src[2]->ne[0], octx->src[2]->ne[1], octx->src[2]->ne[2], octx->src[2]->ne[3],
         octx->src[5]->ne[0], octx->src[5]->ne[1], octx->src[5]->ne[2], octx->src[5]->ne[3],
         dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3],
         gctx.layout.total_bytes, n_hvx);

    if (n_tokens == 1 && !readonly_query) {
        work_queue_run(octx->ctx->hvx_queue, gated_delta_net_f32_tg_thread, &gctx, n_hvx);
    } else {
        work_queue_run(octx->ctx->hvx_queue, gated_delta_net_f32_pp_thread, &gctx, n_hvx);
    }

    return HTP_STATUS_OK;
}
