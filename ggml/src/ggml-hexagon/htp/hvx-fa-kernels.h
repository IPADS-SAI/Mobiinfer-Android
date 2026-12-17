#ifndef HVX_FA_KERNELS_H
#define HVX_FA_KERNELS_H

#include <assert.h>
#include <math.h>
#include "hvx-utils.h"

// Little inner kernels for HVX

#if __HVX_ARCH__ < 79
#define HVX_OP_ADD_F32(a, b) Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a, b))
#define HVX_OP_SUB_F32(a, b) Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(a, b))
#define HVX_OP_MUL_F32(a, b) Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a, b))
#else
#define HVX_OP_ADD_F32(a, b) Q6_Vsf_vadd_VsfVsf(a, b)
#define HVX_OP_SUB_F32(a, b) Q6_Vsf_vsub_VsfVsf(a, b)
#define HVX_OP_MUL_F32(a, b) Q6_Vsf_vmpy_VsfVsf(a, b)
#endif

// This is a bit of a hack because the compiler is struggling to properly inline
// the default hvx_vec_f32_to_f16 with output into the local array.
static __attribute__((unused)) __attribute__((noinline)) void hvx_vec_f32_to_f16_a(void *ptr, HVX_Vector v0, HVX_Vector v1)
{
    *(HVX_Vector *) ptr = hvx_vec_f32_to_f16(v0, v1);
}

// Dot product of two F16 vectors, accumulating to float
static inline void hvx_dot_f16_f16_aa(float * restrict r, const void * restrict x, const void * restrict y, unsigned int n, float s) {
    const HVX_Vector * restrict vx = (const HVX_Vector * restrict) x; // fp16
    const HVX_Vector * restrict vy = (const HVX_Vector * restrict) y; // fp16

    uint32_t nvec = n / VLEN_FP16; // num full fp16 hvx vectors
    uint32_t nloe = n % VLEN_FP16; // leftover elements

    HVX_VectorPair rsum_p = Q6_W_vcombine_VV(Q6_V_vsplat_R(0), Q6_V_vsplat_R(0));

    uint32_t i = 0;

    #pragma unroll(4)
    for (i = 0; i < nvec; i++) {
        rsum_p = hvx_vec_mpyacc_f32_f16(rsum_p, vx[i], vy[i]);
    }

    if (nloe) {
        HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * 2);
        HVX_Vector y_hf = Q6_V_vand_QV(bmask, vy[i]);
        HVX_Vector x_hf = Q6_V_vand_QV(bmask, vx[i]);

        rsum_p = hvx_vec_mpyacc_f32_f16(rsum_p, x_hf, y_hf);
    }

    HVX_Vector rsum = HVX_OP_ADD_F32(Q6_V_lo_W(rsum_p), Q6_V_hi_W(rsum_p));
    rsum = HVX_OP_MUL_F32(hvx_vec_splat_f32(s), hvx_vec_reduce_sum_f32(rsum));
    hvx_vec_store_u(r, 4, rsum);
}

static inline HVX_Vector hvx_dot_f16_f16_aa_rx4(const void * restrict y,
                                                const uint8_t * restrict x,
                                                const size_t stride_x,
                                                const size_t nvec,
                                                const size_t nloe) {
    const HVX_Vector * restrict vx0 = (const HVX_Vector * restrict) x;                   // fp16
    const HVX_Vector * restrict vx1 = (const HVX_Vector * restrict) (x + stride_x);      // fp16
    const HVX_Vector * restrict vx2 = (const HVX_Vector * restrict) (x + stride_x * 2);  // fp16
    const HVX_Vector * restrict vx3 = (const HVX_Vector * restrict) (x + stride_x * 3);  // fp16
    const HVX_Vector * restrict vy  = (const HVX_Vector * restrict) y;                   // fp16

    HVX_VectorPair rsum0_p = Q6_W_vcombine_VV(Q6_V_vsplat_R(0), Q6_V_vsplat_R(0));
    HVX_VectorPair rsum1_p = Q6_W_vcombine_VV(Q6_V_vsplat_R(0), Q6_V_vsplat_R(0));
    HVX_VectorPair rsum2_p = Q6_W_vcombine_VV(Q6_V_vsplat_R(0), Q6_V_vsplat_R(0));
    HVX_VectorPair rsum3_p = Q6_W_vcombine_VV(Q6_V_vsplat_R(0), Q6_V_vsplat_R(0));

    uint32_t i = 0;

    for (i = 0; i < nvec; i++) {
        HVX_Vector y_hf  = vy[i];
        HVX_Vector x0_hf = vx0[i];
        HVX_Vector x1_hf = vx1[i];
        HVX_Vector x2_hf = vx2[i];
        HVX_Vector x3_hf = vx3[i];

        rsum0_p = hvx_vec_mpyacc_f32_f16(rsum0_p, x0_hf, y_hf);
        rsum1_p = hvx_vec_mpyacc_f32_f16(rsum1_p, x1_hf, y_hf);
        rsum2_p = hvx_vec_mpyacc_f32_f16(rsum2_p, x2_hf, y_hf);
        rsum3_p = hvx_vec_mpyacc_f32_f16(rsum3_p, x3_hf, y_hf);
    }

    if (nloe) {
        // Load x (fp16) and zero-out unused elements
        HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * 2);
        HVX_Vector     y_hf  = Q6_V_vand_QV(bmask, vy[i]);
        HVX_Vector     x0_hf = Q6_V_vand_QV(bmask, vx0[i]);
        HVX_Vector     x1_hf = Q6_V_vand_QV(bmask, vx1[i]);
        HVX_Vector     x2_hf = Q6_V_vand_QV(bmask, vx2[i]);
        HVX_Vector     x3_hf = Q6_V_vand_QV(bmask, vx3[i]);

        rsum0_p = hvx_vec_mpyacc_f32_f16(rsum0_p, x0_hf, y_hf);
        rsum1_p = hvx_vec_mpyacc_f32_f16(rsum1_p, x1_hf, y_hf);
        rsum2_p = hvx_vec_mpyacc_f32_f16(rsum2_p, x2_hf, y_hf);
        rsum3_p = hvx_vec_mpyacc_f32_f16(rsum3_p, x3_hf, y_hf);
    }

    HVX_Vector rsum0 = HVX_OP_ADD_F32(Q6_V_lo_W(rsum0_p), Q6_V_hi_W(rsum0_p));
    HVX_Vector rsum1 = HVX_OP_ADD_F32(Q6_V_lo_W(rsum1_p), Q6_V_hi_W(rsum1_p));
    HVX_Vector rsum2 = HVX_OP_ADD_F32(Q6_V_lo_W(rsum2_p), Q6_V_hi_W(rsum2_p));
    HVX_Vector rsum3 = HVX_OP_ADD_F32(Q6_V_lo_W(rsum3_p), Q6_V_hi_W(rsum3_p));

    HVX_Vector_x4 rsum0123 = { .v = { rsum0, rsum1, rsum2, rsum3 } };
    return hvx_vec_reduce_sum_f32x4(rsum0123);
}

// Reduce 4 Vqf32 dot-product vectors into 1 IEEE Vsf vector holding [k0,k1,k2,k3] repeated 8x.
// Normalizes Vqf32 -> IEEE Vsf before any vshuff/vror permute (100% XQF32-safe on v79/v81/v85,
// zero loop-carried Vqf32, zero HVX spills).
static inline HVX_Vector hvx_fa_reduce4_to_sf(HVX_Vector r0, HVX_Vector r1, HVX_Vector r2, HVX_Vector r3) {
    HVX_Vector_x4 rsum0123 = { .v = {
        Q6_Vsf_equals_Vqf32(r0),
        Q6_Vsf_equals_Vqf32(r1),
        Q6_Vsf_equals_Vqf32(r2),
        Q6_Vsf_equals_Vqf32(r3),
    }};
    return hvx_vec_reduce_sum_f32x4(rsum0123);
}

// Compute 4 F16 dot products of length n against y, returning 1 IEEE Vsf vector with [k0,k1,k2,k3] repeated 8x.
static inline HVX_Vector hvx_dot_f16_f16_aa_rx4_sf(const void * restrict y,
                                                   const uint8_t * restrict x,
                                                   const size_t stride_x,
                                                   const size_t nvec,
                                                   const size_t nloe) {
    const HVX_Vector * restrict vx0 = (const HVX_Vector * restrict) x;
    const HVX_Vector * restrict vx1 = (const HVX_Vector * restrict) (x + stride_x);
    const HVX_Vector * restrict vx2 = (const HVX_Vector * restrict) (x + stride_x * 2);
    const HVX_Vector * restrict vx3 = (const HVX_Vector * restrict) (x + stride_x * 3);
    const HVX_Vector * restrict vy  = (const HVX_Vector * restrict) y;

    HVX_Vector r0_lo, r0_hi, r1_lo, r1_hi, r2_lo, r2_hi, r3_lo, r3_hi;
    uint32_t i = 0;

    if (nvec > 0) {
        HVX_Vector y0 = vy[0];
        HVX_VectorPair m0 = Q6_Wqf32_vmpy_VhfVhf(vx0[0], y0);
        HVX_VectorPair m1 = Q6_Wqf32_vmpy_VhfVhf(vx1[0], y0);
        HVX_VectorPair m2 = Q6_Wqf32_vmpy_VhfVhf(vx2[0], y0);
        HVX_VectorPair m3 = Q6_Wqf32_vmpy_VhfVhf(vx3[0], y0);
        r0_lo = Q6_V_lo_W(m0); r0_hi = Q6_V_hi_W(m0);
        r1_lo = Q6_V_lo_W(m1); r1_hi = Q6_V_hi_W(m1);
        r2_lo = Q6_V_lo_W(m2); r2_hi = Q6_V_hi_W(m2);
        r3_lo = Q6_V_lo_W(m3); r3_hi = Q6_V_hi_W(m3);
        for (i = 1; i < nvec; ++i) {
            HVX_Vector yi = vy[i];
            m0 = Q6_Wqf32_vmpy_VhfVhf(vx0[i], yi);
            m1 = Q6_Wqf32_vmpy_VhfVhf(vx1[i], yi);
            m2 = Q6_Wqf32_vmpy_VhfVhf(vx2[i], yi);
            m3 = Q6_Wqf32_vmpy_VhfVhf(vx3[i], yi);
            r0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(r0_lo, Q6_V_lo_W(m0));
            r0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(r0_hi, Q6_V_hi_W(m0));
            r1_lo = Q6_Vqf32_vadd_Vqf32Vqf32(r1_lo, Q6_V_lo_W(m1));
            r1_hi = Q6_Vqf32_vadd_Vqf32Vqf32(r1_hi, Q6_V_hi_W(m1));
            r2_lo = Q6_Vqf32_vadd_Vqf32Vqf32(r2_lo, Q6_V_lo_W(m2));
            r2_hi = Q6_Vqf32_vadd_Vqf32Vqf32(r2_hi, Q6_V_hi_W(m2));
            r3_lo = Q6_Vqf32_vadd_Vqf32Vqf32(r3_lo, Q6_V_lo_W(m3));
            r3_hi = Q6_Vqf32_vadd_Vqf32Vqf32(r3_hi, Q6_V_hi_W(m3));
        }
    } else {
        HVX_Vector vz = Q6_V_vzero();
        r0_lo = r0_hi = r1_lo = r1_hi = r2_lo = r2_hi = r3_lo = r3_hi = vz;
    }

    if (nloe) {
        HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * 2);
        HVX_Vector y_hf = Q6_V_vand_QV(bmask, vy[i]);
        HVX_VectorPair m0 = Q6_Wqf32_vmpy_VhfVhf(Q6_V_vand_QV(bmask, vx0[i]), y_hf);
        HVX_VectorPair m1 = Q6_Wqf32_vmpy_VhfVhf(Q6_V_vand_QV(bmask, vx1[i]), y_hf);
        HVX_VectorPair m2 = Q6_Wqf32_vmpy_VhfVhf(Q6_V_vand_QV(bmask, vx2[i]), y_hf);
        HVX_VectorPair m3 = Q6_Wqf32_vmpy_VhfVhf(Q6_V_vand_QV(bmask, vx3[i]), y_hf);
        r0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(r0_lo, Q6_V_lo_W(m0));
        r0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(r0_hi, Q6_V_hi_W(m0));
        r1_lo = Q6_Vqf32_vadd_Vqf32Vqf32(r1_lo, Q6_V_lo_W(m1));
        r1_hi = Q6_Vqf32_vadd_Vqf32Vqf32(r1_hi, Q6_V_hi_W(m1));
        r2_lo = Q6_Vqf32_vadd_Vqf32Vqf32(r2_lo, Q6_V_lo_W(m2));
        r2_hi = Q6_Vqf32_vadd_Vqf32Vqf32(r2_hi, Q6_V_hi_W(m2));
        r3_lo = Q6_Vqf32_vadd_Vqf32Vqf32(r3_lo, Q6_V_lo_W(m3));
        r3_hi = Q6_Vqf32_vadd_Vqf32Vqf32(r3_hi, Q6_V_hi_W(m3));
    }

    return hvx_fa_reduce4_to_sf(
        Q6_Vqf32_vadd_Vqf32Vqf32(r0_lo, r0_hi),
        Q6_Vqf32_vadd_Vqf32Vqf32(r1_lo, r1_hi),
        Q6_Vqf32_vadd_Vqf32Vqf32(r2_lo, r2_hi),
        Q6_Vqf32_vadd_Vqf32Vqf32(r3_lo, r3_hi));
}

// 32-key F16 dot product: hoists Q into HVX registers once for DK=64/128/256, keeps inner DK
// accumulation + 5-stage horizontal reduction in Vqf32 with a single Vqf32->Vsf per 4-key group,
// and carries only IEEE Vsf across the 8-iteration key loop (0 HVX spills, 0 loop-carried Vqf32).
static inline HVX_Vector hvx_dot_f16_f16_aa_rx32(const void * restrict y,
                                                 const uint8_t * restrict x,
                                                 const size_t stride_x,
                                                 const size_t n,
                                                 float        s) {
    const size_t stride_x_4 = stride_x * 4;
    HVX_Vector   sums       = Q6_V_vzero();

    if (n == 256) {
        const HVX_Vector * restrict vy = (const HVX_Vector * restrict) y;
        const HVX_Vector qy0 = vy[0];
        const HVX_Vector qy1 = vy[1];
        const HVX_Vector qy2 = vy[2];
        const HVX_Vector qy3 = vy[3];
        #pragma clang loop unroll(disable)
        for (uint32_t j = 0; j < VLEN_FP32; j += 4) {
            const HVX_Vector * restrict vx0 = (const HVX_Vector * restrict) x;
            const HVX_Vector * restrict vx1 = (const HVX_Vector * restrict) (x + stride_x);
            const HVX_Vector * restrict vx2 = (const HVX_Vector * restrict) (x + stride_x * 2);
            const HVX_Vector * restrict vx3 = (const HVX_Vector * restrict) (x + stride_x * 3);

            HVX_VectorPair m0 = Q6_Wqf32_vmpy_VhfVhf(vx0[0], qy0);
            HVX_VectorPair m1 = Q6_Wqf32_vmpy_VhfVhf(vx1[0], qy0);
            HVX_VectorPair m2 = Q6_Wqf32_vmpy_VhfVhf(vx2[0], qy0);
            HVX_VectorPair m3 = Q6_Wqf32_vmpy_VhfVhf(vx3[0], qy0);
            HVX_Vector r0_lo = Q6_V_lo_W(m0), r0_hi = Q6_V_hi_W(m0);
            HVX_Vector r1_lo = Q6_V_lo_W(m1), r1_hi = Q6_V_hi_W(m1);
            HVX_Vector r2_lo = Q6_V_lo_W(m2), r2_hi = Q6_V_hi_W(m2);
            HVX_Vector r3_lo = Q6_V_lo_W(m3), r3_hi = Q6_V_hi_W(m3);

            m0 = Q6_Wqf32_vmpy_VhfVhf(vx0[1], qy1);
            m1 = Q6_Wqf32_vmpy_VhfVhf(vx1[1], qy1);
            m2 = Q6_Wqf32_vmpy_VhfVhf(vx2[1], qy1);
            m3 = Q6_Wqf32_vmpy_VhfVhf(vx3[1], qy1);
            r0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(r0_lo, Q6_V_lo_W(m0));
            r0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(r0_hi, Q6_V_hi_W(m0));
            r1_lo = Q6_Vqf32_vadd_Vqf32Vqf32(r1_lo, Q6_V_lo_W(m1));
            r1_hi = Q6_Vqf32_vadd_Vqf32Vqf32(r1_hi, Q6_V_hi_W(m1));
            r2_lo = Q6_Vqf32_vadd_Vqf32Vqf32(r2_lo, Q6_V_lo_W(m2));
            r2_hi = Q6_Vqf32_vadd_Vqf32Vqf32(r2_hi, Q6_V_hi_W(m2));
            r3_lo = Q6_Vqf32_vadd_Vqf32Vqf32(r3_lo, Q6_V_lo_W(m3));
            r3_hi = Q6_Vqf32_vadd_Vqf32Vqf32(r3_hi, Q6_V_hi_W(m3));

            m0 = Q6_Wqf32_vmpy_VhfVhf(vx0[2], qy2);
            m1 = Q6_Wqf32_vmpy_VhfVhf(vx1[2], qy2);
            m2 = Q6_Wqf32_vmpy_VhfVhf(vx2[2], qy2);
            m3 = Q6_Wqf32_vmpy_VhfVhf(vx3[2], qy2);
            r0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(r0_lo, Q6_V_lo_W(m0));
            r0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(r0_hi, Q6_V_hi_W(m0));
            r1_lo = Q6_Vqf32_vadd_Vqf32Vqf32(r1_lo, Q6_V_lo_W(m1));
            r1_hi = Q6_Vqf32_vadd_Vqf32Vqf32(r1_hi, Q6_V_hi_W(m1));
            r2_lo = Q6_Vqf32_vadd_Vqf32Vqf32(r2_lo, Q6_V_lo_W(m2));
            r2_hi = Q6_Vqf32_vadd_Vqf32Vqf32(r2_hi, Q6_V_hi_W(m2));
            r3_lo = Q6_Vqf32_vadd_Vqf32Vqf32(r3_lo, Q6_V_lo_W(m3));
            r3_hi = Q6_Vqf32_vadd_Vqf32Vqf32(r3_hi, Q6_V_hi_W(m3));

            m0 = Q6_Wqf32_vmpy_VhfVhf(vx0[3], qy3);
            m1 = Q6_Wqf32_vmpy_VhfVhf(vx1[3], qy3);
            m2 = Q6_Wqf32_vmpy_VhfVhf(vx2[3], qy3);
            m3 = Q6_Wqf32_vmpy_VhfVhf(vx3[3], qy3);
            r0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(r0_lo, Q6_V_lo_W(m0));
            r0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(r0_hi, Q6_V_hi_W(m0));
            r1_lo = Q6_Vqf32_vadd_Vqf32Vqf32(r1_lo, Q6_V_lo_W(m1));
            r1_hi = Q6_Vqf32_vadd_Vqf32Vqf32(r1_hi, Q6_V_hi_W(m1));
            r2_lo = Q6_Vqf32_vadd_Vqf32Vqf32(r2_lo, Q6_V_lo_W(m2));
            r2_hi = Q6_Vqf32_vadd_Vqf32Vqf32(r2_hi, Q6_V_hi_W(m2));
            r3_lo = Q6_Vqf32_vadd_Vqf32Vqf32(r3_lo, Q6_V_lo_W(m3));
            r3_hi = Q6_Vqf32_vadd_Vqf32Vqf32(r3_hi, Q6_V_hi_W(m3));

            HVX_Vector sums_x4 = hvx_fa_reduce4_to_sf(
                Q6_Vqf32_vadd_Vqf32Vqf32(r0_lo, r0_hi),
                Q6_Vqf32_vadd_Vqf32Vqf32(r1_lo, r1_hi),
                Q6_Vqf32_vadd_Vqf32Vqf32(r2_lo, r2_hi),
                Q6_Vqf32_vadd_Vqf32Vqf32(r3_lo, r3_hi));
            sums = Q6_V_vmux_QVV(Q6_Q_vsetq_R(j * SIZEOF_FP32), sums, sums_x4);
            x += stride_x_4;
        }
    } else if (n == 128) {
        const HVX_Vector * restrict vy = (const HVX_Vector * restrict) y;
        const HVX_Vector qy0 = vy[0];
        const HVX_Vector qy1 = vy[1];
        #pragma clang loop unroll(disable)
        for (uint32_t j = 0; j < VLEN_FP32; j += 4) {
            const HVX_Vector * restrict vx0 = (const HVX_Vector * restrict) x;
            const HVX_Vector * restrict vx1 = (const HVX_Vector * restrict) (x + stride_x);
            const HVX_Vector * restrict vx2 = (const HVX_Vector * restrict) (x + stride_x * 2);
            const HVX_Vector * restrict vx3 = (const HVX_Vector * restrict) (x + stride_x * 3);

            HVX_VectorPair m0 = Q6_Wqf32_vmpy_VhfVhf(vx0[0], qy0);
            HVX_VectorPair m1 = Q6_Wqf32_vmpy_VhfVhf(vx1[0], qy0);
            HVX_VectorPair m2 = Q6_Wqf32_vmpy_VhfVhf(vx2[0], qy0);
            HVX_VectorPair m3 = Q6_Wqf32_vmpy_VhfVhf(vx3[0], qy0);
            HVX_Vector r0_lo = Q6_V_lo_W(m0), r0_hi = Q6_V_hi_W(m0);
            HVX_Vector r1_lo = Q6_V_lo_W(m1), r1_hi = Q6_V_hi_W(m1);
            HVX_Vector r2_lo = Q6_V_lo_W(m2), r2_hi = Q6_V_hi_W(m2);
            HVX_Vector r3_lo = Q6_V_lo_W(m3), r3_hi = Q6_V_hi_W(m3);

            m0 = Q6_Wqf32_vmpy_VhfVhf(vx0[1], qy1);
            m1 = Q6_Wqf32_vmpy_VhfVhf(vx1[1], qy1);
            m2 = Q6_Wqf32_vmpy_VhfVhf(vx2[1], qy1);
            m3 = Q6_Wqf32_vmpy_VhfVhf(vx3[1], qy1);
            r0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(r0_lo, Q6_V_lo_W(m0));
            r0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(r0_hi, Q6_V_hi_W(m0));
            r1_lo = Q6_Vqf32_vadd_Vqf32Vqf32(r1_lo, Q6_V_lo_W(m1));
            r1_hi = Q6_Vqf32_vadd_Vqf32Vqf32(r1_hi, Q6_V_hi_W(m1));
            r2_lo = Q6_Vqf32_vadd_Vqf32Vqf32(r2_lo, Q6_V_lo_W(m2));
            r2_hi = Q6_Vqf32_vadd_Vqf32Vqf32(r2_hi, Q6_V_hi_W(m2));
            r3_lo = Q6_Vqf32_vadd_Vqf32Vqf32(r3_lo, Q6_V_lo_W(m3));
            r3_hi = Q6_Vqf32_vadd_Vqf32Vqf32(r3_hi, Q6_V_hi_W(m3));

            HVX_Vector sums_x4 = hvx_fa_reduce4_to_sf(
                Q6_Vqf32_vadd_Vqf32Vqf32(r0_lo, r0_hi),
                Q6_Vqf32_vadd_Vqf32Vqf32(r1_lo, r1_hi),
                Q6_Vqf32_vadd_Vqf32Vqf32(r2_lo, r2_hi),
                Q6_Vqf32_vadd_Vqf32Vqf32(r3_lo, r3_hi));
            sums = Q6_V_vmux_QVV(Q6_Q_vsetq_R(j * SIZEOF_FP32), sums, sums_x4);
            x += stride_x_4;
        }
    } else if (n == 64) {
        const HVX_Vector qy0 = *(const HVX_Vector * restrict) y;
        #pragma clang loop unroll(disable)
        for (uint32_t j = 0; j < VLEN_FP32; j += 4) {
            HVX_VectorPair m0 = Q6_Wqf32_vmpy_VhfVhf(*(const HVX_Vector * restrict) x, qy0);
            HVX_VectorPair m1 = Q6_Wqf32_vmpy_VhfVhf(*(const HVX_Vector * restrict) (x + stride_x), qy0);
            HVX_VectorPair m2 = Q6_Wqf32_vmpy_VhfVhf(*(const HVX_Vector * restrict) (x + stride_x * 2), qy0);
            HVX_VectorPair m3 = Q6_Wqf32_vmpy_VhfVhf(*(const HVX_Vector * restrict) (x + stride_x * 3), qy0);
            HVX_Vector sums_x4 = hvx_fa_reduce4_to_sf(
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(m0), Q6_V_hi_W(m0)),
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(m1), Q6_V_hi_W(m1)),
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(m2), Q6_V_hi_W(m2)),
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(m3), Q6_V_hi_W(m3)));
            sums = Q6_V_vmux_QVV(Q6_Q_vsetq_R(j * SIZEOF_FP32), sums, sums_x4);
            x += stride_x_4;
        }
    } else {
        const size_t nvec = n / VLEN_FP16;
        const size_t nloe = n % VLEN_FP16;
        #pragma clang loop unroll(disable)
        for (uint32_t j = 0; j < VLEN_FP32; j += 4) {
            HVX_Vector sums_x4 = hvx_dot_f16_f16_aa_rx4_sf(y, x, stride_x, nvec, nloe);
            sums = Q6_V_vmux_QVV(Q6_Q_vsetq_R(j * SIZEOF_FP32), sums, sums_x4);
            x += stride_x_4;
        }
    }

    return HVX_OP_MUL_F32(hvx_vec_splat_f32(s), sums);
}

// MAD: y (F32) += x (F16) * s (F16)
static inline void hvx_mad_f32_f16_aa(float * restrict y, const void * restrict x, const __fp16 * restrict s, uint32_t n) {
    const HVX_Vector * restrict vx0 = (const HVX_Vector *) x;

    HVX_VectorPair * restrict vy_p = (HVX_VectorPair *) y;
    HVX_Vector * restrict vy = (HVX_Vector *) y;

    uint32_t nvec = n / VLEN_FP16; // num full fp16 hvx vectors
    uint32_t nloe = n % VLEN_FP16; // leftover elements

    HVX_Vector S0 = hvx_vec_splat_f16(*s);

    uint32_t i = 0;

    #pragma unroll(2)
    for (i = 0; i < nvec; ++i) {
        vy_p[i] = hvx_vec_mpyacc_f32_f16(vy_p[i], Q6_Vh_vshuff_Vh(vx0[i]), S0);
    }

    if (nloe) {
        HVX_VectorPair xy_p = vy_p[i];
        xy_p = hvx_vec_mpyacc_f32_f16(xy_p, Q6_Vh_vshuff_Vh(vx0[i]), S0);

        HVX_Vector xy = Q6_V_lo_W(xy_p);
        i = 2 * i;  // index for vy

        if (nloe >= VLEN_FP32) {
            vy[i] = xy;
            nloe -= VLEN_FP32; ++i; xy = Q6_V_hi_W(xy_p);
        }

        if (nloe) {
            hvx_vec_store_a(&vy[i], nloe * 4, xy);
        }
    }
}

// MAD: y (F32) += x0 (F16) * s0 (F16) + x1 (F16) * s1 (F16)
static inline void hvx_mad_f32_f16_aa_rx2(float * restrict y, const void * restrict x0, const void * restrict x1,
                                          const __fp16 * restrict s0, const __fp16 * restrict s1, uint32_t n) {
    const HVX_Vector * restrict vx0 = (const HVX_Vector *) x0;
    const HVX_Vector * restrict vx1 = (const HVX_Vector *) x1;

    HVX_VectorPair * restrict vy_p  = (HVX_VectorPair *) y;
    HVX_Vector * restrict vy        = (HVX_Vector *) y;

    uint32_t nvec = n / VLEN_FP16;  // num full fp16 hvx vectors
    uint32_t nloe = n % VLEN_FP16;  // leftover elements

    HVX_Vector S0 = hvx_vec_splat_f16(*s0);
    HVX_Vector S1 = hvx_vec_splat_f16(*s1);

    uint32_t i = 0;

    #pragma unroll(2)
    for (i = 0; i < nvec; ++i) {
        vy_p[i] = hvx_vec_mpyacc_f32_f16(vy_p[i], Q6_Vh_vshuff_Vh(vx0[i]), S0);
        vy_p[i] = hvx_vec_mpyacc_f32_f16(vy_p[i], Q6_Vh_vshuff_Vh(vx1[i]), S1);
    }

    if (nloe) {
        HVX_VectorPair xy_p = vy_p[i];
        xy_p = hvx_vec_mpyacc_f32_f16(xy_p, Q6_Vh_vshuff_Vh(vx0[i]), S0);
        xy_p = hvx_vec_mpyacc_f32_f16(xy_p, Q6_Vh_vshuff_Vh(vx1[i]), S1);

        HVX_Vector xy = Q6_V_lo_W(xy_p);
        i = 2 * i;  // index for vy

        if (nloe >= VLEN_FP32) {
            vy[i] = xy;
            nloe -= VLEN_FP32; ++i; xy = Q6_V_hi_W(xy_p);
        }

        if (nloe) {
            hvx_vec_store_a(&vy[i], nloe * 4, xy);
        }
    }
}
static inline void hvx_mad_f32_f16_aa_vec(float * restrict y, const void * restrict x, HVX_Vector S0, uint32_t n) {
    const HVX_Vector * restrict vx0 = (const HVX_Vector *) x;

    HVX_VectorPair * restrict vy_p = (HVX_VectorPair *) y;
    HVX_Vector * restrict vy = (HVX_Vector *) y;

    uint32_t nvec = n / VLEN_FP16; // num full fp16 hvx vectors
    uint32_t nloe = n % VLEN_FP16; // leftover elements

    uint32_t i = 0;

    #pragma unroll(2)
    for (i = 0; i < nvec; ++i) {
        vy_p[i] = hvx_vec_mpyacc_f32_f16(vy_p[i], Q6_Vh_vshuff_Vh(vx0[i]), S0);
    }

    if (nloe) {
        HVX_VectorPair xy_p = vy_p[i];
        xy_p = hvx_vec_mpyacc_f32_f16(xy_p, Q6_Vh_vshuff_Vh(vx0[i]), S0);

        HVX_Vector xy = Q6_V_lo_W(xy_p);
        i = 2 * i;  // index for vy

        if (nloe >= VLEN_FP32) {
            vy[i] = xy;
            nloe -= VLEN_FP32; ++i; xy = Q6_V_hi_W(xy_p);
        }

        if (nloe) {
            hvx_vec_store_a(&vy[i], nloe * 4, xy);
        }
    }
}

static inline void hvx_mad_f32_f16_aa_rx2_vec(float * restrict y, const void * restrict x0, const void * restrict x1,
                                          HVX_Vector S0, HVX_Vector S1, uint32_t n) {
    const HVX_Vector * restrict vx0 = (const HVX_Vector *) x0;
    const HVX_Vector * restrict vx1 = (const HVX_Vector *) x1;

    HVX_VectorPair * restrict vy_p  = (HVX_VectorPair *) y;
    HVX_Vector * restrict vy        = (HVX_Vector *) y;

    uint32_t nvec = n / VLEN_FP16;  // num full fp16 hvx vectors
    uint32_t nloe = n % VLEN_FP16;  // leftover elements

    uint32_t i = 0;

    #pragma unroll(2)
    for (i = 0; i < nvec; ++i) {
        vy_p[i] = hvx_vec_mpyacc_f32_f16(vy_p[i], Q6_Vh_vshuff_Vh(vx0[i]), S0);
        vy_p[i] = hvx_vec_mpyacc_f32_f16(vy_p[i], Q6_Vh_vshuff_Vh(vx1[i]), S1);
    }

    if (nloe) {
        HVX_VectorPair xy_p = vy_p[i];
        xy_p = hvx_vec_mpyacc_f32_f16(xy_p, Q6_Vh_vshuff_Vh(vx0[i]), S0);
        xy_p = hvx_vec_mpyacc_f32_f16(xy_p, Q6_Vh_vshuff_Vh(vx1[i]), S1);

        HVX_Vector xy = Q6_V_lo_W(xy_p);
        i = 2 * i;  // index for vy

        if (nloe >= VLEN_FP32) {
            vy[i] = xy;
            nloe -= VLEN_FP32; ++i; xy = Q6_V_hi_W(xy_p);
        }

        if (nloe) {
            hvx_vec_store_a(&vy[i], nloe * 4, xy);
        }
    }
}

static inline void hvx_scale_vec_f32_aa(uint8_t * restrict dst, const uint8_t * restrict src, const uint32_t n, HVX_Vector vs) {
    assert((size_t) dst % 128 == 0);
    assert((size_t) src % 128 == 0);

    const HVX_Vector * restrict vsrc = (const HVX_Vector * restrict) src;
    HVX_Vector * restrict vdst       = (HVX_Vector * restrict) dst;

    const uint32_t nvec = n / VLEN_FP32;
    const uint32_t nloe = n % VLEN_FP32;

    uint32_t i = 0;
    #pragma unroll(4)
    for (; i < nvec; ++i) {
        vdst[i] = HVX_OP_MUL_F32(vsrc[i], vs);
    }
    if (nloe) {
        hvx_vec_store_a(&vdst[i], nloe * sizeof(float), HVX_OP_MUL_F32(vsrc[i], vs));
    }
}

static inline void hvx_scale_vec_f32_inplace(uint8_t * restrict dst, const uint32_t n, HVX_Vector vs) {
    assert(((size_t) dst & 127u) == 0);
    HVX_Vector * restrict vdst = (HVX_Vector * restrict) dst;
    const uint32_t nvec = n / VLEN_FP32;
    const uint32_t nloe = n % VLEN_FP32;
    uint32_t i = 0;
    #pragma unroll(4)
    for (; i < nvec; ++i) {
        vdst[i] = HVX_OP_MUL_F32(vdst[i], vs);
    }
    if (nloe) {
        hvx_vec_store_a(&vdst[i], nloe * sizeof(float), HVX_OP_MUL_F32(vdst[i], vs));
    }
}

static inline HVX_VectorPair fa_hvx_qf32_mpyacc(HVX_VectorPair acc, HVX_Vector vx, HVX_Vector s) {
    HVX_VectorPair m = Q6_Wqf32_vmpy_VhfVhf(vx, s);
    return Q6_W_vcombine_VV(
        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(acc), Q6_V_hi_W(m)),
        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(acc), Q6_V_lo_W(m)));
}

#endif /* HVX_FA_KERNELS_H */
