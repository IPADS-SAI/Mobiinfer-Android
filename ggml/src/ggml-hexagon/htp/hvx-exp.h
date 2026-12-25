#ifndef HVX_EXP_H
#define HVX_EXP_H

#include <stdbool.h>
#include <stdint.h>
#include <math.h>

#include "hvx-base.h"
#include "hvx-floor.h"

#define EXP_COEFF_5 (0x39506967)  // 0.000198757 = 1/(7!)
#define EXP_COEFF_4 (0x3AB743CE)  // 0.0013982   = 1/(6!)
#define EXP_COEFF_3 (0x3C088908)  // 0.00833345  = 1/(5!)
#define EXP_COEFF_2 (0x3D2AA9C1)  // 0.0416658   = 1/(4!)
#define EXP_COEFF_1 (0x3E2AAAAA)  // 0.16666667  = 1/(3!)
#define EXP_COEFF_0 (0x3F000000)  // 0.5         = 1/(2!)
#define EXP_LOGN2   (0x3F317218)  // ln(2)   = 0.6931471805
#define EXP_LOG2E   (0x3FB8AA3B)  // log2(e) = 1/ln(2) = 1.4426950408
#define EXP_LOG2E_F 1.44269504f
#define EXP_ONE     (0x3f800000)  // 1.0
#define EXP_RANGE_R (0x42B17217)  // 88.72283173f: largest IEEE FP32 with exp(x) <= FLT_MAX (avoids sNaN at iv=128)
#define EXP_RANGE_L (0xC2AE0000)  // -87.0 (strictly normal 2^i * 2^f floor; <= -87 flushes to 0.0f)

// Core HVX FP32 exp(x) = 2^iv * exp(r) on clamped [-87.0, +88.722832] using exact Cody-Waite
// range reduction and degree-5 Chebyshev minimax with c1 = c0 = 1.0f reused:
//   max rel err < 5e-7 across [-87.0, +88.722832], bit-exact 1.0f at x=0.
static inline HVX_Vector hvx_vec_exp_f32_clamped(HVX_Vector in_vec) {
    const HVX_Vector v_min_x      = Q6_V_vsplat_R(EXP_RANGE_L);
    const HVX_Vector v_max_x      = Q6_V_vsplat_R(EXP_RANGE_R);
    const HVX_Vector v_log2e      = Q6_V_vsplat_R(EXP_LOG2E);
    const HVX_Vector v_neg_ln2_hi = Q6_V_vsplat_R((int32_t) 0xBF317200u); // -0.693145752f (exact 10-bit mantissa)
    const HVX_Vector v_neg_ln2_lo = Q6_V_vsplat_R((int32_t) 0xB5BFBE8Eu); // -1.428606765e-6f
    const HVX_Vector v_one        = Q6_V_vsplat_R(EXP_ONE);
    const HVX_Vector v_c5         = hvx_vec_splat_f32(0.008346174844f);
    const HVX_Vector v_c4         = hvx_vec_splat_f32(0.04185451567f);
    const HVX_Vector v_c3         = hvx_vec_splat_f32(0.1666672528f);
    const HVX_Vector v_c2         = hvx_vec_splat_f32(0.4999952912f);

    const HVX_Vector xc = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(in_vec, v_min_x), v_max_x);
    const HVX_Vector g  = Q6_Vqf32_vmpy_VsfVsf(xc, v_log2e);
#if __HVX_ARCH__ >= 79
    const HVX_Vector v_r2n = Q6_V_vsplat_R(0x4b400000); // 1.5 * 2^23 (exact IEEE round-to-nearest-even)
    const HVX_Vector rnd   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(g, v_r2n));
    const HVX_Vector iv    = Q6_Vw_vsub_VwVw(rnd, v_r2n);
#else
    const HVX_Vector v_half      = hvx_vec_splat_f32(0.5f);
    const HVX_Vector v_sign_mask = Q6_V_vsplat_R((int32_t) 0x80000000u);
    const HVX_Vector g_sf        = Q6_Vsf_equals_Vqf32(g);
    const HVX_Vector s_half      = Q6_V_vor_VV(v_half, Q6_V_vand_VV(g_sf, v_sign_mask));
    const HVX_Vector iv          = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(g_sf, s_half)));
#endif
    const HVX_Vector ivf  = Q6_Vsf_equals_Vw(iv);
    const HVX_Vector r_hi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(ivf, v_neg_ln2_hi), xc));
    const HVX_Vector r    = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(ivf, v_neg_ln2_lo), r_hi);
    const HVX_Vector r_sf = Q6_Vsf_equals_Vqf32(r);

    HVX_Vector p = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(r_sf, v_c5), v_c4);
    p            = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p, r), v_c3);
    p            = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p, r), v_c2);
    p            = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p, r), v_one);
    p            = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p, r), v_one);

    return Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(p), iv, IEEE_VSF_MANTLEN);
}

static inline HVX_Vector hvx_vec_exp_f32(HVX_Vector in_vec) {
    const HVX_Vector v_min_x = Q6_V_vsplat_R(EXP_RANGE_L);
    const HVX_Vector e       = hvx_vec_exp_f32_clamped(in_vec);
    return Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(in_vec, v_min_x), e, Q6_V_vzero());
}

// Collapse overflow (+inf) and underflow (0.0f) guards into a single live predicate (q_oob)
// + replacement vector (v_oob) so 3-stage software-pipelined loops need <= 3 predicates (0 spills).
static inline HVX_Vector hvx_vec_exp_f32_guard(HVX_Vector in_vec, HVX_Vector max_exp, HVX_Vector inf) {
    const HVX_Vector     v_min_x = Q6_V_vsplat_R(EXP_RANGE_L);
    const HVX_VectorPred q_hi    = Q6_Q_vcmp_gt_VsfVsf(in_vec, max_exp);
    const HVX_VectorPred q_lo    = Q6_Q_not_Q(Q6_Q_vcmp_gt_VsfVsf(in_vec, v_min_x));
    const HVX_VectorPred q_oob   = Q6_Q_or_QQ(q_hi, q_lo);
    const HVX_Vector     v_oob   = Q6_V_vmux_QVV(q_hi, inf, Q6_V_vzero());

    const HVX_Vector out = hvx_vec_exp_f32_clamped(in_vec);

    return Q6_V_vmux_QVV(q_oob, v_oob, out);
}

static __attribute__((noinline, unused)) HVX_Vector hvx_exp_f32_tail_vec(HVX_Vector x, bool negate) {
    if (negate) {
        x = hvx_vec_neg_f32(x);
    }
    return hvx_vec_exp_f32_guard(x, Q6_V_vsplat_R(EXP_RANGE_R), Q6_V_vsplat_R(0x7F800000));
}

static __attribute__((noinline, unused)) void hvx_exp_f32_aligned(
        uint8_t * restrict dst, const uint8_t * restrict src, int num_elems, bool negate) {
    const int nvec = num_elems / VLEN_FP32;
    const int nloe = num_elems % VLEN_FP32;
    const HVX_Vector * restrict vsrc = (const HVX_Vector *) src;
    HVX_Vector * restrict vdst       = (HVX_Vector *) dst;

    if (nvec > 0) {
        const HVX_Vector max_exp   = Q6_V_vsplat_R(EXP_RANGE_R);
        const HVX_Vector inf       = Q6_V_vsplat_R(0x7F800000);
        const HVX_Vector sign_mask = negate ? Q6_V_vsplat_R((int32_t) 0x80000000u) : Q6_V_vzero();
        _Pragma("clang loop unroll(disable)")
        for (int i = 0; i < nvec; ++i) {
            const HVX_Vector x = Q6_V_vxor_VV(vsrc[i], sign_mask);
            vdst[i] = hvx_vec_exp_f32_guard(x, max_exp, inf);
        }
    }
    if (nloe > 0) {
        hvx_vec_store_a((void *) &vdst[nvec], nloe * SIZEOF_FP32, hvx_exp_f32_tail_vec(vsrc[nvec], negate));
    }
}

static __attribute__((noinline, unused)) void hvx_exp_f32_unaligned(
        uint8_t * restrict dst, const uint8_t * restrict src, int num_elems, bool negate) {
    const int nvec = num_elems / VLEN_FP32;
    const int nloe = num_elems % VLEN_FP32;
    const HVX_UVector * restrict vsrc = (const HVX_UVector *) src;
    HVX_UVector * restrict vdst       = (HVX_UVector *) dst;

    if (nvec > 0) {
        const HVX_Vector max_exp   = Q6_V_vsplat_R(EXP_RANGE_R);
        const HVX_Vector inf       = Q6_V_vsplat_R(0x7F800000);
        const HVX_Vector sign_mask = negate ? Q6_V_vsplat_R((int32_t) 0x80000000u) : Q6_V_vzero();
        _Pragma("clang loop unroll(disable)")
        for (int i = 0; i < nvec; ++i) {
            const HVX_Vector x = Q6_V_vxor_VV(vsrc[i], sign_mask);
            vdst[i] = hvx_vec_exp_f32_guard(x, max_exp, inf);
        }
    }
    if (nloe > 0) {
        hvx_vec_store_u((void *) &vdst[nvec], nloe * SIZEOF_FP32, hvx_exp_f32_tail_vec(vsrc[nvec], negate));
    }
}

static inline void hvx_exp_f32(uint8_t * restrict dst, const uint8_t * restrict src, const int num_elems, bool negate) {
    if (hex_is_aligned((void *) src, VLEN) && hex_is_aligned((void *) dst, VLEN)) {
        hvx_exp_f32_aligned(dst, src, num_elems, negate);
    } else {
        hvx_exp_f32_unaligned(dst, src, num_elems, negate);
    }
}

// Cubic exp2 after rounding x to the nearest integer. The exponent adjustment
// approximates subnormal outputs and returns zero for x <= -24.
static inline HVX_Vector hvx_exp2_f16_cubic(HVX_Vector x_v, HVX_Vector rounded) {
    const HVX_Vector zero_v = Q6_V_vzero();
    HVX_Vector k_v          = Q6_Vh_equals_Vhf(rounded);  // truncate to int16
    HVX_Vector f_v          = Q6_Vhf_equals_Vh(k_v);           // back to fp16
    // Normalize frac to IEEE fp16 (Q6_Vqf16_vsub_VhfVhf leaves small diffs unnormalized at exp(f_v),
    // which loses up to 5 mantissa bits on v73 and 2-3 bits on v79+ when |x| >= 4).
    HVX_Vector x_hf         = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(x_v, f_v));

    // Degree-3 minimax for 2^frac on [-0.5, +0.5] using IEEE fp16 constants (zero raw qf16 splats):
    //   c3 = 0x2b27 (~0.055878), c2 = 0x33c1 (~0.242310), c1 = 0x398c (~0.693359), c0 = 0x3c00 (1.0)
    HVX_Vector y = Q6_Vqf16_vmpy_VhfVhf(x_hf, Q6_Vh_vsplat_R(0x2b27));    // c3*x
    y            = Q6_Vqf16_vadd_Vqf16Vhf(y, Q6_Vh_vsplat_R(0x33c1));     // + c2
    y            = Q6_Vqf16_vmpy_Vqf16Vhf(y, x_hf);
    y            = Q6_Vqf16_vadd_Vqf16Vhf(y, Q6_Vh_vsplat_R(0x398c));     // + c1
    y            = Q6_Vqf16_vmpy_Vqf16Vhf(y, x_hf);
    y            = Q6_Vqf16_vadd_Vqf16Vhf(y, Q6_Vh_vsplat_R(0x3c00));     // + 1.0

    y = Q6_Vhf_equals_Vqf16(y);
    y = Q6_Vh_vaslacc_VhVhR(y, k_v, 10);
    return Q6_Vh_vmax_VhVh(y, zero_v);
}

// Clamp x >= -24.0h and flush +Inf/+NaN (0x7c00..0x7fff, signed int16 > 0x7bff) to -24.0h.
// V6_vmax_hf(-24, x) preserves +Inf/+NaN, which saturates Q6_Vh_equals_Vhf to k_v = +32767
// (0x7fff) so y + (k_v << 10) wraps to positive 0x7800/0x7bff (+32768/+65504) and escapes
// the signed int16 vmax(y, 0) underflow clamp in hvx_exp2_f16_cubic.
static inline HVX_Vector hvx_exp2_f16_clamp_min(HVX_Vector x_v) {
    const HVX_Vector v_min = Q6_Vh_vsplat_R(0xce00);
    x_v = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(x_v, Q6_Vh_vsplat_R(0x7bff)), v_min, x_v);
    return Q6_Vhf_vmax_VhfVhf(v_min, x_v);
}

// 16-segment piecewise-linear correction table for hvx_vec_exp2_f16_le0{,_x2}:
// Each entry packs L[i] = (slope_q7[i] << 7) | base[i] (int16) in even halfwords
// 0, 2, ..., 30 for Q6_Wh_vlut16_VbVhR_nomatch(idx, lut, 0).
// For q = trunc(x * 1024), seg = (q >> 6) & 0xf, rem = q & 0x3f:
//   corr = (L[seg] & 0x7f) + vmpy_s1_rnd_sat(L[seg], rem)
//   exp2_bits = (q + 0x3c00) - corr >= 0
// Achieves 0.0877% max rel error across all 19,972 finite FP16 inputs in [-14, 0],
// exact 1.0h at 0.0h and 0.0h for all x <= -15.0h / non-finite patterns;
// hvx_vec_exp2_f16_le0_x2 uses 1 vlut16 + 2 vmpy per vector pair (1 vmpy per
// vector, vs 6 vmpy per pair / 3 per vector for degree-3 cubic).
static const int16_t hvx_exp2_f16_le0_lut16[64] __attribute__((aligned(128))) = {
    (int16_t) 0x2680, 0, (int16_t) 0x2113, 0, (int16_t) 0x1ba4, 0, (int16_t) 0x19b2, 0,
    (int16_t) 0x123f, 0, (int16_t) 0x0e49, 0, (int16_t) 0x0bd0, 0, (int16_t) 0x0456, 0,
    (int16_t) 0xff58, 0, (int16_t) 0xfb58, 0, (int16_t) 0xf5d5, 0, (int16_t) 0xef4f, 0,
    (int16_t) 0xe946, 0, (int16_t) 0xe1ba, 0, (int16_t) 0xd92b, 0, (int16_t) 0xd118, 0,
};

// Paired nonpositive FP16 exp2(x0), exp2(x1) sharing 1 Q6_Wh_vlut16_VbVhR_nomatch.
// Bit-identical to calling hvx_vec_exp2_f16_le0 independently on x0 and x1.
static inline HVX_VectorPair hvx_vec_exp2_f16_le0_x2(HVX_Vector x0, HVX_Vector x1) {
    const HVX_Vector v_sign = Q6_Vh_vsplat_R(0x8000);
    const HVX_Vector v_min  = Q6_Vh_vsplat_R(0xcb80);  // fp16 -15.0
    const HVX_Vector v_2800 = Q6_Vh_vsplat_R(0x2800);  // fp16 exponent +10 (exact *1024)
    const HVX_Vector v_3c00 = Q6_Vh_vsplat_R(0x3c00);  // fp16 1.0
    const HVX_Vector v_003f = Q6_Vh_vsplat_R(0x003f);
    const HVX_Vector v_007f = Q6_Vh_vsplat_R(0x007f);
    const HVX_Vector v_lut  = *(const HVX_Vector *) hvx_exp2_f16_le0_lut16;

    x0 = Q6_Vuh_vmin_VuhVuh(Q6_V_vor_VV(x0, v_sign), v_min);
    x1 = Q6_Vuh_vmin_VuhVuh(Q6_V_vor_VV(x1, v_sign), v_min);

    HVX_Vector     q0    = Q6_Vh_equals_Vhf(Q6_Vh_vadd_VhVh(x0, v_2800));
    HVX_Vector     q1    = Q6_Vh_equals_Vhf(Q6_Vh_vadd_VhVh(x1, v_2800));
    HVX_Vector     idx01 = Q6_Vb_vshuffe_VbVb(Q6_Vh_vasr_VhR(q1, 6), Q6_Vh_vasr_VhR(q0, 6));
    HVX_VectorPair lut01 = Q6_Wh_vlut16_VbVhR_nomatch(idx01, v_lut, 0);
    HVX_Vector     l0    = Q6_V_lo_W(lut01);
    HVX_Vector     l1    = Q6_V_hi_W(lut01);

    HVX_Vector c0 = Q6_Vh_vadd_VhVh(Q6_V_vand_VV(l0, v_007f), Q6_Vh_vmpy_VhVh_s1_rnd_sat(l0, Q6_V_vand_VV(q0, v_003f)));
    HVX_Vector c1 = Q6_Vh_vadd_VhVh(Q6_V_vand_VV(l1, v_007f), Q6_Vh_vmpy_VhVh_s1_rnd_sat(l1, Q6_V_vand_VV(q1, v_003f)));

    HVX_Vector p0 = Q6_Vh_vsub_VhVh(Q6_Vh_vadd_VhVh(q0, v_3c00), c0);
    HVX_Vector p1 = Q6_Vh_vsub_VhVh(Q6_Vh_vadd_VhVh(q1, v_3c00), c1);
    return Q6_W_vcombine_VV(p1, p0);
}

// S - rowmax and previous_max - current_max are both nonpositive.
// Single-vector wrapper sharing the exact same vlut16 formula as hvx_vec_exp2_f16_le0_x2.
static inline HVX_Vector hvx_vec_exp2_f16_le0(HVX_Vector x_v) {
    const HVX_Vector v_sign = Q6_Vh_vsplat_R(0x8000);
    const HVX_Vector v_min  = Q6_Vh_vsplat_R(0xcb80);  // fp16 -15.0
    const HVX_Vector v_2800 = Q6_Vh_vsplat_R(0x2800);  // fp16 exponent +10 (exact *1024)
    const HVX_Vector v_3c00 = Q6_Vh_vsplat_R(0x3c00);  // fp16 1.0
    const HVX_Vector v_003f = Q6_Vh_vsplat_R(0x003f);
    const HVX_Vector v_007f = Q6_Vh_vsplat_R(0x007f);
    const HVX_Vector v_lut  = *(const HVX_Vector *) hvx_exp2_f16_le0_lut16;

    x_v = Q6_Vuh_vmin_VuhVuh(Q6_V_vor_VV(x_v, v_sign), v_min);
    HVX_Vector q   = Q6_Vh_equals_Vhf(Q6_Vh_vadd_VhVh(x_v, v_2800));
    HVX_Vector s   = Q6_Vh_vasr_VhR(q, 6);
    HVX_Vector l   = Q6_V_lo_W(Q6_Wh_vlut16_VbVhR_nomatch(Q6_Vb_vshuffe_VbVb(s, s), v_lut, 0));
    HVX_Vector c   = Q6_Vh_vadd_VhVh(Q6_V_vand_VV(l, v_007f), Q6_Vh_vmpy_VhVh_s1_rnd_sat(l, Q6_V_vand_VV(q, v_003f)));
    return Q6_Vh_vsub_VhVh(Q6_Vh_vadd_VhVh(q, v_3c00), c);
}

static inline HVX_Vector hvx_vec_exp2_f16(HVX_Vector x_v) {
#if __HVX_ARCH__ < 79
    // Older HVX loses precision when the unreduced qf16 fraction is reused
    // in Horner products (e.g. 1.03% error at -8.21875). Normalize it first.
    x_v = hvx_exp2_f16_clamp_min(x_v);
    HVX_Vector signed_half = Q6_V_vor_VV(Q6_Vh_vsplat_R(0x3800), Q6_V_vand_VV(x_v, Q6_Vh_vsplat_R(0x8000)));
    return hvx_exp2_f16_cubic(x_v, Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(x_v, signed_half)));
#else
    const HVX_Vector zero_v    = Q6_V_vzero();
    const HVX_Vector half_hf_v = Q6_Vh_vsplat_R(0x3800);  // fp16 0.5

    // Clamp input to prevent integer underflow in FP16-to-INT16 conversion
    const HVX_Vector v_clamp_min = hvx_vec_splat_f16(-24.0f);
    x_v = Q6_Vhf_vmax_VhfVhf(v_clamp_min, x_v);

    // k = round_toward_neg_inf(x);  f = (float)k;  frac = x - f
    HVX_Vector x_minus_half = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(x_v, half_hf_v));
    HVX_Vector k_v          = Q6_Vh_equals_Vhf(x_minus_half);  // truncate to int16
    HVX_Vector f_v          = Q6_Vhf_equals_Vh(k_v);           // back to fp16

    HVX_Vector x_qf16 = Q6_Vqf16_vsub_VhfVhf(x_v, f_v);        // fractional part in qf16

    // Horner: y = ((((E5*x + E4)*x + E3)*x + E2)*x + E1)*x + E0
    // Use IEEE fp16 E5 (0x0909 = 1.53661e-4 ~= ln(2)^6 / 720) with Vqf16*Vhf instead of
    // Q6_Vqf16_vmpy_Vqf16Vqf16(Q6_Vh_vsplat_R(0x5082), x_qf16). Under -enable-xqf-gen on
    // v79/v81/v85, hexagon-clang 21 rewrites vmpy(vsplat(0x5082).qf16, x.qf16) into
    // V6_vmpy_qf16_mix_hf(x.qf16, 0x5082.hf), misinterpreting raw qf16 bits 0x5082 as
    // IEEE fp16 +36.0625 (causing up to 0.1445 error in hvx_sigmoid_f16_aa / swiglu_f16).
    HVX_Vector y = Q6_Vqf16_vmpy_Vqf16Vhf(x_qf16, Q6_Vh_vsplat_R(0x0909));   // E5*x
    y            = Q6_Vqf16_vadd_Vqf16Vhf(y, Q6_Vh_vsplat_R(0x157d));        // + E4
    y            = Q6_Vqf16_vmpy_Vqf16Vqf16(y, x_qf16);
    y            = Q6_Vqf16_vadd_Vqf16Vhf(y, Q6_Vh_vsplat_R(0x20ed));        // + E3
    y            = Q6_Vqf16_vmpy_Vqf16Vqf16(y, x_qf16);
    y            = Q6_Vqf16_vadd_Vqf16Vhf(y, Q6_Vh_vsplat_R(0x2b1b));        // + E2
    y            = Q6_Vqf16_vmpy_Vqf16Vqf16(y, x_qf16);
    y            = Q6_Vqf16_vadd_Vqf16Vhf(y, Q6_Vh_vsplat_R(0x33b0));        // + E1
    y            = Q6_Vqf16_vmpy_Vqf16Vqf16(y, x_qf16);
    y            = Q6_Vqf16_vadd_Vqf16Vhf(y, Q6_Vh_vsplat_R(0x398c));        // + E0
    y            = Q6_Vqf16_vmpy_Vqf16Vqf16(y, x_qf16);                      // y = y * x
    y            = Q6_Vqf16_vadd_Vqf16Vhf(y, Q6_Vh_vsplat_R(0x3c00));        // + 1.0

    // Combine polynomial (mantissa) with integer part (exponent): result = y * 2^k
    y                          = Q6_Vhf_equals_Vqf16(y);
    HVX_Vector y_exp           = Q6_Vuh_vlsr_VuhR(Q6_Vh_vasl_VhR(y, 1), 11);
    y_exp                      = Q6_Vh_vadd_VhVh(k_v, y_exp);
    HVX_VectorPred q_underflow = Q6_Q_vcmp_gt_VhVh(zero_v, y_exp);
    y                          = Q6_Vh_vaslacc_VhVhR(y, k_v, 10);
    return Q6_V_vmux_QVV(q_underflow, zero_v, y);
#endif
}

#endif /* HVX_EXP_H */
