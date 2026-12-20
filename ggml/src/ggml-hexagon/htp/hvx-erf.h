#ifndef HVX_ERF_H
#define HVX_ERF_H

#include "hvx-base.h"
#include "hvx-inverse.h"

// Low-register-pressure exp(u) for u <= 0 (used by erf: u = -x^2 <= 0).
// Clamps u to [-87.0f, 0.0f] so 2^i * 2^f stays strictly normal, using degree-5 Chebyshev
// minimax for 2^f on [-0.5, 0.5] (< 1.8e-7 rel error, ~10 fewer HVX constants than hvx_vec_exp_f32).
static inline HVX_Vector hvx_vec_exp_neg_f32(HVX_Vector u) {
    const HVX_Vector v_min_u = hvx_vec_splat_f32(-87.0f);
    const HVX_Vector v_zero  = Q6_V_vzero();
    const HVX_Vector v_log2e = hvx_vec_splat_f32(1.4426950408889634f);
    const HVX_Vector v_one   = hvx_vec_splat_f32(1.0f);
    const HVX_Vector v_c5    = Q6_Vqf32_vadd_VsfVsf(hvx_vec_splat_f32(0.001340043f), v_zero);
    const HVX_Vector v_c4    = hvx_vec_splat_f32(0.009676037f);
    const HVX_Vector v_c3    = hvx_vec_splat_f32(0.055503272f);
    const HVX_Vector v_c2    = hvx_vec_splat_f32(0.240221074f);
    const HVX_Vector v_c1    = hvx_vec_splat_f32(0.693147207f);

    const HVX_Vector uc = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(u, v_min_u), v_zero);
    const HVX_Vector g  = Q6_Vqf32_vmpy_VsfVsf(uc, v_log2e);
#if __HVX_ARCH__ >= 79
    const HVX_Vector v_r2n = Q6_V_vsplat_R(0x4b400000); // 1.5 * 2^23 (exact IEEE round-to-nearest-even)
    const HVX_Vector rnd   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(g, v_r2n));
    const HVX_Vector iv    = Q6_Vw_vsub_VwVw(rnd, v_r2n);
#else
    // Since g <= 0, trunc(g - 0.5) rounds to nearest integer with f in [-0.5, 0.5].
    const HVX_Vector v_half = hvx_vec_splat_f32(0.5f);
    const HVX_Vector iv     = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vsf(g, v_half)));
#endif
    const HVX_Vector f = Q6_Vqf32_vsub_Vqf32Vsf(g, Q6_Vsf_equals_Vw(iv));

    HVX_Vector p = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(f, v_c5), v_c4);
    p            = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p, f), v_c3);
    p            = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p, f), v_c2);
    p            = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p, f), v_c1);
    p            = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p, f), v_one);

    const HVX_Vector e = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(p), iv, 23);
    return Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(u, v_min_u), e, v_zero);
}

// Maximum error is about 1.5e-7 for the Abramowitz-Stegun approximation.
static inline HVX_Vector hvx_vec_erf_f32(HVX_Vector x) {
    const HVX_Vector zero = hvx_vec_splat_f32(0.0f);
    const HVX_Vector ax = hvx_vec_abs_f32(x);
    HVX_Vector t = hvx_vec_inverse_f32(hvx_vec_add_f32_f32(
        hvx_vec_splat_f32(1.0f), hvx_vec_mul_f32_f32(hvx_vec_splat_f32(0.3275911f), ax)));

    HVX_Vector poly = hvx_vec_splat_f32(1.061405429f);
    poly = hvx_vec_add_f32_f32(hvx_vec_splat_f32(-1.453152027f), hvx_vec_mul_f32_f32(poly, t));
    poly = hvx_vec_add_f32_f32(hvx_vec_splat_f32(1.421413741f), hvx_vec_mul_f32_f32(poly, t));
    poly = hvx_vec_add_f32_f32(hvx_vec_splat_f32(-0.284496736f), hvx_vec_mul_f32_f32(poly, t));
    poly = hvx_vec_add_f32_f32(hvx_vec_splat_f32(0.254829592f), hvx_vec_mul_f32_f32(poly, t));

    const HVX_Vector exp_term = hvx_vec_exp_neg_f32(hvx_vec_neg_f32(hvx_vec_mul_f32_f32(ax, ax)));
    HVX_Vector result = hvx_vec_sub_f32_f32(hvx_vec_splat_f32(1.0f),
        hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(poly, t), exp_term));

    const HVX_VectorPred neg = Q6_Q_vcmp_gt_VsfVsf(zero, x);
    result = Q6_V_vmux_QVV(neg, hvx_vec_neg_f32(result), result);
    return result;
}

// GELU_ERF uses the erf definition.
static inline HVX_Vector hvx_vec_gelu_erf_f32(HVX_Vector x) {
    const HVX_Vector scale = hvx_vec_splat_f32(0.7071067811865475f);
    const HVX_Vector half  = hvx_vec_splat_f32(0.5f);
    const HVX_Vector one   = hvx_vec_splat_f32(1.0f);
    const HVX_Vector max_x = hvx_vec_splat_f32(10.0f);
    const HVX_Vector min_x = hvx_vec_splat_f32(-10.0f);
    const HVX_VectorPred neg_large = Q6_Q_vcmp_gt_VsfVsf(min_x, x);
    const HVX_VectorPred pos_large = Q6_Q_vcmp_gt_VsfVsf(x, max_x);
    HVX_Vector x_calc = Q6_V_vmux_QVV(neg_large, min_x, x);
    x_calc = Q6_V_vmux_QVV(pos_large, max_x, x_calc);
    const HVX_Vector erf = hvx_vec_erf_f32(hvx_vec_mul_f32_f32(x_calc, scale));

    HVX_Vector result = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(half, x_calc), hvx_vec_add_f32_f32(one, erf));

    result = Q6_V_vmux_QVV(neg_large, hvx_vec_splat_f32(0.0f), result);
    result = Q6_V_vmux_QVV(pos_large, x, result);
    return result;
}

static __attribute__((noinline, unused)) void hvx_gelu_erf_f32_aa(uint8_t * dst, const uint8_t * src, uint32_t n) {
    assert((unsigned long) dst % 128 == 0);
    assert((unsigned long) src % 128 == 0);

    HVX_Vector *       vdst = (HVX_Vector *) dst;
    const HVX_Vector * vsrc = (const HVX_Vector *) src;

    const uint32_t elem_size = sizeof(float);
    const uint32_t epv       = 128 / elem_size;
    const uint32_t nvec      = n / epv;
    const uint32_t nloe      = n % epv;

    uint32_t i = 0;

    _Pragma("clang loop unroll(disable)")
    for (; i < nvec; i++) {
        vdst[i] = hvx_vec_gelu_erf_f32(vsrc[i]);
    }
    if (nloe) {
        HVX_Vector v = hvx_vec_gelu_erf_f32(vsrc[i]);
        hvx_vec_store_a((void *) &vdst[i], nloe * elem_size, v);
    }
}

#endif /* HVX_ERF_H */
