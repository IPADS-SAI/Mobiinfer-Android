#ifndef HVX_SIGMOID_H
#define HVX_SIGMOID_H

#include "hvx-base.h"
#include "hvx-inverse.h"
#include "hvx-exp.h"

#define FAST_SIGMOID_LOG2F (0x3fb8aa3b)  // 1.442695022
#define FAST_SIGMOID_C1    (0x3d009076)  // 0.03138777
#define FAST_SIGMOID_C2    (0x3e8d74bd)  // 0.276281267
#define FAST_SIGMOID_C3    (0x3f000000)  // 0.5

static inline HVX_Vector hvx_vec_fast_sigmoid_f32(HVX_Vector v) {
    v = Q6_Vqf32_vmpy_VsfVsf(v, Q6_V_vsplat_R(FAST_SIGMOID_LOG2F));
    v = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(v), Q6_V_vsplat_R(FAST_SIGMOID_C3));

    HVX_Vector in_int = hvx_vec_truncate_f32(Q6_Vsf_equals_Vqf32(v));
    HVX_Vector x      = Q6_Vqf32_vsub_Vqf32Vsf(v, Q6_Vsf_equals_Vw(in_int));
    HVX_Vector xx     = Q6_Vqf32_vmpy_Vqf32Vqf32(x, x);

    HVX_Vector v1 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(xx), Q6_V_vsplat_R(FAST_SIGMOID_C2));
    v1            = Q6_Vqf32_vadd_Vqf32Vsf(v1, Q6_V_vsplat_R(FAST_SIGMOID_LOG2F));

    HVX_Vector v2 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(x), Q6_V_vsplat_R(FAST_SIGMOID_C1));
    v2            = Q6_Vqf32_vmpy_Vqf32Vqf32(v2, xx);
    v2            = Q6_Vqf32_vadd_Vqf32Vqf32(v2, x);

    HVX_Vector v3          = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(v2, v1));
    v3                     = Q6_Vw_vaslacc_VwVwR(v3, in_int, 24);

    HVX_Vector v4 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(v2, v1));
    HVX_Vector v5 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(v3, v4));

    HVX_Vector res = hvx_vec_inverse_f32(v5);
    res            = Q6_Vqf32_vmpy_VsfVsf(v3, res);

    return Q6_Vsf_equals_Vqf32(res);
}

static inline HVX_Vector hvx_vec_fast_sigmoid_f32_guard(HVX_Vector v,
                                                         HVX_Vector one,
                                                         HVX_Vector max_exp,
                                                         HVX_Vector min_exp) {
#if __HVX_ARCH__ >= 79
    (void) one;
    (void) max_exp;
    (void) min_exp;
    const HVX_Vector max_x    = hvx_vec_splat_f32(18.0f);
    const HVX_Vector min_x    = hvx_vec_splat_f32(-85.0f);
    const HVX_Vector v_mlog2e = hvx_vec_splat_f32(-1.4426950408889634f);
    const HVX_Vector v_r2n    = Q6_V_vsplat_R(0x4b400000);
    const HVX_Vector v_one    = hvx_vec_splat_f32(1.0f);
    const HVX_Vector v_zero   = Q6_V_vzero();
    const HVX_Vector v_c4     = Q6_Vqf32_vadd_VsfVsf(hvx_vec_splat_f32(0.009666368f), v_zero);
    const HVX_Vector v_c3     = hvx_vec_splat_f32(0.055921976f);
    const HVX_Vector v_c2     = hvx_vec_splat_f32(0.240223497f);
    const HVX_Vector v_c1     = hvx_vec_splat_f32(0.693121016f);
    const HVX_Vector v_magic  = Q6_V_vsplat_R(0x7EEEEBB3);
    const HVX_Vector v_two_qf = Q6_Vqf32_vadd_VsfVsf(hvx_vec_splat_f32(2.0f), v_zero);

    const HVX_Vector g   = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(v, min_x), max_x), v_mlog2e);
    const HVX_Vector rnd = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(g, v_r2n));
    const HVX_Vector iv  = Q6_Vw_vsub_VwVw(rnd, v_r2n);
    const HVX_Vector f   = Q6_Vqf32_vsub_Vqf32Vsf(g, Q6_Vsf_equals_Vw(iv));

    HVX_Vector p = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(f, v_c4), v_c3);
    p            = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p, f), v_c2);
    p            = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p, f), v_c1);
    p            = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p, f), v_one);

    const HVX_Vector e    = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(p), iv, 23);
    const HVX_Vector d_qf = Q6_Vqf32_vadd_VsfVsf(e, v_one);
    HVX_Vector r          = Q6_Vqf32_vadd_VsfVsf(Q6_Vw_vsub_VwVw(v_magic, Q6_Vsf_equals_Vqf32(d_qf)), v_zero);
    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        r = Q6_Vqf32_vmpy_Vqf32Vqf32(r, Q6_Vqf32_vsub_Vqf32Vqf32(v_two_qf, Q6_Vqf32_vmpy_Vqf32Vqf32(r, d_qf)));
    }
    return Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(v, min_x), Q6_Vsf_equals_Vqf32(r), v_zero);
#else
    const HVX_VectorPred pred_max = Q6_Q_vcmp_gt_VsfVsf(max_exp, v);
    const HVX_VectorPred pred_min = Q6_Q_vcmp_gt_VsfVsf(v, min_exp);

    HVX_Vector out = hvx_vec_fast_sigmoid_f32(v);
    out            = Q6_V_vmux_QVV(pred_max, out, one);
    return Q6_V_vmux_QVV(pred_min, out, Q6_V_vzero());
#endif
}

static inline HVX_Vector hvx_vec_fast_sigmoid_f32_2it(HVX_Vector v) {
    v = Q6_Vqf32_vmpy_VsfVsf(v, Q6_V_vsplat_R(FAST_SIGMOID_LOG2F));
    v = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(v), Q6_V_vsplat_R(FAST_SIGMOID_C3));

    HVX_Vector in_int = hvx_vec_truncate_f32(Q6_Vsf_equals_Vqf32(v));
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
    HVX_Vector two_sf = hvx_vec_splat_f32(2.0f);
    HVX_Vector i_sf   = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7EEEEBB3), v5);
    HVX_Vector r_qf   = Q6_Vqf32_vmpy_VsfVsf(
        i_sf, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(two_sf, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(i_sf, v5)))));
    r_qf = Q6_Vqf32_vmpy_Vqf32Vqf32(
        r_qf, Q6_Vqf32_vsub_VsfVsf(two_sf, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(r_qf), v5))));
    HVX_Vector res = Q6_Vsf_equals_Vqf32(r_qf);

    res = Q6_Vqf32_vmpy_VsfVsf(v3, res);

    return Q6_Vsf_equals_Vqf32(res);
}

static inline HVX_Vector hvx_vec_fast_sigmoid_f32_guard_2it(HVX_Vector v,
                                                            HVX_Vector one,
                                                            HVX_Vector max_exp,
                                                            HVX_Vector min_exp) {
#if __HVX_ARCH__ >= 79
    return hvx_vec_fast_sigmoid_f32_guard(v, one, max_exp, min_exp);
#else
    const HVX_VectorPred pred_max = Q6_Q_vcmp_gt_VsfVsf(max_exp, v);
    const HVX_VectorPred pred_min = Q6_Q_vcmp_gt_VsfVsf(v, min_exp);

    HVX_Vector out = hvx_vec_fast_sigmoid_f32_2it(v);
    out            = Q6_V_vmux_QVV(pred_max, out, one);
    return Q6_V_vmux_QVV(pred_min, out, Q6_V_vzero());
#endif
}

static inline HVX_Vector hvx_vec_tanh_f32(HVX_Vector x) {
    // tanh(x) = 2 * sigmoid(2x) - 1
    HVX_Vector two = hvx_vec_splat_f32(2.0f);
    HVX_Vector one = hvx_vec_splat_f32(1.0f);
    HVX_Vector x2  = Q6_Vqf32_vmpy_VsfVsf(x, two);

    HVX_Vector max_exp = hvx_vec_splat_f32(87.f);
    HVX_Vector min_exp = hvx_vec_splat_f32(-87.f);

    HVX_Vector sig2x = hvx_vec_fast_sigmoid_f32_guard(Q6_Vsf_equals_Vqf32(x2), one, max_exp, min_exp);

    HVX_Vector res = Q6_Vqf32_vmpy_VsfVsf(sig2x, two);
    res = Q6_Vqf32_vsub_Vqf32Vsf(res, one);
    return Q6_Vsf_equals_Vqf32(res);
}

static inline HVX_Vector hvx_vec_silu_f32(HVX_Vector x) {
    HVX_Vector one     = hvx_vec_splat_f32(1.0f);
    HVX_Vector max_exp = hvx_vec_splat_f32(87.f);
    HVX_Vector min_exp = hvx_vec_splat_f32(-87.f);
    HVX_Vector sig     = hvx_vec_fast_sigmoid_f32_guard(x, one, max_exp, min_exp);
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x, sig));
}

// 4-way ILP interleaved fast sigmoid: s_k = 1 / (1 + exp(-x_k)) (<1.2e-6 error vs fp64).
// On HVX v79+ (XQF32), uses 1 / (1 + 2^(-x * log2(e))) with exact IEEE round-to-nearest-even
// (1.5 * 2^23) so |f| <= 0.5, degree-4 Chebyshev minimax on [-0.5, 0.5] (c0 = 1.0f), and
// 3-step pure-qf32 Newton-Raphson (<9.1e-7 error, 0 HVX stack spills).
// On pre-v79 (v73/v75), uses 4-way Pade exp(x/2)/(exp(x/2)+exp(-x/2)) with Vsf NR renormalization.
static inline void hvx_vec_sigmoid_f32x4(
        HVX_Vector x0, HVX_Vector x1, HVX_Vector x2, HVX_Vector x3,
        HVX_Vector * s0, HVX_Vector * s1, HVX_Vector * s2, HVX_Vector * s3) {
#if __HVX_ARCH__ >= 79
    const HVX_Vector max_x    = hvx_vec_splat_f32(18.0f);
    const HVX_Vector min_x    = hvx_vec_splat_f32(-85.0f);
    const HVX_Vector v_mlog2e = hvx_vec_splat_f32(-1.4426950408889634f);
    const HVX_Vector v_r2n    = Q6_V_vsplat_R(0x4b400000); // 12582912.0f = 1.5 * 2^23
    const HVX_Vector v_one    = hvx_vec_splat_f32(1.0f);
    const HVX_Vector v_zero   = Q6_V_vzero();
    const HVX_Vector v_c4     = Q6_Vqf32_vadd_VsfVsf(hvx_vec_splat_f32(0.009666368f), v_zero);
    const HVX_Vector v_c3     = hvx_vec_splat_f32(0.055921976f);
    const HVX_Vector v_c2     = hvx_vec_splat_f32(0.240223497f);
    const HVX_Vector v_c1     = hvx_vec_splat_f32(0.693121016f);
    const HVX_Vector v_magic  = Q6_V_vsplat_R(0x7EEEEBB3);
    const HVX_Vector v_two_qf = Q6_Vqf32_vadd_VsfVsf(hvx_vec_splat_f32(2.0f), v_zero);

    const HVX_Vector g0 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(x0, min_x), max_x), v_mlog2e);
    const HVX_Vector g1 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(x1, min_x), max_x), v_mlog2e);
    const HVX_Vector g2 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(x2, min_x), max_x), v_mlog2e);
    const HVX_Vector g3 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(x3, min_x), max_x), v_mlog2e);

    const HVX_Vector rnd0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(g0, v_r2n));
    const HVX_Vector rnd1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(g1, v_r2n));
    const HVX_Vector rnd2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(g2, v_r2n));
    const HVX_Vector rnd3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(g3, v_r2n));

    const HVX_Vector i0 = Q6_Vw_vsub_VwVw(rnd0, v_r2n);
    const HVX_Vector i1 = Q6_Vw_vsub_VwVw(rnd1, v_r2n);
    const HVX_Vector i2 = Q6_Vw_vsub_VwVw(rnd2, v_r2n);
    const HVX_Vector i3 = Q6_Vw_vsub_VwVw(rnd3, v_r2n);

    const HVX_Vector f0 = Q6_Vqf32_vsub_Vqf32Vsf(g0, Q6_Vsf_equals_Vw(i0));
    const HVX_Vector f1 = Q6_Vqf32_vsub_Vqf32Vsf(g1, Q6_Vsf_equals_Vw(i1));
    const HVX_Vector f2 = Q6_Vqf32_vsub_Vqf32Vsf(g2, Q6_Vsf_equals_Vw(i2));
    const HVX_Vector f3 = Q6_Vqf32_vsub_Vqf32Vsf(g3, Q6_Vsf_equals_Vw(i3));

    HVX_Vector p0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(f0, v_c4), v_c3);
    HVX_Vector p1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(f1, v_c4), v_c3);
    HVX_Vector p2 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(f2, v_c4), v_c3);
    HVX_Vector p3 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(f3, v_c4), v_c3);

    p0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p0, f0), v_c2);
    p1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p1, f1), v_c2);
    p2 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p2, f2), v_c2);
    p3 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p3, f3), v_c2);

    p0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p0, f0), v_c1);
    p1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p1, f1), v_c1);
    p2 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p2, f2), v_c1);
    p3 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p3, f3), v_c1);

    p0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p0, f0), v_one);
    p1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p1, f1), v_one);
    p2 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p2, f2), v_one);
    p3 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p3, f3), v_one);

    const HVX_Vector e0 = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(p0), i0, 23);
    const HVX_Vector e1 = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(p1), i1, 23);
    const HVX_Vector e2 = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(p2), i2, 23);
    const HVX_Vector e3 = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(p3), i3, 23);

    const HVX_Vector d0_qf = Q6_Vqf32_vadd_VsfVsf(e0, v_one);
    const HVX_Vector d1_qf = Q6_Vqf32_vadd_VsfVsf(e1, v_one);
    const HVX_Vector d2_qf = Q6_Vqf32_vadd_VsfVsf(e2, v_one);
    const HVX_Vector d3_qf = Q6_Vqf32_vadd_VsfVsf(e3, v_one);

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

    *s0 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x0, min_x), Q6_Vsf_equals_Vqf32(r0), v_zero);
    *s1 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x1, min_x), Q6_Vsf_equals_Vqf32(r1), v_zero);
    *s2 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x2, min_x), Q6_Vsf_equals_Vqf32(r2), v_zero);
    *s3 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x3, min_x), Q6_Vsf_equals_Vqf32(r3), v_zero);
#else
    const HVX_Vector max_exp  = hvx_vec_splat_f32(85.0f);
    const HVX_Vector min_exp  = hvx_vec_splat_f32(-85.0f);
    const HVX_Vector v_hl2    = hvx_vec_splat_f32(0.5f * 1.442695022f);
    const HVX_Vector v_zero   = Q6_V_vzero();
    const HVX_Vector v_c2_qf  = Q6_Vqf32_vadd_VsfVsf(Q6_V_vsplat_R(FAST_SIGMOID_C2), v_zero);
    const HVX_Vector v_l2     = Q6_V_vsplat_R(FAST_SIGMOID_LOG2F);
    const HVX_Vector v_c1_qf  = Q6_Vqf32_vadd_VsfVsf(Q6_V_vsplat_R(FAST_SIGMOID_C1), v_zero);
    const HVX_Vector v_magic  = Q6_V_vsplat_R(0x7EEEEBB3);
    const HVX_Vector v_two_qf = Q6_Vqf32_vadd_VsfVsf(hvx_vec_splat_f32(2.0f), v_zero);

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

    *s0 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x0, min_exp), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(p0_sf, r0)), v_zero);
    *s1 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x1, min_exp), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(p1_sf, r1)), v_zero);
    *s2 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x2, min_exp), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(p2_sf, r2)), v_zero);
    *s3 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x3, min_exp), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(p3_sf, r3)), v_zero);
#endif
}

static inline void hvx_vec_tanh_f32x4(
        HVX_Vector x0, HVX_Vector x1, HVX_Vector x2, HVX_Vector x3,
        HVX_Vector * o0, HVX_Vector * o1, HVX_Vector * o2, HVX_Vector * o3) {
    const HVX_Vector v_two = hvx_vec_splat_f32(2.0f);
    const HVX_Vector v_one = hvx_vec_splat_f32(1.0f);
    HVX_Vector s0, s1, s2, s3;
    hvx_vec_sigmoid_f32x4(
        Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x0, v_two)),
        Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x1, v_two)),
        Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x2, v_two)),
        Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x3, v_two)),
        &s0, &s1, &s2, &s3);
    *o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(s0, v_two), v_one));
    *o1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(s1, v_two), v_one));
    *o2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(s2, v_two), v_one));
    *o3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(s3, v_two), v_one));
}

// GELU tanh approximation: 0.5 * x * (1 + tanh(u)) == x * sigmoid(2 * u),
// where 2 * u = 2 * sqrt(2/pi) * x * (1 + 0.044715 * x^2).
static inline HVX_Vector hvx_vec_gelu_f32(HVX_Vector x) {
    const HVX_Vector v_zero  = Q6_V_vzero();
    const HVX_Vector v_min_x = hvx_vec_splat_f32(-10.0f);
    const HVX_Vector v_max_x = hvx_vec_splat_f32(6.0f);
    const HVX_Vector xc      = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(x, v_min_x), v_max_x);
    const HVX_Vector v_c1    = hvx_vec_splat_f32(1.5957691216057308f);
    const HVX_Vector v_c3_qf = Q6_Vqf32_vadd_VsfVsf(hvx_vec_splat_f32(0.07135481627260025f), v_zero);
    const HVX_Vector x2      = Q6_Vqf32_vmpy_VsfVsf(xc, xc);
    const HVX_Vector t       = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(x2, v_c3_qf), v_c1));
    const HVX_Vector inner2  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(t, xc));
    const HVX_Vector one     = hvx_vec_splat_f32(1.0f);
    const HVX_Vector max_exp = hvx_vec_splat_f32(87.0f);
    const HVX_Vector min_exp = hvx_vec_splat_f32(-87.0f);
    const HVX_Vector sig     = hvx_vec_fast_sigmoid_f32_guard(inner2, one, max_exp, min_exp);
    const HVX_Vector prod    = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x, sig));
    return Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x, v_min_x), prod, v_zero);
}

// 4-way ILP GELU sigmoid factor: s_k = sigmoid(2 * sqrt(2/pi) * x_k * (1 + 0.044715 * x_k^2)).
// On HVX v79+, folds -log2(e) directly into the cubic coefficients after clamping x to [-10, +6]
// (g in [-36.1, +126.0], strictly normal 2^g, 0 overflow even for |x| -> FLT_MAX) so we eliminate
// intermediate Vsf normalizations and the second range clamp/multiply inside sigmoid_f32x4.
static inline void hvx_vec_gelu_sig_f32x4(
        HVX_Vector x0, HVX_Vector x1, HVX_Vector x2, HVX_Vector x3,
        HVX_Vector * s0, HVX_Vector * s1, HVX_Vector * s2, HVX_Vector * s3) {
#if __HVX_ARCH__ >= 79
    const HVX_Vector min_x    = hvx_vec_splat_f32(-10.0f);
    const HVX_Vector max_x    = hvx_vec_splat_f32(6.0f);
    const HVX_Vector v_zero   = Q6_V_vzero();
    // -log2(e) * 2 * sqrt(2/pi) and -log2(e) * 2 * sqrt(2/pi) * 0.044715
    const HVX_Vector v_c1     = hvx_vec_splat_f32(-2.302208328640713f);
    const HVX_Vector v_c3_qf  = Q6_Vqf32_vadd_VsfVsf(hvx_vec_splat_f32(-0.1029432454151705f), v_zero);
    const HVX_Vector v_r2n    = Q6_V_vsplat_R(0x4b400000); // 1.5 * 2^23
    const HVX_Vector v_one    = hvx_vec_splat_f32(1.0f);
    const HVX_Vector v_c4     = Q6_Vqf32_vadd_VsfVsf(hvx_vec_splat_f32(0.009666368f), v_zero);
    const HVX_Vector v_c3     = hvx_vec_splat_f32(0.055921976f);
    const HVX_Vector v_c2     = hvx_vec_splat_f32(0.240223497f);
    const HVX_Vector v_e1     = hvx_vec_splat_f32(0.693121016f);
    const HVX_Vector v_magic  = Q6_V_vsplat_R(0x7EEEEBB3);
    const HVX_Vector v_two_qf = Q6_Vqf32_vadd_VsfVsf(hvx_vec_splat_f32(2.0f), v_zero);

    const HVX_Vector xc0 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(x0, min_x), max_x);
    const HVX_Vector xc1 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(x1, min_x), max_x);
    const HVX_Vector xc2 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(x2, min_x), max_x);
    const HVX_Vector xc3 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(x3, min_x), max_x);

    const HVX_Vector t0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(xc0, xc0), v_c3_qf), v_c1));
    const HVX_Vector t1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(xc1, xc1), v_c3_qf), v_c1));
    const HVX_Vector t2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(xc2, xc2), v_c3_qf), v_c1));
    const HVX_Vector t3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(xc3, xc3), v_c3_qf), v_c1));

    const HVX_Vector g0 = Q6_Vqf32_vmpy_VsfVsf(t0, xc0);
    const HVX_Vector g1 = Q6_Vqf32_vmpy_VsfVsf(t1, xc1);
    const HVX_Vector g2 = Q6_Vqf32_vmpy_VsfVsf(t2, xc2);
    const HVX_Vector g3 = Q6_Vqf32_vmpy_VsfVsf(t3, xc3);

    const HVX_Vector rnd0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(g0, v_r2n));
    const HVX_Vector rnd1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(g1, v_r2n));
    const HVX_Vector rnd2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(g2, v_r2n));
    const HVX_Vector rnd3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(g3, v_r2n));

    const HVX_Vector i0 = Q6_Vw_vsub_VwVw(rnd0, v_r2n);
    const HVX_Vector i1 = Q6_Vw_vsub_VwVw(rnd1, v_r2n);
    const HVX_Vector i2 = Q6_Vw_vsub_VwVw(rnd2, v_r2n);
    const HVX_Vector i3 = Q6_Vw_vsub_VwVw(rnd3, v_r2n);

    const HVX_Vector f0 = Q6_Vqf32_vsub_Vqf32Vsf(g0, Q6_Vsf_equals_Vw(i0));
    const HVX_Vector f1 = Q6_Vqf32_vsub_Vqf32Vsf(g1, Q6_Vsf_equals_Vw(i1));
    const HVX_Vector f2 = Q6_Vqf32_vsub_Vqf32Vsf(g2, Q6_Vsf_equals_Vw(i2));
    const HVX_Vector f3 = Q6_Vqf32_vsub_Vqf32Vsf(g3, Q6_Vsf_equals_Vw(i3));

    HVX_Vector p0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(f0, v_c4), v_c3);
    HVX_Vector p1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(f1, v_c4), v_c3);
    HVX_Vector p2 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(f2, v_c4), v_c3);
    HVX_Vector p3 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(f3, v_c4), v_c3);

    p0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p0, f0), v_c2);
    p1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p1, f1), v_c2);
    p2 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p2, f2), v_c2);
    p3 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p3, f3), v_c2);

    p0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p0, f0), v_e1);
    p1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p1, f1), v_e1);
    p2 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p2, f2), v_e1);
    p3 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p3, f3), v_e1);

    p0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p0, f0), v_one);
    p1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p1, f1), v_one);
    p2 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p2, f2), v_one);
    p3 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p3, f3), v_one);

    const HVX_Vector e0 = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(p0), i0, 23);
    const HVX_Vector e1 = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(p1), i1, 23);
    const HVX_Vector e2 = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(p2), i2, 23);
    const HVX_Vector e3 = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(p3), i3, 23);

    const HVX_Vector d0_qf = Q6_Vqf32_vadd_VsfVsf(e0, v_one);
    const HVX_Vector d1_qf = Q6_Vqf32_vadd_VsfVsf(e1, v_one);
    const HVX_Vector d2_qf = Q6_Vqf32_vadd_VsfVsf(e2, v_one);
    const HVX_Vector d3_qf = Q6_Vqf32_vadd_VsfVsf(e3, v_one);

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

    *s0 = Q6_Vsf_equals_Vqf32(r0);
    *s1 = Q6_Vsf_equals_Vqf32(r1);
    *s2 = Q6_Vsf_equals_Vqf32(r2);
    *s3 = Q6_Vsf_equals_Vqf32(r3);
#else
    const HVX_Vector min_x   = hvx_vec_splat_f32(-10.0f);
    const HVX_Vector max_x   = hvx_vec_splat_f32(6.0f);
    const HVX_Vector v_zero  = Q6_V_vzero();
    const HVX_Vector v_c1    = hvx_vec_splat_f32(1.5957691216057308f);
    const HVX_Vector v_c3_qf = Q6_Vqf32_vadd_VsfVsf(hvx_vec_splat_f32(0.07135481627260025f), v_zero);

    const HVX_Vector xc0 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(x0, min_x), max_x);
    const HVX_Vector xc1 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(x1, min_x), max_x);
    const HVX_Vector xc2 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(x2, min_x), max_x);
    const HVX_Vector xc3 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(x3, min_x), max_x);

    const HVX_Vector in0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
        Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(xc0, xc0), v_c3_qf), v_c1)), xc0));
    const HVX_Vector in1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
        Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(xc1, xc1), v_c3_qf), v_c1)), xc1));
    const HVX_Vector in2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
        Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(xc2, xc2), v_c3_qf), v_c1)), xc2));
    const HVX_Vector in3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
        Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(xc3, xc3), v_c3_qf), v_c1)), xc3));

    hvx_vec_sigmoid_f32x4(in0, in1, in2, in3, s0, s1, s2, s3);
#endif
}

// 0-spill 4-way ILP GELU via exact identity gelu_tanh(x) == max(x, 0) + f(|x|),
// where f(t) = -0.5 * t * (1 - tanh(sqrt(2/pi) * t * (1 + 0.044715 * t^2))) on t >= 0.
// Two-piece centered Chebyshev degree-7 polynomial on [0, 2.0) (u = t - 1.0 in [-1.0, 1.0))
// and [2.0, 4.8) (u = t - 3.4 in [-1.4, 1.4)), 0 for t >= 4.8 (equivalently u >= 1.4 since
// piece 1 always satisfies u < 1.0 < 1.4). Centering keeps |coeff| <= 0.16 with zero Horner
// cancellation even in non-XQF32 Vqf32 on v73 (max_abs <= 6e-6 < 2e-5 across all R,
// exact +Inf/-Inf/0 boundaries, 0 HVX spills on v73..v85).
static const uint32_t hvx_gelu_p2_deg7_tbl[20] = {
    0xba8d2a6bu, 0xb936a2b1u,  // c7: -1.07700878e-3f, -1.74174798e-4f
    0xbb96b6e3u, 0x39994cfeu,  // c6: -4.59943851e-3f,  2.92397977e-4f
    0x3c8088a3u, 0x3a5c99d5u,  // c5:  1.56901535e-2f,  8.41525674e-4f
    0x3c9f44a4u, 0xbb5b6aaeu,  // c4:  1.94419101e-2f, -3.34803341e-3f
    0xbdf65430u, 0x3bb5d2f7u,  // c3: -1.20277762e-1f,  5.54883061e-3f
    0x3df859a1u, 0xbbba290bu,  // c2:  1.21264704e-1f, -5.68116223e-3f
    0x3da9e8b3u, 0x3b5ff77eu,  // c1:  8.29633698e-2f,  3.41746164e-3f
    0xbe22a01au, 0xba6e9bd8u,  // c0: -1.58813864e-1f, -9.10220202e-4f
    0x40000000u, 0x3f800000u,  // [16]=2.0f (B), [17]=1.0f (center1)
    0x4059999au, 0x3fb33333u,  // [18]=3.4f (center2), [19]=1.4f (u_max)
};

static inline void hvx_vec_gelu_f32x4(
        HVX_Vector x0, HVX_Vector x1, HVX_Vector x2, HVX_Vector x3,
        HVX_Vector * o0, HVX_Vector * o1, HVX_Vector * o2, HVX_Vector * o3) {
    // Volatile scalar loads keep constant splats out of HVX registers across the loop (0 HVX spills on v73..v85).
    const volatile uint32_t * tbl = (const volatile uint32_t *) hvx_gelu_p2_deg7_tbl;
    const HVX_Vector v_abs  = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v_b    = Q6_V_vsplat_R((int32_t) tbl[16]);
    const HVX_Vector v_c1   = Q6_V_vsplat_R((int32_t) tbl[17]);
    const HVX_Vector v_c2   = Q6_V_vsplat_R((int32_t) tbl[18]);

    const HVX_Vector m0 = Q6_Vsf_vmax_VsfVsf(x0, v_zero);
    const HVX_Vector m1 = Q6_Vsf_vmax_VsfVsf(x1, v_zero);
    const HVX_Vector m2 = Q6_Vsf_vmax_VsfVsf(x2, v_zero);
    const HVX_Vector m3 = Q6_Vsf_vmax_VsfVsf(x3, v_zero);

    const HVX_Vector t0 = Q6_V_vand_VV(x0, v_abs);
    const HVX_Vector t1 = Q6_V_vand_VV(x1, v_abs);
    const HVX_Vector t2 = Q6_V_vand_VV(x2, v_abs);
    const HVX_Vector t3 = Q6_V_vand_VV(x3, v_abs);

    const HVX_VectorPred lo0 = Q6_Q_vcmp_gt_VsfVsf(v_b, t0);
    const HVX_VectorPred lo1 = Q6_Q_vcmp_gt_VsfVsf(v_b, t1);
    const HVX_VectorPred lo2 = Q6_Q_vcmp_gt_VsfVsf(v_b, t2);
    const HVX_VectorPred lo3 = Q6_Q_vcmp_gt_VsfVsf(v_b, t3);

    const HVX_Vector u0_qf = Q6_Vqf32_vsub_VsfVsf(t0, Q6_V_vmux_QVV(lo0, v_c1, v_c2));
    const HVX_Vector u1_qf = Q6_Vqf32_vsub_VsfVsf(t1, Q6_V_vmux_QVV(lo1, v_c1, v_c2));
    const HVX_Vector u2_qf = Q6_Vqf32_vsub_VsfVsf(t2, Q6_V_vmux_QVV(lo2, v_c1, v_c2));
    const HVX_Vector u3_qf = Q6_Vqf32_vsub_VsfVsf(t3, Q6_V_vmux_QVV(lo3, v_c1, v_c2));

    HVX_Vector va = Q6_V_vsplat_R((int32_t) tbl[0]);
    HVX_Vector vb = Q6_V_vsplat_R((int32_t) tbl[1]);
    HVX_Vector p0 = Q6_Vqf32_vadd_VsfVsf(Q6_V_vmux_QVV(lo0, va, vb), v_zero);
    HVX_Vector p1 = Q6_Vqf32_vadd_VsfVsf(Q6_V_vmux_QVV(lo1, va, vb), v_zero);
    HVX_Vector p2 = Q6_Vqf32_vadd_VsfVsf(Q6_V_vmux_QVV(lo2, va, vb), v_zero);
    HVX_Vector p3 = Q6_Vqf32_vadd_VsfVsf(Q6_V_vmux_QVV(lo3, va, vb), v_zero);

    #pragma unroll
    for (int k = 1; k < 8; ++k) {
        va = Q6_V_vsplat_R((int32_t) tbl[2 * k + 0]);
        vb = Q6_V_vsplat_R((int32_t) tbl[2 * k + 1]);
        p0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p0, u0_qf), Q6_V_vmux_QVV(lo0, va, vb));
        p1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p1, u1_qf), Q6_V_vmux_QVV(lo1, va, vb));
        p2 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p2, u2_qf), Q6_V_vmux_QVV(lo2, va, vb));
        p3 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p3, u3_qf), Q6_V_vmux_QVV(lo3, va, vb));
    }

    const HVX_Vector v_umax = Q6_V_vsplat_R((int32_t) tbl[19]);
    *o0 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(v_umax, Q6_Vsf_equals_Vqf32(u0_qf)), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(p0, m0)), m0);
    *o1 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(v_umax, Q6_Vsf_equals_Vqf32(u1_qf)), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(p1, m1)), m1);
    *o2 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(v_umax, Q6_Vsf_equals_Vqf32(u2_qf)), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(p2, m2)), m2);
    *o3 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(v_umax, Q6_Vsf_equals_Vqf32(u3_qf)), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(p3, m3)), m3);
}

// 0-spill 4-vector in-place GELU helper (safe to call from fused epilogues).
static __attribute__((noinline, unused)) void hvx_gelu_f32_4vec_inplace(HVX_Vector * buf) {
    HVX_Vector o0, o1, o2, o3;
    hvx_vec_gelu_f32x4(buf[0], buf[1], buf[2], buf[3], &o0, &o1, &o2, &o3);
    buf[0] = o0;
    buf[1] = o1;
    buf[2] = o2;
    buf[3] = o3;
}

#define hvx_sigmoid_loop_body(dst_type, src_type, vec_store)                                  \
    do {                                                                                      \
        dst_type * vdst       = (dst_type *) dst;                                             \
        const src_type * vsrc = (const src_type *) src;                                       \
                                                                                              \
        const uint32_t epv  = 128 / sizeof(float);                                            \
        const uint32_t nvec = n / epv;                                                        \
        const uint32_t nloe = n % epv;                                                        \
                                                                                              \
        uint32_t i = 0;                                                                       \
        _Pragma("clang loop unroll(disable)")                                                 \
        for (; i + 4u <= nvec; i += 4u) {                                                     \
            HVX_Vector o0, o1, o2, o3;                                                        \
            hvx_vec_sigmoid_f32x4(vsrc[i + 0], vsrc[i + 1], vsrc[i + 2], vsrc[i + 3],         \
                                  &o0, &o1, &o2, &o3);                                        \
            vdst[i + 0] = o0;                                                                 \
            vdst[i + 1] = o1;                                                                 \
            vdst[i + 2] = o2;                                                                 \
            vdst[i + 3] = o3;                                                                 \
        }                                                                                     \
        if (i < nvec || nloe) {                                                               \
            const HVX_Vector one     = hvx_vec_splat_f32(1.f);                                \
            const HVX_Vector max_exp = hvx_vec_splat_f32(87.f);                               \
            const HVX_Vector min_exp = hvx_vec_splat_f32(-87.f);                              \
            _Pragma("clang loop unroll(disable)")                                             \
            for (; i < nvec; i++) {                                                           \
                vdst[i] = hvx_vec_fast_sigmoid_f32_guard(vsrc[i], one, max_exp, min_exp);     \
            }                                                                                 \
            if (nloe) {                                                                       \
                HVX_Vector tmp = hvx_vec_fast_sigmoid_f32_guard(vsrc[i], one, max_exp, min_exp); \
                vec_store((void *) &vdst[i], nloe * sizeof(float), tmp);                      \
            }                                                                                 \
        }                                                                                     \
    } while(0)

#define hvx_tanh_loop_body(dst_type, src_type, vec_store)                                     \
    do {                                                                                      \
        dst_type * vdst       = (dst_type *) dst;                                             \
        const src_type * vsrc = (const src_type *) src;                                       \
                                                                                              \
        const uint32_t epv  = 128 / sizeof(float);                                            \
        const uint32_t nvec = n / epv;                                                        \
        const uint32_t nloe = n % epv;                                                        \
                                                                                              \
        uint32_t i = 0;                                                                       \
        _Pragma("clang loop unroll(disable)")                                                 \
        for (; i + 4u <= nvec; i += 4u) {                                                     \
            HVX_Vector o0, o1, o2, o3;                                                        \
            hvx_vec_tanh_f32x4(vsrc[i + 0], vsrc[i + 1], vsrc[i + 2], vsrc[i + 3],            \
                               &o0, &o1, &o2, &o3);                                           \
            vdst[i + 0] = o0;                                                                 \
            vdst[i + 1] = o1;                                                                 \
            vdst[i + 2] = o2;                                                                 \
            vdst[i + 3] = o3;                                                                 \
        }                                                                                     \
        _Pragma("clang loop unroll(disable)")                                                 \
        for (; i < nvec; i++) {                                                               \
            vdst[i] = hvx_vec_tanh_f32(vsrc[i]);                                              \
        }                                                                                     \
        if (nloe) {                                                                           \
            HVX_Vector tmp = hvx_vec_tanh_f32(vsrc[i]);                                       \
            vec_store((void *) &vdst[i], nloe * sizeof(float), tmp);                          \
        }                                                                                     \
    } while(0)

static inline void hvx_sigmoid_f32_aa(uint8_t * dst, const uint8_t * src, uint32_t n) {
    assert((unsigned long) dst % 128 == 0);
    assert((unsigned long) src % 128 == 0);
    hvx_sigmoid_loop_body(HVX_Vector, HVX_Vector, hvx_vec_store_a);
}

static inline void hvx_sigmoid_f32_au(uint8_t * dst, const uint8_t * src, uint32_t n) {
    assert((unsigned long) dst % 128 == 0);
    hvx_sigmoid_loop_body(HVX_Vector, HVX_UVector, hvx_vec_store_a);
}

static inline void hvx_sigmoid_f32_ua(uint8_t * dst, const uint8_t * src, uint32_t n) {
    assert((unsigned long) src % 128 == 0);
    hvx_sigmoid_loop_body(HVX_UVector, HVX_Vector, hvx_vec_store_u);
}

static inline void hvx_sigmoid_f32_uu(uint8_t * dst, const uint8_t * src, uint32_t n) {
    hvx_sigmoid_loop_body(HVX_UVector, HVX_UVector, hvx_vec_store_u);
}

static inline void hvx_tanh_f32_aa(uint8_t * dst, const uint8_t * src, uint32_t n) {
    assert((unsigned long) dst % 128 == 0);
    assert((unsigned long) src % 128 == 0);
    hvx_tanh_loop_body(HVX_Vector, HVX_Vector, hvx_vec_store_a);
}

static inline HVX_Vector hvx_vec_fast_sigmoid_f16(HVX_Vector x_v) {
    const HVX_Vector v_one       = hvx_vec_splat_f16(1.0f);
    const HVX_Vector v_neg_log2e = hvx_vec_splat_f16(-EXP_LOG2E_F);
    const HVX_Vector em_mask     = Q6_Vh_vsplat_R(0x7FFF);

    // Compute absolute value of x_v
    HVX_Vector abs_x = Q6_V_vand_VV(x_v, em_mask);

    // Compute u = -abs_x * log2(e) <= 0.
    HVX_Vector u = hvx_vec_mul_f16_f16(abs_x, v_neg_log2e);

    // Clamp input to prevent underflow in exp2
    const HVX_Vector v_clamp_min = hvx_vec_splat_f16(-24.0f);
    u = Q6_Vhf_vmax_VhfVhf(v_clamp_min, u);

    HVX_Vector exp_val = hvx_vec_exp2_f16(u);
    HVX_Vector denom   = hvx_vec_add_f16_f16(v_one, exp_val);
    HVX_Vector sig_abs = hvx_vec_inverse_f16(denom);

    // check if x_v < 0 (using integer comparison on absolute value)
    HVX_VectorPred is_neg = Q6_Q_vcmp_gt_VhVh(abs_x, x_v);

    // If x_v < 0, return 1.0f - sig_abs
    HVX_Vector sig_neg = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(v_one, sig_abs));
    return Q6_V_vmux_QVV(is_neg, sig_neg, sig_abs);
}

static inline HVX_Vector hvx_vec_tanh_f16(HVX_Vector x) {
    // tanh(x) = 2 * sigmoid(2x) - 1
    const HVX_Vector v_two = hvx_vec_splat_f16(2.0f);

    HVX_Vector x2 = hvx_vec_mul_f16_f16(x, v_two);
    HVX_Vector sig2x = hvx_vec_fast_sigmoid_f16(x2);

    const HVX_Vector v_neg_one = hvx_vec_splat_f16(-1.0f);
    return hvx_vec_add_f16_f16(hvx_vec_mul_f16_f16(sig2x, v_two), v_neg_one);
}

#define hvx_sigmoid_f16_loop_body(dst_type, src_type, vec_store)         \
    do {                                                                 \
        dst_type * vdst       = (dst_type *) dst;                        \
        const src_type * vsrc = (const src_type *) src;                  \
                                                                         \
        const uint32_t epv  = 128 / sizeof(_Float16);                    \
        const uint32_t nvec = n / epv;                                   \
        const uint32_t nloe = n % epv;                                   \
                                                                         \
        uint32_t i = 0;                                                  \
                                                                         \
        _Pragma("clang loop unroll(disable)")                            \
        for (; i < nvec; i++) {                                          \
             vdst[i] = hvx_vec_fast_sigmoid_f16(vsrc[i]);                \
        }                                                                \
        if (nloe) {                                                      \
             HVX_Vector tmp = hvx_vec_fast_sigmoid_f16(vsrc[i]);         \
             vec_store((void *) &vdst[i], nloe * sizeof(_Float16), tmp); \
        }                                                                \
    } while(0)

#define hvx_tanh_f16_loop_body(dst_type, src_type, vec_store)            \
    do {                                                                 \
        dst_type * vdst       = (dst_type *) dst;                        \
        const src_type * vsrc = (const src_type *) src;                  \
                                                                         \
        const uint32_t epv  = 128 / sizeof(_Float16);                    \
        const uint32_t nvec = n / epv;                                   \
        const uint32_t nloe = n % epv;                                   \
                                                                         \
        uint32_t i = 0;                                                  \
                                                                         \
        _Pragma("clang loop unroll(disable)")                            \
        for (; i < nvec; i++) {                                          \
             vdst[i] = hvx_vec_tanh_f16(vsrc[i]);                        \
        }                                                                \
        if (nloe) {                                                      \
             HVX_Vector tmp = hvx_vec_tanh_f16(vsrc[i]);                 \
             vec_store((void *) &vdst[i], nloe * sizeof(_Float16), tmp); \
        }                                                                \
    } while(0)

static inline void hvx_sigmoid_f16_aa(uint8_t * dst, const uint8_t * src, uint32_t n) {
    assert((unsigned long) dst % 128 == 0);
    assert((unsigned long) src % 128 == 0);
    hvx_sigmoid_f16_loop_body(HVX_Vector, HVX_Vector, hvx_vec_store_a);
}

static inline void hvx_tanh_f16_aa(uint8_t * dst, const uint8_t * src, uint32_t n) {
    assert((unsigned long) dst % 128 == 0);
    assert((unsigned long) src % 128 == 0);
    hvx_tanh_f16_loop_body(HVX_Vector, HVX_Vector, hvx_vec_store_a);
}

#endif /* HVX_SIGMOID_H */
