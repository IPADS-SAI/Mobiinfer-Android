// Bit-exact non-interleaved partial RoPE helpers used by the ROPE_APPLY
// kernel (pure code extraction from rope-apply-ops.c).
//
// The scalar tail of a partial row was historically compiled with FP
// contraction enabled, so its arithmetic is
//   round(x*c - round(y*s))   and   round(x*s + round(y*c))
// (one product rounded, the other fused: Hexagon `sfmpy` + `sfmpyacc`).
// The helpers below reproduce those bits with round-to-nearest IEEE operations
// only: Dekker product residual + TwoSum + round-to-odd + final rounded add.

#ifndef HVX_ROPE_EXACT_H
#define HVX_ROPE_EXACT_H

#include "hvx-base.h"

#define ROPE_F32_SPLIT_MASK 0xFFFFF000u  // top 12 mantissa bits

static inline HVX_Vector rope_vmul(HVX_Vector a, HVX_Vector b) { return hvx_vec_mul_f32_f32(a, b); }
static inline HVX_Vector rope_vadd(HVX_Vector a, HVX_Vector b) { return hvx_vec_add_f32_f32(a, b); }
static inline HVX_Vector rope_vsub(HVX_Vector a, HVX_Vector b) { return hvx_vec_sub_f32_f32(a, b); }

// Error-free transformation: s + err == a + b exactly.
static inline void rope_two_sum(HVX_Vector a, HVX_Vector b, HVX_Vector * s, HVX_Vector * err) {
    HVX_Vector sum = rope_vadd(a, b);
    HVX_Vector bb  = rope_vsub(sum, a);
    HVX_Vector t1  = rope_vsub(a, rope_vsub(sum, bb));
    HVX_Vector t2  = rope_vsub(b, bb);
    *s   = sum;
    *err = rope_vadd(t1, t2);
}

// Round-to-odd of the exact value u + v (v the exact TwoSum residual of u).
// When v != 0 the result is the bracketing float with an odd LSB.
static inline HVX_Vector rope_rto(HVX_Vector u, HVX_Vector v) {
    const HVX_Vector zero    = Q6_V_vzero();
    const HVX_Vector ones    = Q6_V_vsplat_R(1);
    const HVX_Vector absmask = Q6_V_vsplat_R(0x7FFFFFFFu);
    const HVX_Vector min_pos = Q6_V_vsplat_R(0x00000001u);
    const HVX_Vector min_neg = Q6_V_vsplat_R(0x80000001u);
    const HVX_Vector ub      = u;
    const HVX_VectorPred vzero  = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(v, absmask), zero);
    const HVX_VectorPred vpos   = Q6_Q_vcmp_gt_VsfVsf(v, zero);
    const HVX_VectorPred uneg   = Q6_Q_vcmp_gt_VsfVsf(zero, u);
    const HVX_VectorPred ueven  = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(ub, ones), zero);
    const HVX_VectorPred uzero  = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(ub, absmask), zero);
    const HVX_Vector ub_p1 = Q6_Vw_vadd_VwVw(ub, ones);
    const HVX_Vector ub_m1 = Q6_Vw_vsub_VwVw(ub, ones);
    HVX_Vector up = Q6_V_vmux_QVV(uneg, ub_m1, ub_p1);
    HVX_Vector dn = Q6_V_vmux_QVV(uneg, ub_p1, ub_m1);
    up = Q6_V_vmux_QVV(uzero, min_pos, up);
    dn = Q6_V_vmux_QVV(uzero, min_neg, dn);
    const HVX_Vector dir = Q6_V_vmux_QVV(vpos, up, dn);
    const HVX_VectorPred use_dir = Q6_Q_and_QQ(Q6_Q_not_Q(vzero), ueven);
    return Q6_V_vmux_QVV(use_dir, dir, ub);
}

// Exact product residual: p == RN(x*c), returns e == x*c - p exactly.
static inline HVX_Vector rope_prod_residual(HVX_Vector xh, HVX_Vector xl,
                                            HVX_Vector ch, HVX_Vector cl,
                                            HVX_Vector p) {
    HVX_Vector e = rope_vsub(rope_vmul(xh, ch), p);
    e = rope_vadd(e, rope_vmul(xh, cl));
    e = rope_vadd(e, rope_vmul(xl, ch));
    e = rope_vadd(e, rope_vmul(xl, cl));
    return e;
}

// RN(x*c + q) with q already rounded, bit-exact with the scalar FMA path.
static inline HVX_Vector rope_fma_exact(HVX_Vector x, HVX_Vector xh, HVX_Vector xl,
                                        HVX_Vector m, HVX_Vector mh, HVX_Vector ml,
                                        HVX_Vector q) {
    const HVX_Vector p = rope_vmul(x, m);
    const HVX_Vector e = rope_prod_residual(xh, xl, mh, ml, p);
    HVX_Vector s, t, u, v;
    rope_two_sum(p, q, &s, &t);
    rope_two_sum(t, e, &u, &v);
    return rope_vadd(s, rope_rto(u, v));
}

// Vector form: (vc, vs, vns, vch, vcl, vsh, vsl) are the seven per-32-lane
// vectors of a packed chunk.
static inline void rope_fma_pair_vecs(HVX_Vector va, HVX_Vector vb,
                                      HVX_Vector vc, HVX_Vector vs, HVX_Vector vns,
                                      HVX_Vector vch, HVX_Vector vcl,
                                      HVX_Vector vsh, HVX_Vector vsl,
                                      HVX_Vector * o0, HVX_Vector * o1) {
    const HVX_Vector xh = Q6_V_vand_VV(va, Q6_V_vsplat_R(ROPE_F32_SPLIT_MASK));
    const HVX_Vector xl = rope_vsub(va, xh);
    // out0 = RN(va*vc - round(vb*vs)) = RN(va*vc + round(vb*(-vs)))
    *o0 = rope_fma_exact(va, xh, xl, vc, vch, vcl, rope_vmul(vb, vns));
    // out1 = RN(va*vs + round(vb*vc))
    *o1 = rope_fma_exact(va, xh, xl, vs, vsh, vsl, rope_vmul(vb, vc));
}

// tbl: 7 vectors (cos, sin, -sin, cos_hi, cos_lo, sin_hi, sin_lo).
static inline void rope_fma_pair(HVX_Vector va, HVX_Vector vb,
                                 const float * restrict tbl,
                                 HVX_Vector * o0, HVX_Vector * o1) {
    const HVX_Vector vc  = *(const HVX_Vector *) (tbl + 0u * 32u);
    const HVX_Vector vs  = *(const HVX_Vector *) (tbl + 1u * 32u);
    const HVX_Vector vns = *(const HVX_Vector *) (tbl + 2u * 32u);
    const HVX_Vector vch = *(const HVX_Vector *) (tbl + 3u * 32u);
    const HVX_Vector vcl = *(const HVX_Vector *) (tbl + 4u * 32u);
    const HVX_Vector vsh = *(const HVX_Vector *) (tbl + 5u * 32u);
    const HVX_Vector vsl = *(const HVX_Vector *) (tbl + 6u * 32u);
    rope_fma_pair_vecs(va, vb, vc, vs, vns, vch, vcl, vsh, vsl, o0, o1);
}

#endif  // HVX_ROPE_EXACT_H
