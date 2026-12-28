#ifndef HVX_NORM_H
#define HVX_NORM_H

#include <stddef.h>
#include <stdint.h>
#include "hvx-base.h"
#include "hvx-reduce.h"
#include "hvx-inverse.h"
#include "hvx-sqrt.h"
#include "hvx-repl.h"

// Use Vqf32 compute + Vsf conversion uniformly across v73..v85: on v79/v81/v85 with
// -mllvm -enable-xqf-gen=true, explicit Vqf32 accumulates avoid redundant Vsf normalizations
// inside reduction loops and schedule tighter VLIW packets than Q6_Vsf_vmpy/vadd.
#define NORM_MUL_F32(a, b) Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf((a), (b)))
#define NORM_ADD_F32(a, b) Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf((a), (b)))
#define NORM_SUB_F32(a, b) Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf((a), (b)))

// Broadcast [v0, v1, v2, v3] x 8 (from hvx_vec_reduce_sum_f32x4) into 4 full FP32 vectors in 3 HVX ops.
static inline void hvx_norm_broadcast4_f32(
        HVX_Vector v4, HVX_Vector * out0, HVX_Vector * out1, HVX_Vector * out2, HVX_Vector * out3) {
    const HVX_VectorPair p0  = Q6_W_vdeal_VVR(v4, v4, -4);
    const HVX_VectorPair p02 = Q6_W_vdeal_VVR(Q6_V_lo_W(p0), Q6_V_lo_W(p0), -4);
    const HVX_VectorPair p13 = Q6_W_vdeal_VVR(Q6_V_hi_W(p0), Q6_V_hi_W(p0), -4);
    *out0 = Q6_V_lo_W(p02);
    *out2 = Q6_V_hi_W(p02);
    *out1 = Q6_V_lo_W(p13);
    *out3 = Q6_V_hi_W(p13);
}

// Compute sum(x^2) per FP32 lane for one 128B-aligned row (returns IEEE Vsf).
static inline HVX_Vector hvx_norm_sum_sq_f32(const HVX_Vector * v_src, int nvec, int nloe) {
    HVX_Vector sum0 = Q6_V_vzero();
    HVX_Vector sum1 = Q6_V_vzero();
    int i = 0;
    for (; i + 1 < nvec; i += 2) {
        const HVX_Vector a0 = v_src[i + 0];
        const HVX_Vector a1 = v_src[i + 1];
        sum0 = Q6_Vqf32_vadd_Vqf32Vqf32(sum0, Q6_Vqf32_vmpy_VsfVsf(a0, a0));
        sum1 = Q6_Vqf32_vadd_Vqf32Vqf32(sum1, Q6_Vqf32_vmpy_VsfVsf(a1, a1));
    }
    if (i < nvec) {
        const HVX_Vector a0 = v_src[i];
        sum0 = Q6_Vqf32_vadd_Vqf32Vqf32(sum0, Q6_Vqf32_vmpy_VsfVsf(a0, a0));
    }
    if (nloe > 0) {
        const HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * 4);
        const HVX_Vector     a0    = Q6_V_vand_QV(bmask, v_src[nvec]);
        sum0 = Q6_Vqf32_vadd_Vqf32Vqf32(sum0, Q6_Vqf32_vmpy_VsfVsf(a0, a0));
    }
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(sum0, sum1));
}

// Compute sum(x^2) and sum(x) per FP32 lane for one 128B-aligned row (returns IEEE Vsf).
static inline void hvx_norm_sum_sq_x_f32(
        const HVX_Vector * v_src, int nvec, int nloe, HVX_Vector * out_sq, HVX_Vector * out_x) {
    HVX_Vector sq0 = Q6_V_vzero();
    HVX_Vector sx0 = Q6_V_vzero();
    HVX_Vector sq1 = Q6_V_vzero();
    HVX_Vector sx1 = Q6_V_vzero();
    int i = 0;
    for (; i + 1 < nvec; i += 2) {
        const HVX_Vector a0 = v_src[i + 0];
        const HVX_Vector a1 = v_src[i + 1];
        sq0 = Q6_Vqf32_vadd_Vqf32Vqf32(sq0, Q6_Vqf32_vmpy_VsfVsf(a0, a0));
        sx0 = Q6_Vqf32_vadd_Vqf32Vsf(sx0, a0);
        sq1 = Q6_Vqf32_vadd_Vqf32Vqf32(sq1, Q6_Vqf32_vmpy_VsfVsf(a1, a1));
        sx1 = Q6_Vqf32_vadd_Vqf32Vsf(sx1, a1);
    }
    if (i < nvec) {
        const HVX_Vector a0 = v_src[i];
        sq0 = Q6_Vqf32_vadd_Vqf32Vqf32(sq0, Q6_Vqf32_vmpy_VsfVsf(a0, a0));
        sx0 = Q6_Vqf32_vadd_Vqf32Vsf(sx0, a0);
    }
    if (nloe > 0) {
        const HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * 4);
        const HVX_Vector     a0    = Q6_V_vand_QV(bmask, v_src[nvec]);
        sq0 = Q6_Vqf32_vadd_Vqf32Vqf32(sq0, Q6_Vqf32_vmpy_VsfVsf(a0, a0));
        sx0 = Q6_Vqf32_vadd_Vqf32Vsf(sx0, a0);
    }
    *out_sq = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(sq0, sq1));
    *out_x  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(sx0, sx1));
}

// Compute 1 / fmax(sqrt(sum), eps) in a single HVX rsqrt call whenever eps^2 is strictly normal.
static inline HVX_Vector hvx_norm_l2_scale_f32(HVX_Vector sum_sf, float epsilon) {
    if (epsilon >= 1e-18f && epsilon <= 1e18f) {
        const HVX_Vector eps2_v = hvx_vec_splat_f32(epsilon * epsilon);
        return hvx_vec_rsqrt_f32(Q6_Vsf_vmax_VsfVsf(sum_sf, eps2_v));
    }
    const HVX_Vector rsqrt_v = hvx_vec_rsqrt_f32(sum_sf);
    const HVX_Vector sqrt_v  = hvx_vec_inverse_f32(rsqrt_v);
    const HVX_Vector eps_v   = hvx_vec_splat_f32(epsilon);
    return hvx_vec_inverse_f32(Q6_Vsf_vmax_VsfVsf(sqrt_v, eps_v));
}

static inline void hvx_fast_rms_norm_f32(const uint8_t * restrict src,
                                         uint8_t * restrict dst,
                                         const int num_elems,
                                         float     epsilon,
                                         float     scale) {
    const HVX_Vector * restrict v_src = (const HVX_Vector *) src;
    HVX_Vector * restrict v_dst       = (HVX_Vector *) dst;

    const int nvec = num_elems / VLEN_FP32;
    const int nloe = num_elems % VLEN_FP32;

    const HVX_Vector sum_v    = hvx_vec_reduce_sum_f32(hvx_norm_sum_sq_f32(v_src, nvec, nloe));
    const HVX_Vector inv_n_v  = hvx_vec_splat_f32(1.0f / (float) num_elems);
    const HVX_Vector mean_eps = NORM_ADD_F32(NORM_MUL_F32(sum_v, inv_n_v), hvx_vec_splat_f32(epsilon));

    HVX_Vector scale_v = hvx_vec_rsqrt_f32(mean_eps);
    if (scale != 0.0f) {
        scale_v = NORM_MUL_F32(scale_v, hvx_vec_splat_f32(scale));
    }

    #pragma unroll(4)
    for (int i = 0; i < nvec; i++) {
        v_dst[i] = NORM_MUL_F32(v_src[i], scale_v);
    }

    if (nloe > 0) {
        const HVX_VectorPred bmask  = Q6_Q_vsetq_R(nloe * 4);
        const HVX_Vector     result = NORM_MUL_F32(Q6_V_vand_QV(bmask, v_src[nvec]), scale_v);
        hvx_vec_store_a(&v_dst[nvec], nloe * 4, result);
    }
}

static inline void hvx_fast_rms_norm_mul_f32(const uint8_t * restrict src,
                                             const uint8_t * restrict weight,
                                             uint8_t * restrict dst,
                                             const int num_elems,
                                             float     epsilon,
                                             float     scale) {
    const HVX_Vector * restrict v_src    = (const HVX_Vector *) src;
    const HVX_Vector * restrict v_weight = (const HVX_Vector *) weight;
    HVX_Vector * restrict v_dst          = (HVX_Vector *) dst;

    const int nvec = num_elems / VLEN_FP32;
    const int nloe = num_elems % VLEN_FP32;

    const HVX_Vector sum_v    = hvx_vec_reduce_sum_f32(hvx_norm_sum_sq_f32(v_src, nvec, nloe));
    const HVX_Vector inv_n_v  = hvx_vec_splat_f32(1.0f / (float) num_elems);
    const HVX_Vector mean_eps = NORM_ADD_F32(NORM_MUL_F32(sum_v, inv_n_v), hvx_vec_splat_f32(epsilon));

    HVX_Vector scale_v = hvx_vec_rsqrt_f32(mean_eps);
    if (scale != 0.0f) {
        scale_v = NORM_MUL_F32(scale_v, hvx_vec_splat_f32(scale));
    }

    #pragma unroll(4)
    for (int i = 0; i < nvec; i++) {
        v_dst[i] = NORM_MUL_F32(NORM_MUL_F32(v_src[i], scale_v), v_weight[i]);
    }

    if (nloe > 0) {
        const HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * 4);
        const HVX_Vector     res_v = NORM_MUL_F32(
            NORM_MUL_F32(Q6_V_vand_QV(bmask, v_src[nvec]), scale_v), v_weight[nvec]);
        hvx_vec_store_a(&v_dst[nvec], nloe * 4, res_v);
    }
}

// In-place variant of hvx_fast_rms_norm_mul_f32 (avoids restrict-aliasing UB
// when src == dst under Full-LTO -O3; weight remains disjoint and restrict).
static inline void hvx_fast_rms_norm_mul_f32_inplace(uint8_t * row,
                                                     const uint8_t * restrict weight,
                                                     const int num_elems,
                                                     float     epsilon,
                                                     float     scale) {
    HVX_Vector * v_row                   = (HVX_Vector *) row;
    const HVX_Vector * restrict v_weight = (const HVX_Vector *) weight;

    const int nvec = num_elems / VLEN_FP32;
    const int nloe = num_elems % VLEN_FP32;

    const HVX_Vector sum_v    = hvx_vec_reduce_sum_f32(hvx_norm_sum_sq_f32(v_row, nvec, nloe));
    const HVX_Vector inv_n_v  = hvx_vec_splat_f32(1.0f / (float) num_elems);
    const HVX_Vector mean_eps = NORM_ADD_F32(NORM_MUL_F32(sum_v, inv_n_v), hvx_vec_splat_f32(epsilon));

    HVX_Vector scale_v = hvx_vec_rsqrt_f32(mean_eps);
    if (scale != 0.0f) {
        scale_v = NORM_MUL_F32(scale_v, hvx_vec_splat_f32(scale));
    }

    #pragma unroll(4)
    for (int i = 0; i < nvec; i++) {
        v_row[i] = NORM_MUL_F32(NORM_MUL_F32(v_row[i], scale_v), v_weight[i]);
    }

    if (nloe > 0) {
        const HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * 4);
        const HVX_Vector     res_v = NORM_MUL_F32(
            NORM_MUL_F32(Q6_V_vand_QV(bmask, v_row[nvec]), scale_v), v_weight[nvec]);
        hvx_vec_store_a(&v_row[nvec], nloe * 4, res_v);
    }
}

static inline void hvx_fast_rms_norm_mul_add_f32(const uint8_t * restrict src,
                                                 const uint8_t * restrict weight,
                                                 const uint8_t * restrict add,
                                                 uint8_t * restrict dst,
                                                 const int num_elems,
                                                 float     epsilon,
                                                 float     scale) {
    const HVX_Vector * restrict v_src    = (const HVX_Vector *) src;
    const HVX_Vector * restrict v_weight = (const HVX_Vector *) weight;
    const HVX_Vector * restrict v_add    = (const HVX_Vector *) add;
    HVX_Vector * restrict v_dst          = (HVX_Vector *) dst;

    const int nvec = num_elems / VLEN_FP32;
    const int nloe = num_elems % VLEN_FP32;

    const HVX_Vector sum_v    = hvx_vec_reduce_sum_f32(hvx_norm_sum_sq_f32(v_src, nvec, nloe));
    const HVX_Vector inv_n_v  = hvx_vec_splat_f32(1.0f / (float) num_elems);
    const HVX_Vector mean_eps = NORM_ADD_F32(NORM_MUL_F32(sum_v, inv_n_v), hvx_vec_splat_f32(epsilon));

    HVX_Vector scale_v = hvx_vec_rsqrt_f32(mean_eps);
    if (scale != 0.0f) {
        scale_v = NORM_MUL_F32(scale_v, hvx_vec_splat_f32(scale));
    }

    #pragma unroll(4)
    for (int i = 0; i < nvec; i++) {
        const HVX_Vector v4 = NORM_MUL_F32(NORM_MUL_F32(v_src[i], scale_v), v_weight[i]);
        v_dst[i] = NORM_ADD_F32(v4, v_add[i]);
    }

    if (nloe > 0) {
        const HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * 4);
        const HVX_Vector     v4    = NORM_MUL_F32(
            NORM_MUL_F32(Q6_V_vand_QV(bmask, v_src[nvec]), scale_v), v_weight[nvec]);
        hvx_vec_store_a(&v_dst[nvec], nloe * 4, NORM_ADD_F32(v4, v_add[nvec]));
    }
}

static inline void hvx_fast_norm_f32(const uint8_t * restrict src,
                                     uint8_t * restrict dst,
                                     const int num_elems,
                                     float     epsilon) {
    const HVX_Vector * restrict v_src = (const HVX_Vector *) src;
    HVX_Vector * restrict v_dst       = (HVX_Vector *) dst;

    const int nvec = num_elems / VLEN_FP32;
    const int nloe = num_elems % VLEN_FP32;

    HVX_Vector sq_v, sx_v;
    hvx_norm_sum_sq_x_f32(v_src, nvec, nloe, &sq_v, &sx_v);

    const HVX_Vector sum_sq_v = hvx_vec_reduce_sum_f32(sq_v);
    const HVX_Vector sum_x_v  = hvx_vec_reduce_sum_f32(sx_v);

    const HVX_Vector inv_n_v   = hvx_vec_splat_f32(1.0f / (float) num_elems);
    const HVX_Vector mean_sq_v = NORM_MUL_F32(sum_sq_v, inv_n_v);
    const HVX_Vector mean_x_v  = NORM_MUL_F32(sum_x_v,  inv_n_v);
    const HVX_Vector var_v     = Q6_Vsf_vmax_VsfVsf(
        NORM_SUB_F32(mean_sq_v, NORM_MUL_F32(mean_x_v, mean_x_v)), Q6_V_vzero());
    const HVX_Vector scale_v   = hvx_vec_rsqrt_f32(NORM_ADD_F32(var_v, hvx_vec_splat_f32(epsilon)));

    #pragma unroll(4)
    for (int i = 0; i < nvec; i++) {
        v_dst[i] = NORM_MUL_F32(NORM_SUB_F32(v_src[i], mean_x_v), scale_v);
    }

    if (nloe > 0) {
        const HVX_VectorPred bmask  = Q6_Q_vsetq_R(nloe * 4);
        const HVX_Vector     result = NORM_MUL_F32(
            NORM_SUB_F32(Q6_V_vand_QV(bmask, v_src[nvec]), mean_x_v), scale_v);
        hvx_vec_store_a(&v_dst[nvec], nloe * 4, result);
    }
}

// Note: src and dst may alias (in-place mode is used by GDN key L2 normalization).
static inline void hvx_fast_l2_norm_f32(const uint8_t * src,
                                        uint8_t * dst,
                                        const int num_elems,
                                        float     epsilon) {
    const HVX_Vector * v_src = (const HVX_Vector *) src;
    HVX_Vector * v_dst       = (HVX_Vector *) dst;

    const int nvec = num_elems / VLEN_FP32;
    const int nloe = num_elems % VLEN_FP32;

    const HVX_Vector sum_sf  = hvx_vec_reduce_sum_f32(hvx_norm_sum_sq_f32(v_src, nvec, nloe));
    const HVX_Vector scale_v = hvx_norm_l2_scale_f32(sum_sf, epsilon);

    #pragma unroll(4)
    for (int i = 0; i < nvec; i++) {
        v_dst[i] = NORM_MUL_F32(v_src[i], scale_v);
    }

    if (nloe > 0) {
        const HVX_VectorPred bmask  = Q6_Q_vsetq_R(nloe * 4);
        const HVX_Vector     result = NORM_MUL_F32(Q6_V_vand_QV(bmask, v_src[nvec]), scale_v);
        hvx_vec_store_a(&v_dst[nvec], nloe * 4, result);
    }
}

// ============================================================================
// 4-row batched FP32 normalization kernels (1 rsqrt per 4 rows, 0 HVX spills)
// ============================================================================

static __attribute__((noinline, unused)) void hvx_fast_rms_norm_f32_rows(
        const uint8_t * restrict src,
        uint8_t * restrict dst,
        uint32_t num_rows,
        size_t   src_stride,
        size_t   dst_stride,
        int      num_elems,
        float    epsilon,
        float    scale) {
    const int        nvec    = num_elems / VLEN_FP32;
    const int        nloe    = num_elems % VLEN_FP32;
    const HVX_Vector inv_n_v = hvx_vec_splat_f32(1.0f / (float) num_elems);
    const HVX_Vector eps_v   = hvx_vec_splat_f32(epsilon);
    const HVX_Vector scale_v = hvx_vec_splat_f32(scale);

    uint32_t ir = 0;
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (; ir + 3u < num_rows; ir += 4u) {
        const HVX_Vector * restrict s0 = (const HVX_Vector *) (src + (ir + 0u) * src_stride);
        const HVX_Vector * restrict s1 = (const HVX_Vector *) (src + (ir + 1u) * src_stride);
        const HVX_Vector * restrict s2 = (const HVX_Vector *) (src + (ir + 2u) * src_stride);
        const HVX_Vector * restrict s3 = (const HVX_Vector *) (src + (ir + 3u) * src_stride);
        HVX_Vector * restrict d0       = (HVX_Vector *) (dst + (ir + 0u) * dst_stride);
        HVX_Vector * restrict d1       = (HVX_Vector *) (dst + (ir + 1u) * dst_stride);
        HVX_Vector * restrict d2       = (HVX_Vector *) (dst + (ir + 2u) * dst_stride);
        HVX_Vector * restrict d3       = (HVX_Vector *) (dst + (ir + 3u) * dst_stride);

        HVX_Vector_x4 sq4 = { .v = {
            hvx_norm_sum_sq_f32(s0, nvec, nloe),
            hvx_norm_sum_sq_f32(s1, nvec, nloe),
            hvx_norm_sum_sq_f32(s2, nvec, nloe),
            hvx_norm_sum_sq_f32(s3, nvec, nloe),
        } };
        const HVX_Vector sum4     = hvx_vec_reduce_sum_f32x4(sq4);
        const HVX_Vector mean_eps = NORM_ADD_F32(NORM_MUL_F32(sum4, inv_n_v), eps_v);
        HVX_Vector       rsq4     = hvx_vec_rsqrt_f32(mean_eps);
        if (scale != 0.0f) {
            rsq4 = NORM_MUL_F32(rsq4, scale_v);
        }
        HVX_Vector sc0, sc1, sc2, sc3;
        hvx_norm_broadcast4_f32(rsq4, &sc0, &sc1, &sc2, &sc3);

#if defined(__clang__)
        #pragma clang loop unroll(disable)
#endif
        for (int i = 0; i < nvec; i++) {
            d0[i] = NORM_MUL_F32(s0[i], sc0);
            d1[i] = NORM_MUL_F32(s1[i], sc1);
            d2[i] = NORM_MUL_F32(s2[i], sc2);
            d3[i] = NORM_MUL_F32(s3[i], sc3);
        }
        if (nloe > 0) {
            const HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * 4);
            hvx_vec_store_a(&d0[nvec], nloe * 4, NORM_MUL_F32(Q6_V_vand_QV(bmask, s0[nvec]), sc0));
            hvx_vec_store_a(&d1[nvec], nloe * 4, NORM_MUL_F32(Q6_V_vand_QV(bmask, s1[nvec]), sc1));
            hvx_vec_store_a(&d2[nvec], nloe * 4, NORM_MUL_F32(Q6_V_vand_QV(bmask, s2[nvec]), sc2));
            hvx_vec_store_a(&d3[nvec], nloe * 4, NORM_MUL_F32(Q6_V_vand_QV(bmask, s3[nvec]), sc3));
        }
    }
    for (; ir < num_rows; ir++) {
        hvx_fast_rms_norm_f32(src + ir * src_stride, dst + ir * dst_stride, num_elems, epsilon, scale);
    }
}

static __attribute__((noinline, unused)) void hvx_fast_rms_norm_mul_f32_rows(
        const uint8_t * restrict src,
        const uint8_t * restrict weight,
        uint8_t * restrict dst,
        uint32_t num_rows,
        size_t   src_stride,
        size_t   weight_stride,
        size_t   dst_stride,
        int      num_elems,
        float    epsilon,
        float    scale) {
    const int        nvec    = num_elems / VLEN_FP32;
    const int        nloe    = num_elems % VLEN_FP32;
    const HVX_Vector inv_n_v = hvx_vec_splat_f32(1.0f / (float) num_elems);
    const HVX_Vector eps_v   = hvx_vec_splat_f32(epsilon);
    const HVX_Vector scale_v = hvx_vec_splat_f32(scale);

    uint32_t ir = 0;
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (; ir + 3u < num_rows; ir += 4u) {
        const HVX_Vector * restrict s0 = (const HVX_Vector *) (src + (ir + 0u) * src_stride);
        const HVX_Vector * restrict s1 = (const HVX_Vector *) (src + (ir + 1u) * src_stride);
        const HVX_Vector * restrict s2 = (const HVX_Vector *) (src + (ir + 2u) * src_stride);
        const HVX_Vector * restrict s3 = (const HVX_Vector *) (src + (ir + 3u) * src_stride);
        HVX_Vector * restrict d0       = (HVX_Vector *) (dst + (ir + 0u) * dst_stride);
        HVX_Vector * restrict d1       = (HVX_Vector *) (dst + (ir + 1u) * dst_stride);
        HVX_Vector * restrict d2       = (HVX_Vector *) (dst + (ir + 2u) * dst_stride);
        HVX_Vector * restrict d3       = (HVX_Vector *) (dst + (ir + 3u) * dst_stride);

        HVX_Vector_x4 sq4 = { .v = {
            hvx_norm_sum_sq_f32(s0, nvec, nloe),
            hvx_norm_sum_sq_f32(s1, nvec, nloe),
            hvx_norm_sum_sq_f32(s2, nvec, nloe),
            hvx_norm_sum_sq_f32(s3, nvec, nloe),
        } };
        const HVX_Vector sum4     = hvx_vec_reduce_sum_f32x4(sq4);
        const HVX_Vector mean_eps = NORM_ADD_F32(NORM_MUL_F32(sum4, inv_n_v), eps_v);
        HVX_Vector       rsq4     = hvx_vec_rsqrt_f32(mean_eps);
        if (scale != 0.0f) {
            rsq4 = NORM_MUL_F32(rsq4, scale_v);
        }
        HVX_Vector sc0, sc1, sc2, sc3;
        hvx_norm_broadcast4_f32(rsq4, &sc0, &sc1, &sc2, &sc3);

        if (weight_stride == 0) {
            const HVX_Vector * restrict vw = (const HVX_Vector *) weight;
#if defined(__clang__)
            #pragma clang loop unroll(disable)
#endif
            for (int i = 0; i < nvec; i++) {
                const HVX_Vector w = vw[i];
                d0[i] = NORM_MUL_F32(NORM_MUL_F32(s0[i], sc0), w);
                d1[i] = NORM_MUL_F32(NORM_MUL_F32(s1[i], sc1), w);
                d2[i] = NORM_MUL_F32(NORM_MUL_F32(s2[i], sc2), w);
                d3[i] = NORM_MUL_F32(NORM_MUL_F32(s3[i], sc3), w);
            }
            if (nloe > 0) {
                const HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * 4);
                const HVX_Vector     w     = vw[nvec];
                hvx_vec_store_a(&d0[nvec], nloe * 4, NORM_MUL_F32(NORM_MUL_F32(Q6_V_vand_QV(bmask, s0[nvec]), sc0), w));
                hvx_vec_store_a(&d1[nvec], nloe * 4, NORM_MUL_F32(NORM_MUL_F32(Q6_V_vand_QV(bmask, s1[nvec]), sc1), w));
                hvx_vec_store_a(&d2[nvec], nloe * 4, NORM_MUL_F32(NORM_MUL_F32(Q6_V_vand_QV(bmask, s2[nvec]), sc2), w));
                hvx_vec_store_a(&d3[nvec], nloe * 4, NORM_MUL_F32(NORM_MUL_F32(Q6_V_vand_QV(bmask, s3[nvec]), sc3), w));
            }
        } else {
            const HVX_Vector * restrict w0 = (const HVX_Vector *) (weight + (ir + 0u) * weight_stride);
            const HVX_Vector * restrict w1 = (const HVX_Vector *) (weight + (ir + 1u) * weight_stride);
            const HVX_Vector * restrict w2 = (const HVX_Vector *) (weight + (ir + 2u) * weight_stride);
            const HVX_Vector * restrict w3 = (const HVX_Vector *) (weight + (ir + 3u) * weight_stride);
#if defined(__clang__)
            #pragma clang loop unroll(disable)
#endif
            for (int i = 0; i < nvec; i++) {
                d0[i] = NORM_MUL_F32(NORM_MUL_F32(s0[i], sc0), w0[i]);
                d1[i] = NORM_MUL_F32(NORM_MUL_F32(s1[i], sc1), w1[i]);
                d2[i] = NORM_MUL_F32(NORM_MUL_F32(s2[i], sc2), w2[i]);
                d3[i] = NORM_MUL_F32(NORM_MUL_F32(s3[i], sc3), w3[i]);
            }
            if (nloe > 0) {
                const HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * 4);
                hvx_vec_store_a(&d0[nvec], nloe * 4, NORM_MUL_F32(NORM_MUL_F32(Q6_V_vand_QV(bmask, s0[nvec]), sc0), w0[nvec]));
                hvx_vec_store_a(&d1[nvec], nloe * 4, NORM_MUL_F32(NORM_MUL_F32(Q6_V_vand_QV(bmask, s1[nvec]), sc1), w1[nvec]));
                hvx_vec_store_a(&d2[nvec], nloe * 4, NORM_MUL_F32(NORM_MUL_F32(Q6_V_vand_QV(bmask, s2[nvec]), sc2), w2[nvec]));
                hvx_vec_store_a(&d3[nvec], nloe * 4, NORM_MUL_F32(NORM_MUL_F32(Q6_V_vand_QV(bmask, s3[nvec]), sc3), w3[nvec]));
            }
        }
    }
    for (; ir < num_rows; ir++) {
        hvx_fast_rms_norm_mul_f32(
            src + ir * src_stride, weight + ir * weight_stride, dst + ir * dst_stride, num_elems, epsilon, scale);
    }
}

static __attribute__((noinline, unused)) void hvx_fast_rms_norm_mul_f32_inplace_rows(
        uint8_t * rows,
        const uint8_t * restrict weight,
        uint32_t num_rows,
        size_t   row_stride,
        int      num_elems,
        float    epsilon,
        float    scale) {
    const int                    nvec    = num_elems / VLEN_FP32;
    const int                    nloe    = num_elems % VLEN_FP32;
    const HVX_Vector * restrict  vw      = (const HVX_Vector *) weight;
    const HVX_Vector             inv_n_v = hvx_vec_splat_f32(1.0f / (float) num_elems);
    const HVX_Vector             eps_v   = hvx_vec_splat_f32(epsilon);
    const HVX_Vector             scale_v = hvx_vec_splat_f32(scale);

    uint32_t ir = 0;
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (; ir + 3u < num_rows; ir += 4u) {
        HVX_Vector * r0 = (HVX_Vector *) (rows + (ir + 0u) * row_stride);
        HVX_Vector * r1 = (HVX_Vector *) (rows + (ir + 1u) * row_stride);
        HVX_Vector * r2 = (HVX_Vector *) (rows + (ir + 2u) * row_stride);
        HVX_Vector * r3 = (HVX_Vector *) (rows + (ir + 3u) * row_stride);

        HVX_Vector_x4 sq4 = { .v = {
            hvx_norm_sum_sq_f32(r0, nvec, nloe),
            hvx_norm_sum_sq_f32(r1, nvec, nloe),
            hvx_norm_sum_sq_f32(r2, nvec, nloe),
            hvx_norm_sum_sq_f32(r3, nvec, nloe),
        } };
        const HVX_Vector sum4     = hvx_vec_reduce_sum_f32x4(sq4);
        const HVX_Vector mean_eps = NORM_ADD_F32(NORM_MUL_F32(sum4, inv_n_v), eps_v);
        HVX_Vector       rsq4     = hvx_vec_rsqrt_f32(mean_eps);
        if (scale != 0.0f) {
            rsq4 = NORM_MUL_F32(rsq4, scale_v);
        }
        HVX_Vector sc0, sc1, sc2, sc3;
        hvx_norm_broadcast4_f32(rsq4, &sc0, &sc1, &sc2, &sc3);

#if defined(__clang__)
        #pragma clang loop unroll(disable)
#endif
        for (int i = 0; i < nvec; i++) {
            const HVX_Vector w = vw[i];
            r0[i] = NORM_MUL_F32(NORM_MUL_F32(r0[i], sc0), w);
            r1[i] = NORM_MUL_F32(NORM_MUL_F32(r1[i], sc1), w);
            r2[i] = NORM_MUL_F32(NORM_MUL_F32(r2[i], sc2), w);
            r3[i] = NORM_MUL_F32(NORM_MUL_F32(r3[i], sc3), w);
        }
        if (nloe > 0) {
            const HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * 4);
            const HVX_Vector     w     = vw[nvec];
            hvx_vec_store_a(&r0[nvec], nloe * 4, NORM_MUL_F32(NORM_MUL_F32(Q6_V_vand_QV(bmask, r0[nvec]), sc0), w));
            hvx_vec_store_a(&r1[nvec], nloe * 4, NORM_MUL_F32(NORM_MUL_F32(Q6_V_vand_QV(bmask, r1[nvec]), sc1), w));
            hvx_vec_store_a(&r2[nvec], nloe * 4, NORM_MUL_F32(NORM_MUL_F32(Q6_V_vand_QV(bmask, r2[nvec]), sc2), w));
            hvx_vec_store_a(&r3[nvec], nloe * 4, NORM_MUL_F32(NORM_MUL_F32(Q6_V_vand_QV(bmask, r3[nvec]), sc3), w));
        }
    }
    for (; ir < num_rows; ir++) {
        hvx_fast_rms_norm_mul_f32_inplace(rows + ir * row_stride, weight, num_elems, epsilon, scale);
    }
}

static __attribute__((noinline, unused)) void hvx_fast_rms_norm_mul_add_f32_rows(
        const uint8_t * restrict src,
        const uint8_t * restrict weight,
        const uint8_t * restrict add,
        uint8_t * restrict dst,
        uint32_t num_rows,
        size_t   src_stride,
        size_t   add_stride,
        size_t   dst_stride,
        int      num_elems,
        float    epsilon,
        float    scale) {
    const int                   nvec    = num_elems / VLEN_FP32;
    const int                   nloe    = num_elems % VLEN_FP32;
    const HVX_Vector * restrict vw      = (const HVX_Vector *) weight;
    const HVX_Vector            inv_n_v = hvx_vec_splat_f32(1.0f / (float) num_elems);
    const HVX_Vector            eps_v   = hvx_vec_splat_f32(epsilon);
    const HVX_Vector            scale_v = hvx_vec_splat_f32(scale);

    uint32_t ir = 0;
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (; ir + 3u < num_rows; ir += 4u) {
        const HVX_Vector * restrict s0 = (const HVX_Vector *) (src + (ir + 0u) * src_stride);
        const HVX_Vector * restrict s1 = (const HVX_Vector *) (src + (ir + 1u) * src_stride);
        const HVX_Vector * restrict s2 = (const HVX_Vector *) (src + (ir + 2u) * src_stride);
        const HVX_Vector * restrict s3 = (const HVX_Vector *) (src + (ir + 3u) * src_stride);
        const HVX_Vector * restrict a0 = (const HVX_Vector *) (add + (ir + 0u) * add_stride);
        const HVX_Vector * restrict a1 = (const HVX_Vector *) (add + (ir + 1u) * add_stride);
        const HVX_Vector * restrict a2 = (const HVX_Vector *) (add + (ir + 2u) * add_stride);
        const HVX_Vector * restrict a3 = (const HVX_Vector *) (add + (ir + 3u) * add_stride);
        HVX_Vector * restrict d0       = (HVX_Vector *) (dst + (ir + 0u) * dst_stride);
        HVX_Vector * restrict d1       = (HVX_Vector *) (dst + (ir + 1u) * dst_stride);
        HVX_Vector * restrict d2       = (HVX_Vector *) (dst + (ir + 2u) * dst_stride);
        HVX_Vector * restrict d3       = (HVX_Vector *) (dst + (ir + 3u) * dst_stride);

        HVX_Vector_x4 sq4 = { .v = {
            hvx_norm_sum_sq_f32(s0, nvec, nloe),
            hvx_norm_sum_sq_f32(s1, nvec, nloe),
            hvx_norm_sum_sq_f32(s2, nvec, nloe),
            hvx_norm_sum_sq_f32(s3, nvec, nloe),
        } };
        const HVX_Vector sum4     = hvx_vec_reduce_sum_f32x4(sq4);
        const HVX_Vector mean_eps = NORM_ADD_F32(NORM_MUL_F32(sum4, inv_n_v), eps_v);
        HVX_Vector       rsq4     = hvx_vec_rsqrt_f32(mean_eps);
        if (scale != 0.0f) {
            rsq4 = NORM_MUL_F32(rsq4, scale_v);
        }
        HVX_Vector sc0, sc1, sc2, sc3;
        hvx_norm_broadcast4_f32(rsq4, &sc0, &sc1, &sc2, &sc3);

#if defined(__clang__)
        #pragma clang loop unroll(disable)
#endif
        for (int i = 0; i < nvec; i++) {
            const HVX_Vector w = vw[i];
            d0[i] = NORM_ADD_F32(NORM_MUL_F32(NORM_MUL_F32(s0[i], sc0), w), a0[i]);
            d1[i] = NORM_ADD_F32(NORM_MUL_F32(NORM_MUL_F32(s1[i], sc1), w), a1[i]);
            d2[i] = NORM_ADD_F32(NORM_MUL_F32(NORM_MUL_F32(s2[i], sc2), w), a2[i]);
            d3[i] = NORM_ADD_F32(NORM_MUL_F32(NORM_MUL_F32(s3[i], sc3), w), a3[i]);
        }
        if (nloe > 0) {
            const HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * 4);
            const HVX_Vector     w     = vw[nvec];
            hvx_vec_store_a(&d0[nvec], nloe * 4,
                NORM_ADD_F32(NORM_MUL_F32(NORM_MUL_F32(Q6_V_vand_QV(bmask, s0[nvec]), sc0), w), a0[nvec]));
            hvx_vec_store_a(&d1[nvec], nloe * 4,
                NORM_ADD_F32(NORM_MUL_F32(NORM_MUL_F32(Q6_V_vand_QV(bmask, s1[nvec]), sc1), w), a1[nvec]));
            hvx_vec_store_a(&d2[nvec], nloe * 4,
                NORM_ADD_F32(NORM_MUL_F32(NORM_MUL_F32(Q6_V_vand_QV(bmask, s2[nvec]), sc2), w), a2[nvec]));
            hvx_vec_store_a(&d3[nvec], nloe * 4,
                NORM_ADD_F32(NORM_MUL_F32(NORM_MUL_F32(Q6_V_vand_QV(bmask, s3[nvec]), sc3), w), a3[nvec]));
        }
    }
    for (; ir < num_rows; ir++) {
        hvx_fast_rms_norm_mul_add_f32(
            src + ir * src_stride, weight, add + ir * add_stride, dst + ir * dst_stride, num_elems, epsilon, scale);
    }
}

static __attribute__((noinline, unused)) void hvx_fast_norm_f32_rows(
        const uint8_t * restrict src,
        uint8_t * restrict dst,
        uint32_t num_rows,
        size_t   src_stride,
        size_t   dst_stride,
        int      num_elems,
        float    epsilon) {
    const int        nvec    = num_elems / VLEN_FP32;
    const int        nloe    = num_elems % VLEN_FP32;
    const HVX_Vector inv_n_v = hvx_vec_splat_f32(1.0f / (float) num_elems);
    const HVX_Vector eps_v   = hvx_vec_splat_f32(epsilon);

    uint32_t ir = 0;
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (; ir + 3u < num_rows; ir += 4u) {
        const HVX_Vector * restrict s0 = (const HVX_Vector *) (src + (ir + 0u) * src_stride);
        const HVX_Vector * restrict s1 = (const HVX_Vector *) (src + (ir + 1u) * src_stride);
        const HVX_Vector * restrict s2 = (const HVX_Vector *) (src + (ir + 2u) * src_stride);
        const HVX_Vector * restrict s3 = (const HVX_Vector *) (src + (ir + 3u) * src_stride);
        HVX_Vector * restrict d0       = (HVX_Vector *) (dst + (ir + 0u) * dst_stride);
        HVX_Vector * restrict d1       = (HVX_Vector *) (dst + (ir + 1u) * dst_stride);
        HVX_Vector * restrict d2       = (HVX_Vector *) (dst + (ir + 2u) * dst_stride);
        HVX_Vector * restrict d3       = (HVX_Vector *) (dst + (ir + 3u) * dst_stride);

        HVX_Vector_x4 sq4, sx4;
        hvx_norm_sum_sq_x_f32(s0, nvec, nloe, &sq4.v[0], &sx4.v[0]);
        hvx_norm_sum_sq_x_f32(s1, nvec, nloe, &sq4.v[1], &sx4.v[1]);
        hvx_norm_sum_sq_x_f32(s2, nvec, nloe, &sq4.v[2], &sx4.v[2]);
        hvx_norm_sum_sq_x_f32(s3, nvec, nloe, &sq4.v[3], &sx4.v[3]);

        const HVX_Vector sum_sq4  = hvx_vec_reduce_sum_f32x4(sq4);
        const HVX_Vector sum_x4   = hvx_vec_reduce_sum_f32x4(sx4);
        const HVX_Vector mean_sq4 = NORM_MUL_F32(sum_sq4, inv_n_v);
        const HVX_Vector mean_x4  = NORM_MUL_F32(sum_x4,  inv_n_v);
        const HVX_Vector var4     = Q6_Vsf_vmax_VsfVsf(
            NORM_SUB_F32(mean_sq4, NORM_MUL_F32(mean_x4, mean_x4)), Q6_V_vzero());
        const HVX_Vector rsq4     = hvx_vec_rsqrt_f32(NORM_ADD_F32(var4, eps_v));

        HVX_Vector sc0, sc1, sc2, sc3;
        HVX_Vector mn0, mn1, mn2, mn3;
        hvx_norm_broadcast4_f32(rsq4,    &sc0, &sc1, &sc2, &sc3);
        hvx_norm_broadcast4_f32(mean_x4, &mn0, &mn1, &mn2, &mn3);

#if defined(__clang__)
        #pragma clang loop unroll(disable)
#endif
        for (int i = 0; i < nvec; i++) {
            d0[i] = NORM_MUL_F32(NORM_SUB_F32(s0[i], mn0), sc0);
            d1[i] = NORM_MUL_F32(NORM_SUB_F32(s1[i], mn1), sc1);
            d2[i] = NORM_MUL_F32(NORM_SUB_F32(s2[i], mn2), sc2);
            d3[i] = NORM_MUL_F32(NORM_SUB_F32(s3[i], mn3), sc3);
        }
        if (nloe > 0) {
            const HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * 4);
            hvx_vec_store_a(&d0[nvec], nloe * 4, NORM_MUL_F32(NORM_SUB_F32(Q6_V_vand_QV(bmask, s0[nvec]), mn0), sc0));
            hvx_vec_store_a(&d1[nvec], nloe * 4, NORM_MUL_F32(NORM_SUB_F32(Q6_V_vand_QV(bmask, s1[nvec]), mn1), sc1));
            hvx_vec_store_a(&d2[nvec], nloe * 4, NORM_MUL_F32(NORM_SUB_F32(Q6_V_vand_QV(bmask, s2[nvec]), mn2), sc2));
            hvx_vec_store_a(&d3[nvec], nloe * 4, NORM_MUL_F32(NORM_SUB_F32(Q6_V_vand_QV(bmask, s3[nvec]), mn3), sc3));
        }
    }
    for (; ir < num_rows; ir++) {
        hvx_fast_norm_f32(src + ir * src_stride, dst + ir * dst_stride, num_elems, epsilon);
    }
}

static inline void hvx_fast_norm_mul_add_f32(const uint8_t * restrict src,
                                             const uint8_t * restrict weight,
                                             const uint8_t * restrict bias,
                                             uint8_t * restrict dst,
                                             const int num_elems,
                                             float     epsilon) {
    const HVX_Vector * restrict v_src    = (const HVX_Vector *) src;
    const HVX_Vector * restrict v_weight = (const HVX_Vector *) weight;
    const HVX_Vector * restrict v_bias   = (const HVX_Vector *) bias;
    HVX_Vector * restrict v_dst          = (HVX_Vector *) dst;

    const int nvec = num_elems / VLEN_FP32;
    const int nloe = num_elems % VLEN_FP32;

    HVX_Vector sq_v, sx_v;
    hvx_norm_sum_sq_x_f32(v_src, nvec, nloe, &sq_v, &sx_v);

    const HVX_Vector sum_sq_v  = hvx_vec_reduce_sum_f32(sq_v);
    const HVX_Vector sum_x_v   = hvx_vec_reduce_sum_f32(sx_v);
    const HVX_Vector inv_n_v   = hvx_vec_splat_f32(1.0f / (float) num_elems);
    const HVX_Vector mean_sq_v = NORM_MUL_F32(sum_sq_v, inv_n_v);
    const HVX_Vector mean_x_v  = NORM_MUL_F32(sum_x_v,  inv_n_v);
    const HVX_Vector var_v     = Q6_Vsf_vmax_VsfVsf(
        NORM_SUB_F32(mean_sq_v, NORM_MUL_F32(mean_x_v, mean_x_v)), Q6_V_vzero());
    const HVX_Vector scale_v   = hvx_vec_rsqrt_f32(NORM_ADD_F32(var_v, hvx_vec_splat_f32(epsilon)));

    if (v_bias) {
        #pragma unroll(4)
        for (int i = 0; i < nvec; i++) {
            const HVX_Vector v_n = NORM_MUL_F32(NORM_SUB_F32(v_src[i], mean_x_v), scale_v);
            v_dst[i] = NORM_ADD_F32(NORM_MUL_F32(v_n, v_weight[i]), v_bias[i]);
        }
        if (nloe > 0) {
            const HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * 4);
            const HVX_Vector     v_n   = NORM_MUL_F32(
                NORM_SUB_F32(Q6_V_vand_QV(bmask, v_src[nvec]), mean_x_v), scale_v);
            hvx_vec_store_a(&v_dst[nvec], nloe * 4, NORM_ADD_F32(NORM_MUL_F32(v_n, v_weight[nvec]), v_bias[nvec]));
        }
    } else {
        #pragma unroll(4)
        for (int i = 0; i < nvec; i++) {
            const HVX_Vector v_n = NORM_MUL_F32(NORM_SUB_F32(v_src[i], mean_x_v), scale_v);
            v_dst[i] = NORM_MUL_F32(v_n, v_weight[i]);
        }
        if (nloe > 0) {
            const HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * 4);
            const HVX_Vector     v_n   = NORM_MUL_F32(
                NORM_SUB_F32(Q6_V_vand_QV(bmask, v_src[nvec]), mean_x_v), scale_v);
            hvx_vec_store_a(&v_dst[nvec], nloe * 4, NORM_MUL_F32(v_n, v_weight[nvec]));
        }
    }
}

static __attribute__((noinline, unused)) void hvx_fast_norm_mul_f32_rows(
        const uint8_t * restrict src,
        const uint8_t * restrict weight,
        uint8_t * restrict dst,
        uint32_t num_rows,
        size_t   src_stride,
        size_t   dst_stride,
        int      num_elems,
        float    epsilon) {
    const int        nvec    = num_elems / VLEN_FP32;
    const int        nloe    = num_elems % VLEN_FP32;
    const HVX_Vector inv_n_v = hvx_vec_splat_f32(1.0f / (float) num_elems);
    const HVX_Vector eps_v   = hvx_vec_splat_f32(epsilon);
    const HVX_Vector * restrict vw = (const HVX_Vector *) weight;

    uint32_t ir = 0;
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (; ir + 3u < num_rows; ir += 4u) {
        const HVX_Vector * restrict s0 = (const HVX_Vector *) (src + (ir + 0u) * src_stride);
        const HVX_Vector * restrict s1 = (const HVX_Vector *) (src + (ir + 1u) * src_stride);
        const HVX_Vector * restrict s2 = (const HVX_Vector *) (src + (ir + 2u) * src_stride);
        const HVX_Vector * restrict s3 = (const HVX_Vector *) (src + (ir + 3u) * src_stride);
        HVX_Vector * restrict d0       = (HVX_Vector *) (dst + (ir + 0u) * dst_stride);
        HVX_Vector * restrict d1       = (HVX_Vector *) (dst + (ir + 1u) * dst_stride);
        HVX_Vector * restrict d2       = (HVX_Vector *) (dst + (ir + 2u) * dst_stride);
        HVX_Vector * restrict d3       = (HVX_Vector *) (dst + (ir + 3u) * dst_stride);

        HVX_Vector_x4 sq4, sx4;
        hvx_norm_sum_sq_x_f32(s0, nvec, nloe, &sq4.v[0], &sx4.v[0]);
        hvx_norm_sum_sq_x_f32(s1, nvec, nloe, &sq4.v[1], &sx4.v[1]);
        hvx_norm_sum_sq_x_f32(s2, nvec, nloe, &sq4.v[2], &sx4.v[2]);
        hvx_norm_sum_sq_x_f32(s3, nvec, nloe, &sq4.v[3], &sx4.v[3]);

        const HVX_Vector sum_sq4  = hvx_vec_reduce_sum_f32x4(sq4);
        const HVX_Vector sum_x4   = hvx_vec_reduce_sum_f32x4(sx4);
        const HVX_Vector mean_sq4 = NORM_MUL_F32(sum_sq4, inv_n_v);
        const HVX_Vector mean_x4  = NORM_MUL_F32(sum_x4,  inv_n_v);
        const HVX_Vector var4     = Q6_Vsf_vmax_VsfVsf(
            NORM_SUB_F32(mean_sq4, NORM_MUL_F32(mean_x4, mean_x4)), Q6_V_vzero());
        const HVX_Vector rsq4     = hvx_vec_rsqrt_f32(NORM_ADD_F32(var4, eps_v));

        HVX_Vector sc0, sc1, sc2, sc3;
        HVX_Vector mn0, mn1, mn2, mn3;
        hvx_norm_broadcast4_f32(rsq4,    &sc0, &sc1, &sc2, &sc3);
        hvx_norm_broadcast4_f32(mean_x4, &mn0, &mn1, &mn2, &mn3);

#if defined(__clang__)
        #pragma clang loop unroll(disable)
#endif
        for (int i = 0; i < nvec; i++) {
            const HVX_Vector w = vw[i];
            d0[i] = NORM_MUL_F32(NORM_MUL_F32(NORM_SUB_F32(s0[i], mn0), sc0), w);
            d1[i] = NORM_MUL_F32(NORM_MUL_F32(NORM_SUB_F32(s1[i], mn1), sc1), w);
            d2[i] = NORM_MUL_F32(NORM_MUL_F32(NORM_SUB_F32(s2[i], mn2), sc2), w);
            d3[i] = NORM_MUL_F32(NORM_MUL_F32(NORM_SUB_F32(s3[i], mn3), sc3), w);
        }
        if (nloe > 0) {
            const HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * 4);
            const HVX_Vector     w     = vw[nvec];
            hvx_vec_store_a(&d0[nvec], nloe * 4,
                NORM_MUL_F32(NORM_MUL_F32(NORM_SUB_F32(Q6_V_vand_QV(bmask, s0[nvec]), mn0), sc0), w));
            hvx_vec_store_a(&d1[nvec], nloe * 4,
                NORM_MUL_F32(NORM_MUL_F32(NORM_SUB_F32(Q6_V_vand_QV(bmask, s1[nvec]), mn1), sc1), w));
            hvx_vec_store_a(&d2[nvec], nloe * 4,
                NORM_MUL_F32(NORM_MUL_F32(NORM_SUB_F32(Q6_V_vand_QV(bmask, s2[nvec]), mn2), sc2), w));
            hvx_vec_store_a(&d3[nvec], nloe * 4,
                NORM_MUL_F32(NORM_MUL_F32(NORM_SUB_F32(Q6_V_vand_QV(bmask, s3[nvec]), mn3), sc3), w));
        }
    }
    for (; ir < num_rows; ir++) {
        hvx_fast_norm_mul_add_f32(
            src + ir * src_stride, weight, NULL, dst + ir * dst_stride, num_elems, epsilon);
    }
}

static __attribute__((noinline, unused)) void hvx_fast_norm_mul_add_f32_rows(
        const uint8_t * restrict src,
        const uint8_t * restrict weight,
        const uint8_t * restrict bias,
        uint8_t * restrict dst,
        uint32_t num_rows,
        size_t   src_stride,
        size_t   dst_stride,
        int      num_elems,
        float    epsilon) {
    const int        nvec    = num_elems / VLEN_FP32;
    const int        nloe    = num_elems % VLEN_FP32;
    const HVX_Vector inv_n_v = hvx_vec_splat_f32(1.0f / (float) num_elems);
    const HVX_Vector eps_v   = hvx_vec_splat_f32(epsilon);
    const HVX_Vector * restrict vw = (const HVX_Vector *) weight;
    const HVX_Vector * restrict vb = (const HVX_Vector *) bias;

    uint32_t ir = 0;
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (; ir + 3u < num_rows; ir += 4u) {
        const HVX_Vector * restrict s0 = (const HVX_Vector *) (src + (ir + 0u) * src_stride);
        const HVX_Vector * restrict s1 = (const HVX_Vector *) (src + (ir + 1u) * src_stride);
        const HVX_Vector * restrict s2 = (const HVX_Vector *) (src + (ir + 2u) * src_stride);
        const HVX_Vector * restrict s3 = (const HVX_Vector *) (src + (ir + 3u) * src_stride);
        HVX_Vector * restrict d0       = (HVX_Vector *) (dst + (ir + 0u) * dst_stride);
        HVX_Vector * restrict d1       = (HVX_Vector *) (dst + (ir + 1u) * dst_stride);
        HVX_Vector * restrict d2       = (HVX_Vector *) (dst + (ir + 2u) * dst_stride);
        HVX_Vector * restrict d3       = (HVX_Vector *) (dst + (ir + 3u) * dst_stride);

        HVX_Vector_x4 sq4, sx4;
        hvx_norm_sum_sq_x_f32(s0, nvec, nloe, &sq4.v[0], &sx4.v[0]);
        hvx_norm_sum_sq_x_f32(s1, nvec, nloe, &sq4.v[1], &sx4.v[1]);
        hvx_norm_sum_sq_x_f32(s2, nvec, nloe, &sq4.v[2], &sx4.v[2]);
        hvx_norm_sum_sq_x_f32(s3, nvec, nloe, &sq4.v[3], &sx4.v[3]);

        const HVX_Vector sum_sq4  = hvx_vec_reduce_sum_f32x4(sq4);
        const HVX_Vector sum_x4   = hvx_vec_reduce_sum_f32x4(sx4);
        const HVX_Vector mean_sq4 = NORM_MUL_F32(sum_sq4, inv_n_v);
        const HVX_Vector mean_x4  = NORM_MUL_F32(sum_x4,  inv_n_v);
        const HVX_Vector var4     = Q6_Vsf_vmax_VsfVsf(
            NORM_SUB_F32(mean_sq4, NORM_MUL_F32(mean_x4, mean_x4)), Q6_V_vzero());
        const HVX_Vector rsq4     = hvx_vec_rsqrt_f32(NORM_ADD_F32(var4, eps_v));

        HVX_Vector sc0, sc1, sc2, sc3;
        HVX_Vector mn0, mn1, mn2, mn3;
        hvx_norm_broadcast4_f32(rsq4,    &sc0, &sc1, &sc2, &sc3);
        hvx_norm_broadcast4_f32(mean_x4, &mn0, &mn1, &mn2, &mn3);

#if defined(__clang__)
        #pragma clang loop unroll(disable)
#endif
        for (int i = 0; i < nvec; i++) {
            const HVX_Vector w = vw[i];
            const HVX_Vector b = vb[i];
            d0[i] = NORM_ADD_F32(NORM_MUL_F32(NORM_MUL_F32(NORM_SUB_F32(s0[i], mn0), sc0), w), b);
            d1[i] = NORM_ADD_F32(NORM_MUL_F32(NORM_MUL_F32(NORM_SUB_F32(s1[i], mn1), sc1), w), b);
            d2[i] = NORM_ADD_F32(NORM_MUL_F32(NORM_MUL_F32(NORM_SUB_F32(s2[i], mn2), sc2), w), b);
            d3[i] = NORM_ADD_F32(NORM_MUL_F32(NORM_MUL_F32(NORM_SUB_F32(s3[i], mn3), sc3), w), b);
        }
        if (nloe > 0) {
            const HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * 4);
            const HVX_Vector     w     = vw[nvec];
            const HVX_Vector     b     = vb[nvec];
            hvx_vec_store_a(&d0[nvec], nloe * 4,
                NORM_ADD_F32(NORM_MUL_F32(NORM_MUL_F32(NORM_SUB_F32(Q6_V_vand_QV(bmask, s0[nvec]), mn0), sc0), w), b));
            hvx_vec_store_a(&d1[nvec], nloe * 4,
                NORM_ADD_F32(NORM_MUL_F32(NORM_MUL_F32(NORM_SUB_F32(Q6_V_vand_QV(bmask, s1[nvec]), mn1), sc1), w), b));
            hvx_vec_store_a(&d2[nvec], nloe * 4,
                NORM_ADD_F32(NORM_MUL_F32(NORM_MUL_F32(NORM_SUB_F32(Q6_V_vand_QV(bmask, s2[nvec]), mn2), sc2), w), b));
            hvx_vec_store_a(&d3[nvec], nloe * 4,
                NORM_ADD_F32(NORM_MUL_F32(NORM_MUL_F32(NORM_SUB_F32(Q6_V_vand_QV(bmask, s3[nvec]), mn3), sc3), w), b));
        }
    }
    for (; ir < num_rows; ir++) {
        hvx_fast_norm_mul_add_f32(
            src + ir * src_stride, weight, bias, dst + ir * dst_stride, num_elems, epsilon);
    }
}

// Compute sum[i] = a[i] + b[i] while accumulating sum(s^2) and sum(s) per FP32 lane in one pass.
static inline void hvx_norm_add_sum_sq_x_f32(
        const HVX_Vector * restrict va,
        const HVX_Vector * restrict vb,
        HVX_Vector * restrict       vs,
        int nvec, int nloe,
        HVX_Vector * out_sq, HVX_Vector * out_x) {
    HVX_Vector sq0 = Q6_V_vzero();
    HVX_Vector sx0 = Q6_V_vzero();
    HVX_Vector sq1 = Q6_V_vzero();
    HVX_Vector sx1 = Q6_V_vzero();
    int i = 0;
    for (; i + 1 < nvec; i += 2) {
        const HVX_Vector s0 = NORM_ADD_F32(va[i + 0], vb[i + 0]);
        const HVX_Vector s1 = NORM_ADD_F32(va[i + 1], vb[i + 1]);
        vs[i + 0] = s0;
        vs[i + 1] = s1;
        sq0 = Q6_Vqf32_vadd_Vqf32Vqf32(sq0, Q6_Vqf32_vmpy_VsfVsf(s0, s0));
        sx0 = Q6_Vqf32_vadd_Vqf32Vsf(sx0, s0);
        sq1 = Q6_Vqf32_vadd_Vqf32Vqf32(sq1, Q6_Vqf32_vmpy_VsfVsf(s1, s1));
        sx1 = Q6_Vqf32_vadd_Vqf32Vsf(sx1, s1);
    }
    if (i < nvec) {
        const HVX_Vector s0 = NORM_ADD_F32(va[i], vb[i]);
        vs[i] = s0;
        sq0 = Q6_Vqf32_vadd_Vqf32Vqf32(sq0, Q6_Vqf32_vmpy_VsfVsf(s0, s0));
        sx0 = Q6_Vqf32_vadd_Vqf32Vsf(sx0, s0);
    }
    if (nloe > 0) {
        const HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * 4);
        const HVX_Vector     s0    = NORM_ADD_F32(va[nvec], vb[nvec]);
        hvx_vec_store_a(&vs[nvec], nloe * 4, s0);
        const HVX_Vector     sm    = Q6_V_vand_QV(bmask, s0);
        sq0 = Q6_Vqf32_vadd_Vqf32Vqf32(sq0, Q6_Vqf32_vmpy_VsfVsf(sm, sm));
        sx0 = Q6_Vqf32_vadd_Vqf32Vsf(sx0, sm);
    }
    *out_sq = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(sq0, sq1));
    *out_x  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(sx0, sx1));
}

// Single-pass dual-output residual add + affine LayerNorm:
//   dst_sum  = src_a + src_b
//   dst_norm = norm(dst_sum, epsilon) [* weight] [+ bias]
// 4-row batched (1 rsqrt per 4 rows, 0 HVX predicate spills).
static __attribute__((noinline, unused)) void hvx_fast_add_norm_affine_f32_rows(
        const uint8_t * restrict src_a,
        const uint8_t * restrict src_b,
        const uint8_t * restrict weight,
        const uint8_t * restrict bias,
        uint8_t * restrict       dst_sum,
        uint8_t * restrict       dst_norm,
        uint32_t num_rows,
        size_t   row_stride,
        int      num_elems,
        float    epsilon) {
    const int        nvec    = num_elems / VLEN_FP32;
    const int        nloe    = num_elems % VLEN_FP32;
    const HVX_Vector inv_n_v = hvx_vec_splat_f32(1.0f / (float) num_elems);
    const HVX_Vector eps_v   = hvx_vec_splat_f32(epsilon);
    const HVX_Vector * restrict vw = (const HVX_Vector *) weight;
    const HVX_Vector * restrict vb = (const HVX_Vector *) bias;

    uint32_t ir = 0;
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (; ir + 3u < num_rows; ir += 4u) {
        const HVX_Vector * restrict a0 = (const HVX_Vector *) (src_a    + (ir + 0u) * row_stride);
        const HVX_Vector * restrict a1 = (const HVX_Vector *) (src_a    + (ir + 1u) * row_stride);
        const HVX_Vector * restrict a2 = (const HVX_Vector *) (src_a    + (ir + 2u) * row_stride);
        const HVX_Vector * restrict a3 = (const HVX_Vector *) (src_a    + (ir + 3u) * row_stride);
        const HVX_Vector * restrict b0 = (const HVX_Vector *) (src_b    + (ir + 0u) * row_stride);
        const HVX_Vector * restrict b1 = (const HVX_Vector *) (src_b    + (ir + 1u) * row_stride);
        const HVX_Vector * restrict b2 = (const HVX_Vector *) (src_b    + (ir + 2u) * row_stride);
        const HVX_Vector * restrict b3 = (const HVX_Vector *) (src_b    + (ir + 3u) * row_stride);
        HVX_Vector * restrict       s0 = (HVX_Vector *)       (dst_sum  + (ir + 0u) * row_stride);
        HVX_Vector * restrict       s1 = (HVX_Vector *)       (dst_sum  + (ir + 1u) * row_stride);
        HVX_Vector * restrict       s2 = (HVX_Vector *)       (dst_sum  + (ir + 2u) * row_stride);
        HVX_Vector * restrict       s3 = (HVX_Vector *)       (dst_sum  + (ir + 3u) * row_stride);
        HVX_Vector * restrict       d0 = (HVX_Vector *)       (dst_norm + (ir + 0u) * row_stride);
        HVX_Vector * restrict       d1 = (HVX_Vector *)       (dst_norm + (ir + 1u) * row_stride);
        HVX_Vector * restrict       d2 = (HVX_Vector *)       (dst_norm + (ir + 2u) * row_stride);
        HVX_Vector * restrict       d3 = (HVX_Vector *)       (dst_norm + (ir + 3u) * row_stride);

        HVX_Vector_x4 sq4, sx4;
        hvx_norm_add_sum_sq_x_f32(a0, b0, s0, nvec, nloe, &sq4.v[0], &sx4.v[0]);
        hvx_norm_add_sum_sq_x_f32(a1, b1, s1, nvec, nloe, &sq4.v[1], &sx4.v[1]);
        hvx_norm_add_sum_sq_x_f32(a2, b2, s2, nvec, nloe, &sq4.v[2], &sx4.v[2]);
        hvx_norm_add_sum_sq_x_f32(a3, b3, s3, nvec, nloe, &sq4.v[3], &sx4.v[3]);

        const HVX_Vector sum_sq4  = hvx_vec_reduce_sum_f32x4(sq4);
        const HVX_Vector sum_x4   = hvx_vec_reduce_sum_f32x4(sx4);
        const HVX_Vector mean_sq4 = NORM_MUL_F32(sum_sq4, inv_n_v);
        const HVX_Vector mean_x4  = NORM_MUL_F32(sum_x4,  inv_n_v);
        const HVX_Vector var4     = Q6_Vsf_vmax_VsfVsf(
            NORM_SUB_F32(mean_sq4, NORM_MUL_F32(mean_x4, mean_x4)), Q6_V_vzero());
        const HVX_Vector rsq4     = hvx_vec_rsqrt_f32(NORM_ADD_F32(var4, eps_v));

        HVX_Vector sc0, sc1, sc2, sc3;
        HVX_Vector mn0, mn1, mn2, mn3;
        hvx_norm_broadcast4_f32(rsq4,    &sc0, &sc1, &sc2, &sc3);
        hvx_norm_broadcast4_f32(mean_x4, &mn0, &mn1, &mn2, &mn3);

        if (vw && vb) {
#if defined(__clang__)
            #pragma clang loop unroll(disable)
#endif
            for (int i = 0; i < nvec; i++) {
                const HVX_Vector w = vw[i];
                const HVX_Vector b = vb[i];
                d0[i] = NORM_ADD_F32(NORM_MUL_F32(NORM_MUL_F32(NORM_SUB_F32(s0[i], mn0), sc0), w), b);
                d1[i] = NORM_ADD_F32(NORM_MUL_F32(NORM_MUL_F32(NORM_SUB_F32(s1[i], mn1), sc1), w), b);
                d2[i] = NORM_ADD_F32(NORM_MUL_F32(NORM_MUL_F32(NORM_SUB_F32(s2[i], mn2), sc2), w), b);
                d3[i] = NORM_ADD_F32(NORM_MUL_F32(NORM_MUL_F32(NORM_SUB_F32(s3[i], mn3), sc3), w), b);
            }
            if (nloe > 0) {
                const HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * 4);
                const HVX_Vector     w     = vw[nvec];
                const HVX_Vector     b     = vb[nvec];
                hvx_vec_store_a(&d0[nvec], nloe * 4, NORM_ADD_F32(NORM_MUL_F32(NORM_MUL_F32(NORM_SUB_F32(Q6_V_vand_QV(bmask, s0[nvec]), mn0), sc0), w), b));
                hvx_vec_store_a(&d1[nvec], nloe * 4, NORM_ADD_F32(NORM_MUL_F32(NORM_MUL_F32(NORM_SUB_F32(Q6_V_vand_QV(bmask, s1[nvec]), mn1), sc1), w), b));
                hvx_vec_store_a(&d2[nvec], nloe * 4, NORM_ADD_F32(NORM_MUL_F32(NORM_MUL_F32(NORM_SUB_F32(Q6_V_vand_QV(bmask, s2[nvec]), mn2), sc2), w), b));
                hvx_vec_store_a(&d3[nvec], nloe * 4, NORM_ADD_F32(NORM_MUL_F32(NORM_MUL_F32(NORM_SUB_F32(Q6_V_vand_QV(bmask, s3[nvec]), mn3), sc3), w), b));
            }
        } else if (vw) {
#if defined(__clang__)
            #pragma clang loop unroll(disable)
#endif
            for (int i = 0; i < nvec; i++) {
                const HVX_Vector w = vw[i];
                d0[i] = NORM_MUL_F32(NORM_MUL_F32(NORM_SUB_F32(s0[i], mn0), sc0), w);
                d1[i] = NORM_MUL_F32(NORM_MUL_F32(NORM_SUB_F32(s1[i], mn1), sc1), w);
                d2[i] = NORM_MUL_F32(NORM_MUL_F32(NORM_SUB_F32(s2[i], mn2), sc2), w);
                d3[i] = NORM_MUL_F32(NORM_MUL_F32(NORM_SUB_F32(s3[i], mn3), sc3), w);
            }
            if (nloe > 0) {
                const HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * 4);
                const HVX_Vector     w     = vw[nvec];
                hvx_vec_store_a(&d0[nvec], nloe * 4, NORM_MUL_F32(NORM_MUL_F32(NORM_SUB_F32(Q6_V_vand_QV(bmask, s0[nvec]), mn0), sc0), w));
                hvx_vec_store_a(&d1[nvec], nloe * 4, NORM_MUL_F32(NORM_MUL_F32(NORM_SUB_F32(Q6_V_vand_QV(bmask, s1[nvec]), mn1), sc1), w));
                hvx_vec_store_a(&d2[nvec], nloe * 4, NORM_MUL_F32(NORM_MUL_F32(NORM_SUB_F32(Q6_V_vand_QV(bmask, s2[nvec]), mn2), sc2), w));
                hvx_vec_store_a(&d3[nvec], nloe * 4, NORM_MUL_F32(NORM_MUL_F32(NORM_SUB_F32(Q6_V_vand_QV(bmask, s3[nvec]), mn3), sc3), w));
            }
        } else {
#if defined(__clang__)
            #pragma clang loop unroll(disable)
#endif
            for (int i = 0; i < nvec; i++) {
                d0[i] = NORM_MUL_F32(NORM_SUB_F32(s0[i], mn0), sc0);
                d1[i] = NORM_MUL_F32(NORM_SUB_F32(s1[i], mn1), sc1);
                d2[i] = NORM_MUL_F32(NORM_SUB_F32(s2[i], mn2), sc2);
                d3[i] = NORM_MUL_F32(NORM_SUB_F32(s3[i], mn3), sc3);
            }
            if (nloe > 0) {
                const HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * 4);
                hvx_vec_store_a(&d0[nvec], nloe * 4, NORM_MUL_F32(NORM_SUB_F32(Q6_V_vand_QV(bmask, s0[nvec]), mn0), sc0));
                hvx_vec_store_a(&d1[nvec], nloe * 4, NORM_MUL_F32(NORM_SUB_F32(Q6_V_vand_QV(bmask, s1[nvec]), mn1), sc1));
                hvx_vec_store_a(&d2[nvec], nloe * 4, NORM_MUL_F32(NORM_SUB_F32(Q6_V_vand_QV(bmask, s2[nvec]), mn2), sc2));
                hvx_vec_store_a(&d3[nvec], nloe * 4, NORM_MUL_F32(NORM_SUB_F32(Q6_V_vand_QV(bmask, s3[nvec]), mn3), sc3));
            }
        }
    }
    for (; ir < num_rows; ir++) {
        const HVX_Vector * restrict va = (const HVX_Vector *) (src_a    + ir * row_stride);
        const HVX_Vector * restrict vb0 = (const HVX_Vector *) (src_b   + ir * row_stride);
        HVX_Vector * restrict       vs = (HVX_Vector *)       (dst_sum  + ir * row_stride);
        HVX_Vector * restrict       vd = (HVX_Vector *)       (dst_norm + ir * row_stride);
        HVX_Vector sq_v, sx_v;
        hvx_norm_add_sum_sq_x_f32(va, vb0, vs, nvec, nloe, &sq_v, &sx_v);
        const HVX_Vector mean_sq_v = NORM_MUL_F32(hvx_vec_reduce_sum_f32(sq_v), inv_n_v);
        const HVX_Vector mean_x_v  = NORM_MUL_F32(hvx_vec_reduce_sum_f32(sx_v), inv_n_v);
        const HVX_Vector var_v     = Q6_Vsf_vmax_VsfVsf(NORM_SUB_F32(mean_sq_v, NORM_MUL_F32(mean_x_v, mean_x_v)), Q6_V_vzero());
        const HVX_Vector scale_v   = hvx_vec_rsqrt_f32(NORM_ADD_F32(var_v, eps_v));
        for (int i = 0; i < nvec; i++) {
            HVX_Vector v_n = NORM_MUL_F32(NORM_SUB_F32(vs[i], mean_x_v), scale_v);
            if (vw) v_n = NORM_MUL_F32(v_n, vw[i]);
            if (vb) v_n = NORM_ADD_F32(v_n, vb[i]);
            vd[i] = v_n;
        }
        if (nloe > 0) {
            const HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * 4);
            HVX_Vector v_n = NORM_MUL_F32(NORM_SUB_F32(Q6_V_vand_QV(bmask, vs[nvec]), mean_x_v), scale_v);
            if (vw) v_n = NORM_MUL_F32(v_n, vw[nvec]);
            if (vb) v_n = NORM_ADD_F32(v_n, vb[nvec]);
            hvx_vec_store_a(&vd[nvec], nloe * 4, v_n);
        }
    }
}

// Drop restrict between src and dst (matching hvx_fast_l2_norm_f32) so in-place
// callers (src == dst) never hit restrict-aliasing UB under Full-LTO.
static __attribute__((noinline, unused)) void hvx_fast_l2_norm_f32_rows(
        const uint8_t * src,
        uint8_t * dst,
        uint32_t num_rows,
        size_t   src_stride,
        size_t   dst_stride,
        int      num_elems,
        float    epsilon) {
    const int nvec = num_elems / VLEN_FP32;
    const int nloe = num_elems % VLEN_FP32;

    uint32_t ir = 0;
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (; ir + 3u < num_rows; ir += 4u) {
        const HVX_Vector * s0 = (const HVX_Vector *) (src + (ir + 0u) * src_stride);
        const HVX_Vector * s1 = (const HVX_Vector *) (src + (ir + 1u) * src_stride);
        const HVX_Vector * s2 = (const HVX_Vector *) (src + (ir + 2u) * src_stride);
        const HVX_Vector * s3 = (const HVX_Vector *) (src + (ir + 3u) * src_stride);
        HVX_Vector * d0       = (HVX_Vector *) (dst + (ir + 0u) * dst_stride);
        HVX_Vector * d1       = (HVX_Vector *) (dst + (ir + 1u) * dst_stride);
        HVX_Vector * d2       = (HVX_Vector *) (dst + (ir + 2u) * dst_stride);
        HVX_Vector * d3       = (HVX_Vector *) (dst + (ir + 3u) * dst_stride);

        HVX_Vector_x4 sq4 = { .v = {
            hvx_norm_sum_sq_f32(s0, nvec, nloe),
            hvx_norm_sum_sq_f32(s1, nvec, nloe),
            hvx_norm_sum_sq_f32(s2, nvec, nloe),
            hvx_norm_sum_sq_f32(s3, nvec, nloe),
        } };
        const HVX_Vector sum4 = hvx_vec_reduce_sum_f32x4(sq4);
        const HVX_Vector rsq4 = hvx_norm_l2_scale_f32(sum4, epsilon);

        HVX_Vector sc0, sc1, sc2, sc3;
        hvx_norm_broadcast4_f32(rsq4, &sc0, &sc1, &sc2, &sc3);

#if defined(__clang__)
        #pragma clang loop unroll(disable)
#endif
        for (int i = 0; i < nvec; i++) {
            d0[i] = NORM_MUL_F32(s0[i], sc0);
            d1[i] = NORM_MUL_F32(s1[i], sc1);
            d2[i] = NORM_MUL_F32(s2[i], sc2);
            d3[i] = NORM_MUL_F32(s3[i], sc3);
        }
        if (nloe > 0) {
            const HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * 4);
            hvx_vec_store_a(&d0[nvec], nloe * 4, NORM_MUL_F32(Q6_V_vand_QV(bmask, s0[nvec]), sc0));
            hvx_vec_store_a(&d1[nvec], nloe * 4, NORM_MUL_F32(Q6_V_vand_QV(bmask, s1[nvec]), sc1));
            hvx_vec_store_a(&d2[nvec], nloe * 4, NORM_MUL_F32(Q6_V_vand_QV(bmask, s2[nvec]), sc2));
            hvx_vec_store_a(&d3[nvec], nloe * 4, NORM_MUL_F32(Q6_V_vand_QV(bmask, s3[nvec]), sc3));
        }
    }
    for (; ir < num_rows; ir++) {
        hvx_fast_l2_norm_f32(src + ir * src_stride, dst + ir * dst_stride, num_elems, epsilon);
    }
}

// ============================================================================
// F16 norm kernels: reduce and scale in f32 (via promote/narrow), matching the
// precision-preserving pattern used by the flash-attn f16 kernels.
// ============================================================================

static inline void hvx_fast_rms_norm_f16(const uint8_t * restrict src,
                                         uint8_t * restrict dst,
                                         const int num_elems,
                                         float     epsilon) {
    const HVX_Vector * restrict v_src = (const HVX_Vector *) src;
    HVX_Vector * restrict v_dst       = (HVX_Vector *) dst;

    const int nvec = num_elems / VLEN_FP16;
    const int nloe = num_elems % VLEN_FP16;

    HVX_Vector sum_v = Q6_V_vzero();

    #pragma unroll(4)
    for (int i = 0; i < nvec; i++) {
        const HVX_VectorPair p  = hvx_vec_f16_to_f32(v_src[i]);
        const HVX_Vector     p0 = Q6_V_lo_W(p);
        const HVX_Vector     p1 = Q6_V_hi_W(p);
        sum_v = Q6_Vqf32_vadd_Vqf32Vqf32(sum_v, Q6_Vqf32_vmpy_VsfVsf(p0, p0));
        sum_v = Q6_Vqf32_vadd_Vqf32Vqf32(sum_v, Q6_Vqf32_vmpy_VsfVsf(p1, p1));
    }

    if (nloe > 0) {
        const HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * SIZEOF_FP16);
        const HVX_VectorPair p     = hvx_vec_f16_to_f32(Q6_V_vand_QV(bmask, v_src[nvec]));
        const HVX_Vector     p0    = Q6_V_lo_W(p);
        const HVX_Vector     p1    = Q6_V_hi_W(p);
        sum_v = Q6_Vqf32_vadd_Vqf32Vqf32(sum_v, Q6_Vqf32_vmpy_VsfVsf(p0, p0));
        sum_v = Q6_Vqf32_vadd_Vqf32Vqf32(sum_v, Q6_Vqf32_vmpy_VsfVsf(p1, p1));
    }

    const HVX_Vector sum_sf   = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(sum_v));
    const HVX_Vector inv_n_v  = hvx_vec_splat_f32(1.0f / (float) num_elems);
    const HVX_Vector mean_eps = NORM_ADD_F32(NORM_MUL_F32(sum_sf, inv_n_v), hvx_vec_splat_f32(epsilon));
    const HVX_Vector scale_v  = hvx_vec_rsqrt_f32(mean_eps);

    #pragma unroll(4)
    for (int i = 0; i < nvec; i++) {
        const HVX_VectorPair p = hvx_vec_f16_to_f32(v_src[i]);
        v_dst[i] = hvx_vec_f32_to_f16(
            NORM_MUL_F32(Q6_V_lo_W(p), scale_v),
            NORM_MUL_F32(Q6_V_hi_W(p), scale_v));
    }

    if (nloe > 0) {
        const HVX_VectorPred bmask  = Q6_Q_vsetq_R(nloe * SIZEOF_FP16);
        const HVX_VectorPair p      = hvx_vec_f16_to_f32(Q6_V_vand_QV(bmask, v_src[nvec]));
        const HVX_Vector     result = hvx_vec_f32_to_f16(
            NORM_MUL_F32(Q6_V_lo_W(p), scale_v),
            NORM_MUL_F32(Q6_V_hi_W(p), scale_v));
        hvx_vec_store_a(&v_dst[nvec], nloe * SIZEOF_FP16, result);
    }
}

static inline void hvx_fast_norm_f16(const uint8_t * restrict src,
                                     uint8_t * restrict dst,
                                     const int num_elems,
                                     float     epsilon) {
    const HVX_Vector * restrict v_src = (const HVX_Vector *) src;
    HVX_Vector * restrict v_dst       = (HVX_Vector *) dst;

    const int nvec = num_elems / VLEN_FP16;
    const int nloe = num_elems % VLEN_FP16;

    HVX_Vector sum_sq_v = Q6_V_vzero();
    HVX_Vector sum_x_v  = Q6_V_vzero();

    #pragma unroll(4)
    for (int i = 0; i < nvec; i++) {
        const HVX_VectorPair p  = hvx_vec_f16_to_f32(v_src[i]);
        const HVX_Vector     p0 = Q6_V_lo_W(p);
        const HVX_Vector     p1 = Q6_V_hi_W(p);
        sum_sq_v = Q6_Vqf32_vadd_Vqf32Vqf32(sum_sq_v, Q6_Vqf32_vmpy_VsfVsf(p0, p0));
        sum_sq_v = Q6_Vqf32_vadd_Vqf32Vqf32(sum_sq_v, Q6_Vqf32_vmpy_VsfVsf(p1, p1));
        sum_x_v  = Q6_Vqf32_vadd_Vqf32Vsf(sum_x_v, p0);
        sum_x_v  = Q6_Vqf32_vadd_Vqf32Vsf(sum_x_v, p1);
    }

    if (nloe > 0) {
        const HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * SIZEOF_FP16);
        const HVX_VectorPair p     = hvx_vec_f16_to_f32(Q6_V_vand_QV(bmask, v_src[nvec]));
        const HVX_Vector     p0    = Q6_V_lo_W(p);
        const HVX_Vector     p1    = Q6_V_hi_W(p);
        sum_sq_v = Q6_Vqf32_vadd_Vqf32Vqf32(sum_sq_v, Q6_Vqf32_vmpy_VsfVsf(p0, p0));
        sum_sq_v = Q6_Vqf32_vadd_Vqf32Vqf32(sum_sq_v, Q6_Vqf32_vmpy_VsfVsf(p1, p1));
        sum_x_v  = Q6_Vqf32_vadd_Vqf32Vsf(sum_x_v, p0);
        sum_x_v  = Q6_Vqf32_vadd_Vqf32Vsf(sum_x_v, p1);
    }

    const HVX_Vector red_sq   = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(sum_sq_v));
    const HVX_Vector red_x    = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(sum_x_v));
    const HVX_Vector inv_n_v  = hvx_vec_splat_f32(1.0f / (float) num_elems);
    const HVX_Vector mean_sq  = NORM_MUL_F32(red_sq, inv_n_v);
    const HVX_Vector mean_x   = NORM_MUL_F32(red_x,  inv_n_v);
    const HVX_Vector var_v    = Q6_Vsf_vmax_VsfVsf(
        NORM_SUB_F32(mean_sq, NORM_MUL_F32(mean_x, mean_x)), Q6_V_vzero());
    const HVX_Vector scale_v  = hvx_vec_rsqrt_f32(NORM_ADD_F32(var_v, hvx_vec_splat_f32(epsilon)));

    #pragma unroll(4)
    for (int i = 0; i < nvec; i++) {
        const HVX_VectorPair p = hvx_vec_f16_to_f32(v_src[i]);
        v_dst[i] = hvx_vec_f32_to_f16(
            NORM_MUL_F32(NORM_SUB_F32(Q6_V_lo_W(p), mean_x), scale_v),
            NORM_MUL_F32(NORM_SUB_F32(Q6_V_hi_W(p), mean_x), scale_v));
    }

    if (nloe > 0) {
        const HVX_VectorPred bmask  = Q6_Q_vsetq_R(nloe * SIZEOF_FP16);
        const HVX_VectorPair p      = hvx_vec_f16_to_f32(Q6_V_vand_QV(bmask, v_src[nvec]));
        const HVX_Vector     result = hvx_vec_f32_to_f16(
            NORM_MUL_F32(NORM_SUB_F32(Q6_V_lo_W(p), mean_x), scale_v),
            NORM_MUL_F32(NORM_SUB_F32(Q6_V_hi_W(p), mean_x), scale_v));
        hvx_vec_store_a(&v_dst[nvec], nloe * SIZEOF_FP16, result);
    }
}

static inline void hvx_fast_l2_norm_f16(const uint8_t * restrict src,
                                        uint8_t * restrict dst,
                                        const int num_elems,
                                        float     epsilon) {
    const HVX_Vector * restrict v_src = (const HVX_Vector *) src;
    HVX_Vector * restrict v_dst       = (HVX_Vector *) dst;

    const int nvec = num_elems / VLEN_FP16;
    const int nloe = num_elems % VLEN_FP16;

    HVX_Vector sum_v = Q6_V_vzero();

    #pragma unroll(4)
    for (int i = 0; i < nvec; i++) {
        const HVX_VectorPair p  = hvx_vec_f16_to_f32(v_src[i]);
        const HVX_Vector     p0 = Q6_V_lo_W(p);
        const HVX_Vector     p1 = Q6_V_hi_W(p);
        sum_v = Q6_Vqf32_vadd_Vqf32Vqf32(sum_v, Q6_Vqf32_vmpy_VsfVsf(p0, p0));
        sum_v = Q6_Vqf32_vadd_Vqf32Vqf32(sum_v, Q6_Vqf32_vmpy_VsfVsf(p1, p1));
    }

    if (nloe > 0) {
        const HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * SIZEOF_FP16);
        const HVX_VectorPair p     = hvx_vec_f16_to_f32(Q6_V_vand_QV(bmask, v_src[nvec]));
        const HVX_Vector     p0    = Q6_V_lo_W(p);
        const HVX_Vector     p1    = Q6_V_hi_W(p);
        sum_v = Q6_Vqf32_vadd_Vqf32Vqf32(sum_v, Q6_Vqf32_vmpy_VsfVsf(p0, p0));
        sum_v = Q6_Vqf32_vadd_Vqf32Vqf32(sum_v, Q6_Vqf32_vmpy_VsfVsf(p1, p1));
    }

    const HVX_Vector sum_sf  = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(sum_v));
    const HVX_Vector scale_v = hvx_norm_l2_scale_f32(sum_sf, epsilon);

    #pragma unroll(4)
    for (int i = 0; i < nvec; i++) {
        const HVX_VectorPair p = hvx_vec_f16_to_f32(v_src[i]);
        v_dst[i] = hvx_vec_f32_to_f16(
            NORM_MUL_F32(Q6_V_lo_W(p), scale_v),
            NORM_MUL_F32(Q6_V_hi_W(p), scale_v));
    }

    if (nloe > 0) {
        const HVX_VectorPred bmask  = Q6_Q_vsetq_R(nloe * SIZEOF_FP16);
        const HVX_VectorPair p      = hvx_vec_f16_to_f32(Q6_V_vand_QV(bmask, v_src[nvec]));
        const HVX_Vector     result = hvx_vec_f32_to_f16(
            NORM_MUL_F32(Q6_V_lo_W(p), scale_v),
            NORM_MUL_F32(Q6_V_hi_W(p), scale_v));
        hvx_vec_store_a(&v_dst[nvec], nloe * SIZEOF_FP16, result);
    }
}

#undef NORM_MUL_F32
#undef NORM_ADD_F32
#undef NORM_SUB_F32

#endif // HVX_NORM_H
