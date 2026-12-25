#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-but-set-variable"

#include <HAP_farf.h>

#include <math.h>
#include <string.h>

#include "dma-queue.h"
#include "hvx-utils.h"
#include "hvx-norm.h"
#include "hvx-hadamard.h"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "htp-ctx.h"
#include "htp-ops.h"
#include "hex-common.h"
#include "htp-tensor.h"
#include "htp-vtcm.h"
#include "glu-ops.h"

#define htp_glu_preamble                                 \
    const struct htp_tensor * src0 = gctx->octx->src[0]; \
    const struct htp_tensor * src1 = gctx->octx->src[1]; \
    const struct htp_tensor * dst  = gctx->octx->dst;    \
                                                         \
    const uint32_t ne00 = src0->ne[0];                   \
    const uint32_t ne01 = src0->ne[1];                   \
    const uint32_t ne02 = src0->ne[2];                   \
    const uint32_t ne03 = src0->ne[3];                   \
                                                         \
    const uint32_t nb00 = src0->nb[0];                   \
    const uint32_t nb01 = src0->nb[1];                   \
    const uint32_t nb02 = src0->nb[2];                   \
    const uint32_t nb03 = src0->nb[3];                   \
                                                         \
    const uint32_t ne10 = src1 ? src1->ne[0] : 0;        \
    const uint32_t ne11 = src1 ? src1->ne[1] : 0;        \
    const uint32_t ne12 = src1 ? src1->ne[2] : 0;        \
    const uint32_t ne13 = src1 ? src1->ne[3] : 0;        \
                                                         \
    const uint32_t nb10 = src1 ? src1->nb[0] : 0;        \
    const uint32_t nb11 = src1 ? src1->nb[1] : 0;        \
    const uint32_t nb12 = src1 ? src1->nb[2] : 0;        \
    const uint32_t nb13 = src1 ? src1->nb[3] : 0;        \
                                                         \
    const uint32_t ne0 = dst->ne[0];                     \
    const uint32_t ne1 = dst->ne[1];                     \
    const uint32_t ne2 = dst->ne[2];                     \
    const uint32_t ne3 = dst->ne[3];                     \
                                                         \
    const uint32_t nb0 = dst->nb[0];                     \
    const uint32_t nb1 = dst->nb[1];                     \
    const uint32_t nb2 = dst->nb[2];                     \
    const uint32_t nb3 = dst->nb[3];

struct htp_glu_context;

typedef void (*glu_compute_f32_fn_t)(const float * restrict src0,
                                     const float * restrict src1,
                                     float * restrict dst,
                                     const uint32_t num_rows,
                                     const struct htp_glu_context * gctx);

typedef void (*glu_compute_f16_fn_t)(const _Float16 * restrict src0,
                                     const _Float16 * restrict src1,
                                     _Float16 * restrict dst,
                                     const uint32_t num_rows,
                                     const struct htp_glu_context * gctx);

struct htp_glu_context {
    struct htp_ops_context * octx;

    void *                   compute;
    const char *             op_str;

    // Precomputed values
    dma_addr_t               data_src0;
    dma_addr_t               data_src1;
    dma_addr_t               data_dst;

    size_t                   src0_row_size;
    size_t                   src1_row_size;
    size_t                   dst_row_size;

    size_t                   src0_row_stride;
    size_t                   src1_row_stride;

    size_t                   src0_row_size_aligned;
    size_t                   src1_row_size_aligned;
    size_t                   dst_row_size_aligned;

    size_t                   src0_spad_half_size;
    size_t                   src1_spad_half_size;
    size_t                   dst_spad_half_size;

    uint32_t                 block;
    uint32_t                 src0_nrows;
    uint32_t                 src0_nrows_per_hvx;
    uint32_t                 row_start;
    int                      nc;

    uint8_t *                vtcm_src0;
    uint8_t *                vtcm_src1;
    uint8_t *                vtcm_dst;

    size_t                   vtcm_src0_size_per_hvx;
    size_t                   vtcm_src1_size_per_hvx;
    size_t                   vtcm_dst_size_per_hvx;

    const float *            vtcm_weight;
    float                    rms_eps;
    float                    rms_scale;
    uint32_t                 src1_hadamard_n;
};

#define htp_glu_op_preamble                                            \
    const size_t src0_row_size_aligned = gctx->src0_row_size_aligned;  \
    const size_t src1_row_size_aligned = gctx->src1_row_size_aligned;  \
    const size_t dst_row_size_aligned  = gctx->dst_row_size_aligned;   \
    const int    nc                    = gctx->nc;

static __attribute__((noinline)) void hvx_swiglu_f32_tail(HVX_Vector * restrict vdst,
                                                          const HVX_Vector * restrict vsrc0,
                                                          const HVX_Vector * restrict vsrc1,
                                                          uint32_t i, uint32_t nvec) {
    const HVX_Vector v_one     = hvx_vec_splat_f32(1.0f);
    const HVX_Vector v_max_exp = hvx_vec_splat_f32(87.0f);
    const HVX_Vector v_min_exp = hvx_vec_splat_f32(-87.0f);
    _Pragma("clang loop unroll(disable)")
    for (; i < nvec; i++) {
        HVX_Vector x0  = vsrc0[i];
        HVX_Vector sig = hvx_vec_fast_sigmoid_f32_guard(x0, v_one, v_max_exp, v_min_exp);
        HVX_Vector v1  = hvx_vec_mul_f32_f32(x0, sig);
        vdst[i]        = hvx_vec_mul_f32_f32(v1, vsrc1[i]);
    }
}

// swiglu(x0, x1) = x0 * sigmoid(x0) * x1
static __attribute__((noinline)) void hvx_swiglu_f32_vec(HVX_Vector * restrict vdst,
                                                         const HVX_Vector * restrict vsrc0,
                                                         const HVX_Vector * restrict vsrc1,
                                                         uint32_t nvec) {
    uint32_t i = 0;
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (; i + 4u <= nvec; i += 4u) {
        HVX_Vector s0, s1, s2, s3;
        hvx_vec_sigmoid_f32x4(vsrc0[i + 0], vsrc0[i + 1], vsrc0[i + 2], vsrc0[i + 3], &s0, &s1, &s2, &s3);

        const HVX_Vector min_exp = hvx_vec_splat_f32(-85.0f);
        const HVX_Vector v_zero  = Q6_V_vzero();
        const HVX_Vector x0 = vsrc0[i + 0], x1 = vsrc0[i + 1], x2 = vsrc0[i + 2], x3 = vsrc0[i + 3];
        const HVX_Vector u0 = vsrc1[i + 0], u1 = vsrc1[i + 1], u2 = vsrc1[i + 2], u3 = vsrc1[i + 3];
        const HVX_Vector gu0 = Q6_Vqf32_vmpy_VsfVsf(x0, u0);
        const HVX_Vector gu1 = Q6_Vqf32_vmpy_VsfVsf(x1, u1);
        const HVX_Vector gu2 = Q6_Vqf32_vmpy_VsfVsf(x2, u2);
        const HVX_Vector gu3 = Q6_Vqf32_vmpy_VsfVsf(x3, u3);

        vdst[i + 0] = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x0, min_exp), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(gu0, Q6_Vqf32_vadd_VsfVsf(s0, v_zero))), v_zero);
        vdst[i + 1] = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x1, min_exp), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(gu1, Q6_Vqf32_vadd_VsfVsf(s1, v_zero))), v_zero);
        vdst[i + 2] = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x2, min_exp), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(gu2, Q6_Vqf32_vadd_VsfVsf(s2, v_zero))), v_zero);
        vdst[i + 3] = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x3, min_exp), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(gu3, Q6_Vqf32_vadd_VsfVsf(s3, v_zero))), v_zero);
    }

    if (__builtin_expect(i < nvec, 0)) {
        hvx_swiglu_f32_tail(vdst, vsrc0, vsrc1, i, nvec);
    }
}

static __attribute__((noinline)) void glu_sigmoid_f32_row(uint8_t * dst, const uint8_t * src, uint32_t n) {
    hvx_sigmoid_f32_aa(dst, src, n);
}

static __attribute__((noinline)) void glu_mul_mul_f32_row(uint8_t * dst,
                                                          const uint8_t * src0,
                                                          const uint8_t * src1,
                                                          const uint8_t * src2,
                                                          uint32_t n) {
    hvx_mul_mul_f32_aa(dst, src0, src1, src2, n);
}

static __attribute__((noinline)) void glu_oai_prep_f32_row(uint8_t * restrict dst,
                                                           uint8_t * restrict src0,
                                                           uint8_t * restrict src1,
                                                           uint32_t n,
                                                           float alpha,
                                                           float limit) {
    hvx_min_scalar_f32(src0, src0, limit, n);
    hvx_clamp_scalar_f32(src1, src1, -limit, limit, n);
    hvx_add_scalar_f32(src1, src1, 1.0f, n);
    hvx_mul_scalar_f32(dst, src0, alpha, n);
}

static __attribute__((noinline)) void glu_clamp_prep_f32_row(uint8_t * restrict src0,
                                                             uint8_t * restrict src1,
                                                             uint32_t n,
                                                             float limit) {
    hvx_min_scalar_f32(src0, src0, limit, n);
    hvx_clamp_scalar_f32(src1, src1, -limit, limit, n);
}

static void swiglu_f32(const float * restrict src0,
                                                 const float * restrict src1,
                                                 float * restrict dst,
                                                 const uint32_t num_rows,
                                                 const struct htp_glu_context * gctx) {
    htp_glu_op_preamble;

    const uint32_t epv = 128 / sizeof(float);
    if ((nc & (epv - 1)) == 0 &&
        src0_row_size_aligned == (size_t) nc * sizeof(float) &&
        src1_row_size_aligned == (size_t) nc * sizeof(float) &&
        dst_row_size_aligned  == (size_t) nc * sizeof(float)) {
        hvx_swiglu_f32_vec((HVX_Vector *) dst, (const HVX_Vector *) src0, (const HVX_Vector *) src1,
                           num_rows * ((uint32_t) nc / epv));
        return;
    }

    for (uint32_t ib = 0; ib < num_rows; ib++) {
        const uint8_t * restrict src0_ptr = (const uint8_t *) src0 + (ib * src0_row_size_aligned);
        const uint8_t * restrict src1_ptr = (const uint8_t *) src1 + (ib * src1_row_size_aligned);
        uint8_t * restrict dst_ptr        = (uint8_t *) dst + (ib * dst_row_size_aligned);

        glu_sigmoid_f32_row(dst_ptr, src0_ptr, nc);
        glu_mul_mul_f32_row(dst_ptr, src0_ptr, dst_ptr, src1_ptr, nc);
    }
}

// out = x * sigmoid(alpha * x) * (clamp(y, -limit, limit) + 1.f)
static void swiglu_oai_f32(const float * restrict src0,
                                                     const float * restrict src1,
                                                     float * restrict dst,
                                                     const uint32_t num_rows,
                                                     const struct htp_glu_context * gctx) {
    htp_glu_op_preamble;
    const float alpha = ((const float *) (gctx->octx->op_params))[2];
    const float limit = ((const float *) (gctx->octx->op_params))[3];

    for (uint32_t ib = 0; ib < num_rows; ib++) {
        uint8_t * restrict src0_ptr = (uint8_t *) src0 + (ib * src0_row_size_aligned);
        uint8_t * restrict src1_ptr = (uint8_t *) src1 + (ib * src1_row_size_aligned);
        uint8_t * restrict dst_ptr  = (uint8_t *) dst + (ib * dst_row_size_aligned);

        glu_oai_prep_f32_row(dst_ptr, src0_ptr, src1_ptr, nc, alpha, limit);
        glu_sigmoid_f32_row(dst_ptr, dst_ptr, nc);
        glu_mul_mul_f32_row(dst_ptr, src0_ptr, dst_ptr, src1_ptr, nc);
    }
}

static void swiglu_clamp_f32(const float * restrict src0,
                                                       const float * restrict src1,
                                                       float * restrict dst,
                                                       const uint32_t                 num_rows,
                                                       const struct htp_glu_context * gctx) {
    htp_glu_op_preamble;
    const float limit = ((const float *) (gctx->octx->op_params))[3];

    for (uint32_t ib = 0; ib < num_rows; ib++) {
        uint8_t * restrict src0_ptr = (uint8_t *) src0 + (ib * src0_row_size_aligned);
        uint8_t * restrict src1_ptr = (uint8_t *) src1 + (ib * src1_row_size_aligned);
        uint8_t * restrict dst_ptr  = (uint8_t *) dst + (ib * dst_row_size_aligned);

        glu_clamp_prep_f32_row(src0_ptr, src1_ptr, nc, limit);
        glu_sigmoid_f32_row(dst_ptr, src0_ptr, nc);
        glu_mul_mul_f32_row(dst_ptr, src0_ptr, dst_ptr, src1_ptr, nc);
    }
}

static const float GELU_COEF_A     = 0.044715f;
static const float SQRT_2_OVER_PI  = 0.79788456080286535587989211986876f;

static __attribute__((noinline)) void hvx_geglu_f32_vec4(HVX_Vector * restrict vdst,
                                                         const HVX_Vector * restrict vsrc0,
                                                         const HVX_Vector * restrict vsrc1,
                                                         uint32_t nvec) {
    const float GELU_COEF_A_TIMES_SQRT = GELU_COEF_A * SQRT_2_OVER_PI;
    const HVX_Vector v_coef_a_times_sqrt = hvx_vec_splat_f32(GELU_COEF_A_TIMES_SQRT);
    const HVX_Vector v_sqrt_2_pi         = hvx_vec_splat_f32(SQRT_2_OVER_PI);

    _Pragma("clang loop unroll(disable)")
    for (uint32_t i = 0; i + 4u <= nvec; i += 4u) {
        HVX_Vector y2_0, y2_1, y2_2, y2_3;
        {
            const HVX_Vector x0 = vsrc0[i + 0], x1 = vsrc0[i + 1], x2 = vsrc0[i + 2], x3 = vsrc0[i + 3];
            const HVX_Vector inner0 = hvx_vec_mul_f32_f32(x0, hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(x0, x0), v_coef_a_times_sqrt), v_sqrt_2_pi));
            const HVX_Vector inner1 = hvx_vec_mul_f32_f32(x1, hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(x1, x1), v_coef_a_times_sqrt), v_sqrt_2_pi));
            const HVX_Vector inner2 = hvx_vec_mul_f32_f32(x2, hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(x2, x2), v_coef_a_times_sqrt), v_sqrt_2_pi));
            const HVX_Vector inner3 = hvx_vec_mul_f32_f32(x3, hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(x3, x3), v_coef_a_times_sqrt), v_sqrt_2_pi));
            y2_0 = hvx_vec_add_f32_f32(inner0, inner0);
            y2_1 = hvx_vec_add_f32_f32(inner1, inner1);
            y2_2 = hvx_vec_add_f32_f32(inner2, inner2);
            y2_3 = hvx_vec_add_f32_f32(inner3, inner3);
        }
        HVX_Vector s0, s1, s2, s3;
        hvx_vec_sigmoid_f32x4(y2_0, y2_1, y2_2, y2_3, &s0, &s1, &s2, &s3);
        vdst[i + 0] = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(vsrc0[i + 0], s0), vsrc1[i + 0]);
        vdst[i + 1] = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(vsrc0[i + 1], s1), vsrc1[i + 1]);
        vdst[i + 2] = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(vsrc0[i + 2], s2), vsrc1[i + 2]);
        vdst[i + 3] = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(vsrc0[i + 3], s3), vsrc1[i + 3]);
    }
}

static __attribute__((noinline)) void hvx_geglu_f32_tail(HVX_Vector * restrict vdst,
                                                         const HVX_Vector * restrict vsrc0,
                                                         const HVX_Vector * restrict vsrc1,
                                                         uint32_t i, uint32_t nvec, uint32_t nloe) {
    const float GELU_COEF_A_TIMES_SQRT = GELU_COEF_A * SQRT_2_OVER_PI;
    const HVX_Vector v_coef_a_times_sqrt = hvx_vec_splat_f32(GELU_COEF_A_TIMES_SQRT);
    const HVX_Vector v_sqrt_2_pi         = hvx_vec_splat_f32(SQRT_2_OVER_PI);
    const HVX_Vector v_one               = hvx_vec_splat_f32(1.0f);
    const HVX_Vector v_max_exp           = hvx_vec_splat_f32(87.0f);
    const HVX_Vector v_min_exp           = hvx_vec_splat_f32(-87.0f);

    _Pragma("clang loop unroll(disable)")
    for (; i < nvec; i++) {
        HVX_Vector x = vsrc0[i];
        HVX_Vector g = vsrc1[i];
        HVX_Vector inner = hvx_vec_mul_f32_f32(x, hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(x, x), v_coef_a_times_sqrt), v_sqrt_2_pi));
        HVX_Vector y2 = hvx_vec_add_f32_f32(inner, inner);
        HVX_Vector sig2y = hvx_vec_fast_sigmoid_f32_guard_2it(y2, v_one, v_max_exp, v_min_exp);
        vdst[i] = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(x, sig2y), g);
    }

    if (nloe) {
        HVX_Vector x = vsrc0[i];
        HVX_Vector g = vsrc1[i];
        HVX_Vector inner = hvx_vec_mul_f32_f32(x, hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(x, x), v_coef_a_times_sqrt), v_sqrt_2_pi));
        HVX_Vector y2 = hvx_vec_add_f32_f32(inner, inner);
        HVX_Vector sig2y = hvx_vec_fast_sigmoid_f32_guard_2it(y2, v_one, v_max_exp, v_min_exp);
        HVX_Vector res = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(x, sig2y), g);
        hvx_vec_store_a((void *) &vdst[i], nloe * sizeof(float), res);
    }
}

static inline void hvx_geglu_f32_aa(uint8_t * restrict dst, const uint8_t * restrict src0, const uint8_t * restrict src1, uint32_t n) {
    assert((unsigned long) dst  % 128 == 0);
    assert((unsigned long) src0 % 128 == 0);
    assert((unsigned long) src1 % 128 == 0);

    HVX_Vector * restrict vdst        = (HVX_Vector *) dst;
    const HVX_Vector * restrict vsrc0 = (const HVX_Vector *) src0;
    const HVX_Vector * restrict vsrc1 = (const HVX_Vector *) src1;

    const uint32_t epv  = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;

    if (nvec >= 4u) {
        hvx_geglu_f32_vec4(vdst, vsrc0, vsrc1, nvec);
    }
    const uint32_t i = nvec & ~3u;
    if (__builtin_expect(i < nvec || nloe, 0)) {
        hvx_geglu_f32_tail(vdst, vsrc0, vsrc1, i, nvec, nloe);
    }
}

static __attribute__((noinline)) void hvx_geglu_quick_f32_vec4(HVX_Vector * restrict vdst,
                                                               const HVX_Vector * restrict vsrc0,
                                                               const HVX_Vector * restrict vsrc1,
                                                               uint32_t nvec) {
    const HVX_Vector v_scale = hvx_vec_splat_f32(1.702f);
    _Pragma("clang loop unroll(disable)")
    for (uint32_t i = 0; i + 4u <= nvec; i += 4u) {
        HVX_Vector s0, s1, s2, s3;
        hvx_vec_sigmoid_f32x4(
            hvx_vec_mul_f32_f32(vsrc0[i + 0], v_scale),
            hvx_vec_mul_f32_f32(vsrc0[i + 1], v_scale),
            hvx_vec_mul_f32_f32(vsrc0[i + 2], v_scale),
            hvx_vec_mul_f32_f32(vsrc0[i + 3], v_scale),
            &s0, &s1, &s2, &s3);
        vdst[i + 0] = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(vsrc0[i + 0], s0), vsrc1[i + 0]);
        vdst[i + 1] = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(vsrc0[i + 1], s1), vsrc1[i + 1]);
        vdst[i + 2] = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(vsrc0[i + 2], s2), vsrc1[i + 2]);
        vdst[i + 3] = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(vsrc0[i + 3], s3), vsrc1[i + 3]);
    }
}

static __attribute__((noinline)) void hvx_geglu_quick_f32_tail(HVX_Vector * restrict vdst,
                                                               const HVX_Vector * restrict vsrc0,
                                                               const HVX_Vector * restrict vsrc1,
                                                               uint32_t i, uint32_t nvec, uint32_t nloe) {
    const HVX_Vector v_scale    = hvx_vec_splat_f32(1.702f);
    const HVX_Vector v_one      = hvx_vec_splat_f32(1.0f);
    const HVX_Vector v_max_exp  = hvx_vec_splat_f32(87.0f);
    const HVX_Vector v_min_exp  = hvx_vec_splat_f32(-87.0f);

    _Pragma("clang loop unroll(disable)")
    for (; i < nvec; i++) {
        HVX_Vector x = vsrc0[i];
        HVX_Vector g = vsrc1[i];
        HVX_Vector scaled_x = hvx_vec_mul_f32_f32(x, v_scale);
        HVX_Vector sigmoid_x = hvx_vec_fast_sigmoid_f32_guard_2it(scaled_x, v_one, v_max_exp, v_min_exp);
        vdst[i] = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(x, sigmoid_x), g);
    }

    if (nloe) {
        HVX_Vector x = vsrc0[i];
        HVX_Vector g = vsrc1[i];
        HVX_Vector scaled_x = hvx_vec_mul_f32_f32(x, v_scale);
        HVX_Vector sigmoid_x = hvx_vec_fast_sigmoid_f32_guard_2it(scaled_x, v_one, v_max_exp, v_min_exp);
        HVX_Vector result = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(x, sigmoid_x), g);
        hvx_vec_store_a((void *) &vdst[i], nloe * sizeof(float), result);
    }
}

static inline void hvx_geglu_quick_f32_aa(uint8_t * restrict dst, const uint8_t * restrict src0, const uint8_t * restrict src1, uint32_t n) {
    assert((unsigned long) dst  % 128 == 0);
    assert((unsigned long) src0 % 128 == 0);
    assert((unsigned long) src1 % 128 == 0);

    HVX_Vector * restrict vdst        = (HVX_Vector *) dst;
    const HVX_Vector * restrict vsrc0 = (const HVX_Vector *) src0;
    const HVX_Vector * restrict vsrc1 = (const HVX_Vector *) src1;

    const uint32_t epv  = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;

    if (nvec >= 4u) {
        hvx_geglu_quick_f32_vec4(vdst, vsrc0, vsrc1, nvec);
    }
    const uint32_t i = nvec & ~3u;
    if (__builtin_expect(i < nvec || nloe, 0)) {
        hvx_geglu_quick_f32_tail(vdst, vsrc0, vsrc1, i, nvec, nloe);
    }
}

static __attribute__((noinline)) void glu_mul_f32_row(uint8_t * dst,
                                                      const uint8_t * src0,
                                                      const uint8_t * src1,
                                                      uint32_t n) {
    HVX_Vector * vdst        = (HVX_Vector *) dst;
    const HVX_Vector * vsrc0 = (const HVX_Vector *) src0;
    const HVX_Vector * vsrc1 = (const HVX_Vector *) src1;
    const uint32_t epv  = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    uint32_t i = 0;
    _Pragma("unroll(4)")
    for (; i < nvec; i++) {
        vdst[i] = hvx_vec_mul_f32_f32(vsrc0[i], vsrc1[i]);
    }
    if (nloe) {
        hvx_vec_store_a((void *) &vdst[i], nloe * sizeof(float), hvx_vec_mul_f32_f32(vsrc0[i], vsrc1[i]));
    }
}

static inline void hvx_geglu_erf_f32_aa(uint8_t * restrict dst, const uint8_t * restrict src0, const uint8_t * restrict src1, uint32_t n) {
    hvx_gelu_erf_f32_aa(dst, src0, n);
    glu_mul_f32_row(dst, dst, src1, n);
}

static inline void hvx_geglu_f16_aa(uint8_t * restrict dst, const uint8_t * restrict src0, const uint8_t * restrict src1, uint32_t n) {
    assert((unsigned long) dst  % 128 == 0);
    assert((unsigned long) src0 % 128 == 0);
    assert((unsigned long) src1 % 128 == 0);

    HVX_Vector * restrict vdst        = (HVX_Vector *) dst;
    const HVX_Vector * restrict vsrc0 = (const HVX_Vector *) src0;
    const HVX_Vector * restrict vsrc1 = (const HVX_Vector *) src1;

    const uint32_t epv  = 128 / sizeof(_Float16);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;

    const HVX_Vector v_coef_a    = hvx_vec_splat_f16((_Float16) GELU_COEF_A);
    const HVX_Vector v_sqrt_2_pi = hvx_vec_splat_f16((_Float16) SQRT_2_OVER_PI);
    const HVX_Vector v_one       = hvx_vec_splat_f16((_Float16) 1.0f);
    const HVX_Vector v_half      = hvx_vec_splat_f16((_Float16) 0.5f);

    uint32_t i = 0;

    // Unrolling hvx_vec_tanh_f16 4x inside geglu_f16 exceeds the 32 HVX vector
    // registers and 4 HVX predicate registers (q0..q3) on ALL HVX arches (v73..v85):
    // on < v81 it spills raw qf32 into .cur -> vsub.qf32 (silicon NaN hazard),
    // and on v79/v81/v85 it allocates a ~4 KiB stack frame and spills/reloads
    // HVX predicates via q = vand(v*.cur, r18), corrupting lanes by 0.10-0.35.
    // Keep the 1-vector loop resident with 0 HVX vector/predicate spills.
    _Pragma("clang loop unroll(disable)")
    for (; i < nvec; i++) {
        HVX_Vector x = vsrc0[i];
        HVX_Vector g = vsrc1[i];

        // gelu(x) = 0.5*x*(1 + tanh(SQRT_2_OVER_PI*x*(1 + GELU_COEF_A*x*x)))
        HVX_Vector x2    = hvx_vec_mul_f16_f16(x, x);
        HVX_Vector coef  = hvx_vec_add_f16_f16(hvx_vec_mul_f16_f16(x2, v_coef_a), v_one);
        HVX_Vector inner = hvx_vec_mul_f16_f16(hvx_vec_mul_f16_f16(x, coef), v_sqrt_2_pi);

        HVX_Vector t = hvx_vec_add_f16_f16(hvx_vec_tanh_f16(inner), v_one);

        HVX_Vector gelu_x = hvx_vec_mul_f16_f16(hvx_vec_mul_f16_f16(x, t), v_half);
        vdst[i] = hvx_vec_mul_f16_f16(gelu_x, g);
    }

    if (nloe) {
        HVX_Vector x = vsrc0[i];
        HVX_Vector g = vsrc1[i];

        HVX_Vector x2    = hvx_vec_mul_f16_f16(x, x);
        HVX_Vector coef  = hvx_vec_add_f16_f16(hvx_vec_mul_f16_f16(x2, v_coef_a), v_one);
        HVX_Vector inner = hvx_vec_mul_f16_f16(hvx_vec_mul_f16_f16(x, coef), v_sqrt_2_pi);

        HVX_Vector t = hvx_vec_add_f16_f16(hvx_vec_tanh_f16(inner), v_one);

        HVX_Vector gelu_x = hvx_vec_mul_f16_f16(hvx_vec_mul_f16_f16(x, t), v_half);
        HVX_Vector res    = hvx_vec_mul_f16_f16(gelu_x, g);
        hvx_vec_store_a((void *) &vdst[i], nloe * sizeof(_Float16), res);
    }
}

// geglu(x, g) = gelu(x) * g
static void geglu_f32(const float * restrict src0,
                                                const float * restrict src1,
                                                float * restrict dst,
                                                const uint32_t num_rows,
                                                const struct htp_glu_context * gctx) {
    htp_glu_op_preamble;

    for (uint32_t ib = 0; ib < num_rows; ib++) {
        const uint8_t * restrict src0_ptr = (const uint8_t *) src0 + (ib * src0_row_size_aligned);
        const uint8_t * restrict src1_ptr = (const uint8_t *) src1 + (ib * src1_row_size_aligned);
        uint8_t * restrict dst_ptr        = (uint8_t *) dst + (ib * dst_row_size_aligned);

        hvx_geglu_f32_aa(dst_ptr, src0_ptr, src1_ptr, nc);
    }
}

// geglu_quick(x, g) = x * sigmoid(1.702 * x) * g
static void geglu_quick_f32(const float * restrict src0,
                            const float * restrict src1,
                            float * restrict dst,
                            const uint32_t num_rows,
                            const struct htp_glu_context * gctx) {
    htp_glu_op_preamble;

    for (uint32_t ib = 0; ib < num_rows; ib++) {
        const uint8_t * restrict src0_ptr = (const uint8_t *) src0 + (ib * src0_row_size_aligned);
        const uint8_t * restrict src1_ptr = (const uint8_t *) src1 + (ib * src1_row_size_aligned);
        uint8_t * restrict dst_ptr        = (uint8_t *) dst + (ib * dst_row_size_aligned);

        hvx_geglu_quick_f32_aa(dst_ptr, src0_ptr, src1_ptr, nc);
    }
}

// geglu_erf(x, g) = gelu_erf(x) * g
static void geglu_erf_f32(const float * restrict src0,
                          const float * restrict src1,
                          float * restrict dst,
                          const uint32_t num_rows,
                          const struct htp_glu_context * gctx) {
    htp_glu_op_preamble;

    for (uint32_t ib = 0; ib < num_rows; ib++) {
        const uint8_t * restrict src0_ptr = (const uint8_t *) src0 + (ib * src0_row_size_aligned);
        const uint8_t * restrict src1_ptr = (const uint8_t *) src1 + (ib * src1_row_size_aligned);
        uint8_t * restrict dst_ptr        = (uint8_t *) dst + (ib * dst_row_size_aligned);

        hvx_geglu_erf_f32_aa(dst_ptr, src0_ptr, src1_ptr, nc);
    }
}

static inline void hvx_reglu_f32_aa(uint8_t * restrict dst, const uint8_t * restrict src0, const uint8_t * restrict src1, uint32_t n) {
    assert((unsigned long) dst  % 128 == 0);
    assert((unsigned long) src0 % 128 == 0);
    assert((unsigned long) src1 % 128 == 0);

    HVX_Vector * restrict vdst        = (HVX_Vector *) dst;
    const HVX_Vector * restrict vsrc0 = (const HVX_Vector *) src0;
    const HVX_Vector * restrict vsrc1 = (const HVX_Vector *) src1;

    const uint32_t epv  = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;

    const HVX_Vector v_zero = Q6_V_vzero();

    uint32_t i = 0;

    _Pragma("unroll(4)")
    for (; i < nvec; i++) {
        HVX_Vector x = Q6_Vsf_vmax_VsfVsf(vsrc0[i], v_zero);
        vdst[i]      = hvx_vec_mul_f32_f32(x, vsrc1[i]);
    }

    if (nloe) {
        HVX_Vector x   = Q6_Vsf_vmax_VsfVsf(vsrc0[i], v_zero);
        HVX_Vector res = hvx_vec_mul_f32_f32(x, vsrc1[i]);
        hvx_vec_store_a((void *) &vdst[i], nloe * sizeof(float), res);
    }
}

// reglu(x, g) = relu(x) * g
static void reglu_f32(const float * restrict src0,
                      const float * restrict src1,
                      float * restrict dst,
                      const uint32_t num_rows,
                      const struct htp_glu_context * gctx) {
    htp_glu_op_preamble;

    for (uint32_t ib = 0; ib < num_rows; ib++) {
        const uint8_t * restrict src0_ptr = (const uint8_t *) src0 + (ib * src0_row_size_aligned);
        const uint8_t * restrict src1_ptr = (const uint8_t *) src1 + (ib * src1_row_size_aligned);
        uint8_t * restrict dst_ptr        = (uint8_t *) dst + (ib * dst_row_size_aligned);

        hvx_reglu_f32_aa(dst_ptr, src0_ptr, src1_ptr, nc);
    }
}

static __attribute__((noinline)) void hvx_sigglu_f32_vec_tail(HVX_Vector * restrict vdst,
                                                              const HVX_Vector * restrict vsrc0,
                                                              const HVX_Vector * restrict vsrc1,
                                                              uint32_t i, uint32_t nvec) {
    const HVX_Vector v_one     = hvx_vec_splat_f32(1.0f);
    const HVX_Vector v_max_exp = hvx_vec_splat_f32(87.0f);
    const HVX_Vector v_min_exp = hvx_vec_splat_f32(-87.0f);
    for (; i < nvec; i++) {
        HVX_Vector sig = hvx_vec_fast_sigmoid_f32_guard(vsrc0[i], v_one, v_max_exp, v_min_exp);
        vdst[i]        = hvx_vec_mul_f32_f32(sig, vsrc1[i]);
    }
}

static __attribute__((noinline)) void hvx_sigglu_f32_vec(HVX_Vector * restrict vdst,
                                                         const HVX_Vector * restrict vsrc0,
                                                         const HVX_Vector * restrict vsrc1,
                                                         uint32_t nvec) {
    uint32_t i = 0;
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (; i + 4u <= nvec; i += 4u) {
        HVX_Vector s0, s1, s2, s3;
        hvx_vec_sigmoid_f32x4(vsrc0[i + 0], vsrc0[i + 1], vsrc0[i + 2], vsrc0[i + 3], &s0, &s1, &s2, &s3);

        vdst[i + 0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s0, vsrc1[i + 0]));
        vdst[i + 1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s1, vsrc1[i + 1]));
        vdst[i + 2] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s2, vsrc1[i + 2]));
        vdst[i + 3] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s3, vsrc1[i + 3]));
    }

    if (__builtin_expect(i < nvec, 0)) {
        hvx_sigglu_f32_vec_tail(vdst, vsrc0, vsrc1, i, nvec);
    }
}

static __attribute__((noinline)) void hvx_sigglu_f32_tail(HVX_Vector * restrict vdst,
                                                          const HVX_Vector * restrict vsrc0,
                                                          const HVX_Vector * restrict vsrc1,
                                                          uint32_t nloe) {
    const HVX_Vector v_one     = hvx_vec_splat_f32(1.0f);
    const HVX_Vector v_max_exp = hvx_vec_splat_f32(87.0f);
    const HVX_Vector v_min_exp = hvx_vec_splat_f32(-87.0f);

    HVX_Vector sig = hvx_vec_fast_sigmoid_f32_guard(vsrc0[0], v_one, v_max_exp, v_min_exp);
    HVX_Vector res = hvx_vec_mul_f32_f32(sig, vsrc1[0]);
    hvx_vec_store_a((void *) vdst, nloe * sizeof(float), res);
}

static inline void hvx_sigglu_f32_aa(uint8_t * restrict dst, const uint8_t * restrict src0, const uint8_t * restrict src1, uint32_t n) {
    assert((unsigned long) dst  % 128 == 0);
    assert((unsigned long) src0 % 128 == 0);
    assert((unsigned long) src1 % 128 == 0);

    HVX_Vector * restrict vdst        = (HVX_Vector *) dst;
    const HVX_Vector * restrict vsrc0 = (const HVX_Vector *) src0;
    const HVX_Vector * restrict vsrc1 = (const HVX_Vector *) src1;

    const uint32_t epv  = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;

    if (nvec) {
        hvx_sigglu_f32_vec(vdst, vsrc0, vsrc1, nvec);
    }
    if (nloe) {
        hvx_sigglu_f32_tail(vdst + nvec, vsrc0 + nvec, vsrc1 + nvec, nloe);
    }
}

// sigglu(x, g) = sigmoid(x) * g
static void sigglu_f32(const float * restrict src0,
                       const float * restrict src1,
                       float * restrict dst,
                       const uint32_t num_rows,
                       const struct htp_glu_context * gctx) {
    htp_glu_op_preamble;

    if (gctx->src1_hadamard_n) {
        for (uint32_t ib = 0; ib < num_rows; ib++) {
            uint8_t * s1_ptr = (uint8_t *) src1 + (ib * src1_row_size_aligned);
            hvx_fwht_blocks_f32_inplace(s1_ptr, (uint32_t) nc, gctx->src1_hadamard_n);
        }
    }

    const uint32_t epv = 128 / sizeof(float);
    if ((nc & (epv - 1)) == 0 &&
        src0_row_size_aligned == (size_t) nc * sizeof(float) &&
        src1_row_size_aligned == (size_t) nc * sizeof(float) &&
        dst_row_size_aligned  == (size_t) nc * sizeof(float)) {
        hvx_sigglu_f32_vec((HVX_Vector *) dst, (const HVX_Vector *) src0, (const HVX_Vector *) src1,
                           num_rows * ((uint32_t) nc / epv));
        return;
    }

    for (uint32_t ib = 0; ib < num_rows; ib++) {
        const uint8_t * restrict src0_ptr = (const uint8_t *) src0 + (ib * src0_row_size_aligned);
        const uint8_t * restrict src1_ptr = (const uint8_t *) src1 + (ib * src1_row_size_aligned);
        uint8_t * restrict dst_ptr        = (uint8_t *) dst + (ib * dst_row_size_aligned);

        hvx_sigglu_f32_aa(dst_ptr, src0_ptr, src1_ptr, nc);
    }
}

static __attribute__((noinline)) void rms_sigglu_128_apply_rows_f32(
        HVX_Vector * restrict vdst,
        const HVX_Vector * restrict vsrc0,
        const HVX_Vector * restrict vsrc1,
        const HVX_Vector * restrict vw,
        const int32_t * restrict scales,
        const uint32_t n_rows) {
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (uint32_t k = 0; k < n_rows; ++k) {
        const HVX_Vector * restrict s0 = vsrc0 + k * 4u;
        const HVX_Vector * restrict s1 = vsrc1 + k * 4u;
        HVX_Vector * restrict d        = vdst  + k * 4u;

        HVX_Vector g0, g1, g2, g3;
        hvx_vec_sigmoid_f32x4(s0[0], s0[1], s0[2], s0[3], &g0, &g1, &g2, &g3);

        // Keep vw[0..3] loads anchored after sigmoid so LLVM LICM does not pin 4 extra
        // registers across the 4-way NR loop (0 spills!).
        __asm__ volatile("" : "+r"(vw));
        const HVX_Vector scale_v = Q6_V_vsplat_R(scales[k]);
        const HVX_Vector gw0 = Q6_Vqf32_vmpy_VsfVsf(g0, vw[0]);
        const HVX_Vector gw1 = Q6_Vqf32_vmpy_VsfVsf(g1, vw[1]);
        const HVX_Vector gw2 = Q6_Vqf32_vmpy_VsfVsf(g2, vw[2]);
        const HVX_Vector gw3 = Q6_Vqf32_vmpy_VsfVsf(g3, vw[3]);

        d[0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s1[0], scale_v), gw0));
        d[1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s1[1], scale_v), gw1));
        d[2] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s1[2], scale_v), gw2));
        d[3] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s1[3], scale_v), gw3));
    }
}

static __attribute__((noinline)) void rms_swiglu_128_apply_rows_f32(
        HVX_Vector * restrict vdst,
        const HVX_Vector * restrict vsrc0,
        const HVX_Vector * restrict vsrc1,
        const HVX_Vector * restrict vw,
        const int32_t * restrict scales,
        const uint32_t n_rows) {
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (uint32_t k = 0; k < n_rows; ++k) {
        const HVX_Vector * restrict s0 = vsrc0 + k * 4u;
        const HVX_Vector * restrict s1 = vsrc1 + k * 4u;
        HVX_Vector * restrict d        = vdst  + k * 4u;

        HVX_Vector g0, g1, g2, g3;
        hvx_vec_sigmoid_f32x4(s0[0], s0[1], s0[2], s0[3], &g0, &g1, &g2, &g3);

        __asm__ volatile("" : "+r"(vw));
        const HVX_Vector min_exp = hvx_vec_splat_f32(-85.0f);
        const HVX_Vector v_zero  = Q6_V_vzero();
        const HVX_Vector z0 = s0[0], z1 = s0[1], z2 = s0[2], z3 = s0[3];
        g0 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(z0, min_exp), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(z0, g0)), v_zero);
        g1 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(z1, min_exp), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(z1, g1)), v_zero);
        g2 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(z2, min_exp), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(z2, g2)), v_zero);
        g3 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(z3, min_exp), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(z3, g3)), v_zero);

        const HVX_Vector scale_v = Q6_V_vsplat_R(scales[k]);
        const HVX_Vector gw0 = Q6_Vqf32_vmpy_VsfVsf(g0, vw[0]);
        const HVX_Vector gw1 = Q6_Vqf32_vmpy_VsfVsf(g1, vw[1]);
        const HVX_Vector gw2 = Q6_Vqf32_vmpy_VsfVsf(g2, vw[2]);
        const HVX_Vector gw3 = Q6_Vqf32_vmpy_VsfVsf(g3, vw[3]);

        d[0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s1[0], scale_v), gw0));
        d[1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s1[1], scale_v), gw1));
        d[2] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s1[2], scale_v), gw2));
        d[3] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s1[3], scale_v), gw3));
    }
}

static __attribute__((noinline)) void rms_glu_128_calc_scales_f32(
        int32_t * restrict scales,
        const HVX_Vector * restrict vsrc1,
        const uint32_t n_rows,
        const float eps,
        const float rms_scale) {
    const HVX_Vector v_denom  = hvx_vec_splat_f32(1.0f / 128.0f);
    const HVX_Vector v_eps    = hvx_vec_splat_f32(eps);
    const HVX_Vector v_rscale = hvx_vec_splat_f32(rms_scale);
    const bool has_rscale     = (rms_scale != 0.0f);

    uint32_t ib = 0;
    for (; ib + 4u <= n_rows; ib += 4u) {
        HVX_Vector_x4 sums_x4;
        #pragma unroll
        for (uint32_t k = 0; k < 4u; ++k) {
            const HVX_Vector * restrict s1 = vsrc1 + (ib + k) * 4u;
            HVX_Vector s01 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s1[0], s1[0]), Q6_Vqf32_vmpy_VsfVsf(s1[1], s1[1]));
            HVX_Vector s23 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s1[2], s1[2]), Q6_Vqf32_vmpy_VsfVsf(s1[3], s1[3]));
            sums_x4.v[k] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(s01, s23));
        }

        const HVX_Vector sum4      = hvx_vec_reduce_sum_f32x4(sums_x4);
        const HVX_Vector mean_eps4 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sum4, v_denom), v_eps);
        HVX_Vector scale4          = hvx_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(mean_eps4));
        if (has_rscale) {
            scale4 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(scale4, v_rscale));
        }

        scales[ib + 0] = Q6_R_vextract_VR(scale4, 0);
        scales[ib + 1] = Q6_R_vextract_VR(scale4, 4);
        scales[ib + 2] = Q6_R_vextract_VR(scale4, 8);
        scales[ib + 3] = Q6_R_vextract_VR(scale4, 12);
    }

    for (; ib < n_rows; ++ib) {
        const HVX_Vector * restrict s1 = vsrc1 + ib * 4u;
        HVX_Vector s01      = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s1[0], s1[0]), Q6_Vqf32_vmpy_VsfVsf(s1[1], s1[1]));
        HVX_Vector s23      = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s1[2], s1[2]), Q6_Vqf32_vmpy_VsfVsf(s1[3], s1[3]));
        HVX_Vector sum_v    = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(s01, s23)));
        HVX_Vector mean_eps = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sum_v, v_denom), v_eps);
        HVX_Vector scale_v  = hvx_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(mean_eps));
        if (has_rscale) {
            scale_v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(scale_v, v_rscale));
        }
        scales[ib] = Q6_R_vextract_VR(scale_v, 0);
    }
}

// Fused GDN output gate:
//   silu_gate == false: dst[r] = sigmoid(src0[r]) * (rms_norm(src1[r], eps, scale) * weight)
//   silu_gate == true:  dst[r] = silu(src0[r])    * (rms_norm(src1[r], eps, scale) * weight)
// Specialized for nc == 128 (4 HVX vectors per row, 0 HVX spills).
static __attribute__((noinline)) void rms_glu_128_f32_rows(
        HVX_Vector * restrict vdst,
        const HVX_Vector * restrict vsrc0,
        const HVX_Vector * restrict vsrc1,
        const HVX_Vector * restrict vw,
        const uint32_t num_rows,
        const float eps,
        const float rms_scale,
        const bool silu_gate) {
    int32_t scales[32];
    for (uint32_t off = 0; off < num_rows; off += 32u) {
        const uint32_t chunk = (num_rows - off < 32u) ? (num_rows - off) : 32u;
        rms_glu_128_calc_scales_f32(scales, vsrc1 + off * 4u, chunk, eps, rms_scale);
        if (!silu_gate) {
            rms_sigglu_128_apply_rows_f32(vdst + off * 4u, vsrc0 + off * 4u, vsrc1 + off * 4u, vw, scales, chunk);
        } else {
            rms_swiglu_128_apply_rows_f32(vdst + off * 4u, vsrc0 + off * 4u, vsrc1 + off * 4u, vw, scales, chunk);
        }
    }
}

static void rms_sigglu_f32(const float * restrict src0,
                           const float * restrict src1,
                           float * restrict dst,
                           const uint32_t num_rows,
                           const struct htp_glu_context * gctx) {
    rms_glu_128_f32_rows((HVX_Vector *) dst, (const HVX_Vector *) src0, (const HVX_Vector *) src1,
                         (const HVX_Vector *) gctx->vtcm_weight, num_rows, gctx->rms_eps, gctx->rms_scale, false);
}

static void rms_swiglu_f32(const float * restrict src0,
                           const float * restrict src1,
                           float * restrict dst,
                           const uint32_t num_rows,
                           const struct htp_glu_context * gctx) {
    rms_glu_128_f32_rows((HVX_Vector *) dst, (const HVX_Vector *) src0, (const HVX_Vector *) src1,
                         (const HVX_Vector *) gctx->vtcm_weight, num_rows, gctx->rms_eps, gctx->rms_scale, true);
}

static __attribute__((noinline)) void glu_sigmoid_f16_row(uint8_t * dst, const uint8_t * src, uint32_t n) {
    hvx_sigmoid_f16_aa(dst, src, n);
}

static __attribute__((noinline)) void glu_mul_mul_f16_row(uint8_t * dst,
                                                          const uint8_t * src0,
                                                          const uint8_t * src1,
                                                          const uint8_t * src2,
                                                          uint32_t n) {
    hvx_mul_mul_f16_aa(dst, src0, src1, src2, n);
}

static __attribute__((noinline)) void glu_oai_prep_f16_row(uint8_t * restrict dst,
                                                           uint8_t * restrict src0,
                                                           uint8_t * restrict src1,
                                                           uint32_t n,
                                                           _Float16 alpha,
                                                           _Float16 limit) {
    hvx_min_scalar_f16(src0, src0, limit, n);
    hvx_clamp_scalar_f16(src1, src1, -limit, limit, n);
    hvx_add_scalar_f16(src1, src1, (_Float16) 1.0f, n);
    hvx_mul_scalar_f16(dst, src0, alpha, n);
}

static __attribute__((noinline)) void glu_clamp_prep_f16_row(uint8_t * restrict src0,
                                                             uint8_t * restrict src1,
                                                             uint32_t n,
                                                             _Float16 limit) {
    hvx_min_scalar_f16(src0, src0, limit, n);
    hvx_clamp_scalar_f16(src1, src1, -limit, limit, n);
}

// swiglu(x) = x1 * sigmoid(x0)
static void swiglu_f16(const _Float16 * restrict src0,
                       const _Float16 * restrict src1,
                       _Float16 * restrict dst,
                       const uint32_t num_rows,
                       const struct htp_glu_context * gctx) {
    htp_glu_op_preamble;

    for (uint32_t ib = 0; ib < num_rows; ib++) {
        const uint8_t * restrict src0_ptr = (const uint8_t *) src0 + (ib * src0_row_size_aligned);
        const uint8_t * restrict src1_ptr = (const uint8_t *) src1 + (ib * src1_row_size_aligned);
        uint8_t * restrict dst_ptr        = (uint8_t *) dst + (ib * dst_row_size_aligned);

        glu_sigmoid_f16_row(dst_ptr, src0_ptr, nc);
        glu_mul_mul_f16_row(dst_ptr, src0_ptr, dst_ptr, src1_ptr, nc);
    }
}

// out = x * sigmoid(alpha * x) * (clamp(y, -limit, limit) + 1.f)
static void swiglu_oai_f16(const _Float16 * restrict src0,
                           const _Float16 * restrict src1,
                           _Float16 * restrict dst,
                           const uint32_t num_rows,
                           const struct htp_glu_context * gctx) {
    htp_glu_op_preamble;
    const _Float16 alpha = (_Float16) ((const float *) (gctx->octx->op_params))[2];
    const _Float16 limit = (_Float16) ((const float *) (gctx->octx->op_params))[3];

    for (uint32_t ib = 0; ib < num_rows; ib++) {
        uint8_t * restrict src0_ptr = (uint8_t *) src0 + (ib * src0_row_size_aligned);
        uint8_t * restrict src1_ptr = (uint8_t *) src1 + (ib * src1_row_size_aligned);
        uint8_t * restrict dst_ptr  = (uint8_t *) dst + (ib * dst_row_size_aligned);

        glu_oai_prep_f16_row(dst_ptr, src0_ptr, src1_ptr, nc, alpha, limit);
        glu_sigmoid_f16_row(dst_ptr, dst_ptr, nc);
        glu_mul_mul_f16_row(dst_ptr, src0_ptr, dst_ptr, src1_ptr, nc);
    }
}

static void swiglu_clamp_f16(const _Float16 * restrict src0,
                             const _Float16 * restrict src1,
                             _Float16 * restrict dst,
                             const uint32_t                 num_rows,
                             const struct htp_glu_context * gctx) {
    htp_glu_op_preamble;
    const _Float16 limit = (_Float16) ((const float *) (gctx->octx->op_params))[3];

    for (uint32_t ib = 0; ib < num_rows; ib++) {
        uint8_t * restrict src0_ptr = (uint8_t *) src0 + (ib * src0_row_size_aligned);
        uint8_t * restrict src1_ptr = (uint8_t *) src1 + (ib * src1_row_size_aligned);
        uint8_t * restrict dst_ptr  = (uint8_t *) dst + (ib * dst_row_size_aligned);

        glu_clamp_prep_f16_row(src0_ptr, src1_ptr, nc, limit);
        glu_sigmoid_f16_row(dst_ptr, src0_ptr, nc);
        glu_mul_mul_f16_row(dst_ptr, src0_ptr, dst_ptr, src1_ptr, nc);
    }
}

// geglu(x, g) = gelu(x) * g, gelu via tanh approximation
static void geglu_f16(const _Float16 * restrict src0,
                      const _Float16 * restrict src1,
                      _Float16 * restrict dst,
                      const uint32_t num_rows,
                      const struct htp_glu_context * gctx) {
    htp_glu_op_preamble;

    for (uint32_t ib = 0; ib < num_rows; ib++) {
        const uint8_t * restrict src0_ptr = (const uint8_t *) src0 + (ib * src0_row_size_aligned);
        const uint8_t * restrict src1_ptr = (const uint8_t *) src1 + (ib * src1_row_size_aligned);
        uint8_t * restrict dst_ptr        = (uint8_t *) dst + (ib * dst_row_size_aligned);

        hvx_geglu_f16_aa(dst_ptr, src0_ptr, src1_ptr, nc);
    }
}

static inline void hvx_reglu_f16_aa(uint8_t * restrict dst, const uint8_t * restrict src0, const uint8_t * restrict src1, uint32_t n) {
    assert((unsigned long) dst  % 128 == 0);
    assert((unsigned long) src0 % 128 == 0);
    assert((unsigned long) src1 % 128 == 0);

    HVX_Vector * restrict vdst        = (HVX_Vector *) dst;
    const HVX_Vector * restrict vsrc0 = (const HVX_Vector *) src0;
    const HVX_Vector * restrict vsrc1 = (const HVX_Vector *) src1;

    const uint32_t epv  = 128 / sizeof(_Float16);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;

    const HVX_Vector v_zero = Q6_V_vzero();

    uint32_t i = 0;

    _Pragma("unroll(4)")
    for (; i < nvec; i++) {
        HVX_Vector x = Q6_Vhf_vmax_VhfVhf(vsrc0[i], v_zero);
        vdst[i]      = hvx_vec_mul_f16_f16(x, vsrc1[i]);
    }

    if (nloe) {
        HVX_Vector x   = Q6_Vhf_vmax_VhfVhf(vsrc0[i], v_zero);
        HVX_Vector res = hvx_vec_mul_f16_f16(x, vsrc1[i]);
        hvx_vec_store_a((void *) &vdst[i], nloe * sizeof(_Float16), res);
    }
}

// reglu(x, g) = relu(x) * g
static void reglu_f16(const _Float16 * restrict src0,
                      const _Float16 * restrict src1,
                      _Float16 * restrict dst,
                      const uint32_t num_rows,
                      const struct htp_glu_context * gctx) {
    htp_glu_op_preamble;

    for (uint32_t ib = 0; ib < num_rows; ib++) {
        const uint8_t * restrict src0_ptr = (const uint8_t *) src0 + (ib * src0_row_size_aligned);
        const uint8_t * restrict src1_ptr = (const uint8_t *) src1 + (ib * src1_row_size_aligned);
        uint8_t * restrict dst_ptr        = (uint8_t *) dst + (ib * dst_row_size_aligned);

        hvx_reglu_f16_aa(dst_ptr, src0_ptr, src1_ptr, nc);
    }
}

static __attribute__((noinline)) void hvx_sigglu_f16_vec(HVX_Vector * restrict vdst,
                                                         const HVX_Vector * restrict vsrc0,
                                                         const HVX_Vector * restrict vsrc1,
                                                         uint32_t nvec) {
    for (uint32_t i = 0; i < nvec; i++) {
        HVX_Vector sig = hvx_vec_fast_sigmoid_f16(vsrc0[i]);
        vdst[i]        = hvx_vec_mul_f16_f16(sig, vsrc1[i]);
    }
}

static __attribute__((noinline)) void hvx_sigglu_f16_tail(HVX_Vector * restrict vdst,
                                                          const HVX_Vector * restrict vsrc0,
                                                          const HVX_Vector * restrict vsrc1,
                                                          uint32_t nloe) {
    HVX_Vector sig = hvx_vec_fast_sigmoid_f16(vsrc0[0]);
    HVX_Vector res = hvx_vec_mul_f16_f16(sig, vsrc1[0]);
    hvx_vec_store_a((void *) vdst, nloe * sizeof(_Float16), res);
}

static inline void hvx_sigglu_f16_aa(uint8_t * restrict dst, const uint8_t * restrict src0, const uint8_t * restrict src1, uint32_t n) {
    assert((unsigned long) dst  % 128 == 0);
    assert((unsigned long) src0 % 128 == 0);
    assert((unsigned long) src1 % 128 == 0);

    HVX_Vector * restrict vdst        = (HVX_Vector *) dst;
    const HVX_Vector * restrict vsrc0 = (const HVX_Vector *) src0;
    const HVX_Vector * restrict vsrc1 = (const HVX_Vector *) src1;

    const uint32_t epv  = 128 / sizeof(_Float16);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;

    if (nvec) {
        hvx_sigglu_f16_vec(vdst, vsrc0, vsrc1, nvec);
    }
    if (nloe) {
        hvx_sigglu_f16_tail(vdst + nvec, vsrc0 + nvec, vsrc1 + nvec, nloe);
    }
}

// sigglu(x, g) = sigmoid(x) * g
static void sigglu_f16(const _Float16 * restrict src0,
                       const _Float16 * restrict src1,
                       _Float16 * restrict dst,
                       const uint32_t num_rows,
                       const struct htp_glu_context * gctx) {
    htp_glu_op_preamble;

    for (uint32_t ib = 0; ib < num_rows; ib++) {
        const uint8_t * restrict src0_ptr = (const uint8_t *) src0 + (ib * src0_row_size_aligned);
        const uint8_t * restrict src1_ptr = (const uint8_t *) src1 + (ib * src1_row_size_aligned);
        uint8_t * restrict dst_ptr        = (uint8_t *) dst + (ib * dst_row_size_aligned);

        hvx_sigglu_f16_aa(dst_ptr, src0_ptr, src1_ptr, nc);
    }
}

#define DEFINE_GLU_PER_THREAD(TYPE, SUFFIX)                                                                            \
    static void glu_##SUFFIX##_per_hvx(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {     \
        struct htp_glu_context * gctx = (struct htp_glu_context *) data;                                               \
        htp_glu_preamble;                                                                                              \
                                                                                                                       \
        struct htp_thread_trace * tr = th->trace;                                                                      \
                                                                                                                       \
        size_t src0_row_size = gctx->src0_row_size;                                                                    \
        size_t src1_row_size = gctx->src1_row_size;                                                                    \
        size_t dst_row_size  = gctx->dst_row_size;                                                                     \
                                                                                                                       \
        size_t src0_row_stride = gctx->src0_row_stride;                                                                \
        size_t src1_row_stride = gctx->src1_row_stride;                                                                \
                                                                                                                       \
        const uint32_t src0_nrows            = gctx->src0_nrows;                                                       \
        const uint32_t src0_nrows_per_hvx    = gctx->src0_nrows_per_hvx;                                               \
                                                                                                                       \
        const uint32_t src0_start_row = gctx->row_start + src0_nrows_per_hvx * ith;                                    \
        const uint32_t src0_end_row   = MIN(src0_start_row + src0_nrows_per_hvx, gctx->row_start + src0_nrows);        \
                                                                                                                       \
        /* no work for this thread */                                                                                  \
        if (src0_start_row >= src0_end_row) {                                                                          \
            return;                                                                                                    \
        }                                                                                                              \
                                                                                                                       \
        const dma_addr_t data_src0 = gctx->data_src0;                                                                  \
        const dma_addr_t data_src1 = gctx->data_src1;                                                                  \
        const dma_addr_t data_dst  = gctx->data_dst;                                                                   \
                                                                                                                       \
        const size_t src0_row_size_aligned = gctx->src0_row_size_aligned;                                              \
        const size_t src1_row_size_aligned = gctx->src1_row_size_aligned;                                              \
        const size_t dst_row_size_aligned  = gctx->dst_row_size_aligned;                                               \
                                                                                                                       \
        uint8_t * restrict src0_spad_data = gctx->vtcm_src0 + (ith * gctx->vtcm_src0_size_per_hvx);                    \
        uint8_t * restrict src1_spad_data = gctx->vtcm_src1 + (ith * gctx->vtcm_src1_size_per_hvx);                    \
        uint8_t * restrict dst_spad_data  = gctx->vtcm_dst  + (ith * gctx->vtcm_dst_size_per_hvx);                     \
                                                                                                                       \
        size_t src0_spad_half_size = gctx->src0_spad_half_size;                                                        \
        size_t src1_spad_half_size = gctx->src1_spad_half_size;                                                        \
        size_t dst_spad_half_size  = gctx->dst_spad_half_size;                                                         \
                                                                                                                       \
        const int BLOCK = gctx->block;                                                                                 \
                                                                                                                       \
        dma_queue * dma_q = th->dma_q;                                                                                 \
        glu_compute_##SUFFIX##_fn_t compute = (glu_compute_##SUFFIX##_fn_t) gctx->compute;                             \
                                                                                                                       \
        for (uint32_t ir = src0_start_row, spad_idx = 0; ir < src0_end_row && spad_idx < 2; ir += BLOCK, spad_idx++) { \
            const uint32_t block_size = MIN(BLOCK, src0_end_row - ir);                                                 \
                                                                                                                       \
            /* Dummy DMA transation for sequencing (interleaving dst,src,dst,...) */                                   \
            dma_queue_push(dma_q,                                                                                      \
                           dma_make_data(data_dst, dst_spad_data + (spad_idx * dst_spad_half_size)),                   \
                           dst_row_size, dst_row_size_aligned, dst_row_size, 0);                                       \
                                                                                                                       \
            dma_queue_push(dma_q,                                                                                      \
                dma_make_data(src0_spad_data + (spad_idx * src0_spad_half_size), data_src0 + (ir * src0_row_stride)),  \
                src0_row_size_aligned, src0_row_stride, src0_row_size, block_size);                                    \
                                                                                                                       \
            dma_queue_push(dma_q,                                                                                      \
                dma_make_data(src1_spad_data + (spad_idx * src1_spad_half_size), data_src1 + (ir * src1_row_stride)),  \
                src1_row_size_aligned, src1_row_stride, src1_row_size, block_size);                                    \
        }                                                                                                              \
                                                                                                                       \
        for (uint32_t ir = src0_start_row; ir < src0_end_row; ir += BLOCK) {                                           \
            const uint32_t block_size = MIN(BLOCK, src0_end_row - ir);                                                 \
                                                                                                                       \
            TYPE * dst_spad  = (TYPE *) dma_queue_pop(dma_q).src;                                                      \
            TYPE * src0_spad = (TYPE *) dma_queue_pop(dma_q).dst;                                                      \
            TYPE * src1_spad = (TYPE *) dma_queue_pop(dma_q).dst;                                                      \
                                                                                                                       \
            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ir);                                                     \
            compute(src0_spad, src1_spad, dst_spad, block_size, gctx);                                                 \
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ir);                                                      \
                                                                                                                       \
            dma_queue_push(dma_q, dma_make_data(data_dst + (ir * dst_row_size), dst_spad),                             \
                           dst_row_size, dst_row_size_aligned, dst_row_size, block_size);                              \
                                                                                                                       \
            /* prefetch N+2 loop iteration if any */                                                                   \
            const uint32_t pref_block = (ir + BLOCK * 2);                                                              \
            if (pref_block < src0_end_row) {                                                                           \
                const uint32_t pref_block_size = MIN(BLOCK, src0_end_row - pref_block);                                \
                dma_queue_push(dma_q, dma_make_data(src0_spad, data_src0 + (pref_block * src0_row_stride)),            \
                               src0_row_size_aligned, src0_row_stride, src0_row_size, pref_block_size);                \
                dma_queue_push(dma_q, dma_make_data(src1_spad, data_src1 + (pref_block * src1_row_stride)),            \
                               src1_row_size_aligned, src1_row_stride, src1_row_size, pref_block_size);                \
            }                                                                                                          \
        }                                                                                                              \
                                                                                                                       \
        dma_queue_flush(dma_q);                                                                                        \
    }

DEFINE_GLU_PER_THREAD(float, f32)
DEFINE_GLU_PER_THREAD(_Float16, f16)

// General 3D strided-src0 GLU worker (used by HTP_GLU_VARIANT_STRIDED_3D when
// src0->ne[2] > 1 and src0->nb[2] != src0->ne[1] * src0->nb[1], while src1/dst
// are contiguous [ne0, ne1, ne2]). Chunks rows along i1 within each i2 plane so
// every chunk uses a single 2D strided DMA with stride src0->nb[1].
static void glu_f32_strided3d_per_hvx(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct htp_glu_context * gctx = (struct htp_glu_context *) data;
    htp_glu_preamble;

    struct htp_thread_trace * tr = th->trace;

    const size_t src0_row_size   = gctx->src0_row_size;
    const size_t src1_row_size   = gctx->src1_row_size;
    const size_t dst_row_size    = gctx->dst_row_size;
    const size_t src0_row_stride = gctx->src0_row_stride;
    const size_t src1_row_stride = gctx->src1_row_stride;

    const uint32_t src0_nrows         = gctx->src0_nrows;
    const uint32_t src0_nrows_per_hvx = gctx->src0_nrows_per_hvx;

    const uint32_t src0_start_row = gctx->row_start + src0_nrows_per_hvx * ith;
    const uint32_t src0_end_row   = MIN(src0_start_row + src0_nrows_per_hvx, gctx->row_start + src0_nrows);

    if (src0_start_row >= src0_end_row || ne01 == 0) {
        return;
    }

    const dma_addr_t data_src0 = gctx->data_src0;
    const dma_addr_t data_src1 = gctx->data_src1;
    const dma_addr_t data_dst  = gctx->data_dst;

    const size_t src0_row_size_aligned = gctx->src0_row_size_aligned;
    const size_t src1_row_size_aligned = gctx->src1_row_size_aligned;
    const size_t dst_row_size_aligned  = gctx->dst_row_size_aligned;

    uint8_t * restrict src0_spad_data = gctx->vtcm_src0 + (ith * gctx->vtcm_src0_size_per_hvx);
    uint8_t * restrict src1_spad_data = gctx->vtcm_src1 + (ith * gctx->vtcm_src1_size_per_hvx);
    uint8_t * restrict dst_spad_data  = gctx->vtcm_dst  + (ith * gctx->vtcm_dst_size_per_hvx);

    const size_t src0_spad_half_size = gctx->src0_spad_half_size;
    const size_t src1_spad_half_size = gctx->src1_spad_half_size;
    const size_t dst_spad_half_size  = gctx->dst_spad_half_size;

    const uint32_t BLOCK = gctx->block;

    dma_queue * dma_q = th->dma_q;
    glu_compute_f32_fn_t compute = (glu_compute_f32_fn_t) gctx->compute;

    uint32_t pref_ir = src0_start_row;
    for (uint32_t spad_idx = 0; pref_ir < src0_end_row && spad_idx < 2; spad_idx++) {
        const uint32_t p_i2 = pref_ir / ne01;
        const uint32_t p_i1 = pref_ir - p_i2 * ne01;
        const uint32_t chunk = MIN(BLOCK, MIN(src0_end_row - pref_ir, ne01 - p_i1));
        const dma_addr_t p_src0_addr = data_src0 + (uint64_t) p_i2 * nb02 + (uint64_t) p_i1 * src0_row_stride;

        dma_queue_push(dma_q,
                       dma_make_data(data_dst, dst_spad_data + (spad_idx * dst_spad_half_size)),
                       dst_row_size, dst_row_size_aligned, dst_row_size, 0);
        dma_queue_push(dma_q,
                       dma_make_data(src0_spad_data + (spad_idx * src0_spad_half_size), p_src0_addr),
                       src0_row_size_aligned, src0_row_stride, src0_row_size, chunk);
        dma_queue_push(dma_q,
                       dma_make_data(src1_spad_data + (spad_idx * src1_spad_half_size), data_src1 + (uint64_t) pref_ir * src1_row_stride),
                       src1_row_size_aligned, src1_row_stride, src1_row_size, chunk);
        pref_ir += chunk;
    }

    for (uint32_t ir = src0_start_row; ir < src0_end_row; ) {
        const uint32_t c_i2  = ir / ne01;
        const uint32_t c_i1  = ir - c_i2 * ne01;
        const uint32_t chunk = MIN(BLOCK, MIN(src0_end_row - ir, ne01 - c_i1));

        float * dst_spad  = (float *) dma_queue_pop(dma_q).src;
        float * src0_spad = (float *) dma_queue_pop(dma_q).dst;
        float * src1_spad = (float *) dma_queue_pop(dma_q).dst;

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ir);
        compute(src0_spad, src1_spad, dst_spad, chunk, gctx);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ir);

        dma_queue_push(dma_q, dma_make_data(data_dst + (uint64_t) ir * dst_row_size, dst_spad),
                       dst_row_size, dst_row_size_aligned, dst_row_size, chunk);

        if (pref_ir < src0_end_row) {
            const uint32_t p_i2  = pref_ir / ne01;
            const uint32_t p_i1  = pref_ir - p_i2 * ne01;
            const uint32_t pchunk = MIN(BLOCK, MIN(src0_end_row - pref_ir, ne01 - p_i1));
            const dma_addr_t p_src0_addr = data_src0 + (uint64_t) p_i2 * nb02 + (uint64_t) p_i1 * src0_row_stride;

            dma_queue_push(dma_q, dma_make_data(src0_spad, p_src0_addr),
                           src0_row_size_aligned, src0_row_stride, src0_row_size, pchunk);
            dma_queue_push(dma_q, dma_make_data(src1_spad, data_src1 + (uint64_t) pref_ir * src1_row_stride),
                           src1_row_size_aligned, src1_row_stride, src1_row_size, pchunk);
            pref_ir += pchunk;
        }
        ir += chunk;
    }

    dma_queue_flush(dma_q);
}

static int execute_op_glu_f32(struct htp_ops_context * octx) {
    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * src1 = octx->src[1];
    const struct htp_tensor * dst  = octx->dst;

    glu_compute_f32_fn_t compute_fn = NULL;
    const char *         op_type    = NULL;

    switch (octx->op) {
        case HTP_OP_GLU_SWIGLU:
            if (octx->op_params[15] == HTP_GLU_VARIANT_RMS_SIGMOID) {
                compute_fn = rms_swiglu_f32;
                op_type    = "rms-swiglu-f32";
            } else {
                compute_fn = swiglu_f32;
                op_type    = "swiglu-f32";
            }
            break;

        case HTP_OP_GLU_SWIGLU_OAI:
            compute_fn = swiglu_oai_f32;
            op_type    = "swiglu-oai-f32";
            break;

        case HTP_OP_GLU_SWIGLU_CLAMP:
            compute_fn = swiglu_clamp_f32;
            op_type    = "swiglu-clamp-f32";
            break;

        case HTP_OP_GLU_GEGLU:
            compute_fn = geglu_f32;
            op_type    = "geglu-f32";
            break;

        case HTP_OP_GLU_GEGLU_QUICK:
            compute_fn = geglu_quick_f32;
            op_type    = "geglu-quick-f32";
            break;

        case HTP_OP_GLU_GEGLU_ERF:
            compute_fn = geglu_erf_f32;
            op_type    = "geglu-erf-f32";
            break;

        case HTP_OP_GLU_REGLU:
            compute_fn = reglu_f32;
            op_type    = "reglu-f32";
            break;

        case HTP_OP_GLU_SIGMOID:
            if (octx->op_params[15] == HTP_GLU_VARIANT_RMS_SIGMOID) {
                compute_fn = rms_sigglu_f32;
                op_type    = "rms-sigglu-f32";
            } else {
                compute_fn = sigglu_f32;
                op_type    = "sigglu-f32";
            }
            break;

        default:
            FARF(ERROR, "Unsupported GLU Op %u\n", octx->op);
            return HTP_STATUS_NO_SUPPORT;
    }

    const struct htp_glu_kernel_params * kparams = (const struct htp_glu_kernel_params *) octx->kernel_params;
    if (kparams->src1_hadamard_n != 0u) {
        return HTP_STATUS_NO_SUPPORT;
    }

    if (!htp_ops_context_set_n_hvx(octx, kparams->n_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const uint32_t src0_nrows = src0->ne[1] * src0->ne[2] * src0->ne[3];
    const size_t dst_row_size = dst->ne[0] * SIZEOF_FP32;

    uint32_t row_start = 0;
    uint32_t nrows     = src0_nrows;

    if (octx->ctx->mdev.count > 1) {
        uint32_t rows_per_chunk = 0;
        htp_tensor_mdev_rows_per_chunk(dst, sizeof(float), (uint32_t) dst_row_size, &rows_per_chunk);
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(src0_nrows, rows_per_chunk, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        row_start = range.start;
        nrows     = range.count;
    }

    if (nrows == 0) {
        return HTP_STATUS_OK;
    }

    const uint32_t n_hvx = octx->n_hvx;

    // row_size   = bytes of useful data per row (what the kernel touches / what DMA copies).
    // row_stride = bytes between successive rows in DDR (may exceed row_size for non-contig src).
    const size_t nc_bytes        = dst_row_size;
    const size_t src0_row_size   = nc_bytes;
    const size_t src1_row_size   = nc_bytes;
    const size_t src0_row_stride = src0->nb[1];
    const size_t src1_row_stride = src1 ? src1->nb[1] : src0->nb[1];

    struct htp_glu_vtcm_layout L;
    htp_glu_vtcm_layout_build(&L, dst_row_size, n_hvx, kparams->vtcm_row_per_hvx);

    const size_t src0_row_size_aligned = L.row_size_aligned;
    const size_t src1_row_size_aligned = L.row_size_aligned;
    const size_t dst_row_size_aligned  = L.row_size_aligned;

    // Make sure the reserved vtcm size is sufficient
    if (kparams->vtcm_row_per_hvx == 0 || octx->ctx->vtcm_size < kparams->vtcm_size) {
        FARF(ERROR, "glu-%s : current VTCM reservation %zu is too small for even 1 row per thread, needed at least %zu\n", op_type, octx->ctx->vtcm_size,
             (src0_row_size_aligned + src1_row_size_aligned + dst_row_size_aligned) * n_hvx);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    if (src1) {
        FARF(HIGH, "%s: %ux%ux%ux%u x %ux%ux%ux%u -> %ux%ux%ux%u : src0-vtcm-size %zu src1-vtcm-size %zu dst-vtcm-size %zu\n",
             op_type, src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3], src1->ne[0], src1->ne[1], src1->ne[2],
             src1->ne[3], dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3], L.src0_bytes_per_hvx * n_hvx,
             L.src1_bytes_per_hvx * n_hvx, L.dst_bytes_per_hvx * n_hvx);
    } else {
        FARF(HIGH, "%s: %ux%ux%ux%u -> %ux%ux%ux%u : src0-vtcm-size %zu src1-vtcm-size %zu dst-vtcm-size %zu\n", op_type,
             src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3], dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3],
             L.src0_bytes_per_hvx * n_hvx, L.src1_bytes_per_hvx * n_hvx, L.dst_bytes_per_hvx * n_hvx);
    }

    // Prepare context
    struct htp_glu_context gctx;
    gctx.octx    = octx;
    gctx.compute = (void *) compute_fn;
    gctx.op_str  = op_type;

    gctx.src0_nrows_per_hvx = fastdiv(nrows + n_hvx - 1, &octx->n_hvx_div);

    gctx.src0_row_size = src0_row_size;
    gctx.src1_row_size = src1_row_size;
    gctx.dst_row_size  = dst_row_size;

    gctx.src0_row_size_aligned = src0_row_size_aligned;
    gctx.src1_row_size_aligned = src1_row_size_aligned;
    gctx.dst_row_size_aligned  = dst_row_size_aligned;

    gctx.src0_row_stride = src0_row_stride;
    gctx.src1_row_stride = src1_row_stride;

    uint8_t * const base = (uint8_t *) octx->ctx->vtcm_base;
    gctx.vtcm_src0 = VTCM_LAYOUT_PTR(uint8_t, base, L.off_src0);
    gctx.vtcm_src1 = VTCM_LAYOUT_PTR(uint8_t, base, L.off_src1);
    gctx.vtcm_dst  = VTCM_LAYOUT_PTR(uint8_t, base, L.off_dst);

    gctx.vtcm_src0_size_per_hvx = (uint32_t) L.src0_bytes_per_hvx;
    gctx.vtcm_src1_size_per_hvx = (uint32_t) L.src1_bytes_per_hvx;
    gctx.vtcm_dst_size_per_hvx  = (uint32_t) L.dst_bytes_per_hvx;

    gctx.src0_spad_half_size = gctx.vtcm_src0_size_per_hvx >> 1;
    gctx.src1_spad_half_size = gctx.vtcm_src1_size_per_hvx >> 1;
    gctx.dst_spad_half_size  = gctx.vtcm_dst_size_per_hvx  >> 1;

    gctx.block      = L.block;
    gctx.src0_nrows = nrows;
    gctx.row_start  = row_start;

    gctx.nc = dst->ne[0];

    // Addresses and GLU logic
    dma_addr_t data_src0 = src0->data;
    dma_addr_t data_src1 = src1 ? src1->data : 0;

    if (!src1) {
         const int32_t swapped = octx->op_params[1];
         data_src1 = data_src0;
         gctx.src1_row_size = gctx.src0_row_size;

         size_t nc_in_bytes = gctx.nc * SIZEOF_FP32;
         if (swapped) {
             data_src0 += nc_in_bytes;
         } else {
             data_src1 += nc_in_bytes;
         }
    }

    gctx.data_src0 = data_src0;
    gctx.data_src1 = data_src1;
    gctx.data_dst  = dst->data;
    gctx.vtcm_weight = NULL;
    gctx.rms_eps     = 0.0f;
    gctx.rms_scale   = 0.0f;
    gctx.src1_hadamard_n = kparams->src1_hadamard_n;
    if (gctx.src1_hadamard_n != 0u) {
        if (octx->op != HTP_OP_GLU_SIGMOID ||
            (octx->op_params[15] != HTP_GLU_VARIANT_NONE &&
             octx->op_params[15] != HTP_GLU_VARIANT_STRIDED_3D) ||
            !src1 ||
            gctx.src1_hadamard_n < 32u ||
            (gctx.src1_hadamard_n & (gctx.src1_hadamard_n - 1u)) != 0u ||
            (dst->ne[0] & 31u) != 0u ||
            (dst->ne[0] % gctx.src1_hadamard_n) != 0u) {
            return HTP_STATUS_INVAL_PARAMS;
        }
    }

    if ((octx->op == HTP_OP_GLU_SIGMOID || octx->op == HTP_OP_GLU_SWIGLU) &&
        octx->op_params[15] == HTP_GLU_VARIANT_RMS_SIGMOID) {
        const struct htp_tensor * src2 = octx->src[2];
        if (!src1 || !src2 || dst->ne[0] != 128 || src2->type != HTP_TYPE_F32 || src2->ne[0] != 128) {
            return HTP_STATUS_NO_SUPPORT;
        }
        const size_t w_bytes = 128u * SIZEOF_FP32;
        if (L.total_bytes + w_bytes > octx->ctx->vtcm_size) {
            return HTP_STATUS_VTCM_TOO_SMALL;
        }
        uint8_t * vtcm_w = base + L.total_bytes;
        dma_queue * dma0 = octx->ctx->dma[0];
        dma_queue_push(dma0, dma_make_data(vtcm_w, src2->data), w_bytes, w_bytes, w_bytes, 1);
        dma_queue_flush(dma0);
        gctx.vtcm_weight = (const float *) vtcm_w;
        memcpy(&gctx.rms_eps,   &octx->op_params[0], sizeof(float));
        memcpy(&gctx.rms_scale, &octx->op_params[1], sizeof(float));
    }

    if (octx->op == HTP_OP_GLU_SIGMOID && octx->op_params[15] == HTP_GLU_VARIANT_STRIDED_3D) {
        if (!src1 || src0->ne[3] != 1 || src0->nb[0] != SIZEOF_FP32 ||
            src0->nb[1] < dst_row_size || (src0->ne[2] > 1 && src0->nb[2] < (size_t) src0->ne[1] * src0->nb[1]) ||
            !htp_tensor_is_contiguous(src1, SIZEOF_FP32) || !htp_tensor_is_contiguous(dst, SIZEOF_FP32)) {
            return HTP_STATUS_NO_SUPPORT;
        }
        work_queue_run(octx->ctx->hvx_queue, (work_queue_func_t) glu_f32_strided3d_per_hvx, &gctx, n_hvx);
        return HTP_STATUS_OK;
    }

    // Single-thread flat-DMA fast path for small contiguous SWIGLU / SIGMOID GLU (e.g. 512x6 = 12 KiB)
    // and uniform-stride 2D SIGMOID GLU (e.g. M=1 full-attn output gate 256x16 = 16 KiB):
    // eliminates multi-thread work_queue_run wakeup/barrier overhead and collapses DMAs -> 3 DMAs.
    const size_t total_bytes = (size_t) nrows * dst_row_size;
    const bool src0_contig   = htp_tensor_is_contiguous(src0, sizeof(float));
    const bool src0_strided_2d_ok = (octx->op == HTP_OP_GLU_SIGMOID) &&
        !src0_contig &&
        src0->nb[0] == sizeof(float) &&
        src0->ne[3] == 1 &&
        (src0->ne[2] == 1 || src0->nb[2] == (size_t) src0->ne[1] * src0->nb[1]) &&
        src0_row_stride >= src0_row_size &&
        src0_row_stride <= DMA_MAX_2D_STRIDE &&
        nrows <= DMA_MAX_NROWS;
    if ((octx->op == HTP_OP_GLU_SWIGLU || octx->op == HTP_OP_GLU_SIGMOID) &&
        octx->op_params[15] == HTP_GLU_VARIANT_NONE &&
        octx->ctx->mdev.count <= 1 &&
        src1 != NULL &&
        !htp_tensor_is_extended(src0) &&
        !htp_tensor_is_extended(src1) &&
        !htp_tensor_is_extended(dst) &&
        (src0_contig || src0_strided_2d_ok) &&
        htp_tensor_is_contiguous(src1, sizeof(float)) &&
        htp_tensor_is_contiguous(dst, sizeof(float)) &&
        (dst_row_size & 127u) == 0 &&
        total_bytes <= 16384u &&
        3u * total_bytes <= octx->ctx->vtcm_size) {
        uint8_t * const vtcm_s0 = base;
        uint8_t * const vtcm_s1 = base + total_bytes;
        uint8_t * const vtcm_d  = base + 2u * total_bytes;
        dma_queue * dma0 = octx->ctx->dma[0];
        if (src0_contig) {
            dma_queue_push(dma0, dma_make_data(vtcm_s0, src0->data + (size_t) row_start * src0_row_stride),
                           total_bytes, total_bytes, total_bytes, 1);
        } else {
            dma_queue_push(dma0, dma_make_data(vtcm_s0, src0->data + (size_t) row_start * src0_row_stride),
                           src0_row_size, src0_row_stride, src0_row_size, nrows);
        }
        dma_queue_push(dma0, dma_make_data(vtcm_s1, src1->data + (size_t) row_start * src1_row_stride),
                       total_bytes, total_bytes, total_bytes, 1);
        dma_queue_pop(dma0);
        dma_queue_pop(dma0);
        const uint32_t total_vecs = (uint32_t) (total_bytes / 128u);
        if (octx->op == HTP_OP_GLU_SWIGLU) {
            hvx_swiglu_f32_vec((HVX_Vector *) vtcm_d, (const HVX_Vector *) vtcm_s0, (const HVX_Vector *) vtcm_s1, total_vecs);
        } else {
            if (gctx.src1_hadamard_n) {
                for (uint32_t r = 0; r < nrows; ++r) {
                    hvx_fwht_blocks_f32_inplace(vtcm_s1 + (size_t) r * dst_row_size, (uint32_t) gctx.nc, gctx.src1_hadamard_n);
                }
            }
            hvx_sigglu_f32_vec((HVX_Vector *) vtcm_d, (const HVX_Vector *) vtcm_s0, (const HVX_Vector *) vtcm_s1, total_vecs);
        }
        dma_queue_push(dma0, dma_make_data(dst->data + (size_t) row_start * dst_row_size, vtcm_d),
                       total_bytes, total_bytes, total_bytes, 1);
        dma_queue_flush(dma0);
        return HTP_STATUS_OK;
    }

    work_queue_run(octx->ctx->hvx_queue, (work_queue_func_t)glu_f32_per_hvx, &gctx, n_hvx);
    return HTP_STATUS_OK;
}

static int execute_op_glu_f16(struct htp_ops_context * octx) {
    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * src1 = octx->src[1];
    const struct htp_tensor * dst  = octx->dst;

    glu_compute_f16_fn_t compute_fn = NULL;
    const char *         op_type    = NULL;

    switch (octx->op) {
        case HTP_OP_GLU_SWIGLU:
            compute_fn = swiglu_f16;
            op_type    = "swiglu-f16";
            break;

        case HTP_OP_GLU_SWIGLU_OAI:
            compute_fn = swiglu_oai_f16;
            op_type    = "swiglu-oai-f16";
            break;

        case HTP_OP_GLU_SWIGLU_CLAMP:
            compute_fn = swiglu_clamp_f16;
            op_type    = "swiglu-clamp-f16";
            break;

        case HTP_OP_GLU_GEGLU:
            compute_fn = geglu_f16;
            op_type    = "geglu-f16";
            break;

        case HTP_OP_GLU_REGLU:
            compute_fn = reglu_f16;
            op_type    = "reglu-f16";
            break;

        case HTP_OP_GLU_SIGMOID:
            compute_fn = sigglu_f16;
            op_type    = "sigglu-f16";
            break;

        default:
            FARF(ERROR, "Unsupported GLU Op %u\n", octx->op);
            return HTP_STATUS_NO_SUPPORT;
    }

    const struct htp_glu_kernel_params * kparams = (const struct htp_glu_kernel_params *) octx->kernel_params;
    if (kparams->src1_hadamard_n != 0u) {
        return HTP_STATUS_NO_SUPPORT;
    }

    if (!htp_ops_context_set_n_hvx(octx, kparams->n_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const uint32_t src0_nrows = src0->ne[1] * src0->ne[2] * src0->ne[3];
    const size_t dst_row_size = dst->ne[0] * SIZEOF_FP16;

    uint32_t row_start = 0;
    uint32_t nrows     = src0_nrows;

    if (octx->ctx->mdev.count > 1) {
        uint32_t rows_per_chunk = 0;
        htp_tensor_mdev_rows_per_chunk(dst, sizeof(_Float16), (uint32_t) dst_row_size, &rows_per_chunk);
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(src0_nrows, rows_per_chunk, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        row_start = range.start;
        nrows     = range.count;
    }

    if (nrows == 0) {
        return HTP_STATUS_OK;
    }

    const uint32_t n_hvx = octx->n_hvx;

    // row_size   = bytes of useful data per row (what the kernel touches / what DMA copies).
    // row_stride = bytes between successive rows in DDR (may exceed row_size for non-contig src).
    const size_t nc_bytes        = dst_row_size;
    const size_t src0_row_size   = nc_bytes;
    const size_t src1_row_size   = nc_bytes;
    const size_t src0_row_stride = src0->nb[1];
    const size_t src1_row_stride = src1 ? src1->nb[1] : src0->nb[1];

    struct htp_glu_vtcm_layout L;
    htp_glu_vtcm_layout_build(&L, dst_row_size, n_hvx, kparams->vtcm_row_per_hvx);

    const size_t src0_row_size_aligned = L.row_size_aligned;
    const size_t src1_row_size_aligned = L.row_size_aligned;
    const size_t dst_row_size_aligned  = L.row_size_aligned;

    // Make sure the reserved vtcm size is sufficient
    if (kparams->vtcm_row_per_hvx == 0 || octx->ctx->vtcm_size < kparams->vtcm_size) {
        FARF(ERROR, "glu-%s : current VTCM reservation %zu is too small for even 1 row per thread, needed at least %zu\n", op_type, octx->ctx->vtcm_size,
             (src0_row_size_aligned + src1_row_size_aligned + dst_row_size_aligned) * n_hvx);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    if (src1) {
        FARF(HIGH, "%s: %ux%ux%ux%u x %ux%ux%ux%u -> %ux%ux%ux%u : src0-vtcm-size %zu src1-vtcm-size %zu dst-vtcm-size %zu\n",
             op_type, src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3], src1->ne[0], src1->ne[1], src1->ne[2],
             src1->ne[3], dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3], L.src0_bytes_per_hvx * n_hvx,
             L.src1_bytes_per_hvx * n_hvx, L.dst_bytes_per_hvx * n_hvx);
    } else {
        FARF(HIGH, "%s: %ux%ux%ux%u -> %ux%ux%ux%u : src0-vtcm-size %zu src1-vtcm-size %zu dst-vtcm-size %zu\n", op_type,
             src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3], dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3],
             L.src0_bytes_per_hvx * n_hvx, L.src1_bytes_per_hvx * n_hvx, L.dst_bytes_per_hvx * n_hvx);
    }

    // Prepare context
    struct htp_glu_context gctx;
    gctx.octx    = octx;
    gctx.compute = (void *) compute_fn;
    gctx.op_str  = op_type;

    gctx.src0_nrows_per_hvx = fastdiv(nrows + n_hvx - 1, &octx->n_hvx_div);

    gctx.src0_row_size = src0_row_size;
    gctx.src1_row_size = src1_row_size;
    gctx.dst_row_size  = dst_row_size;

    gctx.src0_row_size_aligned = src0_row_size_aligned;
    gctx.src1_row_size_aligned = src1_row_size_aligned;
    gctx.dst_row_size_aligned  = dst_row_size_aligned;

    gctx.src0_row_stride = src0_row_stride;
    gctx.src1_row_stride = src1_row_stride;

    uint8_t * const base = (uint8_t *) octx->ctx->vtcm_base;
    gctx.vtcm_src0 = VTCM_LAYOUT_PTR(uint8_t, base, L.off_src0);
    gctx.vtcm_src1 = VTCM_LAYOUT_PTR(uint8_t, base, L.off_src1);
    gctx.vtcm_dst  = VTCM_LAYOUT_PTR(uint8_t, base, L.off_dst);

    gctx.vtcm_src0_size_per_hvx = (uint32_t) L.src0_bytes_per_hvx;
    gctx.vtcm_src1_size_per_hvx = (uint32_t) L.src1_bytes_per_hvx;
    gctx.vtcm_dst_size_per_hvx  = (uint32_t) L.dst_bytes_per_hvx;

    gctx.src0_spad_half_size = gctx.vtcm_src0_size_per_hvx >> 1;
    gctx.src1_spad_half_size = gctx.vtcm_src1_size_per_hvx >> 1;
    gctx.dst_spad_half_size  = gctx.vtcm_dst_size_per_hvx  >> 1;

    gctx.block      = L.block;
    gctx.src0_nrows = nrows;
    gctx.row_start  = row_start;

    gctx.nc = dst->ne[0];

    // Addresses and GLU logic
    dma_addr_t data_src0 = src0->data;
    dma_addr_t data_src1 = src1 ? src1->data : 0;

    if (!src1) {
         const int32_t swapped = octx->op_params[1];
         data_src1 = data_src0;
         gctx.src1_row_size = gctx.src0_row_size;

         size_t nc_in_bytes = gctx.nc * SIZEOF_FP16;
         if (swapped) {
             data_src0 += nc_in_bytes;
         } else {
             data_src1 += nc_in_bytes;
         }
    }

    gctx.data_src0 = data_src0;
    gctx.data_src1 = data_src1;
    gctx.data_dst  = dst->data;

    work_queue_run(octx->ctx->hvx_queue, (work_queue_func_t)glu_f16_per_hvx, &gctx, n_hvx);
    return HTP_STATUS_OK;
}


int op_glu(struct htp_ops_context * octx) {
    switch (octx->src[0]->type) {
        case HTP_TYPE_F32:
            return execute_op_glu_f32(octx);

        case HTP_TYPE_F16:
            return execute_op_glu_f16(octx);

        default:
            return HTP_STATUS_NO_SUPPORT;
    }
}
