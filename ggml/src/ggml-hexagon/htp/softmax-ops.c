#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-but-set-variable"

#include <HAP_farf.h>
#include <HAP_perf.h>

#include <math.h>
#include <string.h>

#include "dma-queue.h"
#include "work-queue.h"
#include "hvx-utils.h"
#include "hex-fastdiv.h"
#include "hex-common.h"
#include "htp-trace.h"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "htp-ctx.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "htp-vtcm.h"
#include "htp/softmax-ops.h"
#include "hvx-flash-attn.h"

struct htp_softmax_context {
    struct htp_ops_context * octx;
    const struct htp_softmax_kernel_params * kparams;

    void *   compute;

    dma_addr_t data_src0;
    dma_addr_t data_src1;
    dma_addr_t data_dst;

    uint8_t * vtcm_src0;
    uint8_t * vtcm_src1;
    uint8_t * vtcm_dst;

    uint32_t  vtcm_src0_size_per_hvx;
    uint32_t  vtcm_src1_size_per_hvx;
    uint32_t  vtcm_dst_size_per_hvx;

    uint32_t  src0_spad_half_size;
    uint32_t  src1_spad_half_size;
    uint32_t  dst_spad_half_size;

    uint32_t  src0_row_size_aligned;
    uint32_t  src1_row_size_aligned;
    uint32_t  dst_row_size_aligned;

    bool     use_f16;

    uint32_t n_head;
    uint32_t n_head_log2;

    float    scale;
    float    max_bias;
    float    m0;
    float    m1;

    struct fastdiv_values div_ne01;
    struct fastdiv_values div_ne02;
    struct fastdiv_values div_ne12;
    struct fastdiv_values div_ne13;

    uint32_t src0_nrows_per_hvx;
    uint32_t row_start;
    uint32_t nrows;

    float    slopes[512] __attribute__((aligned(128)));
};

typedef void (*softmax_compute_fn_t)(
    void * restrict dst,
    const void * restrict src0,
    const void * restrict mask,
    uint32_t ne00,
    float scale,
    float slope
);

static void hvx_fast_softmax_prep_f16(const uint8_t * restrict src,
                                      uint8_t * restrict dst,
                                      const int num_elems,
                                      float     scale,
                                      const uint8_t * restrict mask,
                                      float slope) {
    const HVX_Vector * restrict v_src  = (const HVX_Vector *) src;
    HVX_Vector * restrict v_dst        = (HVX_Vector *) dst;
    const HVX_Vector * restrict v_mask = (const HVX_Vector *) mask;

    HVX_Vector scale_vec = hvx_vec_splat_f32(scale);
    HVX_Vector slope_vec = hvx_vec_splat_f32(slope);

    const int nvec_64 = num_elems / VLEN_FP16;
    const int nloe_64 = num_elems % VLEN_FP16;

    #pragma unroll(2)
    for (int i = 0; i < nvec_64; i++) {
        HVX_VectorPair p = hvx_vec_f16_to_f32(v_mask[i]);
        HVX_Vector m0 = Q6_V_lo_W(p);
        HVX_Vector m1 = Q6_V_hi_W(p);

        HVX_Vector s0 = v_src[2 * i];
        HVX_Vector s1 = v_src[2 * i + 1];

        HVX_Vector v0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s0, scale_vec), Q6_Vqf32_vmpy_VsfVsf(m0, slope_vec));
        HVX_Vector v1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s1, scale_vec), Q6_Vqf32_vmpy_VsfVsf(m1, slope_vec));

        v_dst[2 * i]     = Q6_Vsf_equals_Vqf32(v0);
        v_dst[2 * i + 1] = Q6_Vsf_equals_Vqf32(v1);
    }

    if (nloe_64 > 0) {
        HVX_VectorPair p = hvx_vec_f16_to_f32(v_mask[nvec_64]);
        HVX_Vector m0 = Q6_V_lo_W(p);

        HVX_Vector s0 = v_src[2 * nvec_64];
        HVX_Vector v0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s0, scale_vec), Q6_Vqf32_vmpy_VsfVsf(m0, slope_vec));

        if (nloe_64 <= VLEN_FP32) {
            hvx_vec_store_a(&v_dst[2 * nvec_64], nloe_64 * sizeof(float), Q6_Vsf_equals_Vqf32(v0));
        } else {
            v_dst[2 * nvec_64] = Q6_Vsf_equals_Vqf32(v0);

            HVX_Vector m1 = Q6_V_hi_W(p);
            HVX_Vector s1 = v_src[2 * nvec_64 + 1];
            HVX_Vector v1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s1, scale_vec), Q6_Vqf32_vmpy_VsfVsf(m1, slope_vec));

            hvx_vec_store_a(&v_dst[2 * nvec_64 + 1], (nloe_64 - VLEN_FP32) * sizeof(float), Q6_Vsf_equals_Vqf32(v1));
        }
    }
}

static void hvx_fast_softmax_prep_f32(const uint8_t * restrict src,
                                      uint8_t * restrict dst,
                                      const int num_elems,
                                      float     scale,
                                      const uint8_t * restrict mask,
                                      float slope) {
    const HVX_Vector * restrict v_src  = (const HVX_Vector *) src;
    HVX_Vector * restrict v_dst        = (HVX_Vector *) dst;
    const HVX_Vector * restrict v_mask = (const HVX_Vector *) mask;

    HVX_Vector scale_vec = hvx_vec_splat_f32(scale);
    HVX_Vector slope_vec = hvx_vec_splat_f32(slope);

    const int nvec = num_elems / VLEN_FP32;
    const int nloe = num_elems % VLEN_FP32;

    #pragma unroll(4)
    for (int i = 0; i < nvec; i++) {
        HVX_Vector v1 = v_src[i];
        HVX_Vector v3 = v_mask[i];

        HVX_Vector v2 = Q6_Vqf32_vmpy_VsfVsf(v1, scale_vec);
        HVX_Vector v4 = Q6_Vqf32_vmpy_VsfVsf(v3, slope_vec);
        HVX_Vector v5 = Q6_Vqf32_vadd_Vqf32Vqf32(v2, v4);

        v_dst[i] = Q6_Vsf_equals_Vqf32(v5);
    }

    if (nloe > 0) {
        HVX_Vector v1 = v_src[nvec];
        HVX_Vector v3 = v_mask[nvec];

        HVX_Vector v2 = Q6_Vqf32_vmpy_VsfVsf(v1, scale_vec);
        HVX_Vector v4 = Q6_Vqf32_vmpy_VsfVsf(v3, slope_vec);
        HVX_Vector v5 = Q6_Vqf32_vadd_Vqf32Vqf32(v2, v4);

        hvx_vec_store_a(&v_dst[nvec], nloe * sizeof(float), Q6_Vsf_equals_Vqf32(v5));
    }
}

// Compact exp(u) for u <= 0 (softmax inputs x - max <= 0, including -INFINITY masks).
// Clamps u to [-87.0f, 0.0f] so 2^i * 2^f stays strictly normal, using degree-5 Chebyshev
// minimax for 2^f on [-0.5, 0.5] (< 1.8e-7 rel error, exact 1.0f at u=0 and 0.0f for u <= -87).
static inline HVX_Vector hvx_softmax_exp_neg_f32(HVX_Vector u) {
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

// Shared noinline HVX FP32 softmax row kernel (used by both op_softmax and fused MOE_ROUTER).
// src and dst may alias (in-place mode is used by masked softmax and MOE_ROUTER), so do not mark
// them restrict; instead, explicitly preload 4 vectors per step before storing so LLVM can overlap
// all 4 independent exp_neg_f32 pipelines across HVX slots (alias-safe for both src == dst and
// disjoint buffers, 0-ULP bit-identical to the scalar-vector loop, and 0 HVX spills on v73-v85).
__attribute__((noinline)) void htp_hvx_fast_softmax_f32(const uint8_t * src, uint8_t * dst, const int num_elems) {
    const HVX_Vector * v_src = (const HVX_Vector *) src;
    HVX_Vector * v_dst       = (HVX_Vector *) dst;

    const int nvec = num_elems / VLEN_FP32;
    const int nloe = num_elems % VLEN_FP32;

    HVX_Vector max_vec = hvx_vec_splat_f32(((const float *) src)[0]);

    int i = 0;
    if (nvec >= 4) {
        HVX_Vector m0 = max_vec;
        HVX_Vector m1 = max_vec;
        HVX_Vector m2 = max_vec;
        HVX_Vector m3 = max_vec;
        #pragma clang loop unroll(disable)
        for (; i + 4 <= nvec; i += 4) {
            m0 = Q6_Vsf_vmax_VsfVsf(m0, v_src[i + 0]);
            m1 = Q6_Vsf_vmax_VsfVsf(m1, v_src[i + 1]);
            m2 = Q6_Vsf_vmax_VsfVsf(m2, v_src[i + 2]);
            m3 = Q6_Vsf_vmax_VsfVsf(m3, v_src[i + 3]);
        }
        max_vec = Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(m0, m1), Q6_Vsf_vmax_VsfVsf(m2, m3));
    }
    for (; i < nvec; i++) {
        max_vec = Q6_Vsf_vmax_VsfVsf(max_vec, v_src[i]);
    }

    if (nloe > 0) {
        HVX_VectorPred q_mask = Q6_Q_vsetq_R(nloe * sizeof(float));
        HVX_Vector neg_inf    = hvx_vec_splat_f32(-INFINITY);
        HVX_Vector v_tail     = Q6_V_vmux_QVV(q_mask, v_src[nvec], neg_inf);
        max_vec               = Q6_Vsf_vmax_VsfVsf(max_vec, v_tail);
    }

    max_vec = hvx_vec_reduce_max_f32(max_vec);

    HVX_Vector sum_vec = Q6_V_vsplat_R(0x00000000);

    i = 0;
    if (nvec >= 4) {
        const HVX_Vector v_min_u = hvx_vec_splat_f32(-87.0f);
        const HVX_Vector v_zero  = Q6_V_vzero();
        const HVX_Vector v_log2e = hvx_vec_splat_f32(1.4426950408889634f);
        const HVX_Vector v_one   = hvx_vec_splat_f32(1.0f);
        const HVX_Vector v_c5    = Q6_Vqf32_vadd_VsfVsf(hvx_vec_splat_f32(0.001340043f), v_zero);
        const HVX_Vector v_c4    = hvx_vec_splat_f32(0.009676037f);
        const HVX_Vector v_c3    = hvx_vec_splat_f32(0.055503272f);
        const HVX_Vector v_c2    = hvx_vec_splat_f32(0.240221074f);
        const HVX_Vector v_c1    = hvx_vec_splat_f32(0.693147207f);
#if __HVX_ARCH__ >= 79
        const HVX_Vector v_r2n   = Q6_V_vsplat_R(0x4b400000);
#else
        const HVX_Vector v_half  = hvx_vec_splat_f32(0.5f);
#endif
        #pragma clang loop unroll(disable)
        for (; i + 4 <= nvec; i += 4) {
            const HVX_Vector x0 = v_src[i + 0];
            const HVX_Vector x1 = v_src[i + 1];
            const HVX_Vector x2 = v_src[i + 2];
            const HVX_Vector x3 = v_src[i + 3];

            const HVX_Vector u0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(x0, max_vec));
            const HVX_Vector u1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(x1, max_vec));
            const HVX_Vector u2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(x2, max_vec));
            const HVX_Vector u3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(x3, max_vec));

            const HVX_VectorPred q0 = Q6_Q_vcmp_gt_VsfVsf(u0, v_min_u);
            const HVX_VectorPred q1 = Q6_Q_vcmp_gt_VsfVsf(u1, v_min_u);
            const HVX_VectorPred q2 = Q6_Q_vcmp_gt_VsfVsf(u2, v_min_u);
            const HVX_VectorPred q3 = Q6_Q_vcmp_gt_VsfVsf(u3, v_min_u);

            const HVX_Vector uc0 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(u0, v_min_u), v_zero);
            const HVX_Vector uc1 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(u1, v_min_u), v_zero);
            const HVX_Vector uc2 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(u2, v_min_u), v_zero);
            const HVX_Vector uc3 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(u3, v_min_u), v_zero);

            const HVX_Vector g0 = Q6_Vqf32_vmpy_VsfVsf(uc0, v_log2e);
            const HVX_Vector g1 = Q6_Vqf32_vmpy_VsfVsf(uc1, v_log2e);
            const HVX_Vector g2 = Q6_Vqf32_vmpy_VsfVsf(uc2, v_log2e);
            const HVX_Vector g3 = Q6_Vqf32_vmpy_VsfVsf(uc3, v_log2e);

#if __HVX_ARCH__ >= 79
            const HVX_Vector iv0 = Q6_Vw_vsub_VwVw(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(g0, v_r2n)), v_r2n);
            const HVX_Vector iv1 = Q6_Vw_vsub_VwVw(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(g1, v_r2n)), v_r2n);
            const HVX_Vector iv2 = Q6_Vw_vsub_VwVw(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(g2, v_r2n)), v_r2n);
            const HVX_Vector iv3 = Q6_Vw_vsub_VwVw(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(g3, v_r2n)), v_r2n);
#else
            const HVX_Vector iv0 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vsf(g0, v_half)));
            const HVX_Vector iv1 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vsf(g1, v_half)));
            const HVX_Vector iv2 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vsf(g2, v_half)));
            const HVX_Vector iv3 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vsf(g3, v_half)));
#endif

            const HVX_Vector f0 = Q6_Vqf32_vsub_Vqf32Vsf(g0, Q6_Vsf_equals_Vw(iv0));
            const HVX_Vector f1 = Q6_Vqf32_vsub_Vqf32Vsf(g1, Q6_Vsf_equals_Vw(iv1));
            const HVX_Vector f2 = Q6_Vqf32_vsub_Vqf32Vsf(g2, Q6_Vsf_equals_Vw(iv2));
            const HVX_Vector f3 = Q6_Vqf32_vsub_Vqf32Vsf(g3, Q6_Vsf_equals_Vw(iv3));

            HVX_Vector p0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(f0, v_c5), v_c4);
            HVX_Vector p1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(f1, v_c5), v_c4);
            HVX_Vector p2 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(f2, v_c5), v_c4);
            HVX_Vector p3 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(f3, v_c5), v_c4);

            p0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p0, f0), v_c3);
            p1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p1, f1), v_c3);
            p2 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p2, f2), v_c3);
            p3 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p3, f3), v_c3);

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

            const HVX_Vector e0 = Q6_V_vmux_QVV(q0, Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(p0), iv0, 23), v_zero);
            const HVX_Vector e1 = Q6_V_vmux_QVV(q1, Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(p1), iv1, 23), v_zero);
            const HVX_Vector e2 = Q6_V_vmux_QVV(q2, Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(p2), iv2, 23), v_zero);
            const HVX_Vector e3 = Q6_V_vmux_QVV(q3, Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(p3), iv3, 23), v_zero);

            v_dst[i + 0] = e0;
            v_dst[i + 1] = e1;
            v_dst[i + 2] = e2;
            v_dst[i + 3] = e3;

            sum_vec = Q6_Vqf32_vadd_VsfVsf(Q6_Vsf_equals_Vqf32(sum_vec), e0);
            sum_vec = Q6_Vqf32_vadd_VsfVsf(Q6_Vsf_equals_Vqf32(sum_vec), e1);
            sum_vec = Q6_Vqf32_vadd_VsfVsf(Q6_Vsf_equals_Vqf32(sum_vec), e2);
            sum_vec = Q6_Vqf32_vadd_VsfVsf(Q6_Vsf_equals_Vqf32(sum_vec), e3);
        }
    }
    for (; i < nvec; i++) {
        HVX_Vector v1 = v_src[i];
        HVX_Vector v2 = Q6_Vqf32_vsub_VsfVsf(v1, max_vec);
        HVX_Vector v3 = hvx_softmax_exp_neg_f32(Q6_Vsf_equals_Vqf32(v2));
        sum_vec       = Q6_Vqf32_vadd_VsfVsf(Q6_Vsf_equals_Vqf32(sum_vec), v3);
        v_dst[i]      = v3;
    }

    if (nloe > 0) {
        HVX_VectorPred q_mask = Q6_Q_vsetq_R(nloe * sizeof(float));
        HVX_Vector v1     = v_src[nvec];
        HVX_Vector v2     = Q6_Vqf32_vsub_VsfVsf(v1, max_vec);
        HVX_Vector v3     = hvx_softmax_exp_neg_f32(Q6_Vsf_equals_Vqf32(v2));
        HVX_Vector v3_pad = Q6_V_vmux_QVV(q_mask, v3, Q6_V_vzero());

        sum_vec     = Q6_Vqf32_vadd_VsfVsf(Q6_Vsf_equals_Vqf32(sum_vec), v3_pad);
        v_dst[nvec] = v3_pad;
    }

    sum_vec = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(sum_vec));
    // Broadcast element 0 so equal inputs across different mod-32 vector slots get bit-identical probabilities.
    sum_vec = Q6_V_vsplat_R(Q6_R_vextract_VR(sum_vec, 0));

    HVX_VectorPred pos_sum   = Q6_Q_vcmp_gt_VwVw(sum_vec, Q6_V_vzero());
    HVX_Vector     v4        = hvx_vec_inverse_f32(sum_vec);
    HVX_Vector     scale_vec = Q6_V_vmux_QVV(pos_sum, v4, hvx_vec_splat_f32(1.0f));

    i = 0;
    #pragma clang loop unroll(disable)
    for (; i + 4 <= nvec; i += 4) {
        const HVX_Vector y0 = v_dst[i + 0];
        const HVX_Vector y1 = v_dst[i + 1];
        const HVX_Vector y2 = v_dst[i + 2];
        const HVX_Vector y3 = v_dst[i + 3];
        v_dst[i + 0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(y0, scale_vec));
        v_dst[i + 1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(y1, scale_vec));
        v_dst[i + 2] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(y2, scale_vec));
        v_dst[i + 3] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(y3, scale_vec));
    }
    for (; i < nvec; i++) {
        HVX_Vector v1 = v_dst[i];
        HVX_Vector v2 = Q6_Vqf32_vmpy_VsfVsf(v1, scale_vec);
        v_dst[i]      = Q6_Vsf_equals_Vqf32(v2);
    }

    if (nloe > 0) {
        HVX_Vector v1 = v_dst[nvec];
        HVX_Vector v2 = Q6_Vqf32_vmpy_VsfVsf(v1, scale_vec);
        hvx_vec_store_a(&v_dst[nvec], nloe * sizeof(float), Q6_Vsf_equals_Vqf32(v2));
    }
}

static void compute_fast_softmax_f32_nomask(
    void * restrict dst,
    const void * restrict src0,
    const void * restrict mask,
    uint32_t ne00,
    float scale,
    float slope
) {
    (void) mask;
    (void) slope;
    if (scale == 1.0f) {
        htp_hvx_fast_softmax_f32((const uint8_t *) src0, (uint8_t *) dst, ne00);
    } else {
        hvx_scale_f32((uint8_t *) dst, (const uint8_t *) src0, ne00, scale);
        htp_hvx_fast_softmax_f32((const uint8_t *) dst, (uint8_t *) dst, ne00);
    }
}

static void compute_fast_softmax_f32_mask_f32(
    void * restrict dst,
    const void * restrict src0,
    const void * restrict mask,
    uint32_t ne00,
    float scale,
    float slope
) {
    hvx_fast_softmax_prep_f32((const uint8_t *) src0, (uint8_t *) dst, ne00, scale, (const uint8_t *) mask, slope);
    htp_hvx_fast_softmax_f32((const uint8_t *) dst, (uint8_t *) dst, ne00);
}

static void compute_fast_softmax_f32_mask_f16(
    void * restrict dst,
    const void * restrict src0,
    const void * restrict mask,
    uint32_t ne00,
    float scale,
    float slope
) {
    hvx_fast_softmax_prep_f16((const uint8_t *) src0, (uint8_t *) dst, ne00, scale, (const uint8_t *) mask, slope);
    htp_hvx_fast_softmax_f32((const uint8_t *) dst, (uint8_t *) dst, ne00);
}

static const softmax_compute_fn_t softmax_kernels[HTP_SOFTMAX_KERNEL_COUNT] = {
    [HTP_SOFTMAX_KERNEL_NOMASK]   = compute_fast_softmax_f32_nomask,
    [HTP_SOFTMAX_KERNEL_MASK_F32] = compute_fast_softmax_f32_mask_f32,
    [HTP_SOFTMAX_KERNEL_MASK_F16] = compute_fast_softmax_f32_mask_f16,
};

static void softmax_thread_dma(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    const struct htp_softmax_context * smctx = (const struct htp_softmax_context *) data;
    struct htp_ops_context * octx = smctx->octx;
    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * dst  = octx->dst;
    struct htp_thread_trace * tr = th->trace;

    const uint32_t src0_nrows            = smctx->nrows;
    const uint32_t src0_nrows_per_hvx    = smctx->src0_nrows_per_hvx;

    const uint32_t src0_start_row = smctx->row_start + src0_nrows_per_hvx * ith;
    const uint32_t src0_end_row   = MIN(src0_start_row + src0_nrows_per_hvx, smctx->row_start + src0_nrows);

    if (src0_start_row >= src0_end_row) {
        return;
    }

    const dma_addr_t data_src0 = smctx->data_src0;
    const dma_addr_t data_dst  = smctx->data_dst;

    const size_t src0_row_size = src0->ne[0] * sizeof(float);
    const size_t dst_row_size  = src0->ne[0] * sizeof(float);

    uint8_t * src0_vtcm_base = smctx->vtcm_src0 + (ith * smctx->vtcm_src0_size_per_hvx);
    uint8_t * dst_vtcm_base  = smctx->vtcm_dst  + (ith * smctx->vtcm_dst_size_per_hvx);

    const size_t src0_vtcm_half = smctx->src0_spad_half_size;
    const size_t dst_vtcm_half  = smctx->dst_spad_half_size;

    dma_queue * dma_q = th->dma_q;

    for (uint32_t r = src0_start_row, idx = 0; r < src0_end_row && idx < 2; r++, idx++) {
        dma_addr_t cur_dst  = data_dst  + r * dst_row_size;
        dma_addr_t cur_src0 = data_src0 + r * src0_row_size;
        void * d_spad = dst_vtcm_base  + idx * dst_vtcm_half;
        void * s_spad = src0_vtcm_base + idx * src0_vtcm_half;

        dma_queue_push(dma_q, dma_make_data(cur_dst, d_spad),
                       dst_row_size, smctx->dst_row_size_aligned, dst_row_size, 0);
        dma_queue_push(dma_q, dma_make_data(s_spad, cur_src0),
                       smctx->src0_row_size_aligned, src0_row_size, src0_row_size, 1);
    }

    softmax_compute_fn_t compute = (softmax_compute_fn_t) smctx->compute;
    const uint32_t ne00 = src0->ne[0];

    for (uint32_t r = src0_start_row; r < src0_end_row; ++r) {
        void * d_spad = (void *) dma_queue_pop(dma_q).src;
        void * s_spad = (void *) dma_queue_pop(dma_q).dst;

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, r);
        compute(d_spad, s_spad, NULL, ne00, smctx->scale, 1.0f);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, r);

        dma_addr_t cur_dst = data_dst + r * dst_row_size;
        dma_queue_push(dma_q, dma_make_data(cur_dst, d_spad),
                       dst_row_size, smctx->dst_row_size_aligned, dst_row_size, 1);

        const uint32_t next_r = r + 2;
        if (next_r < src0_end_row) {
            dma_addr_t next_src0 = data_src0 + next_r * src0_row_size;
            dma_queue_push(dma_q, dma_make_data(s_spad, next_src0),
                           smctx->src0_row_size_aligned, src0_row_size, src0_row_size, 1);
        }
    }

    dma_queue_flush(dma_q);
}

static void softmax_thread_mask_dma(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    const struct htp_softmax_context * smctx = (const struct htp_softmax_context *) data;
    struct htp_ops_context * octx = smctx->octx;
    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * src1 = octx->src[1];
    const struct htp_tensor * dst  = octx->dst;
    struct htp_thread_trace * tr = th->trace;

    const uint32_t src0_nrows            = smctx->nrows;
    const uint32_t src0_nrows_per_hvx    = smctx->src0_nrows_per_hvx;

    const uint32_t src0_start_row = smctx->row_start + src0_nrows_per_hvx * ith;
    const uint32_t src0_end_row   = MIN(src0_start_row + src0_nrows_per_hvx, smctx->row_start + src0_nrows);

    if (src0_start_row >= src0_end_row) {
        return;
    }

    const dma_addr_t data_src0 = smctx->data_src0;
    const dma_addr_t data_src1 = smctx->data_src1;
    const dma_addr_t data_dst  = smctx->data_dst;

    const size_t src0_row_size = src0->ne[0] * sizeof(float);
    const size_t dst_row_size  = src0->ne[0] * sizeof(float);
    const size_t mask_row_size = smctx->use_f16 ? (src1->ne[0] * sizeof(__fp16)) : (src1->ne[0] * sizeof(float));

    uint8_t * src0_vtcm_base = smctx->vtcm_src0 + (ith * smctx->vtcm_src0_size_per_hvx);
    uint8_t * src1_vtcm_base = smctx->vtcm_src1 + (ith * smctx->vtcm_src1_size_per_hvx);
    uint8_t * dst_vtcm_base  = smctx->vtcm_dst  + (ith * smctx->vtcm_dst_size_per_hvx);

    const size_t src0_vtcm_half = smctx->src0_spad_half_size;
    const size_t src1_vtcm_half = smctx->src1_spad_half_size;
    const size_t dst_vtcm_half  = smctx->dst_spad_half_size;

    const uint32_t nb11 = src1->nb[1];
    const uint32_t nb12 = src1->nb[2];
    const uint32_t nb13 = src1->nb[3];

    const uint32_t ne00 = src0->ne[0];
    const uint32_t ne01 = src0->ne[1];
    const uint32_t ne02 = src0->ne[2];
    const uint32_t ne03 = src0->ne[3];
    const uint32_t ne12 = src1->ne[2];
    const uint32_t ne13 = src1->ne[3];

    const struct fastdiv_values * div_ne01 = &smctx->div_ne01;
    const struct fastdiv_values * div_ne02 = &smctx->div_ne02;
    const struct fastdiv_values * div_ne12 = &smctx->div_ne12;
    const struct fastdiv_values * div_ne13 = &smctx->div_ne13;

    dma_queue * dma_q = th->dma_q;

    for (uint32_t r = src0_start_row, idx = 0; r < src0_end_row && idx < 2; r++, idx++) {
        dma_addr_t cur_dst  = data_dst  + r * dst_row_size;
        dma_addr_t cur_src0 = data_src0 + r * src0_row_size;

        uint32_t i1 = fastmodulo(r, ne01, div_ne01);
        uint32_t r_div_ne01 = fastdiv(r, div_ne01);
        uint32_t i2 = fastmodulo(r_div_ne01, ne02, div_ne02);
        uint32_t i3 = fastdiv(r_div_ne01, div_ne02);
        uint32_t i12 = (ne12 == ne02) ? i2 : fastmodulo(i2, ne12, div_ne12);
        uint32_t i13 = (ne13 == ne03) ? i3 : fastmodulo(i3, ne13, div_ne13);
        dma_addr_t cur_src1 = data_src1 + i1 * nb11 + i12 * nb12 + i13 * nb13;

        void * d_spad = dst_vtcm_base  + idx * dst_vtcm_half;
        void * s_spad = src0_vtcm_base + idx * src0_vtcm_half;
        void * m_spad = src1_vtcm_base + idx * src1_vtcm_half;

        dma_queue_push(dma_q, dma_make_data(cur_dst, d_spad),
                       dst_row_size, smctx->dst_row_size_aligned, dst_row_size, 0);
        dma_queue_push(dma_q, dma_make_data(s_spad, cur_src0),
                       smctx->src0_row_size_aligned, src0_row_size, src0_row_size, 1);
        dma_queue_push(dma_q, dma_make_data(m_spad, cur_src1),
                       smctx->src1_row_size_aligned, mask_row_size, mask_row_size, 1);
    }

    softmax_compute_fn_t compute = (softmax_compute_fn_t) smctx->compute;
    const bool has_bias = smctx->max_bias > 0.0f;
    uint32_t prev_i2 = (uint32_t)-1;
    float slope = 1.0f;

    for (uint32_t r = src0_start_row; r < src0_end_row; ++r) {
        void * d_spad = (void *) (uintptr_t) dma_queue_pop(dma_q).src;
        void * s_spad = (void *) (uintptr_t) dma_queue_pop(dma_q).dst;
        void * m_spad = (void *) (uintptr_t) dma_queue_pop(dma_q).dst;

        if (has_bias) {
            uint32_t r_div_ne01 = fastdiv(r, div_ne01);
            uint32_t i2 = fastmodulo(r_div_ne01, ne02, div_ne02);
            if (i2 != prev_i2) {
                slope = smctx->slopes[i2];
                prev_i2 = i2;
            }
        }

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, r);
        compute(d_spad, s_spad, m_spad, ne00, smctx->scale, slope);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, r);

        dma_addr_t cur_dst = data_dst + r * dst_row_size;
        dma_queue_push(dma_q, dma_make_data(cur_dst, d_spad),
                       dst_row_size, smctx->dst_row_size_aligned, dst_row_size, 1);

        const uint32_t next_r = r + 2;
        if (next_r < src0_end_row) {
            dma_addr_t next_src0 = data_src0 + next_r * src0_row_size;

            uint32_t ni1 = fastmodulo(next_r, ne01, div_ne01);
            uint32_t nr_div_ne01 = fastdiv(next_r, div_ne01);
            uint32_t ni2 = fastmodulo(nr_div_ne01, ne02, div_ne02);
            uint32_t ni3 = fastdiv(nr_div_ne01, div_ne02);
            uint32_t ni12 = (ne12 == ne02) ? ni2 : fastmodulo(ni2, ne12, div_ne12);
            uint32_t ni13 = (ne13 == ne03) ? ni3 : fastmodulo(ni3, ne13, div_ne13);
            dma_addr_t next_src1 = data_src1 + ni1 * nb11 + ni12 * nb12 + ni13 * nb13;

            dma_queue_push(dma_q, dma_make_data(s_spad, next_src0),
                           smctx->src0_row_size_aligned, src0_row_size, src0_row_size, 1);
            dma_queue_push(dma_q, dma_make_data(m_spad, next_src1),
                           smctx->src1_row_size_aligned, mask_row_size, mask_row_size, 1);
        }
    }

    dma_queue_flush(dma_q);
}

static int execute_op_softmax_f32(struct htp_ops_context * octx) {
    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * dst  = octx->dst;

    const char * op_type = "softmax-f32";

    const struct htp_softmax_kernel_params * kparams =
        (const struct htp_softmax_kernel_params *) octx->kernel_params;

    if (!htp_ops_context_set_n_hvx(octx, kparams->n_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    if (kparams->kernel_type >= HTP_SOFTMAX_KERNEL_COUNT) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    if (octx->ctx->vtcm_size < (size_t) kparams->vtcm_size) {
        FARF(ERROR, "%s : current VTCM reservation %zu is too small, needed %u\n",
             op_type, octx->ctx->vtcm_size, kparams->vtcm_size);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    const uint32_t src0_nrows = src0->ne[1] * src0->ne[2] * src0->ne[3];
    const size_t elem_size    = sizeof(float);
    const size_t dst_row_size = dst->nb[1];

    uint32_t row_start = 0;
    uint32_t nrows     = src0_nrows;

    if (octx->ctx->mdev.count > 1) {
        uint32_t rows_per_chunk = 0;
        htp_tensor_mdev_rows_per_chunk(dst, (uint32_t) elem_size, (uint32_t) dst_row_size, &rows_per_chunk);
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(
            src0_nrows, rows_per_chunk, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        row_start = range.start;
        nrows     = range.count;
        if (nrows < octx->n_hvx) {
            htp_ops_context_set_n_hvx(octx, nrows ? nrows : 1);
        }
    }

    if (nrows == 0) {
        return HTP_STATUS_OK;
    }

    const uint32_t n_hvx = octx->n_hvx;
    uint8_t * const vtcm_base = (uint8_t *) octx->ctx->vtcm_base;

    // Single-thread flat-DMA fast path for small contiguous unmasked F32 SOFT_MAX (e.g. MoE router 256x6 = 6 KiB):
    // eliminates 6-thread work_queue_run wakeup/barrier overhead and collapses 18 DMAs -> 2 DMAs (0-ULP bit-exact).
    const size_t src0_row_bytes = (size_t) src0->ne[0] * sizeof(float);
    const size_t total_bytes    = (size_t) nrows * src0_row_bytes;
    if (!kparams->use_src1 &&
        kparams->max_bias == 0.0f &&
        octx->ctx->mdev.count <= 1 &&
        !htp_tensor_is_extended(src0) &&
        !htp_tensor_is_extended(dst) &&
        htp_tensor_is_contiguous(src0, sizeof(float)) &&
        htp_tensor_is_contiguous(dst, sizeof(float)) &&
        (src0_row_bytes & 127u) == 0 &&
        total_bytes <= 16384u &&
        2u * total_bytes <= octx->ctx->vtcm_size) {
        uint8_t * const v_src = vtcm_base;
        uint8_t * const v_dst = vtcm_base + total_bytes;
        dma_queue * dma0 = octx->ctx->dma[0];
        dma_queue_push(dma0, dma_make_data(v_src, src0->data + (size_t) row_start * src0_row_bytes),
                       total_bytes, total_bytes, total_bytes, 1);
        dma_queue_pop(dma0);
        softmax_compute_fn_t compute = softmax_kernels[kparams->kernel_type];
        for (uint32_t r = 0; r < nrows; ++r) {
            compute(v_dst + (size_t) r * src0_row_bytes,
                    v_src + (size_t) r * src0_row_bytes,
                    NULL, src0->ne[0], kparams->scale, 1.0f);
        }
        dma_queue_push(dma0, dma_make_data(dst->data + (size_t) row_start * src0_row_bytes, v_dst),
                       total_bytes, total_bytes, total_bytes, 1);
        dma_queue_flush(dma0);
        return HTP_STATUS_OK;
    }

    struct htp_softmax_vtcm_layout layout;
    htp_softmax_vtcm_layout_build(&layout,
                                  src0->ne[0],
                                  kparams->use_src1 ? octx->src[1]->ne[0] : 0,
                                  kparams->use_src1 != 0,
                                  kparams->use_f16 != 0,
                                  kparams->n_hvx);

    struct htp_softmax_context smctx = {
        .octx                  = octx,
        .kparams               = kparams,
        .compute               = (void *) softmax_kernels[kparams->kernel_type],

        .data_src0             = src0->data,
        .data_src1             = kparams->use_src1 ? octx->src[1]->data : 0,
        .data_dst              = dst->data,

        .vtcm_src0             = VTCM_LAYOUT_PTR(uint8_t, vtcm_base, layout.off_src0),
        .vtcm_dst              = VTCM_LAYOUT_PTR(uint8_t, vtcm_base, layout.off_dst),
        .vtcm_src1             = VTCM_LAYOUT_PTR_OPTIONAL(uint8_t, vtcm_base, layout.off_src1, kparams->use_src1),

        .vtcm_src0_size_per_hvx = (uint32_t) layout.src0_bytes_per_hvx,
        .vtcm_src1_size_per_hvx = (uint32_t) layout.src1_bytes_per_hvx,
        .vtcm_dst_size_per_hvx  = (uint32_t) layout.dst_bytes_per_hvx,

        .src0_spad_half_size   = (uint32_t) layout.src0_spad_half_size,
        .src1_spad_half_size   = (uint32_t) layout.src1_spad_half_size,
        .dst_spad_half_size    = (uint32_t) layout.dst_spad_half_size,

        .src0_row_size_aligned = (uint32_t) layout.src0_spad_half_size,
        .src1_row_size_aligned = (uint32_t) layout.src1_spad_half_size,
        .dst_row_size_aligned  = (uint32_t) layout.dst_spad_half_size,

        .use_f16               = kparams->use_f16 != 0,

        .n_head                = kparams->n_head,
        .n_head_log2           = kparams->n_head_log2,

        .scale                 = kparams->scale,
        .max_bias              = kparams->max_bias,
        .m0                    = kparams->m0,
        .m1                    = kparams->m1,

        .div_ne01              = kparams->div_ne01,
        .div_ne02              = kparams->div_ne02,
        .div_ne12              = kparams->div_ne12,
        .div_ne13              = kparams->div_ne13,

        .src0_nrows_per_hvx    = fastdiv(nrows + n_hvx - 1, &octx->n_hvx_div),
        .row_start             = row_start,
        .nrows                 = nrows,
    };

    if (kparams->max_bias > 0.0f && kparams->use_src1) {
        if (kparams->n_head > 512) {
            return HTP_STATUS_INVAL_PARAMS;
        }
        for (uint32_t h = 0; h < kparams->n_head; h += 32) {
            HVX_Vector v_slopes = hvx_alibi_slopes(h, 1, kparams->n_head_log2, kparams->m0, kparams->m1);
            hvx_vmem(&smctx.slopes[h]) = v_slopes;
        }
    }

    work_queue_func_t task_func = kparams->use_src1 ? softmax_thread_mask_dma : softmax_thread_dma;
    work_queue_run(octx->ctx->hvx_queue, task_func, &smctx, n_hvx);

    return HTP_STATUS_OK;
}

int op_softmax(struct htp_ops_context * octx) {
    int err = HTP_STATUS_OK;

    switch (octx->src[0]->type) {
        case HTP_TYPE_F32:
            err = execute_op_softmax_f32(octx);
            break;

        default:
            err = HTP_STATUS_NO_SUPPORT;
            break;
    }

    return err;
}
