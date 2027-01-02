#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-but-set-variable"

#include <HAP_farf.h>
#include <HAP_mem.h>
#include <HAP_ps.h>
#include <hexagon_protos.h>
#include <hexagon_types.h>
#include <math.h>
#include <qurt_thread.h>
#include <stdatomic.h>
#include <string.h>

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "htp-ctx.h"
#include "dma-queue.h"
#include "htp-trace.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "hvx-utils.h"
#include "ssm-conv.h"

struct htp_ssm_conv_context {
    struct htp_ops_context *                  octx;
    const struct htp_ssm_conv_kernel_params * kparams;
    uint32_t                                  nrows_per_hvx;
    uint32_t                                  d_inner_tile;
    uint32_t                                  row_start;
    uint32_t                                  nrows;
    bool                                      tree_verify;
    uint8_t                                   tap_row[8][32];
};

static inline bool ssm_conv_validate_tree_params(const struct htp_ssm_conv_kernel_params * kp) {
    if (kp->n_t < 1u || kp->n_t > 8u || kp->n_s != 1u || kp->d_conv < 1u || kp->d_conv > 32u) {
        return false;
    }
    if (kp->tree_parent[0] != -1) {
        return false;
    }
    for (uint32_t t = 1u; t < kp->n_t; ++t) {
        const int8_t p = kp->tree_parent[t];
        if (p < 0 || (uint32_t) p >= t) {
            return false;
        }
    }
    return true;
}

static inline void ssm_conv_build_tree_taps(
        uint8_t tap_row[8][32],
        uint32_t d_conv,
        uint32_t n_t,
        const int8_t tree_parent[8]) {
    const int32_t state_cols = (int32_t) d_conv - 1;
    for (uint32_t t = 0u; t < n_t; ++t) {
        for (uint32_t k = 0u; k < d_conv; ++k) {
            int32_t cur = (int32_t) t;
            int32_t rem = state_cols - (int32_t) k;
            while (rem > 0 && cur >= 0) {
                cur = tree_parent[cur];
                --rem;
            }
            if (cur >= 0) {
                tap_row[t][k] = (uint8_t) (state_cols + cur);
            } else {
                const int32_t hist_idx = state_cols - 1 - rem;
                const int32_t max_hist = state_cols > 0 ? (state_cols - 1) : 0;
                tap_row[t][k] = (uint8_t) (hist_idx < 0 ? 0 : (hist_idx > max_hist ? max_hist : hist_idx));
            }
        }
    }
}

static inline void ssm_conv_build_tree_taps4(
        uint8_t tap_row[8][4],
        uint32_t n_t,
        const int8_t tree_parent[8]) {
    for (uint32_t t = 0u; t < n_t; ++t) {
        for (uint32_t k = 0u; k < 4u; ++k) {
            int32_t cur = (int32_t) t;
            int32_t rem = (int32_t) (3u - k);
            while (rem > 0 && cur >= 0) {
                cur = tree_parent[cur];
                --rem;
            }
            if (cur >= 0) {
                tap_row[t][k] = (uint8_t) (3 + cur);
            } else {
                const int32_t hist_idx = 2 - rem;
                tap_row[t][k] = (uint8_t) (hist_idx < 0 ? 0 : (hist_idx > 2 ? 2 : hist_idx));
            }
        }
    }
}

// In-register 32x32 fp32 transpose using std 5-stage HVX vshuff butterfly.
static inline void hvx_transpose_32x32_f32(HVX_Vector m[32]) {
    HVX_Vector tmp[32];

    // Stage 0 (R = -4): pair (2i, 2i+1) for i = 0..15. m -> tmp.
    for (int i = 0; i < 16; ++i) {
        HVX_VectorPair p = Q6_W_vshuff_VVR(m[2*i + 1], m[2*i], -4);
        tmp[2*i + 0] = Q6_V_lo_W(p);
        tmp[2*i + 1] = Q6_V_hi_W(p);
    }

    // Stage 1 (R = -8): per block of 4, pair (b+0, b+2) and (b+1, b+3). tmp -> m.
    for (int b = 0; b < 32; b += 4) {
        HVX_VectorPair p0 = Q6_W_vshuff_VVR(tmp[b + 2], tmp[b + 0], -8);
        HVX_VectorPair p1 = Q6_W_vshuff_VVR(tmp[b + 3], tmp[b + 1], -8);
        m[b + 0] = Q6_V_lo_W(p0); m[b + 1] = Q6_V_hi_W(p0);
        m[b + 2] = Q6_V_lo_W(p1); m[b + 3] = Q6_V_hi_W(p1);
    }

    // Stage 2 (R = -16): per block of 8, pair (b+i, b+i+4) for i = 0..3. m -> tmp.
    for (int b = 0; b < 32; b += 8) {
        for (int i = 0; i < 4; ++i) {
            HVX_VectorPair p = Q6_W_vshuff_VVR(m[b + i + 4], m[b + i], -16);
            tmp[b + 2*i + 0] = Q6_V_lo_W(p);
            tmp[b + 2*i + 1] = Q6_V_hi_W(p);
        }
    }

    // Stage 3 (R = -32): per block of 16, pair (b+i, b+i+8) for i = 0..7. tmp -> m.
    for (int b = 0; b < 32; b += 16) {
        for (int i = 0; i < 8; ++i) {
            HVX_VectorPair p = Q6_W_vshuff_VVR(tmp[b + i + 8], tmp[b + i], -32);
            m[b + 2*i + 0] = Q6_V_lo_W(p);
            m[b + 2*i + 1] = Q6_V_hi_W(p);
        }
    }

    // Stage 4 (R = -64): pair (i, i+16) for i = 0..15. m -> tmp -> m.
    for (int i = 0; i < 16; ++i) {
        HVX_VectorPair p = Q6_W_vshuff_VVR(m[i + 16], m[i], -64);
        tmp[2 * i + 0]   = Q6_V_lo_W(p);
        tmp[2 * i + 1]   = Q6_V_hi_W(p);
    }

    for (int i = 0; i < 32; ++i) {
        m[i] = tmp[i];
    }
}

// HVX deinterleave for d_conv == 4: channel-major raw VTCM -> tap-major T VTCM
static inline void hvx_ssm_conv_unpack_to_T_4(const float * raw, float * T, uint32_t d_inner_per_hvx, uint32_t d_inner_stride) {
    for (uint32_t cb = 0; cb < d_inner_per_hvx; cb += VLEN_FP32) {
        HVX_Vector v0 = *(const HVX_Vector *)(raw + (cb + 0) * 4);
        HVX_Vector v1 = *(const HVX_Vector *)(raw + (cb + 8) * 4);
        HVX_Vector v2 = *(const HVX_Vector *)(raw + (cb + 16) * 4);
        HVX_Vector v3 = *(const HVX_Vector *)(raw + (cb + 24) * 4);

        HVX_VectorPair p01 = Q6_W_vdeal_VVR(v1, v0, -4);
        HVX_VectorPair p23 = Q6_W_vdeal_VVR(v3, v2, -4);

        HVX_VectorPair p_w02 = Q6_W_vdeal_VVR(Q6_V_lo_W(p23), Q6_V_lo_W(p01), -4);
        HVX_VectorPair p_w13 = Q6_W_vdeal_VVR(Q6_V_hi_W(p23), Q6_V_hi_W(p01), -4);

        *(HVX_Vector *)(T + 0 * d_inner_stride + cb) = Q6_V_lo_W(p_w02);
        *(HVX_Vector *)(T + 1 * d_inner_stride + cb) = Q6_V_lo_W(p_w13);
        *(HVX_Vector *)(T + 2 * d_inner_stride + cb) = Q6_V_hi_W(p_w02);
        *(HVX_Vector *)(T + 3 * d_inner_stride + cb) = Q6_V_hi_W(p_w13);
    }
}

// HVX transpose for general d_conv <= 32: channel-major raw VTCM -> tap-major T VTCM
static inline void hvx_ssm_conv_unpack_to_T_gen(const float * raw, float * T, uint32_t d_inner_per_hvx, uint32_t d_inner_stride, uint32_t d_conv) {
    uint32_t __attribute__((aligned(VLEN))) mask_buf[VLEN_FP32] = { 0 };
    for (uint32_t j = 0; j < d_conv; ++j) {
        mask_buf[j] = 0xFFFFFFFF;
    }
    const HVX_Vector mask = *(const HVX_Vector *) mask_buf;

    for (uint32_t cb = 0; cb < d_inner_per_hvx; cb += VLEN_FP32) {
        const uint32_t cb_n = MIN(VLEN_FP32, d_inner_per_hvx - cb);
        HVX_Vector sub[32];
        for (uint32_t r = 0; r < cb_n; ++r) {
            const float * ch_ptr = raw + (cb + r) * d_conv;
            sub[r] = Q6_V_vand_VV(*(const HVX_UVector *) ch_ptr, mask);
        }
        for (uint32_t r = cb_n; r < 32; ++r) {
            sub[r] = hvx_vec_splat_f32(0.0f);
        }

        hvx_transpose_32x32_f32(sub);

        for (uint32_t j = 0; j < d_conv; ++j) {
            *(HVX_Vector *)(T + j * d_inner_stride + cb) = sub[j];
        }
    }
}

static inline void hvx_ssm_conv_unpack_to_T(const float * raw, float * T, uint32_t d_inner_per_hvx, uint32_t d_inner_stride, uint32_t d_conv) {
    if (d_conv == 4 && (d_inner_per_hvx % VLEN_FP32 == 0)) {
        hvx_ssm_conv_unpack_to_T_4(raw, T, d_inner_per_hvx, d_inner_stride);
    } else {
        hvx_ssm_conv_unpack_to_T_gen(raw, T, d_inner_per_hvx, d_inner_stride, d_conv);
    }
}

// 4-way ILP interleaved fast SiLU: out_k = x_k / (1 + exp(-x_k)) (<1.2e-6 sigmoid error vs fp64).
// On HVX v79+ (XQF32), uses x / (1 + 2^(-x * log2(e))) with exact IEEE round-to-nearest-even
// (1.5 * 2^23) so |f| <= 0.5, a degree-4 Chebyshev minimax polynomial on [-0.5, 0.5] (c0 = 1.0f),
// and 3-step pure-qf32 Newton-Raphson reciprocal (<9.1e-7 sigmoid error). Eliminates the
// numerator exp(+x/2) register live-range (4 HVX regs + 16 ops per 4 vecs -> 0 spills).
// On pre-v79 HVX (v73/v75), keeps the Padé exp(x/2)/(exp(x/2)+exp(-x/2)) formulation with
// per-step Vsf renormalization for optimal throughput without extra Horner renormalizations.
static inline void hvx_ssm_conv_silu_f32x4(
        HVX_Vector x0, HVX_Vector x1, HVX_Vector x2, HVX_Vector x3,
        HVX_Vector * o0, HVX_Vector * o1, HVX_Vector * o2, HVX_Vector * o3) {
#if __HVX_ARCH__ >= 79
    // Clamping upper bound to +18.0f guarantees exp(-18.0f) < 2^-25 so 1 + exp(-x) == 1.0f in fp32
    // (preserving exact identity silu(x) == x for x >= 18.0f without an extra upper vmux) while
    // keeping exponent shifts safely inside [100, 250] (zero subnormal or overflow wrap).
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

    const HVX_Vector y0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x0, Q6_Vsf_equals_Vqf32(r0)));
    const HVX_Vector y1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x1, Q6_Vsf_equals_Vqf32(r1)));
    const HVX_Vector y2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x2, Q6_Vsf_equals_Vqf32(r2)));
    const HVX_Vector y3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x3, Q6_Vsf_equals_Vqf32(r3)));

    *o0 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x0, min_x), y0, v_zero);
    *o1 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x1, min_x), y1, v_zero);
    *o2 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x2, min_x), y2, v_zero);
    *o3 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x3, min_x), y3, v_zero);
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

    // Pre-v79 HVX: renormalize to sf each NR step to preserve full 23-bit mantissa precision.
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

    const HVX_Vector y0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x0, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(p0_sf, r0))));
    const HVX_Vector y1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x1, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(p1_sf, r1))));
    const HVX_Vector y2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x2, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(p2_sf, r2))));
    const HVX_Vector y3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x3, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(p3_sf, r3))));

    *o0 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x0, min_exp), y0, v_zero);
    *o1 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x1, min_exp), y1, v_zero);
    *o2 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x2, min_exp), y2, v_zero);
    *o3 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x3, min_exp), y3, v_zero);
#endif
}

// Pure in-register HVX 3-way deinterleave / interleave tables (zero vgather/vscatter).
// Every 32-channel block is 3 contiguous 128B vectors (96 floats = 32 x 3 taps).
//   unpack: Q6_V_vdelta_VV  (MSB->LSB stages 6..0) extracts each tap slice into contiguous lanes.
//   pack  : Q6_V_vrdelta_VV (LSB->MSB stages 0..6) scatters contiguous tap slices to mod-3 lanes.
static const uint32_t k_ssm3_unpack_vdelta[9][32] __attribute__((aligned(128))) = {
    /* [0] a0: in0[0,3..30] -> [0..10] */ {
        0x00000000u, 0x28282828u, 0x50505050u, 0x08080808u, 0x20202020u, 0x48484848u, 0x10101010u, 0x28282828u,
        0x40404040u, 0x08080808u, 0x10101010u, 0x40404040u, 0x00000000u, 0x00000000u, 0x40404040u, 0x00000000u,
        0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
        0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    },
    /* [1] a1: in1[1,4..31] -> [11..21] */ {
        0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
        0x00000000u, 0x20202020u, 0x00000000u, 0x08080808u, 0x20202020u, 0x08080808u, 0x10101010u, 0x28282828u,
        0x00000000u, 0x28282828u, 0x10101010u, 0x08080808u, 0x20202020u, 0x08080808u, 0x00000000u, 0x20202020u,
        0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    },
    /* [2] a2: in2[2,5..29] -> [22..31] */ {
        0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
        0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
        0x00000000u, 0x00000000u, 0x40404040u, 0x00000000u, 0x00000000u, 0x40404040u, 0x10101010u, 0x08080808u,
        0x40404040u, 0x28282828u, 0x10101010u, 0x48484848u, 0x20202020u, 0x08080808u, 0x50505050u, 0x28282828u,
    },
    /* [3] b0: in0[1,4..31] -> [0..10] */ {
        0x54545454u, 0x04040404u, 0x24242424u, 0x54545454u, 0x14141414u, 0x24242424u, 0x44444444u, 0x14141414u,
        0x14141414u, 0x44444444u, 0x04040404u, 0x10101010u, 0x40404040u, 0x00000000u, 0x00000000u, 0x40404040u,
        0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
        0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    },
    /* [4] b1: in1[2,5..29] -> [11..20] */ {
        0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
        0x00000000u, 0x00000000u, 0x20202020u, 0x04040404u, 0x14141414u, 0x24242424u, 0x04040404u, 0x14141414u,
        0x14141414u, 0x04040404u, 0x24242424u, 0x14141414u, 0x04040404u, 0x20202020u, 0x00000000u, 0x00000000u,
        0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    },
    /* [5] b2: in2[0,3..30] -> [21..31] */ {
        0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
        0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
        0x40404040u, 0x00000000u, 0x00000000u, 0x40404040u, 0x10101010u, 0x04040404u, 0x44444444u, 0x14141414u,
        0x14141414u, 0x44444444u, 0x24242424u, 0x14141414u, 0x54545454u, 0x24242424u, 0x04040404u, 0x54545454u,
    },
    /* [6] c0: in0[2,5..29] -> [0..9] */ {
        0x28282828u, 0x50505050u, 0x08080808u, 0x20202020u, 0x48484848u, 0x10101010u, 0x28282828u, 0x40404040u,
        0x08080808u, 0x10101010u, 0x40404040u, 0x00000000u, 0x00000000u, 0x40404040u, 0x00000000u, 0x00000000u,
        0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
        0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    },
    /* [7] c1: in1[0,3..30] -> [10..20] */ {
        0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
        0x20202020u, 0x00000000u, 0x08080808u, 0x20202020u, 0x08080808u, 0x10101010u, 0x28282828u, 0x00000000u,
        0x28282828u, 0x10101010u, 0x08080808u, 0x20202020u, 0x08080808u, 0x00000000u, 0x20202020u, 0x00000000u,
        0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    },
    /* [8] c2: in2[1,4..31] -> [21..31] */ {
        0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
        0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
        0x00000000u, 0x40404040u, 0x00000000u, 0x00000000u, 0x40404040u, 0x10101010u, 0x08080808u, 0x40404040u,
        0x28282828u, 0x10101010u, 0x48484848u, 0x20202020u, 0x08080808u, 0x50505050u, 0x28282828u, 0x00000000u,
    },
};

static const uint32_t k_ssm3_pack_vrdelta[9][32] __attribute__((aligned(128))) = {
    /* [0] a0: r0[0..10] -> out0[0,3..30] */ {
        0x00000000u, 0x08080808u, 0x10101010u, 0x08080808u, 0x00000000u, 0x08080808u, 0x10101010u, 0x08080808u,
        0x00000000u, 0x20202020u, 0x00000000u, 0x08080808u, 0x20202020u, 0x00000000u, 0x10101010u, 0x20202020u,
        0x00000000u, 0x00000000u, 0x40404040u, 0x00000000u, 0x00000000u, 0x40404040u, 0x00000000u, 0x00000000u,
        0x40404040u, 0x00000000u, 0x00000000u, 0x40404040u, 0x00000000u, 0x00000000u, 0x40404040u, 0x00000000u,
    },
    /* [1] a1: r0[11..21] -> out1[1,4..31] */ {
        0x00000000u, 0x20202020u, 0x00000000u, 0x00000000u, 0x20202020u, 0x00000000u, 0x00000000u, 0x20202020u,
        0x00000000u, 0x08080808u, 0x10101010u, 0x00000000u, 0x00000000u, 0x08080808u, 0x00000000u, 0x08080808u,
        0x00000000u, 0x08080808u, 0x00000000u, 0x08080808u, 0x00000000u, 0x00000000u, 0x10101010u, 0x08080808u,
        0x00000000u, 0x20202020u, 0x00000000u, 0x00000000u, 0x20202020u, 0x00000000u, 0x00000000u, 0x20202020u,
    },
    /* [2] a2: r0[22..31] -> out2[2,5..29] */ {
        0x00000000u, 0x00000000u, 0x40404040u, 0x00000000u, 0x00000000u, 0x40404040u, 0x00000000u, 0x00000000u,
        0x40404040u, 0x00000000u, 0x00000000u, 0x40404040u, 0x00000000u, 0x00000000u, 0x40404040u, 0x00000000u,
        0x00000000u, 0x20202020u, 0x10101010u, 0x00000000u, 0x20202020u, 0x08080808u, 0x00000000u, 0x20202020u,
        0x00000000u, 0x08080808u, 0x10101010u, 0x08080808u, 0x00000000u, 0x08080808u, 0x10101010u, 0x08080808u,
    },
    /* [3] b0: r1[0..10] -> out0[1,4..31] */ {
        0x14141414u, 0x04040404u, 0x04040404u, 0x14141414u, 0x14141414u, 0x04040404u, 0x04040404u, 0x14141414u,
        0x04040404u, 0x04040404u, 0x20202020u, 0x04040404u, 0x10101010u, 0x20202020u, 0x00000000u, 0x10101010u,
        0x40404040u, 0x00000000u, 0x00000000u, 0x40404040u, 0x00000000u, 0x00000000u, 0x40404040u, 0x00000000u,
        0x00000000u, 0x40404040u, 0x00000000u, 0x00000000u, 0x40404040u, 0x00000000u, 0x00000000u, 0x40404040u,
    },
    /* [4] b1: r1[11..20] -> out1[2,5..29] */ {
        0x00000000u, 0x00000000u, 0x20202020u, 0x00000000u, 0x00000000u, 0x20202020u, 0x00000000u, 0x00000000u,
        0x10101010u, 0x00000000u, 0x04040404u, 0x10101010u, 0x04040404u, 0x04040404u, 0x04040404u, 0x04040404u,
        0x04040404u, 0x04040404u, 0x04040404u, 0x04040404u, 0x10101010u, 0x04040404u, 0x00000000u, 0x10101010u,
        0x00000000u, 0x00000000u, 0x20202020u, 0x00000000u, 0x00000000u, 0x20202020u, 0x00000000u, 0x00000000u,
    },
    /* [5] b2: r1[21..31] -> out2[0,3..30] */ {
        0x40404040u, 0x00000000u, 0x00000000u, 0x40404040u, 0x00000000u, 0x00000000u, 0x40404040u, 0x00000000u,
        0x00000000u, 0x40404040u, 0x00000000u, 0x00000000u, 0x40404040u, 0x00000000u, 0x00000000u, 0x40404040u,
        0x10101010u, 0x00000000u, 0x20202020u, 0x10101010u, 0x04040404u, 0x20202020u, 0x04040404u, 0x04040404u,
        0x14141414u, 0x04040404u, 0x04040404u, 0x14141414u, 0x14141414u, 0x04040404u, 0x04040404u, 0x14141414u,
    },
    /* [6] c0: r2[0..9] -> out0[2,5..29] */ {
        0x08080808u, 0x10101010u, 0x08080808u, 0x00000000u, 0x08080808u, 0x10101010u, 0x08080808u, 0x00000000u,
        0x20202020u, 0x00000000u, 0x08080808u, 0x20202020u, 0x00000000u, 0x10101010u, 0x20202020u, 0x00000000u,
        0x00000000u, 0x40404040u, 0x00000000u, 0x00000000u, 0x40404040u, 0x00000000u, 0x00000000u, 0x40404040u,
        0x00000000u, 0x00000000u, 0x40404040u, 0x00000000u, 0x00000000u, 0x40404040u, 0x00000000u, 0x00000000u,
    },
    /* [7] c1: r2[10..20] -> out1[0,3..30] */ {
        0x20202020u, 0x00000000u, 0x00000000u, 0x20202020u, 0x00000000u, 0x00000000u, 0x20202020u, 0x00000000u,
        0x08080808u, 0x10101010u, 0x00000000u, 0x00000000u, 0x08080808u, 0x00000000u, 0x08080808u, 0x00000000u,
        0x08080808u, 0x00000000u, 0x08080808u, 0x00000000u, 0x00000000u, 0x10101010u, 0x08080808u, 0x00000000u,
        0x20202020u, 0x00000000u, 0x00000000u, 0x20202020u, 0x00000000u, 0x00000000u, 0x20202020u, 0x00000000u,
    },
    /* [8] c2: r2[21..31] -> out2[1,4..31] */ {
        0x00000000u, 0x40404040u, 0x00000000u, 0x00000000u, 0x40404040u, 0x00000000u, 0x00000000u, 0x40404040u,
        0x00000000u, 0x00000000u, 0x40404040u, 0x00000000u, 0x00000000u, 0x40404040u, 0x00000000u, 0x00000000u,
        0x20202020u, 0x10101010u, 0x00000000u, 0x20202020u, 0x08080808u, 0x00000000u, 0x20202020u, 0x00000000u,
        0x08080808u, 0x10101010u, 0x08080808u, 0x00000000u, 0x08080808u, 0x10101010u, 0x08080808u, 0x00000000u,
    },
};

static const int32_t k_ssm3_mod0[32] __attribute__((aligned(128))) = {
    1,0,0, 1,0,0, 1,0,0, 1,0,0, 1,0,0, 1,0,0, 1,0,0, 1,0,0, 1,0,0, 1,0,0, 1,0,
};
static const int32_t k_ssm3_mod1[32] __attribute__((aligned(128))) = {
    0,1,0, 0,1,0, 0,1,0, 0,1,0, 0,1,0, 0,1,0, 0,1,0, 0,1,0, 0,1,0, 0,1,0, 0,1,
};

// Pure in-register HVX deinterleave for d_conv == 3: raw [n_vecs*32, 3] -> 3 tap rows [n_vecs*32].
static __attribute__((noinline)) void hvx_ssm_conv_unpack_to_T_3_ptrs(
        const float * restrict raw,
        HVX_Vector * restrict t0,
        HVX_Vector * restrict t1,
        HVX_Vector * restrict t2,
        uint32_t n_vecs) {
    const HVX_Vector c_a0 = hvx_vmem(k_ssm3_unpack_vdelta[0]);
    const HVX_Vector c_a1 = hvx_vmem(k_ssm3_unpack_vdelta[1]);
    const HVX_Vector c_a2 = hvx_vmem(k_ssm3_unpack_vdelta[2]);
    const HVX_Vector c_b0 = hvx_vmem(k_ssm3_unpack_vdelta[3]);
    const HVX_Vector c_b1 = hvx_vmem(k_ssm3_unpack_vdelta[4]);
    const HVX_Vector c_b2 = hvx_vmem(k_ssm3_unpack_vdelta[5]);
    const HVX_Vector c_c0 = hvx_vmem(k_ssm3_unpack_vdelta[6]);
    const HVX_Vector c_c1 = hvx_vmem(k_ssm3_unpack_vdelta[7]);
    const HVX_Vector c_c2 = hvx_vmem(k_ssm3_unpack_vdelta[8]);

    const HVX_VectorPred q40 = Q6_Q_vsetq_R(40);
    const HVX_VectorPred q44 = Q6_Q_vsetq_R(44);
    const HVX_VectorPred q84 = Q6_Q_vsetq_R(84);
    const HVX_VectorPred q88 = Q6_Q_vsetq_R(88);

    const HVX_Vector * restrict vin = (const HVX_Vector *) raw;
    for (uint32_t v = 0; v < n_vecs; ++v) {
        const HVX_Vector in0 = vin[3u * v + 0u];
        const HVX_Vector in1 = vin[3u * v + 1u];
        const HVX_Vector in2 = vin[3u * v + 2u];

        const HVX_Vector a0 = Q6_V_vdelta_VV(in0, c_a0);
        const HVX_Vector a1 = Q6_V_vdelta_VV(in1, c_a1);
        const HVX_Vector a2 = Q6_V_vdelta_VV(in2, c_a2);

        const HVX_Vector b0 = Q6_V_vdelta_VV(in0, c_b0);
        const HVX_Vector b1 = Q6_V_vdelta_VV(in1, c_b1);
        const HVX_Vector b2 = Q6_V_vdelta_VV(in2, c_b2);

        const HVX_Vector c0 = Q6_V_vdelta_VV(in0, c_c0);
        const HVX_Vector c1 = Q6_V_vdelta_VV(in1, c_c1);
        const HVX_Vector c2 = Q6_V_vdelta_VV(in2, c_c2);

        t0[v] = Q6_V_vmux_QVV(q44, a0, Q6_V_vmux_QVV(q88, a1, a2));
        t1[v] = Q6_V_vmux_QVV(q44, b0, Q6_V_vmux_QVV(q84, b1, b2));
        t2[v] = Q6_V_vmux_QVV(q40, c0, Q6_V_vmux_QVV(q84, c1, c2));
    }
}

static inline void hvx_ssm_conv_unpack_to_T_3(const float * raw, float * T, uint32_t d_inner_per_hvx, uint32_t d_inner_stride) {
    const uint32_t n_vecs = d_inner_per_hvx / VLEN_FP32;
    HVX_Vector * t0 = (HVX_Vector *) (T + 0u * (size_t) d_inner_stride);
    HVX_Vector * t1 = (HVX_Vector *) (T + 1u * (size_t) d_inner_stride);
    HVX_Vector * t2 = (HVX_Vector *) (T + 2u * (size_t) d_inner_stride);
    hvx_ssm_conv_unpack_to_T_3_ptrs(raw, t0, t1, t2, n_vecs);
}

// Pure in-register HVX interleave for d_conv == 3: 3 tap rows [n_vecs*32] -> packed [n_vecs*32, 3].
static __attribute__((noinline)) void hvx_ssm_conv_pack_from_T_3_ptrs(
        const HVX_Vector * restrict r0,
        const HVX_Vector * restrict r1,
        const HVX_Vector * restrict r2,
        HVX_Vector * restrict vout,
        uint32_t n_vecs) {
    const HVX_Vector c_a0 = hvx_vmem(k_ssm3_pack_vrdelta[0]);
    const HVX_Vector c_a1 = hvx_vmem(k_ssm3_pack_vrdelta[1]);
    const HVX_Vector c_a2 = hvx_vmem(k_ssm3_pack_vrdelta[2]);
    const HVX_Vector c_b0 = hvx_vmem(k_ssm3_pack_vrdelta[3]);
    const HVX_Vector c_b1 = hvx_vmem(k_ssm3_pack_vrdelta[4]);
    const HVX_Vector c_b2 = hvx_vmem(k_ssm3_pack_vrdelta[5]);
    const HVX_Vector c_c0 = hvx_vmem(k_ssm3_pack_vrdelta[6]);
    const HVX_Vector c_c1 = hvx_vmem(k_ssm3_pack_vrdelta[7]);
    const HVX_Vector c_c2 = hvx_vmem(k_ssm3_pack_vrdelta[8]);

    const HVX_VectorPred q_mod0 = Q6_Q_vcmp_gt_VwVw(hvx_vmem(k_ssm3_mod0), Q6_V_vzero());
    const HVX_VectorPred q_mod1 = Q6_Q_vcmp_gt_VwVw(hvx_vmem(k_ssm3_mod1), Q6_V_vzero());

    for (uint32_t v = 0; v < n_vecs; ++v) {
        const HVX_Vector va = r0[v];
        const HVX_Vector vb = r1[v];
        const HVX_Vector vc = r2[v];

        const HVX_Vector o0_a = Q6_V_vrdelta_VV(va, c_a0);
        const HVX_Vector o0_b = Q6_V_vrdelta_VV(vb, c_b0);
        const HVX_Vector o0_c = Q6_V_vrdelta_VV(vc, c_c0);

        const HVX_Vector o1_c = Q6_V_vrdelta_VV(vc, c_c1);
        const HVX_Vector o1_a = Q6_V_vrdelta_VV(va, c_a1);
        const HVX_Vector o1_b = Q6_V_vrdelta_VV(vb, c_b1);

        const HVX_Vector o2_b = Q6_V_vrdelta_VV(vb, c_b2);
        const HVX_Vector o2_c = Q6_V_vrdelta_VV(vc, c_c2);
        const HVX_Vector o2_a = Q6_V_vrdelta_VV(va, c_a2);

        vout[3u * v + 0u] = Q6_V_vmux_QVV(q_mod0, o0_a, Q6_V_vmux_QVV(q_mod1, o0_b, o0_c));
        vout[3u * v + 1u] = Q6_V_vmux_QVV(q_mod0, o1_c, Q6_V_vmux_QVV(q_mod1, o1_a, o1_b));
        vout[3u * v + 2u] = Q6_V_vmux_QVV(q_mod0, o2_b, Q6_V_vmux_QVV(q_mod1, o2_c, o2_a));
    }
}

// Channel-outer sliding-window d_conv==4 conv for direct_snap:
// Keeps w0..w3 and sliding x0..x2 register-resident across all n_t tokens (2 vectors at a time for full ILP).
static __attribute__((noinline)) void hvx_ssm_conv_direct_snap_conv4(
        const uint8_t * restrict seq_T,
        size_t seq_row_b,
        const float * restrict w_T,
        uint32_t cn,
        uint8_t * restrict dst_buf,
        uint32_t n_t) {
    const uint32_t n_vecs = cn / VLEN_FP32;
    const HVX_Vector * restrict w0p = (const HVX_Vector *) (w_T + 0u * (size_t) cn);
    const HVX_Vector * restrict w1p = (const HVX_Vector *) (w_T + 1u * (size_t) cn);
    const HVX_Vector * restrict w2p = (const HVX_Vector *) (w_T + 2u * (size_t) cn);
    const HVX_Vector * restrict w3p = (const HVX_Vector *) (w_T + 3u * (size_t) cn);
    const size_t row_vecs = seq_row_b / sizeof(HVX_Vector);
    const HVX_Vector * restrict seqv = (const HVX_Vector *) seq_T;
    HVX_Vector * restrict dstv       = (HVX_Vector *) dst_buf;

    uint32_t v = 0;
    for (; v + 2u <= n_vecs; v += 2u) {
        const HVX_Vector w0a = w0p[v + 0u], w0b = w0p[v + 1u];
        const HVX_Vector w1a = w1p[v + 0u], w1b = w1p[v + 1u];
        const HVX_Vector w2a = w2p[v + 0u], w2b = w2p[v + 1u];
        const HVX_Vector w3a = w3p[v + 0u], w3b = w3p[v + 1u];

        HVX_Vector x0a = seqv[0u * row_vecs + v + 0u], x0b = seqv[0u * row_vecs + v + 1u];
        HVX_Vector x1a = seqv[1u * row_vecs + v + 0u], x1b = seqv[1u * row_vecs + v + 1u];
        HVX_Vector x2a = seqv[2u * row_vecs + v + 0u], x2b = seqv[2u * row_vecs + v + 1u];

        for (uint32_t t = 0; t < n_t; ++t) {
            const HVX_Vector x3a = seqv[(size_t) (t + 3u) * row_vecs + v + 0u];
            const HVX_Vector x3b = seqv[(size_t) (t + 3u) * row_vecs + v + 1u];

            const HVX_Vector aa = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x0a, w0a),
                                                           Q6_Vqf32_vmpy_VsfVsf(x1a, w1a));
            const HVX_Vector ba = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x2a, w2a),
                                                           Q6_Vqf32_vmpy_VsfVsf(x3a, w3a));
            const HVX_Vector ab = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x0b, w0b),
                                                           Q6_Vqf32_vmpy_VsfVsf(x1b, w1b));
            const HVX_Vector bb = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x2b, w2b),
                                                           Q6_Vqf32_vmpy_VsfVsf(x3b, w3b));

            dstv[(size_t) t * row_vecs + v + 0u] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(aa, ba));
            dstv[(size_t) t * row_vecs + v + 1u] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(ab, bb));

            x0a = x1a; x1a = x2a; x2a = x3a;
            x0b = x1b; x1b = x2b; x2b = x3b;
        }
    }
    for (; v < n_vecs; ++v) {
        const HVX_Vector w0 = w0p[v], w1 = w1p[v], w2 = w2p[v], w3 = w3p[v];
        HVX_Vector x0 = seqv[0u * row_vecs + v];
        HVX_Vector x1 = seqv[1u * row_vecs + v];
        HVX_Vector x2 = seqv[2u * row_vecs + v];
        for (uint32_t t = 0; t < n_t; ++t) {
            const HVX_Vector x3 = seqv[(size_t) (t + 3u) * row_vecs + v];
            const HVX_Vector a  = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x0, w0),
                                                           Q6_Vqf32_vmpy_VsfVsf(x1, w1));
            const HVX_Vector b  = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x2, w2),
                                                           Q6_Vqf32_vmpy_VsfVsf(x3, w3));
            dstv[(size_t) t * row_vecs + v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(a, b));
            x0 = x1; x1 = x2; x2 = x3;
        }
    }
}

// Channel-outer tree-verify d_conv==4 conv for direct_snap:
// Reads 4 ancestor rows per node directly from VTCM seq_T[0..3+n_t-1] while keeping w0..w3 register-resident.
static __attribute__((noinline)) void hvx_ssm_conv_direct_snap_conv4_tree(
        const uint8_t * restrict seq_T,
        size_t seq_row_b,
        const float * restrict w_T,
        uint32_t cn,
        uint8_t * restrict dst_buf,
        uint32_t n_t,
        const uint8_t tap_row[8][4]) {
    const uint32_t n_vecs = cn / VLEN_FP32;
    const HVX_Vector * restrict w0p = (const HVX_Vector *) (w_T + 0u * (size_t) cn);
    const HVX_Vector * restrict w1p = (const HVX_Vector *) (w_T + 1u * (size_t) cn);
    const HVX_Vector * restrict w2p = (const HVX_Vector *) (w_T + 2u * (size_t) cn);
    const HVX_Vector * restrict w3p = (const HVX_Vector *) (w_T + 3u * (size_t) cn);
    const size_t row_vecs = seq_row_b / sizeof(HVX_Vector);
    const HVX_Vector * restrict seqv = (const HVX_Vector *) seq_T;
    HVX_Vector * restrict dstv       = (HVX_Vector *) dst_buf;

    uint32_t v = 0;
    for (; v + 2u <= n_vecs; v += 2u) {
        const HVX_Vector w0a = w0p[v + 0u], w0b = w0p[v + 1u];
        const HVX_Vector w1a = w1p[v + 0u], w1b = w1p[v + 1u];
        const HVX_Vector w2a = w2p[v + 0u], w2b = w2p[v + 1u];
        const HVX_Vector w3a = w3p[v + 0u], w3b = w3p[v + 1u];

        for (uint32_t t = 0; t < n_t; ++t) {
            const size_t r0 = (size_t) tap_row[t][0] * row_vecs;
            const size_t r1 = (size_t) tap_row[t][1] * row_vecs;
            const size_t r2 = (size_t) tap_row[t][2] * row_vecs;
            const size_t r3 = (size_t) tap_row[t][3] * row_vecs;

            const HVX_Vector x0a = seqv[r0 + v + 0u], x0b = seqv[r0 + v + 1u];
            const HVX_Vector x1a = seqv[r1 + v + 0u], x1b = seqv[r1 + v + 1u];
            const HVX_Vector x2a = seqv[r2 + v + 0u], x2b = seqv[r2 + v + 1u];
            const HVX_Vector x3a = seqv[r3 + v + 0u], x3b = seqv[r3 + v + 1u];

            const HVX_Vector aa = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x0a, w0a),
                                                           Q6_Vqf32_vmpy_VsfVsf(x1a, w1a));
            const HVX_Vector ba = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x2a, w2a),
                                                           Q6_Vqf32_vmpy_VsfVsf(x3a, w3a));
            const HVX_Vector ab = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x0b, w0b),
                                                           Q6_Vqf32_vmpy_VsfVsf(x1b, w1b));
            const HVX_Vector bb = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x2b, w2b),
                                                           Q6_Vqf32_vmpy_VsfVsf(x3b, w3b));

            dstv[(size_t) t * row_vecs + v + 0u] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(aa, ba));
            dstv[(size_t) t * row_vecs + v + 1u] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(ab, bb));
        }
    }
    for (; v < n_vecs; ++v) {
        const HVX_Vector w0 = w0p[v], w1 = w1p[v], w2 = w2p[v], w3 = w3p[v];
        for (uint32_t t = 0; t < n_t; ++t) {
            const HVX_Vector x0 = seqv[(size_t) tap_row[t][0] * row_vecs + v];
            const HVX_Vector x1 = seqv[(size_t) tap_row[t][1] * row_vecs + v];
            const HVX_Vector x2 = seqv[(size_t) tap_row[t][2] * row_vecs + v];
            const HVX_Vector x3 = seqv[(size_t) tap_row[t][3] * row_vecs + v];
            const HVX_Vector a  = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x0, w0),
                                                           Q6_Vqf32_vmpy_VsfVsf(x1, w1));
            const HVX_Vector b  = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x2, w2),
                                                           Q6_Vqf32_vmpy_VsfVsf(x3, w3));
            dstv[(size_t) t * row_vecs + v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(a, b));
        }
    }
}

static __attribute__((noinline)) void hvx_ssm_conv_prefill_tree(
        const float * restrict src0_T,
        const float * restrict wp,
        float * restrict       op,
        uint32_t               d_conv,
        uint32_t               d_inner_stride,
        uint32_t               dst_tile_stride,
        uint32_t               n_t,
        const uint8_t          tap_row[8][32]) {
    const uint32_t C_TILE = VLEN_FP32;
    if (d_conv == 4u) {
        const HVX_Vector w0 = *(const HVX_Vector *) (wp);
        const HVX_Vector w1 = *(const HVX_Vector *) (wp + d_inner_stride);
        const HVX_Vector w2 = *(const HVX_Vector *) (wp + 2u * d_inner_stride);
        const HVX_Vector w3 = *(const HVX_Vector *) (wp + 3u * d_inner_stride);
        for (uint32_t t = 0; t < n_t; ++t) {
            const HVX_Vector x0 = *(const HVX_Vector *) (src0_T + (size_t) tap_row[t][0] * C_TILE);
            const HVX_Vector x1 = *(const HVX_Vector *) (src0_T + (size_t) tap_row[t][1] * C_TILE);
            const HVX_Vector x2 = *(const HVX_Vector *) (src0_T + (size_t) tap_row[t][2] * C_TILE);
            const HVX_Vector x3 = *(const HVX_Vector *) (src0_T + (size_t) tap_row[t][3] * C_TILE);
            const HVX_Vector a  = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x0, w0),
                                                           Q6_Vqf32_vmpy_VsfVsf(x1, w1));
            const HVX_Vector b  = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x2, w2),
                                                           Q6_Vqf32_vmpy_VsfVsf(x3, w3));
            *(HVX_Vector *) (op + (size_t) t * dst_tile_stride) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(a, b));
        }
    } else {
        for (uint32_t t = 0; t < n_t; ++t) {
            HVX_Vector acc = hvx_vec_splat_f32(0.0f);
            for (uint32_t j = 0; j < d_conv; ++j) {
                const HVX_Vector x = *(const HVX_Vector *) (src0_T + (size_t) tap_row[t][j] * C_TILE);
                const HVX_Vector w = *(const HVX_Vector *) (wp + (size_t) j * d_inner_stride);
                acc                = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(x, w));
            }
            *(HVX_Vector *) (op + (size_t) t * dst_tile_stride) = Q6_Vsf_equals_Vqf32(acc);
        }
    }
}

static __attribute__((noinline)) void hvx_ssm_conv_silu_vtcm(float * restrict buf, uint32_t n_vecs) {
    HVX_Vector * restrict vbuf = (HVX_Vector *) buf;
    uint32_t i = 0;
    for (; i + 4u <= n_vecs; i += 4u) {
        HVX_Vector o0, o1, o2, o3;
        hvx_ssm_conv_silu_f32x4(vbuf[i + 0], vbuf[i + 1], vbuf[i + 2], vbuf[i + 3], &o0, &o1, &o2, &o3);
        vbuf[i + 0] = o0;
        vbuf[i + 1] = o1;
        vbuf[i + 2] = o2;
        vbuf[i + 3] = o3;
    }
    for (; i < n_vecs; ++i) {
        vbuf[i] = hvx_vec_silu_f32(vbuf[i]);
    }
}

// Decode dot product specialization for d_conv == 4: multiply in the raw channel-major layout,
// then deinterleave the products so each vector holds one tap of 32 channels, and sum.
// Keeps both operands in DMA layout - no transpose, no scratch.
static inline void hvx_ssm_conv_decode_4(const float * x, const float * w, float * out, uint32_t n_ch) {
    for (uint32_t cb = 0; cb < n_ch; cb += VLEN_FP32) {
        const float * xp = x + cb * 4;
        const float * wp = w + cb * 4;

        // Convert products to IEEE sf before untyped vdeal permutes: on HVX v79+ (XQF32),
        // non-QF32 permutes strip hidden XQF32 register metadata and corrupt zero/underflow lanes.
        HVX_Vector p0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(xp +  0), *(const HVX_Vector *)(wp +  0)));
        HVX_Vector p1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(xp + 32), *(const HVX_Vector *)(wp + 32)));
        HVX_Vector p2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(xp + 64), *(const HVX_Vector *)(wp + 64)));
        HVX_Vector p3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(xp + 96), *(const HVX_Vector *)(wp + 96)));

        HVX_VectorPair p01 = Q6_W_vdeal_VVR(p1, p0, -4);
        HVX_VectorPair p23 = Q6_W_vdeal_VVR(p3, p2, -4);

        HVX_VectorPair q02 = Q6_W_vdeal_VVR(Q6_V_lo_W(p23), Q6_V_lo_W(p01), -4);
        HVX_VectorPair q13 = Q6_W_vdeal_VVR(Q6_V_hi_W(p23), Q6_V_hi_W(p01), -4);

        HVX_Vector a = Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(q02), Q6_V_lo_W(q13));
        HVX_Vector b = Q6_Vqf32_vadd_VsfVsf(Q6_V_hi_W(q02), Q6_V_hi_W(q13));

        *(HVX_Vector *)(out + cb) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(a, b));
    }
}

// Transpose src0 for prefill: one 32-channel block {32, ncs} (VTCM) -> T {ncs, 32} (VTCM).
// One VTCM gather per output row: lane r picks channel cb+r, the region bound drops
// the lanes past the channel tail.
static inline void hvx_ssm_conv_transpose_block(const float * raw_block,
                                                float *       T,
                                                uint32_t      raw_stride_bytes,
                                                uint32_t      ncs,
                                                uint32_t      cb_n,
                                                HVX_Vector    vv) {
    const size_t   base = (size_t) raw_block;
    const uint32_t mu   = cb_n * raw_stride_bytes - 1;

    for (uint32_t t = 0; t < ncs; ++t) {
        Q6_vgather_ARMVw((HVX_Vector *) (T + (size_t) t * VLEN_FP32), base + t * sizeof(float), mu, vv);
    }
}

// Single-token decode worker (n_t == 1)
static void ssm_conv_thread_f32_decode(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct htp_ssm_conv_context *             scctx   = (struct htp_ssm_conv_context *) data;
    struct htp_ops_context *                  octx    = scctx->octx;
    const struct htp_ssm_conv_kernel_params * kparams = scctx->kparams;

    const struct htp_tensor * restrict src0 = octx->src[0];
    const struct htp_tensor * restrict src1 = octx->src[1];
    const struct htp_tensor * restrict dst  = octx->dst;

    dma_queue * dma_q = th->dma_q;

    const uint32_t d_conv     = kparams->d_conv;
    const uint32_t d_inner    = kparams->d_inner;
    const uint32_t n_s        = kparams->n_s;
    const bool     apply_silu = kparams->silu != 0;

    const uint32_t dr  = scctx->nrows_per_hvx;
    const uint32_t ir0 = scctx->row_start + dr * ith;
    const uint32_t ir1 = MIN(ir0 + dr, scctx->row_start + scctx->nrows);

    if (ir0 >= ir1) {
        return;
    }

    const uint32_t d_inner_per_hvx    = ir1 - ir0;
    const uint32_t d_inner_stride     = hex_round_up(d_inner_per_hvx, VLEN_FP32);
    const uint32_t d_inner_tile       = scctx->d_inner_tile;

    const size_t src0_stride_inner_bytes = src0->nb[1];
    const size_t src0_stride_seq_bytes   = src0->nb[2];
    const size_t dst_stride_seq_bytes    = dst->nb[2];

    uint8_t * src1_spad_base = octx->src1_spad.data + ith * octx->src1_spad.size_per_hvx;
    uint8_t * src0_spad_base = octx->src0_spad.data + ith * octx->src0_spad.size_per_hvx;
    uint8_t * dst_spad_base  = octx->dst_spad.data  + ith * octx->dst_spad.size_per_hvx;

    const size_t weight_bytes    = (size_t) d_inner_per_hvx * d_conv * sizeof(float);
    const size_t weight_raw_size = hex_round_up(weight_bytes, 128);

    float * src1_raw = (float *) src1_spad_base;
    float * src1_T   = (float *) (src1_spad_base + weight_raw_size);

    const size_t src0_tile_raw_bytes = hex_round_up(d_inner_tile * d_conv * sizeof(float), 128);
    const size_t dst_tile_bytes      = hex_round_up(d_inner_tile * sizeof(float), 128);

    float * src0_tile_raw[2] = { (float *) src0_spad_base, (float *) (src0_spad_base + src0_tile_raw_bytes) };
    float * src0_T           = (float *) (src0_spad_base + 2 * src0_tile_raw_bytes);

    float * dst_tile[2] = { (float *) dst_spad_base, (float *) (dst_spad_base + dst_tile_bytes) };

    struct htp_thread_trace * tr = th->trace;

    // raw_dot keeps both operands in the DMA layout, so src1 needs no prep pass
    const bool raw_dot = (d_conv == 4) && (d_inner_per_hvx % VLEN_FP32 == 0);

    const uint32_t n_tiles   = fastdiv(d_inner_per_hvx + d_inner_tile - 1, &kparams->div_d_inner_tile);
    const uint32_t n_chunks  = n_s * n_tiles;
    const size_t   row_bytes = d_conv * sizeof(float);

    uint32_t s_fetch        = 0;
    uint32_t tile_off_fetch = 0;

    #define SSM_CONV_DECODE_PUSH_FETCH(c)                                                         \
        do {                                                                                      \
            const uint32_t   cur_tile_n = MIN(d_inner_tile, d_inner_per_hvx - tile_off_fetch);    \
            const dma_addr_t fetch_ddr  = src0->data + s_fetch * src0_stride_seq_bytes +          \
                                          (ir0 + tile_off_fetch) * src0_stride_inner_bytes;       \
            dma_queue_push(dma_q,                                                                 \
                           dma_make_data((uint8_t *) src0_tile_raw[(c) & 1], fetch_ddr),          \
                           row_bytes, src0_stride_inner_bytes, row_bytes, cur_tile_n);            \
            tile_off_fetch += d_inner_tile;                                                       \
            if (tile_off_fetch >= d_inner_per_hvx) {                                              \
                tile_off_fetch = 0;                                                               \
                s_fetch++;                                                                        \
            }                                                                                     \
        } while (0)

    // Queue weights and initial input tiles together so DDR reads overlap
    const dma_addr_t src1_ddr = src1->data + ir0 * d_conv * sizeof(float);
    dma_queue_push(dma_q, dma_make_data((uint8_t *) src1_raw, src1_ddr), weight_bytes, weight_bytes, weight_bytes, 1);

    SSM_CONV_DECODE_PUSH_FETCH(0);
    if (n_chunks > 1) {
        SSM_CONV_DECODE_PUSH_FETCH(1);
    }

    dma_queue_pop(dma_q);  // weights

    if (!raw_dot) {
        // Unpack/transpose src1_raw into src1_T {d_conv, d_inner_stride}
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_W_PREP, (uint16_t) ir0);
        hvx_ssm_conv_unpack_to_T(src1_raw, src1_T, d_inner_per_hvx, d_inner_stride, d_conv);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_W_PREP, (uint16_t) ir0);
    }

    uint32_t i3       = 0;
    uint32_t tile_off = 0;

    for (uint32_t c = 0; c < n_chunks; ++c) {
        const uint32_t tile_n = MIN(d_inner_tile, d_inner_per_hvx - tile_off);

        if (c >= 2) {
            dma_queue_pop(dma_q);  // writeback of chunk c-2, frees dst_tile[c & 1]
        }
        dma_queue_pop(dma_q);      // fetch chunk c

        float * restrict out = dst_tile[c & 1];

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) i3);
        if (raw_dot) {
            const float * xp = src0_tile_raw[c & 1];
            const float * wp = src1_raw + tile_off * 4;
            hvx_ssm_conv_decode_4(xp, wp, out, tile_n);
        } else {
            const uint32_t tile_stride = hex_round_up(tile_n, VLEN_FP32);
            hvx_ssm_conv_unpack_to_T(src0_tile_raw[c & 1], src0_T, tile_n, tile_stride, d_conv);

            for (uint32_t cb = 0; cb < tile_n; cb += VLEN_FP32) {
                HVX_Vector acc = hvx_vec_splat_f32(0.0f);
                for (uint32_t j = 0; j < d_conv; ++j) {
                    HVX_Vector x = *(const HVX_Vector *)(src0_T + j * tile_stride + cb);
                    HVX_Vector w = *(const HVX_Vector *)(src1_T + j * d_inner_stride + tile_off + cb);
                    acc          = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(x, w));
                }
                *(HVX_Vector *)(out + cb) = Q6_Vsf_equals_Vqf32(acc);
            }
        }
        if (apply_silu) {
            hvx_ssm_conv_silu_vtcm(out, hex_round_up(tile_n, VLEN_FP32) / VLEN_FP32);
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) i3);

        const dma_addr_t dst_ddr        = dst->data + i3 * dst_stride_seq_bytes + (ir0 + tile_off) * sizeof(float);
        const size_t     tile_out_bytes = (size_t) tile_n * sizeof(float);
        dma_queue_push(dma_q, dma_make_data(dst_ddr, (uint8_t *) out),
                       tile_out_bytes, tile_out_bytes, tile_out_bytes, 1);

        if (c + 2 < n_chunks) {
            SSM_CONV_DECODE_PUSH_FETCH(c + 2);
        }

        tile_off += d_inner_tile;
        if (tile_off >= d_inner_per_hvx) {
            tile_off = 0;
            i3++;
        }
    }

    for (uint32_t k = MIN(n_chunks, 2); k > 0; --k) {
        dma_queue_pop(dma_q);  // drain the last writebacks
    }

    #undef SSM_CONV_DECODE_PUSH_FETCH

    FARF(HIGH, "ssm-conv-f32-decode %d/%d: %ux%ux%ux%u (%u:%u) * %ux%ux%ux%u -> %ux%ux%ux%u\n",
         ith, nth, src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3], ir0, ir1,
         src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3], dst->ne[0], dst->ne[1],
         dst->ne[2], dst->ne[3]);
}

// Multi-token prefill worker (n_t > 1)
static void ssm_conv_thread_f32_prefill(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct htp_ssm_conv_context *             scctx   = (struct htp_ssm_conv_context *) data;
    struct htp_ops_context *                  octx    = scctx->octx;
    const struct htp_ssm_conv_kernel_params * kparams = scctx->kparams;

    const struct htp_tensor * restrict src0 = octx->src[0];
    const struct htp_tensor * restrict src1 = octx->src[1];
    const struct htp_tensor * restrict dst  = octx->dst;

    dma_queue * dma_q = th->dma_q;

    const uint32_t d_conv     = kparams->d_conv;
    const uint32_t d_inner    = kparams->d_inner;
    const uint32_t n_t        = kparams->n_t;
    const uint32_t n_s        = kparams->n_s;
    const uint32_t ncs        = src0->ne[0];
    const bool     apply_silu = kparams->silu != 0;

    const uint32_t dr  = scctx->nrows_per_hvx;
    const uint32_t ir0 = scctx->row_start + dr * ith;
    const uint32_t ir1 = MIN(ir0 + dr, scctx->row_start + scctx->nrows);

    if (ir0 >= ir1) {
        return;
    }

    const uint32_t d_inner_per_hvx    = ir1 - ir0;
    const uint32_t d_inner_stride     = hex_round_up(d_inner_per_hvx, VLEN_FP32);
    const uint32_t d_inner_tile       = scctx->d_inner_tile;

    const size_t src0_stride_inner_bytes = src0->nb[1];
    const size_t src0_stride_seq_bytes   = src0->nb[2];
    const size_t dst_stride_token_bytes  = dst->nb[1];
    const size_t dst_stride_seq_bytes    = dst->nb[2];

    uint8_t * src1_spad_base = octx->src1_spad.data + ith * octx->src1_spad.size_per_hvx;
    uint8_t * src0_spad_base = octx->src0_spad.data + ith * octx->src0_spad.size_per_hvx;
    uint8_t * dst_spad_base  = octx->dst_spad.data  + ith * octx->dst_spad.size_per_hvx;

    const size_t weight_bytes    = (size_t) d_inner_per_hvx * d_conv * sizeof(float);
    const size_t weight_raw_size = hex_round_up(weight_bytes, 128);

    float * src1_raw = (float *) src1_spad_base;
    float * src1_T   = (float *) (src1_spad_base + weight_raw_size);

    // src0 spad holds two raw tiles (fetch of tile n+1 overlaps compute of tile n) plus
    // the transposed block. dst spad holds two tiles so a writeback can stay in flight.
    const size_t raw_stride_bytes    = ncs * sizeof(float) + sizeof(float);
    const size_t src0_tile_raw_bytes = hex_round_up(d_inner_tile * raw_stride_bytes, 128);
    const size_t dst_tile_bytes      = hex_round_up(d_inner_tile * n_t * sizeof(float), 128);

    float * src0_tile_raw[2] = { (float *) src0_spad_base, (float *) (src0_spad_base + src0_tile_raw_bytes) };
    float * src0_T           = (float *) (src0_spad_base + 2 * src0_tile_raw_bytes);

    float * dst_tile[2] = { (float *) dst_spad_base, (float *) (dst_spad_base + dst_tile_bytes) };

    struct htp_thread_trace * tr = th->trace;

    const uint32_t n_tiles   = fastdiv(d_inner_per_hvx + d_inner_tile - 1, &kparams->div_d_inner_tile);
    const uint32_t n_chunks  = n_s * n_tiles;
    const size_t   row_bytes = ncs * sizeof(float);

    uint32_t s_fetch        = 0;
    uint32_t tile_off_fetch = 0;

    // Chunk c fetches into src0_tile_raw[c & 1] and writes back from dst_tile[c & 1].
    // Two fetches run ahead, so the queue order is F0 F1 W0 F2 W1 ... and pops follow it.
    #define SSM_CONV_PUSH_FETCH(c)                                                                \
        do {                                                                                      \
            const uint32_t   cur_tile_n = MIN(d_inner_tile, d_inner_per_hvx - tile_off_fetch);    \
            const dma_addr_t fetch_ddr  = src0->data + s_fetch * src0_stride_seq_bytes +          \
                                          (ir0 + tile_off_fetch) * src0_stride_inner_bytes;       \
            dma_queue_push(dma_q,                                                                 \
                           dma_make_data((uint8_t *) src0_tile_raw[(c) & 1], fetch_ddr),          \
                           raw_stride_bytes, src0_stride_inner_bytes, row_bytes, cur_tile_n);     \
            tile_off_fetch += d_inner_tile;                                                       \
            if (tile_off_fetch >= d_inner_per_hvx) {                                              \
                tile_off_fetch = 0;                                                               \
                s_fetch++;                                                                        \
            }                                                                                     \
        } while (0)

    // Queue weights and initial input tiles together so DDR reads overlap
    const dma_addr_t src1_ddr = src1->data + ir0 * d_conv * sizeof(float);
    dma_queue_push(dma_q, dma_make_data((uint8_t *) src1_raw, src1_ddr), weight_bytes, weight_bytes, weight_bytes, 1);

    SSM_CONV_PUSH_FETCH(0);
    if (n_chunks > 1) {
        SSM_CONV_PUSH_FETCH(1);
    }

    dma_queue_pop(dma_q);  // weights

    // Unpack/transpose src1_raw into src1_T {d_conv, d_inner_stride}
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_W_PREP, (uint16_t) ir0);
    hvx_ssm_conv_unpack_to_T(src1_raw, src1_T, d_inner_per_hvx, d_inner_stride, d_conv);
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_W_PREP, (uint16_t) ir0);

    const uint32_t C_TILE = VLEN_FP32;

    // gather offsets: lane r reads channel r of the raw tile block
    const HVX_Vector vv = hvx_vec_gather_offsets_w(raw_stride_bytes);

    uint32_t i3       = 0;
    uint32_t tile_off = 0;

    for (uint32_t c = 0; c < n_chunks; ++c) {
        const uint32_t tile_n = MIN(d_inner_tile, d_inner_per_hvx - tile_off);

        const float * restrict raw = src0_tile_raw[c & 1];
        float * restrict       out = dst_tile[c & 1];

        if (c >= 2) {
            dma_queue_pop(dma_q);  // writeback of chunk c-2, frees dst_tile[c & 1]
        }
        dma_queue_pop(dma_q);      // fetch chunk c

        // Channel block outer, token inner: the taps and the sliding window stay in
        // registers, so a new output row costs one src0_T load.
        const uint32_t dst_tile_stride = hex_round_up(tile_n, C_TILE);

        for (uint32_t cb = 0; cb < tile_n; cb += C_TILE) {
            const uint32_t cb_n = MIN(C_TILE, tile_n - cb);

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_PREP, (uint16_t) tile_off);
            const float * raw_ch = (const float *) ((const uint8_t *) raw + (size_t) cb * raw_stride_bytes);
            hvx_ssm_conv_transpose_block(raw_ch, src0_T, raw_stride_bytes, ncs, cb_n, vv);
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_PREP, (uint16_t) tile_off);

            const float * restrict wp = src1_T + tile_off + cb;
            float * restrict       op = out + cb;

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) tile_off);
            if (scctx->tree_verify) {
                hvx_ssm_conv_prefill_tree(src0_T, wp, op, d_conv, d_inner_stride, dst_tile_stride, n_t, scctx->tap_row);
            } else if (d_conv == 4) {
                const HVX_Vector w0 = *(const HVX_Vector *) (wp);
                const HVX_Vector w1 = *(const HVX_Vector *) (wp + d_inner_stride);
                const HVX_Vector w2 = *(const HVX_Vector *) (wp + 2 * d_inner_stride);
                const HVX_Vector w3 = *(const HVX_Vector *) (wp + 3 * d_inner_stride);

                HVX_Vector x0 = *(const HVX_Vector *) (src0_T);
                HVX_Vector x1 = *(const HVX_Vector *) (src0_T + C_TILE);
                HVX_Vector x2 = *(const HVX_Vector *) (src0_T + 2 * C_TILE);

                for (uint32_t t = 0; t < n_t; ++t) {
                    const HVX_Vector x3 = *(const HVX_Vector *) (src0_T + (t + 3) * C_TILE);

                    HVX_Vector a = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x0, w0),
                                                            Q6_Vqf32_vmpy_VsfVsf(x1, w1));
                    HVX_Vector b = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x2, w2),
                                                            Q6_Vqf32_vmpy_VsfVsf(x3, w3));

                    *(HVX_Vector *) (op + t * dst_tile_stride) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(a, b));

                    x0 = x1;
                    x1 = x2;
                    x2 = x3;
                }
            } else {
                for (uint32_t t = 0; t < n_t; ++t) {
                    HVX_Vector acc = hvx_vec_splat_f32(0.0f);
                    for (uint32_t j = 0; j < d_conv; ++j) {
                        HVX_Vector x = *(const HVX_Vector *) (src0_T + (t + j) * C_TILE);
                        HVX_Vector w = *(const HVX_Vector *) (wp + j * d_inner_stride);
                        acc          = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(x, w));
                    }
                    *(HVX_Vector *) (op + t * dst_tile_stride) = Q6_Vsf_equals_Vqf32(acc);
                }
            }
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) tile_off);
        }

        if (apply_silu) {
            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) tile_off);
            hvx_ssm_conv_silu_vtcm(out, n_t * (dst_tile_stride / C_TILE));
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) tile_off);
        }

        // Writeback dst_tile VTCM -> DDR via 2D DMA
        dma_queue_push(dma_q, dma_make_data(dst->data + i3 * dst_stride_seq_bytes + (ir0 + tile_off) * sizeof(float), (uint8_t *) out),
                       dst_stride_token_bytes, dst_tile_stride * sizeof(float), tile_n * sizeof(float), n_t);

        if (c + 2 < n_chunks) {
            SSM_CONV_PUSH_FETCH(c + 2);
        }

        tile_off += d_inner_tile;
        if (tile_off >= d_inner_per_hvx) {
            tile_off = 0;
            i3++;
        }
    }

    for (uint32_t k = MIN(n_chunks, 2); k > 0; --k) {
        dma_queue_pop(dma_q);  // drain the last writebacks
    }

    #undef SSM_CONV_PUSH_FETCH

    FARF(HIGH, "ssm-conv-f32-prefill %d/%d: %ux%ux%ux%u (%u:%u) * %ux%ux%ux%u -> %ux%ux%ux%u\n",
         ith, nth, src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3], ir0, ir1,
         src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3], dst->ne[0], dst->ne[1],
         dst->ne[2], dst->ne[3]);
}

struct htp_ssm_conv_direct_ctx {
    struct htp_ops_context * octx;
    const float * w_T;      // [4][C] in VTCM
    const float * st_T;     // [3][C] in VTCM
    const uint8_t * bnd_vtcm; // (n_hvx - 1) * 3 * row_stride saved boundary rows in VTCM
    uint8_t *     th_vtcm;  // n_hvx * (use_4tok ? 20 : 7) * row_stride
    uint32_t      C;
    uint32_t      n_t;
    uint32_t      silu;
    bool          use_4tok;
    size_t        row_stride;
};

// Out-of-line 4-token sliding-window d_conv==4 + fused 4-way SiLU kernel.
// Loads w0..w3 once and x0..x6 once for 4 consecutive output tokens (2.75 VTCM loads/vec
// instead of 8.0), keeping all HVX registers live without stack spills across v73-v85.
static __attribute__((noinline)) void hvx_ssm_conv_direct_conv4_4tok_silu(
        const HVX_Vector * restrict x0, const HVX_Vector * restrict x1,
        const HVX_Vector * restrict x2, const HVX_Vector * restrict x3,
        const HVX_Vector * restrict x4, const HVX_Vector * restrict x5,
        const HVX_Vector * restrict x6,
        const HVX_Vector * restrict w0, const HVX_Vector * restrict w1,
        const HVX_Vector * restrict w2, const HVX_Vector * restrict w3,
        HVX_Vector * restrict ov0, HVX_Vector * restrict ov1,
        HVX_Vector * restrict ov2, HVX_Vector * restrict ov3,
        uint32_t n_vecs) {
    for (uint32_t v = 0; v < n_vecs; ++v) {
        const HVX_Vector vw0 = w0[v], vw1 = w1[v], vw2 = w2[v], vw3 = w3[v];
        const HVX_Vector vx0 = x0[v], vx1 = x1[v], vx2 = x2[v], vx3 = x3[v];
        const HVX_Vector vx4 = x4[v], vx5 = x5[v], vx6 = x6[v];

        const HVX_Vector c0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vx0, vw0), Q6_Vqf32_vmpy_VsfVsf(vx1, vw1)),
            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vx2, vw2), Q6_Vqf32_vmpy_VsfVsf(vx3, vw3))));
        const HVX_Vector c1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vx1, vw0), Q6_Vqf32_vmpy_VsfVsf(vx2, vw1)),
            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vx3, vw2), Q6_Vqf32_vmpy_VsfVsf(vx4, vw3))));
        const HVX_Vector c2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vx2, vw0), Q6_Vqf32_vmpy_VsfVsf(vx3, vw1)),
            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vx4, vw2), Q6_Vqf32_vmpy_VsfVsf(vx5, vw3))));
        const HVX_Vector c3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vx3, vw0), Q6_Vqf32_vmpy_VsfVsf(vx4, vw1)),
            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vx5, vw2), Q6_Vqf32_vmpy_VsfVsf(vx6, vw3))));

        HVX_Vector o0, o1, o2, o3;
        hvx_ssm_conv_silu_f32x4(c0, c1, c2, c3, &o0, &o1, &o2, &o3);
        ov0[v] = o0;
        ov1[v] = o1;
        ov2[v] = o2;
        ov3[v] = o3;
    }
}

static __attribute__((noinline)) void hvx_ssm_conv_direct_conv4_4tok(
        const HVX_Vector * restrict x0, const HVX_Vector * restrict x1,
        const HVX_Vector * restrict x2, const HVX_Vector * restrict x3,
        const HVX_Vector * restrict x4, const HVX_Vector * restrict x5,
        const HVX_Vector * restrict x6,
        const HVX_Vector * restrict w0, const HVX_Vector * restrict w1,
        const HVX_Vector * restrict w2, const HVX_Vector * restrict w3,
        HVX_Vector * restrict ov0, HVX_Vector * restrict ov1,
        HVX_Vector * restrict ov2, HVX_Vector * restrict ov3,
        uint32_t n_vecs) {
    for (uint32_t v = 0; v < n_vecs; ++v) {
        const HVX_Vector vw0 = w0[v], vw1 = w1[v], vw2 = w2[v], vw3 = w3[v];
        const HVX_Vector vx0 = x0[v], vx1 = x1[v], vx2 = x2[v], vx3 = x3[v];
        const HVX_Vector vx4 = x4[v], vx5 = x5[v], vx6 = x6[v];

        ov0[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vx0, vw0), Q6_Vqf32_vmpy_VsfVsf(vx1, vw1)),
            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vx2, vw2), Q6_Vqf32_vmpy_VsfVsf(vx3, vw3))));
        ov1[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vx1, vw0), Q6_Vqf32_vmpy_VsfVsf(vx2, vw1)),
            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vx3, vw2), Q6_Vqf32_vmpy_VsfVsf(vx4, vw3))));
        ov2[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vx2, vw0), Q6_Vqf32_vmpy_VsfVsf(vx3, vw1)),
            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vx4, vw2), Q6_Vqf32_vmpy_VsfVsf(vx5, vw3))));
        ov3[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vx3, vw0), Q6_Vqf32_vmpy_VsfVsf(vx4, vw1)),
            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vx5, vw2), Q6_Vqf32_vmpy_VsfVsf(vx6, vw3))));
    }
}

static __attribute__((noinline)) void hvx_ssm_conv_direct_conv4_1tok(
        const HVX_Vector * restrict x0, const HVX_Vector * restrict x1,
        const HVX_Vector * restrict x2, const HVX_Vector * restrict x3,
        const HVX_Vector * restrict w0, const HVX_Vector * restrict w1,
        const HVX_Vector * restrict w2, const HVX_Vector * restrict w3,
        HVX_Vector * restrict ov, uint32_t n_vecs) {
    #pragma unroll(2)
    for (uint32_t v = 0; v < n_vecs; ++v) {
        HVX_Vector a = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x0[v], w0[v]),
                                                Q6_Vqf32_vmpy_VsfVsf(x1[v], w1[v]));
        HVX_Vector b = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x2[v], w2[v]),
                                                Q6_Vqf32_vmpy_VsfVsf(x3[v], w3[v]));
        ov[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(a, b));
    }
}

static inline void ssm_conv_direct_tok_range(uint32_t n_t, uint32_t nth, uint32_t ith, uint32_t * t0, uint32_t * t1) {
    const uint32_t base = n_t / nth;
    const uint32_t rem  = n_t - base * nth;
    const uint32_t cnt  = base + (ith < rem ? 1u : 0u);
    *t0 = base * ith + (ith < rem ? ith : rem);
    *t1 = *t0 + cnt;
}

static void ssm_conv_thread_f32_direct(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const struct htp_ssm_conv_direct_ctx * dctx = (const struct htp_ssm_conv_direct_ctx *) data;
    const struct htp_tensor * src0 = dctx->octx->src[0]; // x_trans: nb[0] = token stride, nb[1] = 4
    const struct htp_tensor * dst  = dctx->octx->dst;    // [C, T]

    const uint32_t C    = dctx->C;
    const uint32_t n_t  = dctx->n_t;
    const bool     silu = dctx->silu != 0;
    const uint32_t n_vecs = C / VLEN_FP32;
    const size_t   row_bytes  = (size_t) C * sizeof(float);
    const size_t   row_stride = dctx->row_stride;
    const size_t   x_tok_stride   = src0->nb[0];
    const size_t   dst_tok_stride = dst->nb[1];

    uint32_t t0 = 0, t1 = 0;
    ssm_conv_direct_tok_range(n_t, nth, ith, &t0, &t1);
    if (t0 >= t1) {
        return;
    }
    const uint32_t nt = t1 - t0;

    dma_queue * dma_q = th->dma_q;
    struct htp_thread_trace * tr = th->trace;

    const HVX_Vector * restrict w0 = (const HVX_Vector *) (dctx->w_T + 0 * (size_t) C);
    const HVX_Vector * restrict w1 = (const HVX_Vector *) (dctx->w_T + 1 * (size_t) C);
    const HVX_Vector * restrict w2 = (const HVX_Vector *) (dctx->w_T + 2 * (size_t) C);
    const HVX_Vector * restrict w3 = (const HVX_Vector *) (dctx->w_T + 3 * (size_t) C);

    if (dctx->use_4tok) {
        // 3-bank 4-token ring (12 input rows = 3 contiguous 4-row banks + 8 output rows = 2 contiguous 4-row banks):
        // Bank 0 holds primed history in slots [1..3]; blocks advance cur_bank = 1 -> 2 -> 0 -> 1 ...
        // so prev_bank[1..3] are always the 3 history rows, cur_bank[0..3] are the 4 current rows,
        // and prev_bank[0..3] becomes dead immediately after compute to receive prefetch block k+2.
        uint8_t * base = dctx->th_vtcm + (size_t) ith * 20u * row_stride;
        uint8_t * r_bank[3] = {
            base + 0u * 4u * row_stride,
            base + 1u * 4u * row_stride,
            base + 2u * 4u * row_stride,
        };
        uint8_t * o_bank[2] = {
            base + 12u * row_stride,
            base + 16u * row_stride,
        };

        // Prime 3 history rows [t0 - 3, t0 - 2, t0 - 1] into r_bank[0][1..3]
        for (uint32_t h = 0; h < 3u; ++h) {
            const HVX_Vector * src_v = (t0 + h < 3u)
                ? (const HVX_Vector *) (dctx->st_T + (size_t) (t0 + h) * C)
                : (const HVX_Vector *) (dctx->bnd_vtcm + (size_t) ((ith - 1u) * 3u + h) * row_stride);
            HVX_Vector * dst_v = (HVX_Vector *) (r_bank[0] + (size_t) (h + 1u) * row_stride);
            for (uint32_t v = 0; v < n_vecs; ++v) {
                dst_v[v] = src_v[v];
            }
        }

        const uint32_t n_blocks = (nt + 3u) / 4u;
        const uint32_t b0_n     = MIN(4u, nt);
        dma_queue_push(dma_q, dma_make_data(dst->data, o_bank[0]), dst_tok_stride, row_stride, row_bytes, 0);
        dma_queue_push(dma_q, dma_make_data(r_bank[1], src0->data + (size_t) t0 * x_tok_stride),
                       row_stride, x_tok_stride, row_bytes, b0_n);
        if (n_blocks >= 2u) {
            const uint32_t b1_n = MIN(4u, nt - 4u);
            dma_queue_push(dma_q, dma_make_data(dst->data, o_bank[1]), dst_tok_stride, row_stride, row_bytes, 0);
            dma_queue_push(dma_q, dma_make_data(r_bank[2], src0->data + (size_t) (t0 + 4u) * x_tok_stride),
                           row_stride, x_tok_stride, row_bytes, b1_n);
        }

        uint32_t prev_bank = 0u;
        uint32_t cur_bank  = 1u;
        for (uint32_t k = 0; k < n_blocks; ++k) {
            const uint32_t blk_s = 4u * k;
            const uint32_t t     = t0 + blk_s;
            const uint32_t blk_n = MIN(4u, nt - blk_s);
            const uint32_t ob    = k & 1u;

            dma_queue_pop(dma_q); // prev writeback of o_bank[ob]
            dma_queue_pop(dma_q); // input read into r_bank[cur_bank]

            const uint8_t * pb = r_bank[prev_bank];
            const uint8_t * cb = r_bank[cur_bank];
            uint8_t *       oo = o_bank[ob];

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) t);
            if (blk_n == 4u) {
                const HVX_Vector * x0 = (const HVX_Vector *) (pb + 1u * row_stride);
                const HVX_Vector * x1 = (const HVX_Vector *) (pb + 2u * row_stride);
                const HVX_Vector * x2 = (const HVX_Vector *) (pb + 3u * row_stride);
                const HVX_Vector * x3 = (const HVX_Vector *) (cb + 0u * row_stride);
                const HVX_Vector * x4 = (const HVX_Vector *) (cb + 1u * row_stride);
                const HVX_Vector * x5 = (const HVX_Vector *) (cb + 2u * row_stride);
                const HVX_Vector * x6 = (const HVX_Vector *) (cb + 3u * row_stride);
                HVX_Vector * ov0 = (HVX_Vector *) (oo + 0u * row_stride);
                HVX_Vector * ov1 = (HVX_Vector *) (oo + 1u * row_stride);
                HVX_Vector * ov2 = (HVX_Vector *) (oo + 2u * row_stride);
                HVX_Vector * ov3 = (HVX_Vector *) (oo + 3u * row_stride);
                if (silu) {
                    hvx_ssm_conv_direct_conv4_4tok_silu(x0, x1, x2, x3, x4, x5, x6, w0, w1, w2, w3, ov0, ov1, ov2, ov3, n_vecs);
                } else {
                    hvx_ssm_conv_direct_conv4_4tok(x0, x1, x2, x3, x4, x5, x6, w0, w1, w2, w3, ov0, ov1, ov2, ov3, n_vecs);
                }
            } else {
                const HVX_Vector * win[6] = {
                    (const HVX_Vector *) (pb + 1u * row_stride),
                    (const HVX_Vector *) (pb + 2u * row_stride),
                    (const HVX_Vector *) (pb + 3u * row_stride),
                    (const HVX_Vector *) (cb + 0u * row_stride),
                    (const HVX_Vector *) (cb + 1u * row_stride),
                    (const HVX_Vector *) (cb + 2u * row_stride),
                };
                for (uint32_t j = 0; j < blk_n; ++j) {
                    HVX_Vector * ov = (HVX_Vector *) (oo + (size_t) j * row_stride);
                    hvx_ssm_conv_direct_conv4_1tok(win[j + 0u], win[j + 1u], win[j + 2u], win[j + 3u],
                                                   w0, w1, w2, w3, ov, n_vecs);
                    if (silu) {
                        hvx_ssm_conv_silu_vtcm((float *) ov, n_vecs);
                    }
                }
            }
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) t);

            dma_queue_push(dma_q, dma_make_data(dst->data + (size_t) t * dst_tok_stride, oo),
                           dst_tok_stride, row_stride, row_bytes, blk_n);

            if (k + 2u < n_blocks) {
                const uint32_t next_s = 4u * (k + 2u);
                const uint32_t next_n = MIN(4u, nt - next_s);
                dma_queue_push(dma_q, dma_make_data(r_bank[prev_bank], src0->data + (size_t) (t0 + next_s) * x_tok_stride),
                               row_stride, x_tok_stride, row_bytes, next_n);
            }

            prev_bank = cur_bank;
            cur_bank  = (cur_bank == 2u) ? 0u : (cur_bank + 1u);
        }

        dma_queue_flush(dma_q);
        return;
    }

    // 1-token fallback path when VTCM cannot fit the 20-row/thread 4-token ring (or n_t < 4)
    uint8_t * base = dctx->th_vtcm + (size_t) ith * 7u * row_stride;
    float * r_buf[5] = {
        (float *) (base + 0 * row_stride),
        (float *) (base + 1 * row_stride),
        (float *) (base + 2 * row_stride),
        (float *) (base + 3 * row_stride),
        (float *) (base + 4 * row_stride),
    };
    float * o_buf[2] = {
        (float *) (base + 5 * row_stride),
        (float *) (base + 6 * row_stride),
    };

    // Prime the 3 history rows [t0 - 3, t0 - 2, t0 - 1] from VTCM (state or saved boundary rows)
    for (uint32_t h = 0; h < 3; ++h) {
        const HVX_Vector * src_v = (t0 + h < 3u)
            ? (const HVX_Vector *) (dctx->st_T + (size_t) (t0 + h) * C)
            : (const HVX_Vector *) (dctx->bnd_vtcm + (size_t) ((ith - 1u) * 3u + h) * row_stride);
        HVX_Vector * dst_v = (HVX_Vector *) r_buf[h];
        for (uint32_t v = 0; v < n_vecs; ++v) {
            dst_v[v] = src_v[v];
        }
    }

    // Prologue: push dummy writebacks + first 2 input token reads
    if (nt >= 1u) {
        dma_queue_push(dma_q, dma_make_data(dst->data, o_buf[0]), row_bytes, row_stride, row_bytes, 0);
        dma_queue_push(dma_q, dma_make_data(r_buf[3], src0->data + (size_t) t0 * x_tok_stride),
                       row_stride, row_bytes, row_bytes, 1);
    }
    if (nt >= 2u) {
        dma_queue_push(dma_q, dma_make_data(dst->data, o_buf[1]), row_bytes, row_stride, row_bytes, 0);
        dma_queue_push(dma_q, dma_make_data(r_buf[4], src0->data + (size_t) (t0 + 1u) * x_tok_stride),
                       row_stride, row_bytes, row_bytes, 1);
    }

    uint32_t s0 = 0, s1 = 1, s2 = 2, s3 = 3;
    for (uint32_t s = 0; s < nt; ++s) {
        const uint32_t t = t0 + s;
        const uint32_t ob = s & 1u;

        dma_queue_pop(dma_q); // prev writeback of o_buf[ob]
        dma_queue_pop(dma_q); // input read into r_buf[s3]

        const HVX_Vector * x0 = (const HVX_Vector *) r_buf[s0];
        const HVX_Vector * x1 = (const HVX_Vector *) r_buf[s1];
        const HVX_Vector * x2 = (const HVX_Vector *) r_buf[s2];
        const HVX_Vector * x3 = (const HVX_Vector *) r_buf[s3];
        HVX_Vector *       ov = (HVX_Vector *) o_buf[ob];

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) t);
        hvx_ssm_conv_direct_conv4_1tok(x0, x1, x2, x3, w0, w1, w2, w3, ov, n_vecs);
        if (silu) {
            hvx_ssm_conv_silu_vtcm((float *) ov, n_vecs);
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) t);

        dma_queue_push(dma_q, dma_make_data(dst->data + (size_t) t * dst_tok_stride, o_buf[ob]),
                       row_bytes, row_stride, row_bytes, 1);

        if (s + 2u < nt) {
            // r_buf[s0] is now dead and becomes the prefetch target for s + 2
            dma_queue_push(dma_q, dma_make_data(r_buf[s0], src0->data + (size_t) (t + 2u) * x_tok_stride),
                           row_stride, row_bytes, row_bytes, 1);
        }

        s0 = s1;
        s1 = s2;
        s2 = s3;
        s3 = (s3 == 4u) ? 0u : (s3 + 1u);
    }

    dma_queue_flush(dma_q);
}

// Pack [3, C] (in VTCM, stride = row_stride_floats) into contiguous [C, 3] (in VTCM) via pure HVX vrdelta.
static inline void hvx_ssm_conv_pack_from_T_3(const float * restrict src_T, float * restrict dst_raw, uint32_t C, size_t row_stride_floats) {
    const HVX_Vector * r0 = (const HVX_Vector *) (src_T + 0 * row_stride_floats);
    const HVX_Vector * r1 = (const HVX_Vector *) (src_T + 1 * row_stride_floats);
    const HVX_Vector * r2 = (const HVX_Vector *) (src_T + 2 * row_stride_floats);
    hvx_ssm_conv_pack_from_T_3_ptrs(r0, r1, r2, (HVX_Vector *) dst_raw, C / VLEN_FP32);
}

static int op_ssm_conv_f32_direct(struct htp_ops_context * octx, const struct htp_ssm_conv_kernel_params * kparams) {
    if ((kparams->flags & HTP_SSM_CONV_FLAG_TREE_VERIFY) != 0u) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    const struct htp_tensor * src0 = octx->src[0]; // x_trans: nb[0] = token stride, nb[1] = 4
    const struct htp_tensor * src1 = octx->src[1]; // conv_kernel [4, C]
    const struct htp_tensor * src2 = octx->src[2]; // state [3, C]

    if (!htp_ops_context_set_n_hvx(octx, kparams->n_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const uint32_t C     = kparams->d_inner;
    const uint32_t n_t   = kparams->n_t;
    const uint32_t n_hvx = octx->n_hvx;

    const size_t w_raw_b    = hex_round_up((size_t) C * 4 * sizeof(float), 128) + 128;
    const size_t w_T_b      = hex_round_up((size_t) 4 * C * sizeof(float), 128);
    const size_t st_raw_b   = hex_round_up((size_t) 3 * C * sizeof(float), 128) + 128;
    const size_t st_T_b     = hex_round_up((size_t) 3 * C * sizeof(float), 128);
    const size_t row_stride = hex_round_up((size_t) C * sizeof(float), 128);
    const size_t bnd_b      = (n_hvx > 1) ? (size_t) (n_hvx - 1) * 3u * row_stride : 0;
    const size_t base_vtcm  = w_raw_b + w_T_b + st_raw_b + st_T_b + bnd_b;
    const size_t vtcm_4tok  = base_vtcm + (size_t) n_hvx * 20u * row_stride;
    const size_t vtcm_1tok  = base_vtcm + (size_t) n_hvx * 7u * row_stride;
    const bool   use_4tok   = (vtcm_4tok <= octx->ctx->vtcm_size) && (n_t >= 4u);

    if (!use_4tok && vtcm_1tok > octx->ctx->vtcm_size) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    uint8_t * base    = (uint8_t *) octx->ctx->vtcm_base;
    float * w_raw     = (float *) base;
    float * w_T       = (float *) (base + w_raw_b);
    float * st_raw    = (float *) (base + w_raw_b + w_T_b);
    float * st_T      = (float *) (base + w_raw_b + w_T_b + st_raw_b);
    uint8_t * bnd_vtcm = base + w_raw_b + w_T_b + st_raw_b + st_T_b;
    uint8_t * th_vtcm  = bnd_vtcm + bnd_b;

    dma_queue * dma0 = octx->ctx->dma[0];
    const size_t w_bytes  = (size_t) C * 4 * sizeof(float);
    const size_t st_bytes = (size_t) C * 3 * sizeof(float);
    const size_t row_bytes = (size_t) C * sizeof(float);
    const size_t x_tok_stride = src0->nb[0];
    dma_queue_push(dma0, dma_make_data((uint8_t *) w_raw,  src1->data), w_bytes,  w_bytes,  w_bytes,  1);
    dma_queue_push(dma0, dma_make_data((uint8_t *) st_raw, src2->data), st_bytes, st_bytes, st_bytes, 1);

    // Pre-fetch cross-thread boundary rows into VTCM before any thread starts writing dst (safe for in-place dst==src0)
    for (uint32_t ith = 1; ith < n_hvx; ++ith) {
        uint32_t t0 = 0, t1 = 0;
        ssm_conv_direct_tok_range(n_t, n_hvx, ith, &t0, &t1);
        if (t0 >= t1) {
            break;
        }
        if (t0 >= 3u) {
            uint8_t * bdst = bnd_vtcm + (size_t) ((ith - 1u) * 3u) * row_stride;
            dma_queue_push(dma0, dma_make_data(bdst, src0->data + (size_t) (t0 - 3u) * x_tok_stride),
                           row_stride, x_tok_stride, row_bytes, 3u);
        } else {
            for (uint32_t h = 0; h < 3u; ++h) {
                if (t0 + h >= 3u) {
                    const uint32_t hist_t = t0 + h - 3u;
                    uint8_t * bdst = bnd_vtcm + (size_t) ((ith - 1u) * 3u + h) * row_stride;
                    dma_queue_push(dma0, dma_make_data(bdst, src0->data + (size_t) hist_t * x_tok_stride),
                                   row_stride, row_bytes, row_bytes, 1);
                }
            }
        }
    }

    // Pop w_raw first and overlap unpack with st_raw + boundary DMAs; then pop st_raw and overlap fast gather unpack
    const bool emit_tail_state = (octx->dsts[1] != NULL && n_t >= 3u);
    dma_queue_pop(dma0);
    hvx_ssm_conv_unpack_to_T_4(w_raw, w_T, C, C);
    if (emit_tail_state) {
        // w_raw (4*C*4 B) is now free; stage the last 3 tokens of x before HVX workers can overwrite dst==src0
        dma_queue_push(dma0, dma_make_data((uint8_t *) w_raw, src0->data + (size_t) (n_t - 3u) * x_tok_stride),
                       row_stride, x_tok_stride, row_bytes, 3u);
    }
    dma_queue_pop(dma0);
    hvx_ssm_conv_unpack_to_T_3(st_raw, st_T, C, C);
    dma_queue_flush(dma0);
    if (emit_tail_state) {
        // st_raw (3*C*4 B) is now free; scatter [3, C] -> [C, 3] and write back tail conv state to dsts[1]
        hvx_ssm_conv_pack_from_T_3(w_raw, st_raw, C, row_stride / sizeof(float));
        dma_queue_push(dma0, dma_make_data(octx->dsts[1]->data, (uint8_t *) st_raw), st_bytes, st_bytes, st_bytes, 1);
        dma_queue_flush(dma0);
    }

    struct htp_ssm_conv_direct_ctx dctx = {
        .octx       = octx,
        .w_T        = w_T,
        .st_T       = st_T,
        .bnd_vtcm   = bnd_vtcm,
        .th_vtcm    = th_vtcm,
        .C          = C,
        .n_t        = n_t,
        .silu       = kparams->silu,
        .use_4tok   = use_4tok,
        .row_stride = row_stride,
    };

    work_queue_run(octx->ctx->hvx_queue, ssm_conv_thread_f32_direct, &dctx, n_hvx);
    return HTP_STATUS_OK;
}

struct htp_ssm_conv_direct_snap_ctx {
    struct htp_ops_context * octx;
    uint8_t * vtcm_base;
    size_t    th_stride;
    size_t    w_raw_b;
    size_t    w_T_b;
    size_t    st_raw_b;
    size_t    seq_row_b;
    size_t    dst_b;
    size_t    snap_b;
    uint32_t  C;
    uint32_t  c_per_hvx;
    uint32_t  n_t;
    uint32_t  silu;
    uint32_t  snap_slots;
    uint32_t  snap_stride;
    bool      tree_verify;
    uint8_t   tap_row[8][4];
    bool      src0_dst_overlap;
    uint32_t  n_active;
    _Atomic uint32_t dma_in_done;
};

// Channel-parallel fused CONCAT + SSM_CONV (+ SiLU) + rollback snapshots for decode (2 <= n_t <= 15, d_conv == 4).
static void ssm_conv_thread_f32_direct_snap(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct htp_ssm_conv_direct_snap_ctx * dctx = (struct htp_ssm_conv_direct_snap_ctx *) data;
    const struct htp_tensor * src0     = dctx->octx->src[0]; // x_trans: [n_t, C], nb[0]=x_tok_stride, nb[1]=4
    const struct htp_tensor * src1     = dctx->octx->src[1]; // conv_kernel: [4, C]
    const struct htp_tensor * src2     = dctx->octx->src[2]; // state: [3, C]
    const struct htp_tensor * dst      = dctx->octx->dst;    // conv_output(_silu): [C, n_t]
    const struct htp_tensor * dst_snap = dctx->octx->dsts[1];

    const uint32_t C     = dctx->C;
    const uint32_t c0    = ith * dctx->c_per_hvx;
    const uint32_t c1    = MIN(c0 + dctx->c_per_hvx, C);
    if (c0 >= c1) {
        return;
    }
    const uint32_t cn     = c1 - c0; // multiple of VLEN_FP32 (32)
    const uint32_t n_vecs = cn / VLEN_FP32;
    const uint32_t n_t    = dctx->n_t;
    const bool     silu   = dctx->silu != 0;

    uint8_t * base    = dctx->vtcm_base + (size_t) ith * dctx->th_stride;
    float *   w_raw   = (float *) base;
    float *   w_T     = (float *) (base + dctx->w_raw_b);
    float *   st_raw  = (float *) (base + dctx->w_raw_b + dctx->w_T_b);
    uint8_t * seq_T   = base + dctx->w_raw_b + dctx->w_T_b + dctx->st_raw_b;
    uint8_t * dst_buf = seq_T + (size_t) (3u + n_t) * dctx->seq_row_b;
    uint8_t * snap_buf[2] = {
        dst_buf + dctx->dst_b,
        dst_buf + dctx->dst_b + dctx->snap_b,
    };

    const size_t seq_row_b  = dctx->seq_row_b;
    const size_t w_bytes    = (size_t) cn * 4u * sizeof(float);
    const size_t st_bytes   = (size_t) cn * 3u * sizeof(float);
    const size_t row_bytes  = (size_t) cn * sizeof(float);

    dma_queue * dma_q = th->dma_q;
    struct htp_thread_trace * tr = th->trace;

    // 1. Queue all 3 input DMAs together so DDR reads pipeline in parallel
    dma_queue_push(dma_q, dma_make_data((uint8_t *) w_raw, src1->data + (size_t) c0 * 4u * sizeof(float)),
                   w_bytes, w_bytes, w_bytes, 1);
    dma_queue_push(dma_q, dma_make_data((uint8_t *) st_raw, src2->data + (size_t) c0 * 3u * sizeof(float)),
                   st_bytes, st_bytes, st_bytes, 1);
    dma_queue_push(dma_q, dma_make_data(seq_T + 3u * seq_row_b, src0->data + (size_t) c0 * sizeof(float)),
                   seq_row_b, src0->nb[0], row_bytes, n_t);

    // 2. Pop kernel weights and unpack [4, cn] -> w_T[4][cn]
    dma_queue_pop(dma_q);
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_W_PREP, (uint16_t) c0);
    hvx_ssm_conv_unpack_to_T_4(w_raw, w_T, cn, cn);
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_W_PREP, (uint16_t) c0);

    // 3. Pop conv state [3, cn] and pure-HVX vdelta unpack into seq_T[0..2]
    dma_queue_pop(dma_q);
    HVX_Vector * seq0 = (HVX_Vector *) (seq_T + 0u * seq_row_b);
    HVX_Vector * seq1 = (HVX_Vector *) (seq_T + 1u * seq_row_b);
    HVX_Vector * seq2 = (HVX_Vector *) (seq_T + 2u * seq_row_b);
    hvx_ssm_conv_unpack_to_T_3_ptrs(st_raw, seq0, seq1, seq2, n_vecs);

    // 4. Pop x rows [n_t, cn] already landed in seq_T[3 .. 3+n_t-1]
    dma_queue_pop(dma_q);
    if (dctx->src0_dst_overlap) {
        // Signal that this thread has finished reading src0 and src2 into VTCM before any thread overwrites overlapping dst/dst_snap.
        atomic_fetch_add_explicit(&dctx->dma_in_done, 1u, memory_order_release);
    }

    // 5. Overlap snapshot-0 writeback DMA with channel-outer sliding-window (or tree) conv,
    //    then interleave SiLU + per-row dst DMA + remaining vrdelta snapshot packs.
    const uint32_t snap_slots  = dctx->snap_slots;
    const size_t   snap_stride = dctx->snap_stride;
    const bool     tree_verify = dctx->tree_verify;

    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) c0);
    if (dctx->src0_dst_overlap) {
        while (atomic_load_explicit(&dctx->dma_in_done, memory_order_acquire) < dctx->n_active) {
            hex_pause();
        }
    }
    if (snap_slots > 0u) {
        const uint32_t r0 = tree_verify ? (uint32_t) dctx->tap_row[0][1] : (n_t + 0u);
        const uint32_t r1 = tree_verify ? (uint32_t) dctx->tap_row[0][2] : (n_t + 1u);
        const uint32_t r2 = tree_verify ? (uint32_t) dctx->tap_row[0][3] : (n_t + 2u);
        hvx_ssm_conv_pack_from_T_3_ptrs(
            (const HVX_Vector *) (seq_T + (size_t) r0 * seq_row_b),
            (const HVX_Vector *) (seq_T + (size_t) r1 * seq_row_b),
            (const HVX_Vector *) (seq_T + (size_t) r2 * seq_row_b),
            (HVX_Vector *) snap_buf[0], n_vecs);
        const dma_addr_t snap0_ddr = dst_snap->data + (size_t) c0 * 3u * sizeof(float);
        dma_queue_push(dma_q, dma_make_data(snap0_ddr, snap_buf[0]), st_bytes, st_bytes, st_bytes, 1);
    }

    if (tree_verify) {
        hvx_ssm_conv_direct_snap_conv4_tree(seq_T, seq_row_b, w_T, cn, dst_buf, n_t, dctx->tap_row);
    } else {
        hvx_ssm_conv_direct_snap_conv4(seq_T, seq_row_b, w_T, cn, dst_buf, n_t);
    }

    if (silu && snap_slots == n_t && snap_slots > 0u) {
        // Interleave SiLU + per-row dst writeback + snapshot pack/writeback so
        // DDR writeback overlaps HVX compute across all n_t rows.
        // Queue invariant: before iteration s >= 2, queue holds [S_{s-2}, D_{s-2}, S_{s-1}, D_{s-1}].
        hvx_ssm_conv_silu_vtcm((float *) dst_buf, n_vecs);
        dma_queue_push(dma_q, dma_make_data(dst->data + (size_t) c0 * sizeof(float), dst_buf),
                       row_bytes, row_bytes, row_bytes, 1);

        for (uint32_t s_slot = 1u; s_slot < snap_slots; ++s_slot) {
            if (s_slot >= 2u) {
                dma_queue_pop(dma_q); // frees snap_buf[s_slot & 1]
                dma_queue_pop(dma_q); // drains D_{s_slot - 2}
            }
            uint8_t * sbuf = snap_buf[s_slot & 1u];
            const uint32_t r0 = tree_verify ? (uint32_t) dctx->tap_row[s_slot][1] : (n_t - s_slot + 0u);
            const uint32_t r1 = tree_verify ? (uint32_t) dctx->tap_row[s_slot][2] : (n_t - s_slot + 1u);
            const uint32_t r2 = tree_verify ? (uint32_t) dctx->tap_row[s_slot][3] : (n_t - s_slot + 2u);
            hvx_ssm_conv_pack_from_T_3_ptrs(
                (const HVX_Vector *) (seq_T + (size_t) r0 * seq_row_b),
                (const HVX_Vector *) (seq_T + (size_t) r1 * seq_row_b),
                (const HVX_Vector *) (seq_T + (size_t) r2 * seq_row_b),
                (HVX_Vector *) sbuf, n_vecs);
            const dma_addr_t snap_ddr = dst_snap->data + (size_t) s_slot * snap_stride + (size_t) c0 * 3u * sizeof(float);
            dma_queue_push(dma_q, dma_make_data(snap_ddr, sbuf), st_bytes, st_bytes, st_bytes, 1);

            uint8_t * drow = dst_buf + (size_t) s_slot * seq_row_b;
            hvx_ssm_conv_silu_vtcm((float *) drow, n_vecs);
            const dma_addr_t dst_ddr = dst->data + (size_t) s_slot * dst->nb[1] + (size_t) c0 * sizeof(float);
            dma_queue_push(dma_q, dma_make_data(dst_ddr, drow), row_bytes, row_bytes, row_bytes, 1);
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) c0);
    } else {
        if (silu) {
            if (n_vecs == seq_row_b / sizeof(HVX_Vector)) {
                hvx_ssm_conv_silu_vtcm((float *) dst_buf, n_t * n_vecs);
            } else {
                for (uint32_t t = 0; t < n_t; ++t) {
                    hvx_ssm_conv_silu_vtcm((float *) (dst_buf + (size_t) t * seq_row_b), n_vecs);
                }
            }
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) c0);

        dma_queue_push(dma_q, dma_make_data(dst->data + (size_t) c0 * sizeof(float), dst_buf),
                       dst->nb[1], seq_row_b, row_bytes, n_t);

        for (uint32_t s_slot = 1u; s_slot < snap_slots; ++s_slot) {
            if (s_slot == 2u) {
                dma_queue_pop(dma_q); // S0 (frees snap_buf[0])
                dma_queue_pop(dma_q); // dst 2D writeback
            } else if (s_slot > 2u) {
                dma_queue_pop(dma_q); // S_{s_slot - 2} (frees snap_buf[s_slot & 1])
            }
            uint8_t * sbuf = snap_buf[s_slot & 1u];
            const uint32_t r0 = tree_verify ? (uint32_t) dctx->tap_row[s_slot][1] : (n_t - s_slot + 0u);
            const uint32_t r1 = tree_verify ? (uint32_t) dctx->tap_row[s_slot][2] : (n_t - s_slot + 1u);
            const uint32_t r2 = tree_verify ? (uint32_t) dctx->tap_row[s_slot][3] : (n_t - s_slot + 2u);
            hvx_ssm_conv_pack_from_T_3_ptrs(
                (const HVX_Vector *) (seq_T + (size_t) r0 * seq_row_b),
                (const HVX_Vector *) (seq_T + (size_t) r1 * seq_row_b),
                (const HVX_Vector *) (seq_T + (size_t) r2 * seq_row_b),
                (HVX_Vector *) sbuf, n_vecs);
            const dma_addr_t snap_ddr = dst_snap->data + (size_t) s_slot * snap_stride + (size_t) c0 * 3u * sizeof(float);
            dma_queue_push(dma_q, dma_make_data(snap_ddr, sbuf), st_bytes, st_bytes, st_bytes, 1);
        }
    }

    dma_queue_flush(dma_q);
}

static int op_ssm_conv_f32_direct_snap(struct htp_ops_context * octx, const struct htp_ssm_conv_kernel_params * kparams) {
    if (octx->ctx->mdev.count > 1u) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (!octx->src[2] || !octx->dsts[1]) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    const bool tree_verify = (kparams->flags & HTP_SSM_CONV_FLAG_TREE_VERIFY) != 0u;
    if (tree_verify) {
        if (!ssm_conv_validate_tree_params(kparams) || kparams->d_conv != 4u || kparams->snap_slots > kparams->n_t) {
            return HTP_STATUS_INVAL_PARAMS;
        }
    }
    if (!htp_ops_context_set_n_hvx(octx, kparams->n_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const uint32_t C         = kparams->d_inner;
    const uint32_t n_t       = kparams->n_t;
    const uint32_t n_hvx     = octx->n_hvx;
    const uint32_t c_per_hvx = hex_round_up((C + n_hvx - 1u) / n_hvx, VLEN_FP32);

    const size_t w_raw_b    = hex_round_up((size_t) c_per_hvx * 4u * sizeof(float), 128) + 128;
    const size_t w_T_b      = hex_round_up((size_t) 4u * c_per_hvx * sizeof(float), 128);
    const size_t st_raw_b   = hex_round_up((size_t) c_per_hvx * 3u * sizeof(float), 128) + 128;
    const size_t seq_row_b  = hex_round_up((size_t) c_per_hvx * sizeof(float), 128);
    const size_t seq_T_b    = (size_t) (3u + n_t) * seq_row_b;
    const size_t dst_b      = (size_t) n_t * seq_row_b;
    const size_t snap_b     = hex_round_up((size_t) c_per_hvx * 3u * sizeof(float), 128);
    const size_t th_stride  = w_raw_b + w_T_b + st_raw_b + seq_T_b + dst_b + 2u * snap_b;
    const size_t total_vtcm = (size_t) n_hvx * th_stride;

    if (total_vtcm > octx->ctx->vtcm_size) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    const struct htp_tensor * src0     = octx->src[0];
    const struct htp_tensor * src2     = octx->src[2];
    const struct htp_tensor * dst      = octx->dst;
    const struct htp_tensor * dst_snap = octx->dsts[1];
    const uint64_t s0_lo = (uint64_t) src0->data;
    const uint64_t s0_hi = s0_lo + (uint64_t) n_t * (uint64_t) src0->nb[0];
    const uint64_t s2_lo = (uint64_t) src2->data;
    const uint64_t s2_hi = s2_lo + (uint64_t) C * 3u * sizeof(float);
    const uint64_t d_lo  = (uint64_t) dst->data;
    const uint64_t d_hi  = d_lo  + (uint64_t) n_t * (uint64_t) dst->nb[1];
    const uint64_t sn_lo = (uint64_t) dst_snap->data;
    const uint64_t sn_hi = sn_lo + (kparams->snap_slots > 0u
        ? ((uint64_t) (kparams->snap_slots - 1u) * (uint64_t) kparams->snap_stride + (uint64_t) C * 3u * sizeof(float))
        : 0u);
    const bool overlap = ((s0_lo < d_hi) && (d_lo < s0_hi)) ||
                         ((s2_lo < d_hi) && (d_lo < s2_hi)) ||
                         ((s0_lo < sn_hi) && (sn_lo < s0_hi)) ||
                         ((s2_lo < sn_hi) && (sn_lo < s2_hi));
    const uint32_t n_active = MIN(n_hvx, (C + c_per_hvx - 1u) / c_per_hvx);

    struct htp_ssm_conv_direct_snap_ctx dctx = {
        .octx             = octx,
        .vtcm_base        = (uint8_t *) octx->ctx->vtcm_base,
        .th_stride        = th_stride,
        .w_raw_b          = w_raw_b,
        .w_T_b            = w_T_b,
        .st_raw_b         = st_raw_b,
        .seq_row_b        = seq_row_b,
        .dst_b            = dst_b,
        .snap_b           = snap_b,
        .C                = C,
        .c_per_hvx        = c_per_hvx,
        .n_t              = n_t,
        .silu             = kparams->silu,
        .snap_slots       = kparams->snap_slots,
        .snap_stride      = kparams->snap_stride,
        .tree_verify      = tree_verify,
        .src0_dst_overlap = overlap,
        .n_active         = n_active,
    };
    atomic_init(&dctx.dma_in_done, 0u);
    if (tree_verify) {
        ssm_conv_build_tree_taps4(dctx.tap_row, n_t, kparams->tree_parent);
    }

    work_queue_run(octx->ctx->hvx_queue, ssm_conv_thread_f32_direct_snap, &dctx, n_hvx);
    return HTP_STATUS_OK;
}

// Channel-parallel direct untransposed SSM_CONV(+SiLU) for d_conv == 4, n_s == 1, 1 <= n_t <= 16.
// Reads src0 [C, 3 + n_t] row-major directly (eliminates CONT(TRANSPOSE) before SSM_CONV).
static void ssm_conv_thread_f32_direct_untransposed(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct htp_ssm_conv_direct_snap_ctx * dctx = (struct htp_ssm_conv_direct_snap_ctx *) data;
    const struct htp_tensor * src0 = dctx->octx->src[0]; // [C, 3 + n_t] F32 row-major
    const struct htp_tensor * src1 = dctx->octx->src[1]; // [4, C] F32
    const struct htp_tensor * dst  = dctx->octx->dst;    // [C, n_t] F32

    const uint32_t C  = dctx->C;
    const uint32_t c0 = ith * dctx->c_per_hvx;
    const uint32_t c1 = MIN(c0 + dctx->c_per_hvx, C);
    if (c0 >= c1) {
        return;
    }
    const uint32_t cn     = c1 - c0;
    const uint32_t n_vecs = cn / VLEN_FP32;
    const uint32_t n_t    = dctx->n_t;
    const bool     silu   = dctx->silu != 0;

    uint8_t * base    = dctx->vtcm_base + (size_t) ith * dctx->th_stride;
    float *   w_raw   = (float *) base;
    float *   w_T     = (float *) (base + dctx->w_raw_b);
    uint8_t * seq_T   = base + dctx->w_raw_b + dctx->w_T_b;
    uint8_t * dst_buf = seq_T + (size_t) (3u + n_t) * dctx->seq_row_b;

    const size_t seq_row_b = dctx->seq_row_b;
    const size_t w_bytes   = (size_t) cn * 4u * sizeof(float);
    const size_t row_bytes = (size_t) cn * sizeof(float);

    dma_queue * dma_q = th->dma_q;
    struct htp_thread_trace * tr = th->trace;

    dma_queue_push(dma_q, dma_make_data((uint8_t *) w_raw, src1->data + (size_t) c0 * 4u * sizeof(float)),
                   w_bytes, w_bytes, w_bytes, 1);
    dma_queue_push(dma_q, dma_make_data(seq_T, src0->data + (size_t) c0 * sizeof(float)),
                   seq_row_b, src0->nb[1], row_bytes, 3u + n_t);

    dma_queue_pop(dma_q);
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_W_PREP, (uint16_t) c0);
    hvx_ssm_conv_unpack_to_T_4(w_raw, w_T, cn, cn);
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_W_PREP, (uint16_t) c0);

    dma_queue_pop(dma_q);
    if (dctx->src0_dst_overlap) {
        // Signal that this thread has finished reading src0 into VTCM before any thread overwrites overlapping dst.
        atomic_fetch_add_explicit(&dctx->dma_in_done, 1u, memory_order_release);
    }
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) c0);
    hvx_ssm_conv_direct_snap_conv4(seq_T, seq_row_b, w_T, cn, dst_buf, n_t);
    if (silu) {
        if (n_vecs == seq_row_b / sizeof(HVX_Vector)) {
            hvx_ssm_conv_silu_vtcm((float *) dst_buf, n_t * n_vecs);
        } else {
            for (uint32_t t = 0; t < n_t; ++t) {
                hvx_ssm_conv_silu_vtcm((float *) (dst_buf + (size_t) t * seq_row_b), n_vecs);
            }
        }
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) c0);

    if (dctx->src0_dst_overlap) {
        while (atomic_load_explicit(&dctx->dma_in_done, memory_order_acquire) < dctx->n_active) {
            hex_pause();
        }
    }

    dma_queue_push(dma_q, dma_make_data(dst->data + (size_t) c0 * sizeof(float), dst_buf),
                   dst->nb[1], seq_row_b, row_bytes, n_t);
    dma_queue_flush(dma_q);
}

static int op_ssm_conv_f32_direct_untransposed(struct htp_ops_context * octx, const struct htp_ssm_conv_kernel_params * kparams) {
    if (octx->ctx->mdev.count > 1u || kparams->d_conv != 4u || kparams->n_s != 1u ||
        kparams->n_t == 0u || kparams->n_t > 16u || (kparams->d_inner & (VLEN_FP32 - 1u)) != 0u) {
        return HTP_STATUS_NO_SUPPORT;
    }
    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * src1 = octx->src[1];
    const struct htp_tensor * dst  = octx->dst;
    if (!src0 || !src1 || !dst ||
        src0->ne[0] != kparams->d_inner || src0->ne[1] != 3u + kparams->n_t ||
        dst->ne[0]  != kparams->d_inner || dst->ne[1]  != kparams->n_t) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    if (!htp_ops_context_set_n_hvx(octx, kparams->n_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const uint32_t C         = kparams->d_inner;
    const uint32_t n_t       = kparams->n_t;
    const uint32_t n_hvx     = octx->n_hvx;
    const uint32_t c_per_hvx = hex_round_up((C + n_hvx - 1u) / n_hvx, VLEN_FP32);

    const size_t w_raw_b    = hex_round_up((size_t) c_per_hvx * 4u * sizeof(float), 128) + 128;
    const size_t w_T_b      = hex_round_up((size_t) 4u * c_per_hvx * sizeof(float), 128);
    const size_t seq_row_b  = hex_round_up((size_t) c_per_hvx * sizeof(float), 128);
    const size_t seq_T_b    = (size_t) (3u + n_t) * seq_row_b;
    const size_t dst_b      = (size_t) n_t * seq_row_b;
    const size_t th_stride  = w_raw_b + w_T_b + seq_T_b + dst_b;
    const size_t total_vtcm = (size_t) n_hvx * th_stride;

    if (total_vtcm > octx->ctx->vtcm_size) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    const uint64_t s0_lo = (uint64_t) src0->data;
    const uint64_t s0_hi = s0_lo + (uint64_t) (3u + n_t) * (uint64_t) src0->nb[1];
    const uint64_t d_lo  = (uint64_t) dst->data;
    const uint64_t d_hi  = d_lo  + (uint64_t) n_t * (uint64_t) dst->nb[1];
    const bool src0_dst_overlap = (s0_lo < d_hi) && (d_lo < s0_hi);
    const uint32_t n_active = MIN(n_hvx, (C + c_per_hvx - 1u) / c_per_hvx);

    struct htp_ssm_conv_direct_snap_ctx dctx = {
        .octx             = octx,
        .vtcm_base        = (uint8_t *) octx->ctx->vtcm_base,
        .th_stride        = th_stride,
        .w_raw_b          = w_raw_b,
        .w_T_b            = w_T_b,
        .st_raw_b         = 0u,
        .seq_row_b        = seq_row_b,
        .dst_b            = dst_b,
        .snap_b           = 0u,
        .C                = C,
        .c_per_hvx        = c_per_hvx,
        .n_t              = n_t,
        .silu             = kparams->silu,
        .snap_slots       = 0u,
        .snap_stride      = 0u,
        .tree_verify      = false,
        .src0_dst_overlap = src0_dst_overlap,
        .n_active         = n_active,
    };
    atomic_init(&dctx.dma_in_done, 0u);

    work_queue_run(octx->ctx->hvx_queue, ssm_conv_thread_f32_direct_untransposed, &dctx, n_hvx);
    return HTP_STATUS_OK;
}

int op_ssm_conv_f32(struct htp_ops_context * octx) {
    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * src1 = octx->src[1];
    const struct htp_tensor * dst  = octx->dst;

    const struct htp_ssm_conv_kernel_params * kparams = (const struct htp_ssm_conv_kernel_params *) octx->kernel_params;

    if (kparams->direct == HTP_SSM_CONV_DIRECT_UNTRANSPOSED) {
        return op_ssm_conv_f32_direct_untransposed(octx, kparams);
    }
    if (kparams->direct == 2u) {
        return op_ssm_conv_f32_direct_snap(octx, kparams);
    }
    if (kparams->direct) {
        return op_ssm_conv_f32_direct(octx, kparams);
    }

    const bool tree_verify = (kparams->flags & HTP_SSM_CONV_FLAG_TREE_VERIFY) != 0u;
    if (tree_verify && !ssm_conv_validate_tree_params(kparams)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    if (!htp_ops_context_set_n_hvx(octx, kparams->n_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    uint32_t row_start = 0;
    uint32_t nrows     = kparams->d_inner;

    if (octx->ctx->mdev.count > 1) {
        const uint32_t elems_per_chunk = VLEN_FP32;
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(
            kparams->d_inner,
            htp_tensor_mdev_data_aligned(dst) ? elems_per_chunk : 0,
            octx->ctx->mdev.idx,
            octx->ctx->mdev.count,
            &octx->ctx->mdev.count_div
        );
        row_start = range.start;
        nrows     = range.count;
    }

    if (nrows == 0) {
        return HTP_STATUS_OK;
    }

    if (kparams->vtcm_size > octx->ctx->vtcm_size) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    const uint32_t n_hvx           = octx->n_hvx;
    const uint32_t raw_rpt         = fastdiv(nrows + n_hvx - 1, &octx->n_hvx_div);
    const uint32_t d_inner_per_hvx = hex_round_up(raw_rpt, VLEN_FP32);

    struct htp_ssm_conv_vtcm_layout L;
    htp_ssm_conv_vtcm_layout_build(&L, d_inner_per_hvx, kparams->d_conv, kparams->n_t, kparams->d_inner_tile, n_hvx);

    uint8_t * const base = (uint8_t *) octx->ctx->vtcm_base;

    octx->src0_spad.size_per_hvx = L.src0_bytes_per_hvx;
    octx->src1_spad.size_per_hvx = L.src1_bytes_per_hvx;
    octx->dst_spad.size_per_hvx  = L.dst_bytes_per_hvx;

    octx->src0_spad.size = L.src0_bytes;
    octx->src1_spad.size = L.src1_bytes;
    octx->dst_spad.size  = L.dst_bytes;

    octx->src0_spad.data = VTCM_LAYOUT_PTR(uint8_t, base, L.off_src0);
    octx->src1_spad.data = VTCM_LAYOUT_PTR(uint8_t, base, L.off_src1);
    octx->dst_spad.data  = VTCM_LAYOUT_PTR(uint8_t, base, L.off_dst);
    octx->src0_spad.src  = NULL;
    octx->src1_spad.src  = NULL;
    octx->dst_spad.src   = NULL;

    struct htp_ssm_conv_context scctx = {
        .octx             = octx,
        .kparams          = kparams,
        .nrows_per_hvx    = d_inner_per_hvx,
        .d_inner_tile     = kparams->d_inner_tile,
        .row_start        = row_start,
        .nrows            = nrows,
        .tree_verify      = tree_verify,
    };
    if (tree_verify) {
        ssm_conv_build_tree_taps(scctx.tap_row, kparams->d_conv, kparams->n_t, kparams->tree_parent);
    }

    FARF(HIGH, "ssm-conv-f32: (%ux%ux%ux%u) x (%ux%ux%ux%u) -> (%ux%ux%ux%u) : mode %s\n",
         src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3],
         src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3],
         dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3],
         kparams->n_t == 1 ? "decode" : "prefill");

    if (kparams->n_t == 1) {
        work_queue_run(octx->ctx->hvx_queue, ssm_conv_thread_f32_decode, &scctx, n_hvx);
    } else {
        work_queue_run(octx->ctx->hvx_queue, ssm_conv_thread_f32_prefill, &scctx, n_hvx);
    }

    return HTP_STATUS_OK;
}

int op_ssm_conv(struct htp_ops_context * octx) {
    const struct htp_tensor * dst = octx->dst;

    switch (dst->type) {
        case HTP_TYPE_F32:
            return op_ssm_conv_f32(octx);
        default:
            return HTP_STATUS_NO_SUPPORT;
    }
}
