#ifndef HTP_HVX_RESIDUAL_PROJ_H
#define HTP_HVX_RESIDUAL_PROJ_H

#include <stdint.h>

#include "hvx-base.h"
#include "hvx-reduce.h"

// Fused low-rank FP32 residual projection on a single 128-byte-aligned VTCM row:
//   c[j]   = sum_{i=0..D-1} B[j * b_row_stride_f32 + i] * y[i]   for j in [0, r)
//   out[i] = y[i] + sum_{j=0..r-1} (alpha * c[j]) * B[j * b_row_stride_f32 + i]
//
// Constraints:
// - out, y, and each row of B (B + j * b_row_stride_f32) must be 128-byte aligned.
// - 1 <= r <= 8, D >= 1 (handles arbitrary D including D % 32 != 0 tail).
// - All loop-carried HVX accumulators are IEEE Vsf (avoids LLVM 21 Vqf32 spill tag loss).
// - Does not require restrict on out/y so in-place (out == y) is also safe.
static inline void hvx_residual_proj_row_f32(
        float *       out,
        const float * y,
        const float * B,
        uint32_t      D,
        uint32_t      r,
        uint32_t      b_row_stride_f32,
        float         alpha) {
    if (D == 0u || r == 0u || r > 8u) {
        return;
    }
    const uint32_t n_vecs = D / 32u;
    const uint32_t tail0  = n_vecs * 32u;

    const HVX_Vector * vy   = (const HVX_Vector *) y;
    HVX_Vector       * vout = (HVX_Vector *) out;

    if (r == 2u) {
        const float      * b0  = B;
        const float      * b1  = B + b_row_stride_f32;
        const HVX_Vector * vb0 = (const HVX_Vector *) b0;
        const HVX_Vector * vb1 = (const HVX_Vector *) b1;

        HVX_Vector acc0 = Q6_V_vsplat_R(0);
        HVX_Vector acc1 = Q6_V_vsplat_R(0);
        for (uint32_t v = 0; v < n_vecs; ++v) {
            const HVX_Vector xv = vy[v];
            acc0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(xv, vb0[v]), acc0));
            acc1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(xv, vb1[v]), acc1));
        }

        float c[2];
        hvx_vec_store_u(c, 8, hvx_vec_reduce_sum_f32x2(acc0, acc1));
        for (uint32_t i = tail0; i < D; ++i) {
            const float xv = y[i];
            c[0] += xv * b0[i];
            c[1] += xv * b1[i];
        }

        const float      s0  = alpha * c[0];
        const float      s1  = alpha * c[1];
        const HVX_Vector vs0 = hvx_vec_splat_f32(s0);
        const HVX_Vector vs1 = hvx_vec_splat_f32(s1);
        for (uint32_t v = 0; v < n_vecs; ++v) {
            const HVX_Vector d = Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vmpy_VsfVsf(vb0[v], vs0),
                    Q6_Vqf32_vmpy_VsfVsf(vb1[v], vs1));
            vout[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(d, vy[v]));
        }
        for (uint32_t i = tail0; i < D; ++i) {
            out[i] = y[i] + s0 * b0[i] + s1 * b1[i];
        }
        return;
    }

    if (r == 1u) {
        const float      * b0  = B;
        const HVX_Vector * vb0 = (const HVX_Vector *) b0;

        HVX_Vector acc0 = Q6_V_vsplat_R(0);
        for (uint32_t v = 0; v < n_vecs; ++v) {
            acc0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vy[v], vb0[v]), acc0));
        }

        float c0 = hvx_vec_get_f32(hvx_vec_reduce_sum_f32(acc0));
        for (uint32_t i = tail0; i < D; ++i) {
            c0 += y[i] * b0[i];
        }

        const float      s0  = alpha * c0;
        const HVX_Vector vs0 = hvx_vec_splat_f32(s0);
        for (uint32_t v = 0; v < n_vecs; ++v) {
            vout[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vb0[v], vs0), vy[v]));
        }
        for (uint32_t i = tail0; i < D; ++i) {
            out[i] = y[i] + s0 * b0[i];
        }
        return;
    }

    // General path for 3 <= r <= 8: compute coefficients 2 rows at a time to halve y loads,
    // then perform a single fused output pass over y/out with zero HVX register spills.
    float sc[8];
    uint32_t j = 0;
    for (; j + 1u < r; j += 2u) {
        const float      * b0  = B + (size_t) j * b_row_stride_f32;
        const float      * b1  = B + (size_t) (j + 1u) * b_row_stride_f32;
        const HVX_Vector * vb0 = (const HVX_Vector *) b0;
        const HVX_Vector * vb1 = (const HVX_Vector *) b1;

        HVX_Vector acc0 = Q6_V_vsplat_R(0);
        HVX_Vector acc1 = Q6_V_vsplat_R(0);
        for (uint32_t v = 0; v < n_vecs; ++v) {
            const HVX_Vector xv = vy[v];
            acc0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(xv, vb0[v]), acc0));
            acc1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(xv, vb1[v]), acc1));
        }

        float c[2];
        hvx_vec_store_u(c, 8, hvx_vec_reduce_sum_f32x2(acc0, acc1));
        for (uint32_t i = tail0; i < D; ++i) {
            const float xv = y[i];
            c[0] += xv * b0[i];
            c[1] += xv * b1[i];
        }
        sc[j]      = alpha * c[0];
        sc[j + 1u] = alpha * c[1];
    }
    if (j < r) {
        const float      * bj  = B + (size_t) j * b_row_stride_f32;
        const HVX_Vector * vbj = (const HVX_Vector *) bj;
        HVX_Vector acc = Q6_V_vsplat_R(0);
        for (uint32_t v = 0; v < n_vecs; ++v) {
            acc = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vy[v], vbj[v]), acc));
        }
        float cj = hvx_vec_get_f32(hvx_vec_reduce_sum_f32(acc));
        for (uint32_t i = tail0; i < D; ++i) {
            cj += y[i] * bj[i];
        }
        sc[j] = alpha * cj;
    }

    for (uint32_t v = 0; v < n_vecs; ++v) {
        HVX_Vector acc = vy[v];
        for (uint32_t k = 0; k < r; ++k) {
            const HVX_Vector * vbk = (const HVX_Vector *) (B + (size_t) k * b_row_stride_f32);
            const HVX_Vector   vsk = hvx_vec_splat_f32(sc[k]);
            acc = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vbk[v], vsk), acc));
        }
        vout[v] = acc;
    }
    for (uint32_t i = tail0; i < D; ++i) {
        float acc = y[i];
        for (uint32_t k = 0; k < r; ++k) {
            acc += sc[k] * B[(size_t) k * b_row_stride_f32 + i];
        }
        out[i] = acc;
    }
}

#endif // HTP_HVX_RESIDUAL_PROJ_H
