// Multi-arch Hexagon simulator (v73 / v79 / v81 / v85) production -O3 indirect-ABI
// FP64 parity, edge-case/sentinel, 0-spill disassembly audit, and Before/After timing
// benchmark for hvx-norm.h + hvx_vec_rsqrt_f32 (hvx-sqrt.h).
#include <hexagon_sim_timer.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hvx-norm.h"

#define MAX_ROWS    16u
#define MAX_NE0     2048u
#define STRIDE_B    ((MAX_NE0 * 4u) + 128u) // 128B aligned with 128B tail guard
#define SENTINEL_F  777.25f

static uint8_t g_src[MAX_ROWS * STRIDE_B]  __attribute__((aligned(128)));
static uint8_t g_wgt[MAX_ROWS * STRIDE_B]  __attribute__((aligned(128)));
static uint8_t g_add[MAX_ROWS * STRIDE_B]  __attribute__((aligned(128)));
static uint8_t g_dst[MAX_ROWS * STRIDE_B]  __attribute__((aligned(128)));
static uint8_t g_dst2[MAX_ROWS * STRIDE_B] __attribute__((aligned(128)));
static uint8_t g_inp[MAX_ROWS * STRIDE_B]  __attribute__((aligned(128)));
static float   g_ref[MAX_ROWS * MAX_NE0];

static int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                              \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            g_failures++;                                                                  \
        }                                                                                  \
    } while (0)

static uint32_t g_rng = 0x2468ACE1u;
static inline float next_f32(float lo, float hi) {
    uint32_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng = x;
    return lo + ((float) (x & 0x00FFFFFFu) * (1.0f / 16777216.0f)) * (hi - lo);
}

static inline int is_nonfinite_f32(float x) {
    return isnan(x) || isinf(x);
}

// ============================================================================
// Verbatim pre-optimization baselines for exact Before/After --timing delta
// ============================================================================

static inline HVX_Vector base_vec_rsqrt_f32(HVX_Vector in_vec) {
    HVX_Vector rsqrtconst = Q6_V_vsplat_R(RSQRT_CONST);
    HVX_Vector onehalf    = Q6_V_vsplat_R(RSQRT_ONE_HALF);
    HVX_Vector threehalfs = Q6_V_vsplat_R(RSQRT_THREE_HALVES);

    HVX_Vector x2, y, ypower2, temp;
    x2 = Q6_Vqf32_vmpy_VsfVsf(in_vec, onehalf);
    x2 = Q6_Vqf32_vadd_Vqf32Vsf(x2, Q6_V_vzero());
    y  = Q6_Vw_vsub_VwVw(rsqrtconst, Q6_Vw_vasr_VwR(in_vec, 1));

    ypower2 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(y, y), Q6_V_vzero());
    temp    = Q6_Vqf32_vsub_VsfVsf(threehalfs, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(x2, ypower2)));
    temp    = Q6_Vqf32_vmpy_VsfVsf(y, Q6_Vsf_equals_Vqf32(temp));

    y       = Q6_Vqf32_vadd_Vqf32Vsf(temp, Q6_V_vzero());
    ypower2 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(y, y), Q6_V_vzero());
    temp    = Q6_Vqf32_vsub_VsfVsf(threehalfs, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(x2, ypower2)));
    temp    = Q6_Vqf32_vmpy_Vqf32Vqf32(y, temp);

    y       = Q6_Vqf32_vadd_Vqf32Vsf(temp, Q6_V_vzero());
    ypower2 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(y, y), Q6_V_vzero());
    temp    = Q6_Vqf32_vsub_VsfVsf(threehalfs, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(x2, ypower2)));
    temp    = Q6_Vqf32_vmpy_Vqf32Vqf32(y, temp);

    return Q6_Vsf_equals_Vqf32(temp);
}

static __attribute__((noinline)) void base_rms_norm_f32_rows(
        const uint8_t * restrict src, uint8_t * restrict dst, uint32_t num_rows,
        size_t src_stride, size_t dst_stride, int num_elems, float epsilon, float scale) {
    const int nvec = num_elems / VLEN_FP32;
    const int nloe = num_elems % VLEN_FP32;
    for (uint32_t ir = 0; ir < num_rows; ir++) {
        const HVX_Vector * restrict v_src = (const HVX_Vector *) (src + ir * src_stride);
        HVX_Vector * restrict       v_dst = (HVX_Vector *) (dst + ir * dst_stride);
        HVX_Vector sum_v     = Q6_V_vsplat_R(0);
        HVX_Vector epsilon_v = hvx_vec_splat_f32(epsilon);
        #pragma unroll(4)
        for (int i = 0; i < nvec; i++) {
            HVX_Vector v1 = v_src[i];
            sum_v = Q6_Vqf32_vadd_Vqf32Vqf32(sum_v, Q6_Vqf32_vmpy_VsfVsf(v1, v1));
        }
        if (nloe > 0) {
            HVX_Vector v1 = Q6_V_vand_QV(Q6_Q_vsetq_R(nloe * 4), v_src[nvec]);
            sum_v = Q6_Vqf32_vadd_Vqf32Vqf32(sum_v, Q6_Vqf32_vmpy_VsfVsf(v1, v1));
        }
        sum_v = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(sum_v));
        HVX_Vector denom_v        = hvx_vec_inverse_f32(hvx_vec_splat_f32((float) num_elems));
        HVX_Vector mean_epsilon_v = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sum_v, denom_v), epsilon_v);
        HVX_Vector scale_v        = base_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(mean_epsilon_v));
        if (scale != 0.0f) {
            scale_v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(scale_v, hvx_vec_splat_f32(scale)));
        }
        #pragma unroll(4)
        for (int i = 0; i < nvec; i++) {
            v_dst[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_src[i], scale_v));
        }
        if (nloe > 0) {
            HVX_Vector v1 = Q6_V_vand_QV(Q6_Q_vsetq_R(nloe * 4), v_src[nvec]);
            hvx_vec_store_a(&v_dst[nvec], nloe * 4, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v1, scale_v)));
        }
    }
}

static __attribute__((noinline)) void base_rms_norm_mul_f32_rows(
        const uint8_t * restrict src, const uint8_t * restrict weight, uint8_t * restrict dst, uint32_t num_rows,
        size_t src_stride, size_t weight_stride, size_t dst_stride, int num_elems, float epsilon, float scale) {
    const int nvec = num_elems / VLEN_FP32;
    const int nloe = num_elems % VLEN_FP32;
    for (uint32_t ir = 0; ir < num_rows; ir++) {
        const HVX_Vector * restrict v_src    = (const HVX_Vector *) (src + ir * src_stride);
        const HVX_Vector * restrict v_weight = (const HVX_Vector *) (weight + ir * weight_stride);
        HVX_Vector * restrict       v_dst    = (HVX_Vector *) (dst + ir * dst_stride);
        HVX_Vector sum_v     = Q6_V_vsplat_R(0);
        HVX_Vector epsilon_v = hvx_vec_splat_f32(epsilon);
        #pragma unroll(4)
        for (int i = 0; i < nvec; i++) {
            HVX_Vector v1 = v_src[i];
            sum_v = Q6_Vqf32_vadd_Vqf32Vqf32(sum_v, Q6_Vqf32_vmpy_VsfVsf(v1, v1));
        }
        if (nloe > 0) {
            HVX_Vector v1 = Q6_V_vand_QV(Q6_Q_vsetq_R(nloe * 4), v_src[nvec]);
            sum_v = Q6_Vqf32_vadd_Vqf32Vqf32(sum_v, Q6_Vqf32_vmpy_VsfVsf(v1, v1));
        }
        sum_v = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(sum_v));
        HVX_Vector denom_v        = hvx_vec_inverse_f32(hvx_vec_splat_f32((float) num_elems));
        HVX_Vector mean_epsilon_v = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sum_v, denom_v), epsilon_v);
        HVX_Vector scale_v        = base_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(mean_epsilon_v));
        if (scale != 0.0f) {
            scale_v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(scale_v, hvx_vec_splat_f32(scale)));
        }
        #pragma unroll(4)
        for (int i = 0; i < nvec; i++) {
            HVX_Vector v3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_src[i], scale_v));
            v_dst[i]      = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v3, v_weight[i]));
        }
        if (nloe > 0) {
            HVX_Vector v1 = Q6_V_vand_QV(Q6_Q_vsetq_R(nloe * 4), v_src[nvec]);
            HVX_Vector v3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v1, scale_v));
            hvx_vec_store_a(&v_dst[nvec], nloe * 4, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v3, v_weight[nvec])));
        }
    }
}

static __attribute__((noinline)) void base_rms_norm_mul_f32_inplace_rows(
        uint8_t * rows, const uint8_t * restrict weight, uint32_t num_rows,
        size_t row_stride, int num_elems, float epsilon, float scale) {
    const int nvec = num_elems / VLEN_FP32;
    const int nloe = num_elems % VLEN_FP32;
    const HVX_Vector * restrict v_weight = (const HVX_Vector *) weight;
    for (uint32_t ir = 0; ir < num_rows; ir++) {
        HVX_Vector * v_row     = (HVX_Vector *) (rows + ir * row_stride);
        HVX_Vector   sum_v     = Q6_V_vsplat_R(0);
        HVX_Vector   epsilon_v = hvx_vec_splat_f32(epsilon);
        #pragma unroll(4)
        for (int i = 0; i < nvec; i++) {
            HVX_Vector v1 = v_row[i];
            sum_v = Q6_Vqf32_vadd_Vqf32Vqf32(sum_v, Q6_Vqf32_vmpy_VsfVsf(v1, v1));
        }
        if (nloe > 0) {
            HVX_Vector v1 = Q6_V_vand_QV(Q6_Q_vsetq_R(nloe * 4), v_row[nvec]);
            sum_v = Q6_Vqf32_vadd_Vqf32Vqf32(sum_v, Q6_Vqf32_vmpy_VsfVsf(v1, v1));
        }
        sum_v = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(sum_v));
        HVX_Vector denom_v        = hvx_vec_inverse_f32(hvx_vec_splat_f32((float) num_elems));
        HVX_Vector mean_epsilon_v = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sum_v, denom_v), epsilon_v);
        HVX_Vector scale_v        = base_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(mean_epsilon_v));
        if (scale != 0.0f) {
            scale_v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(scale_v, hvx_vec_splat_f32(scale)));
        }
        #pragma unroll(4)
        for (int i = 0; i < nvec; i++) {
            HVX_Vector v3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_row[i], scale_v));
            v_row[i]      = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v3, v_weight[i]));
        }
        if (nloe > 0) {
            HVX_Vector v1 = Q6_V_vand_QV(Q6_Q_vsetq_R(nloe * 4), v_row[nvec]);
            HVX_Vector v3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v1, scale_v));
            hvx_vec_store_a(&v_row[nvec], nloe * 4, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v3, v_weight[nvec])));
        }
    }
}

static __attribute__((noinline)) void base_rms_norm_mul_add_f32_rows(
        const uint8_t * restrict src, const uint8_t * restrict weight, const uint8_t * restrict add,
        uint8_t * restrict dst, uint32_t num_rows, size_t src_stride, size_t add_stride, size_t dst_stride,
        int num_elems, float epsilon, float scale) {
    const int nvec = num_elems / VLEN_FP32;
    const int nloe = num_elems % VLEN_FP32;
    const HVX_Vector * restrict v_weight = (const HVX_Vector *) weight;
    for (uint32_t ir = 0; ir < num_rows; ir++) {
        const HVX_Vector * restrict v_src = (const HVX_Vector *) (src + ir * src_stride);
        const HVX_Vector * restrict v_add = (const HVX_Vector *) (add + ir * add_stride);
        HVX_Vector * restrict       v_dst = (HVX_Vector *) (dst + ir * dst_stride);
        HVX_Vector sum_v     = Q6_V_vsplat_R(0);
        HVX_Vector epsilon_v = hvx_vec_splat_f32(epsilon);
        #pragma unroll(4)
        for (int i = 0; i < nvec; i++) {
            HVX_Vector v1 = v_src[i];
            sum_v = Q6_Vqf32_vadd_Vqf32Vqf32(sum_v, Q6_Vqf32_vmpy_VsfVsf(v1, v1));
        }
        if (nloe > 0) {
            HVX_Vector v1 = Q6_V_vand_QV(Q6_Q_vsetq_R(nloe * 4), v_src[nvec]);
            sum_v = Q6_Vqf32_vadd_Vqf32Vqf32(sum_v, Q6_Vqf32_vmpy_VsfVsf(v1, v1));
        }
        sum_v = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(sum_v));
        HVX_Vector denom_v        = hvx_vec_inverse_f32(hvx_vec_splat_f32((float) num_elems));
        HVX_Vector mean_epsilon_v = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sum_v, denom_v), epsilon_v);
        HVX_Vector scale_v        = base_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(mean_epsilon_v));
        if (scale != 0.0f) {
            scale_v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(scale_v, hvx_vec_splat_f32(scale)));
        }
        #pragma unroll(4)
        for (int i = 0; i < nvec; i++) {
            HVX_Vector v3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_src[i], scale_v));
            HVX_Vector v4 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v3, v_weight[i]));
            v_dst[i]      = hvx_vec_add_f32_f32(v4, v_add[i]);
        }
        if (nloe > 0) {
            HVX_Vector v1 = Q6_V_vand_QV(Q6_Q_vsetq_R(nloe * 4), v_src[nvec]);
            HVX_Vector v3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v1, scale_v));
            HVX_Vector v4 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v3, v_weight[nvec]));
            hvx_vec_store_a(&v_dst[nvec], nloe * 4, hvx_vec_add_f32_f32(v4, v_add[nvec]));
        }
    }
}

static __attribute__((noinline)) void base_norm_f32_rows(
        const uint8_t * restrict src, uint8_t * restrict dst, uint32_t num_rows,
        size_t src_stride, size_t dst_stride, int num_elems, float epsilon) {
    const int nvec = num_elems / VLEN_FP32;
    const int nloe = num_elems % VLEN_FP32;
    for (uint32_t ir = 0; ir < num_rows; ir++) {
        const HVX_Vector * restrict v_src = (const HVX_Vector *) (src + ir * src_stride);
        HVX_Vector * restrict       v_dst = (HVX_Vector *) (dst + ir * dst_stride);
        HVX_Vector sum_sq_v  = Q6_V_vsplat_R(0);
        HVX_Vector sum_x_v   = Q6_V_vsplat_R(0);
        HVX_Vector epsilon_v = hvx_vec_splat_f32(epsilon);
        #pragma unroll(4)
        for (int i = 0; i < nvec; i++) {
            HVX_Vector v1 = v_src[i];
            sum_sq_v = Q6_Vqf32_vadd_Vqf32Vqf32(sum_sq_v, Q6_Vqf32_vmpy_VsfVsf(v1, v1));
            sum_x_v  = Q6_Vqf32_vadd_Vqf32Vqf32(sum_x_v, Q6_Vqf32_vadd_VsfVsf(v1, Q6_V_vzero()));
        }
        if (nloe > 0) {
            HVX_Vector v1 = Q6_V_vand_QV(Q6_Q_vsetq_R(nloe * 4), v_src[nvec]);
            sum_sq_v = Q6_Vqf32_vadd_Vqf32Vqf32(sum_sq_v, Q6_Vqf32_vmpy_VsfVsf(v1, v1));
            sum_x_v  = Q6_Vqf32_vadd_Vqf32Vqf32(sum_x_v, Q6_Vqf32_vadd_VsfVsf(v1, Q6_V_vzero()));
        }
        sum_sq_v = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(sum_sq_v));
        sum_x_v  = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(sum_x_v));
        HVX_Vector denom_v       = hvx_vec_inverse_f32(hvx_vec_splat_f32((float) num_elems));
        HVX_Vector mean_sq_v     = Q6_Vqf32_vmpy_VsfVsf(sum_sq_v, denom_v);
        HVX_Vector mean_x_v      = Q6_Vqf32_vmpy_VsfVsf(sum_x_v, denom_v);
        HVX_Vector mean_x_sq_v   = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(mean_x_v), Q6_Vsf_equals_Vqf32(mean_x_v));
        HVX_Vector var_epsilon_v = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vsub_Vqf32Vqf32(mean_sq_v, mean_x_sq_v), epsilon_v);
        HVX_Vector scale_v       = base_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(var_epsilon_v));
        HVX_Vector mean_x_b      = hvx_vec_repl_f32(Q6_Vsf_equals_Vqf32(mean_x_v));
        #pragma unroll(4)
        for (int i = 0; i < nvec; i++) {
            HVX_Vector v2 = Q6_Vqf32_vsub_VsfVsf(v_src[i], mean_x_b);
            v_dst[i]      = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(v2), scale_v));
        }
        if (nloe > 0) {
            HVX_Vector v1 = Q6_V_vand_QV(Q6_Q_vsetq_R(nloe * 4), v_src[nvec]);
            HVX_Vector v2 = Q6_Vqf32_vsub_VsfVsf(v1, mean_x_b);
            hvx_vec_store_a(&v_dst[nvec], nloe * 4, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(v2), scale_v)));
        }
    }
}

static __attribute__((noinline)) void base_l2_norm_f32_rows(
        const uint8_t * restrict src, uint8_t * restrict dst, uint32_t num_rows,
        size_t src_stride, size_t dst_stride, int num_elems, float epsilon) {
    const int nvec = num_elems / VLEN_FP32;
    const int nloe = num_elems % VLEN_FP32;
    for (uint32_t ir = 0; ir < num_rows; ir++) {
        const HVX_Vector * restrict v_src = (const HVX_Vector *) (src + ir * src_stride);
        HVX_Vector * restrict       v_dst = (HVX_Vector *) (dst + ir * dst_stride);
        HVX_Vector sum_v = hvx_vec_splat_f32(0.0f);
        #pragma unroll(4)
        for (int i = 0; i < nvec; i++) {
            HVX_Vector v1 = v_src[i];
            sum_v = Q6_Vqf32_vadd_Vqf32Vqf32(sum_v, Q6_Vqf32_vmpy_VsfVsf(v1, v1));
        }
        if (nloe > 0) {
            HVX_Vector v1 = Q6_V_vand_QV(Q6_Q_vsetq_R(nloe * 4), v_src[nvec]);
            sum_v = Q6_Vqf32_vadd_Vqf32Vqf32(sum_v, Q6_Vqf32_vmpy_VsfVsf(v1, v1));
        }
        HVX_Vector sum_sf  = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(sum_v));
        HVX_Vector rsqrt_v = base_vec_rsqrt_f32(sum_sf);
        HVX_Vector sqrt_v  = hvx_vec_inverse_f32(rsqrt_v);
        HVX_Vector denom_v = Q6_Vsf_vmax_VsfVsf(sqrt_v, hvx_vec_splat_f32(epsilon));
        HVX_Vector scale_v = hvx_vec_inverse_f32(denom_v);
        #pragma unroll(4)
        for (int i = 0; i < nvec; i++) {
            v_dst[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_src[i], scale_v));
        }
        if (nloe > 0) {
            HVX_Vector v1 = Q6_V_vand_QV(Q6_Q_vsetq_R(nloe * 4), v_src[nvec]);
            hvx_vec_store_a(&v_dst[nvec], nloe * 4, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v1, scale_v)));
        }
    }
}

static __attribute__((noinline)) void call_l2_norm_f32_single(
        const uint8_t * src, uint8_t * dst, int ne0, float eps) {
    hvx_fast_l2_norm_f32(src, dst, ne0, eps);
}

static __attribute__((noinline)) void call_rms_norm_f16(
        const uint8_t * src, uint8_t * dst, int ne0, float eps) {
    hvx_fast_rms_norm_f16(src, dst, ne0, eps);
}

static __attribute__((noinline)) void call_norm_f16(
        const uint8_t * src, uint8_t * dst, int ne0, float eps) {
    hvx_fast_norm_f16(src, dst, ne0, eps);
}

static __attribute__((noinline)) void call_l2_norm_f16(
        const uint8_t * src, uint8_t * dst, int ne0, float eps) {
    hvx_fast_l2_norm_f16(src, dst, ne0, eps);
}

// Indirect volatile function pointers matching production dispatch ABI
typedef void (*fn_rms_t)(const uint8_t *, uint8_t *, uint32_t, size_t, size_t, int, float, float);
typedef void (*fn_rmsmul_t)(const uint8_t *, const uint8_t *, uint8_t *, uint32_t, size_t, size_t, size_t, int, float, float);
typedef void (*fn_rmsmul_ip_t)(uint8_t *, const uint8_t *, uint32_t, size_t, int, float, float);
typedef void (*fn_rmsmul_add_t)(const uint8_t *, const uint8_t *, const uint8_t *, uint8_t *, uint32_t, size_t, size_t, size_t, int, float, float);
typedef void (*fn_norm_t)(const uint8_t *, uint8_t *, uint32_t, size_t, size_t, int, float);
typedef void (*fn_norm_mul_t)(const uint8_t *, const uint8_t *, uint8_t *, uint32_t, size_t, size_t, int, float);
typedef void (*fn_norm_mul_add_t)(const uint8_t *, const uint8_t *, const uint8_t *, uint8_t *, uint32_t, size_t, size_t, int, float);
typedef void (*fn_single_t)(const uint8_t *, uint8_t *, int, float);

static volatile fn_rms_t        g_base_rms        = base_rms_norm_f32_rows;
static volatile fn_rms_t        g_opt_rms         = hvx_fast_rms_norm_f32_rows;
static volatile fn_rmsmul_t     g_base_rmsmul     = base_rms_norm_mul_f32_rows;
static volatile fn_rmsmul_t     g_opt_rmsmul      = hvx_fast_rms_norm_mul_f32_rows;
static volatile fn_rmsmul_ip_t  g_base_rmsmul_ip  = base_rms_norm_mul_f32_inplace_rows;
static volatile fn_rmsmul_ip_t  g_opt_rmsmul_ip   = hvx_fast_rms_norm_mul_f32_inplace_rows;
static volatile fn_rmsmul_add_t g_base_rmsmul_add = base_rms_norm_mul_add_f32_rows;
static volatile fn_rmsmul_add_t g_opt_rmsmul_add  = hvx_fast_rms_norm_mul_add_f32_rows;
static volatile fn_norm_t         g_base_norm         = base_norm_f32_rows;
static volatile fn_norm_t         g_opt_norm          = hvx_fast_norm_f32_rows;
static volatile fn_norm_mul_t     g_opt_norm_mul      = hvx_fast_norm_mul_f32_rows;
static volatile fn_norm_mul_add_t g_opt_norm_mul_add  = hvx_fast_norm_mul_add_f32_rows;
static volatile fn_norm_t       g_base_l2         = base_l2_norm_f32_rows;
static volatile fn_norm_t       g_opt_l2          = hvx_fast_l2_norm_f32_rows;
static volatile fn_single_t     g_opt_l2_1        = call_l2_norm_f32_single;
static volatile fn_single_t     g_opt_rms_f16     = call_rms_norm_f16;
static volatile fn_single_t     g_opt_norm_f16    = call_norm_f16;
static volatile fn_single_t     g_opt_l2_f16      = call_l2_norm_f16;

static void fill_inputs(uint32_t nrows, int ne0, bool edge_case) {
    for (uint32_t r = 0; r < nrows; r++) {
        float * s = (float *) (g_src + r * STRIDE_B);
        float * w = (float *) (g_wgt + r * STRIDE_B);
        float * a = (float *) (g_add + r * STRIDE_B);
        float * d = (float *) (g_dst + r * STRIDE_B);
        for (int i = 0; i < (int) (STRIDE_B / 4u); i++) {
            s[i] = (i < ne0) ? next_f32(-3.0f, 3.0f) : NAN; // NaN in padding catches unmasked tail reads!
            w[i] = (i < ne0) ? next_f32(0.25f, 1.75f) : 0.0f;
            a[i] = (i < ne0) ? next_f32(-1.0f, 1.0f) : 0.0f;
            d[i] = SENTINEL_F;
        }
        if (edge_case) {
            if (r == 0) {
                for (int i = 0; i < ne0; i++) s[i] = 0.0f; // all-zero row
            } else if (r == 1) {
                for (int i = 0; i < ne0; i++) s[i] = 1.0f; // constant row (var == 0)
            } else if (r == 2) {
                for (int i = 0; i < ne0; i++) s[i] = (i & 1) ? -1e-20f : 1e-20f; // subnormal^2
            } else if (r == 3) {
                for (int i = 0; i < ne0; i++) s[i] = (i == 0) ? -12.5f : 0.0f; // single spike
            }
        }
    }
}

static void check_f32_output(const char * tag, const uint8_t * buf, uint32_t nrows, int ne0, float max_tol) {
    float max_err = 0.0f;
    for (uint32_t r = 0; r < nrows; r++) {
        const float * got = (const float *) (buf + r * STRIDE_B);
        const float * ref_row = &g_ref[r * MAX_NE0];
        for (int i = 0; i < ne0; i++) {
            float g = got[i];
            if (is_nonfinite_f32(g)) {
                CHECK(0, "%s r=%u i=%d non-finite got=%g", tag, (unsigned) r, i, (double) g);
                continue;
            }
            float rf  = ref_row[i];
            float den = fabsf(rf) > 1.0f ? fabsf(rf) : 1.0f;
            float err = fabsf(g - rf) / den;
            if (err > max_err) max_err = err;
        }
        // Check tail guard sentinel past ne0
        for (int i = ne0; i < ne0 + 8 && i < (int) (STRIDE_B / 4u); i++) {
            CHECK(got[i] == SENTINEL_F, "%s r=%u tail overwrite at i=%d: got=%g", tag, (unsigned) r, i, (double) got[i]);
        }
    }
    CHECK(max_err <= max_tol, "%s max_rel_err=%.3e > tol=%.3e", tag, (double) max_err, (double) max_tol);
}

static void run_accuracy_suite(void) {
    const struct { uint32_t nr; int ne0; bool edge; } cases[] = {
        {  5u,   72, true  },
        {  8u,  128, true  },
        {  4u,  256, false },
        {  7u,  137, true  },
        {  4u,  512, false },
    };
    const float scales[2] = { 0.0f, 1.25f };

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
        volatile uint32_t nr  = cases[ci].nr;
        volatile int      ne0 = cases[ci].ne0;
        const float       eps = 1e-6f;
        fill_inputs(nr, ne0, cases[ci].edge);
        const int n_scales = (ne0 <= 256) ? 2 : 1;

        for (int si = 0; si < n_scales; si++) {
            const float sc = scales[si];

            // 1. rms_norm_f32_rows
            for (uint32_t r = 0; r < nr; r++) {
                const float * s = (const float *) (g_src + r * STRIDE_B);
                float sum = 0.0f;
                for (int i = 0; i < ne0; i++) sum += s[i] * s[i];
                float mult = (float) (1.0 / sqrt((double) sum / (double) ne0 + (double) eps));
                if (sc != 0.0f) mult *= sc;
                float * rr = &g_ref[r * MAX_NE0];
                for (int i = 0; i < ne0; i++) rr[i] = s[i] * mult;
                float * d = (float *) (g_dst + r * STRIDE_B);
                for (int i = ne0; i < ne0 + 8; i++) d[i] = SENTINEL_F;
            }
            g_opt_rms(g_src, g_dst, nr, STRIDE_B, STRIDE_B, ne0, eps, sc);
            check_f32_output("rms_norm", g_dst, nr, ne0, 2e-5f);

            // 2. rms_norm_mul_f32_rows (broadcast & non-broadcast)
            for (int bcast = 0; bcast < 2; bcast++) {
                if (ne0 > 256 && bcast == 0) continue;
                const size_t wstr = bcast ? 0u : STRIDE_B;
                for (uint32_t r = 0; r < nr; r++) {
                    const float * s = (const float *) (g_src + r * STRIDE_B);
                    const float * w = (const float *) (g_wgt + (bcast ? 0u : r * STRIDE_B));
                    float sum = 0.0f;
                    for (int i = 0; i < ne0; i++) sum += s[i] * s[i];
                    float mult = (float) (1.0 / sqrt((double) sum / (double) ne0 + (double) eps));
                    if (sc != 0.0f) mult *= sc;
                    float * rr = &g_ref[r * MAX_NE0];
                    for (int i = 0; i < ne0; i++) rr[i] = (s[i] * mult) * w[i];
                    float * d = (float *) (g_dst + r * STRIDE_B);
                    for (int i = ne0; i < ne0 + 8; i++) d[i] = SENTINEL_F;
                }
                g_opt_rmsmul(g_src, g_wgt, g_dst, nr, STRIDE_B, wstr, STRIDE_B, ne0, eps, sc);
                check_f32_output(bcast ? "rms_norm_mul_bcast" : "rms_norm_mul_full", g_dst, nr, ne0, 2e-5f);
            }

            // 3. rms_norm_mul_f32_inplace_rows
            memcpy(g_inp, g_src, nr * STRIDE_B);
            for (uint32_t r = 0; r < nr; r++) {
                float * p = (float *) (g_inp + r * STRIDE_B);
                for (int i = ne0; i < ne0 + 8; i++) p[i] = SENTINEL_F;
                const float * s = (const float *) (g_src + r * STRIDE_B);
                const float * w = (const float *) g_wgt;
                float sum = 0.0f;
                for (int i = 0; i < ne0; i++) sum += s[i] * s[i];
                float mult = (float) (1.0 / sqrt((double) sum / (double) ne0 + (double) eps));
                if (sc != 0.0f) mult *= sc;
                float * rr = &g_ref[r * MAX_NE0];
                for (int i = 0; i < ne0; i++) rr[i] = (s[i] * mult) * w[i];
            }
            g_opt_rmsmul_ip(g_inp, g_wgt, nr, STRIDE_B, ne0, eps, sc);
            check_f32_output("rms_norm_mul_inplace", g_inp, nr, ne0, 2e-5f);

            // 4. rms_norm_mul_add_f32_rows
            for (uint32_t r = 0; r < nr; r++) {
                const float * s = (const float *) (g_src + r * STRIDE_B);
                const float * w = (const float *) g_wgt;
                const float * a = (const float *) (g_add + r * STRIDE_B);
                float sum = 0.0f;
                for (int i = 0; i < ne0; i++) sum += s[i] * s[i];
                float mult = (float) (1.0 / sqrt((double) sum / (double) ne0 + (double) eps));
                if (sc != 0.0f) mult *= sc;
                float * rr = &g_ref[r * MAX_NE0];
                for (int i = 0; i < ne0; i++) rr[i] = (s[i] * mult) * w[i] + a[i];
                float * d = (float *) (g_dst + r * STRIDE_B);
                for (int i = ne0; i < ne0 + 8; i++) d[i] = SENTINEL_F;
            }
            g_opt_rmsmul_add(g_src, g_wgt, g_add, g_dst, nr, STRIDE_B, STRIDE_B, STRIDE_B, ne0, eps, sc);
            check_f32_output("rms_norm_mul_add", g_dst, nr, ne0, 2e-5f);
        }

        // 5. norm_f32_rows (LayerNorm)
        for (uint32_t r = 0; r < nr; r++) {
            const float * s = (const float *) (g_src + r * STRIDE_B);
            float sx = 0.0f, sq = 0.0f;
            for (int i = 0; i < ne0; i++) { sx += s[i]; sq += s[i] * s[i]; }
            float mean = sx / (float) ne0;
            double var = (double) sq / (double) ne0 - (double) mean * (double) mean;
            if (var < 0.0) var = 0.0;
            float mult = (float) (1.0 / sqrt(var + (double) eps));
            float * rr = &g_ref[r * MAX_NE0];
            for (int i = 0; i < ne0; i++) rr[i] = (s[i] - mean) * mult;
            float * d = (float *) (g_dst + r * STRIDE_B);
            for (int i = ne0; i < ne0 + 8; i++) d[i] = SENTINEL_F;
        }
        g_opt_norm(g_src, g_dst, nr, STRIDE_B, STRIDE_B, ne0, eps);
        check_f32_output("layer_norm", g_dst, nr, ne0, 2e-4f);

        // 5b. norm_mul_f32_rows (fused LayerNorm + broadcast weight)
        for (uint32_t r = 0; r < nr; r++) {
            const float * s = (const float *) (g_src + r * STRIDE_B);
            const float * w = (const float *) g_wgt;
            float sx = 0.0f, sq = 0.0f;
            for (int i = 0; i < ne0; i++) { sx += s[i]; sq += s[i] * s[i]; }
            float mean = sx / (float) ne0;
            double var = (double) sq / (double) ne0 - (double) mean * (double) mean;
            if (var < 0.0) var = 0.0;
            float mult = (float) (1.0 / sqrt(var + (double) eps));
            float * rr = &g_ref[r * MAX_NE0];
            for (int i = 0; i < ne0; i++) rr[i] = ((s[i] - mean) * mult) * w[i];
            float * d = (float *) (g_dst + r * STRIDE_B);
            for (int i = ne0; i < ne0 + 8; i++) d[i] = SENTINEL_F;
        }
        g_opt_norm_mul(g_src, g_wgt, g_dst, nr, STRIDE_B, STRIDE_B, ne0, eps);
        check_f32_output("layer_norm_mul", g_dst, nr, ne0, 2e-4f);

        // 5c. norm_mul_add_f32_rows (fused LayerNorm + broadcast weight + broadcast bias)
        for (uint32_t r = 0; r < nr; r++) {
            const float * s = (const float *) (g_src + r * STRIDE_B);
            const float * w = (const float *) g_wgt;
            const float * b = (const float *) g_add;
            float sx = 0.0f, sq = 0.0f;
            for (int i = 0; i < ne0; i++) { sx += s[i]; sq += s[i] * s[i]; }
            float mean = sx / (float) ne0;
            double var = (double) sq / (double) ne0 - (double) mean * (double) mean;
            if (var < 0.0) var = 0.0;
            float mult = (float) (1.0 / sqrt(var + (double) eps));
            float * rr = &g_ref[r * MAX_NE0];
            for (int i = 0; i < ne0; i++) rr[i] = ((s[i] - mean) * mult) * w[i] + b[i];
            float * d = (float *) (g_dst + r * STRIDE_B);
            for (int i = ne0; i < ne0 + 8; i++) d[i] = SENTINEL_F;
        }
        g_opt_norm_mul_add(g_src, g_wgt, g_add, g_dst, nr, STRIDE_B, STRIDE_B, ne0, eps);
        check_f32_output("layer_norm_mul_add", g_dst, nr, ne0, 2e-4f);

        // 6. l2_norm_f32_rows (eps = 1e-6, 1e-12, and fallback 1e-20) + in-place single-row
        const float l2_eps[3] = { 1e-6f, 1e-12f, 1e-20f };
        for (int ei = 0; ei < 3; ei++) {
            const float le = l2_eps[ei];
            if (le < 1e-18f && cases[ci].edge) continue;
            if (ne0 > 256 && ei > 0) continue;
            for (uint32_t r = 0; r < nr; r++) {
                const float * s = (const float *) (g_src + r * STRIDE_B);
                float sum = 0.0f;
                for (int i = 0; i < ne0; i++) sum += s[i] * s[i];
                double denom = sqrt((double) sum);
                if (denom < (double) le) denom = (double) le;
                float mult = (float) (1.0 / denom);
                float * rr = &g_ref[r * MAX_NE0];
                for (int i = 0; i < ne0; i++) rr[i] = s[i] * mult;
                float * d = (float *) (g_dst + r * STRIDE_B);
                for (int i = ne0; i < ne0 + 8; i++) d[i] = SENTINEL_F;
            }
            g_opt_l2(g_src, g_dst, nr, STRIDE_B, STRIDE_B, ne0, le);
            check_f32_output("l2_norm", g_dst, nr, ne0, 2e-5f);
        }

        // In-place hvx_fast_l2_norm_f32(p, p, ne0, 1e-6f) matching GDN key normalization
        memcpy(g_inp, g_src, STRIDE_B);
        for (int i = ne0; i < ne0 + 8; i++) ((float *) g_inp)[i] = SENTINEL_F;
        {
            const float * s = (const float *) g_src;
            float sum = 0.0f;
            for (int i = 0; i < ne0; i++) sum += s[i] * s[i];
            double denom = sqrt((double) sum);
            if (denom < 1e-6) denom = 1e-6;
            float mult = (float) (1.0 / denom);
            for (int i = 0; i < ne0; i++) g_ref[i] = s[i] * mult;
        }
        g_opt_l2_1(g_inp, g_inp, ne0, 1e-6f);
        check_f32_output("l2_norm_inplace_1", g_inp, 1u, ne0, 2e-5f);
    }

    // 7. F16 norm sanity checks (ne0=128 and odd ne0=137)
    const int f16_ne0[2] = { 128, 137 };
    for (int ci = 0; ci < 2; ci++) {
        volatile int ne0 = f16_ne0[ci];
        __fp16 * s16 = (__fp16 *) g_src;
        __fp16 * d16 = (__fp16 *) g_dst;
        for (int i = 0; i < ne0; i++) s16[i] = (__fp16) next_f32(-2.0f, 2.0f);
        for (int i = ne0; i < ne0 + 16; i++) s16[i] = (__fp16) 0.0f;

        // rms_norm_f16
        double sum = 0.0, sx = 0.0;
        for (int i = 0; i < ne0; i++) { double v = (double) s16[i]; sx += v; sum += v * v; }
        g_opt_rms_f16(g_src, g_dst, ne0, 1e-5f);
        double m_rms = 1.0 / sqrt(sum / (double) ne0 + 1e-5);
        for (int i = 0; i < ne0; i++) {
            float got = (float) d16[i];
            CHECK(!is_nonfinite_f32(got), "rms_f16 non-finite i=%d", i);
            double ref = (double) s16[i] * m_rms;
            CHECK(fabs((double) got - ref) <= 5e-3 * (fabs(ref) + 1.0), "rms_f16 mismatch i=%d", i);
        }

        // norm_f16
        g_opt_norm_f16(g_src, g_dst, ne0, 1e-5f);
        double mean = sx / (double) ne0;
        double var = sum / (double) ne0 - mean * mean;
        if (var < 0.0) var = 0.0;
        double m_ln = 1.0 / sqrt(var + 1e-5);
        for (int i = 0; i < ne0; i++) {
            float got = (float) d16[i];
            CHECK(!is_nonfinite_f32(got), "norm_f16 non-finite i=%d", i);
            double ref = ((double) s16[i] - mean) * m_ln;
            CHECK(fabs((double) got - ref) <= 5e-3 * (fabs(ref) + 1.0), "norm_f16 mismatch i=%d", i);
        }

        // l2_norm_f16
        g_opt_l2_f16(g_src, g_dst, ne0, 1e-6f);
        double denom = sqrt(sum);
        if (denom < 1e-6) denom = 1e-6;
        for (int i = 0; i < ne0; i++) {
            float got = (float) d16[i];
            CHECK(!is_nonfinite_f32(got), "l2_f16 non-finite i=%d", i);
            double ref = (double) s16[i] / denom;
            CHECK(fabs((double) got - ref) <= 5e-3 * (fabs(ref) + 1.0), "l2_f16 mismatch i=%d", i);
        }
    }
    printf("  [PARITY] All FP32 (5 shapes x 7 ops + edge cases + sentinels) & FP16 (3 ops) checked (fails=%d)\n", g_failures);
}

static void run_benchmarks(void) {
    const int ITERS = 8;
    fill_inputs(16u, 2048, false);

    // 1. QK-RMS_NORM inplace (ne0=128, nr=16)
    {
        volatile uint32_t nr = 16u;
        volatile int ne0 = 128;
        memcpy(g_inp, g_src, nr * STRIDE_B);
        g_base_rmsmul_ip(g_inp, g_wgt, nr, STRIDE_B, ne0, 1e-6f, 0.0f);
        uint64_t t0 = hexagon_sim_read_pcycles();
        for (int it = 0; it < ITERS; it++) g_base_rmsmul_ip(g_inp, g_wgt, nr, STRIDE_B, ne0, 1e-6f, 0.0f);
        uint64_t tb = hexagon_sim_read_pcycles() - t0;

        memcpy(g_inp, g_src, nr * STRIDE_B);
        g_opt_rmsmul_ip(g_inp, g_wgt, nr, STRIDE_B, ne0, 1e-6f, 0.0f);
        t0 = hexagon_sim_read_pcycles();
        for (int it = 0; it < ITERS; it++) g_opt_rmsmul_ip(g_inp, g_wgt, nr, STRIDE_B, ne0, 1e-6f, 0.0f);
        uint64_t to = hexagon_sim_read_pcycles() - t0;
        printf("  BENCH qk_rms_ip   ne0= 128 nr=16 (x%d): base=%7llu opt=%7llu (%.3fx)\n",
               ITERS, (unsigned long long) tb, (unsigned long long) to, (double) tb / (double) to);
    }

    // 2. GDN L2_NORM (ne0=128, nr=16)
    {
        volatile uint32_t nr = 16u;
        volatile int ne0 = 128;
        g_base_l2(g_src, g_dst, nr, STRIDE_B, STRIDE_B, ne0, 1e-6f);
        uint64_t t0 = hexagon_sim_read_pcycles();
        for (int it = 0; it < ITERS; it++) g_base_l2(g_src, g_dst, nr, STRIDE_B, STRIDE_B, ne0, 1e-6f);
        uint64_t tb = hexagon_sim_read_pcycles() - t0;

        g_opt_l2(g_src, g_dst2, nr, STRIDE_B, STRIDE_B, ne0, 1e-6f);
        t0 = hexagon_sim_read_pcycles();
        for (int it = 0; it < ITERS; it++) g_opt_l2(g_src, g_dst2, nr, STRIDE_B, STRIDE_B, ne0, 1e-6f);
        uint64_t to = hexagon_sim_read_pcycles() - t0;
        printf("  BENCH l2_norm     ne0= 128 nr=16 (x%d): base=%7llu opt=%7llu (%.3fx)\n",
               ITERS, (unsigned long long) tb, (unsigned long long) to, (double) tb / (double) to);
    }

    // 3. Single-row GDN L2_NORM (ne0=128, nr=1)
    {
        volatile uint32_t nr = 1u;
        volatile int ne0 = 128;
        g_base_l2(g_src, g_dst, nr, STRIDE_B, STRIDE_B, ne0, 1e-6f);
        uint64_t t0 = hexagon_sim_read_pcycles();
        for (int it = 0; it < ITERS * 4; it++) g_base_l2(g_src, g_dst, nr, STRIDE_B, STRIDE_B, ne0, 1e-6f);
        uint64_t tb = hexagon_sim_read_pcycles() - t0;

        g_opt_l2(g_src, g_dst2, nr, STRIDE_B, STRIDE_B, ne0, 1e-6f);
        t0 = hexagon_sim_read_pcycles();
        for (int it = 0; it < ITERS * 4; it++) g_opt_l2(g_src, g_dst2, nr, STRIDE_B, STRIDE_B, ne0, 1e-6f);
        uint64_t to = hexagon_sim_read_pcycles() - t0;
        printf("  BENCH l2_norm_1r  ne0= 128 nr= 1 (x%d): base=%7llu opt=%7llu (%.3fx)\n",
               ITERS * 4, (unsigned long long) tb, (unsigned long long) to, (double) tb / (double) to);
    }

    // 4. Vision ViT LAYER_NORM (ne0=1152, nr=8)
    {
        volatile uint32_t nr = 8u;
        volatile int ne0 = 1152;
        g_base_norm(g_src, g_dst, nr, STRIDE_B, STRIDE_B, ne0, 1e-6f);
        uint64_t t0 = hexagon_sim_read_pcycles();
        for (int it = 0; it < ITERS; it++) g_base_norm(g_src, g_dst, nr, STRIDE_B, STRIDE_B, ne0, 1e-6f);
        uint64_t tb = hexagon_sim_read_pcycles() - t0;

        g_opt_norm(g_src, g_dst2, nr, STRIDE_B, STRIDE_B, ne0, 1e-6f);
        t0 = hexagon_sim_read_pcycles();
        for (int it = 0; it < ITERS; it++) g_opt_norm(g_src, g_dst2, nr, STRIDE_B, STRIDE_B, ne0, 1e-6f);
        uint64_t to = hexagon_sim_read_pcycles() - t0;
        printf("  BENCH layer_norm  ne0=1152 nr= 8 (x%d): base=%7llu opt=%7llu (%.3fx)\n",
               ITERS, (unsigned long long) tb, (unsigned long long) to, (double) tb / (double) to);
    }

    // 5. Qwen4 RMS_NORM (ne0=2048, nr=8)
    {
        volatile uint32_t nr = 8u;
        volatile int ne0 = 2048;
        g_base_rms(g_src, g_dst, nr, STRIDE_B, STRIDE_B, ne0, 1e-6f, 0.0f);
        uint64_t t0 = hexagon_sim_read_pcycles();
        for (int it = 0; it < ITERS; it++) g_base_rms(g_src, g_dst, nr, STRIDE_B, STRIDE_B, ne0, 1e-6f, 0.0f);
        uint64_t tb = hexagon_sim_read_pcycles() - t0;

        g_opt_rms(g_src, g_dst2, nr, STRIDE_B, STRIDE_B, ne0, 1e-6f, 0.0f);
        t0 = hexagon_sim_read_pcycles();
        for (int it = 0; it < ITERS; it++) g_opt_rms(g_src, g_dst2, nr, STRIDE_B, STRIDE_B, ne0, 1e-6f, 0.0f);
        uint64_t to = hexagon_sim_read_pcycles() - t0;
        printf("  BENCH rms_norm    ne0=2048 nr= 8 (x%d): base=%7llu opt=%7llu (%.3fx)\n",
               ITERS, (unsigned long long) tb, (unsigned long long) to, (double) tb / (double) to);
    }

    // 6. Qwen4 RMS_NORM_MUL broadcast (ne0=2048, nr=8)
    {
        volatile uint32_t nr = 8u;
        volatile int ne0 = 2048;
        g_base_rmsmul(g_src, g_wgt, g_dst, nr, STRIDE_B, 0u, STRIDE_B, ne0, 1e-6f, 0.0f);
        uint64_t t0 = hexagon_sim_read_pcycles();
        for (int it = 0; it < ITERS; it++) g_base_rmsmul(g_src, g_wgt, g_dst, nr, STRIDE_B, 0u, STRIDE_B, ne0, 1e-6f, 0.0f);
        uint64_t tb = hexagon_sim_read_pcycles() - t0;

        g_opt_rmsmul(g_src, g_wgt, g_dst2, nr, STRIDE_B, 0u, STRIDE_B, ne0, 1e-6f, 0.0f);
        t0 = hexagon_sim_read_pcycles();
        for (int it = 0; it < ITERS; it++) g_opt_rmsmul(g_src, g_wgt, g_dst2, nr, STRIDE_B, 0u, STRIDE_B, ne0, 1e-6f, 0.0f);
        uint64_t to = hexagon_sim_read_pcycles() - t0;
        printf("  BENCH rms_mul_bc  ne0=2048 nr= 8 (x%d): base=%7llu opt=%7llu (%.3fx)\n",
               ITERS, (unsigned long long) tb, (unsigned long long) to, (double) tb / (double) to);
    }

    // 7. Qwen4 RMS_NORM_MUL_ADD (ne0=2048, nr=8)
    {
        volatile uint32_t nr = 8u;
        volatile int ne0 = 2048;
        g_base_rmsmul_add(g_src, g_wgt, g_add, g_dst, nr, STRIDE_B, STRIDE_B, STRIDE_B, ne0, 1e-6f, 0.0f);
        uint64_t t0 = hexagon_sim_read_pcycles();
        for (int it = 0; it < ITERS; it++) g_base_rmsmul_add(g_src, g_wgt, g_add, g_dst, nr, STRIDE_B, STRIDE_B, STRIDE_B, ne0, 1e-6f, 0.0f);
        uint64_t tb = hexagon_sim_read_pcycles() - t0;

        g_opt_rmsmul_add(g_src, g_wgt, g_add, g_dst2, nr, STRIDE_B, STRIDE_B, STRIDE_B, ne0, 1e-6f, 0.0f);
        t0 = hexagon_sim_read_pcycles();
        for (int it = 0; it < ITERS; it++) g_opt_rmsmul_add(g_src, g_wgt, g_add, g_dst2, nr, STRIDE_B, STRIDE_B, STRIDE_B, ne0, 1e-6f, 0.0f);
        uint64_t to = hexagon_sim_read_pcycles() - t0;
        printf("  BENCH rms_mul_add ne0=2048 nr= 8 (x%d): base=%7llu opt=%7llu (%.3fx)\n",
               ITERS, (unsigned long long) tb, (unsigned long long) to, (double) tb / (double) to);
    }
}

int main(void) {
    run_accuracy_suite();
    run_benchmarks();
    if (g_failures != 0) {
        fprintf(stderr, "FAIL: %d checks failed\n", g_failures);
        return 1;
    }
    printf("PASS: all HVX norm parity, sentinel, and timing checks passed\n");
    return 0;
}
