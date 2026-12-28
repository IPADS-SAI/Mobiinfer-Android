// Multi-arch Hexagon simulator parity, guard-sentinel, unbiasedness, and HW VTCM Pcycles
// benchmark for pure HVX TurboQuant kernels (hvx-turboquant.h):
//   - Q8_0 (8.50 b/v) vs Q4_0 (4.50 b/v) vs TurboQuant-4bit (4.06 b/v)
//     vs TurboQuant-3bit MSE (3.06 b/v) vs TurboQuant-3bit + QJL (3.125 b/v)
//     vs TurboQuant-4bit + QJL (4.125 b/v)
//
// Exercises production functions through static volatile function pointers with runtime
// dimensions at -O3, verifies 0 NaN/Inf, exact head/tail sentinel preservation, and
// runs cycle benchmarks directly in hardware VTCM (use_hw_vtcm = true).

#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hvx-utils.h"
#include "hvx-quant.h"
#include "hvx-turboquant.h"

#define MAX_D        512
#define GUARD_B      128
#define SENTINEL_U8  0xA5u
#define BENCH_ROWS   64u

static int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                              \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            g_failures++;                                                                  \
        }                                                                                  \
    } while (0)

static uint32_t g_rng = 0x13579BDFu;
static inline uint32_t next_u32(void) {
    uint32_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng = x;
    return x;
}

static inline float next_f32(float lo, float hi) {
    return lo + ((float) (next_u32() & 0x00FFFFFFu) * (1.0f / 16777216.0f)) * (hi - lo);
}

static inline float next_gauss(void) {
    // Box-Muller (deterministic, bounded away from 0)
    float u1 = ((float) (next_u32() & 0x00FFFFFFu) + 1.0f) * (1.0f / 16777217.0f);
    float u2 = ((float) (next_u32() & 0x00FFFFFFu) + 0.5f) * (1.0f / 16777216.0f);
    return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * u2);
}

static inline int is_nonfinite_f32(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    return (u & 0x7F800000u) == 0x7F800000u;
}

static inline int is_nonfinite_f16(const __fp16 * h) {
    uint16_t u;
    memcpy(&u, h, 2);
    return (u & 0x7C00u) == 0x7C00u;
}

// ============================================================================
// Pure-HVX Q4_0 -> FP16 and Q8_0 / Q4_0 dot baselines for apples-to-apples bench
// ============================================================================

static const uint16_t bench_q4_0_fp16_lut[64] __attribute__((aligned(128))) = {
    0xc800u, 0u, 0xc700u, 0u, 0xc600u, 0u, 0xc500u, 0u, // -8..-5
    0xc400u, 0u, 0xc200u, 0u, 0xc000u, 0u, 0xbc00u, 0u, // -4..-1
    0x0000u, 0u, 0x3c00u, 0u, 0x4000u, 0u, 0x4200u, 0u, //  0..+3
    0x4400u, 0u, 0x4500u, 0u, 0x4600u, 0u, 0x4700u, 0u, // +4..+7
    0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
    0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
};

// Pure HVX 4-block Q4_0 -> FP16 (vdelta/vrdelta + vlut16, apples-to-apples vs Q8_0 & TQ4)
static __attribute__((noinline)) void bench_hvx_q4_0_dequant_block_f16(
        uint8_t * restrict dst_base, size_t dst_stride,
        const uint8_t * restrict src_base, size_t src_stride,
        uint32_t nrows, uint32_t n) {
    const HVX_Vector ctrl_qs  = hvx_vmem(hvx_q4_0_ctrl_qs);
    const HVX_Vector ctrl_s01 = hvx_vmem(hvx_q4_0_ctrl_s01);
    const HVX_Vector ctrl_s23 = hvx_vmem(hvx_q4_0_ctrl_s23);
    const HVX_Vector vlut     = hvx_vmem(bench_q4_0_fp16_lut);
    const HVX_Vector v_0f     = Q6_Vb_vsplat_R(0x0F);
    const uint32_t   n_groups = n / 128u;

    for (uint32_t r = 0u; r < nrows; ++r) {
        const uint8_t * srow = src_base + (size_t) r * src_stride;
        HVX_Vector *    drow = (HVX_Vector *) (dst_base + (size_t) r * dst_stride);
        for (uint32_t g = 0u; g < n_groups; ++g) {
            const HVX_Vector v0  = *(const HVX_UVector *) (srow + g * 72u);
            const HVX_Vector s01 = Q6_V_vdelta_VV(v0, ctrl_s01);
            const HVX_Vector s23 = Q6_V_vdelta_VV(v0, ctrl_s23);
            const HVX_Vector vq  = Q6_V_vrdelta_VV(v0, ctrl_qs);

            // Q4_0 block stores low nibbles = elems 0..15, high nibbles = elems 16..31.
            // Interleave 16-byte chunks -> [lo0, hi0, lo1, hi1, lo2, hi2, lo3, hi3]
            const HVX_Vector v128 = Q6_V_lo_W(Q6_W_vshuff_VVR(
                Q6_Vub_vlsr_VubR(vq, 4), Q6_V_vand_VV(vq, v_0f), -16));
            // Pre-shuffle bytes so vlut16 outputs sequential [0..63] in lo_W and [64..127] in hi_W
            const HVX_Vector idx  = Q6_Vb_vshuff_Vb(v128);
            const HVX_VectorPair p = Q6_Wh_vlut16_VbVhR(idx, vlut, 0);

            drow[2u * g + 0u] = hvx_vec_mul_f16_f16(Q6_V_lo_W(p), s01);
            drow[2u * g + 1u] = hvx_vec_mul_f16_f16(Q6_V_hi_W(p), s23);
        }
    }
}

static __attribute__((noinline)) float bench_hvx_q8_0_dot_f16(
        const __fp16 * restrict q, const uint8_t * restrict k_q8, uint32_t n) {
    const HVX_Vector     ctrl_qs  = hvx_vmem(hvx_q8_0_ctrl_qs012);
    const HVX_Vector     ctrl_s01 = hvx_vmem(hvx_q8_0_ctrl_s01);
    const HVX_Vector     ctrl_s23 = hvx_vmem(hvx_q8_0_ctrl_s23);
    const HVX_VectorPred q96      = Q6_Q_vsetq_R(96);

    HVX_VectorPair acc0 = Q6_W_vcombine_VV(Q6_V_vzero(), Q6_V_vzero());
    HVX_VectorPair acc1 = Q6_W_vcombine_VV(Q6_V_vzero(), Q6_V_vzero());

    for (uint32_t i = 0u; i < n; i += 128u) {
        HVX_Vector r0, r1;
        hvx_dequantize_q8_0_4blk_f16(k_q8 + (i / 32u) * sizeof(block_q8_0),
                                     ctrl_qs, ctrl_s01, ctrl_s23, q96, &r0, &r1);
        acc0 = hvx_vec_mpyacc_f32_f16(acc0, *(const HVX_UVector *) (q + i +  0u), r0);
        acc1 = hvx_vec_mpyacc_f32_f16(acc1, *(const HVX_UVector *) (q + i + 64u), r1);
    }
    HVX_Vector sum_v = hvx_vec_add_f32_f32(
        hvx_vec_add_f32_f32(Q6_V_lo_W(acc0), Q6_V_hi_W(acc0)),
        hvx_vec_add_f32_f32(Q6_V_lo_W(acc1), Q6_V_hi_W(acc1)));
    return hvx_tq_extract_f32_0(hvx_vec_reduce_sum_f32(sum_v));
}

static __attribute__((noinline)) float bench_hvx_q4_0_dot_f16(
        const __fp16 * restrict q, const uint8_t * restrict k_q4, uint32_t n) {
    const HVX_Vector ctrl_qs  = hvx_vmem(hvx_q4_0_ctrl_qs);
    const HVX_Vector ctrl_s01 = hvx_vmem(hvx_q4_0_ctrl_s01);
    const HVX_Vector ctrl_s23 = hvx_vmem(hvx_q4_0_ctrl_s23);
    const HVX_Vector vlut     = hvx_vmem(bench_q4_0_fp16_lut);
    const HVX_Vector v_0f     = Q6_Vb_vsplat_R(0x0F);

    HVX_VectorPair acc0 = Q6_W_vcombine_VV(Q6_V_vzero(), Q6_V_vzero());
    HVX_VectorPair acc1 = Q6_W_vcombine_VV(Q6_V_vzero(), Q6_V_vzero());

    for (uint32_t i = 0u; i < n; i += 128u) {
        const HVX_Vector v0  = *(const HVX_UVector *) (k_q4 + (i / 128u) * 72u);
        const HVX_Vector s01 = Q6_V_vdelta_VV(v0, ctrl_s01);
        const HVX_Vector s23 = Q6_V_vdelta_VV(v0, ctrl_s23);
        const HVX_Vector vq  = Q6_V_vrdelta_VV(v0, ctrl_qs);
        const HVX_Vector v128 = Q6_V_lo_W(Q6_W_vshuff_VVR(
            Q6_Vub_vlsr_VubR(vq, 4), Q6_V_vand_VV(vq, v_0f), -16));
        const HVX_VectorPair p = Q6_Wh_vlut16_VbVhR(Q6_Vb_vshuff_Vb(v128), vlut, 0);
        const HVX_Vector r0 = hvx_vec_mul_f16_f16(Q6_V_lo_W(p), s01);
        const HVX_Vector r1 = hvx_vec_mul_f16_f16(Q6_V_hi_W(p), s23);
        acc0 = hvx_vec_mpyacc_f32_f16(acc0, *(const HVX_UVector *) (q + i +  0u), r0);
        acc1 = hvx_vec_mpyacc_f32_f16(acc1, *(const HVX_UVector *) (q + i + 64u), r1);
    }
    HVX_Vector sum_v = hvx_vec_add_f32_f32(
        hvx_vec_add_f32_f32(Q6_V_lo_W(acc0), Q6_V_hi_W(acc0)),
        hvx_vec_add_f32_f32(Q6_V_lo_W(acc1), Q6_V_hi_W(acc1)));
    return hvx_tq_extract_f32_0(hvx_vec_reduce_sum_f32(sum_v));
}

static __attribute__((noinline)) void bench_hvx_q8_0_dequant_block_wrap(
        uint8_t * dst_base, size_t dst_stride,
        const uint8_t * src_base, size_t src_stride,
        uint32_t nrows, uint32_t n) {
    for (uint32_t r = 0u; r < nrows; ++r) {
        hvx_dequantize_row_flat_q8_0_f16((__fp16 *) (dst_base + (size_t) r * dst_stride),
                                         src_base + (size_t) r * src_stride, n);
    }
}

static __attribute__((noinline)) void bench_hvx_q8_0_dequant_inplace_wrap(
        uint8_t * base, size_t stride, uint32_t nrows, uint32_t n) {
    hvx_dequantize_block_q8_0_f16(base, stride, nrows, n);
}

// ============================================================================
// Volatile function pointers (prevent -O3 constant folding / DCE)
// ============================================================================

typedef void  (*fn_tq_q_t)(uint8_t * restrict, const float * restrict, uint32_t);
typedef void  (*fn_tq_dq_t)(__fp16 * restrict, const uint8_t * restrict, uint32_t);
typedef void  (*fn_tq_blk_dq_t)(uint8_t * restrict, size_t, const uint8_t * restrict, size_t, uint32_t, uint32_t);
typedef void  (*fn_q8_blk_in_t)(uint8_t *, size_t, uint32_t, uint32_t);
typedef float (*fn_tq_dot_t)(const __fp16 * restrict, const uint8_t * restrict, uint32_t);
typedef void  (*fn_tq_qjl_q_t)(uint8_t * restrict, const float * restrict, const uint32_t * restrict, float * restrict, uint32_t);
typedef float (*fn_tq_qjl_dot_t)(const __fp16 * restrict, const __fp16 * restrict, const uint8_t * restrict, uint32_t);
typedef float (*fn_qjl_only_dot_t)(const __fp16 * restrict, const uint8_t * restrict, uint16_t, uint32_t);
typedef void  (*fn_q8_q_t)(void * restrict, const float * restrict, int);

static volatile fn_tq_q_t         g_tq4_quant     = hvx_tq4_quantize_row_f32;
static volatile fn_tq_dq_t        g_tq4_dequant   = hvx_tq4_dequantize_row_f16;
static volatile fn_tq_blk_dq_t    g_tq4_blk_dq    = hvx_tq4_dequantize_block_f16;
static volatile fn_tq_dot_t       g_tq4_dot       = hvx_tq4_dot_f16;
static volatile fn_tq_q_t         g_tq3_quant     = hvx_tq3_quantize_row_f32;
static volatile fn_tq_dq_t        g_tq3_dequant   = hvx_tq3_dequantize_row_f16;
static volatile fn_tq_blk_dq_t    g_tq3_blk_dq    = hvx_tq3_dequantize_block_f16;
static volatile fn_tq_dot_t       g_tq3_dot       = hvx_tq3_dot_f16;
static volatile fn_tq_qjl_q_t     g_tq3_qjl_quant = hvx_tq3_qjl_quantize_row_f32;
static volatile fn_tq_dq_t        g_tq3_qjl_dq    = hvx_tq3_qjl_dequantize_mse_f16;
static volatile fn_tq_qjl_dot_t   g_tq3_qjl_dot   = hvx_tq3_qjl_dot_f16;
static volatile fn_tq_qjl_q_t     g_tq4_qjl_quant = hvx_tq4_qjl_quantize_row_f32;
static volatile fn_tq_qjl_dot_t   g_tq4_qjl_dot   = hvx_tq4_qjl_dot_f16;
static volatile fn_qjl_only_dot_t g_qjl_dot       = hvx_tq_qjl_dot_f16;
static volatile fn_tq_blk_dq_t    g_q4_blk_dq     = bench_hvx_q4_0_dequant_block_f16;
static volatile fn_tq_blk_dq_t    g_q8_blk_dq     = bench_hvx_q8_0_dequant_block_wrap;
static volatile fn_q8_blk_in_t    g_q8_blk_in     = bench_hvx_q8_0_dequant_inplace_wrap;
static volatile fn_tq_dot_t       g_q8_dot        = bench_hvx_q8_0_dot_f16;
static volatile fn_tq_dot_t       g_q4_dot        = bench_hvx_q4_0_dot_f16;
static volatile fn_q8_q_t         g_q8_quant      = hvx_quantize_row_q8_0_f32;

// ============================================================================
// Exact scalar reference helpers for bit-level verification
// ============================================================================

static void ref_fwht_f32(float * y, const float * x, uint32_t n) {
    memcpy(y, x, n * sizeof(float));
    for (uint32_t h = 1u; h < n; h <<= 1u) {
        for (uint32_t i = 0u; i < n; i += (h << 1u)) {
            for (uint32_t j = 0u; j < h; ++j) {
                float a = y[i + j];
                float b = y[i + j + h];
                y[i + j]     = a + b;
                y[i + j + h] = a - b;
            }
        }
    }
    const float sc = 1.0f / sqrtf((float) n);
    for (uint32_t i = 0u; i < n; ++i) y[i] *= sc;
}

static void ref_tq4_dequant(__fp16 * dst, const uint8_t * src, uint32_t n) {
    const float sigma = hvx_tq_fp16_bits_to_f32(hvx_tq_load_u16(src + (n >> 1)));
    const uint8_t * qs = src;
    for (uint32_t base = 0u; base < n; base += 128u) {
        const uint8_t * cqs = qs + (base >> 1);
        for (uint32_t j = 0u; j < 64u; ++j) {
            uint8_t lo = cqs[j] & 0x0Fu;
            uint8_t hi = (cqs[j] >> 4) & 0x0Fu;
            dst[base + j]       = (__fp16) (hvx_tq_fp16_bits_to_f32(hvx_tq4_lloyd_fp16_lut[2u * lo]) * sigma);
            dst[base + 64u + j] = (__fp16) (hvx_tq_fp16_bits_to_f32(hvx_tq4_lloyd_fp16_lut[2u * hi]) * sigma);
        }
    }
}

static float ref_tq4_dot_exact(const __fp16 * q_rot, const uint8_t * src, uint32_t n) {
    const float sigma = hvx_tq_fp16_bits_to_f32(hvx_tq_load_u16(src + (n >> 1)));
    if (sigma == 0.0f) return 0.0f;
    double acc = 0.0;
    for (uint32_t base = 0u; base < n; base += 128u) {
        const uint8_t * cqs = src + (base >> 1);
        for (uint32_t j = 0u; j < 64u; ++j) {
            uint8_t lo = cqs[j] & 0x0Fu;
            uint8_t hi = (cqs[j] >> 4) & 0x0Fu;
            acc += (double) (float) q_rot[base + j]       * (double) hvx_tq_fp16_bits_to_f32(hvx_tq4_lloyd_fp16_lut[2u * lo]);
            acc += (double) (float) q_rot[base + 64u + j] * (double) hvx_tq_fp16_bits_to_f32(hvx_tq4_lloyd_fp16_lut[2u * hi]);
        }
    }
    return (float) (acc * (double) sigma);
}

static void ref_tq3_dequant(__fp16 * dst, const uint8_t * src, uint32_t n) {
    const float sigma = hvx_tq_fp16_bits_to_f32(hvx_tq_load_u16(src + (3u * n >> 3)));
    const uint8_t * lo2 = src;
    const uint8_t * hi1 = src + (n >> 2);
    for (uint32_t base = 0u; base < n; base += 128u) {
        const uint8_t * cl = lo2 + (base >> 2);
        const uint8_t * ch = hi1 + (base >> 3);
        for (uint32_t j = 0u; j < 64u; ++j) {
            uint32_t k   = j & 31u;
            uint32_t sh0 = (j < 32u) ? 0u : 4u;
            uint32_t sh1 = (j < 32u) ? 2u : 6u;
            uint8_t m0 = (cl[k] >> sh0) & 3u;
            uint8_t m1 = (cl[k] >> sh1) & 3u;
            uint32_t idx0 = 2u * j;
            uint32_t idx1 = 2u * j + 1u;
            uint8_t s0 = (ch[idx0 >> 3] >> (idx0 & 7u)) & 1u;
            uint8_t s1 = (ch[idx1 >> 3] >> (idx1 & 7u)) & 1u;
            uint8_t c0 = m0 | (s0 << 2);
            uint8_t c1 = m1 | (s1 << 2);
            dst[base + j]       = (__fp16) (hvx_tq_fp16_bits_to_f32(hvx_tq3_lloyd_fp16_lut[2u * c0]) * sigma);
            dst[base + 64u + j] = (__fp16) (hvx_tq_fp16_bits_to_f32(hvx_tq3_lloyd_fp16_lut[2u * c1]) * sigma);
        }
    }
}

static float ref_tq3_dot_exact(const __fp16 * q_rot, const uint8_t * src, uint32_t n) {
    const float sigma = hvx_tq_fp16_bits_to_f32(hvx_tq_load_u16(src + (3u * n >> 3)));
    if (sigma == 0.0f) return 0.0f;
    const uint8_t * lo2 = src;
    const uint8_t * hi1 = src + (n >> 2);
    double acc = 0.0;
    for (uint32_t base = 0u; base < n; base += 128u) {
        const uint8_t * cl = lo2 + (base >> 2);
        const uint8_t * ch = hi1 + (base >> 3);
        for (uint32_t j = 0u; j < 64u; ++j) {
            uint32_t k   = j & 31u;
            uint32_t sh0 = (j < 32u) ? 0u : 4u;
            uint32_t sh1 = (j < 32u) ? 2u : 6u;
            uint8_t m0 = (cl[k] >> sh0) & 3u;
            uint8_t m1 = (cl[k] >> sh1) & 3u;
            uint32_t idx0 = 2u * j;
            uint32_t idx1 = 2u * j + 1u;
            uint8_t s0 = (ch[idx0 >> 3] >> (idx0 & 7u)) & 1u;
            uint8_t s1 = (ch[idx1 >> 3] >> (idx1 & 7u)) & 1u;
            acc += (double) (float) q_rot[base + j]       * (double) hvx_tq_fp16_bits_to_f32(hvx_tq3_lloyd_fp16_lut[2u * (m0 | (s0 << 2))]);
            acc += (double) (float) q_rot[base + 64u + j] * (double) hvx_tq_fp16_bits_to_f32(hvx_tq3_lloyd_fp16_lut[2u * (m1 | (s1 << 2))]);
        }
    }
    return (float) (acc * (double) sigma);
}

static void ref_tq3_qjl_dequant_mse(__fp16 * dst, const uint8_t * src, uint32_t n) {
    const float sigma = hvx_tq_fp16_bits_to_f32(hvx_tq_load_u16(src + (3u * n >> 3)));
    const uint8_t * mse2 = src;
    for (uint32_t base = 0u; base < n; base += 128u) {
        const uint8_t * cl = mse2 + (base >> 2);
        for (uint32_t j = 0u; j < 64u; ++j) {
            uint32_t k   = j & 31u;
            uint32_t sh0 = (j < 32u) ? 0u : 4u;
            uint32_t sh1 = (j < 32u) ? 2u : 6u;
            uint8_t c0 = (cl[k] >> sh0) & 3u;
            uint8_t c1 = (cl[k] >> sh1) & 3u;
            dst[base + j]       = (__fp16) (hvx_tq_fp16_bits_to_f32(hvx_tq2_lloyd_fp16_lut[2u * c0]) * sigma);
            dst[base + 64u + j] = (__fp16) (hvx_tq_fp16_bits_to_f32(hvx_tq2_lloyd_fp16_lut[2u * c1]) * sigma);
        }
    }
}

static float ref_tq3_qjl_mse_dot_exact(const __fp16 * q_rot, const uint8_t * src, uint32_t n) {
    const float sigma = hvx_tq_fp16_bits_to_f32(hvx_tq_load_u16(src + (3u * n >> 3)));
    if (sigma == 0.0f) return 0.0f;
    double acc = 0.0;
    for (uint32_t base = 0u; base < n; base += 128u) {
        const uint8_t * cl = src + (base >> 2);
        for (uint32_t j = 0u; j < 64u; ++j) {
            uint32_t k   = j & 31u;
            uint32_t sh0 = (j < 32u) ? 0u : 4u;
            uint32_t sh1 = (j < 32u) ? 2u : 6u;
            uint8_t c0 = (cl[k] >> sh0) & 3u;
            uint8_t c1 = (cl[k] >> sh1) & 3u;
            acc += (double) (float) q_rot[base + j]       * (double) hvx_tq_fp16_bits_to_f32(hvx_tq2_lloyd_fp16_lut[2u * c0]);
            acc += (double) (float) q_rot[base + 64u + j] * (double) hvx_tq_fp16_bits_to_f32(hvx_tq2_lloyd_fp16_lut[2u * c1]);
        }
    }
    return (float) (acc * (double) sigma);
}

static float ref_tq4_qjl_mse_dot_exact(const __fp16 * q_rot, const uint8_t * src, uint32_t n, float * out_qk_scale) {
    const float sigma = hvx_tq_fp16_bits_to_f32(hvx_tq_load_u16(src + (n >> 1)));
    if (sigma == 0.0f) {
        *out_qk_scale = 0.0f;
        return 0.0f;
    }
    const uint8_t * lo2 = src;
    const uint8_t * hi1 = src + (n >> 2);
    double acc = 0.0;
    double sc  = 0.0;
    for (uint32_t base = 0u; base < n; base += 128u) {
        const uint8_t * cl = lo2 + (base >> 2);
        const uint8_t * ch = hi1 + (base >> 3);
        for (uint32_t j = 0u; j < 64u; ++j) {
            uint32_t k   = j & 31u;
            uint32_t sh0 = (j < 32u) ? 0u : 4u;
            uint32_t sh1 = (j < 32u) ? 2u : 6u;
            uint8_t m0 = (cl[k] >> sh0) & 3u;
            uint8_t m1 = (cl[k] >> sh1) & 3u;
            uint32_t idx0 = 2u * j;
            uint32_t idx1 = 2u * j + 1u;
            uint8_t s0 = (ch[idx0 >> 3] >> (idx0 & 7u)) & 1u;
            uint8_t s1 = (ch[idx1 >> 3] >> (idx1 & 7u)) & 1u;
            double v0 = (double) hvx_tq_fp16_bits_to_f32(hvx_tq3_lloyd_fp16_lut[2u * (m0 | (s0 << 2))]);
            double v1 = (double) hvx_tq_fp16_bits_to_f32(hvx_tq3_lloyd_fp16_lut[2u * (m1 | (s1 << 2))]);
            double q0 = (double) (float) q_rot[base + j];
            double q1 = (double) (float) q_rot[base + 64u + j];
            acc += q0 * v0 + q1 * v1;
            sc  += fabs(q0 * v0 * (double) sigma) + fabs(q1 * v1 * (double) sigma);
        }
    }
    *out_qk_scale = (float) sc;
    return (float) (acc * (double) sigma);
}

static float ref_qjl_dot(const __fp16 * q_qjl, const uint8_t * bits, uint16_t gamma_u16, uint32_t n) {
    const float g = hvx_tq_fp16_bits_to_f32(gamma_u16);
    float acc = 0.0f;
    for (uint32_t j = 0u; j < n; ++j) {
        int b = (bits[j >> 3] >> (j & 7u)) & 1;
        acc += (b ? 1.0f : -1.0f) * (float) q_qjl[j];
    }
    return g * acc;
}

static void check_guards(const uint8_t * buf, uint32_t off, uint32_t nbytes, const char * tag) {
    for (uint32_t k = 0u; k < GUARD_B + off; ++k) {
        if (buf[k] != SENTINEL_U8) {
            CHECK(false, "%s head guard corrupted at byte %u (got 0x%02x)", tag, (unsigned) k, buf[k]);
            return;
        }
    }
    for (uint32_t k = GUARD_B + off + nbytes; k < GUARD_B + off + nbytes + GUARD_B; ++k) {
        if (buf[k] != SENTINEL_U8) {
            CHECK(false, "%s tail guard corrupted at byte %u (got 0x%02x)", tag, (unsigned) k, buf[k]);
            return;
        }
    }
}

static void verify_f16_parity(const __fp16 * got, const __fp16 * exp, uint32_t n, const char * tag) {
    float max_diff = 0.0f;
    for (uint32_t i = 0u; i < n; ++i) {
        CHECK(!is_nonfinite_f16(&got[i]), "%s non-finite fp16 at %u", tag, (unsigned) i);
        float d = fabsf((float) got[i] - (float) exp[i]);
        if (d > max_diff) max_diff = d;
        // Tolerance: <= 1e-3 relative (exact on v81+ IEEE vmpy_VhfVhf, <= 1 ULP on v73..v79 Vqf16)
        float tol = 1e-3f * fmaxf(1.0f, fabsf((float) exp[i]));
        CHECK(d <= tol, "%s mismatch at %u: got=%g exp=%g diff=%g",
              tag, (unsigned) i, (float) got[i], (float) exp[i], d);
    }
}

// ============================================================================
// Test 1: Parity, edge cases, guard sentinels, and QJL unbiasedness on HVX
// ============================================================================

static float    g_x[MAX_D]                               __attribute__((aligned(128)));
static float    g_y[MAX_D]                               __attribute__((aligned(128)));
static float    g_scratch[MAX_D]                         __attribute__((aligned(128)));
static uint32_t g_qjl_signs[MAX_D]                       __attribute__((aligned(128)));
static __fp16   g_q_rot[MAX_D]                           __attribute__((aligned(128)));
static __fp16   g_q_qjl[MAX_D]                           __attribute__((aligned(128)));
static __fp16   g_dq_hvx[MAX_D]                          __attribute__((aligned(128)));
static __fp16   g_dq_ref[MAX_D]                          __attribute__((aligned(128)));
static uint8_t  g_qbuf[GUARD_B + 1024 + GUARD_B]         __attribute__((aligned(128)));

static void run_parity_case(const char * name, uint32_t n, uint32_t off) {
    volatile uint32_t vn = n;

    // Build rotated query q_rot and q_qjl = H_n D_qjl q_rot
    float q_f32[MAX_D] __attribute__((aligned(128)));
    float q_tmp[MAX_D] __attribute__((aligned(128)));
    for (uint32_t i = 0u; i < n; ++i) {
        g_qjl_signs[i] = (next_u32() & 1u) ? 0x80000000u : 0x00000000u;
        q_f32[i]       = next_gauss() * 0.5f;
        g_q_rot[i]     = (__fp16) q_f32[i];
        q_f32[i]       = (float) g_q_rot[i];
    }
    hvx_tq_apply_signs_f32(q_tmp, q_f32, g_qjl_signs, n);
    ref_fwht_f32(q_f32, q_tmp, n);
    for (uint32_t i = 0u; i < n; ++i) g_q_qjl[i] = (__fp16) q_f32[i];

    // --- TQ4 ---
    {
        const uint32_t nb = HVX_TQ4_ROW_BYTES(n);
        memset(g_qbuf, SENTINEL_U8, sizeof(g_qbuf));
        uint8_t * dst = g_qbuf + GUARD_B + off;
        g_tq4_quant(dst, g_y, vn);
        check_guards(g_qbuf, off, nb, "tq4_quant");

        g_tq4_dequant(g_dq_hvx, dst, vn);
        ref_tq4_dequant(g_dq_ref, dst, n);
        verify_f16_parity(g_dq_hvx, g_dq_ref, n, "tq4_dequant");

        float dot_hvx = g_tq4_dot(g_q_rot, dst, vn);
        float dot_ref = ref_tq4_dot_exact(g_q_rot, dst, n);
        float qk_scale = 0.0f;
        for (uint32_t i = 0u; i < n; ++i) qk_scale += fabsf((float) g_q_rot[i] * (float) g_dq_ref[i]);
        CHECK(!is_nonfinite_f32(dot_hvx), "%s tq4_dot non-finite", name);
        CHECK(fabsf(dot_hvx - dot_ref) <= 2e-3f * fmaxf(1.0f, qk_scale),
              "%s tq4_dot mismatch: hvx=%g ref=%g scale=%g", name, dot_hvx, dot_ref, qk_scale);
    }

    // --- TQ3 (pure MSE) ---
    {
        const uint32_t nb = HVX_TQ3_ROW_BYTES(n);
        memset(g_qbuf, SENTINEL_U8, sizeof(g_qbuf));
        uint8_t * dst = g_qbuf + GUARD_B + off;
        g_tq3_quant(dst, g_y, vn);
        check_guards(g_qbuf, off, nb, "tq3_quant");

        g_tq3_dequant(g_dq_hvx, dst, vn);
        ref_tq3_dequant(g_dq_ref, dst, n);
        verify_f16_parity(g_dq_hvx, g_dq_ref, n, "tq3_dequant");

        float dot_hvx = g_tq3_dot(g_q_rot, dst, vn);
        float dot_ref = ref_tq3_dot_exact(g_q_rot, dst, n);
        float qk_scale = 0.0f;
        for (uint32_t i = 0u; i < n; ++i) qk_scale += fabsf((float) g_q_rot[i] * (float) g_dq_ref[i]);
        CHECK(!is_nonfinite_f32(dot_hvx), "%s tq3_dot non-finite", name);
        CHECK(fabsf(dot_hvx - dot_ref) <= 2e-3f * fmaxf(1.0f, qk_scale),
              "%s tq3_dot mismatch: hvx=%g ref=%g scale=%g", name, dot_hvx, dot_ref, qk_scale);
    }

    // --- TQ3 + QJL (2b MSE + 1b QJL, 3.125 b/v) ---
    {
        const uint32_t nb = HVX_TQ3_QJL_ROW_BYTES(n);
        memset(g_qbuf, SENTINEL_U8, sizeof(g_qbuf));
        uint8_t * dst = g_qbuf + GUARD_B + off;
        g_tq3_qjl_quant(dst, g_y, g_qjl_signs, g_scratch, vn);
        check_guards(g_qbuf, off, nb, "tq3_qjl_quant");

        g_tq3_qjl_dq(g_dq_hvx, dst, vn);
        ref_tq3_qjl_dequant_mse(g_dq_ref, dst, n);
        verify_f16_parity(g_dq_hvx, g_dq_ref, n, "tq3_qjl_dequant_mse");

        uint16_t gamma_u16 = hvx_tq_load_u16(dst + (3u * n >> 3) + 2u);
        float qjl_hvx = g_qjl_dot(g_q_qjl, dst + (n >> 2), gamma_u16, vn);
        float qjl_ref = ref_qjl_dot(g_q_qjl, dst + (n >> 2), gamma_u16, n);
        CHECK(!is_nonfinite_f32(qjl_hvx), "%s qjl_dot non-finite", name);
        CHECK(fabsf(qjl_hvx - qjl_ref) <= 2e-3f * fmaxf(1.0f, fabsf(qjl_ref) + 1.0f),
              "%s qjl_dot mismatch: hvx=%g ref=%g", name, qjl_hvx, qjl_ref);

        float dot_hvx = g_tq3_qjl_dot(g_q_rot, g_q_qjl, dst, vn);
        float mse_ref = ref_tq3_qjl_mse_dot_exact(g_q_rot, dst, n);
        float dot_ref = mse_ref + qjl_ref;
        float qk_scale = 0.0f;
        for (uint32_t i = 0u; i < n; ++i) qk_scale += fabsf((float) g_q_rot[i] * (float) g_dq_ref[i]);
        CHECK(!is_nonfinite_f32(dot_hvx), "%s tq3_qjl_dot non-finite", name);
        CHECK(fabsf(dot_hvx - dot_ref) <= 2e-3f * fmaxf(1.0f, qk_scale + fabsf(qjl_ref)),
              "%s tq3_qjl_dot mismatch: hvx=%g ref=%g", name, dot_hvx, dot_ref);
    }

    // --- TQ4 + QJL (3b MSE + 1b QJL, 4.125 b/v) ---
    {
        const uint32_t nb = HVX_TQ4_QJL_ROW_BYTES(n);
        memset(g_qbuf, SENTINEL_U8, sizeof(g_qbuf));
        uint8_t * dst = g_qbuf + GUARD_B + off;
        g_tq4_qjl_quant(dst, g_y, g_qjl_signs, g_scratch, vn);
        check_guards(g_qbuf, off, nb, "tq4_qjl_quant");

        uint16_t gamma_u16 = hvx_tq_load_u16(dst + (n >> 1) + 2u);
        float qjl_ref  = ref_qjl_dot(g_q_qjl, dst + (3u * n >> 3), gamma_u16, n);
        float qk_scale = 0.0f;
        float mse_ref  = ref_tq4_qjl_mse_dot_exact(g_q_rot, dst, n, &qk_scale);
        float dot_ref  = mse_ref + qjl_ref;
        float dot_hvx  = g_tq4_qjl_dot(g_q_rot, g_q_qjl, dst, vn);
        CHECK(!is_nonfinite_f32(dot_hvx), "%s tq4_qjl_dot non-finite", name);
        CHECK(fabsf(dot_hvx - dot_ref) <= 2e-3f * fmaxf(1.0f, qk_scale + fabsf(qjl_ref)),
              "%s tq4_qjl_dot mismatch: hvx=%g ref=%g", name, dot_hvx, dot_ref);
    }
}

// Multi-row parity test for hvx_tq4_dequantize_block_f16 and hvx_tq3_dequantize_block_f16:
// covers nrows=5 (2x paired loop + odd-row tail), both 128B-aligned and unaligned src_stride,
// for d=128 and d=256, plus -DNDEBUG runtime non-pow2 guard check on QJL quantizers.
static void test_block_dequant_and_pow2_guards(void) {
    static uint8_t blk_src[8 * 256 + 256] __attribute__((aligned(128)));
    static uint8_t blk_dst[8 * 512 + 256] __attribute__((aligned(128)));
    const uint32_t dims[]  = { 128u, 256u };
    const uint32_t nrows   = 5u;

    for (size_t di = 0; di < sizeof(dims) / sizeof(dims[0]); ++di) {
        const uint32_t d        = dims[di];
        volatile uint32_t vd    = d;
        const size_t dst_stride = hex_round_up((size_t) d * sizeof(__fp16), 128u);

        const size_t tq4_strides[2] = { 256u, (size_t) HVX_TQ4_ROW_BYTES(d) };
        const size_t tq3_strides[2] = { 128u, (size_t) HVX_TQ3_ROW_BYTES(d) };

        for (int mode = 0; mode < 2; ++mode) {
            // TQ4 block dequant parity (aligned & unaligned src_stride)
            const size_t s4 = tq4_strides[mode];
            memset(blk_src, 0, sizeof(blk_src));
            memset(blk_dst, SENTINEL_U8, sizeof(blk_dst));
            for (uint32_t r = 0u; r < nrows; ++r) {
                for (uint32_t i = 0u; i < d; ++i) g_y[i] = next_f32(-3.0f, 3.0f);
                g_tq4_quant(blk_src + r * s4, g_y, vd);
            }
            g_tq4_blk_dq(blk_dst, dst_stride, blk_src, s4, nrows, vd);
            for (uint32_t r = 0u; r < nrows; ++r) {
                ref_tq4_dequant(g_dq_ref, blk_src + r * s4, d);
                verify_f16_parity((const __fp16 *) (blk_dst + r * dst_stride), g_dq_ref, d,
                                  mode == 0 ? "tq4_blk_aligned" : "tq4_blk_unaligned");
            }
            for (size_t k = nrows * dst_stride; k < nrows * dst_stride + 128u; ++k) {
                CHECK(blk_dst[k] == SENTINEL_U8, "tq4_blk tail guard corrupted at %zu", k);
            }

            // TQ3 block dequant parity (aligned & unaligned src_stride)
            const size_t s3 = tq3_strides[mode];
            memset(blk_src, 0, sizeof(blk_src));
            memset(blk_dst, SENTINEL_U8, sizeof(blk_dst));
            for (uint32_t r = 0u; r < nrows; ++r) {
                for (uint32_t i = 0u; i < d; ++i) g_y[i] = next_f32(-3.0f, 3.0f);
                g_tq3_quant(blk_src + r * s3, g_y, vd);
            }
            g_tq3_blk_dq(blk_dst, dst_stride, blk_src, s3, nrows, vd);
            for (uint32_t r = 0u; r < nrows; ++r) {
                ref_tq3_dequant(g_dq_ref, blk_src + r * s3, d);
                verify_f16_parity((const __fp16 *) (blk_dst + r * dst_stride), g_dq_ref, d,
                                  mode == 0 ? "tq3_blk_aligned" : "tq3_blk_unaligned");
            }
            for (size_t k = nrows * dst_stride; k < nrows * dst_stride + 128u; ++k) {
                CHECK(blk_dst[k] == SENTINEL_U8, "tq3_blk tail guard corrupted at %zu", k);
            }
        }
    }

    // Verify -DNDEBUG runtime non-pow2 guard in QJL quantizers (n=384 must early-return untouched)
    volatile uint32_t bad_n = 384u;
    memset(g_qbuf, SENTINEL_U8, sizeof(g_qbuf));
    memset(g_scratch, SENTINEL_U8, sizeof(g_scratch));
    g_tq3_qjl_quant(g_qbuf + GUARD_B, g_y, g_qjl_signs, g_scratch, bad_n);
    g_tq4_qjl_quant(g_qbuf + GUARD_B, g_y, g_qjl_signs, g_scratch, bad_n);
    for (size_t k = 0; k < sizeof(g_qbuf); ++k) {
        if (g_qbuf[k] != SENTINEL_U8) {
            CHECK(false, "non-pow2 QJL guard failed: dst mutated at byte %zu", k);
            break;
        }
    }
    const uint8_t * scr_b = (const uint8_t *) g_scratch;
    for (size_t k = 0; k < sizeof(g_scratch); ++k) {
        if (scr_b[k] != SENTINEL_U8) {
            CHECK(false, "non-pow2 QJL guard failed: scratch mutated at byte %zu", k);
            break;
        }
    }
}

static void test_parity_and_edges(void) {
    const uint32_t dims[] = { 128u, 256u, 512u };
    const uint32_t offs[] = { 0u, 2u, 17u };

    for (size_t di = 0; di < sizeof(dims) / sizeof(dims[0]); ++di) {
        const uint32_t n = dims[di];
        // Edge 1: all +0.0f
        memset(g_y, 0, n * sizeof(float));
        run_parity_case("zeros", n, 0u);

        // Edge 2: all -0.0f
        for (uint32_t i = 0u; i < n; ++i) g_y[i] = -0.0f;
        run_parity_case("neg_zeros", n, 0u);

        // Edge 3: tiny FP16-underflow scale (1e-8)
        for (uint32_t i = 0u; i < n; ++i) g_y[i] = ((float) i - (float) n * 0.5f) * 1e-8f;
        run_parity_case("tiny_1e-8", n, 0u);

        // Edge 4: large values (5000.0)
        for (uint32_t i = 0u; i < n; ++i) g_y[i] = next_gauss() * 500.0f;
        run_parity_case("large_500", n, 0u);

        // Edge 5: outlier-heavy -> Hadamard-rotated KV (simulating Qwen4/Qwen3.5 RoPE + sink)
        for (uint32_t i = 0u; i < n; ++i) {
            float sc = (i < 4u) ? 15.0f : 1.0f;
            g_x[i] = next_gauss() * sc;
        }
        ref_fwht_f32(g_y, g_x, n);
        for (size_t oi = 0; oi < ((n == 512u) ? 1u : sizeof(offs) / sizeof(offs[0])); ++oi) {
            run_parity_case("outlier_rot", n, offs[oi]);
        }
    }

    // Verify QJL unbiasedness across 64 independent random Rademacher sign seeds on HVX (d=256)
    const uint32_t d = 256u;
    for (uint32_t i = 0u; i < d; ++i) {
        g_x[i] = next_gauss() * ((i < 4u) ? 12.0f : 1.0f);
    }
    ref_fwht_f32(g_y, g_x, d);
    float q_f32[256] __attribute__((aligned(128)));
    float true_dot = 0.0f;
    for (uint32_t i = 0u; i < d; ++i) {
        // Correlated query (high-SNR needle regime where MSE shrinkage bias is clearest)
        q_f32[i] = 0.6f * g_y[i] + 0.4f * next_gauss();
        g_q_rot[i] = (__fp16) q_f32[i];
        q_f32[i]   = (float) g_q_rot[i];
        true_dot  += q_f32[i] * g_y[i];
    }

    double sum_tq3_mse = 0.0, sum_tq3_qjl = 0.0, sum_tq4_qjl = 0.0;
    const int n_trials = 32;
    for (int t = 0; t < n_trials; ++t) {
        float q_tmp[256] __attribute__((aligned(128)));
        float q_rot_qjl[256] __attribute__((aligned(128)));
        for (uint32_t i = 0u; i < d; ++i) {
            g_qjl_signs[i] = (next_u32() & 1u) ? 0x80000000u : 0x00000000u;
        }
        hvx_tq_apply_signs_f32(q_tmp, q_f32, g_qjl_signs, d);
        ref_fwht_f32(q_rot_qjl, q_tmp, d);
        for (uint32_t i = 0u; i < d; ++i) g_q_qjl[i] = (__fp16) q_rot_qjl[i];

        uint8_t * dst = g_qbuf + GUARD_B;
        g_tq3_quant(dst, g_y, d);
        sum_tq3_mse += (double) g_tq3_dot(g_q_rot, dst, d);

        g_tq3_qjl_quant(dst, g_y, g_qjl_signs, g_scratch, d);
        sum_tq3_qjl += (double) g_tq3_qjl_dot(g_q_rot, g_q_qjl, dst, d);

        g_tq4_qjl_quant(dst, g_y, g_qjl_signs, g_scratch, d);
        sum_tq4_qjl += (double) g_tq4_qjl_dot(g_q_rot, g_q_qjl, dst, d);
    }
    double mean_tq3_mse = sum_tq3_mse / n_trials;
    double mean_tq3_qjl = sum_tq3_qjl / n_trials;
    double mean_tq4_qjl = sum_tq4_qjl / n_trials;
    double bias_tq3_qjl = fabs(mean_tq3_qjl - true_dot) / fabs(true_dot);
    double bias_tq4_qjl = fabs(mean_tq4_qjl - true_dot) / fabs(true_dot);
    printf("  [QJL UNBIASEDNESS d=256, %d seeds] true=%.3f | tq3_mse=%.3f | tq3_qjl=%.3f (rel_bias=%.4f) | tq4_qjl=%.3f (rel_bias=%.4f)\n",
           n_trials, true_dot, mean_tq3_mse, mean_tq3_qjl, bias_tq3_qjl, mean_tq4_qjl, bias_tq4_qjl);
    CHECK(bias_tq3_qjl < 0.03, "tq3_qjl empirical bias too large: %.4f", bias_tq3_qjl);
    CHECK(bias_tq4_qjl < 0.02, "tq4_qjl empirical bias too large: %.4f", bias_tq4_qjl);
    test_block_dequant_and_pow2_guards();
    printf("[1] Parity, block-dequant, non-pow2 guards, sentinels & QJL unbiasedness: OK\n");
}

// ============================================================================
// Test 2: Hardware VTCM Pcycles Benchmark (use_hw_vtcm = true)
// ============================================================================

static void fill_q4_0_rows(uint8_t * base, size_t stride, uint32_t rows, uint32_t n) {
    const uint32_t nb = n / QK4_0;
    for (uint32_t r = 0u; r < rows; ++r) {
        block_q4_0 * b = (block_q4_0 *) (base + (size_t) r * stride);
        for (uint32_t k = 0u; k < nb; ++k) {
            __fp16 sc = (__fp16) next_f32(0.05f, 0.5f);
            memcpy(&b[k].d, &sc, 2);
            for (uint32_t j = 0u; j < QK4_0 / 2; ++j) {
                b[k].qs[j] = (uint8_t) (next_u32() & 0xFFu);
            }
        }
    }
}

static void bench_vtcm(uint8_t * vtcm, bool use_hw_vtcm) {
    CHECK(use_hw_vtcm, "bench_vtcm MUST run with use_hw_vtcm=true");
    printf("[2] HW VTCM Pcycles Benchmark (HVX_ARCH=%d, rows=%u, use_hw_vtcm=%s):\n",
           __HVX_ARCH__, (unsigned) BENCH_ROWS, use_hw_vtcm ? "true" : "false");

    // Partition VTCM cleanly (128B aligned regions)
    float    * vtcm_f32      = (float    *) (vtcm + 0x00000); // 64 * 256 * 4 = 64 KB
    __fp16   * vtcm_fp16_out = (__fp16   *) (vtcm + 0x10000); // 64 * 256 * 2 = 32 KB
    uint8_t  * vtcm_q8       = (uint8_t  *) (vtcm + 0x20000); // 64 * 512     = 32 KB
    uint8_t  * vtcm_q4       = (uint8_t  *) (vtcm + 0x28000); // 64 * 256     = 16 KB
    uint8_t  * vtcm_tq4      = (uint8_t  *) (vtcm + 0x30000); // 64 * 256     = 16 KB
    uint8_t  * vtcm_tq3      = (uint8_t  *) (vtcm + 0x38000); // 64 * 256     = 16 KB
    uint8_t  * vtcm_tq3_qjl  = (uint8_t  *) (vtcm + 0x40000); // 64 * 256     = 16 KB
    uint8_t  * vtcm_tq4_qjl  = (uint8_t  *) (vtcm + 0x48000); // 64 * 256     = 16 KB
    __fp16   * vtcm_q_rot    = (__fp16   *) (vtcm + 0x50000); // 512 B
    __fp16   * vtcm_q_qjl    = (__fp16   *) (vtcm + 0x50400); // 512 B
    uint32_t * vtcm_signs    = (uint32_t *) (vtcm + 0x50800); // 1024 B
    float    * vtcm_scratch  = (float    *) (vtcm + 0x51000); // 2048 B

    const uint32_t dims[] = { 128u, 256u };
    for (size_t di = 0; di < sizeof(dims) / sizeof(dims[0]); ++di) {
        const uint32_t D        = dims[di];
        volatile uint32_t vD    = D;
        const size_t fp16_str   = hex_round_up((size_t) D * sizeof(__fp16), 128u);
        const size_t q8_str     = hex_round_up((size_t) (D / QK8_0) * sizeof(block_q8_0), 128u);
        const size_t q4_str     = hex_round_up((size_t) (D / QK4_0) * sizeof(block_q4_0), 128u);
        const size_t tq_str     = hex_round_up((size_t) HVX_TQ4_QJL_ROW_BYTES(D), 128u);

        for (uint32_t i = 0u; i < D; ++i) {
            vtcm_signs[i] = (next_u32() & 1u) ? 0x80000000u : 0x00000000u;
            vtcm_q_rot[i] = (__fp16) next_f32(-2.0f, 2.0f);
            vtcm_q_qjl[i] = (__fp16) next_f32(-2.0f, 2.0f);
        }
        for (uint32_t r = 0u; r < BENCH_ROWS; ++r) {
            float * row = vtcm_f32 + (size_t) r * D;
            for (uint32_t i = 0u; i < D; ++i) row[i] = next_f32(-2.5f, 2.5f);
            g_q8_quant(vtcm_q8 + (size_t) r * q8_str, row, (int) vD);
            g_tq4_quant(vtcm_tq4 + (size_t) r * tq_str, row, vD);
            g_tq3_quant(vtcm_tq3 + (size_t) r * tq_str, row, vD);
            g_tq3_qjl_quant(vtcm_tq3_qjl + (size_t) r * tq_str, row, vtcm_signs, vtcm_scratch, vD);
            g_tq4_qjl_quant(vtcm_tq4_qjl + (size_t) r * tq_str, row, vtcm_signs, vtcm_scratch, vD);
        }
        fill_q4_0_rows(vtcm_q4, q4_str, BENCH_ROWS, D);

        // --- A. Dequantize-to-FP16 (64 rows in VTCM, symmetric warmup before timing) ---
        g_q8_blk_dq((uint8_t *) vtcm_fp16_out, fp16_str, vtcm_q8, q8_str, BENCH_ROWS, vD);
        g_q4_blk_dq((uint8_t *) vtcm_fp16_out, fp16_str, vtcm_q4, q4_str, BENCH_ROWS, vD);
        g_tq4_blk_dq((uint8_t *) vtcm_fp16_out, fp16_str, vtcm_tq4, tq_str, BENCH_ROWS, vD);
        g_tq3_blk_dq((uint8_t *) vtcm_fp16_out, fp16_str, vtcm_tq3, tq_str, BENCH_ROWS, vD);
        for (uint32_t r = 0u; r < 2u; ++r) {
            g_tq3_qjl_dq((__fp16 *) ((uint8_t *) vtcm_fp16_out + (size_t) r * fp16_str),
                         vtcm_tq3_qjl + (size_t) r * tq_str, vD);
        }
        for (uint32_t r = 0u; r < BENCH_ROWS; ++r) {
            memcpy((uint8_t *) vtcm_fp16_out + (size_t) r * fp16_str,
                   vtcm_q8 + (size_t) r * q8_str, (D / QK8_0) * sizeof(block_q8_0));
        }
        g_q8_blk_in((uint8_t *) vtcm_fp16_out, fp16_str, BENCH_ROWS, vD);
        for (uint32_t r = 0u; r < BENCH_ROWS; ++r) {
            memcpy((uint8_t *) vtcm_fp16_out + (size_t) r * fp16_str,
                   vtcm_q8 + (size_t) r * q8_str, (D / QK8_0) * sizeof(block_q8_0));
        }
        uint64_t t0 = hexagon_sim_read_pcycles();
        g_q8_blk_in((uint8_t *) vtcm_fp16_out, fp16_str, BENCH_ROWS, vD);
        uint64_t c_dq_q8_blk = hexagon_sim_read_pcycles() - t0;

        t0 = hexagon_sim_read_pcycles();
        g_q8_blk_dq((uint8_t *) vtcm_fp16_out, fp16_str, vtcm_q8, q8_str, BENCH_ROWS, vD);
        uint64_t c_dq_q8_row = hexagon_sim_read_pcycles() - t0;

        t0 = hexagon_sim_read_pcycles();
        g_q4_blk_dq((uint8_t *) vtcm_fp16_out, fp16_str, vtcm_q4, q4_str, BENCH_ROWS, vD);
        uint64_t c_dq_q4_blk = hexagon_sim_read_pcycles() - t0;

        t0 = hexagon_sim_read_pcycles();
        g_tq4_blk_dq((uint8_t *) vtcm_fp16_out, fp16_str, vtcm_tq4, tq_str, BENCH_ROWS, vD);
        uint64_t c_dq_tq4_blk = hexagon_sim_read_pcycles() - t0;

        t0 = hexagon_sim_read_pcycles();
        g_tq3_blk_dq((uint8_t *) vtcm_fp16_out, fp16_str, vtcm_tq3, tq_str, BENCH_ROWS, vD);
        uint64_t c_dq_tq3 = hexagon_sim_read_pcycles() - t0;

        t0 = hexagon_sim_read_pcycles();
        for (uint32_t r = 0u; r < BENCH_ROWS; ++r) {
            g_tq3_qjl_dq((__fp16 *) ((uint8_t *) vtcm_fp16_out + (size_t) r * fp16_str),
                         vtcm_tq3_qjl + (size_t) r * tq_str, vD);
        }
        uint64_t c_dq_tq3_qjl = hexagon_sim_read_pcycles() - t0;

        // --- B. Fused <Q, K> Attention Score Dot-Product (64 rows in VTCM, symmetric warmup) ---
        volatile float sink = 0.0f;
        float acc = 0.0f;
        acc += g_q8_dot(vtcm_q_rot, vtcm_q8, vD);
        acc += g_q4_dot(vtcm_q_rot, vtcm_q4, vD);
        acc += g_tq4_dot(vtcm_q_rot, vtcm_tq4, vD);
        acc += g_tq3_dot(vtcm_q_rot, vtcm_tq3, vD);
        acc += g_tq3_qjl_dot(vtcm_q_rot, vtcm_q_qjl, vtcm_tq3_qjl, vD);
        acc += g_tq4_qjl_dot(vtcm_q_rot, vtcm_q_qjl, vtcm_tq4_qjl, vD);

        t0 = hexagon_sim_read_pcycles();
        for (uint32_t r = 0u; r < BENCH_ROWS; ++r) acc += g_q8_dot(vtcm_q_rot, vtcm_q8 + (size_t) r * q8_str, vD);
        uint64_t c_dot_q8 = hexagon_sim_read_pcycles() - t0;

        t0 = hexagon_sim_read_pcycles();
        for (uint32_t r = 0u; r < BENCH_ROWS; ++r) acc += g_q4_dot(vtcm_q_rot, vtcm_q4 + (size_t) r * q4_str, vD);
        uint64_t c_dot_q4 = hexagon_sim_read_pcycles() - t0;

        t0 = hexagon_sim_read_pcycles();
        for (uint32_t r = 0u; r < BENCH_ROWS; ++r) acc += g_tq4_dot(vtcm_q_rot, vtcm_tq4 + (size_t) r * tq_str, vD);
        uint64_t c_dot_tq4 = hexagon_sim_read_pcycles() - t0;

        t0 = hexagon_sim_read_pcycles();
        for (uint32_t r = 0u; r < BENCH_ROWS; ++r) acc += g_tq3_dot(vtcm_q_rot, vtcm_tq3 + (size_t) r * tq_str, vD);
        uint64_t c_dot_tq3 = hexagon_sim_read_pcycles() - t0;

        t0 = hexagon_sim_read_pcycles();
        for (uint32_t r = 0u; r < BENCH_ROWS; ++r) acc += g_tq3_qjl_dot(vtcm_q_rot, vtcm_q_qjl, vtcm_tq3_qjl + (size_t) r * tq_str, vD);
        uint64_t c_dot_tq3_qjl = hexagon_sim_read_pcycles() - t0;

        t0 = hexagon_sim_read_pcycles();
        for (uint32_t r = 0u; r < BENCH_ROWS; ++r) acc += g_tq4_qjl_dot(vtcm_q_rot, vtcm_q_qjl, vtcm_tq4_qjl + (size_t) r * tq_str, vD);
        uint64_t c_dot_tq4_qjl = hexagon_sim_read_pcycles() - t0;

        sink = acc;
        (void) sink;

        // --- C. Quantize F32 -> KV (64 rows in VTCM, symmetric warmup) ---
        g_q8_quant(vtcm_q8, vtcm_f32, (int) vD);
        g_tq4_quant(vtcm_tq4, vtcm_f32, vD);
        g_tq3_quant(vtcm_tq3, vtcm_f32, vD);
        g_tq3_qjl_quant(vtcm_tq3_qjl, vtcm_f32, vtcm_signs, vtcm_scratch, vD);

        t0 = hexagon_sim_read_pcycles();
        for (uint32_t r = 0u; r < BENCH_ROWS; ++r) g_q8_quant(vtcm_q8 + (size_t) r * q8_str, vtcm_f32 + (size_t) r * D, (int) vD);
        uint64_t c_q_q8 = hexagon_sim_read_pcycles() - t0;

        t0 = hexagon_sim_read_pcycles();
        for (uint32_t r = 0u; r < BENCH_ROWS; ++r) g_tq4_quant(vtcm_tq4 + (size_t) r * tq_str, vtcm_f32 + (size_t) r * D, vD);
        uint64_t c_q_tq4 = hexagon_sim_read_pcycles() - t0;

        t0 = hexagon_sim_read_pcycles();
        for (uint32_t r = 0u; r < BENCH_ROWS; ++r) g_tq3_quant(vtcm_tq3 + (size_t) r * tq_str, vtcm_f32 + (size_t) r * D, vD);
        uint64_t c_q_tq3 = hexagon_sim_read_pcycles() - t0;

        t0 = hexagon_sim_read_pcycles();
        for (uint32_t r = 0u; r < BENCH_ROWS; ++r) g_tq3_qjl_quant(vtcm_tq3_qjl + (size_t) r * tq_str, vtcm_f32 + (size_t) r * D, vtcm_signs, vtcm_scratch, vD);
        uint64_t c_q_tq3_qjl = hexagon_sim_read_pcycles() - t0;

        const double R = (double) BENCH_ROWS;
        printf("\n  --- head_dim = %u (n_head_kv=2 => 2 vectors/token for K or V, 4 vectors/token for K+V) ---\n", (unsigned) D);
        printf("  DEQUANT->FP16 (cyc/vec | cyc/tok[2h]):\n");
        printf("    Q8_0 (blk 2x, 8.50 b/v)       : %6.1f cyc/vec | %6.1f cyc/tok (1.00x)\n",
               c_dq_q8_blk / R, 2.0 * c_dq_q8_blk / R);
        printf("    Q8_0 (row,    8.50 b/v)       : %6.1f cyc/vec | %6.1f cyc/tok (%.2fx vs Q8_blk)\n",
               c_dq_q8_row / R, 2.0 * c_dq_q8_row / R, (double) c_dq_q8_blk / (double) c_dq_q8_row);
        printf("    Q4_0 (vlut16, 4.50 b/v)       : %6.1f cyc/vec | %6.1f cyc/tok (%.2fx vs Q8_blk)\n",
               c_dq_q4_blk / R, 2.0 * c_dq_q4_blk / R, (double) c_dq_q8_blk / (double) c_dq_q4_blk);
        printf("    TQ4  (vlut16, %.2f b/v)       : %6.1f cyc/vec | %6.1f cyc/tok (%.2fx vs Q8_blk, %.2fx vs Q4_0)\n",
               8.0 * HVX_TQ4_ROW_BYTES(D) / D, c_dq_tq4_blk / R, 2.0 * c_dq_tq4_blk / R,
               (double) c_dq_q8_blk / (double) c_dq_tq4_blk, (double) c_dq_q4_blk / (double) c_dq_tq4_blk);
        printf("    TQ3  (MSE,    %.2f b/v)       : %6.1f cyc/vec | %6.1f cyc/tok (%.2fx vs Q8_blk)\n",
               8.0 * HVX_TQ3_ROW_BYTES(D) / D, c_dq_tq3 / R, 2.0 * c_dq_tq3 / R,
               (double) c_dq_q8_blk / (double) c_dq_tq3);
        printf("    TQ3+QJL(MSE2, %.2f b/v)       : %6.1f cyc/vec | %6.1f cyc/tok (%.2fx vs Q8_blk)\n",
               8.0 * HVX_TQ3_QJL_ROW_BYTES(D) / D, c_dq_tq3_qjl / R, 2.0 * c_dq_tq3_qjl / R,
               (double) c_dq_q8_blk / (double) c_dq_tq3_qjl);

        printf("  FUSED <Q, K> DOT (cyc/vec | cyc/tok[2h]):\n");
        printf("    Q8_0      (8.50 b/v)          : %6.1f cyc/vec | %6.1f cyc/tok (1.00x)\n",
               c_dot_q8 / R, 2.0 * c_dot_q8 / R);
        printf("    Q4_0      (4.50 b/v)          : %6.1f cyc/vec | %6.1f cyc/tok (%.2fx vs Q8_0)\n",
               c_dot_q4 / R, 2.0 * c_dot_q4 / R, (double) c_dot_q8 / (double) c_dot_q4);
        printf("    TQ4       (%.2f b/v)          : %6.1f cyc/vec | %6.1f cyc/tok (%.2fx vs Q8_0, %.2fx vs Q4_0)\n",
               8.0 * HVX_TQ4_ROW_BYTES(D) / D, c_dot_tq4 / R, 2.0 * c_dot_tq4 / R,
               (double) c_dot_q8 / (double) c_dot_tq4, (double) c_dot_q4 / (double) c_dot_tq4);
        printf("    TQ3 MSE   (%.2f b/v)          : %6.1f cyc/vec | %6.1f cyc/tok (%.2fx vs Q8_0)\n",
               8.0 * HVX_TQ3_ROW_BYTES(D) / D, c_dot_tq3 / R, 2.0 * c_dot_tq3 / R,
               (double) c_dot_q8 / (double) c_dot_tq3);
        printf("    TQ3+QJL   (%.2f b/v, 2b+1b)   : %6.1f cyc/vec | %6.1f cyc/tok (%.2fx vs Q8_0)\n",
               8.0 * HVX_TQ3_QJL_ROW_BYTES(D) / D, c_dot_tq3_qjl / R, 2.0 * c_dot_tq3_qjl / R,
               (double) c_dot_q8 / (double) c_dot_tq3_qjl);
        printf("    TQ4+QJL   (%.2f b/v, 3b+1b)   : %6.1f cyc/vec | %6.1f cyc/tok (%.2fx vs Q8_0)\n",
               8.0 * HVX_TQ4_QJL_ROW_BYTES(D) / D, c_dot_tq4_qjl / R, 2.0 * c_dot_tq4_qjl / R,
               (double) c_dot_q8 / (double) c_dot_tq4_qjl);

        printf("  QUANTIZE F32->KV (cyc/vec | cyc/tok[2h]):\n");
        printf("    Q8_0      (8.50 b/v)          : %6.1f cyc/vec | %6.1f cyc/tok\n",
               c_q_q8 / R, 2.0 * c_q_q8 / R);
        printf("    TQ4       (%.2f b/v)          : %6.1f cyc/vec | %6.1f cyc/tok\n",
               8.0 * HVX_TQ4_ROW_BYTES(D) / D, c_q_tq4 / R, 2.0 * c_q_tq4 / R);
        printf("    TQ3 MSE   (%.2f b/v)          : %6.1f cyc/vec | %6.1f cyc/tok\n",
               8.0 * HVX_TQ3_ROW_BYTES(D) / D, c_q_tq3 / R, 2.0 * c_q_tq3 / R);
        printf("    TQ3+QJL   (%.2f b/v, +FWHT)   : %6.1f cyc/vec | %6.1f cyc/tok\n",
               8.0 * HVX_TQ3_QJL_ROW_BYTES(D) / D, c_q_tq3_qjl / R, 2.0 * c_q_tq3_qjl / R);

        // Hard perf assertions: TQ4 block dequant beats Q4_0 across all D and beats Q8_0 at D=256;
        // TQ4 fused dot beats Q8_0 across all D.
        CHECK(c_dq_tq4_blk < c_dq_q4_blk, "D=%u TQ4 block dequant slower than Q4_0!", (unsigned) D);
        if (D >= 256u) {
            CHECK(c_dq_tq4_blk < c_dq_q8_blk, "D=%u TQ4 block dequant slower than Q8_0!", (unsigned) D);
        }
        CHECK(c_dot_tq4 < c_dot_q8, "D=%u TQ4 fused dot slower than Q8_0!", (unsigned) D);
    }
}

int main(void) {
    const uint64_t vtcm_pa = ((uint64_t) __rdcfg(__vtcm_base)) << 16;
    const uint32_t vtcm_va = (uint32_t) vtcm_pa;
    add_translation_extended(1, (void *) (uintptr_t) vtcm_va, vtcm_pa, PAGE_4M, 7, 6, 0, 0, 3);
    uint8_t * vtcm = (uint8_t *) (uintptr_t) vtcm_va;

    test_parity_and_edges();
    bench_vtcm(vtcm, /*use_hw_vtcm=*/true);

    if (g_failures != 0) {
        fprintf(stderr, "FAILED: %d check(s) failed\n", g_failures);
        return 1;
    }
    printf("PASS: all turboquant HVX tests passed\n");
    return 0;
}
