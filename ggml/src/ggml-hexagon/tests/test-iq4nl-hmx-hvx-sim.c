// Multi-arch Hexagon simulator (v73 / v75 / v79 / v81 / v85) parity, zero-spill
// audit & cycle benchmark for IQ4_NL vs Q4_0 HMX FP16 dequantizers, HVX compact-Q8
// decode kernels (32x1 / 32x2 / 32x4), and GET_ROWS flat/tiled dequantizers.
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <hexagon_sim_timer.h>

#include "dma-queue.h"
#include "hvx-utils.h"
#include "hvx-arith.h"
#include "hvx-reduce.h"
#include "hvx-copy.h"
#include "hvx-sigmoid.h"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "matmul-ops.h"
#include "q3k-compact.h"

// Production IQ4_NL signed int8 LUT (identical to matmul-ops.c)
static const uint8_t __attribute__((aligned(VLEN))) kvalues_iq4nl_lut[128] = {
    0x81, 0, 0x98, 0, 0xAD, 0, 0xBF, 0, 0xCF, 0, 0xDD, 0, 0xEA, 0, 0xF6, 0,
    0x01, 0, 0x0D, 0, 0x19, 0, 0x26, 0, 0x35, 0, 0x45, 0, 0x59, 0, 0x71, 0,
};
static const uint8_t kvalues_mxfp4_lut[128] __attribute__((aligned(128))) = {0};
static const uint8_t expand_x32_e8m0[128]   __attribute__((aligned(128))) = {0};

#include "hvx-mm-kernels-tiled.h"
#include "hmx-mm-kernels-tiled.h"
#include "hvx-quant.h"

static uint32_t g_rng = 0x6D2B79F5u;
static inline uint32_t rng_u32(void) {
    uint32_t x = g_rng;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    g_rng = x;
    return x;
}

// Legacy (Before) IQ4_NL HMX dequantizer (un-pipelined vlut16 + Vqf16 path)
__attribute__((noinline))
static void ref_dequantize_tiled_iq4_nl_legacy(
        const tiled_dequantize_state_t * restrict state,
        uint32_t start_tile, uint32_t end_tile) {
    const HVX_Vector mask_h4  = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector vlut_cvt = hvx_vmem(iq4_nl_to_fp16_lut);

    for (uint32_t t = start_tile; t < end_tile; t++) {
        const uint8_t * tile_src = state->src + (size_t) t * state->aligned_tile_size;
        __fp16 * dst_ptr = state->dst + (size_t) t * HTP_MM_HMX_TILE_N_ELMS;

        HVX_Vector v_sc = hvx_vmem(tile_src + 512);
        HVX_Vector v_scale_duplicated = Q6_V_lo_W(Q6_W_vshuff_VVR(v_sc, v_sc, -2));

        HVX_Vector vq0 = hvx_vmem(tile_src + 0 * 128);
        HVX_Vector vq1 = hvx_vmem(tile_src + 1 * 128);
        HVX_Vector vq2 = hvx_vmem(tile_src + 2 * 128);
        HVX_Vector vq3 = hvx_vmem(tile_src + 3 * 128);

        HVX_Vector v_lo0 = Q6_V_vand_VV(vq0, mask_h4);
        HVX_Vector v_hi0 = Q6_Vub_vlsr_VubR(vq0, 4);
        HVX_Vector v_lo1 = Q6_V_vand_VV(vq1, mask_h4);
        HVX_Vector v_hi1 = Q6_Vub_vlsr_VubR(vq1, 4);
        HVX_Vector v_lo2 = Q6_V_vand_VV(vq2, mask_h4);
        HVX_Vector v_hi2 = Q6_Vub_vlsr_VubR(vq2, 4);
        HVX_Vector v_lo3 = Q6_V_vand_VV(vq3, mask_h4);
        HVX_Vector v_hi3 = Q6_Vub_vlsr_VubR(vq3, 4);

        HVX_VectorPair vp_shuf0 = Q6_W_vshuff_VVR(v_hi0, v_lo0, -1);
        HVX_VectorPair vp_shuf1 = Q6_W_vshuff_VVR(v_hi1, v_lo1, -1);
        HVX_VectorPair vp_shuf2 = Q6_W_vshuff_VVR(v_hi2, v_lo2, -1);
        HVX_VectorPair vp_shuf3 = Q6_W_vshuff_VVR(v_hi3, v_lo3, -1);

        HVX_Vector v_q_lo0 = Q6_Vb_vshuff_Vb(Q6_V_lo_W(vp_shuf0));
        HVX_Vector v_q_hi0 = Q6_Vb_vshuff_Vb(Q6_V_hi_W(vp_shuf0));
        HVX_Vector v_q_lo1 = Q6_Vb_vshuff_Vb(Q6_V_lo_W(vp_shuf1));
        HVX_Vector v_q_hi1 = Q6_Vb_vshuff_Vb(Q6_V_hi_W(vp_shuf1));
        HVX_Vector v_q_lo2 = Q6_Vb_vshuff_Vb(Q6_V_lo_W(vp_shuf2));
        HVX_Vector v_q_hi2 = Q6_Vb_vshuff_Vb(Q6_V_hi_W(vp_shuf2));
        HVX_Vector v_q_lo3 = Q6_Vb_vshuff_Vb(Q6_V_lo_W(vp_shuf3));
        HVX_Vector v_q_hi3 = Q6_Vb_vshuff_Vb(Q6_V_hi_W(vp_shuf3));

        HVX_VectorPair vp_lo0 = Q6_Wh_vlut16_VbVhR(v_q_lo0, vlut_cvt, 0);
        HVX_VectorPair vp_hi0 = Q6_Wh_vlut16_VbVhR(v_q_hi0, vlut_cvt, 0);
        HVX_VectorPair vp_lo1 = Q6_Wh_vlut16_VbVhR(v_q_lo1, vlut_cvt, 0);
        HVX_VectorPair vp_hi1 = Q6_Wh_vlut16_VbVhR(v_q_hi1, vlut_cvt, 0);
        HVX_VectorPair vp_lo2 = Q6_Wh_vlut16_VbVhR(v_q_lo2, vlut_cvt, 0);
        HVX_VectorPair vp_hi2 = Q6_Wh_vlut16_VbVhR(v_q_hi2, vlut_cvt, 0);
        HVX_VectorPair vp_lo3 = Q6_Wh_vlut16_VbVhR(v_q_lo3, vlut_cvt, 0);
        HVX_VectorPair vp_hi3 = Q6_Wh_vlut16_VbVhR(v_q_hi3, vlut_cvt, 0);

        hvx_vmem(dst_ptr +  0 * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(vp_lo0), v_scale_duplicated));
        hvx_vmem(dst_ptr +  1 * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(vp_lo0), v_scale_duplicated));
        hvx_vmem(dst_ptr +  2 * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(vp_hi0), v_scale_duplicated));
        hvx_vmem(dst_ptr +  3 * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(vp_hi0), v_scale_duplicated));
        hvx_vmem(dst_ptr +  4 * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(vp_lo1), v_scale_duplicated));
        hvx_vmem(dst_ptr +  5 * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(vp_lo1), v_scale_duplicated));
        hvx_vmem(dst_ptr +  6 * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(vp_hi1), v_scale_duplicated));
        hvx_vmem(dst_ptr +  7 * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(vp_hi1), v_scale_duplicated));
        hvx_vmem(dst_ptr +  8 * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(vp_lo2), v_scale_duplicated));
        hvx_vmem(dst_ptr +  9 * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(vp_lo2), v_scale_duplicated));
        hvx_vmem(dst_ptr + 10 * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(vp_hi2), v_scale_duplicated));
        hvx_vmem(dst_ptr + 11 * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(vp_hi2), v_scale_duplicated));
        hvx_vmem(dst_ptr + 12 * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(vp_lo3), v_scale_duplicated));
        hvx_vmem(dst_ptr + 13 * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(vp_lo3), v_scale_duplicated));
        hvx_vmem(dst_ptr + 14 * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(vp_hi3), v_scale_duplicated));
        hvx_vmem(dst_ptr + 15 * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(vp_hi3), v_scale_duplicated));
    }
}

// Legacy (Before) IQ4_NL HVX 32x1 and 32x2 using replicated 1152B q8_0_tiled activations
__attribute__((noinline))
static void ref_tiled_vec_dot_iq4nl_32x1_legacy(
        const uint32_t n, float * restrict s, const void * restrict vx,
        const void * restrict vy, uint32_t valid_rows, const float * restrict sz) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y_q = vy;
    HVX_Vector v_sum_float = Q6_V_vzero();
    HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);
    HVX_Vector lut = *(const HVX_Vector *) kvalues_iq4nl_lut;
    uint32_t n_k_tiles = n / 32;
    for (uint32_t kt = 0; kt < n_k_tiles; kt++) {
        const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + kt * 640);
        const HVX_Vector * restrict v_act = (const HVX_Vector *) (y_q + kt * 1152);
        HVX_Vector v_sum = accum_4bit_32x1_lut(vptr, v_act, mask_h4, lut);
        HVX_Vector v_sum_sf = Q6_Vsf_equals_Vw(v_sum);
        HVX_Vector v_scale_comb = hvx_vec_mul_f16_f16_to_f32_lower32(vptr[4], v_act[8]);
        v_sum_float = hvx_vec_add_f32_f32(v_sum_float, hvx_vec_mul_f32_f32(v_sum_sf, v_scale_comb));
    }
    if (sz) {
        hvx_vec_store_u(s, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float, hvx_vmemu(sz)));
    } else {
        hvx_vec_store_u(s, valid_rows * sizeof(float), v_sum_float);
    }
}

__attribute__((noinline))
static void ref_tiled_vec_dot_iq4nl_32x2_legacy(
        const uint32_t n, float * restrict s0, float * restrict s1,
        const void * restrict vx, const void * restrict vy0, const void * restrict vy1,
        uint32_t valid_rows, const float * restrict sz0, const float * restrict sz1) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y0_q = vy0;
    const uint8_t * restrict y1_q = vy1;
    HVX_Vector v_sum_float_c0 = Q6_V_vzero();
    HVX_Vector v_sum_float_c1 = Q6_V_vzero();
    HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);
    HVX_Vector lut = *(const HVX_Vector *) kvalues_iq4nl_lut;
    uint32_t n_k_tiles = n / 32;
    for (uint32_t kt = 0; kt < n_k_tiles; kt++) {
        const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + kt * 640);
        const HVX_Vector * restrict v_act0 = (const HVX_Vector *) (y0_q + kt * 1152);
        const HVX_Vector * restrict v_act1 = (const HVX_Vector *) (y1_q + kt * 1152);
        HVX_VectorPair v_sums = accum_4bit_32x2_lut(vptr, v_act0, v_act1, mask_h4, lut);
        HVX_Vector v_sc0 = hvx_vec_mul_f16_f16_to_f32_lower32(vptr[4], v_act0[8]);
        HVX_Vector v_sc1 = hvx_vec_mul_f16_f16_to_f32_lower32(vptr[4], v_act1[8]);
        v_sum_float_c0 = hvx_vec_add_f32_f32(v_sum_float_c0, hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_lo_W(v_sums)), v_sc0));
        v_sum_float_c1 = hvx_vec_add_f32_f32(v_sum_float_c1, hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_hi_W(v_sums)), v_sc1));
    }
    if (sz0) {
        hvx_vec_store_u(s0, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float_c0, hvx_vmemu(sz0)));
    } else {
        hvx_vec_store_u(s0, valid_rows * sizeof(float), v_sum_float_c0);
    }
    if (sz1) {
        hvx_vec_store_u(s1, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float_c1, hvx_vmemu(sz1)));
    } else {
        hvx_vec_store_u(s1, valid_rows * sizeof(float), v_sum_float_c1);
    }
}

// Keep target wrappers visible for objdump spill audit and indirect runtime dispatch
__attribute__((noinline))
static void wrap_hmx_iq4_nl(const tiled_dequantize_state_t * restrict st, uint32_t s, uint32_t e) {
    dequantize_tiled_weight_to_fp16_task_iq4_nl(st, s, e);
}
__attribute__((noinline))
static void wrap_hmx_q4_0(const tiled_dequantize_state_t * restrict st, uint32_t s, uint32_t e) {
    dequantize_tiled_weight_to_fp16_task_q4_0(st, s, e);
}
__attribute__((noinline))
static void wrap_hvx_iq4_nl_32x1(const uint32_t n, float * restrict s, const void * restrict vx,
                                 const void * restrict vy, uint32_t vr, const float * restrict sz) {
    tiled_vec_dot_iq4nl_32x1(n, s, vx, vy, vr, sz);
}
__attribute__((noinline))
static void wrap_hvx_iq4_nl_32x2(const uint32_t n, float * restrict s0, float * restrict s1,
                                 const void * restrict vx, const void * restrict vy0, const void * restrict vy1,
                                 uint32_t vr, const float * restrict sz0, const float * restrict sz1) {
    tiled_vec_dot_iq4nl_32x2(n, s0, s1, vx, vy0, vy1, vr, sz0, sz1);
}
__attribute__((noinline))
static void wrap_hvx_iq4_nl_32x4(const uint32_t n, float * restrict s0, float * restrict s1,
                                 float * restrict s2, float * restrict s3,
                                 const void * restrict vx,
                                 const void * restrict vy0, const void * restrict vy1,
                                 const void * restrict vy2, const void * restrict vy3,
                                 uint32_t vr,
                                 const float * restrict sz0, const float * restrict sz1,
                                 const float * restrict sz2, const float * restrict sz3) {
    tiled_vec_dot_iq4nl_32x4(n, s0, s1, s2, s3, vx, vy0, vy1, vy2, vy3, vr, sz0, sz1, sz2, sz3);
}
__attribute__((noinline))
static void wrap_hvx_q4_0_32x1(const uint32_t n, float * restrict s, const void * restrict vx,
                               const void * restrict vy, uint32_t vr, const float * restrict sz) {
    tiled_vec_dot_q4_0_32x1(n, s, vx, vy, vr, sz);
}
__attribute__((noinline))
static void wrap_hvx_q4_0_32x2(const uint32_t n, float * restrict s0, float * restrict s1,
                               const void * restrict vx, const void * restrict vy0, const void * restrict vy1,
                               uint32_t vr, const float * restrict sz0, const float * restrict sz1) {
    tiled_vec_dot_q4_0_32x2(n, s0, s1, vx, vy0, vy1, vr, sz0, sz1);
}
__attribute__((noinline))
static void wrap_hvx_q4_0_32x4(const uint32_t n, float * restrict s0, float * restrict s1,
                               float * restrict s2, float * restrict s3,
                               const void * restrict vx,
                               const void * restrict vy0, const void * restrict vy1,
                               const void * restrict vy2, const void * restrict vy3,
                               uint32_t vr,
                               const float * restrict sz0, const float * restrict sz1,
                               const float * restrict sz2, const float * restrict sz3) {
    tiled_vec_dot_q4_0_32x4(n, s0, s1, s2, s3, vx, vy0, vy1, vy2, vy3, vr, sz0, sz1, sz2, sz3);
}
__attribute__((noinline))
static void wrap_get_rows_flat_iq4_nl(float * restrict dst, const void * restrict src, uint32_t n) {
    hvx_dequantize_row_flat_iq4_nl_f32(dst, src, n);
}
__attribute__((noinline))
static void wrap_get_rows_tiled_iq4_nl(float * dst, const uint8_t * src, uint32_t n_k_tiles, uint32_t tile_stride, uint32_t row) {
    hvx_dequantize_row_tiled_iq4_nl_f32(dst, src, n_k_tiles, tile_stride, row);
}

// Indirect volatile fn pointers prevent -O3 constant folding / cross-call inlining
typedef void (*hmx_dq_fn_t)(const tiled_dequantize_state_t * restrict, uint32_t, uint32_t);
typedef void (*dot1_fn_t)(uint32_t, float * restrict, const void * restrict, const void * restrict, uint32_t, const float * restrict);
typedef void (*dot2_fn_t)(uint32_t, float * restrict, float * restrict, const void * restrict, const void * restrict, const void * restrict, uint32_t, const float * restrict, const float * restrict);
typedef void (*dot4_fn_t)(uint32_t, float * restrict, float * restrict, float * restrict, float * restrict, const void * restrict, const void * restrict, const void * restrict, const void * restrict, const void * restrict, uint32_t, const float * restrict, const float * restrict, const float * restrict, const float * restrict);
typedef void (*gr_flat_fn_t)(float * restrict, const void * restrict, uint32_t);
typedef void (*gr_tiled_fn_t)(float *, const uint8_t *, uint32_t, uint32_t, uint32_t);

static volatile hmx_dq_fn_t  g_fn_hmx_iq4_ref = ref_dequantize_tiled_iq4_nl_legacy;
static volatile hmx_dq_fn_t  g_fn_hmx_iq4_opt = wrap_hmx_iq4_nl;
static volatile hmx_dq_fn_t  g_fn_hmx_q40_opt = wrap_hmx_q4_0;
static volatile dot1_fn_t    g_fn_iq4_1_ref   = ref_tiled_vec_dot_iq4nl_32x1_legacy;
static volatile dot2_fn_t    g_fn_iq4_2_ref   = ref_tiled_vec_dot_iq4nl_32x2_legacy;
static volatile dot1_fn_t    g_fn_iq4_1       = wrap_hvx_iq4_nl_32x1;
static volatile dot2_fn_t    g_fn_iq4_2       = wrap_hvx_iq4_nl_32x2;
static volatile dot4_fn_t    g_fn_iq4_4       = wrap_hvx_iq4_nl_32x4;
static volatile dot1_fn_t    g_fn_q40_1       = wrap_hvx_q4_0_32x1;
static volatile dot2_fn_t    g_fn_q40_2       = wrap_hvx_q4_0_32x2;
static volatile dot4_fn_t    g_fn_q40_4       = wrap_hvx_q4_0_32x4;
static volatile gr_flat_fn_t g_fn_gr_flat     = wrap_get_rows_flat_iq4_nl;
static volatile gr_tiled_fn_t g_fn_gr_tiled   = wrap_get_rows_tiled_iq4_nl;

#define MAX_TILES 64
#define STRIDE    640

static uint8_t g_src[MAX_TILES * STRIDE] __attribute__((aligned(128)));
static uint8_t g_src_zero[MAX_TILES * STRIDE] __attribute__((aligned(128)));
static __fp16  g_dst_ref[MAX_TILES * 1024] __attribute__((aligned(128)));
static __fp16  g_dst_opt[MAX_TILES * 1024] __attribute__((aligned(128)));
static uint8_t g_act_cmp[4][MAX_TILES * 128] __attribute__((aligned(128)));
static uint8_t g_act_leg[4][MAX_TILES * 1152] __attribute__((aligned(128)));
static float   g_bias[4][32] __attribute__((aligned(128)));
static float   g_o_ref[4][32] __attribute__((aligned(128)));
static float   g_o1[4][32] __attribute__((aligned(128)));
static float   g_o2[4][32] __attribute__((aligned(128)));
static float   g_o4[4][32] __attribute__((aligned(128)));

static block_iq4_nl g_flat_blocks[MAX_TILES] __attribute__((aligned(128)));
static float        g_gr_ref[MAX_TILES * 32] __attribute__((aligned(128)));
static float        g_gr_opt[MAX_TILES * 32] __attribute__((aligned(128)));

static void scalar_dequant_flat_iq4_nl(const block_iq4_nl * src, float * dst, uint32_t n) {
    static const int8_t k_iq4nl[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
    };
    const uint32_t nb = n / QK4_NL;
    for (uint32_t i = 0; i < nb; ++i) {
        const float d = (float) (*((const __fp16 *) &src[i].d));
        for (int j = 0; j < 16; ++j) {
            const uint8_t q = src[i].qs[j];
            dst[i * 32 + j +  0] = d * (float) k_iq4nl[q & 0x0F];
            dst[i * 32 + j + 16] = d * (float) k_iq4nl[q >> 4];
        }
    }
}

// Replicate exact htp-repack.cpp repack_q4_0_tiled layout for 32 rows x (n_k_tiles * 32) cols
static void pack_flat_to_tiled_iq4_nl(uint8_t * dst_tiles, const block_iq4_nl * row_blocks, uint32_t n_k_tiles, uint32_t tile_stride) {
    memset(dst_tiles, 0, (size_t) n_k_tiles * tile_stride);
    for (uint32_t kt = 0; kt < n_k_tiles; ++kt) {
        uint8_t * tile = dst_tiles + (size_t) kt * tile_stride;
        __fp16  * sc   = (__fp16 *) (tile + 512);
        for (uint32_t r = 0; r < 32; ++r) {
            const block_iq4_nl * b = &row_blocks[r * n_k_tiles + kt];
            sc[r] = *((const __fp16 *) &b->d);
            // Tile layout: 4 groups of 128B; group g has 4 chunks x 32 rows; byte at g*128 + c*32 + r
            // holds low nibble = k=(g*8 + 2*c), high nibble = k=(g*8 + 2*c + 1)
            uint8_t vals[32];
            for (int j = 0; j < 16; ++j) {
                vals[j +  0] = b->qs[j] & 0x0Fu;
                vals[j + 16] = b->qs[j] >> 4;
            }
            for (int g = 0; g < 4; ++g) {
                for (int c = 0; c < 4; ++c) {
                    const uint8_t lo = vals[g * 8 + c * 2 + 0];
                    const uint8_t hi = vals[g * 8 + c * 2 + 1];
                    tile[g * 128 + c * 32 + r] = (uint8_t) (lo | (hi << 4));
                }
            }
        }
    }
}

static int check_finite_array(const float * p, uint32_t n, const char * tag) {
    for (uint32_t i = 0; i < n; ++i) {
        if (isnan(p[i]) || isinf(p[i])) {
            printf("FAIL: non-finite float in %s[%lu] = %f\n", tag, (unsigned long) i, (double) p[i]);
            return 1;
        }
    }
    return 0;
}

int main(void) {
    int fail = 0;

    // 1. Initialize tiled weights (exercise all 16 nibble codes + neg/zero/pos scales)
    for (uint32_t t = 0; t < MAX_TILES; ++t) {
        uint8_t * p = g_src + t * STRIDE;
        for (int i = 0; i < 512; ++i) {
            p[i] = (t == 0 && i < 16) ? (uint8_t) ((i & 0xF) | (((15 - i) & 0xF) << 4))
                                      : (uint8_t) (rng_u32() & 0xFFu);
        }
        __fp16 * sc = (__fp16 *) (p + 512);
        for (int i = 0; i < 64; ++i) {
            float v = (i == 7 || i == 23) ? 0.0f : (-0.05f + 0.10f * ((float) (rng_u32() & 0xFFFFu) / 65536.0f));
            if (v != 0.0f && fabsf(v) < 5.0e-4f) v = 5.0e-4f;
            sc[i] = (__fp16) v;
        }
        // All-zero-scale tiles to verify <v79 IEEE Vsf barrier (zero 0x00000001 subnormal leakage)
        memcpy(g_src_zero + t * STRIDE, p, 512);
        memset(g_src_zero + t * STRIDE + 512, 0, STRIDE - 512);
    }

    // 2. Initialize activations in both compact Q8 and legacy q8_0_tiled formats
    for (int r = 0; r < 4; ++r) {
        float tmp[MAX_TILES * 32] __attribute__((aligned(128)));
        for (uint32_t k = 0; k < MAX_TILES * 32; ++k) {
            tmp[k] = -1.5f + 3.0f * ((float) (rng_u32() & 0xFFFFu) / 65536.0f);
        }
        quantize_row_f32_q8_compact_tiled(tmp, g_act_cmp[r], MAX_TILES * 32);
        quantize_row_f32_q8_0_tiled(tmp, g_act_leg[r], MAX_TILES * 32);
        for (int j = 0; j < 32; ++j) {
            g_bias[r][j] = -0.5f + ((float) (rng_u32() & 0xFFFFu) / 65536.0f);
        }
    }

    // 3. HMX IQ4_NL parity check against legacy un-pipelined implementation
    tiled_dequantize_state_t st_ref = {0}, st_opt = {0};
    st_ref.src = g_src; st_ref.dst = g_dst_ref; st_ref.aligned_tile_size = STRIDE;
    st_opt.src = g_src; st_opt.dst = g_dst_opt; st_opt.aligned_tile_size = STRIDE;

    const uint32_t tile_counts[4] = { 0, 1, 7, MAX_TILES };
    for (int ci = 0; ci < 4; ++ci) {
        const uint32_t nt = tile_counts[ci];
        memset(g_dst_ref, 0xA5, sizeof(g_dst_ref));
        memset(g_dst_opt, 0xA5, sizeof(g_dst_opt));
        g_fn_hmx_iq4_ref(&st_ref, 0, nt);
        g_fn_hmx_iq4_opt(&st_opt, 0, nt);
        if (memcmp(g_dst_ref, g_dst_opt, sizeof(g_dst_ref)) != 0) {
            printf("FAIL: HMX IQ4_NL bit mismatch at nt=%lu\n", (unsigned long) nt);
            fail = 1;
        }
    }

    // 4. HVX IQ4_NL compact 32x1 == 32x2 == 32x4 == legacy reference across K, valid_rows, bias, and zero-scale
    const uint32_t ks[4]  = { 32, 64, 128, MAX_TILES * 32 };
    const uint32_t vrs[2] = { 32, 17 };
    for (int ki = 0; ki < 4; ++ki) {
        const volatile uint32_t K = ks[ki];
        for (int vi = 0; vi < 2; ++vi) {
            const uint32_t vr = vrs[vi];
            for (int use_sz = 0; use_sz < 2; ++use_sz) {
                memset(g_o_ref, 0xCC, sizeof(g_o_ref));
                memset(g_o1, 0xCC, sizeof(g_o1));
                memset(g_o2, 0xCC, sizeof(g_o2));
                memset(g_o4, 0xCC, sizeof(g_o4));

                for (int r = 0; r < 4; ++r) {
                    g_fn_iq4_1_ref(K, g_o_ref[r], g_src, g_act_leg[r], vr, use_sz ? g_bias[r] : NULL);
                    g_fn_iq4_1(K, g_o1[r], g_src, g_act_cmp[r], vr, use_sz ? g_bias[r] : NULL);
                }
                g_fn_iq4_2(K, g_o2[0], g_o2[1], g_src, g_act_cmp[0], g_act_cmp[1], vr,
                           use_sz ? g_bias[0] : NULL, use_sz ? g_bias[1] : NULL);
                g_fn_iq4_2(K, g_o2[2], g_o2[3], g_src, g_act_cmp[2], g_act_cmp[3], vr,
                           use_sz ? g_bias[2] : NULL, use_sz ? g_bias[3] : NULL);
                g_fn_iq4_4(K, g_o4[0], g_o4[1], g_o4[2], g_o4[3],
                           g_src, g_act_cmp[0], g_act_cmp[1], g_act_cmp[2], g_act_cmp[3], vr,
                           use_sz ? g_bias[0] : NULL, use_sz ? g_bias[1] : NULL,
                           use_sz ? g_bias[2] : NULL, use_sz ? g_bias[3] : NULL);

                for (int r = 0; r < 4; ++r) {
                    fail |= check_finite_array(g_o1[r], vr, "iq4_32x1");
                    fail |= check_finite_array(g_o2[r], vr, "iq4_32x2");
                    fail |= check_finite_array(g_o4[r], vr, "iq4_32x4");
                    for (uint32_t c = 0; c < vr; ++c) {
                        const float d12 = fabsf(g_o1[r][c] - g_o2[r][c]);
                        const float d14 = fabsf(g_o1[r][c] - g_o4[r][c]);
                        const float dref = fabsf(g_o1[r][c] - g_o_ref[r][c]);
                        const float scale = fmaxf(1.0f, fabsf(g_o_ref[r][c]));
                        if (d12 > 1e-5f * scale || d14 > 1e-5f * scale || dref > 1e-5f * scale) {
                            printf("FAIL: HVX IQ4_NL mismatch K=%lu vr=%lu sz=%d r=%d c=%lu: ref=%.7f o1=%.7f o2=%.7f o4=%.7f\n",
                                   (unsigned long) K, (unsigned long) vr, use_sz, r, (unsigned long) c,
                                   (double) g_o_ref[r][c], (double) g_o1[r][c], (double) g_o2[r][c], (double) g_o4[r][c]);
                            fail = 1;
                            break;
                        }
                    }
                }
                if (memcmp(g_o1, g_o2, sizeof(g_o1)) != 0) {
                    printf("FAIL: HVX IQ4_NL 32x1 vs 32x2 bit mismatch (K=%lu vr=%lu sz=%d)\n",
                           (unsigned long) K, (unsigned long) vr, use_sz);
                    fail = 1;
                }
            }
        }
    }

    // All-zero-scale test (exact 0.0f bit pattern, catching <v79 0x00000001 subnormal leak)
    memset(g_o4, 0xFF, sizeof(g_o4));
    g_fn_iq4_4(MAX_TILES * 32, g_o4[0], g_o4[1], g_o4[2], g_o4[3],
               g_src_zero, g_act_cmp[0], g_act_cmp[1], g_act_cmp[2], g_act_cmp[3], 32,
               NULL, NULL, NULL, NULL);
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 32; ++c) {
            uint32_t bits = 0;
            memcpy(&bits, &g_o4[r][c], sizeof(bits));
            if ((bits & 0x7FFFFFFFu) != 0u) {
                printf("FAIL: zero-scale IQ4_NL 32x4 produced non-zero bits 0x%08lx at r=%d c=%d\n",
                       (unsigned long) bits, r, c);
                fail = 1;
            }
        }
    }

    // 5. GET_ROWS flat & tiled IQ4_NL -> F32 exact parity check
    for (uint32_t b = 0; b < MAX_TILES; ++b) {
        float v = (b == 3) ? 0.0f : (-0.1f + 0.2f * ((float) (rng_u32() & 0xFFFFu) / 65536.0f));
        __fp16 h = (__fp16) v;
        memcpy(&g_flat_blocks[b].d, &h, sizeof(h));
        for (int j = 0; j < 16; ++j) {
            g_flat_blocks[b].qs[j] = (b == 0) ? (uint8_t) ((j & 0xF) | (((15 - j) & 0xF) << 4))
                                              : (uint8_t) (rng_u32() & 0xFFu);
        }
    }
    const uint32_t flat_ns[8] = { 32, 64, 128, 224, 256, 288, 384, MAX_TILES * 32 };
    for (int ni = 0; ni < 8; ++ni) {
        const uint32_t n = flat_ns[ni];
        memset(g_gr_ref, 0xA5, sizeof(g_gr_ref));
        memset(g_gr_opt, 0xA5, sizeof(g_gr_opt));
        scalar_dequant_flat_iq4_nl(g_flat_blocks, g_gr_ref, n);
        g_fn_gr_flat(g_gr_opt, g_flat_blocks, n);
        fail |= check_finite_array(g_gr_opt, n, "gr_flat");
        for (uint32_t i = 0; i < n; ++i) {
            if (fabsf(g_gr_ref[i] - g_gr_opt[i]) > 1e-6f * fmaxf(1.0f, fabsf(g_gr_ref[i]))) {
                printf("FAIL: GET_ROWS flat IQ4_NL mismatch n=%lu idx=%lu ref=%.7f opt=%.7f\n",
                       (unsigned long) n, (unsigned long) i, (double) g_gr_ref[i], (double) g_gr_opt[i]);
                fail = 1;
                break;
            }
        }
    }

    // Tiled GET_ROWS: pack 32 rows x 16 k_tiles
    static block_iq4_nl g_tiled_rows[32 * 16];
    static uint8_t      g_tiled_buf[16 * STRIDE] __attribute__((aligned(128)));
    for (uint32_t i = 0; i < 32 * 16; ++i) {
        float v = (i % 19 == 0) ? 0.0f : (-0.08f + 0.16f * ((float) (rng_u32() & 0xFFFFu) / 65536.0f));
        __fp16 h = (__fp16) v;
        memcpy(&g_tiled_rows[i].d, &h, sizeof(h));
        for (int j = 0; j < 16; ++j) {
            g_tiled_rows[i].qs[j] = (uint8_t) (rng_u32() & 0xFFu);
        }
    }
    const uint32_t kt_cases[5] = { 1, 3, 4, 7, 16 };
    const uint32_t row_cases[4] = { 0, 1, 15, 31 };
    for (int ci = 0; ci < 5; ++ci) {
        const uint32_t nkt = kt_cases[ci];
        pack_flat_to_tiled_iq4_nl(g_tiled_buf, g_tiled_rows, nkt, STRIDE);
        for (int ri = 0; ri < 4; ++ri) {
            const uint32_t row = row_cases[ri];
            memset(g_gr_ref, 0x5A, sizeof(g_gr_ref));
            memset(g_gr_opt, 0x5A, sizeof(g_gr_opt));
            scalar_dequant_flat_iq4_nl(&g_tiled_rows[row * nkt], g_gr_ref, nkt * 32);
            g_fn_gr_tiled(g_gr_opt, g_tiled_buf, nkt, STRIDE, row);
            fail |= check_finite_array(g_gr_opt, nkt * 32, "gr_tiled");
            for (uint32_t i = 0; i < nkt * 32; ++i) {
                if (fabsf(g_gr_ref[i] - g_gr_opt[i]) > 1e-6f * fmaxf(1.0f, fabsf(g_gr_ref[i]))) {
                    printf("FAIL: GET_ROWS tiled IQ4_NL mismatch nkt=%lu row=%lu idx=%lu ref=%.7f opt=%.7f\n",
                           (unsigned long) nkt, (unsigned long) row, (unsigned long) i,
                           (double) g_gr_ref[i], (double) g_gr_opt[i]);
                    fail = 1;
                    break;
                }
            }
        }
    }

    // 6. Warmed cycle benchmarks: IQ4_NL Before vs After vs Q4_0
    g_fn_hmx_iq4_ref(&st_ref, 0, MAX_TILES);
    uint64_t t_hmx_iq4_ref0 = hexagon_sim_read_pcycles();
    g_fn_hmx_iq4_ref(&st_ref, 0, MAX_TILES);
    uint64_t t_hmx_iq4_ref1 = hexagon_sim_read_pcycles();

    g_fn_hmx_iq4_opt(&st_opt, 0, MAX_TILES);
    uint64_t t_hmx_iq4_opt0 = hexagon_sim_read_pcycles();
    g_fn_hmx_iq4_opt(&st_opt, 0, MAX_TILES);
    uint64_t t_hmx_iq4_opt1 = hexagon_sim_read_pcycles();

    g_fn_hmx_q40_opt(&st_opt, 0, MAX_TILES);
    uint64_t t_hmx_q40_opt0 = hexagon_sim_read_pcycles();
    g_fn_hmx_q40_opt(&st_opt, 0, MAX_TILES);
    uint64_t t_hmx_q40_opt1 = hexagon_sim_read_pcycles();

    g_fn_iq4_1_ref(MAX_TILES * 32, g_o_ref[0], g_src, g_act_leg[0], 32, NULL);
    uint64_t t_i1_ref0 = hexagon_sim_read_pcycles();
    g_fn_iq4_1_ref(MAX_TILES * 32, g_o_ref[0], g_src, g_act_leg[0], 32, NULL);
    uint64_t t_i1_ref1 = hexagon_sim_read_pcycles();

    g_fn_iq4_2_ref(MAX_TILES * 32, g_o_ref[0], g_o_ref[1], g_src, g_act_leg[0], g_act_leg[1], 32, NULL, NULL);
    uint64_t t_i2_ref0 = hexagon_sim_read_pcycles();
    g_fn_iq4_2_ref(MAX_TILES * 32, g_o_ref[0], g_o_ref[1], g_src, g_act_leg[0], g_act_leg[1], 32, NULL, NULL);
    uint64_t t_i2_ref1 = hexagon_sim_read_pcycles();

    g_fn_iq4_1(MAX_TILES * 32, g_o1[0], g_src, g_act_cmp[0], 32, NULL);
    uint64_t t_i1_opt0 = hexagon_sim_read_pcycles();
    g_fn_iq4_1(MAX_TILES * 32, g_o1[0], g_src, g_act_cmp[0], 32, NULL);
    uint64_t t_i1_opt1 = hexagon_sim_read_pcycles();

    g_fn_iq4_2(MAX_TILES * 32, g_o2[0], g_o2[1], g_src, g_act_cmp[0], g_act_cmp[1], 32, NULL, NULL);
    uint64_t t_i2_opt0 = hexagon_sim_read_pcycles();
    g_fn_iq4_2(MAX_TILES * 32, g_o2[0], g_o2[1], g_src, g_act_cmp[0], g_act_cmp[1], 32, NULL, NULL);
    uint64_t t_i2_opt1 = hexagon_sim_read_pcycles();

    g_fn_iq4_4(MAX_TILES * 32, g_o4[0], g_o4[1], g_o4[2], g_o4[3],
               g_src, g_act_cmp[0], g_act_cmp[1], g_act_cmp[2], g_act_cmp[3], 32, NULL, NULL, NULL, NULL);
    uint64_t t_i4_opt0 = hexagon_sim_read_pcycles();
    g_fn_iq4_4(MAX_TILES * 32, g_o4[0], g_o4[1], g_o4[2], g_o4[3],
               g_src, g_act_cmp[0], g_act_cmp[1], g_act_cmp[2], g_act_cmp[3], 32, NULL, NULL, NULL, NULL);
    uint64_t t_i4_opt1 = hexagon_sim_read_pcycles();

    g_fn_q40_1(MAX_TILES * 32, g_o1[0], g_src, g_act_cmp[0], 32, NULL);
    uint64_t t_q1_opt0 = hexagon_sim_read_pcycles();
    g_fn_q40_1(MAX_TILES * 32, g_o1[0], g_src, g_act_cmp[0], 32, NULL);
    uint64_t t_q1_opt1 = hexagon_sim_read_pcycles();

    g_fn_q40_2(MAX_TILES * 32, g_o2[0], g_o2[1], g_src, g_act_cmp[0], g_act_cmp[1], 32, NULL, NULL);
    uint64_t t_q2_opt0 = hexagon_sim_read_pcycles();
    g_fn_q40_2(MAX_TILES * 32, g_o2[0], g_o2[1], g_src, g_act_cmp[0], g_act_cmp[1], 32, NULL, NULL);
    uint64_t t_q2_opt1 = hexagon_sim_read_pcycles();

    g_fn_q40_4(MAX_TILES * 32, g_o4[0], g_o4[1], g_o4[2], g_o4[3],
               g_src, g_act_cmp[0], g_act_cmp[1], g_act_cmp[2], g_act_cmp[3], 32, NULL, NULL, NULL, NULL);
    uint64_t t_q4_opt0 = hexagon_sim_read_pcycles();
    g_fn_q40_4(MAX_TILES * 32, g_o4[0], g_o4[1], g_o4[2], g_o4[3],
               g_src, g_act_cmp[0], g_act_cmp[1], g_act_cmp[2], g_act_cmp[3], 32, NULL, NULL, NULL, NULL);
    uint64_t t_q4_opt1 = hexagon_sim_read_pcycles();

    const double hmx_ref = (double) (t_hmx_iq4_ref1 - t_hmx_iq4_ref0) / MAX_TILES;
    const double hmx_iq4 = (double) (t_hmx_iq4_opt1 - t_hmx_iq4_opt0) / MAX_TILES;
    const double hmx_q40 = (double) (t_hmx_q40_opt1 - t_hmx_q40_opt0) / MAX_TILES;

    const double i1_ref = (double) (t_i1_ref1 - t_i1_ref0) / MAX_TILES;
    const double i2_ref = (double) (t_i2_ref1 - t_i2_ref0) / MAX_TILES;
    const double i1_opt = (double) (t_i1_opt1 - t_i1_opt0) / MAX_TILES;
    const double i2_opt = (double) (t_i2_opt1 - t_i2_opt0) / MAX_TILES;
    const double i4_opt = (double) (t_i4_opt1 - t_i4_opt0) / MAX_TILES;
    const double q1_opt = (double) (t_q1_opt1 - t_q1_opt0) / MAX_TILES;
    const double q2_opt = (double) (t_q2_opt1 - t_q2_opt0) / MAX_TILES;
    const double q4_opt = (double) (t_q4_opt1 - t_q4_opt0) / MAX_TILES;

    printf("BENCH HMX IQ4_NL (64t): before=%.2f cyc/t | after=%.2f cyc/t (%.3fx) | Q4_0=%.2f cyc/t\n",
           hmx_ref, hmx_iq4, hmx_ref / hmx_iq4, hmx_q40);
    printf("BENCH HVX IQ4_NL before (64t): 32x1=%.2f cyc/t | 32x2=%.2f cyc/t | 2x32x2=%.2f cyc/t\n",
           i1_ref, i2_ref, 2.0 * i2_ref);
    printf("BENCH HVX IQ4_NL after  (64t): 32x1=%.2f cyc/t (%.3fx) | 32x2=%.2f cyc/t (%.3fx) | 32x4=%.2f cyc/t (%.3fx vs 2x32x2)\n",
           i1_opt, i1_ref / i1_opt, i2_opt, i2_ref / i2_opt, i4_opt, (2.0 * i2_ref) / i4_opt);
    printf("BENCH HVX Q4_0   ref    (64t): 32x1=%.2f cyc/t | 32x2=%.2f cyc/t | 32x4=%.2f cyc/t\n",
           q1_opt, q2_opt, q4_opt);
    printf("RESULT: %s\n", fail ? "FAIL" : "PASS");
    return fail;
}
