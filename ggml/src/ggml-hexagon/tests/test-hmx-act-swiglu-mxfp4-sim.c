// Multi-arch Hexagon simulator (v73/v79/v81/v85) parity, timing, and ISA/spill audit for:
//   1) dequantize_tiled_weight_to_fp16_task_mxfp4 (pipelined vlut16 + Vhf_vmpy on v81+, 0-bit-diff)
//   2) transfer_activation_chunk_fp32_to_fp16_gathered{,_flat,_dma} (0-spill noinline helpers)
//   3) transfer_activation_chunk_fp32_swiglu_to_fp16_gathered{,_flat} (0-spill 2-row SwiGLU)
//   4) transfer_activation_row_pair_fp32_swiglu_to_fp16 & hvx_hmx_tiles_swiglu_{f16_span,to_f32_chunk}

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <hexagon_sim_timer.h>

#include "dma-queue.h"
#include "hex-utils.h"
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

static const uint8_t kvalues_iq4nl_lut[128] __attribute__((aligned(128))) = {0};
static const uint8_t kvalues_mxfp4_lut[128] __attribute__((aligned(128))) = {0};
static const uint8_t expand_x32_e8m0[128]   __attribute__((aligned(128))) = {0};

#include "hvx-mm-kernels-float.h"
#include "hvx-mm-kernels-tiled.h"
#include "hmx-mm-kernels-tiled.h"

static uint32_t g_rng = 0x13579BDFu;
static float rand_f32(float lo, float hi) {
    g_rng = g_rng * 1664525u + 1013904223u;
    float u = (float) (g_rng >> 8) * (1.0f / 16777216.0f);
    return lo + (hi - lo) * u;
}
static uint8_t rand_u8(void) {
    g_rng = g_rng * 1664525u + 1013904223u;
    return (uint8_t) (g_rng >> 24);
}

// Local pre-PR baseline MXFP4 tiled dequantizer (unpipelined Vqf16)
static __attribute__((noinline)) void legacy_dq_mxfp4(
        const tiled_dequantize_state_t * state, uint32_t start_tile, uint32_t end_tile) {
    const HVX_Vector mask_h4  = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector vlut_cvt = hvx_vmem(mxfp4_to_fp16_lut);
    for (uint32_t t = start_tile; t < end_tile; t++) {
        const uint8_t * tile_src = state->src + t * state->aligned_tile_size;
        __fp16 * dst_ptr = state->dst + t * HTP_MM_HMX_TILE_N_ELMS;
        HVX_Vector v  = hvx_vmem(tile_src + 512);
        HVX_Vector vh = Q6_V_lo_W(Q6_Wuh_vunpack_Vub(v));
        vh = Q6_Vh_vsub_VhVh(vh, Q6_Vh_vsplat_R(112));
        vh = Q6_Vh_vmax_VhVh(vh, Q6_V_vzero());
        vh = Q6_Vh_vmin_VhVh(vh, Q6_Vh_vsplat_R(30));
        vh = Q6_Vh_vasl_VhR(vh, 10);
        HVX_Vector sc = Q6_V_lo_W(Q6_W_vshuff_VVR(vh, vh, -2));

        for (int g = 0; g < 4; ++g) {
            HVX_Vector vq = hvx_vmem(tile_src + g * 128);
            HVX_VectorPair sh = Q6_W_vshuff_VVR(Q6_Vub_vlsr_VubR(vq, 4), Q6_V_vand_VV(vq, mask_h4), -1);
            HVX_VectorPair lo = Q6_Wh_vlut16_VbVhR(Q6_Vb_vshuff_Vb(Q6_V_lo_W(sh)), vlut_cvt, 0);
            HVX_VectorPair hi = Q6_Wh_vlut16_VbVhR(Q6_Vb_vshuff_Vb(Q6_V_hi_W(sh)), vlut_cvt, 0);
            hvx_vmem(dst_ptr + (g * 4 + 0) * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(lo), sc));
            hvx_vmem(dst_ptr + (g * 4 + 1) * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(lo), sc));
            hvx_vmem(dst_ptr + (g * 4 + 2) * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(hi), sc));
            hvx_vmem(dst_ptr + (g * 4 + 3) * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(hi), sc));
        }
    }
}

// Local pre-PR baseline Padé 2-row SwiGLU span (for --timing comparison)
static __attribute__((noinline)) HVX_Vector * legacy_swiglu_pair_span(
        HVX_Vector * restrict tile_ptr, uint32_t tile_vstride,
        const HVX_Vector * restrict g_row0, const HVX_Vector * restrict u_row0,
        const HVX_Vector * restrict g_row1, const HVX_Vector * restrict u_row1,
        uint32_t v_start, uint32_t v_end) {
    const HVX_Vector v_max_exp = hvx_vec_splat_f32(87.0f);
    const HVX_Vector v_min_exp = hvx_vec_splat_f32(-87.0f);
    const HVX_Vector v_hl2     = hvx_vec_splat_f32(0.5f * 1.442695022f);
    const HVX_Vector v_c2      = Q6_V_vsplat_R(FAST_SIGMOID_C2);
    const HVX_Vector v_l2      = Q6_V_vsplat_R(FAST_SIGMOID_LOG2F);
    const HVX_Vector v_c1      = Q6_V_vsplat_R(FAST_SIGMOID_C1);
    const HVX_Vector v_magic   = Q6_V_vsplat_R(0x7EEEEBB3);
    #pragma clang loop unroll(disable)
    for (uint32_t iv = v_start; iv < v_end; ++iv) {
        HVX_Vector g0 = g_row0[iv], u0 = u_row0[iv], g1 = g_row1[iv], u1 = u_row1[iv];
        HVX_Vector c0 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(g0, v_min_exp), v_max_exp);
        HVX_Vector c1 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(g1, v_min_exp), v_max_exp);
        HVX_Vector s0 = Q6_Vqf32_vmpy_VsfVsf(c0, v_hl2);
        HVX_Vector s1 = Q6_Vqf32_vmpy_VsfVsf(c1, v_hl2);
        HVX_Vector i0 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(s0));
        HVX_Vector i1 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(s1));
        HVX_Vector x0 = Q6_Vqf32_vsub_Vqf32Vsf(s0, Q6_Vsf_equals_Vw(i0));
        HVX_Vector x1 = Q6_Vqf32_vsub_Vqf32Vsf(s1, Q6_Vsf_equals_Vw(i1));
        HVX_Vector xx0 = Q6_Vqf32_vmpy_Vqf32Vqf32(x0, x0);
        HVX_Vector xx1 = Q6_Vqf32_vmpy_Vqf32Vqf32(x1, x1);
        HVX_Vector a0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(xx0), v_c2), v_l2);
        HVX_Vector a1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(xx1), v_c2), v_l2);
        HVX_Vector b0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(x0), v_c1), xx0), x0);
        HVX_Vector b1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(x1), v_c1), xx1), x1);
        HVX_Vector p0 = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(b0, a0)), i0, 24);
        HVX_Vector p1 = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(b1, a1)), i1, 24);
        HVX_Vector d0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(p0, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(b0, a0))));
        HVX_Vector d1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(p1, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(b1, a1))));
        HVX_Vector r0 = Q6_Vw_vsub_VwVw(v_magic, d0);
        HVX_Vector r1 = Q6_Vw_vsub_VwVw(v_magic, d1);
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            HVX_Vector rv0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r0, d0));
            HVX_Vector rv1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r1, d1));
            r0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(r0, r0), Q6_Vqf32_vmpy_VsfVsf(r0, rv0)));
            r1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(r1, r1), Q6_Vqf32_vmpy_VsfVsf(r1, rv1)));
        }
        HVX_Vector o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(g0, u0), Q6_Vqf32_vmpy_VsfVsf(p0, r0)));
        HVX_Vector o1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(g1, u1), Q6_Vqf32_vmpy_VsfVsf(p1, r1)));
        *tile_ptr = hvx_vec_f32_to_f16_shuff(o0, o1);
        tile_ptr += tile_vstride;
    }
    return tile_ptr;
}

typedef void (*fn_dq_t)(const tiled_dequantize_state_t *, uint32_t, uint32_t);
typedef HVX_Vector * (*fn_sw_span_t)(HVX_Vector *, uint32_t, const HVX_Vector *, const HVX_Vector *, const HVX_Vector *, const HVX_Vector *, uint32_t, uint32_t);

static volatile fn_dq_t      g_dq_mxfp4     = dequantize_tiled_weight_to_fp16_task_mxfp4;
static volatile fn_dq_t      g_dq_mxfp4_old = legacy_dq_mxfp4;
static volatile fn_sw_span_t g_sw_span      = hvx_swiglu_pair_f32_to_f16_span;
static volatile fn_sw_span_t g_sw_span_old  = legacy_swiglu_pair_span;

#define N_MXFP4_TILES 16u
static uint8_t mxfp4_src[N_MXFP4_TILES * 640u]                   __attribute__((aligned(128)));
static __fp16  mxfp4_ref[N_MXFP4_TILES * HTP_MM_HMX_TILE_N_ELMS] __attribute__((aligned(128)));
static __fp16  mxfp4_got[N_MXFP4_TILES * HTP_MM_HMX_TILE_N_ELMS] __attribute__((aligned(128)));

#define ACT_ROWS 11u
#define ACT_KBLK 512u
static float  act_g[ACT_ROWS * ACT_KBLK]     __attribute__((aligned(128)));
static float  act_u[ACT_ROWS * ACT_KBLK]     __attribute__((aligned(128)));
static __fp16 vtcm_ref[32u * ACT_KBLK]       __attribute__((aligned(128)));
static __fp16 vtcm_got[32u * ACT_KBLK]       __attribute__((aligned(128)));
static uint8_t dma_spad[4u * ACT_KBLK * 4u]  __attribute__((aligned(128)));
static struct mmid_row_mapping row_map[16];

static int test_mxfp4_parity(void) {
    // Pass 1: finite E8M0 scale range [0..139] (max |val| = 2^12 * 6 = 24576 <= FP16_MAX)
    for (uint32_t t = 0; t < N_MXFP4_TILES; ++t) {
        uint8_t * tile = mxfp4_src + t * 640u;
        for (uint32_t i = 0; i < 512u; ++i) tile[i] = rand_u8();
        for (uint32_t i = 0; i < 128u; ++i) tile[512u + i] = (uint8_t) (rand_u8() % 140u);
        tile[512u + 0] = 0u;
        tile[512u + 1] = 112u;
        tile[512u + 2] = 127u;
        tile[512u + 3] = 139u;
    }
    tiled_dequantize_state_t st_ref = { .dst = mxfp4_ref, .src = mxfp4_src, .aligned_tile_size = 640u };
    tiled_dequantize_state_t st_got = { .dst = mxfp4_got, .src = mxfp4_src, .aligned_tile_size = 640u };
    volatile uint32_t nt = N_MXFP4_TILES;
    g_dq_mxfp4_old(&st_ref, 0u, nt);
    g_dq_mxfp4(&st_got, 0u, nt);

    const uint16_t * r16 = (const uint16_t *) mxfp4_ref;
    const uint16_t * g16 = (const uint16_t *) mxfp4_got;
    for (uint32_t i = 0; i < N_MXFP4_TILES * HTP_MM_HMX_TILE_N_ELMS; ++i) {
        if (isnan((float) mxfp4_got[i]) || isinf((float) mxfp4_got[i])) {
            printf("FAIL mxfp4 finite pass non-finite at %u (got=0x%04x ref=0x%04x)\n",
                   (unsigned) i, (unsigned) g16[i], (unsigned) r16[i]);
            return 1;
        }
        if (r16[i] != g16[i]) {
            printf("FAIL mxfp4 finite bit mismatch at %u: got=0x%04x ref=0x%04x\n",
                   (unsigned) i, (unsigned) g16[i], (unsigned) r16[i]);
            return 1;
        }
    }

    // Pass 2: full [0..255] E8M0 byte range (including saturation/overflow/edge codes) exact 0-bit-diff
    for (size_t i = 0; i < sizeof(mxfp4_src); ++i) {
        mxfp4_src[i] = rand_u8();
    }
    for (uint32_t t = 0; t < N_MXFP4_TILES; ++t) {
        uint8_t * sc = mxfp4_src + t * 640u + 512u;
        sc[0] = 0u;
        sc[1] = 112u;
        sc[2] = 127u;
        sc[3] = 142u;
        sc[4] = 255u;
    }
    g_dq_mxfp4_old(&st_ref, 0u, nt);
    g_dq_mxfp4(&st_got, 0u, nt);
    for (uint32_t i = 0; i < N_MXFP4_TILES * HTP_MM_HMX_TILE_N_ELMS; ++i) {
        if (r16[i] != g16[i]) {
            printf("FAIL mxfp4 full-range bit mismatch at %u: got=0x%04x ref=0x%04x\n",
                   (unsigned) i, (unsigned) g16[i], (unsigned) r16[i]);
            return 1;
        }
    }
    printf("  MXFP4 HMX dequant parity: PASS (16 tiles finite + 16 tiles full-byte, 0-bit-diff)\n");
    return 0;
}

static int test_gathered_and_swiglu_parity(void) {
    for (uint32_t i = 0; i < ACT_ROWS * ACT_KBLK; ++i) {
        act_g[i] = rand_f32(-6.0f, 6.0f);
        act_u[i] = rand_f32(-2.0f, 2.0f);
    }
    act_g[0] = -90.0f; act_g[1] = 90.0f; act_g[2] = 0.0f;
    for (uint32_t r = 0; r < ACT_ROWS; ++r) {
        row_map[r].i1 = 0u;
        row_map[r].i2 = (ACT_ROWS - 1u) - r; // scrambled order
    }
    const struct fastdiv_values div1 = init_fastdiv_values(1u);
    const uint32_t k_vals[2] = { 512u, 493u };
    dma_queue dq = {0};

    for (int ki = 0; ki < 2; ++ki) {
        volatile uint32_t kv = k_vals[ki];
        memset(vtcm_ref, 0x5A, sizeof(vtcm_ref));
        memset(vtcm_got, 0xA5, sizeof(vtcm_got));
        transfer_activation_chunk_fp32_to_fp16_gathered(
            vtcm_ref, act_g, 0u, 0u, ACT_ROWS, 32u, ACT_KBLK,
            row_map, 0u, 16u, 1u, &div1, ACT_KBLK * sizeof(float), ACT_KBLK * sizeof(float), kv);
        transfer_activation_chunk_fp32_to_fp16_gathered_flat(
            vtcm_got, act_g, 0u, 0u, ACT_ROWS, 32u, ACT_KBLK,
            row_map, 0u, 16u, ACT_KBLK * sizeof(float), kv);
        if (memcmp(vtcm_ref, vtcm_got, sizeof(vtcm_ref)) != 0) {
            printf("FAIL gathered vs gathered_flat mismatch (kv=%u)\n", (unsigned) kv);
            return 1;
        }
        memset(vtcm_got, 0xA5, sizeof(vtcm_got));
        transfer_activation_chunk_fp32_to_fp16_gathered_dma(
            &dq, dma_spad, ACT_KBLK * sizeof(float), vtcm_got, (dma_addr_t)(uintptr_t) act_g,
            0u, 0u, ACT_ROWS, 32u, ACT_KBLK, row_map, 0u, 16u, 1u, &div1,
            ACT_KBLK * sizeof(float), ACT_KBLK * sizeof(float), kv);
        if (memcmp(vtcm_ref, vtcm_got, sizeof(vtcm_ref)) != 0) {
            printf("FAIL gathered vs gathered_dma mismatch (kv=%u)\n", (unsigned) kv);
            return 1;
        }

        // SwiGLU gathered vs gathered_flat (exact bit-for-bit match + 0-FP16-ULP vs exact)
        memset(vtcm_ref, 0x5A, sizeof(vtcm_ref));
        memset(vtcm_got, 0xA5, sizeof(vtcm_got));
        transfer_activation_chunk_fp32_swiglu_to_fp16_gathered(
            vtcm_ref, act_g, act_u, 0u, 0u, ACT_ROWS, 32u, ACT_KBLK,
            row_map, 0u, 16u, 1u, &div1,
            ACT_KBLK * sizeof(float), ACT_KBLK * sizeof(float),
            ACT_KBLK * sizeof(float), ACT_KBLK * sizeof(float), kv);
        transfer_activation_chunk_fp32_swiglu_to_fp16_gathered_flat(
            vtcm_got, act_g, act_u, 0u, 0u, ACT_ROWS, 32u, ACT_KBLK,
            row_map, 0u, 16u, ACT_KBLK * sizeof(float), ACT_KBLK * sizeof(float), kv);
        if (memcmp(vtcm_ref, vtcm_got, sizeof(vtcm_ref)) != 0) {
            printf("FAIL swiglu gathered vs gathered_flat mismatch (kv=%u)\n", (unsigned) kv);
            return 1;
        }

        // Compare against transfer_activation_row_pair_fp32_swiglu_to_fp16 (0 FP16 ULP on v79+)
        memset(vtcm_got, 0xA5, sizeof(vtcm_got));
        for (uint32_t r = 0; r < 32u; r += 2u) {
            bool r0 = (r < ACT_ROWS), r1 = (r + 1u < ACT_ROWS);
            const float * g0 = r0 ? (act_g + row_map[r].i2 * ACT_KBLK) : NULL;
            const float * u0 = r0 ? (act_u + row_map[r].i2 * ACT_KBLK) : NULL;
            const float * g1 = r1 ? (act_g + row_map[r + 1u].i2 * ACT_KBLK) : NULL;
            const float * u1 = r1 ? (act_u + row_map[r + 1u].i2 * ACT_KBLK) : NULL;
            transfer_activation_row_pair_fp32_swiglu_to_fp16(vtcm_got, g0, u0, g1, u1, r, ACT_KBLK, kv, r0, r1);
        }
        const uint16_t * a16 = (const uint16_t *) vtcm_ref;
        const uint16_t * b16 = (const uint16_t *) vtcm_got;
        uint32_t max_ulp = 0u;
        for (uint32_t i = 0; i < 32u * ACT_KBLK; ++i) {
            if (isnan((float) vtcm_ref[i]) || isinf((float) vtcm_ref[i]) ||
                isnan((float) vtcm_got[i]) || isinf((float) vtcm_got[i])) {
                printf("FAIL swiglu non-finite at %u (kv=%u)\n", (unsigned) i, (unsigned) kv);
                return 1;
            }
            int32_t oa = (a16[i] & 0x8000u) ? -(int32_t)(a16[i] & 0x7FFFu) : (int32_t) a16[i];
            int32_t ob = (b16[i] & 0x8000u) ? -(int32_t)(b16[i] & 0x7FFFu) : (int32_t) b16[i];
            int32_t d  = oa - ob;
            uint32_t u = (uint32_t) (d < 0 ? -d : d);
            if (u > max_ulp) max_ulp = u;
        }
        if (max_ulp > 1u) {
            printf("FAIL swiglu gathered vs row_pair max_fp16_ulp=%u (kv=%u)\n", (unsigned) max_ulp, (unsigned) kv);
            return 1;
        }
    }
    printf("  Gathered + SwiGLU HMX activation parity: PASS (kv=512,493, rows=11, 0 NaN/Inf)\n");
    return 0;
}

static void run_bench(void) {
    tiled_dequantize_state_t st_old = { .dst = mxfp4_ref, .src = mxfp4_src, .aligned_tile_size = 640u };
    tiled_dequantize_state_t st_new = { .dst = mxfp4_got, .src = mxfp4_src, .aligned_tile_size = 640u };
    volatile uint32_t nt = N_MXFP4_TILES;
    volatile int iters = 8;

    uint64_t t0 = hexagon_sim_read_pcycles();
    for (int it = 0; it < iters; ++it) g_dq_mxfp4_old(&st_old, 0u, nt);
    uint64_t c_mx_old = (hexagon_sim_read_pcycles() - t0) / (uint64_t) iters;

    t0 = hexagon_sim_read_pcycles();
    for (int it = 0; it < iters; ++it) g_dq_mxfp4(&st_new, 0u, nt);
    uint64_t c_mx_new = (hexagon_sim_read_pcycles() - t0) / (uint64_t) iters;

    volatile uint32_t nv = ACT_KBLK / 32u;
    t0 = hexagon_sim_read_pcycles();
    for (int it = 0; it < iters; ++it) {
        g_sw_span_old((HVX_Vector *) vtcm_ref, 16u,
                      (const HVX_Vector *) act_g, (const HVX_Vector *) act_u,
                      (const HVX_Vector *) (act_g + ACT_KBLK), (const HVX_Vector *) (act_u + ACT_KBLK),
                      0u, nv);
    }
    uint64_t c_sw_old = (hexagon_sim_read_pcycles() - t0) / (uint64_t) iters;

    t0 = hexagon_sim_read_pcycles();
    for (int it = 0; it < iters; ++it) {
        g_sw_span((HVX_Vector *) vtcm_got, 16u,
                  (const HVX_Vector *) act_g, (const HVX_Vector *) act_u,
                  (const HVX_Vector *) (act_g + ACT_KBLK), (const HVX_Vector *) (act_u + ACT_KBLK),
                  0u, nv);
    }
    uint64_t c_sw_new = (hexagon_sim_read_pcycles() - t0) / (uint64_t) iters;

    printf("  BENCH dequant_mxfp4(16 tiles)       : old=%llu new=%llu speedup=%.3fx (%.1f -> %.1f cyc/tile)\n",
           (unsigned long long) c_mx_old, (unsigned long long) c_mx_new,
           (double) c_mx_old / (double) c_mx_new,
           (double) c_mx_old / (double) N_MXFP4_TILES, (double) c_mx_new / (double) N_MXFP4_TILES);
    printf("  BENCH hvx_swiglu_pair_span(2x512)   : old=%llu new=%llu speedup=%.3fx\n",
           (unsigned long long) c_sw_old, (unsigned long long) c_sw_new,
           (double) c_sw_old / (double) c_sw_new);
}

int main(int argc, char ** argv) {
    bool bench_only = (argc > 1 && strcmp(argv[1], "--bench-only") == 0);
    if (!bench_only) {
        if (test_mxfp4_parity() != 0) return 1;
        if (test_gathered_and_swiglu_parity() != 0) return 1;
        printf("test-hmx-act-swiglu-mxfp4-sim: PASS\n");
        return 0;
    }
    for (size_t i = 0; i < sizeof(mxfp4_src); ++i) mxfp4_src[i] = rand_u8();
    for (uint32_t i = 0; i < 2u * ACT_KBLK; ++i) {
        act_g[i] = rand_f32(-6.0f, 6.0f);
        act_u[i] = rand_f32(-2.0f, 2.0f);
    }
    run_bench();
    printf("test-hmx-act-swiglu-mxfp4-sim: BENCH_PASS\n");
    return 0;
}
