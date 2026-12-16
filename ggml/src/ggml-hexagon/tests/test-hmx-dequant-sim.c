// Multi-arch Hexagon simulator (v73 / v79 / v81 / v85) bit-exact parity,
// zero-spill audit & cycle benchmark for HMX tiled FP16 dequantizers:
//   - Q3_K (standard & compact: 128B-aligned, 64B-aligned, unaligned)
//   - Q5_K
//   - Q6_K
//   - Q8_0
//   - Q2_K
//   - Q4_1 / Q4_K

#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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

static const uint8_t kvalues_iq4nl_lut[128] __attribute__((aligned(128))) = {0};
static const uint8_t kvalues_mxfp4_lut[128] __attribute__((aligned(128))) = {0};
static const uint8_t expand_x32_e8m0[128]   __attribute__((aligned(128))) = {0};

#include "hvx-mm-kernels-tiled.h"
#include "hmx-mm-kernels-tiled.h"

#define N_TILES 64u
#define N_Q3K_GROUPS 8u /* 8 groups * 8 tiles = 64 tiles */

static uint32_t g_rng = 0x2468ACE1u;
static inline uint32_t xorshift32(void) {
    uint32_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng = x;
    return x;
}

static uint16_t fp16_ptr_to_u16(const __fp16 * p) {
    uint16_t u;
    memcpy(&u, p, 2);
    return u;
}

static float rand_scale_f32(void) {
    // Representative normal FP16 scales in [-1.0, 1.0] excluding tiny subnormals
    static const float table[16] = {
        0.00390625f, -0.0078125f, 0.015625f, -0.03125f,
        0.046875f,   -0.0625f,    0.09375f,  -0.125f,
        0.1875f,     -0.25f,      0.375f,    -0.5f,
        0.01171875f, -0.0234375f, 0.0703125f, 0.625f,
    };
    return table[xorshift32() & 15u];
}

// ---------- Buffers ----------
static uint8_t g_q3k_src[N_TILES * 512u]  __attribute__((aligned(128)));
static uint8_t g_q3kc_src[N_Q3K_GROUPS * HTP_Q3K_COMPACT_GROUP_BYTES + 256u] __attribute__((aligned(128)));
static uint8_t g_q5k_src[N_TILES * 768u]  __attribute__((aligned(128)));
static uint8_t g_q6k_src[N_TILES * 896u]  __attribute__((aligned(128)));
static uint8_t g_q80_src[N_TILES * 1152u] __attribute__((aligned(128)));
static uint8_t g_q2k_src[N_TILES * 384u]  __attribute__((aligned(128)));
static uint8_t g_q41_src[N_TILES * 640u]  __attribute__((aligned(128)));

static __fp16 g_dst_opt[N_TILES * HTP_MM_HMX_TILE_N_ELMS] __attribute__((aligned(128)));
static __fp16 g_dst_ref[N_TILES * HTP_MM_HMX_TILE_N_ELMS] __attribute__((aligned(128)));

// ---------- Reference baseline implementations (direct match to pre-opt kernels) ----------
static __attribute__((noinline)) void ref_hmx_q3_k(
        const tiled_dequantize_state_t * state, uint32_t start_tile, uint32_t end_tile) {
    const HVX_Vector mask_03  = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector vlut_cvt = hvx_vmem(q3_k_to_fp16_lut);
    for (uint32_t t = start_tile; t < end_tile; ++t) {
        const HVX_Vector * vptr = (const HVX_Vector *) (state->src + (size_t) t * state->aligned_tile_size);
        HVX_VectorPair vp_sc = Q6_W_vshuff_VVR(vptr[3], vptr[3], -2);
        HVX_Vector sc0 = Q6_V_lo_W(vp_sc);
        HVX_Vector sc1 = Q6_V_hi_W(vp_sc);
        HVX_Vector v_neg = vptr[2];
        HVX_Vector * dst = (HVX_Vector *) (state->dst + (size_t) t * HTP_MM_HMX_TILE_N_ELMS);
        for (int g = 0; g < 8; ++g) {
            HVX_Vector l = unpack_q3_k_low2_plane(vptr[g >> 2], g, mask_03);
            HVX_Vector idx = Q6_V_vandor_VQR(l, Q6_Q_vand_VR(v_neg, 0x01010101u << g), 0x04040404);
            HVX_VectorPair f = Q6_Wh_vlut16_VbVhR(idx, vlut_cvt, 0);
            HVX_VectorPair p = Q6_Wh_vshuffoe_VhVh(Q6_V_hi_W(f), Q6_V_lo_W(f));
            HVX_Vector sc = (g < 4) ? sc0 : sc1;
            dst[2 * g + 0] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(p), sc));
            dst[2 * g + 1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(p), sc));
        }
    }
}

static __attribute__((noinline)) void ref_hmx_q3_k_compact(
        const tiled_dequantize_state_t * state, uint32_t start_group, uint32_t end_group) {
    const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector vlut_cvt = hvx_vmem(q3_k_to_fp16_lut);
    const HVX_VectorPred first_half = Q6_Q_vsetq_R(64);
    const size_t slab_bytes = state->row_stride * HTP_MM_HMX_TILE_N_COLS;
    for (uint32_t i = start_group; i < end_group; ++i) {
        const uint32_t first_tile = i * 8u;
        const uint32_t slab = fastdiv(first_tile, &state->n_k_tiles_div);
        const uint32_t group_in_slab = (first_tile - slab * state->n_k_tiles) / 8u;
        const uint8_t * group = state->src + slab * slab_bytes + group_in_slab * HTP_Q3K_COMPACT_GROUP_BYTES;
        HVX_Vector v_d, v_low0, v_low1, v_high;
        q3_k_compact_load_scales(group, first_half, &v_d, &v_low0, &v_low1, &v_high);
        HVX_Vector * dst = (HVX_Vector *) (state->dst + (size_t) first_tile * HTP_MM_HMX_TILE_N_ELMS);
        for (int kt = 0; kt < 8; ++kt) {
            const uint8_t * tile = group + kt * (HTP_Q3K_COMPACT_QUANTS_BYTES / 8);
            const HVX_Vector v_D = q3_k_compact_scales((kt & 2) ? v_low1 : v_low0, v_high, v_d, kt);
            HVX_VectorPair vp_sc = Q6_W_vshuff_VVR(v_D, v_D, -2);
            HVX_Vector sc0 = Q6_V_lo_W(vp_sc);
            HVX_Vector sc1 = Q6_V_hi_W(vp_sc);
            HVX_Vector v_q0 = hvx_vmemu(tile);
            HVX_Vector v_q1 = hvx_vmemu(tile + 128);
            HVX_Vector v_neg = hvx_vmemu(tile + 256);
            HVX_Vector * d = dst + kt * 16;
            for (int g = 0; g < 8; ++g) {
                HVX_Vector l = unpack_q3_k_low2_plane((g < 4) ? v_q0 : v_q1, g, mask_03);
                HVX_Vector idx = Q6_V_vandor_VQR(l, Q6_Q_vand_VR(v_neg, 0x01010101u << g), 0x04040404);
                HVX_VectorPair f = Q6_Wh_vlut16_VbVhR(idx, vlut_cvt, 0);
                HVX_VectorPair p = Q6_Wh_vshuffoe_VhVh(Q6_V_hi_W(f), Q6_V_lo_W(f));
                HVX_Vector sc = (g < 4) ? sc0 : sc1;
                d[2 * g + 0] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(p), sc));
                d[2 * g + 1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(p), sc));
            }
        }
    }
}

static __attribute__((noinline)) void ref_hmx_q5_k(
        const tiled_dequantize_state_t * state, uint32_t start_tile, uint32_t end_tile) {
    const HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);
    for (uint32_t t = start_tile; t < end_tile; ++t) {
        const uint8_t * src = state->src + (size_t) t * state->aligned_tile_size;
        HVX_Vector * dst = (HVX_Vector *) (state->dst + (size_t) t * HTP_MM_HMX_TILE_N_ELMS);
        HVX_Vector vso = hvx_vmem(src + 512);
        HVX_Vector v_scale = Q6_Vh_vshuffe_VhVh(vso, vso);
        HVX_Vector v_off = Q6_Vh_vshuffo_VhVh(vso, vso);
        HVX_Vector v_plane = hvx_vmem(src + 640);
        for (int i = 0; i < 4; ++i) {
            HVX_Vector vq = hvx_vmem(src + i * 128);
            HVX_Vector lo = hvx_q5k_or_hibit(Q6_V_vand_VV(vq, mask_h4), v_plane, 2 * i);
            HVX_Vector hi = hvx_q5k_or_hibit(Q6_Vub_vlsr_VubR(vq, 4), v_plane, 2 * i + 1);
            HVX_VectorPair sh = Q6_W_vshuff_VVR(hi, lo, -1);
            HVX_VectorPair p0 = Q6_Wh_vunpack_Vb(Q6_V_lo_W(sh));
            HVX_VectorPair p1 = Q6_Wh_vunpack_Vb(Q6_V_hi_W(sh));
            dst[4 * i + 0] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(p0)), v_scale), v_off));
            dst[4 * i + 1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(p0)), v_scale), v_off));
            dst[4 * i + 2] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(p1)), v_scale), v_off));
            dst[4 * i + 3] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(p1)), v_scale), v_off));
        }
    }
}

static __attribute__((noinline)) void ref_hmx_q6_k(
        const tiled_dequantize_state_t * state, uint32_t start_tile, uint32_t end_tile) {
    const HVX_Vector mask_0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector i32 = Q6_Vb_vsplat_R(32);
    for (uint32_t t = start_tile; t < end_tile; ++t) {
        const HVX_Vector * vptr = (const HVX_Vector *) (state->src + (size_t) t * state->aligned_tile_size);
        HVX_Vector * dst = (HVX_Vector *) (state->dst + (size_t) t * HTP_MM_HMX_TILE_N_ELMS);
        HVX_VectorPair vp_sc = Q6_W_vshuff_VVR(vptr[6], vptr[6], -2);
        HVX_Vector sc0 = Q6_V_lo_W(vp_sc);
        HVX_Vector sc1 = Q6_V_hi_W(vp_sc);
        for (int g = 0; g < 8; ++g) {
            HVX_Vector q = unpack_q6_k_group(vptr, g, mask_0f, mask_03, i32);
            HVX_VectorPair u = Q6_Wh_vunpack_Vb(q);
            HVX_VectorPair p = Q6_W_vdeal_VVR(Q6_V_hi_W(u), Q6_V_lo_W(u), -4);
            HVX_Vector sc = (g < 4) ? sc0 : sc1;
            dst[2 * g + 0] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(p)), sc));
            dst[2 * g + 1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(p)), sc));
        }
    }
}

static __attribute__((noinline)) void ref_hmx_q8_0(
        const tiled_dequantize_state_t * state, uint32_t start_tile, uint32_t end_tile) {
    for (uint32_t t = start_tile; t < end_tile; ++t) {
        const uint8_t * src = state->src + (size_t) t * state->aligned_tile_size;
        HVX_Vector * dst = (HVX_Vector *) (state->dst + (size_t) t * HTP_MM_HMX_TILE_N_ELMS);
        HVX_Vector v_sc = hvx_vmem(src + 1024);
        HVX_Vector v_scale = Q6_V_lo_W(Q6_W_vshuff_VVR(v_sc, v_sc, -2));
        for (int i = 0; i < 8; ++i) {
            HVX_VectorPair p = Q6_Wh_vunpack_Vb(hvx_vmem(src + i * 128));
            dst[2 * i + 0] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(p)), v_scale));
            dst[2 * i + 1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(p)), v_scale));
        }
    }
}

static __attribute__((noinline)) void ref_hmx_q2_k(
        const tiled_dequantize_state_t * state, uint32_t start_tile, uint32_t end_tile) {
    const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector vlut_cvt = hvx_vmem(q3_k_to_fp16_lut);
    for (uint32_t t = start_tile; t < end_tile; ++t) {
        const uint32_t sb_base = t & ~7u;
        HVX_Vector v_d, v_dm;
        q2_k_load_dmin(state->src + sb_base * state->aligned_tile_size, &v_d, &v_dm);
        const uint8_t * tile = state->src + (size_t) t * state->aligned_tile_size;
        HVX_Vector v_sc, v_m;
        q2_k_unpack_scales(tile, v_d, v_dm, &v_sc, &v_m);
        HVX_VectorPair vp_sc = Q6_W_vshuff_VVR(v_sc, v_sc, -2);
        HVX_VectorPair vp_of = Q6_W_vshuff_VVR(v_m,  v_m,  -2);
        const HVX_Vector * vptr = (const HVX_Vector *) tile;
        HVX_Vector * dst = (HVX_Vector *) (state->dst + (size_t) t * HTP_MM_HMX_TILE_N_ELMS);
        for (int g = 0; g < 8; ++g) {
            HVX_Vector l = unpack_q3_k_low2_plane(vptr[g >> 2], g, mask_03);
            HVX_VectorPair f = Q6_Wh_vlut16_VbVhR(l, vlut_cvt, 0);
            HVX_VectorPair p = Q6_Wh_vshuffoe_VhVh(Q6_V_hi_W(f), Q6_V_lo_W(f));
            HVX_Vector sc = (g < 4) ? Q6_V_lo_W(vp_sc) : Q6_V_hi_W(vp_sc);
            HVX_Vector of = (g < 4) ? Q6_V_lo_W(vp_of) : Q6_V_hi_W(vp_of);
            dst[2 * g + 0] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(p), sc), of));
            dst[2 * g + 1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(p), sc), of));
        }
    }
}

static __attribute__((noinline)) void ref_hmx_q4_1(
        const tiled_dequantize_state_t * state, uint32_t start_tile, uint32_t end_tile) {
    const HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);
    for (uint32_t t = start_tile; t < end_tile; ++t) {
        const uint8_t * src = state->src + (size_t) t * state->aligned_tile_size;
        HVX_Vector * dst = (HVX_Vector *) (state->dst + (size_t) t * HTP_MM_HMX_TILE_N_ELMS);
        HVX_Vector vso = hvx_vmem(src + 512);
        HVX_Vector v_scale = Q6_Vh_vshuffe_VhVh(vso, vso);
        HVX_Vector v_off = Q6_Vh_vshuffo_VhVh(vso, vso);
        for (int i = 0; i < 4; ++i) {
            HVX_Vector vq = hvx_vmem(src + i * 128);
            HVX_VectorPair sh = Q6_W_vshuff_VVR(Q6_Vub_vlsr_VubR(vq, 4), Q6_V_vand_VV(vq, mask_h4), -1);
            HVX_VectorPair p0 = Q6_Wh_vunpack_Vb(Q6_V_lo_W(sh));
            HVX_VectorPair p1 = Q6_Wh_vunpack_Vb(Q6_V_hi_W(sh));
            dst[4 * i + 0] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(p0)), v_scale), v_off));
            dst[4 * i + 1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(p0)), v_scale), v_off));
            dst[4 * i + 2] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(p1)), v_scale), v_off));
            dst[4 * i + 3] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(p1)), v_scale), v_off));
        }
    }
}

// ---------- Non-inline wrappers for spill & cycle audit ----------
__attribute__((noinline)) void wrap_hmx_q3_k(const tiled_dequantize_state_t * s, uint32_t a, uint32_t b) {
    dequantize_tiled_weight_to_fp16_task_q3_k(s, a, b);
}
__attribute__((noinline)) void wrap_hmx_q3_k_compact(const tiled_dequantize_state_t * s, uint32_t a, uint32_t b) {
    dequantize_compact_q3_k_to_fp16_task(s, a, b);
}
__attribute__((noinline)) void wrap_hmx_q5_k(const tiled_dequantize_state_t * s, uint32_t a, uint32_t b) {
    dequantize_tiled_weight_to_fp16_task_q5_k(s, a, b);
}
__attribute__((noinline)) void wrap_hmx_q6_k(const tiled_dequantize_state_t * s, uint32_t a, uint32_t b) {
    dequantize_tiled_weight_to_fp16_task_q6_k(s, a, b);
}
__attribute__((noinline)) void wrap_hmx_q8_0(const tiled_dequantize_state_t * s, uint32_t a, uint32_t b) {
    dequantize_tiled_weight_to_fp16_task_q8_0(s, a, b);
}
__attribute__((noinline)) void wrap_hmx_q2_k(const tiled_dequantize_state_t * s, uint32_t a, uint32_t b) {
    dequantize_tiled_weight_to_fp16_task_q2_k(s, a, b);
}
__attribute__((noinline)) void wrap_hmx_q4_1(const tiled_dequantize_state_t * s, uint32_t a, uint32_t b) {
    dequantize_tiled_weight_to_fp16_task_q4_1(s, a, b);
}

static void init_buffers(void) {
    for (uint32_t t = 0; t < N_TILES; ++t) {
        // Q3_K: 384B quants + 128B (64 fp16 scales)
        uint8_t * p3 = g_q3k_src + t * 512u;
        for (uint32_t i = 0; i < 384u; ++i) p3[i] = (uint8_t) xorshift32();
        __fp16 * s3 = (__fp16 *) (p3 + 384u);
        for (int i = 0; i < 64; ++i) s3[i] = (__fp16) rand_scale_f32();

        // Q5_K: 512B low4 + 128B (32 scale/off pairs) + 128B hibit plane
        uint8_t * p5 = g_q5k_src + t * 768u;
        for (uint32_t i = 0; i < 512u; ++i) p5[i] = (uint8_t) xorshift32();
        __fp16 * s5 = (__fp16 *) (p5 + 512u);
        for (int i = 0; i < 64; ++i) s5[i] = (__fp16) rand_scale_f32();
        for (uint32_t i = 0; i < 128u; ++i) p5[640u + i] = (uint8_t) xorshift32();

        // Q6_K: 768B quants + 128B (64 fp16 scales)
        uint8_t * p6 = g_q6k_src + t * 896u;
        for (uint32_t i = 0; i < 768u; ++i) p6[i] = (uint8_t) xorshift32();
        __fp16 * s6 = (__fp16 *) (p6 + 768u);
        for (int i = 0; i < 64; ++i) s6[i] = (__fp16) rand_scale_f32();

        // Q8_0: 1024B signed bytes + 64B (32 fp16 scales) padded to 1152B
        uint8_t * p8 = g_q80_src + t * 1152u;
        for (uint32_t i = 0; i < 1024u; ++i) p8[i] = (uint8_t) xorshift32();
        __fp16 * s8 = (__fp16 *) (p8 + 1024u);
        for (int i = 0; i < 32; ++i) s8[i] = (__fp16) rand_scale_f32();
        memset(p8 + 1088u, 0, 64u);

        // Q2_K: 256B quants + 64B scales + 16B d/-dmin slice (padded to 384B)
        uint8_t * p2 = g_q2k_src + t * 384u;
        for (uint32_t i = 0; i < 320u; ++i) p2[i] = (uint8_t) xorshift32();
        __fp16 * s2 = (__fp16 *) (p2 + 320u);
        for (int i = 0; i < 8; ++i) s2[i] = (__fp16) rand_scale_f32();
        memset(p2 + 336u, 0, 48u);

        // Q4_1 / Q4_K: 512B nibbles + 128B (32 scale/off pairs)
        uint8_t * p4 = g_q41_src + t * 640u;
        for (uint32_t i = 0; i < 512u; ++i) p4[i] = (uint8_t) xorshift32();
        __fp16 * s4 = (__fp16 *) (p4 + 512u);
        for (int i = 0; i < 64; ++i) s4[i] = (__fp16) rand_scale_f32();
    }

    // Q3_K_COMPACT: 8 groups * 3520B (alternating 128B-aligned and 64B-aligned!)
    for (uint32_t g = 0; g < N_Q3K_GROUPS; ++g) {
        uint8_t * grp = g_q3kc_src + g * HTP_Q3K_COMPACT_GROUP_BYTES;
        for (uint32_t i = 0; i < HTP_Q3K_COMPACT_QUANTS_BYTES; ++i) grp[i] = (uint8_t) xorshift32();
        __fp16 * d = (__fp16 *) (grp + HTP_Q3K_COMPACT_QUANTS_BYTES);
        for (int i = 0; i < 32; ++i) d[i] = (__fp16) rand_scale_f32();
        for (uint32_t i = HTP_Q3K_COMPACT_SCALES_OFFSET; i < HTP_Q3K_COMPACT_GROUP_BYTES; ++i) {
            grp[i] = (uint8_t) xorshift32();
        }
    }
}

static int compare_fp16(const char * tag, uint32_t n_tiles, int * out_max_ulp) {
    const uint32_t n_elms = n_tiles * HTP_MM_HMX_TILE_N_ELMS;
    int bit_diffs = 0;
    int max_ulp = 0;
    for (uint32_t i = 0; i < n_elms; ++i) {
        uint16_t a = fp16_ptr_to_u16(&g_dst_opt[i]);
        uint16_t b = fp16_ptr_to_u16(&g_dst_ref[i]);
        if (a != b) {
            // Treat +0.0 and -0.0 carefully; record exact bit diffs
            int ulp = (a > b) ? (int)(a - b) : (int)(b - a);
            if (ulp > max_ulp) max_ulp = ulp;
            if (bit_diffs < 4) {
                printf("  [%s] diff @%u: opt=0x%04x (%g) ref=0x%04x (%g)\n",
                       tag, (unsigned) i, a, (float) g_dst_opt[i], b, (float) g_dst_ref[i]);
            }
            bit_diffs++;
        }
    }
    if (out_max_ulp) *out_max_ulp = max_ulp;
    return bit_diffs;
}

static int run_tile_bench(
        const char * name,
        const uint8_t * src,
        uint32_t aligned_tile_size,
        void (*opt_fn)(const tiled_dequantize_state_t *, uint32_t, uint32_t),
        void (*ref_fn)(const tiled_dequantize_state_t *, uint32_t, uint32_t)) {
    tiled_dequantize_state_t st;
    memset(&st, 0, sizeof(st));
    st.src = src;
    st.aligned_tile_size = aligned_tile_size;
    st.n_k_tiles = N_TILES;
    st.n_k_tiles_div = init_fastdiv_values(N_TILES);

    st.dst = g_dst_ref;
    ref_fn(&st, 0, N_TILES);

    st.dst = g_dst_opt;
    opt_fn(&st, 0, N_TILES); // warmup

    int max_ulp = 0;
    int diffs = compare_fp16(name, N_TILES, &max_ulp);

    uint64_t t0 = hexagon_sim_read_pcycles();
    opt_fn(&st, 0, N_TILES);
    uint64_t t1 = hexagon_sim_read_pcycles();

    double cyc_per_tile = (double)(t1 - t0) / (double) N_TILES;
    printf("  %-16s: %7llu pcyc (%6.2f cyc/tile) | bit_diff=%d max_ulp=%d\n",
           name, (unsigned long long)(t1 - t0), cyc_per_tile, diffs, max_ulp);
    return diffs;
}

static int run_q3kc_bench(const char * name, uint32_t byte_off) {
    static uint8_t buf[N_Q3K_GROUPS * HTP_Q3K_COMPACT_GROUP_BYTES + 256u] __attribute__((aligned(128)));
    memcpy(buf + byte_off, g_q3kc_src, N_Q3K_GROUPS * HTP_Q3K_COMPACT_GROUP_BYTES);

    tiled_dequantize_state_t st;
    memset(&st, 0, sizeof(st));
    st.src = buf + byte_off;
    st.n_k_tiles = N_Q3K_GROUPS * 8u;
    st.n_k_tiles_div = init_fastdiv_values(st.n_k_tiles);
    st.row_stride = (N_Q3K_GROUPS * HTP_Q3K_COMPACT_GROUP_BYTES + 127u) / 32u;

    st.dst = g_dst_ref;
    ref_hmx_q3_k_compact(&st, 0, N_Q3K_GROUPS);

    st.dst = g_dst_opt;
    wrap_hmx_q3_k_compact(&st, 0, N_Q3K_GROUPS); // warmup

    int max_ulp = 0;
    int diffs = compare_fp16(name, N_TILES, &max_ulp);

    uint64_t t0 = hexagon_sim_read_pcycles();
    wrap_hmx_q3_k_compact(&st, 0, N_Q3K_GROUPS);
    uint64_t t1 = hexagon_sim_read_pcycles();

    double cyc_per_tile = (double)(t1 - t0) / (double) N_TILES;
    printf("  %-16s: %7llu pcyc (%6.2f cyc/tile) | bit_diff=%d max_ulp=%d\n",
           name, (unsigned long long)(t1 - t0), cyc_per_tile, diffs, max_ulp);
    return diffs;
}

static int run_edge_tests(void) {
    int diffs = 0;
    tiled_dequantize_state_t st;

    // 1. Single-tile (start_tile=3, end_tile=4) and empty (start=4, end=4) checks
    struct {
        const char * name;
        const uint8_t * src;
        uint32_t stride;
        void (*opt_fn)(const tiled_dequantize_state_t *, uint32_t, uint32_t);
        void (*ref_fn)(const tiled_dequantize_state_t *, uint32_t, uint32_t);
    } cases[] = {
        { "edge1_Q3_K", g_q3k_src, 512u,  wrap_hmx_q3_k, ref_hmx_q3_k },
        { "edge1_Q5_K", g_q5k_src, 768u,  wrap_hmx_q5_k, ref_hmx_q5_k },
        { "edge1_Q6_K", g_q6k_src, 896u,  wrap_hmx_q6_k, ref_hmx_q6_k },
        { "edge1_Q8_0", g_q80_src, 1152u, wrap_hmx_q8_0, ref_hmx_q8_0 },
    };
    for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); ++c) {
        memset(&st, 0, sizeof(st));
        st.src = cases[c].src;
        st.aligned_tile_size = cases[c].stride;
        memset(g_dst_ref, 0x5A, sizeof(g_dst_ref));
        memset(g_dst_opt, 0x5A, sizeof(g_dst_opt));
        st.dst = g_dst_ref;
        cases[c].ref_fn(&st, 3u, 4u);
        st.dst = g_dst_opt;
        cases[c].opt_fn(&st, 3u, 4u);
        cases[c].opt_fn(&st, 4u, 4u); // empty range no-op
        diffs += compare_fp16(cases[c].name, 6u, NULL);
    }

    // 2. Single-group Q3_K_COMPACT with dst canary right after group (tile 8 untouched)
    memset(&st, 0, sizeof(st));
    st.src = g_q3kc_src;
    st.n_k_tiles = N_Q3K_GROUPS * 8u;
    st.n_k_tiles_div = init_fastdiv_values(st.n_k_tiles);
    st.row_stride = (N_Q3K_GROUPS * HTP_Q3K_COMPACT_GROUP_BYTES + 127u) / 32u;
    memset(g_dst_ref, 0x5A, sizeof(g_dst_ref));
    memset(g_dst_opt, 0x5A, sizeof(g_dst_opt));
    st.dst = g_dst_ref;
    ref_hmx_q3_k_compact(&st, 1u, 2u); // group 1 (64B-aligned)
    st.dst = g_dst_opt;
    wrap_hmx_q3_k_compact(&st, 1u, 2u);
    wrap_hmx_q3_k_compact(&st, 2u, 2u); // empty range no-op
    diffs += compare_fp16("edge1_Q3KC_g1", 24u, NULL);

    return diffs;
}

int main(void) {
    init_buffers();

    int total_diffs = 0;
    printf("=== HMX Tiled Dequantizer Benchmark (N_TILES=%u) ===\n", (unsigned) N_TILES);
    total_diffs += run_tile_bench("HMX_Q3_K",      g_q3k_src, 512u,  wrap_hmx_q3_k, ref_hmx_q3_k);
    total_diffs += run_q3kc_bench("HMX_Q3_K_C0",   0u);
    total_diffs += run_q3kc_bench("HMX_Q3_K_C64",  64u);
    total_diffs += run_q3kc_bench("HMX_Q3_K_C16",  16u);
    total_diffs += run_tile_bench("HMX_Q5_K",      g_q5k_src, 768u,  wrap_hmx_q5_k, ref_hmx_q5_k);
    total_diffs += run_tile_bench("HMX_Q6_K",      g_q6k_src, 896u,  wrap_hmx_q6_k, ref_hmx_q6_k);
    total_diffs += run_tile_bench("HMX_Q8_0",      g_q80_src, 1152u, wrap_hmx_q8_0, ref_hmx_q8_0);
    total_diffs += run_tile_bench("HMX_Q2_K",      g_q2k_src, 384u,  wrap_hmx_q2_k, ref_hmx_q2_k);
    total_diffs += run_tile_bench("HMX_Q4_1",      g_q41_src, 640u,  wrap_hmx_q4_1, ref_hmx_q4_1);
    total_diffs += run_edge_tests();

    if (total_diffs != 0) {
        printf("FAIL: total_diffs=%d\n", total_diffs);
        return 1;
    }
    printf("PASS: all HMX tiled dequantizers 0-bit-diff!\n");
    return 0;
}
