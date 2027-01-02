// Multi-arch Hexagon simulator (v73 / v75 / v79 / v81 / v85) parity, zero-spill
// audit, XQF32/qf32-mix audit & cycle benchmark for UE5M3 group-16 NPU-native quants:
//   - IQ2_NL_G16 (2.500 bpw,  640 B / 32x64 tile)
//   - IQ3_NL_G16 (3.500 bpw,  896 B / 32x64 tile)
//   - IQ5_NL_G16 (5.500 bpw, 1408 B / 32x64 tile)
// Side-by-side cycle benchmarks vs Q2_K, Q3_K, Q4_0, IQ4_NL at K=2048 & K=512.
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
#define GGML_COMMON_IMPL_C
#include "ggml-common.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "matmul-ops.h"
#include "q3k-compact.h"

static const uint8_t __attribute__((aligned(VLEN))) kvalues_iq4nl_lut[128] = {
    0x81, 0, 0x98, 0, 0xAD, 0, 0xBF, 0, 0xCF, 0, 0xDD, 0, 0xEA, 0, 0xF6, 0,
    0x01, 0, 0x0D, 0, 0x19, 0, 0x26, 0, 0x35, 0, 0x45, 0, 0x59, 0, 0x71, 0,
};
static const uint8_t kvalues_mxfp4_lut[128] __attribute__((aligned(128))) = {0};
static const uint8_t expand_x32_e8m0[128]   __attribute__((aligned(128))) = {0};

#include "hvx-mm-kernels-tiled.h"
#include "hmx-mm-kernels-tiled.h"
#include "hvx-quant.h"

#define BENCH_K    2048u
#define VERIF_K    256u
#define BENCH_KT32 (BENCH_K / 32u)
#define BENCH_KT64 (BENCH_K / 64u)
#define BENCH_SB   (BENCH_K / 256u)

static uint32_t g_rng = 0x13579BDFu;
static inline uint32_t rng_u32(void) {
    uint32_t x = g_rng;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    g_rng = x;
    return x;
}
static inline float rng_f32(float lo, float hi) {
    return lo + (hi - lo) * ((float)(rng_u32() & 0x00FFFFFFu) / (float)0x01000000u);
}
static inline uint16_t f32_to_f16_bits(float f) {
    __fp16 h = (__fp16) f;
    uint16_t b;
    memcpy(&b, &h, 2);
    return b;
}
static inline double f16_bits_to_f64(uint16_t bits) {
    __fp16 h;
    memcpy(&h, &bits, 2);
    return (double)(float)h;
}
static inline double ue5m3_to_f64(uint8_t d) {
    return f16_bits_to_f64((uint16_t)((uint16_t)d << 7));
}
static inline uint8_t rng_ue5m3(void) {
    // Valid non-NaN/Inf range: exponent 1..22 -> d in [8..183] (~1e-4 .. 64.0)
    // Keep reasonable magnitude [0x10..0x78] (~1e-4 .. 0.5)
    return (uint8_t)(0x18u + (rng_u32() % 0x58u));
}

// Noinline wrappers for exact symbol-level HVX spill & instruction audits
__attribute__((noinline)) void wrap_hmx_iq2_nl_g16(const tiled_dequantize_state_t * restrict st, uint32_t s, uint32_t e) { dequantize_tiled_weight_to_fp16_task_iq2_nl_g16(st, s, e); }
__attribute__((noinline)) void wrap_hmx_iq3_nl_g16(const tiled_dequantize_state_t * restrict st, uint32_t s, uint32_t e) { dequantize_tiled_weight_to_fp16_task_iq3_nl_g16(st, s, e); }
__attribute__((noinline)) void wrap_hmx_iq5_nl_g16(const tiled_dequantize_state_t * restrict st, uint32_t s, uint32_t e) { dequantize_tiled_weight_to_fp16_task_iq5_nl_g16(st, s, e); }
__attribute__((noinline)) void wrap_hmx_iq4_nl(const tiled_dequantize_state_t * restrict st, uint32_t s, uint32_t e)     { dequantize_tiled_weight_to_fp16_task_iq4_nl(st, s, e); }
__attribute__((noinline)) void wrap_hmx_q4_0(const tiled_dequantize_state_t * restrict st, uint32_t s, uint32_t e)       { dequantize_tiled_weight_to_fp16_task_q4_0(st, s, e); }
__attribute__((noinline)) void wrap_hmx_q2_k(const tiled_dequantize_state_t * restrict st, uint32_t s, uint32_t e)       { dequantize_tiled_weight_to_fp16_task_q2_k(st, s, e); }
__attribute__((noinline)) void wrap_hmx_q3_k(const tiled_dequantize_state_t * restrict st, uint32_t s, uint32_t e)       { dequantize_tiled_weight_to_fp16_task_q3_k(st, s, e); }

#define DEF_HVX_WRAPPERS(TAG) \
__attribute__((noinline)) void wrap_hvx_##TAG##_32x1(const uint32_t n, float * restrict s, const void * restrict vx, const void * restrict vy, uint32_t vr, const float * restrict sz) { tiled_vec_dot_##TAG##_32x1(n, s, vx, vy, vr, sz); } \
__attribute__((noinline)) void wrap_hvx_##TAG##_32x2(const uint32_t n, float * restrict s0, float * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t vr, const float * restrict sz0, const float * restrict sz1) { tiled_vec_dot_##TAG##_32x2(n, s0, s1, vx, vy0, vy1, vr, sz0, sz1); } \
__attribute__((noinline)) void wrap_hvx_##TAG##_32x4(const uint32_t n, float * restrict s0, float * restrict s1, float * restrict s2, float * restrict s3, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, const void * restrict vy2, const void * restrict vy3, uint32_t vr, const float * restrict sz0, const float * restrict sz1, const float * restrict sz2, const float * restrict sz3) { tiled_vec_dot_##TAG##_32x4(n, s0, s1, s2, s3, vx, vy0, vy1, vy2, vy3, vr, sz0, sz1, sz2, sz3); }

DEF_HVX_WRAPPERS(iq2_nl_g16)
DEF_HVX_WRAPPERS(iq3_nl_g16)
DEF_HVX_WRAPPERS(iq5_nl_g16)
DEF_HVX_WRAPPERS(iq4nl)
DEF_HVX_WRAPPERS(q4_0)
DEF_HVX_WRAPPERS(q2_k)
DEF_HVX_WRAPPERS(q3_k)

__attribute__((noinline)) void wrap_get_rows_flat_iq2_nl_g16(float * restrict dst, const void * restrict src, uint32_t n)  { hvx_dequantize_row_flat_iq2_nl_g16_f32(dst, src, n); }
__attribute__((noinline)) void wrap_get_rows_tiled_iq2_nl_g16(float * dst, const uint8_t * src, uint32_t nt, uint32_t st, uint32_t r) { hvx_dequantize_row_tiled_iq2_nl_g16_f32(dst, src, nt, st, r); }
__attribute__((noinline)) void wrap_get_rows_flat_iq3_nl_g16(float * restrict dst, const void * restrict src, uint32_t n)  { hvx_dequantize_row_flat_iq3_nl_g16_f32(dst, src, n); }
__attribute__((noinline)) void wrap_get_rows_tiled_iq3_nl_g16(float * dst, const uint8_t * src, uint32_t nt, uint32_t st, uint32_t r) { hvx_dequantize_row_tiled_iq3_nl_g16_f32(dst, src, nt, st, r); }
__attribute__((noinline)) void wrap_get_rows_flat_iq5_nl_g16(float * restrict dst, const void * restrict src, uint32_t n)  { hvx_dequantize_row_flat_iq5_nl_g16_f32(dst, src, n); }
__attribute__((noinline)) void wrap_get_rows_tiled_iq5_nl_g16(float * dst, const uint8_t * src, uint32_t nt, uint32_t st, uint32_t r) { hvx_dequantize_row_tiled_iq5_nl_g16_f32(dst, src, nt, st, r); }
__attribute__((noinline)) void wrap_get_rows_flat_iq4_nl(float * restrict dst, const void * restrict src, uint32_t n)  { hvx_dequantize_row_flat_iq4_nl_f32(dst, src, n); }
__attribute__((noinline)) void wrap_get_rows_tiled_iq4_nl(float * dst, const uint8_t * src, uint32_t nt, uint32_t st, uint32_t r) { hvx_dequantize_row_tiled_iq4_nl_f32(dst, src, nt, st, r); }

typedef void (*fn1_t)(const uint32_t, float * restrict, const void * restrict, const void * restrict, uint32_t, const float * restrict);
typedef void (*fn2_t)(const uint32_t, float * restrict, float * restrict, const void * restrict, const void * restrict, const void * restrict, uint32_t, const float * restrict, const float * restrict);
typedef void (*fn4_t)(const uint32_t, float * restrict, float * restrict, float * restrict, float * restrict,
                      const void * restrict, const void * restrict, const void * restrict,
                      const void * restrict, const void * restrict, uint32_t,
                      const float * restrict, const float * restrict,
                      const float * restrict, const float * restrict);

// Indirect volatile function pointers (Rule 6ad: prevent inlining & verify real ABI register allocation)
static volatile fn1_t p_iq2g16_1 = wrap_hvx_iq2_nl_g16_32x1;
static volatile fn2_t p_iq2g16_2 = wrap_hvx_iq2_nl_g16_32x2;
static volatile fn4_t p_iq2g16_4 = wrap_hvx_iq2_nl_g16_32x4;
static volatile fn1_t p_iq3g16_1 = wrap_hvx_iq3_nl_g16_32x1;
static volatile fn2_t p_iq3g16_2 = wrap_hvx_iq3_nl_g16_32x2;
static volatile fn4_t p_iq3g16_4 = wrap_hvx_iq3_nl_g16_32x4;
static volatile fn1_t p_iq5g16_1 = wrap_hvx_iq5_nl_g16_32x1;
static volatile fn2_t p_iq5g16_2 = wrap_hvx_iq5_nl_g16_32x2;
static volatile fn4_t p_iq5g16_4 = wrap_hvx_iq5_nl_g16_32x4;
static volatile fn1_t p_iq4nl_1  = wrap_hvx_iq4nl_32x1;
static volatile fn2_t p_iq4nl_2  = wrap_hvx_iq4nl_32x2;
static volatile fn4_t p_iq4nl_4  = wrap_hvx_iq4nl_32x4;
static volatile fn1_t p_q40_1    = wrap_hvx_q4_0_32x1;
static volatile fn2_t p_q40_2    = wrap_hvx_q4_0_32x2;
static volatile fn4_t p_q40_4    = wrap_hvx_q4_0_32x4;
static volatile fn1_t p_q2k_1    = wrap_hvx_q2_k_32x1;
static volatile fn2_t p_q2k_2    = wrap_hvx_q2_k_32x2;
static volatile fn4_t p_q2k_4    = wrap_hvx_q2_k_32x4;
static volatile fn1_t p_q3k_1    = wrap_hvx_q3_k_32x1;
static volatile fn2_t p_q3k_2    = wrap_hvx_q3_k_32x2;
static volatile fn4_t p_q3k_4    = wrap_hvx_q3_k_32x4;

static uint8_t g_w_iq2g16[BENCH_KT64 * 640u]  __attribute__((aligned(128)));
static uint8_t g_w_iq3g16[BENCH_KT64 * 896u]  __attribute__((aligned(128)));
static uint8_t g_w_iq5g16[BENCH_KT64 * 1408u] __attribute__((aligned(128)));
static uint8_t g_w_iq4nl [BENCH_KT32 * 640u]  __attribute__((aligned(128)));
static uint8_t g_w_q40   [BENCH_KT32 * 640u]  __attribute__((aligned(128)));
static uint8_t g_w_q3k   [BENCH_KT32 * 512u]  __attribute__((aligned(128)));
static uint8_t g_w_q2k   [BENCH_SB * 2688u]   __attribute__((aligned(128)));
static uint8_t g_w_q2k_h [BENCH_KT32 * 384u]  __attribute__((aligned(128)));

static block_iq2_nl_g16 g_flat_iq2g16[32][VERIF_K / 16u];
static block_iq3_nl_g16 g_flat_iq3g16[32][VERIF_K / 16u];
static block_iq4_nl     g_flat_iq4nl [32][VERIF_K / 32u];
static block_iq5_nl_g16 g_flat_iq5g16[32][VERIF_K / 16u];

static float   g_act_f32[4][BENCH_K] __attribute__((aligned(128)));
static uint8_t g_act_cmp[4][(BENCH_K / 128u) * HTP_MM_ACT_B128_SIZE_Q8_COMPACT] __attribute__((aligned(128)));
static uint8_t g_act_s16[4][BENCH_SB * HTP_MM_ACT_SB256_SIZE_Q8_1_S16] __attribute__((aligned(128)));
static __fp16  g_hmx_out[BENCH_KT32 * HTP_MM_HMX_TILE_N_ELMS] __attribute__((aligned(128)));
static float   g_row_out[VERIF_K] __attribute__((aligned(128)));
static float   g_out[4][32] __attribute__((aligned(128)));
static float   g_sz [4][32] __attribute__((aligned(128)));

static void pack_iq2_g16_tiles(uint8_t * dst_tiles, const block_iq2_nl_g16 flat[32][VERIF_K / 16u], uint32_t K) {
    const uint32_t nt = K / 64u;
    memset(dst_tiles, 0, (size_t) nt * 640u);
    for (uint32_t kt = 0; kt < nt; ++kt) {
        uint8_t * tile = dst_tiles + kt * 640u;
        for (uint32_t row = 0; row < 32u; ++row) {
            for (int qidx = 0; qidx < 4; ++qidx) {
                const block_iq2_nl_g16 * blk = &flat[row][4u * kt + (uint32_t)qidx];
                uint8_t * out = tile + qidx * 128 + 4 * row;
                for (int g = 0; g < 4; ++g) {
                    const uint8_t b = blk->qs[g];
                    const int sh = 2 * g;
                    out[0] |= (uint8_t)(((b >> 0) & 3u) << sh);
                    out[1] |= (uint8_t)(((b >> 2) & 3u) << sh);
                    out[2] |= (uint8_t)(((b >> 4) & 3u) << sh);
                    out[3] |= (uint8_t)(((b >> 6) & 3u) << sh);
                }
                tile[512 + qidx * 32 + row] = blk->d;
            }
        }
    }
}

static void pack_iq3_g16_tiles(uint8_t * dst_tiles, const block_iq3_nl_g16 flat[32][VERIF_K / 16u], uint32_t K) {
    const uint32_t nt = K / 64u;
    memset(dst_tiles, 0, (size_t) nt * 896u);
    for (uint32_t kt = 0; kt < nt; ++kt) {
        uint8_t * tile = dst_tiles + kt * 896u;
        for (uint32_t row = 0; row < 32u; ++row) {
            for (int half = 0; half < 2; ++half) {
                uint8_t * hdst = tile + half * 384;
                uint8_t * ph   = hdst + 256 + 4 * row;
                for (int sub = 0; sub < 2; ++sub) {
                    const int qidx = 2 * half + sub;
                    const block_iq3_nl_g16 * blk = &flat[row][4u * kt + (uint32_t)qidx];
                    uint8_t * out = hdst + sub * 128 + 4 * row;
                    for (int g = 0; g < 4; ++g) {
                        const uint8_t b = blk->qs[g];
                        const int sh = 2 * g;
                        out[0] |= (uint8_t)(((b >> 0) & 3u) << sh);
                        out[1] |= (uint8_t)(((b >> 2) & 3u) << sh);
                        out[2] |= (uint8_t)(((b >> 4) & 3u) << sh);
                        out[3] |= (uint8_t)(((b >> 6) & 3u) << sh);

                        const int group = sub * 4 + g;
                        const uint8_t h4 = (uint8_t)((blk->qs[4 + (g >> 1)] >> (4 * (g & 1))) & 0x0Fu);
                        ph[0] |= (uint8_t)(((h4 >> 0) & 1u) << group);
                        ph[1] |= (uint8_t)(((h4 >> 1) & 1u) << group);
                        ph[2] |= (uint8_t)(((h4 >> 2) & 1u) << group);
                        ph[3] |= (uint8_t)(((h4 >> 3) & 1u) << group);
                    }
                    tile[768 + qidx * 32 + row] = blk->d;
                }
            }
        }
    }
}

static void pack_iq5_g16_tiles(uint8_t * dst_tiles, const block_iq5_nl_g16 flat[32][VERIF_K / 16u], uint32_t K) {
    const uint32_t nt = K / 64u;
    memset(dst_tiles, 0, (size_t) nt * 1408u);
    for (uint32_t kt = 0; kt < nt; ++kt) {
        uint8_t * tile = dst_tiles + kt * 1408u;
        for (uint32_t row = 0; row < 32u; ++row) {
            for (int half = 0; half < 2; ++half) {
                uint8_t * hlo = tile + half * 512;
                uint8_t * ph  = tile + 1024 + half * 128 + 4 * row;
                for (int sub = 0; sub < 2; ++sub) {
                    const int qidx = 2 * half + sub;
                    const block_iq5_nl_g16 * blk = &flat[row][4u * kt + (uint32_t)qidx];
                    for (int g = 0; g < 4; ++g) {
                        const int group = sub * 4 + g;
                        uint8_t * out = hlo + (group >> 1) * 128 + 4 * row;
                        const int sh = (group & 1) * 4;
                        const uint8_t b0 = blk->ql[2 * g + 0];
                        const uint8_t b1 = blk->ql[2 * g + 1];
                        out[0] |= (uint8_t)((b0 & 0x0Fu) << sh);
                        out[1] |= (uint8_t)((b0 >> 4)    << sh);
                        out[2] |= (uint8_t)((b1 & 0x0Fu) << sh);
                        out[3] |= (uint8_t)((b1 >> 4)    << sh);

                        const uint8_t h4 = (uint8_t)((blk->qh[g >> 1] >> (4 * (g & 1))) & 0x0Fu);
                        ph[0] |= (uint8_t)(((h4 >> 0) & 1u) << group);
                        ph[1] |= (uint8_t)(((h4 >> 1) & 1u) << group);
                        ph[2] |= (uint8_t)(((h4 >> 2) & 1u) << group);
                        ph[3] |= (uint8_t)(((h4 >> 3) & 1u) << group);
                    }
                    tile[1280 + qidx * 32 + row] = blk->d;
                }
            }
        }
    }
}

static void pack_iq4_nl_tiles(uint8_t * dst_tiles, const block_iq4_nl flat[32][VERIF_K / 32u], uint32_t K) {
    const uint32_t nt = K / 32u;
    memset(dst_tiles, 0, (size_t) nt * 640u);
    for (uint32_t kt = 0; kt < nt; ++kt) {
        uint8_t * tile = dst_tiles + (size_t) kt * 640u;
        uint16_t * sc = (uint16_t *) (tile + 512u);
        for (uint32_t row = 0; row < 32u; ++row) {
            const block_iq4_nl * blk = &flat[row][kt];
            memcpy(&sc[row], &blk->d, sizeof(uint16_t));
            uint8_t vals[32];
            for (int j = 0; j < 16; ++j) {
                vals[j +  0] = blk->qs[j] & 0x0Fu;
                vals[j + 16] = blk->qs[j] >> 4;
            }
            for (int g = 0; g < 4; ++g) {
                for (int c = 0; c < 4; ++c) {
                    const uint8_t lo = vals[g * 8 + c * 2 + 0];
                    const uint8_t hi = vals[g * 8 + c * 2 + 1];
                    tile[g * 128 + c * 32 + row] = (uint8_t) (lo | (hi << 4));
                }
            }
        }
    }
}

static void init_data(void) {
    for (int r = 0; r < 4; ++r) {
        for (uint32_t i = 0; i < BENCH_K; ++i) g_act_f32[r][i] = rng_f32(-2.0f, 2.0f);
        quantize_row_f32_q8_compact_tiled(g_act_f32[r], g_act_cmp[r], BENCH_K);
        quantize_row_f32_q8_1_s16_tiled(g_act_f32[r], g_act_s16[r], BENCH_K);
        for (int i = 0; i < 32; ++i) g_sz[r][i] = rng_f32(-1.0f, 1.0f);
    }
    for (uint32_t row = 0; row < 32u; ++row) {
        for (uint32_t b = 0; b < VERIF_K / 16u; ++b) {
            // Exercise all-zero row (row 0), zero-scale blocks, and subnormal scales (d=1)
            const uint8_t d2 = (row == 0) ? 0u : ((row == 17 && b == 3) ? 0u : ((row == 5 && b == 1) ? 1u : rng_ue5m3()));
            const uint8_t d3 = (row == 1) ? 0u : ((row == 31 && b == 7) ? 0u : ((row == 6 && b == 2) ? 1u : rng_ue5m3()));
            const uint8_t d5 = (row == 2) ? 0u : ((row == 23 && b == 9) ? 0u : ((row == 7 && b == 3) ? 1u : rng_ue5m3()));
            g_flat_iq2g16[row][b].d = d2;
            for (int g = 0; g < 4; ++g) g_flat_iq2g16[row][b].qs[g] = (uint8_t)(rng_u32() & 0xFFu);
            g_flat_iq3g16[row][b].d = d3;
            for (int g = 0; g < 6; ++g) g_flat_iq3g16[row][b].qs[g] = (uint8_t)(rng_u32() & 0xFFu);
            g_flat_iq5g16[row][b].d = d5;
            for (int g = 0; g < 8; ++g) g_flat_iq5g16[row][b].ql[g] = (uint8_t)(rng_u32() & 0xFFu);
            for (int g = 0; g < 2; ++g) g_flat_iq5g16[row][b].qh[g] = (uint8_t)(rng_u32() & 0xFFu);
        }
    }
    pack_iq2_g16_tiles(g_w_iq2g16, g_flat_iq2g16, VERIF_K);
    pack_iq3_g16_tiles(g_w_iq3g16, g_flat_iq3g16, VERIF_K);
    pack_iq5_g16_tiles(g_w_iq5g16, g_flat_iq5g16, VERIF_K);

    for (uint32_t row = 0; row < 32u; ++row) {
        for (uint32_t b = 0; b < VERIF_K / 32u; ++b) {
            const float d_f = (row == 3u || (row == 19u && b == 2u)) ? 0.0f : ((row == 8u && b == 4u) ? 5.0e-4f : rng_f32(-0.5f, 0.5f));
            const uint16_t d16 = f32_to_f16_bits(d_f);
            memcpy(&g_flat_iq4nl[row][b].d, &d16, sizeof(uint16_t));
            for (int j = 0; j < 16; ++j) g_flat_iq4nl[row][b].qs[j] = (uint8_t)(rng_u32() & 0xFFu);
        }
    }
    pack_iq4_nl_tiles(g_w_iq4nl, g_flat_iq4nl, VERIF_K);

    for (uint32_t kt = VERIF_K / 64u; kt < BENCH_KT64; ++kt) {
        memcpy(g_w_iq2g16 + kt * 640u,  g_w_iq2g16 + (kt % (VERIF_K / 64u)) * 640u,  640u);
        memcpy(g_w_iq3g16 + kt * 896u,  g_w_iq3g16 + (kt % (VERIF_K / 64u)) * 896u,  896u);
        memcpy(g_w_iq5g16 + kt * 1408u, g_w_iq5g16 + (kt % (VERIF_K / 64u)) * 1408u, 1408u);
    }
    for (uint32_t kt = VERIF_K / 32u; kt < BENCH_KT32; ++kt) {
        memcpy(g_w_iq4nl + kt * 640u, g_w_iq4nl + (kt % (VERIF_K / 32u)) * 640u, 640u);
    }
    for (uint32_t kt = 0; kt < BENCH_KT32; ++kt) {
        uint8_t * q4 = g_w_q40 + kt * 640u;
        for (uint32_t i = 0; i < 512u; ++i) q4[i] = (uint8_t)(rng_u32() & 0xFFu);
        uint16_t * sc4 = (uint16_t *)(q4 + 512u);
        for (int j = 0; j < 64; ++j) sc4[j] = f32_to_f16_bits(rng_f32(-0.5f, 0.5f));

        uint8_t * q3 = g_w_q3k + kt * 512u;
        for (uint32_t i = 0; i < 384u; ++i) q3[i] = (uint8_t)(rng_u32() & 0xFFu);
        uint16_t * sc3 = (uint16_t *)(q3 + 384u);
        for (int j = 0; j < 64; ++j) sc3[j] = f32_to_f16_bits(rng_f32(-0.25f, 0.25f));

        uint8_t * q2 = g_w_q2k + kt * 336u;
        for (uint32_t i = 0; i < 320u; ++i) q2[i] = (uint8_t)(rng_u32() & 0xFFu);
        uint16_t * dm2 = (uint16_t *)(q2 + 320u);
        for (int j = 0; j < 8; ++j) dm2[j] = f32_to_f16_bits(rng_f32(-0.5f, 0.5f));
        memcpy(g_w_q2k_h + kt * 384u, q2, 336u);
    }
}

static inline int8_t get_g16_kv(int kind, uint32_t row, uint32_t b16, uint32_t j16) {
    if (kind == 2) {
        const uint8_t q = (g_flat_iq2g16[row][b16].qs[j16 >> 2] >> (2 * (j16 & 3))) & 3u;
        return kvalues_iq2nl[q];
    } else if (kind == 3) {
        const uint8_t lo2 = (g_flat_iq3g16[row][b16].qs[j16 >> 2] >> (2 * (j16 & 3))) & 3u;
        const uint8_t hi1 = (g_flat_iq3g16[row][b16].qs[4 + (j16 >> 3)] >> (j16 & 7)) & 1u;
        return kvalues_iq3nl[lo2 | (hi1 << 2)];
    } else {
        const uint8_t lo4 = (g_flat_iq5g16[row][b16].ql[j16 >> 1] >> (4 * (j16 & 1))) & 0x0Fu;
        const uint8_t hi1 = (g_flat_iq5g16[row][b16].qh[j16 >> 3] >> (j16 & 7)) & 1u;
        return kvalues_iq5nl[lo4 | (hi1 << 4)];
    }
}

static inline uint8_t get_g16_d(int kind, uint32_t row, uint32_t b16) {
    if (kind == 2) return g_flat_iq2g16[row][b16].d;
    if (kind == 3) return g_flat_iq3g16[row][b16].d;
    return g_flat_iq5g16[row][b16].d;
}

static int verify_hmx(const char * name, int kind, uint32_t K) {
    tiled_dequantize_state_t st;
    memset(&st, 0, sizeof(st));
    st.src = (kind == 2) ? g_w_iq2g16 : (kind == 3 ? g_w_iq3g16 : (kind == 4 ? g_w_iq4nl : g_w_iq5g16));
    st.dst = g_hmx_out;
    st.aligned_tile_size = (kind == 2) ? 640u : (kind == 3 ? 896u : (kind == 4 ? 640u : 1408u));

    if (kind == 2)      wrap_hmx_iq2_nl_g16(&st, 0, K / 64u);
    else if (kind == 3) wrap_hmx_iq3_nl_g16(&st, 0, K / 64u);
    else if (kind == 4) wrap_hmx_iq4_nl(&st, 0, K / 32u);
    else                wrap_hmx_iq5_nl_g16(&st, 0, K / 64u);

    int fails = 0;
    float max_err = 0.0f;
    for (uint32_t kt32 = 0; kt32 < K / 32u; ++kt32) {
        const __fp16 * tile_out = g_hmx_out + kt32 * 1024u;
        for (uint32_t row = 0; row < 32u; ++row) {
            for (uint32_t j = 0; j < 32u; ++j) {
                uint16_t d_f16_bits;
                int8_t kv;
                if (kind == 4) {
                    memcpy(&d_f16_bits, &g_flat_iq4nl[row][kt32].d, sizeof(uint16_t));
                    const uint8_t q = (j < 16u) ? (g_flat_iq4nl[row][kt32].qs[j] & 0x0Fu)
                                                : (g_flat_iq4nl[row][kt32].qs[j - 16u] >> 4);
                    kv = kvalues_iq4nl[q];
                } else {
                    const uint32_t b16 = kt32 * 2u + (j >> 4);
                    const uint32_t j16 = j & 15u;
                    d_f16_bits = (uint16_t)((uint16_t)get_g16_d(kind, row, b16) << 7);
                    kv = get_g16_kv(kind, row, b16, j16);
                }
                __fp16 dh;
                memcpy(&dh, &d_f16_bits, 2);
                const __fp16 expected_h = (__fp16)((__fp16)kv * dh);
                const uint32_t idx = (j >> 1) * 64u + row * 2u + (j & 1u);
                const float got = (float) tile_out[idx];
                const float exp = (float) expected_h;
                if (!isfinite(got)) { fails++; continue; }
                const float err = fabsf(got - exp);
                if (err > max_err) max_err = err;
                if (err > 1e-3f * (fabsf(exp) + 1.0f)) fails++;
            }
        }
    }
    printf("[VERIFY HMX ] %-10s (K=%3u): max_abs_err=%.3e fails=%d %s\n",
           name, (unsigned)K, (double)max_err, fails, fails == 0 ? "OK" : "FAIL");
    return fails;
}

static void ref_dot_fp64(double * out, int kind, const uint8_t * act_cmp, uint32_t K) {
    const struct htp_q8_compact_b128 * y = (const struct htp_q8_compact_b128 *) act_cmp;
    for (uint32_t row = 0; row < 32u; ++row) {
        double acc = 0.0;
        for (uint32_t b32 = 0; b32 < K / 32u; ++b32) {
            const struct htp_q8_compact_b128 * yb = y + (b32 >> 2);
            const uint32_t sub = b32 & 3u;
            const int8_t * aq = yb->q + sub * 32u;
            const double da = f16_bits_to_f64((uint16_t)(yb->ds_f16[sub] & 0xFFFFu));
            if (kind == 4) {
                uint16_t d16;
                memcpy(&d16, &g_flat_iq4nl[row][b32].d, sizeof(uint16_t));
                const double dw = f16_bits_to_f64(d16);
                int32_t dot = 0;
                for (uint32_t j = 0; j < 16u; ++j) {
                    const uint8_t q = g_flat_iq4nl[row][b32].qs[j];
                    dot += (int32_t)kvalues_iq4nl[q & 0x0Fu] * (int32_t)aq[j];
                    dot += (int32_t)kvalues_iq4nl[q >> 4]    * (int32_t)aq[j + 16u];
                }
                acc += (double)dot * (dw * da);
            } else {
                for (uint32_t qh = 0; qh < 2u; ++qh) {
                    const uint32_t b16 = b32 * 2u + qh;
                    const double dw = ue5m3_to_f64(get_g16_d(kind, row, b16));
                    int32_t dot = 0;
                    for (uint32_t j16 = 0; j16 < 16u; ++j16) {
                        dot += (int32_t)get_g16_kv(kind, row, b16, j16) * (int32_t)aq[qh * 16u + j16];
                    }
                    acc += (double)dot * (dw * da);
                }
            }
        }
        out[row] = acc;
    }
}

static int verify_hvx_and_get_rows(const char * name, int kind, uint32_t K) {
    int fails = 0;
    const uint8_t * w = (kind == 2) ? g_w_iq2g16 : (kind == 3 ? g_w_iq3g16 : (kind == 4 ? g_w_iq4nl : g_w_iq5g16));
    fn1_t f1 = (kind == 2) ? p_iq2g16_1 : (kind == 3 ? p_iq3g16_1 : (kind == 4 ? p_iq4nl_1 : p_iq5g16_1));
    fn2_t f2 = (kind == 2) ? p_iq2g16_2 : (kind == 3 ? p_iq3g16_2 : (kind == 4 ? p_iq4nl_2 : p_iq5g16_2));
    fn4_t f4 = (kind == 2) ? p_iq2g16_4 : (kind == 3 ? p_iq3g16_4 : (kind == 4 ? p_iq4nl_4 : p_iq5g16_4));
    volatile uint32_t k_arg = K;
    double ref_base[4][32];
    for (int r = 0; r < 4; ++r) ref_dot_fp64(ref_base[r], kind, g_act_cmp[r], K);
    double max_rel = 0.0;

    for (int with_sz = 0; with_sz <= 1; ++with_sz) {
        const uint32_t vr = with_sz ? 19u : 32u;

        memset(g_out[0], 0, sizeof(g_out[0]));
        f1(k_arg, g_out[0], w, g_act_cmp[0], vr, with_sz ? g_sz[0] : NULL);
        for (uint32_t i = 0; i < vr; ++i) {
            if (!isfinite(g_out[0][i])) { fails++; continue; }
            const double ref = ref_base[0][i] + (with_sz ? (double)g_sz[0][i] : 0.0);
            double rel = fabs((double)g_out[0][i] - ref) / (fabs(ref) + 1.0);
            if (rel > max_rel) max_rel = rel;
            if (rel > 2e-4) fails++;
        }

        memset(g_out, 0, sizeof(g_out));
        f2(k_arg, g_out[0], g_out[1], w, g_act_cmp[0], g_act_cmp[1], vr, with_sz ? g_sz[0] : NULL, with_sz ? g_sz[1] : NULL);
        for (int r = 0; r < 2; ++r) {
            for (uint32_t i = 0; i < vr; ++i) {
                if (!isfinite(g_out[r][i])) { fails++; continue; }
                const double ref = ref_base[r][i] + (with_sz ? (double)g_sz[r][i] : 0.0);
                double rel = fabs((double)g_out[r][i] - ref) / (fabs(ref) + 1.0);
                if (rel > max_rel) max_rel = rel;
                if (rel > 2e-4) fails++;
            }
        }

        memset(g_out, 0, sizeof(g_out));
        f4(k_arg, g_out[0], g_out[1], g_out[2], g_out[3], w, g_act_cmp[0], g_act_cmp[1], g_act_cmp[2], g_act_cmp[3], vr,
           with_sz ? g_sz[0] : NULL, with_sz ? g_sz[1] : NULL, with_sz ? g_sz[2] : NULL, with_sz ? g_sz[3] : NULL);
        for (int r = 0; r < 4; ++r) {
            for (uint32_t i = 0; i < vr; ++i) {
                if (!isfinite(g_out[r][i])) { fails++; continue; }
                const double ref = ref_base[r][i] + (with_sz ? (double)g_sz[r][i] : 0.0);
                double rel = fabs((double)g_out[r][i] - ref) / (fabs(ref) + 1.0);
                if (rel > max_rel) max_rel = rel;
                if (rel > 2e-4) fails++;
            }
        }
    }

    int gr_fails = 0;
    for (uint32_t row = 0; row < 32u; row += 7u) {
        float flat_out[VERIF_K];
        if (kind == 2) {
            wrap_get_rows_flat_iq2_nl_g16(flat_out, g_flat_iq2g16[row], K);
            wrap_get_rows_tiled_iq2_nl_g16(g_row_out, g_w_iq2g16, K / 64u, 640u, row);
        } else if (kind == 3) {
            wrap_get_rows_flat_iq3_nl_g16(flat_out, g_flat_iq3g16[row], K);
            wrap_get_rows_tiled_iq3_nl_g16(g_row_out, g_w_iq3g16, K / 64u, 896u, row);
        } else if (kind == 4) {
            wrap_get_rows_flat_iq4_nl(flat_out, g_flat_iq4nl[row], K);
            wrap_get_rows_tiled_iq4_nl(g_row_out, g_w_iq4nl, K / 32u, 640u, row);
        } else {
            wrap_get_rows_flat_iq5_nl_g16(flat_out, g_flat_iq5g16[row], K);
            wrap_get_rows_tiled_iq5_nl_g16(g_row_out, g_w_iq5g16, K / 64u, 1408u, row);
        }
        for (uint32_t k = 0; k < K; ++k) {
            if (!isfinite(flat_out[k]) || !isfinite(g_row_out[k]) || fabs(flat_out[k] - g_row_out[k]) > 1e-5f) {
                gr_fails++;
            }
        }
    }

    printf("[VERIFY HVX ] %-10s (K=%3u, 32x1/2/4 + sz + partial + GET_ROWS): max_rel=%.3e fails=%d gr_fails=%d %s\n",
           name, (unsigned)K, max_rel, fails, gr_fails, (fails == 0 && gr_fails == 0) ? "OK" : "FAIL");
    return fails + gr_fails;
}

static __attribute__((noinline)) void ref_flat_iq2_nl_g16_scalar(float * restrict dst_ptr, const void * restrict src_ptr, uint32_t n) {
    const uint32_t nb = n / QK2_NL_G16;
    const block_iq2_nl_g16 * restrict src = (const block_iq2_nl_g16 *) src_ptr;
    for (uint32_t i = 0; i < nb; ++i) {
        const float d = hvx_ue5m3_to_fp32(src[i].d);
        float * restrict out = dst_ptr + i * QK2_NL_G16;
        for (uint32_t g = 0; g < 4u; ++g) {
            const uint8_t b = src[i].qs[g];
            out[4u * g + 0u] = d * (float) hvx_iq2_nl_kvals[(b >> 0) & 3u];
            out[4u * g + 1u] = d * (float) hvx_iq2_nl_kvals[(b >> 2) & 3u];
            out[4u * g + 2u] = d * (float) hvx_iq2_nl_kvals[(b >> 4) & 3u];
            out[4u * g + 3u] = d * (float) hvx_iq2_nl_kvals[(b >> 6) & 3u];
        }
    }
}

static __attribute__((noinline)) void ref_flat_iq3_nl_g16_scalar(float * restrict dst_ptr, const void * restrict src_ptr, uint32_t n) {
    const uint32_t nb = n / QK3_NL_G16;
    const block_iq3_nl_g16 * restrict src = (const block_iq3_nl_g16 *) src_ptr;
    for (uint32_t i = 0; i < nb; ++i) {
        const float d = hvx_ue5m3_to_fp32(src[i].d);
        float * restrict out = dst_ptr + i * QK3_NL_G16;
        for (uint32_t j = 0; j < QK3_NL_G16; ++j) {
            const uint8_t lo2 = (src[i].qs[j >> 2] >> (2 * (j & 3))) & 3u;
            const uint8_t hi1 = (src[i].qs[4 + (j >> 3)] >> (j & 7)) & 1u;
            out[j] = d * (float) hvx_iq3_nl_kvals[lo2 | (hi1 << 2)];
        }
    }
}

static __attribute__((noinline)) void ref_flat_iq5_nl_g16_scalar(float * restrict dst_ptr, const void * restrict src_ptr, uint32_t n) {
    const uint32_t nb = n / QK5_NL_G16;
    const block_iq5_nl_g16 * restrict src = (const block_iq5_nl_g16 *) src_ptr;
    for (uint32_t i = 0; i < nb; ++i) {
        const float d = hvx_ue5m3_to_fp32(src[i].d);
        float * restrict out = dst_ptr + i * QK5_NL_G16;
        for (uint32_t j = 0; j < QK5_NL_G16; ++j) {
            const uint8_t lo4 = (src[i].ql[j >> 1] >> (4 * (j & 1))) & 0x0Fu;
            const uint8_t hi1 = (src[i].qh[j >> 3] >> (j & 7)) & 1u;
            out[j] = d * (float) hvx_iq5_nl_kvals[lo4 | (hi1 << 4)];
        }
    }
}

#define GR_MAX_NB   256u
#define GR_MAX_ELEM (GR_MAX_NB * 16u)
#define GR_GUARD    64u

static uint8_t g_gr_src_buf[GR_MAX_NB * 16u + 512u] __attribute__((aligned(128)));
static float   g_gr_dst_buf[GR_MAX_ELEM + 2u * GR_GUARD + 64u] __attribute__((aligned(128)));
static float   g_gr_ref_buf[GR_MAX_ELEM] __attribute__((aligned(128)));

static int verify_get_rows_flat_boundaries(void) {
    static const uint32_t test_nbs[] = {
        0u, 1u, 2u, 3u, 7u, 8u, 9u, 11u, 12u, 13u, 15u, 16u, 17u,
        18u, 19u, 20u, 24u, 25u, 26u, 27u, 31u, 32u, 33u, 63u, 64u, 65u, 128u, 248u
    };
    static const uint32_t src_offs[] = { 0u, 1u, 3u, 7u };
    static const uint32_t dst_offs[] = { 0u, 1u, 3u, 17u };
    static const uint32_t CANARY_U32 = 0xDEADBEEFu;
    float canary_f;
    memcpy(&canary_f, &CANARY_U32, sizeof(canary_f));

    int fails = 0;
    int bit_diffs = 0;

    for (int kind_idx = 0; kind_idx < 3; ++kind_idx) {
        const int      kind   = (kind_idx == 0) ? 2 : (kind_idx == 1 ? 3 : 5);
        const uint32_t blk_sz = (kind == 2) ? (uint32_t) sizeof(block_iq2_nl_g16)
                                            : (kind == 3 ? (uint32_t) sizeof(block_iq3_nl_g16)
                                                         : (uint32_t) sizeof(block_iq5_nl_g16));
        int kind_fails = 0;
        int kind_bit_diffs = 0;

        for (size_t ni = 0; ni < sizeof(test_nbs) / sizeof(test_nbs[0]); ++ni) {
            const uint32_t nb = test_nbs[ni];
            const uint32_t n  = nb * 16u;
            const uint32_t s_off = src_offs[ni % (sizeof(src_offs) / sizeof(src_offs[0]))];
            const uint32_t d_off = dst_offs[ni % (sizeof(dst_offs) / sizeof(dst_offs[0]))];

            // Poison entire src buffer with 0xFF (FP16 NaN if accidentally read as UE5M3 scale!)
            memset(g_gr_src_buf, 0xFF, sizeof(g_gr_src_buf));
            uint8_t * src = g_gr_src_buf + 128u + s_off;

            for (uint32_t b = 0; b < nb; ++b) {
                // Sweep all 248 finite UE5M3 scales (0, subnormals 1..7, normals 8..247)
                // and deterministic edge payloads (all-0, all-1, 0x55, 0xAA, PRNG).
                const uint8_t d = (uint8_t) (b % 248u);
                uint8_t * p = src + b * blk_sz;
                p[0] = d;
                for (uint32_t k = 1u; k < blk_sz; ++k) {
                    if (b == 0u)      p[k] = 0x00u;
                    else if (b == 1u) p[k] = 0xFFu;
                    else if (b == 2u) p[k] = 0x55u;
                    else if (b == 3u) p[k] = 0xAAu;
                    else              p[k] = (uint8_t) (rng_u32() & 0xFFu);
                }
            }

            // Fill dst guard region with canary pattern
            for (size_t k = 0; k < sizeof(g_gr_dst_buf) / sizeof(g_gr_dst_buf[0]); ++k) {
                g_gr_dst_buf[k] = canary_f;
            }
            float * dst = g_gr_dst_buf + GR_GUARD + d_off;

            if (kind == 2) {
                ref_flat_iq2_nl_g16_scalar(g_gr_ref_buf, src, n);
                wrap_get_rows_flat_iq2_nl_g16(dst, src, n);
            } else if (kind == 3) {
                ref_flat_iq3_nl_g16_scalar(g_gr_ref_buf, src, n);
                wrap_get_rows_flat_iq3_nl_g16(dst, src, n);
            } else {
                ref_flat_iq5_nl_g16_scalar(g_gr_ref_buf, src, n);
                wrap_get_rows_flat_iq5_nl_g16(dst, src, n);
            }

            // Verify front and back canaries untouched (zero OOB writes)
            for (uint32_t k = 0; k < GR_GUARD + d_off; ++k) {
                uint32_t u;
                memcpy(&u, &g_gr_dst_buf[k], sizeof(u));
                if (u != CANARY_U32) { kind_fails++; break; }
            }
            for (uint32_t k = 0; k < GR_GUARD; ++k) {
                uint32_t u;
                memcpy(&u, &dst[n + k], sizeof(u));
                if (u != CANARY_U32) { kind_fails++; break; }
            }

            // Verify every output element: finite + bit-exact vs scalar reference
            for (uint32_t k = 0; k < n; ++k) {
                uint32_t ug, ur;
                memcpy(&ug, &dst[k], sizeof(ug));
                memcpy(&ur, &g_gr_ref_buf[k], sizeof(ur));
                if (!isfinite(dst[k]) || !isfinite(g_gr_ref_buf[k])) {
                    kind_fails++;
                    continue;
                }
                if (ug != ur) {
                    kind_bit_diffs++;
                    // Allow signed zero (-0.0f vs +0.0f) only as non-fatal note; any value diff fails!
                    if (dst[k] != g_gr_ref_buf[k]) {
                        kind_fails++;
                    }
                }
            }
        }
        printf("[VERIFY FLAT] IQ%d_NL_G16 (28 nb shapes 0..248, unaligned src/dst, d=0..247, canaries): bit_diffs=%d fails=%d %s\n",
               kind, kind_bit_diffs, kind_fails, kind_fails == 0 ? "OK" : "FAIL");
        fails += kind_fails;
        bit_diffs += kind_bit_diffs;
    }
    (void) bit_diffs;
    return fails;
}

// Direct inlined call inside a loop with compile-time sz=NULL (flatten guarantees inlining
// despite wrap_hvx_* also referencing tiled_vec_dot_iq2_nl_g16_32x1): deterministically
// reproduces and locks out the v79/v81 LLVM Vqf32 cross-branch PHI miscompile where
// vX.qf32 = vX.sf is spuriously inserted on the n_tiles64 > 0 merge edge.
static __attribute__((noinline, flatten)) int verify_iq2_g16_32x1_inlined_null_sz(void) {
    static const uint32_t edge_ks[]  = { 0u, 64u, 128u, 192u, 256u };
    static const uint32_t edge_vrs[] = { 1u, 7u, 19u, 31u, 32u };
    static const uint32_t CANARY_U32 = 0xCAFEBABEu;
    float canary_f;
    memcpy(&canary_f, &CANARY_U32, sizeof(canary_f));

    int fails = 0;
    double max_rel = 0.0;
    for (size_t ki = 0; ki < sizeof(edge_ks) / sizeof(edge_ks[0]); ++ki) {
        const uint32_t K = edge_ks[ki];
        double ref_base[32];
        if (K == 0u) {
            for (int i = 0; i < 32; ++i) ref_base[i] = 0.0;
        } else {
            ref_dot_fp64(ref_base, 2, g_act_cmp[0], K);
        }
        for (size_t vi = 0; vi < sizeof(edge_vrs) / sizeof(edge_vrs[0]); ++vi) {
            const uint32_t vr = edge_vrs[vi];
            float out_buf[40] __attribute__((aligned(128)));
            for (int i = 0; i < 40; ++i) out_buf[i] = canary_f;
            volatile uint32_t k_arg = K;
            tiled_vec_dot_iq2_nl_g16_32x1(k_arg, out_buf, g_w_iq2g16, g_act_cmp[0], vr, NULL);
            for (uint32_t i = 0; i < vr; ++i) {
                if (!isfinite(out_buf[i])) { fails++; continue; }
                const double ref = ref_base[i];
                const double rel = fabs((double) out_buf[i] - ref) / (fabs(ref) + 1.0);
                if (rel > max_rel) max_rel = rel;
                if (rel > 2e-4) fails++;
            }
            for (uint32_t i = vr; i < 40u; ++i) {
                uint32_t u;
                memcpy(&u, &out_buf[i], sizeof(u));
                if (u != CANARY_U32) fails++;
            }
        }
    }
    printf("[VERIFY 32x1 INLINED] IQ2_NL_G16 edges (K=0/64/128/192/256, vr=1..32, sz=NULL, canary): max_rel=%.3e fails=%d %s\n",
           max_rel, fails, fails == 0 ? "OK" : "FAIL");
    return fails;
}

static int verify_iq2_g16_32x1_edges(void) {
    static const uint32_t edge_ks[] = { 0u, 64u, 128u, 192u, 256u };
    static const uint32_t edge_vrs[] = { 1u, 7u, 19u, 31u, 32u };
    static const uint32_t CANARY_U32 = 0xCAFEBABEu;
    float canary_f;
    memcpy(&canary_f, &CANARY_U32, sizeof(canary_f));

    int fails = 0;
    double max_rel = 0.0;
    for (size_t ki = 0; ki < sizeof(edge_ks) / sizeof(edge_ks[0]); ++ki) {
        const uint32_t K = edge_ks[ki];
        double ref_base[32];
        if (K == 0u) {
            for (int i = 0; i < 32; ++i) ref_base[i] = 0.0;
        } else {
            ref_dot_fp64(ref_base, 2, g_act_cmp[0], K);
        }
        for (size_t vi = 0; vi < sizeof(edge_vrs) / sizeof(edge_vrs[0]); ++vi) {
            const uint32_t vr = edge_vrs[vi];
            for (int with_sz = 0; with_sz <= 1; ++with_sz) {
                float out_buf[40] __attribute__((aligned(128)));
                for (int i = 0; i < 40; ++i) out_buf[i] = canary_f;
                volatile uint32_t k_arg = K;
                p_iq2g16_1(k_arg, out_buf, g_w_iq2g16, g_act_cmp[0], vr, with_sz ? g_sz[0] : NULL);
                for (uint32_t i = 0; i < vr; ++i) {
                    if (!isfinite(out_buf[i])) { fails++; continue; }
                    const double ref = ref_base[i] + (with_sz ? (double) g_sz[0][i] : 0.0);
                    const double rel = fabs((double) out_buf[i] - ref) / (fabs(ref) + 1.0);
                    if (rel > max_rel) max_rel = rel;
                    if (rel > 2e-4) fails++;
                }
                for (uint32_t i = vr; i < 40u; ++i) {
                    uint32_t u;
                    memcpy(&u, &out_buf[i], sizeof(u));
                    if (u != CANARY_U32) fails++;
                }
            }
        }
    }
    printf("[VERIFY 32x1] IQ2_NL_G16 edges (K=0/64/128/192/256, vr=1..32, sz/canary): max_rel=%.3e fails=%d %s\n",
           max_rel, fails, fails == 0 ? "OK" : "FAIL");
    fails += verify_iq2_g16_32x1_inlined_null_sz();
    return fails;
}

static void bench_get_rows_flat(void) {
    const uint32_t K = BENCH_K; // 2048 elements = 128 blocks of g16
    const int ITERS = 4;
    static float dst_bench[BENCH_K] __attribute__((aligned(128)));

    printf("\n--- GET_ROWS Flat Dequant Benchmark (K=%u, 1 thread x 1 row) ---\n", (unsigned)K);
    for (int ki = 0; ki < 3; ++ki) {
        const int kind = (ki == 0) ? 2 : (ki == 1 ? 3 : 5);
        const uint32_t nb = K / 16u;
        const uint32_t blk_sz = (kind == 2) ? 5u : (kind == 3 ? 7u : 11u);
        for (uint32_t b = 0; b < nb; ++b) {
            g_gr_src_buf[b * blk_sz] = rng_ue5m3();
            for (uint32_t k = 1u; k < blk_sz; ++k) g_gr_src_buf[b * blk_sz + k] = (uint8_t) (rng_u32() & 0xFFu);
        }

        uint64_t t0, c_ref, c_hvx;
        if (kind == 2) {
            ref_flat_iq2_nl_g16_scalar(dst_bench, g_gr_src_buf, K);
            t0 = hexagon_sim_read_pcycles();
            for (int i = 0; i < ITERS; ++i) ref_flat_iq2_nl_g16_scalar(dst_bench, g_gr_src_buf, K);
            c_ref = (hexagon_sim_read_pcycles() - t0) / ITERS;

            wrap_get_rows_flat_iq2_nl_g16(dst_bench, g_gr_src_buf, K);
            t0 = hexagon_sim_read_pcycles();
            for (int i = 0; i < ITERS; ++i) wrap_get_rows_flat_iq2_nl_g16(dst_bench, g_gr_src_buf, K);
            c_hvx = (hexagon_sim_read_pcycles() - t0) / ITERS;
        } else if (kind == 3) {
            ref_flat_iq3_nl_g16_scalar(dst_bench, g_gr_src_buf, K);
            t0 = hexagon_sim_read_pcycles();
            for (int i = 0; i < ITERS; ++i) ref_flat_iq3_nl_g16_scalar(dst_bench, g_gr_src_buf, K);
            c_ref = (hexagon_sim_read_pcycles() - t0) / ITERS;

            wrap_get_rows_flat_iq3_nl_g16(dst_bench, g_gr_src_buf, K);
            t0 = hexagon_sim_read_pcycles();
            for (int i = 0; i < ITERS; ++i) wrap_get_rows_flat_iq3_nl_g16(dst_bench, g_gr_src_buf, K);
            c_hvx = (hexagon_sim_read_pcycles() - t0) / ITERS;
        } else {
            ref_flat_iq5_nl_g16_scalar(dst_bench, g_gr_src_buf, K);
            t0 = hexagon_sim_read_pcycles();
            for (int i = 0; i < ITERS; ++i) ref_flat_iq5_nl_g16_scalar(dst_bench, g_gr_src_buf, K);
            c_ref = (hexagon_sim_read_pcycles() - t0) / ITERS;

            wrap_get_rows_flat_iq5_nl_g16(dst_bench, g_gr_src_buf, K);
            t0 = hexagon_sim_read_pcycles();
            for (int i = 0; i < ITERS; ++i) wrap_get_rows_flat_iq5_nl_g16(dst_bench, g_gr_src_buf, K);
            c_hvx = (hexagon_sim_read_pcycles() - t0) / ITERS;
        }
        printf("[BENCH GET_ROWS K=%4u] IQ%d_NL_G16 | scalar=%6llu cyc | hvx=%5llu cyc | speedup=%5.2fx\n",
               (unsigned)K, kind, (unsigned long long)c_ref, (unsigned long long)c_hvx, (double)c_ref / (double)c_hvx);
    }
}

static void bench_hvx_all(const char * name, double ddr_b_per_32x32,
                          volatile fn1_t f1, volatile fn2_t f2, volatile fn4_t f4,
                          const void * w, const void * a0, const void * a1, const void * a2, const void * a3,
                          uint32_t K) {
    volatile uint32_t k_arg = K;
    const uint32_t kt32 = K / 32u;
    const int ITERS = 4;

    f1(k_arg, g_out[0], w, a0, 32u, NULL);
    uint64_t t0 = hexagon_sim_read_pcycles();
    for (int i = 0; i < ITERS; ++i) f1(k_arg, g_out[0], w, a0, 32u, NULL);
    uint64_t c1 = (hexagon_sim_read_pcycles() - t0) / ITERS;

    f2(k_arg, g_out[0], g_out[1], w, a0, a1, 32u, NULL, NULL);
    t0 = hexagon_sim_read_pcycles();
    for (int i = 0; i < ITERS; ++i) f2(k_arg, g_out[0], g_out[1], w, a0, a1, 32u, NULL, NULL);
    uint64_t c2 = (hexagon_sim_read_pcycles() - t0) / ITERS;

    f4(k_arg, g_out[0], g_out[1], g_out[2], g_out[3], w, a0, a1, a2, a3, 32u, NULL, NULL, NULL, NULL);
    t0 = hexagon_sim_read_pcycles();
    for (int i = 0; i < ITERS; ++i) f4(k_arg, g_out[0], g_out[1], g_out[2], g_out[3], w, a0, a1, a2, a3, 32u, NULL, NULL, NULL, NULL);
    uint64_t c4 = (hexagon_sim_read_pcycles() - t0) / ITERS;

    // 6 HVX threads @ 1.75 GHz (v81) => 10.5 Gcyc/s compute throughput; GB/s = (ddr_b / cyc_per_t) * 10.5
    double ct1 = (double)c1 / (double)kt32;
    double ct2 = (double)c2 / (double)kt32;
    double ct4 = (double)c4 / (double)kt32;
    printf("[BENCH HVX K=%4u] %-10s | DDR=%4.0f B/t | 32x1=%6.2f | 32x2=%6.2f | 32x4=%6.2f cyc/t (v81-6t@1.75G: %5.1f GB/s)\n",
           (unsigned)K, name, ddr_b_per_32x32, ct1, ct2, ct4, (ddr_b_per_32x32 / ct4) * 10.5);
}

static void bench_hmx(const char * name, double ddr_b_per_32x32, tiled_dequant_task_fn_t fn,
                      const uint8_t * w, uint32_t aligned_tile_size, uint32_t n_task_tiles) {
    tiled_dequantize_state_t st;
    memset(&st, 0, sizeof(st));
    st.src = w;
    st.dst = g_hmx_out;
    st.aligned_tile_size = aligned_tile_size;
    const int ITERS = 4;
    fn(&st, 0, n_task_tiles);
    uint64_t t0 = hexagon_sim_read_pcycles();
    for (int i = 0; i < ITERS; ++i) fn(&st, 0, n_task_tiles);
    uint64_t cyc = (hexagon_sim_read_pcycles() - t0) / ITERS;
    double cyc_t = (double)cyc / (double)BENCH_KT32;
    printf("[BENCH HMX DQ    ] %-10s | DDR=%4.0f B/t (%5.3f bpw) | %6.2f cyc/32x32t (%5llu cyc/K2048)\n",
           name, ddr_b_per_32x32, ddr_b_per_32x32 * 8.0 / 1024.0, cyc_t, (unsigned long long)cyc);
}

int main(void) {
    init_data();
    int fails = 0;
    static const uint32_t verif_ks[] = { 64u, 192u, 256u };
    for (size_t ki = 0; ki < sizeof(verif_ks) / sizeof(verif_ks[0]); ++ki) {
        const uint32_t K = verif_ks[ki];
        fails += verify_hmx("IQ2_NL_G16", 2, K);
        fails += verify_hmx("IQ3_NL_G16", 3, K);
        fails += verify_hmx("IQ4_NL",     4, K);
        fails += verify_hmx("IQ5_NL_G16", 5, K);
        fails += verify_hvx_and_get_rows("IQ2_NL_G16", 2, K);
        fails += verify_hvx_and_get_rows("IQ3_NL_G16", 3, K);
        fails += verify_hvx_and_get_rows("IQ4_NL",     4, K);
        fails += verify_hvx_and_get_rows("IQ5_NL_G16", 5, K);
    }
    fails += verify_get_rows_flat_boundaries();
    fails += verify_iq2_g16_32x1_edges();

    bench_get_rows_flat();

    printf("\n--- HMX Dequant Benchmark (K=%u, 1 thread x 32 rows) ---\n", (unsigned)BENCH_K);
    bench_hmx("IQ2_NL_G16", 320.0, wrap_hmx_iq2_nl_g16, g_w_iq2g16, 640u,  BENCH_KT64);
    bench_hmx("Q2_K",       336.0, wrap_hmx_q2_k,       g_w_q2k_h,  384u,  BENCH_KT32);
    bench_hmx("IQ3_NL_G16", 448.0, wrap_hmx_iq3_nl_g16, g_w_iq3g16, 896u,  BENCH_KT64);
    bench_hmx("Q3_K",       512.0, wrap_hmx_q3_k,       g_w_q3k,    512u,  BENCH_KT32);
    bench_hmx("IQ4_NL",     576.0, wrap_hmx_iq4_nl,     g_w_iq4nl,  640u,  BENCH_KT32);
    bench_hmx("Q4_0",       576.0, wrap_hmx_q4_0,       g_w_q40,    640u,  BENCH_KT32);
    bench_hmx("IQ5_NL_G16", 704.0, wrap_hmx_iq5_nl_g16, g_w_iq5g16, 1408u, BENCH_KT64);

    printf("\n--- HVX Decode Benchmark (K=2048 Gate/Up/Dense & K=512 Down, 1 thread x 32 rows) ---\n");
    bench_hvx_all("IQ2_NL_G16", 320.0, p_iq2g16_1, p_iq2g16_2, p_iq2g16_4, g_w_iq2g16, g_act_cmp[0], g_act_cmp[1], g_act_cmp[2], g_act_cmp[3], 2048u);
    bench_hvx_all("Q2_K",       336.0, p_q2k_1,    p_q2k_2,    p_q2k_4,    g_w_q2k,    g_act_s16[0], g_act_s16[1], g_act_s16[2], g_act_s16[3], 2048u);
    bench_hvx_all("IQ3_NL_G16", 448.0, p_iq3g16_1, p_iq3g16_2, p_iq3g16_4, g_w_iq3g16, g_act_cmp[0], g_act_cmp[1], g_act_cmp[2], g_act_cmp[3], 2048u);
    bench_hvx_all("Q3_K",       512.0, p_q3k_1,    p_q3k_2,    p_q3k_4,    g_w_q3k,    g_act_cmp[0], g_act_cmp[1], g_act_cmp[2], g_act_cmp[3], 2048u);
    bench_hvx_all("IQ4_NL",     576.0, p_iq4nl_1,  p_iq4nl_2,  p_iq4nl_4,  g_w_iq4nl,  g_act_cmp[0], g_act_cmp[1], g_act_cmp[2], g_act_cmp[3], 2048u);
    bench_hvx_all("Q4_0",       576.0, p_q40_1,    p_q40_2,    p_q40_4,    g_w_q40,    g_act_cmp[0], g_act_cmp[1], g_act_cmp[2], g_act_cmp[3], 2048u);
    bench_hvx_all("IQ5_NL_G16", 704.0, p_iq5g16_1, p_iq5g16_2, p_iq5g16_4, g_w_iq5g16, g_act_cmp[0], g_act_cmp[1], g_act_cmp[2], g_act_cmp[3], 2048u);

    bench_hvx_all("IQ2_NL_G16", 320.0, p_iq2g16_1, p_iq2g16_2, p_iq2g16_4, g_w_iq2g16, g_act_cmp[0], g_act_cmp[1], g_act_cmp[2], g_act_cmp[3], 512u);
    bench_hvx_all("Q2_K",       336.0, p_q2k_1,    p_q2k_2,    p_q2k_4,    g_w_q2k,    g_act_s16[0], g_act_s16[1], g_act_s16[2], g_act_s16[3], 512u);
    bench_hvx_all("IQ3_NL_G16", 448.0, p_iq3g16_1, p_iq3g16_2, p_iq3g16_4, g_w_iq3g16, g_act_cmp[0], g_act_cmp[1], g_act_cmp[2], g_act_cmp[3], 512u);
    bench_hvx_all("Q3_K",       512.0, p_q3k_1,    p_q3k_2,    p_q3k_4,    g_w_q3k,    g_act_cmp[0], g_act_cmp[1], g_act_cmp[2], g_act_cmp[3], 512u);

    if (fails == 0) {
        printf("\nPASS: IQ{2,3,5}_NL_G16 & IQ4_NL HMX/HVX/GET_ROWS SIM VERIFICATION PASSED (0 FAILS)\n");
        return 0;
    }
    printf("\nFAIL: %d checks failed\n", fails);
    return 1;
}
