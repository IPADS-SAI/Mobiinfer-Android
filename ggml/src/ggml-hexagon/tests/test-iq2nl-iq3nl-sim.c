// Multi-arch Hexagon simulator (v73 / v75 / v79 / v81 / v85) parity, zero-spill
// audit & cycle benchmark for IQ2_NL (2.50 bpw, 640 B/32x64) and IQ3_NL (3.50 bpw, 896 B/32x64):
//   - HMX FP16 dequantizers vs FP64 reference (including zero-scale & edge cases)
//   - HVX compact-Q8 32x1 / 32x2 / 32x4 kernels vs FP64 reference (plus residual add & partial valid_rows)
//   - GET_ROWS flat & tiled row dequantizers vs FP64 reference
//   - Cycle comparison vs Q4_0, Q2_K, and Q3_K at K=2048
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

#define BENCH_K 2048u
#define VERIF_K 256u
#define BENCH_KT32 (BENCH_K / 32u)
#define BENCH_KT64 (BENCH_K / 64u)
#define BENCH_SB   (BENCH_K / 256u)

static uint32_t g_rng = 0x2468ACE1u;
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

// Noinline wrappers for exact symbol-level HVX spill & packet audits
__attribute__((noinline))
void wrap_hmx_iq2_nl(const tiled_dequantize_state_t * restrict st, uint32_t s, uint32_t e) {
    dequantize_tiled_weight_to_fp16_task_iq2_nl(st, s, e);
}
__attribute__((noinline))
void wrap_hmx_iq3_nl(const tiled_dequantize_state_t * restrict st, uint32_t s, uint32_t e) {
    dequantize_tiled_weight_to_fp16_task_iq3_nl(st, s, e);
}
__attribute__((noinline))
void wrap_hmx_q4_0(const tiled_dequantize_state_t * restrict st, uint32_t s, uint32_t e) {
    dequantize_tiled_weight_to_fp16_task_q4_0(st, s, e);
}
__attribute__((noinline))
void wrap_hmx_q2_k(const tiled_dequantize_state_t * restrict st, uint32_t s, uint32_t e) {
    dequantize_tiled_weight_to_fp16_task_q2_k(st, s, e);
}
__attribute__((noinline))
void wrap_hmx_q3_k(const tiled_dequantize_state_t * restrict st, uint32_t s, uint32_t e) {
    dequantize_tiled_weight_to_fp16_task_q3_k(st, s, e);
}

__attribute__((noinline))
void wrap_hvx_iq2_nl_32x1(const uint32_t n, float * restrict s, const void * restrict vx, const void * restrict vy, uint32_t vr, const float * restrict sz) {
    tiled_vec_dot_iq2_nl_32x1(n, s, vx, vy, vr, sz);
}
__attribute__((noinline))
void wrap_hvx_iq2_nl_32x2(const uint32_t n, float * restrict s0, float * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t vr, const float * restrict sz0, const float * restrict sz1) {
    tiled_vec_dot_iq2_nl_32x2(n, s0, s1, vx, vy0, vy1, vr, sz0, sz1);
}
__attribute__((noinline))
void wrap_hvx_iq2_nl_32x4(const uint32_t n, float * restrict s0, float * restrict s1, float * restrict s2, float * restrict s3, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, const void * restrict vy2, const void * restrict vy3, uint32_t vr, const float * restrict sz0, const float * restrict sz1, const float * restrict sz2, const float * restrict sz3) {
    tiled_vec_dot_iq2_nl_32x4(n, s0, s1, s2, s3, vx, vy0, vy1, vy2, vy3, vr, sz0, sz1, sz2, sz3);
}
__attribute__((noinline))
void wrap_hvx_iq3_nl_32x1(const uint32_t n, float * restrict s, const void * restrict vx, const void * restrict vy, uint32_t vr, const float * restrict sz) {
    tiled_vec_dot_iq3_nl_32x1(n, s, vx, vy, vr, sz);
}
__attribute__((noinline))
void wrap_hvx_iq3_nl_32x2(const uint32_t n, float * restrict s0, float * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t vr, const float * restrict sz0, const float * restrict sz1) {
    tiled_vec_dot_iq3_nl_32x2(n, s0, s1, vx, vy0, vy1, vr, sz0, sz1);
}
__attribute__((noinline))
void wrap_hvx_iq3_nl_32x4(const uint32_t n, float * restrict s0, float * restrict s1, float * restrict s2, float * restrict s3, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, const void * restrict vy2, const void * restrict vy3, uint32_t vr, const float * restrict sz0, const float * restrict sz1, const float * restrict sz2, const float * restrict sz3) {
    tiled_vec_dot_iq3_nl_32x4(n, s0, s1, s2, s3, vx, vy0, vy1, vy2, vy3, vr, sz0, sz1, sz2, sz3);
}
__attribute__((noinline))
void wrap_hvx_q4_0_32x4(const uint32_t n, float * restrict s0, float * restrict s1, float * restrict s2, float * restrict s3, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, const void * restrict vy2, const void * restrict vy3, uint32_t vr, const float * restrict sz0, const float * restrict sz1, const float * restrict sz2, const float * restrict sz3) {
    tiled_vec_dot_q4_0_32x4(n, s0, s1, s2, s3, vx, vy0, vy1, vy2, vy3, vr, sz0, sz1, sz2, sz3);
}
__attribute__((noinline))
void wrap_hvx_q2_k_32x4(const uint32_t n, float * restrict s0, float * restrict s1, float * restrict s2, float * restrict s3, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, const void * restrict vy2, const void * restrict vy3, uint32_t vr, const float * restrict sz0, const float * restrict sz1, const float * restrict sz2, const float * restrict sz3) {
    tiled_vec_dot_q2_k_32x4(n, s0, s1, s2, s3, vx, vy0, vy1, vy2, vy3, vr, sz0, sz1, sz2, sz3);
}
__attribute__((noinline))
void wrap_hvx_q3_k_32x4(const uint32_t n, float * restrict s0, float * restrict s1, float * restrict s2, float * restrict s3, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, const void * restrict vy2, const void * restrict vy3, uint32_t vr, const float * restrict sz0, const float * restrict sz1, const float * restrict sz2, const float * restrict sz3) {
    tiled_vec_dot_q3_k_32x4(n, s0, s1, s2, s3, vx, vy0, vy1, vy2, vy3, vr, sz0, sz1, sz2, sz3);
}
__attribute__((noinline))
void wrap_get_rows_flat_iq2_nl(float * restrict dst, const void * restrict src, uint32_t n) {
    hvx_dequantize_row_flat_iq2_nl_f32(dst, src, n);
}
__attribute__((noinline))
void wrap_get_rows_tiled_iq2_nl(float * dst, const uint8_t * src, uint32_t nt, uint32_t stride, uint32_t row) {
    hvx_dequantize_row_tiled_iq2_nl_f32(dst, src, nt, stride, row);
}
__attribute__((noinline))
void wrap_get_rows_flat_iq3_nl(float * restrict dst, const void * restrict src, uint32_t n) {
    hvx_dequantize_row_flat_iq3_nl_f32(dst, src, n);
}
__attribute__((noinline))
void wrap_get_rows_tiled_iq3_nl(float * dst, const uint8_t * src, uint32_t nt, uint32_t stride, uint32_t row) {
    hvx_dequantize_row_tiled_iq3_nl_f32(dst, src, nt, stride, row);
}

static uint8_t g_w_iq2nl[BENCH_KT64 * 640u] __attribute__((aligned(128)));
static uint8_t g_w_iq3nl[BENCH_KT64 * 896u] __attribute__((aligned(128)));
static uint8_t g_w_q40  [BENCH_KT32 * 640u] __attribute__((aligned(128)));
static uint8_t g_w_q3k  [BENCH_KT32 * 512u] __attribute__((aligned(128)));
static uint8_t g_w_q2k  [BENCH_SB * 2688u]  __attribute__((aligned(128)));
static uint8_t g_w_q2k_h[BENCH_KT32 * 384u] __attribute__((aligned(128)));

static block_iq2_nl g_flat_iq2nl[32][VERIF_K / 32u];
static block_iq3_nl g_flat_iq3nl[32][VERIF_K / 32u];

static float   g_act_f32[4][BENCH_K] __attribute__((aligned(128)));
static uint8_t g_act_cmp[4][(BENCH_K / 128u) * HTP_MM_ACT_B128_SIZE_Q8_COMPACT] __attribute__((aligned(128)));
static uint8_t g_act_s16[4][BENCH_SB * HTP_MM_ACT_SB256_SIZE_Q8_1_S16] __attribute__((aligned(128)));
static __fp16  g_hmx_out[BENCH_KT32 * HTP_MM_HMX_TILE_N_ELMS] __attribute__((aligned(128)));
static float   g_row_out[VERIF_K] __attribute__((aligned(128)));
static float   g_out[4][32] __attribute__((aligned(128)));
static float   g_sz [4][32] __attribute__((aligned(128)));

static void pack_iq2_nl_tiles_from_flat(uint8_t * dst_tiles, const block_iq2_nl flat[32][VERIF_K / 32u], uint32_t K) {
    const uint32_t nt = K / 64u;
    memset(dst_tiles, 0, (size_t) nt * 640u);
    for (uint32_t kt = 0; kt < nt; ++kt) {
        uint8_t * tile = dst_tiles + kt * 640u;
        for (uint32_t row = 0; row < 32u; ++row) {
            for (uint32_t half = 0; half < 2u; ++half) {
                const block_iq2_nl * blk = &flat[row][2u * kt + half];
                uint8_t * qdst = tile + half * 256u;
                for (int group = 0; group < 8; ++group) {
                    const uint8_t b = blk->qs[group];
                    const int sub = group >> 2;
                    const int sh  = 2 * (group & 3);
                    uint8_t * out = qdst + sub * 128 + 4 * row;
                    out[0] |= (uint8_t)(((b >> 0) & 3u) << sh);
                    out[1] |= (uint8_t)(((b >> 2) & 3u) << sh);
                    out[2] |= (uint8_t)(((b >> 4) & 3u) << sh);
                    out[3] |= (uint8_t)(((b >> 6) & 3u) << sh);
                }
                memcpy(tile + 512u + half * 64u + 2u * row, &blk->d, 2);
            }
        }
    }
}

static void pack_iq3_nl_tiles_from_flat(uint8_t * dst_tiles, const block_iq3_nl flat[32][VERIF_K / 32u], uint32_t K) {
    const uint32_t nt = K / 64u;
    memset(dst_tiles, 0, (size_t) nt * 896u);
    for (uint32_t kt = 0; kt < nt; ++kt) {
        uint8_t * tile = dst_tiles + kt * 896u;
        for (uint32_t row = 0; row < 32u; ++row) {
            for (uint32_t half = 0; half < 2u; ++half) {
                const block_iq3_nl * blk = &flat[row][2u * kt + half];
                uint8_t * hdst = tile + half * 384u;
                uint8_t * ph   = hdst + 256u + 4u * row;
                for (int group = 0; group < 8; ++group) {
                    const uint8_t b = blk->qs[group];
                    const int sub = group >> 2;
                    const int sh  = 2 * (group & 3);
                    uint8_t * out = hdst + sub * 128 + 4 * row;
                    out[0] |= (uint8_t)(((b >> 0) & 3u) << sh);
                    out[1] |= (uint8_t)(((b >> 2) & 3u) << sh);
                    out[2] |= (uint8_t)(((b >> 4) & 3u) << sh);
                    out[3] |= (uint8_t)(((b >> 6) & 3u) << sh);

                    const uint8_t h4 = (uint8_t)((blk->qh[group >> 1] >> (4 * (group & 1))) & 0x0Fu);
                    ph[0] |= (uint8_t)(((h4 >> 0) & 1u) << group);
                    ph[1] |= (uint8_t)(((h4 >> 1) & 1u) << group);
                    ph[2] |= (uint8_t)(((h4 >> 2) & 1u) << group);
                    ph[3] |= (uint8_t)(((h4 >> 3) & 1u) << group);
                }
                memcpy(tile + 768u + half * 64u + 2u * row, &blk->d, 2);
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
        for (uint32_t b = 0; b < VERIF_K / 32u; ++b) {
            // Exercise zero-scale blocks (row 0, block 0 and row 17, block 3)
            const float d2 = ((row == 0 && b == 0) || (row == 17 && b == 3)) ? 0.0f : rng_f32(1e-4f, 0.02f);
            const float d3 = ((row == 1 && b == 0) || (row == 31 && b == 5)) ? 0.0f : rng_f32(1e-4f, 0.02f);
            g_flat_iq2nl[row][b].d = f32_to_f16_bits(d2);
            for (int g = 0; g < 8; ++g) g_flat_iq2nl[row][b].qs[g] = (uint8_t)(rng_u32() & 0xFFu);
            g_flat_iq3nl[row][b].d = f32_to_f16_bits(d3);
            for (int g = 0; g < 8; ++g) g_flat_iq3nl[row][b].qs[g] = (uint8_t)(rng_u32() & 0xFFu);
            for (int h = 0; h < 4; ++h) g_flat_iq3nl[row][b].qh[h] = (uint8_t)(rng_u32() & 0xFFu);
        }
    }
    pack_iq2_nl_tiles_from_flat(g_w_iq2nl, g_flat_iq2nl, VERIF_K);
    pack_iq3_nl_tiles_from_flat(g_w_iq3nl, g_flat_iq3nl, VERIF_K);

    // Replicate verified tiles across BENCH_K for benchmarking
    for (uint32_t kt = VERIF_K / 64u; kt < BENCH_KT64; ++kt) {
        memcpy(g_w_iq2nl + kt * 640u, g_w_iq2nl + (kt % (VERIF_K / 64u)) * 640u, 640u);
        memcpy(g_w_iq3nl + kt * 896u, g_w_iq3nl + (kt % (VERIF_K / 64u)) * 896u, 896u);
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

static int verify_hmx(const char * name, int is_iq3) {
    tiled_dequantize_state_t st;
    memset(&st, 0, sizeof(st));
    st.src = is_iq3 ? g_w_iq3nl : g_w_iq2nl;
    st.dst = g_hmx_out;
    st.aligned_tile_size = is_iq3 ? 896u : 640u;

    if (is_iq3) wrap_hmx_iq3_nl(&st, 0, VERIF_K / 64u);
    else        wrap_hmx_iq2_nl(&st, 0, VERIF_K / 64u);

    int fails = 0;
    double max_err = 0.0;
    for (uint32_t kt32 = 0; kt32 < VERIF_K / 32u; ++kt32) {
        const __fp16 * tile_out = g_hmx_out + kt32 * 1024u;
        for (uint32_t row = 0; row < 32u; ++row) {
            const uint16_t d_bits = is_iq3 ? g_flat_iq3nl[row][kt32].d : g_flat_iq2nl[row][kt32].d;
            const double d = f16_bits_to_f64(d_bits);
            for (uint32_t j = 0; j < 32u; ++j) {
                int8_t kv;
                if (is_iq3) {
                    const uint8_t lo2 = (g_flat_iq3nl[row][kt32].qs[j >> 2] >> (2 * (j & 3))) & 3u;
                    const uint8_t hi1 = (g_flat_iq3nl[row][kt32].qh[j >> 3] >> (j & 7)) & 1u;
                    kv = kvalues_iq3nl[lo2 | (hi1 << 2)];
                } else {
                    const uint8_t q = (g_flat_iq2nl[row][kt32].qs[j >> 2] >> (2 * (j & 3))) & 3u;
                    kv = kvalues_iq2nl[q];
                }
                const __fp16 expected_h = (__fp16)((__fp16)kv * (__fp16)d);
                // HMX 32x32 FP16 tile layout: pair index p = j >> 1 (0..15), word = row, lane = j & 1
                const uint32_t idx = (j >> 1) * 64u + row * 2u + (j & 1u);
                const float got = (float) tile_out[idx];
                const float exp = (float) expected_h;
                if (isnan(got) || isinf(got)) { fails++; continue; }
                const double err = fabs((double)got - (double)exp);
                if (err > max_err) max_err = err;
                if (err > 1e-3 * (fabs((double)exp) + 1.0)) fails++;
            }
        }
    }
    printf("[VERIFY HMX ] %-8s (K=%3u): max_abs_err=%.3e fails=%d %s\n",
           name, (unsigned)VERIF_K, max_err, fails, fails == 0 ? "OK" : "FAIL");
    return fails;
}

static void ref_dot_fp64(float * out, int is_iq3, const uint8_t * act_cmp, const float * sz) {
    const struct htp_q8_compact_b128 * y = (const struct htp_q8_compact_b128 *) act_cmp;
    for (uint32_t row = 0; row < 32u; ++row) {
        double acc = sz ? (double)sz[row] : 0.0;
        for (uint32_t b = 0; b < VERIF_K / 32u; ++b) {
            const struct htp_q8_compact_b128 * yb = y + (b >> 2);
            const uint32_t sub = b & 3u;
            const int8_t * aq = yb->q + sub * 32u;
            const double da = f16_bits_to_f64((uint16_t)(yb->ds_f16[sub] & 0xFFFFu));
            const double dw = f16_bits_to_f64(is_iq3 ? g_flat_iq3nl[row][b].d : g_flat_iq2nl[row][b].d);
            int32_t dot = 0;
            for (uint32_t j = 0; j < 32u; ++j) {
                int32_t wv;
                if (is_iq3) {
                    const uint8_t lo2 = (g_flat_iq3nl[row][b].qs[j >> 2] >> (2 * (j & 3))) & 3u;
                    const uint8_t hi1 = (g_flat_iq3nl[row][b].qh[j >> 3] >> (j & 7)) & 1u;
                    wv = (int32_t) kvalues_iq3nl[lo2 | (hi1 << 2)];
                } else {
                    const uint8_t q = (g_flat_iq2nl[row][b].qs[j >> 2] >> (2 * (j & 3))) & 3u;
                    wv = (int32_t) kvalues_iq2nl[q];
                }
                dot += wv * (int32_t)aq[j];
            }
            acc += (double)dot * (dw * da);
        }
        out[row] = (float)acc;
    }
}

static int verify_hvx_and_get_rows(const char * name, int is_iq3) {
    int fails = 0;
    const uint8_t * w = is_iq3 ? g_w_iq3nl : g_w_iq2nl;
    float ref[4][32];
    double max_rel = 0.0;

    for (int with_sz = 0; with_sz <= 1; ++with_sz) {
        const uint32_t vr = with_sz ? 19u : 32u;
        for (int r = 0; r < 4; ++r) ref_dot_fp64(ref[r], is_iq3, g_act_cmp[r], with_sz ? g_sz[r] : NULL);

        // 32x1
        memset(g_out[0], 0, sizeof(g_out[0]));
        if (is_iq3) wrap_hvx_iq3_nl_32x1(VERIF_K, g_out[0], w, g_act_cmp[0], vr, with_sz ? g_sz[0] : NULL);
        else        wrap_hvx_iq2_nl_32x1(VERIF_K, g_out[0], w, g_act_cmp[0], vr, with_sz ? g_sz[0] : NULL);
        for (uint32_t i = 0; i < vr; ++i) {
            if (isnan(g_out[0][i]) || isinf(g_out[0][i])) { fails++; continue; }
            double rel = fabs((double)g_out[0][i] - (double)ref[0][i]) / (fabs((double)ref[0][i]) + 1.0);
            if (rel > max_rel) max_rel = rel;
            if (rel > 2e-4) fails++;
        }

        // 32x2
        memset(g_out, 0, sizeof(g_out));
        if (is_iq3) wrap_hvx_iq3_nl_32x2(VERIF_K, g_out[0], g_out[1], w, g_act_cmp[0], g_act_cmp[1], vr, with_sz ? g_sz[0] : NULL, with_sz ? g_sz[1] : NULL);
        else        wrap_hvx_iq2_nl_32x2(VERIF_K, g_out[0], g_out[1], w, g_act_cmp[0], g_act_cmp[1], vr, with_sz ? g_sz[0] : NULL, with_sz ? g_sz[1] : NULL);
        for (int r = 0; r < 2; ++r) {
            for (uint32_t i = 0; i < vr; ++i) {
                if (isnan(g_out[r][i]) || isinf(g_out[r][i])) { fails++; continue; }
                double rel = fabs((double)g_out[r][i] - (double)ref[r][i]) / (fabs((double)ref[r][i]) + 1.0);
                if (rel > max_rel) max_rel = rel;
                if (rel > 2e-4) fails++;
            }
        }

        // 32x4
        memset(g_out, 0, sizeof(g_out));
        if (is_iq3) wrap_hvx_iq3_nl_32x4(VERIF_K, g_out[0], g_out[1], g_out[2], g_out[3], w, g_act_cmp[0], g_act_cmp[1], g_act_cmp[2], g_act_cmp[3], vr, with_sz ? g_sz[0] : NULL, with_sz ? g_sz[1] : NULL, with_sz ? g_sz[2] : NULL, with_sz ? g_sz[3] : NULL);
        else        wrap_hvx_iq2_nl_32x4(VERIF_K, g_out[0], g_out[1], g_out[2], g_out[3], w, g_act_cmp[0], g_act_cmp[1], g_act_cmp[2], g_act_cmp[3], vr, with_sz ? g_sz[0] : NULL, with_sz ? g_sz[1] : NULL, with_sz ? g_sz[2] : NULL, with_sz ? g_sz[3] : NULL);
        for (int r = 0; r < 4; ++r) {
            for (uint32_t i = 0; i < vr; ++i) {
                if (isnan(g_out[r][i]) || isinf(g_out[r][i])) { fails++; continue; }
                double rel = fabs((double)g_out[r][i] - (double)ref[r][i]) / (fabs((double)ref[r][i]) + 1.0);
                if (rel > max_rel) max_rel = rel;
                if (rel > 2e-4) fails++;
            }
        }
    }

    // GET_ROWS flat & tiled parity
    int gr_fails = 0;
    for (uint32_t row = 0; row < 32u; row += 7u) {
        float flat_out[VERIF_K];
        if (is_iq3) {
            wrap_get_rows_flat_iq3_nl(flat_out, g_flat_iq3nl[row], VERIF_K);
            wrap_get_rows_tiled_iq3_nl(g_row_out, g_w_iq3nl, VERIF_K / 64u, 896u, row);
        } else {
            wrap_get_rows_flat_iq2_nl(flat_out, g_flat_iq2nl[row], VERIF_K);
            wrap_get_rows_tiled_iq2_nl(g_row_out, g_w_iq2nl, VERIF_K / 64u, 640u, row);
        }
        for (uint32_t k = 0; k < VERIF_K; ++k) {
            if (isnan(flat_out[k]) || isnan(g_row_out[k]) || fabs(flat_out[k] - g_row_out[k]) > 1e-5f) {
                gr_fails++;
            }
        }
    }

    printf("[VERIFY HVX ] %-8s (32x1/2/4 + sz + partial + GET_ROWS): max_rel=%.3e fails=%d gr_fails=%d %s\n",
           name, max_rel, fails, gr_fails, (fails == 0 && gr_fails == 0) ? "OK" : "FAIL");
    return fails + gr_fails;
}

typedef void (*fn4_t)(const uint32_t, float * restrict, float * restrict, float * restrict, float * restrict,
                      const void * restrict, const void * restrict, const void * restrict,
                      const void * restrict, const void * restrict, uint32_t,
                      const float * restrict, const float * restrict,
                      const float * restrict, const float * restrict);

static void bench_hvx4(const char * name, double ddr_b_per_32x32, fn4_t fn, const void * w,
                       const void * a0, const void * a1, const void * a2, const void * a3) {
    volatile uint32_t k_arg = BENCH_K;
    const int ITERS = 4;
    fn(k_arg, g_out[0], g_out[1], g_out[2], g_out[3], w, a0, a1, a2, a3, 32u, NULL, NULL, NULL, NULL);
    uint64_t t0 = hexagon_sim_read_pcycles();
    for (int i = 0; i < ITERS; ++i) {
        fn(k_arg, g_out[0], g_out[1], g_out[2], g_out[3], w, a0, a1, a2, a3, 32u, NULL, NULL, NULL, NULL);
    }
    uint64_t cyc = (hexagon_sim_read_pcycles() - t0) / ITERS;
    double cyc_t = (double)cyc / (double)BENCH_KT32;
    printf("[BENCH HVX 32x4] %-8s | DDR=%5.0f B/t (%5.3f bpw) | %6.2f cyc/32x32t (%5llu cyc/K2048)\n",
           name, ddr_b_per_32x32, ddr_b_per_32x32 * 8.0 / 1024.0, cyc_t, (unsigned long long)cyc);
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
    for (int i = 0; i < ITERS; ++i) {
        fn(&st, 0, n_task_tiles);
    }
    uint64_t cyc = (hexagon_sim_read_pcycles() - t0) / ITERS;
    double cyc_t = (double)cyc / (double)BENCH_KT32;
    printf("[BENCH HMX DQ  ] %-8s | DDR=%5.0f B/t (%5.3f bpw) | %6.2f cyc/32x32t (%5llu cyc/K2048)\n",
           name, ddr_b_per_32x32, ddr_b_per_32x32 * 8.0 / 1024.0, cyc_t, (unsigned long long)cyc);
}

int main(void) {
    init_data();
    int fails = 0;
    fails += verify_hmx("IQ2_NL", 0);
    fails += verify_hmx("IQ3_NL", 1);
    fails += verify_hvx_and_get_rows("IQ2_NL", 0);
    fails += verify_hvx_and_get_rows("IQ3_NL", 1);

    printf("\n--- Cycle Benchmark (K=%u, 1 thread x 32 rows) ---\n", (unsigned)BENCH_K);
    bench_hmx("IQ2_NL", 320.0, wrap_hmx_iq2_nl, g_w_iq2nl, 640u, BENCH_KT64);
    bench_hmx("IQ3_NL", 448.0, wrap_hmx_iq3_nl, g_w_iq3nl, 896u, BENCH_KT64);
    bench_hmx("Q4_0",   576.0, wrap_hmx_q4_0,   g_w_q40,   640u, BENCH_KT32);
    bench_hmx("Q2_K",   336.0, wrap_hmx_q2_k,   g_w_q2k_h, 384u, BENCH_KT32);
    bench_hmx("Q3_K",   512.0, wrap_hmx_q3_k,   g_w_q3k,   512u, BENCH_KT32);

    bench_hvx4("IQ2_NL", 320.0, wrap_hvx_iq2_nl_32x4, g_w_iq2nl, g_act_cmp[0], g_act_cmp[1], g_act_cmp[2], g_act_cmp[3]);
    bench_hvx4("IQ3_NL", 448.0, wrap_hvx_iq3_nl_32x4, g_w_iq3nl, g_act_cmp[0], g_act_cmp[1], g_act_cmp[2], g_act_cmp[3]);
    bench_hvx4("Q4_0",   576.0, wrap_hvx_q4_0_32x4,   g_w_q40,   g_act_cmp[0], g_act_cmp[1], g_act_cmp[2], g_act_cmp[3]);
    bench_hvx4("Q2_K",   336.0, wrap_hvx_q2_k_32x4,   g_w_q2k,   g_act_s16[0], g_act_s16[1], g_act_s16[2], g_act_s16[3]);
    bench_hvx4("Q3_K",   512.0, wrap_hvx_q3_k_32x4,   g_w_q3k,   g_act_cmp[0], g_act_cmp[1], g_act_cmp[2], g_act_cmp[3]);

    if (fails == 0) {
        printf("\nPASS: IQ2_NL & IQ3_NL HMX/HVX/GET_ROWS SIM VERIFICATION PASSED (0 FAILS)\n");
        return 0;
    }
    printf("\nFAIL: %d checks failed\n", fails);
    return 1;
}
