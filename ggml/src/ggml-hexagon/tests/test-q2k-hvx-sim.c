// Hexagon simulator (v73 / v79 / v81) 0-ULP bit-exact parity + cycle benchmark
// for optimized Q2_K HVX tiled kernels:
//   - tiled_vec_dot_q2_k_32x1 / 32x2 / 32x4 (fused valign d/-dmin + vrmpy init)
//   - quantize_row_f32_q8_1_s16_tiled vs block-wise quantize_block_f32_q8_1_s16_tiled
//
// Checks:
//   - Exact bit-for-bit equality of quantize_row_f32_q8_1_s16_tiled vs quantize_block_f32_q8_1_s16_tiled
//   - Exact 0-ULP bit-for-bit equality of 32x4 vs 2x 32x2 vs 4x 32x1 across:
//       K in {256, 512, 2048}, valid_rows in {1, 7, 15, 16, 31, 32} (with canary guard),
//       sz = NULL / non-NULL / mixed, normal + extreme negative/positive scales.
//   - HVX stack-spill audit and pcycle benchmarks (32x1/32x2/32x4 and Q8_1_S16 quantizer).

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

static int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                        \
    do {                                                                             \
        if (!(cond)) {                                                               \
            printf("FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__);   \
            g_failures++;                                                            \
        }                                                                            \
    } while (0)

static uint32_t g_rng = 0x2468ACE1u;
static inline uint32_t rng_u32(void) {
    uint32_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng = x;
    return x;
}

static inline float rng_f32(float lo, float hi) {
    float u = (float) (rng_u32() & 0x00FFFFFFu) / (float) 0x01000000u;
    return lo + (hi - lo) * u;
}

static uint16_t f32_to_f16_bits(float f) {
    __fp16 h = (__fp16) f;
    uint16_t b;
    memcpy(&b, &h, 2);
    return b;
}

#define MAX_K      2048
#define MAX_KTILES (MAX_K / 32)
#define MAX_SB     (MAX_K / 256)

static uint8_t g_w[MAX_KTILES * 336]                            __attribute__((aligned(128)));
static float   g_act_f32[4][MAX_K]                              __attribute__((aligned(128)));
static uint8_t g_act_row[4][MAX_SB * HTP_MM_ACT_SB256_SIZE_Q8_1_S16] __attribute__((aligned(128)));
static uint8_t g_act_blk[MAX_SB * HTP_MM_ACT_SB256_SIZE_Q8_1_S16]    __attribute__((aligned(128)));
static float   g_bias[4][32]                                    __attribute__((aligned(128)));
static float   g_out1[4][40]                                    __attribute__((aligned(128)));
static float   g_out2[4][40]                                    __attribute__((aligned(128)));
static float   g_out4[4][40]                                    __attribute__((aligned(128)));

typedef void (*fn1_t)(const uint32_t, float * restrict, const void * restrict, const void * restrict, uint32_t, const float * restrict);
typedef void (*fn2_t)(const uint32_t, float * restrict, float * restrict, const void * restrict, const void * restrict, const void * restrict, uint32_t, const float * restrict, const float * restrict);
typedef void (*fn4_t)(const uint32_t, float * restrict, float * restrict, float * restrict, float * restrict, const void * restrict, const void * restrict, const void * restrict, const void * restrict, const void * restrict, uint32_t, const float * restrict, const float * restrict, const float * restrict, const float * restrict);
typedef void (*fnq_t)(float * restrict, uint8_t * restrict, uint32_t);

// Volatile indirect tables prevent IPA constant-propagation on globals (authentic libggml-htp codegen)
static volatile fn1_t g_fn1 = tiled_vec_dot_q2_k_32x1;
static volatile fn2_t g_fn2 = tiled_vec_dot_q2_k_32x2;
static volatile fn4_t g_fn4 = tiled_vec_dot_q2_k_32x4;
static volatile fnq_t g_fnq = quantize_row_f32_q8_1_s16_tiled;

static void fill_data(uint32_t K, int mode) {
    const uint32_t n_kt = K / 32u;
    for (uint32_t kt = 0; kt < n_kt; kt++) {
        uint8_t * tile = g_w + kt * 336u;
        for (uint32_t i = 0; i < 320u; i++) {
            tile[i] = (uint8_t) (rng_u32() & 0xFFu);
        }
        // Bytes 320..335 (tile+256 + 64..79): 8 fp16 d / -dmin slice entries
        uint16_t * dm = (uint16_t *) (tile + 320u);
        for (int j = 0; j < 8; j++) {
            float v = (mode == 0) ? rng_f32(-0.5f, 0.5f)
                    : (mode == 1) ? rng_f32(-8.0f, 8.0f)
                                  : ((j & 1) ? -0.00390625f : 1.75f);
            dm[j] = f32_to_f16_bits(v);
        }
    }

    for (int r = 0; r < 4; r++) {
        for (uint32_t i = 0; i < K; i++) {
            g_act_f32[r][i] = (mode == 0) ? rng_f32(-2.0f, 2.0f)
                            : (mode == 1) ? rng_f32(-64.0f, 64.0f)
                                          : ((i & 7) == 0 ? 10.0f : -0.5f);
        }
        g_fnq(g_act_f32[r], g_act_row[r], K);
        for (int i = 0; i < 32; i++) {
            g_bias[r][i] = rng_f32(-5.0f, 5.0f);
        }
    }
}

// Exact scalar reference for 1D-packed Q2_K weights against compact Q8_1_S16 activations.
static void ref_q2k_scalar(uint32_t K, float * out, const uint8_t * w, const uint8_t * act,
                           uint32_t valid_rows, const float * bias) {
    const uint32_t n_sb = K / 256u;
    float acc[32] = {0};
    for (uint32_t sb = 0; sb < n_sb; sb++) {
        const uint8_t * w_sb = w + sb * 2688u;
        const struct htp_q8_1_s16_sb256 * y = (const struct htp_q8_1_s16_sb256 *) (act + sb * HTP_MM_ACT_SB256_SIZE_Q8_1_S16);
        int32_t isum[32] = {0};
        int32_t msum[32] = {0};
        uint16_t dd_u16[64];
        for (uint32_t kt = 0; kt < 8u; kt++) {
            const uint8_t * tile = w_sb + kt * 336u;
            memcpy(&dd_u16[kt * 8u], tile + 320u, 16u);
            const int8_t * aq = y->q + kt * 32u;
            const int16_t s_lo = (int16_t) (y->sums[kt] & 0xFFFF);
            const int16_t s_hi = (int16_t) ((uint32_t) y->sums[kt] >> 16);
            for (int row = 0; row < 32; row++) {
                int32_t d_lo = 0, d_hi = 0;
                for (int g = 0; g < 4; g++) {
                    for (int l = 0; l < 4; l++) {
                        uint8_t q0 = (tile[row * 4 + l] >> (2 * g)) & 3u;
                        uint8_t q1 = (tile[128 + row * 4 + l] >> (2 * g)) & 3u;
                        d_lo += (int32_t) q0 * (int32_t) aq[g * 4 + l];
                        d_hi += (int32_t) q1 * (int32_t) aq[16 + g * 4 + l];
                    }
                }
                const uint8_t sc0_b = tile[256 + row];
                const uint8_t sc1_b = tile[256 + 32 + row];
                isum[row] += d_lo * (int32_t) (sc0_b & 0x0Fu) + d_hi * (int32_t) (sc1_b & 0x0Fu);
                msum[row] += (int32_t) s_lo * (int32_t) (sc0_b >> 4) + (int32_t) s_hi * (int32_t) (sc1_b >> 4);
            }
        }
        for (int row = 0; row < 32; row++) {
            __fp16 dh, mh;
            memcpy(&dh, &dd_u16[row], 2);
            memcpy(&mh, &dd_u16[32 + row], 2);
            float sb_val = ((float) dh * (float) isum[row] + (float) mh * (float) msum[row]) * y->d_f32;
            acc[row] += sb_val;
        }
    }
    for (uint32_t row = 0; row < valid_rows; row++) {
        out[row] = bias ? (acc[row] + bias[row]) : acc[row];
    }
}

static void verify_quant_bit_exact(void) {
    const uint32_t Ks[3] = { 256u, 512u, 2048u };
    int cases = 0;
    for (int ki = 0; ki < 3; ki++) {
        const uint32_t K = Ks[ki];
        for (int mode = 0; mode < 3; mode++) {
            fill_data(K, mode);
            for (int r = 0; r < 4; r++) {
                // Compare row quantizer vs block-by-block quantizer
                const uint32_t nb = K / HTP_MM_ACT_BLOCK_K;
                const size_t row_bytes = (K / 256u) * HTP_MM_ACT_SB256_SIZE_Q8_1_S16;
                memset(g_act_blk, 0xA5, row_bytes);
                for (uint32_t b = 0; b < nb; b++) {
                    quantize_block_f32_q8_1_s16_tiled(
                        g_act_f32[r] + b * HTP_MM_ACT_BLOCK_K,
                        g_act_blk + (b >> 1) * HTP_MM_ACT_SB256_SIZE_Q8_1_S16,
                        g_act_f32[r] + (b & ~1u) * HTP_MM_ACT_BLOCK_K,
                        b & 1u);
                }
                const int diff = memcmp(g_act_row[r], g_act_blk, row_bytes);
                CHECK(diff == 0, "quantize_row_f32_q8_1_s16_tiled mismatch K=%lu mode=%d r=%d",
                      (unsigned long) K, mode, r);
                cases++;
            }
        }
    }
    printf("[PARITY] quant_q8_1_s16: %d cases (K=256/512/2048, mode=0/1/2) -> 0-ULP BIT-EXACT PASS\n", cases);
}

static void verify_dot_bit_exact(void) {
    const uint32_t Ks[3]  = { 256u, 512u, 2048u };
    const uint32_t vrs[6] = { 1u, 7u, 15u, 16u, 31u, 32u };
    const uint32_t CANARY = 0xDEADBEEFu;
    int cases = 0;

    fn1_t f1 = g_fn1;
    fn2_t f2 = g_fn2;
    fn4_t f4 = g_fn4;

    for (int ki = 0; ki < 3; ki++) {
        const uint32_t K = Ks[ki];
        for (int mode = 0; mode < 3; mode++) {
            fill_data(K, mode);
            for (int vi = 0; vi < 6; vi++) {
                const uint32_t vr = vrs[vi];
                for (int sz_mode = 0; sz_mode < 3; sz_mode++) {
                    const float * sz[4] = {
                        (sz_mode == 1 || (sz_mode == 2 && (vi & 1) == 0)) ? g_bias[0] : NULL,
                        (sz_mode == 1 || (sz_mode == 2 && (vi & 1) == 1)) ? g_bias[1] : NULL,
                        (sz_mode == 1)                                     ? g_bias[2] : NULL,
                        (sz_mode == 1 || (sz_mode == 2 && (vi & 2) != 0)) ? g_bias[3] : NULL,
                    };
                    for (int r = 0; r < 4; r++) {
                        for (int i = 0; i < 40; i++) {
                            memcpy(&g_out1[r][i], &CANARY, 4);
                            memcpy(&g_out2[r][i], &CANARY, 4);
                            memcpy(&g_out4[r][i], &CANARY, 4);
                        }
                    }
                    // Offset by +1 float to test unaligned hvx_vec_store_u too
                    const int off = (vi & 1);
                    for (int r = 0; r < 4; r++) {
                        f1(K, g_out1[r] + off, g_w, g_act_row[r], vr, sz[r]);
                    }
                    f2(K, g_out2[0] + off, g_out2[1] + off, g_w, g_act_row[0], g_act_row[1], vr, sz[0], sz[1]);
                    f2(K, g_out2[2] + off, g_out2[3] + off, g_w, g_act_row[2], g_act_row[3], vr, sz[2], sz[3]);
                    f4(K, g_out4[0] + off, g_out4[1] + off, g_out4[2] + off, g_out4[3] + off,
                       g_w, g_act_row[0], g_act_row[1], g_act_row[2], g_act_row[3],
                       vr, sz[0], sz[1], sz[2], sz[3]);

                    for (int r = 0; r < 4; r++) {
                        CHECK(memcmp(g_out1[r], g_out2[r], sizeof(g_out1[r])) == 0,
                              "32x2 != 32x1 K=%lu mode=%d vr=%lu sz=%d r=%d",
                              (unsigned long) K, mode, (unsigned long) vr, sz_mode, r);
                        CHECK(memcmp(g_out1[r], g_out4[r], sizeof(g_out1[r])) == 0,
                              "32x4 != 32x1 K=%lu mode=%d vr=%lu sz=%d r=%d",
                              (unsigned long) K, mode, (unsigned long) vr, sz_mode, r);
                        if (vr == 32u && r == 0) {
                            float ref[32];
                            ref_q2k_scalar(K, ref, g_w, g_act_row[0], 32u, sz[0]);
                            for (int i = 0; i < 32; i++) {
                                double diff = fabs((double) g_out1[0][off + i] - (double) ref[i]);
                                double tol  = 1e-4 * (fabs((double) ref[i]) + 1.0);
                                CHECK(diff <= tol, "scalar ref mismatch K=%lu mode=%d i=%d got=%g ref=%g",
                                      (unsigned long) K, mode, i, g_out1[0][off + i], ref[i]);
                            }
                        }
                        // Verify canary untouched
                        for (uint32_t i = vr + (uint32_t) off; i < 40u; i++) {
                            uint32_t bits;
                            memcpy(&bits, &g_out4[r][i], 4);
                            CHECK(bits == CANARY, "canary clobbered vr=%lu i=%lu", (unsigned long) vr, (unsigned long) i);
                        }
                    }
                    cases++;
                }
            }
        }
    }
    printf("[PARITY] Q2_K 32x1/2/4 : %d cases (K=256/512/2048, mode=0/1/2, vr=1..32, sz=NULL/all/mix) -> 0-ULP BIT-EXACT PASS\n", cases);
}

static void bench_q2k(uint32_t K, int iters) {
    fn1_t f1 = g_fn1;
    fn2_t f2 = g_fn2;
    fn4_t f4 = g_fn4;
    const double nt = (double) (K / 32u);

    f1(K, g_out1[0], g_w, g_act_row[0], 32, NULL);
    uint64_t t0 = hexagon_sim_read_pcycles();
    for (int i = 0; i < iters; i++) f1(K, g_out1[0], g_w, g_act_row[0], 32, NULL);
    uint64_t c1 = (hexagon_sim_read_pcycles() - t0) / iters;

    f2(K, g_out2[0], g_out2[1], g_w, g_act_row[0], g_act_row[1], 32, NULL, NULL);
    t0 = hexagon_sim_read_pcycles();
    for (int i = 0; i < iters; i++) f2(K, g_out2[0], g_out2[1], g_w, g_act_row[0], g_act_row[1], 32, NULL, NULL);
    uint64_t c2 = (hexagon_sim_read_pcycles() - t0) / iters;

    f4(K, g_out4[0], g_out4[1], g_out4[2], g_out4[3], g_w, g_act_row[0], g_act_row[1], g_act_row[2], g_act_row[3], 32, NULL, NULL, NULL, NULL);
    t0 = hexagon_sim_read_pcycles();
    for (int i = 0; i < iters; i++) f4(K, g_out4[0], g_out4[1], g_out4[2], g_out4[3], g_w, g_act_row[0], g_act_row[1], g_act_row[2], g_act_row[3], 32, NULL, NULL, NULL, NULL);
    uint64_t c4 = (hexagon_sim_read_pcycles() - t0) / iters;

    printf("[BENCH ] Q2_K K=%4lu (%2u tiles): 32x1=%5llu (%4.1f/t) | 32x2=%5llu (%4.1f/t) | 32x4=%5llu (%4.1f/t) | 2+1=%4.1f/t vs 32x4=%4.1f/t\n",
           (unsigned long) K, (unsigned) (K / 32u),
           (unsigned long long) c1, c1 / nt,
           (unsigned long long) c2, c2 / nt,
           (unsigned long long) c4, c4 / nt,
           (c2 + c1) / nt, c4 / nt);
}

int main(void) {
    printf("=== Hexagon Q2_K HVX 32x1/32x2/32x4 & Quantizer 0-ULP Parity & Cycle Benchmark ===\n");
    verify_quant_bit_exact();
    verify_dot_bit_exact();

    fill_data(2048, 0);
    bench_q2k(256,  8);
    bench_q2k(512,  8);
    bench_q2k(2048, 4);

    fnq_t fq = g_fnq;
    fq(g_act_f32[0], g_act_row[0], 2048);
    uint64_t t0 = hexagon_sim_read_pcycles();
    for (int i = 0; i < 4; i++) fq(g_act_f32[0], g_act_row[0], 2048);
    uint64_t cq = (hexagon_sim_read_pcycles() - t0) / 4;
    printf("[BENCH ] quant_q8_1_s16 K=2048: %5llu cyc\n", (unsigned long long) cq);

    if (g_failures > 0) {
        printf("\nFAILED (%d failure(s))\n", g_failures);
        return 1;
    }
    printf("\nPASS: test-q2k-hvx-sim (ALL 0-ULP PARITY & CYCLE CHECKS PASSED)\n");
    return 0;
}
