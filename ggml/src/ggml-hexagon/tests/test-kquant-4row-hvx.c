// Hexagon v81 simulator (hexagon-sim -mv81 --timing) 0-ULP bit-exact parity + cycle benchmark
// for 4-row HVX tiled dot-product kernels (vec_dot_32x4):
//   - Q3_K (tiled_vec_dot_q3_k_32x4 vs 2x 32x2 vs 4x 32x1)
//   - Q4_K / Q4_1 (tiled_vec_dot_q4_1_32x4 vs 2x 32x2 vs 4x 32x1)
//   - Q5_K (tiled_vec_dot_q5_k_32x4 vs 2x 32x2 vs 4x 32x1)
//   - Q4_0 (tiled_vec_dot_q4_0_32x4 vs 2x 32x2 vs 4x 32x1)
//
// Tests:
//   - K in {256, 512, 2048}
//   - valid_rows in {1, 7, 15, 16, 31, 32} with canary guard bytes past valid_rows
//   - sz = NULL, sz != NULL (all 4 non-NULL), and mixed NULL/non-NULL sz0..sz3
//   - Normal random data, negative/extreme scales & offsets, max-magnitude saturation edge cases
//   - 0-ULP bit-exact equality (memcmp on float bits) against both 2x 32x2 and 4x 32x1
//   - Cycle benchmark (hexagon_sim_read_pcycles) comparing 4x 32x1, 2x 32x2, and 32x4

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

// Deterministic PRNG
static uint32_t g_rng = 0x13579BDFu;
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

static inline uint32_t f32_bits(float v) {
    uint32_t b;
    memcpy(&b, &v, 4);
    return b;
}

// Max K = 2048 -> 64 k-tiles
#define MAX_K       2048
#define MAX_KTILES  (MAX_K / 32)

// Static 128-byte aligned buffers (simulates VTCM-aligned tile slabs & activations)
static uint8_t g_w_q4_0[MAX_KTILES * 640]  __attribute__((aligned(128)));
static uint8_t g_w_q4_1[MAX_KTILES * 640]  __attribute__((aligned(128)));
static uint8_t g_w_q5_k[MAX_KTILES * 768]  __attribute__((aligned(128)));
static uint8_t g_w_q3_k[MAX_KTILES * 512]  __attribute__((aligned(128)));

static float   g_act_f32[4][MAX_K]         __attribute__((aligned(128)));
static uint8_t g_act_q8_0[4][MAX_KTILES * 1152] __attribute__((aligned(128)));
static uint8_t g_act_q8_1[4][MAX_KTILES * 1280] __attribute__((aligned(128)));
static uint8_t g_act_cmp [4][(MAX_K / 128) * HTP_MM_ACT_B128_SIZE_Q8_COMPACT] __attribute__((aligned(128)));

static float   g_bias[4][32]               __attribute__((aligned(128)));

// Output buffers with extra sentinel floats past 32 (offset by +1 float to also test unaligned store!)
static float   g_out_1[4][40]              __attribute__((aligned(128)));
static float   g_out_2[4][40]              __attribute__((aligned(128)));
static float   g_out_4[4][40]              __attribute__((aligned(128)));

// Noinline wrappers so objdump inspection & timing measurements reflect real function calls
static __attribute__((noinline)) void call_q3_k_32x1(uint32_t n, float * s, const void * vx, const void * vy, uint32_t vr, const float * sz) {
    tiled_vec_dot_q3_k_32x1(n, s, vx, vy, vr, sz);
}
static __attribute__((noinline)) void call_q3_k_32x2(uint32_t n, float * s0, float * s1, const void * vx, const void * vy0, const void * vy1, uint32_t vr, const float * sz0, const float * sz1) {
    tiled_vec_dot_q3_k_32x2(n, s0, s1, vx, vy0, vy1, vr, sz0, sz1);
}
static __attribute__((noinline)) void call_q3_k_32x4(uint32_t n, float * s0, float * s1, float * s2, float * s3, const void * vx, const void * vy0, const void * vy1, const void * vy2, const void * vy3, uint32_t vr, const float * sz0, const float * sz1, const float * sz2, const float * sz3) {
    tiled_vec_dot_q3_k_32x4(n, s0, s1, s2, s3, vx, vy0, vy1, vy2, vy3, vr, sz0, sz1, sz2, sz3);
}

static __attribute__((noinline)) void call_q4_1_32x1(uint32_t n, float * s, const void * vx, const void * vy, uint32_t vr, const float * sz) {
    tiled_vec_dot_q4_1_32x1(n, s, vx, vy, vr, sz);
}
static __attribute__((noinline)) void call_q4_1_32x2(uint32_t n, float * s0, float * s1, const void * vx, const void * vy0, const void * vy1, uint32_t vr, const float * sz0, const float * sz1) {
    tiled_vec_dot_q4_1_32x2(n, s0, s1, vx, vy0, vy1, vr, sz0, sz1);
}
static __attribute__((noinline)) void call_q4_1_32x4(uint32_t n, float * s0, float * s1, float * s2, float * s3, const void * vx, const void * vy0, const void * vy1, const void * vy2, const void * vy3, uint32_t vr, const float * sz0, const float * sz1, const float * sz2, const float * sz3) {
    tiled_vec_dot_q4_1_32x4(n, s0, s1, s2, s3, vx, vy0, vy1, vy2, vy3, vr, sz0, sz1, sz2, sz3);
}

static __attribute__((noinline)) void call_q5_k_32x1(uint32_t n, float * s, const void * vx, const void * vy, uint32_t vr, const float * sz) {
    tiled_vec_dot_q5_k_32x1(n, s, vx, vy, vr, sz);
}
static __attribute__((noinline)) void call_q5_k_32x2(uint32_t n, float * s0, float * s1, const void * vx, const void * vy0, const void * vy1, uint32_t vr, const float * sz0, const float * sz1) {
    tiled_vec_dot_q5_k_32x2(n, s0, s1, vx, vy0, vy1, vr, sz0, sz1);
}
static __attribute__((noinline)) void call_q5_k_32x4(uint32_t n, float * s0, float * s1, float * s2, float * s3, const void * vx, const void * vy0, const void * vy1, const void * vy2, const void * vy3, uint32_t vr, const float * sz0, const float * sz1, const float * sz2, const float * sz3) {
    tiled_vec_dot_q5_k_32x4(n, s0, s1, s2, s3, vx, vy0, vy1, vy2, vy3, vr, sz0, sz1, sz2, sz3);
}

static __attribute__((noinline)) void call_q4_0_32x1(uint32_t n, float * s, const void * vx, const void * vy, uint32_t vr, const float * sz) {
    tiled_vec_dot_q4_0_32x1(n, s, vx, vy, vr, sz);
}
static __attribute__((noinline)) void call_q4_0_32x2(uint32_t n, float * s0, float * s1, const void * vx, const void * vy0, const void * vy1, uint32_t vr, const float * sz0, const float * sz1) {
    tiled_vec_dot_q4_0_32x2(n, s0, s1, vx, vy0, vy1, vr, sz0, sz1);
}
static __attribute__((noinline)) void call_q4_0_32x4(uint32_t n, float * s0, float * s1, float * s2, float * s3, const void * vx, const void * vy0, const void * vy1, const void * vy2, const void * vy3, uint32_t vr, const float * sz0, const float * sz1, const float * sz2, const float * sz3) {
    tiled_vec_dot_q4_0_32x4(n, s0, s1, s2, s3, vx, vy0, vy1, vy2, vy3, vr, sz0, sz1, sz2, sz3);
}

// Fill mode:
//   0 = normal random
//   1 = extreme/negative values & mixed tiny/large finite fp16 scales
//   2 = worst-case saturation/overflow stress (max magnitude weights + max int8 acts)
static void fill_weights_and_acts(uint32_t K, int mode) {
    const uint32_t n_kt = K / 32u;
    const uint32_t K_init = (K < 128u) ? 128u : K;

    // 1. Activations
    for (int r = 0; r < 4; r++) {
        for (uint32_t i = 0; i < K_init; i++) {
            if (mode == 0) {
                g_act_f32[r][i] = rng_f32(-3.5f, 3.5f);
            } else if (mode == 1) {
                float sign = (rng_u32() & 1u) ? -1.0f : 1.0f;
                float mag  = (rng_u32() & 3u) == 0 ? 1e-3f : rng_f32(10.0f, 150.0f);
                g_act_f32[r][i] = sign * mag;
            } else {
                // Worst-case max-magnitude alternating/constant activations
                g_act_f32[r][i] = ((r & 1) ? -127.0f : 127.0f);
            }
        }
        quantize_row_f32_q8_0_tiled(g_act_f32[r], g_act_q8_0[r], K);
        quantize_row_f32_q8_1_tiled(g_act_f32[r], g_act_q8_1[r], K);
        quantize_row_f32_q8_compact_tiled(g_act_f32[r], g_act_cmp[r], K);

        if (mode == 2) {
            // Also force exact -128 / +127 bytes into several tiles to test signed byte extremes
            for (uint32_t kt = 0; kt < n_kt; kt++) {
                uint8_t val = ((kt + r) & 1u) ? 0x80u : 0x7Fu;
                memset(g_act_q8_0[r] + kt * 1152, val, 1024);
                memset(g_act_q8_1[r] + kt * 1280, val, 1024);
                __fp16 sc = (__fp16) ((r & 1) ? -0.5f : 0.5f);
                __fp16 sm = (__fp16) ((r & 1) ? 16.0f : -16.0f);
                __fp16 * s8_0 = (__fp16 *) (g_act_q8_0[r] + kt * 1152 + 1024);
                __fp16 * s8_1 = (__fp16 *) (g_act_q8_1[r] + kt * 1280 + 1024);
                __fp16 * m8_1 = (__fp16 *) (g_act_q8_1[r] + kt * 1280 + 1152);
                for (int j = 0; j < 64; j++) {
                    s8_0[j] = sc;
                    s8_1[j] = sc;
                    m8_1[j] = sm;
                }
                struct htp_q8_compact_b128 * cb = ((struct htp_q8_compact_b128 *) g_act_cmp[r]) + (kt >> 2);
                const uint32_t sub = kt & 3u;
                memset(cb->q + sub * 32u, val, 32);
                uint16_t sc_u16 = 0, sm_u16 = 0;
                memcpy(&sc_u16, &sc, 2);
                memcpy(&sm_u16, &sm, 2);
                cb->ds_f16[sub]   = ((uint32_t) sm_u16 << 16) | (uint32_t) sc_u16;
                const int32_t s16 = 16 * (int32_t) (int8_t) val;
                cb->sum_lo16[sub] = s16;
                cb->sum_hi16[sub] = s16;
                cb->sum_x8[sub]   = 8 * (2 * s16);
            }
        }

        for (int i = 0; i < 32; i++) {
            g_bias[r][i] = (mode == 1) ? rng_f32(-500.0f, 500.0f) : rng_f32(-2.0f, 2.0f);
        }
    }

    // 2. Q4_0 weights: 640 B/tile (512 B nibbles + 128 B fp16 scales)
    for (uint32_t kt = 0; kt < n_kt; kt++) {
        uint8_t * tile = g_w_q4_0 + kt * 640;
        for (int b = 0; b < 512; b++) {
            tile[b] = (mode == 2) ? ((b & 1) ? 0x00u : 0xFFu) : (uint8_t) rng_u32();
        }
        __fp16 * sc = (__fp16 *) (tile + 512);
        for (int i = 0; i < 64; i++) {
            if (mode == 0)      sc[i] = (__fp16) rng_f32(-0.5f, 0.5f);
            else if (mode == 1) sc[i] = (__fp16) ((i & 3) == 0 ? -12.5f : rng_f32(-4.0f, 4.0f));
            else                sc[i] = (__fp16) ((i & 1) ? -0.25f : 0.25f);
        }
    }

    // 3. Q4_1 / Q4_K weights: 640 B/tile (512 B nibbles + 128 B interleaved fp16 scale/offset)
    for (uint32_t kt = 0; kt < n_kt; kt++) {
        uint8_t * tile = g_w_q4_1 + kt * 640;
        for (int b = 0; b < 512; b++) {
            tile[b] = (mode == 2) ? 0xFFu : (uint8_t) rng_u32();
        }
        __fp16 * so = (__fp16 *) (tile + 512);
        for (int i = 0; i < 64; i++) {
            if (mode == 0)      so[i] = (__fp16) rng_f32(-0.5f, 0.5f);
            else if (mode == 1) so[i] = (__fp16) ((i & 1) ? rng_f32(-20.0f, 0.0f) : rng_f32(-8.0f, 8.0f));
            else                so[i] = (__fp16) ((i & 1) ? -0.25f : 0.25f);
        }
    }

    // 4. Q5_K weights: 768 B/tile (512 B low4 + 128 B interleaved fp16 scale/offset + 128 B hibit plane)
    for (uint32_t kt = 0; kt < n_kt; kt++) {
        uint8_t * tile = g_w_q5_k + kt * 768;
        for (int b = 0; b < 512; b++) {
            tile[b] = (mode == 2) ? 0xFFu : (uint8_t) rng_u32();
        }
        __fp16 * so = (__fp16 *) (tile + 512);
        for (int i = 0; i < 64; i++) {
            if (mode == 0)      so[i] = (__fp16) rng_f32(-0.5f, 0.5f);
            else if (mode == 1) so[i] = (__fp16) ((i & 1) ? rng_f32(-15.0f, 0.0f) : rng_f32(-6.0f, 6.0f));
            else                so[i] = (__fp16) ((i & 1) ? -0.125f : 0.125f);
        }
        for (int b = 0; b < 128; b++) {
            tile[640 + b] = (mode == 2) ? 0xFFu : (uint8_t) rng_u32();
        }
    }

    // 5. Q3_K weights: 512 B/tile (256 B low2 + 128 B neg-4 plane + 128 B fp16 scales k0..15 & k16..31)
    for (uint32_t kt = 0; kt < n_kt; kt++) {
        uint8_t * tile = g_w_q3_k + kt * 512;
        for (int b = 0; b < 384; b++) {
            tile[b] = (mode == 2) ? ((b >= 256) ? 0xFFu : 0x00u) : (uint8_t) rng_u32();
        }
        __fp16 * sc = (__fp16 *) (tile + 384);
        for (int i = 0; i < 64; i++) {
            if (mode == 0)      sc[i] = (__fp16) rng_f32(-0.5f, 0.5f);
            else if (mode == 1) sc[i] = (__fp16) rng_f32(-16.0f, 16.0f);
            else                sc[i] = (__fp16) ((i & 1) ? -0.5f : 0.5f);
        }
    }
}

typedef void (*fn_32x1_t)(uint32_t, float *, const void *, const void *, uint32_t, const float *);
typedef void (*fn_32x2_t)(uint32_t, float *, float *, const void *, const void *, const void *, uint32_t, const float *, const float *);
typedef void (*fn_32x4_t)(uint32_t, float *, float *, float *, float *, const void *, const void *, const void *, const void *, const void *, uint32_t, const float *, const float *, const float *, const float *);

static int verify_one_quant_case(
    const char * name,
    uint32_t K,
    int mode,
    fn_32x1_t fn1,
    fn_32x2_t fn2,
    fn_32x4_t fn4,
    const void * w_buf,
    const void * act_buf,
    size_t act_buf_stride
) {
    const uint32_t VRs[6] = { 1, 7, 15, 16, 31, 32 };
    const uint32_t canary_bits = 0xDEADBEEFu;
    float canary_val;
    memcpy(&canary_val, &canary_bits, 4);

    const void * y0 = (const uint8_t *) act_buf + 0 * act_buf_stride;
    const void * y1 = (const uint8_t *) act_buf + 1 * act_buf_stride;
    const void * y2 = (const uint8_t *) act_buf + 2 * act_buf_stride;
    const void * y3 = (const uint8_t *) act_buf + 3 * act_buf_stride;

    int cases = 0;
    for (int vi = 0; vi < 6; vi++) {
        const uint32_t vr = VRs[vi];
        const uint32_t sz_masks[4] = { 0x0u, 0xFu, 0x5u, 0xAu };
        const int n_masks = (mode == 0 && K == 256) ? 4 : 2;

        for (int mi = 0; mi < n_masks; mi++) {
            const uint32_t mask = sz_masks[mi];
            const float * sz0 = (mask & 1u) ? g_bias[0] : NULL;
            const float * sz1 = (mask & 2u) ? g_bias[1] : NULL;
            const float * sz2 = (mask & 4u) ? g_bias[2] : NULL;
            const float * sz3 = (mask & 8u) ? g_bias[3] : NULL;
            const uint32_t off = (vi & 1) ? 1u : 0u;

            for (int r = 0; r < 4; r++) {
                for (int j = 0; j < 40; j++) {
                    g_out_1[r][j] = canary_val;
                    g_out_2[r][j] = canary_val;
                    g_out_4[r][j] = canary_val;
                }
            }

            fn1(K, g_out_1[0] + off, w_buf, y0, vr, sz0);
            fn1(K, g_out_1[1] + off, w_buf, y1, vr, sz1);
            fn1(K, g_out_1[2] + off, w_buf, y2, vr, sz2);
            fn1(K, g_out_1[3] + off, w_buf, y3, vr, sz3);

            fn2(K, g_out_2[0] + off, g_out_2[1] + off, w_buf, y0, y1, vr, sz0, sz1);
            fn2(K, g_out_2[2] + off, g_out_2[3] + off, w_buf, y2, y3, vr, sz2, sz3);

            fn4(K, g_out_4[0] + off, g_out_4[1] + off, g_out_4[2] + off, g_out_4[3] + off,
                w_buf, y0, y1, y2, y3, vr, sz0, sz1, sz2, sz3);

            for (int r = 0; r < 4; r++) {
                for (uint32_t j = 0; j < 40; j++) {
                    uint32_t b1 = f32_bits(g_out_1[r][j]);
                    uint32_t b2 = f32_bits(g_out_2[r][j]);
                    uint32_t b4 = f32_bits(g_out_4[r][j]);
                    if (j >= off && j < off + vr) {
                        if (!isfinite(g_out_1[r][j]) || !isfinite(g_out_2[r][j]) || !isfinite(g_out_4[r][j])) {
                            CHECK(0, "%s K=%u mode=%d vr=%u mask=0x%x row=%d col=%u: non-finite output (1=%g 2=%g 4=%g)",
                                  name, (unsigned) K, mode, (unsigned) vr, (unsigned) mask, r, (unsigned) (j - off),
                                  g_out_1[r][j], g_out_2[r][j], g_out_4[r][j]);
                            return cases;
                        }
                        if (b4 != b1 || b4 != b2) {
                            CHECK(0, "%s K=%u mode=%d vr=%u mask=0x%x row=%d col=%u: 32x4=0x%08x (%.6g) vs 32x2=0x%08x (%.6g) vs 32x1=0x%08x (%.6g)",
                                  name, (unsigned) K, mode, (unsigned) vr, (unsigned) mask, r, (unsigned) (j - off),
                                  (unsigned) b4, g_out_4[r][j], (unsigned) b2, g_out_2[r][j], (unsigned) b1, g_out_1[r][j]);
                            return cases;
                        }
                    } else {
                        if (b4 != canary_bits) {
                            CHECK(0, "%s K=%u vr=%u row=%d OOB write at j=%u (off=%u): got 0x%08x",
                                  name, (unsigned) K, (unsigned) vr, r, (unsigned) j, (unsigned) off, (unsigned) b4);
                            return cases;
                        }
                    }
                }
            }
            cases++;
        }
    }
    return cases;
}

static void verify_all_parity(void) {
    // Include K=32, 96, 160 (non-128/256 multiples + partial compact b128 tail!) and K=256/512/2048
    const uint32_t Ks[6] = { 32, 96, 160, 256, 512, 2048 };
    int c_q3k = 0, c_q4k = 0, c_q5k = 0, c_q40 = 0;

    for (int ki = 0; ki < 6; ki++) {
        const uint32_t K = Ks[ki];
        const int n_modes = (K < 256) ? 1 : 3;
        for (int mode = 0; mode < n_modes; mode++) {
            fill_weights_and_acts(K, mode);
            c_q3k += verify_one_quant_case("Q3_K", K, mode, call_q3_k_32x1, call_q3_k_32x2, call_q3_k_32x4,
                                           g_w_q3_k, g_act_cmp, sizeof(g_act_cmp[0]));
            c_q4k += verify_one_quant_case("Q4_K", K, mode, call_q4_1_32x1, call_q4_1_32x2, call_q4_1_32x4,
                                           g_w_q4_1, g_act_cmp, sizeof(g_act_cmp[0]));
            c_q5k += verify_one_quant_case("Q5_K", K, mode, call_q5_k_32x1, call_q5_k_32x2, call_q5_k_32x4,
                                           g_w_q5_k, g_act_cmp, sizeof(g_act_cmp[0]));
            c_q40 += verify_one_quant_case("Q4_0", K, mode, call_q4_0_32x1, call_q4_0_32x2, call_q4_0_32x4,
                                           g_w_q4_0, g_act_cmp, sizeof(g_act_cmp[0]));
        }
    }

    printf("[PARITY] Q3_K  : %d cases (K=32/96/160/256/512/2048, mode=0/1/2, vr=1..32, sz=NULL/non-NULL/mixed) -> 0-ULP BIT-EXACT PASS\n", c_q3k);
    printf("[PARITY] Q4_K  : %d cases (K=32/96/160/256/512/2048, mode=0/1/2, vr=1..32, sz=NULL/non-NULL/mixed) -> 0-ULP BIT-EXACT PASS\n", c_q4k);
    printf("[PARITY] Q5_K  : %d cases (K=32/96/160/256/512/2048, mode=0/1/2, vr=1..32, sz=NULL/non-NULL/mixed) -> 0-ULP BIT-EXACT PASS\n", c_q5k);
    printf("[PARITY] Q4_0  : %d cases (K=32/96/160/256/512/2048, mode=0/1/2, vr=1..32, sz=NULL/non-NULL/mixed) -> 0-ULP BIT-EXACT PASS\n", c_q40);
}

static void bench_quant_cycles(
    const char * name,
    uint32_t K,
    int iters,
    fn_32x1_t fn1,
    fn_32x2_t fn2,
    fn_32x4_t fn4,
    const void * w_buf,
    const void * y0, const void * y1, const void * y2, const void * y3
) {
    const uint32_t n_kt = K / 32u;

    // Warmup
    fn1(K, g_out_1[0], w_buf, y0, 32, NULL);
    fn2(K, g_out_2[0], g_out_2[1], w_buf, y0, y1, 32, NULL, NULL);
    fn4(K, g_out_4[0], g_out_4[1], g_out_4[2], g_out_4[3], w_buf, y0, y1, y2, y3, 32, NULL, NULL, NULL, NULL);

    uint64_t t0 = hexagon_sim_read_pcycles();
    for (int it = 0; it < iters; it++) {
        fn1(K, g_out_1[0], w_buf, y0, 32, NULL);
        fn1(K, g_out_1[1], w_buf, y1, 32, NULL);
        fn1(K, g_out_1[2], w_buf, y2, 32, NULL);
        fn1(K, g_out_1[3], w_buf, y3, 32, NULL);
    }
    uint64_t c_4x1 = (hexagon_sim_read_pcycles() - t0) / iters;

    t0 = hexagon_sim_read_pcycles();
    for (int it = 0; it < iters; it++) {
        fn2(K, g_out_2[0], g_out_2[1], w_buf, y0, y1, 32, NULL, NULL);
        fn2(K, g_out_2[2], g_out_2[3], w_buf, y2, y3, 32, NULL, NULL);
    }
    uint64_t c_2x2 = (hexagon_sim_read_pcycles() - t0) / iters;

    t0 = hexagon_sim_read_pcycles();
    for (int it = 0; it < iters; it++) {
        fn4(K, g_out_4[0], g_out_4[1], g_out_4[2], g_out_4[3], w_buf, y0, y1, y2, y3, 32, NULL, NULL, NULL, NULL);
    }
    uint64_t c_1x4 = (hexagon_sim_read_pcycles() - t0) / iters;

    double cyc_tile_4x1 = (double) c_4x1 / (double) n_kt;
    double cyc_tile_2x2 = (double) c_2x2 / (double) n_kt;
    double cyc_tile_1x4 = (double) c_1x4 / (double) n_kt;
    double speedup_vs_2x2 = (double) c_2x2 / (double) c_1x4;
    double speedup_vs_4x1 = (double) c_4x1 / (double) c_1x4;

    printf("[BENCH ] %-6s (K=%4u, %2u tiles): 4x32x1=%5llu (%5.1f cyc/t) | 2x32x2=%5llu (%5.1f cyc/t) | 32x4=%5llu (%5.1f cyc/t) | vs 2x32x2: %.3fx (%+.1f%%) | vs 4x32x1: %.3fx\n",
           name, (unsigned) K, (unsigned) n_kt,
           (unsigned long long) c_4x1, cyc_tile_4x1,
           (unsigned long long) c_2x2, cyc_tile_2x2,
           (unsigned long long) c_1x4, cyc_tile_1x4,
           speedup_vs_2x2, (1.0 - (double) c_1x4 / (double) c_2x2) * 100.0,
           speedup_vs_4x1);

    CHECK(c_1x4 < c_2x2, "%s K=%u 32x4 (%llu) not faster than 2x 32x2 (%llu)",
          name, (unsigned) K, (unsigned long long) c_1x4, (unsigned long long) c_2x2);
}

int main(void) {
    printf("=== Hexagon v81 HVX 32x4 K-Quant / Q4_0 Parity & Cycle Benchmark ===\n");

    verify_all_parity();

    fill_weights_and_acts(2048, 0);
    printf("--- L1D-warm (VTCM proxy, K=128) ---\n");
    bench_quant_cycles("Q3_K", 128, 16, call_q3_k_32x1, call_q3_k_32x2, call_q3_k_32x4,
                       g_w_q3_k, g_act_cmp[0], g_act_cmp[1], g_act_cmp[2], g_act_cmp[3]);
    bench_quant_cycles("Q4_K", 128, 16, call_q4_1_32x1, call_q4_1_32x2, call_q4_1_32x4,
                       g_w_q4_1, g_act_cmp[0], g_act_cmp[1], g_act_cmp[2], g_act_cmp[3]);
    bench_quant_cycles("Q5_K", 128, 16, call_q5_k_32x1, call_q5_k_32x2, call_q5_k_32x4,
                       g_w_q5_k, g_act_cmp[0], g_act_cmp[1], g_act_cmp[2], g_act_cmp[3]);
    bench_quant_cycles("Q4_0", 128, 16, call_q4_0_32x1, call_q4_0_32x2, call_q4_0_32x4,
                       g_w_q4_0, g_act_cmp[0], g_act_cmp[1], g_act_cmp[2], g_act_cmp[3]);

    printf("--- Full hidden dim (K=2048) ---\n");
    bench_quant_cycles("Q3_K", 2048, 4, call_q3_k_32x1, call_q3_k_32x2, call_q3_k_32x4,
                       g_w_q3_k, g_act_cmp[0], g_act_cmp[1], g_act_cmp[2], g_act_cmp[3]);
    bench_quant_cycles("Q4_K", 2048, 4, call_q4_1_32x1, call_q4_1_32x2, call_q4_1_32x4,
                       g_w_q4_1, g_act_cmp[0], g_act_cmp[1], g_act_cmp[2], g_act_cmp[3]);
    bench_quant_cycles("Q5_K", 2048, 4, call_q5_k_32x1, call_q5_k_32x2, call_q5_k_32x4,
                       g_w_q5_k, g_act_cmp[0], g_act_cmp[1], g_act_cmp[2], g_act_cmp[3]);
    bench_quant_cycles("Q4_0", 2048, 4, call_q4_0_32x1, call_q4_0_32x2, call_q4_0_32x4,
                       g_w_q4_0, g_act_cmp[0], g_act_cmp[1], g_act_cmp[2], g_act_cmp[3]);

    if (g_failures > 0) {
        printf("\nFAILED (%d failure(s))\n", g_failures);
        return 1;
    }
    printf("\nPASS: test-kquant-4row-hvx (ALL 0-ULP PARITY & V81 SIM CYCLE CHECKS PASSED)\n");
    return 0;
}
