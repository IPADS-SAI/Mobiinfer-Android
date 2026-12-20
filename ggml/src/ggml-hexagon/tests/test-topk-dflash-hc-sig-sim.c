// Multi-arch Hexagon simulator accuracy, timing, and ISA/spill verification for:
//   1. top_k_small_256_hvx (argsort-ops.c)
//   2. dsv4_hc_post_apply_sigmoid_f32 (dsv4-hc-ops.c)
//   3. hvx_dflash2_conv_tok_{t0_g16,k2_g16,multi_aligned,general} (binary-ops.c)
// Exercises exact production code extracted from the HTP op files through
// volatile indirect function pointers with runtime dimensions and tail sentinels.

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <hexagon_sim_timer.h>

#include "hvx-utils.h"
#include "hvx-sigmoid.h"

static const int32_t __attribute__((aligned(128))) argsort_ramp_lut[32] = {
    0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15,
    16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
};

#include "topk_dflash_hc_extracted.h"

#define SENTINEL_U32 0x76543210u
#define SENTINEL_I32 0x5A5A3C3C
#define GUARD_WORDS  64

static int g_failures = 0;

#define CHECK(cond, fmt, ...) do {                                                      \
    if (!(cond)) {                                                                      \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        g_failures++;                                                                   \
    }                                                                                   \
} while (0)

static inline int is_nonfinite_f32(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    return (u & 0x7F800000u) == 0x7F800000u;
}

static uint32_t g_rng = 0x12345678u;
static inline float next_f32(float lo, float hi) {
    uint32_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng = x;
    float u = (float) (x & 0x00FFFFFFu) * (1.0f / 16777216.0f);
    return lo + u * (hi - lo);
}

// =========================================================================
// 1. top_k_small_256_hvx
// =========================================================================
typedef void (*fn_topk_t)(const float *, int32_t *, uint32_t);
static volatile fn_topk_t g_fn_topk = top_k_small_256_hvx;

static float   g_topk_vals[256] __attribute__((aligned(128)));
static int32_t g_topk_idx[32 + GUARD_WORDS] __attribute__((aligned(128)));

static uint32_t f32_to_key_ref(float v) {
    uint32_t u;
    memcpy(&u, &v, 4);
    if (u == 0x80000000u) u = 0u;
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 1u;
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

static void topk_ref(const float * vals, int32_t * out, uint32_t k) {
    uint32_t keys[256];
    for (uint32_t i = 0; i < 256; ++i) keys[i] = f32_to_key_ref(vals[i]);
    for (uint32_t t = 0; t < k; ++t) {
        uint32_t best_k = 0;
        int32_t  best_i = 0;
        for (uint32_t i = 0; i < 256; ++i) {
            if (keys[i] > best_k) {
                best_k = keys[i];
                best_i = (int32_t) i;
            }
        }
        out[t] = best_i;
        keys[best_i] = 0u;
    }
}

static void test_topk_256(void) {
    fn_topk_t fn = g_fn_topk;
    static volatile uint32_t ks[5] = { 1u, 4u, 8u, 16u, 32u };

    for (int mode = 0; mode < 4; ++mode) {
        g_rng = 0xCAFEBABEu + (uint32_t) mode * 997u;
        for (int i = 0; i < 256; ++i) {
            if (mode == 0) {
                g_topk_vals[i] = next_f32(-10.0f, 10.0f);
            } else if (mode == 1) {
                // Heavy ties across all 8 HVX vectors
                g_topk_vals[i] = (float) ((i * 7 + 3) % 5) - 2.0f;
            } else if (mode == 2) {
                // Mix of +INF, -INF, +0.0f, -0.0f, NaN, and finite values
                if (i % 41 == 0)      g_topk_vals[i] = NAN;
                else if (i % 37 == 0) g_topk_vals[i] = -INFINITY;
                else if (i % 53 == 0) g_topk_vals[i] = INFINITY;
                else if (i % 19 == 0) g_topk_vals[i] = -0.0f;
                else if (i % 17 == 0) g_topk_vals[i] = 0.0f;
                else                  g_topk_vals[i] = next_f32(-5.0f, 5.0f);
            } else {
                // All -INF / NaN stress (zero duplicate indices)
                g_topk_vals[i] = (i & 1) ? -INFINITY : NAN;
            }
        }

        for (int ki = 0; ki < 5; ++ki) {
            uint32_t k = ks[ki];
            int32_t ref[32];
            topk_ref(g_topk_vals, ref, k);

            for (int g = 0; g < 32 + GUARD_WORDS; ++g) g_topk_idx[g] = SENTINEL_I32;
            fn(g_topk_vals, g_topk_idx, k);

            int mismatches = 0;
            for (uint32_t t = 0; t < k; ++t) {
                if (g_topk_idx[t] != ref[t]) mismatches++;
            }
            int bad_guard = 0;
            for (uint32_t t = k; t < 32 + GUARD_WORDS; ++t) {
                if (g_topk_idx[t] != SENTINEL_I32) bad_guard++;
            }
            CHECK(mismatches == 0, "topk mode=%d k=%u: %d mismatch(es)", mode, (unsigned) k, mismatches);
            CHECK(bad_guard == 0, "topk mode=%d k=%u: %d guard sentinel(s) corrupted", mode, (unsigned) k, bad_guard);
        }
    }

    // Timing for k=8 (Qwen4 256-expert top-8 routing) and k=32 (QSA)
    g_rng = 0x13579BDFu;
    for (int i = 0; i < 256; ++i) g_topk_vals[i] = next_f32(-10.0f, 10.0f);
    volatile uint32_t k8 = 8u, k32 = 32u;
    fn(g_topk_vals, g_topk_idx, k8);
    uint64_t t0 = hexagon_sim_read_pcycles();
    for (int it = 0; it < 16; ++it) fn(g_topk_vals, g_topk_idx, k8);
    uint64_t t1 = hexagon_sim_read_pcycles();

    fn(g_topk_vals, g_topk_idx, k32);
    uint64_t t2 = hexagon_sim_read_pcycles();
    for (int it = 0; it < 16; ++it) fn(g_topk_vals, g_topk_idx, k32);
    uint64_t t3 = hexagon_sim_read_pcycles();

    printf("BENCH top_k_small_256_hvx: k8=%llu pcycles | k32=%llu pcycles\n",
           (unsigned long long) ((t1 - t0) / 16), (unsigned long long) ((t3 - t2) / 16));
}

// =========================================================================
// 2. dsv4_hc_post_apply_sigmoid_f32
// =========================================================================
typedef void (*fn_sig_t)(uint8_t *, uint32_t, float, float);
static volatile fn_sig_t g_fn_sig = dsv4_hc_post_apply_sigmoid_f32;

static float g_sig_buf[2080 + GUARD_WORDS] __attribute__((aligned(128)));
static float g_sig_in[2080];

static void test_hc_post_sigmoid(void) {
    fn_sig_t fn = g_fn_sig;
    static volatile uint32_t sizes[6] = { 4u, 32u, 128u, 512u, 2048u, 2055u };
    const float pres[3]  = { 1.0f, 0.5f, 1.0f };
    const float posts[3] = { 1.0f, 2.0f, 2.0f };
    const float special[10] = { -100.0f, -85.0f, -84.9f, -18.0f, -1.0f, 0.0f, 1.0f, 18.0f, 85.0f, 100.0f };

    float worst_err = 0.0f;
    for (int sp = 0; sp < 3; ++sp) {
        for (int si = 0; si < 6; ++si) {
            uint32_t n = sizes[si];
            g_rng = 0x2468ACE1u + (uint32_t) (sp * 31 + si * 7);
            for (uint32_t i = 0; i < n; ++i) {
                float v = (i < 10u) ? special[i] : next_f32(-20.0f, 20.0f);
                g_sig_in[i] = g_sig_buf[i] = v;
            }
            for (uint32_t i = n; i < n + GUARD_WORDS; ++i) {
                uint32_t s = SENTINEL_U32;
                memcpy(&g_sig_buf[i], &s, 4);
            }

            fn((uint8_t *) g_sig_buf, n, pres[sp], posts[sp]);

            int nonfin = 0, bad_guard = 0;
            float max_err = 0.0f;
            for (uint32_t i = 0; i < n; ++i) {
                float got = g_sig_buf[i];
                if (is_nonfinite_f32(got)) {
                    nonfin++;
                    continue;
                }
                float x = g_sig_in[i] * pres[sp];
                float ref = (x <= -85.0f) ? 0.0f : (posts[sp] / (1.0f + expf(-x)));
                float err = fabsf(got - ref);
                if (err > max_err) max_err = err;
            }
            for (uint32_t i = n; i < n + GUARD_WORDS; ++i) {
                uint32_t u;
                memcpy(&u, &g_sig_buf[i], 4);
                if (u != SENTINEL_U32) bad_guard++;
            }
            if (max_err > worst_err) worst_err = max_err;
            const float tol = 3e-6f * fabsf(posts[sp]);
            CHECK(nonfin == 0, "hc_sig n=%u sp=%d: %d NaN/Inf", (unsigned) n, sp, nonfin);
            CHECK(bad_guard == 0, "hc_sig n=%u sp=%d: %d guard corrupted", (unsigned) n, sp, bad_guard);
            CHECK(max_err <= tol, "hc_sig n=%u sp=%d: max_err=%.3e > %.3e", (unsigned) n, sp, (double) max_err, (double) tol);
        }
    }

    // Timing for n=2048 (512 prefill tokens * 4)
    g_rng = 0x55AA1122u;
    for (uint32_t i = 0; i < 2048u; ++i) g_sig_in[i] = next_f32(-6.0f, 6.0f);
    volatile uint32_t n2048 = 2048u;
    memcpy(g_sig_buf, g_sig_in, 2048u * 4u);
    fn((uint8_t *) g_sig_buf, n2048, 1.0f, 2.0f);
    uint64_t t0 = hexagon_sim_read_pcycles();
    for (int it = 0; it < 16; ++it) fn((uint8_t *) g_sig_buf, n2048, 1.0f, 2.0f);
    uint64_t t1 = hexagon_sim_read_pcycles();

    memcpy(g_sig_buf, g_sig_in, 2048u * 4u);
    fn((uint8_t *) g_sig_buf, n2048, 0.5f, 2.0f);
    uint64_t t2 = hexagon_sim_read_pcycles();
    for (int it = 0; it < 16; ++it) fn((uint8_t *) g_sig_buf, n2048, 0.5f, 2.0f);
    uint64_t t3 = hexagon_sim_read_pcycles();

    printf("BENCH dsv4_hc_post_apply_sigmoid_f32 (n=2048): post2=%llu pcycles | pre05_post2=%llu pcycles | max_err=%.2e\n",
           (unsigned long long) ((t1 - t0) / 16), (unsigned long long) ((t3 - t2) / 16), (double) worst_err);
}

// =========================================================================
// 3. hvx_dflash2_conv_tok_{t0_g16,k2_g16,multi_aligned,general}
// =========================================================================
typedef void (*fn_df_k2_g16_t)(HVX_Vector *, const HVX_Vector *, const HVX_Vector *,
                               const HVX_Vector *, const HVX_Vector *,
                               const float *, const float *, uint32_t, const HVX_Vector *);
typedef void (*fn_df_multi_t)(HVX_Vector *, const uint8_t *, const uint8_t *, size_t,
                              uint32_t, uint32_t, const float *, uint32_t, uint32_t,
                              uint32_t, const HVX_Vector *);
typedef void (*fn_df_gen_t)(HVX_Vector *, const uint8_t *, const uint8_t *, size_t,
                            uint32_t, uint32_t, const float *, uint32_t, uint32_t,
                            uint32_t, const HVX_Vector *);

static volatile fn_df_k2_g16_t g_fn_df_k2_g16 = hvx_dflash2_conv_tok_k2_g16;
static volatile fn_df_multi_t  g_fn_df_multi  = hvx_dflash2_conv_tok_multi_aligned;
static volatile fn_df_gen_t    g_fn_df_gen    = hvx_dflash2_conv_tok_general;

#define DF_H 256u
#define DF_K 3u
static float g_df_x[DF_K * DF_H] __attribute__((aligned(128)));
static float g_df_b[DF_K * DF_H] __attribute__((aligned(128)));
static float g_df_res[DF_H]      __attribute__((aligned(128)));
static float g_df_out[DF_H + GUARD_WORDS] __attribute__((aligned(128)));
static float g_df_dyn[DF_K * DF_H + 32u]  __attribute__((aligned(128)));

static void test_dflash2_helpers(void) {
    g_rng = 0xDEADBEEFu;
    for (uint32_t i = 0; i < DF_K * DF_H; ++i) {
        g_df_x[i] = next_f32(-1.0f, 1.0f);
        g_df_b[i] = next_f32(-0.5f, 0.5f);
        g_df_dyn[i] = next_f32(-0.5f, 0.5f);
    }
    for (uint32_t i = 0; i < 32u; ++i) g_df_dyn[DF_K * DF_H + i] = 0.0f;
    for (uint32_t i = 0; i < DF_H; ++i) g_df_res[i] = next_f32(-1.0f, 1.0f);

    const uint32_t nvec = DF_H / 32u;
    const size_t row_bytes = DF_H * sizeof(float);

    // 3a. multi_aligned (group_size=32, K=3, with & without residual)
    for (int has_res = 0; has_res < 2; ++has_res) {
        for (uint32_t i = 0; i < DF_H + GUARD_WORDS; ++i) {
            uint32_t s = SENTINEL_U32;
            memcpy(&g_df_out[i], &s, 4);
        }
        const uint32_t gs = 32u, ng = DF_H / gs;
        g_fn_df_multi((HVX_Vector *) g_df_out, (const uint8_t *) g_df_x, (const uint8_t *) g_df_b,
                      row_bytes, 2u, 3u, g_df_dyn, ng, gs / 32u, nvec,
                      has_res ? (const HVX_Vector *) g_df_res : NULL);
        int nonfin = 0, bad_guard = 0;
        float max_err = 0.0f;
        for (uint32_t h = 0; h < DF_H; ++h) {
            if (is_nonfinite_f32(g_df_out[h])) { nonfin++; continue; }
            float acc = 0.0f;
            for (uint32_t tap = 0; tap < 3u; ++tap) {
                float xv = g_df_x[(2u - tap) * DF_H + h];
                float bv = g_df_b[tap * DF_H + h];
                float cv = g_df_dyn[tap * ng + h / gs];
                acc += xv * bv + xv * cv;
            }
            if (has_res) acc += g_df_res[h];
            float e = fabsf(g_df_out[h] - acc);
            if (e > max_err) max_err = e;
        }
        for (uint32_t i = DF_H; i < DF_H + GUARD_WORDS; ++i) {
            uint32_t u; memcpy(&u, &g_df_out[i], 4);
            if (u != SENTINEL_U32) bad_guard++;
        }
        CHECK(nonfin == 0 && bad_guard == 0 && max_err <= 1e-5f,
              "dflash2 multi_aligned res=%d: nonfin=%d guard=%d max_err=%.3e",
              has_res, nonfin, bad_guard, (double) max_err);
    }

    // 3b. general (group_size in {1, 2, 4, 8, 16}, K=3, with residual)
    static volatile uint32_t gsizes[5] = { 1u, 2u, 4u, 8u, 16u };
    for (int gi = 0; gi < 5; ++gi) {
        uint32_t gs = gsizes[gi];
        uint32_t ng = DF_H / gs;
        for (uint32_t i = 0; i < DF_H + GUARD_WORDS; ++i) {
            uint32_t s = SENTINEL_U32;
            memcpy(&g_df_out[i], &s, 4);
        }
        g_fn_df_gen((HVX_Vector *) g_df_out, (const uint8_t *) g_df_x, (const uint8_t *) g_df_b,
                    row_bytes, 2u, 3u, g_df_dyn, ng, gs, nvec, (const HVX_Vector *) g_df_res);
        int nonfin = 0, bad_guard = 0;
        float max_err = 0.0f;
        for (uint32_t h = 0; h < DF_H; ++h) {
            if (is_nonfinite_f32(g_df_out[h])) { nonfin++; continue; }
            float acc = 0.0f;
            for (uint32_t tap = 0; tap < 3u; ++tap) {
                float xv = g_df_x[(2u - tap) * DF_H + h];
                float bv = g_df_b[tap * DF_H + h];
                float cv = g_df_dyn[tap * ng + h / gs];
                acc += xv * bv + xv * cv;
            }
            acc += g_df_res[h];
            float e = fabsf(g_df_out[h] - acc);
            if (e > max_err) max_err = e;
        }
        for (uint32_t i = DF_H; i < DF_H + GUARD_WORDS; ++i) {
            uint32_t u; memcpy(&u, &g_df_out[i], 4);
            if (u != SENTINEL_U32) bad_guard++;
        }
        CHECK(nonfin == 0 && bad_guard == 0 && max_err <= 1e-5f,
              "dflash2 general gs=%u: nonfin=%d guard=%d max_err=%.3e",
              (unsigned) gs, nonfin, bad_guard, (double) max_err);
    }

    // 3c. Timing for k2_g16 and general(gs=8, K=3)
    volatile uint32_t nvec_v = nvec;
    uint64_t t0 = hexagon_sim_read_pcycles();
    for (int it = 0; it < 16; ++it) {
        g_fn_df_k2_g16((HVX_Vector *) g_df_out, (const HVX_Vector *) (g_df_x + DF_H),
                       (const HVX_Vector *) g_df_x, (const HVX_Vector *) g_df_b,
                       (const HVX_Vector *) (g_df_b + DF_H), g_df_dyn, g_df_dyn + 16u,
                       nvec_v, (const HVX_Vector *) g_df_res);
    }
    uint64_t t1 = hexagon_sim_read_pcycles();
    uint64_t t2 = hexagon_sim_read_pcycles();
    for (int it = 0; it < 16; ++it) {
        g_fn_df_gen((HVX_Vector *) g_df_out, (const uint8_t *) g_df_x, (const uint8_t *) g_df_b,
                    row_bytes, 2u, 3u, g_df_dyn, DF_H / 8u, 8u, nvec_v, (const HVX_Vector *) g_df_res);
    }
    uint64_t t3 = hexagon_sim_read_pcycles();
    printf("BENCH dflash2 (H=256): k2_g16=%llu pcycles | general_g8_k3=%llu pcycles\n",
           (unsigned long long) ((t1 - t0) / 16), (unsigned long long) ((t3 - t2) / 16));
}

int main(void) {
    test_topk_256();
    test_hc_post_sigmoid();
    test_dflash2_helpers();
    if (g_failures > 0) {
        fprintf(stderr, "FAIL: %d failure(s)\n", g_failures);
        return 1;
    }
    printf("PASS: all topk / dflash2 / hc-sigmoid HVX tests passed\n");
    return 0;
}
