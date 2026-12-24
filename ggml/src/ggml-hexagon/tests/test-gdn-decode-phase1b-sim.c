// Multi-arch Hexagon simulator accuracy + timing verification for GDN decode kernels
// (gdn_step_scalar_128_rows_f32 snap/nosnap, gdn_step_scalar_f32, gdn_step_kda_f32).
// Exercises production code extracted directly from gated-delta-net-ops.c through
// indirect volatile function pointers with runtime dimensions and tail sentinels.

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <hexagon_sim_timer.h>

#include "hvx-utils.h"
#include "hvx-exp.h"

#ifndef HTP_GDN_L2_NORM_NONE
#define HTP_GDN_L2_NORM_NONE      0u
#define HTP_GDN_L2_NORM_CLAMP     1u
#define HTP_GDN_L2_NORM_RMS_SCALE 2u
#endif

#include "gdn_decode_extracted.h"

#define SENTINEL_U32 0x76543210u
#define SENTINEL_U16 0x5A3Cu
#define GUARD_FLOATS 64
#define GUARD_F16    128

static int g_failures = 0;

#define CHECK(cond, fmt, ...) do {                                               \
    if (!(cond)) {                                                               \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        g_failures++;                                                            \
    }                                                                            \
} while (0)

static inline int is_nonfinite_f32(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    return (u & 0x7F800000u) == 0x7F800000u;
}

static uint32_t g_rng = 0x9E3779B9u;
static inline float next_f32(float lo, float hi) {
    uint32_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng = x;
    float u = (float) (x & 0x00FFFFFFu) * (1.0f / 16777216.0f);
    return lo + u * (hi - lo);
}

static void gdn_step_scalar_ref32(
    float * s, float * attn_out,
    const float * q, const float * k, const float * v,
    float g_scalar, float beta, float scale, uint32_t S_v
) {
    const float gate = expf(g_scalar);
    for (uint32_t j = 0; j < S_v; ++j) {
        float * row = s + (size_t) j * S_v;
        float sum_k = 0.0f;
        for (uint32_t i = 0; i < S_v; ++i) {
            row[i] *= gate;
            sum_k += row[i] * k[i];
        }
        const float delta = (v[j] - sum_k) * beta;
        float sum_q = 0.0f;
        for (uint32_t i = 0; i < S_v; ++i) {
            row[i] += k[i] * delta;
            sum_q += row[i] * q[i];
        }
        attn_out[j] = sum_q * scale;
    }
}

static void gdn_step_kda_ref32(
    float * s, float * attn_out,
    const float * q, const float * k, const float * v,
    const float * g_vec, float beta, float scale, uint32_t S_v
) {
    float gate[128];
    for (uint32_t i = 0; i < S_v; ++i) {
        gate[i] = expf(g_vec[i]);
    }
    for (uint32_t j = 0; j < S_v; ++j) {
        float * row = s + (size_t) j * S_v;
        float sum_k = 0.0f;
        for (uint32_t i = 0; i < S_v; ++i) {
            row[i] *= gate[i];
            sum_k += row[i] * k[i];
        }
        const float delta = (v[j] - sum_k) * beta;
        float sum_q = 0.0f;
        for (uint32_t i = 0; i < S_v; ++i) {
            row[i] += k[i] * delta;
            sum_q += row[i] * q[i];
        }
        attn_out[j] = sum_q * scale;
    }
}

static __attribute__((noinline)) void call_step_scalar_generic(
    float * s_work, float * attn_out,
    const float * q_t, const float * k_t, const float * v_t, const float * g_t,
    float beta_val, float scale, uint32_t S_v
) {
    gdn_step_scalar_f32(s_work, attn_out, q_t, k_t, v_t, g_t, beta_val, scale, S_v,
                        HTP_GDN_L2_NORM_NONE, 1e-6f);
}

static __attribute__((noinline)) void call_step_kda_generic(
    float * s_work, float * attn_out,
    const float * q_t, const float * k_t, const float * v_t, const float * g_t,
    float beta_val, float scale, uint32_t S_v
) {
    gdn_step_kda_f32(s_work, attn_out, q_t, k_t, v_t, g_t, beta_val, scale, S_v);
}

typedef void (*fn_128_t)(float *, float *, const HVX_Vector *, const HVX_Vector *,
                         const HVX_Vector *, HVX_Vector, HVX_Vector, HVX_Vector, uint8_t *);
typedef void (*fn_gen_t)(float *, float *, const float *, const float *,
                         const float *, const float *, float, float, uint32_t);

static volatile fn_128_t g_fn_128    = gdn_step_scalar_128_rows_f32;
static volatile fn_gen_t g_fn_scalar = call_step_scalar_generic;
static volatile fn_gen_t g_fn_kda    = call_step_kda_generic;

static float    g_s_snap[128 * 128 + GUARD_FLOATS]   __attribute__((aligned(128)));
static float    g_s_nosnap[128 * 128 + GUARD_FLOATS] __attribute__((aligned(128)));
static float    g_s_ref[128 * 128];
static float    g_a_snap[128 + GUARD_FLOATS]         __attribute__((aligned(128)));
static float    g_a_nosnap[128 + GUARD_FLOATS]       __attribute__((aligned(128)));
static float    g_a_ref[128];
static uint16_t g_snap_f16[128 * 128 + GUARD_F16]    __attribute__((aligned(128)));
static float    g_q[128] __attribute__((aligned(128)));
static float    g_k[128] __attribute__((aligned(128)));
static float    g_v[128] __attribute__((aligned(128)));
static float    g_g[128] __attribute__((aligned(128)));

static void fill_guard_f32(float * base, size_t n) {
    uint32_t s = SENTINEL_U32;
    for (size_t i = 0; i < GUARD_FLOATS; ++i) {
        memcpy(&base[n + i], &s, sizeof(s));
    }
}

static void check_guard_f32(const char * tag, const float * base, size_t n) {
    int bad = 0;
    for (size_t i = 0; i < GUARD_FLOATS; ++i) {
        uint32_t v;
        memcpy(&v, &base[n + i], sizeof(v));
        if (v != SENTINEL_U32) {
            bad++;
        }
    }
    CHECK(bad == 0, "%s: %d f32 guard sentinel(s) corrupted", tag, bad);
}

static void test_128_rows_accuracy_and_timing(void) {
    const float gates[4] = { 0.85f, 1e-38f, 0.0f, 0.99f };
    const float scales[4] = { 1.0f, 1.0f, 1.0f, 90000.0f };
    const char * names[4] = { "128_normal", "128_subnorm", "128_zero", "128_f16clamp" };
    fn_128_t fn = g_fn_128;

    for (int c = 0; c < 4; ++c) {
        g_rng = 0x13572468u + (uint32_t) c * 7919u;
        for (int i = 0; i < 128 * 128; ++i) {
            float v = next_f32(-0.5f, 0.5f) * scales[c];
            g_s_snap[i] = g_s_nosnap[i] = g_s_ref[i] = v;
        }
        fill_guard_f32(g_s_snap, 128 * 128);
        fill_guard_f32(g_s_nosnap, 128 * 128);
        fill_guard_f32(g_a_snap, 128);
        fill_guard_f32(g_a_nosnap, 128);
        for (int i = 0; i < GUARD_F16; ++i) {
            g_snap_f16[128 * 128 + i] = SENTINEL_U16;
        }

        for (int i = 0; i < 128; ++i) {
            g_q[i] = next_f32(-0.15f, 0.15f);
            g_k[i] = next_f32(-0.15f, 0.15f);
            g_v[i] = next_f32(-0.5f, 0.5f);
        }
        HVX_Vector ql[4], kl[4], vl[4];
        for (int i = 0; i < 4; ++i) {
            ql[i] = ((const HVX_Vector *) g_q)[i];
            kl[i] = ((const HVX_Vector *) g_k)[i];
            vl[i] = ((const HVX_Vector *) g_v)[i];
        }

        const float gate = gates[c];
        const float beta = 0.7f;
        const float out_scale = 1.0f / sqrtf(128.0f);
        fn(g_s_snap, g_a_snap, ql, kl, vl,
           hvx_vec_splat_f32(gate), hvx_vec_splat_f32(beta), hvx_vec_splat_f32(out_scale),
           (uint8_t *) g_snap_f16);
        fn(g_s_nosnap, g_a_nosnap, ql, kl, vl,
           hvx_vec_splat_f32(gate), hvx_vec_splat_f32(beta), hvx_vec_splat_f32(out_scale),
           NULL);

        // Scalar IEEE-754 FP32 reference using exact gate value
        for (int j = 0; j < 128; ++j) {
            float * row = g_s_ref + (size_t) j * 128;
            float sk = 0.0f;
            for (int i = 0; i < 128; ++i) {
                row[i] *= gate;
                sk += row[i] * g_k[i];
            }
            float d = (g_v[j] - sk) * beta;
            float sq = 0.0f;
            for (int i = 0; i < 128; ++i) {
                row[i] += g_k[i] * d;
                sq += row[i] * g_q[i];
            }
            g_a_ref[j] = sq * out_scale;
        }

        int bit_diff = 0, nonfin = 0;
        float max_s_err = 0.0f, max_a_err = 0.0f;
        for (int i = 0; i < 128 * 128; ++i) {
            uint32_t a, b;
            memcpy(&a, &g_s_snap[i], 4);
            memcpy(&b, &g_s_nosnap[i], 4);
            if (a != b) bit_diff++;
            if (is_nonfinite_f32(g_s_snap[i]) || is_nonfinite_f32(g_s_nosnap[i])) {
                nonfin++;
            } else {
                float e = fabsf(g_s_snap[i] - g_s_ref[i]);
                if (e > max_s_err) max_s_err = e;
            }
        }
        for (int i = 0; i < 128; ++i) {
            if (is_nonfinite_f32(g_a_snap[i]) || is_nonfinite_f32(g_a_nosnap[i])) {
                nonfin++;
            } else {
                float e = fabsf(g_a_snap[i] - g_a_ref[i]);
                if (e > max_a_err) max_a_err = e;
            }
        }
        int bad_f16 = 0;
        for (int i = 0; i < GUARD_F16; ++i) {
            if (g_snap_f16[128 * 128 + i] != SENTINEL_U16) bad_f16++;
        }
        check_guard_f32(names[c], g_s_snap, 128 * 128);
        check_guard_f32(names[c], g_s_nosnap, 128 * 128);
        check_guard_f32(names[c], g_a_snap, 128);
        check_guard_f32(names[c], g_a_nosnap, 128);
        CHECK(bad_f16 == 0, "%s: %d f16 guard sentinel(s) corrupted", names[c], bad_f16);
        CHECK(nonfin == 0, "%s: %d NaN/Inf output(s)", names[c], nonfin);
        CHECK(bit_diff == 0, "%s: 0-ULP snap==nosnap diff=%d", names[c], bit_diff);
        const float tol = fmaxf(1e-4f, scales[c] * 1e-4f);
        CHECK(max_s_err <= tol, "%s: max_s_err=%.3e > %.3e", names[c], (double) max_s_err, (double) tol);
        CHECK(max_a_err <= tol, "%s: max_a_err=%.3e > %.3e", names[c], (double) max_a_err, (double) tol);
        printf("  PASS %-14s bit_diff=%d max_s=%.2e max_a=%.2e\n", names[c], bit_diff, (double) max_s_err, (double) max_a_err);
    }

    // Timing for BOTH nosnap and snap
    HVX_Vector ql[4], kl[4], vl[4];
    for (int i = 0; i < 4; ++i) {
        ql[i] = ((const HVX_Vector *) g_q)[i];
        kl[i] = ((const HVX_Vector *) g_k)[i];
        vl[i] = ((const HVX_Vector *) g_v)[i];
    }
    HVX_Vector vg = hvx_vec_splat_f32(0.95f), vb = hvx_vec_splat_f32(0.25f), vs = hvx_vec_splat_f32(0.088388f);
    fn(g_s_nosnap, g_a_nosnap, ql, kl, vl, vg, vb, vs, NULL);
    uint64_t t0 = hexagon_sim_read_pcycles();
    for (int it = 0; it < 4; ++it) fn(g_s_nosnap, g_a_nosnap, ql, kl, vl, vg, vb, vs, NULL);
    uint64_t t1 = hexagon_sim_read_pcycles();
    fn(g_s_snap, g_a_snap, ql, kl, vl, vg, vb, vs, (uint8_t *) g_snap_f16);
    uint64_t t2 = hexagon_sim_read_pcycles();
    for (int it = 0; it < 4; ++it) fn(g_s_snap, g_a_snap, ql, kl, vl, vg, vb, vs, (uint8_t *) g_snap_f16);
    uint64_t t3 = hexagon_sim_read_pcycles();
    printf("BENCH gdn_128_nosnap: %llu pcycles | gdn_128_snap: %llu pcycles\n",
           (unsigned long long) ((t1 - t0) / 4), (unsigned long long) ((t3 - t2) / 4));
}

static void test_generic_scalar_and_kda(void) {
    static volatile uint32_t scalar_dims[3] = { 64u, 96u, 100u };
    static volatile uint32_t kda_dims[3]    = { 64u, 100u, 128u };
    fn_gen_t fn_sc  = g_fn_scalar;
    fn_gen_t fn_kda = g_fn_kda;

    for (int idx = 0; idx < 3; ++idx) {
        const uint32_t S_v = scalar_dims[idx];
        g_rng = 0x2468ACE0u + S_v * 31u;
        for (uint32_t i = 0; i < S_v * S_v; ++i) {
            float v = next_f32(-0.5f, 0.5f);
            g_s_nosnap[i] = g_s_ref[i] = v;
        }
        fill_guard_f32(g_s_nosnap, (size_t) S_v * S_v);
        fill_guard_f32(g_a_nosnap, S_v);
        for (uint32_t i = 0; i < S_v; ++i) {
            g_q[i] = next_f32(-0.15f, 0.15f);
            g_k[i] = next_f32(-0.15f, 0.15f);
            g_v[i] = next_f32(-0.5f, 0.5f);
        }
        g_g[0] = -0.35f;
        const float beta = 0.65f, scale = 1.0f / sqrtf((float) S_v);
        fn_sc(g_s_nosnap, g_a_nosnap, g_q, g_k, g_v, g_g, beta, scale, S_v);
        gdn_step_scalar_ref32(g_s_ref, g_a_ref, g_q, g_k, g_v, g_g[0], beta, scale, S_v);

        int nonfin = 0;
        float max_s = 0.0f, max_a = 0.0f;
        for (uint32_t i = 0; i < S_v * S_v; ++i) {
            if (is_nonfinite_f32(g_s_nosnap[i])) nonfin++;
            else { float e = fabsf(g_s_nosnap[i] - g_s_ref[i]); if (e > max_s) max_s = e; }
        }
        for (uint32_t i = 0; i < S_v; ++i) {
            if (is_nonfinite_f32(g_a_nosnap[i])) nonfin++;
            else { float e = fabsf(g_a_nosnap[i] - g_a_ref[i]); if (e > max_a) max_a = e; }
        }
        check_guard_f32("scalar_s", g_s_nosnap, (size_t) S_v * S_v);
        check_guard_f32("scalar_a", g_a_nosnap, S_v);
        CHECK(nonfin == 0, "scalar S_v=%u: %d NaN/Inf", (unsigned) S_v, nonfin);
        CHECK(max_s <= 1e-4f, "scalar S_v=%u: max_s=%.3e", (unsigned) S_v, (double) max_s);
        CHECK(max_a <= 1e-4f, "scalar S_v=%u: max_a=%.3e", (unsigned) S_v, (double) max_a);

        uint64_t t0 = hexagon_sim_read_pcycles();
        for (int it = 0; it < 4; ++it) fn_sc(g_s_nosnap, g_a_nosnap, g_q, g_k, g_v, g_g, beta, scale, S_v);
        uint64_t t1 = hexagon_sim_read_pcycles();
        printf("  PASS scalar_Sv%-3u max_s=%.2e max_a=%.2e pcycles=%llu\n",
               (unsigned) S_v, (double) max_s, (double) max_a, (unsigned long long) ((t1 - t0) / 4));
    }

    for (int idx = 0; idx < 3; ++idx) {
        const uint32_t S_v = kda_dims[idx];
        g_rng = 0x55AA33CCu + S_v * 53u;
        for (uint32_t i = 0; i < S_v * S_v; ++i) {
            float v = next_f32(-0.5f, 0.5f);
            g_s_nosnap[i] = g_s_ref[i] = v;
        }
        fill_guard_f32(g_s_nosnap, (size_t) S_v * S_v);
        fill_guard_f32(g_a_nosnap, S_v);
        for (uint32_t i = 0; i < S_v; ++i) {
            g_q[i] = next_f32(-0.15f, 0.15f);
            g_k[i] = next_f32(-0.15f, 0.15f);
            g_v[i] = next_f32(-0.5f, 0.5f);
            g_g[i] = next_f32(-2.0f, -0.05f);
        }
        const float beta = 0.65f, scale = 1.0f / sqrtf((float) S_v);
        fn_kda(g_s_nosnap, g_a_nosnap, g_q, g_k, g_v, g_g, beta, scale, S_v);
        gdn_step_kda_ref32(g_s_ref, g_a_ref, g_q, g_k, g_v, g_g, beta, scale, S_v);

        int nonfin = 0;
        float max_s = 0.0f, max_a = 0.0f;
        for (uint32_t i = 0; i < S_v * S_v; ++i) {
            if (is_nonfinite_f32(g_s_nosnap[i])) nonfin++;
            else { float e = fabsf(g_s_nosnap[i] - g_s_ref[i]); if (e > max_s) max_s = e; }
        }
        for (uint32_t i = 0; i < S_v; ++i) {
            if (is_nonfinite_f32(g_a_nosnap[i])) nonfin++;
            else { float e = fabsf(g_a_nosnap[i] - g_a_ref[i]); if (e > max_a) max_a = e; }
        }
        check_guard_f32("kda_s", g_s_nosnap, (size_t) S_v * S_v);
        check_guard_f32("kda_a", g_a_nosnap, S_v);
        CHECK(nonfin == 0, "kda S_v=%u: %d NaN/Inf", (unsigned) S_v, nonfin);
        CHECK(max_s <= 1e-4f, "kda S_v=%u: max_s=%.3e", (unsigned) S_v, (double) max_s);
        CHECK(max_a <= 1e-4f, "kda S_v=%u: max_a=%.3e", (unsigned) S_v, (double) max_a);

        uint64_t t0 = hexagon_sim_read_pcycles();
        for (int it = 0; it < 4; ++it) fn_kda(g_s_nosnap, g_a_nosnap, g_q, g_k, g_v, g_g, beta, scale, S_v);
        uint64_t t1 = hexagon_sim_read_pcycles();
        printf("  PASS kda_Sv%-6u max_s=%.2e max_a=%.2e pcycles=%llu\n",
               (unsigned) S_v, (double) max_s, (double) max_a, (unsigned long long) ((t1 - t0) / 4));
    }
}

int main(void) {
    test_128_rows_accuracy_and_timing();
    test_generic_scalar_and_kda();
    if (g_failures > 0) {
        fprintf(stderr, "FAIL: %d failure(s)\n", g_failures);
        return 1;
    }
    printf("PASS: all GDN decode HVX tests passed\n");
    return 0;
}
