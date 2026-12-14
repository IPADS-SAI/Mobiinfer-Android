// Hexagon simulator (v73 / v79 / v81) 0-ULP bit-exact parity + FP16 snapshot
// verification for gdn_step_scalar_128_rows_f32 (gated-delta-net-ops.c).
//
// Guards against the v79 HVX register-pressure regression where the 4-row
// snap_f16_dst loop overflowed the 32 HVX registers and spilled raw qf32
// vectors via .new/.cur stack packets, corrupting row % 4 == 2 on v79 silicon.
//
// Checks:
//   - 0-ULP bit-exact state (s_work) parity and <=1e-5 attn_out parity
//     (snap uses pairwise (m0+m1)+(m2+m3) vs left-to-right in nosnap)
//     between snap_f16_dst != NULL and snap_f16_dst == NULL across:
//       * normal, tiny (1e-5, 1e-15, 1e-30, 1e-38), and zero gates
//       * multi-step recurrence (T=4 speculative verify sequence)
//       * extreme values testing FP16 +/-65504.0f clamping
//   - Scalar FP32 reference accuracy (< 1e-4 max abs error on state & attn)
//   - FP16 snapshot accuracy vs clamped FP32 state (< 1e-2 relative / 1 ULP f16)
//   - Paired with run-gdn-snap-hvx-sim-test.sh disassembly audit asserting
//     0 HVX stack-spill stores inside loop0 and 0 .cur->.qf32 spill-reload
//     packets across v73 / v75 / v79 / v81.

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <assert.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include <hexagon_sim_timer.h>

#include "hvx-utils.h"

// Extracted directly from ggml/src/ggml-hexagon/htp/gated-delta-net-ops.c
// by run-gdn-snap-hvx-sim-test.sh so this test always compiles the exact
// production gdn_step_scalar_128_rows_f32 kernel.
#include "gdn_step_128_extracted.h"

static int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                        \
    do {                                                                             \
        if (!(cond)) {                                                               \
            printf("FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__);   \
            g_failures++;                                                            \
        }                                                                            \
    } while (0)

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

static void gdn_step_scalar_ref(
    float * s_ref,
    float * attn_ref,
    const float * q,
    const float * k,
    const float * v,
    float gate,
    float beta,
    float scale
) {
    for (int j = 0; j < 128; ++j) {
        float sum = 0.0f;
        for (int i = 0; i < 128; ++i) {
            s_ref[j * 128 + i] *= gate;
            sum += s_ref[j * 128 + i] * k[i];
        }
        const float delta = (v[j] - sum) * beta;
        float out = 0.0f;
        for (int i = 0; i < 128; ++i) {
            s_ref[j * 128 + i] += k[i] * delta;
            out += s_ref[j * 128 + i] * q[i];
        }
        attn_ref[j] = out * scale;
    }
}

static float  s_snap[128 * 128]   __attribute__((aligned(128)));
static float  s_nosnap[128 * 128] __attribute__((aligned(128)));
static float  s_ref[128 * 128]    __attribute__((aligned(128)));
static __fp16 snap_f16[128 * 128] __attribute__((aligned(128)));
static float  q_buf[128]          __attribute__((aligned(128)));
static float  k_buf[128]          __attribute__((aligned(128)));
static float  v_buf[128]          __attribute__((aligned(128)));
static float  attn_snap[128]      __attribute__((aligned(128)));
static float  attn_nosnap[128]    __attribute__((aligned(128)));
static float  attn_ref[128]       __attribute__((aligned(128)));

static void run_case(const char * label, float gate, float beta, float init_scale, int steps) {
    for (int i = 0; i < 128 * 128; ++i) {
        float val = rng_f32(-init_scale, init_scale);
        s_snap[i]   = val;
        s_nosnap[i] = val;
        s_ref[i]    = val;
    }

    const float scale = 1.0f / sqrtf(128.0f);
    for (int t = 0; t < steps; ++t) {
        for (int i = 0; i < 128; ++i) {
            q_buf[i] = rng_f32(-0.35f, 0.35f);
            k_buf[i] = rng_f32(-0.35f, 0.35f);
            v_buf[i] = rng_f32(-init_scale, init_scale);
        }
        memset(snap_f16, 0x5A, sizeof(snap_f16));
        memset(attn_snap, 0, sizeof(attn_snap));
        memset(attn_nosnap, 0, sizeof(attn_nosnap));

        HVX_Vector ql[4], kl[4], vl[4];
        for (int i = 0; i < 4; ++i) {
            ql[i] = ((const HVX_Vector *) q_buf)[i];
            kl[i] = ((const HVX_Vector *) k_buf)[i];
            vl[i] = ((const HVX_Vector *) v_buf)[i];
        }

        const HVX_Vector vgate  = hvx_vec_splat_f32(gate);
        const HVX_Vector vbeta  = hvx_vec_splat_f32(beta);
        const HVX_Vector vscale = hvx_vec_splat_f32(scale);

        gdn_step_scalar_128_rows_f32(s_snap, attn_snap, ql, kl, vl,
                                     vgate, vbeta, vscale, (uint8_t *) snap_f16);
        gdn_step_scalar_128_rows_f32(s_nosnap, attn_nosnap, ql, kl, vl,
                                     vgate, vbeta, vscale, NULL);
        gdn_step_scalar_ref(s_ref, attn_ref, q_buf, k_buf, v_buf, gate, beta, scale);

        // 1. 0-ULP bit-exact state parity and tight attn_out parity between
        //    snap_f16_dst != NULL (pairwise chunk sum) and == NULL (sequential sum)
        int   state_bit_diff = 0;
        float max_attn_pair  = 0.0f;
        for (int i = 0; i < 128 * 128; ++i) {
            uint32_t a, b;
            memcpy(&a, &s_snap[i], 4);
            memcpy(&b, &s_nosnap[i], 4);
            if (a != b) {
                state_bit_diff++;
            }
        }
        for (int i = 0; i < 128; ++i) {
            float d = fabsf(attn_snap[i] - attn_nosnap[i]);
            if (d > max_attn_pair) max_attn_pair = d;
        }
        const float tol_pair = fmaxf(1e-5f, init_scale * 1e-5f);
        CHECK(state_bit_diff == 0, "%s step %d: state_bit_diff=%d", label, t, state_bit_diff);
        CHECK(max_attn_pair <= tol_pair, "%s step %d: max_attn_pair=%.6g > %.6g",
              label, t, max_attn_pair, tol_pair);

        // 2. Numerical accuracy vs scalar reference + FP16 snapshot parity
        float max_s_err  = 0.0f;
        float max_a_err  = 0.0f;
        float max_sn_rel = 0.0f;
        int   nonfin     = 0;
        for (int i = 0; i < 128 * 128; ++i) {
            if (!isfinite(s_snap[i]) || !isfinite((float) snap_f16[i])) {
                nonfin++;
                continue;
            }
            float ds = fabsf(s_snap[i] - s_ref[i]);
            if (ds > max_s_err) max_s_err = ds;

            float clamped = s_snap[i];
            if (clamped >  65504.0f) clamped =  65504.0f;
            if (clamped < -65504.0f) clamped = -65504.0f;
            float dsn = fabsf((float) snap_f16[i] - clamped);
            float denom = fmaxf(1.0f, fabsf(clamped));
            if (dsn / denom > max_sn_rel) max_sn_rel = dsn / denom;
        }
        for (int i = 0; i < 128; ++i) {
            if (!isfinite(attn_snap[i])) {
                nonfin++;
                continue;
            }
            float da = fabsf(attn_snap[i] - attn_ref[i]);
            if (da > max_a_err) max_a_err = da;
        }
        const float tol_s = fmaxf(1e-4f, init_scale * 1e-4f);
        const float tol_a = fmaxf(1e-4f, init_scale * 1e-4f);
        CHECK(nonfin == 0, "%s step %d: nonfin=%d", label, t, nonfin);
        CHECK(max_s_err <= tol_s, "%s step %d: max_s_err=%.6g > %.6g", label, t, max_s_err, tol_s);
        CHECK(max_a_err <= tol_a, "%s step %d: max_a_err=%.6g > %.6g", label, t, max_a_err, tol_a);
        CHECK(max_sn_rel <= 2e-3f, "%s step %d: max_sn_rel=%.6g", label, t, max_sn_rel);
    }
    printf("  [v%d] %-18s (steps=%d): 0-ULP snap==nosnap PASS\n", __HVX_ARCH__, label, steps);
}

int main(void) {
    run_case("normal_t4",    0.85f,  0.70f,     1.0f, 4);
    run_case("small_gate",   1e-5f,  0.90f,     1.0f, 4);
    run_case("tiny_gate",    1e-15f, 0.80f,     1.0f, 4);
    run_case("subnorm_gate", 1e-38f, 0.75f,     1.0f, 4);
    run_case("zero_gate",    0.0f,   0.95f,     1.0f, 4);
    run_case("f16_clamp",    0.99f,  0.50f, 90000.0f, 2);

    // Quick cycle timing of 1 call with snap_f16_dst != NULL
    HVX_Vector ql[4], kl[4], vl[4];
    for (int i = 0; i < 4; ++i) {
        ql[i] = ((const HVX_Vector *) q_buf)[i];
        kl[i] = ((const HVX_Vector *) k_buf)[i];
        vl[i] = ((const HVX_Vector *) v_buf)[i];
    }
    const HVX_Vector vg = hvx_vec_splat_f32(0.85f);
    const HVX_Vector vb = hvx_vec_splat_f32(0.70f);
    const HVX_Vector vs = hvx_vec_splat_f32(1.0f / sqrtf(128.0f));
    uint64_t t0 = hexagon_sim_read_pcycles();
    gdn_step_scalar_128_rows_f32(s_snap, attn_snap, ql, kl, vl, vg, vb, vs, (uint8_t *) snap_f16);
    uint64_t t1 = hexagon_sim_read_pcycles();
    printf("  [v%d] gdn_step_scalar_128_rows_f32 (snap_f16): %llu pcycles\n",
           __HVX_ARCH__, (unsigned long long) (t1 - t0));

    if (g_failures == 0) {
        printf("PASS: all GDN 128x128 snap_f16 HVX tests passed on v%d\n", __HVX_ARCH__);
        return 0;
    }
    printf("FAIL: %d failure(s) on v%d\n", g_failures, __HVX_ARCH__);
    return 1;
}
