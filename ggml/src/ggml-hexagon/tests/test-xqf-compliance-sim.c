// Hexagon HVX XQF32 compliance regression test (v73, v79, v81).
//
// Verifies that production HVX kernels preserve XQF32 register metadata under LTO:
//   1. hvx_vec_f16_to_f32_shuff (HMX FP16->FP32 conversion tail)
//   2. hvx_ssm_conv_direct_snap_conv4 (odd n_vecs tail loop with dead-channel BF16 weights)
//   3. hvx_ssm_conv_decode_4 (single-token d_conv=4 decode with vdeal)
//   4. hvx_fwht_row_f32 (Walsh-Hadamard transform with vshuff)
//
// On HVX v79+, untyped instructions (vassign, vcombine, vmux, vdeal, vshuff, vmem reload)
// on live Vqf32 registers strip out-of-band XQF32 metadata, corrupting:
//   - 0.0f                 -> +2^-22 (0x34800000)
//   - -0.0f                -> -2^-22 (0xb4800000)
//   - 28.453125f           -> +1 ULP (0x41e3a001)
//   - 2^-22 * 1.175494e-37 -> +3.2451858e+33 (0x77200001, exponent-extension flip)

#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "hvx-base.h"
#include "hvx-norm.h"
#include "xqf_kernels_extracted.h"

static inline uint32_t f2u(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

static inline float u2f(uint32_t u) {
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

__attribute__((noinline))
static void run_f16_to_f32_tail(const uint16_t * restrict src, float * restrict dst, uint32_t n_tiles) {
    const HVX_Vector * restrict sv = (const HVX_Vector *) src;
    HVX_Vector * restrict dv       = (HVX_Vector *) dst;
    uint32_t t = 0;
    for (; t + 4u <= n_tiles; t += 4u) {
        HVX_VectorPair p0 = hvx_vec_f16_to_f32_shuff(sv[t + 0u]);
        HVX_VectorPair p1 = hvx_vec_f16_to_f32_shuff(sv[t + 1u]);
        HVX_VectorPair p2 = hvx_vec_f16_to_f32_shuff(sv[t + 2u]);
        HVX_VectorPair p3 = hvx_vec_f16_to_f32_shuff(sv[t + 3u]);
        dv[2u * (t + 0u) + 0u] = Q6_V_lo_W(p0);
        dv[2u * (t + 0u) + 1u] = Q6_V_hi_W(p0);
        dv[2u * (t + 1u) + 0u] = Q6_V_lo_W(p1);
        dv[2u * (t + 1u) + 1u] = Q6_V_hi_W(p1);
        dv[2u * (t + 2u) + 0u] = Q6_V_lo_W(p2);
        dv[2u * (t + 2u) + 1u] = Q6_V_hi_W(p2);
        dv[2u * (t + 3u) + 0u] = Q6_V_lo_W(p3);
        dv[2u * (t + 3u) + 1u] = Q6_V_hi_W(p3);
    }
    for (; t < n_tiles; ++t) {
        HVX_VectorPair p = hvx_vec_f16_to_f32_shuff(sv[t]);
        dv[2u * t + 0u] = Q6_V_lo_W(p);
        dv[2u * t + 1u] = Q6_V_hi_W(p);
    }
}

static int test_f16_to_f32(void) {
    enum { N_TILES = 5 }; // n_tiles % 4 == 1 exercises tail loop
    static uint16_t src[N_TILES * 64] __attribute__((aligned(128)));
    static float    dst[N_TILES * 64] __attribute__((aligned(128)));

    // 0.0, -0.0, 28.453125 (0x4f1d -> 0x41e3a000), -1.5 (0xbe00 -> 0xbfc00000)
    const uint16_t pat[4] = { 0x0000u, 0x8000u, 0x4f1du, 0xbe00u };
    const uint32_t exp[4] = { 0x00000000u, 0x80000000u, 0x41e3a000u, 0xbfc00000u };

    for (uint32_t i = 0; i < N_TILES * 64; ++i) {
        src[i] = pat[i & 3u];
    }
    run_f16_to_f32_tail(src, dst, N_TILES);

    for (uint32_t t = 0; t < N_TILES; ++t) {
        // hvx_vec_f16_to_f32_shuff produces even lanes in lo (32 floats), odd lanes in hi (32 floats)
        for (uint32_t i = 0; i < 32; ++i) {
            const uint32_t got_even = f2u(dst[t * 64u + i]);
            const uint32_t got_odd  = f2u(dst[t * 64u + 32u + i]);
            const uint32_t exp_even = exp[(2u * i) & 3u];
            const uint32_t exp_odd  = exp[(2u * i + 1u) & 3u];
#if __HVX_ARCH__ >= 79
            const uint32_t max_ulp_even = 0u;
            const uint32_t max_ulp_odd  = 0u;
#else
            // Pre-XQF v73/v75 QF32->SF conversion has 1-ULP rounding on non-zero values; zeros must stay exact.
            const uint32_t max_ulp_even = ((exp_even & 0x7fffffffu) == 0u) ? 0u : 1u;
            const uint32_t max_ulp_odd  = ((exp_odd  & 0x7fffffffu) == 0u) ? 0u : 1u;
#endif
            const uint32_t diff_even = (got_even >= exp_even) ? (got_even - exp_even) : (exp_even - got_even);
            const uint32_t diff_odd  = (got_odd  >= exp_odd)  ? (got_odd  - exp_odd)  : (exp_odd  - got_odd);
            if (diff_even > max_ulp_even || diff_odd > max_ulp_odd) {
                fprintf(stderr, "FAIL f16_to_f32 tile=%u i=%u: even=%08lx(exp %08lx) odd=%08lx(exp %08lx)\n",
                        (unsigned) t, (unsigned) i, (unsigned long) got_even, (unsigned long) exp_even,
                        (unsigned long) got_odd, (unsigned long) exp_odd);
                return 1;
            }
        }
    }
    return 0;
}

static int test_ssm_conv_direct_snap_conv4(void) {
    // 43 vectors (1376 channels, odd) + n_t=8 matches the exact production tail-loop shape.
    enum { N_VECS = 43, CN = N_VECS * 32, N_T = 8, N_ROWS = N_T + 3 };
    static float seq_T[N_ROWS * CN] __attribute__((aligned(128)));
    static float w_T[4 * CN]        __attribute__((aligned(128)));
    static float dst[N_T * CN]      __attribute__((aligned(128)));

    // Fill normal channels with benign values and tail vector (v=42) with the exact
    // underflow-triggering pattern: x = 2^-22 (0x34800000), w = +/-1.1754944e-37 (+/-0x02200000).
    for (uint32_t r = 0; r < N_ROWS; ++r) {
        for (uint32_t c = 0; c < CN; ++c) {
            if (c >= 42 * 32) {
                seq_T[r * CN + c] = (c & 1u) ? 0.0f : u2f(0x34800000u);
            } else {
                seq_T[r * CN + c] = (float) ((int) ((r * 7u + c) % 11u) - 5) * 0.25f;
            }
        }
    }
    const uint32_t w_dead[4] = { 0x02200000u, 0x82200000u, 0x02200000u, 0x82200000u };
    for (uint32_t k = 0; k < 4; ++k) {
        for (uint32_t c = 0; c < CN; ++c) {
            if (c >= 42 * 32) {
                w_T[k * CN + c] = u2f(w_dead[k]);
            } else {
                w_T[k * CN + c] = 0.5f - 0.125f * (float) k;
            }
        }
    }

    volatile uint32_t n_t_vol = N_T;
    volatile uint32_t cn_vol  = CN;
    hvx_ssm_conv_direct_snap_conv4(
        (const uint8_t *) seq_T, (size_t) cn_vol * sizeof(float),
        w_T, cn_vol,
        (uint8_t *) dst, n_t_vol);

    for (uint32_t t = 0; t < N_T; ++t) {
        for (uint32_t c = 0; c < CN; ++c) {
            float ref = 0.0f;
            for (uint32_t k = 0; k < 4; ++k) {
                ref += seq_T[(t + k) * CN + c] * w_T[k * CN + c];
            }
            const float got = dst[t * CN + c];
            if (!isfinite(got) || fabsf(got - ref) > 1e-5f) {
                fprintf(stderr, "FAIL direct_snap_conv4 t=%u c=%u: got=%g (%08lx) ref=%g (%08lx)\n",
                        (unsigned) t, (unsigned) c, (double) got, (unsigned long) f2u(got),
                        (double) ref, (unsigned long) f2u(ref));
                return 1;
            }
        }
    }
    return 0;
}

static int test_ssm_conv_decode_4(void) {
    enum { N_CH = 64 };
    static float x[N_CH * 4] __attribute__((aligned(128)));
    static float w[N_CH * 4] __attribute__((aligned(128)));
    static float out[N_CH]   __attribute__((aligned(128)));

    const uint32_t w_dead[4] = { 0x02200000u, 0x82200000u, 0x02200000u, 0x82200000u };
    for (uint32_t c = 0; c < N_CH; ++c) {
        if (c < 16) {
            // Exact zeros: vdeal on live qf32 corrupts 0.0 -> 4 * 2^-22
            for (uint32_t k = 0; k < 4; ++k) {
                x[c * 4 + k] = 0.0f;
                w[c * 4 + k] = 1.0f;
            }
        } else if (c < 32) {
            // Dead-channel underflow: vdeal on live qf32 flips exponent -> 3.245e+33
            for (uint32_t k = 0; k < 4; ++k) {
                x[c * 4 + k] = u2f(0x34800000u);
                w[c * 4 + k] = u2f(w_dead[k]);
            }
        } else {
            for (uint32_t k = 0; k < 4; ++k) {
                x[c * 4 + k] = (float) ((int) ((c + k) % 9u) - 4) * 0.5f;
                w[c * 4 + k] = 0.25f * (float) (k + 1u);
            }
        }
    }

    hvx_ssm_conv_decode_4(x, w, out, N_CH);

    for (uint32_t c = 0; c < N_CH; ++c) {
        float ref = 0.0f;
        for (uint32_t k = 0; k < 4; ++k) {
            ref += x[c * 4 + k] * w[c * 4 + k];
        }
        const float got = out[c];
        const int zero_bad = (c < 16) && (
#if __HVX_ARCH__ >= 79
            f2u(got) != 0x00000000u
#else
            fabsf(got) > 1e-30f
#endif
        );
        if (!isfinite(got) || fabsf(got - ref) > 1e-6f || zero_bad) {
            fprintf(stderr, "FAIL ssm_conv_decode_4 c=%u: got=%g (%08lx) ref=%g (%08lx)\n",
                    (unsigned) c, (double) got, (unsigned long) f2u(got),
                    (double) ref, (unsigned long) f2u(ref));
            return 1;
        }
    }
    return 0;
}

static int test_fwht_f32(void) {
    enum { N = 64 };
    static float src[N] __attribute__((aligned(128)));
    static float dst[N] __attribute__((aligned(128)));
    static float ref[N];

    const float scale = 1.0f / sqrtf((float) N);
    const HVX_Vector v_scale = hvx_vec_splat_f32(scale);

    // Case A: all zeros -> must produce exact 0.0f (0x00000000), not 2^-22 artifacts
    memset(src, 0, sizeof(src));
    hvx_fwht_row_f32((const uint8_t *) src, (uint8_t *) dst, N, v_scale);
    for (uint32_t i = 0; i < N; ++i) {
#if __HVX_ARCH__ >= 79
        if (f2u(dst[i]) != 0x00000000u) {
#else
        if (!isfinite(dst[i]) || fabsf(dst[i]) > 1e-30f) {
#endif
            fprintf(stderr, "FAIL fwht_f32 zeros i=%u: got=%g (%08lx) exp=00000000\n",
                    (unsigned) i, (double) dst[i], (unsigned long) f2u(dst[i]));
            return 1;
        }
    }

    // Case B: mixed values + exact cancellations + underflow-scale lanes
    for (uint32_t i = 0; i < N; ++i) {
        if (i < 16) {
            src[i] = (i & 1u) ? -1.0f : 1.0f;
        } else if (i < 32) {
            src[i] = 0.0f;
        } else {
            src[i] = (float) ((int) (i % 7u) - 3) * 0.5f;
        }
        ref[i] = src[i] * scale;
    }
    for (uint32_t len = 1; len < N; len <<= 1) {
        for (uint32_t i = 0; i < N; i += 2u * len) {
            for (uint32_t j = 0; j < len; ++j) {
                float u = ref[i + j];
                float v = ref[i + len + j];
                ref[i + j]       = u + v;
                ref[i + len + j] = u - v;
            }
        }
    }

    hvx_fwht_row_f32((const uint8_t *) src, (uint8_t *) dst, N, v_scale);
    for (uint32_t i = 0; i < N; ++i) {
        if (!isfinite(dst[i]) || fabsf(dst[i] - ref[i]) > 1e-5f) {
            fprintf(stderr, "FAIL fwht_f32 mixed i=%u: got=%g (%08lx) ref=%g (%08lx)\n",
                    (unsigned) i, (double) dst[i], (unsigned long) f2u(dst[i]),
                    (double) ref[i], (unsigned long) f2u(ref[i]));
            return 1;
        }
    }
    return 0;
}

__attribute__((noinline))
static void run_rms_norm_f32(const float * restrict src, float * restrict dst, int n, float eps) {
    hvx_fast_rms_norm_f32((const uint8_t *) src, (uint8_t *) dst, n, eps, 0.0f);
}

static int test_rms_norm_f32(void) {
    enum { N = 167 }; // 5 full vectors + 7 tail elements: exercises unroll(4) + remainder + tail
    static float src[192] __attribute__((aligned(128)));
    static float dst[192] __attribute__((aligned(128)));

    // Case A: all zeros -> must stay finite 0.0f (without LTO XQF link flags, rms_norm_f32
    // emits raw vassign on live sum_v.qf32, corrupting 0.0 -> 0x34800000).
    memset(src, 0, sizeof(src));
    volatile int n_vol = N;
    volatile float eps_vol = 1e-6f;
    run_rms_norm_f32(src, dst, n_vol, eps_vol);
    for (int i = 0; i < N; ++i) {
        if (!isfinite(dst[i]) || fabsf(dst[i]) > 1e-30f) {
            fprintf(stderr, "FAIL rms_norm_f32 zeros i=%d: got=%g (%08lx)\n",
                    i, (double) dst[i], (unsigned long) f2u(dst[i]));
            return 1;
        }
    }

    // Case B: exact constant 2.0f -> RMS = sqrt(4 + 1e-6) ~= 2.0f -> output ~= 1.0f
    for (int i = 0; i < N; ++i) {
        src[i] = 2.0f;
    }
    run_rms_norm_f32(src, dst, n_vol, eps_vol);
    for (int i = 0; i < N; ++i) {
        if (!isfinite(dst[i]) || fabsf(dst[i] - 1.0f) > 1e-3f) {
            fprintf(stderr, "FAIL rms_norm_f32 const i=%d: got=%g (%08lx) exp=1.0\n",
                    i, (double) dst[i], (unsigned long) f2u(dst[i]));
            return 1;
        }
    }
    return 0;
}

int main(void) {
    if (test_f16_to_f32() != 0) return 1;
    if (test_ssm_conv_direct_snap_conv4() != 0) return 1;
    if (test_ssm_conv_decode_4() != 0) return 1;
    if (test_fwht_f32() != 0) return 1;
    if (test_rms_norm_f32() != 0) return 1;
    printf("PASS: all XQF32 compliance tests passed (HVX v%d)\n", __HVX_ARCH__);
    return 0;
}
