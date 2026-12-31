// Portable host simulation of the H3-A10 exact small-K F16 x F16 CPU dot
// fast-path arithmetic order vs the scalar ggml_vec_dot_f16 leftover loop.
// The NEON codegen (no FMA, four independent double chains) is audited
// separately; this test checks the numerical identity on host IEEE doubles:
//   * per row: sumf (double) += (double)(f16(x[k]) * f16(y[k])), ascending k
//   * final (float) store, one rounding
//   * 4-row interleaved loop + scalar tail produce bit-identical outputs
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t frac = h & 0x3ffu;
    uint32_t out;
    if (exp == 0) {
        if (frac == 0) {
            out = sign;
        } else {
            exp = 127 - 14;
            while ((frac & 0x400u) == 0) { frac <<= 1; exp--; }
            frac &= 0x3ffu;
            out = sign | (exp << 23) | (frac << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7f800000u | (frac << 13);
    } else {
        out = sign | ((exp + 127 - 15) << 23) | (frac << 13);
    }
    float f;
    memcpy(&f, &out, sizeof(f));
    return f;
}
static uint16_t f32_to_f16_bits(float f) {
    uint32_t x; memcpy(&x, &f, sizeof(x));
    uint16_t sign = (uint16_t)((x >> 16) & 0x8000u);
    int exp = (int)((x >> 23) & 0xffu) - 127 + 15;
    uint32_t frac = (x >> 13) & 0x3ffu;
    if (exp <= 0) return sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | frac);
}
static uint32_t bits(float f) { uint32_t u; memcpy(&u, &f, sizeof(u)); return u; }

static uint32_t rng_state = 0x12345678u;
static uint32_t rng32(void) { rng_state = rng_state * 1664525u + 1013904223u; return rng_state; }

static float scalar_ref(const uint16_t *x, const uint16_t *y, int K) {
    double s = 0.0;
    for (int k = 0; k < K; ++k) {
        const float yv = f16_to_f32(y[k]);
        s += (double)(f16_to_f32(x[k]) * yv);
    }
    return (float)s;
}

static void fast_path_sim(const uint16_t *x, const uint16_t *y, int K, int M, float *dst) {
    int ir0 = 0;
    for (; ir0 + 3 < M; ir0 += 4) {
        const uint16_t *x0 = x + (size_t)(ir0 + 0) * K;
        const uint16_t *x1 = x + (size_t)(ir0 + 1) * K;
        const uint16_t *x2 = x + (size_t)(ir0 + 2) * K;
        const uint16_t *x3 = x + (size_t)(ir0 + 3) * K;
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        for (int k = 0; k < K; ++k) {
            const float yv = f16_to_f32(y[k]);
            s0 += (double)(f16_to_f32(x0[k]) * yv);
            s1 += (double)(f16_to_f32(x1[k]) * yv);
            s2 += (double)(f16_to_f32(x2[k]) * yv);
            s3 += (double)(f16_to_f32(x3[k]) * yv);
        }
        dst[ir0 + 0] = (float)s0;
        dst[ir0 + 1] = (float)s1;
        dst[ir0 + 2] = (float)s2;
        dst[ir0 + 3] = (float)s3;
    }
    for (; ir0 < M; ++ir0) {
        dst[ir0] = scalar_ref(x + (size_t)ir0 * K, y, K);
    }
}

int main(void) {
    const int Ks[] = {1, 2, 3, 4, 7, 11, 12, 13, 15, 16, 17, 24, 31};
    const int Ms[] = {1, 2, 3, 4, 5, 17, 64, 257, 1000};
    const uint16_t specials[] = {0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x83ff, 0x0400,
                                 0x8400, 0x3c00, 0xbc00, 0x3c01, 0xbc01, 0x3e00, 0xbe00,
                                 0x7bff, 0xfbff, 0x4000, 0xc000};
    long cases = 0, mismatches = 0;
    for (size_t ki = 0; ki < sizeof(Ks)/sizeof(Ks[0]); ++ki) {
        for (size_t mi = 0; mi < sizeof(Ms)/sizeof(Ms[0]); ++mi) {
            const int K = Ks[ki], M = Ms[mi];
            uint16_t *x = (uint16_t *)malloc((size_t)K * M * sizeof(uint16_t));
            uint16_t *y = (uint16_t *)malloc((size_t)K * sizeof(uint16_t));
            float *fast = (float *)malloc((size_t)M * sizeof(float));
            for (int k = 0; k < K; ++k) {
                uint32_t r = rng32();
                y[k] = (r & 0x3f) ? f32_to_f16_bits(((int)(r & 0x7fff) - 16384) / 8192.0f *
                                                    (float)(1 + ((r >> 16) & 7)))
                                  : specials[(r >> 8) % (sizeof(specials)/sizeof(specials[0]))];
            }
            for (int i = 0; i < K * M; ++i) {
                uint32_t r = rng32();
                x[i] = (r & 0x3f) ? f32_to_f16_bits(((int)(r & 0x7fff) - 16384) / 8192.0f *
                                                    (float)(1 + ((r >> 16) & 7)))
                                  : specials[(r >> 8) % (sizeof(specials)/sizeof(specials[0]))];
            }
            fast_path_sim(x, y, K, M, fast);
            for (int m = 0; m < M; ++m) {
                const float ref = scalar_ref(x + (size_t)m * K, y, K);
                if (bits(ref) != bits(fast[m])) ++mismatches;
            }
            ++cases;
            free(x); free(y); free(fast);
        }
    }
    printf("cases=%ld mismatches=%ld\n", cases, mismatches);
    if (mismatches != 0) { printf("FAIL: test_h3_smallk_order_sim\n"); return 1; }
    printf("PASS: test_h3_smallk_order_sim\n");
    return 0;
}
