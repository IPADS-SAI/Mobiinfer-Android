#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <hexagon_sim_timer.h>

#include "hvx-residual-proj.h"

// Non-inlined production wrapper exported for disassembly audit & indirect-ABI testing.
__attribute__((noinline))
void hvx_residual_proj_row_f32_wrap(
        float *       out,
        const float * y,
        const float * B,
        uint32_t      D,
        uint32_t      r,
        uint32_t      b_row_stride_f32,
        float         alpha) {
    hvx_residual_proj_row_f32(out, y, B, D, r, b_row_stride_f32, alpha);
}

typedef void (*proj_fn_t)(float *, const float *, const float *, uint32_t, uint32_t, uint32_t, float);
static volatile proj_fn_t g_proj_fn = hvx_residual_proj_row_f32_wrap;

static uint32_t g_rng = 0x13579bdfu;
static float rand_f32(void) {
    g_rng = g_rng * 1664525u + 1013904223u;
    return ((float) (int32_t) (g_rng >> 8) / 8388608.0f) - 1.0f;
}

static void ref_residual_proj(
        float *       out,
        const float * y,
        const float * B,
        uint32_t      D,
        uint32_t      r,
        uint32_t      b_row_stride_f32,
        float         alpha) {
    float c[8];
    for (uint32_t j = 0; j < r; ++j) {
        float acc = 0.0f;
        const float * bj = B + (size_t) j * b_row_stride_f32;
        for (uint32_t i = 0; i < D; ++i) {
            acc += bj[i] * y[i];
        }
        c[j] = acc;
    }
    for (uint32_t i = 0; i < D; ++i) {
        float acc = y[i];
        for (uint32_t j = 0; j < r; ++j) {
            acc += (alpha * c[j]) * B[(size_t) j * b_row_stride_f32 + i];
        }
        out[i] = acc;
    }
}

static void orthonormalize_B(float * B, uint32_t D, uint32_t r, uint32_t stride) {
    for (uint32_t j = 0; j < r; ++j) {
        float * bj = B + (size_t) j * stride;
        for (uint32_t i = 0; i < D; ++i) {
            bj[i] = rand_f32();
        }
        for (uint32_t p = 0; p < j; ++p) {
            const float * bp = B + (size_t) p * stride;
            float dot = 0.0f;
            for (uint32_t i = 0; i < D; ++i) {
                dot += bj[i] * bp[i];
            }
            for (uint32_t i = 0; i < D; ++i) {
                bj[i] -= dot * bp[i];
            }
        }
        float n2 = 0.0f;
        for (uint32_t i = 0; i < D; ++i) {
            n2 += bj[i] * bj[i];
        }
        const float inv = 1.0f / sqrtf(n2);
        for (uint32_t i = 0; i < D; ++i) {
            bj[i] *= inv;
        }
    }
}

static float y_buf[4096]   __attribute__((aligned(128)));
static float out_buf[4096] __attribute__((aligned(128)));
static float ref_buf[4096] __attribute__((aligned(128)));
static float B_buf[8 * 4096] __attribute__((aligned(128)));

static int run_case(uint32_t D, uint32_t r, uint32_t stride, float alpha, int inplace) {
    for (uint32_t i = 0; i < D; ++i) {
        y_buf[i] = rand_f32() * 2.0f;
    }
    const float sentinel = -12345.678f;
    for (uint32_t i = D; i < D + 64u; ++i) {
        out_buf[i] = sentinel;
        y_buf[i]   = sentinel;
    }

    ref_residual_proj(ref_buf, y_buf, B_buf, D, r, stride, alpha);

    float * dst = inplace ? y_buf : out_buf;
    if (!inplace) {
        memset(out_buf, 0x5a, D * sizeof(float));
    }

    proj_fn_t fn = g_proj_fn;
    fn(dst, y_buf, B_buf, D, r, stride, alpha);

    float max_diff = 0.0f;
    for (uint32_t i = 0; i < D; ++i) {
        if (isnan(dst[i]) || isinf(dst[i])) {
            printf("FAIL D=%u r=%u alpha=%.2f inplace=%d: NaN/Inf at i=%u\n",
                   (unsigned) D, (unsigned) r, alpha, inplace, (unsigned) i);
            return 1;
        }
        const float d = fabsf(dst[i] - ref_buf[i]);
        if (d > max_diff) max_diff = d;
    }
    for (uint32_t i = D; i < D + 64u; ++i) {
        if (dst[i] != sentinel) {
            printf("FAIL D=%u r=%u inplace=%d: sentinel clobbered at i=%u\n",
                   (unsigned) D, (unsigned) r, inplace, (unsigned) i);
            return 1;
        }
    }
    if (max_diff >= 1e-5f) {
        printf("FAIL D=%u r=%u alpha=%.2f inplace=%d: max_diff=%.3e >= 1e-5\n",
               (unsigned) D, (unsigned) r, alpha, inplace, max_diff);
        return 1;
    }
    return 0;
}

int main(void) {
    const uint32_t dims[]   = { 2048u, 2560u, 260u, 32u, 17u };
    const uint32_t ranks[]  = { 1u, 2u, 3u, 4u, 8u };
    const float    alphas[] = { -1.5f, 0.0f, 0.75f };

    int n_cases = 0;
    for (size_t di = 0; di < sizeof(dims) / sizeof(dims[0]); ++di) {
        const uint32_t D      = dims[di];
        const uint32_t stride = ((D * 4u + 127u) & ~127u) / 4u;
        for (size_t ri = 0; ri < sizeof(ranks) / sizeof(ranks[0]); ++ri) {
            const uint32_t r = ranks[ri];
            orthonormalize_B(B_buf, D, r, stride);
            for (size_t ai = 0; ai < sizeof(alphas) / sizeof(alphas[0]); ++ai) {
                for (int inplace = 0; inplace <= 1; ++inplace) {
                    if (run_case(D, r, stride, alphas[ai], inplace) != 0) {
                        return 1;
                    }
                    n_cases++;
                }
            }
        }
    }

    // Timing check on Qwen4 shape (D=2048, r=2) and MiniCPM5 shape (D=2560, r=2)
    proj_fn_t fn = g_proj_fn;
    for (int t = 0; t < 2; ++t) {
        const uint32_t D      = (t == 0) ? 2048u : 2560u;
        const uint32_t stride = ((D * 4u + 127u) & ~127u) / 4u;
        orthonormalize_B(B_buf, D, 2u, stride);
        for (uint32_t i = 0; i < D; ++i) y_buf[i] = rand_f32();
        fn(out_buf, y_buf, B_buf, D, 2u, stride, -1.5f); // warmup
        const int iters = 16;
        uint64_t t0 = hexagon_sim_read_pcycles();
        for (int it = 0; it < iters; ++it) {
            fn(out_buf, y_buf, B_buf, D, 2u, stride, -1.5f);
        }
        uint64_t t1 = hexagon_sim_read_pcycles();
        printf("  TIMING D=%u r=2: %.1f cyc/row (%.2f cyc/vec)\n",
               (unsigned) D, (double) (t1 - t0) / iters, (double) (t1 - t0) / (iters * (D / 32.0)));
    }

    printf("ALL %d HVX residual_proj cases PASSED (0 NaN/Inf, sentinel intact, max_diff < 1e-5)\n", n_cases);
    return 0;
}
