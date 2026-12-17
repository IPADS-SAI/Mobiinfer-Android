// Multi-arch Hexagon simulator accuracy, in-place parity, timing, and 0-spill ISA verification
// for 4-way ILP hvx_gelu_f32_aa and hvx_gelu_quick_f32_aa (extracted directly from unary-ops.c).
// Exercises production code through volatile indirect function pointers with runtime dimensions
// and tail guard sentinels.

#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <hexagon_sim_timer.h>

#include "hvx-utils.h"
#include "hvx-sigmoid.h"

#include "unary_gelu_extracted.h"

typedef void (*fn_u_t)(uint8_t *, const uint8_t *, uint32_t);
static volatile fn_u_t g_fn_gelu       = hvx_gelu_f32_aa;
static volatile fn_u_t g_fn_gelu_quick = hvx_gelu_quick_f32_aa;

#define MAX_N        4608u
#define GUARD_WORDS  64u
#define SENTINEL_U32 0x76543210u

static float g_src_f32[MAX_N + GUARD_WORDS] __attribute__((aligned(128)));
static float g_dst_f32[MAX_N + GUARD_WORDS] __attribute__((aligned(128)));

static int g_failures = 0;

#define CHECK(cond, fmt, ...) do {                                                      \
    if (!(cond)) {                                                                      \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        g_failures++;                                                                   \
    }                                                                                   \
} while (0)

static inline int is_nonfinite_f32(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    return (u & 0x7F800000u) == 0x7F800000u;
}

static uint32_t g_rng = 0x31415926u;
static inline float next_f32(float lo, float hi) {
    uint32_t x = g_rng;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    g_rng = x;
    return lo + ((float) (x & 0x00FFFFFFu) * (1.0f / 16777216.0f)) * (hi - lo);
}

static void fill_guard_f32(float * p, uint32_t n) {
    uint32_t s = SENTINEL_U32;
    for (uint32_t i = n; i < n + GUARD_WORDS; ++i) memcpy(&p[i], &s, 4);
}
static int check_guard_f32(const float * p, uint32_t n) {
    int bad = 0;
    for (uint32_t i = n; i < n + GUARD_WORDS; ++i) {
        uint32_t u; memcpy(&u, &p[i], 4);
        if (u != SENTINEL_U32) bad++;
    }
    return bad;
}

int main(void) {
    static volatile uint32_t dims[5] = { 17u, 96u, 128u, 1152u, 4304u };
    const float special[14] = {
        -100.0f, -20.0f, -10.0f, -3.0f, -1.0f, -0.5f, -0.0f,
         0.0f,    0.5f,   1.0f,  3.0f,  10.0f, 20.0f, 100.0f
    };

    // 1. GELU (tanh approximation via x * sigmoid(2 * u)) — out-of-place & in-place (dst == src)
    float max_gelu_err = 0.0f;
    for (int di = 0; di < 5; ++di) {
        uint32_t n = dims[di];
        g_rng = 0x11112222u + n;
        for (uint32_t i = 0; i < n; ++i) {
            g_src_f32[i] = (i < 14u) ? special[i] : next_f32(-6.0f, 6.0f);
        }
        fill_guard_f32(g_dst_f32, n);
        g_fn_gelu((uint8_t *) g_dst_f32, (const uint8_t *) g_src_f32, n);

        int nonfin = 0;
        float max_e = 0.0f;
        for (uint32_t i = 0; i < n; ++i) {
            float got = g_dst_f32[i];
            if (is_nonfinite_f32(got)) { nonfin++; continue; }
            float x = g_src_f32[i];
            float inner = 0.7978845608028654f * x * (1.0f + 0.044715f * x * x);
            float ref = 0.5f * x * (1.0f + tanhf(inner));
            float e = fabsf(got - ref);
            if (e > max_e) max_e = e;
        }
        if (max_e > max_gelu_err) max_gelu_err = max_e;
        CHECK(nonfin == 0 && check_guard_f32(g_dst_f32, n) == 0 && max_e <= 2e-5f,
              "gelu n=%u: nonfin=%d guard=%d max_e=%.3e",
              (unsigned) n, nonfin, check_guard_f32(g_dst_f32, n), (double) max_e);

        // Verify in-place dst == src matches out-of-place bit-for-bit
        fill_guard_f32(g_src_f32, n);
        g_fn_gelu((uint8_t *) g_src_f32, (const uint8_t *) g_src_f32, n);
        int inplace_diff = 0;
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t a, b; memcpy(&a, &g_src_f32[i], 4); memcpy(&b, &g_dst_f32[i], 4);
            if (a != b) inplace_diff++;
        }
        CHECK(inplace_diff == 0 && check_guard_f32(g_src_f32, n) == 0,
              "gelu inplace n=%u: diff=%d guard=%d", (unsigned) n, inplace_diff, check_guard_f32(g_src_f32, n));
    }

    // 2. GELU_QUICK (x * sigmoid(1.702 * x)) — out-of-place & in-place
    float max_gq_err = 0.0f;
    for (int di = 0; di < 5; ++di) {
        uint32_t n = dims[di];
        g_rng = 0x33334444u + n;
        for (uint32_t i = 0; i < n; ++i) {
            g_src_f32[i] = (i < 14u) ? special[i] : next_f32(-6.0f, 6.0f);
        }
        fill_guard_f32(g_dst_f32, n);
        g_fn_gelu_quick((uint8_t *) g_dst_f32, (const uint8_t *) g_src_f32, n);

        int nonfin = 0;
        float max_e = 0.0f;
        for (uint32_t i = 0; i < n; ++i) {
            float got = g_dst_f32[i];
            if (is_nonfinite_f32(got)) { nonfin++; continue; }
            float x = g_src_f32[i];
            // Guard Hexagon libm expf() against arg > 88.7f overflow wraparound
            float arg = -1.702f * x;
            float ref = (arg > 80.0f) ? 0.0f : ((arg < -80.0f) ? x : (x / (1.0f + expf(arg))));
            float e = fabsf(got - ref);
            if (e > max_e) max_e = e;
        }
        if (max_e > max_gq_err) max_gq_err = max_e;
        CHECK(nonfin == 0 && check_guard_f32(g_dst_f32, n) == 0 && max_e <= 2e-5f,
              "gelu_quick n=%u: nonfin=%d guard=%d max_e=%.3e",
              (unsigned) n, nonfin, check_guard_f32(g_dst_f32, n), (double) max_e);

        fill_guard_f32(g_src_f32, n);
        g_fn_gelu_quick((uint8_t *) g_src_f32, (const uint8_t *) g_src_f32, n);
        int inplace_diff = 0;
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t a, b; memcpy(&a, &g_src_f32[i], 4); memcpy(&b, &g_dst_f32[i], 4);
            if (a != b) inplace_diff++;
        }
        CHECK(inplace_diff == 0 && check_guard_f32(g_src_f32, n) == 0,
              "gelu_quick inplace n=%u: diff=%d guard=%d", (unsigned) n, inplace_diff, check_guard_f32(g_src_f32, n));
    }

    // Timing at ViT FFN hidden size n=4304
    volatile uint32_t n_vit = 4304u;
    for (uint32_t i = 0; i < 4304u; ++i) g_src_f32[i] = next_f32(-4.0f, 4.0f);
    g_fn_gelu((uint8_t *) g_dst_f32, (const uint8_t *) g_src_f32, n_vit);
    uint64_t t0 = hexagon_sim_read_pcycles();
    for (int it = 0; it < 8; ++it) g_fn_gelu((uint8_t *) g_dst_f32, (const uint8_t *) g_src_f32, n_vit);
    uint64_t t1 = hexagon_sim_read_pcycles();

    g_fn_gelu_quick((uint8_t *) g_dst_f32, (const uint8_t *) g_src_f32, n_vit);
    uint64_t t2 = hexagon_sim_read_pcycles();
    for (int it = 0; it < 8; ++it) g_fn_gelu_quick((uint8_t *) g_dst_f32, (const uint8_t *) g_src_f32, n_vit);
    uint64_t t3 = hexagon_sim_read_pcycles();

    printf("BENCH gelu_f32 (n=4304): %llu pcycles (max_err=%.2e) | gelu_quick_f32: %llu pcycles (max_err=%.2e)\n",
           (unsigned long long) ((t1 - t0) / 8), (double) max_gelu_err,
           (unsigned long long) ((t3 - t2) / 8), (double) max_gq_err);

    if (g_failures > 0) {
        fprintf(stderr, "FAIL: %d failure(s)\n", g_failures);
        return 1;
    }
    printf("PASS: all unary gelu / gelu_quick HVX tests passed\n");
    return 0;
}
