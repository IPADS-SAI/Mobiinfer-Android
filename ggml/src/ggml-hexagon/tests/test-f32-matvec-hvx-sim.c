// Multi-arch Hexagon simulator (v73 / v79 / v81 / v85) production -O3 indirect-ABI
// parity, NaN/Inf guard, tail-element/row check, and Legacy-vs-Optimized cycle benchmark
// for flat F32 x F32 HVX matvec/matmul kernels (1x1 / 2x1 / 4x1 / 2x2).
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdbool.h>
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
#include "hvx-mm-kernels-float.h"

#define MAX_K     2048u
#define MAX_ROWS  256u
#define STRIDE_F  2048u

typedef void (*fn1x1_t)(const uint32_t, float * restrict, const void * restrict, const void * restrict);
typedef void (*fn2x1_t)(const uint32_t, float * restrict, const void * restrict, const void * restrict, const void * restrict);
typedef void (*fn4x1_t)(const uint32_t, float * restrict, const void * restrict, const void * restrict,
                        const void * restrict, const void * restrict, const void * restrict);
typedef void (*fn2x2_t)(const uint32_t, float * restrict, float * restrict,
                        const void * restrict, const void * restrict,
                        const void * restrict, const void * restrict);

#if __HVX_ARCH__ < 79
#define LEG_ADD_F32(a, b) Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a, b))
#define LEG_MUL_F32(a, b) Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a, b))
#else
#define LEG_ADD_F32(a, b) Q6_Vsf_vadd_VsfVsf(a, b)
#define LEG_MUL_F32(a, b) Q6_Vsf_vmpy_VsfVsf(a, b)
#endif

// Verbatim pre-optimization legacy F32 x F32 kernels for A/B benchmarking.
static __attribute__((noinline)) void legacy_f32_1x1(const uint32_t n, float * restrict s, const void * restrict vx, const void * restrict vy) {
    const HVX_Vector * restrict x = (const HVX_Vector *) vx;
    const HVX_Vector * restrict y = (const HVX_Vector *) vy;
    uint32_t nvec = n / VLEN_FP32;
    uint32_t nloe = n % VLEN_FP32;
    HVX_Vector rsum = Q6_V_vzero();
    uint32_t i = 0;
    #pragma unroll(4)
    for (i = 0; i < nvec; i++) {
        HVX_Vector prod = LEG_MUL_F32(x[i], y[i]);
        rsum = LEG_ADD_F32(rsum, prod);
    }
    if (nloe) {
        HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * 4);
        HVX_Vector x_sf = Q6_V_vand_QV(bmask, x[i]);
        HVX_Vector y_sf = Q6_V_vand_QV(bmask, y[i]);
        rsum = LEG_ADD_F32(rsum, LEG_MUL_F32(x_sf, y_sf));
    }
    *s = hvx_vec_get_f32(hvx_vec_reduce_sum_f32(rsum));
}

static __attribute__((noinline)) void legacy_f32_2x1(const uint32_t n, float * restrict s0,
        const void * restrict vx0, const void * restrict vx1, const void * restrict vy0) {
    const HVX_Vector * restrict x0 = (const HVX_Vector *) vx0;
    const HVX_Vector * restrict x1 = (const HVX_Vector *) vx1;
    const HVX_Vector * restrict y  = (const HVX_Vector *) vy0;
    uint32_t nvec = n / VLEN_FP32;
    uint32_t nloe = n % VLEN_FP32;
    HVX_Vector rsum0 = Q6_V_vzero();
    HVX_Vector rsum1 = Q6_V_vzero();
    uint32_t i = 0;
    #pragma unroll(2)
    for (i = 0; i < nvec; i++) {
        HVX_Vector y_sf = y[i];
        rsum0 = LEG_ADD_F32(rsum0, LEG_MUL_F32(x0[i], y_sf));
        rsum1 = LEG_ADD_F32(rsum1, LEG_MUL_F32(x1[i], y_sf));
    }
    if (nloe) {
        HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * 4);
        HVX_Vector y_sf = Q6_V_vand_QV(bmask, y[i]);
        rsum0 = LEG_ADD_F32(rsum0, LEG_MUL_F32(Q6_V_vand_QV(bmask, x0[i]), y_sf));
        rsum1 = LEG_ADD_F32(rsum1, LEG_MUL_F32(Q6_V_vand_QV(bmask, x1[i]), y_sf));
    }
    hvx_vec_store_u(s0, 8, hvx_vec_reduce_sum_f32x2(rsum0, rsum1));
}

static __attribute__((noinline)) void legacy_f32_2x2(const uint32_t n, float * restrict s0, float * restrict s1,
        const void * restrict vx0, const void * restrict vx1, const void * restrict vy0, const void * restrict vy1) {
    const HVX_Vector * restrict x0 = (const HVX_Vector *) vx0;
    const HVX_Vector * restrict x1 = (const HVX_Vector *) vx1;
    const HVX_Vector * restrict y0 = (const HVX_Vector *) vy0;
    const HVX_Vector * restrict y1 = (const HVX_Vector *) vy1;
    uint32_t nvec = n / VLEN_FP32;
    uint32_t nloe = n % VLEN_FP32;
    HVX_Vector r0_c0 = Q6_V_vzero(), r0_c1 = Q6_V_vzero();
    HVX_Vector r1_c0 = Q6_V_vzero(), r1_c1 = Q6_V_vzero();
    uint32_t i = 0;
    #pragma unroll(2)
    for (i = 0; i < nvec; i++) {
        HVX_Vector r0 = x0[i], r1 = x1[i], c0 = y0[i], c1 = y1[i];
        r0_c0 = LEG_ADD_F32(r0_c0, LEG_MUL_F32(r0, c0));
        r0_c1 = LEG_ADD_F32(r0_c1, LEG_MUL_F32(r0, c1));
        r1_c0 = LEG_ADD_F32(r1_c0, LEG_MUL_F32(r1, c0));
        r1_c1 = LEG_ADD_F32(r1_c1, LEG_MUL_F32(r1, c1));
    }
    if (nloe) {
        HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * 4);
        HVX_Vector r0 = Q6_V_vand_QV(bmask, x0[i]), r1 = Q6_V_vand_QV(bmask, x1[i]);
        HVX_Vector c0 = Q6_V_vand_QV(bmask, y0[i]), c1 = Q6_V_vand_QV(bmask, y1[i]);
        r0_c0 = LEG_ADD_F32(r0_c0, LEG_MUL_F32(r0, c0));
        r0_c1 = LEG_ADD_F32(r0_c1, LEG_MUL_F32(r0, c1));
        r1_c0 = LEG_ADD_F32(r1_c0, LEG_MUL_F32(r1, c0));
        r1_c1 = LEG_ADD_F32(r1_c1, LEG_MUL_F32(r1, c1));
    }
    hvx_vec_store_u(s0, 8, hvx_vec_reduce_sum_f32x2(r0_c0, r1_c0));
    hvx_vec_store_u(s1, 8, hvx_vec_reduce_sum_f32x2(r0_c1, r1_c1));
}

// Out-of-line wrappers matching production mmctx->vec_dot_* indirect function-pointer ABI
static __attribute__((noinline)) void wrap_opt_f32_1x1(const uint32_t n, float * restrict s, const void * restrict vx, const void * restrict vy) {
    flat_vec_dot_f32_f32_aa_1x1(n, s, vx, vy);
}
static __attribute__((noinline)) void wrap_opt_f32_2x1(const uint32_t n, float * restrict s0, const void * restrict vx0, const void * restrict vx1, const void * restrict vy0) {
    flat_vec_dot_f32_f32_aa_2x1(n, s0, vx0, vx1, vy0);
}
static __attribute__((noinline)) void wrap_opt_f32_4x1(const uint32_t n, float * restrict s0,
        const void * restrict vx0, const void * restrict vx1, const void * restrict vx2, const void * restrict vx3, const void * restrict vy0) {
    flat_vec_dot_f32_f32_aa_4x1(n, s0, vx0, vx1, vx2, vx3, vy0);
}
static __attribute__((noinline)) void wrap_opt_f32_2x2(const uint32_t n, float * restrict s0, float * restrict s1,
        const void * restrict vx0, const void * restrict vx1, const void * restrict vy0, const void * restrict vy1) {
    flat_vec_dot_f32_f32_aa_2x2(n, s0, s1, vx0, vx1, vy0, vy1);
}

static volatile fn1x1_t g_leg1 = legacy_f32_1x1;
static volatile fn2x1_t g_leg2 = legacy_f32_2x1;
static volatile fn2x2_t g_leg22 = legacy_f32_2x2;
static volatile fn1x1_t g_opt1 = wrap_opt_f32_1x1;
static volatile fn2x1_t g_opt2 = wrap_opt_f32_2x1;
static volatile fn4x1_t g_opt4 = wrap_opt_f32_4x1;
static volatile fn2x2_t g_opt22 = wrap_opt_f32_2x2;

// 64 rows x 2048 floats = 512 KiB (1 HVX thread's slice of a 256x2048 Qwen4 router)
#define SLICE_ROWS 64u
static float g_w[SLICE_ROWS][STRIDE_F] __attribute__((aligned(128)));
static float g_x[2][STRIDE_F]          __attribute__((aligned(128)));
static float g_ref[2][SLICE_ROWS + 4]  __attribute__((aligned(128)));
static float g_out[2][SLICE_ROWS + 4]  __attribute__((aligned(128)));

static uint32_t g_rng = 0xF32401AAu;
static inline uint32_t rng_u32(void) {
    uint32_t x = g_rng;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    g_rng = x;
    return x;
}

static void init_data(void) {
    for (uint32_t r = 0; r < SLICE_ROWS; r++) {
        for (uint32_t k = 0; k < MAX_K; k++) {
            if (r == 7) {
                g_w[r][k] = 0.0f; // all-zero row
            } else {
                float v = -0.35f + 0.70f * ((float) (rng_u32() & 0xFFFFu) / 65536.0f);
                if (r == 3) v = -fabsf(v) - 0.01f; // negative-dominant row
                g_w[r][k] = v;
            }
        }
    }
    for (int c = 0; c < 2; c++) {
        for (uint32_t k = 0; k < MAX_K; k++) {
            g_x[c][k] = -1.5f + 3.0f * ((float) (rng_u32() & 0xFFFFu) / 65536.0f);
        }
    }
}

static void ref_fp64(uint32_t nrows, uint32_t k, float dst[2][SLICE_ROWS + 4]) {
    for (int c = 0; c < 2; c++) {
        for (uint32_t r = 0; r < nrows; r++) {
            double acc = 0.0;
            for (uint32_t i = 0; i < k; i++) {
                acc += (double) g_w[r][i] * (double) g_x[c][i];
            }
            dst[c][r] = (float) acc;
        }
    }
}

static double check_slice(const char * label, const float * got, const float * ref, uint32_t nrows, int * fails) {
    double rms = 0.0;
    for (uint32_t r = 0; r < nrows; r++) rms += (double) ref[r] * (double) ref[r];
    rms = sqrt(rms / (double) (nrows ? nrows : 1u)) + 1e-6;
    double max_rel = 0.0;
    for (uint32_t r = 0; r < nrows; r++) {
        if (isnan(got[r]) || isinf(got[r]) || isnan(ref[r])) {
            printf("FAIL [%s]: non-finite at r=%u got=%g ref=%g\n", label, (unsigned) r, (double) got[r], (double) ref[r]);
            (*fails)++;
            return INFINITY;
        }
        double rel = fabs((double) got[r] - (double) ref[r]) / rms;
        if (rel > max_rel) max_rel = rel;
        if (rel > 1e-5) {
            printf("FAIL [%s]: r=%u got=%.7g ref=%.7g rel_rms=%.3e\n", label, (unsigned) r, got[r], ref[r], rel);
            (*fails)++;
        }
    }
    for (uint32_t r = nrows; r < nrows + 4; r++) {
        if (got[r] != 777.0f) {
            printf("FAIL [%s]: tail sentinel clobbered at r=%u got=%g\n", label, (unsigned) r, got[r]);
            (*fails)++;
        }
    }
    return max_rel;
}

// Mirrors hvx_mv_2d_flat 4x1 + 2x1/1x1 tail dispatch
static void run_tiled_4x1_matvec(uint32_t nrows, uint32_t k, float * out) {
    volatile uint32_t k_arg = k;
    uint32_t r = 0;
    for (; r + 3u < nrows; r += 4u) {
        g_opt4(k_arg, &out[r], g_w[r], g_w[r + 1], g_w[r + 2], g_w[r + 3], g_x[0]);
    }
    if (r + 1u < nrows) {
        g_opt2(k_arg, &out[r], g_w[r], g_w[r + 1], g_x[0]);
        r += 2u;
    }
    if (r < nrows) {
        g_opt1(k_arg, &out[r], g_w[r], g_x[0]);
    }
}

static int verify_all(void) {
    int fails = 0;
    double mr_1 = 0, mr_2 = 0, mr_4 = 0, mr_22 = 0, mr_leg = 0;

    // 1. Exhaustive K edge cases (covering nvec=0,1,2,3,4,8,64 and non-multiple-of-32 tails)
    const uint32_t ks[] = { 0u, 1u, 7u, 31u, 32u, 33u, 63u, 64u, 96u, 97u, 127u, 128u, 256u, 2048u };
    for (size_t ki = 0; ki < sizeof(ks) / sizeof(ks[0]); ki++) {
        volatile uint32_t k_arg = ks[ki];
        const uint32_t nr = (ks[ki] == 2048u) ? SLICE_ROWS : 8u;
        ref_fp64(nr, k_arg, g_ref);

        // 1x1
        for (uint32_t i = 0; i < nr + 4; i++) g_out[0][i] = 777.0f;
        for (uint32_t r = 0; r < nr; r++) g_opt1(k_arg, &g_out[0][r], g_w[r], g_x[0]);
        double e = check_slice("opt_1x1", g_out[0], g_ref[0], nr, &fails); if (e > mr_1) mr_1 = e;

        // 2x1
        for (uint32_t i = 0; i < nr + 4; i++) g_out[0][i] = 777.0f;
        for (uint32_t r = 0; r < nr; r += 2) g_opt2(k_arg, &g_out[0][r], g_w[r], g_w[r + 1], g_x[0]);
        e = check_slice("opt_2x1", g_out[0], g_ref[0], nr, &fails); if (e > mr_2) mr_2 = e;

        // 4x1
        for (uint32_t i = 0; i < nr + 4; i++) g_out[0][i] = 777.0f;
        for (uint32_t r = 0; r < nr; r += 4) g_opt4(k_arg, &g_out[0][r], g_w[r], g_w[r + 1], g_w[r + 2], g_w[r + 3], g_x[0]);
        e = check_slice("opt_4x1", g_out[0], g_ref[0], nr, &fails); if (e > mr_4) mr_4 = e;

        // Compare opt_4x1 vs legacy 2x1 directly
        for (uint32_t i = 0; i < nr + 4; i++) g_out[1][i] = 777.0f;
        for (uint32_t r = 0; r < nr; r += 2) g_leg2(k_arg, &g_out[1][r], g_w[r], g_w[r + 1], g_x[0]);
        e = check_slice("opt_4x1 vs leg", g_out[0], g_out[1], nr, &fails); if (e > mr_leg) mr_leg = e;

        // 2x2
        for (uint32_t i = 0; i < nr + 4; i++) { g_out[0][i] = 777.0f; g_out[1][i] = 777.0f; }
        for (uint32_t r = 0; r < nr; r += 2) g_opt22(k_arg, &g_out[0][r], &g_out[1][r], g_w[r], g_w[r + 1], g_x[0], g_x[1]);
        e = check_slice("opt_2x2 c0", g_out[0], g_ref[0], nr, &fails); if (e > mr_22) mr_22 = e;
        e = check_slice("opt_2x2 c1", g_out[1], g_ref[1], nr, &fails); if (e > mr_22) mr_22 = e;
    }

    // 2. End-to-end hvx_mv_2d_flat 4x1 + 2x1/1x1 tail check across nrows in {1,2,3,4,5,6,7,15,64}
    const uint32_t row_cases[] = { 1u, 2u, 3u, 4u, 5u, 6u, 7u, 15u, SLICE_ROWS };
    ref_fp64(SLICE_ROWS, 256u, g_ref);
    for (size_t ri = 0; ri < sizeof(row_cases) / sizeof(row_cases[0]); ri++) {
        const uint32_t nr = row_cases[ri];
        for (uint32_t i = 0; i < nr + 4; i++) g_out[0][i] = 777.0f;
        run_tiled_4x1_matvec(nr, 256u, g_out[0]);
        double e = check_slice("tiled_4x1_tail", g_out[0], g_ref[0], nr, &fails);
        if (e > mr_4) mr_4 = e;
    }

    printf("[PARITY] F32xF32: max_rel_rms(1x1)=%.3e (2x1)=%.3e (4x1)=%.3e (2x2)=%.3e | vs_leg=%.3e\n",
           mr_1, mr_2, mr_4, mr_22, mr_leg);
    return fails;
}

static void bench_all(void) {
    volatile uint32_t k_arg = MAX_K;
    const int ITERS = 8;
    uint64_t t0;

    // 64 rows x 2048 floats (1 HVX thread's exact share of 256x2048 router!)
    for (uint32_t r = 0; r < SLICE_ROWS; r++) g_leg1(k_arg, &g_out[0][r], g_w[r], g_x[0]);
    t0 = hexagon_sim_read_pcycles();
    for (int it = 0; it < ITERS; it++) for (uint32_t r = 0; r < SLICE_ROWS; r++) g_leg1(k_arg, &g_out[0][r], g_w[r], g_x[0]);
    uint64_t cl1 = (hexagon_sim_read_pcycles() - t0) / ITERS;

    for (uint32_t r = 0; r < SLICE_ROWS; r++) g_opt1(k_arg, &g_out[0][r], g_w[r], g_x[0]);
    t0 = hexagon_sim_read_pcycles();
    for (int it = 0; it < ITERS; it++) for (uint32_t r = 0; r < SLICE_ROWS; r++) g_opt1(k_arg, &g_out[0][r], g_w[r], g_x[0]);
    uint64_t co1 = (hexagon_sim_read_pcycles() - t0) / ITERS;

    for (uint32_t r = 0; r < SLICE_ROWS; r += 2) g_leg2(k_arg, &g_out[0][r], g_w[r], g_w[r + 1], g_x[0]);
    t0 = hexagon_sim_read_pcycles();
    for (int it = 0; it < ITERS; it++) for (uint32_t r = 0; r < SLICE_ROWS; r += 2) g_leg2(k_arg, &g_out[0][r], g_w[r], g_w[r + 1], g_x[0]);
    uint64_t cl2 = (hexagon_sim_read_pcycles() - t0) / ITERS;

    for (uint32_t r = 0; r < SLICE_ROWS; r += 2) g_opt2(k_arg, &g_out[0][r], g_w[r], g_w[r + 1], g_x[0]);
    t0 = hexagon_sim_read_pcycles();
    for (int it = 0; it < ITERS; it++) for (uint32_t r = 0; r < SLICE_ROWS; r += 2) g_opt2(k_arg, &g_out[0][r], g_w[r], g_w[r + 1], g_x[0]);
    uint64_t co2 = (hexagon_sim_read_pcycles() - t0) / ITERS;

    for (uint32_t r = 0; r < SLICE_ROWS; r += 4) g_opt4(k_arg, &g_out[0][r], g_w[r], g_w[r + 1], g_w[r + 2], g_w[r + 3], g_x[0]);
    t0 = hexagon_sim_read_pcycles();
    for (int it = 0; it < ITERS; it++) for (uint32_t r = 0; r < SLICE_ROWS; r += 4) g_opt4(k_arg, &g_out[0][r], g_w[r], g_w[r + 1], g_w[r + 2], g_w[r + 3], g_x[0]);
    uint64_t co4 = (hexagon_sim_read_pcycles() - t0) / ITERS;

    for (uint32_t r = 0; r < SLICE_ROWS; r += 2) g_leg22(k_arg, &g_out[0][r], &g_out[1][r], g_w[r], g_w[r + 1], g_x[0], g_x[1]);
    t0 = hexagon_sim_read_pcycles();
    for (int it = 0; it < ITERS; it++) for (uint32_t r = 0; r < SLICE_ROWS; r += 2) g_leg22(k_arg, &g_out[0][r], &g_out[1][r], g_w[r], g_w[r + 1], g_x[0], g_x[1]);
    uint64_t cl22 = (hexagon_sim_read_pcycles() - t0) / ITERS;

    for (uint32_t r = 0; r < SLICE_ROWS; r += 2) g_opt22(k_arg, &g_out[0][r], &g_out[1][r], g_w[r], g_w[r + 1], g_x[0], g_x[1]);
    t0 = hexagon_sim_read_pcycles();
    for (int it = 0; it < ITERS; it++) for (uint32_t r = 0; r < SLICE_ROWS; r += 2) g_opt22(k_arg, &g_out[0][r], &g_out[1][r], g_w[r], g_w[r + 1], g_x[0], g_x[1]);
    uint64_t co22 = (hexagon_sim_read_pcycles() - t0) / ITERS;

    printf("[BENCH ] F32 64x2048 1x1: leg=%6llu -> opt=%6llu (%.2fx)\n", (unsigned long long) cl1, (unsigned long long) co1, (double) cl1 / (double) co1);
    printf("[BENCH ] F32 64x2048 2x1: leg=%6llu -> opt=%6llu (%.2fx)\n", (unsigned long long) cl2, (unsigned long long) co2, (double) cl2 / (double) co2);
    printf("[BENCH ] F32 64x2048 4x1: opt=%6llu | vs opt_2x1=%.2fx | vs leg_2x1=%.2fx\n",
           (unsigned long long) co4, (double) co2 / (double) co4, (double) cl2 / (double) co4);
    printf("[BENCH ] F32 64x2048 2x2: leg=%6llu -> opt=%6llu (%.2fx)\n", (unsigned long long) cl22, (unsigned long long) co22, (double) cl22 / (double) co22);
}

int main(void) {
    init_data();
    int fails = verify_all();
    bench_all();
    if (fails == 0) {
        printf("PASS: ALL F32xF32 HVX SIM CHECKS PASSED\n");
        return 0;
    }
    printf("FAIL: %d checks failed\n", fails);
    return 1;
}
