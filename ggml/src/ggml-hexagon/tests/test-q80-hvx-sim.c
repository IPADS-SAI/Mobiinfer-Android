// Multi-arch Hexagon simulator (v73 / v79 / v81 / v85) production -O3 indirect-ABI
// parity, NaN/Inf guard, tail-sentinel check, and Legacy-vs-Optimized cycle benchmark
// for tiled Q8_0 HVX decode kernels (32x1 / 32x2 / 32x4).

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
#include "matmul-ops.h"
#include "q3k-compact.h"

static const uint8_t kvalues_iq4nl_lut[128] __attribute__((aligned(128))) = {0};
static const uint8_t kvalues_mxfp4_lut[128] __attribute__((aligned(128))) = {0};
static const uint8_t expand_x32_e8m0[128]   __attribute__((aligned(128))) = {0};

#include "hvx-mm-kernels-tiled.h"

#define MAX_K     2048u
#define MAX_TILES (MAX_K / 32u)

typedef void (*fn1_t)(const uint32_t, float * restrict, const void * restrict, const void * restrict,
                      uint32_t, const float * restrict);
typedef void (*fn2_t)(const uint32_t, float * restrict, float * restrict, const void * restrict,
                      const void * restrict, const void * restrict, uint32_t,
                      const float * restrict, const float * restrict);
typedef void (*fn4_t)(const uint32_t, float * restrict, float * restrict, float * restrict, float * restrict,
                      const void * restrict, const void * restrict, const void * restrict,
                      const void * restrict, const void * restrict, uint32_t,
                      const float * restrict, const float * restrict,
                      const float * restrict, const float * restrict);

// Verbatim pre-optimization legacy Q8_0 32x1 / 32x2 implementations for A/B benchmarking.
static __attribute__((noinline)) void legacy_vec_dot_q8_0_32x1(
        const uint32_t n, float * restrict s, const void * restrict vx, const void * restrict vy,
        uint32_t valid_rows, const float * restrict sz) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y_q = vy;
    HVX_Vector v_sum_float = Q6_V_vzero();
    uint32_t n_k_tiles = n / 32;
    for (uint32_t kt = 0; kt < n_k_tiles; kt++) {
        const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + kt * 1152);
        const HVX_Vector * restrict v_act = (const HVX_Vector *) (y_q + kt * 1152);
        HVX_Vector v_sum = Q6_V_vzero();
        #pragma unroll
        for (int g = 0; g < 8; g++) {
            HVX_Vector v_rot = Q6_V_vror_VR(vptr[g], 64);
            HVX_Vector v_W = Q6_V_lo_W(Q6_W_vshuff_VVR(v_rot, vptr[g], -2));
            v_sum = Q6_Vw_vrmpyacc_VwVbVb(v_sum, v_W, v_act[g]);
        }
        HVX_Vector v_sum_sf = Q6_Vsf_equals_Vw(v_sum);
        HVX_Vector v_scale_comb = hvx_vec_mul_f16_f16_to_f32_lower32(vptr[8], v_act[8]);
        HVX_Vector v_sum_scaled = hvx_vec_mul_f32_f32(v_sum_sf, v_scale_comb);
        v_sum_float = hvx_vec_add_f32_f32(v_sum_float, v_sum_scaled);
    }
    if (sz) {
        hvx_vec_store_u(s, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float, hvx_vmemu(sz)));
    } else {
        hvx_vec_store_u(s, valid_rows * sizeof(float), v_sum_float);
    }
}

static __attribute__((noinline)) void legacy_vec_dot_q8_0_32x2(
        const uint32_t n, float * restrict s0, float * restrict s1,
        const void * restrict vx, const void * restrict vy0, const void * restrict vy1,
        uint32_t valid_rows, const float * restrict sz0, const float * restrict sz1) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y0_q = vy0;
    const uint8_t * restrict y1_q = vy1;
    HVX_Vector v_sum_float_c0 = Q6_V_vzero();
    HVX_Vector v_sum_float_c1 = Q6_V_vzero();
    uint32_t n_k_tiles = n / 32;
    for (uint32_t kt = 0; kt < n_k_tiles; kt++) {
        const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + kt * 1152);
        const HVX_Vector * restrict v_act0 = (const HVX_Vector *) (y0_q + kt * 1152);
        const HVX_Vector * restrict v_act1 = (const HVX_Vector *) (y1_q + kt * 1152);
        HVX_Vector v_sum_c0 = Q6_V_vzero();
        HVX_Vector v_sum_c1 = Q6_V_vzero();
        #pragma unroll
        for (int g = 0; g < 8; g++) {
            HVX_Vector v_rot = Q6_V_vror_VR(vptr[g], 64);
            HVX_Vector v_W = Q6_V_lo_W(Q6_W_vshuff_VVR(v_rot, vptr[g], -2));
            v_sum_c0 = Q6_Vw_vrmpyacc_VwVbVb(v_sum_c0, v_W, v_act0[g]);
            v_sum_c1 = Q6_Vw_vrmpyacc_VwVbVb(v_sum_c1, v_W, v_act1[g]);
        }
        HVX_Vector v_sum_sf_c0 = Q6_Vsf_equals_Vw(v_sum_c0);
        HVX_Vector v_sum_sf_c1 = Q6_Vsf_equals_Vw(v_sum_c1);
        HVX_Vector v_scale_w = vptr[8];
        HVX_Vector v_scale_comb_c0 = hvx_vec_mul_f16_f16_to_f32_lower32(v_scale_w, v_act0[8]);
        HVX_Vector v_scale_comb_c1 = hvx_vec_mul_f16_f16_to_f32_lower32(v_scale_w, v_act1[8]);
        v_sum_float_c0 = hvx_vec_add_f32_f32(v_sum_float_c0, hvx_vec_mul_f32_f32(v_sum_sf_c0, v_scale_comb_c0));
        v_sum_float_c1 = hvx_vec_add_f32_f32(v_sum_float_c1, hvx_vec_mul_f32_f32(v_sum_sf_c1, v_scale_comb_c1));
    }
    if (sz0) {
        hvx_vec_store_u(s0, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float_c0, hvx_vmemu(sz0)));
    } else {
        hvx_vec_store_u(s0, valid_rows * sizeof(float), v_sum_float_c0);
    }
    if (sz1) {
        hvx_vec_store_u(s1, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float_c1, hvx_vmemu(sz1)));
    } else {
        hvx_vec_store_u(s1, valid_rows * sizeof(float), v_sum_float_c1);
    }
}

typedef void (*fn_q_t)(float * restrict, uint8_t * restrict, uint32_t);

// Production indirect-call ABI pointers (prevents constant folding / inlining)
static volatile fn1_t  g_fn_leg1 = legacy_vec_dot_q8_0_32x1;
static volatile fn2_t  g_fn_leg2 = legacy_vec_dot_q8_0_32x2;
static volatile fn1_t  g_fn_opt1 = tiled_vec_dot_q8_0_32x1;
static volatile fn2_t  g_fn_opt2 = tiled_vec_dot_q8_0_32x2;
static volatile fn4_t  g_fn_opt4 = tiled_vec_dot_q8_0_32x4;
static volatile fn_q_t g_fn_qleg = quantize_row_f32_q8_0_tiled;
static volatile fn_q_t g_fn_qcmp = quantize_row_f32_q8_compact_tiled;

static uint8_t g_w_q80[MAX_TILES * 1152]      __attribute__((aligned(128)));
static float   g_act_f32[4][MAX_K]            __attribute__((aligned(128)));
static uint8_t g_act_q80[4][MAX_TILES * 1152] __attribute__((aligned(128)));
static uint8_t g_act_q81[MAX_TILES * 1280]    __attribute__((aligned(128)));
static uint8_t g_act_cmp[4][(MAX_K / 128) * HTP_MM_ACT_B128_SIZE_Q8_COMPACT] __attribute__((aligned(128)));
static float   g_bias[4][32]                  __attribute__((aligned(128)));
static float   g_ref[4][32]                   __attribute__((aligned(128)));
static float   g_leg1[4][32]                  __attribute__((aligned(128)));
static float   g_out1[4][32]                  __attribute__((aligned(128)));
static float   g_out2[4][32]                  __attribute__((aligned(128)));
static float   g_out4[4][32]                  __attribute__((aligned(128)));

static uint32_t g_rng = 0x51A7C0DEu;
static inline uint32_t rng_u32(void) {
    uint32_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng = x;
    return x;
}

static void init_data(void) {
    for (uint32_t kt = 0; kt < MAX_TILES; kt++) {
        uint8_t * tile = g_w_q80 + kt * 1152;
        for (int cp = 0; cp < 16; cp++) {
            for (int row = 0; row < 32; row++) {
                // Include full signed int8 range [-128..127]
                int8_t q0 = (int8_t) (rng_u32() & 0xFFu);
                int8_t q1 = (int8_t) ((rng_u32() >> 8) & 0xFFu);
                if (row == 3 && cp == 0) { q0 = -128; q1 = 127; }
                tile[cp * 64 + 2 * row + 0] = (uint8_t) q0;
                tile[cp * 64 + 2 * row + 1] = (uint8_t) q1;
            }
        }
        __fp16 * sc = (__fp16 *) (tile + 1024);
        memset(tile + 1088, 0, 64);
        for (int row = 0; row < 32; row++) {
            // Row 7 has all-zero scales across every tile (tests 0.0f normalization on <v79)
            float v = (row == 7) ? 0.0f : (-0.18f + 0.36f * ((float) (rng_u32() & 0xFFFFu) / 65536.0f));
            if (v != 0.0f && fabsf(v) < 1.0e-3f) v = 1.0e-3f;
            sc[row] = (__fp16) v;
        }
    }

    for (int r = 0; r < 4; r++) {
        for (uint32_t k = 0; k < MAX_K; k++) {
            g_act_f32[r][k] = -1.75f + 3.5f * ((float) (rng_u32() & 0xFFFFu) / 65536.0f);
        }
        g_fn_qleg(g_act_f32[r], g_act_q80[r], MAX_K);
        g_fn_qcmp(g_act_f32[r], g_act_cmp[r], MAX_K);
        for (int i = 0; i < 32; i++) {
            g_bias[r][i] = -0.8f + 1.6f * ((float) (rng_u32() & 0xFFFFu) / 65536.0f);
        }
    }
}

static int verify_compact_quantizer(void) {
    int fails = 0;
    const uint32_t nb = MAX_K / 128u;
    for (int r = 0; r < 4; r++) {
        quantize_row_f32_q8_1_tiled(g_act_f32[r], g_act_q81, MAX_K);
        const struct htp_q8_compact_b128 * cmp = (const struct htp_q8_compact_b128 *) g_act_cmp[r];
        for (uint32_t b = 0; b < nb; b++) {
            for (uint32_t sub = 0; sub < 4; sub++) {
                const uint32_t kt = b * 4u + sub;
                const uint8_t * q80 = g_act_q80[r] + kt * 1152u;
                const uint8_t * q81 = g_act_q81    + kt * 1280u;
                int32_t exp_lo = 0, exp_hi = 0;
                for (int g = 0; g < 8; g++) {
                    for (int j = 0; j < 4; j++) {
                        int8_t ref_q = (int8_t) q80[g * 128 + j];
                        int8_t got_q = cmp[b].q[sub * 32u + g * 4 + j];
                        if (got_q != ref_q) {
                            printf("FAIL [q8_compact q]: r=%d b=%u sub=%u idx=%d got=%d ref=%d\n",
                                   r, (unsigned) b, (unsigned) sub, g * 4 + j, (int) got_q, (int) ref_q);
                            fails++;
                            return fails;
                        }
                        if (g < 4) exp_lo += (int32_t) got_q;
                        else       exp_hi += (int32_t) got_q;
                    }
                }
                uint16_t ref_d = 0, ref_s = 0;
                memcpy(&ref_d, q80 + 1024, 2);
                memcpy(&ref_s, q81 + 1152, 2);
                uint32_t exp_ds = ((uint32_t) ref_s << 16) | (uint32_t) ref_d;
                if (cmp[b].ds_f16[sub] != exp_ds) {
                    printf("FAIL [q8_compact ds]: r=%d b=%u sub=%u got=0x%08lx exp=0x%08lx\n",
                           r, (unsigned) b, (unsigned) sub,
                           (unsigned long) cmp[b].ds_f16[sub], (unsigned long) exp_ds);
                    fails++;
                    return fails;
                }
                if (cmp[b].sum_lo16[sub] != exp_lo || cmp[b].sum_hi16[sub] != exp_hi ||
                    cmp[b].sum_x8[sub] != 8 * (exp_lo + exp_hi)) {
                    printf("FAIL [q8_compact sums]: r=%d b=%u sub=%u got=(%ld,%ld,%ld) exp=(%ld,%ld,%ld)\n",
                           r, (unsigned) b, (unsigned) sub,
                           (long) cmp[b].sum_lo16[sub], (long) cmp[b].sum_hi16[sub], (long) cmp[b].sum_x8[sub],
                           (long) exp_lo, (long) exp_hi, (long) (8 * (exp_lo + exp_hi)));
                    fails++;
                    return fails;
                }
            }
            for (int z = 0; z < 16; z++) {
                if (cmp[b].pad[z] != 0u) {
                    printf("FAIL [q8_compact pad]: r=%d b=%u pad[%d]=0x%08lx\n",
                           r, (unsigned) b, z, (unsigned long) cmp[b].pad[z]);
                    fails++;
                    return fails;
                }
            }
        }
    }
    printf("[PARITY] quantize_row_f32_q8_compact_tiled (4 x K=%u): 0 bit diffs vs q8_0/q8_1 tiled\n", (unsigned) MAX_K);
    return fails;
}

static void ref_q80_fp64(uint32_t n, float * dst, const uint8_t * w, const uint8_t * a, uint32_t vr, const float * sz) {
    const uint32_t nt = n / 32u;
    for (uint32_t row = 0; row < vr; row++) {
        double acc = 0.0;
        for (uint32_t kt = 0; kt < nt; kt++) {
            const uint8_t * wt = w + kt * 1152;
            const uint8_t * at = a + kt * 1152;
            const __fp16 * dw = (const __fp16 *) (wt + 1024);
            const __fp16 * da = (const __fp16 *) (at + 1024);
            int32_t isum = 0;
            for (int g = 0; g < 8; g++) {
                const int8_t w0 = (int8_t) wt[(2 * g) * 64 + 2 * row + 0];
                const int8_t w1 = (int8_t) wt[(2 * g) * 64 + 2 * row + 1];
                const int8_t w2 = (int8_t) wt[(2 * g + 1) * 64 + 2 * row + 0];
                const int8_t w3 = (int8_t) wt[(2 * g + 1) * 64 + 2 * row + 1];
                const int8_t * a4 = (const int8_t *) (at + g * 128 + row * 4);
                isum += (int32_t) w0 * a4[0] + (int32_t) w1 * a4[1] + (int32_t) w2 * a4[2] + (int32_t) w3 * a4[3];
            }
            acc += (double) isum * (double) (float) dw[row] * (double) (float) da[0];
        }
        if (sz) acc += (double) sz[row];
        dst[row] = (float) acc;
    }
}

static void fill_sentinel(float buf[4][32]) {
    for (int r = 0; r < 4; r++) {
        for (int i = 0; i < 32; i++) buf[r][i] = 777.0f;
    }
}

static double check_vs_ref(const char * label, float got[4][32], float ref[4][32], uint32_t vr, int max_r, int * fails) {
    double max_rel = 0.0;
    for (int r = 0; r < 4; r++) {
        double rms = 0.0;
        if (r < max_r) {
            for (uint32_t i = 0; i < vr; i++) {
                rms += (double) ref[r][i] * (double) ref[r][i];
            }
            rms = sqrt(rms / (double) vr) + 1e-6;
        }
        for (uint32_t i = 0; i < vr; i++) {
            if (isnan(got[r][i]) || isinf(got[r][i])) {
                printf("FAIL [%s]: non-finite at r=%d i=%u got=%g\n",
                       label, r, (unsigned) i, (double) got[r][i]);
                (*fails)++;
                return INFINITY;
            }
            if (r < max_r) {
                if (isnan(ref[r][i])) {
                    printf("FAIL [%s]: non-finite ref at r=%d i=%u\n", label, r, (unsigned) i);
                    (*fails)++;
                    return INFINITY;
                }
                double rel = fabs((double) got[r][i] - (double) ref[r][i]) / rms;
                if (rel > max_rel) max_rel = rel;
                if (rel > 1e-4) {
                    printf("FAIL [%s]: r=%d i=%u got=%.6f ref=%.6f rel_rms=%.3e\n",
                           label, r, (unsigned) i, got[r][i], ref[r][i], rel);
                    (*fails)++;
                }
            }
        }
        for (uint32_t i = vr; i < 32; i++) {
            if (got[r][i] != 777.0f) {
                printf("FAIL [%s]: tail overwrite r=%d i=%u got=%g\n", label, r, (unsigned) i, got[r][i]);
                (*fails)++;
            }
        }
    }
    return max_rel;
}

static int check_bit_exact(const char * label, float a[4][32], float b[4][32], int * fails) {
    int diffs = 0;
    for (int r = 0; r < 4; r++) {
        if (memcmp(a[r], b[r], 32 * sizeof(float)) != 0) {
            diffs++;
            for (int i = 0; i < 32; i++) {
                uint32_t ba, bb;
                memcpy(&ba, &a[r][i], 4);
                memcpy(&bb, &b[r][i], 4);
                if (ba != bb) {
                    printf("FAIL [%s]: bitdiff r=%d i=%d a=%.7g (0x%08lx) b=%.7g (0x%08lx)\n",
                           label, r, i, a[r][i], (unsigned long) ba, b[r][i], (unsigned long) bb);
                    (*fails)++;
                    break;
                }
            }
        }
    }
    return diffs;
}

static int verify_all(void) {
    const struct { uint32_t k; uint32_t vr; int sz_mode; } cases[] = {
        {   0u, 32u, 0 }, {   0u, 17u, 1 },
        {  32u,  1u, 0 }, {  32u, 17u, 1 }, {  32u, 32u, 2 },
        {  64u, 17u, 0 }, {  96u, 32u, 1 }, { 128u, 32u, 2 }, { 160u, 17u, 1 },
        { 256u,  1u, 1 }, { 256u, 17u, 0 }, { 256u, 32u, 2 },
        { 512u, 17u, 0 }, { 512u, 32u, 1 }, { 512u, 32u, 2 },
        {2048u, 32u, 0 }, {2048u, 17u, 1 }, {2048u, 32u, 2 },
    };
    const int n_cases = (int) (sizeof(cases) / sizeof(cases[0]));
    int fails = 0;
    double mr_fp64 = 0.0, mr_leg = 0.0;
    int bd12 = 0, bd14 = 0;

    for (int ci = 0; ci < n_cases; ci++) {
        volatile uint32_t k_arg = cases[ci].k;
        const uint32_t vr = cases[ci].vr;
        const int m = cases[ci].sz_mode; // 0=NULL, 1=all, 2=mixed (0,1,0,1)
        const float * sz[4] = {
            (m == 1) ? g_bias[0] : NULL,
            (m >= 1) ? g_bias[1] : NULL,
            (m == 1) ? g_bias[2] : NULL,
            (m >= 1) ? g_bias[3] : NULL,
        };

        fill_sentinel(g_ref); fill_sentinel(g_leg1);
        fill_sentinel(g_out1); fill_sentinel(g_out2); fill_sentinel(g_out4);

        const int ref_r = (k_arg <= 512u) ? 4 : 1;
        for (int r = 0; r < ref_r; r++) {
            ref_q80_fp64(k_arg, g_ref[r], g_w_q80, g_act_q80[r], vr, sz[r]);
        }
        for (int r = 0; r < 4; r++) {
            g_fn_leg1(k_arg, g_leg1[r], g_w_q80, g_act_q80[r], vr, sz[r]);
            g_fn_opt1(k_arg, g_out1[r], g_w_q80, g_act_cmp[r], vr, sz[r]);
        }
        g_fn_opt2(k_arg, g_out2[0], g_out2[1], g_w_q80, g_act_cmp[0], g_act_cmp[1], vr, sz[0], sz[1]);
        g_fn_opt2(k_arg, g_out2[2], g_out2[3], g_w_q80, g_act_cmp[2], g_act_cmp[3], vr, sz[2], sz[3]);
        g_fn_opt4(k_arg, g_out4[0], g_out4[1], g_out4[2], g_out4[3], g_w_q80,
                  g_act_cmp[0], g_act_cmp[1], g_act_cmp[2], g_act_cmp[3], vr,
                  sz[0], sz[1], sz[2], sz[3]);

        double e;
        e = check_vs_ref("Q8_0 opt32x1", g_out1, g_ref, vr, ref_r, &fails); if (e > mr_fp64) mr_fp64 = e;
        e = check_vs_ref("Q8_0 opt32x2", g_out2, g_ref, vr, ref_r, &fails); if (e > mr_fp64) mr_fp64 = e;
        e = check_vs_ref("Q8_0 opt32x4", g_out4, g_ref, vr, ref_r, &fails); if (e > mr_fp64) mr_fp64 = e;
        e = check_vs_ref("Q8_0 vs leg1", g_out1, g_leg1, vr, 4, &fails); if (e > mr_leg) mr_leg = e;
        bd12 += check_bit_exact("Q8_0 1v2", g_out1, g_out2, &fails);
        bd14 += check_bit_exact("Q8_0 1v4", g_out1, g_out4, &fails);
    }

    printf("[PARITY] Q8_0 (%d cases): max_rel_rms(FP64)=%.3e | max_rel_rms(vs leg)=%.3e | bit_diff(1v2)=%d (1v4)=%d\n",
           n_cases, mr_fp64, mr_leg, bd12, bd14);
    return fails;
}

static void bench_k(uint32_t k_val) {
    volatile uint32_t k_arg = k_val;
    const int ITERS = 8;
    const double nt = (double) (k_val / 32u);
    uint64_t t0;

    g_fn_leg1(k_arg, g_leg1[0], g_w_q80, g_act_q80[0], 32, NULL);
    t0 = hexagon_sim_read_pcycles();
    for (int i = 0; i < ITERS; i++) g_fn_leg1(k_arg, g_leg1[0], g_w_q80, g_act_q80[0], 32, NULL);
    uint64_t cl1 = (hexagon_sim_read_pcycles() - t0) / ITERS;

    g_fn_leg2(k_arg, g_leg1[0], g_leg1[1], g_w_q80, g_act_q80[0], g_act_q80[1], 32, NULL, NULL);
    t0 = hexagon_sim_read_pcycles();
    for (int i = 0; i < ITERS; i++) g_fn_leg2(k_arg, g_leg1[0], g_leg1[1], g_w_q80, g_act_q80[0], g_act_q80[1], 32, NULL, NULL);
    uint64_t cl2 = (hexagon_sim_read_pcycles() - t0) / ITERS;

    g_fn_opt1(k_arg, g_out1[0], g_w_q80, g_act_cmp[0], 32, NULL);
    t0 = hexagon_sim_read_pcycles();
    for (int i = 0; i < ITERS; i++) g_fn_opt1(k_arg, g_out1[0], g_w_q80, g_act_cmp[0], 32, NULL);
    uint64_t co1 = (hexagon_sim_read_pcycles() - t0) / ITERS;

    g_fn_opt2(k_arg, g_out2[0], g_out2[1], g_w_q80, g_act_cmp[0], g_act_cmp[1], 32, NULL, NULL);
    t0 = hexagon_sim_read_pcycles();
    for (int i = 0; i < ITERS; i++) g_fn_opt2(k_arg, g_out2[0], g_out2[1], g_w_q80, g_act_cmp[0], g_act_cmp[1], 32, NULL, NULL);
    uint64_t co2 = (hexagon_sim_read_pcycles() - t0) / ITERS;

    g_fn_opt4(k_arg, g_out4[0], g_out4[1], g_out4[2], g_out4[3], g_w_q80,
              g_act_cmp[0], g_act_cmp[1], g_act_cmp[2], g_act_cmp[3], 32, NULL, NULL, NULL, NULL);
    t0 = hexagon_sim_read_pcycles();
    for (int i = 0; i < ITERS; i++) {
        g_fn_opt4(k_arg, g_out4[0], g_out4[1], g_out4[2], g_out4[3], g_w_q80,
                  g_act_cmp[0], g_act_cmp[1], g_act_cmp[2], g_act_cmp[3], 32, NULL, NULL, NULL, NULL);
    }
    uint64_t co4 = (hexagon_sim_read_pcycles() - t0) / ITERS;

    g_fn_qleg(g_act_f32[0], g_act_q80[0], k_arg);
    t0 = hexagon_sim_read_pcycles();
    for (int i = 0; i < ITERS; i++) g_fn_qleg(g_act_f32[0], g_act_q80[0], k_arg);
    uint64_t cql = (hexagon_sim_read_pcycles() - t0) / ITERS;

    g_fn_qcmp(g_act_f32[0], g_act_cmp[0], k_arg);
    t0 = hexagon_sim_read_pcycles();
    for (int i = 0; i < ITERS; i++) g_fn_qcmp(g_act_f32[0], g_act_cmp[0], k_arg);
    uint64_t cqc = (hexagon_sim_read_pcycles() - t0) / ITERS;

    printf("[BENCH ] Q8_0 K=%4u: leg32x1=%5.2f/t -> opt32x1=%5.2f/t (%.2fx) | leg32x2=%5.2f/t -> opt32x2=%5.2f/t (%.2fx)\n",
           (unsigned) k_val, cl1 / nt, co1 / nt, (double) cl1 / (double) co1,
           cl2 / nt, co2 / nt, (double) cl2 / (double) co2);
    printf("[BENCH ] Q8_0 K=%4u: opt32x4=%5.2f/t | vs 2x_opt32x2=%.2fx | vs 2x_leg32x2=%.2fx | vs (opt32x2+opt32x1)=%.2fx\n",
           (unsigned) k_val, co4 / nt,
           (double) (2 * co2) / (double) co4,
           (double) (2 * cl2) / (double) co4,
           (double) (co2 + co1) / (double) co4);
    printf("[BENCH ] QUANT K=%4u: q8_0_tiled=%llu cyc -> q8_compact=%llu cyc (%.2fx)\n",
           (unsigned) k_val, (unsigned long long) cql, (unsigned long long) cqc,
           (double) cql / (double) cqc);
}

int main(void) {
    init_data();
    int fails = verify_compact_quantizer();
    fails += verify_all();
    bench_k(512u);
    bench_k(2048u);
    if (fails == 0) {
        printf("PASS: ALL Q8_0 HVX SIM CHECKS PASSED\n");
        return 0;
    }
    printf("FAIL: %d checks failed\n", fails);
    return 1;
}
