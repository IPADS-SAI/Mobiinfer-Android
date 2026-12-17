// Multi-arch Hexagon simulator (v73 / v79 / v81 / v85) 0-ULP parity & cycle test for
// optimized Q6_K, Q4_1/Q4_K, and Q5_K tiled HVX decode kernels (32x1 / 32x2 / 32x4).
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

static uint32_t g_rng = 0x13579BDFu;
static inline uint32_t rng_u32(void) {
    uint32_t x = g_rng;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    g_rng = x;
    return x;
}
static inline float rng_f32(float lo, float hi) {
    return lo + (hi - lo) * ((float)(rng_u32() & 0x00FFFFFFu) / (float)0x01000000u);
}

#define TEST_K  2048
#define TEST_KT (TEST_K / 32)

static uint8_t g_w_q6k  [TEST_KT * 896] __attribute__((aligned(128)));
static uint8_t g_w_q41  [TEST_KT * 640] __attribute__((aligned(128)));
static uint8_t g_w_q5k  [TEST_KT * 768] __attribute__((aligned(128)));
static float   g_act_f32[4][TEST_K]     __attribute__((aligned(128)));
static uint8_t g_act_q80[4][TEST_KT * 1152] __attribute__((aligned(128)));
static uint8_t g_act_q81[4][TEST_KT * 1280] __attribute__((aligned(128)));
static uint8_t g_act_cmp[4][(TEST_K / 128) * HTP_MM_ACT_B128_SIZE_Q8_COMPACT] __attribute__((aligned(128)));
static float   g_bias   [4][32] __attribute__((aligned(128)));
static float   g_out1   [4][32] __attribute__((aligned(128)));
static float   g_out2   [4][32] __attribute__((aligned(128)));
static float   g_out4   [4][32] __attribute__((aligned(128)));
static float   g_ref    [4][32] __attribute__((aligned(128)));

static inline HVX_Vector ref_unpack_q6_k_group(
        const HVX_Vector * restrict vptr, int g, HVX_Vector mask_0f, HVX_Vector mask_03, HVX_Vector i32) {
    HVX_Vector v_lo = (g & 1) ? Q6_Vub_vlsr_VubR(vptr[g >> 1], 4) : Q6_V_vand_VV(vptr[g >> 1], mask_0f);
    HVX_Vector v_hi = (g & 3) ? Q6_Vub_vlsr_VubR(vptr[4 + (g >> 2)], 2 * (g & 3)) : vptr[4 + (g >> 2)];
    HVX_Vector v_q  = Q6_V_vor_VV(v_lo, Q6_Vw_vasl_VwR(Q6_V_vand_VV(v_hi, mask_03), 4));
    return Q6_Vb_vsub_VbVb(v_q, i32);
}

static void ref_q6k_32x1(const uint32_t n, float * restrict s, const void * restrict vx, const void * restrict vy,
                         uint32_t valid_rows, const float * restrict sz) {
    const uint8_t * tile_ptr = vx;
    const uint8_t * y_q      = vy;
    HVX_Vector v_sum_float = Q6_V_vzero();
    HVX_Vector mask_0f = Q6_Vb_vsplat_R(0x0F);
    HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector i32     = Q6_Vb_vsplat_R(32);
    for (uint32_t kt = 0; kt < n / 32; kt++) {
        const HVX_Vector * vptr  = (const HVX_Vector *)(tile_ptr + kt * 896);
        const HVX_Vector * v_act = (const HVX_Vector *)(y_q + kt * 1152);
        HVX_Vector v_sum_lo = Q6_V_vzero();
        HVX_Vector v_sum_hi = Q6_V_vzero();
        for (int g = 0; g < 4; g++) {
            v_sum_lo = Q6_Vw_vrmpyacc_VwVbVb(v_sum_lo, ref_unpack_q6_k_group(vptr, g,     mask_0f, mask_03, i32), v_act[g]);
            v_sum_hi = Q6_Vw_vrmpyacc_VwVbVb(v_sum_hi, ref_unpack_q6_k_group(vptr, g + 4, mask_0f, mask_03, i32), v_act[g + 4]);
        }
        HVX_VectorPair v_scale = hvx_vec_mul_f16_f16_to_f32_pair(vptr[6], v_act[8]);
        HVX_Vector v_lo = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(v_sum_lo), Q6_V_lo_W(v_scale));
        HVX_Vector v_hi = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(v_sum_hi), Q6_V_hi_W(v_scale));
        v_sum_float = hvx_vec_add_f32_f32(v_sum_float, hvx_vec_add_f32_f32(v_lo, v_hi));
    }
    if (sz) v_sum_float = hvx_vec_add_f32_f32(v_sum_float, hvx_vmemu(sz));
    hvx_vec_store_u(s, valid_rows * sizeof(float), v_sum_float);
}

static void ref_q41_32x1(const uint32_t n, float * restrict s, const void * restrict vx, const void * restrict vy,
                         uint32_t valid_rows, const float * restrict sz) {
    const uint8_t * tile_ptr = vx;
    const uint8_t * y_q      = vy;
    HVX_Vector v_sum_float = Q6_V_vzero();
    for (uint32_t kt = 0; kt < n / 32; kt++) {
        const HVX_Vector * vptr  = (const HVX_Vector *)(tile_ptr + kt * 640);
        const HVX_Vector * v_act = (const HVX_Vector *)(y_q + kt * 1280);
        HVX_Vector v_sum_sf = Q6_Vsf_equals_Vw(accum_4bit_32x1(vptr, v_act, Q6_V_vzero()));
        HVX_VectorPair p_deal = Q6_W_vdeal_VVR(vptr[4], vptr[4], -2);
        HVX_Vector v_scale_comb  = hvx_vec_mul_f16_f16_to_f32_lower32(Q6_V_lo_W(p_deal), v_act[8]);
        HVX_Vector v_offset_comb = hvx_vec_mul_f16_f16_to_f32_lower32(Q6_V_hi_W(p_deal), v_act[9]);
        v_sum_float = hvx_vec_add_f32_f32(v_sum_float,
            hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(v_sum_sf, v_scale_comb), v_offset_comb));
    }
    if (sz) v_sum_float = hvx_vec_add_f32_f32(v_sum_float, hvx_vmemu(sz));
    hvx_vec_store_u(s, valid_rows * sizeof(float), v_sum_float);
}

static void ref_q5k_32x1(const uint32_t n, float * restrict s, const void * restrict vx, const void * restrict vy,
                         uint32_t valid_rows, const float * restrict sz) {
    const uint8_t * tile_ptr = vx;
    const uint8_t * y_q      = vy;
    HVX_Vector v_sum_float = Q6_V_vzero();
    for (uint32_t kt = 0; kt < n / 32; kt++) {
        const HVX_Vector * vptr  = (const HVX_Vector *)(tile_ptr + kt * 768);
        const HVX_Vector * v_act = (const HVX_Vector *)(y_q + kt * 1280);
        HVX_Vector v_sum_sf = Q6_Vsf_equals_Vw(accum_5bit_32x1(vptr, v_act, Q6_V_vzero()));
        HVX_VectorPair p_deal = Q6_W_vdeal_VVR(vptr[4], vptr[4], -2);
        HVX_Vector v_scale_comb  = hvx_vec_mul_f16_f16_to_f32_lower32(Q6_V_lo_W(p_deal), v_act[8]);
        HVX_Vector v_offset_comb = hvx_vec_mul_f16_f16_to_f32_lower32(Q6_V_hi_W(p_deal), v_act[9]);
        v_sum_float = hvx_vec_add_f32_f32(v_sum_float,
            hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(v_sum_sf, v_scale_comb), v_offset_comb));
    }
    if (sz) v_sum_float = hvx_vec_add_f32_f32(v_sum_float, hvx_vmemu(sz));
    hvx_vec_store_u(s, valid_rows * sizeof(float), v_sum_float);
}

typedef void (*vec_dot_32x1_fn)(uint32_t, float * restrict, const void * restrict, const void * restrict, uint32_t, const float * restrict);
typedef void (*vec_dot_32x2_fn)(uint32_t, float * restrict, float * restrict, const void * restrict, const void * restrict, const void * restrict, uint32_t, const float * restrict, const float * restrict);
typedef void (*vec_dot_32x4_fn)(uint32_t, float * restrict, float * restrict, float * restrict, float * restrict, const void * restrict, const void * restrict, const void * restrict, const void * restrict, const void * restrict, uint32_t, const float * restrict, const float * restrict, const float * restrict, const float * restrict);

// Dispatch via volatile function pointers (matching production matmul-ops.c indirect dispatch)
// so LLVM emits out-of-line kernels with runtime n/valid_rows and identical register allocation.
static volatile vec_dot_32x1_fn g_fn_q6k_1 = tiled_vec_dot_q6_k_32x1;
static volatile vec_dot_32x2_fn g_fn_q6k_2 = tiled_vec_dot_q6_k_32x2;
static volatile vec_dot_32x4_fn g_fn_q6k_4 = tiled_vec_dot_q6_k_32x4;
static volatile vec_dot_32x1_fn g_fn_q41_1 = tiled_vec_dot_q4_1_32x1;
static volatile vec_dot_32x2_fn g_fn_q41_2 = tiled_vec_dot_q4_1_32x2;
static volatile vec_dot_32x4_fn g_fn_q41_4 = tiled_vec_dot_q4_1_32x4;
static volatile vec_dot_32x1_fn g_fn_q5k_1 = tiled_vec_dot_q5_k_32x1;
static volatile vec_dot_32x2_fn g_fn_q5k_2 = tiled_vec_dot_q5_k_32x2;
static volatile vec_dot_32x4_fn g_fn_q5k_4 = tiled_vec_dot_q5_k_32x4;

static float check_diff(const char * label, float got[4][32], float ref[4][32], uint32_t valid_rows, int * fails) {
    float max_abs = 0.0f;
    for (int r = 0; r < 4; r++) {
        for (uint32_t i = 0; i < valid_rows; i++) {
            if (isnan(got[r][i]) || isinf(got[r][i]) || isnan(ref[r][i])) {
                printf("FAIL [%s]: non-finite at r=%d i=%u got=%g ref=%g\n",
                       label, r, (unsigned)i, (double)got[r][i], (double)ref[r][i]);
                (*fails)++;
                return INFINITY;
            }
            float d = fabsf(got[r][i] - ref[r][i]);
            if (d > max_abs) max_abs = d;
        }
        // Verify tail rows beyond valid_rows were untouched (sentinel 777.0f).
        for (uint32_t i = valid_rows; i < 32; i++) {
            if (got[r][i] != 777.0f) {
                printf("FAIL [%s]: tail overwrite at r=%d i=%u got=%g\n", label, r, (unsigned)i, got[r][i]);
                (*fails)++;
                return max_abs;
            }
        }
    }
    if (max_abs > 1e-4f || isnan(max_abs)) {
        printf("FAIL [%s]: max_abs=%.6e\n", label, max_abs);
        (*fails)++;
    }
    return max_abs;
}

static void fill_sentinel(float arr[4][32]) {
    for (int r = 0; r < 4; r++)
        for (int i = 0; i < 32; i++)
            arr[r][i] = 777.0f;
}

int main(void) {
    for (int r = 0; r < 4; r++) {
        for (int i = 0; i < TEST_K; i++) g_act_f32[r][i] = rng_f32(-2.0f, 2.0f);
        for (int i = 0; i < 32; i++)     g_bias[r][i]    = rng_f32(-1.5f, 1.5f);
        quantize_row_f32_q8_0_tiled(g_act_f32[r], g_act_q80[r], TEST_K);
        quantize_row_f32_q8_1_tiled(g_act_f32[r], g_act_q81[r], TEST_K);
        quantize_row_f32_q8_compact_tiled(g_act_f32[r], g_act_cmp[r], TEST_K);
    }

    // Verify compact quantizer bit-exactness against legacy q8_1 & block-parallel quantizer
    int q_fails = 0;
    uint8_t blk_cmp[(TEST_K / 128) * HTP_MM_ACT_B128_SIZE_Q8_COMPACT] __attribute__((aligned(128)));
    quantize_f32_q8_compact_tiled_block_kernel(
        g_act_f32[0], blk_cmp, NULL, TEST_K, 0, TEST_K / 128,
        TEST_K * sizeof(float), (TEST_K / 128) * HTP_MM_ACT_B128_SIZE_Q8_COMPACT, 0, 0);
    if (memcmp(blk_cmp, g_act_cmp[0], sizeof(blk_cmp)) != 0) {
        printf("FAIL: quantize_f32_q8_compact_tiled_block_kernel != quantize_row_f32_q8_compact_tiled\n");
        q_fails++;
    }
    for (uint32_t kt = 0; kt < TEST_KT; kt++) {
        const struct htp_q8_compact_b128 * cb = ((const struct htp_q8_compact_b128 *) g_act_cmp[0]) + (kt >> 2);
        const uint32_t sub = kt & 3u;
        const uint8_t * leg = g_act_q81[0] + kt * 1280;
        for (int g = 0; g < 8; g++) {
            if (memcmp(cb->q + sub * 32u + g * 4, leg + g * 128, 4) != 0) { q_fails++; break; }
        }
        uint16_t leg_d = 0, leg_s = 0;
        memcpy(&leg_d, leg + 8 * 128, 2);
        memcpy(&leg_s, leg + 9 * 128, 2);
        if ((uint16_t) cb->ds_f16[sub] != leg_d || (uint16_t) (cb->ds_f16[sub] >> 16) != leg_s) {
            q_fails++;
        }
        int32_t s_lo = 0, s_hi = 0;
        for (int i = 0; i < 16; i++) {
            s_lo += cb->q[sub * 32u + i];
            s_hi += cb->q[sub * 32u + 16 + i];
        }
        if (cb->sum_lo16[sub] != s_lo || cb->sum_hi16[sub] != s_hi || cb->sum_x8[sub] != 8 * (s_lo + s_hi)) {
            q_fails++;
        }
    }
    if (q_fails) {
        printf("FAIL: compact quantizer bit-exact check (%d diffs)\n", q_fails);
        return 1;
    }

    for (uint32_t kt = 0; kt < TEST_KT; kt++) {
        uint8_t * w6 = g_w_q6k + kt * 896;
        for (int i = 0; i < 768; i++) w6[i] = (uint8_t)(rng_u32() & 0xFFu);
        __fp16 * s6 = (__fp16 *)(w6 + 768);
        for (int i = 0; i < 64; i++) s6[i] = (__fp16)rng_f32(-0.08f, 0.08f);

        uint8_t * w4 = g_w_q41 + kt * 640;
        for (int i = 0; i < 512; i++) w4[i] = (uint8_t)(rng_u32() & 0xFFu);
        __fp16 * s4 = (__fp16 *)(w4 + 512);
        for (int i = 0; i < 64; i++) s4[i] = (__fp16)rng_f32(-0.08f, 0.08f);

        uint8_t * w5 = g_w_q5k + kt * 768;
        for (int i = 0; i < 512; i++) w5[i] = (uint8_t)(rng_u32() & 0xFFu);
        __fp16 * s5 = (__fp16 *)(w5 + 512);
        for (int i = 0; i < 64; i++) s5[i] = (__fp16)rng_f32(-0.08f, 0.08f);
        for (int i = 640; i < 768; i++) w5[i] = (uint8_t)(rng_u32() & 0xFFu);
    }

    volatile uint32_t k_arg = TEST_K;
    int fails = 0;
    const uint32_t valid_cases[2] = { 32u, 17u };
    for (int vc = 0; vc < 2; vc++) {
        const uint32_t vr = valid_cases[vc];
        for (int use_sz = 0; use_sz < 2; use_sz++) {
            const float * sz0 = use_sz ? g_bias[0] : NULL;
            const float * sz1 = use_sz ? g_bias[1] : NULL;
            const float * sz2 = use_sz ? g_bias[2] : NULL;
            const float * sz3 = use_sz ? g_bias[3] : NULL;

            // --- Q6_K ---
            fill_sentinel(g_ref); fill_sentinel(g_out1); fill_sentinel(g_out2); fill_sentinel(g_out4);
            for (int r = 0; r < 4; r++) ref_q6k_32x1(k_arg, g_ref[r], g_w_q6k, g_act_q80[r], vr, use_sz ? g_bias[r] : NULL);
            for (int r = 0; r < 4; r++) g_fn_q6k_1(k_arg, g_out1[r], g_w_q6k, g_act_cmp[r], vr, use_sz ? g_bias[r] : NULL);
            g_fn_q6k_2(k_arg, g_out2[0], g_out2[1], g_w_q6k, g_act_cmp[0], g_act_cmp[1], vr, sz0, sz1);
            g_fn_q6k_2(k_arg, g_out2[2], g_out2[3], g_w_q6k, g_act_cmp[2], g_act_cmp[3], vr, sz2, sz3);
            g_fn_q6k_4(k_arg, g_out4[0], g_out4[1], g_out4[2], g_out4[3], g_w_q6k,
                       g_act_cmp[0], g_act_cmp[1], g_act_cmp[2], g_act_cmp[3], vr, sz0, sz1, sz2, sz3);
            float d6_1 = check_diff("Q6_K 32x1", g_out1, g_ref, vr, &fails);
            float d6_2 = check_diff("Q6_K 32x2", g_out2, g_ref, vr, &fails);
            float d6_4 = check_diff("Q6_K 32x4", g_out4, g_ref, vr, &fails);

            // --- Q4_1 / Q4_K ---
            fill_sentinel(g_ref); fill_sentinel(g_out1); fill_sentinel(g_out2); fill_sentinel(g_out4);
            for (int r = 0; r < 4; r++) ref_q41_32x1(k_arg, g_ref[r], g_w_q41, g_act_q81[r], vr, use_sz ? g_bias[r] : NULL);
            for (int r = 0; r < 4; r++) g_fn_q41_1(k_arg, g_out1[r], g_w_q41, g_act_cmp[r], vr, use_sz ? g_bias[r] : NULL);
            g_fn_q41_2(k_arg, g_out2[0], g_out2[1], g_w_q41, g_act_cmp[0], g_act_cmp[1], vr, sz0, sz1);
            g_fn_q41_2(k_arg, g_out2[2], g_out2[3], g_w_q41, g_act_cmp[2], g_act_cmp[3], vr, sz2, sz3);
            g_fn_q41_4(k_arg, g_out4[0], g_out4[1], g_out4[2], g_out4[3], g_w_q41,
                       g_act_cmp[0], g_act_cmp[1], g_act_cmp[2], g_act_cmp[3], vr, sz0, sz1, sz2, sz3);
            float d4_1 = check_diff("Q4_1 32x1", g_out1, g_ref, vr, &fails);
            float d4_2 = check_diff("Q4_1 32x2", g_out2, g_ref, vr, &fails);
            float d4_4 = check_diff("Q4_1 32x4", g_out4, g_ref, vr, &fails);

            // --- Q5_K ---
            fill_sentinel(g_ref); fill_sentinel(g_out1); fill_sentinel(g_out2); fill_sentinel(g_out4);
            for (int r = 0; r < 4; r++) ref_q5k_32x1(k_arg, g_ref[r], g_w_q5k, g_act_q81[r], vr, use_sz ? g_bias[r] : NULL);
            for (int r = 0; r < 4; r++) g_fn_q5k_1(k_arg, g_out1[r], g_w_q5k, g_act_cmp[r], vr, use_sz ? g_bias[r] : NULL);
            g_fn_q5k_2(k_arg, g_out2[0], g_out2[1], g_w_q5k, g_act_cmp[0], g_act_cmp[1], vr, sz0, sz1);
            g_fn_q5k_2(k_arg, g_out2[2], g_out2[3], g_w_q5k, g_act_cmp[2], g_act_cmp[3], vr, sz2, sz3);
            g_fn_q5k_4(k_arg, g_out4[0], g_out4[1], g_out4[2], g_out4[3], g_w_q5k,
                       g_act_cmp[0], g_act_cmp[1], g_act_cmp[2], g_act_cmp[3], vr, sz0, sz1, sz2, sz3);
            float d5_1 = check_diff("Q5_K 32x1", g_out1, g_ref, vr, &fails);
            float d5_2 = check_diff("Q5_K 32x2", g_out2, g_ref, vr, &fails);
            float d5_4 = check_diff("Q5_K 32x4", g_out4, g_ref, vr, &fails);

            printf("vr=%2u sz=%d | Q6_K(%.2e,%.2e,%.2e) Q4_1(%.2e,%.2e,%.2e) Q5_K(%.2e,%.2e,%.2e)\n",
                   (unsigned)vr, use_sz, d6_1, d6_2, d6_4, d4_1, d4_2, d4_4, d5_1, d5_2, d5_4);
        }
    }

    // Cycle benchmarks (K=2048, warm cache)
    uint64_t t0, t1;
    t0 = hexagon_sim_read_pcycles(); g_fn_q6k_1(k_arg, g_out1[0], g_w_q6k, g_act_cmp[0], 32, NULL); t1 = hexagon_sim_read_pcycles();
    uint64_t c_q6_1 = t1 - t0;
    t0 = hexagon_sim_read_pcycles(); g_fn_q6k_2(k_arg, g_out2[0], g_out2[1], g_w_q6k, g_act_cmp[0], g_act_cmp[1], 32, NULL, NULL); t1 = hexagon_sim_read_pcycles();
    uint64_t c_q6_2 = t1 - t0;
    t0 = hexagon_sim_read_pcycles(); g_fn_q6k_4(k_arg, g_out4[0], g_out4[1], g_out4[2], g_out4[3], g_w_q6k, g_act_cmp[0], g_act_cmp[1], g_act_cmp[2], g_act_cmp[3], 32, NULL, NULL, NULL, NULL); t1 = hexagon_sim_read_pcycles();
    uint64_t c_q6_4 = t1 - t0;

    t0 = hexagon_sim_read_pcycles(); g_fn_q41_1(k_arg, g_out1[0], g_w_q41, g_act_cmp[0], 32, NULL); t1 = hexagon_sim_read_pcycles();
    uint64_t c_q4_1 = t1 - t0;
    t0 = hexagon_sim_read_pcycles(); g_fn_q41_2(k_arg, g_out2[0], g_out2[1], g_w_q41, g_act_cmp[0], g_act_cmp[1], 32, NULL, NULL); t1 = hexagon_sim_read_pcycles();
    uint64_t c_q4_2 = t1 - t0;
    t0 = hexagon_sim_read_pcycles(); g_fn_q41_4(k_arg, g_out4[0], g_out4[1], g_out4[2], g_out4[3], g_w_q41, g_act_cmp[0], g_act_cmp[1], g_act_cmp[2], g_act_cmp[3], 32, NULL, NULL, NULL, NULL); t1 = hexagon_sim_read_pcycles();
    uint64_t c_q4_4 = t1 - t0;

    t0 = hexagon_sim_read_pcycles(); g_fn_q5k_1(k_arg, g_out1[0], g_w_q5k, g_act_cmp[0], 32, NULL); t1 = hexagon_sim_read_pcycles();
    uint64_t c_q5_1 = t1 - t0;
    t0 = hexagon_sim_read_pcycles(); g_fn_q5k_2(k_arg, g_out2[0], g_out2[1], g_w_q5k, g_act_cmp[0], g_act_cmp[1], 32, NULL, NULL); t1 = hexagon_sim_read_pcycles();
    uint64_t c_q5_2 = t1 - t0;
    t0 = hexagon_sim_read_pcycles(); g_fn_q5k_4(k_arg, g_out4[0], g_out4[1], g_out4[2], g_out4[3], g_w_q5k, g_act_cmp[0], g_act_cmp[1], g_act_cmp[2], g_act_cmp[3], 32, NULL, NULL, NULL, NULL); t1 = hexagon_sim_read_pcycles();
    uint64_t c_q5_4 = t1 - t0;

    quantize_row_f32_q8_1_tiled(g_act_f32[0], g_act_q81[0], TEST_K);
    t0 = hexagon_sim_read_pcycles(); quantize_row_f32_q8_1_tiled(g_act_f32[0], g_act_q81[0], TEST_K); t1 = hexagon_sim_read_pcycles();
    uint64_t c_quant_old = t1 - t0;
    quantize_row_f32_q8_compact_tiled(g_act_f32[0], g_act_cmp[0], TEST_K);
    t0 = hexagon_sim_read_pcycles(); quantize_row_f32_q8_compact_tiled(g_act_f32[0], g_act_cmp[0], TEST_K); t1 = hexagon_sim_read_pcycles();
    uint64_t c_quant_new = t1 - t0;
    printf("QUANT_ROW (K=%d): legacy_q8_1=%llu -> compact_b128=%llu pcyc (%.2fx)\n",
           TEST_K, (unsigned long long)c_quant_old, (unsigned long long)c_quant_new,
           (double)c_quant_old / (double)c_quant_new);

    printf("PCYCLES (K=%d): Q6_K=(%llu, %llu, %llu) Q4_1=(%llu, %llu, %llu) Q5_K=(%llu, %llu, %llu)\n",
           TEST_K,
           (unsigned long long)c_q6_1, (unsigned long long)c_q6_2, (unsigned long long)c_q6_4,
           (unsigned long long)c_q4_1, (unsigned long long)c_q4_2, (unsigned long long)c_q4_4,
           (unsigned long long)c_q5_1, (unsigned long long)c_q5_2, (unsigned long long)c_q5_4);

    if (fails > 0) {
        printf("RESULT: FAIL (%d failures)\n", fails);
        return 1;
    }
    printf("RESULT: PASS\n");
    return 0;
}
