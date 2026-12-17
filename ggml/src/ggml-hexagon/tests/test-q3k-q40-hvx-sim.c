// Hexagon v81 cycle & strict numerical parity benchmark for Q3_K compact, Q4_0, and Q2_K HVX kernels.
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

static uint32_t g_rng = 0x2468ACE1u;
static inline uint32_t rng_u32(void) {
    uint32_t x = g_rng;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    g_rng = x;
    return x;
}
static inline float rng_f32(float lo, float hi) {
    return lo + (hi - lo) * ((float)(rng_u32() & 0x00FFFFFFu) / (float)0x01000000u);
}

#define MAX_K 2048
#define MAX_KT (MAX_K / 32)
#define MAX_SB (MAX_K / 256)

static uint8_t g_w_q3k_c[MAX_SB * HTP_Q3K_COMPACT_GROUP_BYTES + 128] __attribute__((aligned(128)));
static uint8_t g_w_q3k_c_shift[2 * HTP_Q3K_COMPACT_GROUP_BYTES + 128] __attribute__((aligned(128)));
static uint8_t g_w_q2k  [MAX_KT * 384] __attribute__((aligned(128)));
static uint8_t g_w_q40  [MAX_KT * 640] __attribute__((aligned(128)));
static float   g_act_f32[4][MAX_K] __attribute__((aligned(128)));
static uint8_t g_act_q80[4][MAX_KT * 1152] __attribute__((aligned(128)));
static uint8_t g_act_q81[4][MAX_KT * 1280] __attribute__((aligned(128)));
static uint8_t g_act_cmp[4][(MAX_K / 128) * HTP_MM_ACT_B128_SIZE_Q8_COMPACT] __attribute__((aligned(128)));
static float   g_bias   [4][32] __attribute__((aligned(128)));
static float   g_out1   [4][32] __attribute__((aligned(128)));
static float   g_out2   [4][32] __attribute__((aligned(128)));
static float   g_out4   [4][32] __attribute__((aligned(128)));
static float   g_ref    [4][32] __attribute__((aligned(128)));

// Exact legacy reference for Q3_K compact (FP16-rounded d*scale + per-tile scale_q6_k_32x1)
static void ref_q3k_compact_32x1(const uint32_t n, float * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const float * restrict sz) {
    const uint8_t * restrict group = vx;
    const HVX_Vector * restrict v_act = vy;
    const HVX_VectorPred first_half = Q6_Q_vsetq_R(64);
    HVX_Vector v_sum_float = Q6_V_vzero();
    for (uint32_t k = 0; k < n; k += 256, group += HTP_Q3K_COMPACT_GROUP_BYTES) {
        HVX_Vector v_d, v_low0, v_low1, v_high;
        q3_k_compact_load_scales(group, first_half, &v_d, &v_low0, &v_low1, &v_high);
        for (int kt = 0; kt < 8; ++kt, v_act += 9) {
            const uint8_t * tile = group + kt * (HTP_Q3K_COMPACT_QUANTS_BYTES / 8);
            const HVX_Vector v_D = q3_k_compact_scales((kt & 2) ? v_low1 : v_low0, v_high, v_d, kt);
            HVX_VectorPair v_sums = accum_q3_k_32x1(hvx_vmemu(tile), hvx_vmemu(tile + 128), hvx_vmemu(tile + 256), v_act);
            v_sum_float = hvx_vec_add_f32_f32(v_sum_float, scale_q6_k_32x1(v_sums, v_D, v_act[8]));
        }
    }
    if (sz) v_sum_float = hvx_vec_add_f32_f32(v_sum_float, hvx_vmemu(sz));
    hvx_vec_store_u(s, valid_rows * sizeof(float), v_sum_float);
}

// Exact legacy reference for Q4_0
static void ref_q40_32x1(const uint32_t n, float * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const float * restrict sz) {
    const uint8_t * tile_ptr = vx;
    const uint8_t * y_q = vy;
    HVX_Vector v_sum_float = Q6_V_vzero();
    HVX_Vector i8 = Q6_Vb_vsplat_R(8);
    uint32_t n_k_tiles = n / 32;
    for (uint32_t kt = 0; kt < n_k_tiles; kt++) {
        const HVX_Vector * vptr = (const HVX_Vector *)(tile_ptr + kt * 640);
        const HVX_Vector * v_act = (const HVX_Vector *)(y_q + kt * 1152);
        HVX_Vector v_sum = Q6_V_vzero();
        HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);
        for (int i = 0; i < 4; i++) {
            HVX_Vector v_lo = Q6_V_vand_VV(vptr[i], mask_h4);
            HVX_Vector v_hi = Q6_Vub_vlsr_VubR(vptr[i], 4);
            HVX_VectorPair v01 = Q6_W_vshuff_VVR(v_hi, v_lo, -1);
            HVX_Vector lo = Q6_V_lo_W(v01), hi = Q6_V_hi_W(v01);
            HVX_Vector w0 = Q6_Vb_vsub_VbVb(Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_valign_VVR(hi, lo, 64), lo, -2)), i8);
            HVX_Vector w1 = Q6_Vb_vsub_VbVb(Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_valign_VVR(lo, hi, 64), hi, -2)), i8);
            v_sum = Q6_Vw_vrmpyacc_VwVbVb(v_sum, w0, v_act[i * 2 + 0]);
            v_sum = Q6_Vw_vrmpyacc_VwVbVb(v_sum, w1, v_act[i * 2 + 1]);
        }
        v_sum_float = hvx_vec_add_f32_f32(v_sum_float, hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(v_sum),
            hvx_vec_mul_f16_f16_to_f32_lower32(vptr[4], v_act[8])));
    }
    if (sz) v_sum_float = hvx_vec_add_f32_f32(v_sum_float, hvx_vmemu(sz));
    hvx_vec_store_u(s, valid_rows * sizeof(float), v_sum_float);
}

static void init_data(void) {
    for (int r = 0; r < 4; ++r) {
        for (int i = 0; i < MAX_K; ++i) g_act_f32[r][i] = rng_f32(-3.0f, 3.0f);
        quantize_row_f32_q8_0_tiled(g_act_f32[r], g_act_q80[r], MAX_K);
        quantize_row_f32_q8_1_s16_tiled(g_act_f32[r], g_act_q81[r], MAX_K);
        quantize_row_f32_q8_compact_tiled(g_act_f32[r], g_act_cmp[r], MAX_K);
        for (int i = 0; i < 32; ++i) g_bias[r][i] = rng_f32(-2.0f, 2.0f);
    }
    for (size_t i = 0; i < sizeof(g_w_q3k_c); ++i) g_w_q3k_c[i] = (uint8_t)rng_u32();
    for (int sb = 0; sb < MAX_SB; ++sb) {
        __fp16 * d = (__fp16 *)(g_w_q3k_c + sb * HTP_Q3K_COMPACT_GROUP_BYTES + HTP_Q3K_COMPACT_QUANTS_BYTES);
        for (int r = 0; r < 32; ++r) d[r] = (__fp16)rng_f32(-0.25f, 0.25f);
    }
    for (size_t i = 0; i < sizeof(g_w_q2k); ++i) g_w_q2k[i] = (uint8_t)rng_u32();
    for (size_t i = 0; i < sizeof(g_w_q40); ++i) g_w_q40[i] = (uint8_t)rng_u32();
    for (int kt = 0; kt < MAX_KT; ++kt) {
        __fp16 * sc = (__fp16 *)(g_w_q40 + kt * 640 + 512);
        for (int r = 0; r < 64; ++r) sc[r] = (__fp16)rng_f32(-0.5f, 0.5f);
    }
}

// Exact FP64 scalar reference for Q3_K compact (no intermediate FP16 truncation of d*scale)
static void ref_q3k_compact_fp64(const uint32_t n, float * s, const void * vx, const void * vy, uint32_t valid_rows, const float * sz) {
    const uint8_t * group = (const uint8_t *)vx;
    const HVX_Vector * v_act = (const HVX_Vector *)vy;
    double acc[32] = {0};
    for (uint32_t sb = 0; sb < n / 256; ++sb, group += HTP_Q3K_COMPACT_GROUP_BYTES) {
        __fp16 d_arr[32];
        memcpy(d_arr, group + HTP_Q3K_COMPACT_QUANTS_BYTES, 64);
        const uint8_t * sc = group + HTP_Q3K_COMPACT_SCALES_OFFSET;
        for (int kt = 0; kt < 8; ++kt, v_act += 9) {
            const uint8_t * tile = group + kt * 384;
            HVX_VectorPair sums = accum_q3_k_32x1(hvx_vmemu(tile), hvx_vmemu(tile + 128), hvx_vmemu(tile + 256), v_act);
            int32_t slo[32] __attribute__((aligned(128))), shi[32] __attribute__((aligned(128)));
            *(HVX_Vector *)slo = Q6_V_lo_W(sums);
            *(HVX_Vector *)shi = Q6_V_hi_W(sums);
            __fp16 da_arr[64] __attribute__((aligned(128)));
            *(HVX_Vector *)da_arr = v_act[8];
            double da = (double)(float)da_arr[0];
            const uint8_t * low = sc + ((kt & 2) ? 128 : 0) + ((kt & 1) ? 64 : 0);
            const uint8_t * hi  = sc + 256 + ((kt & 1) ? 64 : 0);
            for (int r = 0; r < 32; ++r) {
                int s0 = ((kt >= 4 ? (low[r] >> 4) : (low[r] & 15)) | (((hi[r] >> (2 * (kt / 2))) & 3) << 4)) - 32;
                int s1 = ((kt >= 4 ? (low[r + 32] >> 4) : (low[r + 32] & 15)) | (((hi[r + 32] >> (2 * (kt / 2))) & 3) << 4)) - 32;
                acc[r] += (double)(float)d_arr[r] * da * ((double)s0 * (double)slo[r] + (double)s1 * (double)shi[r]);
            }
        }
    }
    for (uint32_t r = 0; r < valid_rows; ++r) {
        s[r] = (float)(acc[r] + (sz ? (double)sz[r] : 0.0));
    }
}

static int verify_parity(void) {
    const uint32_t ks[] = { 256, 512, 2048 };
    int fails = 0;
    double max_rel_q3k_fp64 = 0.0, max_rel_q3k_fp16 = 0.0, max_rel_q40 = 0.0;
    int bd12_q3k = 0, bd14_q3k = 0, bit_diff_q40 = 0;

    for (int ki = 0; ki < 3; ++ki) {
        uint32_t K = ks[ki];
        for (int use_bias = 0; use_bias <= 1; ++use_bias) {
            const float * b0 = use_bias ? g_bias[0] : NULL;
            const float * b1 = use_bias ? g_bias[1] : NULL;
            const float * b2 = use_bias ? g_bias[2] : NULL;
            const float * b3 = use_bias ? g_bias[3] : NULL;

            for (int r = 0; r < 4; ++r) {
                ref_q3k_compact_fp64(K, g_ref[r], g_w_q3k_c, g_act_q80[r], 32, use_bias ? g_bias[r] : NULL);
                tiled_vec_dot_q3_k_compact_32x1(K, g_out1[r], g_w_q3k_c, g_act_q80[r], 32, use_bias ? g_bias[r] : NULL);
            }
            tiled_vec_dot_q3_k_compact_32x2(K, g_out2[0], g_out2[1], g_w_q3k_c, g_act_q80[0], g_act_q80[1], 32, b0, b1);
            tiled_vec_dot_q3_k_compact_32x2(K, g_out2[2], g_out2[3], g_w_q3k_c, g_act_q80[2], g_act_q80[3], 32, b2, b3);
            tiled_vec_dot_q3_k_compact_32x4(K, g_out4[0], g_out4[1], g_out4[2], g_out4[3],
                                            g_w_q3k_c, g_act_q80[0], g_act_q80[1], g_act_q80[2], g_act_q80[3], 32, b0, b1, b2, b3);
            for (int r = 0; r < 4; ++r) {
                if (memcmp(g_out1[r], g_out2[r], 32 * sizeof(float)) != 0) bd12_q3k++;
                if (memcmp(g_out1[r], g_out4[r], 32 * sizeof(float)) != 0) {
                    bd14_q3k++;
                    for (int i = 0; i < 32; ++i) {
                        if (g_out1[r][i] != g_out4[r][i]) {
                            printf("DIFF14 Q3_K K=%lu r=%d i=%d o1=%.6f o4=%.6f fp64=%.6f\n",
                                   (unsigned long)K, r, i, g_out1[r][i], g_out4[r][i], g_ref[r][i]);
                            break;
                        }
                    }
                }
                double rms = 0.0;
                for (int i = 0; i < 32; ++i) rms += (double)g_ref[r][i] * (double)g_ref[r][i];
                rms = sqrt(rms / 32.0) + 1e-6;
                for (int i = 0; i < 32; ++i) {
                    double rel = fabs((double)g_out1[r][i] - (double)g_ref[r][i]) / rms;
                    if (rel > max_rel_q3k_fp64) max_rel_q3k_fp64 = rel;
                    if (rel > 1e-4 || isnan(g_out1[r][i])) {
                        printf("FAIL Q3_K vs FP64 K=%lu r=%d i=%d got=%.6f fp64=%.6f rel_rms=%.3e\n",
                               (unsigned long)K, r, i, g_out1[r][i], g_ref[r][i], rel);
                        fails++;
                    }
                }
            }

            // Q3_K_compact partial valid_rows + odd-64B & unaligned-32B fallback paths
            if (K == 512 && use_bias == 1) {
                const uint32_t vrs[] = { 1, 7, 17 };
                const uint32_t offs[] = { 0, 64, 32 };
                for (int oi = 0; oi < 3; ++oi) {
                    memcpy(g_w_q3k_c_shift + offs[oi], g_w_q3k_c, 2 * HTP_Q3K_COMPACT_GROUP_BYTES);
                    const uint8_t * wx = g_w_q3k_c_shift + offs[oi];
                    for (int vi = 0; vi < 3; ++vi) {
                        uint32_t vr = vrs[vi];
                        for (int r = 0; r < 4; ++r) {
                            for (int j = 0; j < 32; ++j) g_out1[r][j] = g_out2[r][j] = g_out4[r][j] = -999.0f;
                            ref_q3k_compact_fp64(K, g_ref[r], wx, g_act_q80[r], vr, g_bias[r]);
                            tiled_vec_dot_q3_k_compact_32x1(K, g_out1[r], wx, g_act_q80[r], vr, g_bias[r]);
                        }
                        tiled_vec_dot_q3_k_compact_32x2(K, g_out2[0], g_out2[1], wx, g_act_q80[0], g_act_q80[1], vr, b0, b1);
                        tiled_vec_dot_q3_k_compact_32x2(K, g_out2[2], g_out2[3], wx, g_act_q80[2], g_act_q80[3], vr, b2, b3);
                        tiled_vec_dot_q3_k_compact_32x4(K, g_out4[0], g_out4[1], g_out4[2], g_out4[3],
                                                        wx, g_act_q80[0], g_act_q80[1], g_act_q80[2], g_act_q80[3], vr, b0, b1, b2, b3);
                        for (int r = 0; r < 4; ++r) {
                            if (memcmp(g_out1[r], g_out2[r], 32 * sizeof(float)) != 0) bd12_q3k++;
                            if (memcmp(g_out1[r], g_out4[r], 32 * sizeof(float)) != 0) bd14_q3k++;
                            double rms = 0.0;
                            for (uint32_t j = 0; j < vr; ++j) rms += (double)g_ref[r][j] * (double)g_ref[r][j];
                            rms = sqrt(rms / (double)vr) + 1e-6;
                            for (uint32_t j = 0; j < vr; ++j) {
                                double rel = fabs((double)g_out1[r][j] - (double)g_ref[r][j]) / rms;
                                if (rel > max_rel_q3k_fp64) max_rel_q3k_fp64 = rel;
                                if (rel > 1e-4 || isnan(g_out1[r][j])) {
                                    printf("FAIL_PARTIAL off=%lu vr=%lu r=%d j=%lu o1=%f ref=%f\n",
                                           (unsigned long)offs[oi], (unsigned long)vr, r, (unsigned long)j, g_out1[r][j], g_ref[r][j]);
                                    fails++;
                                }
                            }
                            for (uint32_t j = vr; j < 32; ++j) {
                                if (g_out1[r][j] != -999.0f || g_out2[r][j] != -999.0f || g_out4[r][j] != -999.0f) {
                                    printf("FAIL_TAIL off=%lu vr=%lu r=%d j=%lu o1=%f o2=%f o4=%f\n",
                                           (unsigned long)offs[oi], (unsigned long)vr, r, (unsigned long)j, g_out1[r][j], g_out2[r][j], g_out4[r][j]);
                                    fails++;
                                }
                            }
                        }
                    }
                }
            }

            // Q4_0 parity
            for (int r = 0; r < 4; ++r) {
                ref_q40_32x1(K, g_ref[r], g_w_q40, g_act_q80[r], 32, use_bias ? g_bias[r] : NULL);
                tiled_vec_dot_q4_0_32x1(K, g_out1[r], g_w_q40, g_act_cmp[r], 32, use_bias ? g_bias[r] : NULL);
            }
            tiled_vec_dot_q4_0_32x2(K, g_out2[0], g_out2[1], g_w_q40, g_act_cmp[0], g_act_cmp[1], 32, b0, b1);
            tiled_vec_dot_q4_0_32x2(K, g_out2[2], g_out2[3], g_w_q40, g_act_cmp[2], g_act_cmp[3], 32, b2, b3);
            tiled_vec_dot_q4_0_32x4(K, g_out4[0], g_out4[1], g_out4[2], g_out4[3],
                                    g_w_q40, g_act_cmp[0], g_act_cmp[1], g_act_cmp[2], g_act_cmp[3], 32, b0, b1, b2, b3);
            for (int r = 0; r < 4; ++r) {
                if (memcmp(g_out1[r], g_out2[r], 32 * sizeof(float)) != 0 ||
                    memcmp(g_out1[r], g_out4[r], 32 * sizeof(float)) != 0) {
                    bit_diff_q40++;
                }
                for (int i = 0; i < 32; ++i) {
                    double d = fabs((double)g_out1[r][i] - (double)g_ref[r][i]);
                    double rel = d / (fabs((double)g_ref[r][i]) + 1e-3);
                    if (rel > max_rel_q40) max_rel_q40 = rel;
                    if (rel > 1e-4 || isnan(g_out1[r][i])) fails++;
                }
            }
        }
    }
    (void)max_rel_q3k_fp16;
    printf("[PARITY] Q3_K_compact: bd12=%d bd14=%d | max_rel_rms_vs_FP64=%.3e\n", bd12_q3k, bd14_q3k, max_rel_q3k_fp64);
    printf("[PARITY] Q4_0        : 32x1==32x2==32x4 bit_diff=%d | max_rel_vs_legacy=%.3e\n", bit_diff_q40, max_rel_q40);
    if (bd12_q3k != 0 || bd14_q3k != 0 || bit_diff_q40 != 0) fails++;
    return fails;
}

static void bench_k(uint32_t K) {
    const int ITERS = 8;
    const uint32_t nt = K / 32;
    uint64_t t0, t1;

    tiled_vec_dot_q3_k_compact_32x1(K, g_out1[0], g_w_q3k_c, g_act_q80[0], 32, NULL);
    tiled_vec_dot_q3_k_compact_32x2(K, g_out1[0], g_out1[1], g_w_q3k_c, g_act_q80[0], g_act_q80[1], 32, NULL, NULL);
    tiled_vec_dot_q3_k_compact_32x4(K, g_out1[0], g_out1[1], g_out1[2], g_out1[3], g_w_q3k_c, g_act_q80[0], g_act_q80[1], g_act_q80[2], g_act_q80[3], 32, NULL, NULL, NULL, NULL);
    tiled_vec_dot_q2_k_32x1(K, g_out1[0], g_w_q2k, g_act_q81[0], 32, NULL);
    tiled_vec_dot_q2_k_32x2(K, g_out1[0], g_out1[1], g_w_q2k, g_act_q81[0], g_act_q81[1], 32, NULL, NULL);
    tiled_vec_dot_q2_k_32x4(K, g_out1[0], g_out1[1], g_out1[2], g_out1[3], g_w_q2k, g_act_q81[0], g_act_q81[1], g_act_q81[2], g_act_q81[3], 32, NULL, NULL, NULL, NULL);
    tiled_vec_dot_q4_0_32x1(K, g_out1[0], g_w_q40, g_act_cmp[0], 32, NULL);
    tiled_vec_dot_q4_0_32x2(K, g_out1[0], g_out1[1], g_w_q40, g_act_cmp[0], g_act_cmp[1], 32, NULL, NULL);
    tiled_vec_dot_q4_0_32x4(K, g_out1[0], g_out1[1], g_out1[2], g_out1[3], g_w_q40, g_act_cmp[0], g_act_cmp[1], g_act_cmp[2], g_act_cmp[3], 32, NULL, NULL, NULL, NULL);

    t0 = hexagon_sim_read_pcycles(); for (int i=0;i<ITERS;i++) tiled_vec_dot_q3_k_compact_32x1(K, g_out1[0], g_w_q3k_c, g_act_q80[0], 32, NULL); t1 = hexagon_sim_read_pcycles();
    uint64_t c3_1 = (t1 - t0) / ITERS;
    t0 = hexagon_sim_read_pcycles(); for (int i=0;i<ITERS;i++) tiled_vec_dot_q3_k_compact_32x2(K, g_out1[0], g_out1[1], g_w_q3k_c, g_act_q80[0], g_act_q80[1], 32, NULL, NULL); t1 = hexagon_sim_read_pcycles();
    uint64_t c3_2 = (t1 - t0) / ITERS;
    t0 = hexagon_sim_read_pcycles(); for (int i=0;i<ITERS;i++) tiled_vec_dot_q3_k_compact_32x4(K, g_out1[0], g_out1[1], g_out1[2], g_out1[3], g_w_q3k_c, g_act_q80[0], g_act_q80[1], g_act_q80[2], g_act_q80[3], 32, NULL, NULL, NULL, NULL); t1 = hexagon_sim_read_pcycles();
    uint64_t c3_4 = (t1 - t0) / ITERS;

    t0 = hexagon_sim_read_pcycles(); for (int i=0;i<ITERS;i++) tiled_vec_dot_q2_k_32x1(K, g_out1[0], g_w_q2k, g_act_q81[0], 32, NULL); t1 = hexagon_sim_read_pcycles();
    uint64_t c2_1 = (t1 - t0) / ITERS;
    t0 = hexagon_sim_read_pcycles(); for (int i=0;i<ITERS;i++) tiled_vec_dot_q2_k_32x2(K, g_out1[0], g_out1[1], g_w_q2k, g_act_q81[0], g_act_q81[1], 32, NULL, NULL); t1 = hexagon_sim_read_pcycles();
    uint64_t c2_2 = (t1 - t0) / ITERS;
    t0 = hexagon_sim_read_pcycles(); for (int i=0;i<ITERS;i++) tiled_vec_dot_q2_k_32x4(K, g_out1[0], g_out1[1], g_out1[2], g_out1[3], g_w_q2k, g_act_q81[0], g_act_q81[1], g_act_q81[2], g_act_q81[3], 32, NULL, NULL, NULL, NULL); t1 = hexagon_sim_read_pcycles();
    uint64_t c2_4 = (t1 - t0) / ITERS;

    t0 = hexagon_sim_read_pcycles(); for (int i=0;i<ITERS;i++) tiled_vec_dot_q4_0_32x1(K, g_out1[0], g_w_q40, g_act_cmp[0], 32, NULL); t1 = hexagon_sim_read_pcycles();
    uint64_t c4_1 = (t1 - t0) / ITERS;
    t0 = hexagon_sim_read_pcycles(); for (int i=0;i<ITERS;i++) tiled_vec_dot_q4_0_32x2(K, g_out1[0], g_out1[1], g_w_q40, g_act_cmp[0], g_act_cmp[1], 32, NULL, NULL); t1 = hexagon_sim_read_pcycles();
    uint64_t c4_2 = (t1 - t0) / ITERS;
    t0 = hexagon_sim_read_pcycles(); for (int i=0;i<ITERS;i++) tiled_vec_dot_q4_0_32x4(K, g_out1[0], g_out1[1], g_out1[2], g_out1[3], g_w_q40, g_act_cmp[0], g_act_cmp[1], g_act_cmp[2], g_act_cmp[3], 32, NULL, NULL, NULL, NULL); t1 = hexagon_sim_read_pcycles();
    uint64_t c4_4 = (t1 - t0) / ITERS;

    printf("K=%4lu (%2lu tiles):\n", (unsigned long)K, (unsigned long)nt);
    printf("  Q2_K        : 32x1=%5llu (%5.1f/t) | 32x2=%5llu (%5.1f/t) | 32x4=%5llu (%5.1f/t) | 2+1=%5.1f/t\n",
           (unsigned long long)c2_1, (double)c2_1/nt, (unsigned long long)c2_2, (double)c2_2/nt,
           (unsigned long long)c2_4, (double)c2_4/nt, (double)(c2_2+c2_1)/nt);
    printf("  Q3_K_compact: 32x1=%5llu (%5.1f/t) | 32x2=%5llu (%5.1f/t) | 32x4=%5llu (%5.1f/t) | 2+1=%5.1f/t  (vs Q2_K: %.2fx / %.2fx / %.2fx)\n",
           (unsigned long long)c3_1, (double)c3_1/nt, (unsigned long long)c3_2, (double)c3_2/nt,
           (unsigned long long)c3_4, (double)c3_4/nt, (double)(c3_2+c3_1)/nt,
           (double)c3_1/c2_1, (double)c3_2/c2_2, (double)c3_4/c2_4);
    printf("  Q4_0        : 32x1=%5llu (%5.1f/t) | 32x2=%5llu (%5.1f/t) | 32x4=%5llu (%5.1f/t) | 2+1=%5.1f/t  (vs Q2_K: %.2fx / %.2fx / %.2fx)\n",
           (unsigned long long)c4_1, (double)c4_1/nt, (unsigned long long)c4_2, (double)c4_2/nt,
           (unsigned long long)c4_4, (double)c4_4/nt, (double)(c4_2+c4_1)/nt,
           (double)c4_1/c2_1, (double)c4_2/c2_2, (double)c4_4/c2_4);
}

int main(void) {
    init_data();
    int fails = verify_parity();
    bench_k(512);
    bench_k(2048);
    if (fails) {
        printf("FAILED (%d errors)\n", fails);
        return 1;
    }
    printf("PASS: test-q3k-q40-hvx-sim\n");
    return 0;
}
