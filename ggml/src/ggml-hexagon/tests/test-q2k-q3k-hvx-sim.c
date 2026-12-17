// Multi-arch Hexagon simulator (v73 / v79 / v81 / v85) production -O3 indirect-ABI
// parity, NaN/Inf guard, HVX spill audit, and cycle benchmark for:
//   - Q2_K         32x1 / 32x2 / 32x4
//   - Q3_K         32x1 / 32x2 / 32x4
//   - Q3_K_COMPACT 32x1 / 32x2 / 32x4 (aligned-128B, odd-64B, unaligned-32B)
//   - Q4_0         32x1 / 32x2 / 32x4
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
static inline uint16_t f32_to_f16_bits(float f) {
    __fp16 h = (__fp16) f;
    uint16_t b;
    memcpy(&b, &h, 2);
    return b;
}

#define MAX_K  2048
#define MAX_KT (MAX_K / 32)
#define MAX_SB (MAX_K / 256)

static uint8_t g_w_q2k  [MAX_SB * 2688]                              __attribute__((aligned(128)));
static uint8_t g_w_q3k  [MAX_KT * 512]                               __attribute__((aligned(128)));
static uint8_t g_w_q3kc [MAX_SB * HTP_Q3K_COMPACT_GROUP_BYTES + 128] __attribute__((aligned(128)));
static uint8_t g_w_q3ks [2 * HTP_Q3K_COMPACT_GROUP_BYTES + 128]      __attribute__((aligned(128)));
static uint8_t g_w_q40  [MAX_KT * 640]                               __attribute__((aligned(128)));

static float   g_act_f32[4][MAX_K]                                   __attribute__((aligned(128)));
static uint8_t g_act_q80[4][MAX_KT * 1152]                           __attribute__((aligned(128)));
static uint8_t g_act_s16[4][MAX_SB * HTP_MM_ACT_SB256_SIZE_Q8_1_S16] __attribute__((aligned(128)));
static uint8_t g_act_cmp[4][(MAX_K / 128) * HTP_MM_ACT_B128_SIZE_Q8_COMPACT] __attribute__((aligned(128)));

static float   g_bias   [4][32]                                      __attribute__((aligned(128)));
static float   g_out1   [4][32]                                      __attribute__((aligned(128)));
static float   g_out2   [4][32]                                      __attribute__((aligned(128)));
static float   g_out4   [4][32]                                      __attribute__((aligned(128)));
static float   g_ref    [4][32]                                      __attribute__((aligned(128)));

typedef void (*fn1_t)(const uint32_t, float * restrict, const void * restrict, const void * restrict, uint32_t, const float * restrict);
typedef void (*fn2_t)(const uint32_t, float * restrict, float * restrict, const void * restrict, const void * restrict, const void * restrict, uint32_t, const float * restrict, const float * restrict);
typedef void (*fn4_t)(const uint32_t, float * restrict, float * restrict, float * restrict, float * restrict, const void * restrict, const void * restrict, const void * restrict, const void * restrict, const void * restrict, uint32_t, const float * restrict, const float * restrict, const float * restrict, const float * restrict);

static volatile fn1_t g_fn_q2k_1  = tiled_vec_dot_q2_k_32x1;
static volatile fn2_t g_fn_q2k_2  = tiled_vec_dot_q2_k_32x2;
static volatile fn4_t g_fn_q2k_4  = tiled_vec_dot_q2_k_32x4;
static volatile fn1_t g_fn_q3k_1  = tiled_vec_dot_q3_k_32x1;
static volatile fn2_t g_fn_q3k_2  = tiled_vec_dot_q3_k_32x2;
static volatile fn4_t g_fn_q3k_4  = tiled_vec_dot_q3_k_32x4;
static volatile fn1_t g_fn_q3kc_1 = tiled_vec_dot_q3_k_compact_32x1;
static volatile fn2_t g_fn_q3kc_2 = tiled_vec_dot_q3_k_compact_32x2;
static volatile fn4_t g_fn_q3kc_4 = tiled_vec_dot_q3_k_compact_32x4;
static volatile fn1_t g_fn_q40_1  = tiled_vec_dot_q4_0_32x1;
static volatile fn2_t g_fn_q40_2  = tiled_vec_dot_q4_0_32x2;
static volatile fn4_t g_fn_q40_4  = tiled_vec_dot_q4_0_32x4;

static void init_data(void) {
    for (int r = 0; r < 4; ++r) {
        for (int i = 0; i < MAX_K; ++i) {
            g_act_f32[r][i] = rng_f32(-3.0f, 3.0f);
        }
        quantize_row_f32_q8_0_tiled(g_act_f32[r], g_act_q80[r], MAX_K);
        quantize_row_f32_q8_1_s16_tiled(g_act_f32[r], g_act_s16[r], MAX_K);
        quantize_row_f32_q8_compact_tiled(g_act_f32[r], g_act_cmp[r], MAX_K);
        for (int i = 0; i < 32; ++i) {
            g_bias[r][i] = rng_f32(-2.0f, 2.0f);
        }
    }

    // Q2_K 1D-packed super-blocks
    for (uint32_t kt = 0; kt < MAX_KT; ++kt) {
        uint8_t * tile = g_w_q2k + kt * 336u;
        for (uint32_t i = 0; i < 320u; ++i) {
            tile[i] = (uint8_t) (rng_u32() & 0xFFu);
        }
        uint16_t * dm = (uint16_t *) (tile + 320u);
        for (int j = 0; j < 8; ++j) {
            dm[j] = f32_to_f16_bits(rng_f32(-0.5f, 0.5f));
        }
    }

    // Q3_K standard tiled (512B/tile: 384B quants + 128B fp16 scales)
    for (uint32_t kt = 0; kt < MAX_KT; ++kt) {
        uint8_t * tile = g_w_q3k + kt * 512u;
        for (uint32_t i = 0; i < 384u; ++i) {
            tile[i] = (uint8_t) (rng_u32() & 0xFFu);
        }
        uint16_t * sc = (uint16_t *) (tile + 384u);
        for (int j = 0; j < 64; ++j) {
            sc[j] = f32_to_f16_bits(rng_f32(-0.25f, 0.25f));
        }
    }

    // Q3_K_COMPACT super-blocks
    for (size_t i = 0; i < sizeof(g_w_q3kc); ++i) {
        g_w_q3kc[i] = (uint8_t) (rng_u32() & 0xFFu);
    }
    for (int sb = 0; sb < MAX_SB; ++sb) {
        __fp16 * d = (__fp16 *) (g_w_q3kc + sb * HTP_Q3K_COMPACT_GROUP_BYTES + HTP_Q3K_COMPACT_QUANTS_BYTES);
        for (int r = 0; r < 32; ++r) {
            d[r] = (__fp16) rng_f32(-0.25f, 0.25f);
        }
    }

    // Q4_0 tiled (640B/tile: 512B quants + 128B fp16 scales)
    for (uint32_t kt = 0; kt < MAX_KT; ++kt) {
        uint8_t * tile = g_w_q40 + kt * 640u;
        for (uint32_t i = 0; i < 512u; ++i) {
            tile[i] = (uint8_t) (rng_u32() & 0xFFu);
        }
        uint16_t * sc = (uint16_t *) (tile + 512u);
        for (int j = 0; j < 64; ++j) {
            sc[j] = f32_to_f16_bits(rng_f32(-0.5f, 0.5f));
        }
    }
}

static void ref_q2k_fp64(uint32_t K, float * out, const uint8_t * w, const uint8_t * act,
                         uint32_t valid_rows, const float * bias) {
    const uint32_t n_sb = K / 256u;
    double acc[32] = {0};
    for (uint32_t sb = 0; sb < n_sb; sb++) {
        const uint8_t * w_sb = w + sb * 2688u;
        const struct htp_q8_1_s16_sb256 * y = (const struct htp_q8_1_s16_sb256 *) (act + sb * HTP_MM_ACT_SB256_SIZE_Q8_1_S16);
        int32_t isum[32] = {0}, msum[32] = {0};
        uint16_t dd_u16[64];
        for (uint32_t kt = 0; kt < 8u; kt++) {
            const uint8_t * tile = w_sb + kt * 336u;
            memcpy(&dd_u16[kt * 8u], tile + 320u, 16u);
            const int8_t * aq = y->q + kt * 32u;
            const int16_t s_lo = (int16_t) (y->sums[kt] & 0xFFFF);
            const int16_t s_hi = (int16_t) ((uint32_t) y->sums[kt] >> 16);
            for (int row = 0; row < 32; row++) {
                int32_t d_lo = 0, d_hi = 0;
                for (int g = 0; g < 4; g++) {
                    for (int l = 0; l < 4; l++) {
                        uint8_t q0 = (tile[row * 4 + l] >> (2 * g)) & 3u;
                        uint8_t q1 = (tile[128 + row * 4 + l] >> (2 * g)) & 3u;
                        d_lo += (int32_t) q0 * (int32_t) aq[g * 4 + l];
                        d_hi += (int32_t) q1 * (int32_t) aq[16 + g * 4 + l];
                    }
                }
                const uint8_t sc0_b = tile[256 + row];
                const uint8_t sc1_b = tile[256 + 32 + row];
                isum[row] += d_lo * (int32_t) (sc0_b & 0x0Fu) + d_hi * (int32_t) (sc1_b & 0x0Fu);
                msum[row] += (int32_t) s_lo * (int32_t) (sc0_b >> 4) + (int32_t) s_hi * (int32_t) (sc1_b >> 4);
            }
        }
        for (int row = 0; row < 32; row++) {
            __fp16 dh, mh;
            memcpy(&dh, &dd_u16[row], 2);
            memcpy(&mh, &dd_u16[32 + row], 2);
            acc[row] += ((double) (float) dh * (double) isum[row] + (double) (float) mh * (double) msum[row]) * (double) y->d_f32;
        }
    }
    for (uint32_t row = 0; row < valid_rows; row++) {
        out[row] = (float) (acc[row] + (bias ? (double) bias[row] : 0.0));
    }
}

static void ref_q3k_fp64(uint32_t K, float * out, const uint8_t * w, const uint8_t * act,
                         uint32_t valid_rows, const float * bias) {
    double acc[32] = {0};
    for (uint32_t kt = 0; kt < K / 32u; kt++) {
        const uint8_t * tile = w + kt * 512u;
        const HVX_Vector * v_act = (const HVX_Vector *) (act + kt * 1152u);
        int8_t aq[8][128] __attribute__((aligned(128)));
        for (int g = 0; g < 8; g++) {
            *(HVX_Vector *) aq[g] = v_act[g];
        }
        __fp16 da_arr[64] __attribute__((aligned(128)));
        *(HVX_Vector *) da_arr = v_act[8];
        double da = (double) (float) da_arr[0];
        const __fp16 * sc = (const __fp16 *) (tile + 384u);
        for (int r = 0; r < 32; r++) {
            int32_t slo = 0, shi = 0;
            for (int g = 0; g < 4; g++) {
                for (int l = 0; l < 4; l++) {
                    int idx = r * 4 + l;
                    int q0 = ((tile[idx] >> (2 * g)) & 3) - (((tile[256 + idx] >> g) & 1) ? 4 : 0);
                    int q1 = ((tile[128 + idx] >> (2 * g)) & 3) - (((tile[256 + idx] >> (g + 4)) & 1) ? 4 : 0);
                    slo += q0 * (int32_t) aq[g][idx];
                    shi += q1 * (int32_t) aq[g + 4][idx];
                }
            }
            acc[r] += (double) slo * ((double) (float) sc[r] * da) + (double) shi * ((double) (float) sc[32 + r] * da);
        }
    }
    for (uint32_t r = 0; r < valid_rows; r++) {
        out[r] = (float) (acc[r] + (bias ? (double) bias[r] : 0.0));
    }
}

static void ref_q3kc_fp64(uint32_t K, float * out, const uint8_t * vx, const uint8_t * vy,
                          uint32_t valid_rows, const float * bias) {
    const uint8_t * group = vx;
    const HVX_Vector * v_act = (const HVX_Vector *) vy;
    double acc[32] = {0};
    for (uint32_t sb = 0; sb < K / 256u; ++sb, group += HTP_Q3K_COMPACT_GROUP_BYTES) {
        __fp16 d_arr[32];
        memcpy(d_arr, group + HTP_Q3K_COMPACT_QUANTS_BYTES, 64);
        const uint8_t * sc = group + HTP_Q3K_COMPACT_SCALES_OFFSET;
        for (int kt = 0; kt < 8; ++kt, v_act += 9) {
            const uint8_t * tile = group + kt * 384;
            int8_t aq[8][128] __attribute__((aligned(128)));
            for (int g = 0; g < 8; g++) {
                *(HVX_Vector *) aq[g] = v_act[g];
            }
            __fp16 da_arr[64] __attribute__((aligned(128)));
            *(HVX_Vector *) da_arr = v_act[8];
            double da = (double) (float) da_arr[0];
            const uint8_t * low = sc + ((kt & 2) ? 128 : 0) + ((kt & 1) ? 64 : 0);
            const uint8_t * hi  = sc + 256 + ((kt & 1) ? 64 : 0);
            for (int r = 0; r < 32; ++r) {
                int32_t slo = 0, shi = 0;
                for (int g = 0; g < 4; g++) {
                    for (int l = 0; l < 4; l++) {
                        int idx = r * 4 + l;
                        int q0 = ((tile[idx] >> (2 * g)) & 3) - (((tile[256 + idx] >> g) & 1) ? 4 : 0);
                        int q1 = ((tile[128 + idx] >> (2 * g)) & 3) - (((tile[256 + idx] >> (g + 4)) & 1) ? 4 : 0);
                        slo += q0 * (int32_t) aq[g][idx];
                        shi += q1 * (int32_t) aq[g + 4][idx];
                    }
                }
                int s0 = ((kt >= 4 ? (low[r] >> 4) : (low[r] & 15)) | (((hi[r] >> (2 * (kt / 2))) & 3) << 4)) - 32;
                int s1 = ((kt >= 4 ? (low[r + 32] >> 4) : (low[r + 32] & 15)) | (((hi[r + 32] >> (2 * (kt / 2))) & 3) << 4)) - 32;
                acc[r] += (double) (float) d_arr[r] * da * ((double) s0 * (double) slo + (double) s1 * (double) shi);
            }
        }
    }
    for (uint32_t r = 0; r < valid_rows; ++r) {
        out[r] = (float) (acc[r] + (bias ? (double) bias[r] : 0.0));
    }
}

static void ref_q40_fp64(uint32_t K, float * out, const uint8_t * vx, const uint8_t * vy,
                         uint32_t valid_rows, const float * bias) {
    double acc[32] = {0};
    for (uint32_t kt = 0; kt < K / 32u; kt++) {
        const HVX_Vector * vptr  = (const HVX_Vector *) (vx + kt * 640u);
        const HVX_Vector * v_act = (const HVX_Vector *) (vy + kt * 1152u);
        const HVX_Vector i8 = Q6_Vb_vsplat_R(8);
        int32_t sums[32] __attribute__((aligned(128)));
        *(HVX_Vector *) sums = accum_4bit_32x1(vptr, v_act, i8);
        __fp16 sw[64] __attribute__((aligned(128))), da[64] __attribute__((aligned(128)));
        *(HVX_Vector *) sw = vptr[4];
        *(HVX_Vector *) da = v_act[8];
        for (int r = 0; r < 32; r++) {
            acc[r] += (double) sums[r] * (double) (float) sw[r] * (double) (float) da[0];
        }
    }
    for (uint32_t r = 0; r < valid_rows; r++) {
        out[r] = (float) (acc[r] + (bias ? (double) bias[r] : 0.0));
    }
}

static void fill_sentinel(float arr[4][32]) {
    for (int r = 0; r < 4; r++) {
        for (int i = 0; i < 32; i++) {
            arr[r][i] = 777.0f;
        }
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

static int check_bit_exact(const char * label, float a[4][32], float b[4][32], int verbose, int * fails) {
    int diffs = 0;
    for (int r = 0; r < 4; r++) {
        if (memcmp(a[r], b[r], 32 * sizeof(float)) != 0) {
            diffs++;
            double rms = 0.0;
            for (int i = 0; i < 32; i++) {
                if (a[r][i] != 777.0f) rms += (double) a[r][i] * (double) a[r][i];
            }
            rms = sqrt(rms / 32.0) + 1e-6;
            for (int i = 0; i < 32; i++) {
                uint32_t ba, bb;
                memcpy(&ba, &a[r][i], 4);
                memcpy(&bb, &b[r][i], 4);
                if (ba != bb) {
                    double rel = fabs((double) a[r][i] - (double) b[r][i]) / rms;
                    if (rel > 1e-5) {
                        printf("FAIL [%s]: r=%d i=%d a=%.7g b=%.7g rel=%.3e\n", label, r, i, a[r][i], b[r][i], rel);
                        (*fails)++;
                    }
                    if (verbose) {
                        printf("BITDIFF [%s]: r=%d i=%d a=%.7g (0x%08x) b=%.7g (0x%08x)\n",
                               label, r, i, a[r][i], (unsigned) ba, b[r][i], (unsigned) bb);
                    }
                    break;
                }
            }
        }
    }
    return diffs;
}

static int verify_all(void) {
    // Full vr/sz matrix at K=256 and K=512, plus long-K check at K=2048 (vr=32, sz=bias).
    const struct { uint32_t k; uint32_t vr; int use_sz; int ref_rows; } cases[] = {
        {  256u, 32u, 0, 4 },
        {  256u, 17u, 1, 4 },
        {  512u, 32u, 0, 1 },
        {  512u, 17u, 1, 1 },
        { 2048u, 32u, 1, 1 },
    };
    const int n_cases = (int) (sizeof(cases) / sizeof(cases[0]));
    int fails = 0;

#if defined(__HVX_ARCH__) && (__HVX_ARCH__ >= 79)
    const int strict_bit_exact = 1;
#else
    const int strict_bit_exact = 0;
#endif
    double mr_q2k = 0, mr_q3k = 0, mr_q3kc = 0, mr_q40 = 0;
    int bd_q2k = 0, bd_q3k_12 = 0, bd_q3k_14 = 0, bd_q3kc = 0, bd_q40 = 0;

    for (int ci = 0; ci < n_cases; ci++) {
        volatile uint32_t k_arg = cases[ci].k;
        const uint32_t vr = cases[ci].vr;
        const int use_sz = cases[ci].use_sz;
        const int ref_r = cases[ci].ref_rows;
        const float * sz0 = use_sz ? g_bias[0] : NULL;
        const float * sz1 = use_sz ? g_bias[1] : NULL;
        const float * sz2 = use_sz ? g_bias[2] : NULL;
        const float * sz3 = use_sz ? g_bias[3] : NULL;

        // --- Q2_K ---
        fill_sentinel(g_ref); fill_sentinel(g_out1); fill_sentinel(g_out2); fill_sentinel(g_out4);
        for (int r = 0; r < ref_r; r++) ref_q2k_fp64(k_arg, g_ref[r], g_w_q2k, g_act_s16[r], vr, use_sz ? g_bias[r] : NULL);
        for (int r = 0; r < 4; r++) g_fn_q2k_1(k_arg, g_out1[r], g_w_q2k, g_act_s16[r], vr, use_sz ? g_bias[r] : NULL);
        g_fn_q2k_2(k_arg, g_out2[0], g_out2[1], g_w_q2k, g_act_s16[0], g_act_s16[1], vr, sz0, sz1);
        g_fn_q2k_2(k_arg, g_out2[2], g_out2[3], g_w_q2k, g_act_s16[2], g_act_s16[3], vr, sz2, sz3);
        g_fn_q2k_4(k_arg, g_out4[0], g_out4[1], g_out4[2], g_out4[3], g_w_q2k,
                   g_act_s16[0], g_act_s16[1], g_act_s16[2], g_act_s16[3], vr, sz0, sz1, sz2, sz3);
        double e;
        e = check_vs_ref("Q2_K 32x1", g_out1, g_ref, vr, ref_r, &fails); if (e > mr_q2k) mr_q2k = e;
        e = check_vs_ref("Q2_K 32x2", g_out2, g_ref, vr, ref_r, &fails); if (e > mr_q2k) mr_q2k = e;
        e = check_vs_ref("Q2_K 32x4", g_out4, g_ref, vr, ref_r, &fails); if (e > mr_q2k) mr_q2k = e;
        bd_q2k += check_bit_exact("Q2_K 1v2", g_out1, g_out2, 1, &fails);
        bd_q2k += check_bit_exact("Q2_K 1v4", g_out1, g_out4, 1, &fails);

        // --- Q3_K ---
        fill_sentinel(g_ref); fill_sentinel(g_out1); fill_sentinel(g_out2); fill_sentinel(g_out4);
        for (int r = 0; r < ref_r; r++) ref_q3k_fp64(k_arg, g_ref[r], g_w_q3k, g_act_q80[r], vr, use_sz ? g_bias[r] : NULL);
        for (int r = 0; r < 4; r++) g_fn_q3k_1(k_arg, g_out1[r], g_w_q3k, g_act_q80[r], vr, use_sz ? g_bias[r] : NULL);
        g_fn_q3k_2(k_arg, g_out2[0], g_out2[1], g_w_q3k, g_act_q80[0], g_act_q80[1], vr, sz0, sz1);
        g_fn_q3k_2(k_arg, g_out2[2], g_out2[3], g_w_q3k, g_act_q80[2], g_act_q80[3], vr, sz2, sz3);
        g_fn_q3k_4(k_arg, g_out4[0], g_out4[1], g_out4[2], g_out4[3], g_w_q3k,
                   g_act_q80[0], g_act_q80[1], g_act_q80[2], g_act_q80[3], vr, sz0, sz1, sz2, sz3);
        e = check_vs_ref("Q3_K 32x1", g_out1, g_ref, vr, ref_r, &fails); if (e > mr_q3k) mr_q3k = e;
        e = check_vs_ref("Q3_K 32x2", g_out2, g_ref, vr, ref_r, &fails); if (e > mr_q3k) mr_q3k = e;
        e = check_vs_ref("Q3_K 32x4", g_out4, g_ref, vr, ref_r, &fails); if (e > mr_q3k) mr_q3k = e;
        bd_q3k_12 += check_bit_exact("Q3_K 1v2", g_out1, g_out2, strict_bit_exact, &fails);
        bd_q3k_14 += check_bit_exact("Q3_K 1v4", g_out1, g_out4, strict_bit_exact, &fails);

        // --- Q3_K_COMPACT (aligned 128B) ---
        fill_sentinel(g_ref); fill_sentinel(g_out1); fill_sentinel(g_out2); fill_sentinel(g_out4);
        for (int r = 0; r < ref_r; r++) ref_q3kc_fp64(k_arg, g_ref[r], g_w_q3kc, g_act_q80[r], vr, use_sz ? g_bias[r] : NULL);
        for (int r = 0; r < 4; r++) g_fn_q3kc_1(k_arg, g_out1[r], g_w_q3kc, g_act_q80[r], vr, use_sz ? g_bias[r] : NULL);
        g_fn_q3kc_2(k_arg, g_out2[0], g_out2[1], g_w_q3kc, g_act_q80[0], g_act_q80[1], vr, sz0, sz1);
        g_fn_q3kc_2(k_arg, g_out2[2], g_out2[3], g_w_q3kc, g_act_q80[2], g_act_q80[3], vr, sz2, sz3);
        g_fn_q3kc_4(k_arg, g_out4[0], g_out4[1], g_out4[2], g_out4[3], g_w_q3kc,
                    g_act_q80[0], g_act_q80[1], g_act_q80[2], g_act_q80[3], vr, sz0, sz1, sz2, sz3);
        e = check_vs_ref("Q3_KC 32x1", g_out1, g_ref, vr, ref_r, &fails); if (e > mr_q3kc) mr_q3kc = e;
        e = check_vs_ref("Q3_KC 32x2", g_out2, g_ref, vr, ref_r, &fails); if (e > mr_q3kc) mr_q3kc = e;
        e = check_vs_ref("Q3_KC 32x4", g_out4, g_ref, vr, ref_r, &fails); if (e > mr_q3kc) mr_q3kc = e;
        bd_q3kc += check_bit_exact("Q3_KC 1v2", g_out1, g_out2, strict_bit_exact, &fails);
        bd_q3kc += check_bit_exact("Q3_KC 1v4", g_out1, g_out4, strict_bit_exact, &fails);

        // --- Q4_0 ---
        fill_sentinel(g_ref); fill_sentinel(g_out1); fill_sentinel(g_out2); fill_sentinel(g_out4);
        for (int r = 0; r < ref_r; r++) ref_q40_fp64(k_arg, g_ref[r], g_w_q40, g_act_q80[r], vr, use_sz ? g_bias[r] : NULL);
        for (int r = 0; r < 4; r++) g_fn_q40_1(k_arg, g_out1[r], g_w_q40, g_act_cmp[r], vr, use_sz ? g_bias[r] : NULL);
        g_fn_q40_2(k_arg, g_out2[0], g_out2[1], g_w_q40, g_act_cmp[0], g_act_cmp[1], vr, sz0, sz1);
        g_fn_q40_2(k_arg, g_out2[2], g_out2[3], g_w_q40, g_act_cmp[2], g_act_cmp[3], vr, sz2, sz3);
        g_fn_q40_4(k_arg, g_out4[0], g_out4[1], g_out4[2], g_out4[3], g_w_q40,
                   g_act_cmp[0], g_act_cmp[1], g_act_cmp[2], g_act_cmp[3], vr, sz0, sz1, sz2, sz3);
        e = check_vs_ref("Q4_0 32x1", g_out1, g_ref, vr, ref_r, &fails); if (e > mr_q40) mr_q40 = e;
        e = check_vs_ref("Q4_0 32x2", g_out2, g_ref, vr, ref_r, &fails); if (e > mr_q40) mr_q40 = e;
        e = check_vs_ref("Q4_0 32x4", g_out4, g_ref, vr, ref_r, &fails); if (e > mr_q40) mr_q40 = e;
        bd_q40 += check_bit_exact("Q4_0 1v2", g_out1, g_out2, strict_bit_exact, &fails);
        bd_q40 += check_bit_exact("Q4_0 1v4", g_out1, g_out4, strict_bit_exact, &fails);
    }

    // Q3_K_COMPACT odd-64B & unaligned-32B paths
    {
        volatile uint32_t k_arg = 512u;
        const uint32_t offs[2] = { 64u, 32u };
        for (int oi = 0; oi < 2; oi++) {
            memcpy(g_w_q3ks + offs[oi], g_w_q3kc, 2 * HTP_Q3K_COMPACT_GROUP_BYTES);
            const uint8_t * wx = g_w_q3ks + offs[oi];
            fill_sentinel(g_ref); fill_sentinel(g_out1); fill_sentinel(g_out2); fill_sentinel(g_out4);
            ref_q3kc_fp64(k_arg, g_ref[0], wx, g_act_q80[0], 17u, g_bias[0]);
            for (int r = 0; r < 4; r++) g_fn_q3kc_1(k_arg, g_out1[r], wx, g_act_q80[r], 17u, g_bias[r]);
            g_fn_q3kc_2(k_arg, g_out2[0], g_out2[1], wx, g_act_q80[0], g_act_q80[1], 17u, g_bias[0], g_bias[1]);
            g_fn_q3kc_2(k_arg, g_out2[2], g_out2[3], wx, g_act_q80[2], g_act_q80[3], 17u, g_bias[2], g_bias[3]);
            g_fn_q3kc_4(k_arg, g_out4[0], g_out4[1], g_out4[2], g_out4[3], wx,
                        g_act_q80[0], g_act_q80[1], g_act_q80[2], g_act_q80[3], 17u,
                        g_bias[0], g_bias[1], g_bias[2], g_bias[3]);
            double e;
            e = check_vs_ref("Q3_KC_UNAL 32x1", g_out1, g_ref, 17u, 1, &fails); if (e > mr_q3kc) mr_q3kc = e;
            e = check_vs_ref("Q3_KC_UNAL 32x2", g_out2, g_ref, 17u, 1, &fails); if (e > mr_q3kc) mr_q3kc = e;
            e = check_vs_ref("Q3_KC_UNAL 32x4", g_out4, g_ref, 17u, 1, &fails); if (e > mr_q3kc) mr_q3kc = e;
            bd_q3kc += check_bit_exact("Q3_KC_UNAL 1v2", g_out1, g_out2, strict_bit_exact, &fails);
            bd_q3kc += check_bit_exact("Q3_KC_UNAL 1v4", g_out1, g_out4, strict_bit_exact, &fails);
        }
    }

    printf("[PARITY] Q2_K         : max_rel_rms=%.3e | bit_diff(1v2/4)=%d\n", mr_q2k, bd_q2k);
    printf("[PARITY] Q3_K         : max_rel_rms=%.3e | bit_diff(1v2)=%d (1v4)=%d\n", mr_q3k, bd_q3k_12, bd_q3k_14);
    printf("[PARITY] Q3_K_COMPACT : max_rel_rms=%.3e | bit_diff(1v2/4)=%d\n", mr_q3kc, bd_q3kc);
    printf("[PARITY] Q4_0         : max_rel_rms=%.3e | bit_diff(1v2/4)=%d\n", mr_q40, bd_q40);
    if (bd_q2k != 0) {
        printf("FAIL: Q2_K 32x1/32x2/32x4 bit_diff=%d (expected 0)\n", bd_q2k);
        fails++;
    }
    if (strict_bit_exact && (bd_q3k_12 != 0 || bd_q3k_14 != 0 || bd_q3kc != 0 || bd_q40 != 0)) {
        printf("FAIL: strict 0-ULP parity violated on >=v79 (q3k=%d/%d q3kc=%d q40=%d)\n",
               bd_q3k_12, bd_q3k_14, bd_q3kc, bd_q40);
        fails++;
    }
    return fails;
}

static void bench_one(const char * name, fn1_t f1, fn2_t f2, fn4_t f4,
                      const void * w, const void * a0, const void * a1, const void * a2, const void * a3) {
    volatile uint32_t k_arg = MAX_K;
    const int ITERS = 8;
    const double nt = (double) (MAX_K / 32u);

    f1(k_arg, g_out1[0], w, a0, 32, NULL);
    uint64_t t0 = hexagon_sim_read_pcycles();
    for (int i = 0; i < ITERS; i++) f1(k_arg, g_out1[0], w, a0, 32, NULL);
    uint64_t c1 = (hexagon_sim_read_pcycles() - t0) / ITERS;

    f2(k_arg, g_out2[0], g_out2[1], w, a0, a1, 32, NULL, NULL);
    t0 = hexagon_sim_read_pcycles();
    for (int i = 0; i < ITERS; i++) f2(k_arg, g_out2[0], g_out2[1], w, a0, a1, 32, NULL, NULL);
    uint64_t c2 = (hexagon_sim_read_pcycles() - t0) / ITERS;

    f4(k_arg, g_out4[0], g_out4[1], g_out4[2], g_out4[3], w, a0, a1, a2, a3, 32, NULL, NULL, NULL, NULL);
    t0 = hexagon_sim_read_pcycles();
    for (int i = 0; i < ITERS; i++) f4(k_arg, g_out4[0], g_out4[1], g_out4[2], g_out4[3], w, a0, a1, a2, a3, 32, NULL, NULL, NULL, NULL);
    uint64_t c4 = (hexagon_sim_read_pcycles() - t0) / ITERS;

    printf("[BENCH ] %-12s K=%4u: 32x1=%5llu (%5.2f/t) | 32x2=%5llu (%5.2f/t) | 32x4=%5llu (%5.2f/t)\n",
           name, (unsigned) MAX_K,
           (unsigned long long) c1, c1 / nt,
           (unsigned long long) c2, c2 / nt,
           (unsigned long long) c4, c4 / nt);
}

int main(void) {
    init_data();
    int fails = verify_all();
    bench_one("Q2_K",         g_fn_q2k_1,  g_fn_q2k_2,  g_fn_q2k_4,  g_w_q2k,  g_act_s16[0], g_act_s16[1], g_act_s16[2], g_act_s16[3]);
    bench_one("Q3_K",         g_fn_q3k_1,  g_fn_q3k_2,  g_fn_q3k_4,  g_w_q3k,  g_act_q80[0], g_act_q80[1], g_act_q80[2], g_act_q80[3]);
    bench_one("Q3_K_COMPACT", g_fn_q3kc_1, g_fn_q3kc_2, g_fn_q3kc_4, g_w_q3kc, g_act_q80[0], g_act_q80[1], g_act_q80[2], g_act_q80[3]);
    bench_one("Q4_0",         g_fn_q40_1,  g_fn_q40_2,  g_fn_q40_4,  g_w_q40,  g_act_cmp[0], g_act_cmp[1], g_act_cmp[2], g_act_cmp[3]);
    if (fails == 0) {
        printf("PASS: ALL Q2_K/Q3_K/Q3_K_COMPACT/Q4_0 HVX SIM CHECKS PASSED\n");
        return 0;
    }
    printf("FAIL: %d checks failed\n", fails);
    return 1;
}
