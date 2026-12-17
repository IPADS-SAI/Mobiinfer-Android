// Multi-arch Hexagon simulator parity, guard-sentinel, Before/After timing, and 0-spill ISA audit
// for compact activation quantizers in hvx-mm-kernels-tiled.h:
//   1. quantize_row_f32_q8_compact_tiled / quantize_f32_q8_compact_tiled_block_kernel
//      (FP32 precision vs CPU reference & row-vs-block 0-ULP parity; used by Q3_K, Q4_0, Q4_1, Q4_K, Q5_K, Q6_K, Q8_0)
//   2. quantize_row_f32_q8_1_s16_tiled / quantize_block_f32_q8_1_s16_tiled
//      (0-ULP row-vs-block parity + FP32 accuracy vs CPU reference; used by Q2_K)
// Exercises production code through volatile indirect function pointers with runtime K.

#include <assert.h>
#include <hexagon_sim_timer.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hvx-utils.h"
#include "hvx-arith.h"
#include "hvx-reduce.h"
#include "hvx-copy.h"

#ifndef GGML_COMMON_DECL_C
#define GGML_COMMON_DECL_C
#endif
#include "ggml-common.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "matmul-ops.h"
#include "q3k-compact.h"

static const uint8_t kvalues_iq4nl_lut[128] __attribute__((aligned(128))) = { 0 };
static const uint8_t kvalues_mxfp4_lut[128] __attribute__((aligned(128))) = { 0 };
static const uint8_t expand_x32_e8m0[128]   __attribute__((aligned(128))) = { 0 };

#include "hvx-mm-kernels-tiled.h"

#define MAX_K       4096u
#define GUARD_B     128u
#define SENTINEL_U8 0xA5u

static float   g_src[MAX_K + 64u]                                                     __attribute__((aligned(128)));
static uint8_t g_cmp_base[GUARD_B + (MAX_K / 128u) * HTP_MM_ACT_B128_SIZE_Q8_COMPACT + GUARD_B] __attribute__((aligned(128)));
static uint8_t g_cmp_opt [GUARD_B + (MAX_K / 128u) * HTP_MM_ACT_B128_SIZE_Q8_COMPACT + GUARD_B] __attribute__((aligned(128)));
static uint8_t g_cmp_blk [GUARD_B + (MAX_K / 128u) * HTP_MM_ACT_B128_SIZE_Q8_COMPACT + GUARD_B] __attribute__((aligned(128)));
static uint8_t g_s16_base[GUARD_B + (MAX_K / 256u) * HTP_MM_ACT_SB256_SIZE_Q8_1_S16  + GUARD_B] __attribute__((aligned(128)));
static uint8_t g_s16_opt [GUARD_B + (MAX_K / 256u) * HTP_MM_ACT_SB256_SIZE_Q8_1_S16  + GUARD_B] __attribute__((aligned(128)));
static uint8_t g_s16_blk [GUARD_B + (MAX_K / 256u) * HTP_MM_ACT_SB256_SIZE_Q8_1_S16  + GUARD_B] __attribute__((aligned(128)));

static int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                              \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            g_failures++;                                                                  \
        }                                                                                  \
    } while (0)

static uint32_t g_rng = 0x13579BDFu;
static inline float next_f32(float lo, float hi) {
    uint32_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng = x;
    return lo + ((float) (x & 0x00FFFFFFu) * (1.0f / 16777216.0f)) * (hi - lo);
}

static inline int is_nonfinite_f32(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    return (u & 0x7F800000u) == 0x7F800000u;
}

static inline uint16_t f32_to_f16_bits(float x) {
    __fp16 h = (__fp16) x;
    uint16_t u;
    memcpy(&u, &h, 2);
    return u;
}

static inline float f16_bits_to_f32(uint16_t u) {
    __fp16 h;
    memcpy(&h, &u, 2);
    return (float) h;
}

// ============================================================================
// Verbatim pre-optimization baselines for exact parity & --timing comparison
// ============================================================================

static __attribute__((noinline)) void baseline_quantize_block_f32_q8_compact_tiled(
        float * restrict x, uint8_t * restrict y_block) {
    const HVX_Vector * restrict vx = (const HVX_Vector *) x;
    const HVX_Vector zero          = Q6_V_vzero();
    const HVX_Vector inv127_hf     = Q6_Vh_vsplat_R(0x2008); // 1.0 / 127.0

    const HVX_Vector vmax0_sf  = hvx_vec_reduce_max_f32(hvx_vec_abs_f32(vx[0]));
    const HVX_Vector vmax1_sf  = hvx_vec_reduce_max_f32(hvx_vec_abs_f32(vx[1]));
    HVX_Vector v_vmax_0123     = Q6_V_vmux_QVV(Q6_Q_vsetq_R(4), vmax0_sf, vmax1_sf);
    const HVX_Vector vmax01_hf = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
        Q6_Vqf32_vsub_VsfVsf(vmax1_sf, zero), Q6_Vqf32_vsub_VsfVsf(vmax0_sf, zero))));
    const HVX_Vector vd01_hf   = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vmax01_hf, inv127_hf));
    HVX_Vector vx01_hf = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
        Q6_Vqf32_vsub_VsfVsf(vx[1], zero), Q6_Vqf32_vsub_VsfVsf(vx[0], zero))));
    vx01_hf = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vx01_hf, hvx_vec_inverse_f16(vd01_hf)));
    const HVX_Vector v_i16_01  = hvx_vec_i16_from_hf_rnd_sat(vx01_hf);
    const HVX_Vector v_d01     = Q6_Vh_vshuffe_VhVh(Q6_V_vror_VR(vd01_hf, 64), vd01_hf);

    const HVX_Vector vmax2_sf  = hvx_vec_reduce_max_f32(hvx_vec_abs_f32(vx[2]));
    const HVX_Vector vmax3_sf  = hvx_vec_reduce_max_f32(hvx_vec_abs_f32(vx[3]));
    v_vmax_0123 = Q6_V_vmux_QVV(Q6_Q_vsetq_R(8),  v_vmax_0123, vmax2_sf);
    v_vmax_0123 = Q6_V_vmux_QVV(Q6_Q_vsetq_R(12), v_vmax_0123, vmax3_sf);
    const HVX_Vector vmax23_hf = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
        Q6_Vqf32_vsub_VsfVsf(vmax3_sf, zero), Q6_Vqf32_vsub_VsfVsf(vmax2_sf, zero))));
    const HVX_Vector vd23_hf   = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vmax23_hf, inv127_hf));
    HVX_Vector vx23_hf = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
        Q6_Vqf32_vsub_VsfVsf(vx[3], zero), Q6_Vqf32_vsub_VsfVsf(vx[2], zero))));
    vx23_hf = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vx23_hf, hvx_vec_inverse_f16(vd23_hf)));
    const HVX_Vector v_i16_23  = hvx_vec_i16_from_hf_rnd_sat(vx23_hf);
    const HVX_Vector v_d23     = Q6_Vh_vshuffe_VhVh(Q6_V_vror_VR(vd23_hf, 64), vd23_hf);

    const HVX_Vector v_d0123   = Q6_V_vmux_QVV(Q6_Q_vsetq_R(4), v_d01, Q6_V_vror_VR(v_d23, 124));
    const HVX_Vector vx_i8     = Q6_Vb_vpack_VhVh_sat(v_i16_23, v_i16_01);

    struct htp_q8_compact_b128 * restrict dst = (struct htp_q8_compact_b128 *) y_block;
    hvx_vmem(dst->q) = vx_i8;

    const HVX_Vector ones = Q6_Vb_vsplat_R(1);
    HVX_Vector v_s16 = Q6_Vw_vrmpy_VbVb(vx_i8, ones);
    v_s16 = Q6_Vw_vadd_VwVw(v_s16, Q6_V_vror_VR(v_s16, 4));
    v_s16 = Q6_Vw_vadd_VwVw(v_s16, Q6_V_vror_VR(v_s16, 8));
    const HVX_Vector     t1    = Q6_V_lo_W(Q6_W_vdeal_VVR(v_s16, v_s16, -4));
    const HVX_Vector     t2    = Q6_V_lo_W(Q6_W_vdeal_VVR(t1, t1, -4));
    const HVX_VectorPair vp3   = Q6_W_vdeal_VVR(t2, t2, -4);
    const HVX_Vector     v_lo  = Q6_V_lo_W(vp3);
    const HVX_Vector     v_hi  = Q6_V_hi_W(vp3);
    const HVX_Vector     v_s32 = Q6_Vw_vadd_VwVw(v_lo, v_hi);
    const HVX_Vector     v_x8  = Q6_Vw_vasl_VwR(v_s32, 3);

    const HVX_Vector v_inv127  = hvx_vec_splat_f32(1.0f / 127.0f);
    const HVX_Vector v_off_sf  = hvx_vec_mul_f32_f32(
        hvx_vec_mul_f32_f32(v_vmax_0123, v_inv127), Q6_Vsf_equals_Vw(v_s32));
    const HVX_Vector v_s0123   = hvx_vec_f32_to_f16(v_off_sf, zero);
    const HVX_Vector v_ds      = Q6_V_lo_W(Q6_W_vshuff_VVR(v_s0123, v_d0123, -2));

    HVX_Vector v_meta = Q6_V_vmux_QVV(Q6_Q_vsetq_R(16), v_ds, Q6_V_vror_VR(v_lo, 112));
    v_meta = Q6_V_vmux_QVV(Q6_Q_vsetq_R(32), v_meta, Q6_V_vror_VR(v_hi, 96));
    v_meta = Q6_V_vmux_QVV(Q6_Q_vsetq_R(48), v_meta, Q6_V_vror_VR(v_x8, 80));
    v_meta = Q6_V_vmux_QVV(Q6_Q_vsetq_R(64), v_meta, zero);
    hvx_vmem(dst->ds_f16) = v_meta;
}

static __attribute__((noinline)) void baseline_quantize_row_f32_q8_compact_tiled(
        float * restrict x, uint8_t * restrict y, uint32_t k) {
    const uint32_t qk = HTP_MM_ACT_BLOCK_K;
    const uint32_t nb = (k + qk - 1) / qk;
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (uint32_t i = 0; i < nb; i++) {
        baseline_quantize_block_f32_q8_compact_tiled(x + i * qk, y + i * HTP_MM_ACT_B128_SIZE_Q8_COMPACT);
    }
}

static __attribute__((noinline)) void baseline_quantize_row_f32_q8_1_s16_tiled(
        float * restrict x, uint8_t * restrict y, uint32_t k) {
    const HVX_Vector zero      = Q6_V_vzero();
    const HVX_Vector ones      = Q6_Vb_vsplat_R(1);
    const HVX_Vector inv127_hf = Q6_Vh_vsplat_R(0x2008);

    const uint32_t n_sb = k / 256u;
    for (uint32_t sb = 0; sb < n_sb; sb++) {
        const HVX_Vector * restrict vsb = (const HVX_Vector *) (x + sb * 256u);
        struct htp_q8_1_s16_sb256 * restrict dst =
            (struct htp_q8_1_s16_sb256 *) (y + sb * HTP_MM_ACT_SB256_SIZE_Q8_1_S16);

        HVX_Vector vm = hvx_vec_abs_f32(vsb[0]);
        #pragma unroll
        for (int i = 1; i < 8; i++) {
            vm = Q6_Vsf_vmax_VsfVsf(vm, hvx_vec_abs_f32(vsb[i]));
        }
        HVX_Vector vmax_sf   = hvx_vec_reduce_max_f32(vm);
        HVX_Vector vmax_qf   = Q6_Vqf32_vsub_VsfVsf(vmax_sf, zero);
        HVX_Vector vmax_hf   = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(vmax_qf, vmax_qf)));
        HVX_Vector vd_hf     = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vmax_hf, inv127_hf));
        HVX_Vector vd_inv_hf = hvx_vec_inverse_f16(vd_hf);
        HVX_Vector vd_f32    = Q6_V_lo_W(hvx_vec_f16_to_f32(hvx_vec_repl_f16(vd_hf)));
        hvx_vec_store_u(&dst->d_f32, 96, Q6_V_vmux_QVV(Q6_Q_vsetq_R(4), vd_f32, zero));

#if defined(__clang__)
        #pragma clang loop unroll(disable)
#endif
        for (uint32_t half = 0; half < 2u; half++) {
            const HVX_Vector * restrict vx = vsb + half * 4u;
            HVX_Vector vx0_qf  = Q6_Vqf32_vsub_VsfVsf(vx[0], zero);
            HVX_Vector vx1_qf  = Q6_Vqf32_vsub_VsfVsf(vx[1], zero);
            HVX_Vector vx01_hf = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(vx1_qf, vx0_qf)));
            vx01_hf = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vx01_hf, vd_inv_hf));

            HVX_Vector vx2_qf  = Q6_Vqf32_vsub_VsfVsf(vx[2], zero);
            HVX_Vector vx3_qf  = Q6_Vqf32_vsub_VsfVsf(vx[3], zero);
            HVX_Vector vx23_hf = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(vx3_qf, vx2_qf)));
            vx23_hf = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vx23_hf, vd_inv_hf));

            HVX_Vector vx_i8 = Q6_Vb_vpack_VhVh_sat(hvx_vec_i16_from_hf_rnd_sat(vx23_hf),
                                                    hvx_vec_i16_from_hf_rnd_sat(vx01_hf));
            hvx_vmem(dst->q + half * 128u) = vx_i8;

            HVX_Vector v_sums = Q6_Vw_vrmpy_VbVb(vx_i8, ones);
            v_sums = Q6_Vw_vadd_VwVw(v_sums, Q6_V_vror_VR(v_sums, 4));
            v_sums = Q6_Vw_vadd_VwVw(v_sums, Q6_V_vror_VR(v_sums, 8));
            HVX_Vector v_p = Q6_Vh_vshuffe_VhVh(Q6_V_vror_VR(v_sums, 16), v_sums);
            v_p = Q6_V_lo_W(Q6_W_vdeal_VVR(v_p, v_p, -4));
            v_p = Q6_V_lo_W(Q6_W_vdeal_VVR(v_p, v_p, -4));
            v_p = Q6_V_lo_W(Q6_W_vdeal_VVR(v_p, v_p, -4));
            hvx_vec_store_u(dst->sums + half * 4u, 16, v_p);
        }
    }
}

static __attribute__((noinline)) void call_compact_block_kernel(
        const float * restrict src, uint8_t * restrict dst, uint32_t ne0) {
    const uint32_t nb = ne0 / HTP_MM_ACT_BLOCK_K;
    quantize_f32_q8_compact_tiled_block_kernel(
        src, dst, NULL, ne0, 0, nb,
        (size_t) ne0 * sizeof(float), (size_t) nb * HTP_MM_ACT_B128_SIZE_Q8_COMPACT, 0, 0);
}

static __attribute__((noinline)) void call_s16_block_kernel(
        const float * restrict src, uint8_t * restrict dst, uint32_t ne0) {
    const uint32_t nb = ne0 / HTP_MM_ACT_BLOCK_K;
    quantize_f32_q8_1_s16_tiled_block_kernel(
        src, dst, NULL, ne0, 0, nb,
        (size_t) ne0 * sizeof(float), (size_t) (ne0 / 256u) * HTP_MM_ACT_SB256_SIZE_Q8_1_S16, 0, 0);
}

typedef void (*qrow_fn_t)(float * restrict, uint8_t * restrict, uint32_t);
typedef void (*qblk_fn_t)(const float * restrict, uint8_t * restrict, uint32_t);

static volatile qrow_fn_t g_fn_cmp_base = baseline_quantize_row_f32_q8_compact_tiled;
static volatile qrow_fn_t g_fn_cmp_opt  = quantize_row_f32_q8_compact_tiled;
static volatile qblk_fn_t g_fn_cmp_blk  = call_compact_block_kernel;

static volatile qrow_fn_t g_fn_s16_base = baseline_quantize_row_f32_q8_1_s16_tiled;
static volatile qrow_fn_t g_fn_s16_opt  = quantize_row_f32_q8_1_s16_tiled;
static volatile qblk_fn_t g_fn_s16_blk  = call_s16_block_kernel;

static void check_guards(const uint8_t * buf, size_t nbytes, const char * tag) {
    for (size_t k = 0; k < GUARD_B; ++k) {
        if (buf[k] != SENTINEL_U8) {
            CHECK(false, "%s head guard corrupted at %zu (0x%02x)", tag, k, buf[k]);
            return;
        }
    }
    for (size_t k = GUARD_B + nbytes; k < GUARD_B + nbytes + GUARD_B; ++k) {
        if (buf[k] != SENTINEL_U8) {
            CHECK(false, "%s tail guard corrupted at %zu (0x%02x)", tag, k, buf[k]);
            return;
        }
    }
}

static void verify_compact_vs_cpu(const uint8_t * buf, const float * src, uint32_t k, const char * name) {
    const uint32_t nb = k / 128u;
    double sum_sq = 0.0;
    double cpu_sq = 0.0;
    int max_q_diff = 0;
    int max_d_ulp  = 0;
    for (uint32_t b = 0; b < nb; ++b) {
        const struct htp_q8_compact_b128 * cb =
            (const struct htp_q8_compact_b128 *) (buf + b * HTP_MM_ACT_B128_SIZE_Q8_COMPACT);
        for (int p = 0; p < 64; ++p) {
            if (cb->pad[p] != 0) {
                CHECK(false, "%s compact b=%u pad[%d]=0x%02x != 0", name, (unsigned) b, p, cb->pad[p]);
                break;
            }
        }
        for (uint32_t sub = 0; sub < 4u; ++sub) {
            const float * x = src + (b * 4u + sub) * 32u;
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) {
                float a = fabsf(x[j]);
                if (a > amax) amax = a;
            }
            const float d_cpu = amax / 127.0f;
            const float d_ref = (d_cpu < 7.888609e-31f) ? 0.0f : d_cpu;
            const float id    = (d_ref > 0.0f) ? (1.0f / d_ref) : 0.0f;
            const uint16_t d_opt_h = (uint16_t) cb->ds_f16[sub];
            const uint16_t s_opt_h = (uint16_t) (cb->ds_f16[sub] >> 16);
            const uint16_t d_cpu_h = f32_to_f16_bits(d_ref);
            CHECK((d_opt_h & 0x7C00u) != 0x7C00u, "%s compact non-finite d", name);
            CHECK((s_opt_h & 0x7C00u) != 0x7C00u, "%s compact non-finite s", name);
            int d_ulp = abs((int) d_opt_h - (int) d_cpu_h);
            if (d_ulp > max_d_ulp) max_d_ulp = d_ulp;

            int32_t slo = 0, shi = 0;
            for (int j = 0; j < 16; ++j) {
                slo += cb->q[sub * 32u + j];
                shi += cb->q[sub * 32u + 16 + j];
            }
            CHECK(cb->sum_lo16[sub] == slo && cb->sum_hi16[sub] == shi && cb->sum_x8[sub] == 8 * (slo + shi),
                  "%s compact b=%u sub=%u sum mismatch", name, (unsigned) b, (unsigned) sub);
            const uint16_t s_exp_h = f32_to_f16_bits(d_ref * (float) (slo + shi));
            CHECK(abs((int) s_opt_h - (int) s_exp_h) <= 1,
                  "%s compact b=%u sub=%u s_h=0x%04x exp=0x%04x", name, (unsigned) b, (unsigned) sub, s_opt_h, s_exp_h);

            const float d_deq = f16_bits_to_f32(d_opt_h);
            for (int j = 0; j < 32; ++j) {
                int q_cpu = (int) lroundf(x[j] * id);
                if (q_cpu > 127) q_cpu = 127;
                if (q_cpu < -128) q_cpu = -128;
                if (d_ref > 0.0f) {
                    int qd = abs((int) cb->q[sub * 32u + j] - q_cpu);
                    if (qd > max_q_diff) max_q_diff = qd;
                }
                double e_opt = (double) (d_deq * (float) cb->q[sub * 32u + j]) - (double) x[j];
                double e_cpu = (double) (f16_bits_to_f32(d_cpu_h) * (float) q_cpu) - (double) x[j];
                sum_sq += e_opt * e_opt;
                cpu_sq += e_cpu * e_cpu;
            }
        }
    }
    double rmse_opt = sqrt(sum_sq / (double) k);
    double rmse_cpu = sqrt(cpu_sq / (double) k);
    CHECK(max_d_ulp <= 1, "%s compact max_d_ulp=%d > 1", name, max_d_ulp);
    CHECK(max_q_diff <= 1, "%s compact max_q_diff=%d > 1", name, max_q_diff);
    CHECK(rmse_opt <= rmse_cpu * 1.01 + 1e-6, "%s compact rmse_opt=%.6g > rmse_cpu=%.6g", name, rmse_opt, rmse_cpu);
    printf("  CASE %-14s K=%4u: compact d_ulp=%d q_diff=%d RMSE=%.5g | ",
           name, (unsigned) k, max_d_ulp, max_q_diff, rmse_opt);
}

static void verify_s16_vs_cpu(const uint8_t * buf, const float * src, uint32_t k, const char * name) {
    const uint32_t n_sb = k / 256u;
    double sum_sq = 0.0;
    double cpu_sq = 0.0;
    int max_q_diff = 0;
    for (uint32_t sb = 0; sb < n_sb; ++sb) {
        const struct htp_q8_1_s16_sb256 * b = (const struct htp_q8_1_s16_sb256 *) (buf + sb * HTP_MM_ACT_SB256_SIZE_Q8_1_S16);
        const float * x = src + sb * 256u;
        float amax = 0.0f;
        for (int j = 0; j < 256; ++j) {
            float a = fabsf(x[j]);
            if (a > amax) amax = a;
        }
        const float d_cpu = amax / 127.0f;
        const float d_ref = (d_cpu < 7.888609e-31f) ? 0.0f : d_cpu;
        const float id    = (d_ref > 0.0f) ? (1.0f / d_ref) : 0.0f;
        CHECK(!is_nonfinite_f32(b->d_f32), "%s sb=%u non-finite d_f32", name, (unsigned) sb);
        CHECK(fabsf(b->d_f32 - d_ref) <= fabsf(d_ref) * 1e-6f + 1e-30f,
              "%s sb=%u d_f32=%g ref=%g", name, (unsigned) sb, b->d_f32, d_ref);
        for (int p = 0; p < 92; ++p) {
            if (b->pad[p] != 0) {
                CHECK(false, "%s sb=%u pad[%d]=0x%02x != 0", name, (unsigned) sb, p, b->pad[p]);
                break;
            }
        }
        for (int g = 0; g < 8; ++g) {
            int32_t lo = 0, hi = 0;
            for (int j = 0; j < 16; ++j) {
                lo += b->q[g * 32 + j];
                hi += b->q[g * 32 + 16 + j];
            }
            int32_t exp_pack = (hi << 16) | (lo & 0xFFFF);
            CHECK(b->sums[g] == exp_pack, "%s sb=%u sums[%d]=0x%08x exp=0x%08x",
                  name, (unsigned) sb, g, (unsigned) b->sums[g], (unsigned) exp_pack);
        }
        for (int j = 0; j < 256; ++j) {
            int q_cpu = (int) lroundf(x[j] * id);
            if (q_cpu > 127) q_cpu = 127;
            if (q_cpu < -128) q_cpu = -128;
            if (d_ref > 0.0f) {
                int qd = abs((int) b->q[j] - q_cpu);
                if (qd > max_q_diff) max_q_diff = qd;
            }
            double e_opt = (double) (b->d_f32 * (float) b->q[j]) - (double) x[j];
            double e_cpu = (double) (d_ref * (float) q_cpu) - (double) x[j];
            sum_sq += e_opt * e_opt;
            cpu_sq += e_cpu * e_cpu;
        }
    }
    double rmse_opt = sqrt(sum_sq / (double) k);
    double rmse_cpu = sqrt(cpu_sq / (double) k);
    CHECK(max_q_diff <= 1, "%s s16 max_q_diff=%d > 1", name, max_q_diff);
    CHECK(rmse_opt <= rmse_cpu * 1.01 + 1e-6, "%s s16 rmse_opt=%.6g > rmse_cpu=%.6g", name, rmse_opt, rmse_cpu);
    printf("s16 q_diff=%d RMSE=%.5g (cpu=%.5g)\n", max_q_diff, rmse_opt, rmse_cpu);
}

static void run_case(const char * name, uint32_t k) {
    volatile uint32_t vk = k;
    const size_t cmp_bytes = (size_t) (k / 128u) * HTP_MM_ACT_B128_SIZE_Q8_COMPACT;
    const size_t s16_bytes = (size_t) (k / 256u) * HTP_MM_ACT_SB256_SIZE_Q8_1_S16;

    memset(g_cmp_base, SENTINEL_U8, sizeof(g_cmp_base));
    memset(g_cmp_opt,  SENTINEL_U8, sizeof(g_cmp_opt));
    memset(g_cmp_blk,  SENTINEL_U8, sizeof(g_cmp_blk));
    memset(g_s16_base, SENTINEL_U8, sizeof(g_s16_base));
    memset(g_s16_opt,  SENTINEL_U8, sizeof(g_s16_opt));
    memset(g_s16_blk,  SENTINEL_U8, sizeof(g_s16_blk));

    g_fn_cmp_base(g_src, g_cmp_base + GUARD_B, vk);
    g_fn_cmp_opt (g_src, g_cmp_opt  + GUARD_B, vk);
    g_fn_cmp_blk (g_src, g_cmp_blk  + GUARD_B, vk);

    g_fn_s16_base(g_src, g_s16_base + GUARD_B, vk);
    g_fn_s16_opt (g_src, g_s16_opt  + GUARD_B, vk);
    g_fn_s16_blk (g_src, g_s16_blk  + GUARD_B, vk);

    check_guards(g_cmp_opt, cmp_bytes, "cmp_opt");
    check_guards(g_cmp_blk, cmp_bytes, "cmp_blk");
    check_guards(g_s16_opt, s16_bytes, "s16_opt");
    check_guards(g_s16_blk, s16_bytes, "s16_blk");

    CHECK(memcmp(g_cmp_opt + GUARD_B, g_cmp_blk + GUARD_B, cmp_bytes) == 0,
          "%s: compact block != row (0-ULP required)", name);
    CHECK(memcmp(g_s16_opt + GUARD_B, g_s16_blk + GUARD_B, s16_bytes) == 0,
          "%s: s16 block != row (0-ULP required)", name);

    verify_compact_vs_cpu(g_cmp_opt + GUARD_B, g_src, k, name);
    verify_s16_vs_cpu(g_s16_opt + GUARD_B, g_src, k, name);
}

static void bench_k(uint32_t k, int iters) {
    for (uint32_t i = 0; i < k; ++i) g_src[i] = next_f32(-6.0f, 6.0f);
    volatile uint32_t vk = k;

    g_fn_cmp_base(g_src, g_cmp_base + GUARD_B, vk);
    g_fn_cmp_opt (g_src, g_cmp_opt  + GUARD_B, vk);
    g_fn_s16_base(g_src, g_s16_base + GUARD_B, vk);
    g_fn_s16_opt (g_src, g_s16_opt  + GUARD_B, vk);

    uint64_t t0 = hexagon_sim_read_pcycles();
    for (int it = 0; it < iters; ++it) g_fn_cmp_base(g_src, g_cmp_base + GUARD_B, vk);
    uint64_t c_cmp_base = hexagon_sim_read_pcycles() - t0;

    t0 = hexagon_sim_read_pcycles();
    for (int it = 0; it < iters; ++it) g_fn_cmp_opt(g_src, g_cmp_opt + GUARD_B, vk);
    uint64_t c_cmp_opt = hexagon_sim_read_pcycles() - t0;

    t0 = hexagon_sim_read_pcycles();
    for (int it = 0; it < iters; ++it) g_fn_s16_base(g_src, g_s16_base + GUARD_B, vk);
    uint64_t c_s16_base = hexagon_sim_read_pcycles() - t0;

    t0 = hexagon_sim_read_pcycles();
    for (int it = 0; it < iters; ++it) g_fn_s16_opt(g_src, g_s16_opt + GUARD_B, vk);
    uint64_t c_s16_opt = hexagon_sim_read_pcycles() - t0;

    printf("  BENCH compact K=%4u (x%2d): base=%7llu opt=%7llu (%.3fx)\n",
           (unsigned) k, iters, (unsigned long long) c_cmp_base, (unsigned long long) c_cmp_opt,
           (double) c_cmp_base / (double) c_cmp_opt);
    printf("  BENCH q8_s16  K=%4u (x%2d): base=%7llu opt=%7llu (%.3fx)\n",
           (unsigned) k, iters, (unsigned long long) c_s16_base, (unsigned long long) c_s16_opt,
           (double) c_s16_base / (double) c_s16_opt);
}

int main(void) {
    // Special edge-case super-blocks (K=1024 = 4 s16 super-blocks / 8 compact blocks):
    // sb0: all +0.0f / -0.0f; sb1: single negative spike + tiny fp16 subnormal;
    // sb2: fp32 subnormal 1e-38 + large values; sb3: ties & high dynamic range.
    memset(g_src, 0, sizeof(g_src));
    for (int j = 0; j < 128; ++j) g_src[128 + j] = -0.0f;
    g_src[256 + 17] = -12.7f;
    for (int j = 0; j < 128; ++j) g_src[384 + j] = ((float) (j & 31) - 16.0f) * 1e-4f;
    for (int j = 0; j < 128; ++j) g_src[512 + j] = ((float) (j & 31) - 16.0f) * 1e-39f;
    for (int j = 0; j < 128; ++j) g_src[640 + j] = ((float) (j & 31) - 15.5f) * 200.0f;
    for (int j = 0; j < 256; ++j) g_src[768 + j] = next_f32(-40.0f, 40.0f);
    run_case("special_1024", 1024u);

    const uint32_t ks[] = { 128u, 256u, 384u, 512u, 2048u, 4096u };
    for (size_t i = 0; i < sizeof(ks) / sizeof(ks[0]); ++i) {
        for (uint32_t j = 0; j < ks[i]; ++j) g_src[j] = next_f32(-12.0f, 12.0f);
        char lbl[32];
        snprintf(lbl, sizeof(lbl), "rand_%u", (unsigned) ks[i]);
        if ((ks[i] % 256u) == 0u) {
            run_case(lbl, ks[i]);
        } else {
            // Odd-nb compact-only check (tests 128-element tail after 256-element batched loop)
            volatile uint32_t vk = ks[i];
            const size_t cmp_bytes = (size_t) (ks[i] / 128u) * HTP_MM_ACT_B128_SIZE_Q8_COMPACT;
            memset(g_cmp_opt, SENTINEL_U8, sizeof(g_cmp_opt));
            memset(g_cmp_blk, SENTINEL_U8, sizeof(g_cmp_blk));
            g_fn_cmp_opt(g_src, g_cmp_opt + GUARD_B, vk);
            g_fn_cmp_blk(g_src, g_cmp_blk + GUARD_B, vk);
            check_guards(g_cmp_opt, cmp_bytes, "cmp_odd_opt");
            check_guards(g_cmp_blk, cmp_bytes, "cmp_odd_blk");
            CHECK(memcmp(g_cmp_opt + GUARD_B, g_cmp_blk + GUARD_B, cmp_bytes) == 0,
                  "%s: odd-nb compact block != row", lbl);
            verify_compact_vs_cpu(g_cmp_opt + GUARD_B, g_src, ks[i], lbl);
            printf("(odd-nb compact tail PASS)\n");
        }
    }

    bench_k(512u,  40);
    bench_k(2048u, 20);
    bench_k(4096u, 10);

    if (g_failures != 0) {
        fprintf(stderr, "FAILED: %d check(s) failed\n", g_failures);
        return 1;
    }
    printf("PASS: all compact and q8_1_s16 activation quantizer HVX tests passed\n");
    return 0;
}
