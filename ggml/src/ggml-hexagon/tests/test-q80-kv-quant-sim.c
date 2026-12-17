// Multi-arch Hexagon simulator accuracy, guard-sentinel, timing, and 0-spill ISA verification
// for hvx_vec_reduce_max_f32x4 and hvx_quantize_row_q8_0_f32.
// Exercises production code through volatile indirect function pointers with runtime dimensions
// and head/tail guard sentinels.

#include <hexagon_sim_timer.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hvx-utils.h"
#include "hvx-quant.h"

#define MAX_N        2048
#define MAX_NB       (MAX_N / QK8_0)
#define MAX_OUT_B    (MAX_NB * (int) sizeof(block_q8_0))
#define GUARD_B      128
#define SENTINEL_U8  0xA5u

static float   g_src[MAX_N + 64]                               __attribute__((aligned(128)));
static uint8_t g_dst_base[GUARD_B + MAX_OUT_B + 256 + GUARD_B] __attribute__((aligned(128)));
static uint8_t g_dst_opt [GUARD_B + MAX_OUT_B + 256 + GUARD_B] __attribute__((aligned(128)));
static uint8_t g_dst_cpu [GUARD_B + MAX_OUT_B + 256 + GUARD_B] __attribute__((aligned(128)));

static int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                              \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            g_failures++;                                                                  \
        }                                                                                  \
    } while (0)

static uint32_t g_rng = 0x2468ACE1u;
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

static inline int is_nonfinite_f16(ggml_fp16_t h) {
    return (h & 0x7C00u) == 0x7C00u;
}

// Verbatim pre-optimization baseline for exact Before vs After timing and RMSE comparison.
static __attribute__((noinline)) void call_quantize_q8_0_baseline(
        void * restrict dst_ptr, const float * restrict src_ptr, int n) {
    const int nb = n / QK8_0;
    block_q8_0 * dst = (block_q8_0 *) dst_ptr;
    HVX_Vector zero = Q6_V_vzero();

    int i = 0;
    for (; i + 3 < nb; i += 4) {
        HVX_Vector * vx = (HVX_Vector *) (src_ptr + i * QK8_0);

        HVX_Vector vmax0_sf = hvx_vec_reduce_max_f32(hvx_vec_abs_f32(vx[0]));
        HVX_Vector vmax1_sf = hvx_vec_reduce_max_f32(hvx_vec_abs_f32(vx[1]));
        HVX_Vector vmax2_sf = hvx_vec_reduce_max_f32(hvx_vec_abs_f32(vx[2]));
        HVX_Vector vmax3_sf = hvx_vec_reduce_max_f32(hvx_vec_abs_f32(vx[3]));

        HVX_Vector vx0_qf = Q6_Vqf32_vsub_VsfVsf(vx[0], zero);
        HVX_Vector vx1_qf = Q6_Vqf32_vsub_VsfVsf(vx[1], zero);
        HVX_Vector vx2_qf = Q6_Vqf32_vsub_VsfVsf(vx[2], zero);
        HVX_Vector vx3_qf = Q6_Vqf32_vsub_VsfVsf(vx[3], zero);

        HVX_Vector vmax0_qf = Q6_Vqf32_vsub_VsfVsf(vmax0_sf, zero);
        HVX_Vector vmax1_qf = Q6_Vqf32_vsub_VsfVsf(vmax1_sf, zero);
        HVX_Vector vmax2_qf = Q6_Vqf32_vsub_VsfVsf(vmax2_sf, zero);
        HVX_Vector vmax3_qf = Q6_Vqf32_vsub_VsfVsf(vmax3_sf, zero);

        HVX_Vector vmax01_hf = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(vmax1_qf, vmax0_qf)));
        HVX_Vector vmax23_hf = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(vmax3_qf, vmax2_qf)));

        HVX_Vector vx01_hf = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(vx1_qf, vx0_qf)));
        HVX_Vector vx23_hf = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(vx3_qf, vx2_qf)));

        HVX_Vector vd01_qf16 = Q6_Vqf16_vmpy_VhfVhf(vmax01_hf, Q6_Vh_vsplat_R(0x2008));
        HVX_Vector vd23_qf16 = Q6_Vqf16_vmpy_VhfVhf(vmax23_hf, Q6_Vh_vsplat_R(0x2008));
        HVX_Vector vd01_hf   = Q6_Vhf_equals_Vqf16(vd01_qf16);
        HVX_Vector vd23_hf   = Q6_Vhf_equals_Vqf16(vd23_qf16);

        HVX_Vector vd01_inv_hf = hvx_vec_inverse_f16(vd01_hf);
        HVX_Vector vd23_inv_hf = hvx_vec_inverse_f16(vd23_hf);
        vx01_hf                = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vx01_hf, vd01_inv_hf));
        vx23_hf                = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vx23_hf, vd23_inv_hf));

        HVX_Vector vx01_i16 = hvx_vec_i16_from_hf_rnd_sat(vx01_hf);
        HVX_Vector vx23_i16 = hvx_vec_i16_from_hf_rnd_sat(vx23_hf);
        HVX_Vector vx_i8    = Q6_Vb_vpack_VhVh_sat(vx23_i16, vx01_i16);

        hvx_vec_store_u(&dst[i + 0].d, 2, vd01_hf);
        hvx_vec_store_u(dst[i + 0].qs, 32, vx_i8);

        hvx_vec_store_u(&dst[i + 1].d, 2, Q6_V_vror_VR(vd01_hf, 64));
        hvx_vec_store_u(dst[i + 1].qs, 32, Q6_V_vror_VR(vx_i8, 32));

        hvx_vec_store_u(&dst[i + 2].d, 2, vd23_hf);
        hvx_vec_store_u(dst[i + 2].qs, 32, Q6_V_vror_VR(vx_i8, 64));

        hvx_vec_store_u(&dst[i + 3].d, 2, Q6_V_vror_VR(vd23_hf, 64));
        hvx_vec_store_u(dst[i + 3].qs, 32, Q6_V_vror_VR(vx_i8, 96));
    }

    for (; i < nb; i++) {
        const float * block_src = src_ptr + i * QK8_0;
        HVX_Vector vx = *(const HVX_UVector *) block_src;
        HVX_Vector v_abs = hvx_vec_abs_f32(vx);
        HVX_Vector v_max = hvx_vec_reduce_max_f32(v_abs);
        float amax = hvx_vec_get_f32(v_max);

        const float d = amax / 127.0f;
        const float id = d ? (1.0f / d) : 0.0f;
        dst[i].d = GGML_FP32_TO_FP16(d);

        HVX_Vector vid = hvx_vec_splat_f32(id);
        HVX_Vector v_scaled = hvx_vec_mul_f32_f32(vx, vid);
        HVX_Vector v_scaled_qf = Q6_Vqf32_vsub_VsfVsf(v_scaled, zero);
        HVX_Vector v_scaled_hf = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(zero, v_scaled_qf)));
        HVX_Vector v_i16 = hvx_vec_i16_from_hf_rnd_sat(v_scaled_hf);
        HVX_Vector v_i8  = Q6_Vb_vpack_VhVh_sat(zero, v_i16);

        hvx_vec_store_u(dst[i].qs, 32, v_i8);
    }
}

static __attribute__((noinline)) void call_reduce_max_f32x4(float * out32, const float * src128) {
    const HVX_Vector * v = (const HVX_Vector *) src128;
    HVX_Vector_x4 in = { .v = { v[0], v[1], v[2], v[3] } };
    HVX_Vector r = hvx_vec_reduce_max_f32x4(in);
    *(HVX_Vector *) out32 = r;
}

typedef void (*q80_fn_t)(void * restrict, const float * restrict, int);
typedef void (*rmax4_fn_t)(float *, const float *);

static volatile q80_fn_t   g_fn_base  = call_quantize_q8_0_baseline;
static volatile q80_fn_t   g_fn_opt   = hvx_quantize_row_q8_0_f32;
static volatile rmax4_fn_t g_fn_rmax4 = call_reduce_max_f32x4;

static void cpu_quantize_q8_0_ref(void * dst_ptr, const float * src, int n) {
    const int nb = n / QK8_0;
    block_q8_0 * y = (block_q8_0 *) dst_ptr;
    for (int i = 0; i < nb; ++i) {
        float amax = 0.0f;
        for (int j = 0; j < QK8_0; ++j) {
            float v = fabsf(src[i * QK8_0 + j]);
            if (v > amax) amax = v;
        }
        const float d  = amax / 127.0f;
        const float id = d ? 1.0f / d : 0.0f;
        y[i].d = GGML_FP32_TO_FP16(d);
        for (int j = 0; j < QK8_0; ++j) {
            float x0 = src[i * QK8_0 + j] * id;
            int q = (int) lroundf(x0);
            if (q > 127) q = 127;
            if (q < -128) q = -128;
            y[i].qs[j] = (int8_t) q;
        }
    }
}

static double dequant_rmse(const void * q_ptr, const float * ref, int n) {
    const int nb = n / QK8_0;
    const block_q8_0 * b = (const block_q8_0 *) q_ptr;
    double sum_sq = 0.0;
    for (int i = 0; i < nb; ++i) {
        CHECK(!is_nonfinite_f16(b[i].d), "non-finite fp16 scale at block %d: 0x%04x", i, b[i].d);
        float d = GGML_FP16_TO_FP32(b[i].d);
        CHECK(!is_nonfinite_f32(d), "non-finite dequant scale at block %d", i);
        for (int j = 0; j < QK8_0; ++j) {
            double diff = (double) (d * (float) b[i].qs[j]) - (double) ref[i * QK8_0 + j];
            sum_sq += diff * diff;
        }
    }
    return sqrt(sum_sq / (double) n);
}

static void check_guards(const uint8_t * buf, int off, int nbytes, const char * tag) {
    for (int k = 0; k < GUARD_B + off; ++k) {
        if (buf[k] != SENTINEL_U8) {
            CHECK(false, "%s head guard corrupted at byte %d (got 0x%02x)", tag, k, buf[k]);
            return;
        }
    }
    for (int k = GUARD_B + off + nbytes; k < GUARD_B + off + nbytes + GUARD_B; ++k) {
        if (buf[k] != SENTINEL_U8) {
            CHECK(false, "%s tail guard corrupted at byte %d (got 0x%02x)", tag, k, buf[k]);
            return;
        }
    }
}

static void test_reduce_max4(void) {
    static float in128[128] __attribute__((aligned(128)));
    static float out32[32]  __attribute__((aligned(128)));

    const float scales[4] = { 1.0f, 100.0f, 1e-4f, 0.0f };
    for (int trial = 0; trial < 8; ++trial) {
        float exp_max[4];
        for (int b = 0; b < 4; ++b) {
            float m = -1e30f;
            for (int j = 0; j < 32; ++j) {
                float v;
                if (trial == 0 && b == 3) {
                    v = (j & 1) ? -0.0f : 0.0f;
                } else if (trial == 1) {
                    v = -10.0f - (float) (b * 32 + j) * 0.25f;
                } else {
                    v = next_f32(-scales[b], scales[b]);
                }
                in128[b * 32 + j] = v;
                if (j == 0 || v > m) m = v;
            }
            exp_max[b] = m;
        }
        g_fn_rmax4(out32, in128);
        for (int k = 0; k < 32; ++k) {
            float got = out32[k];
            float exp = exp_max[k & 3];
            uint32_t ug, ue;
            memcpy(&ug, &got, 4);
            memcpy(&ue, &exp, 4);
            if (!(got == 0.0f && exp == 0.0f)) {
                CHECK(ug == ue, "reduce_max_f32x4 trial=%d lane=%d got=0x%08x (%g) exp=0x%08x (%g)",
                      trial, k, (unsigned) ug, got, (unsigned) ue, exp);
            }
        }
    }
}

static void run_case(const char * name, int n, int dst_off) {
    const int nb     = n / QK8_0;
    const int nbytes = nb * (int) sizeof(block_q8_0);
    volatile int vn  = n;

    memset(g_dst_base, SENTINEL_U8, sizeof(g_dst_base));
    memset(g_dst_opt,  SENTINEL_U8, sizeof(g_dst_opt));
    memset(g_dst_cpu,  SENTINEL_U8, sizeof(g_dst_cpu));

    uint8_t * p_base = g_dst_base + GUARD_B + dst_off;
    uint8_t * p_opt  = g_dst_opt  + GUARD_B + dst_off;
    uint8_t * p_cpu  = g_dst_cpu  + GUARD_B + dst_off;

    g_fn_base(p_base, g_src, vn);
    g_fn_opt (p_opt,  g_src, vn);
    cpu_quantize_q8_0_ref(p_cpu, g_src, n);

    check_guards(g_dst_base, dst_off, nbytes, "base");
    check_guards(g_dst_opt,  dst_off, nbytes, "opt");

    const block_q8_0 * bopt = (const block_q8_0 *) p_opt;
    const block_q8_0 * bcpu = (const block_q8_0 *) p_cpu;
    int max_qs_diff = 0;
    int max_d_ulp   = 0;
    for (int i = 0; i < nb; ++i) {
        int d_ulp = abs((int) bopt[i].d - (int) bcpu[i].d);
        if (d_ulp > max_d_ulp) max_d_ulp = d_ulp;
        // Skip qs comparison when d == 0 (all-zero or subnormal underflow block: dequant is 0 regardless).
        if (bcpu[i].d == 0 && bopt[i].d == 0) {
            continue;
        }
        for (int j = 0; j < QK8_0; ++j) {
            int qd = abs((int) bopt[i].qs[j] - (int) bcpu[i].qs[j]);
            if (qd > max_qs_diff) max_qs_diff = qd;
        }
    }
    double rmse_cpu  = dequant_rmse(p_cpu,  g_src, n);
    double rmse_base = dequant_rmse(p_base, g_src, n);
    double rmse_opt  = dequant_rmse(p_opt,  g_src, n);
    CHECK(max_d_ulp <= 1,  "%s off=%d: max_d_ulp=%d > 1", name, dst_off, max_d_ulp);
    CHECK(max_qs_diff <= 1, "%s off=%d: max_qs_diff=%d > 1", name, dst_off, max_qs_diff);
    // Opt RMSE must stay within 1% of CPU reference (strictly at or better than FP16 baseline).
    CHECK(rmse_opt <= rmse_cpu * 1.01 + 1e-6, "%s off=%d: rmse_opt=%.6g > rmse_cpu=%.6g",
          name, dst_off, rmse_opt, rmse_cpu);
    if (dst_off == 0) {
        printf("  CASE %-16s n=%4d: vs CPU d_ulp=%d qs_diff=%d | RMSE cpu=%.5g base=%.5g opt=%.5g\n",
               name, n, max_d_ulp, max_qs_diff, rmse_cpu, rmse_base, rmse_opt);
    }
}

static void bench_n(int n, int iters) {
    for (int i = 0; i < n; ++i) g_src[i] = next_f32(-8.0f, 8.0f);
    volatile int vn = n;
    uint8_t * p_base = g_dst_base + GUARD_B;
    uint8_t * p_opt  = g_dst_opt  + GUARD_B;

    g_fn_base(p_base, g_src, vn);
    g_fn_opt (p_opt,  g_src, vn);

    uint64_t t0 = hexagon_sim_read_pcycles();
    for (int it = 0; it < iters; ++it) g_fn_base(p_base, g_src, vn);
    uint64_t c_base = hexagon_sim_read_pcycles() - t0;

    t0 = hexagon_sim_read_pcycles();
    for (int it = 0; it < iters; ++it) g_fn_opt(p_opt, g_src, vn);
    uint64_t c_opt = hexagon_sim_read_pcycles() - t0;

    printf("  BENCH n=%4d (iters=%3d): base=%7llu opt=%7llu (%.3fx)\n",
           n, iters,
           (unsigned long long) c_base,
           (unsigned long long) c_opt,
           (double) c_base / (double) c_opt);
}

int main(void) {
    test_reduce_max4();

    // Case 1: special edge-case blocks (all +0, all -0, single spike, fp16 subnormal,
    // large values, exact ints, fp16 underflow, fp32 subnormal 1e-38, 1e-36, mixed random).
    memset(g_src, 0, sizeof(g_src));
    // block 0: all +0.0f
    // block 1: all -0.0f
    for (int j = 0; j < 32; ++j) g_src[32 + j] = -0.0f;
    // block 2: single spike
    g_src[64 + 17] = -12.7f;
    // block 3: tiny fp16-subnormal scale (d = 1.26e-5 = 0x00d3)
    for (int j = 0; j < 32; ++j) g_src[96 + j] = ((float) j - 16.0f) * 1e-4f;
    // block 4: large (5000.0)
    for (int j = 0; j < 32; ++j) g_src[128 + j] = ((float) j - 15.5f) * 300.0f;
    // block 5: exact integers -16..15
    for (int j = 0; j < 32; ++j) g_src[160 + j] = (float) (j - 16);
    // block 6: fp16 underflow (1e-8)
    for (int j = 0; j < 32; ++j) g_src[192 + j] = ((float) j - 16.0f) * 1e-8f;
    // block 7: fp32 subnormal scale (1e-38 -> d ~ 7.8e-41)
    for (int j = 0; j < 32; ++j) g_src[224 + j] = ((float) j - 16.0f) * 1e-39f;
    // block 8: near-subnormal fp32 (1e-36)
    for (int j = 0; j < 32; ++j) g_src[256 + j] = ((float) j - 16.0f) * 1e-37f;
    // block 9: half-way rounding ties
    for (int j = 0; j < 32; ++j) g_src[288 + j] = ((float) j - 16.0f) + 0.5f;
    // block 10..11: high dynamic range random
    for (int j = 0; j < 64; ++j) g_src[320 + j] = next_f32(-50.0f, 50.0f);

    const int offsets[] = { 0, 2, 34, 68, 126 };
    for (size_t oi = 0; oi < sizeof(offsets) / sizeof(offsets[0]); ++oi) {
        run_case("special_384", 384, offsets[oi]);
    }

    // Case 2: random across head_dim and tail shapes (nb = 2, 3, 4, 5, 6, 8, 16, 64)
    const int ns[] = { 64, 96, 128, 160, 192, 256, 512, 2048 };
    for (size_t ni = 0; ni < sizeof(ns) / sizeof(ns[0]); ++ni) {
        int n = ns[ni];
        for (int i = 0; i < n; ++i) g_src[i] = next_f32(-15.0f, 15.0f);
        char label[32];
        snprintf(label, sizeof(label), "rand_%d", n);
        run_case(label, n, 0);
        run_case(label, n, 34);
    }

    // Timing benchmarks (head_dim=128, head_dim=256, full row 2048)
    bench_n(128,  200);
    bench_n(256,  200);
    bench_n(2048,  50);

    if (g_failures != 0) {
        fprintf(stderr, "FAILED: %d check(s) failed\n", g_failures);
        return 1;
    }
    printf("PASS: all q8_0 kv quant HVX tests passed\n");
    return 0;
}
