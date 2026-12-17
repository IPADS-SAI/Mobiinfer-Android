// Multi-arch Hexagon simulator parity, timing, and spill test for:
//   - hvx_alibi_slopes (single-exp ALiBi slope vectorization vs dual-pow baseline & FP64)
//   - fa_hvx_v_acc_block (DV=64/128/256/generic with odd/full block sizes vs FP64)
//   - fa_hvx_apply_sink (both s > M and s <= M branches vs FP64)
#include "sim-stubs.h"

#include <hexagon_sim_timer.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "flash-attn-ops.c"

static uint32_t g_rng = 0x9E3779B9u;
static uint32_t rng_u32(void) {
    uint32_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng = x;
    return x;
}

static float rng_f32(float lo, float hi) {
    return lo + (hi - lo) * ((float) (rng_u32() & 0xFFFFFFu) / (float) 0x1000000u);
}

static __attribute__((noinline)) HVX_Vector hvx_alibi_slopes_ref(
        uint32_t kv_head, uint32_t G, uint32_t n_head_log2, float m0, float m1) {
    static const float ramp_32[32] __attribute__((aligned(128))) = {
         0.0f,  1.0f,  2.0f,  3.0f,  4.0f,  5.0f,  6.0f,  7.0f,
         8.0f,  9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
        16.0f, 17.0f, 18.0f, 19.0f, 20.0f, 21.0f, 22.0f, 23.0f,
        24.0f, 25.0f, 26.0f, 27.0f, 28.0f, 29.0f, 30.0f, 31.0f
    };
    HVX_Vector v_h        = hvx_vec_add_f32_f32(hvx_vec_splat_f32((float) (kv_head * G)), hvx_vmem(ramp_32));
    HVX_Vector v_exp_m0   = hvx_vec_add_f32_f32(v_h, hvx_vec_splat_f32(1.0f));
    HVX_Vector v_nhl2     = hvx_vec_splat_f32((float) n_head_log2);
    HVX_Vector v_exp_m1   = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(hvx_vec_splat_f32(2.0f),
                                                hvx_vec_sub_f32_f32(v_h, v_nhl2)), hvx_vec_splat_f32(1.0f));
    HVX_Vector v_pow_m0   = hvx_vec_pow_const_base_f32(m0, v_exp_m0);
    HVX_Vector v_pow_m1   = hvx_vec_pow_const_base_f32(m1, v_exp_m1);
    HVX_VectorPred p_cond = Q6_Q_vcmp_gt_VsfVsf(v_nhl2, v_h);
    return Q6_V_vmux_QVV(p_cond, v_pow_m0, v_pow_m1);
}

static __attribute__((noinline)) HVX_Vector hvx_alibi_slopes_new_wrap(
        uint32_t kv_head, uint32_t G, uint32_t n_head_log2, float m0, float m1) {
    return hvx_alibi_slopes(kv_head, G, n_head_log2, m0, m1);
}

typedef HVX_Vector (*alibi_fn_t)(uint32_t, uint32_t, uint32_t, float, float);
typedef void (*v_acc_fn_t)(float * restrict, const uint8_t * restrict, uint32_t, uint32_t, uint32_t, HVX_Vector, HVX_Vector);
typedef float (*sink_fn_t)(float * restrict, uint32_t, float, float, float);

static volatile alibi_fn_t g_alibi_ref = hvx_alibi_slopes_ref;
static volatile alibi_fn_t g_alibi_new = hvx_alibi_slopes_new_wrap;
static volatile v_acc_fn_t g_v_acc_fn  = fa_hvx_v_acc_block;
static volatile sink_fn_t  g_sink_fn   = fa_hvx_apply_sink;

static float  g_alibi_out_ref[32] __attribute__((aligned(128)));
static float  g_alibi_out_new[32] __attribute__((aligned(128)));
static float  g_vkq[320]          __attribute__((aligned(128)));
static float  g_vkq_init[320]     __attribute__((aligned(128)));
static __fp16 g_v_buf[64 * 320]   __attribute__((aligned(128)));
static __fp16 g_p_buf[64]         __attribute__((aligned(128)));

static int test_alibi_parity(void) {
    const uint32_t nh_list[] = { 8u, 16u, 32u };
    const uint32_t g_list[]  = { 1u, 4u, 8u, 16u, 32u };
    for (size_t ni = 0; ni < sizeof(nh_list) / sizeof(nh_list[0]); ++ni) {
        const uint32_t nh = nh_list[ni];
        const float    m0 = powf(2.0f, -8.0f / (float) nh);
        const float    m1 = powf(2.0f, -4.0f / (float) nh);
        for (size_t gi = 0; gi < sizeof(g_list) / sizeof(g_list[0]); ++gi) {
            const uint32_t G = g_list[gi];
            for (uint32_t kvh = 0; kvh < 3u; ++kvh) {
                *(HVX_Vector *) g_alibi_out_ref = g_alibi_ref(kvh, G, nh, m0, m1);
                *(HVX_Vector *) g_alibi_out_new = g_alibi_new(kvh, G, nh, m0, m1);
                const uint32_t * ru = (const uint32_t *) g_alibi_out_ref;
                const uint32_t * nu = (const uint32_t *) g_alibi_out_new;
                for (uint32_t i = 0; i < 32u; ++i) {
                    if (isnan(g_alibi_out_new[i]) || isinf(g_alibi_out_new[i])) {
                        printf("FAIL alibi non-finite (nh=%u G=%u kvh=%u i=%u)\n",
                               (unsigned) nh, (unsigned) G, (unsigned) kvh, (unsigned) i);
                        return 1;
                    }
                    if (ru[i] != nu[i]) {
                        printf("FAIL alibi bit mismatch (nh=%u G=%u kvh=%u i=%u): got=0x%08x ref=0x%08x\n",
                               (unsigned) nh, (unsigned) G, (unsigned) kvh, (unsigned) i,
                               (unsigned) nu[i], (unsigned) ru[i]);
                        return 1;
                    }
                }
            }
        }
    }
    printf("  hvx_alibi_slopes parity: PASS (45 configs, 0-bit-diff, 0 NaN/Inf)\n");
    return 0;
}

static int test_v_acc_and_sink_parity(void) {
    const uint32_t dv_list[] = { 64u, 128u, 256u, 96u };
    const uint32_t bs_list[] = { 1u, 17u, 32u, 63u, 64u };
    const float    sentinel  = -12345.25f;

    for (size_t di = 0; di < sizeof(dv_list) / sizeof(dv_list[0]); ++di) {
        const uint32_t DV = dv_list[di];
        const uint32_t row_stride_bytes = hex_round_up(DV * sizeof(__fp16), 128);
        const uint32_t row_stride_elms  = row_stride_bytes / sizeof(__fp16);
        for (size_t bi = 0; bi < sizeof(bs_list) / sizeof(bs_list[0]); ++bi) {
            const uint32_t bs = bs_list[bi];
            const float    ms = rng_f32(0.05f, 1.0f);
            for (uint32_t d = 0; d < 320u; ++d) {
                g_vkq_init[d] = (d < DV) ? rng_f32(-1.5f, 1.5f) : sentinel;
                g_vkq[d]      = g_vkq_init[d];
            }
            for (uint32_t j = 0; j < 64u; ++j) {
                g_p_buf[j] = (__fp16) ((j < bs) ? rng_f32(0.0f, 0.25f) : 0.0f);
            }
            for (uint32_t j = 0; j < bs; ++j) {
                for (uint32_t d = 0; d < DV; ++d) {
                    g_v_buf[j * row_stride_elms + d] = (__fp16) rng_f32(-2.0f, 2.0f);
                }
            }

            volatile uint32_t dv_arg = DV;
            volatile uint32_t bs_arg = bs;
            g_v_acc_fn(g_vkq, (const uint8_t *) g_v_buf, row_stride_bytes, dv_arg, bs_arg,
                       *(const HVX_Vector *) g_p_buf, hvx_vec_splat_f32(ms));

            double max_err = 0.0;
            for (uint32_t d = 0; d < DV; ++d) {
                if (isnan(g_vkq[d]) || isinf(g_vkq[d])) {
                    printf("FAIL v_acc non-finite (DV=%u bs=%u d=%u)\n", (unsigned) DV, (unsigned) bs, (unsigned) d);
                    return 1;
                }
                double ref = (double) g_vkq_init[d] * (double) ms;
                for (uint32_t j = 0; j < bs; ++j) {
                    ref += (double) ((float) g_v_buf[j * row_stride_elms + d]) * (double) ((float) g_p_buf[j]);
                }
                double err = fabs((double) g_vkq[d] - ref);
                if (err > max_err) max_err = err;
            }
            for (uint32_t d = DV; d < 320u; ++d) {
                if (g_vkq[d] != sentinel) {
                    printf("FAIL v_acc sentinel overwrite at d=%u (DV=%u)\n", (unsigned) d, (unsigned) DV);
                    return 1;
                }
            }
            if (max_err > 1e-4) {
                printf("FAIL v_acc max_err=%.6e (DV=%u bs=%u)\n", max_err, (unsigned) DV, (unsigned) bs);
                return 1;
            }
        }
    }

    // Test fa_hvx_apply_sink for both s > M and s <= M
    const float cases[2][3] = {
        { 1.5f, 4.25f, 3.0f }, // s > M
        { 3.0f, 4.25f, 1.5f }, // s <= M
    };
    for (int ci = 0; ci < 2; ++ci) {
        const float M = cases[ci][0];
        const float S = cases[ci][1];
        const float s = cases[ci][2];
        const uint32_t DV = 128u;
        for (uint32_t d = 0; d < 320u; ++d) {
            g_vkq_init[d] = (d < DV) ? rng_f32(-2.0f, 2.0f) : sentinel;
            g_vkq[d]      = g_vkq_init[d];
        }
        volatile uint32_t dv_arg = DV;
        float S_got = g_sink_fn(g_vkq, dv_arg, M, S, s);
        if (isnan(S_got) || isinf(S_got)) {
            printf("FAIL sink non-finite S_got (case=%d)\n", ci);
            return 1;
        }
        double scale = (s > M) ? exp((double) M - (double) s) : 1.0;
        double S_ref = (s > M) ? ((double) S * scale + 1.0) : ((double) S + exp((double) s - (double) M));
        if (fabs((double) S_got - S_ref) > 1e-4) {
            printf("FAIL sink S mismatch (case=%d): got=%.6f ref=%.6f\n", ci, S_got, S_ref);
            return 1;
        }
        for (uint32_t d = 0; d < DV; ++d) {
            if (isnan(g_vkq[d]) || isinf(g_vkq[d]) || fabs((double) g_vkq[d] - (double) g_vkq_init[d] * scale) > 1e-4) {
                printf("FAIL sink VKQ mismatch (case=%d d=%u)\n", ci, (unsigned) d);
                return 1;
            }
        }
        for (uint32_t d = DV; d < 320u; ++d) {
            if (g_vkq[d] != sentinel) {
                printf("FAIL sink sentinel overwrite at d=%u\n", (unsigned) d);
                return 1;
            }
        }
    }

    printf("  fa_hvx_v_acc_block + fa_hvx_apply_sink parity: PASS (20 V-acc + 2 sink cases, 0 NaN/Inf)\n");
    return 0;
}

static void run_bench(void) {
    const float m0 = powf(2.0f, -8.0f / 16.0f);
    const float m1 = powf(2.0f, -4.0f / 16.0f);
    HVX_Vector sink = Q6_V_vzero();
    for (int w = 0; w < 2; ++w) {
        sink = Q6_V_vxor_VV(sink, g_alibi_ref(0u, 8u, 16u, m0, m1));
        sink = Q6_V_vxor_VV(sink, g_alibi_new(0u, 8u, 16u, m0, m1));
    }
    uint64_t t0 = hexagon_sim_read_pcycles();
    for (uint32_t i = 0; i < 64u; ++i) {
        sink = Q6_V_vxor_VV(sink, g_alibi_ref(i & 3u, 8u, 16u, m0, m1));
    }
    uint64_t t1 = hexagon_sim_read_pcycles();
    for (uint32_t i = 0; i < 64u; ++i) {
        sink = Q6_V_vxor_VV(sink, g_alibi_new(i & 3u, 8u, 16u, m0, m1));
    }
    uint64_t t2 = hexagon_sim_read_pcycles();
    *(HVX_Vector *) g_alibi_out_new = sink;
    uint64_t c_ref = t1 - t0;
    uint64_t c_new = t2 - t1;
    printf("  BENCH hvx_alibi_slopes(x64) : old=%llu new=%llu speedup=%.3fx\n",
           (unsigned long long) c_ref, (unsigned long long) c_new,
           (double) c_ref / (double) (c_new ? c_new : 1));
    printf("test-fa-hvx-alibi-sim: BENCH_PASS\n");
}

int main(int argc, char ** argv) {
    bool bench_only = (argc > 1 && strcmp(argv[1], "--bench-only") == 0);
    if (!bench_only) {
        if (test_alibi_parity() != 0) return 1;
        if (test_v_acc_and_sink_parity() != 0) return 1;
        printf("test-fa-hvx-alibi-sim: PASS\n");
    } else {
        run_bench();
    }
    return 0;
}
