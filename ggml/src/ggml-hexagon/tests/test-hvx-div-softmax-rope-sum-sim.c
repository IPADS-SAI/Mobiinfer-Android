// Multi-arch Hexagon simulator parity, timing, and ISA/spill audit for:
//   - hvx_div_f16 (hvx-div.h)
//   - htp_hvx_fast_softmax_f32 (softmax-ops.c)
//   - mrope_cache_init / rope_cache_init / rope_cache_hvx_32 (rope-ops.c)
//   - sum_rows_ne4_block_hvx (sum-rows-ops.c)
//
// Compiled across 3 small translation units linked together so each production
// .c file is exercised directly without copy-pasting kernel code:
//   TU1 (default):         includes softmax-ops.c + hvx-div.h + legacy baselines + harness
//   TU2 (-DTEST_ROPE_TU):  includes rope-ops.c and exports indirect entry points
//   TU3 (-DTEST_SUM_TU):   includes sum-rows-ops.c and exports indirect entry points

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(TEST_ROPE_TU)

#include "sim-stubs.h"
#include "rope-ops.c"

void sim_mrope_cache_init(float pos_t, float pos_h, float pos_w, float pos_e,
                          const int32_t sections[4], bool is_imrope, bool indep_sects,
                          float freq_scale, const float * freq_factors, float * corr_dims,
                          uint32_t n_cache, float ext_factor, float mscale,
                          float * cache, float theta_scale, const float * theta_powers,
                          float theta_scale_32) {
    mrope_cache_init(pos_t, pos_h, pos_w, pos_e, sections, is_imrope, indep_sects,
                     freq_scale, freq_factors, corr_dims, n_cache, ext_factor, mscale,
                     cache, theta_scale, theta_powers, theta_scale_32);
}

void sim_mrope_cache_init_ex(float pos_t, float pos_h, float pos_w, float pos_e,
                             const int32_t sections[4], bool is_imrope, bool indep_sects,
                             float freq_scale, const float * freq_factors, float * corr_dims,
                             uint32_t n_cache, float ext_factor, float mscale,
                             float * cache, float theta_scale, const float * theta_powers,
                             float theta_scale_32, const float * vis_theta_powers) {
    mrope_cache_init_ex(pos_t, pos_h, pos_w, pos_e, sections, is_imrope, indep_sects,
                        freq_scale, freq_factors, corr_dims, n_cache, ext_factor, mscale,
                        cache, theta_scale, theta_powers, theta_scale_32, vis_theta_powers);
}

void sim_rope_cache_init(float theta_base, float freq_scale, const float * freq_factors,
                         float * corr_dims, uint32_t n_cache, float ext_factor, float mscale,
                         float * cache, float theta_scale, const float * theta_powers,
                         float theta_scale_32) {
    rope_cache_init(theta_base, freq_scale, freq_factors, corr_dims, n_cache, ext_factor,
                    mscale, cache, theta_scale, theta_powers, theta_scale_32);
}

#elif defined(TEST_SUM_TU)

#include "sim-stubs.h"
#include "sum-rows-ops.c"

void sim_sum_rows_ne4(const float * src, float * dst, uint32_t cnt, bool do_clamp, float cmin, float cmax) {
    sum_rows_ne4_block_hvx(src, dst, cnt, do_clamp, cmin, cmax);
}

#else /* main TU: softmax-ops.c + hvx-div.h + legacy timing baselines + parity harness */

#include <hexagon_sim_timer.h>
#include "sim-stubs.h"
#include "softmax-ops.c"
#include "hvx-div.h"

void work_queue_run(work_queue_t q, work_queue_func_t fn, void * data, unsigned int n_workers) {
    (void) q;
    static dma_queue dq;
    static struct htp_thread_trace tr;
    htp_thread_t th = { &dq, &tr };
    for (unsigned int i = 0; i < n_workers; ++i) {
        dq.head = 0;
        dq.tail = 0;
        fn(&th, n_workers, i, data);
    }
}

extern void sim_mrope_cache_init(float pos_t, float pos_h, float pos_w, float pos_e,
                                 const int32_t sections[4], bool is_imrope, bool indep_sects,
                                 float freq_scale, const float * freq_factors, float * corr_dims,
                                 uint32_t n_cache, float ext_factor, float mscale,
                                 float * cache, float theta_scale, const float * theta_powers,
                                 float theta_scale_32);
extern void sim_rope_cache_init(float theta_base, float freq_scale, const float * freq_factors,
                                float * corr_dims, uint32_t n_cache, float ext_factor, float mscale,
                                float * cache, float theta_scale, const float * theta_powers,
                                float theta_scale_32);
extern void sim_sum_rows_ne4(const float * src, float * dst, uint32_t cnt, bool do_clamp, float cmin, float cmax);

// Legacy softmax baseline using general hvx_vec_exp_f32 for exact cycle speedup comparison
static __attribute__((noinline)) void legacy_softmax_f32(const uint8_t * src, uint8_t * dst, const int num_elems) {
    const HVX_Vector * v_src = (const HVX_Vector *) src;
    HVX_Vector * v_dst       = (HVX_Vector *) dst;
    const int nvec = num_elems / VLEN_FP32;
    const int nloe = num_elems % VLEN_FP32;

    HVX_Vector max_vec = hvx_vec_splat_f32(((const float *) src)[0]);
    #pragma unroll(2)
    for (int i = 0; i < nvec; i++) {
        max_vec = Q6_Vsf_vmax_VsfVsf(max_vec, v_src[i]);
    }
    if (nloe > 0) {
        HVX_VectorPred q_mask = Q6_Q_vsetq_R(nloe * sizeof(float));
        HVX_Vector v_tail     = Q6_V_vmux_QVV(q_mask, v_src[nvec], hvx_vec_splat_f32(-INFINITY));
        max_vec               = Q6_Vsf_vmax_VsfVsf(max_vec, v_tail);
    }
    max_vec = hvx_vec_reduce_max_f32(max_vec);

    HVX_Vector sum_vec = Q6_V_vsplat_R(0x00000000);
    #pragma unroll(2)
    for (int i = 0; i < nvec; i++) {
        HVX_Vector v2 = Q6_Vqf32_vsub_VsfVsf(v_src[i], max_vec);
        HVX_Vector v3 = hvx_vec_exp_f32(Q6_Vsf_equals_Vqf32(v2));
        sum_vec       = Q6_Vqf32_vadd_VsfVsf(Q6_Vsf_equals_Vqf32(sum_vec), v3);
        v_dst[i]      = v3;
    }
    if (nloe > 0) {
        HVX_VectorPred q_mask = Q6_Q_vsetq_R(nloe * sizeof(float));
        HVX_Vector v2     = Q6_Vqf32_vsub_VsfVsf(v_src[nvec], max_vec);
        HVX_Vector v3     = hvx_vec_exp_f32(Q6_Vsf_equals_Vqf32(v2));
        HVX_Vector v3_pad = Q6_V_vmux_QVV(q_mask, v3, Q6_V_vzero());
        sum_vec           = Q6_Vqf32_vadd_VsfVsf(Q6_Vsf_equals_Vqf32(sum_vec), v3_pad);
        v_dst[nvec]       = v3_pad;
    }

    sum_vec = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(sum_vec));
    sum_vec = Q6_V_vsplat_R(Q6_R_vextract_VR(sum_vec, 0));
    HVX_VectorPred pos_sum   = Q6_Q_vcmp_gt_VwVw(sum_vec, Q6_V_vzero());
    HVX_Vector     scale_vec = Q6_V_vmux_QVV(pos_sum, hvx_vec_inverse_f32(sum_vec), hvx_vec_splat_f32(1.0f));

    #pragma unroll(2)
    for (int i = 0; i < nvec; i++) {
        v_dst[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_dst[i], scale_vec));
    }
    if (nloe > 0) {
        hvx_vec_store_a(&v_dst[nvec], nloe * sizeof(float),
                        Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_dst[nvec], scale_vec)));
    }
}

// Legacy div_f16 (origin/main formula: hvx_vec_inverse_f32_guard + unroll(4) on >= v81)
static __attribute__((noinline)) void legacy_div_f16_aaa(uint8_t * restrict dst,
                                                         const uint8_t * restrict src0,
                                                         const uint8_t * restrict src1,
                                                         uint32_t n) {
    HVX_Vector * restrict vdst        = (HVX_Vector *) dst;
    const HVX_Vector * restrict vsrc0 = (const HVX_Vector *) src0;
    const HVX_Vector * restrict vsrc1 = (const HVX_Vector *) src1;
    const HVX_Vector f32_nan_inf_mask = Q6_V_vsplat_R(0x7f800000);
    const HVX_Vector f16_nan_inf_mask = Q6_Vh_vsplat_R(0x7c00);
    const HVX_Vector hf_one           = Q6_Vh_vsplat_R(0x3C00);
    const uint32_t nvec = n / VLEN_FP16;
    uint32_t i = 0;
#if __HVX_ARCH__ >= 81
    _Pragma("unroll(4)")
#else
    _Pragma("clang loop unroll(disable)")
#endif
    for (; i < nvec; i++) {
#if __HVX_ARCH__ < 79
        HVX_Vector inv = hvx_vec_inverse_f16_guard(vsrc1[i], f16_nan_inf_mask);
        vdst[i] = Q6_Vhf_equals_Wqf32(Q6_Wqf32_vmpy_VhfVhf(vsrc0[i], inv));
#else
        HVX_VectorPair p1 = Q6_Wsf_vmpy_VhfVhf(vsrc0[i], hf_one);
        HVX_VectorPair p2 = Q6_Wsf_vmpy_VhfVhf(vsrc1[i], hf_one);
        HVX_Vector inv0   = hvx_vec_inverse_f32_guard(Q6_V_lo_W(p2), f32_nan_inf_mask);
        HVX_Vector inv1   = hvx_vec_inverse_f32_guard(Q6_V_hi_W(p2), f32_nan_inf_mask);
        vdst[i] = Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p1), inv0),
                                     Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p1), inv1));
#endif
    }
    (void) f16_nan_inf_mask;
    (void) f32_nan_inf_mask;
    (void) hf_one;
}

typedef void (*softmax_fn_t)(const uint8_t *, uint8_t *, int);
typedef void (*div16_fn_t)(uint8_t *, const uint8_t *, const uint8_t *, uint32_t);
typedef void (*sum4_fn_t)(const float *, float *, uint32_t, bool, float, float);

static volatile softmax_fn_t p_opt_sm      = htp_hvx_fast_softmax_f32;
static volatile softmax_fn_t p_leg_sm      = legacy_softmax_f32;
static volatile div16_fn_t   p_opt_div16   = hvx_div_f16_aaa;
static volatile div16_fn_t   p_opt_div16_u = hvx_div_f16_uuu;
static volatile div16_fn_t   p_leg_div16   = legacy_div_f16_aaa;
static volatile sum4_fn_t    p_opt_sum4    = sim_sum_rows_ne4;

static float    g_fsrc[2048 + 64] __attribute__((aligned(128)));
static float    g_fdst[2048 + 64] __attribute__((aligned(128)));
static _Float16 g_hsrc0[2048 + 128] __attribute__((aligned(128)));
static _Float16 g_hsrc1[2048 + 128] __attribute__((aligned(128)));
static _Float16 g_hdst[2048 + 128]  __attribute__((aligned(128)));

static const float SENTINEL_F32 = -54321.25f;

static int run_parity(void) {
    static double ref[2048];
    int fails = 0;

    // 1. Softmax FP32 parity (out-of-place, in-place, -INFINITY masks, all-equal, tails)
    const uint32_t sm_sizes[] = { 17u, 32u, 64u, 145u, 256u, 512u, 1024u };
    for (uint32_t si = 0; si < sizeof(sm_sizes) / sizeof(sm_sizes[0]); ++si) {
        volatile uint32_t vn = sm_sizes[si];
        uint32_t n = vn;
        uint32_t seed = 1000u + si;
        for (uint32_t i = 0; i < n; ++i) {
            seed = seed * 1664525u + 1013904223u;
            g_fsrc[i] = -15.0f + 30.0f * ((float) (seed & 0x00ffffffu) / (float) 0x01000000u);
        }
        // Inject -INFINITY masked lanes on every odd size
        if ((si & 1u) != 0u && n >= 16u) {
            g_fsrc[0]     = -INFINITY;
            g_fsrc[7]     = -INFINITY;
            g_fsrc[n - 1] = -INFINITY;
        }
        double mx = -INFINITY;
        for (uint32_t i = 0; i < n; ++i) if ((double) g_fsrc[i] > mx) mx = (double) g_fsrc[i];
        double sum = 0.0;
        for (uint32_t i = 0; i < n; ++i) {
            ref[i] = isinf(g_fsrc[i]) ? 0.0 : exp((double) g_fsrc[i] - mx);
            sum += ref[i];
        }
        for (uint32_t i = 0; i < n; ++i) ref[i] /= sum;

        for (uint32_t i = 0; i < n + 32u; ++i) g_fdst[i] = SENTINEL_F32;
        p_opt_sm((const uint8_t *) g_fsrc, (uint8_t *) g_fdst, (int) n);
        for (uint32_t i = 0; i < n; ++i) {
            if (isnan(g_fdst[i]) || isinf(g_fdst[i]) || fabs((double) g_fdst[i] - ref[i]) > 2e-6) {
                printf("FAIL [softmax_f32] n=%u i=%u got=%.7g ref=%.7g\n", (unsigned) n, (unsigned) i, (double) g_fdst[i], ref[i]);
                fails++;
                break;
            }
        }
        const uint32_t row_al_elems = (n + 31u) & ~31u;
        if (g_fdst[row_al_elems] != SENTINEL_F32) {
            printf("FAIL [softmax_f32] tail sentinel overwritten n=%u\n", (unsigned) n);
            fails++;
        }

        // In-place test
        for (uint32_t i = 0; i < n + 32u; ++i) g_fdst[i] = SENTINEL_F32;
        memcpy(g_fdst, g_fsrc, n * sizeof(float));
        p_opt_sm((const uint8_t *) g_fdst, (uint8_t *) g_fdst, (int) n);
        for (uint32_t i = 0; i < n; ++i) {
            if (isnan(g_fdst[i]) || isinf(g_fdst[i]) || fabs((double) g_fdst[i] - ref[i]) > 2e-6) {
                printf("FAIL [softmax_f32_inplace] n=%u i=%u got=%.7g ref=%.7g\n", (unsigned) n, (unsigned) i, (double) g_fdst[i], ref[i]);
                fails++;
                break;
            }
        }
    }

    // 2. hvx_div_f16 parity (aligned aaa + unaligned uuu, tails, negative/small values)
    const uint32_t d_sizes[] = { 17u, 64u, 145u, 512u, 1024u };
    for (uint32_t si = 0; si < 5u; ++si) {
        volatile uint32_t vn = d_sizes[si];
        uint32_t n = vn;
        uint32_t seed = 2000u + si;
        for (uint32_t i = 0; i < n + 64u; ++i) {
            seed = seed * 1664525u + 1013904223u;
            float a = -20.0f + 40.0f * ((float) (seed & 0x00ffffffu) / (float) 0x01000000u);
            seed = seed * 1664525u + 1013904223u;
            float b = 0.25f + 15.0f * ((float) (seed & 0x00ffffffu) / (float) 0x01000000u);
            if ((seed & 1u) != 0u) b = -b;
            g_hsrc0[i] = (_Float16) a;
            g_hsrc1[i] = (_Float16) b;
            g_hdst[i]  = (_Float16) -99.0f;
        }
        // Aligned (aaa)
        p_opt_div16((uint8_t *) g_hdst, (const uint8_t *) g_hsrc0, (const uint8_t *) g_hsrc1, n);
        for (uint32_t i = 0; i < n; ++i) {
            double r   = (double) g_hsrc0[i] / (double) g_hsrc1[i];
            double got = (double) g_hdst[i];
            if (isnan(got) || isinf(got) || fabs(got - r) > 2e-2 * (1.0 + fabs(r))) {
                printf("FAIL [div_f16_aaa] n=%u i=%u got=%g ref=%g\n", (unsigned) n, (unsigned) i, got, r);
                fails++;
                break;
            }
        }
        if ((float) g_hdst[n] != -99.0f) {
            printf("FAIL [div_f16_aaa] tail sentinel overwritten n=%u\n", (unsigned) n);
            fails++;
        }
        // Unaligned (uuu, offset +1 element = +2 bytes)
        for (uint32_t i = 0; i < n + 64u; ++i) g_hdst[i] = (_Float16) -99.0f;
        p_opt_div16_u((uint8_t *) (g_hdst + 1), (const uint8_t *) (g_hsrc0 + 1), (const uint8_t *) (g_hsrc1 + 1), n);
        for (uint32_t i = 0; i < n; ++i) {
            double r   = (double) g_hsrc0[i + 1] / (double) g_hsrc1[i + 1];
            double got = (double) g_hdst[i + 1];
            if (isnan(got) || isinf(got) || fabs(got - r) > 2e-2 * (1.0 + fabs(r))) {
                printf("FAIL [div_f16_uuu] n=%u i=%u got=%g ref=%g\n", (unsigned) n, (unsigned) i, got, r);
                fails++;
                break;
            }
        }
        if ((float) g_hdst[n + 1] != -99.0f) {
            printf("FAIL [div_f16_uuu] tail sentinel overwritten n=%u\n", (unsigned) n);
            fails++;
        }
    }

    // 3. M-RoPE & RoPE cache init parity (IMROPE mod3, contiguous MROPE, standard RoPE)
    {
        static float theta_powers[32] __attribute__((aligned(128)));
        static float cache[256]       __attribute__((aligned(128)));
        const float theta_scale = powf(10000.0f, -2.0f / 128.0f);
        float p = 1.0f;
        for (uint32_t k = 0; k < 32u; ++k) { theta_powers[k] = p; p *= theta_scale; }
        const float theta_scale_32 = p;
        float corr_dims[2] = { 0.0f, 0.0f };
        const int32_t sections_im[4] = { 22, 22, 22, 0 };
        const int32_t sections_ct[4] = { 16, 24, 24, 0 };

        // 3a. IMROPE mod3 (n_cache=128 -> 2 HVX blocks)
        sim_mrope_cache_init(7.0f, 3.0f, 5.0f, 0.0f, sections_im, true, false,
                             1.0f, NULL, corr_dims, 128u, 0.0f, 1.0f,
                             cache, theta_scale, theta_powers, theta_scale_32);
        for (uint32_t k = 0; k < 64u; ++k) {
            double pos = (k % 3u == 0u) ? 7.0 : (k % 3u == 1u) ? 3.0 : 5.0;
            double th  = pos * pow((double) theta_scale, (double) k);
            uint32_t blk = k / 32u, lane = k % 32u;
            double c_got = cache[blk * 64u + lane];
            double s_got = cache[blk * 64u + 32u + lane];
            if (isnan(c_got) || isnan(s_got) || fabs(c_got - cos(th)) > 2e-5 || fabs(s_got - sin(th)) > 2e-5) {
                printf("FAIL [mrope_imrope] k=%u cos=(%g,%g) sin=(%g,%g)\n", (unsigned) k, c_got, cos(th), s_got, sin(th));
                fails++;
                break;
            }
        }

        // 3b. Contiguous MROPE (n_cache=128)
        sim_mrope_cache_init(11.0f, 2.0f, 9.0f, 0.0f, sections_ct, false, false,
                             1.0f, NULL, corr_dims, 128u, 0.0f, 1.0f,
                             cache, theta_scale, theta_powers, theta_scale_32);
        for (uint32_t k = 0; k < 64u; ++k) {
            double pos = (k < 16u) ? 11.0 : (k < 40u) ? 2.0 : 9.0;
            double th  = pos * pow((double) theta_scale, (double) k);
            uint32_t blk = k / 32u, lane = k % 32u;
            double c_got = cache[blk * 64u + lane];
            double s_got = cache[blk * 64u + 32u + lane];
            if (isnan(c_got) || isnan(s_got) || fabs(c_got - cos(th)) > 2e-5 || fabs(s_got - sin(th)) > 2e-5) {
                printf("FAIL [mrope_contig] k=%u cos=(%g,%g) sin=(%g,%g)\n", (unsigned) k, c_got, cos(th), s_got, sin(th));
                fails++;
                break;
            }
        }

        // 3c. Standard RoPE (n_cache=128)
        sim_rope_cache_init(13.0f, 1.0f, NULL, corr_dims, 128u, 0.0f, 1.0f,
                            cache, theta_scale, theta_powers, theta_scale_32);
        for (uint32_t k = 0; k < 64u; ++k) {
            double th  = 13.0 * pow((double) theta_scale, (double) k);
            uint32_t blk = k / 32u, lane = k % 32u;
            double c_got = cache[blk * 64u + lane];
            double s_got = cache[blk * 64u + 32u + lane];
            if (isnan(c_got) || isnan(s_got) || fabs(c_got - cos(th)) > 2e-5 || fabs(s_got - sin(th)) > 2e-5) {
                printf("FAIL [rope_std] k=%u cos=(%g,%g) sin=(%g,%g)\n", (unsigned) k, c_got, cos(th), s_got, sin(th));
                fails++;
                break;
            }
        }

        // 3d. Vision M-RoPE (d_head=72 -> n_pairs=36, non-64-aligned tail k=32..35, indep_sects=true)
        {
            static float vis_theta_powers[128] __attribute__((aligned(128)));
            const int32_t sections_vis[4] = { 18, 18, 18, 18 };
            const float vis_scale = powf(10000.0f, -2.0f / 36.0f); // n_dims=72, sect_dims=36
            const uint32_t n_pairs = 36u;
            const uint32_t sect_dims = 72u;
            for (uint32_t k = 0; k < 64u; ++k) {
                if (k < n_pairs) {
                    const uint32_t s = k % (uint32_t) sections_vis[0];
                    vis_theta_powers[k] = powf(vis_scale, (float) s);
                } else {
                    vis_theta_powers[k] = 0.0f;
                }
            }
            (void) sect_dims;
            // Extern declaration via TU2 wrapper
            extern void sim_mrope_cache_init_ex(float, float, float, float, const int32_t[4], bool, bool,
                                                float, const float *, float *, uint32_t, float, float,
                                                float *, float, const float *, float, const float *);
            sim_mrope_cache_init_ex(17.0f, 43.0f, 0.0f, 0.0f, sections_vis, false, true,
                                    1.0f, NULL, corr_dims, 72u, 0.0f, 1.0f,
                                    cache, vis_scale, theta_powers, theta_scale_32, vis_theta_powers);
            for (uint32_t k = 0; k < n_pairs; ++k) {
                const double pos = (k < 18u) ? 17.0 : 43.0;
                const uint32_t s = k % 18u;
                const double th  = pos * pow((double) vis_scale, (double) s);
                const uint32_t blk = k / 32u, lane = k % 32u;
                const double c_got = cache[blk * 64u + lane];
                const double s_got = cache[blk * 64u + 32u + lane];
                if (isnan(c_got) || isnan(s_got) || fabs(c_got - cos(th)) > 2e-5 || fabs(s_got - sin(th)) > 2e-5) {
                    printf("FAIL [mrope_vision_72] k=%u cos=(%g,%g) sin=(%g,%g)\n", (unsigned) k, c_got, cos(th), s_got, sin(th));
                    fails++;
                    break;
                }
            }
        }

        // 3e. Standard RoPE with non-64-aligned tail (n_cache=72 -> n_pairs=36)
        {
            sim_rope_cache_init(29.0f, 1.0f, NULL, corr_dims, 72u, 0.0f, 1.0f,
                                cache, theta_scale, theta_powers, theta_scale_32);
            for (uint32_t k = 0; k < 36u; ++k) {
                const double th  = 29.0 * pow((double) theta_scale, (double) k);
                const uint32_t blk = k / 32u, lane = k % 32u;
                const double c_got = cache[blk * 64u + lane];
                const double s_got = cache[blk * 64u + 32u + lane];
                if (isnan(c_got) || isnan(s_got) || fabs(c_got - cos(th)) > 2e-5 || fabs(s_got - sin(th)) > 2e-5) {
                    printf("FAIL [rope_std_72] k=%u cos=(%g,%g) sin=(%g,%g)\n", (unsigned) k, c_got, cos(th), s_got, sin(th));
                    fails++;
                    break;
                }
            }
        }

        // 3f. Long-context RoPE range-reduction parity (4K..200K + negative pos)
        {
            const float long_pos[] = { 4096.0f, 32768.0f, 65536.0f, 131071.0f, 131072.0f, -131072.0f, 200000.0f };
            for (uint32_t pi = 0; pi < sizeof(long_pos) / sizeof(long_pos[0]); ++pi) {
                const float pos = long_pos[pi];
#if __HVX_ARCH__ >= 79
                const double tol = 5e-6;
#else
                // v73/v75 Vqf32 has 23-bit magnitude (1 bit less than IEEE f32), giving a
                // hardware subtraction floor of ~2^-23 * |pos| (~1.56e-2 at 128K).
                const double tol = 2.5e-7 * fabs((double) pos) + 5e-6;
#endif
                sim_rope_cache_init(pos, 1.0f, NULL, corr_dims, 128u, 0.0f, 1.0f,
                                    cache, theta_scale, theta_powers, theta_scale_32);
                double max_err = 0.0;
                int pos_fail = 0;
                for (uint32_t k = 0; k < 64u; ++k) {
                    const uint32_t blk = k / 32u, lane = k % 32u;
                    const float th_blk = (blk == 0u) ? pos : (pos * theta_scale_32);
                    const double th = (double) (th_blk * theta_powers[lane]);
                    const double c_got = cache[blk * 64u + lane];
                    const double s_got = cache[blk * 64u + 32u + lane];
                    const double ec = fabs(c_got - cos(th));
                    const double es = fabs(s_got - sin(th));
                    if (ec > max_err) max_err = ec;
                    if (es > max_err) max_err = es;
                    if (!pos_fail && (isnan(c_got) || isnan(s_got) || ec > tol || es > tol)) {
                        printf("FAIL [rope_long_ctx] pos=%.0f k=%u cos=(%.7g,%.7g) sin=(%.7g,%.7g) err=%.3e tol=%.3e\n",
                               (double) pos, (unsigned) k, c_got, cos(th), s_got, sin(th), ec > es ? ec : es, tol);
                        fails++;
                        pos_fail = 1;
                    }
                }
                printf("INFO [rope_long_ctx] pos=%8.0f max_abs_err=%.3e\n", (double) pos, max_err);
            }
        }

        // 3g. YaRN RoPE parity (ext_factor != 0: d=128 & d=72 tail, with/without freq_factors, degenerate corr_dims)
        {
            static float ff_yarn[64] __attribute__((aligned(128)));
            for (uint32_t k = 0; k < 64u; ++k) {
                ff_yarn[k] = 1.0f + 0.05f * (float) (k % 13u);
            }
            float yarn_corr[2]     = { 12.0f, 44.0f };
            float yarn_corr_deg[2] = { 16.0f, 16.0f };
            const float yarn_fs = 0.25f;
            const float yarn_ef = 1.0f;
            const double mscale_ref = 1.0 * (1.0 + 0.1 * log(1.0 / (double) yarn_fs));

            const uint32_t yarn_dims[2] = { 128u, 72u };
            for (uint32_t di = 0; di < 2u; ++di) {
                const uint32_t d = yarn_dims[di];
                const uint32_t n_pairs = d / 2u;
                for (int use_ff = 0; use_ff <= 1; ++use_ff) {
                    const float * ff_ptr = use_ff ? ff_yarn : NULL;
                    sim_rope_cache_init(37.0f, yarn_fs, ff_ptr, yarn_corr, d, yarn_ef, 1.0f,
                                        cache, theta_scale, theta_powers, theta_scale_32);
                    for (uint32_t k = 0; k < n_pairs; ++k) {
                        const double ff = ff_ptr ? (double) ff_ptr[k] : 1.0;
                        const double th_ext = (37.0 * pow((double) theta_scale, (double) k)) / ff;
                        const double th_int = (double) yarn_fs * th_ext;
                        const double y = ((double) k - (double) yarn_corr[0]) / fmax(0.001, (double) (yarn_corr[1] - yarn_corr[0]));
                        const double ramp_mix = (1.0 - fmin(1.0, fmax(0.0, y))) * (double) yarn_ef;
                        const double th = th_int * (1.0 - ramp_mix) + th_ext * ramp_mix;
                        const uint32_t blk = k / 32u, lane = k % 32u;
                        const double c_got = cache[blk * 64u + lane];
                        const double s_got = cache[blk * 64u + 32u + lane];
                        if (isnan(c_got) || isnan(s_got) ||
                            fabs(c_got - cos(th) * mscale_ref) > 5e-5 ||
                            fabs(s_got - sin(th) * mscale_ref) > 5e-5) {
                            printf("FAIL [rope_yarn_d%u_ff%d] k=%u cos=(%g,%g) sin=(%g,%g)\n",
                                   (unsigned) d, use_ff, (unsigned) k,
                                   c_got, cos(th) * mscale_ref, s_got, sin(th) * mscale_ref);
                            fails++;
                            break;
                        }
                    }
                }
            }

            // Degenerate corr_dims (low == high)
            sim_rope_cache_init(23.0f, yarn_fs, NULL, yarn_corr_deg, 128u, yarn_ef, 1.0f,
                                cache, theta_scale, theta_powers, theta_scale_32);
            for (uint32_t k = 0; k < 64u; ++k) {
                const double th_ext = 23.0 * pow((double) theta_scale, (double) k);
                const double th_int = (double) yarn_fs * th_ext;
                const double y = ((double) k - (double) yarn_corr_deg[0]) / 0.001;
                const double ramp_mix = (1.0 - fmin(1.0, fmax(0.0, y))) * (double) yarn_ef;
                const double th = th_int * (1.0 - ramp_mix) + th_ext * ramp_mix;
                const uint32_t blk = k / 32u, lane = k % 32u;
                const double c_got = cache[blk * 64u + lane];
                const double s_got = cache[blk * 64u + 32u + lane];
                if (isnan(c_got) || isnan(s_got) ||
                    fabs(c_got - cos(th) * mscale_ref) > 5e-5 ||
                    fabs(s_got - sin(th) * mscale_ref) > 5e-5) {
                    printf("FAIL [rope_yarn_deg] k=%u cos=(%g,%g) sin=(%g,%g)\n",
                           (unsigned) k, c_got, cos(th) * mscale_ref, s_got, sin(th) * mscale_ref);
                    fails++;
                    break;
                }
            }

            // 3h. YaRN M-RoPE parity (contig, IMROPE mod3 fast, IMROPE general fallback, Vision d=72)
            sim_mrope_cache_init(11.0f, 2.0f, 9.0f, 0.0f, sections_ct, false, false,
                                 yarn_fs, NULL, yarn_corr, 128u, yarn_ef, 1.0f,
                                 cache, theta_scale, theta_powers, theta_scale_32);
            for (uint32_t k = 0; k < 64u; ++k) {
                const double pos = (k < 16u) ? 11.0 : (k < 40u) ? 2.0 : 9.0;
                const double th_ext = pos * pow((double) theta_scale, (double) k);
                const double th_int = (double) yarn_fs * th_ext;
                const double y = ((double) k - (double) yarn_corr[0]) / (double) (yarn_corr[1] - yarn_corr[0]);
                const double ramp_mix = (1.0 - fmin(1.0, fmax(0.0, y))) * (double) yarn_ef;
                const double th = th_int * (1.0 - ramp_mix) + th_ext * ramp_mix;
                const uint32_t blk = k / 32u, lane = k % 32u;
                const double c_got = cache[blk * 64u + lane];
                const double s_got = cache[blk * 64u + 32u + lane];
                if (isnan(c_got) || isnan(s_got) ||
                    fabs(c_got - cos(th) * mscale_ref) > 5e-5 ||
                    fabs(s_got - sin(th) * mscale_ref) > 5e-5) {
                    printf("FAIL [mrope_yarn_contig] k=%u cos=(%g,%g) sin=(%g,%g)\n",
                           (unsigned) k, c_got, cos(th) * mscale_ref, s_got, sin(th) * mscale_ref);
                    fails++;
                    break;
                }
            }

            sim_mrope_cache_init(7.0f, 3.0f, 5.0f, 0.0f, sections_im, true, false,
                                 yarn_fs, NULL, yarn_corr, 128u, yarn_ef, 1.0f,
                                 cache, theta_scale, theta_powers, theta_scale_32);
            for (uint32_t k = 0; k < 64u; ++k) {
                const double pos = (k % 3u == 0u) ? 7.0 : (k % 3u == 1u) ? 3.0 : 5.0;
                const double th_ext = pos * pow((double) theta_scale, (double) k);
                const double th_int = (double) yarn_fs * th_ext;
                const double y = ((double) k - (double) yarn_corr[0]) / (double) (yarn_corr[1] - yarn_corr[0]);
                const double ramp_mix = (1.0 - fmin(1.0, fmax(0.0, y))) * (double) yarn_ef;
                const double th = th_int * (1.0 - ramp_mix) + th_ext * ramp_mix;
                const uint32_t blk = k / 32u, lane = k % 32u;
                const double c_got = cache[blk * 64u + lane];
                const double s_got = cache[blk * 64u + 32u + lane];
                if (isnan(c_got) || isnan(s_got) ||
                    fabs(c_got - cos(th) * mscale_ref) > 5e-5 ||
                    fabs(s_got - sin(th) * mscale_ref) > 5e-5) {
                    printf("FAIL [mrope_yarn_imrope] k=%u cos=(%g,%g) sin=(%g,%g)\n",
                           (unsigned) k, c_got, cos(th) * mscale_ref, s_got, sin(th) * mscale_ref);
                    fails++;
                    break;
                }
            }

            // General fallback path (3 * sections[1] = 60 < 64) with freq_factors
            const int32_t sections_im_gen[4] = { 24, 20, 20, 0 };
            sim_mrope_cache_init(7.0f, 3.0f, 5.0f, 9.0f, sections_im_gen, true, false,
                                 yarn_fs, ff_yarn, yarn_corr, 128u, yarn_ef, 1.0f,
                                 cache, theta_scale, theta_powers, theta_scale_32);
            for (uint32_t k = 0; k < 64u; ++k) {
                double pos;
                if      (k % 3u == 0u && k < 72u) pos = 7.0;
                else if (k % 3u == 1u && k < 60u) pos = 3.0;
                else if (k % 3u == 2u && k < 60u) pos = 5.0;
                else                              pos = 9.0;
                const double th_ext = (pos * pow((double) theta_scale, (double) k)) / (double) ff_yarn[k];
                const double th_int = (double) yarn_fs * th_ext;
                const double y = ((double) k - (double) yarn_corr[0]) / (double) (yarn_corr[1] - yarn_corr[0]);
                const double ramp_mix = (1.0 - fmin(1.0, fmax(0.0, y))) * (double) yarn_ef;
                const double th = th_int * (1.0 - ramp_mix) + th_ext * ramp_mix;
                const uint32_t blk = k / 32u, lane = k % 32u;
                const double c_got = cache[blk * 64u + lane];
                const double s_got = cache[blk * 64u + 32u + lane];
                if (isnan(c_got) || isnan(s_got) ||
                    fabs(c_got - cos(th) * mscale_ref) > 5e-5 ||
                    fabs(s_got - sin(th) * mscale_ref) > 5e-5) {
                    printf("FAIL [mrope_yarn_gen] k=%u cos=(%g,%g) sin=(%g,%g)\n",
                           (unsigned) k, c_got, cos(th) * mscale_ref, s_got, sin(th) * mscale_ref);
                    fails++;
                    break;
                }
            }

            // Vision M-RoPE under YaRN (d=72, indep_sects=true, vis_theta_powers)
            static float vis_tp_yarn[128] __attribute__((aligned(128)));
            const int32_t sections_vis_y[4] = { 18, 18, 18, 18 };
            const float vis_scale_y = powf(10000.0f, -2.0f / 36.0f);
            for (uint32_t k = 0; k < 64u; ++k) {
                vis_tp_yarn[k] = (k < 36u) ? powf(vis_scale_y, (float) (k % 18u)) : 0.0f;
            }
            extern void sim_mrope_cache_init_ex(float, float, float, float, const int32_t[4], bool, bool,
                                                float, const float *, float *, uint32_t, float, float,
                                                float *, float, const float *, float, const float *);
            sim_mrope_cache_init_ex(17.0f, 43.0f, 0.0f, 0.0f, sections_vis_y, false, true,
                                    yarn_fs, NULL, yarn_corr, 72u, yarn_ef, 1.0f,
                                    cache, vis_scale_y, theta_powers, theta_scale_32, vis_tp_yarn);
            for (uint32_t k = 0; k < 36u; ++k) {
                const double pos = (k < 18u) ? 17.0 : 43.0;
                const double th_ext = pos * pow((double) vis_scale_y, (double) (k % 18u));
                const double th_int = (double) yarn_fs * th_ext;
                const double y = ((double) k - (double) yarn_corr[0]) / (double) (yarn_corr[1] - yarn_corr[0]);
                const double ramp_mix = (1.0 - fmin(1.0, fmax(0.0, y))) * (double) yarn_ef;
                const double th = th_int * (1.0 - ramp_mix) + th_ext * ramp_mix;
                const uint32_t blk = k / 32u, lane = k % 32u;
                const double c_got = cache[blk * 64u + lane];
                const double s_got = cache[blk * 64u + 32u + lane];
                if (isnan(c_got) || isnan(s_got) ||
                    fabs(c_got - cos(th) * mscale_ref) > 5e-5 ||
                    fabs(s_got - sin(th) * mscale_ref) > 5e-5) {
                    printf("FAIL [mrope_yarn_vision_72] k=%u cos=(%g,%g) sin=(%g,%g)\n",
                           (unsigned) k, c_got, cos(th) * mscale_ref, s_got, sin(th) * mscale_ref);
                    fails++;
                    break;
                }
            }
        }
    }

    // 4. sum_rows_ne4_block_hvx parity (clamp=0/1, tails)
    {
        const uint32_t cnts[] = { 1u, 31u, 32u, 33u, 145u, 512u };
        for (uint32_t ci = 0; ci < 6u; ++ci) {
            volatile uint32_t vc = cnts[ci];
            uint32_t cnt = vc;
            uint32_t seed = 3000u + ci;
            for (uint32_t i = 0; i < cnt * 4u; ++i) {
                seed = seed * 1664525u + 1013904223u;
                g_fsrc[i] = -3.0f + 6.0f * ((float) (seed & 0x00ffffffu) / (float) 0x01000000u);
            }
            for (int cl = 0; cl <= 1; ++cl) {
                for (uint32_t i = 0; i < cnt + 32u; ++i) g_fdst[i] = SENTINEL_F32;
                p_opt_sum4(g_fsrc, g_fdst, cnt, cl != 0, -1.5f, 1.5f);
                for (uint32_t i = 0; i < cnt; ++i) {
                    const float * r = g_fsrc + i * 4u;
                    float exp_v = (r[0] + r[1]) + (r[2] + r[3]);
                    if (cl) exp_v = exp_v < -1.5f ? -1.5f : (exp_v > 1.5f ? 1.5f : exp_v);
                    if (isnan(g_fdst[i]) || fabsf(g_fdst[i] - exp_v) > 1e-6f) {
                        printf("FAIL [sum_rows_ne4] cnt=%u cl=%d i=%u got=%g ref=%g\n",
                               (unsigned) cnt, cl, (unsigned) i, (double) g_fdst[i], (double) exp_v);
                        fails++;
                        break;
                    }
                }
                if (g_fdst[cnt] != SENTINEL_F32) {
                    printf("FAIL [sum_rows_ne4] tail sentinel overwritten cnt=%u\n", (unsigned) cnt);
                    fails++;
                }
            }
        }
    }

    return fails;
}

static void run_bench(void) {
    uint32_t seed = 42u;
    for (uint32_t i = 0; i < 2048u; ++i) {
        seed = seed * 1664525u + 1013904223u;
        g_fsrc[i]  = -6.0f + 12.0f * ((float) (seed & 0x00ffffffu) / (float) 0x01000000u);
        g_hsrc0[i] = (_Float16) g_fsrc[i];
        g_hsrc1[i] = (_Float16) (0.5f + 4.0f * ((float) ((seed >> 8) & 0xffffu) / 65536.0f));
    }

    const int REPS = 4;
    volatile uint32_t vn256  = 256u;
    volatile uint32_t vn1024 = 1024u;
    uint32_t n256  = vn256;
    uint32_t n1024 = vn1024;

    // Softmax n=256 (MoE Router shape)
    p_leg_sm((const uint8_t *) g_fsrc, (uint8_t *) g_fdst, (int) n256);
    uint64_t t0 = hexagon_sim_read_pcycles();
    for (int r = 0; r < REPS; ++r) p_leg_sm((const uint8_t *) g_fsrc, (uint8_t *) g_fdst, (int) n256);
    uint64_t c_leg_sm256 = (hexagon_sim_read_pcycles() - t0) / REPS;

    p_opt_sm((const uint8_t *) g_fsrc, (uint8_t *) g_fdst, (int) n256);
    t0 = hexagon_sim_read_pcycles();
    for (int r = 0; r < REPS; ++r) p_opt_sm((const uint8_t *) g_fsrc, (uint8_t *) g_fdst, (int) n256);
    uint64_t c_opt_sm256 = (hexagon_sim_read_pcycles() - t0) / REPS;

    // Softmax n=1024 (Attention Softmax shape)
    p_leg_sm((const uint8_t *) g_fsrc, (uint8_t *) g_fdst, (int) n1024);
    t0 = hexagon_sim_read_pcycles();
    for (int r = 0; r < REPS; ++r) p_leg_sm((const uint8_t *) g_fsrc, (uint8_t *) g_fdst, (int) n1024);
    uint64_t c_leg_sm1024 = (hexagon_sim_read_pcycles() - t0) / REPS;

    p_opt_sm((const uint8_t *) g_fsrc, (uint8_t *) g_fdst, (int) n1024);
    t0 = hexagon_sim_read_pcycles();
    for (int r = 0; r < REPS; ++r) p_opt_sm((const uint8_t *) g_fsrc, (uint8_t *) g_fdst, (int) n1024);
    uint64_t c_opt_sm1024 = (hexagon_sim_read_pcycles() - t0) / REPS;

    // hvx_div_f16 n=1024 (16 HVX vectors)
    p_leg_div16((uint8_t *) g_hdst, (const uint8_t *) g_hsrc0, (const uint8_t *) g_hsrc1, n1024);
    t0 = hexagon_sim_read_pcycles();
    for (int r = 0; r < REPS; ++r) p_leg_div16((uint8_t *) g_hdst, (const uint8_t *) g_hsrc0, (const uint8_t *) g_hsrc1, n1024);
    uint64_t c_leg_div16 = (hexagon_sim_read_pcycles() - t0) / REPS;

    p_opt_div16((uint8_t *) g_hdst, (const uint8_t *) g_hsrc0, (const uint8_t *) g_hsrc1, n1024);
    t0 = hexagon_sim_read_pcycles();
    for (int r = 0; r < REPS; ++r) p_opt_div16((uint8_t *) g_hdst, (const uint8_t *) g_hsrc0, (const uint8_t *) g_hsrc1, n1024);
    uint64_t c_opt_div16 = (hexagon_sim_read_pcycles() - t0) / REPS;

    // rope_cache_init d=128 at pos=131072
    static float bench_tp[32]    __attribute__((aligned(128)));
    static float bench_cache[256] __attribute__((aligned(128)));
    const float bench_ts = powf(10000.0f, -2.0f / 128.0f);
    float bp = 1.0f;
    for (uint32_t k = 0; k < 32u; ++k) { bench_tp[k] = bp; bp *= bench_ts; }
    const float bench_ts32 = bp;
    float bench_cd[2] = { 0.0f, 0.0f };
    sim_rope_cache_init(131072.0f, 1.0f, NULL, bench_cd, 128u, 0.0f, 1.0f,
                        bench_cache, bench_ts, bench_tp, bench_ts32);
    t0 = hexagon_sim_read_pcycles();
    for (int r = 0; r < REPS; ++r) {
        sim_rope_cache_init(131072.0f, 1.0f, NULL, bench_cd, 128u, 0.0f, 1.0f,
                            bench_cache, bench_ts, bench_tp, bench_ts32);
    }
    uint64_t c_rope128 = (hexagon_sim_read_pcycles() - t0) / REPS;

    printf("BENCH softmax_f32(256):  leg=%llu opt=%llu speedup=%.2fx\n",
           (unsigned long long) c_leg_sm256, (unsigned long long) c_opt_sm256,
           (double) c_leg_sm256 / (double) (c_opt_sm256 ? c_opt_sm256 : 1));
    printf("BENCH softmax_f32(1024): leg=%llu opt=%llu speedup=%.2fx\n",
           (unsigned long long) c_leg_sm1024, (unsigned long long) c_opt_sm1024,
           (double) c_leg_sm1024 / (double) (c_opt_sm1024 ? c_opt_sm1024 : 1));
    printf("BENCH div_f16(1024):     leg=%llu opt=%llu speedup=%.2fx\n",
           (unsigned long long) c_leg_div16, (unsigned long long) c_opt_div16,
           (double) c_leg_div16 / (double) (c_opt_div16 ? c_opt_div16 : 1));
    printf("BENCH rope_cache(128):   pcycles=%llu\n", (unsigned long long) c_rope128);
}

int main(int argc, char ** argv) {
    bool bench_only = (argc > 1 && strcmp(argv[1], "--bench-only") == 0);
    if (bench_only) {
        run_bench();
        printf("test-hvx-div-softmax-rope-sum-sim: BENCH_PASS\n");
        return 0;
    }
    int fails = run_parity();
    if (fails != 0) {
        printf("test-hvx-div-softmax-rope-sum-sim: FAIL (%d errors)\n", fails);
        return 1;
    }
    printf("test-hvx-div-softmax-rope-sum-sim: PASS\n");
    return 0;
}

#endif
