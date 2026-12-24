// Multi-arch Hexagon simulator parity & cycle benchmark for HVX activation,
// GDN gate/beta prep, softplus, GELU_ERF, and GLU spill-elimination kernels.
//
// Compiled in two translation units linked together:
//   1. Default (main TU): includes production unary-ops.c (and hvx-sigmoid.h / hvx-erf.h)
//      + legacy reference loops for apples-to-apples cycle comparison.
//   2. -DTEST_GLU_DRIVER: includes production glu-ops.c and exports indirect
//      entry points for SwiGLU (f32/f16/clamp/oai) and GeGLU (f32/quick/erf).

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef TEST_GLU_DRIVER

#include "sim-stubs.h"
#include "glu-ops.c"

void sim_glu_swiglu_f32(float * dst, const float * s0, const float * s1, uint32_t n) {
    const uint32_t epv = 128u / sizeof(float);
    if ((n & (epv - 1u)) == 0u) {
        hvx_swiglu_f32_vec((HVX_Vector *) dst, (const HVX_Vector *) s0, (const HVX_Vector *) s1, n / epv);
    } else {
        glu_sigmoid_f32_row((uint8_t *) dst, (const uint8_t *) s0, n);
        glu_mul_mul_f32_row((uint8_t *) dst, (const uint8_t *) s0, (const uint8_t *) dst, (const uint8_t *) s1, n);
    }
}

void sim_glu_swiglu_clamp_f32(float * dst, float * s0, float * s1, uint32_t n, float limit) {
    glu_clamp_prep_f32_row((uint8_t *) s0, (uint8_t *) s1, n, limit);
    glu_sigmoid_f32_row((uint8_t *) dst, (const uint8_t *) s0, n);
    glu_mul_mul_f32_row((uint8_t *) dst, (const uint8_t *) s0, (const uint8_t *) dst, (const uint8_t *) s1, n);
}

void sim_glu_swiglu_oai_f32(float * dst, float * s0, float * s1, uint32_t n, float alpha, float limit) {
    glu_oai_prep_f32_row((uint8_t *) dst, (uint8_t *) s0, (uint8_t *) s1, n, alpha, limit);
    glu_sigmoid_f32_row((uint8_t *) dst, (const uint8_t *) dst, n);
    glu_mul_mul_f32_row((uint8_t *) dst, (const uint8_t *) s0, (const uint8_t *) dst, (const uint8_t *) s1, n);
}

void sim_glu_geglu_f32(float * dst, const float * s0, const float * s1, uint32_t n) {
    hvx_geglu_f32_aa((uint8_t *) dst, (const uint8_t *) s0, (const uint8_t *) s1, n);
}

void sim_glu_geglu_quick_f32(float * dst, const float * s0, const float * s1, uint32_t n) {
    hvx_geglu_quick_f32_aa((uint8_t *) dst, (const uint8_t *) s0, (const uint8_t *) s1, n);
}

void sim_glu_geglu_erf_f32(float * dst, const float * s0, const float * s1, uint32_t n) {
    hvx_geglu_erf_f32_aa((uint8_t *) dst, (const uint8_t *) s0, (const uint8_t *) s1, n);
}

void sim_glu_swiglu_f16(_Float16 * dst, const _Float16 * s0, const _Float16 * s1, uint32_t n) {
    glu_sigmoid_f16_row((uint8_t *) dst, (const uint8_t *) s0, n);
    glu_mul_mul_f16_row((uint8_t *) dst, (const uint8_t *) s0, (const uint8_t *) dst, (const uint8_t *) s1, n);
}

#else /* main TU: unary-ops.c + hvx-sigmoid.h + hvx-erf.h + parity & timing harness */

#include <hexagon_sim_timer.h>
#include "sim-stubs.h"
#include "unary-ops.c"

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

extern void sim_glu_swiglu_f32(float * dst, const float * s0, const float * s1, uint32_t n);
extern void sim_glu_swiglu_clamp_f32(float * dst, float * s0, float * s1, uint32_t n, float limit);
extern void sim_glu_swiglu_oai_f32(float * dst, float * s0, float * s1, uint32_t n, float alpha, float limit);
extern void sim_glu_geglu_f32(float * dst, const float * s0, const float * s1, uint32_t n);
extern void sim_glu_geglu_quick_f32(float * dst, const float * s0, const float * s1, uint32_t n);
extern void sim_glu_geglu_erf_f32(float * dst, const float * s0, const float * s1, uint32_t n);
extern void sim_glu_swiglu_f16(_Float16 * dst, const _Float16 * s0, const _Float16 * s1, uint32_t n);

// --- Legacy baseline kernels (pre-PR code patterns) for exact cycle speedup comparison ---
static __attribute__((noinline)) void legacy_sigmoid_f32(uint8_t * dst, const uint8_t * src, uint32_t n) {
    HVX_Vector *       vdst = (HVX_Vector *) dst;
    const HVX_Vector * vsrc = (const HVX_Vector *) src;
    const uint32_t nvec = n / 32u;
    const uint32_t nloe = n % 32u;
    const HVX_Vector one     = hvx_vec_splat_f32(1.0f);
    const HVX_Vector max_exp = hvx_vec_splat_f32(87.0f);
    const HVX_Vector min_exp = hvx_vec_splat_f32(-87.0f);
    uint32_t i = 0;
    _Pragma("unroll(4)")
    for (; i < nvec; i++) {
        vdst[i] = hvx_vec_fast_sigmoid_f32_guard(vsrc[i], one, max_exp, min_exp);
    }
    if (nloe) {
        hvx_vec_store_a((void *) &vdst[i], nloe * sizeof(float),
                        hvx_vec_fast_sigmoid_f32_guard(vsrc[i], one, max_exp, min_exp));
    }
}

static __attribute__((noinline)) void legacy_tanh_f32(uint8_t * dst, const uint8_t * src, uint32_t n) {
    HVX_Vector *       vdst = (HVX_Vector *) dst;
    const HVX_Vector * vsrc = (const HVX_Vector *) src;
    const uint32_t nvec = n / 32u;
    const uint32_t nloe = n % 32u;
    uint32_t i = 0;
    _Pragma("unroll(4)")
    for (; i < nvec; i++) {
        vdst[i] = hvx_vec_tanh_f32(vsrc[i]);
    }
    if (nloe) {
        hvx_vec_store_a((void *) &vdst[i], nloe * sizeof(float), hvx_vec_tanh_f32(vsrc[i]));
    }
}

static __attribute__((noinline)) HVX_Vector legacy_erf_f32(HVX_Vector x) {
    const HVX_Vector zero = hvx_vec_splat_f32(0.0f);
    const HVX_Vector ax = hvx_vec_abs_f32(x);
    HVX_Vector t = hvx_vec_inverse_f32(hvx_vec_add_f32_f32(
        hvx_vec_splat_f32(1.0f), hvx_vec_mul_f32_f32(hvx_vec_splat_f32(0.3275911f), ax)));
    HVX_Vector poly = hvx_vec_splat_f32(1.061405429f);
    poly = hvx_vec_add_f32_f32(hvx_vec_splat_f32(-1.453152027f), hvx_vec_mul_f32_f32(poly, t));
    poly = hvx_vec_add_f32_f32(hvx_vec_splat_f32(1.421413741f), hvx_vec_mul_f32_f32(poly, t));
    poly = hvx_vec_add_f32_f32(hvx_vec_splat_f32(-0.284496736f), hvx_vec_mul_f32_f32(poly, t));
    poly = hvx_vec_add_f32_f32(hvx_vec_splat_f32(0.254829592f), hvx_vec_mul_f32_f32(poly, t));
    const HVX_Vector exp_term = hvx_vec_exp_f32(hvx_vec_neg_f32(hvx_vec_mul_f32_f32(ax, ax)));
    HVX_Vector result = hvx_vec_sub_f32_f32(hvx_vec_splat_f32(1.0f),
        hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(poly, t), exp_term));
    const HVX_VectorPred neg = Q6_Q_vcmp_gt_VsfVsf(zero, x);
    return Q6_V_vmux_QVV(neg, hvx_vec_neg_f32(result), result);
}

static __attribute__((noinline)) void legacy_gelu_erf_f32(uint8_t * dst, const uint8_t * src, uint32_t n) {
    HVX_Vector *       vdst = (HVX_Vector *) dst;
    const HVX_Vector * vsrc = (const HVX_Vector *) src;
    const HVX_Vector scale = hvx_vec_splat_f32(0.7071067811865475f);
    const HVX_Vector half  = hvx_vec_splat_f32(0.5f);
    const HVX_Vector one   = hvx_vec_splat_f32(1.0f);
    const HVX_Vector max_x = hvx_vec_splat_f32(10.0f);
    const HVX_Vector min_x = hvx_vec_splat_f32(-10.0f);
    const uint32_t nvec = n / 32u;
    uint32_t i = 0;
    _Pragma("unroll(4)")
    for (; i < nvec; i++) {
        HVX_Vector x = vsrc[i];
        const HVX_VectorPred neg_large = Q6_Q_vcmp_gt_VsfVsf(min_x, x);
        const HVX_VectorPred pos_large = Q6_Q_vcmp_gt_VsfVsf(x, max_x);
        HVX_Vector x_calc = Q6_V_vmux_QVV(pos_large, max_x, Q6_V_vmux_QVV(neg_large, min_x, x));
        const HVX_Vector erf = legacy_erf_f32(hvx_vec_mul_f32_f32(x_calc, scale));
        HVX_Vector r = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(half, x_calc), hvx_vec_add_f32_f32(one, erf));
        r = Q6_V_vmux_QVV(neg_large, hvx_vec_splat_f32(0.0f), r);
        vdst[i] = Q6_V_vmux_QVV(pos_large, x, r);
    }
}

static __attribute__((noinline)) void legacy_gdn_gate_rows_h32_f32(uint8_t * restrict dst,
                                                                   const uint8_t * restrict src,
                                                                   const uint8_t * restrict bias,
                                                                   const uint8_t * restrict scale,
                                                                   uint32_t cb) {
    const HVX_Vector * v_src = (const HVX_Vector *) src;
    HVX_Vector *       v_dst = (HVX_Vector *) dst;
    const HVX_Vector vb     = *(const HVX_Vector *) bias;
    const HVX_Vector vs     = *(const HVX_Vector *) scale;
    const HVX_Vector twenty = hvx_vec_splat_f32(20.0f);
    const HVX_Vector one    = hvx_vec_splat_f32(1.0f);
    for (uint32_t r = 0; r < cb; ++r) {
        HVX_Vector x             = hvx_vec_add_f32_f32(v_src[r], vb);
        HVX_VectorPred pred_gt20 = Q6_Q_vcmp_gt_VsfVsf(x, twenty);
        HVX_Vector expx          = hvx_vec_exp_f32(x);
        HVX_Vector logv          = hvx_vec_log_f32(hvx_vec_add_f32_f32(one, expx));
        HVX_Vector sp            = Q6_V_vmux_QVV(pred_gt20, x, logv);
        v_dst[r]                 = hvx_vec_mul_f32_f32(sp, vs);
    }
}

static __attribute__((noinline)) void legacy_geglu_f32(uint8_t * restrict dst,
                                                       const uint8_t * restrict src0,
                                                       const uint8_t * restrict src1,
                                                       uint32_t n) {
    HVX_Vector * restrict vdst        = (HVX_Vector *) dst;
    const HVX_Vector * restrict vsrc0 = (const HVX_Vector *) src0;
    const HVX_Vector * restrict vsrc1 = (const HVX_Vector *) src1;
    const HVX_Vector v_c   = hvx_vec_splat_f32(0.044715f * 0.79788456080286535587989211986876f);
    const HVX_Vector v_s   = hvx_vec_splat_f32(0.79788456080286535587989211986876f);
    const HVX_Vector v_one = hvx_vec_splat_f32(1.0f);
    const HVX_Vector v_max = hvx_vec_splat_f32(87.0f);
    const HVX_Vector v_min = hvx_vec_splat_f32(-87.0f);
    const uint32_t nvec = n / 32u;
    _Pragma("unroll(4)")
    for (uint32_t i = 0; i < nvec; i++) {
        HVX_Vector x = vsrc0[i];
        HVX_Vector g = vsrc1[i];
        HVX_Vector inner = hvx_vec_mul_f32_f32(x, hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(x, x), v_c), v_s));
        HVX_Vector y2 = hvx_vec_add_f32_f32(inner, inner);
        HVX_Vector s = hvx_vec_fast_sigmoid_f32_guard_2it(y2, v_one, v_max, v_min);
        vdst[i] = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(x, s), g);
    }
}

static __attribute__((noinline)) void opt_sigmoid_f32_entry(uint8_t * d, const uint8_t * s, uint32_t n) {
    hvx_sigmoid_f32_aa(d, s, n);
}

static __attribute__((noinline)) void opt_tanh_f32_entry(uint8_t * d, const uint8_t * s, uint32_t n) {
    hvx_tanh_f32_aa(d, s, n);
}

static __attribute__((noinline)) void opt_sigmoid_f16_entry(uint8_t * d, const uint8_t * s, uint32_t n) {
    hvx_sigmoid_f16_aa(d, s, n);
}

static __attribute__((noinline)) void opt_tanh_f16_entry(uint8_t * d, const uint8_t * s, uint32_t n) {
    hvx_tanh_f16_aa(d, s, n);
}

// Indirect function pointers (prevent LTO/O3 constant-folding or inlining)
typedef void (*unary_fn_t)(uint8_t *, const uint8_t *, uint32_t);
typedef void (*gdn_h32_fn_t)(uint8_t *, const uint8_t *, const uint8_t *, const uint8_t *, uint32_t);
typedef void (*geglu_raw_fn_t)(uint8_t *, const uint8_t *, const uint8_t *, uint32_t);
typedef void (*glu_f32_fn_t)(float *, const float *, const float *, uint32_t);

static volatile unary_fn_t     p_opt_sig     = opt_sigmoid_f32_entry;
static volatile unary_fn_t     p_leg_sig     = legacy_sigmoid_f32;
static volatile unary_fn_t     p_opt_tanh    = opt_tanh_f32_entry;
static volatile unary_fn_t     p_leg_tanh    = legacy_tanh_f32;
static volatile unary_fn_t     p_opt_sig16   = opt_sigmoid_f16_entry;
static volatile unary_fn_t     p_opt_tanh16  = opt_tanh_f16_entry;
static volatile unary_fn_t     p_opt_gerf    = hvx_gelu_erf_f32_aa;
static volatile unary_fn_t     p_leg_gerf    = legacy_gelu_erf_f32;
static volatile unary_fn_t     p_opt_sp      = hvx_softplus_f32_aa;
static volatile gdn_h32_fn_t   p_opt_gdn32   = hvx_gdn_gate_rows_h32_f32;
static volatile gdn_h32_fn_t   p_leg_gdn32   = legacy_gdn_gate_rows_h32_f32;
static volatile gdn_h32_fn_t   p_opt_gdnrow  = hvx_gdn_gate_row_f32;
static volatile geglu_raw_fn_t p_leg_geglu   = legacy_geglu_f32;
static volatile glu_f32_fn_t   p_opt_geglu   = sim_glu_geglu_f32;
static volatile glu_f32_fn_t   p_opt_gegluq  = sim_glu_geglu_quick_f32;
static volatile glu_f32_fn_t   p_opt_gegluer = sim_glu_geglu_erf_f32;
static volatile glu_f32_fn_t   p_opt_swiglu  = sim_glu_swiglu_f32;

static float    g_src0[2048 + 64] __attribute__((aligned(128)));
static float    g_src1[2048 + 64] __attribute__((aligned(128)));
static float    g_dst[2048 + 64]  __attribute__((aligned(128)));
static float    g_bias[128]       __attribute__((aligned(128)));
static float    g_scale[128]      __attribute__((aligned(128)));
static _Float16 g_hsrc0[1024 + 64] __attribute__((aligned(128)));
static _Float16 g_hsrc1[1024 + 64] __attribute__((aligned(128)));
static _Float16 g_hdst[1024 + 64]  __attribute__((aligned(128)));

static const float SENTINEL_F32 = -12345.625f;

static double ref_sigmoid(double x) {
    if (x < -85.0) return 0.0;
    if (x > 85.0) return 1.0;
    return 1.0 / (1.0 + exp(-x));
}

static double ref_softplus(double x) {
    if (x > 20.0) return x;
    if (x < -87.0) return 0.0;
    return log(1.0 + exp(x));
}

static double ref_gelu_erf(double x) {
    if (x < -10.0) return 0.0;
    if (x > 10.0) return x;
    return 0.5 * x * (1.0 + erf(x * 0.7071067811865475244));
}

static double ref_gelu_tanh(double x) {
    const double inner = 0.79788456080286535588 * (x + 0.044715 * x * x * x);
    return 0.5 * x * (1.0 + tanh(inner));
}

static void check_f32(const char * tag, const float * got, const double * ref, uint32_t n,
                      double abs_tol, double rel_tol, int * fails) {
    double max_abs = 0.0, max_rel = 0.0;
    uint32_t worst = 0;
    for (uint32_t i = 0; i < n; ++i) {
        if (isnan(got[i]) || isinf(got[i]) || isnan(ref[i])) {
            printf("FAIL [%s] NaN/Inf at i=%u got=%g ref=%g\n", tag, (unsigned) i, (double) got[i], ref[i]);
            (*fails)++;
            return;
        }
        double ae = fabs((double) got[i] - ref[i]);
        double re = ae / (fabs(ref[i]) > 1.0 ? fabs(ref[i]) : 1.0);
        if (ae > max_abs) { max_abs = ae; worst = i; }
        if (re > max_rel) { max_rel = re; }
    }
    for (uint32_t i = n; i < n + 32u; ++i) {
        if (got[i] != SENTINEL_F32) {
            printf("FAIL [%s] tail sentinel overwritten at i=%u got=%g\n", tag, (unsigned) i, (double) got[i]);
            (*fails)++;
            return;
        }
    }
    if (max_abs > abs_tol && max_rel > rel_tol) {
        printf("FAIL [%s] n=%u max_abs=%.3e max_rel=%.3e (i=%u got=%.7g ref=%.7g)\n",
               tag, (unsigned) n, max_abs, max_rel, (unsigned) worst, (double) got[worst], ref[worst]);
        (*fails)++;
    }
}

static void fill_inputs(uint32_t n, float lo, float hi, uint32_t seed) {
    uint32_t s = seed;
    for (uint32_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        float u = (float) (s & 0x00ffffffu) / (float) 0x01000000u;
        g_src0[i] = lo + (hi - lo) * u;
        s = s * 1664525u + 1013904223u;
        float v = (float) (s & 0x00ffffffu) / (float) 0x01000000u;
        g_src1[i] = -2.0f + 4.0f * v;
    }
    // Inject boundary edge cases into the first elements
    if (n >= 16u) {
        g_src0[0] = 0.0f;
        g_src0[1] = -0.0f;
        g_src0[2] = lo;
        g_src0[3] = hi;
        g_src0[4] = -87.0f;
        g_src0[5] = -85.0f;
        g_src0[6] = 18.0f;
        g_src0[7] = 20.0f;
        g_src0[8] = 20.5f;
        g_src0[9] = -10.5f;
        g_src0[10] = 10.5f;
        g_src0[11] = -0.5f;
        g_src0[12] = 0.5f;
        g_src0[13] = 1e-6f;
        g_src0[14] = -1e-6f;
        g_src0[15] = -25.0f;
    }
}

static void reset_sentinels(uint32_t n) {
    for (uint32_t i = 0; i < n + 32u; ++i) {
        g_dst[i] = SENTINEL_F32;
    }
}

static int run_parity(void) {
    static double ref[2048];
    int fails = 0;
    const uint32_t sizes[] = { 1u, 17u, 32u, 64u, 96u, 128u, 145u, 512u };

    for (uint32_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); ++si) {
        volatile uint32_t vn = sizes[si];
        uint32_t n = vn;

        // 1. Sigmoid f32 (out-of-place & in-place)
        fill_inputs(n, -95.0f, 95.0f, 100u + si);
        for (uint32_t i = 0; i < n; ++i) ref[i] = ref_sigmoid(g_src0[i]);
        reset_sentinels(n);
        p_opt_sig((uint8_t *) g_dst, (const uint8_t *) g_src0, n);
        check_f32("sigmoid_f32", g_dst, ref, n, 2e-5, 2e-5, &fails);

        reset_sentinels(n);
        memcpy(g_dst, g_src0, n * sizeof(float));
        p_opt_sig((uint8_t *) g_dst, (const uint8_t *) g_dst, n);
        check_f32("sigmoid_f32_inplace", g_dst, ref, n, 2e-5, 2e-5, &fails);

        // 2. Tanh f32 (out-of-place & in-place)
        fill_inputs(n, -50.0f, 50.0f, 200u + si);
        for (uint32_t i = 0; i < n; ++i) ref[i] = tanh((double) g_src0[i]);
        reset_sentinels(n);
        p_opt_tanh((uint8_t *) g_dst, (const uint8_t *) g_src0, n);
        check_f32("tanh_f32", g_dst, ref, n, 3e-5, 3e-5, &fails);

        reset_sentinels(n);
        memcpy(g_dst, g_src0, n * sizeof(float));
        p_opt_tanh((uint8_t *) g_dst, (const uint8_t *) g_dst, n);
        check_f32("tanh_f32_inplace", g_dst, ref, n, 3e-5, 3e-5, &fails);

        // 3. GELU_ERF f32
        fill_inputs(n, -15.0f, 15.0f, 300u + si);
        for (uint32_t i = 0; i < n; ++i) ref[i] = ref_gelu_erf(g_src0[i]);
        reset_sentinels(n);
        p_opt_gerf((uint8_t *) g_dst, (const uint8_t *) g_src0, n);
        check_f32("gelu_erf_f32", g_dst, ref, n, 2e-5, 2e-5, &fails);

        // 4. Affine sigmoid + Fast SiLU f32
        fill_inputs(n, -30.0f, 30.0f, 400u + si);
        const float pre_s = 1.25f, post_s = 0.75f;
        for (uint32_t i = 0; i < n; ++i) ref[i] = post_s * ref_sigmoid((double) g_src0[i] * pre_s);
        reset_sentinels(n);
        hvx_affine_sigmoid_f32_aa((uint8_t *) g_dst, (const uint8_t *) g_src0, n,
                                  HTP_UNARY_FLAG_PRE_SCALE | HTP_UNARY_FLAG_POST_SCALE, pre_s, post_s);
        check_f32("affine_sigmoid_f32", g_dst, ref, n, 2e-5, 2e-5, &fails);

        for (uint32_t i = 0; i < n; ++i) {
            double x = (double) g_src0[i] * pre_s;
            ref[i] = x * ref_sigmoid(x);
        }
        reset_sentinels(n);
        hvx_fast_silu_f32_aa((uint8_t *) g_dst, (const uint8_t *) g_src0, n, true, pre_s);
        check_f32("fast_silu_f32", g_dst, ref, n, 3e-5, 3e-5, &fails);

        // 5. Softplus f32
        fill_inputs(n, -95.0f, 35.0f, 500u + si);
        for (uint32_t i = 0; i < n; ++i) ref[i] = ref_softplus(g_src0[i]);
        reset_sentinels(n);
        p_opt_sp((uint8_t *) g_dst, (const uint8_t *) g_src0, n);
        check_f32("softplus_f32", g_dst, ref, n, 2e-5, 2e-5, &fails);

        // 6. GLU kernels (SwiGLU, SwiGLU clamp, SwiGLU OAI, GeGLU, GeGLU quick, GeGLU erf)
        fill_inputs(n, -12.0f, 12.0f, 600u + si);
        for (uint32_t i = 0; i < n; ++i) ref[i] = (double) g_src0[i] * ref_sigmoid(g_src0[i]) * (double) g_src1[i];
        reset_sentinels(n);
        p_opt_swiglu(g_dst, g_src0, g_src1, n);
        check_f32("swiglu_f32", g_dst, ref, n, 5e-5, 5e-5, &fails);

        for (uint32_t i = 0; i < n; ++i) ref[i] = ref_gelu_tanh(g_src0[i]) * (double) g_src1[i];
        reset_sentinels(n);
        p_opt_geglu(g_dst, g_src0, g_src1, n);
        check_f32("geglu_f32", g_dst, ref, n, 2e-4, 2e-4, &fails);

        for (uint32_t i = 0; i < n; ++i) ref[i] = (double) g_src0[i] * ref_sigmoid(1.702 * (double) g_src0[i]) * (double) g_src1[i];
        reset_sentinels(n);
        p_opt_gegluq(g_dst, g_src0, g_src1, n);
        check_f32("geglu_quick_f32", g_dst, ref, n, 2e-4, 2e-4, &fails);

        for (uint32_t i = 0; i < n; ++i) ref[i] = ref_gelu_erf(g_src0[i]) * (double) g_src1[i];
        reset_sentinels(n);
        p_opt_gegluer(g_dst, g_src0, g_src1, n);
        check_f32("geglu_erf_f32", g_dst, ref, n, 5e-5, 5e-5, &fails);

        // SwiGLU clamp & OAI (mutate s0/s1 in place, so copy first)
        static float c_s0[544] __attribute__((aligned(128)));
        static float c_s1[544] __attribute__((aligned(128)));
        const float limit = 7.0f, alpha = 1.702f;
        memcpy(c_s0, g_src0, n * sizeof(float));
        memcpy(c_s1, g_src1, n * sizeof(float));
        for (uint32_t i = 0; i < n; ++i) {
            double x = g_src0[i] < limit ? g_src0[i] : limit;
            double y = g_src1[i] < -limit ? -limit : (g_src1[i] > limit ? limit : g_src1[i]);
            ref[i] = x * ref_sigmoid(x) * y;
        }
        reset_sentinels(n);
        sim_glu_swiglu_clamp_f32(g_dst, c_s0, c_s1, n, limit);
        check_f32("swiglu_clamp_f32", g_dst, ref, n, 5e-5, 5e-5, &fails);

        memcpy(c_s0, g_src0, n * sizeof(float));
        memcpy(c_s1, g_src1, n * sizeof(float));
        for (uint32_t i = 0; i < n; ++i) {
            double x = g_src0[i] < limit ? g_src0[i] : limit;
            double y = g_src1[i] < -limit ? -limit : (g_src1[i] > limit ? limit : g_src1[i]);
            ref[i] = x * ref_sigmoid(alpha * x) * (y + 1.0);
        }
        reset_sentinels(n);
        sim_glu_swiglu_oai_f32(g_dst, c_s0, c_s1, n, alpha, limit);
        check_f32("swiglu_oai_f32", g_dst, ref, n, 8e-5, 8e-5, &fails);
    }

    // 7. GDN gate prep H=32 batched (scale != NULL and scale == NULL) & general H=48 row
    for (uint32_t i = 0; i < 64u; ++i) {
        g_bias[i]  = -1.5f + 0.08f * (float) i;
        g_scale[i] = -0.25f - 0.01f * (float) i;
    }
    const uint32_t cb_list[] = { 1u, 6u, 64u };
    for (uint32_t ci = 0; ci < 3u; ++ci) {
        volatile uint32_t vcb = cb_list[ci];
        uint32_t cb = vcb;
        fill_inputs(cb * 32u, -30.0f, 30.0f, 700u + ci);

        for (uint32_t r = 0; r < cb; ++r) {
            for (uint32_t h = 0; h < 32u; ++h) {
                ref[r * 32u + h] = ref_softplus((double) g_src0[r * 32u + h] + (double) g_bias[h]) * (double) g_scale[h];
            }
        }
        reset_sentinels(cb * 32u);
        p_opt_gdn32((uint8_t *) g_dst, (const uint8_t *) g_src0, (const uint8_t *) g_bias, (const uint8_t *) g_scale, cb);
        check_f32("gdn_gate_h32_scaled", g_dst, ref, cb * 32u, 3e-5, 3e-5, &fails);

        for (uint32_t r = 0; r < cb; ++r) {
            for (uint32_t h = 0; h < 32u; ++h) {
                ref[r * 32u + h] = ref_softplus((double) g_src0[r * 32u + h] + (double) g_bias[h]);
            }
        }
        reset_sentinels(cb * 32u);
        p_opt_gdn32((uint8_t *) g_dst, (const uint8_t *) g_src0, (const uint8_t *) g_bias, NULL, cb);
        check_f32("gdn_gate_h32_noscale", g_dst, ref, cb * 32u, 3e-5, 3e-5, &fails);
    }

    // General H=48 (non-multiple of 32) GDN gate row
    {
        volatile uint32_t vh = 48u;
        uint32_t H = vh;
        fill_inputs(H, -30.0f, 30.0f, 777u);
        for (uint32_t h = 0; h < H; ++h) {
            ref[h] = ref_softplus((double) g_src0[h] + (double) g_bias[h]) * (double) g_scale[h];
        }
        reset_sentinels(H);
        p_opt_gdnrow((uint8_t *) g_dst, (const uint8_t *) g_src0, (const uint8_t *) g_bias, (const uint8_t *) g_scale, H);
        check_f32("gdn_gate_row_h48", g_dst, ref, H, 3e-5, 3e-5, &fails);
    }

    // 8. FP16 sigmoid / tanh / swiglu (with tail)
    {
        const uint32_t hsizes[] = { 17u, 64u, 145u, 256u };
        for (uint32_t si = 0; si < 4u; ++si) {
            volatile uint32_t vn = hsizes[si];
            uint32_t n = vn;
            fill_inputs(n, -10.0f, 10.0f, 800u + si);
            for (uint32_t i = 0; i < n; ++i) {
                g_hsrc0[i] = (_Float16) g_src0[i];
                g_hsrc1[i] = (_Float16) g_src1[i];
            }
            for (uint32_t i = 0; i < n + 64u; ++i) g_hdst[i] = (_Float16) -99.0f;
            p_opt_sig16((uint8_t *) g_hdst, (const uint8_t *) g_hsrc0, n);
            for (uint32_t i = 0; i < n; ++i) {
                double got = (double) g_hdst[i];
                double r   = ref_sigmoid((double) g_hsrc0[i]);
                if (isnan(got) || isinf(got) || fabs(got - r) > 5e-3) {
                    printf("FAIL [sigmoid_f16] n=%u i=%u got=%g ref=%g\n", (unsigned) n, (unsigned) i, got, r);
                    fails++;
                    break;
                }
            }
            if ((float) g_hdst[n] != -99.0f) {
                printf("FAIL [sigmoid_f16] tail sentinel overwritten\n");
                fails++;
            }

            for (uint32_t i = 0; i < n + 64u; ++i) g_hdst[i] = (_Float16) -99.0f;
            p_opt_tanh16((uint8_t *) g_hdst, (const uint8_t *) g_hsrc0, n);
            for (uint32_t i = 0; i < n; ++i) {
                double got = (double) g_hdst[i];
                double r   = tanh((double) g_hsrc0[i]);
                if (isnan(got) || isinf(got) || fabs(got - r) > 8e-3) {
                    printf("FAIL [tanh_f16] n=%u i=%u got=%g ref=%g\n", (unsigned) n, (unsigned) i, got, r);
                    fails++;
                    break;
                }
            }

            for (uint32_t i = 0; i < n + 64u; ++i) g_hdst[i] = (_Float16) -99.0f;
            sim_glu_swiglu_f16(g_hdst, g_hsrc0, g_hsrc1, n);
            for (uint32_t i = 0; i < n; ++i) {
                double got = (double) g_hdst[i];
                double r   = (double) g_hsrc0[i] * ref_sigmoid((double) g_hsrc0[i]) * (double) g_hsrc1[i];
                if (isnan(got) || isinf(got) || fabs(got - r) > 0.05 * (1.0 + fabs(r))) {
                    printf("FAIL [swiglu_f16] n=%u i=%u got=%g ref=%g\n", (unsigned) n, (unsigned) i, got, r);
                    fails++;
                    break;
                }
            }
        }
    }

    return fails;
}

static void run_bench(void) {
    fill_inputs(2048u, -8.0f, 8.0f, 42u);
    for (uint32_t i = 0; i < 64u; ++i) {
        g_bias[i]  = -1.0f + 0.05f * (float) i;
        g_scale[i] = -0.3f - 0.01f * (float) i;
    }

    const int REPS = 4;
    volatile uint32_t vn = 1024u;
    volatile uint32_t vcb = 64u;
    uint32_t n = vn;
    uint32_t cb = vcb;

    // Warmup + measure Sigmoid f32 (n=1024)
    p_leg_sig((uint8_t *) g_dst, (const uint8_t *) g_src0, n);
    uint64_t t0 = hexagon_sim_read_pcycles();
    for (int r = 0; r < REPS; ++r) p_leg_sig((uint8_t *) g_dst, (const uint8_t *) g_src0, n);
    uint64_t c_leg_sig = (hexagon_sim_read_pcycles() - t0) / REPS;

    p_opt_sig((uint8_t *) g_dst, (const uint8_t *) g_src0, n);
    t0 = hexagon_sim_read_pcycles();
    for (int r = 0; r < REPS; ++r) p_opt_sig((uint8_t *) g_dst, (const uint8_t *) g_src0, n);
    uint64_t c_opt_sig = (hexagon_sim_read_pcycles() - t0) / REPS;

    // Tanh f32 (n=1024)
    p_leg_tanh((uint8_t *) g_dst, (const uint8_t *) g_src0, n);
    t0 = hexagon_sim_read_pcycles();
    for (int r = 0; r < REPS; ++r) p_leg_tanh((uint8_t *) g_dst, (const uint8_t *) g_src0, n);
    uint64_t c_leg_tanh = (hexagon_sim_read_pcycles() - t0) / REPS;

    p_opt_tanh((uint8_t *) g_dst, (const uint8_t *) g_src0, n);
    t0 = hexagon_sim_read_pcycles();
    for (int r = 0; r < REPS; ++r) p_opt_tanh((uint8_t *) g_dst, (const uint8_t *) g_src0, n);
    uint64_t c_opt_tanh = (hexagon_sim_read_pcycles() - t0) / REPS;

    // GELU_ERF f32 (n=1024)
    p_leg_gerf((uint8_t *) g_dst, (const uint8_t *) g_src0, n);
    t0 = hexagon_sim_read_pcycles();
    for (int r = 0; r < REPS; ++r) p_leg_gerf((uint8_t *) g_dst, (const uint8_t *) g_src0, n);
    uint64_t c_leg_gerf = (hexagon_sim_read_pcycles() - t0) / REPS;

    p_opt_gerf((uint8_t *) g_dst, (const uint8_t *) g_src0, n);
    t0 = hexagon_sim_read_pcycles();
    for (int r = 0; r < REPS; ++r) p_opt_gerf((uint8_t *) g_dst, (const uint8_t *) g_src0, n);
    uint64_t c_opt_gerf = (hexagon_sim_read_pcycles() - t0) / REPS;

    // GDN gate prep H=32, cb=64 rows (2048 floats = 8 KiB VTCM block)
    p_leg_gdn32((uint8_t *) g_dst, (const uint8_t *) g_src0, (const uint8_t *) g_bias, (const uint8_t *) g_scale, cb);
    t0 = hexagon_sim_read_pcycles();
    for (int r = 0; r < REPS; ++r) p_leg_gdn32((uint8_t *) g_dst, (const uint8_t *) g_src0, (const uint8_t *) g_bias, (const uint8_t *) g_scale, cb);
    uint64_t c_leg_gdn = (hexagon_sim_read_pcycles() - t0) / REPS;

    p_opt_gdn32((uint8_t *) g_dst, (const uint8_t *) g_src0, (const uint8_t *) g_bias, (const uint8_t *) g_scale, cb);
    t0 = hexagon_sim_read_pcycles();
    for (int r = 0; r < REPS; ++r) p_opt_gdn32((uint8_t *) g_dst, (const uint8_t *) g_src0, (const uint8_t *) g_bias, (const uint8_t *) g_scale, cb);
    uint64_t c_opt_gdn = (hexagon_sim_read_pcycles() - t0) / REPS;

    // GeGLU f32 (n=1024)
    p_leg_geglu((uint8_t *) g_dst, (const uint8_t *) g_src0, (const uint8_t *) g_src1, n);
    t0 = hexagon_sim_read_pcycles();
    for (int r = 0; r < REPS; ++r) p_leg_geglu((uint8_t *) g_dst, (const uint8_t *) g_src0, (const uint8_t *) g_src1, n);
    uint64_t c_leg_geglu = (hexagon_sim_read_pcycles() - t0) / REPS;

    p_opt_geglu(g_dst, g_src0, g_src1, n);
    t0 = hexagon_sim_read_pcycles();
    for (int r = 0; r < REPS; ++r) p_opt_geglu(g_dst, g_src0, g_src1, n);
    uint64_t c_opt_geglu = (hexagon_sim_read_pcycles() - t0) / REPS;

    printf("BENCH sigmoid_f32(1024):   leg=%llu opt=%llu speedup=%.2fx\n",
           (unsigned long long) c_leg_sig, (unsigned long long) c_opt_sig,
           (double) c_leg_sig / (double) (c_opt_sig ? c_opt_sig : 1));
    printf("BENCH tanh_f32(1024):      leg=%llu opt=%llu speedup=%.2fx\n",
           (unsigned long long) c_leg_tanh, (unsigned long long) c_opt_tanh,
           (double) c_leg_tanh / (double) (c_opt_tanh ? c_opt_tanh : 1));
    printf("BENCH gelu_erf_f32(1024):  leg=%llu opt=%llu speedup=%.2fx\n",
           (unsigned long long) c_leg_gerf, (unsigned long long) c_opt_gerf,
           (double) c_leg_gerf / (double) (c_opt_gerf ? c_opt_gerf : 1));
    printf("BENCH gdn_gate_h32(64x32): leg=%llu opt=%llu speedup=%.2fx\n",
           (unsigned long long) c_leg_gdn, (unsigned long long) c_opt_gdn,
           (double) c_leg_gdn / (double) (c_opt_gdn ? c_opt_gdn : 1));
    printf("BENCH geglu_f32(1024):     leg=%llu opt=%llu speedup=%.2fx\n",
           (unsigned long long) c_leg_geglu, (unsigned long long) c_opt_geglu,
           (double) c_leg_geglu / (double) (c_opt_geglu ? c_opt_geglu : 1));
}

int main(int argc, char ** argv) {
    bool bench_only = (argc > 1 && strcmp(argv[1], "--bench-only") == 0);
    if (bench_only) {
        run_bench();
        printf("test-hvx-act-spills-sim: BENCH_PASS\n");
        return 0;
    }

    int fails = run_parity();
    if (fails != 0) {
        printf("test-hvx-act-spills-sim: FAIL (%d errors)\n", fails);
        return 1;
    }
    printf("test-hvx-act-spills-sim: PASS\n");
    return 0;
}

#endif
