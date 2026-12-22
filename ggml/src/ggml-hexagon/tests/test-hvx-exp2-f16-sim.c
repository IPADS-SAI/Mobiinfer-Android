// Multi-arch Hexagon simulator (-O3) accuracy regression test for hvx_vec_exp2_f16 (hvx-exp.h).
// Reproduces hexagon-clang 21's v79/v81/v85 miscompilation of
// Q6_Vqf16_vmpy_Vqf16Vqf16(Q6_Vh_vsplat_R(0x5082), x_qf16) -> V6_vmpy_qf16_mix_hf(x.qf16, v.hf),
// where raw qf16 constant 0x5082 is interpreted as IEEE fp16 +36.0625 instead of qf16 1.537e-4
// (causing up to 0.1445 absolute error in hvx_sigmoid_f16_aa / swiglu_f16).

#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "hvx-base.h"
#include "hvx-exp.h"
#include "hvx-inverse.h"
#include "hvx-sigmoid.h"

static __attribute__((noinline)) void hvx_exp2_f16_batch(
        __fp16 * restrict dst, const __fp16 * restrict src, uint32_t n_vecs) {
    const HVX_Vector * restrict in  = (const HVX_Vector *) src;
    HVX_Vector * restrict       out = (HVX_Vector *) dst;
    #pragma clang loop unroll(disable)
    for (uint32_t i = 0; i < n_vecs; ++i) {
        out[i] = hvx_vec_exp2_f16(in[i]);
    }
}

// 4x-unrolled loop mimicking flash_attn_ext_f16_thread / swiglu_f16 register pressure,
// where 0x5082 spills or loses its qf16 tag and LLVM 21 emits V6_vmpy_qf16_mix_hf(x.qf16, c5.hf).
static __attribute__((noinline)) void hvx_exp2_f16_batch_4x(
        __fp16 * restrict dst, const __fp16 * restrict src, uint32_t n_vecs) {
    const HVX_Vector * restrict in  = (const HVX_Vector *) src;
    HVX_Vector * restrict       out = (HVX_Vector *) dst;
    #pragma clang loop unroll(disable)
    for (uint32_t i = 0; i + 3 < n_vecs; i += 4) {
        out[i + 0] = hvx_vec_exp2_f16(in[i + 0]);
        out[i + 1] = hvx_vec_exp2_f16(in[i + 1]);
        out[i + 2] = hvx_vec_exp2_f16(in[i + 2]);
        out[i + 3] = hvx_vec_exp2_f16(in[i + 3]);
    }
}

// Production hvx_sigmoid_f16_aa caller (used by swiglu_f16 / swiglu_oai_f16 / swiglu_clamp_f16).
static __attribute__((noinline)) void hvx_sigmoid_f16_batch(
        __fp16 * restrict dst, const __fp16 * restrict src, uint32_t n_elems) {
    hvx_sigmoid_f16_aa((uint8_t *) dst, (const uint8_t *) src, n_elems);
}

typedef void (*exp2_batch_fn)(__fp16 * restrict, const __fp16 * restrict, uint32_t);
static volatile exp2_batch_fn g_fn_1x  = hvx_exp2_f16_batch;
static volatile exp2_batch_fn g_fn_4x  = hvx_exp2_f16_batch_4x;
static volatile exp2_batch_fn g_fn_sig = hvx_sigmoid_f16_batch;

// Sweep all normal fp16 values in [-24.0, +14.0] plus edge cases (-65504, -30, -0.0, +0.0).
// 39,172 finite inputs fit in 613 vectors -> 640 covers the full range without truncation.
#define MAX_VECS 640
static __fp16 g_in[MAX_VECS * 64]   __attribute__((aligned(128)));
static __fp16 g_out1[MAX_VECS * 64] __attribute__((aligned(128)));
static __fp16 g_out4[MAX_VECS * 64] __attribute__((aligned(128)));
static __fp16 g_sig[MAX_VECS * 64]  __attribute__((aligned(128)));

static uint16_t f16_bits(const __fp16 * p) {
    uint16_t u;
    memcpy(&u, p, 2);
    return u;
}

static void store_f16_bits(__fp16 * p, uint16_t u) {
    memcpy(p, &u, 2);
}

static int verify_outputs(const char * label, const __fp16 * out, uint32_t n_elems) {
    double max_rel = 0.0;
    const double limit = __HVX_ARCH__ >= 79 && strcmp(label, "fa_le0") == 0 ? 0.001 : 0.01;
    uint16_t worst_in = 0, worst_got = 0;
    double worst_ref = 0.0;
    int fails = 0;

    for (uint32_t i = 0; i < n_elems; ++i) {
        const float xf  = (float) g_in[i];
        const float got = (float) out[i];
        const float ref = exp2f(xf);

        if (isnan(got) || isinf(got)) {
            if (fails < 4) {
                printf("FAIL [%s]: non-finite at x=%.6f (0x%04x): got=%g ref=%g\n",
                       label, (double) xf, f16_bits(&g_in[i]), (double) got, (double) ref);
            }
            fails++;
            continue;
        }
        // Only check relative error where exp2(x) is comfortably in normal fp16 range [2^-12, 2^14].
        if (xf >= -12.0f && xf <= 14.0f) {
            const double rel = fabs((double) got - (double) ref) / (double) ref;
            if (rel > max_rel) {
                max_rel   = rel;
                worst_in  = f16_bits(&g_in[i]);
                worst_got = f16_bits(&out[i]);
                worst_ref = (double) ref;
            }
            // Expected Horner degree-6 fp16 polynomial error is < 0.5% (miscompiled 0x5082 gives +40%!).
            if (rel > limit) {
                if (fails < 4) {
                    printf("FAIL [%s]: x=%.6f (0x%04x) got=%.6f (0x%04x) ref=%.6f rel=%.2f%%\n",
                           label, (double) xf, f16_bits(&g_in[i]), (double) got, f16_bits(&out[i]),
                           (double) ref, rel * 100.0);
                }
                fails++;
            }
        } else if (xf < -12.0f && (got < 0.0f || fabs((double) got - ref) > 0x1p-14)) {
            if (fails < 4) {
                printf("FAIL [%s]: negative tail x=%g got=%g ref=%g\n", label, (double) xf, (double) got, (double) ref);
            }
            fails++;
        } else if (xf <= -24.0f && got != 0.0f) {
            if (fails < 4) {
                printf("FAIL [%s]: underflow x=%.6f got=%g (expected 0)\n", label, (double) xf, (double) got);
            }
            fails++;
        }
    }

    printf("  %-10s | n=%5u | max_rel=%.4f%% (worst x=0x%04x got=0x%04x ref=%.6f) | fails=%d\n",
           label, (unsigned) n_elems, max_rel * 100.0, worst_in, worst_got, worst_ref, fails);
    return fails;
}

int main(void) {
    uint32_t n = 0;
    // Collect every finite fp16 bit pattern in [-24.0, +14.0], plus deep negatives.
    for (uint32_t u = 0; u < 65536u && n < MAX_VECS * 64u; ++u) {
        const uint32_t exp = (u >> 10) & 0x1fu;
        if (exp == 0x1fu) {
            continue; // skip Inf/NaN
        }
        __fp16 v;
        store_f16_bits(&v, (uint16_t) u);
        const float f = (float) v;
        if ((f >= -24.0f && f <= 14.0f) || f == -65504.0f || f == -32.0f) {
            g_in[n++] = v;
        }
    }
    // Pad to a multiple of 4 HVX vectors (256 elements) with 0.0h
    while ((n & 255u) != 0u && n < MAX_VECS * 64u) {
        g_in[n++] = (__fp16) 0.0f;
    }
    const uint32_t n_vecs = n / 64u;

    g_fn_1x(g_out1, g_in, n_vecs);
    g_fn_4x(g_out4, g_in, n_vecs);
    g_fn_sig(g_sig, g_in, n);

    int fails = 0;
    fails += verify_outputs("batch_1x", g_out1, n);
    fails += verify_outputs("batch_4x", g_out4, n);

    // Verify hvx_sigmoid_f16_aa against reference 1 / (1 + exp(-x)) on [-8, +8].
    double sig_max_abs = 0.0;
    uint16_t sig_worst_in = 0, sig_worst_got = 0;
    double sig_worst_ref = 0.0;
    int sig_fails = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const float xf  = (float) g_in[i];
        const float got = (float) g_sig[i];
        const double ref = 1.0 / (1.0 + exp(-(double) xf));
        if (isnan(got) || isinf(got)) {
            if (sig_fails < 4) {
                printf("FAIL [sigmoid_f16]: non-finite at x=%.6f (0x%04x): got=%g ref=%.6f\n",
                       (double) xf, f16_bits(&g_in[i]), (double) got, ref);
            }
            sig_fails++;
            continue;
        }
        if (xf >= -8.0f && xf <= 8.0f) {
            const double err = fabs((double) got - ref);
            if (err > sig_max_abs) {
                sig_max_abs   = err;
                sig_worst_in  = f16_bits(&g_in[i]);
                sig_worst_got = f16_bits(&g_sig[i]);
                sig_worst_ref = ref;
            }
            if (err > 0.02) {
                if (sig_fails < 4) {
                    printf("FAIL [sigmoid_f16]: x=%.6f (0x%04x) got=%.6f (0x%04x) ref=%.6f abs_err=%.4f\n",
                           (double) xf, f16_bits(&g_in[i]), (double) got, f16_bits(&g_sig[i]),
                           ref, err);
                }
                sig_fails++;
            }
        }
    }
    printf("  %-10s | n=%5u | max_abs=%.4f (worst x=0x%04x got=0x%04x ref=%.6f) | fails=%d\n",
           "sigmoid", (unsigned) n, sig_max_abs, sig_worst_in, sig_worst_got, sig_worst_ref, sig_fails);
    fails += sig_fails;

    // Softmax arguments cannot exceed zero. Clamp positive test inputs to
    // zero and check the specialized implementation against scalar exp2f.
    for (uint32_t i = 0; i < n; ++i) {
        if ((float) g_in[i] > 0.0f) {
            g_in[i] = (__fp16) 0.0f;
        }
    }
    for (uint32_t i = 0; i < n_vecs; ++i) {
        ((HVX_Vector *) g_out1)[i] = hvx_vec_exp2_f16_le0(((const HVX_Vector *) g_in)[i]);
    }
    fails += verify_outputs("fa_le0", g_out1, n);

    // Exhaustively verify all 2,048 non-finite FP16 bit patterns (+Inf, -Inf, +NaN, -NaN).
    // Both hvx_vec_exp2_f16_le0 and hvx_vec_exp2_f16 must flush them to +0.0h rather than
    // letting k_v = 0x7fff wrap y + (k_v << 10) into +32768/+65504.
    uint32_t n_spec = 0;
    for (uint32_t u = 0x7c00u; u <= 0x7fffu; ++u) {
        store_f16_bits(&g_in[n_spec++], (uint16_t) u);
    }
    for (uint32_t u = 0xfc00u; u <= 0xffffu; ++u) {
        store_f16_bits(&g_in[n_spec++], (uint16_t) u);
    }
    const uint32_t n_spec_vecs = n_spec / 64u;
    for (uint32_t i = 0; i < n_spec_vecs; ++i) {
        ((HVX_Vector *) g_out1)[i] = hvx_vec_exp2_f16_le0(((const HVX_Vector *) g_in)[i]);
        ((HVX_Vector *) g_out4)[i] = hvx_vec_exp2_f16(((const HVX_Vector *) g_in)[i]);
    }
    int spec_le0_fails = 0;
    int spec_gen_fails = 0;
    for (uint32_t i = 0; i < n_spec; ++i) {
        const uint16_t got_le0 = f16_bits(&g_out1[i]);
        const uint16_t got_gen = f16_bits(&g_out4[i]);
        if (got_le0 != 0x0000u) {
            if (spec_le0_fails < 4) {
                printf("FAIL [fa_le0_spec]: x=0x%04x got=0x%04x (expected 0x0000)\n",
                       f16_bits(&g_in[i]), got_le0);
            }
            spec_le0_fails++;
        }
        if (got_gen != 0x0000u) {
            if (spec_gen_fails < 4) {
                printf("FAIL [gen_spec]: x=0x%04x got=0x%04x (expected 0x0000)\n",
                       f16_bits(&g_in[i]), got_gen);
            }
            spec_gen_fails++;
        }
    }
    printf("  %-10s | n=%5u | le0_fails=%d gen_fails=%d\n",
           "nonfinite", (unsigned) n_spec, spec_le0_fails, spec_gen_fails);
    fails += spec_le0_fails + spec_gen_fails;

    if (fails == 0) {
        printf("test-hvx-exp2-f16-sim (arch=v%d): PASS\n", __HVX_ARCH__);
        return 0;
    }
    printf("test-hvx-exp2-f16-sim (arch=v%d): FAIL (%d failures)\n", __HVX_ARCH__, fails);
    return 1;
}
