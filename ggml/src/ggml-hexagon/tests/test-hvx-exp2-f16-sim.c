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

static __attribute__((noinline)) void hvx_exp2_f16_le0_batch(
        __fp16 * restrict dst, const __fp16 * restrict src, uint32_t n_vecs) {
    const HVX_Vector * restrict in  = (const HVX_Vector *) src;
    HVX_Vector * restrict       out = (HVX_Vector *) dst;
    #pragma clang loop unroll(disable)
    for (uint32_t i = 0; i < n_vecs; ++i) {
        out[i] = hvx_vec_exp2_f16_le0(in[i]);
    }
}

static __attribute__((noinline)) void hvx_exp2_f16_le0_x2_batch(
        __fp16 * restrict dst, const __fp16 * restrict src, uint32_t n_pairs) {
    const HVX_Vector * restrict in  = (const HVX_Vector *) src;
    HVX_Vector * restrict       out = (HVX_Vector *) dst;
    #pragma clang loop unroll(disable)
    for (uint32_t i = 0; i < n_pairs; ++i) {
        HVX_VectorPair p = hvx_vec_exp2_f16_le0_x2(in[2 * i], in[2 * i + 1]);
        out[2 * i + 0] = Q6_V_lo_W(p);
        out[2 * i + 1] = Q6_V_hi_W(p);
    }
}

typedef void (*exp2_batch_fn)(__fp16 * restrict, const __fp16 * restrict, uint32_t);
static volatile exp2_batch_fn g_fn_1x     = hvx_exp2_f16_batch;
static volatile exp2_batch_fn g_fn_4x     = hvx_exp2_f16_batch_4x;
static volatile exp2_batch_fn g_fn_sig    = hvx_sigmoid_f16_batch;
static volatile exp2_batch_fn g_fn_le0    = hvx_exp2_f16_le0_batch;
static volatile exp2_batch_fn g_fn_le0_x2 = hvx_exp2_f16_le0_x2_batch;

// Sweep all normal fp16 values in [-24.0, +14.0] plus edge cases (-65504, -30, -0.0, +0.0).
// 39,172 finite inputs fit in 613 vectors -> 640 covers the full range without truncation.
#define MAX_VECS 640
static __fp16 g_in[MAX_VECS * 64]   __attribute__((aligned(128)));
static __fp16 g_out1[MAX_VECS * 64] __attribute__((aligned(128)));
static __fp16 g_out4[MAX_VECS * 64] __attribute__((aligned(128)));
static __fp16 g_sig[MAX_VECS * 64]  __attribute__((aligned(128)));

// Exhaustive 65,536-pattern (1,024 vectors = 512 pairs) buffers for hvx_vec_exp2_f16_le0_x2.
#define ALL_F16_VECS  1024u
#define ALL_F16_ELEMS (ALL_F16_VECS * 64u)
static __fp16 g_all_in[ALL_F16_ELEMS]  __attribute__((aligned(128)));
static __fp16 g_mix_in[ALL_F16_ELEMS]  __attribute__((aligned(128)));
static __fp16 g_all_ref[ALL_F16_ELEMS] __attribute__((aligned(128)));
static __fp16 g_all_x2[ALL_F16_ELEMS]  __attribute__((aligned(128)));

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
    const double limit = strcmp(label, "fa_le0") == 0 ? 0.001 : 0.01;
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

static int check_le0_x2_pairing(const char * label, const __fp16 * in) {
    g_fn_le0(g_all_ref, in, ALL_F16_VECS);
    g_fn_le0_x2(g_all_x2, in, ALL_F16_VECS / 2u);

    int bit_fails = 0;
    if (memcmp(g_all_x2, g_all_ref, sizeof(g_all_x2)) != 0) {
        for (uint32_t i = 0; i < ALL_F16_ELEMS; ++i) {
            const uint16_t got_bits = f16_bits(&g_all_x2[i]);
            const uint16_t ref_bits = f16_bits(&g_all_ref[i]);
            if (got_bits != ref_bits) {
                if (bit_fails < 4) {
                    printf("FAIL [%s]: lane=%u (x=0x%04x) x2=0x%04x != x1=0x%04x\n",
                           label, (unsigned) i, f16_bits(&in[i]), got_bits, ref_bits);
                }
                bit_fails++;
            }
        }
        if (bit_fails == 0) {
            bit_fails = 1;
        }
    }
    printf("  %-12s | pairs=%3u (n=%5u) | bit_exact_fails=%d\n",
           label, (unsigned) (ALL_F16_VECS / 2u), (unsigned) ALL_F16_ELEMS, bit_fails);
    return bit_fails;
}

static int verify_exp2_le0_x2_all(void) {
    for (uint32_t u = 0; u < ALL_F16_ELEMS; ++u) {
        store_f16_bits(&g_all_in[u], (uint16_t) u);
    }
    // Mixed/asymmetric pairing (v[2k], v[1023-2k]) forces x0 and x1 to simultaneously
    // hit different segments and edge cases (+0.0h/-0.0h, -15.0h, +-Inf, NaN, subnormals, >0).
    for (uint32_t k = 0; k < ALL_F16_VECS / 2u; ++k) {
        const uint32_t idx0 = 2u * k;
        const uint32_t idx1 = (ALL_F16_VECS - 1u) - 2u * k;
        memcpy(&g_mix_in[(2u * k + 0u) * 64u], &g_all_in[idx0 * 64u], 128u);
        memcpy(&g_mix_in[(2u * k + 1u) * 64u], &g_all_in[idx1 * 64u], 128u);
    }

    int fails = 0;
    // Normal order (v[2k], v[2k+1]): g_all_x2[u] now holds x2 output for FP16 bit pattern u.
    fails += check_le0_x2_pairing("le0_x2_seq", g_all_in);

    double max_rel = 0.0;
    uint16_t worst_in = 0, worst_got = 0;
    double worst_ref = 0.0;
    uint32_t n_m14_0 = 0;
    int acc_fails = 0;

    for (uint32_t u = 0; u < ALL_F16_ELEMS; ++u) {
        const uint16_t got_bits = f16_bits(&g_all_x2[u]);
        const float xf  = (float) g_all_in[u];
        const float got = (float) g_all_x2[u];

        if (u == 0x0000u || u == 0x8000u) {
            if (got_bits != 0x3c00u) {
                if (acc_fails < 4) {
                    printf("FAIL [le0_x2_zero]: x=0x%04x got=0x%04x (expected 0x3c00)\n",
                           (unsigned) u, got_bits);
                }
                acc_fails++;
            }
        }
        if ((u & 0x7c00u) == 0x7c00u || (u >= 0xcb80u && u <= 0xfbffu) || (u >= 0x4b80u && u <= 0x7bffu)) {
            if (got_bits != 0x0000u) {
                if (acc_fails < 4) {
                    printf("FAIL [le0_x2_clamp]: x=0x%04x got=0x%04x (expected 0x0000)\n",
                           (unsigned) u, got_bits);
                }
                acc_fails++;
            }
        } else if ((u >= 0x8000u && u <= 0xcb00u) || u == 0x0000u) {
            n_m14_0++;
            const float ref = exp2f(xf);
            if (isnan(got) || isinf(got)) {
                if (acc_fails < 4) {
                    printf("FAIL [le0_x2_acc]: non-finite at x=0x%04x got=0x%04x\n",
                           (unsigned) u, got_bits);
                }
                acc_fails++;
            } else {
                const double rel = fabs((double) got - (double) ref) / (double) ref;
                if (rel > max_rel) {
                    max_rel   = rel;
                    worst_in  = (uint16_t) u;
                    worst_got = got_bits;
                    worst_ref = (double) ref;
                }
                if (rel >= 0.001) {
                    if (acc_fails < 4) {
                        printf("FAIL [le0_x2_acc]: x=%.6f (0x%04x) got=%.6f (0x%04x) ref=%.6f rel=%.4f%%\n",
                               (double) xf, (unsigned) u, (double) got, got_bits, (double) ref, rel * 100.0);
                    }
                    acc_fails++;
                }
            }
        } else if (u > 0xcb00u && u < 0xcb80u) {
            const float ref = exp2f(xf);
            if (isnan(got) || isinf(got) || got < 0.0f || fabs((double) got - (double) ref) > 0x1p-14) {
                if (acc_fails < 4) {
                    printf("FAIL [le0_x2_tail]: x=0x%04x got=%g ref=%g\n",
                           (unsigned) u, (double) got, (double) ref);
                }
                acc_fails++;
            }
        } else if (u > 0x0000u && u < 0x4b80u) {
            const uint16_t neg_bits = f16_bits(&g_all_x2[u | 0x8000u]);
            if (got_bits != neg_bits) {
                if (acc_fails < 4) {
                    printf("FAIL [le0_x2_pos]: x=0x%04x got=0x%04x != neg=0x%04x\n",
                           (unsigned) u, got_bits, neg_bits);
                }
                acc_fails++;
            }
        }
    }
    if (max_rel >= 0.001) {
        acc_fails++;
    }
    printf("  %-12s | n[-14,0]=%5u | max_rel=%.4f%% (worst x=0x%04x got=0x%04x ref=%.6f) | fails=%d\n",
           "le0_x2_all", (unsigned) n_m14_0, max_rel * 100.0, worst_in, worst_got, worst_ref, acc_fails);
    fails += acc_fails;

    // Mixed/asymmetric order (v[2k], v[1023-2k]) covering all 65,536 patterns.
    fails += check_le0_x2_pairing("le0_x2_mix", g_mix_in);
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
    fails += verify_exp2_le0_x2_all();

    if (fails == 0) {
        printf("test-hvx-exp2-f16-sim (arch=v%d): PASS\n", __HVX_ARCH__);
        return 0;
    }
    printf("test-hvx-exp2-f16-sim (arch=v%d): FAIL (%d failures)\n", __HVX_ARCH__, fails);
    return 1;
}
