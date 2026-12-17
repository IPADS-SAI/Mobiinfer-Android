// Multi-arch Hexagon simulator (v73/v79/v81/v85) parity and cycle benchmark for:
//   1) hvx_exp_f32_aligned / hvx_exp_f32_unaligned (compact degree-5 Chebyshev exp(x))
//   2) bitonic_sort_generic_hvx / bitonic_sort_256_hvx / bitonic_sort_vtcm_desc (in-place VTCM)
//   3) lid_compute_row / lid_compute_row2 / lid_prep_splat_step (0-spill Lightning Indexer)

#if defined(TEST_ARGSORT_DRIVER)

#include "sim-stubs.h"
#include "argsort-ops.c"

#include <math.h>
#include <stdio.h>
#include <string.h>
#include <hexagon_sim_timer.h>

static uint32_t as_rng_state = 0x9E3779B9u;
static float as_rand_f32(float lo, float hi) {
    as_rng_state = as_rng_state * 1664525u + 1013904223u;
    float u = (float) (as_rng_state >> 8) * (1.0f / 16777216.0f);
    return lo + (hi - lo) * u;
}

static inline uint32_t as_f32_bits(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

static uint64_t as_read_pcycles(void) {
    return hexagon_sim_read_pcycles();
}

// Local pre-PR baseline copy of bitonic_sort_256_hvx (stack V[8]+I[8], 12 precomputed preds)
static __attribute__((noinline)) void legacy_bitonic_sort_256_hvx(uint8_t * values, uint8_t * indices, bool asc_order) {
    HVX_Vector V[8];
    HVX_Vector I[8];
    const HVX_Vector zero_vec = Q6_V_vzero();
    const HVX_Vector idx_vec  = *(const HVX_Vector *) argsort_ramp_lut;
    for (int v = 0; v < 8; v++) {
        V[v] = *(HVX_Vector *) (values + v * 128);
        I[v] = Q6_Vw_vadd_VwVw(idx_vec, Q6_V_vsplat_R(v * 32));
    }
    HVX_VectorPred pred_all_1s = Q6_Q_vcmp_eq_VwVw(zero_vec, zero_vec);
    HVX_VectorPred pred_all_0s = Q6_Q_not_Q(pred_all_1s);
    HVX_VectorPred mleft[5], mright[5];
    for (int d = 0; d < 5; d++) {
        mleft[d]  = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(idx_vec, Q6_V_vsplat_R(1 << d)), zero_vec);
        mright[d] = Q6_Q_not_Q(mleft[d]);
    }
    for (int s = 1; s <= 8; s++) {
        for (int stage_d = s - 1; stage_d >= 0; stage_d--) {
            if (stage_d >= 5) {
                int v_dist = 1 << (stage_d - 5);
                for (int v1 = 0; v1 < 8; v1++) {
                    if ((v1 & v_dist) == 0) {
                        int v2 = v1 + v_dist;
                        bool asc = (s < 8) ? ((((v1 * 32) >> s) & 1) == 0) : asc_order;
                        vec_cas(&V[v1], &I[v1], &V[v2], &I[v2], asc);
                    }
                }
            } else {
                int rot_l = 4 << stage_d;
                int rot_r = 128 - rot_l;
                HVX_VectorPred ml = mleft[stage_d];
                HVX_VectorPred mr = mright[stage_d];
                if (s < 5) {
                    HVX_VectorPred dm = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(idx_vec, Q6_V_vsplat_R(1 << s)), zero_vec);
                    for (int v = 0; v < 8; v++) {
                        HVX_Vector vp = (rot_l == 64) ? Q6_V_vror_VR(V[v], 64) : Q6_V_vmux_QVV(ml, Q6_V_vror_VR(V[v], rot_l), Q6_V_vror_VR(V[v], rot_r));
                        HVX_Vector ip = (rot_l == 64) ? Q6_V_vror_VR(I[v], 64) : Q6_V_vmux_QVV(ml, Q6_V_vror_VR(I[v], rot_l), Q6_V_vror_VR(I[v], rot_r));
                        HVX_VectorPred gt1 = Q6_Q_vcmp_gt_VsfVsf(V[v], vp);
                        HVX_VectorPred gt2 = Q6_Q_vcmp_gt_VsfVsf(vp, V[v]);
                        HVX_VectorPred qa  = Q6_Q_or_QQ(Q6_Q_and_QQ(ml, gt1), Q6_Q_and_QQ(gt2, mr));
                        HVX_VectorPred qs  = Q6_Q_or_QQ(Q6_Q_and_QQ(dm, qa), Q6_Q_and_QQ(Q6_Q_not_Q(dm), Q6_Q_not_Q(qa)));
                        V[v] = Q6_V_vmux_QVV(qs, vp, V[v]);
                        I[v] = Q6_V_vmux_QVV(qs, ip, I[v]);
                    }
                } else {
                    for (int v = 0; v < 8; v++) {
                        bool asc = (s < 8) ? ((((v * 32) >> s) & 1) == 0) : asc_order;
                        HVX_VectorPred dm = asc ? pred_all_1s : pred_all_0s;
                        HVX_Vector vp = (rot_l == 64) ? Q6_V_vror_VR(V[v], 64) : Q6_V_vmux_QVV(ml, Q6_V_vror_VR(V[v], rot_l), Q6_V_vror_VR(V[v], rot_r));
                        HVX_Vector ip = (rot_l == 64) ? Q6_V_vror_VR(I[v], 64) : Q6_V_vmux_QVV(ml, Q6_V_vror_VR(I[v], rot_l), Q6_V_vror_VR(I[v], rot_r));
                        HVX_VectorPred gt1 = Q6_Q_vcmp_gt_VsfVsf(V[v], vp);
                        HVX_VectorPred gt2 = Q6_Q_vcmp_gt_VsfVsf(vp, V[v]);
                        HVX_VectorPred qa  = Q6_Q_or_QQ(Q6_Q_and_QQ(ml, gt1), Q6_Q_and_QQ(gt2, mr));
                        HVX_VectorPred qs  = Q6_Q_or_QQ(Q6_Q_and_QQ(dm, qa), Q6_Q_and_QQ(Q6_Q_not_Q(dm), Q6_Q_not_Q(qa)));
                        V[v] = Q6_V_vmux_QVV(qs, vp, V[v]);
                        I[v] = Q6_V_vmux_QVV(qs, ip, I[v]);
                    }
                }
            }
        }
    }
    for (int v = 0; v < 8; v++) {
        *(HVX_Vector *) (values + v * 128)  = V[v];
        *(HVX_Vector *) (indices + v * 128) = I[v];
    }
}

static inline void legacy_bitonic_cas_32(HVX_Vector * V, HVX_Vector * I, int d, HVX_VectorPred dir_mask, HVX_Vector idx_vec, HVX_Vector zero_vec) {
    const int rot_l = d * 4;
    const HVX_VectorPred ml = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(idx_vec, Q6_V_vsplat_R(d)), zero_vec);
    HVX_Vector vp = (rot_l == 64) ? Q6_V_vror_VR(*V, 64) : Q6_V_vmux_QVV(ml, Q6_V_vror_VR(*V, rot_l), Q6_V_vror_VR(*V, 128 - rot_l));
    HVX_Vector ip = (rot_l == 64) ? Q6_V_vror_VR(*I, 64) : Q6_V_vmux_QVV(ml, Q6_V_vror_VR(*I, rot_l), Q6_V_vror_VR(*I, 128 - rot_l));
    HVX_VectorPred gt1 = Q6_Q_vcmp_gt_VsfVsf(*V, vp);
    HVX_VectorPred gt2 = Q6_Q_vcmp_gt_VsfVsf(vp, *V);
    HVX_VectorPred qasc = Q6_Q_or_QQ(Q6_Q_and_QQ(ml, gt1), Q6_Q_and_QQn(gt2, ml));
    HVX_VectorPred qsw = Q6_Q_or_QQ(Q6_Q_and_QQ(dir_mask, qasc), Q6_Q_and_QQ(Q6_Q_not_Q(dir_mask), Q6_Q_not_Q(qasc)));
    *V = Q6_V_vmux_QVV(qsw, vp, *V);
    *I = Q6_V_vmux_QVV(qsw, ip, *I);
}

// Local pre-PR baseline copy of bitonic_sort_generic_hvx (8 KiB stack V[32]+I[32])
static __attribute__((noinline)) void legacy_bitonic_sort_generic_hvx(uint8_t * values, uint8_t * indices, int K, bool asc_order) {
    HVX_Vector V[32];
    HVX_Vector I[32];
    HVX_Vector zero_vec = Q6_V_vzero();
    HVX_Vector idx_vec  = *(const HVX_Vector *) argsort_ramp_lut;
    for (int v = 0; v < K; v++) {
        V[v] = *(HVX_Vector *) (values + v * 128);
        I[v] = Q6_Vw_vadd_VwVw(idx_vec, Q6_V_vsplat_R(v * 32));
    }
    HVX_VectorPred pred_all_1s = Q6_Q_vcmp_eq_VwVw(zero_vec, zero_vec);
    HVX_VectorPred pred_all_0s = Q6_Q_not_Q(pred_all_1s);
    int M = 5;
    while ((1 << (M - 5)) < K) M++;
    for (int s = 1; s <= M; s++) {
        for (int stage_d = s - 1; stage_d >= 0; stage_d--) {
            int d = 1 << stage_d;
            if (d >= 32) {
                int v_dist = d / 32;
                for (int v1 = 0; v1 < K; v1++) {
                    if ((v1 & v_dist) == 0) {
                        int v2 = v1 + v_dist;
                        bool asc = (s < M) ? ((((v1 * 32) >> s) % 2) == 0) : asc_order;
                        vec_cas(&V[v1], &I[v1], &V[v2], &I[v2], asc);
                    }
                }
            } else {
                if (s < 5) {
                    HVX_VectorPred dm = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(idx_vec, Q6_V_vsplat_R(1 << s)), zero_vec);
                    for (int v = 0; v < K; v++) {
                        legacy_bitonic_cas_32(&V[v], &I[v], d, dm, idx_vec, zero_vec);
                    }
                } else {
                    for (int v = 0; v < K; v++) {
                        bool asc = (s < M) ? ((((v * 32) >> s) % 2) == 0) : asc_order;
                        HVX_VectorPred dm = asc ? pred_all_1s : pred_all_0s;
                        legacy_bitonic_cas_32(&V[v], &I[v], d, dm, idx_vec, zero_vec);
                    }
                }
            }
        }
    }
    for (int v = 0; v < K; v++) {
        *(HVX_Vector *) (values + v * 128)  = V[v];
        *(HVX_Vector *) (indices + v * 128) = I[v];
    }
}

typedef void (*fn_sort_gen_t)(uint8_t *, uint8_t *, int, bool);
typedef void (*fn_sort_256_t)(uint8_t *, uint8_t *, bool);
typedef void (*fn_sort_vtcm_t)(uint8_t *, uint8_t *, uint32_t, bool);

static volatile fn_sort_gen_t  g_sort_gen     = bitonic_sort_generic_hvx;
static volatile fn_sort_gen_t  g_sort_gen_old = legacy_bitonic_sort_generic_hvx;
static volatile fn_sort_256_t  g_sort_256     = bitonic_sort_256_hvx;
static volatile fn_sort_256_t  g_sort_256_old = legacy_bitonic_sort_256_hvx;
static volatile fn_sort_vtcm_t g_sort_vtcm    = bitonic_sort_vtcm_desc;

static float   as_orig[1024] __attribute__((aligned(128)));
static float   as_vals[1024] __attribute__((aligned(128)));
static int32_t as_idxs[1024] __attribute__((aligned(128)));
static uint8_t as_seen[1024];

static void as_fill_input(int n) {
    for (int i = 0; i < n; ++i) {
        if ((i % 19) == 0)      as_orig[i] = 3.25f; // ties
        else if ((i % 23) == 0) as_orig[i] = -3.25f;
        else if (i == 1)        as_orig[i] = 0.0f;
        else if (i == 2)        as_orig[i] = -1e15f;
        else if (i == 3)        as_orig[i] = 1e15f;
        else                    as_orig[i] = as_rand_f32(-50.0f, 50.0f);
    }
}

static int as_verify(const char * tag, int n, bool asc) {
    memset(as_seen, 0, (size_t) n);
    for (int i = 0; i < n; ++i) {
        if (isnan(as_vals[i]) || isinf(as_vals[i])) {
            printf("FAIL %s: non-finite val at %d\n", tag, i);
            return 1;
        }
        int32_t idx = as_idxs[i];
        if (idx < 0 || idx >= n || as_seen[idx]) {
            printf("FAIL %s: bad/dup idx=%d at %d\n", tag, (int) idx, i);
            return 1;
        }
        as_seen[idx] = 1;
        if (as_f32_bits(as_vals[i]) != as_f32_bits(as_orig[idx])) {
            printf("FAIL %s: val/idx mismatch at %d (got %g vs orig[%d]=%g)\n",
                   tag, i, as_vals[i], (int) idx, as_orig[idx]);
            return 1;
        }
        if (i > 0) {
            bool ok = asc ? (as_vals[i - 1] <= as_vals[i]) : (as_vals[i - 1] >= as_vals[i]);
            if (!ok) {
                printf("FAIL %s: unsorted at %d (%g vs %g, asc=%d)\n",
                       tag, i, as_vals[i - 1], as_vals[i], (int) asc);
                return 1;
            }
        }
    }
    return 0;
}

int test_argsort_parity(void) {
    const int ks[5] = { 1, 2, 4, 16, 32 };
    for (int ki = 0; ki < 5; ++ki) {
        volatile int K = ks[ki];
        int n = K * 32;
        as_fill_input(n);
        for (int asc = 0; asc <= 1; ++asc) {
            memcpy(as_vals, as_orig, (size_t) n * sizeof(float));
            memset(as_idxs, 0x5A, (size_t) n * sizeof(int32_t));
            g_sort_gen((uint8_t *) as_vals, (uint8_t *) as_idxs, K, asc != 0);
            if (as_verify("bitonic_sort_generic_hvx", n, asc != 0)) return 1;
        }
    }
    as_fill_input(256);
    for (int asc = 0; asc <= 1; ++asc) {
        memcpy(as_vals, as_orig, 256u * sizeof(float));
        memset(as_idxs, 0x5A, 256u * sizeof(int32_t));
        g_sort_256((uint8_t *) as_vals, (uint8_t *) as_idxs, asc != 0);
        if (as_verify("bitonic_sort_256_hvx", 256, asc != 0)) return 1;
    }
    const uint32_t nvs[2] = { 4u, 8u };
    for (int vi = 0; vi < 2; ++vi) {
        volatile uint32_t nv = nvs[vi];
        int n = (int) (nv * 32u);
        as_fill_input(n);
        memcpy(as_vals, as_orig, (size_t) n * sizeof(float));
        memset(as_idxs, 0x5A, (size_t) n * sizeof(int32_t));
        g_sort_vtcm((uint8_t *) as_vals, (uint8_t *) as_idxs, nv, true);
        if (as_verify("bitonic_sort_vtcm_desc", n, false)) return 1;
    }
    printf("  argsort parity: PASS (generic K=1..32, 256 asc/desc, vtcm_desc nv=4,8)\n");
    return 0;
}

void test_argsort_bench(void) {
    as_fill_input(1024);
    volatile int iters_256 = 8;
    volatile int iters_gen = 4;
    volatile int K32 = 32;

    uint64_t t0 = as_read_pcycles();
    for (int it = 0; it < iters_256; ++it) {
        memcpy(as_vals, as_orig, 256u * sizeof(float));
        g_sort_256_old((uint8_t *) as_vals, (uint8_t *) as_idxs, false);
    }
    uint64_t c_256_old = (as_read_pcycles() - t0) / (uint64_t) iters_256;

    t0 = as_read_pcycles();
    for (int it = 0; it < iters_256; ++it) {
        memcpy(as_vals, as_orig, 256u * sizeof(float));
        g_sort_256((uint8_t *) as_vals, (uint8_t *) as_idxs, false);
    }
    uint64_t c_256_new = (as_read_pcycles() - t0) / (uint64_t) iters_256;

    t0 = as_read_pcycles();
    for (int it = 0; it < iters_gen; ++it) {
        memcpy(as_vals, as_orig, 1024u * sizeof(float));
        g_sort_gen_old((uint8_t *) as_vals, (uint8_t *) as_idxs, K32, false);
    }
    uint64_t c_gen_old = (as_read_pcycles() - t0) / (uint64_t) iters_gen;

    t0 = as_read_pcycles();
    for (int it = 0; it < iters_gen; ++it) {
        memcpy(as_vals, as_orig, 1024u * sizeof(float));
        g_sort_gen((uint8_t *) as_vals, (uint8_t *) as_idxs, K32, false);
    }
    uint64_t c_gen_new = (as_read_pcycles() - t0) / (uint64_t) iters_gen;

    printf("  BENCH bitonic_sort_256_hvx      : old=%llu new=%llu speedup=%.3fx\n",
           (unsigned long long) c_256_old, (unsigned long long) c_256_new,
           (double) c_256_old / (double) c_256_new);
    printf("  BENCH bitonic_sort_generic(1024): old=%llu new=%llu speedup=%.3fx\n",
           (unsigned long long) c_gen_old, (unsigned long long) c_gen_new,
           (double) c_gen_old / (double) c_gen_new);
}

#elif defined(TEST_LID_DRIVER)

#include "sim-stubs.h"
#include "lightning-indexer-ops.c"

#include <math.h>
#include <stdio.h>
#include <string.h>
#include <hexagon_sim_timer.h>

static uint32_t lid_rng_state = 0x243F6A88u;
static float lid_rand_f32(float lo, float hi) {
    lid_rng_state = lid_rng_state * 1664525u + 1013904223u;
    float u = (float) (lid_rng_state >> 8) * (1.0f / 16777216.0f);
    return lo + (hi - lo) * u;
}

static uint64_t lid_read_pcycles(void) {
    return hexagon_sim_read_pcycles();
}

// Local pre-PR baseline copy of lid_compute_row2 (h += 4 loop -> 24..51 spills)
static __attribute__((noinline)) void legacy_lid_compute_row2(
        float * restrict o0,
        float * restrict o1,
        const HVX_Vector * restrict q_t,
        const HVX_Vector * restrict w_t,
        const HVX_Vector * restrict kt0,
        const HVX_Vector * restrict kt1,
        const uint8_t * restrict m0,
        const uint8_t * restrict m1,
        uint32_t D,
        uint32_t n_head,
        uint8_t flags) {
    HVX_VectorPair out0 = Q6_W_vzero();
    HVX_VectorPair out1 = Q6_W_vzero();
    const bool unit_w = (flags & HTP_LID_FLAG_UNIT_WEIGHTS) != 0;

    uint32_t h = 0;
    for (; h + 4 <= n_head; h += 4) {
        const HVX_Vector * restrict q0 = q_t + h * D;
        const HVX_Vector * restrict q1 = q0 + D;
        const HVX_Vector * restrict q2 = q1 + D;
        const HVX_Vector * restrict q3 = q2 + D;

        HVX_VectorPair a0 = Q6_W_vzero();
        HVX_VectorPair a1 = Q6_W_vzero();
        HVX_VectorPair a2 = Q6_W_vzero();
        HVX_VectorPair a3 = Q6_W_vzero();
        HVX_VectorPair b0 = Q6_W_vzero();
        HVX_VectorPair b1 = Q6_W_vzero();
        HVX_VectorPair b2 = Q6_W_vzero();
        HVX_VectorPair b3 = Q6_W_vzero();

        for (uint32_t d = 0; d < D; ++d) {
            const HVX_Vector k0 = kt0[d];
            const HVX_Vector k1 = kt1[d];
            const HVX_Vector v0 = q0[d];
            const HVX_Vector v1 = q1[d];
            const HVX_Vector v2 = q2[d];
            const HVX_Vector v3 = q3[d];

            a0 = lid_mpyacc(a0, k0, v0);
            a1 = lid_mpyacc(a1, k0, v1);
            a2 = lid_mpyacc(a2, k0, v2);
            a3 = lid_mpyacc(a3, k0, v3);

            b0 = lid_mpyacc(b0, k1, v0);
            b1 = lid_mpyacc(b1, k1, v1);
            b2 = lid_mpyacc(b2, k1, v2);
            b3 = lid_mpyacc(b3, k1, v3);
        }

        if (unit_w) {
            out0 = lid_head_acc_unit(out0, a0);
            out0 = lid_head_acc_unit(out0, a1);
            out0 = lid_head_acc_unit(out0, a2);
            out0 = lid_head_acc_unit(out0, a3);
            out1 = lid_head_acc_unit(out1, b0);
            out1 = lid_head_acc_unit(out1, b1);
            out1 = lid_head_acc_unit(out1, b2);
            out1 = lid_head_acc_unit(out1, b3);
        } else {
            out0 = lid_head_acc(out0, a0, w_t[h + 0]);
            out0 = lid_head_acc(out0, a1, w_t[h + 1]);
            out0 = lid_head_acc(out0, a2, w_t[h + 2]);
            out0 = lid_head_acc(out0, a3, w_t[h + 3]);
            out1 = lid_head_acc(out1, b0, w_t[h + 0]);
            out1 = lid_head_acc(out1, b1, w_t[h + 1]);
            out1 = lid_head_acc(out1, b2, w_t[h + 2]);
            out1 = lid_head_acc(out1, b3, w_t[h + 3]);
        }
    }
    for (; h < n_head; ++h) {
        const HVX_Vector * restrict q0 = q_t + h * D;
        HVX_VectorPair a0 = Q6_W_vzero();
        HVX_VectorPair b0 = Q6_W_vzero();
        for (uint32_t d = 0; d < D; ++d) {
            const HVX_Vector v0 = q0[d];
            a0 = lid_mpyacc(a0, kt0[d], v0);
            b0 = lid_mpyacc(b0, kt1[d], v0);
        }
        if (unit_w) {
            out0 = lid_head_acc_unit(out0, a0);
            out1 = lid_head_acc_unit(out1, b0);
        } else {
            out0 = lid_head_acc(out0, a0, w_t[h]);
            out1 = lid_head_acc(out1, b0, w_t[h]);
        }
    }
    lid_store_row(o0, out0, m0, flags);
    lid_store_row(o1, out1, m1, flags);
}

typedef void (*fn_lid_row_t)(float *, const HVX_Vector *, const HVX_Vector *, const HVX_Vector *, const uint8_t *, uint32_t, uint32_t, uint8_t);
typedef void (*fn_lid_row2_t)(float *, float *, const HVX_Vector *, const HVX_Vector *, const HVX_Vector *, const HVX_Vector *, const uint8_t *, const uint8_t *, uint32_t, uint32_t, uint8_t);
typedef void (*fn_lid_splat_t)(HVX_Vector *, uint8_t *, const uint8_t *, const uint8_t *, HVX_Vector *, size_t, uint32_t, uint32_t, uint32_t);

static volatile fn_lid_row_t   g_lid_row      = lid_compute_row;
static volatile fn_lid_row2_t  g_lid_row2     = lid_compute_row2;
static volatile fn_lid_row2_t  g_lid_row2_old = legacy_lid_compute_row2;
static volatile fn_lid_splat_t g_lid_splat    = lid_prep_splat_step;

#define LID_TEST_D      128u
#define LID_TEST_NHEAD  8u
#define LID_TEST_KV     64u

static float      lid_q_raw[LID_TEST_NHEAD * LID_TEST_D] __attribute__((aligned(128)));
static float      lid_q_f16r[LID_TEST_NHEAD * LID_TEST_D];
static float      lid_w_raw[LID_TEST_NHEAD]              __attribute__((aligned(128)));
static uint8_t    lid_qh_tmp[LID_TEST_D * 2]             __attribute__((aligned(128)));
static HVX_Vector lid_q_sp[LID_TEST_NHEAD * LID_TEST_D]  __attribute__((aligned(128)));
static HVX_Vector lid_w_sp[LID_TEST_NHEAD]               __attribute__((aligned(128)));
static __fp16     lid_kt0[LID_TEST_D * LID_TEST_KV]      __attribute__((aligned(128)));
static __fp16     lid_kt1[LID_TEST_D * LID_TEST_KV]      __attribute__((aligned(128)));
static float      lid_kt0_f32[LID_TEST_D * LID_TEST_KV];
static float      lid_kt1_f32[LID_TEST_D * LID_TEST_KV];
static float      lid_m0_f32[LID_TEST_KV]                __attribute__((aligned(128)));
static float      lid_m1_f32[LID_TEST_KV]                __attribute__((aligned(128)));
static __fp16     lid_m0_f16[LID_TEST_KV]                __attribute__((aligned(128)));
static __fp16     lid_m1_f16[LID_TEST_KV]                __attribute__((aligned(128)));
static float      lid_o0[LID_TEST_KV]                    __attribute__((aligned(128)));
static float      lid_o1[LID_TEST_KV]                    __attribute__((aligned(128)));

static void lid_init_data(void) {
    for (uint32_t i = 0; i < LID_TEST_NHEAD * LID_TEST_D; ++i) {
        lid_q_raw[i]  = lid_rand_f32(-0.5f, 0.5f);
        lid_q_f16r[i] = (float) ((__fp16) lid_q_raw[i]);
    }
    for (uint32_t h = 0; h < LID_TEST_NHEAD; ++h) {
        lid_w_raw[h] = lid_rand_f32(0.1f, 1.5f);
    }
    for (uint32_t i = 0; i < LID_TEST_D * LID_TEST_KV; ++i) {
        lid_kt0[i]     = (__fp16) lid_rand_f32(-0.5f, 0.5f);
        lid_kt1[i]     = (__fp16) lid_rand_f32(-0.5f, 0.5f);
        lid_kt0_f32[i] = (float) lid_kt0[i];
        lid_kt1_f32[i] = (float) lid_kt1[i];
    }
    for (uint32_t kv = 0; kv < LID_TEST_KV; ++kv) {
        if (kv >= 48u) {
            lid_m0_f32[kv] = -INFINITY;
            lid_m0_f16[kv] = (__fp16) -INFINITY;
        } else {
            lid_m0_f32[kv] = (kv & 1u) ? -0.25f : 0.0f;
            lid_m0_f16[kv] = (__fp16) lid_m0_f32[kv];
        }
        if (kv >= 52u) {
            lid_m1_f32[kv] = -INFINITY;
            lid_m1_f16[kv] = (__fp16) -INFINITY;
        } else {
            lid_m1_f32[kv] = (kv & 3u) ? -0.5f : 0.0f;
            lid_m1_f16[kv] = (__fp16) lid_m1_f32[kv];
        }
    }
    volatile uint32_t D = LID_TEST_D;
    volatile uint32_t nh = LID_TEST_NHEAD;
    g_lid_splat(lid_q_sp, lid_qh_tmp, (const uint8_t *) lid_q_raw, (const uint8_t *) lid_w_raw,
                lid_w_sp, LID_TEST_D * sizeof(float), D, 0u, nh);
}

static int lid_check_block(const char * tag, const float * got, const float * kt_f32,
                           const void * mask, uint32_t D, uint32_t n_head, uint8_t flags) {
    const bool unit_w  = (flags & HTP_LID_FLAG_UNIT_WEIGHTS) != 0;
    const bool no_mask = (flags & HTP_LID_FLAG_NO_MASK) != 0;
    const bool m_f32   = (flags & HTP_LID_FLAG_MASK_F32) != 0;
    for (uint32_t kv = 0; kv < LID_TEST_KV; ++kv) {
        float acc = 0.0f;
        for (uint32_t h = 0; h < n_head; ++h) {
            float dot = 0.0f;
            for (uint32_t d = 0; d < D; ++d) {
                dot += lid_q_f16r[h * D + d] * kt_f32[d * LID_TEST_KV + kv];
            }
            if (dot < 0.0f) dot = 0.0f;
            acc += unit_w ? dot : (dot * lid_w_raw[h]);
        }
        float mv = 0.0f;
        if (!no_mask) {
            mv = m_f32 ? ((const float *) mask)[kv] : (float) ((const __fp16 *) mask)[kv];
        }
        float ref = acc + mv;
        float g = got[kv];
        if (isnan(g)) {
            printf("FAIL %s: NaN at kv=%u\n", tag, (unsigned) kv);
            return 1;
        }
        if (isinf(ref)) {
            if (!(isinf(g) && g < 0.0f)) {
                printf("FAIL %s: expected -inf at kv=%u, got %g\n", tag, (unsigned) kv, g);
                return 1;
            }
        } else {
            if (isinf(g)) {
                printf("FAIL %s: unexpected inf at kv=%u (ref=%g)\n", tag, (unsigned) kv, ref);
                return 1;
            }
            float err = fabsf(g - ref);
            if (err > 1e-2f) {
                printf("FAIL %s: kv=%u got=%g ref=%g err=%g\n", tag, (unsigned) kv, g, ref, err);
                return 1;
            }
        }
    }
    return 0;
}

int test_lid_parity(void) {
    lid_init_data();
    const uint32_t heads[2] = { 8u, 7u };
    const uint8_t  flag_cases[4] = {
        HTP_LID_FLAG_NO_MASK,
        HTP_LID_FLAG_NO_MASK | HTP_LID_FLAG_UNIT_WEIGHTS,
        HTP_LID_FLAG_MASK_F32,
        0u, // F16 mask + weighted
    };
    volatile uint32_t D = LID_TEST_D;
    for (int hi = 0; hi < 2; ++hi) {
        volatile uint32_t nh = heads[hi];
        for (int fi = 0; fi < 4; ++fi) {
            uint8_t fl = flag_cases[fi];
            const uint8_t * m0 = (fl & HTP_LID_FLAG_NO_MASK) ? NULL
                               : ((fl & HTP_LID_FLAG_MASK_F32) ? (const uint8_t *) lid_m0_f32 : (const uint8_t *) lid_m0_f16);
            const uint8_t * m1 = (fl & HTP_LID_FLAG_NO_MASK) ? NULL
                               : ((fl & HTP_LID_FLAG_MASK_F32) ? (const uint8_t *) lid_m1_f32 : (const uint8_t *) lid_m1_f16);
            g_lid_row(lid_o0, lid_q_sp, lid_w_sp, (const HVX_Vector *) lid_kt0, m0, D, nh, fl);
            if (lid_check_block("lid_compute_row", lid_o0, lid_kt0_f32, m0, D, nh, fl)) return 1;

            g_lid_row2(lid_o0, lid_o1, lid_q_sp, lid_w_sp,
                       (const HVX_Vector *) lid_kt0, (const HVX_Vector *) lid_kt1,
                       m0, m1, D, nh, fl);
            if (lid_check_block("lid_compute_row2[0]", lid_o0, lid_kt0_f32, m0, D, nh, fl)) return 1;
            if (lid_check_block("lid_compute_row2[1]", lid_o1, lid_kt1_f32, m1, D, nh, fl)) return 1;
        }
    }
    printf("  lid parity: PASS (row + row2, n_head=7,8, no_mask/f32_mask/f16_mask, unit_w=0,1)\n");
    return 0;
}

void test_lid_bench(void) {
    lid_init_data();
    volatile uint32_t D  = LID_TEST_D;
    volatile uint32_t nh = LID_TEST_NHEAD;
    volatile int iters = 8;

    uint64_t t0 = lid_read_pcycles();
    for (int it = 0; it < iters; ++it) {
        g_lid_row2_old(lid_o0, lid_o1, lid_q_sp, lid_w_sp,
                       (const HVX_Vector *) lid_kt0, (const HVX_Vector *) lid_kt1,
                       (const uint8_t *) lid_m0_f32, (const uint8_t *) lid_m1_f32,
                       D, nh, HTP_LID_FLAG_MASK_F32);
    }
    uint64_t c_old = (lid_read_pcycles() - t0) / (uint64_t) iters;

    t0 = lid_read_pcycles();
    for (int it = 0; it < iters; ++it) {
        g_lid_row2(lid_o0, lid_o1, lid_q_sp, lid_w_sp,
                   (const HVX_Vector *) lid_kt0, (const HVX_Vector *) lid_kt1,
                   (const uint8_t *) lid_m0_f32, (const uint8_t *) lid_m1_f32,
                   D, nh, HTP_LID_FLAG_MASK_F32);
    }
    uint64_t c_new = (lid_read_pcycles() - t0) / (uint64_t) iters;

    printf("  BENCH lid_compute_row2(D=128,H=8): old=%llu new=%llu speedup=%.3fx\n",
           (unsigned long long) c_old, (unsigned long long) c_new,
           (double) c_old / (double) c_new);
}

#else // Main driver: hvx-exp.h + invokes argsort and lid drivers

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <hexagon_sim_timer.h>

#include "hvx-exp.h"

extern int  test_argsort_parity(void);
extern void test_argsort_bench(void);
extern int  test_lid_parity(void);
extern void test_lid_bench(void);

static uint64_t read_pcycles(void) {
    return hexagon_sim_read_pcycles();
}

// Local pre-PR baseline copy of hvx_vec_exp_f32 (7th-order Taylor + hvx_vec_floor_f32)
static inline HVX_Vector legacy_hvx_vec_exp_f32(HVX_Vector in_vec) {
    const HVX_Vector v_exp_min_x  = Q6_V_vsplat_R(EXP_RANGE_L);
    const HVX_Vector v_exp_max_x  = Q6_V_vsplat_R(EXP_RANGE_R);
    const HVX_Vector v_zero       = Q6_V_vzero();
    const HVX_Vector v_one_f32    = Q6_V_vsplat_R(EXP_ONE);
    const HVX_Vector v_log2e      = Q6_V_vsplat_R(EXP_LOG2E);
    const HVX_Vector v_ln2        = Q6_V_vsplat_R(EXP_LOGN2);
    const HVX_Vector v_c0         = Q6_V_vsplat_R(EXP_COEFF_0);
    const HVX_Vector v_c1         = Q6_V_vsplat_R(EXP_COEFF_1);
    const HVX_Vector v_c2         = Q6_V_vsplat_R(EXP_COEFF_2);
    const HVX_Vector v_c3         = Q6_V_vsplat_R(EXP_COEFF_3);
    const HVX_Vector v_c4         = Q6_V_vsplat_R(EXP_COEFF_4);
    const HVX_Vector v_c5         = Q6_V_vsplat_R(EXP_COEFF_5);

    HVX_Vector x = Q6_Vsf_vmax_VsfVsf(in_vec, v_exp_min_x);
    x            = Q6_Vsf_vmin_VsfVsf(x, v_exp_max_x);

    HVX_Vector t = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x, v_log2e));
    HVX_Vector f = hvx_vec_floor_f32(t);
    HVX_Vector r = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(x, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(f, v_ln2))));

    HVX_Vector p = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(r, v_c5), v_c4);
    p            = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(p), r), v_c3);
    p            = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(p), r), v_c2);
    p            = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(p), r), v_c1);
    p            = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(p), r), v_c0);
    p            = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(p), r), v_one_f32);
    p            = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(p), r), v_one_f32);

    HVX_Vector k = Q6_Vw_equals_Vsf(f);
    HVX_Vector e = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(p), k, IEEE_VSF_MANTLEN);
    return Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(in_vec, v_exp_min_x), e, v_zero);
}

static __attribute__((noinline)) void legacy_hvx_exp_f32_aligned(
        uint8_t * restrict dst, const uint8_t * restrict src, int num_elems, bool negate) {
    const int nvec = num_elems / VLEN_FP32;
    const int nloe = num_elems % VLEN_FP32;
    const HVX_Vector max_exp = Q6_V_vsplat_R(EXP_RANGE_R);
    const HVX_Vector inf     = Q6_V_vsplat_R(0x7F800000);
    const HVX_Vector * restrict vsrc = (const HVX_Vector *) src;
    HVX_Vector * restrict vdst       = (HVX_Vector *) dst;
    for (int i = 0; i < nvec; ++i) {
        HVX_Vector x = negate ? hvx_vec_neg_f32(vsrc[i]) : vsrc[i];
        HVX_VectorPred p = Q6_Q_vcmp_gt_VsfVsf(x, max_exp);
        vdst[i] = Q6_V_vmux_QVV(p, inf, legacy_hvx_vec_exp_f32(x));
    }
    if (nloe > 0) {
        HVX_Vector x = negate ? hvx_vec_neg_f32(vsrc[nvec]) : vsrc[nvec];
        HVX_VectorPred p = Q6_Q_vcmp_gt_VsfVsf(x, max_exp);
        hvx_vec_store_a((void *) &vdst[nvec], nloe * SIZEOF_FP32, Q6_V_vmux_QVV(p, inf, legacy_hvx_vec_exp_f32(x)));
    }
}

static inline float exp_f32_from_bits(uint32_t u) {
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static __attribute__((noinline)) void call_hvx_vec_exp_f32_direct(float * restrict dst, const float * restrict src) {
    *(HVX_Vector *) dst = hvx_vec_exp_f32(*(const HVX_Vector *) src);
}

typedef void (*fn_exp_t)(uint8_t *, const uint8_t *, int, bool);
typedef void (*fn_exp_vec_t)(float *, const float *);
static volatile fn_exp_t     g_exp_a      = hvx_exp_f32_aligned;
static volatile fn_exp_t     g_exp_u      = hvx_exp_f32_unaligned;
static volatile fn_exp_t     g_exp_a_old  = legacy_hvx_exp_f32_aligned;
static volatile fn_exp_vec_t g_exp_direct = call_hvx_vec_exp_f32_direct;

static float exp_src[1088] __attribute__((aligned(128)));
static float exp_dst[1088] __attribute__((aligned(128)));

static int test_exp_parity(void) {
    const int   sizes[4]   = { 17, 32, 145, 1024 };
    const float max_finite = exp_f32_from_bits(0x42B17217u); // largest FP32 with exp(x) <= FLT_MAX
    const float min_inf    = exp_f32_from_bits(0x42B17218u); // 1 ULP above max_finite -> +Inf
    double max_rel = 0.0;

    // Direct unguarded hvx_vec_exp_f32 boundary check: must saturate cleanly with ZERO NaN.
    {
        for (int i = 0; i < 32; ++i) {
            exp_src[i] = 0.0f;
        }
        exp_src[0] = max_finite;
        exp_src[1] = min_inf;
        exp_src[2] = 100.0f;
        exp_src[3] = INFINITY;
        exp_src[4] = -INFINITY;
        exp_src[5] = -87.0f;
        exp_src[6] = 0.0f;
        g_exp_direct(exp_dst, exp_src);
        for (int i = 0; i < 7; ++i) {
            float g = exp_dst[i];
            if (isnan(g)) {
                printf("FAIL hvx_vec_exp_f32 direct NaN at lane %d (x=%g)\n", i, exp_src[i]);
                return 1;
            }
            if (i <= 3) {
                if (isinf(g) || !(g > 3.0e38f)) {
                    printf("FAIL hvx_vec_exp_f32 direct saturation lane %d (x=%g): got=%g\n", i, exp_src[i], g);
                    return 1;
                }
            } else if (i == 4 || i == 5) {
                if (g != 0.0f) {
                    printf("FAIL hvx_vec_exp_f32 direct underflow lane %d (x=%g): got=%g\n", i, exp_src[i], g);
                    return 1;
                }
            }
        }
    }

    for (int unaligned = 0; unaligned <= 1; ++unaligned) {
        int off = unaligned ? 3 : 0;
        for (int si = 0; si < 4; ++si) {
            volatile int n = sizes[si];
            for (int neg = 0; neg <= 1; ++neg) {
                for (int i = 0; i < n; ++i) {
                    float x;
                    if (i == 0)       x = 0.0f;
                    else if (i == 1)  x = -0.0f;
                    else if (i == 2)  x = -87.0f;
                    else if (i == 3)  x = -92.5f;
                    else if (i == 4)  x = 88.7228f;
                    else if (i == 5)  x = max_finite; // 0x42B17217 -> finite
                    else if (i == 6)  x = min_inf;    // 0x42B17218 -> +Inf
                    else if (i == 7)  x = 95.0f;
                    else if (i == 8)  x = INFINITY;
                    else if (i == 9)  x = -INFINITY;
                    else if (i == 10) x = -86.5f;
                    else {
                        float t = (float) i / (float) (n > 1 ? n - 1 : 1);
                        x = -86.5f + t * (88.5f - (-86.5f));
                    }
                    exp_src[off + i] = neg ? -x : x;
                }
                for (int i = 0; i < 64; ++i) {
                    exp_dst[off + n + i] = 12345.625f;
                }
                if (unaligned) {
                    g_exp_u((uint8_t *) &exp_dst[off], (const uint8_t *) &exp_src[off], n, neg != 0);
                } else {
                    g_exp_a((uint8_t *) &exp_dst[off], (const uint8_t *) &exp_src[off], n, neg != 0);
                }
                for (int i = 0; i < 32; ++i) {
                    if (exp_dst[off + n + i] != 12345.625f) {
                        printf("FAIL hvx_exp_f32 sentinel overwritten (u=%d n=%d neg=%d idx=%d)\n",
                               unaligned, n, neg, i);
                        return 1;
                    }
                }
                for (int i = 0; i < n; ++i) {
                    float x = neg ? -exp_src[off + i] : exp_src[off + i];
                    float g = exp_dst[off + i];
                    if (isnan(g)) {
                        printf("FAIL hvx_exp_f32 NaN at x=%g (u=%d n=%d neg=%d)\n", x, unaligned, n, neg);
                        return 1;
                    }
                    if (x > max_finite) {
                        if (!(isinf(g) && g > 0.0f)) {
                            printf("FAIL hvx_exp_f32 expected +inf at x=%g, got %g\n", x, g);
                            return 1;
                        }
                    } else if (x <= -87.0f) {
                        if (g != 0.0f) {
                            printf("FAIL hvx_exp_f32 expected 0.0f at x=%g, got %g\n", x, g);
                            return 1;
                        }
                    } else {
                        if (isinf(g)) {
                            printf("FAIL hvx_exp_f32 unexpected inf at x=%g\n", x);
                            return 1;
                        }
#if __HVX_ARCH__ >= 79
                        if (x == 0.0f && g != 1.0f) {
                            printf("FAIL hvx_exp_f32 expected exact 1.0f at x=0, got %.9g\n", g);
                            return 1;
                        }
#else
                        if (x == 0.0f && fabsf(g - 1.0f) > 2.0e-7f) {
                            printf("FAIL hvx_exp_f32 expected ~1.0f at x=0, got %.9g\n", g);
                            return 1;
                        }
#endif
                        double ref = exp((double) x);
                        double rel = fabs((double) g - ref) / (ref > 1e-38 ? ref : 1e-38);
                        if (rel > max_rel) max_rel = rel;
#if __HVX_ARCH__ >= 79
                        const double max_allowed_rel = 2.0e-6;
#else
                        const double max_allowed_rel = 2.0e-5; // v73 qf32 23-bit magnitude (2 ULPs at |x|=88.7)
#endif
                        if (rel > max_allowed_rel) {
                            printf("FAIL hvx_exp_f32 x=%g got=%.9g ref=%.9g rel=%g\n", x, g, ref, rel);
                            return 1;
                        }
                    }
                }
            }
        }
    }
    printf("  hvx_exp_f32 parity: PASS (aligned+unaligned, neg=0/1, n=17..1024, max_rel=%.3e)\n", max_rel);
    return 0;
}

static void test_exp_bench(void) {
    volatile int n = 1024;
    volatile int iters = 16;
    for (int i = 0; i < 1024; ++i) {
        exp_src[i] = -20.0f + 40.0f * ((float) i / 1023.0f);
    }

    uint64_t t0 = read_pcycles();
    for (int it = 0; it < iters; ++it) {
        g_exp_a_old((uint8_t *) exp_dst, (const uint8_t *) exp_src, n, false);
    }
    uint64_t c_old = (read_pcycles() - t0) / (uint64_t) iters;

    t0 = read_pcycles();
    for (int it = 0; it < iters; ++it) {
        g_exp_a((uint8_t *) exp_dst, (const uint8_t *) exp_src, n, false);
    }
    uint64_t c_new = (read_pcycles() - t0) / (uint64_t) iters;

    printf("  BENCH hvx_exp_f32_aligned(1024) : old=%llu new=%llu speedup=%.3fx\n",
           (unsigned long long) c_old, (unsigned long long) c_new,
           (double) c_old / (double) c_new);
}

int main(int argc, char ** argv) {
    bool bench_only = (argc > 1 && strcmp(argv[1], "--bench-only") == 0);
    if (!bench_only) {
        if (test_exp_parity() != 0)     return 1;
        if (test_argsort_parity() != 0) return 1;
        if (test_lid_parity() != 0)     return 1;
        printf("test-hvx-lid-sort-exp-sim: PASS\n");
        return 0;
    }
    test_exp_bench();
    test_argsort_bench();
    test_lid_bench();
    printf("test-hvx-lid-sort-exp-sim: BENCH_PASS\n");
    return 0;
}

#endif
