// Hexagon simulator regression test for unmasked HMX FlashAttention tail-column masking
// (kv_rows % 128 in [65, 127], e.g. fa_softmax_general's c + 64 < kv_rows -> c + 128 <= kv_rows).
//
// Sweep kv_rows in [65, 127] plus boundary sizes.
//   1. Sanity-check m and l on selected clean rows against a scalar FP32 reference
//      with tolerance for the approximate exponential. All P, D, m and l must be finite.
//   2. Zero tail leakage (0-ULP invariance): poisoning out-of-bounds columns [kv_rows, Bc) with
//      either stale positive scores (+12.0h) or zero-padding (+0.0h) while valid scores are
//      negative produces 0-ULP bit-identical P, m_vec, l_vec, and D, with all OOB P lanes == 0.

#include <hexagon_standalone.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "sim-stubs.h"
#include "flash-attn-ops.c"

#define TEST_BC         256u
#define TEST_N_ROWS     64u
#define TEST_N_RTILES   (TEST_N_ROWS / 32u)
#define TEST_N_CTILES   (TEST_BC / 32u)
#define TEST_TILE_ELEMS (TEST_N_RTILES * TEST_N_CTILES * 1024u)
#define TEST_D_ELEMS    (TEST_N_RTILES * 1024u)

// Strictly negative FP16 scores in [-3.5h, -0.5h] so both +12.0h (stale S_tiles) and
// +0.0h (zero-padded S_tiles) strictly exceed valid rowmax and visibly corrupt rowmax/rowsum/P.
static const uint16_t k_neg_lut[16] = {
    0xc300u, 0xc200u, 0xc100u, 0xc000u, 0xbf00u, 0xbe00u, 0xbd00u, 0xbc00u,
    0xbb00u, 0xba00u, 0xb900u, 0xb800u, 0xbe80u, 0xbd80u, 0xbc80u, 0xbb80u,
};
static float g_neg_f32[16];
static float g_softcap_f32[16];

static uint16_t ddr_s_buf[TEST_TILE_ELEMS]  __attribute__((aligned(128)));
static uint16_t ddr_p_ref[TEST_TILE_ELEMS]  __attribute__((aligned(128)));
static uint16_t ddr_p_tst[TEST_TILE_ELEMS]  __attribute__((aligned(128)));
static uint16_t ddr_d_ref[TEST_D_ELEMS]     __attribute__((aligned(128)));
static uint16_t ddr_d_tst[TEST_D_ELEMS]     __attribute__((aligned(128)));
static uint16_t ddr_slopes[64]              __attribute__((aligned(128)));

static float m_ref[TEST_N_ROWS];
static float l_ref[TEST_N_ROWS];
static float m_tst[TEST_N_ROWS];
static float l_tst[TEST_N_ROWS];

typedef struct {
    __fp16 *     s_tiles;
    __fp16 *     p_tiles;
    __fp16 *     d_tiles;
    HVX_Vector * m_vec;
    HVX_Vector * l_vec;
    HVX_Vector * rbufs;
    __fp16 *     slopes;
} tail_vtcm_t;

static __attribute__((noinline)) void hvx_copy_128(void * dst, const void * src, size_t bytes) {
    HVX_Vector *       d = (HVX_Vector *) dst;
    const HVX_Vector * s = (const HVX_Vector *) src;
    for (size_t i = 0; i < bytes / 128u; ++i) {
        d[i] = s[i];
    }
}

static inline size_t tile_idx(uint32_t r, uint32_t c, uint32_t Bc) {
    const uint32_t r0 = r >> 5;
    const uint32_t r1 = r & 31u;
    const uint32_t tc = c >> 5;
    const uint32_t cc = c & 31u;
    return ((size_t) (r0 * (Bc >> 5) + tc) * 1024u) + (size_t) (r1 >> 1) * 64u + (size_t) cc * 2u + (r1 & 1u);
}

static inline uint32_t score_lut_idx(uint32_t r, uint32_t c) {
    return (r * 5u + c * 7u + (c >> 4)) & 15u;
}

static __attribute__((noinline)) void fill_s_tiles(uint32_t n_rows, uint32_t kv_rows, uint32_t Bc, uint16_t oob_bits) {
    const uint32_t rows_even = (uint32_t) hex_align_up(n_rows, 2);
    for (uint32_t r = 0; r < rows_even; ++r) {
        for (uint32_t c = 0; c < Bc; ++c) {
            ddr_s_buf[tile_idx(r, c, Bc)] = (c < kv_rows) ? k_neg_lut[score_lut_idx(r, c)] : oob_bits;
        }
    }
}

static __attribute__((noinline)) void run_fa_once(
        const tail_vtcm_t * a,
        uint32_t            n_rows_g,
        uint32_t            kv_rows,
        uint32_t            Bc,
        bool                has_softcap,
        bool                has_alibi,
        uint16_t *          p_out,
        uint16_t *          d_out,
        float *             m_out,
        float *             l_out) {
    struct hmx_fa_context factx;
    memset(&factx, 0, sizeof(factx));
    factx.n_hvx           = 1;
    factx.G               = 1;
    factx.div_G           = init_fastdiv_values(1);
    factx.Br              = 64;
    factx.Bc              = Bc;
    factx.g_br            = hex_align_up(n_rows_g, 32);
    factx.has_softcap     = has_softcap;
    factx.logit_softcap   = has_softcap ? (__fp16) 30.0f : (__fp16) 0.0f;
    factx.vtcm_s_tiles[0] = a->s_tiles;
    factx.vtcm_p_tiles[0] = a->p_tiles;
    factx.vtcm_d_tiles[0] = a->d_tiles;
    factx.vtcm_m_vec      = a->m_vec;
    factx.vtcm_l_vec      = a->l_vec;
    factx.vtcm_row_bufs   = a->rbufs;
    factx.row_buf_stride  = Bc / 64u;

    const size_t n_row_tiles = hmx_ceil_div(n_rows_g, 32);
    const size_t p_elems     = n_row_tiles * (Bc / 32u) * 1024u;
    const size_t d_elems     = n_row_tiles * 1024u;

    fa_softmax_args_t sargs;
    memset(&sargs, 0, sizeof(sargs));
    sargs.factx            = &factx;
    sargs.buf_idx          = 0;
    sargs.kv_rows          = kv_rows;
    sargs.n_rows_g         = n_rows_g;
    sargs.n_col_tiles      = hmx_ceil_div(kv_rows, 32);
    sargs.n_tiles_per_bc   = Bc / 32u;
    sargs.n_row_tiles      = n_row_tiles;
    sargs.n_row_tiles_g_br = n_row_tiles;
    sargs.Bc               = Bc;
    sargs.G                = 1;
    sargs.mask             = NULL;
    sargs.has_alibi        = has_alibi;
    sargs.slopes           = has_alibi ? a->slopes : NULL;
    sargs.thread_div       = init_fastdiv_values(1);

    hvx_copy_128(a->s_tiles, ddr_s_buf, p_elems * sizeof(__fp16));
    hvx_splat_u8_a((char *) a->p_tiles, 0x55, p_elems * sizeof(__fp16));
    hvx_splat_u8_a((char *) a->d_tiles, 0x00, d_elems * sizeof(__fp16));
    // Alternate initial (-1e30, KV block 0) and finite (-16.0f, subsequent KV block) m_prev
    // so both first-block softmax and multi-block rescale diagonal d_tiles are exercised.
    float init_m[64] __attribute__((aligned(128)));
    for (uint32_t j = 0; j < 64u; ++j) {
        init_m[j] = (j & 1u) ? -16.0f : HTP_FA_M_INITIAL_VAL;
    }
    memcpy(a->m_vec, init_m, sizeof(init_m));
    hvx_splat_u8_a((char *) a->l_vec, 0, 64 * sizeof(float));

    struct htp_thread_trace tr = { 0 };
    htp_thread_t            th = { NULL, &tr };
    if (!has_softcap && !has_alibi) {
        fa_softmax_thread_nomask(&th, 1, 0, &sargs);
    } else {
        fa_softmax_thread(&th, 1, 0, &sargs);
    }

    memcpy(m_out, a->m_vec, n_rows_g * sizeof(float));
    memcpy(l_out, a->l_vec, n_rows_g * sizeof(float));
    hvx_copy_128(p_out, a->p_tiles, p_elems * sizeof(__fp16));
    hvx_copy_128(d_out, a->d_tiles, d_elems * sizeof(__fp16));
}

typedef struct {
    int      failed_kv;
    int      p_diffs;
    int      oob_p_nonzero;
    int      m_diffs;
    int      l_diffs;
    int      d_diffs;
    int      scalar_fails;
    float    max_m_err;
    float    max_l_err;
    uint32_t first_fail_kv;
} sweep_stats_t;

static __attribute__((noinline)) int scalar_sanity_row(uint32_t r, uint32_t kv_rows, bool has_softcap, float got_m, float got_l) {
    const float * lut = has_softcap ? g_softcap_f32 : g_neg_f32;
    float rmax = -65504.0f;
    for (uint32_t c = 0; c < kv_rows; ++c) {
        const float v = lut[score_lut_idx(r, c)];
        if (v > rmax) {
            rmax = v;
        }
    }
    float rsum = 0.0f;
    for (uint32_t c = 0; c < kv_rows; ++c) {
        rsum += exp2f(lut[score_lut_idx(r, c)] - rmax);
    }
    if (fabsf(got_m - rmax) > 0.25f) {
        return 1;
    }
    if (fabsf(got_l - rsum) > fmaxf(0.08f * rsum, 0.08f)) {
        return 1;
    }
    return 0;
}

static __attribute__((noinline)) void check_one_kv(
        const tail_vtcm_t * a,
        uint32_t            n_rows_g,
        uint32_t            kv_rows,
        bool                has_softcap,
        bool                has_alibi,
        uint16_t            poison_bits,
        bool                do_scalar_check,
        sweep_stats_t *     st) {
    const uint32_t Bc      = TEST_BC;
    const uint32_t n_c     = (kv_rows + 63u) >> 6;
    const uint32_t p_cols  = n_c * 64u;
    const size_t   d_elems = hmx_ceil_div(n_rows_g, 32) * 1024u;

    // 1. Ground truth: out-of-bounds lanes explicitly -inf (0xfbff)
    fill_s_tiles(n_rows_g, kv_rows, Bc, 0xfbffu);
    run_fa_once(a, n_rows_g, kv_rows, Bc, has_softcap, has_alibi, ddr_p_ref, ddr_d_ref, m_ref, l_ref);

    int sc_bad = 0;
    if (do_scalar_check) {
        // Row 0 has m_prev = HTP_FA_M_INITIAL_VAL (block 0), so m_ref[0] == rmax and l_ref[0] == rsum.
        sc_bad += scalar_sanity_row(0u, kv_rows, has_softcap, m_ref[0], l_ref[0]);
        if (n_rows_g >= 3u) {
            sc_bad += scalar_sanity_row(2u, kv_rows, has_softcap, m_ref[2], l_ref[2]);
        }
    }

    // 2. Poisoned run: out-of-bounds lanes hold stale positive (+12.0h) or zero-pad (+0.0h)
    fill_s_tiles(n_rows_g, kv_rows, Bc, poison_bits);
    run_fa_once(a, n_rows_g, kv_rows, Bc, has_softcap, has_alibi, ddr_p_tst, ddr_d_tst, m_tst, l_tst);

    // Identical NaN/Inf bit patterns in both runs must not pass the equality check.
    int p_d = 0, oob_nz = 0, m_d = 0, l_d = 0, d_d = 0;
    for (uint32_t r = 0; r < n_rows_g; ++r) {
        for (uint32_t c = 0; c < p_cols; ++c) {
            const size_t idx = tile_idx(r, c, Bc);
            if (ddr_p_ref[idx] != ddr_p_tst[idx] || (ddr_p_ref[idx] & 0x7c00u) == 0x7c00u) {
                p_d++;
            }
            if (c >= kv_rows && ddr_p_tst[idx] != 0x0000u) {
                oob_nz++;
            }
        }
        uint32_t ma, mb, la, lb;
        memcpy(&ma, &m_ref[r], 4);
        memcpy(&mb, &m_tst[r], 4);
        memcpy(&la, &l_ref[r], 4);
        memcpy(&lb, &l_tst[r], 4);
        if (ma != mb || !isfinite(m_ref[r])) {
            m_d++;
        }
        if (la != lb || !isfinite(l_ref[r])) {
            l_d++;
        }
        float me = fabsf(m_ref[r] - m_tst[r]);
        float le = fabsf(l_ref[r] - l_tst[r]);
        if (me > st->max_m_err) {
            st->max_m_err = me;
        }
        if (le > st->max_l_err) {
            st->max_l_err = le;
        }
    }
    for (size_t i = 0; i < d_elems; ++i) {
        if (ddr_d_ref[i] != ddr_d_tst[i] || (ddr_d_ref[i] & 0x7c00u) == 0x7c00u) {
            d_d++;
        }
    }

    if (p_d || oob_nz || m_d || l_d || d_d || sc_bad) {
        if (st->failed_kv == 0) {
            st->first_fail_kv = kv_rows;
        }
        st->failed_kv++;
        st->p_diffs       += p_d;
        st->oob_p_nonzero += oob_nz;
        st->m_diffs       += m_d;
        st->l_diffs       += l_d;
        st->d_diffs       += d_d;
        st->scalar_fails  += sc_bad;
    }
}

static __attribute__((noinline)) int run_suite(
        const char *        label,
        const tail_vtcm_t * a,
        uint32_t            n_rows_g,
        bool                has_softcap,
        bool                has_alibi,
        uint16_t            poison_bits) {
    sweep_stats_t st;
    memset(&st, 0, sizeof(st));

    // Exhaustive sweep of all kv_rows in [65, 127] (the exact bug window kv_rows % 128 in [65, 127])
    for (uint32_t kv = 65u; kv <= 127u; ++kv) {
        const bool do_sc = (kv == 65u || kv == 96u || kv == 127u);
        check_one_kv(a, n_rows_g, kv, has_softcap, has_alibi, poison_bits, do_sc, &st);
    }
    // Boundary sizes below, at, and above 128, including second bug window [193, 255]
    static const uint32_t extra_kvs[] = {
        1u, 31u, 32u, 33u, 63u, 64u, 128u, 129u, 191u, 192u, 193u, 224u, 254u, 255u, 256u
    };
    for (size_t i = 0; i < sizeof(extra_kvs) / sizeof(extra_kvs[0]); ++i) {
        const uint32_t kv    = extra_kvs[i];
        const bool     do_sc = (kv == 1u || kv == 64u || kv == 128u || kv == 193u || kv == 255u);
        check_one_kv(a, n_rows_g, kv, has_softcap, has_alibi, poison_bits, do_sc, &st);
    }

    printf("  %-26s | failed_kv=%2d (first=%u) | p=%d oob_p=%d m=%d l=%d d=%d sc=%d | max_m=%.4f max_l=%.4f\n",
           label, st.failed_kv, (unsigned) st.first_fail_kv,
           st.p_diffs, st.oob_p_nonzero, st.m_diffs, st.l_diffs, st.d_diffs, st.scalar_fails,
           (double) st.max_m_err, (double) st.max_l_err);
    return st.failed_kv == 0 ? 0 : 1;
}

int main(void) {
    for (uint32_t i = 0; i < 16u; ++i) {
        __fp16 hf;
        memcpy(&hf, &k_neg_lut[i], 2);
        g_neg_f32[i]     = (float) hf;
        g_softcap_f32[i] = tanhf(g_neg_f32[i]) * 30.0f;
    }

    const uint64_t vtcm_pa = ((uint64_t) __rdcfg(__vtcm_base)) << 16;
    const uint32_t vtcm_va = (uint32_t) vtcm_pa;
    add_translation_extended(1, (void *) (uintptr_t) vtcm_va, vtcm_pa, PAGE_1M, 7, 6, 0, 0, 3);
    uint8_t * V = (uint8_t *) (uintptr_t) vtcm_va;

    tail_vtcm_t a;
    a.s_tiles = (__fp16 *)     (V + 0x000000); // 32 KiB
    a.p_tiles = (__fp16 *)     (V + 0x010000); // 32 KiB
    a.d_tiles = (__fp16 *)     (V + 0x020000); //  4 KiB
    a.m_vec   = (HVX_Vector *) (V + 0x024000);
    a.l_vec   = (HVX_Vector *) (V + 0x025000);
    a.rbufs   = (HVX_Vector *) (V + 0x026000);
    a.slopes  = (__fp16 *)     (V + 0x028000);

    for (uint32_t i = 0; i < 64u; ++i) {
        ddr_slopes[i] = 0x3800u; // 0.5h
    }
    hvx_copy_128(a.slopes, ddr_slopes, sizeof(ddr_slopes));

    int fails = 0;
    // 1. has_softcap && !has_mask (hits fa_softmax_general L4644 directly)
    fails += run_suite("softcap_nomask_stale12",  &a,  8u, true,  false, 0x4a00u);
    fails += run_suite("softcap_nomask_zeropad",  &a, 35u, true,  false, 0x0000u);
    // 2. has_alibi && !has_mask (hits fa_softmax_general L4560 + L4644 directly)
    fails += run_suite("alibi_nomask_stale12",    &a,  8u, false, true,  0x4a00u);
    fails += run_suite("alibi_nomask_zeropad",    &a, 35u, false, true,  0x0000u);
    // 3. fast_nomask (!has_softcap && !has_alibi && !has_mask, sanity check)
    fails += run_suite("fast_nomask_stale12",     &a,  8u, false, false, 0x4a00u);
    fails += run_suite("fast_nomask_zeropad",     &a, 35u, false, false, 0x0000u);

    if (fails == 0) {
        printf("test-fa-hmx-tail-mask-sim (arch=v%d): PASS (all 6 suites x 78 kv_rows = 468 cases 0-ULP zero-leakage!)\n",
               __HVX_ARCH__);
        return 0;
    }
    printf("test-fa-hmx-tail-mask-sim (arch=v%d): FAIL (%d suites failed)\n", __HVX_ARCH__, fails);
    return 1;
}
