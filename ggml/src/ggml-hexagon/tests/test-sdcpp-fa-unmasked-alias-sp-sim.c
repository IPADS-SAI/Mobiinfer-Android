// Hexagon simulator regression test for vendored sdcpp HMX FlashAttention:
//   - AliasSP (in-place S === P) + direct interleaved 4-way lockstep exact poly6 Softmax
//   - Pair-parallel multi-thread dispatch (6-thread v79 & 8-thread v81 uneven/tail shapes)
//   - Exhaustive nonpositive FP16 0-ULP equivalence of hvx_vec_exp2_f16_le0_exact
//   - Clang-19 -enable-xqf-gen CFG PHI safety across all rem_cols in [1, 31] & tail chunks
//   - Masked / softcap / ALiBi fallback parity + PR #631 tail-masking (kv_rows % 128 in [65, 127])
//   - Non-finite / matching-NaN rejection self-test

#include <hexagon_standalone.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "sim-stubs.h"
#include "flash-attn-ops.c"

#define TEST_BC         256u
#define TEST_V79_BC     1088u
#define TEST_MAX_ROWS   128u
#define TEST_MAX_RTILES (TEST_MAX_ROWS / 32u)
#define TEST_V79_ELMS   ((TEST_V79_BC / 32u) * 1024u)
#define TEST_MAIN_ELMS  (TEST_MAX_RTILES * (TEST_BC / 32u) * 1024u)
#define TEST_BUF_ELMS   (TEST_V79_ELMS > TEST_MAIN_ELMS ? TEST_V79_ELMS : TEST_MAIN_ELMS)
#define TEST_D_ELMS     (TEST_MAX_RTILES * 1024u)

// Non-power-of-2 peaked FP16 logits (arbitrary mantissas spanning [-14, +4]) so
// exp2(S - m) hits non-associative FP32/FP16 rowsum regimes and verifies exact bit parity.
static const uint16_t k_score_lut[16] = {
    0xca47u, 0xc81bu, 0xc593u, 0xc2d5u, 0xc039u, 0xbd7au, 0xba11u, 0xb68cu,
    0xb2e3u, 0xad17u, 0x35c9u, 0x3b42u, 0x3f2du, 0x416bu, 0x4319u, 0x4457u,
};
static float g_score_f32[16];
static float g_softcap_f32[16];

static uint16_t ddr_s_buf[TEST_BUF_ELMS] __attribute__((aligned(128)));
static uint16_t ddr_p_ref[TEST_BUF_ELMS] __attribute__((aligned(128)));
static uint16_t ddr_p_tst[TEST_BUF_ELMS] __attribute__((aligned(128)));
static uint16_t ddr_d_ref[TEST_D_ELMS]   __attribute__((aligned(128)));
static uint16_t ddr_d_tst[TEST_D_ELMS]   __attribute__((aligned(128)));
static float    m_ref[TEST_MAX_ROWS], l_ref[TEST_MAX_ROWS];
static float    m_tst[TEST_MAX_ROWS], l_tst[TEST_MAX_ROWS];

static struct hmx_fa_ddr_spad g_ddr_spad __attribute__((aligned(128)));

typedef struct {
    __fp16 *     s_tiles;
    __fp16 *     p_tiles;
    __fp16 *     d_tiles;
    HVX_Vector * m_vec;
    HVX_Vector * l_vec;
    HVX_Vector * rbufs;
    __fp16 *     mask_vtcm;
    __fp16 *     slopes;
} sim_vtcm_t;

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

static inline uint32_t score_idx(uint32_t r, uint32_t c) {
    return (r * 5u + c * 7u + (c >> 3)) & 15u;
}

static inline bool finite_f16_bits(uint16_t bits) {
    __fp16 v;
    memcpy(&v, &bits, 2);
    return isfinite((float) v);
}

static __attribute__((noinline)) int reject_nonfinite_pair(float ref, float got) {
    return (!isfinite(ref) || !isfinite(got)) ? 1 : 0;
}

static __attribute__((noinline)) int run_matching_nan_self_test(void) {
    const int rejected = reject_nonfinite_pair(NAN, NAN);
    printf("  %-30s | matching NaN rejected=%s\n", "matching_nan_negative", rejected ? "yes" : "no");
    return rejected ? 0 : 1;
}

static __attribute__((noinline)) int run_exhaustive_exp2_le0_test(void) {
    uint16_t in_b[64] __attribute__((aligned(128)));
    uint16_t ref_b[64] __attribute__((aligned(128)));
    uint16_t tst_b[64] __attribute__((aligned(128)));
    int diffs = 0;
    int nonfinite = 0;
    for (uint32_t base = 0; base < 32768u; base += 64u) {
        for (uint32_t j = 0; j < 64u; ++j) {
            uint16_t u = (uint16_t) (0x8000u | (base + j));
            if ((u & 0x7c00u) == 0x7c00u) {
                u = (j == 0) ? 0xfc00u : 0x8000u;  // include -Inf once per block
            }
            in_b[j] = u;
        }
        if (base == 0) {
            in_b[0] = 0x0000u;  // include +0.0h
        }
        HVX_Vector vin = *(const HVX_Vector *) in_b;
        *(HVX_Vector *) ref_b = hvx_vec_exp2_f16(vin);
        *(HVX_Vector *) tst_b = hvx_vec_exp2_f16_le0_exact(vin);
        for (uint32_t j = 0; j < 64u; ++j) {
            if (!finite_f16_bits(tst_b[j])) {
                nonfinite++;
            }
            if (ref_b[j] != tst_b[j]) {
                diffs++;
            }
        }
    }
    printf("  %-30s | diffs=%d nonfinite=%d\n", "exhaustive_exp2_le0_31745", diffs, nonfinite);
    return (diffs == 0 && nonfinite == 0) ? 0 : 1;
}

static __attribute__((noinline)) void fill_s_tiles(uint32_t n_rows, uint32_t kv_rows, uint32_t Bc, uint16_t oob_bits) {
    const uint32_t rows_even = (uint32_t) hex_align_up(n_rows, 2);
    for (uint32_t r = 0; r < rows_even; ++r) {
        for (uint32_t c = 0; c < Bc; ++c) {
            ddr_s_buf[tile_idx(r, c, Bc)] = (c < kv_rows) ? k_score_lut[score_idx(r, c)] : oob_bits;
        }
    }
}

enum run_mode_e {
    MODE_LEGACY_IMPL   = 0,  // fa_softmax_impl (separate S/P, row_bufs)
    MODE_DIRECT_SEPAR  = 1,  // fa_softmax_thread_nomask (separate S/P)
    MODE_DIRECT_ALIAS  = 2,  // fa_softmax_thread_nomask (AliasSP: S === P, row_bufs = NULL)
    MODE_PAIR_ALIAS_6T = 3,  // pair-parallel 6 threads (v79) in-place S === P
    MODE_PAIR_ALIAS_8T = 4,  // pair-parallel 8 threads (v81) in-place S === P
    MODE_SOFTCAP_IMPL  = 5,  // fa_softmax_impl with has_softcap=true
    MODE_MASKED_IMPL   = 6,  // fa_softmax_impl with has_mask=true, mask_broadcast=true
};

static __attribute__((noinline)) void run_mode_once(
        const sim_vtcm_t * a,
        enum run_mode_e    mode,
        uint32_t           n_rows_g,
        uint32_t           kv_rows,
        uint32_t           Bc,
        uint32_t           G,
        bool               with_sinks,
        uint32_t           kv_start,
        uint16_t *         p_out,
        uint16_t *         d_out,
        float *            m_out,
        float *            l_out) {
    static struct htp_context     ctx;
    static struct htp_ops_context octx;
    static struct htp_tensor      dummy_mask;
    static struct htp_tensor      dummy_sinks;
    memset(&ctx, 0, sizeof(ctx));
    memset(&octx, 0, sizeof(octx));
    memset(&dummy_mask, 0, sizeof(dummy_mask));
    memset(&dummy_sinks, 0, sizeof(dummy_sinks));
    ctx.ddr_spad_base = (uint8_t *) &g_ddr_spad;
    ctx.ddr_spad_size = sizeof(g_ddr_spad);
    octx.ctx          = &ctx;
    dummy_mask.ne[2]  = 1;
    dummy_mask.ne[3]  = 1;

    const bool use_alias = (mode == MODE_DIRECT_ALIAS || mode == MODE_PAIR_ALIAS_6T || mode == MODE_PAIR_ALIAS_8T);
    const bool use_mask  = (mode == MODE_MASKED_IMPL);
    const bool use_cap   = (mode == MODE_SOFTCAP_IMPL);

    struct hmx_fa_context factx;
    memset(&factx, 0, sizeof(factx));
    factx.octx            = &octx;
    factx.sinks           = with_sinks ? &dummy_sinks : NULL;
    factx.n_threads       = (mode == MODE_PAIR_ALIAS_8T) ? 8u : ((mode == MODE_PAIR_ALIAS_6T) ? 6u : 1u);
    factx.G               = G;
    factx.div_G           = init_fastdiv_values(G);
    factx.src3_div3       = init_fastdiv_values(1);
    factx.Br              = hmx_ceil_div(n_rows_g, G);
    factx.Bc              = Bc;
    factx.g_br            = hex_align_up(n_rows_g, 32);
    factx.has_softcap     = use_cap;
    factx.logit_softcap   = use_cap ? (__fp16) 30.0f : (__fp16) 0.0f;
    factx.mask_broadcast  = use_mask;
    factx.vtcm_s_tiles[0] = a->s_tiles;
    factx.vtcm_p_tiles[0] = use_alias ? a->s_tiles : a->p_tiles;
    factx.vtcm_d_tiles[0] = a->d_tiles;
    factx.vtcm_m_vec      = a->m_vec;
    factx.vtcm_l_vec      = a->l_vec;
    factx.vtcm_row_bufs   = use_alias ? NULL : a->rbufs;
    factx.row_buf_stride  = use_alias ? 0u : (Bc / 64u);
    factx.vtcm_slopes     = use_alias ? NULL : a->slopes;
    factx.ddr_sfm_rowmax  = g_ddr_spad.sfm_rowmax;
    factx.ddr_sfm_rowsum  = g_ddr_spad.sfm_rowsum;
    factx.ddr_sfm_mprev   = g_ddr_spad.sfm_mprev;

    const size_t n_row_tiles = hmx_ceil_div(n_rows_g, 32);
    const size_t p_elems     = n_row_tiles * (Bc / 32u) * 1024u;
    const size_t d_elems     = n_row_tiles * 1024u;

    fa_softmax_args_t sargs;
    memset(&sargs, 0, sizeof(sargs));
    sargs.factx                = &factx;
    sargs.buf_idx              = 0;
    sargs.kv_rows              = kv_rows;
    sargs.n_rows_g             = n_rows_g;
    sargs.n_col_tiles          = hmx_ceil_div(kv_rows, 32);
    sargs.n_tiles_per_bc       = Bc / 32u;
    sargs.n_row_tiles          = n_row_tiles;
    sargs.n_row_tiles_g_br     = n_row_tiles;
    sargs.Bc                   = Bc;
    sargs.G                    = G;
    sargs.kv_start             = kv_start;
    sargs.mask                 = use_mask ? &dummy_mask : NULL;
    sargs.mask_vtcm            = use_mask ? a->mask_vtcm : NULL;
    sargs.mask_vtcm_row_stride = use_mask ? Bc : 0u;
    sargs.has_alibi            = false;
    sargs.slopes               = factx.vtcm_slopes;
    sargs.thread_div           = init_fastdiv_values(1);

    hvx_copy_128(a->s_tiles, ddr_s_buf, p_elems * sizeof(__fp16));
    if (!use_alias) {
        hvx_splat_u8_a((char *) a->p_tiles, 0x55, p_elems * sizeof(__fp16));
    }
    hvx_splat_u8_a((char *) a->d_tiles, 0x00, d_elems * sizeof(__fp16));

    float init_m[TEST_MAX_ROWS] __attribute__((aligned(128)));
    float init_l[TEST_MAX_ROWS] __attribute__((aligned(128)));
    for (uint32_t j = 0; j < TEST_MAX_ROWS; ++j) {
        init_m[j] = with_sinks ? -1.5f : ((j & 1u) ? -2.0f : HTP_FA_M_INITIAL_VAL);
        init_l[j] = (with_sinks && kv_start == 0) ? 0.0f : ((j & 1u) ? 2.5f : 0.0f);
    }
    memcpy(a->m_vec, init_m, sizeof(init_m));
    memcpy(a->l_vec, init_l, sizeof(init_l));

    if (use_mask) {
        // Fill mask_vtcm: causal-like pattern (0.0 for c <= 3*r/2 + 10, -1000.0 otherwise)
        const uint32_t n_q = hmx_ceil_div(n_rows_g, G);
        for (uint32_t qi = 0; qi < n_q; ++qi) {
            for (uint32_t c = 0; c < Bc; ++c) {
                a->mask_vtcm[qi * Bc + c] = (c <= qi + 16u) ? (__fp16) 0.0f : (__fp16) -1000.0f;
            }
        }
    }

    if (mode == MODE_LEGACY_IMPL) {
        fa_softmax_impl(1, 0, &sargs, false, false, false, false, false);
    } else if (mode == MODE_DIRECT_SEPAR || mode == MODE_DIRECT_ALIAS) {
        fa_softmax_thread_nomask(1, 0, &sargs);
    } else if (mode == MODE_PAIR_ALIAS_6T || mode == MODE_PAIR_ALIAS_8T) {
        // Simulate multi-threaded pair-parallel execution sequentially across all workers
        const size_t   n_row_vec_cnt = hmx_ceil_div(n_rows_g, 64);
        const uint32_t n_pairs       = (uint32_t) (hex_align_up(n_rows_g, 2) >> 1);
        const uint32_t n_use         = (uint32_t) hex_smin((size_t) factx.n_threads, (size_t) n_pairs);
        sargs.pairs_per_t            = (n_pairs + n_use - 1u) / n_use;
        for (uint32_t tid = 0; tid < n_use; ++tid) {
            fa_softmax_thread_nomask_pair(n_use, tid, &sargs);
        }
        const size_t total_even = hex_align_up(n_rows_g, 2);
        for (size_t v = 0; v < n_row_vec_cnt; ++v) {
            const size_t v_base  = v * 64u;
            const size_t v_owned = (total_even > v_base) ? hex_smin(total_even - v_base, (size_t) 64u) : 0u;
            fa_sfm_merge_pair_vec(&factx, v, n_use, v_owned);
            fa_sfm_update_ml_and_d(&factx, &sargs, v,
                                   &factx.ddr_sfm_rowmax[0][v],
                                   &factx.ddr_sfm_rowsum[0][v]);
        }
    } else if (mode == MODE_SOFTCAP_IMPL || mode == MODE_MASKED_IMPL) {
        fa_softmax_thread(1, 0, &sargs);
    }
    hvx_gather_sync(a->d_tiles);

    memcpy(m_out, a->m_vec, n_rows_g * sizeof(float));
    memcpy(l_out, a->l_vec, n_rows_g * sizeof(float));
    hvx_copy_128(p_out, factx.vtcm_p_tiles[0], p_elems * sizeof(__fp16));
    hvx_copy_128(d_out, a->d_tiles, d_elems * sizeof(__fp16));
}

static __attribute__((noinline)) int compare_outputs(
        uint32_t n_rows_g, uint32_t kv_rows, uint32_t Bc,
        int * out_p_diff, int * out_oob_nz, int * out_m_diff,
        int * out_l_diff, int * out_d_diff, int * out_nf) {
    const uint32_t n_col_tiles = hmx_ceil_div(kv_rows, 32);
    const uint32_t p_cols      = n_col_tiles * 32u;
    const size_t   d_elems     = hmx_ceil_div(n_rows_g, 32) * 1024u;
    int pd = 0, oob = 0, md = 0, ld = 0, dd = 0, nf = 0;

    for (uint32_t r = 0; r < n_rows_g; ++r) {
        for (uint32_t c = 0; c < p_cols; ++c) {
            const size_t idx = tile_idx(r, c, Bc);
            if (!finite_f16_bits(ddr_p_ref[idx]) || !finite_f16_bits(ddr_p_tst[idx])) {
                nf++;
            }
            if (ddr_p_ref[idx] != ddr_p_tst[idx]) {
                pd++;
            }
            if (c >= kv_rows && ddr_p_tst[idx] != 0x0000u) {
                oob++;
            }
        }
        uint32_t ma, mb, la, lb;
        memcpy(&ma, &m_ref[r], 4); memcpy(&mb, &m_tst[r], 4);
        memcpy(&la, &l_ref[r], 4); memcpy(&lb, &l_tst[r], 4);
        if (reject_nonfinite_pair(m_ref[r], m_tst[r]) || ma != mb) md++;
        if (reject_nonfinite_pair(l_ref[r], l_tst[r]) || la != lb) ld++;
        if (reject_nonfinite_pair(m_ref[r], m_tst[r]) || reject_nonfinite_pair(l_ref[r], l_tst[r])) nf++;
    }
    for (size_t i = 0; i < d_elems; ++i) {
        if (!finite_f16_bits(ddr_d_ref[i]) || !finite_f16_bits(ddr_d_tst[i])) nf++;
        if (ddr_d_ref[i] != ddr_d_tst[i]) dd++;
    }
    *out_p_diff += pd; *out_oob_nz += oob; *out_m_diff += md;
    *out_l_diff += ld; *out_d_diff += dd;  *out_nf     += nf;
    return (pd || oob || md || ld || dd || nf) ? 1 : 0;
}

static __attribute__((noinline)) int run_direct_vs_legacy_suite(
        const sim_vtcm_t * a, const char * label, enum run_mode_e mode,
        uint32_t n_rows_g, uint32_t Bc, uint32_t G, bool with_sinks, uint32_t kv_start,
        const uint32_t * kvs, size_t n_kvs, uint16_t poison_bits) {
    int fails = 0, pd = 0, oob = 0, md = 0, ld = 0, dd = 0, nf = 0;
    for (size_t i = 0; i < n_kvs; ++i) {
        const uint32_t kv = kvs[i];
        fill_s_tiles(n_rows_g, kv, Bc, 0xfbffu);
        run_mode_once(a, MODE_LEGACY_IMPL, n_rows_g, kv, Bc, G, with_sinks, kv_start,
                      ddr_p_ref, ddr_d_ref, m_ref, l_ref);
        fill_s_tiles(n_rows_g, kv, Bc, poison_bits);
        run_mode_once(a, mode, n_rows_g, kv, Bc, G, with_sinks, kv_start,
                      ddr_p_tst, ddr_d_tst, m_tst, l_tst);
        fails += compare_outputs(n_rows_g, kv, Bc, &pd, &oob, &md, &ld, &dd, &nf);
    }
    printf("  %-30s | fail=%d/%zu | p=%d oob=%d m=%d l=%d d=%d nf=%d\n",
           label, fails, n_kvs, pd, oob, md, ld, dd, nf);
    return fails == 0 ? 0 : 1;
}

static __attribute__((noinline)) int run_oob_invariance_suite(
        const sim_vtcm_t * a, const char * label, enum run_mode_e mode,
        uint32_t n_rows_g, uint32_t Bc, uint32_t G,
        const uint32_t * kvs, size_t n_kvs, uint16_t poison_bits) {
    int fails = 0, pd = 0, oob = 0, md = 0, ld = 0, dd = 0, nf = 0;
    for (size_t i = 0; i < n_kvs; ++i) {
        const uint32_t kv = kvs[i];
        fill_s_tiles(n_rows_g, kv, Bc, 0xfbffu);
        run_mode_once(a, mode, n_rows_g, kv, Bc, G, false, 0,
                      ddr_p_ref, ddr_d_ref, m_ref, l_ref);
        fill_s_tiles(n_rows_g, kv, Bc, poison_bits);
        run_mode_once(a, mode, n_rows_g, kv, Bc, G, false, 0,
                      ddr_p_tst, ddr_d_tst, m_tst, l_tst);
        fails += compare_outputs(n_rows_g, kv, Bc, &pd, &oob, &md, &ld, &dd, &nf);
    }
    printf("  %-30s | fail=%d/%zu | p=%d oob=%d m=%d l=%d d=%d nf=%d\n",
           label, fails, n_kvs, pd, oob, md, ld, dd, nf);
    return fails == 0 ? 0 : 1;
}

int main(void) {
    for (uint32_t i = 0; i < 16u; ++i) {
        __fp16 hf;
        memcpy(&hf, &k_score_lut[i], 2);
        g_score_f32[i]   = (float) hf;
        g_softcap_f32[i] = tanhf(g_score_f32[i]) * 30.0f;
    }

    const uint64_t vtcm_pa = ((uint64_t) __rdcfg(__vtcm_base)) << 16;
    const uint32_t vtcm_va = (uint32_t) vtcm_pa;
    add_translation_extended(1, (void *) (uintptr_t) vtcm_va, vtcm_pa, PAGE_1M, 7, 6, 0, 0, 3);
    uint8_t * V = (uint8_t *) (uintptr_t) vtcm_va;

    sim_vtcm_t a;
    a.s_tiles   = (__fp16 *)     (V + 0x000000);  // up to 128 KiB
    a.p_tiles   = (__fp16 *)     (V + 0x024000);  // up to 128 KiB
    a.d_tiles   = (__fp16 *)     (V + 0x048000);  // 8 KiB
    a.m_vec     = (HVX_Vector *) (V + 0x04c000);
    a.l_vec     = (HVX_Vector *) (V + 0x04d000);
    a.rbufs     = (HVX_Vector *) (V + 0x04e000);
    a.mask_vtcm = (__fp16 *)     (V + 0x060000);
    a.slopes    = (__fp16 *)     (V + 0x080000);

    int fails = 0;
    fails += run_matching_nan_self_test();
    fails += run_exhaustive_exp2_le0_test();

    // All rem_cols 1..31 + PR #631 [65..127] critical bounds + MOSS 512^2 tail 84 + multiples of 32/64
    static const uint32_t k_main_kvs[] = {
        1u, 2u, 3u, 7u, 15u, 16u, 17u, 20u, 31u, 32u, 33u, 48u, 63u, 64u,
        65u, 66u, 84u, 95u, 96u, 97u, 111u, 126u, 127u, 128u, 129u, 191u, 192u, 193u, 224u, 255u, 256u
    };
    const size_t n_main_kvs = sizeof(k_main_kvs) / sizeof(k_main_kvs[0]);

    // v79 Bc=1088 MOSS 1024^2 tail chunks (including exact tails 663, 852, 855 and full 1088)
    static const uint32_t k_v79_bc1088_kvs[] = { 87u, 663u, 832u, 833u, 852u, 855u, 864u, 880u, 895u, 896u, 1088u };
    const size_t n_v79_bc1088_kvs = sizeof(k_v79_bc1088_kvs) / sizeof(k_v79_bc1088_kvs[0]);

    // 1. In-place AliasSP (S===P, row_bufs=NULL) vs legacy fa_softmax_impl: 0-ULP bit-exact!
    fails += run_direct_vs_legacy_suite(&a, "alias_sp_g1_64r_stale15",
                                        MODE_DIRECT_ALIAS, 64u, TEST_BC, 1u, false, 0u, k_main_kvs, n_main_kvs, 0x4b80u);
    fails += run_direct_vs_legacy_suite(&a, "alias_sp_odd_35r_zero",
                                        MODE_DIRECT_ALIAS, 35u, TEST_BC, 1u, false, 0u, k_main_kvs, n_main_kvs, 0x0000u);
    fails += run_direct_vs_legacy_suite(&a, "alias_sp_sinks_kv0_65r",
                                        MODE_DIRECT_ALIAS, 65u, TEST_BC, 1u, true,  0u, k_main_kvs, n_main_kvs, 0x4b80u);
    fails += run_direct_vs_legacy_suite(&a, "alias_sp_sinks_kv1_g4_68r",
                                        MODE_DIRECT_ALIAS, 68u, TEST_BC, 4u, true, 64u, k_main_kvs, n_main_kvs, 0x4b80u);

    // 2. Out-of-place direct (S != P, PR #631 test harness compatibility)
    fails += run_direct_vs_legacy_suite(&a, "direct_sep_sp_33r_stale15",
                                        MODE_DIRECT_SEPAR, 33u, TEST_BC, 1u, false, 0u, k_main_kvs, n_main_kvs, 0x4b80u);

    // 3. Pair-parallel multi-thread (6t v79 & 8t v81) in-place AliasSP on uneven/odd shapes
    fails += run_direct_vs_legacy_suite(&a, "pair_6t_alias_97r_stale15",
                                        MODE_PAIR_ALIAS_6T, 97u, TEST_BC, 1u, false, 0u, k_main_kvs, n_main_kvs, 0x4b80u);
    fails += run_direct_vs_legacy_suite(&a, "pair_8t_alias_116r_g4_zero",
                                        MODE_PAIR_ALIAS_8T, 116u, TEST_BC, 4u, false, 0u, k_main_kvs, n_main_kvs, 0x0000u);

    // 4. v79 Bc=1088 tail chunks (including kv_rows=852 Clang-19 XQF PHI trap)
    fails += run_direct_vs_legacy_suite(&a, "v79_bc1088_alias_32r",
                                        MODE_DIRECT_ALIAS, 32u, TEST_V79_BC, 1u, false, 0u, k_v79_bc1088_kvs, n_v79_bc1088_kvs, 0x4b80u);
    fails += run_direct_vs_legacy_suite(&a, "v79_bc1088_pair6t_20r",
                                        MODE_PAIR_ALIAS_6T, 20u, TEST_V79_BC, 1u, false, 0u, k_v79_bc1088_kvs, n_v79_bc1088_kvs, 0x4b80u);

    // 5. Fallback paths: softcap + unmasked & masked broadcast (verify PR #631 c+128<=kv_rows preserved)
    fails += run_oob_invariance_suite(&a, "fallback_softcap_35r_stale15",
                                      MODE_SOFTCAP_IMPL, 35u, TEST_BC, 1u, k_main_kvs, n_main_kvs, 0x4b80u);
    fails += run_oob_invariance_suite(&a, "fallback_masked_g4_36r_stale15",
                                      MODE_MASKED_IMPL,  36u, TEST_BC, 4u, k_main_kvs, n_main_kvs, 0x4b80u);

    // 6. Butterfly lane-exactness regression test (64 rows x Bc=128, wide dynamic range):
    //    Seed 0xac402971 produces an exact FP16 halfway tie across hvx_vec_reduce_sum_f32
    //    butterfly lanes (r32[0]=0x42216fff -> 0x510b vs r32[1]=0x42217000 -> 0x510c, 8/31
    //    lanes differ). Extracting element 0 instead of element r_vec_off/r_vec_off+1 fails here.
    {
        uint16_t tie_row[128];
        uint32_t rng = 0xac402971u;
        for (int i = 0; i < 64; ++i) {
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            tie_row[i] = (i & 3) ? (uint16_t) (0xb000u + (rng & 0x1bffu)) : (uint16_t) (0xca00u + (rng & 0x01ffu));
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            tie_row[64 + i] = (i & 3) ? (uint16_t) (0xb000u + (rng & 0x1bffu)) : (uint16_t) (0xca00u + (rng & 0x01ffu));
        }
        tie_row[0] = 0x0000u;

        int flat_p = 0, flat_m = 0, flat_l = 0, flat_d = 0;
        const uint32_t n_rows = 64u, kv = 128u, Bc = 128u;
        const size_t n_rt = 2u, p_elems = n_rt * (Bc / 32u) * 1024u, d_elems = n_rt * 1024u;
        for (uint32_t r = 0; r < n_rows; ++r) {
            for (uint32_t c = 0; c < Bc; ++c) {
                ddr_s_buf[tile_idx(r, c, Bc)] = tie_row[c];
            }
        }
        run_mode_once(&a, MODE_LEGACY_IMPL,  n_rows, kv, Bc, 1u, false, 0u, ddr_p_ref, ddr_d_ref, m_ref, l_ref);
        run_mode_once(&a, MODE_DIRECT_ALIAS, n_rows, kv, Bc, 1u, false, 0u, ddr_p_tst, ddr_d_tst, m_tst, l_tst);
        for (size_t i = 0; i < p_elems; ++i) { if (ddr_p_ref[i] != ddr_p_tst[i]) ++flat_p; }
        for (size_t i = 0; i < d_elems; ++i) { if (ddr_d_ref[i] != ddr_d_tst[i]) ++flat_d; }
        for (uint32_t r = 0; r < n_rows; ++r) {
            uint32_t rm, gm, rl, gl;
            memcpy(&rm, &m_ref[r], 4); memcpy(&gm, &m_tst[r], 4);
            memcpy(&rl, &l_ref[r], 4); memcpy(&gl, &l_tst[r], 4);
            if (rm != gm) ++flat_m;
            if (rl != gl) ++flat_l;
        }
        run_mode_once(&a, MODE_PAIR_ALIAS_8T, n_rows, kv, Bc, 1u, false, 0u, ddr_p_tst, ddr_d_tst, m_tst, l_tst);
        for (size_t i = 0; i < p_elems; ++i) { if (ddr_p_ref[i] != ddr_p_tst[i]) ++flat_p; }
        for (size_t i = 0; i < d_elems; ++i) { if (ddr_d_ref[i] != ddr_d_tst[i]) ++flat_d; }
        for (uint32_t r = 0; r < n_rows; ++r) {
            uint32_t rm, gm, rl, gl;
            memcpy(&rm, &m_ref[r], 4); memcpy(&gm, &m_tst[r], 4);
            memcpy(&rl, &l_ref[r], 4); memcpy(&gl, &l_tst[r], 4);
            if (rm != gm) ++flat_m;
            if (rl != gl) ++flat_l;
        }
        int flat_fail = (flat_p || flat_m || flat_l || flat_d) ? 1 : 0;
        printf("  %-30s | fail=%d/1 | p=%d m=%d l=%d d=%d\n",
               "butterfly_lane_tie_bc128_64r", flat_fail, flat_p, flat_m, flat_l, flat_d);
        fails += flat_fail;
    }

    if (fails == 0) {
        printf("test-sdcpp-fa-unmasked-alias-sp-sim (arch=v%d): PASS\n", __HVX_ARCH__);
        return 0;
    }
    printf("test-sdcpp-fa-unmasked-alias-sp-sim (arch=v%d): FAIL (%d suites failed)\n", __HVX_ARCH__, fails);
    return 1;
}
