// Multi-arch Hexagon simulator (v73/v79/v81/v85) parity & cycle benchmark for:
//   Stage A: Non-pow2 GGML_OP_ARGSORT HVX bitonic sort (argsort_padded_hvx vs scalar quicksort)
//            covering ne00 in {1..1023}, including Qwen4 QSA ne00 = 514 (M=1, M=6),
//            with random, ties, -1e30f, -INF, +INF, -0.0f/+0.0f, and NaN stress cases.
//   Stage B: Fused HTP_OP_TOP_K_MASK with HTP_TOP_K_MASK_BLOCK_PICK (replaces 5-op
//            run_block_topk + TOP_K_MASK), verified bit-exact against the unfused 6-op
//            reference across M=1 (PICKS), M=6/8 (ROWS, tiled & untiled), F16/F32,
//            all t_rem in {0..r-1}, r in {2, 4, 8}, non-identity paged blk_cells, and ties.
//
// Run via: ggml/src/ggml-hexagon/tests/run-qsa-argsort-topk-sim-test.sh

#if defined(TEST_STAGE_A)

#include <stdint.h>
#define TOPK_TEST_TRACK_K16_STOP
static uint32_t g_topk_k16_stop_chunks = 0u;

#include "sim-stubs.h"
#include "argsort-ops.c"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <hexagon_sim_timer.h>

static uint32_t g_rng_a = 0x9e3779b9u;
static uint32_t rng_a(void) {
    uint32_t x = g_rng_a;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng_a = x;
    return x;
}

static float rand_f32_a(float lo, float hi) {
    return lo + (hi - lo) * ((float) (rng_a() & 0x00ffffffu) / (float) 0x01000000u);
}

static uint32_t f32_bits_a(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    return u;
}

static float make_f32_a(uint32_t u) {
    float x;
    memcpy(&x, &u, sizeof(x));
    return x;
}

typedef void (*fn_padded_t)(float *, int32_t *, uint32_t, uint32_t, bool);
typedef void (*fn_qsort_t)(float *, int32_t *, int, int);

static volatile fn_padded_t g_fn_padded     = argsort_padded_hvx;
static volatile fn_qsort_t  g_fn_qsort_desc = quicksort_values_indices_desc;
static volatile fn_qsort_t  g_fn_qsort_asc  = quicksort_values_indices_asc;

static uint32_t next_pow2_ge32(uint32_t n) {
    uint32_t nv = (n + 31u) / 32u;
    uint32_t p  = 1u;
    while (p < nv) p <<= 1;
    return p * 32u;
}

static int verify_argsort_result(
        const char * tag, const float * orig, const int32_t * idxs, uint32_t ne00, bool asc, bool allow_nan) {
    uint8_t seen[1024];
    memset(seen, 0, ne00);
    int seen_nan_phase = 0;
    float prev_val = 0.0f;
    bool has_prev = false;

    for (uint32_t i = 0; i < ne00; ++i) {
        const int32_t idx = idxs[i];
        if (idx < 0 || (uint32_t) idx >= ne00) {
            printf("FAIL %s: OOB idx=%d at pos=%u (ne00=%u, asc=%d)\n",
                   tag, (int) idx, (unsigned) i, (unsigned) ne00, (int) asc);
            return 1;
        }
        if (seen[idx]) {
            printf("FAIL %s: duplicate idx=%d at pos=%u (ne00=%u, asc=%d)\n",
                   tag, (int) idx, (unsigned) i, (unsigned) ne00, (int) asc);
            return 1;
        }
        seen[idx] = 1;
        const float v = orig[idx];
        if (isnan(v)) {
            if (!allow_nan) {
                printf("FAIL %s: unexpected NaN at pos=%u\n", tag, (unsigned) i);
                return 1;
            }
            seen_nan_phase = 1;
            continue;
        }
        if (seen_nan_phase) {
            printf("FAIL %s: non-NaN %g appeared after NaN at pos=%u (asc=%d)\n",
                   tag, (double) v, (unsigned) i, (int) asc);
            return 1;
        }
        if (has_prev) {
            const bool ok = asc ? (prev_val <= v) : (prev_val >= v);
            if (!ok) {
                printf("FAIL %s: unsorted at pos=%u (%g vs %g, asc=%d)\n",
                       tag, (unsigned) i, (double) prev_val, (double) v, (int) asc);
                return 1;
            }
        }
        prev_val = v;
        has_prev = true;
    }
    return 0;
}

static void fill_pattern(float * buf, uint32_t ne00, int pat) {
    for (uint32_t i = 0; i < ne00; ++i) {
        switch (pat) {
            case 0: // Qwen4 QSA realistic: b_tail (+1e9f) + random positive scores
                buf[i] = (i == ne00 / 2) ? (1e9f + 12.5f) : rand_f32_a(0.0f, 120.0f);
                break;
            case 1: // Heavy ties + -1e30f + -0.0f / +0.0f
                if ((i % 7) == 0)      buf[i] = -1e30f;
                else if ((i % 5) == 0) buf[i] = 3.5f;
                else if ((i % 3) == 0) buf[i] = (i & 1) ? -0.0f : +0.0f;
                else                   buf[i] = rand_f32_a(-50.0f, 50.0f);
                break;
            case 2: // Mixed -INFINITY, +INFINITY, finite, and -1e30f
                if ((i % 4) == 0)      buf[i] = -INFINITY;
                else if ((i % 9) == 0) buf[i] = +INFINITY;
                else if ((i % 5) == 0) buf[i] = -1e30f;
                else                   buf[i] = rand_f32_a(-100.0f, 100.0f);
                break;
            case 3: // ALL -INFINITY (ultimate DESC sentinel stress test)
                buf[i] = -INFINITY;
                break;
            case 4: // ALL +INFINITY (ultimate ASC sentinel stress test)
                buf[i] = +INFINITY;
                break;
            case 5: // Contains quiet NaNs, -NaN, -INF, +INF, subnormals
                if ((i % 11) == 0)     buf[i] = make_f32_a(0x7fc00001u);
                else if ((i % 13) == 0) buf[i] = make_f32_a(0xffc00007u);
                else if ((i % 5) == 0) buf[i] = -INFINITY;
                else if ((i % 7) == 0) buf[i] = +INFINITY;
                else if ((i % 3) == 0) buf[i] = make_f32_a(0x00000001u);
                else                   buf[i] = rand_f32_a(-10.0f, 10.0f);
                break;
            default:
                buf[i] = (float) i;
                break;
        }
    }
}

static int verify_topk_a(
        const char * tag, const float * orig, const int32_t * idxs, uint32_t n, uint32_t k, bool allow_nan) {
    static uint8_t seen[16384];
    memset(seen, 0, n);
    float min_sel = INFINITY;
    for (uint32_t i = 0; i < k; ++i) {
        const int32_t id = idxs[i];
        if (id < 0 || (uint32_t) id >= n || seen[id]) {
            printf("FAIL %s: bad/dup idx[%u]=%d (n=%u k=%u)\n",
                   tag, (unsigned) i, (int) id, (unsigned) n, (unsigned) k);
            return 1;
        }
        seen[id] = 1;
        if (!allow_nan && orig[id] < min_sel) {
            min_sel = orig[id];
        }
    }
    if (allow_nan) {
        return 0;
    }
    float max_unsel = -INFINITY;
    for (uint32_t i = 0; i < n; ++i) {
        if (!seen[i] && orig[i] > max_unsel) {
            max_unsel = orig[i];
        }
    }
    if (min_sel < max_unsel) {
        printf("FAIL %s: min_sel=%g < max_unsel=%g (n=%u k=%u)\n",
               tag, (double) min_sel, (double) max_unsel, (unsigned) n, (unsigned) k);
        return 1;
    }
    int32_t max_eq_sel = -1;
    for (uint32_t i = 0; i < k; ++i) {
        if (orig[idxs[i]] == min_sel && idxs[i] > max_eq_sel) {
            max_eq_sel = idxs[i];
        }
    }
    for (uint32_t i = 0; i < n; ++i) {
        if (!seen[i] && orig[i] == min_sel && (int32_t) i < max_eq_sel) {
            printf("FAIL %s: tie-break unsel=%u < max_eq_sel=%d (n=%u k=%u)\n",
                   tag, (unsigned) i, (int) max_eq_sel, (unsigned) n, (unsigned) k);
            return 1;
        }
    }
    return 0;
}

static int test_stage_a_topk_parity(uint8_t * vtcm_base) {
    float *   vals = (float *) vtcm_base;
    int32_t * idxs = (int32_t *) (vtcm_base + 16384u * sizeof(float));
    static float orig[16384];

    // k=0 and k==n edge checks
    for (uint32_t i = 0; i < 64u; ++i) vals[i] = (float) i;
    memset(idxs, 0x55, 64u * sizeof(int32_t));
    top_k_hvx_threshold_desc(vals, idxs, 64u, 0u);
    if (idxs[0] != 0x55555555) {
        printf("FAIL top_k k=0 modified output\n");
        return 1;
    }
    top_k_hvx_threshold_desc(vals, idxs, 64u, 64u);
    for (uint32_t i = 0; i < 64u; ++i) {
        if (idxs[i] != (int32_t) i) {
            printf("FAIL top_k k=n mismatch at %u: %d\n", (unsigned) i, (int) idxs[i]);
            return 1;
        }
    }

    // Odd n_vecs (515 -> 17 vecs) and even n_vecs with odd tail (16355 -> 512 vecs, rem=3)
    const uint32_t ns[] = { 256u, 515u, 1024u, 8448u, 15872u, 16355u, 16384u };
    for (size_t ni = 0; ni < sizeof(ns) / sizeof(ns[0]); ++ni) {
        const uint32_t n = ns[ni];
        const uint32_t k = (n > 514u) ? 514u : (n / 3u);
        for (int pat = 0; pat < 7; ++pat) {
            for (uint32_t i = 0; i < n; ++i) {
                if (pat == 0)      orig[i] = rand_f32_a(-6.0f, 6.0f);
                else if (pat == 1) orig[i] = 1.0f + (float) (rng_a() & 0xFFFFu) * 1e-5f;
                else if (pat == 2) orig[i] = ((i % 37u) == 0u) ? rand_f32_a(8.0f, 14.0f) : rand_f32_a(-5.5f, -4.5f);
                else if (pat == 3) orig[i] = -1.0f - (float) (rng_a() & 0xFFFFFu) * (1.0f / 1048576.0f);
                else if (pat == 4) orig[i] = (float) ((i * 7u) % 13u) - 6.0f;
                else if (pat == 5) orig[i] = 42.0f;
                else               orig[i] = rand_f32_a(-10.0f, 10.0f);
            }
            if (pat == 6) {
                orig[17] = -0.0f; orig[19] = +0.0f;
                orig[23] = make_f32_a(0x7fc00001u);
                orig[29] = +INFINITY; orig[31] = -INFINITY;
            }
            memcpy(vals, orig, n * sizeof(float));
            memset(idxs, 0x33, n * sizeof(int32_t));
            top_k_hvx_threshold_desc(vals, idxs, n, k);
            if (pat == 6) {
                if (verify_topk_a("top_k_nan", orig, idxs, n, k, true)) return 1;
                int found_inf = 0;
                for (uint32_t j = 0; j < k; ++j) if (idxs[j] == 29) found_inf = 1;
                if (!found_inf) { printf("FAIL top_k_nan missing +Inf (n=%u)\n", (unsigned) n); return 1; }
            } else {
                if (verify_topk_a("top_k_edge", orig, idxs, n, k, false)) {
                    printf("  (failed at n=%u pat=%d)\n", (unsigned) n, pat);
                    return 1;
                }
            }
        }
    }

    // Unaligned indices (+4B -> forces keys16_scratch == NULL + hvx_vec_store_u)
    {
        const uint32_t n = 1024u, k = 514u;
        for (uint32_t i = 0; i < n; ++i) orig[i] = rand_f32_a(-10.0f, 10.0f);
        memcpy(vals, orig, n * sizeof(float));
        top_k_hvx_threshold_desc(vals, idxs + 1, n, k);
        if (verify_topk_a("top_k_unaligned_dst", orig, idxs + 1, n, k, false)) return 1;
    }

    // TOP_K_BRACKET_MAX == 32 exact boundaries (span==32 and span==33) + NULL k16vecs path
    for (uint32_t span = 32u; span <= 33u; ++span) {
        const uint32_t n = 1024u, k = 514u;
        uint32_t * keys = (uint32_t *) vtcm_base;
        const uint32_t above_cnt = 500u;
        uint32_t min_k = 0u, max_k = 0u;
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t ku;
            if (i < above_cnt)             ku = 0xC0200000u + i;
            else if (i < above_cnt + span) ku = 0xC0100000u + (i - above_cnt) * 0x00000400u;
            else                           ku = 0xC0000000u + i;
            keys[i] = ku;
            if (i == 0u || ku < min_k) min_k = ku;
            if (i == 0u || ku > max_k) max_k = ku;
        }
        static uint32_t ref_keys[1024];
        memcpy(ref_keys, keys, n * sizeof(uint32_t));
        g_topk_k16_stop_chunks = 0u;
        top_k_hvx_threshold_keys_desc(keys, idxs, NULL, n, k, min_k, max_k);
        if (g_topk_k16_stop_chunks != 0u) {
            printf("FAIL top_k_span=%u hit k16_stop with NULL k16vecs\n", (unsigned) span);
            return 1;
        }
        static uint8_t seen[1024];
        memset(seen, 0, n);
        uint32_t min_sel = 0xffffffffu, max_unsel = 0u;
        for (uint32_t j = 0; j < k; ++j) {
            int32_t id = idxs[j];
            if (id < 0 || (uint32_t) id >= n || seen[id]) {
                printf("FAIL top_k_span=%u dup/oob\n", (unsigned) span);
                return 1;
            }
            seen[id] = 1;
            if (ref_keys[id] < min_sel) min_sel = ref_keys[id];
        }
        for (uint32_t i = 0; i < n; ++i) if (!seen[i] && ref_keys[i] > max_unsel) max_unsel = ref_keys[i];
        if (min_sel < max_unsel) {
            printf("FAIL top_k_span=%u min_sel=%#x < max_unsel=%#x\n",
                   (unsigned) span, (unsigned) min_sel, (unsigned) max_unsel);
            return 1;
        }
    }

    // Aliased k16vecs == indices regression checks for k > 1024 (multi-chunk write-cursor overtake):
    // plus path assertion that use_k16_stop fires on safe chunks (chunk 0) without corrupting later chunks.
    {
        static const struct { uint32_t n, k, live; } cases[] = {
            {  3072u,  2051u,  2560u },
            {  4096u,  3000u,  4096u },
            { 16384u, 12000u, 16384u },
        };
        uint32_t k16_hits_total = 0u;
        for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
            const uint32_t n = cases[ci].n, k = cases[ci].k, live = cases[ci].live;
            for (uint32_t i = 0; i < n; ++i) {
                orig[i] = (i < live) ? rand_f32_a(-6.0f, 6.0f) : -INFINITY;
            }
            memcpy(vals, orig, n * sizeof(float));
            memset(idxs, 0xA5, n * sizeof(int32_t));
            g_topk_k16_stop_chunks = 0u;
            top_k_hvx_threshold_desc(vals, idxs, n, k);
            k16_hits_total += g_topk_k16_stop_chunks;
            if (verify_topk_a("top_k_aliased_gt1024", orig, idxs, n, k, false)) {
                printf("  (failed at n=%u k=%u live=%u k16_chunks=%u)\n",
                       (unsigned) n, (unsigned) k, (unsigned) live, (unsigned) g_topk_k16_stop_chunks);
                return 1;
            }
        }
        // Explicit path check: bracket sits strictly on upper-16-bit boundary ((thr&0xffff)==0, (hi&0xffff)==0xffff)
        // with n=4096, k=514 (safe chunk_use_k16) so g_topk_k16_stop_chunks MUST be > 0.
        {
            const uint32_t n = 4096u, k = 514u;
            for (uint32_t i = 0; i < n; ++i) {
                // Positive IEEE-754 floats map to 0xC020/0xC010/0xC000 sortable keys (MSB flipped),
                // placing 500 elements above and 24 inside [0xC0100000, 0xC010FFFF] (stop_bit=16).
                if (i < 500u)      orig[i] = make_f32_a(0x40200000u + (i & 0x7fu));
                else if (i < 524u) orig[i] = make_f32_a(0x40100000u + (i - 500u) * 0x00000100u);
                else               orig[i] = make_f32_a(0x40000000u + i);
            }
            memcpy(vals, orig, n * sizeof(float));
            memset(idxs, 0xA5, n * sizeof(int32_t));
            g_topk_k16_stop_chunks = 0u;
            top_k_hvx_threshold_desc(vals, idxs, n, k);
            if (g_topk_k16_stop_chunks == 0u) {
                printf("FAIL top_k_k16_stop_path: expected chunk_use_k16 hit\n");
                return 1;
            }
            if (verify_topk_a("top_k_k16_stop_path", orig, idxs, n, k, false)) return 1;
            k16_hits_total += g_topk_k16_stop_chunks;
        }
        printf("PASS  Stage A top_k_hvx_threshold_desc parity "
               "(7 sizes incl. 515/16355 x 7 pats + unaligned + span=32/33 + k>1024 alias, k16_chunks=%u)\n",
               (unsigned) k16_hits_total);
    }
    return 0;
}

int test_stage_a_parity(uint8_t * vtcm_base) {
    float *   v_vtcm = (float *) vtcm_base;
    int32_t * i_vtcm = (int32_t *) (vtcm_base + 1024u * sizeof(float));
    float orig[1024];

    const uint32_t sizes[] = { 1, 2, 17, 31, 33, 63, 65, 129, 255, 257, 511, 513, 514, 530, 544, 700, 1023 };
    const int n_sizes = (int) (sizeof(sizes) / sizeof(sizes[0]));

    for (int si = 0; si < n_sizes; ++si) {
        const volatile uint32_t ne00 = sizes[si];
        const uint32_t chunk_elems   = next_pow2_ge32(ne00);
        const uint32_t K             = chunk_elems / 32u;

        for (int pat = 0; pat <= 5; ++pat) {
            fill_pattern(orig, ne00, pat);
            for (int asc = 0; asc <= 1; ++asc) {
                // Fill tail with poison garbage to confirm argsort_padded_hvx overwrites all padding.
                for (uint32_t j = 0; j < chunk_elems; ++j) {
                    v_vtcm[j] = (j < ne00) ? orig[j] : make_f32_a(0x7f7fffffu);
                    i_vtcm[j] = 0x5a5a5a5a;
                }
                g_fn_padded(v_vtcm, i_vtcm, ne00, K, asc != 0);
                if (verify_argsort_result("argsort_padded_hvx", orig, i_vtcm, ne00, asc != 0, pat == 5)) {
                    printf("  (failed at ne00=%u pat=%d asc=%d)\n", (unsigned) ne00, pat, asc);
                    return 1;
                }
            }
        }
    }

    // Also test full op_argsort entry point for ne00=514, M=1 and M=6 (bit-exact vs scalar values).
    const uint32_t rows_list[2] = { 1u, 6u };
    for (int ri = 0; ri < 2; ++ri) {
        const uint32_t M    = rows_list[ri];
        const uint32_t ne00 = 514u;
        float   src_mem[6 * 514] __attribute__((aligned(128)));
        int32_t dst_mem[6 * 514] __attribute__((aligned(128)));
        for (uint32_t r = 0; r < M; ++r) {
            fill_pattern(src_mem + r * ne00, ne00, (int) (r % 4));
        }
        memset(dst_mem, 0x55, sizeof(dst_mem));

        struct htp_sort_vtcm_layout layout;
        if (!htp_sort_solve_layout(&layout, ne00, M, ne00, 4u, 4u * 1024u * 1024u, false)) {
            printf("FAIL op_argsort layout solve (M=%u)\n", (unsigned) M);
            return 1;
        }
        struct htp_sort_kernel_params kp;
        memset(&kp, 0, sizeof(kp));
        kp.n_hvx         = layout.n_hvx;
        kp.order         = GGML_SORT_ORDER_DESC;
        kp.is_top_k      = 0u;
        kp.chunk_elems   = layout.chunk_elems;
        kp.n_chunks      = layout.n_chunks;
        kp.vtcm_size     = (uint32_t) layout.total_bytes;
        kp.merge_elems   = layout.merge_elems;
        kp.n_slots       = layout.n_slots;
        kp.div_ne01      = init_fastdiv_values(M);
        kp.div_ne01_ne02 = init_fastdiv_values(M);

        struct htp_tensor t_src;
        memset(&t_src, 0, sizeof(t_src));
        t_src.type  = HTP_TYPE_F32;
        t_src.ne[0] = ne00; t_src.ne[1] = M; t_src.ne[2] = 1; t_src.ne[3] = 1;
        t_src.nb[0] = 4;    t_src.nb[1] = ne00 * 4; t_src.nb[2] = t_src.nb[1] * M; t_src.nb[3] = t_src.nb[2];
        t_src.data  = (uint64_t) (uintptr_t) src_mem;

        struct htp_tensor t_dst;
        memset(&t_dst, 0, sizeof(t_dst));
        t_dst.type  = HTP_TYPE_I32;
        t_dst.ne[0] = ne00; t_dst.ne[1] = M; t_dst.ne[2] = 1; t_dst.ne[3] = 1;
        t_dst.nb[0] = 4;    t_dst.nb[1] = ne00 * 4; t_dst.nb[2] = t_dst.nb[1] * M; t_dst.nb[3] = t_dst.nb[2];
        t_dst.data  = (uint64_t) (uintptr_t) dst_mem;

        struct htp_context hctx;
        memset(&hctx, 0, sizeof(hctx));
        hctx.vtcm_base  = vtcm_base;
        hctx.vtcm_size  = 4u * 1024u * 1024u;
        hctx.n_hvx      = 4u;
        hctx.n_hvx_div  = init_fastdiv_values(4u);
        hctx.mdev.count = 1u;

        struct htp_ops_context octx;
        memset(&octx, 0, sizeof(octx));
        octx.ctx    = &hctx;
        octx.src[0] = &t_src;
        octx.dst    = &t_dst;
        memcpy(octx.kernel_params, &kp, sizeof(kp));

        if (op_argsort(&octx) != HTP_STATUS_OK) {
            printf("FAIL op_argsort status (M=%u)\n", (unsigned) M);
            return 1;
        }
        for (uint32_t r = 0; r < M; ++r) {
            if (verify_argsort_result("op_argsort(514)", src_mem + r * ne00, dst_mem + r * ne00, ne00, false, false)) {
                printf("  (failed op_argsort M=%u row=%u)\n", (unsigned) M, (unsigned) r);
                return 1;
            }
        }
    }

    // Also exercise full op_argsort entry point at upper boundary ne00=544, M=1 (K==32 tail-insert path).
    {
        const uint32_t M = 1u, ne00 = 544u;
        float   src_mem[544] __attribute__((aligned(128)));
        int32_t dst_mem[544] __attribute__((aligned(128)));
        fill_pattern(src_mem, ne00, 1);
        memset(dst_mem, 0x55, sizeof(dst_mem));
        struct htp_sort_vtcm_layout layout;
        if (!htp_sort_solve_layout(&layout, ne00, M, ne00, 4u, 4u * 1024u * 1024u, false)) {
            printf("FAIL op_argsort layout solve (ne00=544)\n");
            return 1;
        }
        struct htp_sort_kernel_params kp;
        memset(&kp, 0, sizeof(kp));
        kp.n_hvx = layout.n_hvx; kp.order = GGML_SORT_ORDER_DESC; kp.is_top_k = 0u;
        kp.chunk_elems = layout.chunk_elems; kp.n_chunks = layout.n_chunks;
        kp.vtcm_size = (uint32_t) layout.total_bytes; kp.merge_elems = layout.merge_elems;
        kp.n_slots = layout.n_slots; kp.div_ne01 = init_fastdiv_values(M); kp.div_ne01_ne02 = init_fastdiv_values(M);
        struct htp_tensor t_src; memset(&t_src, 0, sizeof(t_src));
        t_src.type = HTP_TYPE_F32; t_src.ne[0] = ne00; t_src.ne[1] = M; t_src.ne[2] = 1; t_src.ne[3] = 1;
        t_src.nb[0] = 4; t_src.nb[1] = ne00 * 4; t_src.nb[2] = t_src.nb[1]; t_src.nb[3] = t_src.nb[2];
        t_src.data = (uint64_t) (uintptr_t) src_mem;
        struct htp_tensor t_dst; memset(&t_dst, 0, sizeof(t_dst));
        t_dst.type = HTP_TYPE_I32; t_dst.ne[0] = ne00; t_dst.ne[1] = M; t_dst.ne[2] = 1; t_dst.ne[3] = 1;
        t_dst.nb[0] = 4; t_dst.nb[1] = ne00 * 4; t_dst.nb[2] = t_dst.nb[1]; t_dst.nb[3] = t_dst.nb[2];
        t_dst.data = (uint64_t) (uintptr_t) dst_mem;
        struct htp_context hctx; memset(&hctx, 0, sizeof(hctx));
        hctx.vtcm_base = vtcm_base; hctx.vtcm_size = 4u * 1024u * 1024u;
        hctx.n_hvx = 4u; hctx.n_hvx_div = init_fastdiv_values(4u); hctx.mdev.count = 1u;
        struct htp_ops_context octx; memset(&octx, 0, sizeof(octx));
        octx.ctx = &hctx; octx.src[0] = &t_src; octx.dst = &t_dst;
        memcpy(octx.kernel_params, &kp, sizeof(kp));
        if (op_argsort(&octx) != HTP_STATUS_OK ||
            verify_argsort_result("op_argsort(544)", src_mem, dst_mem, ne00, false, false)) {
            printf("FAIL op_argsort(544)\n");
            return 1;
        }
    }

    printf("PASS  Stage A argsort_padded_hvx parity "
           "(17 non-pow2 sizes incl. 530/544 x 6 patterns x asc/desc + op_argsort(514,544))\n");
    return test_stage_a_topk_parity(vtcm_base);
}

void test_stage_a_bench(uint8_t * vtcm_base) {
    float *   v_vtcm = (float *) vtcm_base;
    int32_t * i_vtcm = (int32_t *) (vtcm_base + 1024u * sizeof(float));
    float orig[6][514];
    for (int r = 0; r < 6; ++r) {
        fill_pattern(orig[r], 514u, 0);
    }

    const uint32_t rows_list[2] = { 1u, 6u };
    // Single warmup pass before timing both M=1 and M=6
    {
        const volatile uint32_t ne00 = 514u;
        const volatile uint32_t K32  = 32u;
        memcpy(v_vtcm, orig[0], ne00 * sizeof(float));
        init_indices_ramp(i_vtcm, ne00, 0);
        g_fn_qsort_desc(v_vtcm, i_vtcm, 0, (int) ne00 - 1);
        memcpy(v_vtcm, orig[0], ne00 * sizeof(float));
        g_fn_padded(v_vtcm, i_vtcm, ne00, K32, false);
    }
    for (int ri = 0; ri < 2; ++ri) {
        const volatile uint32_t M     = rows_list[ri];
        const volatile uint32_t ne00  = 514u;
        const volatile uint32_t K32   = 32u;
        const volatile int      iters = 1;

        uint64_t t0 = hexagon_sim_read_pcycles();
        for (int it = 0; it < iters; ++it) {
            for (uint32_t r = 0; r < M; ++r) {
                memcpy(v_vtcm, orig[r], ne00 * sizeof(float));
                init_indices_ramp(i_vtcm, ne00, 0);
                g_fn_qsort_desc(v_vtcm, i_vtcm, 0, (int) ne00 - 1);
            }
        }
        const uint64_t cyc_old = (hexagon_sim_read_pcycles() - t0) / (uint64_t) iters;

        t0 = hexagon_sim_read_pcycles();
        for (int it = 0; it < iters; ++it) {
            for (uint32_t r = 0; r < M; ++r) {
                memcpy(v_vtcm, orig[r], ne00 * sizeof(float));
                g_fn_padded(v_vtcm, i_vtcm, ne00, K32, false);
            }
        }
        const uint64_t cyc_new = (hexagon_sim_read_pcycles() - t0) / (uint64_t) iters;

        printf("BENCH Stage A argsort(514) M=%u  : old_qsort=%llu cyc  new_hvx=%llu cyc  speedup=%.2fx\n",
               (unsigned) M,
               (unsigned long long) cyc_old,
               (unsigned long long) cyc_new,
               (double) cyc_old / (double) cyc_new);
        fflush(stdout);
    }
}

#elif defined(TEST_STAGE_B)

#include "sim-stubs.h"
#include "top-k-mask-ops.c"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <hexagon_sim_timer.h>

static uint32_t g_rng_b = 0x243f6a88u;
static uint32_t rng_b(void) {
    uint32_t x = g_rng_b;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng_b = x;
    return x;
}

static uint16_t f32_to_f16_bits_b(float f) {
    if (isinf(f)) return f < 0.0f ? 0xfc00u : 0x7c00u;
    if (f == 0.0f) return 0x0000u;
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t  exp  = ((int32_t) ((u >> 23) & 0xffu)) - 127 + 15;
    uint32_t mant = (u >> 13) & 0x3ffu;
    if (exp <= 0) return (uint16_t) sign;
    if (exp >= 31) return (uint16_t) (sign | 0x7c00u);
    return (uint16_t) (sign | ((uint32_t) exp << 10) | mant);
}

static int32_t f32_to_key_i32_scalar(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    if (u == 0x80000000u) u = 0u;
    if ((u & 0x7fffffffu) > 0x7f800000u) return (int32_t) 0x80000001u;
    if (u & 0x80000000u) u ^= 0x7fffffffu;
    return (int32_t) u;
}

static void fill_pick_row(int32_t * prow, uint32_t width, uint32_t r, uint32_t t_rem) {
    if (t_rem == 0u) {
        for (uint32_t k = 0; k < width; ++k) prow[k] = (int32_t) k;
    } else {
        const uint32_t skip = r - t_rem;
        for (uint32_t k = 0; k < t_rem; ++k) prow[k] = (int32_t) k;
        for (uint32_t k = t_rem; k < width; ++k) prow[k] = (int32_t) (k + skip);
    }
}

// Reference unfused 6-op run_block_topk + TOP_K_MASK using deterministic tie-breaking
// (descending score, ascending block ID).
static void ref_block_topk_mask(
        bool is_f16,
        uint32_t n_kv, uint32_t r, uint32_t width, uint32_t k_blk, uint32_t n_blocks, uint32_t M,
        const uint8_t * mask_buf, uint32_t mask_rows,
        const int32_t * top_blk, const float * score, const int32_t * blk_cells, const int32_t * pick_idx,
        uint8_t * ref_out) {
    const uint16_t ninf_f16 = 0xfc00u;
    const uint32_t ninf_f32 = 0xff800000u;

    int32_t * sorted_blk = (int32_t *) malloc(k_blk * sizeof(int32_t));
    int32_t * cand_cells = (int32_t *) malloc((size_t) k_blk * r * sizeof(int32_t));

    for (uint32_t row = 0; row < M; ++row) {
        const uint32_t mr = row % mask_rows;
        for (uint32_t c = 0; c < n_kv; ++c) {
            if (is_f16) ((uint16_t *) ref_out)[(size_t) row * n_kv + c] = ninf_f16;
            else        ((uint32_t *) ref_out)[(size_t) row * n_kv + c] = ninf_f32;
        }

        const int32_t * tb_row = top_blk + (size_t) row * k_blk;
        const float *   sc_row = score   + (size_t) row * n_blocks;
        const int32_t * pk_row = pick_idx + (size_t) row * width;

        memcpy(sorted_blk, tb_row, k_blk * sizeof(int32_t));
        // Simple insertion sort descending by (score_key, -blk_id) matching exact deterministic ties
        for (uint32_t i = 1; i < k_blk; ++i) {
            const int32_t b  = sorted_blk[i];
            const int32_t kb = (b >= 0 && (uint32_t) b < n_blocks) ? f32_to_key_i32_scalar(sc_row[b]) : (int32_t) 0x80000001u;
            uint32_t j = i;
            while (j > 0) {
                const int32_t bp  = sorted_blk[j - 1];
                const int32_t kbp = (bp >= 0 && (uint32_t) bp < n_blocks) ? f32_to_key_i32_scalar(sc_row[bp]) : (int32_t) 0x80000001u;
                if (kb > kbp || (kb == kbp && b < bp)) {
                    sorted_blk[j] = bp;
                    --j;
                } else {
                    break;
                }
            }
            sorted_blk[j] = b;
        }

        for (uint32_t i = 0; i < k_blk; ++i) {
            const int32_t b = sorted_blk[i];
            for (uint32_t k = 0; k < r; ++k) {
                cand_cells[(size_t) i * r + k] = (b >= 0 && (uint32_t) b < n_blocks) ? blk_cells[(size_t) b * r + k] : -1;
            }
        }
        for (uint32_t i = 0; i < width; ++i) {
            const int32_t cell = cand_cells[pk_row[i]];
            if (cell >= 0 && (uint32_t) cell < n_kv) {
                if (is_f16) {
                    ((uint16_t *) ref_out)[(size_t) row * n_kv + (uint32_t) cell] =
                        ((const uint16_t *) mask_buf)[(size_t) mr * n_kv + (uint32_t) cell];
                } else {
                    ((uint32_t *) ref_out)[(size_t) row * n_kv + (uint32_t) cell] =
                        ((const uint32_t *) mask_buf)[(size_t) mr * n_kv + (uint32_t) cell];
                }
            }
        }
    }

    free(sorted_blk);
    free(cand_cells);
}

static int run_block_pick_case(
        uint8_t * vtcm_base,
        const char * name,
        bool is_f16,
        uint32_t n_kv, uint32_t r, uint32_t width, uint32_t M,
        uint32_t tile_cols_override,
        bool force_picks,
        bool shuffle_blk_cells,
        int score_mode,
        int fixed_t_rem) {
    const uint32_t elem_size  = is_f16 ? 2u : 4u;
    const uint32_t n_blocks   = (n_kv + r - 1u) / r;
    const uint32_t k_blk      = (width + r - 1u) / r + 1u;
    const uint32_t mask_rows  = force_picks ? 1u : M;
    const bool mask_resident  = (mask_rows == 1u);

    uint8_t * mask_buf  = (uint8_t *) aligned_alloc(128, hex_round_up((size_t) mask_rows * n_kv * elem_size, 128));
    int32_t * top_blk   = (int32_t *) aligned_alloc(128, hex_round_up((size_t) M * k_blk * sizeof(int32_t), 128));
    float   * score_buf = (float *)   aligned_alloc(128, hex_round_up((size_t) M * n_blocks * sizeof(float), 128));
    int32_t * blk_cells = (int32_t *) aligned_alloc(128, hex_round_up((size_t) n_blocks * r * sizeof(int32_t), 128));
    int32_t * pick_buf  = (int32_t *) aligned_alloc(128, hex_round_up((size_t) M * width * sizeof(int32_t), 128));
    uint8_t * dst_buf   = (uint8_t *) aligned_alloc(128, hex_round_up((size_t) M * n_kv * elem_size, 128));
    uint8_t * ref_buf   = (uint8_t *) aligned_alloc(128, hex_round_up((size_t) M * n_kv * elem_size, 128));

    // Populate mask with 0.0, -inf, and finite biases
    for (uint32_t mr = 0; mr < mask_rows; ++mr) {
        for (uint32_t c = 0; c < n_kv; ++c) {
            float v = ((rng_b() & 15u) == 0u) ? -INFINITY : (((rng_b() & 3u) == 0u) ? -0.5f : 0.0f);
            if (is_f16) ((uint16_t *) mask_buf)[(size_t) mr * n_kv + c] = f32_to_f16_bits_b(v);
            else        ((float *)    mask_buf)[(size_t) mr * n_kv + c] = v;
        }
    }

    // Populate blk_cells (identity or non-identity paged permutation)
    for (uint32_t i = 0; i < n_blocks * r; ++i) {
        blk_cells[i] = (i < n_kv) ? (int32_t) i : 0;
    }
    if (shuffle_blk_cells) {
        for (uint32_t i = n_kv - 1u; i > 0u; --i) {
            uint32_t j = rng_b() % (i + 1u);
            int32_t tmp = blk_cells[i];
            blk_cells[i] = blk_cells[j];
            blk_cells[j] = tmp;
        }
    }

    // Populate scores, top_blk (in scrambled order!), and pick_idx
    for (uint32_t row = 0; row < M; ++row) {
        const uint32_t t_rem = (fixed_t_rem >= 0) ? (uint32_t) fixed_t_rem : (row % r);
        fill_pick_row(pick_buf + (size_t) row * width, width, r, t_rem);

        float * sc = score_buf + (size_t) row * n_blocks;
        for (uint32_t b = 0; b < n_blocks; ++b) {
            if (score_mode == 1) {
                // Heavy ties (quantized into 4 buckets)
                sc[b] = (float) (rng_b() & 3u);
            } else if (score_mode == 2) {
                // All identical scores (extreme tie stress test!)
                sc[b] = 1.0f;
            } else {
                sc[b] = (float) (rng_b() & 0xffffu) * 0.01f;
            }
        }
        // Pick k_blk distinct block IDs in arbitrary unsorted order
        int32_t * tb = top_blk + (size_t) row * k_blk;
        const uint32_t stride = (n_blocks > k_blk + 3u) ? 1u : 1u;
        const uint32_t start_b = (row * 7u) % (n_blocks - k_blk + 1u);
        for (uint32_t j = 0; j < k_blk; ++j) {
            tb[j] = (int32_t) (start_b + j * stride);
        }
        // Scramble tb[] so b_tail and boundary blocks land at arbitrary positions
        for (uint32_t j = k_blk - 1u; j > 0u; --j) {
            uint32_t sw = rng_b() % (j + 1u);
            int32_t t = tb[j]; tb[j] = tb[sw]; tb[sw] = t;
        }
        // When t_rem > 0 and score_mode != 2, give one selected block +1e9f (b_tail)
        if (t_rem > 0u && score_mode != 2) {
            const uint32_t tail_slot = (row * 37u + 13u) % k_blk;
            sc[tb[tail_slot]] += 1e9f;
        }
    }

    ref_block_topk_mask(is_f16, n_kv, r, width, k_blk, n_blocks, M,
                        mask_buf, mask_rows, top_blk, score_buf, blk_cells, pick_buf, ref_buf);

    memset(dst_buf, 0xaa, hex_round_up((size_t) M * n_kv * elem_size, 128));

    struct htp_top_k_mask_shape S = {
        .n_kv          = n_kv,
        .elem_size     = elem_size,
        .n_top         = k_blk,
        .n_pick        = n_blocks,
        .n_blk         = r,
        .n_extra       = width,
        .has_score     = 1u,
        .has_blocks    = 1u,
        .mask_resident = mask_resident ? 1u : 0u,
        .block_pick    = 1u,
    };
    const uint32_t kernel_type = force_picks ? HTP_TOP_K_MASK_KERNEL_PICKS : HTP_TOP_K_MASK_KERNEL_ROWS;
    const uint32_t kp_nhvx     = force_picks ? 4u : (M < 4u ? M : 4u);
    const uint32_t tile_cols   = tile_cols_override ? tile_cols_override : hex_round_up(n_kv, 64);

    struct htp_top_k_mask_vtcm_layout L;
    htp_top_k_mask_vtcm_layout_build(&L, &S, kernel_type, kp_nhvx, tile_cols);

    struct htp_top_k_mask_kernel_params kp;
    memset(&kp, 0, sizeof(kp));
    kp.n_hvx           = (uint8_t) kp_nhvx;
    kp.kernel_type     = (uint8_t) kernel_type;
    kp.flags           = (is_f16 ? HTP_TOP_K_MASK_F16 : 0u) |
                         HTP_TOP_K_MASK_HAS_SCORE |
                         HTP_TOP_K_MASK_HAS_BLOCKS |
                         HTP_TOP_K_MASK_BLOCK_PICK |
                         (mask_resident ? HTP_TOP_K_MASK_MASK_RESIDENT : 0u);
    kp.elem_size       = (uint8_t) elem_size;
    kp.vtcm_size       = (uint32_t) L.total_bytes;
    kp.n_kv            = n_kv;
    kp.n_top           = k_blk;
    kp.n_pick          = n_blocks;
    kp.n_extra         = width;
    kp.ninf            = is_f16 ? 0xfc00fc00u : 0xff800000u;
    kp.blocks_bytes    = (uint32_t) L.blocks_bytes;
    kp.score_bytes     = n_blocks * 4u;
    kp.tile_cols       = tile_cols;
    kp.n_col_tiles     = (n_kv + tile_cols - 1u) / tile_cols;
    kp.n_blk           = (uint16_t) r;
    kp.blocks_nb1      = (uint16_t) (r * 4u);
    kp.off_blocks_u    = (uint16_t) (L.off_blocks  / HTP_TOP_K_MASK_UNIT);
    kp.off_mask_u      = (uint16_t) (L.off_mask    / HTP_TOP_K_MASK_UNIT);
    kp.off_rowin_u     = (uint16_t) (L.off_rowin   / HTP_TOP_K_MASK_UNIT);
    kp.off_tiles_u     = (uint16_t) (L.off_tiles   / HTP_TOP_K_MASK_UNIT);
    kp.off_mtiles_u    = (uint16_t) (L.off_mtiles  / HTP_TOP_K_MASK_UNIT);
    kp.off_scratch_u   = (uint16_t) (L.off_scratch / HTP_TOP_K_MASK_UNIT);
    kp.rowin_units     = (uint16_t) (L.rowin_bytes / HTP_TOP_K_MASK_UNIT);
    kp.tile_units      = (uint16_t) (L.tile_bytes  / HTP_TOP_K_MASK_UNIT);
    kp.off_extra_units = (uint16_t) (htp_top_k_mask_rowin_off_extra(k_blk) / HTP_TOP_K_MASK_UNIT);
    kp.off_score_units = (uint16_t) (htp_top_k_mask_rowin_off_score(k_blk, 32u) / HTP_TOP_K_MASK_UNIT);

    if (kernel_type == HTP_TOP_K_MASK_KERNEL_PICKS) {
        kp.u.picks.picks_per_hvx  = hex_round_up((k_blk + kp_nhvx - 1u) / kp_nhvx, 32);
        kp.u.picks.blocks_slice_u = (uint16_t) (hex_round_up((L.blocks_bytes + kp_nhvx - 1u) / kp_nhvx, HTP_TOP_K_MASK_UNIT) / HTP_TOP_K_MASK_UNIT);
        kp.u.picks.top_slice_u    = (uint16_t) (hex_round_up(((uint64_t) k_blk * 4u + kp_nhvx - 1u) / kp_nhvx, HTP_TOP_K_MASK_UNIT) / HTP_TOP_K_MASK_UNIT);
        kp.u.picks.extra_slice_u  = (uint16_t) (hex_round_up(((uint64_t) r * 4u + kp_nhvx - 1u) / kp_nhvx, HTP_TOP_K_MASK_UNIT) / HTP_TOP_K_MASK_UNIT);
        kp.u.picks.score_slice_u  = (uint16_t) (hex_round_up(((uint64_t) kp.score_bytes + kp_nhvx - 1u) / kp_nhvx, HTP_TOP_K_MASK_UNIT) / HTP_TOP_K_MASK_UNIT);
        kp.u.picks.flags_slice_u  = (uint16_t) (hex_round_up((L.tile_bytes + kp_nhvx - 1u) / kp_nhvx, HTP_TOP_K_MASK_UNIT) / HTP_TOP_K_MASK_UNIT);
    } else {
        kp.u.rows.total_rows = M;
        kp.u.rows.rs_top     = k_blk * 4u;
        kp.u.rows.rs_extra   = width * 4u;
        kp.u.rows.rs_score   = n_blocks * 4u;
        kp.u.rows.rs_dst     = n_kv * elem_size;
        kp.u.rows.mask_nb1   = n_kv * elem_size;
        if (mask_resident) {
            kp.u.rows.m.mask_bytes = (uint32_t) L.mask_bytes;
        } else {
            const uint32_t d[5] = { M, 1u, mask_rows, 1u, 1u };
            for (int k = 0; k < 5; ++k) {
                const struct fastdiv_values fd = init_fastdiv_values(d[k]);
                kp.u.rows.m.dec.mp[k] = fd.mp;
                kp.u.rows.m.dec.l[k]  = (uint8_t) fd.l;
                kp.u.rows.m.dec.ne[k] = (uint16_t) d[k];
            }
        }
    }

    struct htp_tensor t_mask  = { .data = (uint64_t) (uintptr_t) mask_buf };
    struct htp_tensor t_topk  = { .data = (uint64_t) (uintptr_t) top_blk };
    struct htp_tensor t_score = { .data = (uint64_t) (uintptr_t) score_buf };
    struct htp_tensor t_blk   = { .data = (uint64_t) (uintptr_t) blk_cells };
    struct htp_tensor t_pick  = { .data = (uint64_t) (uintptr_t) pick_buf };
    struct htp_tensor t_dst   = { .data = (uint64_t) (uintptr_t) dst_buf };

    struct htp_context hctx;
    memset(&hctx, 0, sizeof(hctx));
    hctx.vtcm_base  = vtcm_base;
    hctx.vtcm_size  = 4u * 1024u * 1024u;
    hctx.n_hvx      = force_picks ? 1u : 4u;
    hctx.n_hvx_div  = init_fastdiv_values(hctx.n_hvx);
    hctx.mdev.count = 1u;

    struct htp_ops_context octx;
    memset(&octx, 0, sizeof(octx));
    octx.ctx    = &hctx;
    octx.src[0] = &t_mask;
    octx.src[1] = &t_topk;
    octx.src[2] = &t_score;
    octx.src[3] = &t_blk;
    octx.src[4] = &t_pick;
    octx.dst    = &t_dst;
    memcpy(octx.kernel_params, &kp, sizeof(kp));

    const int status = op_top_k_mask(&octx);
    int mismatches = 0;
    if (status != HTP_STATUS_OK) {
        printf("FAIL %s: op_top_k_mask status=%d\n", name, status);
        mismatches = 1;
    } else {
        const size_t total = (size_t) M * n_kv;
        for (size_t i = 0; i < total; ++i) {
            const uint32_t got = is_f16 ? ((uint16_t *) dst_buf)[i] : ((uint32_t *) dst_buf)[i];
            const uint32_t exp = is_f16 ? ((uint16_t *) ref_buf)[i] : ((uint32_t *) ref_buf)[i];
            if (got != exp) {
                if (mismatches < 4) {
                    printf("FAIL %s: mismatch at %u (row=%u col=%u) got=0x%x exp=0x%x\n",
                           name, (unsigned) i, (unsigned) (i / n_kv), (unsigned) (i % n_kv),
                           (unsigned) got, (unsigned) exp);
                }
                ++mismatches;
            }
        }
    }

    free(mask_buf); free(top_blk); free(score_buf); free(blk_cells); free(pick_buf); free(dst_buf); free(ref_buf);
    if (mismatches == 0) {
        printf("PASS  %-38s (%s, %s, n_kv=%u, r=%u, w=%u, M=%u, tile=%u)\n",
               name, is_f16 ? "F16" : "F32", force_picks ? "PICKS" : "ROWS ",
               (unsigned) n_kv, (unsigned) r, (unsigned) width, (unsigned) M, (unsigned) tile_cols);
    }
    return mismatches ? 1 : 0;
}

int test_stage_b_parity(uint8_t * vtcm_base) {
    int fails = 0;
    // 1. Qwen4 decode M=1 PICKS across all t_rem in {0, 1, 2, 3} (F16 & F32, 4K & 16K)
    fails += run_block_pick_case(vtcm_base, "bp_4k_f16_picks_trem0",  true,  4096,  4, 2051, 1, 0, true,  false, 0, 0);
    fails += run_block_pick_case(vtcm_base, "bp_4k_f16_picks_trem1",  true,  4096,  4, 2051, 1, 0, true,  false, 0, 1);
    fails += run_block_pick_case(vtcm_base, "bp_4k_f16_picks_trem2",  true,  4096,  4, 2051, 1, 0, true,  false, 0, 2);
    fails += run_block_pick_case(vtcm_base, "bp_4k_f16_picks_trem3",  true,  4096,  4, 2051, 1, 0, true,  false, 0, 3);
    fails += run_block_pick_case(vtcm_base, "bp_16k_f16_picks_trem1", true,  16384, 4, 2051, 1, 0, true,  true,  0, 1);
    fails += run_block_pick_case(vtcm_base, "bp_4k_f32_picks_trem2",  false, 4096,  4, 2051, 1, 0, true,  true,  0, 2);

    // 2. Qwen4 spec-verify M=6 & M=8 ROWS (mixed t_rem, untiled & column-tiled, shuffled blk_cells)
    fails += run_block_pick_case(vtcm_base, "bp_4k_f16_rows_m6",        true,  4096,  4, 2051, 6, 0,    false, false, 0, -1);
    fails += run_block_pick_case(vtcm_base, "bp_16k_f16_rows_m6_paged", true,  16384, 4, 2051, 6, 0,    false, true,  0, -1);
    fails += run_block_pick_case(vtcm_base, "bp_4k_f16_rows_m8_tiled",  true,  4096,  4, 2051, 8, 1024, false, true,  0, -1);
    fails += run_block_pick_case(vtcm_base, "bp_4k_f32_rows_m6_tiled",  false, 4096,  4, 2051, 6, 1024, false, true,  0, -1);

    // 3. Tied min scores & all-equal scores stress tests (deterministic tie-breaking)
    fails += run_block_pick_case(vtcm_base, "bp_4k_f16_rows_ties",      true,  4096,  4, 2051, 6, 0,    false, true,  1, -1);
    fails += run_block_pick_case(vtcm_base, "bp_4k_f16_rows_allequal",  true,  4096,  4, 2051, 6, 0,    false, false, 2, -1);
    fails += run_block_pick_case(vtcm_base, "bp_4k_f16_picks_allequal", true,  4096,  4, 2051, 1, 0,    true,  false, 2, 2);

    // 4. All width % r remainders & compression ratios r in {2, 4, 8}
    fails += run_block_pick_case(vtcm_base, "bp_w16_r4_divisible",      true,  256,   4, 16,   4, 0,    false, true,  0, -1);
    fails += run_block_pick_case(vtcm_base, "bp_w17_r4_rem1",           true,  256,   4, 17,   4, 0,    false, true,  0, -1);
    fails += run_block_pick_case(vtcm_base, "bp_w19_r4_rem3",           true,  256,   4, 19,   4, 0,    false, true,  0, -1);
    fails += run_block_pick_case(vtcm_base, "bp_w19_r2",                true,  256,   2, 19,   4, 0,    false, true,  0, -1);
    fails += run_block_pick_case(vtcm_base, "bp_w35_r8",                true,  512,   8, 35,   8, 0,    false, true,  0, -1);
    return fails;
}

void test_stage_b_bench(uint8_t * vtcm_base) {
    const uint32_t r = 4u, width = 2051u, k_blk = 514u;
    const uint32_t kvs[2] = { 4096u, 16384u };
    const uint32_t ms[2]  = { 1u, 6u };

    for (int ki = 0; ki < 2; ++ki) {
        const uint32_t n_kv     = kvs[ki];
        const uint32_t n_blocks = n_kv / r;
        for (int mi = 0; mi < 2; ++mi) {
            const uint32_t M = ms[mi];
            const bool force_picks = (M == 1u);
            const uint32_t mask_rows = M;

            uint8_t * mask_buf  = (uint8_t *) aligned_alloc(128, hex_round_up((size_t) mask_rows * n_kv * 2u, 128));
            int32_t * top_blk   = (int32_t *) aligned_alloc(128, hex_round_up((size_t) M * k_blk * 4u, 128));
            int32_t * top_cells = (int32_t *) aligned_alloc(128, hex_round_up((size_t) M * width * 4u, 128));
            float   * score_buf = (float *)   aligned_alloc(128, hex_round_up((size_t) M * n_blocks * 4u, 128));
            int32_t * blk_cells = (int32_t *) aligned_alloc(128, hex_round_up((size_t) n_blocks * r * 4u, 128));
            int32_t * pick_buf  = (int32_t *) aligned_alloc(128, hex_round_up((size_t) M * width * 4u, 128));
            uint8_t * dst_buf   = (uint8_t *) aligned_alloc(128, hex_round_up((size_t) M * n_kv * 2u, 128));

            memset(mask_buf, 0, (size_t) mask_rows * n_kv * 2u);
            for (uint32_t i = 0; i < n_blocks * r; ++i) blk_cells[i] = (int32_t) i;
            for (uint32_t row = 0; row < M; ++row) {
                fill_pick_row(pick_buf + (size_t) row * width, width, r, row % r);
                for (uint32_t b = 0; b < n_blocks; ++b) score_buf[(size_t) row * n_blocks + b] = (float) ((b * 17u + row) % 1000u);
                for (uint32_t j = 0; j < k_blk; ++j) top_blk[(size_t) row * k_blk + j] = (int32_t) j;
                for (uint32_t j = 0; j < width; ++j) top_cells[(size_t) row * width + j] = (int32_t) j;
            }

            // 1. Plain op_top_k_mask (after unfused 5 ops)
            struct htp_top_k_mask_shape S0 = {
                .n_kv = n_kv, .elem_size = 2u, .n_top = width, .n_pick = n_kv,
                .n_blk = 0, .n_extra = 0, .has_score = 0, .has_blocks = 0,
                .mask_resident = force_picks ? 1u : 0u, .block_pick = 0u
            };
            const uint32_t ktype = force_picks ? HTP_TOP_K_MASK_KERNEL_PICKS : HTP_TOP_K_MASK_KERNEL_ROWS;
            const uint32_t kp_nhvx = force_picks ? 4u : (M < 4u ? M : 4u);
            const uint32_t tcols = hex_round_up(n_kv, 64);
            struct htp_top_k_mask_vtcm_layout L0;
            htp_top_k_mask_vtcm_layout_build(&L0, &S0, ktype, kp_nhvx, tcols);

            struct htp_top_k_mask_kernel_params kp0;
            memset(&kp0, 0, sizeof(kp0));
            kp0.n_hvx = (uint8_t) kp_nhvx; kp0.kernel_type = (uint8_t) ktype;
            kp0.flags = HTP_TOP_K_MASK_F16 | (force_picks ? HTP_TOP_K_MASK_MASK_RESIDENT : 0u);
            kp0.elem_size = 2u; kp0.vtcm_size = (uint32_t) L0.total_bytes;
            kp0.n_kv = n_kv; kp0.n_top = width; kp0.n_pick = n_kv; kp0.ninf = 0xfc00fc00u;
            kp0.tile_cols = tcols; kp0.n_col_tiles = 1u;
            kp0.off_mask_u = (uint16_t)(L0.off_mask / 128); kp0.off_rowin_u = (uint16_t)(L0.off_rowin / 128);
            kp0.off_tiles_u = (uint16_t)(L0.off_tiles / 128); kp0.off_mtiles_u = (uint16_t)(L0.off_mtiles / 128);
            kp0.off_scratch_u = (uint16_t)(L0.off_scratch / 128);
            kp0.rowin_units = (uint16_t)(L0.rowin_bytes / 128); kp0.tile_units = (uint16_t)(L0.tile_bytes / 128);
            kp0.off_extra_units = (uint16_t)(htp_top_k_mask_rowin_off_extra(width) / 128);
            kp0.off_score_units = (uint16_t)(htp_top_k_mask_rowin_off_score(width, 0) / 128);
            if (force_picks) {
                kp0.u.picks.picks_per_hvx = hex_round_up((width + kp_nhvx - 1u) / kp_nhvx, 32);
                kp0.u.picks.top_slice_u   = (uint16_t)(hex_round_up(((uint64_t) width * 4u + kp_nhvx - 1u) / kp_nhvx, 128) / 128);
                kp0.u.picks.flags_slice_u = (uint16_t)(hex_round_up((L0.tile_bytes + kp_nhvx - 1u) / kp_nhvx, 128) / 128);
            } else {
                kp0.u.rows.total_rows = M; kp0.u.rows.rs_top = width * 4u;
                kp0.u.rows.rs_dst = n_kv * 2u; kp0.u.rows.mask_nb1 = n_kv * 2u;
                const uint32_t d[5] = { M, 1u, M, 1u, 1u };
                for (int k = 0; k < 5; ++k) {
                    struct fastdiv_values fd = init_fastdiv_values(d[k]);
                    kp0.u.rows.m.dec.mp[k] = fd.mp; kp0.u.rows.m.dec.l[k] = (uint8_t) fd.l; kp0.u.rows.m.dec.ne[k] = (uint16_t) d[k];
                }
            }

            // 2. Fused BLOCK_PICK op_top_k_mask (absorbs all 5 run_block_topk ops!)
            struct htp_top_k_mask_shape S1 = {
                .n_kv = n_kv, .elem_size = 2u, .n_top = k_blk, .n_pick = n_blocks,
                .n_blk = r, .n_extra = width, .has_score = 1u, .has_blocks = 1u,
                .mask_resident = force_picks ? 1u : 0u, .block_pick = 1u
            };
            struct htp_top_k_mask_vtcm_layout L1;
            htp_top_k_mask_vtcm_layout_build(&L1, &S1, ktype, kp_nhvx, tcols);

            struct htp_top_k_mask_kernel_params kp1;
            memset(&kp1, 0, sizeof(kp1));
            kp1.n_hvx = (uint8_t) kp_nhvx; kp1.kernel_type = (uint8_t) ktype;
            kp1.flags = HTP_TOP_K_MASK_F16 | HTP_TOP_K_MASK_HAS_SCORE | HTP_TOP_K_MASK_HAS_BLOCKS |
                        HTP_TOP_K_MASK_BLOCK_PICK | (force_picks ? HTP_TOP_K_MASK_MASK_RESIDENT : 0u);
            kp1.elem_size = 2u; kp1.vtcm_size = (uint32_t) L1.total_bytes;
            kp1.n_kv = n_kv; kp1.n_top = k_blk; kp1.n_pick = n_blocks; kp1.n_extra = width; kp1.ninf = 0xfc00fc00u;
            kp1.blocks_bytes = (uint32_t) L1.blocks_bytes; kp1.score_bytes = n_blocks * 4u;
            kp1.tile_cols = tcols; kp1.n_col_tiles = 1u; kp1.n_blk = (uint16_t) r; kp1.blocks_nb1 = (uint16_t)(r * 4u);
            kp1.off_blocks_u = (uint16_t)(L1.off_blocks / 128); kp1.off_mask_u = (uint16_t)(L1.off_mask / 128);
            kp1.off_rowin_u = (uint16_t)(L1.off_rowin / 128); kp1.off_tiles_u = (uint16_t)(L1.off_tiles / 128);
            kp1.off_mtiles_u = (uint16_t)(L1.off_mtiles / 128); kp1.off_scratch_u = (uint16_t)(L1.off_scratch / 128);
            kp1.rowin_units = (uint16_t)(L1.rowin_bytes / 128); kp1.tile_units = (uint16_t)(L1.tile_bytes / 128);
            kp1.off_extra_units = (uint16_t)(htp_top_k_mask_rowin_off_extra(k_blk) / 128);
            kp1.off_score_units = (uint16_t)(htp_top_k_mask_rowin_off_score(k_blk, 32u) / 128);
            if (force_picks) {
                kp1.u.picks.picks_per_hvx  = hex_round_up((k_blk + kp_nhvx - 1u) / kp_nhvx, 32);
                kp1.u.picks.blocks_slice_u = (uint16_t)(hex_round_up((L1.blocks_bytes + kp_nhvx - 1u) / kp_nhvx, 128) / 128);
                kp1.u.picks.top_slice_u    = (uint16_t)(hex_round_up(((uint64_t) k_blk * 4u + kp_nhvx - 1u) / kp_nhvx, 128) / 128);
                kp1.u.picks.extra_slice_u  = (uint16_t)(hex_round_up(((uint64_t) r * 4u + kp_nhvx - 1u) / kp_nhvx, 128) / 128);
                kp1.u.picks.score_slice_u  = (uint16_t)(hex_round_up(((uint64_t) kp1.score_bytes + kp_nhvx - 1u) / kp_nhvx, 128) / 128);
                kp1.u.picks.flags_slice_u  = (uint16_t)(hex_round_up((L1.tile_bytes + kp_nhvx - 1u) / kp_nhvx, 128) / 128);
            } else {
                kp1.u.rows.total_rows = M; kp1.u.rows.rs_top = k_blk * 4u; kp1.u.rows.rs_extra = width * 4u;
                kp1.u.rows.rs_score = n_blocks * 4u; kp1.u.rows.rs_dst = n_kv * 2u; kp1.u.rows.mask_nb1 = n_kv * 2u;
                const uint32_t d[5] = { M, 1u, M, 1u, 1u };
                for (int k = 0; k < 5; ++k) {
                    struct fastdiv_values fd = init_fastdiv_values(d[k]);
                    kp1.u.rows.m.dec.mp[k] = fd.mp; kp1.u.rows.m.dec.l[k] = (uint8_t) fd.l; kp1.u.rows.m.dec.ne[k] = (uint16_t) d[k];
                }
            }

            struct htp_tensor t_mask  = { .data = (uint64_t) (uintptr_t) mask_buf };
            struct htp_tensor t_cells = { .data = (uint64_t) (uintptr_t) top_cells };
            struct htp_tensor t_topk  = { .data = (uint64_t) (uintptr_t) top_blk };
            struct htp_tensor t_score = { .data = (uint64_t) (uintptr_t) score_buf };
            struct htp_tensor t_blk   = { .data = (uint64_t) (uintptr_t) blk_cells };
            struct htp_tensor t_pick  = { .data = (uint64_t) (uintptr_t) pick_buf };
            struct htp_tensor t_dst   = { .data = (uint64_t) (uintptr_t) dst_buf };

            struct htp_context hctx;
            memset(&hctx, 0, sizeof(hctx));
            hctx.vtcm_base = vtcm_base; hctx.vtcm_size = 4u * 1024u * 1024u;
            hctx.n_hvx = force_picks ? 1u : 4u; hctx.n_hvx_div = init_fastdiv_values(hctx.n_hvx); hctx.mdev.count = 1u;

            struct htp_ops_context octx0, octx1;
            memset(&octx0, 0, sizeof(octx0));
            octx0.ctx = &hctx; octx0.src[0] = &t_mask; octx0.src[1] = &t_cells; octx0.dst = &t_dst;
            memcpy(octx0.kernel_params, &kp0, sizeof(kp0));

            memset(&octx1, 0, sizeof(octx1));
            octx1.ctx = &hctx; octx1.src[0] = &t_mask; octx1.src[1] = &t_topk; octx1.src[2] = &t_score;
            octx1.src[3] = &t_blk; octx1.src[4] = &t_pick; octx1.dst = &t_dst;
            memcpy(octx1.kernel_params, &kp1, sizeof(kp1));

            // Warmup once on first case (instruction cache)
            if (ki == 0 && mi == 0) {
                op_top_k_mask(&octx0);
                op_top_k_mask(&octx1);
            }

            const volatile int iters = 1;
            uint64_t t0 = hexagon_sim_read_pcycles();
            for (int it = 0; it < iters; ++it) op_top_k_mask(&octx0);
            const uint64_t cyc_plain = (hexagon_sim_read_pcycles() - t0) / (uint64_t) iters;

            t0 = hexagon_sim_read_pcycles();
            for (int it = 0; it < iters; ++it) op_top_k_mask(&octx1);
            const uint64_t cyc_fused = (hexagon_sim_read_pcycles() - t0) / (uint64_t) iters;

            printf("BENCH Stage B top_k_mask n_kv=%5u M=%u (%s): plain_mask_only=%llu cyc  fused_block_pick=%llu cyc\n",
                   (unsigned) n_kv, (unsigned) M, force_picks ? "PICKS" : "ROWS ",
                   (unsigned long long) cyc_plain, (unsigned long long) cyc_fused);
            fflush(stdout);

            free(mask_buf); free(top_blk); free(top_cells); free(score_buf); free(blk_cells); free(pick_buf); free(dst_buf);
        }
    }
}

#else

#include <hexagon_standalone.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "sim-stubs.h"

void work_queue_run(struct work_queue * q, work_queue_func_t fn, void * data, unsigned int n_workers) {
    (void) q;
    struct dma_queue_s dq = { 0 };
    struct htp_thread_trace tr = { 0 };
    htp_thread_t th = { .dma_q = &dq, .trace = &tr };
    for (unsigned int ith = 0; ith < n_workers; ++ith) {
        fn(&th, n_workers, ith, data);
    }
}

int  test_stage_a_parity(uint8_t * vtcm_base);
void test_stage_a_bench(uint8_t * vtcm_base);
int  test_stage_b_parity(uint8_t * vtcm_base);
void test_stage_b_bench(uint8_t * vtcm_base);

int main(int argc, char ** argv) {
    bool bench_only = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--bench-only") == 0) {
            bench_only = true;
        }
    }

    SIM_ACQUIRE_HVX;
    SIM_SET_HVX_DOUBLE_MODE;
    const uint64_t vtcm_pa = ((uint64_t) __rdcfg(__vtcm_base)) << 16;
    const uint32_t vtcm_va = (uint32_t) vtcm_pa;
    add_translation_extended(1, (void *) (uintptr_t) vtcm_va, vtcm_pa, PAGE_4M, 7, 6, 0, 0, 3);
    uint8_t * vtcm_base = (uint8_t *) (uintptr_t) vtcm_va;

    if (bench_only) {
        test_stage_a_bench(vtcm_base);
        test_stage_b_bench(vtcm_base);
        printf("test-qsa-argsort-topk-sim: BENCH_PASS\n");
        return 0;
    }

    int fails = 0;
    fails += test_stage_a_parity(vtcm_base);
    fails += test_stage_b_parity(vtcm_base);
    printf("\ntest-qsa-argsort-topk-sim: %s (%d failure(s))\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}

#endif
