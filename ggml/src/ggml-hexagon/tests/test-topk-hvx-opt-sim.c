// Multi-arch Hexagon simulator (v73 / v79 / v81 / v85) bit-exact parity & cycle benchmark for
// optimized HVX TOP_K threshold select (top_k_hvx_threshold_desc & top_k_hvx_threshold_keys_desc)
// in argsort-ops.c:
//   - Direct path (keys16 packed into indices scratch, 64-lane uint16 search for bit >= 16)
//   - Tiled / scratchless path (keys16_opt == NULL)
//   - Realistic QSA score distributions with -INF causal tails (N = 1057, 3072, 8192, 15360, 16640, 32768)
//   - Edge cases: narrow range [1.0, 1.0001] (forces bit < 16 fallback), all-equal ties,
//     >64 ties at exact threshold (resume path), NaN, -INF, +INF, -0.0f/+0.0f tie-breaking.
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <hexagon_sim_timer.h>

#include "sim-stubs.h"
#include "argsort-ops.c"

static uint32_t g_rng = 0x7A5E91C3u;
static inline uint32_t next_u32(void) {
    g_rng = g_rng * 1664525u + 1013904223u;
    return g_rng;
}
static inline float next_f32(float lo, float hi) {
    return lo + (hi - lo) * ((float)(next_u32() & 0x00FFFFFFu) / (float)0x01000000u);
}

static uint32_t ref_f32_to_key(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    if (u == 0x80000000u) u = 0u;
    if ((u & 0x7fffffffu) > 0x7f800000u) return 1u;
    uint32_t mask = (uint32_t)(((int32_t)u) >> 31) | 0x80000000u;
    return u ^ mask;
}

typedef struct {
    uint32_t key;
    int32_t  idx;
} ref_pair_t;

static int cmp_ref_pair_desc(const void * a, const void * b) {
    const ref_pair_t * pa = (const ref_pair_t *)a;
    const ref_pair_t * pb = (const ref_pair_t *)b;
    if (pa->key != pb->key) return (pa->key > pb->key) ? -1 : 1;
    return (pa->idx < pb->idx) ? -1 : ((pa->idx > pb->idx) ? 1 : 0);
}

static int cmp_i32_asc(const void * a, const void * b) {
    int32_t ia = *(const int32_t *)a;
    int32_t ib = *(const int32_t *)b;
    return (ia < ib) ? -1 : ((ia > ib) ? 1 : 0);
}

#define MAX_N 32768

static float      g_orig[MAX_N + 64] __attribute__((aligned(128)));
static float      g_vals[MAX_N + 64] __attribute__((aligned(128)));
static int32_t    g_idxs[MAX_N + 64] __attribute__((aligned(128)));
static uint8_t  g_seen[MAX_N];
static uint32_t g_ref_keys[MAX_N];

// Exact O(N) verifier: mathematically equivalent to full descending sort + smallest-index tie-break,
// without paying O(N log N) qsort callback cost inside hexagon-sim --timing.
static int verify_case(const char * name, uint32_t n, uint32_t k, bool use_k16, uint64_t * out_pcyc) {
    for (uint32_t i = 0; i < n; ++i) {
        g_ref_keys[i] = ref_f32_to_key(g_orig[i]);
        g_seen[i] = 0u;
    }

    memcpy(g_vals, g_orig, n * sizeof(float));
    memset(g_idxs, 0xA5, (n + 32) * sizeof(int32_t));

    uint64_t t0 = hexagon_sim_read_pcycles();
    if (use_k16) {
        top_k_hvx_threshold_desc(g_vals, g_idxs, n, k);
    } else {
        uint32_t min_k = 0u, max_k = 0u;
        top_k_f32_to_key_u32_buf(g_vals, NULL, n, &min_k, &max_k);
        top_k_hvx_threshold_keys_desc((uint32_t *)g_vals, g_idxs, NULL, n, k, min_k, max_k);
    }
    uint64_t t1 = hexagon_sim_read_pcycles();
    if (out_pcyc) *out_pcyc = t1 - t0;

    int diffs = 0;
    uint32_t min_sel_key = 0xffffffffu;
    for (uint32_t i = 0; i < k; ++i) {
        const int32_t idx = g_idxs[i];
        if (idx < 0 || (uint32_t)idx >= n) {
            if (diffs < 4) printf("  OOB [%s] pos=%u idx=%ld\n", name, (unsigned)i, (long)idx);
            diffs++;
            continue;
        }
        if (g_seen[idx]) {
            if (diffs < 4) printf("  DUP [%s] pos=%u idx=%ld\n", name, (unsigned)i, (long)idx);
            diffs++;
            continue;
        }
        g_seen[idx] = 1u;
        if (g_ref_keys[idx] < min_sel_key) min_sel_key = g_ref_keys[idx];
    }

    uint32_t max_unsel_key = 0u;
    for (uint32_t i = 0; i < n; ++i) {
        if (!g_seen[i] && g_ref_keys[i] > max_unsel_key) {
            max_unsel_key = g_ref_keys[i];
        }
    }
    if (min_sel_key < max_unsel_key) {
        printf("  ORDER [%s] min_sel=0x%08lx < max_unsel=0x%08lx\n",
               name, (unsigned long)min_sel_key, (unsigned long)max_unsel_key);
        diffs++;
    } else if (min_sel_key == max_unsel_key) {
        // Exact smallest-index tie-break check: max selected idx at threshold < min unselected idx at threshold.
        uint32_t max_sel_tie_idx   = 0u;
        uint32_t min_unsel_tie_idx = n;
        for (uint32_t i = 0; i < n; ++i) {
            if (g_ref_keys[i] == min_sel_key) {
                if (g_seen[i]) {
                    if (i > max_sel_tie_idx) max_sel_tie_idx = i;
                } else {
                    if (i < min_unsel_tie_idx) min_unsel_tie_idx = i;
                }
            }
        }
        if (max_sel_tie_idx >= min_unsel_tie_idx) {
            printf("  TIEBREAK [%s] max_sel_tie=%u >= min_unsel_tie=%u\n",
                   name, (unsigned)max_sel_tie_idx, (unsigned)min_unsel_tie_idx);
            diffs++;
        }
    }
    printf("  %-30s N=%5u K=%4u k16=%d | pcyc=%6llu | diffs=%d\n",
           name, (unsigned)n, (unsigned)k, (int)use_k16, (unsigned long long)(t1 - t0), diffs);
    return diffs;
}

static void fill_qsa(uint32_t n, uint32_t active) {
    for (uint32_t i = 0; i < n; ++i) {
        g_orig[i] = (i < active) ? next_f32(-6.0f, 10.0f) : -INFINITY;
    }
}

int main(void) {
    int fails = 0;

    // 1. Realistic QSA causal-masked shapes (both k16 direct and NULL tiled paths)
    fill_qsa(1057, 900);
    fails += verify_case("qsa_unaligned_1057", 1057, 65, true, NULL);
    fails += verify_case("qsa_unaligned_1057_nok16", 1057, 65, false, NULL);

    fill_qsa(3072, 2800);
    fails += verify_case("qsa_3072_k2051", 3072, 2051, true, NULL);
    fails += verify_case("qsa_3072_k2051_nok16", 3072, 2051, false, NULL);

    fill_qsa(8192, 7680);
    fails += verify_case("qsa_8192_k2051", 8192, 2051, true, NULL);

    fill_qsa(15360, 14848);
    fails += verify_case("qsa_15360_k2051", 15360, 2051, true, NULL);
    fails += verify_case("qsa_15360_k2051_nok16", 15360, 2051, false, NULL);

    fill_qsa(16640, 16000);
    fails += verify_case("qsa_16640_k2051", 16640, 2051, true, NULL);

    fill_qsa(32768, 32000);
    fails += verify_case("qsa_32768_k2051", 32768, 2051, true, NULL);

    // 2. Narrow range [1.0, 1.0001] -> forces bit < 16 fallback + bracket/general path
    for (uint32_t i = 0; i < 4096; ++i) g_orig[i] = 1.0f + 0.0001f * next_f32(0.0f, 1.0f);
    fails += verify_case("narrow_range_4096", 4096, 512, true, NULL);

    // 3. >64 ties at exact threshold (forces eq_buf[64] overflow + resume_idx scan!)
    for (uint32_t i = 0; i < 4115; ++i) {
        if (i % 13 == 0)      g_orig[i] = 5.0f;
        else if (i % 3 == 0)  g_orig[i] = 2.5f; // >1000 ties right at threshold!
        else                  g_orig[i] = -3.0f;
    }
    fails += verify_case("heavy_ties_4115_resume", 4115, 1000, true, NULL);
    fails += verify_case("heavy_ties_4115_nok16", 4115, 1000, false, NULL);

    // 4. All-equal, all -INF, NaN + -0.0f / +0.0f + +INF mix
    for (uint32_t i = 0; i < 2053; ++i) g_orig[i] = -INFINITY;
    fails += verify_case("all_neg_inf_2053", 2053, 512, true, NULL);

    for (uint32_t i = 0; i < 2053; ++i) {
        uint32_t m = i % 7;
        if (m == 0)      g_orig[i] = NAN;
        else if (m == 1) g_orig[i] = -0.0f;
        else if (m == 2) g_orig[i] = +0.0f;
        else if (m == 3) g_orig[i] = -INFINITY;
        else if (m == 4) g_orig[i] = +INFINITY;
        else             g_orig[i] = next_f32(-1.0f, 1.0f);
    }
    fails += verify_case("nan_inf_signed0_2053", 2053, 600, true, NULL);

    // 5. Dense all-1 mask path (K close to N -> exercises m64 == ~0ull fast path)
    for (uint32_t i = 0; i < 4096; ++i) g_orig[i] = (i < 3800) ? 10.0f : -10.0f;
    fails += verify_case("dense_all1_4096", 4096, 3800, true, NULL);

    // 6. Qwen4 QSA block-4 TOP_K(k=514) shapes at 4K/8K/16K (n_blk = 1024, 2048, 4096)
    fill_qsa(1024, 1024);
    fails += verify_case("qsa_blk4_4k_k514", 1024, 514, true, NULL);
    fill_qsa(2048, 2048);
    fails += verify_case("qsa_blk4_8k_k514", 2048, 514, true, NULL);
    fill_qsa(4096, 4096);
    fails += verify_case("qsa_blk4_16k_k514", 4096, 514, true, NULL);

    // Verify single-row large-k TOP_K keeps n_chunks == 1 (avoids Stage-1/2 bitonic merge).
    {
        const uint32_t qsa_ns[4] = { 1024u, 2048u, 4096u, 16384u };
        for (int i = 0; i < 4; ++i) {
            struct htp_sort_vtcm_layout lay;
            const bool ok = htp_sort_solve_layout(&lay, qsa_ns[i], 1u, 514u, 8u, 4u * 1024u * 1024u, true);
            if (!ok || lay.n_chunks != 1u) {
                printf("FAIL layout n=%u k=514 M=1: ok=%d n_chunks=%u (expected 1)\n",
                       (unsigned) qsa_ns[i], (int) ok, (unsigned) lay.n_chunks);
                fails++;
            }
        }
    }

    if (fails > 0) {
        printf("RESULT: FAIL (%d mismatches)\n", fails);
        return 1;
    }
    printf("RESULT: PASS\n");
    return 0;
}
