// Host-side unit test for the dense narrow-batch dispatch rule (ggml-hexagon).
//
//   g++ -std=c++11 -O2 -I ggml/src/ggml-hexagon tests/test-hexagon-mm-dispatch.cpp -o /tmp/t && /tmp/t
//
// The rule only selects between two already-tested kernels (HVX tiled 32x1/32x2 vs HMX 2D),
// so the whole risk surface is the decision itself -- which is why it is factored into
// htp-mm-dispatch.h and tested here on the development host instead of only on the DSP.
// The expected values encode the two on-device calibrations:
//   * vivo V2546A, Hexagon v81, hwinfo threads 10 / hvx 8 -> crossover m* = 6, rule fires at m = 5
//     (measured -12.8% on the 2048x248144 q6_K vocab projection at m = 5)
//   * OnePlus 13 / P0110 class, Hexagon v79, hwinfo threads 8 / hvx 6 -> crossover m* <= 4,
//     rule must stay inactive (measured neutral: vocab m=5 -0.16%, audit ABBA 3+3)

#include "htp-mm-dispatch.h"

#include <cstdio>
#include <cstdlib>

static int g_failures = 0;

#define CHECK_EQ(expr, want) do {                                                    \
        const int got_ = (expr);                                                     \
        if (got_ != (want)) {                                                        \
            std::printf("FAIL %s:%d  %s = %d, want %d\n", __FILE__, __LINE__,        \
                        #expr, got_, (int) (want));                                  \
            g_failures++;                                                            \
        }                                                                            \
    } while (0)

#define CHECK_TRUE(expr) do {                                                        \
        if (!(expr)) {                                                               \
            std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #expr);              \
            g_failures++;                                                            \
        }                                                                            \
    } while (0)

int main() {
    // --- derived crossover ---------------------------------------------------------------
    // vivo v81 (hvx 8): measured crossover 6, one row of margin -> 5
    CHECK_EQ(htp_mm_dispatch_dense_hvx_max_rows(8, -1), 5);
    // v79 with 6 HVX threads (P0110 / OnePlus 13 class): crossover 4 -> rule inactive
    CHECK_EQ(htp_mm_dispatch_dense_hvx_max_rows(6, -1), 4);
    // fewer HVX threads than that must not enable the rule either
    CHECK_EQ(htp_mm_dispatch_dense_hvx_max_rows(4, -1), 4);
    CHECK_EQ(htp_mm_dispatch_dense_hvx_max_rows(2, -1), 4);
    CHECK_EQ(htp_mm_dispatch_dense_hvx_max_rows(0, -1), 4);
    // more HVX threads: the crossover may only grow, and it stays below the HMX hard-win zone
    CHECK_EQ(htp_mm_dispatch_dense_hvx_max_rows(10, -1), 6);
    CHECK_EQ(htp_mm_dispatch_dense_hvx_max_rows(12, -1), 8);
    CHECK_EQ(htp_mm_dispatch_dense_hvx_max_rows(16, -1), 8);  // clamped
    CHECK_EQ(htp_mm_dispatch_dense_hvx_max_rows(64, -1), 8);  // clamped

    // monotone in n_hvx and always inside [HMX_MIN_NROWS, 8]
    int prev = 0;
    for (int n_hvx = 1; n_hvx <= 32; n_hvx++) {
        const int mr = htp_mm_dispatch_dense_hvx_max_rows(n_hvx, -1);
        CHECK_TRUE(mr >= HTP_MM_DISPATCH_HMX_MIN_NROWS && mr <= 8);
        CHECK_TRUE(mr >= prev);
        prev = mr;
    }

    // --- env override (measurement knob) -------------------------------------------------
    CHECK_EQ(htp_mm_dispatch_dense_hvx_max_rows(8, 0), 4);  // 0 = rule off (m<=4 is HVX anyway)
    CHECK_EQ(htp_mm_dispatch_dense_hvx_max_rows(8, 5), 5);
    CHECK_EQ(htp_mm_dispatch_dense_hvx_max_rows(6, 5), 5);  // lets the v79 arm sweep the crossover
    CHECK_EQ(htp_mm_dispatch_dense_hvx_max_rows(6, 8), 8);
    CHECK_EQ(htp_mm_dispatch_dense_hvx_max_rows(6, 12), 8); // clamped
    CHECK_EQ(htp_mm_dispatch_dense_hvx_max_rows(6, 3), 4);  // clamped up
    CHECK_EQ(htp_mm_dispatch_dense_hvx_max_rows(6, -2), 4); // any negative = derive

    // --- full predicate ------------------------------------------------------------------
    // vivo v81, wide weights, N = 248144 -> 7755 row tiles
    CHECK_TRUE (htp_mm_dispatch_dense_prefer_hvx(8, -1, 5, 7755));  // the measured win
    CHECK_TRUE (!htp_mm_dispatch_dense_prefer_hvx(8, -1, 6, 7755)); // tie at m=6 -> keep HMX
    CHECK_TRUE (!htp_mm_dispatch_dense_prefer_hvx(8, -1, 18, 7755));// HVX 2.7x worse
    // N = 512 -> 16 tiles, exactly the 2-tile-per-thread boundary for 8 HVX threads
    CHECK_TRUE (htp_mm_dispatch_dense_prefer_hvx(8, -1, 5, 16));
    CHECK_TRUE (!htp_mm_dispatch_dense_prefer_hvx(8, -1, 5, 15));   // N = 480: pipeline collapses
    CHECK_TRUE (!htp_mm_dispatch_dense_prefer_hvx(8, -1, 5, 1));    // N = 32: HMX wins
    // v79 / P0110 (hvx 6): default must be a no-op, env=5 must switch it on for measurement
    CHECK_TRUE (!htp_mm_dispatch_dense_prefer_hvx(6, -1, 5, 7755));
    CHECK_TRUE (htp_mm_dispatch_dense_prefer_hvx(6, 5, 5, 7755));
    CHECK_TRUE (!htp_mm_dispatch_dense_prefer_hvx(6, 5, 5, 11));    // < 2*6=12 tiles: still HMX
    CHECK_TRUE (htp_mm_dispatch_dense_prefer_hvx(6, 5, 5, 12));
    CHECK_TRUE (!htp_mm_dispatch_dense_prefer_hvx(6, 5, 6, 7755));  // m above the override

    // --- quant-aware Q2_K vs non-Q2_K rules ----------------------------------------------
    constexpr int kTypeQ4_0 = 2;
    constexpr int kTypeQ8_0 = 8;
    constexpr int kTypeQ2_K = HTP_MM_DISPATCH_TYPE_Q2_K; // 10
    constexpr int kTypeQ3_K = 11;
    constexpr int kTypeQ6_K = 14;

    // Q2_K derived max_rows scales with n_hvx and clamps to [4, 8]
    CHECK_EQ(htp_mm_dispatch_dense_hvx_max_rows_for_type(8,  kTypeQ2_K, -1, -1), 8);
    CHECK_EQ(htp_mm_dispatch_dense_hvx_max_rows_for_type(6,  kTypeQ2_K, -1, -1), 6);
    CHECK_EQ(htp_mm_dispatch_dense_hvx_max_rows_for_type(5,  kTypeQ2_K, -1, -1), 5);
    CHECK_EQ(htp_mm_dispatch_dense_hvx_max_rows_for_type(4,  kTypeQ2_K, -1, -1), 4);
    CHECK_EQ(htp_mm_dispatch_dense_hvx_max_rows_for_type(0,  kTypeQ2_K, -1, -1), 4);
    CHECK_EQ(htp_mm_dispatch_dense_hvx_max_rows_for_type(16, kTypeQ2_K, -1, -1), 8); // clamped

    prev = 0;
    for (int n_hvx = 1; n_hvx <= 32; n_hvx++) {
        const int mr = htp_mm_dispatch_dense_hvx_max_rows_for_type(n_hvx, kTypeQ2_K, -1, -1);
        CHECK_TRUE(mr >= HTP_MM_DISPATCH_HMX_MIN_NROWS && mr <= 8);
        CHECK_TRUE(mr >= prev);
        prev = mr;
    }

    // Non-Q2_K types preserve the exact original thresholds (v81 -> 5, v79 -> 4)
    const int other_types[] = { kTypeQ4_0, kTypeQ8_0, kTypeQ3_K, kTypeQ6_K };
    for (int wt : other_types) {
        CHECK_EQ(htp_mm_dispatch_dense_hvx_max_rows_for_type(8, wt, -1, -1), 5);
        CHECK_EQ(htp_mm_dispatch_dense_hvx_max_rows_for_type(6, wt, -1, -1), 4);
        CHECK_EQ(htp_mm_dispatch_dense_hvx_min_row_tiles_for_type(8, wt), 16);
        CHECK_EQ(htp_mm_dispatch_dense_hvx_min_row_tiles_for_type(6, wt), 12);
    }
    CHECK_EQ(htp_mm_dispatch_dense_hvx_min_row_tiles_for_type(8, kTypeQ2_K), 8);  // N >= 256
    CHECK_EQ(htp_mm_dispatch_dense_hvx_min_row_tiles_for_type(6, kTypeQ2_K), 6);  // N >= 192

    // Qwen4-35B-A3B v81 (8 HVX) decode shapes:
    //   HC_DOWN 8192->256 (8 row tiles), HC_UP 256->8192 (256 row tiles),
    //   SHARED_EXP 2048->512/2048 (16/64 row tiles)
    for (int m = 5; m <= 8; ++m) {
        CHECK_TRUE (htp_mm_dispatch_dense_prefer_hvx_for_type(8, kTypeQ2_K, -1, -1, m, 8));   // HC_DOWN N=256
        CHECK_TRUE (htp_mm_dispatch_dense_prefer_hvx_for_type(8, kTypeQ2_K, -1, -1, m, 16));  // SHARED_EXP N=512
        CHECK_TRUE (htp_mm_dispatch_dense_prefer_hvx_for_type(8, kTypeQ2_K, -1, -1, m, 64));  // SHARED_EXP N=2048
        CHECK_TRUE (htp_mm_dispatch_dense_prefer_hvx_for_type(8, kTypeQ2_K, -1, -1, m, 256)); // HC_UP N=8192
        CHECK_TRUE (!htp_mm_dispatch_dense_prefer_hvx_for_type(8, kTypeQ2_K, -1, -1, m, 7));  // N=224 < 256: HMX
        CHECK_TRUE (!htp_mm_dispatch_dense_prefer_hvx_for_type(8, kTypeQ2_K, -1, -1, m, 1));  // N=32: HMX
    }
    // Prefill / above cap: Q2_K stays HMX
    CHECK_TRUE (!htp_mm_dispatch_dense_prefer_hvx_for_type(8, kTypeQ2_K, -1, -1, 9,  256));
    CHECK_TRUE (!htp_mm_dispatch_dense_prefer_hvx_for_type(8, kTypeQ2_K, -1, -1, 16, 256));
    CHECK_TRUE (!htp_mm_dispatch_dense_prefer_hvx_for_type(8, kTypeQ2_K, -1, -1, 64, 8));

    // Q4_0 default thresholds stay intact at m=6..7 (output.weight, QKVZ/O)
    CHECK_TRUE (htp_mm_dispatch_dense_prefer_hvx_for_type(8, kTypeQ4_0, -1, -1, 5, 7760));
    CHECK_TRUE (!htp_mm_dispatch_dense_prefer_hvx_for_type(8, kTypeQ4_0, -1, -1, 5, 8));    // N=256 < 512
    CHECK_TRUE (!htp_mm_dispatch_dense_prefer_hvx_for_type(8, kTypeQ4_0, -1, -1, 6, 7760));
    CHECK_TRUE (!htp_mm_dispatch_dense_prefer_hvx_for_type(8, kTypeQ4_0, -1, -1, 7, 7760));

    // Env override precedence for clean A/B on vivo:
    // 1. GGML_HEXAGON_MM_DENSE_Q2K_HVX_MAX_ROWS=0 disables Q2_K only (Q4_0 untouched)
    CHECK_TRUE (!htp_mm_dispatch_dense_prefer_hvx_for_type(8, kTypeQ2_K, -1, 0, 5, 256));
    CHECK_TRUE (!htp_mm_dispatch_dense_prefer_hvx_for_type(8, kTypeQ2_K, -1, 0, 7, 8));
    CHECK_TRUE (htp_mm_dispatch_dense_prefer_hvx_for_type(8,  kTypeQ4_0, -1, 0, 5, 7760));
    // 2. GGML_HEXAGON_MM_DENSE_HVX_MAX_ROWS=0 overrides everything (both Q4_0 and Q2_K off)
    CHECK_TRUE (!htp_mm_dispatch_dense_prefer_hvx_for_type(8, kTypeQ2_K, 0, -1, 5, 256));
    CHECK_TRUE (!htp_mm_dispatch_dense_prefer_hvx_for_type(8, kTypeQ2_K, 0, -1, 7, 8));
    CHECK_TRUE (!htp_mm_dispatch_dense_prefer_hvx_for_type(8, kTypeQ4_0, 0, -1, 5, 7760));
    // 3. GGML_HEXAGON_MM_DENSE_HVX_MAX_ROWS=7 sweeps Q4_0 + Q2_K together
    CHECK_TRUE (htp_mm_dispatch_dense_prefer_hvx_for_type(8, kTypeQ4_0, 7, -1, 7, 7760));
    CHECK_TRUE (htp_mm_dispatch_dense_prefer_hvx_for_type(8, kTypeQ2_K, 7, -1, 7, 8));
    CHECK_TRUE (!htp_mm_dispatch_dense_prefer_hvx_for_type(8, kTypeQ2_K, 7, -1, 8, 8));
    // 4. Q2_K-specific override wins over global override for Q2_K only
    CHECK_TRUE (htp_mm_dispatch_dense_prefer_hvx_for_type(8, kTypeQ2_K, 0, 8, 8, 8));
    CHECK_TRUE (!htp_mm_dispatch_dense_prefer_hvx_for_type(8, kTypeQ4_0, 0, 8, 5, 7760));
    CHECK_EQ(htp_mm_dispatch_dense_hvx_max_rows_for_type(8, kTypeQ2_K, -1, 12), 12);
    CHECK_EQ(htp_mm_dispatch_dense_hvx_max_rows_for_type(8, kTypeQ2_K, -1, 20), HTP_MM_DISPATCH_Q2K_ENV_MAX_CAP);
    CHECK_EQ(htp_mm_dispatch_dense_hvx_max_rows_for_type(8, kTypeQ2_K, -1, 2),  HTP_MM_DISPATCH_HMX_MIN_NROWS);
    // 5. v79 (6 HVX): Q2_K active up to m=6 for N>=192, inactive at m=7; 0 HVX always false
    CHECK_TRUE (htp_mm_dispatch_dense_prefer_hvx_for_type(6, kTypeQ2_K, -1, -1, 6, 6));
    CHECK_TRUE (!htp_mm_dispatch_dense_prefer_hvx_for_type(6, kTypeQ2_K, -1, -1, 6, 5));
    CHECK_TRUE (!htp_mm_dispatch_dense_prefer_hvx_for_type(6, kTypeQ2_K, -1, -1, 7, 256));
    CHECK_TRUE (!htp_mm_dispatch_dense_prefer_hvx_for_type(0, kTypeQ2_K, -1, -1, 4, 256));

    if (g_failures) {
        std::printf("%d check(s) FAILED\n", g_failures);
        return EXIT_FAILURE;
    }
    std::printf("test-hexagon-mm-dispatch: all checks passed\n");
    return EXIT_SUCCESS;
}
