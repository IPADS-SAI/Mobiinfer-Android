#ifndef HTP_MM_DISPATCH_H
#define HTP_MM_DISPATCH_H

// Pure decision logic for the dense (MUL_MAT / MUL_MAT+ADD) narrow-batch dispatch.
//
// Kept header-only and dependency-free so it can be unit tested on the development host
// (see tests/test-hexagon-mm-dispatch.cpp) instead of only on the DSP.
//
// Why a rule is needed at all
// ---------------------------
// The two dense kernels scale differently with the number of activation rows m:
//   - HVX tiled dots the quantised weight tiles straight from DDR: DDR-bound for m <= 3
//     (a wide q6_K GEMV reaches ~70 of the ~72.5 GB/s peak) and instruction throughput
//     bound from m = 4 up (a 2048->8192 q4_K GEMV runs at ~43 GB/s).
//   - HMX first dequantises every weight tile to f16 in VTCM before the tensor core reads
//     it, so its cost is nearly flat in m for thin batches: the 444.7 MB q6_K vocab
//     projection costs ~9.5 ms at m = 5 and ~10.3 ms at m = 18 (an effective ~47 GB/s).
// The crossover is where the HVX instruction cost (linear in m) meets that flat HMX cost.
// Measured on SM8850 / Hexagon v81 with 8 HVX threads, same binary,
// GGML_HEXAGON_MM_SELECT=2 (HMX for m >= 5) vs =1 (always HVX):
//   2048x248144 q6_K : m=5 HMX 9540 us vs HVX 8316 us (-12.8%); m=6 is a tie;
//                      m=18 HMX 10269 us vs HVX 28157 us (HVX 2.7x worse: keep HMX)
//   2048x8192   q6_K : m=5 HMX  325 us vs HVX  288 us (-11.5%)
// The HVX term scales as 1/n_hvx while the HMX term does not, so the crossover follows the
// number of HVX threads: m* ~= 6 * n_hvx / 8. One row of margin is taken because m = 6 is
// already a tie on 8 HVX threads.
//
// Second condition: HVX row-tile parallelism. The HVX dense kernel hands whole 32-row
// weight tiles to threads, so with one tile per thread the DMA pipeline collapses and HMX
// wins even for a wide-but-thin GEMV (2048x32 at m = 5: HMX 9.4 us vs HVX 22.1 us).
// For general quants (q6_K / q4_0 / q8_0 / q3_K / ...), the rule therefore requires
// >= 2 row tiles per HVX thread (N >= 64 * n_hvx).
//
// Quant-aware exception for Q2_K:
// -------------------------------
// On SM8850 / Hexagon v81 (8 HVX threads), HMX dequantises 2-bit Q2_K weight tiles to
// f16 in VTCM (8x expansion) at only ~16.4 GB/s, whereas HVX tiled_vec_dot_q2_k_32x2
// streams compressed 2-bit tiles at ~49.2 GB/s (~3x faster). As a result:
//   - Q2_K prefers HVX up to m <= min(n_hvx, 8) (m <= 8 on 8-HVX v81, m <= 6 on 6-HVX v79),
//     covering speculative decode batches (e.g. DFlash2 n_max=5..7 -> m=6..8) while leaving
//     wide prefill (m >= 16) on HMX.
//   - Q2_K only requires >= 1 row tile per HVX thread (n_row_tiles >= n_hvx, N >= 256 on
//     8-HVX v81) so every HVX thread stays active (covering HC_DOWN 8192->256, HC_UP
//     256->8192, and SHARED_EXP) while tiny N < 32 * n_hvx projections stay on HMX.

// Smallest number of activation rows that the HMX dense path accepts (HTP_MM_HMX_MIN_NROWS).
// Dense MUL_MAT with m <= 4 already goes HVX without any rule, so this is also the lower
// bound of "rows the rule can affect".
#define HTP_MM_DISPATCH_HMX_MIN_NROWS 4

// Rows per weight tile in the hexagon-tiled layout (HTP_TENSOR_TILE_N_ROWS).
#define HTP_MM_DISPATCH_TILE_N_ROWS 32

// GGML_TYPE_Q2_K / HTP_TYPE_Q2_K numeric ID (static_asserted in htp-kparams.cpp so this
// header remains dependency-free for host unit tests).
#define HTP_MM_DISPATCH_TYPE_Q2_K 10

// Upper clamp for explicit GGML_HEXAGON_MM_DENSE_Q2K_HVX_MAX_ROWS sweeps.
#define HTP_MM_DISPATCH_Q2K_ENV_MAX_CAP 16

// Largest m for which the dense HVX path should be tried before HMX (generic/non-Q2_K rule).
//
// n_hvx         : HVX-capable threads reported by the DSP (hwinfo)
// env_override  : -1 = derive from n_hvx, 0 = never prefer HVX, >0 = explicit value
//
// Returns a value in [HTP_MM_DISPATCH_HMX_MIN_NROWS, 8]; m <= 4 is HVX anyway, so returning
// 4 is equivalent to "rule inactive". Clamping to the minimum is deliberate: on devices with
// fewer HVX threads than the 8 that were measured, the predicted crossover is <= 4 and the
// rule must stay out of the way until a measurement says otherwise (the env override exists
// exactly for that measurement).
static inline int htp_mm_dispatch_dense_hvx_max_rows(int n_hvx, int env_override) {
    if (env_override >= 0) {
        int max_rows = env_override;
        if (max_rows > 8) {
            max_rows = 8;
        }
        return max_rows < HTP_MM_DISPATCH_HMX_MIN_NROWS ? HTP_MM_DISPATCH_HMX_MIN_NROWS : max_rows;
    }
    if (n_hvx <= 0) {
        return HTP_MM_DISPATCH_HMX_MIN_NROWS;  // no HVX threads: never prefer HVX
    }
    const int crossover = (6 * n_hvx) / 8;     // 8 HVX threads -> 6
    const int max_rows  = crossover - 1;       // margin: m = 6 is a tie on 8 HVX threads
    if (max_rows < HTP_MM_DISPATCH_HMX_MIN_NROWS) {
        return HTP_MM_DISPATCH_HMX_MIN_NROWS;
    }
    return max_rows > 8 ? 8 : max_rows;
}

// Quant-aware max m for dense HVX-first dispatch.
//
// Precedence:
//   1. q2k_env_override >= 0 when wtype == HTP_MM_DISPATCH_TYPE_Q2_K
//      (GGML_HEXAGON_MM_DENSE_Q2K_HVX_MAX_ROWS: 0 = disable Q2_K rule, >0 = explicit cap up to 16)
//   2. env_override >= 0 (GGML_HEXAGON_MM_DENSE_HVX_MAX_ROWS: overrides all weight types for A/B)
//   3. Auto default: Q2_K uses clamp(n_hvx, 4, 8) (8 on 8-HVX v81, 6 on 6-HVX v79);
//      all other weight types use htp_mm_dispatch_dense_hvx_max_rows(n_hvx, -1).
static inline int htp_mm_dispatch_dense_hvx_max_rows_for_type(
    int n_hvx, int wtype, int env_override, int q2k_env_override
) {
    if (wtype == HTP_MM_DISPATCH_TYPE_Q2_K && q2k_env_override >= 0) {
        int max_rows = q2k_env_override;
        if (max_rows > HTP_MM_DISPATCH_Q2K_ENV_MAX_CAP) {
            max_rows = HTP_MM_DISPATCH_Q2K_ENV_MAX_CAP;
        }
        return max_rows < HTP_MM_DISPATCH_HMX_MIN_NROWS ? HTP_MM_DISPATCH_HMX_MIN_NROWS : max_rows;
    }
    if (env_override >= 0) {
        return htp_mm_dispatch_dense_hvx_max_rows(n_hvx, env_override);
    }
    if (wtype == HTP_MM_DISPATCH_TYPE_Q2_K) {
        if (n_hvx <= 0) {
            return HTP_MM_DISPATCH_HMX_MIN_NROWS;
        }
        int max_rows = n_hvx;                  // 8 HVX -> 8, 6 HVX -> 6, <=4 HVX -> 4
        if (max_rows < HTP_MM_DISPATCH_HMX_MIN_NROWS) {
            return HTP_MM_DISPATCH_HMX_MIN_NROWS;
        }
        return max_rows > 8 ? 8 : max_rows;
    }
    return htp_mm_dispatch_dense_hvx_max_rows(n_hvx, -1);
}

// Minimum number of 32-row weight tiles required to prefer dense HVX over HMX.
static inline int htp_mm_dispatch_dense_hvx_min_row_tiles_for_type(int n_hvx, int wtype) {
    if (wtype == HTP_MM_DISPATCH_TYPE_Q2_K) {
        return n_hvx;      // N >= 32 * n_hvx (256 on 8-HVX v81)
    }
    return 2 * n_hvx;      // N >= 64 * n_hvx (512 on 8-HVX v81)
}

// Quant-aware predicate: should the dense HVX path be attempted (and, if it fits VTCM,
// preferred over HMX) for a MUL_MAT / MUL_MAT+ADD / MUL_MAT_NX op?
//
// wtype        : ggml_type / htp_data_type of src0 weight tensor (-1 = generic/non-Q2_K)
// m            : activation rows (src1->ne[1] collapsed, i.e. n_tokens of the batch)
// n_row_tiles  : weight row tiles = ceil(N / 32), N = src0->ne[1]
static inline bool htp_mm_dispatch_dense_prefer_hvx_for_type(
    int n_hvx, int wtype, int env_override, int q2k_env_override, int m, int n_row_tiles
) {
    if (n_hvx <= 0) {
        return false;
    }
    if (m > htp_mm_dispatch_dense_hvx_max_rows_for_type(n_hvx, wtype, env_override, q2k_env_override)) {
        return false;
    }
    return n_row_tiles >= htp_mm_dispatch_dense_hvx_min_row_tiles_for_type(n_hvx, wtype);
}

// Backward-compatible untyped predicate (generic / non-Q2_K thresholds).
static inline bool htp_mm_dispatch_dense_prefer_hvx(int n_hvx, int env_override, int m, int n_row_tiles) {
    return htp_mm_dispatch_dense_prefer_hvx_for_type(n_hvx, -1, env_override, -1, m, n_row_tiles);
}

#endif  // HTP_MM_DISPATCH_H
