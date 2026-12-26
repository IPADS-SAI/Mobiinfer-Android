// 4-arch (v73/v75/v79/v81) Hexagon simulator unit test for Krea 2 Phase 2:
//   1. hvx_hmx_tiles_swiglu_to_f32_col_chunk / hvx_hmx_tiles_swiglu_to_f32_chunk
//      numerical parity vs scalar double reference across:
//      - aligned full tile grids (32x64, 64x160)
//      - odd row count & non-zero start_row (19x96 starting at row 6)
//      - ragged non-32-aligned dst_cols tail (17x77)
//      - extreme clamp values ([-120, -85, -18, 0, +18, +120])
//      - exact 0-ULP parity between row-split and col-split multi-thread partitioning
//   2. htp_mm_hmx_nx_swiglu_layout_build invariants for Krea 2 512^2 & 1024^2
//      on 8 MiB and 12 MiB VTCM budgets (4-slot, 3-slot, 2-slot, overflow).

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <hexagon_sim_timer.h>

#include "dma-queue.h"
#include "hex-utils.h"
#include "hvx-utils.h"
#include "hvx-arith.h"
#include "hvx-reduce.h"
#include "hvx-copy.h"
#include "hvx-sigmoid.h"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "matmul-ops.h"

static const uint8_t kvalues_iq4nl_lut[128] __attribute__((aligned(128))) = {0};
static const uint8_t kvalues_mxfp4_lut[128] __attribute__((aligned(128))) = {0};
static const uint8_t expand_x32_e8m0[128]   __attribute__((aligned(128))) = {0};

#include "hvx-mm-kernels-float.h"
#include "hvx-mm-kernels-tiled.h"
#include "hmx-mm-kernels-tiled.h"

static uint32_t g_rng = 0x51a7c3d9u;
static float rand_range(float lo, float hi) {
    g_rng = g_rng * 1664525u + 1013904223u;
    float u = (float) ((g_rng >> 8) & 0xFFFFFFu) * (1.0f / 16777216.0f);
    return lo + u * (hi - lo);
}

// Pack row-major [n_rows, n_cols] FP16 into HMX output tile layout:
// For each 32x32 tile (r0, c0), row pair (2*r1, 2*r1+1) occupies one 128-byte HVX
// vector with elements interleaved as [row(2*r1)[c], row(2*r1+1)[c]] for c=0..31.
static void pack_hmx_output_tiles(
        __fp16 * dst_tiles,
        const __fp16 * src_rm,
        uint32_t n_rows,
        uint32_t n_cols) {
    const uint32_t n_r_tiles = (n_rows + HTP_MM_HMX_TILE_N_ROWS - 1u) / HTP_MM_HMX_TILE_N_ROWS;
    const uint32_t n_c_tiles = (n_cols + HTP_MM_HMX_TILE_N_COLS - 1u) / HTP_MM_HMX_TILE_N_COLS;
    memset(dst_tiles, 0, (size_t) n_r_tiles * n_c_tiles * HTP_MM_HMX_TILE_N_ELMS * sizeof(__fp16));

    for (uint32_t r = 0; r < n_rows; ++r) {
        const uint32_t r0 = r / HTP_MM_HMX_TILE_N_ROWS;
        const uint32_t r1 = (r % HTP_MM_HMX_TILE_N_ROWS) / 2u;
        const uint32_t parity = r & 1u;
        for (uint32_t c = 0; c < n_cols; ++c) {
            const uint32_t c0 = c / HTP_MM_HMX_TILE_N_COLS;
            const uint32_t c1 = c % HTP_MM_HMX_TILE_N_COLS;
            __fp16 * tile = dst_tiles + ((size_t) r0 * n_c_tiles + c0) * HTP_MM_HMX_TILE_N_ELMS;
            __fp16 * pair = tile + (size_t) r1 * 64u;
            pair[c1 * 2u + parity] = src_rm[(size_t) r * n_cols + c];
        }
    }
}

static float ref_swiglu_f32(float g, float u) {
    double dg = (double) g;
    double du = (double) u;
    double sig = 1.0 / (1.0 + exp(-dg));
    return (float) (dg * sig * du);
}

static int run_swiglu_case(
        const char * label,
        uint32_t total_rows,
        uint32_t start_row,
        uint32_t n_rows,
        uint32_t n_cols,
        uint32_t dst_cols,
        uint32_t dst_stride,
        bool extremes) {
    const uint32_t n_r_tiles = (total_rows + HTP_MM_HMX_TILE_N_ROWS - 1u) / HTP_MM_HMX_TILE_N_ROWS;
    const uint32_t n_c_tiles = (n_cols + HTP_MM_HMX_TILE_N_COLS - 1u) / HTP_MM_HMX_TILE_N_COLS;
    const size_t tile_bytes  = (size_t) n_r_tiles * n_c_tiles * HTP_MM_HMX_TILE_N_ELMS * sizeof(__fp16);

    __fp16 * g_rm = (__fp16 *) calloc((size_t) total_rows * n_cols, sizeof(__fp16));
    __fp16 * u_rm = (__fp16 *) calloc((size_t) total_rows * n_cols, sizeof(__fp16));
    __fp16 * g_tiles = NULL;
    __fp16 * u_tiles = NULL;
    posix_memalign((void **) &g_tiles, 128, tile_bytes);
    posix_memalign((void **) &u_tiles, 128, tile_bytes);

    static const float k_ext[] = { -120.0f, -86.0f, -85.0f, -84.0f, -18.5f, -5.0f, -1.0f, -0.01f, 0.0f, 0.01f, 1.0f, 5.0f, 18.0f, 18.5f, 50.0f, 120.0f };
    for (uint32_t r = 0; r < total_rows; ++r) {
        for (uint32_t c = 0; c < n_cols; ++c) {
            if (extremes) {
                float gv = k_ext[(r * 7u + c) % (sizeof(k_ext) / sizeof(k_ext[0]))];
                float uv = (c & 1u) ? -2.25f : 1.75f;
                g_rm[(size_t) r * n_cols + c] = (__fp16) gv;
                u_rm[(size_t) r * n_cols + c] = (__fp16) uv;
            } else {
                g_rm[(size_t) r * n_cols + c] = (__fp16) rand_range(-8.0f, 8.0f);
                u_rm[(size_t) r * n_cols + c] = (__fp16) rand_range(-4.0f, 4.0f);
            }
        }
    }
    pack_hmx_output_tiles(g_tiles, g_rm, total_rows, n_cols);
    pack_hmx_output_tiles(u_tiles, u_rm, total_rows, n_cols);

    const size_t out_elms = (size_t) n_rows * dst_stride + 16u;
    float * out_row = (float *) malloc(out_elms * sizeof(float));
    float * out_col = (float *) malloc(out_elms * sizeof(float));
    for (size_t i = 0; i < out_elms; ++i) {
        out_row[i] = -9999.0f;
        out_col[i] = -9999.0f;
    }

    // 1. Row-chunk path
    hvx_hmx_tiles_swiglu_to_f32_chunk(out_row, g_tiles, u_tiles, start_row, n_rows, n_cols, dst_stride, dst_cols);

    // 2. Col-split path (split across 2 halves on 32-col tile boundary)
    const uint32_t b_mid = n_c_tiles / 2u;
    if (b_mid > 0u && b_mid < n_c_tiles) {
        const uint32_t c0_len = b_mid * HTP_MM_HMX_TILE_N_COLS;
        const uint32_t c1_len = n_cols - c0_len;
        hvx_hmx_tiles_swiglu_to_f32_col_chunk(
            out_col, g_tiles, u_tiles, start_row, n_rows, c0_len, n_cols, dst_stride, dst_cols);
        if (dst_cols > c0_len) {
            hvx_hmx_tiles_swiglu_to_f32_col_chunk(
                out_col + c0_len,
                g_tiles + (size_t) b_mid * HTP_MM_HMX_TILE_N_ELMS,
                u_tiles + (size_t) b_mid * HTP_MM_HMX_TILE_N_ELMS,
                start_row, n_rows, c1_len, n_cols, dst_stride, dst_cols - c0_len);
        }
    } else {
        hvx_hmx_tiles_swiglu_to_f32_col_chunk(
            out_col, g_tiles, u_tiles, start_row, n_rows, n_cols, n_cols, dst_stride, dst_cols);
    }

    const uint32_t valid_cols = dst_cols < n_cols ? dst_cols : n_cols;
    float max_abs_err = 0.0f;
    float max_rel_err = 0.0f;
    int bit_diffs = 0;
    int non_finite = 0;
    int guard_corrupt = 0;

    for (uint32_t r = 0; r < n_rows; ++r) {
        for (uint32_t c = 0; c < valid_cols; ++c) {
            const float g = (float) g_rm[(size_t) (start_row + r) * n_cols + c];
            const float u = (float) u_rm[(size_t) (start_row + r) * n_cols + c];
            const float ref = ref_swiglu_f32(g, u);
            const float got = out_row[(size_t) r * dst_stride + c];
            const float got_c = out_col[(size_t) r * dst_stride + c];
            if (!isfinite(ref) || !isfinite(got) || !isfinite(got_c)) {
                non_finite++;
                continue;
            }
            if (memcmp(&got, &got_c, sizeof(float)) != 0) {
                bit_diffs++;
            }
            const float ae = fabsf(got - ref);
            const float re = ae / fmaxf(fabsf(ref), 1e-3f);
            if (ae > max_abs_err) max_abs_err = ae;
            if (re > max_rel_err) max_rel_err = re;
        }
        // Verify guard elements past valid_cols were never overwritten.
        for (uint32_t c = valid_cols; c < dst_stride; ++c) {
            if (!(out_row[(size_t) r * dst_stride + c] == -9999.0f) ||
                !(out_col[(size_t) r * dst_stride + c] == -9999.0f)) {
                guard_corrupt++;
            }
        }
    }
    // Verify all 16 trailing sentinels past the output matrix were never overwritten.
    const size_t tail_base = (size_t) n_rows * dst_stride;
    for (size_t k = 0; k < 16u; ++k) {
        if (!(out_row[tail_base + k] == -9999.0f) ||
            !(out_col[tail_base + k] == -9999.0f)) {
            guard_corrupt++;
        }
    }

    // Precision bar: v79+ Chebyshev+NR is < 1e-4 rel; <v79 rational Pade matches act-ops.c (< 6e-3 rel).
    const float rel_tol = (__HVX_ARCH__ >= 79) ? 5e-4f : 1e-2f;
    printf("  [%s] rows=%u(start=%u) cols=%u(dst=%u) max_abs=%.3e max_rel=%.3e bit_diffs=%d non_finite=%d guard=%d\n",
           label, (unsigned) n_rows, (unsigned) start_row, (unsigned) n_cols, (unsigned) dst_cols,
           max_abs_err, max_rel_err, bit_diffs, non_finite, guard_corrupt);

    int fail = (bit_diffs != 0) || (non_finite != 0) || (guard_corrupt != 0) ||
               (max_rel_err > rel_tol) || !isfinite(max_abs_err) || !isfinite(max_rel_err);
    free(g_rm);
    free(u_rm);
    free(g_tiles);
    free(u_tiles);
    free(out_row);
    free(out_col);
    return fail;
}

static int test_vtcm_layouts(void) {
    int fail = 0;
    const uint32_t q4k_tile = htp_mm_get_weight_aligned_tile_size(HTP_TYPE_Q4_K);
    struct htp_mm_hmx_nx_swiglu_layout S;

    // 1. Krea 2 512^2 on 12 MiB VTCM (PYB110): mc=544, nc=160 -> 4 slots!
    htp_mm_hmx_nx_swiglu_layout_build(&S, HTP_TYPE_Q4_K, 6144u, 544u, 160u, 16384u, 4u, q4k_tile, 12u * 1024u * 1024u);
    printf("  [layout 12M 512^2 mc=544 nc=160] slots=%u base=%zu pipe4=%zu\n",
           (unsigned) S.n_out_slots, S.base.total_bytes, S.pipe4_total_bytes);
    if (S.n_out_slots != 4u || S.pipe4_total_bytes > 12u * 1024u * 1024u) fail++;

    // 2. Krea 2 1024^2 on 12 MiB VTCM: mc=832, nc=32 -> 4 slots!
    htp_mm_hmx_nx_swiglu_layout_build(&S, HTP_TYPE_Q4_K, 6144u, 832u, 32u, 16384u, 4u, q4k_tile, 12u * 1024u * 1024u);
    printf("  [layout 12M 1024^2 mc=832 nc=32] slots=%u base=%zu pipe4=%zu\n",
           (unsigned) S.n_out_slots, S.base.total_bytes, S.pipe4_total_bytes);
    if (S.n_out_slots != 4u || S.pipe4_total_bytes > 12u * 1024u * 1024u) fail++;

    // 3. Krea 2 on 8 MiB VTCM (V2546A/P0110): mc=576, nc=32 -> 4 slots!
    htp_mm_hmx_nx_swiglu_layout_build(&S, HTP_TYPE_Q4_K, 6144u, 576u, 32u, 16384u, 4u, q4k_tile, 8u * 1024u * 1024u);
    printf("  [layout 8M mc=576 nc=32] slots=%u base=%zu pipe4=%zu\n",
           (unsigned) S.n_out_slots, S.base.total_bytes, S.pipe4_total_bytes);
    if (S.n_out_slots != 4u || S.pipe4_total_bytes > 8u * 1024u * 1024u) fail++;

    // 4. 3-slot VTCM layout: budget fits pipe3 (base + off_dst2) but not pipe4.
    htp_mm_hmx_nx_swiglu_layout_build(&S, HTP_TYPE_Q4_K, 6144u, 832u, 64u, 16384u, 4u, q4k_tile, 12u * 1024u * 1024u);
    printf("  [layout 12M mc=832 nc=64] slots=%u base=%zu pipe3=%zu pipe4=%zu\n",
           (unsigned) S.n_out_slots, S.base.total_bytes, S.pipe3_total_bytes, S.pipe4_total_bytes);
    if (S.n_out_slots != 2u || S.pipe3_total_bytes <= S.base.total_bytes ||
        S.pipe4_total_bytes <= S.pipe3_total_bytes) {
        fail++;
    }
    const size_t budget_3slot = S.pipe3_total_bytes;
    htp_mm_hmx_nx_swiglu_layout_build(&S, HTP_TYPE_Q4_K, 6144u, 832u, 64u, 16384u, 4u, q4k_tile, budget_3slot);
    printf("  [layout 3-slot mc=832 nc=64 budget=%zu] slots=%u off_dst2=%zu pipe3=%zu pipe4=%zu\n",
           budget_3slot, (unsigned) S.n_out_slots, S.off_dst2, S.pipe3_total_bytes, S.pipe4_total_bytes);
    if (S.n_out_slots != 3u || S.pipe3_total_bytes > budget_3slot ||
        S.pipe4_total_bytes <= budget_3slot || S.off_dst2 < S.base.total_bytes ||
        (S.off_dst2 % HTP_MM_HMX_TILE_SIZE) != 0u) {
        fail++;
    }

    // 5. Overflow budget forcing 0 slots.
    htp_mm_hmx_nx_swiglu_layout_build(&S, HTP_TYPE_Q4_K, 6144u, 832u, 64u, 16384u, 4u, q4k_tile, 4u * 1024u * 1024u);
    if (S.n_out_slots != 0u) fail++;

    return fail;
}

int main(int argc, char ** argv) {
    bool bench_only = (argc > 1 && strcmp(argv[1], "--bench-only") == 0);
    if (bench_only) {
        const uint32_t rows = 64u, cols = 160u;
        const size_t tbytes = (rows / 32u) * (cols / 32u) * HTP_MM_HMX_TILE_N_ELMS * sizeof(__fp16);
        __fp16 * g = NULL, * u = NULL;
        float * out = NULL;
        posix_memalign((void **) &g, 128, tbytes);
        posix_memalign((void **) &u, 128, tbytes);
        posix_memalign((void **) &out, 128, (size_t) rows * cols * sizeof(float));
        memset(g, 0x3c, tbytes);
        memset(u, 0x3c, tbytes);
        uint64_t t0 = hexagon_sim_read_cycles();
        hvx_hmx_tiles_swiglu_to_f32_chunk(out, g, u, 0u, rows, cols, cols, cols);
        uint64_t t1 = hexagon_sim_read_cycles();
        printf("bench 64x160 cycles=%llu (%.2f cyc/vec32) out0=%.4f\n",
               (unsigned long long) (t1 - t0),
               (double) (t1 - t0) / (double) ((rows * cols) / 32u),
               out[0]);
        free(g);
        free(u);
        free(out);
        printf("test_krea2_nx_swiglu_sim: BENCH_PASS\n");
        return 0;
    }

    int fail = 0;
    fail += run_swiglu_case("aligned_32x64",     32, 0,  32, 64,  64,  64,  false);
    fail += run_swiglu_case("aligned_64x160",    64, 0,  64, 160, 160, 160, false);
    fail += run_swiglu_case("odd_row_offset",    64, 7,  19, 96,  96,  112, false);
    fail += run_swiglu_case("odd_tile_boundary", 64, 31, 18, 96,  77,  96,  false);
    fail += run_swiglu_case("ragged_tail",       32, 0,  17, 96,  77,  96,  false);
    fail += run_swiglu_case("extremes_clamp",    32, 0,  32, 64,  64,  64,  true);
    fail += test_vtcm_layouts();

    if (fail != 0) {
        printf("test_krea2_nx_swiglu_sim: FAIL (fail=%d)\n", fail);
        return 1;
    }
    printf("test_krea2_nx_swiglu_sim: PASS\n");
    return 0;
}
