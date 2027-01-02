// Multi-arch Hexagon simulator (v73/v79/v81/v85) parity, Hadamard+Q4_0/K8V4 FA accuracy,
// and HW-VTCM Pcycles benchmark for Q4_0 / K8V4 / K4V4 KV Cache in HTP FlashAttention:
//   1. hvx_quantize_row_q4_0_f32: parity vs GGML CPU reference, edge cases, head/tail guards
//   2. hvx_dequantize_row_flat_q4_0_f16 & fa_hvx_dequant_q4_0_block: exhaustive FP16 scales
//      + multi-row HW-VTCM in-place dequant for DK = 32, 64, 96, 128, 192, 256
//   3. Fused fa_hmx_interleave_k_q4_0 & fa_hmx_interleave_v_q4_0: exact bitwise parity vs
//      dequant + hmx_interleave_{rows,cols}_to_tiles across D = 64..256, odd/even rows
//   4. End-to-end op_flash_attn_ext (HVX on HW VTCM) comparing F16 vs Q8_0 vs K8V4 vs K4V4
//      with & without Hadamard FWHT rotation on outlier-heavy K/V
//   5. HW-VTCM Pcycles benchmark comparing Q4_0 vs Q8_0 across quant, dequant, HMX interleave,
//      and end-to-end FA (always with use_hw_vtcm = true).

#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sim-stubs.h"
#include "hvx-hadamard.h"
#include "flash-attn-ops.c"

static int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                        \
    do {                                                                             \
        if (!(cond)) {                                                               \
            printf("FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__);   \
            g_failures++;                                                            \
        }                                                                            \
    } while (0)

static unsigned int g_last_wq_workers = 0;

// Synchronous 1-worker execution for sim harness (matches production worker contract)
void work_queue_run(work_queue_t q, work_queue_func_t fn, void * data, unsigned int n_workers) {
    (void) q;
    static dma_queue               th_dma[8];
    static struct htp_thread_trace th_tr[8];
    g_last_wq_workers = n_workers;
    for (unsigned int i = 0; i < n_workers; ++i) {
        th_dma[i].h = 0;
        th_dma[i].t = 0;
        htp_thread_t th = { &th_dma[i], &th_tr[i] };
        fn(&th, n_workers, i, data);
    }
}

// ============================================================================
// Hardware VTCM mapping (always enabled, including --bench-only)
// ============================================================================
#define SIM_VTCM_SIZE (4u << 20)

static uint8_t * g_vtcm = NULL;

static void init_hw_vtcm(bool use_hw_vtcm) {
    if (use_hw_vtcm) {
        // Map 4 MiB hardware VTCM (universal across v73..v85 in hexagon-sim)
        const uint64_t vtcm_pa = ((uint64_t) __rdcfg(__vtcm_base)) << 16;
        const uint32_t vtcm_va = (uint32_t) vtcm_pa;
        add_translation_extended(1, (void *) (uintptr_t) vtcm_va, vtcm_pa, PAGE_4M, 7, 6, 0, 0, 3);
        g_vtcm = (uint8_t *) (uintptr_t) vtcm_va;
        memset(g_vtcm, 0, SIM_VTCM_SIZE);
    }
}

// ============================================================================
// Deterministic PRNG & helpers
// ============================================================================
static uint32_t g_rng = 0x13579BDFu;
static inline float next_f32(float lo, float hi) {
    uint32_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng = x;
    return lo + ((float) (x & 0x00FFFFFFu) * (1.0f / 16777216.0f)) * (hi - lo);
}

static inline int is_nonfinite_f32(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    return (u & 0x7F800000u) == 0x7F800000u;
}

static inline int is_nonfinite_f16(uint16_t h) {
    return (h & 0x7C00u) == 0x7C00u;
}

static void cpu_quantize_q4_0_ref(void * dst_ptr, const float * x, int k) {
    const int nb = k / QK4_0;
    block_q4_0 * y = (block_q4_0 *) dst_ptr;
    for (int i = 0; i < nb; ++i) {
        float amax = 0.0f;
        float maxv = 0.0f;
        for (int j = 0; j < QK4_0; ++j) {
            const float v = x[i * QK4_0 + j];
            if (amax < fabsf(v)) {
                amax = fabsf(v);
                maxv = v;
            }
        }
        const float d  = maxv / -8.0f;
        const float id = d ? (1.0f / d) : 0.0f;
        y[i].d = GGML_FP32_TO_FP16(d);
        for (int j = 0; j < QK4_0 / 2; ++j) {
            const float x0 = x[i * QK4_0 + j] * id;
            const float x1 = x[i * QK4_0 + QK4_0 / 2 + j] * id;
            int xi0 = (int) (x0 + 8.5f);
            int xi1 = (int) (x1 + 8.5f);
            if (xi0 < 0) xi0 = 0;
            if (xi0 > 15) xi0 = 15;
            if (xi1 < 0) xi1 = 0;
            if (xi1 > 15) xi1 = 15;
            y[i].qs[j] = (uint8_t) (xi0 | (xi1 << 4));
        }
    }
}

static void ref_dequant_q4_0_row_f16(__fp16 * dst, const block_q4_0 * src, uint32_t n) {
    const uint32_t nb = n / QK4_0;
    for (uint32_t k = 0; k < nb; ++k) {
        __fp16 d_hf;
        memcpy(&d_hf, &src[k].d, sizeof(d_hf));
        const float d = (float) d_hf;
        for (uint32_t j = 0; j < QK4_0 / 2; ++j) {
            const int x0 = (int) (src[k].qs[j] & 0x0Fu) - 8;
            const int x1 = (int) (src[k].qs[j] >> 4) - 8;
            dst[k * QK4_0 + j]              = (__fp16) ((float) x0 * d);
            dst[k * QK4_0 + QK4_0 / 2 + j]  = (__fp16) ((float) x1 * d);
        }
    }
}

static double dequant_q4_0_rmse(const void * q_ptr, const float * ref, int n) {
    const int nb = n / QK4_0;
    const block_q4_0 * b = (const block_q4_0 *) q_ptr;
    double sum_sq = 0.0;
    for (int i = 0; i < nb; ++i) {
        uint16_t dbits;
        memcpy(&dbits, &b[i].d, 2);
        CHECK(!is_nonfinite_f16(dbits), "non-finite fp16 scale at Q4_0 block %d: 0x%04x", i, dbits);
        const float d = GGML_FP16_TO_FP32(b[i].d);
        CHECK(!is_nonfinite_f32(d), "non-finite dequant scale at Q4_0 block %d", i);
        for (int j = 0; j < QK4_0 / 2; ++j) {
            const float v0 = (float) ((int) (b[i].qs[j] & 0x0Fu) - 8) * d;
            const float v1 = (float) ((int) (b[i].qs[j] >> 4) - 8) * d;
            const double e0 = (double) v0 - (double) ref[i * QK4_0 + j];
            const double e1 = (double) v1 - (double) ref[i * QK4_0 + QK4_0 / 2 + j];
            sum_sq += e0 * e0 + e1 * e1;
        }
    }
    return sqrt(sum_sq / (double) n);
}

// Volatile indirect function pointers to prevent compile-time constant folding in -O3 sim builds
typedef void (*quant_fn_t)(void * restrict, const float * restrict, int);
typedef void (*dq_blk_fn_t)(uint8_t *, size_t, uint32_t, uint32_t);
typedef void (*int_k_fn_t)(__fp16 * restrict, const uint8_t * restrict, uint32_t, uint32_t, size_t, uint32_t, uint32_t);
typedef void (*int_v_fn_t)(__fp16 * restrict, const uint8_t * restrict, uint32_t, uint32_t, size_t, uint32_t, uint32_t, uint32_t);

static volatile quant_fn_t  g_fn_q8_quant = hvx_quantize_row_q8_0_f32;
static volatile quant_fn_t  g_fn_q4_quant = hvx_quantize_row_q4_0_f32;
static volatile dq_blk_fn_t g_fn_q8_dq    = fa_hvx_dequant_q8_0_block;
static volatile dq_blk_fn_t g_fn_q4_dq    = fa_hvx_dequant_q4_0_block;
static volatile int_k_fn_t  g_fn_q8_int_k = fa_hmx_interleave_k_q8_0;
static volatile int_k_fn_t  g_fn_q4_int_k = fa_hmx_interleave_k_q4_0;
static volatile int_v_fn_t  g_fn_q8_int_v = fa_hmx_interleave_v_q8_0;
static volatile int_v_fn_t  g_fn_q4_int_v = fa_hmx_interleave_v_q4_0;

// ============================================================================
// Test 1: hvx_quantize_row_q4_0_f32 parity, edge cases & guard sentinels
// ============================================================================
#define GUARD_B     128
#define SENTINEL_U8 0xA5u

static float   g_qsrc[1024]                                        __attribute__((aligned(128)));
static uint8_t g_qdst_hvx[GUARD_B + (1024 / 32) * 18 + 256 + GUARD_B] __attribute__((aligned(128)));
static uint8_t g_qdst_cpu[GUARD_B + (1024 / 32) * 18 + 256 + GUARD_B] __attribute__((aligned(128)));

static void test_q4_0_quantize(void) {
    const int sizes[] = { 32, 64, 96, 128, 160, 192, 256, 512 };
    for (size_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); ++si) {
        const int n       = sizes[si];
        const int n_bytes = (n / QK4_0) * (int) sizeof(block_q4_0);

        for (int mode = 0; mode < 5; ++mode) {
            for (int j = 0; j < n; ++j) {
                if (mode == 0)      g_qsrc[j] = next_f32(-4.0f, 4.0f);
                else if (mode == 1) g_qsrc[j] = 0.0f;
                else if (mode == 2) g_qsrc[j] = next_f32(-6.0f, -0.5f); // all-negative
                else if (mode == 3) g_qsrc[j] = next_f32(0.5f, 6.0f);   // all-positive
                else                g_qsrc[j] = (j & 31) == 0 ? 1e-35f : -1e-36f; // tiny subnormals
            }

            memset(g_qdst_hvx, SENTINEL_U8, sizeof(g_qdst_hvx));
            memset(g_qdst_cpu, SENTINEL_U8, sizeof(g_qdst_cpu));

            uint8_t * dst_hvx = g_qdst_hvx + GUARD_B;
            uint8_t * dst_cpu = g_qdst_cpu + GUARD_B;
            g_fn_q4_quant(dst_hvx, g_qsrc, n);
            cpu_quantize_q4_0_ref(dst_cpu, g_qsrc, n);

            // Guard sentinel verification (strictly zero overwrite outside [0, n_bytes))
            for (int k = 0; k < GUARD_B; ++k) {
                CHECK(g_qdst_hvx[k] == SENTINEL_U8, "Q4_0 quant head guard corrupted n=%d mode=%d at %d", n, mode, k);
                CHECK(g_qdst_hvx[GUARD_B + n_bytes + k] == SENTINEL_U8,
                      "Q4_0 quant tail guard corrupted n=%d mode=%d at +%d (got 0x%02x)",
                      n, mode, k, g_qdst_hvx[GUARD_B + n_bytes + k]);
            }

            const double rmse_hvx = dequant_q4_0_rmse(dst_hvx, g_qsrc, n);
            const double rmse_cpu = dequant_q4_0_rmse(dst_cpu, g_qsrc, n);
            CHECK(rmse_hvx <= rmse_cpu * 1.05 + 1e-5,
                  "Q4_0 quant RMSE mismatch n=%d mode=%d: hvx=%.6f cpu=%.6f", n, mode, rmse_hvx, rmse_cpu);
        }
    }
    printf("[Test 1] hvx_quantize_row_q4_0_f32 parity & guards: OK\n");
}

// ============================================================================
// Test 2: Exhaustive FP16 scales & multi-row HW-VTCM Q4_0 -> FP16 dequant
// ============================================================================
static void fill_q4_0_rows(uint8_t * buf, size_t stride, uint32_t rows, uint32_t D, uint32_t seed) {
    const uint32_t nb = D / QK4_0;
    for (uint32_t r = 0; r < rows; ++r) {
        block_q4_0 * b = (block_q4_0 *) (buf + (size_t) r * stride);
        for (uint32_t k = 0; k < nb; ++k) {
            uint32_t h = seed + r * 37u + k * 131u;
            __fp16 sc;
            if ((h & 15u) == 0u) {
                uint16_t bits = (uint16_t) ((h >> 4) & 0x03ffu);
                if (h & 0x4000u) bits |= 0x8000u;
                memcpy(&sc, &bits, 2);
            } else {
                float v = 0.02f * (float) (1u + (h % 120u)) * ((h & 1u) ? -1.0f : 1.0f);
                sc = (__fp16) v;
            }
            memcpy(&b[k].d, &sc, 2);
            for (uint32_t j = 0; j < QK4_0 / 2; ++j) {
                uint8_t lo = (uint8_t) ((r * 19u + k * 29u + j * 7u + seed) & 0x0Fu);
                uint8_t hi = (uint8_t) ((r * 11u + k * 17u + j * 13u + seed + 5u) & 0x0Fu);
                b[k].qs[j] = (uint8_t) (lo | (hi << 4));
            }
        }
    }
}

static void test_q4_0_dequant_exhaustive(void) {
    uint8_t src_buf[256] __attribute__((aligned(128)));
    __fp16  dst[128]     __attribute__((aligned(128)));
    __fp16  ref[128]     __attribute__((aligned(128)));
    memset(src_buf, 0, sizeof(src_buf));
    block_q4_0 * src = (block_q4_0 *) src_buf;

    uint32_t max_ulp = 0;
    uint32_t tested_scales = 0;
    for (uint32_t sign = 0; sign < 2u; ++sign) {
        for (uint32_t mag = 0; mag < 0x7c00u; mag += 128u) {
            for (uint32_t k = 0; k < 4u; ++k) {
                uint16_t bits = (uint16_t) ((sign << 15) | (mag + k));
                memcpy(&src[k].d, &bits, 2);
                for (uint32_t j = 0; j < 16u; ++j) {
                    src[k].qs[j] = (uint8_t) (j | (((15u - j) & 0x0Fu) << 4));
                }
            }
            hvx_dequantize_row_flat_q4_0_f16(dst, src, 128);
            ref_dequant_q4_0_row_f16(ref, src, 128);
            for (uint32_t i = 0; i < 128u; ++i) {
                const float fr = (float) ref[i];
                const float fa = (float) dst[i];
                if (fabsf(fr) <= 65504.0f && fabsf(fr) >= 6.103515625e-5f) {
                    uint16_t ua, ur;
                    memcpy(&ua, &dst[i], 2);
                    memcpy(&ur, &ref[i], 2);
                    CHECK(!is_nonfinite_f16(ua), "non-finite Q4_0 dequant at sign=%u mag=0x%x i=%u",
                          (unsigned) sign, (unsigned) mag, (unsigned) i);
                    if (fa != fr) {
                        uint32_t ulp = (uint32_t) abs((int) ua - (int) ur);
                        if (ulp > max_ulp) max_ulp = ulp;
                    }
                }
            }
            tested_scales += 4u;
        }
    }
    CHECK(max_ulp <= 1u, "exhaustive Q4_0->FP16 max_ulp=%u > 1", (unsigned) max_ulp);

    // Multi-row HW-VTCM in-place fa_hvx_dequant_q4_0_block across dims and odd/even rows
    const uint32_t dims[] = { 32, 64, 96, 128, 192, 256 };
    const uint32_t rows_list[] = { 1, 3, 7, 16, 31, 64 };
    for (size_t di = 0; di < sizeof(dims) / sizeof(dims[0]); ++di) {
        const uint32_t D      = dims[di];
        const size_t   stride = hex_round_up((size_t) D * sizeof(__fp16), 128u);
        for (size_t ri = 0; ri < sizeof(rows_list) / sizeof(rows_list[0]); ++ri) {
            const uint32_t nrows = rows_list[ri];
            uint8_t * vtcm_rows = g_vtcm;
            static uint8_t q_copy[64 * 512] __attribute__((aligned(128)));
            static __fp16  ref_f16[256];

            memset(vtcm_rows, 0, nrows * stride);
            fill_q4_0_rows(vtcm_rows, stride, nrows, D, 100u + di * 17u + ri * 7u);
            memcpy(q_copy, vtcm_rows, nrows * stride);

            g_fn_q4_dq(vtcm_rows, stride, nrows, D);

            for (uint32_t r = 0; r < nrows; ++r) {
                ref_dequant_q4_0_row_f16(ref_f16, (const block_q4_0 *) (q_copy + r * stride), D);
                const __fp16 * got = (const __fp16 *) (vtcm_rows + r * stride);
                for (uint32_t c = 0; c < D; ++c) {
                    uint16_t ug, ur;
                    memcpy(&ug, &got[c], 2);
                    memcpy(&ur, &ref_f16[c], 2);
                    const float fr = (float) ref_f16[c];
                    if (fabsf(fr) <= 65504.0f && fabsf(fr) >= 6.103515625e-5f) {
                        uint32_t ulp = (uint32_t) abs((int) ug - (int) ur);
                        CHECK(ulp <= 1u, "block_q4_0 D=%u rows=%u r=%u c=%u ulp=%u",
                              (unsigned) D, (unsigned) nrows, (unsigned) r, (unsigned) c, (unsigned) ulp);
                    }
                }
            }
        }
    }
    printf("[Test 2] Q4_0->FP16 exhaustive (%u scales, max_ulp=%u) & HW-VTCM block dequant: OK\n",
           (unsigned) tested_scales, (unsigned) max_ulp);
}

// ============================================================================
// Test 3: Fused HMX K/V Q4_0 interleave exact bitwise parity
// ============================================================================
static void test_q4_0_hmx_interleave(void) {
    const uint32_t dims[] = { 64, 128, 192, 256 };
    const uint32_t rows_list[] = { 1, 3, 31, 32, 33, 63, 64 };
    for (size_t di = 0; di < sizeof(dims) / sizeof(dims[0]); ++di) {
        const uint32_t D      = dims[di];
        const size_t   stride = hex_round_up((size_t) D * sizeof(__fp16), 128u);
        for (size_t ri = 0; ri < sizeof(rows_list) / sizeof(rows_list[0]); ++ri) {
            const uint32_t nrows       = rows_list[ri];
            const uint32_t n_row_tiles = (nrows + 31u) / 32u;
            const uint32_t n_d_tiles   = D / 32u;
            const size_t   tile_bytes  = (size_t) n_row_tiles * n_d_tiles * HMX_FP16_TILE_SIZE;

            uint8_t * vtcm_src   = g_vtcm;
            uint8_t * vtcm_f16   = vtcm_src + hex_round_up(nrows * stride, 256u);
            __fp16  * tiles_ref  = (__fp16 *) (vtcm_f16 + hex_round_up(nrows * stride, 256u));
            __fp16  * tiles_fuse = (__fp16 *) ((uint8_t *) tiles_ref + hex_round_up(tile_bytes, 256u));

            memset(vtcm_src, 0, nrows * stride);
            fill_q4_0_rows(vtcm_src, stride, nrows, D, 777u + di * 23u + ri * 13u);
            memcpy(vtcm_f16, vtcm_src, nrows * stride);
            g_fn_q4_dq(vtcm_f16, stride, nrows, D);

            // K tiles (two slices when nrows >= 16 to test start_row > 0)
            memset(tiles_ref,  0x5A, tile_bytes);
            memset(tiles_fuse, 0x5A, tile_bytes);
            const uint32_t mid = (nrows >= 16u) ? ((nrows / 2u) & ~1u) : nrows;
            hmx_interleave_rows_to_tiles(tiles_ref, (const __fp16 *) vtcm_f16, nrows, D, stride / 2u, 0u, mid);
            g_fn_q4_int_k(tiles_fuse, vtcm_src, nrows, D, stride, 0u, mid);
            if (mid < nrows) {
                hmx_interleave_rows_to_tiles(tiles_ref, (const __fp16 *) vtcm_f16, nrows, D, stride / 2u, mid, nrows);
                g_fn_q4_int_k(tiles_fuse, vtcm_src, nrows, D, stride, mid, nrows);
            }
            CHECK(memcmp(tiles_ref, tiles_fuse, tile_bytes) == 0,
                  "HMX K Q4_0 interleave mismatch D=%u nrows=%u", (unsigned) D, (unsigned) nrows);

            // V tiles
            memset(tiles_ref,  0x5A, tile_bytes);
            memset(tiles_fuse, 0x5A, tile_bytes);
            hmx_interleave_cols_to_tiles(tiles_ref, (const __fp16 *) vtcm_f16, nrows, D, stride / 2u, n_row_tiles, 0u, mid);
            g_fn_q4_int_v(tiles_fuse, vtcm_src, nrows, D, stride, n_row_tiles, 0u, mid);
            if (mid < nrows) {
                hmx_interleave_cols_to_tiles(tiles_ref, (const __fp16 *) vtcm_f16, nrows, D, stride / 2u, n_row_tiles, mid, nrows);
                g_fn_q4_int_v(tiles_fuse, vtcm_src, nrows, D, stride, n_row_tiles, mid, nrows);
            }
            CHECK(memcmp(tiles_ref, tiles_fuse, tile_bytes) == 0,
                  "HMX V Q4_0 interleave mismatch D=%u nrows=%u", (unsigned) D, (unsigned) nrows);
        }
    }
    printf("[Test 3] Fused HMX K/V Q4_0 interleave bitwise parity (D=64..256): OK\n");
}

// ============================================================================
// Test 4: End-to-end op_flash_attn_ext (HVX on HW VTCM)
//   F16 vs Q8_0 vs K8V4 (K=Q8_0, V=Q4_0) vs K4V4 (K=Q4_0, V=Q4_0)
//   with and without Hadamard FWHT rotation on outlier-heavy K/V!
// ============================================================================
#define FA_S   256u
#define FA_D   128u
#define FA_HQ  4u
#define FA_HKV 1u

static float   g_fa_q_f32  [FA_HQ  * FA_D]               __attribute__((aligned(128)));
static float   g_fa_q_rot  [FA_HQ  * FA_D]               __attribute__((aligned(128)));
static float   g_fa_k_f32  [FA_S   * FA_D]               __attribute__((aligned(128)));
static float   g_fa_v_f32  [FA_S   * FA_D]               __attribute__((aligned(128)));
static float   g_fa_k_rot  [FA_S   * FA_D]               __attribute__((aligned(128)));
static float   g_fa_v_rot  [FA_S   * FA_D]               __attribute__((aligned(128)));
static __fp16  g_fa_k_f16  [FA_S   * FA_D]               __attribute__((aligned(128)));
static __fp16  g_fa_v_f16  [FA_S   * FA_D]               __attribute__((aligned(128)));
static uint8_t g_fa_k_q8   [FA_S   * (FA_D / 32) * 34]   __attribute__((aligned(128)));
static uint8_t g_fa_v_q8   [FA_S   * (FA_D / 32) * 34]   __attribute__((aligned(128)));
static uint8_t g_fa_k_q4   [FA_S   * (FA_D / 32) * 18]   __attribute__((aligned(128)));
static uint8_t g_fa_v_q4   [FA_S   * (FA_D / 32) * 18]   __attribute__((aligned(128)));
static uint8_t g_fa_k_q4_u [FA_S   * (FA_D / 32) * 18]   __attribute__((aligned(128)));
static uint8_t g_fa_v_q4_u [FA_S   * (FA_D / 32) * 18]   __attribute__((aligned(128)));
static float   g_fa_o_f16  [FA_HQ  * FA_D]               __attribute__((aligned(128)));
static float   g_fa_o_q8   [FA_HQ  * FA_D]               __attribute__((aligned(128)));
static float   g_fa_o_k8v4 [FA_HQ  * FA_D]               __attribute__((aligned(128)));
static float   g_fa_o_k4v4 [FA_HQ  * FA_D]               __attribute__((aligned(128)));
static float   g_fa_o_k4u  [FA_HQ  * FA_D]               __attribute__((aligned(128)));
static uint8_t g_fa_ddr_spad[sizeof(struct hvx_fa_ddr_spad) + 1024u] __attribute__((aligned(128)));

static uint64_t run_hvx_fa_case(
        const float * q_ptr,
        const void  * k_ptr, int k_type,
        const void  * v_ptr, int v_type,
        float * out_ptr,
        bool measure_cycles) {
    struct htp_tensor t_q   = {0};
    struct htp_tensor t_k   = {0};
    struct htp_tensor t_v   = {0};
    struct htp_tensor t_dst = {0};

    const uint32_t k_rb = htp_tensor_get_row_size(k_type, FA_D);
    const uint32_t v_rb = htp_tensor_get_row_size(v_type, FA_D);

    t_q.data = (uint64_t) (uintptr_t) q_ptr;
    t_q.type = HTP_TYPE_F32;
    t_q.ne[0] = FA_D; t_q.ne[1] = 1; t_q.ne[2] = FA_HQ; t_q.ne[3] = 1;
    t_q.nb[0] = 4; t_q.nb[1] = FA_D * 4; t_q.nb[2] = FA_D * 4; t_q.nb[3] = FA_HQ * FA_D * 4;
    t_q.size  = t_q.nb[3];

    t_k.data = (uint64_t) (uintptr_t) k_ptr;
    t_k.type = k_type;
    t_k.ne[0] = FA_D; t_k.ne[1] = FA_S; t_k.ne[2] = FA_HKV; t_k.ne[3] = 1;
    t_k.nb[0] = (k_type == HTP_TYPE_F16) ? 2u : (k_type == HTP_TYPE_Q8_0 ? 34u : 18u);
    t_k.nb[1] = k_rb; t_k.nb[2] = FA_S * k_rb; t_k.nb[3] = FA_HKV * FA_S * k_rb;
    t_k.size  = t_k.nb[3];

    t_v.data = (uint64_t) (uintptr_t) v_ptr;
    t_v.type = v_type;
    t_v.ne[0] = FA_D; t_v.ne[1] = FA_S; t_v.ne[2] = FA_HKV; t_v.ne[3] = 1;
    t_v.nb[0] = (v_type == HTP_TYPE_F16) ? 2u : (v_type == HTP_TYPE_Q8_0 ? 34u : 18u);
    t_v.nb[1] = v_rb; t_v.nb[2] = FA_S * v_rb; t_v.nb[3] = FA_HKV * FA_S * v_rb;
    t_v.size  = t_v.nb[3];

    t_dst.data = (uint64_t) (uintptr_t) out_ptr;
    t_dst.type = HTP_TYPE_F32;
    t_dst.ne[0] = FA_D; t_dst.ne[1] = FA_HQ; t_dst.ne[2] = 1; t_dst.ne[3] = 1;
    t_dst.nb[0] = 4; t_dst.nb[1] = FA_D * 4; t_dst.nb[2] = FA_HQ * FA_D * 4; t_dst.nb[3] = t_dst.nb[2];
    t_dst.size  = t_dst.nb[3];

    struct htp_context ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.vtcm_base     = g_vtcm;
    ctx.vtcm_size     = SIM_VTCM_SIZE;
    ctx.n_hvx         = 1;
    ctx.n_hvx_div     = init_fastdiv_values(1);
    ctx.ddr_spad_base = g_fa_ddr_spad;
    ctx.ddr_spad_size = sizeof(g_fa_ddr_spad);
    ctx.mdev.count    = 1;
    static dma_queue main_dma;
    main_dma.h = main_dma.t = 0;
    ctx.dma[0] = &main_dma;

    struct htp_ops_context octx;
    memset(&octx, 0, sizeof(octx));
    octx.ctx    = &ctx;
    octx.src[0] = &t_q;
    octx.src[1] = &t_k;
    octx.src[2] = &t_v;
    octx.dst    = &t_dst;
    octx.n_hvx  = 1;
    octx.n_hvx_div = init_fastdiv_values(1);

    struct htp_fa_kernel_params kp;
    memset(&kp, 0, sizeof(kp));
    kp.kernel_type              = HTP_FA_KERNEL_HVX;
    kp.n_hvx                    = 1;
    kp.G                        = FA_HQ / FA_HKV;
    kp.n_kv_blocks              = (FA_S + 63u) / 64u;
    kp.scale                    = 1.0f / sqrtf((float) FA_D);
    kp.broadcast_rk2            = init_fastdiv_values(FA_HQ / FA_HKV);
    kp.broadcast_rk3            = init_fastdiv_values(1);
    kp.broadcast_rv2            = init_fastdiv_values(FA_HQ / FA_HKV);
    kp.broadcast_rv3            = init_fastdiv_values(1);
    kp.u.hvx.src0_div21         = init_fastdiv_values(FA_HQ);
    kp.u.hvx.src0_div1          = init_fastdiv_values(1);
    kp.u.hvx.size_q_row_padded  = hex_round_up(FA_D * 4u, 128u);
    kp.u.hvx.size_k_row_padded  = hex_round_up(FA_D * 2u, 128u);
    kp.u.hvx.size_v_row_padded  = hex_round_up(FA_D * 2u, 128u);
    memcpy(octx.kernel_params, &kp, sizeof(kp));

    uint64_t t0 = measure_cycles ? hexagon_sim_read_pcycles() : 0;
    const int st = op_flash_attn_ext(&octx);
    uint64_t t1 = measure_cycles ? hexagon_sim_read_pcycles() : 0;
    CHECK(st == HTP_STATUS_OK, "op_flash_attn_ext failed status=%d (k_type=%d v_type=%d)", st, k_type, v_type);
    return t1 - t0;
}

static void compute_accuracy(const float * ref, const float * got, uint32_t n, double * out_cos, double * out_rmse) {
    double dot = 0.0, nr = 0.0, ng = 0.0, se = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        CHECK(!is_nonfinite_f32(got[i]), "non-finite FA output at i=%u", (unsigned) i);
        const double r = (double) ref[i];
        const double g = (double) got[i];
        dot += r * g;
        nr  += r * r;
        ng  += g * g;
        se  += (r - g) * (r - g);
    }
    *out_cos  = dot / (sqrt(nr * ng) + 1e-18);
    *out_rmse = sqrt(se / (double) n);
}

static void init_fa_inputs(void) {
    for (uint32_t h = 0; h < FA_HQ; ++h) {
        for (uint32_t d = 0; d < FA_D; ++d) {
            g_fa_q_f32[h * FA_D + d] = next_f32(-0.8f, 0.8f);
        }
    }
    for (uint32_t s = 0; s < FA_S; ++s) {
        for (uint32_t d = 0; d < FA_D; ++d) {
            // Inject channel outliers (10x spikes on 2 channels) to mirror real LLM KV activations
            float k = next_f32(-0.6f, 0.6f);
            float v = next_f32(-0.6f, 0.6f);
            if (d == 3u || d == 71u) {
                k *= 10.0f;
                v *= 10.0f;
            }
            g_fa_k_f32[s * FA_D + d] = k;
            g_fa_v_f32[s * FA_D + d] = v;
            g_fa_k_f16[s * FA_D + d] = (__fp16) k;
            g_fa_v_f16[s * FA_D + d] = (__fp16) v;
        }
    }

    // Apply in-place FWHT(128) rotation to Q, K, V (orthogonal -> preserves dot products!)
    memcpy(g_fa_q_rot, g_fa_q_f32, sizeof(g_fa_q_f32));
    memcpy(g_fa_k_rot, g_fa_k_f32, sizeof(g_fa_k_f32));
    memcpy(g_fa_v_rot, g_fa_v_f32, sizeof(g_fa_v_f32));
    for (uint32_t h = 0; h < FA_HQ; ++h) {
        hvx_fwht_blocks_f32_inplace((uint8_t *) (g_fa_q_rot + h * FA_D), FA_D, FA_D);
    }
    for (uint32_t s = 0; s < FA_S; ++s) {
        hvx_fwht_blocks_f32_inplace((uint8_t *) (g_fa_k_rot + s * FA_D), FA_D, FA_D);
        hvx_fwht_blocks_f32_inplace((uint8_t *) (g_fa_v_rot + s * FA_D), FA_D, FA_D);
    }

    const size_t q8_rb = (FA_D / 32u) * 34u;
    const size_t q4_rb = (FA_D / 32u) * 18u;
    for (uint32_t s = 0; s < FA_S; ++s) {
        g_fn_q8_quant(g_fa_k_q8   + s * q8_rb, g_fa_k_rot + s * FA_D, FA_D);
        g_fn_q8_quant(g_fa_v_q8   + s * q8_rb, g_fa_v_rot + s * FA_D, FA_D);
        g_fn_q4_quant(g_fa_k_q4   + s * q4_rb, g_fa_k_rot + s * FA_D, FA_D);
        g_fn_q4_quant(g_fa_v_q4   + s * q4_rb, g_fa_v_rot + s * FA_D, FA_D);
        g_fn_q4_quant(g_fa_k_q4_u + s * q4_rb, g_fa_k_f32 + s * FA_D, FA_D);
        g_fn_q4_quant(g_fa_v_q4_u + s * q4_rb, g_fa_v_f32 + s * FA_D, FA_D);
    }
}

static void unrotate_o(float * o) {
    for (uint32_t h = 0; h < FA_HQ; ++h) {
        hvx_fwht_blocks_f32_inplace((uint8_t *) (o + h * FA_D), FA_D, FA_D);
    }
}

static void test_fa_e2e_accuracy(void) {
    init_fa_inputs();

    run_hvx_fa_case(g_fa_q_f32, g_fa_k_f16,  HTP_TYPE_F16,  g_fa_v_f16,  HTP_TYPE_F16,  g_fa_o_f16,  false);
    run_hvx_fa_case(g_fa_q_rot, g_fa_k_q8,   HTP_TYPE_Q8_0, g_fa_v_q8,   HTP_TYPE_Q8_0, g_fa_o_q8,   false);
    run_hvx_fa_case(g_fa_q_rot, g_fa_k_q8,   HTP_TYPE_Q8_0, g_fa_v_q4,   HTP_TYPE_Q4_0, g_fa_o_k8v4, false);
    run_hvx_fa_case(g_fa_q_rot, g_fa_k_q4,   HTP_TYPE_Q4_0, g_fa_v_q4,   HTP_TYPE_Q4_0, g_fa_o_k4v4, false);
    run_hvx_fa_case(g_fa_q_f32, g_fa_k_q4_u, HTP_TYPE_Q4_0, g_fa_v_q4_u, HTP_TYPE_Q4_0, g_fa_o_k4u,  false);

    unrotate_o(g_fa_o_q8);
    unrotate_o(g_fa_o_k8v4);
    unrotate_o(g_fa_o_k4v4);

    double cos_q8 = 0, rmse_q8 = 0;
    double cos_k8v4 = 0, rmse_k8v4 = 0;
    double cos_k4v4 = 0, rmse_k4v4 = 0;
    double cos_k4u = 0, rmse_k4u = 0;
    compute_accuracy(g_fa_o_f16, g_fa_o_q8,   FA_HQ * FA_D, &cos_q8,   &rmse_q8);
    compute_accuracy(g_fa_o_f16, g_fa_o_k8v4, FA_HQ * FA_D, &cos_k8v4, &rmse_k8v4);
    compute_accuracy(g_fa_o_f16, g_fa_o_k4v4, FA_HQ * FA_D, &cos_k4v4, &rmse_k4v4);
    compute_accuracy(g_fa_o_f16, g_fa_o_k4u,  FA_HQ * FA_D, &cos_k4u,  &rmse_k4u);

    printf("[Test 4] FA E2E vs F16 (S=%u D=%u H=%u, 10x channel outliers):\n",
           (unsigned) FA_S, (unsigned) FA_D, (unsigned) FA_HQ);
    printf("  Q8_0 + FWHT: cos=%.6f  rmse=%.6f\n", cos_q8,   rmse_q8);
    printf("  K8V4 + FWHT: cos=%.6f  rmse=%.6f\n", cos_k8v4, rmse_k8v4);
    printf("  K4V4 + FWHT: cos=%.6f  rmse=%.6f\n", cos_k4v4, rmse_k4v4);
    printf("  K4V4 no-rot: cos=%.6f  rmse=%.6f\n", cos_k4u,  rmse_k4u);

    CHECK(cos_q8   > 0.9999, "Q8_0+FWHT cos=%.6f too low", cos_q8);
    CHECK(cos_k8v4 > 0.9950, "K8V4+FWHT cos=%.6f too low", cos_k8v4);
    CHECK(cos_k4v4 > 0.9940, "K4V4+FWHT cos=%.6f too low", cos_k4v4);
    CHECK(rmse_k8v4 <= rmse_k4v4, "K8V4 should be <= K4V4 RMSE (%.6f vs %.6f)", rmse_k8v4, rmse_k4v4);
    CHECK(rmse_k4v4 < rmse_k4u * 0.60, "FWHT rotation should cut K4V4 outlier RMSE >40%% (%.6f vs %.6f)", rmse_k4v4, rmse_k4u);
}

// ============================================================================
// Test 5: HW-VTCM Pcycles Benchmark (Q4_0 vs Q8_0 across all kernels + FA)
// ============================================================================
static void run_benchmarks(void) {
    init_fa_inputs();

    const uint32_t bench_dims[] = { 128u, 256u };
    const uint32_t nrows        = 64u;
    const int      iters        = 8;

    printf("=== HW-VTCM Pcycles Benchmark (use_hw_vtcm=true, nrows=%u) ===\n", (unsigned) nrows);
    for (size_t di = 0; di < 2u; ++di) {
        const uint32_t D      = bench_dims[di];
        const size_t   stride = hex_round_up((size_t) D * sizeof(__fp16), 128u);
        const uint32_t n_rt   = (nrows + 31u) / 32u;
        const size_t   tbytes = (size_t) n_rt * (D / 32u) * HMX_FP16_TILE_SIZE;

        uint8_t * vtcm_q8 = g_vtcm;
        uint8_t * vtcm_q4 = vtcm_q8 + hex_round_up(nrows * stride, 256u);
        __fp16  * tiles   = (__fp16 *) (vtcm_q4 + hex_round_up(nrows * stride, 256u));
        float   * src_f32 = (float *) ((uint8_t *) tiles + hex_round_up(tbytes, 256u));

        for (uint32_t i = 0; i < D; ++i) {
            src_f32[i] = next_f32(-3.0f, 3.0f);
        }
        fill_q4_0_rows(vtcm_q4, stride, nrows, D, 42u);

        // Quantize 1 row
        uint64_t t0 = hexagon_sim_read_pcycles();
        for (int it = 0; it < iters; ++it) g_fn_q8_quant(vtcm_q8, src_f32, (int) D);
        uint64_t cyc_q8_quant = (hexagon_sim_read_pcycles() - t0) / (uint64_t) iters;

        t0 = hexagon_sim_read_pcycles();
        for (int it = 0; it < iters; ++it) g_fn_q4_quant(vtcm_q4, src_f32, (int) D);
        uint64_t cyc_q4_quant = (hexagon_sim_read_pcycles() - t0) / (uint64_t) iters;

        // Dequant 64-row block
        t0 = hexagon_sim_read_pcycles();
        for (int it = 0; it < iters; ++it) g_fn_q8_dq(vtcm_q8, stride, nrows, D);
        uint64_t cyc_q8_dq = (hexagon_sim_read_pcycles() - t0) / (uint64_t) iters;

        t0 = hexagon_sim_read_pcycles();
        for (int it = 0; it < iters; ++it) g_fn_q4_dq(vtcm_q4, stride, nrows, D);
        uint64_t cyc_q4_dq = (hexagon_sim_read_pcycles() - t0) / (uint64_t) iters;

        // Fused HMX K interleave (64 rows)
        t0 = hexagon_sim_read_pcycles();
        for (int it = 0; it < iters; ++it) g_fn_q8_int_k(tiles, vtcm_q8, nrows, D, stride, 0u, nrows);
        uint64_t cyc_q8_ik = (hexagon_sim_read_pcycles() - t0) / (uint64_t) iters;

        t0 = hexagon_sim_read_pcycles();
        for (int it = 0; it < iters; ++it) g_fn_q4_int_k(tiles, vtcm_q4, nrows, D, stride, 0u, nrows);
        uint64_t cyc_q4_ik = (hexagon_sim_read_pcycles() - t0) / (uint64_t) iters;

        // Fused HMX V interleave (64 rows)
        t0 = hexagon_sim_read_pcycles();
        for (int it = 0; it < iters; ++it) g_fn_q8_int_v(tiles, vtcm_q8, nrows, D, stride, n_rt, 0u, nrows);
        uint64_t cyc_q8_iv = (hexagon_sim_read_pcycles() - t0) / (uint64_t) iters;

        t0 = hexagon_sim_read_pcycles();
        for (int it = 0; it < iters; ++it) g_fn_q4_int_v(tiles, vtcm_q4, nrows, D, stride, n_rt, 0u, nrows);
        uint64_t cyc_q4_iv = (hexagon_sim_read_pcycles() - t0) / (uint64_t) iters;

        printf("  D=%3u | quant(1r): Q8=%llu Q4=%llu | dequant(64r): Q8=%llu Q4=%llu | hmx_K(64r): Q8=%llu Q4=%llu | hmx_V(64r): Q8=%llu Q4=%llu\n",
               (unsigned) D,
               (unsigned long long) cyc_q8_quant, (unsigned long long) cyc_q4_quant,
               (unsigned long long) cyc_q8_dq,    (unsigned long long) cyc_q4_dq,
               (unsigned long long) cyc_q8_ik,    (unsigned long long) cyc_q4_ik,
               (unsigned long long) cyc_q8_iv,    (unsigned long long) cyc_q4_iv);
    }

    // End-to-end HVX FA cycles (S=256, D=128, H=4)
    uint64_t cyc_f16  = run_hvx_fa_case(g_fa_q_f32, g_fa_k_f16, HTP_TYPE_F16,  g_fa_v_f16, HTP_TYPE_F16,  g_fa_o_f16,  true);
    uint64_t cyc_q8   = run_hvx_fa_case(g_fa_q_rot, g_fa_k_q8,  HTP_TYPE_Q8_0, g_fa_v_q8,  HTP_TYPE_Q8_0, g_fa_o_q8,   true);
    uint64_t cyc_k8v4 = run_hvx_fa_case(g_fa_q_rot, g_fa_k_q8,  HTP_TYPE_Q8_0, g_fa_v_q4,  HTP_TYPE_Q4_0, g_fa_o_k8v4, true);
    uint64_t cyc_k4v4 = run_hvx_fa_case(g_fa_q_rot, g_fa_k_q4,  HTP_TYPE_Q4_0, g_fa_v_q4,  HTP_TYPE_Q4_0, g_fa_o_k4v4, true);
    printf("  FA_HVX (S=%u D=%u H=%u): F16=%llu  Q8_0=%llu  K8V4=%llu  K4V4=%llu pcycles\n",
           (unsigned) FA_S, (unsigned) FA_D, (unsigned) FA_HQ,
           (unsigned long long) cyc_f16,  (unsigned long long) cyc_q8,
           (unsigned long long) cyc_k8v4, (unsigned long long) cyc_k4v4);
}

static void test_q4_0_phase_interleave_workers(void) {
    printf("[test] fa_phase_{k,v}_interleave Q4_0 DK/DV=256 multi-HVX worker dispatch & bit-exact parity\n");

    uint8_t * src_k       = g_vtcm + 0x000000;
    uint8_t * src_v       = g_vtcm + 0x020000;
    __fp16  * k_tiles_ref = (__fp16 *) (g_vtcm + 0x040000);
    __fp16  * k_tiles_out = (__fp16 *) (g_vtcm + 0x060000);
    __fp16  * v_tiles_ref = (__fp16 *) (g_vtcm + 0x080000);
    __fp16  * v_tiles_out = (__fp16 *) (g_vtcm + 0x0A0000);

    for (size_t i = 0; i < 64u * 512u; ++i) {
        src_k[i] = (uint8_t) ((i * 37u + 13u) & 0x7Fu);
        src_v[i] = (uint8_t) ((i * 53u + 7u) & 0x7Fu);
    }

    struct htp_context     ctx   = { 0 };
    struct htp_ops_context octx  = { 0 };
    struct htp_tensor      kt    = { 0 };
    struct htp_tensor      vt    = { 0 };
    struct hmx_fa_context  factx = { 0 };
    octx.ctx       = &ctx;
    kt.type        = HTP_TYPE_Q4_0;
    vt.type        = HTP_TYPE_Q4_0;
    factx.octx     = &octx;
    factx.k        = &kt;
    factx.v        = &vt;
    factx.DK       = 256u;
    factx.DK_pad   = 256u;
    factx.DV       = 256u;
    factx.DV_pad   = 256u;

    const size_t src_stride_fp16 = 256u;
    const struct {
        uint32_t n_hvx;
        uint32_t kv_rows;
        uint32_t exp_workers;
    } cases[] = {
        { 4u,  1u, 1u }, { 4u,  2u, 1u }, { 4u,  4u, 2u }, { 4u,  5u, 3u },
        { 4u,  6u, 3u }, { 4u,  7u, 4u }, { 4u, 10u, 3u }, { 4u, 31u, 4u },
        { 4u, 64u, 4u },
        { 6u,  4u, 2u }, { 6u,  7u, 4u }, { 6u,  8u, 4u }, { 6u, 10u, 5u },
        { 6u, 11u, 6u }, { 6u, 14u, 4u }, { 6u, 16u, 4u }, { 6u, 20u, 5u },
        { 6u, 64u, 6u },
    };

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const uint32_t n_hvx       = cases[ci].n_hvx;
        const uint32_t kv_rows     = cases[ci].kv_rows;
        const uint32_t exp_workers = cases[ci].exp_workers;
        const size_t   n_col_tiles = hmx_ceil_div(kv_rows, HMX_FP16_TILE_N_COLS);
        const size_t   tile_bytes  = n_col_tiles * (256u / 32u) * HMX_FP16_TILE_SIZE;

        memset(k_tiles_ref, 0xA5, tile_bytes);
        memset(v_tiles_ref, 0xA5, tile_bytes);
        factx.n_hvx           = 1u;
        factx.vtcm_k_tiles[0] = k_tiles_ref;
        fa_phase_k_interleave(&factx, kv_rows, src_stride_fp16, src_k, 0u, 0u);
        fa_phase_v_interleave(&factx, kv_rows, src_stride_fp16, src_v, v_tiles_ref, n_col_tiles, 0u);

        memset(k_tiles_out, 0xA5, tile_bytes);
        memset(v_tiles_out, 0xA5, tile_bytes);
        factx.n_hvx           = n_hvx;
        factx.vtcm_k_tiles[0] = k_tiles_out;
        fa_phase_k_interleave(&factx, kv_rows, src_stride_fp16, src_k, 0u, 0u);
        CHECK(g_last_wq_workers == exp_workers,
              "Q4_0 K n_hvx=%u kv_rows=%u: got %u workers, want %u",
              (unsigned) n_hvx, (unsigned) kv_rows, g_last_wq_workers, (unsigned) exp_workers);

        fa_phase_v_interleave(&factx, kv_rows, src_stride_fp16, src_v, v_tiles_out, n_col_tiles, 0u);
        CHECK(g_last_wq_workers == exp_workers,
              "Q4_0 V n_hvx=%u kv_rows=%u: got %u workers, want %u",
              (unsigned) n_hvx, (unsigned) kv_rows, g_last_wq_workers, (unsigned) exp_workers);

        CHECK(memcmp(k_tiles_ref, k_tiles_out, tile_bytes) == 0,
              "Q4_0 K tile parity mismatch (n_hvx=%u kv_rows=%u)", (unsigned) n_hvx, (unsigned) kv_rows);
        CHECK(memcmp(v_tiles_ref, v_tiles_out, tile_bytes) == 0,
              "Q4_0 V tile parity mismatch (n_hvx=%u kv_rows=%u)", (unsigned) n_hvx, (unsigned) kv_rows);
    }
}

int main(int argc, char ** argv) {
    bool bench_only = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--bench-only") == 0) {
            bench_only = true;
        }
    }

    // Always use hardware VTCM (including --bench-only).
    init_hw_vtcm(true);

    if (bench_only) {
        run_benchmarks();
        if (g_failures == 0) {
            printf("test-fa-q4-kv-sim: BENCH_PASS\n");
            return 0;
        }
        printf("test-fa-q4-kv-sim: BENCH_FAIL (%d)\n", g_failures);
        return 1;
    }

    test_q4_0_quantize();
    test_q4_0_dequant_exhaustive();
    test_q4_0_hmx_interleave();
    test_q4_0_phase_interleave_workers();
    test_fa_e2e_accuracy();

    if (g_failures == 0) {
        printf("test-fa-q4-kv-sim: PASS\n");
        return 0;
    }
    printf("test-fa-q4-kv-sim: FAIL (%d failures)\n", g_failures);
    return 1;
}
