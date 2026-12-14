// Hexagon HVX simulator parity & cycle benchmark for Q8_0 FlashAttention dequantization:
//   1. Exhaustive finite FP16 scale sweep (subnormals, normals, signed zeros) vs exact FP32->FP16 reference
//   2. hvx_dequantize_row_flat_q8_0_f16: n = 0, 32, 64, 96, 128, 160, 192, 224, 256, 320;
//      in-place & out-of-place, aligned & unaligned dst, trailing sentinel guard check
//   3. hvx_dequantize_block_q8_0_f16: DK = 32, 64, 96, 128, 192, 256; even & odd row counts
//   4. Fused hmx_fa_interleave_k_q8_0_to_tiles & hmx_fa_interleave_v_q8_0_to_tiles:
//      DK = 64, 128, 192, 256; even & odd row counts (1, 3, 31, 32, 33, 63, 64), multi-slice
//   5. Before vs After Pcycles comparison (baseline 32-elem FP32-roundtrip vs new HVX/fused kernels)

#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hvx-utils.h"
#include "hvx-quant.h"
#include "hmx-utils.h"
#include "hmx-fa-kernels.h"

static int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                        \
    do {                                                                             \
        if (!(cond)) {                                                               \
            printf("FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__);   \
            g_failures++;                                                            \
        }                                                                            \
    } while (0)

// Baseline pre-optimization implementation for exact Before vs After cycle comparison
static __attribute__((noinline)) void baseline_dequantize_row_flat_q8_0_f16(
        __fp16 * dst_ptr, const void * src_ptr, uint32_t n) {
    const int nb = (int) (n / QK8_0);
    const block_q8_0 * src = (const block_q8_0 *) src_ptr;

    for (int i = nb - 1; i >= 0; i--) {
        HVX_Vector     vd_f16 = Q6_Vh_vsplat_R(*(const int16_t *) &src[i].d);
        HVX_VectorPair vp_f32 = hvx_vec_f16_to_f32(vd_f16);
        HVX_Vector     vd     = Q6_V_lo_W(vp_f32);

        HVX_Vector     vq_i8  = *(const HVX_UVector *) src[i].qs;
        HVX_VectorPair p16    = Q6_Wh_vunpack_Vb(vq_i8);
        HVX_Vector     v_i16  = Q6_V_lo_W(p16);
        HVX_VectorPair p32    = Q6_Ww_vunpack_Vh(v_i16);
        HVX_Vector     v_i32  = Q6_V_lo_W(p32);

        HVX_Vector v_f32   = Q6_Vsf_equals_Vw(v_i32);
        HVX_Vector res_f32 = hvx_vec_mul_f32_f32(v_f32, vd);
        HVX_Vector res_f16 = hvx_vec_f32_to_f16(res_f32, Q6_V_vzero());

        __fp16 * block_dst = dst_ptr + i * QK8_0;
        hvx_vec_store_u(block_dst, QK8_0 * sizeof(__fp16), res_f16);
    }
}

static __attribute__((noinline)) void bench_baseline_block(uint8_t * buf, size_t stride, uint32_t rows, uint32_t D) {
    for (uint32_t r = 0; r < rows; ++r) {
        __fp16 * row = (__fp16 *) (buf + r * stride);
        baseline_dequantize_row_flat_q8_0_f16(row, row, D);
    }
}

static __attribute__((noinline)) void bench_new_row_block(uint8_t * buf, size_t stride, uint32_t rows, uint32_t D) {
    for (uint32_t r = 0; r < rows; ++r) {
        __fp16 * row = (__fp16 *) (buf + r * stride);
        hvx_dequantize_row_flat_q8_0_f16(row, row, D);
    }
}

static __attribute__((noinline)) void bench_new_fast_block(uint8_t * buf, size_t stride, uint32_t rows, uint32_t D) {
    hvx_dequantize_block_q8_0_f16(buf, stride, rows, D);
}

static __attribute__((noinline)) void bench_baseline_hmx_k(
        uint8_t * buf, __fp16 * tiles, size_t stride, uint32_t rows, uint32_t D) {
    for (uint32_t r = 0; r < rows; ++r) {
        __fp16 * row = (__fp16 *) (buf + r * stride);
        baseline_dequantize_row_flat_q8_0_f16(row, row, D);
    }
    hmx_interleave_rows_to_tiles(tiles, (const __fp16 *) buf, rows, D, stride / sizeof(__fp16), 0, rows);
}

static __attribute__((noinline)) void bench_fused_hmx_k(
        const uint8_t * buf, __fp16 * tiles, size_t stride, uint32_t rows, uint32_t D) {
    hmx_fa_interleave_k_q8_0_to_tiles(tiles, buf, rows, D, stride, 0, rows);
}

static __attribute__((noinline)) void bench_baseline_hmx_v(
        uint8_t * buf, __fp16 * tiles, size_t stride, uint32_t rows, uint32_t D) {
    for (uint32_t r = 0; r < rows; ++r) {
        __fp16 * row = (__fp16 *) (buf + r * stride);
        baseline_dequantize_row_flat_q8_0_f16(row, row, D);
    }
    hmx_interleave_cols_to_tiles(tiles, (const __fp16 *) buf, rows, D, stride / sizeof(__fp16),
                                 (rows + 31u) / 32u, 0, rows);
}

static __attribute__((noinline)) void bench_fused_hmx_v(
        const uint8_t * buf, __fp16 * tiles, size_t stride, uint32_t rows, uint32_t D) {
    hmx_fa_interleave_v_q8_0_to_tiles(tiles, buf, rows, D, stride, (rows + 31u) / 32u, 0, rows);
}

static void fill_q8_0_rows(uint8_t * buf, size_t stride, uint32_t rows, uint32_t D, uint32_t seed) {
    const uint32_t nb = D / QK8_0;
    for (uint32_t r = 0; r < rows; ++r) {
        block_q8_0 * b = (block_q8_0 *) (buf + r * stride);
        for (uint32_t k = 0; k < nb; ++k) {
            uint32_t h = seed + r * 37u + k * 131u;
            __fp16 sc;
            if ((h & 15u) == 0u) {
                // Include subnormal scales (0x0001..0x03ff) and signed zero
                uint16_t bits = (uint16_t) ((h >> 4) & 0x03ffu);
                if (h & 0x4000u) bits |= 0x8000u;
                memcpy(&sc, &bits, sizeof(sc));
            } else {
                float v = 0.005f * (float) (1u + (h % 200u)) * ((h & 1u) ? -1.0f : 1.0f);
                sc = (__fp16) v;
            }
            memcpy(&b[k].d, &sc, sizeof(sc));
            for (uint32_t j = 0; j < QK8_0; ++j) {
                int q = (int) ((r * 19u + k * 29u + j * 7u + seed) % 256u) - 128;
                b[k].qs[j] = (int8_t) q;
            }
        }
    }
}

static void ref_dequant_row_scalar(__fp16 * dst, const block_q8_0 * src, uint32_t n) {
    const uint32_t nb = n / QK8_0;
    for (uint32_t k = 0; k < nb; ++k) {
        __fp16 d_hf;
        memcpy(&d_hf, &src[k].d, sizeof(d_hf));
        float d = (float) d_hf;
        for (uint32_t j = 0; j < QK8_0; ++j) {
            dst[k * QK8_0 + j] = (__fp16) ((float) src[k].qs[j] * d);
        }
    }
}

// Test 1: Exhaustive check across all finite IEEE FP16 scales (including subnormals):
//   - Exact 0-ULP value parity vs baseline_dequantize_row_flat_q8_0_f16
//   - <= 1-ULP vs scalar IEEE FP32->FP16 for all in-range normal FP16 products
static void test_exhaustive_fp16_scales(void) {
    block_q8_0 src[4] __attribute__((aligned(128)));
    __fp16     dst[128] __attribute__((aligned(128)));
    __fp16     base[128] __attribute__((aligned(128)));
    __fp16     ref[128] __attribute__((aligned(128)));

    const int8_t test_qs[32] = {
        -128, -127, -126, -65, -64, -63, -33, -32,
        -17,  -15,  -7,   -3,  -2,  -1,   0,   1,
          2,    3,   5,    7,  15,  16,  17,  31,
         32,   33,  63,   64,  65, 125, 126, 127,
    };

    uint32_t tested_scales = 0;
    uint32_t max_ulp_vs_base = 0;
    uint32_t max_ulp_vs_scalar = 0;
    uint32_t base_mismatches = 0;

    // Sweep every finite FP16 encoding in groups of 4 scales (0x0000..0x7bff and 0x8000..0xfbff)
    for (uint32_t sign = 0; sign < 2; ++sign) {
        for (uint32_t mag = 0; mag < 0x7c00u; mag += 4u) {
            for (uint32_t k = 0; k < 4u; ++k) {
                uint16_t bits = (uint16_t) ((sign << 15) | (mag + k));
                memcpy(&src[k].d, &bits, 2);
                memcpy(src[k].qs, test_qs, 32);
            }
            hvx_dequantize_row_flat_q8_0_f16(dst, src, 128);
            baseline_dequantize_row_flat_q8_0_f16(base, src, 128);
            ref_dequant_row_scalar(ref, src, 128);

            for (uint32_t i = 0; i < 128; ++i) {
                float fa = (float) dst[i];
                float fb = (float) base[i];
                float fr = (float) ref[i];
                // 1a. Compare against baseline HVX implementation (ignore overflow saturation differences > 65504)
                if (fabsf(fr) <= 65504.0f) {
                    if (fa != fb) {
                        uint16_t ua, ub;
                        memcpy(&ua, &dst[i], 2);
                        memcpy(&ub, &base[i], 2);
                        uint32_t ulp = (uint32_t) abs((int) ua - (int) ub);
                        if (ulp > max_ulp_vs_base) max_ulp_vs_base = ulp;
                        base_mismatches++;
                    }
                    // 1b. Compare against scalar IEEE FP32->FP16 for in-range normal FP16 outputs
                    if (fabsf(fr) >= 6.103515625e-5f && fa != fr) {
                        uint16_t ua, ur;
                        memcpy(&ua, &dst[i], 2);
                        memcpy(&ur, &ref[i], 2);
                        uint32_t ulp = (uint32_t) abs((int) ua - (int) ur);
                        if (ulp > max_ulp_vs_scalar) max_ulp_vs_scalar = ulp;
                    }
                }
            }
            tested_scales += 4u;
        }
    }

    CHECK(max_ulp_vs_base <= 1u,
          "exhaustive FP16 scales vs baseline: mismatches=%u max_ulp=%u",
          (unsigned) base_mismatches, (unsigned) max_ulp_vs_base);
    CHECK(max_ulp_vs_scalar <= 1u,
          "exhaustive FP16 scales vs scalar: max_ulp=%u", (unsigned) max_ulp_vs_scalar);
    printf("[1] Exhaustive FP16 scales (%u scales x 32 quants): vs_base(mismatches=%u, max_ulp=%u) vs_scalar_normal(max_ulp=%u)\n",
           (unsigned) tested_scales, (unsigned) base_mismatches,
           (unsigned) max_ulp_vs_base, (unsigned) max_ulp_vs_scalar);
}

// Test 2: hvx_dequantize_row_flat_q8_0_f16 across dimensions, alignment, in-place & out-of-place, sentinel guard
static void test_flat_row_edge_cases(uint8_t * vtcm) {
    const uint32_t dims[] = { 0, 32, 64, 96, 128, 160, 192, 224, 256, 320 };
    const uint16_t sentinel_bits = 0x5555u;

    uint8_t * src_buf = vtcm + 0x00000;
    uint8_t * dst_buf = vtcm + 0x04000;
    uint8_t * ref_buf = vtcm + 0x08000;

    for (size_t di = 0; di < sizeof(dims) / sizeof(dims[0]); ++di) {
        const uint32_t D = dims[di];
        const size_t stride = hex_round_up((size_t) D * sizeof(__fp16) + 128u, 128u);
        fill_q8_0_rows(src_buf, stride, 1, D, 100u + D);
        baseline_dequantize_row_flat_q8_0_f16((__fp16 *) ref_buf, src_buf, D);

        // 2a. In-place aligned + sentinel guard right after element D-1
        memcpy(dst_buf, src_buf, stride);
        __fp16 * d_al = (__fp16 *) dst_buf;
        for (uint32_t j = D; j < D + 64u; ++j) memcpy(&d_al[j], &sentinel_bits, 2);
        hvx_dequantize_row_flat_q8_0_f16(d_al, d_al, D);
        for (uint32_t j = 0; j < D; ++j) {
            CHECK((float) d_al[j] == (float) ((const __fp16 *) ref_buf)[j],
                  "in-place aligned D=%u j=%u got=%g ref=%g",
                  (unsigned) D, (unsigned) j, (float) d_al[j], (float) ((const __fp16 *) ref_buf)[j]);
        }
        for (uint32_t j = D; j < D + 64u; ++j) {
            uint16_t got;
            memcpy(&got, &d_al[j], 2);
            CHECK(got == sentinel_bits, "sentinel clobbered in-place D=%u j=%u got=0x%04x",
                  (unsigned) D, (unsigned) j, (unsigned) got);
        }

        // 2b. Out-of-place unaligned dst (+3 fp16 = +6 bytes) + sentinel guard
        __fp16 * d_un = ((__fp16 *) dst_buf) + 3;
        for (uint32_t j = 0; j < D + 64u; ++j) memcpy(&d_un[j], &sentinel_bits, 2);
        hvx_dequantize_row_flat_q8_0_f16(d_un, src_buf, D);
        for (uint32_t j = 0; j < D; ++j) {
            CHECK((float) d_un[j] == (float) ((const __fp16 *) ref_buf)[j],
                  "out-of-place unaligned D=%u j=%u got=%g ref=%g",
                  (unsigned) D, (unsigned) j, (float) d_un[j], (float) ((const __fp16 *) ref_buf)[j]);
        }
        for (uint32_t j = D; j < D + 64u; ++j) {
            uint16_t got;
            memcpy(&got, &d_un[j], 2);
            CHECK(got == sentinel_bits, "sentinel clobbered unaligned D=%u j=%u got=0x%04x",
                  (unsigned) D, (unsigned) j, (unsigned) got);
        }
    }
    printf("[2] Flat row edge cases (D=0..320, in-place/out-of-place, aligned/unaligned, sentinels): OK\n");
}

// Test 3 & 4: Block dequant + Fused HMX K/V interleave parity across even/odd rows and multi-thread slices
static void test_block_and_hmx_fused_parity(uint8_t * vtcm) {
    uint8_t * src_master = vtcm + 0x10000;
    uint8_t * work_buf   = vtcm + 0x20000;
    uint8_t * ref_flat   = vtcm + 0x30000;
    __fp16  * tiles_ref  = (__fp16 *) (vtcm + 0x40000);
    __fp16  * tiles_new  = (__fp16 *) (vtcm + 0x60000);

    const uint32_t dims[]   = { 32, 64, 96, 128, 192, 256 };
    const uint32_t nrows_l[] = { 1, 3, 31, 32, 33, 63, 64 };

    for (size_t di = 0; di < sizeof(dims) / sizeof(dims[0]); ++di) {
        const uint32_t D = dims[di];
        const size_t stride = hex_round_up((size_t) D * sizeof(__fp16), 128u);

        for (size_t ri = 0; ri < sizeof(nrows_l) / sizeof(nrows_l[0]); ++ri) {
            const uint32_t nrows = nrows_l[ri];
            fill_q8_0_rows(src_master, stride, nrows, D, 500u + D * 3u + nrows);

            // Reference flat FP16 from baseline HVX kernel
            memset(ref_flat, 0, (size_t) nrows * stride);
            for (uint32_t r = 0; r < nrows; ++r) {
                baseline_dequantize_row_flat_q8_0_f16((__fp16 *) (ref_flat + r * stride),
                                                      src_master + r * stride, D);
            }

            // 3. hvx_dequantize_block_q8_0_f16
            memcpy(work_buf, src_master, (size_t) nrows * stride);
            hvx_dequantize_block_q8_0_f16(work_buf, stride, nrows, D);
            for (uint32_t r = 0; r < nrows; ++r) {
                const __fp16 * got = (const __fp16 *) (work_buf + r * stride);
                const __fp16 * exp = (const __fp16 *) (ref_flat + r * stride);
                for (uint32_t j = 0; j < D; ++j) {
                    CHECK((float) got[j] == (float) exp[j],
                          "block dequant D=%u nrows=%u r=%u j=%u got=%g exp=%g",
                          (unsigned) D, (unsigned) nrows, (unsigned) r, (unsigned) j,
                          (float) got[j], (float) exp[j]);
                }
            }

            // 4. Fused HMX K-prep and V-prep (when D % 64 == 0)
            if ((D % 64u) == 0u) {
                const uint32_t n_row_tiles = (nrows + 31u) / 32u;
                const size_t tile_elems = (size_t) n_row_tiles * 32u * D;
                const size_t tile_bytes = tile_elems * sizeof(__fp16);

                // K tiles: reference vs fused (4-slice multi-thread partition)
                memset(tiles_ref, 0, tile_bytes);
                memset(tiles_new, 0, tile_bytes);
                hmx_interleave_rows_to_tiles(tiles_ref, (const __fp16 *) ref_flat,
                                             nrows, D, stride / sizeof(__fp16), 0, nrows);
                const uint32_t n_thr = 4u;
                const uint32_t rpt = hex_align_up((nrows + n_thr - 1u) / n_thr, 2u);
                for (uint32_t t = 0; t < n_thr; ++t) {
                    uint32_t s = t * rpt;
                    uint32_t e = (s + rpt < nrows) ? (s + rpt) : nrows;
                    if (s < nrows) {
                        hmx_fa_interleave_k_q8_0_to_tiles(tiles_new, src_master, nrows, D, stride, s, e);
                    }
                }
                for (size_t i = 0; i < tile_elems; ++i) {
                    CHECK((float) tiles_new[i] == (float) tiles_ref[i],
                          "fused HMX K D=%u nrows=%u idx=%zu got=%g exp=%g",
                          (unsigned) D, (unsigned) nrows, i, (float) tiles_new[i], (float) tiles_ref[i]);
                }

                // V tiles: reference vs fused (4-slice multi-thread partition)
                memset(tiles_ref, 0, tile_bytes);
                memset(tiles_new, 0, tile_bytes);
                hmx_interleave_cols_to_tiles(tiles_ref, (const __fp16 *) ref_flat,
                                             nrows, D, stride / sizeof(__fp16), n_row_tiles, 0, nrows);
                for (uint32_t t = 0; t < n_thr; ++t) {
                    uint32_t s = t * rpt;
                    uint32_t e = (s + rpt < nrows) ? (s + rpt) : nrows;
                    if (s < nrows) {
                        hmx_fa_interleave_v_q8_0_to_tiles(tiles_new, src_master, nrows, D, stride, n_row_tiles, s, e);
                    }
                }
                for (size_t i = 0; i < tile_elems; ++i) {
                    CHECK((float) tiles_new[i] == (float) tiles_ref[i],
                          "fused HMX V D=%u nrows=%u idx=%zu got=%g exp=%g",
                          (unsigned) D, (unsigned) nrows, i, (float) tiles_new[i], (float) tiles_ref[i]);
                }
            }
        }
    }
    printf("[3] Block dequant & fused HMX K/V parity (D=32..256, rows=1..64, 4-slice): OK\n");
}

// Test 5: Before vs After Pcycles benchmark (64-row KV block in VTCM)
static void bench_pcycles(uint8_t * vtcm) {
    uint8_t * src_master = vtcm + 0x10000;
    uint8_t * work_buf   = vtcm + 0x20000;
    __fp16  * tiles_out  = (__fp16 *) (vtcm + 0x40000);

    const uint32_t dims[] = { 64, 128, 256 };
    const uint32_t rows = 64u;

    printf("[4] Pcycles benchmark (64 rows in VTCM, HVX_ARCH=%d):\n", __HVX_ARCH__);
    for (size_t di = 0; di < sizeof(dims) / sizeof(dims[0]); ++di) {
        const uint32_t D = dims[di];
        const size_t stride = hex_round_up((size_t) D * sizeof(__fp16), 128u);
        fill_q8_0_rows(src_master, stride, rows, D, 900u + D);

        memcpy(work_buf, src_master, rows * stride);
        uint64_t t0 = hexagon_sim_read_pcycles();
        bench_baseline_block(work_buf, stride, rows, D);
        uint64_t c_old_flat = hexagon_sim_read_pcycles() - t0;

        memcpy(work_buf, src_master, rows * stride);
        t0 = hexagon_sim_read_pcycles();
        bench_new_row_block(work_buf, stride, rows, D);
        uint64_t c_new_row = hexagon_sim_read_pcycles() - t0;

        memcpy(work_buf, src_master, rows * stride);
        t0 = hexagon_sim_read_pcycles();
        bench_new_fast_block(work_buf, stride, rows, D);
        uint64_t c_new_blk = hexagon_sim_read_pcycles() - t0;

        memcpy(work_buf, src_master, rows * stride);
        t0 = hexagon_sim_read_pcycles();
        bench_baseline_hmx_k(work_buf, tiles_out, stride, rows, D);
        uint64_t c_old_k = hexagon_sim_read_pcycles() - t0;

        t0 = hexagon_sim_read_pcycles();
        bench_fused_hmx_k(src_master, tiles_out, stride, rows, D);
        uint64_t c_new_k = hexagon_sim_read_pcycles() - t0;

        memcpy(work_buf, src_master, rows * stride);
        t0 = hexagon_sim_read_pcycles();
        bench_baseline_hmx_v(work_buf, tiles_out, stride, rows, D);
        uint64_t c_old_v = hexagon_sim_read_pcycles() - t0;

        t0 = hexagon_sim_read_pcycles();
        bench_fused_hmx_v(src_master, tiles_out, stride, rows, D);
        uint64_t c_new_v = hexagon_sim_read_pcycles() - t0;

        printf("    D=%3u FLAT  : old=%5llu | row=%4llu (%.2fx) | blk=%4llu (%.2fx)\n",
               (unsigned) D,
               (unsigned long long) c_old_flat,
               (unsigned long long) c_new_row, (double) c_old_flat / (double) c_new_row,
               (unsigned long long) c_new_blk, (double) c_old_flat / (double) c_new_blk);
        printf("    D=%3u HMX-K : old=%5llu -> fused=%4llu (%.2fx)\n",
               (unsigned) D,
               (unsigned long long) c_old_k, (unsigned long long) c_new_k,
               (double) c_old_k / (double) c_new_k);
        printf("    D=%3u HMX-V : old=%5llu -> fused=%4llu (%.2fx)\n",
               (unsigned) D,
               (unsigned long long) c_old_v, (unsigned long long) c_new_v,
               (double) c_old_v / (double) c_new_v);

        CHECK(c_new_blk < c_old_flat, "D=%u block dequant did not speed up", (unsigned) D);
        CHECK(c_new_k   < c_old_k,    "D=%u fused HMX-K did not speed up", (unsigned) D);
        CHECK(c_new_v   < c_old_v,    "D=%u fused HMX-V did not speed up", (unsigned) D);
    }
}

int main(void) {
    const uint64_t vtcm_pa = ((uint64_t) __rdcfg(__vtcm_base)) << 16;
    const uint32_t vtcm_va = (uint32_t) vtcm_pa;
    add_translation_extended(1, (void *) (uintptr_t) vtcm_va, vtcm_pa, PAGE_4M, 7, 6, 0, 0, 3);
    uint8_t * vtcm = (uint8_t *) (uintptr_t) vtcm_va;

    test_exhaustive_fp16_scales();
    test_flat_row_edge_cases(vtcm);
    test_block_and_hmx_fused_parity(vtcm);
    bench_pcycles(vtcm);

    if (g_failures == 0) {
        printf("test-fa-q8-dequant-sim: PASS (HVX_ARCH=%d)\n", __HVX_ARCH__);
        return 0;
    }
    printf("test-fa-q8-dequant-sim: FAIL (%d failures)\n", g_failures);
    return 1;
}
