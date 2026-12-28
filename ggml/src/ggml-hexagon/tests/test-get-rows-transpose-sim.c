// Multi-arch Hexagon simulator (v73, v75, v79, v81, v85) numerical parity,
// edge-case, and real HW-VTCM timing benchmark for:
//   1. hvx_dequantize_row_flat_{q4_0,q8_0,f16}_f32 (4-block vdelta/vrdelta HVX)
//   2. hvx_dequantize_row_tiled_q4_0_f32 (4-k_tile batched + 2-op vrdelta gather4)
//   3. hvx_transpose_32x32_f32_{aa,ua} (5-stage vshuff) & op_cpy(TRANSPOSE)
//   4. op_get_rows(TILED) tile-grouped + duplicate-deduped path
//   5. op_get_rows(TRANSPOSE) fused GET_ROWS -> [RESHAPE] -> TRANSPOSE -> CONT
//
// Modes:
//   default : Full numerical parity & edge-case suite (run without --timing)
//   --bench : Real HW-VTCM (__rdcfg(__vtcm_base) + add_translation_extended)
//             before-vs-after pcycle benchmark (run with --timing)

#include <hexagon_sim_timer.h>
#include <hexagon_standalone.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ggml-common.h"
#include "hex-common.h"
#include "hex-fastdiv.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "hvx-utils.h"
#include "hvx-copy.h"
#include "hvx-quant.h"
#include "get-rows-ops.h"
#include "cpy-ops.h"

extern int op_get_rows(struct htp_ops_context * octx);
extern int op_cpy(struct htp_ops_context * octx);

extern uint64_t g_sim_dma_read_bytes;
extern uint64_t g_sim_dma_write_bytes;
extern uint8_t * g_sim_vtcm_lo;
extern uint8_t * g_sim_vtcm_hi;

void work_queue_run(struct work_queue * q, work_queue_func_t fn, void * data, unsigned int n_workers) {
    (void) q;
    dma_queue dq = { 0 };
    struct htp_thread_trace tr = { 0 };
    htp_thread_t th = { &dq, &tr };
    for (unsigned int ith = 0; ith < n_workers; ++ith) {
        fn(&th, n_workers, ith, data);
    }
}

static uint32_t g_rng = 0x20261222u;

static uint32_t rng_u32(void) {
    uint32_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng = x;
    return x;
}

static float rng_f32(float lo, float hi) {
    const float u = (float) (rng_u32() & 0x00ffffffu) / (float) 0x01000000u;
    return lo + (hi - lo) * u;
}

static uint16_t f32_to_f16_bits(float x) {
    __fp16 h = (__fp16) x;
    uint16_t bits = 0;
    memcpy(&bits, &h, sizeof(bits));
    return bits;
}

static float f16_bits_to_f32(uint16_t bits) {
    __fp16 h;
    memcpy(&h, &bits, sizeof(h));
    return (float) h;
}

static void ref_dequant_q4_0_f32(float * dst, const block_q4_0 * src, uint32_t n) {
    const uint32_t nb = n / QK4_0;
    for (uint32_t i = 0; i < nb; ++i) {
        const float d = f16_bits_to_f32(src[i].d);
        for (uint32_t j = 0; j < 16; ++j) {
            const int x0 = (src[i].qs[j] & 0x0F) - 8;
            const int x1 = (src[i].qs[j] >> 4) - 8;
            dst[i * 32 + j +  0] = (float) x0 * d;
            dst[i * 32 + j + 16] = (float) x1 * d;
        }
    }
}

static void ref_dequant_q8_0_f32(float * dst, const block_q8_0 * src, uint32_t n) {
    const uint32_t nb = n / QK8_0;
    for (uint32_t i = 0; i < nb; ++i) {
        const float d = f16_bits_to_f32(src[i].d);
        for (uint32_t j = 0; j < 32; ++j) {
            dst[i * 32 + j] = (float) src[i].qs[j] * d;
        }
    }
}

static void ref_dequant_f16_f32(float * dst, const uint16_t * src, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) {
        dst[i] = f16_bits_to_f32(src[i]);
    }
}

// Pack 32 flat Q4_0 rows of width D into 1 column tile of n_k_tiles * 576B.
// Matches hvx_dequantize_row_tiled_q4_0_f32 layout:
//   For each k_tile (32 cols):
//     4 vectors (512B): plane p in [0..3], byte [32*g + row] holds packed nibbles
//       for col pair (c0, c1) where lo nibble = col (8*p + 2*g), hi nibble = col (8*p + 2*g + 1)
//       Wait: hvx_tiled_q4_0_gather_16b gathers 4 bytes (g=0..3) from plane p at offsets row + 32*g,
//       interleaves planes p=0..3 into bytes 0..15 of vq:
//         g0 = [tile[0][row], tile[0][row+32], tile[0][row+64], tile[0][row+96]]
//         g01 = vshuff(-4)(g1, g0) -> [g0(4B), g1(4B)]
//         vq[0..15] = [g0(4B), g1(4B), g2(4B), g3(4B)]
//       Then lo = vq & 0xF, hi = vq >> 4, vshuff(-1)(hi, lo) -> [lo[0], hi[0], lo[1], hi[1], ...]
//       So byte b in [0..15] of vq corresponds to cols (2*b, 2*b+1):
//         plane p = b / 4, g = b % 4 -> tile[p*128 + g*32 + row] = (q(2*b) & 0xF) | (q(2*b+1) << 4).
//     scale vector (64B at offset 512): ((uint16_t *)(tile + 512))[row] = d_f16.
static void pack_tiled_q4_0_col_tile(
        uint8_t * col_tile_dst,
        const block_q4_0 * flat_rows,
        uint32_t D,
        uint32_t n_rows_valid) {
    const uint32_t n_k_tiles = D / 32u;
    const uint32_t tile_size = 576u;
    memset(col_tile_dst, 0, (size_t) n_k_tiles * tile_size);

    for (uint32_t k = 0; k < n_k_tiles; ++k) {
        uint8_t * tile = col_tile_dst + (size_t) k * tile_size;
        uint16_t * scales = (uint16_t *) (tile + 512u);
        for (uint32_t r = 0; r < n_rows_valid; ++r) {
            const block_q4_0 * blk = &flat_rows[(size_t) r * n_k_tiles + k];
            scales[r] = blk->d;
            uint8_t q[32];
            for (uint32_t j = 0; j < 16; ++j) {
                q[j +  0] = blk->qs[j] & 0x0Fu;
                q[j + 16] = (blk->qs[j] >> 4) & 0x0Fu;
            }
            for (uint32_t b = 0; b < 16; ++b) {
                const uint32_t p = b >> 2;
                const uint32_t g = b & 3u;
                tile[p * 128u + g * 32u + r] = (uint8_t) (q[2u * b] | (q[2u * b + 1u] << 4));
            }
        }
    }
}

static uint8_t * map_hw_vtcm(void) {
    static uint8_t * s_vtcm = NULL;
    if (!s_vtcm) {
        const uint64_t vtcm_pa = ((uint64_t) __rdcfg(__vtcm_base)) << 16;
        const uint32_t vtcm_va = (uint32_t) vtcm_pa;
        add_translation_extended(1, (void *) (uintptr_t) vtcm_va, vtcm_pa, PAGE_4M, 7, 6, 0, 0, 3);
        s_vtcm = (uint8_t *) (uintptr_t) vtcm_va;
    }
    return s_vtcm;
}

static int check_f32_arrays(const char * tag, const float * got, const float * ref, uint32_t n, float tol) {
    float max_err = 0.0f;
    float max_rel = 0.0f;
    uint32_t bad_nan = 0;
    uint32_t bad_tol = 0;
    for (uint32_t i = 0; i < n; ++i) {
        if (!isfinite(got[i]) || !isfinite(ref[i])) {
            bad_nan++;
            continue;
        }
        const float d = fabsf(got[i] - ref[i]);
        const float a = fabsf(ref[i]);
        const float r = (a > 0.0f) ? (d / a) : d;
        if (d > max_err) max_err = d;
        if (r > max_rel) max_rel = r;
        const float eff_tol = (tol > 0.0f) ? (tol + 2e-6f * a) : 0.0f;
        if (d > eff_tol) {
            if (bad_tol < 4) {
                fprintf(stderr, "  MISMATCH [%s] idx=%u got=%.8g ref=%.8g diff=%.3e rel=%.3e\n",
                        tag, (unsigned) i, got[i], ref[i], d, r);
            }
            bad_tol++;
        }
    }
    if (bad_nan > 0 || bad_tol > 0) {
        fprintf(stderr, "FAIL [%s]: bad_nan=%u bad_tol=%u max_err=%.3e max_rel=%.3e (tol=%.3e)\n",
                tag, (unsigned) bad_nan, (unsigned) bad_tol, max_err, max_rel, tol);
        return 1;
    }
    printf("  [v%d] %-38s n=%6u max_err=%.2e max_rel=%.2e PASS\n",
           __HVX_ARCH__, tag, (unsigned) n, max_err, max_rel);
    return 0;
}

static void init_tensor_2d(struct htp_tensor * t, void * data, uint32_t type, uint32_t ne0, uint32_t ne1,
                           uint32_t nb0, uint32_t nb1) {
    memset(t, 0, sizeof(*t));
    t->data  = (uint64_t) (uintptr_t) data;
    t->type  = type;
    t->ne[0] = ne0;
    t->ne[1] = ne1;
    t->ne[2] = 1;
    t->ne[3] = 1;
    t->nb[0] = nb0;
    t->nb[1] = nb1;
    t->nb[2] = nb1 * ne1;
    t->nb[3] = t->nb[2];
    t->size  = t->nb[3];
}

// =============================================================================
// Baseline (pre-optimization) kernels for apples-to-apples HW-VTCM timing bench
// =============================================================================
static __attribute__((noinline)) void bench_old_flat_q4_0_f32(float * restrict dst, const void * restrict src_v, uint32_t n) {
    const block_q4_0 * restrict src = (const block_q4_0 *) src_v;
    const HVX_Vector mask_low = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v_eight  = Q6_Vb_vsplat_R(8);
    const uint32_t nb = n / QK4_0;
    for (uint32_t i = 0; i < nb; ++i) {
        const uint16_t d_bits = src[i].d;
        const HVX_Vector d_hf = Q6_Vh_vsplat_R((int32_t) d_bits);
        const HVX_Vector d_f32 = Q6_V_lo_W(hvx_vec_f16_to_f32(d_hf));
        const HVX_Vector raw = hvx_vmemu(src[i].qs);
        const HVX_Vector lo = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(raw, mask_low), v_eight);
        const HVX_Vector hi = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(raw, 4), v_eight);
        const HVX_Vector q32 = Q6_V_vmux_QVV(Q6_Q_vsetq_R(16), lo, Q6_V_vror_VR(hi, 112));
        const HVX_VectorPair p16 = Q6_Wh_vunpack_Vb(q32);
        const HVX_VectorPair p32 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
        hvx_vmem(dst + i * 32) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_lo_W(p32)), d_f32);
    }
}

static __attribute__((noinline)) void bench_old_flat_q8_0_f32(float * restrict dst, const void * restrict src_v, uint32_t n) {
    const block_q8_0 * restrict src = (const block_q8_0 *) src_v;
    const uint32_t nb = n / QK8_0;
    for (uint32_t i = 0; i < nb; ++i) {
        const uint16_t d_bits = src[i].d;
        const HVX_Vector d_hf = Q6_Vh_vsplat_R((int32_t) d_bits);
        const HVX_Vector d_f32 = Q6_V_lo_W(hvx_vec_f16_to_f32(d_hf));
        const HVX_Vector raw = hvx_vmemu(src[i].qs);
        const HVX_VectorPair p16 = Q6_Wh_vunpack_Vb(raw);
        const HVX_VectorPair p32 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
        hvx_vmem(dst + i * 32) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_lo_W(p32)), d_f32);
    }
}

static __attribute__((noinline)) void bench_old_flat_f16_f32(float * restrict dst, const void * restrict src_v, uint32_t n) {
    const __fp16 * restrict src = (const __fp16 *) src_v;
    for (uint32_t i = 0; i < n; i += 32) {
        const HVX_Vector v = hvx_vmemu(src + i);
        hvx_vmem(dst + i) = Q6_V_lo_W(hvx_vec_f16_to_f32(v));
    }
}

static inline HVX_Vector old_gather4(HVX_Vector v, uint32_t row) {
    const HVX_VectorPred first1 = Q6_Q_vsetq_R(1);
    HVX_Vector r = Q6_V_vror_VR(v, row);
    HVX_Vector res = r;
    r = Q6_V_vror_VR(r, 32); res = Q6_V_vmux_QVV(first1, r, Q6_V_vror_VR(res, 127));
    r = Q6_V_vror_VR(r, 32); res = Q6_V_vmux_QVV(first1, r, Q6_V_vror_VR(res, 127));
    r = Q6_V_vror_VR(r, 32); res = Q6_V_vmux_QVV(first1, r, Q6_V_vror_VR(res, 127));
    return Q6_V_vror_VR(res, 3);
}

static __attribute__((noinline)) void bench_old_tiled_q4_0_f32(
        float * restrict dst_spad, const uint8_t * restrict src_spad,
        uint32_t n_k_tiles, uint32_t tile_stride, uint32_t row) {
    const HVX_Vector v_0f    = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v_eight = Q6_Vb_vsplat_R(8);
    for (uint32_t k = 0; k < n_k_tiles; ++k) {
        const uint8_t * tile = src_spad + k * tile_stride;
        HVX_Vector g0 = old_gather4(hvx_vmem(tile + 0 * VLEN), row);
        HVX_Vector g1 = old_gather4(hvx_vmem(tile + 1 * VLEN), row);
        HVX_Vector g2 = old_gather4(hvx_vmem(tile + 2 * VLEN), row);
        HVX_Vector g3 = old_gather4(hvx_vmem(tile + 3 * VLEN), row);
        HVX_Vector g01 = Q6_V_lo_W(Q6_W_vshuff_VVR(g1, g0, -4));
        HVX_Vector g23 = Q6_V_lo_W(Q6_W_vshuff_VVR(g3, g2, -4));
        HVX_Vector vq  = Q6_V_lo_W(Q6_W_vshuff_VVR(g23, g01, -8));
        HVX_Vector lo = Q6_V_vand_VV(vq, v_0f);
        HVX_Vector hi = Q6_Vub_vlsr_VubR(vq, 4);
        vq = Q6_Vb_vsub_VbVb(Q6_V_lo_W(Q6_W_vshuff_VVR(hi, lo, -1)), v_eight);
        const HVX_Vector scales   = hvx_vmem(tile + 512);
        const HVX_Vector scale_hf = hvx_vec_repl_f16(Q6_V_vror_VR(scales, 2 * row));
        const HVX_Vector scale    = Q6_V_lo_W(hvx_vec_f16_to_f32(scale_hf));
        const HVX_VectorPair p16  = Q6_Wh_vunpack_Vb(vq);
        const HVX_VectorPair p32  = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
        hvx_vmem(dst_spad + k * 32) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_lo_W(p32)), scale);
    }
}

static __attribute__((noinline)) void bench_old_vgather_32x32_f32(
        uint8_t * restrict dst, uint32_t dst_stride,
        const uint8_t * restrict src, uint32_t src_stride,
        HVX_Vector voff, uint32_t region) {
    for (uint32_t k = 0; k < 32; ++k) {
        Q6_vgather_ARMVw((HVX_Vector *) (dst + k * dst_stride), (size_t) (src + k * 4), region, voff);
    }
    hvx_gather_sync((HVX_Vector *) (dst + 31 * dst_stride));
}

// =============================================================================
// Functional parity test suite
// =============================================================================
static int test_flat_and_tiled_dequant(void) {
    int errs = 0;
    const uint32_t dims[] = { 32, 64, 96, 128, 160, 192, 224, 256, 320, 384, 448, 512, 2048 };
    const int n_dims = (int) (sizeof(dims) / sizeof(dims[0]));

    static block_q4_0 flat_q4[64] __attribute__((aligned(128)));
    static block_q8_0 flat_q8[64] __attribute__((aligned(128)));
    static uint16_t   flat_f16[2048] __attribute__((aligned(128)));
    static float      got[2048 + 32] __attribute__((aligned(128)));
    static float      ref[2048] __attribute__((aligned(128)));

    const uint16_t edge_scales[] = {
        0x0000u, // +0.0
        0x8000u, // -0.0
        0x0001u, // smallest subnormal
        0x03FFu, // largest subnormal
        0x3C00u, // +1.0
        0xBC00u, // -1.0
        0x5640u, // +100.0
        0xD640u, // -100.0
    };

    const float q_tol = (__HVX_ARCH__ >= 79) ? 0.0f : 1e-5f;

    for (int di = 0; di < n_dims; ++di) {
        const uint32_t D  = dims[di];
        const uint32_t nb = D / 32u;
        for (uint32_t b = 0; b < nb; ++b) {
            flat_q4[b].d = (b < 8) ? edge_scales[b] : f32_to_f16_bits(rng_f32(-2.0f, 2.0f));
            flat_q8[b].d = (b < 8) ? edge_scales[b] : f32_to_f16_bits(rng_f32(-2.0f, 2.0f));
            for (uint32_t j = 0; j < 16; ++j) {
                flat_q4[b].qs[j] = (uint8_t) (rng_u32() & 0xFFu);
            }
            for (uint32_t j = 0; j < 32; ++j) {
                flat_q8[b].qs[j] = (int8_t) ((int) (rng_u32() & 0xFFu) - 128);
            }
        }
        for (uint32_t i = 0; i < D; ++i) {
            flat_f16[i] = (i < 8) ? edge_scales[i] : f32_to_f16_bits(rng_f32(-50.0f, 50.0f));
        }

        // Guard canary after D elements
        for (uint32_t i = 0; i < 32; ++i) got[D + i] = -12345.0f;

        char tag[64];
        snprintf(tag, sizeof(tag), "flat_q4_0_D%u", (unsigned) D);
        hvx_dequantize_row_flat_q4_0_f32(got, flat_q4, D);
        ref_dequant_q4_0_f32(ref, flat_q4, D);
        errs += check_f32_arrays(tag, got, ref, D, q_tol);
        for (uint32_t i = 0; i < 32; ++i) {
            if (got[D + i] != -12345.0f) { fprintf(stderr, "FAIL [%s]: canary overwrite at +%u\n", tag, (unsigned) i); errs++; break; }
        }

        snprintf(tag, sizeof(tag), "flat_q8_0_D%u", (unsigned) D);
        hvx_dequantize_row_flat_q8_0_f32(got, flat_q8, D);
        ref_dequant_q8_0_f32(ref, flat_q8, D);
        errs += check_f32_arrays(tag, got, ref, D, q_tol);

        snprintf(tag, sizeof(tag), "flat_f16_D%u", (unsigned) D);
        hvx_dequantize_row_flat_f16_f32(got, flat_f16, D);
        ref_dequant_f16_f32(ref, flat_f16, D);
        errs += check_f32_arrays(tag, got, ref, D, 0.0f);
    }

    // Tiled Q4_0 parity across ALL 32 rows and multiple k_tile counts (including non-multiple-of-4)
    const uint32_t tiled_dims[] = { 32, 96, 128, 160, 256, 2048 };
    static block_q4_0 rows32[32 * 64] __attribute__((aligned(128)));
    static uint8_t    tiled_buf[64 * 640] __attribute__((aligned(128)));
    for (int ti = 0; ti < (int) (sizeof(tiled_dims) / sizeof(tiled_dims[0])); ++ti) {
        const uint32_t D         = tiled_dims[ti];
        const uint32_t n_k_tiles = D / 32u;
        const uint32_t tile_stride = 640u; // padded to 128B
        for (uint32_t r = 0; r < 32; ++r) {
            for (uint32_t k = 0; k < n_k_tiles; ++k) {
                block_q4_0 * b = &rows32[r * n_k_tiles + k];
                b->d = f32_to_f16_bits(rng_f32(-3.0f, 3.0f));
                for (uint32_t j = 0; j < 16; ++j) b->qs[j] = (uint8_t) (rng_u32() & 0xFFu);
            }
        }
        // Pack into 640B-strided VTCM format
        static uint8_t packed_compact[64 * 576] __attribute__((aligned(128)));
        pack_tiled_q4_0_col_tile(packed_compact, rows32, D, 32);
        for (uint32_t k = 0; k < n_k_tiles; ++k) {
            memcpy(tiled_buf + k * tile_stride, packed_compact + k * 576u, 576u);
        }
        for (uint32_t r = 0; r < 32; ++r) {
            hvx_dequantize_row_tiled_q4_0_f32(got, tiled_buf, n_k_tiles, tile_stride, r);
            ref_dequant_q4_0_f32(ref, &rows32[r * n_k_tiles], D);
            for (uint32_t i = 0; i < D; ++i) {
                if (!isfinite(got[i]) || fabsf(got[i] - ref[i]) > 1e-5f) {
                    fprintf(stderr, "FAIL [tiled_q4_0 D=%u row=%u i=%u]: got=%.6g ref=%.6g\n",
                            (unsigned) D, (unsigned) r, (unsigned) i, got[i], ref[i]);
                    return errs + 1;
                }
            }
        }
        printf("  [v%d] tiled_q4_0_D%-4u (all 32 rows)       n=%6u PASS\n",
               __HVX_ARCH__, (unsigned) D, (unsigned) (32u * D));
    }

    return errs;
}

static int test_transpose_kernels_and_op_cpy(void) {
    int errs = 0;

    // 1. Direct unit test of hvx_transpose_32x32_f32_aa and _ua
    static float mat_in[32 * 36]  __attribute__((aligned(128)));
    static float mat_out[32 * 32] __attribute__((aligned(128)));
    for (uint32_t r = 0; r < 32; ++r) {
        for (uint32_t c = 0; c < 32; ++c) {
            mat_in[r * 32 + c] = (float) (r * 1000 + c) + 0.25f;
        }
    }
    memset(mat_out, 0, sizeof(mat_out));
    hvx_transpose_32x32_f32_aa((uint8_t *) mat_out, 32 * 4, (const uint8_t *) mat_in, 32 * 4);
    for (uint32_t r = 0; r < 32; ++r) {
        for (uint32_t c = 0; c < 32; ++c) {
            const float exp = (float) (c * 1000 + r) + 0.25f;
            if (mat_out[r * 32 + c] != exp) {
                fprintf(stderr, "FAIL [transpose_32x32_aa] (%u,%u) got=%.3f exp=%.3f\n", (unsigned) r, (unsigned) c, mat_out[r * 32 + c], exp);
                return 1;
            }
        }
    }
    printf("  [v%d] hvx_transpose_32x32_f32_aa             bit-exact PASS\n", __HVX_ARCH__);

    // Unaligned stride (33 floats = 132B)
    for (uint32_t r = 0; r < 32; ++r) {
        for (uint32_t c = 0; c < 32; ++c) {
            mat_in[r * 33 + c] = (float) (r * 1000 + c) - 0.5f;
        }
    }
    memset(mat_out, 0, sizeof(mat_out));
    hvx_transpose_32x32_f32_ua((uint8_t *) mat_out, 32 * 4, (const uint8_t *) mat_in, 33 * 4);
    for (uint32_t r = 0; r < 32; ++r) {
        for (uint32_t c = 0; c < 32; ++c) {
            const float exp = (float) (c * 1000 + r) - 0.5f;
            if (mat_out[r * 32 + c] != exp) {
                fprintf(stderr, "FAIL [transpose_32x32_ua] (%u,%u) got=%.3f exp=%.3f\n", (unsigned) r, (unsigned) c, mat_out[r * 32 + c], exp);
                return 1;
            }
        }
    }
    printf("  [v%d] hvx_transpose_32x32_f32_ua             bit-exact PASS\n", __HVX_ARCH__);

    // 2. End-to-end op_cpy(HTP_COPY_KERNEL_TRANSPOSE): aligned 32x, non-32x edge tail, and 3D batch
    const uint32_t shapes[][3] = {
        { 128, 128, 1 },
        { 128, 128, 2 },
        { 100,  70, 1 },
        { 140,  70, 2 },
    };
    const size_t vtcm_sz = 4u * 1024u * 1024u;
    uint8_t * vtcm_buf = map_hw_vtcm();
    static dma_queue ctx_dma0;
    memset(&ctx_dma0, 0, sizeof(ctx_dma0));
    struct htp_context ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.vtcm_base = vtcm_buf;
    ctx.vtcm_size = vtcm_sz;
    ctx.n_hvx     = 4;
    ctx.n_hvx_div = init_fastdiv_values(4);
    ctx.mdev.count = 1;
    ctx.dma[0]    = &ctx_dma0;

    for (int si = 0; si < (int) (sizeof(shapes) / sizeof(shapes[0])); ++si) {
        const uint32_t N0 = shapes[si][0]; // dst ne0 (src ne1)
        const uint32_t D  = shapes[si][1]; // dst ne1 (src ne0)
        const uint32_t B  = shapes[si][2];
        const size_t   nel = (size_t) N0 * D * B;
        float * src_buf = (float *) memalign(128, nel * sizeof(float));
        float * dst_buf = (float *) memalign(128, nel * sizeof(float));
        float * ref_buf = (float *) memalign(128, nel * sizeof(float));

        for (size_t i = 0; i < nel; ++i) {
            src_buf[i] = rng_f32(-10.0f, 10.0f);
            dst_buf[i] = -999.0f;
        }
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t m = 0; m < N0; ++m) {
                for (uint32_t d = 0; d < D; ++d) {
                    ref_buf[(size_t) b * N0 * D + (size_t) d * N0 + m] =
                        src_buf[(size_t) b * N0 * D + (size_t) m * D + d];
                }
            }
        }

        // Transposed view src0: shape [N0, D, B], nb0 = D*4, nb1 = 4, nb2 = N0*D*4
        struct htp_tensor src0, dst;
        memset(&src0, 0, sizeof(src0));
        memset(&dst,  0, sizeof(dst));
        src0.data = (uint64_t) (uintptr_t) src_buf;
        src0.type = HTP_TYPE_F32;
        src0.ne[0] = N0; src0.ne[1] = D; src0.ne[2] = B; src0.ne[3] = 1;
        src0.nb[0] = D * 4; src0.nb[1] = 4; src0.nb[2] = N0 * D * 4; src0.nb[3] = src0.nb[2] * B;

        dst.data = (uint64_t) (uintptr_t) dst_buf;
        dst.type = HTP_TYPE_F32;
        dst.ne[0] = N0; dst.ne[1] = D; dst.ne[2] = B; dst.ne[3] = 1;
        dst.nb[0] = 4; dst.nb[1] = N0 * 4; dst.nb[2] = N0 * D * 4; dst.nb[3] = dst.nb[2] * B;

        struct htp_copy_transpose_params tp;
        memset(&tp, 0, sizeof(tp));
        tp.elem_size = 4;
        tp.ne[0] = N0; tp.ne[1] = D; tp.ne[2] = B;
        tp.src_nb[0] = D * 4; tp.src_nb[1] = N0 * D * 4; tp.src_nb[2] = 0;
        tp.dst_nb[0] = N0 * 4; tp.dst_nb[1] = N0 * D * 4; tp.dst_nb[2] = 0;
        tp.packed = 0;

        uint64_t vtcm_need = 0;
        for (uint32_t blk_bytes = HTP_COPY_TRANSPOSE_BLK_BYTES; ; blk_bytes /= 2) {
            if (!htp_copy_transpose_layout_build(&tp, blk_bytes)) {
                fprintf(stderr, "FAIL: layout build failed\n");
                return 1;
            }
            vtcm_need = (uint64_t) ctx.n_hvx * 2 * (tp.in_buf_size + tp.out_buf_size);
            if (vtcm_need <= ctx.vtcm_size) break;
        }
        tp.total_tiles = tp.n0b * tp.nkb * tp.ne[2];
        tp.div_nkb     = init_fastdiv_values(tp.nkb);
        tp.div_n0b     = init_fastdiv_values(tp.n0b);
        tp.div_ne2     = init_fastdiv_values(tp.ne[2]);

        struct htp_ops_context octx;
        memset(&octx, 0, sizeof(octx));
        octx.ctx    = &ctx;
        octx.op     = HTP_OP_CPY;
        octx.src[0] = &src0;
        octx.dst    = &dst;

        struct htp_copy_kernel_params * kp = (struct htp_copy_kernel_params *) octx.kernel_params;
        kp->kernel_type    = HTP_COPY_KERNEL_TRANSPOSE;
        kp->src0_type_size = 4;
        kp->dst_type_size  = 4;
        kp->n_hvx          = (uint8_t) ctx.n_hvx;
        kp->vtcm_size      = (uint32_t) vtcm_need;
        kp->u.transpose    = tp;

        const int st = op_cpy(&octx);
        if (st != HTP_STATUS_OK) {
            fprintf(stderr, "FAIL [op_cpy transpose %ux%ux%u]: st=%d\n", (unsigned) N0, (unsigned) D, (unsigned) B, st);
            errs++;
        } else {
            char tag[64];
            snprintf(tag, sizeof(tag), "op_cpy_transpose_%ux%ux%u", (unsigned) N0, (unsigned) D, (unsigned) B);
            errs += check_f32_arrays(tag, dst_buf, ref_buf, (uint32_t) nel, 0.0f);
        }

        free(src_buf); free(dst_buf); free(ref_buf);
    }

    return errs;
}

static int test_get_rows_tiled_grouped_and_fused_transpose(void) {
    int errs = 0;

    const uint32_t V = 512;  // 16 column tiles of 32 rows each
    const uint32_t D = 128;  // 4 k_tiles
    const uint32_t n_k_tiles = D / 32u;
    const uint32_t n_col_tiles = V / 32u;

    block_q4_0 * flat_q4  = (block_q4_0 *) memalign(128, (size_t) V * n_k_tiles * sizeof(block_q4_0));
    block_q8_0 * flat_q8  = (block_q8_0 *) memalign(128, (size_t) V * n_k_tiles * sizeof(block_q8_0));
    uint16_t   * flat_f16 = (uint16_t *)   memalign(128, (size_t) V * D * sizeof(uint16_t));
    float      * flat_f32 = (float *)      memalign(128, (size_t) V * D * sizeof(float));
    uint8_t    * tiled_q4 = (uint8_t *)    memalign(128, (size_t) n_col_tiles * n_k_tiles * 576u);

    for (uint32_t r = 0; r < V; ++r) {
        for (uint32_t k = 0; k < n_k_tiles; ++k) {
            block_q4_0 * b4 = &flat_q4[(size_t) r * n_k_tiles + k];
            block_q8_0 * b8 = &flat_q8[(size_t) r * n_k_tiles + k];
            b4->d = f32_to_f16_bits(rng_f32(-1.5f, 1.5f));
            b8->d = f32_to_f16_bits(rng_f32(-1.5f, 1.5f));
            for (uint32_t j = 0; j < 16; ++j) b4->qs[j] = (uint8_t) (rng_u32() & 0xFFu);
            for (uint32_t j = 0; j < 32; ++j) b8->qs[j] = (int8_t) ((int) (rng_u32() & 0xFFu) - 128);
        }
        for (uint32_t c = 0; c < D; ++c) {
            const float val = rng_f32(-8.0f, 8.0f);
            flat_f32[(size_t) r * D + c] = val;
            flat_f16[(size_t) r * D + c] = f32_to_f16_bits(val);
        }
    }
    for (uint32_t ct = 0; ct < n_col_tiles; ++ct) {
        pack_tiled_q4_0_col_tile(tiled_q4 + (size_t) ct * n_k_tiles * 576u,
                                 &flat_q4[(size_t) ct * 32u * n_k_tiles], D, 32u);
    }

    const size_t vtcm_sz = 4u * 1024u * 1024u;
    const size_t spad_sz = 512u * 1024u;
    uint8_t * vtcm_buf = map_hw_vtcm();
    uint8_t * ddr_spad = (uint8_t *) memalign(128, spad_sz);
    g_sim_vtcm_lo = vtcm_buf;
    g_sim_vtcm_hi = vtcm_buf + vtcm_sz;

    static dma_queue ctx_dma0;
    memset(&ctx_dma0, 0, sizeof(ctx_dma0));
    struct htp_context ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.vtcm_base     = vtcm_buf;
    ctx.vtcm_size     = vtcm_sz;
    ctx.ddr_spad_base = ddr_spad;
    ctx.ddr_spad_size = spad_sz;
    ctx.n_hvx         = 4;
    ctx.n_hvx_div     = init_fastdiv_values(4);
    ctx.mdev.count    = 1;
    ctx.dma[0]        = &ctx_dma0;

    // -------------------------------------------------------------------------
    // A. op_get_rows(HTP_GET_ROWS_KERNEL_TILED) grouped + deduped vs ungrouped
    // -------------------------------------------------------------------------
    {
        const uint32_t tasks = 256;
        int32_t * idx32 = (int32_t *) memalign(128, tasks * sizeof(int32_t));
        int64_t * idx64 = (int64_t *) memalign(128, tasks * sizeof(int64_t));
        float   * dst_g = (float *)   memalign(128, (size_t) tasks * D * sizeof(float));
        float   * ref_g = (float *)   memalign(128, (size_t) tasks * D * sizeof(float));

        // Clustered indices across 4 column tiles with heavy exact duplicates
        for (uint32_t i = 0; i < tasks; ++i) {
            const uint32_t ct = (i % 4u) * 3u; // 4 distinct column tiles out of 16
            const uint32_t r  = (i / 4u) % 16u; // 4x exact duplicate per (ct, r)
            idx32[i] = (int32_t) (ct * 32u + r);
            idx64[i] = (int64_t) idx32[i];
            ref_dequant_q4_0_f32(&ref_g[(size_t) i * D], &flat_q4[(size_t) idx32[i] * n_k_tiles], D);
        }

        for (int pass = 0; pass < 3; ++pass) {
            // pass 0: I32 1D grouped; pass 1: I64 1D grouped; pass 2: I32 2D [64, 8] grouped
            memset(dst_g, 0, (size_t) tasks * D * sizeof(float));
            struct htp_tensor src0, src1, dst;
            init_tensor_2d(&src0, tiled_q4, HTP_TYPE_Q4_0, D, V, sizeof(block_q4_0), n_k_tiles * sizeof(block_q4_0));
            src0.flags = HTP_TENSOR_TILED;

            if (pass == 0) {
                init_tensor_2d(&src1, idx32, HTP_TYPE_I32, tasks, 1, 4, tasks * 4);
                init_tensor_2d(&dst,  dst_g, HTP_TYPE_F32, D, tasks, 4, D * 4);
            } else if (pass == 1) {
                init_tensor_2d(&src1, idx64, HTP_TYPE_I64, tasks, 1, 8, tasks * 8);
                init_tensor_2d(&dst,  dst_g, HTP_TYPE_F32, D, tasks, 4, D * 4);
            } else {
                init_tensor_2d(&src1, idx32, HTP_TYPE_I32, 64, 4, 4, 64 * 4);
                memset(&dst, 0, sizeof(dst));
                dst.data = (uint64_t) (uintptr_t) dst_g;
                dst.type = HTP_TYPE_F32;
                dst.ne[0] = D; dst.ne[1] = 64; dst.ne[2] = 4; dst.ne[3] = 1;
                dst.nb[0] = 4; dst.nb[1] = D * 4; dst.nb[2] = D * 64 * 4; dst.nb[3] = dst.nb[2] * 4;
            }

            struct htp_ops_context octx;
            memset(&octx, 0, sizeof(octx));
            octx.ctx = &ctx; octx.op = HTP_OP_GET_ROWS;
            octx.src[0] = &src0; octx.src[1] = &src1; octx.dst = &dst;
            struct htp_get_rows_kernel_params * kp = (struct htp_get_rows_kernel_params *) octx.kernel_params;
            kp->kernel_type   = HTP_GET_ROWS_KERNEL_TILED;
            kp->n_hvx         = 4;
            kp->total_tasks   = tasks;
            kp->div_ne10      = init_fastdiv_values(src1.ne[0]);
            kp->div_ne10_ne11 = init_fastdiv_values(src1.ne[0] * src1.ne[1]);
            kp->div_ne02      = init_fastdiv_values(1);
            kp->div_ne03      = init_fastdiv_values(1);

            g_sim_dma_read_bytes = 0;
            g_sim_dma_write_bytes = 0;
            const int st = op_get_rows(&octx);
            if (st != HTP_STATUS_OK) {
                fprintf(stderr, "FAIL [tiled_grouped pass=%d]: st=%d\n", pass, st);
                errs++;
            } else {
                const uint64_t ungrouped_rd = (uint64_t) tasks * n_k_tiles * 576u;
                // Only 4 unique column tiles should be read from DDR (plus tiny src1)!
                if (g_sim_dma_read_bytes > (uint64_t) 4u * n_k_tiles * 576u + tasks * 8u) {
                    fprintf(stderr, "FAIL [tiled_grouped pass=%d]: expected grouped DMA read reduction, got %llu vs ungrouped %llu\n",
                            pass, (unsigned long long) g_sim_dma_read_bytes, (unsigned long long) ungrouped_rd);
                    errs++;
                }
                char tag[64];
                snprintf(tag, sizeof(tag), "get_rows_tiled_grouped_p%d (%.1fx rd)",
                         pass, (double) ungrouped_rd / (double) g_sim_dma_read_bytes);
                errs += check_f32_arrays(tag, dst_g, ref_g, tasks * D, 1e-5f);
            }
        }

        // OOB index rejection in grouped path
        idx32[17] = (int32_t) V;
        {
            struct htp_tensor src0, src1, dst;
            init_tensor_2d(&src0, tiled_q4, HTP_TYPE_Q4_0, D, V, sizeof(block_q4_0), n_k_tiles * sizeof(block_q4_0));
            src0.flags = HTP_TENSOR_TILED;
            init_tensor_2d(&src1, idx32, HTP_TYPE_I32, tasks, 1, 4, tasks * 4);
            init_tensor_2d(&dst,  dst_g, HTP_TYPE_F32, D, tasks, 4, D * 4);
            struct htp_ops_context octx;
            memset(&octx, 0, sizeof(octx));
            octx.ctx = &ctx; octx.op = HTP_OP_GET_ROWS;
            octx.src[0] = &src0; octx.src[1] = &src1; octx.dst = &dst;
            struct htp_get_rows_kernel_params * kp = (struct htp_get_rows_kernel_params *) octx.kernel_params;
            kp->kernel_type   = HTP_GET_ROWS_KERNEL_TILED;
            kp->n_hvx         = 4;
            kp->total_tasks   = tasks;
            kp->div_ne10      = init_fastdiv_values(tasks);
            kp->div_ne10_ne11 = init_fastdiv_values(tasks);
            kp->div_ne02      = init_fastdiv_values(1);
            kp->div_ne03      = init_fastdiv_values(1);
            const int st = op_get_rows(&octx);
            if (st != HTP_STATUS_INVAL_PARAMS) {
                fprintf(stderr, "FAIL [tiled_grouped OOB]: expected INVAL_PARAMS, got %d\n", st);
                errs++;
            } else {
                printf("  [v%d] get_rows_tiled_grouped_oob             INVAL_PARAMS PASS\n", __HVX_ARCH__);
            }
        }

        free(idx32); free(idx64); free(dst_g); free(ref_g);
    }

    // -------------------------------------------------------------------------
    // A2. Back-to-back ddr_spad L1D coherency regression:
    //     Op1 writes large indices (>= 64) into ddr_spad_base[0..]; Op2 immediately
    //     reuses ddr_spad_base[0..] with a smaller table (ne01=64, indices in 0..63).
    //     Without hex_l2flush + syncht around HVX writes, Op2 would read stale Op1
    //     indices from L1D and spuriously trip HTP_STATUS_INVAL_PARAMS.
    // -------------------------------------------------------------------------
    {
        const uint32_t tasks1 = 256u;
        const uint32_t tasks2 = 128u;
        int32_t * idx1 = (int32_t *) memalign(128, tasks1 * sizeof(int32_t));
        int32_t * idx2 = (int32_t *) memalign(128, tasks2 * sizeof(int32_t));
        float   * dst1 = (float *)   memalign(128, (size_t) tasks1 * D * sizeof(float));
        float   * dst2 = (float *)   memalign(128, (size_t) tasks2 * D * sizeof(float));
        float   * ref2 = (float *)   memalign(128, (size_t) tasks2 * D * sizeof(float));

        for (uint32_t i = 0; i < tasks1; ++i) idx1[i] = (int32_t) (400u + (i % 100u));
        for (uint32_t i = 0; i < tasks2; ++i) {
            idx2[i] = (int32_t) (i % 64u);
            ref_dequant_q4_0_f32(&ref2[(size_t) i * D], &flat_q4[(size_t) idx2[i] * n_k_tiles], D);
        }

        struct htp_tensor s0_big, s1_big, d_big;
        init_tensor_2d(&s0_big, tiled_q4, HTP_TYPE_Q4_0, D, V, sizeof(block_q4_0), n_k_tiles * sizeof(block_q4_0));
        s0_big.flags = HTP_TENSOR_TILED;
        init_tensor_2d(&s1_big, idx1, HTP_TYPE_I32, tasks1, 1, 4, tasks1 * 4);
        init_tensor_2d(&d_big,  dst1, HTP_TYPE_F32, D, tasks1, 4, D * 4);

        struct htp_ops_context octx1;
        memset(&octx1, 0, sizeof(octx1));
        octx1.ctx = &ctx; octx1.op = HTP_OP_GET_ROWS;
        octx1.src[0] = &s0_big; octx1.src[1] = &s1_big; octx1.dst = &d_big;
        struct htp_get_rows_kernel_params * kp1 = (struct htp_get_rows_kernel_params *) octx1.kernel_params;
        kp1->kernel_type   = HTP_GET_ROWS_KERNEL_TILED;
        kp1->n_hvx         = 4;
        kp1->total_tasks   = tasks1;
        kp1->div_ne10      = init_fastdiv_values(tasks1);
        kp1->div_ne10_ne11 = init_fastdiv_values(tasks1);
        kp1->div_ne02      = init_fastdiv_values(1);
        kp1->div_ne03      = init_fastdiv_values(1);

        struct htp_tensor s0_sm, s1_sm, d_sm;
        init_tensor_2d(&s0_sm, tiled_q4, HTP_TYPE_Q4_0, D, 64u, sizeof(block_q4_0), n_k_tiles * sizeof(block_q4_0));
        s0_sm.flags = HTP_TENSOR_TILED;
        init_tensor_2d(&s1_sm, idx2, HTP_TYPE_I32, tasks2, 1, 4, tasks2 * 4);
        init_tensor_2d(&d_sm,  dst2, HTP_TYPE_F32, D, tasks2, 4, D * 4);

        struct htp_ops_context octx2;
        memset(&octx2, 0, sizeof(octx2));
        octx2.ctx = &ctx; octx2.op = HTP_OP_GET_ROWS;
        octx2.src[0] = &s0_sm; octx2.src[1] = &s1_sm; octx2.dst = &d_sm;
        struct htp_get_rows_kernel_params * kp2 = (struct htp_get_rows_kernel_params *) octx2.kernel_params;
        kp2->kernel_type   = HTP_GET_ROWS_KERNEL_TILED;
        kp2->n_hvx         = 4;
        kp2->total_tasks   = tasks2;
        kp2->div_ne10      = init_fastdiv_values(tasks2);
        kp2->div_ne10_ne11 = init_fastdiv_values(tasks2);
        kp2->div_ne02      = init_fastdiv_values(1);
        kp2->div_ne03      = init_fastdiv_values(1);

        const int st1 = op_get_rows(&octx1);
        const int st2 = op_get_rows(&octx2);
        if (st1 != HTP_STATUS_OK || st2 != HTP_STATUS_OK) {
            fprintf(stderr, "FAIL [b2b_ddr_spad_coherency]: st1=%d st2=%d\n", st1, st2);
            errs++;
        } else {
            errs += check_f32_arrays("b2b_ddr_spad_l1d_coherency", dst2, ref2, tasks2 * D, 1e-5f);
        }
        free(idx1); free(idx2); free(dst1); free(dst2); free(ref2);
    }

    // -------------------------------------------------------------------------
    // A3. Exact F16 -> F32 FLAT GET_ROWS regression (ne00=128, ne01=8192, ne10=4096,
    //     src1=[4096..8191]) with distinct per-(row,col) values to catch any nvec2=2
    //     F16->F32 codegen / lane-order / ddr_spad scalar-mirror bug.
    // -------------------------------------------------------------------------
    {
        const uint32_t f16_D     = 128u;
        const uint32_t f16_V     = 8192u;
        const uint32_t f16_tasks = 4096u;
        uint16_t * s0_f16  = (uint16_t *) memalign(128, (size_t) f16_V * f16_D * sizeof(uint16_t));
        int32_t  * s1_i32  = (int32_t *)  memalign(128, (size_t) f16_tasks * sizeof(int32_t));
        float    * d_f32   = (float *)    memalign(128, (size_t) f16_tasks * f16_D * sizeof(float));
        float    * r_f32   = (float *)    memalign(128, (size_t) f16_tasks * f16_D * sizeof(float));

        for (uint32_t r = 0; r < f16_V; ++r) {
            for (uint32_t c = 0; c < f16_D; ++c) {
                const float val = ((float) (r % 257u) - 128.0f) * 0.05f + (float) c * 0.013f;
                s0_f16[(size_t) r * f16_D + c] = f32_to_f16_bits(val);
            }
        }
        for (uint32_t i = 0; i < f16_tasks; ++i) {
            const uint32_t row = 4096u + i;
            s1_i32[i] = (int32_t) row;
            ref_dequant_f16_f32(&r_f32[(size_t) i * f16_D], &s0_f16[(size_t) row * f16_D], f16_D);
        }

        struct htp_tensor s0_t, s1_t, d_t;
        init_tensor_2d(&s0_t, s0_f16, HTP_TYPE_F16, f16_D, f16_V, 2u, f16_D * 2u);
        init_tensor_2d(&s1_t, s1_i32, HTP_TYPE_I32, f16_tasks, 1u, 4u, f16_tasks * 4u);
        init_tensor_2d(&d_t,  d_f32,  HTP_TYPE_F32, f16_D, f16_tasks, 4u, f16_D * 4u);

        struct htp_ops_context octx_f;
        memset(&octx_f, 0, sizeof(octx_f));
        octx_f.ctx = &ctx; octx_f.op = HTP_OP_GET_ROWS;
        octx_f.src[0] = &s0_t; octx_f.src[1] = &s1_t; octx_f.dst = &d_t;
        struct htp_get_rows_kernel_params * kpf = (struct htp_get_rows_kernel_params *) octx_f.kernel_params;
        kpf->kernel_type   = HTP_GET_ROWS_KERNEL_FLAT;
        kpf->n_hvx         = 4;
        kpf->total_tasks   = f16_tasks;
        kpf->div_ne10      = init_fastdiv_values(f16_tasks);
        kpf->div_ne10_ne11 = init_fastdiv_values(f16_tasks);
        kpf->div_ne02      = init_fastdiv_values(1);
        kpf->div_ne03      = init_fastdiv_values(1);

        memset(d_f32, 0, (size_t) f16_tasks * f16_D * sizeof(float));
        const int stf = op_get_rows(&octx_f);
        if (stf != HTP_STATUS_OK) {
            fprintf(stderr, "FAIL [flat_f16_128x8192_t4096]: st=%d\n", stf);
            errs++;
        } else {
            errs += check_f32_arrays("flat_f16_128x8192_t4096", d_f32, r_f32, f16_tasks * f16_D, 0.0f);
        }
        free(s0_f16); free(s1_i32); free(d_f32); free(r_f32);
    }

    // -------------------------------------------------------------------------
    // A4. VTCM src1 index read regression (get_rows_read_index_vtcm, off >= 128):
    //     Reproduces Hexagon Clang-21 multi-vextract stack-spill OOB bug whenever
    //     get_rows_read_index_vtcm is called with idx >= 32 (I32) or idx >= 16 (I64)
    //     (e.g. QSA block_topk SAMETYPE GET_ROWS 4:1024 x 263168:1, or FLAT with
    //     ddr_spad unavailable).
    // -------------------------------------------------------------------------
    {
        // A4a: SAMETYPE I32 (ne00=16 skips bulk4 so get_rows_thread_sametype + VTCM src1 runs)
        const uint32_t st_D = 16u, st_V = 1024u, st_tasks = 512u;
        int32_t * st_src0 = (int32_t *) memalign(128, (size_t) st_V * st_D * sizeof(int32_t));
        int32_t * st_idx32 = (int32_t *) memalign(128, (size_t) st_tasks * sizeof(int32_t));
        int64_t * st_idx64 = (int64_t *) memalign(128, (size_t) st_tasks * sizeof(int64_t));
        int32_t * st_dst  = (int32_t *) memalign(128, (size_t) st_tasks * st_D * sizeof(int32_t));

        for (uint32_t r = 0; r < st_V; ++r) {
            for (uint32_t c = 0; c < st_D; ++c) {
                st_src0[(size_t) r * st_D + c] = (int32_t) (r * 31u + c + 7u);
            }
        }
        for (uint32_t i = 0; i < st_tasks; ++i) {
            const uint32_t row = (i * 17u + 13u) % st_V;
            st_idx32[i] = (int32_t) row;
            st_idx64[i] = (int64_t) row;
        }

        struct htp_tensor s0_t, s1_t, d_t;
        init_tensor_2d(&s0_t, st_src0, HTP_TYPE_I32, st_D, st_V, 4u, st_D * 4u);
        init_tensor_2d(&s1_t, st_idx32, HTP_TYPE_I32, st_tasks, 1u, 4u, st_tasks * 4u);
        init_tensor_2d(&d_t,  st_dst,   HTP_TYPE_I32, st_D, st_tasks, 4u, st_D * 4u);

        struct htp_ops_context octx_st;
        memset(&octx_st, 0, sizeof(octx_st));
        octx_st.ctx = &ctx; octx_st.op = HTP_OP_GET_ROWS;
        octx_st.src[0] = &s0_t; octx_st.src[1] = &s1_t; octx_st.dst = &d_t;
        struct htp_get_rows_kernel_params * kpst = (struct htp_get_rows_kernel_params *) octx_st.kernel_params;
        kpst->kernel_type   = HTP_GET_ROWS_KERNEL_SAMETYPE;
        kpst->n_hvx         = 4;
        kpst->total_tasks   = st_tasks;
        kpst->div_ne10      = init_fastdiv_values(st_tasks);
        kpst->div_ne10_ne11 = init_fastdiv_values(st_tasks);
        kpst->div_ne02      = init_fastdiv_values(1);
        kpst->div_ne03      = init_fastdiv_values(1);

        memset(st_dst, 0xA5, (size_t) st_tasks * st_D * sizeof(int32_t));
        g_sim_dma_read_bytes = 0;
        int st_rc = op_get_rows(&octx_st);
        if (g_sim_dma_read_bytes != st_tasks * sizeof(int32_t)) {
            fprintf(stderr, "FAIL [sametype_vtcm_i32_t512]: expected I32 indices to be staged in VTCM\n");
            errs++;
        }
        if (st_rc != HTP_STATUS_OK) {
            fprintf(stderr, "FAIL [sametype_vtcm_i32_t512]: st=%d\n", st_rc);
            errs++;
        } else {
            int bad = 0;
            for (uint32_t i = 0; i < st_tasks && bad < 4; ++i) {
                const uint32_t row = (uint32_t) st_idx32[i];
                for (uint32_t c = 0; c < st_D; ++c) {
                    const int32_t got = st_dst[(size_t) i * st_D + c];
                    const int32_t exp = st_src0[(size_t) row * st_D + c];
                    if (got != exp) {
                        fprintf(stderr, "FAIL [sametype_vtcm_i32_t512] i=%u c=%u got=%d exp=%d\n",
                                (unsigned) i, (unsigned) c, (int) got, (int) exp);
                        bad++;
                        break;
                    }
                }
            }
            if (bad > 0) {
                errs++;
            } else {
                printf("  [v%d] %-36s   n=%6u bit-exact PASS\n", __HVX_ARCH__, "sametype_vtcm_i32_t512", (unsigned) (st_tasks * st_D));
            }
        }

        // A4b: SAMETYPE I64 valid (off up to 4096 bytes) + OOB high-word at idx=67 (>32)
        init_tensor_2d(&s1_t, st_idx64, HTP_TYPE_I64, st_tasks, 1u, 8u, st_tasks * 8u);
        memset(st_dst, 0xA5, (size_t) st_tasks * st_D * sizeof(int32_t));
        g_sim_dma_read_bytes = 0;
        st_rc = op_get_rows(&octx_st);
        if (g_sim_dma_read_bytes != st_tasks * sizeof(int64_t)) {
            fprintf(stderr, "FAIL [sametype_vtcm_i64_t512]: expected I64 indices to be staged in VTCM\n");
            errs++;
        }
        if (st_rc != HTP_STATUS_OK) {
            fprintf(stderr, "FAIL [sametype_vtcm_i64_t512]: st=%d\n", st_rc);
            errs++;
        } else {
            int bad = 0;
            for (uint32_t i = 0; i < st_tasks && bad < 4; ++i) {
                const uint32_t row = (uint32_t) st_idx64[i];
                for (uint32_t c = 0; c < st_D; ++c) {
                    const int32_t got = st_dst[(size_t) i * st_D + c];
                    const int32_t exp = st_src0[(size_t) row * st_D + c];
                    if (got != exp) {
                        fprintf(stderr, "FAIL [sametype_vtcm_i64_t512] i=%u c=%u got=%d exp=%d\n",
                                (unsigned) i, (unsigned) c, (int) got, (int) exp);
                        bad++;
                        break;
                    }
                }
            }
            if (bad > 0) {
                errs++;
            } else {
                printf("  [v%d] %-36s   n=%6u bit-exact PASS\n", __HVX_ARCH__, "sametype_vtcm_i64_t512", (unsigned) (st_tasks * st_D));
            }
        }

        const int64_t saved_idx64_67 = st_idx64[67];
        st_idx64[67] = ((int64_t) 1 << 32) | 3; // high word != 0 at idx=67 (off=536 >= 128)
        st_rc = op_get_rows(&octx_st);
        if (st_rc != HTP_STATUS_INVAL_PARAMS) {
            fprintf(stderr, "FAIL [sametype_vtcm_i64_oob_hi]: expected INVAL_PARAMS got %d\n", st_rc);
            errs++;
        } else {
            printf("  [v%d] %-36s   INVAL_PARAMS PASS\n", __HVX_ARCH__, "sametype_vtcm_i64_oob_hi");
        }
        st_idx64[67] = saved_idx64_67;

        // Also verify last 64-bit lane of a 128B vector: idx=31 -> off=248, lane=120, hi at byte 124
        const int64_t saved_idx64_31 = st_idx64[31];
        st_idx64[31] = ((int64_t) 1 << 32) | 5;
        st_rc = op_get_rows(&octx_st);
        st_idx64[31] = saved_idx64_31;
        if (st_rc != HTP_STATUS_INVAL_PARAMS) {
            fprintf(stderr, "FAIL [sametype_vtcm_i64_oob_hi_lane120]: expected INVAL_PARAMS got %d\n", st_rc);
            errs++;
        } else {
            printf("  [v%d] %-36s   INVAL_PARAMS PASS\n", __HVX_ARCH__, "sametype_vtcm_i64_oob_hi_lane120");
        }

        // A4c: FLAT F16 -> F32 with ddr_spad disabled (forces get_rows_read_index_vtcm fallback)
        void * saved_ddr_spad = ctx.ddr_spad_base;
        ctx.ddr_spad_base = NULL;
        {
            const uint32_t fl_tasks = 256u;
            int32_t * fl_idx = (int32_t *) memalign(128, (size_t) fl_tasks * sizeof(int32_t));
            float   * fl_dst = (float *)   memalign(128, (size_t) fl_tasks * D * sizeof(float));
            float   * fl_ref = (float *)   memalign(128, (size_t) fl_tasks * D * sizeof(float));
            for (uint32_t i = 0; i < fl_tasks; ++i) {
                const uint32_t row = (i * 13u + 5u) % V;
                fl_idx[i] = (int32_t) row;
                ref_dequant_f16_f32(&fl_ref[(size_t) i * D], &flat_f16[(size_t) row * D], D);
            }
            struct htp_tensor fs0, fs1, fd;
            init_tensor_2d(&fs0, flat_f16, HTP_TYPE_F16, D, V, 2u, D * 2u);
            init_tensor_2d(&fs1, fl_idx,   HTP_TYPE_I32, fl_tasks, 1u, 4u, fl_tasks * 4u);
            init_tensor_2d(&fd,  fl_dst,   HTP_TYPE_F32, D, fl_tasks, 4u, D * 4u);
            struct htp_ops_context octx_fl;
            memset(&octx_fl, 0, sizeof(octx_fl));
            octx_fl.ctx = &ctx; octx_fl.op = HTP_OP_GET_ROWS;
            octx_fl.src[0] = &fs0; octx_fl.src[1] = &fs1; octx_fl.dst = &fd;
            struct htp_get_rows_kernel_params * kpfl = (struct htp_get_rows_kernel_params *) octx_fl.kernel_params;
            kpfl->kernel_type   = HTP_GET_ROWS_KERNEL_FLAT;
            kpfl->n_hvx         = 4;
            kpfl->total_tasks   = fl_tasks;
            kpfl->div_ne10      = init_fastdiv_values(fl_tasks);
            kpfl->div_ne10_ne11 = init_fastdiv_values(fl_tasks);
            kpfl->div_ne02      = init_fastdiv_values(1);
            kpfl->div_ne03      = init_fastdiv_values(1);
            memset(fl_dst, 0, (size_t) fl_tasks * D * sizeof(float));
            const int fl_rc = op_get_rows(&octx_fl);
            if (fl_rc != HTP_STATUS_OK) {
                fprintf(stderr, "FAIL [flat_f16_vtcm_idx_fallback]: st=%d\n", fl_rc);
                errs++;
            } else {
                errs += check_f32_arrays("flat_f16_vtcm_idx_fallback", fl_dst, fl_ref, fl_tasks * D, 0.0f);
            }
            free(fl_idx); free(fl_dst); free(fl_ref);
        }
        ctx.ddr_spad_base = saved_ddr_spad;

        // A4d: SAMETYPE direct-DDR src1 path explicitly selected for oversized
        //      contiguous non-extended index tensors (e.g. ub=1024 qsa_block_pick_idx > VTCM)
        //      bypass VTCM staging. Cover ne00=1, ne00=4 (must bypass bulk4), ne00=16, I64,
        //      OOB rejection (INVAL_PARAMS), non-contiguous rejection, and extended rejection.
        {
            struct {
                const char * name;
                uint32_t     d;
                uint32_t     idx_type;
            } ddr_cases[] = {
                { "sametype_ddr_src1_i32_d1_t512",  1u,  HTP_TYPE_I32 },
                { "sametype_ddr_src1_i32_d4_t512",  4u,  HTP_TYPE_I32 },
                { "sametype_ddr_src1_i32_d16_t512", 16u, HTP_TYPE_I32 },
                { "sametype_ddr_src1_i64_d16_t512", 16u, HTP_TYPE_I64 },
            };
            for (int dc = 0; dc < (int) (sizeof(ddr_cases) / sizeof(ddr_cases[0])); ++dc) {
                const uint32_t d_w = ddr_cases[dc].d;
                const bool is_i64  = (ddr_cases[dc].idx_type == HTP_TYPE_I64);
                struct htp_tensor ds0, ds1, dd;
                init_tensor_2d(&ds0, st_src0, HTP_TYPE_I32, d_w, st_V, 4u, d_w * 4u);
                init_tensor_2d(&ds1, is_i64 ? (void *) st_idx64 : (void *) st_idx32,
                               ddr_cases[dc].idx_type, st_tasks, 1u, is_i64 ? 8u : 4u, st_tasks * (is_i64 ? 8u : 4u));
                init_tensor_2d(&dd,  st_dst,  HTP_TYPE_I32, d_w, st_tasks, 4u, d_w * 4u);

                struct htp_ops_context octx_d;
                memset(&octx_d, 0, sizeof(octx_d));
                octx_d.ctx = &ctx; octx_d.op = HTP_OP_GET_ROWS;
                octx_d.src[0] = &ds0; octx_d.src[1] = &ds1; octx_d.dst = &dd;
                struct htp_get_rows_kernel_params * kpd = (struct htp_get_rows_kernel_params *) octx_d.kernel_params;
                kpd->kernel_type   = HTP_GET_ROWS_KERNEL_SAMETYPE;
                kpd->n_hvx         = 4;
                kpd->flags         = HTP_GET_ROWS_FLAG_SAMETYPE_DDR_SRC1;
                kpd->vtcm_size     = 0;
                kpd->total_tasks   = st_tasks;
                kpd->div_ne10      = init_fastdiv_values(st_tasks);
                kpd->div_ne10_ne11 = init_fastdiv_values(st_tasks);
                kpd->div_ne02      = init_fastdiv_values(1);
                kpd->div_ne03      = init_fastdiv_values(1);

                memset(st_dst, 0xA5, (size_t) st_tasks * d_w * sizeof(int32_t));
                g_sim_dma_read_bytes = 0;
                const int d_rc = op_get_rows(&octx_d);
                if (g_sim_dma_read_bytes != 0) {
                    fprintf(stderr, "FAIL [%s]: direct DDR gather staged data in VTCM\n", ddr_cases[dc].name);
                    errs++;
                }
                if (d_rc != HTP_STATUS_OK) {
                    fprintf(stderr, "FAIL [%s]: st=%d\n", ddr_cases[dc].name, d_rc);
                    errs++;
                } else {
                    int bad = 0;
                    for (uint32_t i = 0; i < st_tasks && bad < 4; ++i) {
                        const uint32_t row = is_i64 ? (uint32_t) st_idx64[i] : (uint32_t) st_idx32[i];
                        for (uint32_t c = 0; c < d_w; ++c) {
                            const int32_t got = st_dst[(size_t) i * d_w + c];
                            const int32_t exp = st_src0[(size_t) row * d_w + c];
                            if (got != exp) {
                                fprintf(stderr, "FAIL [%s] i=%u c=%u got=%d exp=%d\n",
                                        ddr_cases[dc].name, (unsigned) i, (unsigned) c, (int) got, (int) exp);
                                bad++;
                                break;
                            }
                        }
                    }
                    if (bad > 0) {
                        errs++;
                    } else {
                        printf("  [v%d] %-36s   n=%6u bit-exact PASS\n",
                               __HVX_ARCH__, ddr_cases[dc].name, (unsigned) (st_tasks * d_w));
                    }
                }
            }

            // OOB checks under direct-DDR src1 (I32 row>=ne01, I64 hi!=0)
            {
                struct htp_tensor ds0, ds1, dd;
                struct htp_ops_context octx_d;
                struct htp_get_rows_kernel_params * kpd = (struct htp_get_rows_kernel_params *) octx_d.kernel_params;

                init_tensor_2d(&ds0, st_src0, HTP_TYPE_I32, st_D, st_V, 4u, st_D * 4u);
                init_tensor_2d(&dd,  st_dst,  HTP_TYPE_I32, st_D, st_tasks, 4u, st_D * 4u);

                // I32 OOB
                const int32_t saved_i32 = st_idx32[73];
                st_idx32[73] = (int32_t) st_V;
                init_tensor_2d(&ds1, st_idx32, HTP_TYPE_I32, st_tasks, 1u, 4u, st_tasks * 4u);
                memset(&octx_d, 0, sizeof(octx_d));
                octx_d.ctx = &ctx; octx_d.op = HTP_OP_GET_ROWS;
                octx_d.src[0] = &ds0; octx_d.src[1] = &ds1; octx_d.dst = &dd;
                kpd->kernel_type = HTP_GET_ROWS_KERNEL_SAMETYPE;
                kpd->flags = HTP_GET_ROWS_FLAG_SAMETYPE_DDR_SRC1;
                kpd->n_hvx = 4; kpd->vtcm_size = 0; kpd->total_tasks = st_tasks;
                kpd->div_ne10 = init_fastdiv_values(st_tasks);
                kpd->div_ne10_ne11 = init_fastdiv_values(st_tasks);
                kpd->div_ne02 = init_fastdiv_values(1); kpd->div_ne03 = init_fastdiv_values(1);
                int r_rc = op_get_rows(&octx_d);
                st_idx32[73] = saved_i32;
                if (r_rc != HTP_STATUS_INVAL_PARAMS) {
                    fprintf(stderr, "FAIL [sametype_ddr_src1_i32_oob]: expected INVAL_PARAMS got %d\n", r_rc);
                    errs++;
                } else {
                    printf("  [v%d] %-36s   INVAL_PARAMS PASS\n", __HVX_ARCH__, "sametype_ddr_src1_i32_oob");
                }

                // I64 high-word OOB
                const int64_t saved_i64 = st_idx64[67];
                st_idx64[67] = ((int64_t) 1 << 32) | 3;
                init_tensor_2d(&ds1, st_idx64, HTP_TYPE_I64, st_tasks, 1u, 8u, st_tasks * 8u);
                r_rc = op_get_rows(&octx_d);
                st_idx64[67] = saved_i64;
                if (r_rc != HTP_STATUS_INVAL_PARAMS) {
                    fprintf(stderr, "FAIL [sametype_ddr_src1_i64_oob_hi]: expected INVAL_PARAMS got %d\n", r_rc);
                    errs++;
                } else {
                    printf("  [v%d] %-36s   INVAL_PARAMS PASS\n", __HVX_ARCH__, "sametype_ddr_src1_i64_oob_hi");
                }

                // Non-contiguous src1 must return NO_SUPPORT
                init_tensor_2d(&ds1, st_idx32, HTP_TYPE_I32, st_tasks, 1u, 8u, st_tasks * 8u);
                r_rc = op_get_rows(&octx_d);
                if (r_rc != HTP_STATUS_NO_SUPPORT) {
                    fprintf(stderr, "FAIL [sametype_ddr_src1_noncontig]: expected NO_SUPPORT got %d\n", r_rc);
                    errs++;
                } else {
                    printf("  [v%d] %-36s   NO_SUPPORT PASS\n", __HVX_ARCH__, "sametype_ddr_src1_noncontig");
                }

                // Extended (>4 GiB) src1 must return NO_SUPPORT without dereferencing
                init_tensor_2d(&ds1, st_idx32, HTP_TYPE_I32, st_tasks, 1u, 4u, st_tasks * 4u);
                ds1.data = (1ULL << 32) | (uint64_t) (uintptr_t) st_idx32;
                r_rc = op_get_rows(&octx_d);
                if (r_rc != HTP_STATUS_NO_SUPPORT) {
                    fprintf(stderr, "FAIL [sametype_ddr_src1_extended]: expected NO_SUPPORT got %d\n", r_rc);
                    errs++;
                } else {
                    printf("  [v%d] %-36s   NO_SUPPORT PASS\n", __HVX_ARCH__, "sametype_ddr_src1_extended");
                }
            }
        }

        free(st_src0); free(st_idx32); free(st_idx64); free(st_dst);
    }

    // -------------------------------------------------------------------------
    // B. Fused HTP_GET_ROWS_KERNEL_TRANSPOSE (flat Q4_0/Q8_0/F16/F32 + tiled Q4_0)
    // -------------------------------------------------------------------------
    struct {
        const char * name;
        uint32_t     type;
        bool         tiled;
        bool         i64;
        uint32_t     N0;
        uint32_t     B;
        uint32_t     m_tile;
    } fcases[] = {
        { "fused_flat_q4_0_2D_mt64",   HTP_TYPE_Q4_0, false, false, 128, 1,  64 },
        { "fused_flat_q4_0_3D_mt64",   HTP_TYPE_Q4_0, false, false, 128, 3,  64 },
        { "fused_flat_q8_0_3D_mt32",   HTP_TYPE_Q8_0, false, false,  64, 3,  32 },
        { "fused_flat_f16_2D_mt64",    HTP_TYPE_F16,  false, true,  128, 1,  64 },
        { "fused_flat_f32_3D_mt64",    HTP_TYPE_F32,  false, false,  64, 2,  64 },
        { "fused_tiled_q4_0_2D_mt128", HTP_TYPE_Q4_0, true,  false, 256, 1, 128 },
        { "fused_tiled_q4_0_3D_mt64",  HTP_TYPE_Q4_0, true,  true,  128, 3,  64 },
    };

    for (int ci = 0; ci < (int) (sizeof(fcases) / sizeof(fcases[0])); ++ci) {
        const uint32_t N0 = fcases[ci].N0;
        const uint32_t B  = fcases[ci].B;
        const uint32_t tasks = N0 * B;
        int32_t * idx32 = (int32_t *) memalign(128, tasks * sizeof(int32_t));
        int64_t * idx64 = (int64_t *) memalign(128, tasks * sizeof(int64_t));
        float   * dst_f = (float *)   memalign(128, (size_t) tasks * D * sizeof(float));
        float   * ref_f = (float *)   memalign(128, (size_t) tasks * D * sizeof(float));
        float   * tmp_r = (float *)   memalign(128, D * sizeof(float));

        for (uint32_t i = 0; i < tasks; ++i) {
            // Mix clustered tiles, exact duplicates, and spread indices
            const uint32_t r = (i % 3u == 0u) ? ((i / 3u) % 64u) : (rng_u32() % V);
            idx32[i] = (int32_t) r;
            idx64[i] = (int64_t) r;
        }
        // Build reference dst[b][d][m] = src0[idx[b*N0 + m]][d]
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t m = 0; m < N0; ++m) {
                const uint32_t r = (uint32_t) idx32[b * N0 + m];
                if (fcases[ci].type == HTP_TYPE_Q4_0) {
                    ref_dequant_q4_0_f32(tmp_r, &flat_q4[(size_t) r * n_k_tiles], D);
                } else if (fcases[ci].type == HTP_TYPE_Q8_0) {
                    ref_dequant_q8_0_f32(tmp_r, &flat_q8[(size_t) r * n_k_tiles], D);
                } else if (fcases[ci].type == HTP_TYPE_F16) {
                    ref_dequant_f16_f32(tmp_r, &flat_f16[(size_t) r * D], D);
                } else {
                    memcpy(tmp_r, &flat_f32[(size_t) r * D], D * sizeof(float));
                }
                for (uint32_t d = 0; d < D; ++d) {
                    ref_f[(size_t) b * N0 * D + (size_t) d * N0 + m] = tmp_r[d];
                }
            }
        }

        struct htp_tensor src0, src1, dst;
        if (fcases[ci].type == HTP_TYPE_Q4_0) {
            init_tensor_2d(&src0, fcases[ci].tiled ? (void *) tiled_q4 : (void *) flat_q4,
                           HTP_TYPE_Q4_0, D, V, sizeof(block_q4_0), n_k_tiles * sizeof(block_q4_0));
            if (fcases[ci].tiled) src0.flags = HTP_TENSOR_TILED;
        } else if (fcases[ci].type == HTP_TYPE_Q8_0) {
            init_tensor_2d(&src0, flat_q8, HTP_TYPE_Q8_0, D, V, sizeof(block_q8_0), n_k_tiles * sizeof(block_q8_0));
        } else if (fcases[ci].type == HTP_TYPE_F16) {
            init_tensor_2d(&src0, flat_f16, HTP_TYPE_F16, D, V, 2, D * 2);
        } else {
            init_tensor_2d(&src0, flat_f32, HTP_TYPE_F32, D, V, 4, D * 4);
        }

        if (fcases[ci].i64) {
            init_tensor_2d(&src1, idx64, HTP_TYPE_I64, tasks, 1, 8, tasks * 8);
        } else {
            init_tensor_2d(&src1, idx32, HTP_TYPE_I32, tasks, 1, 4, tasks * 4);
        }
        memset(&dst, 0, sizeof(dst));
        dst.data = (uint64_t) (uintptr_t) dst_f;
        dst.type = HTP_TYPE_F32;
        dst.ne[0] = N0; dst.ne[1] = D; dst.ne[2] = B; dst.ne[3] = 1;
        dst.nb[0] = 4; dst.nb[1] = N0 * 4; dst.nb[2] = N0 * D * 4; dst.nb[3] = dst.nb[2] * B;

        memset(dst_f, 0, (size_t) tasks * D * sizeof(float));
        struct htp_ops_context octx;
        memset(&octx, 0, sizeof(octx));
        octx.ctx = &ctx; octx.op = HTP_OP_GET_ROWS;
        octx.src[0] = &src0; octx.src[1] = &src1; octx.dst = &dst;
        struct htp_get_rows_kernel_params * kp = (struct htp_get_rows_kernel_params *) octx.kernel_params;
        kp->kernel_type   = HTP_GET_ROWS_KERNEL_TRANSPOSE;
        kp->n_hvx         = 4;
        kp->total_tasks   = tasks;
        kp->pool_ratio    = fcases[ci].m_tile;
        kp->flags         = fcases[ci].tiled ? HTP_GET_ROWS_FLAG_TRANSPOSE_TILED : 0u;
        kp->div_ne10      = init_fastdiv_values(N0 / fcases[ci].m_tile);

        const int st = op_get_rows(&octx);
        if (st != HTP_STATUS_OK) {
            fprintf(stderr, "FAIL [%s]: st=%d\n", fcases[ci].name, st);
            errs++;
        } else {
            errs += check_f32_arrays(fcases[ci].name, dst_f, ref_f, tasks * D, 1e-5f);
        }

        // OOB test on first case
        if (ci == 0) {
            idx32[tasks - 1] = -1;
            const int st_oob = op_get_rows(&octx);
            if (st_oob != HTP_STATUS_INVAL_PARAMS) {
                fprintf(stderr, "FAIL [fused_transpose OOB]: expected INVAL_PARAMS, got %d\n", st_oob);
                errs++;
            } else {
                printf("  [v%d] fused_get_rows_transpose_oob           INVAL_PARAMS PASS\n", __HVX_ARCH__);
            }
        }

        free(idx32); free(idx64); free(dst_f); free(ref_f); free(tmp_r);
    }

    free(flat_q4); free(flat_q8); free(flat_f16); free(flat_f32); free(tiled_q4);
    free(ddr_spad);
    return errs;
}

// =============================================================================
// 4. HTP_GET_ROWS_KERNEL_HEAD_SPLIT_F16 parity (F16/F32/Q8_0, I32/I64, +/- CONCAT)
// =============================================================================
static int check_f16_arrays(const char * tag, const uint16_t * got, const uint16_t * ref, uint32_t n, uint32_t max_ulp) {
    uint32_t max_diff = 0u;
    int bad = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const uint16_t a = got[i];
        const uint16_t b = ref[i];
        if (a != b) {
            const float fa = f16_bits_to_f32(a);
            const float fb = f16_bits_to_f32(b);
            if (isnan(fa) || isinf(fa) || isnan(fb) || isinf(fb)) {
                if (bad < 4) {
                    fprintf(stderr, "FAIL [%s] idx=%u non-finite got=0x%04x ref=0x%04x\n", tag, (unsigned) i, a, b);
                }
                bad++;
                continue;
            }
            const uint32_t d = (a > b) ? (uint32_t) (a - b) : (uint32_t) (b - a);
            if (d > max_diff) max_diff = d;
            if (d > max_ulp) {
                if (bad < 4) {
                    fprintf(stderr, "FAIL [%s] idx=%u got=0x%04x(%.6g) ref=0x%04x(%.6g) ulp=%u\n",
                            tag, (unsigned) i, a, fa, b, fb, (unsigned) d);
                }
                bad++;
            }
        }
    }
    if (bad) {
        fprintf(stderr, "FAIL [%s]: %d mismatches (max_ulp=%u)\n", tag, bad, (unsigned) max_diff);
        return 1;
    }
    printf("  [v%d] %-36s max_ulp=%u PASS\n", __HVX_ARCH__, tag, (unsigned) max_diff);
    return 0;
}

static int test_get_rows_head_split_f16(void) {
    int errs = 0;
    const size_t vtcm_sz = 4u * 1024u * 1024u;
    const size_t spad_sz = 256u * 1024u;
    uint8_t * vtcm_buf = map_hw_vtcm();
    uint8_t * ddr_spad = (uint8_t *) memalign(128, spad_sz);
    g_sim_vtcm_lo = vtcm_buf;
    g_sim_vtcm_hi = vtcm_buf + vtcm_sz;

    static dma_queue hs_dma0;
    memset(&hs_dma0, 0, sizeof(hs_dma0));
    struct htp_context ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.vtcm_base     = vtcm_buf;
    ctx.vtcm_size     = vtcm_sz;
    ctx.ddr_spad_base = ddr_spad;
    ctx.ddr_spad_size = spad_sz;
    ctx.n_hvx         = 4;
    ctx.n_hvx_div     = init_fastdiv_values(4);
    ctx.mdev.count    = 1;
    ctx.dma[0]        = &hs_dma0;

    struct {
        const char * name;
        uint32_t     src_type;
        uint32_t     D;
        uint32_t     H;
        uint32_t     V;
        uint32_t     N;
        uint32_t     B;
        uint32_t     m_chunk;
        bool         i64;
        int          idx_pat; // 0=qsa_blocks(64), 1=scattered, 2=contiguous, 3=duplicates, 4=consec_dup_runs
        bool         no_ddr_spad;
    } cases[] = {
        { "hs_f16_D256_H2_N137_B7_qsa",    HTP_TYPE_F16,  256, 2, 192, 137,  7, 32, false, 0, false },
        { "hs_f16_D256_H2_N193_B0_scat",   HTP_TYPE_F16,  256, 2, 192, 193,  0, 32, false, 1, false },
        { "hs_f16_D256_H2_N137_B65_cont",  HTP_TYPE_F16,  256, 2, 192, 137, 65, 32, false, 2, false },
        { "hs_f16_D32_H4_N67_B7_i64_dup",  HTP_TYPE_F16,   32, 4, 128,  67,  7, 16, true,  3, false },
        { "hs_f16_D64_H1_N1_B3_vtcm_idx",  HTP_TYPE_F16,   64, 1,  32,   1,  3,  1, false, 1, true  },
        { "hs_f32_D256_H2_N95_B7_qsa",     HTP_TYPE_F32,  256, 2, 128,  95,  7, 16, false, 0, false },
        { "hs_f32_D32_H2_N41_B5_scat",     HTP_TYPE_F32,   32, 2,  64,  41,  5,  8, false, 1, false },
        { "hs_q8_0_D256_H2_N97_B7_qsa",    HTP_TYPE_Q8_0, 256, 2, 128,  97,  7, 16, false, 0, false },
        { "hs_q8_0_D32_H2_N35_B0_scat",    HTP_TYPE_Q8_0,  32, 2,  64,  35,  0,  8, true,  1, false },
        { "hs_f16_D32_H4_N72_B7_cdup",     HTP_TYPE_F16,   32, 4,  64,  72,  7, 16, false, 4, false },
        { "hs_f32_D96_H2_N64_B7_cdup",     HTP_TYPE_F32,   96, 2,  64,  64,  7, 16, false, 4, false },
        { "hs_q8_0_D256_H2_N96_B7_cdup",   HTP_TYPE_Q8_0, 256, 2,  64,  96,  7, 16, false, 4, false },
        { "hs_q8_0_D32_H2_N48_B0_cdup",    HTP_TYPE_Q8_0,  32, 2,  64,  48,  0,  8, true,  4, false },
    };

    for (int ci = 0; ci < (int) (sizeof(cases) / sizeof(cases[0])); ++ci) {
        const uint32_t D  = cases[ci].D;
        const uint32_t H  = cases[ci].H;
        const uint32_t DH = D * H;
        const uint32_t V  = cases[ci].V;
        const uint32_t N  = cases[ci].N;
        const uint32_t B  = cases[ci].B;
        const uint32_t N_tot = N + B;

        void * src0_buf = NULL;
        uint32_t src0_nb0 = 0u, src0_nb1 = 0u;
        uint16_t * src_f16 = NULL;
        float    * src_f32 = NULL;
        block_q8_0 * src_q8 = NULL;

        if (cases[ci].src_type == HTP_TYPE_F16) {
            src_f16 = (uint16_t *) memalign(128, (size_t) V * DH * sizeof(uint16_t));
            for (uint32_t i = 0; i < V * DH; ++i) {
                src_f16[i] = f32_to_f16_bits(rng_f32(-3.0f, 3.0f));
            }
            src0_buf = src_f16;
            src0_nb0 = 2u;
            src0_nb1 = DH * 2u;
        } else if (cases[ci].src_type == HTP_TYPE_F32) {
            src_f32 = (float *) memalign(128, (size_t) V * DH * sizeof(float));
            for (uint32_t i = 0; i < V * DH; ++i) {
                src_f32[i] = rng_f32(-4.0f, 4.0f);
            }
            src0_buf = src_f32;
            src0_nb0 = 4u;
            src0_nb1 = DH * 4u;
        } else {
            const uint32_t nb = DH / 32u;
            src_q8 = (block_q8_0 *) memalign(128, (size_t) V * nb * sizeof(block_q8_0));
            for (uint32_t r = 0; r < V; ++r) {
                for (uint32_t b = 0; b < nb; ++b) {
                    block_q8_0 * blk = &src_q8[(size_t) r * nb + b];
                    blk->d = f32_to_f16_bits(rng_f32(0.005f, 0.04f));
                    for (int j = 0; j < 32; ++j) {
                        blk->qs[j] = (int8_t) ((int) (rng_u32() % 255u) - 127);
                    }
                }
            }
            src0_buf = src_q8;
            src0_nb0 = sizeof(block_q8_0);
            src0_nb1 = nb * sizeof(block_q8_0);
        }

        int32_t * idx32 = (int32_t *) memalign(128, (size_t) N * sizeof(int32_t));
        int64_t * idx64 = (int64_t *) memalign(128, (size_t) N * sizeof(int64_t));
        for (uint32_t i = 0; i < N; ++i) {
            uint32_t r = 0u;
            if (cases[ci].idx_pat == 0) {
                const uint32_t blk = i / 64u;
                const uint32_t off = i % 64u;
                r = (((blk * 3u + 1u) % (V / 64u)) * 64u + off) % V;
            } else if (cases[ci].idx_pat == 1) {
                r = rng_u32() % V;
            } else if (cases[ci].idx_pat == 2) {
                r = (i + 7u) % V;
            } else if (cases[ci].idx_pat == 3) {
                r = (i % 5u == 0u) ? 13u : (rng_u32() % 32u);
            } else {
                // Consecutive duplicate-row runs (e.g. [0,0,0,5,5,6,7,7]) + long pad_cell=0 tail
                static const uint32_t pat[8] = { 0u, 0u, 0u, 5u, 5u, 6u, 7u, 7u };
                r = (i >= N / 2u) ? 0u : ((pat[i & 7u] + ((i >> 3) * 8u)) % V);
            }
            idx32[i] = (int32_t) r;
            idx64[i] = (int64_t) r;
        }

        uint16_t * tail_f16 = NULL;
        if (B > 0u) {
            tail_f16 = (uint16_t *) memalign(128, (size_t) D * B * H * sizeof(uint16_t));
            for (uint32_t i = 0; i < D * B * H; ++i) {
                tail_f16[i] = f32_to_f16_bits(rng_f32(-2.0f, 2.0f));
            }
        }

        uint16_t * dst_f16 = (uint16_t *) memalign(128, (size_t) D * N_tot * H * sizeof(uint16_t));
        uint16_t * ref_f16 = (uint16_t *) memalign(128, (size_t) D * N_tot * H * sizeof(uint16_t));
        float    * tmp_row = (float *)    memalign(128, (size_t) DH * sizeof(float));

        for (uint32_t m = 0; m < N; ++m) {
            const uint32_t r = (uint32_t) idx32[m];
            if (cases[ci].src_type == HTP_TYPE_F16) {
                for (uint32_t h = 0; h < H; ++h) {
                    memcpy(&ref_f16[(size_t) h * N_tot * D + (size_t) m * D],
                           &src_f16[(size_t) r * DH + (size_t) h * D], D * sizeof(uint16_t));
                }
            } else {
                if (cases[ci].src_type == HTP_TYPE_F32) {
                    memcpy(tmp_row, &src_f32[(size_t) r * DH], DH * sizeof(float));
                } else {
                    ref_dequant_q8_0_f32(tmp_row, &src_q8[(size_t) r * (DH / 32u)], DH);
                }
                for (uint32_t h = 0; h < H; ++h) {
                    for (uint32_t d = 0; d < D; ++d) {
                        ref_f16[(size_t) h * N_tot * D + (size_t) m * D + d] = f32_to_f16_bits(tmp_row[h * D + d]);
                    }
                }
            }
        }
        if (B > 0u) {
            for (uint32_t h = 0; h < H; ++h) {
                memcpy(&ref_f16[(size_t) h * N_tot * D + (size_t) N * D],
                       &tail_f16[(size_t) h * B * D], (size_t) B * D * sizeof(uint16_t));
            }
        }

        struct htp_tensor src0, src1, src2, dst;
        init_tensor_2d(&src0, src0_buf, cases[ci].src_type, DH, V, src0_nb0, src0_nb1);
        if (cases[ci].i64) {
            init_tensor_2d(&src1, idx64, HTP_TYPE_I64, N, 1u, 8u, N * 8u);
        } else {
            init_tensor_2d(&src1, idx32, HTP_TYPE_I32, N, 1u, 4u, N * 4u);
        }
        memset(&src2, 0, sizeof(src2));
        if (B > 0u) {
            src2.data = (uint64_t) (uintptr_t) tail_f16;
            src2.type = HTP_TYPE_F16;
            src2.ne[0] = D; src2.ne[1] = B; src2.ne[2] = H; src2.ne[3] = 1u;
            src2.nb[0] = 2u; src2.nb[1] = D * 2u; src2.nb[2] = D * B * 2u; src2.nb[3] = src2.nb[2] * H;
        }
        memset(&dst, 0, sizeof(dst));
        dst.data = (uint64_t) (uintptr_t) dst_f16;
        dst.type = HTP_TYPE_F16;
        dst.ne[0] = D; dst.ne[1] = N_tot; dst.ne[2] = H; dst.ne[3] = 1u;
        dst.nb[0] = 2u; dst.nb[1] = D * 2u; dst.nb[2] = D * N_tot * 2u; dst.nb[3] = dst.nb[2] * H;

        void * saved_spad = ctx.ddr_spad_base;
        if (cases[ci].no_ddr_spad) {
            ctx.ddr_spad_base = NULL;
        }

        memset(dst_f16, 0xAA, (size_t) D * N_tot * H * sizeof(uint16_t));
        struct htp_ops_context octx;
        memset(&octx, 0, sizeof(octx));
        octx.ctx = &ctx; octx.op = HTP_OP_GET_ROWS;
        octx.src[0] = &src0; octx.src[1] = &src1;
        octx.src[2] = (B > 0u) ? &src2 : NULL;
        octx.dst    = &dst;

        struct htp_get_rows_kernel_params * kp = (struct htp_get_rows_kernel_params *) octx.kernel_params;
        kp->kernel_type = HTP_GET_ROWS_KERNEL_HEAD_SPLIT_F16;
        kp->flags       = (B > 0u) ? HTP_GET_ROWS_FLAG_HEAD_SPLIT_CONCAT : 0u;
        kp->n_hvx       = 4u;
        kp->total_tasks = N;
        kp->pool_ratio  = cases[ci].m_chunk;

        const int st = op_get_rows(&octx);
        if (st != HTP_STATUS_OK) {
            fprintf(stderr, "FAIL [%s]: st=%d\n", cases[ci].name, st);
            errs++;
        } else {
            const uint32_t tol_ulp = (cases[ci].src_type == HTP_TYPE_F16) ? 0u : 1u;
            errs += check_f16_arrays(cases[ci].name, dst_f16, ref_f16, D * N_tot * H, tol_ulp);
        }

        if (ci == 0) {
            idx32[N - 1] = (int32_t) V;
            const int st_oob = op_get_rows(&octx);
            if (st_oob != HTP_STATUS_INVAL_PARAMS) {
                fprintf(stderr, "FAIL [head_split_oob]: expected INVAL_PARAMS got %d\n", st_oob);
                errs++;
            } else {
                printf("  [v%d] %-36s INVAL_PARAMS PASS\n", __HVX_ARCH__, "head_split_f16_oob");
            }
        }

        ctx.ddr_spad_base = saved_spad;
        free(src_f16); free(src_f32); free(src_q8);
        free(idx32); free(idx64); free(tail_f16);
        free(dst_f16); free(ref_f16); free(tmp_row);
    }

    // 4b. Native Q8_0 -> Q8_0 raw head-split +/- CONCAT (0-byte bit-exact)
    {
        const struct {
            const char * name;
            uint32_t D, H, V, N, B, m_chunk;
            bool i64;
        } q8_cases[] = {
            { "head_split_q8_0_d256_h2_cat",    256u, 2u, 512u, 137u, 7u, 32u, false },
            { "head_split_q8_0_d256_h2_nocat",  256u, 2u, 256u,  97u, 0u, 16u, false },
            { "head_split_q8_0_d96_h4_i64_cat",  96u, 4u, 256u,  65u, 5u, 16u, true  },
        };
        for (size_t ci = 0; ci < sizeof(q8_cases) / sizeof(q8_cases[0]); ++ci) {
            const uint32_t D = q8_cases[ci].D, H = q8_cases[ci].H, V = q8_cases[ci].V;
            const uint32_t N = q8_cases[ci].N, B = q8_cases[ci].B, N_tot = N + B;
            const uint32_t head_b = (D / 32u) * 34u;
            const uint32_t row_b  = head_b * H;

            uint8_t * src_q8  = (uint8_t *) aligned_alloc(128, hex_round_up((size_t) V * row_b, 128));
            uint8_t * tail_q8 = (uint8_t *) aligned_alloc(128, hex_round_up((size_t) (B ? B : 1u) * head_b * H, 128));
            uint8_t * dst_q8  = (uint8_t *) aligned_alloc(128, hex_round_up((size_t) N_tot * head_b * H, 128));
            uint8_t * ref_q8  = (uint8_t *) aligned_alloc(128, hex_round_up((size_t) N_tot * head_b * H, 128));
            int32_t * idx32   = (int32_t *) aligned_alloc(128, hex_round_up((size_t) N * 4u, 128));
            int64_t * idx64   = (int64_t *) aligned_alloc(128, hex_round_up((size_t) N * 8u, 128));

            for (size_t i = 0; i < (size_t) V * row_b; ++i) src_q8[i] = (uint8_t) ((i * 131u + 17u) & 0xFFu);
            for (size_t i = 0; i < (size_t) (B ? B : 1u) * head_b * H; ++i) tail_q8[i] = (uint8_t) ((i * 73u + 5u) & 0xFFu);
            for (uint32_t i = 0; i < N; ++i) {
                uint32_t r = (i < 20u) ? (10u + i) : ((i == 25u) ? (uint32_t) idx32[24] : ((i * 37u + 3u) % V));
                idx32[i] = (int32_t) r;
                idx64[i] = (int64_t) r;
            }
            for (uint32_t i = 0; i < N; ++i) {
                const uint32_t r = (uint32_t) idx32[i];
                for (uint32_t h = 0; h < H; ++h) {
                    memcpy(ref_q8 + ((size_t) h * N_tot + i) * head_b, src_q8 + (size_t) r * row_b + (size_t) h * head_b, head_b);
                }
            }
            for (uint32_t b = 0; b < B; ++b) {
                for (uint32_t h = 0; h < H; ++h) {
                    memcpy(ref_q8 + ((size_t) h * N_tot + N + b) * head_b, tail_q8 + ((size_t) h * B + b) * head_b, head_b);
                }
            }

            struct htp_tensor src0, src1, src2, dst;
            init_tensor_2d(&src0, src_q8, HTP_TYPE_Q8_0, D * H, V, 34u, row_b);
            if (q8_cases[ci].i64) {
                init_tensor_2d(&src1, idx64, HTP_TYPE_I64, N, 1u, 8u, N * 8u);
            } else {
                init_tensor_2d(&src1, idx32, HTP_TYPE_I32, N, 1u, 4u, N * 4u);
            }
            memset(&src2, 0, sizeof(src2));
            if (B > 0u) {
                src2.data = (uint64_t) (uintptr_t) tail_q8;
                src2.type = HTP_TYPE_Q8_0;
                src2.ne[0] = D; src2.ne[1] = B; src2.ne[2] = H; src2.ne[3] = 1u;
                src2.nb[0] = 34u; src2.nb[1] = head_b; src2.nb[2] = head_b * B; src2.nb[3] = src2.nb[2] * H;
            }
            memset(&dst, 0, sizeof(dst));
            dst.data = (uint64_t) (uintptr_t) dst_q8;
            dst.type = HTP_TYPE_Q8_0;
            dst.ne[0] = D; dst.ne[1] = N_tot; dst.ne[2] = H; dst.ne[3] = 1u;
            dst.nb[0] = 34u; dst.nb[1] = head_b; dst.nb[2] = head_b * N_tot; dst.nb[3] = dst.nb[2] * H;

            memset(dst_q8, 0xCC, (size_t) N_tot * head_b * H);
            struct htp_ops_context octx;
            memset(&octx, 0, sizeof(octx));
            octx.ctx = &ctx; octx.op = HTP_OP_GET_ROWS;
            octx.src[0] = &src0; octx.src[1] = &src1;
            octx.src[2] = (B > 0u) ? &src2 : NULL;
            octx.dst    = &dst;

            struct htp_get_rows_kernel_params * kp = (struct htp_get_rows_kernel_params *) octx.kernel_params;
            kp->kernel_type = HTP_GET_ROWS_KERNEL_HEAD_SPLIT_Q8_0;
            kp->flags       = (B > 0u) ? HTP_GET_ROWS_FLAG_HEAD_SPLIT_CONCAT : 0u;
            kp->n_hvx       = 4u;
            kp->total_tasks = N;
            kp->pool_ratio  = q8_cases[ci].m_chunk;

            const int st = op_get_rows(&octx);
            if (st != HTP_STATUS_OK || memcmp(dst_q8, ref_q8, (size_t) N_tot * head_b * H) != 0) {
                fprintf(stderr, "FAIL [%s]: st=%d\n", q8_cases[ci].name, st);
                errs++;
            } else {
                printf("  [v%d] %-36s 0-byte exact PASS\n", __HVX_ARCH__, q8_cases[ci].name);
            }
            free(src_q8); free(tail_q8); free(dst_q8); free(ref_q8); free(idx32); free(idx64);
        }
    }

    free(ddr_spad);
    return errs;
}

// =============================================================================
// Real HW-VTCM timing benchmark (--bench with --timing)
// =============================================================================
static int run_hw_vtcm_bench(void) {
    uint8_t * vtcm = map_hw_vtcm();

    const uint32_t D = 2048;
    const uint32_t nb = D / 32u; // 64 blocks
    const uint32_t tile_stride = 640u;

    uint8_t * vtcm_q4_flat  = vtcm + 0u;
    uint8_t * vtcm_q8_flat  = vtcm + 4096u;
    uint8_t * vtcm_f16_flat = vtcm + 8192u;
    float   * vtcm_dst      = (float *) (vtcm + 16384u);
    uint8_t * vtcm_q4_tiled = vtcm + 32768u;
    uint8_t * vtcm_tr_big_in  = vtcm + 131072u; // 256 KiB (32 rows x 8192B)
    uint8_t * vtcm_tr_big_out = vtcm + 393216u;

    memset(vtcm_q4_flat,    0x3Cu, nb * sizeof(block_q4_0));
    memset(vtcm_q8_flat,    0x3Cu, nb * sizeof(block_q8_0));
    memset(vtcm_f16_flat,   0x3Cu, D * sizeof(uint16_t));
    memset(vtcm_q4_tiled,   0x3Cu, nb * tile_stride);
    memset(vtcm_tr_big_in,  0x3Fu, 32 * 1028);

    // 1. Flat Q4_0 (D=2048)
    bench_old_flat_q4_0_f32(vtcm_dst, vtcm_q4_flat, D);
    hvx_dequantize_row_flat_q4_0_f32(vtcm_dst, vtcm_q4_flat, D);
    uint64_t t0 = hexagon_sim_read_pcycles();
    for (int it = 0; it < 8; ++it) bench_old_flat_q4_0_f32(vtcm_dst, vtcm_q4_flat, D);
    uint64_t t1 = hexagon_sim_read_pcycles();
    uint64_t t2 = hexagon_sim_read_pcycles();
    for (int it = 0; it < 8; ++it) hvx_dequantize_row_flat_q4_0_f32(vtcm_dst, vtcm_q4_flat, D);
    uint64_t t3 = hexagon_sim_read_pcycles();
    printf("[BENCH v%d] flat_q4_0_D2048   old=%6llu new=%6llu speedup=%.2fx\n",
           __HVX_ARCH__, (unsigned long long) ((t1 - t0) / 8), (unsigned long long) ((t3 - t2) / 8),
           (double) (t1 - t0) / (double) (t3 - t2));

    // 2. Flat Q8_0 (D=2048)
    bench_old_flat_q8_0_f32(vtcm_dst, vtcm_q8_flat, D);
    hvx_dequantize_row_flat_q8_0_f32(vtcm_dst, vtcm_q8_flat, D);
    t0 = hexagon_sim_read_pcycles();
    for (int it = 0; it < 8; ++it) bench_old_flat_q8_0_f32(vtcm_dst, vtcm_q8_flat, D);
    t1 = hexagon_sim_read_pcycles();
    t2 = hexagon_sim_read_pcycles();
    for (int it = 0; it < 8; ++it) hvx_dequantize_row_flat_q8_0_f32(vtcm_dst, vtcm_q8_flat, D);
    t3 = hexagon_sim_read_pcycles();
    printf("[BENCH v%d] flat_q8_0_D2048   old=%6llu new=%6llu speedup=%.2fx\n",
           __HVX_ARCH__, (unsigned long long) ((t1 - t0) / 8), (unsigned long long) ((t3 - t2) / 8),
           (double) (t1 - t0) / (double) (t3 - t2));

    // 3. Flat F16 (D=2048)
    bench_old_flat_f16_f32(vtcm_dst, vtcm_f16_flat, D);
    hvx_dequantize_row_flat_f16_f32(vtcm_dst, vtcm_f16_flat, D);
    t0 = hexagon_sim_read_pcycles();
    for (int it = 0; it < 8; ++it) bench_old_flat_f16_f32(vtcm_dst, vtcm_f16_flat, D);
    t1 = hexagon_sim_read_pcycles();
    t2 = hexagon_sim_read_pcycles();
    for (int it = 0; it < 8; ++it) hvx_dequantize_row_flat_f16_f32(vtcm_dst, vtcm_f16_flat, D);
    t3 = hexagon_sim_read_pcycles();
    printf("[BENCH v%d] flat_f16_D2048    old=%6llu new=%6llu speedup=%.2fx\n",
           __HVX_ARCH__, (unsigned long long) ((t1 - t0) / 8), (unsigned long long) ((t3 - t2) / 8),
           (double) (t1 - t0) / (double) (t3 - t2));

    // 4. Tiled Q4_0 (D=2048, n_k_tiles=64)
    bench_old_tiled_q4_0_f32(vtcm_dst, vtcm_q4_tiled, nb, tile_stride, 7);
    hvx_dequantize_row_tiled_q4_0_f32(vtcm_dst, vtcm_q4_tiled, nb, tile_stride, 7);
    t0 = hexagon_sim_read_pcycles();
    for (int it = 0; it < 8; ++it) bench_old_tiled_q4_0_f32(vtcm_dst, vtcm_q4_tiled, nb, tile_stride, 7);
    t1 = hexagon_sim_read_pcycles();
    t2 = hexagon_sim_read_pcycles();
    for (int it = 0; it < 8; ++it) hvx_dequantize_row_tiled_q4_0_f32(vtcm_dst, vtcm_q4_tiled, nb, tile_stride, 7);
    t3 = hexagon_sim_read_pcycles();
    printf("[BENCH v%d] tiled_q4_0_D2048  old=%6llu new=%6llu speedup=%.2fx\n",
           __HVX_ARCH__, (unsigned long long) ((t1 - t0) / 8), (unsigned long long) ((t3 - t2) / 8),
           (double) (t1 - t0) / (double) (t3 - t2));

    // 5. 32x32 F32 transpose: vgather (1024B bank-conflict vs 1028B bank-free) vs vshuff (1024B & 8192B)
    uint32_t offs_1024[32] __attribute__((aligned(128)));
    uint32_t offs_1028[32] __attribute__((aligned(128)));
    for (uint32_t i = 0; i < 32; ++i) {
        offs_1024[i] = i * 1024u;
        offs_1028[i] = i * 1028u;
    }
    const HVX_Vector voff_1024 = hvx_vmem(offs_1024);
    const HVX_Vector voff_1028 = hvx_vmem(offs_1028);

    bench_old_vgather_32x32_f32(vtcm_tr_big_out, 1024, vtcm_tr_big_in, 1024, voff_1024, 32u * 1024u - 1u);
    bench_old_vgather_32x32_f32(vtcm_tr_big_out, 1024, vtcm_tr_big_in, 1028, voff_1028, 32u * 1028u - 1u);
    hvx_transpose_32x32_f32_aa(vtcm_tr_big_out, 1024, vtcm_tr_big_in, 1024);
    hvx_transpose_32x32_f32_aa(vtcm_tr_big_out, 1024, vtcm_tr_big_in, 8192);

    t0 = hexagon_sim_read_pcycles();
    for (int it = 0; it < 16; ++it) bench_old_vgather_32x32_f32(vtcm_tr_big_out, 1024, vtcm_tr_big_in, 1024, voff_1024, 32u * 1024u - 1u);
    t1 = hexagon_sim_read_pcycles();
    t2 = hexagon_sim_read_pcycles();
    for (int it = 0; it < 16; ++it) bench_old_vgather_32x32_f32(vtcm_tr_big_out, 1024, vtcm_tr_big_in, 1028, voff_1028, 32u * 1028u - 1u);
    t3 = hexagon_sim_read_pcycles();
    uint64_t t6 = hexagon_sim_read_pcycles();
    for (int it = 0; it < 16; ++it) hvx_transpose_32x32_f32_aa(vtcm_tr_big_out, 1024, vtcm_tr_big_in, 1024);
    uint64_t t7 = hexagon_sim_read_pcycles();
    uint64_t t8 = hexagon_sim_read_pcycles();
    for (int it = 0; it < 16; ++it) hvx_transpose_32x32_f32_aa(vtcm_tr_big_out, 1024, vtcm_tr_big_in, 8192);
    uint64_t t9 = hexagon_sim_read_pcycles();

    printf("[BENCH v%d] tr32x32 vgather(1024B)=%5llu vgather(1028B)=%5llu vshuff(1024B)=%5llu vshuff(8192B)=%5llu\n",
           __HVX_ARCH__,
           (unsigned long long) ((t1 - t0) / 16),
           (unsigned long long) ((t3 - t2) / 16),
           (unsigned long long) ((t7 - t6) / 16),
           (unsigned long long) ((t9 - t8) / 16));

    printf("PASS: bench complete on v%d\n", __HVX_ARCH__);
    return 0;
}

int main(int argc, char ** argv) {
    if (argc > 1 && strcmp(argv[1], "--bench") == 0) {
        return run_hw_vtcm_bench();
    }

    int errs = 0;
    errs += test_flat_and_tiled_dequant();
    errs += test_transpose_kernels_and_op_cpy();
    errs += test_get_rows_tiled_grouped_and_fused_transpose();
    errs += test_get_rows_head_split_f16();

    if (errs != 0) {
        fprintf(stderr, "FAIL: %d get-rows/transpose sim test(s) failed on v%d\n", errs, __HVX_ARCH__);
        return 1;
    }
    printf("PASS: all get-rows/transpose sim tests passed on v%d\n", __HVX_ARCH__);
    return 0;
}
