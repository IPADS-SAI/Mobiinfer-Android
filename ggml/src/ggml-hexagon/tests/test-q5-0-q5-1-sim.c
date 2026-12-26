// Multi-arch Hexagon simulator (v73 / v75 / v79 / v81 / v85) parity, zero-spill audit &
// cycle benchmark for Q5_0 and Q5_1 HMX FP16 dequantizers, HVX compact-Q8 decode
// kernels (32x1 / 32x2 / 32x4), and GET_ROWS flat/tiled dequantizers.
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <hexagon_sim_timer.h>

#include "dma-queue.h"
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
#include "q3k-compact.h"

static const uint8_t kvalues_iq4nl_lut[128] __attribute__((aligned(128))) = {0};
static const uint8_t kvalues_mxfp4_lut[128] __attribute__((aligned(128))) = {0};
static const uint8_t expand_x32_e8m0[128]   __attribute__((aligned(128))) = {0};

#include "hvx-mm-kernels-tiled.h"
#include "hmx-mm-kernels-tiled.h"
#include "hvx-quant.h"

static uint32_t g_rng = 0x51A7F00Du;
static inline uint32_t rng_u32(void) {
    uint32_t x = g_rng;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    g_rng = x;
    return x;
}
static inline float rng_f32(float lo, float hi) {
    const float u = (float) (rng_u32() & 0x00FFFFFFu) * (1.0f / 16777216.0f);
    return lo + u * (hi - lo);
}

static inline void pack_q5_qh_row_ref(uint8_t * plane, const uint8_t qh[4], int row) {
    for (int c = 0; c < 4; ++c) {
        const int sh = 2 * c;
        plane[c * 32 + row] = (uint8_t) (
            (((qh[0] >> sh) & 3u) << 0) |
            (((qh[1] >> sh) & 3u) << 2) |
            (((qh[2] >> sh) & 3u) << 4) |
            (((qh[3] >> sh) & 3u) << 6));
    }
}

static void transpose_nibbles_ref(uint8_t * tile_dst, const uint8_t tile_quants[32][32]) {
    for (int row = 0; row < 32; ++row) {
        for (int cp = 0; cp < 16; ++cp) {
            const uint8_t lo = tile_quants[row][2 * cp + 0] & 0x0Fu;
            const uint8_t hi = tile_quants[row][2 * cp + 1] & 0x0Fu;
            tile_dst[cp * 32 + row] = (uint8_t) (lo | (hi << 4));
        }
    }
}

static void unpack_nibbles_32_ref(uint8_t dst[32], const uint8_t qs[16]) {
    for (int j = 0; j < 16; ++j) {
        dst[j + 0]  = qs[j] & 0x0Fu;
        dst[j + 16] = qs[j] >> 4;
    }
}

static void pack_q5_0_tiles_ref(uint8_t * dst_vtcm, const block_q5_0 * src, int nrows, int n_k_tiles, uint32_t stride) {
    memset(dst_vtcm, 0, (size_t) n_k_tiles * stride);
    for (int kt = 0; kt < n_k_tiles; ++kt) {
        uint8_t * tile = dst_vtcm + (size_t) kt * stride;
        uint8_t * plane = tile + 512;
        ggml_half * scales = (ggml_half *) (tile + 640);
        uint8_t tq[32][32];
        for (int row = 0; row < 32; ++row) {
            if (row < nrows) {
                const block_q5_0 * b = &src[row * n_k_tiles + kt];
                unpack_nibbles_32_ref(tq[row], b->qs);
                pack_q5_qh_row_ref(plane, b->qh, row);
                scales[row] = b->d;
            } else {
                memset(tq[row], 0, 32);
                for (int c = 0; c < 4; ++c) plane[c * 32 + row] = 0xFF;
                scales[row] = 0;
            }
        }
        transpose_nibbles_ref(tile, tq);
    }
}

static void pack_q5_1_tiles_ref(uint8_t * dst_vtcm, const block_q5_1 * src, int nrows, int n_k_tiles, uint32_t stride) {
    memset(dst_vtcm, 0, (size_t) n_k_tiles * stride);
    for (int kt = 0; kt < n_k_tiles; ++kt) {
        uint8_t * tile = dst_vtcm + (size_t) kt * stride;
        ggml_half * scales = (ggml_half *) (tile + 512);
        uint8_t * plane = tile + 640;
        uint8_t tq[32][32];
        for (int row = 0; row < 32; ++row) {
            if (row < nrows) {
                const block_q5_1 * b = &src[row * n_k_tiles + kt];
                unpack_nibbles_32_ref(tq[row], b->qs);
                scales[2 * row + 0] = b->d;
                scales[2 * row + 1] = b->m;
                pack_q5_qh_row_ref(plane, b->qh, row);
            } else {
                memset(tq[row], 0, 32);
                scales[2 * row + 0] = 0;
                scales[2 * row + 1] = 0;
                for (int c = 0; c < 4; ++c) plane[c * 32 + row] = 0;
            }
        }
        transpose_nibbles_ref(tile, tq);
    }
}

static void ref_dequant_q5_0_row(const block_q5_0 * x, float * y, int n_blocks) {
    for (int i = 0; i < n_blocks; ++i) {
        const float d = GGML_FP16_TO_FP32(x[i].d);
        uint32_t qh;
        memcpy(&qh, x[i].qh, 4);
        for (int j = 0; j < 16; ++j) {
            const uint8_t xh0 = (uint8_t) (((qh >> (j + 0)) << 4) & 0x10u);
            const uint8_t xh1 = (uint8_t) ((qh >> (j + 12)) & 0x10u);
            const int32_t v0 = (int32_t) ((x[i].qs[j] & 0x0Fu) | xh0) - 16;
            const int32_t v1 = (int32_t) ((x[i].qs[j] >> 4) | xh1) - 16;
            y[i * 32 + j + 0]  = (float) v0 * d;
            y[i * 32 + j + 16] = (float) v1 * d;
        }
    }
}

static void ref_dequant_q5_1_row(const block_q5_1 * x, float * y, int n_blocks) {
    for (int i = 0; i < n_blocks; ++i) {
        const float d = GGML_FP16_TO_FP32(x[i].d);
        const float m = GGML_FP16_TO_FP32(x[i].m);
        uint32_t qh;
        memcpy(&qh, x[i].qh, 4);
        for (int j = 0; j < 16; ++j) {
            const uint8_t xh0 = (uint8_t) (((qh >> (j + 0)) << 4) & 0x10u);
            const uint8_t xh1 = (uint8_t) ((qh >> (j + 12)) & 0x10u);
            const int32_t v0 = (int32_t) ((x[i].qs[j] & 0x0Fu) | xh0);
            const int32_t v1 = (int32_t) ((x[i].qs[j] >> 4) | xh1);
            y[i * 32 + j + 0]  = (float) v0 * d + m;
            y[i * 32 + j + 16] = (float) v1 * d + m;
        }
    }
}

// Compute expected HMX FP16 tile value at (row r in 0..31, col k in 0..31) in HMX tile layout:
// HMX layout: 16 groups of 2 consecutive k (g=0..15 -> k=2g, 2g+1); vector g holds
// [ (r=0,k=2g), (r=0,k=2g+1), (r=1,k=2g), (r=1,k=2g+1), ... ] -> index g*64 + 2*r + (k&1).
static inline int hmx_tile_idx(int row, int col) {
    return (col >> 1) * 64 + 2 * row + (col & 1);
}

// Keep the same pointer ABI as the DSP dispatch table. With noinline alone,
// Clang can specialize a static wrapper for its callers and pass the four
// Q5_1 bias vectors by value, introducing spills absent from the DSP kernel.
#define AUDIT_WRAPPER __attribute__((noinline, used))

AUDIT_WRAPPER
static void wrap_hmx_q5_0(const tiled_dequantize_state_t * restrict st, uint32_t s, uint32_t e) {
    dequantize_tiled_weight_to_fp16_task_q5_0(st, s, e);
}
AUDIT_WRAPPER
static void wrap_hmx_q5_1(const tiled_dequantize_state_t * restrict st, uint32_t s, uint32_t e) {
    dequantize_tiled_weight_to_fp16_task_q5_k(st, s, e);
}
AUDIT_WRAPPER
static void wrap_hvx_q5_0_32x1(uint32_t n, float * restrict s, const void * restrict vx,
                               const void * restrict vy, uint32_t vr, const float * restrict sz) {
    tiled_vec_dot_q5_0_32x1(n, s, vx, vy, vr, sz);
}
AUDIT_WRAPPER
static void wrap_hvx_q5_0_32x2(uint32_t n, float * restrict s0, float * restrict s1,
                               const void * restrict vx, const void * restrict vy0, const void * restrict vy1,
                               uint32_t vr, const float * restrict sz0, const float * restrict sz1) {
    tiled_vec_dot_q5_0_32x2(n, s0, s1, vx, vy0, vy1, vr, sz0, sz1);
}
AUDIT_WRAPPER
static void wrap_hvx_q5_0_32x4(uint32_t n, float * restrict s0, float * restrict s1,
                               float * restrict s2, float * restrict s3,
                               const void * restrict vx,
                               const void * restrict vy0, const void * restrict vy1,
                               const void * restrict vy2, const void * restrict vy3,
                               uint32_t vr,
                               const float * restrict sz0, const float * restrict sz1,
                               const float * restrict sz2, const float * restrict sz3) {
    tiled_vec_dot_q5_0_32x4(n, s0, s1, s2, s3, vx, vy0, vy1, vy2, vy3, vr, sz0, sz1, sz2, sz3);
}
AUDIT_WRAPPER
static void wrap_hvx_q5_1_32x1(uint32_t n, float * restrict s, const void * restrict vx,
                               const void * restrict vy, uint32_t vr, const float * restrict sz) {
    tiled_vec_dot_q5_k_32x1(n, s, vx, vy, vr, sz);
}
AUDIT_WRAPPER
static void wrap_hvx_q5_1_32x2(uint32_t n, float * restrict s0, float * restrict s1,
                               const void * restrict vx, const void * restrict vy0, const void * restrict vy1,
                               uint32_t vr, const float * restrict sz0, const float * restrict sz1) {
    tiled_vec_dot_q5_k_32x2(n, s0, s1, vx, vy0, vy1, vr, sz0, sz1);
}
AUDIT_WRAPPER
static void wrap_hvx_q5_1_32x4(uint32_t n, float * restrict s0, float * restrict s1,
                               float * restrict s2, float * restrict s3,
                               const void * restrict vx,
                               const void * restrict vy0, const void * restrict vy1,
                               const void * restrict vy2, const void * restrict vy3,
                               uint32_t vr,
                               const float * restrict sz0, const float * restrict sz1,
                               const float * restrict sz2, const float * restrict sz3) {
    tiled_vec_dot_q5_k_32x4(n, s0, s1, s2, s3, vx, vy0, vy1, vy2, vy3, vr, sz0, sz1, sz2, sz3);
}
AUDIT_WRAPPER
static void wrap_get_rows_flat_q5_0(float * restrict dst, const void * restrict src, uint32_t n) {
    hvx_dequantize_row_flat_q5_0_f32(dst, src, n);
}
AUDIT_WRAPPER
static void wrap_get_rows_flat_q5_1(float * restrict dst, const void * restrict src, uint32_t n) {
    hvx_dequantize_row_flat_q5_1_f32(dst, src, n);
}
AUDIT_WRAPPER
static void wrap_get_rows_tiled_q5_0(float * dst, const uint8_t * src, uint32_t n_k_tiles, uint32_t tile_stride, uint32_t row) {
    hvx_dequantize_row_tiled_q5_0_f32(dst, src, n_k_tiles, tile_stride, row);
}
AUDIT_WRAPPER
static void wrap_get_rows_tiled_q5_1(float * dst, const uint8_t * src, uint32_t n_k_tiles, uint32_t tile_stride, uint32_t row) {
    hvx_dequantize_row_tiled_q5_k_f32(dst, src, n_k_tiles, tile_stride, row);
}

#undef AUDIT_WRAPPER

#define MAX_K 896
#define MAX_KT (MAX_K / 32)
#define MAX_B128 ((MAX_K + 127) / 128)

static block_q5_0 g_w_q5_0[32 * MAX_KT];
static block_q5_1 g_w_q5_1[32 * MAX_KT];
static uint8_t    g_tiles_q5_0[MAX_KT * 768] __attribute__((aligned(128)));
static uint8_t    g_tiles_q5_1[MAX_KT * 768] __attribute__((aligned(128)));
static __fp16     g_hmx_out[MAX_KT * 1024]   __attribute__((aligned(128)));
static float      g_act_f32[4][MAX_B128 * 128] __attribute__((aligned(128)));
static uint8_t    g_act_q8c[4][MAX_B128 * 256] __attribute__((aligned(128)));
static float      g_deq_ref[32 * MAX_K];
static float      g_deq_out[MAX_K] __attribute__((aligned(128)));

static void ref_dot_from_compact_q8(
        const float * w_row, const struct htp_q8_compact_b128 * act, int n_k_tiles, float * out_dot,
        bool is_q5_1, const block_q5_1 * b1_row, const block_q5_0 * b0_row) {
    double acc = 0.0;
    for (int kt = 0; kt < n_k_tiles; ++kt) {
        const struct htp_q8_compact_b128 * b = act + (kt >> 2);
        const int sub = kt & 3;
        const int8_t * aq = b->q + sub * 32;
        const uint16_t d_a_bits = (uint16_t) (b->ds_f16[sub] & 0xFFFFu);
        const uint16_t s_a_bits = (uint16_t) (b->ds_f16[sub] >> 16);
        const float d_a = GGML_FP16_TO_FP32(d_a_bits);
        const float s_a = GGML_FP16_TO_FP32(s_a_bits);
        if (!is_q5_1) {
            const block_q5_0 * wb = &b0_row[kt];
            const float d_w = GGML_FP16_TO_FP32(wb->d);
            uint32_t qh;
            memcpy(&qh, wb->qh, 4);
            int32_t isum = 0;
            for (int j = 0; j < 16; ++j) {
                const int q0 = (int) (((wb->qs[j] & 0x0Fu) | (((qh >> j) << 4) & 0x10u))) - 16;
                const int q1 = (int) (((wb->qs[j] >> 4) | ((qh >> (j + 12)) & 0x10u))) - 16;
                isum += q0 * (int) aq[j] + q1 * (int) aq[j + 16];
            }
            acc += (double) isum * (double) (d_w * d_a);
        } else {
            const block_q5_1 * wb = &b1_row[kt];
            const float d_w = GGML_FP16_TO_FP32(wb->d);
            const float m_w = GGML_FP16_TO_FP32(wb->m);
            uint32_t qh;
            memcpy(&qh, wb->qh, 4);
            int32_t isum = 0;
            for (int j = 0; j < 16; ++j) {
                const int q0 = (int) ((wb->qs[j] & 0x0Fu) | (((qh >> j) << 4) & 0x10u));
                const int q1 = (int) ((wb->qs[j] >> 4) | ((qh >> (j + 12)) & 0x10u));
                isum += q0 * (int) aq[j] + q1 * (int) aq[j + 16];
            }
            acc += (double) isum * (double) (d_w * d_a) + (double) (m_w * s_a);
        }
    }
    (void) w_row;
    *out_dot = (float) acc;
}

int main(void) {
    int fails = 0;

    // Populate random Q5_0 and Q5_1 weights (32 x 896, exact Qwen2-0.5B n_embd, non-multiple of 256!)
    for (int r = 0; r < 32; ++r) {
        for (int kt = 0; kt < MAX_KT; ++kt) {
            block_q5_0 * b0 = &g_w_q5_0[r * MAX_KT + kt];
            block_q5_1 * b1 = &g_w_q5_1[r * MAX_KT + kt];
            b0->d = GGML_FP32_TO_FP16(rng_f32(-0.5f, 0.5f));
            b1->d = GGML_FP32_TO_FP16(rng_f32(0.01f, 0.5f));
            b1->m = GGML_FP32_TO_FP16(rng_f32(-1.0f, 1.0f));
            for (int i = 0; i < 4; ++i) {
                b0->qh[i] = (uint8_t) (rng_u32() & 0xFFu);
                b1->qh[i] = (uint8_t) (rng_u32() & 0xFFu);
            }
            for (int i = 0; i < 16; ++i) {
                b0->qs[i] = (uint8_t) (rng_u32() & 0xFFu);
                b1->qs[i] = (uint8_t) (rng_u32() & 0xFFu);
            }
        }
    }

    // Prepare 4 activation rows (padded to multiple of 128 = 896)
    memset(g_act_f32, 0, sizeof(g_act_f32));
    for (int m = 0; m < 4; ++m) {
        for (int k = 0; k < MAX_K; ++k) {
            g_act_f32[m][k] = rng_f32(-2.0f, 2.0f);
        }
        quantize_row_f32_q8_compact_tiled(g_act_f32[m], g_act_q8c[m], MAX_K);
    }

    // Test both full 32 rows and partial 19 rows
    const int k_list[] = { 32, 128, 256, 896 };
    const int r_list[] = { 32, 19 };

    for (int ki = 0; ki < 4; ++ki) {
        const int K = k_list[ki];
        const int n_kt = K / 32;
        for (int ri = 0; ri < 2; ++ri) {
            const int NR = r_list[ri];

            // Repack subset (row-major n_kt blocks per row)
            block_q5_0 sub0[32 * MAX_KT];
            block_q5_1 sub1[32 * MAX_KT];
            for (int r = 0; r < NR; ++r) {
                memcpy(&sub0[r * n_kt], &g_w_q5_0[r * MAX_KT], (size_t) n_kt * sizeof(block_q5_0));
                memcpy(&sub1[r * n_kt], &g_w_q5_1[r * MAX_KT], (size_t) n_kt * sizeof(block_q5_1));
            }
            pack_q5_0_tiles_ref(g_tiles_q5_0, sub0, NR, n_kt, 768);
            pack_q5_1_tiles_ref(g_tiles_q5_1, sub1, NR, n_kt, 768);

            // 1) HMX FP16 dequant parity for Q5_0 & Q5_1
            tiled_dequantize_state_t st;
            memset(&st, 0, sizeof(st));
            st.dst = g_hmx_out;
            st.src = g_tiles_q5_0;
            st.aligned_tile_size = 768;
            wrap_hmx_q5_0(&st, 0, (uint32_t) n_kt);

            float max_hmx_q50 = 0.0f;
            for (int r = 0; r < NR; ++r) {
                ref_dequant_q5_0_row(&sub0[r * n_kt], &g_deq_ref[r * K], n_kt);
                for (int kt = 0; kt < n_kt; ++kt) {
                    for (int c = 0; c < 32; ++c) {
                        const float got = (float) g_hmx_out[kt * 1024 + hmx_tile_idx(r, c)];
                        const float ref = GGML_FP16_TO_FP32(GGML_FP32_TO_FP16(g_deq_ref[r * K + kt * 32 + c]));
                        const float err = fabsf(got - ref);
                        if (err > max_hmx_q50) max_hmx_q50 = err;
                    }
                }
            }
            if (max_hmx_q50 > 1e-2f) {
                printf("FAIL HMX Q5_0 K=%d NR=%d max_err=%.6g\n", K, NR, max_hmx_q50);
                fails++;
            }

            st.src = g_tiles_q5_1;
            wrap_hmx_q5_1(&st, 0, (uint32_t) n_kt);
            float max_hmx_q51 = 0.0f;
            for (int r = 0; r < NR; ++r) {
                ref_dequant_q5_1_row(&sub1[r * n_kt], &g_deq_ref[r * K], n_kt);
                for (int kt = 0; kt < n_kt; ++kt) {
                    for (int c = 0; c < 32; ++c) {
                        const float got = (float) g_hmx_out[kt * 1024 + hmx_tile_idx(r, c)];
                        const float ref = GGML_FP16_TO_FP32(GGML_FP32_TO_FP16(g_deq_ref[r * K + kt * 32 + c]));
                        const float err = fabsf(got - ref);
                        if (err > max_hmx_q51) max_hmx_q51 = err;
                    }
                }
            }
            if (max_hmx_q51 > 2e-2f) {
                printf("FAIL HMX Q5_1 K=%d NR=%d max_err=%.6g\n", K, NR, max_hmx_q51);
                fails++;
            }

            // 2) HVX 32x1 / 32x2 / 32x4 dot parity (with & without sz) for Q5_0 & Q5_1
            float sz[4][32];
            for (int m = 0; m < 4; ++m)
                for (int r = 0; r < 32; ++r)
                    sz[m][r] = rng_f32(-5.0f, 5.0f);

            for (int is_q51 = 0; is_q51 <= 1; ++is_q51) {
                const uint8_t * tiles = is_q51 ? g_tiles_q5_1 : g_tiles_q5_0;
                float ref_y[4][32];
                for (int m = 0; m < 4; ++m) {
                    for (int r = 0; r < NR; ++r) {
                        ref_dot_from_compact_q8(NULL, (const struct htp_q8_compact_b128 *) g_act_q8c[m], n_kt,
                                                &ref_y[m][r], is_q51 != 0, &sub1[r * n_kt], &sub0[r * n_kt]);
                    }
                }

                float o1[32], o2a[32], o2b[32], o4[4][32];
                if (!is_q51) {
                    wrap_hvx_q5_0_32x1((uint32_t) K, o1, tiles, g_act_q8c[0], (uint32_t) NR, NULL);
                    wrap_hvx_q5_0_32x2((uint32_t) K, o2a, o2b, tiles, g_act_q8c[0], g_act_q8c[1], (uint32_t) NR, sz[0], sz[1]);
                    wrap_hvx_q5_0_32x4((uint32_t) K, o4[0], o4[1], o4[2], o4[3], tiles,
                                       g_act_q8c[0], g_act_q8c[1], g_act_q8c[2], g_act_q8c[3],
                                       (uint32_t) NR, sz[0], sz[1], sz[2], sz[3]);
                } else {
                    wrap_hvx_q5_1_32x1((uint32_t) K, o1, tiles, g_act_q8c[0], (uint32_t) NR, NULL);
                    wrap_hvx_q5_1_32x2((uint32_t) K, o2a, o2b, tiles, g_act_q8c[0], g_act_q8c[1], (uint32_t) NR, sz[0], sz[1]);
                    wrap_hvx_q5_1_32x4((uint32_t) K, o4[0], o4[1], o4[2], o4[3], tiles,
                                       g_act_q8c[0], g_act_q8c[1], g_act_q8c[2], g_act_q8c[3],
                                       (uint32_t) NR, sz[0], sz[1], sz[2], sz[3]);
                }

                float max_e1 = 0, max_e2 = 0, max_e4 = 0;
                for (int r = 0; r < NR; ++r) {
                    float e = fabsf(o1[r] - ref_y[0][r]);
                    if (e > max_e1) max_e1 = e;
                    e = fabsf(o2a[r] - (ref_y[0][r] + sz[0][r]));
                    if (e > max_e2) max_e2 = e;
                    e = fabsf(o2b[r] - (ref_y[1][r] + sz[1][r]));
                    if (e > max_e2) max_e2 = e;
                    for (int m = 0; m < 4; ++m) {
                        e = fabsf(o4[m][r] - (ref_y[m][r] + sz[m][r]));
                        if (e > max_e4) max_e4 = e;
                    }
                }
                if (max_e1 > 1e-2f || max_e2 > 1e-2f || max_e4 > 1e-2f) {
                    printf("FAIL HVX %s K=%d NR=%d e1=%.6g e2=%.6g e4=%.6g\n",
                           is_q51 ? "Q5_1" : "Q5_0", K, NR, max_e1, max_e2, max_e4);
                    fails++;
                }
            }

            // 3) GET_ROWS flat & tiled parity for Q5_0 and Q5_1
            for (int r = 0; r < NR; r += (NR > 7 ? 7 : 1)) {
                ref_dequant_q5_0_row(&sub0[r * n_kt], g_deq_ref, n_kt);
                wrap_get_rows_flat_q5_0(g_deq_out, &sub0[r * n_kt], (uint32_t) K);
                for (int k = 0; k < K; ++k) {
                    if (fabsf(g_deq_out[k] - g_deq_ref[k]) > 1e-6f) {
                        printf("FAIL GET_ROWS flat Q5_0 K=%d r=%d k=%d got=%g ref=%g\n",
                               K, r, k, g_deq_out[k], g_deq_ref[k]);
                        fails++;
                        break;
                    }
                }
                wrap_get_rows_tiled_q5_0(g_deq_out, g_tiles_q5_0, (uint32_t) n_kt, 768, (uint32_t) r);
                for (int k = 0; k < K; ++k) {
                    if (fabsf(g_deq_out[k] - g_deq_ref[k]) > 1e-6f) {
                        printf("FAIL GET_ROWS tiled Q5_0 K=%d r=%d k=%d got=%g ref=%g\n",
                               K, r, k, g_deq_out[k], g_deq_ref[k]);
                        fails++;
                        break;
                    }
                }

                ref_dequant_q5_1_row(&sub1[r * n_kt], g_deq_ref, n_kt);
                wrap_get_rows_flat_q5_1(g_deq_out, &sub1[r * n_kt], (uint32_t) K);
                for (int k = 0; k < K; ++k) {
                    const float tol = 1e-5f * (1.0f + fabsf(g_deq_ref[k]));
                    if (fabsf(g_deq_out[k] - g_deq_ref[k]) > tol) {
                        printf("FAIL GET_ROWS flat Q5_1 K=%d r=%d k=%d got=%g ref=%g\n",
                               K, r, k, g_deq_out[k], g_deq_ref[k]);
                        fails++;
                        break;
                    }
                }
                wrap_get_rows_tiled_q5_1(g_deq_out, g_tiles_q5_1, (uint32_t) n_kt, 768, (uint32_t) r);
                for (int k = 0; k < K; ++k) {
                    const float tol = 1e-5f * (1.0f + fabsf(g_deq_ref[k]));
                    if (fabsf(g_deq_out[k] - g_deq_ref[k]) > tol) {
                        printf("FAIL GET_ROWS tiled Q5_1 K=%d r=%d k=%d got=%g ref=%g\n",
                               K, r, k, g_deq_out[k], g_deq_ref[k]);
                        fails++;
                        break;
                    }
                }
            }
        }
    }

    // Timing summary for K=896 (28 tiles)
    pack_q5_0_tiles_ref(g_tiles_q5_0, g_w_q5_0, 32, MAX_KT, 768);
    pack_q5_1_tiles_ref(g_tiles_q5_1, g_w_q5_1, 32, MAX_KT, 768);
    tiled_dequantize_state_t st;
    memset(&st, 0, sizeof(st));
    st.dst = g_hmx_out;
    st.aligned_tile_size = 768;

    float o[4][32];
    st.src = g_tiles_q5_0;
    uint64_t t0 = hexagon_sim_read_pcycles();
    wrap_hmx_q5_0(&st, 0, MAX_KT);
    uint64_t c_hmx0 = hexagon_sim_read_pcycles() - t0;

    t0 = hexagon_sim_read_pcycles();
    wrap_hvx_q5_0_32x1(MAX_K, o[0], g_tiles_q5_0, g_act_q8c[0], 32, NULL);
    uint64_t c_dot1 = hexagon_sim_read_pcycles() - t0;

    t0 = hexagon_sim_read_pcycles();
    wrap_hvx_q5_0_32x4(MAX_K, o[0], o[1], o[2], o[3], g_tiles_q5_0,
                       g_act_q8c[0], g_act_q8c[1], g_act_q8c[2], g_act_q8c[3],
                       32, NULL, NULL, NULL, NULL);
    uint64_t c_dot4 = hexagon_sim_read_pcycles() - t0;

    printf("Q5_0/Q5_1 sim K=896 (28 tiles): hmx_dq=%llu cyc (%.1f/tile) | hvx_32x1=%llu cyc | hvx_32x4=%llu cyc | fails=%d\n",
           (unsigned long long) c_hmx0, (double) c_hmx0 / MAX_KT,
           (unsigned long long) c_dot1, (unsigned long long) c_dot4, fails);
    return fails ? 1 : 0;
}
