// Multi-arch Hexagon simulator (v73 / v79 / v81 / v85) production -O3 indirect-ABI
// parity, NaN/Inf guard, zero-spill audit & cycle benchmark for IQ3_XXS kernels:
//   - tiled_vec_dot_iq3_xxs_32x1 / _32x2 / _32x4 (L1D htp_q8_compact_b128)
//   - dequantize_tiled_weight_to_fp16_task_iq3_xxs (HMX FP16 tile dequantizer)

#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <hexagon_sim_timer.h>

#include "dma-queue.h"
#include "hvx-utils.h"
#include "hvx-arith.h"
#include "hvx-reduce.h"
#include "hvx-copy.h"
#include "hvx-sigmoid.h"

#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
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

#define TEST_K       2048u
#define TEST_N_SB    (TEST_K / 256u)
#define TEST_N_TILES (TEST_K / 32u)

typedef void (*fn_32x1_t)(uint32_t, float * restrict, const void * restrict, const void * restrict,
                          uint32_t, const float * restrict);
typedef void (*fn_32x2_t)(uint32_t, float * restrict, float * restrict, const void * restrict,
                          const void * restrict, const void * restrict, uint32_t,
                          const float * restrict, const float * restrict);
typedef void (*fn_32x4_t)(uint32_t, float * restrict, float * restrict, float * restrict, float * restrict,
                          const void * restrict, const void * restrict, const void * restrict,
                          const void * restrict, const void * restrict, uint32_t,
                          const float * restrict, const float * restrict,
                          const float * restrict, const float * restrict);

static volatile fn_32x1_t g_fn_32x1 = tiled_vec_dot_iq3_xxs_32x1;
static volatile fn_32x2_t g_fn_32x2 = tiled_vec_dot_iq3_xxs_32x2;
static volatile fn_32x4_t g_fn_32x4 = tiled_vec_dot_iq3_xxs_32x4;
static volatile tiled_dequant_task_fn_t g_fn_hmx = dequantize_tiled_weight_to_fp16_task_iq3_xxs;

static uint32_t g_rng = 0x5A3C961Fu;
static inline uint32_t xorshift32(void) {
    uint32_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng = x;
    return x;
}

static inline uint32_t f32_bits(float v) {
    uint32_t u;
    memcpy(&u, &v, 4);
    return u;
}

static inline uint16_t f16_bits(const __fp16 * p) {
    uint16_t u;
    memcpy(&u, p, 2);
    return u;
}

static float rand_scale_f32(uint32_t idx) {
    static const float table[16] = {
        0.00390625f, -0.0078125f, 0.015625f, -0.03125f,
        0.046875f,   -0.0625f,    0.09375f,  -0.125f,
        0.1875f,     -0.25f,      0.375f,    -0.5f,
        0.0f,        -0.0234375f, 0.0703125f, 0.625f,
    };
    return table[idx & 15u];
}

// Buffers
static block_iq3_xxs g_blocks[32][TEST_N_SB];
static uint8_t       g_vtcm_tiles[TEST_N_TILES * 512u] __attribute__((aligned(128)));
static float         g_act_f32[4][TEST_K]              __attribute__((aligned(128)));
static uint8_t       g_act_q8[4][(TEST_K / 128u) * HTP_MM_ACT_B128_SIZE_Q8_COMPACT] __attribute__((aligned(128)));
static float         g_bias[4][32]                     __attribute__((aligned(128)));
static __fp16        g_hmx_out[TEST_N_TILES * HTP_MM_HMX_TILE_N_ELMS] __attribute__((aligned(128)));

static void pack_blocks_to_vtcm_tiles(void) {
    memset(g_vtcm_tiles, 0xA5, sizeof(g_vtcm_tiles));
    for (uint32_t sb = 0; sb < TEST_N_SB; ++sb) {
        for (uint32_t kt_local = 0; kt_local < 8u; ++kt_local) {
            uint8_t * tile = g_vtcm_tiles + (sb * 8u + kt_local) * 512u;
            memset(tile + 384, 0, 128);
            for (uint32_t row = 0; row < 32u; ++row) {
                const block_iq3_xxs * b = &g_blocks[row][sb];
                const uint8_t * qs  = b->qs + kt_local * 8u;
                const uint8_t * sas = b->qs + QK_K / 4u + kt_local * 4u;
                for (uint32_t g = 0; g < 4u; ++g) {
                    tile[g * 32u + row]         = qs[g];
                    tile[128u + g * 32u + row]  = qs[4u + g];
                }
                memcpy(tile + 256u + row * 4u, sas, 4);
                if ((row >> 2) == kt_local) {
                    memcpy(tile + 384u + (row & 3u) * 2u, &b->d, sizeof(b->d));
                }
            }
        }
    }
}

static void init_test_data(void) {
    // Cover all 256 iq3xxs_grid indices, all 128 ksigns_iq2xs indices, all 16 4-bit scales,
    // and edge-case d values (including 0.0 and negative scales).
    for (uint32_t row = 0; row < 32u; ++row) {
        for (uint32_t sb = 0; sb < TEST_N_SB; ++sb) {
            block_iq3_xxs * b = &g_blocks[row][sb];
            __fp16 dh = (__fp16) rand_scale_f32(row + sb * 5u);
            memcpy(&b->d, &dh, 2);
            for (uint32_t i = 0; i < 64u; ++i) {
                if (sb == 0u) {
                    b->qs[i] = (uint8_t) ((row * 8u + i) & 255u);
                } else {
                    b->qs[i] = (uint8_t) (xorshift32() & 255u);
                }
            }
            for (uint32_t ib32 = 0; ib32 < 8u; ++ib32) {
                uint32_t sc4, s0, s1, s2, s3;
                if (sb == 0u) {
                    sc4 = (row + ib32) & 15u;
                    s0  = (row * 4u + ib32 + 0u) & 127u;
                    s1  = (row * 4u + ib32 + 32u) & 127u;
                    s2  = (row * 4u + ib32 + 64u) & 127u;
                    s3  = (row * 4u + ib32 + 96u) & 127u;
                } else {
                    uint32_t r = xorshift32();
                    sc4 = (r >> 28) & 15u;
                    s0  = (r >>  0) & 127u;
                    s1  = (r >>  7) & 127u;
                    s2  = (r >> 14) & 127u;
                    s3  = (r >> 21) & 127u;
                }
                uint32_t aux32 = (sc4 << 28) | (s3 << 21) | (s2 << 14) | (s1 << 7) | s0;
                memcpy(b->qs + QK_K / 4u + ib32 * 4u, &aux32, 4);
            }
        }
    }
    pack_blocks_to_vtcm_tiles();

    for (uint32_t c = 0; c < 4u; ++c) {
        for (uint32_t k = 0; k < TEST_K; ++k) {
            int32_t v = (int32_t) (xorshift32() % 2001u) - 1000;
            g_act_f32[c][k] = (float) v * 0.003125f * (float) (c + 1u);
        }
        for (uint32_t blk = 0; blk < TEST_K / 128u; ++blk) {
            quantize_block_f32_q8_compact_tiled(
                &g_act_f32[c][blk * 128u],
                g_act_q8[c] + blk * HTP_MM_ACT_B128_SIZE_Q8_COMPACT);
        }
        for (uint32_t r = 0; r < 32u; ++r) {
            g_bias[c][r] = ((float) ((int32_t) (r * 7u + c * 13u) - 100)) * 0.125f;
        }
    }
}

static inline float fast_f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t) (h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t f;
    if (e == 0u) {
        if (m == 0u) {
            f = s;
        } else {
            e = 127u - 14u;
            while ((m & 0x400u) == 0u) {
                m <<= 1;
                e--;
            }
            m &= 0x3FFu;
            f = s | (e << 23) | (m << 13);
        }
    } else if (e == 31u) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + (127u - 15u)) << 23) | (m << 13);
    }
    float out;
    memcpy(&out, &f, 4);
    return out;
}

static inline uint16_t fast_f32_to_f16(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    uint32_t s = (u >> 16) & 0x8000u;
    int32_t  e = (int32_t) ((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = u & 0x7FFFFFu;
    if (e <= 0) {
        if (e < -10) return (uint16_t) s;
        m |= 0x800000u;
        uint32_t sh = (uint32_t) (14 - e);
        uint32_t r  = (m >> sh);
        uint32_t rem = m & ((1u << sh) - 1u);
        uint32_t half = 1u << (sh - 1u);
        if (rem > half || (rem == half && (r & 1u))) r++;
        return (uint16_t) (s | r);
    }
    if (e >= 31) return (uint16_t) (s | 0x7C00u);
    uint32_t r   = m >> 13;
    uint32_t rem = m & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) {
        r++;
        if (r == 0x400u) { r = 0; e++; }
    }
    if (e >= 31) return (uint16_t) (s | 0x7C00u);
    return (uint16_t) (s | ((uint32_t) e << 10) | r);
}

static void scalar_ref_dot_q8_compact(uint32_t col, float out[32]) {
    const struct htp_q8_compact_b128 * y = (const struct htp_q8_compact_b128 *) g_act_q8[col];
    for (uint32_t row = 0; row < 32u; ++row) {
        float acc = 0.0f;
        for (uint32_t sb = 0; sb < TEST_N_SB; ++sb) {
            const block_iq3_xxs * blk = &g_blocks[row][sb];
            uint16_t d_u16;
            memcpy(&d_u16, &blk->d, 2);
            const float d = fast_f16_to_f32(d_u16);
            const uint8_t * qs  = blk->qs;
            const uint8_t * sas = blk->qs + QK_K / 4u;
            float sb_acc = 0.0f;
            for (uint32_t kt = 0; kt < 8u; ++kt) {
                uint32_t aux32;
                memcpy(&aux32, sas + 4u * kt, 4);
                const int32_t ls = (int32_t) (((aux32 >> 28) << 1) | 1u);
                const struct htp_q8_compact_b128 * b = y + sb * 2u + (kt >> 2);
                const uint32_t sub = kt & 3u;
                const float da = fast_f16_to_f32((uint16_t) (b->ds_f16[sub] & 0xFFFFu));
                const int8_t * q = b->q + sub * 32u;
                int32_t isum = 0;
                for (uint32_t l = 0; l < 4u; ++l) {
                    const uint8_t signs = ksigns_iq2xs[(aux32 >> (7u * l)) & 127u];
                    const uint8_t * g1  = (const uint8_t *) (iq3xxs_grid + qs[kt * 8u + 2u * l + 0u]);
                    const uint8_t * g2  = (const uint8_t *) (iq3xxs_grid + qs[kt * 8u + 2u * l + 1u]);
                    for (uint32_t j = 0; j < 4u; ++j) {
                        int32_t w1 = (signs & kmask_iq2xs[j + 0u]) ? -(int32_t) g1[j] : (int32_t) g1[j];
                        int32_t w2 = (signs & kmask_iq2xs[j + 4u]) ? -(int32_t) g2[j] : (int32_t) g2[j];
                        isum += w1 * (int32_t) q[l * 8u + j + 0u] + w2 * (int32_t) q[l * 8u + j + 4u];
                    }
                }
                sb_acc += (float) (isum * ls) * da;
            }
            acc += sb_acc * (d * 0.25f);
        }
        out[row] = acc;
    }
}

static int test_table_and_sign_exactness(void) {
    const HVX_Vector * lut = (const HVX_Vector *) iq3_xxs_vlut_tbl;
    uint8_t idx_buf[128] __attribute__((aligned(128)));
    uint8_t out_g[4][128] __attribute__((aligned(128)));
    for (int half = 0; half < 2; ++half) {
        for (int i = 0; i < 128; ++i) {
            idx_buf[i] = (uint8_t) (half * 128 + i);
        }
        HVX_Vector v_qs = hvx_vmem(idx_buf);
        HVX_Vector g0, g1, g2, g3;
        iq3_xxs_decode_4g_codes(v_qs, lut, -2, &g0, &g1, &g2, &g3);
        hvx_vmem(out_g[0]) = g0;
        hvx_vmem(out_g[1]) = g1;
        hvx_vmem(out_g[2]) = g2;
        hvx_vmem(out_g[3]) = g3;
        for (int grp = 0; grp < 4; ++grp) {
            for (int r = 0; r < 32; ++r) {
                int idx = half * 128 + grp * 32 + r;
                const uint8_t * ref = (const uint8_t *) (iq3xxs_grid + idx);
                for (int k = 0; k < 4; ++k) {
                    uint8_t got_code = out_g[grp][r * 4 + k];
                    uint8_t ref_code = ref[k] >> 3;
                    if (got_code != ref_code) {
                        printf("FAIL table idx=%d k=%d got=%u ref=%u\n", idx, k, got_code, ref_code);
                        return 1;
                    }
                }
            }
        }
    }

    // Verify inline ksigns_iq2xs parity expansion for all 128 values.
    uint32_t aux_in[32]  __attribute__((aligned(128)));
    uint32_t sgn_out[32] __attribute__((aligned(128)));
    for (uint32_t r = 0; r < 32u; ++r) {
        uint32_t i0 = (r * 4u + 0u) & 127u;
        uint32_t i1 = (r * 4u + 1u) & 127u;
        uint32_t i2 = (r * 4u + 2u) & 127u;
        uint32_t i3 = (r * 4u + 3u) & 127u;
        aux_in[r] = ((r & 15u) << 28) | (i3 << 21) | (i2 << 14) | (i1 << 7) | i0;
    }
    hvx_vmem(sgn_out) = iq3_xxs_expand_signs32(hvx_vmem(aux_in));
    for (uint32_t r = 0; r < 32u; ++r) {
        for (uint32_t l = 0; l < 4u; ++l) {
            uint32_t idx = (r * 4u + l) & 127u;
            uint8_t got  = (uint8_t) ((sgn_out[r] >> (l * 8u)) & 0xFFu);
            uint8_t ref  = ksigns_iq2xs[idx];
            if (got != ref) {
                printf("FAIL ksigns idx=%u got=0x%02x ref=0x%02x\n", (unsigned) idx, got, ref);
                return 1;
            }
        }
    }
    printf("TABLE_CHECK: 256x4 grid + 128 ksigns BIT-EXACT PASS\n");
    return 0;
}

static int test_hvx_parity_and_bench(void) {
    float ref[4][32];
    float o1[4][32], o2[4][32], o4[4][32];
    for (uint32_t c = 0; c < 4u; ++c) {
        scalar_ref_dot_q8_compact(c, ref[c]);
    }

    // Indirect-ABI calls (prevents cross-call specialization / constant folding)
    for (uint32_t c = 0; c < 4u; ++c) {
        g_fn_32x1(TEST_K, o1[c], g_vtcm_tiles, g_act_q8[c], 32u, NULL);
    }
    g_fn_32x2(TEST_K, o2[0], o2[1], g_vtcm_tiles, g_act_q8[0], g_act_q8[1], 32u, NULL, NULL);
    g_fn_32x2(TEST_K, o2[2], o2[3], g_vtcm_tiles, g_act_q8[2], g_act_q8[3], 32u, NULL, NULL);
    g_fn_32x4(TEST_K, o4[0], o4[1], o4[2], o4[3], g_vtcm_tiles,
              g_act_q8[0], g_act_q8[1], g_act_q8[2], g_act_q8[3], 32u, NULL, NULL, NULL, NULL);

    int bit_diff_1v2 = 0, bit_diff_1v4 = 0, bad_fp = 0;
    double sum_sq_err = 0.0, sum_sq_ref = 0.0;
    float max_abs = 0.0f;
    for (uint32_t c = 0; c < 4u; ++c) {
        for (uint32_t r = 0; r < 32u; ++r) {
            if (isnan(o1[c][r]) || isinf(o1[c][r]) ||
                isnan(o2[c][r]) || isinf(o2[c][r]) ||
                isnan(o4[c][r]) || isinf(o4[c][r])) {
                bad_fp++;
            }
            if (f32_bits(o1[c][r]) != f32_bits(o2[c][r])) bit_diff_1v2++;
            if (f32_bits(o1[c][r]) != f32_bits(o4[c][r])) bit_diff_1v4++;
            float diff = fabsf(o1[c][r] - ref[c][r]);
            if (diff > max_abs) max_abs = diff;
            sum_sq_err += (double) diff * (double) diff;
            sum_sq_ref += (double) ref[c][r] * (double) ref[c][r];
        }
    }
    double rel_rms = sqrt(sum_sq_err / (sum_sq_ref + 1e-30));

    // Ragged valid_rows + bias (sz != NULL) guard check
    const uint32_t ragged_cases[5] = { 1u, 7u, 17u, 31u, 32u };
    int ragged_err = 0;
    for (int ci = 0; ci < 5; ++ci) {
        const uint32_t vr = ragged_cases[ci];
        float b1[4][32], b2[4][32], b4[4][32];
        const float sentinel = -99999.25f;
        for (uint32_t c = 0; c < 4u; ++c) {
            for (uint32_t r = 0; r < 32u; ++r) {
                b1[c][r] = b2[c][r] = b4[c][r] = sentinel;
            }
            g_fn_32x1(TEST_K, b1[c], g_vtcm_tiles, g_act_q8[c], vr, g_bias[c]);
        }
        g_fn_32x2(TEST_K, b2[0], b2[1], g_vtcm_tiles, g_act_q8[0], g_act_q8[1], vr, g_bias[0], g_bias[1]);
        g_fn_32x2(TEST_K, b2[2], b2[3], g_vtcm_tiles, g_act_q8[2], g_act_q8[3], vr, g_bias[2], g_bias[3]);
        g_fn_32x4(TEST_K, b4[0], b4[1], b4[2], b4[3], g_vtcm_tiles,
                  g_act_q8[0], g_act_q8[1], g_act_q8[2], g_act_q8[3], vr,
                  g_bias[0], g_bias[1], g_bias[2], g_bias[3]);
        for (uint32_t c = 0; c < 4u; ++c) {
            for (uint32_t r = 0; r < 32u; ++r) {
                if (r < vr) {
                    if (f32_bits(b1[c][r]) != f32_bits(b2[c][r]) ||
                        f32_bits(b1[c][r]) != f32_bits(b4[c][r])) {
                        ragged_err++;
                    }
                    if (fabsf(b1[c][r] - (o1[c][r] + g_bias[c][r])) > 1e-4f) {
                        ragged_err++;
                    }
                } else {
                    if (f32_bits(b1[c][r]) != f32_bits(sentinel) ||
                        f32_bits(b2[c][r]) != f32_bits(sentinel) ||
                        f32_bits(b4[c][r]) != f32_bits(sentinel)) {
                        ragged_err++;
                    }
                }
            }
        }
    }

    printf("HVX_PARITY: bit_diff(1v2=%d, 1v4=%d) bad_fp=%d ragged_err=%d max_abs=%.3e rel_rms=%.3e\n",
           bit_diff_1v2, bit_diff_1v4, bad_fp, ragged_err, max_abs, rel_rms);
    if (bit_diff_1v2 != 0 || bit_diff_1v4 != 0 || bad_fp != 0 || ragged_err != 0 || rel_rms > 1e-5) {
        return 1;
    }

    // Cycle benchmarks (warm cache, K=2048 -> 64 tiles)
    g_fn_32x1(TEST_K, o1[0], g_vtcm_tiles, g_act_q8[0], 32u, NULL);
    uint64_t t0 = hexagon_sim_read_pcycles();
    g_fn_32x1(TEST_K, o1[0], g_vtcm_tiles, g_act_q8[0], 32u, NULL);
    uint64_t c1 = hexagon_sim_read_pcycles() - t0;

    g_fn_32x2(TEST_K, o2[0], o2[1], g_vtcm_tiles, g_act_q8[0], g_act_q8[1], 32u, NULL, NULL);
    t0 = hexagon_sim_read_pcycles();
    g_fn_32x2(TEST_K, o2[0], o2[1], g_vtcm_tiles, g_act_q8[0], g_act_q8[1], 32u, NULL, NULL);
    uint64_t c2 = hexagon_sim_read_pcycles() - t0;

    g_fn_32x4(TEST_K, o4[0], o4[1], o4[2], o4[3], g_vtcm_tiles,
              g_act_q8[0], g_act_q8[1], g_act_q8[2], g_act_q8[3], 32u, NULL, NULL, NULL, NULL);
    t0 = hexagon_sim_read_pcycles();
    g_fn_32x4(TEST_K, o4[0], o4[1], o4[2], o4[3], g_vtcm_tiles,
              g_act_q8[0], g_act_q8[1], g_act_q8[2], g_act_q8[3], 32u, NULL, NULL, NULL, NULL);
    uint64_t c4 = hexagon_sim_read_pcycles() - t0;

    printf("HVX_CYCLES (K=%u, %u tiles): 32x1=%llu (%.1f/t) | 32x2=%llu (%.1f/t) | 32x4=%llu (%.1f/t)\n",
           TEST_K, TEST_N_TILES,
           (unsigned long long) c1, (double) c1 / TEST_N_TILES,
           (unsigned long long) c2, (double) c2 / TEST_N_TILES,
           (unsigned long long) c4, (double) c4 / TEST_N_TILES);
    return 0;
}

static int check_hmx_range(uint32_t start_tile, uint32_t end_tile) {
    memset(g_hmx_out, 0x5A, sizeof(g_hmx_out));
    tiled_dequantize_state_t st;
    memset(&st, 0, sizeof(st));
    st.dst               = g_hmx_out;
    st.src               = g_vtcm_tiles;
    st.aligned_tile_size = 512u;
    st.tile_size         = HTP_TENSOR_TILE_SIZE_IQ3_XXS;
    st.n_k_tiles         = TEST_N_TILES;
    st.n_weight_tiles    = TEST_N_TILES;
    st.n_tot_tiles       = TEST_N_TILES;

    g_fn_hmx(&st, start_tile, end_tile);

    int bad_fp = 0;
    int bit_mismatch_fp16 = 0;
    float max_abs_f32 = 0.0f;
    float sum_sq_err = 0.0f, sum_sq_ref = 0.0f;

    for (uint32_t t = start_tile; t < end_tile; ++t) {
        const uint32_t sb = t >> 3;
        const uint32_t kt = t & 7u;
        const uint16_t * tile_out = (const uint16_t *) (g_hmx_out + t * HTP_MM_HMX_TILE_N_ELMS);
        for (uint32_t row = 0; row < 32u; ++row) {
            const block_iq3_xxs * b = &g_blocks[row][sb];
            uint16_t d_u16;
            memcpy(&d_u16, &b->d, 2);
            const float d = fast_f16_to_f32(d_u16);
            uint32_t aux32;
            memcpy(&aux32, b->qs + QK_K / 4u + kt * 4u, 4);
            const float db_2x_f32  = d * 0.5f * (float) (((aux32 >> 28) << 1) | 1u);
            const float db_2x_hf_f = fast_f16_to_f32(fast_f32_to_f16(db_2x_f32));
            const uint8_t * qs = b->qs + kt * 8u;

            for (uint32_t g = 0; g < 8u; ++g) {
                const uint8_t signs = ksigns_iq2xs[(aux32 >> (7u * (g >> 1))) & 127u];
                const uint8_t * grid = (const uint8_t *) (iq3xxs_grid + qs[g]);
                const uint32_t s_off = (g & 1u) * 4u;
                for (uint32_t j = 0; j < 4u; ++j) {
                    // HMX tile layout: dst_v[2*g + (j/2)] holds halfword [row*2 + (j%2)]
                    const uint16_t got_u16 = tile_out[(2u * g + (j >> 1)) * 64u + row * 2u + (j & 1u)];
                    const float got_f = fast_f16_to_f32(got_u16);
                    if (isnan(got_f) || isinf(got_f)) {
                        bad_fp++;
                    }
                    const float sgn = (signs & kmask_iq2xs[s_off + j]) ? -1.0f : 1.0f;
                    const float lut_f = sgn * (float) grid[j] * 0.5f;
                    const uint16_t ref_u16 = fast_f32_to_f16(db_2x_hf_f * lut_f);
                    const float ref_f = fast_f16_to_f32(ref_u16);
                    if (got_u16 != ref_u16) {
                        int ulp = abs((int) got_u16 - (int) ref_u16);
                        if (!((got_f == 0.0f && ref_f == 0.0f)) && ulp > 1) {
                            bit_mismatch_fp16++;
                        }
                    }
                    float diff = fabsf(got_f - ref_f);
                    if (diff > max_abs_f32) max_abs_f32 = diff;
                    sum_sq_err += diff * diff;
                    sum_sq_ref += ref_f * ref_f;
                }
            }
        }
    }
    float rel_rms = sqrtf(sum_sq_err / (sum_sq_ref + 1e-30f));
    printf("HMX_PARITY [%2u..%2u): bad_fp=%d mismatch_gt1ulp=%d max_abs=%.3e rel_rms=%.3e\n",
           (unsigned) start_tile, (unsigned) end_tile, bad_fp, bit_mismatch_fp16, max_abs_f32, rel_rms);
    return (bad_fp != 0 || bit_mismatch_fp16 != 0 || rel_rms > 1e-3) ? 1 : 0;
}

static int test_hmx_parity_and_bench(void) {
    // Full super-block (8 tiles: covers all 256 grid indices, all 128 ksigns, all 16 scales) + unaligned slices
    if (check_hmx_range(0u, 8u) != 0) return 1;
    // Unaligned mid-super-block slices (mirrors multi-thread work-split across 6/8 HVX threads)
    if (check_hmx_range(3u, 10u) != 0) return 1;
    if (check_hmx_range(7u, 9u) != 0) return 1;

    tiled_dequantize_state_t st;
    memset(&st, 0, sizeof(st));
    st.dst               = g_hmx_out;
    st.src               = g_vtcm_tiles;
    st.aligned_tile_size = 512u;
    st.tile_size         = HTP_TENSOR_TILE_SIZE_IQ3_XXS;
    st.n_k_tiles         = TEST_N_TILES;
    st.n_weight_tiles    = TEST_N_TILES;
    st.n_tot_tiles       = TEST_N_TILES;

    g_fn_hmx(&st, 0u, TEST_N_TILES);
    uint64_t t0 = hexagon_sim_read_pcycles();
    g_fn_hmx(&st, 0u, TEST_N_TILES);
    uint64_t c = hexagon_sim_read_pcycles() - t0;
    printf("HMX_CYCLES (%u tiles): total=%llu (%.1f cyc/tile)\n",
           TEST_N_TILES, (unsigned long long) c, (double) c / TEST_N_TILES);
    return 0;
}

int main(void) {
    init_test_data();
    if (test_table_and_sign_exactness() != 0) return 1;
    if (test_hvx_parity_and_bench() != 0) return 1;
    if (test_hmx_parity_and_bench() != 0) return 1;
    printf("ALL IQ3_XXS HVX+HMX SIM TESTS PASSED\n");
    return 0;
}
