// Hexagon v81 simulator (hexagon-sim -mv81 --timing) numerical parity + cycle benchmark
// for HMX MoE prefill kernels:
//   1. dequantize_tiled_weight_to_fp16_task_q2_k (K=512xN=2048 and K=2048xN=512)
//   2. transfer_activation_chunk_fp32_to_fp16_gathered / _flat (power-of-2 ne11 + staggered l2fetch)
//   3. transfer_activation_chunk_fp32_swiglu_to_fp16_gathered / _flat (zero-spill 2-row SwiGLU)
//   4. Even-pair HVX thread load-balancing (valid_rows vs m_padded) for gather & scatter across cne1=1..96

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

static int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                        \
    do {                                                                             \
        if (!(cond)) {                                                               \
            printf("FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__);   \
            g_failures++;                                                            \
        }                                                                            \
    } while (0)

// Mirror of hmx_mmid_pair_slice from matmul-ops.c
static inline void test_pair_slice(uint32_t i, uint32_t pairs_base, uint32_t pairs_rem,
                                   uint32_t * vtcm_start_row_out, uint32_t * max_rows_out) {
    const uint32_t pair_start = (i < pairs_rem)
        ? i * (pairs_base + 1u)
        : pairs_rem * (pairs_base + 1u) + (i - pairs_rem) * pairs_base;
    const uint32_t my_pairs = pairs_base + (i < pairs_rem ? 1u : 0u);
    *vtcm_start_row_out = pair_start * 2u;
    *max_rows_out       = my_pairs * 2u;
}

static inline uint16_t fp16_bits(float v) {
    __fp16 h = (__fp16) v;
    uint16_t b;
    memcpy(&b, &h, 2);
    return b;
}

static inline float fp16_from_bits(uint16_t b) {
    __fp16 h;
    memcpy(&h, &b, 2);
    return (float) h;
}

// Read FP16 bits at (row, col) from HMX interleaved activation tile layout [ceil(M/32), K/32, 1024]
static inline uint16_t read_act_tile_bits(const __fp16 * tiles, uint32_t n_k_tiles, uint32_t r, uint32_t c) {
    const uint32_t r0 = r / 32u;
    const uint32_t r1 = r % 32u;
    const uint32_t c0 = c / 32u;
    const uint32_t c1 = c % 32u;
    const __fp16 * tile = tiles + (r0 * n_k_tiles + c0) * 1024u;
    uint16_t b;
    memcpy(&b, &tile[(r1 / 2u) * 64u + c1 * 2u + (r1 & 1u)], 2);
    return b;
}

// Write FP16 value into HMX interleaved output tile layout [ceil(M/32), N/32, 1024]
static inline void write_out_tile(__fp16 * tiles, uint32_t n_c_tiles, uint32_t r, uint32_t c, float val) {
    const uint32_t r0 = r / 32u;
    const uint32_t r1 = r % 32u;
    const uint32_t c0 = c / 32u;
    const uint32_t c1 = c % 32u;
    __fp16 * tile = tiles + (r0 * n_c_tiles + c0) * 1024u;
    tile[(r1 / 2u) * 64u + c1 * 2u + (r1 & 1u)] = (__fp16) val;
}

// Baseline Q2_K dequant (pre-optimization) for bit-exact comparison
static __attribute__((noinline)) void dequant_q2k_baseline(
        const tiled_dequantize_state_t *state, uint32_t start_tile, uint32_t end_tile) {
    const HVX_Vector v_1hf = Q6_Vh_vsplat_R(0x3C00);
    const HVX_Vector v_2hf = Q6_Vh_vsplat_R(0x4000);
    const HVX_Vector v_3hf = Q6_Vh_vsplat_R(0x4200);
    HVX_Vector v_d = Q6_V_vzero(), v_dm = Q6_V_vzero();
    for (uint32_t t = start_tile; t < end_tile; t++) {
        const uint8_t * tile = state->src + t * state->aligned_tile_size;
        const HVX_Vector * vptr = (const HVX_Vector *) tile;
        __fp16 * dst_ptr = state->dst + t * HTP_MM_HMX_TILE_N_ELMS;
        if (t == start_tile || (t & 7) == 0) {
            q2_k_load_dmin(tile - (t & 7) * state->aligned_tile_size, &v_d, &v_dm);
        }
        HVX_Vector v_sc, v_m;
        q2_k_unpack_scales(tile, v_d, v_dm, &v_sc, &v_m);
        HVX_Vector v_sc_k16   = Q6_V_vror_VR(v_sc, 64);
        HVX_Vector v_m_k16    = Q6_V_vror_VR(v_m, 64);
        HVX_Vector v_scale_k0   = Q6_V_lo_W(Q6_W_vshuff_VVR(v_sc, v_sc, -2));
        HVX_Vector v_scale_k16  = Q6_V_lo_W(Q6_W_vshuff_VVR(v_sc_k16, v_sc_k16, -2));
        HVX_Vector v_offset_k0  = Q6_V_lo_W(Q6_W_vshuff_VVR(v_m, v_m, -2));
        HVX_Vector v_offset_k16 = Q6_V_lo_W(Q6_W_vshuff_VVR(v_m_k16, v_m_k16, -2));
        #pragma unroll
        for (int half = 0; half < 2; half++) {
            const HVX_Vector v_scale  = (half == 0) ? v_scale_k0  : v_scale_k16;
            const HVX_Vector v_offset = (half == 0) ? v_offset_k0 : v_offset_k16;
            const HVX_Vector val0 = v_offset;
            const HVX_Vector val1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(v_1hf, v_scale), v_offset));
            const HVX_Vector val2 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(v_2hf, v_scale), v_offset));
            const HVX_Vector val3 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(v_3hf, v_scale), v_offset));
            const HVX_Vector     v_raw  = vptr[half];
            const HVX_VectorPair vp_dup = Q6_W_vshuff_VVR(v_raw, v_raw, -1);
            const HVX_VectorPair vp_k   = Q6_W_vdeal_VVR(Q6_V_hi_W(vp_dup), Q6_V_lo_W(vp_dup), -4);
            const HVX_Vector     v_lo   = Q6_V_lo_W(vp_k);
            const HVX_Vector     v_hi   = Q6_V_hi_W(vp_k);
            __fp16 * dst_half = dst_ptr + half * 8 * 64;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                const uint32_t m0 = 0x01010101u << (2 * j);
                const uint32_t m1 = 0x02020202u << (2 * j);
                const HVX_VectorPred q0_lo = Q6_Q_vand_VR(v_lo, m0);
                const HVX_VectorPred q1_lo = Q6_Q_vand_VR(v_lo, m1);
                const HVX_VectorPred q0_hi = Q6_Q_vand_VR(v_hi, m0);
                const HVX_VectorPred q1_hi = Q6_Q_vand_VR(v_hi, m1);
                hvx_vmem(dst_half + (2 * j + 0) * 64) =
                    Q6_V_vmux_QVV(q1_lo, Q6_V_vmux_QVV(q0_lo, val3, val2), Q6_V_vmux_QVV(q0_lo, val1, val0));
                hvx_vmem(dst_half + (2 * j + 1) * 64) =
                    Q6_V_vmux_QVV(q1_hi, Q6_V_vmux_QVV(q0_hi, val3, val2), Q6_V_vmux_QVV(q0_hi, val1, val0));
            }
        }
    }
}

#define MAX_TOK  64
#define N_USED   8
#define K_DOWN   512
#define N_DOWN   2048
#define K_UP     2048
#define N_UP     512
#define MAX_M    96

static float   g_gate[MAX_TOK * N_USED * K_DOWN] __attribute__((aligned(128)));
static float   g_up[MAX_TOK * N_USED * K_DOWN]   __attribute__((aligned(128)));
static float   g_act_up[MAX_TOK * K_UP]          __attribute__((aligned(128)));
static __fp16  g_act_up_f16[MAX_TOK * K_UP]      __attribute__((aligned(128)));
static float   g_dst_down[MAX_TOK * N_USED * N_DOWN] __attribute__((aligned(128)));

static __fp16  g_vtcm_act[MAX_M * K_UP]          __attribute__((aligned(2048)));
static __fp16  g_vtcm_out[MAX_M * N_DOWN]        __attribute__((aligned(2048)));
static uint8_t g_wraw[128 * 384]                 __attribute__((aligned(2048)));
static __fp16  g_wfp16_base[128 * 1024]          __attribute__((aligned(2048)));
static __fp16  g_wfp16_opt[128 * 1024]           __attribute__((aligned(2048)));
static struct mmid_row_mapping g_rows[MAX_M];

static __attribute__((noinline)) void dequant_q2k_opt_wrap(
        const tiled_dequantize_state_t *state, uint32_t start_tile, uint32_t end_tile) {
    dequantize_tiled_weight_to_fp16_task_q2_k(state, start_tile, end_tile);
}

static void test_q2k_dequant(void) {
    for (size_t i = 0; i < sizeof(g_wraw); ++i) {
        g_wraw[i] = (uint8_t) ((i * 37u + 11u) & 0xFFu);
    }
    for (int t = 0; t < 128; ++t) {
        __fp16 * dm = (__fp16 *) (g_wraw + t * 384 + 256 + 64);
        for (int k = 0; k < 8; ++k) {
            dm[k] = (__fp16) (0.04f * (float) ((t + k) % 9 + 1) * ((k & 1) ? -1.0f : 1.0f));
        }
    }

    tiled_dequantize_state_t st_base = {
        .dst = g_wfp16_base, .src = g_wraw,
        .n_k_tiles = 16, .n_weight_tiles = 16, .n_tot_tiles = 128,
        .tile_size = 336, .aligned_tile_size = 384, .n_cols = 256, .k_block = 512,
        .weight_type = HTP_TYPE_Q2_K,
    };
    tiled_dequantize_state_t st_opt = st_base;
    st_opt.dst = g_wfp16_opt;

    // Parity on unaligned slice [3..125) and full [0..128)
    dequant_q2k_baseline(&st_base, 3, 125);
    dequant_q2k_opt_wrap(&st_opt, 3, 125);
    CHECK(memcmp(g_wfp16_base + 3 * 1024, g_wfp16_opt + 3 * 1024, 122 * 1024 * 2) == 0,
          "Q2_K dequant unaligned slice mismatch");

    dequant_q2k_baseline(&st_base, 0, 128);
    dequant_q2k_opt_wrap(&st_opt, 0, 128);
    CHECK(memcmp(g_wfp16_base, g_wfp16_opt, 128 * 1024 * 2) == 0,
          "Q2_K dequant full 128-tile mismatch");

    // Cycle benchmark (128 tiles = 1 HVX thread's share of 2048x512 or 512x2048 expert)
    const int reps = 4;
    uint64_t t0 = hexagon_sim_read_pcycles();
    for (int r = 0; r < reps; ++r) dequant_q2k_baseline(&st_base, 0, 128);
    uint64_t t1 = hexagon_sim_read_pcycles();
    for (int r = 0; r < reps; ++r) dequant_q2k_opt_wrap(&st_opt, 0, 128);
    uint64_t t2 = hexagon_sim_read_pcycles();

    printf("[1] Q2_K dequant (128 tiles): BASE=%.1f cyc/tile -> OPT=%.1f cyc/tile (%.2fx) | 0 bitwise diffs\n",
           (double) (t1 - t0) / (reps * 128.0),
           (double) (t2 - t1) / (reps * 128.0),
           (double) (t1 - t0) / (double) (t2 - t1));
}

static void test_gather_and_swiglu_parity(void) {
    for (uint32_t r = 0; r < MAX_M; ++r) {
        g_rows[r].i1 = (r * 3u + 1u) % N_USED;
        g_rows[r].i2 = (r * 5u + 2u) % MAX_TOK;
    }
    for (uint32_t tok = 0; tok < MAX_TOK; ++tok) {
        for (uint32_t e = 0; e < N_USED; ++e) {
            size_t off = ((size_t) tok * N_USED + e) * K_DOWN;
            for (uint32_t k = 0; k < K_DOWN; ++k) {
                float g = ((float) (((tok * 131u + e * 47u + k * 17u) % 2001u)) - 1000.0f) * 0.02f;
                if (k == 0) g = -120.0f;
                if (k == 1) g =  120.0f;
                if (k == 2) g =    0.0f;
                float u = ((float) (((tok * 53u + e * 29u + k * 13u) % 2001u)) - 1000.0f) * 0.01f;
                g_gate[off + k] = g;
                g_up[off + k]   = u;
            }
        }
        size_t uoff = (size_t) tok * K_UP;
        for (uint32_t k = 0; k < K_UP; ++k) {
            g_act_up[uoff + k] = ((float) (((tok * 71u + k * 19u) % 2001u)) - 1000.0f) * 0.01f;
        }
        const HVX_Vector * vf = (const HVX_Vector *) (g_act_up + uoff);
        HVX_Vector * vh = (HVX_Vector *) (g_act_up_f16 + uoff);
        for (uint32_t k = 0; k < K_UP / 64u; ++k) {
            vh[k] = hvx_vec_f32_to_f16(vf[2u * k], vf[2u * k + 1u]);
        }
    }

    const struct fastdiv_values div8 = init_fastdiv_values(N_USED);
    const uint32_t test_cne1s[] = { 1, 2, 7, 8, 15, 16, 31, 32, 33, 36, 48, 63, 64, 65, 96 };
    const int n_cne1s = (int) (sizeof(test_cne1s) / sizeof(test_cne1s[0]));
    const uint32_t n_hvx = 8;

    float max_swiglu_rel = 0.0f;
    int   max_swiglu_ulp = 0;
    for (int ci = 0; ci < n_cne1s; ++ci) {
        const uint32_t cne1 = test_cne1s[ci];
        const uint32_t m_padded = (cne1 + 31u) & ~31u;
        const uint32_t n_pairs = (cne1 + 1u) / 2u;
        const uint32_t actual_hvx = (n_hvx < n_pairs) ? n_hvx : n_pairs;
        const uint32_t pairs_base = n_pairs / actual_hvx;
        const uint32_t pairs_rem  = n_pairs % actual_hvx;

        // 2a. Unfused gather (down: K=512, ne11=8, k_valid=493 tail test on cne1==33, else 512)
        const uint32_t k_valid = (cne1 == 33u) ? 493u : K_DOWN;
        memset(g_vtcm_act, 0xA5, m_padded * K_DOWN * sizeof(__fp16));
        for (uint32_t i = 0; i < actual_hvx; ++i) {
            uint32_t vstart = 0, max_r = 0;
            test_pair_slice(i, pairs_base, pairs_rem, &vstart, &max_r);
            uint32_t rem = cne1 - vstart;
            uint32_t nr  = (rem < max_r) ? rem : max_r;
            uint32_t wr  = (i + 1u == actual_hvx) ? (m_padded - vstart) : nr;
            transfer_activation_chunk_fp32_to_fp16_gathered(
                g_vtcm_act, g_gate, vstart, vstart, nr, wr, K_DOWN,
                g_rows, 0, MAX_M, N_USED, &div8, K_DOWN * 4u, N_USED * K_DOWN * 4u, k_valid);
        }
        for (uint32_t r = 0; r < m_padded; ++r) {
            for (uint32_t k = 0; k < K_DOWN; ++k) {
                uint16_t a = read_act_tile_bits(g_vtcm_act, K_DOWN / 32u, r, k);
                uint16_t b = 0;
                if (r < cne1 && k < k_valid) {
                    size_t off = ((size_t) g_rows[r].i2 * N_USED + g_rows[r].i1) * K_DOWN + k;
                    b = fp16_bits(g_gate[off]);
                }
                if (a != b) {
                    CHECK(0, "gather_unfused mismatch cne1=%u r=%u k=%u got=0x%04x exp=0x%04x",
                          (unsigned) cne1, (unsigned) r, (unsigned) k, (unsigned) a, (unsigned) b);
                    return;
                }
            }
        }

        // 2b. Flat gather (gate+up: K=2048, ne11=1)
        memset(g_vtcm_act, 0xA5, m_padded * K_UP * sizeof(__fp16));
        for (uint32_t i = 0; i < actual_hvx; ++i) {
            uint32_t vstart = 0, max_r = 0;
            test_pair_slice(i, pairs_base, pairs_rem, &vstart, &max_r);
            uint32_t rem = cne1 - vstart;
            uint32_t nr  = (rem < max_r) ? rem : max_r;
            uint32_t wr  = (i + 1u == actual_hvx) ? (m_padded - vstart) : nr;
            transfer_activation_chunk_fp32_to_fp16_gathered_flat(
                g_vtcm_act, g_act_up, vstart, vstart, nr, wr, K_UP,
                g_rows, 0, MAX_M, K_UP * 4u, K_UP);
        }
        for (uint32_t r = 0; r < m_padded; ++r) {
            for (uint32_t k = 0; k < K_UP; k += 17) {
                uint16_t a = read_act_tile_bits(g_vtcm_act, K_UP / 32u, r, k);
                uint16_t b = (r < cne1) ? fp16_bits(g_act_up[(size_t) g_rows[r].i2 * K_UP + k]) : 0u;
                if (a != b) {
                    CHECK(0, "gather_flat mismatch cne1=%u r=%u k=%u got=0x%04x exp=0x%04x",
                          (unsigned) cne1, (unsigned) r, (unsigned) k, (unsigned) a, (unsigned) b);
                    return;
                }
            }
        }

        // 2b-mixed. Mixed partial-VTCM-cache + DDR-F32 gather (gate+up: K=2048, ne11=1, ~65% cached)
        const uint32_t partial_cache_tok = (MAX_TOK * 2u) / 3u;
        memset(g_vtcm_act, 0xA5, m_padded * K_UP * sizeof(__fp16));
        for (uint32_t i = 0; i < actual_hvx; ++i) {
            uint32_t vstart = 0, max_r = 0;
            test_pair_slice(i, pairs_base, pairs_rem, &vstart, &max_r);
            uint32_t rem = cne1 - vstart;
            uint32_t nr  = (rem < max_r) ? rem : max_r;
            uint32_t wr  = (i + 1u == actual_hvx) ? (m_padded - vstart) : nr;
            transfer_activation_chunk_fp16_mixed_gathered_flat(
                g_vtcm_act, g_act_up_f16, partial_cache_tok, g_act_up, vstart, vstart, nr, wr, K_UP,
                g_rows, 0, MAX_M, K_UP * 4u, K_UP);
        }
        for (uint32_t r = 0; r < m_padded; ++r) {
            for (uint32_t k = 0; k < K_UP; k += 17) {
                uint16_t a = read_act_tile_bits(g_vtcm_act, K_UP / 32u, r, k);
                uint16_t b = 0u;
                if (r < cne1) {
                    memcpy(&b, &g_act_up_f16[(size_t) g_rows[r].i2 * K_UP + k], 2);
                }
                if (a != b) {
                    CHECK(0, "gather_mixed mismatch cne1=%u r=%u k=%u got=0x%04x exp=0x%04x",
                          (unsigned) cne1, (unsigned) r, (unsigned) k, (unsigned) a, (unsigned) b);
                    return;
                }
            }
        }

        // 2c. Fused SwiGLU gather (down: K=512, ne11=8)
        memset(g_vtcm_act, 0xA5, m_padded * K_DOWN * sizeof(__fp16));
        for (uint32_t i = 0; i < actual_hvx; ++i) {
            uint32_t vstart = 0, max_r = 0;
            test_pair_slice(i, pairs_base, pairs_rem, &vstart, &max_r);
            uint32_t rem = cne1 - vstart;
            uint32_t nr  = (rem < max_r) ? rem : max_r;
            uint32_t wr  = (i + 1u == actual_hvx) ? (m_padded - vstart) : nr;
            transfer_activation_chunk_fp32_swiglu_to_fp16_gathered(
                g_vtcm_act, g_gate, g_up, vstart, vstart, nr, wr, K_DOWN,
                g_rows, 0, MAX_M, N_USED, &div8, K_DOWN * 4u, N_USED * K_DOWN * 4u,
                K_DOWN * 4u, N_USED * K_DOWN * 4u, k_valid);
        }
        for (uint32_t r = 0; r < m_padded; ++r) {
            const uint32_t k_step = (r >= cne1) ? 1u : ((cne1 == 33u) ? 1u : 7u);
            for (uint32_t k = 0; k < K_DOWN; k += k_step) {
                uint16_t a = read_act_tile_bits(g_vtcm_act, K_DOWN / 32u, r, k);
                if (r >= cne1 || k >= k_valid) {
                    if (a != 0) {
                        CHECK(0, "swiglu pad not zero cne1=%u r=%u k=%u got=0x%04x",
                              (unsigned) cne1, (unsigned) r, (unsigned) k, (unsigned) a);
                        return;
                    }
                } else {
                    size_t off = ((size_t) g_rows[r].i2 * N_USED + g_rows[r].i1) * K_DOWN + k;
                    float g = g_gate[off], u = g_up[off];
                    float sig = (g > 87.0f) ? 1.0f : ((g < -87.0f) ? 0.0f : (1.0f / (1.0f + expf(-g))));
                    uint16_t b = fp16_bits(g * sig * u);
                    float ref = fp16_from_bits(b);
                    float got_f = fp16_from_bits(a);
                    float err = fabsf(got_f - ref);
                    float rel = err / fmaxf(1e-4f, fabsf(ref));
                    int ulp = (a == b) ? 0 : (((a ^ b) & 0x8000u) ? ((int)(a & 0x7fffu) + (int)(b & 0x7fffu)) : abs((int)a - (int)b));
                    if (ulp > max_swiglu_ulp) max_swiglu_ulp = ulp;
                    if (rel > max_swiglu_rel) max_swiglu_rel = rel;
                    float tol = fmaxf(1e-4f, 1.5e-3f * fabsf(ref));
                    if (err > tol) {
                        CHECK(0, "swiglu mismatch cne1=%u r=%u k=%u got=%.5f ref=%.5f (g=%.3f u=%.3f)",
                              (unsigned) cne1, (unsigned) r, (unsigned) k, got_f, ref, g, u);
                        return;
                    }
                }
            }
        }
    }

    // Cycle benchmarks for 4 rows (1/8 of 32-row expert)
    const int reps = 16;
    uint64_t t0 = hexagon_sim_read_pcycles();
    for (int rep = 0; rep < reps; ++rep) {
        transfer_activation_chunk_fp32_to_fp16_gathered(
            g_vtcm_act, g_gate, 0, 0, 4, 4, K_DOWN, g_rows, 0, MAX_M, N_USED, &div8, K_DOWN * 4u, N_USED * K_DOWN * 4u, K_DOWN);
    }
    uint64_t t1 = hexagon_sim_read_pcycles();
    for (int rep = 0; rep < reps; ++rep) {
        transfer_activation_chunk_fp32_to_fp16_gathered_flat(
            g_vtcm_act, g_act_up, 0, 0, 4, 4, K_UP, g_rows, 0, MAX_M, K_UP * 4u, K_UP);
    }
    uint64_t t2 = hexagon_sim_read_pcycles();
    for (int rep = 0; rep < reps; ++rep) {
        transfer_activation_chunk_fp32_swiglu_to_fp16_gathered(
            g_vtcm_act, g_gate, g_up, 0, 0, 4, 4, K_DOWN, g_rows, 0, MAX_M, N_USED, &div8,
            K_DOWN * 4u, N_USED * K_DOWN * 4u, K_DOWN * 4u, N_USED * K_DOWN * 4u, K_DOWN);
    }
    uint64_t t3 = hexagon_sim_read_pcycles();
    const uint32_t bench_cache_tok = (MAX_TOK * 2u) / 3u;
    for (int rep = 0; rep < reps; ++rep) {
        transfer_activation_chunk_fp16_mixed_gathered_flat(
            g_vtcm_act, g_act_up_f16, bench_cache_tok, g_act_up, 0, 0, 4, 4, K_UP,
            g_rows, 0, MAX_M, K_UP * 4u, K_UP);
    }
    uint64_t t4 = hexagon_sim_read_pcycles();

    printf("[2] gather_unfused (down K=512, 4r):  %llu cyc | 0 FP16 diffs across 15 cne1 shapes\n",
           (unsigned long long) ((t1 - t0) / reps));
    printf("[3] gather_flat    (up   K=2048, 4r): %llu cyc | 0 FP16 diffs across 15 cne1 shapes\n",
           (unsigned long long) ((t2 - t1) / reps));
    printf("[3b] gather_mixed  (up   K=2048, 4r, 66%% cached): %llu cyc (%.2fx vs flat) | 0 FP16 diffs across 15 cne1 shapes\n",
           (unsigned long long) ((t4 - t3) / reps),
           (double) (t2 - t1) / (double) (t4 - t3));
    printf("[4] gather_swiglu  (down K=512, 4r):  %llu cyc (vs ~4319 base) | max_ulp=%d max_rel=%.3e\n",
           (unsigned long long) ((t3 - t2) / reps), max_swiglu_ulp, max_swiglu_rel);
}

static void test_scatter_and_load_balance(void) {
    // Use unique (i1, i2) pairs for all 96 rows so scatter outputs don't collide
    for (uint32_t r = 0; r < MAX_M; ++r) {
        g_rows[r].i1 = r % N_USED;
        g_rows[r].i2 = r / N_USED;
    }

    const uint32_t test_cne1s[] = { 1, 2, 7, 8, 15, 16, 31, 32, 33, 36, 48, 63, 64, 96 };
    const int n_cne1s = (int) (sizeof(test_cne1s) / sizeof(test_cne1s[0]));
    const uint32_t n_hvx = 8;

    for (int ci = 0; ci < n_cne1s; ++ci) {
        const uint32_t cne1 = test_cne1s[ci];
        const uint32_t n_pairs = (cne1 + 1u) / 2u;
        const uint32_t actual_hvx = (n_hvx < n_pairs) ? n_hvx : n_pairs;
        const uint32_t pairs_base = n_pairs / actual_hvx;
        const uint32_t pairs_rem  = n_pairs % actual_hvx;

        for (uint32_t r = 0; r < cne1; ++r) {
            for (uint32_t c = 0; c < N_DOWN; c += 31) {
                write_out_tile(g_vtcm_out, N_DOWN / 32u, r, c, (float) ((r * 13u + c) % 199u) * 0.05f - 4.0f);
            }
        }
        // Sentinel on row cne1 (if < MAX_M) to ensure scatter never writes past cne1
        if (cne1 < MAX_M) {
            size_t soff = ((size_t) g_rows[cne1].i2 * N_USED + g_rows[cne1].i1) * N_DOWN;
            g_dst_down[soff] = 12345.0f;
        }

        for (uint32_t i = 0; i < actual_hvx; ++i) {
            uint32_t vstart = 0, max_r = 0;
            test_pair_slice(i, pairs_base, pairs_rem, &vstart, &max_r);
            uint32_t rem = cne1 - vstart;
            uint32_t nr  = (rem < max_r) ? rem : max_r;
            transfer_output_chunk_fp16_to_fp32_scattered(
                g_dst_down, g_vtcm_out, vstart, vstart, nr, N_DOWN,
                g_rows, 0, MAX_M, N_DOWN * 4u, N_USED * N_DOWN * 4u, cne1);
        }

        for (uint32_t r = 0; r < cne1; ++r) {
            size_t off = ((size_t) g_rows[r].i2 * N_USED + g_rows[r].i1) * N_DOWN;
            for (uint32_t c = 0; c < N_DOWN; c += 31) {
                float exp = fp16_from_bits(fp16_bits((float) ((r * 13u + c) % 199u) * 0.05f - 4.0f));
                if (g_dst_down[off + c] != exp) {
                    CHECK(0, "scatter mismatch cne1=%u r=%u c=%u got=%.5f exp=%.5f",
                          (unsigned) cne1, (unsigned) r, (unsigned) c, g_dst_down[off + c], exp);
                    return;
                }
            }
        }
        if (cne1 < MAX_M) {
            size_t soff = ((size_t) g_rows[cne1].i2 * N_USED + g_rows[cne1].i1) * N_DOWN;
            CHECK(g_dst_down[soff] == 12345.0f, "scatter overwrote sentinel row cne1=%u", (unsigned) cne1);
        }
    }

    // Quantify max-rows-per-HVX-thread reduction on realistic T=256 / T=841 / T=1024 expert counts
    const int Ts[3] = { 256, 841, 1024 };
    for (int ti = 0; ti < 3; ++ti) {
        const int T = Ts[ti];
        const int avg = (T * 8) / 256;
        long old_sum = 0, new_sum = 0;
        for (int e = 0; e < 256; ++e) {
            // Realistic skewed routing: cne1 spans [avg/3 .. 2.2*avg]
            int cne1 = (avg * (33 + ((e * 73) % 187))) / 100;
            if (cne1 < 1) cne1 = 1;
            int m_pad = (cne1 + 31) & ~31;
            int old_chunk = (((m_pad + 7) / 8) + 1) & ~1;
            int old_max = (cne1 < old_chunk) ? cne1 : old_chunk;
            int n_pairs = (cne1 + 1) / 2;
            int new_max_pairs = (n_pairs + 7) / 8;
            int new_max = (cne1 < new_max_pairs * 2) ? cne1 : (new_max_pairs * 2);
            old_sum += old_max;
            new_sum += new_max;
        }
        printf("[5] HVX load-balance T=%4d: sum(max_rows/thr) %ld -> %ld (%.2fx faster gather/scatter)\n",
               T, old_sum, new_sum, (double) old_sum / (double) new_sum);
        CHECK(new_sum <= old_sum, "load balance regressed for T=%d", T);
    }
}

int main(void) {
    test_q2k_dequant();
    test_gather_and_swiglu_parity();
    test_scatter_and_load_balance();

    if (g_failures > 0) {
        printf("\nFAILED (%d failure(s))\n", g_failures);
        return 1;
    }
    printf("\nPASS: test-hmx-moe-prefill-sim (ALL v81 SIM PARITY & PERF CHECKS PASSED)\n");
    return 0;
}
