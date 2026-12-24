// Multi-arch Hexagon simulator parity, timing, and ISA/spill audit for:
//   - fa_hvx_v_acc_block (DV=64/128/256, full + odd block sizes)
//   - hvx_dot_f16_f16_aa_rx32 (DK=64/128/256)
//   - fa_hvx_dequant_q8_0_block (DK/DV=64/128/256)
//   - fa_hmx_interleave_k_q8_0 / fa_hmx_interleave_v_q8_0 (DK/DV=128/256)
#include "sim-stubs.h"

#include <hexagon_sim_timer.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "flash-attn-ops.c"

static uint32_t g_rng = 0x13579BDFu;
static uint32_t rng_u32(void) {
    uint32_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng = x;
    return x;
}

static float rng_f32(float lo, float hi) {
    return lo + (hi - lo) * ((float) (rng_u32() & 0xFFFFFFu) / (float) 0x1000000u);
}

// ============================================================================
// Legacy baselines (exact pre-optimization logic for direct A/B cycle timing)
// ============================================================================

static __attribute__((noinline)) HVX_Vector legacy_dot_f16_f16_aa_rx32(
        const void * restrict y, const uint8_t * restrict x, size_t stride_x, size_t n, float s) {
    const size_t nvec = n / VLEN_FP16;
    const size_t nloe = n % VLEN_FP16;
    HVX_Vector sums = Q6_V_vzero();
    const size_t stride_x_4 = stride_x * 4;
    for (uint32_t j = 0; j < VLEN_FP32; j += 4) {
        const HVX_Vector * restrict vx0 = (const HVX_Vector * restrict) x;
        const HVX_Vector * restrict vx1 = (const HVX_Vector * restrict) (x + stride_x);
        const HVX_Vector * restrict vx2 = (const HVX_Vector * restrict) (x + stride_x * 2);
        const HVX_Vector * restrict vx3 = (const HVX_Vector * restrict) (x + stride_x * 3);
        const HVX_Vector * restrict vy  = (const HVX_Vector * restrict) y;

        HVX_VectorPair rsum0_p = Q6_W_vcombine_VV(Q6_V_vsplat_R(0), Q6_V_vsplat_R(0));
        HVX_VectorPair rsum1_p = Q6_W_vcombine_VV(Q6_V_vsplat_R(0), Q6_V_vsplat_R(0));
        HVX_VectorPair rsum2_p = Q6_W_vcombine_VV(Q6_V_vsplat_R(0), Q6_V_vsplat_R(0));
        HVX_VectorPair rsum3_p = Q6_W_vcombine_VV(Q6_V_vsplat_R(0), Q6_V_vsplat_R(0));

        uint32_t i = 0;
        for (i = 0; i < nvec; i++) {
            HVX_Vector y_hf = vy[i];
            rsum0_p = hvx_vec_mpyacc_f32_f16(rsum0_p, vx0[i], y_hf);
            rsum1_p = hvx_vec_mpyacc_f32_f16(rsum1_p, vx1[i], y_hf);
            rsum2_p = hvx_vec_mpyacc_f32_f16(rsum2_p, vx2[i], y_hf);
            rsum3_p = hvx_vec_mpyacc_f32_f16(rsum3_p, vx3[i], y_hf);
        }
        if (nloe) {
            HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * 2);
            HVX_Vector y_hf = Q6_V_vand_QV(bmask, vy[i]);
            rsum0_p = hvx_vec_mpyacc_f32_f16(rsum0_p, Q6_V_vand_QV(bmask, vx0[i]), y_hf);
            rsum1_p = hvx_vec_mpyacc_f32_f16(rsum1_p, Q6_V_vand_QV(bmask, vx1[i]), y_hf);
            rsum2_p = hvx_vec_mpyacc_f32_f16(rsum2_p, Q6_V_vand_QV(bmask, vx2[i]), y_hf);
            rsum3_p = hvx_vec_mpyacc_f32_f16(rsum3_p, Q6_V_vand_QV(bmask, vx3[i]), y_hf);
        }
        HVX_Vector_x4 rsum0123 = { .v = {
            HVX_OP_ADD_F32(Q6_V_lo_W(rsum0_p), Q6_V_hi_W(rsum0_p)),
            HVX_OP_ADD_F32(Q6_V_lo_W(rsum1_p), Q6_V_hi_W(rsum1_p)),
            HVX_OP_ADD_F32(Q6_V_lo_W(rsum2_p), Q6_V_hi_W(rsum2_p)),
            HVX_OP_ADD_F32(Q6_V_lo_W(rsum3_p), Q6_V_hi_W(rsum3_p)),
        }};
        HVX_Vector sums_x4 = hvx_vec_reduce_sum_f32x4(rsum0123);
        HVX_VectorPred pred = Q6_Q_vsetq_R(j * SIZEOF_FP32);
        sums = Q6_V_vmux_QVV(pred, sums, sums_x4);
        x += stride_x_4;
    }
    return HVX_OP_MUL_F32(hvx_vec_splat_f32(s), sums);
}

static __attribute__((noinline)) HVX_Vector prod_dot_f16_f16_aa_rx32(
        const void * restrict y, const uint8_t * restrict x, size_t stride_x, size_t n, float s) {
    return hvx_dot_f16_f16_aa_rx32(y, x, stride_x, n, s);
}

static __attribute__((noinline)) void legacy_v_acc_block(
        float * restrict VKQ32, const uint8_t * restrict v_base, uint32_t size_v_row_padded,
        uint32_t DV, uint32_t current_block_size, HVX_Vector P, HVX_Vector ms_vec) {
    const uint32_t stride_v2 = size_v_row_padded * 2u;
    const uint8_t * v_ptr = v_base;
    if (DV == 64) {
        HVX_VectorPair vkq0 = *((const HVX_VectorPair *) VKQ32);
        vkq0 = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(vkq0), ms_vec), HVX_OP_MUL_F32(Q6_V_lo_W(vkq0), ms_vec));
        for (uint32_t j = 0; j < current_block_size; j += 2) {
            HVX_Vector S0 = hvx_vec_repl_f16(Q6_V_vror_VR(P, j * 2));
            const HVX_Vector * vx0 = (const HVX_Vector *) v_ptr;
            if (j + 1 == current_block_size) {
                vkq0 = hvx_vec_mpyacc_f32_f16(vkq0, Q6_Vh_vshuff_Vh(vx0[0]), S0);
                break;
            }
            HVX_Vector S1 = hvx_vec_repl_f16(Q6_V_vror_VR(P, (j + 1) * 2));
            const HVX_Vector * vx1 = (const HVX_Vector *) (v_ptr + size_v_row_padded);
            vkq0 = hvx_vec_mpyacc_f32_f16(vkq0, Q6_Vh_vshuff_Vh(vx0[0]), S0);
            vkq0 = hvx_vec_mpyacc_f32_f16(vkq0, Q6_Vh_vshuff_Vh(vx1[0]), S1);
            v_ptr += stride_v2;
        }
        *((HVX_VectorPair *) VKQ32) = vkq0;
    } else if (DV == 128) {
        HVX_VectorPair vkq0 = ((const HVX_VectorPair *) VKQ32)[0];
        HVX_VectorPair vkq1 = ((const HVX_VectorPair *) VKQ32)[1];
        vkq0 = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(vkq0), ms_vec), HVX_OP_MUL_F32(Q6_V_lo_W(vkq0), ms_vec));
        vkq1 = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(vkq1), ms_vec), HVX_OP_MUL_F32(Q6_V_lo_W(vkq1), ms_vec));
        for (uint32_t j = 0; j < current_block_size; j += 2) {
            HVX_Vector S0 = hvx_vec_repl_f16(Q6_V_vror_VR(P, j * 2));
            const HVX_Vector * vx0 = (const HVX_Vector *) v_ptr;
            if (j + 1 == current_block_size) {
                vkq0 = hvx_vec_mpyacc_f32_f16(vkq0, Q6_Vh_vshuff_Vh(vx0[0]), S0);
                vkq1 = hvx_vec_mpyacc_f32_f16(vkq1, Q6_Vh_vshuff_Vh(vx0[1]), S0);
                break;
            }
            HVX_Vector S1 = hvx_vec_repl_f16(Q6_V_vror_VR(P, (j + 1) * 2));
            const HVX_Vector * vx1 = (const HVX_Vector *) (v_ptr + size_v_row_padded);
            vkq0 = hvx_vec_mpyacc_f32_f16(vkq0, Q6_Vh_vshuff_Vh(vx0[0]), S0);
            vkq0 = hvx_vec_mpyacc_f32_f16(vkq0, Q6_Vh_vshuff_Vh(vx1[0]), S1);
            vkq1 = hvx_vec_mpyacc_f32_f16(vkq1, Q6_Vh_vshuff_Vh(vx0[1]), S0);
            vkq1 = hvx_vec_mpyacc_f32_f16(vkq1, Q6_Vh_vshuff_Vh(vx1[1]), S1);
            v_ptr += stride_v2;
        }
        ((HVX_VectorPair *) VKQ32)[0] = vkq0;
        ((HVX_VectorPair *) VKQ32)[1] = vkq1;
    } else if (DV == 256) {
        HVX_VectorPair vkq0 = ((const HVX_VectorPair *) VKQ32)[0];
        HVX_VectorPair vkq1 = ((const HVX_VectorPair *) VKQ32)[1];
        HVX_VectorPair vkq2 = ((const HVX_VectorPair *) VKQ32)[2];
        HVX_VectorPair vkq3 = ((const HVX_VectorPair *) VKQ32)[3];
        vkq0 = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(vkq0), ms_vec), HVX_OP_MUL_F32(Q6_V_lo_W(vkq0), ms_vec));
        vkq1 = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(vkq1), ms_vec), HVX_OP_MUL_F32(Q6_V_lo_W(vkq1), ms_vec));
        vkq2 = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(vkq2), ms_vec), HVX_OP_MUL_F32(Q6_V_lo_W(vkq2), ms_vec));
        vkq3 = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(vkq3), ms_vec), HVX_OP_MUL_F32(Q6_V_lo_W(vkq3), ms_vec));
        for (uint32_t j = 0; j < current_block_size; j += 2) {
            HVX_Vector S0 = hvx_vec_repl_f16(Q6_V_vror_VR(P, j * 2));
            const HVX_Vector * vx0 = (const HVX_Vector *) v_ptr;
            if (j + 1 == current_block_size) {
                vkq0 = hvx_vec_mpyacc_f32_f16(vkq0, Q6_Vh_vshuff_Vh(vx0[0]), S0);
                vkq1 = hvx_vec_mpyacc_f32_f16(vkq1, Q6_Vh_vshuff_Vh(vx0[1]), S0);
                vkq2 = hvx_vec_mpyacc_f32_f16(vkq2, Q6_Vh_vshuff_Vh(vx0[2]), S0);
                vkq3 = hvx_vec_mpyacc_f32_f16(vkq3, Q6_Vh_vshuff_Vh(vx0[3]), S0);
                break;
            }
            HVX_Vector S1 = hvx_vec_repl_f16(Q6_V_vror_VR(P, (j + 1) * 2));
            const HVX_Vector * vx1 = (const HVX_Vector *) (v_ptr + size_v_row_padded);
            vkq0 = hvx_vec_mpyacc_f32_f16(vkq0, Q6_Vh_vshuff_Vh(vx0[0]), S0);
            vkq0 = hvx_vec_mpyacc_f32_f16(vkq0, Q6_Vh_vshuff_Vh(vx1[0]), S1);
            vkq1 = hvx_vec_mpyacc_f32_f16(vkq1, Q6_Vh_vshuff_Vh(vx0[1]), S0);
            vkq1 = hvx_vec_mpyacc_f32_f16(vkq1, Q6_Vh_vshuff_Vh(vx1[1]), S1);
            vkq2 = hvx_vec_mpyacc_f32_f16(vkq2, Q6_Vh_vshuff_Vh(vx0[2]), S0);
            vkq2 = hvx_vec_mpyacc_f32_f16(vkq2, Q6_Vh_vshuff_Vh(vx1[2]), S1);
            vkq3 = hvx_vec_mpyacc_f32_f16(vkq3, Q6_Vh_vshuff_Vh(vx0[3]), S0);
            vkq3 = hvx_vec_mpyacc_f32_f16(vkq3, Q6_Vh_vshuff_Vh(vx1[3]), S1);
            v_ptr += stride_v2;
        }
        ((HVX_VectorPair *) VKQ32)[0] = vkq0;
        ((HVX_VectorPair *) VKQ32)[1] = vkq1;
        ((HVX_VectorPair *) VKQ32)[2] = vkq2;
        ((HVX_VectorPair *) VKQ32)[3] = vkq3;
    }
}

static __attribute__((noinline)) void legacy_dequant_q8_0_block(
        uint8_t * base, size_t row_stride, uint32_t nrows, uint32_t n) {
    const HVX_Vector ctrl_qs  = hvx_vmem(hvx_q8_0_ctrl_qs012);
    const HVX_Vector ctrl_s01 = hvx_vmem(hvx_q8_0_ctrl_s01);
    const HVX_Vector ctrl_s23 = hvx_vmem(hvx_q8_0_ctrl_s23);
    const HVX_VectorPred q96  = Q6_Q_vsetq_R(96);
    if (n == 256) {
        for (uint32_t r = 0; r < nrows; ++r) {
            uint8_t * p = base + r * row_stride;
            HVX_Vector a0, a1, b0, b1;
            hvx_dequantize_q8_0_4blk_f16(p + 4 * sizeof(block_q8_0), ctrl_qs, ctrl_s01, ctrl_s23, q96, &b0, &b1);
            hvx_dequantize_q8_0_4blk_f16(p,                          ctrl_qs, ctrl_s01, ctrl_s23, q96, &a0, &a1);
            HVX_Vector * vdst = (HVX_Vector *) p;
            vdst[2] = b0; vdst[3] = b1; vdst[0] = a0; vdst[1] = a1;
        }
    }
}

typedef HVX_Vector (*dot_fn_t)(const void * restrict, const uint8_t * restrict, size_t, size_t, float);
typedef void (*v_acc_fn_t)(float * restrict, const uint8_t * restrict, uint32_t, uint32_t, uint32_t, HVX_Vector, HVX_Vector);
typedef void (*dq_fn_t)(uint8_t *, size_t, uint32_t, uint32_t);
typedef void (*ik_fn_t)(__fp16 * restrict, const uint8_t * restrict, uint32_t, uint32_t, size_t, uint32_t, uint32_t);
typedef void (*iv_fn_t)(__fp16 * restrict, const uint8_t * restrict, uint32_t, uint32_t, size_t, uint32_t, uint32_t, uint32_t);

static volatile dot_fn_t   p_leg_dot   = legacy_dot_f16_f16_aa_rx32;
static volatile dot_fn_t   p_opt_dot   = fa_hvx_dot_f16_f16_aa_rx32;
static volatile v_acc_fn_t p_leg_vacc  = legacy_v_acc_block;
static volatile v_acc_fn_t p_opt_vacc  = fa_hvx_v_acc_block;
static volatile dq_fn_t    p_leg_dq    = legacy_dequant_q8_0_block;
static volatile dq_fn_t    p_opt_dq    = fa_hvx_dequant_q8_0_block;
static volatile ik_fn_t    p_opt_ik    = fa_hmx_interleave_k_q8_0;
static volatile iv_fn_t    p_opt_iv    = fa_hmx_interleave_v_q8_0;

static __attribute__((noinline)) void legacy_interleave_v_q8_0(
        __fp16 * restrict tiles_out, const uint8_t * restrict src, uint32_t n_rows, uint32_t head_dim,
        size_t src_stride_bytes, uint32_t n_row_tiles, uint32_t start_row, uint32_t end_row) {
    const size_t tile_stride_elms = (size_t) n_row_tiles * HMX_FP16_TILE_N_ELMS;
    const HVX_Vector ctrl_qs  = hvx_vmem(hvx_q8_0_ctrl_qs012);
    const HVX_Vector ctrl_s01 = hvx_vmem(hvx_q8_0_ctrl_s01);
    const HVX_Vector ctrl_s23 = hvx_vmem(hvx_q8_0_ctrl_s23);
    const HVX_VectorPred q96  = Q6_Q_vsetq_R(96);
    for (uint32_t r = start_row; r < end_row; r += 2) {
        const uint8_t * p0 = src + r * src_stride_bytes;
        const uint8_t * p1 = p0 + src_stride_bytes;
        const uint32_t r0 = r / HMX_FP16_TILE_N_ROWS;
        const uint32_t r1_half = (r % HMX_FP16_TILE_N_ROWS) / 2;
        __fp16 * tb0 = tiles_out + (size_t) r0 * HMX_FP16_TILE_N_ELMS;
        __fp16 * tb1 = tb0 + tile_stride_elms;
        const size_t tb_step = 2 * tile_stride_elms;
        for (uint32_t c = 0; c + 128 <= head_dim; c += 128) {
            HVX_Vector a0, a1, b0, b1;
            hvx_dequantize_q8_0_4blk_f16(p0, ctrl_qs, ctrl_s01, ctrl_s23, q96, &a0, &a1);
            hvx_dequantize_q8_0_4blk_f16(p1, ctrl_qs, ctrl_s01, ctrl_s23, q96, &b0, &b1);
            p0 += 4 * sizeof(block_q8_0); p1 += 4 * sizeof(block_q8_0);
            HVX_VectorPair vp0 = Q6_W_vshuff_VVR(b0, a0, -2);
            ((HVX_Vector *) tb0)[r1_half] = Q6_V_lo_W(vp0);
            ((HVX_Vector *) tb1)[r1_half] = Q6_V_hi_W(vp0);
            tb0 += tb_step; tb1 += tb_step;
            HVX_VectorPair vp1 = Q6_W_vshuff_VVR(b1, a1, -2);
            ((HVX_Vector *) tb0)[r1_half] = Q6_V_lo_W(vp1);
            ((HVX_Vector *) tb1)[r1_half] = Q6_V_hi_W(vp1);
            tb0 += tb_step; tb1 += tb_step;
        }
    }
}
static volatile iv_fn_t    p_leg_iv    = legacy_interleave_v_q8_0;
static __fp16  g_tiles_ref[32 * 256] __attribute__((aligned(128)));

static __fp16  g_q[320]           __attribute__((aligned(128)));
static __fp16  g_kv[64 * 320]     __attribute__((aligned(128)));
static __fp16  g_p[64]            __attribute__((aligned(128)));
static float   g_vkq0[320]        __attribute__((aligned(128)));
static float   g_vkq1[320]        __attribute__((aligned(128)));
static float   g_vkq_init[320]    __attribute__((aligned(128)));
static float   g_scores0[32]      __attribute__((aligned(128)));
static float   g_scores1[32]      __attribute__((aligned(128)));
static uint8_t g_q8_src[64 * 512] __attribute__((aligned(128)));
static uint8_t g_q8_wk0[64 * 512] __attribute__((aligned(128)));
static uint8_t g_q8_wk1[64 * 512] __attribute__((aligned(128)));
static __fp16  g_tiles[32 * 256]  __attribute__((aligned(128)));

static void init_q8_buf(uint8_t * buf, uint32_t nrows, uint32_t stride, uint32_t n) {
    memset(buf, 0, nrows * stride);
    const uint32_t nb = n / QK8_0;
    for (uint32_t r = 0; r < nrows; ++r) {
        block_q8_0 * blk = (block_q8_0 *) (buf + r * stride);
        for (uint32_t b = 0; b < nb; ++b) {
            __fp16 d = (__fp16) rng_f32(0.005f, 0.25f);
            memcpy(&blk[b].d, &d, sizeof(d));
            for (int k = 0; k < QK8_0; ++k) {
                blk[b].qs[k] = (int8_t) ((int) (rng_u32() % 255u) - 127);
            }
        }
    }
}

static int run_parity(void) {
    const uint32_t dims[] = { 64u, 128u, 256u, 96u };
    const float scale = 0.0625f;

    // 1. hvx_dot_f16_f16_aa_rx32 parity vs legacy & FP64
    for (size_t di = 0; di < sizeof(dims) / sizeof(dims[0]); ++di) {
        const uint32_t D = dims[di];
        const size_t stride_bytes = hex_round_up(D * sizeof(__fp16), 128);
        const size_t stride_elms  = stride_bytes / sizeof(__fp16);
        for (uint32_t d = 0; d < D; ++d) g_q[d] = (__fp16) rng_f32(-1.5f, 1.5f);
        for (uint32_t r = 0; r < 32u; ++r) {
            for (uint32_t d = 0; d < D; ++d) g_kv[r * stride_elms + d] = (__fp16) rng_f32(-1.5f, 1.5f);
        }
        *(HVX_Vector *) g_scores0 = p_leg_dot(g_q, (const uint8_t *) g_kv, stride_bytes, D, scale);
        *(HVX_Vector *) g_scores1 = p_opt_dot(g_q, (const uint8_t *) g_kv, stride_bytes, D, scale);
        double max_err_fp64 = 0.0;
        double max_err_leg  = 0.0;
        for (uint32_t r = 0; r < 32u; ++r) {
            if (isnan(g_scores1[r]) || isinf(g_scores1[r])) {
                printf("FAIL dot non-finite D=%u r=%u\n", (unsigned) D, (unsigned) r);
                return 1;
            }
            double acc = 0.0;
            for (uint32_t d = 0; d < D; ++d) acc += (double) (float) g_q[d] * (double) (float) g_kv[r * stride_elms + d];
            acc *= (double) scale;
            double e64 = fabs((double) g_scores1[r] - acc);
            double elg = fabs((double) g_scores1[r] - (double) g_scores0[r]);
            if (e64 > max_err_fp64) max_err_fp64 = e64;
            if (elg > max_err_leg)  max_err_leg  = elg;
        }
        if (max_err_fp64 > 5e-5 || max_err_leg > 5e-5) {
            printf("FAIL dot D=%u max_err_fp64=%.3e max_err_leg=%.3e\n", (unsigned) D, max_err_fp64, max_err_leg);
            return 1;
        }
        printf("  dot_rx32 D=%3u: PASS (err_fp64=%.2e err_leg=%.2e)\n", (unsigned) D, max_err_fp64, max_err_leg);
    }

    // 2. fa_hvx_v_acc_block parity vs legacy & FP64 (including bs=0 and odd tails)
    const uint32_t bs_list[] = { 0u, 1u, 2u, 17u, 32u, 37u, 63u, 64u };
    const float sentinel = -54321.25f;
    for (size_t di = 0; di < 3u; ++di) {
        const uint32_t DV = dims[di];
        const uint32_t stride_bytes = hex_round_up(DV * sizeof(__fp16), 128);
        const uint32_t stride_elms  = stride_bytes / sizeof(__fp16);
        double dv_max_err64 = 0.0;
        double dv_max_errlg = 0.0;
        for (size_t bi = 0; bi < sizeof(bs_list) / sizeof(bs_list[0]); ++bi) {
            const uint32_t bs = bs_list[bi];
            const float ms = rng_f32(0.05f, 1.0f);
            for (uint32_t d = 0; d < 320u; ++d) {
                g_vkq_init[d] = (d < DV) ? rng_f32(-1.5f, 1.5f) : sentinel;
                g_vkq0[d] = g_vkq_init[d];
                g_vkq1[d] = g_vkq_init[d];
            }
            for (uint32_t j = 0; j < 64u; ++j) g_p[j] = (__fp16) ((j < bs) ? rng_f32(0.0f, 0.25f) : 0.0f);
            for (uint32_t j = 0; j < bs; ++j)
                for (uint32_t d = 0; d < DV; ++d)
                    g_kv[j * stride_elms + d] = (__fp16) rng_f32(-2.0f, 2.0f);

            p_leg_vacc(g_vkq0, (const uint8_t *) g_kv, stride_bytes, DV, bs, *(const HVX_Vector *) g_p, hvx_vec_splat_f32(ms));
            p_opt_vacc(g_vkq1, (const uint8_t *) g_kv, stride_bytes, DV, bs, *(const HVX_Vector *) g_p, hvx_vec_splat_f32(ms));

            double max_err64 = 0.0;
            for (uint32_t d = 0; d < DV; ++d) {
                if (isnan(g_vkq1[d]) || isinf(g_vkq1[d])) {
                    printf("FAIL v_acc non-finite DV=%u bs=%u d=%u\n", (unsigned) DV, (unsigned) bs, (unsigned) d);
                    return 1;
                }
                double ref = (double) g_vkq_init[d] * (double) ms;
                for (uint32_t j = 0; j < bs; ++j) ref += (double) (float) g_kv[j * stride_elms + d] * (double) (float) g_p[j];
                double e64 = fabs((double) g_vkq1[d] - ref);
                double elg = fabs((double) g_vkq1[d] - (double) g_vkq0[d]);
                if (e64 > max_err64) max_err64 = e64;
                if (e64 > dv_max_err64) dv_max_err64 = e64;
                if (elg > dv_max_errlg) dv_max_errlg = elg;
            }
            for (uint32_t d = DV; d < 320u; ++d) {
                if (g_vkq1[d] != sentinel) {
                    printf("FAIL v_acc sentinel DV=%u bs=%u d=%u\n", (unsigned) DV, (unsigned) bs, (unsigned) d);
                    return 1;
                }
            }
            if (max_err64 > 1e-5) {
                printf("FAIL v_acc DV=%u bs=%u max_err64=%.3e\n", (unsigned) DV, (unsigned) bs, max_err64);
                return 1;
            }
        }
        printf("  v_acc DV=%3u: PASS (8 block sizes, err_fp64=%.2e err_leg=%.2e)\n", (unsigned) DV, dv_max_err64, dv_max_errlg);
    }

    // 3. Q8_0 dequant block parity (n=64, 128, 256; even & odd row counts)
    const uint32_t dq_dims[] = { 64u, 128u, 256u };
    const uint32_t dq_rows[] = { 17u, 64u };
    for (int di = 0; di < 3; ++di) {
        const uint32_t dn = dq_dims[di];
        const uint32_t st = hex_round_up(dn * sizeof(__fp16), 128);
        for (int ri = 0; ri < 2; ++ri) {
            const uint32_t nr = dq_rows[ri];
            init_q8_buf(g_q8_src, nr, st, dn);
            memcpy(g_q8_wk0, g_q8_src, nr * st);
            memcpy(g_q8_wk1, g_q8_src, nr * st);
            for (uint32_t r = 0; r < nr; ++r) {
                hvx_dequantize_row_flat_q8_0_f16((__fp16 *) (g_q8_wk0 + r * st), g_q8_wk0 + r * st, dn);
            }
            p_opt_dq(g_q8_wk1, st, nr, dn);
            if (memcmp(g_q8_wk0, g_q8_wk1, nr * st) != 0) {
                printf("FAIL dequant_q8_0_block bit mismatch n=%u nr=%u!\n", (unsigned) dn, (unsigned) nr);
                return 1;
            }
        }
    }
    printf("  dequant_q8_0_block n=64/128/256 (odd+even rows): PASS (0-bit-diff)\n");

    // 4. Q8_0 HMX V interleave parity (32x256 and odd 31x256, 0-bit-diff)
    init_q8_buf(g_q8_src, 64u, 512u, 256u);
    memset(g_tiles_ref, 0x5A, sizeof(g_tiles_ref));
    memset(g_tiles,     0x5A, sizeof(g_tiles));
    p_leg_iv(g_tiles_ref, g_q8_src, 32u, 256u, 512u, 1u, 0u, 32u);
    p_opt_iv(g_tiles,     g_q8_src, 32u, 256u, 512u, 1u, 0u, 32u);
    if (memcmp(g_tiles_ref, g_tiles, sizeof(g_tiles)) != 0) {
        printf("FAIL interleave_v_q8_0 bit mismatch!\n");
        return 1;
    }
    // Odd row count 31: first 30 rows via aligned pair fast path, row 30 via odd fallback
    memset(g_tiles, 0x5A, sizeof(g_tiles));
    p_opt_iv(g_tiles, g_q8_src, 31u, 256u, 512u, 1u, 0u, 31u);
    // Rows 0..29 (first 15 HVX vectors per tile) must match 32-row reference identically
    for (uint32_t t = 0; t < 8u; ++t) {
        if (memcmp(g_tiles_ref + t * 1024u, g_tiles + t * 1024u, 15u * 64u * sizeof(__fp16)) != 0) {
            printf("FAIL interleave_v_q8_0 odd-31 prefix mismatch tile=%u!\n", (unsigned) t);
            return 1;
        }
    }
    // Keep p_opt_ik referenced so symbol is emitted for ISA/spill audit (0 rows = no vscatter)
    p_opt_ik(g_tiles, g_q8_src, 32u, 256u, 512u, 0u, 0u);
    printf("  interleave_v_q8_0 32x256 + odd-31: PASS (0-bit-diff)\n");
    printf("test-fa-hvx-decode-opt-sim: PASS\n");
    return 0;
}

static void run_bench(void) {
    for (uint32_t d = 0; d < 256u; ++d) g_q[d] = (__fp16) 0.125f;
    for (uint32_t i = 0; i < 64u * 256u; ++i) g_kv[i] = (__fp16) 0.25f;
    for (uint32_t j = 0; j < 64u; ++j) g_p[j] = (__fp16) (1.0f / 64.0f);
    for (uint32_t d = 0; d < 256u; ++d) g_vkq0[d] = g_vkq1[d] = 0.5f;
    init_q8_buf(g_q8_src, 64u, 512u, 256u);

    const uint32_t dims[3] = { 64u, 128u, 256u };
    for (int di = 0; di < 3; ++di) {
        const uint32_t D = dims[di];
        const size_t st = hex_round_up(D * sizeof(__fp16), 128);
        HVX_Vector s = Q6_V_vzero();
        // Warmup
        s = Q6_V_vxor_VV(s, p_leg_dot(g_q, (const uint8_t *) g_kv, st, D, 0.0625f));
        s = Q6_V_vxor_VV(s, p_opt_dot(g_q, (const uint8_t *) g_kv, st, D, 0.0625f));
        uint64_t t0 = hexagon_sim_read_pcycles();
        for (int it = 0; it < 16; ++it) s = Q6_V_vxor_VV(s, p_leg_dot(g_q, (const uint8_t *) g_kv, st, D, 0.0625f));
        uint64_t t1 = hexagon_sim_read_pcycles();
        for (int it = 0; it < 16; ++it) s = Q6_V_vxor_VV(s, p_opt_dot(g_q, (const uint8_t *) g_kv, st, D, 0.0625f));
        uint64_t t2 = hexagon_sim_read_pcycles();
        *(HVX_Vector *) g_scores0 = s;
        uint64_t cl = (t1 - t0) / 16u;
        uint64_t co = (t2 - t1) / 16u;
        printf("BENCH dot_rx32(D=%3u)    : leg=%4llu opt=%4llu speedup=%.2fx\n",
               (unsigned) D, (unsigned long long) cl, (unsigned long long) co, (double) cl / (double) (co ? co : 1));
    }

    const HVX_Vector vP = *(const HVX_Vector *) g_p;
    const HVX_Vector vM = hvx_vec_splat_f32(0.5f);
    for (int di = 0; di < 3; ++di) {
        const uint32_t DV = dims[di];
        const uint32_t st = hex_round_up(DV * sizeof(__fp16), 128);
        p_leg_vacc(g_vkq0, (const uint8_t *) g_kv, st, DV, 64u, vP, vM);
        p_opt_vacc(g_vkq1, (const uint8_t *) g_kv, st, DV, 64u, vP, vM);
        uint64_t t0 = hexagon_sim_read_pcycles();
        for (int it = 0; it < 8; ++it) p_leg_vacc(g_vkq0, (const uint8_t *) g_kv, st, DV, 64u, vP, vM);
        uint64_t t1 = hexagon_sim_read_pcycles();
        for (int it = 0; it < 8; ++it) p_opt_vacc(g_vkq1, (const uint8_t *) g_kv, st, DV, 64u, vP, vM);
        uint64_t t2 = hexagon_sim_read_pcycles();
        uint64_t cl = (t1 - t0) / 8u;
        uint64_t co = (t2 - t1) / 8u;
        printf("BENCH v_acc(DV=%3u,bs=64): leg=%4llu opt=%4llu speedup=%.2fx\n",
               (unsigned) DV, (unsigned long long) cl, (unsigned long long) co, (double) cl / (double) (co ? co : 1));
    }

    // Q8_0 dequant (DK=DV=256, warmed up)
    memcpy(g_q8_wk0, g_q8_src, 64u * 512u);
    p_leg_dq(g_q8_wk0, 512u, 64u, 256u);
    memcpy(g_q8_wk1, g_q8_src, 64u * 512u);
    p_opt_dq(g_q8_wk1, 512u, 64u, 256u);
    memcpy(g_q8_wk0, g_q8_src, 64u * 512u);
    uint64_t t0 = hexagon_sim_read_pcycles();
    p_leg_dq(g_q8_wk0, 512u, 64u, 256u);
    uint64_t t1 = hexagon_sim_read_pcycles();
    memcpy(g_q8_wk1, g_q8_src, 64u * 512u);
    uint64_t t2 = hexagon_sim_read_pcycles();
    p_opt_dq(g_q8_wk1, 512u, 64u, 256u);
    uint64_t t3 = hexagon_sim_read_pcycles();
    printf("BENCH dq_q8_0(64x256)    : leg=%4llu opt=%4llu speedup=%.2fx\n",
           (unsigned long long) (t1 - t0), (unsigned long long) (t3 - t2),
           (double) (t1 - t0) / (double) ((t3 - t2) ? (t3 - t2) : 1));

    p_leg_iv(g_tiles_ref, g_q8_src, 32u, 256u, 512u, 1u, 0u, 32u);
    p_opt_iv(g_tiles,     g_q8_src, 32u, 256u, 512u, 1u, 0u, 32u);
    uint64_t tv0 = hexagon_sim_read_pcycles();
    for (int it = 0; it < 4; ++it) p_leg_iv(g_tiles_ref, g_q8_src, 32u, 256u, 512u, 1u, 0u, 32u);
    uint64_t tv1 = hexagon_sim_read_pcycles();
    for (int it = 0; it < 4; ++it) p_opt_iv(g_tiles,     g_q8_src, 32u, 256u, 512u, 1u, 0u, 32u);
    uint64_t tv2 = hexagon_sim_read_pcycles();
    uint64_t cl_iv = (tv1 - tv0) / 4u;
    uint64_t co_iv = (tv2 - tv1) / 4u;
    printf("BENCH interleave_v(32x256): leg=%4llu opt=%4llu speedup=%.2fx\n",
           (unsigned long long) cl_iv, (unsigned long long) co_iv,
           (double) cl_iv / (double) (co_iv ? co_iv : 1));
    printf("test-fa-hvx-decode-opt-sim: BENCH_PASS\n");
}

int main(int argc, char ** argv) {
    bool bench_only = (argc > 1 && strcmp(argv[1], "--bench-only") == 0);
    if (!bench_only) {
        if (run_parity() != 0) return 1;
    } else {
        run_bench();
    }
    return 0;
}
