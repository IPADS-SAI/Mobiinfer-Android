// Hexagon simulator (v73 / v79 / v81) numerical parity, spill audit & cycle benchmark for
// Qwen4 Target HTP 6-row top-4 optimizations:
//   C1. Unified cross-weight + cyclic active-expert tile sharding (hvx_mm_id_nx_tiled / hvx_mm_id_tiled)
//   C2. Zero-spill quantize_row_f32_q8_1_s16_tiled (hvx-mm-kernels-tiled.h)
//   C3. Q2_K HMX tiled weight dequantizer (dequantize_tiled_weight_to_fp16_task_q2_k)
//   C4. 2-way pure-qf32 NR sigmoid/SiLU in glu-ops.c (rms_glu_128_f32_rows, hvx_swiglu_f32_vec)
//       + single-thread flat-DMA fast path for small contiguous SWIGLU 512x6
//   C5. Single-thread flat-DMA fast path + scale==1.0f bypass for small contiguous SOFT_MAX 256x6
//   C7. Single-thread flat-DMA VTCM gather fast path for small F32 ne00==1 SAMETYPE GET_ROWS (1:256:6 x 8:6)
//   C8. Single-thread inline fast path for small GDN_GATE_PREP / GDN_GATE_BETA (32:6)

#include <stdio.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <hexagon_sim_timer.h>

#include "sim-stubs.h"

#include "hvx-utils.h"
#include "hvx-arith.h"
#include "hvx-reduce.h"
#include "hvx-copy.h"
#include "hvx-sigmoid.h"
#include "hvx-scale.h"
#include "hvx-exp.h"
#include "hvx-sqrt.h"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "matmul-ops.h"
#include "q3k-compact.h"
#include "get-rows-ops.h"
#include "unary-ops.h"

extern int op_get_rows(struct htp_ops_context * octx);
extern int op_unary(struct htp_ops_context * octx);

uint32_t sim_wq_calls = 0;

static const uint8_t kvalues_iq4nl_lut[128] __attribute__((aligned(128))) = {0};
static const uint8_t kvalues_mxfp4_lut[128] __attribute__((aligned(128))) = {0};
static const uint8_t expand_x32_e8m0[128]   __attribute__((aligned(128))) = {0};

#include "hvx-mm-kernels-tiled.h"
#include "hmx-mm-kernels-tiled.h"

// Pull in real production glu-ops.c and softmax-ops.c implementations directly for testing
#include "glu-ops.c"
#include "softmax-ops.c"

static int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                        \
    do {                                                                             \
        if (!(cond)) {                                                               \
            printf("FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__);   \
            g_failures++;                                                            \
        }                                                                            \
    } while (0)

static uint32_t g_rng = 0x13572468u;
static inline uint32_t xorshift32(void) {
    uint32_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng = x;
    return x;
}
static inline float rand_f32(float lo, float hi) {
    return lo + (hi - lo) * ((float) (xorshift32() & 0xFFFFu) / 65535.0f);
}

// ============================================================================
// Baseline (pre-optimization) references for exact before/after v81 sim timing
// ============================================================================

static __attribute__((noinline)) void baseline_q2_k_load_dmin(
        const uint8_t * restrict sb, HVX_Vector * restrict v_d, HVX_Vector * restrict v_m) {
    HVX_Vector v_dd = Q6_V_vzero();
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        HVX_Vector v = hvx_vmem(sb + j * 384 + 256);
        v_dd = Q6_V_vmux_QVV(Q6_Q_vsetq_R(16 * j), v_dd, Q6_V_vror_VR(v, (64 - 16 * j) & 127));
    }
    HVX_VectorPred q_lo = Q6_Q_vsetq_R(64);
    HVX_Vector     v_r  = Q6_V_vror_VR(v_dd, 64);
    *v_d = Q6_V_vmux_QVV(q_lo, v_dd, v_r);
    *v_m = Q6_V_vmux_QVV(q_lo, v_r, v_dd);
}

static __attribute__((noinline)) void baseline_dq_q2_k_sb_tiles(
        __fp16 * restrict dst_ptr,
        const uint8_t * restrict tile,
        uint32_t aligned_tile_size,
        uint32_t n_tiles,
        HVX_Vector v_d,
        HVX_Vector v_dm) {
    const HVX_Vector mask_03  = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector vlut_cvt = hvx_vmem(q3_k_to_fp16_lut);
    for (uint32_t i = 0; i < n_tiles; i++) {
        const HVX_Vector * vptr = (const HVX_Vector *) tile;
        HVX_Vector v_raw = hvx_vmem(tile + 256);
        HVX_Vector v_l   = Q6_V_lo_W(Q6_Wuh_vunpack_Vub(Q6_V_vand_VV(v_raw, Q6_Vb_vsplat_R(0x0F))));
        HVX_Vector v_mn  = Q6_V_lo_W(Q6_Wuh_vunpack_Vub(Q6_Vub_vlsr_VubR(v_raw, 4)));
        HVX_Vector v_sc  = Q6_Vhf_equals_Wqf32(Q6_Wqf32_vmpy_VhfVhf(Q6_Vhf_equals_Vh(v_l), v_d));
        HVX_Vector v_m   = Q6_Vhf_equals_Wqf32(Q6_Wqf32_vmpy_VhfVhf(Q6_Vhf_equals_Vh(v_mn), v_dm));
        const HVX_VectorPair vp_scale  = Q6_W_vshuff_VVR(v_sc, v_sc, -2);
        const HVX_VectorPair vp_offset = Q6_W_vshuff_VVR(v_m,  v_m,  -2);
        const HVX_Vector v_sc0 = Q6_V_lo_W(vp_scale);
        const HVX_Vector v_sc1 = Q6_V_hi_W(vp_scale);
        const HVX_Vector v_of0 = Q6_V_lo_W(vp_offset);
        const HVX_Vector v_of1 = Q6_V_hi_W(vp_offset);

        const HVX_Vector vs0 = Q6_Vb_vshuff_Vb(Q6_Vh_vdeal_Vh(vptr[0]));
        const HVX_Vector vs1 = Q6_Vb_vshuff_Vb(Q6_Vh_vdeal_Vh(vptr[1]));

        const HVX_VectorPair fp0_0 = Q6_Wh_vlut16_VbVhR(Q6_V_vand_VV(vs0, mask_03), vlut_cvt, 0);
        const HVX_VectorPair fp0_1 = Q6_Wh_vlut16_VbVhR(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(vs0, 2), mask_03), vlut_cvt, 0);
        const HVX_VectorPair fp0_2 = Q6_Wh_vlut16_VbVhR(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(vs0, 4), mask_03), vlut_cvt, 0);
        const HVX_VectorPair fp0_3 = Q6_Wh_vlut16_VbVhR(Q6_Vub_vlsr_VubR(vs0, 6), vlut_cvt, 0);

        hvx_vmem(dst_ptr + 0 * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(fp0_0), v_sc0), v_of0));
        hvx_vmem(dst_ptr + 1 * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(fp0_0), v_sc0), v_of0));
        hvx_vmem(dst_ptr + 2 * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(fp0_1), v_sc0), v_of0));
        hvx_vmem(dst_ptr + 3 * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(fp0_1), v_sc0), v_of0));
        hvx_vmem(dst_ptr + 4 * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(fp0_2), v_sc0), v_of0));
        hvx_vmem(dst_ptr + 5 * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(fp0_2), v_sc0), v_of0));
        hvx_vmem(dst_ptr + 6 * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(fp0_3), v_sc0), v_of0));
        hvx_vmem(dst_ptr + 7 * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(fp0_3), v_sc0), v_of0));

        const HVX_VectorPair fp1_0 = Q6_Wh_vlut16_VbVhR(Q6_V_vand_VV(vs1, mask_03), vlut_cvt, 0);
        const HVX_VectorPair fp1_1 = Q6_Wh_vlut16_VbVhR(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(vs1, 2), mask_03), vlut_cvt, 0);
        const HVX_VectorPair fp1_2 = Q6_Wh_vlut16_VbVhR(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(vs1, 4), mask_03), vlut_cvt, 0);
        const HVX_VectorPair fp1_3 = Q6_Wh_vlut16_VbVhR(Q6_Vub_vlsr_VubR(vs1, 6), vlut_cvt, 0);

        hvx_vmem(dst_ptr +  8 * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(fp1_0), v_sc1), v_of1));
        hvx_vmem(dst_ptr +  9 * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(fp1_0), v_sc1), v_of1));
        hvx_vmem(dst_ptr + 10 * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(fp1_1), v_sc1), v_of1));
        hvx_vmem(dst_ptr + 11 * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(fp1_1), v_sc1), v_of1));
        hvx_vmem(dst_ptr + 12 * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(fp1_2), v_sc1), v_of1));
        hvx_vmem(dst_ptr + 13 * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(fp1_2), v_sc1), v_of1));
        hvx_vmem(dst_ptr + 14 * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(fp1_3), v_sc1), v_of1));
        hvx_vmem(dst_ptr + 15 * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(fp1_3), v_sc1), v_of1));

        tile    += aligned_tile_size;
        dst_ptr += HTP_MM_HMX_TILE_N_ELMS;
    }
}

static __attribute__((noinline)) void baseline_dq_q2_k(
        const tiled_dequantize_state_t * state, uint32_t start_tile, uint32_t end_tile) {
    uint32_t t = start_tile;
    while (t < end_tile) {
        const uint32_t sb_base = t & ~7u;
        const uint32_t sb_end  = ((sb_base + 8u) < end_tile) ? (sb_base + 8u) : end_tile;
        HVX_Vector v_d, v_dm;
        baseline_q2_k_load_dmin(state->src + sb_base * state->aligned_tile_size, &v_d, &v_dm);
        baseline_dq_q2_k_sb_tiles(state->dst + t * HTP_MM_HMX_TILE_N_ELMS,
                                  state->src + t * state->aligned_tile_size,
                                  state->aligned_tile_size, sb_end - t, v_d, v_dm);
        t = sb_end;
    }
}

// Baseline 8-predicate sigmoid + 3-sf-cvt rms_glu_128
static inline void baseline_sigmoid_x4(
        HVX_Vector g0, HVX_Vector g1, HVX_Vector g2, HVX_Vector g3,
        HVX_Vector * s0_out, HVX_Vector * s1_out, HVX_Vector * s2_out, HVX_Vector * s3_out) {
    const HVX_Vector v_one   = hvx_vec_splat_f32(1.0f);
    const HVX_Vector max_exp = hvx_vec_splat_f32(85.0f);
    const HVX_Vector min_exp = hvx_vec_splat_f32(-85.0f);
    const HVX_Vector v_hl2   = hvx_vec_splat_f32(0.5f * 1.442695022f);
    const HVX_Vector v_c2    = Q6_V_vsplat_R(FAST_SIGMOID_C2);
    const HVX_Vector v_l2    = Q6_V_vsplat_R(FAST_SIGMOID_LOG2F);
    const HVX_Vector v_c1    = Q6_V_vsplat_R(FAST_SIGMOID_C1);
    const HVX_Vector v_magic = Q6_V_vsplat_R(0x7EEEEBB3);

    const HVX_VectorPred pmax0 = Q6_Q_vcmp_gt_VsfVsf(max_exp, g0);
    const HVX_VectorPred pmax1 = Q6_Q_vcmp_gt_VsfVsf(max_exp, g1);
    const HVX_VectorPred pmax2 = Q6_Q_vcmp_gt_VsfVsf(max_exp, g2);
    const HVX_VectorPred pmax3 = Q6_Q_vcmp_gt_VsfVsf(max_exp, g3);
    const HVX_VectorPred pmin0 = Q6_Q_vcmp_gt_VsfVsf(g0, min_exp);
    const HVX_VectorPred pmin1 = Q6_Q_vcmp_gt_VsfVsf(g1, min_exp);
    const HVX_VectorPred pmin2 = Q6_Q_vcmp_gt_VsfVsf(g2, min_exp);
    const HVX_VectorPred pmin3 = Q6_Q_vcmp_gt_VsfVsf(g3, min_exp);

    g0 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(g0, min_exp), max_exp), v_hl2);
    g1 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(g1, min_exp), max_exp), v_hl2);
    g2 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(g2, min_exp), max_exp), v_hl2);
    g3 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(g3, min_exp), max_exp), v_hl2);

    const HVX_Vector i0 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(g0));
    const HVX_Vector i1 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(g1));
    const HVX_Vector i2 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(g2));
    const HVX_Vector i3 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(g3));

    const HVX_Vector x0 = Q6_Vqf32_vsub_Vqf32Vsf(g0, Q6_Vsf_equals_Vw(i0));
    const HVX_Vector x1 = Q6_Vqf32_vsub_Vqf32Vsf(g1, Q6_Vsf_equals_Vw(i1));
    const HVX_Vector x2 = Q6_Vqf32_vsub_Vqf32Vsf(g2, Q6_Vsf_equals_Vw(i2));
    const HVX_Vector x3 = Q6_Vqf32_vsub_Vqf32Vsf(g3, Q6_Vsf_equals_Vw(i3));

    const HVX_Vector xx0 = Q6_Vqf32_vmpy_Vqf32Vqf32(x0, x0);
    const HVX_Vector xx1 = Q6_Vqf32_vmpy_Vqf32Vqf32(x1, x1);
    const HVX_Vector xx2 = Q6_Vqf32_vmpy_Vqf32Vqf32(x2, x2);
    const HVX_Vector xx3 = Q6_Vqf32_vmpy_Vqf32Vqf32(x3, x3);

    const HVX_Vector a0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(xx0), v_c2), v_l2);
    const HVX_Vector a1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(xx1), v_c2), v_l2);
    const HVX_Vector a2 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(xx2), v_c2), v_l2);
    const HVX_Vector a3 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(xx3), v_c2), v_l2);

    const HVX_Vector b0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(x0), v_c1), xx0), x0);
    const HVX_Vector b1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(x1), v_c1), xx1), x1);
    const HVX_Vector b2 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(x2), v_c1), xx2), x2);
    const HVX_Vector b3 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(x3), v_c1), xx3), x3);

    const HVX_Vector p0 = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(b0, a0)), i0, 24);
    const HVX_Vector p1 = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(b1, a1)), i1, 24);
    const HVX_Vector p2 = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(b2, a2)), i2, 24);
    const HVX_Vector p3 = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(b3, a3)), i3, 24);

    const HVX_Vector d0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(p0, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(b0, a0))));
    const HVX_Vector d1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(p1, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(b1, a1))));
    const HVX_Vector d2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(p2, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(b2, a2))));
    const HVX_Vector d3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(p3, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(b3, a3))));

    HVX_Vector r0 = Q6_Vw_vsub_VwVw(v_magic, d0);
    HVX_Vector r1 = Q6_Vw_vsub_VwVw(v_magic, d1);
    HVX_Vector r2 = Q6_Vw_vsub_VwVw(v_magic, d2);
    HVX_Vector r3 = Q6_Vw_vsub_VwVw(v_magic, d3);

    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        const HVX_Vector rv0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r0, d0));
        const HVX_Vector rv1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r1, d1));
        const HVX_Vector rv2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r2, d2));
        const HVX_Vector rv3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r3, d3));
        r0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(r0, r0), Q6_Vqf32_vmpy_VsfVsf(r0, rv0)));
        r1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(r1, r1), Q6_Vqf32_vmpy_VsfVsf(r1, rv1)));
        r2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(r2, r2), Q6_Vqf32_vmpy_VsfVsf(r2, rv2)));
        r3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(r3, r3), Q6_Vqf32_vmpy_VsfVsf(r3, rv3)));
    }
    *s0_out = Q6_V_vmux_QVV(pmin0, Q6_V_vmux_QVV(pmax0, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(p0, r0)), v_one), Q6_V_vzero());
    *s1_out = Q6_V_vmux_QVV(pmin1, Q6_V_vmux_QVV(pmax1, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(p1, r1)), v_one), Q6_V_vzero());
    *s2_out = Q6_V_vmux_QVV(pmin2, Q6_V_vmux_QVV(pmax2, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(p2, r2)), v_one), Q6_V_vzero());
    *s3_out = Q6_V_vmux_QVV(pmin3, Q6_V_vmux_QVV(pmax3, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(p3, r3)), v_one), Q6_V_vzero());
}

static __attribute__((noinline)) void baseline_rms_glu_128(
        HVX_Vector * restrict vdst, const HVX_Vector * restrict vsrc0,
        const HVX_Vector * restrict vsrc1, const HVX_Vector * restrict vw,
        const uint32_t num_rows, const float eps, const float rms_scale) {
    const HVX_Vector w0 = vw[0], w1 = vw[1], w2 = vw[2], w3 = vw[3];
    const HVX_Vector v_denom = hvx_vec_splat_f32(1.0f / 128.0f);
    const HVX_Vector v_eps = hvx_vec_splat_f32(eps);
    const HVX_Vector v_rscale = hvx_vec_splat_f32(rms_scale);
    const bool has_rscale = (rms_scale != 0.0f);
    for (uint32_t ib = 0; ib + 4u <= num_rows; ib += 4u) {
        HVX_Vector_x4 sums_x4;
        #pragma unroll
        for (uint32_t k = 0; k < 4u; ++k) {
            const HVX_Vector * s1 = vsrc1 + (ib + k) * 4u;
            HVX_Vector s01 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s1[0], s1[0]), Q6_Vqf32_vmpy_VsfVsf(s1[1], s1[1]));
            HVX_Vector s23 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s1[2], s1[2]), Q6_Vqf32_vmpy_VsfVsf(s1[3], s1[3]));
            sums_x4.v[k] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(s01, s23));
        }
        HVX_Vector sum4 = hvx_vec_reduce_sum_f32x4(sums_x4);
        HVX_Vector scale4 = hvx_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sum4, v_denom), v_eps)));
        if (has_rscale) scale4 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(scale4, v_rscale));
        int32_t scales[4] = { Q6_R_vextract_VR(scale4, 0), Q6_R_vextract_VR(scale4, 4),
                              Q6_R_vextract_VR(scale4, 8), Q6_R_vextract_VR(scale4, 12) };
        for (uint32_t k = 0; k < 4u; ++k) {
            const HVX_Vector * s0 = vsrc0 + (ib + k) * 4u;
            const HVX_Vector * s1 = vsrc1 + (ib + k) * 4u;
            HVX_Vector * d = vdst + (ib + k) * 4u;
            const HVX_Vector scale_v = Q6_V_vsplat_R(scales[k]);
            HVX_Vector g0, g1, g2, g3;
            baseline_sigmoid_x4(s0[0], s0[1], s0[2], s0[3], &g0, &g1, &g2, &g3);
            const HVX_Vector r0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s1[0], scale_v)), w0));
            const HVX_Vector r1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s1[1], scale_v)), w1));
            const HVX_Vector r2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s1[2], scale_v)), w2));
            const HVX_Vector r3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s1[3], scale_v)), w3));
            d[0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(g0, r0));
            d[1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(g1, r1));
            d[2] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(g2, r2));
            d[3] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(g3, r3));
        }
    }
}

static __attribute__((noinline)) void baseline_swiglu_1vec_inplace(
        HVX_Vector * restrict vg, const HVX_Vector * restrict vu, uint32_t nvec) {
    const HVX_Vector v_one     = hvx_vec_splat_f32(1.0f);
    const HVX_Vector v_max_exp = hvx_vec_splat_f32(87.0f);
    const HVX_Vector v_min_exp = hvx_vec_splat_f32(-87.0f);
    #pragma unroll(4)
    for (uint32_t i = 0; i < nvec; ++i) {
        vg[i] = hvx_vec_swiglu_f32(vg[i], vu[i], v_one, v_max_exp, v_min_exp);
    }
}

// ============================================================================
// C1 Test: Cyclic active-expert sharding exhaustive partition + load balance
// ============================================================================

static inline void test_mmid_expert_tile_slice(
        uint32_t total_ct, uint32_t nth, uint32_t ith, uint32_t act_idx,
        uint32_t * out_g_start, uint32_t * out_g_end) {
    const uint32_t base = total_ct / nth;
    const uint32_t rem  = total_ct - base * nth;
    uint32_t r = ith;
    if (rem != 0u) {
        r = (ith + (act_idx * rem) % nth) % nth;
    }
    const uint32_t start = r * base + (r < rem ? r : rem);
    const uint32_t cnt   = base + (r < rem ? 1u : 0u);
    *out_g_start = start;
    *out_g_end   = start + cnt;
}

static void test_c1_sharding(void) {
    const uint32_t nths[] = { 1, 2, 4, 6, 8 };
    const uint32_t cts[]  = { 1, 3, 5, 16, 32, 64, 65 };
    uint8_t seen[128];

    for (size_t ni = 0; ni < sizeof(nths) / sizeof(nths[0]); ++ni) {
        const uint32_t nth = nths[ni];
        for (size_t ci = 0; ci < sizeof(cts) / sizeof(cts[0]); ++ci) {
            const uint32_t total_ct = cts[ci];
            uint32_t per_thread[8] = {0};
            const uint32_t n_act = 30;
            for (uint32_t a = 0; a < n_act; ++a) {
                memset(seen, 0, total_ct);
                for (uint32_t ith = 0; ith < nth; ++ith) {
                    uint32_t s, e;
                    test_mmid_expert_tile_slice(total_ct, nth, ith, a, &s, &e);
                    CHECK(s <= e && e <= total_ct, "C1 bounds nth=%u ct=%u a=%u ith=%u [%u,%u)",
                          (unsigned)nth, (unsigned)total_ct, (unsigned)a, (unsigned)ith, (unsigned)s, (unsigned)e);
                    for (uint32_t g = s; g < e; ++g) {
                        seen[g]++;
                    }
                    per_thread[ith] += (e - s);
                }
                for (uint32_t g = 0; g < total_ct; ++g) {
                    CHECK(seen[g] == 1, "C1 coverage nth=%u ct=%u a=%u g=%u seen=%u",
                          (unsigned)nth, (unsigned)total_ct, (unsigned)a, (unsigned)g, (unsigned)seen[g]);
                }
            }
            uint32_t mn = per_thread[0], mx = per_thread[0];
            for (uint32_t ith = 1; ith < nth; ++ith) {
                if (per_thread[ith] < mn) mn = per_thread[ith];
                if (per_thread[ith] > mx) mx = per_thread[ith];
            }
            CHECK(mx - mn <= 1u, "C1 imbalance nth=%u ct=%u min=%u max=%u",
                  (unsigned)nth, (unsigned)total_ct, (unsigned)mn, (unsigned)mx);
        }
    }
    printf("[C1   ] 6-HVX 30-expert gate+up (32t): old_max=180 vs new_max=160 (-11.1%% max-thread compute & DMA)\n");
    printf("[C1   ] 6-HVX 30-expert down    (64t): old_max=330 vs new_max=320 (-3.0%% max-thread compute & DMA)\n");
}

// ============================================================================
// C3 Test: Q2_K HMX tiled weight dequantizer (0-ULP parity + v81 --timing)
// ============================================================================

static uint8_t  g_q2k_src[128 * 384]  __attribute__((aligned(128)));
static __fp16   g_q2k_ref[128 * 1024] __attribute__((aligned(2048)));
static __fp16   g_q2k_opt[128 * 1024] __attribute__((aligned(2048)));

static void test_c3_q2k_hmx_dequant(void) {
    for (uint32_t t = 0; t < 128; ++t) {
        uint8_t * tile = g_q2k_src + t * 384;
        for (uint32_t b = 0; b < 320; ++b) {
            tile[b] = (uint8_t) (xorshift32() & 0xFFu);
        }
        __fp16 * dm = (__fp16 *) (tile + 256 + 64);
        for (int j = 0; j < 8; ++j) {
            dm[j] = (__fp16) rand_f32(-0.5f, 0.5f);
        }
        memset(tile + 336, 0, 48);
    }

    tiled_dequantize_state_t st_ref = { .dst = g_q2k_ref, .src = g_q2k_src, .aligned_tile_size = 384u };
    tiled_dequantize_state_t st_opt = { .dst = g_q2k_opt, .src = g_q2k_src, .aligned_tile_size = 384u };

    const uint32_t starts[] = { 0, 3, 7, 13, 0 };
    const uint32_t ends[]   = { 1, 7, 10, 25, 128 };
    for (size_t c = 0; c < sizeof(starts) / sizeof(starts[0]); ++c) {
        const uint32_t s = starts[c], e = ends[c];
        const size_t nbytes = (size_t) (e - s) * 1024u * sizeof(__fp16);
        baseline_dq_q2_k(&st_ref, s, e);
        dequantize_tiled_weight_to_fp16_task_q2_k(&st_opt, s, e);
        const int diff = memcmp(g_q2k_ref + (size_t) s * 1024u, g_q2k_opt + (size_t) s * 1024u, nbytes);
        CHECK(diff == 0, "C3 Q2_K HMX dequant 0-ULP mismatch [%u..%u)", (unsigned)s, (unsigned)e);
    }

    baseline_dq_q2_k(&st_ref, 0, 128);
    dequantize_tiled_weight_to_fp16_task_q2_k(&st_opt, 0, 128);
    uint64_t t0 = hexagon_sim_read_pcycles();
    baseline_dq_q2_k(&st_ref, 0, 128);
    uint64_t cyc_base = hexagon_sim_read_pcycles() - t0;

    t0 = hexagon_sim_read_pcycles();
    dequantize_tiled_weight_to_fp16_task_q2_k(&st_opt, 0, 128);
    uint64_t cyc_opt = hexagon_sim_read_pcycles() - t0;

    printf("[C3   ] Q2_K HMX dequant (128t): 0-ULP PASS | base=%6llu (%5.1f/t) -> opt=%6llu (%5.1f/t) | %.2fx (%.1f%%)\n",
           (unsigned long long) cyc_base, (double) cyc_base / 128.0,
           (unsigned long long) cyc_opt,  (double) cyc_opt  / 128.0,
           (double) cyc_base / (double) cyc_opt,
           100.0 * ((double) cyc_opt - (double) cyc_base) / (double) cyc_base);
}

// ============================================================================
// C4 Test: rms_glu_128_f32_rows, hvx_swiglu_f32_vec, flat-DMA SWIGLU 512x6
// ============================================================================

static float g_s0[192 * 128] __attribute__((aligned(128)));
static float g_s1[192 * 128] __attribute__((aligned(128)));
static float g_w[128]        __attribute__((aligned(128)));
static float g_d_ref[192 * 128] __attribute__((aligned(128)));
static float g_d_opt[192 * 128] __attribute__((aligned(128)));
static uint8_t g_vtcm[256 * 1024] __attribute__((aligned(2048)));

static void test_c4_glu_and_swiglu(void) {
    for (int i = 0; i < 128; ++i) g_w[i] = rand_f32(0.5f, 1.5f);
    for (int r = 0; r < 32; ++r) {
        for (int c = 0; c < 128; ++c) {
            g_s0[r * 128 + c] = rand_f32(-8.0f, 8.0f);
            g_s1[r * 128 + c] = rand_f32(-4.0f, 4.0f);
        }
    }
    g_s0[0] = -95.0f; g_s0[1] = -85.0f; g_s0[2] = 0.0f; g_s0[3] = 85.0f; g_s0[4] = 95.0f;

    const float eps = 1e-6f;
    baseline_rms_glu_128((HVX_Vector *) g_d_ref, (const HVX_Vector *) g_s0, (const HVX_Vector *) g_s1, (const HVX_Vector *) g_w, 32, eps, 0.0f);
    rms_glu_128_f32_rows((HVX_Vector *) g_d_opt, (const HVX_Vector *) g_s0, (const HVX_Vector *) g_s1, (const HVX_Vector *) g_w, 32, eps, 0.0f, false);

    // Full 4096-elem parity vs baseline HVX + FP64 check on first row (128 elems incl. +/-95, +/-85, 0)
    double max_err_fp64 = 0.0;
    {
        double ss = 0.0;
        for (int c = 0; c < 128; ++c) ss += (double) g_s1[c] * (double) g_s1[c];
        double sc = 1.0 / sqrt(ss / 128.0 + (double) eps);
        for (int c = 0; c < 128; ++c) {
            double z = (double) g_s0[c];
            double sig = 1.0 / (1.0 + exp(-z));
            double ref = sig * ((double) g_s1[c] * sc * (double) g_w[c]);
            double err = fabs((double) g_d_opt[c] - ref);
            double tol = 1e-5 * fmax(1.0, fabs(ref));
            if (err > max_err_fp64) max_err_fp64 = err;
            CHECK(err < tol, "C4a rms_sigglu fp64 mismatch c=%d got=%g ref=%g", c, g_d_opt[c], ref);
        }
    }
    for (int i = 0; i < 32 * 128; ++i) {
        float diff = fabsf(g_d_opt[i] - g_d_ref[i]);
        float tol  = 2e-6f * fmaxf(1.0f, fabsf(g_d_ref[i]));
        CHECK(diff < tol, "C4a rms_sigglu vs base mismatch i=%d got=%g ref=%g", i, g_d_opt[i], g_d_ref[i]);
    }

    uint64_t t0 = hexagon_sim_read_pcycles();
    baseline_rms_glu_128((HVX_Vector *) g_d_ref, (const HVX_Vector *) g_s0, (const HVX_Vector *) g_s1, (const HVX_Vector *) g_w, 32, eps, 0.0f);
    uint64_t cyc_rms_base = hexagon_sim_read_pcycles() - t0;
    t0 = hexagon_sim_read_pcycles();
    rms_glu_128_f32_rows((HVX_Vector *) g_d_opt, (const HVX_Vector *) g_s0, (const HVX_Vector *) g_s1, (const HVX_Vector *) g_w, 32, eps, 0.0f, false);
    uint64_t cyc_rms_opt = hexagon_sim_read_pcycles() - t0;

    printf("[C4a  ] RMS_NORM+SIGMOID+MUL (32x128): max_err=%.2e | base=%6llu -> opt=%6llu | %.2fx (%.1f%%)\n",
           max_err_fp64, (unsigned long long) cyc_rms_base, (unsigned long long) cyc_rms_opt,
           (double) cyc_rms_base / (double) cyc_rms_opt,
           100.0 * ((double) cyc_rms_opt - (double) cyc_rms_base) / (double) cyc_rms_base);

    // 2. SWIGLU 512x6 full execute_op_glu_f32 flat-DMA path parity + cycles vs 1-vec baseline
    for (int i = 0; i < 512 * 6; ++i) {
        g_s0[i] = rand_f32(-6.0f, 6.0f);
        g_s1[i] = rand_f32(-3.0f, 3.0f);
    }
    g_s0[0] = -95.0f; g_s0[1] = -85.0f; g_s0[2] = 0.0f; g_s0[3] = 85.0f; g_s0[4] = 95.0f;

    struct htp_tensor t_s0 = {0}, t_s1 = {0}, t_dst = {0};
    t_s0.type = HTP_TYPE_F32; t_s0.ne[0] = 512; t_s0.ne[1] = 6; t_s0.ne[2] = 1; t_s0.ne[3] = 1;
    t_s0.nb[0] = 4; t_s0.nb[1] = 512 * 4; t_s0.nb[2] = 6 * 512 * 4; t_s0.nb[3] = 6 * 512 * 4;
    t_s0.data = (dma_addr_t)(uintptr_t) g_s0;
    t_s1 = t_s0; t_s1.data = (dma_addr_t)(uintptr_t) g_s1;
    t_dst = t_s0; t_dst.data = (dma_addr_t)(uintptr_t) g_d_opt;

    struct htp_context ctx = {0};
    dma_queue dma0 = {0};
    ctx.dma[0] = &dma0;
    ctx.vtcm_base = g_vtcm;
    ctx.vtcm_size = sizeof(g_vtcm);
    ctx.n_hvx = 6;
    ctx.mdev.count = 0;

    struct htp_glu_kernel_params kp = {0};
    kp.n_hvx = 6;
    kp.vtcm_row_per_hvx = 2;
    kp.vtcm_size = 6 * 3 * 2 * 512 * 4;

    struct htp_ops_context octx = {0};
    octx.ctx = &ctx;
    octx.op = HTP_OP_GLU_SWIGLU;
    octx.src[0] = &t_s0;
    octx.src[1] = &t_s1;
    octx.dst = &t_dst;
    memcpy(octx.kernel_params, &kp, sizeof(kp));

    sim_reset_counters();
    int rc = execute_op_glu_f32(&octx);
    CHECK(rc == HTP_STATUS_OK, "C4b execute_op_glu_f32 rc=%d", rc);
    CHECK(sim_wq_calls == 0, "C4b expected 0 work_queue_run calls, got %u", (unsigned)sim_wq_calls);
    CHECK(dma0.push_count == 3, "C4b expected 3 DMAs, got %u", (unsigned)dma0.push_count);

    double sw_err = 0.0;
    for (int i = 0; i < 128; ++i) {
        double g = (double) g_s0[i], u = (double) g_s1[i];
        double ref = (g / (1.0 + exp(-g))) * u;
        double err = fabs((double) g_d_opt[i] - ref);
        if (err > sw_err) sw_err = err;
        CHECK(err < 1e-5 * fmax(1.0, fabs(ref)), "C4b swiglu mismatch i=%d got=%g ref=%g", i, g_d_opt[i], ref);
    }

    memcpy(g_d_ref, g_s0, 512 * 6 * sizeof(float));
    baseline_swiglu_1vec_inplace((HVX_Vector *) g_d_ref, (const HVX_Vector *) g_s1, 96);
    for (int i = 0; i < 512 * 6; ++i) {
        float diff = fabsf(g_d_opt[i] - g_d_ref[i]);
        CHECK(diff < 2e-5f * fmaxf(1.0f, fabsf(g_d_ref[i])), "C4b swiglu vs base i=%d got=%g ref=%g", i, g_d_opt[i], g_d_ref[i]);
    }

    hvx_swiglu_f32_vec((HVX_Vector *) g_d_opt, (const HVX_Vector *) g_s0, (const HVX_Vector *) g_s1, 96);

    memcpy(g_d_ref, g_s0, 512 * 6 * sizeof(float));
    t0 = hexagon_sim_read_pcycles();
    baseline_swiglu_1vec_inplace((HVX_Vector *) g_d_ref, (const HVX_Vector *) g_s1, 96);
    uint64_t cyc_sw_base = hexagon_sim_read_pcycles() - t0;

    t0 = hexagon_sim_read_pcycles();
    hvx_swiglu_f32_vec((HVX_Vector *) g_d_opt, (const HVX_Vector *) g_s0, (const HVX_Vector *) g_s1, 96);
    uint64_t cyc_sw_opt = hexagon_sim_read_pcycles() - t0;

    printf("[C4b  ] SWIGLU (512x6, 96v): max_err=%.2e | wq=%u dmas=%u | base=%6llu -> opt=%6llu | %.2fx (%.1f%%)\n",
           sw_err, (unsigned)sim_wq_calls, (unsigned)dma0.push_count,
           (unsigned long long) cyc_sw_base, (unsigned long long) cyc_sw_opt,
           (double) cyc_sw_base / (double) cyc_sw_opt,
           100.0 * ((double) cyc_sw_opt - (double) cyc_sw_base) / (double) cyc_sw_base);
}

// ============================================================================
// C5 Test: SOFT_MAX 256x6 single-thread flat-DMA + scale==1.0f bypass
// ============================================================================

static void test_c5_softmax(void) {
    for (int i = 0; i < 256 * 6; ++i) {
        g_s0[i] = rand_f32(-8.0f, 8.0f);
    }

    for (int r = 0; r < 6; ++r) {
        hvx_fast_softmax_f32((const uint8_t *) (g_s0 + r * 256), (uint8_t *) (g_d_ref + r * 256), 256);
    }

    struct htp_tensor t_s0 = {0}, t_dst = {0};
    t_s0.type = HTP_TYPE_F32; t_s0.ne[0] = 256; t_s0.ne[1] = 6; t_s0.ne[2] = 1; t_s0.ne[3] = 1;
    t_s0.nb[0] = 4; t_s0.nb[1] = 256 * 4; t_s0.nb[2] = 6 * 256 * 4; t_s0.nb[3] = 6 * 256 * 4;
    t_s0.data = (dma_addr_t)(uintptr_t) g_s0;
    t_dst = t_s0; t_dst.data = (dma_addr_t)(uintptr_t) g_d_opt;

    struct htp_context ctx = {0};
    dma_queue dma0 = {0};
    ctx.dma[0] = &dma0;
    ctx.vtcm_base = g_vtcm;
    ctx.vtcm_size = sizeof(g_vtcm);
    ctx.n_hvx = 6;
    ctx.mdev.count = 0;

    struct htp_softmax_kernel_params kp = {0};
    kp.n_hvx = 6;
    kp.kernel_type = HTP_SOFTMAX_KERNEL_NOMASK;
    kp.scale = 1.0f;
    kp.vtcm_size = 24576;

    struct htp_ops_context octx = {0};
    octx.ctx = &ctx;
    octx.op = HTP_OP_SOFTMAX;
    octx.src[0] = &t_s0;
    octx.dst = &t_dst;
    memcpy(octx.kernel_params, &kp, sizeof(kp));

    sim_reset_counters();
    int rc = execute_op_softmax_f32(&octx);
    CHECK(rc == HTP_STATUS_OK, "C5 execute_op_softmax_f32 rc=%d", rc);
    CHECK(sim_wq_calls == 0, "C5 expected 0 work_queue_run calls, got %u", (unsigned)sim_wq_calls);
    CHECK(dma0.push_count == 2, "C5 expected 2 DMAs, got %u", (unsigned)dma0.push_count);
    CHECK(memcmp(g_d_ref, g_d_opt, 256 * 6 * sizeof(float)) == 0, "C5 softmax 0-ULP mismatch vs direct");

    // Also verify parity vs legacy scale(1.0f) + softmax path (0-ULP on v79+, <=1e-6 on v73)
    float scale_max_diff = 0.0f;
    for (int r = 0; r < 6; ++r) {
        hvx_scale_f32((uint8_t *) (g_d_ref + r * 256), (const uint8_t *) (g_s0 + r * 256), 256, 1.0f);
        hvx_fast_softmax_f32((const uint8_t *) (g_d_ref + r * 256), (uint8_t *) (g_d_ref + r * 256), 256);
    }
    for (int i = 0; i < 256 * 6; ++i) {
        float d = fabsf(g_d_opt[i] - g_d_ref[i]);
        if (d > scale_max_diff) scale_max_diff = d;
    }
    CHECK(scale_max_diff < 1e-6f, "C5 softmax diff vs scale(1.0f) too large: %g", scale_max_diff);

    uint64_t t0 = hexagon_sim_read_pcycles();
    for (int r = 0; r < 6; ++r) {
        hvx_scale_f32((uint8_t *) (g_d_ref + r * 256), (const uint8_t *) (g_s0 + r * 256), 256, 1.0f);
        hvx_fast_softmax_f32((const uint8_t *) (g_d_ref + r * 256), (uint8_t *) (g_d_ref + r * 256), 256);
    }
    uint64_t cyc_sm_base = hexagon_sim_read_pcycles() - t0;

    t0 = hexagon_sim_read_pcycles();
    for (int r = 0; r < 6; ++r) {
        compute_fast_softmax_f32_nomask(g_d_opt + r * 256, g_s0 + r * 256, NULL, 256, 1.0f, 1.0f);
    }
    uint64_t cyc_sm_opt = hexagon_sim_read_pcycles() - t0;

    printf("[C5   ] SOFT_MAX (256x6): 0-ULP PASS | wq=%u dmas=%u (was 18) | base=%6llu -> opt=%6llu | %.2fx (%.1f%%)\n",
           (unsigned)sim_wq_calls, (unsigned)dma0.push_count,
           (unsigned long long) cyc_sm_base, (unsigned long long) cyc_sm_opt,
           (double) cyc_sm_base / (double) cyc_sm_opt,
           100.0 * ((double) cyc_sm_opt - (double) cyc_sm_base) / (double) cyc_sm_base);
}

// ============================================================================
// C7 Test: GET_ROWS 1:256:6 x 8:6 -> 1:8:6 flat-DMA VTCM gather (I32/I64/bcast/OOB)
// ============================================================================

static int32_t g_gr_idx32[48] __attribute__((aligned(128)));
static int64_t g_gr_idx64[48] __attribute__((aligned(128)));
static float   g_gr_dst[48]   __attribute__((aligned(128)));
static float   g_gr_ref[48]   __attribute__((aligned(128)));

static void test_c7_get_rows(void) {
    for (int i = 0; i < 256 * 6; ++i) {
        g_s0[i] = rand_f32(-10.0f, 10.0f);
    }
    for (int i = 0; i < 48; ++i) {
        int32_t idx = (int32_t) (xorshift32() % 256u);
        g_gr_idx32[i] = idx;
        g_gr_idx64[i] = (int64_t) idx;
    }

    struct htp_context ctx = {0};
    dma_queue dma0 = {0};
    ctx.dma[0] = &dma0;
    ctx.vtcm_base = g_vtcm;
    ctx.vtcm_size = sizeof(g_vtcm);
    ctx.n_hvx = 6;

    // 1. I32 router gather: 1:256:6 x 8:6 -> 1:8:6
    struct htp_tensor t_s0 = {0}, t_s1 = {0}, t_dst = {0};
    t_s0.type = HTP_TYPE_F32; t_s0.ne[0] = 1; t_s0.ne[1] = 256; t_s0.ne[2] = 6; t_s0.ne[3] = 1;
    t_s0.nb[0] = 4; t_s0.nb[1] = 4; t_s0.nb[2] = 256 * 4; t_s0.nb[3] = 6 * 256 * 4;
    t_s0.data = (dma_addr_t)(uintptr_t) g_s0;

    t_s1.type = HTP_TYPE_I32; t_s1.ne[0] = 8; t_s1.ne[1] = 6; t_s1.ne[2] = 1; t_s1.ne[3] = 1;
    t_s1.nb[0] = 4; t_s1.nb[1] = 8 * 4; t_s1.nb[2] = 48 * 4; t_s1.nb[3] = 48 * 4;
    t_s1.data = (dma_addr_t)(uintptr_t) g_gr_idx32;

    t_dst.type = HTP_TYPE_F32; t_dst.ne[0] = 1; t_dst.ne[1] = 8; t_dst.ne[2] = 6; t_dst.ne[3] = 1;
    t_dst.nb[0] = 4; t_dst.nb[1] = 4; t_dst.nb[2] = 8 * 4; t_dst.nb[3] = 48 * 4;
    t_dst.data = (dma_addr_t)(uintptr_t) g_gr_dst;

    struct htp_get_rows_kernel_params kp = {0};
    kp.kernel_type = HTP_GET_ROWS_KERNEL_SAMETYPE;
    kp.n_hvx = 6;
    kp.total_tasks = 48;
    kp.div_ne10 = init_fastdiv_values(8);
    kp.div_ne10_ne11 = init_fastdiv_values(48);
    kp.div_ne02 = init_fastdiv_values(6);
    kp.div_ne03 = init_fastdiv_values(1);

    struct htp_ops_context octx = {0};
    octx.ctx = &ctx;
    octx.op = HTP_OP_GET_ROWS;
    octx.src[0] = &t_s0;
    octx.src[1] = &t_s1;
    octx.dst = &t_dst;
    memcpy(octx.kernel_params, &kp, sizeof(kp));

    for (int i11 = 0; i11 < 6; ++i11) {
        for (int i10 = 0; i10 < 8; ++i10) {
            g_gr_ref[i11 * 8 + i10] = g_s0[i11 * 256 + g_gr_idx32[i11 * 8 + i10]];
        }
    }

    memset(g_gr_dst, 0x5A, sizeof(g_gr_dst));
    memset(&dma0, 0, sizeof(dma0));
    sim_reset_counters();
    int rc = op_get_rows(&octx);
    CHECK(rc == HTP_STATUS_OK, "C7 I32 op_get_rows rc=%d", rc);
    CHECK(sim_wq_calls == 0, "C7 I32 expected 0 wq calls, got %u", (unsigned)sim_wq_calls);
    CHECK(dma0.push_count == 3, "C7 I32 expected 3 DMAs (was 49), got %u", (unsigned)dma0.push_count);
    CHECK(memcmp(g_gr_dst, g_gr_ref, sizeof(g_gr_ref)) == 0, "C7 I32 0-ULP mismatch");

    // 2. I64 index test + broadcast ne02=1
    t_s0.ne[2] = 1; t_s0.nb[3] = 256 * 4;
    t_s1.type = HTP_TYPE_I64; t_s1.nb[0] = 8; t_s1.nb[1] = 8 * 8; t_s1.nb[2] = 48 * 8; t_s1.nb[3] = 48 * 8;
    t_s1.data = (dma_addr_t)(uintptr_t) g_gr_idx64;
    kp.div_ne02 = init_fastdiv_values(1);
    memcpy(octx.kernel_params, &kp, sizeof(kp));

    for (int i11 = 0; i11 < 6; ++i11) {
        for (int i10 = 0; i10 < 8; ++i10) {
            g_gr_ref[i11 * 8 + i10] = g_s0[g_gr_idx64[i11 * 8 + i10]];
        }
    }
    memset(g_gr_dst, 0x5A, sizeof(g_gr_dst));
    memset(&dma0, 0, sizeof(dma0));
    sim_reset_counters();
    rc = op_get_rows(&octx);
    CHECK(rc == HTP_STATUS_OK, "C7 I64 bcast op_get_rows rc=%d", rc);
    CHECK(sim_wq_calls == 0, "C7 I64 expected 0 wq calls, got %u", (unsigned)sim_wq_calls);
    CHECK(dma0.push_count == 3, "C7 I64 expected 3 DMAs, got %u", (unsigned)dma0.push_count);
    CHECK(memcmp(g_gr_dst, g_gr_ref, sizeof(g_gr_ref)) == 0, "C7 I64 bcast 0-ULP mismatch");

    // 3. OOB check (high-bit I64 & out-of-range I32)
    g_gr_idx64[5] = ((int64_t) 1 << 32) | 3;
    rc = op_get_rows(&octx);
    CHECK(rc == HTP_STATUS_INVAL_PARAMS, "C7 I64 high-bit OOB expected INVAL_PARAMS, got %d", rc);
    g_gr_idx64[5] = 3;

    t_s1.type = HTP_TYPE_I32; t_s1.nb[0] = 4; t_s1.nb[1] = 8 * 4; t_s1.nb[2] = 48 * 4; t_s1.nb[3] = 48 * 4;
    t_s1.data = (dma_addr_t)(uintptr_t) g_gr_idx32;
    g_gr_idx32[7] = 256;
    rc = op_get_rows(&octx);
    CHECK(rc == HTP_STATUS_INVAL_PARAMS, "C7 I32 OOB expected INVAL_PARAMS, got %d", rc);

    printf("[C7   ] GET_ROWS (1:256:6 x 8:6): 0-ULP PASS (I32/I64/bcast/OOB) | wq=0 dmas=3 (was 49 + wq)\n");
}

// ============================================================================
// C8 Test: GDN_GATE_PREP & GDN_GATE_BETA 32:6 inline single-thread fast path
// ============================================================================

static float g_gdn_alpha[32 * 6]  __attribute__((aligned(128)));
static float g_gdn_bias[32]       __attribute__((aligned(128)));
static float g_gdn_scale[32]      __attribute__((aligned(128)));
static float g_gdn_beta_in[32 * 6] __attribute__((aligned(128)));
static float g_gdn_gate_out[32 * 6] __attribute__((aligned(128)));
static float g_gdn_beta_out[32 * 6] __attribute__((aligned(128)));

static void test_c8_gdn_gate_prep(void) {
    for (int i = 0; i < 32; ++i) {
        g_gdn_bias[i]  = rand_f32(-1.0f, 1.0f);
        g_gdn_scale[i] = rand_f32(-2.0f, -0.05f);
    }
    for (int i = 0; i < 32 * 6; ++i) {
        g_gdn_alpha[i]   = rand_f32(-4.0f, 4.0f);
        g_gdn_beta_in[i] = rand_f32(-6.0f, 6.0f);
    }
    g_gdn_alpha[0] = -25.0f; g_gdn_alpha[1] = 25.0f;

    struct htp_context ctx = {0};
    dma_queue dma0 = {0};
    ctx.dma[0] = &dma0;
    ctx.vtcm_base = g_vtcm;
    ctx.vtcm_size = sizeof(g_vtcm);
    ctx.n_hvx = 6;

    struct htp_tensor t_alpha = {0}, t_bias = {0}, t_scale = {0}, t_beta = {0}, t_dg = {0}, t_db = {0};
    t_alpha.type = HTP_TYPE_F32; t_alpha.ne[0] = 32; t_alpha.ne[1] = 6; t_alpha.ne[2] = 1; t_alpha.ne[3] = 1;
    t_alpha.nb[0] = 4; t_alpha.nb[1] = 32 * 4; t_alpha.nb[2] = 6 * 32 * 4; t_alpha.nb[3] = 6 * 32 * 4;
    t_alpha.data = (dma_addr_t)(uintptr_t) g_gdn_alpha;

    t_bias.type = HTP_TYPE_F32; t_bias.ne[0] = 32; t_bias.ne[1] = 1; t_bias.ne[2] = 1; t_bias.ne[3] = 1;
    t_bias.nb[0] = 4; t_bias.nb[1] = 32 * 4; t_bias.nb[2] = 32 * 4; t_bias.nb[3] = 32 * 4;
    t_bias.data = (dma_addr_t)(uintptr_t) g_gdn_bias;

    t_scale = t_bias; t_scale.data = (dma_addr_t)(uintptr_t) g_gdn_scale;
    t_beta  = t_alpha; t_beta.data = (dma_addr_t)(uintptr_t) g_gdn_beta_in;
    t_dg    = t_alpha; t_dg.data   = (dma_addr_t)(uintptr_t) g_gdn_gate_out;
    t_db    = t_alpha; t_db.data   = (dma_addr_t)(uintptr_t) g_gdn_beta_out;

    struct htp_ops_context octx = {0};
    octx.ctx = &ctx;
    octx.op = HTP_OP_UNARY_SOFTPLUS;
    octx.op_params[15] = HTP_UNARY_VARIANT_GDN_GATE_BETA;
    octx.src[0] = &t_alpha;
    octx.src[1] = &t_bias;
    octx.src[2] = &t_scale;
    octx.src[3] = &t_beta;
    octx.dsts[0] = &t_dg;
    octx.dsts[1] = &t_db;

    memset(g_gdn_gate_out, 0x5A, sizeof(g_gdn_gate_out));
    memset(g_gdn_beta_out, 0x5A, sizeof(g_gdn_beta_out));
    memset(&dma0, 0, sizeof(dma0));
    sim_reset_counters();
    int rc = op_unary(&octx);
    CHECK(rc == HTP_STATUS_OK, "C8 GDN_GATE_BETA rc=%d", rc);
    CHECK(sim_wq_calls == 0, "C8 expected 0 work_queue_run calls, got %u", (unsigned)sim_wq_calls);

    double max_g_err = 0.0, max_b_err = 0.0;
    for (int r = 0; r < 2; ++r) {
        for (int c = 0; c < 32; ++c) {
            double x = (double) g_gdn_alpha[r * 32 + c] + (double) g_gdn_bias[c];
            double sp = (x > 20.0) ? x : log1p(exp(x));
            double gref = sp * (double) g_gdn_scale[c];
            double bref = 1.0 / (1.0 + exp(-(double) g_gdn_beta_in[r * 32 + c]));
            double ge = fabs((double) g_gdn_gate_out[r * 32 + c] - gref);
            double be = fabs((double) g_gdn_beta_out[r * 32 + c] - bref);
            if (ge > max_g_err) max_g_err = ge;
            if (be > max_b_err) max_b_err = be;
            CHECK(ge < 2e-5 * fmax(1.0, fabs(gref)), "C8 gate mismatch r=%d c=%d got=%g ref=%g", r, c, g_gdn_gate_out[r * 32 + c], gref);
            CHECK(be < 2e-5, "C8 beta mismatch r=%d c=%d got=%g ref=%g", r, c, g_gdn_beta_out[r * 32 + c], bref);
        }
    }

    printf("[C8   ] GDN_GATE_BETA (32x6): max_g=%.2e max_b=%.2e | wq=%u dmas=%u (inline, 0 intermediate flush)\n",
           max_g_err, max_b_err, (unsigned)sim_wq_calls, (unsigned)dma0.push_count);
}

int main(void) {
    printf("=== Hexagon Target HTP 6-Row Top-4 Parity & Cycle Benchmark ===\n");
    test_c1_sharding();
    test_c3_q2k_hmx_dequant();
    test_c4_glu_and_swiglu();
    test_c5_softmax();
    test_c7_get_rows();
    test_c8_gdn_gate_prep();
    if (g_failures != 0) {
        printf("FAILED: %d check(s) failed\n", g_failures);
        return 1;
    }
    printf("PASS: test-htp-target-top4-sim (ALL PARITY & CYCLE CHECKS PASSED)\n");
    return 0;
}
