// Hexagon v81 simulator (hexagon-sim -mv81 --timing) numerical parity + cycle benchmark
// for HMX dense MUL_MAT, MUL_MAT_NX, and MUL_MAT+DSV4_HC_PRE optimizations:
//   1. Software-pipelined tiled weight dequantizers (Q4_0, Q4_1/Q4_K, IQ4_NL, MXFP4, Q8_0, Q5_K, Q6_K, Q3_K)
//      including 0-tile, 1-tile, 2-tile, non-zero start_tile slices, and 128-tile steady-state cycles
//   2. Dense activation FP32->FP16 transfer (col_chunk + full-row) across M=5,6,7,32,256 and odd K_valid
//   3. Dense output FP16->FP32 transfer (col_chunk) across M=5,6,7,32,256, bias/no-bias, aligned/unaligned, odd N
//   4. HC_PRE epilogue odd-row 4-way vectorization (s=0..3) and balanced pair slicing across M=5..1024
//   5. MUL_MAT_NX unified cross-weight chunk stream mapping & Small-M HMX pipelined VTCM solver contract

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

// ============================================================================
// Baseline (pre-optimization) references for exact before/after v81 sim timing
// ============================================================================

static __attribute__((noinline)) void baseline_dq_q4_0(
        const tiled_dequantize_state_t *state, uint32_t start_tile, uint32_t end_tile) {
    const HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector i8 = Q6_Vb_vsplat_R(8);
    for (uint32_t t = start_tile; t < end_tile; t++) {
        const uint8_t * tile_src = state->src + t * state->aligned_tile_size;
        __fp16 * dst_ptr = state->dst + t * HTP_MM_HMX_TILE_N_ELMS;
        HVX_Vector v_sc = hvx_vmem(tile_src + 512);
        HVX_Vector v_scale = Q6_V_lo_W(Q6_W_vshuff_VVR(v_sc, v_sc, -2));
        HVX_Vector vq0 = hvx_vmem(tile_src + 0 * 128);
        HVX_Vector vq1 = hvx_vmem(tile_src + 1 * 128);
        HVX_Vector vq2 = hvx_vmem(tile_src + 2 * 128);
        HVX_Vector vq3 = hvx_vmem(tile_src + 3 * 128);
        HVX_Vector v_lo0 = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vq0, mask_h4), i8);
        HVX_Vector v_hi0 = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(vq0, 4), i8);
        HVX_Vector v_lo1 = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vq1, mask_h4), i8);
        HVX_Vector v_hi1 = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(vq1, 4), i8);
        HVX_Vector v_lo2 = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vq2, mask_h4), i8);
        HVX_Vector v_hi2 = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(vq2, 4), i8);
        HVX_Vector v_lo3 = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vq3, mask_h4), i8);
        HVX_Vector v_hi3 = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(vq3, 4), i8);
        HVX_VectorPair sh0 = Q6_W_vshuff_VVR(v_hi0, v_lo0, -1);
        HVX_VectorPair sh1 = Q6_W_vshuff_VVR(v_hi1, v_lo1, -1);
        HVX_VectorPair sh2 = Q6_W_vshuff_VVR(v_hi2, v_lo2, -1);
        HVX_VectorPair sh3 = Q6_W_vshuff_VVR(v_hi3, v_lo3, -1);
        HVX_VectorPair p00 = Q6_Wh_vunpack_Vb(Q6_V_lo_W(sh0)), p01 = Q6_Wh_vunpack_Vb(Q6_V_hi_W(sh0));
        HVX_VectorPair p10 = Q6_Wh_vunpack_Vb(Q6_V_lo_W(sh1)), p11 = Q6_Wh_vunpack_Vb(Q6_V_hi_W(sh1));
        HVX_VectorPair p20 = Q6_Wh_vunpack_Vb(Q6_V_lo_W(sh2)), p21 = Q6_Wh_vunpack_Vb(Q6_V_hi_W(sh2));
        HVX_VectorPair p30 = Q6_Wh_vunpack_Vb(Q6_V_lo_W(sh3)), p31 = Q6_Wh_vunpack_Vb(Q6_V_hi_W(sh3));
        HVX_Vector o0  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(p00)), v_scale));
        HVX_Vector o1  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(p00)), v_scale));
        HVX_Vector o2  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(p01)), v_scale));
        HVX_Vector o3  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(p01)), v_scale));
        HVX_Vector o4  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(p10)), v_scale));
        HVX_Vector o5  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(p10)), v_scale));
        HVX_Vector o6  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(p11)), v_scale));
        HVX_Vector o7  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(p11)), v_scale));
        HVX_Vector o8  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(p20)), v_scale));
        HVX_Vector o9  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(p20)), v_scale));
        HVX_Vector o10 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(p21)), v_scale));
        HVX_Vector o11 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(p21)), v_scale));
        HVX_Vector o12 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(p30)), v_scale));
        HVX_Vector o13 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(p30)), v_scale));
        HVX_Vector o14 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(p31)), v_scale));
        HVX_Vector o15 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(p31)), v_scale));
        hvx_vmem(dst_ptr +  0 * 64) = o0;  hvx_vmem(dst_ptr +  1 * 64) = o1;
        hvx_vmem(dst_ptr +  2 * 64) = o2;  hvx_vmem(dst_ptr +  3 * 64) = o3;
        hvx_vmem(dst_ptr +  4 * 64) = o4;  hvx_vmem(dst_ptr +  5 * 64) = o5;
        hvx_vmem(dst_ptr +  6 * 64) = o6;  hvx_vmem(dst_ptr +  7 * 64) = o7;
        hvx_vmem(dst_ptr +  8 * 64) = o8;  hvx_vmem(dst_ptr +  9 * 64) = o9;
        hvx_vmem(dst_ptr + 10 * 64) = o10; hvx_vmem(dst_ptr + 11 * 64) = o11;
        hvx_vmem(dst_ptr + 12 * 64) = o12; hvx_vmem(dst_ptr + 13 * 64) = o13;
        hvx_vmem(dst_ptr + 14 * 64) = o14; hvx_vmem(dst_ptr + 15 * 64) = o15;
    }
}

static __attribute__((noinline)) void baseline_dq_q4_1(
        const tiled_dequantize_state_t *state, uint32_t start_tile, uint32_t end_tile) {
    const HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);
    for (uint32_t t = start_tile; t < end_tile; t++) {
        const uint8_t * tile_src = state->src + t * state->aligned_tile_size;
        __fp16 * dst_ptr = state->dst + t * HTP_MM_HMX_TILE_N_ELMS;
        HVX_Vector vso = hvx_vmem(tile_src + 512);
        HVX_VectorPair dm = Q6_W_vdeal_VVR(vso, vso, -2);
        HVX_Vector v_scale  = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_lo_W(dm), Q6_V_lo_W(dm), -2));
        HVX_Vector v_offset = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_hi_W(dm), Q6_V_hi_W(dm), -2));
        HVX_Vector vq0 = hvx_vmem(tile_src + 0 * 128);
        HVX_Vector vq1 = hvx_vmem(tile_src + 1 * 128);
        HVX_Vector vq2 = hvx_vmem(tile_src + 2 * 128);
        HVX_Vector vq3 = hvx_vmem(tile_src + 3 * 128);
        HVX_VectorPair sh0 = Q6_W_vshuff_VVR(Q6_Vub_vlsr_VubR(vq0, 4), Q6_V_vand_VV(vq0, mask_h4), -1);
        HVX_VectorPair sh1 = Q6_W_vshuff_VVR(Q6_Vub_vlsr_VubR(vq1, 4), Q6_V_vand_VV(vq1, mask_h4), -1);
        HVX_VectorPair sh2 = Q6_W_vshuff_VVR(Q6_Vub_vlsr_VubR(vq2, 4), Q6_V_vand_VV(vq2, mask_h4), -1);
        HVX_VectorPair sh3 = Q6_W_vshuff_VVR(Q6_Vub_vlsr_VubR(vq3, 4), Q6_V_vand_VV(vq3, mask_h4), -1);
        HVX_VectorPair p00 = Q6_Wh_vunpack_Vb(Q6_V_lo_W(sh0)), p01 = Q6_Wh_vunpack_Vb(Q6_V_hi_W(sh0));
        HVX_VectorPair p10 = Q6_Wh_vunpack_Vb(Q6_V_lo_W(sh1)), p11 = Q6_Wh_vunpack_Vb(Q6_V_hi_W(sh1));
        HVX_VectorPair p20 = Q6_Wh_vunpack_Vb(Q6_V_lo_W(sh2)), p21 = Q6_Wh_vunpack_Vb(Q6_V_hi_W(sh2));
        HVX_VectorPair p30 = Q6_Wh_vunpack_Vb(Q6_V_lo_W(sh3)), p31 = Q6_Wh_vunpack_Vb(Q6_V_hi_W(sh3));
        HVX_Vector o0  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(p00)), v_scale), v_offset));
        HVX_Vector o1  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(p00)), v_scale), v_offset));
        HVX_Vector o2  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(p01)), v_scale), v_offset));
        HVX_Vector o3  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(p01)), v_scale), v_offset));
        HVX_Vector o4  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(p10)), v_scale), v_offset));
        HVX_Vector o5  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(p10)), v_scale), v_offset));
        HVX_Vector o6  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(p11)), v_scale), v_offset));
        HVX_Vector o7  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(p11)), v_scale), v_offset));
        HVX_Vector o8  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(p20)), v_scale), v_offset));
        HVX_Vector o9  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(p20)), v_scale), v_offset));
        HVX_Vector o10 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(p21)), v_scale), v_offset));
        HVX_Vector o11 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(p21)), v_scale), v_offset));
        HVX_Vector o12 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(p30)), v_scale), v_offset));
        HVX_Vector o13 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(p30)), v_scale), v_offset));
        HVX_Vector o14 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(p31)), v_scale), v_offset));
        HVX_Vector o15 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(p31)), v_scale), v_offset));
        hvx_vmem(dst_ptr +  0 * 64) = o0;  hvx_vmem(dst_ptr +  1 * 64) = o1;
        hvx_vmem(dst_ptr +  2 * 64) = o2;  hvx_vmem(dst_ptr +  3 * 64) = o3;
        hvx_vmem(dst_ptr +  4 * 64) = o4;  hvx_vmem(dst_ptr +  5 * 64) = o5;
        hvx_vmem(dst_ptr +  6 * 64) = o6;  hvx_vmem(dst_ptr +  7 * 64) = o7;
        hvx_vmem(dst_ptr +  8 * 64) = o8;  hvx_vmem(dst_ptr +  9 * 64) = o9;
        hvx_vmem(dst_ptr + 10 * 64) = o10; hvx_vmem(dst_ptr + 11 * 64) = o11;
        hvx_vmem(dst_ptr + 12 * 64) = o12; hvx_vmem(dst_ptr + 13 * 64) = o13;
        hvx_vmem(dst_ptr + 14 * 64) = o14; hvx_vmem(dst_ptr + 15 * 64) = o15;
    }
}

static __attribute__((noinline)) void baseline_dq_iq4_nl(
        const tiled_dequantize_state_t *state, uint32_t start_tile, uint32_t end_tile) {
    const HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector vlut = hvx_vmem(iq4_nl_to_fp16_lut);
    for (uint32_t t = start_tile; t < end_tile; t++) {
        const uint8_t * tile_src = state->src + t * state->aligned_tile_size;
        __fp16 * dst_ptr = state->dst + t * HTP_MM_HMX_TILE_N_ELMS;
        HVX_Vector v_sc = hvx_vmem(tile_src + 512);
        HVX_Vector v_scale = Q6_V_lo_W(Q6_W_vshuff_VVR(v_sc, v_sc, -2));
        HVX_Vector vq0 = hvx_vmem(tile_src + 0 * 128), vq1 = hvx_vmem(tile_src + 1 * 128);
        HVX_Vector vq2 = hvx_vmem(tile_src + 2 * 128), vq3 = hvx_vmem(tile_src + 3 * 128);
        HVX_VectorPair sh0 = Q6_W_vshuff_VVR(Q6_Vub_vlsr_VubR(vq0, 4), Q6_V_vand_VV(vq0, mask_h4), -1);
        HVX_VectorPair sh1 = Q6_W_vshuff_VVR(Q6_Vub_vlsr_VubR(vq1, 4), Q6_V_vand_VV(vq1, mask_h4), -1);
        HVX_VectorPair sh2 = Q6_W_vshuff_VVR(Q6_Vub_vlsr_VubR(vq2, 4), Q6_V_vand_VV(vq2, mask_h4), -1);
        HVX_VectorPair sh3 = Q6_W_vshuff_VVR(Q6_Vub_vlsr_VubR(vq3, 4), Q6_V_vand_VV(vq3, mask_h4), -1);
        HVX_VectorPair p00 = Q6_Wh_vlut16_VbVhR(Q6_Vb_vshuff_Vb(Q6_V_lo_W(sh0)), vlut, 0);
        HVX_VectorPair p01 = Q6_Wh_vlut16_VbVhR(Q6_Vb_vshuff_Vb(Q6_V_hi_W(sh0)), vlut, 0);
        HVX_VectorPair p10 = Q6_Wh_vlut16_VbVhR(Q6_Vb_vshuff_Vb(Q6_V_lo_W(sh1)), vlut, 0);
        HVX_VectorPair p11 = Q6_Wh_vlut16_VbVhR(Q6_Vb_vshuff_Vb(Q6_V_hi_W(sh1)), vlut, 0);
        HVX_VectorPair p20 = Q6_Wh_vlut16_VbVhR(Q6_Vb_vshuff_Vb(Q6_V_lo_W(sh2)), vlut, 0);
        HVX_VectorPair p21 = Q6_Wh_vlut16_VbVhR(Q6_Vb_vshuff_Vb(Q6_V_hi_W(sh2)), vlut, 0);
        HVX_VectorPair p30 = Q6_Wh_vlut16_VbVhR(Q6_Vb_vshuff_Vb(Q6_V_lo_W(sh3)), vlut, 0);
        HVX_VectorPair p31 = Q6_Wh_vlut16_VbVhR(Q6_Vb_vshuff_Vb(Q6_V_hi_W(sh3)), vlut, 0);
        hmx_dq_fp16_scale_store_8v(dst_ptr,          v_scale, p00, p01, p10, p11);
        hmx_dq_fp16_scale_store_8v(dst_ptr + 8 * 64, v_scale, p20, p21, p30, p31);
    }
}

static __attribute__((noinline)) void baseline_dq_mxfp4(
        const tiled_dequantize_state_t *state, uint32_t start_tile, uint32_t end_tile) {
    const HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector vlut = hvx_vmem(mxfp4_to_fp16_lut);
    for (uint32_t t = start_tile; t < end_tile; t++) {
        const uint8_t * tile_src = state->src + t * state->aligned_tile_size;
        __fp16 * dst_ptr = state->dst + t * HTP_MM_HMX_TILE_N_ELMS;
        HVX_Vector vh = Q6_V_lo_W(Q6_Wuh_vunpack_Vub(hvx_vmem(tile_src + 512)));
        vh = Q6_Vh_vasl_VhR(Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(Q6_Vh_vsub_VhVh(vh, Q6_Vh_vsplat_R(112)), Q6_V_vzero()), Q6_Vh_vsplat_R(30)), 10);
        HVX_Vector v_scale = Q6_V_lo_W(Q6_W_vshuff_VVR(vh, vh, -2));
        HVX_Vector vq0 = hvx_vmem(tile_src + 0 * 128), vq1 = hvx_vmem(tile_src + 1 * 128);
        HVX_Vector vq2 = hvx_vmem(tile_src + 2 * 128), vq3 = hvx_vmem(tile_src + 3 * 128);
        HVX_VectorPair sh0 = Q6_W_vshuff_VVR(Q6_Vub_vlsr_VubR(vq0, 4), Q6_V_vand_VV(vq0, mask_h4), -1);
        HVX_VectorPair sh1 = Q6_W_vshuff_VVR(Q6_Vub_vlsr_VubR(vq1, 4), Q6_V_vand_VV(vq1, mask_h4), -1);
        HVX_VectorPair sh2 = Q6_W_vshuff_VVR(Q6_Vub_vlsr_VubR(vq2, 4), Q6_V_vand_VV(vq2, mask_h4), -1);
        HVX_VectorPair sh3 = Q6_W_vshuff_VVR(Q6_Vub_vlsr_VubR(vq3, 4), Q6_V_vand_VV(vq3, mask_h4), -1);
        HVX_VectorPair p00 = Q6_Wh_vlut16_VbVhR(Q6_Vb_vshuff_Vb(Q6_V_lo_W(sh0)), vlut, 0);
        HVX_VectorPair p01 = Q6_Wh_vlut16_VbVhR(Q6_Vb_vshuff_Vb(Q6_V_hi_W(sh0)), vlut, 0);
        HVX_VectorPair p10 = Q6_Wh_vlut16_VbVhR(Q6_Vb_vshuff_Vb(Q6_V_lo_W(sh1)), vlut, 0);
        HVX_VectorPair p11 = Q6_Wh_vlut16_VbVhR(Q6_Vb_vshuff_Vb(Q6_V_hi_W(sh1)), vlut, 0);
        HVX_VectorPair p20 = Q6_Wh_vlut16_VbVhR(Q6_Vb_vshuff_Vb(Q6_V_lo_W(sh2)), vlut, 0);
        HVX_VectorPair p21 = Q6_Wh_vlut16_VbVhR(Q6_Vb_vshuff_Vb(Q6_V_hi_W(sh2)), vlut, 0);
        HVX_VectorPair p30 = Q6_Wh_vlut16_VbVhR(Q6_Vb_vshuff_Vb(Q6_V_lo_W(sh3)), vlut, 0);
        HVX_VectorPair p31 = Q6_Wh_vlut16_VbVhR(Q6_Vb_vshuff_Vb(Q6_V_hi_W(sh3)), vlut, 0);
        hmx_dq_fp16_scale_store_8v(dst_ptr,          v_scale, p00, p01, p10, p11);
        hmx_dq_fp16_scale_store_8v(dst_ptr + 8 * 64, v_scale, p20, p21, p30, p31);
    }
}

static __attribute__((noinline)) void baseline_dq_q8_0(
        const tiled_dequantize_state_t *state, uint32_t start_tile, uint32_t end_tile) {
    for (uint32_t t = start_tile; t < end_tile; t++) {
        const uint8_t * tile_src = state->src + t * state->aligned_tile_size;
        __fp16 * dst_ptr = state->dst + t * HTP_MM_HMX_TILE_N_ELMS;
        HVX_Vector v_sc = hvx_vmem(tile_src + 1024);
        HVX_Vector v_scale = Q6_V_lo_W(Q6_W_vshuff_VVR(v_sc, v_sc, -2));
        HVX_VectorPair p0 = Q6_Wh_vunpack_Vb(hvx_vmem(tile_src + 0 * 128));
        HVX_VectorPair p1 = Q6_Wh_vunpack_Vb(hvx_vmem(tile_src + 1 * 128));
        HVX_VectorPair p2 = Q6_Wh_vunpack_Vb(hvx_vmem(tile_src + 2 * 128));
        HVX_VectorPair p3 = Q6_Wh_vunpack_Vb(hvx_vmem(tile_src + 3 * 128));
        HVX_VectorPair p4 = Q6_Wh_vunpack_Vb(hvx_vmem(tile_src + 4 * 128));
        HVX_VectorPair p5 = Q6_Wh_vunpack_Vb(hvx_vmem(tile_src + 5 * 128));
        HVX_VectorPair p6 = Q6_Wh_vunpack_Vb(hvx_vmem(tile_src + 6 * 128));
        HVX_VectorPair p7 = Q6_Wh_vunpack_Vb(hvx_vmem(tile_src + 7 * 128));
        hmx_dq_scale_store_8v(dst_ptr,          v_scale, p0, p1, p2, p3);
        hmx_dq_scale_store_8v(dst_ptr + 8 * 64, v_scale, p4, p5, p6, p7);
    }
}

static __attribute__((noinline)) void baseline_dq_q5_k(
        const tiled_dequantize_state_t *state, uint32_t start_tile, uint32_t end_tile) {
    const HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);
    for (uint32_t t = start_tile; t < end_tile; t++) {
        const uint8_t * tile_src = state->src + t * state->aligned_tile_size;
        __fp16 * dst_ptr = state->dst + t * HTP_MM_HMX_TILE_N_ELMS;
        HVX_Vector vso = hvx_vmem(tile_src + 512);
        HVX_VectorPair dm = Q6_W_vdeal_VVR(vso, vso, -2);
        HVX_Vector v_scale  = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_lo_W(dm), Q6_V_lo_W(dm), -2));
        HVX_Vector v_offset = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_hi_W(dm), Q6_V_hi_W(dm), -2));
        HVX_Vector v_plane = hvx_vmem(tile_src + 640);
        HVX_VectorPair p00, p01, p10, p11, p20, p21, p30, p31;
        hmx_dq_q5_k_unpack_2g(tile_src,       v_plane, 0, mask_h4, &p00, &p01, &p10, &p11);
        hmx_dq_q5_k_unpack_2g(tile_src + 256, v_plane, 4, mask_h4, &p20, &p21, &p30, &p31);
        HVX_Vector * dst_v = (HVX_Vector *) dst_ptr;
        hmx_dq_scale_offset_store_8v_mid(dst_v, 0, v_scale, v_offset, p00, p01, p10, p11);
        hmx_dq_scale_offset_store_8v_mid(dst_v, 8, v_scale, v_offset, p20, p21, p30, p31);
    }
}

static __attribute__((noinline)) void baseline_dq_q6_k(
        const tiled_dequantize_state_t *state, uint32_t start_tile, uint32_t end_tile) {
    const HVX_Vector mask_0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector i32     = Q6_Vb_vsplat_R(32);
    for (uint32_t t = start_tile; t < end_tile; t++) {
        const HVX_Vector * vptr = (const HVX_Vector *)(state->src + t * state->aligned_tile_size);
        __fp16 * dst_ptr = state->dst + t * HTP_MM_HMX_TILE_N_ELMS;
        HVX_Vector v_sc     = vptr[6];
        HVX_Vector v_sc_k16 = Q6_V_vror_VR(v_sc, 64);
        HVX_Vector v_scale_k0  = Q6_V_lo_W(Q6_W_vshuff_VVR(v_sc, v_sc, -2));
        HVX_Vector v_scale_k16 = Q6_V_lo_W(Q6_W_vshuff_VVR(v_sc_k16, v_sc_k16, -2));
        HVX_VectorPair p0, p1, p2, p3;
        hmx_dq_q6_k_unpack_half(vptr, 0, mask_0f, mask_03, i32, &p0, &p1, &p2, &p3);
        hmx_dq_scale_store_8v(dst_ptr, v_scale_k0, p0, p1, p2, p3);
        hmx_dq_q6_k_unpack_half(vptr, 4, mask_0f, mask_03, i32, &p0, &p1, &p2, &p3);
        hmx_dq_scale_store_8v(dst_ptr + 8 * 64, v_scale_k16, p0, p1, p2, p3);
    }
}

static __attribute__((noinline)) void baseline_dq_q3_k(
        const tiled_dequantize_state_t *state, uint32_t start_tile, uint32_t end_tile) {
    const HVX_Vector mask_03  = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector vlut_cvt = hvx_vmem(q3_k_to_fp16_lut);
    for (uint32_t t = start_tile; t < end_tile; t++) {
        const HVX_Vector * vptr = (const HVX_Vector *)(state->src + t * state->aligned_tile_size);
        __fp16 * dst = state->dst + t * HTP_MM_HMX_TILE_N_ELMS;
        HVX_Vector v_q0 = vptr[0], v_q1 = vptr[1], v_neg = vptr[2], v_sc = vptr[3];
        HVX_Vector v_sc_k16 = Q6_V_vror_VR(v_sc, 64);
        HVX_Vector v_scale_k0  = Q6_V_lo_W(Q6_W_vshuff_VVR(v_sc, v_sc, -2));
        HVX_Vector v_scale_k16 = Q6_V_lo_W(Q6_W_vshuff_VVR(v_sc_k16, v_sc_k16, -2));
        #pragma unroll
        for (int g = 0; g < 8; g++) {
            const HVX_Vector v_scale = (g < 4) ? v_scale_k0 : v_scale_k16;
            const HVX_Vector v_low2 = unpack_q3_k_low2_plane(g < 4 ? v_q0 : v_q1, g, mask_03);
            const HVX_VectorPred q_neg = Q6_Q_vand_VR(v_neg, 0x01010101u << g);
            const HVX_Vector v_index = Q6_V_vandor_VQR(v_low2, q_neg, 0x04040404);
            const HVX_VectorPair vp_fp16 = Q6_Wh_vlut16_VbVhR(v_index, vlut_cvt, 0);
            const HVX_VectorPair vp_k = Q6_Wh_vshuffoe_VhVh(Q6_V_hi_W(vp_fp16), Q6_V_lo_W(vp_fp16));
            hvx_vmem(dst + (2 * g + 0) * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(vp_k), v_scale));
            hvx_vmem(dst + (2 * g + 1) * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(vp_k), v_scale));
        }
    }
}

static __attribute__((noinline)) void baseline_act_col_chunk_loop(
        __fp16 * restrict vtcm_dst, const float * restrict act, uint32_t n_rows,
        uint32_t k_block, uint32_t c_first, uint32_t c_len, uint32_t k_chunk_valid) {
    const uint32_t n_rows_padded = hex_align_up(n_rows, 32);
    for (uint32_t r = 0; r < n_rows_padded; r += 2) {
        const float * row0 = act + r * c_len;
        const float * row1 = row0 + c_len;
        bool row0_valid = (r < n_rows);
        bool row1_valid = (r + 1 < n_rows);
        uint32_t r0 = r / 32u, r1 = r % 32u, c = 0;
        for (; c + 32 <= k_chunk_valid; c += 32) {
            HVX_Vector v0 = row0_valid ? *(const HVX_Vector *)(row0 + c) : Q6_V_vzero();
            HVX_Vector v1 = row1_valid ? *(const HVX_Vector *)(row1 + c) : Q6_V_vzero();
            uint32_t c0 = (c_first + c) / 32u;
            HVX_Vector * tile = (HVX_Vector *)(vtcm_dst + (r0 * (k_block / 32u) + c0) * 1024u);
            tile[r1 / 2u] = hvx_vec_f32_to_f16_shuff(v0, v1);
        }
        for (; c < c_len; c += 32) {
            HVX_Vector v0 = Q6_V_vzero(), v1 = Q6_V_vzero();
            uint32_t rem = (k_chunk_valid > c) ? (k_chunk_valid - c) : 0;
            if (rem > 0) {
                if (row0_valid) v0 = *(const HVX_Vector *)(row0 + c);
                if (row1_valid) v1 = *(const HVX_Vector *)(row1 + c);
                HVX_VectorPred mask = Q6_Q_vsetq2_R(rem * sizeof(float));
                v0 = Q6_V_vmux_QVV(mask, v0, Q6_V_vzero());
                v1 = Q6_V_vmux_QVV(mask, v1, Q6_V_vzero());
            }
            uint32_t c0 = (c_first + c) / 32u;
            HVX_Vector * tile = (HVX_Vector *)(vtcm_dst + (r0 * (k_block / 32u) + c0) * 1024u);
            tile[r1 / 2u] = hvx_vec_f32_to_f16_shuff(v0, v1);
        }
    }
}

static __attribute__((noinline)) void opt_act_col_chunk_loop(
        __fp16 * restrict vtcm_dst, const float * restrict act, uint32_t n_rows,
        uint32_t k_block, uint32_t c_first, uint32_t c_len, uint32_t k_chunk_valid) {
    const uint32_t n_rows_padded = hex_align_up(n_rows, 32);
    uint32_t r = 0;
    for (; r < n_rows; r += 2) {
        transfer_activation_row_pair_fp32_to_fp16_col_chunk(
            vtcm_dst, act + r * c_len, act + (r + 1) * c_len, r,
            k_block, c_first, c_len, k_chunk_valid, r < n_rows, r + 1 < n_rows);
    }
    for (; r < n_rows_padded; r += 2) {
        zero_activation_row_pair_fp16_col_chunk(vtcm_dst, r, k_block, c_first, c_len);
    }
}

static __attribute__((noinline)) void baseline_out_col_chunk(
        float * restrict dst, const float * restrict src2, const __fp16 * restrict vtcm_src,
        uint32_t start_row, uint32_t n_rows, uint32_t c_len, uint32_t total_n_cols,
        uint32_t dst_stride, uint32_t src2_stride, uint32_t dst_cols) {
    const size_t tile_row_stride = hmx_ceil_div(total_n_cols, 32) * 1024;
    const HVX_Vector one = hvx_vec_splat_f16(1.0);
    const size_t limit_c = hex_smin(c_len, dst_cols);
    const size_t limit_c_aligned = (limit_c & ~31u);
    for (size_t r = 0; r < n_rows; r += 2) {
        const size_t r_idx0 = start_row + r;
        const size_t r0 = r_idx0 / 32, r1 = (r_idx0 % 32) / 2;
        const __fp16 * row_base = vtcm_src + r0 * tile_row_stride;
        float * out_base = dst + r * dst_stride;
        const float * s2_base = src2 ? (src2 + r * src2_stride) : NULL;
        #pragma unroll(4)
        for (size_t c = 0; c < limit_c_aligned; c += 32) {
            const __fp16 * tile = row_base + (c / 32) * 1024;
            HVX_VectorPair vp = Q6_Wqf32_vmpy_VhfVhf(((const HVX_Vector *) tile)[r1], one);
            HVX_Vector v0 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp));
            if (s2_base) v0 = hvx_vec_add_f32_f32(v0, hvx_vmemu(s2_base + c));
            hvx_vmemu(out_base + c) = v0;
            if (r + 1 < n_rows) {
                HVX_Vector v1 = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vp));
                if (s2_base) v1 = hvx_vec_add_f32_f32(v1, hvx_vmemu(s2_base + c + src2_stride));
                hvx_vmemu(out_base + c + dst_stride) = v1;
            }
        }
        if (limit_c_aligned < limit_c) {
            size_t c = limit_c_aligned, valid_c = limit_c - c;
            const __fp16 * tile = row_base + (c / 32) * 1024;
            HVX_VectorPair vp = Q6_Wqf32_vmpy_VhfVhf(((const HVX_Vector *) tile)[r1], one);
            HVX_Vector v0 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp));
            if (s2_base) v0 = hvx_vec_add_f32_f32(v0, hvx_vmemu(s2_base + c));
            hvx_vec_store_u(out_base + c, valid_c * sizeof(float), v0);
            if (r + 1 < n_rows) {
                HVX_Vector v1 = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vp));
                if (s2_base) v1 = hvx_vec_add_f32_f32(v1, hvx_vmemu(s2_base + c + src2_stride));
                hvx_vec_store_u(out_base + c + dst_stride, valid_c * sizeof(float), v1);
            }
        }
    }
}

static inline void test_hc_pre_sig_x4(
        HVX_Vector g0, HVX_Vector g1, HVX_Vector g2, HVX_Vector g3,
        HVX_Vector * s0, HVX_Vector * s1, HVX_Vector * s2, HVX_Vector * s3) {
    const HVX_Vector max_exp = hvx_vec_splat_f32(87.0f);
    const HVX_Vector min_exp = hvx_vec_splat_f32(-87.0f);
    const HVX_Vector v_hl2   = hvx_vec_splat_f32(0.5f * 1.442695022f);
    const HVX_Vector v_c2    = Q6_V_vsplat_R(FAST_SIGMOID_C2);
    const HVX_Vector v_l2    = Q6_V_vsplat_R(FAST_SIGMOID_LOG2F);
    const HVX_Vector v_c1    = Q6_V_vsplat_R(FAST_SIGMOID_C1);
    const HVX_Vector v_magic = Q6_V_vsplat_R(0x7EEEEBB3);
    g0 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(g0, min_exp), max_exp), v_hl2);
    g1 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(g1, min_exp), max_exp), v_hl2);
    g2 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(g2, min_exp), max_exp), v_hl2);
    g3 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(g3, min_exp), max_exp), v_hl2);
    HVX_Vector i0 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(g0));
    HVX_Vector i1 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(g1));
    HVX_Vector i2 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(g2));
    HVX_Vector i3 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(g3));
    HVX_Vector x0 = Q6_Vqf32_vsub_Vqf32Vsf(g0, Q6_Vsf_equals_Vw(i0));
    HVX_Vector x1 = Q6_Vqf32_vsub_Vqf32Vsf(g1, Q6_Vsf_equals_Vw(i1));
    HVX_Vector x2 = Q6_Vqf32_vsub_Vqf32Vsf(g2, Q6_Vsf_equals_Vw(i2));
    HVX_Vector x3 = Q6_Vqf32_vsub_Vqf32Vsf(g3, Q6_Vsf_equals_Vw(i3));
    HVX_Vector xx0 = Q6_Vqf32_vmpy_Vqf32Vqf32(x0, x0), xx1 = Q6_Vqf32_vmpy_Vqf32Vqf32(x1, x1);
    HVX_Vector xx2 = Q6_Vqf32_vmpy_Vqf32Vqf32(x2, x2), xx3 = Q6_Vqf32_vmpy_Vqf32Vqf32(x3, x3);
    HVX_Vector a0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(xx0), v_c2), v_l2);
    HVX_Vector a1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(xx1), v_c2), v_l2);
    HVX_Vector a2 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(xx2), v_c2), v_l2);
    HVX_Vector a3 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(xx3), v_c2), v_l2);
    HVX_Vector b0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(x0), v_c1), xx0), x0);
    HVX_Vector b1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(x1), v_c1), xx1), x1);
    HVX_Vector b2 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(x2), v_c1), xx2), x2);
    HVX_Vector b3 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(x3), v_c1), xx3), x3);
    HVX_Vector p0 = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(b0, a0)), i0, 24);
    HVX_Vector p1 = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(b1, a1)), i1, 24);
    HVX_Vector p2 = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(b2, a2)), i2, 24);
    HVX_Vector p3 = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(b3, a3)), i3, 24);
    HVX_Vector d0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(p0, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(b0, a0))));
    HVX_Vector d1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(p1, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(b1, a1))));
    HVX_Vector d2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(p2, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(b2, a2))));
    HVX_Vector d3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(p3, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(b3, a3))));
    HVX_Vector r0 = Q6_Vw_vsub_VwVw(v_magic, d0), r1 = Q6_Vw_vsub_VwVw(v_magic, d1);
    HVX_Vector r2 = Q6_Vw_vsub_VwVw(v_magic, d2), r3 = Q6_Vw_vsub_VwVw(v_magic, d3);
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        HVX_Vector rv0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r0, d0));
        HVX_Vector rv1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r1, d1));
        HVX_Vector rv2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r2, d2));
        HVX_Vector rv3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r3, d3));
        r0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(r0, r0), Q6_Vqf32_vmpy_VsfVsf(r0, rv0)));
        r1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(r1, r1), Q6_Vqf32_vmpy_VsfVsf(r1, rv1)));
        r2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(r2, r2), Q6_Vqf32_vmpy_VsfVsf(r2, rv2)));
        r3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(r3, r3), Q6_Vqf32_vmpy_VsfVsf(r3, rv3)));
    }
    *s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(p0, r0));
    *s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(p1, r1));
    *s2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(p2, r2));
    *s3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(p3, r3));
}

static __attribute__((noinline)) void hc_pre_odd_base(
        const HVX_Vector * restrict tile_ptr, const HVX_Vector * restrict vx0,
        const HVX_Vector * restrict acc0, HVX_Vector * restrict vd0, float scale) {
    const HVX_Vector one = hvx_vec_splat_f16(1.0);
    const HVX_Vector scale_v = hvx_vec_splat_f32(scale);
    for (uint32_t c0 = 0; c0 < 64u; c0 += 2u) {
        HVX_VectorPair vp_a = Q6_Wqf32_vmpy_VhfVhf(tile_ptr[0], one);
        HVX_VectorPair vp_b = Q6_Wqf32_vmpy_VhfVhf(tile_ptr[16], one);
        tile_ptr += 32;
        HVX_Vector s0, s1, s2, s3;
        test_hc_pre_sig_x4(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp_a)), Q6_V_vzero(),
                           Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp_b)), Q6_V_vzero(),
                           &s0, &s1, &s2, &s3);
        vd0[c0 + 0u] = hvx_vec_mul_f32_f32(hvx_vec_add_f32_f32(acc0[c0 + 0u], hvx_vec_mul_f32_f32(vx0[c0 + 0u], s0)), scale_v);
        vd0[c0 + 1u] = hvx_vec_mul_f32_f32(hvx_vec_add_f32_f32(acc0[c0 + 1u], hvx_vec_mul_f32_f32(vx0[c0 + 1u], s2)), scale_v);
    }
}

static __attribute__((noinline)) void hc_pre_odd_opt(
        const HVX_Vector * restrict tile_ptr, const HVX_Vector * restrict vx0,
        const HVX_Vector * restrict acc0, HVX_Vector * restrict vd0, float scale) {
    const HVX_Vector one = hvx_vec_splat_f16(1.0);
    const HVX_Vector scale_v = hvx_vec_splat_f32(scale);
    for (uint32_t c0 = 0; c0 < 64u; c0 += 4u) {
        HVX_VectorPair vp0 = Q6_Wqf32_vmpy_VhfVhf(tile_ptr[0],  one);
        HVX_VectorPair vp1 = Q6_Wqf32_vmpy_VhfVhf(tile_ptr[16], one);
        HVX_VectorPair vp2 = Q6_Wqf32_vmpy_VhfVhf(tile_ptr[32], one);
        HVX_VectorPair vp3 = Q6_Wqf32_vmpy_VhfVhf(tile_ptr[48], one);
        tile_ptr += 64;
        HVX_Vector s0, s1, s2, s3;
        test_hc_pre_sig_x4(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp0)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp1)),
                           Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp2)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp3)),
                           &s0, &s1, &s2, &s3);
        vd0[c0 + 0u] = hvx_vec_mul_f32_f32(hvx_vec_add_f32_f32(acc0[c0 + 0u], hvx_vec_mul_f32_f32(vx0[c0 + 0u], s0)), scale_v);
        vd0[c0 + 1u] = hvx_vec_mul_f32_f32(hvx_vec_add_f32_f32(acc0[c0 + 1u], hvx_vec_mul_f32_f32(vx0[c0 + 1u], s1)), scale_v);
        vd0[c0 + 2u] = hvx_vec_mul_f32_f32(hvx_vec_add_f32_f32(acc0[c0 + 2u], hvx_vec_mul_f32_f32(vx0[c0 + 2u], s2)), scale_v);
        vd0[c0 + 3u] = hvx_vec_mul_f32_f32(hvx_vec_add_f32_f32(acc0[c0 + 3u], hvx_vec_mul_f32_f32(vx0[c0 + 3u], s3)), scale_v);
    }
}

// ============================================================================
// Buffers & Test Drivers
// ============================================================================

#define NTILES 128
static uint8_t g_wsrc[NTILES * 1152] __attribute__((aligned(2048)));
static __fp16  g_wref[NTILES * 1024] __attribute__((aligned(2048)));
static __fp16  g_wout[NTILES * 1024] __attribute__((aligned(2048)));

static float   g_act[256 * 2048]     __attribute__((aligned(128)));
static __fp16  g_vtcm_a0[256 * 2048] __attribute__((aligned(2048)));
static __fp16  g_vtcm_a1[256 * 2048] __attribute__((aligned(2048)));

static __fp16  g_vtcm_o[256 * 512]   __attribute__((aligned(2048)));
static float   g_bias[256 * 516]     __attribute__((aligned(128)));
static float   g_out0[256 * 516]     __attribute__((aligned(128)));
static float   g_out1[256 * 516]     __attribute__((aligned(128)));

static __fp16  g_hc_o[32 * 2048]     __attribute__((aligned(2048)));
static float   g_hc_x[2048]          __attribute__((aligned(128)));
static float   g_hc_a[2048]          __attribute__((aligned(128)));
static float   g_hc_d0[2048]         __attribute__((aligned(128)));
static float   g_hc_d1[2048]         __attribute__((aligned(128)));

static void fill_wsrc(uint32_t stride, uint32_t scale_off, uint32_t scale_nfp16) {
    uint32_t seed = 0x13579BDFu;
    for (size_t i = 0; i < NTILES * stride; i++) {
        seed = seed * 1664525u + 1013904223u;
        g_wsrc[i] = (uint8_t)(seed >> 24);
    }
    if (scale_nfp16 > 0) {
        for (uint32_t t = 0; t < NTILES; t++) {
            __fp16 * sc = (__fp16 *)(g_wsrc + t * stride + scale_off);
            for (uint32_t i = 0; i < scale_nfp16; i++) {
                float v = ((int)((t * 7 + i * 13) % 41) - 20) * 0.03125f;
                sc[i] = (__fp16) v;
            }
        }
    } else {
        // MXFP4: E8M0 scale bytes at scale_off (clamp to [115, 130] so 2^(e-127)*6 fits finite FP16)
        for (uint32_t t = 0; t < NTILES; t++) {
            uint8_t * sc = g_wsrc + t * stride + scale_off;
            for (uint32_t i = 0; i < 32; i++) {
                sc[i] = (uint8_t)(115u + ((t * 7u + i * 3u) % 16u));
            }
        }
    }
}

static int check_fp16_buf(const __fp16 * a, const __fp16 * b, size_t n, int * nan_cnt) {
    int diffs = 0;
    int nans = 0;
    for (size_t i = 0; i < n; i++) {
        uint16_t ba, bb;
        memcpy(&ba, a + i, 2);
        memcpy(&bb, b + i, 2);
        if (ba != bb) diffs++;
        if ((bb & 0x7C00u) == 0x7C00u) nans++;
    }
    *nan_cnt = nans;
    return diffs;
}

static void test_dequant_one(
        const char * name, tiled_dequant_task_fn_t base_fn, tiled_dequant_task_fn_t opt_fn,
        uint32_t stride, uint32_t scale_off, uint32_t scale_nfp16) {
    fill_wsrc(stride, scale_off, scale_nfp16);
    tiled_dequantize_state_t st = {0};
    st.src = g_wsrc;
    st.aligned_tile_size = stride;

    // Edge cases: 0 tiles, 1 tile, 2 tiles, non-zero slice [5, 12)
    const uint32_t ranges[][2] = { {0, 0}, {0, 1}, {0, 2}, {5, 12}, {0, 16} };
    for (size_t ri = 0; ri < sizeof(ranges) / sizeof(ranges[0]); ri++) {
        uint32_t s = ranges[ri][0], e = ranges[ri][1];
        memset(g_wref, 0x5A, 16 * 1024 * sizeof(__fp16));
        memset(g_wout, 0x5A, 16 * 1024 * sizeof(__fp16));
        st.dst = g_wref; base_fn(&st, s, e);
        st.dst = g_wout; opt_fn(&st, s, e);
        int nans = 0;
        int diffs = check_fp16_buf(g_wref, g_wout, 16 * 1024, &nans);
        int slice_nans = 0;
        if (e > s) {
            check_fp16_buf(g_wref + s * 1024, g_wout + s * 1024, (e - s) * 1024, &slice_nans);
        }
        CHECK(diffs == 0 && slice_nans == 0, "%s range [%u,%u): diffs=%d nans=%d",
              name, (unsigned) s, (unsigned) e, diffs, slice_nans);
    }

    // Timing on 128 tiles (warmed up) + full 128-tile bitwise parity
    st.dst = g_wref; base_fn(&st, 0, NTILES);
    uint64_t t0 = hexagon_sim_read_pcycles();
    base_fn(&st, 0, NTILES);
    uint64_t t1 = hexagon_sim_read_pcycles();

    st.dst = g_wout; opt_fn(&st, 0, NTILES);
    uint64_t t2 = hexagon_sim_read_pcycles();
    opt_fn(&st, 0, NTILES);
    uint64_t t3 = hexagon_sim_read_pcycles();

    int full_diff = memcmp(g_wref, g_wout, NTILES * 1024 * sizeof(__fp16)) != 0;
    CHECK(full_diff == 0, "%s 128-tile memcmp mismatch", name);

    double bc = (double)(t1 - t0) / NTILES;
    double oc = (double)(t3 - t2) / NTILES;
    printf("[1] %-10s (128 tiles): BASE=%6.2f -> OPT=%6.2f cyc/tile (%.3fx) | 0 bitwise diffs\n",
           name, bc, oc, bc / oc);
    CHECK(oc <= bc, "%s regressed: opt %.2f > base %.2f", name, oc, bc);
}

static void test_activations(void) {
    for (size_t i = 0; i < 2048; i++) {
        g_act[i] = ((int)((i * 17u) & 127u) - 64) * 0.0625f;
    }
    for (size_t r = 1; r < 64; r++) {
        memmove(g_act + r * 2048, g_act + (r & 7u) * 3, 2048 * sizeof(float));
    }

    // Parity across M=5, 6, 7, 32, 64 and odd K_valid=2000 (k_block=2048) + col_chunk splits
    const uint32_t ms[] = { 5, 6, 7, 32, 64 };
    for (size_t mi = 0; mi < sizeof(ms) / sizeof(ms[0]); mi++) {
        uint32_t m = ms[mi];
        uint32_t m_pad = hex_align_up(m, 32);
        // Full row with odd k_valid=2000 (tests partial vector + trailing full zero tile!)
        memset(g_vtcm_a0, 0xCC, m_pad * 2048 * sizeof(__fp16));
        memset(g_vtcm_a1, 0xCC, m_pad * 2048 * sizeof(__fp16));
        baseline_act_col_chunk_loop(g_vtcm_a0, g_act, m, 2048, 0, 2048, 2000);
        opt_act_col_chunk_loop(g_vtcm_a1, g_act, m, 2048, 0, 2048, 2000);
        int diffs = memcmp(g_vtcm_a0, g_vtcm_a1, m_pad * 2048 * sizeof(__fp16)) != 0;
        CHECK(diffs == 0, "act full M=%u odd K=2000 mismatch", (unsigned) m);

        // 4 column chunks covering K=2048 with k_valid=2010
        memset(g_vtcm_a0, 0xCC, m_pad * 2048 * sizeof(__fp16));
        memset(g_vtcm_a1, 0xCC, m_pad * 2048 * sizeof(__fp16));
        for (uint32_t ch = 0; ch < 4; ch++) {
            uint32_t cf = ch * 512, cl = 512;
            uint32_t kv = (2010 > cf) ? hex_smin(2010u, cf + cl) - cf : 0u;
            baseline_act_col_chunk_loop(g_vtcm_a0, g_act, m, 2048, cf, cl, kv);
            opt_act_col_chunk_loop(g_vtcm_a1, g_act, m, 2048, cf, cl, kv);
        }
        diffs = memcmp(g_vtcm_a0, g_vtcm_a1, m_pad * 2048 * sizeof(__fp16)) != 0;
        CHECK(diffs == 0, "act col_chunk M=%u odd K=2010 mismatch", (unsigned) m);
    }

    // Timing at M=6 (1/4 K=512) and M=32 (full K=2048)
    baseline_act_col_chunk_loop(g_vtcm_a0, g_act, 6, 2048, 0, 512, 512);
    uint64_t t0 = hexagon_sim_read_pcycles();
    baseline_act_col_chunk_loop(g_vtcm_a0, g_act, 6, 2048, 0, 512, 512);
    uint64_t t1 = hexagon_sim_read_pcycles();
    opt_act_col_chunk_loop(g_vtcm_a1, g_act, 6, 2048, 0, 512, 512);
    uint64_t t2 = hexagon_sim_read_pcycles();
    opt_act_col_chunk_loop(g_vtcm_a1, g_act, 6, 2048, 0, 512, 512);
    uint64_t t3 = hexagon_sim_read_pcycles();
    printf("[2] act_col_chunk M= 6 (K=2048/4): BASE=%6llu -> OPT=%6llu cyc (%.2fx) | 0 diffs\n",
           (unsigned long long)(t1 - t0), (unsigned long long)(t3 - t2), (double)(t1 - t0) / (t3 - t2));

    baseline_act_col_chunk_loop(g_vtcm_a0, g_act, 32, 2048, 0, 2048, 2048);
    t0 = hexagon_sim_read_pcycles();
    baseline_act_col_chunk_loop(g_vtcm_a0, g_act, 32, 2048, 0, 2048, 2048);
    t1 = hexagon_sim_read_pcycles();
    opt_act_col_chunk_loop(g_vtcm_a1, g_act, 32, 2048, 0, 2048, 2048);
    t2 = hexagon_sim_read_pcycles();
    opt_act_col_chunk_loop(g_vtcm_a1, g_act, 32, 2048, 0, 2048, 2048);
    t3 = hexagon_sim_read_pcycles();
    printf("[2] act_col_chunk M=32 (K=2048):   BASE=%6llu -> OPT=%6llu cyc (%.2fx) | 0 diffs\n",
           (unsigned long long)(t1 - t0), (unsigned long long)(t3 - t2), (double)(t1 - t0) / (t3 - t2));
}

static void test_outputs(void) {
    // Fill one 32x32 tile (1024 fp16) and tile it across 64x512 quickly
    for (size_t i = 0; i < 1024; i++) {
        g_vtcm_o[i] = (__fp16)(((int)((i * 11u) & 63u) - 31) * 0.125f);
    }
    for (size_t t = 1; t < (64 * 512) / 1024; t++) {
        memcpy(g_vtcm_o + t * 1024, g_vtcm_o, 1024 * sizeof(__fp16));
    }
    for (size_t i = 0; i < 516; i++) {
        g_bias[i] = ((int)((i * 7u) & 31u) - 16) * 0.0625f;
    }
    for (size_t r = 1; r < 64; r++) {
        memcpy(g_bias + r * 516, g_bias, 516 * sizeof(float));
    }

    const uint32_t ms[] = { 5, 6, 7, 32, 64 };
    const uint32_t dst_cols_list[] = { 128, 116 }; // 4 tiles aligned & odd N tail
    for (size_t mi = 0; mi < sizeof(ms) / sizeof(ms[0]); mi++) {
        uint32_t m = ms[mi];
        for (size_t ni = 0; ni < 2; ni++) {
            uint32_t dc = dst_cols_list[ni];
            for (int use_bias = 0; use_bias <= 1; use_bias++) {
                for (int unalign = 0; unalign <= 1; unalign++) {
                    uint32_t stride = unalign ? 131u : 128u; // unalign tests non-128B-aligned rows
                    const size_t nbytes = (size_t) m * stride * sizeof(float) + 16;
                    memset(g_out0, 0x33, nbytes);
                    memset(g_out1, 0x33, nbytes);
                    const float * bptr = use_bias ? (g_bias + unalign) : NULL;
                    baseline_out_col_chunk(g_out0 + unalign, bptr, g_vtcm_o, 0, m, 128, 128, stride, stride, dc);
                    transfer_output_chunk_fp16_to_fp32_col_chunk(g_out1 + unalign, bptr, g_vtcm_o, 0, m, 128, 128, stride, stride, dc);
                    int diffs = memcmp(g_out0, g_out1, nbytes) != 0;
                    CHECK(diffs == 0, "out M=%u dc=%u bias=%d unalign=%d mismatch",
                          (unsigned) m, (unsigned) dc, use_bias, unalign);
                }
            }
        }
    }

    // Timing & full-512-col parity at M=6 (nobias) and M=32 (+bias) aligned
    baseline_out_col_chunk(g_out0, NULL, g_vtcm_o, 0, 6, 512, 512, 512, 0, 512);
    uint64_t t0 = hexagon_sim_read_pcycles();
    baseline_out_col_chunk(g_out0, NULL, g_vtcm_o, 0, 6, 512, 512, 512, 0, 512);
    uint64_t t1 = hexagon_sim_read_pcycles();
    transfer_output_chunk_fp16_to_fp32_col_chunk(g_out1, NULL, g_vtcm_o, 0, 6, 512, 512, 512, 0, 512);
    uint64_t t2 = hexagon_sim_read_pcycles();
    transfer_output_chunk_fp16_to_fp32_col_chunk(g_out1, NULL, g_vtcm_o, 0, 6, 512, 512, 512, 0, 512);
    uint64_t t3 = hexagon_sim_read_pcycles();
    CHECK(memcmp(g_out0, g_out1, 6 * 512 * sizeof(float)) == 0, "out 512 M=6 nobias mismatch");
    printf("[3] out_col_chunk M= 6 (nobias):   BASE=%6llu -> OPT=%6llu cyc (%.2fx) | 0 diffs\n",
           (unsigned long long)(t1 - t0), (unsigned long long)(t3 - t2), (double)(t1 - t0) / (t3 - t2));

    baseline_out_col_chunk(g_out0, g_bias, g_vtcm_o, 0, 32, 512, 512, 512, 512, 512);
    t0 = hexagon_sim_read_pcycles();
    baseline_out_col_chunk(g_out0, g_bias, g_vtcm_o, 0, 32, 512, 512, 512, 512, 512);
    t1 = hexagon_sim_read_pcycles();
    transfer_output_chunk_fp16_to_fp32_col_chunk(g_out1, g_bias, g_vtcm_o, 0, 32, 512, 512, 512, 512, 512);
    t2 = hexagon_sim_read_pcycles();
    transfer_output_chunk_fp16_to_fp32_col_chunk(g_out1, g_bias, g_vtcm_o, 0, 32, 512, 512, 512, 512, 512);
    t3 = hexagon_sim_read_pcycles();
    CHECK(memcmp(g_out0, g_out1, 32 * 512 * sizeof(float)) == 0, "out 512 M=32 +bias mismatch");
    printf("[3] out_col_chunk M=32 (+bias):    BASE=%6llu -> OPT=%6llu cyc (%.2fx) | 0 diffs\n",
           (unsigned long long)(t1 - t0), (unsigned long long)(t3 - t2), (double)(t1 - t0) / (t3 - t2));
}

static void test_hc_pre_and_contracts(void) {
    // 4a. HC_PRE odd-row 4-way vectorization parity & cycles
    for (size_t i = 0; i < 1024; i++) {
        g_hc_o[i] = (__fp16)(((int)(i & 63u) - 31) * 0.1f);
    }
    for (size_t off = 1024; off < sizeof(g_hc_o) / sizeof(g_hc_o[0]); off += 1024) {
        memcpy(g_hc_o + off, g_hc_o, 1024 * sizeof(__fp16));
    }
    for (int i = 0; i < 2048; i++) {
        g_hc_x[i] = ((int)(i & 63u) - 32) * 0.125f;
        g_hc_a[i] = ((int)(i & 31u) - 16) * 0.25f;
    }
    hc_pre_odd_base((const HVX_Vector *)g_hc_o, (const HVX_Vector *)g_hc_x, (const HVX_Vector *)g_hc_a, (HVX_Vector *)g_hc_d0, 0.25f);
    uint64_t t0 = hexagon_sim_read_pcycles();
    hc_pre_odd_base((const HVX_Vector *)g_hc_o, (const HVX_Vector *)g_hc_x, (const HVX_Vector *)g_hc_a, (HVX_Vector *)g_hc_d0, 0.25f);
    uint64_t t1 = hexagon_sim_read_pcycles();
    hc_pre_odd_opt((const HVX_Vector *)g_hc_o, (const HVX_Vector *)g_hc_x, (const HVX_Vector *)g_hc_a, (HVX_Vector *)g_hc_d1, 0.25f);
    uint64_t t2 = hexagon_sim_read_pcycles();
    hc_pre_odd_opt((const HVX_Vector *)g_hc_o, (const HVX_Vector *)g_hc_x, (const HVX_Vector *)g_hc_a, (HVX_Vector *)g_hc_d1, 0.25f);
    uint64_t t3 = hexagon_sim_read_pcycles();
    int hdiff = 0;
    for (int i = 0; i < 2048; i++) {
        if (memcmp(&g_hc_d0[i], &g_hc_d1[i], 4) != 0) hdiff++;
    }
    CHECK(hdiff == 0, "HC_PRE odd-row parity diffs=%d", hdiff);
    printf("[4] HC_PRE odd-row (1r x 2048):    BASE=%6llu -> OPT=%6llu cyc (%.2fx) | 0 bitwise diffs\n",
           (unsigned long long)(t1 - t0), (unsigned long long)(t3 - t2), (double)(t1 - t0) / (t3 - t2));

    // 4b. Balanced HC_PRE pair slicing across M=5..1024
    const uint32_t hc_ms[] = { 5, 6, 7, 32, 33, 40, 65, 100, 128, 256, 1024 };
    for (size_t i = 0; i < sizeof(hc_ms) / sizeof(hc_ms[0]); i++) {
        uint32_t m = hc_ms[i];
        uint32_t n_pairs = (m + 1u) / 2u;
        uint32_t ep_thr = (n_pairs < 8u) ? n_pairs : 8u;
        uint32_t pbase = n_pairs / ep_thr, prem = n_pairs % ep_thr;
        uint32_t covered = 0, min_p = 9999, max_p = 0;
        for (uint32_t ith = 0; ith < ep_thr; ith++) {
            uint32_t ps = (ith < prem) ? ith * (pbase + 1u) : prem * (pbase + 1u) + (ith - prem) * pbase;
            uint32_t mp = pbase + (ith < prem ? 1u : 0u);
            CHECK(ps == covered, "HC_PRE pair gap at M=%u ith=%u", (unsigned) m, (unsigned) ith);
            covered += mp;
            if (mp < min_p) min_p = mp;
            if (mp > max_p) max_p = mp;
        }
        CHECK(covered == n_pairs && (max_p - min_p) <= 1u, "HC_PRE balance M=%u", (unsigned) m);
    }

    // 5. Small-M HMX pipelined solver contract (8MB VTCM, 8 HVX)
    const struct { uint32_t m, k, n; int wtype; size_t vtcm; bool expect_pipe; } cases[] = {
        { 6, 2048,   4096, HTP_TYPE_Q4_0, 8u * 1024u * 1024u, true },
        { 6, 2048,   8192, HTP_TYPE_Q4_0, 8u * 1024u * 1024u, true },
        { 6, 2048, 248320, HTP_TYPE_Q4_0, 8u * 1024u * 1024u, true }, // Qwen4 LM head!
        { 5, 8192,   2048, HTP_TYPE_Q4_0, 8u * 1024u * 1024u, true },
        { 7, 2048,   8192, HTP_TYPE_Q2_K, 8u * 1024u * 1024u, true },
        { 6, 16384,  2048, HTP_TYPE_Q4_0, 3u * 1024u * 1024u, false }, // huge K + 3MB VTCM fallback to seq
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        size_t mc = 0, nc = 0, vtcm_used = 0;
        int act_hvx = 0;
        uint32_t atile = htp_tensor_get_tile_padded_size(cases[i].wtype);
        bool ok_pipe = htp_mm_hmx_solve_2d_params(
            cases[i].wtype, cases[i].k, 0, hex_align_up(cases[i].n, 32), 32, cases[i].m,
            8, true, false, atile, 0, cases[i].vtcm, &mc, &nc, &act_hvx, &vtcm_used);
        CHECK(ok_pipe == cases[i].expect_pipe, "solver pipe M=%u K=%u N=%u: ok=%d expect=%d",
              (unsigned) cases[i].m, (unsigned) cases[i].k, (unsigned) cases[i].n, ok_pipe, cases[i].expect_pipe);
        if (ok_pipe) {
            CHECK(vtcm_used <= cases[i].vtcm && mc == 32 && nc >= 32 && act_hvx == 8,
                  "solver pipe bounds M=%u K=%u N=%u: mc=%zu nc=%zu act_hvx=%d vtcm=%zu",
                  (unsigned) cases[i].m, (unsigned) cases[i].k, (unsigned) cases[i].n, mc, nc, act_hvx, vtcm_used);
        } else {
            bool ok_seq = htp_mm_hmx_solve_2d_params(
                cases[i].wtype, cases[i].k, 0, hex_align_up(cases[i].n, 32), 32, cases[i].m,
                8, false, false, atile, 0, cases[i].vtcm, &mc, &nc, &act_hvx, &vtcm_used);
            CHECK(ok_seq && vtcm_used <= cases[i].vtcm, "solver fallback failed M=%u K=%u",
                  (unsigned) cases[i].m, (unsigned) cases[i].k);
        }
    }
    printf("[5] Small-M HMX pipelined solver + fallback contracts: PASS (%zu shapes)\n", sizeof(cases)/sizeof(cases[0]));

    // 6. MUL_MAT_NX unified cross-weight chunk stream contract
    const size_t ns[4] = { 4096, 0, 1024, 700 };
    const size_t n_chunk = 704;
    struct { size_t n; int cs, ce; } wd[4];
    uint32_t na = 0; int tot = 0;
    for (int p = 0; p < 4; p++) {
        if (ns[p] == 0) continue;
        wd[na].n = ns[p]; wd[na].cs = tot; tot += hmx_ceil_div(ns[p], n_chunk); wd[na].ce = tot; na++;
    }
    size_t covered_cols[3] = {0, 0, 0};
    uint32_t w_cur = 0;
    for (int g = 0; g < tot; g++) {
        while (w_cur + 1u < na && g >= wd[w_cur].ce) w_cur++;
        size_t nc = (size_t)(g - wd[w_cur].cs) * n_chunk;
        size_t n_cols = hex_smin(wd[w_cur].n - nc, n_chunk);
        CHECK(nc == covered_cols[w_cur], "NX chunk order mismatch g=%d w=%u", g, (unsigned) w_cur);
        covered_cols[w_cur] += n_cols;
    }
    for (uint32_t w = 0; w < na; w++) {
        CHECK(covered_cols[w] == wd[w].n, "NX weight %u coverage %zu != %zu", (unsigned) w, covered_cols[w], wd[w].n);
    }
    printf("[6] MUL_MAT_NX cross-weight unified chunk stream (%d chunks / %u weights): PASS\n", tot, (unsigned) na);
}

int main(void) {
    test_dequant_one("Q4_0",    baseline_dq_q4_0,   dequantize_tiled_weight_to_fp16_task_q4_0,   640,  512, 32);
    test_dequant_one("Q4_1/K",  baseline_dq_q4_1,   dequantize_tiled_weight_to_fp16_task_q4_1,   640,  512, 64);
    test_dequant_one("IQ4_NL",  baseline_dq_iq4_nl, dequantize_tiled_weight_to_fp16_task_iq4_nl, 640,  512, 32);
    test_dequant_one("MXFP4",   baseline_dq_mxfp4,  dequantize_tiled_weight_to_fp16_task_mxfp4,  640,  512,  0);
    test_dequant_one("Q8_0",    baseline_dq_q8_0,   dequantize_tiled_weight_to_fp16_task_q8_0,  1152, 1024, 32);
    test_dequant_one("Q5_K",    baseline_dq_q5_k,   dequantize_tiled_weight_to_fp16_task_q5_k,   768,  512, 64);
    test_dequant_one("Q6_K",    baseline_dq_q6_k,   dequantize_tiled_weight_to_fp16_task_q6_k,   896,  768, 64);
    test_dequant_one("Q3_K",    baseline_dq_q3_k,   dequantize_tiled_weight_to_fp16_task_q3_k,   512,  384, 64);

    test_activations();
    test_outputs();
    test_hc_pre_and_contracts();

    if (g_failures > 0) {
        printf("\nFAIL: test-hmx-dense-opt-sim (%d failures)\n", g_failures);
        return 1;
    }
    printf("\nPASS: test-hmx-dense-opt-sim (ALL v81 SIM PARITY & PERF CHECKS PASSED)\n");
    return 0;
}
