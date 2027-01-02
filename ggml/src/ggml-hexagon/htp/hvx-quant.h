#ifndef HVX_QUANT_H
#define HVX_QUANT_H

#include <math.h>
#include <stdint.h>
#include <string.h>

#include "htp-tensor.h"
#include "hvx-arith.h"
#include "hvx-base.h"
#include "hvx-reduce.h"
#include "hvx-repl.h"
#include "hvx-utils.h"

#ifndef GGML_COMMON_DECL_C
#define GGML_COMMON_DECL_C
#endif
#include "ggml-common.h"
#include "ggml-impl.h"

// Keep out-of-line so outer DMA / per-head loops (set_rows_thread_dma_q8_0_*, rope_set_rows_quant_q8_0)
// do not hoist HVX mask vectors across DMA calls and spill them to the stack.
static __attribute__((noinline, unused)) void hvx_quantize_row_q8_0_f32(
        void * restrict dst_ptr, const float * restrict src_ptr, int n) {
    const int nb = n / QK8_0;
    block_q8_0 * dst = (block_q8_0 *) dst_ptr;
    const HVX_Vector zero         = Q6_V_vzero();
    const HVX_Vector v_inv127_sf  = hvx_vec_splat_f32(1.0f / 127.0f);
    const HVX_Vector nan_inf_mask = Q6_V_vsplat_R(0x7f800000);
    // For >=v79, Q6_Vsf_vadd_VsfVsf performs IEEE-754 round-to-nearest-even directly with 1.5*2^23 (ULP=1.0).
    // For <v79, Q6_Vqf32_vadd_Vqf32Vsf sets a sticky LSB on large exponent diffs, so we add 192K (1.5*2^17,
    // 6 fractional bits, keeping the sticky LSB at 1/64 << 0.5) and round via Q15 vmpy(1<<9):<<1:rnd:sat.
#if __HVX_ARCH__ >= 79
    const HVX_Vector v_magic_sf   = Q6_V_vsplat_R(0x4B400000);
#else
    const HVX_Vector v_magic_sf   = Q6_V_vsplat_R(0x48400000);
    const HVX_Vector v_rnd_q6     = Q6_Vh_vsplat_R(1 << 9);
#endif

    // Loop-invariant byte masks for the 4 FP16 scale slots (bytes 0..1, 34..35, 68..69, 102..103)
    // in a packed 128-byte chunk of 4 x 34-byte block_q8_0 structs.
    // Stored as normal V-registers (not Q-predicates) so the 4 Q-registers stay spill-free.
    // Note: vd4_hf has period 8 bytes ([d0, d1, d2, d3] x 16), and 34 == 2 (mod 8),
    // so d0, d1, d2, d3 already sit at offsets 0, 34, 68, 102 in vd4_hf.
    HVX_Vector v_d_mask  = zero;
    HVX_Vector v_lo68_qs = zero;
    HVX_Vector v_hi68_qs = zero;
    if (nb >= 4) {
        // 0xFF at bytes [0..1], rotated to [34..35], [68..69], [102..103] using a single Q-predicate.
        const HVX_Vector all_ones = Q6_V_vsplat_R(-1);
        const HVX_Vector v_m2     = Q6_V_vmux_QVV(Q6_Q_vsetq_R(2), all_ones, zero);
        v_d_mask = Q6_V_vor_VV(
            Q6_V_vor_VV(v_m2, Q6_V_vror_VR(v_m2, 128 - 34)),
            Q6_V_vor_VV(Q6_V_vror_VR(v_m2, 128 - 68), Q6_V_vror_VR(v_m2, 128 - 102)));
        const HVX_Vector v_qs_mask = Q6_V_vnot_V(v_d_mask);
        const HVX_Vector v_lo68    = Q6_V_vmux_QVV(Q6_Q_vsetq_R(68), all_ones, zero);
        v_lo68_qs = Q6_V_vand_VV(v_qs_mask, v_lo68);
        v_hi68_qs = Q6_V_vand_VV(v_qs_mask, Q6_V_vnot_V(v_lo68));
    }

    int i = 0;
    for (; i + 3 < nb; i += 4) {
        const HVX_Vector * vx = (const HVX_Vector *) (src_ptr + i * QK8_0);
        const HVX_Vector   x0 = vx[0];
        const HVX_Vector   x1 = vx[1];
        const HVX_Vector   x2 = vx[2];
        const HVX_Vector   x3 = vx[3];

        // 4-way parallel abs-max reduction (12 ops vs 40 ops) + single FP32 reciprocal for all 4 blocks.
        HVX_Vector_x4 vabs4 = { .v = {
            hvx_vec_abs_f32(x0), hvx_vec_abs_f32(x1),
            hvx_vec_abs_f32(x2), hvx_vec_abs_f32(x3),
        } };
        HVX_Vector vmax4_sf = hvx_vec_reduce_max_f32x4(vabs4);
        HVX_Vector vd4_qf   = Q6_Vqf32_vmpy_VsfVsf(vmax4_sf, v_inv127_sf);
        HVX_Vector vd4_sf   = Q6_Vsf_equals_Vqf32(vd4_qf);
        HVX_Vector vd4_hf   = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(vd4_qf, vd4_qf)));

        // Clamp tiny subnormal scales (< 2^-100, whose fp16 d is already 0) to 0.0f before reciprocal
        // so hvx_vec_inverse_f32_guard cleanly maps both zero and subnormals to 0.0f.
        vd4_sf = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R(0x0D800000), vd4_sf), zero, vd4_sf);
        HVX_Vector vd4_inv_sf = hvx_vec_inverse_f32_guard(vd4_sf, nan_inf_mask);

        // Broadcast [inv0, inv1, inv2, inv3] x 8 into 4 full FP32 vectors purely in HVX (3 vdeal ops).
        HVX_VectorPair p0   = Q6_W_vdeal_VVR(vd4_inv_sf, vd4_inv_sf, -4);
        HVX_VectorPair p02  = Q6_W_vdeal_VVR(Q6_V_lo_W(p0), Q6_V_lo_W(p0), -4);
        HVX_VectorPair p13  = Q6_W_vdeal_VVR(Q6_V_hi_W(p0), Q6_V_hi_W(p0), -4);
        HVX_Vector     inv0 = Q6_V_lo_W(p02);
        HVX_Vector     inv2 = Q6_V_hi_W(p02);
        HVX_Vector     inv1 = Q6_V_lo_W(p13);
        HVX_Vector     inv3 = Q6_V_hi_W(p13);

#if __HVX_ARCH__ >= 79
        HVX_Vector r0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x0, inv0), v_magic_sf);
        HVX_Vector r1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x1, inv1), v_magic_sf);
        HVX_Vector r2 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x2, inv2), v_magic_sf);
        HVX_Vector r3 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x3, inv3), v_magic_sf);
#else
        HVX_Vector r0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(x0, inv0), v_magic_sf));
        HVX_Vector r1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(x1, inv1), v_magic_sf));
        HVX_Vector r2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(x2, inv2), v_magic_sf));
        HVX_Vector r3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(x3, inv3), v_magic_sf));
#endif
        HVX_Vector i0 = Q6_Vw_vsub_VwVw(r0, v_magic_sf);
        HVX_Vector i1 = Q6_Vw_vsub_VwVw(r1, v_magic_sf);
        HVX_Vector i2 = Q6_Vw_vsub_VwVw(r2, v_magic_sf);
        HVX_Vector i3 = Q6_Vw_vsub_VwVw(r3, v_magic_sf);

        HVX_Vector vx01_i16 = Q6_Vh_vpack_VwVw_sat(i1, i0);
        HVX_Vector vx23_i16 = Q6_Vh_vpack_VwVw_sat(i3, i2);
#if __HVX_ARCH__ < 79
        vx01_i16 = Q6_Vh_vmpy_VhVh_s1_rnd_sat(vx01_i16, v_rnd_q6);
        vx23_i16 = Q6_Vh_vmpy_VhVh_s1_rnd_sat(vx23_i16, v_rnd_q6);
#endif
        HVX_Vector vx_i8    = Q6_Vb_vpack_VhVh_sat(vx23_i16, vx01_i16);

        // Pack 4 x 34-byte block_q8_0 (136 B) into one 128 B vector + 8 B tail (v_qs3[0..7]),
        // replacing 8 hvx_vec_store_u calls (16 unaligned 128 B stores) with 1 vmemu + 1 8 B store.
        HVX_Vector v_qs0  = Q6_V_vror_VR(vx_i8, 126);  // qs0 at [2..33]
        HVX_Vector v_qs1  = Q6_V_vror_VR(vx_i8, 124);  // qs1 at [36..67]
        HVX_Vector v_qs2  = Q6_V_vror_VR(vx_i8, 122);  // qs2 at [70..101]
        HVX_Vector v_qs3  = Q6_V_vror_VR(vx_i8, 120);  // qs3[0..23] at [104..127], qs3[24..31] at [0..7]

        HVX_Vector q01    = Q6_V_vmux_QVV(Q6_Q_vsetq_R(34),  v_qs0, v_qs1);
        HVX_Vector q23    = Q6_V_vmux_QVV(Q6_Q_vsetq_R(102), v_qs2, v_qs3);
        HVX_Vector qs_all = Q6_V_vor_VV(Q6_V_vand_VV(q01, v_lo68_qs), Q6_V_vand_VV(q23, v_hi68_qs));
        HVX_Vector out_lo = Q6_V_vor_VV(Q6_V_vand_VV(vd4_hf, v_d_mask), qs_all);

        uint8_t * out_p = (uint8_t *) &dst[i + 0];
        *(HVX_UVector *) out_p = out_lo;
        hvx_vec_store_u(out_p + 128, 8, v_qs3);
    }

    for (; i < nb; i++) {
        const float * block_src = src_ptr + i * QK8_0;
        HVX_Vector vx = *(const HVX_UVector *) block_src;
        HVX_Vector v_abs = hvx_vec_abs_f32(vx);
        HVX_Vector v_max = hvx_vec_reduce_max_f32(v_abs);
        float amax = hvx_vec_get_f32(v_max);

        const float d = amax / 127.0f;
        const float id = d ? (1.0f / d) : 0.0f;
        dst[i].d = GGML_FP32_TO_FP16(d);

        HVX_Vector vid = hvx_vec_splat_f32(id);
        HVX_Vector v_scaled = hvx_vec_mul_f32_f32(vx, vid);
        HVX_Vector v_scaled_qf = Q6_Vqf32_vsub_VsfVsf(v_scaled, zero);
        HVX_Vector v_scaled_hf = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(zero, v_scaled_qf)));
        HVX_Vector v_i16 = hvx_vec_i16_from_hf_rnd_sat(v_scaled_hf);
        HVX_Vector v_i8  = Q6_Vb_vpack_VhVh_sat(zero, v_i16);

        hvx_vec_store_u(dst[i].qs, 32, v_i8);
    }
}

// Keep out-of-line so outer DMA / per-head loops (set_rows_thread_dma_q4_0_*, rope_set_rows_quant_q4_0,
// cpy_thread_q4_0_f32_sameshape) do not hoist HVX mask vectors across DMA calls and spill to stack.
static __attribute__((noinline, unused)) void hvx_quantize_row_q4_0_f32(
        void * restrict dst_ptr, const float * restrict src_ptr, int n) {
    const int nb = n / QK4_0;
    block_q4_0 * dst = (block_q4_0 *) dst_ptr;
    const HVX_Vector zero         = Q6_V_vzero();
    const HVX_Vector v_sign_mask  = Q6_V_vsplat_R((int32_t) 0x80000000u);
    const HVX_Vector v_inv8_sf    = hvx_vec_splat_f32(0.125f);
    const HVX_Vector nan_inf_mask = Q6_V_vsplat_R(0x7f800000);
    const HVX_Vector v_eight_h    = Q6_Vh_vsplat_R(8);
    const HVX_Vector v_15_b       = Q6_Vb_vsplat_R(15);
#if __HVX_ARCH__ >= 79
    const HVX_Vector v_magic_sf   = Q6_V_vsplat_R(0x4B400000);
#else
    const HVX_Vector v_magic_sf   = Q6_V_vsplat_R(0x48400000);
    const HVX_Vector v_rnd_q6     = Q6_Vh_vsplat_R(1 << 9);
#endif

    // Loop-invariant byte masks for the 4 FP16 scale slots (bytes 0..1, 18..19, 36..37, 54..55)
    // in a packed 72-byte chunk of 4 x 18-byte block_q4_0 structs.
    // Note: vd4_hf has period 8 bytes ([d0, d1, d2, d3] x 16), and 18 == 2 (mod 8),
    // so d0, d1, d2, d3 already sit at offsets 0, 18, 36, 54 in vd4_hf.
    HVX_Vector v_d_mask  = zero;
    HVX_Vector v_lo36_qs = zero;
    HVX_Vector v_hi36_qs = zero;
    if (nb >= 4) {
        const HVX_Vector all_ones  = Q6_V_vsplat_R(-1);
        const HVX_Vector v_m2      = Q6_V_vmux_QVV(Q6_Q_vsetq_R(2), all_ones, zero);
        v_d_mask = Q6_V_vor_VV(
            Q6_V_vor_VV(v_m2, Q6_V_vror_VR(v_m2, 128 - 18)),
            Q6_V_vor_VV(Q6_V_vror_VR(v_m2, 128 - 36), Q6_V_vror_VR(v_m2, 128 - 54)));
        const HVX_Vector v_qs_mask = Q6_V_vnot_V(v_d_mask);
        const HVX_Vector v_lo36    = Q6_V_vmux_QVV(Q6_Q_vsetq_R(36), all_ones, zero);
        v_lo36_qs = Q6_V_vand_VV(v_qs_mask, v_lo36);
        v_hi36_qs = Q6_V_vand_VV(v_qs_mask, Q6_V_vnot_V(v_lo36));
    }

    int i = 0;
    for (; i + 3 < nb; i += 4) {
        const HVX_Vector * vx = (const HVX_Vector *) (src_ptr + i * QK4_0);
        const HVX_Vector   x0 = vx[0];
        const HVX_Vector   x1 = vx[1];
        const HVX_Vector   x2 = vx[2];
        const HVX_Vector   x3 = vx[3];

        // Find signed peak element per block: d = signed_max / -8.0f (matches GGML quantize_row_q4_0_ref).
        HVX_Vector_x4 vpos4 = { .v = { x0, x1, x2, x3 } };
        HVX_Vector_x4 vneg4 = { .v = {
            Q6_V_vxor_VV(x0, v_sign_mask), Q6_V_vxor_VV(x1, v_sign_mask),
            Q6_V_vxor_VV(x2, v_sign_mask), Q6_V_vxor_VV(x3, v_sign_mask),
        } };
        const HVX_Vector     vmax_pos   = hvx_vec_reduce_max_f32x4(vpos4);
        const HVX_Vector     vmin_abs   = hvx_vec_reduce_max_f32x4(vneg4);
        const HVX_VectorPred q_neg_wins = Q6_Q_vcmp_gt_VsfVsf(vmin_abs, vmax_pos);
        const HVX_Vector     vamax4_sf  = Q6_V_vmux_QVV(q_neg_wins, vmin_abs, vmax_pos);
        HVX_Vector           vd_sign    = Q6_V_vmux_QVV(q_neg_wins, zero, v_sign_mask);

        HVX_Vector vd_abs_sf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vamax4_sf, v_inv8_sf));
        const HVX_VectorPred q_zero = Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R(0x0D800000), vd_abs_sf);
        vd_abs_sf = Q6_V_vmux_QVV(q_zero, zero, vd_abs_sf);
        vd_sign   = Q6_V_vmux_QVV(q_zero, zero, vd_sign);

        const HVX_Vector vd4_sf = Q6_V_vor_VV(vd_abs_sf, vd_sign);
        const HVX_Vector vd4_qf = Q6_Vqf32_vsub_VsfVsf(vd4_sf, zero);
        const HVX_Vector vd4_hf = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(vd4_qf, vd4_qf)));

        // Positive reciprocal guarded against 0/subnormals, then restore signed scale direction.
        const HVX_Vector vd4_inv_sf = Q6_V_vxor_VV(hvx_vec_inverse_f32_guard(vd_abs_sf, nan_inf_mask), vd_sign);

        // Broadcast [inv0, inv1, inv2, inv3] x 8 into 4 full FP32 vectors purely in HVX.
        const HVX_VectorPair p0   = Q6_W_vdeal_VVR(vd4_inv_sf, vd4_inv_sf, -4);
        const HVX_VectorPair p02  = Q6_W_vdeal_VVR(Q6_V_lo_W(p0), Q6_V_lo_W(p0), -4);
        const HVX_VectorPair p13  = Q6_W_vdeal_VVR(Q6_V_hi_W(p0), Q6_V_hi_W(p0), -4);
        const HVX_Vector     inv0 = Q6_V_lo_W(p02);
        const HVX_Vector     inv2 = Q6_V_hi_W(p02);
        const HVX_Vector     inv1 = Q6_V_lo_W(p13);
        const HVX_Vector     inv3 = Q6_V_hi_W(p13);

#if __HVX_ARCH__ >= 79
        const HVX_Vector r0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x0, inv0), v_magic_sf);
        const HVX_Vector r1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x1, inv1), v_magic_sf);
        const HVX_Vector r2 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x2, inv2), v_magic_sf);
        const HVX_Vector r3 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x3, inv3), v_magic_sf);
#else
        const HVX_Vector r0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(x0, inv0), v_magic_sf));
        const HVX_Vector r1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(x1, inv1), v_magic_sf));
        const HVX_Vector r2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(x2, inv2), v_magic_sf));
        const HVX_Vector r3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(x3, inv3), v_magic_sf));
#endif
        const HVX_Vector i0 = Q6_Vw_vsub_VwVw(r0, v_magic_sf);
        const HVX_Vector i1 = Q6_Vw_vsub_VwVw(r1, v_magic_sf);
        const HVX_Vector i2 = Q6_Vw_vsub_VwVw(r2, v_magic_sf);
        const HVX_Vector i3 = Q6_Vw_vsub_VwVw(r3, v_magic_sf);

        HVX_Vector vx01_i16 = Q6_Vh_vpack_VwVw_sat(i1, i0);
        HVX_Vector vx23_i16 = Q6_Vh_vpack_VwVw_sat(i3, i2);
#if __HVX_ARCH__ < 79
        vx01_i16 = Q6_Vh_vmpy_VhVh_s1_rnd_sat(vx01_i16, v_rnd_q6);
        vx23_i16 = Q6_Vh_vmpy_VhVh_s1_rnd_sat(vx23_i16, v_rnd_q6);
#endif
        vx01_i16 = Q6_Vh_vadd_VhVh(vx01_i16, v_eight_h);
        vx23_i16 = Q6_Vh_vadd_VhVh(vx23_i16, v_eight_h);
        const HVX_Vector vx_u4 = Q6_Vub_vmin_VubVub(Q6_Vub_vpack_VhVh_sat(vx23_i16, vx01_i16), v_15_b);

        // De-interleave 16-byte halves across the 4 blocks:
        //   lo = [lo0(16), lo1(16), lo2(16), lo3(16), ...], hi = [hi0(16), hi1(16), hi2(16), hi3(16), ...]
        // Each byte of hi is in 0..15, so 16-bit shift left by 4 has zero cross-byte carry.
        const HVX_VectorPair nibs     = Q6_W_vdeal_VVR(vx_u4, vx_u4, -16);
        const HVX_Vector     v_packed = Q6_V_vor_VV(Q6_V_lo_W(nibs), Q6_Vh_vasl_VhR(Q6_V_hi_W(nibs), 4));

        // Pack 4 x 18-byte block_q4_0 (72 B) into a single vector and emit one predicated 72 B store.
        const HVX_Vector v_qs0  = Q6_V_vror_VR(v_packed, 126); // qs0 at [2..17]
        const HVX_Vector v_qs1  = Q6_V_vror_VR(v_packed, 124); // qs1 at [20..35]
        const HVX_Vector v_qs2  = Q6_V_vror_VR(v_packed, 122); // qs2 at [38..53]
        const HVX_Vector v_qs3  = Q6_V_vror_VR(v_packed, 120); // qs3 at [56..71]

        const HVX_Vector q01    = Q6_V_vmux_QVV(Q6_Q_vsetq_R(18), v_qs0, v_qs1);
        const HVX_Vector q23    = Q6_V_vmux_QVV(Q6_Q_vsetq_R(54), v_qs2, v_qs3);
        const HVX_Vector qs_all = Q6_V_vor_VV(Q6_V_vand_VV(q01, v_lo36_qs), Q6_V_vand_VV(q23, v_hi36_qs));
        const HVX_Vector out_72 = Q6_V_vor_VV(Q6_V_vand_VV(vd4_hf, v_d_mask), qs_all);

        hvx_vec_store_u((uint8_t *) &dst[i + 0], 4 * sizeof(block_q4_0), out_72);
    }

    for (; i < nb; i++) {
        const float * block_src = src_ptr + i * QK4_0;
        const HVX_Vector vx     = *(const HVX_UVector *) block_src;
        const float max_pos     = hvx_vec_get_f32(hvx_vec_reduce_max_f32(vx));
        const float min_abs     = hvx_vec_get_f32(hvx_vec_reduce_max_f32(Q6_V_vxor_VV(vx, v_sign_mask)));
        const float signed_max  = (min_abs > max_pos) ? -min_abs : max_pos;

        const float d  = signed_max * (-0.125f);
        const float id = (fabsf(d) > 0.0f) ? (1.0f / d) : 0.0f;
        dst[i].d       = GGML_FP32_TO_FP16(d);

        const HVX_Vector vid = hvx_vec_splat_f32(id);
#if __HVX_ARCH__ >= 79
        const HVX_Vector r0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vx, vid), v_magic_sf);
#else
        const HVX_Vector r0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vx, vid), v_magic_sf));
#endif
        const HVX_Vector i0 = Q6_Vw_vsub_VwVw(r0, v_magic_sf);
        HVX_Vector v_i16    = Q6_Vh_vpack_VwVw_sat(zero, i0);
#if __HVX_ARCH__ < 79
        v_i16 = Q6_Vh_vmpy_VhVh_s1_rnd_sat(v_i16, v_rnd_q6);
#endif
        v_i16 = Q6_Vh_vadd_VhVh(v_i16, v_eight_h);
        const HVX_Vector v_u4     = Q6_Vub_vmin_VubVub(Q6_Vub_vpack_VhVh_sat(zero, v_i16), v_15_b);
        const HVX_Vector v_hi     = Q6_V_vror_VR(v_u4, 16);
        const HVX_Vector v_packed = Q6_V_vor_VV(v_u4, Q6_Vh_vasl_VhR(v_hi, 4));
        hvx_vec_store_u(dst[i].qs, 16, v_packed);
    }
}

// Original Q8_0 -> F32 replaced above with 4-block vdelta/vrdelta pure-HVX fast path.

// Single-instruction vdelta/vrdelta tables for 4-block Q4_0 (72 bytes):
//   d0@[0..1], qs0@[2..17], d1@[18..19], qs1@[20..35],
//   d2@[36..37], qs2@[38..53], d3@[54..55], qs3@[56..71].
// hvx_q4_0_ctrl_s01: vdelta(v0, ctrl) -> [d0 x32, d1 x32] (64 fp16)
static const uint8_t hvx_q4_0_ctrl_s01[128] __attribute__((aligned(128))) = {
    0x00, 0x00, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x10, 0x10, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x20, 0x20, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x10, 0x10, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x02, 0x02, 0x10, 0x10, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04,
    0x02, 0x02, 0x40, 0x40, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04,
    0x02, 0x02, 0x10, 0x10, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04,
    0x02, 0x02, 0x20, 0x20, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04,
};

// hvx_q4_0_ctrl_s23: vdelta(v0, ctrl) -> [d2 x32, d3 x32] (64 fp16)
static const uint8_t hvx_q4_0_ctrl_s23[128] __attribute__((aligned(128))) = {
    0x04, 0x04, 0x02, 0x02, 0x20, 0x20, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02,
    0x04, 0x04, 0x02, 0x02, 0x10, 0x10, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02,
    0x04, 0x04, 0x02, 0x02, 0x00, 0x00, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02,
    0x04, 0x04, 0x02, 0x02, 0x10, 0x10, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02,
    0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x10, 0x10, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08,
    0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x20, 0x20, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08,
    0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x10, 0x10, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08,
    0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x40, 0x40, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08,
};

// hvx_q4_0_ctrl_qs: vrdelta(v0, ctrl) -> [qs0 (0..15), qs1 (16..31), qs2 (32..47), qs3 (48..63)]
static const uint8_t hvx_q4_0_ctrl_qs[128] __attribute__((aligned(128))) = {
    0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x0a, 0x0a, 0x02, 0x02, 0x06, 0x06, 0x02, 0x02, 0x16, 0x16,
    0x04, 0x04, 0x06, 0x06, 0x08, 0x08, 0x0c, 0x0c, 0x04, 0x04, 0x04, 0x04, 0x24, 0x24, 0x2c, 0x2c,
    0x04, 0x04, 0x08, 0x08, 0x0e, 0x0e, 0x0c, 0x0c, 0x06, 0x06, 0x12, 0x12, 0x1e, 0x1e, 0x1a, 0x1a,
    0x0a, 0x0a, 0x0a, 0x0a, 0x0c, 0x0c, 0x0a, 0x0a, 0x40, 0x40, 0x48, 0x48, 0x58, 0x58, 0x58, 0x58,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20,
};

// IQ2_NL signed int8 LUT for Q6_Vb_vlut32_VbVbI (entries at even bytes 0, 2, 4, 6):
// kvalues_iq2nl: {-99, -30, +30, +99}
static const int8_t hvx_iq2_nl_kvals[4] = { -99, -30, 30, 99 };
static const uint8_t hvx_iq2_nl_lut[128] __attribute__((aligned(128))) = {
    (uint8_t) (int8_t) -99, 0, (uint8_t) (int8_t) -30, 0,
    (uint8_t) (int8_t)  30, 0, (uint8_t) (int8_t)  99, 0,
};

// IQ3_NL signed int8 LUT for Q6_Vb_vlut32_VbVbI (entries at even bytes 0, 2, ..., 14):
// kvalues_iq3nl: {-107, -67, -38, -12, +12, +38, +67, +107}
static const int8_t hvx_iq3_nl_kvals[8] = { -107, -67, -38, -12, 12, 38, 67, 107 };
static const uint8_t hvx_iq3_nl_lut[128] __attribute__((aligned(128))) = {
    (uint8_t) (int8_t) -107, 0, (uint8_t) (int8_t) -67, 0,
    (uint8_t) (int8_t)  -38, 0, (uint8_t) (int8_t) -12, 0,
    (uint8_t) (int8_t)   12, 0, (uint8_t) (int8_t)  38, 0,
    (uint8_t) (int8_t)   67, 0, (uint8_t) (int8_t) 107, 0,
};

// IQ4_NL signed int8 LUT for Q6_Vb_vlut32_VbVbI (entries at even bytes 0, 2, ..., 30):
// kvalues_iq4nl: -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
static const uint8_t hvx_iq4_nl_lut[128] __attribute__((aligned(128))) = {
    0x81, 0, 0x98, 0, 0xAD, 0, 0xBF, 0, 0xCF, 0, 0xDD, 0, 0xEA, 0, 0xF6, 0,
    0x01, 0, 0x0D, 0, 0x19, 0, 0x26, 0, 0x35, 0, 0x45, 0, 0x59, 0, 0x71, 0,
};

// IQ5_NL symmetric 32-level Gaussian Lloyd-Max codebook in [-127, +127]
static const int8_t hvx_iq5_nl_kvals[32] = {
    -127, -105, -90, -79, -70, -62, -54, -47,
     -41,  -35, -29, -24, -18, -13,  -8,  -3,
       3,    8,  13,  18,  24,  29,  35,  41,
      47,   54,  62,  70,  79,  90, 105, 127,
};

// IQ5_NL signed int8 LUT for Q6_Vb_vlut32_VbVbI (entries at even bytes 0, 2, ..., 62):
static const uint8_t hvx_iq5_nl_lut[128] __attribute__((aligned(128))) = {
    (uint8_t) (int8_t) -127, 0, (uint8_t) (int8_t) -105, 0, (uint8_t) (int8_t)  -90, 0, (uint8_t) (int8_t)  -79, 0,
    (uint8_t) (int8_t)  -70, 0, (uint8_t) (int8_t)  -62, 0, (uint8_t) (int8_t)  -54, 0, (uint8_t) (int8_t)  -47, 0,
    (uint8_t) (int8_t)  -41, 0, (uint8_t) (int8_t)  -35, 0, (uint8_t) (int8_t)  -29, 0, (uint8_t) (int8_t)  -24, 0,
    (uint8_t) (int8_t)  -18, 0, (uint8_t) (int8_t)  -13, 0, (uint8_t) (int8_t)   -8, 0, (uint8_t) (int8_t)   -3, 0,
    (uint8_t) (int8_t)    3, 0, (uint8_t) (int8_t)    8, 0, (uint8_t) (int8_t)   13, 0, (uint8_t) (int8_t)   18, 0,
    (uint8_t) (int8_t)   24, 0, (uint8_t) (int8_t)   29, 0, (uint8_t) (int8_t)   35, 0, (uint8_t) (int8_t)   41, 0,
    (uint8_t) (int8_t)   47, 0, (uint8_t) (int8_t)   54, 0, (uint8_t) (int8_t)   62, 0, (uint8_t) (int8_t)   70, 0,
    (uint8_t) (int8_t)   79, 0, (uint8_t) (int8_t)   90, 0, (uint8_t) (int8_t)  105, 0, (uint8_t) (int8_t)  127, 0,
};

// Single-instruction vdelta/vrdelta tables for 8-block IQ2_NL_G16 (40 bytes = 8 x 5 B):
//   d[b] at b*5, qs[b][0..3] at b*5 + 1..4 (b = 0..7).
// hvx_iq2_nl_g16_ctrl_d: vdelta(v0, ctrl) -> [d0 x16, d1 x16, ..., d7 x16] (128 UE5M3 bytes)
static const uint8_t hvx_iq2_nl_g16_ctrl_d[128] __attribute__((aligned(128))) = {
    0x00, 0x01, 0x02, 0x01, 0x04, 0x01, 0x02, 0x01, 0x08, 0x01, 0x02, 0x01, 0x04, 0x01, 0x02, 0x01,
    0x01, 0x04, 0x01, 0x02, 0x01, 0x10, 0x01, 0x02, 0x01, 0x04, 0x01, 0x02, 0x01, 0x08, 0x01, 0x02,
    0x02, 0x01, 0x08, 0x01, 0x02, 0x01, 0x04, 0x01, 0x02, 0x01, 0x20, 0x01, 0x02, 0x01, 0x04, 0x21,
    0x01, 0x02, 0x01, 0x04, 0x01, 0x02, 0x01, 0x08, 0x01, 0x02, 0x01, 0x04, 0x01, 0x02, 0x01, 0x10,
    0x04, 0x01, 0x02, 0x01, 0x10, 0x01, 0x02, 0x01, 0x04, 0x01, 0x02, 0x01, 0x08, 0x01, 0x02, 0x01,
    0x01, 0x08, 0x01, 0x02, 0x41, 0x04, 0x01, 0x02, 0x01, 0x40, 0x01, 0x02, 0x01, 0x04, 0x41, 0x02,
    0x02, 0x01, 0x04, 0x41, 0x02, 0x01, 0x08, 0x01, 0x02, 0x01, 0x04, 0x01, 0x02, 0x01, 0x10, 0x01,
    0x01, 0x02, 0x01, 0x10, 0x01, 0x02, 0x01, 0x04, 0x01, 0x02, 0x01, 0x08, 0x01, 0x02, 0x21, 0x04,
};

// hvx_iq2_nl_g16_ctrl_qs: vrdelta(v0, ctrl) -> [qs0(4), qs1(4), ..., qs7(4)] at bytes 0..31
static const uint8_t hvx_iq2_nl_g16_ctrl_qs[128] __attribute__((aligned(128))) = {
    0x01, 0x02, 0x01, 0x05, 0x02, 0x03, 0x08, 0x0a, 0x02, 0x04, 0x07, 0x06, 0x11, 0x11, 0x16, 0x15,
    0x04, 0x04, 0x04, 0x08, 0x0d, 0x0e, 0x0d, 0x0d, 0x06, 0x23, 0x20, 0x22, 0x2e, 0x2c, 0x2b, 0x2a,
    0x01, 0x01, 0x02, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
};

// Single-instruction vdelta/vrdelta tables for 8-block IQ3_NL_G16 (56 bytes = 8 x 7 B):
//   d[b] at b*7, qs_lo[b][0..3] at b*7 + 1..4, qs_hi[b][0..1] at b*7 + 5..6 (b = 0..7).
// hvx_iq3_nl_g16_ctrl_d: vdelta(v0, ctrl) -> [d0 x16, d1 x16, ..., d7 x16] (128 UE5M3 bytes)
static const uint8_t hvx_iq3_nl_g16_ctrl_d[128] __attribute__((aligned(128))) = {
    0x00, 0x01, 0x02, 0x01, 0x04, 0x01, 0x02, 0x01, 0x08, 0x01, 0x02, 0x01, 0x04, 0x01, 0x02, 0x01,
    0x01, 0x02, 0x01, 0x04, 0x01, 0x02, 0x01, 0x10, 0x01, 0x02, 0x01, 0x04, 0x01, 0x02, 0x01, 0x08,
    0x02, 0x01, 0x04, 0x01, 0x02, 0x01, 0x08, 0x01, 0x02, 0x01, 0x04, 0x01, 0x02, 0x01, 0x20, 0x01,
    0x01, 0x04, 0x01, 0x02, 0x01, 0x20, 0x01, 0x02, 0x01, 0x04, 0x01, 0x02, 0x01, 0x08, 0x01, 0x02,
    0x04, 0x01, 0x02, 0x21, 0x08, 0x01, 0x02, 0x01, 0x04, 0x01, 0x02, 0x01, 0x10, 0x01, 0x02, 0x01,
    0x01, 0x02, 0x01, 0x10, 0x01, 0x02, 0x01, 0x04, 0x01, 0x02, 0x01, 0x08, 0x41, 0x02, 0x01, 0x04,
    0x02, 0x01, 0x08, 0x41, 0x02, 0x01, 0x04, 0x01, 0x02, 0x01, 0x40, 0x01, 0x02, 0x01, 0x04, 0x01,
    0x01, 0x40, 0x01, 0x02, 0x01, 0x04, 0x01, 0x02, 0x01, 0x08, 0x01, 0x02, 0x01, 0x04, 0x01, 0x02,
};

// hvx_iq3_nl_g16_ctrl_qs: vrdelta(v0, ctrl) -> [qs_lo0(4), ..., qs_lo7(4)] at bytes 0..31
static const uint8_t hvx_iq3_nl_g16_ctrl_qs[128] __attribute__((aligned(128))) = {
    0x01, 0x02, 0x01, 0x05, 0x08, 0x09, 0x08, 0x0a, 0x04, 0x10, 0x10, 0x10, 0x16, 0x14, 0x15, 0x14,
    0x09, 0x09, 0x0a, 0x21, 0x22, 0x22, 0x20, 0x20, 0x24, 0x2c, 0x2e, 0x2a, 0x29, 0x2a, 0x25, 0x25,
    0x00, 0x01, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x02, 0x04, 0x05, 0x04, 0x01, 0x01, 0x02, 0x01,
    0x02, 0x02, 0x00, 0x10, 0x14, 0x14, 0x12, 0x12, 0x10, 0x10, 0x10, 0x10, 0x08, 0x08, 0x08, 0x08,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
};

// hvx_iq3_nl_g16_ctrl_qh: vdelta(v0, ctrl) -> each of 16 qs_hi bytes replicated 8x into 128 bytes
static const uint8_t hvx_iq3_nl_g16_ctrl_qh[128] __attribute__((aligned(128))) = {
    0x01, 0x04, 0x01, 0x02, 0x01, 0x00, 0x01, 0x02, 0x02, 0x01, 0x04, 0x01, 0x02, 0x01, 0x08, 0x01,
    0x04, 0x01, 0x02, 0x01, 0x08, 0x01, 0x02, 0x01, 0x01, 0x04, 0x01, 0x02, 0x11, 0x10, 0x01, 0x02,
    0x01, 0x02, 0x01, 0x10, 0x11, 0x02, 0x01, 0x04, 0x04, 0x01, 0x02, 0x01, 0x08, 0x01, 0x02, 0x01,
    0x02, 0x01, 0x08, 0x21, 0x22, 0x01, 0x04, 0x01, 0x01, 0x02, 0x21, 0x20, 0x01, 0x02, 0x01, 0x04,
    0x01, 0x20, 0x21, 0x02, 0x01, 0x04, 0x01, 0x02, 0x22, 0x21, 0x08, 0x01, 0x02, 0x01, 0x04, 0x01,
    0x08, 0x01, 0x02, 0x01, 0x04, 0x01, 0x02, 0x01, 0x11, 0x10, 0x01, 0x02, 0x01, 0x04, 0x01, 0x02,
    0x11, 0x42, 0x41, 0x04, 0x01, 0x02, 0x01, 0x08, 0x48, 0x41, 0x02, 0x01, 0x04, 0x01, 0x02, 0x41,
    0x42, 0x01, 0x04, 0x01, 0x02, 0x01, 0x40, 0x41, 0x01, 0x02, 0x01, 0x04, 0x01, 0x02, 0x01, 0x08,
};

// Single-instruction vdelta/vrdelta tables for 8-block IQ5_NL_G16 (88 bytes = 8 x 11 B):
//   d[b] at b*11, ql[b][0..7] at b*11 + 1..8, qh[b][0..1] at b*11 + 9..10 (b = 0..7).
// hvx_iq5_nl_g16_ctrl_d: vdelta(v0, ctrl) -> [d0 x16, d1 x16, ..., d7 x16] (128 UE5M3 bytes)
static const uint8_t hvx_iq5_nl_g16_ctrl_d[128] __attribute__((aligned(128))) = {
    0x00, 0x01, 0x02, 0x01, 0x04, 0x01, 0x02, 0x01, 0x08, 0x01, 0x02, 0x01, 0x04, 0x01, 0x02, 0x01,
    0x01, 0x02, 0x01, 0x08, 0x01, 0x02, 0x01, 0x04, 0x01, 0x02, 0x01, 0x10, 0x01, 0x02, 0x01, 0x04,
    0x02, 0x01, 0x04, 0x01, 0x02, 0x01, 0x10, 0x01, 0x02, 0x01, 0x04, 0x01, 0x02, 0x01, 0x08, 0x01,
    0x01, 0x10, 0x01, 0x02, 0x01, 0x04, 0x21, 0x02, 0x01, 0x08, 0x01, 0x02, 0x01, 0x04, 0x01, 0x02,
    0x04, 0x01, 0x02, 0x01, 0x08, 0x01, 0x02, 0x01, 0x04, 0x01, 0x02, 0x01, 0x20, 0x01, 0x02, 0x01,
    0x01, 0x02, 0x01, 0x04, 0x01, 0x02, 0x01, 0x20, 0x01, 0x02, 0x01, 0x04, 0x01, 0x02, 0x01, 0x08,
    0x02, 0x01, 0x20, 0x01, 0x02, 0x01, 0x04, 0x01, 0x02, 0x01, 0x08, 0x01, 0x42, 0x21, 0x04, 0x01,
    0x01, 0x04, 0x01, 0x02, 0x01, 0x08, 0x01, 0x42, 0x01, 0x04, 0x01, 0x02, 0x01, 0x10, 0x01, 0x02,
};

// hvx_iq5_nl_g16_ctrl_ql: vrdelta(v0, ctrl) -> [ql0(8), ..., ql7(8)] at bytes 0..63
static const uint8_t hvx_iq5_nl_g16_ctrl_ql[128] __attribute__((aligned(128))) = {
    0x01, 0x02, 0x01, 0x05, 0x01, 0x03, 0x01, 0x0b, 0x04, 0x05, 0x04, 0x06, 0x10, 0x10, 0x10, 0x14,
    0x04, 0x08, 0x08, 0x08, 0x0e, 0x0c, 0x0d, 0x0c, 0x23, 0x21, 0x23, 0x21, 0x2d, 0x29, 0x2a, 0x29,
    0x0a, 0x0a, 0x0c, 0x14, 0x12, 0x12, 0x12, 0x12, 0x1c, 0x1c, 0x1e, 0x1a, 0x19, 0x1a, 0x15, 0x15,
    0x41, 0x43, 0x41, 0x43, 0x44, 0x45, 0x44, 0x42, 0x50, 0x50, 0x50, 0x50, 0x50, 0x50, 0x50, 0x50,
    0x02, 0x04, 0x05, 0x04, 0x03, 0x09, 0x0b, 0x09, 0x05, 0x05, 0x02, 0x01, 0x02, 0x06, 0x04, 0x04,
    0x12, 0x12, 0x12, 0x12, 0x14, 0x14, 0x12, 0x12, 0x10, 0x10, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20,
};

// hvx_iq5_nl_g16_ctrl_qh: vdelta(v0, ctrl) -> each of 16 qh bytes replicated 8x into 128 bytes
static const uint8_t hvx_iq5_nl_g16_ctrl_qh[128] __attribute__((aligned(128))) = {
    0x01, 0x08, 0x01, 0x02, 0x01, 0x04, 0x01, 0x02, 0x02, 0x01, 0x00, 0x01, 0x02, 0x01, 0x04, 0x01,
    0x04, 0x01, 0x02, 0x01, 0x00, 0x01, 0x02, 0x01, 0x01, 0x04, 0x01, 0x02, 0x01, 0x08, 0x01, 0x02,
    0x01, 0x02, 0x01, 0x04, 0x01, 0x02, 0x01, 0x08, 0x08, 0x01, 0x02, 0x01, 0x04, 0x01, 0x02, 0x11,
    0x02, 0x01, 0x08, 0x01, 0x02, 0x01, 0x04, 0x01, 0x01, 0x02, 0x11, 0x10, 0x01, 0x02, 0x01, 0x24,
    0x01, 0x04, 0x01, 0x02, 0x01, 0x10, 0x11, 0x02, 0x02, 0x01, 0x04, 0x01, 0x02, 0x01, 0x08, 0x01,
    0x10, 0x11, 0x02, 0x01, 0x04, 0x21, 0x22, 0x01, 0x01, 0x08, 0x01, 0x02, 0x01, 0x04, 0x01, 0x02,
    0x01, 0x02, 0x01, 0x08, 0x01, 0x02, 0x01, 0x04, 0x04, 0x01, 0x02, 0x21, 0x20, 0x01, 0x02, 0x01,
    0x02, 0x01, 0x04, 0x01, 0x02, 0x41, 0x60, 0x21, 0x01, 0x02, 0x01, 0x04, 0x01, 0x02, 0x01, 0x08,
};

static inline float hvx_ue5m3_to_fp32(uint8_t d) {
    return GGML_FP16_TO_FP32((ggml_half) ((uint16_t) d << 7));
}

// hvx_tiled_gather4_ctrl: vrdelta(v, ctrl) -> bytes [0, 32, 64, 96] to bytes [0..3]
static const uint8_t hvx_tiled_gather4_ctrl[128] __attribute__((aligned(128))) = {
    0x00, 0x20, 0x40, 0x40, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x02, 0x20, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x01, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
};

// Single-instruction vdelta/vrdelta tables for 4-block Q8_0 (136 bytes):
//   d0@[0..1], qs0@[2..33], d1@[34..35], qs1@[36..67],
//   d2@[68..69], qs2@[70..101], d3@[102..103], qs3@[104..135].
// hvx_q8_0_ctrl_s01: vdelta(v0, ctrl) -> [d0 x32, d1 x32] (64 fp16)
static const uint8_t hvx_q8_0_ctrl_s01[128] __attribute__((aligned(128))) = {
    0x00, 0x00, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x10, 0x10, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x20, 0x20, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x10, 0x10, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x02, 0x02, 0x20, 0x20, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04,
    0x02, 0x02, 0x10, 0x10, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04,
    0x02, 0x02, 0x40, 0x40, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04,
    0x02, 0x02, 0x10, 0x10, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04,
};

// hvx_q8_0_ctrl_s23: vdelta(v0, ctrl) -> [d2 x32, d3 x32] (64 fp16)
static const uint8_t hvx_q8_0_ctrl_s23[128] __attribute__((aligned(128))) = {
    0x04, 0x04, 0x02, 0x02, 0x40, 0x40, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02,
    0x04, 0x04, 0x02, 0x02, 0x10, 0x10, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02,
    0x04, 0x04, 0x02, 0x02, 0x20, 0x20, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02,
    0x04, 0x04, 0x02, 0x02, 0x10, 0x10, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02,
    0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x20, 0x20, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08,
    0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x10, 0x10, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08,
    0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x00, 0x00, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08,
    0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x10, 0x10, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08,
};

// hvx_q8_0_ctrl_qs012: vrdelta(v0, ctrl) -> [qs0 (0..31), qs1 (32..63), qs2 (64..95), xx]
static const uint8_t hvx_q8_0_ctrl_qs012[128] __attribute__((aligned(128))) = {
    0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x0a, 0x0a, 0x02, 0x02, 0x06, 0x06, 0x02, 0x02, 0x16, 0x16,
    0x02, 0x02, 0x06, 0x06, 0x02, 0x02, 0x0e, 0x0e, 0x02, 0x02, 0x06, 0x06, 0x02, 0x02, 0x2e, 0x2e,
    0x04, 0x04, 0x06, 0x06, 0x08, 0x08, 0x0c, 0x0c, 0x04, 0x04, 0x04, 0x04, 0x14, 0x14, 0x1c, 0x1c,
    0x04, 0x04, 0x04, 0x04, 0x0c, 0x0c, 0x0c, 0x0c, 0x04, 0x04, 0x04, 0x04, 0x4c, 0x4c, 0x5c, 0x5c,
    0x04, 0x04, 0x08, 0x08, 0x0e, 0x0e, 0x0c, 0x0c, 0x06, 0x06, 0x12, 0x12, 0x1e, 0x1e, 0x1a, 0x1a,
    0x06, 0x06, 0x0a, 0x0a, 0x0e, 0x0e, 0x0a, 0x0a, 0x06, 0x06, 0x2a, 0x2a, 0x3e, 0x3e, 0x3a, 0x3a,
    0x02, 0x02, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x00, 0x00, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x10, 0x30, 0x30, 0x30, 0x30,
};

// Dequantize 4 Q8_0 blocks (128 elements, 136 bytes) from pre-aligned vectors:
//   v0 = bytes[0..127], v1 = bytes[8..135] (so bytes[96..127] of v1 hold qs3[0..31]).
static inline void hvx_dequantize_q8_0_4blk_f16_vecs(
        HVX_Vector v0, HVX_Vector v1,
        HVX_Vector ctrl_qs, HVX_Vector ctrl_s01, HVX_Vector ctrl_s23,
        HVX_VectorPred q96,
        HVX_Vector * out0, HVX_Vector * out1) {
    const HVX_Vector     qs012 = Q6_V_vrdelta_VV(v0, ctrl_qs);
    const HVX_Vector     s01   = Q6_V_vdelta_VV(v0, ctrl_s01);
    const HVX_Vector     s23   = Q6_V_vdelta_VV(v0, ctrl_s23);
    const HVX_Vector     qs    = Q6_V_vmux_QVV(q96, qs012, v1);
    const HVX_VectorPair qh    = Q6_Wh_vunpack_Vb(qs);
    *out0 = hvx_vec_mul_f16_f16(Q6_Vhf_equals_Vh(Q6_V_lo_W(qh)), s01);
    *out1 = hvx_vec_mul_f16_f16(Q6_Vhf_equals_Vh(Q6_V_hi_W(qh)), s23);
}

// Dequantize 4 Q8_0 blocks (128 elements, 136 bytes) into 2 full FP16 HVX vectors.
// Loads [sptr, sptr+135] with zero over-read past the 4-block group.
static inline void hvx_dequantize_q8_0_4blk_f16(
        const uint8_t * sptr,
        HVX_Vector ctrl_qs, HVX_Vector ctrl_s01, HVX_Vector ctrl_s23,
        HVX_VectorPred q96,
        HVX_Vector * out0, HVX_Vector * out1) {
    const HVX_Vector v0 = *(const HVX_UVector *) sptr;
    const HVX_Vector v1 = *(const HVX_UVector *) (sptr + 8);
    hvx_dequantize_q8_0_4blk_f16_vecs(v0, v1, ctrl_qs, ctrl_s01, ctrl_s23, q96, out0, out1);
}

// Dequantize 2 Q8_0 blocks (64 elements, 68 bytes) into 1 full FP16 HVX vector.
// Precondition: at least 128 readable bytes starting at sptr (e.g., 128B-aligned/padded VTCM row).
static inline HVX_Vector hvx_dequantize_q8_0_2blk_f16(
        const uint8_t * sptr, HVX_Vector ctrl_qs, HVX_Vector ctrl_s01) {
    const HVX_Vector v0  = *(const HVX_UVector *) sptr;
    const HVX_Vector qs  = Q6_V_vrdelta_VV(v0, ctrl_qs);
    const HVX_Vector s01 = Q6_V_vdelta_VV(v0, ctrl_s01);
    const HVX_Vector qh  = Q6_V_lo_W(Q6_Wh_vunpack_Vb(qs));
    return hvx_vec_mul_f16_f16(Q6_Vhf_equals_Vh(qh), s01);
}

// Flat Q8_0 -> FP16 row dequantizer. Safe both in-place (dst_ptr == src_ptr) and out-of-place.
// Walks backwards so wider FP16 outputs (64B/blk) never overwrite unread Q8_0 inputs (34B/blk).
// Precondition: when (n / QK8_0) % 4 != 0, the tail 1- or 2-block load reads a full 128B HVX
// vector from &src[tail], so src_ptr must have at least 128 readable bytes from the tail block
// (satisfied by 128B-padded VTCM rows and in-place FP16 row buffers).
static inline void hvx_dequantize_row_flat_q8_0_f16(__fp16 * dst_ptr, const void * src_ptr, uint32_t n) {
    const int nb = (int) (n / QK8_0);
    if (nb <= 0) {
        return;
    }

    const block_q8_0 *   src      = (const block_q8_0 *) src_ptr;
    const HVX_Vector     ctrl_qs  = hvx_vmem(hvx_q8_0_ctrl_qs012);
    const HVX_Vector     ctrl_s01 = hvx_vmem(hvx_q8_0_ctrl_s01);
    const HVX_Vector     ctrl_s23 = hvx_vmem(hvx_q8_0_ctrl_s23);
    const HVX_VectorPred q96      = Q6_Q_vsetq_R(96);
    const bool           dst_al   = (((uintptr_t) dst_ptr) & 127u) == 0;

    int i = nb;
    if (i & 1) {
        i -= 1;
        const HVX_Vector v0  = *(const HVX_UVector *) &src[i];
        const HVX_Vector vd  = Q6_V_vdelta_VV(v0, ctrl_s01);
        const HVX_Vector qs  = Q6_V_vror_VR(v0, 2);
        const HVX_Vector qh  = Q6_V_lo_W(Q6_Wh_vunpack_Vb(qs));
        const HVX_Vector res = hvx_vec_mul_f16_f16(Q6_Vhf_equals_Vh(qh), vd);
        hvx_vec_store_u(dst_ptr + i * QK8_0, QK8_0 * sizeof(__fp16), res);
    }
    if (i & 2) {
        i -= 2;
        const HVX_Vector res = hvx_dequantize_q8_0_2blk_f16((const uint8_t *) &src[i], ctrl_qs, ctrl_s01);
        if (dst_al) {
            *(HVX_Vector *) (dst_ptr + i * QK8_0) = res;
        } else {
            *(HVX_UVector *) (dst_ptr + i * QK8_0) = res;
        }
    }
    if (dst_al) {
        for (i -= 4; i >= 0; i -= 4) {
            HVX_Vector r0, r1;
            hvx_dequantize_q8_0_4blk_f16((const uint8_t *) &src[i], ctrl_qs, ctrl_s01, ctrl_s23, q96, &r0, &r1);
            HVX_Vector * vdst = (HVX_Vector *) (dst_ptr + i * QK8_0);
            vdst[0] = r0;
            vdst[1] = r1;
        }
    } else {
        for (i -= 4; i >= 0; i -= 4) {
            HVX_Vector r0, r1;
            hvx_dequantize_q8_0_4blk_f16((const uint8_t *) &src[i], ctrl_qs, ctrl_s01, ctrl_s23, q96, &r0, &r1);
            *(HVX_UVector *) (dst_ptr + (i + 0) * QK8_0) = r0;
            *(HVX_UVector *) (dst_ptr + (i + 2) * QK8_0) = r1;
        }
    }
}

// Multi-row in-place Q8_0 -> FP16 dequantizer for 128B-aligned VTCM row blocks (e.g. FlashAttention).
// Hoists vdelta/vrdelta control vectors once across the block and pairs rows for HVX VLIW ILP.
static inline void hvx_dequantize_block_q8_0_f16(uint8_t * base, size_t row_stride, uint32_t nrows, uint32_t n) {
    assert((((uintptr_t) base) & 127u) == 0);
    assert((row_stride & 127u) == 0);

    const HVX_Vector     ctrl_qs  = hvx_vmem(hvx_q8_0_ctrl_qs012);
    const HVX_Vector     ctrl_s01 = hvx_vmem(hvx_q8_0_ctrl_s01);
    const HVX_Vector     ctrl_s23 = hvx_vmem(hvx_q8_0_ctrl_s23);
    const HVX_VectorPred q96      = Q6_Q_vsetq_R(96);

    if (n == 64) {
        uint32_t r = 0;
        for (; r + 1 < nrows; r += 2) {
            HVX_Vector * p0 = (HVX_Vector *) (base + r * row_stride);
            HVX_Vector * p1 = (HVX_Vector *) (base + (r + 1) * row_stride);
            const HVX_Vector v0 = p0[0];
            const HVX_Vector v1 = p1[0];
            const HVX_Vector qs0 = Q6_V_vrdelta_VV(v0, ctrl_qs);
            const HVX_Vector s0  = Q6_V_vdelta_VV(v0, ctrl_s01);
            const HVX_Vector qs1 = Q6_V_vrdelta_VV(v1, ctrl_qs);
            const HVX_Vector s1  = Q6_V_vdelta_VV(v1, ctrl_s01);
            p0[0] = hvx_vec_mul_f16_f16(Q6_Vhf_equals_Vh(Q6_V_lo_W(Q6_Wh_vunpack_Vb(qs0))), s0);
            p1[0] = hvx_vec_mul_f16_f16(Q6_Vhf_equals_Vh(Q6_V_lo_W(Q6_Wh_vunpack_Vb(qs1))), s1);
        }
        if (r < nrows) {
            HVX_Vector * p0 = (HVX_Vector *) (base + r * row_stride);
            const HVX_Vector v0 = p0[0];
            const HVX_Vector qs0 = Q6_V_vrdelta_VV(v0, ctrl_qs);
            const HVX_Vector s0  = Q6_V_vdelta_VV(v0, ctrl_s01);
            p0[0] = hvx_vec_mul_f16_f16(Q6_Vhf_equals_Vh(Q6_V_lo_W(Q6_Wh_vunpack_Vb(qs0))), s0);
        }
        return;
    }

    if (n == 128) {
        uint32_t r = 0;
        for (; r + 1 < nrows; r += 2) {
            HVX_Vector * p0 = (HVX_Vector *) (base + r * row_stride);
            HVX_Vector * p1 = (HVX_Vector *) (base + (r + 1) * row_stride);
            const HVX_Vector w0a = p0[0], w1a = p0[1];
            const HVX_Vector w0b = p1[0], w1b = p1[1];
            HVX_Vector a0, a1, b0, b1;
            hvx_dequantize_q8_0_4blk_f16_vecs(w0a, Q6_V_valign_VVR(w1a, w0a, 8), ctrl_qs, ctrl_s01, ctrl_s23, q96, &a0, &a1);
            hvx_dequantize_q8_0_4blk_f16_vecs(w0b, Q6_V_valign_VVR(w1b, w0b, 8), ctrl_qs, ctrl_s01, ctrl_s23, q96, &b0, &b1);
            p0[0] = a0; p0[1] = a1;
            p1[0] = b0; p1[1] = b1;
        }
        if (r < nrows) {
            HVX_Vector * p0 = (HVX_Vector *) (base + r * row_stride);
            const HVX_Vector w0a = p0[0], w1a = p0[1];
            HVX_Vector a0, a1;
            hvx_dequantize_q8_0_4blk_f16_vecs(w0a, Q6_V_valign_VVR(w1a, w0a, 8), ctrl_qs, ctrl_s01, ctrl_s23, q96, &a0, &a1);
            p0[0] = a0; p0[1] = a1;
        }
        return;
    }

    if (n == 256) {
        for (uint32_t r = 0; r < nrows; ++r) {
            HVX_Vector * p = (HVX_Vector *) (base + r * row_stride);
            const HVX_Vector w0 = p[0];
            const HVX_Vector w1 = p[1];
            const HVX_Vector w2 = p[2];
            HVX_Vector a0, a1, b0, b1;
            hvx_dequantize_q8_0_4blk_f16_vecs(w0, Q6_V_valign_VVR(w1, w0, 8),
                                              ctrl_qs, ctrl_s01, ctrl_s23, q96, &a0, &a1);
            hvx_dequantize_q8_0_4blk_f16_vecs(Q6_V_valign_VVR(w2, w1, 8), Q6_V_valign_VVR(w2, w1, 16),
                                              ctrl_qs, ctrl_s01, ctrl_s23, q96, &b0, &b1);
            p[0] = a0;
            p[1] = a1;
            p[2] = b0;
            p[3] = b1;
        }
        return;
    }

    const int nb = (int) (n / QK8_0);
    if (nb <= 0) {
        return;
    }
    for (uint32_t r = 0; r < nrows; ++r) {
        __fp16 * dst_ptr = (__fp16 *) (base + r * row_stride);
        const block_q8_0 * src = (const block_q8_0 *) dst_ptr;
        int i = nb;
        if (i & 1) {
            i -= 1;
            const HVX_Vector v0  = *(const HVX_UVector *) &src[i];
            const HVX_Vector vd  = Q6_V_vdelta_VV(v0, ctrl_s01);
            const HVX_Vector qs  = Q6_V_vror_VR(v0, 2);
            const HVX_Vector qh  = Q6_V_lo_W(Q6_Wh_vunpack_Vb(qs));
            const HVX_Vector res = hvx_vec_mul_f16_f16(Q6_Vhf_equals_Vh(qh), vd);
            hvx_vec_store_u(dst_ptr + i * QK8_0, QK8_0 * sizeof(__fp16), res);
        }
        if (i & 2) {
            i -= 2;
            *(HVX_Vector *) (dst_ptr + i * QK8_0) = hvx_dequantize_q8_0_2blk_f16((const uint8_t *) &src[i], ctrl_qs, ctrl_s01);
        }
        for (i -= 4; i >= 0; i -= 4) {
            HVX_Vector r0, r1;
            hvx_dequantize_q8_0_4blk_f16((const uint8_t *) &src[i], ctrl_qs, ctrl_s01, ctrl_s23, q96, &r0, &r1);
            HVX_Vector * vdst = (HVX_Vector *) (dst_ptr + i * QK8_0);
            vdst[0] = r0;
            vdst[1] = r1;
        }
    }
}

// Dequantize 4 Q4_0 blocks (128 elements, 72 bytes) packed at bytes [0..71] of v0
// into 2 full FP16 HVX vectors (*out0 = elements 0..63, *out1 = elements 64..127).
static inline void hvx_dequantize_q4_0_4blk_f16_vec(
        HVX_Vector v0,
        HVX_Vector ctrl_qs, HVX_Vector ctrl_s01, HVX_Vector ctrl_s23,
        HVX_Vector v_0f, HVX_Vector v_eight,
        HVX_Vector * out0, HVX_Vector * out1) {
    const HVX_Vector     s01  = Q6_V_vdelta_VV(v0, ctrl_s01);
    const HVX_Vector     s23  = Q6_V_vdelta_VV(v0, ctrl_s23);
    const HVX_Vector     vq   = Q6_V_vrdelta_VV(v0, ctrl_qs);
    const HVX_Vector     v_lo = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vq, v_0f), v_eight);
    const HVX_Vector     v_hi = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(vq, 4), v_eight);
    const HVX_Vector     v128 = Q6_V_lo_W(Q6_W_vshuff_VVR(v_hi, v_lo, -16));
    const HVX_VectorPair qh   = Q6_Wh_vunpack_Vb(v128);
    *out0 = hvx_vec_mul_f16_f16(Q6_Vhf_equals_Vh(Q6_V_lo_W(qh)), s01);
    *out1 = hvx_vec_mul_f16_f16(Q6_Vhf_equals_Vh(Q6_V_hi_W(qh)), s23);
}

// Dequantize 4 Q4_0 blocks (128 elements, 72 bytes) into 2 full FP16 HVX vectors.
// Precondition: at least 128 readable bytes starting at sptr (satisfied by 128B-padded VTCM rows).
static inline void hvx_dequantize_q4_0_4blk_f16(
        const uint8_t * sptr,
        HVX_Vector ctrl_qs, HVX_Vector ctrl_s01, HVX_Vector ctrl_s23,
        HVX_Vector v_0f, HVX_Vector v_eight,
        HVX_Vector * out0, HVX_Vector * out1) {
    const HVX_Vector v0 = *(const HVX_UVector *) sptr;
    hvx_dequantize_q4_0_4blk_f16_vec(v0, ctrl_qs, ctrl_s01, ctrl_s23, v_0f, v_eight, out0, out1);
}

// Dequantize 2 Q4_0 blocks (64 elements, 36 bytes) into 1 full FP16 HVX vector.
// Precondition: at least 128 readable bytes starting at sptr.
static inline HVX_Vector hvx_dequantize_q4_0_2blk_f16(
        const uint8_t * sptr,
        HVX_Vector ctrl_qs, HVX_Vector ctrl_s01,
        HVX_Vector v_0f, HVX_Vector v_eight) {
    const HVX_Vector v0   = *(const HVX_UVector *) sptr;
    const HVX_Vector s01  = Q6_V_vdelta_VV(v0, ctrl_s01);
    const HVX_Vector vq   = Q6_V_vrdelta_VV(v0, ctrl_qs);
    const HVX_Vector v_lo = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vq, v_0f), v_eight);
    const HVX_Vector v_hi = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(vq, 4), v_eight);
    const HVX_Vector v128 = Q6_V_lo_W(Q6_W_vshuff_VVR(v_hi, v_lo, -16));
    const HVX_Vector qh   = Q6_V_lo_W(Q6_Wh_vunpack_Vb(v128));
    return hvx_vec_mul_f16_f16(Q6_Vhf_equals_Vh(qh), s01);
}

// Flat Q4_0 -> FP16 row dequantizer. Safe both in-place (dst_ptr == src_ptr) and out-of-place.
// Walks backwards so wider FP16 outputs (64B/blk) never overwrite unread Q4_0 inputs (18B/blk).
// Precondition: at least 128 readable bytes from each loaded block (satisfied by 128B-padded
// VTCM rows and in-place FP16 row buffers).
static inline void hvx_dequantize_row_flat_q4_0_f16(__fp16 * dst_ptr, const void * src_ptr, uint32_t n) {
    const int nb = (int) (n / QK4_0);
    if (nb <= 0) {
        return;
    }

    const block_q4_0 * src      = (const block_q4_0 *) src_ptr;
    const HVX_Vector   ctrl_qs  = hvx_vmem(hvx_q4_0_ctrl_qs);
    const HVX_Vector   ctrl_s01 = hvx_vmem(hvx_q4_0_ctrl_s01);
    const HVX_Vector   ctrl_s23 = hvx_vmem(hvx_q4_0_ctrl_s23);
    const HVX_Vector   v_0f     = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector   v_eight  = Q6_Vb_vsplat_R(8);
    const bool         dst_al   = (((uintptr_t) dst_ptr) & 127u) == 0;

    int i = nb;
    if (i & 1) {
        i -= 1;
        const HVX_Vector v0   = *(const HVX_UVector *) &src[i];
        const HVX_Vector vd   = Q6_V_vdelta_VV(v0, ctrl_s01);
        const HVX_Vector vq   = Q6_V_vror_VR(v0, 2);
        const HVX_Vector v_lo = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vq, v_0f), v_eight);
        const HVX_Vector v_hi = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(vq, 4), v_eight);
        const HVX_Vector v32  = Q6_V_lo_W(Q6_W_vshuff_VVR(v_hi, v_lo, -16));
        const HVX_Vector qh   = Q6_V_lo_W(Q6_Wh_vunpack_Vb(v32));
        const HVX_Vector res  = hvx_vec_mul_f16_f16(Q6_Vhf_equals_Vh(qh), vd);
        hvx_vec_store_u(dst_ptr + i * QK4_0, QK4_0 * sizeof(__fp16), res);
    }
    if (i & 2) {
        i -= 2;
        const HVX_Vector res = hvx_dequantize_q4_0_2blk_f16((const uint8_t *) &src[i], ctrl_qs, ctrl_s01, v_0f, v_eight);
        if (dst_al) {
            *(HVX_Vector *) (dst_ptr + i * QK4_0) = res;
        } else {
            *(HVX_UVector *) (dst_ptr + i * QK4_0) = res;
        }
    }
    if (dst_al) {
        for (i -= 4; i >= 0; i -= 4) {
            HVX_Vector r0, r1;
            hvx_dequantize_q4_0_4blk_f16((const uint8_t *) &src[i], ctrl_qs, ctrl_s01, ctrl_s23, v_0f, v_eight, &r0, &r1);
            HVX_Vector * vdst = (HVX_Vector *) (dst_ptr + i * QK4_0);
            vdst[0] = r0;
            vdst[1] = r1;
        }
    } else {
        for (i -= 4; i >= 0; i -= 4) {
            HVX_Vector r0, r1;
            hvx_dequantize_q4_0_4blk_f16((const uint8_t *) &src[i], ctrl_qs, ctrl_s01, ctrl_s23, v_0f, v_eight, &r0, &r1);
            *(HVX_UVector *) (dst_ptr + (i + 0) * QK4_0) = r0;
            *(HVX_UVector *) (dst_ptr + (i + 2) * QK4_0) = r1;
        }
    }
}

// Multi-row in-place Q4_0 -> FP16 dequantizer for 128B-aligned VTCM row blocks (e.g. FlashAttention).
// Hoists vdelta/vrdelta control vectors once across the block and pairs rows for HVX VLIW ILP.
static inline void hvx_dequantize_block_q4_0_f16(uint8_t * base, size_t row_stride, uint32_t nrows, uint32_t n) {
    assert((((uintptr_t) base) & 127u) == 0);
    assert((row_stride & 127u) == 0);

    const HVX_Vector ctrl_qs  = hvx_vmem(hvx_q4_0_ctrl_qs);
    const HVX_Vector ctrl_s01 = hvx_vmem(hvx_q4_0_ctrl_s01);
    const HVX_Vector ctrl_s23 = hvx_vmem(hvx_q4_0_ctrl_s23);
    const HVX_Vector v_0f     = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v_eight  = Q6_Vb_vsplat_R(8);

    if (n == 64) {
        uint32_t r = 0;
        for (; r + 1 < nrows; r += 2) {
            HVX_Vector * p0 = (HVX_Vector *) (base + r * row_stride);
            HVX_Vector * p1 = (HVX_Vector *) (base + (r + 1) * row_stride);
            const HVX_Vector v0 = p0[0];
            const HVX_Vector v1 = p1[0];
            const HVX_Vector s0   = Q6_V_vdelta_VV(v0, ctrl_s01);
            const HVX_Vector vq0  = Q6_V_vrdelta_VV(v0, ctrl_qs);
            const HVX_Vector s1   = Q6_V_vdelta_VV(v1, ctrl_s01);
            const HVX_Vector vq1  = Q6_V_vrdelta_VV(v1, ctrl_qs);
            const HVX_Vector lo0  = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vq0, v_0f), v_eight);
            const HVX_Vector hi0  = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(vq0, 4), v_eight);
            const HVX_Vector lo1  = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vq1, v_0f), v_eight);
            const HVX_Vector hi1  = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(vq1, 4), v_eight);
            const HVX_Vector qh0  = Q6_V_lo_W(Q6_Wh_vunpack_Vb(Q6_V_lo_W(Q6_W_vshuff_VVR(hi0, lo0, -16))));
            const HVX_Vector qh1  = Q6_V_lo_W(Q6_Wh_vunpack_Vb(Q6_V_lo_W(Q6_W_vshuff_VVR(hi1, lo1, -16))));
            p0[0] = hvx_vec_mul_f16_f16(Q6_Vhf_equals_Vh(qh0), s0);
            p1[0] = hvx_vec_mul_f16_f16(Q6_Vhf_equals_Vh(qh1), s1);
        }
        if (r < nrows) {
            HVX_Vector * p0 = (HVX_Vector *) (base + r * row_stride);
            p0[0] = hvx_dequantize_q4_0_2blk_f16((const uint8_t *) p0, ctrl_qs, ctrl_s01, v_0f, v_eight);
        }
        return;
    }

    if (n == 128) {
        uint32_t r = 0;
        for (; r + 1 < nrows; r += 2) {
            HVX_Vector * p0 = (HVX_Vector *) (base + r * row_stride);
            HVX_Vector * p1 = (HVX_Vector *) (base + (r + 1) * row_stride);
            const HVX_Vector w0a = p0[0];
            const HVX_Vector w0b = p1[0];
            HVX_Vector a0, a1, b0, b1;
            hvx_dequantize_q4_0_4blk_f16_vec(w0a, ctrl_qs, ctrl_s01, ctrl_s23, v_0f, v_eight, &a0, &a1);
            hvx_dequantize_q4_0_4blk_f16_vec(w0b, ctrl_qs, ctrl_s01, ctrl_s23, v_0f, v_eight, &b0, &b1);
            p0[0] = a0; p0[1] = a1;
            p1[0] = b0; p1[1] = b1;
        }
        if (r < nrows) {
            HVX_Vector * p0 = (HVX_Vector *) (base + r * row_stride);
            HVX_Vector a0, a1;
            hvx_dequantize_q4_0_4blk_f16_vec(p0[0], ctrl_qs, ctrl_s01, ctrl_s23, v_0f, v_eight, &a0, &a1);
            p0[0] = a0; p0[1] = a1;
        }
        return;
    }

    if (n == 256) {
        for (uint32_t r = 0; r < nrows; ++r) {
            HVX_Vector * p = (HVX_Vector *) (base + r * row_stride);
            const HVX_Vector w0 = p[0];
            const HVX_Vector w1 = p[1];
            HVX_Vector a0, a1, b0, b1;
            hvx_dequantize_q4_0_4blk_f16_vec(w0, ctrl_qs, ctrl_s01, ctrl_s23, v_0f, v_eight, &a0, &a1);
            hvx_dequantize_q4_0_4blk_f16_vec(Q6_V_valign_VVR(w1, w0, 72),
                                             ctrl_qs, ctrl_s01, ctrl_s23, v_0f, v_eight, &b0, &b1);
            p[0] = a0;
            p[1] = a1;
            p[2] = b0;
            p[3] = b1;
        }
        return;
    }

    const int nb = (int) (n / QK4_0);
    if (nb <= 0) {
        return;
    }
    for (uint32_t r = 0; r < nrows; ++r) {
        __fp16 * dst_ptr = (__fp16 *) (base + r * row_stride);
        const block_q4_0 * src = (const block_q4_0 *) dst_ptr;
        int i = nb;
        if (i & 1) {
            i -= 1;
            const HVX_Vector v0   = *(const HVX_UVector *) &src[i];
            const HVX_Vector vd   = Q6_V_vdelta_VV(v0, ctrl_s01);
            const HVX_Vector vq   = Q6_V_vror_VR(v0, 2);
            const HVX_Vector v_lo = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vq, v_0f), v_eight);
            const HVX_Vector v_hi = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(vq, 4), v_eight);
            const HVX_Vector v32  = Q6_V_lo_W(Q6_W_vshuff_VVR(v_hi, v_lo, -16));
            const HVX_Vector qh   = Q6_V_lo_W(Q6_Wh_vunpack_Vb(v32));
            const HVX_Vector res  = hvx_vec_mul_f16_f16(Q6_Vhf_equals_Vh(qh), vd);
            hvx_vec_store_u(dst_ptr + i * QK4_0, QK4_0 * sizeof(__fp16), res);
        }
        if (i & 2) {
            i -= 2;
            *(HVX_Vector *) (dst_ptr + i * QK4_0) = hvx_dequantize_q4_0_2blk_f16((const uint8_t *) &src[i], ctrl_qs, ctrl_s01, v_0f, v_eight);
        }
        for (i -= 4; i >= 0; i -= 4) {
            HVX_Vector r0, r1;
            hvx_dequantize_q4_0_4blk_f16((const uint8_t *) &src[i], ctrl_qs, ctrl_s01, ctrl_s23, v_0f, v_eight, &r0, &r1);
            HVX_Vector * vdst = (HVX_Vector *) (dst_ptr + i * QK4_0);
            vdst[0] = r0;
            vdst[1] = r1;
        }
    }
}

static __attribute__((noinline, unused)) void hvx_dequantize_q8_0_4blk_f32_loop(
        float * restrict dst_ptr, const uint8_t * restrict src_bytes, int n_groups) {
    const HVX_Vector     ctrl_qs  = hvx_vmem(hvx_q8_0_ctrl_qs012);
    const HVX_Vector     ctrl_s01 = hvx_vmem(hvx_q8_0_ctrl_s01);
    const HVX_Vector     ctrl_s23 = hvx_vmem(hvx_q8_0_ctrl_s23);
    const HVX_VectorPred q96      = Q6_Q_vsetq_R(96);

    for (int g = 0; g < n_groups; ++g) {
        const uint8_t * sptr = src_bytes + g * (4 * sizeof(block_q8_0));
        const HVX_Vector v0  = *(const HVX_UVector *) sptr;
        const HVX_Vector v1  = *(const HVX_UVector *) (sptr + 8);

        const HVX_Vector qs012 = Q6_V_vrdelta_VV(v0, ctrl_qs);
        const HVX_Vector s01   = Q6_V_vdelta_VV(v0, ctrl_s01);
        const HVX_Vector s23   = Q6_V_vdelta_VV(v0, ctrl_s23);
        const HVX_Vector qs    = Q6_V_vmux_QVV(q96, qs012, v1);

        const HVX_VectorPair sf01 = hvx_vec_f16_to_f32(s01);
        const HVX_VectorPair sf23 = hvx_vec_f16_to_f32(s23);

        const HVX_VectorPair p16  = Q6_Wh_vunpack_Vb(qs);
        const HVX_VectorPair p01  = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
        const HVX_VectorPair p23  = Q6_Ww_vunpack_Vh(Q6_V_hi_W(p16));

        float * out = dst_ptr + g * (4 * QK8_0);
        hvx_vmem(out +  0) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_lo_W(p01)), Q6_V_lo_W(sf01));
        hvx_vmem(out + 32) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_hi_W(p01)), Q6_V_hi_W(sf01));
        hvx_vmem(out + 64) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_lo_W(p23)), Q6_V_lo_W(sf23));
        hvx_vmem(out + 96) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_hi_W(p23)), Q6_V_hi_W(sf23));
    }
}

static inline void hvx_dequantize_row_flat_q8_0_f32(float * restrict dst_ptr, const void * restrict src_ptr, uint32_t n) {
    const int nb = (int) (n / QK8_0);
    const block_q8_0 * src = (const block_q8_0 *) src_ptr;

    const int n_groups = nb / 4;
    if (n_groups > 0) {
        hvx_dequantize_q8_0_4blk_f32_loop(dst_ptr, (const uint8_t *) src_ptr, n_groups);
    }

    for (int i = n_groups * 4; i < nb; i++) {
        HVX_Vector vd_f16     = Q6_Vh_vsplat_R(*(const int16_t *) &src[i].d);
        HVX_VectorPair vp_f32 = hvx_vec_f16_to_f32(vd_f16);
        HVX_Vector vd         = Q6_V_lo_W(vp_f32);

        HVX_Vector vq_i8 = *(const HVX_UVector *) src[i].qs;

        HVX_VectorPair p16   = Q6_Wh_vunpack_Vb(vq_i8);
        HVX_Vector     v_i16 = Q6_V_lo_W(p16);
        HVX_VectorPair p32   = Q6_Ww_vunpack_Vh(v_i16);
        HVX_Vector     v_i32 = Q6_V_lo_W(p32);

        HVX_Vector v_f32 = Q6_Vsf_equals_Vw(v_i32);
        HVX_Vector res   = hvx_vec_mul_f32_f32(v_f32, vd);

        float * block_dst = dst_ptr + i * QK8_0;
        hvx_vmem(block_dst) = res;
    }
}

// Avoids Hexagon Clang-21 software-pipeliner qf32/sf epilogue miscompilation on small
// loop counts (e.g. nvec2 == 2 for ne00 == 128) by handling the 0..3 remainder straight-line.
static __attribute__((noinline, unused)) void hvx_dequantize_row_flat_f16_f32_aligned(
        float * restrict dst_ptr, const _Float16 * restrict src, uint32_t nvec2) {
    uint32_t i = 0;
    for (; i + 4u <= nvec2; i += 4u) {
        const HVX_Vector     s0 = hvx_vmem(src + (i + 0u) * (2u * VLEN_FP32));
        const HVX_Vector     s1 = hvx_vmem(src + (i + 1u) * (2u * VLEN_FP32));
        const HVX_Vector     s2 = hvx_vmem(src + (i + 2u) * (2u * VLEN_FP32));
        const HVX_Vector     s3 = hvx_vmem(src + (i + 3u) * (2u * VLEN_FP32));
        const HVX_VectorPair p0 = hvx_vec_f16_to_f32(s0);
        const HVX_VectorPair p1 = hvx_vec_f16_to_f32(s1);
        const HVX_VectorPair p2 = hvx_vec_f16_to_f32(s2);
        const HVX_VectorPair p3 = hvx_vec_f16_to_f32(s3);
        hvx_vmem(dst_ptr + (i + 0u) * (2u * VLEN_FP32) + 0u)        = Q6_V_lo_W(p0);
        hvx_vmem(dst_ptr + (i + 0u) * (2u * VLEN_FP32) + VLEN_FP32) = Q6_V_hi_W(p0);
        hvx_vmem(dst_ptr + (i + 1u) * (2u * VLEN_FP32) + 0u)        = Q6_V_lo_W(p1);
        hvx_vmem(dst_ptr + (i + 1u) * (2u * VLEN_FP32) + VLEN_FP32) = Q6_V_hi_W(p1);
        hvx_vmem(dst_ptr + (i + 2u) * (2u * VLEN_FP32) + 0u)        = Q6_V_lo_W(p2);
        hvx_vmem(dst_ptr + (i + 2u) * (2u * VLEN_FP32) + VLEN_FP32) = Q6_V_hi_W(p2);
        hvx_vmem(dst_ptr + (i + 3u) * (2u * VLEN_FP32) + 0u)        = Q6_V_lo_W(p3);
        hvx_vmem(dst_ptr + (i + 3u) * (2u * VLEN_FP32) + VLEN_FP32) = Q6_V_hi_W(p3);
    }
    if (i + 2u <= nvec2) {
        const HVX_Vector     s0 = hvx_vmem(src + (i + 0u) * (2u * VLEN_FP32));
        const HVX_Vector     s1 = hvx_vmem(src + (i + 1u) * (2u * VLEN_FP32));
        const HVX_VectorPair p0 = hvx_vec_f16_to_f32(s0);
        const HVX_VectorPair p1 = hvx_vec_f16_to_f32(s1);
        hvx_vmem(dst_ptr + (i + 0u) * (2u * VLEN_FP32) + 0u)        = Q6_V_lo_W(p0);
        hvx_vmem(dst_ptr + (i + 0u) * (2u * VLEN_FP32) + VLEN_FP32) = Q6_V_hi_W(p0);
        hvx_vmem(dst_ptr + (i + 1u) * (2u * VLEN_FP32) + 0u)        = Q6_V_lo_W(p1);
        hvx_vmem(dst_ptr + (i + 1u) * (2u * VLEN_FP32) + VLEN_FP32) = Q6_V_hi_W(p1);
        i += 2u;
    }
    if (i < nvec2) {
        const HVX_Vector     s0 = hvx_vmem(src + i * (2u * VLEN_FP32));
        const HVX_VectorPair p0 = hvx_vec_f16_to_f32(s0);
        hvx_vmem(dst_ptr + i * (2u * VLEN_FP32) + 0u)        = Q6_V_lo_W(p0);
        hvx_vmem(dst_ptr + i * (2u * VLEN_FP32) + VLEN_FP32) = Q6_V_hi_W(p0);
    }
}

static __attribute__((noinline, unused)) void hvx_dequantize_row_flat_f16_f32_unaligned(
        float * restrict dst_ptr, const _Float16 * restrict src, uint32_t nvec2) {
    uint32_t i = 0;
    for (; i + 4u <= nvec2; i += 4u) {
        const HVX_Vector     s0 = *(const HVX_UVector *) (src + (i + 0u) * (2u * VLEN_FP32));
        const HVX_Vector     s1 = *(const HVX_UVector *) (src + (i + 1u) * (2u * VLEN_FP32));
        const HVX_Vector     s2 = *(const HVX_UVector *) (src + (i + 2u) * (2u * VLEN_FP32));
        const HVX_Vector     s3 = *(const HVX_UVector *) (src + (i + 3u) * (2u * VLEN_FP32));
        const HVX_VectorPair p0 = hvx_vec_f16_to_f32(s0);
        const HVX_VectorPair p1 = hvx_vec_f16_to_f32(s1);
        const HVX_VectorPair p2 = hvx_vec_f16_to_f32(s2);
        const HVX_VectorPair p3 = hvx_vec_f16_to_f32(s3);
        hvx_vmem(dst_ptr + (i + 0u) * (2u * VLEN_FP32) + 0u)        = Q6_V_lo_W(p0);
        hvx_vmem(dst_ptr + (i + 0u) * (2u * VLEN_FP32) + VLEN_FP32) = Q6_V_hi_W(p0);
        hvx_vmem(dst_ptr + (i + 1u) * (2u * VLEN_FP32) + 0u)        = Q6_V_lo_W(p1);
        hvx_vmem(dst_ptr + (i + 1u) * (2u * VLEN_FP32) + VLEN_FP32) = Q6_V_hi_W(p1);
        hvx_vmem(dst_ptr + (i + 2u) * (2u * VLEN_FP32) + 0u)        = Q6_V_lo_W(p2);
        hvx_vmem(dst_ptr + (i + 2u) * (2u * VLEN_FP32) + VLEN_FP32) = Q6_V_hi_W(p2);
        hvx_vmem(dst_ptr + (i + 3u) * (2u * VLEN_FP32) + 0u)        = Q6_V_lo_W(p3);
        hvx_vmem(dst_ptr + (i + 3u) * (2u * VLEN_FP32) + VLEN_FP32) = Q6_V_hi_W(p3);
    }
    if (i + 2u <= nvec2) {
        const HVX_Vector     s0 = *(const HVX_UVector *) (src + (i + 0u) * (2u * VLEN_FP32));
        const HVX_Vector     s1 = *(const HVX_UVector *) (src + (i + 1u) * (2u * VLEN_FP32));
        const HVX_VectorPair p0 = hvx_vec_f16_to_f32(s0);
        const HVX_VectorPair p1 = hvx_vec_f16_to_f32(s1);
        hvx_vmem(dst_ptr + (i + 0u) * (2u * VLEN_FP32) + 0u)        = Q6_V_lo_W(p0);
        hvx_vmem(dst_ptr + (i + 0u) * (2u * VLEN_FP32) + VLEN_FP32) = Q6_V_hi_W(p0);
        hvx_vmem(dst_ptr + (i + 1u) * (2u * VLEN_FP32) + 0u)        = Q6_V_lo_W(p1);
        hvx_vmem(dst_ptr + (i + 1u) * (2u * VLEN_FP32) + VLEN_FP32) = Q6_V_hi_W(p1);
        i += 2u;
    }
    if (i < nvec2) {
        const HVX_Vector     s0 = *(const HVX_UVector *) (src + i * (2u * VLEN_FP32));
        const HVX_VectorPair p0 = hvx_vec_f16_to_f32(s0);
        hvx_vmem(dst_ptr + i * (2u * VLEN_FP32) + 0u)        = Q6_V_lo_W(p0);
        hvx_vmem(dst_ptr + i * (2u * VLEN_FP32) + VLEN_FP32) = Q6_V_hi_W(p0);
    }
}

static inline void hvx_dequantize_row_flat_f16_f32(float * restrict dst_ptr, const void * restrict src_ptr, uint32_t n) {
    const uint32_t nvec2 = n / (2 * VLEN_FP32);
    const uint32_t rem   = n - nvec2 * (2 * VLEN_FP32);
    const _Float16 * restrict src = (const _Float16 *) src_ptr;

    if (nvec2 > 0) {
        if (((uintptr_t) src & (VLEN - 1u)) == 0u) {
            hvx_dequantize_row_flat_f16_f32_aligned(dst_ptr, src, nvec2);
        } else {
            hvx_dequantize_row_flat_f16_f32_unaligned(dst_ptr, src, nvec2);
        }
    }

    uint32_t off = nvec2 * (2 * VLEN_FP32);
    if (rem >= VLEN_FP32) {
        HVX_Vector v_f16 = *(const HVX_UVector *) (src + off);
        HVX_VectorPair vp_f32 = hvx_vec_f16_to_f32(v_f16);
        hvx_vmem(dst_ptr + off) = Q6_V_lo_W(vp_f32);
        off += VLEN_FP32;
    }
    const uint32_t nloe = n - off;
    if (nloe) {
        HVX_Vector v_f16 = *(const HVX_UVector *) (src + off);
        HVX_VectorPair vp_f32 = hvx_vec_f16_to_f32(v_f16);
        hvx_vec_store_a(dst_ptr + off, nloe * sizeof(float), Q6_V_lo_W(vp_f32));
    }
}

static inline void hvx_dequantize_row_flat_bf16_f32(float * restrict dst_ptr, const void * restrict src_ptr, uint32_t n) {
    const uint32_t nvec = n / VLEN_FP32;
    const uint32_t nloe = n % VLEN_FP32;
    const uint16_t * src = (const uint16_t *) src_ptr;

    for (uint32_t i = 0; i < nvec; i++) {
        HVX_Vector v_bf16 = *(const HVX_UVector *) (src + i * VLEN_FP32);
        HVX_VectorPair p = Q6_Ww_vunpack_Vh(v_bf16);
        HVX_Vector res = Q6_Vw_vasl_VwR(Q6_V_lo_W(p), 16);

        hvx_vmem(dst_ptr + i * VLEN_FP32) = res;
    }

    if (nloe) {
        HVX_Vector v_bf16 = *(const HVX_UVector *) (src + nvec * VLEN_FP32);
        HVX_VectorPair p = Q6_Ww_vunpack_Vh(v_bf16);
        HVX_Vector res = Q6_Vw_vasl_VwR(Q6_V_lo_W(p), 16);

        hvx_vec_store_a(dst_ptr + nvec * VLEN_FP32, nloe * sizeof(float), res);
    }
}

static inline void hvx_dequantize_row_flat_q1_0_f32(float * restrict dst_ptr, const void * restrict src_ptr, uint32_t n) {
    static const uint32_t __attribute__((aligned(128))) bit_mask[32] = {
        1u <<  0, 1u <<  1, 1u <<  2, 1u <<  3, 1u <<  4, 1u <<  5, 1u <<  6, 1u <<  7,
        1u <<  8, 1u <<  9, 1u << 10, 1u << 11, 1u << 12, 1u << 13, 1u << 14, 1u << 15,
        1u << 16, 1u << 17, 1u << 18, 1u << 19, 1u << 20, 1u << 21, 1u << 22, 1u << 23,
        1u << 24, 1u << 25, 1u << 26, 1u << 27, 1u << 28, 1u << 29, 1u << 30, 1u << 31,
    };
    const int nb = n / QK1_0;
    const block_q1_0 * src = (const block_q1_0 *) src_ptr;
    const HVX_Vector v_bit_mask = *(const HVX_Vector *) bit_mask;
    const HVX_Vector v_zero     = Q6_V_vzero();
    const HVX_Vector v_sign_bit = Q6_V_vsplat_R(0x80000000);

    for (int i = 0; i < nb; i++) {
        HVX_Vector vd_f16 = Q6_Vh_vsplat_R(*(const int16_t *) &src[i].d);
        HVX_Vector vd     = Q6_V_lo_W(hvx_vec_f16_to_f32(vd_f16));
        HVX_Vector neg_vd = Q6_V_vxor_VV(vd, v_sign_bit);
        HVX_Vector v_qs   = *(const HVX_UVector *) src[i].qs;

        float * block_dst = dst_ptr + i * QK1_0;
        #pragma unroll
        for (int q = 0; q < 4; q++) {
            HVX_Vector v_bits = hvx_vec_repl_u32(q == 0 ? v_qs : Q6_V_vror_VR(v_qs, 4 * q));
            HVX_VectorPred q_zero = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(v_bits, v_bit_mask), v_zero);
            hvx_vmem(block_dst + q * 32) = Q6_V_vmux_QVV(q_zero, neg_vd, vd);
        }
    }
}

static inline void hvx_dequantize_row_flat_q2_0_f32(float * restrict dst_ptr, const void * restrict src_ptr, uint32_t n) {
    const int nb = n / QK2_0;
    const block_q2_0 * src = (const block_q2_0 *) src_ptr;
    const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector v_one   = Q6_Vb_vsplat_R(1);

    for (int i = 0; i < nb; i++) {
        HVX_Vector vd_f16 = Q6_Vh_vsplat_R(*(const int16_t *) &src[i].d);
        HVX_Vector vd     = Q6_V_lo_W(hvx_vec_f16_to_f32(vd_f16));

        HVX_Vector vq  = *(const HVX_UVector *) src[i].qs;
        HVX_Vector v0  = Q6_V_vand_VV(vq, mask_03);
        HVX_Vector v1  = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(vq, 2), mask_03);
        HVX_Vector v2  = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(vq, 4), mask_03);
        HVX_Vector v3  = Q6_Vub_vlsr_VubR(vq, 6);

        HVX_Vector v01 = Q6_V_lo_W(Q6_W_vshuff_VVR(v1, v0, -1));
        HVX_Vector v23 = Q6_V_lo_W(Q6_W_vshuff_VVR(v3, v2, -1));
        HVX_Vector v64 = Q6_Vb_vsub_VbVb(Q6_V_lo_W(Q6_W_vshuff_VVR(v23, v01, -2)), v_one);

        HVX_VectorPair p16 = Q6_Wh_vunpack_Vb(v64);
        HVX_VectorPair p32 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));

        float * block_dst = dst_ptr + i * QK2_0;
        hvx_vmem(block_dst + 0)  = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_lo_W(p32)), vd);
        hvx_vmem(block_dst + 32) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_hi_W(p32)), vd);
    }
}

static inline void hvx_dequantize_row_flat_iq2_nl_f32(float * restrict dst_ptr, const void * restrict src_ptr, uint32_t n) {
    const uint32_t nb = n / QK2_NL;
    const block_iq2_nl * restrict src = (const block_iq2_nl *) src_ptr;
    for (uint32_t i = 0; i < nb; ++i) {
        const float d = GGML_FP16_TO_FP32(src[i].d);
        float * restrict out = dst_ptr + i * QK2_NL;
        for (uint32_t g = 0; g < 8; ++g) {
            const uint8_t b = src[i].qs[g];
            out[4 * g + 0] = d * (float) hvx_iq2_nl_kvals[(b >> 0) & 3u];
            out[4 * g + 1] = d * (float) hvx_iq2_nl_kvals[(b >> 2) & 3u];
            out[4 * g + 2] = d * (float) hvx_iq2_nl_kvals[(b >> 4) & 3u];
            out[4 * g + 3] = d * (float) hvx_iq2_nl_kvals[(b >> 6) & 3u];
        }
    }
}

static inline void hvx_dequantize_row_flat_iq3_nl_f32(float * restrict dst_ptr, const void * restrict src_ptr, uint32_t n) {
    const uint32_t nb = n / QK3_NL;
    const block_iq3_nl * restrict src = (const block_iq3_nl *) src_ptr;
    for (uint32_t i = 0; i < nb; ++i) {
        const float d = GGML_FP16_TO_FP32(src[i].d);
        float * restrict out = dst_ptr + i * QK3_NL;
        for (uint32_t j = 0; j < QK3_NL; ++j) {
            const uint8_t lo2 = (src[i].qs[j >> 2] >> (2 * (j & 3))) & 3u;
            const uint8_t hi1 = (src[i].qh[j >> 3] >> (j & 7)) & 1u;
            out[j] = d * (float) hvx_iq3_nl_kvals[lo2 | (hi1 << 2)];
        }
    }
}

// Load 4 * n_words bytes (n_words in [1, 32]) strictly in-bounds into bytes [0 .. 4*n_words - 1]
// without touching the stack (0 vmem(r29) spills, 0 OOB reads) for small rows (< 128 B total).
static inline HVX_Vector hvx_load_words_inbounds(const uint8_t * restrict src, uint32_t n_words) {
    HVX_Vector v = Q6_V_vzero();
    for (uint32_t k = n_words; k > 0u; --k) {
        uint32_t w;
        memcpy(&w, src + (k - 1u) * 4u, sizeof(w));
        v = Q6_V_vror_VR(v, 124);
        v = Q6_Vw_vinsert_VwR(v, (int32_t) w);
    }
    return v;
}

// Convert 128 signed int8 kvals + 128 UE5M3 scale bytes -> 4 x 32 IEEE FP32 outputs (bit-exact).
// All signed int8 values [-127, +127] and UE5M3 scales are exact in FP16, so widening
// FP16 x FP16 -> FP32 matches (float)d_f16 * (float)kval to 0 ULP while halving epilogue ops.
static inline void hvx_dequantize_g16_8blk_store_f32(
        float * restrict out, HVX_Vector v128, HVX_Vector v_d_u8) {
    const HVX_VectorPair d_u16  = Q6_Wuh_vunpack_Vub(v_d_u8);
    const HVX_Vector     s01_hf = Q6_Vh_vasl_VhR(Q6_V_lo_W(d_u16), 7);
    const HVX_Vector     s23_hf = Q6_Vh_vasl_VhR(Q6_V_hi_W(d_u16), 7);

    const HVX_VectorPair p16    = Q6_Wh_vunpack_Vb(v128);
    const HVX_Vector     k01_hf = Q6_Vhf_equals_Vh(Q6_V_lo_W(p16));
    const HVX_Vector     k23_hf = Q6_Vhf_equals_Vh(Q6_V_hi_W(p16));

#if __HVX_ARCH__ >= 79
    const HVX_VectorPair m01 = Q6_Wsf_vmpy_VhfVhf(k01_hf, s01_hf);
    const HVX_VectorPair m23 = Q6_Wsf_vmpy_VhfVhf(k23_hf, s23_hf);
    const HVX_VectorPair o01 = Q6_W_vshuff_VVR(Q6_V_hi_W(m01), Q6_V_lo_W(m01), -4);
    const HVX_VectorPair o23 = Q6_W_vshuff_VVR(Q6_V_hi_W(m23), Q6_V_lo_W(m23), -4);
#else
    // On HVX < v79, Q6_Vsf_equals_Vqf32(Q6_Wqf32_vmpy_VhfVhf) leaves deterministic QF32
    // guard-bit noise in LSBs [3:0] (up to +0x8 on FP16 subnormals). Because int8 (<=7b)
    // x UE5M3 (<=4b) has <=11 significant mantissa bits, IEEE FP32 bits [12:0] are always 0;
    // clearing bits [3:0] restores 0-ULP bit-exact parity across all 63,488 finite pairs.
    const HVX_Vector     qf_mask = Q6_V_vsplat_R(~0x0f);
    const HVX_VectorPair q01 = Q6_Wqf32_vmpy_VhfVhf(k01_hf, s01_hf);
    const HVX_VectorPair q23 = Q6_Wqf32_vmpy_VhfVhf(k23_hf, s23_hf);
    const HVX_VectorPair o01 = Q6_W_vshuff_VVR(
        Q6_V_vand_VV(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(q01)), qf_mask),
        Q6_V_vand_VV(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(q01)), qf_mask), -4);
    const HVX_VectorPair o23 = Q6_W_vshuff_VVR(
        Q6_V_vand_VV(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(q23)), qf_mask),
        Q6_V_vand_VV(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(q23)), qf_mask), -4);
#endif

    *(HVX_UVector *) (out +  0) = Q6_V_lo_W(o01);
    *(HVX_UVector *) (out + 32) = Q6_V_hi_W(o01);
    *(HVX_UVector *) (out + 64) = Q6_V_lo_W(o23);
    *(HVX_UVector *) (out + 96) = Q6_V_hi_W(o23);
}

static inline void hvx_dequantize_iq2_nl_g16_8blk_f32_vec(
        float * restrict out, HVX_Vector v0,
        HVX_Vector ctrl_d, HVX_Vector ctrl_qs, HVX_Vector mask_03, HVX_Vector v_lut) {
    const HVX_Vector v_d  = Q6_V_vdelta_VV(v0, ctrl_d);
    const HVX_Vector vq   = Q6_V_vrdelta_VV(v0, ctrl_qs);

    const HVX_Vector q0   = Q6_V_vand_VV(vq, mask_03);
    const HVX_Vector q1   = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(vq, 2), mask_03);
    const HVX_Vector q2   = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(vq, 4), mask_03);
    const HVX_Vector q3   = Q6_Vub_vlsr_VubR(vq, 6);

    const HVX_Vector q01  = Q6_V_lo_W(Q6_W_vshuff_VVR(q1, q0, -1));
    const HVX_Vector q23  = Q6_V_lo_W(Q6_W_vshuff_VVR(q3, q2, -1));
    const HVX_Vector idx  = Q6_V_lo_W(Q6_W_vshuff_VVR(q23, q01, -2));
    const HVX_Vector v128 = Q6_Vb_vlut32_VbVbI(idx, v_lut, 0);

    hvx_dequantize_g16_8blk_store_f32(out, v128, v_d);
}

// Pure-HVX 8-block IQ2_NL_G16 -> F32 loop (strictly in-bounds of nb * 5 bytes, 0 spills).
static __attribute__((noinline, unused)) uint32_t hvx_dequantize_iq2_nl_g16_8blk_f32_loop(
        float * restrict dst_ptr, const uint8_t * restrict src_bytes, uint32_t nb) {
    const HVX_Vector ctrl_d  = hvx_vmem(hvx_iq2_nl_g16_ctrl_d);
    const HVX_Vector ctrl_qs = hvx_vmem(hvx_iq2_nl_g16_ctrl_qs);
    const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector v_lut   = hvx_vmem(hvx_iq2_nl_lut);

    const uint32_t blk_sz = (uint32_t) sizeof(block_iq2_nl_g16); // 5 B
    const uint32_t min_nb = (128u + blk_sz - 1u) / blk_sz;       // 26 blocks (130 B >= 128 B)
    uint32_t i = 0u;

    if (nb >= min_nb) {
        const size_t total_bytes = (size_t) nb * blk_sz;
        for (; i + min_nb <= nb; i += 8u) {
            const HVX_Vector v0 = *(const HVX_UVector *) (src_bytes + (size_t) i * blk_sz);
            hvx_dequantize_iq2_nl_g16_8blk_f32_vec(dst_ptr + i * QK2_NL_G16, v0, ctrl_d, ctrl_qs, mask_03, v_lut);
        }
        if (i + 8u <= nb) {
            const size_t     tail_base = total_bytes - 128u;
            const HVX_Vector v_end     = *(const HVX_UVector *) (src_bytes + tail_base);
            for (; i + 8u <= nb; i += 8u) {
                const uint32_t   off = (uint32_t) ((size_t) i * blk_sz - tail_base);
                const HVX_Vector v0  = Q6_V_vror_VR(v_end, (int32_t) off);
                hvx_dequantize_iq2_nl_g16_8blk_f32_vec(dst_ptr + i * QK2_NL_G16, v0, ctrl_d, ctrl_qs, mask_03, v_lut);
            }
        }
    } else {
        for (; i + 8u <= nb; i += 8u) {
            const HVX_Vector v0 = hvx_load_words_inbounds(src_bytes + (size_t) i * blk_sz, (8u * blk_sz) / 4u);
            hvx_dequantize_iq2_nl_g16_8blk_f32_vec(dst_ptr + i * QK2_NL_G16, v0, ctrl_d, ctrl_qs, mask_03, v_lut);
        }
    }
    return i;
}

static inline void hvx_dequantize_row_flat_iq2_nl_g16_f32(float * restrict dst_ptr, const void * restrict src_ptr, uint32_t n) {
    const uint32_t nb = n / QK2_NL_G16;
    const block_iq2_nl_g16 * restrict src = (const block_iq2_nl_g16 *) src_ptr;

    uint32_t i = 0u;
    if (nb >= 8u) {
        i = hvx_dequantize_iq2_nl_g16_8blk_f32_loop(dst_ptr, (const uint8_t *) src_ptr, nb);
    }
    for (; i < nb; ++i) {
        const float d = hvx_ue5m3_to_fp32(src[i].d);
        float * restrict out = dst_ptr + i * QK2_NL_G16;
        for (uint32_t g = 0; g < 4u; ++g) {
            const uint8_t b = src[i].qs[g];
            out[4u * g + 0u] = d * (float) hvx_iq2_nl_kvals[(b >> 0) & 3u];
            out[4u * g + 1u] = d * (float) hvx_iq2_nl_kvals[(b >> 2) & 3u];
            out[4u * g + 2u] = d * (float) hvx_iq2_nl_kvals[(b >> 4) & 3u];
            out[4u * g + 3u] = d * (float) hvx_iq2_nl_kvals[(b >> 6) & 3u];
        }
    }
}

static inline void hvx_dequantize_iq3_nl_g16_8blk_f32_vec(
        float * restrict out, HVX_Vector v0,
        HVX_Vector ctrl_d, HVX_Vector ctrl_qs, HVX_Vector ctrl_qh,
        HVX_Vector mask_03, HVX_Vector v_bit8, HVX_Vector v_zero, HVX_Vector v_4, HVX_Vector v_lut) {
    const HVX_Vector v_d  = Q6_V_vdelta_VV(v0, ctrl_d);
    const HVX_Vector vq   = Q6_V_vrdelta_VV(v0, ctrl_qs);
    const HVX_Vector v_qh = Q6_V_vdelta_VV(v0, ctrl_qh);

    const HVX_Vector q0   = Q6_V_vand_VV(vq, mask_03);
    const HVX_Vector q1   = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(vq, 2), mask_03);
    const HVX_Vector q2   = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(vq, 4), mask_03);
    const HVX_Vector q3   = Q6_Vub_vlsr_VubR(vq, 6);

    const HVX_Vector q01  = Q6_V_lo_W(Q6_W_vshuff_VVR(q1, q0, -1));
    const HVX_Vector q23  = Q6_V_lo_W(Q6_W_vshuff_VVR(q3, q2, -1));
    const HVX_Vector lo2  = Q6_V_lo_W(Q6_W_vshuff_VVR(q23, q01, -2));

    const HVX_VectorPred q_hi0 = Q6_Q_vcmp_eq_VbVb(Q6_V_vand_VV(v_qh, v_bit8), v_zero);
    const HVX_Vector     idx   = Q6_V_vor_VV(lo2, Q6_V_vmux_QVV(q_hi0, v_zero, v_4));
    const HVX_Vector     v128  = Q6_Vb_vlut32_VbVbI(idx, v_lut, 0);

    hvx_dequantize_g16_8blk_store_f32(out, v128, v_d);
}

// Pure-HVX 8-block IQ3_NL_G16 -> F32 loop (strictly in-bounds of nb * 7 bytes, 0 spills).
static __attribute__((noinline, unused)) uint32_t hvx_dequantize_iq3_nl_g16_8blk_f32_loop(
        float * restrict dst_ptr, const uint8_t * restrict src_bytes, uint32_t nb) {
    const HVX_Vector ctrl_d  = hvx_vmem(hvx_iq3_nl_g16_ctrl_d);
    const HVX_Vector ctrl_qs = hvx_vmem(hvx_iq3_nl_g16_ctrl_qs);
    const HVX_Vector ctrl_qh = hvx_vmem(hvx_iq3_nl_g16_ctrl_qh);
    const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector v_bit8  = Q6_V_lo_W(Q6_W_vshuff_VVR(
        Q6_V_vsplat_R((int32_t) 0x80402010u), Q6_V_vsplat_R(0x08040201), -4));
    const HVX_Vector v_zero  = Q6_V_vzero();
    const HVX_Vector v_4     = Q6_Vb_vsplat_R(4);
    const HVX_Vector v_lut   = hvx_vmem(hvx_iq3_nl_lut);

    const uint32_t blk_sz = (uint32_t) sizeof(block_iq3_nl_g16); // 7 B
    const uint32_t min_nb = (128u + blk_sz - 1u) / blk_sz;       // 19 blocks (133 B >= 128 B)
    uint32_t i = 0u;

    if (nb >= min_nb) {
        const size_t total_bytes = (size_t) nb * blk_sz;
        for (; i + min_nb <= nb; i += 8u) {
            const HVX_Vector v0 = *(const HVX_UVector *) (src_bytes + (size_t) i * blk_sz);
            hvx_dequantize_iq3_nl_g16_8blk_f32_vec(
                dst_ptr + i * QK3_NL_G16, v0, ctrl_d, ctrl_qs, ctrl_qh, mask_03, v_bit8, v_zero, v_4, v_lut);
        }
        if (i + 8u <= nb) {
            const size_t     tail_base = total_bytes - 128u;
            const HVX_Vector v_end     = *(const HVX_UVector *) (src_bytes + tail_base);
            for (; i + 8u <= nb; i += 8u) {
                const uint32_t   off = (uint32_t) ((size_t) i * blk_sz - tail_base);
                const HVX_Vector v0  = Q6_V_vror_VR(v_end, (int32_t) off);
                hvx_dequantize_iq3_nl_g16_8blk_f32_vec(
                    dst_ptr + i * QK3_NL_G16, v0, ctrl_d, ctrl_qs, ctrl_qh, mask_03, v_bit8, v_zero, v_4, v_lut);
            }
        }
    } else {
        for (; i + 8u <= nb; i += 8u) {
            const HVX_Vector v0 = hvx_load_words_inbounds(src_bytes + (size_t) i * blk_sz, (8u * blk_sz) / 4u);
            hvx_dequantize_iq3_nl_g16_8blk_f32_vec(
                dst_ptr + i * QK3_NL_G16, v0, ctrl_d, ctrl_qs, ctrl_qh, mask_03, v_bit8, v_zero, v_4, v_lut);
        }
    }
    return i;
}

static inline void hvx_dequantize_row_flat_iq3_nl_g16_f32(float * restrict dst_ptr, const void * restrict src_ptr, uint32_t n) {
    const uint32_t nb = n / QK3_NL_G16;
    const block_iq3_nl_g16 * restrict src = (const block_iq3_nl_g16 *) src_ptr;

    uint32_t i = 0u;
    if (nb >= 8u) {
        i = hvx_dequantize_iq3_nl_g16_8blk_f32_loop(dst_ptr, (const uint8_t *) src_ptr, nb);
    }
    for (; i < nb; ++i) {
        const float d = hvx_ue5m3_to_fp32(src[i].d);
        float * restrict out = dst_ptr + i * QK3_NL_G16;
        for (uint32_t j = 0; j < QK3_NL_G16; ++j) {
            const uint8_t lo2 = (src[i].qs[j >> 2] >> (2 * (j & 3))) & 3u;
            const uint8_t hi1 = (src[i].qs[4 + (j >> 3)] >> (j & 7)) & 1u;
            out[j] = d * (float) hvx_iq3_nl_kvals[lo2 | (hi1 << 2)];
        }
    }
}

static inline void hvx_dequantize_iq5_nl_g16_8blk_f32_vec(
        float * restrict out, HVX_Vector v0,
        HVX_Vector ctrl_d, HVX_Vector ctrl_ql, HVX_Vector ctrl_qh,
        HVX_Vector v_0f, HVX_Vector v_bit8, HVX_Vector v_zero, HVX_Vector v_16, HVX_Vector v_lut) {
    const HVX_Vector v_d  = Q6_V_vdelta_VV(v0, ctrl_d);
    const HVX_Vector v_ql = Q6_V_vrdelta_VV(v0, ctrl_ql);
    const HVX_Vector v_qh = Q6_V_vdelta_VV(v0, ctrl_qh);

    const HVX_Vector lo   = Q6_V_vand_VV(v_ql, v_0f);
    const HVX_Vector hi   = Q6_Vub_vlsr_VubR(v_ql, 4);
    const HVX_Vector lo4  = Q6_V_lo_W(Q6_W_vshuff_VVR(hi, lo, -1));

    const HVX_VectorPred q_hi0 = Q6_Q_vcmp_eq_VbVb(Q6_V_vand_VV(v_qh, v_bit8), v_zero);
    const HVX_Vector     idx   = Q6_V_vor_VV(lo4, Q6_V_vmux_QVV(q_hi0, v_zero, v_16));
    const HVX_Vector     v128  = Q6_Vb_vlut32_VbVbI(idx, v_lut, 0);

    hvx_dequantize_g16_8blk_store_f32(out, v128, v_d);
}

// Pure-HVX 8-block IQ5_NL_G16 -> F32 loop (strictly in-bounds of nb * 11 bytes, 0 spills).
static __attribute__((noinline, unused)) uint32_t hvx_dequantize_iq5_nl_g16_8blk_f32_loop(
        float * restrict dst_ptr, const uint8_t * restrict src_bytes, uint32_t nb) {
    const HVX_Vector ctrl_d  = hvx_vmem(hvx_iq5_nl_g16_ctrl_d);
    const HVX_Vector ctrl_ql = hvx_vmem(hvx_iq5_nl_g16_ctrl_ql);
    const HVX_Vector ctrl_qh = hvx_vmem(hvx_iq5_nl_g16_ctrl_qh);
    const HVX_Vector v_0f    = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v_bit8  = Q6_V_lo_W(Q6_W_vshuff_VVR(
        Q6_V_vsplat_R((int32_t) 0x80402010u), Q6_V_vsplat_R(0x08040201), -4));
    const HVX_Vector v_zero  = Q6_V_vzero();
    const HVX_Vector v_16    = Q6_Vb_vsplat_R(16);
    const HVX_Vector v_lut   = hvx_vmem(hvx_iq5_nl_lut);

    const uint32_t blk_sz = (uint32_t) sizeof(block_iq5_nl_g16); // 11 B
    const uint32_t min_nb = (128u + blk_sz - 1u) / blk_sz;       // 12 blocks (132 B >= 128 B)
    uint32_t i = 0u;

    if (nb >= min_nb) {
        const size_t total_bytes = (size_t) nb * blk_sz;
        for (; i + min_nb <= nb; i += 8u) {
            const HVX_Vector v0 = *(const HVX_UVector *) (src_bytes + (size_t) i * blk_sz);
            hvx_dequantize_iq5_nl_g16_8blk_f32_vec(
                dst_ptr + i * QK5_NL_G16, v0, ctrl_d, ctrl_ql, ctrl_qh, v_0f, v_bit8, v_zero, v_16, v_lut);
        }
        if (i + 8u <= nb) {
            const size_t     tail_base = total_bytes - 128u;
            const HVX_Vector v_end     = *(const HVX_UVector *) (src_bytes + tail_base);
            for (; i + 8u <= nb; i += 8u) {
                const uint32_t   off = (uint32_t) ((size_t) i * blk_sz - tail_base);
                const HVX_Vector v0  = Q6_V_vror_VR(v_end, (int32_t) off);
                hvx_dequantize_iq5_nl_g16_8blk_f32_vec(
                    dst_ptr + i * QK5_NL_G16, v0, ctrl_d, ctrl_ql, ctrl_qh, v_0f, v_bit8, v_zero, v_16, v_lut);
            }
        }
    } else {
        for (; i + 8u <= nb; i += 8u) {
            const HVX_Vector v0 = hvx_load_words_inbounds(src_bytes + (size_t) i * blk_sz, (8u * blk_sz) / 4u);
            hvx_dequantize_iq5_nl_g16_8blk_f32_vec(
                dst_ptr + i * QK5_NL_G16, v0, ctrl_d, ctrl_ql, ctrl_qh, v_0f, v_bit8, v_zero, v_16, v_lut);
        }
    }
    return i;
}

static inline void hvx_dequantize_row_flat_iq5_nl_g16_f32(float * restrict dst_ptr, const void * restrict src_ptr, uint32_t n) {
    const uint32_t nb = n / QK5_NL_G16;
    const block_iq5_nl_g16 * restrict src = (const block_iq5_nl_g16 *) src_ptr;

    uint32_t i = 0u;
    if (nb >= 8u) {
        i = hvx_dequantize_iq5_nl_g16_8blk_f32_loop(dst_ptr, (const uint8_t *) src_ptr, nb);
    }
    for (; i < nb; ++i) {
        const float d = hvx_ue5m3_to_fp32(src[i].d);
        float * restrict out = dst_ptr + i * QK5_NL_G16;
        for (uint32_t j = 0; j < QK5_NL_G16; ++j) {
            const uint8_t lo4 = (src[i].ql[j >> 1] >> (4 * (j & 1))) & 0x0Fu;
            const uint8_t hi1 = (src[i].qh[j >> 3] >> (j & 7)) & 1u;
            out[j] = d * (float) hvx_iq5_nl_kvals[lo4 | (hi1 << 4)];
        }
    }
}

static inline void hvx_dequantize_q4_0_4blk_f32_vec(
        float * restrict out,
        HVX_Vector v0,
        HVX_Vector ctrl_qs,
        HVX_Vector ctrl_s01,
        HVX_Vector ctrl_s23,
        HVX_Vector v_0f,
        HVX_Vector v_eight) {
    const HVX_Vector s01 = Q6_V_vdelta_VV(v0, ctrl_s01);
    const HVX_Vector s23 = Q6_V_vdelta_VV(v0, ctrl_s23);
    const HVX_Vector vq  = Q6_V_vrdelta_VV(v0, ctrl_qs);

    const HVX_Vector v_lo = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vq, v_0f), v_eight);
    const HVX_Vector v_hi = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(vq, 4), v_eight);
    // Interleave 16-byte halves: [lo0(16), hi0(16), lo1(16), hi1(16), lo2(16), hi2(16), lo3(16), hi3(16)]
    const HVX_Vector v128 = Q6_V_lo_W(Q6_W_vshuff_VVR(v_hi, v_lo, -16));

    const HVX_VectorPair p16  = Q6_Wh_vunpack_Vb(v128);
    const HVX_VectorPair p01  = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
    const HVX_VectorPair p23  = Q6_Ww_vunpack_Vh(Q6_V_hi_W(p16));

    const HVX_VectorPair sf01 = hvx_vec_f16_to_f32(s01);
    const HVX_VectorPair sf23 = hvx_vec_f16_to_f32(s23);

    hvx_vmem(out +  0) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_lo_W(p01)), Q6_V_lo_W(sf01));
    hvx_vmem(out + 32) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_hi_W(p01)), Q6_V_hi_W(sf01));
    hvx_vmem(out + 64) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_lo_W(p23)), Q6_V_lo_W(sf23));
    hvx_vmem(out + 96) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_hi_W(p23)), Q6_V_hi_W(sf23));
}

// Zero-scalar-VTCM-load 4-block pure-HVX Q4_0 -> F32 loop (strictly in-bounds of nb * 18 bytes).
static __attribute__((noinline, unused)) int hvx_dequantize_q4_0_4blk_f32_loop(
        float * restrict dst_ptr, const uint8_t * restrict src_bytes, int nb) {
    const HVX_Vector ctrl_qs  = hvx_vmem(hvx_q4_0_ctrl_qs);
    const HVX_Vector ctrl_s01 = hvx_vmem(hvx_q4_0_ctrl_s01);
    const HVX_Vector ctrl_s23 = hvx_vmem(hvx_q4_0_ctrl_s23);
    const HVX_Vector v_0f     = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v_eight  = Q6_Vb_vsplat_R(8);

    int i = 0;
    // Main loop: i + 7 < nb guarantees >= 8 * 18 = 144 >= 128 readable bytes at src_bytes + i * 18.
    for (; i + 7 < nb; i += 4) {
        const HVX_Vector v0 = *(const HVX_UVector *) (src_bytes + i * (int) sizeof(block_q4_0));
        hvx_dequantize_q4_0_4blk_f32_vec(dst_ptr + i * QK4_0, v0, ctrl_qs, ctrl_s01, ctrl_s23, v_0f, v_eight);
    }
    // Last full 4-block group without over-reading past (i + 4) * 18 bytes (requires (i + 4) * 18 >= 128, i.e. i + 4 >= 8).
    if (i + 4 <= nb && (i + 4) >= 8) {
        const HVX_Vector v_end = *(const HVX_UVector *) (src_bytes + (i + 4) * (int) sizeof(block_q4_0) - 128);
        const HVX_Vector v0    = Q6_V_vror_VR(v_end, 128 - 4 * (int) sizeof(block_q4_0)); // rotate 56 bytes
        hvx_dequantize_q4_0_4blk_f32_vec(dst_ptr + i * QK4_0, v0, ctrl_qs, ctrl_s01, ctrl_s23, v_0f, v_eight);
        i += 4;
    }
    return i;
}

static inline void hvx_dequantize_row_flat_q4_0_f32(float * restrict dst_ptr, const void * restrict src_ptr, uint32_t n) {
    const int nb = (int) (n / QK4_0);
    const block_q4_0 * src = (const block_q4_0 *) src_ptr;

    int i = 0;
    if (nb >= 8) {
        i = hvx_dequantize_q4_0_4blk_f32_loop(dst_ptr, (const uint8_t *) src_ptr, nb);
    }

    if (i < nb) {
        const HVX_VectorPred q16     = Q6_Q_vsetq_R(16);
        const HVX_Vector     v_eight = Q6_Vb_vsplat_R(8);
        const HVX_Vector     v_zero  = Q6_V_vzero();
        const HVX_Vector     v_0f    = Q6_Vb_vsplat_R(0x0F);

        for (; i < nb; i++) {
            HVX_Vector vd_f16     = Q6_Vh_vsplat_R(*(const int16_t *) &src[i].d);
            HVX_VectorPair vp_f32 = hvx_vec_f16_to_f32(vd_f16);
            HVX_Vector vd         = Q6_V_lo_W(vp_f32);

            HVX_Vector vq = *(const HVX_UVector *) src[i].qs;
            HVX_Vector v_lo = Q6_V_vand_VV(vq, v_0f);
            HVX_Vector v_hi = Q6_Vub_vlsr_VubR(vq, 4);

            HVX_Vector v_lo_s8 = Q6_Vb_vsub_VbVb(v_lo, v_eight);
            HVX_Vector v_hi_s8 = Q6_Vb_vsub_VbVb(v_hi, v_eight);

            HVX_Vector v32 = Q6_V_vmux_QVV(q16, v_lo_s8, Q6_V_vlalign_VVR(v_hi_s8, v_zero, 16));

            HVX_VectorPair p16   = Q6_Wh_vunpack_Vb(v32);
            HVX_Vector     v_i16 = Q6_V_lo_W(p16);
            HVX_VectorPair p32   = Q6_Ww_vunpack_Vh(v_i16);
            HVX_Vector     v_i32 = Q6_V_lo_W(p32);

            HVX_Vector v_f32 = Q6_Vsf_equals_Vw(v_i32);
            HVX_Vector res   = hvx_vec_mul_f32_f32(v_f32, vd);

            hvx_vmem(dst_ptr + i * QK4_0) = res;
        }
    }
}

static inline void hvx_dequantize_iq4_nl_4blk_f32_vec(
        float * restrict out,
        HVX_Vector v0,
        HVX_Vector ctrl_qs,
        HVX_Vector ctrl_s01,
        HVX_Vector ctrl_s23,
        HVX_Vector v_0f,
        HVX_Vector v_lut) {
    const HVX_Vector s01 = Q6_V_vdelta_VV(v0, ctrl_s01);
    const HVX_Vector s23 = Q6_V_vdelta_VV(v0, ctrl_s23);
    const HVX_Vector vq  = Q6_V_vrdelta_VV(v0, ctrl_qs);

    const HVX_Vector v_lo     = Q6_V_vand_VV(vq, v_0f);
    const HVX_Vector v_hi     = Q6_Vub_vlsr_VubR(vq, 4);
    const HVX_Vector v128_idx = Q6_V_lo_W(Q6_W_vshuff_VVR(v_hi, v_lo, -16));
    const HVX_Vector v128     = Q6_Vb_vlut32_VbVbI(v128_idx, v_lut, 0);

    const HVX_VectorPair p16  = Q6_Wh_vunpack_Vb(v128);
    const HVX_VectorPair p01  = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
    const HVX_VectorPair p23  = Q6_Ww_vunpack_Vh(Q6_V_hi_W(p16));

    const HVX_VectorPair sf01 = hvx_vec_f16_to_f32(s01);
    const HVX_VectorPair sf23 = hvx_vec_f16_to_f32(s23);

    hvx_vmem(out +  0) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_lo_W(p01)), Q6_V_lo_W(sf01));
    hvx_vmem(out + 32) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_hi_W(p01)), Q6_V_hi_W(sf01));
    hvx_vmem(out + 64) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_lo_W(p23)), Q6_V_lo_W(sf23));
    hvx_vmem(out + 96) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_hi_W(p23)), Q6_V_hi_W(sf23));
}

// Zero-scalar-VTCM-load 4-block pure-HVX IQ4_NL -> F32 loop (strictly in-bounds of nb * 18 bytes).
static __attribute__((noinline, unused)) int hvx_dequantize_iq4_nl_4blk_f32_loop(
        float * restrict dst_ptr, const uint8_t * restrict src_bytes, int nb) {
    const HVX_Vector ctrl_qs  = hvx_vmem(hvx_q4_0_ctrl_qs);
    const HVX_Vector ctrl_s01 = hvx_vmem(hvx_q4_0_ctrl_s01);
    const HVX_Vector ctrl_s23 = hvx_vmem(hvx_q4_0_ctrl_s23);
    const HVX_Vector v_0f     = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v_lut    = hvx_vmem(hvx_iq4_nl_lut);

    int i = 0;
    for (; i + 7 < nb; i += 4) {
        const HVX_Vector v0 = *(const HVX_UVector *) (src_bytes + i * (int) sizeof(block_iq4_nl));
        hvx_dequantize_iq4_nl_4blk_f32_vec(dst_ptr + i * QK4_NL, v0, ctrl_qs, ctrl_s01, ctrl_s23, v_0f, v_lut);
    }
    if (i + 4 <= nb && (i + 4) >= 8) {
        const HVX_Vector v_end = *(const HVX_UVector *) (src_bytes + (i + 4) * (int) sizeof(block_iq4_nl) - 128);
        const HVX_Vector v0    = Q6_V_vror_VR(v_end, 128 - 4 * (int) sizeof(block_iq4_nl));
        hvx_dequantize_iq4_nl_4blk_f32_vec(dst_ptr + i * QK4_NL, v0, ctrl_qs, ctrl_s01, ctrl_s23, v_0f, v_lut);
        i += 4;
    }
    return i;
}

static inline void hvx_dequantize_row_flat_iq4_nl_f32(float * restrict dst_ptr, const void * restrict src_ptr, uint32_t n) {
    const int nb = (int) (n / QK4_NL);
    const block_iq4_nl * src = (const block_iq4_nl *) src_ptr;

    int i = 0;
    if (nb >= 8) {
        i = hvx_dequantize_iq4_nl_4blk_f32_loop(dst_ptr, (const uint8_t *) src_ptr, nb);
    }

    if (i < nb) {
        const HVX_VectorPred q16    = Q6_Q_vsetq_R(16);
        const HVX_Vector     v_zero = Q6_V_vzero();
        const HVX_Vector     v_0f   = Q6_Vb_vsplat_R(0x0F);
        const HVX_Vector     v_lut  = hvx_vmem(hvx_iq4_nl_lut);

        for (; i < nb; i++) {
            HVX_Vector vd_f16     = Q6_Vh_vsplat_R(*(const int16_t *) &src[i].d);
            HVX_VectorPair vp_f32 = hvx_vec_f16_to_f32(vd_f16);
            HVX_Vector vd         = Q6_V_lo_W(vp_f32);

            HVX_Vector vq   = *(const HVX_UVector *) src[i].qs;
            HVX_Vector v_lo = Q6_V_vand_VV(vq, v_0f);
            HVX_Vector v_hi = Q6_Vub_vlsr_VubR(vq, 4);

            HVX_Vector v32_idx = Q6_V_vmux_QVV(q16, v_lo, Q6_V_vlalign_VVR(v_hi, v_zero, 16));
            HVX_Vector v32     = Q6_Vb_vlut32_VbVbI(v32_idx, v_lut, 0);

            HVX_VectorPair p16   = Q6_Wh_vunpack_Vb(v32);
            HVX_Vector     v_i16 = Q6_V_lo_W(p16);
            HVX_VectorPair p32   = Q6_Ww_vunpack_Vh(v_i16);
            HVX_Vector     v_i32 = Q6_V_lo_W(p32);

            HVX_Vector v_f32 = Q6_Vsf_equals_Vw(v_i32);
            HVX_Vector res   = hvx_vec_mul_f32_f32(v_f32, vd);

            hvx_vmem(dst_ptr + i * QK4_NL) = res;
        }
    }
}

static const uint32_t __attribute__((aligned(128))) hvx_q5_bit_mask[32] = {
    1u <<  0, 1u <<  1, 1u <<  2, 1u <<  3, 1u <<  4, 1u <<  5, 1u <<  6, 1u <<  7,
    1u <<  8, 1u <<  9, 1u << 10, 1u << 11, 1u << 12, 1u << 13, 1u << 14, 1u << 15,
    1u << 16, 1u << 17, 1u << 18, 1u << 19, 1u << 20, 1u << 21, 1u << 22, 1u << 23,
    1u << 24, 1u << 25, 1u << 26, 1u << 27, 1u << 28, 1u << 29, 1u << 30, 1u << 31,
};

static inline void hvx_dequantize_row_flat_q5_0_f32(float * restrict dst_ptr, const void * restrict src_ptr, uint32_t n) {
    const int nb = (int) (n / QK5_0);
    const block_q5_0 * restrict src = (const block_q5_0 *) src_ptr;

    const HVX_VectorPred q16        = Q6_Q_vsetq_R(16);
    const HVX_Vector     v_zero     = Q6_V_vzero();
    const HVX_Vector     v_0f       = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector     v_16w      = Q6_V_vsplat_R(16);
    const HVX_Vector     v_bit_mask = *(const HVX_Vector *) hvx_q5_bit_mask;

    for (int i = 0; i < nb; i++) {
        const HVX_Vector vd_f16 = Q6_Vh_vsplat_R(*(const int16_t *) &src[i].d);
        const HVX_Vector vd     = Q6_V_lo_W(hvx_vec_f16_to_f32(vd_f16));

        uint32_t qh_bits;
        memcpy(&qh_bits, src[i].qh, sizeof(qh_bits));
        const HVX_VectorPred q_hi0 = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(Q6_V_vsplat_R((int32_t) qh_bits), v_bit_mask), v_zero);

        HVX_Vector vq;
        if (i + 6 < nb) {
            vq = *(const HVX_UVector *) src[i].qs;
        } else {
            uint8_t qs_tmp[128] __attribute__((aligned(128)));
            memcpy(qs_tmp, src[i].qs, sizeof(src[i].qs));
            vq = hvx_vmem(qs_tmp);
        }
        const HVX_Vector v_lo = Q6_V_vand_VV(vq, v_0f);
        const HVX_Vector v_hi = Q6_Vub_vlsr_VubR(vq, 4);
        const HVX_Vector v32  = Q6_V_vmux_QVV(q16, v_lo, Q6_V_vlalign_VVR(v_hi, v_zero, 16));

        const HVX_VectorPair p16   = Q6_Wuh_vunpack_Vub(v32);
        const HVX_VectorPair p32   = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
        const HVX_Vector     v_lo4 = Q6_V_lo_W(p32);
        // If 5th bit is 0: (lo4 | 0) - 16 = lo4 - 16; if 5th bit is 1: (lo4 | 16) - 16 = lo4.
        const HVX_Vector     v_i32 = Q6_V_vmux_QVV(q_hi0, Q6_Vw_vsub_VwVw(v_lo4, v_16w), v_lo4);

        hvx_vmem(dst_ptr + i * QK5_0) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(v_i32), vd);
    }
}

static inline void hvx_dequantize_row_flat_q5_1_f32(float * restrict dst_ptr, const void * restrict src_ptr, uint32_t n) {
    const int nb = (int) (n / QK5_1);
    const block_q5_1 * restrict src = (const block_q5_1 *) src_ptr;

    const HVX_VectorPred q16        = Q6_Q_vsetq_R(16);
    const HVX_Vector     v_zero     = Q6_V_vzero();
    const HVX_Vector     v_0f       = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector     v_16w      = Q6_V_vsplat_R(16);
    const HVX_Vector     v_bit_mask = *(const HVX_Vector *) hvx_q5_bit_mask;

    for (int i = 0; i < nb; i++) {
        const HVX_Vector vd_f16 = Q6_Vh_vsplat_R(*(const int16_t *) &src[i].d);
        const HVX_Vector vm_f16 = Q6_Vh_vsplat_R(*(const int16_t *) &src[i].m);
        const HVX_Vector vd     = Q6_V_lo_W(hvx_vec_f16_to_f32(vd_f16));
        const HVX_Vector vm     = Q6_V_lo_W(hvx_vec_f16_to_f32(vm_f16));

        uint32_t qh_bits;
        memcpy(&qh_bits, src[i].qh, sizeof(qh_bits));
        const HVX_VectorPred q_hi0 = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(Q6_V_vsplat_R((int32_t) qh_bits), v_bit_mask), v_zero);

        HVX_Vector vq;
        if (i + 6 < nb) {
            vq = *(const HVX_UVector *) src[i].qs;
        } else {
            uint8_t qs_tmp[128] __attribute__((aligned(128)));
            memcpy(qs_tmp, src[i].qs, sizeof(src[i].qs));
            vq = hvx_vmem(qs_tmp);
        }
        const HVX_Vector v_lo = Q6_V_vand_VV(vq, v_0f);
        const HVX_Vector v_hi = Q6_Vub_vlsr_VubR(vq, 4);
        const HVX_Vector v32  = Q6_V_vmux_QVV(q16, v_lo, Q6_V_vlalign_VVR(v_hi, v_zero, 16));

        const HVX_VectorPair p16   = Q6_Wuh_vunpack_Vub(v32);
        const HVX_VectorPair p32   = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
        const HVX_Vector     v_lo4 = Q6_V_lo_W(p32);
        const HVX_Vector     v_i32 = Q6_V_vmux_QVV(q_hi0, v_lo4, Q6_Vw_vadd_VwVw(v_lo4, v_16w));

        hvx_vmem(dst_ptr + i * QK5_1) = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(v_i32), vd), vm);
    }
}

static inline void hvx_dequantize_row_flat_q4_k_f32(float * restrict dst_ptr, const void * restrict src_ptr, uint32_t n) {
    const int nb = n / QK_K;
    const block_q4_K * src = (const block_q4_K *) src_ptr;

    for (int i = 0; i < nb; i++) {
        const float d   = GGML_FP16_TO_FP32(src[i].d);
        const float min = GGML_FP16_TO_FP32(src[i].dmin);
        const uint8_t * sc = src[i].scales;

        float * y = dst_ptr + i * QK_K;

        for (int step = 0; step < 4; ++step) {
            uint8_t sc1, m1_u, sc2, m2_u;
            if (step < 2) {
                sc1  = sc[2 * step + 0] & 63;
                m1_u = sc[2 * step + 4] & 63;
                sc2  = sc[2 * step + 1] & 63;
                m2_u = sc[2 * step + 5] & 63;
            } else {
                const int s = step - 2;
                sc1  = (sc[8 + 2 * s + 0] & 0xF) | ((sc[2 * s + 0] >> 6) << 4);
                m1_u = (sc[8 + 2 * s + 0] >>  4) | ((sc[4 + 2 * s + 0] >> 6) << 4);
                sc2  = (sc[8 + 2 * s + 1] & 0xF) | ((sc[2 * s + 1] >> 6) << 4);
                m2_u = (sc[8 + 2 * s + 1] >>  4) | ((sc[4 + 2 * s + 1] >> 6) << 4);
            }

            HVX_Vector vq = *(const HVX_UVector *) (src[i].qs + step * 32);
            HVX_Vector v_lo = Q6_V_vand_VV(vq, Q6_Vb_vsplat_R(0x0F));
            HVX_Vector v_hi = Q6_Vub_vlsr_VubR(vq, 4);

            HVX_VectorPair p16_lo = Q6_Wuh_vunpack_Vub(v_lo);
            HVX_VectorPair p32_lo = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16_lo));
            HVX_Vector     v_i32_lo = Q6_V_lo_W(p32_lo);
            HVX_Vector     v_f32_lo = Q6_Vsf_equals_Vw(v_i32_lo);

            HVX_Vector vd1 = hvx_vec_splat_f32(d * sc1);
            HVX_Vector vm1 = hvx_vec_splat_f32(min * m1_u);
            HVX_Vector v_out1 = hvx_vec_sub_f32_f32(hvx_vec_mul_f32_f32(v_f32_lo, vd1), vm1);
            hvx_vmem(y + 0) = v_out1;

            HVX_VectorPair p16_hi = Q6_Wuh_vunpack_Vub(v_hi);
            HVX_VectorPair p32_hi = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16_hi));
            HVX_Vector     v_i32_hi = Q6_V_lo_W(p32_hi);
            HVX_Vector     v_f32_hi = Q6_Vsf_equals_Vw(v_i32_hi);

            HVX_Vector vd2 = hvx_vec_splat_f32(d * sc2);
            HVX_Vector vm2 = hvx_vec_splat_f32(min * m2_u);
            HVX_Vector v_out2 = hvx_vec_sub_f32_f32(hvx_vec_mul_f32_f32(v_f32_hi, vd2), vm2);
            hvx_vmem(y + 32) = v_out2;

            y += 64;
        }
    }
}

static inline void hvx_dequantize_row_flat_q5_k_f32(float * restrict dst_ptr, const void * restrict src_ptr, uint32_t n) {
    const int nb = n / QK_K;
    const block_q5_K * src = (const block_q5_K *) src_ptr;

    for (int i = 0; i < nb; i++) {
        const float d   = GGML_FP16_TO_FP32(src[i].d);
        const float min = GGML_FP16_TO_FP32(src[i].dmin);
        const uint8_t * sc = src[i].scales;

        HVX_Vector v_qh = *(const HVX_UVector *) src[i].qh;
        float * y = dst_ptr + i * QK_K;

        for (int step = 0; step < 4; ++step) {
            uint8_t sc1, m1_u, sc2, m2_u;
            if (step < 2) {
                sc1  = sc[2 * step + 0] & 63;
                m1_u = sc[2 * step + 4] & 63;
                sc2  = sc[2 * step + 1] & 63;
                m2_u = sc[2 * step + 5] & 63;
            } else {
                const int s = step - 2;
                sc1  = (sc[8 + 2 * s + 0] & 0xF) | ((sc[2 * s + 0] >> 6) << 4);
                m1_u = (sc[8 + 2 * s + 0] >>  4) | ((sc[4 + 2 * s + 0] >> 6) << 4);
                sc2  = (sc[8 + 2 * s + 1] & 0xF) | ((sc[2 * s + 1] >> 6) << 4);
                m2_u = (sc[8 + 2 * s + 1] >>  4) | ((sc[4 + 2 * s + 1] >> 6) << 4);
            }

            HVX_Vector v_ql = *(const HVX_UVector *) (src[i].qs + step * 32);
            HVX_Vector v_lo = Q6_V_vand_VV(v_ql, Q6_Vb_vsplat_R(0x0F));
            HVX_Vector v_hi = Q6_Vub_vlsr_VubR(v_ql, 4);

            HVX_Vector v_h1 = Q6_Vw_vasl_VwR(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_qh, 2 * step), Q6_Vb_vsplat_R(1)), 4);
            HVX_Vector v_val1 = Q6_V_vor_VV(v_lo, v_h1);

            HVX_VectorPair p16_1 = Q6_Wuh_vunpack_Vub(v_val1);
            HVX_VectorPair p32_1 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16_1));
            HVX_Vector     v_i32_1 = Q6_V_lo_W(p32_1);
            HVX_Vector     v_f32_1 = Q6_Vsf_equals_Vw(v_i32_1);

            HVX_Vector vd1 = hvx_vec_splat_f32(d * sc1);
            HVX_Vector vm1 = hvx_vec_splat_f32(min * m1_u);
            HVX_Vector v_out1 = hvx_vec_sub_f32_f32(hvx_vec_mul_f32_f32(v_f32_1, vd1), vm1);
            hvx_vmem(y + 0) = v_out1;

            HVX_Vector v_h2 = Q6_Vw_vasl_VwR(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_qh, 2 * step + 1), Q6_Vb_vsplat_R(1)), 4);
            HVX_Vector v_val2 = Q6_V_vor_VV(v_hi, v_h2);

            HVX_VectorPair p16_2 = Q6_Wuh_vunpack_Vub(v_val2);
            HVX_VectorPair p32_2 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16_2));
            HVX_Vector     v_i32_2 = Q6_V_lo_W(p32_2);
            HVX_Vector     v_f32_2 = Q6_Vsf_equals_Vw(v_i32_2);

            HVX_Vector vd2 = hvx_vec_splat_f32(d * sc2);
            HVX_Vector vm2 = hvx_vec_splat_f32(min * m2_u);
            HVX_Vector v_out2 = hvx_vec_sub_f32_f32(hvx_vec_mul_f32_f32(v_f32_2, vd2), vm2);
            hvx_vmem(y + 32) = v_out2;

            y += 64;
        }
    }
}

static inline void hvx_dequantize_row_flat_q6_k_f32(float * restrict dst_ptr, const void * restrict src_ptr, uint32_t n) {
    const int nb = n / QK_K;
    const block_q6_K * src = (const block_q6_K *) src_ptr;

    const HVX_VectorPred q64 = Q6_Q_vsetq_R(64);
    const HVX_Vector v32_b   = Q6_Vb_vsplat_R(32);
    const HVX_Vector mask_0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);

    for (int i = 0; i < nb; i++) {
        const float d = GGML_FP16_TO_FP32(src[i].d);

        const uint8_t * restrict ql = src[i].ql;
        const uint8_t * restrict qh = src[i].qh;
        const int8_t  * restrict sc = src[i].scales;

        float * y = dst_ptr + i * QK_K;

        for (int half = 0; half < 2; ++half) {
            float s[8];
            for (int j = 0; j < 8; ++j) {
                s[j] = d * sc[j];
            }

            HVX_Vector vscale1 = Q6_V_vmux_QVV(q64, hvx_vec_splat_f32(s[0]), hvx_vec_splat_f32(s[1]));
            HVX_Vector vscale2 = Q6_V_vmux_QVV(q64, hvx_vec_splat_f32(s[2]), hvx_vec_splat_f32(s[3]));
            HVX_Vector vscale3 = Q6_V_vmux_QVV(q64, hvx_vec_splat_f32(s[4]), hvx_vec_splat_f32(s[5]));
            HVX_Vector vscale4 = Q6_V_vmux_QVV(q64, hvx_vec_splat_f32(s[6]), hvx_vec_splat_f32(s[7]));

            HVX_Vector v_ql0 = *(const HVX_UVector *) (ql);
            HVX_Vector v_ql1 = *(const HVX_UVector *) (ql + 32);
            HVX_Vector v_qh  = *(const HVX_UVector *) (qh);

            HVX_Vector ql0_lo = Q6_V_vand_VV(v_ql0, mask_0f);
            HVX_Vector qh_0   = Q6_Vw_vasl_VwR(Q6_V_vand_VV(v_qh, mask_03), 4);
            HVX_Vector v_q1   = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(ql0_lo, qh_0), v32_b);

            HVX_Vector ql1_lo = Q6_V_vand_VV(v_ql1, mask_0f);
            HVX_Vector qh_1   = Q6_Vw_vasl_VwR(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_qh, 2), mask_03), 4);
            HVX_Vector v_q2   = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(ql1_lo, qh_1), v32_b);

            HVX_Vector ql0_hi = Q6_Vub_vlsr_VubR(v_ql0, 4);
            HVX_Vector qh_2   = Q6_Vw_vasl_VwR(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_qh, 4), mask_03), 4);
            HVX_Vector v_q3   = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(ql0_hi, qh_2), v32_b);

            HVX_Vector ql1_hi = Q6_Vub_vlsr_VubR(v_ql1, 4);
            HVX_Vector qh_3   = Q6_Vw_vasl_VwR(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_qh, 6), mask_03), 4);
            HVX_Vector v_q4   = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(ql1_hi, qh_3), v32_b);

            HVX_VectorPair p16_1 = Q6_Wh_vunpack_Vb(v_q1);
            HVX_VectorPair p32_1 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16_1));
            HVX_Vector     v_f32_1 = Q6_Vsf_equals_Vw(Q6_V_lo_W(p32_1));
            hvx_vmem(y + 0) = hvx_vec_mul_f32_f32(v_f32_1, vscale1);

            HVX_VectorPair p16_2 = Q6_Wh_vunpack_Vb(v_q2);
            HVX_VectorPair p32_2 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16_2));
            HVX_Vector     v_f32_2 = Q6_Vsf_equals_Vw(Q6_V_lo_W(p32_2));
            hvx_vmem(y + 32) = hvx_vec_mul_f32_f32(v_f32_2, vscale2);

            HVX_VectorPair p16_3 = Q6_Wh_vunpack_Vb(v_q3);
            HVX_VectorPair p32_3 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16_3));
            HVX_Vector     v_f32_3 = Q6_Vsf_equals_Vw(Q6_V_lo_W(p32_3));
            hvx_vmem(y + 64) = hvx_vec_mul_f32_f32(v_f32_3, vscale3);

            HVX_VectorPair p16_4 = Q6_Wh_vunpack_Vb(v_q4);
            HVX_VectorPair p32_4 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16_4));
            HVX_Vector     v_f32_4 = Q6_Vsf_equals_Vw(Q6_V_lo_W(p32_4));
            hvx_vmem(y + 96) = hvx_vec_mul_f32_f32(v_f32_4, vscale4);

            y  += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

// bytes row, row + 32, row + 64 and row + 96 of v, to bytes 0..3 (2 HVX ops vs 7)
static inline HVX_Vector hvx_dequantize_gather4(HVX_Vector v, uint32_t row) {
    return Q6_V_vrdelta_VV(Q6_V_vror_VR(v, row), hvx_vmem(hvx_tiled_gather4_ctrl));
}

static inline void hvx_dequantize_row_tiled_q8_0_f32(float * dst_spad, const uint8_t * src_spad, uint32_t n_k_tiles, uint32_t tile_stride, uint32_t row) {
    const HVX_VectorPred first2 = Q6_Q_vsetq_R(2);
    const HVX_VectorPred first4 = Q6_Q_vsetq_R(4);

    for (uint32_t k_tile = 0; k_tile < n_k_tiles; ++k_tile) {
        const uint8_t * tile = src_spad + k_tile * tile_stride;
        float * dst = dst_spad + k_tile * HTP_TENSOR_TILE_N_COLS;

        HVX_Vector vq = Q6_V_vzero();
        for (int group = 7; group >= 0; --group) {
            const HVX_Vector v = Q6_V_vror_VR(hvx_vmem(tile + group * VLEN), 2 * row);
            const HVX_Vector packed = Q6_V_vmux_QVV(first2, v, Q6_V_vror_VR(v, 62));
            vq = Q6_V_vmux_QVV(first4, packed, Q6_V_vror_VR(vq, VLEN - 4));
        }

        const HVX_Vector scales = hvx_vmem(tile + 1024);
        const HVX_Vector scale_hf = hvx_vec_repl_f16(Q6_V_vror_VR(scales, 2 * row));
        const HVX_Vector scale = Q6_V_lo_W(hvx_vec_f16_to_f32(scale_hf));
        const HVX_VectorPair p16 = Q6_Wh_vunpack_Vb(vq);
        const HVX_VectorPair p32 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
        HVX_Vector values = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_lo_W(p32)), scale);
        *(HVX_Vector *) dst = values;
    }
}

static inline HVX_Vector hvx_tiled_q4_0_gather_16b(const uint8_t * tile, uint32_t row, HVX_Vector ctrl_g4) {
    const HVX_Vector g0  = Q6_V_vrdelta_VV(Q6_V_vror_VR(hvx_vmem(tile + 0 * VLEN), row), ctrl_g4);
    const HVX_Vector g1  = Q6_V_vrdelta_VV(Q6_V_vror_VR(hvx_vmem(tile + 1 * VLEN), row), ctrl_g4);
    const HVX_Vector g2  = Q6_V_vrdelta_VV(Q6_V_vror_VR(hvx_vmem(tile + 2 * VLEN), row), ctrl_g4);
    const HVX_Vector g3  = Q6_V_vrdelta_VV(Q6_V_vror_VR(hvx_vmem(tile + 3 * VLEN), row), ctrl_g4);
    const HVX_Vector g01 = Q6_V_lo_W(Q6_W_vshuff_VVR(g1, g0, -4));
    const HVX_Vector g23 = Q6_V_lo_W(Q6_W_vshuff_VVR(g3, g2, -4));
    return Q6_V_lo_W(Q6_W_vshuff_VVR(g23, g01, -8));
}

// 4-k_tile batched tiled Q4_0 -> F32 row dequantizer (full 128B HVX lane utilization, 0 spills).
static __attribute__((noinline, unused)) void hvx_dequantize_row_tiled_q4_0_f32_4k(
        float * restrict dst_spad, const uint8_t * restrict src_spad,
        uint32_t n_groups, uint32_t tile_stride, uint32_t row) {
    const HVX_Vector     ctrl_g4 = hvx_vmem(hvx_tiled_gather4_ctrl);
    const HVX_Vector     v_0f    = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector     v_eight = Q6_Vb_vsplat_R(8);
    const HVX_VectorPred q64     = Q6_Q_vsetq_R(64);
    const uint32_t       row2    = 2u * row;

    for (uint32_t g = 0; g < n_groups; ++g) {
        const uint8_t * t0 = src_spad + (4u * g + 0u) * tile_stride;
        const uint8_t * t1 = t0 + tile_stride;
        const uint8_t * t2 = t1 + tile_stride;
        const uint8_t * t3 = t2 + tile_stride;

        const HVX_Vector q0  = hvx_tiled_q4_0_gather_16b(t0, row, ctrl_g4);
        const HVX_Vector q1  = hvx_tiled_q4_0_gather_16b(t1, row, ctrl_g4);
        const HVX_Vector q2  = hvx_tiled_q4_0_gather_16b(t2, row, ctrl_g4);
        const HVX_Vector q3  = hvx_tiled_q4_0_gather_16b(t3, row, ctrl_g4);
        const HVX_Vector q01 = Q6_V_lo_W(Q6_W_vshuff_VVR(q1, q0, -16));
        const HVX_Vector q23 = Q6_V_lo_W(Q6_W_vshuff_VVR(q3, q2, -16));
        const HVX_Vector vq  = Q6_V_lo_W(Q6_W_vshuff_VVR(q23, q01, -32));

        const HVX_Vector lo   = Q6_V_vand_VV(vq, v_0f);
        const HVX_Vector hi   = Q6_Vub_vlsr_VubR(vq, 4);
        const HVX_Vector v128 = Q6_Vb_vsub_VbVb(Q6_V_lo_W(Q6_W_vshuff_VVR(hi, lo, -1)), v_eight);

        const HVX_VectorPair p16 = Q6_Wh_vunpack_Vb(v128);
        const HVX_VectorPair p01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
        const HVX_VectorPair p23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(p16));

        const HVX_Vector s0_hf  = hvx_vec_repl_f16(Q6_V_vror_VR(hvx_vmem(t0 + 512), row2));
        const HVX_Vector s1_hf  = hvx_vec_repl_f16(Q6_V_vror_VR(hvx_vmem(t1 + 512), row2));
        const HVX_Vector s2_hf  = hvx_vec_repl_f16(Q6_V_vror_VR(hvx_vmem(t2 + 512), row2));
        const HVX_Vector s3_hf  = hvx_vec_repl_f16(Q6_V_vror_VR(hvx_vmem(t3 + 512), row2));
        const HVX_VectorPair sf01 = hvx_vec_f16_to_f32(Q6_V_vmux_QVV(q64, s0_hf, s1_hf));
        const HVX_VectorPair sf23 = hvx_vec_f16_to_f32(Q6_V_vmux_QVV(q64, s2_hf, s3_hf));

        float * dst = dst_spad + (4u * g) * HTP_TENSOR_TILE_N_COLS;
        hvx_vmem(dst +  0) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_lo_W(p01)), Q6_V_lo_W(sf01));
        hvx_vmem(dst + 32) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_hi_W(p01)), Q6_V_hi_W(sf01));
        hvx_vmem(dst + 64) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_lo_W(p23)), Q6_V_lo_W(sf23));
        hvx_vmem(dst + 96) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_hi_W(p23)), Q6_V_hi_W(sf23));
    }
}

static inline void hvx_dequantize_row_tiled_q4_0_f32(float * dst_spad, const uint8_t * src_spad, uint32_t n_k_tiles, uint32_t tile_stride, uint32_t row) {
    const uint32_t n_groups = n_k_tiles >> 2;
    if (n_groups > 0) {
        hvx_dequantize_row_tiled_q4_0_f32_4k(dst_spad, src_spad, n_groups, tile_stride, row);
    }

    const HVX_Vector ctrl_g4 = hvx_vmem(hvx_tiled_gather4_ctrl);
    const HVX_Vector v_0f    = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v_eight = Q6_Vb_vsplat_R(8);
    for (uint32_t k_tile = n_groups << 2; k_tile < n_k_tiles; ++k_tile) {
        const uint8_t * tile = src_spad + k_tile * tile_stride;
        float * dst = dst_spad + k_tile * HTP_TENSOR_TILE_N_COLS;

        HVX_Vector vq = hvx_tiled_q4_0_gather_16b(tile, row, ctrl_g4);
        const HVX_Vector lo = Q6_V_vand_VV(vq, v_0f);
        const HVX_Vector hi = Q6_Vub_vlsr_VubR(vq, 4);
        vq = Q6_Vb_vsub_VbVb(Q6_V_lo_W(Q6_W_vshuff_VVR(hi, lo, -1)), v_eight);

        const HVX_Vector scales = hvx_vmem(tile + 512);
        const HVX_Vector scale_hf = hvx_vec_repl_f16(Q6_V_vror_VR(scales, 2 * row));
        const HVX_Vector scale = Q6_V_lo_W(hvx_vec_f16_to_f32(scale_hf));
        const HVX_VectorPair p16 = Q6_Wh_vunpack_Vb(vq);
        const HVX_VectorPair p32 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
        HVX_Vector values = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_lo_W(p32)), scale);
        *(HVX_Vector *) dst = values;
    }
}

// 4-k_tile batched tiled IQ4_NL -> F32 row dequantizer (full 128B HVX lane utilization, 0 spills).
static __attribute__((noinline, unused)) void hvx_dequantize_row_tiled_iq4_nl_f32_4k(
        float * restrict dst_spad, const uint8_t * restrict src_spad,
        uint32_t n_groups, uint32_t tile_stride, uint32_t row) {
    const HVX_Vector     ctrl_g4 = hvx_vmem(hvx_tiled_gather4_ctrl);
    const HVX_Vector     v_0f    = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector     v_lut   = hvx_vmem(hvx_iq4_nl_lut);
    const HVX_VectorPred q64     = Q6_Q_vsetq_R(64);
    const uint32_t       row2    = 2u * row;

    for (uint32_t g = 0; g < n_groups; ++g) {
        const uint8_t * t0 = src_spad + (4u * g + 0u) * tile_stride;
        const uint8_t * t1 = t0 + tile_stride;
        const uint8_t * t2 = t1 + tile_stride;
        const uint8_t * t3 = t2 + tile_stride;

        const HVX_Vector q0  = hvx_tiled_q4_0_gather_16b(t0, row, ctrl_g4);
        const HVX_Vector q1  = hvx_tiled_q4_0_gather_16b(t1, row, ctrl_g4);
        const HVX_Vector q2  = hvx_tiled_q4_0_gather_16b(t2, row, ctrl_g4);
        const HVX_Vector q3  = hvx_tiled_q4_0_gather_16b(t3, row, ctrl_g4);
        const HVX_Vector q01 = Q6_V_lo_W(Q6_W_vshuff_VVR(q1, q0, -16));
        const HVX_Vector q23 = Q6_V_lo_W(Q6_W_vshuff_VVR(q3, q2, -16));
        const HVX_Vector vq  = Q6_V_lo_W(Q6_W_vshuff_VVR(q23, q01, -32));

        const HVX_Vector lo   = Q6_V_vand_VV(vq, v_0f);
        const HVX_Vector hi   = Q6_Vub_vlsr_VubR(vq, 4);
        const HVX_Vector v128 = Q6_Vb_vlut32_VbVbI(Q6_V_lo_W(Q6_W_vshuff_VVR(hi, lo, -1)), v_lut, 0);

        const HVX_VectorPair p16 = Q6_Wh_vunpack_Vb(v128);
        const HVX_VectorPair p01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
        const HVX_VectorPair p23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(p16));

        const HVX_Vector s0_hf  = hvx_vec_repl_f16(Q6_V_vror_VR(hvx_vmem(t0 + 512), row2));
        const HVX_Vector s1_hf  = hvx_vec_repl_f16(Q6_V_vror_VR(hvx_vmem(t1 + 512), row2));
        const HVX_Vector s2_hf  = hvx_vec_repl_f16(Q6_V_vror_VR(hvx_vmem(t2 + 512), row2));
        const HVX_Vector s3_hf  = hvx_vec_repl_f16(Q6_V_vror_VR(hvx_vmem(t3 + 512), row2));
        const HVX_VectorPair sf01 = hvx_vec_f16_to_f32(Q6_V_vmux_QVV(q64, s0_hf, s1_hf));
        const HVX_VectorPair sf23 = hvx_vec_f16_to_f32(Q6_V_vmux_QVV(q64, s2_hf, s3_hf));

        float * dst = dst_spad + (4u * g) * HTP_TENSOR_TILE_N_COLS;
        hvx_vmem(dst +  0) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_lo_W(p01)), Q6_V_lo_W(sf01));
        hvx_vmem(dst + 32) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_hi_W(p01)), Q6_V_hi_W(sf01));
        hvx_vmem(dst + 64) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_lo_W(p23)), Q6_V_lo_W(sf23));
        hvx_vmem(dst + 96) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_hi_W(p23)), Q6_V_hi_W(sf23));
    }
}

static inline void hvx_dequantize_row_tiled_iq4_nl_f32(float * dst_spad, const uint8_t * src_spad, uint32_t n_k_tiles, uint32_t tile_stride, uint32_t row) {
    const uint32_t n_groups = n_k_tiles >> 2;
    if (n_groups > 0) {
        hvx_dequantize_row_tiled_iq4_nl_f32_4k(dst_spad, src_spad, n_groups, tile_stride, row);
    }

    const HVX_Vector ctrl_g4 = hvx_vmem(hvx_tiled_gather4_ctrl);
    const HVX_Vector v_0f    = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v_lut   = hvx_vmem(hvx_iq4_nl_lut);
    for (uint32_t k_tile = n_groups << 2; k_tile < n_k_tiles; ++k_tile) {
        const uint8_t * tile = src_spad + k_tile * tile_stride;
        float * dst = dst_spad + k_tile * HTP_TENSOR_TILE_N_COLS;

        HVX_Vector vq = hvx_tiled_q4_0_gather_16b(tile, row, ctrl_g4);
        const HVX_Vector lo = Q6_V_vand_VV(vq, v_0f);
        const HVX_Vector hi = Q6_Vub_vlsr_VubR(vq, 4);
        vq = Q6_Vb_vlut32_VbVbI(Q6_V_lo_W(Q6_W_vshuff_VVR(hi, lo, -1)), v_lut, 0);

        const HVX_Vector scales = hvx_vmem(tile + 512);
        const HVX_Vector scale_hf = hvx_vec_repl_f16(Q6_V_vror_VR(scales, 2 * row));
        const HVX_Vector scale = Q6_V_lo_W(hvx_vec_f16_to_f32(scale_hf));
        const HVX_VectorPair p16 = Q6_Wh_vunpack_Vb(vq);
        const HVX_VectorPair p32 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
        HVX_Vector values = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_lo_W(p32)), scale);
        *(HVX_Vector *) dst = values;
    }
}

static inline void hvx_dequantize_row_tiled_q4_k_f32(float * dst_spad, const uint8_t * src_spad, uint32_t n_k_tiles, uint32_t tile_stride, uint32_t row) {
    const HVX_VectorPred first4 = Q6_Q_vsetq_R(4);

    for (uint32_t k_tile = 0; k_tile < n_k_tiles; ++k_tile) {
        const uint8_t * tile = src_spad + k_tile * tile_stride;
        float * dst = dst_spad + k_tile * HTP_TENSOR_TILE_N_COLS;

        HVX_Vector vq = Q6_V_vzero();
        for (int group = 3; group >= 0; --group) {
            vq = Q6_V_vmux_QVV(first4, hvx_dequantize_gather4(hvx_vmem(tile + group * VLEN), row), Q6_V_vror_VR(vq, VLEN - 4));
        }

        const HVX_Vector lo = Q6_V_vand_VV(vq, Q6_Vb_vsplat_R(0x0F));
        const HVX_Vector hi = Q6_Vub_vlsr_VubR(vq, 4);
        vq = Q6_V_lo_W(Q6_W_vshuff_VVR(hi, lo, -1));

        const HVX_Vector scales = hvx_vmem(tile + 512);
        const HVX_Vector scale_hf = hvx_vec_repl_f16(Q6_V_vror_VR(scales, 4 * row));
        const HVX_Vector scale = Q6_V_lo_W(hvx_vec_f16_to_f32(scale_hf));
        const HVX_Vector offset_hf = hvx_vec_repl_f16(Q6_V_vror_VR(scales, 4 * row + 2));
        const HVX_Vector offset = Q6_V_lo_W(hvx_vec_f16_to_f32(offset_hf));

        const HVX_VectorPair p16 = Q6_Wh_vunpack_Vb(vq);
        const HVX_VectorPair p32 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
        HVX_Vector values = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_lo_W(p32)), scale);
        *(HVX_Vector *) dst = hvx_vec_add_f32_f32(values, offset);
    }
}

static inline void hvx_dequantize_row_tiled_q5_0_f32(float * dst_spad, const uint8_t * src_spad, uint32_t n_k_tiles, uint32_t tile_stride, uint32_t row) {
    const HVX_VectorPred first4 = Q6_Q_vsetq_R(4);
    const HVX_Vector one        = Q6_Vb_vsplat_R(1);
    const HVX_Vector v16        = Q6_Vb_vsplat_R(16);

    for (uint32_t k_tile = 0; k_tile < n_k_tiles; ++k_tile) {
        const uint8_t * tile = src_spad + k_tile * tile_stride;
        float * dst = dst_spad + k_tile * HTP_TENSOR_TILE_N_COLS;

        const HVX_Vector p5 = hvx_dequantize_gather4(hvx_vmem(tile + 512), row);
        HVX_Vector vq = Q6_V_vzero();
        HVX_Vector vh = Q6_V_vzero();
        for (int group = 3; group >= 0; --group) {
            vq = Q6_V_vmux_QVV(first4, hvx_dequantize_gather4(hvx_vmem(tile + group * VLEN), row), Q6_V_vror_VR(vq, VLEN - 4));
            vh = Q6_V_vmux_QVV(first4, Q6_Vub_vlsr_VubR(p5, 2 * group), Q6_V_vror_VR(vh, VLEN - 4));
        }

        const HVX_Vector lo = Q6_V_vor_VV(Q6_V_vand_VV(vq, Q6_Vb_vsplat_R(0x0F)), Q6_Vw_vasl_VwR(Q6_V_vand_VV(vh, one), 4));
        const HVX_Vector hi = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(vq, 4), Q6_Vw_vasl_VwR(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(vh, 1), one), 4));
        vq = Q6_Vb_vsub_VbVb(Q6_V_lo_W(Q6_W_vshuff_VVR(hi, lo, -1)), v16);

        const HVX_Vector scales   = hvx_vmem(tile + 640);
        const HVX_Vector scale_hf = hvx_vec_repl_f16(Q6_V_vror_VR(scales, 2 * row));
        const HVX_Vector scale    = Q6_V_lo_W(hvx_vec_f16_to_f32(scale_hf));

        const HVX_VectorPair p16 = Q6_Wh_vunpack_Vb(vq);
        const HVX_VectorPair p32 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
        *(HVX_Vector *) dst = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_lo_W(p32)), scale);
    }
}

static inline void hvx_dequantize_row_tiled_q5_k_f32(float * dst_spad, const uint8_t * src_spad, uint32_t n_k_tiles, uint32_t tile_stride, uint32_t row) {
    const HVX_VectorPred first4 = Q6_Q_vsetq_R(4);
    const HVX_Vector one = Q6_Vb_vsplat_R(1);

    for (uint32_t k_tile = 0; k_tile < n_k_tiles; ++k_tile) {
        const uint8_t * tile = src_spad + k_tile * tile_stride;
        float * dst = dst_spad + k_tile * HTP_TENSOR_TILE_N_COLS;

        const HVX_Vector p5 = hvx_dequantize_gather4(hvx_vmem(tile + 640), row);
        HVX_Vector vq = Q6_V_vzero();
        HVX_Vector vh = Q6_V_vzero();
        for (int group = 3; group >= 0; --group) {
            vq = Q6_V_vmux_QVV(first4, hvx_dequantize_gather4(hvx_vmem(tile + group * VLEN), row), Q6_V_vror_VR(vq, VLEN - 4));
            vh = Q6_V_vmux_QVV(first4, Q6_Vub_vlsr_VubR(p5, 2 * group), Q6_V_vror_VR(vh, VLEN - 4));
        }

        const HVX_Vector lo = Q6_V_vor_VV(Q6_V_vand_VV(vq, Q6_Vb_vsplat_R(0x0F)), Q6_Vw_vasl_VwR(Q6_V_vand_VV(vh, one), 4));
        const HVX_Vector hi = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(vq, 4), Q6_Vw_vasl_VwR(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(vh, 1), one), 4));
        vq = Q6_V_lo_W(Q6_W_vshuff_VVR(hi, lo, -1));

        const HVX_Vector scales = hvx_vmem(tile + 512);
        const HVX_Vector scale_hf = hvx_vec_repl_f16(Q6_V_vror_VR(scales, 4 * row));
        const HVX_Vector scale = Q6_V_lo_W(hvx_vec_f16_to_f32(scale_hf));
        const HVX_Vector offset_hf = hvx_vec_repl_f16(Q6_V_vror_VR(scales, 4 * row + 2));
        const HVX_Vector offset = Q6_V_lo_W(hvx_vec_f16_to_f32(offset_hf));

        const HVX_VectorPair p16 = Q6_Wh_vunpack_Vb(vq);
        const HVX_VectorPair p32 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
        HVX_Vector values = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_lo_W(p32)), scale);
        *(HVX_Vector *) dst = hvx_vec_add_f32_f32(values, offset);
    }
}

static inline void hvx_dequantize_row_tiled_q6_k_f32(float * dst_spad, const uint8_t * src_spad, uint32_t n_k_tiles, uint32_t tile_stride, uint32_t row) {
    const HVX_VectorPred first4 = Q6_Q_vsetq_R(4);
    const HVX_VectorPred first16 = Q6_Q_vsetq_R(16 * sizeof(float));
    const HVX_Vector mask_0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);

    for (uint32_t k_tile = 0; k_tile < n_k_tiles; ++k_tile) {
        const uint8_t * tile = src_spad + k_tile * tile_stride;
        float * dst = dst_spad + k_tile * HTP_TENSOR_TILE_N_COLS;

        HVX_Vector vq = Q6_V_vzero();
        for (int group = 7; group >= 0; --group) {
            const HVX_Vector lo_plane = Q6_V_vror_VR(hvx_vmem(tile + (group >> 1) * VLEN), 4 * row);
            const HVX_Vector hi_plane = Q6_V_vror_VR(hvx_vmem(tile + 512 + (group >> 2) * VLEN), 4 * row);
            const HVX_Vector lo = (group & 1) ? Q6_Vub_vlsr_VubR(lo_plane, 4) : Q6_V_vand_VV(lo_plane, mask_0f);
            const HVX_Vector hi = Q6_Vub_vlsr_VubR(hi_plane, 2 * (group & 3));
            const HVX_Vector packed = Q6_V_vor_VV(lo, Q6_Vw_vasl_VwR(Q6_V_vand_VV(hi, mask_03), 4));
            vq = Q6_V_vmux_QVV(first4, packed, Q6_V_vror_VR(vq, VLEN - 4));
        }

        const HVX_Vector scales = hvx_vmem(tile + 768);
        const HVX_Vector scale_lo_hf = hvx_vec_repl_f16(Q6_V_vror_VR(scales, 2 * row));
        const HVX_Vector scale_hi_hf = hvx_vec_repl_f16(Q6_V_vror_VR(scales, 64 + 2 * row));
        const HVX_Vector scale_lo = Q6_V_lo_W(hvx_vec_f16_to_f32(scale_lo_hf));
        const HVX_Vector scale_hi = Q6_V_lo_W(hvx_vec_f16_to_f32(scale_hi_hf));
        const HVX_Vector scale = Q6_V_vmux_QVV(first16, scale_lo, scale_hi);
        const HVX_VectorPair p16 = Q6_Wh_vunpack_Vb(Q6_Vb_vsub_VbVb(vq, Q6_Vb_vsplat_R(32)));
        const HVX_VectorPair p32 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
        *(HVX_Vector *) dst = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_lo_W(p32)), scale);
    }
}

static inline HVX_Vector hvx_dequantize_tiled_f16_gather4(const uint8_t * p, uint32_t r_byte) {
    HVX_Vector w0  = Q6_V_vror_VR(hvx_vmem(p + 0 * VLEN), r_byte);
    HVX_Vector w1  = Q6_V_vror_VR(hvx_vmem(p + 1 * VLEN), r_byte);
    HVX_Vector w01 = Q6_V_lo_W(Q6_W_vshuff_VVR(w1, w0, 4));
    HVX_Vector w2  = Q6_V_vror_VR(hvx_vmem(p + 2 * VLEN), r_byte);
    HVX_Vector w3  = Q6_V_vror_VR(hvx_vmem(p + 3 * VLEN), r_byte);
    HVX_Vector w23 = Q6_V_lo_W(Q6_W_vshuff_VVR(w3, w2, 4));
    return Q6_V_lo_W(Q6_W_vshuff_VVR(w23, w01, 8));
}

static inline void hvx_dequantize_row_tiled_f16_f32(float * dst_spad, const uint8_t * src_spad, uint32_t n_k_tiles, uint32_t tile_stride, uint32_t row) {
    const uint32_t r_byte = 4 * row;

    for (uint32_t k_tile = 0; k_tile < n_k_tiles; ++k_tile) {
        const uint8_t * tile = src_spad + k_tile * tile_stride;
        float * dst = dst_spad + k_tile * HTP_TENSOR_TILE_N_COLS;

        HVX_Vector g0 = hvx_dequantize_tiled_f16_gather4(tile + 0 * VLEN, r_byte);
        HVX_Vector g1 = hvx_dequantize_tiled_f16_gather4(tile + 4 * VLEN, r_byte);
        HVX_Vector g01 = Q6_V_lo_W(Q6_W_vshuff_VVR(g1, g0, 16));

        HVX_Vector g2 = hvx_dequantize_tiled_f16_gather4(tile + 8 * VLEN, r_byte);
        HVX_Vector g3 = hvx_dequantize_tiled_f16_gather4(tile + 12 * VLEN, r_byte);
        HVX_Vector g23 = Q6_V_lo_W(Q6_W_vshuff_VVR(g3, g2, 16));

        HVX_Vector g = Q6_V_lo_W(Q6_W_vshuff_VVR(g23, g01, 32));
        *(HVX_Vector *) dst = Q6_V_lo_W(hvx_vec_f16_to_f32(g));
    }
}

static inline void hvx_dequantize_row_tiled_q1_0_f32(float * dst_spad, const uint8_t * src_spad, uint32_t n_k_tiles, uint32_t tile_stride, uint32_t row) {
    static const uint32_t __attribute__((aligned(128))) bit_mask[32] = {
        1u <<  0, 1u <<  8, 1u << 16, 1u << 24,
        1u <<  1, 1u <<  9, 1u << 17, 1u << 25,
        1u <<  2, 1u << 10, 1u << 18, 1u << 26,
        1u <<  3, 1u << 11, 1u << 19, 1u << 27,
        1u <<  4, 1u << 12, 1u << 20, 1u << 28,
        1u <<  5, 1u << 13, 1u << 21, 1u << 29,
        1u <<  6, 1u << 14, 1u << 22, 1u << 30,
        1u <<  7, 1u << 15, 1u << 23, 1u << 31,
    };
    const HVX_Vector v_bit_mask = *(const HVX_Vector *) bit_mask;
    const HVX_Vector v_zero     = Q6_V_vzero();
    const HVX_Vector v_sign_bit = Q6_V_vsplat_R(0x80000000);

    for (uint32_t k_tile = 0; k_tile < n_k_tiles; ++k_tile) {
        const uint8_t * tile = src_spad + k_tile * tile_stride;
        float * dst = dst_spad + k_tile * HTP_TENSOR_TILE_K_Q1_0;

        const HVX_Vector scales   = hvx_vmem(tile + 512);
        const HVX_Vector scale_hf = hvx_vec_repl_f16(Q6_V_vror_VR(scales, 2 * row));
        const HVX_Vector vd       = Q6_V_lo_W(hvx_vec_f16_to_f32(scale_hf));
        const HVX_Vector neg_vd   = Q6_V_vxor_VV(vd, v_sign_bit);

        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const HVX_Vector v_bits = hvx_vec_repl_u32(Q6_V_vror_VR(hvx_vmem(tile + q * VLEN), 4 * row));
            const HVX_VectorPred q_zero = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(v_bits, v_bit_mask), v_zero);
            hvx_vmem(dst + q * 32) = Q6_V_vmux_QVV(q_zero, neg_vd, vd);
        }
    }
}

static inline void hvx_dequantize_row_tiled_q2_0_f32(float * dst_spad, const uint8_t * src_spad, uint32_t n_k_tiles, uint32_t tile_stride, uint32_t row) {
    const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector v_one   = Q6_Vb_vsplat_R(1);

    for (uint32_t k_tile = 0; k_tile < n_k_tiles; ++k_tile) {
        const uint8_t * tile = src_spad + k_tile * tile_stride;
        float * dst = dst_spad + k_tile * HTP_TENSOR_TILE_K_Q2_0;

        const HVX_Vector v_packed = hvx_dequantize_tiled_f16_gather4(tile, 4 * row);
        const HVX_Vector p0 = Q6_V_vand_VV(v_packed, mask_03);
        const HVX_Vector p1 = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_packed, 2), mask_03);
        const HVX_Vector p2 = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_packed, 4), mask_03);
        const HVX_Vector p3 = Q6_Vub_vlsr_VubR(v_packed, 6);

        const HVX_Vector p01 = Q6_V_lo_W(Q6_W_vshuff_VVR(p1, p0, -4));
        const HVX_Vector p23 = Q6_V_lo_W(Q6_W_vshuff_VVR(p3, p2, -4));
        const HVX_Vector vq  = Q6_Vb_vsub_VbVb(Q6_V_lo_W(Q6_W_vshuff_VVR(p23, p01, -8)), v_one);

        const HVX_Vector scales   = hvx_vmem(tile + 512);
        const HVX_Vector scale_hf = hvx_vec_repl_f16(Q6_V_vror_VR(scales, 2 * row));
        const HVX_Vector scale    = Q6_V_lo_W(hvx_vec_f16_to_f32(scale_hf));

        const HVX_VectorPair p16 = Q6_Wh_vunpack_Vb(vq);
        const HVX_VectorPair p32 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
        hvx_vmem(dst + 0)  = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_lo_W(p32)), scale);
        hvx_vmem(dst + 32) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_hi_W(p32)), scale);
    }
}

static inline void hvx_dequantize_row_tiled_iq2_nl_f32(float * dst_spad, const uint8_t * src_spad, uint32_t n_k_tiles, uint32_t tile_stride, uint32_t row) {
    const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector v_lut   = hvx_vmem(hvx_iq2_nl_lut);

    for (uint32_t k_tile = 0; k_tile < n_k_tiles; ++k_tile) {
        const uint8_t * tile = src_spad + k_tile * tile_stride;
        float * dst = dst_spad + k_tile * HTP_TENSOR_TILE_K_IQ2_NL;

        const HVX_Vector v_packed = hvx_dequantize_tiled_f16_gather4(tile, 4 * row);
        const HVX_Vector p0 = Q6_V_vand_VV(v_packed, mask_03);
        const HVX_Vector p1 = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_packed, 2), mask_03);
        const HVX_Vector p2 = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_packed, 4), mask_03);
        const HVX_Vector p3 = Q6_Vub_vlsr_VubR(v_packed, 6);

        const HVX_Vector p01 = Q6_V_lo_W(Q6_W_vshuff_VVR(p1, p0, -4));
        const HVX_Vector p23 = Q6_V_lo_W(Q6_W_vshuff_VVR(p3, p2, -4));
        const HVX_Vector idx = Q6_V_lo_W(Q6_W_vshuff_VVR(p23, p01, -8));
        const HVX_Vector vq  = Q6_Vb_vlut32_VbVbI(idx, v_lut, 0);

        const HVX_Vector scales   = hvx_vmem(tile + 512);
        const HVX_Vector sc_lo_hf = hvx_vec_repl_f16(Q6_V_vror_VR(scales, 2 * row));
        const HVX_Vector sc_hi_hf = hvx_vec_repl_f16(Q6_V_vror_VR(scales, 64 + 2 * row));
        const HVX_Vector sc_lo    = Q6_V_lo_W(hvx_vec_f16_to_f32(sc_lo_hf));
        const HVX_Vector sc_hi    = Q6_V_lo_W(hvx_vec_f16_to_f32(sc_hi_hf));

        const HVX_VectorPair p16 = Q6_Wh_vunpack_Vb(vq);
        const HVX_VectorPair p32 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
        hvx_vmem(dst + 0)  = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_lo_W(p32)), sc_lo);
        hvx_vmem(dst + 32) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_hi_W(p32)), sc_hi);
    }
}

static inline void hvx_dequantize_row_tiled_iq3_nl_f32(float * dst_spad, const uint8_t * src_spad, uint32_t n_k_tiles, uint32_t tile_stride, uint32_t row) {
    for (uint32_t k_tile = 0; k_tile < n_k_tiles; ++k_tile) {
        const uint8_t * tile = src_spad + k_tile * tile_stride;
        float * dst = dst_spad + k_tile * HTP_TENSOR_TILE_K_IQ3_NL;
        const __fp16 * sc = (const __fp16 *) (tile + 768);

        for (uint32_t half = 0; half < 2u; ++half) {
            const uint8_t * hsrc = tile + half * 384u;
            const uint8_t * ph   = hsrc + 256u + 4u * row;
            const float d = (float) sc[half * 32u + row];
            float * out = dst + half * 32u;
            for (uint32_t group = 0; group < 8u; ++group) {
                const uint32_t sub = group >> 2;
                const uint32_t sh  = 2u * (group & 3u);
                const uint8_t * in = hsrc + sub * 128u + 4u * row;
                for (uint32_t l = 0; l < 4u; ++l) {
                    const uint8_t lo2 = (in[l] >> sh) & 3u;
                    const uint8_t hi1 = (ph[l] >> group) & 1u;
                    out[4u * group + l] = d * (float) hvx_iq3_nl_kvals[lo2 | (hi1 << 2)];
                }
            }
        }
    }
}

static inline void hvx_dequantize_row_tiled_iq2_nl_g16_f32(float * dst_spad, const uint8_t * src_spad, uint32_t n_k_tiles, uint32_t tile_stride, uint32_t row) {
    for (uint32_t k_tile = 0; k_tile < n_k_tiles; ++k_tile) {
        const uint8_t * tile = src_spad + k_tile * tile_stride;
        float * dst = dst_spad + k_tile * HTP_TENSOR_TILE_K_IQ2_NL_G16;
        const uint8_t * sc = tile + 512u;

        for (uint32_t qidx = 0; qidx < 4u; ++qidx) {
            const float d = hvx_ue5m3_to_fp32(sc[qidx * 32u + row]);
            const uint8_t * in = tile + qidx * 128u + 4u * row;
            float * out = dst + qidx * 16u;
            for (uint32_t g = 0; g < 4u; ++g) {
                const uint32_t sh = 2u * g;
                for (uint32_t l = 0; l < 4u; ++l) {
                    const uint8_t q = (in[l] >> sh) & 3u;
                    out[4u * g + l] = d * (float) hvx_iq2_nl_kvals[q];
                }
            }
        }
    }
}

static inline void hvx_dequantize_row_tiled_iq3_nl_g16_f32(float * dst_spad, const uint8_t * src_spad, uint32_t n_k_tiles, uint32_t tile_stride, uint32_t row) {
    for (uint32_t k_tile = 0; k_tile < n_k_tiles; ++k_tile) {
        const uint8_t * tile = src_spad + k_tile * tile_stride;
        float * dst = dst_spad + k_tile * HTP_TENSOR_TILE_K_IQ3_NL_G16;
        const uint8_t * sc = tile + 768u;

        for (uint32_t half = 0; half < 2u; ++half) {
            const uint8_t * hsrc = tile + half * 384u;
            const uint8_t * ph   = hsrc + 256u + 4u * row;
            for (uint32_t sub = 0; sub < 2u; ++sub) {
                const uint32_t qidx = 2u * half + sub;
                const float d = hvx_ue5m3_to_fp32(sc[qidx * 32u + row]);
                const uint8_t * in = hsrc + sub * 128u + 4u * row;
                float * out = dst + qidx * 16u;
                for (uint32_t g = 0; g < 4u; ++g) {
                    const uint32_t sh    = 2u * g;
                    const uint32_t group = sub * 4u + g;
                    for (uint32_t l = 0; l < 4u; ++l) {
                        const uint8_t lo2 = (in[l] >> sh) & 3u;
                        const uint8_t hi1 = (ph[l] >> group) & 1u;
                        out[4u * g + l] = d * (float) hvx_iq3_nl_kvals[lo2 | (hi1 << 2)];
                    }
                }
            }
        }
    }
}

static inline void hvx_dequantize_row_tiled_iq5_nl_g16_f32(float * dst_spad, const uint8_t * src_spad, uint32_t n_k_tiles, uint32_t tile_stride, uint32_t row) {
    for (uint32_t k_tile = 0; k_tile < n_k_tiles; ++k_tile) {
        const uint8_t * tile = src_spad + k_tile * tile_stride;
        float * dst = dst_spad + k_tile * HTP_TENSOR_TILE_K_IQ5_NL_G16;
        const uint8_t * sc = tile + 1280u;

        for (uint32_t half = 0; half < 2u; ++half) {
            const uint8_t * hlo = tile + half * 512u;
            const uint8_t * ph  = tile + 1024u + half * 128u + 4u * row;
            for (uint32_t sub = 0; sub < 2u; ++sub) {
                const uint32_t qidx = 2u * half + sub;
                const float d = hvx_ue5m3_to_fp32(sc[qidx * 32u + row]);
                float * out = dst + qidx * 16u;
                for (uint32_t g = 0; g < 4u; ++g) {
                    const uint32_t group = sub * 4u + g;
                    const uint8_t * in = hlo + (group >> 1) * 128u + 4u * row;
                    const uint32_t sh = (group & 1u) * 4u;
                    for (uint32_t l = 0; l < 4u; ++l) {
                        const uint8_t lo4 = (in[l] >> sh) & 0x0Fu;
                        const uint8_t hi1 = (ph[l] >> group) & 1u;
                        out[4u * g + l] = d * (float) hvx_iq5_nl_kvals[lo4 | (hi1 << 4)];
                    }
                }
            }
        }
    }
}

#endif // HVX_QUANT_H
