// Dynamic quantizers that produce tiled activations

static const uint8_t __attribute__((aligned(128))) hvx_mm_act_repl4_ctrl[128] = {
    0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x04, 0x04, 0x08, 0x08, 0x08, 0x08, 0x04, 0x04, 0x04, 0x04,
    0x10, 0x10, 0x10, 0x10, 0x04, 0x04, 0x04, 0x04, 0x08, 0x08, 0x08, 0x08, 0x04, 0x04, 0x04, 0x04,
    0x20, 0x20, 0x20, 0x20, 0x04, 0x04, 0x04, 0x04, 0x08, 0x08, 0x08, 0x08, 0x04, 0x04, 0x04, 0x04,
    0x10, 0x10, 0x10, 0x10, 0x04, 0x04, 0x04, 0x04, 0x08, 0x08, 0x08, 0x08, 0x04, 0x04, 0x04, 0x04,
    0x40, 0x40, 0x40, 0x40, 0x04, 0x04, 0x04, 0x04, 0x08, 0x08, 0x08, 0x08, 0x04, 0x04, 0x04, 0x04,
    0x10, 0x10, 0x10, 0x10, 0x04, 0x04, 0x04, 0x04, 0x08, 0x08, 0x08, 0x08, 0x04, 0x04, 0x04, 0x04,
    0x20, 0x20, 0x20, 0x20, 0x04, 0x04, 0x04, 0x04, 0x08, 0x08, 0x08, 0x08, 0x04, 0x04, 0x04, 0x04,
    0x10, 0x10, 0x10, 0x10, 0x04, 0x04, 0x04, 0x04, 0x08, 0x08, 0x08, 0x08, 0x04, 0x04, 0x04, 0x04,
};

// Direct-FP32 128-element (4 x 32-element) Q8 block quantizer core shared by q8_0, q8_1, and
// compact_b128 activation quantizers (guaranteeing 0-ULP parity across all three formats):
//   - 4-way parallel abs-max reduction (12 ops vs 40 ops)
//   - Single FP32 reciprocal (hvx_vec_inverse_f32_guard + <2^-100 subnormal clamp)
//   - 3-op pure-HVX vdeal(-4) broadcast + direct FP32 magic-add rounding + vpack
// Outputs:
//   return:      vx_i8 = 4 x 32 packed int8 quants
//   *out_vd4_sf: [d0, d1, d2, d3] x 8 (FP32, with d < 2^-100 clamped to 0.0f)
//   *out_vd4_hf: [d0, d1, d2, d3] x 16 (FP16)
static inline HVX_Vector quantize_4x32_f32_to_i8_fp32(
        const HVX_Vector * restrict vx,
        HVX_Vector * restrict out_vd4_sf,
        HVX_Vector * restrict out_vd4_hf) {
    const HVX_Vector zero         = Q6_V_vzero();
    const HVX_Vector v_inv127_sf  = hvx_vec_splat_f32(1.0f / 127.0f);
    const HVX_Vector nan_inf_mask = Q6_V_vsplat_R(0x7f800000);
#if __HVX_ARCH__ >= 79
    const HVX_Vector v_magic_sf   = Q6_V_vsplat_R(0x4B400000);
#else
    const HVX_Vector v_magic_sf   = Q6_V_vsplat_R(0x48400000);
    const HVX_Vector v_rnd_q6     = Q6_Vh_vsplat_R(1 << 9);
#endif
    const HVX_Vector x0 = vx[0], x1 = vx[1], x2 = vx[2], x3 = vx[3];

    HVX_Vector_x4 vabs4 = { .v = {
        hvx_vec_abs_f32(x0), hvx_vec_abs_f32(x1),
        hvx_vec_abs_f32(x2), hvx_vec_abs_f32(x3),
    } };
    const HVX_Vector vmax4_sf = hvx_vec_reduce_max_f32x4(vabs4);
    const HVX_Vector vd4_sf   = hvx_vec_mul_f32_f32(vmax4_sf, v_inv127_sf);
    const HVX_Vector vd4_safe = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R(0x0D800000), vd4_sf), zero, vd4_sf);
    const HVX_Vector vd4_hf   = hvx_vec_f32_to_f16(vd4_safe, vd4_safe);
    const HVX_Vector vd4_inv  = hvx_vec_inverse_f32_guard(vd4_safe, nan_inf_mask);

    const HVX_VectorPair p0   = Q6_W_vdeal_VVR(vd4_inv, vd4_inv, -4);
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
    *out_vd4_sf = vd4_safe;
    *out_vd4_hf = vd4_hf;
    return Q6_Vb_vpack_VhVh_sat(vx23_i16, vx01_i16);
}

// q8_1: vector 8 holds fp16 scale d replicated; vector 9 holds fp16 offset d * sum(q) replicated.
static inline void quantize_block_f32_q8_1_tiled(float * restrict x, uint8_t * restrict y_block) {
    assert((unsigned long) x % 128 == 0);
    assert((unsigned long) y_block % 128 == 0);

    HVX_Vector vd4_sf, vd4_hf;
    const HVX_Vector vx_i8 = quantize_4x32_f32_to_i8_fp32((const HVX_Vector *) x, &vd4_sf, &vd4_hf);

    const HVX_Vector ones = Q6_Vb_vsplat_R(1);
    HVX_Vector v_s16 = Q6_Vw_vrmpy_VbVb(vx_i8, ones);
    v_s16 = Q6_Vw_vadd_VwVw(v_s16, Q6_V_vror_VR(v_s16, 4));
    v_s16 = Q6_Vw_vadd_VwVw(v_s16, Q6_V_vror_VR(v_s16, 8));
    const HVX_Vector     t1    = Q6_V_lo_W(Q6_W_vdeal_VVR(v_s16, v_s16, -4));
    const HVX_Vector     t2    = Q6_V_lo_W(Q6_W_vdeal_VVR(t1, t1, -4));
    const HVX_VectorPair vp3   = Q6_W_vdeal_VVR(t2, t2, -4);
    const HVX_Vector     v_s32 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(vp3), Q6_V_hi_W(vp3));

    const HVX_Vector voff4_sf = hvx_vec_mul_f32_f32(vd4_sf, Q6_Vsf_equals_Vw(v_s32));
    const HVX_Vector voff4_hf = hvx_vec_f32_to_f16(voff4_sf, Q6_V_vzero());
    const HVX_Vector v_repl_ctrl = *(const HVX_Vector *) hvx_mm_act_repl4_ctrl;

#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (int b = 0; b < 4; b++) {
        const HVX_Vector v_act    = Q6_V_vror_VR(vx_i8, b * 32);
        const HVX_Vector r_scale  = hvx_vec_repl_f16(Q6_V_vror_VR(vd4_hf,   b * 2));
        const HVX_Vector r_offset = hvx_vec_repl_f16(Q6_V_vror_VR(voff4_hf, b * 2));

        HVX_Vector * restrict dst = (HVX_Vector *) (y_block + b * 1280);
        dst[0] = Q6_V_vdelta_VV(v_act, v_repl_ctrl);
        dst[1] = Q6_V_vdelta_VV(Q6_V_vror_VR(v_act, 4),  v_repl_ctrl);
        dst[2] = Q6_V_vdelta_VV(Q6_V_vror_VR(v_act, 8),  v_repl_ctrl);
        dst[3] = Q6_V_vdelta_VV(Q6_V_vror_VR(v_act, 12), v_repl_ctrl);
        dst[4] = Q6_V_vdelta_VV(Q6_V_vror_VR(v_act, 16), v_repl_ctrl);
        dst[5] = Q6_V_vdelta_VV(Q6_V_vror_VR(v_act, 20), v_repl_ctrl);
        dst[6] = Q6_V_vdelta_VV(Q6_V_vror_VR(v_act, 24), v_repl_ctrl);
        dst[7] = Q6_V_vdelta_VV(Q6_V_vror_VR(v_act, 28), v_repl_ctrl);
        dst[8] = r_scale;
        dst[9] = r_offset;
    }
}

// Direct FP32 -> int8 + packed 16-k half-sum helper for one 128-element half of struct htp_q8_1_s16_sb256.
static inline HVX_Vector quantize_half_f32_q8_1_s16_fp32(
        const HVX_Vector * restrict vx, HVX_Vector vd_inv_sf, HVX_Vector v_magic_sf,
        HVX_Vector ones, int8_t * restrict dst_q) {
#if __HVX_ARCH__ >= 79
    const HVX_Vector r0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vx[0], vd_inv_sf), v_magic_sf);
    const HVX_Vector r1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vx[1], vd_inv_sf), v_magic_sf);
    const HVX_Vector r2 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vx[2], vd_inv_sf), v_magic_sf);
    const HVX_Vector r3 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vx[3], vd_inv_sf), v_magic_sf);
#else
    const HVX_Vector r0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vx[0], vd_inv_sf), v_magic_sf));
    const HVX_Vector r1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vx[1], vd_inv_sf), v_magic_sf));
    const HVX_Vector r2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vx[2], vd_inv_sf), v_magic_sf));
    const HVX_Vector r3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vx[3], vd_inv_sf), v_magic_sf));
#endif
    const HVX_Vector i0 = Q6_Vw_vsub_VwVw(r0, v_magic_sf);
    const HVX_Vector i1 = Q6_Vw_vsub_VwVw(r1, v_magic_sf);
    const HVX_Vector i2 = Q6_Vw_vsub_VwVw(r2, v_magic_sf);
    const HVX_Vector i3 = Q6_Vw_vsub_VwVw(r3, v_magic_sf);

    HVX_Vector vx01_i16 = Q6_Vh_vpack_VwVw_sat(i1, i0);
    HVX_Vector vx23_i16 = Q6_Vh_vpack_VwVw_sat(i3, i2);
#if __HVX_ARCH__ < 79
    const HVX_Vector v_rnd_q6 = Q6_Vh_vsplat_R(1 << 9);
    vx01_i16 = Q6_Vh_vmpy_VhVh_s1_rnd_sat(vx01_i16, v_rnd_q6);
    vx23_i16 = Q6_Vh_vmpy_VhVh_s1_rnd_sat(vx23_i16, v_rnd_q6);
#endif
    const HVX_Vector vx_i8 = Q6_Vb_vpack_VhVh_sat(vx23_i16, vx01_i16);
    hvx_vmem(dst_q) = vx_i8;

    HVX_Vector v_sums = Q6_Vw_vrmpy_VbVb(vx_i8, ones);
    v_sums = Q6_Vw_vadd_VwVw(v_sums, Q6_V_vror_VR(v_sums, 4));
    v_sums = Q6_Vw_vadd_VwVw(v_sums, Q6_V_vror_VR(v_sums, 8));
    // Pack (sum[16..31] << 16 | (sum[0..15] & 0xFFFF)) from words 0, 8, 16, 24 into words 0..3.
    HVX_Vector v_p = Q6_Vh_vshuffe_VhVh(Q6_V_vror_VR(v_sums, 16), v_sums);
    v_p = Q6_V_lo_W(Q6_W_vdeal_VVR(v_p, v_p, -4));
    v_p = Q6_V_lo_W(Q6_W_vdeal_VVR(v_p, v_p, -4));
    return Q6_V_lo_W(Q6_W_vdeal_VVR(v_p, v_p, -4));
}

// Compact Q8_1_S16 quantizer for one 128-element half (half=0 or half=1) of a 256-k super-block.
// Half 0 writes q[0..127], sums[0..3], d_f32 + zero pad[92]; half 1 writes q[128..255], sums[4..7]
// so block-parallel HVX threads write strictly disjoint byte ranges in struct htp_q8_1_s16_sb256.
static inline void quantize_block_f32_q8_1_s16_tiled(
        float * restrict x, uint8_t * restrict y_sb, const float * restrict x_sb, uint32_t half) {
    assert((unsigned long) x % 128 == 0);
    assert((unsigned long) y_sb % 128 == 0);
    assert((unsigned long) x_sb % 128 == 0);

    const HVX_Vector zero         = Q6_V_vzero();
    const HVX_Vector ones         = Q6_Vb_vsplat_R(1);
    const HVX_Vector v_inv127_sf  = hvx_vec_splat_f32(1.0f / 127.0f);
    const HVX_Vector nan_inf_mask = Q6_V_vsplat_R(0x7f800000);
#if __HVX_ARCH__ >= 79
    const HVX_Vector v_magic_sf   = Q6_V_vsplat_R(0x4B400000);
#else
    const HVX_Vector v_magic_sf   = Q6_V_vsplat_R(0x48400000);
#endif

    const HVX_Vector * restrict vsb = (const HVX_Vector *) x_sb;
    HVX_Vector vm = hvx_vec_abs_f32(vsb[0]);
    #pragma unroll
    for (int i = 1; i < 8; i++) {
        vm = Q6_Vsf_vmax_VsfVsf(vm, hvx_vec_abs_f32(vsb[i]));
    }
    const HVX_Vector vmax_sf   = hvx_vec_reduce_max_f32(vm);
    const HVX_Vector vd_sf     = hvx_vec_mul_f32_f32(vmax_sf, v_inv127_sf);
    const HVX_Vector vd_safe   = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R(0x0D800000), vd_sf), zero, vd_sf);
    const HVX_Vector vd_inv_sf = hvx_vec_inverse_f32_guard(vd_safe, nan_inf_mask);

    struct htp_q8_1_s16_sb256 * restrict dst = (struct htp_q8_1_s16_sb256 *) y_sb;
    if (half == 0u) {
        hvx_vec_store_u(&dst->d_f32, 96, Q6_V_vmux_QVV(Q6_Q_vsetq_R(4), vd_safe, zero));
    }

    const HVX_Vector v_p = quantize_half_f32_q8_1_s16_fp32(
        (const HVX_Vector *) x, vd_inv_sf, v_magic_sf, ones, dst->q + half * 128u);
    hvx_vec_store_u(dst->sums + half * 4u, 16, v_p);
}

static inline void quantize_block_f32_q8_0_tiled(float * restrict x, uint8_t * restrict y_block) {
    assert((unsigned long) x % 128 == 0);
    assert((unsigned long) y_block % 128 == 0);

    HVX_Vector vd4_sf, vd4_hf;
    const HVX_Vector vx_i8 = quantize_4x32_f32_to_i8_fp32((const HVX_Vector *) x, &vd4_sf, &vd4_hf);
    const HVX_Vector v_repl_ctrl = *(const HVX_Vector *) hvx_mm_act_repl4_ctrl;

#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (int b = 0; b < 4; b++) {
        const HVX_Vector v_act   = Q6_V_vror_VR(vx_i8, b * 32);
        const HVX_Vector r_scale = hvx_vec_repl_f16(Q6_V_vror_VR(vd4_hf, b * 2));

        HVX_Vector * restrict dst = (HVX_Vector *) (y_block + b * 1152);
        dst[0] = Q6_V_vdelta_VV(v_act, v_repl_ctrl);
        dst[1] = Q6_V_vdelta_VV(Q6_V_vror_VR(v_act, 4),  v_repl_ctrl);
        dst[2] = Q6_V_vdelta_VV(Q6_V_vror_VR(v_act, 8),  v_repl_ctrl);
        dst[3] = Q6_V_vdelta_VV(Q6_V_vror_VR(v_act, 12), v_repl_ctrl);
        dst[4] = Q6_V_vdelta_VV(Q6_V_vror_VR(v_act, 16), v_repl_ctrl);
        dst[5] = Q6_V_vdelta_VV(Q6_V_vror_VR(v_act, 20), v_repl_ctrl);
        dst[6] = Q6_V_vdelta_VV(Q6_V_vror_VR(v_act, 24), v_repl_ctrl);
        dst[7] = Q6_V_vdelta_VV(Q6_V_vror_VR(v_act, 28), v_repl_ctrl);
        dst[8] = r_scale;
    }
}

static __attribute__((noinline, unused)) void quantize_row_f32_q8_0_tiled(
        float * restrict x, uint8_t * restrict y, uint32_t k) {
    assert(k % 32 == 0);
    const uint32_t qk = HTP_MM_ACT_BLOCK_K;
    const uint32_t nb = (k + qk - 1) / qk;

    for (uint32_t i = 0; i < nb; i++) {
        uint8_t * restrict y_block = y + i * 4 * 1152;
        quantize_block_f32_q8_0_tiled(x + i * qk, y_block);
    }
}

static __attribute__((noinline, unused)) void quantize_row_f32_q8_1_tiled(
        float * restrict x, uint8_t * restrict y, uint32_t k) {
    assert(k % 32 == 0);
    const uint32_t qk = HTP_MM_ACT_BLOCK_K;
    const uint32_t nb = (k + qk - 1) / qk;

    for (uint32_t i = 0; i < nb; i++) {
        uint8_t * restrict y_block = y + i * 4 * 1280;
        quantize_block_f32_q8_1_tiled(x + i * qk, y_block);
    }
}

// Finish one 128-element (4 x 32) compact block given precomputed FP32 reciprocal [inv0..3]x8,
// clamped FP32 scales [d0..3]x8, and FP16 scales [d0..3] in bytes [0..7].
static inline void quantize_finish_128_q8_compact_fp32(
        const HVX_Vector * restrict vx,
        HVX_Vector vd4_inv,
        HVX_Vector vd4_safe,
        HVX_Vector vd4_hf,
        uint8_t * restrict y_block) {
    const HVX_Vector zero = Q6_V_vzero();
#if __HVX_ARCH__ >= 79
    const HVX_Vector v_magic_sf = Q6_V_vsplat_R(0x4B400000);
#else
    const HVX_Vector v_magic_sf = Q6_V_vsplat_R(0x48400000);
    const HVX_Vector v_rnd_q6   = Q6_Vh_vsplat_R(1 << 9);
#endif
    const HVX_VectorPair p0   = Q6_W_vdeal_VVR(vd4_inv, vd4_inv, -4);
    const HVX_VectorPair p02  = Q6_W_vdeal_VVR(Q6_V_lo_W(p0), Q6_V_lo_W(p0), -4);
    const HVX_VectorPair p13  = Q6_W_vdeal_VVR(Q6_V_hi_W(p0), Q6_V_hi_W(p0), -4);
    const HVX_Vector     inv0 = Q6_V_lo_W(p02);
    const HVX_Vector     inv2 = Q6_V_hi_W(p02);
    const HVX_Vector     inv1 = Q6_V_lo_W(p13);
    const HVX_Vector     inv3 = Q6_V_hi_W(p13);

#if __HVX_ARCH__ >= 79
    const HVX_Vector r0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vx[0], inv0), v_magic_sf);
    const HVX_Vector r1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vx[1], inv1), v_magic_sf);
    const HVX_Vector r2 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vx[2], inv2), v_magic_sf);
    const HVX_Vector r3 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vx[3], inv3), v_magic_sf);
#else
    const HVX_Vector r0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vx[0], inv0), v_magic_sf));
    const HVX_Vector r1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vx[1], inv1), v_magic_sf));
    const HVX_Vector r2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vx[2], inv2), v_magic_sf));
    const HVX_Vector r3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vx[3], inv3), v_magic_sf));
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
    const HVX_Vector vx_i8 = Q6_Vb_vpack_VhVh_sat(vx23_i16, vx01_i16);

    struct htp_q8_compact_b128 * restrict dst = (struct htp_q8_compact_b128 *) y_block;
    hvx_vmem(dst->q) = vx_i8;

    const HVX_Vector ones = Q6_Vb_vsplat_R(1);
    HVX_Vector v_s16 = Q6_Vw_vrmpy_VbVb(vx_i8, ones);
    v_s16 = Q6_Vw_vadd_VwVw(v_s16, Q6_V_vror_VR(v_s16, 4));
    v_s16 = Q6_Vw_vadd_VwVw(v_s16, Q6_V_vror_VR(v_s16, 8));
    // Extract words 0,4,8,12,16,20,24,28 from v_s16 into {sum_lo16[0..3]} and {sum_hi16[0..3]} in words [0..3].
    const HVX_Vector     t1    = Q6_V_lo_W(Q6_W_vdeal_VVR(v_s16, v_s16, -4));
    const HVX_Vector     t2    = Q6_V_lo_W(Q6_W_vdeal_VVR(t1, t1, -4));
    const HVX_VectorPair vp3   = Q6_W_vdeal_VVR(t2, t2, -4);
    const HVX_Vector     v_lo  = Q6_V_lo_W(vp3);
    const HVX_Vector     v_hi  = Q6_V_hi_W(vp3);
    const HVX_Vector     v_s32 = Q6_Vw_vadd_VwVw(v_lo, v_hi);
    const HVX_Vector     v_x8  = Q6_Vw_vasl_VwR(v_s32, 3);

    // Single-vector FP32 offset s[0..3] = d[0..3] * sum32[0..3] -> fp16 [s0..s3] in bytes [0..7].
    const HVX_Vector voff4_sf = hvx_vec_mul_f32_f32(vd4_safe, Q6_Vsf_equals_Vw(v_s32));
    const HVX_Vector voff4_hf = hvx_vec_f32_to_f16(voff4_sf, zero);
    // Interleave {d[b], s[b]} into 4 x uint32_t ds_f16[b] = (s[b] << 16) | d[b] in bytes [0..15].
    const HVX_Vector v_ds     = Q6_V_lo_W(Q6_W_vshuff_VVR(voff4_hf, vd4_hf, -2));

    // Pack [v_ds (16B), v_lo (16B), v_hi (16B), v_x8 (16B), zero (64B)] with zero Q-predicates.
    const HVX_Vector p01   = Q6_V_lo_W(Q6_W_vshuff_VVR(v_lo, v_ds, 16));
    const HVX_Vector p23   = Q6_V_lo_W(Q6_W_vshuff_VVR(v_x8, v_hi, 16));
    const HVX_Vector p0123 = Q6_V_lo_W(Q6_W_vshuff_VVR(p23, p01, 32));
    hvx_vmem(dst->ds_f16)  = Q6_V_lo_W(Q6_W_vshuff_VVR(zero, p0123, 64));
}

// Compact 128-k (4 x 32-k) Q8_0/Q8_1 activation quantizer writing struct htp_q8_compact_b128 (256 B).
// Bit-exact with quantize_block_f32_q8_0_tiled (q, d_f16) and quantize_block_f32_q8_1_tiled (q, d_f16, s_f16),
// plus precomputed 16-k half-sums (sum_lo16, sum_hi16 for Q6_K) and 8*sum32 (sum_x8 for Q4_0).
// Writes just two aligned 128B HVX vectors (vs 36-40 replicated vectors = 4608-5120 B).
static __attribute__((noinline, unused)) void quantize_block_f32_q8_compact_tiled(float * restrict x, uint8_t * restrict y_block) {
    assert((unsigned long) x % 128 == 0);
    assert((unsigned long) y_block % 128 == 0);

    const HVX_Vector * restrict vx = (const HVX_Vector *) x;
    const HVX_Vector zero         = Q6_V_vzero();
    const HVX_Vector v_inv127_sf  = hvx_vec_splat_f32(1.0f / 127.0f);
    const HVX_Vector nan_inf_mask = Q6_V_vsplat_R(0x7f800000);

    HVX_Vector_x4 vabs4 = { .v = {
        hvx_vec_abs_f32(vx[0]), hvx_vec_abs_f32(vx[1]),
        hvx_vec_abs_f32(vx[2]), hvx_vec_abs_f32(vx[3]),
    } };
    const HVX_Vector vmax4_sf = hvx_vec_reduce_max_f32x4(vabs4);
    const HVX_Vector vd4_sf   = hvx_vec_mul_f32_f32(vmax4_sf, v_inv127_sf);
    const HVX_Vector vd4_safe = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R(0x0D800000), vd4_sf), zero, vd4_sf);
    const HVX_Vector vd4_hf   = hvx_vec_f32_to_f16(vd4_safe, vd4_safe);
    const HVX_Vector vd4_inv  = hvx_vec_inverse_f32_guard(vd4_safe, nan_inf_mask);

    quantize_finish_128_q8_compact_fp32(vx, vd4_inv, vd4_safe, vd4_hf, y_block);
}

static __attribute__((noinline, unused)) void quantize_row_f32_q8_compact_tiled(
        float * restrict x, uint8_t * restrict y, uint32_t k) {
    assert(k % 32 == 0);
    const uint32_t qk = HTP_MM_ACT_BLOCK_K;
    const uint32_t nb = (k + qk - 1) / qk;

    const HVX_Vector zero         = Q6_V_vzero();
    const HVX_Vector v_inv127_sf  = hvx_vec_splat_f32(1.0f / 127.0f);
    const HVX_Vector nan_inf_mask = Q6_V_vsplat_R(0x7f800000);
    const HVX_Vector v_min_d      = Q6_V_vsplat_R(0x0D800000);

    // Batch 2 x 128-element blocks (256 elements = 8 x 32-element sub-blocks) per iteration so
    // a single hvx_vec_inverse_f32_guard computes all 8 reciprocals at once (halving NR latency).
    uint32_t i = 0;
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (; i + 1u < nb; i += 2u) {
        const HVX_Vector * restrict vx = (const HVX_Vector *) (x + i * qk);
        HVX_Vector_x4 vabs_a = { .v = {
            hvx_vec_abs_f32(vx[0]), hvx_vec_abs_f32(vx[1]),
            hvx_vec_abs_f32(vx[2]), hvx_vec_abs_f32(vx[3]),
        } };
        HVX_Vector_x4 vabs_b = { .v = {
            hvx_vec_abs_f32(vx[4]), hvx_vec_abs_f32(vx[5]),
            hvx_vec_abs_f32(vx[6]), hvx_vec_abs_f32(vx[7]),
        } };
        const HVX_Vector vmax4_a  = hvx_vec_reduce_max_f32x4(vabs_a);
        const HVX_Vector vmax4_b  = hvx_vec_reduce_max_f32x4(vabs_b);
        // [m0..m3, m4..m7] x 4 across the 32 FP32 lanes
        const HVX_Vector vmax8_sf = Q6_V_lo_W(Q6_W_vshuff_VVR(vmax4_b, vmax4_a, 16));
        const HVX_Vector vd8_sf   = hvx_vec_mul_f32_f32(vmax8_sf, v_inv127_sf);
        const HVX_Vector vd8_safe = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(v_min_d, vd8_sf), zero, vd8_sf);
        const HVX_Vector vd8_hf   = hvx_vec_f32_to_f16(vd8_safe, vd8_safe);
        const HVX_Vector vd8_inv  = hvx_vec_inverse_f32_guard(vd8_safe, nan_inf_mask);

        const HVX_VectorPair inv_ab  = Q6_W_vdeal_VVR(vd8_inv,  vd8_inv,  -16);
        const HVX_VectorPair safe_ab = Q6_W_vdeal_VVR(vd8_safe, vd8_safe, -16);

        uint8_t * restrict y_pair = y + i * HTP_MM_ACT_B128_SIZE_Q8_COMPACT;
        quantize_finish_128_q8_compact_fp32(vx + 0u, Q6_V_lo_W(inv_ab), Q6_V_lo_W(safe_ab), vd8_hf,
                                            y_pair);
        quantize_finish_128_q8_compact_fp32(vx + 4u, Q6_V_hi_W(inv_ab), Q6_V_hi_W(safe_ab), Q6_V_vror_VR(vd8_hf, 8),
                                            y_pair + HTP_MM_ACT_B128_SIZE_Q8_COMPACT);
    }
    if (i < nb) {
        quantize_block_f32_q8_compact_tiled(x + i * qk, y + i * HTP_MM_ACT_B128_SIZE_Q8_COMPACT);
    }
}

// Finish one 256-element super-block of struct htp_q8_1_s16_sb256 given precomputed FP32 scale & reciprocal.
static inline void quantize_finish_256_q8_1_s16_fp32(
        const HVX_Vector * restrict vsb, HVX_Vector vd_safe, HVX_Vector vd_inv_sf,
        HVX_Vector v_magic_sf, HVX_Vector ones, struct htp_q8_1_s16_sb256 * restrict dst) {
    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector v_p0 = quantize_half_f32_q8_1_s16_fp32(vsb + 0u, vd_inv_sf, v_magic_sf, ones, dst->q + 0u);
    const HVX_Vector v_p1 = quantize_half_f32_q8_1_s16_fp32(vsb + 4u, vd_inv_sf, v_magic_sf, ones, dst->q + 128u);

    // Pack [sums[0..3] (16B), sums[4..7] (16B), d_f32 (4B), zero (92B)] into one aligned 128B store.
    const HVX_Vector v_d0  = Q6_V_vmux_QVV(Q6_Q_vsetq_R(4), vd_safe, zero);
    const HVX_Vector p01   = Q6_V_lo_W(Q6_W_vshuff_VVR(v_p1, v_p0, 16));
    const HVX_Vector p23   = Q6_V_lo_W(Q6_W_vshuff_VVR(zero, v_d0, 16));
    const HVX_Vector p0123 = Q6_V_lo_W(Q6_W_vshuff_VVR(p23, p01, 32));
    hvx_vmem(dst->sums)    = Q6_V_lo_W(Q6_W_vshuff_VVR(zero, p0123, 64));
}

static __attribute__((noinline, unused)) void quantize_row_f32_q8_1_s16_tiled(
        float * restrict x, uint8_t * restrict y, uint32_t k) {
    assert(k % 256 == 0);
    assert((unsigned long) x % 128 == 0);
    assert((unsigned long) y % 128 == 0);

    const HVX_Vector zero         = Q6_V_vzero();
    const HVX_Vector ones         = Q6_Vb_vsplat_R(1);
    const HVX_Vector v_inv127_sf  = hvx_vec_splat_f32(1.0f / 127.0f);
    const HVX_Vector nan_inf_mask = Q6_V_vsplat_R(0x7f800000);
    const HVX_Vector v_min_d      = Q6_V_vsplat_R(0x0D800000);
#if __HVX_ARCH__ >= 79
    const HVX_Vector v_magic_sf   = Q6_V_vsplat_R(0x4B400000);
#else
    const HVX_Vector v_magic_sf   = Q6_V_vsplat_R(0x48400000);
#endif

    const uint32_t n_sb = k / 256u;
    uint32_t sb = 0;

    // Batch 2 x 256-element super-blocks (512 elements) per iteration so a single
    // 2-way max reduction + single hvx_vec_inverse_f32_guard serves both super-blocks.
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (; sb + 1u < n_sb; sb += 2u) {
        const HVX_Vector * restrict vsb0 = (const HVX_Vector *) (x + sb * 256u);
        const HVX_Vector * restrict vsb1 = vsb0 + 8u;

        HVX_Vector vm0 = hvx_vec_abs_f32(vsb0[0]);
        HVX_Vector vm1 = hvx_vec_abs_f32(vsb1[0]);
        #pragma unroll
        for (int i = 1; i < 8; i++) {
            vm0 = Q6_Vsf_vmax_VsfVsf(vm0, hvx_vec_abs_f32(vsb0[i]));
            vm1 = Q6_Vsf_vmax_VsfVsf(vm1, hvx_vec_abs_f32(vsb1[i]));
        }
        // 2-way parallel FP32 max reduction: [m0, m1] x 16 across all 32 lanes (10 ops for both SBs).
        const HVX_VectorPair mp01 = Q6_W_vshuff_VVR(vm1, vm0, 4);
        HVX_Vector vmax01_sf = Q6_Vsf_vmax_VsfVsf(Q6_V_lo_W(mp01), Q6_V_hi_W(mp01));
        vmax01_sf = Q6_Vsf_vmax_VsfVsf(vmax01_sf, Q6_V_vror_VR(vmax01_sf, VLEN / 2));
        vmax01_sf = Q6_Vsf_vmax_VsfVsf(vmax01_sf, Q6_V_vror_VR(vmax01_sf, VLEN / 4));
        vmax01_sf = Q6_Vsf_vmax_VsfVsf(vmax01_sf, Q6_V_vror_VR(vmax01_sf, VLEN / 8));
        vmax01_sf = Q6_Vsf_vmax_VsfVsf(vmax01_sf, Q6_V_vror_VR(vmax01_sf, VLEN / 16));

        const HVX_Vector vd01_sf   = hvx_vec_mul_f32_f32(vmax01_sf, v_inv127_sf);
        const HVX_Vector vd01_safe = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(v_min_d, vd01_sf), zero, vd01_sf);
        const HVX_Vector vd01_inv  = hvx_vec_inverse_f32_guard(vd01_safe, nan_inf_mask);

        const HVX_VectorPair inv_01 = Q6_W_vdeal_VVR(vd01_inv, vd01_inv, -4);

        // vd01_safe has [d0, d1, ...] so bytes [0..3] are d0, and vror(4) puts d1 at bytes [0..3].
        uint8_t * restrict y_pair = y + sb * HTP_MM_ACT_SB256_SIZE_Q8_1_S16;
        quantize_finish_256_q8_1_s16_fp32(vsb0, vd01_safe, Q6_V_lo_W(inv_01), v_magic_sf, ones,
                                          (struct htp_q8_1_s16_sb256 *) y_pair);
        quantize_finish_256_q8_1_s16_fp32(vsb1, Q6_V_vror_VR(vd01_safe, 4), Q6_V_hi_W(inv_01), v_magic_sf, ones,
                                          (struct htp_q8_1_s16_sb256 *) (y_pair + HTP_MM_ACT_SB256_SIZE_Q8_1_S16));
    }
    if (sb < n_sb) {
        const HVX_Vector * restrict vsb = (const HVX_Vector *) (x + sb * 256u);
        HVX_Vector vm = hvx_vec_abs_f32(vsb[0]);
        #pragma unroll
        for (int i = 1; i < 8; i++) {
            vm = Q6_Vsf_vmax_VsfVsf(vm, hvx_vec_abs_f32(vsb[i]));
        }
        const HVX_Vector vmax_sf   = hvx_vec_reduce_max_f32(vm);
        const HVX_Vector vd_sf     = hvx_vec_mul_f32_f32(vmax_sf, v_inv127_sf);
        const HVX_Vector vd_safe   = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(v_min_d, vd_sf), zero, vd_sf);
        const HVX_Vector vd_inv_sf = hvx_vec_inverse_f32_guard(vd_safe, nan_inf_mask);

        quantize_finish_256_q8_1_s16_fp32(
            vsb, vd_safe, vd_inv_sf, v_magic_sf, ones,
            (struct htp_q8_1_s16_sb256 *) (y + sb * HTP_MM_ACT_SB256_SIZE_Q8_1_S16));
    }
}

static inline void quantize_half_f16_tiled_splat(HVX_Vector v_src, HVX_Vector * restrict dst) {
    static const uint8_t __attribute__((aligned(128))) repl[128] = {
        0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x04, 0x04, 0x08, 0x08, 0x08, 0x08, 0x04, 0x04, 0x04, 0x04,
        0x10, 0x10, 0x10, 0x10, 0x04, 0x04, 0x04, 0x04, 0x08, 0x08, 0x08, 0x08, 0x04, 0x04, 0x04, 0x04,
        0x20, 0x20, 0x20, 0x20, 0x04, 0x04, 0x04, 0x04, 0x08, 0x08, 0x08, 0x08, 0x04, 0x04, 0x04, 0x04,
        0x10, 0x10, 0x10, 0x10, 0x04, 0x04, 0x04, 0x04, 0x08, 0x08, 0x08, 0x08, 0x04, 0x04, 0x04, 0x04,
        0x40, 0x40, 0x40, 0x40, 0x04, 0x04, 0x04, 0x04, 0x08, 0x08, 0x08, 0x08, 0x04, 0x04, 0x04, 0x04,
        0x10, 0x10, 0x10, 0x10, 0x04, 0x04, 0x04, 0x04, 0x08, 0x08, 0x08, 0x08, 0x04, 0x04, 0x04, 0x04,
        0x20, 0x20, 0x20, 0x20, 0x04, 0x04, 0x04, 0x04, 0x08, 0x08, 0x08, 0x08, 0x04, 0x04, 0x04, 0x04,
        0x10, 0x10, 0x10, 0x10, 0x04, 0x04, 0x04, 0x04, 0x08, 0x08, 0x08, 0x08, 0x04, 0x04, 0x04, 0x04,
    };
    HVX_Vector v_repl_ctrl = *(const HVX_Vector *) repl;

    #pragma unroll(4)
    for (int cp = 0; cp < 32; cp++) {
        dst[cp] = Q6_V_vdelta_VV(cp == 0 ? v_src : Q6_V_vror_VR(v_src, cp * 4), v_repl_ctrl);
    }
}

static inline void quantize_block_f32_f16_tiled(const float * restrict x, uint8_t * restrict y_block) {
    assert((unsigned long) x % 128 == 0);
    assert((unsigned long) y_block % 128 == 0);

    const HVX_Vector * vx = (const HVX_Vector *) x;
    HVX_Vector * restrict dst = (HVX_Vector *) y_block;

    HVX_Vector vx01_hf = hvx_vec_f32_to_f16(vx[0], vx[1]);
    quantize_half_f16_tiled_splat(vx01_hf, dst);

    HVX_Vector vx23_hf = hvx_vec_f32_to_f16(vx[2], vx[3]);
    quantize_half_f16_tiled_splat(vx23_hf, dst + 32);
}

static inline void quantize_block_f16_f16_tiled(const __fp16 * restrict x, uint8_t * restrict y_block) {
    assert((unsigned long) x % 128 == 0);
    assert((unsigned long) y_block % 128 == 0);

    const HVX_Vector * vx = (const HVX_Vector *) x;
    HVX_Vector * restrict dst = (HVX_Vector *) y_block;

    quantize_half_f16_tiled_splat(vx[0], dst);
    quantize_half_f16_tiled_splat(vx[1], dst + 32);
}

static void quantize_row_f32_f16_tiled(const float * restrict x, uint8_t * restrict y, uint32_t k) {
    const uint32_t qk = HTP_MM_ACT_BLOCK_K;
    const uint32_t nb = (k + qk - 1) / qk;

    for (uint32_t i = 0; i < nb; i++) {
        uint8_t * restrict y_block = y + i * 4 * 2048;
        quantize_block_f32_f16_tiled(x + i * qk, y_block);
    }
}

static void quantize_row_f16_f16_tiled(const __fp16 * restrict x, uint8_t * restrict y, uint32_t k) {
    const uint32_t qk = HTP_MM_ACT_BLOCK_K;
    const uint32_t nb = (k + qk - 1) / qk;

    for (uint32_t i = 0; i < nb; i++) {
        uint8_t * restrict y_block = y + i * 4 * 2048;
        quantize_block_f16_f16_tiled(x + i * qk, y_block);
    }
}

// Dot kernels & helpers that consume tiled activations

static inline HVX_Vector hvx_vec_mul_f16_f16_to_f32_lower32(HVX_Vector v1, HVX_Vector v2) {
#if __HVX_ARCH__ >= 79
    HVX_VectorPair p = Q6_Wsf_vmpy_VhfVhf(v1, v2);
    return Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_hi_W(p), Q6_V_lo_W(p), -4));
#else
    HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(v1, v2);
    HVX_Vector hi = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(p));
    HVX_Vector lo = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p));
    return Q6_V_lo_W(Q6_W_vshuff_VVR(hi, lo, -4));
#endif
}

// both halves of hvx_vec_mul_f16_f16_to_f32_lower32: lo = products of lanes 0..31, hi = lanes 32..63
static inline HVX_VectorPair hvx_vec_mul_f16_f16_to_f32_pair(HVX_Vector v1, HVX_Vector v2) {
#if __HVX_ARCH__ >= 79
    HVX_VectorPair p = Q6_Wsf_vmpy_VhfVhf(v1, v2);
    return Q6_W_vshuff_VVR(Q6_V_hi_W(p), Q6_V_lo_W(p), -4);
#else
    HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(v1, v2);
    HVX_Vector hi = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(p));
    HVX_Vector lo = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p));
    return Q6_W_vshuff_VVR(hi, lo, -4);
#endif
}

static inline HVX_Vector unpack_and_interleave_4bit(HVX_Vector v_a, HVX_Vector v_b, HVX_Vector mask_h4) {
    HVX_Vector v_W0 = Q6_V_vand_VV(v_a, mask_h4);
    HVX_Vector v_W1 = Q6_Vub_vlsr_VubR(v_a, 4);
    HVX_Vector v_W2 = Q6_V_vand_VV(v_b, mask_h4);
    HVX_Vector v_W3 = Q6_Vub_vlsr_VubR(v_b, 4);

    HVX_VectorPair v01_pair = Q6_W_vshuff_VVR(v_W1, v_W0, -1);
    HVX_VectorPair v23_pair = Q6_W_vshuff_VVR(v_W3, v_W2, -1);
    HVX_VectorPair v0123_pair = Q6_W_vshuff_VVR(Q6_V_lo_W(v23_pair), Q6_V_lo_W(v01_pair), -2);
    return Q6_V_lo_W(v0123_pair);
}

static inline HVX_VectorPair unpack_and_interleave_4bit_x2(HVX_Vector v_src, HVX_Vector mask_h4) {
    HVX_Vector v_lo = Q6_V_vand_VV(v_src, mask_h4);
    HVX_Vector v_hi = Q6_Vub_vlsr_VubR(v_src, 4);
    HVX_VectorPair v01_pair = Q6_W_vshuff_VVR(v_hi, v_lo, -1);
    HVX_Vector v_W0 = Q6_Vh_vshuff_Vh(Q6_V_lo_W(v01_pair));
    HVX_Vector v_W1 = Q6_Vh_vshuff_Vh(Q6_V_hi_W(v01_pair));
    return Q6_W_vcombine_VV(v_W1, v_W0);
}

static inline HVX_Vector unpack_q1_0_group(
    HVX_Vector v_plane,
    int g,
    HVX_Vector v_neg_one,
    HVX_Vector v_pos_one
) {
    HVX_VectorPred q = Q6_Q_vand_VR(v_plane, 0x01010101u << g);
    return Q6_V_vmux_QVV(q, v_pos_one, v_neg_one);
}

static inline HVX_Vector accum_q1_0_32x1(
    HVX_Vector v_plane,
    const HVX_Vector * restrict v_act,
    HVX_Vector v_neg_one,
    HVX_Vector v_pos_one
) {
    HVX_Vector v_sum_lo = Q6_V_vzero();
    HVX_Vector v_sum_hi = Q6_V_vzero();

    #pragma unroll
    for (int g = 0; g < 4; g++) {
        HVX_Vector v_W_lo = unpack_q1_0_group(v_plane, g,     v_neg_one, v_pos_one);
        HVX_Vector v_W_hi = unpack_q1_0_group(v_plane, g + 4, v_neg_one, v_pos_one);
        v_sum_lo = Q6_Vw_vrmpyacc_VwVbVb(v_sum_lo, v_W_lo, v_act[g]);
        v_sum_hi = Q6_Vw_vrmpyacc_VwVbVb(v_sum_hi, v_W_hi, v_act[g + 4]);
    }

    return Q6_Vw_vadd_VwVw(v_sum_lo, v_sum_hi);
}

static inline HVX_Vector accum_4bit_32x1(
    const HVX_Vector * restrict vptr,
    const HVX_Vector * restrict v_act,
    HVX_Vector i8
) {
    const HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);

    HVX_VectorPair v_W_pair = unpack_and_interleave_4bit_x2(vptr[0], mask_h4);
    HVX_Vector v_sum0 = Q6_Vw_vrmpy_VbVb(Q6_Vb_vsub_VbVb(Q6_V_lo_W(v_W_pair), i8), v_act[0]);
    HVX_Vector v_sum1 = Q6_Vw_vrmpy_VbVb(Q6_Vb_vsub_VbVb(Q6_V_hi_W(v_W_pair), i8), v_act[1]);

    #pragma unroll
    for (int i = 1; i < 4; i++) {
        v_W_pair = unpack_and_interleave_4bit_x2(vptr[i], mask_h4);
        v_sum0 = Q6_Vw_vrmpyacc_VwVbVb(v_sum0, Q6_Vb_vsub_VbVb(Q6_V_lo_W(v_W_pair), i8), v_act[i * 2 + 0]);
        v_sum1 = Q6_Vw_vrmpyacc_VwVbVb(v_sum1, Q6_Vb_vsub_VbVb(Q6_V_hi_W(v_W_pair), i8), v_act[i * 2 + 1]);
    }

    return Q6_Vw_vadd_VwVw(v_sum0, v_sum1);
}

static inline HVX_Vector accum_4bit_32x1_lut(
    const HVX_Vector * restrict vptr,
    const HVX_Vector * restrict v_act,
    HVX_Vector mask_h4,
    HVX_Vector lut
) {
    HVX_Vector v_sum0 = Q6_V_vzero();
    HVX_Vector v_sum1 = Q6_V_vzero();

    #pragma unroll
    for (int i = 0; i < 4; i++) {
        HVX_VectorPair v_W_pair = unpack_and_interleave_4bit_x2(vptr[i], mask_h4);
        HVX_Vector v_W0 = Q6_Vb_vlut32_VbVbI(Q6_V_lo_W(v_W_pair), lut, 0);
        HVX_Vector v_W1 = Q6_Vb_vlut32_VbVbI(Q6_V_hi_W(v_W_pair), lut, 0);
        v_sum0 = Q6_Vw_vrmpyacc_VwVbVb(v_sum0, v_W0, v_act[i * 2 + 0]);
        v_sum1 = Q6_Vw_vrmpyacc_VwVbVb(v_sum1, v_W1, v_act[i * 2 + 1]);
    }

    return Q6_Vw_vadd_VwVw(v_sum0, v_sum1);
}

static inline HVX_VectorPair accum_q1_0_32x2(
    HVX_Vector v_plane,
    const HVX_Vector * restrict v_act0,
    const HVX_Vector * restrict v_act1,
    HVX_Vector v_neg_one,
    HVX_Vector v_pos_one
) {
    HVX_Vector v_sum0_lo = Q6_V_vzero();
    HVX_Vector v_sum0_hi = Q6_V_vzero();
    HVX_Vector v_sum1_lo = Q6_V_vzero();
    HVX_Vector v_sum1_hi = Q6_V_vzero();

    #pragma unroll
    for (int g = 0; g < 4; g++) {
        HVX_Vector v_W_lo = unpack_q1_0_group(v_plane, g,     v_neg_one, v_pos_one);
        HVX_Vector v_W_hi = unpack_q1_0_group(v_plane, g + 4, v_neg_one, v_pos_one);
        v_sum0_lo = Q6_Vw_vrmpyacc_VwVbVb(v_sum0_lo, v_W_lo, v_act0[g]);
        v_sum0_hi = Q6_Vw_vrmpyacc_VwVbVb(v_sum0_hi, v_W_hi, v_act0[g + 4]);
        v_sum1_lo = Q6_Vw_vrmpyacc_VwVbVb(v_sum1_lo, v_W_lo, v_act1[g]);
        v_sum1_hi = Q6_Vw_vrmpyacc_VwVbVb(v_sum1_hi, v_W_hi, v_act1[g + 4]);
    }

    return Q6_W_vcombine_VV(
        Q6_Vw_vadd_VwVw(v_sum1_lo, v_sum1_hi),
        Q6_Vw_vadd_VwVw(v_sum0_lo, v_sum0_hi));
}

static inline HVX_VectorPair accum_4bit_32x2(
    const HVX_Vector * restrict vptr,
    const HVX_Vector * restrict v_act0,
    const HVX_Vector * restrict v_act1,
    HVX_Vector i8
) {
    const HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);

    HVX_VectorPair v_W_pair = unpack_and_interleave_4bit_x2(vptr[0], mask_h4);
    HVX_Vector v_W0 = Q6_Vb_vsub_VbVb(Q6_V_lo_W(v_W_pair), i8);
    HVX_Vector v_W1 = Q6_Vb_vsub_VbVb(Q6_V_hi_W(v_W_pair), i8);
    HVX_Vector v_sum0 = Q6_Vw_vrmpy_VbVb(v_W0, v_act0[0]);
    HVX_Vector v_sum1 = Q6_Vw_vrmpy_VbVb(v_W0, v_act1[0]);
    v_sum0 = Q6_Vw_vrmpyacc_VwVbVb(v_sum0, v_W1, v_act0[1]);
    v_sum1 = Q6_Vw_vrmpyacc_VwVbVb(v_sum1, v_W1, v_act1[1]);

    #pragma unroll
    for (int i = 1; i < 4; i++) {
        v_W_pair = unpack_and_interleave_4bit_x2(vptr[i], mask_h4);
        v_W0 = Q6_Vb_vsub_VbVb(Q6_V_lo_W(v_W_pair), i8);
        v_W1 = Q6_Vb_vsub_VbVb(Q6_V_hi_W(v_W_pair), i8);

        v_sum0 = Q6_Vw_vrmpyacc_VwVbVb(v_sum0, v_W0, v_act0[i * 2 + 0]);
        v_sum1 = Q6_Vw_vrmpyacc_VwVbVb(v_sum1, v_W0, v_act1[i * 2 + 0]);
        v_sum0 = Q6_Vw_vrmpyacc_VwVbVb(v_sum0, v_W1, v_act0[i * 2 + 1]);
        v_sum1 = Q6_Vw_vrmpyacc_VwVbVb(v_sum1, v_W1, v_act1[i * 2 + 1]);
    }

    return Q6_W_vcombine_VV(v_sum1, v_sum0);
}

static inline void accum_4bit_32x4(
    const HVX_Vector * restrict vptr,
    const HVX_Vector * restrict v_act0,
    const HVX_Vector * restrict v_act1,
    const HVX_Vector * restrict v_act2,
    const HVX_Vector * restrict v_act3,
    bool sub_i8,
    HVX_Vector i8,
    HVX_Vector * restrict v_sum0_out,
    HVX_Vector * restrict v_sum1_out,
    HVX_Vector * restrict v_sum2_out,
    HVX_Vector * restrict v_sum3_out
) {
    const HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);

    HVX_VectorPair v_W_pair = unpack_and_interleave_4bit_x2(vptr[0], mask_h4);
    HVX_Vector v_W0 = sub_i8 ? Q6_Vb_vsub_VbVb(Q6_V_lo_W(v_W_pair), i8) : Q6_V_lo_W(v_W_pair);
    HVX_Vector v_W1 = sub_i8 ? Q6_Vb_vsub_VbVb(Q6_V_hi_W(v_W_pair), i8) : Q6_V_hi_W(v_W_pair);
    HVX_Vector v_sum0 = Q6_Vw_vrmpy_VbVb(v_W0, v_act0[0]);
    HVX_Vector v_sum1 = Q6_Vw_vrmpy_VbVb(v_W0, v_act1[0]);
    HVX_Vector v_sum2 = Q6_Vw_vrmpy_VbVb(v_W0, v_act2[0]);
    HVX_Vector v_sum3 = Q6_Vw_vrmpy_VbVb(v_W0, v_act3[0]);
    v_sum0 = Q6_Vw_vrmpyacc_VwVbVb(v_sum0, v_W1, v_act0[1]);
    v_sum1 = Q6_Vw_vrmpyacc_VwVbVb(v_sum1, v_W1, v_act1[1]);
    v_sum2 = Q6_Vw_vrmpyacc_VwVbVb(v_sum2, v_W1, v_act2[1]);
    v_sum3 = Q6_Vw_vrmpyacc_VwVbVb(v_sum3, v_W1, v_act3[1]);

    #pragma unroll
    for (int i = 1; i < 4; i++) {
        v_W_pair = unpack_and_interleave_4bit_x2(vptr[i], mask_h4);
        v_W0 = sub_i8 ? Q6_Vb_vsub_VbVb(Q6_V_lo_W(v_W_pair), i8) : Q6_V_lo_W(v_W_pair);
        v_W1 = sub_i8 ? Q6_Vb_vsub_VbVb(Q6_V_hi_W(v_W_pair), i8) : Q6_V_hi_W(v_W_pair);

        v_sum0 = Q6_Vw_vrmpyacc_VwVbVb(v_sum0, v_W0, v_act0[i * 2 + 0]);
        v_sum1 = Q6_Vw_vrmpyacc_VwVbVb(v_sum1, v_W0, v_act1[i * 2 + 0]);
        v_sum2 = Q6_Vw_vrmpyacc_VwVbVb(v_sum2, v_W0, v_act2[i * 2 + 0]);
        v_sum3 = Q6_Vw_vrmpyacc_VwVbVb(v_sum3, v_W0, v_act3[i * 2 + 0]);

        v_sum0 = Q6_Vw_vrmpyacc_VwVbVb(v_sum0, v_W1, v_act0[i * 2 + 1]);
        v_sum1 = Q6_Vw_vrmpyacc_VwVbVb(v_sum1, v_W1, v_act1[i * 2 + 1]);
        v_sum2 = Q6_Vw_vrmpyacc_VwVbVb(v_sum2, v_W1, v_act2[i * 2 + 1]);
        v_sum3 = Q6_Vw_vrmpyacc_VwVbVb(v_sum3, v_W1, v_act3[i * 2 + 1]);
    }

    *v_sum0_out = v_sum0;
    *v_sum1_out = v_sum1;
    *v_sum2_out = v_sum2;
    *v_sum3_out = v_sum3;
}

// Compact scalar-broadcast 4-bit accumulators (vrmpy(Vub, Rb)) over L1D-resident struct htp_q8_compact_b128.
// Shared by Q4_0 (unsigned 0..15 with -8*sum_q subtracted after) and Q4_1/Q4_K (unsigned 0..15 directly).
static inline HVX_Vector accum_4bit_compact_32x1(
    const HVX_Vector * restrict vptr,
    const int64_t * restrict q0,
    HVX_Vector mask_h4
) {
    const uint64_t a0 = (uint64_t) q0[0];
    HVX_VectorPair v_W_pair = unpack_and_interleave_4bit_x2(vptr[0], mask_h4);
    HVX_Vector v_sum = Q6_Vw_vrmpy_VubRb(Q6_V_lo_W(v_W_pair), (int32_t) a0);
    v_sum = Q6_Vw_vrmpyacc_VwVubRb(v_sum, Q6_V_hi_W(v_W_pair), (int32_t) (a0 >> 32));

    #pragma unroll
    for (int i = 1; i < 4; i++) {
        const uint64_t a = (uint64_t) q0[i];
        v_W_pair = unpack_and_interleave_4bit_x2(vptr[i], mask_h4);
        v_sum = Q6_Vw_vrmpyacc_VwVubRb(v_sum, Q6_V_lo_W(v_W_pair), (int32_t) a);
        v_sum = Q6_Vw_vrmpyacc_VwVubRb(v_sum, Q6_V_hi_W(v_W_pair), (int32_t) (a >> 32));
    }
    return v_sum;
}

static inline HVX_VectorPair accum_4bit_compact_32x2(
    const HVX_Vector * restrict vptr,
    const int64_t * restrict q0,
    const int64_t * restrict q1,
    HVX_Vector mask_h4
) {
    const uint64_t a0 = (uint64_t) q0[0], b0 = (uint64_t) q1[0];
    HVX_VectorPair v_W_pair = unpack_and_interleave_4bit_x2(vptr[0], mask_h4);
    HVX_Vector v_W0 = Q6_V_lo_W(v_W_pair), v_W1 = Q6_V_hi_W(v_W_pair);
    HVX_Vector v_sum0 = Q6_Vw_vrmpy_VubRb(v_W0, (int32_t) a0);
    HVX_Vector v_sum1 = Q6_Vw_vrmpy_VubRb(v_W0, (int32_t) b0);
    v_sum0 = Q6_Vw_vrmpyacc_VwVubRb(v_sum0, v_W1, (int32_t) (a0 >> 32));
    v_sum1 = Q6_Vw_vrmpyacc_VwVubRb(v_sum1, v_W1, (int32_t) (b0 >> 32));

    #pragma unroll
    for (int i = 1; i < 4; i++) {
        const uint64_t a = (uint64_t) q0[i], b = (uint64_t) q1[i];
        v_W_pair = unpack_and_interleave_4bit_x2(vptr[i], mask_h4);
        v_W0 = Q6_V_lo_W(v_W_pair);
        v_W1 = Q6_V_hi_W(v_W_pair);
        v_sum0 = Q6_Vw_vrmpyacc_VwVubRb(v_sum0, v_W0, (int32_t) a);
        v_sum1 = Q6_Vw_vrmpyacc_VwVubRb(v_sum1, v_W0, (int32_t) b);
        v_sum0 = Q6_Vw_vrmpyacc_VwVubRb(v_sum0, v_W1, (int32_t) (a >> 32));
        v_sum1 = Q6_Vw_vrmpyacc_VwVubRb(v_sum1, v_W1, (int32_t) (b >> 32));
    }
    return Q6_W_vcombine_VV(v_sum1, v_sum0);
}

static inline void accum_4bit_compact_32x4(
    const HVX_Vector * restrict vptr,
    const int64_t * restrict q0,
    const int64_t * restrict q1,
    const int64_t * restrict q2,
    const int64_t * restrict q3,
    HVX_Vector mask_h4,
    HVX_Vector * restrict v_sum0_out,
    HVX_Vector * restrict v_sum1_out,
    HVX_Vector * restrict v_sum2_out,
    HVX_Vector * restrict v_sum3_out
) {
    const uint64_t a0 = (uint64_t) q0[0], b0 = (uint64_t) q1[0];
    const uint64_t c0 = (uint64_t) q2[0], d0 = (uint64_t) q3[0];
    HVX_VectorPair v_W_pair = unpack_and_interleave_4bit_x2(vptr[0], mask_h4);
    HVX_Vector v_W0 = Q6_V_lo_W(v_W_pair), v_W1 = Q6_V_hi_W(v_W_pair);
    HVX_Vector v_sum0 = Q6_Vw_vrmpy_VubRb(v_W0, (int32_t) a0);
    HVX_Vector v_sum1 = Q6_Vw_vrmpy_VubRb(v_W0, (int32_t) b0);
    HVX_Vector v_sum2 = Q6_Vw_vrmpy_VubRb(v_W0, (int32_t) c0);
    HVX_Vector v_sum3 = Q6_Vw_vrmpy_VubRb(v_W0, (int32_t) d0);
    v_sum0 = Q6_Vw_vrmpyacc_VwVubRb(v_sum0, v_W1, (int32_t) (a0 >> 32));
    v_sum1 = Q6_Vw_vrmpyacc_VwVubRb(v_sum1, v_W1, (int32_t) (b0 >> 32));
    v_sum2 = Q6_Vw_vrmpyacc_VwVubRb(v_sum2, v_W1, (int32_t) (c0 >> 32));
    v_sum3 = Q6_Vw_vrmpyacc_VwVubRb(v_sum3, v_W1, (int32_t) (d0 >> 32));

    #pragma unroll
    for (int i = 1; i < 4; i++) {
        const uint64_t a = (uint64_t) q0[i], b = (uint64_t) q1[i];
        const uint64_t c = (uint64_t) q2[i], d = (uint64_t) q3[i];
        v_W_pair = unpack_and_interleave_4bit_x2(vptr[i], mask_h4);
        v_W0 = Q6_V_lo_W(v_W_pair);
        v_W1 = Q6_V_hi_W(v_W_pair);
        v_sum0 = Q6_Vw_vrmpyacc_VwVubRb(v_sum0, v_W0, (int32_t) a);
        v_sum1 = Q6_Vw_vrmpyacc_VwVubRb(v_sum1, v_W0, (int32_t) b);
        v_sum2 = Q6_Vw_vrmpyacc_VwVubRb(v_sum2, v_W0, (int32_t) c);
        v_sum3 = Q6_Vw_vrmpyacc_VwVubRb(v_sum3, v_W0, (int32_t) d);
        v_sum0 = Q6_Vw_vrmpyacc_VwVubRb(v_sum0, v_W1, (int32_t) (a >> 32));
        v_sum1 = Q6_Vw_vrmpyacc_VwVubRb(v_sum1, v_W1, (int32_t) (b >> 32));
        v_sum2 = Q6_Vw_vrmpyacc_VwVubRb(v_sum2, v_W1, (int32_t) (c >> 32));
        v_sum3 = Q6_Vw_vrmpyacc_VwVubRb(v_sum3, v_W1, (int32_t) (d >> 32));
    }

    *v_sum0_out = v_sum0;
    *v_sum1_out = v_sum1;
    *v_sum2_out = v_sum2;
    *v_sum3_out = v_sum3;
}

// Compact scalar-broadcast IQ4_NL accumulators (vrmpy(Vub, Rb)) over L1D-resident struct htp_q8_compact_b128.
// lut_u8 holds (kvalues_iq4nl[i] + 128) = (kvalues_iq4nl[i] ^ 0x80) in [1, 241] at even bytes 0..30;
// initializing the int32 accumulator to -128 * sum32 = -16 * sum_x8 yields the exact signed dot product
// (|partial| <= 1.51M << 2^31, zero overflow, 0-ULP bit-exact with signed Vb*Vb vrmpy).
static inline HVX_VectorPair unpack_and_interleave_iq4nl_x2(HVX_Vector v_src, HVX_Vector mask_h4, HVX_Vector lut_u8) {
    HVX_Vector v_lo = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(v_src, mask_h4), lut_u8, 0);
    HVX_Vector v_hi = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(v_src, 4), lut_u8, 0);
    HVX_VectorPair v01_pair = Q6_W_vshuff_VVR(v_hi, v_lo, -1);
    HVX_Vector v_W0 = Q6_Vh_vshuff_Vh(Q6_V_lo_W(v01_pair));
    HVX_Vector v_W1 = Q6_Vh_vshuff_Vh(Q6_V_hi_W(v01_pair));
    return Q6_W_vcombine_VV(v_W1, v_W0);
}

static inline HVX_Vector accum_iq4nl_compact_32x1(
    const HVX_Vector * restrict vptr,
    const int64_t * restrict q0,
    HVX_Vector mask_h4,
    HVX_Vector lut_u8
) {
    const uint64_t a0 = (uint64_t) q0[0];
    HVX_VectorPair v_W_pair = unpack_and_interleave_iq4nl_x2(vptr[0], mask_h4, lut_u8);
    HVX_Vector v_sum = Q6_Vw_vrmpy_VubRb(Q6_V_lo_W(v_W_pair), (int32_t) a0);
    v_sum = Q6_Vw_vrmpyacc_VwVubRb(v_sum, Q6_V_hi_W(v_W_pair), (int32_t) (a0 >> 32));

    #pragma unroll
    for (int i = 1; i < 4; i++) {
        const uint64_t a = (uint64_t) q0[i];
        v_W_pair = unpack_and_interleave_iq4nl_x2(vptr[i], mask_h4, lut_u8);
        v_sum = Q6_Vw_vrmpyacc_VwVubRb(v_sum, Q6_V_lo_W(v_W_pair), (int32_t) a);
        v_sum = Q6_Vw_vrmpyacc_VwVubRb(v_sum, Q6_V_hi_W(v_W_pair), (int32_t) (a >> 32));
    }
    return v_sum;
}

static inline HVX_VectorPair accum_iq4nl_compact_32x2(
    const HVX_Vector * restrict vptr,
    const int64_t * restrict q0,
    const int64_t * restrict q1,
    HVX_Vector mask_h4,
    HVX_Vector lut_u8
) {
    const uint64_t a0 = (uint64_t) q0[0], b0 = (uint64_t) q1[0];
    HVX_VectorPair v_W_pair = unpack_and_interleave_iq4nl_x2(vptr[0], mask_h4, lut_u8);
    HVX_Vector v_W0 = Q6_V_lo_W(v_W_pair), v_W1 = Q6_V_hi_W(v_W_pair);
    HVX_Vector v_sum0 = Q6_Vw_vrmpy_VubRb(v_W0, (int32_t) a0);
    HVX_Vector v_sum1 = Q6_Vw_vrmpy_VubRb(v_W0, (int32_t) b0);
    v_sum0 = Q6_Vw_vrmpyacc_VwVubRb(v_sum0, v_W1, (int32_t) (a0 >> 32));
    v_sum1 = Q6_Vw_vrmpyacc_VwVubRb(v_sum1, v_W1, (int32_t) (b0 >> 32));

    #pragma unroll
    for (int i = 1; i < 4; i++) {
        const uint64_t a = (uint64_t) q0[i], b = (uint64_t) q1[i];
        v_W_pair = unpack_and_interleave_iq4nl_x2(vptr[i], mask_h4, lut_u8);
        v_W0 = Q6_V_lo_W(v_W_pair);
        v_W1 = Q6_V_hi_W(v_W_pair);
        v_sum0 = Q6_Vw_vrmpyacc_VwVubRb(v_sum0, v_W0, (int32_t) a);
        v_sum1 = Q6_Vw_vrmpyacc_VwVubRb(v_sum1, v_W0, (int32_t) b);
        v_sum0 = Q6_Vw_vrmpyacc_VwVubRb(v_sum0, v_W1, (int32_t) (a >> 32));
        v_sum1 = Q6_Vw_vrmpyacc_VwVubRb(v_sum1, v_W1, (int32_t) (b >> 32));
    }
    return Q6_W_vcombine_VV(v_sum1, v_sum0);
}

static inline void accum_iq4nl_compact_32x4(
    const HVX_Vector * restrict vptr,
    const int64_t * restrict q0,
    const int64_t * restrict q1,
    const int64_t * restrict q2,
    const int64_t * restrict q3,
    HVX_Vector mask_h4,
    HVX_Vector lut_u8,
    HVX_Vector * restrict v_sum0_out,
    HVX_Vector * restrict v_sum1_out,
    HVX_Vector * restrict v_sum2_out,
    HVX_Vector * restrict v_sum3_out
) {
    const uint64_t a0 = (uint64_t) q0[0], b0 = (uint64_t) q1[0];
    const uint64_t c0 = (uint64_t) q2[0], d0 = (uint64_t) q3[0];
    HVX_VectorPair v_W_pair = unpack_and_interleave_iq4nl_x2(vptr[0], mask_h4, lut_u8);
    HVX_Vector v_W0 = Q6_V_lo_W(v_W_pair), v_W1 = Q6_V_hi_W(v_W_pair);
    HVX_Vector v_sum0 = Q6_Vw_vrmpy_VubRb(v_W0, (int32_t) a0);
    HVX_Vector v_sum1 = Q6_Vw_vrmpy_VubRb(v_W0, (int32_t) b0);
    HVX_Vector v_sum2 = Q6_Vw_vrmpy_VubRb(v_W0, (int32_t) c0);
    HVX_Vector v_sum3 = Q6_Vw_vrmpy_VubRb(v_W0, (int32_t) d0);
    v_sum0 = Q6_Vw_vrmpyacc_VwVubRb(v_sum0, v_W1, (int32_t) (a0 >> 32));
    v_sum1 = Q6_Vw_vrmpyacc_VwVubRb(v_sum1, v_W1, (int32_t) (b0 >> 32));
    v_sum2 = Q6_Vw_vrmpyacc_VwVubRb(v_sum2, v_W1, (int32_t) (c0 >> 32));
    v_sum3 = Q6_Vw_vrmpyacc_VwVubRb(v_sum3, v_W1, (int32_t) (d0 >> 32));

    #pragma unroll
    for (int i = 1; i < 4; i++) {
        const uint64_t a = (uint64_t) q0[i], b = (uint64_t) q1[i];
        const uint64_t c = (uint64_t) q2[i], d = (uint64_t) q3[i];
        v_W_pair = unpack_and_interleave_iq4nl_x2(vptr[i], mask_h4, lut_u8);
        v_W0 = Q6_V_lo_W(v_W_pair);
        v_W1 = Q6_V_hi_W(v_W_pair);
        v_sum0 = Q6_Vw_vrmpyacc_VwVubRb(v_sum0, v_W0, (int32_t) a);
        v_sum1 = Q6_Vw_vrmpyacc_VwVubRb(v_sum1, v_W0, (int32_t) b);
        v_sum2 = Q6_Vw_vrmpyacc_VwVubRb(v_sum2, v_W0, (int32_t) c);
        v_sum3 = Q6_Vw_vrmpyacc_VwVubRb(v_sum3, v_W0, (int32_t) d);
        v_sum0 = Q6_Vw_vrmpyacc_VwVubRb(v_sum0, v_W1, (int32_t) (a >> 32));
        v_sum1 = Q6_Vw_vrmpyacc_VwVubRb(v_sum1, v_W1, (int32_t) (b >> 32));
        v_sum2 = Q6_Vw_vrmpyacc_VwVubRb(v_sum2, v_W1, (int32_t) (c >> 32));
        v_sum3 = Q6_Vw_vrmpyacc_VwVubRb(v_sum3, v_W1, (int32_t) (d >> 32));
    }

    *v_sum0_out = v_sum0;
    *v_sum1_out = v_sum1;
    *v_sum2_out = v_sum2;
    *v_sum3_out = v_sum3;
}

static inline HVX_VectorPair accum_4bit_32x2_lut(
    const HVX_Vector * restrict vptr,
    const HVX_Vector * restrict v_act0,
    const HVX_Vector * restrict v_act1,
    HVX_Vector mask_h4,
    HVX_Vector lut
) {
    HVX_Vector v_sum0 = Q6_V_vzero();
    HVX_Vector v_sum1 = Q6_V_vzero();

    #pragma unroll
    for (int i = 0; i < 4; i++) {
        HVX_VectorPair v_W_pair = unpack_and_interleave_4bit_x2(vptr[i], mask_h4);
        HVX_Vector v_W0 = Q6_Vb_vlut32_VbVbI(Q6_V_lo_W(v_W_pair), lut, 0);
        HVX_Vector v_W1 = Q6_Vb_vlut32_VbVbI(Q6_V_hi_W(v_W_pair), lut, 0);

        v_sum0 = Q6_Vw_vrmpyacc_VwVbVb(v_sum0, v_W0, v_act0[i * 2 + 0]);
        v_sum0 = Q6_Vw_vrmpyacc_VwVbVb(v_sum0, v_W1, v_act0[i * 2 + 1]);

        v_sum1 = Q6_Vw_vrmpyacc_VwVbVb(v_sum1, v_W0, v_act1[i * 2 + 0]);
        v_sum1 = Q6_Vw_vrmpyacc_VwVbVb(v_sum1, v_W1, v_act1[i * 2 + 1]);
    }

    return Q6_W_vcombine_VV(v_sum1, v_sum0);
}

// Q8_0 compact scalar-broadcast vrmpy(Vub, Rb) accumulators over L1D-resident htp_q8_compact_b128:
// Shifts signed int8 weights w_s8 in [-128,127] to unsigned w_u8 = w_s8 ^ 0x80 = w_s8 + 128 in [0,255]
// and initializes the int32 accumulator to -128 * sum32 = -16 * sum_x8 (exact integer identity,
// |partial| <= 1.56M << 2^31, zero overflow, 0-ULP bit-exact with signed Vb*Vb vrmpy).
static inline HVX_Vector accum_q8_0_compact_32x1(
    const HVX_Vector * restrict vptr,
    const int64_t * restrict q0,
    int32_t sum_x8_0,
    HVX_Vector v_80
) {
    HVX_Vector v_sum = Q6_V_vsplat_R(-16 * sum_x8_0);
    #pragma unroll
    for (int p = 0; p < 4; p++) {
        const uint64_t a = (uint64_t) q0[p];
        const HVX_Vector w0 = Q6_V_vxor_VV(Q6_Vh_vshuff_Vh(vptr[2 * p + 0]), v_80);
        const HVX_Vector w1 = Q6_V_vxor_VV(Q6_Vh_vshuff_Vh(vptr[2 * p + 1]), v_80);
        v_sum = Q6_Vw_vrmpyacc_VwVubRb(v_sum, w0, (int32_t) a);
        v_sum = Q6_Vw_vrmpyacc_VwVubRb(v_sum, w1, (int32_t) (a >> 32));
    }
    return v_sum;
}

static inline HVX_VectorPair accum_q8_0_compact_32x2(
    const HVX_Vector * restrict vptr,
    const int64_t * restrict q0,
    const int64_t * restrict q1,
    int32_t sum_x8_0,
    int32_t sum_x8_1,
    HVX_Vector v_80
) {
    HVX_Vector v_sum0 = Q6_V_vsplat_R(-16 * sum_x8_0);
    HVX_Vector v_sum1 = Q6_V_vsplat_R(-16 * sum_x8_1);
    #pragma unroll
    for (int p = 0; p < 4; p++) {
        const uint64_t a = (uint64_t) q0[p];
        const uint64_t b = (uint64_t) q1[p];
        const HVX_Vector w0 = Q6_V_vxor_VV(Q6_Vh_vshuff_Vh(vptr[2 * p + 0]), v_80);
        v_sum0 = Q6_Vw_vrmpyacc_VwVubRb(v_sum0, w0, (int32_t) a);
        v_sum1 = Q6_Vw_vrmpyacc_VwVubRb(v_sum1, w0, (int32_t) b);
        const HVX_Vector w1 = Q6_V_vxor_VV(Q6_Vh_vshuff_Vh(vptr[2 * p + 1]), v_80);
        v_sum0 = Q6_Vw_vrmpyacc_VwVubRb(v_sum0, w1, (int32_t) (a >> 32));
        v_sum1 = Q6_Vw_vrmpyacc_VwVubRb(v_sum1, w1, (int32_t) (b >> 32));
    }
    return Q6_W_vcombine_VV(v_sum1, v_sum0);
}

static inline void accum_q8_0_compact_32x4(
    const HVX_Vector * restrict vptr,
    const int64_t * restrict q0,
    const int64_t * restrict q1,
    const int64_t * restrict q2,
    const int64_t * restrict q3,
    int32_t sum_x8_0,
    int32_t sum_x8_1,
    int32_t sum_x8_2,
    int32_t sum_x8_3,
    HVX_Vector v_80,
    HVX_Vector * restrict out0,
    HVX_Vector * restrict out1,
    HVX_Vector * restrict out2,
    HVX_Vector * restrict out3
) {
    HVX_Vector v_sum0 = Q6_V_vsplat_R(-16 * sum_x8_0);
    HVX_Vector v_sum1 = Q6_V_vsplat_R(-16 * sum_x8_1);
    HVX_Vector v_sum2 = Q6_V_vsplat_R(-16 * sum_x8_2);
    HVX_Vector v_sum3 = Q6_V_vsplat_R(-16 * sum_x8_3);
    #pragma unroll
    for (int p = 0; p < 4; p++) {
        const uint64_t a = (uint64_t) q0[p];
        const uint64_t b = (uint64_t) q1[p];
        const uint64_t c = (uint64_t) q2[p];
        const uint64_t d = (uint64_t) q3[p];
        const HVX_Vector w0 = Q6_V_vxor_VV(Q6_Vh_vshuff_Vh(vptr[2 * p + 0]), v_80);
        v_sum0 = Q6_Vw_vrmpyacc_VwVubRb(v_sum0, w0, (int32_t) a);
        v_sum1 = Q6_Vw_vrmpyacc_VwVubRb(v_sum1, w0, (int32_t) b);
        v_sum2 = Q6_Vw_vrmpyacc_VwVubRb(v_sum2, w0, (int32_t) c);
        v_sum3 = Q6_Vw_vrmpyacc_VwVubRb(v_sum3, w0, (int32_t) d);
        const HVX_Vector w1 = Q6_V_vxor_VV(Q6_Vh_vshuff_Vh(vptr[2 * p + 1]), v_80);
        v_sum0 = Q6_Vw_vrmpyacc_VwVubRb(v_sum0, w1, (int32_t) (a >> 32));
        v_sum1 = Q6_Vw_vrmpyacc_VwVubRb(v_sum1, w1, (int32_t) (b >> 32));
        v_sum2 = Q6_Vw_vrmpyacc_VwVubRb(v_sum2, w1, (int32_t) (c >> 32));
        v_sum3 = Q6_Vw_vrmpyacc_VwVubRb(v_sum3, w1, (int32_t) (d >> 32));
    }
    *out0 = v_sum0;
    *out1 = v_sum1;
    *out2 = v_sum2;
    *out3 = v_sum3;
}

// Q5_K: OR 0x10 into every lane of v whose flag j is set in the plane (see HTP_TENSOR_TILE_SIZE_Q5_K)
static inline HVX_Vector hvx_q5k_or_hibit(HVX_Vector v, HVX_Vector v_plane, int j) {
    HVX_VectorPred q = Q6_Q_vand_VR(v_plane, 0x01010101u << j);
    return Q6_V_vandor_VQR(v, q, 0x10101010);
}

// 5-bit variant: the high bit comes from the plane, see hvx_q5k_or_hibit
static inline HVX_VectorPair unpack_and_interleave_5bit_x2(HVX_Vector v_src, HVX_Vector v_plane, int i, HVX_Vector mask_h4) {
    HVX_Vector v_lo = hvx_q5k_or_hibit(Q6_V_vand_VV(v_src, mask_h4), v_plane, 2 * i);
    HVX_Vector v_hi = hvx_q5k_or_hibit(Q6_Vub_vlsr_VubR(v_src, 4), v_plane, 2 * i + 1);
    HVX_VectorPair v01_pair = Q6_W_vshuff_VVR(v_hi, v_lo, -1);
    HVX_Vector v_W0 = Q6_Vh_vshuff_Vh(Q6_V_lo_W(v01_pair));
    HVX_Vector v_W1 = Q6_Vh_vshuff_Vh(Q6_V_hi_W(v01_pair));
    return Q6_W_vcombine_VV(v_W1, v_W0);
}

static inline HVX_Vector accum_5bit_32x1(
    const HVX_Vector * restrict vptr,
    const HVX_Vector * restrict v_act,
    HVX_Vector i8
) {
    HVX_Vector v_sum0 = Q6_V_vzero();
    HVX_Vector v_sum1 = Q6_V_vzero();
    HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);
    HVX_Vector v_plane = vptr[5];

    #pragma unroll
    for (int i = 0; i < 4; i++) {
        HVX_VectorPair v_W_pair = unpack_and_interleave_5bit_x2(vptr[i], v_plane, i, mask_h4);
        HVX_Vector v_W0 = Q6_Vb_vsub_VbVb(Q6_V_lo_W(v_W_pair), i8);
        HVX_Vector v_W1 = Q6_Vb_vsub_VbVb(Q6_V_hi_W(v_W_pair), i8);
        v_sum0 = Q6_Vw_vrmpyacc_VwVbVb(v_sum0, v_W0, v_act[i * 2 + 0]);
        v_sum1 = Q6_Vw_vrmpyacc_VwVbVb(v_sum1, v_W1, v_act[i * 2 + 1]);
    }

    return Q6_Vw_vadd_VwVw(v_sum0, v_sum1);
}

static inline HVX_VectorPair accum_5bit_32x2(
    const HVX_Vector * restrict vptr,
    const HVX_Vector * restrict v_act0,
    const HVX_Vector * restrict v_act1,
    HVX_Vector i8
) {
    HVX_Vector v_sum0 = Q6_V_vzero();
    HVX_Vector v_sum1 = Q6_V_vzero();
    HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);
    HVX_Vector v_plane = vptr[5];

    #pragma unroll
    for (int i = 0; i < 4; i++) {
        HVX_VectorPair v_W_pair = unpack_and_interleave_5bit_x2(vptr[i], v_plane, i, mask_h4);
        HVX_Vector v_W0 = Q6_Vb_vsub_VbVb(Q6_V_lo_W(v_W_pair), i8);
        HVX_Vector v_W1 = Q6_Vb_vsub_VbVb(Q6_V_hi_W(v_W_pair), i8);

        v_sum0 = Q6_Vw_vrmpyacc_VwVbVb(v_sum0, v_W0, v_act0[i * 2 + 0]);
        v_sum0 = Q6_Vw_vrmpyacc_VwVbVb(v_sum0, v_W1, v_act0[i * 2 + 1]);

        v_sum1 = Q6_Vw_vrmpyacc_VwVbVb(v_sum1, v_W0, v_act1[i * 2 + 0]);
        v_sum1 = Q6_Vw_vrmpyacc_VwVbVb(v_sum1, v_W1, v_act1[i * 2 + 1]);
    }

    return Q6_W_vcombine_VV(v_sum1, v_sum0);
}

static inline void accum_5bit_32x4(
    const HVX_Vector * restrict vptr,
    const HVX_Vector * restrict v_act0,
    const HVX_Vector * restrict v_act1,
    const HVX_Vector * restrict v_act2,
    const HVX_Vector * restrict v_act3,
    HVX_Vector * restrict v_sum0_out,
    HVX_Vector * restrict v_sum1_out,
    HVX_Vector * restrict v_sum2_out,
    HVX_Vector * restrict v_sum3_out
) {
    HVX_Vector v_sum0 = Q6_V_vzero();
    HVX_Vector v_sum1 = Q6_V_vzero();
    HVX_Vector v_sum2 = Q6_V_vzero();
    HVX_Vector v_sum3 = Q6_V_vzero();
    HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);
    HVX_Vector v_plane = vptr[5];

    #pragma unroll
    for (int i = 0; i < 4; i++) {
        HVX_VectorPair v_W_pair = unpack_and_interleave_5bit_x2(vptr[i], v_plane, i, mask_h4);
        HVX_Vector v_W0 = Q6_V_lo_W(v_W_pair);
        HVX_Vector v_W1 = Q6_V_hi_W(v_W_pair);

        v_sum0 = Q6_Vw_vrmpyacc_VwVbVb(v_sum0, v_W0, v_act0[i * 2 + 0]);
        v_sum1 = Q6_Vw_vrmpyacc_VwVbVb(v_sum1, v_W0, v_act1[i * 2 + 0]);
        v_sum2 = Q6_Vw_vrmpyacc_VwVbVb(v_sum2, v_W0, v_act2[i * 2 + 0]);
        v_sum3 = Q6_Vw_vrmpyacc_VwVbVb(v_sum3, v_W0, v_act3[i * 2 + 0]);

        v_sum0 = Q6_Vw_vrmpyacc_VwVbVb(v_sum0, v_W1, v_act0[i * 2 + 1]);
        v_sum1 = Q6_Vw_vrmpyacc_VwVbVb(v_sum1, v_W1, v_act1[i * 2 + 1]);
        v_sum2 = Q6_Vw_vrmpyacc_VwVbVb(v_sum2, v_W1, v_act2[i * 2 + 1]);
        v_sum3 = Q6_Vw_vrmpyacc_VwVbVb(v_sum3, v_W1, v_act3[i * 2 + 1]);
        if (i == 0 || i == 2) {
            __asm__ volatile("" : "+v"(v_sum0), "+v"(v_sum1), "+v"(v_sum2), "+v"(v_sum3), "+r"(vptr));
        }
    }

    *v_sum0_out = v_sum0;
    *v_sum1_out = v_sum1;
    *v_sum2_out = v_sum2;
    *v_sum3_out = v_sum3;
}

// Compact scalar-broadcast 5-bit accumulators (unsigned 0..31; shared by Q5_0, Q5_1, Q5_K) over L1D-resident struct htp_q8_compact_b128.
static inline HVX_Vector accum_5bit_compact_32x1(
    const HVX_Vector * restrict vptr,
    HVX_Vector v_plane,
    const int64_t * restrict q0,
    HVX_Vector mask_h4
) {
    const uint64_t a0 = (uint64_t) q0[0];
    HVX_VectorPair v_W_pair = unpack_and_interleave_5bit_x2(vptr[0], v_plane, 0, mask_h4);
    HVX_Vector v_sum = Q6_Vw_vrmpy_VubRb(Q6_V_lo_W(v_W_pair), (int32_t) a0);
    v_sum = Q6_Vw_vrmpyacc_VwVubRb(v_sum, Q6_V_hi_W(v_W_pair), (int32_t) (a0 >> 32));

    #pragma unroll
    for (int i = 1; i < 4; i++) {
        const uint64_t a = (uint64_t) q0[i];
        v_W_pair = unpack_and_interleave_5bit_x2(vptr[i], v_plane, i, mask_h4);
        v_sum = Q6_Vw_vrmpyacc_VwVubRb(v_sum, Q6_V_lo_W(v_W_pair), (int32_t) a);
        v_sum = Q6_Vw_vrmpyacc_VwVubRb(v_sum, Q6_V_hi_W(v_W_pair), (int32_t) (a >> 32));
    }
    return v_sum;
}

static inline HVX_VectorPair accum_5bit_compact_32x2(
    const HVX_Vector * restrict vptr,
    HVX_Vector v_plane,
    const int64_t * restrict q0,
    const int64_t * restrict q1,
    HVX_Vector mask_h4
) {
    const uint64_t a0 = (uint64_t) q0[0], b0 = (uint64_t) q1[0];
    HVX_VectorPair v_W_pair = unpack_and_interleave_5bit_x2(vptr[0], v_plane, 0, mask_h4);
    HVX_Vector v_W0 = Q6_V_lo_W(v_W_pair), v_W1 = Q6_V_hi_W(v_W_pair);
    HVX_Vector v_sum0 = Q6_Vw_vrmpy_VubRb(v_W0, (int32_t) a0);
    HVX_Vector v_sum1 = Q6_Vw_vrmpy_VubRb(v_W0, (int32_t) b0);
    v_sum0 = Q6_Vw_vrmpyacc_VwVubRb(v_sum0, v_W1, (int32_t) (a0 >> 32));
    v_sum1 = Q6_Vw_vrmpyacc_VwVubRb(v_sum1, v_W1, (int32_t) (b0 >> 32));

    #pragma unroll
    for (int i = 1; i < 4; i++) {
        const uint64_t a = (uint64_t) q0[i], b = (uint64_t) q1[i];
        v_W_pair = unpack_and_interleave_5bit_x2(vptr[i], v_plane, i, mask_h4);
        v_W0 = Q6_V_lo_W(v_W_pair);
        v_W1 = Q6_V_hi_W(v_W_pair);
        v_sum0 = Q6_Vw_vrmpyacc_VwVubRb(v_sum0, v_W0, (int32_t) a);
        v_sum1 = Q6_Vw_vrmpyacc_VwVubRb(v_sum1, v_W0, (int32_t) b);
        v_sum0 = Q6_Vw_vrmpyacc_VwVubRb(v_sum0, v_W1, (int32_t) (a >> 32));
        v_sum1 = Q6_Vw_vrmpyacc_VwVubRb(v_sum1, v_W1, (int32_t) (b >> 32));
    }
    return Q6_W_vcombine_VV(v_sum1, v_sum0);
}

static inline void accum_5bit_compact_32x4(
    const HVX_Vector * restrict vptr,
    HVX_Vector v_plane,
    const int64_t * restrict q0,
    const int64_t * restrict q1,
    const int64_t * restrict q2,
    const int64_t * restrict q3,
    HVX_Vector mask_h4,
    HVX_Vector * restrict v_sum0_out,
    HVX_Vector * restrict v_sum1_out,
    HVX_Vector * restrict v_sum2_out,
    HVX_Vector * restrict v_sum3_out
) {
    const uint64_t a0 = (uint64_t) q0[0], b0 = (uint64_t) q1[0];
    const uint64_t c0 = (uint64_t) q2[0], d0 = (uint64_t) q3[0];
    HVX_VectorPair v_W_pair = unpack_and_interleave_5bit_x2(vptr[0], v_plane, 0, mask_h4);
    HVX_Vector v_W0 = Q6_V_lo_W(v_W_pair), v_W1 = Q6_V_hi_W(v_W_pair);
    HVX_Vector v_sum0 = Q6_Vw_vrmpy_VubRb(v_W0, (int32_t) a0);
    HVX_Vector v_sum1 = Q6_Vw_vrmpy_VubRb(v_W0, (int32_t) b0);
    HVX_Vector v_sum2 = Q6_Vw_vrmpy_VubRb(v_W0, (int32_t) c0);
    HVX_Vector v_sum3 = Q6_Vw_vrmpy_VubRb(v_W0, (int32_t) d0);
    v_sum0 = Q6_Vw_vrmpyacc_VwVubRb(v_sum0, v_W1, (int32_t) (a0 >> 32));
    v_sum1 = Q6_Vw_vrmpyacc_VwVubRb(v_sum1, v_W1, (int32_t) (b0 >> 32));
    v_sum2 = Q6_Vw_vrmpyacc_VwVubRb(v_sum2, v_W1, (int32_t) (c0 >> 32));
    v_sum3 = Q6_Vw_vrmpyacc_VwVubRb(v_sum3, v_W1, (int32_t) (d0 >> 32));

    #pragma unroll
    for (int i = 1; i < 4; i++) {
        const uint64_t a = (uint64_t) q0[i], b = (uint64_t) q1[i];
        const uint64_t c = (uint64_t) q2[i], d = (uint64_t) q3[i];
        v_W_pair = unpack_and_interleave_5bit_x2(vptr[i], v_plane, i, mask_h4);
        v_W0 = Q6_V_lo_W(v_W_pair);
        v_W1 = Q6_V_hi_W(v_W_pair);
        v_sum0 = Q6_Vw_vrmpyacc_VwVubRb(v_sum0, v_W0, (int32_t) a);
        v_sum1 = Q6_Vw_vrmpyacc_VwVubRb(v_sum1, v_W0, (int32_t) b);
        v_sum2 = Q6_Vw_vrmpyacc_VwVubRb(v_sum2, v_W0, (int32_t) c);
        v_sum3 = Q6_Vw_vrmpyacc_VwVubRb(v_sum3, v_W0, (int32_t) d);
        v_sum0 = Q6_Vw_vrmpyacc_VwVubRb(v_sum0, v_W1, (int32_t) (a >> 32));
        v_sum1 = Q6_Vw_vrmpyacc_VwVubRb(v_sum1, v_W1, (int32_t) (b >> 32));
        v_sum2 = Q6_Vw_vrmpyacc_VwVubRb(v_sum2, v_W1, (int32_t) (c >> 32));
        v_sum3 = Q6_Vw_vrmpyacc_VwVubRb(v_sum3, v_W1, (int32_t) (d >> 32));
    }

    *v_sum0_out = v_sum0;
    *v_sum1_out = v_sum1;
    *v_sum2_out = v_sum2;
    *v_sum3_out = v_sum3;
}

// Q6_K weights are stored unsigned (0..63), see HTP_TENSOR_TILE_SIZE_Q6_K. Unpack k-group g as unsigned bytes (0..63);
// the -32 offset is folded via -32 * sum_lo16 / -32 * sum_hi16 (saves 8 vsub + 32 HVX act loads per tile).
static inline HVX_Vector unpack_q6_k_planes_u8(
        HVX_Vector v_ql, HVX_Vector v_qh, int g, HVX_Vector mask_0f, HVX_Vector mask_30) {
    HVX_Vector v_lo = (g & 1) ? Q6_Vub_vlsr_VubR(v_ql, 4) : Q6_V_vand_VV(v_ql, mask_0f);
    HVX_Vector v_hi;
    switch (g & 3) {
        case 0:  v_hi = Q6_V_vand_VV(Q6_Vh_vasl_VhR(v_qh, 4), mask_30); break;
        case 1:  v_hi = Q6_V_vand_VV(Q6_Vh_vasl_VhR(v_qh, 2), mask_30); break;
        case 2:  v_hi = Q6_V_vand_VV(v_qh, mask_30);                    break;
        default: v_hi = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_qh, 2), mask_30); break;
    }
    return Q6_V_vor_VV(v_lo, v_hi);
}

static inline HVX_VectorPair accum_q6_k_compact_32x1(
    const HVX_Vector * restrict vptr,
    const int64_t * restrict q0,
    int32_t sum_lo16,
    int32_t sum_hi16,
    HVX_Vector mask_0f,
    HVX_Vector mask_30
) {
    const HVX_Vector ql0 = vptr[0], ql1 = vptr[1], ql2 = vptr[2], ql3 = vptr[3];
    const HVX_Vector h0  = vptr[4], h1  = vptr[5];
    const uint64_t a0 = (uint64_t) q0[0], a1 = (uint64_t) q0[1];
    const uint64_t a2 = (uint64_t) q0[2], a3 = (uint64_t) q0[3];

    HVX_Vector v_sum_lo = Q6_Vw_vrmpy_VubRb(unpack_q6_k_planes_u8(ql0, h0, 0, mask_0f, mask_30), (int32_t) a0);
    HVX_Vector v_sum_hi = Q6_Vw_vrmpy_VubRb(unpack_q6_k_planes_u8(ql2, h1, 0, mask_0f, mask_30), (int32_t) a2);

    v_sum_lo = Q6_Vw_vrmpyacc_VwVubRb(v_sum_lo, unpack_q6_k_planes_u8(ql0, h0, 1, mask_0f, mask_30), (int32_t) (a0 >> 32));
    v_sum_hi = Q6_Vw_vrmpyacc_VwVubRb(v_sum_hi, unpack_q6_k_planes_u8(ql2, h1, 1, mask_0f, mask_30), (int32_t) (a2 >> 32));

    v_sum_lo = Q6_Vw_vrmpyacc_VwVubRb(v_sum_lo, unpack_q6_k_planes_u8(ql1, h0, 2, mask_0f, mask_30), (int32_t) a1);
    v_sum_hi = Q6_Vw_vrmpyacc_VwVubRb(v_sum_hi, unpack_q6_k_planes_u8(ql3, h1, 2, mask_0f, mask_30), (int32_t) a3);

    v_sum_lo = Q6_Vw_vrmpyacc_VwVubRb(v_sum_lo, unpack_q6_k_planes_u8(ql1, h0, 3, mask_0f, mask_30), (int32_t) (a1 >> 32));
    v_sum_hi = Q6_Vw_vrmpyacc_VwVubRb(v_sum_hi, unpack_q6_k_planes_u8(ql3, h1, 3, mask_0f, mask_30), (int32_t) (a3 >> 32));

    v_sum_lo = Q6_Vw_vsub_VwVw(v_sum_lo, Q6_V_vsplat_R(sum_lo16 << 5));
    v_sum_hi = Q6_Vw_vsub_VwVw(v_sum_hi, Q6_V_vsplat_R(sum_hi16 << 5));
    return Q6_W_vcombine_VV(v_sum_hi, v_sum_lo);
}

static inline void accum_q6_k_compact_32x2(
    const HVX_Vector * restrict vptr,
    const int64_t * restrict q0,
    const int64_t * restrict q1,
    int32_t sum0_lo, int32_t sum0_hi,
    int32_t sum1_lo, int32_t sum1_hi,
    HVX_Vector mask_0f,
    HVX_Vector mask_30,
    HVX_VectorPair * v_sums0,
    HVX_VectorPair * v_sums1
) {
    const HVX_Vector ql0 = vptr[0], ql1 = vptr[1], ql2 = vptr[2], ql3 = vptr[3];
    const HVX_Vector h0  = vptr[4], h1  = vptr[5];
    const uint64_t a0 = (uint64_t) q0[0], b0 = (uint64_t) q1[0];
    const uint64_t a2 = (uint64_t) q0[2], b2 = (uint64_t) q1[2];

    HVX_Vector w_lo = unpack_q6_k_planes_u8(ql0, h0, 0, mask_0f, mask_30);
    HVX_Vector w_hi = unpack_q6_k_planes_u8(ql2, h1, 0, mask_0f, mask_30);
    HVX_Vector v_sum0_lo = Q6_Vw_vrmpy_VubRb(w_lo, (int32_t) a0);
    HVX_Vector v_sum0_hi = Q6_Vw_vrmpy_VubRb(w_hi, (int32_t) a2);
    HVX_Vector v_sum1_lo = Q6_Vw_vrmpy_VubRb(w_lo, (int32_t) b0);
    HVX_Vector v_sum1_hi = Q6_Vw_vrmpy_VubRb(w_hi, (int32_t) b2);

    w_lo = unpack_q6_k_planes_u8(ql0, h0, 1, mask_0f, mask_30);
    w_hi = unpack_q6_k_planes_u8(ql2, h1, 1, mask_0f, mask_30);
    v_sum0_lo = Q6_Vw_vrmpyacc_VwVubRb(v_sum0_lo, w_lo, (int32_t) (a0 >> 32));
    v_sum0_hi = Q6_Vw_vrmpyacc_VwVubRb(v_sum0_hi, w_hi, (int32_t) (a2 >> 32));
    v_sum1_lo = Q6_Vw_vrmpyacc_VwVubRb(v_sum1_lo, w_lo, (int32_t) (b0 >> 32));
    v_sum1_hi = Q6_Vw_vrmpyacc_VwVubRb(v_sum1_hi, w_hi, (int32_t) (b2 >> 32));

    const uint64_t a1 = (uint64_t) q0[1], b1 = (uint64_t) q1[1];
    const uint64_t a3 = (uint64_t) q0[3], b3 = (uint64_t) q1[3];
    w_lo = unpack_q6_k_planes_u8(ql1, h0, 2, mask_0f, mask_30);
    w_hi = unpack_q6_k_planes_u8(ql3, h1, 2, mask_0f, mask_30);
    v_sum0_lo = Q6_Vw_vrmpyacc_VwVubRb(v_sum0_lo, w_lo, (int32_t) a1);
    v_sum0_hi = Q6_Vw_vrmpyacc_VwVubRb(v_sum0_hi, w_hi, (int32_t) a3);
    v_sum1_lo = Q6_Vw_vrmpyacc_VwVubRb(v_sum1_lo, w_lo, (int32_t) b1);
    v_sum1_hi = Q6_Vw_vrmpyacc_VwVubRb(v_sum1_hi, w_hi, (int32_t) b3);

    w_lo = unpack_q6_k_planes_u8(ql1, h0, 3, mask_0f, mask_30);
    w_hi = unpack_q6_k_planes_u8(ql3, h1, 3, mask_0f, mask_30);
    v_sum0_lo = Q6_Vw_vrmpyacc_VwVubRb(v_sum0_lo, w_lo, (int32_t) (a1 >> 32));
    v_sum0_hi = Q6_Vw_vrmpyacc_VwVubRb(v_sum0_hi, w_hi, (int32_t) (a3 >> 32));
    v_sum1_lo = Q6_Vw_vrmpyacc_VwVubRb(v_sum1_lo, w_lo, (int32_t) (b1 >> 32));
    v_sum1_hi = Q6_Vw_vrmpyacc_VwVubRb(v_sum1_hi, w_hi, (int32_t) (b3 >> 32));

    v_sum0_lo = Q6_Vw_vsub_VwVw(v_sum0_lo, Q6_V_vsplat_R(sum0_lo << 5));
    v_sum0_hi = Q6_Vw_vsub_VwVw(v_sum0_hi, Q6_V_vsplat_R(sum0_hi << 5));
    v_sum1_lo = Q6_Vw_vsub_VwVw(v_sum1_lo, Q6_V_vsplat_R(sum1_lo << 5));
    v_sum1_hi = Q6_Vw_vsub_VwVw(v_sum1_hi, Q6_V_vsplat_R(sum1_hi << 5));
    *v_sums0 = Q6_W_vcombine_VV(v_sum0_hi, v_sum0_lo);
    *v_sums1 = Q6_W_vcombine_VV(v_sum1_hi, v_sum1_lo);
}

static inline void accum_q6_k_half_compact_32x4(
    HVX_Vector ql0, HVX_Vector ql1, HVX_Vector qh,
    HVX_Vector mask_0f, HVX_Vector mask_30,
    const int64_t * restrict q0, const int64_t * restrict q1,
    const int64_t * restrict q2, const int64_t * restrict q3,
    int32_t sum0, int32_t sum1, int32_t sum2, int32_t sum3,
    HVX_Vector * restrict out0, HVX_Vector * restrict out1,
    HVX_Vector * restrict out2, HVX_Vector * restrict out3
) {
    const uint64_t a0 = (uint64_t) q0[0], b0 = (uint64_t) q1[0];
    const uint64_t c0 = (uint64_t) q2[0], d0 = (uint64_t) q3[0];
    HVX_Vector w = unpack_q6_k_planes_u8(ql0, qh, 0, mask_0f, mask_30);
    HVX_Vector s0 = Q6_Vw_vrmpy_VubRb(w, (int32_t) a0);
    HVX_Vector s1 = Q6_Vw_vrmpy_VubRb(w, (int32_t) b0);
    HVX_Vector s2 = Q6_Vw_vrmpy_VubRb(w, (int32_t) c0);
    HVX_Vector s3 = Q6_Vw_vrmpy_VubRb(w, (int32_t) d0);

    w = unpack_q6_k_planes_u8(ql0, qh, 1, mask_0f, mask_30);
    s0 = Q6_Vw_vrmpyacc_VwVubRb(s0, w, (int32_t) (a0 >> 32));
    s1 = Q6_Vw_vrmpyacc_VwVubRb(s1, w, (int32_t) (b0 >> 32));
    s2 = Q6_Vw_vrmpyacc_VwVubRb(s2, w, (int32_t) (c0 >> 32));
    s3 = Q6_Vw_vrmpyacc_VwVubRb(s3, w, (int32_t) (d0 >> 32));

    const uint64_t a1 = (uint64_t) q0[1], b1 = (uint64_t) q1[1];
    const uint64_t c1 = (uint64_t) q2[1], d1 = (uint64_t) q3[1];
    w = unpack_q6_k_planes_u8(ql1, qh, 2, mask_0f, mask_30);
    s0 = Q6_Vw_vrmpyacc_VwVubRb(s0, w, (int32_t) a1);
    s1 = Q6_Vw_vrmpyacc_VwVubRb(s1, w, (int32_t) b1);
    s2 = Q6_Vw_vrmpyacc_VwVubRb(s2, w, (int32_t) c1);
    s3 = Q6_Vw_vrmpyacc_VwVubRb(s3, w, (int32_t) d1);

    w = unpack_q6_k_planes_u8(ql1, qh, 3, mask_0f, mask_30);
    s0 = Q6_Vw_vrmpyacc_VwVubRb(s0, w, (int32_t) (a1 >> 32));
    s1 = Q6_Vw_vrmpyacc_VwVubRb(s1, w, (int32_t) (b1 >> 32));
    s2 = Q6_Vw_vrmpyacc_VwVubRb(s2, w, (int32_t) (c1 >> 32));
    s3 = Q6_Vw_vrmpyacc_VwVubRb(s3, w, (int32_t) (d1 >> 32));

    *out0 = Q6_Vw_vsub_VwVw(s0, Q6_V_vsplat_R(sum0 << 5));
    *out1 = Q6_Vw_vsub_VwVw(s1, Q6_V_vsplat_R(sum1 << 5));
    *out2 = Q6_Vw_vsub_VwVw(s2, Q6_V_vsplat_R(sum2 << 5));
    *out3 = Q6_Vw_vsub_VwVw(s3, Q6_V_vsplat_R(sum3 << 5));
}

// Q6_K weights are stored unsigned (0..63), see HTP_TENSOR_TILE_SIZE_Q6_K. Unpack k-group g of a tile to signed bytes (q - 32).
// Directly shifts the 2-bit high plane into bits [5:4] and masks with 0x30 (eliminates 9 HVX shifts/K-tile vs (vlsr & 0x03) << 4).
static inline HVX_Vector unpack_q6_k_planes(
        HVX_Vector v_ql, HVX_Vector v_qh, int g, HVX_Vector mask_0f, HVX_Vector mask_30, HVX_Vector i32) {
    HVX_Vector v_lo = (g & 1) ? Q6_Vub_vlsr_VubR(v_ql, 4) : Q6_V_vand_VV(v_ql, mask_0f);
    HVX_Vector v_hi;
    switch (g & 3) {
        case 0:  v_hi = Q6_V_vand_VV(Q6_Vh_vasl_VhR(v_qh, 4), mask_30); break;
        case 1:  v_hi = Q6_V_vand_VV(Q6_Vh_vasl_VhR(v_qh, 2), mask_30); break;
        case 2:  v_hi = Q6_V_vand_VV(v_qh, mask_30);                    break;
        default: v_hi = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_qh, 2), mask_30); break;
    }
    return Q6_Vb_vsub_VbVb(Q6_V_vor_VV(v_lo, v_hi), i32);
}

static inline HVX_Vector unpack_q6_k_group(
        const HVX_Vector * restrict vptr, int g, HVX_Vector mask_0f, HVX_Vector mask_03, HVX_Vector i32) {
    (void) mask_03;
    return unpack_q6_k_planes(vptr[g >> 1], vptr[4 + (g >> 2)], g, mask_0f, Q6_Vb_vsplat_R(0x30), i32);
}

// k 0..15 and k 16..31 of a Q6_K tile have different scales: lo half of the pair sums k 0..15, hi half sums k 16..31
static inline HVX_VectorPair accum_q6_k_32x1(
    const HVX_Vector * restrict vptr,
    const HVX_Vector * restrict v_act,
    HVX_Vector mask_0f,
    HVX_Vector mask_30,
    HVX_Vector i32
) {
    const HVX_Vector q0 = vptr[0], q1 = vptr[1], q2 = vptr[2], q3 = vptr[3];
    const HVX_Vector h0 = vptr[4], h1 = vptr[5];

    HVX_Vector v_sum_lo = Q6_Vw_vrmpy_VbVb(unpack_q6_k_planes(q0, h0, 0, mask_0f, mask_30, i32), v_act[0]);
    HVX_Vector v_sum_hi = Q6_Vw_vrmpy_VbVb(unpack_q6_k_planes(q2, h1, 0, mask_0f, mask_30, i32), v_act[4]);

    v_sum_lo = Q6_Vw_vrmpyacc_VwVbVb(v_sum_lo, unpack_q6_k_planes(q0, h0, 1, mask_0f, mask_30, i32), v_act[1]);
    v_sum_hi = Q6_Vw_vrmpyacc_VwVbVb(v_sum_hi, unpack_q6_k_planes(q2, h1, 1, mask_0f, mask_30, i32), v_act[5]);

    v_sum_lo = Q6_Vw_vrmpyacc_VwVbVb(v_sum_lo, unpack_q6_k_planes(q1, h0, 2, mask_0f, mask_30, i32), v_act[2]);
    v_sum_hi = Q6_Vw_vrmpyacc_VwVbVb(v_sum_hi, unpack_q6_k_planes(q3, h1, 2, mask_0f, mask_30, i32), v_act[6]);

    v_sum_lo = Q6_Vw_vrmpyacc_VwVbVb(v_sum_lo, unpack_q6_k_planes(q1, h0, 3, mask_0f, mask_30, i32), v_act[3]);
    v_sum_hi = Q6_Vw_vrmpyacc_VwVbVb(v_sum_hi, unpack_q6_k_planes(q3, h1, 3, mask_0f, mask_30, i32), v_act[7]);

    return Q6_W_vcombine_VV(v_sum_hi, v_sum_lo);
}

static inline void accum_q6_k_32x2(
    const HVX_Vector * restrict vptr,
    const HVX_Vector * restrict v_act0,
    const HVX_Vector * restrict v_act1,
    HVX_Vector mask_0f,
    HVX_Vector mask_30,
    HVX_Vector i32,
    HVX_VectorPair * v_sums0,
    HVX_VectorPair * v_sums1
) {
    const HVX_Vector q0 = vptr[0], q1 = vptr[1], q2 = vptr[2], q3 = vptr[3];
    const HVX_Vector h0 = vptr[4], h1 = vptr[5];

    HVX_Vector w_lo = unpack_q6_k_planes(q0, h0, 0, mask_0f, mask_30, i32);
    HVX_Vector w_hi = unpack_q6_k_planes(q2, h1, 0, mask_0f, mask_30, i32);
    HVX_Vector v_sum0_lo = Q6_Vw_vrmpy_VbVb(w_lo, v_act0[0]);
    HVX_Vector v_sum0_hi = Q6_Vw_vrmpy_VbVb(w_hi, v_act0[4]);
    HVX_Vector v_sum1_lo = Q6_Vw_vrmpy_VbVb(w_lo, v_act1[0]);
    HVX_Vector v_sum1_hi = Q6_Vw_vrmpy_VbVb(w_hi, v_act1[4]);

    w_lo = unpack_q6_k_planes(q0, h0, 1, mask_0f, mask_30, i32);
    w_hi = unpack_q6_k_planes(q2, h1, 1, mask_0f, mask_30, i32);
    v_sum0_lo = Q6_Vw_vrmpyacc_VwVbVb(v_sum0_lo, w_lo, v_act0[1]);
    v_sum0_hi = Q6_Vw_vrmpyacc_VwVbVb(v_sum0_hi, w_hi, v_act0[5]);
    v_sum1_lo = Q6_Vw_vrmpyacc_VwVbVb(v_sum1_lo, w_lo, v_act1[1]);
    v_sum1_hi = Q6_Vw_vrmpyacc_VwVbVb(v_sum1_hi, w_hi, v_act1[5]);

    w_lo = unpack_q6_k_planes(q1, h0, 2, mask_0f, mask_30, i32);
    w_hi = unpack_q6_k_planes(q3, h1, 2, mask_0f, mask_30, i32);
    v_sum0_lo = Q6_Vw_vrmpyacc_VwVbVb(v_sum0_lo, w_lo, v_act0[2]);
    v_sum0_hi = Q6_Vw_vrmpyacc_VwVbVb(v_sum0_hi, w_hi, v_act0[6]);
    v_sum1_lo = Q6_Vw_vrmpyacc_VwVbVb(v_sum1_lo, w_lo, v_act1[2]);
    v_sum1_hi = Q6_Vw_vrmpyacc_VwVbVb(v_sum1_hi, w_hi, v_act1[6]);

    w_lo = unpack_q6_k_planes(q1, h0, 3, mask_0f, mask_30, i32);
    w_hi = unpack_q6_k_planes(q3, h1, 3, mask_0f, mask_30, i32);
    v_sum0_lo = Q6_Vw_vrmpyacc_VwVbVb(v_sum0_lo, w_lo, v_act0[3]);
    v_sum0_hi = Q6_Vw_vrmpyacc_VwVbVb(v_sum0_hi, w_hi, v_act0[7]);
    v_sum1_lo = Q6_Vw_vrmpyacc_VwVbVb(v_sum1_lo, w_lo, v_act1[3]);
    v_sum1_hi = Q6_Vw_vrmpyacc_VwVbVb(v_sum1_hi, w_hi, v_act1[7]);

    *v_sums0 = Q6_W_vcombine_VV(v_sum0_hi, v_sum0_lo);
    *v_sums1 = Q6_W_vcombine_VV(v_sum1_hi, v_sum1_lo);
}

static inline void accum_q6_k_half_32x4(
    HVX_Vector ql0, HVX_Vector ql1, HVX_Vector qh,
    int g_base,
    HVX_Vector mask_0f,
    HVX_Vector mask_30,
    HVX_Vector i32,
    const HVX_Vector * restrict v_act0,
    const HVX_Vector * restrict v_act1,
    const HVX_Vector * restrict v_act2,
    const HVX_Vector * restrict v_act3,
    HVX_Vector * restrict s0,
    HVX_Vector * restrict s1,
    HVX_Vector * restrict s2,
    HVX_Vector * restrict s3
) {
    HVX_Vector v_W = unpack_q6_k_planes(ql0, qh, 0, mask_0f, mask_30, i32);
    HVX_Vector v0 = Q6_Vw_vrmpy_VbVb(v_W, v_act0[g_base + 0]);
    HVX_Vector v1 = Q6_Vw_vrmpy_VbVb(v_W, v_act1[g_base + 0]);
    HVX_Vector v2 = Q6_Vw_vrmpy_VbVb(v_W, v_act2[g_base + 0]);
    HVX_Vector v3 = Q6_Vw_vrmpy_VbVb(v_W, v_act3[g_base + 0]);

    v_W = unpack_q6_k_planes(ql0, qh, 1, mask_0f, mask_30, i32);
    v0 = Q6_Vw_vrmpyacc_VwVbVb(v0, v_W, v_act0[g_base + 1]);
    v1 = Q6_Vw_vrmpyacc_VwVbVb(v1, v_W, v_act1[g_base + 1]);
    v2 = Q6_Vw_vrmpyacc_VwVbVb(v2, v_W, v_act2[g_base + 1]);
    v3 = Q6_Vw_vrmpyacc_VwVbVb(v3, v_W, v_act3[g_base + 1]);

    v_W = unpack_q6_k_planes(ql1, qh, 2, mask_0f, mask_30, i32);
    v0 = Q6_Vw_vrmpyacc_VwVbVb(v0, v_W, v_act0[g_base + 2]);
    v1 = Q6_Vw_vrmpyacc_VwVbVb(v1, v_W, v_act1[g_base + 2]);
    v2 = Q6_Vw_vrmpyacc_VwVbVb(v2, v_W, v_act2[g_base + 2]);
    v3 = Q6_Vw_vrmpyacc_VwVbVb(v3, v_W, v_act3[g_base + 2]);

    v_W = unpack_q6_k_planes(ql1, qh, 3, mask_0f, mask_30, i32);
    v0 = Q6_Vw_vrmpyacc_VwVbVb(v0, v_W, v_act0[g_base + 3]);
    v1 = Q6_Vw_vrmpyacc_VwVbVb(v1, v_W, v_act1[g_base + 3]);
    v2 = Q6_Vw_vrmpyacc_VwVbVb(v2, v_W, v_act2[g_base + 3]);
    v3 = Q6_Vw_vrmpyacc_VwVbVb(v3, v_W, v_act3[g_base + 3]);

    *s0 = v0;
    *s1 = v1;
    *s2 = v2;
    *s3 = v3;
}

// scale the two half sums with pre-shuffled tile scales (v_sw_shuff = Q6_Vh_vshuff_Vh(vptr[6]))
// and return in Vqf32 for zero-overhead cross-tile accumulation (bit-exact vs scale_q6_k_32x1).
static inline HVX_Vector scale_q6_k_qf32(
        HVX_Vector v_lo_i32, HVX_Vector v_hi_i32, HVX_Vector v_sw_shuff, HVX_Vector v_scale_a) {
#if __HVX_ARCH__ >= 79
    HVX_VectorPair v_sc_sf = Q6_Wsf_vmpy_VhfVhf(v_sw_shuff, v_scale_a);
    HVX_Vector v_lo_qf = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_lo_i32), Q6_V_lo_W(v_sc_sf));
    HVX_Vector v_hi_qf = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_hi_i32), Q6_V_hi_W(v_sc_sf));
#else
    HVX_VectorPair v_sc_qf = Q6_Wqf32_vmpy_VhfVhf(v_sw_shuff, v_scale_a);
    HVX_Vector v_lo_qf = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_lo_i32), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(v_sc_qf)));
    HVX_Vector v_hi_qf = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_hi_i32), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(v_sc_qf)));
#endif
    return Q6_Vqf32_vadd_Vqf32Vqf32(v_lo_qf, v_hi_qf);
}

// scale the two half sums with the per-row tile scales (v_scale_w = vptr[6]) and the activation scale
static inline HVX_Vector scale_q6_k_32x1(HVX_VectorPair v_sums, HVX_Vector v_scale_w, HVX_Vector v_scale_a) {
    return Q6_Vsf_equals_Vqf32(scale_q6_k_qf32(Q6_V_lo_W(v_sums), Q6_V_hi_W(v_sums), Q6_Vh_vshuff_Vh(v_scale_w), v_scale_a));
}

// Q3_K / Q2_K: low 2 bits of k-group g, see HTP_TENSOR_TILE_SIZE_Q3_K
static inline HVX_Vector unpack_q3_k_low2_plane(HVX_Vector v, int g, HVX_Vector mask_03) {
    if ((g & 3) == 3) {
        return Q6_Vub_vlsr_VubR(v, 6);
    }
    if (g & 3) {
        v = Q6_Vub_vlsr_VubR(v, 2 * (g & 3));
    }
    return Q6_V_vand_VV(v, mask_03);
}

static inline HVX_Vector unpack_q3_k_low2(const HVX_Vector * restrict vptr, int g, HVX_Vector mask_03) {
    return unpack_q3_k_low2_plane(vptr[g >> 2], g, mask_03);
}

// Q3_K k-group g as unsigned bytes in [0..7]: (w + 4) = low2 | (bit g of ~v_neg ? 4 : 0).
// Enables scalar-broadcast Q6_Vw_vrmpyacc_VwVubRb against L1D-cached struct htp_q8_compact_b128,
// folding the constant -4 * sum_16 bias into the initial int32 accumulator (bit-exact).
static inline HVX_Vector unpack_q3_k_group_u8_planes(HVX_Vector v_lo, HVX_Vector v_pos, int g, HVX_Vector mask_03) {
    HVX_VectorPred q_pos = Q6_Q_vand_VR(v_pos, 0x01010101u << g);
    return Q6_V_vandor_VQR(unpack_q3_k_low2_plane(v_lo, g, mask_03), q_pos, 0x04040404);
}

static inline HVX_VectorPair accum_q3_k_compact_32x1(
    HVX_Vector v_q0, HVX_Vector v_q1, HVX_Vector v_neg, HVX_Vector mask_03,
    const int64_t * restrict q0, int32_t sum_lo16, int32_t sum_hi16
) {
    // Interleave lo (g=0..3) and hi (g=4..7) groups to hide 2-cycle vrmpyacc latency.
    const HVX_Vector v_pos = Q6_V_vnot_V(v_neg);
    const uint64_t a0 = (uint64_t) q0[0], a2 = (uint64_t) q0[2];
    HVX_Vector v_lo = Q6_V_vsplat_R(-4 * sum_lo16);
    HVX_Vector v_hi = Q6_V_vsplat_R(-4 * sum_hi16);
    v_lo = Q6_Vw_vrmpyacc_VwVubRb(v_lo, unpack_q3_k_group_u8_planes(v_q0, v_pos, 0, mask_03), (int32_t) a0);
    v_hi = Q6_Vw_vrmpyacc_VwVubRb(v_hi, unpack_q3_k_group_u8_planes(v_q1, v_pos, 4, mask_03), (int32_t) a2);
    v_lo = Q6_Vw_vrmpyacc_VwVubRb(v_lo, unpack_q3_k_group_u8_planes(v_q0, v_pos, 1, mask_03), (int32_t) (a0 >> 32));
    v_hi = Q6_Vw_vrmpyacc_VwVubRb(v_hi, unpack_q3_k_group_u8_planes(v_q1, v_pos, 5, mask_03), (int32_t) (a2 >> 32));

    const uint64_t a1 = (uint64_t) q0[1], a3 = (uint64_t) q0[3];
    v_lo = Q6_Vw_vrmpyacc_VwVubRb(v_lo, unpack_q3_k_group_u8_planes(v_q0, v_pos, 2, mask_03), (int32_t) a1);
    v_hi = Q6_Vw_vrmpyacc_VwVubRb(v_hi, unpack_q3_k_group_u8_planes(v_q1, v_pos, 6, mask_03), (int32_t) a3);
    v_lo = Q6_Vw_vrmpyacc_VwVubRb(v_lo, unpack_q3_k_group_u8_planes(v_q0, v_pos, 3, mask_03), (int32_t) (a1 >> 32));
    v_hi = Q6_Vw_vrmpyacc_VwVubRb(v_hi, unpack_q3_k_group_u8_planes(v_q1, v_pos, 7, mask_03), (int32_t) (a3 >> 32));

    return Q6_W_vcombine_VV(v_hi, v_lo);
}

static inline void accum_q3_k_compact_32x2_planes(
    HVX_Vector v_q0, HVX_Vector v_q1, HVX_Vector v_neg, HVX_Vector mask_03,
    const int64_t * restrict q0, const int64_t * restrict q1,
    int32_t slo0, int32_t shi0, int32_t slo1, int32_t shi1,
    HVX_VectorPair * v_sums0, HVX_VectorPair * v_sums1
) {
    const HVX_Vector v_pos = Q6_V_vnot_V(v_neg);
    const uint64_t a0 = (uint64_t) q0[0], b0 = (uint64_t) q1[0];
    HVX_Vector v_lo0 = Q6_V_vsplat_R(-4 * slo0);
    HVX_Vector v_lo1 = Q6_V_vsplat_R(-4 * slo1);
    HVX_Vector w = unpack_q3_k_group_u8_planes(v_q0, v_pos, 0, mask_03);
    v_lo0 = Q6_Vw_vrmpyacc_VwVubRb(v_lo0, w, (int32_t) a0);
    v_lo1 = Q6_Vw_vrmpyacc_VwVubRb(v_lo1, w, (int32_t) b0);
    w = unpack_q3_k_group_u8_planes(v_q0, v_pos, 1, mask_03);
    v_lo0 = Q6_Vw_vrmpyacc_VwVubRb(v_lo0, w, (int32_t) (a0 >> 32));
    v_lo1 = Q6_Vw_vrmpyacc_VwVubRb(v_lo1, w, (int32_t) (b0 >> 32));

    const uint64_t a1 = (uint64_t) q0[1], b1 = (uint64_t) q1[1];
    w = unpack_q3_k_group_u8_planes(v_q0, v_pos, 2, mask_03);
    v_lo0 = Q6_Vw_vrmpyacc_VwVubRb(v_lo0, w, (int32_t) a1);
    v_lo1 = Q6_Vw_vrmpyacc_VwVubRb(v_lo1, w, (int32_t) b1);
    w = unpack_q3_k_group_u8_planes(v_q0, v_pos, 3, mask_03);
    v_lo0 = Q6_Vw_vrmpyacc_VwVubRb(v_lo0, w, (int32_t) (a1 >> 32));
    v_lo1 = Q6_Vw_vrmpyacc_VwVubRb(v_lo1, w, (int32_t) (b1 >> 32));

    const uint64_t a2 = (uint64_t) q0[2], b2 = (uint64_t) q1[2];
    HVX_Vector v_hi0 = Q6_V_vsplat_R(-4 * shi0);
    HVX_Vector v_hi1 = Q6_V_vsplat_R(-4 * shi1);
    w = unpack_q3_k_group_u8_planes(v_q1, v_pos, 4, mask_03);
    v_hi0 = Q6_Vw_vrmpyacc_VwVubRb(v_hi0, w, (int32_t) a2);
    v_hi1 = Q6_Vw_vrmpyacc_VwVubRb(v_hi1, w, (int32_t) b2);
    w = unpack_q3_k_group_u8_planes(v_q1, v_pos, 5, mask_03);
    v_hi0 = Q6_Vw_vrmpyacc_VwVubRb(v_hi0, w, (int32_t) (a2 >> 32));
    v_hi1 = Q6_Vw_vrmpyacc_VwVubRb(v_hi1, w, (int32_t) (b2 >> 32));

    const uint64_t a3 = (uint64_t) q0[3], b3 = (uint64_t) q1[3];
    w = unpack_q3_k_group_u8_planes(v_q1, v_pos, 6, mask_03);
    v_hi0 = Q6_Vw_vrmpyacc_VwVubRb(v_hi0, w, (int32_t) a3);
    v_hi1 = Q6_Vw_vrmpyacc_VwVubRb(v_hi1, w, (int32_t) b3);
    w = unpack_q3_k_group_u8_planes(v_q1, v_pos, 7, mask_03);
    v_hi0 = Q6_Vw_vrmpyacc_VwVubRb(v_hi0, w, (int32_t) (a3 >> 32));
    v_hi1 = Q6_Vw_vrmpyacc_VwVubRb(v_hi1, w, (int32_t) (b3 >> 32));

    *v_sums0 = Q6_W_vcombine_VV(v_hi0, v_lo0);
    *v_sums1 = Q6_W_vcombine_VV(v_hi1, v_lo1);
}

static inline void accum_q3_k_compact_half_32x4(
    HVX_Vector v_q, HVX_Vector v_pos, int g_base, HVX_Vector mask_03,
    const int64_t * restrict q0, const int64_t * restrict q1,
    const int64_t * restrict q2, const int64_t * restrict q3,
    int32_t sum0, int32_t sum1, int32_t sum2, int32_t sum3,
    HVX_Vector * restrict s0, HVX_Vector * restrict s1,
    HVX_Vector * restrict s2, HVX_Vector * restrict s3
) {
    const uint64_t a0 = (uint64_t) q0[0], b0 = (uint64_t) q1[0], c0 = (uint64_t) q2[0], d0 = (uint64_t) q3[0];
    HVX_Vector v0 = Q6_V_vsplat_R(-4 * sum0);
    HVX_Vector v1 = Q6_V_vsplat_R(-4 * sum1);
    HVX_Vector v2 = Q6_V_vsplat_R(-4 * sum2);
    HVX_Vector v3 = Q6_V_vsplat_R(-4 * sum3);

    HVX_Vector w = unpack_q3_k_group_u8_planes(v_q, v_pos, g_base + 0, mask_03);
    v0 = Q6_Vw_vrmpyacc_VwVubRb(v0, w, (int32_t) a0);
    v1 = Q6_Vw_vrmpyacc_VwVubRb(v1, w, (int32_t) b0);
    v2 = Q6_Vw_vrmpyacc_VwVubRb(v2, w, (int32_t) c0);
    v3 = Q6_Vw_vrmpyacc_VwVubRb(v3, w, (int32_t) d0);

    w = unpack_q3_k_group_u8_planes(v_q, v_pos, g_base + 1, mask_03);
    v0 = Q6_Vw_vrmpyacc_VwVubRb(v0, w, (int32_t) (a0 >> 32));
    v1 = Q6_Vw_vrmpyacc_VwVubRb(v1, w, (int32_t) (b0 >> 32));
    v2 = Q6_Vw_vrmpyacc_VwVubRb(v2, w, (int32_t) (c0 >> 32));
    v3 = Q6_Vw_vrmpyacc_VwVubRb(v3, w, (int32_t) (d0 >> 32));

    const uint64_t a1 = (uint64_t) q0[1], b1 = (uint64_t) q1[1], c1 = (uint64_t) q2[1], d1 = (uint64_t) q3[1];
    w = unpack_q3_k_group_u8_planes(v_q, v_pos, g_base + 2, mask_03);
    v0 = Q6_Vw_vrmpyacc_VwVubRb(v0, w, (int32_t) a1);
    v1 = Q6_Vw_vrmpyacc_VwVubRb(v1, w, (int32_t) b1);
    v2 = Q6_Vw_vrmpyacc_VwVubRb(v2, w, (int32_t) c1);
    v3 = Q6_Vw_vrmpyacc_VwVubRb(v3, w, (int32_t) d1);

    w = unpack_q3_k_group_u8_planes(v_q, v_pos, g_base + 3, mask_03);
    v0 = Q6_Vw_vrmpyacc_VwVubRb(v0, w, (int32_t) (a1 >> 32));
    v1 = Q6_Vw_vrmpyacc_VwVubRb(v1, w, (int32_t) (b1 >> 32));
    v2 = Q6_Vw_vrmpyacc_VwVubRb(v2, w, (int32_t) (c1 >> 32));
    v3 = Q6_Vw_vrmpyacc_VwVubRb(v3, w, (int32_t) (d1 >> 32));

    *s0 = v0;
    *s1 = v1;
    *s2 = v2;
    *s3 = v3;
}

// Q3_K k-group g as signed bytes: low2 | 0xFC (= low2 - 4) where bit g of vector 2 is set
static inline HVX_Vector unpack_q3_k_group_planes(HVX_Vector v_lo, HVX_Vector v_neg, int g, HVX_Vector mask_03) {
    HVX_VectorPred q_neg = Q6_Q_vand_VR(v_neg, 0x01010101u << g);
    return Q6_V_vandor_VQR(unpack_q3_k_low2_plane(v_lo, g, mask_03), q_neg, 0xFCFCFCFC);
}

static inline HVX_Vector unpack_q3_k_group(const HVX_Vector * restrict vptr, int g, HVX_Vector mask_03) {
    return unpack_q3_k_group_planes(vptr[g >> 2], vptr[2], g, mask_03);
}

// same half split as accum_q6_k_32x1
static inline HVX_VectorPair accum_q3_k_32x1(
    HVX_Vector v_q0, HVX_Vector v_q1, HVX_Vector v_neg,
    const HVX_Vector * restrict v_act
) {
    const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);

    HVX_Vector v_sum_lo = Q6_Vw_vrmpy_VbVb(unpack_q3_k_group_planes(v_q0, v_neg, 0, mask_03), v_act[0]);
    v_sum_lo = Q6_Vw_vrmpyacc_VwVbVb(v_sum_lo, unpack_q3_k_group_planes(v_q0, v_neg, 1, mask_03), v_act[1]);
    v_sum_lo = Q6_Vw_vrmpyacc_VwVbVb(v_sum_lo, unpack_q3_k_group_planes(v_q0, v_neg, 2, mask_03), v_act[2]);
    v_sum_lo = Q6_Vw_vrmpyacc_VwVbVb(v_sum_lo, unpack_q3_k_group_planes(v_q0, v_neg, 3, mask_03), v_act[3]);

    HVX_Vector v_sum_hi = Q6_Vw_vrmpy_VbVb(unpack_q3_k_group_planes(v_q1, v_neg, 4, mask_03), v_act[4]);
    v_sum_hi = Q6_Vw_vrmpyacc_VwVbVb(v_sum_hi, unpack_q3_k_group_planes(v_q1, v_neg, 5, mask_03), v_act[5]);
    v_sum_hi = Q6_Vw_vrmpyacc_VwVbVb(v_sum_hi, unpack_q3_k_group_planes(v_q1, v_neg, 6, mask_03), v_act[6]);
    v_sum_hi = Q6_Vw_vrmpyacc_VwVbVb(v_sum_hi, unpack_q3_k_group_planes(v_q1, v_neg, 7, mask_03), v_act[7]);

    return Q6_W_vcombine_VV(v_sum_hi, v_sum_lo);
}

static inline void accum_q3_k_32x2_planes(
    HVX_Vector v_q0, HVX_Vector v_q1, HVX_Vector v_neg,
    const HVX_Vector * restrict v_act0,
    const HVX_Vector * restrict v_act1,
    HVX_VectorPair * v_sums0,
    HVX_VectorPair * v_sums1
) {
    const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);

    HVX_Vector w = unpack_q3_k_group_planes(v_q0, v_neg, 0, mask_03);
    HVX_Vector v_sum0_lo = Q6_Vw_vrmpy_VbVb(w, v_act0[0]);
    HVX_Vector v_sum1_lo = Q6_Vw_vrmpy_VbVb(w, v_act1[0]);
    #pragma unroll
    for (int g = 1; g < 4; g++) {
        w = unpack_q3_k_group_planes(v_q0, v_neg, g, mask_03);
        v_sum0_lo = Q6_Vw_vrmpyacc_VwVbVb(v_sum0_lo, w, v_act0[g]);
        v_sum1_lo = Q6_Vw_vrmpyacc_VwVbVb(v_sum1_lo, w, v_act1[g]);
    }

    w = unpack_q3_k_group_planes(v_q1, v_neg, 4, mask_03);
    HVX_Vector v_sum0_hi = Q6_Vw_vrmpy_VbVb(w, v_act0[4]);
    HVX_Vector v_sum1_hi = Q6_Vw_vrmpy_VbVb(w, v_act1[4]);
    #pragma unroll
    for (int g = 5; g < 8; g++) {
        w = unpack_q3_k_group_planes(v_q1, v_neg, g, mask_03);
        v_sum0_hi = Q6_Vw_vrmpyacc_VwVbVb(v_sum0_hi, w, v_act0[g]);
        v_sum1_hi = Q6_Vw_vrmpyacc_VwVbVb(v_sum1_hi, w, v_act1[g]);
    }

    *v_sums0 = Q6_W_vcombine_VV(v_sum0_hi, v_sum0_lo);
    *v_sums1 = Q6_W_vcombine_VV(v_sum1_hi, v_sum1_lo);
}

static inline void accum_q3_k_32x2(
    const HVX_Vector * restrict vptr,
    const HVX_Vector * restrict v_act0,
    const HVX_Vector * restrict v_act1,
    HVX_VectorPair * v_sums0,
    HVX_VectorPair * v_sums1
) {
    accum_q3_k_32x2_planes(vptr[0], vptr[1], vptr[2], v_act0, v_act1, v_sums0, v_sums1);
}

static inline void accum_q3_k_half_32x4(
    HVX_Vector v_q, HVX_Vector v_neg, int g_base, HVX_Vector mask_03,
    const HVX_Vector * restrict v_act0,
    const HVX_Vector * restrict v_act1,
    const HVX_Vector * restrict v_act2,
    const HVX_Vector * restrict v_act3,
    HVX_Vector * restrict s0, HVX_Vector * restrict s1,
    HVX_Vector * restrict s2, HVX_Vector * restrict s3
) {
    HVX_Vector v_W = unpack_q3_k_group_planes(v_q, v_neg, g_base, mask_03);
    HVX_Vector v0 = Q6_Vw_vrmpy_VbVb(v_W, v_act0[g_base]);
    HVX_Vector v1 = Q6_Vw_vrmpy_VbVb(v_W, v_act1[g_base]);
    HVX_Vector v2 = Q6_Vw_vrmpy_VbVb(v_W, v_act2[g_base]);
    HVX_Vector v3 = Q6_Vw_vrmpy_VbVb(v_W, v_act3[g_base]);

    #pragma unroll
    for (int g = 1; g < 4; g++) {
        v_W = unpack_q3_k_group_planes(v_q, v_neg, g_base + g, mask_03);
        v0 = Q6_Vw_vrmpyacc_VwVbVb(v0, v_W, v_act0[g_base + g]);
        v1 = Q6_Vw_vrmpyacc_VwVbVb(v1, v_W, v_act1[g_base + g]);
        v2 = Q6_Vw_vrmpyacc_VwVbVb(v2, v_W, v_act2[g_base + g]);
        v3 = Q6_Vw_vrmpyacc_VwVbVb(v3, v_W, v_act3[g_base + g]);
    }

    *s0 = v0;
    *s1 = v1;
    *s2 = v2;
    *s3 = v3;
}

// Q2_K half-tile dot products (16 k-elements from one 2-bit weight vector v_q) using scalar-broadcast
// vrmpy(Vub, Rb) over L1D-resident struct htp_q8_1_s16_sb256 (memd loads 2 k-groups per scalar op).
// Each half dot product is bounded by |s| <= 16 * 3 * 127 = 6096 < 32767, so callers pack
// (s_hi, s_lo) via Q6_Vh_vshuffe_VhVh and accumulate both halves in a single vdmpyacc against
// v_sc_pair = v_h & 0x000F000F (halving vdmpyacc count at 0-ULP and 0 HVX spills).
static inline HVX_Vector accum_q2_k_half_32x1(
    HVX_Vector v_q, HVX_Vector mask_03, const int64_t * restrict q0
) {
    const uint64_t a0 = (uint64_t) q0[0];
    const uint64_t a1 = (uint64_t) q0[1];
    HVX_Vector s0 = Q6_Vw_vrmpy_VubRb(Q6_V_vand_VV(v_q, mask_03), (int32_t) a0);
    s0 = Q6_Vw_vrmpyacc_VwVubRb(s0, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_q, 2), mask_03), (int32_t) (a0 >> 32));
    s0 = Q6_Vw_vrmpyacc_VwVubRb(s0, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_q, 4), mask_03), (int32_t) a1);
    return Q6_Vw_vrmpyacc_VwVubRb(s0, Q6_Vub_vlsr_VubR(v_q, 6), (int32_t) (a1 >> 32));
}

static inline void accum_q2_k_half_32x2(
    HVX_Vector v_q, HVX_Vector mask_03,
    const int64_t * restrict q0, const int64_t * restrict q1,
    HVX_Vector * restrict s0_out, HVX_Vector * restrict s1_out
) {
    const uint64_t a0 = (uint64_t) q0[0], b0 = (uint64_t) q1[0];
    HVX_Vector w = Q6_V_vand_VV(v_q, mask_03);
    HVX_Vector s0 = Q6_Vw_vrmpy_VubRb(w, (int32_t) a0);
    HVX_Vector s1 = Q6_Vw_vrmpy_VubRb(w, (int32_t) b0);

    w = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_q, 2), mask_03);
    s0 = Q6_Vw_vrmpyacc_VwVubRb(s0, w, (int32_t) (a0 >> 32));
    s1 = Q6_Vw_vrmpyacc_VwVubRb(s1, w, (int32_t) (b0 >> 32));

    const uint64_t a1 = (uint64_t) q0[1], b1 = (uint64_t) q1[1];
    w = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_q, 4), mask_03);
    s0 = Q6_Vw_vrmpyacc_VwVubRb(s0, w, (int32_t) a1);
    s1 = Q6_Vw_vrmpyacc_VwVubRb(s1, w, (int32_t) b1);

    w = Q6_Vub_vlsr_VubR(v_q, 6);
    *s0_out = Q6_Vw_vrmpyacc_VwVubRb(s0, w, (int32_t) (a1 >> 32));
    *s1_out = Q6_Vw_vrmpyacc_VwVubRb(s1, w, (int32_t) (b1 >> 32));
}

static inline void accum_q2_k_half_32x4(
    HVX_Vector v_q, HVX_Vector mask_03,
    const int64_t * restrict q0, const int64_t * restrict q1,
    const int64_t * restrict q2, const int64_t * restrict q3,
    HVX_Vector * restrict s0_out, HVX_Vector * restrict s1_out,
    HVX_Vector * restrict s2_out, HVX_Vector * restrict s3_out
) {
    const uint64_t a0 = (uint64_t) q0[0], b0 = (uint64_t) q1[0];
    const uint64_t c0 = (uint64_t) q2[0], d0 = (uint64_t) q3[0];
    HVX_Vector w = Q6_V_vand_VV(v_q, mask_03);
    HVX_Vector s0 = Q6_Vw_vrmpy_VubRb(w, (int32_t) a0);
    HVX_Vector s1 = Q6_Vw_vrmpy_VubRb(w, (int32_t) b0);
    HVX_Vector s2 = Q6_Vw_vrmpy_VubRb(w, (int32_t) c0);
    HVX_Vector s3 = Q6_Vw_vrmpy_VubRb(w, (int32_t) d0);

    w = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_q, 2), mask_03);
    s0 = Q6_Vw_vrmpyacc_VwVubRb(s0, w, (int32_t) (a0 >> 32));
    s1 = Q6_Vw_vrmpyacc_VwVubRb(s1, w, (int32_t) (b0 >> 32));
    s2 = Q6_Vw_vrmpyacc_VwVubRb(s2, w, (int32_t) (c0 >> 32));
    s3 = Q6_Vw_vrmpyacc_VwVubRb(s3, w, (int32_t) (d0 >> 32));

    const uint64_t a1 = (uint64_t) q0[1], b1 = (uint64_t) q1[1];
    const uint64_t c1 = (uint64_t) q2[1], d1 = (uint64_t) q3[1];
    w = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_q, 4), mask_03);
    s0 = Q6_Vw_vrmpyacc_VwVubRb(s0, w, (int32_t) a1);
    s1 = Q6_Vw_vrmpyacc_VwVubRb(s1, w, (int32_t) b1);
    s2 = Q6_Vw_vrmpyacc_VwVubRb(s2, w, (int32_t) c1);
    s3 = Q6_Vw_vrmpyacc_VwVubRb(s3, w, (int32_t) d1);

    w = Q6_Vub_vlsr_VubR(v_q, 6);
    *s0_out = Q6_Vw_vrmpyacc_VwVubRb(s0, w, (int32_t) (a1 >> 32));
    *s1_out = Q6_Vw_vrmpyacc_VwVubRb(s1, w, (int32_t) (b1 >> 32));
    *s2_out = Q6_Vw_vrmpyacc_VwVubRb(s2, w, (int32_t) (c1 >> 32));
    *s3_out = Q6_Vw_vrmpyacc_VwVubRb(s3, w, (int32_t) (d1 >> 32));
}

// Q2_0: unsigned codes 0..3; the -1 offset is applied via the Q8_1 block sum (v_act[9])
static inline HVX_Vector accum_q2_0_32x1(
    const HVX_Vector * restrict vptr,
    const HVX_Vector * restrict v_act
) {
    HVX_Vector v_sum_lo = Q6_V_vzero();
    HVX_Vector v_sum_hi = Q6_V_vzero();
    HVX_Vector mask_03  = Q6_Vb_vsplat_R(0x03);

    #pragma unroll
    for (int g = 0; g < 4; g++) {
        HVX_Vector v_W_lo = unpack_q3_k_low2(vptr, g,     mask_03);
        HVX_Vector v_W_hi = unpack_q3_k_low2(vptr, g + 4, mask_03);
        v_sum_lo = Q6_Vw_vrmpyacc_VwVubVb(v_sum_lo, v_W_lo, v_act[g]);
        v_sum_hi = Q6_Vw_vrmpyacc_VwVubVb(v_sum_hi, v_W_hi, v_act[g + 4]);
    }

    return Q6_Vw_vadd_VwVw(v_sum_lo, v_sum_hi);
}

static inline void accum_q2_0_32x2(
    const HVX_Vector * restrict vptr,
    const HVX_Vector * restrict v_act0,
    const HVX_Vector * restrict v_act1,
    HVX_Vector * v_sum0,
    HVX_Vector * v_sum1
) {
    HVX_Vector v_sum0_lo = Q6_V_vzero();
    HVX_Vector v_sum0_hi = Q6_V_vzero();
    HVX_Vector v_sum1_lo = Q6_V_vzero();
    HVX_Vector v_sum1_hi = Q6_V_vzero();
    HVX_Vector mask_03   = Q6_Vb_vsplat_R(0x03);

    #pragma unroll
    for (int g = 0; g < 4; g++) {
        HVX_Vector v_W_lo = unpack_q3_k_low2(vptr, g,     mask_03);
        HVX_Vector v_W_hi = unpack_q3_k_low2(vptr, g + 4, mask_03);
        v_sum0_lo = Q6_Vw_vrmpyacc_VwVubVb(v_sum0_lo, v_W_lo, v_act0[g]);
        v_sum0_hi = Q6_Vw_vrmpyacc_VwVubVb(v_sum0_hi, v_W_hi, v_act0[g + 4]);
        v_sum1_lo = Q6_Vw_vrmpyacc_VwVubVb(v_sum1_lo, v_W_lo, v_act1[g]);
        v_sum1_hi = Q6_Vw_vrmpyacc_VwVubVb(v_sum1_hi, v_W_hi, v_act1[g + 4]);
    }

    *v_sum0 = Q6_Vw_vadd_VwVw(v_sum0_lo, v_sum0_hi);
    *v_sum1 = Q6_Vw_vadd_VwVw(v_sum1_lo, v_sum1_hi);
}

// Q2_K: fp16 d (*v_d) and -dmin (*v_m) of the 32 rows of a super-block (8 tiles, VTCM stride 384), each in both vector halves
static inline void q2_k_load_dmin(const uint8_t * restrict sb, HVX_Vector * restrict v_d, HVX_Vector * restrict v_m) {
    HVX_Vector v_dd = Q6_V_vzero();  // lanes 0..31: d, lanes 32..63: -dmin

    #pragma unroll
    for (int j = 0; j < 8; j++) {
        HVX_Vector v = hvx_vmem(sb + j * 384 + 256);  // the slice is at bytes 64..79
        v_dd = Q6_V_valign_VVR(Q6_V_vror_VR(v, 64), v_dd, 16);
    }

    HVX_VectorPred q_lo = Q6_Q_vsetq_R(64);
    HVX_Vector     v_r  = Q6_V_vror_VR(v_dd, 64);
    *v_d = Q6_V_vmux_QVV(q_lo, v_dd, v_r);
    *v_m = Q6_V_vmux_QVV(q_lo, v_r, v_dd);
}

// Q2_K: fp16 D = d * scale and M = -dmin * min of a tile from its scale bytes, in the lanes of the Q6_K scales
static inline void q2_k_unpack_scales(const uint8_t * restrict tile, HVX_Vector v_d, HVX_Vector v_m,
                                      HVX_Vector * restrict v_D, HVX_Vector * restrict v_M) {
    HVX_Vector v_sc = hvx_vmem(tile + 256);
    HVX_Vector v_h  = Q6_V_lo_W(Q6_Wuh_vunpack_Vub(v_sc));
    HVX_Vector v_l  = Q6_V_vand_VV(v_h, Q6_Vh_vsplat_R(0x000F));
    HVX_Vector v_mn = Q6_Vuh_vlsr_VuhR(v_h, 4);
    // qf32 product: rounds like GGML_FP32_TO_FP16(d * scale) (qf16 is off by 1 ulp for many values on v73)
    *v_D = Q6_Vhf_equals_Wqf32(Q6_Wqf32_vmpy_VhfVhf(Q6_Vhf_equals_Vh(v_l), v_d));
    *v_M = Q6_Vhf_equals_Wqf32(Q6_Wqf32_vmpy_VhfVhf(Q6_Vhf_equals_Vh(v_mn), v_m));
}

// Q2_K scale and min nibbles of a tile from pre-loaded tile+256 vector as halfword pairs:
// word r = sub-block 1 << 16 | sub-block 0 of row r.
static inline void q2_k_scale_pairs_vec(HVX_Vector v_raw, HVX_Vector * restrict v_sc2, HVX_Vector * restrict v_mn2) {
    HVX_Vector v_h = Q6_Vh_vshuff_Vh(Q6_V_lo_W(Q6_Wuh_vunpack_Vub(v_raw)));
    *v_sc2 = Q6_V_vand_VV(v_h, Q6_Vh_vsplat_R(0x000F));
    *v_mn2 = Q6_Vuh_vlsr_VuhR(v_h, 4);
}

static inline void q2_k_scale_pairs(const uint8_t * restrict tile, HVX_Vector * restrict v_sc2, HVX_Vector * restrict v_mn2) {
    q2_k_scale_pairs_vec(hvx_vmem(tile + 256), v_sc2, v_mn2);
}

// Q2_K with q8_1_s16 activations, one tile: isum += scale * (q . a), msum += min * sum(a), per row, in int32.
// |sum of 16 q * a| <= 3 * 128 * 16 fits a halfword, so both sub-blocks go through one vdmpy (no saturation).
// Scalar act_sum_i32 carries the two int16 activation half-sums (k 0..15 in lo16, k 16..31 in hi16),
// avoiding an HVX vmem load per row via Q6_Vw_vdmpyacc_VwVhRh_sat.
static inline void q2_k_int_accum(HVX_VectorPair v_sums, HVX_Vector v_sc2, HVX_Vector v_mn2, int32_t act_sum_i32,
                                  HVX_Vector * restrict v_isum, HVX_Vector * restrict v_msum) {
    HVX_Vector v_s2 = Q6_Vh_vshuffe_VhVh(Q6_V_hi_W(v_sums), Q6_V_lo_W(v_sums));
    *v_isum = Q6_Vw_vdmpyacc_VwVhVh_sat(*v_isum, v_s2, v_sc2);
    *v_msum = Q6_Vw_vdmpyacc_VwVhRh_sat(*v_msum, v_mn2, act_sum_i32);
}

// Q2_K super-block result: d_a * (d * isum - dmin * msum), with pre-converted f32 v_d32 / v_m32
// obtained from a single hvx_vec_f16_to_f32(v_dd) shared across all rows in the super-block.
static inline HVX_Vector q2_k_int_scale_f32(HVX_Vector v_isum, HVX_Vector v_msum,
                                            HVX_Vector v_d32, HVX_Vector v_m32, HVX_Vector v_act8) {
    HVX_Vector v_da32 = Q6_V_lo_W(hvx_vec_f16_to_f32(v_act8));
    HVX_Vector v_t = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(v_d32, Q6_Vsf_equals_Vw(v_isum)),
                                         hvx_vec_mul_f32_f32(v_m32, Q6_Vsf_equals_Vw(v_msum)));
    return hvx_vec_mul_f32_f32(v_t, v_da32);
}

// Legacy wrapper taking fp16 v_d / v_m (kept for any external callers).
static inline HVX_Vector q2_k_int_scale(HVX_Vector v_isum, HVX_Vector v_msum, HVX_Vector v_d, HVX_Vector v_m, HVX_Vector v_act8) {
    HVX_Vector v_d32 = Q6_V_lo_W(hvx_vec_f16_to_f32(v_d));
    HVX_Vector v_m32 = Q6_V_lo_W(hvx_vec_f16_to_f32(v_m));
    return q2_k_int_scale_f32(v_isum, v_msum, v_d32, v_m32, v_act8);
}

static inline void hvx_vec_store_4rows_f32(
    float * restrict s0, float * restrict s1, float * restrict s2, float * restrict s3,
    HVX_Vector v0, HVX_Vector v1, HVX_Vector v2, HVX_Vector v3,
    uint32_t valid_rows,
    const float * restrict sz0, const float * restrict sz1,
    const float * restrict sz2, const float * restrict sz3
) {
    const uint32_t nbytes = valid_rows * sizeof(float);
    if (sz0) {
        hvx_vec_store_u(s0, nbytes, hvx_vec_add_f32_f32(v0, hvx_vmemu(sz0)));
    } else {
        hvx_vec_store_u(s0, nbytes, v0);
    }
    if (sz1) {
        hvx_vec_store_u(s1, nbytes, hvx_vec_add_f32_f32(v1, hvx_vmemu(sz1)));
    } else {
        hvx_vec_store_u(s1, nbytes, v1);
    }
    if (sz2) {
        hvx_vec_store_u(s2, nbytes, hvx_vec_add_f32_f32(v2, hvx_vmemu(sz2)));
    } else {
        hvx_vec_store_u(s2, nbytes, v2);
    }
    if (sz3) {
        hvx_vec_store_u(s3, nbytes, hvx_vec_add_f32_f32(v3, hvx_vmemu(sz3)));
    } else {
        hvx_vec_store_u(s3, nbytes, v3);
    }
}

static void tiled_vec_dot_q1_0_32x1(const uint32_t n, float * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const float * restrict sz) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y_q = vy;

    HVX_Vector v_sum_qf  = Q6_V_vzero();
    HVX_Vector v_neg_one = Q6_Vb_vsplat_R(-1);
    HVX_Vector v_pos_one = Q6_Vb_vsplat_R(1);

    const uint32_t n_k_tiles = n / HTP_TENSOR_TILE_K_Q1_0;
    for (uint32_t kt = 0; kt < n_k_tiles; kt++) {
        const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + kt * htp_tensor_get_tile_padded_size(HTP_TYPE_Q1_0));
        HVX_Vector v_tile_qf = Q6_V_vzero();

        #pragma unroll
        for (int quarter = 0; quarter < 4; quarter++) {
            const HVX_Vector * restrict v_act = (const HVX_Vector *) (y_q + (4 * kt + quarter) * HTP_MM_ACT_TILE_SIZE_Q8_0);
            HVX_Vector v_sum_sf = Q6_Vsf_equals_Vw(accum_q1_0_32x1(vptr[quarter], v_act, v_neg_one, v_pos_one));
            HVX_Vector v_da_sf  = Q6_V_lo_W(hvx_vec_f16_to_f32_shuff(v_act[8]));
            HVX_Vector v_q_qf   = Q6_Vqf32_vmpy_VsfVsf(v_sum_sf, v_da_sf);
            v_tile_qf = (quarter == 0) ? v_q_qf : Q6_Vqf32_vadd_Vqf32Vqf32(v_tile_qf, v_q_qf);
        }

        HVX_Vector v_dw_sf = Q6_V_lo_W(hvx_vec_f16_to_f32(vptr[4]));
        v_sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(v_tile_qf), v_dw_sf));
    }

    HVX_Vector v_sum_float = Q6_Vsf_equals_Vqf32(v_sum_qf);
    if (sz) {
        hvx_vec_store_u(s, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float, hvx_vmemu(sz)));
    } else {
        hvx_vec_store_u(s, valid_rows * sizeof(float), v_sum_float);
    }
}

static void tiled_vec_dot_q1_0_32x2(const uint32_t n, float * restrict s0, float * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows, const float * restrict sz0, const float * restrict sz1) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y0_q = vy0;
    const uint8_t * restrict y1_q = vy1;

    HVX_Vector v_sum_qf_c0 = Q6_V_vzero();
    HVX_Vector v_sum_qf_c1 = Q6_V_vzero();
    HVX_Vector v_neg_one   = Q6_Vb_vsplat_R(-1);
    HVX_Vector v_pos_one   = Q6_Vb_vsplat_R(1);

    const uint32_t n_k_tiles = n / HTP_TENSOR_TILE_K_Q1_0;
    for (uint32_t kt = 0; kt < n_k_tiles; kt++) {
        const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + kt * htp_tensor_get_tile_padded_size(HTP_TYPE_Q1_0));
        HVX_Vector v_tile_qf_c0 = Q6_V_vzero();
        HVX_Vector v_tile_qf_c1 = Q6_V_vzero();

        for (int quarter = 0; quarter < 4; quarter++) {
            const uint32_t act_tile = 4 * kt + quarter;
            const HVX_Vector * restrict v_act0 = (const HVX_Vector *) (y0_q + act_tile * HTP_MM_ACT_TILE_SIZE_Q8_0);
            const HVX_Vector * restrict v_act1 = (const HVX_Vector *) (y1_q + act_tile * HTP_MM_ACT_TILE_SIZE_Q8_0);
            HVX_VectorPair v_sums = accum_q1_0_32x2(vptr[quarter], v_act0, v_act1, v_neg_one, v_pos_one);
            HVX_Vector v_sum_sf_c0 = Q6_Vsf_equals_Vw(Q6_V_lo_W(v_sums));
            HVX_Vector v_sum_sf_c1 = Q6_Vsf_equals_Vw(Q6_V_hi_W(v_sums));
            HVX_Vector v_da_sf_c0  = Q6_V_lo_W(hvx_vec_f16_to_f32_shuff(v_act0[8]));
            HVX_Vector v_da_sf_c1  = Q6_V_lo_W(hvx_vec_f16_to_f32_shuff(v_act1[8]));

            v_tile_qf_c0 = Q6_Vqf32_vadd_Vqf32Vqf32(v_tile_qf_c0, Q6_Vqf32_vmpy_VsfVsf(v_sum_sf_c0, v_da_sf_c0));
            v_tile_qf_c1 = Q6_Vqf32_vadd_Vqf32Vqf32(v_tile_qf_c1, Q6_Vqf32_vmpy_VsfVsf(v_sum_sf_c1, v_da_sf_c1));
        }

        HVX_Vector v_dw_sf = Q6_V_lo_W(hvx_vec_f16_to_f32(vptr[4]));
        v_sum_qf_c0 = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf_c0, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(v_tile_qf_c0), v_dw_sf));
        v_sum_qf_c1 = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf_c1, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(v_tile_qf_c1), v_dw_sf));
    }

    HVX_Vector v_sum_float_c0 = Q6_Vsf_equals_Vqf32(v_sum_qf_c0);
    HVX_Vector v_sum_float_c1 = Q6_Vsf_equals_Vqf32(v_sum_qf_c1);
    if (sz0) {
        hvx_vec_store_u(s0, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float_c0, hvx_vmemu(sz0)));
    } else {
        hvx_vec_store_u(s0, valid_rows * sizeof(float), v_sum_float_c0);
    }
    if (sz1) {
        hvx_vec_store_u(s1, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float_c1, hvx_vmemu(sz1)));
    } else {
        hvx_vec_store_u(s1, valid_rows * sizeof(float), v_sum_float_c1);
    }
}

static inline HVX_Vector hvx_q4_0_scale_even_f32(HVX_Vector v_sw_even, HVX_Vector v_act_sc) {
    // v_sw_even = Q6_Vh_vshuff_Vh(v_scale_w) places weight scales s[0..31] in even halfwords,
    // so lo_W of the widening fp16*fp16 product holds all 32 products in linear order
    // (0 hi-half converts, 0 vshuff(-4), 0-ULP bit-exact). On v79+, Q6_Wsf_vmpy_VhfVhf
    // produces IEEE fp32 directly without Q6_Vsf_equals_Vqf32.
#if __HVX_ARCH__ >= 79
    return Q6_V_lo_W(Q6_Wsf_vmpy_VhfVhf(v_sw_even, v_act_sc));
#else
    return Q6_Vsf_equals_Vqf32(Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(v_sw_even, v_act_sc)));
#endif
}

static void tiled_vec_dot_q4_0_32x1(const uint32_t n, float * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const float * restrict sz) {
    const uint8_t * restrict tile_ptr = vx;
    const struct htp_q8_compact_b128 * restrict y0 = (const struct htp_q8_compact_b128 *) vy;

#if __HVX_ARCH__ >= 79
    HVX_Vector v_sum_qf = Q6_V_vzero();
#else
    HVX_Vector v_sum_float = Q6_V_vzero();
#endif
    const HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);

    const uint32_t n_k_tiles = n / 32;
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (uint32_t kt = 0; kt < n_k_tiles; kt++) {
        const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + kt * 640);
        const struct htp_q8_compact_b128 * restrict b0 = y0 + (kt >> 2);
        const uint32_t sub = kt & 3u;

        HVX_Vector v_sum = accum_4bit_compact_32x1(vptr, (const int64_t *) (b0->q + sub * 32u), mask_h4);
        v_sum = Q6_Vw_vsub_VwVw(v_sum, Q6_V_vsplat_R(b0->sum_x8[sub]));

        const HVX_Vector v_da = Q6_Vh_vsplat_R((int32_t) b0->ds_f16[sub]);
        const HVX_Vector v_scale_comb = hvx_q4_0_scale_even_f32(Q6_Vh_vshuff_Vh(vptr[4]), v_da);
#if __HVX_ARCH__ >= 79
        v_sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_sum), v_scale_comb));
#else
        v_sum_float = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_sum), v_scale_comb), v_sum_float));
#endif
    }

#if __HVX_ARCH__ >= 79
    const HVX_Vector v_sum_float = Q6_Vsf_equals_Vqf32(v_sum_qf);
#endif
    if (sz) {
        hvx_vec_store_u(s, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float, hvx_vmemu(sz)));
    } else {
        hvx_vec_store_u(s, valid_rows * sizeof(float), v_sum_float);
    }
}

static void tiled_vec_dot_q4_0_32x2(const uint32_t n, float * restrict s0, float * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows, const float * restrict sz0, const float * restrict sz1) {
    const uint8_t * restrict tile_ptr = vx;
    const struct htp_q8_compact_b128 * restrict y0 = (const struct htp_q8_compact_b128 *) vy0;
    const struct htp_q8_compact_b128 * restrict y1 = (const struct htp_q8_compact_b128 *) vy1;

#if __HVX_ARCH__ >= 79
    HVX_Vector v_sum_qf_c0 = Q6_V_vzero();
    HVX_Vector v_sum_qf_c1 = Q6_V_vzero();
#else
    HVX_Vector v_sum_float_c0 = Q6_V_vzero();
    HVX_Vector v_sum_float_c1 = Q6_V_vzero();
#endif
    const HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);

    const uint32_t n_k_tiles = n / 32;
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (uint32_t kt = 0; kt < n_k_tiles; kt++) {
        const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + kt * 640);
        const struct htp_q8_compact_b128 * restrict b0 = y0 + (kt >> 2);
        const struct htp_q8_compact_b128 * restrict b1 = y1 + (kt >> 2);
        const uint32_t sub = kt & 3u;

        const HVX_VectorPair v_sums = accum_4bit_compact_32x2(
            vptr, (const int64_t *) (b0->q + sub * 32u), (const int64_t *) (b1->q + sub * 32u), mask_h4);
        const HVX_Vector v_s0 = Q6_Vw_vsub_VwVw(Q6_V_lo_W(v_sums), Q6_V_vsplat_R(b0->sum_x8[sub]));
        const HVX_Vector v_s1 = Q6_Vw_vsub_VwVw(Q6_V_hi_W(v_sums), Q6_V_vsplat_R(b1->sum_x8[sub]));

        const HVX_Vector v_sw_even = Q6_Vh_vshuff_Vh(vptr[4]);
        const HVX_Vector v_sc0 = hvx_q4_0_scale_even_f32(v_sw_even, Q6_Vh_vsplat_R((int32_t) b0->ds_f16[sub]));
        const HVX_Vector v_sc1 = hvx_q4_0_scale_even_f32(v_sw_even, Q6_Vh_vsplat_R((int32_t) b1->ds_f16[sub]));
#if __HVX_ARCH__ >= 79
        v_sum_qf_c0 = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf_c0, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_s0), v_sc0));
        v_sum_qf_c1 = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf_c1, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_s1), v_sc1));
#else
        v_sum_float_c0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_s0), v_sc0), v_sum_float_c0));
        v_sum_float_c1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_s1), v_sc1), v_sum_float_c1));
#endif
    }

#if __HVX_ARCH__ >= 79
    const HVX_Vector v_sum_float_c0 = Q6_Vsf_equals_Vqf32(v_sum_qf_c0);
    const HVX_Vector v_sum_float_c1 = Q6_Vsf_equals_Vqf32(v_sum_qf_c1);
#endif
    if (sz0) {
        hvx_vec_store_u(s0, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float_c0, hvx_vmemu(sz0)));
    } else {
        hvx_vec_store_u(s0, valid_rows * sizeof(float), v_sum_float_c0);
    }
    if (sz1) {
        hvx_vec_store_u(s1, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float_c1, hvx_vmemu(sz1)));
    } else {
        hvx_vec_store_u(s1, valid_rows * sizeof(float), v_sum_float_c1);
    }
}

static void tiled_vec_dot_q4_0_32x4(const uint32_t n,
        float * restrict s0, float * restrict s1, float * restrict s2, float * restrict s3,
        const void * restrict vx,
        const void * restrict vy0, const void * restrict vy1,
        const void * restrict vy2, const void * restrict vy3,
        uint32_t valid_rows,
        const float * restrict sz0, const float * restrict sz1,
        const float * restrict sz2, const float * restrict sz3) {
    const uint8_t * restrict tile_ptr = vx;
    const struct htp_q8_compact_b128 * restrict y0 = (const struct htp_q8_compact_b128 *) vy0;
    const struct htp_q8_compact_b128 * restrict y1 = (const struct htp_q8_compact_b128 *) vy1;
    const struct htp_q8_compact_b128 * restrict y2 = (const struct htp_q8_compact_b128 *) vy2;
    const struct htp_q8_compact_b128 * restrict y3 = (const struct htp_q8_compact_b128 *) vy3;

    // Loop-carried IEEE Vsf accumulators (immune to LLVM 21 Vqf32 stack-spill tag loss).
    HVX_Vector v_sum_float_c0 = Q6_V_vzero();
    HVX_Vector v_sum_float_c1 = Q6_V_vzero();
    HVX_Vector v_sum_float_c2 = Q6_V_vzero();
    HVX_Vector v_sum_float_c3 = Q6_V_vzero();
    const HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);

    const uint32_t n_k_tiles = n / 32;
    if (n_k_tiles > 0) {
        const HVX_Vector * restrict vptr0 = (const HVX_Vector *) tile_ptr;
        HVX_Vector p_s0, p_s1, p_s2, p_s3;
        accum_4bit_compact_32x4(vptr0,
            (const int64_t *) y0->q, (const int64_t *) y1->q,
            (const int64_t *) y2->q, (const int64_t *) y3->q,
            mask_h4, &p_s0, &p_s1, &p_s2, &p_s3);
        p_s0 = Q6_Vw_vsub_VwVw(p_s0, Q6_V_vsplat_R(y0->sum_x8[0]));
        p_s1 = Q6_Vw_vsub_VwVw(p_s1, Q6_V_vsplat_R(y1->sum_x8[0]));
        p_s2 = Q6_Vw_vsub_VwVw(p_s2, Q6_V_vsplat_R(y2->sum_x8[0]));
        p_s3 = Q6_Vw_vsub_VwVw(p_s3, Q6_V_vsplat_R(y3->sum_x8[0]));
        HVX_Vector p_sw = Q6_Vh_vshuff_Vh(vptr0[4]);
        uint32_t p_ds0 = y0->ds_f16[0], p_ds1 = y1->ds_f16[0];
        uint32_t p_ds2 = y2->ds_f16[0], p_ds3 = y3->ds_f16[0];

#if defined(__clang__)
        #pragma clang loop unroll(disable)
#endif
        for (uint32_t kt = 1; kt < n_k_tiles; kt++) {
            const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + kt * 640);
            const struct htp_q8_compact_b128 * restrict b0 = y0 + (kt >> 2);
            const struct htp_q8_compact_b128 * restrict b1 = y1 + (kt >> 2);
            const struct htp_q8_compact_b128 * restrict b2 = y2 + (kt >> 2);
            const struct htp_q8_compact_b128 * restrict b3 = y3 + (kt >> 2);
            const uint32_t sub = kt & 3u;

            v_sum_float_c0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(p_s0), hvx_q4_0_scale_even_f32(p_sw, Q6_Vh_vsplat_R((int32_t) p_ds0))), v_sum_float_c0));
            v_sum_float_c1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(p_s1), hvx_q4_0_scale_even_f32(p_sw, Q6_Vh_vsplat_R((int32_t) p_ds1))), v_sum_float_c1));
            v_sum_float_c2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(p_s2), hvx_q4_0_scale_even_f32(p_sw, Q6_Vh_vsplat_R((int32_t) p_ds2))), v_sum_float_c2));
            v_sum_float_c3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(p_s3), hvx_q4_0_scale_even_f32(p_sw, Q6_Vh_vsplat_R((int32_t) p_ds3))), v_sum_float_c3));

            accum_4bit_compact_32x4(vptr,
                (const int64_t *) (b0->q + sub * 32u), (const int64_t *) (b1->q + sub * 32u),
                (const int64_t *) (b2->q + sub * 32u), (const int64_t *) (b3->q + sub * 32u),
                mask_h4, &p_s0, &p_s1, &p_s2, &p_s3);
            p_s0 = Q6_Vw_vsub_VwVw(p_s0, Q6_V_vsplat_R(b0->sum_x8[sub]));
            p_s1 = Q6_Vw_vsub_VwVw(p_s1, Q6_V_vsplat_R(b1->sum_x8[sub]));
            p_s2 = Q6_Vw_vsub_VwVw(p_s2, Q6_V_vsplat_R(b2->sum_x8[sub]));
            p_s3 = Q6_Vw_vsub_VwVw(p_s3, Q6_V_vsplat_R(b3->sum_x8[sub]));
            p_sw = Q6_Vh_vshuff_Vh(vptr[4]);
            p_ds0 = b0->ds_f16[sub]; p_ds1 = b1->ds_f16[sub];
            p_ds2 = b2->ds_f16[sub]; p_ds3 = b3->ds_f16[sub];
        }

#if __HVX_ARCH__ < 79
        __asm__ volatile("" : "+v"(v_sum_float_c0), "+v"(v_sum_float_c1), "+v"(v_sum_float_c2), "+v"(v_sum_float_c3));
#endif
        v_sum_float_c0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(p_s0), hvx_q4_0_scale_even_f32(p_sw, Q6_Vh_vsplat_R((int32_t) p_ds0))), v_sum_float_c0));
        v_sum_float_c1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(p_s1), hvx_q4_0_scale_even_f32(p_sw, Q6_Vh_vsplat_R((int32_t) p_ds1))), v_sum_float_c1));
        v_sum_float_c2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(p_s2), hvx_q4_0_scale_even_f32(p_sw, Q6_Vh_vsplat_R((int32_t) p_ds2))), v_sum_float_c2));
        v_sum_float_c3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(p_s3), hvx_q4_0_scale_even_f32(p_sw, Q6_Vh_vsplat_R((int32_t) p_ds3))), v_sum_float_c3));
    }

    hvx_vec_store_4rows_f32(s0, s1, s2, s3,
                            v_sum_float_c0, v_sum_float_c1, v_sum_float_c2, v_sum_float_c3,
                            valid_rows, sz0, sz1, sz2, sz3);
}

// Q4_1 / Q4_K / Q5_K tiles store (scale[r], offset[r]) as interleaved fp16 pairs in vptr[4]
// (even halfwords = scale[0..31], odd halfwords = offset[0..31]). Multiplying directly against
// splatted fp16 a_scale and a_sum produces scale*a_scale in lo_W and offset*a_sum in hi_W in
// exact linear row order — zero vdeal(-2), zero vshuff, full Vqf32 accum.
static inline HVX_Vector hvx_q4_1_scale_accum_qf32(
        HVX_Vector v_acc_qf, HVX_Vector v_sum_i32, HVX_Vector v_scale_offset, uint32_t ds_f16) {
    // v_scale_offset packs interleaved (d_w, m_w) fp16 pairs; ds_f16 packs (s_a << 16) | d_a.
    // A single Wsf/Wqf32 vmpy computes both d_w*d_a (lo) and m_w*s_a (hi) in one HVX op.
    const HVX_Vector v_ds = Q6_V_vsplat_R((int32_t) ds_f16);
#if __HVX_ARCH__ >= 79
    const HVX_VectorPair p = Q6_Wsf_vmpy_VhfVhf(v_scale_offset, v_ds);
    const HVX_Vector v_dot_qf = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_sum_i32), Q6_V_lo_W(p));
    return Q6_Vqf32_vadd_Vqf32Vqf32(v_acc_qf, Q6_Vqf32_vadd_Vqf32Vsf(v_dot_qf, Q6_V_hi_W(p)));
#else
    const HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(v_scale_offset, v_ds);
    const HVX_Vector v_dot_qf = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_sum_i32), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p)));
    return Q6_Vqf32_vadd_Vqf32Vqf32(v_acc_qf, Q6_Vqf32_vadd_Vqf32Vqf32(v_dot_qf, Q6_V_hi_W(p)));
#endif
}

// IEEE-sf accumulator variant for high-register-pressure 32x4 loops:
// Keeping loop-carried accumulators in IEEE Vsf avoids hexagon-clang 21's
// Vqf32-spill miscompilation on v79/v81/v85, where a spilled/reloaded Vqf32
// register can be rewritten into V6_vadd_qf32_mix(..., reloaded.sf), interpreting
// negative qf32 mantissas as IEEE NaN.
static inline HVX_Vector hvx_q4_1_scale_accum_sf(
        HVX_Vector v_acc_sf, HVX_Vector v_sum_i32, HVX_Vector v_scale_offset, uint32_t ds_f16) {
    const HVX_Vector v_ds = Q6_V_vsplat_R((int32_t) ds_f16);
#if __HVX_ARCH__ >= 79
    const HVX_VectorPair p = Q6_Wsf_vmpy_VhfVhf(v_scale_offset, v_ds);
    const HVX_Vector v_dot_qf = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_sum_i32), Q6_V_lo_W(p));
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vadd_Vqf32Vsf(v_dot_qf, Q6_V_hi_W(p)), v_acc_sf));
#else
    const HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(v_scale_offset, v_ds);
    const HVX_Vector v_dot_qf = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_sum_i32), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p)));
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vadd_Vqf32Vqf32(v_dot_qf, Q6_V_hi_W(p)), v_acc_sf));
#endif
}

static void tiled_vec_dot_q4_1_32x1(const uint32_t n, float * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const float * restrict sz) {
    const uint8_t * restrict tile_ptr = vx;
    const struct htp_q8_compact_b128 * restrict y0 = (const struct htp_q8_compact_b128 *) vy;

    HVX_Vector v_sum_qf = Q6_V_vzero();
    const HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);

    const uint32_t n_k_tiles = n / 32;
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (uint32_t kt = 0; kt < n_k_tiles; kt++) {
        const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + kt * 640);
        const struct htp_q8_compact_b128 * restrict b0 = y0 + (kt >> 2);
        const uint32_t sub = kt & 3u;

        const HVX_Vector v_sum = accum_4bit_compact_32x1(vptr, (const int64_t *) (b0->q + sub * 32u), mask_h4);
        v_sum_qf = hvx_q4_1_scale_accum_qf32(v_sum_qf, v_sum, vptr[4], b0->ds_f16[sub]);
    }

    const HVX_Vector v_sum_float = Q6_Vsf_equals_Vqf32(v_sum_qf);
    if (sz) {
        hvx_vec_store_u(s, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float, hvx_vmemu(sz)));
    } else {
        hvx_vec_store_u(s, valid_rows * sizeof(float), v_sum_float);
    }
}

static void tiled_vec_dot_q4_1_32x2(const uint32_t n, float * restrict s0, float * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows, const float * restrict sz0, const float * restrict sz1) {
    const uint8_t * restrict tile_ptr = vx;
    const struct htp_q8_compact_b128 * restrict y0 = (const struct htp_q8_compact_b128 *) vy0;
    const struct htp_q8_compact_b128 * restrict y1 = (const struct htp_q8_compact_b128 *) vy1;

    HVX_Vector v_sum_qf_c0 = Q6_V_vzero();
    HVX_Vector v_sum_qf_c1 = Q6_V_vzero();
    const HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);

    const uint32_t n_k_tiles = n / 32;
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (uint32_t kt = 0; kt < n_k_tiles; kt++) {
        const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + kt * 640);
        const struct htp_q8_compact_b128 * restrict b0 = y0 + (kt >> 2);
        const struct htp_q8_compact_b128 * restrict b1 = y1 + (kt >> 2);
        const uint32_t sub = kt & 3u;

        const HVX_VectorPair v_sums = accum_4bit_compact_32x2(
            vptr, (const int64_t *) (b0->q + sub * 32u), (const int64_t *) (b1->q + sub * 32u), mask_h4);
        const HVX_Vector v_so = vptr[4];
        v_sum_qf_c0 = hvx_q4_1_scale_accum_qf32(v_sum_qf_c0, Q6_V_lo_W(v_sums), v_so, b0->ds_f16[sub]);
        v_sum_qf_c1 = hvx_q4_1_scale_accum_qf32(v_sum_qf_c1, Q6_V_hi_W(v_sums), v_so, b1->ds_f16[sub]);
    }

    const HVX_Vector v_sum_float_c0 = Q6_Vsf_equals_Vqf32(v_sum_qf_c0);
    const HVX_Vector v_sum_float_c1 = Q6_Vsf_equals_Vqf32(v_sum_qf_c1);
    if (sz0) {
        hvx_vec_store_u(s0, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float_c0, hvx_vmemu(sz0)));
    } else {
        hvx_vec_store_u(s0, valid_rows * sizeof(float), v_sum_float_c0);
    }
    if (sz1) {
        hvx_vec_store_u(s1, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float_c1, hvx_vmemu(sz1)));
    } else {
        hvx_vec_store_u(s1, valid_rows * sizeof(float), v_sum_float_c1);
    }
}

static void tiled_vec_dot_q4_1_32x4(const uint32_t n,
        float * restrict s0, float * restrict s1, float * restrict s2, float * restrict s3,
        const void * restrict vx,
        const void * restrict vy0, const void * restrict vy1,
        const void * restrict vy2, const void * restrict vy3,
        uint32_t valid_rows,
        const float * restrict sz0, const float * restrict sz1,
        const float * restrict sz2, const float * restrict sz3) {
    const uint8_t * restrict tile_ptr = vx;
    const struct htp_q8_compact_b128 * restrict y0 = (const struct htp_q8_compact_b128 *) vy0;
    const struct htp_q8_compact_b128 * restrict y1 = (const struct htp_q8_compact_b128 *) vy1;
    const struct htp_q8_compact_b128 * restrict y2 = (const struct htp_q8_compact_b128 *) vy2;
    const struct htp_q8_compact_b128 * restrict y3 = (const struct htp_q8_compact_b128 *) vy3;

    // Loop-carried IEEE Vsf accumulators (immune to LLVM 21 Vqf32 stack-spill tag loss).
    HVX_Vector v_sum_float_c0 = Q6_V_vzero();
    HVX_Vector v_sum_float_c1 = Q6_V_vzero();
    HVX_Vector v_sum_float_c2 = Q6_V_vzero();
    HVX_Vector v_sum_float_c3 = Q6_V_vzero();
    const HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);

    const uint32_t n_k_tiles = n / 32;
    if (n_k_tiles > 0) {
        const HVX_Vector * restrict vptr0 = (const HVX_Vector *) tile_ptr;
        HVX_Vector p_s0, p_s1, p_s2, p_s3;
        accum_4bit_compact_32x4(vptr0,
            (const int64_t *) y0->q, (const int64_t *) y1->q,
            (const int64_t *) y2->q, (const int64_t *) y3->q,
            mask_h4, &p_s0, &p_s1, &p_s2, &p_s3);
        HVX_Vector p_so = vptr0[4];
        uint32_t p_ds0 = y0->ds_f16[0], p_ds1 = y1->ds_f16[0];
        uint32_t p_ds2 = y2->ds_f16[0], p_ds3 = y3->ds_f16[0];

#if defined(__clang__)
        #pragma clang loop unroll(disable)
#endif
        for (uint32_t kt = 1; kt < n_k_tiles; kt++) {
            const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + kt * 640);
            const struct htp_q8_compact_b128 * restrict b0 = y0 + (kt >> 2);
            const struct htp_q8_compact_b128 * restrict b1 = y1 + (kt >> 2);
            const struct htp_q8_compact_b128 * restrict b2 = y2 + (kt >> 2);
            const struct htp_q8_compact_b128 * restrict b3 = y3 + (kt >> 2);
            const uint32_t sub = kt & 3u;

            v_sum_float_c0 = hvx_q4_1_scale_accum_sf(v_sum_float_c0, p_s0, p_so, p_ds0);
            v_sum_float_c1 = hvx_q4_1_scale_accum_sf(v_sum_float_c1, p_s1, p_so, p_ds1);
            v_sum_float_c2 = hvx_q4_1_scale_accum_sf(v_sum_float_c2, p_s2, p_so, p_ds2);
            v_sum_float_c3 = hvx_q4_1_scale_accum_sf(v_sum_float_c3, p_s3, p_so, p_ds3);

            accum_4bit_compact_32x4(vptr,
                (const int64_t *) (b0->q + sub * 32u), (const int64_t *) (b1->q + sub * 32u),
                (const int64_t *) (b2->q + sub * 32u), (const int64_t *) (b3->q + sub * 32u),
                mask_h4, &p_s0, &p_s1, &p_s2, &p_s3);
            p_so = vptr[4];
            p_ds0 = b0->ds_f16[sub]; p_ds1 = b1->ds_f16[sub];
            p_ds2 = b2->ds_f16[sub]; p_ds3 = b3->ds_f16[sub];
        }

#if __HVX_ARCH__ < 79
        __asm__ volatile("" : "+v"(v_sum_float_c0), "+v"(v_sum_float_c1), "+v"(v_sum_float_c2), "+v"(v_sum_float_c3));
#endif
        v_sum_float_c0 = hvx_q4_1_scale_accum_sf(v_sum_float_c0, p_s0, p_so, p_ds0);
        v_sum_float_c1 = hvx_q4_1_scale_accum_sf(v_sum_float_c1, p_s1, p_so, p_ds1);
        v_sum_float_c2 = hvx_q4_1_scale_accum_sf(v_sum_float_c2, p_s2, p_so, p_ds2);
        v_sum_float_c3 = hvx_q4_1_scale_accum_sf(v_sum_float_c3, p_s3, p_so, p_ds3);
    }

    hvx_vec_store_4rows_f32(s0, s1, s2, s3,
                            v_sum_float_c0, v_sum_float_c1, v_sum_float_c2, v_sum_float_c3,
                            valid_rows, sz0, sz1, sz2, sz3);
}

static void tiled_vec_dot_q8_0_32x1(const uint32_t n, float * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const float * restrict sz) {
    const uint8_t * restrict tile_ptr = vx;
    const struct htp_q8_compact_b128 * restrict y0 = (const struct htp_q8_compact_b128 *) vy;

#if __HVX_ARCH__ >= 79
    HVX_Vector v_sum_qf = Q6_V_vzero();
#else
    HVX_Vector v_sum_float = Q6_V_vzero();
#endif
    const HVX_Vector v_80 = Q6_Vb_vsplat_R(0x80);

    const uint32_t n_k_tiles = n / 32;
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (uint32_t kt = 0; kt < n_k_tiles; kt++) {
        const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + kt * 1152);
        const struct htp_q8_compact_b128 * restrict b0 = y0 + (kt >> 2);
        const uint32_t sub = kt & 3u;

        const HVX_Vector v_sum = accum_q8_0_compact_32x1(
            vptr, (const int64_t *) (b0->q + sub * 32u), b0->sum_x8[sub], v_80);
        const HVX_Vector v_scale_comb = hvx_q4_0_scale_even_f32(
            Q6_Vh_vshuff_Vh(vptr[8]), Q6_Vh_vsplat_R((int32_t) b0->ds_f16[sub]));
#if __HVX_ARCH__ >= 79
        v_sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_sum), v_scale_comb));
#else
        v_sum_float = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_sum), v_scale_comb), v_sum_float));
#endif
    }

#if __HVX_ARCH__ >= 79
    const HVX_Vector v_sum_float = Q6_Vsf_equals_Vqf32(v_sum_qf);
#endif
    if (sz) {
        hvx_vec_store_u(s, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float, hvx_vmemu(sz)));
    } else {
        hvx_vec_store_u(s, valid_rows * sizeof(float), v_sum_float);
    }
}

static void tiled_vec_dot_q8_0_32x2(const uint32_t n, float * restrict s0, float * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows, const float * restrict sz0, const float * restrict sz1) {
    const uint8_t * restrict tile_ptr = vx;
    const struct htp_q8_compact_b128 * restrict y0 = (const struct htp_q8_compact_b128 *) vy0;
    const struct htp_q8_compact_b128 * restrict y1 = (const struct htp_q8_compact_b128 *) vy1;

#if __HVX_ARCH__ >= 79
    HVX_Vector v_sum_qf_c0 = Q6_V_vzero();
    HVX_Vector v_sum_qf_c1 = Q6_V_vzero();
#else
    HVX_Vector v_sum_float_c0 = Q6_V_vzero();
    HVX_Vector v_sum_float_c1 = Q6_V_vzero();
#endif
    const HVX_Vector v_80 = Q6_Vb_vsplat_R(0x80);

    const uint32_t n_k_tiles = n / 32;
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (uint32_t kt = 0; kt < n_k_tiles; kt++) {
        const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + kt * 1152);
        const struct htp_q8_compact_b128 * restrict b0 = y0 + (kt >> 2);
        const struct htp_q8_compact_b128 * restrict b1 = y1 + (kt >> 2);
        const uint32_t sub = kt & 3u;

        const HVX_VectorPair v_sums = accum_q8_0_compact_32x2(
            vptr, (const int64_t *) (b0->q + sub * 32u), (const int64_t *) (b1->q + sub * 32u),
            b0->sum_x8[sub], b1->sum_x8[sub], v_80);
        const HVX_Vector v_sw_even = Q6_Vh_vshuff_Vh(vptr[8]);
        const HVX_Vector v_sc0 = hvx_q4_0_scale_even_f32(v_sw_even, Q6_Vh_vsplat_R((int32_t) b0->ds_f16[sub]));
        const HVX_Vector v_sc1 = hvx_q4_0_scale_even_f32(v_sw_even, Q6_Vh_vsplat_R((int32_t) b1->ds_f16[sub]));
#if __HVX_ARCH__ >= 79
        v_sum_qf_c0 = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf_c0,
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(v_sums)), v_sc0));
        v_sum_qf_c1 = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf_c1,
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(v_sums)), v_sc1));
#else
        v_sum_float_c0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(v_sums)), v_sc0), v_sum_float_c0));
        v_sum_float_c1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(v_sums)), v_sc1), v_sum_float_c1));
#endif
    }

#if __HVX_ARCH__ >= 79
    const HVX_Vector v_sum_float_c0 = Q6_Vsf_equals_Vqf32(v_sum_qf_c0);
    const HVX_Vector v_sum_float_c1 = Q6_Vsf_equals_Vqf32(v_sum_qf_c1);
#endif
    if (sz0) {
        hvx_vec_store_u(s0, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float_c0, hvx_vmemu(sz0)));
    } else {
        hvx_vec_store_u(s0, valid_rows * sizeof(float), v_sum_float_c0);
    }
    if (sz1) {
        hvx_vec_store_u(s1, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float_c1, hvx_vmemu(sz1)));
    } else {
        hvx_vec_store_u(s1, valid_rows * sizeof(float), v_sum_float_c1);
    }
}

static void tiled_vec_dot_q8_0_32x4(const uint32_t n,
        float * restrict s0, float * restrict s1, float * restrict s2, float * restrict s3,
        const void * restrict vx,
        const void * restrict vy0, const void * restrict vy1,
        const void * restrict vy2, const void * restrict vy3,
        uint32_t valid_rows,
        const float * restrict sz0, const float * restrict sz1,
        const float * restrict sz2, const float * restrict sz3) {
    const uint8_t * restrict tile_ptr = vx;
    const struct htp_q8_compact_b128 * restrict y0 = (const struct htp_q8_compact_b128 *) vy0;
    const struct htp_q8_compact_b128 * restrict y1 = (const struct htp_q8_compact_b128 *) vy1;
    const struct htp_q8_compact_b128 * restrict y2 = (const struct htp_q8_compact_b128 *) vy2;
    const struct htp_q8_compact_b128 * restrict y3 = (const struct htp_q8_compact_b128 *) vy3;

    // Loop-carried IEEE Vsf accumulators (immune to LLVM 21 Vqf32 stack-spill tag loss).
    HVX_Vector v_sum_float_c0 = Q6_V_vzero();
    HVX_Vector v_sum_float_c1 = Q6_V_vzero();
    HVX_Vector v_sum_float_c2 = Q6_V_vzero();
    HVX_Vector v_sum_float_c3 = Q6_V_vzero();
    const HVX_Vector v_80 = Q6_Vb_vsplat_R(0x80);

    const uint32_t n_k_tiles = n / 32;
    if (n_k_tiles > 0) {
        const HVX_Vector * restrict vptr0 = (const HVX_Vector *) tile_ptr;
        HVX_Vector v_sum_c0, v_sum_c1, v_sum_c2, v_sum_c3;
        accum_q8_0_compact_32x4(vptr0,
            (const int64_t *) y0->q, (const int64_t *) y1->q,
            (const int64_t *) y2->q, (const int64_t *) y3->q,
            y0->sum_x8[0], y1->sum_x8[0], y2->sum_x8[0], y3->sum_x8[0],
            v_80, &v_sum_c0, &v_sum_c1, &v_sum_c2, &v_sum_c3);
        HVX_Vector v_sf0 = Q6_Vsf_equals_Vw(v_sum_c0);
        HVX_Vector v_sf1 = Q6_Vsf_equals_Vw(v_sum_c1);
        HVX_Vector v_sf2 = Q6_Vsf_equals_Vw(v_sum_c2);
        HVX_Vector v_sf3 = Q6_Vsf_equals_Vw(v_sum_c3);
        HVX_Vector v_sw_even = Q6_Vh_vshuff_Vh(vptr0[8]);
        HVX_Vector v_sc0 = hvx_q4_0_scale_even_f32(v_sw_even, Q6_Vh_vsplat_R((int32_t) y0->ds_f16[0]));
        HVX_Vector v_sc1 = hvx_q4_0_scale_even_f32(v_sw_even, Q6_Vh_vsplat_R((int32_t) y1->ds_f16[0]));
        HVX_Vector v_sc2 = hvx_q4_0_scale_even_f32(v_sw_even, Q6_Vh_vsplat_R((int32_t) y2->ds_f16[0]));
        HVX_Vector v_sc3 = hvx_q4_0_scale_even_f32(v_sw_even, Q6_Vh_vsplat_R((int32_t) y3->ds_f16[0]));

#if defined(__clang__)
        #pragma clang loop unroll(disable)
#endif
        for (uint32_t kt = 1; kt < n_k_tiles; kt++) {
            const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + kt * 1152);
            const struct htp_q8_compact_b128 * restrict b0 = y0 + (kt >> 2);
            const struct htp_q8_compact_b128 * restrict b1 = y1 + (kt >> 2);
            const struct htp_q8_compact_b128 * restrict b2 = y2 + (kt >> 2);
            const struct htp_q8_compact_b128 * restrict b3 = y3 + (kt >> 2);
            const uint32_t sub = kt & 3u;

            v_sum_float_c0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_sf0, v_sc0), v_sum_float_c0));
            v_sum_float_c1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_sf1, v_sc1), v_sum_float_c1));
            v_sum_float_c2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_sf2, v_sc2), v_sum_float_c2));
            v_sum_float_c3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_sf3, v_sc3), v_sum_float_c3));

            accum_q8_0_compact_32x4(vptr,
                (const int64_t *) (b0->q + sub * 32u), (const int64_t *) (b1->q + sub * 32u),
                (const int64_t *) (b2->q + sub * 32u), (const int64_t *) (b3->q + sub * 32u),
                b0->sum_x8[sub], b1->sum_x8[sub], b2->sum_x8[sub], b3->sum_x8[sub],
                v_80, &v_sum_c0, &v_sum_c1, &v_sum_c2, &v_sum_c3);

            v_sf0 = Q6_Vsf_equals_Vw(v_sum_c0);
            v_sf1 = Q6_Vsf_equals_Vw(v_sum_c1);
            v_sf2 = Q6_Vsf_equals_Vw(v_sum_c2);
            v_sf3 = Q6_Vsf_equals_Vw(v_sum_c3);
            v_sw_even = Q6_Vh_vshuff_Vh(vptr[8]);
            v_sc0 = hvx_q4_0_scale_even_f32(v_sw_even, Q6_Vh_vsplat_R((int32_t) b0->ds_f16[sub]));
            v_sc1 = hvx_q4_0_scale_even_f32(v_sw_even, Q6_Vh_vsplat_R((int32_t) b1->ds_f16[sub]));
            v_sc2 = hvx_q4_0_scale_even_f32(v_sw_even, Q6_Vh_vsplat_R((int32_t) b2->ds_f16[sub]));
            v_sc3 = hvx_q4_0_scale_even_f32(v_sw_even, Q6_Vh_vsplat_R((int32_t) b3->ds_f16[sub]));
        }

#if __HVX_ARCH__ < 79
        // Preserve IEEE Vsf normalization across the loop-to-epilog boundary on v73/v75 so
        // clang does not fold Q6_Vsf_equals_Vqf32 + Q6_Vqf32_vadd_Vqf32Vsf into raw qf32+qf32.
        __asm__ volatile("" : "+v"(v_sum_float_c0), "+v"(v_sum_float_c1), "+v"(v_sum_float_c2), "+v"(v_sum_float_c3));
#endif
        v_sum_float_c0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_sf0, v_sc0), v_sum_float_c0));
        v_sum_float_c1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_sf1, v_sc1), v_sum_float_c1));
        v_sum_float_c2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_sf2, v_sc2), v_sum_float_c2));
        v_sum_float_c3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_sf3, v_sc3), v_sum_float_c3));
    }

    hvx_vec_store_4rows_f32(s0, s1, s2, s3,
                            v_sum_float_c0, v_sum_float_c1, v_sum_float_c2, v_sum_float_c3,
                            valid_rows, sz0, sz1, sz2, sz3);
}

static void tiled_vec_dot_q5_0_32x1(const uint32_t n, float * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const float * restrict sz) {
    const uint8_t * restrict tile_ptr = vx;
    const struct htp_q8_compact_b128 * restrict y0 = (const struct htp_q8_compact_b128 *) vy;

#if __HVX_ARCH__ >= 79
    HVX_Vector v_sum_qf = Q6_V_vzero();
#else
    HVX_Vector v_sum_float = Q6_V_vzero();
#endif
    const HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);

    const uint32_t n_k_tiles = n / 32;
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (uint32_t kt = 0; kt < n_k_tiles; kt++) {
        const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + kt * 768);
        const struct htp_q8_compact_b128 * restrict b0 = y0 + (kt >> 2);
        const uint32_t sub = kt & 3u;

        HVX_Vector v_sum = accum_5bit_compact_32x1(vptr, vptr[4], (const int64_t *) (b0->q + sub * 32u), mask_h4);
        v_sum = Q6_Vw_vsub_VwVw(v_sum, Q6_V_vsplat_R((int32_t) ((uint32_t) b0->sum_x8[sub] << 1)));

        const HVX_Vector v_da = Q6_Vh_vsplat_R((int32_t) b0->ds_f16[sub]);
        const HVX_Vector v_scale_comb = hvx_q4_0_scale_even_f32(Q6_Vh_vshuff_Vh(vptr[5]), v_da);
#if __HVX_ARCH__ >= 79
        v_sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_sum), v_scale_comb));
#else
        v_sum_float = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_sum), v_scale_comb), v_sum_float));
#endif
    }

#if __HVX_ARCH__ >= 79
    const HVX_Vector v_sum_float = Q6_Vsf_equals_Vqf32(v_sum_qf);
#endif
    if (sz) {
        hvx_vec_store_u(s, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float, hvx_vmemu(sz)));
    } else {
        hvx_vec_store_u(s, valid_rows * sizeof(float), v_sum_float);
    }
}

static void tiled_vec_dot_q5_0_32x2(const uint32_t n, float * restrict s0, float * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows, const float * restrict sz0, const float * restrict sz1) {
    const uint8_t * restrict tile_ptr = vx;
    const struct htp_q8_compact_b128 * restrict y0 = (const struct htp_q8_compact_b128 *) vy0;
    const struct htp_q8_compact_b128 * restrict y1 = (const struct htp_q8_compact_b128 *) vy1;

#if __HVX_ARCH__ >= 79
    HVX_Vector v_sum_qf_c0 = Q6_V_vzero();
    HVX_Vector v_sum_qf_c1 = Q6_V_vzero();
#else
    HVX_Vector v_sum_float_c0 = Q6_V_vzero();
    HVX_Vector v_sum_float_c1 = Q6_V_vzero();
#endif
    const HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);

    const uint32_t n_k_tiles = n / 32;
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (uint32_t kt = 0; kt < n_k_tiles; kt++) {
        const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + kt * 768);
        const struct htp_q8_compact_b128 * restrict b0 = y0 + (kt >> 2);
        const struct htp_q8_compact_b128 * restrict b1 = y1 + (kt >> 2);
        const uint32_t sub = kt & 3u;

        const HVX_VectorPair v_sums = accum_5bit_compact_32x2(
            vptr, vptr[4], (const int64_t *) (b0->q + sub * 32u), (const int64_t *) (b1->q + sub * 32u), mask_h4);
        const HVX_Vector v_s0 = Q6_Vw_vsub_VwVw(Q6_V_lo_W(v_sums), Q6_V_vsplat_R((int32_t) ((uint32_t) b0->sum_x8[sub] << 1)));
        const HVX_Vector v_s1 = Q6_Vw_vsub_VwVw(Q6_V_hi_W(v_sums), Q6_V_vsplat_R((int32_t) ((uint32_t) b1->sum_x8[sub] << 1)));

        const HVX_Vector v_sw_even = Q6_Vh_vshuff_Vh(vptr[5]);
        const HVX_Vector v_sc0 = hvx_q4_0_scale_even_f32(v_sw_even, Q6_Vh_vsplat_R((int32_t) b0->ds_f16[sub]));
        const HVX_Vector v_sc1 = hvx_q4_0_scale_even_f32(v_sw_even, Q6_Vh_vsplat_R((int32_t) b1->ds_f16[sub]));
#if __HVX_ARCH__ >= 79
        v_sum_qf_c0 = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf_c0, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_s0), v_sc0));
        v_sum_qf_c1 = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf_c1, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_s1), v_sc1));
#else
        v_sum_float_c0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_s0), v_sc0), v_sum_float_c0));
        v_sum_float_c1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_s1), v_sc1), v_sum_float_c1));
#endif
    }

#if __HVX_ARCH__ >= 79
    const HVX_Vector v_sum_float_c0 = Q6_Vsf_equals_Vqf32(v_sum_qf_c0);
    const HVX_Vector v_sum_float_c1 = Q6_Vsf_equals_Vqf32(v_sum_qf_c1);
#endif
    if (sz0) {
        hvx_vec_store_u(s0, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float_c0, hvx_vmemu(sz0)));
    } else {
        hvx_vec_store_u(s0, valid_rows * sizeof(float), v_sum_float_c0);
    }
    if (sz1) {
        hvx_vec_store_u(s1, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float_c1, hvx_vmemu(sz1)));
    } else {
        hvx_vec_store_u(s1, valid_rows * sizeof(float), v_sum_float_c1);
    }
}

static void tiled_vec_dot_q5_0_32x4(const uint32_t n,
        float * restrict s0, float * restrict s1, float * restrict s2, float * restrict s3,
        const void * restrict vx,
        const void * restrict vy0, const void * restrict vy1,
        const void * restrict vy2, const void * restrict vy3,
        uint32_t valid_rows,
        const float * restrict sz0, const float * restrict sz1,
        const float * restrict sz2, const float * restrict sz3) {
    const uint8_t * restrict tile_ptr = vx;
    const struct htp_q8_compact_b128 * restrict y0 = (const struct htp_q8_compact_b128 *) vy0;
    const struct htp_q8_compact_b128 * restrict y1 = (const struct htp_q8_compact_b128 *) vy1;
    const struct htp_q8_compact_b128 * restrict y2 = (const struct htp_q8_compact_b128 *) vy2;
    const struct htp_q8_compact_b128 * restrict y3 = (const struct htp_q8_compact_b128 *) vy3;

    // Loop-carried IEEE Vsf accumulators (immune to LLVM 21 Vqf32 stack-spill tag loss).
    HVX_Vector v_sum_float_c0 = Q6_V_vzero();
    HVX_Vector v_sum_float_c1 = Q6_V_vzero();
    HVX_Vector v_sum_float_c2 = Q6_V_vzero();
    HVX_Vector v_sum_float_c3 = Q6_V_vzero();
    const HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);

    const uint32_t n_k_tiles = n / 32;
#if __HVX_ARCH__ >= 79
    if (n_k_tiles > 0) {
        const HVX_Vector * restrict vptr0 = (const HVX_Vector *) tile_ptr;
        HVX_Vector p_s0, p_s1, p_s2, p_s3;
        accum_5bit_compact_32x4(vptr0, vptr0[4],
            (const int64_t *) y0->q, (const int64_t *) y1->q,
            (const int64_t *) y2->q, (const int64_t *) y3->q,
            mask_h4, &p_s0, &p_s1, &p_s2, &p_s3);
        p_s0 = Q6_Vw_vsub_VwVw(p_s0, Q6_V_vsplat_R((int32_t) ((uint32_t) y0->sum_x8[0] << 1)));
        p_s1 = Q6_Vw_vsub_VwVw(p_s1, Q6_V_vsplat_R((int32_t) ((uint32_t) y1->sum_x8[0] << 1)));
        p_s2 = Q6_Vw_vsub_VwVw(p_s2, Q6_V_vsplat_R((int32_t) ((uint32_t) y2->sum_x8[0] << 1)));
        p_s3 = Q6_Vw_vsub_VwVw(p_s3, Q6_V_vsplat_R((int32_t) ((uint32_t) y3->sum_x8[0] << 1)));
        HVX_Vector p_sw = Q6_Vh_vshuff_Vh(vptr0[5]);
        uint32_t p_ds0 = y0->ds_f16[0], p_ds1 = y1->ds_f16[0];
        uint32_t p_ds2 = y2->ds_f16[0], p_ds3 = y3->ds_f16[0];

#if defined(__clang__)
        #pragma clang loop unroll(disable)
#endif
        for (uint32_t kt = 1; kt < n_k_tiles; kt++) {
            const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + kt * 768);
            const struct htp_q8_compact_b128 * restrict b0 = y0 + (kt >> 2);
            const struct htp_q8_compact_b128 * restrict b1 = y1 + (kt >> 2);
            const struct htp_q8_compact_b128 * restrict b2 = y2 + (kt >> 2);
            const struct htp_q8_compact_b128 * restrict b3 = y3 + (kt >> 2);
            const uint32_t sub = kt & 3u;

            v_sum_float_c0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(p_s0), hvx_q4_0_scale_even_f32(p_sw, Q6_Vh_vsplat_R((int32_t) p_ds0))), v_sum_float_c0));
            v_sum_float_c1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(p_s1), hvx_q4_0_scale_even_f32(p_sw, Q6_Vh_vsplat_R((int32_t) p_ds1))), v_sum_float_c1));
            v_sum_float_c2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(p_s2), hvx_q4_0_scale_even_f32(p_sw, Q6_Vh_vsplat_R((int32_t) p_ds2))), v_sum_float_c2));
            v_sum_float_c3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(p_s3), hvx_q4_0_scale_even_f32(p_sw, Q6_Vh_vsplat_R((int32_t) p_ds3))), v_sum_float_c3));

            accum_5bit_compact_32x4(vptr, vptr[4],
                (const int64_t *) (b0->q + sub * 32u), (const int64_t *) (b1->q + sub * 32u),
                (const int64_t *) (b2->q + sub * 32u), (const int64_t *) (b3->q + sub * 32u),
                mask_h4, &p_s0, &p_s1, &p_s2, &p_s3);
            p_s0 = Q6_Vw_vsub_VwVw(p_s0, Q6_V_vsplat_R((int32_t) ((uint32_t) b0->sum_x8[sub] << 1)));
            p_s1 = Q6_Vw_vsub_VwVw(p_s1, Q6_V_vsplat_R((int32_t) ((uint32_t) b1->sum_x8[sub] << 1)));
            p_s2 = Q6_Vw_vsub_VwVw(p_s2, Q6_V_vsplat_R((int32_t) ((uint32_t) b2->sum_x8[sub] << 1)));
            p_s3 = Q6_Vw_vsub_VwVw(p_s3, Q6_V_vsplat_R((int32_t) ((uint32_t) b3->sum_x8[sub] << 1)));
            p_sw = Q6_Vh_vshuff_Vh(vptr[5]);
            p_ds0 = b0->ds_f16[sub]; p_ds1 = b1->ds_f16[sub];
            p_ds2 = b2->ds_f16[sub]; p_ds3 = b3->ds_f16[sub];
        }

        v_sum_float_c0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(p_s0), hvx_q4_0_scale_even_f32(p_sw, Q6_Vh_vsplat_R((int32_t) p_ds0))), v_sum_float_c0));
        v_sum_float_c1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(p_s1), hvx_q4_0_scale_even_f32(p_sw, Q6_Vh_vsplat_R((int32_t) p_ds1))), v_sum_float_c1));
        v_sum_float_c2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(p_s2), hvx_q4_0_scale_even_f32(p_sw, Q6_Vh_vsplat_R((int32_t) p_ds2))), v_sum_float_c2));
        v_sum_float_c3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(p_s3), hvx_q4_0_scale_even_f32(p_sw, Q6_Vh_vsplat_R((int32_t) p_ds3))), v_sum_float_c3));
    }
#else
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (uint32_t kt = 0; kt < n_k_tiles; kt++) {
        const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + kt * 768);
        const struct htp_q8_compact_b128 * restrict b0 = y0 + (kt >> 2);
        const struct htp_q8_compact_b128 * restrict b1 = y1 + (kt >> 2);
        const struct htp_q8_compact_b128 * restrict b2 = y2 + (kt >> 2);
        const struct htp_q8_compact_b128 * restrict b3 = y3 + (kt >> 2);
        const uint32_t sub = kt & 3u;

        HVX_Vector v_s0, v_s1, v_s2, v_s3;
        accum_5bit_compact_32x4(vptr, vptr[4],
            (const int64_t *) (b0->q + sub * 32u), (const int64_t *) (b1->q + sub * 32u),
            (const int64_t *) (b2->q + sub * 32u), (const int64_t *) (b3->q + sub * 32u),
            mask_h4, &v_s0, &v_s1, &v_s2, &v_s3);
        v_s0 = Q6_Vw_vsub_VwVw(v_s0, Q6_V_vsplat_R((int32_t) ((uint32_t) b0->sum_x8[sub] << 1)));
        v_s1 = Q6_Vw_vsub_VwVw(v_s1, Q6_V_vsplat_R((int32_t) ((uint32_t) b1->sum_x8[sub] << 1)));
        v_s2 = Q6_Vw_vsub_VwVw(v_s2, Q6_V_vsplat_R((int32_t) ((uint32_t) b2->sum_x8[sub] << 1)));
        v_s3 = Q6_Vw_vsub_VwVw(v_s3, Q6_V_vsplat_R((int32_t) ((uint32_t) b3->sum_x8[sub] << 1)));

        const HVX_Vector v_sw = Q6_Vh_vshuff_Vh(vptr[5]);
        v_sum_float_c0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_s0), hvx_q4_0_scale_even_f32(v_sw, Q6_Vh_vsplat_R((int32_t) b0->ds_f16[sub]))), v_sum_float_c0));
        v_sum_float_c1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_s1), hvx_q4_0_scale_even_f32(v_sw, Q6_Vh_vsplat_R((int32_t) b1->ds_f16[sub]))), v_sum_float_c1));
        v_sum_float_c2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_s2), hvx_q4_0_scale_even_f32(v_sw, Q6_Vh_vsplat_R((int32_t) b2->ds_f16[sub]))), v_sum_float_c2));
        v_sum_float_c3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_s3), hvx_q4_0_scale_even_f32(v_sw, Q6_Vh_vsplat_R((int32_t) b3->ds_f16[sub]))), v_sum_float_c3));
    }
#endif

    hvx_vec_store_4rows_f32(s0, s1, s2, s3,
                            v_sum_float_c0, v_sum_float_c1, v_sum_float_c2, v_sum_float_c3,
                            valid_rows, sz0, sz1, sz2, sz3);
}

static void tiled_vec_dot_q5_k_32x1(const uint32_t n, float * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const float * restrict sz) {
    const uint8_t * restrict tile_ptr = vx;
    const struct htp_q8_compact_b128 * restrict y0 = (const struct htp_q8_compact_b128 *) vy;

    HVX_Vector v_sum_qf = Q6_V_vzero();
    const HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);

    const uint32_t n_k_tiles = n / 32;
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (uint32_t kt = 0; kt < n_k_tiles; kt++) {
        const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + kt * 768);
        const struct htp_q8_compact_b128 * restrict b0 = y0 + (kt >> 2);
        const uint32_t sub = kt & 3u;

        const HVX_Vector v_sum = accum_5bit_compact_32x1(vptr, vptr[5], (const int64_t *) (b0->q + sub * 32u), mask_h4);
        v_sum_qf = hvx_q4_1_scale_accum_qf32(v_sum_qf, v_sum, vptr[4], b0->ds_f16[sub]);
    }

    const HVX_Vector v_sum_float = Q6_Vsf_equals_Vqf32(v_sum_qf);
    if (sz) {
        hvx_vec_store_u(s, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float, hvx_vmemu(sz)));
    } else {
        hvx_vec_store_u(s, valid_rows * sizeof(float), v_sum_float);
    }
}

static void tiled_vec_dot_q5_k_32x2(const uint32_t n, float * restrict s0, float * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows, const float * restrict sz0, const float * restrict sz1) {
    const uint8_t * restrict tile_ptr = vx;
    const struct htp_q8_compact_b128 * restrict y0 = (const struct htp_q8_compact_b128 *) vy0;
    const struct htp_q8_compact_b128 * restrict y1 = (const struct htp_q8_compact_b128 *) vy1;

    HVX_Vector v_sum_qf_c0 = Q6_V_vzero();
    HVX_Vector v_sum_qf_c1 = Q6_V_vzero();
    const HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);

    const uint32_t n_k_tiles = n / 32;
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (uint32_t kt = 0; kt < n_k_tiles; kt++) {
        const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + kt * 768);
        const struct htp_q8_compact_b128 * restrict b0 = y0 + (kt >> 2);
        const struct htp_q8_compact_b128 * restrict b1 = y1 + (kt >> 2);
        const uint32_t sub = kt & 3u;

        const HVX_VectorPair v_sums = accum_5bit_compact_32x2(
            vptr, vptr[5], (const int64_t *) (b0->q + sub * 32u), (const int64_t *) (b1->q + sub * 32u), mask_h4);
        const HVX_Vector v_so = vptr[4];
        v_sum_qf_c0 = hvx_q4_1_scale_accum_qf32(v_sum_qf_c0, Q6_V_lo_W(v_sums), v_so, b0->ds_f16[sub]);
        v_sum_qf_c1 = hvx_q4_1_scale_accum_qf32(v_sum_qf_c1, Q6_V_hi_W(v_sums), v_so, b1->ds_f16[sub]);
    }

    const HVX_Vector v_sum_float_c0 = Q6_Vsf_equals_Vqf32(v_sum_qf_c0);
    const HVX_Vector v_sum_float_c1 = Q6_Vsf_equals_Vqf32(v_sum_qf_c1);
    if (sz0) {
        hvx_vec_store_u(s0, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float_c0, hvx_vmemu(sz0)));
    } else {
        hvx_vec_store_u(s0, valid_rows * sizeof(float), v_sum_float_c0);
    }
    if (sz1) {
        hvx_vec_store_u(s1, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float_c1, hvx_vmemu(sz1)));
    } else {
        hvx_vec_store_u(s1, valid_rows * sizeof(float), v_sum_float_c1);
    }
}

static void tiled_vec_dot_q5_k_32x4(const uint32_t n,
        float * restrict s0, float * restrict s1, float * restrict s2, float * restrict s3,
        const void * restrict vx,
        const void * restrict vy0, const void * restrict vy1,
        const void * restrict vy2, const void * restrict vy3,
        uint32_t valid_rows,
        const float * restrict sz0, const float * restrict sz1,
        const float * restrict sz2, const float * restrict sz3) {
    const uint8_t * restrict tile_ptr = vx;
    const struct htp_q8_compact_b128 * restrict y0 = (const struct htp_q8_compact_b128 *) vy0;
    const struct htp_q8_compact_b128 * restrict y1 = (const struct htp_q8_compact_b128 *) vy1;
    const struct htp_q8_compact_b128 * restrict y2 = (const struct htp_q8_compact_b128 *) vy2;
    const struct htp_q8_compact_b128 * restrict y3 = (const struct htp_q8_compact_b128 *) vy3;

    // Loop-carried IEEE Vsf accumulators (immune to LLVM 21 Vqf32 stack-spill tag loss).
    HVX_Vector v_sum_float_c0 = Q6_V_vzero();
    HVX_Vector v_sum_float_c1 = Q6_V_vzero();
    HVX_Vector v_sum_float_c2 = Q6_V_vzero();
    HVX_Vector v_sum_float_c3 = Q6_V_vzero();
    const HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);

    const uint32_t n_k_tiles = n / 32;
#if __HVX_ARCH__ >= 79
    if (n_k_tiles > 0) {
        const HVX_Vector * restrict vptr0 = (const HVX_Vector *) tile_ptr;
        HVX_Vector p_s0, p_s1, p_s2, p_s3;
        accum_5bit_compact_32x4(vptr0, vptr0[5],
            (const int64_t *) y0->q, (const int64_t *) y1->q,
            (const int64_t *) y2->q, (const int64_t *) y3->q,
            mask_h4, &p_s0, &p_s1, &p_s2, &p_s3);
        HVX_Vector p_so = vptr0[4];
        uint32_t p_ds0 = y0->ds_f16[0], p_ds1 = y1->ds_f16[0];
        uint32_t p_ds2 = y2->ds_f16[0], p_ds3 = y3->ds_f16[0];

#if defined(__clang__)
        #pragma clang loop unroll(disable)
#endif
        for (uint32_t kt = 1; kt < n_k_tiles; kt++) {
            const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + kt * 768);
            const struct htp_q8_compact_b128 * restrict b0 = y0 + (kt >> 2);
            const struct htp_q8_compact_b128 * restrict b1 = y1 + (kt >> 2);
            const struct htp_q8_compact_b128 * restrict b2 = y2 + (kt >> 2);
            const struct htp_q8_compact_b128 * restrict b3 = y3 + (kt >> 2);
            const uint32_t sub = kt & 3u;

            v_sum_float_c0 = hvx_q4_1_scale_accum_sf(v_sum_float_c0, p_s0, p_so, p_ds0);
            v_sum_float_c1 = hvx_q4_1_scale_accum_sf(v_sum_float_c1, p_s1, p_so, p_ds1);
            v_sum_float_c2 = hvx_q4_1_scale_accum_sf(v_sum_float_c2, p_s2, p_so, p_ds2);
            v_sum_float_c3 = hvx_q4_1_scale_accum_sf(v_sum_float_c3, p_s3, p_so, p_ds3);

            accum_5bit_compact_32x4(vptr, vptr[5],
                (const int64_t *) (b0->q + sub * 32u), (const int64_t *) (b1->q + sub * 32u),
                (const int64_t *) (b2->q + sub * 32u), (const int64_t *) (b3->q + sub * 32u),
                mask_h4, &p_s0, &p_s1, &p_s2, &p_s3);
            p_so = vptr[4];
            p_ds0 = b0->ds_f16[sub]; p_ds1 = b1->ds_f16[sub];
            p_ds2 = b2->ds_f16[sub]; p_ds3 = b3->ds_f16[sub];
        }

        v_sum_float_c0 = hvx_q4_1_scale_accum_sf(v_sum_float_c0, p_s0, p_so, p_ds0);
        v_sum_float_c1 = hvx_q4_1_scale_accum_sf(v_sum_float_c1, p_s1, p_so, p_ds1);
        v_sum_float_c2 = hvx_q4_1_scale_accum_sf(v_sum_float_c2, p_s2, p_so, p_ds2);
        v_sum_float_c3 = hvx_q4_1_scale_accum_sf(v_sum_float_c3, p_s3, p_so, p_ds3);
    }
#else
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (uint32_t kt = 0; kt < n_k_tiles; kt++) {
        const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + kt * 768);
        const struct htp_q8_compact_b128 * restrict b0 = y0 + (kt >> 2);
        const struct htp_q8_compact_b128 * restrict b1 = y1 + (kt >> 2);
        const struct htp_q8_compact_b128 * restrict b2 = y2 + (kt >> 2);
        const struct htp_q8_compact_b128 * restrict b3 = y3 + (kt >> 2);
        const uint32_t sub = kt & 3u;

        HVX_Vector v_sum_c0, v_sum_c1, v_sum_c2, v_sum_c3;
        accum_5bit_compact_32x4(vptr, vptr[5],
            (const int64_t *) (b0->q + sub * 32u), (const int64_t *) (b1->q + sub * 32u),
            (const int64_t *) (b2->q + sub * 32u), (const int64_t *) (b3->q + sub * 32u),
            mask_h4, &v_sum_c0, &v_sum_c1, &v_sum_c2, &v_sum_c3);

        const HVX_Vector v_so = vptr[4];
        v_sum_float_c0 = hvx_q4_1_scale_accum_sf(v_sum_float_c0, v_sum_c0, v_so, b0->ds_f16[sub]);
        v_sum_float_c1 = hvx_q4_1_scale_accum_sf(v_sum_float_c1, v_sum_c1, v_so, b1->ds_f16[sub]);
        v_sum_float_c2 = hvx_q4_1_scale_accum_sf(v_sum_float_c2, v_sum_c2, v_so, b2->ds_f16[sub]);
        v_sum_float_c3 = hvx_q4_1_scale_accum_sf(v_sum_float_c3, v_sum_c3, v_so, b3->ds_f16[sub]);
    }
#endif

    hvx_vec_store_4rows_f32(s0, s1, s2, s3,
                            v_sum_float_c0, v_sum_float_c1, v_sum_float_c2, v_sum_float_c3,
                            valid_rows, sz0, sz1, sz2, sz3);
}

static void tiled_vec_dot_q6_k_32x1(const uint32_t n, float * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const float * restrict sz) {
    const uint8_t * restrict tile_ptr = vx;
    const struct htp_q8_compact_b128 * restrict y0 = (const struct htp_q8_compact_b128 *) vy;

    HVX_Vector v_sum_qf = Q6_V_vzero();
    const HVX_Vector mask_0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector mask_30 = Q6_Vb_vsplat_R(0x30);

    const uint32_t n_k_tiles = n / 32;
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (uint32_t kt = 0; kt < n_k_tiles; kt++) {
        const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + kt * 896);
        const struct htp_q8_compact_b128 * restrict b0 = y0 + (kt >> 2);
        const uint32_t sub = kt & 3u;

        const HVX_VectorPair v_sums = accum_q6_k_compact_32x1(
            vptr, (const int64_t *) (b0->q + sub * 32u), b0->sum_lo16[sub], b0->sum_hi16[sub], mask_0f, mask_30);
        const HVX_Vector v_sw_shuff = Q6_Vh_vshuff_Vh(vptr[6]);
        v_sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf,
            scale_q6_k_qf32(Q6_V_lo_W(v_sums), Q6_V_hi_W(v_sums), v_sw_shuff,
                            Q6_Vh_vsplat_R((int32_t) b0->ds_f16[sub])));
    }

    const HVX_Vector v_sum_float = Q6_Vsf_equals_Vqf32(v_sum_qf);
    if (sz) {
        hvx_vec_store_u(s, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float, hvx_vmemu(sz)));
    } else {
        hvx_vec_store_u(s, valid_rows * sizeof(float), v_sum_float);
    }
}

static void tiled_vec_dot_q6_k_32x2(const uint32_t n, float * restrict s0, float * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows, const float * restrict sz0, const float * restrict sz1) {
    const uint8_t * restrict tile_ptr = vx;
    const struct htp_q8_compact_b128 * restrict y0 = (const struct htp_q8_compact_b128 *) vy0;
    const struct htp_q8_compact_b128 * restrict y1 = (const struct htp_q8_compact_b128 *) vy1;

    HVX_Vector v_sum_qf_c0 = Q6_V_vzero();
    HVX_Vector v_sum_qf_c1 = Q6_V_vzero();
    const HVX_Vector mask_0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector mask_30 = Q6_Vb_vsplat_R(0x30);

    const uint32_t n_k_tiles = n / 32;
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (uint32_t kt = 0; kt < n_k_tiles; kt++) {
        const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + kt * 896);
        const struct htp_q8_compact_b128 * restrict b0 = y0 + (kt >> 2);
        const struct htp_q8_compact_b128 * restrict b1 = y1 + (kt >> 2);
        const uint32_t sub = kt & 3u;

        HVX_VectorPair v_sums0, v_sums1;
        accum_q6_k_compact_32x2(vptr,
            (const int64_t *) (b0->q + sub * 32u), (const int64_t *) (b1->q + sub * 32u),
            b0->sum_lo16[sub], b0->sum_hi16[sub], b1->sum_lo16[sub], b1->sum_hi16[sub],
            mask_0f, mask_30, &v_sums0, &v_sums1);

        const HVX_Vector v_sw_shuff = Q6_Vh_vshuff_Vh(vptr[6]);
        v_sum_qf_c0 = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf_c0,
            scale_q6_k_qf32(Q6_V_lo_W(v_sums0), Q6_V_hi_W(v_sums0), v_sw_shuff,
                            Q6_Vh_vsplat_R((int32_t) b0->ds_f16[sub])));
        v_sum_qf_c1 = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf_c1,
            scale_q6_k_qf32(Q6_V_lo_W(v_sums1), Q6_V_hi_W(v_sums1), v_sw_shuff,
                            Q6_Vh_vsplat_R((int32_t) b1->ds_f16[sub])));
    }

    const HVX_Vector v_sum_float_c0 = Q6_Vsf_equals_Vqf32(v_sum_qf_c0);
    const HVX_Vector v_sum_float_c1 = Q6_Vsf_equals_Vqf32(v_sum_qf_c1);
    if (sz0) {
        hvx_vec_store_u(s0, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float_c0, hvx_vmemu(sz0)));
    } else {
        hvx_vec_store_u(s0, valid_rows * sizeof(float), v_sum_float_c0);
    }
    if (sz1) {
        hvx_vec_store_u(s1, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float_c1, hvx_vmemu(sz1)));
    } else {
        hvx_vec_store_u(s1, valid_rows * sizeof(float), v_sum_float_c1);
    }
}

static void tiled_vec_dot_q6_k_32x4(
        const uint32_t n,
        float * restrict s0, float * restrict s1, float * restrict s2, float * restrict s3,
        const void * restrict vx,
        const void * restrict vy0, const void * restrict vy1,
        const void * restrict vy2, const void * restrict vy3,
        uint32_t valid_rows,
        const float * restrict sz0, const float * restrict sz1,
        const float * restrict sz2, const float * restrict sz3) {
    const uint8_t * restrict tile_ptr = vx;
    const struct htp_q8_compact_b128 * restrict y0 = (const struct htp_q8_compact_b128 *) vy0;
    const struct htp_q8_compact_b128 * restrict y1 = (const struct htp_q8_compact_b128 *) vy1;
    const struct htp_q8_compact_b128 * restrict y2 = (const struct htp_q8_compact_b128 *) vy2;
    const struct htp_q8_compact_b128 * restrict y3 = (const struct htp_q8_compact_b128 *) vy3;

    // Loop-carried IEEE Vsf accumulators (immune to LLVM 21 Vqf32 stack-spill tag loss).
    HVX_Vector v_sum_float_c0 = Q6_V_vzero();
    HVX_Vector v_sum_float_c1 = Q6_V_vzero();
    HVX_Vector v_sum_float_c2 = Q6_V_vzero();
    HVX_Vector v_sum_float_c3 = Q6_V_vzero();
    const HVX_Vector mask_0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector mask_30 = Q6_Vb_vsplat_R(0x30);

    const uint32_t n_k_tiles = n / 32;
#if __HVX_ARCH__ >= 79
    if (n_k_tiles > 0) {
        const HVX_Vector * restrict vptr0 = (const HVX_Vector *) tile_ptr;
        const int64_t * restrict q0_0 = (const int64_t *) y0->q;
        const int64_t * restrict q1_0 = (const int64_t *) y1->q;
        const int64_t * restrict q2_0 = (const int64_t *) y2->q;
        const int64_t * restrict q3_0 = (const int64_t *) y3->q;
        HVX_Vector v_lo0, v_lo1, v_lo2, p_lo3;
        accum_q6_k_half_compact_32x4(vptr0[0], vptr0[1], vptr0[4], mask_0f, mask_30,
            q0_0, q1_0, q2_0, q3_0,
            y0->sum_lo16[0], y1->sum_lo16[0], y2->sum_lo16[0], y3->sum_lo16[0],
            &v_lo0, &v_lo1, &v_lo2, &p_lo3);
        HVX_Vector v_hi0, v_hi1, v_hi2, p_hi3;
        accum_q6_k_half_compact_32x4(vptr0[2], vptr0[3], vptr0[5], mask_0f, mask_30,
            q0_0 + 2, q1_0 + 2, q2_0 + 2, q3_0 + 2,
            y0->sum_hi16[0], y1->sum_hi16[0], y2->sum_hi16[0], y3->sum_hi16[0],
            &v_hi0, &v_hi1, &v_hi2, &p_hi3);
        const HVX_Vector v_sw0 = Q6_Vh_vshuff_Vh(vptr0[6]);
        v_sum_float_c0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            scale_q6_k_qf32(v_lo0, v_hi0, v_sw0, Q6_Vh_vsplat_R((int32_t) y0->ds_f16[0])), v_sum_float_c0));
        v_sum_float_c1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            scale_q6_k_qf32(v_lo1, v_hi1, v_sw0, Q6_Vh_vsplat_R((int32_t) y1->ds_f16[0])), v_sum_float_c1));
        v_sum_float_c2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            scale_q6_k_qf32(v_lo2, v_hi2, v_sw0, Q6_Vh_vsplat_R((int32_t) y2->ds_f16[0])), v_sum_float_c2));
        uint32_t p_ds3 = y3->ds_f16[0];

#if defined(__clang__)
        #pragma clang loop unroll(disable)
#endif
        for (uint32_t kt = 1; kt < n_k_tiles; kt++) {
            const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + kt * 896);
            const struct htp_q8_compact_b128 * restrict b0 = y0 + (kt >> 2);
            const struct htp_q8_compact_b128 * restrict b1 = y1 + (kt >> 2);
            const struct htp_q8_compact_b128 * restrict b2 = y2 + (kt >> 2);
            const struct htp_q8_compact_b128 * restrict b3 = y3 + (kt >> 2);
            const uint32_t sub = kt & 3u;
            const int64_t * restrict q0 = (const int64_t *) (b0->q + sub * 32u);
            const int64_t * restrict q1 = (const int64_t *) (b1->q + sub * 32u);
            const int64_t * restrict q2 = (const int64_t *) (b2->q + sub * 32u);
            const int64_t * restrict q3 = (const int64_t *) (b3->q + sub * 32u);

            const HVX_Vector p_sw = Q6_Vh_vshuff_Vh(vptr[-1]);
            v_sum_float_c3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                scale_q6_k_qf32(p_lo3, p_hi3, p_sw, Q6_Vh_vsplat_R((int32_t) p_ds3)), v_sum_float_c3));

            accum_q6_k_half_compact_32x4(vptr[0], vptr[1], vptr[4], mask_0f, mask_30,
                q0, q1, q2, q3,
                b0->sum_lo16[sub], b1->sum_lo16[sub], b2->sum_lo16[sub], b3->sum_lo16[sub],
                &v_lo0, &v_lo1, &v_lo2, &p_lo3);
            accum_q6_k_half_compact_32x4(vptr[2], vptr[3], vptr[5], mask_0f, mask_30,
                q0 + 2, q1 + 2, q2 + 2, q3 + 2,
                b0->sum_hi16[sub], b1->sum_hi16[sub], b2->sum_hi16[sub], b3->sum_hi16[sub],
                &v_hi0, &v_hi1, &v_hi2, &p_hi3);
            const HVX_Vector v_sw = Q6_Vh_vshuff_Vh(vptr[6]);
            v_sum_float_c0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                scale_q6_k_qf32(v_lo0, v_hi0, v_sw, Q6_Vh_vsplat_R((int32_t) b0->ds_f16[sub])), v_sum_float_c0));
            v_sum_float_c1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                scale_q6_k_qf32(v_lo1, v_hi1, v_sw, Q6_Vh_vsplat_R((int32_t) b1->ds_f16[sub])), v_sum_float_c1));
            v_sum_float_c2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                scale_q6_k_qf32(v_lo2, v_hi2, v_sw, Q6_Vh_vsplat_R((int32_t) b2->ds_f16[sub])), v_sum_float_c2));
            p_ds3 = b3->ds_f16[sub];
        }

        const HVX_Vector p_sw_last = Q6_Vh_vshuff_Vh(((const HVX_Vector *) (tile_ptr + (n_k_tiles - 1u) * 896))[6]);
        v_sum_float_c3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            scale_q6_k_qf32(p_lo3, p_hi3, p_sw_last, Q6_Vh_vsplat_R((int32_t) p_ds3)), v_sum_float_c3));
    }
#else
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (uint32_t kt = 0; kt < n_k_tiles; kt++) {
        const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + kt * 896);
        const struct htp_q8_compact_b128 * restrict b0 = y0 + (kt >> 2);
        const struct htp_q8_compact_b128 * restrict b1 = y1 + (kt >> 2);
        const struct htp_q8_compact_b128 * restrict b2 = y2 + (kt >> 2);
        const struct htp_q8_compact_b128 * restrict b3 = y3 + (kt >> 2);
        const uint32_t sub = kt & 3u;
        const int64_t * restrict q0 = (const int64_t *) (b0->q + sub * 32u);
        const int64_t * restrict q1 = (const int64_t *) (b1->q + sub * 32u);
        const int64_t * restrict q2 = (const int64_t *) (b2->q + sub * 32u);
        const int64_t * restrict q3 = (const int64_t *) (b3->q + sub * 32u);

        HVX_Vector v_lo0, v_lo1, v_lo2, v_lo3;
        accum_q6_k_half_compact_32x4(vptr[0], vptr[1], vptr[4], mask_0f, mask_30,
            q0, q1, q2, q3,
            b0->sum_lo16[sub], b1->sum_lo16[sub], b2->sum_lo16[sub], b3->sum_lo16[sub],
            &v_lo0, &v_lo1, &v_lo2, &v_lo3);
        HVX_Vector v_hi0, v_hi1, v_hi2, v_hi3;
        accum_q6_k_half_compact_32x4(vptr[2], vptr[3], vptr[5], mask_0f, mask_30,
            q0 + 2, q1 + 2, q2 + 2, q3 + 2,
            b0->sum_hi16[sub], b1->sum_hi16[sub], b2->sum_hi16[sub], b3->sum_hi16[sub],
            &v_hi0, &v_hi1, &v_hi2, &v_hi3);

        const HVX_Vector v_sw_shuff = Q6_Vh_vshuff_Vh(vptr[6]);
        v_sum_float_c0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            scale_q6_k_qf32(v_lo0, v_hi0, v_sw_shuff, Q6_Vh_vsplat_R((int32_t) b0->ds_f16[sub])), v_sum_float_c0));
        v_sum_float_c1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            scale_q6_k_qf32(v_lo1, v_hi1, v_sw_shuff, Q6_Vh_vsplat_R((int32_t) b1->ds_f16[sub])), v_sum_float_c1));
        v_sum_float_c2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            scale_q6_k_qf32(v_lo2, v_hi2, v_sw_shuff, Q6_Vh_vsplat_R((int32_t) b2->ds_f16[sub])), v_sum_float_c2));
        v_sum_float_c3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            scale_q6_k_qf32(v_lo3, v_hi3, v_sw_shuff, Q6_Vh_vsplat_R((int32_t) b3->ds_f16[sub])), v_sum_float_c3));
    }
#endif

    hvx_vec_store_4rows_f32(s0, s1, s2, s3,
                            v_sum_float_c0, v_sum_float_c1, v_sum_float_c2, v_sum_float_c3,
                            valid_rows, sz0, sz1, sz2, sz3);
}

static void tiled_vec_dot_q3_k_32x1(const uint32_t n, float * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const float * restrict sz) {
    const uint8_t * restrict tile_ptr = vx;
    const struct htp_q8_compact_b128 * restrict y0 = (const struct htp_q8_compact_b128 *) vy;

    HVX_Vector v_sum_float = Q6_V_vzero();
    const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);

    const uint32_t n_k_tiles = n / 32;
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (uint32_t kt = 0; kt < n_k_tiles; kt++) {
        const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + kt * 512);
        const struct htp_q8_compact_b128 * restrict b0 = y0 + (kt >> 2);
        const uint32_t sub = kt & 3u;

        const HVX_VectorPair v_sums = accum_q3_k_compact_32x1(
            vptr[0], vptr[1], vptr[2], mask_03,
            (const int64_t *) (b0->q + sub * 32u), b0->sum_lo16[sub], b0->sum_hi16[sub]);
        const HVX_Vector v_sw_shuff = Q6_Vh_vshuff_Vh(vptr[3]);
        v_sum_float = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            scale_q6_k_qf32(Q6_V_lo_W(v_sums), Q6_V_hi_W(v_sums), v_sw_shuff,
                            Q6_Vh_vsplat_R((int32_t) b0->ds_f16[sub])), v_sum_float));
    }

    if (sz) {
        hvx_vec_store_u(s, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float, hvx_vmemu(sz)));
    } else {
        hvx_vec_store_u(s, valid_rows * sizeof(float), v_sum_float);
    }
}

// Each compact tile uses two consecutive 32-byte columns of the scale bytes.
static inline void q3_k_compact_load_scales(const uint8_t * group, HVX_VectorPred first_half,
        HVX_Vector * v_d, HVX_Vector * v_low0, HVX_Vector * v_low1, HVX_Vector * v_high) {
    const uint8_t * scales = group + HTP_Q3K_COMPACT_SCALES_OFFSET;
    const HVX_Vector v_base = hvx_vmemu(group + HTP_Q3K_COMPACT_QUANTS_BYTES);
    *v_d    = Q6_V_vmux_QVV(first_half, v_base, Q6_V_vror_VR(v_base, 64));
    *v_low0 = hvx_vmemu(scales);
    *v_low1 = hvx_vmemu(scales + 128);
    *v_high = hvx_vmemu(scales + 256);
}

static inline HVX_Vector q3_k_compact_scales(HVX_Vector v_low, HVX_Vector v_high, HVX_Vector v_d, int kt) {
    if (kt & 1) {
        v_low  = Q6_V_vror_VR(v_low,  64);
        v_high = Q6_V_vror_VR(v_high, 64);
    }
    if (kt >= 4) {
        v_low = Q6_Vub_vlsr_VubR(v_low, 4);
    }
    v_low = Q6_V_vand_VV(v_low, Q6_Vb_vsplat_R(15));
    v_high = Q6_Vub_vlsr_VubR(v_high, 2 * (kt / 2));
    v_high = Q6_Vh_vasl_VhR(Q6_V_vand_VV(v_high, Q6_Vb_vsplat_R(3)), 4);

    HVX_Vector v_scale = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(v_low, v_high), Q6_Vb_vsplat_R(32));
    HVX_Vector v_scale_h = Q6_V_lo_W(Q6_Wh_vunpack_Vb(v_scale));
    // Match the legacy float product rounded to fp16, as in q2_k_unpack_scales.
    return Q6_Vhf_equals_Wqf32(Q6_Wqf32_vmpy_VhfVhf(Q6_Vhf_equals_Vh(v_scale_h), v_d));
}

// Unpack one tile's signed int16 scale pair (s_lo, s_hi) interleaved per row for Q6_Vw_vdmpy_VhVh_sat.
static inline HVX_Vector q3_k_compact_tile_sc2(HVX_Vector v_low, HVX_Vector v_high, int kt) {
    if (kt & 1) {
        v_low  = Q6_V_vror_VR(v_low,  64);
        v_high = Q6_V_vror_VR(v_high, 64);
    }
    v_low  = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_low, (kt & 4)), Q6_Vb_vsplat_R(15));
    v_high = Q6_Vub_vlsr_VubR(v_high, (kt & 6));
    v_high = Q6_Vh_vasl_VhR(Q6_V_vand_VV(v_high, Q6_Vb_vsplat_R(3)), 4);
    const HVX_Vector v_scale = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(v_low, v_high), Q6_Vb_vsplat_R(32));
    return Q6_Vh_vshuff_Vh(Q6_V_lo_W(Q6_Wh_vunpack_Vb(v_scale)));
}

// Branchless paired-tile scale unpack for pair p in {0,1,2,3} (unpacks 2 tiles at once).
static inline HVX_VectorPair q3_k_compact_scale_pair_i16(HVX_Vector v_low, HVX_Vector v_high, int p) {
    v_low  = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_low, (p & 2) << 1), Q6_Vb_vsplat_R(15));
    v_high = Q6_Vh_vasl_VhR(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_high, p << 1), Q6_Vb_vsplat_R(3)), 4);
    const HVX_Vector v_scale = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(v_low, v_high), Q6_Vb_vsplat_R(32));
    const HVX_VectorPair vp  = Q6_Wh_vunpack_Vb(v_scale);
    return Q6_W_vcombine_VV(Q6_Vh_vshuff_Vh(Q6_V_hi_W(vp)), Q6_Vh_vshuff_Vh(Q6_V_lo_W(vp)));
}

// Branchless single-tile signed int16 scale pair (s_lo, s_hi) interleaved per row for Q6_Vw_vdmpy_VhVh_sat.
static inline HVX_Vector q3_k_compact_tile_sc2_branchless(HVX_Vector v_low, HVX_Vector v_high, int kt) {
    const int rot = (kt & 1) << 6;
    v_low  = Q6_V_vror_VR(v_low, rot);
    v_high = Q6_V_vror_VR(v_high, rot);
    v_low  = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_low, (kt & 4)), Q6_Vb_vsplat_R(15));
    v_high = Q6_Vub_vlsr_VubR(v_high, (kt & 6));
    v_high = Q6_Vh_vasl_VhR(Q6_V_vand_VV(v_high, Q6_Vb_vsplat_R(3)), 4);
    const HVX_Vector v_scale = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(v_low, v_high), Q6_Vb_vsplat_R(32));
    return Q6_Vh_vshuff_Vh(Q6_V_lo_W(Q6_Wh_vunpack_Vb(v_scale)));
}

static inline HVX_Vector q3_k_compact_da_f32(uint32_t ds_f16) {
    // Low 16 bits of ds_f16 hold the raw fp16 activation scale d_a; widen inline via HVX (0 libcalls).
    const HVX_Vector v_hf = Q6_Vh_vsplat_R((int32_t) ds_f16);
#if __HVX_ARCH__ >= 79
    return Q6_V_lo_W(Q6_Wsf_vmpy_VhfVhf(v_hf, Q6_Vh_vsplat_R(0x3C00)));
#else
    return Q6_V_lo_W(hvx_vec_f16_to_f32_shuff(v_hf));
#endif
}

// Widen TWO rows' raw fp16 activation scales (ds0, ds1) into (hi=da1_f32, lo=da0_f32) in 1 Wsf_vmpy!
static inline HVX_VectorPair q3_k_compact_da_f32_pair(uint32_t ds0, uint32_t ds1) {
    const uint32_t d01 = (ds0 & 0xFFFFu) | (ds1 << 16);
    const HVX_Vector v_hf = Q6_V_vsplat_R((int32_t) d01);
#if __HVX_ARCH__ >= 79
    return Q6_Wsf_vmpy_VhfVhf(v_hf, Q6_Vh_vsplat_R(0x3C00));
#else
    return hvx_vec_f16_to_f32_shuff(v_hf);
#endif
}

static inline HVX_Vector q3_k_compact_tile_compact_qf32(
        HVX_Vector v_lo, HVX_Vector v_hi, HVX_Vector v_sc2, uint32_t ds_f16) {
    const HVX_Vector v_s2  = Q6_Vh_vshuffe_VhVh(v_hi, v_lo);
    const HVX_Vector v_int = Q6_Vw_vdmpy_VhVh_sat(v_s2, v_sc2);
    return Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_int), q3_k_compact_da_f32(ds_f16));
}

static inline void q3_k_compact_tile_compact_2row_sf(
        HVX_VectorPair vs0, HVX_VectorPair vs1, HVX_Vector v_sc2,
        uint32_t ds0, uint32_t ds1, HVX_Vector * sf0, HVX_Vector * sf1) {
    const HVX_Vector v_i0 = Q6_Vw_vdmpy_VhVh_sat(Q6_Vh_vshuffe_VhVh(Q6_V_hi_W(vs0), Q6_V_lo_W(vs0)), v_sc2);
    const HVX_Vector v_i1 = Q6_Vw_vdmpy_VhVh_sat(Q6_Vh_vshuffe_VhVh(Q6_V_hi_W(vs1), Q6_V_lo_W(vs1)), v_sc2);
    const HVX_VectorPair da = q3_k_compact_da_f32_pair(ds0, ds1);
    *sf0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_i0), Q6_V_lo_W(da)), *sf0));
    *sf1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_i1), Q6_V_hi_W(da)), *sf1));
}

// Inline the 32x1 superblock helpers so tiled_vec_dot_q3_k_compact_32x1 avoids
// per-superblock ABI-boundary HVX stack spills (9 -> 0, l0=0 across v73-v85).
// Keep 32x2/32x4 helpers noinline: inlining them exceeds HVX register budget
// and introduces inner loop0 spills.
static inline HVX_Vector q3_k_compact_sb_32x1_aligned(
        const uint8_t * restrict group, const struct htp_q8_compact_b128 * restrict y_sb,
        const HVX_Vector * restrict mp0) {
    const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector m0 = mp0[0], m1 = mp0[1], m2 = mp0[2], m3 = mp0[3];
    const HVX_Vector v_low0 = Q6_V_valign_VVR(m1, m0, 64);
    const HVX_Vector v_low1 = Q6_V_valign_VVR(m2, m1, 64);
    const HVX_Vector v_high = Q6_V_valign_VVR(m3, m2, 64);
    HVX_Vector sf = Q6_V_vzero();
    const HVX_Vector * restrict vp = (const HVX_Vector *) group;
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (int p = 0; p < 4; ++p, vp += 6) {
        const struct htp_q8_compact_b128 * restrict b0 = y_sb + (p >> 1);
        const uint32_t sub0 = (uint32_t) ((p & 1) << 1);
        const uint32_t sub1 = sub0 + 1u;
        const HVX_VectorPair sc = q3_k_compact_scale_pair_i16((p & 1) ? v_low1 : v_low0, v_high, p);

        const HVX_VectorPair s0 = accum_q3_k_compact_32x1(
            vp[0], vp[1], vp[2], mask_03,
            (const int64_t *) (b0->q + sub0 * 32u), b0->sum_lo16[sub0], b0->sum_hi16[sub0]);
        sf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            q3_k_compact_tile_compact_qf32(Q6_V_lo_W(s0), Q6_V_hi_W(s0), Q6_V_lo_W(sc), b0->ds_f16[sub0]), sf));

        const HVX_VectorPair s1 = accum_q3_k_compact_32x1(
            vp[3], vp[4], vp[5], mask_03,
            (const int64_t *) (b0->q + sub1 * 32u), b0->sum_lo16[sub1], b0->sum_hi16[sub1]);
        sf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            q3_k_compact_tile_compact_qf32(Q6_V_lo_W(s1), Q6_V_hi_W(s1), Q6_V_hi_W(sc), b0->ds_f16[sub1]), sf));
    }
    return sf;
}

static inline HVX_Vector q3_k_compact_sb_32x1_odd(
        const uint8_t * restrict group, const struct htp_q8_compact_b128 * restrict y_sb,
        const HVX_Vector * restrict sp1) {
    const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector v_low0 = sp1[0], v_low1 = sp1[1], v_high = sp1[2];
    HVX_Vector sf = Q6_V_vzero();
    const HVX_Vector * restrict vp = (const HVX_Vector *) (group + 64);
    HVX_Vector v_prev = vp[-1];
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (int p = 0; p < 4; ++p, vp += 6) {
        const struct htp_q8_compact_b128 * restrict b0 = y_sb + (p >> 1);
        const uint32_t sub0 = (uint32_t) ((p & 1) << 1);
        const uint32_t sub1 = sub0 + 1u;
        const HVX_VectorPair sc = q3_k_compact_scale_pair_i16((p & 1) ? v_low1 : v_low0, v_high, p);

        const HVX_Vector a0 = vp[0], b0v = vp[1], c0 = vp[2];
        const HVX_VectorPair s0 = accum_q3_k_compact_32x1(
            Q6_V_valign_VVR(a0, v_prev, 64), Q6_V_valign_VVR(b0v, a0, 64), Q6_V_valign_VVR(c0, b0v, 64), mask_03,
            (const int64_t *) (b0->q + sub0 * 32u), b0->sum_lo16[sub0], b0->sum_hi16[sub0]);
        sf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            q3_k_compact_tile_compact_qf32(Q6_V_lo_W(s0), Q6_V_hi_W(s0), Q6_V_lo_W(sc), b0->ds_f16[sub0]), sf));

        const HVX_Vector a1 = vp[3], b1v = vp[4], c1 = vp[5];
        v_prev = c1;
        const HVX_VectorPair s1 = accum_q3_k_compact_32x1(
            Q6_V_valign_VVR(a1, c0, 64), Q6_V_valign_VVR(b1v, a1, 64), Q6_V_valign_VVR(c1, b1v, 64), mask_03,
            (const int64_t *) (b0->q + sub1 * 32u), b0->sum_lo16[sub1], b0->sum_hi16[sub1]);
        sf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            q3_k_compact_tile_compact_qf32(Q6_V_lo_W(s1), Q6_V_hi_W(s1), Q6_V_hi_W(sc), b0->ds_f16[sub1]), sf));
    }
    return sf;
}

static __attribute__((noinline)) HVX_VectorPair q3_k_compact_sb_32x2_aligned(
        const uint8_t * restrict group,
        const struct htp_q8_compact_b128 * restrict y_sb0,
        const struct htp_q8_compact_b128 * restrict y_sb1,
        const HVX_Vector * restrict mp0) {
    const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector m0 = mp0[0], m1 = mp0[1], m2 = mp0[2], m3 = mp0[3];
    const HVX_Vector v_low0 = Q6_V_valign_VVR(m1, m0, 64);
    const HVX_Vector v_low1 = Q6_V_valign_VVR(m2, m1, 64);
    const HVX_Vector v_high = Q6_V_valign_VVR(m3, m2, 64);
    HVX_Vector sf0 = Q6_V_vzero();
    HVX_Vector sf1 = Q6_V_vzero();
    const HVX_Vector * restrict vp = (const HVX_Vector *) group;
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (int p = 0; p < 4; ++p, vp += 6) {
        const struct htp_q8_compact_b128 * restrict b0 = y_sb0 + (p >> 1);
        const struct htp_q8_compact_b128 * restrict b1 = y_sb1 + (p >> 1);
        const uint32_t sub0 = (uint32_t) ((p & 1) << 1);
        const uint32_t sub1 = sub0 + 1u;
        const HVX_VectorPair sc = q3_k_compact_scale_pair_i16((p & 1) ? v_low1 : v_low0, v_high, p);
        HVX_VectorPair vs0, vs1;

        accum_q3_k_compact_32x2_planes(
            vp[0], vp[1], vp[2], mask_03,
            (const int64_t *) (b0->q + sub0 * 32u), (const int64_t *) (b1->q + sub0 * 32u),
            b0->sum_lo16[sub0], b0->sum_hi16[sub0], b1->sum_lo16[sub0], b1->sum_hi16[sub0],
            &vs0, &vs1);
        q3_k_compact_tile_compact_2row_sf(vs0, vs1, Q6_V_lo_W(sc), b0->ds_f16[sub0], b1->ds_f16[sub0], &sf0, &sf1);

        accum_q3_k_compact_32x2_planes(
            vp[3], vp[4], vp[5], mask_03,
            (const int64_t *) (b0->q + sub1 * 32u), (const int64_t *) (b1->q + sub1 * 32u),
            b0->sum_lo16[sub1], b0->sum_hi16[sub1], b1->sum_lo16[sub1], b1->sum_hi16[sub1],
            &vs0, &vs1);
        q3_k_compact_tile_compact_2row_sf(vs0, vs1, Q6_V_hi_W(sc), b0->ds_f16[sub1], b1->ds_f16[sub1], &sf0, &sf1);
    }
    return Q6_W_vcombine_VV(sf1, sf0);
}

static __attribute__((noinline)) HVX_VectorPair q3_k_compact_sb_32x2_odd(
        const uint8_t * restrict group,
        const struct htp_q8_compact_b128 * restrict y_sb0,
        const struct htp_q8_compact_b128 * restrict y_sb1,
        const HVX_Vector * restrict sp1) {
    const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector v_low0 = sp1[0], v_low1 = sp1[1], v_high = sp1[2];
    HVX_Vector sf0 = Q6_V_vzero();
    HVX_Vector sf1 = Q6_V_vzero();
    const HVX_Vector * restrict vp = (const HVX_Vector *) (group + 64);
    HVX_Vector v_prev = vp[-1];
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (int p = 0; p < 4; ++p, vp += 6) {
        const struct htp_q8_compact_b128 * restrict b0 = y_sb0 + (p >> 1);
        const struct htp_q8_compact_b128 * restrict b1 = y_sb1 + (p >> 1);
        const uint32_t sub0 = (uint32_t) ((p & 1) << 1);
        const uint32_t sub1 = sub0 + 1u;
        const HVX_VectorPair sc = q3_k_compact_scale_pair_i16((p & 1) ? v_low1 : v_low0, v_high, p);
        HVX_VectorPair vs0, vs1;

        const HVX_Vector a0 = vp[0], b0v = vp[1], c0 = vp[2];
        accum_q3_k_compact_32x2_planes(
            Q6_V_valign_VVR(a0, v_prev, 64), Q6_V_valign_VVR(b0v, a0, 64), Q6_V_valign_VVR(c0, b0v, 64), mask_03,
            (const int64_t *) (b0->q + sub0 * 32u), (const int64_t *) (b1->q + sub0 * 32u),
            b0->sum_lo16[sub0], b0->sum_hi16[sub0], b1->sum_lo16[sub0], b1->sum_hi16[sub0],
            &vs0, &vs1);
        q3_k_compact_tile_compact_2row_sf(vs0, vs1, Q6_V_lo_W(sc), b0->ds_f16[sub0], b1->ds_f16[sub0], &sf0, &sf1);

        const HVX_Vector a1 = vp[3], b1v = vp[4], c1 = vp[5];
        v_prev = c1;
        accum_q3_k_compact_32x2_planes(
            Q6_V_valign_VVR(a1, c0, 64), Q6_V_valign_VVR(b1v, a1, 64), Q6_V_valign_VVR(c1, b1v, 64), mask_03,
            (const int64_t *) (b0->q + sub1 * 32u), (const int64_t *) (b1->q + sub1 * 32u),
            b0->sum_lo16[sub1], b0->sum_hi16[sub1], b1->sum_lo16[sub1], b1->sum_hi16[sub1],
            &vs0, &vs1);
        q3_k_compact_tile_compact_2row_sf(vs0, vs1, Q6_V_hi_W(sc), b0->ds_f16[sub1], b1->ds_f16[sub1], &sf0, &sf1);
    }
    return Q6_W_vcombine_VV(sf1, sf0);
}

static __attribute__((noinline)) void tiled_vec_dot_q3_k_compact_32x1_unaligned(
        const uint32_t n_sb, float * restrict s, const uint8_t * restrict group,
        const struct htp_q8_compact_b128 * restrict y_sb, uint32_t valid_rows, const float * restrict sz) {
    HVX_Vector v_sum_float = Q6_V_vzero();
    const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);
    for (uint32_t sb = 0; sb < n_sb; ++sb, group += HTP_Q3K_COMPACT_GROUP_BYTES, y_sb += 2) {
        const uint8_t * restrict scales = group + HTP_Q3K_COMPACT_SCALES_OFFSET;
        HVX_Vector sf = Q6_V_vzero();
#if defined(__clang__)
        #pragma clang loop unroll(disable)
#endif
        for (int kt = 0; kt < 8; ++kt) {
            const uint8_t * tile = group + kt * 384;
            const struct htp_q8_compact_b128 * restrict b0 = y_sb + (kt >> 2);
            const uint32_t sub = (uint32_t) (kt & 3);
            const HVX_Vector sc2 = q3_k_compact_tile_sc2_branchless(
                hvx_vmemu(scales + ((kt & 2) ? 128 : 0)), hvx_vmemu(scales + 256), kt);
            const HVX_VectorPair vs = accum_q3_k_compact_32x1(
                hvx_vmemu(tile), hvx_vmemu(tile + 128), hvx_vmemu(tile + 256), mask_03,
                (const int64_t *) (b0->q + sub * 32u), b0->sum_lo16[sub], b0->sum_hi16[sub]);
            sf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                q3_k_compact_tile_compact_qf32(Q6_V_lo_W(vs), Q6_V_hi_W(vs), sc2, b0->ds_f16[sub]), sf));
        }
        const HVX_Vector v_d_f32 = Q6_V_lo_W(hvx_vec_f16_to_f32(hvx_vmemu(group + HTP_Q3K_COMPACT_QUANTS_BYTES)));
        v_sum_float = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sf, v_d_f32), v_sum_float));
    }
    if (sz) {
        hvx_vec_store_u(s, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float, hvx_vmemu(sz)));
    } else {
        hvx_vec_store_u(s, valid_rows * sizeof(float), v_sum_float);
    }
}

static void tiled_vec_dot_q3_k_compact_32x1(const uint32_t n, float * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const float * restrict sz) {
    const uint8_t * restrict group = vx;
    const struct htp_q8_compact_b128 * restrict y_sb = (const struct htp_q8_compact_b128 *) vy;
    const uint32_t n_sb = n / 256;

    if (((uintptr_t) group & 127u) != 0u) {
        tiled_vec_dot_q3_k_compact_32x1_unaligned(n_sb, s, group, y_sb, valid_rows, sz);
        return;
    }

    HVX_Vector v_sum_float = Q6_V_vzero();
    uint32_t sb = 0;
    for (; sb + 1u < n_sb; sb += 2u) {
        const HVX_Vector * mp0 = (const HVX_Vector *) (group + HTP_Q3K_COMPACT_QUANTS_BYTES);
        const HVX_Vector v_sb0 = q3_k_compact_sb_32x1_aligned(group, y_sb, mp0);
        const HVX_Vector v_d0  = Q6_V_lo_W(hvx_vec_f16_to_f32(mp0[0]));
        v_sum_float = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_sb0, v_d0), v_sum_float));
        group += HTP_Q3K_COMPACT_GROUP_BYTES;
        y_sb  += 2;

        const HVX_Vector * sp1 = (const HVX_Vector *) (group + HTP_Q3K_COMPACT_SCALES_OFFSET);
        const HVX_Vector v_sb1 = q3_k_compact_sb_32x1_odd(group, y_sb, sp1);
        const HVX_Vector v_d1  = Q6_V_lo_W(hvx_vec_f16_to_f32(Q6_V_vror_VR(((const HVX_Vector *) (group + 64))[23], 64)));
        v_sum_float = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_sb1, v_d1), v_sum_float));
        group += HTP_Q3K_COMPACT_GROUP_BYTES;
        y_sb  += 2;
    }
    if (sb < n_sb) {
        const HVX_Vector * mp0 = (const HVX_Vector *) (group + HTP_Q3K_COMPACT_QUANTS_BYTES);
        const HVX_Vector v_sb0 = q3_k_compact_sb_32x1_aligned(group, y_sb, mp0);
        const HVX_Vector v_d0  = Q6_V_lo_W(hvx_vec_f16_to_f32(mp0[0]));
        v_sum_float = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_sb0, v_d0), v_sum_float));
    }

    if (sz) {
        hvx_vec_store_u(s, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float, hvx_vmemu(sz)));
    } else {
        hvx_vec_store_u(s, valid_rows * sizeof(float), v_sum_float);
    }
}

static __attribute__((noinline)) void tiled_vec_dot_q3_k_compact_32x2_unaligned(
        const uint32_t n_sb, float * restrict s0, float * restrict s1,
        const uint8_t * restrict group,
        const struct htp_q8_compact_b128 * restrict y_sb0,
        const struct htp_q8_compact_b128 * restrict y_sb1,
        uint32_t valid_rows, const float * restrict sz0, const float * restrict sz1) {
    HVX_Vector v_sum_float_c0 = Q6_V_vzero();
    HVX_Vector v_sum_float_c1 = Q6_V_vzero();
    const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);
    for (uint32_t sb = 0; sb < n_sb; ++sb, group += HTP_Q3K_COMPACT_GROUP_BYTES, y_sb0 += 2, y_sb1 += 2) {
        const uint8_t * restrict scales = group + HTP_Q3K_COMPACT_SCALES_OFFSET;
        HVX_Vector sf0 = Q6_V_vzero(), sf1 = Q6_V_vzero();
#if defined(__clang__)
        #pragma clang loop unroll(disable)
#endif
        for (int kt = 0; kt < 8; ++kt) {
            const uint8_t * tile = group + kt * 384;
            const struct htp_q8_compact_b128 * restrict b0 = y_sb0 + (kt >> 2);
            const struct htp_q8_compact_b128 * restrict b1 = y_sb1 + (kt >> 2);
            const uint32_t sub = (uint32_t) (kt & 3);
            const HVX_Vector sc2 = q3_k_compact_tile_sc2_branchless(
                hvx_vmemu(scales + ((kt & 2) ? 128 : 0)), hvx_vmemu(scales + 256), kt);
            HVX_VectorPair vs0, vs1;
            accum_q3_k_compact_32x2_planes(
                hvx_vmemu(tile), hvx_vmemu(tile + 128), hvx_vmemu(tile + 256), mask_03,
                (const int64_t *) (b0->q + sub * 32u), (const int64_t *) (b1->q + sub * 32u),
                b0->sum_lo16[sub], b0->sum_hi16[sub], b1->sum_lo16[sub], b1->sum_hi16[sub],
                &vs0, &vs1);
            sf0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                q3_k_compact_tile_compact_qf32(Q6_V_lo_W(vs0), Q6_V_hi_W(vs0), sc2, b0->ds_f16[sub]), sf0));
            sf1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                q3_k_compact_tile_compact_qf32(Q6_V_lo_W(vs1), Q6_V_hi_W(vs1), sc2, b1->ds_f16[sub]), sf1));
        }
        const HVX_Vector v_d_f32 = Q6_V_lo_W(hvx_vec_f16_to_f32(hvx_vmemu(group + HTP_Q3K_COMPACT_QUANTS_BYTES)));
        v_sum_float_c0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sf0, v_d_f32), v_sum_float_c0));
        v_sum_float_c1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sf1, v_d_f32), v_sum_float_c1));
    }
    if (sz0) {
        hvx_vec_store_u(s0, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float_c0, hvx_vmemu(sz0)));
    } else {
        hvx_vec_store_u(s0, valid_rows * sizeof(float), v_sum_float_c0);
    }
    if (sz1) {
        hvx_vec_store_u(s1, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float_c1, hvx_vmemu(sz1)));
    } else {
        hvx_vec_store_u(s1, valid_rows * sizeof(float), v_sum_float_c1);
    }
}

static void tiled_vec_dot_q3_k_compact_32x2(
        const uint32_t n, float * restrict s0, float * restrict s1,
        const void * restrict vx, const void * restrict vy0, const void * restrict vy1,
        uint32_t valid_rows, const float * restrict sz0, const float * restrict sz1) {
    const uint8_t * restrict group = vx;
    const struct htp_q8_compact_b128 * restrict y_sb0 = (const struct htp_q8_compact_b128 *) vy0;
    const struct htp_q8_compact_b128 * restrict y_sb1 = (const struct htp_q8_compact_b128 *) vy1;
    const uint32_t n_sb = n / 256;

    if (((uintptr_t) group & 127u) != 0u) {
        tiled_vec_dot_q3_k_compact_32x2_unaligned(n_sb, s0, s1, group, y_sb0, y_sb1, valid_rows, sz0, sz1);
        return;
    }

    HVX_Vector v_sum_float_c0 = Q6_V_vzero();
    HVX_Vector v_sum_float_c1 = Q6_V_vzero();
    uint32_t sb = 0;
    for (; sb + 1u < n_sb; sb += 2u) {
        const HVX_Vector * mp0 = (const HVX_Vector *) (group + HTP_Q3K_COMPACT_QUANTS_BYTES);
        const HVX_VectorPair sb0 = q3_k_compact_sb_32x2_aligned(group, y_sb0, y_sb1, mp0);
        const HVX_Vector v_d0 = Q6_V_lo_W(hvx_vec_f16_to_f32(mp0[0]));
        v_sum_float_c0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(sb0), v_d0), v_sum_float_c0));
        v_sum_float_c1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(sb0), v_d0), v_sum_float_c1));
        group += HTP_Q3K_COMPACT_GROUP_BYTES;
        y_sb0 += 2;
        y_sb1 += 2;

        const HVX_Vector * sp1 = (const HVX_Vector *) (group + HTP_Q3K_COMPACT_SCALES_OFFSET);
        const HVX_VectorPair sb1 = q3_k_compact_sb_32x2_odd(group, y_sb0, y_sb1, sp1);
        const HVX_Vector v_d1 = Q6_V_lo_W(hvx_vec_f16_to_f32(Q6_V_vror_VR(((const HVX_Vector *) (group + 64))[23], 64)));
        v_sum_float_c0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(sb1), v_d1), v_sum_float_c0));
        v_sum_float_c1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(sb1), v_d1), v_sum_float_c1));
        group += HTP_Q3K_COMPACT_GROUP_BYTES;
        y_sb0 += 2;
        y_sb1 += 2;
    }
    if (sb < n_sb) {
        const HVX_Vector * mp0 = (const HVX_Vector *) (group + HTP_Q3K_COMPACT_QUANTS_BYTES);
        const HVX_VectorPair sb0 = q3_k_compact_sb_32x2_aligned(group, y_sb0, y_sb1, mp0);
        const HVX_Vector v_d0 = Q6_V_lo_W(hvx_vec_f16_to_f32(mp0[0]));
        v_sum_float_c0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(sb0), v_d0), v_sum_float_c0));
        v_sum_float_c1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(sb0), v_d0), v_sum_float_c1));
    }

    if (sz0) {
        hvx_vec_store_u(s0, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float_c0, hvx_vmemu(sz0)));
    } else {
        hvx_vec_store_u(s0, valid_rows * sizeof(float), v_sum_float_c0);
    }
    if (sz1) {
        hvx_vec_store_u(s1, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float_c1, hvx_vmemu(sz1)));
    } else {
        hvx_vec_store_u(s1, valid_rows * sizeof(float), v_sum_float_c1);
    }
}

static inline void q3_k_compact_sb_32x4_tile_int(
        HVX_Vector q0, HVX_Vector q1, HVX_Vector v_neg, HVX_Vector v_sc2, HVX_Vector mask_03,
        const struct htp_q8_compact_b128 * restrict b0, const struct htp_q8_compact_b128 * restrict b1,
        const struct htp_q8_compact_b128 * restrict b2, const struct htp_q8_compact_b128 * restrict b3,
        uint32_t sub,
        HVX_Vector * restrict i0, HVX_Vector * restrict i1,
        HVX_Vector * restrict i2, HVX_Vector * restrict i3) {
    const HVX_Vector v_pos = Q6_V_vnot_V(v_neg);
    const int64_t * restrict aq0 = (const int64_t *) (b0->q + sub * 32u);
    const int64_t * restrict aq1 = (const int64_t *) (b1->q + sub * 32u);
    const int64_t * restrict aq2 = (const int64_t *) (b2->q + sub * 32u);
    const int64_t * restrict aq3 = (const int64_t *) (b3->q + sub * 32u);

    HVX_Vector v_lo0, v_lo1, v_lo2, v_lo3;
    accum_q3_k_compact_half_32x4(q0, v_pos, 0, mask_03, aq0, aq1, aq2, aq3,
                                 b0->sum_lo16[sub], b1->sum_lo16[sub], b2->sum_lo16[sub], b3->sum_lo16[sub],
                                 &v_lo0, &v_lo1, &v_lo2, &v_lo3);
    HVX_Vector v_hi0, v_hi1, v_hi2, v_hi3;
    accum_q3_k_compact_half_32x4(q1, v_pos, 4, mask_03, aq0 + 2, aq1 + 2, aq2 + 2, aq3 + 2,
                                 b0->sum_hi16[sub], b1->sum_hi16[sub], b2->sum_hi16[sub], b3->sum_hi16[sub],
                                 &v_hi0, &v_hi1, &v_hi2, &v_hi3);
    // |v_lo|, |v_hi| <= 16 * 4 * 127 = 8128 < 32767 -> lossless int16 pack into single vdmpy per row.
    *i0 = Q6_Vw_vdmpy_VhVh_sat(Q6_Vh_vshuffe_VhVh(v_hi0, v_lo0), v_sc2);
    *i1 = Q6_Vw_vdmpy_VhVh_sat(Q6_Vh_vshuffe_VhVh(v_hi1, v_lo1), v_sc2);
    *i2 = Q6_Vw_vdmpy_VhVh_sat(Q6_Vh_vshuffe_VhVh(v_hi2, v_lo2), v_sc2);
    *i3 = Q6_Vw_vdmpy_VhVh_sat(Q6_Vh_vshuffe_VhVh(v_hi3, v_lo3), v_sc2);
}

static inline void q3_k_compact_sb_32x4_accum_sf(
        HVX_Vector v_i0, HVX_Vector v_i1, HVX_Vector v_i2, HVX_Vector v_i3,
        uint32_t ds0, uint32_t ds1, uint32_t ds2, uint32_t ds3,
        HVX_Vector * sf0, HVX_Vector * sf1, HVX_Vector * sf2, HVX_Vector * sf3) {
    const HVX_VectorPair da01 = q3_k_compact_da_f32_pair(ds0, ds1);
    const HVX_VectorPair da23 = q3_k_compact_da_f32_pair(ds2, ds3);
    *sf0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_i0), Q6_V_lo_W(da01)), *sf0));
    *sf1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_i1), Q6_V_hi_W(da01)), *sf1));
    *sf2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_i2), Q6_V_lo_W(da23)), *sf2));
    *sf3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_i3), Q6_V_hi_W(da23)), *sf3));
}

static inline void q3_k_compact_sb_32x4_tile_sf(
        HVX_Vector q0, HVX_Vector q1, HVX_Vector v_neg, HVX_Vector v_sc2, HVX_Vector mask_03,
        const struct htp_q8_compact_b128 * restrict b0, const struct htp_q8_compact_b128 * restrict b1,
        const struct htp_q8_compact_b128 * restrict b2, const struct htp_q8_compact_b128 * restrict b3,
        uint32_t sub,
        HVX_Vector * sf0, HVX_Vector * sf1, HVX_Vector * sf2, HVX_Vector * sf3) {
    HVX_Vector v_i0, v_i1, v_i2, v_i3;
    q3_k_compact_sb_32x4_tile_int(q0, q1, v_neg, v_sc2, mask_03, b0, b1, b2, b3, sub, &v_i0, &v_i1, &v_i2, &v_i3);
    q3_k_compact_sb_32x4_accum_sf(v_i0, v_i1, v_i2, v_i3,
                                  b0->ds_f16[sub], b1->ds_f16[sub], b2->ds_f16[sub], b3->ds_f16[sub],
                                  sf0, sf1, sf2, sf3);
}

static __attribute__((noinline)) void q3_k_compact_sb_32x4_aligned(
        const uint8_t * restrict group,
        const struct htp_q8_compact_b128 * restrict y_sb0, const struct htp_q8_compact_b128 * restrict y_sb1,
        const struct htp_q8_compact_b128 * restrict y_sb2, const struct htp_q8_compact_b128 * restrict y_sb3,
        const HVX_Vector * restrict mp0,
        HVX_Vector * out) {
    const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector m0 = mp0[0], m1 = mp0[1], m2 = mp0[2], m3 = mp0[3];
    const HVX_Vector v_low0 = Q6_V_valign_VVR(m1, m0, 64);
    const HVX_Vector v_low1 = Q6_V_valign_VVR(m2, m1, 64);
    const HVX_Vector v_high = Q6_V_valign_VVR(m3, m2, 64);
    // Loop-carried IEEE Vsf accumulators (immune to LLVM 21 Vqf32 stack-spill tag loss).
    HVX_Vector sf0 = Q6_V_vzero(), sf1 = Q6_V_vzero(), sf2 = Q6_V_vzero(), sf3 = Q6_V_vzero();
    const HVX_Vector * restrict vp = (const HVX_Vector *) group;

#if __HVX_ARCH__ >= 81
    // Software-pipeline all 4 rows (p_i0..p_i3) across the kt=1..7 backedge.
    // Consuming p_i0..p_i3 at the top of loop0 BEFORE loading vp[0..2] / v_sc2 keeps peak live
    // HVX registers strictly <= 32 (0 spills) while hiding all 4 rows' FP32 tail behind kt's integer work.
    HVX_Vector p_i0, p_i1, p_i2, p_i3;
    {
        const HVX_Vector v_sc2_0 = q3_k_compact_tile_sc2_branchless(v_low0, v_high, 0);
        q3_k_compact_sb_32x4_tile_int(vp[0], vp[1], vp[2], v_sc2_0, mask_03,
                                      y_sb0, y_sb1, y_sb2, y_sb3, 0, &p_i0, &p_i1, &p_i2, &p_i3);
        vp += 3;
    }
    uint32_t p_ds0 = y_sb0->ds_f16[0];
    uint32_t p_ds1 = y_sb1->ds_f16[0];
    uint32_t p_ds2 = y_sb2->ds_f16[0];
    uint32_t p_ds3 = y_sb3->ds_f16[0];
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (int kt = 1; kt < 8; ++kt, vp += 3) {
        q3_k_compact_sb_32x4_accum_sf(p_i0, p_i1, p_i2, p_i3, p_ds0, p_ds1, p_ds2, p_ds3,
                                      &sf0, &sf1, &sf2, &sf3);

        const struct htp_q8_compact_b128 * restrict b0 = y_sb0 + (kt >> 2);
        const struct htp_q8_compact_b128 * restrict b1 = y_sb1 + (kt >> 2);
        const struct htp_q8_compact_b128 * restrict b2 = y_sb2 + (kt >> 2);
        const struct htp_q8_compact_b128 * restrict b3 = y_sb3 + (kt >> 2);
        const uint32_t sub = (uint32_t) (kt & 3);
        const HVX_Vector v_sc2 = q3_k_compact_tile_sc2_branchless((kt & 2) ? v_low1 : v_low0, v_high, kt);
        q3_k_compact_sb_32x4_tile_int(vp[0], vp[1], vp[2], v_sc2, mask_03,
                                      b0, b1, b2, b3, sub, &p_i0, &p_i1, &p_i2, &p_i3);
        p_ds0 = b0->ds_f16[sub];
        p_ds1 = b1->ds_f16[sub];
        p_ds2 = b2->ds_f16[sub];
        p_ds3 = b3->ds_f16[sub];
    }
    q3_k_compact_sb_32x4_accum_sf(p_i0, p_i1, p_i2, p_i3, p_ds0, p_ds1, p_ds2, p_ds3,
                                  &sf0, &sf1, &sf2, &sf3);
#elif __HVX_ARCH__ >= 79
    // On v79, 2-row software pipelining (p_i2, p_i3) keeps <= 32 HVX regs (0 spills).
    HVX_Vector p_i2, p_i3;
    {
        HVX_Vector i0_0, i1_0;
        const HVX_Vector v_sc2_0 = q3_k_compact_tile_sc2_branchless(v_low0, v_high, 0);
        q3_k_compact_sb_32x4_tile_int(vp[0], vp[1], vp[2], v_sc2_0, mask_03,
                                      y_sb0, y_sb1, y_sb2, y_sb3, 0, &i0_0, &i1_0, &p_i2, &p_i3);
        const HVX_VectorPair da01 = q3_k_compact_da_f32_pair(y_sb0->ds_f16[0], y_sb1->ds_f16[0]);
        sf0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(i0_0), Q6_V_lo_W(da01)), sf0));
        sf1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(i1_0), Q6_V_hi_W(da01)), sf1));
        vp += 3;
    }
    uint32_t p_ds2 = y_sb2->ds_f16[0];
    uint32_t p_ds3 = y_sb3->ds_f16[0];
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (int kt = 1; kt < 8; ++kt, vp += 3) {
        const HVX_VectorPair da23 = q3_k_compact_da_f32_pair(p_ds2, p_ds3);
        sf2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(p_i2), Q6_V_lo_W(da23)), sf2));
        sf3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(p_i3), Q6_V_hi_W(da23)), sf3));

        const struct htp_q8_compact_b128 * restrict b0 = y_sb0 + (kt >> 2);
        const struct htp_q8_compact_b128 * restrict b1 = y_sb1 + (kt >> 2);
        const struct htp_q8_compact_b128 * restrict b2 = y_sb2 + (kt >> 2);
        const struct htp_q8_compact_b128 * restrict b3 = y_sb3 + (kt >> 2);
        const uint32_t sub = (uint32_t) (kt & 3);
        const HVX_Vector v_sc2 = q3_k_compact_tile_sc2_branchless((kt & 2) ? v_low1 : v_low0, v_high, kt);
        HVX_Vector v_i0, v_i1;
        q3_k_compact_sb_32x4_tile_int(vp[0], vp[1], vp[2], v_sc2, mask_03,
                                      b0, b1, b2, b3, sub, &v_i0, &v_i1, &p_i2, &p_i3);
        const HVX_VectorPair da01 = q3_k_compact_da_f32_pair(b0->ds_f16[sub], b1->ds_f16[sub]);
        sf0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_i0), Q6_V_lo_W(da01)), sf0));
        sf1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_i1), Q6_V_hi_W(da01)), sf1));
        p_ds2 = b2->ds_f16[sub];
        p_ds3 = b3->ds_f16[sub];
    }
    {
        const HVX_VectorPair da23 = q3_k_compact_da_f32_pair(p_ds2, p_ds3);
        sf2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(p_i2), Q6_V_lo_W(da23)), sf2));
        sf3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(p_i3), Q6_V_hi_W(da23)), sf3));
    }
#else
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (int kt = 0; kt < 8; ++kt, vp += 3) {
        const struct htp_q8_compact_b128 * restrict b0 = y_sb0 + (kt >> 2);
        const struct htp_q8_compact_b128 * restrict b1 = y_sb1 + (kt >> 2);
        const struct htp_q8_compact_b128 * restrict b2 = y_sb2 + (kt >> 2);
        const struct htp_q8_compact_b128 * restrict b3 = y_sb3 + (kt >> 2);
        const uint32_t sub = (uint32_t) (kt & 3);
        const HVX_Vector v_sc2 = q3_k_compact_tile_sc2_branchless((kt & 2) ? v_low1 : v_low0, v_high, kt);
        q3_k_compact_sb_32x4_tile_sf(vp[0], vp[1], vp[2], v_sc2, mask_03,
                                     b0, b1, b2, b3, sub, &sf0, &sf1, &sf2, &sf3);
    }
#endif
    // Reload mp0[0] after the loop so m0 does not occupy an HVX register across loop0.
    const HVX_Vector v_d0 = Q6_V_lo_W(hvx_vec_f16_to_f32(mp0[0]));
    out[0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sf0, v_d0), out[0]));
    out[1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sf1, v_d0), out[1]));
    out[2] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sf2, v_d0), out[2]));
    out[3] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sf3, v_d0), out[3]));
}

static __attribute__((noinline)) void q3_k_compact_sb_32x4_odd(
        const uint8_t * restrict group,
        const struct htp_q8_compact_b128 * restrict y_sb0, const struct htp_q8_compact_b128 * restrict y_sb1,
        const struct htp_q8_compact_b128 * restrict y_sb2, const struct htp_q8_compact_b128 * restrict y_sb3,
        const HVX_Vector * restrict sp1,
        HVX_Vector * out) {
    const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector v_low0 = sp1[0], v_low1 = sp1[1], v_high = sp1[2];
    // Loop-carried IEEE Vsf accumulators (immune to LLVM 21 Vqf32 stack-spill tag loss).
    HVX_Vector sf0 = Q6_V_vzero(), sf1 = Q6_V_vzero(), sf2 = Q6_V_vzero(), sf3 = Q6_V_vzero();
    const HVX_Vector * restrict vp = (const HVX_Vector *) (group + 64);
    HVX_Vector v_prev = vp[-1];

#if __HVX_ARCH__ >= 81
    HVX_Vector p_i0, p_i1, p_i2, p_i3;
    {
        const HVX_Vector a0 = vp[0], b0v = vp[1], c0 = vp[2];
        const HVX_Vector v_sc2_0 = q3_k_compact_tile_sc2_branchless(v_low0, v_high, 0);
        q3_k_compact_sb_32x4_tile_int(
            Q6_V_valign_VVR(a0, v_prev, 64),
            Q6_V_valign_VVR(b0v, a0,    64),
            Q6_V_valign_VVR(c0, b0v,    64),
            v_sc2_0, mask_03, y_sb0, y_sb1, y_sb2, y_sb3, 0, &p_i0, &p_i1, &p_i2, &p_i3);
        v_prev = c0;
        vp += 3;
    }
    uint32_t p_ds0 = y_sb0->ds_f16[0];
    uint32_t p_ds1 = y_sb1->ds_f16[0];
    uint32_t p_ds2 = y_sb2->ds_f16[0];
    uint32_t p_ds3 = y_sb3->ds_f16[0];
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (int kt = 1; kt < 8; ++kt, vp += 3) {
        q3_k_compact_sb_32x4_accum_sf(p_i0, p_i1, p_i2, p_i3, p_ds0, p_ds1, p_ds2, p_ds3,
                                      &sf0, &sf1, &sf2, &sf3);

        const struct htp_q8_compact_b128 * restrict b0 = y_sb0 + (kt >> 2);
        const struct htp_q8_compact_b128 * restrict b1 = y_sb1 + (kt >> 2);
        const struct htp_q8_compact_b128 * restrict b2 = y_sb2 + (kt >> 2);
        const struct htp_q8_compact_b128 * restrict b3 = y_sb3 + (kt >> 2);
        const uint32_t sub = (uint32_t) (kt & 3);
        const HVX_Vector a0 = vp[0], b0v = vp[1], c0 = vp[2];
        const HVX_Vector v_sc2 = q3_k_compact_tile_sc2_branchless((kt & 2) ? v_low1 : v_low0, v_high, kt);
        q3_k_compact_sb_32x4_tile_int(
            Q6_V_valign_VVR(a0, v_prev, 64),
            Q6_V_valign_VVR(b0v, a0,    64),
            Q6_V_valign_VVR(c0, b0v,    64),
            v_sc2, mask_03, b0, b1, b2, b3, sub, &p_i0, &p_i1, &p_i2, &p_i3);
        v_prev = c0;
        p_ds0 = b0->ds_f16[sub];
        p_ds1 = b1->ds_f16[sub];
        p_ds2 = b2->ds_f16[sub];
        p_ds3 = b3->ds_f16[sub];
    }
    q3_k_compact_sb_32x4_accum_sf(p_i0, p_i1, p_i2, p_i3, p_ds0, p_ds1, p_ds2, p_ds3,
                                  &sf0, &sf1, &sf2, &sf3);
#elif __HVX_ARCH__ >= 79
    HVX_Vector p_i2, p_i3;
    {
        HVX_Vector i0_0, i1_0;
        const HVX_Vector a0 = vp[0], b0v = vp[1], c0 = vp[2];
        const HVX_Vector v_sc2_0 = q3_k_compact_tile_sc2_branchless(v_low0, v_high, 0);
        q3_k_compact_sb_32x4_tile_int(
            Q6_V_valign_VVR(a0, v_prev, 64),
            Q6_V_valign_VVR(b0v, a0,    64),
            Q6_V_valign_VVR(c0, b0v,    64),
            v_sc2_0, mask_03, y_sb0, y_sb1, y_sb2, y_sb3, 0, &i0_0, &i1_0, &p_i2, &p_i3);
        const HVX_VectorPair da01 = q3_k_compact_da_f32_pair(y_sb0->ds_f16[0], y_sb1->ds_f16[0]);
        sf0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(i0_0), Q6_V_lo_W(da01)), sf0));
        sf1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(i1_0), Q6_V_hi_W(da01)), sf1));
        v_prev = c0;
        vp += 3;
    }
    uint32_t p_ds2 = y_sb2->ds_f16[0];
    uint32_t p_ds3 = y_sb3->ds_f16[0];
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (int kt = 1; kt < 8; ++kt, vp += 3) {
        const HVX_VectorPair da23 = q3_k_compact_da_f32_pair(p_ds2, p_ds3);
        sf2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(p_i2), Q6_V_lo_W(da23)), sf2));
        sf3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(p_i3), Q6_V_hi_W(da23)), sf3));

        const struct htp_q8_compact_b128 * restrict b0 = y_sb0 + (kt >> 2);
        const struct htp_q8_compact_b128 * restrict b1 = y_sb1 + (kt >> 2);
        const struct htp_q8_compact_b128 * restrict b2 = y_sb2 + (kt >> 2);
        const struct htp_q8_compact_b128 * restrict b3 = y_sb3 + (kt >> 2);
        const uint32_t sub = (uint32_t) (kt & 3);
        const HVX_Vector a0 = vp[0], b0v = vp[1], c0 = vp[2];
        const HVX_Vector v_sc2 = q3_k_compact_tile_sc2_branchless((kt & 2) ? v_low1 : v_low0, v_high, kt);
        HVX_Vector v_i0, v_i1;
        q3_k_compact_sb_32x4_tile_int(
            Q6_V_valign_VVR(a0, v_prev, 64),
            Q6_V_valign_VVR(b0v, a0,    64),
            Q6_V_valign_VVR(c0, b0v,    64),
            v_sc2, mask_03, b0, b1, b2, b3, sub, &v_i0, &v_i1, &p_i2, &p_i3);
        v_prev = c0;
        const HVX_VectorPair da01 = q3_k_compact_da_f32_pair(b0->ds_f16[sub], b1->ds_f16[sub]);
        sf0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_i0), Q6_V_lo_W(da01)), sf0));
        sf1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_i1), Q6_V_hi_W(da01)), sf1));
        p_ds2 = b2->ds_f16[sub];
        p_ds3 = b3->ds_f16[sub];
    }
    {
        const HVX_VectorPair da23 = q3_k_compact_da_f32_pair(p_ds2, p_ds3);
        sf2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(p_i2), Q6_V_lo_W(da23)), sf2));
        sf3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(p_i3), Q6_V_hi_W(da23)), sf3));
    }
#else
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (int kt = 0; kt < 8; ++kt, vp += 3) {
        const struct htp_q8_compact_b128 * restrict b0 = y_sb0 + (kt >> 2);
        const struct htp_q8_compact_b128 * restrict b1 = y_sb1 + (kt >> 2);
        const struct htp_q8_compact_b128 * restrict b2 = y_sb2 + (kt >> 2);
        const struct htp_q8_compact_b128 * restrict b3 = y_sb3 + (kt >> 2);
        const uint32_t sub = (uint32_t) (kt & 3);
        const HVX_Vector a0 = vp[0], b0v = vp[1], c0 = vp[2];
        const HVX_Vector v_sc2 = q3_k_compact_tile_sc2_branchless((kt & 2) ? v_low1 : v_low0, v_high, kt);
        q3_k_compact_sb_32x4_tile_sf(
            Q6_V_valign_VVR(a0, v_prev, 64),
            Q6_V_valign_VVR(b0v, a0,    64),
            Q6_V_valign_VVR(c0, b0v,    64),
            v_sc2, mask_03, b0, b1, b2, b3, sub, &sf0, &sf1, &sf2, &sf3);
        v_prev = c0;
    }
#endif
    const HVX_Vector v_d1 = Q6_V_lo_W(hvx_vec_f16_to_f32(Q6_V_vror_VR(((const HVX_Vector *) (group + 64))[23], 64)));
    out[0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sf0, v_d1), out[0]));
    out[1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sf1, v_d1), out[1]));
    out[2] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sf2, v_d1), out[2]));
    out[3] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sf3, v_d1), out[3]));
}

static __attribute__((noinline)) void tiled_vec_dot_q3_k_compact_32x4_unaligned(
        const uint32_t n_sb,
        float * restrict s0, float * restrict s1, float * restrict s2, float * restrict s3,
        const uint8_t * restrict group,
        const struct htp_q8_compact_b128 * restrict y_sb0, const struct htp_q8_compact_b128 * restrict y_sb1,
        const struct htp_q8_compact_b128 * restrict y_sb2, const struct htp_q8_compact_b128 * restrict y_sb3,
        uint32_t valid_rows,
        const float * restrict sz0, const float * restrict sz1,
        const float * restrict sz2, const float * restrict sz3) {
    HVX_Vector acc0 = Q6_V_vzero(), acc1 = Q6_V_vzero(), acc2 = Q6_V_vzero(), acc3 = Q6_V_vzero();
    const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);
    for (uint32_t sb = 0; sb < n_sb; ++sb, group += HTP_Q3K_COMPACT_GROUP_BYTES, y_sb0 += 2, y_sb1 += 2, y_sb2 += 2, y_sb3 += 2) {
        const uint8_t * restrict scales = group + HTP_Q3K_COMPACT_SCALES_OFFSET;
        HVX_Vector sf0 = Q6_V_vzero(), sf1 = Q6_V_vzero(), sf2 = Q6_V_vzero(), sf3 = Q6_V_vzero();
#if defined(__clang__)
        #pragma clang loop unroll(disable)
#endif
        for (int kt = 0; kt < 8; ++kt) {
            const uint8_t * tile = group + kt * 384;
            const struct htp_q8_compact_b128 * restrict b0 = y_sb0 + (kt >> 2);
            const struct htp_q8_compact_b128 * restrict b1 = y_sb1 + (kt >> 2);
            const struct htp_q8_compact_b128 * restrict b2 = y_sb2 + (kt >> 2);
            const struct htp_q8_compact_b128 * restrict b3 = y_sb3 + (kt >> 2);
            const uint32_t sub = (uint32_t) (kt & 3);
            const HVX_Vector v_sc2 = q3_k_compact_tile_sc2_branchless(
                hvx_vmemu(scales + ((kt & 2) ? 128 : 0)), hvx_vmemu(scales + 256), kt);
            q3_k_compact_sb_32x4_tile_sf(
                hvx_vmemu(tile), hvx_vmemu(tile + 128), hvx_vmemu(tile + 256),
                v_sc2, mask_03, b0, b1, b2, b3, sub, &sf0, &sf1, &sf2, &sf3);
        }
        const HVX_Vector v_d_f32 = Q6_V_lo_W(hvx_vec_f16_to_f32(hvx_vmemu(group + HTP_Q3K_COMPACT_QUANTS_BYTES)));
        acc0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sf0, v_d_f32), acc0));
        acc1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sf1, v_d_f32), acc1));
        acc2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sf2, v_d_f32), acc2));
        acc3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sf3, v_d_f32), acc3));
    }
    hvx_vec_store_4rows_f32(s0, s1, s2, s3, acc0, acc1, acc2, acc3, valid_rows, sz0, sz1, sz2, sz3);
}

static void tiled_vec_dot_q3_k_compact_32x4(
        const uint32_t n,
        float * restrict s0, float * restrict s1, float * restrict s2, float * restrict s3,
        const void * restrict vx,
        const void * restrict vy0, const void * restrict vy1,
        const void * restrict vy2, const void * restrict vy3,
        uint32_t valid_rows,
        const float * restrict sz0, const float * restrict sz1,
        const float * restrict sz2, const float * restrict sz3) {
    const uint8_t * restrict group = vx;
    const struct htp_q8_compact_b128 * restrict y_sb0 = (const struct htp_q8_compact_b128 *) vy0;
    const struct htp_q8_compact_b128 * restrict y_sb1 = (const struct htp_q8_compact_b128 *) vy1;
    const struct htp_q8_compact_b128 * restrict y_sb2 = (const struct htp_q8_compact_b128 *) vy2;
    const struct htp_q8_compact_b128 * restrict y_sb3 = (const struct htp_q8_compact_b128 *) vy3;
    const uint32_t n_sb = n / 256;

    if (((uintptr_t) group & 127u) != 0u) {
        tiled_vec_dot_q3_k_compact_32x4_unaligned(
            n_sb, s0, s1, s2, s3, group, y_sb0, y_sb1, y_sb2, y_sb3, valid_rows, sz0, sz1, sz2, sz3);
        return;
    }

    HVX_Vector acc[4] __attribute__((aligned(128)));
    const HVX_Vector zero = Q6_V_vzero();
    acc[0] = zero; acc[1] = zero; acc[2] = zero; acc[3] = zero;

    uint32_t sb = 0;
    for (; sb + 1u < n_sb; sb += 2u) {
        const HVX_Vector * mp0 = (const HVX_Vector *) (group + HTP_Q3K_COMPACT_QUANTS_BYTES);
        q3_k_compact_sb_32x4_aligned(group, y_sb0, y_sb1, y_sb2, y_sb3, mp0, acc);
        group += HTP_Q3K_COMPACT_GROUP_BYTES;
        y_sb0 += 2; y_sb1 += 2; y_sb2 += 2; y_sb3 += 2;

        const HVX_Vector * sp1 = (const HVX_Vector *) (group + HTP_Q3K_COMPACT_SCALES_OFFSET);
        q3_k_compact_sb_32x4_odd(group, y_sb0, y_sb1, y_sb2, y_sb3, sp1, acc);
        group += HTP_Q3K_COMPACT_GROUP_BYTES;
        y_sb0 += 2; y_sb1 += 2; y_sb2 += 2; y_sb3 += 2;
    }
    if (sb < n_sb) {
        const HVX_Vector * mp0 = (const HVX_Vector *) (group + HTP_Q3K_COMPACT_QUANTS_BYTES);
        q3_k_compact_sb_32x4_aligned(group, y_sb0, y_sb1, y_sb2, y_sb3, mp0, acc);
    }

    hvx_vec_store_4rows_f32(s0, s1, s2, s3, acc[0], acc[1], acc[2], acc[3],
                            valid_rows, sz0, sz1, sz2, sz3);
}

static void tiled_vec_dot_q3_k_32x2(const uint32_t n, float * restrict s0, float * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows, const float * restrict sz0, const float * restrict sz1) {
    const uint8_t * restrict tile_ptr = vx;
    const struct htp_q8_compact_b128 * restrict y0 = (const struct htp_q8_compact_b128 *) vy0;
    const struct htp_q8_compact_b128 * restrict y1 = (const struct htp_q8_compact_b128 *) vy1;

    HVX_Vector v_sum_float_c0 = Q6_V_vzero();
    HVX_Vector v_sum_float_c1 = Q6_V_vzero();
    const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);

    const uint32_t n_k_tiles = n / 32;
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (uint32_t kt = 0; kt < n_k_tiles; kt++) {
        const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + kt * 512);
        const struct htp_q8_compact_b128 * restrict b0 = y0 + (kt >> 2);
        const struct htp_q8_compact_b128 * restrict b1 = y1 + (kt >> 2);
        const uint32_t sub = kt & 3u;

        HVX_VectorPair v_sums0, v_sums1;
        accum_q3_k_compact_32x2_planes(
            vptr[0], vptr[1], vptr[2], mask_03,
            (const int64_t *) (b0->q + sub * 32u), (const int64_t *) (b1->q + sub * 32u),
            b0->sum_lo16[sub], b0->sum_hi16[sub], b1->sum_lo16[sub], b1->sum_hi16[sub],
            &v_sums0, &v_sums1);

        const HVX_Vector v_sw_shuff = Q6_Vh_vshuff_Vh(vptr[3]);
        v_sum_float_c0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            scale_q6_k_qf32(Q6_V_lo_W(v_sums0), Q6_V_hi_W(v_sums0), v_sw_shuff,
                            Q6_Vh_vsplat_R((int32_t) b0->ds_f16[sub])), v_sum_float_c0));
        v_sum_float_c1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            scale_q6_k_qf32(Q6_V_lo_W(v_sums1), Q6_V_hi_W(v_sums1), v_sw_shuff,
                            Q6_Vh_vsplat_R((int32_t) b1->ds_f16[sub])), v_sum_float_c1));
    }

    if (sz0) {
        hvx_vec_store_u(s0, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float_c0, hvx_vmemu(sz0)));
    } else {
        hvx_vec_store_u(s0, valid_rows * sizeof(float), v_sum_float_c0);
    }
    if (sz1) {
        hvx_vec_store_u(s1, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float_c1, hvx_vmemu(sz1)));
    } else {
        hvx_vec_store_u(s1, valid_rows * sizeof(float), v_sum_float_c1);
    }
}

static void tiled_vec_dot_q3_k_32x4(const uint32_t n,
        float * restrict s0, float * restrict s1, float * restrict s2, float * restrict s3,
        const void * restrict vx,
        const void * restrict vy0, const void * restrict vy1,
        const void * restrict vy2, const void * restrict vy3,
        uint32_t valid_rows,
        const float * restrict sz0, const float * restrict sz1,
        const float * restrict sz2, const float * restrict sz3) {
    const uint8_t * restrict tile_ptr = vx;
    const struct htp_q8_compact_b128 * restrict y0 = (const struct htp_q8_compact_b128 *) vy0;
    const struct htp_q8_compact_b128 * restrict y1 = (const struct htp_q8_compact_b128 *) vy1;
    const struct htp_q8_compact_b128 * restrict y2 = (const struct htp_q8_compact_b128 *) vy2;
    const struct htp_q8_compact_b128 * restrict y3 = (const struct htp_q8_compact_b128 *) vy3;

    // Loop-carried IEEE Vsf accumulators (immune to LLVM 21 Vqf32 stack-spill tag loss).
    HVX_Vector v_sum_float_c0 = Q6_V_vzero();
    HVX_Vector v_sum_float_c1 = Q6_V_vzero();
    HVX_Vector v_sum_float_c2 = Q6_V_vzero();
    HVX_Vector v_sum_float_c3 = Q6_V_vzero();
    const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);

    const uint32_t n_k_tiles = n / 32;
#if __HVX_ARCH__ >= 79
    if (n_k_tiles > 0) {
        const HVX_Vector * restrict vptr0 = (const HVX_Vector *) tile_ptr;
        const int64_t * restrict q0_0 = (const int64_t *) y0->q;
        const int64_t * restrict q1_0 = (const int64_t *) y1->q;
        const int64_t * restrict q2_0 = (const int64_t *) y2->q;
        const int64_t * restrict q3_0 = (const int64_t *) y3->q;
        const HVX_Vector v_pos0 = Q6_V_vnot_V(vptr0[2]);
        HVX_Vector v_lo0, v_lo1, v_lo2, p_lo3;
        accum_q3_k_compact_half_32x4(vptr0[0], v_pos0, 0, mask_03, q0_0, q1_0, q2_0, q3_0,
                                     y0->sum_lo16[0], y1->sum_lo16[0], y2->sum_lo16[0], y3->sum_lo16[0],
                                     &v_lo0, &v_lo1, &v_lo2, &p_lo3);
        HVX_Vector v_hi0, v_hi1, v_hi2, p_hi3;
        accum_q3_k_compact_half_32x4(vptr0[1], v_pos0, 4, mask_03, q0_0 + 2, q1_0 + 2, q2_0 + 2, q3_0 + 2,
                                     y0->sum_hi16[0], y1->sum_hi16[0], y2->sum_hi16[0], y3->sum_hi16[0],
                                     &v_hi0, &v_hi1, &v_hi2, &p_hi3);
        const HVX_Vector v_sw0 = Q6_Vh_vshuff_Vh(vptr0[3]);
        v_sum_float_c0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            scale_q6_k_qf32(v_lo0, v_hi0, v_sw0, Q6_Vh_vsplat_R((int32_t) y0->ds_f16[0])), v_sum_float_c0));
        v_sum_float_c1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            scale_q6_k_qf32(v_lo1, v_hi1, v_sw0, Q6_Vh_vsplat_R((int32_t) y1->ds_f16[0])), v_sum_float_c1));
        v_sum_float_c2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            scale_q6_k_qf32(v_lo2, v_hi2, v_sw0, Q6_Vh_vsplat_R((int32_t) y2->ds_f16[0])), v_sum_float_c2));
        uint32_t p_ds3 = y3->ds_f16[0];

#if defined(__clang__)
        #pragma clang loop unroll(disable)
#endif
        for (uint32_t kt = 1; kt < n_k_tiles; kt++) {
            const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + kt * 512);
            const struct htp_q8_compact_b128 * restrict b0 = y0 + (kt >> 2);
            const struct htp_q8_compact_b128 * restrict b1 = y1 + (kt >> 2);
            const struct htp_q8_compact_b128 * restrict b2 = y2 + (kt >> 2);
            const struct htp_q8_compact_b128 * restrict b3 = y3 + (kt >> 2);
            const uint32_t sub = kt & 3u;
            const int64_t * restrict q0 = (const int64_t *) (b0->q + sub * 32u);
            const int64_t * restrict q1 = (const int64_t *) (b1->q + sub * 32u);
            const int64_t * restrict q2 = (const int64_t *) (b2->q + sub * 32u);
            const int64_t * restrict q3 = (const int64_t *) (b3->q + sub * 32u);

            const HVX_Vector p_sw = Q6_Vh_vshuff_Vh(vptr[-1]);
            v_sum_float_c3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                scale_q6_k_qf32(p_lo3, p_hi3, p_sw, Q6_Vh_vsplat_R((int32_t) p_ds3)), v_sum_float_c3));

            const HVX_Vector v_pos = Q6_V_vnot_V(vptr[2]);
            accum_q3_k_compact_half_32x4(vptr[0], v_pos, 0, mask_03, q0, q1, q2, q3,
                                         b0->sum_lo16[sub], b1->sum_lo16[sub], b2->sum_lo16[sub], b3->sum_lo16[sub],
                                         &v_lo0, &v_lo1, &v_lo2, &p_lo3);
            accum_q3_k_compact_half_32x4(vptr[1], v_pos, 4, mask_03, q0 + 2, q1 + 2, q2 + 2, q3 + 2,
                                         b0->sum_hi16[sub], b1->sum_hi16[sub], b2->sum_hi16[sub], b3->sum_hi16[sub],
                                         &v_hi0, &v_hi1, &v_hi2, &p_hi3);
            const HVX_Vector v_sw = Q6_Vh_vshuff_Vh(vptr[3]);
            v_sum_float_c0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                scale_q6_k_qf32(v_lo0, v_hi0, v_sw, Q6_Vh_vsplat_R((int32_t) b0->ds_f16[sub])), v_sum_float_c0));
            v_sum_float_c1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                scale_q6_k_qf32(v_lo1, v_hi1, v_sw, Q6_Vh_vsplat_R((int32_t) b1->ds_f16[sub])), v_sum_float_c1));
            v_sum_float_c2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                scale_q6_k_qf32(v_lo2, v_hi2, v_sw, Q6_Vh_vsplat_R((int32_t) b2->ds_f16[sub])), v_sum_float_c2));
            p_ds3 = b3->ds_f16[sub];
        }

        const HVX_Vector p_sw_last = Q6_Vh_vshuff_Vh(((const HVX_Vector *) (tile_ptr + (n_k_tiles - 1u) * 512))[3]);
        v_sum_float_c3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            scale_q6_k_qf32(p_lo3, p_hi3, p_sw_last, Q6_Vh_vsplat_R((int32_t) p_ds3)), v_sum_float_c3));
    }
#else
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (uint32_t kt = 0; kt < n_k_tiles; kt++) {
        const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + kt * 512);
        const struct htp_q8_compact_b128 * restrict b0 = y0 + (kt >> 2);
        const struct htp_q8_compact_b128 * restrict b1 = y1 + (kt >> 2);
        const struct htp_q8_compact_b128 * restrict b2 = y2 + (kt >> 2);
        const struct htp_q8_compact_b128 * restrict b3 = y3 + (kt >> 2);
        const uint32_t sub = kt & 3u;
        const int64_t * restrict q0 = (const int64_t *) (b0->q + sub * 32u);
        const int64_t * restrict q1 = (const int64_t *) (b1->q + sub * 32u);
        const int64_t * restrict q2 = (const int64_t *) (b2->q + sub * 32u);
        const int64_t * restrict q3 = (const int64_t *) (b3->q + sub * 32u);

        const HVX_Vector v_pos = Q6_V_vnot_V(vptr[2]);
        HVX_Vector v_lo0, v_lo1, v_lo2, v_lo3;
        accum_q3_k_compact_half_32x4(vptr[0], v_pos, 0, mask_03, q0, q1, q2, q3,
                                     b0->sum_lo16[sub], b1->sum_lo16[sub], b2->sum_lo16[sub], b3->sum_lo16[sub],
                                     &v_lo0, &v_lo1, &v_lo2, &v_lo3);
        HVX_Vector v_hi0, v_hi1, v_hi2, v_hi3;
        accum_q3_k_compact_half_32x4(vptr[1], v_pos, 4, mask_03, q0 + 2, q1 + 2, q2 + 2, q3 + 2,
                                     b0->sum_hi16[sub], b1->sum_hi16[sub], b2->sum_hi16[sub], b3->sum_hi16[sub],
                                     &v_hi0, &v_hi1, &v_hi2, &v_hi3);

        const HVX_Vector v_sw_shuff = Q6_Vh_vshuff_Vh(vptr[3]);
        v_sum_float_c0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            scale_q6_k_qf32(v_lo0, v_hi0, v_sw_shuff, Q6_Vh_vsplat_R((int32_t) b0->ds_f16[sub])), v_sum_float_c0));
        v_sum_float_c1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            scale_q6_k_qf32(v_lo1, v_hi1, v_sw_shuff, Q6_Vh_vsplat_R((int32_t) b1->ds_f16[sub])), v_sum_float_c1));
        v_sum_float_c2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            scale_q6_k_qf32(v_lo2, v_hi2, v_sw_shuff, Q6_Vh_vsplat_R((int32_t) b2->ds_f16[sub])), v_sum_float_c2));
        v_sum_float_c3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            scale_q6_k_qf32(v_lo3, v_hi3, v_sw_shuff, Q6_Vh_vsplat_R((int32_t) b3->ds_f16[sub])), v_sum_float_c3));
    }
#endif

    hvx_vec_store_4rows_f32(s0, s1, s2, s3, v_sum_float_c0, v_sum_float_c1, v_sum_float_c2, v_sum_float_c3,
                            valid_rows, sz0, sz1, sz2, sz3);
}

// Q2_K tiled dots operate on 1D-packed super-blocks (8 * 336 B = 2688 B = 21 * 128B aligned)
// and L1D-resident compact activations (struct htp_q8_1_s16_sb256, 384 B per 256-k super-block).
static inline HVX_Vector q2_k_sb_scale_f32(
        HVX_Vector v_isum, HVX_Vector v_msum, HVX_Vector v_d32, HVX_Vector v_m32, float d_f32) {
    uint32_t d_bits;
    memcpy(&d_bits, &d_f32, sizeof(d_bits));
    const HVX_Vector v_t = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
        Q6_Vqf32_vmpy_VsfVsf(v_d32, Q6_Vsf_equals_Vw(v_isum)),
        Q6_Vqf32_vmpy_VsfVsf(v_m32, Q6_Vsf_equals_Vw(v_msum))));
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_t, Q6_V_vsplat_R(d_bits)));
}

static void tiled_vec_dot_q2_k_32x1(const uint32_t n, float * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const float * restrict sz) {
    assert((n % 256u) == 0u);
    const uint8_t * restrict w_sb = vx;
    const struct htp_q8_1_s16_sb256 * restrict y0 = (const struct htp_q8_1_s16_sb256 *) vy;

    HVX_Vector v_sum_float = Q6_V_vzero();
    const uint32_t n_sb = n / 256u;

    for (uint32_t sb = 0; sb < n_sb; sb++, w_sb += 2688u, y0++) {
        const HVX_Vector * restrict wp = (const HVX_Vector *) w_sb;
        HVX_Vector v_isum = Q6_V_vzero();
        HVX_Vector v_msum = Q6_V_vzero();
        HVX_Vector v_dd   = Q6_V_vzero();
        const HVX_Vector mask_03     = Q6_Vb_vsplat_R(0x03);
#if __HVX_ARCH__ >= 85
        const HVX_Vector mask_000f_h = Q6_Vh_vsplat_R(0x000F);
#else
        const HVX_Vector mask_000f   = Q6_V_vsplat_R(0x0000000F);
#endif
#if defined(__clang__)
        #pragma clang loop unroll(disable)
#endif
        for (uint32_t kt = 0; kt < 8u; kt++) {
            const uint32_t off = kt * 336u;
            const uint32_t vi  = off >> 7;
            const uint32_t rem = off & 127u;
            const HVX_Vector c     = wp[vi + 2u];
            const HVX_Vector v_raw = Q6_V_valign_VVR(wp[vi + 2u + (rem > 48u ? 1u : 0u)], c, rem);
            v_dd = Q6_V_valign_VVR(Q6_V_vror_VR(v_raw, 64), v_dd, 16);

            const HVX_Vector v_h = Q6_Vh_vshuff_Vh(Q6_V_lo_W(Q6_Wuh_vunpack_Vub(v_raw)));
            v_msum = Q6_Vw_vdmpyacc_VwVhRh_sat(v_msum, Q6_Vuh_vlsr_VuhR(v_h, 4), y0->sums[kt]);

            const HVX_Vector b = wp[vi + 1u];
            const int64_t * restrict q0 = (const int64_t *) (y0->q + kt * 32u);
#if __HVX_ARCH__ >= 85
            const HVX_Vector s_lo = accum_q2_k_half_32x1(Q6_V_valign_VVR(b, wp[vi], rem), mask_03, q0);
            const HVX_Vector s_hi = accum_q2_k_half_32x1(Q6_V_valign_VVR(c, b, rem), mask_03, q0 + 2);
            v_isum = Q6_Vw_vdmpyacc_VwVhVh_sat(v_isum, Q6_Vh_vshuffe_VhVh(s_hi, s_lo), Q6_V_vand_VV(v_h, mask_000f_h));
#else
            v_isum = Q6_Vw_vdmpyacc_VwVhVh_sat(v_isum, accum_q2_k_half_32x1(Q6_V_valign_VVR(b, wp[vi], rem), mask_03, q0), Q6_V_vand_VV(v_h, mask_000f));
            v_isum = Q6_Vw_vdmpyacc_VwVhVh_sat(v_isum, accum_q2_k_half_32x1(Q6_V_valign_VVR(c, b, rem), mask_03, q0 + 2), Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(v_h, 16), mask_000f));
#endif
        }
        const HVX_VectorPair vp_dm32 = hvx_vec_f16_to_f32(v_dd);
        v_sum_float = hvx_vec_add_f32_f32(v_sum_float,
            q2_k_sb_scale_f32(v_isum, v_msum, Q6_V_lo_W(vp_dm32), Q6_V_hi_W(vp_dm32), y0->d_f32));
    }

    if (sz) {
        hvx_vec_store_u(s, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float, hvx_vmemu(sz)));
    } else {
        hvx_vec_store_u(s, valid_rows * sizeof(float), v_sum_float);
    }
}

static void tiled_vec_dot_q2_k_32x2(const uint32_t n, float * restrict s0, float * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows, const float * restrict sz0, const float * restrict sz1) {
    assert((n % 256u) == 0u);
    const uint8_t * restrict w_sb = vx;
    const struct htp_q8_1_s16_sb256 * restrict y0 = (const struct htp_q8_1_s16_sb256 *) vy0;
    const struct htp_q8_1_s16_sb256 * restrict y1 = (const struct htp_q8_1_s16_sb256 *) vy1;

    HVX_Vector v_sum_float_c0 = Q6_V_vzero();
    HVX_Vector v_sum_float_c1 = Q6_V_vzero();
    const uint32_t n_sb = n / 256u;

    for (uint32_t sb = 0; sb < n_sb; sb++, w_sb += 2688u, y0++, y1++) {
        const HVX_Vector * restrict wp = (const HVX_Vector *) w_sb;
        HVX_Vector v_isum0 = Q6_V_vzero(), v_msum0 = Q6_V_vzero();
        HVX_Vector v_isum1 = Q6_V_vzero(), v_msum1 = Q6_V_vzero();
        HVX_Vector v_dd    = Q6_V_vzero();
        const HVX_Vector mask_03     = Q6_Vb_vsplat_R(0x03);
#if __HVX_ARCH__ >= 85
        const HVX_Vector mask_000f_h = Q6_Vh_vsplat_R(0x000F);
#else
        const HVX_Vector mask_000f   = Q6_V_vsplat_R(0x0000000F);
#endif
#if defined(__clang__)
        #pragma clang loop unroll(disable)
#endif
        for (uint32_t kt = 0; kt < 8u; kt++) {
            const uint32_t off = kt * 336u;
            const uint32_t vi  = off >> 7;
            const uint32_t rem = off & 127u;
            const HVX_Vector c     = wp[vi + 2u];
            const HVX_Vector v_raw = Q6_V_valign_VVR(wp[vi + 2u + (rem > 48u ? 1u : 0u)], c, rem);
            v_dd = Q6_V_valign_VVR(Q6_V_vror_VR(v_raw, 64), v_dd, 16);

            const HVX_Vector v_h   = Q6_Vh_vshuff_Vh(Q6_V_lo_W(Q6_Wuh_vunpack_Vub(v_raw)));
            const HVX_Vector v_mn2 = Q6_Vuh_vlsr_VuhR(v_h, 4);
            v_msum0 = Q6_Vw_vdmpyacc_VwVhRh_sat(v_msum0, v_mn2, y0->sums[kt]);
            v_msum1 = Q6_Vw_vdmpyacc_VwVhRh_sat(v_msum1, v_mn2, y1->sums[kt]);

            const HVX_Vector b = wp[vi + 1u];
            const int64_t * restrict q0 = (const int64_t *) (y0->q + kt * 32u);
            const int64_t * restrict q1 = (const int64_t *) (y1->q + kt * 32u);
            HVX_Vector s0_lo, s1_lo, s0_hi, s1_hi;
            accum_q2_k_half_32x2(Q6_V_valign_VVR(b, wp[vi], rem), mask_03, q0, q1, &s0_lo, &s1_lo);
#if __HVX_ARCH__ >= 85
            accum_q2_k_half_32x2(Q6_V_valign_VVR(c, b, rem), mask_03, q0 + 2, q1 + 2, &s0_hi, &s1_hi);
            const HVX_Vector v_sc2 = Q6_V_vand_VV(v_h, mask_000f_h);
            v_isum0 = Q6_Vw_vdmpyacc_VwVhVh_sat(v_isum0, Q6_Vh_vshuffe_VhVh(s0_hi, s0_lo), v_sc2);
            v_isum1 = Q6_Vw_vdmpyacc_VwVhVh_sat(v_isum1, Q6_Vh_vshuffe_VhVh(s1_hi, s1_lo), v_sc2);
#else
            const HVX_Vector v_sc_lo = Q6_V_vand_VV(v_h, mask_000f);
            v_isum0 = Q6_Vw_vdmpyacc_VwVhVh_sat(v_isum0, s0_lo, v_sc_lo);
            v_isum1 = Q6_Vw_vdmpyacc_VwVhVh_sat(v_isum1, s1_lo, v_sc_lo);
            accum_q2_k_half_32x2(Q6_V_valign_VVR(c, b, rem), mask_03, q0 + 2, q1 + 2, &s0_hi, &s1_hi);
            const HVX_Vector v_sc_hi = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(v_h, 16), mask_000f);
            v_isum0 = Q6_Vw_vdmpyacc_VwVhVh_sat(v_isum0, s0_hi, v_sc_hi);
            v_isum1 = Q6_Vw_vdmpyacc_VwVhVh_sat(v_isum1, s1_hi, v_sc_hi);
#endif
        }
        const HVX_VectorPair vp_dm32 = hvx_vec_f16_to_f32(v_dd);
        const HVX_Vector v_d32 = Q6_V_lo_W(vp_dm32);
        const HVX_Vector v_m32 = Q6_V_hi_W(vp_dm32);
        v_sum_float_c0 = hvx_vec_add_f32_f32(v_sum_float_c0, q2_k_sb_scale_f32(v_isum0, v_msum0, v_d32, v_m32, y0->d_f32));
        v_sum_float_c1 = hvx_vec_add_f32_f32(v_sum_float_c1, q2_k_sb_scale_f32(v_isum1, v_msum1, v_d32, v_m32, y1->d_f32));
    }

    if (sz0) {
        hvx_vec_store_u(s0, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float_c0, hvx_vmemu(sz0)));
    } else {
        hvx_vec_store_u(s0, valid_rows * sizeof(float), v_sum_float_c0);
    }
    if (sz1) {
        hvx_vec_store_u(s1, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float_c1, hvx_vmemu(sz1)));
    } else {
        hvx_vec_store_u(s1, valid_rows * sizeof(float), v_sum_float_c1);
    }
}

static void tiled_vec_dot_q2_k_32x4(const uint32_t n,
        float * restrict s0, float * restrict s1, float * restrict s2, float * restrict s3,
        const void * restrict vx,
        const void * restrict vy0, const void * restrict vy1,
        const void * restrict vy2, const void * restrict vy3,
        uint32_t valid_rows,
        const float * restrict sz0, const float * restrict sz1,
        const float * restrict sz2, const float * restrict sz3) {
    assert((n % 256u) == 0u);
    const uint8_t * restrict w_sb = vx;
    const struct htp_q8_1_s16_sb256 * restrict y0 = (const struct htp_q8_1_s16_sb256 *) vy0;
    const struct htp_q8_1_s16_sb256 * restrict y1 = (const struct htp_q8_1_s16_sb256 *) vy1;
    const struct htp_q8_1_s16_sb256 * restrict y2 = (const struct htp_q8_1_s16_sb256 *) vy2;
    const struct htp_q8_1_s16_sb256 * restrict y3 = (const struct htp_q8_1_s16_sb256 *) vy3;

    HVX_Vector v_sum_float_c0 = Q6_V_vzero();
    HVX_Vector v_sum_float_c1 = Q6_V_vzero();
    HVX_Vector v_sum_float_c2 = Q6_V_vzero();
    HVX_Vector v_sum_float_c3 = Q6_V_vzero();
    const uint32_t n_sb = n / 256u;

    for (uint32_t sb = 0; sb < n_sb; sb++, w_sb += 2688u, y0++, y1++, y2++, y3++) {
        const HVX_Vector * restrict wp = (const HVX_Vector *) w_sb;
        const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);
#if __HVX_ARCH__ >= 79
        // Peel kt=0 (rem=0 -> direct wp[0..2], no valign, non-acc vdmpy) so no vzero
        // register is kept live across loop0.
        HVX_Vector v_isum0, v_msum0, v_isum1, v_msum1, v_isum2, v_msum2, v_isum3, v_msum3;
        HVX_Vector v_dd;
        {
            HVX_Vector s0_lo, s1_lo, s2_lo, s3_lo, s0_hi, s1_hi, s2_hi, s3_hi;
            accum_q2_k_half_32x4(wp[0], mask_03, (const int64_t *) y0->q, (const int64_t *) y1->q,
                                 (const int64_t *) y2->q, (const int64_t *) y3->q,
                                 &s0_lo, &s1_lo, &s2_lo, &s3_lo);
            accum_q2_k_half_32x4(wp[1], mask_03, (const int64_t *) y0->q + 2, (const int64_t *) y1->q + 2,
                                 (const int64_t *) y2->q + 2, (const int64_t *) y3->q + 2,
                                 &s0_hi, &s1_hi, &s2_hi, &s3_hi);
            const HVX_Vector p0 = Q6_Vh_vshuffe_VhVh(s0_hi, s0_lo);
            const HVX_Vector p1 = Q6_Vh_vshuffe_VhVh(s1_hi, s1_lo);
            const HVX_Vector p2 = Q6_Vh_vshuffe_VhVh(s2_hi, s2_lo);
            const HVX_Vector p3 = Q6_Vh_vshuffe_VhVh(s3_hi, s3_lo);
            const HVX_Vector v_raw0 = wp[2];
            // v_raw0[64..79] holds kt=0's 16B (d, m) fp16 pair; vror(..., 80) places it at [112..127]
            // so 7 subsequent valign(..., 16) steps shift it cleanly into [0..15] without needing vzero.
            v_dd = Q6_V_vror_VR(v_raw0, 80);
            const HVX_Vector v_h0  = Q6_Vh_vshuff_Vh(Q6_V_lo_W(Q6_Wuh_vunpack_Vub(v_raw0)));
            const HVX_Vector v_mn0 = Q6_Vuh_vlsr_VuhR(v_h0, 4);
            // Low 4 bits of each 16-bit lane via shift pair (avoids holding a mask_000f HVX reg across loop0).
            const HVX_Vector v_sc0 = Q6_Vuh_vlsr_VuhR(Q6_Vh_vasl_VhR(v_h0, 12), 12);
            v_msum0 = Q6_Vw_vdmpy_VhRh_sat(v_mn0, y0->sums[0]);
            v_msum1 = Q6_Vw_vdmpy_VhRh_sat(v_mn0, y1->sums[0]);
            v_msum2 = Q6_Vw_vdmpy_VhRh_sat(v_mn0, y2->sums[0]);
            v_msum3 = Q6_Vw_vdmpy_VhRh_sat(v_mn0, y3->sums[0]);
            v_isum0 = Q6_Vw_vdmpy_VhVh_sat(p0, v_sc0);
            v_isum1 = Q6_Vw_vdmpy_VhVh_sat(p1, v_sc0);
            v_isum2 = Q6_Vw_vdmpy_VhVh_sat(p2, v_sc0);
            v_isum3 = Q6_Vw_vdmpy_VhVh_sat(p3, v_sc0);
        }
        // Compute half0 + half1 -> pack (s_hi, s_lo) into 4 vectors BEFORE unpacking v_raw/v_h/v_sc2
        // so peak live HVX registers stay <= 32 (0 spills in Full-LTO) while halving vdmpyacc count (8 -> 4).
#if defined(__clang__)
        #pragma clang loop unroll(disable)
#endif
        for (uint32_t kt = 1u; kt < 8u; kt++) {
            const uint32_t off = kt * 336u;
            const uint32_t vi  = off >> 7;
            const uint32_t rem = off & 127u;
            const HVX_Vector b = wp[vi + 1u];
            const int64_t * restrict q0 = (const int64_t *) (y0->q + kt * 32u);
            const int64_t * restrict q1 = (const int64_t *) (y1->q + kt * 32u);
            const int64_t * restrict q2 = (const int64_t *) (y2->q + kt * 32u);
            const int64_t * restrict q3 = (const int64_t *) (y3->q + kt * 32u);
            HVX_Vector s0_lo, s1_lo, s2_lo, s3_lo;
            HVX_Vector s0_hi, s1_hi, s2_hi, s3_hi;
            accum_q2_k_half_32x4(Q6_V_valign_VVR(b, wp[vi], rem), mask_03, q0, q1, q2, q3,
                                 &s0_lo, &s1_lo, &s2_lo, &s3_lo);
            const HVX_Vector c = wp[vi + 2u];
            accum_q2_k_half_32x4(Q6_V_valign_VVR(c, b, rem), mask_03, q0 + 2, q1 + 2, q2 + 2, q3 + 2,
                                 &s0_hi, &s1_hi, &s2_hi, &s3_hi);
            const HVX_Vector p0 = Q6_Vh_vshuffe_VhVh(s0_hi, s0_lo);
            const HVX_Vector p1 = Q6_Vh_vshuffe_VhVh(s1_hi, s1_lo);
            const HVX_Vector p2 = Q6_Vh_vshuffe_VhVh(s2_hi, s2_lo);
            const HVX_Vector p3 = Q6_Vh_vshuffe_VhVh(s3_hi, s3_lo);

            const HVX_Vector v_raw = Q6_V_valign_VVR(wp[vi + 2u + (rem > 48u ? 1u : 0u)], c, rem);
            v_dd = Q6_V_valign_VVR(Q6_V_vror_VR(v_raw, 64), v_dd, 16);
            const HVX_Vector v_h   = Q6_Vh_vshuff_Vh(Q6_V_lo_W(Q6_Wuh_vunpack_Vub(v_raw)));
            const HVX_Vector v_mn2 = Q6_Vuh_vlsr_VuhR(v_h, 4);
            const HVX_Vector v_sc2 = Q6_Vuh_vlsr_VuhR(Q6_Vh_vasl_VhR(v_h, 12), 12);
            v_msum0 = Q6_Vw_vdmpyacc_VwVhRh_sat(v_msum0, v_mn2, y0->sums[kt]);
            v_msum1 = Q6_Vw_vdmpyacc_VwVhRh_sat(v_msum1, v_mn2, y1->sums[kt]);
            v_msum2 = Q6_Vw_vdmpyacc_VwVhRh_sat(v_msum2, v_mn2, y2->sums[kt]);
            v_msum3 = Q6_Vw_vdmpyacc_VwVhRh_sat(v_msum3, v_mn2, y3->sums[kt]);
            v_isum0 = Q6_Vw_vdmpyacc_VwVhVh_sat(v_isum0, p0, v_sc2);
            v_isum1 = Q6_Vw_vdmpyacc_VwVhVh_sat(v_isum1, p1, v_sc2);
            v_isum2 = Q6_Vw_vdmpyacc_VwVhVh_sat(v_isum2, p2, v_sc2);
            v_isum3 = Q6_Vw_vdmpyacc_VwVhVh_sat(v_isum3, p3, v_sc2);
        }
        uint32_t f16_one = 0x3C00u;
        __asm__ volatile("" : "+r"(f16_one));
        const HVX_VectorPair vp_dm32 = Q6_Wsf_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(v_dd), Q6_Vh_vsplat_R((int32_t) f16_one));
#else
        HVX_Vector v_isum0 = Q6_V_vzero(), v_msum0 = Q6_V_vzero();
        HVX_Vector v_isum1 = Q6_V_vzero(), v_msum1 = Q6_V_vzero();
        HVX_Vector v_isum2 = Q6_V_vzero(), v_msum2 = Q6_V_vzero();
        HVX_Vector v_isum3 = Q6_V_vzero(), v_msum3 = Q6_V_vzero();
        HVX_Vector v_dd    = Q6_V_vzero();
        const HVX_Vector mask_000f = Q6_V_vsplat_R(0x0000000F);
#if defined(__clang__)
        #pragma clang loop unroll(disable)
#endif
        for (uint32_t kt = 0u; kt < 8u; kt++) {
            const uint32_t off = kt * 336u;
            const uint32_t vi  = off >> 7;
            const uint32_t rem = off & 127u;
            const HVX_Vector c     = wp[vi + 2u];
            const HVX_Vector v_raw = Q6_V_valign_VVR(wp[vi + 2u + (rem > 48u ? 1u : 0u)], c, rem);
            v_dd = Q6_V_valign_VVR(Q6_V_vror_VR(v_raw, 64), v_dd, 16);

            const HVX_Vector v_h   = Q6_Vh_vshuff_Vh(Q6_V_lo_W(Q6_Wuh_vunpack_Vub(v_raw)));
            const HVX_Vector v_mn2 = Q6_Vuh_vlsr_VuhR(v_h, 4);
            v_msum0 = Q6_Vw_vdmpyacc_VwVhRh_sat(v_msum0, v_mn2, y0->sums[kt]);
            v_msum1 = Q6_Vw_vdmpyacc_VwVhRh_sat(v_msum1, v_mn2, y1->sums[kt]);
            v_msum2 = Q6_Vw_vdmpyacc_VwVhRh_sat(v_msum2, v_mn2, y2->sums[kt]);
            v_msum3 = Q6_Vw_vdmpyacc_VwVhRh_sat(v_msum3, v_mn2, y3->sums[kt]);

            const HVX_Vector b = wp[vi + 1u];
            const int64_t * restrict q0 = (const int64_t *) (y0->q + kt * 32u);
            const int64_t * restrict q1 = (const int64_t *) (y1->q + kt * 32u);
            const int64_t * restrict q2 = (const int64_t *) (y2->q + kt * 32u);
            const int64_t * restrict q3 = (const int64_t *) (y3->q + kt * 32u);
            HVX_Vector s0, s1, s2, s3;
            accum_q2_k_half_32x4(Q6_V_valign_VVR(b, wp[vi], rem), mask_03, q0, q1, q2, q3, &s0, &s1, &s2, &s3);
            const HVX_Vector v_sc_lo = Q6_V_vand_VV(v_h, mask_000f);
            v_isum0 = Q6_Vw_vdmpyacc_VwVhVh_sat(v_isum0, s0, v_sc_lo);
            v_isum1 = Q6_Vw_vdmpyacc_VwVhVh_sat(v_isum1, s1, v_sc_lo);
            v_isum2 = Q6_Vw_vdmpyacc_VwVhVh_sat(v_isum2, s2, v_sc_lo);
            v_isum3 = Q6_Vw_vdmpyacc_VwVhVh_sat(v_isum3, s3, v_sc_lo);
            accum_q2_k_half_32x4(Q6_V_valign_VVR(c, b, rem), mask_03, q0 + 2, q1 + 2, q2 + 2, q3 + 2, &s0, &s1, &s2, &s3);
            const HVX_Vector v_sc_hi = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(v_h, 16), mask_000f);
            v_isum0 = Q6_Vw_vdmpyacc_VwVhVh_sat(v_isum0, s0, v_sc_hi);
            v_isum1 = Q6_Vw_vdmpyacc_VwVhVh_sat(v_isum1, s1, v_sc_hi);
            v_isum2 = Q6_Vw_vdmpyacc_VwVhVh_sat(v_isum2, s2, v_sc_hi);
            v_isum3 = Q6_Vw_vdmpyacc_VwVhVh_sat(v_isum3, s3, v_sc_hi);
        }
        const HVX_VectorPair vp_dm32 = hvx_vec_f16_to_f32(v_dd);
#endif
        const HVX_Vector v_d32 = Q6_V_lo_W(vp_dm32);
        const HVX_Vector v_m32 = Q6_V_hi_W(vp_dm32);
        v_sum_float_c0 = hvx_vec_add_f32_f32(v_sum_float_c0, q2_k_sb_scale_f32(v_isum0, v_msum0, v_d32, v_m32, y0->d_f32));
        v_sum_float_c1 = hvx_vec_add_f32_f32(v_sum_float_c1, q2_k_sb_scale_f32(v_isum1, v_msum1, v_d32, v_m32, y1->d_f32));
        v_sum_float_c2 = hvx_vec_add_f32_f32(v_sum_float_c2, q2_k_sb_scale_f32(v_isum2, v_msum2, v_d32, v_m32, y2->d_f32));
        v_sum_float_c3 = hvx_vec_add_f32_f32(v_sum_float_c3, q2_k_sb_scale_f32(v_isum3, v_msum3, v_d32, v_m32, y3->d_f32));
    }

    hvx_vec_store_4rows_f32(s0, s1, s2, s3, v_sum_float_c0, v_sum_float_c1, v_sum_float_c2, v_sum_float_c3,
                            valid_rows, sz0, sz1, sz2, sz3);
}

// IQ3_XXS tiled dot products (392 B/tile, padded to 512 B in VTCM; 8 tiles = 256-k super-block).
// All 256 iq3xxs_grid entries map each byte magnitude {4,12,20,28,36,44,52,62} bijectively to 3-bit code = mag >> 3.
// Packing (c0 | (c1 << 4)) and (c2 | (c3 << 4)) compresses the entire 1 KiB grid into 4 HVX vlut32 vectors (512 B)
// plus 1 HVX vlut32 vector (128 B) mapping 4-bit (sign << 3 | code) -> uint8 (64 +/- mag), using zero VTCM scratch.
// ksigns_iq2xs[idx7] = idx7 | ((popcount(idx7) & 1) << 7) is expanded inline with 3 XOR-shifts (no 2nd LUT).
static const uint8_t iq3_xxs_vlut_tbl[5][128] __attribute__((aligned(VLEN))) = {
    // [0] p01_lo (grid idx 0..127 -> c0 | (c1 << 4))
    {
        0x00, 0x30, 0x02, 0x32, 0x04, 0x34, 0x11, 0x47, 0x13, 0x50, 0x17, 0x00, 0x20, 0x02, 0x22, 0x11,
        0x31, 0x20, 0x42, 0x22, 0x73, 0x01, 0x75, 0x03, 0x01, 0x10, 0x03, 0x12, 0x10, 0x21, 0x12, 0x30,
        0x21, 0x72, 0x25, 0x00, 0x30, 0x02, 0x32, 0x20, 0x41, 0x31, 0x54, 0x46, 0x70, 0x66, 0x00, 0x01,
        0x02, 0x05, 0x04, 0x50, 0x11, 0x20, 0x20, 0x24, 0x22, 0x46, 0x31, 0x71, 0x33, 0x05, 0x37, 0x22,
        0x51, 0x40, 0x57, 0x00, 0x75, 0x02, 0x01, 0x11, 0x07, 0x13, 0x10, 0x20, 0x12, 0x22, 0x25, 0x26,
        0x70, 0x31, 0x13, 0x42, 0x37, 0x01, 0x44, 0x03, 0x57, 0x05, 0x73, 0x10, 0x75, 0x12, 0x01, 0x21,
        0x07, 0x30, 0x32, 0x63, 0x52, 0x67, 0x35, 0x70, 0x64, 0x00, 0x10, 0x02, 0x14, 0x11, 0x16, 0x17,
        0x43, 0x20, 0x61, 0x22, 0x01, 0x37, 0x03, 0x40, 0x10, 0x55, 0x12, 0x01, 0x21, 0x10, 0x23, 0x14,
    },
    // [1] p01_hi (grid idx 128..255 -> c0 | (c1 << 4))
    {
        0x70, 0x43, 0x74, 0x70, 0x35, 0x05, 0x53, 0x10, 0x03, 0x12, 0x27, 0x30, 0x41, 0x12, 0x74, 0x41,
        0x01, 0x70, 0x03, 0x00, 0x16, 0x06, 0x45, 0x26, 0x01, 0x55, 0x10, 0x14, 0x12, 0x32, 0x21, 0x72,
        0x23, 0x02, 0x50, 0x53, 0x65, 0x10, 0x72, 0x23, 0x00, 0x27, 0x02, 0x72, 0x20, 0x02, 0x31, 0x31,
        0x44, 0x50, 0x46, 0x24, 0x01, 0x42, 0x03, 0x24, 0x10, 0x44, 0x25, 0x46, 0x52, 0x64, 0x72, 0x21,
        0x11, 0x61, 0x33, 0x17, 0x30, 0x64, 0x47, 0x30, 0x72, 0x36, 0x00, 0x44, 0x06, 0x05, 0x22, 0x52,
        0x55, 0x33, 0x14, 0x03, 0x36, 0x21, 0x63, 0x03, 0x33, 0x05, 0x60, 0x07, 0x04, 0x10, 0x17, 0x32,
        0x35, 0x52, 0x37, 0x26, 0x53, 0x40, 0x57, 0x12, 0x74, 0x45, 0x20, 0x52, 0x37, 0x00, 0x40, 0x15,
        0x60, 0x33, 0x66, 0x60, 0x07, 0x21, 0x45, 0x41, 0x04, 0x00, 0x51, 0x02, 0x64, 0x24, 0x25, 0x30,
    },
    // [2] p23_lo (grid idx 0..127 -> c2 | (c3 << 4))
    {
        0x00, 0x10, 0x00, 0x10, 0x00, 0x10, 0x00, 0x10, 0x00, 0x10, 0x00, 0x11, 0x00, 0x11, 0x00, 0x11,
        0x00, 0x11, 0x00, 0x11, 0x00, 0x12, 0x00, 0x12, 0x01, 0x12, 0x01, 0x12, 0x01, 0x12, 0x01, 0x12,
        0x01, 0x12, 0x01, 0x13, 0x01, 0x13, 0x01, 0x13, 0x01, 0x13, 0x01, 0x13, 0x01, 0x13, 0x02, 0x14,
        0x02, 0x14, 0x02, 0x14, 0x02, 0x15, 0x02, 0x15, 0x02, 0x15, 0x02, 0x15, 0x02, 0x16, 0x02, 0x17,
        0x02, 0x17, 0x02, 0x20, 0x02, 0x20, 0x03, 0x20, 0x03, 0x20, 0x03, 0x20, 0x03, 0x20, 0x03, 0x20,
        0x03, 0x20, 0x04, 0x20, 0x04, 0x21, 0x04, 0x21, 0x04, 0x21, 0x04, 0x21, 0x04, 0x21, 0x05, 0x21,
        0x05, 0x21, 0x05, 0x21, 0x05, 0x21, 0x06, 0x21, 0x06, 0x22, 0x07, 0x22, 0x07, 0x22, 0x07, 0x22,
        0x07, 0x22, 0x07, 0x22, 0x10, 0x22, 0x10, 0x22, 0x10, 0x22, 0x10, 0x23, 0x10, 0x23, 0x10, 0x23,
    },
    // [3] p23_hi (grid idx 128..255 -> c2 | (c3 << 4))
    {
        0x23, 0x45, 0x23, 0x45, 0x24, 0x47, 0x24, 0x47, 0x25, 0x47, 0x25, 0x47, 0x25, 0x50, 0x25, 0x50,
        0x27, 0x50, 0x27, 0x51, 0x27, 0x51, 0x27, 0x51, 0x30, 0x51, 0x30, 0x52, 0x30, 0x52, 0x30, 0x52,
        0x30, 0x53, 0x30, 0x53, 0x30, 0x54, 0x30, 0x54, 0x31, 0x54, 0x31, 0x54, 0x31, 0x55, 0x31, 0x55,
        0x31, 0x56, 0x31, 0x57, 0x32, 0x57, 0x32, 0x60, 0x32, 0x60, 0x32, 0x60, 0x32, 0x60, 0x32, 0x61,
        0x33, 0x61, 0x33, 0x62, 0x34, 0x62, 0x34, 0x63, 0x34, 0x63, 0x35, 0x64, 0x35, 0x65, 0x35, 0x65,
        0x35, 0x66, 0x36, 0x67, 0x36, 0x67, 0x36, 0x70, 0x37, 0x70, 0x37, 0x70, 0x40, 0x70, 0x40, 0x70,
        0x40, 0x70, 0x40, 0x71, 0x40, 0x71, 0x40, 0x72, 0x41, 0x72, 0x42, 0x72, 0x42, 0x73, 0x42, 0x73,
        0x42, 0x73, 0x42, 0x73, 0x43, 0x74, 0x43, 0x74, 0x44, 0x75, 0x44, 0x75, 0x44, 0x75, 0x45, 0x76,
    },
    // [4] u8_lut (idx 0..15 -> 64 +/- mag in [2..126] at even bytes 0..30 for vlut32 Rt=0)
    {
        0x44, 0x00, 0x4c, 0x00, 0x54, 0x00, 0x5c, 0x00, 0x64, 0x00, 0x6c, 0x00, 0x74, 0x00, 0x7e, 0x00,
        0x3c, 0x00, 0x34, 0x00, 0x2c, 0x00, 0x24, 0x00, 0x1c, 0x00, 0x14, 0x00, 0x0c, 0x00, 0x02, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    },
};

static inline void iq3_xxs_decode_4g_codes(
        HVX_Vector v_qs, const HVX_Vector * restrict lut, int shuff_mode,
        HVX_Vector * g0, HVX_Vector * g1, HVX_Vector * g2, HVX_Vector * g3) {
    // 4-chain ILP (p01_a/b + p23_a/b) hides vlut32 latency across v73..v85.
    const HVX_Vector p01_lo = lut[0];
    const HVX_Vector p01_hi = lut[1];
    const HVX_Vector p23_lo = lut[2];
    const HVX_Vector p23_hi = lut[3];

    HVX_Vector p01_a = Q6_Vb_vlut32_VbVbI(v_qs, p01_lo, 0);
    HVX_Vector p01_b = Q6_Vb_vlut32_VbVbI(v_qs, p01_hi, 4);
    HVX_Vector p23_a = Q6_Vb_vlut32_VbVbI(v_qs, p23_lo, 0);
    HVX_Vector p23_b = Q6_Vb_vlut32_VbVbI(v_qs, p23_hi, 4);

    p01_a = Q6_Vb_vlut32or_VbVbVbI(p01_a, v_qs, p01_lo, 1);
    p01_b = Q6_Vb_vlut32or_VbVbVbI(p01_b, v_qs, p01_hi, 5);
    p23_a = Q6_Vb_vlut32or_VbVbVbI(p23_a, v_qs, p23_lo, 1);
    p23_b = Q6_Vb_vlut32or_VbVbVbI(p23_b, v_qs, p23_hi, 5);

    p01_a = Q6_Vb_vlut32or_VbVbVbI(p01_a, v_qs, p01_lo, 2);
    p01_b = Q6_Vb_vlut32or_VbVbVbI(p01_b, v_qs, p01_hi, 6);
    p23_a = Q6_Vb_vlut32or_VbVbVbI(p23_a, v_qs, p23_lo, 2);
    p23_b = Q6_Vb_vlut32or_VbVbVbI(p23_b, v_qs, p23_hi, 6);

    p01_a = Q6_Vb_vlut32or_VbVbVbI(p01_a, v_qs, p01_lo, 3);
    p01_b = Q6_Vb_vlut32or_VbVbVbI(p01_b, v_qs, p01_hi, 7);
    p23_a = Q6_Vb_vlut32or_VbVbVbI(p23_a, v_qs, p23_lo, 3);
    p23_b = Q6_Vb_vlut32or_VbVbVbI(p23_b, v_qs, p23_hi, 7);

    const HVX_Vector p01 = Q6_V_vor_VV(p01_a, p01_b);
    const HVX_Vector p23 = Q6_V_vor_VV(p23_a, p23_b);
    const HVX_Vector m07 = Q6_Vb_vsplat_R(0x07);
    const HVX_VectorPair u01 = Q6_W_vshuff_VVR(Q6_Vub_vlsr_VubR(p01, 4), Q6_V_vand_VV(p01, m07), -1);
    const HVX_VectorPair u23 = Q6_W_vshuff_VVR(Q6_Vub_vlsr_VubR(p23, 4), Q6_V_vand_VV(p23, m07), -1);

    // shuff_mode = -2: [c0, c1, c2, c3] per row (HVX vrmpy); -1: [c0, c2, c1, c3] (HMX vlut16)
    const HVX_VectorPair g01 = Q6_W_vshuff_VVR(Q6_V_lo_W(u23), Q6_V_lo_W(u01), shuff_mode);
    const HVX_VectorPair g23 = Q6_W_vshuff_VVR(Q6_V_hi_W(u23), Q6_V_hi_W(u01), shuff_mode);
    *g0 = Q6_V_lo_W(g01);
    *g1 = Q6_V_hi_W(g01);
    *g2 = Q6_V_lo_W(g23);
    *g3 = Q6_V_hi_W(g23);
}

static inline HVX_Vector iq3_xxs_expand_signs32(HVX_Vector v_aux) {
    const HVX_Vector m7f = Q6_V_vsplat_R(0x0000007F);
    const HVX_Vector b0  = Q6_V_vand_VV(v_aux, m7f);
    const HVX_Vector b1  = Q6_Vw_vasl_VwR(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(v_aux, 7),  m7f), 8);
    const HVX_Vector b2  = Q6_Vw_vasl_VwR(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(v_aux, 14), m7f), 16);
    const HVX_Vector b3  = Q6_Vw_vasl_VwR(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(v_aux, 21), m7f), 24);
    const HVX_Vector v_s7 = Q6_V_vor_VV(Q6_V_vor_VV(b0, b1), Q6_V_vor_VV(b2, b3));
    HVX_Vector v_p = Q6_V_vxor_VV(v_s7, Q6_Vub_vlsr_VubR(v_s7, 4));
    v_p = Q6_V_vxor_VV(v_p, Q6_Vub_vlsr_VubR(v_p, 2));
    v_p = Q6_V_vxor_VV(v_p, Q6_Vub_vlsr_VubR(v_p, 1));
    return Q6_V_vandor_VQR(v_s7, Q6_Q_vand_VR(v_p, 0x01010101u), (int32_t) 0x80808080u);
}

static inline HVX_Vector iq3_xxs_load_d_f32(const uint8_t * restrict sb) {
    HVX_Vector v_d_hf = Q6_V_vzero();
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        v_d_hf = Q6_V_valign_VVR(hvx_vmem(sb + j * 512 + 384), v_d_hf, 8);
    }
    return Q6_V_lo_W(hvx_vec_f16_to_f32(Q6_V_vror_VR(v_d_hf, 64)));
}

static inline HVX_Vector iq3_xxs_tile_ls2(HVX_Vector v_aux) {
    return Q6_Vw_vasl_VwR(Q6_Vuw_vlsr_VuwR(v_aux, 28), 1);
}

// Replicate byte 0/1 (half=0) or byte 2/3 (half=1) of each word of v_signs32 to all 4 bytes of that word.
static inline void iq3_xxs_broadcast_sign_pair(
        HVX_Vector v_signs32, int half, HVX_Vector * sb_even, HVX_Vector * sb_odd) {
    const HVX_Vector t_even = Q6_Vb_vshuffe_VbVb(v_signs32, v_signs32); // [b0, b0, b2, b2]
    const HVX_Vector t_odd  = Q6_Vb_vshuffo_VbVb(v_signs32, v_signs32); // [b1, b1, b3, b3]
    if (half == 0) {
        *sb_even = Q6_Vh_vshuffe_VhVh(t_even, t_even); // [b0, b0, b0, b0] -> g=0,1
        *sb_odd  = Q6_Vh_vshuffe_VhVh(t_odd,  t_odd);  // [b1, b1, b1, b1] -> g=2,3
    } else {
        *sb_even = Q6_Vh_vshuffo_VhVh(t_even, t_even); // [b2, b2, b2, b2] -> g=4,5
        *sb_odd  = Q6_Vh_vshuffo_VhVh(t_odd,  t_odd);  // [b3, b3, b3, b3] -> g=6,7
    }
}

static inline void iq3_xxs_accum_4g_32x1(
        HVX_Vector v_qs, HVX_Vector v_signs32, int half,
        const HVX_Vector * restrict lut, const int32_t * restrict q0, HVX_Vector * s0) {
    HVX_Vector c0, c1, c2, c3, sb01, sb23;
    iq3_xxs_decode_4g_codes(v_qs, lut, -2, &c0, &c1, &c2, &c3);
    iq3_xxs_broadcast_sign_pair(v_signs32, half, &sb01, &sb23);
    const HVX_Vector u8_lut = lut[4];
    HVX_Vector w0 = Q6_Vb_vlut32_VbVbI(Q6_V_vandor_VQR(c0, Q6_Q_vand_VR(sb01, 0x08040201u), 0x08080808), u8_lut, 0);
    HVX_Vector w1 = Q6_Vb_vlut32_VbVbI(Q6_V_vandor_VQR(c1, Q6_Q_vand_VR(sb01, 0x80402010u), 0x08080808), u8_lut, 0);
    HVX_Vector w2 = Q6_Vb_vlut32_VbVbI(Q6_V_vandor_VQR(c2, Q6_Q_vand_VR(sb23, 0x08040201u), 0x08080808), u8_lut, 0);
    HVX_Vector w3 = Q6_Vb_vlut32_VbVbI(Q6_V_vandor_VQR(c3, Q6_Q_vand_VR(sb23, 0x80402010u), 0x08080808), u8_lut, 0);
    HVX_Vector acc = *s0;
    acc = Q6_Vw_vrmpyacc_VwVubRb(acc, w0, q0[0]);
    acc = Q6_Vw_vrmpyacc_VwVubRb(acc, w1, q0[1]);
    acc = Q6_Vw_vrmpyacc_VwVubRb(acc, w2, q0[2]);
    acc = Q6_Vw_vrmpyacc_VwVubRb(acc, w3, q0[3]);
    *s0 = acc;
}

static inline void iq3_xxs_accum_4g_32x2(
        HVX_Vector v_qs, HVX_Vector v_signs32, int half,
        const HVX_Vector * restrict lut,
        const int32_t * restrict q0, const int32_t * restrict q1,
        HVX_Vector * s0, HVX_Vector * s1) {
    HVX_Vector c0, c1, c2, c3, sb01, sb23;
    iq3_xxs_decode_4g_codes(v_qs, lut, -2, &c0, &c1, &c2, &c3);
    iq3_xxs_broadcast_sign_pair(v_signs32, half, &sb01, &sb23);
    const HVX_Vector u8_lut = lut[4];
    HVX_Vector a0 = *s0, a1 = *s1;
    HVX_Vector w0 = Q6_Vb_vlut32_VbVbI(Q6_V_vandor_VQR(c0, Q6_Q_vand_VR(sb01, 0x08040201u), 0x08080808), u8_lut, 0);
    a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, w0, q0[0]); a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, w0, q1[0]);
    HVX_Vector w1 = Q6_Vb_vlut32_VbVbI(Q6_V_vandor_VQR(c1, Q6_Q_vand_VR(sb01, 0x80402010u), 0x08080808), u8_lut, 0);
    a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, w1, q0[1]); a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, w1, q1[1]);
    HVX_Vector w2 = Q6_Vb_vlut32_VbVbI(Q6_V_vandor_VQR(c2, Q6_Q_vand_VR(sb23, 0x08040201u), 0x08080808), u8_lut, 0);
    a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, w2, q0[2]); a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, w2, q1[2]);
    HVX_Vector w3 = Q6_Vb_vlut32_VbVbI(Q6_V_vandor_VQR(c3, Q6_Q_vand_VR(sb23, 0x80402010u), 0x08080808), u8_lut, 0);
    a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, w3, q0[3]); a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, w3, q1[3]);
    *s0 = a0; *s1 = a1;
}

static inline void iq3_xxs_accum_4g_32x4(
        HVX_Vector v_qs, HVX_Vector v_signs32, int half,
        const HVX_Vector * restrict lut,
        const int32_t * restrict q0, const int32_t * restrict q1,
        const int32_t * restrict q2, const int32_t * restrict q3,
        HVX_Vector * s0, HVX_Vector * s1, HVX_Vector * s2, HVX_Vector * s3) {
    HVX_Vector c0, c1, c2, c3, sb01, sb23;
    iq3_xxs_decode_4g_codes(v_qs, lut, -2, &c0, &c1, &c2, &c3);
    iq3_xxs_broadcast_sign_pair(v_signs32, half, &sb01, &sb23);
    const HVX_Vector u8_lut = lut[4];
    HVX_Vector a0 = *s0, a1 = *s1, a2 = *s2, a3 = *s3;
    HVX_Vector w;
    w = Q6_Vb_vlut32_VbVbI(Q6_V_vandor_VQR(c0, Q6_Q_vand_VR(sb01, 0x08040201u), 0x08080808), u8_lut, 0);
    a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, w, q0[0]); a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, w, q1[0]);
    a2 = Q6_Vw_vrmpyacc_VwVubRb(a2, w, q2[0]); a3 = Q6_Vw_vrmpyacc_VwVubRb(a3, w, q3[0]);
    w = Q6_Vb_vlut32_VbVbI(Q6_V_vandor_VQR(c1, Q6_Q_vand_VR(sb01, 0x80402010u), 0x08080808), u8_lut, 0);
    a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, w, q0[1]); a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, w, q1[1]);
    a2 = Q6_Vw_vrmpyacc_VwVubRb(a2, w, q2[1]); a3 = Q6_Vw_vrmpyacc_VwVubRb(a3, w, q3[1]);
    w = Q6_Vb_vlut32_VbVbI(Q6_V_vandor_VQR(c2, Q6_Q_vand_VR(sb23, 0x08040201u), 0x08080808), u8_lut, 0);
    a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, w, q0[2]); a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, w, q1[2]);
    a2 = Q6_Vw_vrmpyacc_VwVubRb(a2, w, q2[2]); a3 = Q6_Vw_vrmpyacc_VwVubRb(a3, w, q3[2]);
    w = Q6_Vb_vlut32_VbVbI(Q6_V_vandor_VQR(c3, Q6_Q_vand_VR(sb23, 0x80402010u), 0x08080808), u8_lut, 0);
    a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, w, q0[3]); a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, w, q1[3]);
    a2 = Q6_Vw_vrmpyacc_VwVubRb(a2, w, q2[3]); a3 = Q6_Vw_vrmpyacc_VwVubRb(a3, w, q3[3]);
    *s0 = a0; *s1 = a1; *s2 = a2; *s3 = a3;
}

static __attribute__((noinline)) void iq3_xxs_sb_32x1(
        const uint8_t * restrict sb,
        const struct htp_q8_compact_b128 * restrict y_sb,
        HVX_Vector * sf_out) {
    const HVX_Vector * restrict lut = (const HVX_Vector *) iq3_xxs_vlut_tbl;
    HVX_Vector sf0 = Q6_V_vzero();

#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (int kt = 0; kt < 8; ++kt) {
        const HVX_Vector * restrict vptr = (const HVX_Vector *) (sb + kt * 512);
        const struct htp_q8_compact_b128 * restrict b0 = y_sb + (kt >> 2);
        const uint32_t sub = (uint32_t) (kt & 3);
        const int32_t * restrict q0 = (const int32_t *) (b0->q + sub * 32u);

        const HVX_Vector v_signs32 = iq3_xxs_expand_signs32(vptr[2]);
        HVX_Vector s0 = Q6_V_vsplat_R(-(b0->sum_x8[sub] << 3));
        iq3_xxs_accum_4g_32x1(vptr[0], v_signs32, 0, lut, q0,     &s0);
        iq3_xxs_accum_4g_32x1(vptr[1], v_signs32, 1, lut, q0 + 4, &s0);

        const HVX_Vector v_i0 = Q6_Vw_vmpyieacc_VwVwVuh(s0, s0, iq3_xxs_tile_ls2(vptr[2]));
        sf0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_i0), q3_k_compact_da_f32(b0->ds_f16[sub])), sf0));
    }

    sf_out[0] = sf0;
}

static __attribute__((noinline)) void iq3_xxs_sb_32x2(
        const uint8_t * restrict sb,
        const struct htp_q8_compact_b128 * restrict y_sb0,
        const struct htp_q8_compact_b128 * restrict y_sb1,
        HVX_Vector * sf_out) {
    const HVX_Vector * restrict lut = (const HVX_Vector *) iq3_xxs_vlut_tbl;
    HVX_Vector sf0 = Q6_V_vzero();
    HVX_Vector sf1 = Q6_V_vzero();

#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (int kt = 0; kt < 8; ++kt) {
        const HVX_Vector * restrict vptr = (const HVX_Vector *) (sb + kt * 512);
        const struct htp_q8_compact_b128 * restrict b0 = y_sb0 + (kt >> 2);
        const struct htp_q8_compact_b128 * restrict b1 = y_sb1 + (kt >> 2);
        const uint32_t sub = (uint32_t) (kt & 3);
        const int32_t * restrict q0 = (const int32_t *) (b0->q + sub * 32u);
        const int32_t * restrict q1 = (const int32_t *) (b1->q + sub * 32u);

        const HVX_Vector v_signs32 = iq3_xxs_expand_signs32(vptr[2]);
        HVX_Vector s0 = Q6_V_vsplat_R(-(b0->sum_x8[sub] << 3));
        HVX_Vector s1 = Q6_V_vsplat_R(-(b1->sum_x8[sub] << 3));
        iq3_xxs_accum_4g_32x2(vptr[0], v_signs32, 0, lut, q0,     q1,     &s0, &s1);
        iq3_xxs_accum_4g_32x2(vptr[1], v_signs32, 1, lut, q0 + 4, q1 + 4, &s0, &s1);

        const HVX_Vector v_ls2 = iq3_xxs_tile_ls2(vptr[2]);
        const HVX_VectorPair da01 = q3_k_compact_da_f32_pair(b0->ds_f16[sub], b1->ds_f16[sub]);
        sf0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vw_vmpyieacc_VwVwVuh(s0, s0, v_ls2)), Q6_V_lo_W(da01)), sf0));
        sf1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vw_vmpyieacc_VwVwVuh(s1, s1, v_ls2)), Q6_V_hi_W(da01)), sf1));
    }

    sf_out[0] = sf0;
    sf_out[1] = sf1;
}

static __attribute__((noinline)) void iq3_xxs_sb_32x4(
        const uint8_t * restrict sb,
        const struct htp_q8_compact_b128 * restrict y_sb0,
        const struct htp_q8_compact_b128 * restrict y_sb1,
        const struct htp_q8_compact_b128 * restrict y_sb2,
        const struct htp_q8_compact_b128 * restrict y_sb3,
        HVX_Vector * sf_out) {
    const HVX_Vector * restrict lut = (const HVX_Vector *) iq3_xxs_vlut_tbl;
    // Loop-carried IEEE Vsf accumulators (immune to LLVM 21 Vqf32 stack-spill tag loss).
    HVX_Vector sf0 = Q6_V_vzero();
    HVX_Vector sf1 = Q6_V_vzero();
    HVX_Vector sf2 = Q6_V_vzero();
    HVX_Vector sf3 = Q6_V_vzero();

#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (int kt = 0; kt < 8; ++kt) {
        const HVX_Vector * restrict vptr = (const HVX_Vector *) (sb + kt * 512);
        const struct htp_q8_compact_b128 * restrict b0 = y_sb0 + (kt >> 2);
        const struct htp_q8_compact_b128 * restrict b1 = y_sb1 + (kt >> 2);
        const struct htp_q8_compact_b128 * restrict b2 = y_sb2 + (kt >> 2);
        const struct htp_q8_compact_b128 * restrict b3 = y_sb3 + (kt >> 2);
        const uint32_t sub = (uint32_t) (kt & 3);
        const int32_t * restrict q0 = (const int32_t *) (b0->q + sub * 32u);
        const int32_t * restrict q1 = (const int32_t *) (b1->q + sub * 32u);
        const int32_t * restrict q2 = (const int32_t *) (b2->q + sub * 32u);
        const int32_t * restrict q3 = (const int32_t *) (b3->q + sub * 32u);

        const HVX_Vector v_signs32 = iq3_xxs_expand_signs32(vptr[2]);
        HVX_Vector s0 = Q6_V_vsplat_R(-(b0->sum_x8[sub] << 3));
        HVX_Vector s1 = Q6_V_vsplat_R(-(b1->sum_x8[sub] << 3));
        HVX_Vector s2 = Q6_V_vsplat_R(-(b2->sum_x8[sub] << 3));
        HVX_Vector s3 = Q6_V_vsplat_R(-(b3->sum_x8[sub] << 3));
        iq3_xxs_accum_4g_32x4(vptr[0], v_signs32, 0, lut, q0,     q1,     q2,     q3,     &s0, &s1, &s2, &s3);
        iq3_xxs_accum_4g_32x4(vptr[1], v_signs32, 1, lut, q0 + 4, q1 + 4, q2 + 4, q3 + 4, &s0, &s1, &s2, &s3);

        const HVX_Vector v_ls2 = iq3_xxs_tile_ls2(vptr[2]);
        const HVX_VectorPair da01 = q3_k_compact_da_f32_pair(b0->ds_f16[sub], b1->ds_f16[sub]);
        sf0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vw_vmpyieacc_VwVwVuh(s0, s0, v_ls2)), Q6_V_lo_W(da01)), sf0));
        sf1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vw_vmpyieacc_VwVwVuh(s1, s1, v_ls2)), Q6_V_hi_W(da01)), sf1));
        const HVX_VectorPair da23 = q3_k_compact_da_f32_pair(b2->ds_f16[sub], b3->ds_f16[sub]);
        sf2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vw_vmpyieacc_VwVwVuh(s2, s2, v_ls2)), Q6_V_lo_W(da23)), sf2));
        sf3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vw_vmpyieacc_VwVwVuh(s3, s3, v_ls2)), Q6_V_hi_W(da23)), sf3));
    }

    sf_out[0] = sf0;
    sf_out[1] = sf1;
    sf_out[2] = sf2;
    sf_out[3] = sf3;
}

static void tiled_vec_dot_iq3_xxs_32x1(
        const uint32_t n, float * restrict s,
        const void * restrict vx, const void * restrict vy,
        uint32_t valid_rows, const float * restrict sz) {
    assert((n % 256u) == 0u);
    const uint8_t * restrict sb = (const uint8_t *) vx;
    const struct htp_q8_compact_b128 * restrict y_sb = (const struct htp_q8_compact_b128 *) vy;
    const uint32_t n_sb = n / 256u;

    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector sf[1] __attribute__((aligned(128)));

    for (uint32_t i = 0; i < n_sb; ++i, sb += 8u * 512u, y_sb += 2) {
        iq3_xxs_sb_32x1(sb, y_sb, sf);
        const HVX_Vector v_dq = hvx_vec_mul_f32_f32(iq3_xxs_load_d_f32(sb), hvx_vec_splat_f32(0.25f));
        acc0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sf[0], v_dq), acc0));
    }

    if (sz) {
        hvx_vec_store_u(s, valid_rows * sizeof(float), hvx_vec_add_f32_f32(acc0, hvx_vmemu(sz)));
    } else {
        hvx_vec_store_u(s, valid_rows * sizeof(float), acc0);
    }
}

static void tiled_vec_dot_iq3_xxs_32x2(
        const uint32_t n, float * restrict s0, float * restrict s1,
        const void * restrict vx, const void * restrict vy0, const void * restrict vy1,
        uint32_t valid_rows, const float * restrict sz0, const float * restrict sz1) {
    assert((n % 256u) == 0u);
    const uint8_t * restrict sb = (const uint8_t *) vx;
    const struct htp_q8_compact_b128 * restrict y_sb0 = (const struct htp_q8_compact_b128 *) vy0;
    const struct htp_q8_compact_b128 * restrict y_sb1 = (const struct htp_q8_compact_b128 *) vy1;
    const uint32_t n_sb = n / 256u;

    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector acc1 = Q6_V_vzero();
    HVX_Vector sf[2] __attribute__((aligned(128)));

    for (uint32_t i = 0; i < n_sb; ++i, sb += 8u * 512u, y_sb0 += 2, y_sb1 += 2) {
        iq3_xxs_sb_32x2(sb, y_sb0, y_sb1, sf);
        const HVX_Vector v_dq = hvx_vec_mul_f32_f32(iq3_xxs_load_d_f32(sb), hvx_vec_splat_f32(0.25f));
        acc0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sf[0], v_dq), acc0));
        acc1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sf[1], v_dq), acc1));
    }

    if (sz0) {
        hvx_vec_store_u(s0, valid_rows * sizeof(float), hvx_vec_add_f32_f32(acc0, hvx_vmemu(sz0)));
    } else {
        hvx_vec_store_u(s0, valid_rows * sizeof(float), acc0);
    }
    if (sz1) {
        hvx_vec_store_u(s1, valid_rows * sizeof(float), hvx_vec_add_f32_f32(acc1, hvx_vmemu(sz1)));
    } else {
        hvx_vec_store_u(s1, valid_rows * sizeof(float), acc1);
    }
}

static void tiled_vec_dot_iq3_xxs_32x4(
        const uint32_t n,
        float * restrict s0, float * restrict s1, float * restrict s2, float * restrict s3,
        const void * restrict vx,
        const void * restrict vy0, const void * restrict vy1,
        const void * restrict vy2, const void * restrict vy3,
        uint32_t valid_rows,
        const float * restrict sz0, const float * restrict sz1,
        const float * restrict sz2, const float * restrict sz3) {
    assert((n % 256u) == 0u);
    const uint8_t * restrict sb = (const uint8_t *) vx;
    const struct htp_q8_compact_b128 * restrict y_sb0 = (const struct htp_q8_compact_b128 *) vy0;
    const struct htp_q8_compact_b128 * restrict y_sb1 = (const struct htp_q8_compact_b128 *) vy1;
    const struct htp_q8_compact_b128 * restrict y_sb2 = (const struct htp_q8_compact_b128 *) vy2;
    const struct htp_q8_compact_b128 * restrict y_sb3 = (const struct htp_q8_compact_b128 *) vy3;
    const uint32_t n_sb = n / 256u;

    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector acc1 = Q6_V_vzero();
    HVX_Vector acc2 = Q6_V_vzero();
    HVX_Vector acc3 = Q6_V_vzero();
    HVX_Vector sf[4] __attribute__((aligned(128)));

    for (uint32_t i = 0; i < n_sb; ++i, sb += 8u * 512u, y_sb0 += 2, y_sb1 += 2, y_sb2 += 2, y_sb3 += 2) {
        iq3_xxs_sb_32x4(sb, y_sb0, y_sb1, y_sb2, y_sb3, sf);
        const HVX_Vector v_dq = hvx_vec_mul_f32_f32(iq3_xxs_load_d_f32(sb), hvx_vec_splat_f32(0.25f));
        acc0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sf[0], v_dq), acc0));
        acc1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sf[1], v_dq), acc1));
        acc2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sf[2], v_dq), acc2));
        acc3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sf[3], v_dq), acc3));
    }

    hvx_vec_store_4rows_f32(s0, s1, s2, s3, acc0, acc1, acc2, acc3,
                            valid_rows, sz0, sz1, sz2, sz3);
}

// One Q2_0 weight tile covers 64 k: act tiles 2 * kt and 2 * kt + 1, each 32 k wide (Q8_1)
static void tiled_vec_dot_q2_0_32x1(const uint32_t n, float * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const float * restrict sz) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y_q = vy;

    HVX_Vector v_sum_float = Q6_V_vzero();
    HVX_Vector v_one_f16   = hvx_vec_splat_f16(1.0);

    uint32_t n_weight_tiles = n / HTP_MM_WEIGHT_TILE_K_Q2_0;
    for (uint32_t kt = 0; kt < n_weight_tiles; kt++) {
        const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + kt * HTP_MM_WEIGHT_ALIGNED_TILE_SIZE_Q2_0);
        HVX_Vector v_tile_qf = Q6_V_vzero();

        #pragma unroll
        for (int half = 0; half < 2; half++) {
            const HVX_Vector * restrict v_act = (const HVX_Vector *) (y_q + (2 * kt + half) * HTP_MM_ACT_TILE_SIZE_Q8_1);

            HVX_Vector v_sum_sf = Q6_Vsf_equals_Vw(accum_q2_0_32x1(vptr + 2 * half, v_act));
            HVX_Vector v_da_sf  = Q6_V_lo_W(hvx_vec_f16_to_f32_shuff(v_act[8]));
            HVX_Vector v_sa_qf  = Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(v_act[9], v_one_f16));
            HVX_Vector v_h_qf   = Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_sum_sf, v_da_sf), v_sa_qf);
            v_tile_qf = (half == 0) ? v_h_qf : Q6_Vqf32_vadd_Vqf32Vqf32(v_tile_qf, v_h_qf);
        }

        HVX_Vector v_dw_sf = Q6_V_lo_W(hvx_vec_f16_to_f32(vptr[4]));
        v_sum_float = hvx_vec_add_f32_f32(v_sum_float, hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vqf32(v_tile_qf), v_dw_sf));
    }

    if (sz) {
        hvx_vec_store_u(s, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float, hvx_vmemu(sz)));
    } else {
        hvx_vec_store_u(s, valid_rows * sizeof(float), v_sum_float);
    }
}

static void tiled_vec_dot_q2_0_32x2(const uint32_t n, float * restrict s0, float * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows, const float * restrict sz0, const float * restrict sz1) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y0_q = vy0;
    const uint8_t * restrict y1_q = vy1;

    HVX_Vector v_sum_float_c0 = Q6_V_vzero();
    HVX_Vector v_sum_float_c1 = Q6_V_vzero();
    HVX_Vector v_one_f16      = hvx_vec_splat_f16(1.0);

    uint32_t n_weight_tiles = n / HTP_MM_WEIGHT_TILE_K_Q2_0;
    for (uint32_t kt = 0; kt < n_weight_tiles; kt++) {
        const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + kt * HTP_MM_WEIGHT_ALIGNED_TILE_SIZE_Q2_0);
        HVX_Vector v_tile_qf_c0 = Q6_V_vzero();
        HVX_Vector v_tile_qf_c1 = Q6_V_vzero();

        #pragma unroll
        for (int half = 0; half < 2; half++) {
            const HVX_Vector * restrict v_act0 = (const HVX_Vector *) (y0_q + (2 * kt + half) * HTP_MM_ACT_TILE_SIZE_Q8_1);
            const HVX_Vector * restrict v_act1 = (const HVX_Vector *) (y1_q + (2 * kt + half) * HTP_MM_ACT_TILE_SIZE_Q8_1);

            HVX_Vector v_sum_c0, v_sum_c1;
            accum_q2_0_32x2(vptr + 2 * half, v_act0, v_act1, &v_sum_c0, &v_sum_c1);

            HVX_Vector v_da_sf_c0 = Q6_V_lo_W(hvx_vec_f16_to_f32_shuff(v_act0[8]));
            HVX_Vector v_da_sf_c1 = Q6_V_lo_W(hvx_vec_f16_to_f32_shuff(v_act1[8]));
            HVX_Vector v_sa_qf_c0 = Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(v_act0[9], v_one_f16));
            HVX_Vector v_sa_qf_c1 = Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(v_act1[9], v_one_f16));

            HVX_Vector v_h_qf_c0 = Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_sum_c0), v_da_sf_c0), v_sa_qf_c0);
            HVX_Vector v_h_qf_c1 = Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_sum_c1), v_da_sf_c1), v_sa_qf_c1);

            v_tile_qf_c0 = (half == 0) ? v_h_qf_c0 : Q6_Vqf32_vadd_Vqf32Vqf32(v_tile_qf_c0, v_h_qf_c0);
            v_tile_qf_c1 = (half == 0) ? v_h_qf_c1 : Q6_Vqf32_vadd_Vqf32Vqf32(v_tile_qf_c1, v_h_qf_c1);
        }

        HVX_Vector v_dw_sf = Q6_V_lo_W(hvx_vec_f16_to_f32(vptr[4]));
        v_sum_float_c0 = hvx_vec_add_f32_f32(v_sum_float_c0, hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vqf32(v_tile_qf_c0), v_dw_sf));
        v_sum_float_c1 = hvx_vec_add_f32_f32(v_sum_float_c1, hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vqf32(v_tile_qf_c1), v_dw_sf));
    }

    if (sz0) {
        hvx_vec_store_u(s0, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float_c0, hvx_vmemu(sz0)));
    } else {
        hvx_vec_store_u(s0, valid_rows * sizeof(float), v_sum_float_c0);
    }
    if (sz1) {
        hvx_vec_store_u(s1, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float_c1, hvx_vmemu(sz1)));
    } else {
        hvx_vec_store_u(s1, valid_rows * sizeof(float), v_sum_float_c1);
    }
}

static void tiled_vec_dot_iq4nl_32x1(const uint32_t n, float * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const float * restrict sz) {
    const uint8_t * restrict tile_ptr = vx;
    const struct htp_q8_compact_b128 * restrict y0 = (const struct htp_q8_compact_b128 *) vy;

#if __HVX_ARCH__ >= 79
    HVX_Vector v_sum_qf = Q6_V_vzero();
#else
    HVX_Vector v_sum_float = Q6_V_vzero();
#endif
    const HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector lut_u8  = Q6_V_vxor_VV(*(const HVX_Vector *) kvalues_iq4nl_lut, Q6_Vb_vsplat_R(0x80));

    const uint32_t n_k_tiles = n / 32;
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (uint32_t kt = 0; kt < n_k_tiles; kt++) {
        const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + kt * 640);
        const struct htp_q8_compact_b128 * restrict b0 = y0 + (kt >> 2);
        const uint32_t sub = kt & 3u;

        HVX_Vector v_sum = accum_iq4nl_compact_32x1(
            vptr, (const int64_t *) (b0->q + sub * 32u), mask_h4, lut_u8);
        v_sum = Q6_Vw_vsub_VwVw(v_sum, Q6_V_vsplat_R(16 * b0->sum_x8[sub]));
        const HVX_Vector v_da = Q6_Vh_vsplat_R((int32_t) b0->ds_f16[sub]);
        const HVX_Vector v_scale_comb = hvx_q4_0_scale_even_f32(Q6_Vh_vshuff_Vh(vptr[4]), v_da);
#if __HVX_ARCH__ >= 79
        v_sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_sum), v_scale_comb));
#else
        v_sum_float = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_sum), v_scale_comb), v_sum_float));
#endif
    }

#if __HVX_ARCH__ >= 79
    const HVX_Vector v_sum_float = Q6_Vsf_equals_Vqf32(v_sum_qf);
#endif
    if (sz) {
        hvx_vec_store_u(s, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float, hvx_vmemu(sz)));
    } else {
        hvx_vec_store_u(s, valid_rows * sizeof(float), v_sum_float);
    }
}

static void tiled_vec_dot_iq4nl_32x2(const uint32_t n, float * restrict s0, float * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows, const float * restrict sz0, const float * restrict sz1) {
    const uint8_t * restrict tile_ptr = vx;
    const struct htp_q8_compact_b128 * restrict y0 = (const struct htp_q8_compact_b128 *) vy0;
    const struct htp_q8_compact_b128 * restrict y1 = (const struct htp_q8_compact_b128 *) vy1;

#if __HVX_ARCH__ >= 79
    HVX_Vector v_sum_qf_c0 = Q6_V_vzero();
    HVX_Vector v_sum_qf_c1 = Q6_V_vzero();
#else
    HVX_Vector v_sum_float_c0 = Q6_V_vzero();
    HVX_Vector v_sum_float_c1 = Q6_V_vzero();
#endif
    const HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector lut_u8  = Q6_V_vxor_VV(*(const HVX_Vector *) kvalues_iq4nl_lut, Q6_Vb_vsplat_R(0x80));

    const uint32_t n_k_tiles = n / 32;
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (uint32_t kt = 0; kt < n_k_tiles; kt++) {
        const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + kt * 640);
        const struct htp_q8_compact_b128 * restrict b0 = y0 + (kt >> 2);
        const struct htp_q8_compact_b128 * restrict b1 = y1 + (kt >> 2);
        const uint32_t sub = kt & 3u;

        const HVX_VectorPair v_sums = accum_iq4nl_compact_32x2(
            vptr, (const int64_t *) (b0->q + sub * 32u), (const int64_t *) (b1->q + sub * 32u),
            mask_h4, lut_u8);
        const HVX_Vector v_s0 = Q6_Vw_vsub_VwVw(Q6_V_lo_W(v_sums), Q6_V_vsplat_R(16 * b0->sum_x8[sub]));
        const HVX_Vector v_s1 = Q6_Vw_vsub_VwVw(Q6_V_hi_W(v_sums), Q6_V_vsplat_R(16 * b1->sum_x8[sub]));

        const HVX_Vector v_sw_even = Q6_Vh_vshuff_Vh(vptr[4]);
        const HVX_Vector v_sc0 = hvx_q4_0_scale_even_f32(v_sw_even, Q6_Vh_vsplat_R((int32_t) b0->ds_f16[sub]));
        const HVX_Vector v_sc1 = hvx_q4_0_scale_even_f32(v_sw_even, Q6_Vh_vsplat_R((int32_t) b1->ds_f16[sub]));
#if __HVX_ARCH__ >= 79
        v_sum_qf_c0 = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf_c0, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_s0), v_sc0));
        v_sum_qf_c1 = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf_c1, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_s1), v_sc1));
#else
        v_sum_float_c0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_s0), v_sc0), v_sum_float_c0));
        v_sum_float_c1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_s1), v_sc1), v_sum_float_c1));
#endif
    }

#if __HVX_ARCH__ >= 79
    const HVX_Vector v_sum_float_c0 = Q6_Vsf_equals_Vqf32(v_sum_qf_c0);
    const HVX_Vector v_sum_float_c1 = Q6_Vsf_equals_Vqf32(v_sum_qf_c1);
#endif
    if (sz0) {
        hvx_vec_store_u(s0, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float_c0, hvx_vmemu(sz0)));
    } else {
        hvx_vec_store_u(s0, valid_rows * sizeof(float), v_sum_float_c0);
    }
    if (sz1) {
        hvx_vec_store_u(s1, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float_c1, hvx_vmemu(sz1)));
    } else {
        hvx_vec_store_u(s1, valid_rows * sizeof(float), v_sum_float_c1);
    }
}

static void tiled_vec_dot_iq4nl_32x4(const uint32_t n,
        float * restrict s0, float * restrict s1, float * restrict s2, float * restrict s3,
        const void * restrict vx,
        const void * restrict vy0, const void * restrict vy1,
        const void * restrict vy2, const void * restrict vy3,
        uint32_t valid_rows,
        const float * restrict sz0, const float * restrict sz1,
        const float * restrict sz2, const float * restrict sz3) {
    const uint8_t * restrict tile_ptr = vx;
    const struct htp_q8_compact_b128 * restrict y0 = (const struct htp_q8_compact_b128 *) vy0;
    const struct htp_q8_compact_b128 * restrict y1 = (const struct htp_q8_compact_b128 *) vy1;
    const struct htp_q8_compact_b128 * restrict y2 = (const struct htp_q8_compact_b128 *) vy2;
    const struct htp_q8_compact_b128 * restrict y3 = (const struct htp_q8_compact_b128 *) vy3;

    // Loop-carried IEEE Vsf accumulators (immune to LLVM 21 Vqf32 stack-spill tag loss).
    HVX_Vector v_sum_float_c0 = Q6_V_vzero();
    HVX_Vector v_sum_float_c1 = Q6_V_vzero();
    HVX_Vector v_sum_float_c2 = Q6_V_vzero();
    HVX_Vector v_sum_float_c3 = Q6_V_vzero();
    const HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector lut_u8  = Q6_V_vxor_VV(*(const HVX_Vector *) kvalues_iq4nl_lut, Q6_Vb_vsplat_R(0x80));

    const uint32_t n_k_tiles = n / 32;
    if (n_k_tiles > 0) {
        const HVX_Vector * restrict vptr0 = (const HVX_Vector *) tile_ptr;
        HVX_Vector p_s0, p_s1, p_s2, p_s3;
        accum_iq4nl_compact_32x4(vptr0,
            (const int64_t *) y0->q, (const int64_t *) y1->q,
            (const int64_t *) y2->q, (const int64_t *) y3->q,
            mask_h4, lut_u8, &p_s0, &p_s1, &p_s2, &p_s3);
        p_s0 = Q6_Vw_vsub_VwVw(p_s0, Q6_V_vsplat_R(16 * y0->sum_x8[0]));
        p_s1 = Q6_Vw_vsub_VwVw(p_s1, Q6_V_vsplat_R(16 * y1->sum_x8[0]));
        p_s2 = Q6_Vw_vsub_VwVw(p_s2, Q6_V_vsplat_R(16 * y2->sum_x8[0]));
        p_s3 = Q6_Vw_vsub_VwVw(p_s3, Q6_V_vsplat_R(16 * y3->sum_x8[0]));
        HVX_Vector p_sw = Q6_Vh_vshuff_Vh(vptr0[4]);
        uint32_t p_ds0 = y0->ds_f16[0], p_ds1 = y1->ds_f16[0];
        uint32_t p_ds2 = y2->ds_f16[0], p_ds3 = y3->ds_f16[0];

#if defined(__clang__)
        #pragma clang loop unroll(disable)
#endif
        for (uint32_t kt = 1; kt < n_k_tiles; kt++) {
            const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + kt * 640);
            const struct htp_q8_compact_b128 * restrict b0 = y0 + (kt >> 2);
            const struct htp_q8_compact_b128 * restrict b1 = y1 + (kt >> 2);
            const struct htp_q8_compact_b128 * restrict b2 = y2 + (kt >> 2);
            const struct htp_q8_compact_b128 * restrict b3 = y3 + (kt >> 2);
            const uint32_t sub = kt & 3u;

            v_sum_float_c0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(p_s0), hvx_q4_0_scale_even_f32(p_sw, Q6_Vh_vsplat_R((int32_t) p_ds0))), v_sum_float_c0));
            v_sum_float_c1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(p_s1), hvx_q4_0_scale_even_f32(p_sw, Q6_Vh_vsplat_R((int32_t) p_ds1))), v_sum_float_c1));
            v_sum_float_c2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(p_s2), hvx_q4_0_scale_even_f32(p_sw, Q6_Vh_vsplat_R((int32_t) p_ds2))), v_sum_float_c2));
            v_sum_float_c3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(p_s3), hvx_q4_0_scale_even_f32(p_sw, Q6_Vh_vsplat_R((int32_t) p_ds3))), v_sum_float_c3));

            accum_iq4nl_compact_32x4(vptr,
                (const int64_t *) (b0->q + sub * 32u), (const int64_t *) (b1->q + sub * 32u),
                (const int64_t *) (b2->q + sub * 32u), (const int64_t *) (b3->q + sub * 32u),
                mask_h4, lut_u8, &p_s0, &p_s1, &p_s2, &p_s3);
            p_s0 = Q6_Vw_vsub_VwVw(p_s0, Q6_V_vsplat_R(16 * b0->sum_x8[sub]));
            p_s1 = Q6_Vw_vsub_VwVw(p_s1, Q6_V_vsplat_R(16 * b1->sum_x8[sub]));
            p_s2 = Q6_Vw_vsub_VwVw(p_s2, Q6_V_vsplat_R(16 * b2->sum_x8[sub]));
            p_s3 = Q6_Vw_vsub_VwVw(p_s3, Q6_V_vsplat_R(16 * b3->sum_x8[sub]));
            p_sw = Q6_Vh_vshuff_Vh(vptr[4]);
            p_ds0 = b0->ds_f16[sub]; p_ds1 = b1->ds_f16[sub];
            p_ds2 = b2->ds_f16[sub]; p_ds3 = b3->ds_f16[sub];
        }

#if __HVX_ARCH__ < 79
        __asm__ volatile("" : "+v"(v_sum_float_c0), "+v"(v_sum_float_c1), "+v"(v_sum_float_c2), "+v"(v_sum_float_c3));
#endif
        v_sum_float_c0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(p_s0), hvx_q4_0_scale_even_f32(p_sw, Q6_Vh_vsplat_R((int32_t) p_ds0))), v_sum_float_c0));
        v_sum_float_c1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(p_s1), hvx_q4_0_scale_even_f32(p_sw, Q6_Vh_vsplat_R((int32_t) p_ds1))), v_sum_float_c1));
        v_sum_float_c2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(p_s2), hvx_q4_0_scale_even_f32(p_sw, Q6_Vh_vsplat_R((int32_t) p_ds2))), v_sum_float_c2));
        v_sum_float_c3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(p_s3), hvx_q4_0_scale_even_f32(p_sw, Q6_Vh_vsplat_R((int32_t) p_ds3))), v_sum_float_c3));
    }

    hvx_vec_store_4rows_f32(s0, s1, s2, s3,
                            v_sum_float_c0, v_sum_float_c1, v_sum_float_c2, v_sum_float_c3,
                            valid_rows, sz0, sz1, sz2, sz3);
}

// ============================================================================
// IQ2_NL (640 B / 32x64 tile, g=32) & IQ3_NL (896 B / 32x64 tile, g=32)
// Compact-Q8 HVX 32x1 / 32x2 / 32x4 kernels (vlut32 + vrmpy(Vub, Rb), 0 spills)
// ============================================================================

// IQ2_NL unsigned-shifted (+128) LUT for Q6_Vb_vlut32_VbVbI (even bytes 0,2,4,6):
// kvalues_iq2nl: {-99, -30, +30, +99} -> +128: {29, 98, 158, 227}
static const uint8_t __attribute__((aligned(VLEN))) kvalues_iq2nl_u8_lut[128] = {
    29, 0, 98, 0, 158, 0, 227, 0,
};

// IQ3_NL unsigned-shifted (+128) LUT for Q6_Vb_vlut32_VbVbI (even bytes 0..14):
// kvalues_iq3nl: {-107, -67, -38, -12, +12, +38, +67, +107} -> +128: {21, 61, 90, 116, 140, 166, 195, 235}
static const uint8_t __attribute__((aligned(VLEN))) kvalues_iq3nl_u8_lut[128] = {
    21, 0, 61, 0, 90, 0, 116, 0, 140, 0, 166, 0, 195, 0, 235, 0,
};

static inline HVX_VectorPair hvx_iq_nl_scale_pair_f32(HVX_Vector v_sw_shuff, uint32_t da_lo_f16, uint32_t da_hi_f16) {
    const uint32_t pair = (da_lo_f16 & 0xFFFFu) | ((da_hi_f16 & 0xFFFFu) << 16);
    const HVX_Vector v_da = Q6_V_vsplat_R((int32_t) pair);
#if __HVX_ARCH__ >= 79
    return Q6_Wsf_vmpy_VhfVhf(v_sw_shuff, v_da);
#else
    HVX_VectorPair qf = Q6_Wqf32_vmpy_VhfVhf(v_sw_shuff, v_da);
    return Q6_W_vcombine_VV(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(qf)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(qf)));
#endif
}

static inline HVX_Vector hvx_iq_nl_scale_one_f32(HVX_Vector v_sw_shuff, uint32_t da_f16, int use_hi) {
    const HVX_Vector v_da = Q6_Vh_vsplat_R((int32_t) (da_f16 & 0xFFFFu));
#if __HVX_ARCH__ >= 79
    HVX_VectorPair p = Q6_Wsf_vmpy_VhfVhf(v_sw_shuff, v_da);
    return use_hi ? Q6_V_hi_W(p) : Q6_V_lo_W(p);
#else
    HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(v_sw_shuff, v_da);
    return Q6_Vsf_equals_Vqf32(use_hi ? Q6_V_hi_W(p) : Q6_V_lo_W(p));
#endif
}

static inline HVX_Vector accum_iq2_nl_compact_32x1(
        HVX_Vector v_q0, HVX_Vector v_q1, HVX_Vector mask_03, HVX_Vector v_lut,
        const int64_t * restrict q0, int32_t sum_x8_0) {
    HVX_Vector s0 = Q6_V_vsplat_R(-16 * sum_x8_0);
    {
        const uint64_t a0 = (uint64_t) q0[0];
        const uint64_t a1 = (uint64_t) q0[1];
        s0 = Q6_Vw_vrmpyacc_VwVubRb(s0, Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(v_q0, mask_03), v_lut, 0), (int32_t) a0);
        s0 = Q6_Vw_vrmpyacc_VwVubRb(s0, Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_q0, 2), mask_03), v_lut, 0), (int32_t) (a0 >> 32));
        s0 = Q6_Vw_vrmpyacc_VwVubRb(s0, Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_q0, 4), mask_03), v_lut, 0), (int32_t) a1);
        s0 = Q6_Vw_vrmpyacc_VwVubRb(s0, Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(v_q0, 6), v_lut, 0), (int32_t) (a1 >> 32));
    }
    {
        const uint64_t a2 = (uint64_t) q0[2];
        const uint64_t a3 = (uint64_t) q0[3];
        s0 = Q6_Vw_vrmpyacc_VwVubRb(s0, Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(v_q1, mask_03), v_lut, 0), (int32_t) a2);
        s0 = Q6_Vw_vrmpyacc_VwVubRb(s0, Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_q1, 2), mask_03), v_lut, 0), (int32_t) (a2 >> 32));
        s0 = Q6_Vw_vrmpyacc_VwVubRb(s0, Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_q1, 4), mask_03), v_lut, 0), (int32_t) a3);
        s0 = Q6_Vw_vrmpyacc_VwVubRb(s0, Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(v_q1, 6), v_lut, 0), (int32_t) (a3 >> 32));
    }
    return s0;
}

static inline HVX_VectorPair accum_iq2_nl_compact_32x2(
        HVX_Vector v_q0, HVX_Vector v_q1, HVX_Vector mask_03, HVX_Vector v_lut,
        const int64_t * restrict q0, const int64_t * restrict q1,
        int32_t sum_x8_0, int32_t sum_x8_1) {
    HVX_Vector s0 = Q6_V_vsplat_R(-16 * sum_x8_0);
    HVX_Vector s1 = Q6_V_vsplat_R(-16 * sum_x8_1);

    #define IQ2_LUT_STEP2(VQ, SH, MASKED, A0, A1) do { \
        HVX_Vector _idx = (SH) ? Q6_Vub_vlsr_VubR((VQ), (SH)) : (VQ); \
        if (MASKED) _idx = Q6_V_vand_VV(_idx, mask_03); \
        HVX_Vector _w = Q6_Vb_vlut32_VbVbI(_idx, v_lut, 0); \
        s0 = Q6_Vw_vrmpyacc_VwVubRb(s0, _w, (int32_t) (A0)); \
        s1 = Q6_Vw_vrmpyacc_VwVubRb(s1, _w, (int32_t) (A1)); \
    } while (0)

    {
        const uint64_t a0 = (uint64_t) q0[0], b0 = (uint64_t) q1[0];
        const uint64_t a1 = (uint64_t) q0[1], b1 = (uint64_t) q1[1];
        IQ2_LUT_STEP2(v_q0, 0, 1, a0,       b0);
        IQ2_LUT_STEP2(v_q0, 2, 1, a0 >> 32, b0 >> 32);
        IQ2_LUT_STEP2(v_q0, 4, 1, a1,       b1);
        IQ2_LUT_STEP2(v_q0, 6, 0, a1 >> 32, b1 >> 32);
    }
    {
        const uint64_t a2 = (uint64_t) q0[2], b2 = (uint64_t) q1[2];
        const uint64_t a3 = (uint64_t) q0[3], b3 = (uint64_t) q1[3];
        IQ2_LUT_STEP2(v_q1, 0, 1, a2,       b2);
        IQ2_LUT_STEP2(v_q1, 2, 1, a2 >> 32, b2 >> 32);
        IQ2_LUT_STEP2(v_q1, 4, 1, a3,       b3);
        IQ2_LUT_STEP2(v_q1, 6, 0, a3 >> 32, b3 >> 32);
    }
    #undef IQ2_LUT_STEP2
    return Q6_W_vcombine_VV(s1, s0);
}

static inline void accum_iq2_nl_compact_32x4(
        HVX_Vector v_q0, HVX_Vector v_q1, HVX_Vector mask_03, HVX_Vector v_lut,
        const int64_t * restrict q0, const int64_t * restrict q1,
        const int64_t * restrict q2, const int64_t * restrict q3,
        int32_t sum_x8_0, int32_t sum_x8_1, int32_t sum_x8_2, int32_t sum_x8_3,
        HVX_Vector * restrict s0_out, HVX_Vector * restrict s1_out,
        HVX_Vector * restrict s2_out, HVX_Vector * restrict s3_out) {
    HVX_Vector s0 = Q6_V_vsplat_R(-16 * sum_x8_0);
    HVX_Vector s1 = Q6_V_vsplat_R(-16 * sum_x8_1);
    HVX_Vector s2 = Q6_V_vsplat_R(-16 * sum_x8_2);
    HVX_Vector s3 = Q6_V_vsplat_R(-16 * sum_x8_3);

    #define IQ2_LUT_STEP4(VQ, SH, MASKED, A0, A1, A2, A3) do { \
        HVX_Vector _idx = (SH) ? Q6_Vub_vlsr_VubR((VQ), (SH)) : (VQ); \
        if (MASKED) _idx = Q6_V_vand_VV(_idx, mask_03); \
        HVX_Vector _w = Q6_Vb_vlut32_VbVbI(_idx, v_lut, 0); \
        s0 = Q6_Vw_vrmpyacc_VwVubRb(s0, _w, (int32_t) (A0)); \
        s1 = Q6_Vw_vrmpyacc_VwVubRb(s1, _w, (int32_t) (A1)); \
        s2 = Q6_Vw_vrmpyacc_VwVubRb(s2, _w, (int32_t) (A2)); \
        s3 = Q6_Vw_vrmpyacc_VwVubRb(s3, _w, (int32_t) (A3)); \
    } while (0)

    {
        const uint64_t a0 = (uint64_t) q0[0], b0 = (uint64_t) q1[0], c0 = (uint64_t) q2[0], d0 = (uint64_t) q3[0];
        const uint64_t a1 = (uint64_t) q0[1], b1 = (uint64_t) q1[1], c1 = (uint64_t) q2[1], d1 = (uint64_t) q3[1];
        IQ2_LUT_STEP4(v_q0, 0, 1, a0,       b0,       c0,       d0);
        IQ2_LUT_STEP4(v_q0, 2, 1, a0 >> 32, b0 >> 32, c0 >> 32, d0 >> 32);
        IQ2_LUT_STEP4(v_q0, 4, 1, a1,       b1,       c1,       d1);
        IQ2_LUT_STEP4(v_q0, 6, 0, a1 >> 32, b1 >> 32, c1 >> 32, d1 >> 32);
    }
    {
        const uint64_t a2 = (uint64_t) q0[2], b2 = (uint64_t) q1[2], c2 = (uint64_t) q2[2], d2 = (uint64_t) q3[2];
        const uint64_t a3 = (uint64_t) q0[3], b3 = (uint64_t) q1[3], c3 = (uint64_t) q2[3], d3 = (uint64_t) q3[3];
        IQ2_LUT_STEP4(v_q1, 0, 1, a2,       b2,       c2,       d2);
        IQ2_LUT_STEP4(v_q1, 2, 1, a2 >> 32, b2 >> 32, c2 >> 32, d2 >> 32);
        IQ2_LUT_STEP4(v_q1, 4, 1, a3,       b3,       c3,       d3);
        IQ2_LUT_STEP4(v_q1, 6, 0, a3 >> 32, b3 >> 32, c3 >> 32, d3 >> 32);
    }
    #undef IQ2_LUT_STEP4
    *s0_out = s0; *s1_out = s1; *s2_out = s2; *s3_out = s3;
}

static void tiled_vec_dot_iq2_nl_32x1(const uint32_t n, float * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const float * restrict sz) {
    const uint8_t * restrict tile_ptr = (const uint8_t *) vx;
    const struct htp_q8_compact_b128 * restrict y0 = (const struct htp_q8_compact_b128 *) vy;

#if __HVX_ARCH__ >= 79
    HVX_Vector v_sum_qf = Q6_V_vzero();
#else
    HVX_Vector v_sum_float = Q6_V_vzero();
#endif
    const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector v_lut   = *(const HVX_Vector *) kvalues_iq2nl_u8_lut;

    const uint32_t n_tiles64 = n / 64u;
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (uint32_t kt = 0; kt < n_tiles64; ++kt) {
        const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + kt * 640u);
        const struct htp_q8_compact_b128 * restrict b0 = y0 + (kt >> 1);
        const uint32_t sub = (kt & 1u) * 2u;

        const HVX_Vector lo0 = accum_iq2_nl_compact_32x1(vptr[0], vptr[1], mask_03, v_lut,
            (const int64_t *) (b0->q + sub * 32u), b0->sum_x8[sub]);
        const HVX_Vector hi0 = accum_iq2_nl_compact_32x1(vptr[2], vptr[3], mask_03, v_lut,
            (const int64_t *) (b0->q + (sub + 1u) * 32u), b0->sum_x8[sub + 1u]);

        const HVX_Vector v_sw = Q6_Vh_vshuff_Vh(vptr[4]);
        const HVX_VectorPair sc0 = hvx_iq_nl_scale_pair_f32(v_sw, b0->ds_f16[sub], b0->ds_f16[sub + 1u]);

#if __HVX_ARCH__ >= 79
        v_sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(lo0), Q6_V_lo_W(sc0)));
        v_sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(hi0), Q6_V_hi_W(sc0)));
#else
        v_sum_float = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(lo0), Q6_V_lo_W(sc0)), v_sum_float));
        v_sum_float = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(hi0), Q6_V_hi_W(sc0)), v_sum_float));
#endif
    }

#if __HVX_ARCH__ >= 79
    const HVX_Vector v_sum_float = Q6_Vsf_equals_Vqf32(v_sum_qf);
#endif
    if (sz) {
        hvx_vec_store_u(s, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float, hvx_vmemu(sz)));
    } else {
        hvx_vec_store_u(s, valid_rows * sizeof(float), v_sum_float);
    }
}

static void tiled_vec_dot_iq2_nl_32x2(const uint32_t n, float * restrict s0, float * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows, const float * restrict sz0, const float * restrict sz1) {
    const uint8_t * restrict tile_ptr = (const uint8_t *) vx;
    const struct htp_q8_compact_b128 * restrict y0 = (const struct htp_q8_compact_b128 *) vy0;
    const struct htp_q8_compact_b128 * restrict y1 = (const struct htp_q8_compact_b128 *) vy1;

#if __HVX_ARCH__ >= 79
    HVX_Vector v_sum_qf_c0 = Q6_V_vzero();
    HVX_Vector v_sum_qf_c1 = Q6_V_vzero();
#else
    HVX_Vector v_sum_float_c0 = Q6_V_vzero();
    HVX_Vector v_sum_float_c1 = Q6_V_vzero();
#endif
    const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector v_lut   = *(const HVX_Vector *) kvalues_iq2nl_u8_lut;

    const uint32_t n_tiles64 = n / 64u;
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (uint32_t kt = 0; kt < n_tiles64; ++kt) {
        const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + kt * 640u);
        const struct htp_q8_compact_b128 * restrict b0 = y0 + (kt >> 1);
        const struct htp_q8_compact_b128 * restrict b1 = y1 + (kt >> 1);
        const uint32_t sub = (kt & 1u) * 2u;

        const HVX_VectorPair lo = accum_iq2_nl_compact_32x2(vptr[0], vptr[1], mask_03, v_lut,
            (const int64_t *) (b0->q + sub * 32u), (const int64_t *) (b1->q + sub * 32u),
            b0->sum_x8[sub], b1->sum_x8[sub]);

        const HVX_Vector v_sw = Q6_Vh_vshuff_Vh(vptr[4]);
        const HVX_VectorPair sc0 = hvx_iq_nl_scale_pair_f32(v_sw, b0->ds_f16[sub], b0->ds_f16[sub + 1u]);
        const HVX_VectorPair sc1 = hvx_iq_nl_scale_pair_f32(v_sw, b1->ds_f16[sub], b1->ds_f16[sub + 1u]);

#if __HVX_ARCH__ >= 79
        v_sum_qf_c0 = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf_c0, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(lo)), Q6_V_lo_W(sc0)));
        v_sum_qf_c1 = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf_c1, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(lo)), Q6_V_lo_W(sc1)));
#else
        v_sum_float_c0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(lo)), Q6_V_lo_W(sc0)), v_sum_float_c0));
        v_sum_float_c1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(lo)), Q6_V_lo_W(sc1)), v_sum_float_c1));
#endif

        const HVX_VectorPair hi = accum_iq2_nl_compact_32x2(vptr[2], vptr[3], mask_03, v_lut,
            (const int64_t *) (b0->q + (sub + 1u) * 32u), (const int64_t *) (b1->q + (sub + 1u) * 32u),
            b0->sum_x8[sub + 1u], b1->sum_x8[sub + 1u]);

#if __HVX_ARCH__ >= 79
        v_sum_qf_c0 = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf_c0, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(hi)), Q6_V_hi_W(sc0)));
        v_sum_qf_c1 = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf_c1, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(hi)), Q6_V_hi_W(sc1)));
#else
        v_sum_float_c0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(hi)), Q6_V_hi_W(sc0)), v_sum_float_c0));
        v_sum_float_c1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(hi)), Q6_V_hi_W(sc1)), v_sum_float_c1));
#endif
    }

#if __HVX_ARCH__ >= 79
    const HVX_Vector v_sum_float_c0 = Q6_Vsf_equals_Vqf32(v_sum_qf_c0);
    const HVX_Vector v_sum_float_c1 = Q6_Vsf_equals_Vqf32(v_sum_qf_c1);
#endif
    if (sz0) {
        hvx_vec_store_u(s0, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float_c0, hvx_vmemu(sz0)));
        hvx_vec_store_u(s1, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float_c1, hvx_vmemu(sz1)));
    } else {
        hvx_vec_store_u(s0, valid_rows * sizeof(float), v_sum_float_c0);
        hvx_vec_store_u(s1, valid_rows * sizeof(float), v_sum_float_c1);
    }
}

static void tiled_vec_dot_iq2_nl_32x4(
        const uint32_t n,
        float * restrict s0, float * restrict s1, float * restrict s2, float * restrict s3,
        const void * restrict vx,
        const void * restrict vy0, const void * restrict vy1,
        const void * restrict vy2, const void * restrict vy3,
        uint32_t valid_rows,
        const float * restrict sz0, const float * restrict sz1,
        const float * restrict sz2, const float * restrict sz3) {
    const uint8_t * restrict tile_ptr = (const uint8_t *) vx;
    const struct htp_q8_compact_b128 * restrict y0 = (const struct htp_q8_compact_b128 *) vy0;
    const struct htp_q8_compact_b128 * restrict y1 = (const struct htp_q8_compact_b128 *) vy1;
    const struct htp_q8_compact_b128 * restrict y2 = (const struct htp_q8_compact_b128 *) vy2;
    const struct htp_q8_compact_b128 * restrict y3 = (const struct htp_q8_compact_b128 *) vy3;

    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector acc1 = Q6_V_vzero();
    HVX_Vector acc2 = Q6_V_vzero();
    HVX_Vector acc3 = Q6_V_vzero();
    const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector v_lut   = *(const HVX_Vector *) kvalues_iq2nl_u8_lut;

    const uint32_t n_tiles64 = n / 64u;
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (uint32_t kt = 0; kt < n_tiles64; ++kt) {
        const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + kt * 640u);
        const struct htp_q8_compact_b128 * restrict b0 = y0 + (kt >> 1);
        const struct htp_q8_compact_b128 * restrict b1 = y1 + (kt >> 1);
        const struct htp_q8_compact_b128 * restrict b2 = y2 + (kt >> 1);
        const struct htp_q8_compact_b128 * restrict b3 = y3 + (kt >> 1);
        const uint32_t sub = (kt & 1u) * 2u;

        HVX_Vector lo0, lo1, lo2, lo3;
        accum_iq2_nl_compact_32x4(vptr[0], vptr[1], mask_03, v_lut,
            (const int64_t *) (b0->q + sub * 32u), (const int64_t *) (b1->q + sub * 32u),
            (const int64_t *) (b2->q + sub * 32u), (const int64_t *) (b3->q + sub * 32u),
            b0->sum_x8[sub], b1->sum_x8[sub], b2->sum_x8[sub], b3->sum_x8[sub],
            &lo0, &lo1, &lo2, &lo3);

        const HVX_Vector v_sw = Q6_Vh_vshuff_Vh(vptr[4]);
#if __HVX_ARCH__ < 79
        __asm__ volatile("" : "+v"(acc0), "+v"(acc1), "+v"(acc2), "+v"(acc3));
#endif
        acc0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(lo0), hvx_iq_nl_scale_one_f32(v_sw, b0->ds_f16[sub], 0)), acc0));
        acc1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(lo1), hvx_iq_nl_scale_one_f32(v_sw, b1->ds_f16[sub], 0)), acc1));
        acc2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(lo2), hvx_iq_nl_scale_one_f32(v_sw, b2->ds_f16[sub], 0)), acc2));
        acc3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(lo3), hvx_iq_nl_scale_one_f32(v_sw, b3->ds_f16[sub], 0)), acc3));

        HVX_Vector hi0, hi1, hi2, hi3;
        accum_iq2_nl_compact_32x4(vptr[2], vptr[3], mask_03, v_lut,
            (const int64_t *) (b0->q + (sub + 1u) * 32u), (const int64_t *) (b1->q + (sub + 1u) * 32u),
            (const int64_t *) (b2->q + (sub + 1u) * 32u), (const int64_t *) (b3->q + (sub + 1u) * 32u),
            b0->sum_x8[sub + 1u], b1->sum_x8[sub + 1u], b2->sum_x8[sub + 1u], b3->sum_x8[sub + 1u],
            &hi0, &hi1, &hi2, &hi3);

#if __HVX_ARCH__ < 79
        __asm__ volatile("" : "+v"(acc0), "+v"(acc1), "+v"(acc2), "+v"(acc3));
#endif
        acc0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(hi0), hvx_iq_nl_scale_one_f32(v_sw, b0->ds_f16[sub + 1u], 1)), acc0));
        acc1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(hi1), hvx_iq_nl_scale_one_f32(v_sw, b1->ds_f16[sub + 1u], 1)), acc1));
        acc2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(hi2), hvx_iq_nl_scale_one_f32(v_sw, b2->ds_f16[sub + 1u], 1)), acc2));
        acc3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(hi3), hvx_iq_nl_scale_one_f32(v_sw, b3->ds_f16[sub + 1u], 1)), acc3));
    }

    hvx_vec_store_4rows_f32(s0, s1, s2, s3, acc0, acc1, acc2, acc3, valid_rows, sz0, sz1, sz2, sz3);
}

static inline HVX_Vector accum_iq3_nl_compact_32x1(
        HVX_Vector v_q0, HVX_Vector v_q1, HVX_Vector v_pos, HVX_Vector mask_03, HVX_Vector v_lut,
        const int64_t * restrict q0, int32_t sum_x8_0) {
    HVX_Vector s0 = Q6_V_vsplat_R(-16 * sum_x8_0);
    {
        const uint64_t a0 = (uint64_t) q0[0];
        const uint64_t a1 = (uint64_t) q0[1];
        s0 = Q6_Vw_vrmpyacc_VwVubRb(s0, Q6_Vb_vlut32_VbVbI(unpack_q3_k_group_u8_planes(v_q0, v_pos, 0, mask_03), v_lut, 0), (int32_t) a0);
        s0 = Q6_Vw_vrmpyacc_VwVubRb(s0, Q6_Vb_vlut32_VbVbI(unpack_q3_k_group_u8_planes(v_q0, v_pos, 1, mask_03), v_lut, 0), (int32_t) (a0 >> 32));
        s0 = Q6_Vw_vrmpyacc_VwVubRb(s0, Q6_Vb_vlut32_VbVbI(unpack_q3_k_group_u8_planes(v_q0, v_pos, 2, mask_03), v_lut, 0), (int32_t) a1);
        s0 = Q6_Vw_vrmpyacc_VwVubRb(s0, Q6_Vb_vlut32_VbVbI(unpack_q3_k_group_u8_planes(v_q0, v_pos, 3, mask_03), v_lut, 0), (int32_t) (a1 >> 32));
    }
    {
        const uint64_t a2 = (uint64_t) q0[2];
        const uint64_t a3 = (uint64_t) q0[3];
        s0 = Q6_Vw_vrmpyacc_VwVubRb(s0, Q6_Vb_vlut32_VbVbI(unpack_q3_k_group_u8_planes(v_q1, v_pos, 4, mask_03), v_lut, 0), (int32_t) a2);
        s0 = Q6_Vw_vrmpyacc_VwVubRb(s0, Q6_Vb_vlut32_VbVbI(unpack_q3_k_group_u8_planes(v_q1, v_pos, 5, mask_03), v_lut, 0), (int32_t) (a2 >> 32));
        s0 = Q6_Vw_vrmpyacc_VwVubRb(s0, Q6_Vb_vlut32_VbVbI(unpack_q3_k_group_u8_planes(v_q1, v_pos, 6, mask_03), v_lut, 0), (int32_t) a3);
        s0 = Q6_Vw_vrmpyacc_VwVubRb(s0, Q6_Vb_vlut32_VbVbI(unpack_q3_k_group_u8_planes(v_q1, v_pos, 7, mask_03), v_lut, 0), (int32_t) (a3 >> 32));
    }
    return s0;
}

static inline HVX_VectorPair accum_iq3_nl_compact_32x2(
        HVX_Vector v_q0, HVX_Vector v_q1, HVX_Vector v_pos, HVX_Vector mask_03, HVX_Vector v_lut,
        const int64_t * restrict q0, const int64_t * restrict q1,
        int32_t sum_x8_0, int32_t sum_x8_1) {
    HVX_Vector s0 = Q6_V_vsplat_R(-16 * sum_x8_0);
    HVX_Vector s1 = Q6_V_vsplat_R(-16 * sum_x8_1);

    #define IQ3_LUT_STEP2(VQ, G, A0, A1) do { \
        HVX_Vector _w = Q6_Vb_vlut32_VbVbI(unpack_q3_k_group_u8_planes((VQ), v_pos, (G), mask_03), v_lut, 0); \
        s0 = Q6_Vw_vrmpyacc_VwVubRb(s0, _w, (int32_t) (A0)); \
        s1 = Q6_Vw_vrmpyacc_VwVubRb(s1, _w, (int32_t) (A1)); \
    } while (0)

    {
        const uint64_t a0 = (uint64_t) q0[0], b0 = (uint64_t) q1[0];
        const uint64_t a1 = (uint64_t) q0[1], b1 = (uint64_t) q1[1];
        IQ3_LUT_STEP2(v_q0, 0, a0,       b0);
        IQ3_LUT_STEP2(v_q0, 1, a0 >> 32, b0 >> 32);
        IQ3_LUT_STEP2(v_q0, 2, a1,       b1);
        IQ3_LUT_STEP2(v_q0, 3, a1 >> 32, b1 >> 32);
    }
    {
        const uint64_t a2 = (uint64_t) q0[2], b2 = (uint64_t) q1[2];
        const uint64_t a3 = (uint64_t) q0[3], b3 = (uint64_t) q1[3];
        IQ3_LUT_STEP2(v_q1, 4, a2,       b2);
        IQ3_LUT_STEP2(v_q1, 5, a2 >> 32, b2 >> 32);
        IQ3_LUT_STEP2(v_q1, 6, a3,       b3);
        IQ3_LUT_STEP2(v_q1, 7, a3 >> 32, b3 >> 32);
    }
    #undef IQ3_LUT_STEP2
    return Q6_W_vcombine_VV(s1, s0);
}

static inline void accum_iq3_nl_compact_32x4(
        HVX_Vector v_q0, HVX_Vector v_q1, HVX_Vector v_pos, HVX_Vector mask_03, HVX_Vector v_lut,
        const int64_t * restrict q0, const int64_t * restrict q1,
        const int64_t * restrict q2, const int64_t * restrict q3,
        int32_t sum_x8_0, int32_t sum_x8_1, int32_t sum_x8_2, int32_t sum_x8_3,
        HVX_Vector * restrict s0_out, HVX_Vector * restrict s1_out,
        HVX_Vector * restrict s2_out, HVX_Vector * restrict s3_out) {
    HVX_Vector s0 = Q6_V_vsplat_R(-16 * sum_x8_0);
    HVX_Vector s1 = Q6_V_vsplat_R(-16 * sum_x8_1);
    HVX_Vector s2 = Q6_V_vsplat_R(-16 * sum_x8_2);
    HVX_Vector s3 = Q6_V_vsplat_R(-16 * sum_x8_3);

    #define IQ3_LUT_STEP4(VQ, G, A0, A1, A2, A3) do { \
        HVX_Vector _w = Q6_Vb_vlut32_VbVbI(unpack_q3_k_group_u8_planes((VQ), v_pos, (G), mask_03), v_lut, 0); \
        s0 = Q6_Vw_vrmpyacc_VwVubRb(s0, _w, (int32_t) (A0)); \
        s1 = Q6_Vw_vrmpyacc_VwVubRb(s1, _w, (int32_t) (A1)); \
        s2 = Q6_Vw_vrmpyacc_VwVubRb(s2, _w, (int32_t) (A2)); \
        s3 = Q6_Vw_vrmpyacc_VwVubRb(s3, _w, (int32_t) (A3)); \
    } while (0)

    {
        const uint64_t a0 = (uint64_t) q0[0], b0 = (uint64_t) q1[0], c0 = (uint64_t) q2[0], d0 = (uint64_t) q3[0];
        const uint64_t a1 = (uint64_t) q0[1], b1 = (uint64_t) q1[1], c1 = (uint64_t) q2[1], d1 = (uint64_t) q3[1];
        IQ3_LUT_STEP4(v_q0, 0, a0,       b0,       c0,       d0);
        IQ3_LUT_STEP4(v_q0, 1, a0 >> 32, b0 >> 32, c0 >> 32, d0 >> 32);
        IQ3_LUT_STEP4(v_q0, 2, a1,       b1,       c1,       d1);
        IQ3_LUT_STEP4(v_q0, 3, a1 >> 32, b1 >> 32, c1 >> 32, d1 >> 32);
    }
    {
        const uint64_t a2 = (uint64_t) q0[2], b2 = (uint64_t) q1[2], c2 = (uint64_t) q2[2], d2 = (uint64_t) q3[2];
        const uint64_t a3 = (uint64_t) q0[3], b3 = (uint64_t) q1[3], c3 = (uint64_t) q2[3], d3 = (uint64_t) q3[3];
        IQ3_LUT_STEP4(v_q1, 4, a2,       b2,       c2,       d2);
        IQ3_LUT_STEP4(v_q1, 5, a2 >> 32, b2 >> 32, c2 >> 32, d2 >> 32);
        IQ3_LUT_STEP4(v_q1, 6, a3,       b3,       c3,       d3);
        IQ3_LUT_STEP4(v_q1, 7, a3 >> 32, b3 >> 32, c3 >> 32, d3 >> 32);
    }
    #undef IQ3_LUT_STEP4
    *s0_out = s0; *s1_out = s1; *s2_out = s2; *s3_out = s3;
}

static void tiled_vec_dot_iq3_nl_32x1(const uint32_t n, float * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const float * restrict sz) {
    const uint8_t * restrict tile_ptr = (const uint8_t *) vx;
    const struct htp_q8_compact_b128 * restrict y0 = (const struct htp_q8_compact_b128 *) vy;

#if __HVX_ARCH__ >= 79
    HVX_Vector v_sum_qf = Q6_V_vzero();
#else
    HVX_Vector v_sum_float = Q6_V_vzero();
#endif
    const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector v_lut   = *(const HVX_Vector *) kvalues_iq3nl_u8_lut;

    const uint32_t n_tiles64 = n / 64u;
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (uint32_t kt = 0; kt < n_tiles64; ++kt) {
        const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + kt * 896u);
        const struct htp_q8_compact_b128 * restrict b0 = y0 + (kt >> 1);
        const uint32_t sub = (kt & 1u) * 2u;

        const HVX_Vector lo0 = accum_iq3_nl_compact_32x1(vptr[0], vptr[1], vptr[2], mask_03, v_lut,
            (const int64_t *) (b0->q + sub * 32u), b0->sum_x8[sub]);
        const HVX_Vector hi0 = accum_iq3_nl_compact_32x1(vptr[3], vptr[4], vptr[5], mask_03, v_lut,
            (const int64_t *) (b0->q + (sub + 1u) * 32u), b0->sum_x8[sub + 1u]);

        const HVX_Vector v_sw = Q6_Vh_vshuff_Vh(vptr[6]);
        const HVX_VectorPair sc0 = hvx_iq_nl_scale_pair_f32(v_sw, b0->ds_f16[sub], b0->ds_f16[sub + 1u]);

#if __HVX_ARCH__ >= 79
        v_sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(lo0), Q6_V_lo_W(sc0)));
        v_sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(hi0), Q6_V_hi_W(sc0)));
#else
        v_sum_float = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(lo0), Q6_V_lo_W(sc0)), v_sum_float));
        v_sum_float = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(hi0), Q6_V_hi_W(sc0)), v_sum_float));
#endif
    }

#if __HVX_ARCH__ >= 79
    const HVX_Vector v_sum_float = Q6_Vsf_equals_Vqf32(v_sum_qf);
#endif
    if (sz) {
        hvx_vec_store_u(s, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float, hvx_vmemu(sz)));
    } else {
        hvx_vec_store_u(s, valid_rows * sizeof(float), v_sum_float);
    }
}

static void tiled_vec_dot_iq3_nl_32x2(const uint32_t n, float * restrict s0, float * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows, const float * restrict sz0, const float * restrict sz1) {
    const uint8_t * restrict tile_ptr = (const uint8_t *) vx;
    const struct htp_q8_compact_b128 * restrict y0 = (const struct htp_q8_compact_b128 *) vy0;
    const struct htp_q8_compact_b128 * restrict y1 = (const struct htp_q8_compact_b128 *) vy1;

#if __HVX_ARCH__ >= 79
    HVX_Vector v_sum_qf_c0 = Q6_V_vzero();
    HVX_Vector v_sum_qf_c1 = Q6_V_vzero();
#else
    HVX_Vector v_sum_float_c0 = Q6_V_vzero();
    HVX_Vector v_sum_float_c1 = Q6_V_vzero();
#endif
    const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector v_lut   = *(const HVX_Vector *) kvalues_iq3nl_u8_lut;

    const uint32_t n_tiles64 = n / 64u;
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (uint32_t kt = 0; kt < n_tiles64; ++kt) {
        const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + kt * 896u);
        const struct htp_q8_compact_b128 * restrict b0 = y0 + (kt >> 1);
        const struct htp_q8_compact_b128 * restrict b1 = y1 + (kt >> 1);
        const uint32_t sub = (kt & 1u) * 2u;

        const HVX_VectorPair lo = accum_iq3_nl_compact_32x2(vptr[0], vptr[1], vptr[2], mask_03, v_lut,
            (const int64_t *) (b0->q + sub * 32u), (const int64_t *) (b1->q + sub * 32u),
            b0->sum_x8[sub], b1->sum_x8[sub]);

        const HVX_Vector v_sw = Q6_Vh_vshuff_Vh(vptr[6]);
        const HVX_VectorPair sc0 = hvx_iq_nl_scale_pair_f32(v_sw, b0->ds_f16[sub], b0->ds_f16[sub + 1u]);
        const HVX_VectorPair sc1 = hvx_iq_nl_scale_pair_f32(v_sw, b1->ds_f16[sub], b1->ds_f16[sub + 1u]);

#if __HVX_ARCH__ >= 79
        v_sum_qf_c0 = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf_c0, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(lo)), Q6_V_lo_W(sc0)));
        v_sum_qf_c1 = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf_c1, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(lo)), Q6_V_lo_W(sc1)));
#else
        v_sum_float_c0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(lo)), Q6_V_lo_W(sc0)), v_sum_float_c0));
        v_sum_float_c1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(lo)), Q6_V_lo_W(sc1)), v_sum_float_c1));
#endif

        const HVX_VectorPair hi = accum_iq3_nl_compact_32x2(vptr[3], vptr[4], vptr[5], mask_03, v_lut,
            (const int64_t *) (b0->q + (sub + 1u) * 32u), (const int64_t *) (b1->q + (sub + 1u) * 32u),
            b0->sum_x8[sub + 1u], b1->sum_x8[sub + 1u]);

#if __HVX_ARCH__ >= 79
        v_sum_qf_c0 = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf_c0, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(hi)), Q6_V_hi_W(sc0)));
        v_sum_qf_c1 = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf_c1, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(hi)), Q6_V_hi_W(sc1)));
#else
        v_sum_float_c0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(hi)), Q6_V_hi_W(sc0)), v_sum_float_c0));
        v_sum_float_c1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(hi)), Q6_V_hi_W(sc1)), v_sum_float_c1));
#endif
    }

#if __HVX_ARCH__ >= 79
    const HVX_Vector v_sum_float_c0 = Q6_Vsf_equals_Vqf32(v_sum_qf_c0);
    const HVX_Vector v_sum_float_c1 = Q6_Vsf_equals_Vqf32(v_sum_qf_c1);
#endif
    if (sz0) {
        hvx_vec_store_u(s0, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float_c0, hvx_vmemu(sz0)));
        hvx_vec_store_u(s1, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float_c1, hvx_vmemu(sz1)));
    } else {
        hvx_vec_store_u(s0, valid_rows * sizeof(float), v_sum_float_c0);
        hvx_vec_store_u(s1, valid_rows * sizeof(float), v_sum_float_c1);
    }
}

static void tiled_vec_dot_iq3_nl_32x4(
        const uint32_t n,
        float * restrict s0, float * restrict s1, float * restrict s2, float * restrict s3,
        const void * restrict vx,
        const void * restrict vy0, const void * restrict vy1,
        const void * restrict vy2, const void * restrict vy3,
        uint32_t valid_rows,
        const float * restrict sz0, const float * restrict sz1,
        const float * restrict sz2, const float * restrict sz3) {
    const uint8_t * restrict tile_ptr = (const uint8_t *) vx;
    const struct htp_q8_compact_b128 * restrict y0 = (const struct htp_q8_compact_b128 *) vy0;
    const struct htp_q8_compact_b128 * restrict y1 = (const struct htp_q8_compact_b128 *) vy1;
    const struct htp_q8_compact_b128 * restrict y2 = (const struct htp_q8_compact_b128 *) vy2;
    const struct htp_q8_compact_b128 * restrict y3 = (const struct htp_q8_compact_b128 *) vy3;

    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector acc1 = Q6_V_vzero();
    HVX_Vector acc2 = Q6_V_vzero();
    HVX_Vector acc3 = Q6_V_vzero();
    const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector v_lut   = *(const HVX_Vector *) kvalues_iq3nl_u8_lut;

    const uint32_t n_tiles64 = n / 64u;
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (uint32_t kt = 0; kt < n_tiles64; ++kt) {
        const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + kt * 896u);
        const struct htp_q8_compact_b128 * restrict b0 = y0 + (kt >> 1);
        const struct htp_q8_compact_b128 * restrict b1 = y1 + (kt >> 1);
        const struct htp_q8_compact_b128 * restrict b2 = y2 + (kt >> 1);
        const struct htp_q8_compact_b128 * restrict b3 = y3 + (kt >> 1);
        const uint32_t sub_base = (kt & 1u) * 2u;
        const HVX_Vector v_sw = Q6_Vh_vshuff_Vh(vptr[6]);

#if defined(__clang__)
        #pragma clang loop unroll(disable)
#endif
        for (uint32_t half = 0; half < 2u; ++half) {
            const HVX_Vector * restrict vp = vptr + half * 3u;
            const uint32_t sub = sub_base + half;
            HVX_Vector r0, r1, r2, r3;
            accum_iq3_nl_compact_32x4(vp[0], vp[1], vp[2], mask_03, v_lut,
                (const int64_t *) (b0->q + sub * 32u), (const int64_t *) (b1->q + sub * 32u),
                (const int64_t *) (b2->q + sub * 32u), (const int64_t *) (b3->q + sub * 32u),
                b0->sum_x8[sub], b1->sum_x8[sub], b2->sum_x8[sub], b3->sum_x8[sub],
                &r0, &r1, &r2, &r3);

#if __HVX_ARCH__ < 79
            __asm__ volatile("" : "+v"(acc0), "+v"(acc1), "+v"(acc2), "+v"(acc3));
#endif
            acc0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(r0), hvx_iq_nl_scale_one_f32(v_sw, b0->ds_f16[sub], (int) half)), acc0));
            acc1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(r1), hvx_iq_nl_scale_one_f32(v_sw, b1->ds_f16[sub], (int) half)), acc1));
            acc2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(r2), hvx_iq_nl_scale_one_f32(v_sw, b2->ds_f16[sub], (int) half)), acc2));
            acc3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(r3), hvx_iq_nl_scale_one_f32(v_sw, b3->ds_f16[sub], (int) half)), acc3));
        }
    }

    hvx_vec_store_4rows_f32(s0, s1, s2, s3, acc0, acc1, acc2, acc3, valid_rows, sz0, sz1, sz2, sz3);
}

// Unpack 128 x UE5M3 unsigned 8-bit scales -> 2 x 64 IEEE FP16 scales in 2 HVX ops.
// Q6_V_lo_W = d0[0..31] | d1[0..31], Q6_V_hi_W = d2[0..31] | d3[0..31].
static inline HVX_VectorPair hvx_ue5m3_unpack_fp16(HVX_Vector v_u8) {
    const HVX_VectorPair vp_u16 = Q6_Wuh_vunpack_Vub(v_u8);
    return Q6_W_vcombine_VV(
        Q6_Vh_vasl_VhR(Q6_V_hi_W(vp_u16), 7),
        Q6_Vh_vasl_VhR(Q6_V_lo_W(vp_u16), 7));
}

// ============================================================================
// IQ2_NL_G16 (g=16, 1-byte UE5M3 scale, 640 B / 32x64 tile = 5 x 128B, 2.500 bpw)
// Unpacks 128B UE5M3 scales -> 2 x 64 IEEE FP16 in 2 HVX ops, then splits each
// 32-element half into two 16-element blocks using precomputed sum_lo16 / sum_hi16.
// ============================================================================

static inline HVX_VectorPair accum_iq2_nl_g16_half_32x2(
        HVX_Vector v_q, HVX_Vector mask_03, HVX_Vector v_lut,
        const int64_t * restrict q0, const int64_t * restrict q1,
        int32_t sum16_0, int32_t sum16_1) {
    HVX_Vector s0 = Q6_V_vsplat_R(-128 * sum16_0);
    HVX_Vector s1 = Q6_V_vsplat_R(-128 * sum16_1);

    #define IQ2G16_LUT_STEP2(SH, MASKED, A0, A1) do { \
        HVX_Vector _idx = (SH) ? Q6_Vub_vlsr_VubR(v_q, (SH)) : v_q; \
        if (MASKED) _idx = Q6_V_vand_VV(_idx, mask_03); \
        HVX_Vector _w = Q6_Vb_vlut32_VbVbI(_idx, v_lut, 0); \
        s0 = Q6_Vw_vrmpyacc_VwVubRb(s0, _w, (int32_t) (A0)); \
        s1 = Q6_Vw_vrmpyacc_VwVubRb(s1, _w, (int32_t) (A1)); \
    } while (0)

    const uint64_t a0 = (uint64_t) q0[0], b0 = (uint64_t) q1[0];
    const uint64_t a1 = (uint64_t) q0[1], b1 = (uint64_t) q1[1];
    IQ2G16_LUT_STEP2(0, 1, a0,       b0);
    IQ2G16_LUT_STEP2(2, 1, a0 >> 32, b0 >> 32);
    IQ2G16_LUT_STEP2(4, 1, a1,       b1);
    IQ2G16_LUT_STEP2(6, 0, a1 >> 32, b1 >> 32);
    #undef IQ2G16_LUT_STEP2
    return Q6_W_vcombine_VV(s1, s0);
}

static inline void accum_iq2_nl_g16_half_32x4(
        HVX_Vector v_q, HVX_Vector mask_03, HVX_Vector v_lut,
        const int64_t * restrict q0, const int64_t * restrict q1,
        const int64_t * restrict q2, const int64_t * restrict q3,
        int32_t sum16_0, int32_t sum16_1, int32_t sum16_2, int32_t sum16_3,
        HVX_Vector * restrict s0_out, HVX_Vector * restrict s1_out,
        HVX_Vector * restrict s2_out, HVX_Vector * restrict s3_out) {
    HVX_Vector s0 = Q6_V_vsplat_R(-128 * sum16_0);
    HVX_Vector s1 = Q6_V_vsplat_R(-128 * sum16_1);
    HVX_Vector s2 = Q6_V_vsplat_R(-128 * sum16_2);
    HVX_Vector s3 = Q6_V_vsplat_R(-128 * sum16_3);

    #define IQ2G16_LUT_STEP4(SH, MASKED, A0, A1, A2, A3) do { \
        HVX_Vector _idx = (SH) ? Q6_Vub_vlsr_VubR(v_q, (SH)) : v_q; \
        if (MASKED) _idx = Q6_V_vand_VV(_idx, mask_03); \
        HVX_Vector _w = Q6_Vb_vlut32_VbVbI(_idx, v_lut, 0); \
        s0 = Q6_Vw_vrmpyacc_VwVubRb(s0, _w, (int32_t) (A0)); \
        s1 = Q6_Vw_vrmpyacc_VwVubRb(s1, _w, (int32_t) (A1)); \
        s2 = Q6_Vw_vrmpyacc_VwVubRb(s2, _w, (int32_t) (A2)); \
        s3 = Q6_Vw_vrmpyacc_VwVubRb(s3, _w, (int32_t) (A3)); \
    } while (0)

    const uint64_t a0 = (uint64_t) q0[0], b0 = (uint64_t) q1[0], c0 = (uint64_t) q2[0], d0 = (uint64_t) q3[0];
    const uint64_t a1 = (uint64_t) q0[1], b1 = (uint64_t) q1[1], c1 = (uint64_t) q2[1], d1 = (uint64_t) q3[1];
    IQ2G16_LUT_STEP4(0, 1, a0,       b0,       c0,       d0);
    IQ2G16_LUT_STEP4(2, 1, a0 >> 32, b0 >> 32, c0 >> 32, d0 >> 32);
    IQ2G16_LUT_STEP4(4, 1, a1,       b1,       c1,       d1);
    IQ2G16_LUT_STEP4(6, 0, a1 >> 32, b1 >> 32, c1 >> 32, d1 >> 32);
    #undef IQ2G16_LUT_STEP4
    *s0_out = s0; *s1_out = s1; *s2_out = s2; *s3_out = s3;
}

// 4-bit Dual-LUT tables for IQ2_NL_G16 32x1 (even bytes 0..30):
// Given a 4-bit nibble x in [0..15] = (hi2 << 2) | lo2 (upper bits 7:4 == 0),
// lo2_lut[x] = kvalues_iq2nl_u8[x & 3] and hi2_lut[x] = kvalues_iq2nl_u8[x >> 2],
// cutting per-vector unpack from 3 vlsr + 3 vand (6 ops) to 1 vand + 1 vlsr (2 ops).
static const uint8_t __attribute__((aligned(VLEN))) kvalues_iq2nl_lo2_u8_lut[128] = {
    29, 0,  98, 0, 158, 0, 227, 0,  29, 0,  98, 0, 158, 0, 227, 0,
    29, 0,  98, 0, 158, 0, 227, 0,  29, 0,  98, 0, 158, 0, 227, 0,
};
static const uint8_t __attribute__((aligned(VLEN))) kvalues_iq2nl_hi2_u8_lut[128] = {
    29, 0,  29, 0,  29, 0,  29, 0,  98, 0,  98, 0,  98, 0,  98, 0,
   158, 0, 158, 0, 158, 0, 158, 0, 227, 0, 227, 0, 227, 0, 227, 0,
};

static inline HVX_VectorPair accum_iq2_nl_g16_pair_32x1(
        HVX_Vector v_q0, HVX_Vector v_q1, HVX_Vector mask_0f,
        HVX_Vector v_lut_lo, HVX_Vector v_lut_hi,
        const int64_t * restrict q0, int32_t sum_lo16, int32_t sum_hi16) {
    // Interleave lo (k=0..15) and hi (k=16..31) to hide 2-cycle vrmpyacc latency.
    HVX_Vector s_lo = Q6_V_vsplat_R(-128 * sum_lo16);
    HVX_Vector s_hi = Q6_V_vsplat_R(-128 * sum_hi16);
    const HVX_Vector u0 = Q6_V_vand_VV(v_q0, mask_0f);
    const HVX_Vector u1 = Q6_V_vand_VV(v_q1, mask_0f);
    const HVX_Vector t0 = Q6_Vub_vlsr_VubR(v_q0, 4);
    const HVX_Vector t1 = Q6_Vub_vlsr_VubR(v_q1, 4);
    const uint64_t a0 = (uint64_t) q0[0], a2 = (uint64_t) q0[2];
    s_lo = Q6_Vw_vrmpyacc_VwVubRb(s_lo, Q6_Vb_vlut32_VbVbI(u0, v_lut_lo, 0), (int32_t) a0);
    s_hi = Q6_Vw_vrmpyacc_VwVubRb(s_hi, Q6_Vb_vlut32_VbVbI(u1, v_lut_lo, 0), (int32_t) a2);
    s_lo = Q6_Vw_vrmpyacc_VwVubRb(s_lo, Q6_Vb_vlut32_VbVbI(u0, v_lut_hi, 0), (int32_t) (a0 >> 32));
    s_hi = Q6_Vw_vrmpyacc_VwVubRb(s_hi, Q6_Vb_vlut32_VbVbI(u1, v_lut_hi, 0), (int32_t) (a2 >> 32));
    const uint64_t a1 = (uint64_t) q0[1], a3 = (uint64_t) q0[3];
    s_lo = Q6_Vw_vrmpyacc_VwVubRb(s_lo, Q6_Vb_vlut32_VbVbI(t0, v_lut_lo, 0), (int32_t) a1);
    s_hi = Q6_Vw_vrmpyacc_VwVubRb(s_hi, Q6_Vb_vlut32_VbVbI(t1, v_lut_lo, 0), (int32_t) a3);
    s_lo = Q6_Vw_vrmpyacc_VwVubRb(s_lo, Q6_Vb_vlut32_VbVbI(t0, v_lut_hi, 0), (int32_t) (a1 >> 32));
    s_hi = Q6_Vw_vrmpyacc_VwVubRb(s_hi, Q6_Vb_vlut32_VbVbI(t1, v_lut_hi, 0), (int32_t) (a3 >> 32));
    return Q6_W_vcombine_VV(s_hi, s_lo);
}

static void tiled_vec_dot_iq2_nl_g16_32x1(const uint32_t n, float * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const float * restrict sz) {
    const uint8_t * restrict tile_ptr = (const uint8_t *) vx;
    const struct htp_q8_compact_b128 * restrict y0 = (const struct htp_q8_compact_b128 *) vy;

    // Keep v_sum_float (IEEE FP32) as the sole cross-branch accumulator so HVX >= v79
    // never merges a Vqf32 value with an untyped vzero across if (n_tiles64 > 0u),
    // preventing LLVM from inserting a cancelling vX.qf32 = vX.sf when inlined.
    HVX_Vector v_sum_float = Q6_V_vzero();
    const HVX_Vector mask_0f  = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v_lut_lo = *(const HVX_Vector *) kvalues_iq2nl_lo2_u8_lut;
    const HVX_Vector v_lut_hi = *(const HVX_Vector *) kvalues_iq2nl_hi2_u8_lut;

    const uint32_t n_tiles64 = n / 64u;
    if (n_tiles64 > 0u) {
#if __HVX_ARCH__ >= 79
        HVX_Vector v_sum_qf;
#endif
        const HVX_Vector * restrict vptr = (const HVX_Vector *) tile_ptr;
        const HVX_VectorPair sc_hl0 = hvx_ue5m3_unpack_fp16(vptr[4]);
        HVX_VectorPair p_hl = accum_iq2_nl_g16_pair_32x1(vptr[0], vptr[1], mask_0f, v_lut_lo, v_lut_hi,
            (const int64_t *) y0->q, y0->sum_lo16[0], y0->sum_hi16[0]);
        HVX_Vector p_sw = Q6_Vh_vshuff_Vh(Q6_V_lo_W(sc_hl0));
        uint32_t   p_ds = y0->ds_f16[0] & 0xFFFFu;

        // Half 1 of tile 0 overlapped with Half 0 FP scaling
        {
            const HVX_VectorPair c_hl = accum_iq2_nl_g16_pair_32x1(vptr[2], vptr[3], mask_0f, v_lut_lo, v_lut_hi,
                (const int64_t *) (y0->q + 32u), y0->sum_lo16[1], y0->sum_hi16[1]);
            const HVX_Vector h_qf = scale_q6_k_qf32(Q6_V_lo_W(p_hl), Q6_V_hi_W(p_hl), p_sw, Q6_Vh_vsplat_R((int32_t) p_ds));
#if __HVX_ARCH__ >= 79
            v_sum_qf = h_qf;
#else
            v_sum_float = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(h_qf, v_sum_float));
#endif
            p_hl = c_hl;
            p_sw = Q6_Vh_vshuff_Vh(Q6_V_hi_W(sc_hl0));
            p_ds = y0->ds_f16[1] & 0xFFFFu;
        }
        vptr += 5;

        const struct htp_q8_compact_b128 * restrict b0 = y0;
#if defined(__clang__)
        #pragma clang loop unroll(disable)
#endif
        for (uint32_t kt = 1u; kt < n_tiles64; ++kt) {
            const uint32_t sub_base = (kt & 1u) * 2u;
            const HVX_VectorPair sc_hl = hvx_ue5m3_unpack_fp16(vptr[4]);

            // Half 0 (k=0..31) overlapped with previous Half 1 FP scale+accum
            {
                const uint32_t sub = sub_base;
                const HVX_VectorPair c_hl = accum_iq2_nl_g16_pair_32x1(vptr[0], vptr[1], mask_0f, v_lut_lo, v_lut_hi,
                    (const int64_t *) (b0->q + sub * 32u), b0->sum_lo16[sub], b0->sum_hi16[sub]);
                const HVX_Vector h_qf = scale_q6_k_qf32(Q6_V_lo_W(p_hl), Q6_V_hi_W(p_hl), p_sw, Q6_Vh_vsplat_R((int32_t) p_ds));
#if __HVX_ARCH__ >= 79
                v_sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf, h_qf);
#else
                v_sum_float = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(h_qf, v_sum_float));
#endif
                p_hl = c_hl;
                p_sw = Q6_Vh_vshuff_Vh(Q6_V_lo_W(sc_hl));
                p_ds = b0->ds_f16[sub] & 0xFFFFu;
            }

            // Half 1 (k=32..63) overlapped with Half 0 FP scale+accum
            {
                const uint32_t sub = sub_base + 1u;
                const HVX_VectorPair c_hl = accum_iq2_nl_g16_pair_32x1(vptr[2], vptr[3], mask_0f, v_lut_lo, v_lut_hi,
                    (const int64_t *) (b0->q + sub * 32u), b0->sum_lo16[sub], b0->sum_hi16[sub]);
                const HVX_Vector h_qf = scale_q6_k_qf32(Q6_V_lo_W(p_hl), Q6_V_hi_W(p_hl), p_sw, Q6_Vh_vsplat_R((int32_t) p_ds));
#if __HVX_ARCH__ >= 79
                v_sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf, h_qf);
#else
                v_sum_float = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(h_qf, v_sum_float));
#endif
                p_hl = c_hl;
                p_sw = Q6_Vh_vshuff_Vh(Q6_V_hi_W(sc_hl));
                p_ds = b0->ds_f16[sub] & 0xFFFFu;
            }
            vptr += 5;
            b0 += (kt & 1u);
        }

        // Epilogue
        {
            const HVX_Vector h_qf = scale_q6_k_qf32(Q6_V_lo_W(p_hl), Q6_V_hi_W(p_hl), p_sw, Q6_Vh_vsplat_R((int32_t) p_ds));
#if __HVX_ARCH__ >= 79
            v_sum_float = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf, h_qf));
#else
            v_sum_float = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(h_qf, v_sum_float));
#endif
        }
    }

    if (sz) {
        hvx_vec_store_u(s, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float, hvx_vmemu(sz)));
    } else {
        hvx_vec_store_u(s, valid_rows * sizeof(float), v_sum_float);
    }
}

static void tiled_vec_dot_iq2_nl_g16_32x2(const uint32_t n, float * restrict s0, float * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows, const float * restrict sz0, const float * restrict sz1) {
    const uint8_t * restrict tile_ptr = (const uint8_t *) vx;
    const struct htp_q8_compact_b128 * restrict y0 = (const struct htp_q8_compact_b128 *) vy0;
    const struct htp_q8_compact_b128 * restrict y1 = (const struct htp_q8_compact_b128 *) vy1;

#if __HVX_ARCH__ >= 79
    HVX_Vector v_sum_qf_c0 = Q6_V_vzero();
    HVX_Vector v_sum_qf_c1 = Q6_V_vzero();
#else
    HVX_Vector v_sum_float_c0 = Q6_V_vzero();
    HVX_Vector v_sum_float_c1 = Q6_V_vzero();
#endif
    const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector v_lut   = *(const HVX_Vector *) kvalues_iq2nl_u8_lut;

    const uint32_t n_tiles64 = n / 64u;
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (uint32_t kt = 0; kt < n_tiles64; ++kt) {
        const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + kt * 640u);
        const struct htp_q8_compact_b128 * restrict b0 = y0 + (kt >> 1);
        const struct htp_q8_compact_b128 * restrict b1 = y1 + (kt >> 1);
        const uint32_t sub_base = (kt & 1u) * 2u;

        const HVX_VectorPair sc_hl = hvx_ue5m3_unpack_fp16(vptr[4]);
        const HVX_Vector sc_h0 = Q6_V_lo_W(sc_hl);
        const HVX_Vector sc_h1 = Q6_V_hi_W(sc_hl);

        // Half 0 (k=0..31)
        {
            const uint32_t sub = sub_base;
            const int64_t * restrict q0 = (const int64_t *) (b0->q + sub * 32u);
            const int64_t * restrict q1 = (const int64_t *) (b1->q + sub * 32u);
            const HVX_Vector v_sw = Q6_Vh_vshuff_Vh(sc_h0);
            const HVX_VectorPair lo = accum_iq2_nl_g16_half_32x2(vptr[0], mask_03, v_lut,
                q0, q1, b0->sum_lo16[sub], b1->sum_lo16[sub]);
            const HVX_VectorPair sc0 = hvx_iq_nl_scale_pair_f32(v_sw, b0->ds_f16[sub], b0->ds_f16[sub]);
            const HVX_VectorPair sc1 = hvx_iq_nl_scale_pair_f32(v_sw, b1->ds_f16[sub], b1->ds_f16[sub]);
#if __HVX_ARCH__ >= 79
            v_sum_qf_c0 = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf_c0, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(lo)), Q6_V_lo_W(sc0)));
            v_sum_qf_c1 = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf_c1, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(lo)), Q6_V_lo_W(sc1)));
#else
            v_sum_float_c0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(lo)), Q6_V_lo_W(sc0)), v_sum_float_c0));
            v_sum_float_c1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(lo)), Q6_V_lo_W(sc1)), v_sum_float_c1));
#endif
            const HVX_VectorPair hi = accum_iq2_nl_g16_half_32x2(vptr[1], mask_03, v_lut,
                q0 + 2, q1 + 2, b0->sum_hi16[sub], b1->sum_hi16[sub]);
#if __HVX_ARCH__ >= 79
            v_sum_qf_c0 = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf_c0, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(hi)), Q6_V_hi_W(sc0)));
            v_sum_qf_c1 = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf_c1, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(hi)), Q6_V_hi_W(sc1)));
#else
            v_sum_float_c0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(hi)), Q6_V_hi_W(sc0)), v_sum_float_c0));
            v_sum_float_c1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(hi)), Q6_V_hi_W(sc1)), v_sum_float_c1));
#endif
        }

        // Half 1 (k=32..63)
        {
            const uint32_t sub = sub_base + 1u;
            const int64_t * restrict q0 = (const int64_t *) (b0->q + sub * 32u);
            const int64_t * restrict q1 = (const int64_t *) (b1->q + sub * 32u);
            const HVX_Vector v_sw = Q6_Vh_vshuff_Vh(sc_h1);
            const HVX_VectorPair lo = accum_iq2_nl_g16_half_32x2(vptr[2], mask_03, v_lut,
                q0, q1, b0->sum_lo16[sub], b1->sum_lo16[sub]);
            const HVX_VectorPair sc0 = hvx_iq_nl_scale_pair_f32(v_sw, b0->ds_f16[sub], b0->ds_f16[sub]);
            const HVX_VectorPair sc1 = hvx_iq_nl_scale_pair_f32(v_sw, b1->ds_f16[sub], b1->ds_f16[sub]);
#if __HVX_ARCH__ >= 79
            v_sum_qf_c0 = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf_c0, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(lo)), Q6_V_lo_W(sc0)));
            v_sum_qf_c1 = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf_c1, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(lo)), Q6_V_lo_W(sc1)));
#else
            v_sum_float_c0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(lo)), Q6_V_lo_W(sc0)), v_sum_float_c0));
            v_sum_float_c1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(lo)), Q6_V_lo_W(sc1)), v_sum_float_c1));
#endif
            const HVX_VectorPair hi = accum_iq2_nl_g16_half_32x2(vptr[3], mask_03, v_lut,
                q0 + 2, q1 + 2, b0->sum_hi16[sub], b1->sum_hi16[sub]);
#if __HVX_ARCH__ >= 79
            v_sum_qf_c0 = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf_c0, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(hi)), Q6_V_hi_W(sc0)));
            v_sum_qf_c1 = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf_c1, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(hi)), Q6_V_hi_W(sc1)));
#else
            v_sum_float_c0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(hi)), Q6_V_hi_W(sc0)), v_sum_float_c0));
            v_sum_float_c1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(hi)), Q6_V_hi_W(sc1)), v_sum_float_c1));
#endif
        }
    }

#if __HVX_ARCH__ >= 79
    const HVX_Vector v_sum_float_c0 = Q6_Vsf_equals_Vqf32(v_sum_qf_c0);
    const HVX_Vector v_sum_float_c1 = Q6_Vsf_equals_Vqf32(v_sum_qf_c1);
#endif
    if (sz0) {
        hvx_vec_store_u(s0, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float_c0, hvx_vmemu(sz0)));
        hvx_vec_store_u(s1, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float_c1, hvx_vmemu(sz1)));
    } else {
        hvx_vec_store_u(s0, valid_rows * sizeof(float), v_sum_float_c0);
        hvx_vec_store_u(s1, valid_rows * sizeof(float), v_sum_float_c1);
    }
}

static inline HVX_Vector hvx_ue5m3_half_shuff_fp16(HVX_Vector v_u8, uint32_t half) {
    const HVX_VectorPair vp_u16 = Q6_Wuh_vunpack_Vub(v_u8);
    const HVX_Vector v_h = half ? Q6_V_hi_W(vp_u16) : Q6_V_lo_W(vp_u16);
    return Q6_Vh_vshuff_Vh(Q6_Vh_vasl_VhR(v_h, 7));
}

static void tiled_vec_dot_iq2_nl_g16_32x4(
        const uint32_t n,
        float * restrict s0, float * restrict s1, float * restrict s2, float * restrict s3,
        const void * restrict vx,
        const void * restrict vy0, const void * restrict vy1,
        const void * restrict vy2, const void * restrict vy3,
        uint32_t valid_rows,
        const float * restrict sz0, const float * restrict sz1,
        const float * restrict sz2, const float * restrict sz3) {
    const uint8_t * restrict tile_ptr = (const uint8_t *) vx;
    const struct htp_q8_compact_b128 * restrict y0 = (const struct htp_q8_compact_b128 *) vy0;
    const struct htp_q8_compact_b128 * restrict y1 = (const struct htp_q8_compact_b128 *) vy1;
    const struct htp_q8_compact_b128 * restrict y2 = (const struct htp_q8_compact_b128 *) vy2;
    const struct htp_q8_compact_b128 * restrict y3 = (const struct htp_q8_compact_b128 *) vy3;

    // Loop-carried IEEE Vsf accumulators (Rule 6ad: immune to LLVM 21 qf32 tag-loss).
    HVX_Vector v_sum_float_c0 = Q6_V_vzero();
    HVX_Vector v_sum_float_c1 = Q6_V_vzero();
    HVX_Vector v_sum_float_c2 = Q6_V_vzero();
    HVX_Vector v_sum_float_c3 = Q6_V_vzero();
    const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector v_lut   = *(const HVX_Vector *) kvalues_iq2nl_u8_lut;

    const uint32_t n_halves = n / 32u;
    if (n_halves > 0u) {
        // Software-pipelined 32-element half loop: overlaps FP scaling of half (h-1)
        // with INT vlut32 + vrmpy of half h, keeping live HVX regs <= 27 (0 spills).
        const HVX_Vector * restrict vp0 = (const HVX_Vector *) tile_ptr;
        HVX_Vector p_lo0, p_lo1, p_lo2, p_lo3;
        HVX_Vector p_hi0, p_hi1, p_hi2, p_hi3;
        accum_iq2_nl_g16_half_32x4(vp0[0], mask_03, v_lut,
            (const int64_t *) y0->q, (const int64_t *) y1->q,
            (const int64_t *) y2->q, (const int64_t *) y3->q,
            y0->sum_lo16[0], y1->sum_lo16[0], y2->sum_lo16[0], y3->sum_lo16[0],
            &p_lo0, &p_lo1, &p_lo2, &p_lo3);
        accum_iq2_nl_g16_half_32x4(vp0[1], mask_03, v_lut,
            (const int64_t *) y0->q + 2, (const int64_t *) y1->q + 2,
            (const int64_t *) y2->q + 2, (const int64_t *) y3->q + 2,
            y0->sum_hi16[0], y1->sum_hi16[0], y2->sum_hi16[0], y3->sum_hi16[0],
            &p_hi0, &p_hi1, &p_hi2, &p_hi3);
        HVX_Vector p_sw = hvx_ue5m3_half_shuff_fp16(vp0[4], 0u);
        uint32_t p_ds0 = y0->ds_f16[0] & 0xFFFFu;
        uint32_t p_ds1 = y1->ds_f16[0] & 0xFFFFu;
        uint32_t p_ds2 = y2->ds_f16[0] & 0xFFFFu;
        uint32_t p_ds3 = y3->ds_f16[0] & 0xFFFFu;

#if defined(__clang__)
        #pragma clang loop unroll(disable)
#endif
        for (uint32_t h = 1u; h < n_halves; ++h) {
            const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + (h >> 1) * 640u);
            const uint32_t half = h & 1u;
            const struct htp_q8_compact_b128 * restrict b0 = y0 + (h >> 2);
            const struct htp_q8_compact_b128 * restrict b1 = y1 + (h >> 2);
            const struct htp_q8_compact_b128 * restrict b2 = y2 + (h >> 2);
            const struct htp_q8_compact_b128 * restrict b3 = y3 + (h >> 2);
            const uint32_t sub = h & 3u;
            const int64_t * restrict q0 = (const int64_t *) (b0->q + sub * 32u);
            const int64_t * restrict q1 = (const int64_t *) (b1->q + sub * 32u);
            const int64_t * restrict q2 = (const int64_t *) (b2->q + sub * 32u);
            const int64_t * restrict q3 = (const int64_t *) (b3->q + sub * 32u);

            // Scale rows 0,1 of previous half -> immediately frees p_lo0,1 & p_hi0,1
            v_sum_float_c0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(scale_q6_k_qf32(p_lo0, p_hi0, p_sw, Q6_Vh_vsplat_R((int32_t) p_ds0)), v_sum_float_c0));
            v_sum_float_c1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(scale_q6_k_qf32(p_lo1, p_hi1, p_sw, Q6_Vh_vsplat_R((int32_t) p_ds1)), v_sum_float_c1));

            // Accumulate lo16 of current half
            HVX_Vector c_lo0, c_lo1, c_lo2, c_lo3;
            accum_iq2_nl_g16_half_32x4(vptr[half * 2u], mask_03, v_lut,
                q0, q1, q2, q3,
                b0->sum_lo16[sub], b1->sum_lo16[sub], b2->sum_lo16[sub], b3->sum_lo16[sub],
                &c_lo0, &c_lo1, &c_lo2, &c_lo3);

            // Scale rows 2,3 of previous half -> frees p_lo2,3, p_hi2,3, p_sw
            v_sum_float_c2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(scale_q6_k_qf32(p_lo2, p_hi2, p_sw, Q6_Vh_vsplat_R((int32_t) p_ds2)), v_sum_float_c2));
            v_sum_float_c3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(scale_q6_k_qf32(p_lo3, p_hi3, p_sw, Q6_Vh_vsplat_R((int32_t) p_ds3)), v_sum_float_c3));

            // Accumulate hi16 of current half
            HVX_Vector c_hi0, c_hi1, c_hi2, c_hi3;
            accum_iq2_nl_g16_half_32x4(vptr[half * 2u + 1u], mask_03, v_lut,
                q0 + 2, q1 + 2, q2 + 2, q3 + 2,
                b0->sum_hi16[sub], b1->sum_hi16[sub], b2->sum_hi16[sub], b3->sum_hi16[sub],
                &c_hi0, &c_hi1, &c_hi2, &c_hi3);

            p_lo0 = c_lo0; p_lo1 = c_lo1; p_lo2 = c_lo2; p_lo3 = c_lo3;
            p_hi0 = c_hi0; p_hi1 = c_hi1; p_hi2 = c_hi2; p_hi3 = c_hi3;
            p_sw  = hvx_ue5m3_half_shuff_fp16(vptr[4], half);
            p_ds0 = b0->ds_f16[sub] & 0xFFFFu;
            p_ds1 = b1->ds_f16[sub] & 0xFFFFu;
            p_ds2 = b2->ds_f16[sub] & 0xFFFFu;
            p_ds3 = b3->ds_f16[sub] & 0xFFFFu;
        }

#if __HVX_ARCH__ < 79
        __asm__ volatile("" : "+v"(v_sum_float_c0), "+v"(v_sum_float_c1), "+v"(v_sum_float_c2), "+v"(v_sum_float_c3));
#endif
        v_sum_float_c0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(scale_q6_k_qf32(p_lo0, p_hi0, p_sw, Q6_Vh_vsplat_R((int32_t) p_ds0)), v_sum_float_c0));
        v_sum_float_c1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(scale_q6_k_qf32(p_lo1, p_hi1, p_sw, Q6_Vh_vsplat_R((int32_t) p_ds1)), v_sum_float_c1));
        v_sum_float_c2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(scale_q6_k_qf32(p_lo2, p_hi2, p_sw, Q6_Vh_vsplat_R((int32_t) p_ds2)), v_sum_float_c2));
        v_sum_float_c3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(scale_q6_k_qf32(p_lo3, p_hi3, p_sw, Q6_Vh_vsplat_R((int32_t) p_ds3)), v_sum_float_c3));
    }

    hvx_vec_store_4rows_f32(s0, s1, s2, s3, v_sum_float_c0, v_sum_float_c1, v_sum_float_c2, v_sum_float_c3, valid_rows, sz0, sz1, sz2, sz3);
}

// ============================================================================
// IQ3_NL_G16 (g=16, 1-byte UE5M3 scale, 896 B / 32x64 tile = 7 x 128B, 3.500 bpw)
// Unpacks 128B UE5M3 scales -> 2 x 64 IEEE FP16 in 2 HVX ops, then splits each
// 32-element half into two 16-element blocks using precomputed sum_lo16 / sum_hi16.
// ============================================================================

static inline HVX_Vector accum_iq3_nl_g16_half_32x1(
        HVX_Vector v_q, HVX_Vector v_pos, int g_base, HVX_Vector mask_03, HVX_Vector v_lut,
        const int64_t * restrict q0, int32_t sum16_0) {
    HVX_Vector s0 = Q6_V_vsplat_R(-128 * sum16_0);
    const uint64_t a0 = (uint64_t) q0[0];
    const uint64_t a1 = (uint64_t) q0[1];
    s0 = Q6_Vw_vrmpyacc_VwVubRb(s0, Q6_Vb_vlut32_VbVbI(unpack_q3_k_group_u8_planes(v_q, v_pos, g_base + 0, mask_03), v_lut, 0), (int32_t) a0);
    s0 = Q6_Vw_vrmpyacc_VwVubRb(s0, Q6_Vb_vlut32_VbVbI(unpack_q3_k_group_u8_planes(v_q, v_pos, g_base + 1, mask_03), v_lut, 0), (int32_t) (a0 >> 32));
    s0 = Q6_Vw_vrmpyacc_VwVubRb(s0, Q6_Vb_vlut32_VbVbI(unpack_q3_k_group_u8_planes(v_q, v_pos, g_base + 2, mask_03), v_lut, 0), (int32_t) a1);
    s0 = Q6_Vw_vrmpyacc_VwVubRb(s0, Q6_Vb_vlut32_VbVbI(unpack_q3_k_group_u8_planes(v_q, v_pos, g_base + 3, mask_03), v_lut, 0), (int32_t) (a1 >> 32));
    return s0;
}

static inline HVX_VectorPair accum_iq3_nl_g16_half_32x2(
        HVX_Vector v_q, HVX_Vector v_pos, int g_base, HVX_Vector mask_03, HVX_Vector v_lut,
        const int64_t * restrict q0, const int64_t * restrict q1,
        int32_t sum16_0, int32_t sum16_1) {
    HVX_Vector s0 = Q6_V_vsplat_R(-128 * sum16_0);
    HVX_Vector s1 = Q6_V_vsplat_R(-128 * sum16_1);

    #define IQ3G16_LUT_STEP2(G, A0, A1) do { \
        HVX_Vector _w = Q6_Vb_vlut32_VbVbI(unpack_q3_k_group_u8_planes(v_q, v_pos, (G), mask_03), v_lut, 0); \
        s0 = Q6_Vw_vrmpyacc_VwVubRb(s0, _w, (int32_t) (A0)); \
        s1 = Q6_Vw_vrmpyacc_VwVubRb(s1, _w, (int32_t) (A1)); \
    } while (0)

    const uint64_t a0 = (uint64_t) q0[0], b0 = (uint64_t) q1[0];
    const uint64_t a1 = (uint64_t) q0[1], b1 = (uint64_t) q1[1];
    IQ3G16_LUT_STEP2(g_base + 0, a0,       b0);
    IQ3G16_LUT_STEP2(g_base + 1, a0 >> 32, b0 >> 32);
    IQ3G16_LUT_STEP2(g_base + 2, a1,       b1);
    IQ3G16_LUT_STEP2(g_base + 3, a1 >> 32, b1 >> 32);
    #undef IQ3G16_LUT_STEP2
    return Q6_W_vcombine_VV(s1, s0);
}

static inline void accum_iq3_nl_g16_half_32x4(
        HVX_Vector v_q, HVX_Vector v_pos, int g_base, HVX_Vector mask_03, HVX_Vector v_lut,
        const int64_t * restrict q0, const int64_t * restrict q1,
        const int64_t * restrict q2, const int64_t * restrict q3,
        int32_t sum16_0, int32_t sum16_1, int32_t sum16_2, int32_t sum16_3,
        HVX_Vector * restrict s0_out, HVX_Vector * restrict s1_out,
        HVX_Vector * restrict s2_out, HVX_Vector * restrict s3_out) {
    HVX_Vector s0 = Q6_V_vsplat_R(-128 * sum16_0);
    HVX_Vector s1 = Q6_V_vsplat_R(-128 * sum16_1);
    HVX_Vector s2 = Q6_V_vsplat_R(-128 * sum16_2);
    HVX_Vector s3 = Q6_V_vsplat_R(-128 * sum16_3);

    #define IQ3G16_LUT_STEP4(G, A0, A1, A2, A3) do { \
        HVX_Vector _w = Q6_Vb_vlut32_VbVbI(unpack_q3_k_group_u8_planes(v_q, v_pos, (G), mask_03), v_lut, 0); \
        s0 = Q6_Vw_vrmpyacc_VwVubRb(s0, _w, (int32_t) (A0)); \
        s1 = Q6_Vw_vrmpyacc_VwVubRb(s1, _w, (int32_t) (A1)); \
        s2 = Q6_Vw_vrmpyacc_VwVubRb(s2, _w, (int32_t) (A2)); \
        s3 = Q6_Vw_vrmpyacc_VwVubRb(s3, _w, (int32_t) (A3)); \
    } while (0)

    const uint64_t a0 = (uint64_t) q0[0], b0 = (uint64_t) q1[0], c0 = (uint64_t) q2[0], d0 = (uint64_t) q3[0];
    const uint64_t a1 = (uint64_t) q0[1], b1 = (uint64_t) q1[1], c1 = (uint64_t) q2[1], d1 = (uint64_t) q3[1];
    IQ3G16_LUT_STEP4(g_base + 0, a0,       b0,       c0,       d0);
    IQ3G16_LUT_STEP4(g_base + 1, a0 >> 32, b0 >> 32, c0 >> 32, d0 >> 32);
    IQ3G16_LUT_STEP4(g_base + 2, a1,       b1,       c1,       d1);
    IQ3G16_LUT_STEP4(g_base + 3, a1 >> 32, b1 >> 32, c1 >> 32, d1 >> 32);
    #undef IQ3G16_LUT_STEP4
    *s0_out = s0; *s1_out = s1; *s2_out = s2; *s3_out = s3;
}

static inline HVX_VectorPair accum_iq3_nl_g16_pair_32x1(
        HVX_Vector v_q0, HVX_Vector v_q1, HVX_Vector v_pos, HVX_Vector mask_03, HVX_Vector v_lut,
        const int64_t * restrict q0, int32_t sum_lo16, int32_t sum_hi16) {
    // Interleave lo (g=0..3) and hi (g=4..7) to hide 2-cycle vrmpyacc latency.
    HVX_Vector s_lo = Q6_V_vsplat_R(-128 * sum_lo16);
    HVX_Vector s_hi = Q6_V_vsplat_R(-128 * sum_hi16);
    const uint64_t a0 = (uint64_t) q0[0], a2 = (uint64_t) q0[2];
    s_lo = Q6_Vw_vrmpyacc_VwVubRb(s_lo, Q6_Vb_vlut32_VbVbI(unpack_q3_k_group_u8_planes(v_q0, v_pos, 0, mask_03), v_lut, 0), (int32_t) a0);
    s_hi = Q6_Vw_vrmpyacc_VwVubRb(s_hi, Q6_Vb_vlut32_VbVbI(unpack_q3_k_group_u8_planes(v_q1, v_pos, 4, mask_03), v_lut, 0), (int32_t) a2);
    s_lo = Q6_Vw_vrmpyacc_VwVubRb(s_lo, Q6_Vb_vlut32_VbVbI(unpack_q3_k_group_u8_planes(v_q0, v_pos, 1, mask_03), v_lut, 0), (int32_t) (a0 >> 32));
    s_hi = Q6_Vw_vrmpyacc_VwVubRb(s_hi, Q6_Vb_vlut32_VbVbI(unpack_q3_k_group_u8_planes(v_q1, v_pos, 5, mask_03), v_lut, 0), (int32_t) (a2 >> 32));
    const uint64_t a1 = (uint64_t) q0[1], a3 = (uint64_t) q0[3];
    s_lo = Q6_Vw_vrmpyacc_VwVubRb(s_lo, Q6_Vb_vlut32_VbVbI(unpack_q3_k_group_u8_planes(v_q0, v_pos, 2, mask_03), v_lut, 0), (int32_t) a1);
    s_hi = Q6_Vw_vrmpyacc_VwVubRb(s_hi, Q6_Vb_vlut32_VbVbI(unpack_q3_k_group_u8_planes(v_q1, v_pos, 6, mask_03), v_lut, 0), (int32_t) a3);
    s_lo = Q6_Vw_vrmpyacc_VwVubRb(s_lo, Q6_Vb_vlut32_VbVbI(unpack_q3_k_group_u8_planes(v_q0, v_pos, 3, mask_03), v_lut, 0), (int32_t) (a1 >> 32));
    s_hi = Q6_Vw_vrmpyacc_VwVubRb(s_hi, Q6_Vb_vlut32_VbVbI(unpack_q3_k_group_u8_planes(v_q1, v_pos, 7, mask_03), v_lut, 0), (int32_t) (a3 >> 32));
    return Q6_W_vcombine_VV(s_hi, s_lo);
}

static void tiled_vec_dot_iq3_nl_g16_32x1(const uint32_t n, float * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const float * restrict sz) {
    const uint8_t * restrict tile_ptr = (const uint8_t *) vx;
    const struct htp_q8_compact_b128 * restrict y0 = (const struct htp_q8_compact_b128 *) vy;

#if __HVX_ARCH__ >= 79
    HVX_Vector v_sum_qf = Q6_V_vzero();
#else
    HVX_Vector v_sum_float = Q6_V_vzero();
#endif
    const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector v_lut   = *(const HVX_Vector *) kvalues_iq3nl_u8_lut;

    const uint32_t n_tiles64 = n / 64u;
    if (n_tiles64 > 0u) {
        const HVX_Vector * restrict vptr = (const HVX_Vector *) tile_ptr;
        const HVX_VectorPair sc_hl0 = hvx_ue5m3_unpack_fp16(vptr[6]);
        HVX_VectorPair p_hl = accum_iq3_nl_g16_pair_32x1(vptr[0], vptr[1], vptr[2], mask_03, v_lut,
            (const int64_t *) y0->q, y0->sum_lo16[0], y0->sum_hi16[0]);
        HVX_Vector p_sw = Q6_Vh_vshuff_Vh(Q6_V_lo_W(sc_hl0));
        uint32_t   p_ds = y0->ds_f16[0] & 0xFFFFu;

        // Half 1 of tile 0 overlapped with Half 0 FP scaling
        {
            const HVX_VectorPair c_hl = accum_iq3_nl_g16_pair_32x1(vptr[3], vptr[4], vptr[5], mask_03, v_lut,
                (const int64_t *) (y0->q + 32u), y0->sum_lo16[1], y0->sum_hi16[1]);
            const HVX_Vector h_qf = scale_q6_k_qf32(Q6_V_lo_W(p_hl), Q6_V_hi_W(p_hl), p_sw, Q6_Vh_vsplat_R((int32_t) p_ds));
#if __HVX_ARCH__ >= 79
            v_sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf, h_qf);
#else
            v_sum_float = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(h_qf, v_sum_float));
#endif
            p_hl = c_hl;
            p_sw = Q6_Vh_vshuff_Vh(Q6_V_hi_W(sc_hl0));
            p_ds = y0->ds_f16[1] & 0xFFFFu;
        }
        vptr += 7;

#if defined(__clang__)
        #pragma clang loop unroll(disable)
#endif
        for (uint32_t kt = 1u; kt < n_tiles64; ++kt) {
            const struct htp_q8_compact_b128 * restrict b0 = y0 + (kt >> 1);
            const uint32_t sub_base = (kt & 1u) * 2u;

            const HVX_VectorPair sc_hl = hvx_ue5m3_unpack_fp16(vptr[6]);

            // Half 0 (k=0..31) overlapped with previous Half 1 FP scale+accum
            {
                const uint32_t sub = sub_base;
                const HVX_VectorPair c_hl = accum_iq3_nl_g16_pair_32x1(vptr[0], vptr[1], vptr[2], mask_03, v_lut,
                    (const int64_t *) (b0->q + sub * 32u), b0->sum_lo16[sub], b0->sum_hi16[sub]);
                const HVX_Vector h_qf = scale_q6_k_qf32(Q6_V_lo_W(p_hl), Q6_V_hi_W(p_hl), p_sw, Q6_Vh_vsplat_R((int32_t) p_ds));
#if __HVX_ARCH__ >= 79
                v_sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf, h_qf);
#else
                v_sum_float = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(h_qf, v_sum_float));
#endif
                p_hl = c_hl;
                p_sw = Q6_Vh_vshuff_Vh(Q6_V_lo_W(sc_hl));
                p_ds = b0->ds_f16[sub] & 0xFFFFu;
            }

            // Half 1 (k=32..63) overlapped with Half 0 FP scale+accum
            {
                const uint32_t sub = sub_base + 1u;
                const HVX_VectorPair c_hl = accum_iq3_nl_g16_pair_32x1(vptr[3], vptr[4], vptr[5], mask_03, v_lut,
                    (const int64_t *) (b0->q + sub * 32u), b0->sum_lo16[sub], b0->sum_hi16[sub]);
                const HVX_Vector h_qf = scale_q6_k_qf32(Q6_V_lo_W(p_hl), Q6_V_hi_W(p_hl), p_sw, Q6_Vh_vsplat_R((int32_t) p_ds));
#if __HVX_ARCH__ >= 79
                v_sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf, h_qf);
#else
                v_sum_float = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(h_qf, v_sum_float));
#endif
                p_hl = c_hl;
                p_sw = Q6_Vh_vshuff_Vh(Q6_V_hi_W(sc_hl));
                p_ds = b0->ds_f16[sub] & 0xFFFFu;
            }
            vptr += 7;
        }

        // Epilogue
        {
            const HVX_Vector h_qf = scale_q6_k_qf32(Q6_V_lo_W(p_hl), Q6_V_hi_W(p_hl), p_sw, Q6_Vh_vsplat_R((int32_t) p_ds));
#if __HVX_ARCH__ >= 79
            v_sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf, h_qf);
#else
            v_sum_float = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(h_qf, v_sum_float));
#endif
        }
    }

#if __HVX_ARCH__ >= 79
    const HVX_Vector v_sum_float = Q6_Vsf_equals_Vqf32(v_sum_qf);
#endif
    if (sz) {
        hvx_vec_store_u(s, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float, hvx_vmemu(sz)));
    } else {
        hvx_vec_store_u(s, valid_rows * sizeof(float), v_sum_float);
    }
}

static void tiled_vec_dot_iq3_nl_g16_32x2(const uint32_t n, float * restrict s0, float * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows, const float * restrict sz0, const float * restrict sz1) {
    const uint8_t * restrict tile_ptr = (const uint8_t *) vx;
    const struct htp_q8_compact_b128 * restrict b0 = (const struct htp_q8_compact_b128 *) vy0;
    const struct htp_q8_compact_b128 * restrict b1 = (const struct htp_q8_compact_b128 *) vy1;

#if __HVX_ARCH__ >= 79
    HVX_Vector v_sum_qf_c0 = Q6_V_vzero();
    HVX_Vector v_sum_qf_c1 = Q6_V_vzero();
#else
    HVX_Vector v_sum_float_c0 = Q6_V_vzero();
    HVX_Vector v_sum_float_c1 = Q6_V_vzero();
#endif
    const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector v_lut   = *(const HVX_Vector *) kvalues_iq3nl_u8_lut;

    const uint32_t n_tiles64 = n / 64u;
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (uint32_t kt = 0; kt < n_tiles64; ++kt) {
        const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + kt * 896u);
        const uint32_t sub_base = (kt & 1u) * 2u;

        // Unpack all 4 x 32 UE5M3 scales ONCE per 32x64 tile
        const HVX_VectorPair sc_hl = hvx_ue5m3_unpack_fp16(vptr[6]);
        const HVX_Vector sc_h0 = Q6_V_lo_W(sc_hl);
        const HVX_Vector sc_h1 = Q6_V_hi_W(sc_hl);

        // Half 0 (k=0..31)
        {
            const uint32_t sub = sub_base;
            const int64_t * restrict q0 = (const int64_t *) (b0->q + sub * 32u);
            const int64_t * restrict q1 = (const int64_t *) (b1->q + sub * 32u);
            const HVX_Vector v_sw = Q6_Vh_vshuff_Vh(sc_h0);

            const HVX_VectorPair lo = accum_iq3_nl_g16_half_32x2(vptr[0], vptr[2], 0, mask_03, v_lut,
                q0, q1, b0->sum_lo16[sub], b1->sum_lo16[sub]);
            const HVX_VectorPair hi = accum_iq3_nl_g16_half_32x2(vptr[1], vptr[2], 4, mask_03, v_lut,
                q0 + 2, q1 + 2, b0->sum_hi16[sub], b1->sum_hi16[sub]);

            const HVX_Vector h0_qf0 = scale_q6_k_qf32(Q6_V_lo_W(lo), Q6_V_lo_W(hi), v_sw, Q6_Vh_vsplat_R((int32_t) (b0->ds_f16[sub] & 0xFFFFu)));
            const HVX_Vector h0_qf1 = scale_q6_k_qf32(Q6_V_hi_W(lo), Q6_V_hi_W(hi), v_sw, Q6_Vh_vsplat_R((int32_t) (b1->ds_f16[sub] & 0xFFFFu)));
#if __HVX_ARCH__ >= 79
            v_sum_qf_c0 = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf_c0, h0_qf0);
            v_sum_qf_c1 = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf_c1, h0_qf1);
#else
            v_sum_float_c0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(h0_qf0, v_sum_float_c0));
            v_sum_float_c1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(h0_qf1, v_sum_float_c1));
#endif
        }

        // Half 1 (k=32..63)
        {
            const uint32_t sub = sub_base + 1u;
            const int64_t * restrict q0 = (const int64_t *) (b0->q + sub * 32u);
            const int64_t * restrict q1 = (const int64_t *) (b1->q + sub * 32u);
            const HVX_Vector v_sw = Q6_Vh_vshuff_Vh(sc_h1);

            const HVX_VectorPair lo = accum_iq3_nl_g16_half_32x2(vptr[3], vptr[5], 0, mask_03, v_lut,
                q0, q1, b0->sum_lo16[sub], b1->sum_lo16[sub]);
            const HVX_VectorPair hi = accum_iq3_nl_g16_half_32x2(vptr[4], vptr[5], 4, mask_03, v_lut,
                q0 + 2, q1 + 2, b0->sum_hi16[sub], b1->sum_hi16[sub]);

            const HVX_Vector h1_qf0 = scale_q6_k_qf32(Q6_V_lo_W(lo), Q6_V_lo_W(hi), v_sw, Q6_Vh_vsplat_R((int32_t) (b0->ds_f16[sub] & 0xFFFFu)));
            const HVX_Vector h1_qf1 = scale_q6_k_qf32(Q6_V_hi_W(lo), Q6_V_hi_W(hi), v_sw, Q6_Vh_vsplat_R((int32_t) (b1->ds_f16[sub] & 0xFFFFu)));
#if __HVX_ARCH__ >= 79
            v_sum_qf_c0 = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf_c0, h1_qf0);
            v_sum_qf_c1 = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf_c1, h1_qf1);
#else
            v_sum_float_c0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(h1_qf0, v_sum_float_c0));
            v_sum_float_c1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(h1_qf1, v_sum_float_c1));
#endif
        }

        const uint32_t adv = kt & 1u;
        b0 += adv; b1 += adv;
    }

#if __HVX_ARCH__ >= 79
    const HVX_Vector v_sum_float_c0 = Q6_Vsf_equals_Vqf32(v_sum_qf_c0);
    const HVX_Vector v_sum_float_c1 = Q6_Vsf_equals_Vqf32(v_sum_qf_c1);
#endif
    if (sz0) {
        hvx_vec_store_u(s0, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float_c0, hvx_vmemu(sz0)));
        hvx_vec_store_u(s1, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float_c1, hvx_vmemu(sz1)));
    } else {
        hvx_vec_store_u(s0, valid_rows * sizeof(float), v_sum_float_c0);
        hvx_vec_store_u(s1, valid_rows * sizeof(float), v_sum_float_c1);
    }
}

static void tiled_vec_dot_iq3_nl_g16_32x4(
        const uint32_t n,
        float * restrict s0, float * restrict s1, float * restrict s2, float * restrict s3,
        const void * restrict vx,
        const void * restrict vy0, const void * restrict vy1,
        const void * restrict vy2, const void * restrict vy3,
        uint32_t valid_rows,
        const float * restrict sz0, const float * restrict sz1,
        const float * restrict sz2, const float * restrict sz3) {
    const uint8_t * restrict tile_ptr = (const uint8_t *) vx;
    const struct htp_q8_compact_b128 * restrict y0 = (const struct htp_q8_compact_b128 *) vy0;
    const struct htp_q8_compact_b128 * restrict y1 = (const struct htp_q8_compact_b128 *) vy1;
    const struct htp_q8_compact_b128 * restrict y2 = (const struct htp_q8_compact_b128 *) vy2;
    const struct htp_q8_compact_b128 * restrict y3 = (const struct htp_q8_compact_b128 *) vy3;

    // Loop-carried IEEE Vsf accumulators (Rule 6ad: immune to LLVM 21 qf32 tag-loss).
    HVX_Vector v_sum_float_c0 = Q6_V_vzero();
    HVX_Vector v_sum_float_c1 = Q6_V_vzero();
    HVX_Vector v_sum_float_c2 = Q6_V_vzero();
    HVX_Vector v_sum_float_c3 = Q6_V_vzero();
    const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector v_lut   = *(const HVX_Vector *) kvalues_iq3nl_u8_lut;

    const uint32_t n_halves = n / 32u;
    if (n_halves > 0u) {
        const HVX_Vector * restrict vp0 = (const HVX_Vector *) tile_ptr;
        HVX_Vector p_lo0, p_lo1, p_lo2, p_lo3;
        HVX_Vector p_hi0, p_hi1, p_hi2, p_hi3;
        accum_iq3_nl_g16_half_32x4(vp0[0], vp0[2], 0, mask_03, v_lut,
            (const int64_t *) y0->q, (const int64_t *) y1->q,
            (const int64_t *) y2->q, (const int64_t *) y3->q,
            y0->sum_lo16[0], y1->sum_lo16[0], y2->sum_lo16[0], y3->sum_lo16[0],
            &p_lo0, &p_lo1, &p_lo2, &p_lo3);
        accum_iq3_nl_g16_half_32x4(vp0[1], vp0[2], 4, mask_03, v_lut,
            (const int64_t *) y0->q + 2, (const int64_t *) y1->q + 2,
            (const int64_t *) y2->q + 2, (const int64_t *) y3->q + 2,
            y0->sum_hi16[0], y1->sum_hi16[0], y2->sum_hi16[0], y3->sum_hi16[0],
            &p_hi0, &p_hi1, &p_hi2, &p_hi3);
        HVX_Vector p_sw = hvx_ue5m3_half_shuff_fp16(vp0[6], 0u);
        uint32_t p_ds0 = y0->ds_f16[0] & 0xFFFFu;
        uint32_t p_ds1 = y1->ds_f16[0] & 0xFFFFu;
        uint32_t p_ds2 = y2->ds_f16[0] & 0xFFFFu;
        uint32_t p_ds3 = y3->ds_f16[0] & 0xFFFFu;

#if defined(__clang__)
        #pragma clang loop unroll(disable)
#endif
        for (uint32_t h = 1u; h < n_halves; ++h) {
            const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + (h >> 1) * 896u);
            const uint32_t half = h & 1u;
            const HVX_Vector * restrict vp = vptr + half * 3u;
            const struct htp_q8_compact_b128 * restrict b0 = y0 + (h >> 2);
            const struct htp_q8_compact_b128 * restrict b1 = y1 + (h >> 2);
            const struct htp_q8_compact_b128 * restrict b2 = y2 + (h >> 2);
            const struct htp_q8_compact_b128 * restrict b3 = y3 + (h >> 2);
            const uint32_t sub = h & 3u;
            const int64_t * restrict q0 = (const int64_t *) (b0->q + sub * 32u);
            const int64_t * restrict q1 = (const int64_t *) (b1->q + sub * 32u);
            const int64_t * restrict q2 = (const int64_t *) (b2->q + sub * 32u);
            const int64_t * restrict q3 = (const int64_t *) (b3->q + sub * 32u);

            v_sum_float_c0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(scale_q6_k_qf32(p_lo0, p_hi0, p_sw, Q6_Vh_vsplat_R((int32_t) p_ds0)), v_sum_float_c0));
            v_sum_float_c1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(scale_q6_k_qf32(p_lo1, p_hi1, p_sw, Q6_Vh_vsplat_R((int32_t) p_ds1)), v_sum_float_c1));

            const HVX_Vector v_pos = vp[2];
            HVX_Vector c_lo0, c_lo1, c_lo2, c_lo3;
            accum_iq3_nl_g16_half_32x4(vp[0], v_pos, 0, mask_03, v_lut,
                q0, q1, q2, q3,
                b0->sum_lo16[sub], b1->sum_lo16[sub], b2->sum_lo16[sub], b3->sum_lo16[sub],
                &c_lo0, &c_lo1, &c_lo2, &c_lo3);

            v_sum_float_c2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(scale_q6_k_qf32(p_lo2, p_hi2, p_sw, Q6_Vh_vsplat_R((int32_t) p_ds2)), v_sum_float_c2));
            v_sum_float_c3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(scale_q6_k_qf32(p_lo3, p_hi3, p_sw, Q6_Vh_vsplat_R((int32_t) p_ds3)), v_sum_float_c3));

            HVX_Vector c_hi0, c_hi1, c_hi2, c_hi3;
            accum_iq3_nl_g16_half_32x4(vp[1], v_pos, 4, mask_03, v_lut,
                q0 + 2, q1 + 2, q2 + 2, q3 + 2,
                b0->sum_hi16[sub], b1->sum_hi16[sub], b2->sum_hi16[sub], b3->sum_hi16[sub],
                &c_hi0, &c_hi1, &c_hi2, &c_hi3);

            p_lo0 = c_lo0; p_lo1 = c_lo1; p_lo2 = c_lo2; p_lo3 = c_lo3;
            p_hi0 = c_hi0; p_hi1 = c_hi1; p_hi2 = c_hi2; p_hi3 = c_hi3;
            p_sw  = hvx_ue5m3_half_shuff_fp16(vptr[6], half);
            p_ds0 = b0->ds_f16[sub] & 0xFFFFu;
            p_ds1 = b1->ds_f16[sub] & 0xFFFFu;
            p_ds2 = b2->ds_f16[sub] & 0xFFFFu;
            p_ds3 = b3->ds_f16[sub] & 0xFFFFu;
        }

#if __HVX_ARCH__ < 79
        __asm__ volatile("" : "+v"(v_sum_float_c0), "+v"(v_sum_float_c1), "+v"(v_sum_float_c2), "+v"(v_sum_float_c3));
#endif
        v_sum_float_c0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(scale_q6_k_qf32(p_lo0, p_hi0, p_sw, Q6_Vh_vsplat_R((int32_t) p_ds0)), v_sum_float_c0));
        v_sum_float_c1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(scale_q6_k_qf32(p_lo1, p_hi1, p_sw, Q6_Vh_vsplat_R((int32_t) p_ds1)), v_sum_float_c1));
        v_sum_float_c2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(scale_q6_k_qf32(p_lo2, p_hi2, p_sw, Q6_Vh_vsplat_R((int32_t) p_ds2)), v_sum_float_c2));
        v_sum_float_c3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(scale_q6_k_qf32(p_lo3, p_hi3, p_sw, Q6_Vh_vsplat_R((int32_t) p_ds3)), v_sum_float_c3));
    }

    hvx_vec_store_4rows_f32(s0, s1, s2, s3, v_sum_float_c0, v_sum_float_c1, v_sum_float_c2, v_sum_float_c3, valid_rows, sz0, sz1, sz2, sz3);
}

// ============================================================================
// IQ5_NL_G16 (g=16, 1-byte UE5M3 scale, 1,408 B / 32x64 tile = 11 x 128B, 5.500 bpw)
// 32-entry symmetric INT8 Lloyd-Max codebook shifted by +128 into [1..255] at even bytes 0..62
// for single-instruction Q6_Vb_vlut32_VbVbI(u5, v_lut, 0) + Q6_Vw_vrmpyacc_VwVubRb,
// with exact -128*sum16 initialization (-(sum16 << 7)).
// ============================================================================

static const uint8_t kvalues_iq5nl_u8_lut[128] __attribute__((aligned(128))) = {
      1, 0,  23, 0,  38, 0,  49, 0,  58, 0,  66, 0,  74, 0,  81, 0,
     87, 0,  93, 0,  99, 0, 104, 0, 110, 0, 115, 0, 120, 0, 125, 0,
    131, 0, 136, 0, 141, 0, 146, 0, 152, 0, 157, 0, 163, 0, 169, 0,
    175, 0, 182, 0, 190, 0, 198, 0, 207, 0, 218, 0, 233, 0, 255, 0,
};

static inline HVX_Vector unpack_iq5_nl_g16_u5(
        HVX_Vector v_ql, HVX_Vector v_qh, int g, HVX_Vector mask_0f) {
    HVX_Vector v_lo = (g & 1) ? Q6_Vub_vlsr_VubR(v_ql, 4) : Q6_V_vand_VV(v_ql, mask_0f);
    HVX_VectorPred q_hi = Q6_Q_vand_VR(v_qh, 0x01010101u << g);
    return Q6_V_vandor_VQR(v_lo, q_hi, 0x10101010u);
}

static inline HVX_Vector accum_iq5_nl_g16_quarter_32x1(
        HVX_Vector v_ql0, HVX_Vector v_ql1, HVX_Vector v_qh, int g_base,
        HVX_Vector mask_0f, HVX_Vector v_lut,
        const int64_t * restrict q0, int32_t sum16_0) {
    HVX_Vector s0 = Q6_V_vsplat_R(-128 * sum16_0);
    const uint64_t a0 = (uint64_t) q0[0];
    const uint64_t a1 = (uint64_t) q0[1];
    s0 = Q6_Vw_vrmpyacc_VwVubRb(s0, Q6_Vb_vlut32_VbVbI(unpack_iq5_nl_g16_u5(v_ql0, v_qh, g_base + 0, mask_0f), v_lut, 0), (int32_t) a0);
    s0 = Q6_Vw_vrmpyacc_VwVubRb(s0, Q6_Vb_vlut32_VbVbI(unpack_iq5_nl_g16_u5(v_ql0, v_qh, g_base + 1, mask_0f), v_lut, 0), (int32_t) (a0 >> 32));
    s0 = Q6_Vw_vrmpyacc_VwVubRb(s0, Q6_Vb_vlut32_VbVbI(unpack_iq5_nl_g16_u5(v_ql1, v_qh, g_base + 2, mask_0f), v_lut, 0), (int32_t) a1);
    s0 = Q6_Vw_vrmpyacc_VwVubRb(s0, Q6_Vb_vlut32_VbVbI(unpack_iq5_nl_g16_u5(v_ql1, v_qh, g_base + 3, mask_0f), v_lut, 0), (int32_t) (a1 >> 32));
    return s0;
}

static inline HVX_VectorPair accum_iq5_nl_g16_quarter_32x2(
        HVX_Vector v_ql0, HVX_Vector v_ql1, HVX_Vector v_qh, int g_base,
        HVX_Vector mask_0f, HVX_Vector v_lut,
        const int64_t * restrict q0, const int64_t * restrict q1,
        int32_t sum16_0, int32_t sum16_1) {
    HVX_Vector s0 = Q6_V_vsplat_R(-128 * sum16_0);
    HVX_Vector s1 = Q6_V_vsplat_R(-128 * sum16_1);

    #define IQ5G16_LUT_STEP2(VQL, G, A0, A1) do { \
        HVX_Vector _w = Q6_Vb_vlut32_VbVbI(unpack_iq5_nl_g16_u5((VQL), v_qh, (G), mask_0f), v_lut, 0); \
        s0 = Q6_Vw_vrmpyacc_VwVubRb(s0, _w, (int32_t) (A0)); \
        s1 = Q6_Vw_vrmpyacc_VwVubRb(s1, _w, (int32_t) (A1)); \
    } while (0)

    const uint64_t a0 = (uint64_t) q0[0], b0 = (uint64_t) q1[0];
    const uint64_t a1 = (uint64_t) q0[1], b1 = (uint64_t) q1[1];
    IQ5G16_LUT_STEP2(v_ql0, g_base + 0, a0,       b0);
    IQ5G16_LUT_STEP2(v_ql0, g_base + 1, a0 >> 32, b0 >> 32);
    IQ5G16_LUT_STEP2(v_ql1, g_base + 2, a1,       b1);
    IQ5G16_LUT_STEP2(v_ql1, g_base + 3, a1 >> 32, b1 >> 32);
    #undef IQ5G16_LUT_STEP2
    return Q6_W_vcombine_VV(s1, s0);
}

static inline void accum_iq5_nl_g16_quarter_32x4(
        HVX_Vector v_ql0, HVX_Vector v_ql1, HVX_Vector v_qh, int g_base,
        HVX_Vector mask_0f, HVX_Vector v_lut,
        const int64_t * restrict q0, const int64_t * restrict q1,
        const int64_t * restrict q2, const int64_t * restrict q3,
        int32_t sum16_0, int32_t sum16_1, int32_t sum16_2, int32_t sum16_3,
        HVX_Vector * restrict s0_out, HVX_Vector * restrict s1_out,
        HVX_Vector * restrict s2_out, HVX_Vector * restrict s3_out) {
    HVX_Vector s0 = Q6_V_vsplat_R(-128 * sum16_0);
    HVX_Vector s1 = Q6_V_vsplat_R(-128 * sum16_1);
    HVX_Vector s2 = Q6_V_vsplat_R(-128 * sum16_2);
    HVX_Vector s3 = Q6_V_vsplat_R(-128 * sum16_3);

    #define IQ5G16_LUT_STEP4(VQL, G, A0, A1, A2, A3) do { \
        HVX_Vector _w = Q6_Vb_vlut32_VbVbI(unpack_iq5_nl_g16_u5((VQL), v_qh, (G), mask_0f), v_lut, 0); \
        s0 = Q6_Vw_vrmpyacc_VwVubRb(s0, _w, (int32_t) (A0)); \
        s1 = Q6_Vw_vrmpyacc_VwVubRb(s1, _w, (int32_t) (A1)); \
        s2 = Q6_Vw_vrmpyacc_VwVubRb(s2, _w, (int32_t) (A2)); \
        s3 = Q6_Vw_vrmpyacc_VwVubRb(s3, _w, (int32_t) (A3)); \
    } while (0)

    const uint64_t a0 = (uint64_t) q0[0], b0 = (uint64_t) q1[0], c0 = (uint64_t) q2[0], d0 = (uint64_t) q3[0];
    const uint64_t a1 = (uint64_t) q0[1], b1 = (uint64_t) q1[1], c1 = (uint64_t) q2[1], d1 = (uint64_t) q3[1];
    IQ5G16_LUT_STEP4(v_ql0, g_base + 0, a0,       b0,       c0,       d0);
    IQ5G16_LUT_STEP4(v_ql0, g_base + 1, a0 >> 32, b0 >> 32, c0 >> 32, d0 >> 32);
    IQ5G16_LUT_STEP4(v_ql1, g_base + 2, a1,       b1,       c1,       d1);
    IQ5G16_LUT_STEP4(v_ql1, g_base + 3, a1 >> 32, b1 >> 32, c1 >> 32, d1 >> 32);
    #undef IQ5G16_LUT_STEP4
    *s0_out = s0; *s1_out = s1; *s2_out = s2; *s3_out = s3;
}

static inline HVX_VectorPair accum_iq5_nl_g16_pair_32x1(
        HVX_Vector v_ql0, HVX_Vector v_ql1, HVX_Vector v_ql2, HVX_Vector v_ql3, HVX_Vector v_qh,
        HVX_Vector mask_0f, HVX_Vector v_lut,
        const int64_t * restrict q0, int32_t sum_lo16, int32_t sum_hi16) {
    // Interleave lo (g=0..3) and hi (g=4..7) to hide 2-cycle vrmpyacc latency.
    HVX_Vector s_lo = Q6_V_vsplat_R(-128 * sum_lo16);
    HVX_Vector s_hi = Q6_V_vsplat_R(-128 * sum_hi16);
    const uint64_t a0 = (uint64_t) q0[0], a2 = (uint64_t) q0[2];
    s_lo = Q6_Vw_vrmpyacc_VwVubRb(s_lo, Q6_Vb_vlut32_VbVbI(unpack_iq5_nl_g16_u5(v_ql0, v_qh, 0, mask_0f), v_lut, 0), (int32_t) a0);
    s_hi = Q6_Vw_vrmpyacc_VwVubRb(s_hi, Q6_Vb_vlut32_VbVbI(unpack_iq5_nl_g16_u5(v_ql2, v_qh, 4, mask_0f), v_lut, 0), (int32_t) a2);
    s_lo = Q6_Vw_vrmpyacc_VwVubRb(s_lo, Q6_Vb_vlut32_VbVbI(unpack_iq5_nl_g16_u5(v_ql0, v_qh, 1, mask_0f), v_lut, 0), (int32_t) (a0 >> 32));
    s_hi = Q6_Vw_vrmpyacc_VwVubRb(s_hi, Q6_Vb_vlut32_VbVbI(unpack_iq5_nl_g16_u5(v_ql2, v_qh, 5, mask_0f), v_lut, 0), (int32_t) (a2 >> 32));
    const uint64_t a1 = (uint64_t) q0[1], a3 = (uint64_t) q0[3];
    s_lo = Q6_Vw_vrmpyacc_VwVubRb(s_lo, Q6_Vb_vlut32_VbVbI(unpack_iq5_nl_g16_u5(v_ql1, v_qh, 2, mask_0f), v_lut, 0), (int32_t) a1);
    s_hi = Q6_Vw_vrmpyacc_VwVubRb(s_hi, Q6_Vb_vlut32_VbVbI(unpack_iq5_nl_g16_u5(v_ql3, v_qh, 6, mask_0f), v_lut, 0), (int32_t) a3);
    s_lo = Q6_Vw_vrmpyacc_VwVubRb(s_lo, Q6_Vb_vlut32_VbVbI(unpack_iq5_nl_g16_u5(v_ql1, v_qh, 3, mask_0f), v_lut, 0), (int32_t) (a1 >> 32));
    s_hi = Q6_Vw_vrmpyacc_VwVubRb(s_hi, Q6_Vb_vlut32_VbVbI(unpack_iq5_nl_g16_u5(v_ql3, v_qh, 7, mask_0f), v_lut, 0), (int32_t) (a3 >> 32));
    return Q6_W_vcombine_VV(s_hi, s_lo);
}

static void tiled_vec_dot_iq5_nl_g16_32x1(
        const uint32_t n, float * restrict s, const void * restrict vx, const void * restrict vy,
        uint32_t valid_rows, const float * restrict sz) {
    const uint8_t * restrict tile_ptr = (const uint8_t *) vx;
    const struct htp_q8_compact_b128 * restrict y_b = (const struct htp_q8_compact_b128 *) vy;

#if __HVX_ARCH__ >= 79
    HVX_Vector v_sum_qf = Q6_V_vzero();
#else
    HVX_Vector v_sum_float = Q6_V_vzero();
#endif
    const HVX_Vector mask_0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v_lut   = *(const HVX_Vector *) kvalues_iq5nl_u8_lut;

    const uint32_t n_tiles64 = n / 64u;
    if (n_tiles64 > 0u) {
        const HVX_Vector * restrict vptr = (const HVX_Vector *) tile_ptr;
        const HVX_VectorPair sc_hl0 = hvx_ue5m3_unpack_fp16(vptr[10]);
        HVX_VectorPair p_hl = accum_iq5_nl_g16_pair_32x1(vptr[0], vptr[1], vptr[2], vptr[3], vptr[8],
            mask_0f, v_lut, (const int64_t *) y_b->q, y_b->sum_lo16[0], y_b->sum_hi16[0]);
        HVX_Vector p_sw = Q6_Vh_vshuff_Vh(Q6_V_lo_W(sc_hl0));
        uint32_t   p_ds = y_b->ds_f16[0] & 0xFFFFu;

        // Half 1 of tile 0 overlapped with Half 0 FP scaling
        {
            const HVX_VectorPair c_hl = accum_iq5_nl_g16_pair_32x1(vptr[4], vptr[5], vptr[6], vptr[7], vptr[9],
                mask_0f, v_lut, (const int64_t *) (y_b->q + 32u), y_b->sum_lo16[1], y_b->sum_hi16[1]);
            const HVX_Vector h_qf = scale_q6_k_qf32(Q6_V_lo_W(p_hl), Q6_V_hi_W(p_hl), p_sw, Q6_Vh_vsplat_R((int32_t) p_ds));
#if __HVX_ARCH__ >= 79
            v_sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf, h_qf);
#else
            v_sum_float = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(h_qf, v_sum_float));
#endif
            p_hl = c_hl;
            p_sw = Q6_Vh_vshuff_Vh(Q6_V_hi_W(sc_hl0));
            p_ds = y_b->ds_f16[1] & 0xFFFFu;
        }
        vptr += 11;

#if defined(__clang__)
        #pragma clang loop unroll(disable)
#endif
        for (uint32_t kt = 1u; kt < n_tiles64; ++kt) {
            const struct htp_q8_compact_b128 * restrict b = y_b + (kt >> 1);
            const uint32_t sub_base = (kt & 1u) * 2u;
            const HVX_VectorPair sc_hl = hvx_ue5m3_unpack_fp16(vptr[10]);

            // Half 0 overlapped with previous Half 1 FP scaling
            {
                const uint32_t sub = sub_base;
                const HVX_VectorPair c_hl = accum_iq5_nl_g16_pair_32x1(vptr[0], vptr[1], vptr[2], vptr[3], vptr[8],
                    mask_0f, v_lut, (const int64_t *) (b->q + sub * 32u), b->sum_lo16[sub], b->sum_hi16[sub]);
                const HVX_Vector h_qf = scale_q6_k_qf32(Q6_V_lo_W(p_hl), Q6_V_hi_W(p_hl), p_sw, Q6_Vh_vsplat_R((int32_t) p_ds));
#if __HVX_ARCH__ >= 79
                v_sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf, h_qf);
#else
                v_sum_float = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(h_qf, v_sum_float));
#endif
                p_hl = c_hl;
                p_sw = Q6_Vh_vshuff_Vh(Q6_V_lo_W(sc_hl));
                p_ds = b->ds_f16[sub] & 0xFFFFu;
            }

            // Half 1 overlapped with Half 0 FP scaling
            {
                const uint32_t sub = sub_base + 1u;
                const HVX_VectorPair c_hl = accum_iq5_nl_g16_pair_32x1(vptr[4], vptr[5], vptr[6], vptr[7], vptr[9],
                    mask_0f, v_lut, (const int64_t *) (b->q + sub * 32u), b->sum_lo16[sub], b->sum_hi16[sub]);
                const HVX_Vector h_qf = scale_q6_k_qf32(Q6_V_lo_W(p_hl), Q6_V_hi_W(p_hl), p_sw, Q6_Vh_vsplat_R((int32_t) p_ds));
#if __HVX_ARCH__ >= 79
                v_sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf, h_qf);
#else
                v_sum_float = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(h_qf, v_sum_float));
#endif
                p_hl = c_hl;
                p_sw = Q6_Vh_vshuff_Vh(Q6_V_hi_W(sc_hl));
                p_ds = b->ds_f16[sub] & 0xFFFFu;
            }
            vptr += 11;
        }

        // Epilogue
        {
            const HVX_Vector h_qf = scale_q6_k_qf32(Q6_V_lo_W(p_hl), Q6_V_hi_W(p_hl), p_sw, Q6_Vh_vsplat_R((int32_t) p_ds));
#if __HVX_ARCH__ >= 79
            v_sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf, h_qf);
#else
            v_sum_float = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(h_qf, v_sum_float));
#endif
        }
    }

#if __HVX_ARCH__ >= 79
    const HVX_Vector v_sum_float = Q6_Vsf_equals_Vqf32(v_sum_qf);
#endif
    if (sz) {
        hvx_vec_store_u(s, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float, hvx_vmemu(sz)));
    } else {
        hvx_vec_store_u(s, valid_rows * sizeof(float), v_sum_float);
    }
}

static void tiled_vec_dot_iq5_nl_g16_32x2(
        const uint32_t n, float * restrict s0, float * restrict s1,
        const void * restrict vx, const void * restrict vy0, const void * restrict vy1,
        uint32_t valid_rows, const float * restrict sz0, const float * restrict sz1) {
    const uint8_t * restrict tile_ptr = (const uint8_t *) vx;
    const struct htp_q8_compact_b128 * restrict b0 = (const struct htp_q8_compact_b128 *) vy0;
    const struct htp_q8_compact_b128 * restrict b1 = (const struct htp_q8_compact_b128 *) vy1;

#if __HVX_ARCH__ >= 79
    HVX_Vector v_sum_qf_c0 = Q6_V_vzero();
    HVX_Vector v_sum_qf_c1 = Q6_V_vzero();
#else
    HVX_Vector v_sum_float_c0 = Q6_V_vzero();
    HVX_Vector v_sum_float_c1 = Q6_V_vzero();
#endif
    const HVX_Vector mask_0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v_lut   = *(const HVX_Vector *) kvalues_iq5nl_u8_lut;

    const uint32_t n_tiles64 = n / 64u;
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (uint32_t kt = 0; kt < n_tiles64; ++kt) {
        const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + kt * 1408u);
        const uint32_t sub_base = (kt & 1u) * 2u;

        // Unpack all 4 x 32 UE5M3 scales ONCE per 32x64 tile
        const HVX_VectorPair sc_hl = hvx_ue5m3_unpack_fp16(vptr[10]);
        const HVX_Vector sc_h0 = Q6_V_lo_W(sc_hl);
        const HVX_Vector sc_h1 = Q6_V_hi_W(sc_hl);

        // Half 0 (k=0..31)
        {
            const uint32_t sub = sub_base;
            const int64_t * restrict q0 = (const int64_t *) (b0->q + sub * 32u);
            const int64_t * restrict q1 = (const int64_t *) (b1->q + sub * 32u);
            const HVX_Vector v_sw = Q6_Vh_vshuff_Vh(sc_h0);

            const HVX_VectorPair lo = accum_iq5_nl_g16_quarter_32x2(vptr[0], vptr[1], vptr[8], 0, mask_0f, v_lut,
                q0, q1, b0->sum_lo16[sub], b1->sum_lo16[sub]);
            const HVX_VectorPair hi = accum_iq5_nl_g16_quarter_32x2(vptr[2], vptr[3], vptr[8], 4, mask_0f, v_lut,
                q0 + 2, q1 + 2, b0->sum_hi16[sub], b1->sum_hi16[sub]);

            const HVX_Vector h0_qf0 = scale_q6_k_qf32(Q6_V_lo_W(lo), Q6_V_lo_W(hi), v_sw, Q6_Vh_vsplat_R((int32_t) (b0->ds_f16[sub] & 0xFFFFu)));
            const HVX_Vector h0_qf1 = scale_q6_k_qf32(Q6_V_hi_W(lo), Q6_V_hi_W(hi), v_sw, Q6_Vh_vsplat_R((int32_t) (b1->ds_f16[sub] & 0xFFFFu)));
#if __HVX_ARCH__ >= 79
            v_sum_qf_c0 = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf_c0, h0_qf0);
            v_sum_qf_c1 = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf_c1, h0_qf1);
#else
            v_sum_float_c0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(h0_qf0, v_sum_float_c0));
            v_sum_float_c1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(h0_qf1, v_sum_float_c1));
#endif
        }

        // Half 1 (k=32..63)
        {
            const uint32_t sub = sub_base + 1u;
            const int64_t * restrict q0 = (const int64_t *) (b0->q + sub * 32u);
            const int64_t * restrict q1 = (const int64_t *) (b1->q + sub * 32u);
            const HVX_Vector v_sw = Q6_Vh_vshuff_Vh(sc_h1);

            const HVX_VectorPair lo = accum_iq5_nl_g16_quarter_32x2(vptr[4], vptr[5], vptr[9], 0, mask_0f, v_lut,
                q0, q1, b0->sum_lo16[sub], b1->sum_lo16[sub]);
            const HVX_VectorPair hi = accum_iq5_nl_g16_quarter_32x2(vptr[6], vptr[7], vptr[9], 4, mask_0f, v_lut,
                q0 + 2, q1 + 2, b0->sum_hi16[sub], b1->sum_hi16[sub]);

            const HVX_Vector h1_qf0 = scale_q6_k_qf32(Q6_V_lo_W(lo), Q6_V_lo_W(hi), v_sw, Q6_Vh_vsplat_R((int32_t) (b0->ds_f16[sub] & 0xFFFFu)));
            const HVX_Vector h1_qf1 = scale_q6_k_qf32(Q6_V_hi_W(lo), Q6_V_hi_W(hi), v_sw, Q6_Vh_vsplat_R((int32_t) (b1->ds_f16[sub] & 0xFFFFu)));
#if __HVX_ARCH__ >= 79
            v_sum_qf_c0 = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf_c0, h1_qf0);
            v_sum_qf_c1 = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf_c1, h1_qf1);
#else
            v_sum_float_c0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(h1_qf0, v_sum_float_c0));
            v_sum_float_c1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(h1_qf1, v_sum_float_c1));
#endif
        }

        const uint32_t adv = kt & 1u;
        b0 += adv; b1 += adv;
    }

#if __HVX_ARCH__ >= 79
    const HVX_Vector v_sum_float_c0 = Q6_Vsf_equals_Vqf32(v_sum_qf_c0);
    const HVX_Vector v_sum_float_c1 = Q6_Vsf_equals_Vqf32(v_sum_qf_c1);
#endif
    if (sz0) {
        hvx_vec_store_u(s0, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float_c0, hvx_vmemu(sz0)));
        hvx_vec_store_u(s1, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float_c1, hvx_vmemu(sz1)));
    } else {
        hvx_vec_store_u(s0, valid_rows * sizeof(float), v_sum_float_c0);
        hvx_vec_store_u(s1, valid_rows * sizeof(float), v_sum_float_c1);
    }
}

static void tiled_vec_dot_iq5_nl_g16_32x4(
        const uint32_t n,
        float * restrict s0, float * restrict s1, float * restrict s2, float * restrict s3,
        const void * restrict vx,
        const void * restrict vy0, const void * restrict vy1,
        const void * restrict vy2, const void * restrict vy3,
        uint32_t valid_rows,
        const float * restrict sz0, const float * restrict sz1,
        const float * restrict sz2, const float * restrict sz3) {
    const uint8_t * restrict tile_ptr = (const uint8_t *) vx;
    const struct htp_q8_compact_b128 * restrict y0 = (const struct htp_q8_compact_b128 *) vy0;
    const struct htp_q8_compact_b128 * restrict y1 = (const struct htp_q8_compact_b128 *) vy1;
    const struct htp_q8_compact_b128 * restrict y2 = (const struct htp_q8_compact_b128 *) vy2;
    const struct htp_q8_compact_b128 * restrict y3 = (const struct htp_q8_compact_b128 *) vy3;

    // Loop-carried IEEE Vsf accumulators (Rule 6ad: immune to LLVM 21 qf32 tag-loss).
    HVX_Vector v_sum_float_c0 = Q6_V_vzero();
    HVX_Vector v_sum_float_c1 = Q6_V_vzero();
    HVX_Vector v_sum_float_c2 = Q6_V_vzero();
    HVX_Vector v_sum_float_c3 = Q6_V_vzero();
    const HVX_Vector mask_0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v_lut   = *(const HVX_Vector *) kvalues_iq5nl_u8_lut;

    const uint32_t n_halves = n / 32u;
#if __HVX_ARCH__ >= 81
    if (n_halves > 0u) {
        const HVX_Vector * restrict vp0 = (const HVX_Vector *) tile_ptr;
        HVX_Vector p_lo0, p_lo1, p_lo2, p_lo3;
        HVX_Vector p_hi0, p_hi1, p_hi2, p_hi3;
        accum_iq5_nl_g16_quarter_32x4(vp0[0], vp0[1], vp0[8], 0, mask_0f, v_lut,
            (const int64_t *) y0->q, (const int64_t *) y1->q,
            (const int64_t *) y2->q, (const int64_t *) y3->q,
            y0->sum_lo16[0], y1->sum_lo16[0], y2->sum_lo16[0], y3->sum_lo16[0],
            &p_lo0, &p_lo1, &p_lo2, &p_lo3);
        accum_iq5_nl_g16_quarter_32x4(vp0[2], vp0[3], vp0[8], 4, mask_0f, v_lut,
            (const int64_t *) y0->q + 2, (const int64_t *) y1->q + 2,
            (const int64_t *) y2->q + 2, (const int64_t *) y3->q + 2,
            y0->sum_hi16[0], y1->sum_hi16[0], y2->sum_hi16[0], y3->sum_hi16[0],
            &p_hi0, &p_hi1, &p_hi2, &p_hi3);
        HVX_Vector p_sw = hvx_ue5m3_half_shuff_fp16(vp0[10], 0u);
        uint32_t p_ds0 = y0->ds_f16[0] & 0xFFFFu;
        uint32_t p_ds1 = y1->ds_f16[0] & 0xFFFFu;
        uint32_t p_ds2 = y2->ds_f16[0] & 0xFFFFu;
        uint32_t p_ds3 = y3->ds_f16[0] & 0xFFFFu;

#if defined(__clang__)
        #pragma clang loop unroll(disable)
#endif
        for (uint32_t h = 1u; h < n_halves; ++h) {
            const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + (h >> 1) * 1408u);
            const uint32_t half = h & 1u;
            const HVX_Vector * restrict vql = vptr + half * 4u;
            const struct htp_q8_compact_b128 * restrict b0 = y0 + (h >> 2);
            const struct htp_q8_compact_b128 * restrict b1 = y1 + (h >> 2);
            const struct htp_q8_compact_b128 * restrict b2 = y2 + (h >> 2);
            const struct htp_q8_compact_b128 * restrict b3 = y3 + (h >> 2);
            const uint32_t sub = h & 3u;
            const int64_t * restrict q0 = (const int64_t *) (b0->q + sub * 32u);
            const int64_t * restrict q1 = (const int64_t *) (b1->q + sub * 32u);
            const int64_t * restrict q2 = (const int64_t *) (b2->q + sub * 32u);
            const int64_t * restrict q3 = (const int64_t *) (b3->q + sub * 32u);

            // Scale rows 0,1,2 of previous half -> frees 6 HVX regs before accum (0 spills on v81/v85)
            v_sum_float_c0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(scale_q6_k_qf32(p_lo0, p_hi0, p_sw, Q6_Vh_vsplat_R((int32_t) p_ds0)), v_sum_float_c0));
            v_sum_float_c1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(scale_q6_k_qf32(p_lo1, p_hi1, p_sw, Q6_Vh_vsplat_R((int32_t) p_ds1)), v_sum_float_c1));
            v_sum_float_c2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(scale_q6_k_qf32(p_lo2, p_hi2, p_sw, Q6_Vh_vsplat_R((int32_t) p_ds2)), v_sum_float_c2));

            HVX_Vector c_lo0, c_lo1, c_lo2, c_lo3;
            accum_iq5_nl_g16_quarter_32x4(vql[0], vql[1], vptr[8u + half], 0, mask_0f, v_lut,
                q0, q1, q2, q3,
                b0->sum_lo16[sub], b1->sum_lo16[sub], b2->sum_lo16[sub], b3->sum_lo16[sub],
                &c_lo0, &c_lo1, &c_lo2, &c_lo3);

            v_sum_float_c3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(scale_q6_k_qf32(p_lo3, p_hi3, p_sw, Q6_Vh_vsplat_R((int32_t) p_ds3)), v_sum_float_c3));

            HVX_Vector c_hi0, c_hi1, c_hi2, c_hi3;
            accum_iq5_nl_g16_quarter_32x4(vql[2], vql[3], vptr[8u + half], 4, mask_0f, v_lut,
                q0 + 2, q1 + 2, q2 + 2, q3 + 2,
                b0->sum_hi16[sub], b1->sum_hi16[sub], b2->sum_hi16[sub], b3->sum_hi16[sub],
                &c_hi0, &c_hi1, &c_hi2, &c_hi3);

            p_lo0 = c_lo0; p_lo1 = c_lo1; p_lo2 = c_lo2; p_lo3 = c_lo3;
            p_hi0 = c_hi0; p_hi1 = c_hi1; p_hi2 = c_hi2; p_hi3 = c_hi3;
            p_sw  = hvx_ue5m3_half_shuff_fp16(vptr[10], half);
            p_ds0 = b0->ds_f16[sub] & 0xFFFFu;
            p_ds1 = b1->ds_f16[sub] & 0xFFFFu;
            p_ds2 = b2->ds_f16[sub] & 0xFFFFu;
            p_ds3 = b3->ds_f16[sub] & 0xFFFFu;
        }

        v_sum_float_c0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(scale_q6_k_qf32(p_lo0, p_hi0, p_sw, Q6_Vh_vsplat_R((int32_t) p_ds0)), v_sum_float_c0));
        v_sum_float_c1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(scale_q6_k_qf32(p_lo1, p_hi1, p_sw, Q6_Vh_vsplat_R((int32_t) p_ds1)), v_sum_float_c1));
        v_sum_float_c2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(scale_q6_k_qf32(p_lo2, p_hi2, p_sw, Q6_Vh_vsplat_R((int32_t) p_ds2)), v_sum_float_c2));
        v_sum_float_c3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(scale_q6_k_qf32(p_lo3, p_hi3, p_sw, Q6_Vh_vsplat_R((int32_t) p_ds3)), v_sum_float_c3));
    }
#else
    // Non-SWP single-half loop with fused scale_q6_k_qf32 (0 HVX spills on v73/v75/v79).
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (uint32_t h = 0u; h < n_halves; ++h) {
        const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + (h >> 1) * 1408u);
        const uint32_t half = h & 1u;
        const HVX_Vector * restrict vql = vptr + half * 4u;
        const HVX_Vector v_qh = vptr[8u + half];
        const struct htp_q8_compact_b128 * restrict b0 = y0 + (h >> 2);
        const struct htp_q8_compact_b128 * restrict b1 = y1 + (h >> 2);
        const struct htp_q8_compact_b128 * restrict b2 = y2 + (h >> 2);
        const struct htp_q8_compact_b128 * restrict b3 = y3 + (h >> 2);
        const uint32_t sub = h & 3u;
        const int64_t * restrict q0 = (const int64_t *) (b0->q + sub * 32u);
        const int64_t * restrict q1 = (const int64_t *) (b1->q + sub * 32u);
        const int64_t * restrict q2 = (const int64_t *) (b2->q + sub * 32u);
        const int64_t * restrict q3 = (const int64_t *) (b3->q + sub * 32u);

        HVX_Vector v_lo0, v_lo1, v_lo2, v_lo3;
        accum_iq5_nl_g16_quarter_32x4(vql[0], vql[1], v_qh, 0, mask_0f, v_lut,
            q0, q1, q2, q3,
            b0->sum_lo16[sub], b1->sum_lo16[sub], b2->sum_lo16[sub], b3->sum_lo16[sub],
            &v_lo0, &v_lo1, &v_lo2, &v_lo3);

        HVX_Vector v_hi0, v_hi1, v_hi2, v_hi3;
        accum_iq5_nl_g16_quarter_32x4(vql[2], vql[3], v_qh, 4, mask_0f, v_lut,
            q0 + 2, q1 + 2, q2 + 2, q3 + 2,
            b0->sum_hi16[sub], b1->sum_hi16[sub], b2->sum_hi16[sub], b3->sum_hi16[sub],
            &v_hi0, &v_hi1, &v_hi2, &v_hi3);

        const HVX_Vector v_sw = hvx_ue5m3_half_shuff_fp16(vptr[10], half);
#if __HVX_ARCH__ < 79
        __asm__ volatile("" : "+v"(v_sum_float_c0), "+v"(v_sum_float_c1), "+v"(v_sum_float_c2), "+v"(v_sum_float_c3));
#endif
        v_sum_float_c0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(scale_q6_k_qf32(v_lo0, v_hi0, v_sw, Q6_Vh_vsplat_R((int32_t) (b0->ds_f16[sub] & 0xFFFFu))), v_sum_float_c0));
        v_sum_float_c1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(scale_q6_k_qf32(v_lo1, v_hi1, v_sw, Q6_Vh_vsplat_R((int32_t) (b1->ds_f16[sub] & 0xFFFFu))), v_sum_float_c1));
        v_sum_float_c2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(scale_q6_k_qf32(v_lo2, v_hi2, v_sw, Q6_Vh_vsplat_R((int32_t) (b2->ds_f16[sub] & 0xFFFFu))), v_sum_float_c2));
        v_sum_float_c3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(scale_q6_k_qf32(v_lo3, v_hi3, v_sw, Q6_Vh_vsplat_R((int32_t) (b3->ds_f16[sub] & 0xFFFFu))), v_sum_float_c3));
    }
#endif

    hvx_vec_store_4rows_f32(s0, s1, s2, s3, v_sum_float_c0, v_sum_float_c1, v_sum_float_c2, v_sum_float_c3, valid_rows, sz0, sz1, sz2, sz3);
}

static void tiled_vec_dot_mxfp4_32x1(const uint32_t n, float * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const float * restrict sz) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y_q = vy;

    HVX_Vector v_sum_float = Q6_V_vzero();
    HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);
    HVX_Vector lut = *(const HVX_Vector *) kvalues_mxfp4_lut;
    HVX_Vector expand = *(const HVX_Vector *) expand_x32_e8m0;
    HVX_Vector e8m0_mask = Q6_V_vsplat_R(0x000000ff);

    uint32_t n_k_tiles = n / 32;
    for (uint32_t kt = 0; kt < n_k_tiles; kt++) {
        const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + kt * 640);
        const HVX_Vector * restrict v_act = (const HVX_Vector *) (y_q + kt * 1152);

        HVX_Vector v_sum = accum_4bit_32x1_lut(vptr, v_act, mask_h4, lut);
        HVX_Vector v_sum_sf = Q6_Vsf_equals_Vw(v_sum);

        HVX_Vector v_scale_w = hvx_vmem(tile_ptr + kt * 640 + 512);
        HVX_Vector r0_d = Q6_V_vdelta_VV(v_scale_w, expand);
        r0_d = Q6_V_vand_VV(r0_d, e8m0_mask);
        HVX_Vector v_scale_w_f32 = Q6_Vw_vasl_VwR(r0_d, 23);

        HVX_Vector v_scale_a_f16 = v_act[8];
        HVX_VectorPair p_scale_a_f32 = hvx_vec_f16_to_f32_shuff(v_scale_a_f16);
        HVX_Vector v_scale_a = Q6_V_lo_W(p_scale_a_f32);

        HVX_Vector v_scale_comb = hvx_vec_mul_f32_f32(v_scale_w_f32, v_scale_a);
        HVX_Vector v_sum_scaled = hvx_vec_mul_f32_f32(v_sum_sf, v_scale_comb);

        v_sum_float = hvx_vec_add_f32_f32(v_sum_float, v_sum_scaled);
    }

    v_sum_float = hvx_vec_mul_f32_f32(v_sum_float, hvx_vec_splat_f32(0.5f));

    if (sz) {
        hvx_vec_store_u(s, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float, hvx_vmemu(sz)));
    } else {
        hvx_vec_store_u(s, valid_rows * sizeof(float), v_sum_float);
    }
}

static void tiled_vec_dot_mxfp4_32x2(const uint32_t n, float * restrict s0, float * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows, const float * restrict sz0, const float * restrict sz1) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y0_q = vy0;
    const uint8_t * restrict y1_q = vy1;

    HVX_Vector v_sum_float_c0 = Q6_V_vzero();
    HVX_Vector v_sum_float_c1 = Q6_V_vzero();
    HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);
    HVX_Vector lut = *(const HVX_Vector *) kvalues_mxfp4_lut;
    HVX_Vector expand = *(const HVX_Vector *) expand_x32_e8m0;
    HVX_Vector e8m0_mask = Q6_V_vsplat_R(0x000000ff);

    uint32_t n_k_tiles = n / 32;
    for (uint32_t kt = 0; kt < n_k_tiles; kt++) {
        const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + kt * 640);
        const HVX_Vector * restrict v_act0 = (const HVX_Vector *) (y0_q + kt * 1152);
        const HVX_Vector * restrict v_act1 = (const HVX_Vector *) (y1_q + kt * 1152);

        HVX_VectorPair v_sums = accum_4bit_32x2_lut(vptr, v_act0, v_act1, mask_h4, lut);
        HVX_Vector v_sum_c0 = Q6_V_lo_W(v_sums);
        HVX_Vector v_sum_c1 = Q6_V_hi_W(v_sums);

        HVX_Vector v_sum_sf_c0 = Q6_Vsf_equals_Vw(v_sum_c0);
        HVX_Vector v_sum_sf_c1 = Q6_Vsf_equals_Vw(v_sum_c1);

        HVX_Vector v_scale_w = hvx_vmem(tile_ptr + kt * 640 + 512);
        HVX_Vector r0_d = Q6_V_vdelta_VV(v_scale_w, expand);
        r0_d = Q6_V_vand_VV(r0_d, e8m0_mask);
        HVX_Vector v_scale_w_f32 = Q6_Vw_vasl_VwR(r0_d, 23);

        HVX_Vector v_scale_a_c0_f16 = v_act0[8];
        HVX_Vector v_scale_a_c1_f16 = v_act1[8];

        HVX_VectorPair p_scale_a_c0_f32 = hvx_vec_f16_to_f32_shuff(v_scale_a_c0_f16);
        HVX_VectorPair p_scale_a_c1_f32 = hvx_vec_f16_to_f32_shuff(v_scale_a_c1_f16);

        HVX_Vector v_scale_a_c0 = Q6_V_lo_W(p_scale_a_c0_f32);
        HVX_Vector v_scale_a_c1 = Q6_V_lo_W(p_scale_a_c1_f32);

        HVX_Vector v_scale_comb_c0 = hvx_vec_mul_f32_f32(v_scale_w_f32, v_scale_a_c0);
        HVX_Vector v_scale_comb_c1 = hvx_vec_mul_f32_f32(v_scale_w_f32, v_scale_a_c1);

        HVX_Vector v_sum_scaled_c0 = hvx_vec_mul_f32_f32(v_sum_sf_c0, v_scale_comb_c0);
        HVX_Vector v_sum_scaled_c1 = hvx_vec_mul_f32_f32(v_sum_sf_c1, v_scale_comb_c1);

        v_sum_float_c0 = hvx_vec_add_f32_f32(v_sum_float_c0, v_sum_scaled_c0);
        v_sum_float_c1 = hvx_vec_add_f32_f32(v_sum_float_c1, v_sum_scaled_c1);
    }

    v_sum_float_c0 = hvx_vec_mul_f32_f32(v_sum_float_c0, hvx_vec_splat_f32(0.5f));
    v_sum_float_c1 = hvx_vec_mul_f32_f32(v_sum_float_c1, hvx_vec_splat_f32(0.5f));

    if (sz0) {
        hvx_vec_store_u(s0, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float_c0, hvx_vmemu(sz0)));
    } else {
        hvx_vec_store_u(s0, valid_rows * sizeof(float), v_sum_float_c0);
    }
    if (sz1) {
        hvx_vec_store_u(s1, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float_c1, hvx_vmemu(sz1)));
    } else {
        hvx_vec_store_u(s1, valid_rows * sizeof(float), v_sum_float_c1);
    }
}

static void tiled_vec_dot_f16_32x1(const uint32_t n, float * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const float * restrict sz) {
    const HVX_Vector * restrict vptr  = (const HVX_Vector *) vx;
    const HVX_Vector * restrict v_act = (const HVX_Vector *) vy;
    const uint32_t n_vecs = ((n + 31) / 32) * 16;

    HVX_VectorPair acc = Q6_W_vzero();

    #pragma unroll(4)
    for (uint32_t i = 0; i < n_vecs; i++) {
        acc = hvx_vec_mpyacc_f32_f16(acc, vptr[i], v_act[i]);
    }

    HVX_Vector v_sum = hvx_vec_add_f32_f32(Q6_V_lo_W(acc), Q6_V_hi_W(acc));

    if (sz) {
        hvx_vec_store_u(s, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum, hvx_vmemu(sz)));
    } else {
        hvx_vec_store_u(s, valid_rows * sizeof(float), v_sum);
    }
}

static void tiled_vec_dot_f16_32x2(const uint32_t n, float * restrict s0, float * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows, const float * restrict sz0, const float * restrict sz1) {
    const HVX_Vector * restrict vptr   = (const HVX_Vector *) vx;
    const HVX_Vector * restrict v_act0 = (const HVX_Vector *) vy0;
    const HVX_Vector * restrict v_act1 = (const HVX_Vector *) vy1;
    const uint32_t n_vecs = ((n + 31) / 32) * 16;

    HVX_VectorPair acc0 = Q6_W_vzero();
    HVX_VectorPair acc1 = Q6_W_vzero();

    #pragma unroll(4)
    for (uint32_t i = 0; i < n_vecs; i++) {
        HVX_Vector v_w = vptr[i];
        acc0 = hvx_vec_mpyacc_f32_f16(acc0, v_w, v_act0[i]);
        acc1 = hvx_vec_mpyacc_f32_f16(acc1, v_w, v_act1[i]);
    }

    HVX_Vector v_sum0 = hvx_vec_add_f32_f32(Q6_V_lo_W(acc0), Q6_V_hi_W(acc0));
    HVX_Vector v_sum1 = hvx_vec_add_f32_f32(Q6_V_lo_W(acc1), Q6_V_hi_W(acc1));

    if (sz0) {
        hvx_vec_store_u(s0, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum0, hvx_vmemu(sz0)));
    } else {
        hvx_vec_store_u(s0, valid_rows * sizeof(float), v_sum0);
    }
    if (sz1) {
        hvx_vec_store_u(s1, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum1, hvx_vmemu(sz1)));
    } else {
        hvx_vec_store_u(s1, valid_rows * sizeof(float), v_sum1);
    }
}


static inline void quantize_f32_q8_0_tiled_kernel(
    const uint8_t * restrict src_data,
    uint8_t * restrict dst_data,
    uint8_t * restrict tmp_data,
    uint32_t ne0,
    uint32_t nrows,
    size_t src_row_size,
    size_t dst_row_size
) {
    (void) tmp_data;
    for (uint32_t i = 0; i < nrows; ++i) {
        quantize_row_f32_q8_0_tiled((float *) src_data, dst_data, ne0);
        dst_data += dst_row_size;
        src_data += src_row_size;
    }
}

static inline void quantize_f32_q8_1_tiled_kernel(
    const uint8_t * restrict src_data,
    uint8_t * restrict dst_data,
    uint8_t * restrict tmp_data,
    uint32_t ne0,
    uint32_t nrows,
    size_t src_row_size,
    size_t dst_row_size
) {
    (void) tmp_data;
    for (uint32_t i = 0; i < nrows; ++i) {
        quantize_row_f32_q8_1_tiled((float *) src_data, dst_data, ne0);
        dst_data += dst_row_size;
        src_data += src_row_size;
    }
}

static inline void quantize_f32_q8_compact_tiled_kernel(
    const uint8_t * restrict src_data,
    uint8_t * restrict dst_data,
    uint8_t * restrict tmp_data,
    uint32_t ne0,
    uint32_t nrows,
    size_t src_row_size,
    size_t dst_row_size
) {
    (void) tmp_data;
    for (uint32_t i = 0; i < nrows; ++i) {
        quantize_row_f32_q8_compact_tiled((float *) src_data, dst_data, ne0);
        dst_data += dst_row_size;
        src_data += src_row_size;
    }
}

static inline void quantize_f32_q8_1_s16_tiled_kernel(
    const uint8_t * restrict src_data,
    uint8_t * restrict dst_data,
    uint8_t * restrict tmp_data,
    uint32_t ne0,
    uint32_t nrows,
    size_t src_row_size,
    size_t dst_row_size
) {
    (void) tmp_data;
    for (uint32_t i = 0; i < nrows; ++i) {
        quantize_row_f32_q8_1_s16_tiled((float *) src_data, dst_data, ne0);
        dst_data += dst_row_size;
        src_data += src_row_size;
    }
}

static inline void quantize_f32_f16_tiled_kernel(
    const uint8_t * restrict src_data,
    uint8_t * restrict dst_data,
    uint8_t * restrict tmp_data,
    uint32_t ne0,
    uint32_t nrows,
    size_t src_row_size,
    size_t dst_row_size
) {
    (void) tmp_data;
    for (uint32_t i = 0; i < nrows; ++i) {
        quantize_row_f32_f16_tiled((const float *) src_data, dst_data, ne0);
        dst_data += dst_row_size;
        src_data += src_row_size;
    }
}

static inline void quantize_f16_f16_tiled_kernel(
    const uint8_t * restrict src_data,
    uint8_t * restrict dst_data,
    uint8_t * restrict tmp_data,
    uint32_t ne0,
    uint32_t nrows,
    size_t src_row_size,
    size_t dst_row_size
) {
    (void) tmp_data;
    for (uint32_t i = 0; i < nrows; ++i) {
        quantize_row_f16_f16_tiled((const __fp16 *) src_data, dst_data, ne0);
        dst_data += dst_row_size;
        src_data += src_row_size;
    }
}

static inline void quantize_f32_q8_0_tiled_block_kernel(
    const float * restrict src,
    uint8_t * restrict dst,
    uint8_t * restrict tmp_data,
    uint32_t ne0,
    uint32_t ib_first,
    uint32_t ib_last,
    size_t src_row_size,
    size_t dst_row_size,
    uint32_t r,
    uint32_t c
) {
    (void) tmp_data;
    const uint32_t qk = HTP_MM_ACT_BLOCK_K;
    const uint32_t nb = (ne0 + qk - 1) / qk;

    for (uint32_t ib = ib_first; ib < ib_last; ++ib) {
        const float * restrict src_ptr = (const float *) ((const uint8_t *) src + r * src_row_size + c * qk * sizeof(float));
        uint8_t * restrict dst_ptr = dst + r * dst_row_size + c * 4 * 1152;

        quantize_block_f32_q8_0_tiled((float *) src_ptr, dst_ptr);

        c++;
        if (c == nb) {
            c = 0;
            r++;
        }
    }
}

static inline void quantize_f32_q8_1_tiled_block_kernel(
    const float * restrict src,
    uint8_t * restrict dst,
    uint8_t * restrict tmp_data,
    uint32_t ne0,
    uint32_t ib_first,
    uint32_t ib_last,
    size_t src_row_size,
    size_t dst_row_size,
    uint32_t r,
    uint32_t c
) {
    (void) tmp_data;
    const uint32_t qk = HTP_MM_ACT_BLOCK_K;
    const uint32_t nb = (ne0 + qk - 1) / qk;

    for (uint32_t ib = ib_first; ib < ib_last; ++ib) {
        const float * restrict src_ptr = (const float *) ((const uint8_t *) src + r * src_row_size + c * qk * sizeof(float));
        uint8_t * restrict dst_ptr = dst + r * dst_row_size + c * 4 * 1280;

        quantize_block_f32_q8_1_tiled((float *) src_ptr, dst_ptr);

        c++;
        if (c == nb) {
            c = 0;
            r++;
        }
    }
}

static inline void quantize_f32_q8_compact_tiled_block_kernel(
    const float * restrict src,
    uint8_t * restrict dst,
    uint8_t * restrict tmp_data,
    uint32_t ne0,
    uint32_t ib_first,
    uint32_t ib_last,
    size_t src_row_size,
    size_t dst_row_size,
    uint32_t r,
    uint32_t c
) {
    (void) tmp_data;
    const uint32_t qk = HTP_MM_ACT_BLOCK_K;
    const uint32_t nb = (ne0 + qk - 1) / qk;

    for (uint32_t ib = ib_first; ib < ib_last; ++ib) {
        const float * restrict src_ptr = (const float *) ((const uint8_t *) src + r * src_row_size + c * qk * sizeof(float));
        uint8_t * restrict dst_ptr = dst + r * dst_row_size + c * HTP_MM_ACT_B128_SIZE_Q8_COMPACT;

        quantize_block_f32_q8_compact_tiled((float *) src_ptr, dst_ptr);

        c++;
        if (c == nb) {
            c = 0;
            r++;
        }
    }
}

static inline void quantize_f32_q8_1_s16_tiled_block_kernel(
    const float * restrict src,
    uint8_t * restrict dst,
    uint8_t * restrict tmp_data,
    uint32_t ne0,
    uint32_t ib_first,
    uint32_t ib_last,
    size_t src_row_size,
    size_t dst_row_size,
    uint32_t r,
    uint32_t c
) {
    (void) tmp_data;
    const uint32_t qk = HTP_MM_ACT_BLOCK_K;
    const uint32_t nb = (ne0 + qk - 1) / qk;

    for (uint32_t ib = ib_first; ib < ib_last; ++ib) {
        const float * restrict src_ptr = (const float *) ((const uint8_t *) src + r * src_row_size + c * qk * sizeof(float));
        uint8_t * restrict dst_sb = dst + r * dst_row_size + (c >> 1) * HTP_MM_ACT_SB256_SIZE_Q8_1_S16;

        quantize_block_f32_q8_1_s16_tiled((float *) src_ptr, dst_sb, src_ptr - (c & 1) * qk, c & 1u);  // super-block of 256 k

        c++;
        if (c == nb) {
            c = 0;
            r++;
        }
    }
}

static inline void quantize_f32_f16_tiled_block_kernel(
    const float * restrict src,
    uint8_t * restrict dst,
    uint8_t * restrict tmp_data,
    uint32_t ne0,
    uint32_t ib_first,
    uint32_t ib_last,
    size_t src_row_size,
    size_t dst_row_size,
    uint32_t r,
    uint32_t c
) {
    (void) tmp_data;
    const uint32_t qk = HTP_MM_ACT_BLOCK_K;
    const uint32_t nb = (ne0 + qk - 1) / qk;

    for (uint32_t ib = ib_first; ib < ib_last; ++ib) {
        const float * restrict src_ptr = (const float *) ((const uint8_t *) src + r * src_row_size + c * qk * sizeof(float));
        uint8_t * restrict dst_ptr = dst + r * dst_row_size + c * 4 * 2048;

        quantize_block_f32_f16_tiled(src_ptr, dst_ptr);

        c++;
        if (c == nb) {
            c = 0;
            r++;
        }
    }
}

static inline void quantize_f16_f16_tiled_block_kernel(
    const __fp16 * restrict src,
    uint8_t * restrict dst,
    uint8_t * restrict tmp_data,
    uint32_t ne0,
    uint32_t ib_first,
    uint32_t ib_last,
    size_t src_row_size,
    size_t dst_row_size,
    uint32_t r,
    uint32_t c
) {
    (void) tmp_data;
    const uint32_t qk = HTP_MM_ACT_BLOCK_K;
    const uint32_t nb = (ne0 + qk - 1) / qk;

    for (uint32_t ib = ib_first; ib < ib_last; ++ib) {
        const __fp16 * restrict src_ptr = (const __fp16 *) ((const uint8_t *) src + r * src_row_size + c * qk * sizeof(__fp16));
        uint8_t * restrict dst_ptr = dst + r * dst_row_size + c * 4 * 2048;

        quantize_block_f16_f16_tiled(src_ptr, dst_ptr);

        c++;
        if (c == nb) {
            c = 0;
            r++;
        }
    }
}
