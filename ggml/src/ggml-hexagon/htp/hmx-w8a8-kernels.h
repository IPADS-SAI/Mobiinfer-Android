// Adapted from ggml-org/llama.cpp 3c13a6e30, ggml-hexagon/htp (MIT).
// Integer HMX instructions, scale/bias packing, FWHT and activation conversion.
#pragma once
#define HTP_MM_HMX_WEIGHT_B_TILE_SIZE 1024
#define HTP_MM_HMX_BIAS_BANK_SIZE 256
#define HMX_CLRACC_INT() \
    "mxclracc\n"
#define HMX_LOAD_MPY_DEEP_U8_S8_CM_64C(act, act_rt, wt, wt_rt) \
    "{\n"                                                      \
    "    activation.ub = mxmem(" act ", " act_rt "):deep:cm\n" \
    "    weight.b = mxmem(" wt ", " wt_rt "):deep\n"           \
    "}\n"

#define HMX_CVT_UB_ACC(ctrl) \
    "cvt.ub = acc(" ctrl ")\n"

#define HMX_STORE_CVT_CM(out, range) \
    "mxmem(" out ", " range "):cm = cvt\n"

static inline uint32_t hmx_act_sm_range(uint32_t n_tiles) {
    return 2048u * n_tiles - 1u;
}

static inline uint32_t hmx_out_cm_range(void) {
    return 0x3Fu << 5;
}

static inline uint32_t hmx_wt_b_range(uint32_t n_bytes) {
    return ((n_bytes - 128u) & ~127u) | 0x7Fu;
}

static inline uint32_t hmx_cvt_ctrl(uint32_t bank, uint32_t frac_only, uint32_t sat_mode, uint32_t retain_acc) {
    return (1u << 15) | ((frac_only & 1u) << 14) | ((bank & 3u) << 12) | ((sat_mode & 1u) << 1) | (retain_acc & 1u);
}

static inline void hmx_load_bias_bank(const void * addr, uint32_t bank) {
    uint32_t rs = ((uint32_t) (uintptr_t) addr & ~255u) | (bank & 3u);
    asm volatile("bias = mxmem2(%0)\n" :: "r"(rs) : "memory");
}
static inline HVX_Vector hvx_vec_f32_to_qf32(HVX_Vector v) {
#if __HVX_ARCH__ >= 81
    return Q6_Vqf32_equals_Vsf(v);
#else
    return Q6_Vqf32_vadd_VsfVsf(v, Q6_V_vzero());
#endif
}
static inline HVX_Vector hmx_qf32_to_i32_zp128(HVX_Vector v_qf) {
    const HVX_Vector v_128p5 = Q6_V_vsplat_R(0x43008000);
    return Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(v_qf, v_128p5)));
}

static inline void hmx_w8a8_emit_scales_and_bias(
        HVX_Vector v_max_sf,
        float scale_const,
        HVX_Vector v_sum_w,
        HVX_Vector v_l1_w,
        float * restrict dst_scales,
        HVX_Vector * restrict bias_out) {

    // |sum_k (a - 128) * w_hat| <= 127 * l1_w = (l1_w << 7) - l1_w, with (l1_w << 7) <= 32768 * 2^p
    // Slack is >= l1_w >= 2^(p+7) for p > 0, so adding half-ULP (2^(p-1)) cannot overflow.
    HVX_Vector v_max_mag = Q6_Vw_vasl_VwR(v_l1_w, 7);
    HVX_Vector v_p       = Q6_Vw_vmax_VwVw(Q6_V_vzero(), Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(17), Q6_Vuw_vcl0_Vuw(v_max_mag)));
    HVX_Vector v_rnd     = Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwVw(Q6_V_vsplat_R(1), v_p), 1);
    HVX_Vector v_ib      = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwVw(Q6_V_vsplat_R(32768), v_p), v_rnd), Q6_Vw_vasl_VwR(v_sum_w, 7));

    HVX_Vector v_dw_base       = hvx_vec_mul_f32_f32(v_max_sf, hvx_vec_splat_f32(scale_const));
    HVX_Vector v_pow2_sf       = Q6_Vsf_equals_Vw(Q6_Vw_vasl_VwVw(Q6_V_vsplat_R(1), v_p));
    *(HVX_Vector *) dst_scales = hvx_vec_mul_f32_f32(v_dw_base, v_pow2_sf);

    HVX_Vector v_exp_hi = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(16), v_p);
    HVX_Vector v_exp_lo = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(24), v_p);
    bias_out[0] = Q6_Vw_vasl_VwR(v_exp_hi, 10);
    bias_out[1] = v_ib;
    bias_out[2] = Q6_Vw_vasl_VwR(v_exp_lo, 10);
    bias_out[3] = v_ib;
}

static inline HVX_Vector hmx_w8a8_scale_qf_from_max_f32(HVX_Vector v_max_sf, float num) {
    HVX_VectorPred q_pos  = Q6_Q_vcmp_gt_VsfVsf(v_max_sf, hvx_vec_splat_f32(1e-30f));
    HVX_Vector v_inv_raw  = hvx_vec_inverse_f32(v_max_sf);
    HVX_Vector v_scale_sf = Q6_V_vmux_QVV(q_pos, hvx_vec_mul_f32_f32(v_inv_raw, hvx_vec_splat_f32(num)), Q6_V_vzero());
    return hvx_vec_f32_to_qf32(v_scale_sf);
}

static inline HVX_Vector hmx_w8a8_inv127_from_max_f32(HVX_Vector v_max_sf) {
    return hmx_w8a8_scale_qf_from_max_f32(v_max_sf, 127.0f);
}

static inline void hmx_w8a8_inv127_from_max_f16(
        HVX_Vector v_max_sc,
        HVX_Vector * restrict v_max_sf_out,
        HVX_Vector * restrict v_inv127_qf_out) {
    const HVX_Vector v_one_f16 = hvx_vec_splat_f16(1.0f);
    HVX_Vector v_max_sf        = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(v_max_sc), v_one_f16)));
    *v_max_sf_out              = v_max_sf;
    *v_inv127_qf_out           = hmx_w8a8_inv127_from_max_f32(v_max_sf);
}

static inline HVX_Vector hmx_w8a8_m_b4_from_sc_qf(HVX_Vector v_sc_qf, HVX_Vector v_inv127_qf) {
    HVX_Vector v_m_u8 = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_Vqf32Vqf32(v_sc_qf, v_inv127_qf));
    HVX_Vector v_m_h  = Q6_Vh_vpacke_VwVw(v_m_u8, v_m_u8);
    return Q6_V_vxor_VV(Q6_Vh_vshuff_Vh(Q6_Vb_vshuff_Vb(Q6_Vb_vpacke_VhVh(v_m_h, v_m_h))), Q6_Vb_vsplat_R(0x80));
}

static inline HVX_Vector hmx_w8a8_m_b4_from_f16(HVX_Vector v_sc, HVX_Vector v_inv127_qf) {
    const HVX_Vector v_one_f16 = hvx_vec_splat_f16(1.0f);
    HVX_Vector v_sc_qf         = Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(v_sc), v_one_f16));
    return hmx_w8a8_m_b4_from_sc_qf(v_sc_qf, v_inv127_qf);
}

static inline void hmx_w8a8_store_and_accum_pair(
        HVX_Vector * restrict tile_dst,
        int pair_idx,
        HVX_Vector v_W0,
        HVX_Vector v_W1,
        HVX_Vector * restrict v_sum_w,
        HVX_Vector * restrict v_l1_w) {

    const HVX_Vector v_ones_s8 = Q6_Vb_vsplat_R(1);
    tile_dst[2 * pair_idx + 0] = v_W0;
    tile_dst[2 * pair_idx + 1] = v_W1;

    *v_sum_w = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpyacc_VwVbVb(*v_sum_w, v_W0, v_ones_s8), v_W1, v_ones_s8);
    *v_l1_w  = Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpyacc_VwVubVb(*v_l1_w, Q6_Vb_vabs_Vb(v_W0), v_ones_s8), Q6_Vb_vabs_Vb(v_W1), v_ones_s8);
}

static inline void hmx_w8a8_rescale_pair_wb(
        HVX_Vector v_q0,
        HVX_Vector v_q1,
        HVX_Vector v_m_b4,
        HVX_Vector * restrict tile_dst,
        int pair_idx,
        HVX_Vector * restrict v_sum_w,
        HVX_Vector * restrict v_l1_w) {

    HVX_Vector     v_neg1_h   = Q6_Vh_vsplat_R(-1);
    HVX_VectorPair vp_tie_adj = Q6_W_vcombine_VV(v_neg1_h, v_neg1_h);
    HVX_VectorPair vp_p01     = Q6_Wh_vmpy_VbVb(v_q0, v_m_b4);
    HVX_VectorPair vp_p23     = Q6_Wh_vmpyacc_WhVbVb(vp_tie_adj, v_q1, v_m_b4);

#if __HVX_ARCH__ >= 79
    HVX_Vector v_W0 = Q6_Vb_vasr_VhVhR_rnd_sat(Q6_V_hi_W(vp_p01), Q6_V_lo_W(vp_p01), 7);
    HVX_Vector v_W1 = Q6_Vb_vasr_VhVhR_rnd_sat(Q6_V_hi_W(vp_p23), Q6_V_lo_W(vp_p23), 7);
#else
    HVX_Vector v_W0 = Q6_Vb_vround_VhVh_sat(Q6_Vh_vasl_VhR(Q6_V_hi_W(vp_p01), 1),
                                            Q6_Vh_vasl_VhR(Q6_V_lo_W(vp_p01), 1));
    HVX_Vector v_W1 = Q6_Vb_vround_VhVh_sat(Q6_Vh_vasl_VhR(Q6_V_hi_W(vp_p23), 1),
                                            Q6_Vh_vasl_VhR(Q6_V_lo_W(vp_p23), 1));
#endif
    hmx_w8a8_store_and_accum_pair(tile_dst, pair_idx, v_W0, v_W1, v_sum_w, v_l1_w);
}

// Rudin-Shapiro-32 sign sequence (max |H_32(D)| = 8 vs 32) to prevent DC spikes on one-sided activations.
static const uint32_t hmx_w8a8_fwht32_rs_xor[8] = {
    0xff000000u, 0x00ff0000u, 0xff000000u, 0xff00ffffu,
    0xff000000u, 0x00ff0000u, 0x00ffffffu, 0x00ff0000u,
};
static const float __attribute__((aligned(VLEN))) hmx_w8a8_fwht32_rs_f32[32] = {
     1.0f,  1.0f,  1.0f, -1.0f,  1.0f,  1.0f, -1.0f,  1.0f,
     1.0f,  1.0f,  1.0f, -1.0f, -1.0f, -1.0f,  1.0f, -1.0f,
     1.0f,  1.0f,  1.0f, -1.0f,  1.0f,  1.0f, -1.0f,  1.0f,
    -1.0f, -1.0f, -1.0f,  1.0f,  1.0f,  1.0f, -1.0f,  1.0f,
};

static __attribute__((always_inline)) inline void hmx_w8a8_fwht32_i16_butterfly_pair(HVX_Vector * a, HVX_Vector * b) {
    HVX_Vector x = *a;
    HVX_Vector y = *b;
    *a = Q6_Vh_vadd_VhVh(x, y);
    *b = Q6_Vh_vsub_VhVh(x, y);
}

static __attribute__((always_inline)) inline void hmx_w8a8_fwht32_s12_from_i16(
        HVX_Vector lo,
        HVX_Vector hi,
        HVX_Vector * restrict lo_out,
        HVX_Vector * restrict hi_out) {
    HVX_Vector s1    = Q6_Vh_vadd_VhVh(lo, hi);
    HVX_Vector d1    = Q6_Vh_vsub_VhVh(lo, hi);
    HVX_VectorPair p = Q6_W_vshuff_VVR(d1, s1, 2);
    HVX_Vector s2    = Q6_Vh_vadd_VhVh(Q6_V_lo_W(p), Q6_V_hi_W(p));
    HVX_Vector d2    = Q6_Vh_vsub_VhVh(Q6_V_lo_W(p), Q6_V_hi_W(p));
    HVX_VectorPair q = Q6_W_vshuff_VVR(d2, s2, 2);
    *lo_out          = Q6_V_lo_W(q);
    *hi_out          = Q6_V_hi_W(q);
}

static __attribute__((always_inline)) inline void hmx_w8a8_fwht8_i16_inplace(HVX_Vector v[8]) {
    #pragma unroll
    for (int p = 0; p < 8; p += 2) {
        hmx_w8a8_fwht32_i16_butterfly_pair(&v[p], &v[p + 1]);
    }
    #pragma unroll
    for (int p = 0; p < 8; p += 4) {
        hmx_w8a8_fwht32_i16_butterfly_pair(&v[p + 0], &v[p + 2]);
        hmx_w8a8_fwht32_i16_butterfly_pair(&v[p + 1], &v[p + 3]);
    }
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        hmx_w8a8_fwht32_i16_butterfly_pair(&v[p], &v[p + 4]);
    }
}

static __attribute__((always_inline)) inline void hmx_w8a8_fwht32_s345_store(
        HVX_Vector lo[8],
        HVX_Vector hi[8],
        HVX_Vector * restrict tile_dst,
        HVX_Vector * restrict v_sum_w,
        HVX_Vector * restrict v_l1_w,
        int shift) {
    const HVX_Vector v_one_s8 = Q6_Vb_vsplat_R(1);
#if __HVX_ARCH__ >= 79
    const HVX_Vector v_one_h  = Q6_Vh_vsplat_R(1);
#endif
    hmx_w8a8_fwht8_i16_inplace(lo);
    hmx_w8a8_fwht8_i16_inplace(hi);
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
#if __HVX_ARCH__ >= 79
        // Alternate half-up (even t) and half-down (odd t) ties to avoid systematic rounding bias.
        HVX_Vector v_hi = (t & 1) ? Q6_Vh_vsub_VhVh(hi[t], v_one_h) : hi[t];
        HVX_Vector v_lo = (t & 1) ? Q6_Vh_vsub_VhVh(lo[t], v_one_h) : lo[t];
        HVX_Vector v_W  = Q6_Vb_vasr_VhVhR_rnd_sat(v_hi, v_lo, shift);
#else
        HVX_Vector v_hi = hi[t];
        HVX_Vector v_lo = lo[t];
        #pragma unroll
        for (int s = 0; s < 8 - shift; ++s) {
            v_hi = Q6_Vh_vadd_VhVh_sat(v_hi, v_hi);
            v_lo = Q6_Vh_vadd_VhVh_sat(v_lo, v_lo);
        }
        HVX_Vector v_W = Q6_Vb_vround_VhVh_sat(v_hi, v_lo);
#endif
        tile_dst[t] = v_W;
        *v_sum_w    = Q6_Vw_vrmpyacc_VwVbVb(*v_sum_w, v_W, v_one_s8);
        *v_l1_w     = Q6_Vw_vrmpyacc_VwVubVb(*v_l1_w, Q6_Vb_vabs_Vb(v_W), v_one_s8);
    }
}

static __attribute__((always_inline)) inline void hmx_w8a8_rescale_pair_wb_ex(
        HVX_Vector v_q0,
        HVX_Vector v_q1,
        HVX_Vector v_m_b4,
        HVX_Vector * restrict tile_dst,
        int pair_idx,
        HVX_Vector * restrict v_sum_w,
        HVX_Vector * restrict v_l1_w,
        HVX_Vector fwht_lo[8],
        HVX_Vector fwht_hi[8],
        bool use_fwht) {
    if (!use_fwht) {
        hmx_w8a8_rescale_pair_wb(v_q0, v_q1, v_m_b4, tile_dst, pair_idx, v_sum_w, v_l1_w);
        return;
    }
    // Keep 3 fractional bits (Q3 in [-1016, +1016]) through FWHT-32 to avoid double rounding.
    HVX_Vector v_xor0 = Q6_V_vsplat_R(hmx_w8a8_fwht32_rs_xor[2 * pair_idx + 0]);
    HVX_Vector v_xor1 = Q6_V_vsplat_R(hmx_w8a8_fwht32_rs_xor[2 * pair_idx + 1]);
    HVX_Vector v_m0   = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(v_m_b4, v_xor0), v_xor0);
    HVX_Vector v_m1   = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(v_m_b4, v_xor1), v_xor1);
    HVX_Vector v_r8   = Q6_Vh_vsplat_R(8);
    HVX_Vector v_r7   = Q6_Vh_vsplat_R(7);
    HVX_VectorPair vp0 = Q6_Wh_vmpyacc_WhVbVb(Q6_W_vcombine_VV(v_r8, v_r8), v_q0, v_m0);
    HVX_VectorPair vp1 = Q6_Wh_vmpyacc_WhVbVb(Q6_W_vcombine_VV(v_r7, v_r7), v_q1, v_m1);
    hmx_w8a8_fwht32_s12_from_i16(
        Q6_Vh_vasr_VhR(Q6_V_lo_W(vp0), 4), Q6_Vh_vasr_VhR(Q6_V_hi_W(vp0), 4),
        &fwht_lo[2 * pair_idx + 0], &fwht_hi[2 * pair_idx + 0]);
    hmx_w8a8_fwht32_s12_from_i16(
        Q6_Vh_vasr_VhR(Q6_V_lo_W(vp1), 4), Q6_Vh_vasr_VhR(Q6_V_hi_W(vp1), 4),
        &fwht_lo[2 * pair_idx + 1], &fwht_hi[2 * pair_idx + 1]);
}

#if __HVX_ARCH__ >= 81
static inline void hmx_pack_hf_quad_to_u8_cm_pair(
        uint8_t * restrict tile_base,
        uint32_t kt,
        uint32_t rg,
        HVX_Vector hf0,
        HVX_Vector hf1,
        HVX_Vector hf2,
        HVX_Vector hf3) {
    const HVX_Vector v_zp_u8   = Q6_Vb_vsplat_R(0x80);
    const HVX_Vector v_min_u8b = Q6_Vb_vsplat_R(1);

    HVX_Vector     vb01 = Q6_Vb_vpack_VhVh_sat(Q6_Vh_equals_Vhf_rnd(hf1), Q6_Vh_equals_Vhf_rnd(hf0));
    HVX_Vector     vb23 = Q6_Vb_vpack_VhVh_sat(Q6_Vh_equals_Vhf_rnd(hf3), Q6_Vh_equals_Vhf_rnd(hf2));
    HVX_VectorPair w_u8 = Q6_W_vdeal_VVR(vb23, vb01, -32);

    ((HVX_Vector *) (tile_base + (size_t) (kt + 0) * HTP_MM_HMX_TILE_SIZE))[rg] =
        Q6_Vub_vmax_VubVub(Q6_V_vxor_VV(Q6_V_lo_W(w_u8), v_zp_u8), v_min_u8b);
    ((HVX_Vector *) (tile_base + (size_t) (kt + 1) * HTP_MM_HMX_TILE_SIZE))[rg] =
        Q6_Vub_vmax_VubVub(Q6_V_vxor_VV(Q6_V_hi_W(w_u8), v_zp_u8), v_min_u8b);
}
#endif

// Quantize four aligned rows of an even number of 32-K tiles.
static __attribute__((noinline)) void w8_quantize_quad(
        uint8_t * restrict tile_row_base,
        float * restrict d_a_out,
        const float * restrict p0,
        const float * restrict p1,
        const float * restrict p2,
        const float * restrict p3,
        uint32_t rg,
        uint32_t k_start,
        uint32_t tiles,
        uint32_t valid_rows) {

    const float * p0_base       = p0 + k_start;
    const float * p1_base       = p1 + k_start;
    const float * p2_base       = p2 + k_start;
    const float * p3_base       = p3 + k_start;
    uint8_t     * tile_dst_base = tile_row_base + (size_t) (k_start >> 5) * HTP_MM_HMX_TILE_SIZE;

    assert(hex_is_aligned(p0_base, 128));
    assert(hex_is_aligned(p1_base, 128));
    assert(hex_is_aligned(p2_base, 128));
    assert(hex_is_aligned(p3_base, 128));

    HVX_Vector vmax0 = Q6_V_vzero();
    HVX_Vector vmax1 = Q6_V_vzero();
    HVX_Vector vmax2 = Q6_V_vzero();
    HVX_Vector vmax3 = Q6_V_vzero();

    for (uint32_t kt = 0; kt < tiles; ++kt) {
        const uint32_t off = kt * 32;
        HVX_Vector vx0 = hvx_vmem(p0_base + off);
        HVX_Vector vx1 = hvx_vmem(p1_base + off);
        HVX_Vector vx2 = hvx_vmem(p2_base + off);
        HVX_Vector vx3 = hvx_vmem(p3_base + off);
        vmax0 = Q6_Vsf_vmax_VsfVsf(vmax0, hvx_vec_abs_f32(vx0));
        vmax1 = Q6_Vsf_vmax_VsfVsf(vmax1, hvx_vec_abs_f32(vx1));
        vmax2 = Q6_Vsf_vmax_VsfVsf(vmax2, hvx_vec_abs_f32(vx2));
        vmax3 = Q6_Vsf_vmax_VsfVsf(vmax3, hvx_vec_abs_f32(vx3));
    }

    vmax0 = (valid_rows > 0) ? hvx_vec_reduce_max_f32(vmax0) : Q6_V_vzero();
    vmax1 = (valid_rows > 1) ? hvx_vec_reduce_max_f32(vmax1) : Q6_V_vzero();
    vmax2 = (valid_rows > 2) ? hvx_vec_reduce_max_f32(vmax2) : Q6_V_vzero();
    vmax3 = (valid_rows > 3) ? hvx_vec_reduce_max_f32(vmax3) : Q6_V_vzero();

    const HVX_Vector v_inv_127 = hvx_vec_splat_f32(1.0f / 127.0f);
    const HVX_Vector v_127     = hvx_vec_splat_f32(127.0f);
    const HVX_Vector v_eps     = hvx_vec_splat_f32(1e-30f);

    HVX_Vector vd0 = hvx_vec_mul_f32_f32(vmax0, v_inv_127);
    HVX_Vector vd1 = hvx_vec_mul_f32_f32(vmax1, v_inv_127);
    HVX_Vector vd2 = hvx_vec_mul_f32_f32(vmax2, v_inv_127);
    HVX_Vector vd3 = hvx_vec_mul_f32_f32(vmax3, v_inv_127);
    HVX_Vector v_d02   = Q6_V_lo_W(Q6_W_vshuff_VVR(vd2, vd0, -4));
    HVX_Vector v_d13   = Q6_V_lo_W(Q6_W_vshuff_VVR(vd3, vd1, -4));
    HVX_Vector v_d0123 = Q6_V_lo_W(Q6_W_vshuff_VVR(v_d13, v_d02, -4));
    hvx_vec_store_u(d_a_out, 4 * sizeof(float), v_d0123);

    HVX_Vector v_inv0 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(vmax0, v_eps), hvx_vec_mul_f32_f32(hvx_vec_inverse_f32(vmax0), v_127), Q6_V_vzero());
    HVX_Vector v_inv1 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(vmax1, v_eps), hvx_vec_mul_f32_f32(hvx_vec_inverse_f32(vmax1), v_127), Q6_V_vzero());
    HVX_Vector v_inv2 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(vmax2, v_eps), hvx_vec_mul_f32_f32(hvx_vec_inverse_f32(vmax2), v_127), Q6_V_vzero());
    HVX_Vector v_inv3 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(vmax3, v_eps), hvx_vec_mul_f32_f32(hvx_vec_inverse_f32(vmax3), v_127), Q6_V_vzero());

#if __HVX_ARCH__ >= 81
    for (uint32_t step = 0; step < tiles / 2; ++step) {
        const uint32_t off = step * 64;
        HVX_Vector hf0 = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
            Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p0_base + off + 32), v_inv0),
            Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p0_base + off + 0),  v_inv0))));
        HVX_Vector hf1 = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
            Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p1_base + off + 32), v_inv1),
            Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p1_base + off + 0),  v_inv1))));
        HVX_Vector hf2 = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
            Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p2_base + off + 32), v_inv2),
            Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p2_base + off + 0),  v_inv2))));
        HVX_Vector hf3 = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
            Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p3_base + off + 32), v_inv3),
            Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p3_base + off + 0),  v_inv3))));

        hmx_pack_hf_quad_to_u8_cm_pair(tile_dst_base, step * 2, rg, hf0, hf1, hf2, hf3);
    }
#else
    const HVX_Vector v_min_u8  = Q6_Vh_vsplat_R(1);
    const HVX_Vector v_max_u8  = Q6_Vh_vsplat_R(255);

    for (uint32_t kt = 0; kt < tiles; ++kt) {
        const uint32_t off = kt * 32;
        HVX_Vector vx0 = hvx_vmem(p0_base + off);
        HVX_Vector vx1 = hvx_vmem(p1_base + off);
        HVX_Vector vx2 = hvx_vmem(p2_base + off);
        HVX_Vector vx3 = hvx_vmem(p3_base + off);

        HVX_Vector y0 = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_VsfVsf(vx0, v_inv0));
        HVX_Vector y1 = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_VsfVsf(vx1, v_inv1));
        HVX_Vector y2 = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_VsfVsf(vx2, v_inv2));
        HVX_Vector y3 = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_VsfVsf(vx3, v_inv3));

        HVX_Vector vh01 = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(Q6_Vh_vpacke_VwVw(y1, y0), v_min_u8), v_max_u8);
        HVX_Vector vh23 = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(Q6_Vh_vpacke_VwVw(y3, y2), v_min_u8), v_max_u8);
        HVX_Vector v_u8 = Q6_Vb_vpacke_VhVh(vh23, vh01);

        ((HVX_Vector *) (tile_dst_base + (size_t) kt * HTP_MM_HMX_TILE_SIZE))[rg] = v_u8;
    }
#endif
}

static inline HVX_VectorPair hvx_w8a8_fwht_stage_pair(HVX_Vector v0, HVX_Vector v1, int32_t b) {
    HVX_VectorPair p = Q6_W_vshuff_VVR(v1, v0, b);
    HVX_Vector s = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p));
    HVX_Vector d = Q6_Vqf32_vsub_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p));
    return Q6_W_vshuff_VVR(d, s, b);
}

static inline HVX_VectorPair hvx_w8a8_fwht32_pair_qf(HVX_Vector v0, HVX_Vector v1) {
    HVX_VectorPair p;
    p = hvx_w8a8_fwht_stage_pair(v0, v1, 4);
    p = hvx_w8a8_fwht_stage_pair(Q6_V_lo_W(p), Q6_V_hi_W(p), 8);
    p = hvx_w8a8_fwht_stage_pair(Q6_V_lo_W(p), Q6_V_hi_W(p), 16);
    p = hvx_w8a8_fwht_stage_pair(Q6_V_lo_W(p), Q6_V_hi_W(p), 32);
    p = hvx_w8a8_fwht_stage_pair(Q6_V_lo_W(p), Q6_V_hi_W(p), 64);
    return p;
}

static void core_dot_chunk_w8a8_sm(
        uint32_t group_tiles,
        uint8_t * restrict vtcm_out,
        const uint8_t * restrict vtcm_act,
        const uint8_t * restrict vtcm_weight_tiles,
        const uint8_t * restrict vtcm_weight_bias,
        uint32_t n_row_tiles_64,
        uint32_t n_col_tiles,
        uint32_t n_k_tiles,
        uint32_t n_groups) {

    assert(hex_is_aligned(vtcm_out, HTP_MM_HMX_TILE_SIZE));
    assert(hex_is_aligned(vtcm_act, HTP_MM_HMX_TILE_SIZE));
    assert(hex_is_aligned(vtcm_weight_tiles, HTP_MM_HMX_TILE_SIZE));

    const uint32_t out_cm_rng = hmx_out_cm_range();
    const uint32_t tail_tiles = n_k_tiles - (n_groups - 1u) * group_tiles;

    // Clearing convert (retain_acc = 0) clears the active accumulator and implicitly swaps primary/secondary.
#if __HVX_ARCH__ >= 79
    const uint32_t cvt_p_hi = hmx_cvt_ctrl(0, 0, 0, 1);
    const uint32_t cvt_p_lo = hmx_cvt_ctrl(1, 0, 1, 0);
    const uint32_t cvt_s_hi = hmx_cvt_ctrl(2, 0, 0, 1);
    const uint32_t cvt_s_lo = hmx_cvt_ctrl(3, 0, 1, 0);
#else
    const uint32_t cvt_p_hi = hmx_cvt_ctrl(0, 0, 0, 1);
    const uint32_t cvt_p_lo = hmx_cvt_ctrl(0, 0, 1, 0);
    const uint32_t cvt_s_hi = cvt_p_hi;
    const uint32_t cvt_s_lo = cvt_p_lo;
#endif

    for (uint32_t g = 0; g < n_groups; ++g) {
        const uint32_t kt_base        = g * group_tiles;
        const bool     is_tail        = (g + 1u == n_groups && tail_tiles < group_tiles);
        const uint32_t tiles_in_group = is_tail ? tail_tiles : group_tiles;
        assert((n_col_tiles & 1u) == 0);

        for (uint32_t j = 0; j + 1u < n_col_tiles; j += 2) {
            const uint8_t * wt_pair_base = vtcm_weight_tiles
                                         + ((size_t) (j >> 1) * n_k_tiles + kt_base) * (2 * HTP_MM_HMX_WEIGHT_B_TILE_SIZE);
            const uint8_t * bias_p_hi = vtcm_weight_bias + (((size_t) (j + 0) * n_groups + g) * 2 + 0) * HTP_MM_HMX_BIAS_BANK_SIZE;
            const uint8_t * bias_p_lo = vtcm_weight_bias + (((size_t) (j + 0) * n_groups + g) * 2 + 1) * HTP_MM_HMX_BIAS_BANK_SIZE;
            const uint8_t * bias_s_hi = vtcm_weight_bias + (((size_t) (j + 1) * n_groups + g) * 2 + 0) * HTP_MM_HMX_BIAS_BANK_SIZE;
            const uint8_t * bias_s_lo = vtcm_weight_bias + (((size_t) (j + 1) * n_groups + g) * 2 + 1) * HTP_MM_HMX_BIAS_BANK_SIZE;

#if __HVX_ARCH__ >= 79
            hmx_load_bias_bank(bias_p_hi, 0);
            hmx_load_bias_bank(bias_p_lo, 1);
            hmx_load_bias_bank(bias_s_hi, 2);
            hmx_load_bias_bank(bias_s_lo, 3);
#endif

            for (uint32_t i = 0; i < n_row_tiles_64; ++i) {
                const uint8_t * act_base = vtcm_act + ((size_t) i * n_k_tiles + kt_base) * HTP_MM_HMX_TILE_SIZE;

                const size_t out_idx  = (((size_t) g * n_row_tiles_64 + i) * n_col_tiles + j) * 2;
                uint8_t *    out_p_hi = vtcm_out + (out_idx + 0) * HTP_MM_HMX_TILE_SIZE;
                uint8_t *    out_p_lo = vtcm_out + (out_idx + 1) * HTP_MM_HMX_TILE_SIZE;
                uint8_t *    out_s_hi = vtcm_out + (out_idx + 2) * HTP_MM_HMX_TILE_SIZE;
                uint8_t *    out_s_lo = vtcm_out + (out_idx + 3) * HTP_MM_HMX_TILE_SIZE;

                asm volatile(HMX_CLRACC_INT() : : : "memory");
                // weight.b:deep processes 2048B/tile; cap each single-packet range to 32 tiles (64KB).
                for (uint32_t kt = 0; kt < tiles_in_group; kt += 32u) {
                    const uint32_t  n_kt  = hex_smin(tiles_in_group - kt, 32u);
                    const uint32_t  a_r   = hmx_act_sm_range(n_kt);
                    const uint32_t  w_r   = hmx_wt_b_range(n_kt * (2 * HTP_MM_HMX_WEIGHT_B_TILE_SIZE));
                    const uint8_t * a_ptr = act_base     + (size_t) kt * HTP_MM_HMX_TILE_SIZE;
                    const uint8_t * w_ptr = wt_pair_base + (size_t) kt * (2 * HTP_MM_HMX_WEIGHT_B_TILE_SIZE);
                    asm volatile(HMX_LOAD_MPY_DEEP_U8_S8_CM_64C("%0", "%1", "%2", "%3")
                                 : : "r"(a_ptr), "r"(a_r), "r"(w_ptr), "r"(w_r) : "memory");
                }

#if __HVX_ARCH__ >= 79
                asm volatile(
                    HMX_CVT_UB_ACC("%0")
                    HMX_STORE_CVT_CM("%4", "%8")
                    HMX_CVT_UB_ACC("%1")
                    HMX_STORE_CVT_CM("%5", "%8")
                    HMX_CVT_UB_ACC("%2")
                    HMX_STORE_CVT_CM("%6", "%8")
                    HMX_CVT_UB_ACC("%3")
                    HMX_STORE_CVT_CM("%7", "%8")
                    :
                    : "r"(cvt_p_hi), "r"(cvt_p_lo), "r"(cvt_s_hi), "r"(cvt_s_lo),
                      "r"(out_p_hi), "r"(out_p_lo), "r"(out_s_hi), "r"(out_s_lo),
                      "r"(out_cm_rng)
                    : "memory");
#else
                hmx_load_bias_bank(bias_p_hi, 0);
                asm volatile(HMX_CVT_UB_ACC("%0") HMX_STORE_CVT_CM("%1", "%2")
                             : : "r"(cvt_p_hi), "r"(out_p_hi), "r"(out_cm_rng) : "memory");
                hmx_load_bias_bank(bias_p_lo, 0);
                asm volatile(HMX_CVT_UB_ACC("%0") HMX_STORE_CVT_CM("%1", "%2")
                             : : "r"(cvt_p_lo), "r"(out_p_lo), "r"(out_cm_rng) : "memory");
                hmx_load_bias_bank(bias_s_hi, 0);
                asm volatile(HMX_CVT_UB_ACC("%0") HMX_STORE_CVT_CM("%1", "%2")
                             : : "r"(cvt_s_hi), "r"(out_s_hi), "r"(out_cm_rng) : "memory");
                hmx_load_bias_bank(bias_s_lo, 0);
                asm volatile(HMX_CVT_UB_ACC("%0") HMX_STORE_CVT_CM("%1", "%2")
                             : : "r"(cvt_s_lo), "r"(out_s_lo), "r"(out_cm_rng) : "memory");
#endif
            }
        }

    }
}
