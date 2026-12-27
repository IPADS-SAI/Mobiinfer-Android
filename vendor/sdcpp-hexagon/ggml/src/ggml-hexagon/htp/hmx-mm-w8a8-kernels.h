// From llama.cpp ggml/src/ggml-hexagon/htp/hmx-mm-w8a8-kernels.h at commit 6790357d4f
// (https://github.com/ggml-org/llama.cpp), MIT License, Copyright (c) 2023-2026 The ggml authors.
// nightmare (dit/115): trimmed to the weight types this fork tiles for HMX (Q4_0, Q8_0, F8_E4M3) and without
// the fused GLU epilogue; the kernels themselves are unchanged. Our tiles are converted to upstream's
// weight.b byte order in VTCM before these run (matmul-w8a8.c), so the rescale code reads what it expects.
// --- INT HMX W8A8 SM kernels ---

#include "hmx-w8a8-utils.h"

typedef void (*int_rescale_superblock_fn_t)(
        const uint8_t * restrict src_base,
        uint8_t * restrict dst_wt,
        float * restrict dst_scales,
        HVX_Vector * restrict bias_out,
        uint32_t tiles_per_group,
        size_t dst_tile_stride);

typedef struct {
    int_rescale_superblock_fn_t rescale_2k_fn;
    int_rescale_superblock_fn_t rescale_tail_fn;
    uint8_t *                   dst_wt_base;
    uint8_t *                   dst_bias_base;
    float *                     dst_scales_base;
    const float *               w_scale;
    uint32_t                    w_scale_ct_stride;
    const uint8_t *             src_raw;
    uint32_t                    n_col_tiles;
    uint32_t                    n_k_tiles;
    uint32_t                    n_groups;
    uint32_t                    tail_tiles;
    uint32_t                    aligned_tile_size;
    uint32_t                    raw_shift;
    uint32_t                    n_tot_units;
    uint32_t                    n_units_base;
    uint32_t                    n_units_rem;
    uint32_t                    n_tasks;
    struct fastdiv_values       n_groups_div;
    struct fastdiv_values       n_groups_m1_div;
} int_weight_rescale_state_t;

static const uint8_t __attribute__((aligned(VLEN))) kvalues_mxfp4_x8_lut[128] = {
    0,    0, 8,    0, 16,   0, 24,   0, 32,   0, 48,   0, 64,   0, 96,   0,
    0,    0, 0xf8, 0, 0xf0, 0, 0xe8, 0, 0xe0, 0, 0xd0, 0, 0xc0, 0, 0xa0, 0,
};

// Rudin-Shapiro-32 sign sequence (max |H_32(D)| = 8 vs 32) to prevent DC spikes on one-sided activations.
static const uint32_t hmx_w8a8_fwht32_rs_s8[8] = {
    0xff010101u, 0x01ff0101u, 0xff010101u, 0xff01ffffu,
    0xff010101u, 0x01ff0101u, 0x01ffffffu, 0x01ff0101u,
};

static const uint32_t hmx_w8a8_fwht32_rs_xor[8] = {
    0xff000000u, 0x00ff0000u, 0xff000000u, 0xff00ffffu,
    0xff000000u, 0x00ff0000u, 0x00ffffffu, 0x00ff0000u,
};

static const uint32_t hmx_w8a8_fwht32_rs_xor_h_even[8] = {
    0x00000000u, 0xffff0000u, 0x00000000u, 0x0000ffffu,
    0x00000000u, 0xffff0000u, 0xffffffffu, 0xffff0000u,
};

static const uint32_t hmx_w8a8_fwht32_rs_xor_h_odd[8] = {
    0xffff0000u, 0x00000000u, 0xffff0000u, 0xffffffffu,
    0xffff0000u, 0x00000000u, 0x0000ffffu, 0x00000000u,
};

static const float __attribute__((aligned(VLEN))) hmx_w8a8_fwht32_rs_f32[32] = {
     1.0f,  1.0f,  1.0f, -1.0f,  1.0f,  1.0f, -1.0f,  1.0f,
     1.0f,  1.0f,  1.0f, -1.0f, -1.0f, -1.0f,  1.0f, -1.0f,
     1.0f,  1.0f,  1.0f, -1.0f,  1.0f,  1.0f, -1.0f,  1.0f,
    -1.0f, -1.0f, -1.0f,  1.0f,  1.0f,  1.0f, -1.0f,  1.0f,
};

static const uint16_t __attribute__((aligned(VLEN))) hmx_w8a8_fwht32_rs_f16_quarter[64] = {
    0x3400u, 0x3400u, 0x3400u, 0xb400u, 0x3400u, 0x3400u, 0xb400u, 0x3400u,
    0x3400u, 0x3400u, 0x3400u, 0xb400u, 0xb400u, 0xb400u, 0x3400u, 0xb400u,
    0x3400u, 0x3400u, 0x3400u, 0xb400u, 0x3400u, 0x3400u, 0xb400u, 0x3400u,
    0xb400u, 0xb400u, 0xb400u, 0x3400u, 0x3400u, 0x3400u, 0xb400u, 0x3400u,
    0x3400u, 0x3400u, 0x3400u, 0xb400u, 0x3400u, 0x3400u, 0xb400u, 0x3400u,
    0x3400u, 0x3400u, 0x3400u, 0xb400u, 0xb400u, 0xb400u, 0x3400u, 0xb400u,
    0x3400u, 0x3400u, 0x3400u, 0xb400u, 0x3400u, 0x3400u, 0xb400u, 0x3400u,
    0xb400u, 0xb400u, 0xb400u, 0x3400u, 0x3400u, 0x3400u, 0xb400u, 0x3400u,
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

static __attribute__((always_inline)) inline void hmx_w8a8_fwht32_s12_i16(
        HVX_Vector v_w8,
        HVX_Vector v_one_s8,
        HVX_Vector * restrict lo_out,
        HVX_Vector * restrict hi_out) {
    HVX_VectorPair vp = Q6_Wh_vmpy_VbVb(v_w8, v_one_s8);
    hmx_w8a8_fwht32_s12_from_i16(Q6_V_lo_W(vp), Q6_V_hi_W(vp), lo_out, hi_out);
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

static __attribute__((always_inline)) inline void hmx_w8a8_store_or_fwht32_pair(
        HVX_Vector * restrict tile_dst,
        int pair_idx,
        HVX_Vector v_W0,
        HVX_Vector v_W1,
        HVX_Vector * restrict v_sum_w,
        HVX_Vector * restrict v_l1_w,
        HVX_Vector fwht_lo[8],
        HVX_Vector fwht_hi[8],
        bool use_fwht) {
    if (use_fwht) {
        HVX_Vector v_s0 = Q6_V_vsplat_R(hmx_w8a8_fwht32_rs_s8[2 * pair_idx + 0]);
        HVX_Vector v_s1 = Q6_V_vsplat_R(hmx_w8a8_fwht32_rs_s8[2 * pair_idx + 1]);
        hmx_w8a8_fwht32_s12_i16(v_W0, v_s0, &fwht_lo[2 * pair_idx + 0], &fwht_hi[2 * pair_idx + 0]);
        hmx_w8a8_fwht32_s12_i16(v_W1, v_s1, &fwht_lo[2 * pair_idx + 1], &fwht_hi[2 * pair_idx + 1]);
    } else {
        hmx_w8a8_store_and_accum_pair(tile_dst, pair_idx, v_W0, v_W1, v_sum_w, v_l1_w);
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

static __attribute__((always_inline)) inline void hmx_w8a8_rescale_4bit_lut_step_ex(
        HVX_Vector vq,
        HVX_Vector v_lut,
        HVX_Vector v_m_b4,
        HVX_Vector * restrict tile_dst,
        int pair_idx,
        HVX_Vector * restrict v_sum_w,
        HVX_Vector * restrict v_l1_w,
        HVX_Vector fwht_lo[8],
        HVX_Vector fwht_hi[8],
        bool use_fwht) {
    const HVX_Vector mask_0f = Q6_Vb_vsplat_R(0x0F);
    HVX_Vector v_lo          = Q6_V_vand_VV(vq, mask_0f);
    HVX_Vector v_hi          = Q6_Vub_vlsr_VubR(vq, 4);
    HVX_Vector v_q0          = Q6_Vb_vlut32_VbVbI(v_lo, v_lut, 0);
    HVX_Vector v_q1          = Q6_Vb_vlut32_VbVbI(v_hi, v_lut, 0);
    hmx_w8a8_rescale_pair_wb_ex(v_q0, v_q1, v_m_b4, tile_dst, pair_idx, v_sum_w, v_l1_w, fwht_lo, fwht_hi, use_fwht);
}

#define DEFINE_RESCALE_WEIGHT_SUPERBLOCK_BOTH_ENTRIES(NAME)                                               \
static __attribute__((noinline)) void rescale_##NAME##_weight_superblock_2k(                              \
        const uint8_t * restrict src_base,                                                                \
        uint8_t * restrict dst_wt,                                                                        \
        float * restrict dst_scales,                                                                      \
        HVX_Vector * restrict bias_out,                                                                   \
        uint32_t tiles_per_group,                                                                         \
        size_t dst_tile_stride) {                                                                         \
    (void) tiles_per_group;                                                                               \
    rescale_##NAME##_weight_superblock_impl(                                                              \
        src_base, dst_wt, dst_scales, bias_out, HTP_MM_HMX_W8A8_KGROUP_TILES, dst_tile_stride, false);    \
}                                                                                                         \
static __attribute__((noinline)) void rescale_##NAME##_weight_superblock_tail(                            \
        const uint8_t * restrict src_base,                                                                \
        uint8_t * restrict dst_wt,                                                                        \
        float * restrict dst_scales,                                                                      \
        HVX_Vector * restrict bias_out,                                                                   \
        uint32_t tiles_per_group,                                                                         \
        size_t dst_tile_stride) {                                                                         \
    rescale_##NAME##_weight_superblock_impl(                                                              \
        src_base, dst_wt, dst_scales, bias_out, tiles_per_group, dst_tile_stride, false);                 \
}                                                                                                         \
static __attribute__((noinline)) void rescale_##NAME##_fwht32_weight_superblock_2k(                       \
        const uint8_t * restrict src_base,                                                                \
        uint8_t * restrict dst_wt,                                                                        \
        float * restrict dst_scales,                                                                      \
        HVX_Vector * restrict bias_out,                                                                   \
        uint32_t tiles_per_group,                                                                         \
        size_t dst_tile_stride) {                                                                         \
    (void) tiles_per_group;                                                                               \
    rescale_##NAME##_weight_superblock_impl(                                                              \
        src_base, dst_wt, dst_scales, bias_out, HTP_MM_HMX_W8A8_KGROUP_TILES, dst_tile_stride, true);     \
}                                                                                                         \
static __attribute__((noinline)) void rescale_##NAME##_fwht32_weight_superblock_tail(                     \
        const uint8_t * restrict src_base,                                                                \
        uint8_t * restrict dst_wt,                                                                        \
        float * restrict dst_scales,                                                                      \
        HVX_Vector * restrict bias_out,                                                                   \
        uint32_t tiles_per_group,                                                                         \
        size_t dst_tile_stride) {                                                                         \
    rescale_##NAME##_weight_superblock_impl(                                                              \
        src_base, dst_wt, dst_scales, bias_out, tiles_per_group, dst_tile_stride, true);                  \
}

#define DEFINE_RESCALE_WEIGHT_SUPERBLOCK_ENTRY(NAME)                                                      \
static __attribute__((noinline)) void rescale_##NAME##_weight_superblock_2k(                              \
        const uint8_t * restrict src_base,                                                                \
        uint8_t * restrict dst_wt,                                                                        \
        float * restrict dst_scales,                                                                      \
        HVX_Vector * restrict bias_out,                                                                   \
        uint32_t tiles_per_group,                                                                         \
        size_t dst_tile_stride) {                                                                         \
    (void) tiles_per_group;                                                                               \
    rescale_##NAME##_weight_superblock_impl(                                                              \
        src_base, dst_wt, dst_scales, bias_out, HTP_MM_HMX_W8A8_KGROUP_TILES, dst_tile_stride);           \
}                                                                                                         \
static __attribute__((noinline)) void rescale_##NAME##_weight_superblock_tail(                            \
        const uint8_t * restrict src_base,                                                                \
        uint8_t * restrict dst_wt,                                                                        \
        float * restrict dst_scales,                                                                      \
        HVX_Vector * restrict bias_out,                                                                   \
        uint32_t tiles_per_group,                                                                         \
        size_t dst_tile_stride) {                                                                         \
    rescale_##NAME##_weight_superblock_impl(                                                              \
        src_base, dst_wt, dst_scales, bias_out, tiles_per_group, dst_tile_stride);                        \
}

static inline HVX_Vector hmx_w8a8_scan_max_f16_scales(
        const uint8_t * restrict src_base,
        size_t tile_stride,
        size_t scale_offset,
        uint32_t tiles_per_group) {

    assert(tiles_per_group >= 2 && (tiles_per_group & 1) == 0);

    const HVX_Vector v_abs_mask = Q6_Vh_vsplat_R(0x7fff);
    HVX_Vector v_max0 = Q6_V_vzero();
    HVX_Vector v_max1 = Q6_V_vzero();
    const uint8_t * sc_ptr = src_base + scale_offset;
    for (uint32_t kt = 0; kt < tiles_per_group; kt += 2) {
        HVX_Vector v_sc0 = Q6_V_vand_VV(hvx_vmem(sc_ptr), v_abs_mask);
        HVX_Vector v_sc1 = Q6_V_vand_VV(hvx_vmem(sc_ptr + tile_stride), v_abs_mask);
        v_max0 = Q6_Vhf_vmax_VhfVhf(v_max0, v_sc0);
        v_max1 = Q6_Vhf_vmax_VhfVhf(v_max1, v_sc1);
        sc_ptr += 2 * tile_stride;
    }
    return Q6_Vhf_vmax_VhfVhf(v_max0, v_max1);
}

static inline void rescale_q4_0_tile_step(
        const uint8_t * restrict tile_src,
        HVX_Vector * restrict tile_dst,
        HVX_Vector v_m_b4,
        HVX_Vector mask_f0,
        HVX_Vector sign_88,
        HVX_Vector * restrict v_sum_w,
        HVX_Vector * restrict v_l1_w) {

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        HVX_Vector vq_s = Q6_V_vxor_VV(hvx_vmem(tile_src + i * 128), sign_88);
        HVX_Vector v_lo = Q6_V_vand_VV(Q6_Vh_vasl_VhR(vq_s, 4), mask_f0);
        HVX_Vector v_hi = Q6_V_vand_VV(vq_s, mask_f0);
        hmx_w8a8_rescale_pair_wb(v_lo, v_hi, v_m_b4, tile_dst, i, v_sum_w, v_l1_w);
    }
}

// Rescale one (ct, g) superblock of Q4_0 tiles into int8 weight.b tiles,
// compute sum_w and exact l1_w per output channel, and write the Bias Register bank(s) and D_w_eff.
static __attribute__((always_inline)) inline void rescale_q4_0_weight_superblock_impl(
        const uint8_t * restrict src_base,
        uint8_t * restrict dst_wt,
        float * restrict dst_scales,
        HVX_Vector * restrict bias_out,
        uint32_t tiles_per_group,
        size_t dst_tile_stride) {

    assert(tiles_per_group >= 2 && (tiles_per_group & 1) == 0);

    const size_t     tile_stride     = htp_tensor_get_tile_padded_size(HTP_TYPE_Q4_0);
    const size_t     dst_stride_vecs = dst_tile_stride / sizeof(HVX_Vector);
    const HVX_Vector mask_f0         = Q6_Vb_vsplat_R(0xF0);
    const HVX_Vector sign_88         = Q6_Vb_vsplat_R(0x88);

    HVX_Vector v_max_sc = hmx_w8a8_scan_max_f16_scales(src_base, tile_stride, 512, tiles_per_group);

    HVX_Vector v_max_sf, v_inv127_qf;
    hmx_w8a8_inv127_from_max_f16(v_max_sc, &v_max_sf, &v_inv127_qf);

    HVX_Vector v_sum_w = Q6_V_vzero();
    HVX_Vector v_l1_w  = Q6_V_vzero();

    const uint8_t * tile_src = src_base;
    HVX_Vector    * tile_dst = (HVX_Vector *) dst_wt;
    HVX_Vector      v_m_b4   = hmx_w8a8_m_b4_from_f16(hvx_vmem(tile_src + 512), v_inv127_qf);

    #pragma clang loop pipeline(disable) unroll(disable)
    for (uint32_t kt = 0; kt + 1 < tiles_per_group; ++kt) {
        HVX_Vector v_m_next = hmx_w8a8_m_b4_from_f16(hvx_vmem(tile_src + tile_stride + 512), v_inv127_qf);
        rescale_q4_0_tile_step(tile_src, tile_dst, v_m_b4, mask_f0, sign_88, &v_sum_w, &v_l1_w);
        v_m_b4    = v_m_next;
        tile_src += tile_stride;
        tile_dst += dst_stride_vecs;
    }
    rescale_q4_0_tile_step(tile_src, tile_dst, v_m_b4, mask_f0, sign_88, &v_sum_w, &v_l1_w);

    hmx_w8a8_emit_scales_and_bias(v_max_sf, 8.0f / 127.0f, v_sum_w, v_l1_w, dst_scales, bias_out);
}
DEFINE_RESCALE_WEIGHT_SUPERBLOCK_ENTRY(q4_0)

static inline HVX_VectorPair hvx_fwht_i8_stage_pair(HVX_Vector v0, HVX_Vector v1, int32_t b) {
    HVX_VectorPair p = Q6_W_vshuff_VVR(v1, v0, b);
    HVX_Vector s = Q6_Vb_vadd_VbVb(Q6_V_lo_W(p), Q6_V_hi_W(p));
    HVX_Vector d = Q6_Vb_vsub_VbVb(Q6_V_lo_W(p), Q6_V_hi_W(p));
    return Q6_W_vshuff_VVR(d, s, b);
}

static inline void hvx_fwht32_i8_butterfly_pair(HVX_Vector * a, HVX_Vector * b) {
    HVX_Vector x = *a;
    HVX_Vector y = *b;
    *a = Q6_Vb_vadd_VbVb(x, y);
    *b = Q6_Vb_vsub_VbVb(x, y);
}

static inline void rescale_q4_0_tile_step_fwht32(
        const uint8_t * restrict tile_src,
        HVX_Vector * restrict tile_dst,
        HVX_Vector v_m_b4,
        HVX_Vector mask_0f,
        HVX_Vector v_i8,
        HVX_Vector * restrict v_sum_w,
        HVX_Vector * restrict v_l1_w) {

    // Stages 1-4 on sign-flipped Q4_0 nibbles [-8, +8] fit in int8 ([-128, +127] with sat at stage 4).
    HVX_Vector v[8];

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        HVX_Vector vq   = hvx_vmem(tile_src + i * 128);
        HVX_Vector v_lo = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vq, mask_0f), v_i8);
        HVX_Vector v_hi = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(vq, 4), v_i8);
        HVX_Vector v_m0 = Q6_V_vsplat_R(hmx_w8a8_fwht32_rs_xor[2 * i + 0]);
        HVX_Vector v_m1 = Q6_V_vsplat_R(hmx_w8a8_fwht32_rs_xor[2 * i + 1]);
        v_lo            = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(v_lo, v_m0), v_m0);
        v_hi            = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(v_hi, v_m1), v_m1);

        HVX_VectorPair p = hvx_fwht_i8_stage_pair(v_lo, v_hi, 1);
        p = hvx_fwht_i8_stage_pair(Q6_V_lo_W(p), Q6_V_hi_W(p), 2);
        v[2 * i + 0] = Q6_V_lo_W(p);
        v[2 * i + 1] = Q6_V_hi_W(p);
    }

    #pragma unroll
    for (int t = 0; t < 8; t += 2) {
        hvx_fwht32_i8_butterfly_pair(&v[t], &v[t + 1]);
    }
    #pragma unroll
    for (int t = 0; t < 8; t += 4) {
        HVX_Vector a0 = v[t + 0], b0 = v[t + 2];
        v[t + 0] = Q6_Vb_vadd_VbVb_sat(a0, b0);
        v[t + 2] = Q6_Vb_vsub_VbVb_sat(a0, b0);
        HVX_Vector a1 = v[t + 1], b1 = v[t + 3];
        v[t + 1] = Q6_Vb_vadd_VbVb_sat(a1, b1);
        v[t + 3] = Q6_Vb_vsub_VbVb_sat(a1, b1);
    }

    // Multiply by int8 scale first ([-16256, +16256]), then run stage 5 in exact int16 ([-32512, +32512]).
    const HVX_Vector v_ones_s8 = Q6_Vb_vsplat_R(1);
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        HVX_VectorPair vp_a = Q6_Wh_vmpy_VbVb(v[t], v_m_b4);
        HVX_VectorPair vp_b = Q6_Wh_vmpy_VbVb(v[t + 4], v_m_b4);
        HVX_Vector lo_s = Q6_Vh_vadd_VhVh(Q6_V_lo_W(vp_a), Q6_V_lo_W(vp_b));
        HVX_Vector hi_s = Q6_Vh_vadd_VhVh(Q6_V_hi_W(vp_a), Q6_V_hi_W(vp_b));
        HVX_Vector lo_d = Q6_Vh_vsub_VhVh(Q6_V_lo_W(vp_a), Q6_V_lo_W(vp_b));
        HVX_Vector hi_d = Q6_Vh_vsub_VhVh(Q6_V_hi_W(vp_a), Q6_V_hi_W(vp_b));
#if __HVX_ARCH__ >= 79
        HVX_Vector v_Ws = Q6_Vb_vasr_VhVhR_rnd_sat(hi_s, lo_s, 6);
        HVX_Vector v_Wd = Q6_Vb_vasr_VhVhR_rnd_sat(hi_d, lo_d, 6);
#else
        HVX_Vector hi_s2 = Q6_Vh_vadd_VhVh_sat(hi_s, hi_s);
        HVX_Vector lo_s2 = Q6_Vh_vadd_VhVh_sat(lo_s, lo_s);
        HVX_Vector hi_d2 = Q6_Vh_vadd_VhVh_sat(hi_d, hi_d);
        HVX_Vector lo_d2 = Q6_Vh_vadd_VhVh_sat(lo_d, lo_d);
        HVX_Vector v_Ws  = Q6_Vb_vround_VhVh_sat(Q6_Vh_vadd_VhVh_sat(hi_s2, hi_s2), Q6_Vh_vadd_VhVh_sat(lo_s2, lo_s2));
        HVX_Vector v_Wd  = Q6_Vb_vround_VhVh_sat(Q6_Vh_vadd_VhVh_sat(hi_d2, hi_d2), Q6_Vh_vadd_VhVh_sat(lo_d2, lo_d2));
#endif
        tile_dst[t]     = v_Ws;
        tile_dst[t + 4] = v_Wd;
        *v_sum_w = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpyacc_VwVbVb(*v_sum_w, v_Ws, v_ones_s8), v_Wd, v_ones_s8);
        *v_l1_w  = Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpyacc_VwVubVb(*v_l1_w, Q6_Vb_vabs_Vb(v_Ws), v_ones_s8), Q6_Vb_vabs_Vb(v_Wd), v_ones_s8);
    }
}

static __attribute__((always_inline)) inline void rescale_q4_0_fwht32_weight_superblock_impl(
        const uint8_t * restrict src_base,
        uint8_t * restrict dst_wt,
        float * restrict dst_scales,
        HVX_Vector * restrict bias_out,
        uint32_t tiles_per_group,
        size_t dst_tile_stride) {

    assert(tiles_per_group >= 2 && (tiles_per_group & 1) == 0);

    const size_t     tile_stride     = htp_tensor_get_tile_padded_size(HTP_TYPE_Q4_0);
    const size_t     dst_stride_vecs = dst_tile_stride / sizeof(HVX_Vector);
    const HVX_Vector mask_0f         = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v_i8            = Q6_Vb_vsplat_R(8);

    HVX_Vector v_max_sc = hmx_w8a8_scan_max_f16_scales(src_base, tile_stride, 512, tiles_per_group);

    HVX_Vector v_max_sf, v_inv127_qf;
    hmx_w8a8_inv127_from_max_f16(v_max_sc, &v_max_sf, &v_inv127_qf);

    HVX_Vector v_sum_w = Q6_V_vzero();
    HVX_Vector v_l1_w  = Q6_V_vzero();

    const uint8_t * tile_src = src_base;
    HVX_Vector    * tile_dst = (HVX_Vector *) dst_wt;
    HVX_Vector      v_m_b4   = hmx_w8a8_m_b4_from_f16(hvx_vmem(tile_src + 512), v_inv127_qf);

    #pragma clang loop pipeline(disable) unroll(disable)
    for (uint32_t kt = 0; kt + 1 < tiles_per_group; ++kt) {
        HVX_Vector v_m_next = hmx_w8a8_m_b4_from_f16(hvx_vmem(tile_src + tile_stride + 512), v_inv127_qf);
        rescale_q4_0_tile_step_fwht32(tile_src, tile_dst, v_m_b4, mask_0f, v_i8, &v_sum_w, &v_l1_w);
        v_m_b4    = v_m_next;
        tile_src += tile_stride;
        tile_dst += dst_stride_vecs;
    }
    rescale_q4_0_tile_step_fwht32(tile_src, tile_dst, v_m_b4, mask_0f, v_i8, &v_sum_w, &v_l1_w);

    // Unnormalized H_32 satisfies H_32 * H_32^T = 32 * I; q_rot * m >> 6 gives scale (64/32) / 127 = 2/127.
    hmx_w8a8_emit_scales_and_bias(v_max_sf, 2.0f / 127.0f, v_sum_w, v_l1_w, dst_scales, bias_out);
}
DEFINE_RESCALE_WEIGHT_SUPERBLOCK_ENTRY(q4_0_fwht32)

static __attribute__((always_inline)) inline void rescale_q8_0_tile_step(
        const uint8_t * restrict tile_src,
        HVX_Vector * restrict tile_dst,
        HVX_Vector v_m_b4,
        HVX_Vector * restrict v_sum_w,
        HVX_Vector * restrict v_l1_w,
        bool use_fwht) {

    HVX_Vector fwht_lo[8], fwht_hi[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        HVX_Vector vq0 = hvx_vmem(tile_src + (2 * i + 0) * 128);
        HVX_Vector vq1 = hvx_vmem(tile_src + (2 * i + 1) * 128);
        hmx_w8a8_rescale_pair_wb_ex(vq0, vq1, v_m_b4, tile_dst, i, v_sum_w, v_l1_w, fwht_lo, fwht_hi, use_fwht);
    }
    if (use_fwht) {
        hmx_w8a8_fwht32_s345_store(fwht_lo, fwht_hi, tile_dst, v_sum_w, v_l1_w, 6);
    }
}

static __attribute__((always_inline)) inline void rescale_q8_0_weight_superblock_impl(
        const uint8_t * restrict src_base,
        uint8_t * restrict dst_wt,
        float * restrict dst_scales,
        HVX_Vector * restrict bias_out,
        uint32_t tiles_per_group,
        size_t dst_tile_stride,
        bool use_fwht) {

    assert(tiles_per_group >= 2 && (tiles_per_group & 1) == 0);

    const size_t tile_stride     = htp_tensor_get_tile_padded_size(HTP_TYPE_Q8_0);
    const size_t dst_stride_vecs = dst_tile_stride / sizeof(HVX_Vector);
    HVX_Vector   v_max_sc        = hmx_w8a8_scan_max_f16_scales(src_base, tile_stride, 1024, tiles_per_group);

    HVX_Vector v_max_sf, v_inv127_qf;
    hmx_w8a8_inv127_from_max_f16(v_max_sc, &v_max_sf, &v_inv127_qf);

    HVX_Vector v_sum_w = Q6_V_vzero();
    HVX_Vector v_l1_w  = Q6_V_vzero();

    const uint8_t * tile_src = src_base;
    HVX_Vector    * tile_dst = (HVX_Vector *) dst_wt;
    HVX_Vector      v_m_b4   = hmx_w8a8_m_b4_from_f16(hvx_vmem(tile_src + 1024), v_inv127_qf);

    #pragma clang loop pipeline(disable) unroll(disable)
    for (uint32_t kt = 0; kt + 1 < tiles_per_group; ++kt) {
        HVX_Vector v_m_next = hmx_w8a8_m_b4_from_f16(hvx_vmem(tile_src + tile_stride + 1024), v_inv127_qf);
        rescale_q8_0_tile_step(tile_src, tile_dst, v_m_b4, &v_sum_w, &v_l1_w, use_fwht);
        v_m_b4    = v_m_next;
        tile_src += tile_stride;
        tile_dst += dst_stride_vecs;
    }
    rescale_q8_0_tile_step(tile_src, tile_dst, v_m_b4, &v_sum_w, &v_l1_w, use_fwht);

    hmx_w8a8_emit_scales_and_bias(v_max_sf, use_fwht ? (32.0f / 127.0f) : (128.0f / 127.0f), v_sum_w, v_l1_w, dst_scales, bias_out);
}
DEFINE_RESCALE_WEIGHT_SUPERBLOCK_BOTH_ENTRIES(q8_0)

static __attribute__((always_inline)) inline void hmx_w8a8_f8_e4m3_vec_to_i16_pair(
        HVX_Vector v_src,
        HVX_Vector v_inv_sf,
        HVX_Vector * restrict v_h02_out,
        HVX_Vector * restrict v_h13_out) {

    HVX_VectorPair vp_u16 = Q6_Wuh_vunpack_Vub(v_src);
    HVX_VectorPair vp_eo  = Q6_W_vdeal_VVR(Q6_V_hi_W(vp_u16), Q6_V_lo_W(vp_u16), -2);

    HVX_VectorPair vp02 = hvx_vec_f16_to_f32_shuff(f8_e4m3_to_f16(Q6_V_lo_W(vp_eo)));
    HVX_Vector     v_i0 = hvx_vec_i32_from_qf32_rnd(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vp02), v_inv_sf));
    HVX_Vector     v_i2 = hvx_vec_i32_from_qf32_rnd(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vp02), v_inv_sf));
    *v_h02_out          = Q6_Vh_vshuffe_VhVh(v_i2, v_i0);

    HVX_VectorPair vp13 = hvx_vec_f16_to_f32_shuff(f8_e4m3_to_f16(Q6_V_hi_W(vp_eo)));
    HVX_Vector     v_i1 = hvx_vec_i32_from_qf32_rnd(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vp13), v_inv_sf));
    HVX_Vector     v_i3 = hvx_vec_i32_from_qf32_rnd(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vp13), v_inv_sf));
    *v_h13_out          = Q6_Vh_vshuffe_VhVh(v_i3, v_i1);
}

static __attribute__((always_inline)) inline void rescale_f8_e4m3_weight_superblock_impl(
        const uint8_t * restrict src_base,
        uint8_t * restrict dst_wt,
        float * restrict dst_scales,
        HVX_Vector * restrict bias_out,
        uint32_t tiles_per_group,
        size_t dst_tile_stride,
        bool use_fwht) {

    const size_t     tile_stride = htp_tensor_get_tile_padded_size(HTP_TYPE_F8_E4M3);
    const HVX_Vector v_mask_7f   = Q6_Vb_vsplat_R(NVFP4_UE4M3_MASK);
    const HVX_Vector v_zero      = Q6_V_vzero();

    // F8_E4M3 magnitude is monotonic in (byte & 0x7F) once 0x7F NaN is zeroed.
    HVX_Vector v_max_u8 = v_zero;
    #pragma clang loop pipeline(disable) unroll(disable)
    for (uint32_t kt = 0; kt < tiles_per_group; ++kt) {
        const uint8_t * tile_src = src_base + (size_t) kt * tile_stride;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            HVX_Vector     v_abs = Q6_V_vand_VV(hvx_vmem(tile_src + i * 128), v_mask_7f);
            HVX_VectorPred q_nan = Q6_Q_vcmp_eq_VbVb(v_abs, v_mask_7f);
            v_abs    = Q6_V_vmux_QVV(q_nan, v_zero, v_abs);
            v_max_u8 = Q6_Vub_vmax_VubVub(v_max_u8, v_abs);
        }
    }
    v_max_u8 = Q6_Vub_vmax_VubVub(v_max_u8, Q6_Vuw_vlsr_VuwR(v_max_u8, 16));
    v_max_u8 = Q6_Vub_vmax_VubVub(v_max_u8, Q6_Vuw_vlsr_VuwR(v_max_u8, 8));

    HVX_Vector v_max_sf = nvfp4_ue4m3_to_f32(v_max_u8);
    HVX_Vector v_inv_sf = Q6_Vsf_equals_Vqf32(hmx_w8a8_scale_qf_from_max_f32(v_max_sf, use_fwht ? 1016.0f : 127.0f));

    HVX_Vector v_sum_w = v_zero;
    HVX_Vector v_l1_w  = v_zero;
    const HVX_Vector v_ones_s8 = Q6_Vb_vsplat_R(1);
    const HVX_Vector v_min_q   = Q6_Vh_vsplat_R(use_fwht ? -1016 : -127);
    const HVX_Vector v_max_q   = Q6_Vh_vsplat_R(use_fwht ?  1016 :  127);

    #pragma clang loop pipeline(disable) unroll(disable)
    for (uint32_t kt = 0; kt < tiles_per_group; ++kt) {
        const uint8_t * tile_src = src_base + (size_t) kt * tile_stride;
        HVX_Vector    * tile_dst = (HVX_Vector *) (dst_wt + (size_t) kt * dst_tile_stride);
        HVX_Vector      fwht_lo[8], fwht_hi[8];

        for (int i = 0; i < 8; ++i) {
            HVX_Vector v_h02, v_h13;
            hmx_w8a8_f8_e4m3_vec_to_i16_pair(hvx_vmem(tile_src + i * 128), v_inv_sf, &v_h02, &v_h13);
            v_h02 = Q6_Vh_vmax_VhVh(v_min_q, Q6_Vh_vmin_VhVh(v_max_q, v_h02));
            v_h13 = Q6_Vh_vmax_VhVh(v_min_q, Q6_Vh_vmin_VhVh(v_max_q, v_h13));
            if (use_fwht) {
                HVX_Vector v_xe = Q6_V_vsplat_R(hmx_w8a8_fwht32_rs_xor_h_even[i]);
                HVX_Vector v_xo = Q6_V_vsplat_R(hmx_w8a8_fwht32_rs_xor_h_odd[i]);
                v_h02 = Q6_Vh_vsub_VhVh(Q6_V_vxor_VV(v_h02, v_xe), v_xe);
                v_h13 = Q6_Vh_vsub_VhVh(Q6_V_vxor_VV(v_h13, v_xo), v_xo);
                hmx_w8a8_fwht32_s12_from_i16(v_h02, v_h13, &fwht_lo[i], &fwht_hi[i]);
            } else {
                HVX_Vector v_W = Q6_Vb_vshuffe_VbVb(v_h13, v_h02);
                tile_dst[i] = v_W;
                v_sum_w = Q6_Vw_vrmpyacc_VwVbVb(v_sum_w, v_W, v_ones_s8);
                v_l1_w  = Q6_Vw_vrmpyacc_VwVubVb(v_l1_w, Q6_Vb_vabs_Vb(v_W), v_ones_s8);
            }
        }
        if (use_fwht) {
            hmx_w8a8_fwht32_s345_store(fwht_lo, fwht_hi, tile_dst, &v_sum_w, &v_l1_w, 6);
        }
    }

    hmx_w8a8_emit_scales_and_bias(v_max_sf, use_fwht ? (0.25f / 127.0f) : (1.0f / 127.0f), v_sum_w, v_l1_w, dst_scales, bias_out);
}
DEFINE_RESCALE_WEIGHT_SUPERBLOCK_BOTH_ENTRIES(f8_e4m3)

#define RESOLVE_RESCALE_FNS(NAME)                                                      \
    *fn_2k   = use_fwht ? rescale_##NAME##_fwht32_weight_superblock_2k                 \
                            : rescale_##NAME##_weight_superblock_2k;                   \
    *fn_tail = use_fwht ? rescale_##NAME##_fwht32_weight_superblock_tail               \
                            : rescale_##NAME##_weight_superblock_tail

static inline void resolve_int_weight_rescale_fns(
        int32_t weight_type,
        bool use_fwht,
        int_rescale_superblock_fn_t * restrict fn_2k,
        int_rescale_superblock_fn_t * restrict fn_tail) {
    switch (weight_type) {
        case HTP_TYPE_Q4_0:    RESOLVE_RESCALE_FNS(q4_0);    break;
        case HTP_TYPE_Q8_0:    RESOLVE_RESCALE_FNS(q8_0);    break;
        case HTP_TYPE_F8_E4M3: RESOLVE_RESCALE_FNS(f8_e4m3); break;
        default:               *fn_2k = NULL; *fn_tail = NULL; break;
    }
}
#undef RESOLVE_RESCALE_FNS

static inline void rescale_int_weight_unit(
        const int_weight_rescale_state_t * state,
        uint32_t ct,
        uint32_t g,
        uint32_t u) {

    const uint32_t                    n_k_tiles         = state->n_k_tiles;
    const uint32_t                    n_groups          = state->n_groups;
    const uint32_t                    tail_tiles        = state->tail_tiles;
    const uint32_t                    aligned_tile_size = state->aligned_tile_size;
    const uint32_t                    raw_shift         = state->raw_shift;
    const int_rescale_superblock_fn_t rescale_2k_fn     = state->rescale_2k_fn;
    const int_rescale_superblock_fn_t tail_fn           = (tail_tiles == HTP_MM_HMX_W8A8_KGROUP_TILES)
                                                        ? rescale_2k_fn
                                                        : state->rescale_tail_fn;
    const uint32_t                    n_col_paired      = state->n_col_tiles & ~1u;
    const bool                        is_full_group     = (g + 1u < n_groups);
    const size_t                      kt_group_start    = (size_t) g * HTP_MM_HMX_W8A8_KGROUP_TILES;
    const size_t                      kt_start          = (size_t) ct * n_k_tiles + kt_group_start;
    const uint32_t                    tiles_in_group    = is_full_group ? HTP_MM_HMX_W8A8_KGROUP_TILES : tail_tiles;
    const int_rescale_superblock_fn_t fn                = is_full_group ? rescale_2k_fn : tail_fn;
    const uint8_t *                   src_base          = state->src_raw + (kt_start >> raw_shift) * aligned_tile_size;
    uint8_t * dst_wt;
    size_t    dst_tile_stride;
    if (ct < n_col_paired) {
        // Interleave paired column tiles (2*jp, 2*jp+1) into 2048B K-tiles for weight.b:deep.
        dst_wt          = state->dst_wt_base
                        + ((size_t) (ct & ~1u) * n_k_tiles + kt_group_start * 2 + (ct & 1u)) * HTP_MM_HMX_WEIGHT_B_TILE_SIZE;
        dst_tile_stride = 2 * HTP_MM_HMX_WEIGHT_B_TILE_SIZE;
    } else {
        dst_wt          = state->dst_wt_base + kt_start * HTP_MM_HMX_WEIGHT_B_TILE_SIZE;
        dst_tile_stride = HTP_MM_HMX_WEIGHT_B_TILE_SIZE;
    }
    float *      dst_scales = state->dst_scales_base + (size_t) u * 32;
    HVX_Vector * bias_out   = (HVX_Vector *) (state->dst_bias_base + (size_t) u * (2 * HTP_MM_HMX_BIAS_BANK_SIZE));

    fn(src_base, dst_wt, dst_scales, bias_out, tiles_in_group, dst_tile_stride);
    if (state->w_scale) {
        HVX_Vector v_ws = hvx_vmem(state->w_scale + (size_t) ct * state->w_scale_ct_stride);
        *(HVX_Vector *) dst_scales = hvx_vec_mul_f32_f32(*(const HVX_Vector *) dst_scales, v_ws);
    }
}

static void rescale_int_weight_to_int8_task(
        const int_weight_rescale_state_t * state,
        uint32_t start_unit,
        uint32_t end_unit) {

    const uint32_t n_groups = state->n_groups;
    uint32_t       ct       = fastdiv(start_unit, &state->n_groups_div);
    uint32_t       g        = start_unit - ct * n_groups;

    for (uint32_t u = start_unit; u < end_unit; ++u) {
        rescale_int_weight_unit(state, ct, g, u);
        if (++g == n_groups) {
            g = 0;
            ++ct;
        }
    }
}

static inline void quantize_f16_quad_step_to_u8_sm(
        uint8_t * restrict tile_row_base,
        uint32_t kt,
        uint32_t rg,
        HVX_Vector vh0,
        HVX_Vector vh1,
        HVX_Vector vh2,
        HVX_Vector vh3,
        HVX_Vector v_inv0_qf,
        HVX_Vector v_inv1_qf,
        HVX_Vector v_inv2_qf,
        HVX_Vector v_inv3_qf,
        HVX_Vector v_one_f16,
        HVX_Vector v_min_u8,
        HVX_Vector v_max_u8) {

#if __HVX_ARCH__ >= 81
    (void) v_min_u8;
    (void) v_max_u8;

    HVX_VectorPair vp0 = Q6_Wqf32_vmpy_VhfVhf(vh0, v_one_f16);
    HVX_VectorPair vp1 = Q6_Wqf32_vmpy_VhfVhf(vh1, v_one_f16);
    HVX_VectorPair vp2 = Q6_Wqf32_vmpy_VhfVhf(vh2, v_one_f16);
    HVX_VectorPair vp3 = Q6_Wqf32_vmpy_VhfVhf(vh3, v_one_f16);

    HVX_Vector hf0 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
        Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(vp0), v_inv0_qf),
        Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(vp0), v_inv0_qf)));
    HVX_Vector hf1 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
        Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(vp1), v_inv1_qf),
        Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(vp1), v_inv1_qf)));
    HVX_Vector hf2 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
        Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(vp2), v_inv2_qf),
        Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(vp2), v_inv2_qf)));
    HVX_Vector hf3 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
        Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(vp3), v_inv3_qf),
        Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(vp3), v_inv3_qf)));

    hmx_pack_hf_quad_to_u8_cm_pair(tile_row_base, kt, rg, hf0, hf1, hf2, hf3);
#else
    HVX_VectorPair vp0 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(vh0), v_one_f16);
    HVX_VectorPair vp1 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(vh1), v_one_f16);
    HVX_VectorPair vp2 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(vh2), v_one_f16);
    HVX_VectorPair vp3 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(vh3), v_one_f16);

    {
        HVX_Vector y0 = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(vp0), v_inv0_qf));
        HVX_Vector y1 = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(vp1), v_inv1_qf));
        HVX_Vector y2 = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(vp2), v_inv2_qf));
        HVX_Vector y3 = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(vp3), v_inv3_qf));
        HVX_Vector vh01 = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(Q6_Vh_vpacke_VwVw(y1, y0), v_min_u8), v_max_u8);
        HVX_Vector vh23 = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(Q6_Vh_vpacke_VwVw(y3, y2), v_min_u8), v_max_u8);
        ((HVX_Vector *) (tile_row_base + (size_t) (kt + 0) * HTP_MM_HMX_TILE_SIZE))[rg] = Q6_Vb_vpacke_VhVh(vh23, vh01);
    }
    {
        HVX_Vector y0 = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(vp0), v_inv0_qf));
        HVX_Vector y1 = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(vp1), v_inv1_qf));
        HVX_Vector y2 = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(vp2), v_inv2_qf));
        HVX_Vector y3 = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(vp3), v_inv3_qf));
        HVX_Vector vh01 = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(Q6_Vh_vpacke_VwVw(y1, y0), v_min_u8), v_max_u8);
        HVX_Vector vh23 = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(Q6_Vh_vpacke_VwVw(y3, y2), v_min_u8), v_max_u8);
        ((HVX_Vector *) (tile_row_base + (size_t) (kt + 1) * HTP_MM_HMX_TILE_SIZE))[rg] = Q6_Vb_vpacke_VhVh(vh23, vh01);
    }
#endif
}

static __attribute__((noinline)) void quantize_act_superblock_quad_f32_to_u8_sm_2k(
        uint8_t * restrict tile_row_base,
        float * restrict d_a_out,
        const float * restrict p0,
        const float * restrict p1,
        const float * restrict p2,
        const float * restrict p3,
        uint32_t rg,
        uint32_t k_start,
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

    for (uint32_t kt = 0; kt < HTP_MM_HMX_W8A8_KGROUP_TILES; ++kt) {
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
    for (uint32_t step = 0; step < HTP_MM_HMX_W8A8_KGROUP_TILES / 2; ++step) {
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

    for (uint32_t kt = 0; kt < HTP_MM_HMX_W8A8_KGROUP_TILES; ++kt) {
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

// Quantize one superblock g (k_group columns, multiple of 32) of a 4-row FP32 group into W8A8 SM 64x32 tiles.
static __attribute__((noinline)) void quantize_act_superblock_quad_f32_to_u8_sm(
        uint8_t * restrict tile_row_base,
        float * restrict d_a_out,
        const float * restrict p0,
        const float * restrict p1,
        const float * restrict p2,
        const float * restrict p3,
        uint32_t rg,
        uint32_t k_start,
        uint32_t k_group,
        uint32_t k_valid,
        uint32_t valid_rows) {

    assert(hex_is_aligned(p0 + k_start, 128));
    assert(hex_is_aligned(p1 + k_start, 128));
    assert(hex_is_aligned(p2 + k_start, 128));
    assert(hex_is_aligned(p3 + k_start, 128));

    const uint32_t k_end      = k_start + k_group;
    const uint32_t c_end_full = (k_end <= k_valid) ? k_end
                              : ((k_valid > k_start) ? (k_start + ((k_valid - k_start) & ~31u)) : k_start);
    HVX_Vector vmax0 = Q6_V_vzero();
    HVX_Vector vmax1 = Q6_V_vzero();
    HVX_Vector vmax2 = Q6_V_vzero();
    HVX_Vector vmax3 = Q6_V_vzero();

    for (uint32_t c = k_start; c < c_end_full; c += 32) {
        HVX_Vector vx0 = hvx_vmem(p0 + c);
        HVX_Vector vx1 = hvx_vmem(p1 + c);
        HVX_Vector vx2 = hvx_vmem(p2 + c);
        HVX_Vector vx3 = hvx_vmem(p3 + c);
        vmax0 = Q6_Vsf_vmax_VsfVsf(vmax0, hvx_vec_abs_f32(vx0));
        vmax1 = Q6_Vsf_vmax_VsfVsf(vmax1, hvx_vec_abs_f32(vx1));
        vmax2 = Q6_Vsf_vmax_VsfVsf(vmax2, hvx_vec_abs_f32(vx2));
        vmax3 = Q6_Vsf_vmax_VsfVsf(vmax3, hvx_vec_abs_f32(vx3));
    }
    if (c_end_full < k_end && c_end_full < k_valid) {
        const uint32_t c    = c_end_full;
        const uint32_t rem  = k_valid - c;
        HVX_VectorPred mask = Q6_Q_vsetq2_R(rem * sizeof(float));
        HVX_Vector vx0 = Q6_V_vmux_QVV(mask, hvx_vmem(p0 + c), Q6_V_vzero());
        HVX_Vector vx1 = Q6_V_vmux_QVV(mask, hvx_vmem(p1 + c), Q6_V_vzero());
        HVX_Vector vx2 = Q6_V_vmux_QVV(mask, hvx_vmem(p2 + c), Q6_V_vzero());
        HVX_Vector vx3 = Q6_V_vmux_QVV(mask, hvx_vmem(p3 + c), Q6_V_vzero());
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

    const HVX_Vector v_min_u8  = Q6_Vh_vsplat_R(1);
    const HVX_Vector v_max_u8  = Q6_Vh_vsplat_R(255);

    for (uint32_t c = k_start; c < c_end_full; c += 32) {
        HVX_Vector vx0 = hvx_vmem(p0 + c);
        HVX_Vector vx1 = hvx_vmem(p1 + c);
        HVX_Vector vx2 = hvx_vmem(p2 + c);
        HVX_Vector vx3 = hvx_vmem(p3 + c);

        HVX_Vector y0 = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_VsfVsf(vx0, v_inv0));
        HVX_Vector y1 = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_VsfVsf(vx1, v_inv1));
        HVX_Vector y2 = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_VsfVsf(vx2, v_inv2));
        HVX_Vector y3 = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_VsfVsf(vx3, v_inv3));

        HVX_Vector vh01 = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(Q6_Vh_vpacke_VwVw(y1, y0), v_min_u8), v_max_u8);
        HVX_Vector vh23 = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(Q6_Vh_vpacke_VwVw(y3, y2), v_min_u8), v_max_u8);
        HVX_Vector v_u8 = Q6_Vb_vpacke_VhVh(vh23, vh01);

        uint32_t kt = c >> 5;
        ((HVX_Vector *) (tile_row_base + (size_t) kt * HTP_MM_HMX_TILE_SIZE))[rg] = v_u8;
    }
    for (uint32_t c = c_end_full; c < k_end; c += 32) {
        HVX_Vector vx0 = Q6_V_vzero();
        HVX_Vector vx1 = Q6_V_vzero();
        HVX_Vector vx2 = Q6_V_vzero();
        HVX_Vector vx3 = Q6_V_vzero();
        if (c < k_valid) {
            uint32_t rem        = k_valid - c;
            HVX_VectorPred mask = Q6_Q_vsetq2_R(rem * sizeof(float));
            vx0 = Q6_V_vmux_QVV(mask, hvx_vmem(p0 + c), Q6_V_vzero());
            vx1 = Q6_V_vmux_QVV(mask, hvx_vmem(p1 + c), Q6_V_vzero());
            vx2 = Q6_V_vmux_QVV(mask, hvx_vmem(p2 + c), Q6_V_vzero());
            vx3 = Q6_V_vmux_QVV(mask, hvx_vmem(p3 + c), Q6_V_vzero());
        }
        HVX_Vector y0 = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_VsfVsf(vx0, v_inv0));
        HVX_Vector y1 = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_VsfVsf(vx1, v_inv1));
        HVX_Vector y2 = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_VsfVsf(vx2, v_inv2));
        HVX_Vector y3 = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_VsfVsf(vx3, v_inv3));

        HVX_Vector vh01 = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(Q6_Vh_vpacke_VwVw(y1, y0), v_min_u8), v_max_u8);
        HVX_Vector vh23 = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(Q6_Vh_vpacke_VwVw(y3, y2), v_min_u8), v_max_u8);
        HVX_Vector v_u8 = Q6_Vb_vpacke_VhVh(vh23, vh01);

        uint32_t kt = c >> 5;
        ((HVX_Vector *) (tile_row_base + (size_t) kt * HTP_MM_HMX_TILE_SIZE))[rg] = v_u8;
    }
}

static __attribute__((noinline)) void quantize_act_superblock_quad_f16_to_u8_sm_2k(
        uint8_t * restrict tile_row_base,
        float * restrict d_a_out,
        const __fp16 * restrict p0,
        const __fp16 * restrict p1,
        const __fp16 * restrict p2,
        const __fp16 * restrict p3,
        uint32_t rg,
        uint32_t k_start,
        uint32_t valid_rows) {

    const __fp16 * p0_base       = p0 + k_start;
    const __fp16 * p1_base       = p1 + k_start;
    const __fp16 * p2_base       = p2 + k_start;
    const __fp16 * p3_base       = p3 + k_start;
    uint8_t      * tile_dst_base = tile_row_base + (size_t) (k_start >> 5) * HTP_MM_HMX_TILE_SIZE;

    assert(hex_is_aligned(p0_base, 128));
    assert(hex_is_aligned(p1_base, 128));
    assert(hex_is_aligned(p2_base, 128));
    assert(hex_is_aligned(p3_base, 128));

    const HVX_Vector v_one_f16 = hvx_vec_splat_f16(1.0f);
    const HVX_Vector v_abs_f16 = Q6_Vh_vsplat_R(0x7fff);
    HVX_Vector vmax_hf0 = Q6_V_vzero();
    HVX_Vector vmax_hf1 = Q6_V_vzero();
    HVX_Vector vmax_hf2 = Q6_V_vzero();
    HVX_Vector vmax_hf3 = Q6_V_vzero();

    for (uint32_t step = 0; step < HTP_MM_HMX_W8A8_KGROUP_TILES / 2; ++step) {
        const uint32_t off = step * 64;
        HVX_Vector vh0 = hvx_vmem(p0_base + off);
        HVX_Vector vh1 = hvx_vmem(p1_base + off);
        HVX_Vector vh2 = hvx_vmem(p2_base + off);
        HVX_Vector vh3 = hvx_vmem(p3_base + off);
        vmax_hf0 = Q6_Vhf_vmax_VhfVhf(vmax_hf0, Q6_V_vand_VV(vh0, v_abs_f16));
        vmax_hf1 = Q6_Vhf_vmax_VhfVhf(vmax_hf1, Q6_V_vand_VV(vh1, v_abs_f16));
        vmax_hf2 = Q6_Vhf_vmax_VhfVhf(vmax_hf2, Q6_V_vand_VV(vh2, v_abs_f16));
        vmax_hf3 = Q6_Vhf_vmax_VhfVhf(vmax_hf3, Q6_V_vand_VV(vh3, v_abs_f16));
    }

    vmax_hf0 = Q6_Vhf_vmax_VhfVhf(vmax_hf0, Q6_V_vror_VR(vmax_hf0, 64));
    vmax_hf1 = Q6_Vhf_vmax_VhfVhf(vmax_hf1, Q6_V_vror_VR(vmax_hf1, 64));
    vmax_hf2 = Q6_Vhf_vmax_VhfVhf(vmax_hf2, Q6_V_vror_VR(vmax_hf2, 64));
    vmax_hf3 = Q6_Vhf_vmax_VhfVhf(vmax_hf3, Q6_V_vror_VR(vmax_hf3, 64));

    HVX_Vector vmax0 = (valid_rows > 0) ? hvx_vec_reduce_max_f32(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(vmax_hf0), v_one_f16)))) : Q6_V_vzero();
    HVX_Vector vmax1 = (valid_rows > 1) ? hvx_vec_reduce_max_f32(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(vmax_hf1), v_one_f16)))) : Q6_V_vzero();
    HVX_Vector vmax2 = (valid_rows > 2) ? hvx_vec_reduce_max_f32(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(vmax_hf2), v_one_f16)))) : Q6_V_vzero();
    HVX_Vector vmax3 = (valid_rows > 3) ? hvx_vec_reduce_max_f32(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(vmax_hf3), v_one_f16)))) : Q6_V_vzero();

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

    HVX_Vector v_inv0_qf = hvx_vec_f32_to_qf32(Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(vmax0, v_eps), hvx_vec_mul_f32_f32(hvx_vec_inverse_f32(vmax0), v_127), Q6_V_vzero()));
    HVX_Vector v_inv1_qf = hvx_vec_f32_to_qf32(Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(vmax1, v_eps), hvx_vec_mul_f32_f32(hvx_vec_inverse_f32(vmax1), v_127), Q6_V_vzero()));
    HVX_Vector v_inv2_qf = hvx_vec_f32_to_qf32(Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(vmax2, v_eps), hvx_vec_mul_f32_f32(hvx_vec_inverse_f32(vmax2), v_127), Q6_V_vzero()));
    HVX_Vector v_inv3_qf = hvx_vec_f32_to_qf32(Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(vmax3, v_eps), hvx_vec_mul_f32_f32(hvx_vec_inverse_f32(vmax3), v_127), Q6_V_vzero()));

    const HVX_Vector v_min_u8  = Q6_Vh_vsplat_R(1);
    const HVX_Vector v_max_u8  = Q6_Vh_vsplat_R(255);

    for (uint32_t step = 0; step < HTP_MM_HMX_W8A8_KGROUP_TILES / 2; ++step) {
        const uint32_t off = step * 64;
        HVX_Vector vh0 = hvx_vmem(p0_base + off);
        HVX_Vector vh1 = hvx_vmem(p1_base + off);
        HVX_Vector vh2 = hvx_vmem(p2_base + off);
        HVX_Vector vh3 = hvx_vmem(p3_base + off);
        quantize_f16_quad_step_to_u8_sm(tile_dst_base, step * 2, rg, vh0, vh1, vh2, vh3,
                                        v_inv0_qf, v_inv1_qf, v_inv2_qf, v_inv3_qf,
                                        v_one_f16, v_min_u8, v_max_u8);
    }
}

// Quantize one superblock g (k_group columns, multiple of 128) of a 4-row FP16 group into W8A8 SM 64x32 tiles.
static __attribute__((noinline)) void quantize_act_superblock_quad_f16_to_u8_sm(
        uint8_t * restrict tile_row_base,
        float * restrict d_a_out,
        const __fp16 * restrict p0,
        const __fp16 * restrict p1,
        const __fp16 * restrict p2,
        const __fp16 * restrict p3,
        uint32_t rg,
        uint32_t k_start,
        uint32_t k_group,
        uint32_t k_valid,
        uint32_t valid_rows) {

    assert(hex_is_aligned(p0 + k_start, 128));
    assert(hex_is_aligned(p1 + k_start, 128));
    assert(hex_is_aligned(p2 + k_start, 128));
    assert(hex_is_aligned(p3 + k_start, 128));

    const uint32_t k_end      = k_start + k_group;
    const uint32_t c_end_full = (k_end <= k_valid) ? k_end
                              : ((k_valid > k_start) ? (k_start + ((k_valid - k_start) & ~63u)) : k_start);
    const HVX_Vector v_one_f16 = hvx_vec_splat_f16(1.0f);
    const HVX_Vector v_abs_f16 = Q6_Vh_vsplat_R(0x7fff);
    HVX_Vector vmax_hf0 = Q6_V_vzero();
    HVX_Vector vmax_hf1 = Q6_V_vzero();
    HVX_Vector vmax_hf2 = Q6_V_vzero();
    HVX_Vector vmax_hf3 = Q6_V_vzero();

    for (uint32_t c = k_start; c < c_end_full; c += 64) {
        HVX_Vector vh0 = hvx_vmem(p0 + c);
        HVX_Vector vh1 = hvx_vmem(p1 + c);
        HVX_Vector vh2 = hvx_vmem(p2 + c);
        HVX_Vector vh3 = hvx_vmem(p3 + c);
        vmax_hf0 = Q6_Vhf_vmax_VhfVhf(vmax_hf0, Q6_V_vand_VV(vh0, v_abs_f16));
        vmax_hf1 = Q6_Vhf_vmax_VhfVhf(vmax_hf1, Q6_V_vand_VV(vh1, v_abs_f16));
        vmax_hf2 = Q6_Vhf_vmax_VhfVhf(vmax_hf2, Q6_V_vand_VV(vh2, v_abs_f16));
        vmax_hf3 = Q6_Vhf_vmax_VhfVhf(vmax_hf3, Q6_V_vand_VV(vh3, v_abs_f16));
    }
    if (c_end_full < k_end && c_end_full < k_valid) {
        const uint32_t c     = c_end_full;
        const uint32_t rem_b = (k_valid - c) * sizeof(__fp16);
        HVX_VectorPred mask  = Q6_Q_vsetq2_R(rem_b);
        HVX_Vector vh0 = Q6_V_vmux_QVV(mask, hvx_vmem(p0 + c), Q6_V_vzero());
        HVX_Vector vh1 = Q6_V_vmux_QVV(mask, hvx_vmem(p1 + c), Q6_V_vzero());
        HVX_Vector vh2 = Q6_V_vmux_QVV(mask, hvx_vmem(p2 + c), Q6_V_vzero());
        HVX_Vector vh3 = Q6_V_vmux_QVV(mask, hvx_vmem(p3 + c), Q6_V_vzero());
        vmax_hf0 = Q6_Vhf_vmax_VhfVhf(vmax_hf0, Q6_V_vand_VV(vh0, v_abs_f16));
        vmax_hf1 = Q6_Vhf_vmax_VhfVhf(vmax_hf1, Q6_V_vand_VV(vh1, v_abs_f16));
        vmax_hf2 = Q6_Vhf_vmax_VhfVhf(vmax_hf2, Q6_V_vand_VV(vh2, v_abs_f16));
        vmax_hf3 = Q6_Vhf_vmax_VhfVhf(vmax_hf3, Q6_V_vand_VV(vh3, v_abs_f16));
    }

    vmax_hf0 = Q6_Vhf_vmax_VhfVhf(vmax_hf0, Q6_V_vror_VR(vmax_hf0, 64));
    vmax_hf1 = Q6_Vhf_vmax_VhfVhf(vmax_hf1, Q6_V_vror_VR(vmax_hf1, 64));
    vmax_hf2 = Q6_Vhf_vmax_VhfVhf(vmax_hf2, Q6_V_vror_VR(vmax_hf2, 64));
    vmax_hf3 = Q6_Vhf_vmax_VhfVhf(vmax_hf3, Q6_V_vror_VR(vmax_hf3, 64));

    HVX_Vector vmax0 = (valid_rows > 0) ? hvx_vec_reduce_max_f32(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(vmax_hf0), v_one_f16)))) : Q6_V_vzero();
    HVX_Vector vmax1 = (valid_rows > 1) ? hvx_vec_reduce_max_f32(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(vmax_hf1), v_one_f16)))) : Q6_V_vzero();
    HVX_Vector vmax2 = (valid_rows > 2) ? hvx_vec_reduce_max_f32(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(vmax_hf2), v_one_f16)))) : Q6_V_vzero();
    HVX_Vector vmax3 = (valid_rows > 3) ? hvx_vec_reduce_max_f32(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(vmax_hf3), v_one_f16)))) : Q6_V_vzero();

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

    HVX_Vector v_inv0_qf = hvx_vec_f32_to_qf32(Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(vmax0, v_eps), hvx_vec_mul_f32_f32(hvx_vec_inverse_f32(vmax0), v_127), Q6_V_vzero()));
    HVX_Vector v_inv1_qf = hvx_vec_f32_to_qf32(Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(vmax1, v_eps), hvx_vec_mul_f32_f32(hvx_vec_inverse_f32(vmax1), v_127), Q6_V_vzero()));
    HVX_Vector v_inv2_qf = hvx_vec_f32_to_qf32(Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(vmax2, v_eps), hvx_vec_mul_f32_f32(hvx_vec_inverse_f32(vmax2), v_127), Q6_V_vzero()));
    HVX_Vector v_inv3_qf = hvx_vec_f32_to_qf32(Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(vmax3, v_eps), hvx_vec_mul_f32_f32(hvx_vec_inverse_f32(vmax3), v_127), Q6_V_vzero()));

    const HVX_Vector v_min_u8  = Q6_Vh_vsplat_R(1);
    const HVX_Vector v_max_u8  = Q6_Vh_vsplat_R(255);

    for (uint32_t c = k_start; c < c_end_full; c += 64) {
        HVX_Vector vh0 = hvx_vmem(p0 + c);
        HVX_Vector vh1 = hvx_vmem(p1 + c);
        HVX_Vector vh2 = hvx_vmem(p2 + c);
        HVX_Vector vh3 = hvx_vmem(p3 + c);
        quantize_f16_quad_step_to_u8_sm(tile_row_base, c >> 5, rg, vh0, vh1, vh2, vh3, v_inv0_qf, v_inv1_qf, v_inv2_qf, v_inv3_qf, v_one_f16, v_min_u8, v_max_u8);
    }
    for (uint32_t c = c_end_full; c < k_end; c += 64) {
        HVX_Vector vh0 = Q6_V_vzero();
        HVX_Vector vh1 = Q6_V_vzero();
        HVX_Vector vh2 = Q6_V_vzero();
        HVX_Vector vh3 = Q6_V_vzero();
        if (c < k_valid) {
            uint32_t rem_b      = (k_valid - c) * sizeof(__fp16);
            HVX_VectorPred mask = Q6_Q_vsetq2_R(rem_b);
            vh0 = Q6_V_vmux_QVV(mask, hvx_vmem(p0 + c), Q6_V_vzero());
            vh1 = Q6_V_vmux_QVV(mask, hvx_vmem(p1 + c), Q6_V_vzero());
            vh2 = Q6_V_vmux_QVV(mask, hvx_vmem(p2 + c), Q6_V_vzero());
            vh3 = Q6_V_vmux_QVV(mask, hvx_vmem(p3 + c), Q6_V_vzero());
        }
        quantize_f16_quad_step_to_u8_sm(tile_row_base, c >> 5, rg, vh0, vh1, vh2, vh3, v_inv0_qf, v_inv1_qf, v_inv2_qf, v_inv3_qf, v_one_f16, v_min_u8, v_max_u8);
    }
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

static inline void hvx_w8a8_fwht_stage_quad_qf(HVX_VectorPair * p01, HVX_VectorPair * p23, int32_t b) {
    HVX_VectorPair t01 = Q6_W_vshuff_VVR(Q6_V_hi_W(*p01), Q6_V_lo_W(*p01), b);
    HVX_VectorPair t23 = Q6_W_vshuff_VVR(Q6_V_hi_W(*p23), Q6_V_lo_W(*p23), b);
    HVX_Vector s01 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(t01), Q6_V_hi_W(t01));
    HVX_Vector d01 = Q6_Vqf32_vsub_Vqf32Vqf32(Q6_V_lo_W(t01), Q6_V_hi_W(t01));
    HVX_Vector s23 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(t23), Q6_V_hi_W(t23));
    HVX_Vector d23 = Q6_Vqf32_vsub_Vqf32Vqf32(Q6_V_lo_W(t23), Q6_V_hi_W(t23));
    *p01 = Q6_W_vshuff_VVR(d01, s01, b);
    *p23 = Q6_W_vshuff_VVR(d23, s23, b);
}

static inline void hvx_w8a8_fwht32_quad_qf(
        HVX_Vector v0, HVX_Vector v1, HVX_Vector v2, HVX_Vector v3,
        HVX_Vector * y0, HVX_Vector * y1, HVX_Vector * y2, HVX_Vector * y3) {
    HVX_VectorPair p01 = Q6_W_vcombine_VV(v1, v0);
    HVX_VectorPair p23 = Q6_W_vcombine_VV(v3, v2);
    hvx_w8a8_fwht_stage_quad_qf(&p01, &p23, 4);
    hvx_w8a8_fwht_stage_quad_qf(&p01, &p23, 8);
    hvx_w8a8_fwht_stage_quad_qf(&p01, &p23, 16);
    hvx_w8a8_fwht_stage_quad_qf(&p01, &p23, 32);
    hvx_w8a8_fwht_stage_quad_qf(&p01, &p23, 64);
    *y0 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p01));
    *y1 = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(p01));
    *y2 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p23));
    *y3 = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(p23));
}

static __attribute__((noinline)) void quantize_act_superblock_quad_f32_to_u8_sm_2k_fwht32(
        uint8_t * restrict tile_row_base,
        float * restrict d_a_out,
        float * p0,
        float * p1,
        float * p2,
        float * p3,
        uint32_t rg,
        uint32_t k_start,
        uint32_t valid_rows) {

    float   * p0_base       = p0 + k_start;
    float   * p1_base       = p1 + k_start;
    float   * p2_base       = p2 + k_start;
    float   * p3_base       = p3 + k_start;
    uint8_t * tile_dst_base = tile_row_base + (size_t) (k_start >> 5) * HTP_MM_HMX_TILE_SIZE;

    assert(hex_is_aligned(p0_base, 128));
    assert(hex_is_aligned(p1_base, 128));
    assert(hex_is_aligned(p2_base, 128));
    assert(hex_is_aligned(p3_base, 128));

    const HVX_Vector v_rs_f32 = *(const HVX_Vector *) hmx_w8a8_fwht32_rs_f32;
    HVX_Vector vmax0 = Q6_V_vzero();
    HVX_Vector vmax1 = Q6_V_vzero();
    HVX_Vector vmax2 = Q6_V_vzero();
    HVX_Vector vmax3 = Q6_V_vzero();

    // Fuse FWHT-32 with vmax reduction and write rotated floats back for pass 2.
    if (valid_rows == 1) {
        for (uint32_t kt = 0; kt < HTP_MM_HMX_W8A8_KGROUP_TILES; kt += 4) {
            const uint32_t off = kt * 32;
            HVX_Vector vx0 = Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p0_base + off + 0),  v_rs_f32);
            HVX_Vector vx1 = Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p0_base + off + 32), v_rs_f32);
            HVX_Vector vx2 = Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p0_base + off + 64), v_rs_f32);
            HVX_Vector vx3 = Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p0_base + off + 96), v_rs_f32);
            HVX_Vector y0, y1, y2, y3;
            hvx_w8a8_fwht32_quad_qf(vx0, vx1, vx2, vx3, &y0, &y1, &y2, &y3);
            vmax0 = Q6_Vsf_vmax_VsfVsf(vmax0, hvx_vec_abs_f32(y0));
            vmax0 = Q6_Vsf_vmax_VsfVsf(vmax0, hvx_vec_abs_f32(y1));
            vmax0 = Q6_Vsf_vmax_VsfVsf(vmax0, hvx_vec_abs_f32(y2));
            vmax0 = Q6_Vsf_vmax_VsfVsf(vmax0, hvx_vec_abs_f32(y3));
            hvx_vmem(p0_base + off + 0)  = y0;
            hvx_vmem(p0_base + off + 32) = y1;
            hvx_vmem(p0_base + off + 64) = y2;
            hvx_vmem(p0_base + off + 96) = y3;
        }
    } else if (valid_rows == 4) {
        for (uint32_t kt = 0; kt < HTP_MM_HMX_W8A8_KGROUP_TILES; ++kt) {
            const uint32_t off = kt * 32;
            HVX_Vector vx0 = Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p0_base + off), v_rs_f32);
            HVX_Vector vx1 = Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p1_base + off), v_rs_f32);
            HVX_Vector vx2 = Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p2_base + off), v_rs_f32);
            HVX_Vector vx3 = Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p3_base + off), v_rs_f32);
            HVX_Vector y0, y1, y2, y3;
            hvx_w8a8_fwht32_quad_qf(vx0, vx1, vx2, vx3, &y0, &y1, &y2, &y3);
            vmax0 = Q6_Vsf_vmax_VsfVsf(vmax0, hvx_vec_abs_f32(y0));
            vmax1 = Q6_Vsf_vmax_VsfVsf(vmax1, hvx_vec_abs_f32(y1));
            vmax2 = Q6_Vsf_vmax_VsfVsf(vmax2, hvx_vec_abs_f32(y2));
            vmax3 = Q6_Vsf_vmax_VsfVsf(vmax3, hvx_vec_abs_f32(y3));
            hvx_vmem(p0_base + off) = y0;
            hvx_vmem(p1_base + off) = y1;
            hvx_vmem(p2_base + off) = y2;
            hvx_vmem(p3_base + off) = y3;
        }
    } else if (valid_rows == 2) {
        for (uint32_t kt = 0; kt < HTP_MM_HMX_W8A8_KGROUP_TILES; ++kt) {
            const uint32_t off = kt * 32;
            HVX_Vector vx0 = Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p0_base + off), v_rs_f32);
            HVX_Vector vx1 = Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p1_base + off), v_rs_f32);
            HVX_VectorPair r01 = hvx_w8a8_fwht32_pair_qf(vx0, vx1);
            HVX_Vector y0 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(r01));
            HVX_Vector y1 = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(r01));
            vmax0 = Q6_Vsf_vmax_VsfVsf(vmax0, hvx_vec_abs_f32(y0));
            vmax1 = Q6_Vsf_vmax_VsfVsf(vmax1, hvx_vec_abs_f32(y1));
            hvx_vmem(p0_base + off) = y0;
            hvx_vmem(p1_base + off) = y1;
        }
    } else {
        for (uint32_t kt = 0; kt < HTP_MM_HMX_W8A8_KGROUP_TILES; ++kt) {
            const uint32_t off = kt * 32;
            HVX_Vector vx0 = Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p0_base + off), v_rs_f32);
            HVX_Vector vx1 = Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p1_base + off), v_rs_f32);
            HVX_Vector vx2 = Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p2_base + off), v_rs_f32);
            HVX_Vector y0, y1, y2, y3;
            hvx_w8a8_fwht32_quad_qf(vx0, vx1, vx2, vx2, &y0, &y1, &y2, &y3);
            vmax0 = Q6_Vsf_vmax_VsfVsf(vmax0, hvx_vec_abs_f32(y0));
            vmax1 = Q6_Vsf_vmax_VsfVsf(vmax1, hvx_vec_abs_f32(y1));
            vmax2 = Q6_Vsf_vmax_VsfVsf(vmax2, hvx_vec_abs_f32(y2));
            hvx_vmem(p0_base + off) = y0;
            hvx_vmem(p1_base + off) = y1;
            hvx_vmem(p2_base + off) = y2;
        }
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
    for (uint32_t step = 0; step < HTP_MM_HMX_W8A8_KGROUP_TILES / 2; ++step) {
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

    for (uint32_t kt = 0; kt < HTP_MM_HMX_W8A8_KGROUP_TILES; ++kt) {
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

static __attribute__((noinline)) void hvx_w8a8_fwht32_rows_f32_range(
        uint8_t * restrict curr_buf,
        size_t row_bytes,
        uint32_t valid_rows,
        uint32_t k_start,
        uint32_t k_end,
        uint32_t k_valid) {
    float * p0 = (float *) curr_buf;
    float * p1 = (valid_rows > 1) ? (float *) (curr_buf + 1 * row_bytes) : p0;
    float * p2 = (valid_rows > 2) ? (float *) (curr_buf + 2 * row_bytes) : p0;
    float * p3 = (valid_rows > 3) ? (float *) (curr_buf + 3 * row_bytes) : p0;

    const HVX_Vector v_rs_f32 = *(const HVX_Vector *) hmx_w8a8_fwht32_rs_f32;
    const uint32_t c_end_full = (k_end <= k_valid) ? k_end
                              : ((k_valid > k_start) ? (k_start + ((k_valid - k_start) & ~31u)) : k_start);
    for (uint32_t c = k_start; c < c_end_full; c += 32) {
        HVX_Vector vx0 = Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p0 + c), v_rs_f32);
        HVX_Vector vx1 = Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p1 + c), v_rs_f32);
        HVX_VectorPair r01 = hvx_w8a8_fwht32_pair_qf(vx0, vx1);
        if (valid_rows > 2) {
            HVX_Vector vx2 = Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p2 + c), v_rs_f32);
            HVX_Vector vx3 = Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p3 + c), v_rs_f32);
            HVX_VectorPair r23 = hvx_w8a8_fwht32_pair_qf(vx2, vx3);
            hvx_vmem(p2 + c) = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(r23));
            if (valid_rows > 3) {
                hvx_vmem(p3 + c) = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(r23));
            }
        }
        hvx_vmem(p0 + c) = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(r01));
        if (valid_rows > 1) {
            hvx_vmem(p1 + c) = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(r01));
        }
    }
    for (uint32_t c = c_end_full; c < k_end; c += 32) {
        HVX_Vector vx0 = Q6_V_vzero();
        HVX_Vector vx1 = Q6_V_vzero();
        HVX_Vector vx2 = Q6_V_vzero();
        HVX_Vector vx3 = Q6_V_vzero();
        if (c < k_valid) {
            HVX_VectorPred mask = Q6_Q_vsetq2_R((k_valid - c) * sizeof(float));
            vx0 = Q6_Vqf32_vmpy_VsfVsf(Q6_V_vmux_QVV(mask, hvx_vmem(p0 + c), Q6_V_vzero()), v_rs_f32);
            vx1 = Q6_Vqf32_vmpy_VsfVsf(Q6_V_vmux_QVV(mask, hvx_vmem(p1 + c), Q6_V_vzero()), v_rs_f32);
            vx2 = Q6_Vqf32_vmpy_VsfVsf(Q6_V_vmux_QVV(mask, hvx_vmem(p2 + c), Q6_V_vzero()), v_rs_f32);
            vx3 = Q6_Vqf32_vmpy_VsfVsf(Q6_V_vmux_QVV(mask, hvx_vmem(p3 + c), Q6_V_vzero()), v_rs_f32);
        }
        HVX_VectorPair r01 = hvx_w8a8_fwht32_pair_qf(vx0, vx1);
        if (valid_rows > 2) {
            HVX_VectorPair r23 = hvx_w8a8_fwht32_pair_qf(vx2, vx3);
            hvx_vmem(p2 + c) = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(r23));
            if (valid_rows > 3) {
                hvx_vmem(p3 + c) = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(r23));
            }
        }
        hvx_vmem(p0 + c) = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(r01));
        if (valid_rows > 1) {
            hvx_vmem(p1 + c) = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(r01));
        }
    }
}

static inline HVX_VectorPair hvx_w8a8_fwht_stage_pair_qf16(HVX_Vector v0, HVX_Vector v1, int32_t b) {
    HVX_VectorPair p = Q6_W_vshuff_VVR(v1, v0, b);
    HVX_Vector s = Q6_Vqf16_vadd_Vqf16Vqf16(Q6_V_lo_W(p), Q6_V_hi_W(p));
    HVX_Vector d = Q6_Vqf16_vsub_Vqf16Vqf16(Q6_V_lo_W(p), Q6_V_hi_W(p));
    return Q6_W_vshuff_VVR(d, s, b);
}

// Four independent 32-point FWHTs in qf16 across two 64-element f16 vectors, pre-scaled by v_quarter (0.25).
static inline HVX_VectorPair hvx_w8a8_fwht32_pair_qf16(HVX_Vector v0_hf, HVX_Vector v1_hf, HVX_Vector v_quarter) {
    HVX_Vector v0 = Q6_Vqf16_vmpy_VhfVhf(v0_hf, v_quarter);
    HVX_Vector v1 = Q6_Vqf16_vmpy_VhfVhf(v1_hf, v_quarter);
    HVX_VectorPair p;
    p = hvx_w8a8_fwht_stage_pair_qf16(v0, v1, 2);
    p = hvx_w8a8_fwht_stage_pair_qf16(Q6_V_lo_W(p), Q6_V_hi_W(p), 4);
    p = hvx_w8a8_fwht_stage_pair_qf16(Q6_V_lo_W(p), Q6_V_hi_W(p), 8);
    p = hvx_w8a8_fwht_stage_pair_qf16(Q6_V_lo_W(p), Q6_V_hi_W(p), 16);
    p = hvx_w8a8_fwht_stage_pair_qf16(Q6_V_lo_W(p), Q6_V_hi_W(p), 32);
    return Q6_W_vcombine_VV(Q6_Vhf_equals_Vqf16(Q6_V_hi_W(p)), Q6_Vhf_equals_Vqf16(Q6_V_lo_W(p)));
}

static inline void hvx_w8a8_fwht_stage_quad_qf16(HVX_VectorPair * p01, HVX_VectorPair * p23, int32_t b) {
    HVX_VectorPair t01 = Q6_W_vshuff_VVR(Q6_V_hi_W(*p01), Q6_V_lo_W(*p01), b);
    HVX_VectorPair t23 = Q6_W_vshuff_VVR(Q6_V_hi_W(*p23), Q6_V_lo_W(*p23), b);
    HVX_Vector s01 = Q6_Vqf16_vadd_Vqf16Vqf16(Q6_V_lo_W(t01), Q6_V_hi_W(t01));
    HVX_Vector d01 = Q6_Vqf16_vsub_Vqf16Vqf16(Q6_V_lo_W(t01), Q6_V_hi_W(t01));
    HVX_Vector s23 = Q6_Vqf16_vadd_Vqf16Vqf16(Q6_V_lo_W(t23), Q6_V_hi_W(t23));
    HVX_Vector d23 = Q6_Vqf16_vsub_Vqf16Vqf16(Q6_V_lo_W(t23), Q6_V_hi_W(t23));
    *p01 = Q6_W_vshuff_VVR(d01, s01, b);
    *p23 = Q6_W_vshuff_VVR(d23, s23, b);
}

static inline void hvx_w8a8_fwht32_quad_qf16(
        HVX_Vector v0_hf, HVX_Vector v1_hf, HVX_Vector v2_hf, HVX_Vector v3_hf, HVX_Vector v_quarter,
        HVX_Vector * y0, HVX_Vector * y1, HVX_Vector * y2, HVX_Vector * y3) {
    HVX_Vector v0 = Q6_Vqf16_vmpy_VhfVhf(v0_hf, v_quarter);
    HVX_Vector v1 = Q6_Vqf16_vmpy_VhfVhf(v1_hf, v_quarter);
    HVX_Vector v2 = Q6_Vqf16_vmpy_VhfVhf(v2_hf, v_quarter);
    HVX_Vector v3 = Q6_Vqf16_vmpy_VhfVhf(v3_hf, v_quarter);
    HVX_VectorPair p01 = Q6_W_vcombine_VV(v1, v0);
    HVX_VectorPair p23 = Q6_W_vcombine_VV(v3, v2);
    hvx_w8a8_fwht_stage_quad_qf16(&p01, &p23, 2);
    hvx_w8a8_fwht_stage_quad_qf16(&p01, &p23, 4);
    hvx_w8a8_fwht_stage_quad_qf16(&p01, &p23, 8);
    hvx_w8a8_fwht_stage_quad_qf16(&p01, &p23, 16);
    hvx_w8a8_fwht_stage_quad_qf16(&p01, &p23, 32);
    *y0 = Q6_Vhf_equals_Vqf16(Q6_V_lo_W(p01));
    *y1 = Q6_Vhf_equals_Vqf16(Q6_V_hi_W(p01));
    *y2 = Q6_Vhf_equals_Vqf16(Q6_V_lo_W(p23));
    *y3 = Q6_Vhf_equals_Vqf16(Q6_V_hi_W(p23));
}

static __attribute__((noinline)) void quantize_act_superblock_quad_f16_to_u8_sm_2k_fwht32(
        uint8_t * restrict tile_row_base,
        float * restrict d_a_out,
        __fp16 * p0,
        __fp16 * p1,
        __fp16 * p2,
        __fp16 * p3,
        uint32_t rg,
        uint32_t k_start,
        uint32_t valid_rows) {

    __fp16  * p0_base       = p0 + k_start;
    __fp16  * p1_base       = p1 + k_start;
    __fp16  * p2_base       = p2 + k_start;
    __fp16  * p3_base       = p3 + k_start;
    uint8_t * tile_dst_base = tile_row_base + (size_t) (k_start >> 5) * HTP_MM_HMX_TILE_SIZE;

    assert(hex_is_aligned(p0_base, 128));
    assert(hex_is_aligned(p1_base, 128));
    assert(hex_is_aligned(p2_base, 128));
    assert(hex_is_aligned(p3_base, 128));

    const HVX_Vector v_one_f16     = hvx_vec_splat_f16(1.0f);
    const HVX_Vector v_quarter_f16 = *(const HVX_Vector *) hmx_w8a8_fwht32_rs_f16_quarter;
    const HVX_Vector v_abs_f16     = Q6_Vh_vsplat_R(0x7fff);
    HVX_Vector vmax_hf0 = Q6_V_vzero();
    HVX_Vector vmax_hf1 = Q6_V_vzero();
    HVX_Vector vmax_hf2 = Q6_V_vzero();
    HVX_Vector vmax_hf3 = Q6_V_vzero();

    if (valid_rows == 1) {
        for (uint32_t step = 0; step < HTP_MM_HMX_W8A8_KGROUP_TILES / 2; step += 4) {
            const uint32_t off = step * 64;
            HVX_Vector y0, y1, y2, y3;
            hvx_w8a8_fwht32_quad_qf16(
                hvx_vmem(p0_base + off),       hvx_vmem(p0_base + off + 64),
                hvx_vmem(p0_base + off + 128), hvx_vmem(p0_base + off + 192),
                v_quarter_f16, &y0, &y1, &y2, &y3);
            vmax_hf0 = Q6_Vhf_vmax_VhfVhf(vmax_hf0, Q6_V_vand_VV(y0, v_abs_f16));
            vmax_hf0 = Q6_Vhf_vmax_VhfVhf(vmax_hf0, Q6_V_vand_VV(y1, v_abs_f16));
            vmax_hf0 = Q6_Vhf_vmax_VhfVhf(vmax_hf0, Q6_V_vand_VV(y2, v_abs_f16));
            vmax_hf0 = Q6_Vhf_vmax_VhfVhf(vmax_hf0, Q6_V_vand_VV(y3, v_abs_f16));
            hvx_vmem(p0_base + off)       = y0;
            hvx_vmem(p0_base + off + 64)  = y1;
            hvx_vmem(p0_base + off + 128) = y2;
            hvx_vmem(p0_base + off + 192) = y3;
        }
    } else if (valid_rows == 4) {
        for (uint32_t step = 0; step < HTP_MM_HMX_W8A8_KGROUP_TILES / 2; ++step) {
            const uint32_t off = step * 64;
            HVX_Vector y0, y1, y2, y3;
            hvx_w8a8_fwht32_quad_qf16(
                hvx_vmem(p0_base + off), hvx_vmem(p1_base + off),
                hvx_vmem(p2_base + off), hvx_vmem(p3_base + off),
                v_quarter_f16, &y0, &y1, &y2, &y3);
            vmax_hf0 = Q6_Vhf_vmax_VhfVhf(vmax_hf0, Q6_V_vand_VV(y0, v_abs_f16));
            vmax_hf1 = Q6_Vhf_vmax_VhfVhf(vmax_hf1, Q6_V_vand_VV(y1, v_abs_f16));
            vmax_hf2 = Q6_Vhf_vmax_VhfVhf(vmax_hf2, Q6_V_vand_VV(y2, v_abs_f16));
            vmax_hf3 = Q6_Vhf_vmax_VhfVhf(vmax_hf3, Q6_V_vand_VV(y3, v_abs_f16));
            hvx_vmem(p0_base + off) = y0;
            hvx_vmem(p1_base + off) = y1;
            hvx_vmem(p2_base + off) = y2;
            hvx_vmem(p3_base + off) = y3;
        }
    } else if (valid_rows == 2) {
        for (uint32_t step = 0; step < HTP_MM_HMX_W8A8_KGROUP_TILES / 2; ++step) {
            const uint32_t off = step * 64;
            HVX_VectorPair r01 = hvx_w8a8_fwht32_pair_qf16(
                hvx_vmem(p0_base + off), hvx_vmem(p1_base + off), v_quarter_f16);
            HVX_Vector y0 = Q6_V_lo_W(r01);
            HVX_Vector y1 = Q6_V_hi_W(r01);
            vmax_hf0 = Q6_Vhf_vmax_VhfVhf(vmax_hf0, Q6_V_vand_VV(y0, v_abs_f16));
            vmax_hf1 = Q6_Vhf_vmax_VhfVhf(vmax_hf1, Q6_V_vand_VV(y1, v_abs_f16));
            hvx_vmem(p0_base + off) = y0;
            hvx_vmem(p1_base + off) = y1;
        }
    } else {
        for (uint32_t step = 0; step < HTP_MM_HMX_W8A8_KGROUP_TILES / 2; ++step) {
            const uint32_t off = step * 64;
            HVX_Vector vh2 = hvx_vmem(p2_base + off);
            HVX_Vector y0, y1, y2, y3;
            hvx_w8a8_fwht32_quad_qf16(
                hvx_vmem(p0_base + off), hvx_vmem(p1_base + off), vh2, vh2,
                v_quarter_f16, &y0, &y1, &y2, &y3);
            vmax_hf0 = Q6_Vhf_vmax_VhfVhf(vmax_hf0, Q6_V_vand_VV(y0, v_abs_f16));
            vmax_hf1 = Q6_Vhf_vmax_VhfVhf(vmax_hf1, Q6_V_vand_VV(y1, v_abs_f16));
            vmax_hf2 = Q6_Vhf_vmax_VhfVhf(vmax_hf2, Q6_V_vand_VV(y2, v_abs_f16));
            hvx_vmem(p0_base + off) = y0;
            hvx_vmem(p1_base + off) = y1;
            hvx_vmem(p2_base + off) = y2;
        }
    }

    vmax_hf0 = Q6_Vhf_vmax_VhfVhf(vmax_hf0, Q6_V_vror_VR(vmax_hf0, 64));
    vmax_hf1 = Q6_Vhf_vmax_VhfVhf(vmax_hf1, Q6_V_vror_VR(vmax_hf1, 64));
    vmax_hf2 = Q6_Vhf_vmax_VhfVhf(vmax_hf2, Q6_V_vror_VR(vmax_hf2, 64));
    vmax_hf3 = Q6_Vhf_vmax_VhfVhf(vmax_hf3, Q6_V_vror_VR(vmax_hf3, 64));

    HVX_Vector vmax0 = (valid_rows > 0) ? hvx_vec_reduce_max_f32(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(vmax_hf0), v_one_f16)))) : Q6_V_vzero();
    HVX_Vector vmax1 = (valid_rows > 1) ? hvx_vec_reduce_max_f32(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(vmax_hf1), v_one_f16)))) : Q6_V_vzero();
    HVX_Vector vmax2 = (valid_rows > 2) ? hvx_vec_reduce_max_f32(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(vmax_hf2), v_one_f16)))) : Q6_V_vzero();
    HVX_Vector vmax3 = (valid_rows > 3) ? hvx_vec_reduce_max_f32(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(vmax_hf3), v_one_f16)))) : Q6_V_vzero();

    // Compensate the 0.25f pre-scale directly in d_a_out (4.0f / 127.0f).
    const HVX_Vector v_scale_out = hvx_vec_splat_f32(4.0f / 127.0f);
    const HVX_Vector v_127       = hvx_vec_splat_f32(127.0f);
    const HVX_Vector v_eps       = hvx_vec_splat_f32(1e-30f);

    HVX_Vector vd0 = hvx_vec_mul_f32_f32(vmax0, v_scale_out);
    HVX_Vector vd1 = hvx_vec_mul_f32_f32(vmax1, v_scale_out);
    HVX_Vector vd2 = hvx_vec_mul_f32_f32(vmax2, v_scale_out);
    HVX_Vector vd3 = hvx_vec_mul_f32_f32(vmax3, v_scale_out);
    HVX_Vector v_d02   = Q6_V_lo_W(Q6_W_vshuff_VVR(vd2, vd0, -4));
    HVX_Vector v_d13   = Q6_V_lo_W(Q6_W_vshuff_VVR(vd3, vd1, -4));
    HVX_Vector v_d0123 = Q6_V_lo_W(Q6_W_vshuff_VVR(v_d13, v_d02, -4));
    hvx_vec_store_u(d_a_out, 4 * sizeof(float), v_d0123);

    HVX_Vector v_inv0_qf = hvx_vec_f32_to_qf32(Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(vmax0, v_eps), hvx_vec_mul_f32_f32(hvx_vec_inverse_f32(vmax0), v_127), Q6_V_vzero()));
    HVX_Vector v_inv1_qf = hvx_vec_f32_to_qf32(Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(vmax1, v_eps), hvx_vec_mul_f32_f32(hvx_vec_inverse_f32(vmax1), v_127), Q6_V_vzero()));
    HVX_Vector v_inv2_qf = hvx_vec_f32_to_qf32(Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(vmax2, v_eps), hvx_vec_mul_f32_f32(hvx_vec_inverse_f32(vmax2), v_127), Q6_V_vzero()));
    HVX_Vector v_inv3_qf = hvx_vec_f32_to_qf32(Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(vmax3, v_eps), hvx_vec_mul_f32_f32(hvx_vec_inverse_f32(vmax3), v_127), Q6_V_vzero()));

    const HVX_Vector v_min_u8  = Q6_Vh_vsplat_R(1);
    const HVX_Vector v_max_u8  = Q6_Vh_vsplat_R(255);

    for (uint32_t step = 0; step < HTP_MM_HMX_W8A8_KGROUP_TILES / 2; ++step) {
        const uint32_t off = step * 64;
        HVX_Vector vh0 = hvx_vmem(p0_base + off);
        HVX_Vector vh1 = hvx_vmem(p1_base + off);
        HVX_Vector vh2 = hvx_vmem(p2_base + off);
        HVX_Vector vh3 = hvx_vmem(p3_base + off);
        quantize_f16_quad_step_to_u8_sm(tile_dst_base, step * 2, rg, vh0, vh1, vh2, vh3,
                                        v_inv0_qf, v_inv1_qf, v_inv2_qf, v_inv3_qf,
                                        v_one_f16, v_min_u8, v_max_u8);
    }
}

static __attribute__((noinline)) void hvx_w8a8_fwht32_rows_f16_range(
        uint8_t * restrict curr_buf,
        size_t row_bytes,
        uint32_t valid_rows,
        uint32_t k_start,
        uint32_t k_end,
        uint32_t k_valid) {
    const HVX_Vector v_quarter = *(const HVX_Vector *) hmx_w8a8_fwht32_rs_f16_quarter;
    __fp16 * p0 = (__fp16 *) curr_buf;
    __fp16 * p1 = (valid_rows > 1) ? (__fp16 *) (curr_buf + 1 * row_bytes) : p0;
    __fp16 * p2 = (valid_rows > 2) ? (__fp16 *) (curr_buf + 2 * row_bytes) : p0;
    __fp16 * p3 = (valid_rows > 3) ? (__fp16 *) (curr_buf + 3 * row_bytes) : p0;

    const uint32_t c_end_full = (k_end <= k_valid) ? k_end
                              : ((k_valid > k_start) ? (k_start + ((k_valid - k_start) & ~63u)) : k_start);
    for (uint32_t c = k_start; c < c_end_full; c += 64) {
        HVX_VectorPair r01 = hvx_w8a8_fwht32_pair_qf16(hvx_vmem(p0 + c), hvx_vmem(p1 + c), v_quarter);
        if (valid_rows > 2) {
            HVX_VectorPair r23 = hvx_w8a8_fwht32_pair_qf16(hvx_vmem(p2 + c), hvx_vmem(p3 + c), v_quarter);
            hvx_vmem(p2 + c) = Q6_V_lo_W(r23);
            if (valid_rows > 3) {
                hvx_vmem(p3 + c) = Q6_V_hi_W(r23);
            }
        }
        hvx_vmem(p0 + c) = Q6_V_lo_W(r01);
        if (valid_rows > 1) {
            hvx_vmem(p1 + c) = Q6_V_hi_W(r01);
        }
    }
    for (uint32_t c = c_end_full; c < k_end; c += 64) {
        HVX_Vector vh0 = Q6_V_vzero();
        HVX_Vector vh1 = Q6_V_vzero();
        HVX_Vector vh2 = Q6_V_vzero();
        HVX_Vector vh3 = Q6_V_vzero();
        if (c < k_valid) {
            HVX_VectorPred mask = Q6_Q_vsetq2_R((k_valid - c) * sizeof(__fp16));
            vh0 = Q6_V_vmux_QVV(mask, hvx_vmem(p0 + c), Q6_V_vzero());
            vh1 = Q6_V_vmux_QVV(mask, hvx_vmem(p1 + c), Q6_V_vzero());
            vh2 = Q6_V_vmux_QVV(mask, hvx_vmem(p2 + c), Q6_V_vzero());
            vh3 = Q6_V_vmux_QVV(mask, hvx_vmem(p3 + c), Q6_V_vzero());
        }
        HVX_VectorPair r01 = hvx_w8a8_fwht32_pair_qf16(vh0, vh1, v_quarter);
        if (valid_rows > 2) {
            HVX_VectorPair r23 = hvx_w8a8_fwht32_pair_qf16(vh2, vh3, v_quarter);
            hvx_vmem(p2 + c) = Q6_V_lo_W(r23);
            if (valid_rows > 3) {
                hvx_vmem(p3 + c) = Q6_V_hi_W(r23);
            }
        }
        hvx_vmem(p0 + c) = Q6_V_lo_W(r01);
        if (valid_rows > 1) {
            hvx_vmem(p1 + c) = Q6_V_hi_W(r01);
        }
    }
}

static __attribute__((noinline)) void quantize_act_step_rows_f16_w8a8(
        uint8_t * restrict vtcm_act_dst,
        float * restrict vtcm_act_scales,
        uint8_t * restrict curr_buf,
        size_t row_bytes,
        uint32_t r,
        uint32_t valid_rows,
        uint32_t mc_pad,
        uint32_t n_k_tiles,
        uint32_t n_groups,
        uint32_t k_valid,
        bool use_fwht) {
    const uint32_t r0 = r >> 6;
    const uint32_t rg = (r & 63u) >> 2;
    uint8_t * tile_row_base = vtcm_act_dst + (size_t) r0 * n_k_tiles * HTP_MM_HMX_TILE_SIZE;
    if (valid_rows == 0) {
        const HVX_Vector v_zero = Q6_V_vzero();
        const HVX_Vector v_zp   = Q6_Vb_vsplat_R(0x80);
        for (uint32_t g = 0; g < n_groups; ++g) {
            hvx_vec_store_u(vtcm_act_scales + (size_t) g * mc_pad + r, 4 * sizeof(float), v_zero);
        }
        for (uint32_t kt = 0; kt < n_k_tiles; ++kt) {
            ((HVX_Vector *) (tile_row_base + (size_t) kt * HTP_MM_HMX_TILE_SIZE))[rg] = v_zp;
        }
    } else {
        const uint32_t k_block = n_k_tiles << 5;
        __fp16 * p0 = (__fp16 *) curr_buf;
        __fp16 * p1 = (valid_rows > 1) ? (__fp16 *) (curr_buf + 1 * row_bytes) : p0;
        __fp16 * p2 = (valid_rows > 2) ? (__fp16 *) (curr_buf + 2 * row_bytes) : p0;
        __fp16 * p3 = (valid_rows > 3) ? (__fp16 *) (curr_buf + 3 * row_bytes) : p0;
        for (uint32_t g = 0; g < n_groups; ++g) {
            const uint32_t k_start = g * HTP_MM_HMX_W8A8_KGROUP;
            const uint32_t k_group = (g + 1u < n_groups) ? HTP_MM_HMX_W8A8_KGROUP : (k_block - k_start);
            float * d_a_out = vtcm_act_scales + (size_t) g * mc_pad + r;
            if (k_group == HTP_MM_HMX_W8A8_KGROUP && k_start + HTP_MM_HMX_W8A8_KGROUP <= k_valid) {
                if (use_fwht) {
                    quantize_act_superblock_quad_f16_to_u8_sm_2k_fwht32(tile_row_base, d_a_out, p0, p1, p2, p3, rg, k_start, valid_rows);
                } else {
                    quantize_act_superblock_quad_f16_to_u8_sm_2k(tile_row_base, d_a_out, p0, p1, p2, p3, rg, k_start, valid_rows);
                }
            } else {
                uint32_t k_valid_eff = k_valid;
                if (use_fwht) {
                    hvx_w8a8_fwht32_rows_f16_range(curr_buf, row_bytes, valid_rows, k_start, k_start + k_group, k_valid);
                    k_valid_eff = k_start + k_group;
                }
                quantize_act_superblock_quad_f16_to_u8_sm(tile_row_base, d_a_out, p0, p1, p2, p3, rg, k_start, k_group, k_valid_eff, valid_rows);
                if (use_fwht) {
                    for (uint32_t s = 0; s < 4; ++s) {
                        d_a_out[s] *= 4.0f;
                    }
                }
            }
        }
    }
}

static __attribute__((noinline)) void quantize_act_step_rows_f32_w8a8(
        uint8_t * restrict vtcm_act_dst,
        float * restrict vtcm_act_scales,
        uint8_t * restrict curr_buf,
        size_t row_bytes,
        uint32_t r,
        uint32_t valid_rows,
        uint32_t mc_pad,
        uint32_t n_k_tiles,
        uint32_t n_groups,
        uint32_t k_valid,
        bool use_fwht) {
    const uint32_t r0 = r >> 6;
    const uint32_t rg = (r & 63u) >> 2;
    uint8_t * tile_row_base = vtcm_act_dst + (size_t) r0 * n_k_tiles * HTP_MM_HMX_TILE_SIZE;
    if (valid_rows == 0) {
        const HVX_Vector v_zero = Q6_V_vzero();
        const HVX_Vector v_zp   = Q6_Vb_vsplat_R(0x80);
        for (uint32_t g = 0; g < n_groups; ++g) {
            hvx_vec_store_u(vtcm_act_scales + (size_t) g * mc_pad + r, 4 * sizeof(float), v_zero);
        }
        for (uint32_t kt = 0; kt < n_k_tiles; ++kt) {
            ((HVX_Vector *) (tile_row_base + (size_t) kt * HTP_MM_HMX_TILE_SIZE))[rg] = v_zp;
        }
    } else {
        const uint32_t k_block = n_k_tiles << 5;
        float * p0 = (float *) curr_buf;
        float * p1 = (valid_rows > 1) ? (float *) (curr_buf + 1 * row_bytes) : p0;
        float * p2 = (valid_rows > 2) ? (float *) (curr_buf + 2 * row_bytes) : p0;
        float * p3 = (valid_rows > 3) ? (float *) (curr_buf + 3 * row_bytes) : p0;
        for (uint32_t g = 0; g < n_groups; ++g) {
            const uint32_t k_start = g * HTP_MM_HMX_W8A8_KGROUP;
            const uint32_t k_group = (g + 1u < n_groups) ? HTP_MM_HMX_W8A8_KGROUP : (k_block - k_start);
            float * d_a_out = vtcm_act_scales + (size_t) g * mc_pad + r;
            if (k_group == HTP_MM_HMX_W8A8_KGROUP && k_start + HTP_MM_HMX_W8A8_KGROUP <= k_valid) {
                if (use_fwht) {
                    quantize_act_superblock_quad_f32_to_u8_sm_2k_fwht32(tile_row_base, d_a_out, p0, p1, p2, p3, rg, k_start, valid_rows);
                } else {
                    quantize_act_superblock_quad_f32_to_u8_sm_2k(tile_row_base, d_a_out, p0, p1, p2, p3, rg, k_start, valid_rows);
                }
            } else {
                uint32_t k_valid_eff = k_valid;
                if (use_fwht) {
                    hvx_w8a8_fwht32_rows_f32_range(curr_buf, row_bytes, valid_rows, k_start, k_start + k_group, k_valid);
                    k_valid_eff = k_start + k_group;
                }
                quantize_act_superblock_quad_f32_to_u8_sm(tile_row_base, d_a_out, p0, p1, p2, p3, rg, k_start, k_group, k_valid_eff, valid_rows);
            }
        }
    }
}

// Core HMX W8A8 SM dot-product kernel over all superblocks g = 0..n_groups-1.
static void core_dot_chunk_w8a8_sm(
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
    const uint32_t tail_tiles = n_k_tiles - (n_groups - 1u) * HTP_MM_HMX_W8A8_KGROUP_TILES;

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
        const uint32_t kt_base        = g * HTP_MM_HMX_W8A8_KGROUP_TILES;
        const bool     is_tail        = (g + 1u == n_groups && tail_tiles < HTP_MM_HMX_W8A8_KGROUP_TILES);
        const uint32_t tiles_in_group = is_tail ? tail_tiles : HTP_MM_HMX_W8A8_KGROUP_TILES;
        const uint32_t a_rng          = hmx_act_sm_range(tiles_in_group);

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

        if (n_col_tiles & 1u) {
            const uint32_t  j       = n_col_tiles - 1u;
            const uint32_t  w_rng   = hmx_wt_b_range(tiles_in_group * HTP_MM_HMX_WEIGHT_B_TILE_SIZE);
            const uint8_t * wt_base = vtcm_weight_tiles + ((size_t) j * n_k_tiles + kt_base) * HTP_MM_HMX_WEIGHT_B_TILE_SIZE;
            const uint8_t * bias_hi = vtcm_weight_bias  + (((size_t) j * n_groups + g) * 2 + 0) * HTP_MM_HMX_BIAS_BANK_SIZE;
            const uint8_t * bias_lo = vtcm_weight_bias  + (((size_t) j * n_groups + g) * 2 + 1) * HTP_MM_HMX_BIAS_BANK_SIZE;

#if __HVX_ARCH__ >= 79
            hmx_load_bias_bank(bias_hi, 0);
            hmx_load_bias_bank(bias_lo, 1);
#endif

            for (uint32_t i = 0; i < n_row_tiles_64; ++i) {
                const uint8_t * act_base = vtcm_act + ((size_t) i * n_k_tiles + kt_base) * HTP_MM_HMX_TILE_SIZE;

                const size_t out_idx = (((size_t) g * n_row_tiles_64 + i) * n_col_tiles + j) * 2;
                uint8_t *    out_hi  = vtcm_out + (out_idx + 0) * HTP_MM_HMX_TILE_SIZE;
                uint8_t *    out_lo  = vtcm_out + (out_idx + 1) * HTP_MM_HMX_TILE_SIZE;

                asm volatile(HMX_CLRACC_INT() : : : "memory");
                asm volatile(HMX_LOAD_MPY_DEEP_U8_S8_CM("%0", "%1", "%2", "%3")
                             : : "r"(act_base), "r"(a_rng), "r"(wt_base), "r"(w_rng) : "memory");
#if __HVX_ARCH__ < 79
                hmx_load_bias_bank(bias_hi, 0);
#endif
                asm volatile(HMX_CVT_UB_ACC("%0") : : "r"(cvt_p_hi) : "memory");
                asm volatile(HMX_STORE_CVT_CM("%0", "%1") : : "r"(out_hi), "r"(out_cm_rng) : "memory");
#if __HVX_ARCH__ < 79
                hmx_load_bias_bank(bias_lo, 0);
#endif
                asm volatile(HMX_CVT_UB_ACC("%0") : : "r"(cvt_p_lo) : "memory");
                asm volatile(HMX_STORE_CVT_CM("%0", "%1") : : "r"(out_lo), "r"(out_cm_rng) : "memory");
            }
        }
    }
}

// Stage activation scales from VTCM to 128B-aligned L1D stack memory so scalar Rsf loads avoid VTCM stalls and SROA vextract spills.
static inline uint32_t (*stage_act_scales_to_l1d(
        uint32_t (* restrict dst)[32],
        const float * restrict vtcm_scales,
        size_t group_stride,
        uint32_t n_groups))[32] {
    asm("" : "+r"(dst));
    for (uint32_t g = 0; g < n_groups; ++g) {
        *(HVX_Vector *) dst[g] = hvx_vmem(vtcm_scales + g * group_stride);
    }
    return dst;
}

#define HMX_INT_FIN_ROW_NONE(acc_qf, row_idx, bias_base, bias_rb, c) \
    Q6_Vsf_equals_Vqf32(acc_qf)

#define HMX_INT_FIN_ROW_F16(acc_qf, row_idx, bias_base, bias_rb, c) \
    Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf((acc_qf), hmx_load_bias_f32_32_f16((bias_base) + (row_idx) * (bias_rb), (c))))

#define HMX_INT_FIN_ROW_F32(acc_qf, row_idx, bias_base, bias_rb, c) \
    Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf((acc_qf), hmx_load_bias_f32_32_f32((bias_base) + (row_idx) * (bias_rb), (c))))

#define HMX_INT_BIAS_ROW_none(bias, off) NULL
#define HMX_INT_BIAS_ROW_f16(bias, off)  ((const uint8_t *) (bias) + (off))
#define HMX_INT_BIAS_ROW_f32(bias, off)  ((const uint8_t *) (bias) + (off))

static inline HVX_Vector hmx_pack_f32_to_f16_bias_f16(
        HVX_Vector v_lo, HVX_Vector v_hi, const uint8_t * bias_row, size_t c) {
    const HVX_VectorPair vp_b = hmx_load_bias_f32_64_f16(bias_row, c);
    return hvx_vec_f32_to_f16_clamped(
            hvx_vec_add_f32_f32(v_lo, Q6_V_lo_W(vp_b)),
            hvx_vec_add_f32_f32(v_hi, Q6_V_hi_W(vp_b)));
}

static inline HVX_Vector hmx_pack_f32_to_f16_bias_f32(
        HVX_Vector v_lo, HVX_Vector v_hi, const uint8_t * bias_row, size_t c) {
    return hvx_vec_f32_to_f16_clamped(
            hvx_vec_add_f32_f32(v_lo, hmx_load_bias_f32_32_f32(bias_row, c)),
            hvx_vec_add_f32_f32(v_hi, hmx_load_bias_f32_32_f32(bias_row, c + 32)));
}

static inline HVX_Vector hmx_pack_f32_to_f16_tail_bias_f16(
        HVX_Vector v_lo, HVX_Vector v_hi, const uint8_t * bias_row, size_t c, size_t valid_c) {
    const HVX_VectorPair vp_b = hmx_load_bias_f32_64_f16(bias_row, c);
    const HVX_Vector     s0   = hvx_vec_add_f32_f32(v_lo, Q6_V_lo_W(vp_b));
    const HVX_Vector     s1   = (valid_c > 32) ? hvx_vec_add_f32_f32(v_hi, Q6_V_hi_W(vp_b)) : Q6_V_vzero();
    return hvx_vec_f32_to_f16_clamped(s0, s1);
}

static inline HVX_Vector hmx_pack_f32_to_f16_tail_bias_f32(
        HVX_Vector v_lo, HVX_Vector v_hi, const uint8_t * bias_row, size_t c, size_t valid_c) {
    const HVX_Vector s0 = hvx_vec_add_f32_f32(v_lo, hmx_load_bias_f32_32_f32(bias_row, c));
    const HVX_Vector s1 = (valid_c > 32) ? hvx_vec_add_f32_f32(v_hi, hmx_load_bias_f32_32_f32(bias_row, c + 32)) : Q6_V_vzero();
    return hvx_vec_f32_to_f16_clamped(s0, s1);
}

#define HMX_INT_PACK_FP16_ROW_none(v_lo, v_hi, bias_base, bias_rb, row_idx, c) \
    hvx_vec_f32_to_f16_clamped((v_lo), (v_hi))
#define HMX_INT_PACK_FP16_ROW_f16(v_lo, v_hi, bias_base, bias_rb, row_idx, c) \
    hmx_pack_f32_to_f16_bias_f16((v_lo), (v_hi), (bias_base) + (row_idx) * (bias_rb), (c))
#define HMX_INT_PACK_FP16_ROW_f32(v_lo, v_hi, bias_base, bias_rb, row_idx, c) \
    hmx_pack_f32_to_f16_bias_f32((v_lo), (v_hi), (bias_base) + (row_idx) * (bias_rb), (c))

#define HMX_INT_PACK_FP16_TAIL_none(v_lo, v_hi, bias_base, bias_rb, row_idx, c, valid_c) \
    hvx_vec_f32_to_f16_clamped((v_lo), (v_hi))
#define HMX_INT_PACK_FP16_TAIL_f16(v_lo, v_hi, bias_base, bias_rb, row_idx, c, valid_c) \
    hmx_pack_f32_to_f16_tail_bias_f16((v_lo), (v_hi), (bias_base) + (row_idx) * (bias_rb), (c), (valid_c))
#define HMX_INT_PACK_FP16_TAIL_f32(v_lo, v_hi, bias_base, bias_rb, row_idx, c, valid_c) \
    hmx_pack_f32_to_f16_tail_bias_f32((v_lo), (v_hi), (bias_base) + (row_idx) * (bias_rb), (c), (valid_c))

#define DEFINE_W8A8_EVAL_TILE_QUAD(SFX, FIN_ROW)                                                                                            \
static inline void w8a8_sm_eval_tile_quad_1g_##SFX(                                                                                         \
        const uint8_t * restrict tile_base,                                                                                                 \
        const float * restrict dw_base,                                                                                                     \
        size_t c,                                                                                                                           \
        const uint32_t * restrict da,                                                                                                       \
        const uint8_t * restrict bias_row0,                                                                                                 \
        size_t bias_row_bytes,                                                                                                              \
        uint32_t n_rows,                                                                                                                    \
        size_t r,                                                                                                                           \
        bool full_quad,                                                                                                                     \
        HVX_Vector * v_out0,                                                                                                                \
        HVX_Vector * v_out1,                                                                                                                \
        HVX_Vector * v_out2,                                                                                                                \
        HVX_Vector * v_out3) {                                                                                                              \
    (void) bias_row0;                                                                                                                       \
    (void) bias_row_bytes;                                                                                                                  \
    const HVX_Vector sign_80  = Q6_Vb_vsplat_R(0x80);                                                                                       \
    const size_t     c0       = c >> 5;                                                                                                     \
    const uint8_t *  tp       = tile_base + c0 * 2 * HTP_MM_HMX_TILE_SIZE;                                                                  \
    const HVX_Vector v_hi_s8  = Q6_V_vxor_VV(*(const HVX_Vector *) tp, sign_80);                                                            \
    const HVX_Vector v_lo_u8  = *(const HVX_Vector *) (tp + HTP_MM_HMX_TILE_SIZE);                                                          \
    const HVX_Vector v_dw_qf  = hvx_vec_f32_to_qf32(*(const HVX_Vector *) (dw_base + c));                                                   \
    HVX_VectorPair vp_i16    = Q6_W_vshuff_VVR(v_hi_s8, v_lo_u8, -1);                                                                       \
    HVX_VectorPair vp_i32_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(vp_i16));                                                                         \
    HVX_VectorPair vp_i32_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(vp_i16));                                                                         \
    HVX_Vector v_f32_0   = Q6_Vsf_equals_Vw(Q6_V_lo_W(vp_i32_01));                                                                          \
    HVX_Vector v_acc0_qf = Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(v_f32_0, da[0]), v_dw_qf);                                   \
    *v_out0 = FIN_ROW(v_acc0_qf, 0, bias_row0, bias_row_bytes, c);                                                                          \
    if (full_quad || r + 1 < n_rows) {                                                                                                      \
        HVX_Vector v_f32_1   = Q6_Vsf_equals_Vw(Q6_V_hi_W(vp_i32_01));                                                                      \
        HVX_Vector v_acc1_qf = Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(v_f32_1, da[1]), v_dw_qf);                               \
        *v_out1 = FIN_ROW(v_acc1_qf, 1, bias_row0, bias_row_bytes, c);                                                                      \
    }                                                                                                                                       \
    if (full_quad || r + 2 < n_rows) {                                                                                                      \
        HVX_Vector v_f32_2   = Q6_Vsf_equals_Vw(Q6_V_lo_W(vp_i32_23));                                                                      \
        HVX_Vector v_acc2_qf = Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(v_f32_2, da[2]), v_dw_qf);                               \
        *v_out2 = FIN_ROW(v_acc2_qf, 2, bias_row0, bias_row_bytes, c);                                                                      \
    }                                                                                                                                       \
    if (full_quad || r + 3 < n_rows) {                                                                                                      \
        HVX_Vector v_f32_3   = Q6_Vsf_equals_Vw(Q6_V_hi_W(vp_i32_23));                                                                      \
        HVX_Vector v_acc3_qf = Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(v_f32_3, da[3]), v_dw_qf);                               \
        *v_out3 = FIN_ROW(v_acc3_qf, 3, bias_row0, bias_row_bytes, c);                                                                      \
    }                                                                                                                                       \
}                                                                                                                                           \
static inline void w8a8_sm_eval_tile_quad_2g_##SFX(                                                                                         \
        const uint8_t * restrict tile_base0,                                                                                                \
        const uint8_t * restrict tile_base1,                                                                                                \
        const float * restrict dw_base,                                                                                                     \
        size_t c,                                                                                                                           \
        const uint32_t * restrict da0,                                                                                                      \
        const uint32_t * restrict da1,                                                                                                      \
        const uint8_t * restrict bias_row0,                                                                                                 \
        size_t bias_row_bytes,                                                                                                              \
        uint32_t n_rows,                                                                                                                    \
        size_t r,                                                                                                                           \
        bool full_quad,                                                                                                                     \
        HVX_Vector * v_out0,                                                                                                                \
        HVX_Vector * v_out1,                                                                                                                \
        HVX_Vector * v_out2,                                                                                                                \
        HVX_Vector * v_out3) {                                                                                                              \
    (void) bias_row0;                                                                                                                       \
    (void) bias_row_bytes;                                                                                                                  \
    const HVX_Vector sign_80   = Q6_Vb_vsplat_R(0x80);                                                                                      \
    const size_t     c0        = c >> 5;                                                                                                    \
    const size_t     tile_off  = c0 * 2 * HTP_MM_HMX_TILE_SIZE;                                                                             \
    const uint8_t *  tp0       = tile_base0 + tile_off;                                                                                     \
    const uint8_t *  tp1       = tile_base1 + tile_off;                                                                                     \
    const float *    dwp       = dw_base + c0 * 64;                                                                                         \
    const HVX_Vector v_hi0_s8  = Q6_V_vxor_VV(*(const HVX_Vector *) tp0, sign_80);                                                          \
    const HVX_Vector v_lo0_u8  = *(const HVX_Vector *) (tp0 + HTP_MM_HMX_TILE_SIZE);                                                        \
    const HVX_Vector v_dw0_qf  = hvx_vec_f32_to_qf32(*(const HVX_Vector *) dwp);                                                            \
    HVX_VectorPair   vp0_i16   = Q6_W_vshuff_VVR(v_hi0_s8, v_lo0_u8, -1);                                                                   \
    HVX_VectorPair   vp0_01    = Q6_Ww_vunpack_Vh(Q6_V_lo_W(vp0_i16));                                                                      \
    HVX_VectorPair   vp0_23    = Q6_Ww_vunpack_Vh(Q6_V_hi_W(vp0_i16));                                                                      \
    const HVX_Vector v_hi1_s8  = Q6_V_vxor_VV(*(const HVX_Vector *) tp1, sign_80);                                                          \
    const HVX_Vector v_lo1_u8  = *(const HVX_Vector *) (tp1 + HTP_MM_HMX_TILE_SIZE);                                                        \
    const HVX_Vector v_dw1_qf  = hvx_vec_f32_to_qf32(*(const HVX_Vector *) (dwp + 32));                                                     \
    HVX_VectorPair   vp1_i16   = Q6_W_vshuff_VVR(v_hi1_s8, v_lo1_u8, -1);                                                                   \
    HVX_VectorPair   vp1_01    = Q6_Ww_vunpack_Vh(Q6_V_lo_W(vp1_i16));                                                                      \
    HVX_VectorPair   vp1_23    = Q6_Ww_vunpack_Vh(Q6_V_hi_W(vp1_i16));                                                                      \
    HVX_Vector v_acc0_qf = Q6_Vqf32_vadd_Vqf32Vqf32(                                                                                        \
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(vp0_01)), da0[0]), v_dw0_qf),                    \
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(vp1_01)), da1[0]), v_dw1_qf));                   \
    *v_out0 = FIN_ROW(v_acc0_qf, 0, bias_row0, bias_row_bytes, c);                                                                          \
    if (full_quad || r + 1 < n_rows) {                                                                                                      \
        HVX_Vector v_acc1_qf = Q6_Vqf32_vadd_Vqf32Vqf32(                                                                                    \
                Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(vp0_01)), da0[1]), v_dw0_qf),                \
                Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(vp1_01)), da1[1]), v_dw1_qf));               \
        *v_out1 = FIN_ROW(v_acc1_qf, 1, bias_row0, bias_row_bytes, c);                                                                      \
    }                                                                                                                                       \
    if (full_quad || r + 2 < n_rows) {                                                                                                      \
        HVX_Vector v_acc2_qf = Q6_Vqf32_vadd_Vqf32Vqf32(                                                                                    \
                Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(vp0_23)), da0[2]), v_dw0_qf),                \
                Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(vp1_23)), da1[2]), v_dw1_qf));               \
        *v_out2 = FIN_ROW(v_acc2_qf, 2, bias_row0, bias_row_bytes, c);                                                                      \
    }                                                                                                                                       \
    if (full_quad || r + 3 < n_rows) {                                                                                                      \
        HVX_Vector v_acc3_qf = Q6_Vqf32_vadd_Vqf32Vqf32(                                                                                    \
                Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(vp0_23)), da0[3]), v_dw0_qf),                \
                Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(vp1_23)), da1[3]), v_dw1_qf));               \
        *v_out3 = FIN_ROW(v_acc3_qf, 3, bias_row0, bias_row_bytes, c);                                                                      \
    }                                                                                                                                       \
}                                                                                                                                           \
static inline void w8a8_sm_eval_tile_quad_ng_##SFX(                                                                                         \
        const uint8_t * restrict tile_base,                                                                                                 \
        const float * restrict dw_base,                                                                                                     \
        size_t group_stride,                                                                                                                \
        uint32_t n_groups,                                                                                                                  \
        const uint32_t * restrict da_quad_base,                                                                                             \
        HVX_Vector sign_80,                                                                                                                 \
        const uint8_t * restrict bias_row_base,                                                                                             \
        size_t c,                                                                                                                           \
        size_t bias_row_bytes,                                                                                                              \
        uint32_t n_rows,                                                                                                                    \
        size_t r,                                                                                                                           \
        bool full_quad,                                                                                                                     \
        HVX_Vector * v_out0,                                                                                                                \
        HVX_Vector * v_out1,                                                                                                                \
        HVX_Vector * v_out2,                                                                                                                \
        HVX_Vector * v_out3) {                                                                                                              \
    (void) bias_row_base;                                                                                                                   \
    (void) bias_row_bytes;                                                                                                                  \
    const size_t     c0 = c >> 5;                                                                                                           \
    const uint8_t *  tp = tile_base + c0 * 2 * HTP_MM_HMX_TILE_SIZE;                                                                        \
    const float *    dw = dw_base + c0 * (size_t) n_groups * 32;                                                                            \
    const uint32_t * da = da_quad_base;                                                                                                     \
    HVX_Vector v_acc0_qf = Q6_V_vzero();                                                                                                    \
    HVX_Vector v_acc1_qf = Q6_V_vzero();                                                                                                    \
    HVX_Vector v_acc2_qf = Q6_V_vzero();                                                                                                    \
    HVX_Vector v_acc3_qf = Q6_V_vzero();                                                                                                    \
    for (uint32_t g = 0; g < n_groups; ++g) {                                                                                               \
        const HVX_Vector v_hi_s8  = Q6_V_vxor_VV(*(const HVX_Vector *) tp, sign_80);                                                        \
        const HVX_Vector v_lo_u8  = *(const HVX_Vector *) (tp + HTP_MM_HMX_TILE_SIZE);                                                      \
        const HVX_Vector v_dw_qf  = hvx_vec_f32_to_qf32(*(const HVX_Vector *) dw);                                                          \
        HVX_VectorPair vp_i16    = Q6_W_vshuff_VVR(v_hi_s8, v_lo_u8, -1);                                                                   \
        HVX_VectorPair vp_i32_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(vp_i16));                                                                     \
        HVX_VectorPair vp_i32_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(vp_i16));                                                                     \
        HVX_Vector v_f32_0 = Q6_Vsf_equals_Vw(Q6_V_lo_W(vp_i32_01));                                                                        \
        HVX_Vector v_f32_1 = Q6_Vsf_equals_Vw(Q6_V_hi_W(vp_i32_01));                                                                        \
        HVX_Vector v_f32_2 = Q6_Vsf_equals_Vw(Q6_V_lo_W(vp_i32_23));                                                                        \
        HVX_Vector v_f32_3 = Q6_Vsf_equals_Vw(Q6_V_hi_W(vp_i32_23));                                                                        \
        v_acc0_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc0_qf, Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(v_f32_0, da[0]), v_dw_qf));     \
        v_acc1_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc1_qf, Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(v_f32_1, da[1]), v_dw_qf));     \
        v_acc2_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc2_qf, Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(v_f32_2, da[2]), v_dw_qf));     \
        v_acc3_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc3_qf, Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(v_f32_3, da[3]), v_dw_qf));     \
        tp += group_stride;                                                                                                                 \
        dw += 32;                                                                                                                           \
        da += 32;                                                                                                                           \
    }                                                                                                                                       \
    *v_out0 = FIN_ROW(v_acc0_qf, 0, bias_row_base, bias_row_bytes, c);                                                                      \
    if (full_quad || r + 1 < n_rows) {                                                                                                      \
        *v_out1 = FIN_ROW(v_acc1_qf, 1, bias_row_base, bias_row_bytes, c);                                                                  \
    }                                                                                                                                       \
    if (full_quad || r + 2 < n_rows) {                                                                                                      \
        *v_out2 = FIN_ROW(v_acc2_qf, 2, bias_row_base, bias_row_bytes, c);                                                                  \
    }                                                                                                                                       \
    if (full_quad || r + 3 < n_rows) {                                                                                                      \
        *v_out3 = FIN_ROW(v_acc3_qf, 3, bias_row_base, bias_row_bytes, c);                                                                  \
    }                                                                                                                                       \
}                                                                                                                                           \
static inline void w8a8_sm_eval_tile_quad_chunked_##SFX(                                                                                    \
        const uint8_t * restrict tile_base,                                                                                                 \
        const float * restrict dw_base,                                                                                                     \
        const float * restrict act_scales_blk_base,                                                                                         \
        size_t group_stride,                                                                                                                \
        uint32_t mc_pad,                                                                                                                    \
        uint32_t n_groups,                                                                                                                  \
        size_t lane,                                                                                                                        \
        uint32_t (*da_ptr)[32],                                                                                                             \
        HVX_Vector sign_80,                                                                                                                 \
        const uint8_t * restrict bias_row_base,                                                                                             \
        size_t c,                                                                                                                           \
        size_t bias_row_bytes,                                                                                                              \
        uint32_t n_rows,                                                                                                                    \
        size_t r,                                                                                                                           \
        bool full_quad,                                                                                                                     \
        HVX_Vector * v_out0,                                                                                                                \
        HVX_Vector * v_out1,                                                                                                                \
        HVX_Vector * v_out2,                                                                                                                \
        HVX_Vector * v_out3) {                                                                                                              \
    (void) bias_row_base;                                                                                                                   \
    (void) bias_row_bytes;                                                                                                                  \
    const size_t    c0 = c >> 5;                                                                                                            \
    const uint8_t * tp = tile_base + c0 * 2 * HTP_MM_HMX_TILE_SIZE;                                                                         \
    const float *   dw = dw_base + c0 * (size_t) n_groups * 32;                                                                             \
    HVX_Vector v_acc0_qf = Q6_V_vzero();                                                                                                    \
    HVX_Vector v_acc1_qf = Q6_V_vzero();                                                                                                    \
    HVX_Vector v_acc2_qf = Q6_V_vzero();                                                                                                    \
    HVX_Vector v_acc3_qf = Q6_V_vzero();                                                                                                    \
    for (uint32_t g_base = 0; g_base < n_groups; g_base += 16u) {                                                                           \
        const uint32_t   g_cnt = hex_smin(n_groups - g_base, 16u);                                                                          \
        da_ptr                 = stage_act_scales_to_l1d(da_ptr, act_scales_blk_base + (size_t) g_base * mc_pad, mc_pad, g_cnt);            \
        const uint32_t * da    = &da_ptr[0][lane];                                                                                          \
        for (uint32_t gi = 0; gi < g_cnt; ++gi) {                                                                                           \
            const HVX_Vector v_hi_s8  = Q6_V_vxor_VV(*(const HVX_Vector *) tp, sign_80);                                                    \
            const HVX_Vector v_lo_u8  = *(const HVX_Vector *) (tp + HTP_MM_HMX_TILE_SIZE);                                                  \
            const HVX_Vector v_dw_qf  = hvx_vec_f32_to_qf32(*(const HVX_Vector *) dw);                                                      \
            HVX_VectorPair vp_i16    = Q6_W_vshuff_VVR(v_hi_s8, v_lo_u8, -1);                                                               \
            HVX_VectorPair vp_i32_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(vp_i16));                                                                 \
            HVX_VectorPair vp_i32_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(vp_i16));                                                                 \
            HVX_Vector v_f32_0 = Q6_Vsf_equals_Vw(Q6_V_lo_W(vp_i32_01));                                                                    \
            HVX_Vector v_f32_1 = Q6_Vsf_equals_Vw(Q6_V_hi_W(vp_i32_01));                                                                    \
            HVX_Vector v_f32_2 = Q6_Vsf_equals_Vw(Q6_V_lo_W(vp_i32_23));                                                                    \
            HVX_Vector v_f32_3 = Q6_Vsf_equals_Vw(Q6_V_hi_W(vp_i32_23));                                                                    \
            v_acc0_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc0_qf, Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(v_f32_0, da[0]), v_dw_qf)); \
            v_acc1_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc1_qf, Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(v_f32_1, da[1]), v_dw_qf)); \
            v_acc2_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc2_qf, Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(v_f32_2, da[2]), v_dw_qf)); \
            v_acc3_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc3_qf, Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(v_f32_3, da[3]), v_dw_qf)); \
            tp += group_stride;                                                                                                             \
            dw += 32;                                                                                                                       \
            da += 32;                                                                                                                       \
        }                                                                                                                                   \
    }                                                                                                                                       \
    *v_out0 = FIN_ROW(v_acc0_qf, 0, bias_row_base, bias_row_bytes, c);                                                                      \
    if (full_quad || r + 1 < n_rows) {                                                                                                      \
        *v_out1 = FIN_ROW(v_acc1_qf, 1, bias_row_base, bias_row_bytes, c);                                                                  \
    }                                                                                                                                       \
    if (full_quad || r + 2 < n_rows) {                                                                                                      \
        *v_out2 = FIN_ROW(v_acc2_qf, 2, bias_row_base, bias_row_bytes, c);                                                                  \
    }                                                                                                                                       \
    if (full_quad || r + 3 < n_rows) {                                                                                                      \
        *v_out3 = FIN_ROW(v_acc3_qf, 3, bias_row_base, bias_row_bytes, c);                                                                  \
    }                                                                                                                                       \
}

DEFINE_W8A8_EVAL_TILE_QUAD(none, HMX_INT_FIN_ROW_NONE)
DEFINE_W8A8_EVAL_TILE_QUAD(f16,  HMX_INT_FIN_ROW_F16)
DEFINE_W8A8_EVAL_TILE_QUAD(f32,  HMX_INT_FIN_ROW_F32)

#define HMX_INT_STORE_VEC_nt(ptr, val) hvx_vmem_store_nt((ptr), (val))
#define HMX_INT_STORE_VEC_u(ptr, val)  (hvx_vmemu((ptr)) = (val))

#define W8A8_COL_FULL_QUAD_1G_FP32(SFX, STORE_MODE)                                                      \
    for (size_t c = 0; c < limit_c_aligned; c += 32) {                                                   \
        HVX_Vector v0, v1, v2, v3;                                                                       \
        w8a8_sm_eval_tile_quad_1g_##SFX(tile_base, dw_base, c, da,                                       \
                                        bias_row0, bias_row_bytes, n_rows, r, true, &v0, &v1, &v2, &v3); \
        HMX_INT_STORE_VEC_##STORE_MODE(out_row0 + c + 0 * dst_stride, v0);                               \
        HMX_INT_STORE_VEC_##STORE_MODE(out_row0 + c + 1 * dst_stride, v1);                               \
        HMX_INT_STORE_VEC_##STORE_MODE(out_row0 + c + 2 * dst_stride, v2);                               \
        HMX_INT_STORE_VEC_##STORE_MODE(out_row0 + c + 3 * dst_stride, v3);                               \
    }

#define W8A8_COL_STEP_1G_FP32(SFX, STORE_MODE)                                                                \
    if (r + 3 < n_rows) {                                                                                     \
        W8A8_COL_FULL_QUAD_1G_FP32(SFX, STORE_MODE)                                                           \
    } else {                                                                                                  \
        for (size_t c = 0; c < limit_c_aligned; c += 32) {                                                    \
            HVX_Vector v0, v1 = Q6_V_vzero(), v2 = Q6_V_vzero(), v3 = Q6_V_vzero();                           \
            w8a8_sm_eval_tile_quad_1g_##SFX(tile_base, dw_base, c, da,                                        \
                                            bias_row0, bias_row_bytes, n_rows, r, false, &v0, &v1, &v2, &v3); \
            hvx_vmemu(out_row0 + c + 0 * dst_stride) = v0;                                                    \
            if (r + 1 < n_rows) hvx_vmemu(out_row0 + c + 1 * dst_stride) = v1;                                \
            if (r + 2 < n_rows) hvx_vmemu(out_row0 + c + 2 * dst_stride) = v2;                                \
            if (r + 3 < n_rows) hvx_vmemu(out_row0 + c + 3 * dst_stride) = v3;                                \
        }                                                                                                     \
    }                                                                                                         \
    if (limit_c_aligned < limit_c) {                                                                          \
        const size_t c           = limit_c_aligned;                                                           \
        const size_t valid_bytes = (limit_c - c) * sizeof(float);                                             \
        HVX_Vector v0, v1 = Q6_V_vzero(), v2 = Q6_V_vzero(), v3 = Q6_V_vzero();                               \
        w8a8_sm_eval_tile_quad_1g_##SFX(tile_base, dw_base, c, da,                                            \
                                        bias_row0, bias_row_bytes, n_rows, r, false, &v0, &v1, &v2, &v3);     \
        hvx_vec_store_u(out_row0 + c + 0 * dst_stride, valid_bytes, v0);                                      \
        if (r + 1 < n_rows) hvx_vec_store_u(out_row0 + c + 1 * dst_stride, valid_bytes, v1);                  \
        if (r + 2 < n_rows) hvx_vec_store_u(out_row0 + c + 2 * dst_stride, valid_bytes, v2);                  \
        if (r + 3 < n_rows) hvx_vec_store_u(out_row0 + c + 3 * dst_stride, valid_bytes, v3);                  \
    }

#define W8A8_COL_FULL_QUAD_2G_FP32(SFX, STORE_MODE)                                                        \
    for (size_t c = 0; c < limit_c_aligned; c += 32) {                                                     \
        HVX_Vector v0, v1, v2, v3;                                                                         \
        w8a8_sm_eval_tile_quad_2g_##SFX(tile_base0, tile_base1, dw_base, c, da0, da1,                      \
                                        bias_row0, bias_row_bytes, n_rows, r, true, &v0, &v1, &v2, &v3);   \
        HMX_INT_STORE_VEC_##STORE_MODE(out_row0 + c + 0 * dst_stride, v0);                                 \
        HMX_INT_STORE_VEC_##STORE_MODE(out_row0 + c + 1 * dst_stride, v1);                                 \
        HMX_INT_STORE_VEC_##STORE_MODE(out_row0 + c + 2 * dst_stride, v2);                                 \
        HMX_INT_STORE_VEC_##STORE_MODE(out_row0 + c + 3 * dst_stride, v3);                                 \
    }

#define W8A8_COL_STEP_2G_FP32(SFX, STORE_MODE)                                                                  \
    if (r + 3 < n_rows) {                                                                                       \
        W8A8_COL_FULL_QUAD_2G_FP32(SFX, STORE_MODE)                                                             \
    } else {                                                                                                    \
        for (size_t c = 0; c < limit_c_aligned; c += 32) {                                                      \
            HVX_Vector v0, v1 = Q6_V_vzero(), v2 = Q6_V_vzero(), v3 = Q6_V_vzero();                             \
            w8a8_sm_eval_tile_quad_2g_##SFX(tile_base0, tile_base1, dw_base, c, da0, da1,                       \
                                            bias_row0, bias_row_bytes, n_rows, r, false, &v0, &v1, &v2, &v3);   \
            hvx_vmemu(out_row0 + c + 0 * dst_stride) = v0;                                                      \
            if (r + 1 < n_rows) hvx_vmemu(out_row0 + c + 1 * dst_stride) = v1;                                  \
            if (r + 2 < n_rows) hvx_vmemu(out_row0 + c + 2 * dst_stride) = v2;                                  \
            if (r + 3 < n_rows) hvx_vmemu(out_row0 + c + 3 * dst_stride) = v3;                                  \
        }                                                                                                       \
    }                                                                                                           \
    if (limit_c_aligned < limit_c) {                                                                            \
        const size_t c           = limit_c_aligned;                                                             \
        const size_t valid_bytes = (limit_c - c) * sizeof(float);                                               \
        HVX_Vector v0, v1 = Q6_V_vzero(), v2 = Q6_V_vzero(), v3 = Q6_V_vzero();                                 \
        w8a8_sm_eval_tile_quad_2g_##SFX(tile_base0, tile_base1, dw_base, c, da0, da1,                           \
                                        bias_row0, bias_row_bytes, n_rows, r, false, &v0, &v1, &v2, &v3);       \
        hvx_vec_store_u(out_row0 + c + 0 * dst_stride, valid_bytes, v0);                                        \
        if (r + 1 < n_rows) hvx_vec_store_u(out_row0 + c + 1 * dst_stride, valid_bytes, v1);                    \
        if (r + 2 < n_rows) hvx_vec_store_u(out_row0 + c + 2 * dst_stride, valid_bytes, v2);                    \
        if (r + 3 < n_rows) hvx_vec_store_u(out_row0 + c + 3 * dst_stride, valid_bytes, v3);                    \
    }

#define W8A8_COL_FULL_QUAD_NG_FP32(SFX, STORE_MODE)                                                             \
    for (size_t c = 0; c < limit_c_aligned; c += 32) {                                                          \
        HVX_Vector v0, v1, v2, v3;                                                                              \
        w8a8_sm_eval_tile_quad_ng_##SFX(tile_base, dw_base, group_stride, n_groups, da_quad_base, sign_80,      \
                                        bias_row_base, c, bias_row_bytes, n_rows, r, true, &v0, &v1, &v2, &v3); \
        HMX_INT_STORE_VEC_##STORE_MODE(out_row_base + c + 0 * dst_stride, v0);                                  \
        HMX_INT_STORE_VEC_##STORE_MODE(out_row_base + c + 1 * dst_stride, v1);                                  \
        HMX_INT_STORE_VEC_##STORE_MODE(out_row_base + c + 2 * dst_stride, v2);                                  \
        HMX_INT_STORE_VEC_##STORE_MODE(out_row_base + c + 3 * dst_stride, v3);                                  \
    }

#define W8A8_COL_STEP_NG_FP32(SFX, STORE_MODE)                                                                        \
    if (r + 3 < n_rows) {                                                                                             \
        W8A8_COL_FULL_QUAD_NG_FP32(SFX, STORE_MODE)                                                                   \
    } else {                                                                                                          \
        for (size_t c = 0; c < limit_c_aligned; c += 32) {                                                            \
            HVX_Vector v0, v1 = Q6_V_vzero(), v2 = Q6_V_vzero(), v3 = Q6_V_vzero();                                   \
            w8a8_sm_eval_tile_quad_ng_##SFX(tile_base, dw_base, group_stride, n_groups, da_quad_base, sign_80,        \
                                            bias_row_base, c, bias_row_bytes, n_rows, r, false, &v0, &v1, &v2, &v3);  \
            hvx_vmemu(out_row_base + c + 0 * dst_stride) = v0;                                                        \
            if (r + 1 < n_rows) hvx_vmemu(out_row_base + c + 1 * dst_stride) = v1;                                    \
            if (r + 2 < n_rows) hvx_vmemu(out_row_base + c + 2 * dst_stride) = v2;                                    \
            if (r + 3 < n_rows) hvx_vmemu(out_row_base + c + 3 * dst_stride) = v3;                                    \
        }                                                                                                             \
    }                                                                                                                 \
    if (limit_c_aligned < limit_c) {                                                                                  \
        const size_t c           = limit_c_aligned;                                                                   \
        const size_t valid_bytes = (limit_c - c) * sizeof(float);                                                     \
        HVX_Vector v0, v1 = Q6_V_vzero(), v2 = Q6_V_vzero(), v3 = Q6_V_vzero();                                       \
        w8a8_sm_eval_tile_quad_ng_##SFX(tile_base, dw_base, group_stride, n_groups, da_quad_base, sign_80,            \
                                        bias_row_base, c, bias_row_bytes, n_rows, r, false, &v0, &v1, &v2, &v3);      \
        hvx_vec_store_u(out_row_base + c + 0 * dst_stride, valid_bytes, v0);                                          \
        if (r + 1 < n_rows) hvx_vec_store_u(out_row_base + c + 1 * dst_stride, valid_bytes, v1);                      \
        if (r + 2 < n_rows) hvx_vec_store_u(out_row_base + c + 2 * dst_stride, valid_bytes, v2);                      \
        if (r + 3 < n_rows) hvx_vec_store_u(out_row_base + c + 3 * dst_stride, valid_bytes, v3);                      \
    }

#define W8A8_COL_FULL_QUAD_CHUNKED_FP32(SFX, STORE_MODE)                                                             \
    for (size_t c = 0; c < limit_c_aligned; c += 32) {                                                               \
        HVX_Vector v0, v1, v2, v3;                                                                                   \
        w8a8_sm_eval_tile_quad_chunked_##SFX(tile_base, dw_base, act_scales_blk_base, group_stride, mc_pad,          \
                                             n_groups, lane, da_ptr, sign_80,                                        \
                                             bias_row_base, c, bias_row_bytes, n_rows, r, true, &v0, &v1, &v2, &v3); \
        HMX_INT_STORE_VEC_##STORE_MODE(out_row_base + c + 0 * dst_stride, v0);                                       \
        HMX_INT_STORE_VEC_##STORE_MODE(out_row_base + c + 1 * dst_stride, v1);                                       \
        HMX_INT_STORE_VEC_##STORE_MODE(out_row_base + c + 2 * dst_stride, v2);                                       \
        HMX_INT_STORE_VEC_##STORE_MODE(out_row_base + c + 3 * dst_stride, v3);                                       \
    }

#define W8A8_COL_STEP_CHUNKED_FP32(SFX, STORE_MODE)                                                                       \
    if (r + 3 < n_rows) {                                                                                                 \
        W8A8_COL_FULL_QUAD_CHUNKED_FP32(SFX, STORE_MODE)                                                                  \
    } else {                                                                                                              \
        for (size_t c = 0; c < limit_c_aligned; c += 32) {                                                                \
            HVX_Vector v0, v1 = Q6_V_vzero(), v2 = Q6_V_vzero(), v3 = Q6_V_vzero();                                       \
            w8a8_sm_eval_tile_quad_chunked_##SFX(tile_base, dw_base, act_scales_blk_base, group_stride, mc_pad,           \
                                                 n_groups, lane, da_ptr, sign_80,                                         \
                                                 bias_row_base, c, bias_row_bytes, n_rows, r, false, &v0, &v1, &v2, &v3); \
            hvx_vmemu(out_row_base + c + 0 * dst_stride) = v0;                                                            \
            if (r + 1 < n_rows) hvx_vmemu(out_row_base + c + 1 * dst_stride) = v1;                                        \
            if (r + 2 < n_rows) hvx_vmemu(out_row_base + c + 2 * dst_stride) = v2;                                        \
            if (r + 3 < n_rows) hvx_vmemu(out_row_base + c + 3 * dst_stride) = v3;                                        \
        }                                                                                                                 \
    }                                                                                                                     \
    if (limit_c_aligned < limit_c) {                                                                                      \
        const size_t c           = limit_c_aligned;                                                                       \
        const size_t valid_bytes = (limit_c - c) * sizeof(float);                                                         \
        HVX_Vector v0, v1 = Q6_V_vzero(), v2 = Q6_V_vzero(), v3 = Q6_V_vzero();                                           \
        w8a8_sm_eval_tile_quad_chunked_##SFX(tile_base, dw_base, act_scales_blk_base, group_stride, mc_pad,               \
                                             n_groups, lane, da_ptr, sign_80,                                             \
                                             bias_row_base, c, bias_row_bytes, n_rows, r, false, &v0, &v1, &v2, &v3);     \
        hvx_vec_store_u(out_row_base + c + 0 * dst_stride, valid_bytes, v0);                                              \
        if (r + 1 < n_rows) hvx_vec_store_u(out_row_base + c + 1 * dst_stride, valid_bytes, v1);                          \
        if (r + 2 < n_rows) hvx_vec_store_u(out_row_base + c + 2 * dst_stride, valid_bytes, v2);                          \
        if (r + 3 < n_rows) hvx_vec_store_u(out_row_base + c + 3 * dst_stride, valid_bytes, v3);                          \
    }

#define W8A8_COL_FULL_QUAD_1G_FP16(SFX, STORE_MODE)                                                                 \
    for (size_t c = 0; c < limit_c_aligned; c += 64) {                                                              \
        HVX_Vector v0_lo, v1_lo, v2_lo, v3_lo;                                                                      \
        HVX_Vector v0_hi, v1_hi, v2_hi, v3_hi;                                                                      \
        w8a8_sm_eval_tile_quad_1g_none(tile_base, dw_base, c, da, NULL, 0, n_rows, r, true,                         \
                                       &v0_lo, &v1_lo, &v2_lo, &v3_lo);                                             \
        w8a8_sm_eval_tile_quad_1g_none(tile_base, dw_base, c + 32, da, NULL, 0, n_rows, r, true,                    \
                                       &v0_hi, &v1_hi, &v2_hi, &v3_hi);                                             \
        HMX_INT_STORE_VEC_##STORE_MODE(out_row0 + c + 0 * dst_stride,                                               \
                                       HMX_INT_PACK_FP16_ROW_##SFX(v0_lo, v0_hi, bias_row0, bias_row_bytes, 0, c)); \
        HMX_INT_STORE_VEC_##STORE_MODE(out_row0 + c + 1 * dst_stride,                                               \
                                       HMX_INT_PACK_FP16_ROW_##SFX(v1_lo, v1_hi, bias_row0, bias_row_bytes, 1, c)); \
        HMX_INT_STORE_VEC_##STORE_MODE(out_row0 + c + 2 * dst_stride,                                               \
                                       HMX_INT_PACK_FP16_ROW_##SFX(v2_lo, v2_hi, bias_row0, bias_row_bytes, 2, c)); \
        HMX_INT_STORE_VEC_##STORE_MODE(out_row0 + c + 3 * dst_stride,                                               \
                                       HMX_INT_PACK_FP16_ROW_##SFX(v3_lo, v3_hi, bias_row0, bias_row_bytes, 3, c)); \
    }

#define W8A8_COL_STEP_1G_FP16(SFX, STORE_MODE)                                                                     \
    (void) bias_row0;                                                                                              \
    (void) bias_row_bytes;                                                                                         \
    if (r + 3 < n_rows) {                                                                                          \
        W8A8_COL_FULL_QUAD_1G_FP16(SFX, STORE_MODE)                                                                \
    } else {                                                                                                       \
        for (size_t c = 0; c < limit_c_aligned; c += 64) {                                                         \
            HVX_Vector v0_lo, v1_lo = Q6_V_vzero(), v2_lo = Q6_V_vzero(), v3_lo = Q6_V_vzero();                    \
            HVX_Vector v0_hi, v1_hi = Q6_V_vzero(), v2_hi = Q6_V_vzero(), v3_hi = Q6_V_vzero();                    \
            w8a8_sm_eval_tile_quad_1g_none(tile_base, dw_base, c, da, NULL, 0, n_rows, r, false,                   \
                                           &v0_lo, &v1_lo, &v2_lo, &v3_lo);                                        \
            w8a8_sm_eval_tile_quad_1g_none(tile_base, dw_base, c + 32, da, NULL, 0, n_rows, r, false,              \
                                           &v0_hi, &v1_hi, &v2_hi, &v3_hi);                                        \
            hvx_vmemu(out_row0 + c + 0 * dst_stride) =                                                             \
                HMX_INT_PACK_FP16_ROW_##SFX(v0_lo, v0_hi, bias_row0, bias_row_bytes, 0, c);                        \
            if (r + 1 < n_rows) {                                                                                  \
                hvx_vmemu(out_row0 + c + 1 * dst_stride) =                                                         \
                    HMX_INT_PACK_FP16_ROW_##SFX(v1_lo, v1_hi, bias_row0, bias_row_bytes, 1, c);                    \
            }                                                                                                      \
            if (r + 2 < n_rows) {                                                                                  \
                hvx_vmemu(out_row0 + c + 2 * dst_stride) =                                                         \
                    HMX_INT_PACK_FP16_ROW_##SFX(v2_lo, v2_hi, bias_row0, bias_row_bytes, 2, c);                    \
            }                                                                                                      \
            if (r + 3 < n_rows) {                                                                                  \
                hvx_vmemu(out_row0 + c + 3 * dst_stride) =                                                         \
                    HMX_INT_PACK_FP16_ROW_##SFX(v3_lo, v3_hi, bias_row0, bias_row_bytes, 3, c);                    \
            }                                                                                                      \
        }                                                                                                          \
    }                                                                                                              \
    if (limit_c_aligned < limit_c) {                                                                               \
        const size_t c           = limit_c_aligned;                                                                \
        const size_t valid_c     = limit_c - c;                                                                    \
        const size_t valid_bytes = valid_c * sizeof(__fp16);                                                       \
        HVX_Vector v0_lo, v1_lo = Q6_V_vzero(), v2_lo = Q6_V_vzero(), v3_lo = Q6_V_vzero();                        \
        HVX_Vector v0_hi = Q6_V_vzero(), v1_hi = Q6_V_vzero(), v2_hi = Q6_V_vzero(), v3_hi = Q6_V_vzero();         \
        w8a8_sm_eval_tile_quad_1g_none(tile_base, dw_base, c, da, NULL, 0, n_rows, r, false,                       \
                                       &v0_lo, &v1_lo, &v2_lo, &v3_lo);                                            \
        if (valid_c > 32) {                                                                                        \
            w8a8_sm_eval_tile_quad_1g_none(tile_base, dw_base, c + 32, da, NULL, 0, n_rows, r, false,              \
                                           &v0_hi, &v1_hi, &v2_hi, &v3_hi);                                        \
        }                                                                                                          \
        hvx_vec_store_u(out_row0 + c + 0 * dst_stride, valid_bytes,                                                \
                        HMX_INT_PACK_FP16_TAIL_##SFX(v0_lo, v0_hi, bias_row0, bias_row_bytes, 0, c, valid_c));     \
        if (r + 1 < n_rows) {                                                                                      \
            hvx_vec_store_u(out_row0 + c + 1 * dst_stride, valid_bytes,                                            \
                            HMX_INT_PACK_FP16_TAIL_##SFX(v1_lo, v1_hi, bias_row0, bias_row_bytes, 1, c, valid_c)); \
        }                                                                                                          \
        if (r + 2 < n_rows) {                                                                                      \
            hvx_vec_store_u(out_row0 + c + 2 * dst_stride, valid_bytes,                                            \
                            HMX_INT_PACK_FP16_TAIL_##SFX(v2_lo, v2_hi, bias_row0, bias_row_bytes, 2, c, valid_c)); \
        }                                                                                                          \
        if (r + 3 < n_rows) {                                                                                      \
            hvx_vec_store_u(out_row0 + c + 3 * dst_stride, valid_bytes,                                            \
                            HMX_INT_PACK_FP16_TAIL_##SFX(v3_lo, v3_hi, bias_row0, bias_row_bytes, 3, c, valid_c)); \
        }                                                                                                          \
    }

#define W8A8_COL_FULL_QUAD_2G_FP16(SFX, STORE_MODE)                                                                \
    for (size_t c = 0; c < limit_c_aligned; c += 64) {                                                             \
        HVX_Vector v0_lo, v1_lo, v2_lo, v3_lo;                                                                     \
        HVX_Vector v0_hi, v1_hi, v2_hi, v3_hi;                                                                     \
        w8a8_sm_eval_tile_quad_2g_none(tile_base0, tile_base1, dw_base, c, da0, da1, NULL, 0, n_rows, r, true,     \
                                       &v0_lo, &v1_lo, &v2_lo, &v3_lo);                                            \
        w8a8_sm_eval_tile_quad_2g_none(tile_base0, tile_base1, dw_base, c + 32, da0, da1, NULL, 0, n_rows, r, true,\
                                       &v0_hi, &v1_hi, &v2_hi, &v3_hi);                                            \
        HMX_INT_STORE_VEC_##STORE_MODE(out_row0 + c + 0 * dst_stride,                                              \
                                       HMX_INT_PACK_FP16_ROW_##SFX(v0_lo, v0_hi, bias_row0, bias_row_bytes, 0, c));\
        HMX_INT_STORE_VEC_##STORE_MODE(out_row0 + c + 1 * dst_stride,                                              \
                                       HMX_INT_PACK_FP16_ROW_##SFX(v1_lo, v1_hi, bias_row0, bias_row_bytes, 1, c));\
        HMX_INT_STORE_VEC_##STORE_MODE(out_row0 + c + 2 * dst_stride,                                              \
                                       HMX_INT_PACK_FP16_ROW_##SFX(v2_lo, v2_hi, bias_row0, bias_row_bytes, 2, c));\
        HMX_INT_STORE_VEC_##STORE_MODE(out_row0 + c + 3 * dst_stride,                                              \
                                       HMX_INT_PACK_FP16_ROW_##SFX(v3_lo, v3_hi, bias_row0, bias_row_bytes, 3, c));\
    }

#define W8A8_COL_STEP_2G_FP16(SFX, STORE_MODE)                                                                     \
    (void) bias_row0;                                                                                              \
    (void) bias_row_bytes;                                                                                         \
    if (r + 3 < n_rows) {                                                                                          \
        W8A8_COL_FULL_QUAD_2G_FP16(SFX, STORE_MODE)                                                                \
    } else {                                                                                                       \
        for (size_t c = 0; c < limit_c_aligned; c += 64) {                                                         \
            HVX_Vector v0_lo, v1_lo = Q6_V_vzero(), v2_lo = Q6_V_vzero(), v3_lo = Q6_V_vzero();                    \
            HVX_Vector v0_hi, v1_hi = Q6_V_vzero(), v2_hi = Q6_V_vzero(), v3_hi = Q6_V_vzero();                    \
            w8a8_sm_eval_tile_quad_2g_none(tile_base0, tile_base1, dw_base, c, da0, da1, NULL, 0, n_rows, r, false,\
                                           &v0_lo, &v1_lo, &v2_lo, &v3_lo);                                        \
            w8a8_sm_eval_tile_quad_2g_none(tile_base0, tile_base1, dw_base, c + 32, da0, da1, NULL, 0, n_rows, r,  \
                                           false, &v0_hi, &v1_hi, &v2_hi, &v3_hi);                                 \
            hvx_vmemu(out_row0 + c + 0 * dst_stride) =                                                             \
                HMX_INT_PACK_FP16_ROW_##SFX(v0_lo, v0_hi, bias_row0, bias_row_bytes, 0, c);                        \
            if (r + 1 < n_rows) {                                                                                  \
                hvx_vmemu(out_row0 + c + 1 * dst_stride) =                                                         \
                    HMX_INT_PACK_FP16_ROW_##SFX(v1_lo, v1_hi, bias_row0, bias_row_bytes, 1, c);                    \
            }                                                                                                      \
            if (r + 2 < n_rows) {                                                                                  \
                hvx_vmemu(out_row0 + c + 2 * dst_stride) =                                                         \
                    HMX_INT_PACK_FP16_ROW_##SFX(v2_lo, v2_hi, bias_row0, bias_row_bytes, 2, c);                    \
            }                                                                                                      \
            if (r + 3 < n_rows) {                                                                                  \
                hvx_vmemu(out_row0 + c + 3 * dst_stride) =                                                         \
                    HMX_INT_PACK_FP16_ROW_##SFX(v3_lo, v3_hi, bias_row0, bias_row_bytes, 3, c);                    \
            }                                                                                                      \
        }                                                                                                          \
    }                                                                                                              \
    if (limit_c_aligned < limit_c) {                                                                               \
        const size_t c           = limit_c_aligned;                                                                \
        const size_t valid_c     = limit_c - c;                                                                    \
        const size_t valid_bytes = valid_c * sizeof(__fp16);                                                       \
        HVX_Vector v0_lo, v1_lo = Q6_V_vzero(), v2_lo = Q6_V_vzero(), v3_lo = Q6_V_vzero();                        \
        HVX_Vector v0_hi = Q6_V_vzero(), v1_hi = Q6_V_vzero(), v2_hi = Q6_V_vzero(), v3_hi = Q6_V_vzero();         \
        w8a8_sm_eval_tile_quad_2g_none(tile_base0, tile_base1, dw_base, c, da0, da1, NULL, 0, n_rows, r, false,    \
                                       &v0_lo, &v1_lo, &v2_lo, &v3_lo);                                            \
        if (valid_c > 32) {                                                                                        \
            w8a8_sm_eval_tile_quad_2g_none(tile_base0, tile_base1, dw_base, c + 32, da0, da1, NULL, 0, n_rows, r,  \
                                           false, &v0_hi, &v1_hi, &v2_hi, &v3_hi);                                 \
        }                                                                                                          \
        hvx_vec_store_u(out_row0 + c + 0 * dst_stride, valid_bytes,                                                \
                        HMX_INT_PACK_FP16_TAIL_##SFX(v0_lo, v0_hi, bias_row0, bias_row_bytes, 0, c, valid_c));     \
        if (r + 1 < n_rows) {                                                                                      \
            hvx_vec_store_u(out_row0 + c + 1 * dst_stride, valid_bytes,                                            \
                            HMX_INT_PACK_FP16_TAIL_##SFX(v1_lo, v1_hi, bias_row0, bias_row_bytes, 1, c, valid_c)); \
        }                                                                                                          \
        if (r + 2 < n_rows) {                                                                                      \
            hvx_vec_store_u(out_row0 + c + 2 * dst_stride, valid_bytes,                                            \
                            HMX_INT_PACK_FP16_TAIL_##SFX(v2_lo, v2_hi, bias_row0, bias_row_bytes, 2, c, valid_c)); \
        }                                                                                                          \
        if (r + 3 < n_rows) {                                                                                      \
            hvx_vec_store_u(out_row0 + c + 3 * dst_stride, valid_bytes,                                            \
                            HMX_INT_PACK_FP16_TAIL_##SFX(v3_lo, v3_hi, bias_row0, bias_row_bytes, 3, c, valid_c)); \
        }                                                                                                          \
    }

#define W8A8_COL_FULL_QUAD_NG_FP16(SFX, STORE_MODE)                                                                    \
    for (size_t c = 0; c < limit_c_aligned; c += 64) {                                                                 \
        HVX_Vector v0_lo, v1_lo, v2_lo, v3_lo;                                                                         \
        HVX_Vector v0_hi, v1_hi, v2_hi, v3_hi;                                                                         \
        w8a8_sm_eval_tile_quad_ng_none(tile_base, dw_base, group_stride, n_groups, da_quad_base, sign_80,              \
                                       NULL, c, 0, n_rows, r, true, &v0_lo, &v1_lo, &v2_lo, &v3_lo);                   \
        w8a8_sm_eval_tile_quad_ng_none(tile_base, dw_base, group_stride, n_groups, da_quad_base, sign_80,              \
                                       NULL, c + 32, 0, n_rows, r, true, &v0_hi, &v1_hi, &v2_hi, &v3_hi);              \
        HMX_INT_STORE_VEC_##STORE_MODE(out_row_base + c + 0 * dst_stride,                                              \
                                       HMX_INT_PACK_FP16_ROW_##SFX(v0_lo, v0_hi, bias_row_base, bias_row_bytes, 0, c));\
        HMX_INT_STORE_VEC_##STORE_MODE(out_row_base + c + 1 * dst_stride,                                              \
                                       HMX_INT_PACK_FP16_ROW_##SFX(v1_lo, v1_hi, bias_row_base, bias_row_bytes, 1, c));\
        HMX_INT_STORE_VEC_##STORE_MODE(out_row_base + c + 2 * dst_stride,                                              \
                                       HMX_INT_PACK_FP16_ROW_##SFX(v2_lo, v2_hi, bias_row_base, bias_row_bytes, 2, c));\
        HMX_INT_STORE_VEC_##STORE_MODE(out_row_base + c + 3 * dst_stride,                                              \
                                       HMX_INT_PACK_FP16_ROW_##SFX(v3_lo, v3_hi, bias_row_base, bias_row_bytes, 3, c));\
    }

#define W8A8_COL_STEP_NG_FP16(SFX, STORE_MODE)                                                                         \
    (void) bias_row_base;                                                                                              \
    (void) bias_row_bytes;                                                                                             \
    if (r + 3 < n_rows) {                                                                                              \
        W8A8_COL_FULL_QUAD_NG_FP16(SFX, STORE_MODE)                                                                    \
    } else {                                                                                                           \
        for (size_t c = 0; c < limit_c_aligned; c += 64) {                                                             \
            HVX_Vector v0_lo, v1_lo = Q6_V_vzero(), v2_lo = Q6_V_vzero(), v3_lo = Q6_V_vzero();                        \
            HVX_Vector v0_hi, v1_hi = Q6_V_vzero(), v2_hi = Q6_V_vzero(), v3_hi = Q6_V_vzero();                        \
            w8a8_sm_eval_tile_quad_ng_none(tile_base, dw_base, group_stride, n_groups, da_quad_base, sign_80,          \
                                           NULL, c, 0, n_rows, r, false, &v0_lo, &v1_lo, &v2_lo, &v3_lo);              \
            w8a8_sm_eval_tile_quad_ng_none(tile_base, dw_base, group_stride, n_groups, da_quad_base, sign_80,          \
                                           NULL, c + 32, 0, n_rows, r, false, &v0_hi, &v1_hi, &v2_hi, &v3_hi);         \
            hvx_vmemu(out_row_base + c + 0 * dst_stride) =                                                             \
                HMX_INT_PACK_FP16_ROW_##SFX(v0_lo, v0_hi, bias_row_base, bias_row_bytes, 0, c);                        \
            if (r + 1 < n_rows) {                                                                                      \
                hvx_vmemu(out_row_base + c + 1 * dst_stride) =                                                         \
                    HMX_INT_PACK_FP16_ROW_##SFX(v1_lo, v1_hi, bias_row_base, bias_row_bytes, 1, c);                    \
            }                                                                                                          \
            if (r + 2 < n_rows) {                                                                                      \
                hvx_vmemu(out_row_base + c + 2 * dst_stride) =                                                         \
                    HMX_INT_PACK_FP16_ROW_##SFX(v2_lo, v2_hi, bias_row_base, bias_row_bytes, 2, c);                    \
            }                                                                                                          \
            if (r + 3 < n_rows) {                                                                                      \
                hvx_vmemu(out_row_base + c + 3 * dst_stride) =                                                         \
                    HMX_INT_PACK_FP16_ROW_##SFX(v3_lo, v3_hi, bias_row_base, bias_row_bytes, 3, c);                    \
            }                                                                                                          \
        }                                                                                                              \
    }                                                                                                                  \
    if (limit_c_aligned < limit_c) {                                                                                   \
        const size_t c           = limit_c_aligned;                                                                    \
        const size_t valid_c     = limit_c - c;                                                                        \
        const size_t valid_bytes = valid_c * sizeof(__fp16);                                                           \
        HVX_Vector v0_lo, v1_lo = Q6_V_vzero(), v2_lo = Q6_V_vzero(), v3_lo = Q6_V_vzero();                            \
        HVX_Vector v0_hi = Q6_V_vzero(), v1_hi = Q6_V_vzero(), v2_hi = Q6_V_vzero(), v3_hi = Q6_V_vzero();             \
        w8a8_sm_eval_tile_quad_ng_none(tile_base, dw_base, group_stride, n_groups, da_quad_base, sign_80,              \
                                       NULL, c, 0, n_rows, r, false, &v0_lo, &v1_lo, &v2_lo, &v3_lo);                  \
        if (valid_c > 32) {                                                                                            \
            w8a8_sm_eval_tile_quad_ng_none(tile_base, dw_base, group_stride, n_groups, da_quad_base, sign_80,          \
                                           NULL, c + 32, 0, n_rows, r, false, &v0_hi, &v1_hi, &v2_hi, &v3_hi);         \
        }                                                                                                              \
        hvx_vec_store_u(out_row_base + c + 0 * dst_stride, valid_bytes,                                                \
                        HMX_INT_PACK_FP16_TAIL_##SFX(v0_lo, v0_hi, bias_row_base, bias_row_bytes, 0, c, valid_c));     \
        if (r + 1 < n_rows) {                                                                                          \
            hvx_vec_store_u(out_row_base + c + 1 * dst_stride, valid_bytes,                                            \
                            HMX_INT_PACK_FP16_TAIL_##SFX(v1_lo, v1_hi, bias_row_base, bias_row_bytes, 1, c, valid_c)); \
        }                                                                                                              \
        if (r + 2 < n_rows) {                                                                                          \
            hvx_vec_store_u(out_row_base + c + 2 * dst_stride, valid_bytes,                                            \
                            HMX_INT_PACK_FP16_TAIL_##SFX(v2_lo, v2_hi, bias_row_base, bias_row_bytes, 2, c, valid_c)); \
        }                                                                                                              \
        if (r + 3 < n_rows) {                                                                                          \
            hvx_vec_store_u(out_row_base + c + 3 * dst_stride, valid_bytes,                                            \
                            HMX_INT_PACK_FP16_TAIL_##SFX(v3_lo, v3_hi, bias_row_base, bias_row_bytes, 3, c, valid_c)); \
        }                                                                                                              \
    }

#define W8A8_COL_FULL_QUAD_CHUNKED_FP16(SFX, STORE_MODE)                                                               \
    for (size_t c = 0; c < limit_c_aligned; c += 64) {                                                                 \
        HVX_Vector v0_lo, v1_lo, v2_lo, v3_lo;                                                                         \
        HVX_Vector v0_hi, v1_hi, v2_hi, v3_hi;                                                                         \
        w8a8_sm_eval_tile_quad_chunked_none(tile_base, dw_base, act_scales_blk_base, group_stride, mc_pad,             \
                                            n_groups, lane, da_ptr, sign_80, NULL, c, 0, n_rows, r, true,              \
                                            &v0_lo, &v1_lo, &v2_lo, &v3_lo);                                           \
        w8a8_sm_eval_tile_quad_chunked_none(tile_base, dw_base, act_scales_blk_base, group_stride, mc_pad,             \
                                            n_groups, lane, da_ptr, sign_80, NULL, c + 32, 0, n_rows, r, true,         \
                                            &v0_hi, &v1_hi, &v2_hi, &v3_hi);                                           \
        HMX_INT_STORE_VEC_##STORE_MODE(out_row_base + c + 0 * dst_stride,                                              \
                                       HMX_INT_PACK_FP16_ROW_##SFX(v0_lo, v0_hi, bias_row_base, bias_row_bytes, 0, c));\
        HMX_INT_STORE_VEC_##STORE_MODE(out_row_base + c + 1 * dst_stride,                                              \
                                       HMX_INT_PACK_FP16_ROW_##SFX(v1_lo, v1_hi, bias_row_base, bias_row_bytes, 1, c));\
        HMX_INT_STORE_VEC_##STORE_MODE(out_row_base + c + 2 * dst_stride,                                              \
                                       HMX_INT_PACK_FP16_ROW_##SFX(v2_lo, v2_hi, bias_row_base, bias_row_bytes, 2, c));\
        HMX_INT_STORE_VEC_##STORE_MODE(out_row_base + c + 3 * dst_stride,                                              \
                                       HMX_INT_PACK_FP16_ROW_##SFX(v3_lo, v3_hi, bias_row_base, bias_row_bytes, 3, c));\
    }

#define W8A8_COL_STEP_CHUNKED_FP16(SFX, STORE_MODE)                                                                    \
    (void) bias_row_base;                                                                                              \
    (void) bias_row_bytes;                                                                                             \
    if (r + 3 < n_rows) {                                                                                              \
        W8A8_COL_FULL_QUAD_CHUNKED_FP16(SFX, STORE_MODE)                                                               \
    } else {                                                                                                           \
        for (size_t c = 0; c < limit_c_aligned; c += 64) {                                                             \
            HVX_Vector v0_lo, v1_lo = Q6_V_vzero(), v2_lo = Q6_V_vzero(), v3_lo = Q6_V_vzero();                        \
            HVX_Vector v0_hi, v1_hi = Q6_V_vzero(), v2_hi = Q6_V_vzero(), v3_hi = Q6_V_vzero();                        \
            w8a8_sm_eval_tile_quad_chunked_none(tile_base, dw_base, act_scales_blk_base, group_stride, mc_pad,         \
                                                n_groups, lane, da_ptr, sign_80, NULL, c, 0, n_rows, r, false,         \
                                                &v0_lo, &v1_lo, &v2_lo, &v3_lo);                                       \
            w8a8_sm_eval_tile_quad_chunked_none(tile_base, dw_base, act_scales_blk_base, group_stride, mc_pad,         \
                                                n_groups, lane, da_ptr, sign_80, NULL, c + 32, 0, n_rows, r, false,    \
                                                &v0_hi, &v1_hi, &v2_hi, &v3_hi);                                       \
            hvx_vmemu(out_row_base + c + 0 * dst_stride) =                                                             \
                HMX_INT_PACK_FP16_ROW_##SFX(v0_lo, v0_hi, bias_row_base, bias_row_bytes, 0, c);                        \
            if (r + 1 < n_rows) {                                                                                      \
                hvx_vmemu(out_row_base + c + 1 * dst_stride) =                                                         \
                    HMX_INT_PACK_FP16_ROW_##SFX(v1_lo, v1_hi, bias_row_base, bias_row_bytes, 1, c);                    \
            }                                                                                                          \
            if (r + 2 < n_rows) {                                                                                      \
                hvx_vmemu(out_row_base + c + 2 * dst_stride) =                                                         \
                    HMX_INT_PACK_FP16_ROW_##SFX(v2_lo, v2_hi, bias_row_base, bias_row_bytes, 2, c);                    \
            }                                                                                                          \
            if (r + 3 < n_rows) {                                                                                      \
                hvx_vmemu(out_row_base + c + 3 * dst_stride) =                                                         \
                    HMX_INT_PACK_FP16_ROW_##SFX(v3_lo, v3_hi, bias_row_base, bias_row_bytes, 3, c);                    \
            }                                                                                                          \
        }                                                                                                              \
    }                                                                                                                  \
    if (limit_c_aligned < limit_c) {                                                                                   \
        const size_t c           = limit_c_aligned;                                                                    \
        const size_t valid_c     = limit_c - c;                                                                        \
        const size_t valid_bytes = valid_c * sizeof(__fp16);                                                           \
        HVX_Vector v0_lo, v1_lo = Q6_V_vzero(), v2_lo = Q6_V_vzero(), v3_lo = Q6_V_vzero();                            \
        HVX_Vector v0_hi = Q6_V_vzero(), v1_hi = Q6_V_vzero(), v2_hi = Q6_V_vzero(), v3_hi = Q6_V_vzero();             \
        w8a8_sm_eval_tile_quad_chunked_none(tile_base, dw_base, act_scales_blk_base, group_stride, mc_pad,             \
                                            n_groups, lane, da_ptr, sign_80, NULL, c, 0, n_rows, r, false,             \
                                            &v0_lo, &v1_lo, &v2_lo, &v3_lo);                                           \
        if (valid_c > 32) {                                                                                            \
            w8a8_sm_eval_tile_quad_chunked_none(tile_base, dw_base, act_scales_blk_base, group_stride, mc_pad,         \
                                                n_groups, lane, da_ptr, sign_80, NULL, c + 32, 0, n_rows, r, false,    \
                                                &v0_hi, &v1_hi, &v2_hi, &v3_hi);                                       \
        }                                                                                                              \
        hvx_vec_store_u(out_row_base + c + 0 * dst_stride, valid_bytes,                                                \
                        HMX_INT_PACK_FP16_TAIL_##SFX(v0_lo, v0_hi, bias_row_base, bias_row_bytes, 0, c, valid_c));     \
        if (r + 1 < n_rows) {                                                                                          \
            hvx_vec_store_u(out_row_base + c + 1 * dst_stride, valid_bytes,                                            \
                            HMX_INT_PACK_FP16_TAIL_##SFX(v1_lo, v1_hi, bias_row_base, bias_row_bytes, 1, c, valid_c)); \
        }                                                                                                              \
        if (r + 2 < n_rows) {                                                                                          \
            hvx_vec_store_u(out_row_base + c + 2 * dst_stride, valid_bytes,                                            \
                            HMX_INT_PACK_FP16_TAIL_##SFX(v2_lo, v2_hi, bias_row_base, bias_row_bytes, 2, c, valid_c)); \
        }                                                                                                              \
        if (r + 3 < n_rows) {                                                                                          \
            hvx_vec_store_u(out_row_base + c + 3 * dst_stride, valid_bytes,                                            \
                            HMX_INT_PACK_FP16_TAIL_##SFX(v3_lo, v3_hi, bias_row_base, bias_row_bytes, 3, c, valid_c)); \
        }                                                                                                              \
    }

static __attribute__((noinline)) void w8a8_sm_eval_1g_tile_qf32(
        const uint8_t * restrict  p0,
        const float * restrict    dwp,
        const uint32_t * restrict da0,
        HVX_Vector * restrict     out_qf,
        uint32_t                  n_quads) {
    const HVX_Vector sign_80 = Q6_Vb_vsplat_R(0x80);
    const HVX_Vector v_dw0   = hvx_vec_f32_to_qf32(*(const HVX_Vector *) dwp);

    #pragma clang loop unroll(disable)
    for (uint32_t q = 0u; q < n_quads; ++q) {
        const HVX_VectorPair i16_0 = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(*(const HVX_Vector *) p0, sign_80),
            *(const HVX_Vector *) (p0 + HTP_MM_HMX_TILE_SIZE), -1);
        const HVX_VectorPair p0_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(i16_0));
        const HVX_VectorPair p0_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(i16_0));

        out_qf[0] = Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p0_01)), da0[0]), v_dw0);
        out_qf[1] = Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p0_01)), da0[1]), v_dw0);
        out_qf[2] = Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p0_23)), da0[2]), v_dw0);
        out_qf[3] = Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p0_23)), da0[3]), v_dw0);

        p0     += 128u;
        da0    += 4u;
        out_qf += 4u;
    }
}

static __attribute__((noinline)) void w8a8_sm_eval_1g_tile_pack_f16(
        const uint8_t * restrict    p0,
        const float * restrict      dwp,
        const uint32_t * restrict   da0,
        const HVX_Vector * restrict lo_qf,
        HVX_Vector * restrict       out_f16,
        size_t                      out_vec_stride,
        uint32_t                    n_quads) {
    const HVX_Vector sign_80 = Q6_Vb_vsplat_R(0x80);
    const HVX_Vector v_dw0   = hvx_vec_f32_to_qf32(*(const HVX_Vector *) dwp);

    #pragma clang loop unroll(disable)
    for (uint32_t q = 0u; q < n_quads; ++q) {
        const HVX_VectorPair i16_0 = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(*(const HVX_Vector *) p0, sign_80),
            *(const HVX_Vector *) (p0 + HTP_MM_HMX_TILE_SIZE), -1);
        const HVX_VectorPair p0_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(i16_0));
        const HVX_VectorPair p0_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(i16_0));

        const HVX_Vector hi0 = Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p0_01)), da0[0]), v_dw0);
        const HVX_Vector hi1 = Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p0_01)), da0[1]), v_dw0);
        const HVX_Vector hi2 = Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p0_23)), da0[2]), v_dw0);
        const HVX_Vector hi3 = Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p0_23)), da0[3]), v_dw0);

        out_f16[0u * out_vec_stride] = hvx_vec_qf32_to_f16_clamped(lo_qf[0], hi0);
        out_f16[1u * out_vec_stride] = hvx_vec_qf32_to_f16_clamped(lo_qf[1], hi1);
        out_f16[2u * out_vec_stride] = hvx_vec_qf32_to_f16_clamped(lo_qf[2], hi2);
        out_f16[3u * out_vec_stride] = hvx_vec_qf32_to_f16_clamped(lo_qf[3], hi3);

        p0      += 128u;
        da0     += 4u;
        lo_qf   += 4u;
        out_f16 += 4u * out_vec_stride;
    }
}

static __attribute__((noinline)) void w8a8_sm_eval_2g_tile_qf32(
        const uint8_t * restrict  p0,
        const uint8_t * restrict  p1,
        const float * restrict    dwp,
        const uint32_t * restrict da0,
        const uint32_t * restrict da1,
        HVX_Vector * restrict     out_qf,
        uint32_t                  n_quads) {
    const HVX_Vector sign_80 = Q6_Vb_vsplat_R(0x80);
    const HVX_Vector v_dw0   = hvx_vec_f32_to_qf32(*(const HVX_Vector *) (dwp + 0u));
    const HVX_Vector v_dw1   = hvx_vec_f32_to_qf32(*(const HVX_Vector *) (dwp + 32u));

    #pragma clang loop unroll(disable)
    for (uint32_t q = 0u; q < n_quads; ++q) {
        const HVX_VectorPair i16_0 = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(*(const HVX_Vector *) p0, sign_80),
            *(const HVX_Vector *) (p0 + HTP_MM_HMX_TILE_SIZE), -1);
        const HVX_VectorPair i16_1 = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(*(const HVX_Vector *) p1, sign_80),
            *(const HVX_Vector *) (p1 + HTP_MM_HMX_TILE_SIZE), -1);
        const HVX_VectorPair p0_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(i16_0));
        const HVX_VectorPair p0_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(i16_0));
        const HVX_VectorPair p1_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(i16_1));
        const HVX_VectorPair p1_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(i16_1));

        out_qf[0] = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p0_01)), da0[0]), v_dw0),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p1_01)), da1[0]), v_dw1));
        out_qf[1] = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p0_01)), da0[1]), v_dw0),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p1_01)), da1[1]), v_dw1));
        out_qf[2] = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p0_23)), da0[2]), v_dw0),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p1_23)), da1[2]), v_dw1));
        out_qf[3] = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p0_23)), da0[3]), v_dw0),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p1_23)), da1[3]), v_dw1));

        p0     += 128u;
        p1     += 128u;
        da0    += 4u;
        da1    += 4u;
        out_qf += 4u;
    }
}

static __attribute__((noinline)) void w8a8_sm_eval_2g_tile_pack_f16(
        const uint8_t * restrict    p0,
        const uint8_t * restrict    p1,
        const float * restrict      dwp,
        const uint32_t * restrict   da0,
        const uint32_t * restrict   da1,
        const HVX_Vector * restrict lo_qf,
        HVX_Vector * restrict       out_f16,
        size_t                      out_vec_stride,
        uint32_t                    n_quads) {
    const HVX_Vector sign_80 = Q6_Vb_vsplat_R(0x80);
    const HVX_Vector v_dw0   = hvx_vec_f32_to_qf32(*(const HVX_Vector *) (dwp + 0u));
    const HVX_Vector v_dw1   = hvx_vec_f32_to_qf32(*(const HVX_Vector *) (dwp + 32u));

    #pragma clang loop unroll(disable)
    for (uint32_t q = 0u; q < n_quads; ++q) {
        const HVX_VectorPair i16_0 = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(*(const HVX_Vector *) p0, sign_80),
            *(const HVX_Vector *) (p0 + HTP_MM_HMX_TILE_SIZE), -1);
        const HVX_VectorPair i16_1 = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(*(const HVX_Vector *) p1, sign_80),
            *(const HVX_Vector *) (p1 + HTP_MM_HMX_TILE_SIZE), -1);
        const HVX_VectorPair p0_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(i16_0));
        const HVX_VectorPair p0_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(i16_0));
        const HVX_VectorPair p1_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(i16_1));
        const HVX_VectorPair p1_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(i16_1));

        const HVX_Vector hi0 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p0_01)), da0[0]), v_dw0),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p1_01)), da1[0]), v_dw1));
        const HVX_Vector hi1 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p0_01)), da0[1]), v_dw0),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p1_01)), da1[1]), v_dw1));
        const HVX_Vector hi2 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p0_23)), da0[2]), v_dw0),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p1_23)), da1[2]), v_dw1));
        const HVX_Vector hi3 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p0_23)), da0[3]), v_dw0),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p1_23)), da1[3]), v_dw1));

        out_f16[0u * out_vec_stride] = hvx_vec_qf32_to_f16_clamped(lo_qf[0], hi0);
        out_f16[1u * out_vec_stride] = hvx_vec_qf32_to_f16_clamped(lo_qf[1], hi1);
        out_f16[2u * out_vec_stride] = hvx_vec_qf32_to_f16_clamped(lo_qf[2], hi2);
        out_f16[3u * out_vec_stride] = hvx_vec_qf32_to_f16_clamped(lo_qf[3], hi3);

        p0      += 128u;
        p1      += 128u;
        da0     += 4u;
        da1     += 4u;
        lo_qf   += 4u;
        out_f16 += 4u * out_vec_stride;
    }
}

#define DEFINE_W8A8_COL_CHUNK_MODE(DST_SFX, DST_T, ALIGN_MASK, STEP_1G, STEP_2G, STEP_NG, STEP_CHUNKED, SFX, STORE_MODE)       \
static __attribute__((noinline)) void transfer_output_chunk_w8a8_sm_to_##DST_SFX##_col_chunk_1g_##SFX##_##STORE_MODE(          \
        void * restrict dst_ptr,                                                                                               \
        const void * restrict bias,                                                                                            \
        const void * restrict vtcm_src_void,                                                                                   \
        const float * restrict vtcm_act_scales,                                                                                \
        const float * restrict vtcm_weight_scales,                                                                             \
        uint32_t start_row,                                                                                                    \
        uint32_t n_rows,                                                                                                       \
        uint32_t mc_pad,                                                                                                       \
        uint32_t c_first,                                                                                                      \
        uint32_t c_len,                                                                                                        \
        uint32_t total_n_cols,                                                                                                 \
        uint32_t n_groups,                                                                                                     \
        uint32_t dst_stride,                                                                                                   \
        uint32_t bias_stride,                                                                                                  \
        uint32_t dst_cols,                                                                                                     \
        size_t bias_elem_size) {                                                                                               \
    (void) mc_pad;                                                                                                             \
    (void) n_groups;                                                                                                           \
    DST_T * restrict dst              = (DST_T *) dst_ptr;                                                                     \
    const uint8_t * restrict vtcm_src = (const uint8_t *) vtcm_src_void;                                                       \
    const size_t total_col_tiles      = hmx_ceil_div(total_n_cols, 32);                                                        \
    const size_t row_tile_stride      = total_col_tiles * 2 * HTP_MM_HMX_TILE_SIZE;                                            \
    const size_t c0_first             = c_first / 32;                                                                          \
    const size_t limit_c              = hex_smin(c_len, dst_cols);                                                             \
    const size_t limit_c_aligned      = (limit_c & (ALIGN_MASK));                                                              \
    const size_t bias_row_bytes       = (size_t) bias_stride * bias_elem_size;                                                 \
    uint32_t da_buf[1][32] __attribute__((aligned(128)));                                                                      \
    for (size_t r_base = 0; r_base < n_rows; ) {                                                                               \
        const size_t r_idx_base = start_row + r_base;                                                                          \
        const size_t r_blk      = r_idx_base >> 5;                                                                             \
        const size_t r0         = r_idx_base >> 6;                                                                             \
        const size_t r_step     = hex_smin((size_t) n_rows - r_base, (size_t) (32u - (r_idx_base & 31u)));                     \
        const size_t r_end      = r_base + r_step;                                                                             \
        uint32_t (*da_ptr)[32]  = stage_act_scales_to_l1d(da_buf, vtcm_act_scales + (r_blk << 5), 0, 1);                       \
        for (size_t r = r_base; r < r_end; r += 4) {                                                                           \
            const size_t     r_idx0    = start_row + r;                                                                        \
            const size_t     rg        = (r_idx0 & 63u) >> 2;                                                                  \
            const size_t     lane      = r_idx0 & 31u;                                                                         \
            const uint32_t * da        = &da_ptr[0][lane];                                                                     \
            const uint8_t *  tile_base = vtcm_src + r0 * row_tile_stride + c0_first * 2 * HTP_MM_HMX_TILE_SIZE + rg * 128;     \
            const float *    dw_base   = vtcm_weight_scales + c0_first * 32;                                                   \
            DST_T *          out_row0  = dst + r * dst_stride;                                                                 \
            const uint8_t *  bias_row0 = HMX_INT_BIAS_ROW_##SFX(bias, r * bias_row_bytes);                                     \
            STEP_1G(SFX, STORE_MODE)                                                                                           \
        }                                                                                                                      \
        r_base = r_end;                                                                                                        \
    }                                                                                                                          \
}                                                                                                                              \
static __attribute__((noinline)) void transfer_output_chunk_w8a8_sm_to_##DST_SFX##_col_chunk_2g_##SFX##_##STORE_MODE(          \
        void * restrict dst_ptr,                                                                                               \
        const void * restrict bias,                                                                                            \
        const void * restrict vtcm_src_void,                                                                                   \
        const float * restrict vtcm_act_scales,                                                                                \
        const float * restrict vtcm_weight_scales,                                                                             \
        uint32_t start_row,                                                                                                    \
        uint32_t n_rows,                                                                                                       \
        uint32_t mc_pad,                                                                                                       \
        uint32_t c_first,                                                                                                      \
        uint32_t c_len,                                                                                                        \
        uint32_t total_n_cols,                                                                                                 \
        uint32_t n_groups,                                                                                                     \
        uint32_t dst_stride,                                                                                                   \
        uint32_t bias_stride,                                                                                                  \
        uint32_t dst_cols,                                                                                                     \
        size_t bias_elem_size) {                                                                                               \
    (void) n_groups;                                                                                                           \
    DST_T * restrict dst              = (DST_T *) dst_ptr;                                                                     \
    const uint8_t * restrict vtcm_src = (const uint8_t *) vtcm_src_void;                                                       \
    const size_t total_col_tiles      = hmx_ceil_div(total_n_cols, 32);                                                        \
    const size_t n_row_tiles_64       = mc_pad / 64;                                                                           \
    const size_t group_stride         = n_row_tiles_64 * total_col_tiles * 2 * HTP_MM_HMX_TILE_SIZE;                           \
    const size_t row_tile_stride      = total_col_tiles * 2 * HTP_MM_HMX_TILE_SIZE;                                            \
    const size_t c0_first             = c_first / 32;                                                                          \
    const size_t limit_c              = hex_smin(c_len, dst_cols);                                                             \
    const size_t limit_c_aligned      = (limit_c & (ALIGN_MASK));                                                              \
    const size_t bias_row_bytes       = (size_t) bias_stride * bias_elem_size;                                                 \
    uint32_t da_buf[2][32] __attribute__((aligned(128)));                                                                      \
    for (size_t r_base = 0; r_base < n_rows; ) {                                                                               \
        const size_t r_idx_base = start_row + r_base;                                                                          \
        const size_t r_blk      = r_idx_base >> 5;                                                                             \
        const size_t r0         = r_idx_base >> 6;                                                                             \
        const size_t r_step     = hex_smin((size_t) n_rows - r_base, (size_t) (32u - (r_idx_base & 31u)));                     \
        const size_t r_end      = r_base + r_step;                                                                             \
        uint32_t (*da_ptr)[32]  = stage_act_scales_to_l1d(da_buf, vtcm_act_scales + (r_blk << 5), mc_pad, 2);                  \
        for (size_t r = r_base; r < r_end; r += 4) {                                                                           \
            const size_t     r_idx0     = start_row + r;                                                                       \
            const size_t     rg         = (r_idx0 & 63u) >> 2;                                                                 \
            const size_t     lane       = r_idx0 & 31u;                                                                        \
            const uint32_t * da0        = &da_ptr[0][lane];                                                                    \
            const uint32_t * da1        = &da_ptr[1][lane];                                                                    \
            const uint8_t *  tile_base0 = vtcm_src + r0 * row_tile_stride + c0_first * 2 * HTP_MM_HMX_TILE_SIZE + rg * 128;    \
            const uint8_t *  tile_base1 = tile_base0 + group_stride;                                                           \
            const float *    dw_base    = vtcm_weight_scales + c0_first * 64;                                                  \
            DST_T *          out_row0   = dst + r * dst_stride;                                                                \
            const uint8_t *  bias_row0  = HMX_INT_BIAS_ROW_##SFX(bias, r * bias_row_bytes);                                    \
            STEP_2G(SFX, STORE_MODE)                                                                                           \
        }                                                                                                                      \
        r_base = r_end;                                                                                                        \
    }                                                                                                                          \
}                                                                                                                              \
static __attribute__((noinline)) void transfer_output_chunk_w8a8_sm_to_##DST_SFX##_col_chunk_ng_##SFX##_##STORE_MODE(          \
        void * restrict dst_ptr,                                                                                               \
        const void * restrict bias,                                                                                            \
        const void * restrict vtcm_src_void,                                                                                   \
        const float * restrict vtcm_act_scales,                                                                                \
        const float * restrict vtcm_weight_scales,                                                                             \
        uint32_t start_row,                                                                                                    \
        uint32_t n_rows,                                                                                                       \
        uint32_t mc_pad,                                                                                                       \
        uint32_t c_first,                                                                                                      \
        uint32_t c_len,                                                                                                        \
        uint32_t total_n_cols,                                                                                                 \
        uint32_t n_groups,                                                                                                     \
        uint32_t dst_stride,                                                                                                   \
        uint32_t bias_stride,                                                                                                  \
        uint32_t dst_cols,                                                                                                     \
        size_t bias_elem_size) {                                                                                               \
    DST_T * restrict dst              = (DST_T *) dst_ptr;                                                                     \
    const uint8_t * restrict vtcm_src = (const uint8_t *) vtcm_src_void;                                                       \
    const size_t total_col_tiles      = hmx_ceil_div(total_n_cols, 32);                                                        \
    const size_t n_row_tiles_64       = mc_pad / 64;                                                                           \
    const size_t group_stride         = n_row_tiles_64 * total_col_tiles * 2 * HTP_MM_HMX_TILE_SIZE;                           \
    const size_t row_tile_stride      = total_col_tiles * 2 * HTP_MM_HMX_TILE_SIZE;                                            \
    const size_t c0_first             = c_first / 32;                                                                          \
    const HVX_Vector sign_80          = Q6_Vb_vsplat_R(0x80);                                                                  \
    const size_t limit_c              = hex_smin(c_len, dst_cols);                                                             \
    const size_t limit_c_aligned      = (limit_c & (ALIGN_MASK));                                                              \
    const size_t bias_row_bytes       = (size_t) bias_stride * bias_elem_size;                                                 \
    const float * dw_base             = vtcm_weight_scales + c0_first * (size_t) n_groups * 32;                                \
    uint32_t da_buf[16][32] __attribute__((aligned(128)));                                                                     \
    for (size_t r_base = 0; r_base < n_rows; ) {                                                                               \
        const size_t r_idx_base = start_row + r_base;                                                                          \
        const size_t r_blk      = r_idx_base >> 5;                                                                             \
        const size_t r0         = r_idx_base >> 6;                                                                             \
        const size_t r_step     = hex_smin((size_t) n_rows - r_base, (size_t) (32u - (r_idx_base & 31u)));                     \
        const size_t r_end      = r_base + r_step;                                                                             \
        uint32_t (*da_ptr)[32]  = stage_act_scales_to_l1d(da_buf, vtcm_act_scales + (r_blk << 5), mc_pad, n_groups);           \
        for (size_t r = r_base; r < r_end; r += 4) {                                                                           \
            const size_t r_idx0 = start_row + r;                                                                               \
            const size_t rg     = (r_idx0 & 63u) >> 2;                                                                         \
            const size_t lane   = r_idx0 & 31u;                                                                                \
            const uint8_t *  tile_base     = vtcm_src + r0 * row_tile_stride + c0_first * 2 * HTP_MM_HMX_TILE_SIZE +           \
                                             rg * 128;                                                                         \
            const uint32_t * da_quad_base  = &da_ptr[0][lane];                                                                 \
            DST_T *          out_row_base  = dst + r * dst_stride;                                                             \
            const uint8_t *  bias_row_base = HMX_INT_BIAS_ROW_##SFX(bias, r * bias_row_bytes);                                 \
            STEP_NG(SFX, STORE_MODE)                                                                                           \
        }                                                                                                                      \
        r_base = r_end;                                                                                                        \
    }                                                                                                                          \
}                                                                                                                              \
static __attribute__((noinline)) void transfer_output_chunk_w8a8_sm_to_##DST_SFX##_col_chunk_chunked_##SFX##_##STORE_MODE(     \
        void * restrict dst_ptr,                                                                                               \
        const void * restrict bias,                                                                                            \
        const void * restrict vtcm_src_void,                                                                                   \
        const float * restrict vtcm_act_scales,                                                                                \
        const float * restrict vtcm_weight_scales,                                                                             \
        uint32_t start_row,                                                                                                    \
        uint32_t n_rows,                                                                                                       \
        uint32_t mc_pad,                                                                                                       \
        uint32_t c_first,                                                                                                      \
        uint32_t c_len,                                                                                                        \
        uint32_t total_n_cols,                                                                                                 \
        uint32_t n_groups,                                                                                                     \
        uint32_t dst_stride,                                                                                                   \
        uint32_t bias_stride,                                                                                                  \
        uint32_t dst_cols,                                                                                                     \
        size_t bias_elem_size) {                                                                                               \
    DST_T * restrict dst              = (DST_T *) dst_ptr;                                                                     \
    const uint8_t * restrict vtcm_src = (const uint8_t *) vtcm_src_void;                                                       \
    const size_t total_col_tiles      = hmx_ceil_div(total_n_cols, 32);                                                        \
    const size_t n_row_tiles_64       = mc_pad / 64;                                                                           \
    const size_t group_stride         = n_row_tiles_64 * total_col_tiles * 2 * HTP_MM_HMX_TILE_SIZE;                           \
    const size_t row_tile_stride      = total_col_tiles * 2 * HTP_MM_HMX_TILE_SIZE;                                            \
    const size_t c0_first             = c_first / 32;                                                                          \
    const HVX_Vector sign_80          = Q6_Vb_vsplat_R(0x80);                                                                  \
    const size_t limit_c              = hex_smin(c_len, dst_cols);                                                             \
    const size_t limit_c_aligned      = (limit_c & (ALIGN_MASK));                                                              \
    const size_t bias_row_bytes       = (size_t) bias_stride * bias_elem_size;                                                 \
    const float * dw_base             = vtcm_weight_scales + c0_first * (size_t) n_groups * 32;                                \
    uint32_t da_buf[16][32] __attribute__((aligned(128)));                                                                     \
    uint32_t (*da_ptr)[32] = da_buf;                                                                                           \
    for (size_t r_base = 0; r_base < n_rows; ) {                                                                               \
        const size_t r_idx_base           = start_row + r_base;                                                                \
        const size_t r_blk                = r_idx_base >> 5;                                                                   \
        const size_t r0                   = r_idx_base >> 6;                                                                   \
        const size_t r_step               = hex_smin((size_t) n_rows - r_base, (size_t) (32u - (r_idx_base & 31u)));           \
        const size_t r_end                = r_base + r_step;                                                                   \
        const float * act_scales_blk_base = vtcm_act_scales + (r_blk << 5);                                                    \
        for (size_t r = r_base; r < r_end; r += 4) {                                                                           \
            const size_t r_idx0 = start_row + r;                                                                               \
            const size_t rg     = (r_idx0 & 63u) >> 2;                                                                         \
            const size_t lane   = r_idx0 & 31u;                                                                                \
            const uint8_t * tile_base     = vtcm_src + r0 * row_tile_stride + c0_first * 2 * HTP_MM_HMX_TILE_SIZE + rg * 128;  \
            DST_T *         out_row_base  = dst + r * dst_stride;                                                              \
            const uint8_t * bias_row_base = HMX_INT_BIAS_ROW_##SFX(bias, r * bias_row_bytes);                                  \
            STEP_CHUNKED(SFX, STORE_MODE)                                                                                      \
        }                                                                                                                      \
        r_base = r_end;                                                                                                        \
    }                                                                                                                          \
}

#define DEFINE_W8A8_COL_CHUNK(DST_SFX, DST_T, ALIGN_MASK, STEP_1G, STEP_2G, STEP_NG, STEP_CHUNKED, SFX)          \
    DEFINE_W8A8_COL_CHUNK_MODE(DST_SFX, DST_T, ALIGN_MASK, STEP_1G, STEP_2G, STEP_NG, STEP_CHUNKED, SFX, nt)     \
    DEFINE_W8A8_COL_CHUNK_MODE(DST_SFX, DST_T, ALIGN_MASK, STEP_1G, STEP_2G, STEP_NG, STEP_CHUNKED, SFX, u)

DEFINE_W8A8_COL_CHUNK(fp32, float,  ~31u, W8A8_COL_STEP_1G_FP32, W8A8_COL_STEP_2G_FP32, W8A8_COL_STEP_NG_FP32, W8A8_COL_STEP_CHUNKED_FP32, none)
DEFINE_W8A8_COL_CHUNK(fp32, float,  ~31u, W8A8_COL_STEP_1G_FP32, W8A8_COL_STEP_2G_FP32, W8A8_COL_STEP_NG_FP32, W8A8_COL_STEP_CHUNKED_FP32, f16)
DEFINE_W8A8_COL_CHUNK(fp32, float,  ~31u, W8A8_COL_STEP_1G_FP32, W8A8_COL_STEP_2G_FP32, W8A8_COL_STEP_NG_FP32, W8A8_COL_STEP_CHUNKED_FP32, f32)
DEFINE_W8A8_COL_CHUNK(fp16, __fp16, ~63u, W8A8_COL_STEP_1G_FP16, W8A8_COL_STEP_2G_FP16, W8A8_COL_STEP_NG_FP16, W8A8_COL_STEP_CHUNKED_FP16, none)
DEFINE_W8A8_COL_CHUNK(fp16, __fp16, ~63u, W8A8_COL_STEP_1G_FP16, W8A8_COL_STEP_2G_FP16, W8A8_COL_STEP_NG_FP16, W8A8_COL_STEP_CHUNKED_FP16, f16)
DEFINE_W8A8_COL_CHUNK(fp16, __fp16, ~63u, W8A8_COL_STEP_1G_FP16, W8A8_COL_STEP_2G_FP16, W8A8_COL_STEP_NG_FP16, W8A8_COL_STEP_CHUNKED_FP16, f32)

#define W8A8_SCAT_STEP_1G_FP32                                                             \
    for (size_t c = 0; c < limit_c_aligned; c += 32) {                                     \
        HVX_Vector v0, v1 = Q6_V_vzero(), v2 = Q6_V_vzero(), v3 = Q6_V_vzero();            \
        w8a8_sm_eval_tile_quad_1g_none(tile_base, dw_base, c, da,                          \
                                       NULL, 0, n_rows, r, false, &v0, &v1, &v2, &v3);     \
        hvx_vmemu(out_row0 + c) = v0;                                                      \
        if (out_row1) hvx_vmemu(out_row1 + c) = v1;                                        \
        if (out_row2) hvx_vmemu(out_row2 + c) = v2;                                        \
        if (out_row3) hvx_vmemu(out_row3 + c) = v3;                                        \
    }                                                                                      \
    if (limit_c_aligned < limit_c) {                                                       \
        const size_t c           = limit_c_aligned;                                        \
        const size_t valid_bytes = (limit_c - c) * sizeof(float);                          \
        HVX_Vector v0, v1 = Q6_V_vzero(), v2 = Q6_V_vzero(), v3 = Q6_V_vzero();            \
        w8a8_sm_eval_tile_quad_1g_none(tile_base, dw_base, c, da,                          \
                                       NULL, 0, n_rows, r, false, &v0, &v1, &v2, &v3);     \
        hvx_vec_store_u(out_row0 + c, valid_bytes, v0);                                    \
        if (out_row1) hvx_vec_store_u(out_row1 + c, valid_bytes, v1);                      \
        if (out_row2) hvx_vec_store_u(out_row2 + c, valid_bytes, v2);                      \
        if (out_row3) hvx_vec_store_u(out_row3 + c, valid_bytes, v3);                      \
    }

#define W8A8_SCAT_STEP_2G_FP32                                                                       \
    for (size_t c = 0; c < limit_c_aligned; c += 32) {                                               \
        HVX_Vector v0, v1 = Q6_V_vzero(), v2 = Q6_V_vzero(), v3 = Q6_V_vzero();                      \
        w8a8_sm_eval_tile_quad_2g_none(tile_base0, tile_base1, dw_base, c, da0, da1,                 \
                                       NULL, 0, n_rows, r, false, &v0, &v1, &v2, &v3);               \
        hvx_vmemu(out_row0 + c) = v0;                                                                \
        if (out_row1) hvx_vmemu(out_row1 + c) = v1;                                                  \
        if (out_row2) hvx_vmemu(out_row2 + c) = v2;                                                  \
        if (out_row3) hvx_vmemu(out_row3 + c) = v3;                                                  \
    }                                                                                                \
    if (limit_c_aligned < limit_c) {                                                                 \
        const size_t c           = limit_c_aligned;                                                  \
        const size_t valid_bytes = (limit_c - c) * sizeof(float);                                    \
        HVX_Vector v0, v1 = Q6_V_vzero(), v2 = Q6_V_vzero(), v3 = Q6_V_vzero();                      \
        w8a8_sm_eval_tile_quad_2g_none(tile_base0, tile_base1, dw_base, c, da0, da1,                 \
                                       NULL, 0, n_rows, r, false, &v0, &v1, &v2, &v3);               \
        hvx_vec_store_u(out_row0 + c, valid_bytes, v0);                                              \
        if (out_row1) hvx_vec_store_u(out_row1 + c, valid_bytes, v1);                                \
        if (out_row2) hvx_vec_store_u(out_row2 + c, valid_bytes, v2);                                \
        if (out_row3) hvx_vec_store_u(out_row3 + c, valid_bytes, v3);                                \
    }

#define W8A8_SCAT_STEP_NG_FP32                                                                          \
    for (size_t c = 0; c < limit_c_aligned; c += 32) {                                                  \
        HVX_Vector v0, v1 = Q6_V_vzero(), v2 = Q6_V_vzero(), v3 = Q6_V_vzero();                         \
        w8a8_sm_eval_tile_quad_ng_none(tile_base, dw_base, group_stride, n_groups, da_quad_base,        \
                                       sign_80, NULL, c, 0, n_rows, r, false, &v0, &v1, &v2, &v3);      \
        hvx_vmemu(out_row0 + c) = v0;                                                                   \
        if (out_row1) hvx_vmemu(out_row1 + c) = v1;                                                     \
        if (out_row2) hvx_vmemu(out_row2 + c) = v2;                                                     \
        if (out_row3) hvx_vmemu(out_row3 + c) = v3;                                                     \
    }                                                                                                   \
    if (limit_c_aligned < limit_c) {                                                                    \
        const size_t c           = limit_c_aligned;                                                     \
        const size_t valid_bytes = (limit_c - c) * sizeof(float);                                       \
        HVX_Vector v0, v1 = Q6_V_vzero(), v2 = Q6_V_vzero(), v3 = Q6_V_vzero();                         \
        w8a8_sm_eval_tile_quad_ng_none(tile_base, dw_base, group_stride, n_groups, da_quad_base,        \
                                       sign_80, NULL, c, 0, n_rows, r, false, &v0, &v1, &v2, &v3);      \
        hvx_vec_store_u(out_row0 + c, valid_bytes, v0);                                                 \
        if (out_row1) hvx_vec_store_u(out_row1 + c, valid_bytes, v1);                                   \
        if (out_row2) hvx_vec_store_u(out_row2 + c, valid_bytes, v2);                                   \
        if (out_row3) hvx_vec_store_u(out_row3 + c, valid_bytes, v3);                                   \
    }

#define W8A8_SCAT_STEP_CHUNKED_FP32                                                                          \
    for (size_t c = 0; c < limit_c_aligned; c += 32) {                                                       \
        HVX_Vector v0, v1 = Q6_V_vzero(), v2 = Q6_V_vzero(), v3 = Q6_V_vzero();                              \
        w8a8_sm_eval_tile_quad_chunked_none(tile_base, dw_base, act_scales_blk_base, group_stride, mc_pad,   \
                                            n_groups, lane, da_ptr, sign_80, NULL, c, 0, n_rows, r, false,   \
                                            &v0, &v1, &v2, &v3);                                             \
        hvx_vmemu(out_row0 + c) = v0;                                                                        \
        if (out_row1) hvx_vmemu(out_row1 + c) = v1;                                                          \
        if (out_row2) hvx_vmemu(out_row2 + c) = v2;                                                          \
        if (out_row3) hvx_vmemu(out_row3 + c) = v3;                                                          \
    }                                                                                                        \
    if (limit_c_aligned < limit_c) {                                                                         \
        const size_t c           = limit_c_aligned;                                                          \
        const size_t valid_bytes = (limit_c - c) * sizeof(float);                                            \
        HVX_Vector v0, v1 = Q6_V_vzero(), v2 = Q6_V_vzero(), v3 = Q6_V_vzero();                              \
        w8a8_sm_eval_tile_quad_chunked_none(tile_base, dw_base, act_scales_blk_base, group_stride, mc_pad,   \
                                            n_groups, lane, da_ptr, sign_80, NULL, c, 0, n_rows, r, false,   \
                                            &v0, &v1, &v2, &v3);                                             \
        hvx_vec_store_u(out_row0 + c, valid_bytes, v0);                                                      \
        if (out_row1) hvx_vec_store_u(out_row1 + c, valid_bytes, v1);                                        \
        if (out_row2) hvx_vec_store_u(out_row2 + c, valid_bytes, v2);                                        \
        if (out_row3) hvx_vec_store_u(out_row3 + c, valid_bytes, v3);                                        \
    }

#define W8A8_SCAT_STEP_1G_FP16                                                                               \
    for (size_t c = 0; c < limit_c_aligned; c += 64) {                                                       \
        HVX_Vector v0_lo, v1_lo = Q6_V_vzero(), v2_lo = Q6_V_vzero(), v3_lo = Q6_V_vzero();                  \
        HVX_Vector v0_hi, v1_hi = Q6_V_vzero(), v2_hi = Q6_V_vzero(), v3_hi = Q6_V_vzero();                  \
        w8a8_sm_eval_tile_quad_1g_none(tile_base, dw_base, c, da,                                            \
                                       NULL, 0, n_rows, r, false, &v0_lo, &v1_lo, &v2_lo, &v3_lo);           \
        w8a8_sm_eval_tile_quad_1g_none(tile_base, dw_base, c + 32, da,                                       \
                                       NULL, 0, n_rows, r, false, &v0_hi, &v1_hi, &v2_hi, &v3_hi);           \
        hvx_vmemu(out_row0 + c) = hvx_vec_f32_to_f16_clamped(v0_lo, v0_hi);                                  \
        if (out_row1) hvx_vmemu(out_row1 + c) = hvx_vec_f32_to_f16_clamped(v1_lo, v1_hi);                    \
        if (out_row2) hvx_vmemu(out_row2 + c) = hvx_vec_f32_to_f16_clamped(v2_lo, v2_hi);                    \
        if (out_row3) hvx_vmemu(out_row3 + c) = hvx_vec_f32_to_f16_clamped(v3_lo, v3_hi);                    \
    }                                                                                                        \
    if (limit_c_aligned < limit_c) {                                                                         \
        const size_t c           = limit_c_aligned;                                                          \
        const size_t valid_c     = limit_c - c;                                                              \
        const size_t valid_bytes = valid_c * sizeof(__fp16);                                                 \
        HVX_Vector v0_lo, v1_lo = Q6_V_vzero(), v2_lo = Q6_V_vzero(), v3_lo = Q6_V_vzero();                  \
        HVX_Vector v0_hi = Q6_V_vzero(), v1_hi = Q6_V_vzero(), v2_hi = Q6_V_vzero(), v3_hi = Q6_V_vzero();   \
        w8a8_sm_eval_tile_quad_1g_none(tile_base, dw_base, c, da,                                            \
                                       NULL, 0, n_rows, r, false, &v0_lo, &v1_lo, &v2_lo, &v3_lo);           \
        if (valid_c > 32) {                                                                                  \
            w8a8_sm_eval_tile_quad_1g_none(tile_base, dw_base, c + 32, da,                                   \
                                           NULL, 0, n_rows, r, false, &v0_hi, &v1_hi, &v2_hi, &v3_hi);       \
        }                                                                                                    \
        hvx_vec_store_u(out_row0 + c, valid_bytes, hvx_vec_f32_to_f16_clamped(v0_lo, v0_hi));                \
        if (out_row1) hvx_vec_store_u(out_row1 + c, valid_bytes, hvx_vec_f32_to_f16_clamped(v1_lo, v1_hi));  \
        if (out_row2) hvx_vec_store_u(out_row2 + c, valid_bytes, hvx_vec_f32_to_f16_clamped(v2_lo, v2_hi));  \
        if (out_row3) hvx_vec_store_u(out_row3 + c, valid_bytes, hvx_vec_f32_to_f16_clamped(v3_lo, v3_hi));  \
    }

#define W8A8_SCAT_STEP_2G_FP16                                                                               \
    for (size_t c = 0; c < limit_c_aligned; c += 64) {                                                       \
        HVX_Vector v0_lo, v1_lo = Q6_V_vzero(), v2_lo = Q6_V_vzero(), v3_lo = Q6_V_vzero();                  \
        HVX_Vector v0_hi, v1_hi = Q6_V_vzero(), v2_hi = Q6_V_vzero(), v3_hi = Q6_V_vzero();                  \
        w8a8_sm_eval_tile_quad_2g_none(tile_base0, tile_base1, dw_base, c, da0, da1,                         \
                                       NULL, 0, n_rows, r, false, &v0_lo, &v1_lo, &v2_lo, &v3_lo);           \
        w8a8_sm_eval_tile_quad_2g_none(tile_base0, tile_base1, dw_base, c + 32, da0, da1,                    \
                                       NULL, 0, n_rows, r, false, &v0_hi, &v1_hi, &v2_hi, &v3_hi);           \
        hvx_vmemu(out_row0 + c) = hvx_vec_f32_to_f16_clamped(v0_lo, v0_hi);                                  \
        if (out_row1) hvx_vmemu(out_row1 + c) = hvx_vec_f32_to_f16_clamped(v1_lo, v1_hi);                    \
        if (out_row2) hvx_vmemu(out_row2 + c) = hvx_vec_f32_to_f16_clamped(v2_lo, v2_hi);                    \
        if (out_row3) hvx_vmemu(out_row3 + c) = hvx_vec_f32_to_f16_clamped(v3_lo, v3_hi);                    \
    }                                                                                                        \
    if (limit_c_aligned < limit_c) {                                                                         \
        const size_t c           = limit_c_aligned;                                                          \
        const size_t valid_c     = limit_c - c;                                                              \
        const size_t valid_bytes = valid_c * sizeof(__fp16);                                                 \
        HVX_Vector v0_lo, v1_lo = Q6_V_vzero(), v2_lo = Q6_V_vzero(), v3_lo = Q6_V_vzero();                  \
        HVX_Vector v0_hi = Q6_V_vzero(), v1_hi = Q6_V_vzero(), v2_hi = Q6_V_vzero(), v3_hi = Q6_V_vzero();   \
        w8a8_sm_eval_tile_quad_2g_none(tile_base0, tile_base1, dw_base, c, da0, da1,                         \
                                       NULL, 0, n_rows, r, false, &v0_lo, &v1_lo, &v2_lo, &v3_lo);           \
        if (valid_c > 32) {                                                                                  \
            w8a8_sm_eval_tile_quad_2g_none(tile_base0, tile_base1, dw_base, c + 32, da0, da1,                \
                                           NULL, 0, n_rows, r, false, &v0_hi, &v1_hi, &v2_hi, &v3_hi);       \
        }                                                                                                    \
        hvx_vec_store_u(out_row0 + c, valid_bytes, hvx_vec_f32_to_f16_clamped(v0_lo, v0_hi));                \
        if (out_row1) hvx_vec_store_u(out_row1 + c, valid_bytes, hvx_vec_f32_to_f16_clamped(v1_lo, v1_hi));  \
        if (out_row2) hvx_vec_store_u(out_row2 + c, valid_bytes, hvx_vec_f32_to_f16_clamped(v2_lo, v2_hi));  \
        if (out_row3) hvx_vec_store_u(out_row3 + c, valid_bytes, hvx_vec_f32_to_f16_clamped(v3_lo, v3_hi));  \
    }

#define W8A8_SCAT_STEP_NG_FP16                                                                                 \
    for (size_t c = 0; c < limit_c_aligned; c += 64) {                                                         \
        HVX_Vector v0_lo, v1_lo = Q6_V_vzero(), v2_lo = Q6_V_vzero(), v3_lo = Q6_V_vzero();                    \
        HVX_Vector v0_hi, v1_hi = Q6_V_vzero(), v2_hi = Q6_V_vzero(), v3_hi = Q6_V_vzero();                    \
        w8a8_sm_eval_tile_quad_ng_none(tile_base, dw_base, group_stride, n_groups, da_quad_base, sign_80,      \
                                       NULL, c, 0, n_rows, r, false, &v0_lo, &v1_lo, &v2_lo, &v3_lo);          \
        w8a8_sm_eval_tile_quad_ng_none(tile_base, dw_base, group_stride, n_groups, da_quad_base, sign_80,      \
                                       NULL, c + 32, 0, n_rows, r, false, &v0_hi, &v1_hi, &v2_hi, &v3_hi);     \
        hvx_vmemu(out_row0 + c) = hvx_vec_f32_to_f16_clamped(v0_lo, v0_hi);                                    \
        if (out_row1) hvx_vmemu(out_row1 + c) = hvx_vec_f32_to_f16_clamped(v1_lo, v1_hi);                      \
        if (out_row2) hvx_vmemu(out_row2 + c) = hvx_vec_f32_to_f16_clamped(v2_lo, v2_hi);                      \
        if (out_row3) hvx_vmemu(out_row3 + c) = hvx_vec_f32_to_f16_clamped(v3_lo, v3_hi);                      \
    }                                                                                                          \
    if (limit_c_aligned < limit_c) {                                                                           \
        const size_t c           = limit_c_aligned;                                                            \
        const size_t valid_c     = limit_c - c;                                                                \
        const size_t valid_bytes = valid_c * sizeof(__fp16);                                                   \
        HVX_Vector v0_lo, v1_lo = Q6_V_vzero(), v2_lo = Q6_V_vzero(), v3_lo = Q6_V_vzero();                    \
        HVX_Vector v0_hi = Q6_V_vzero(), v1_hi = Q6_V_vzero(), v2_hi = Q6_V_vzero(), v3_hi = Q6_V_vzero();     \
        w8a8_sm_eval_tile_quad_ng_none(tile_base, dw_base, group_stride, n_groups, da_quad_base, sign_80,      \
                                       NULL, c, 0, n_rows, r, false, &v0_lo, &v1_lo, &v2_lo, &v3_lo);          \
        if (valid_c > 32) {                                                                                    \
            w8a8_sm_eval_tile_quad_ng_none(tile_base, dw_base, group_stride, n_groups, da_quad_base, sign_80,  \
                                           NULL, c + 32, 0, n_rows, r, false, &v0_hi, &v1_hi, &v2_hi, &v3_hi); \
        }                                                                                                      \
        hvx_vec_store_u(out_row0 + c, valid_bytes, hvx_vec_f32_to_f16_clamped(v0_lo, v0_hi));                  \
        if (out_row1) hvx_vec_store_u(out_row1 + c, valid_bytes, hvx_vec_f32_to_f16_clamped(v1_lo, v1_hi));    \
        if (out_row2) hvx_vec_store_u(out_row2 + c, valid_bytes, hvx_vec_f32_to_f16_clamped(v2_lo, v2_hi));    \
        if (out_row3) hvx_vec_store_u(out_row3 + c, valid_bytes, hvx_vec_f32_to_f16_clamped(v3_lo, v3_hi));    \
    }

#define W8A8_SCAT_STEP_CHUNKED_FP16                                                                               \
    for (size_t c = 0; c < limit_c_aligned; c += 64) {                                                            \
        HVX_Vector v0_lo, v1_lo = Q6_V_vzero(), v2_lo = Q6_V_vzero(), v3_lo = Q6_V_vzero();                       \
        HVX_Vector v0_hi, v1_hi = Q6_V_vzero(), v2_hi = Q6_V_vzero(), v3_hi = Q6_V_vzero();                       \
        w8a8_sm_eval_tile_quad_chunked_none(tile_base, dw_base, act_scales_blk_base, group_stride, mc_pad,        \
                                            n_groups, lane, da_ptr, sign_80, NULL, c, 0, n_rows, r, false,        \
                                            &v0_lo, &v1_lo, &v2_lo, &v3_lo);                                      \
        w8a8_sm_eval_tile_quad_chunked_none(tile_base, dw_base, act_scales_blk_base, group_stride, mc_pad,        \
                                            n_groups, lane, da_ptr, sign_80, NULL, c + 32, 0, n_rows, r, false,   \
                                            &v0_hi, &v1_hi, &v2_hi, &v3_hi);                                      \
        hvx_vmemu(out_row0 + c) = hvx_vec_f32_to_f16_clamped(v0_lo, v0_hi);                                       \
        if (out_row1) hvx_vmemu(out_row1 + c) = hvx_vec_f32_to_f16_clamped(v1_lo, v1_hi);                         \
        if (out_row2) hvx_vmemu(out_row2 + c) = hvx_vec_f32_to_f16_clamped(v2_lo, v2_hi);                         \
        if (out_row3) hvx_vmemu(out_row3 + c) = hvx_vec_f32_to_f16_clamped(v3_lo, v3_hi);                         \
    }                                                                                                             \
    if (limit_c_aligned < limit_c) {                                                                              \
        const size_t c           = limit_c_aligned;                                                               \
        const size_t valid_c     = limit_c - c;                                                                   \
        const size_t valid_bytes = valid_c * sizeof(__fp16);                                                      \
        HVX_Vector v0_lo, v1_lo = Q6_V_vzero(), v2_lo = Q6_V_vzero(), v3_lo = Q6_V_vzero();                       \
        HVX_Vector v0_hi = Q6_V_vzero(), v1_hi = Q6_V_vzero(), v2_hi = Q6_V_vzero(), v3_hi = Q6_V_vzero();        \
        w8a8_sm_eval_tile_quad_chunked_none(tile_base, dw_base, act_scales_blk_base, group_stride, mc_pad,        \
                                            n_groups, lane, da_ptr, sign_80, NULL, c, 0, n_rows, r, false,        \
                                            &v0_lo, &v1_lo, &v2_lo, &v3_lo);                                      \
        if (valid_c > 32) {                                                                                       \
            w8a8_sm_eval_tile_quad_chunked_none(tile_base, dw_base, act_scales_blk_base, group_stride, mc_pad,    \
                                                n_groups, lane, da_ptr, sign_80, NULL, c + 32, 0, n_rows, r,      \
                                                false, &v0_hi, &v1_hi, &v2_hi, &v3_hi);                           \
        }                                                                                                         \
        hvx_vec_store_u(out_row0 + c, valid_bytes, hvx_vec_f32_to_f16_clamped(v0_lo, v0_hi));                     \
        if (out_row1) hvx_vec_store_u(out_row1 + c, valid_bytes, hvx_vec_f32_to_f16_clamped(v1_lo, v1_hi));       \
        if (out_row2) hvx_vec_store_u(out_row2 + c, valid_bytes, hvx_vec_f32_to_f16_clamped(v2_lo, v2_hi));       \
        if (out_row3) hvx_vec_store_u(out_row3 + c, valid_bytes, hvx_vec_f32_to_f16_clamped(v3_lo, v3_hi));       \
    }

typedef void (*w8a8_output_col_chunk_fn_t)(
        void * restrict dst,
        const void * restrict bias,
        const void * restrict vtcm_src,
        const float * restrict vtcm_act_scales,
        const float * restrict vtcm_weight_scales,
        uint32_t start_row,
        uint32_t n_rows,
        uint32_t mc_pad,
        uint32_t c_first,
        uint32_t c_len,
        uint32_t total_n_cols,
        uint32_t n_groups,
        uint32_t dst_stride,
        uint32_t bias_stride,
        uint32_t dst_cols,
        size_t bias_elem_size);

#define HMX_SELECT_W8A8_COL_FN(DST_SFX, GRP_SFX, bias, bias_f16, dst_aligned_nt)                               \
    ((dst_aligned_nt)                                                                                          \
        ? (!(bias) ? transfer_output_chunk_w8a8_sm_to_##DST_SFX##_col_chunk_##GRP_SFX##_none_nt                \
                   : ((bias_f16) ? transfer_output_chunk_w8a8_sm_to_##DST_SFX##_col_chunk_##GRP_SFX##_f16_nt   \
                                 : transfer_output_chunk_w8a8_sm_to_##DST_SFX##_col_chunk_##GRP_SFX##_f32_nt)) \
        : (!(bias) ? transfer_output_chunk_w8a8_sm_to_##DST_SFX##_col_chunk_##GRP_SFX##_none_u                 \
                   : ((bias_f16) ? transfer_output_chunk_w8a8_sm_to_##DST_SFX##_col_chunk_##GRP_SFX##_f16_u    \
                                 : transfer_output_chunk_w8a8_sm_to_##DST_SFX##_col_chunk_##GRP_SFX##_f32_u)))

static inline w8a8_output_col_chunk_fn_t resolve_w8a8_output_col_chunk_fn(
        uint32_t n_groups,
        size_t dst_elem_size,
        const void * bias,
        size_t bias_elem_size,
        bool dst_aligned_nt) {
    const bool dst_f16  = (dst_elem_size == sizeof(__fp16));
    const bool bias_f16 = (bias_elem_size == sizeof(__fp16));
    if (dst_f16) {
        if (n_groups <= 1u) {
            return HMX_SELECT_W8A8_COL_FN(fp16, 1g, bias, bias_f16, dst_aligned_nt);
        }
        if (n_groups == 2u) {
            return HMX_SELECT_W8A8_COL_FN(fp16, 2g, bias, bias_f16, dst_aligned_nt);
        }
        if (n_groups <= 16u) {
            return HMX_SELECT_W8A8_COL_FN(fp16, ng, bias, bias_f16, dst_aligned_nt);
        }
        return HMX_SELECT_W8A8_COL_FN(fp16, chunked, bias, bias_f16, dst_aligned_nt);
    }
    if (n_groups <= 1u) {
        return HMX_SELECT_W8A8_COL_FN(fp32, 1g, bias, bias_f16, dst_aligned_nt);
    }
    if (n_groups == 2u) {
        return HMX_SELECT_W8A8_COL_FN(fp32, 2g, bias, bias_f16, dst_aligned_nt);
    }
    if (n_groups <= 16u) {
        return HMX_SELECT_W8A8_COL_FN(fp32, ng, bias, bias_f16, dst_aligned_nt);
    }
    return HMX_SELECT_W8A8_COL_FN(fp32, chunked, bias, bias_f16, dst_aligned_nt);
}

