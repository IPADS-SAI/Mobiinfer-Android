// W8A8 for MobiInfer hexagon-tiled-v1. The DMA source stays compressed.
#pragma once

static inline HVX_Vector w8_g16_indices(const HVX_Vector * t, int type, int half, int g) {
    if (type == HTP_TYPE_IQ5_NL_G16) {
        return unpack_iq5_nl_g16_u5(t[4 * half + g / 2], t[8 + half], g, Q6_Vb_vsplat_R(15));
    }
    const int  base = half * (type == HTP_TYPE_IQ3_NL_G16 ? 3 : 2);
    HVX_Vector lo   = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(t[base + g / 4], 2 * (g % 4)), Q6_Vb_vsplat_R(3));
    if (type == HTP_TYPE_IQ3_NL_G16) {
        lo = Q6_V_vandor_VQR(lo, Q6_Q_vand_VR(t[base + 2], 0x01010101u << g), 0x04040404);
    }
    return lo;
}

// HQ2 and HQ4 need an extra bit of headroom for coherent FWHT sums.
// Keep the corresponding post-scale in sync with the PTQ replay.
static inline int w8_fwht_shift(int type) {
    return type == HTP_TYPE_IQ2_NL_G16 || type == HTP_TYPE_IQ4_NL ? 7 : 6;
}

// Each vector holds four adjacent K positions for each of 32 output channels.
// Keep the two G16 multipliers distinct until the signed integer rescale.
static inline __attribute__((always_inline)) void w8_pack_tile(const HVX_Vector * t,
                                                               int                type,
                                                               int                half,
                                                               HVX_Vector         lut,
                                                               HVX_Vector         m0,
                                                               HVX_Vector         m1,
                                                               HVX_Vector *       out,
                                                               HVX_Vector *       sum,
                                                               HVX_Vector *       l1,
                                                               bool               fwht) {
    HVX_Vector lo[8], hi[8];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        HVX_Vector a, b;
        if (type == HTP_TYPE_Q8_0) {
            a = Q6_Vh_vshuff_Vh(t[2 * i]);
            b = Q6_Vh_vshuff_Vh(t[2 * i + 1]);
        } else if (type == HTP_TYPE_Q4_0 || type == HTP_TYPE_IQ4_NL) {
            HVX_VectorPair pair = unpack_and_interleave_iq4nl_x2(t[i], Q6_Vb_vsplat_R(15), lut);
            a                   = Q6_V_lo_W(pair);
            b                   = Q6_V_hi_W(pair);
        } else {
            a = Q6_Vb_vlut32_VbVbI(w8_g16_indices(t, type, half, 2 * i), lut, 0);
            b = Q6_Vb_vlut32_VbVbI(w8_g16_indices(t, type, half, 2 * i + 1), lut, 0);
        }
        hmx_w8a8_rescale_pair_wb_ex(a, b, i < 2 ? m0 : m1, out, i, sum, l1, lo, hi, fwht);
    }
    if (fwht) {
        hmx_w8a8_fwht32_s345_store(lo, hi, out, sum, l1, w8_fwht_shift(type));
    }
}

// The transform needs sixteen live temporaries. Keep those separate from
// the outer rescale loop's vector registers and predicate state.
static __attribute__((noinline)) void w8_fwht_tile(const HVX_Vector *t, int type, int half, HVX_Vector lut,
                                                    HVX_Vector m0, HVX_Vector m1, HVX_Vector *out, HVX_Vector *sum, HVX_Vector *l1) {
    w8_pack_tile(t, type, half, lut, m0, m1, out, sum, l1, true);
}

// UE5M3 -> round(127 * d / peak) for all four G16 blocks in a 64-K tile.
// The exponent is biased equally on both operands. A subnormal has exponent
// one and no implicit leading bit. The reciprocal LUT is ceil(127*256/m)
// for m=1..15 and produces the exact rounded ratio for every valid code pair.
static inline HVX_Vector w8_g16_mantissa(HVX_Vector d) {
    return Q6_V_vor_VV(Q6_V_vand_VV(d, Q6_Vb_vsplat_R(7)), Q6_Vub_vmin_VubVub(
        Q6_V_vand_VV(d, Q6_Vb_vsplat_R(0xf8)), Q6_Vb_vsplat_R(8)));
}

static inline HVX_Vector w8_g16_exp(HVX_Vector d) {
    return Q6_Vub_vmax_VubVub(Q6_Vub_vlsr_VubR(d, 3), Q6_Vb_vsplat_R(1));
}

static inline HVX_VectorPair w8_g16_recip(HVX_Vector peak) {
    static const uint16_t table[64] __attribute__((aligned(128))) = {
        0, 0, 32512, 0, 16256, 0, 10838, 0, 8128, 0, 6503, 0, 5419, 0, 4645, 0,
        4064, 0, 3613, 0, 3252, 0, 2956, 0, 2710, 0, 2501, 0, 2323, 0, 2168, 0,
    };
    return Q6_Wh_vlut16_VbVhR(w8_g16_mantissa(peak), hvx_vmem(table), 0);
}

static inline HVX_Vector w8_g16_mult(HVX_Vector sc, HVX_Vector peak_exp, HVX_VectorPair inv) {
    const HVX_Vector mask = Q6_Vh_vsplat_R(255);
    const HVX_Vector m = w8_g16_mantissa(sc);
    const HVX_Vector exp = Q6_Vub_vmin_VubVub(Q6_Vb_vsub_VbVb(peak_exp, w8_g16_exp(sc)), Q6_Vb_vsplat_R(15));
    // m * inv fits in 16 unsigned bits. Shift once before signed shifts.
    HVX_Vector lo = Q6_Vh_vmpyi_VhVh(Q6_V_vand_VV(m, mask), Q6_V_lo_W(inv));
    HVX_Vector hi = Q6_Vh_vmpyi_VhVh(Q6_Vuh_vlsr_VuhR(m, 8), Q6_V_hi_W(inv));
    lo = Q6_Vh_vasr_VhVh(Q6_Vuh_vlsr_VuhR(lo, 1), Q6_V_vand_VV(exp, mask));
    hi = Q6_Vh_vasr_VhVh(Q6_Vuh_vlsr_VuhR(hi, 1), Q6_Vuh_vlsr_VuhR(exp, 8));
#if __HVX_ARCH__ >= 79
    return Q6_Vb_vasr_VhVhR_rnd_sat(hi, lo, 7);
#else
    return Q6_Vub_vround_VuhVuh_sat(Q6_Vh_vasl_VhR(hi, 1), Q6_Vh_vasl_VhR(lo, 1));
#endif
}

static inline __attribute__((always_inline)) void
w8_pack_group(const uint8_t * raw, int type, int tiles, uint8_t * out, float * scales, HVX_Vector * bias, bool fwht) {
    static const int8_t q40[128]
        __attribute__((aligned(128))) = { -128, 0, -112, 0, -96, 0, -80, 0, -64, 0, -48, 0, -32, 0, -16, 0,
                                          0,    0, 16,   0, 32,  0, 48,  0, 64,  0, 80,  0, 96,  0, 112, 0 };
    const int       stride            = htp_tensor_get_tile_padded_size(type);
    const bool      g16               = htp_tensor_get_tile_k(type) == 64;
    const uint8_t * table             = type == HTP_TYPE_IQ2_NL_G16 ? kvalues_iq2nl_u8_lut :
                                        type == HTP_TYPE_IQ3_NL_G16 ? kvalues_iq3nl_u8_lut :
                                                                      kvalues_iq5nl_u8_lut;
    HVX_Vector      lut               = g16                   ? Q6_V_vxor_VV(hvx_vmem(table), Q6_Vb_vsplat_R(128)) :
                                        type == HTP_TYPE_Q4_0 ? hvx_vmem(q40) :
                                                                hvx_vmem(kvalues_iq4nl_lut);
    HVX_Vector      peak              = Q6_V_vzero();
    for (int i = 0; i < tiles; i += g16 ? 2 : 1) {
        HVX_Vector sc = hvx_vmem(raw + (i / (1 + g16) + 1) * stride - 128);
        if (g16) {
            peak = Q6_Vub_vmax_VubVub(peak, sc);
        } else {
            peak = Q6_Vh_vmax_VhVh(peak, Q6_V_vand_VV(sc, Q6_Vh_vsplat_R(0x7fff)));
        }
    }
    HVX_Vector max_sf;
    HVX_Vector sum = Q6_V_vzero(), l1 = Q6_V_vzero();
    if (g16) {
        peak = Q6_Vub_vmax_VubVub(peak, Q6_V_vror_VR(peak, 64));
        peak = Q6_Vub_vmax_VubVub(peak, Q6_V_vror_VR(peak, 32));
        const HVX_Vector peak_exp = w8_g16_exp(peak);
        const HVX_VectorPair inv = w8_g16_recip(peak);
        max_sf = Q6_V_lo_W(hvx_vec_f16_to_f32(Q6_V_lo_W(hvx_ue5m3_unpack_fp16(peak))));
        for (int i = 0; i < tiles; i += 2) {
            const uint8_t * t = raw + (i / 2) * stride;
            HVX_Vector m = w8_g16_mult(hvx_vmem(t + stride - 128), peak_exp, inv);
            HVX_VectorPair mm = Q6_W_vshuff_VVR(m, m, -1);
            // Keep one half live at a time, especially for the FWHT butterflies.
#pragma clang loop unroll(disable)
            for (int half = 0; half < 2; ++half) {
                HVX_Vector half_m = half ? Q6_V_hi_W(mm) : Q6_V_lo_W(mm);
                HVX_VectorPair x4 = Q6_W_vshuff_VVR(half_m, half_m, -2);
                HVX_Vector *dst = (HVX_Vector *) (out + (i + half) * 2048);
                if (fwht) {
                    w8_fwht_tile((const HVX_Vector *) t, type, half, lut, Q6_V_lo_W(x4), Q6_V_hi_W(x4), dst, &sum, &l1);
                } else {
                    w8_pack_tile((const HVX_Vector *) t, type, half, lut, Q6_V_lo_W(x4), Q6_V_hi_W(x4), dst, &sum, &l1, false);
                }
            }
        }
    } else {
        HVX_Vector inv;
        hmx_w8a8_inv127_from_max_f16(peak, &max_sf, &inv);
        for (int i = 0; i < tiles; i++) {
            const uint8_t * t = raw + i * stride;
            HVX_Vector m = hmx_w8a8_m_b4_from_f16(hvx_vmem(t + stride - 128), inv);
            HVX_Vector *dst = (HVX_Vector *) (out + i * 2048);
            if (fwht) {
                w8_fwht_tile((const HVX_Vector *) t, type, 0, lut, m, m, dst, &sum, &l1);
            } else {
                w8_pack_tile((const HVX_Vector *) t, type, 0, lut, m, m, dst, &sum, &l1, false);
            }
        }
    }
    const float factor =
        (fwht ? (float) (1 << (w8_fwht_shift(type) - 1)) : 128.f) / (type == HTP_TYPE_Q4_0 ? 127.f * 16 : 127.f);
    hmx_w8a8_emit_scales_and_bias(max_sf, factor, sum, l1, scales, bias);
}
