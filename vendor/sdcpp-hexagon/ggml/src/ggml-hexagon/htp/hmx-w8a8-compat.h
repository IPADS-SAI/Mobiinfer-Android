// nightmare (dit/115): what upstream's W8A8 HMX kernels (hmx-mm-w8a8-kernels.h) need from upstream infrastructure
// this fork predates. Every helper below is from llama.cpp ggml/src/ggml-hexagon/htp (matmul-ops.h, matmul-internal.h,
// hvx-base.h, htp-tensor.h) at commit 6790357d4f, MIT License, Copyright (c) 2023-2026 The ggml authors.

#ifndef HMX_W8A8_COMPAT_H
#define HMX_W8A8_COMPAT_H

#include <stddef.h>
#include <stdint.h>

#include "hvx-utils.h"
#include "matmul-ops.h"

#ifndef dma_make_ptr
#define dma_make_ptr(dst, src) dma_make_data((dma_addr_t) (uintptr_t) (dst), (dma_addr_t) (uintptr_t) (src))
#endif

// matmul-ops.h
#define HTP_MM_HMX_WEIGHT_B_TILE_SIZE 1024
#define HTP_MM_HMX_BIAS_BANK_SIZE     256
#define HTP_MM_HMX_W8A8_KGROUP        2048u
#define HTP_MM_HMX_W8A8_KGROUP_TILES  64u

// htp-tensor.h: the DDR tile stride is the 128-aligned tile size, which this fork calls the aligned tile size.
static inline uint32_t htp_tensor_get_tile_padded_size(int type) {
    return htp_mm_get_weight_aligned_tile_size(type);
}

// hvx-base.h
static inline HVX_Vector hvx_vec_f32_to_qf32(HVX_Vector v) {
#if __HVX_ARCH__ >= 81
    return Q6_Vqf32_equals_Vsf(v);
#else
    return Q6_Vqf32_vadd_VsfVsf(v, Q6_V_vzero());
#endif
}

static inline HVX_Vector hvx_vec_i32_from_qf32_rnd(HVX_Vector v_qf) {
#if __HVX_ARCH__ >= 79
    HVX_Vector       v_sf   = Q6_Vsf_equals_Vqf32(v_qf);
    const HVX_Vector v_half = Q6_V_vor_VV(Q6_V_vsplat_R(0x3F000000),
                                          Q6_V_vand_VV(v_sf, Q6_V_vsplat_R(0x80000000)));
    return Q6_Vw_equals_Vsf(Q6_Vsf_vadd_VsfVsf(v_sf, v_half));
#else
    const HVX_Vector v_half = Q6_V_vor_VV(Q6_V_vsplat_R(0x3F000000),
                                          Q6_V_vand_VV(v_qf, Q6_V_vsplat_R(0x80000000)));
    return Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(v_qf, v_half)));
#endif
}

static inline void hvx_vmem_store_nt(void * restrict dst, HVX_Vector v) {
    asm("vmem(%1+#0):nt = %2" : "=m"(*(HVX_Vector *) dst) : "r"(dst), "v"(v));
}

static inline HVX_Vector hvx_vec_qf32_mul_sf_scalar(HVX_Vector v_sf, uint32_t scalar_sf_bits) {
#if __HVX_ARCH__ >= 79
    return Q6_Vqf32_vmpy_VsfRsf(v_sf, (int32_t) scalar_sf_bits);
#else
    return Q6_Vqf32_vmpy_VsfVsf(v_sf, Q6_V_vsplat_R((int32_t) scalar_sf_bits));
#endif
}

static inline HVX_Vector hvx_vec_f32_to_f16_clamped(HVX_Vector v0, HVX_Vector v1) {
    const HVX_Vector max_f16 = hvx_vec_splat_f32(65504.0f);
    const HVX_Vector min_f16 = hvx_vec_splat_f32(-65504.0f);
    v0 = Q6_Vsf_vmax_VsfVsf(min_f16, Q6_Vsf_vmin_VsfVsf(max_f16, v0));
    v1 = Q6_Vsf_vmax_VsfVsf(min_f16, Q6_Vsf_vmin_VsfVsf(max_f16, v1));
    return hvx_vec_f32_to_f16(v0, v1);
}

static inline HVX_Vector hvx_vec_qf32_to_f16_clamped(HVX_Vector q0, HVX_Vector q1) {
    const HVX_Vector max_hf = Q6_Vh_vsplat_R(0x7bff);
    const HVX_Vector min_hf = Q6_Vh_vsplat_R(0xfbff);
    HVX_Vector       vh     = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0));
    vh                      = Q6_Vhf_vmax_VhfVhf(min_hf, Q6_Vhf_vmin_VhfVhf(max_hf, vh));
    return Q6_Vh_vdeal_Vh(vh);
}

// matmul-internal.h
#define NVFP4_UE4M3_MASK         0x7F        // code bits; 0x7F is the NaN code, decoded as 0
#define NVFP4_UE4M3_MIN_NORMAL    0x08        // exponent field 1
#define NVFP4_UE4M3_MAN_SHIFT     20          // 23 - 3 mantissa bits
#define NVFP4_UE4M3_REBIAS        0x3C000000  // (127 - 7) << 23
#define NVFP4_UE4M3_SUB_SCALE     0x1p-9f     // subnormal: mantissa * 2^-9

// UE4M3 codes in the low byte of each word -> fp32 (without the 0.5 of kvalues_mxfp4)
static inline HVX_Vector nvfp4_ue4m3_to_f32(HVX_Vector v_code) {
    HVX_Vector v_mask = Q6_V_vsplat_R(NVFP4_UE4M3_MASK);
    HVX_Vector v_x    = Q6_V_vand_VV(v_code, v_mask);

    HVX_Vector v_norm = Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(v_x, NVFP4_UE4M3_MAN_SHIFT), Q6_V_vsplat_R(NVFP4_UE4M3_REBIAS));
    HVX_Vector v_sub  = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(v_x), hvx_vec_splat_f32(NVFP4_UE4M3_SUB_SCALE));

    HVX_VectorPred q_sub = Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R(NVFP4_UE4M3_MIN_NORMAL), v_x);
    HVX_VectorPred q_nan = Q6_Q_vcmp_eq_VwVw(v_x, v_mask);

    return Q6_V_vmux_QVV(q_nan, Q6_V_vzero(), Q6_V_vmux_QVV(q_sub, v_sub, v_norm));
}

#define F8_E4M3_SIGN_MASK     0x80    // sign bit in FP8 E4M3
#define F8_E4M3_F16_MAN_SHIFT 7       // 10 - 3 mantissa bits
#define F8_E4M3_F16_REBIAS    0x2000  // (15 - 7) << 10
#define F8_E4M3_F16_SUB_SCALE 0x1800  // 2^-9 as fp16 bits

// Signed F8_E4M3 codes in the low byte of each halfword -> fp16 (0x7F/0xFF NaN -> 0)
static inline HVX_Vector f8_e4m3_to_f16(HVX_Vector v_code) {
    HVX_Vector v_mask = Q6_Vh_vsplat_R(NVFP4_UE4M3_MASK);
    HVX_Vector v_abs  = Q6_V_vand_VV(v_code, v_mask);
    HVX_Vector v_sign = Q6_Vh_vasl_VhR(Q6_V_vand_VV(v_code, Q6_Vh_vsplat_R(F8_E4M3_SIGN_MASK)), 8);

    HVX_Vector v_norm = Q6_Vh_vadd_VhVh(Q6_Vh_vasl_VhR(v_abs, F8_E4M3_F16_MAN_SHIFT), Q6_Vh_vsplat_R(F8_E4M3_F16_REBIAS));
    HVX_Vector v_sub  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(v_abs), Q6_Vh_vsplat_R(F8_E4M3_F16_SUB_SCALE)));

    HVX_VectorPred q_sub = Q6_Q_vcmp_gt_VhVh(Q6_Vh_vsplat_R(NVFP4_UE4M3_MIN_NORMAL), v_abs);
    HVX_VectorPred q_nan = Q6_Q_vcmp_eq_VhVh(v_abs, v_mask);

    return Q6_V_vmux_QVV(q_nan, Q6_V_vzero(), Q6_V_vor_VV(Q6_V_vmux_QVV(q_sub, v_sub, v_norm), v_sign));
}

static inline HVX_Vector hmx_load_bias_f32_32_f16(const void * bias_row_base, size_t c) {
    const __fp16 * p = (const __fp16 *) bias_row_base + c;
    return Q6_V_lo_W(hvx_vec_f16_to_f32(hvx_vmemu(p)));
}

static inline HVX_Vector hmx_load_bias_f32_32_f32(const void * bias_row_base, size_t c) {
    const float * p = (const float *) bias_row_base + c;
    return hvx_vmemu(p);
}

static inline HVX_VectorPair hmx_load_bias_f32_64_f16(const void * bias_row_base, size_t c) {
    const __fp16 * p = (const __fp16 *) bias_row_base + c;
    return hvx_vec_f16_to_f32(hvx_vmemu(p));
}

static inline HVX_VectorPair hmx_load_bias_f32_64_f32(const void * bias_row_base, size_t c) {
    const float * p = (const float *) bias_row_base + c;
    return Q6_W_vcombine_VV(hvx_vmemu(p + 32), hvx_vmemu(p));
}

#endif // HMX_W8A8_COMPAT_H
