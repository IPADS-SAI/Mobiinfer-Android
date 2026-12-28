#include "dspine-internal.h"

#include "ggml-cpu.h"
#include "llama-impl.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#if defined(DSPINE_ARM64_DOTPROD_RUNTIME)
#include <sys/auxv.h>
#ifndef HWCAP_ASIMDDP
#define HWCAP_ASIMDDP (1UL << 20)
#endif
#ifndef HWCAP_FPHP
#define HWCAP_FPHP (1UL << 9)
#endif
#endif
#endif

namespace llama_dspine_detail {

namespace {

bool dspine_tensor_is_opaque_repack(const ggml_tensor * t) {
    if (t == nullptr || t->buffer == nullptr) {
        return false;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(t->buffer);
    if (!buft) {
        return false;
    }
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    if (dev != nullptr && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU && !ggml_backend_buft_is_host(buft)) {
        return true;
    }
    const char * name = ggml_backend_buft_name(buft);
    return name != nullptr && std::strstr(name, "REPACK") != nullptr;
}

static inline void dspine_sel_prefetch_row(const uint8_t * ptr, size_t nbytes) {
#if defined(__GNUC__) || defined(__clang__)
    for (size_t off = 0; off < nbytes; off += 64u) {
        __builtin_prefetch(ptr + off, 0, 0);
    }
#else
    (void) ptr;
    (void) nbytes;
#endif
}


#if defined(__aarch64__)
// 0-ULP bit-exact fused Q4_0 dequantize * gate -> cond_buf (GGML block_q4_0: 2B f16 d + 16B qs;
// low nibbles -> elems 0..15, high nibbles -> elems 16..31).
void dspine_sel_mul_q4_0_f32(float * dst, const uint8_t * raw_q4_0, const float * gate, int32_t n) {
    const int32_t nb = n >> 5;
    const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
    const int8x16_t  sub8    = vdupq_n_s8(8);
    for (int32_t b = 0; b < nb; ++b) {
        const uint8_t * blk = raw_q4_0 + (size_t) b * 18u;
        ggml_fp16_t d_bits;
        std::memcpy(&d_bits, blk, sizeof(d_bits));
        const float32x4_t vd = vdupq_n_f32(ggml_fp16_to_fp32(d_bits));

        const uint8x16_t qs  = vld1q_u8(blk + 2u);
        const int8x16_t  q01 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qs, mask_lo)), sub8);
        const int8x16_t  q23 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(qs, 4)), sub8);
        const int16x8_t  s0  = vmovl_s8(vget_low_s8(q01));
        const int16x8_t  s1  = vmovl_s8(vget_high_s8(q01));
        const int16x8_t  s2  = vmovl_s8(vget_low_s8(q23));
        const int16x8_t  s3  = vmovl_s8(vget_high_s8(q23));

        const int32_t off = b << 5;
        vst1q_f32(dst + off +  0, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0))),  vd), vld1q_f32(gate + off +  0)));
        vst1q_f32(dst + off +  4, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0))), vd), vld1q_f32(gate + off +  4)));
        vst1q_f32(dst + off +  8, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1))),  vd), vld1q_f32(gate + off +  8)));
        vst1q_f32(dst + off + 12, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1))), vd), vld1q_f32(gate + off + 12)));
        vst1q_f32(dst + off + 16, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s2))),  vd), vld1q_f32(gate + off + 16)));
        vst1q_f32(dst + off + 20, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s2))), vd), vld1q_f32(gate + off + 20)));
        vst1q_f32(dst + off + 24, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s3))),  vd), vld1q_f32(gate + off + 24)));
        vst1q_f32(dst + off + 28, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s3))), vd), vld1q_f32(gate + off + 28)));
    }
}

float dspine_sel_dot_q4_0_f32(const float * a, const uint8_t * raw_q4_0, int32_t n) {
    const int32_t nb = n >> 5;
    const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
    const int8x16_t  sub8    = vdupq_n_s8(8);
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (int32_t b = 0; b < nb; ++b) {
        const uint8_t * blk = raw_q4_0 + (size_t) b * 18u;
        ggml_fp16_t d_bits;
        std::memcpy(&d_bits, blk, sizeof(d_bits));
        const float32x4_t vd = vdupq_n_f32(ggml_fp16_to_fp32(d_bits));

        const uint8x16_t qs  = vld1q_u8(blk + 2u);
        const int8x16_t  q01 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qs, mask_lo)), sub8);
        const int8x16_t  q23 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(qs, 4)), sub8);
        const int16x8_t  s0  = vmovl_s8(vget_low_s8(q01));
        const int16x8_t  s1  = vmovl_s8(vget_high_s8(q01));
        const int16x8_t  s2  = vmovl_s8(vget_low_s8(q23));
        const int16x8_t  s3  = vmovl_s8(vget_high_s8(q23));

        const int32_t off = b << 5;
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + off +  0), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0))),  vd));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + off +  4), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0))), vd));
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + off +  8), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1))),  vd));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + off + 12), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1))), vd));
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + off + 16), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s2))),  vd));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + off + 20), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s2))), vd));
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + off + 24), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s3))),  vd));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + off + 28), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s3))), vd));
    }
    return vaddvq_f32(vaddq_f32(acc0, acc1));
}

void dspine_sel_mul_q8_0_f32(float * dst, const uint8_t * raw_q8_0, const float * gate, int32_t n) {
    const int32_t nb = n >> 5;
    for (int32_t b = 0; b < nb; ++b) {
        const uint8_t * blk = raw_q8_0 + (size_t) b * 34u;
        ggml_fp16_t d_bits;
        std::memcpy(&d_bits, blk, sizeof(d_bits));
        const float32x4_t vd = vdupq_n_f32(ggml_fp16_to_fp32(d_bits));

        const int8x16_t q01 = vld1q_s8(reinterpret_cast<const int8_t *>(blk + 2u));
        const int8x16_t q23 = vld1q_s8(reinterpret_cast<const int8_t *>(blk + 18u));
        const int16x8_t s0  = vmovl_s8(vget_low_s8(q01));
        const int16x8_t s1  = vmovl_s8(vget_high_s8(q01));
        const int16x8_t s2  = vmovl_s8(vget_low_s8(q23));
        const int16x8_t s3  = vmovl_s8(vget_high_s8(q23));

        const int32_t off = b << 5;
        vst1q_f32(dst + off +  0, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0))),  vd), vld1q_f32(gate + off +  0)));
        vst1q_f32(dst + off +  4, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0))), vd), vld1q_f32(gate + off +  4)));
        vst1q_f32(dst + off +  8, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1))),  vd), vld1q_f32(gate + off +  8)));
        vst1q_f32(dst + off + 12, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1))), vd), vld1q_f32(gate + off + 12)));
        vst1q_f32(dst + off + 16, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s2))),  vd), vld1q_f32(gate + off + 16)));
        vst1q_f32(dst + off + 20, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s2))), vd), vld1q_f32(gate + off + 20)));
        vst1q_f32(dst + off + 24, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s3))),  vd), vld1q_f32(gate + off + 24)));
        vst1q_f32(dst + off + 28, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s3))), vd), vld1q_f32(gate + off + 28)));
    }
}

float dspine_sel_dot_q8_0_f32(const float * a, const uint8_t * raw_q8_0, int32_t n) {
    const int32_t nb = n >> 5;
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (int32_t b = 0; b < nb; ++b) {
        const uint8_t * blk = raw_q8_0 + (size_t) b * 34u;
        ggml_fp16_t d_bits;
        std::memcpy(&d_bits, blk, sizeof(d_bits));
        const float32x4_t vd = vdupq_n_f32(ggml_fp16_to_fp32(d_bits));

        const int8x16_t q01 = vld1q_s8(reinterpret_cast<const int8_t *>(blk + 2u));
        const int8x16_t q23 = vld1q_s8(reinterpret_cast<const int8_t *>(blk + 18u));
        const int16x8_t s0  = vmovl_s8(vget_low_s8(q01));
        const int16x8_t s1  = vmovl_s8(vget_high_s8(q01));
        const int16x8_t s2  = vmovl_s8(vget_low_s8(q23));
        const int16x8_t s3  = vmovl_s8(vget_high_s8(q23));

        const int32_t off = b << 5;
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + off +  0), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0))),  vd));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + off +  4), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0))), vd));
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + off +  8), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1))),  vd));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + off + 12), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1))), vd));
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + off + 16), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s2))),  vd));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + off + 20), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s2))), vd));
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + off + 24), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s3))),  vd));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + off + 28), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s3))), vd));
    }
    return vaddvq_f32(vaddq_f32(acc0, acc1));
}
void dspine_sel_prefix_init_q4_0_f32(float * state, float * cond, const uint8_t * raw_q4_0, const float * gate, int32_t n) {
    const int32_t nb = n >> 5;
    const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
    const int8x16_t  sub8    = vdupq_n_s8(8);
    for (int32_t b = 0; b < nb; ++b) {
        const uint8_t * blk = raw_q4_0 + (size_t) b * 18u;
        ggml_fp16_t d_bits;
        std::memcpy(&d_bits, blk, sizeof(d_bits));
        const float32x4_t vd = vdupq_n_f32(ggml_fp16_to_fp32(d_bits));

        const uint8x16_t qs  = vld1q_u8(blk + 2u);
        const int8x16_t  q01 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qs, mask_lo)), sub8);
        const int8x16_t  q23 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(qs, 4)), sub8);
        const int16x8_t  s0  = vmovl_s8(vget_low_s8(q01));
        const int16x8_t  s1  = vmovl_s8(vget_high_s8(q01));
        const int16x8_t  s2  = vmovl_s8(vget_low_s8(q23));
        const int16x8_t  s3  = vmovl_s8(vget_high_s8(q23));

        const int32_t off = b << 5;
        const float32x4_t p0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0))),  vd);
        const float32x4_t p1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0))), vd);
        const float32x4_t p2 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1))),  vd);
        const float32x4_t p3 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1))), vd);
        const float32x4_t p4 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s2))),  vd);
        const float32x4_t p5 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s2))), vd);
        const float32x4_t p6 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s3))),  vd);
        const float32x4_t p7 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s3))), vd);

        vst1q_f32(state + off +  0, p0); vst1q_f32(cond + off +  0, vmulq_f32(p0, vld1q_f32(gate + off +  0)));
        vst1q_f32(state + off +  4, p1); vst1q_f32(cond + off +  4, vmulq_f32(p1, vld1q_f32(gate + off +  4)));
        vst1q_f32(state + off +  8, p2); vst1q_f32(cond + off +  8, vmulq_f32(p2, vld1q_f32(gate + off +  8)));
        vst1q_f32(state + off + 12, p3); vst1q_f32(cond + off + 12, vmulq_f32(p3, vld1q_f32(gate + off + 12)));
        vst1q_f32(state + off + 16, p4); vst1q_f32(cond + off + 16, vmulq_f32(p4, vld1q_f32(gate + off + 16)));
        vst1q_f32(state + off + 20, p5); vst1q_f32(cond + off + 20, vmulq_f32(p5, vld1q_f32(gate + off + 20)));
        vst1q_f32(state + off + 24, p6); vst1q_f32(cond + off + 24, vmulq_f32(p6, vld1q_f32(gate + off + 24)));
        vst1q_f32(state + off + 28, p7); vst1q_f32(cond + off + 28, vmulq_f32(p7, vld1q_f32(gate + off + 28)));
    }
}

void dspine_sel_prefix_step_q4_0_f32(
        float * state, float * cond, const uint8_t * raw_q4_0,
        const float * decay, const float * one_m_d, const float * gate, int32_t n) {
    const int32_t nb = n >> 5;
    const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
    const int8x16_t  sub8    = vdupq_n_s8(8);
    for (int32_t b = 0; b < nb; ++b) {
        const uint8_t * blk = raw_q4_0 + (size_t) b * 18u;
        ggml_fp16_t d_bits;
        std::memcpy(&d_bits, blk, sizeof(d_bits));
        const float32x4_t vd = vdupq_n_f32(ggml_fp16_to_fp32(d_bits));

        const uint8x16_t qs  = vld1q_u8(blk + 2u);
        const int8x16_t  q01 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qs, mask_lo)), sub8);
        const int8x16_t  q23 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(qs, 4)), sub8);
        const int16x8_t  s0  = vmovl_s8(vget_low_s8(q01));
        const int16x8_t  s1  = vmovl_s8(vget_high_s8(q01));
        const int16x8_t  s2  = vmovl_s8(vget_low_s8(q23));
        const int16x8_t  s3  = vmovl_s8(vget_high_s8(q23));

        const int32_t off = b << 5;
        auto upd = [&](int32_t delta, float32x4_t vp) {
            const int32_t i = off + delta;
            const float32x4_t vs = vaddq_f32(
                    vmulq_f32(vld1q_f32(decay + i), vld1q_f32(state + i)),
                    vmulq_f32(vld1q_f32(one_m_d + i), vp));
            vst1q_f32(state + i, vs);
            vst1q_f32(cond  + i, vmulq_f32(vs, vld1q_f32(gate + i)));
        };
        upd( 0, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0))),  vd));
        upd( 4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0))), vd));
        upd( 8, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1))),  vd));
        upd(12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1))), vd));
        upd(16, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s2))),  vd));
        upd(20, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s2))), vd));
        upd(24, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s3))),  vd));
        upd(28, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s3))), vd));
    }
}

void dspine_sel_prefix_init_q8_0_f32(float * state, float * cond, const uint8_t * raw_q8_0, const float * gate, int32_t n) {
    const int32_t nb = n >> 5;
    for (int32_t b = 0; b < nb; ++b) {
        const uint8_t * blk = raw_q8_0 + (size_t) b * 34u;
        ggml_fp16_t d_bits;
        std::memcpy(&d_bits, blk, sizeof(d_bits));
        const float32x4_t vd = vdupq_n_f32(ggml_fp16_to_fp32(d_bits));

        const int8x16_t q01 = vld1q_s8(reinterpret_cast<const int8_t *>(blk + 2u));
        const int8x16_t q23 = vld1q_s8(reinterpret_cast<const int8_t *>(blk + 18u));
        const int16x8_t s0  = vmovl_s8(vget_low_s8(q01));
        const int16x8_t s1  = vmovl_s8(vget_high_s8(q01));
        const int16x8_t s2  = vmovl_s8(vget_low_s8(q23));
        const int16x8_t s3  = vmovl_s8(vget_high_s8(q23));

        const int32_t off = b << 5;
        const float32x4_t p0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0))),  vd);
        const float32x4_t p1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0))), vd);
        const float32x4_t p2 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1))),  vd);
        const float32x4_t p3 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1))), vd);
        const float32x4_t p4 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s2))),  vd);
        const float32x4_t p5 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s2))), vd);
        const float32x4_t p6 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s3))),  vd);
        const float32x4_t p7 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s3))), vd);

        vst1q_f32(state + off +  0, p0); vst1q_f32(cond + off +  0, vmulq_f32(p0, vld1q_f32(gate + off +  0)));
        vst1q_f32(state + off +  4, p1); vst1q_f32(cond + off +  4, vmulq_f32(p1, vld1q_f32(gate + off +  4)));
        vst1q_f32(state + off +  8, p2); vst1q_f32(cond + off +  8, vmulq_f32(p2, vld1q_f32(gate + off +  8)));
        vst1q_f32(state + off + 12, p3); vst1q_f32(cond + off + 12, vmulq_f32(p3, vld1q_f32(gate + off + 12)));
        vst1q_f32(state + off + 16, p4); vst1q_f32(cond + off + 16, vmulq_f32(p4, vld1q_f32(gate + off + 16)));
        vst1q_f32(state + off + 20, p5); vst1q_f32(cond + off + 20, vmulq_f32(p5, vld1q_f32(gate + off + 20)));
        vst1q_f32(state + off + 24, p6); vst1q_f32(cond + off + 24, vmulq_f32(p6, vld1q_f32(gate + off + 24)));
        vst1q_f32(state + off + 28, p7); vst1q_f32(cond + off + 28, vmulq_f32(p7, vld1q_f32(gate + off + 28)));
    }
}

void dspine_sel_prefix_step_q8_0_f32(
        float * state, float * cond, const uint8_t * raw_q8_0,
        const float * decay, const float * one_m_d, const float * gate, int32_t n) {
    const int32_t nb = n >> 5;
    for (int32_t b = 0; b < nb; ++b) {
        const uint8_t * blk = raw_q8_0 + (size_t) b * 34u;
        ggml_fp16_t d_bits;
        std::memcpy(&d_bits, blk, sizeof(d_bits));
        const float32x4_t vd = vdupq_n_f32(ggml_fp16_to_fp32(d_bits));

        const int8x16_t q01 = vld1q_s8(reinterpret_cast<const int8_t *>(blk + 2u));
        const int8x16_t q23 = vld1q_s8(reinterpret_cast<const int8_t *>(blk + 18u));
        const int16x8_t s0  = vmovl_s8(vget_low_s8(q01));
        const int16x8_t s1  = vmovl_s8(vget_high_s8(q01));
        const int16x8_t s2  = vmovl_s8(vget_low_s8(q23));
        const int16x8_t s3  = vmovl_s8(vget_high_s8(q23));

        const int32_t off = b << 5;
        auto upd = [&](int32_t delta, float32x4_t vp) {
            const int32_t i = off + delta;
            const float32x4_t vs = vaddq_f32(
                    vmulq_f32(vld1q_f32(decay + i), vld1q_f32(state + i)),
                    vmulq_f32(vld1q_f32(one_m_d + i), vp));
            vst1q_f32(state + i, vs);
            vst1q_f32(cond  + i, vmulq_f32(vs, vld1q_f32(gate + i)));
        };
        upd( 0, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0))),  vd));
        upd( 4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0))), vd));
        upd( 8, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1))),  vd));
        upd(12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1))), vd));
        upd(16, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s2))),  vd));
        upd(20, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s2))), vd));
        upd(24, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s3))),  vd));
        upd(28, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s3))), vd));
    }
}

// 0-ULP bit-exact fused IQ4_NL kernels (GGML block_iq4_nl: 2B f16 d + 16B qs;
// low nibbles -> elems 0..15, high nibbles -> elems 16..31; 1-cycle vqtbl1q_s8
// 16-entry LUT matching kvalues_iq4nl and dequantize_row_iq4_nl).
static inline float32x4_t dspine_sel_f16_to_f32x4(const uint8_t * blk) {
    uint16_t d_bits;
    std::memcpy(&d_bits, blk, sizeof(d_bits));
    return vcvt_f32_f16(vreinterpret_f16_u16(vdup_n_u16(d_bits)));
}

static inline int8x16_t dspine_sel_iq4_nl_lut() {
    static const int8_t k_iq4nl_lut[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10,
           1,   13,  25,  38,  53,  69,  89, 113,
    };
    return vld1q_s8(k_iq4nl_lut);
}

void dspine_sel_mul_iq4_nl_f32(float * dst, const uint8_t * raw_iq4_nl, const float * gate, int32_t n) {
    const int32_t nb = n >> 5;
    const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
    const int8x16_t  lut     = dspine_sel_iq4_nl_lut();
    for (int32_t b = 0; b < nb; ++b) {
        const uint8_t * blk = raw_iq4_nl + (size_t) b * 18u;
        const float32x4_t vd = dspine_sel_f16_to_f32x4(blk);

        const uint8x16_t qs  = vld1q_u8(blk + 2u);
        const int8x16_t  q01 = vqtbl1q_s8(lut, vandq_u8(qs, mask_lo));
        const int8x16_t  q23 = vqtbl1q_s8(lut, vshrq_n_u8(qs, 4));
        const int16x8_t  s0  = vmovl_s8(vget_low_s8(q01));
        const int16x8_t  s1  = vmovl_s8(vget_high_s8(q01));
        const int16x8_t  s2  = vmovl_s8(vget_low_s8(q23));
        const int16x8_t  s3  = vmovl_s8(vget_high_s8(q23));

        const int32_t off = b << 5;
        vst1q_f32(dst + off +  0, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0))),  vd), vld1q_f32(gate + off +  0)));
        vst1q_f32(dst + off +  4, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0))), vd), vld1q_f32(gate + off +  4)));
        vst1q_f32(dst + off +  8, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1))),  vd), vld1q_f32(gate + off +  8)));
        vst1q_f32(dst + off + 12, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1))), vd), vld1q_f32(gate + off + 12)));
        vst1q_f32(dst + off + 16, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s2))),  vd), vld1q_f32(gate + off + 16)));
        vst1q_f32(dst + off + 20, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s2))), vd), vld1q_f32(gate + off + 20)));
        vst1q_f32(dst + off + 24, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s3))),  vd), vld1q_f32(gate + off + 24)));
        vst1q_f32(dst + off + 28, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s3))), vd), vld1q_f32(gate + off + 28)));
    }
}

float dspine_sel_dot_iq4_nl_f32(const float * a, const uint8_t * raw_iq4_nl, int32_t n) {
    const int32_t nb = n >> 5;
    const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
    const int8x16_t  lut     = dspine_sel_iq4_nl_lut();
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (int32_t b = 0; b < nb; ++b) {
        const uint8_t * blk = raw_iq4_nl + (size_t) b * 18u;
        const float32x4_t vd = dspine_sel_f16_to_f32x4(blk);

        const uint8x16_t qs  = vld1q_u8(blk + 2u);
        const int8x16_t  q01 = vqtbl1q_s8(lut, vandq_u8(qs, mask_lo));
        const int8x16_t  q23 = vqtbl1q_s8(lut, vshrq_n_u8(qs, 4));
        const int16x8_t  s0  = vmovl_s8(vget_low_s8(q01));
        const int16x8_t  s1  = vmovl_s8(vget_high_s8(q01));
        const int16x8_t  s2  = vmovl_s8(vget_low_s8(q23));
        const int16x8_t  s3  = vmovl_s8(vget_high_s8(q23));

        const int32_t off = b << 5;
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + off +  0), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0))),  vd));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + off +  4), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0))), vd));
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + off +  8), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1))),  vd));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + off + 12), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1))), vd));
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + off + 16), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s2))),  vd));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + off + 20), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s2))), vd));
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + off + 24), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s3))),  vd));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + off + 28), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s3))), vd));
    }
    return vaddvq_f32(vaddq_f32(acc0, acc1));
}

void dspine_sel_prefix_init_iq4_nl_f32(float * state, float * cond, const uint8_t * raw_iq4_nl, const float * gate, int32_t n) {
    const int32_t nb = n >> 5;
    const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
    const int8x16_t  lut     = dspine_sel_iq4_nl_lut();
    for (int32_t b = 0; b < nb; ++b) {
        const uint8_t * blk = raw_iq4_nl + (size_t) b * 18u;
        const float32x4_t vd = dspine_sel_f16_to_f32x4(blk);

        const uint8x16_t qs  = vld1q_u8(blk + 2u);
        const int8x16_t  q01 = vqtbl1q_s8(lut, vandq_u8(qs, mask_lo));
        const int8x16_t  q23 = vqtbl1q_s8(lut, vshrq_n_u8(qs, 4));
        const int16x8_t  s0  = vmovl_s8(vget_low_s8(q01));
        const int16x8_t  s1  = vmovl_s8(vget_high_s8(q01));
        const int16x8_t  s2  = vmovl_s8(vget_low_s8(q23));
        const int16x8_t  s3  = vmovl_s8(vget_high_s8(q23));

        const int32_t off = b << 5;
        const float32x4_t p0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0))),  vd);
        const float32x4_t p1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0))), vd);
        const float32x4_t p2 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1))),  vd);
        const float32x4_t p3 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1))), vd);
        const float32x4_t p4 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s2))),  vd);
        const float32x4_t p5 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s2))), vd);
        const float32x4_t p6 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s3))),  vd);
        const float32x4_t p7 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s3))), vd);

        vst1q_f32(state + off +  0, p0); vst1q_f32(cond + off +  0, vmulq_f32(p0, vld1q_f32(gate + off +  0)));
        vst1q_f32(state + off +  4, p1); vst1q_f32(cond + off +  4, vmulq_f32(p1, vld1q_f32(gate + off +  4)));
        vst1q_f32(state + off +  8, p2); vst1q_f32(cond + off +  8, vmulq_f32(p2, vld1q_f32(gate + off +  8)));
        vst1q_f32(state + off + 12, p3); vst1q_f32(cond + off + 12, vmulq_f32(p3, vld1q_f32(gate + off + 12)));
        vst1q_f32(state + off + 16, p4); vst1q_f32(cond + off + 16, vmulq_f32(p4, vld1q_f32(gate + off + 16)));
        vst1q_f32(state + off + 20, p5); vst1q_f32(cond + off + 20, vmulq_f32(p5, vld1q_f32(gate + off + 20)));
        vst1q_f32(state + off + 24, p6); vst1q_f32(cond + off + 24, vmulq_f32(p6, vld1q_f32(gate + off + 24)));
        vst1q_f32(state + off + 28, p7); vst1q_f32(cond + off + 28, vmulq_f32(p7, vld1q_f32(gate + off + 28)));
    }
}

void dspine_sel_prefix_step_iq4_nl_f32(
        float * state, float * cond, const uint8_t * raw_iq4_nl,
        const float * decay, const float * one_m_d, const float * gate, int32_t n) {
    const int32_t nb = n >> 5;
    const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
    const int8x16_t  lut     = dspine_sel_iq4_nl_lut();
    for (int32_t b = 0; b < nb; ++b) {
        const uint8_t * blk = raw_iq4_nl + (size_t) b * 18u;
        const float32x4_t vd = dspine_sel_f16_to_f32x4(blk);

        const uint8x16_t qs  = vld1q_u8(blk + 2u);
        const int8x16_t  q01 = vqtbl1q_s8(lut, vandq_u8(qs, mask_lo));
        const int8x16_t  q23 = vqtbl1q_s8(lut, vshrq_n_u8(qs, 4));
        const int16x8_t  s0  = vmovl_s8(vget_low_s8(q01));
        const int16x8_t  s1  = vmovl_s8(vget_high_s8(q01));
        const int16x8_t  s2  = vmovl_s8(vget_low_s8(q23));
        const int16x8_t  s3  = vmovl_s8(vget_high_s8(q23));

        const int32_t off = b << 5;
        auto upd = [&](int32_t delta, float32x4_t vp) {
            const int32_t i = off + delta;
            const float32x4_t vs = vaddq_f32(
                    vmulq_f32(vld1q_f32(decay + i), vld1q_f32(state + i)),
                    vmulq_f32(vld1q_f32(one_m_d + i), vp));
            vst1q_f32(state + i, vs);
            vst1q_f32(cond  + i, vmulq_f32(vs, vld1q_f32(gate + i)));
        };
        upd( 0, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0))),  vd));
        upd( 4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0))), vd));
        upd( 8, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1))),  vd));
        upd(12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1))), vd));
        upd(16, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s2))),  vd));
        upd(20, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s2))), vd));
        upd(24, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s3))),  vd));
        upd(28, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s3))), vd));
    }
}
#endif

// ===========================================================================
// Host MiniTail-GRU + Zero-Copy lm_head Top-K Candidate Reranker
// ===========================================================================

static constexpr float k_dspine_mt_rms_eps = 1.0e-6f;

void dspine_mt_rmsnorm(float * dst, const float * x, const float * w, int32_t n) {
    int32_t i = 0;
#if defined(__aarch64__)
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    for (; i + 8 <= n; i += 8) {
        const float32x4_t v0 = vld1q_f32(x + i + 0);
        const float32x4_t v1 = vld1q_f32(x + i + 4);
        s0 = vfmaq_f32(s0, v0, v0);
        s1 = vfmaq_f32(s1, v1, v1);
    }
    float ss = vaddvq_f32(vaddq_f32(s0, s1));
#else
    float ss = 0.0f;
#endif
    for (; i < n; ++i) {
        ss += x[i] * x[i];
    }
    const float inv_rms = 1.0f / std::sqrt(ss / (float) n + k_dspine_mt_rms_eps);
    i = 0;
#if defined(__aarch64__)
    const float32x4_t vinv = vdupq_n_f32(inv_rms);
    for (; i + 4 <= n; i += 4) {
        const float32x4_t vx = vld1q_f32(x + i);
        const float32x4_t vw = vld1q_f32(w + i);
        vst1q_f32(dst + i, vmulq_f32(vmulq_f32(vx, vinv), vw));
    }
#endif
    for (; i < n; ++i) {
        dst[i] = x[i] * inv_rms * w[i];
    }
}

void dspine_mt_rmsnorm_add(float * dst, const float * a, const float * b, const float * w, int32_t n) {
    int32_t i = 0;
#if defined(__aarch64__)
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    for (; i + 8 <= n; i += 8) {
        const float32x4_t t0 = vaddq_f32(vld1q_f32(a + i + 0), vld1q_f32(b + i + 0));
        const float32x4_t t1 = vaddq_f32(vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        vst1q_f32(dst + i + 0, t0);
        vst1q_f32(dst + i + 4, t1);
        s0 = vfmaq_f32(s0, t0, t0);
        s1 = vfmaq_f32(s1, t1, t1);
    }
    float ss = vaddvq_f32(vaddq_f32(s0, s1));
#else
    float ss = 0.0f;
#endif
    for (; i < n; ++i) {
        const float t = a[i] + b[i];
        dst[i] = t;
        ss += t * t;
    }
    const float inv_rms = 1.0f / std::sqrt(ss / (float) n + k_dspine_mt_rms_eps);
    i = 0;
#if defined(__aarch64__)
    const float32x4_t vinv = vdupq_n_f32(inv_rms);
    for (; i + 4 <= n; i += 4) {
        const float32x4_t vt = vld1q_f32(dst + i);
        const float32x4_t vw = vld1q_f32(w + i);
        vst1q_f32(dst + i, vmulq_f32(vmulq_f32(vt, vinv), vw));
    }
#endif
    for (; i < n; ++i) {
        dst[i] = dst[i] * inv_rms * w[i];
    }
}


} // namespace

bool dspine_host_table_readable(const ggml_tensor * t) {
    if (t == nullptr || t->data == nullptr || t->extra != nullptr) {
        return false;
    }
    if (t->buffer != nullptr && !ggml_backend_buffer_is_host(t->buffer)) {
        return false;
    }
    if (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_I32) {
        return true;
    }
    const auto * traits = ggml_get_type_traits(t->type);
    return traits != nullptr && traits->to_float != nullptr;
}

const float * dspine_dequant_row(const ggml_tensor * t, int32_t row_idx, std::vector<float> & scratch) {
    const uint8_t * raw = (const uint8_t *) t->data + (size_t) row_idx * t->nb[1];
    if (t->type == GGML_TYPE_F32) {
        return reinterpret_cast<const float *>(raw);
    }
    const auto * traits = ggml_get_type_traits(t->type);
    GGML_ASSERT(traits != nullptr && traits->to_float != nullptr);
    traits->to_float(raw, scratch.data(), (int64_t) t->ne[0]);
    return scratch.data();
}


float dspine_sel_dot_f32(const float * a, const float * b, int32_t n) {
    int32_t d = 0;
#if defined(__aarch64__)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (; d + 8 <= n; d += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + d + 0), vld1q_f32(b + d + 0));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + d + 4), vld1q_f32(b + d + 4));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
#else
    float sum = 0.0f;
#endif
    for (; d < n; ++d) {
        sum += a[d] * b[d];
    }
    return sum;
}

// Exact CLSM-DFlash rank-R Markov / Running Prefix-State Recurrent Selector greedy walk
// across all B proposal slots (0..B-1). Matches PyTorch selector_greedy_walk_248k() bit-for-bit:
//   prev_tok = anc_tok
//   decay = sigmoid(selector_decay_logit)  (optional; nullptr -> pure 1st-order Markov)
//   for pos in 0..B-1:
//     p_emb = selector_predecessor[prev_tok]
//     if decay != nullptr:
//       s_pos = (pos == 0) ? p_emb : (decay * s_{pos-1} + (1 - decay) * p_emb)
//       cond  = s_pos * gate[pos]
//     else:
//       cond  = p_emb * gate[pos]
//     sc[k] = unary[pos, k] + dot(selector_successor[cand[pos, k]], cond)
//     prev_tok = cand[pos, argmax_k(sc[k])]
//     out[pos] = prev_tok
bool dspine_run_selector_walk(
        const llama_model       & model,
        llama_dspine_step_state & st,
        int32_t                   n_prop,
        int32_t                   n_walk,
        int32_t                   top_k,
        int32_t                   rank,
        const int32_t           * shortlist,
        int64_t                   n_shortlist,
        int32_t                   anc_tok,
        int32_t                 * out_tokens,
        float                   * out_probs,
        const int32_t           * cand_data,
        const float             * unary_data,
        const float             * gate_data) {
    const ggml_tensor * prev_t  = model.dflash_selector_prev;
    const ggml_tensor * next_t  = model.dflash_selector_next;
    const ggml_tensor * decay_t = model.dflash_selector_decay;
    if (n_prop <= 0 || n_walk <= 0 || n_walk > n_prop || top_k <= 0 || rank <= 0) {
        return false;
    }
    if (cand_data == nullptr) {
        if (st.sel_cand.size() < (size_t) n_prop * (size_t) top_k) return false;
        cand_data = st.sel_cand.data();
    }
    if (unary_data == nullptr) {
        if (st.sel_unary.size() < (size_t) n_prop * (size_t) top_k) return false;
        unary_data = st.sel_unary.data();
    }
    if (gate_data == nullptr) {
        if (st.sel_gate.size() < (size_t) n_prop * (size_t) rank) return false;
        gate_data = st.sel_gate.data();
    }
    if (!dspine_host_table_readable(prev_t) || !dspine_host_table_readable(next_t)) {
        return false;
    }
    if (prev_t->ne[0] != rank || next_t->ne[0] != rank || anc_tok < 0 || anc_tok >= prev_t->ne[1]) {
        return false;
    }

    st.sel_prev_buf.resize(rank);
    st.sel_next_buf.resize(rank);
    st.sel_cond_buf.resize(rank);
    st.sel_scores_buf.resize(top_k);
    st.sel_cands_buf.resize(top_k);

    const float * decay_ptr   = nullptr;
    const float * one_m_d_ptr = nullptr;
    if (decay_t != nullptr) {
        if (!dspine_host_table_readable(decay_t) || decay_t->ne[0] != rank) {
            return false;
        }
        if (st.sel_decay_cached_tensor != decay_t || (int32_t) st.sel_decay_buf.size() != rank) {
            const float * logit_f32 = dspine_dequant_row(decay_t, 0, st.sel_prev_buf);
            st.sel_decay_buf.resize(rank);
            st.sel_one_m_decay_buf.resize(rank);
            for (int32_t d = 0; d < rank; ++d) {
                const float dec = 1.0f / (1.0f + std::exp(-logit_f32[d]));
                st.sel_decay_buf[d]       = dec;
                st.sel_one_m_decay_buf[d] = 1.0f - dec;
            }
            st.sel_decay_cached_tensor = decay_t;
        }
        st.sel_prefix_state_buf.resize(rank);
        decay_ptr   = st.sel_decay_buf.data();
        one_m_d_ptr = st.sel_one_m_decay_buf.data();
    }

    const uint8_t * next_base = (const uint8_t *) next_t->data;
    const size_t    next_nb1  = next_t->nb[1];
#if defined(__aarch64__)
    const uint8_t * prev_base = (const uint8_t *) prev_t->data;
    const size_t    prev_nb1  = prev_t->nb[1];
    const bool prev_fast_q4_0   = (prev_t->type == GGML_TYPE_Q4_0)   && ((rank & 31) == 0);
    const bool prev_fast_q8_0   = (prev_t->type == GGML_TYPE_Q8_0)   && ((rank & 31) == 0);
    const bool prev_fast_iq4_nl = (prev_t->type == GGML_TYPE_IQ4_NL) && ((rank & 31) == 0);
    const bool next_fast_q4_0   = (next_t->type == GGML_TYPE_Q4_0)   && ((rank & 31) == 0);
    const bool next_fast_q8_0   = (next_t->type == GGML_TYPE_Q8_0)   && ((rank & 31) == 0);
    const bool next_fast_iq4_nl = (next_t->type == GGML_TYPE_IQ4_NL) && ((rank & 31) == 0);
#endif

    int32_t pred_tok = anc_tok;
    for (int32_t pos = 0; pos < n_walk; ++pos) {
        if (pred_tok < 0 || pred_tok >= prev_t->ne[1]) {
            return false;
        }
        const int32_t * cand_row  = cand_data  + (size_t) pos * (size_t) top_k;
        const float   * unary_row = unary_data + (size_t) pos * (size_t) top_k;
        const float   * gate_row  = gate_data  + (size_t) pos * (size_t) rank;

        for (int32_t k = 0; k < top_k; ++k) {
            int32_t tok_id = cand_row[k];
            if (shortlist != nullptr) {
                if (tok_id < 0 || tok_id >= n_shortlist) {
                    return false;
                }
                tok_id = shortlist[tok_id];
            }
            if (tok_id < 0 || tok_id >= next_t->ne[1]) {
                return false;
            }
            st.sel_cands_buf[k] = tok_id;
        }
        for (int32_t k = 0; k < top_k && k < 3; ++k) {
            dspine_sel_prefetch_row(next_base + (size_t) st.sel_cands_buf[k] * next_nb1, next_nb1);
        }

        if (decay_ptr != nullptr) {
            float * pstate = st.sel_prefix_state_buf.data();
#if defined(__aarch64__)
            if (prev_fast_q4_0) {
                if (pos == 0) {
                    dspine_sel_prefix_init_q4_0_f32(pstate, st.sel_cond_buf.data(), prev_base + (size_t) pred_tok * prev_nb1, gate_row, rank);
                } else {
                    dspine_sel_prefix_step_q4_0_f32(pstate, st.sel_cond_buf.data(), prev_base + (size_t) pred_tok * prev_nb1, decay_ptr, one_m_d_ptr, gate_row, rank);
                }
            } else if (prev_fast_q8_0) {
                if (pos == 0) {
                    dspine_sel_prefix_init_q8_0_f32(pstate, st.sel_cond_buf.data(), prev_base + (size_t) pred_tok * prev_nb1, gate_row, rank);
                } else {
                    dspine_sel_prefix_step_q8_0_f32(pstate, st.sel_cond_buf.data(), prev_base + (size_t) pred_tok * prev_nb1, decay_ptr, one_m_d_ptr, gate_row, rank);
                }
            } else if (prev_fast_iq4_nl) {
                if (pos == 0) {
                    dspine_sel_prefix_init_iq4_nl_f32(pstate, st.sel_cond_buf.data(), prev_base + (size_t) pred_tok * prev_nb1, gate_row, rank);
                } else {
                    dspine_sel_prefix_step_iq4_nl_f32(pstate, st.sel_cond_buf.data(), prev_base + (size_t) pred_tok * prev_nb1, decay_ptr, one_m_d_ptr, gate_row, rank);
                }
            } else {
                const float * prev_f32 = dspine_dequant_row(prev_t, pred_tok, st.sel_prev_buf);
                int32_t d = 0;
                if (pos == 0) {
                    for (; d + 4 <= rank; d += 4) {
                        const float32x4_t vp = vld1q_f32(prev_f32 + d);
                        vst1q_f32(pstate + d, vp);
                        vst1q_f32(st.sel_cond_buf.data() + d, vmulq_f32(vp, vld1q_f32(gate_row + d)));
                    }
                    for (; d < rank; ++d) {
                        pstate[d] = prev_f32[d];
                        st.sel_cond_buf[d] = prev_f32[d] * gate_row[d];
                    }
                } else {
                    for (; d + 4 <= rank; d += 4) {
                        const float32x4_t vs = vaddq_f32(
                                vmulq_f32(vld1q_f32(decay_ptr + d), vld1q_f32(pstate + d)),
                                vmulq_f32(vld1q_f32(one_m_d_ptr + d), vld1q_f32(prev_f32 + d)));
                        vst1q_f32(pstate + d, vs);
                        vst1q_f32(st.sel_cond_buf.data() + d, vmulq_f32(vs, vld1q_f32(gate_row + d)));
                    }
                    for (; d < rank; ++d) {
                        const float s = (decay_ptr[d] * pstate[d]) + (one_m_d_ptr[d] * prev_f32[d]);
                        pstate[d] = s;
                        st.sel_cond_buf[d] = s * gate_row[d];
                    }
                }
            }
#else
            const float * prev_f32 = dspine_dequant_row(prev_t, pred_tok, st.sel_prev_buf);
            if (pos == 0) {
                for (int32_t d = 0; d < rank; ++d) {
                    pstate[d] = prev_f32[d];
                    st.sel_cond_buf[d] = prev_f32[d] * gate_row[d];
                }
            } else {
                for (int32_t d = 0; d < rank; ++d) {
                    const float s = (decay_ptr[d] * pstate[d]) + (one_m_d_ptr[d] * prev_f32[d]);
                    pstate[d] = s;
                    st.sel_cond_buf[d] = s * gate_row[d];
                }
            }
#endif
        } else {
#if defined(__aarch64__)
            if (prev_fast_q4_0) {
                dspine_sel_mul_q4_0_f32(st.sel_cond_buf.data(), prev_base + (size_t) pred_tok * prev_nb1, gate_row, rank);
            } else if (prev_fast_q8_0) {
                dspine_sel_mul_q8_0_f32(st.sel_cond_buf.data(), prev_base + (size_t) pred_tok * prev_nb1, gate_row, rank);
            } else if (prev_fast_iq4_nl) {
                dspine_sel_mul_iq4_nl_f32(st.sel_cond_buf.data(), prev_base + (size_t) pred_tok * prev_nb1, gate_row, rank);
            } else {
                const float * prev_f32 = dspine_dequant_row(prev_t, pred_tok, st.sel_prev_buf);
                int32_t d = 0;
                for (; d + 4 <= rank; d += 4) {
                    vst1q_f32(st.sel_cond_buf.data() + d, vmulq_f32(vld1q_f32(prev_f32 + d), vld1q_f32(gate_row + d)));
                }
                for (; d < rank; ++d) {
                    st.sel_cond_buf[d] = prev_f32[d] * gate_row[d];
                }
            }
#else
            const float * prev_f32 = dspine_dequant_row(prev_t, pred_tok, st.sel_prev_buf);
            for (int32_t d = 0; d < rank; ++d) {
                st.sel_cond_buf[d] = prev_f32[d] * gate_row[d];
            }
#endif
        }

        int32_t best_k = 0;
        for (int32_t k = 0; k < top_k; ++k) {
            if (k + 3 < top_k) {
                dspine_sel_prefetch_row(next_base + (size_t) st.sel_cands_buf[k + 3] * next_nb1, next_nb1);
            }
            const int32_t tok_id = st.sel_cands_buf[k];
#if defined(__aarch64__)
            float dot = 0.0f;
            if (next_fast_q4_0) {
                dot = dspine_sel_dot_q4_0_f32(st.sel_cond_buf.data(), next_base + (size_t) tok_id * next_nb1, rank);
            } else if (next_fast_q8_0) {
                dot = dspine_sel_dot_q8_0_f32(st.sel_cond_buf.data(), next_base + (size_t) tok_id * next_nb1, rank);
            } else if (next_fast_iq4_nl) {
                dot = dspine_sel_dot_iq4_nl_f32(st.sel_cond_buf.data(), next_base + (size_t) tok_id * next_nb1, rank);
            } else {
                dot = dspine_sel_dot_f32(st.sel_cond_buf.data(), dspine_dequant_row(next_t, tok_id, st.sel_next_buf), rank);
            }
            st.sel_scores_buf[k] = unary_row[k] + dot;
#else
            const float * next_f32 = dspine_dequant_row(next_t, tok_id, st.sel_next_buf);
            st.sel_scores_buf[k] = unary_row[k] + dspine_sel_dot_f32(st.sel_cond_buf.data(), next_f32, rank);
#endif
            if (k > 0) {
                if (st.sel_scores_buf[k] > st.sel_scores_buf[best_k] ||
                    (st.sel_scores_buf[k] == st.sel_scores_buf[best_k] && unary_row[k] > unary_row[best_k])) {
                    best_k = k;
                }
            }
        }

        pred_tok = st.sel_cands_buf[best_k];
        out_tokens[pos] = pred_tok;

        if (out_probs != nullptr) {
            const float max_sc = st.sel_scores_buf[best_k];
            float sum_exp = 0.0f;
            for (int32_t k = 0; k < top_k; ++k) {
                const float diff = st.sel_scores_buf[k] - max_sc;
                if (diff > -80.0f) {
                    sum_exp += std::exp(diff);
                }
            }
            const float p_pos = (sum_exp > 0.0f && std::isfinite(sum_exp)) ? (1.0f / sum_exp) : 1.0f;
            out_probs[pos] = std::min(1.0f, std::max(0.0f, p_pos));
        }
    }
    return true;
}

#if defined(__aarch64__) && (defined(__ARM_FEATURE_DOTPROD) || defined(DSPINE_ARM64_DOTPROD_RUNTIME))
#if defined(DSPINE_ARM64_DOTPROD_RUNTIME)
bool dspine_arm64_has_dotprod() {
    static const bool has = []() {
        const unsigned long hwcap = getauxval(AT_HWCAP);
        return (hwcap & (HWCAP_ASIMDDP | HWCAP_FPHP)) == (HWCAP_ASIMDDP | HWCAP_FPHP);
    }();
    return has;
}
#endif

namespace {

DSPINE_ARM64_DOTPROD_ATTR
static inline float32x4_t dspine_mt_fp16x4_to_f32(uint16_t h0, uint16_t h1, uint16_t h2, uint16_t h3) {
    const uint16_t raw[4] = { h0, h1, h2, h3 };
    return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(raw)));
}

DSPINE_ARM64_DOTPROD_ATTR
static inline float dspine_mt_fp16_to_f32(uint16_t h) {
    const uint16_t raw[4] = { h, 0, 0, 0 };
    return vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(raw))), 0);
}

} // namespace

// 4-row unrolled ARM64 SDOT Q8_0 x Q8_0 matvec: keeps quantized input vector in registers
// across 4 output rows simultaneously and uses 1-cycle FCVTL (vcvt_f32_f16) for scales.
DSPINE_ARM64_DOTPROD_ATTR
void dspine_mt_matvec_q8_0_q8_0_neon(
        float         * dst,
        const uint8_t * w_base,
        size_t          w_nb1,
        const uint8_t * x_q8,
        int32_t         n_in,
        int32_t         n_out,
        const float   * bias) {
    const int32_t nb = n_in >> 5;
    int32_t r = 0;
    for (; r + 4 <= n_out; r += 4) {
        const uint8_t * r0 = w_base + (size_t) (r + 0) * w_nb1;
        const uint8_t * r1 = w_base + (size_t) (r + 1) * w_nb1;
        const uint8_t * r2 = w_base + (size_t) (r + 2) * w_nb1;
        const uint8_t * r3 = w_base + (size_t) (r + 3) * w_nb1;
        if (r + 8 <= n_out) {
            __builtin_prefetch(w_base + (size_t) (r + 4) * w_nb1, 0, 1);
            __builtin_prefetch(w_base + (size_t) (r + 5) * w_nb1, 0, 1);
            __builtin_prefetch(w_base + (size_t) (r + 6) * w_nb1, 0, 1);
            __builtin_prefetch(w_base + (size_t) (r + 7) * w_nb1, 0, 1);
        }
        float32x4_t acc = bias ? vld1q_f32(bias + r) : vdupq_n_f32(0.0f);
        for (int32_t b = 0; b < nb; ++b) {
            const size_t boff = (size_t) b * 34u;
            const uint8_t * xb = x_q8 + boff;
            uint16_t dx_bits;
            std::memcpy(&dx_bits, xb, sizeof(dx_bits));
            const float32x4_t vdx = vdupq_n_f32(dspine_mt_fp16_to_f32(dx_bits));

            const int8x16_t x_lo = vld1q_s8(reinterpret_cast<const int8_t *>(xb + 2u));
            const int8x16_t x_hi = vld1q_s8(reinterpret_cast<const int8_t *>(xb + 18u));

            const uint8_t * b0 = r0 + boff;
            const uint8_t * b1 = r1 + boff;
            const uint8_t * b2 = r2 + boff;
            const uint8_t * b3 = r3 + boff;

            int32x4_t p0 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(reinterpret_cast<const int8_t *>(b0 + 2u)), x_lo);
            int32x4_t p1 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(reinterpret_cast<const int8_t *>(b1 + 2u)), x_lo);
            int32x4_t p2 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(reinterpret_cast<const int8_t *>(b2 + 2u)), x_lo);
            int32x4_t p3 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(reinterpret_cast<const int8_t *>(b3 + 2u)), x_lo);

            p0 = vdotq_s32(p0, vld1q_s8(reinterpret_cast<const int8_t *>(b0 + 18u)), x_hi);
            p1 = vdotq_s32(p1, vld1q_s8(reinterpret_cast<const int8_t *>(b1 + 18u)), x_hi);
            p2 = vdotq_s32(p2, vld1q_s8(reinterpret_cast<const int8_t *>(b2 + 18u)), x_hi);
            p3 = vdotq_s32(p3, vld1q_s8(reinterpret_cast<const int8_t *>(b3 + 18u)), x_hi);

            const int32x4_t dots4 = vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3));

            uint16_t dw0, dw1, dw2, dw3;
            std::memcpy(&dw0, b0, sizeof(dw0));
            std::memcpy(&dw1, b1, sizeof(dw1));
            std::memcpy(&dw2, b2, sizeof(dw2));
            std::memcpy(&dw3, b3, sizeof(dw3));
            const float32x4_t vdw = dspine_mt_fp16x4_to_f32(dw0, dw1, dw2, dw3);
            acc = vfmaq_f32(acc, vcvtq_f32_s32(dots4), vmulq_f32(vdw, vdx));
        }
        vst1q_f32(dst + r, acc);
    }
    for (; r < n_out; ++r) {
        const uint8_t * rr = w_base + (size_t) r * w_nb1;
        float sum = bias ? bias[r] : 0.0f;
        for (int32_t b = 0; b < nb; ++b) {
            const size_t boff = (size_t) b * 34u;
            const uint8_t * xb = x_q8 + boff;
            const uint8_t * wb = rr + boff;
            uint16_t dx_bits, dw_bits;
            std::memcpy(&dx_bits, xb, sizeof(dx_bits));
            std::memcpy(&dw_bits, wb, sizeof(dw_bits));
            int32x4_t p = vdotq_s32(vdupq_n_s32(0),
                    vld1q_s8(reinterpret_cast<const int8_t *>(wb + 2u)),
                    vld1q_s8(reinterpret_cast<const int8_t *>(xb + 2u)));
            p = vdotq_s32(p,
                    vld1q_s8(reinterpret_cast<const int8_t *>(wb + 18u)),
                    vld1q_s8(reinterpret_cast<const int8_t *>(xb + 18u)));
            sum += dspine_mt_fp16_to_f32(dw_bits) * dspine_mt_fp16_to_f32(dx_bits) * (float) vaddvq_s32(p);
        }
        dst[r] = sum;
    }
}

namespace {

// Batched ARM64 SDOT Q8_0 x Q8_0 matvec for h_proj (n_batch = 7): streams each weight row
// once across 4 batch slots simultaneously using native vdotq_s32 + vcvt_f32_f16.
DSPINE_ARM64_DOTPROD_ATTR
void dspine_mt_matvec_batch_q8_0_q8_0_neon(
        float         * dst_all,
        int32_t         dst_stride,
        const uint8_t * w_base,
        size_t          w_nb1,
        const uint8_t * x_q8_base,
        size_t          x_q8_stride,
        int32_t         n_in,
        int32_t         r0,
        int32_t         r1,
        int32_t         n_batch) {
    const int32_t nb = n_in >> 5;
    for (int32_t r = r0; r < r1; ++r) {
        const uint8_t * wr = w_base + (size_t) r * w_nb1;
        if (r + 2 < r1) {
            __builtin_prefetch(w_base + (size_t) (r + 2) * w_nb1, 0, 1);
        }
        int32_t s = 0;
        for (; s + 4 <= n_batch; s += 4) {
            const uint8_t * x0 = x_q8_base + (size_t) (s + 0) * x_q8_stride;
            const uint8_t * x1 = x_q8_base + (size_t) (s + 1) * x_q8_stride;
            const uint8_t * x2 = x_q8_base + (size_t) (s + 2) * x_q8_stride;
            const uint8_t * x3 = x_q8_base + (size_t) (s + 3) * x_q8_stride;
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (int32_t b = 0; b < nb; ++b) {
                const size_t boff = (size_t) b * 34u;
                const uint8_t * wb = wr + boff;
                uint16_t dw_bits;
                std::memcpy(&dw_bits, wb, sizeof(dw_bits));
                const float dw = dspine_mt_fp16_to_f32(dw_bits);

                const int8x16_t w_lo = vld1q_s8(reinterpret_cast<const int8_t *>(wb + 2u));
                const int8x16_t w_hi = vld1q_s8(reinterpret_cast<const int8_t *>(wb + 18u));

                const uint8_t * xb0 = x0 + boff;
                const uint8_t * xb1 = x1 + boff;
                const uint8_t * xb2 = x2 + boff;
                const uint8_t * xb3 = x3 + boff;

                int32x4_t p0 = vdotq_s32(vdupq_n_s32(0), w_lo, vld1q_s8(reinterpret_cast<const int8_t *>(xb0 + 2u)));
                int32x4_t p1 = vdotq_s32(vdupq_n_s32(0), w_lo, vld1q_s8(reinterpret_cast<const int8_t *>(xb1 + 2u)));
                int32x4_t p2 = vdotq_s32(vdupq_n_s32(0), w_lo, vld1q_s8(reinterpret_cast<const int8_t *>(xb2 + 2u)));
                int32x4_t p3 = vdotq_s32(vdupq_n_s32(0), w_lo, vld1q_s8(reinterpret_cast<const int8_t *>(xb3 + 2u)));

                p0 = vdotq_s32(p0, w_hi, vld1q_s8(reinterpret_cast<const int8_t *>(xb0 + 18u)));
                p1 = vdotq_s32(p1, w_hi, vld1q_s8(reinterpret_cast<const int8_t *>(xb1 + 18u)));
                p2 = vdotq_s32(p2, w_hi, vld1q_s8(reinterpret_cast<const int8_t *>(xb2 + 18u)));
                p3 = vdotq_s32(p3, w_hi, vld1q_s8(reinterpret_cast<const int8_t *>(xb3 + 18u)));

                const int32x4_t dots4 = vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3));

                uint16_t dx0, dx1, dx2, dx3;
                std::memcpy(&dx0, xb0, sizeof(dx0));
                std::memcpy(&dx1, xb1, sizeof(dx1));
                std::memcpy(&dx2, xb2, sizeof(dx2));
                std::memcpy(&dx3, xb3, sizeof(dx3));
                const float32x4_t vdx = dspine_mt_fp16x4_to_f32(dx0, dx1, dx2, dx3);
                acc = vfmaq_f32(acc, vcvtq_f32_s32(dots4), vmulq_n_f32(vdx, dw));
            }
            dst_all[(size_t) (s + 0) * (size_t) dst_stride + r] = vgetq_lane_f32(acc, 0);
            dst_all[(size_t) (s + 1) * (size_t) dst_stride + r] = vgetq_lane_f32(acc, 1);
            dst_all[(size_t) (s + 2) * (size_t) dst_stride + r] = vgetq_lane_f32(acc, 2);
            dst_all[(size_t) (s + 3) * (size_t) dst_stride + r] = vgetq_lane_f32(acc, 3);
        }
        if (s < n_batch) {
            const int32_t rem = n_batch - s;
            const uint8_t * x0 = x_q8_base + (size_t) (s + 0) * x_q8_stride;
            const uint8_t * x1 = (rem > 1) ? (x_q8_base + (size_t) (s + 1) * x_q8_stride) : x0;
            const uint8_t * x2 = (rem > 2) ? (x_q8_base + (size_t) (s + 2) * x_q8_stride) : x0;
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (int32_t b = 0; b < nb; ++b) {
                const size_t boff = (size_t) b * 34u;
                const uint8_t * wb = wr + boff;
                uint16_t dw_bits;
                std::memcpy(&dw_bits, wb, sizeof(dw_bits));
                const float dw = dspine_mt_fp16_to_f32(dw_bits);

                const int8x16_t w_lo = vld1q_s8(reinterpret_cast<const int8_t *>(wb + 2u));
                const int8x16_t w_hi = vld1q_s8(reinterpret_cast<const int8_t *>(wb + 18u));

                const uint8_t * xb0 = x0 + boff;
                const uint8_t * xb1 = x1 + boff;
                const uint8_t * xb2 = x2 + boff;

                int32x4_t p0 = vdotq_s32(vdupq_n_s32(0), w_lo, vld1q_s8(reinterpret_cast<const int8_t *>(xb0 + 2u)));
                int32x4_t p1 = vdotq_s32(vdupq_n_s32(0), w_lo, vld1q_s8(reinterpret_cast<const int8_t *>(xb1 + 2u)));
                int32x4_t p2 = vdotq_s32(vdupq_n_s32(0), w_lo, vld1q_s8(reinterpret_cast<const int8_t *>(xb2 + 2u)));

                p0 = vdotq_s32(p0, w_hi, vld1q_s8(reinterpret_cast<const int8_t *>(xb0 + 18u)));
                p1 = vdotq_s32(p1, w_hi, vld1q_s8(reinterpret_cast<const int8_t *>(xb1 + 18u)));
                p2 = vdotq_s32(p2, w_hi, vld1q_s8(reinterpret_cast<const int8_t *>(xb2 + 18u)));

                const int32x4_t dots4 = vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, vdupq_n_s32(0)));

                uint16_t dx0, dx1, dx2;
                std::memcpy(&dx0, xb0, sizeof(dx0));
                std::memcpy(&dx1, xb1, sizeof(dx1));
                std::memcpy(&dx2, xb2, sizeof(dx2));
                const float32x4_t vdx = dspine_mt_fp16x4_to_f32(dx0, dx1, dx2, 0);
                acc = vfmaq_f32(acc, vcvtq_f32_s32(dots4), vmulq_n_f32(vdx, dw));
            }
            dst_all[(size_t) (s + 0) * (size_t) dst_stride + r] = vgetq_lane_f32(acc, 0);
            if (rem > 1) dst_all[(size_t) (s + 1) * (size_t) dst_stride + r] = vgetq_lane_f32(acc, 1);
            if (rem > 2) dst_all[(size_t) (s + 2) * (size_t) dst_stride + r] = vgetq_lane_f32(acc, 2);
        }
    }
}

} // namespace
#endif

namespace {

// Generic host matvec: dst[0..n_out-1] = W @ x (+ optional bias).
// Quantizes x once to W's native vec_dot_type (e.g. Q8_0/F16/F32) and dispatches to
// ARM64 NEON SDOT / GGML SIMD vec_dot across walk pool threads, with a safe to_float fallback.
void dspine_mt_matvec(
        float                      * dst,
        const ggml_tensor          * w,
        const float                * x,
        const float                * bias,
        std::vector<uint8_t>       & q_buf,
        std::vector<float>         & row_f32_buf,
        const dspine_mt_walk_guard * pool) {
    const int32_t n_in  = (int32_t) w->ne[0];
    const int32_t n_out = (int32_t) w->ne[1];
    const uint8_t * w_base = (const uint8_t *) w->data;
    const size_t    w_nb1  = w->nb[1];

    const auto * tc = ggml_get_type_traits_cpu(w->type);
    if (tc != nullptr && tc->vec_dot != nullptr) {
        const ggml_type vtype = tc->vec_dot_type;
        const void * x_ptr = nullptr;
        if (vtype == GGML_TYPE_F32) {
            x_ptr = (const void *) x;
        } else {
            const auto * x_tc = ggml_get_type_traits_cpu(vtype);
            if (x_tc != nullptr && x_tc->from_float != nullptr) {
                const size_t q_bytes = ggml_row_size(vtype, n_in);
                q_buf.resize(q_bytes);
                x_tc->from_float(x, q_buf.data(), n_in);
                x_ptr = q_buf.data();
            }
        }
        if (x_ptr != nullptr) {
            auto run_range = [&](int32_t r0, int32_t r1) {
#if defined(__aarch64__) && (defined(__ARM_FEATURE_DOTPROD) || defined(DSPINE_ARM64_DOTPROD_RUNTIME))
                if (w->type == GGML_TYPE_Q8_0 && vtype == GGML_TYPE_Q8_0 && (n_in & 31) == 0 && dspine_arm64_has_dotprod()) {
                    dspine_mt_matvec_q8_0_q8_0_neon(
                            dst + r0, w_base + (size_t) r0 * w_nb1, w_nb1,
                            (const uint8_t *) x_ptr, n_in, r1 - r0,
                            bias ? (bias + r0) : nullptr);
                    return;
                }
#endif
                const ggml_vec_dot_t dot_fn = tc->vec_dot;
                if (bias != nullptr) {
                    for (int32_t r = r0; r < r1; ++r) {
                        float val = 0.0f;
                        dot_fn(n_in, &val, 0, w_base + (size_t) r * w_nb1, 0, x_ptr, 0, 1);
                        dst[r] = val + bias[r];
                    }
                } else {
                    for (int32_t r = r0; r < r1; ++r) {
                        dot_fn(n_in, dst + r, 0, w_base + (size_t) r * w_nb1, 0, x_ptr, 0, 1);
                    }
                }
            };
            if (pool != nullptr) {
                pool->parallel_rows(n_out, run_range);
            } else {
                run_range(0, n_out);
            }
            return;
        }
    }

    if (row_f32_buf.size() < (size_t) n_in) {
        row_f32_buf.resize((size_t) n_in);
    }
    for (int32_t r = 0; r < n_out; ++r) {
        const float * w_row = dspine_dequant_row(w, r, row_f32_buf);
        const float val = dspine_sel_dot_f32(w_row, x, n_in);
        dst[r] = bias ? (val + bias[r]) : val;
    }
}

// Pre-compute W @ x_all[0..n_batch-1] in a single streaming pass over W (cuts L2/L3 weight
// bandwidth by n_batch = 7x for minitail.h_proj). dst_all has layout [n_batch, n_out].
void dspine_mt_matvec_batch(
        float                      * dst_all,
        const ggml_tensor          * w,
        const float                * x_all,
        int32_t                      n_batch,
        std::vector<uint8_t>       & q_buf,
        std::vector<float>         & row_f32_buf,
        const dspine_mt_walk_guard * pool) {
    const int32_t n_in  = (int32_t) w->ne[0];
    const int32_t n_out = (int32_t) w->ne[1];
    const uint8_t * w_base = (const uint8_t *) w->data;
    const size_t    w_nb1  = w->nb[1];

    const auto * tc = ggml_get_type_traits_cpu(w->type);
    if (tc != nullptr && tc->vec_dot != nullptr) {
        const ggml_type vtype = tc->vec_dot_type;
        const uint8_t * x_q_base   = nullptr;
        size_t          x_q_stride = 0;
        if (vtype == GGML_TYPE_F32) {
            x_q_base   = reinterpret_cast<const uint8_t *>(x_all);
            x_q_stride = (size_t) n_in * sizeof(float);
        } else {
            const auto * x_tc = ggml_get_type_traits_cpu(vtype);
            if (x_tc != nullptr && x_tc->from_float != nullptr) {
                x_q_stride = ggml_row_size(vtype, n_in);
                q_buf.resize(x_q_stride * (size_t) n_batch);
                for (int32_t s = 0; s < n_batch; ++s) {
                    x_tc->from_float(x_all + (size_t) s * (size_t) n_in, q_buf.data() + (size_t) s * x_q_stride, n_in);
                }
                x_q_base = q_buf.data();
            }
        }
        if (x_q_base != nullptr) {
            const ggml_vec_dot_t dot_fn = tc->vec_dot;
            const bool use_2x2 = (tc->nrows == 2) && (n_batch >= 2);
            auto run_range = [&](int32_t r0, int32_t r1) {
#if defined(__aarch64__) && (defined(__ARM_FEATURE_DOTPROD) || defined(DSPINE_ARM64_DOTPROD_RUNTIME))
                if (w->type == GGML_TYPE_Q8_0 && vtype == GGML_TYPE_Q8_0 && (n_in & 31) == 0 && dspine_arm64_has_dotprod()) {
                    dspine_mt_matvec_batch_q8_0_q8_0_neon(
                            dst_all, n_out, w_base, w_nb1,
                            x_q_base, x_q_stride, n_in, r0, r1, n_batch);
                    return;
                }
#endif
                int32_t r = r0;
                if (use_2x2) {
                    for (; r + 2 <= r1; r += 2) {
                        const uint8_t * w_r = w_base + (size_t) r * w_nb1;
                        int32_t s = 0;
                        for (; s + 2 <= n_batch; s += 2) {
                            dot_fn(n_in, dst_all + (size_t) s * (size_t) n_out + r, (size_t) n_out,
                                   w_r, w_nb1, x_q_base + (size_t) s * x_q_stride, x_q_stride, 2);
                        }
                        for (; s < n_batch; ++s) {
                            const uint8_t * xs = x_q_base + (size_t) s * x_q_stride;
                            dot_fn(n_in, dst_all + (size_t) s * (size_t) n_out + r + 0, 0, w_r,         0, xs, 0, 1);
                            dot_fn(n_in, dst_all + (size_t) s * (size_t) n_out + r + 1, 0, w_r + w_nb1, 0, xs, 0, 1);
                        }
                    }
                }
                for (; r < r1; ++r) {
                    const uint8_t * w_r = w_base + (size_t) r * w_nb1;
                    for (int32_t s = 0; s < n_batch; ++s) {
                        dot_fn(n_in, dst_all + (size_t) s * (size_t) n_out + r, 0,
                               w_r, 0, x_q_base + (size_t) s * x_q_stride, 0, 1);
                    }
                }
            };
            if (pool != nullptr) {
                pool->parallel_rows(n_out, run_range);
            } else {
                run_range(0, n_out);
            }
            return;
        }
    }

    if (row_f32_buf.size() < (size_t) n_in) {
        row_f32_buf.resize((size_t) n_in);
    }
    for (int32_t r = 0; r < n_out; ++r) {
        const float * w_row = dspine_dequant_row(w, r, row_f32_buf);
        for (int32_t s = 0; s < n_batch; ++s) {
            dst_all[(size_t) s * (size_t) n_out + r] = dspine_sel_dot_f32(w_row, x_all + (size_t) s * (size_t) n_in, n_in);
        }
    }
}

void dspine_mt_gru_cell_step(float * h_gru, const float * ih, const float * hh, int32_t d_mt) {
    const float * ih_r = ih;
    const float * ih_z = ih + d_mt;
    const float * ih_n = ih + 2 * d_mt;
    const float * hh_r = hh;
    const float * hh_z = hh + d_mt;
    const float * hh_n = hh + 2 * d_mt;
    for (int32_t i = 0; i < d_mt; ++i) {
        const float r = 1.0f / (1.0f + std::exp(-(ih_r[i] + hh_r[i])));
        const float z = 1.0f / (1.0f + std::exp(-(ih_z[i] + hh_z[i])));
        const float n = std::tanh(ih_n[i] + r * hh_n[i]);
        h_gru[i] = (1.0f - z) * n + z * h_gru[i];
    }
}

static inline int32_t dspine_mt_highest_pow2(int32_t v) {
    int32_t p = 1;
    while (p <= v / 2) {
        p <<= 1;
    }
    return (v >= 1) ? p : 0;
}

static inline int32_t dspine_mt_cache_set_idx(int32_t local_id, int32_t n_sets) {
    uint32_t h = (uint32_t) local_id * 2654435761u;
    h ^= h >> 16;
    return (int32_t) (h & (uint32_t) (n_sets - 1));
}

static bool dspine_mt_lm_cache_prepare(
        llama_dspine_step_state::mt_lm_cache_state & c,
        const ggml_tensor                          * lm_head_t,
        size_t                                       row_bytes,
        bool                                         has_shortlist) {
    if (c.tensor == lm_head_t &&
        c.buffer == lm_head_t->buffer &&
        c.data == lm_head_t->data &&
        c.extra == lm_head_t->extra &&
        c.type == lm_head_t->type &&
        c.ne0 == lm_head_t->ne[0] &&
        c.ne1 == lm_head_t->ne[1] &&
        c.has_shortlist == has_shortlist &&
        c.row_bytes == row_bytes) {
        return !c.tags.empty();
    }

    // Bound host cache strictly <= 6 MiB (e.g. 4096 rows for IQ2_NL/IQ3_NL/Q3_K/Q4_0 = 2.5-4.5 MiB)
    constexpr size_t k_max_cache_bytes = 6u * 1024u * 1024u;
    const size_t row_stride = (row_bytes + 63u) & ~size_t(63u);
    const int32_t max_slots = (row_stride > 0 && row_stride <= k_max_cache_bytes)
            ? (int32_t) std::min<size_t>(4096u, k_max_cache_bytes / row_stride)
            : 0;

    c.tensor        = lm_head_t;
    c.buffer        = lm_head_t->buffer;
    c.data          = lm_head_t->data;
    c.extra         = lm_head_t->extra;
    c.type          = lm_head_t->type;
    c.ne0           = lm_head_t->ne[0];
    c.ne1           = lm_head_t->ne[1];
    c.has_shortlist = has_shortlist;
    c.row_bytes     = row_bytes;
    c.row_stride    = row_stride;
    c.cur_epoch     = 0;
    c.hits          = 0;
    c.misses        = 0;

    if (max_slots <= 0 || lm_head_t->ne[1] <= 0) {
        c.n_prefix = 0;
        c.n_sets   = 0;
        c.tags.clear();
        c.set_lru.clear();
        c.rows.clear();
        c.slot_epoch.clear();
        return false;
    }

    if (lm_head_t->ne[1] <= (int64_t) max_slots) {
        c.n_prefix = (int32_t) lm_head_t->ne[1];
        c.n_sets   = 0;
    } else if (has_shortlist && max_slots >= 4) {
        c.n_prefix = std::min<int32_t>(2048, dspine_mt_highest_pow2(max_slots / 2));
        c.n_sets   = dspine_mt_highest_pow2((max_slots - c.n_prefix) / 2);
    } else {
        c.n_prefix = 0;
        c.n_sets   = dspine_mt_highest_pow2(max_slots / 2);
    }

    const int32_t total_slots = c.n_prefix + 2 * c.n_sets;
    c.tags.assign((size_t) total_slots, -1);
    c.set_lru.assign((size_t) c.n_sets, 0u);
    c.rows.resize((size_t) total_slots * row_stride);
    c.slot_epoch.assign((size_t) total_slots, 0u);
    return total_slots > 0;
}

static inline int32_t dspine_mt_cache_find(
        llama_dspine_step_state::mt_lm_cache_state & c,
        int32_t                                      local_id) {
    if (local_id < c.n_prefix) {
        return (c.tags[local_id] == local_id) ? local_id : -1;
    }
    if (c.n_sets <= 0) {
        return -1;
    }
    const int32_t s     = dspine_mt_cache_set_idx(local_id, c.n_sets);
    const int32_t slot0 = c.n_prefix + (s << 1);
    if (c.tags[slot0] == local_id) {
        c.set_lru[s] = 1u;
        return slot0;
    }
    if (c.tags[slot0 + 1] == local_id) {
        c.set_lru[s] = 0u;
        return slot0 + 1;
    }
    return -1;
}

} // namespace

// Exact CLSM-DFlash MiniTail-GRU + Zero-Copy lm_head Top-K Candidate Reranker.
// Supports both Pure MiniTail (markov_rank == 0, 0 MiB Markov RAM) and Hybrid MiniTail + Markov
// (markov_rank > 0 when selector_predecessor/successor/hidden are also loaded).
bool dspine_run_minitail_walk(
        const llama_model       & model,
        const llama_model       * model_tgt,
        llama_dspine_step_state & st,
        int32_t                   n_threads,
        int32_t                   n_prop,
        int32_t                   n_walk,
        int32_t                   top_k,
        int32_t                   markov_rank,
        const int32_t           * shortlist,
        int64_t                   n_shortlist,
        int32_t                   anc_tok,
        int32_t                 * out_tokens,
        float                   * out_probs,
        const int32_t           * cand_data,
        const float             * unary_data,
        const float             * h_raw_data,
        const float             * gate_data,
        const float             * anc_embd_host_opt) {
    const auto & ds = model.dspine;
    const int32_t H    = (int32_t) model.hparams.n_embd;
    const int32_t d_mt = (int32_t) model.hparams.dspine_minitail_dim;

    if (n_prop <= 0 || n_walk <= 0 || n_walk > n_prop || top_k <= 0 || d_mt <= 0 || H <= 0) {
        return false;
    }
    if (model_tgt == nullptr || model_tgt->tok_embd == nullptr) {
        return false;
    }
    const ggml_tensor * tok_embd_t = model_tgt->tok_embd;
    const ggml_tensor * lm_head_t  = (model.output != nullptr) ? model.output : model_tgt->output;
    if (lm_head_t == nullptr || tok_embd_t->ne[0] != H || lm_head_t->ne[0] != H) {
        return false;
    }
    if (cand_data == nullptr) {
        if (st.sel_cand.size() < (size_t) n_prop * (size_t) top_k) return false;
        cand_data = st.sel_cand.data();
    }
    if (unary_data == nullptr) {
        if (st.sel_unary.size() < (size_t) n_prop * (size_t) top_k) return false;
        unary_data = st.sel_unary.data();
    }
    if (h_raw_data == nullptr) {
        if (st.mt_h_raw.size() < (size_t) n_prop * (size_t) H) return false;
        h_raw_data = st.mt_h_raw.data();
    }
    if (anc_embd_host_opt == nullptr && st.use_host_embd && st.anc_embd_host.size() == (size_t) H) {
        anc_embd_host_opt = st.anc_embd_host.data();
    }
    if (!dspine_host_table_readable(ds.minitail_h_proj) ||
        !dspine_host_table_readable(ds.minitail_emb_proj) ||
        !dspine_host_table_readable(ds.minitail_in_norm) ||
        !dspine_host_table_readable(ds.minitail_gru_ih_w) ||
        !dspine_host_table_readable(ds.minitail_gru_ih_b) ||
        !dspine_host_table_readable(ds.minitail_gru_hh_w) ||
        !dspine_host_table_readable(ds.minitail_gru_hh_b) ||
        !dspine_host_table_readable(ds.minitail_out_norm) ||
        !dspine_host_table_readable(ds.minitail_out_proj) ||
        !dspine_host_table_readable(ds.minitail_alpha)) {
        return false;
    }
    if (ds.minitail_h_proj->ne[0] != H || ds.minitail_h_proj->ne[1] != d_mt ||
        ds.minitail_emb_proj->ne[0] != H || ds.minitail_emb_proj->ne[1] != d_mt ||
        ds.minitail_in_norm->ne[0] != d_mt ||
        ds.minitail_gru_ih_w->ne[0] != d_mt || ds.minitail_gru_ih_w->ne[1] != 3 * d_mt ||
        ds.minitail_gru_ih_b->ne[0] != 3 * d_mt ||
        ds.minitail_gru_hh_w->ne[0] != d_mt || ds.minitail_gru_hh_w->ne[1] != 3 * d_mt ||
        ds.minitail_gru_hh_b->ne[0] != 3 * d_mt ||
        ds.minitail_out_norm->ne[0] != d_mt ||
        ds.minitail_out_proj->ne[0] != d_mt || ds.minitail_out_proj->ne[1] != H ||
        ds.minitail_alpha->ne[0] < 1) {
        return false;
    }

    // Optional Hybrid Markov selector setup
    const bool use_hybrid_markov = (markov_rank > 0 &&
            model.dflash_selector_prev != nullptr &&
            model.dflash_selector_next != nullptr &&
            (gate_data != nullptr || st.sel_gate.size() >= (size_t) n_prop * (size_t) markov_rank));
    if (use_hybrid_markov && gate_data == nullptr) {
        gate_data = st.sel_gate.data();
    }
    const ggml_tensor * prev_t  = use_hybrid_markov ? model.dflash_selector_prev  : nullptr;
    const ggml_tensor * next_t  = use_hybrid_markov ? model.dflash_selector_next  : nullptr;
    const ggml_tensor * decay_t = use_hybrid_markov ? model.dflash_selector_decay : nullptr;
    const float * decay_ptr   = nullptr;
    const float * one_m_d_ptr = nullptr;
    if (use_hybrid_markov) {
        if (!dspine_host_table_readable(prev_t) || !dspine_host_table_readable(next_t) ||
            prev_t->ne[0] != markov_rank || next_t->ne[0] != markov_rank) {
            return false;
        }
        st.sel_prev_buf.resize(markov_rank);
        st.sel_next_buf.resize(markov_rank);
        st.sel_cond_buf.resize(markov_rank);
        if (decay_t != nullptr) {
            if (!dspine_host_table_readable(decay_t) || decay_t->ne[0] != markov_rank) {
                return false;
            }
            if (st.sel_decay_cached_tensor != decay_t || (int32_t) st.sel_decay_buf.size() != markov_rank) {
                const float * logit_f32 = dspine_dequant_row(decay_t, 0, st.sel_prev_buf);
                st.sel_decay_buf.resize(markov_rank);
                st.sel_one_m_decay_buf.resize(markov_rank);
                for (int32_t d = 0; d < markov_rank; ++d) {
                    const float dec = 1.0f / (1.0f + std::exp(-logit_f32[d]));
                    st.sel_decay_buf[d]       = dec;
                    st.sel_one_m_decay_buf[d] = 1.0f - dec;
                }
                st.sel_decay_cached_tensor = decay_t;
            }
            st.sel_prefix_state_buf.resize(markov_rank);
            decay_ptr   = st.sel_decay_buf.data();
            one_m_d_ptr = st.sel_one_m_decay_buf.data();
        }
    }

    // Prepare MiniTail scratch buffers (zero per-step reallocations after first call)
    st.mt_h_proj_all.resize((size_t) n_walk * (size_t) d_mt);
    st.mt_emb_buf.resize((size_t) H);
    st.mt_emb_proj_buf.resize((size_t) d_mt);
    st.mt_x_buf.resize((size_t) d_mt);
    st.mt_gru_h.assign((size_t) d_mt, 0.0f);
    st.mt_gru_ih.resize((size_t) (3 * d_mt));
    st.mt_gru_hh.resize((size_t) (3 * d_mt));
    st.mt_h_norm.resize((size_t) d_mt);
    st.mt_u_buf.resize((size_t) H);
    st.mt_lm_f32_buf.resize((size_t) H);
    st.sel_scores_buf.resize((size_t) top_k);
    st.sel_cands_buf.resize((size_t) top_k);
    st.mt_local_cands_buf.resize((size_t) top_k);
    st.mt_lm_row_ptrs.resize((size_t) top_k);

    const bool tok_embd_host = dspine_host_table_readable(tok_embd_t);
    const size_t tok_embd_row_bytes = ggml_row_size(tok_embd_t->type, H);
    const auto * tok_embd_traits = ggml_get_type_traits(tok_embd_t->type);
    if (!tok_embd_host) {
        if (dspine_tensor_is_opaque_repack(tok_embd_t)) {
            LLAMA_LOG_ERROR("%s: target token_embd is in opaque CPU_REPACK buffer (get_tensor unsupported)\n", __func__);
            return false;
        }
        if (tok_embd_t->type != GGML_TYPE_F32 && (tok_embd_traits == nullptr || tok_embd_traits->to_float == nullptr)) {
            return false;
        }
        st.mt_emb_raw_buf.resize(tok_embd_row_bytes);
    }

    const bool lm_host = dspine_host_table_readable(lm_head_t);
    const size_t lm_row_bytes = ggml_row_size(lm_head_t->type, H);
    const auto * lm_traits = ggml_get_type_traits(lm_head_t->type);
    const auto * lm_tc     = ggml_get_type_traits_cpu(lm_head_t->type);
    const bool lm_use_vecdot = (lm_tc != nullptr && lm_tc->vec_dot != nullptr &&
            (lm_tc->vec_dot_type == GGML_TYPE_F32 ||
             (ggml_get_type_traits_cpu(lm_tc->vec_dot_type) != nullptr &&
              ggml_get_type_traits_cpu(lm_tc->vec_dot_type)->from_float != nullptr)));
    if (!lm_use_vecdot && lm_head_t->type != GGML_TYPE_F32 && (lm_traits == nullptr || lm_traits->to_float == nullptr)) {
        return false;
    }
    if (!lm_host) {
        if (dspine_tensor_is_opaque_repack(lm_head_t)) {
            LLAMA_LOG_ERROR("%s: lm_head '%s' is in opaque CPU_REPACK buffer (get_tensor unsupported)\n",
                    __func__, lm_head_t->name);
            return false;
        }
        st.mt_lm_row_buf.resize(lm_row_bytes);
    }

    // Read small F32 norm/bias/alpha tensors directly (zero-copy when F32)
    std::vector<float> tmp_scalar;
    const float * in_norm_w  = (ds.minitail_in_norm->type == GGML_TYPE_F32)
            ? reinterpret_cast<const float *>(ds.minitail_in_norm->data)
            : dspine_dequant_row(ds.minitail_in_norm, 0, st.mt_x_buf);
    const float * out_norm_w = (ds.minitail_out_norm->type == GGML_TYPE_F32)
            ? reinterpret_cast<const float *>(ds.minitail_out_norm->data)
            : dspine_dequant_row(ds.minitail_out_norm, 0, st.mt_h_norm);
    const float * gru_ih_b   = (ds.minitail_gru_ih_b->type == GGML_TYPE_F32)
            ? reinterpret_cast<const float *>(ds.minitail_gru_ih_b->data)
            : dspine_dequant_row(ds.minitail_gru_ih_b, 0, st.mt_gru_ih);
    const float * gru_hh_b   = (ds.minitail_gru_hh_b->type == GGML_TYPE_F32)
            ? reinterpret_cast<const float *>(ds.minitail_gru_hh_b->data)
            : dspine_dequant_row(ds.minitail_gru_hh_b, 0, st.mt_gru_hh);
    float alpha = 0.0f;
    if (ds.minitail_alpha->type == GGML_TYPE_F32) {
        alpha = *reinterpret_cast<const float *>(ds.minitail_alpha->data);
    } else {
        tmp_scalar.resize((size_t) ds.minitail_alpha->ne[0]);
        alpha = dspine_dequant_row(ds.minitail_alpha, 0, tmp_scalar)[0];
    }
    // Materialize non-F32 norms/biases into dedicated storage if needed (rare; contract requires F32)
    std::vector<float> in_norm_copy, out_norm_copy, ih_b_copy, hh_b_copy;
    if (ds.minitail_in_norm->type != GGML_TYPE_F32)  { in_norm_copy.assign(in_norm_w, in_norm_w + d_mt);       in_norm_w  = in_norm_copy.data(); }
    if (ds.minitail_out_norm->type != GGML_TYPE_F32) { out_norm_copy.assign(out_norm_w, out_norm_w + d_mt);    out_norm_w = out_norm_copy.data(); }
    if (ds.minitail_gru_ih_b->type != GGML_TYPE_F32) { ih_b_copy.assign(gru_ih_b, gru_ih_b + 3 * d_mt);        gru_ih_b   = ih_b_copy.data(); }
    if (ds.minitail_gru_hh_b->type != GGML_TYPE_F32) { hh_b_copy.assign(gru_hh_b, gru_hh_b + 3 * d_mt);        gru_hh_b   = hh_b_copy.data(); }

    // Wake persistent MiniTail micro-pool once for this walk (sleeps immediately on RAII exit)
    const int32_t mt_threads = (st.env_cfg.mt_threads_ovr > 0)
            ? st.env_cfg.mt_threads_ovr
            : ((d_mt >= 256) ? std::clamp<int32_t>(n_threads, 1, 4) : 1);
    dspine_mt_walk_guard mt_pool_guard(st, mt_threads);

    // 0. If lm_head resides on a non-host backend (e.g. HTP0 tiled), prepare bounded host raw-row
    // cache and upfront-deduplicate + parallel-unpack all unique cache misses across all n_walk slots.
    // All candidate local_ids in st.sel_cand[0 .. n_walk*top_k - 1] are already fixed from Pass-1.
    const bool use_lm_cache = !lm_host && st.env_cfg.mt_lm_cache &&
            dspine_mt_lm_cache_prepare(st.mt_lm_cache, lm_head_t, lm_row_bytes, shortlist != nullptr);
    const bool prof_mt = st.env_cfg.profile_sel;
    if (use_lm_cache) {
        const int64_t t_get0 = prof_mt ? ggml_time_us() : 0;
        const int32_t total_cands = n_walk * top_k;
        // Validate all candidate indices up front before mutating any cache tags
        for (int32_t i = 0; i < total_cands; ++i) {
            const int32_t local_id = cand_data[i];
            if (local_id < 0 || local_id >= lm_head_t->ne[1]) {
                return false;
            }
            if (shortlist != nullptr && local_id >= n_shortlist) {
                return false;
            }
        }
        auto & c = st.mt_lm_cache;
        if (++c.cur_epoch == 0u) {
            std::fill(c.slot_epoch.begin(), c.slot_epoch.end(), 0u);
            c.cur_epoch = 1u;
        }
        const uint32_t epoch = c.cur_epoch;
        c.step_miss_ids.clear();
        c.step_miss_slots.clear();
        for (int32_t i = 0; i < total_cands; ++i) {
            const int32_t local_id = cand_data[i];
            const int32_t hit_slot = dspine_mt_cache_find(c, local_id);
            if (hit_slot >= 0) {
                c.slot_epoch[hit_slot] = epoch;
                c.hits += 1;
                continue;
            }
            c.misses += 1;
            int32_t target_slot = -1;
            if (local_id < c.n_prefix) {
                target_slot = local_id;
            } else if (c.n_sets > 0) {
                const int32_t s      = dspine_mt_cache_set_idx(local_id, c.n_sets);
                const int32_t slot0  = c.n_prefix + (s << 1);
                const uint8_t victim = c.set_lru[s];
                if (c.slot_epoch[slot0 + victim] != epoch) {
                    target_slot  = slot0 + victim;
                    c.set_lru[s] = victim ^ 1u;
                } else if (c.slot_epoch[slot0 + (victim ^ 1u)] != epoch) {
                    target_slot  = slot0 + (victim ^ 1u);
                }
            }
            if (target_slot >= 0) {
                // Claim slot immediately so duplicates later in this step hit dspine_mt_cache_find
                c.tags[target_slot]       = local_id;
                c.slot_epoch[target_slot] = epoch;
                c.step_miss_ids.push_back(local_id);
                c.step_miss_slots.push_back(target_slot);
            }
        }

        const int32_t n_miss = (int32_t) c.step_miss_ids.size();
        if (n_miss > 0) {
            const bool lm_is_htp = dspine_tensor_is_htp_dev(lm_head_t);
            auto unpack_range = [&](int32_t i0, int32_t i1) {
                for (int32_t i = i0; i < i1; ++i) {
                    const int32_t lid  = c.step_miss_ids[i];
                    const int32_t slot = c.step_miss_slots[i];
                    ggml_backend_tensor_get(lm_head_t,
                            c.rows.data() + (size_t) slot * c.row_stride,
                            (size_t) lid * lm_row_bytes, lm_row_bytes);
                }
            };
            if (lm_is_htp && n_miss >= 4) {
                mt_pool_guard.parallel_items(n_miss, 4, 2, unpack_range);
            } else {
                unpack_range(0, n_miss);
            }
        }
        if (prof_mt) {
            st.mt_lm_get_us += ggml_time_us() - t_get0;
        }
    }

    // 1. Pre-compute h_proj(h_raw[0..n_walk-1]) in ONE streaming pass over minitail.h_proj.weight
    dspine_mt_matvec_batch(st.mt_h_proj_all.data(), ds.minitail_h_proj, h_raw_data, n_walk, st.mt_q_buf, st.mt_lm_f32_buf, &mt_pool_guard);

    const uint8_t * lm_base = lm_host ? (const uint8_t *) lm_head_t->data : nullptr;
    const size_t    lm_nb1  = lm_head_t->nb[1];

    const uint8_t * next_base = use_hybrid_markov ? (const uint8_t *) next_t->data : nullptr;
    const size_t    next_nb1  = use_hybrid_markov ? next_t->nb[1] : 0;
#if defined(__aarch64__)
    const uint8_t * prev_base = use_hybrid_markov ? (const uint8_t *) prev_t->data : nullptr;
    const size_t    prev_nb1  = use_hybrid_markov ? prev_t->nb[1] : 0;
    const bool prev_fast_q4_0   = use_hybrid_markov && (prev_t->type == GGML_TYPE_Q4_0)   && ((markov_rank & 31) == 0);
    const bool prev_fast_q8_0   = use_hybrid_markov && (prev_t->type == GGML_TYPE_Q8_0)   && ((markov_rank & 31) == 0);
    const bool prev_fast_iq4_nl = use_hybrid_markov && (prev_t->type == GGML_TYPE_IQ4_NL) && ((markov_rank & 31) == 0);
    const bool next_fast_q4_0   = use_hybrid_markov && (next_t->type == GGML_TYPE_Q4_0)   && ((markov_rank & 31) == 0);
    const bool next_fast_q8_0   = use_hybrid_markov && (next_t->type == GGML_TYPE_Q8_0)   && ((markov_rank & 31) == 0);
    const bool next_fast_iq4_nl = use_hybrid_markov && (next_t->type == GGML_TYPE_IQ4_NL) && ((markov_rank & 31) == 0);
#endif

    int32_t pred_tok = anc_tok;
    for (int32_t pos = 0; pos < n_walk; ++pos) {
        if (pred_tok < 0 || pred_tok >= tok_embd_t->ne[1]) {
            return false;
        }
        if (use_hybrid_markov && pred_tok >= prev_t->ne[1]) {
            return false;
        }

        const int32_t * cand_row  = cand_data  + (size_t) pos * (size_t) top_k;
        const float   * unary_row = unary_data + (size_t) pos * (size_t) top_k;

        for (int32_t k = 0; k < top_k; ++k) {
            const int32_t local_id = cand_row[k];
            if (local_id < 0 || local_id >= lm_head_t->ne[1]) {
                return false;
            }
            int32_t tok_id = local_id;
            if (shortlist != nullptr) {
                if (local_id >= n_shortlist) {
                    return false;
                }
                tok_id = shortlist[local_id];
            }
            if (use_hybrid_markov && (tok_id < 0 || tok_id >= next_t->ne[1])) {
                return false;
            }
            st.mt_local_cands_buf[k] = local_id;
            st.sel_cands_buf[k]      = tok_id;
        }

        // 2. Read target token embedding e_prev = tok_embd[t_prev] (zero-copy / on-the-fly dequant)
        const float * e_prev = nullptr;
        if (pos == 0 && pred_tok == anc_tok && anc_embd_host_opt != nullptr) {
            e_prev = anc_embd_host_opt;
        } else if (tok_embd_host) {
            e_prev = dspine_dequant_row(tok_embd_t, pred_tok, st.mt_emb_buf);
        } else {
            ggml_backend_tensor_get(tok_embd_t, st.mt_emb_raw_buf.data(), (size_t) pred_tok * tok_embd_row_bytes, tok_embd_row_bytes);
            if (tok_embd_t->type == GGML_TYPE_F32) {
                e_prev = reinterpret_cast<const float *>(st.mt_emb_raw_buf.data());
            } else {
                tok_embd_traits->to_float(st.mt_emb_raw_buf.data(), st.mt_emb_buf.data(), H);
                e_prev = st.mt_emb_buf.data();
            }
        }

        // 3. x_s = rmsnorm(h_proj(h_raw[pos]) + emb_proj(e_prev), in_norm.weight, eps=1e-6)
        dspine_mt_matvec(st.mt_emb_proj_buf.data(), ds.minitail_emb_proj, e_prev, nullptr, st.mt_q_buf, st.mt_lm_f32_buf, &mt_pool_guard);
        const float * h_proj_s = st.mt_h_proj_all.data() + (size_t) pos * (size_t) d_mt;
        dspine_mt_rmsnorm_add(st.mt_x_buf.data(), h_proj_s, st.mt_emb_proj_buf.data(), in_norm_w, d_mt);

        // 4. Standard PyTorch nn.GRUCell(d_mt, d_mt) step (gate order [r, z, n])
        dspine_mt_matvec(st.mt_gru_ih.data(), ds.minitail_gru_ih_w, st.mt_x_buf.data(), gru_ih_b, st.mt_q_buf, st.mt_lm_f32_buf, &mt_pool_guard);
        const float * hh_ptr = gru_hh_b;
        if (pos > 0) {
            dspine_mt_matvec(st.mt_gru_hh.data(), ds.minitail_gru_hh_w, st.mt_gru_h.data(), gru_hh_b, st.mt_q_buf, st.mt_lm_f32_buf, &mt_pool_guard);
            hh_ptr = st.mt_gru_hh.data();
        }
        dspine_mt_gru_cell_step(st.mt_gru_h.data(), st.mt_gru_ih.data(), hh_ptr, d_mt);

        // 5. u_s = out_proj(rmsnorm(h_gru_s, out_norm.weight, eps=1e-6))
        dspine_mt_rmsnorm(st.mt_h_norm.data(), st.mt_gru_h.data(), out_norm_w, d_mt);
        dspine_mt_matvec(st.mt_u_buf.data(), ds.minitail_out_proj, st.mt_h_norm.data(), nullptr, st.mt_q_buf, st.mt_lm_f32_buf, &mt_pool_guard);

        // 6. Optional Hybrid Markov conditioning vector for slot pos
        if (use_hybrid_markov) {
            const float * gate_row = gate_data + (size_t) pos * (size_t) markov_rank;
            if (decay_ptr != nullptr) {
                float * pstate = st.sel_prefix_state_buf.data();
#if defined(__aarch64__)
                if (prev_fast_q4_0) {
                    if (pos == 0) {
                        dspine_sel_prefix_init_q4_0_f32(pstate, st.sel_cond_buf.data(), prev_base + (size_t) pred_tok * prev_nb1, gate_row, markov_rank);
                    } else {
                        dspine_sel_prefix_step_q4_0_f32(pstate, st.sel_cond_buf.data(), prev_base + (size_t) pred_tok * prev_nb1, decay_ptr, one_m_d_ptr, gate_row, markov_rank);
                    }
                } else if (prev_fast_q8_0) {
                    if (pos == 0) {
                        dspine_sel_prefix_init_q8_0_f32(pstate, st.sel_cond_buf.data(), prev_base + (size_t) pred_tok * prev_nb1, gate_row, markov_rank);
                    } else {
                        dspine_sel_prefix_step_q8_0_f32(pstate, st.sel_cond_buf.data(), prev_base + (size_t) pred_tok * prev_nb1, decay_ptr, one_m_d_ptr, gate_row, markov_rank);
                    }
                } else if (prev_fast_iq4_nl) {
                    if (pos == 0) {
                        dspine_sel_prefix_init_iq4_nl_f32(pstate, st.sel_cond_buf.data(), prev_base + (size_t) pred_tok * prev_nb1, gate_row, markov_rank);
                    } else {
                        dspine_sel_prefix_step_iq4_nl_f32(pstate, st.sel_cond_buf.data(), prev_base + (size_t) pred_tok * prev_nb1, decay_ptr, one_m_d_ptr, gate_row, markov_rank);
                    }
                } else {
                    const float * prev_f32 = dspine_dequant_row(prev_t, pred_tok, st.sel_prev_buf);
                    if (pos == 0) {
                        for (int32_t d = 0; d < markov_rank; ++d) {
                            pstate[d] = prev_f32[d];
                            st.sel_cond_buf[d] = prev_f32[d] * gate_row[d];
                        }
                    } else {
                        for (int32_t d = 0; d < markov_rank; ++d) {
                            const float s_val = (decay_ptr[d] * pstate[d]) + (one_m_d_ptr[d] * prev_f32[d]);
                            pstate[d] = s_val;
                            st.sel_cond_buf[d] = s_val * gate_row[d];
                        }
                    }
                }
#else
                const float * prev_f32 = dspine_dequant_row(prev_t, pred_tok, st.sel_prev_buf);
                if (pos == 0) {
                    for (int32_t d = 0; d < markov_rank; ++d) {
                        pstate[d] = prev_f32[d];
                        st.sel_cond_buf[d] = prev_f32[d] * gate_row[d];
                    }
                } else {
                    for (int32_t d = 0; d < markov_rank; ++d) {
                        const float s_val = (decay_ptr[d] * pstate[d]) + (one_m_d_ptr[d] * prev_f32[d]);
                        pstate[d] = s_val;
                        st.sel_cond_buf[d] = s_val * gate_row[d];
                    }
                }
#endif
            } else {
#if defined(__aarch64__)
                if (prev_fast_q4_0) {
                    dspine_sel_mul_q4_0_f32(st.sel_cond_buf.data(), prev_base + (size_t) pred_tok * prev_nb1, gate_row, markov_rank);
                } else if (prev_fast_q8_0) {
                    dspine_sel_mul_q8_0_f32(st.sel_cond_buf.data(), prev_base + (size_t) pred_tok * prev_nb1, gate_row, markov_rank);
                } else if (prev_fast_iq4_nl) {
                    dspine_sel_mul_iq4_nl_f32(st.sel_cond_buf.data(), prev_base + (size_t) pred_tok * prev_nb1, gate_row, markov_rank);
                } else {
                    const float * prev_f32 = dspine_dequant_row(prev_t, pred_tok, st.sel_prev_buf);
                    for (int32_t d = 0; d < markov_rank; ++d) {
                        st.sel_cond_buf[d] = prev_f32[d] * gate_row[d];
                    }
                }
#else
                const float * prev_f32 = dspine_dequant_row(prev_t, pred_tok, st.sel_prev_buf);
                for (int32_t d = 0; d < markov_rank; ++d) {
                    st.sel_cond_buf[d] = prev_f32[d] * gate_row[d];
                }
#endif
            }
        }

        // 7. Quantize u_s ONCE for lm_head vec_dot and rerank all top_k candidates
        const int64_t t_dot0 = prof_mt ? ggml_time_us() : 0;
        const void * u_q_ptr = nullptr;
        if (lm_use_vecdot) {
            const ggml_type vtype = lm_tc->vec_dot_type;
            if (vtype == GGML_TYPE_F32) {
                u_q_ptr = (const void *) st.mt_u_buf.data();
            } else {
                const size_t q_bytes = ggml_row_size(vtype, H);
                st.mt_q_buf.resize(q_bytes);
                ggml_get_type_traits_cpu(vtype)->from_float(st.mt_u_buf.data(), st.mt_q_buf.data(), H);
                u_q_ptr = st.mt_q_buf.data();
            }
        }

        bool all_rows_ready = lm_host || use_lm_cache;
        if (lm_host) {
            for (int32_t k = 0; k < top_k; ++k) {
                st.mt_lm_row_ptrs[k] = lm_base + (size_t) st.mt_local_cands_buf[k] * lm_nb1;
            }
        } else if (use_lm_cache) {
            auto & c = st.mt_lm_cache;
            for (int32_t k = 0; k < top_k; ++k) {
                const int32_t slot = dspine_mt_cache_find(c, st.mt_local_cands_buf[k]);
                if (slot >= 0) {
                    st.mt_lm_row_ptrs[k] = c.rows.data() + (size_t) slot * c.row_stride;
                } else {
                    st.mt_lm_row_ptrs[k] = nullptr;
                    all_rows_ready = false;
                }
            }
        }

        const bool parallel_cand_dot = all_rows_ready && lm_use_vecdot && !use_hybrid_markov && top_k >= 16;
        int64_t slot_fallback_get_us = 0;
        if (parallel_cand_dot) {
            const ggml_vec_dot_t dot_fn = lm_tc->vec_dot;
            const uint8_t * const * row_ptrs = st.mt_lm_row_ptrs.data();
            mt_pool_guard.parallel_items(top_k, 16, 8, [&](int32_t k0, int32_t k1) {
                for (int32_t k = k0; k < k1; ++k) {
                    if (k + 2 < k1) {
                        dspine_sel_prefetch_row(row_ptrs[k + 2], lm_row_bytes);
                    }
                    float mt_dot = 0.0f;
                    dot_fn(H, &mt_dot, 0, row_ptrs[k], 0, u_q_ptr, 0, 1);
                    st.sel_scores_buf[k] = unary_row[k] + alpha * mt_dot;
                }
            });
        } else {
            if (all_rows_ready) {
                for (int32_t k = 0; k < top_k && k < 3; ++k) {
                    dspine_sel_prefetch_row(st.mt_lm_row_ptrs[k], lm_row_bytes);
                }
            }
            if (use_hybrid_markov) {
                for (int32_t k = 0; k < top_k && k < 3; ++k) {
                    dspine_sel_prefetch_row(next_base + (size_t) st.sel_cands_buf[k] * next_nb1, next_nb1);
                }
            }

            for (int32_t k = 0; k < top_k; ++k) {
                const int32_t local_id = st.mt_local_cands_buf[k];
                const int32_t tok_id   = st.sel_cands_buf[k];

                const uint8_t * lm_row_ptr = nullptr;
                if (lm_host) {
                    if (k + 3 < top_k) {
                        dspine_sel_prefetch_row(st.mt_lm_row_ptrs[k + 3], lm_row_bytes);
                    }
                    lm_row_ptr = st.mt_lm_row_ptrs[k];
                } else if (use_lm_cache && st.mt_lm_row_ptrs[k] != nullptr) {
                    if (k + 3 < top_k && st.mt_lm_row_ptrs[k + 3] != nullptr) {
                        dspine_sel_prefetch_row(st.mt_lm_row_ptrs[k + 3], lm_row_bytes);
                    }
                    lm_row_ptr = st.mt_lm_row_ptrs[k];
                } else {
                    const int64_t t_g0 = prof_mt ? ggml_time_us() : 0;
                    ggml_backend_tensor_get(lm_head_t, st.mt_lm_row_buf.data(), (size_t) local_id * lm_row_bytes, lm_row_bytes);
                    if (prof_mt) {
                        const int64_t dt_g = ggml_time_us() - t_g0;
                        st.mt_lm_get_us      += dt_g;
                        slot_fallback_get_us += dt_g;
                    }
                    lm_row_ptr = st.mt_lm_row_buf.data();
                }

                float mt_dot = 0.0f;
                if (lm_use_vecdot) {
                    lm_tc->vec_dot(H, &mt_dot, 0, lm_row_ptr, 0, u_q_ptr, 0, 1);
                } else {
                    const float * lm_f32 = nullptr;
                    if (lm_head_t->type == GGML_TYPE_F32) {
                        lm_f32 = reinterpret_cast<const float *>(lm_row_ptr);
                    } else {
                        lm_traits->to_float(lm_row_ptr, st.mt_lm_f32_buf.data(), H);
                        lm_f32 = st.mt_lm_f32_buf.data();
                    }
                    mt_dot = dspine_sel_dot_f32(st.mt_u_buf.data(), lm_f32, H);
                }

                float sc = unary_row[k] + alpha * mt_dot;

                if (use_hybrid_markov) {
                    if (k + 3 < top_k) {
                        dspine_sel_prefetch_row(next_base + (size_t) st.sel_cands_buf[k + 3] * next_nb1, next_nb1);
                    }
                    float mk_dot = 0.0f;
#if defined(__aarch64__)
                    if (next_fast_q4_0) {
                        mk_dot = dspine_sel_dot_q4_0_f32(st.sel_cond_buf.data(), next_base + (size_t) tok_id * next_nb1, markov_rank);
                    } else if (next_fast_q8_0) {
                        mk_dot = dspine_sel_dot_q8_0_f32(st.sel_cond_buf.data(), next_base + (size_t) tok_id * next_nb1, markov_rank);
                    } else if (next_fast_iq4_nl) {
                        mk_dot = dspine_sel_dot_iq4_nl_f32(st.sel_cond_buf.data(), next_base + (size_t) tok_id * next_nb1, markov_rank);
                    } else {
                        mk_dot = dspine_sel_dot_f32(st.sel_cond_buf.data(), dspine_dequant_row(next_t, tok_id, st.sel_next_buf), markov_rank);
                    }
#else
                    mk_dot = dspine_sel_dot_f32(st.sel_cond_buf.data(), dspine_dequant_row(next_t, tok_id, st.sel_next_buf), markov_rank);
#endif
                    sc += mk_dot;
                }

                st.sel_scores_buf[k] = sc;
            }
        }

        int32_t best_k = 0;
        for (int32_t k = 1; k < top_k; ++k) {
            if (st.sel_scores_buf[k] > st.sel_scores_buf[best_k] ||
                (st.sel_scores_buf[k] == st.sel_scores_buf[best_k] && unary_row[k] > unary_row[best_k])) {
                best_k = k;
            }
        }
        if (prof_mt) {
            st.mt_lm_dot_us += (ggml_time_us() - t_dot0) - slot_fallback_get_us;
        }

        pred_tok = st.sel_cands_buf[best_k];
        out_tokens[pos] = pred_tok;

        if (out_probs != nullptr) {
            const float max_sc = st.sel_scores_buf[best_k];
            float sum_exp = 0.0f;
            for (int32_t k = 0; k < top_k; ++k) {
                const float diff = st.sel_scores_buf[k] - max_sc;
                if (diff > -80.0f) {
                    sum_exp += std::exp(diff);
                }
            }
            const float p_pos = (sum_exp > 0.0f && std::isfinite(sum_exp)) ? (1.0f / sum_exp) : 1.0f;
            out_probs[pos] = std::min(1.0f, std::max(0.0f, p_pos));
        }
    }
    return true;
}

} // namespace llama_dspine_detail
