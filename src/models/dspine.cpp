#include "models.h"

#include "ggml-cpu.h"
#include "llama-context.h"
#include "llama-ext.h"
#include "llama-impl.h"
#include "llama-kv-cache.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace {

// DFlash2 / DSpine2 depthwise causal sublayer conv (kernel=2, group_size=16).
// Emits ggml_fill + 3D block views and expands `dynamic` first so Hexagon HTP's
// fused DFLASH2_CONV HVX kernel matches both side=0 and side=1 cleanly.
ggml_tensor * build_dspine_conv2(
        llm_graph_context & g,
        ggml_tensor * hidden,
        ggml_tensor * dynamic,
        ggml_tensor * base,
        int side) {
    const auto & hparams = g.hparams;
    const int64_t hidden_size = hidden->ne[0];
    const int64_t block_size  = hidden->ne[1];
    const int64_t kernel_size = hparams.dflash_conv_kernel_size;
    const int64_t group_size  = hparams.dflash_conv_group_size;
    const int64_t n_groups    = hidden_size / group_size;

    GGML_ASSERT(dynamic && base && side >= 0 && side < 2);
    ggml_context * ctx0 = g.ctx0;

    if (!ggml_is_contiguous(hidden)) {
        hidden = ggml_cont_2d(ctx0, hidden, hidden_size, block_size);
    }
    if (!ggml_is_contiguous(dynamic)) {
        dynamic = ggml_cont_2d(ctx0, dynamic, dynamic->ne[0], block_size);
    }

    // Ensure dynamic projection precedes tap-0 ops in topological order so the
    // 10-op sublayer-conv pattern stays contiguous for HTP fusion.
    ggml_build_forward_expand(g.gf, dynamic);

    ggml_tensor * blocks = ggml_reshape_3d(ctx0, hidden, hidden_size, block_size, 1);
    ggml_tensor * coeffs = ggml_reshape_4d(ctx0, dynamic, n_groups, kernel_size, 2, block_size);
    ggml_tensor * result = nullptr;

    for (int64_t tap = 0; tap < kernel_size; ++tap) {
        ggml_tensor * values = hidden;
        if (tap > 0) {
            ggml_tensor * zeros = ggml_fill(ctx0,
                    ggml_new_tensor_3d(ctx0, hidden->type, hidden_size, std::min(tap, block_size), 1), 0.0f);
            if (tap < block_size) {
                ggml_tensor * prev = ggml_view_3d(ctx0, blocks, hidden_size, block_size - tap, 1,
                        blocks->nb[1], blocks->nb[2], 0);
                values = ggml_concat(ctx0, zeros, prev, 1);
            } else {
                values = zeros;
            }
        }
        ggml_tensor * values_3d = ggml_reshape_3d(ctx0, values, group_size, n_groups, block_size);

        ggml_tensor * base_tap = ggml_reshape_3d(ctx0,
                ggml_view_1d(ctx0, base, hidden_size, side * base->nb[2] + tap * base->nb[1]),
                group_size, n_groups, 1);

        ggml_tensor * coeff_tap = ggml_reshape_3d(ctx0,
                ggml_cont(ctx0, ggml_view_2d(ctx0, coeffs, n_groups, block_size,
                        coeffs->nb[3], side * coeffs->nb[2] + tap * coeffs->nb[1])),
                1, n_groups, block_size);

        ggml_tensor * term = ggml_add(ctx0,
                ggml_mul(ctx0, values_3d, base_tap),
                ggml_mul(ctx0, values_3d, coeff_tap));
        result = result ? ggml_add(ctx0, result, term) : term;
    }

    return ggml_reshape_2d(ctx0, result, hidden_size, block_size);
}

ggml_tensor * build_rms_norm_w(
        ggml_context * ctx0,
        ggml_tensor  * x,
        ggml_tensor  * w,
        float          eps) {
    return ggml_mul(ctx0, ggml_rms_norm(ctx0, x, eps), w);
}

int32_t resolve_dspine_gdn_lid0(const std::vector<int32_t> & gdn_target_layers) {
    for (int32_t lid : gdn_target_layers) {
        if (lid >= 0) {
            return lid;
        }
    }
    return 34;
}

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
#endif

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
        float                   * out_probs) {
    const ggml_tensor * prev_t  = model.dflash_selector_prev;
    const ggml_tensor * next_t  = model.dflash_selector_next;
    const ggml_tensor * decay_t = model.dflash_selector_decay;
    if (n_prop <= 0 || n_walk <= 0 || n_walk > n_prop || top_k <= 0 || rank <= 0) {
        return false;
    }
    if (st.sel_cand.size() < (size_t) n_prop * (size_t) top_k ||
        st.sel_unary.size() < (size_t) n_prop * (size_t) top_k ||
        st.sel_gate.size() < (size_t) n_prop * (size_t) rank) {
        return false;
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
    const bool prev_fast_q4_0 = (prev_t->type == GGML_TYPE_Q4_0) && ((rank & 31) == 0);
    const bool prev_fast_q8_0 = (prev_t->type == GGML_TYPE_Q8_0) && ((rank & 31) == 0);
    const bool next_fast_q4_0 = (next_t->type == GGML_TYPE_Q4_0) && ((rank & 31) == 0);
    const bool next_fast_q8_0 = (next_t->type == GGML_TYPE_Q8_0) && ((rank & 31) == 0);
#endif

    int32_t pred_tok = anc_tok;
    for (int32_t pos = 0; pos < n_walk; ++pos) {
        if (pred_tok < 0 || pred_tok >= prev_t->ne[1]) {
            return false;
        }
        const int32_t * cand_row  = st.sel_cand .data() + (size_t) pos * (size_t) top_k;
        const float   * unary_row = st.sel_unary.data() + (size_t) pos * (size_t) top_k;
        const float   * gate_row  = st.sel_gate .data() + (size_t) pos * (size_t) rank;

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

void ensure_dspine_env_loaded(llama_dspine_step_state & st) {
    if (st.env_cfg.loaded) {
        return;
    }
    st.env_cfg.loaded = true;
    auto parse_opt_int = [](const char * name, int32_t fallback) -> int32_t {
        const char * s = std::getenv(name);
        if (!s || !*s) {
            return fallback;
        }
        char * end = nullptr;
        const long v = std::strtol(s, &end, 10);
        return (end != s && *end == '\0') ? (int32_t) v : fallback;
    };
    st.env_cfg.tail_steps_ovr  = parse_opt_int("LLAMA_DSPINE_TAIL_STEPS",  -1);
    st.env_cfg.topk_cand_ovr   = parse_opt_int("LLAMA_DSPINE_TOPK_CAND",    0);
    st.env_cfg.no_bridge_ovr   = parse_opt_int("LLAMA_DSPINE_NO_BRIDGE",    0) != 0;
    st.env_cfg.no_selector_ovr = parse_opt_int("LLAMA_DSPINE_NO_SELECTOR",  0) != 0;
    st.env_cfg.sel_topk_ovr    = parse_opt_int("LLAMA_DSPINE_SEL_TOPK",     0);
    st.env_cfg.qsa_fa_ovr      = parse_opt_int("LLAMA_DSPINE_QSA_FA",      -1);
    st.env_cfg.qsa_bucket      = parse_opt_int("LLAMA_DSPINE_QSA_BUCKET",   1) != 0;
    st.env_cfg.profile_sel     = parse_opt_int("LLAMA_DSPINE_PROFILE_SEL",  0) != 0;

    if (const char * env_e = std::getenv("LLAMA_DSPINE_EMB_ON_DEV")) {
        if (std::strcmp(env_e, "0") == 0 || std::strcmp(env_e, "off") == 0) {
            st.env_cfg.emb_on_dev = false;
        }
    }
    if (const char * env_ct = std::getenv("LLAMA_DSPINE_CORE_TYPE")) {
        if (std::strcmp(env_ct, "off") == 0 || std::strcmp(env_ct, "0") == 0) {
            st.env_cfg.core_cache_off = true;
        } else if (std::strcmp(env_ct, "f16") == 0 || std::strcmp(env_ct, "F16") == 0) {
            st.env_cfg.core_type_ovr = GGML_TYPE_F16;
        } else if (std::strcmp(env_ct, "q8_0") == 0 || std::strcmp(env_ct, "Q8_0") == 0) {
            st.env_cfg.core_type_ovr = GGML_TYPE_Q8_0;
        } else if (std::strcmp(env_ct, "q4_0") == 0 || std::strcmp(env_ct, "Q4_0") == 0) {
            st.env_cfg.core_type_ovr = GGML_TYPE_Q4_0;
        }
    }
}

// Graph input carrier for one DSpine2 draft step (single sequence, B = num_proposals = 7)
class llm_graph_input_dspine : public llm_graph_input_i {
public:
    llm_graph_input_dspine(
            const llama_dspine_step_state * state,
            int64_t n_layer,
            int64_t n_embd,
            int64_t n_prop,
            int64_t qsa_n_kv,
            int64_t qsp_nh,
            int64_t tail_nh,
            bool    use_ext_clsm,
            bool    has_gdn_state,
            bool    use_host_embd)
        : state(state),
          n_layer(n_layer),
          n_embd(n_embd),
          n_prop(n_prop),
          qsa_n_kv(qsa_n_kv),
          qsp_nh(qsp_nh),
          tail_nh(tail_nh),
          use_ext_clsm(use_ext_clsm),
          has_gdn_state(has_gdn_state),
          use_host_embd(use_host_embd) {}

    void set_input(const llama_ubatch * ubatch) override {
        GGML_UNUSED(ubatch);
        GGML_ASSERT(state != nullptr && state->active);

        if (t_anc_tok != nullptr) {
            const int32_t anc_tok = state->anc_tok;
            ggml_backend_tensor_set(t_anc_tok, &anc_tok, 0, sizeof(int32_t));
        }
        if (t_raw_e_a != nullptr) {
            GGML_ASSERT(state->anc_embd_host.size() == (size_t) n_embd);
            ggml_backend_tensor_set(t_raw_e_a, state->anc_embd_host.data(), 0, (size_t) n_embd * sizeof(float));
        }

        std::vector<int32_t> pos(n_prop);
        for (int64_t s = 0; s < n_prop; ++s) {
            pos[s] = state->anc_pos + (int32_t) s;
        }
        ggml_backend_tensor_set(t_pos, pos.data(), 0, sizeof(int32_t) * n_prop);

        const float vp = state->valid_prev ? 1.0f : 0.0f;
        ggml_backend_tensor_set(t_valid_prev, &vp, 0, sizeof(float));

        const size_t h_bytes = (size_t) n_embd * sizeof(float);
        if (state->valid_prev && state->h_prev.size() == (size_t) n_embd) {
            ggml_backend_tensor_set(t_h_prev, state->h_prev.data(), 0, h_bytes);
        } else {
            std::vector<float> z(n_embd, 0.0f);
            ggml_backend_tensor_set(t_h_prev, z.data(), 0, h_bytes);
        }

        if (state->valid_prev && state->aux_prev.size() == (size_t) (5 * n_embd)) {
            ggml_backend_tensor_set(t_aux_prev, state->aux_prev.data(), 0, 5 * h_bytes);
        } else {
            std::vector<float> z(5 * n_embd, 0.0f);
            ggml_backend_tensor_set(t_aux_prev, z.data(), 0, 5 * h_bytes);
        }

        // Pre-mask 3-token GDN boundary activations on host so invalid boundary slots are exact 0.
        auto upload_bnd = [&](ggml_tensor * dst, const std::vector<float> & src) {
            if (!dst) {
                return;
            }
            std::vector<float> buf(3 * n_embd, 0.0f);
            if (src.size() == (size_t) (3 * n_embd)) {
                for (int t = 0; t < 3; ++t) {
                    if (state->gdn_bnd_valid[t]) {
                        std::memcpy(buf.data() + (size_t) t * n_embd,
                                    src.data() + (size_t) t * n_embd, h_bytes);
                    }
                }
            }
            ggml_backend_tensor_set(dst, buf.data(), 0, 3 * h_bytes);
        };
        upload_bnd(t_gdn_bnd_34, state->gdn_bnd_34);
        upload_bnd(t_gdn_bnd_38, state->gdn_bnd_38);

        // QSA attention mask: [qsa_n_kv + n_prop, n_prop]
        // Active prefix [0..n_valid-1] visible (0.0f); padded bucket tail [n_valid..qsa_n_kv-1] masked (-inf);
        // in-block j <= i visible (0.0f), j > i masked (-inf).
        {
            const int64_t n_valid = std::min<int64_t>(state->qsa_n_kv, qsa_n_kv);
            const int64_t n_tot   = qsa_n_kv + n_prop;
            std::vector<float> mask(n_tot * n_prop, 0.0f);
            for (int64_t i = 0; i < n_prop; ++i) {
                for (int64_t j = n_valid; j < qsa_n_kv; ++j) {
                    mask[i * n_tot + j] = -INFINITY;
                }
                for (int64_t j = i + 1; j < n_prop; ++j) {
                    mask[i * n_tot + (qsa_n_kv + j)] = -INFINITY;
                }
            }
            if (t_qsa_mask) {
                ggml_backend_tensor_set(t_qsa_mask, mask.data(), 0, mask.size() * sizeof(float));
            }
            if (t_qsa_mask_f16) {
                std::vector<ggml_fp16_t> mask_f16(mask.size());
                for (size_t idx = 0; idx < mask.size(); ++idx) {
                    mask_f16[idx] = ggml_fp32_to_fp16(mask[idx]);
                }
                ggml_backend_tensor_set(t_qsa_mask_f16, mask_f16.data(), 0, mask_f16.size() * sizeof(ggml_fp16_t));
            }
        }

        // QSP-Bridge 8-head causal ALiBi mask: [n_prop, n_prop, qsp_nh]
        if (t_qsp_alibi) {
            std::vector<float> alibi(n_prop * n_prop * qsp_nh, 0.0f);
            for (int64_t h = 0; h < qsp_nh; ++h) {
                const float slope = -0.25f * std::pow(2.0f, (float) h / (float) std::max<int64_t>(1, qsp_nh - 1));
                for (int64_t i = 0; i < n_prop; ++i) {
                    for (int64_t j = 0; j < n_prop; ++j) {
                        const float v = (j <= i) ? (slope * (float) (i - j)) : -INFINITY;
                        alibi[(h * n_prop + i) * n_prop + j] = v;
                    }
                }
            }
            ggml_backend_tensor_set(t_qsp_alibi, alibi.data(), 0, alibi.size() * sizeof(float));
        }

        // CausalTailCorrector 16-head ALiBi bias: [n_prop, n_prop, tail_nh]
        if (t_tail_alibi) {
            std::vector<float> alibi(n_prop * n_prop * tail_nh, 0.0f);
            for (int64_t h = 0; h < tail_nh; ++h) {
                const float slope = -0.25f * std::pow(2.0f, (float) h / (float) std::max<int64_t>(1, tail_nh - 1));
                for (int64_t i = 0; i < n_prop; ++i) {
                    for (int64_t j = 0; j < n_prop; ++j) {
                        alibi[(h * n_prop + i) * n_prop + j] = (j <= i) ? (slope * (float) (i - j)) : 0.0f;
                    }
                }
            }
            ggml_backend_tensor_set(t_tail_alibi, alibi.data(), 0, alibi.size() * sizeof(float));
        }

        if (use_ext_clsm) {
            if (qsa_n_kv > 0) {
                const size_t kv_bytes = (size_t) qsa_n_kv * 2 * 256 * sizeof(float);
                for (int li = 0; li < n_layer; ++li) {
                    GGML_ASSERT(state->qsa_k_ext[li] != nullptr && state->qsa_v_ext[li] != nullptr);
                    ggml_backend_tensor_set(t_qsa_k_ext[li], state->qsa_k_ext[li], 0, kv_bytes);
                    ggml_backend_tensor_set(t_qsa_v_ext[li], state->qsa_v_ext[li], 0, kv_bytes);
                }
            }
            if (has_gdn_state) {
                const size_t s_bytes = (size_t) 128 * 128 * 32 * sizeof(float);
                for (int gi = 0; gi < 2; ++gi) {
                    if (t_gdn_s_ext[gi] != nullptr) {
                        if (state->gdn_s_ext[gi] != nullptr && state->valid_prev) {
                            ggml_backend_tensor_set(t_gdn_s_ext[gi], state->gdn_s_ext[gi], 0, s_bytes);
                        } else {
                            std::vector<float> z(128 * 128 * 32, 0.0f);
                            ggml_backend_tensor_set(t_gdn_s_ext[gi], z.data(), 0, s_bytes);
                        }
                    }
                }
            }
        } else if (qsa_n_kv > 0) {
            const int64_t n_valid = std::min<int64_t>(state->qsa_n_kv, qsa_n_kv);
            std::vector<int32_t> cells(qsa_n_kv, 0);
            for (int li = 0; li < n_layer; ++li) {
                if (t_qsa_cells[li] != nullptr) {
                    GGML_ASSERT((int64_t) state->qsa_sel_slots[li].size() >= n_valid);
                    const int32_t pad_cell = (n_valid > 0) ? state->qsa_sel_slots[li][0] : 0;
                    if (n_valid > 0) {
                        std::memcpy(cells.data(), state->qsa_sel_slots[li].data(), (size_t) n_valid * sizeof(int32_t));
                    }
                    for (int64_t j = n_valid; j < qsa_n_kv; ++j) {
                        cells[j] = pad_cell;
                    }
                    ggml_backend_tensor_set(t_qsa_cells[li], cells.data(),
                                            0, (size_t) qsa_n_kv * sizeof(int32_t));
                }
            }
        }

        if (t_gdn_rows != nullptr) {
            // 64 chunked rows of 8192 elems (= 128*128*32 = 524,288 elems/plane): 64x fewer
            // GET_ROWS dispatches than 4096x128 while saturating all 8 HVX threads cleanly.
            static constexpr int32_t k_gdn_chunk_rows = 64;
            const int32_t raw_cell = std::max<int32_t>(0, state->gdn_cell);
            const int32_t slot     = state->gdn_from_snap ? std::max<int32_t>(0, raw_cell - 1) : raw_cell;
            const int32_t base     = slot * k_gdn_chunk_rows;
            int32_t rows[k_gdn_chunk_rows];
            for (int32_t r = 0; r < k_gdn_chunk_rows; ++r) {
                rows[r] = base + r;
            }
            ggml_backend_tensor_set(t_gdn_rows, rows, 0, sizeof(rows));
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        return params.dspine_active &&
               params.dspine_qsa_n_kv      == qsa_n_kv &&
               params.dspine_use_ext_clsm  == use_ext_clsm &&
               params.dspine_has_gdn_state == has_gdn_state &&
               params.dspine_use_host_embd == use_host_embd;
    }

    const llama_dspine_step_state * state;
    const int64_t n_layer;
    const int64_t n_embd;
    const int64_t n_prop;
    const int64_t qsa_n_kv;
    const int64_t qsp_nh;
    const int64_t tail_nh;
    const bool    use_ext_clsm;
    const bool    has_gdn_state;
    const bool    use_host_embd;

    ggml_tensor * t_anc_tok    = nullptr; // I32 [1] (when !use_host_embd)
    ggml_tensor * t_raw_e_a    = nullptr; // F32 [n_embd, 1] (when use_host_embd)
    ggml_tensor * t_pos        = nullptr; // I32 [n_prop]
    ggml_tensor * t_valid_prev = nullptr; // F32 [1]
    ggml_tensor * t_h_prev     = nullptr; // F32 [n_embd, 1]
    ggml_tensor * t_aux_prev   = nullptr; // F32 [n_embd, 5]
    ggml_tensor * t_gdn_bnd_34 = nullptr; // F32 [n_embd, 3]
    ggml_tensor * t_gdn_bnd_38 = nullptr; // F32 [n_embd, 3]
    ggml_tensor * t_qsa_mask     = nullptr; // F32 [qsa_n_kv + n_prop, n_prop]
    ggml_tensor * t_qsa_mask_f16 = nullptr; // F16 [qsa_n_kv + n_prop, n_prop] (for FLASH_ATTN_EXT)
    ggml_tensor * t_qsp_alibi  = nullptr; // F32 [n_prop, n_prop, qsp_nh]
    ggml_tensor * t_tail_alibi = nullptr; // F32 [n_prop, n_prop, tail_nh]

    std::array<ggml_tensor *, 5> t_qsa_cells = {}; // I32 [qsa_n_kv]
    std::array<ggml_tensor *, 5> t_qsa_k_ext = {}; // F32 [256, 2, qsa_n_kv]
    std::array<ggml_tensor *, 5> t_qsa_v_ext = {}; // F32 [256, 2, qsa_n_kv]
    std::array<ggml_tensor *, 2> t_gdn_s_ext = {}; // F32 [128, 128, 32, 1]
    ggml_tensor *                t_gdn_rows  = nullptr; // I32 [64] chunked GDN state row indices (when n_rs > 1)
};

} // namespace

void llama_model_dspine::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);

    ml.get_key(LLM_KV_DFLASH_BLOCK_SIZE,       hparams.dflash_block_size,       false);
    ml.get_key(LLM_KV_DFLASH_CONV_KERNEL_SIZE, hparams.dflash_conv_kernel_size, false);
    ml.get_key(LLM_KV_DFLASH_CONV_GROUP_SIZE,  hparams.dflash_conv_group_size,  false);
    ml.get_key(LLM_KV_DFLASH_SELECTOR_RANK,    hparams.dflash_selector_rank,    false);
    if (!ml.get_key(LLM_KV_DSPINE_SELECTOR_TOP_K, hparams.dflash_selector_top_k, false)) {
        ml.get_key(LLM_KV_DFLASH_SELECTOR_TOP_K,  hparams.dflash_selector_top_k, false);
    }

    if (hparams.dflash_block_size == 0) {
        hparams.dflash_block_size = 8;
    }
    if (hparams.dflash_conv_kernel_size == 0) {
        hparams.dflash_conv_kernel_size = 2;
    }
    if (hparams.dflash_conv_group_size == 0) {
        hparams.dflash_conv_group_size = 16;
    }

    hparams.dspine_bridge_hops = UINT32_MAX;
    hparams.dspine_tail_steps  = UINT32_MAX;
    ml.get_key(LLM_KV_DSPINE_BRIDGE_HOPS,            hparams.dspine_bridge_hops,            false);
    ml.get_key(LLM_KV_DSPINE_TAIL_STEPS,             hparams.dspine_tail_steps,             false);
    ml.get_key(LLM_KV_DSPINE_AUX_FUSION_RANK,        hparams.dspine_aux_fusion_rank,        false);
    ml.get_key(LLM_KV_DSPINE_CTX_SLOT_RANK,          hparams.dspine_ctx_slot_rank,          false);
    ml.get_key(LLM_KV_DSPINE_QSP_CORE_K,             hparams.dspine_qsp_core_k,             false);
    ml.get_key(LLM_KV_DSPINE_QSP_NUM_CLUSTERS,       hparams.dspine_qsp_num_clusters,       false);
    ml.get_key(LLM_KV_DSPINE_QSP_CLUSTER_CAP,        hparams.dspine_qsp_cluster_cap,        false);
    ml.get_key(LLM_KV_DSPINE_QSP_TOP_CLUSTERS,       hparams.dspine_qsp_top_clusters,       false);
    ml.get_key(LLM_KV_DSPINE_QSP_TRANSLATOR_RANK,    hparams.dspine_qsp_translator_rank,    false);
    ml.get_key(LLM_KV_DSPINE_QSP_SPINE_DIM,          hparams.dspine_qsp_spine_dim,          false);
    ml.get_key(LLM_KV_DSPINE_QSP_NUM_HEADS,          hparams.dspine_qsp_num_heads,          false);
    ml.get_key(LLM_KV_DSPINE_TAIL_INTERMEDIATE_SIZE, hparams.dspine_tail_intermediate_size, false);
    ml.get_key(LLM_KV_DSPINE_TAIL_NUM_HEADS,         hparams.dspine_tail_num_heads,         false);
    ml.get_key(LLM_KV_DSPINE_PASS1_TOPK_CAND,        hparams.dspine_pass1_topk_cand,        false);
    ml.get_key(LLM_KV_DSPINE_K_SEL,                  hparams.dspine_k_sel,                  false);
    ml.get_key(LLM_KV_DSPINE_W_LOC,                  hparams.dspine_w_loc,                  false);

    if (!ml.get_arr(LLM_KV_TARGET_LAYERS, target_layer_ids, false)) {
        throw std::runtime_error("DSpine2 model requires 'dspine.target_layers' in GGUF metadata");
    }
    if (!ml.get_arr(LLM_KV_DSPINE_QSA_TARGET_LAYERS, dspine.qsa_target_layers, false)) {
        throw std::runtime_error("DSpine2 model requires 'dspine.qsa_target_layers' in GGUF metadata");
    }
    if (!ml.get_arr(LLM_KV_DSPINE_GDN_TARGET_LAYERS, dspine.gdn_target_layers, false)) {
        dspine.gdn_target_layers.assign(hparams.n_layer, -1);
    }
    if (!ml.get_arr(LLM_KV_DSPINE_GDN_MODES, dspine.gdn_modes, false)) {
        dspine.gdn_modes.assign(hparams.n_layer, 0);
    }

    if (dspine.qsa_target_layers.size() != hparams.n_layer ||
        dspine.gdn_target_layers.size() != hparams.n_layer ||
        dspine.gdn_modes.size()         != hparams.n_layer) {
        throw std::runtime_error("DSpine2 per-layer target maps must match block_count");
    }

    if (hparams.n_layer == 0 || hparams.n_layer > 5) {
        throw std::runtime_error("DSpine2 / CLSM-DFlash supports 1..5 layers");
    }

    LLAMA_LOG_INFO("%s: DSpine2/CLSM-DFlash block_size = %u (proposals = %u), n_layer = %u, k_sel = %u, w_loc = %u, sel_rank = %u, sel_topk = %u\n",
            __func__, hparams.dflash_block_size, hparams.dflash_block_size - 1,
            hparams.n_layer, hparams.dspine_k_sel, hparams.dspine_w_loc,
            hparams.dflash_selector_rank, hparams.dflash_selector_top_k);

    type = LLM_TYPE_UNKNOWN;
}

void llama_model_dspine::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t n_aux        = (int64_t) target_layer_ids.size();
    const int64_t n_proposals  = (int64_t) hparams.dflash_block_size - 1;
    const int64_t n_tail_slots = n_proposals - 1;
    const int64_t aux_rank     = (int64_t) hparams.dspine_aux_fusion_rank;
    const int64_t slot_rank    = (int64_t) hparams.dspine_ctx_slot_rank;
    const int64_t core_k       = (int64_t) hparams.dspine_qsp_core_k;
    const int64_t n_clusters   = (int64_t) hparams.dspine_qsp_num_clusters;
    const int64_t cluster_cap  = (int64_t) hparams.dspine_qsp_cluster_cap;
    const int64_t trans_rank   = (int64_t) hparams.dspine_qsp_translator_rank;
    const int64_t spine_dim    = (int64_t) hparams.dspine_qsp_spine_dim;
    const int64_t tail_ff      = (int64_t) hparams.dspine_tail_intermediate_size;
    const int64_t conv_kernel  = (int64_t) hparams.dflash_conv_kernel_size;
    const int64_t conv_groups  = n_embd / (int64_t) hparams.dflash_conv_group_size;
    const int64_t conv_proj_d  = 2 * conv_kernel * conv_groups;

    // Resolve bridge hops and tail steps before create_tensor() so llama_model_base::create_tensor()
    // can place dspine_shortlist.ids on host CPU when tail_steps == 0 (zero-overhead CLSM-DFlash path).
    const int64_t n_hops = (hparams.dspine_bridge_hops != UINT32_MAX)
            ? (int64_t) hparams.dspine_bridge_hops
            : (ml.get_tensor_meta("bridge_core_ids") != nullptr ? (n_layer - 1) : 0);
    const int64_t tail_steps = (hparams.dspine_tail_steps != UINT32_MAX)
            ? (int64_t) hparams.dspine_tail_steps
            : (ml.get_tensor_meta("tail_h_norm.weight") != nullptr ? n_proposals : 0);
    hparams.dspine_bridge_hops = (uint32_t) std::max<int64_t>(0, n_hops);
    hparams.dspine_tail_steps  = (uint32_t) std::max<int64_t>(0, tail_steps);

    // Optional dedicated / shortlist Pass-1 LM head (shares target lm_head when absent)
    const struct ggml_tensor * sl_meta = ml.get_tensor_meta("dspine_shortlist.ids");
    if (sl_meta != nullptr) {
        if (sl_meta->type != GGML_TYPE_I32 || sl_meta->ne[0] <= 0 || sl_meta->ne[0] > n_vocab) {
            throw std::runtime_error("DSpine2 dspine_shortlist.ids must be 1D I32 with 1 <= ne[0] <= n_vocab");
        }
        const int64_t n_sl = sl_meta->ne[0];
        dspine.shortlist_ids = create_tensor(tn(LLM_TENSOR_DSPINE_SHORTLIST_IDS, "ids"), { n_sl }, 0);
        output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_sl }, 0);
        LLAMA_LOG_INFO("%s: DSpine2/CLSM-DFlash shortlist Pass-1 head: %lld / %lld vocab\n", __func__,
                (long long) n_sl, (long long) n_vocab);
    } else if (ml.get_tensor_meta("output.weight") != nullptr) {
        output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab }, 0);
    }

    // Optional DFlash2 rank-R Markov Selector (codebooks stay on host CPU; hidden_proj on draft device)
    const struct ggml_tensor * sel_meta = ml.get_tensor_meta("selector_hidden.weight");
    if (sel_meta != nullptr) {
        if (hparams.dflash_selector_rank == 0) {
            hparams.dflash_selector_rank = (uint32_t) sel_meta->ne[1];
        }
        if (hparams.dflash_selector_top_k == 0) {
            hparams.dflash_selector_top_k = 16;
        }
        const int64_t sel_rank = (int64_t) hparams.dflash_selector_rank;
        dflash_selector_prev   = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_PREV,   "weight"), { sel_rank, n_vocab }, 0);
        dflash_selector_next   = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_NEXT,   "weight"), { sel_rank, n_vocab }, 0);
        dflash_selector_hidden = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_HIDDEN, "weight"), { n_embd, sel_rank }, 0);
        if (ml.get_tensor_meta("selector_decay_logit") != nullptr) {
            dflash_selector_decay = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_DECAY), { sel_rank }, 0);
        }
        LLAMA_LOG_INFO("%s: CLSM-DFlash Markov Selector loaded: rank = %u, top_k = %u, prefix_recurrent = %s\n",
                __func__, hparams.dflash_selector_rank, hparams.dflash_selector_top_k,
                dflash_selector_decay != nullptr ? "on" : "off");
    }

    // Entry & 5-layer target context conditioning
    dspine.aux_fusion_norm = create_tensor(tn(LLM_TENSOR_DSPINE_AUX_FUSION_NORM, "weight"), { n_embd, n_aux }, 0);
    dspine.aux_fusion_down = create_tensor(tn(LLM_TENSOR_DSPINE_AUX_FUSION_DOWN, "weight"), { n_embd * n_aux, aux_rank }, 0);
    dspine.aux_fusion_up   = create_tensor(tn(LLM_TENSOR_DSPINE_AUX_FUSION_UP,   "weight"), { aux_rank, n_embd }, 0);

    dspine.mtp_slot0_enorm   = create_tensor(tn(LLM_TENSOR_DSPINE_MTP_SLOT0_ENORM,   "weight"), { n_embd }, 0);
    dspine.mtp_slot0_hnorm   = create_tensor(tn(LLM_TENSOR_DSPINE_MTP_SLOT0_HNORM,   "weight"), { n_embd }, 0);
    dspine.mtp_slot0_eh_proj = create_tensor(tn(LLM_TENSOR_DSPINE_MTP_SLOT0_EH_PROJ, "weight"), { 2 * n_embd, n_embd }, 0);
    dspine.mtp_slot0_gate    = create_tensor(tn(LLM_TENSOR_DSPINE_MTP_SLOT0_GATE),              { n_embd }, 0);

    dspine.slot_init_enorm = create_tensor(tn(LLM_TENSOR_DSPINE_SLOT_INIT_ENORM, "weight"), { n_embd }, 0);
    dspine.slot_init_hnorm = create_tensor(tn(LLM_TENSOR_DSPINE_SLOT_INIT_HNORM, "weight"), { n_embd }, 0);
    dspine.slot_init_down  = create_tensor(tn(LLM_TENSOR_DSPINE_SLOT_INIT_DOWN,  "weight"), { 2 * n_embd, n_tail_slots * slot_rank }, 0);
    dspine.slot_init_up    = create_tensor(tn(LLM_TENSOR_DSPINE_SLOT_INIT_UP,    "weight"), { slot_rank, n_embd, n_tail_slots }, 0);
    dspine.slot_init_embed = create_tensor(tn(LLM_TENSOR_DSPINE_SLOT_INIT_EMBED),           { n_embd, n_tail_slots }, 0);

    fc                          = create_tensor(tn(LLM_TENSOR_FC,              "weight"), { (n_aux + 1) * n_embd, n_embd }, 0);
    output_norm_enc             = create_tensor(tn(LLM_TENSOR_ENC_OUTPUT_NORM, "weight"), { n_embd }, 0);
    dspine.layer_fusion_weights = create_tensor(tn(LLM_TENSOR_DSPINE_LAYER_FUSION_WEIGHTS), { n_aux + 1, n_layer }, 0);
    output_norm                 = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,     "weight"), { n_embd }, 0);

    // Per-layer decoder & CLSM reader weights
    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];
        auto & dl    = layer.dspine;

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), { n_embd }, 0);
        layer.ffn_norm  = create_tensor(tn(LLM_TENSOR_FFN_NORM,  "weight", i), { n_embd }, 0);

        dl.ctx_inject_proj = create_tensor(tn(LLM_TENSOR_DSPINE_CTX_INJECT_PROJ, "weight", i), { n_embd, n_embd }, 0);
        dl.ctx_inject_gate = create_tensor(tn(LLM_TENSOR_DSPINE_CTX_INJECT_GATE, i),           { n_embd }, 0);

        layer.dflash_attn_conv_base = create_tensor(tn(LLM_TENSOR_DFLASH_ATTN_CONV_BASE, i),           { n_embd, conv_kernel, 2 }, 0);
        layer.dflash_attn_conv_proj = create_tensor(tn(LLM_TENSOR_DFLASH_ATTN_CONV_PROJ, "weight", i), { n_embd, conv_proj_d }, 0);
        layer.dflash_ffn_conv_base  = create_tensor(tn(LLM_TENSOR_DFLASH_FFN_CONV_BASE,  i),           { n_embd, conv_kernel, 2 }, 0);
        layer.dflash_ffn_conv_proj  = create_tensor(tn(LLM_TENSOR_DFLASH_FFN_CONV_PROJ,  "weight", i), { n_embd, conv_proj_d }, 0);

        layer.wq          = create_tensor(tn(LLM_TENSOR_ATTN_Q,      "weight", i), { n_embd, n_embd_head_k * n_head * 2 }, 0);
        layer.wk          = create_tensor(tn(LLM_TENSOR_ATTN_K,      "weight", i), { n_embd, n_embd_k_gqa }, 0);
        layer.wv          = create_tensor(tn(LLM_TENSOR_ATTN_V,      "weight", i), { n_embd, n_embd_v_gqa }, 0);
        layer.wo          = create_tensor(tn(LLM_TENSOR_ATTN_OUT,    "weight", i), { n_embd_head_k * n_head, n_embd }, 0);
        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), { n_embd_head_k }, 0);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), { n_embd_head_k }, 0);
        layer.attn_sinks  = create_tensor(tn(LLM_TENSOR_ATTN_SINKS,  "weight", i), { n_head }, 0);

        dl.qsa_q_scale     = create_tensor(tn(LLM_TENSOR_DSPINE_QSA_Q_SCALE, i),               { n_embd_head_k, n_head }, 0);
        dl.qsa_oadapt_down = create_tensor(tn(LLM_TENSOR_DSPINE_QSA_OADAPT_DOWN, "weight", i), { n_embd, 256 }, 0);
        dl.qsa_oadapt_up   = create_tensor(tn(LLM_TENSOR_DSPINE_QSA_OADAPT_UP,   "weight", i), { 256, n_embd }, 0);

        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), { n_embd, n_ff }, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), { n_embd, n_ff }, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), { n_ff, n_embd }, 0);

        const int32_t gmode = dspine.gdn_modes[i];
        if (gmode > 0) {
            constexpr int64_t gdn_k_dim   = 16 * 128;
            constexpr int64_t gdn_v_dim   = 32 * 128;
            constexpr int64_t gdn_v_heads = 32;
            constexpr int64_t gdn_hd      = 128;
            constexpr int64_t gdn_conv_k  = 4;
            constexpr int64_t clsm_rank   = 128;

            dl.gdn_q_proj    = create_tensor(tn(LLM_TENSOR_DSPINE_GDN_Q_PROJ,    "weight", i), { n_embd, gdn_k_dim }, 0);
            dl.gdn_conv_q    = create_tensor(tn(LLM_TENSOR_DSPINE_GDN_CONV_Q,    i),           { gdn_conv_k, gdn_k_dim }, 0);
            dl.gdn_in_proj_z = create_tensor(tn(LLM_TENSOR_DSPINE_GDN_IN_PROJ_Z, "weight", i), { n_embd, gdn_v_dim }, 0);
            dl.gdn_norm      = create_tensor(tn(LLM_TENSOR_DSPINE_GDN_NORM,      "weight", i), { gdn_hd }, 0);
            dl.gdn_out_proj  = create_tensor(tn(LLM_TENSOR_DSPINE_GDN_OUT_PROJ,  "weight", i), { gdn_v_dim, n_embd }, 0);

            if (gmode == 2) {
                dl.gdn_kv_proj   = create_tensor(tn(LLM_TENSOR_DSPINE_GDN_KV_PROJ,   "weight", i), { n_embd, gdn_k_dim + gdn_v_dim }, 0);
                dl.gdn_conv_kv   = create_tensor(tn(LLM_TENSOR_DSPINE_GDN_CONV_KV,   i),           { gdn_conv_k, gdn_k_dim + gdn_v_dim }, 0);
                dl.gdn_in_proj_a = create_tensor(tn(LLM_TENSOR_DSPINE_GDN_IN_PROJ_A, "weight", i), { n_embd, gdn_v_heads }, 0);
                dl.gdn_in_proj_b = create_tensor(tn(LLM_TENSOR_DSPINE_GDN_IN_PROJ_B, "weight", i), { n_embd, gdn_v_heads }, 0);
                dl.gdn_dt_bias   = create_tensor(tn(LLM_TENSOR_DSPINE_GDN_DT_BIAS,   i),           { gdn_v_heads }, 0);
                dl.gdn_a         = create_tensor(tn(LLM_TENSOR_DSPINE_GDN_A,         i),           { gdn_v_heads }, 0);
            }

            dl.clsm_base_scale = create_tensor(tn(LLM_TENSOR_DSPINE_CLSM_BASE_SCALE, i),           { n_embd }, 0);
            dl.clsm_h_down     = create_tensor(tn(LLM_TENSOR_DSPINE_CLSM_H_DOWN,     "weight", i), { n_embd, clsm_rank }, 0);
            dl.clsm_s_down     = create_tensor(tn(LLM_TENSOR_DSPINE_CLSM_S_DOWN,     "weight", i), { 2 * n_head, clsm_rank }, 0);
            dl.clsm_s_down_b   = create_tensor(tn(LLM_TENSOR_DSPINE_CLSM_S_DOWN,     "bias",   i), { clsm_rank }, 0);
            dl.clsm_gate_up    = create_tensor(tn(LLM_TENSOR_DSPINE_CLSM_GATE_UP,    "weight", i), { clsm_rank, n_embd }, 0);
        }

        if (i < n_hops) {
            dl.bridge_read_norm  = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_READ_NORM,  "weight", i), { n_embd }, 0);
            dl.bridge_read_gate  = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_READ_GATE,  "weight", i), { n_embd, trans_rank }, 0);
            dl.bridge_read_down  = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_READ_DOWN,  "weight", i), { n_embd, trans_rank }, 0);
            dl.bridge_read_up    = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_READ_UP,    "weight", i), { trans_rank, n_embd }, 0);
            dl.bridge_router     = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_ROUTER,     "weight", i), { n_embd, n_clusters }, 0);
            dl.bridge_emb_norm   = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_EMB_NORM,   "weight", i), { n_embd }, 0);
            dl.bridge_state_norm = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_STATE_NORM, "weight", i), { n_embd }, 0);
            dl.bridge_ctx_mod    = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_CTX_MOD,    "weight", i), { n_embd, spine_dim }, 0);
            dl.bridge_steer_e    = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_STEER_E,    "weight", i), { n_embd, spine_dim }, 0);
            dl.bridge_steer_out  = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_STEER_OUT,  "weight", i), { 2 * spine_dim, n_embd }, 0);
            dl.bridge_write_proj = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_WRITE_PROJ, "weight", i), { spine_dim, n_embd }, 0);
        }
    }

    if (n_hops > 0) {
        dspine.bridge_core_ids       = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_CORE_IDS),       { core_k }, 0);
        dspine.bridge_cluster_toks   = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_CLUSTER_TOKS),   { cluster_cap, n_clusters }, 0);
        dspine.bridge_cluster_mask   = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_CLUSTER_MASK),   { cluster_cap, n_clusters }, 0);
        dspine.bridge_pfx_q          = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_PFX_Q, "weight"), { n_embd, spine_dim }, 0);
        dspine.bridge_pfx_k          = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_PFX_K, "weight"), { n_embd, spine_dim }, 0);
        dspine.bridge_pfx_v          = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_PFX_V, "weight"), { n_embd, spine_dim }, 0);
        dspine.bridge_adj_v          = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_ADJ_V, "weight"), { n_embd, spine_dim }, 0);
        dspine.bridge_gate_q         = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_GATE_Q, "weight"), { n_embd, spine_dim }, 0);
        dspine.bridge_gate_e         = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_GATE_E, "weight"), { n_embd, spine_dim }, 0);
        dspine.bridge_gate_biases    = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_GATE_BIASES),    { spine_dim, n_hops }, 0);
        if (n_hops > 1) {
            dspine.bridge_rec_biases = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_REC_BIASES),     { spine_dim, n_hops - 1 }, 0);
        }
        dspine.bridge_raw_inv_temp   = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_RAW_INV_TEMP),   { n_hops }, 0);
        dspine.bridge_read_res_scale = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_READ_RES_SCALE), { n_hops }, 0);
        dspine.bridge_write_scale    = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_WRITE_SCALE),    { n_hops }, 0);
        dspine.bridge_steer_scale    = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_STEER_SCALE),    { n_hops }, 0);
        dspine.bridge_innov_norm     = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_INNOV_NORM, "weight"), { n_embd }, 0);
        dspine.bridge_spine_norm     = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_SPINE_NORM, "weight"), { spine_dim }, 0);
        dspine.bridge_innov_down     = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_INNOV_DOWN, "weight"), { n_embd + spine_dim, trans_rank }, 0);
        dspine.bridge_innov_up       = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_INNOV_UP,   "weight"), { trans_rank, n_embd }, 0);
    }

    if (tail_steps > 0) {
        dspine.tail_h_norm     = create_tensor(tn(LLM_TENSOR_DSPINE_TAIL_H_NORM,     "weight"), { n_embd }, 0);
        dspine.tail_embed_norm = create_tensor(tn(LLM_TENSOR_DSPINE_TAIL_EMBED_NORM, "weight"), { n_embd }, 0);
        dspine.tail_lm_norm    = create_tensor(tn(LLM_TENSOR_DSPINE_TAIL_LM_NORM,    "weight"), { n_embd }, 0);
        dspine.tail_pfx_norm   = create_tensor(tn(LLM_TENSOR_DSPINE_TAIL_PFX_NORM,   "weight"), { n_embd }, 0);
        dspine.tail_gate_proj  = create_tensor(tn(LLM_TENSOR_DSPINE_TAIL_GATE_PROJ,  "weight"), { 3 * n_embd, tail_ff }, 0);
        dspine.tail_up_proj    = create_tensor(tn(LLM_TENSOR_DSPINE_TAIL_UP_PROJ,    "weight"), { 3 * n_embd, tail_ff }, 0);
        dspine.tail_down_proj  = create_tensor(tn(LLM_TENSOR_DSPINE_TAIL_DOWN_PROJ,  "weight"), { tail_ff, n_embd }, 0);
        dspine.tail_pfx_q      = create_tensor(tn(LLM_TENSOR_DSPINE_TAIL_PFX_Q,      "weight"), { n_embd, n_embd }, 0);
        dspine.tail_pfx_k      = create_tensor(tn(LLM_TENSOR_DSPINE_TAIL_PFX_K,      "weight"), { n_embd, n_embd }, 0);
        dspine.tail_pfx_v      = create_tensor(tn(LLM_TENSOR_DSPINE_TAIL_PFX_V,      "weight"), { n_embd, n_embd }, 0);
        dspine.tail_pfx_o      = create_tensor(tn(LLM_TENSOR_DSPINE_TAIL_PFX_O,      "weight"), { n_embd, n_embd }, 0);
    }

    LLAMA_LOG_INFO("%s: DSpine2/CLSM-DFlash config: n_layer = %lld, bridge_hops = %lld, tail_steps = %lld, selector = %s\n",
            __func__, (long long) n_layer, (long long) n_hops, (long long) tail_steps,
            dflash_selector_hidden != nullptr ? "on" : "off");
}

std::unique_ptr<llm_graph_context> llama_model_dspine::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}

llama_model_dspine::graph::graph(const llama_model & model, const llm_graph_params & params)
    : llm_graph_context(params) {
    // During context creation sched_reserve(), dspine_active is false; emit a trivial reserve graph.
    if (!params.dspine_active || params.ctx == nullptr) {
        ggml_tensor * dummy = ggml_scale(ctx0, model.output_norm, 1.0f);
        ggml_build_forward_expand(gf, dummy);
        return;
    }

    const auto & ds = model.dspine;
    const auto & st = params.ctx->dspine_step();

    const int64_t B           = (int64_t) hparams.dflash_block_size - 1; // 7
    const int64_t S_snd       = B - 1;                                   // 6
    const int64_t H           = n_embd;                                  // 2048
    const int64_t n_hd        = hparams.n_embd_head_k();                 // 256
    const int64_t qsa_n_kv    = params.dspine_qsa_n_kv;
    const int64_t n_tot_kv    = qsa_n_kv + B;
    const int64_t core_k      = (int64_t) hparams.dspine_qsp_core_k;     // 8192
    const int64_t top_c_k     = (int64_t) hparams.dspine_qsp_top_clusters; // 2
    const int64_t cl_cap      = (int64_t) hparams.dspine_qsp_cluster_cap;  // 256
    const int64_t k_dyn       = top_c_k * cl_cap;                        // 512
    const int64_t spine_dim   = (int64_t) hparams.dspine_qsp_spine_dim;  // 512
    const int64_t qsp_nh      = (int64_t) hparams.dspine_qsp_num_heads;  // 8
    const int64_t qsp_hd      = spine_dim / qsp_nh;                      // 64
    const int64_t tail_nh     = (int64_t) hparams.dspine_tail_num_heads; // 16
    const int64_t tail_hd     = H / tail_nh;                             // 128
    const int32_t tail_steps     = (ds.tail_h_norm == nullptr) ? 0 : std::clamp<int32_t>(params.dspine_tail_steps, 0, (int32_t) B);
    const int64_t k_cand         = params.dspine_pass1_topk > 0 ? params.dspine_pass1_topk : (int64_t) hparams.dspine_pass1_topk_cand;
    const bool    no_bridge      = params.dspine_no_bridge || hparams.dspine_bridge_hops == 0 || ds.bridge_core_ids == nullptr;
    const bool    use_selector   = params.dspine_use_selector && tail_steps == 0 && model.dflash_selector_hidden != nullptr;
    const bool    use_host_embd  = params.dspine_use_host_embd && no_bridge && tail_steps == 0;
    const bool    use_ext        = params.dspine_use_ext_clsm;
    const bool    has_gdn        = params.dspine_has_gdn_state;
    const int32_t qsa_fa_mode    = params.dspine_qsa_fa_mode;
    const bool    has_core_cache = params.dspine_has_core_cache;
    const float   eps            = hparams.f_norm_rms_eps;

    // Shared target embeddings & LM head (zero weight duplication)
    GGML_ASSERT(cparams.ctx_other != nullptr && "DSpine2/CLSM-DFlash requires target context (ctx_other) for shared tok_embd");
    const llama_model * model_tgt = llama_get_model(cparams.ctx_other);
    GGML_ASSERT(model_tgt != nullptr && model_tgt->tok_embd != nullptr);
    GGML_ASSERT((model.output != nullptr && no_bridge && tail_steps == 0) || model_tgt->output != nullptr);

    ggml_tensor * tok_embd     = (params.dspine_has_tok_embd_dev && st.t_tok_embd_dev != nullptr)
            ? st.t_tok_embd_dev
            : model_tgt->tok_embd;
    ggml_tensor * lm_head_full = model_tgt->output;
    ggml_tensor * lm_head_p1   = model.output != nullptr ? model.output : lm_head_full;
    ggml_tensor * sl_ids       = ds.shortlist_ids;

    // Target CLSM memory pools (live mode)
    const llama_kv_cache         * tgt_kv   = nullptr;
    const llama_memory_recurrent * tgt_recr = nullptr;
    if (!use_ext) {
        auto * mem_hyb = dynamic_cast<const llama_memory_hybrid_idx *>(cparams.ctx_other->get_memory());
        GGML_ASSERT(mem_hyb != nullptr && "DSpine2 live CLSM requires hybrid-idx target memory (Qwen4Exp)");
        tgt_kv   = mem_hyb->get_mem_attn();
        tgt_recr = mem_hyb->get_mem_recr();
        GGML_ASSERT(tgt_kv != nullptr && tgt_recr != nullptr);
    }

    // --- 0. Graph Inputs ---
    auto inp = std::make_unique<llm_graph_input_dspine>(
            &st, n_layer, H, B, qsa_n_kv, qsp_nh, tail_nh, use_ext, has_gdn, use_host_embd);

    if (use_host_embd) {
        inp->t_raw_e_a = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, H, 1);
        ggml_set_input(inp->t_raw_e_a);
    } else {
        inp->t_anc_tok = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 1);
        ggml_set_input(inp->t_anc_tok);
    }
    inp->t_pos        = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, B);
    inp->t_valid_prev = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, 1);
    inp->t_h_prev     = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, H, 1);
    inp->t_aux_prev   = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, H, 5);
    inp->t_gdn_bnd_34 = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, H, 3);
    inp->t_gdn_bnd_38 = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, H, 3);
    if (qsa_fa_mode < 2) {
        inp->t_qsa_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_tot_kv, B);
        ggml_set_input(inp->t_qsa_mask);
    }
    if (qsa_fa_mode >= 1) {
        inp->t_qsa_mask_f16 = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_tot_kv, B);
        ggml_set_input(inp->t_qsa_mask_f16);
    }
    ggml_set_input(inp->t_pos);
    ggml_set_input(inp->t_valid_prev);
    ggml_set_input(inp->t_h_prev);
    ggml_set_input(inp->t_aux_prev);
    ggml_set_input(inp->t_gdn_bnd_34);
    ggml_set_input(inp->t_gdn_bnd_38);

    if (!no_bridge) {
        inp->t_qsp_alibi = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, B, B, qsp_nh);
        ggml_set_input(inp->t_qsp_alibi);
    }
    if (tail_steps > 1) {
        inp->t_tail_alibi = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, B, B, tail_nh);
        ggml_set_input(inp->t_tail_alibi);
    }

    if (use_ext) {
        if (qsa_n_kv > 0) {
            for (int li = 0; li < n_layer; ++li) {
                inp->t_qsa_k_ext[li] = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_hd, n_head_kv, qsa_n_kv);
                inp->t_qsa_v_ext[li] = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_hd, n_head_kv, qsa_n_kv);
                ggml_set_input(inp->t_qsa_k_ext[li]);
                ggml_set_input(inp->t_qsa_v_ext[li]);
            }
        }
        if (has_gdn) {
            for (int gi = 0; gi < 2; ++gi) {
                inp->t_gdn_s_ext[gi] = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 128, 128, 32, 1);
                ggml_set_input(inp->t_gdn_s_ext[gi]);
            }
        }
    } else if (qsa_n_kv > 0) {
        for (int li = 0; li < n_layer; ++li) {
            inp->t_qsa_cells[li] = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, qsa_n_kv);
            ggml_set_input(inp->t_qsa_cells[li]);
        }
    }
    const int32_t gdn_lid_0 = resolve_dspine_gdn_lid0(ds.gdn_target_layers);
    if (!use_ext && has_gdn && tgt_recr != nullptr) {
        ggml_tensor * s0_ref = ((size_t) gdn_lid_0 < tgt_recr->s_l.size()) ? tgt_recr->s_l[gdn_lid_0] : nullptr;
        if (params.dspine_gdn_from_snap || (s0_ref != nullptr && s0_ref->ne[1] > 1)) {
            inp->t_gdn_rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 64);
            ggml_set_input(inp->t_gdn_rows);
        }
    }

    // --- 1. Entry & 5-Layer Target Context Conditioning ---
    ggml_tensor * raw_e_a = use_host_embd
            ? inp->t_raw_e_a
            : ggml_get_rows(ctx0, tok_embd, inp->t_anc_tok); // [H, 1]
    ggml_tensor * e_sq    = ggml_scale(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, raw_e_a)), 1.0f / (float) H);
    ggml_tensor * anc_rms = ggml_sqrt(ctx0, ggml_clamp(ctx0, e_sq, 1.0e-6f, 1.0e30f)); // [1, 1]

    // Aux 5-tap RMSNorm + SiLU bottleneck -> h_fused
    ggml_tensor * aux_norm = ggml_mul(ctx0,
            ggml_mul(ctx0, ggml_rms_norm(ctx0, inp->t_aux_prev, eps), ds.aux_fusion_norm),
            inp->t_valid_prev); // [H, 5]
    ggml_tensor * aux_cat  = ggml_reshape_2d(ctx0, aux_norm, 5 * H, 1);
    ggml_tensor * aux_lat  = ggml_silu(ctx0, ggml_mul_mat(ctx0, ds.aux_fusion_down, aux_cat)); // [512, 1]
    ggml_tensor * h_fused  = ggml_add(ctx0, inp->t_h_prev, ggml_mul_mat(ctx0, ds.aux_fusion_up, aux_lat)); // [H, 1]

    // Slot-0 MTP delta
    ggml_tensor * mtp_e     = build_rms_norm_w(ctx0, raw_e_a, ds.mtp_slot0_enorm, eps);
    ggml_tensor * mtp_h     = ggml_mul(ctx0, build_rms_norm_w(ctx0, h_fused, ds.mtp_slot0_hnorm, eps), inp->t_valid_prev);
    ggml_tensor * mtp_cat   = ggml_concat(ctx0, mtp_e, mtp_h, 0); // [2*H, 1]
    ggml_tensor * mtp_delta = ggml_mul(ctx0,
            ggml_mul(ctx0, ggml_mul_mat(ctx0, ds.mtp_slot0_eh_proj, mtp_cat), ds.mtp_slot0_gate),
            inp->t_valid_prev); // [H, 1]

    // Slots 1..6 tail init delta
    ggml_tensor * si_e       = build_rms_norm_w(ctx0, raw_e_a, ds.slot_init_enorm, eps);
    ggml_tensor * si_h       = ggml_mul(ctx0, build_rms_norm_w(ctx0, h_fused, ds.slot_init_hnorm, eps), inp->t_valid_prev);
    ggml_tensor * si_cat     = ggml_concat(ctx0, si_e, si_h, 0); // [2*H, 1]
    ggml_tensor * si_lat     = ggml_silu(ctx0, ggml_mul_mat(ctx0, ds.slot_init_down, si_cat)); // [6*512, 1]
    ggml_tensor * si_lat_3d  = ggml_reshape_3d(ctx0, si_lat, hparams.dspine_ctx_slot_rank, 1, S_snd);
    ggml_tensor * tail_delta = ggml_reshape_2d(ctx0, ggml_mul_mat(ctx0, ds.slot_init_up, si_lat_3d), H, S_snd); // [H, 6]
    tail_delta = ggml_mul(ctx0, tail_delta, inp->t_valid_prev);

    // 5-layer context conditioning deltas
    ggml_tensor * taps6     = ggml_mul(ctx0, ggml_concat(ctx0, inp->t_aux_prev, inp->t_h_prev, 1), inp->t_valid_prev); // [H, 6]
    ggml_tensor * base_ctx  = ggml_mul_mat(ctx0, model.fc, ggml_reshape_2d(ctx0, taps6, 6 * H, 1)); // [H, 1]
    ggml_tensor * probs_5x6 = ggml_soft_max(ctx0, ds.layer_fusion_weights); // [6, 5]
    ggml_tensor * taps6_t   = ggml_cont(ctx0, ggml_transpose(ctx0, taps6)); // [6, H]
    ggml_tensor * res_ctx_5 = ggml_mul_mat(ctx0, taps6_t, probs_5x6);       // [H, 5]
    ggml_tensor * ctx5_n    = build_rms_norm_w(ctx0, ggml_add(ctx0, res_ctx_5, base_ctx), model.output_norm_enc, eps); // [H, 5]

    std::vector<ggml_tensor *> ctx_deltas(n_layer, nullptr);
    for (int li = 0; li < n_layer; ++li) {
        ggml_tensor * cn_i = ggml_view_2d(ctx0, ctx5_n, H, 1, ctx5_n->nb[1], (size_t) li * ctx5_n->nb[1]);
        ggml_tensor * ci   = ggml_mul_mat(ctx0, model.layers[li].dspine.ctx_inject_proj, cn_i);
        ctx_deltas[li]     = ggml_mul(ctx0, ggml_mul(ctx0, ci, model.layers[li].dspine.ctx_inject_gate), inp->t_valid_prev);
    }

    // Initial h [H, 7] and hn = input_layernorm_0(h)
    ggml_tensor * h_slot0   = ggml_add(ctx0, raw_e_a, mtp_delta); // [H, 1]
    ggml_tensor * h_slots16 = ggml_mul(ctx0, ggml_add(ctx0, ds.slot_init_embed, tail_delta), anc_rms); // [H, 6]
    ggml_tensor * h         = ggml_add(ctx0, ggml_concat(ctx0, h_slot0, h_slots16, 1), ctx_deltas[0]); // [H, 7]
    ggml_tensor * hn        = build_rms_norm_w(ctx0, h, model.layers[0].attn_norm, eps);               // [H, 7]

    // Use persistent pre-materialized QSP-Bridge core tables when cached (zero per-step gather/transpose),
    // falling back to per-step get_rows only when caching is explicitly disabled.
    ggml_tensor * lm_core    = nullptr;
    ggml_tensor * emb_core_t = nullptr;
    if (!no_bridge) {
        if (has_core_cache && st.t_lm_core != nullptr && st.t_emb_core_t != nullptr) {
            lm_core    = st.t_lm_core;
            emb_core_t = st.t_emb_core_t;
        } else {
            lm_core = ggml_get_rows(ctx0, lm_head_full, ds.bridge_core_ids); // [H, 8192]
            ggml_tensor * emb_core = ggml_get_rows(ctx0, tok_embd, ds.bridge_core_ids); // [H, 8192]
            emb_core_t = ggml_cont(ctx0, ggml_transpose(ctx0, emb_core)); // [8192, H]
        }
    }

    // --- 2. Five-Layer Backbone (QSA + CLSM GDN + Dense SwiGLU + QSP-Bridge) ---
    ggml_tensor * q_steer   = nullptr;
    ggml_tensor * u_spine   = nullptr;
    ggml_tensor * e_in_last = nullptr;

    ggml_tensor * s0_cached[2] = { nullptr, nullptr };
    auto get_gdn_state = [&](int32_t target_lid) -> ggml_tensor * {
        const int gi = (target_lid == gdn_lid_0) ? 0 : 1;
        if (s0_cached[gi] != nullptr) {
            return s0_cached[gi];
        }
        ggml_tensor * s_out = nullptr;
        if (use_ext) {
            if (!has_gdn || inp->t_gdn_s_ext[gi] == nullptr) {
                s_out = ggml_repeat_4d(ctx0, ggml_scale(ctx0, inp->t_valid_prev, 0.0f), 128, 128, 32, 1);
            } else {
                s_out = inp->t_gdn_s_ext[gi];
            }
        } else if (!has_gdn || tgt_recr == nullptr) {
            s_out = ggml_repeat_4d(ctx0, ggml_scale(ctx0, inp->t_valid_prev, 0.0f), 128, 128, 32, 1);
        } else {
            ggml_tensor * s_all  = tgt_recr->s_l.at(target_lid);
            ggml_tensor * s_snap = ((size_t) target_lid < tgt_recr->s_snap_l.size()) ? tgt_recr->s_snap_l[target_lid] : nullptr;
            GGML_ASSERT(s_all != nullptr);
            const int64_t s_elems = 128 * 128 * 32;
            GGML_ASSERT(s_all->ne[0] == s_elems);
            if (params.dspine_gdn_from_snap && s_snap != nullptr) {
                // FP16 rollback snapshot planes (rows 0..n_rs_seq-1 correspond to gdn_cell 1..n_rs_seq):
                // 64x8192 chunked GET_ROWS upcasts F16 -> F32 natively across all HVX threads without rebuilding.
                GGML_ASSERT(inp->t_gdn_rows != nullptr);
                ggml_tensor * s_2d   = ggml_reshape_2d(ctx0, s_snap, 8192, 64 * s_snap->ne[1]);
                ggml_tensor * s_gath = ggml_get_rows(ctx0, s_2d, inp->t_gdn_rows); // F32 [8192, 64]
                s_out = ggml_reshape_4d(ctx0, s_gath, 128, 128, 32, 1);
            } else if (s_all->ne[1] == 1) {
                s_out = ggml_reshape_4d(ctx0, s_all, 128, 128, 32, 1);
            } else {
                GGML_ASSERT(inp->t_gdn_rows != nullptr);
                ggml_tensor * s_2d   = ggml_reshape_2d(ctx0, s_all, 8192, 64 * s_all->ne[1]);
                ggml_tensor * s_gath = ggml_get_rows(ctx0, s_2d, inp->t_gdn_rows); // F32 [8192, 64]
                s_out = ggml_reshape_4d(ctx0, s_gath, 128, 128, 32, 1);
            }
        }
        s0_cached[gi] = s_out;
        return s_out;
    };

    for (int li = 0; li < n_layer; ++li) {
        const auto & layer = model.layers[li];
        const auto & dl    = layer.dspine;

        ggml_tensor * res_attn = h;
        ggml_tensor * ak       = ggml_mul_mat(ctx0, layer.dflash_attn_conv_proj, hn);
        ggml_tensor * hn_conv  = build_dspine_conv2(*this, hn, ak, layer.dflash_attn_conv_base, 0);

        ggml_tensor * q_in  = q_steer ? ggml_add(ctx0, hn_conv, q_steer) : hn_conv;
        ggml_tensor * kv_in = q_steer ? ggml_add(ctx0, hn_conv, ggml_scale(ctx0, q_steer, 0.5f)) : hn_conv;

        // 2A. QSA Reader (Target QSA KV prefix + causal 7-slot block + sink + output gate + QO adapter)
        ggml_tensor * Q_full = ggml_mul_mat(ctx0, layer.wq, q_in); // [n_head * 2 * n_hd, B]
        ggml_tensor * Q_raw  = ggml_cont(ctx0, ggml_view_3d(ctx0, Q_full, n_hd, n_head, B,
                ggml_element_size(Q_full) * n_hd * 2,
                ggml_element_size(Q_full) * n_hd * 2 * n_head, 0));
        ggml_tensor * Q_gate = ggml_cont_2d(ctx0, ggml_view_3d(ctx0, Q_full, n_hd, n_head, B,
                ggml_element_size(Q_full) * n_hd * 2,
                ggml_element_size(Q_full) * n_hd * 2 * n_head,
                ggml_element_size(Q_full) * n_hd), n_hd * n_head, B);

        ggml_tensor * Q = build_rms_norm_w(ctx0, Q_raw, layer.attn_q_norm, eps);
        Q = ggml_rope_ext(ctx0, Q, inp->t_pos, nullptr,
                n_rot, GGML_ROPE_TYPE_NEOX, n_ctx_orig, freq_base, freq_scale,
                ext_factor, attn_factor, beta_fast, beta_slow);
        Q = ggml_mul(ctx0, Q, dl.qsa_q_scale); // [n_hd, n_head, B]

        ggml_tensor * K_blk = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, layer.wk, kv_in), n_hd, n_head_kv, B);
        K_blk = build_rms_norm_w(ctx0, K_blk, layer.attn_k_norm, eps);
        K_blk = ggml_rope_ext(ctx0, K_blk, inp->t_pos, nullptr,
                n_rot, GGML_ROPE_TYPE_NEOX, n_ctx_orig, freq_base, freq_scale,
                ext_factor, attn_factor, beta_fast, beta_slow);
        ggml_tensor * V_blk = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, layer.wv, kv_in), n_hd, n_head_kv, B);

        ggml_tensor * K_pre = nullptr;
        ggml_tensor * V_pre = nullptr;
        if (qsa_n_kv > 0) {
            if (use_ext) {
                K_pre = inp->t_qsa_k_ext[li];
                V_pre = inp->t_qsa_v_ext[li];
            } else {
                const int32_t tl = ds.qsa_target_layers[li];
                ggml_tensor * k_raw = tgt_kv->get_k_raw(tl);
                ggml_tensor * v_raw = tgt_kv->get_v_raw(tl);
                GGML_ASSERT(k_raw != nullptr && v_raw != nullptr);
                const int64_t kv_alloc = (int64_t) tgt_kv->get_kv_alloc_size();
                ggml_tensor * k_2d = ggml_view_2d(ctx0, k_raw, n_hd * n_head_kv, kv_alloc, k_raw->nb[1], 0);
                K_pre = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, k_2d, inp->t_qsa_cells[li]), n_hd, n_head_kv, qsa_n_kv);

                if (!tgt_kv->get_v_trans()) {
                    ggml_tensor * v_2d = ggml_view_2d(ctx0, v_raw, n_hd * n_head_kv, kv_alloc, v_raw->nb[1], 0);
                    V_pre = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, v_2d, inp->t_qsa_cells[li]), n_hd, n_head_kv, qsa_n_kv);
                } else {
                    // Transposed V layout: [kv_alloc, n_head_kv, n_hd] -> transpose to [n_hd, n_head_kv, kv_alloc]
                    ggml_tensor * v_3d = ggml_view_3d(ctx0, v_raw, kv_alloc, n_head_kv, n_hd,
                            ggml_row_size(v_raw->type, kv_alloc * n_hd),
                            ggml_row_size(v_raw->type, kv_alloc), 0);
                    ggml_tensor * v_nt = ggml_cont(ctx0, ggml_permute(ctx0, v_3d, 2, 1, 0, 3));
                    ggml_tensor * v_2d = ggml_reshape_2d(ctx0, v_nt, n_hd * n_head_kv, kv_alloc);
                    V_pre = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, v_2d, inp->t_qsa_cells[li]), n_hd, n_head_kv, qsa_n_kv);
                }
            }
        }

        ggml_tensor * Q_p = ggml_permute(ctx0, Q, 0, 2, 1, 3); // [n_hd, B, n_head]

        const float   kq_scale  = 1.0f / std::sqrt((float) n_hd); // 0.0625
        const int32_t gmode     = ds.gdn_modes[li];
        ggml_tensor * O_flat    = nullptr;
        ggml_tensor * qsa_stats = nullptr;

        const bool use_qsa_fa = (qsa_fa_mode >= 1 && gmode == 0) || (qsa_fa_mode >= 2 && gmode > 0);
        if (use_qsa_fa) {
            // Permute + F32->F16 cast directly (no intermediate CONT copy, and CONCAT in F16
            // halves DRAM bandwidth vs F32 CONCAT + CONT + CPY at long context L_c >= 8K).
            ggml_tensor * Q_c = ggml_cont(ctx0, Q_p);
            ggml_tensor * K_blk_f16 = ggml_cast(ctx0, ggml_permute(ctx0, K_blk, 0, 2, 1, 3), GGML_TYPE_F16);
            ggml_tensor * V_blk_f16 = ggml_cast(ctx0, ggml_permute(ctx0, V_blk, 0, 2, 1, 3), GGML_TYPE_F16);
            ggml_tensor * K_f16 = K_blk_f16;
            ggml_tensor * V_f16 = V_blk_f16;
            if (qsa_n_kv > 0) {
                // Expand tiny current-block K/V F16 projections first so each
                // GET_ROWS -> RESHAPE -> PERMUTE -> CPY(F16) -> CONCAT(dim=1) chain
                // stays strictly adjacent for single-pass HTP_GET_ROWS_KERNEL_HEAD_SPLIT_F16 fusion.
                ggml_build_forward_expand(gf, K_blk_f16);
                ggml_build_forward_expand(gf, V_blk_f16);
                ggml_tensor * K_pre_f16 = ggml_cast(ctx0, ggml_permute(ctx0, K_pre, 0, 2, 1, 3), GGML_TYPE_F16);
                ggml_tensor * V_pre_f16 = ggml_cast(ctx0, ggml_permute(ctx0, V_pre, 0, 2, 1, 3), GGML_TYPE_F16);
                K_f16 = ggml_concat(ctx0, K_pre_f16, K_blk_f16, 1); // [n_hd, n_tot_kv, n_head_kv]
                V_f16 = ggml_concat(ctx0, V_pre_f16, V_blk_f16, 1); // [n_hd, n_tot_kv, n_head_kv]
            }

            if (gmode == 0) {
                // Non-GDN layers need no qsa_stats -> direct FLASH_ATTN_EXT with learned sinks
                ggml_tensor * O_fa = ggml_flash_attn_ext(ctx0, Q_c, K_f16, V_f16, inp->t_qsa_mask_f16, kq_scale, 0.0f, 0.0f);
                ggml_flash_attn_ext_add_sinks(O_fa, layer.attn_sinks);
                O_flat = ggml_reshape_2d(ctx0, O_fa, n_hd * n_head, B);
            } else {
                // Dual-FA norm-ratio path on GDN layers (O_sink = w_kv * O_kv):
                // recovers w_kv = ||O_sink||_2 / ||O_kv||_2 and lse_kv = s_sink + log(w_kv / (1 - w_kv)).
                ggml_tensor * O_kv_fa = ggml_flash_attn_ext(ctx0, Q_c, K_f16, V_f16, inp->t_qsa_mask_f16, kq_scale, 0.0f, 0.0f);
                ggml_tensor * O_sk_fa = ggml_flash_attn_ext(ctx0, Q_c, K_f16, V_f16, inp->t_qsa_mask_f16, kq_scale, 0.0f, 0.0f);
                ggml_flash_attn_ext_add_sinks(O_sk_fa, layer.attn_sinks);

                ggml_tensor * sq_kv   = ggml_clamp(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, O_kv_fa)), 1.0e-12f, 1.0e30f);
                ggml_tensor * sq_sk   = ggml_sum_rows(ctx0, ggml_sqr(ctx0, O_sk_fa));
                ggml_tensor * w_kv_t  = ggml_reshape_2d(ctx0,
                        ggml_clamp(ctx0, ggml_sqrt(ctx0, ggml_div(ctx0, sq_sk, sq_kv)), 1.0e-6f, 1.0f - 1.0e-6f),
                        n_head, B);
                ggml_tensor * p_sink_t   = ggml_scale_bias(ctx0, w_kv_t, -1.0f, 1.0f); // 1 - w_kv
                ggml_tensor * lse_kv_t   = ggml_add(ctx0, ggml_sub(ctx0, ggml_log(ctx0, w_kv_t), ggml_log(ctx0, p_sink_t)), layer.attn_sinks);
                ggml_tensor * tanh_lse_t = ggml_tanh(ctx0, ggml_scale(ctx0, lse_kv_t, 0.1f));
                qsa_stats = ggml_concat(ctx0, p_sink_t, tanh_lse_t, 0);
                O_flat    = ggml_reshape_2d(ctx0, O_sk_fa, n_hd * n_head, B);
            }
        } else {
            // Exact explicit QSA + lse_kv = sc_max - log(p_max) (100% native on Hexagon HTP, zero CPU fallback).
            ggml_tensor * K_all  = (qsa_n_kv > 0) ? ggml_concat(ctx0, K_pre, K_blk, 2) : K_blk;
            ggml_tensor * V_all  = (qsa_n_kv > 0) ? ggml_concat(ctx0, V_pre, V_blk, 2) : V_blk;
            ggml_tensor * K_p    = ggml_permute(ctx0, K_all, 0, 2, 1, 3); // [n_hd, n_tot_kv, n_head_kv]
            ggml_tensor * V_p    = ggml_permute(ctx0, V_all, 0, 2, 1, 3); // [n_hd, n_tot_kv, n_head_kv]
            ggml_tensor * V_t    = ggml_cont(ctx0, ggml_transpose(ctx0, V_p)); // [n_tot_kv, n_hd, n_head_kv]
            ggml_tensor * scores = ggml_add(ctx0,
                    ggml_scale(ctx0, ggml_mul_mat(ctx0, K_p, Q_p), kq_scale),
                    inp->t_qsa_mask); // [n_tot_kv, B, n_head]

            ggml_tensor * probs_kv  = ggml_soft_max(ctx0, scores); // [n_tot_kv, B, n_head]
            ggml_tensor * O_kv      = ggml_mul_mat(ctx0, V_t, probs_kv); // [n_hd, B, n_head]

            const int64_t bh = B * n_head;
            ggml_tensor * sc_2d   = ggml_reshape_2d(ctx0, scores,   n_tot_kv, bh);
            ggml_tensor * pr_2d   = ggml_reshape_2d(ctx0, probs_kv, n_tot_kv, bh);
            ggml_tensor * arg_max = ggml_argmax(ctx0, sc_2d); // I32 [bh]
            ggml_tensor * idx_2d  = ggml_reshape_2d(ctx0, arg_max, 1, bh);

            ggml_tensor * sc_max = ggml_reshape_1d(ctx0,
                    ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, sc_2d, 1, n_tot_kv, bh), idx_2d), bh);
            ggml_tensor * p_max  = ggml_reshape_1d(ctx0,
                    ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, pr_2d, 1, n_tot_kv, bh), idx_2d), bh);
            ggml_tensor * lse_kv = ggml_reshape_2d(ctx0, ggml_sub(ctx0, sc_max, ggml_log(ctx0, p_max)), B, n_head); // [B, n_head]

            ggml_tensor * lse_minus_s = ggml_sub(ctx0, lse_kv, ggml_reshape_2d(ctx0, layer.attn_sinks, 1, n_head)); // [B, n_head]
            ggml_tensor * w_kv        = ggml_sigmoid(ctx0, lse_minus_s); // 1 - p_sink
            ggml_tensor * O_sink      = ggml_mul(ctx0, O_kv, ggml_reshape_3d(ctx0, w_kv, 1, B, n_head));

            if (gmode > 0) {
                ggml_tensor * p_sink     = ggml_sigmoid(ctx0, ggml_scale(ctx0, lse_minus_s, -1.0f)); // [B, n_head]
                ggml_tensor * p_sink_t   = ggml_cont(ctx0, ggml_transpose(ctx0, p_sink)); // [n_head, B]
                ggml_tensor * tanh_lse_t = ggml_tanh(ctx0, ggml_scale(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, lse_kv)), 0.1f)); // [n_head, B]
                qsa_stats = ggml_concat(ctx0, p_sink_t, tanh_lse_t, 0); // [2*n_head, B]
            }

            O_flat = ggml_reshape_2d(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, O_sink, 0, 2, 1, 3)), n_hd * n_head, B);
        }

        ggml_tensor * ao_heads = ggml_mul(ctx0, O_flat, ggml_sigmoid(ctx0, Q_gate));
        ggml_tensor * ao       = ggml_mul_mat(ctx0, layer.wo, ao_heads); // [H, B]
        ao = ggml_add(ctx0, ao, ggml_mul_mat(ctx0, dl.qsa_oadapt_up,
                ggml_silu(ctx0, ggml_mul_mat(ctx0, dl.qsa_oadapt_down, ao))));

        // 2B. CLSM GDN Reader (L2: readonly, L3 & L4: inblock_wy) + CLSM Gate
        if (gmode > 0) {
            const int32_t g_lid = ds.gdn_target_layers[li];
            ggml_tensor * bnd_x = (g_lid == gdn_lid_0) ? inp->t_gdn_bnd_34 : inp->t_gdn_bnd_38; // [H, 3]
            ggml_tensor * s0    = get_gdn_state(g_lid); // [128(K), 128(V), 32(H), 1]

            // Concatenate [bnd_x(3), q_in(B)] BEFORE linear projection so gdn_q_proj (and gdn_kv_proj
            // below) read their Q4_0 weights ONCE on M=10 instead of twice (M=3 + M=7), and fuse
            // cleanly via MUL_MAT_NX when q_in == hn_conv.
            ggml_tensor * q_in_cat = ggml_concat(ctx0, bnd_x, q_in, 1);         // [H, 3 + B]
            ggml_tensor * q_cat    = ggml_mul_mat(ctx0, dl.gdn_q_proj, q_in_cat); // [2048, 3 + B]
            ggml_tensor * q_sx     = ggml_reshape_3d(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, q_cat)), 3 + B, 2048, 1);
            ggml_tensor * q_conv   = ggml_silu(ctx0, ggml_ssm_conv(ctx0, q_sx, dl.gdn_conv_q)); // [2048, B, 1]

            ggml_tensor * z      = ggml_reshape_4d(ctx0, ggml_mul_mat(ctx0, dl.gdn_in_proj_z, hn_conv), 128, 32, B, 1);
            ggml_tensor * gdn_o  = nullptr;

            if (gmode == 1) {
                // Readonly state query: o = (1/sqrt(128)) * S_0 @ q_32
                ggml_tensor * q_l2   = ggml_l2_norm(ctx0, ggml_reshape_4d(ctx0, q_conv, 128, 16, B, 1), eps); // [128, 16, 7, 1]
                ggml_tensor * q_32   = ggml_repeat_4d(ctx0, q_l2, 128, 32, B, 1); // tiled [16 -> 32], matches target s_l!
                ggml_tensor * q_perm = ggml_cont(ctx0, ggml_permute(ctx0, q_32, 0, 2, 1, 3)); // [128(K), 7(B), 32(H), 1]
                ggml_tensor * o_perm = ggml_scale(ctx0, ggml_mul_mat(ctx0, s0, q_perm), 0.08838834764831845f); // [128(V), 7, 32, 1]
                gdn_o = ggml_cont(ctx0, ggml_permute(ctx0, o_perm, 0, 2, 1, 3)); // [128, 32, 7, 1]
            } else {
                // Exact 7-step in-block Gated Delta Net recurrence (algebraically identical to 7x7 nilpotent WY inverse;
                // ggml_gated_delta_net reads s0 read-only without mutating target's recurrent state!)
                ggml_tensor * kv_in_cat = (q_in == hn_conv) ? q_in_cat : ggml_concat(ctx0, bnd_x, hn_conv, 1);
                ggml_tensor * kv_cat    = ggml_mul_mat(ctx0, dl.gdn_kv_proj, kv_in_cat); // [6144, 3 + B]
                if (q_in == hn_conv) {
                    // Keep gdn_q_proj and gdn_kv_proj adjacent on shared q_in_cat so MUL_MAT_NX fuses them.
                    ggml_build_forward_expand(gf, q_cat);
                    ggml_build_forward_expand(gf, kv_cat);
                }
                ggml_tensor * kv_sx     = ggml_reshape_3d(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, kv_cat)), 3 + B, 6144, 1);
                ggml_tensor * kv_c      = ggml_silu(ctx0, ggml_ssm_conv(ctx0, kv_sx, dl.gdn_conv_kv)); // [6144, B, 1]

                const size_t nb1_kv = kv_c->nb[1];
                ggml_tensor * k_raw = ggml_cont(ctx0, ggml_view_3d(ctx0, kv_c, 128, 16, B, 128 * sizeof(float), nb1_kv, 0));
                ggml_tensor * v_raw = ggml_cont(ctx0, ggml_view_3d(ctx0, kv_c, 128, 32, B, 128 * sizeof(float), nb1_kv, 2048 * sizeof(float)));
                ggml_tensor * v_4d  = ggml_reshape_4d(ctx0, v_raw, 128, 32, B, 1);

                ggml_tensor * a_lin = ggml_mul_mat(ctx0, dl.gdn_in_proj_a, hn_conv); // [32, 7]
                ggml_tensor * b_lin = ggml_mul_mat(ctx0, dl.gdn_in_proj_b, hn_conv); // [32, 7]
                ggml_tensor * g_val = ggml_mul(ctx0, ggml_softplus(ctx0, ggml_add(ctx0, a_lin, dl.gdn_dt_bias)), dl.gdn_a); // [32, 7]
                ggml_tensor * g_4d  = ggml_reshape_4d(ctx0, g_val, 1, 32, B, 1);
                ggml_tensor * b_4d  = ggml_reshape_4d(ctx0, ggml_sigmoid(ctx0, b_lin), 1, 32, B, 1);

                // Keep both L2_NORM ops adjacent to GATED_DELTA_NET so HTP_FUSE_L2_NORM_GDN fuses them.
                ggml_build_forward_expand(gf, g_4d);
                ggml_build_forward_expand(gf, b_4d);
                ggml_build_forward_expand(gf, v_4d);
                ggml_tensor * q_l2  = ggml_l2_norm(ctx0, ggml_reshape_4d(ctx0, q_conv, 128, 16, B, 1), eps);
                ggml_tensor * k_l2  = ggml_l2_norm(ctx0, ggml_reshape_4d(ctx0, k_raw,  128, 16, B, 1), eps);

                ggml_tensor * gdn_res = ggml_gated_delta_net(ctx0, q_l2, k_l2, v_4d, g_4d, b_4d, s0, /*K=*/1);
                // First 128*32*B floats are attn_out; discard trailing new_state (target s0 untouched)
                gdn_o = ggml_view_4d(ctx0, gdn_res, 128, 32, B, 1,
                        128 * sizeof(float), 128 * 32 * sizeof(float), 128 * 32 * B * sizeof(float), 0);
            }

            // NOTE: DSpine2 GDN reader uses sigmoid(z), NOT silu(z)!
            ggml_tensor * o_gated = ggml_mul(ctx0, build_rms_norm_w(ctx0, gdn_o, dl.gdn_norm, eps), ggml_sigmoid(ctx0, z));
            ggml_tensor * go      = ggml_mul_mat(ctx0, dl.gdn_out_proj, ggml_reshape_2d(ctx0, o_gated, 4096, B)); // [H, B]

            // CLSM dynamic gate: ao += go * (base_scale + 0.5 * tanh(gate_up(silu(h_down(hn_conv) + s_down(qsa_stats) + b))))
            ggml_tensor * lat_h = ggml_mul_mat(ctx0, dl.clsm_h_down, hn_conv);
            ggml_tensor * lat_s = ggml_add(ctx0, ggml_mul_mat(ctx0, dl.clsm_s_down, qsa_stats), dl.clsm_s_down_b);
            ggml_tensor * lat_g = ggml_silu(ctx0, ggml_add(ctx0, lat_h, lat_s));
            ggml_tensor * dyn_g = ggml_mul_mat(ctx0, dl.clsm_gate_up, lat_g);
            ggml_tensor * gate_c = ggml_add(ctx0, ggml_scale(ctx0, ggml_tanh(ctx0, dyn_g), 0.5f), dl.clsm_base_scale);
            ao = ggml_add(ctx0, ao, ggml_mul(ctx0, go, gate_c));
        }

        // 2C. Finish Attn Conv + Residual + Post-Attn RMSNorm -> MLP Conv + Dense SwiGLU + Finish MLP Conv
        ggml_tensor * ao_fin  = build_dspine_conv2(*this, ao, ak, layer.dflash_attn_conv_base, 1);
        h                     = ggml_add(ctx0, res_attn, ao_fin);
        hn                    = build_rms_norm_w(ctx0, h, layer.ffn_norm, eps);

        ggml_tensor * res_mlp = h;
        ggml_tensor * mk      = ggml_mul_mat(ctx0, layer.dflash_ffn_conv_proj, hn);
        ggml_tensor * mlp_in  = build_dspine_conv2(*this, hn, mk, layer.dflash_ffn_conv_base, 0);

        ggml_tensor * mlp_act = ggml_mul(ctx0,
                ggml_silu(ctx0, ggml_mul_mat(ctx0, layer.ffn_gate, mlp_in)),
                ggml_mul_mat(ctx0, layer.ffn_up, mlp_in));
        ggml_tensor * mo      = ggml_mul_mat(ctx0, layer.ffn_down, mlp_act);
        ggml_tensor * mo_fin  = build_dspine_conv2(*this, mo, mk, layer.dflash_ffn_conv_base, 1);
        h                     = ggml_add(ctx0, res_mlp, mo_fin);

        const bool is_last        = (li == n_layer - 1);
        const bool has_bridge_hop = (!no_bridge) && (!is_last) && (li < (int) hparams.dspine_bridge_hops);

        if (has_bridge_hop) {
            // 2D. Inter-Layer QSP-Bridge Hop (L0->L1 .. L3->L4)
            ggml_tensor * h_snd  = ggml_cont(ctx0, ggml_view_2d(ctx0, h, H, S_snd, h->nb[1], 0)); // [H, 6]
            ggml_tensor * hq_n   = build_rms_norm_w(ctx0, h_snd, dl.bridge_read_norm, eps);        // [H, 6]
            ggml_tensor * v_act  = ggml_mul(ctx0,
                    ggml_silu(ctx0, ggml_mul_mat(ctx0, dl.bridge_read_gate, hq_n)),
                    ggml_mul_mat(ctx0, dl.bridge_read_down, hq_n)); // [384, 6]
            ggml_tensor * r_sc   = ggml_view_1d(ctx0, ds.bridge_read_res_scale, 1, (size_t) li * sizeof(float));
            ggml_tensor * h_q    = ggml_add(ctx0, hq_n, ggml_mul(ctx0, ggml_mul_mat(ctx0, dl.bridge_read_up, v_act), r_sc)); // [H, 6]

            // Core logits [8192, 6] + Dynamic top-2 cluster logits [512, 6]
            ggml_tensor * logits_core = ggml_mul_mat(ctx0, lm_core, h_q); // [8192, 6]
            ggml_tensor * c_logits    = ggml_mul_mat(ctx0, dl.bridge_router, h_q); // [1024, 6]
            ggml_tensor * top_c       = ggml_top_k(ctx0, c_logits, (int) top_c_k); // I32 [2, 6]
            ggml_tensor * top_c_1d    = ggml_reshape_1d(ctx0, top_c, top_c_k * S_snd);

            // Gather dynamic cluster token IDs [256, 2*6] -> [512, 6] and additive novelty mask [512, 6]
            ggml_tensor * dyn_ids_raw = ggml_get_rows(ctx0, ds.bridge_cluster_toks, top_c_1d); // I32 [256, 12]
            ggml_tensor * dyn_ids_1d  = ggml_reshape_1d(ctx0, dyn_ids_raw, k_dyn * S_snd);
            ggml_tensor * dyn_msk     = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, ds.bridge_cluster_mask, top_c_1d), k_dyn, S_snd);

            ggml_tensor * dyn_lm      = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, lm_head_full, dyn_ids_1d), H, k_dyn, S_snd);
            ggml_tensor * h_q_3d      = ggml_reshape_3d(ctx0, h_q, H, 1, S_snd);
            ggml_tensor * logits_dyn  = ggml_add(ctx0,
                    ggml_reshape_2d(ctx0, ggml_mul_mat(ctx0, dyn_lm, h_q_3d), k_dyn, S_snd),
                    dyn_msk); // [512, 6]

            // Joint online softmax with learned inverse temperature beta = 0.5 + 11.5 * sigmoid(raw_inv_temp[li])
            ggml_tensor * raw_t  = ggml_view_1d(ctx0, ds.bridge_raw_inv_temp, 1, (size_t) li * sizeof(float));
            ggml_tensor * beta_t = ggml_scale_bias(ctx0, ggml_sigmoid(ctx0, raw_t), 11.5f, 0.5f); // [1]
            ggml_tensor * logits_all = ggml_mul(ctx0, ggml_concat(ctx0, logits_core, logits_dyn, 0), beta_t); // [8704, 6]
            ggml_tensor * p_all      = ggml_soft_max(ctx0, logits_all); // [8704, 6]

            ggml_tensor * p_core = ggml_cont(ctx0, ggml_view_2d(ctx0, p_all, core_k, S_snd, p_all->nb[1], 0));
            ggml_tensor * p_dyn  = ggml_cont(ctx0, ggml_view_2d(ctx0, p_all, k_dyn,  S_snd, p_all->nb[1], (size_t) core_k * sizeof(float)));

            // Expected next-token embedding e_pred = p_core @ emb_core + sum_k p_dyn[k] * emb[dyn_ids[k]]
            ggml_tensor * e_core   = ggml_mul_mat(ctx0, emb_core_t, p_core); // [H, 6]
            ggml_tensor * dyn_emb  = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, tok_embd, dyn_ids_1d), H, k_dyn, S_snd);
            ggml_tensor * dyn_et   = ggml_cont(ctx0, ggml_transpose(ctx0, dyn_emb)); // [k_dyn, H, 6]
            ggml_tensor * e_dyn    = ggml_reshape_2d(ctx0, ggml_mul_mat(ctx0, dyn_et, ggml_reshape_3d(ctx0, p_dyn, k_dyn, 1, S_snd)), H, S_snd);
            ggml_tensor * e_pred   = ggml_add(ctx0, e_core, e_dyn); // [H, 6]

            ggml_tensor * e_in_7 = ggml_concat(ctx0, raw_e_a, e_pred, 1); // [H, 7]
            e_in_last = e_in_7;

            // 8-Head Causal ALiBi Spine + Recurrent Gate
            ggml_tensor * en_7 = build_rms_norm_w(ctx0, e_in_7, dl.bridge_emb_norm,   eps); // [H, 7]
            ggml_tensor * hn_7 = build_rms_norm_w(ctx0, h,      dl.bridge_state_norm, eps); // [H, 7]

            ggml_tensor * q_p    = ggml_mul_mat(ctx0, ds.bridge_pfx_q,  hn_7); // [512, 7]
            ggml_tensor * gq_p   = ggml_mul_mat(ctx0, ds.bridge_gate_q, hn_7); // [512, 7]
            ggml_tensor * ctx_r  = ggml_mul_mat(ctx0, dl.bridge_ctx_mod, hn_7); // [512, 7]

            ggml_tensor * k_p    = ggml_mul_mat(ctx0, ds.bridge_pfx_k,  en_7); // [512, 7]
            ggml_tensor * v_p    = ggml_mul_mat(ctx0, ds.bridge_pfx_v,  en_7); // [512, 7]
            ggml_tensor * adj_v  = ggml_mul_mat(ctx0, ds.bridge_adj_v,  en_7); // [512, 7]
            ggml_tensor * ge_p   = ggml_mul_mat(ctx0, ds.bridge_gate_e, en_7); // [512, 7]
            ggml_tensor * e_lat  = ggml_mul_mat(ctx0, dl.bridge_steer_e, en_7); // [512, 7]

            ggml_tensor * qp_3d  = ggml_permute(ctx0, ggml_reshape_3d(ctx0, q_p, qsp_hd, qsp_nh, B), 0, 2, 1, 3); // [64, 7, 8]
            ggml_tensor * kp_3d  = ggml_permute(ctx0, ggml_reshape_3d(ctx0, k_p, qsp_hd, qsp_nh, B), 0, 2, 1, 3); // [64, 7, 8]
            ggml_tensor * vp_3d  = ggml_permute(ctx0, ggml_reshape_3d(ctx0, v_p, qsp_hd, qsp_nh, B), 0, 2, 1, 3); // [64, 7, 8]
            ggml_tensor * vp_t   = ggml_cont(ctx0, ggml_transpose(ctx0, vp_3d)); // [7, 64, 8]

            ggml_tensor * sp_sc  = ggml_add(ctx0, ggml_scale(ctx0, ggml_mul_mat(ctx0, kp_3d, qp_3d), 0.125f), inp->t_qsp_alibi);
            ggml_tensor * sp_pr  = ggml_soft_max(ctx0, sp_sc); // [7, 7, 8]
            ggml_tensor * agg_v  = ggml_reshape_2d(ctx0,
                    ggml_cont(ctx0, ggml_permute(ctx0, ggml_mul_mat(ctx0, vp_t, sp_pr), 0, 2, 1, 3)),
                    spine_dim, B); // [512, 7]

            ggml_tensor * g_bias = ggml_view_1d(ctx0, ds.bridge_gate_biases, spine_dim, (size_t) li * ds.bridge_gate_biases->nb[1]);
            ggml_tensor * gate_s = ggml_sigmoid(ctx0, ggml_add(ctx0, ggml_add(ctx0, gq_p, ge_p), g_bias));
            ggml_tensor * msg    = ggml_mul(ctx0, gate_s, ggml_add(ctx0, agg_v, adj_v)); // [512, 7]

            if (li > 0 && u_spine != nullptr) {
                ggml_tensor * r_bias = ggml_view_1d(ctx0, ds.bridge_rec_biases, spine_dim, (size_t) (li - 1) * ds.bridge_rec_biases->nb[1]);
                u_spine = ggml_add(ctx0, ggml_mul(ctx0, u_spine, ggml_sigmoid(ctx0, r_bias)), msg);
            } else {
                u_spine = msg;
            }

            ggml_tensor * ctx_m   = ggml_tanh(ctx0, ctx_r);
            ggml_tensor * u_mod   = ggml_mul(ctx0, u_spine, ggml_scale_bias(ctx0, ctx_m, 1.0f, 1.0f)); // [512, 7]
            ggml_tensor * wp_out  = ggml_mul_mat(ctx0, dl.bridge_write_proj, u_mod); // [H, 7]

            // RMS-scaled writeback + next layer ctx_delta + next layer input_layernorm
            ggml_tensor * h_sqm   = ggml_scale(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, h)), 1.0f / (float) H);
            ggml_tensor * h_rms   = ggml_sqrt(ctx0, ggml_clamp(ctx0, h_sqm, 1.0e-30f, 1.0e30f)); // [1, 7]
            ggml_tensor * w_sc    = ggml_view_1d(ctx0, ds.bridge_write_scale, 1, (size_t) li * sizeof(float));
            h = ggml_add(ctx0, h, ggml_mul(ctx0, ggml_mul(ctx0, wp_out, h_rms), w_sc));
            h = ggml_add(ctx0, h, ctx_deltas[li + 1]);
            hn = build_rms_norm_w(ctx0, h, model.layers[li + 1].attn_norm, eps);

            // Next layer query steering
            ggml_tensor * st_in = ggml_concat(ctx0, e_lat, u_spine, 0); // [1024, 7]
            ggml_tensor * st_sc = ggml_view_1d(ctx0, ds.bridge_steer_scale, 1, (size_t) li * sizeof(float));
            q_steer = ggml_mul(ctx0, ggml_mul_mat(ctx0, dl.bridge_steer_out, st_in), st_sc); // [H, 7]
        } else if (!is_last) {
            h  = ggml_add(ctx0, h, ctx_deltas[li + 1]);
            hn = build_rms_norm_w(ctx0, h, model.layers[li + 1].attn_norm, eps);
        } else {
            hn = build_rms_norm_w(ctx0, h, model.output_norm, eps);
        }
    }

    ggml_tensor * h_raw = hn; // [H, B]
    if (params.dspine_capture_debug) {
        ggml_set_output(h_raw);
        res->t_dspine_h_raw = h_raw;
        ggml_build_forward_expand(gf, h_raw);
    }

    // --- 3. Pass-1 LM-Head (Full or Optional Shortlist) ---
    ggml_tensor * p1_logits = ggml_mul_mat(ctx0, lm_head_p1, h_raw); // [V_head, B]
    if (params.dspine_capture_debug) {
        ggml_set_output(p1_logits);
        res->t_dspine_p1_logits = p1_logits;
        ggml_build_forward_expand(gf, p1_logits);
    }

    if (tail_steps == 0) {
        if (use_selector) {
            // CLSM-DFlash direct host Markov / Prefix-Recurrent Selector: keep only TOP_K + GET_ROWS(unary)
            // + selector_hidden on the draft device (zero HTP->CPU graph split), and run the 7-step
            // greedy walk directly on host CPU in <0.2 ms.
            const int64_t raw_top_k = params.dspine_sel_topk > 0 ? (int64_t) params.dspine_sel_topk : (int64_t) hparams.dflash_selector_top_k;
            const int64_t top_k = std::clamp<int64_t>(raw_top_k > 0 ? raw_top_k : 16, 1, p1_logits->ne[0]);
            ggml_tensor * sel_cand    = ggml_top_k(ctx0, p1_logits, (int) top_k); // I32 [top_k, B]
            ggml_tensor * logits_rows = ggml_reshape_3d(ctx0, p1_logits, 1, p1_logits->ne[0], B);
            ggml_tensor * sel_unary   = ggml_get_rows(ctx0, logits_rows, sel_cand); // F32 [1, top_k, B]
            ggml_tensor * sel_gate    = ggml_mul_mat(ctx0, model.dflash_selector_hidden, h_raw); // F32 [rank, B]

            ggml_set_output(sel_cand);
            ggml_set_output(sel_unary);
            ggml_set_output(sel_gate);
            res->t_dspine_sel_cand  = sel_cand;
            res->t_dspine_sel_unary = sel_unary;
            res->t_dspine_sel_gate  = sel_gate;
            ggml_build_forward_expand(gf, sel_cand);
            ggml_build_forward_expand(gf, sel_unary);
            ggml_build_forward_expand(gf, sel_gate);
            res->add_input(std::move(inp));
            return;
        }

        ggml_tensor * p1_argmax_local = ggml_argmax(ctx0, p1_logits); // I32 [B]
        ggml_tensor * p1_out = p1_argmax_local;
        // When shortlist_ids is on host CPU, export the 7 local argmax indices directly (28 B)
        // and map via shortlist_ids on host to avoid an HTP->CPU graph split.
        if (sl_ids != nullptr && !dspine_host_table_readable(sl_ids)) {
            ggml_tensor * sl_2d = ggml_reshape_2d(ctx0, sl_ids, 1, sl_ids->ne[0]);
            p1_out = ggml_reshape_1d(ctx0, ggml_get_rows(ctx0, sl_2d, p1_argmax_local), B);
        }
        ggml_set_output(p1_out);
        res->t_dspine_tokens = p1_out;
        ggml_build_forward_expand(gf, p1_out);
        res->add_input(std::move(inp));
        return;
    }

    ggml_tensor * p1_argmax_local = ggml_argmax(ctx0, p1_logits); // I32 [B]
    ggml_tensor * p1_argmax = p1_argmax_local;
    if (sl_ids != nullptr) {
        ggml_tensor * sl_2d = ggml_reshape_2d(ctx0, sl_ids, 1, sl_ids->ne[0]);
        p1_argmax = ggml_reshape_1d(ctx0, ggml_get_rows(ctx0, sl_2d, p1_argmax_local), B);
    }

    // Extract top-K_cand candidate local indices per slot (in [0, V_head - 1])
    const int64_t k_eff = std::min<int64_t>(k_cand, p1_logits->ne[0]);
    ggml_tensor * p1_cand_local = ggml_top_k(ctx0, p1_logits, (int) k_eff); // I32 [k_eff, B]
    ggml_tensor * sl_2d = (sl_ids != nullptr)
            ? ggml_reshape_2d(ctx0, sl_ids, 1, sl_ids->ne[0])
            : nullptr;

    // Check whether lm_head_p1's buffer supports GET_ROWS directly (e.g. true on Hexagon HTP tiled
    // Q4_0 and flat CPU buffers; false on CPU_REPACK extra buffer types which only support MUL_MAT).
    auto tensor_supports_get_rows = [](ggml_tensor * w) -> bool {
        if (w == nullptr || w->buffer == nullptr) {
            return w != nullptr;
        }
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(w->buffer);
        ggml_backend_dev_t dev = buft ? ggml_backend_buft_get_device(buft) : nullptr;
        if (dev == nullptr) {
            return true;
        }
        ggml_tensor dummy_idx = {};
        dummy_idx.type  = GGML_TYPE_I32;
        dummy_idx.ne[0] = 1; dummy_idx.ne[1] = 1; dummy_idx.ne[2] = 1; dummy_idx.ne[3] = 1;
        dummy_idx.nb[0] = sizeof(int32_t);
        dummy_idx.nb[1] = sizeof(int32_t);
        dummy_idx.nb[2] = sizeof(int32_t);
        dummy_idx.nb[3] = sizeof(int32_t);

        ggml_tensor dummy_op = {};
        dummy_op.op     = GGML_OP_GET_ROWS;
        dummy_op.type   = GGML_TYPE_F32;
        dummy_op.ne[0]  = w->ne[0]; dummy_op.ne[1] = 1; dummy_op.ne[2] = 1; dummy_op.ne[3] = 1;
        dummy_op.nb[0]  = sizeof(float);
        dummy_op.nb[1]  = (size_t) w->ne[0] * sizeof(float);
        dummy_op.nb[2]  = dummy_op.nb[1];
        dummy_op.nb[3]  = dummy_op.nb[1];
        dummy_op.src[0] = w;
        dummy_op.src[1] = &dummy_idx;
        return ggml_backend_dev_supports_op(dev, &dummy_op);
    };

    const bool use_p1_for_tail = (sl_2d != nullptr) && tensor_supports_get_rows(lm_head_p1);
    ggml_tensor * p1_cand_global = nullptr;
    if (sl_2d != nullptr && !use_p1_for_tail) {
        p1_cand_global = ggml_reshape_2d(ctx0,
                ggml_get_rows(ctx0, sl_2d, ggml_reshape_1d(ctx0, p1_cand_local, k_eff * B)),
                k_eff, B);
    }

    // --- 4. CausalTailCorrector Walk (0..tail_steps-1) ---
    // When a shortlist head supports GET_ROWS (e.g. Hexagon HTP tiled Q4_0), all Pass-1 top-K
    // candidate scoring and s > 0 feedback read lm_head_p1 via local indices with zero hops to
    // lm_head_full. When lm_head_p1 is in a MUL_MAT-only buffer (e.g. CPU_REPACK), fall back cleanly
    // to lm_head_full via mapped global IDs.
    const bool use_innov = (u_spine != nullptr && e_in_last != nullptr);
    ggml_tensor * cur_tok   = inp->t_anc_tok; // I32 [1] (global vocab ID)
    ggml_tensor * cur_local = nullptr;        // I32 [1] (local index into lm_head_p1 for s > 0)
    ggml_tensor * w_anc     = ggml_get_rows(ctx0, lm_head_full, inp->t_anc_tok); // [H, 1]
    ggml_tensor * k_hist    = nullptr;        // [tail_hd, s+1, tail_nh]
    ggml_tensor * v_hist    = nullptr;        // [tail_hd, s+1, tail_nh]
    ggml_tensor * out_cat   = nullptr;        // I32 [B]

    for (int32_t s = 0; s < tail_steps; ++s) {
        ggml_tensor * hs = ggml_cont(ctx0, ggml_view_2d(ctx0, h_raw, H, 1, h_raw->nb[1], (size_t) s * h_raw->nb[1]));
        ggml_tensor * e  = (s == 0) ? raw_e_a : ggml_get_rows(ctx0, tok_embd, cur_tok); // [H, 1]
        ggml_tensor * w  = (s == 0) ? w_anc
                : (use_p1_for_tail ? ggml_get_rows(ctx0, lm_head_p1, cur_local)
                                   : ggml_get_rows(ctx0, lm_head_full, cur_tok)); // [H, 1]

        ggml_tensor * h_base = hs;
        if (use_innov) {
            ggml_tensor * eh     = ggml_cont(ctx0, ggml_view_2d(ctx0, e_in_last, H, 1, e_in_last->nb[1], (size_t) s * e_in_last->nb[1]));
            ggml_tensor * us     = ggml_cont(ctx0, ggml_view_2d(ctx0, u_spine, spine_dim, 1, u_spine->nb[1], (size_t) s * u_spine->nb[1]));
            ggml_tensor * diff_n = build_rms_norm_w(ctx0, ggml_sub(ctx0, e, eh), ds.bridge_innov_norm, eps);
            ggml_tensor * us_n   = build_rms_norm_w(ctx0, us,                    ds.bridge_spine_norm, eps);
            ggml_tensor * in_lat = ggml_silu(ctx0, ggml_mul_mat(ctx0, ds.bridge_innov_down, ggml_concat(ctx0, diff_n, us_n, 0)));
            h_base = ggml_add(ctx0, hs, ggml_mul_mat(ctx0, ds.bridge_innov_up, in_lat));
        }

        ggml_tensor * hn_s = build_rms_norm_w(ctx0, h_base, ds.tail_h_norm,     eps);
        ggml_tensor * en_s = build_rms_norm_w(ctx0, e,      ds.tail_embed_norm, eps);
        ggml_tensor * wn_s = build_rms_norm_w(ctx0, w,      ds.tail_lm_norm,    eps);
        ggml_tensor * tcat = ggml_concat(ctx0, ggml_concat(ctx0, hn_s, en_s, 0), wn_s, 0); // [3*H, 1]

        ggml_tensor * sw_act = ggml_mul(ctx0,
                ggml_silu(ctx0, ggml_mul_mat(ctx0, ds.tail_gate_proj, tcat)),
                ggml_mul_mat(ctx0, ds.tail_up_proj, tcat));
        ggml_tensor * sw_del = ggml_mul_mat(ctx0, ds.tail_down_proj, sw_act); // [H, 1]

        ggml_tensor * m_s  = ggml_add(ctx0, h_base, sw_del); // [H, 1]
        ggml_tensor * mn_s = build_rms_norm_w(ctx0, m_s, ds.tail_pfx_norm, eps); // [H, 1]

        ggml_tensor * qt = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, ds.tail_pfx_q, mn_s), tail_hd, 1, tail_nh);
        ggml_tensor * kt = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, ds.tail_pfx_k, mn_s), tail_hd, 1, tail_nh);
        ggml_tensor * vt = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, ds.tail_pfx_v, mn_s), tail_hd, 1, tail_nh);

        k_hist = k_hist ? ggml_concat(ctx0, k_hist, kt, 1) : kt;
        v_hist = v_hist ? ggml_concat(ctx0, v_hist, vt, 1) : vt;

        ggml_tensor * ao_t = nullptr;
        if (s == 0) {
            ao_t = ggml_reshape_2d(ctx0, vt, H, 1);
        } else {
            const float t_scale = 1.0f / std::sqrt((float) tail_hd); // 0.08838834764831845
            ggml_tensor * sc_t  = ggml_scale(ctx0, ggml_mul_mat(ctx0, k_hist, qt), t_scale); // [s+1, 1, tail_nh]
            ggml_tensor * ab_s  = ggml_cont(ctx0, ggml_view_3d(ctx0, inp->t_tail_alibi, s + 1, 1, tail_nh,
                    inp->t_tail_alibi->nb[1], inp->t_tail_alibi->nb[2], (size_t) s * inp->t_tail_alibi->nb[1]));
            ggml_tensor * p_t   = ggml_soft_max(ctx0, ggml_add(ctx0, sc_t, ab_s)); // [s+1, 1, tail_nh]
            ggml_tensor * vh_t  = ggml_cont(ctx0, ggml_transpose(ctx0, v_hist));   // [s+1, tail_hd, tail_nh]
            ao_t = ggml_reshape_2d(ctx0, ggml_mul_mat(ctx0, vh_t, p_t), H, 1);
        }

        ggml_tensor * pfx_del = ggml_mul_mat(ctx0, ds.tail_pfx_o, ao_t); // [H, 1]
        ggml_tensor * fin_h   = ggml_add(ctx0, m_s, pfx_del);            // [H, 1]

        ggml_tensor * cand_src  = use_p1_for_tail ? lm_head_p1 : lm_head_full;
        ggml_tensor * cand_pool = (sl_2d != nullptr && !use_p1_for_tail) ? p1_cand_global : p1_cand_local;
        ggml_tensor * cids_s    = ggml_cont_1d(ctx0, ggml_view_2d(ctx0, cand_pool, k_eff, 1,
                cand_pool->nb[1], (size_t) s * cand_pool->nb[1]), k_eff); // I32 [k_eff]
        ggml_tensor * cand_w  = ggml_get_rows(ctx0, cand_src, cids_s);    // [H, k_eff]
        ggml_tensor * cand_sc = ggml_mul_mat(ctx0, cand_w, fin_h);        // [k_eff, 1]
        ggml_tensor * best_i  = ggml_argmax(ctx0, cand_sc);               // I32 [1]
        ggml_tensor * best_p  = ggml_reshape_1d(ctx0,
                ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, cids_s, 1, k_eff), best_i), 1); // I32 [1]
        ggml_tensor * best_t  = use_p1_for_tail
                ? ggml_reshape_1d(ctx0, ggml_get_rows(ctx0, sl_2d, best_p), 1)
                : best_p; // I32 [1]

        cur_local = use_p1_for_tail ? best_p : nullptr;
        cur_tok   = best_t;
        out_cat   = out_cat ? ggml_concat(ctx0, out_cat, best_t, 0) : best_t;
    }

    // Any remaining slots beyond tail_steps keep Pass-1 argmax (exact match to ablation hook)
    if (tail_steps < (int32_t) B) {
        ggml_tensor * rem = ggml_cont_1d(ctx0,
                ggml_view_1d(ctx0, p1_argmax, B - tail_steps, (size_t) tail_steps * sizeof(int32_t)),
                B - tail_steps);
        out_cat = out_cat ? ggml_concat(ctx0, out_cat, rem, 0) : rem;
    }

    ggml_set_output(out_cat);
    res->t_dspine_tokens = out_cat;
    ggml_build_forward_expand(gf, out_cat);

    res->add_input(std::move(inp));
}

// ===========================================================================
// Public C++ API (declared in llama-ext.h)
// ===========================================================================

bool llama_model_is_dspine(const struct llama_model * model) {
    return model != nullptr && model->arch == LLM_ARCH_DSPINE;
}

bool llama_model_dspine_has_selector(const struct llama_model * model) {
    return llama_model_is_dspine(model) &&
           model->dflash_selector_hidden != nullptr &&
           model->dflash_selector_prev != nullptr &&
           model->dflash_selector_next != nullptr;
}

int32_t llama_model_dspine_num_proposals(const struct llama_model * model) {
    if (!llama_model_is_dspine(model)) {
        return 0;
    }
    return std::max<int32_t>(1, (int32_t) model->hparams.dflash_block_size - 1);
}

const int32_t * llama_model_dspine_qsa_target_layers(const struct llama_model * model, uint32_t * out_n) {
    if (!llama_model_is_dspine(model)) {
        if (out_n) *out_n = 0;
        return nullptr;
    }
    if (out_n) *out_n = (uint32_t) model->dspine.qsa_target_layers.size();
    return model->dspine.qsa_target_layers.data();
}

const int32_t * llama_model_dspine_gdn_target_layers(const struct llama_model * model, uint32_t * out_n) {
    if (!llama_model_is_dspine(model)) {
        if (out_n) *out_n = 0;
        return nullptr;
    }
    if (out_n) *out_n = (uint32_t) model->dspine.gdn_target_layers.size();
    return model->dspine.gdn_target_layers.data();
}

bool llama_context::dspine_ensure_core_cache(const llama_model * model_tgt) {
    auto & st = dspine_step_state;
    const auto & ds = model.dspine;
    if (!model_tgt || !model_tgt->tok_embd || !model_tgt->output || !ds.bridge_core_ids) {
        return false;
    }

    // Determine desired persistent core dtype:
    // - Quantized drafts (e.g. Q4_0) default to Q4_0 (~18 MiB total for lm_core + emb_core_t, 7x less DDR BW than F32)
    // - Full-precision drafts (F16/BF16/F32) default to F16 (~64 MiB total, exact F16 parity)
    // - LLAMA_DSPINE_CORE_TYPE=off|f16|q8_0|q4_0 overrides cleanly for A/B benchmarking.
    ensure_dspine_env_loaded(st);
    const ggml_type wq_type = (!model.layers.empty() && model.layers[0].wq) ? model.layers[0].wq->type : GGML_TYPE_F16;
    const bool draft_is_fp = (wq_type == GGML_TYPE_F16 || wq_type == GGML_TYPE_BF16 || wq_type == GGML_TYPE_F32);
    ggml_type want_type = draft_is_fp ? GGML_TYPE_F16 : GGML_TYPE_Q4_0;

    if (st.env_cfg.core_cache_off) {
        if (st.t_lm_core != nullptr || st.core_buf != nullptr) {
            synchronize();
            graph_cache_invalidate();
        }
        st.t_lm_core      = nullptr;
        st.t_emb_core_t   = nullptr;
        st.core_buf.reset();
        st.core_ctx.reset();
        st.core_tgt_model = nullptr;
        st.core_type      = GGML_TYPE_COUNT;
        return false;
    }
    if (st.env_cfg.core_type_ovr != GGML_TYPE_COUNT) {
        want_type = st.env_cfg.core_type_ovr;
    }

    if (st.t_lm_core != nullptr && st.t_emb_core_t != nullptr &&
        st.core_tgt_model == model_tgt && st.core_type == want_type) {
        return true;
    }

    const int64_t t_start = ggml_time_us();
    const int64_t H       = model.hparams.n_embd;
    const int64_t core_k  = ds.bridge_core_ids->ne[0];

    // Materialize lm_core [H, core_k] and emb_core_t [core_k, H] once via a short-lived local
    // ggml_backend_sched so the ~192 MiB F32 scratch is freed immediately on return instead of
    // permanently high-water-marking ctx_dft->sched's compute buffer.
    synchronize();

    std::vector<float> lm_host((size_t) H * (size_t) core_k);
    std::vector<float> emb_t_host((size_t) core_k * (size_t) H);
    {
        ggml_backend_sched_ptr tmp_sched(ggml_backend_sched_new(
                backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(),
                32, /*parallel=*/ false, /*op_offload=*/ false));
        if (!tmp_sched) {
            LLAMA_LOG_WARN("%s: failed to create temporary scheduler for persistent core tables\n", __func__);
            return false;
        }

        const size_t meta_bytes = ggml_tensor_overhead() * 16 + ggml_graph_overhead_custom(16, false);
        std::vector<uint8_t> meta_buf(meta_bytes);
        ggml_init_params init_p = { meta_buf.size(), meta_buf.data(), /*no_alloc=*/ true };
        ggml_context_ptr tmp_ctx(ggml_init(init_p));
        if (!tmp_ctx) {
            return false;
        }

        ggml_tensor * src_emb = (st.t_tok_embd_dev != nullptr) ? st.t_tok_embd_dev : model_tgt->tok_embd;
        ggml_cgraph * gf = ggml_new_graph_custom(tmp_ctx.get(), 16, false);
        ggml_tensor * lm_f32    = ggml_get_rows(tmp_ctx.get(), model_tgt->output, ds.bridge_core_ids); // [H, core_k]
        ggml_tensor * emb_f32   = ggml_get_rows(tmp_ctx.get(), src_emb,           ds.bridge_core_ids); // [H, core_k]
        ggml_tensor * emb_t_f32 = ggml_cont(tmp_ctx.get(), ggml_transpose(tmp_ctx.get(), emb_f32));    // [core_k, H]
        ggml_set_output(lm_f32);
        ggml_set_output(emb_t_f32);
        ggml_build_forward_expand(gf, lm_f32);
        ggml_build_forward_expand(gf, emb_t_f32);

        if (!ggml_backend_sched_alloc_graph(tmp_sched.get(), gf)) {
            LLAMA_LOG_WARN("%s: failed to allocate helper graph for persistent core tables; falling back to per-step gather\n", __func__);
            return false;
        }

        if (backend_cpu != nullptr) {
            auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
            auto * set_n_threads = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
            if (set_n_threads) {
                set_n_threads(backend_cpu, cparams.n_threads);
            }
        }

        const ggml_status status = ggml_backend_sched_graph_compute(tmp_sched.get(), gf);
        ggml_backend_sched_synchronize(tmp_sched.get());
        if (status != GGML_STATUS_SUCCESS) {
            LLAMA_LOG_WARN("%s: helper graph compute failed (%d); falling back to per-step gather\n", __func__, (int) status);
            return false;
        }

        ggml_backend_tensor_get(lm_f32,    lm_host.data(),    0, lm_host.size()    * sizeof(float));
        ggml_backend_tensor_get(emb_t_f32, emb_t_host.data(), 0, emb_t_host.size() * sizeof(float));
    }

    // Allocate persistent device weight tensors on the draft layer-0 backend (auto-repacked on Hexagon HTP)
    ggml_backend_dev_t dev = model.dev_layer(0);
    ggml_backend_buffer_type_t buft = dev
        ? ggml_backend_dev_buffer_type(dev)
        : ((!model.layers.empty() && model.layers[0].wq && model.layers[0].wq->buffer)
            ? ggml_backend_buffer_get_type(model.layers[0].wq->buffer)
            : ggml_backend_cpu_buffer_type());

    if (st.t_lm_core != nullptr || st.core_buf != nullptr) {
        graph_cache_invalidate();
    }
    st.t_lm_core    = nullptr;
    st.t_emb_core_t = nullptr;
    st.core_buf.reset();
    st.core_ctx.reset();

    ggml_init_params core_init = { ggml_tensor_overhead() * 4, nullptr, /*no_alloc=*/ true };
    st.core_ctx.reset(ggml_init(core_init));
    if (!st.core_ctx) {
        return false;
    }

    ggml_tensor * t_lm  = ggml_new_tensor_2d(st.core_ctx.get(), want_type, H, core_k);
    ggml_tensor * t_emb = ggml_new_tensor_2d(st.core_ctx.get(), want_type, core_k, H);
    ggml_set_name(t_lm,  "dspine.bridge_lm_core");
    ggml_set_name(t_emb, "dspine.bridge_emb_core_t");

    st.core_buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(st.core_ctx.get(), buft));
    if (!st.core_buf) {
        st.core_ctx.reset();
        LLAMA_LOG_WARN("%s: failed to allocate persistent core buffer on %s\n", __func__, ggml_backend_buft_name(buft));
        return false;
    }

    auto upload_converted = [&](ggml_tensor * dst, const std::vector<float> & src, int64_t nrows, int64_t ncols) {
        if (want_type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> tmp(src.size());
            for (size_t i = 0; i < src.size(); ++i) {
                tmp[i] = ggml_fp32_to_fp16(src[i]);
            }
            ggml_backend_tensor_set(dst, tmp.data(), 0, tmp.size() * sizeof(ggml_fp16_t));
        } else {
            const size_t nbytes = ggml_row_size(want_type, ncols) * (size_t) nrows;
            std::vector<uint8_t> qbuf(nbytes);
            ggml_quantize_chunk(want_type, src.data(), qbuf.data(), 0, nrows, ncols, nullptr);
            ggml_backend_tensor_set(dst, qbuf.data(), 0, nbytes);
        }
    };

    upload_converted(t_lm,  lm_host,    core_k, H);
    upload_converted(t_emb, emb_t_host, H, core_k);

    st.t_lm_core      = t_lm;
    st.t_emb_core_t   = t_emb;
    st.core_tgt_model = model_tgt;
    st.core_type      = want_type;

    const double mb = (double) ggml_backend_buffer_get_size(st.core_buf.get()) / (1024.0 * 1024.0);
    const double ms = (double) (ggml_time_us() - t_start) / 1000.0;
    LLAMA_LOG_INFO("%s: materialized persistent lm_core [%" PRId64 ", %" PRId64 "] + emb_core_t [%" PRId64 ", %" PRId64 "] "
            "(type=%s, buft=%s, %.2f MiB) in %.1f ms\n",
            __func__, H, core_k, core_k, H, ggml_type_name(want_type), ggml_backend_buft_name(buft), mb, ms);
    return true;
}

bool llama_context::dspine_ensure_tok_embd_dev(const llama_model * model_tgt) {
    auto & st = dspine_step_state;
    if (!model_tgt || !model_tgt->tok_embd) {
        return false;
    }

    ensure_dspine_env_loaded(st);
    if (!st.env_cfg.emb_on_dev) {
        if (st.t_tok_embd_dev != nullptr || st.emb_buf != nullptr) {
            synchronize();
            graph_cache_invalidate();
        }
        st.t_tok_embd_dev = nullptr;
        st.emb_buf.reset();
        st.emb_ctx.reset();
        st.emb_tgt_model = nullptr;
        return false;
    }

    if (st.t_tok_embd_dev != nullptr && st.emb_tgt_model == model_tgt) {
        return true;
    }

    ggml_backend_dev_t dev = model.dev_layer(0);
    if (!dev) {
        return false;
    }
    ggml_backend_buffer_type_t dev_buft = ggml_backend_dev_buffer_type(dev);
    if (!dev_buft || ggml_backend_buft_is_host(dev_buft)) {
        // Draft already executes on host CPU; share target tok_embd directly with zero extra RAM.
        return false;
    }

    ggml_tensor * src_emb = model_tgt->tok_embd;
    if (src_emb->buffer != nullptr) {
        ggml_backend_buffer_type_t src_buft = ggml_backend_buffer_get_type(src_emb->buffer);
        if (src_buft && !ggml_backend_buft_is_host(src_buft) && ggml_backend_buft_get_device(src_buft) == dev) {
            // Target tok_embd already resides on the same accelerator device.
            return false;
        }
    }

    const int64_t t_start = ggml_time_us();
    if (st.t_tok_embd_dev != nullptr || st.emb_buf != nullptr) {
        synchronize();
        graph_cache_invalidate();
    }
    st.t_tok_embd_dev = nullptr;
    st.emb_buf.reset();
    st.emb_ctx.reset();

    ggml_init_params emb_init = { ggml_tensor_overhead() * 2, nullptr, /*no_alloc=*/ true };
    st.emb_ctx.reset(ggml_init(emb_init));
    if (!st.emb_ctx) {
        return false;
    }

    ggml_tensor * t_emb = ggml_new_tensor_2d(st.emb_ctx.get(), src_emb->type, src_emb->ne[0], src_emb->ne[1]);
    // Prefix with "cache_" so backends that auto-tile weight tensors keep this lookup table flat
    // (contiguous per-row GET_ROWS with zero repack latency and zero tile padding).
    ggml_set_name(t_emb, "cache_dspine_tok_embd");

    // Verify device backend natively supports GET_ROWS on this flat tensor before committing memory
    ggml_tensor dummy_idx = {};
    dummy_idx.type  = GGML_TYPE_I32;
    dummy_idx.ne[0] = 1; dummy_idx.ne[1] = 1; dummy_idx.ne[2] = 1; dummy_idx.ne[3] = 1;
    dummy_idx.nb[0] = sizeof(int32_t); dummy_idx.nb[1] = sizeof(int32_t);
    dummy_idx.nb[2] = sizeof(int32_t); dummy_idx.nb[3] = sizeof(int32_t);
    ggml_tensor dummy_op = {};
    dummy_op.op     = GGML_OP_GET_ROWS;
    dummy_op.type   = GGML_TYPE_F32;
    dummy_op.ne[0]  = t_emb->ne[0]; dummy_op.ne[1] = 1; dummy_op.ne[2] = 1; dummy_op.ne[3] = 1;
    dummy_op.nb[0]  = sizeof(float);
    dummy_op.nb[1]  = (size_t) t_emb->ne[0] * sizeof(float);
    dummy_op.nb[2]  = dummy_op.nb[1];
    dummy_op.nb[3]  = dummy_op.nb[1];
    dummy_op.src[0] = t_emb;
    dummy_op.src[1] = &dummy_idx;
    if (!ggml_backend_dev_supports_op(dev, &dummy_op)) {
        st.emb_ctx.reset();
        LLAMA_LOG_WARN("%s: device %s does not support flat GET_ROWS on %s; keeping host tok_embd\n",
                __func__, ggml_backend_dev_name(dev), ggml_type_name(src_emb->type));
        return false;
    }

    st.emb_buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(st.emb_ctx.get(), dev_buft));
    if (!st.emb_buf) {
        st.emb_ctx.reset();
        LLAMA_LOG_WARN("%s: failed to allocate %.2f MiB on %s for device tok_embd mirror\n",
                __func__, (double) ggml_nbytes(t_emb) / (1024.0 * 1024.0), ggml_backend_buft_name(dev_buft));
        return false;
    }

    const size_t nbytes = ggml_nbytes(src_emb);
    if (src_emb->data != nullptr && src_emb->buffer != nullptr &&
        ggml_backend_buft_is_host(ggml_backend_buffer_get_type(src_emb->buffer))) {
        ggml_backend_tensor_set(t_emb, src_emb->data, 0, nbytes);
    } else {
        std::vector<uint8_t> raw(nbytes);
        ggml_backend_tensor_get(src_emb, raw.data(), 0, nbytes);
        ggml_backend_tensor_set(t_emb, raw.data(), 0, nbytes);
    }

    st.t_tok_embd_dev = t_emb;
    st.emb_tgt_model  = model_tgt;

    const double mb = (double) ggml_backend_buffer_get_size(st.emb_buf.get()) / (1024.0 * 1024.0);
    const double ms = (double) (ggml_time_us() - t_start) / 1000.0;
    LLAMA_LOG_INFO("%s: staged persistent %s [%" PRId64 ", %" PRId64 "] (type=%s, buft=%s, %.2f MiB) in %.1f ms\n",
            __func__, t_emb->name, t_emb->ne[0], t_emb->ne[1], ggml_type_name(t_emb->type),
            ggml_backend_buft_name(dev_buft), mb, ms);
    return true;
}

int32_t llama_context::dspine_draft_step(
        const llama_dspine_step_input * inp,
        llama_token                   * out_tokens,
        int32_t                         max_out) {
    if (model.arch != LLM_ARCH_DSPINE || inp == nullptr || out_tokens == nullptr || max_out <= 0) {
        return -1;
    }

    const int64_t H       = model.hparams.n_embd;
    const int32_t n_layer = (int32_t) model.hparams.n_layer;
    const int32_t n_prop  = std::max<int32_t>(1, (int32_t) model.hparams.dflash_block_size - 1);

    const bool model_has_bridge = (model.hparams.dspine_bridge_hops > 0 && model.dspine.bridge_core_ids != nullptr);
    const bool model_has_tail   = (model.hparams.dspine_tail_steps > 0 && model.dspine.tail_h_norm != nullptr);
    const bool model_has_sel    = (model.dflash_selector_hidden != nullptr &&
                                   model.dflash_selector_prev   != nullptr &&
                                   model.dflash_selector_next   != nullptr);

    auto & st = dspine_step_state;
    ensure_dspine_env_loaded(st);
    const int64_t t_step0 = st.env_cfg.profile_sel ? ggml_time_us() : 0;
    st.active        = true;
    st.valid_prev    = inp->valid_prev;
    st.anc_tok       = inp->anc_tok;
    st.anc_pos       = inp->anc_pos;
    st.seq_id        = inp->seq_id;
    st.no_bridge     = !model_has_bridge || inp->no_bridge || st.env_cfg.no_bridge_ovr;
    st.use_ext_clsm  = inp->use_ext_clsm;
    st.capture_debug = inp->capture_debug;

    const int32_t ts_base = inp->tail_steps >= 0 ? inp->tail_steps : (model_has_tail ? n_prop : 0);
    const int32_t ts      = st.env_cfg.tail_steps_ovr >= 0 ? st.env_cfg.tail_steps_ovr : ts_base;
    st.tail_steps   = model_has_tail ? std::clamp<int32_t>(ts, 0, n_prop) : 0;
    st.use_selector = (st.tail_steps == 0) && model_has_sel && !inp->no_selector && !st.env_cfg.no_selector_ovr;
    const int32_t meta_sel_topk = model.hparams.dflash_selector_top_k > 0 ? (int32_t) model.hparams.dflash_selector_top_k : 16;
    st.sel_topk     = st.env_cfg.sel_topk_ovr > 0 ? st.env_cfg.sel_topk_ovr : meta_sel_topk;

    const int32_t k_meta    = (int32_t) model.hparams.dspine_pass1_topk_cand;
    const int32_t k_default = inp->pass1_topk > 0 ? inp->pass1_topk
            : (inp->capture_debug ? k_meta : std::min<int32_t>(k_meta, 256));
    st.pass1_topk = st.env_cfg.topk_cand_ovr > 0 ? st.env_cfg.topk_cand_ovr : k_default;

    // QSA Flash-Attention mode: 0 = explicit, 1 = FLASH_ATTN_EXT+sinks on non-GDN layers + exact lse_kv on GDN layers,
    // 2 (default when flash_attn enabled) = FLASH_ATTN_EXT on all layers (dual-FA norm-ratio lse_kv recovery on GDN layers).
    const int32_t default_fa_mode = cparams.flash_attn ? 2 : 0;
    const int32_t raw_fa_mode     = st.env_cfg.qsa_fa_ovr >= 0 ? st.env_cfg.qsa_fa_ovr : default_fa_mode;
    st.qsa_fa_mode = std::clamp<int32_t>(raw_fa_mode, 0, 2);

    // Zero-overhead CLSM-DFlash anchor embedding lookup: when bridge & tail are disabled, only ONE
    // embedding row (anc_tok) is read per step. Dequantize it directly on host (8 KB) instead of
    // mirroring the entire 286-541 MiB token_embd table onto accelerator ION/DMA-BUF RAM.
    st.use_host_embd = false;
    if (cparams.ctx_other != nullptr) {
        const llama_model * model_tgt = llama_get_model(cparams.ctx_other);
        const bool can_host_embd = st.no_bridge && st.tail_steps == 0 &&
                model_tgt != nullptr && dspine_host_table_readable(model_tgt->tok_embd) &&
                model_tgt->tok_embd->ne[0] == H &&
                inp->anc_tok >= 0 && inp->anc_tok < model_tgt->tok_embd->ne[1];
        if (can_host_embd) {
            st.use_host_embd = true;
            st.anc_embd_host.resize((size_t) H);
            const float * row_ptr = dspine_dequant_row(model_tgt->tok_embd, (int32_t) inp->anc_tok, st.anc_embd_host);
            if (row_ptr != st.anc_embd_host.data()) {
                std::memcpy(st.anc_embd_host.data(), row_ptr, (size_t) H * sizeof(float));
            }
        } else {
            dspine_ensure_tok_embd_dev(model_tgt);
            if (!st.no_bridge) {
                dspine_ensure_core_cache(model_tgt);
            }
        }
    }

    if (inp->h_prev != nullptr) {
        st.h_prev.assign(inp->h_prev, inp->h_prev + H);
    } else {
        st.h_prev.assign(H, 0.0f);
    }
    if (inp->aux_prev != nullptr) {
        st.aux_prev.assign(inp->aux_prev, inp->aux_prev + 5 * H);
    } else {
        st.aux_prev.assign(5 * H, 0.0f);
    }
    if (inp->gdn_bnd_34 != nullptr) {
        st.gdn_bnd_34.assign(inp->gdn_bnd_34, inp->gdn_bnd_34 + 3 * H);
    } else {
        st.gdn_bnd_34.assign(3 * H, 0.0f);
    }
    if (inp->gdn_bnd_38 != nullptr) {
        st.gdn_bnd_38.assign(inp->gdn_bnd_38, inp->gdn_bnd_38 + 3 * H);
    } else {
        st.gdn_bnd_38.assign(3 * H, 0.0f);
    }
    for (int t = 0; t < 3; ++t) {
        st.gdn_bnd_valid[t] = inp->gdn_bnd_valid[t];
    }

    if (inp->use_ext_clsm) {
        st.qsa_n_kv = std::max<int32_t>(0, inp->qsa_n_kv);
        for (int li = 0; li < n_layer; ++li) {
            st.qsa_k_ext[li] = inp->qsa_k_ext[li];
            st.qsa_v_ext[li] = inp->qsa_v_ext[li];
        }
        st.gdn_s_ext[0]  = inp->gdn_s_ext[0];
        st.gdn_s_ext[1]  = inp->gdn_s_ext[1];
        st.has_gdn_state = (inp->gdn_s_ext[0] != nullptr || inp->gdn_s_ext[1] != nullptr);
        st.gdn_from_snap = false;
        st.gdn_cell      = 0;
    } else {
        GGML_ASSERT(cparams.ctx_other != nullptr);
        // Ensure target deferred GDN state is flushed before reading s_l
        cparams.ctx_other->flush_pending_gdn_commit(true);
        cparams.ctx_other->synchronize();

        auto * mem_hyb = dynamic_cast<const llama_memory_hybrid_idx *>(cparams.ctx_other->get_memory());
        GGML_ASSERT(mem_hyb != nullptr);
        const auto * tgt_kv   = mem_hyb->get_mem_attn();
        const auto * tgt_recr = mem_hyb->get_mem_recr();
        if (tgt_kv->is_flash_streaming()) {
            // Tier-2 Active Flash KV Streaming keeps KV pages on disk rather than resident in
            // device RAM, so raw target K/V tensor pointers are unsafe for live CLSM reads.
            if (!st.flash_stream_warned) {
                LLAMA_LOG_WARN("%s: target KV cache is in flash-streaming mode; skipping live DSpine2 CLSM draft step\n", __func__);
                st.flash_stream_warned = true;
            }
            st.active = false;
            return 0;
        }

        bool have_explicit_qsa = (inp->qsa_n_kv >= 0);
        for (int li = 0; have_explicit_qsa && li < n_layer; ++li) {
            if (inp->qsa_n_kv > 0 && inp->qsa_sel_slots[li] == nullptr) {
                have_explicit_qsa = false;
            }
        }
        if (have_explicit_qsa) {
            st.qsa_n_kv = inp->qsa_n_kv;
            for (int li = 0; li < n_layer; ++li) {
                if (st.qsa_n_kv > 0) {
                    st.qsa_sel_slots[li].assign(inp->qsa_sel_slots[li], inp->qsa_sel_slots[li] + st.qsa_n_kv);
                } else {
                    st.qsa_sel_slots[li].clear();
                }
            }
        } else {
            std::vector<int32_t> cells;
            tgt_kv->get_seq_cells(inp->seq_id, cells);
            const int32_t k_sel = (int32_t) model.hparams.dspine_k_sel;
            if ((int32_t) cells.size() > k_sel) {
                // Keep initial sink tokens + most recent local window when explicit sparse indices are not supplied
                const int32_t w_loc = std::min<int32_t>((int32_t) model.hparams.dspine_w_loc, k_sel);
                const int32_t n_pre = k_sel - w_loc;
                std::vector<int32_t> trimmed;
                trimmed.reserve(k_sel);
                trimmed.insert(trimmed.end(), cells.begin(), cells.begin() + n_pre);
                trimmed.insert(trimmed.end(), cells.end() - w_loc, cells.end());
                cells.swap(trimmed);
            }
            st.qsa_n_kv = (int32_t) cells.size();
            for (int li = 0; li < n_layer; ++li) {
                st.qsa_sel_slots[li] = cells;
            }
        }

        const int32_t gdn_lid_0 = resolve_dspine_gdn_lid0(model.dspine.gdn_target_layers);
        st.gdn_cell      = tgt_recr->find_seq_cell(inp->seq_id);
        st.has_gdn_state = (st.gdn_cell >= 0 && inp->valid_prev);
        ggml_tensor * s0_snap = ((size_t) gdn_lid_0 < tgt_recr->s_snap_l.size()) ? tgt_recr->s_snap_l[gdn_lid_0] : nullptr;
        st.gdn_from_snap = (st.has_gdn_state && st.gdn_cell > 0 && s0_snap != nullptr);
    }

    // Bucket QSA prefix KV capacity into fixed power-of-two total-KV tiers so graph reuse hits ~99%
    // across decoding steps instead of rebuilding/reallocating every step as L_c increments.
    auto bucket_qsa_n_kv = [&](int32_t n_kv) -> int32_t {
        if (inp->use_ext_clsm || n_kv <= 0 || !st.env_cfg.qsa_bucket) {
            return n_kv;
        }
        static constexpr int32_t k_buckets[] = { 57, 121, 249, 505, 1017, 2048 };
        for (int32_t b : k_buckets) {
            if (n_kv <= b) {
                return b;
            }
        }
        return n_kv;
    };
    st.qsa_n_kv_cap = bucket_qsa_n_kv(st.qsa_n_kv);

    sched_reserve();

    // Build a 1-token dummy ubatch; all real DSpine2 inputs are uploaded by llm_graph_input_dspine.
    // Keep b_equal_seqs = false so llm_graph_params::allow_reuse() does not require ubatch.data.
    llama_token  dummy_tok  = inp->anc_tok;
    llama_pos    dummy_pos  = inp->anc_pos;
    int32_t      dummy_nseq = 1;
    llama_seq_id dummy_sid  = inp->seq_id;
    llama_seq_id * dummy_sid_ptr = &dummy_sid;
    int8_t       dummy_out  = 0;

    llama_ubatch ubatch = {};
    ubatch.b_equal_seqs = false;
    ubatch.n_tokens     = 1;
    ubatch.n_seq_tokens = 1;
    ubatch.n_seqs       = 1;
    ubatch.n_seqs_unq   = 1;
    ubatch.token        = &dummy_tok;
    ubatch.pos          = &dummy_pos;
    ubatch.n_seq_id     = &dummy_nseq;
    ubatch.seq_id       = &dummy_sid_ptr;
    ubatch.seq_id_unq   = &dummy_sid;
    ubatch.output       = &dummy_out;

    ggml_status status = GGML_STATUS_SUCCESS;
    llm_graph_result * res = process_ubatch(ubatch, LLM_GRAPH_TYPE_DECODER, nullptr, status);
    st.active = false;
    const bool have_sel_out = (res != nullptr &&
                               res->get_dspine_sel_cand()  != nullptr &&
                               res->get_dspine_sel_unary() != nullptr &&
                               res->get_dspine_sel_gate()  != nullptr);
    const bool have_tok_out = (res != nullptr && res->get_dspine_tokens() != nullptr);
    if (res == nullptr || status != GGML_STATUS_SUCCESS || (!have_sel_out && !have_tok_out)) {
        LLAMA_LOG_ERROR("%s: DSpine2/CLSM-DFlash graph compute failed (status=%d)\n", __func__, (int) status);
        return -1;
    }

    synchronize();

    const int32_t n_copy = std::min<int32_t>(n_prop, max_out);
    st.out_tokens.resize(n_prop);
    st.out_probs.assign((size_t) n_copy, 1.0f);

    // Resolve host shortlist pointer once (zero-copy when already host-resident, one-time copy if device-resident)
    const int32_t * sl_ptr = nullptr;
    int64_t         n_sl   = 0;
    if (const ggml_tensor * sl_t = model.dspine.shortlist_ids) {
        n_sl = sl_t->ne[0];
        if (dspine_host_table_readable(sl_t)) {
            sl_ptr = reinterpret_cast<const int32_t *>(sl_t->data);
        } else {
            if (!st.shortlist_host_loaded) {
                st.shortlist_host.resize((size_t) n_sl);
                ggml_backend_tensor_get(sl_t, st.shortlist_host.data(), 0, (size_t) n_sl * sizeof(int32_t));
                st.shortlist_host_loaded = true;
            }
            sl_ptr = st.shortlist_host.data();
        }
    }

    if (have_sel_out) {
        ggml_tensor * t_cand  = res->get_dspine_sel_cand();
        ggml_tensor * t_unary = res->get_dspine_sel_unary();
        ggml_tensor * t_gate  = res->get_dspine_sel_gate();
        const int32_t top_k = (int32_t) t_cand->ne[0];
        const int32_t rank  = (int32_t) t_gate->ne[0];

        st.sel_cand .resize((size_t) top_k * (size_t) n_prop);
        st.sel_unary.resize((size_t) top_k * (size_t) n_prop);
        st.sel_gate .resize((size_t) rank  * (size_t) n_prop);
        ggml_backend_tensor_get(t_cand,  st.sel_cand .data(), 0, st.sel_cand .size() * sizeof(int32_t));
        ggml_backend_tensor_get(t_unary, st.sel_unary.data(), 0, st.sel_unary.size() * sizeof(float));
        ggml_backend_tensor_get(t_gate,  st.sel_gate .data(), 0, st.sel_gate .size() * sizeof(float));

        const int64_t t_sel0 = ggml_time_us();
        if (!dspine_run_selector_walk(model, st, n_prop, n_copy, top_k, rank, sl_ptr, n_sl, (int32_t) inp->anc_tok, st.out_tokens.data(), st.out_probs.data())) {
            LLAMA_LOG_ERROR("%s: CLSM-DFlash host Markov selector walk failed\n", __func__);
            return -1;
        }
        const int64_t sel_dt = ggml_time_us() - t_sel0;
        st.sel_walk_calls += 1;
        st.sel_walk_us    += sel_dt;
        if (st.env_cfg.profile_sel) {
            const int64_t step_dt = ggml_time_us() - t_step0;
            st.step_calls += 1;
            st.step_us    += step_dt;
            if (st.step_calls <= 5 || (st.step_calls % 20) == 0) {
                const int n_splits = sched ? ggml_backend_sched_get_n_splits(sched.get()) : -1;
                LLAMA_LOG_INFO("%s: [sel-walk] call=%" PRId64 " t_dft=%.2f ms (avg=%.2f ms) sel=%.3f ms (avg=%.3f ms) splits=%d reused=%d/%" PRId64 " qsa_kv=%d/%d (top_k=%d, rank=%d, rec=%d, prev=%s, next=%s)\n",
                        __func__, st.step_calls,
                        (double) step_dt / 1000.0, (double) st.step_us / (1000.0 * (double) st.step_calls),
                        (double) sel_dt / 1000.0, (double) st.sel_walk_us / (1000.0 * (double) st.sel_walk_calls),
                        n_splits, n_reused, st.step_calls, st.qsa_n_kv, st.qsa_n_kv_cap,
                        top_k, rank, model.dflash_selector_decay != nullptr ? 1 : 0,
                        ggml_type_name(model.dflash_selector_prev->type),
                        ggml_type_name(model.dflash_selector_next->type));
            }
        }
    } else {
        ggml_backend_tensor_get(res->get_dspine_tokens(), st.out_tokens.data(), 0, (size_t) n_prop * sizeof(int32_t));
        if (st.tail_steps == 0 && model.dspine.shortlist_ids != nullptr && dspine_host_table_readable(model.dspine.shortlist_ids)) {
            for (int32_t i = 0; i < n_prop; ++i) {
                const int32_t local_id = st.out_tokens[i];
                if (local_id < 0 || local_id >= n_sl) {
                    LLAMA_LOG_ERROR("%s: shortlist argmax local index %d out of range [0, %" PRId64 ")\n",
                            __func__, local_id, n_sl);
                    return -1;
                }
                st.out_tokens[i] = sl_ptr[local_id];
            }
        }
        if (st.env_cfg.profile_sel) {
            const int64_t step_dt = ggml_time_us() - t_step0;
            st.step_calls += 1;
            st.step_us    += step_dt;
            if (st.step_calls <= 5 || (st.step_calls % 20) == 0) {
                const int n_splits = sched ? ggml_backend_sched_get_n_splits(sched.get()) : -1;
                LLAMA_LOG_INFO("%s: [step] call=%" PRId64 " t_dft=%.2f ms (avg=%.2f ms) splits=%d reused=%d/%" PRId64 " qsa_kv=%d/%d\n",
                        __func__, st.step_calls,
                        (double) step_dt / 1000.0, (double) st.step_us / (1000.0 * (double) st.step_calls),
                        n_splits, n_reused, st.step_calls, st.qsa_n_kv, st.qsa_n_kv_cap);
            }
        }
    }

    if (inp->capture_debug) {
        if (ggml_tensor * t_h = res->get_dspine_h_raw()) {
            const size_t n = (size_t) ggml_nelements(t_h);
            st.debug_h_raw.resize(n);
            ggml_backend_tensor_get(t_h, st.debug_h_raw.data(), 0, n * sizeof(float));
        }
        if (ggml_tensor * t_p1 = res->get_dspine_p1_logits()) {
            const size_t n = (size_t) ggml_nelements(t_p1);
            st.debug_p1_logits.resize(n);
            ggml_backend_tensor_get(t_p1, st.debug_p1_logits.data(), 0, n * sizeof(float));
        }
    }

    for (int32_t i = 0; i < n_copy; ++i) {
        out_tokens[i] = st.out_tokens[i];
    }
    return n_copy;
}

bool llama_dspine_warmup(struct llama_context * ctx_dft) {
    if (ctx_dft == nullptr || ctx_dft->get_model().arch != LLM_ARCH_DSPINE) {
        return false;
    }
    const auto & cp = ctx_dft->get_cparams();
    if (cp.ctx_other == nullptr) {
        return false;
    }
    const llama_model * model_tgt = llama_get_model(cp.ctx_other);
    if (model_tgt == nullptr) {
        return false;
    }
    const auto & m = ctx_dft->get_model();
    auto & st = ctx_dft->dspine_step();
    ensure_dspine_env_loaded(st);

    const bool has_bridge = (m.hparams.dspine_bridge_hops > 0 && m.dspine.bridge_core_ids != nullptr && !st.env_cfg.no_bridge_ovr);
    const bool has_tail   = (m.hparams.dspine_tail_steps > 0 && m.dspine.tail_h_norm != nullptr && st.env_cfg.tail_steps_ovr != 0);

    // Zero-overhead CLSM-DFlash path: when both Bridge and Tail are disabled and target tok_embd
    // is host-readable, we dequantize the single anchor row on host (zero ION RAM, zero warmup cost).
    if (!has_bridge && !has_tail && dspine_host_table_readable(model_tgt->tok_embd) &&
        model_tgt->tok_embd->ne[0] == (int64_t) m.hparams.n_embd) {
        LLAMA_LOG_INFO("%s: CLSM-DFlash zero-bridge/zero-tail mode: skipping device tok_embd mirror & bridge core cache (0 MiB extra ION)\n",
                __func__);
        return true;
    }

    bool ok = ctx_dft->dspine_ensure_tok_embd_dev(model_tgt);
    if (has_bridge) {
        ok = ctx_dft->dspine_ensure_core_cache(model_tgt) || ok;
    }
    return ok;
}

int32_t llama_dspine_draft_step(
        struct llama_context          * ctx_dft,
        const llama_dspine_step_input * inp,
        llama_token                   * out_tokens,
        int32_t                         max_out) {
    if (ctx_dft == nullptr) {
        return -1;
    }
    return ctx_dft->dspine_draft_step(inp, out_tokens, max_out);
}

const float * llama_dspine_get_debug_h_raw(const struct llama_context * ctx_dft, size_t * out_n) {
    if (ctx_dft == nullptr) {
        if (out_n) *out_n = 0;
        return nullptr;
    }
    const auto & v = ctx_dft->dspine_step().debug_h_raw;
    if (out_n) *out_n = v.size();
    return v.empty() ? nullptr : v.data();
}

const float * llama_dspine_get_debug_p1_logits(const struct llama_context * ctx_dft, size_t * out_n) {
    if (ctx_dft == nullptr) {
        if (out_n) *out_n = 0;
        return nullptr;
    }
    const auto & v = ctx_dft->dspine_step().debug_p1_logits;
    if (out_n) *out_n = v.size();
    return v.empty() ? nullptr : v.data();
}

const float * llama_dspine_get_last_probs(const struct llama_context * ctx_dft, size_t * out_n) {
    if (ctx_dft == nullptr) {
        if (out_n) *out_n = 0;
        return nullptr;
    }
    const auto & v = ctx_dft->dspine_step().out_probs;
    if (out_n) *out_n = v.size();
    return v.empty() ? nullptr : v.data();
}
