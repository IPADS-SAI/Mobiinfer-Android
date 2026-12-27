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
#include <limits>
#include <stdexcept>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#if !defined(__ARM_FEATURE_DOTPROD) && defined(__linux__) && (defined(__clang__) || defined(__GNUC__))
#include <sys/auxv.h>
#ifndef HWCAP_ASIMDDP
#define HWCAP_ASIMDDP (1UL << 20)
#endif
#ifndef HWCAP_FPHP
#define HWCAP_FPHP (1UL << 9)
#endif
#define DSPINE_ARM64_DOTPROD_RUNTIME 1
#endif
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
        if (tap >= block_size) {
            // Causal shift by tap >= block_size yields all zeros, contributing 0.0f.
            continue;
        }
        ggml_tensor * values = hidden;
        if (tap > 0) {
            ggml_tensor * zeros = ggml_fill(ctx0,
                    ggml_new_tensor_3d(ctx0, hidden->type, hidden_size, tap, 1), 0.0f);
            ggml_tensor * prev = ggml_view_3d(ctx0, blocks, hidden_size, block_size - tap, 1,
                    blocks->nb[1], blocks->nb[2], 0);
            values = ggml_concat(ctx0, zeros, prev, 1);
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

// Batched multi-sequence variant of build_dspine_conv2 for N > 1 sequences packed as [H, B * N].
// Shifts tap > 0 strictly within each sequence's B slots (dim 1 of [H, B, N]) with zero cross-seq leakage.
ggml_tensor * build_dspine_conv2_batched(
        llm_graph_context & g,
        ggml_tensor * hidden,
        ggml_tensor * dynamic,
        ggml_tensor * base,
        int side,
        int64_t block_size,
        int64_t n_seq) {
    const auto & hparams = g.hparams;
    const int64_t hidden_size = hidden->ne[0];
    const int64_t total_rows  = block_size * n_seq;
    const int64_t kernel_size = hparams.dflash_conv_kernel_size;
    const int64_t group_size  = hparams.dflash_conv_group_size;
    const int64_t n_groups    = hidden_size / group_size;

    GGML_ASSERT(dynamic && base && side >= 0 && side < 2);
    GGML_ASSERT(hidden->ne[1] == total_rows && dynamic->ne[1] == total_rows);
    ggml_context * ctx0 = g.ctx0;

    if (!ggml_is_contiguous(hidden)) {
        hidden = ggml_cont_2d(ctx0, hidden, hidden_size, total_rows);
    }
    if (!ggml_is_contiguous(dynamic)) {
        dynamic = ggml_cont_2d(ctx0, dynamic, dynamic->ne[0], total_rows);
    }

    ggml_tensor * blocks = ggml_reshape_3d(ctx0, hidden, hidden_size, block_size, n_seq);
    ggml_tensor * coeffs = ggml_reshape_4d(ctx0, dynamic, n_groups, kernel_size, 2, total_rows);
    ggml_tensor * result = nullptr;

    for (int64_t tap = 0; tap < kernel_size; ++tap) {
        ggml_tensor * values = blocks;
        if (tap > 0) {
            ggml_tensor * zeros = ggml_fill(ctx0,
                    ggml_new_tensor_3d(ctx0, hidden->type, hidden_size, std::min(tap, block_size), n_seq), 0.0f);
            if (tap < block_size) {
                ggml_tensor * prev = ggml_cont(ctx0, ggml_view_3d(ctx0, blocks, hidden_size, block_size - tap, n_seq,
                        blocks->nb[1], blocks->nb[2], 0));
                values = ggml_concat(ctx0, zeros, prev, 1);
            } else {
                values = zeros;
            }
        }
        ggml_tensor * values_3d = ggml_reshape_3d(ctx0, values, group_size, n_groups, total_rows);

        ggml_tensor * base_tap = ggml_reshape_3d(ctx0,
                ggml_view_1d(ctx0, base, hidden_size, side * base->nb[2] + tap * base->nb[1]),
                group_size, n_groups, 1);

        ggml_tensor * coeff_tap = ggml_reshape_3d(ctx0,
                ggml_cont(ctx0, ggml_view_2d(ctx0, coeffs, n_groups, total_rows,
                        coeffs->nb[3], side * coeffs->nb[2] + tap * coeffs->nb[1])),
                1, n_groups, total_rows);

        ggml_tensor * term = ggml_add(ctx0,
                ggml_mul(ctx0, values_3d, base_tap),
                ggml_mul(ctx0, values_3d, coeff_tap));
        result = result ? ggml_add(ctx0, result, term) : term;
    }

    return ggml_reshape_2d(ctx0, result, hidden_size, total_rows);
}

ggml_tensor * build_rms_norm_w(
        ggml_context * ctx0,
        ggml_tensor  * x,
        ggml_tensor  * w,
        float          eps) {
    return ggml_mul(ctx0, ggml_rms_norm(ctx0, x, eps), w);
}

bool dspine_same_htp_dev(const ggml_tensor * a, const ggml_tensor * b) {
    auto htp_dev_name = [](const ggml_tensor * t) -> const char * {
        if (!t || !t->buffer) return nullptr;
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(t->buffer);
        ggml_backend_dev_t dev = buft ? ggml_backend_buft_get_device(buft) : nullptr;
        const char * name = dev ? ggml_backend_dev_name(dev) : nullptr;
        return (name != nullptr && std::strncmp(name, "HTP", 3) == 0) ? name : nullptr;
    };
    const char * na = htp_dev_name(a);
    const char * nb = htp_dev_name(b);
    return na != nullptr && nb != nullptr && std::strcmp(na, nb) == 0;
}

int32_t resolve_dspine_gdn_lid0(const std::vector<int32_t> & gdn_target_layers) {
    for (int32_t lid : gdn_target_layers) {
        if (lid >= 0) {
            return lid;
        }
    }
    return 34;
}

bool dspine_model_uses_gdn(const llama_model & model) {
    for (int32_t m : model.dspine.gdn_modes) {
        if (m > 0) {
            return true;
        }
    }
    return false;
}

void dspine_resolve_target_memory(
        const llama_memory_i          * mem,
        const llama_kv_cache         *& out_kv,
        const llama_memory_recurrent *& out_recr,
        bool                          & out_has_hybrid_idx) {
    out_kv             = nullptr;
    out_recr           = nullptr;
    out_has_hybrid_idx = false;
    if (mem == nullptr) {
        return;
    }
    if (auto * mem_hyb = dynamic_cast<const llama_memory_hybrid *>(mem)) {
        out_has_hybrid_idx = (dynamic_cast<const llama_memory_hybrid_idx *>(mem_hyb) != nullptr);
        out_kv   = mem_hyb->get_mem_attn();
        out_recr = mem_hyb->get_mem_recr();
    } else if (auto * mem_kv = dynamic_cast<const llama_kv_cache *>(mem)) {
        out_kv   = mem_kv;
        out_recr = nullptr;
    }
}

bool dspine_dequant_tensor_to_f32(const ggml_tensor * t, std::vector<float> & dst) {
    if (t == nullptr || t->ne[0] <= 0 || t->ne[1] <= 0) {
        return false;
    }
    const int64_t ne0 = t->ne[0];
    const int64_t ne1 = t->ne[1];
    const size_t  n_el = (size_t) ne0 * (size_t) ne1;
    dst.resize(n_el);
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, dst.data(), 0, n_el * sizeof(float));
        return true;
    }
    const auto * traits = ggml_get_type_traits(t->type);
    if (traits == nullptr || traits->to_float == nullptr) {
        dst.clear();
        return false;
    }
    const size_t row_bytes = ggml_row_size(t->type, ne0);
    std::vector<uint8_t> raw(row_bytes * (size_t) ne1);
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    for (int64_t r = 0; r < ne1; ++r) {
        traits->to_float(raw.data() + (size_t) r * row_bytes, dst.data() + (size_t) r * (size_t) ne0, ne0);
    }
    return true;
}

// Forward declaration so Block-Mean Key Proxy Sparse Selector can reuse the persistent micro-pool.
bool dspine_select_block_mean_kv_cells(
        const llama_model          & model_dft,
        const llama_model          * model_tgt,
        const llama_kv_cache       * tgt_kv,
        llama_dspine_step_state    & st,
        int32_t                      slot_idx,
        int32_t                      tgt_lid,
        llama_seq_id                 seq_id,
        int32_t                      kv_stream_off,
        int32_t                      anc_pos,
        const float                * aux_prev,
        bool                         valid_prev,
        const std::vector<int32_t> & cells_in,
        int32_t                      k_sel,
        int32_t                      env_fallback_wloc,
        int32_t                      n_threads,
        std::vector<int32_t>       & out_cells);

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
        const int32_t           * cand_data  = nullptr,
        const float             * unary_data = nullptr,
        const float             * gate_data  = nullptr) {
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

#if defined(__aarch64__) && (defined(__ARM_FEATURE_DOTPROD) || defined(DSPINE_ARM64_DOTPROD_RUNTIME))
#if defined(DSPINE_ARM64_DOTPROD_RUNTIME)
#define DSPINE_ARM64_DOTPROD_ATTR __attribute__((target("+dotprod,+fp16")))
static bool dspine_arm64_has_dotprod() {
    static const bool has = []() {
        const unsigned long hwcap = getauxval(AT_HWCAP);
        return (hwcap & (HWCAP_ASIMDDP | HWCAP_FPHP)) == (HWCAP_ASIMDDP | HWCAP_FPHP);
    }();
    return has;
}
#else
#define DSPINE_ARM64_DOTPROD_ATTR
static inline bool dspine_arm64_has_dotprod() {
    return true;
}
#endif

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
#endif

static inline void dspine_mt_cpu_relax() {
#if defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(_M_X64)
    asm volatile("pause" ::: "memory");
#endif
}

struct dspine_mt_walk_guard {
    llama_dspine_step_state::mt_pool_state * pool = nullptr;
    int32_t n_threads = 1;

    dspine_mt_walk_guard(llama_dspine_step_state & st, int32_t want_threads) {
        n_threads = std::min<int32_t>(8, std::max<int32_t>(1, want_threads));
        if (n_threads <= 1) {
            return;
        }
        const int32_t want_workers = n_threads - 1;
        if (!st.mt_pool) {
            st.mt_pool = std::make_unique<llama_dspine_step_state::mt_pool_state>();
        }
        pool = st.mt_pool.get();
        if (pool->n_workers < want_workers) {
            const uint64_t init_gen = pool->gen.load(std::memory_order_acquire);
            for (int32_t wid = pool->n_workers; wid < want_workers; ++wid) {
                try {
                    pool->workers.emplace_back([p = pool, init_gen]() {
                        uint64_t seen_gen = init_gen;
                        for (;;) {
                            {
                                std::unique_lock<std::mutex> lock(p->mtx);
                                p->cv.wait(lock, [&]() {
                                    return p->stop.load(std::memory_order_acquire) ||
                                           p->in_walk.load(std::memory_order_acquire);
                                });
                                if (p->stop.load(std::memory_order_acquire)) {
                                    return;
                                }
                            }
                            while (p->in_walk.load(std::memory_order_acquire) &&
                                   !p->stop.load(std::memory_order_acquire)) {
                                const uint64_t cur_gen = p->gen.load(std::memory_order_acquire);
                                if (cur_gen != seen_gen) {
                                    seen_gen = cur_gen;
                                    // Non-blocking gate entry: only participate if the task is still open.
                                    // Prevents any convoy if this worker woke late or was preempted.
                                    uint32_t s = p->gate_state.load(std::memory_order_acquire);
                                    bool entered = false;
                                    while (s & 1u) {
                                        if (p->gate_state.compare_exchange_weak(
                                                s, s + 2u, std::memory_order_acq_rel, std::memory_order_acquire)) {
                                            entered = true;
                                            break;
                                        }
                                    }
                                    if (entered) {
                                        try {
                                            const int32_t n     = p->n_items;
                                            const int32_t chunk = p->chunk_rows;
                                            if (p->task_fn != nullptr) {
                                                for (;;) {
                                                    const int32_t r0 = p->next_row.fetch_add(chunk, std::memory_order_relaxed);
                                                    if (r0 >= n) {
                                                        break;
                                                    }
                                                    p->task_fn(p->task_ctx, r0, std::min<int32_t>(r0 + chunk, n));
                                                }
                                            }
                                        } catch (...) {
                                        }
                                        p->gate_state.fetch_sub(2u, std::memory_order_release);
                                    }
                                } else {
                                    dspine_mt_cpu_relax();
                                }
                            }
                        }
                    });
                    pool->n_workers = wid + 1;
                } catch (...) {
                    break;
                }
            }
        }
        {
            std::lock_guard<std::mutex> lock(pool->mtx);
            pool->in_walk.store(true, std::memory_order_release);
        }
        pool->cv.notify_all();
    }

    template <typename Fn>
    void parallel_items(int32_t n_items, int32_t min_items, int32_t chunk, Fn && fn) const {
        if (pool == nullptr || pool->n_workers <= 0 || n_items < min_items) {
            fn(0, n_items);
            return;
        }
        using FnVal = typename std::remove_reference<Fn>::type;
        struct ctx_t {
            FnVal * fn;
        } ctx{ &fn };
        auto tramp = [](void * p, int32_t r0, int32_t r1) {
            (*static_cast<ctx_t *>(p)->fn)(r0, r1);
        };
        const int32_t step = std::max<int32_t>(1, chunk);

        pool->task_fn    = tramp;
        pool->task_ctx   = &ctx;
        pool->n_items    = n_items;
        pool->chunk_rows = step;
        pool->next_row.store(0, std::memory_order_relaxed);
        pool->gate_state.store(1u, std::memory_order_release);
        pool->gen.fetch_add(1, std::memory_order_release);

        struct gate_close_guard {
            llama_dspine_step_state::mt_pool_state * p;
            ~gate_close_guard() {
                p->gate_state.fetch_and(~1u, std::memory_order_acq_rel);
                while ((p->gate_state.load(std::memory_order_acquire) >> 1) != 0) {
                    dspine_mt_cpu_relax();
                }
                p->task_fn  = nullptr;
                p->task_ctx = nullptr;
            }
        } close_guard{ pool };

        for (;;) {
            const int32_t r0 = pool->next_row.fetch_add(step, std::memory_order_relaxed);
            if (r0 >= n_items) {
                break;
            }
            fn(r0, std::min<int32_t>(r0 + step, n_items));
        }
    }

    template <typename Fn>
    void parallel_rows(int32_t n_rows, Fn && fn) const {
        const int32_t chunk = (n_rows >= 1024) ? 64 : 32;
        parallel_items(n_rows, 64, chunk, std::forward<Fn>(fn));
    }

    ~dspine_mt_walk_guard() {
        if (pool != nullptr) {
            std::lock_guard<std::mutex> lock(pool->mtx);
            pool->in_walk.store(false, std::memory_order_release);
        }
    }
};

bool dspine_ensure_bm_q_cache(
        const llama_model       & model_dft,
        const llama_model       * model_tgt,
        llama_dspine_step_state & st,
        int32_t                   slot_idx,
        int32_t                   tgt_lid) {
    if (slot_idx < 0 || (size_t) slot_idx >= st.bm_proxy.q_cache.size()) {
        return false;
    }
    auto & qc = st.bm_proxy.q_cache[(size_t) slot_idx];
    if (qc.tgt_model == model_tgt && qc.tgt_lid == tgt_lid) {
        return qc.valid;
    }
    qc = {};
    qc.tgt_model = model_tgt;
    qc.tgt_lid   = tgt_lid;
    if (model_tgt == nullptr || tgt_lid < 0 || (size_t) tgt_lid >= model_tgt->layers.size()) {
        return false;
    }
    int32_t tap_idx = -1;
    for (size_t t = 0; t < model_dft.target_layer_ids.size() && t < 5; ++t) {
        if (model_dft.target_layer_ids[t] == tgt_lid) {
            tap_idx = (int32_t) t;
            break;
        }
    }
    const auto & tl = model_tgt->layers[(size_t) tgt_lid];
    if (tap_idx < 0 || tl.attn_norm == nullptr || tl.wq == nullptr) {
        return false;
    }
    const int32_t n_embd    = (int32_t) model_tgt->hparams.n_embd;
    const int32_t n_head    = (int32_t) model_tgt->hparams.n_head((uint32_t) tgt_lid);
    const int32_t n_head_kv = (int32_t) model_tgt->hparams.n_head_kv((uint32_t) tgt_lid);
    const int32_t n_hd      = (int32_t) model_tgt->hparams.n_embd_head_k();
    if (n_embd <= 0 || n_head <= 0 || n_head_kv <= 0 || n_hd <= 0) {
        return false;
    }
    const int64_t q_dim64 = (int64_t) n_head * (int64_t) n_hd;
    if (q_dim64 <= 0 || q_dim64 > (int64_t) INT32_MAX / 2) {
        return false;
    }
    const int32_t q_dim = (int32_t) q_dim64;
    if (tl.wq->ne[0] != n_embd || (tl.wq->ne[1] != q_dim && tl.wq->ne[1] != 2 * q_dim)) {
        return false;
    }
    if (tl.attn_norm->ne[0] != n_embd) {
        return false;
    }

    qc.aux_tap_idx = tap_idx;
    qc.n_embd      = n_embd;
    qc.n_head      = n_head;
    qc.n_head_kv   = n_head_kv;
    qc.n_hd        = n_hd;
    qc.n_rot       = std::min<int32_t>(std::max<int32_t>(0, (int32_t) model_tgt->hparams.n_rot((uint32_t) tgt_lid)), n_hd);
    qc.eps         = model_tgt->hparams.f_norm_rms_eps;
    const bool is_swa = model_tgt->hparams.is_swa((uint32_t) tgt_lid);
    const float fb    = is_swa ? model_tgt->hparams.rope_freq_base_train_swa : model_tgt->hparams.rope_freq_base_train;
    qc.freq_base      = (fb > 0.0f) ? fb : 10000.0f;
    qc.rope_neox      = (llama_model_rope_type(model_tgt) != LLAMA_ROPE_TYPE_NORM);

    // Precompute RoPE inv_freq once (eliminates per-step std::pow)
    const int32_t half_rot = qc.n_rot / 2;
    qc.inv_freq.resize((size_t) half_rot);
    for (int32_t i = 0; i < half_rot; ++i) {
        qc.inv_freq[(size_t) i] = std::pow(qc.freq_base, -2.0f * (float) i / (float) qc.n_rot);
    }

    if (!dspine_dequant_tensor_to_f32(tl.attn_norm, qc.attn_norm) || (int32_t) qc.attn_norm.size() < n_embd) {
        qc.attn_norm.clear();
        return false;
    }
    if (tl.attn_q_norm != nullptr && tl.attn_q_norm->ne[0] == n_hd) {
        if (dspine_dequant_tensor_to_f32(tl.attn_q_norm, qc.q_norm) && (int32_t) qc.q_norm.size() >= n_hd) {
            qc.has_q_norm = true;
        } else {
            qc.q_norm.clear();
            qc.has_q_norm = false;
        }
    }

    // Fast compact host cache for W_q:
    // 1. Prefer exact native quantized rows from tl.wq when a CPU SIMD vec_dot exists and buffer is not opaque-repacked.
    // 2. Otherwise quantize dequantized Q rows into compact Q8_0 (4x smaller than F32, SIMD vec_dot on x86/ARM64).
    // 3. Final fallback: F32.
    const auto * native_tc = (tl.wq->extra == nullptr) ? ggml_get_type_traits_cpu(tl.wq->type) : nullptr;
    const int64_t native_blck = ggml_blck_size(tl.wq->type);
    const ggml_type native_vtype = (native_tc != nullptr) ? native_tc->vec_dot_type : GGML_TYPE_COUNT;
    const auto * native_vtc = (native_tc != nullptr && native_vtype != GGML_TYPE_F32)
            ? ggml_get_type_traits_cpu(native_vtype)
            : nullptr;
    const bool native_ok = (native_tc != nullptr && native_tc->vec_dot != nullptr &&
            native_blck > 0 && (n_embd % native_blck) == 0 &&
            (native_vtype == GGML_TYPE_F32 ||
             (native_vtc != nullptr && native_vtc->from_float != nullptr &&
              ggml_blck_size(native_vtype) > 0 && (n_embd % ggml_blck_size(native_vtype)) == 0)));

    if (native_ok) {
        const size_t row_bytes = ggml_row_size(tl.wq->type, n_embd);
        qc.wq_type      = tl.wq->type;
        qc.wq_row_bytes = row_bytes;
        if (tl.wq->ne[1] == q_dim) {
            qc.wq_raw.resize((size_t) q_dim * row_bytes);
            ggml_backend_tensor_get(tl.wq, qc.wq_raw.data(), 0, qc.wq_raw.size());
        } else {
            // Interleaved [Q, gate] per head -> extract Q rows in raw quantized format
            std::vector<uint8_t> raw_all((size_t) tl.wq->ne[1] * row_bytes);
            ggml_backend_tensor_get(tl.wq, raw_all.data(), 0, raw_all.size());
            qc.wq_raw.resize((size_t) q_dim * row_bytes);
            for (int32_t h = 0; h < n_head; ++h) {
                const size_t src_row0 = (size_t) h * (size_t) (2 * n_hd);
                const size_t dst_row0 = (size_t) h * (size_t) n_hd;
                std::memcpy(
                        qc.wq_raw.data() + dst_row0 * row_bytes,
                        raw_all.data() + src_row0 * row_bytes,
                        (size_t) n_hd * row_bytes);
            }
        }
    } else {
        std::vector<float> wq_all;
        if (!dspine_dequant_tensor_to_f32(tl.wq, wq_all)) {
            return false;
        }
        std::vector<float> wq_f32;
        if (tl.wq->ne[1] == q_dim) {
            wq_f32.swap(wq_all);
        } else {
            wq_f32.resize((size_t) q_dim * (size_t) n_embd);
            for (int32_t h = 0; h < n_head; ++h) {
                const size_t src_row0 = (size_t) h * (size_t) (2 * n_hd);
                const size_t dst_row0 = (size_t) h * (size_t) n_hd;
                std::memcpy(
                        wq_f32.data() + dst_row0 * (size_t) n_embd,
                        wq_all.data() + src_row0 * (size_t) n_embd,
                        (size_t) n_hd * (size_t) n_embd * sizeof(float));
            }
        }
        const auto * q8_tc = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
        if (q8_tc != nullptr && q8_tc->from_float != nullptr && q8_tc->vec_dot != nullptr && (n_embd % 32) == 0) {
            const size_t row_bytes = ggml_row_size(GGML_TYPE_Q8_0, n_embd);
            qc.wq_type      = GGML_TYPE_Q8_0;
            qc.wq_row_bytes = row_bytes;
            qc.wq_raw.resize((size_t) q_dim * row_bytes);
            for (int32_t r = 0; r < q_dim; ++r) {
                q8_tc->from_float(wq_f32.data() + (size_t) r * (size_t) n_embd,
                                  qc.wq_raw.data() + (size_t) r * row_bytes, n_embd);
            }
        } else {
            qc.wq_type = GGML_TYPE_F32;
            qc.wq.swap(wq_f32);
        }
    }

    qc.valid = true;
    const double wq_mib = !qc.wq_raw.empty()
            ? (double) qc.wq_raw.size() / (1024.0 * 1024.0)
            : (double) (qc.wq.size() * sizeof(float)) / (1024.0 * 1024.0);
    LLAMA_LOG_INFO("%s: cached host target blk.%d wq (%dx%d %s, %.2f MiB) + attn_norm for Fast Block-Mean Key Proxy (tap=%d)\n",
            __func__, tgt_lid, q_dim, n_embd, ggml_type_name(qc.wq_type), wq_mib, tap_idx);
    return true;
}

// Fast Block-Mean Key Proxy Sparse Selector (LLAMA_DSPINE_FALLBACK_MODE=2/3, block_size=64, zero target weight edits):
// Uses compact native-quantized W_q + SIMD vec_dot + persistent micro-pool parallel Q projection & head scoring.
bool dspine_select_block_mean_kv_cells(
        const llama_model          & model_dft,
        const llama_model          * model_tgt,
        const llama_kv_cache       * tgt_kv,
        llama_dspine_step_state    & st,
        int32_t                      slot_idx,
        int32_t                      tgt_lid,
        llama_seq_id                 seq_id,
        int32_t                      kv_stream_off,
        int32_t                      anc_pos,
        const float                * aux_prev,
        bool                         valid_prev,
        const std::vector<int32_t> & cells_in,
        int32_t                      k_sel,
        int32_t                      env_fallback_wloc,
        int32_t                      n_threads,
        std::vector<int32_t>       & out_cells) {
    constexpr int32_t k_blk  = 64;
    constexpr int32_t k_sink = 64;
    const int32_t N = (int32_t) cells_in.size();
    if (tgt_kv == nullptr || k_sel <= 0 || N <= k_sel) {
        out_cells = cells_in;
        return false;
    }
    const int32_t w_loc_raw = (env_fallback_wloc > 0) ? env_fallback_wloc : 512;
    if (slot_idx < 0 || (size_t) slot_idx >= st.bm_proxy.q_cache.size() || k_sel <= k_sink) {
        const int32_t w_loc_fb = std::min<int32_t>(std::max<int32_t>(0, w_loc_raw), k_sel);
        out_cells = cells_in;
        llama_dspine_env_config::select_fallback_kv_cells(out_cells, k_sel, w_loc_fb, 0);
        return false;
    }
    const int32_t w_loc      = std::min<int32_t>(std::max<int32_t>(0, w_loc_raw), k_sel - k_sink);
    const int32_t mid_budget = k_sel - k_sink - w_loc;
    if (mid_budget < k_blk || N <= k_sink + w_loc) {
        out_cells = cells_in;
        llama_dspine_env_config::select_fallback_kv_cells(out_cells, k_sel, w_loc, 0);
        return false;
    }

    ggml_tensor * k_raw = tgt_kv->get_k_raw(tgt_lid);
    if (k_raw == nullptr || kv_stream_off < 0 || k_raw->ne[0] <= 0 || k_raw->ne[1] <= 0 || k_raw->nb[1] == 0 ||
        (k_raw->ne[2] > 1 && k_raw->nb[2] != k_raw->nb[1] * (size_t) k_raw->ne[1])) {
        out_cells = cells_in;
        llama_dspine_env_config::select_fallback_kv_cells(out_cells, k_sel, w_loc, 0);
        return false;
    }
    const auto * k_traits = ggml_get_type_traits(k_raw->type);
    if (k_raw->type != GGML_TYPE_F16 && k_raw->type != GGML_TYPE_F32 &&
        (k_traits == nullptr || k_traits->to_float == nullptr)) {
        out_cells = cells_in;
        llama_dspine_env_config::select_fallback_kv_cells(out_cells, k_sel, w_loc, 0);
        return false;
    }

    const int32_t n_k_dim = (int32_t) k_raw->ne[0];
    int32_t n_head_kv = 0;
    if (model_tgt != nullptr && tgt_lid >= 0 && (uint32_t) tgt_lid < model_tgt->hparams.n_layer) {
        n_head_kv = (int32_t) model_tgt->hparams.n_head_kv((uint32_t) tgt_lid);
    } else if (model_dft.hparams.n_layer > 0) {
        const int32_t dft_lid = std::min<int32_t>(slot_idx, (int32_t) model_dft.hparams.n_layer - 1);
        n_head_kv = (int32_t) model_dft.hparams.n_head_kv((uint32_t) dft_lid);
    }
    const int32_t n_hd = (n_head_kv > 0 && (n_k_dim % n_head_kv) == 0) ? (n_k_dim / n_head_kv) : 0;
    if (n_head_kv <= 0 || n_hd <= 0 || n_head_kv * n_hd != n_k_dim) {
        out_cells = cells_in;
        llama_dspine_env_config::select_fallback_kv_cells(out_cells, k_sel, w_loc, 0);
        return false;
    }

    const int64_t k_raw_total_rows = k_raw->ne[1] * std::max<int64_t>(1, k_raw->ne[2]);
    for (int32_t c : cells_in) {
        if (c < 0 || (int64_t) kv_stream_off + (int64_t) c >= k_raw_total_rows) {
            out_cells = cells_in;
            llama_dspine_env_config::select_fallback_kv_cells(out_cells, k_sel, w_loc, 0);
            return false;
        }
    }

    const bool prof = st.env_cfg.profile_sel;
    const int64_t t0_us = prof ? ggml_time_us() : 0;
    const size_t  row_nb = k_raw->nb[1];
    const int32_t bm_threads = std::min<int32_t>(8, std::max<int32_t>(1, n_threads > 0 ? n_threads : 4));

    const int32_t mid_lo   = k_sink;
    const int32_t mid_hi   = N - w_loc;
    const int32_t mid_len  = mid_hi - mid_lo;
    const int32_t n_full   = mid_len / k_blk;
    const int32_t tail_len = mid_len % k_blk;
    const int32_t n_blocks = n_full + (tail_len > 0 ? 1 : 0);

    auto & bm = st.bm_proxy;
    auto & kc = bm.k_cache[(size_t) slot_idx];
    const uint64_t kv_gen    = tgt_kv->get_storage_gen();
    const uint64_t clear_gen = tgt_kv->clear_generation();

    bool cache_ok = (kc.tgt_kv == tgt_kv &&
                     kc.k_type == k_raw->type &&
                     kc.seq_id == seq_id &&
                     kc.kv_gen == kv_gen &&
                     kc.clear_gen == clear_gen &&
                     kc.cached_mid_hi_pos >= 0 &&
                     !tgt_kv->has_edit_since(kc.edit_gen, seq_id, kc.cached_mid_hi_pos) &&
                     kc.tgt_lid == tgt_lid &&
                     kc.stream_off == kv_stream_off &&
                     kc.cached_n_sink == k_sink &&
                     kc.cached_w_loc == w_loc &&
                     kc.n_k_dim == n_k_dim &&
                     kc.sink_cell0 == cells_in[0] &&
                     kc.sink_cell_last == cells_in[(size_t) (k_sink - 1)] &&
                     anc_pos > kc.last_anc_pos &&
                     anc_pos <= kc.last_anc_pos + 16 &&
                     N >= kc.cached_n_cells &&
                     N <= kc.cached_n_cells + 16 &&
                     kc.n_full_blocks <= n_full &&
                     kc.blk_cell0.size() == (size_t) kc.n_full_blocks);
    if (cache_ok && kc.n_full_blocks > 0) {
        for (int32_t b = 0; b < kc.n_full_blocks; ++b) {
            if (cells_in[(size_t) (mid_lo + b * k_blk)] != kc.blk_cell0[(size_t) b]) {
                cache_ok = false;
                break;
            }
        }
    }

    if (!cache_ok) {
        kc.n_full_blocks = 0;
        kc.blk_means.clear();
        kc.blk_cell0.clear();
        kc.sink_mean.assign((size_t) n_k_dim, 0.0f);
    }

    const int32_t loc_lo  = std::max<int32_t>(0, N - k_blk);
    const int32_t b_start = kc.n_full_blocks;

    bm.deq_k_buf.resize((size_t) n_k_dim);

    auto accum_mean_from_buf = [&](int32_t i0, int32_t i1, int32_t buf_min_c, float * dst) {
        std::fill(dst, dst + n_k_dim, 0.0f);
        const int32_t cnt = i1 - i0;
        if (cnt <= 0) {
            return;
        }
        for (int32_t i = i0; i < i1; ++i) {
            const int32_t c = cells_in[(size_t) i];
            const uint8_t * row_p = bm.raw_k_buf.data() + (size_t) (c - buf_min_c) * row_nb;
            if (k_raw->type == GGML_TYPE_F16) {
                const ggml_fp16_t * hp = reinterpret_cast<const ggml_fp16_t *>(row_p);
                for (int32_t d = 0; d < n_k_dim; ++d) {
                    dst[d] += ggml_fp16_to_fp32(hp[d]);
                }
            } else if (k_raw->type == GGML_TYPE_F32) {
                const float * fp = reinterpret_cast<const float *>(row_p);
                for (int32_t d = 0; d < n_k_dim; ++d) {
                    dst[d] += fp[d];
                }
            } else {
                k_traits->to_float(row_p, bm.deq_k_buf.data(), n_k_dim);
                for (int32_t d = 0; d < n_k_dim; ++d) {
                    dst[d] += bm.deq_k_buf[(size_t) d];
                }
            }
        }
        const float inv = 1.0f / (float) cnt;
        for (int32_t d = 0; d < n_k_dim; ++d) {
            dst[d] *= inv;
        }
    };

    auto dma_span = [&](int32_t i0, int32_t i1) -> int32_t {
        if (i1 <= i0) {
            return 0;
        }
        int32_t lo = INT32_MAX;
        int32_t hi = -1;
        for (int32_t i = i0; i < i1; ++i) {
            const int32_t c = cells_in[(size_t) i];
            if (c < lo) lo = c;
            if (c > hi) hi = c;
        }
        const size_t rows = (hi >= lo) ? (size_t) (hi - lo + 1) : 0u;
        bm.raw_k_buf.resize(rows * row_nb);
        if (rows > 0) {
            ggml_backend_tensor_get(
                    k_raw,
                    bm.raw_k_buf.data(),
                    (size_t) (kv_stream_off + lo) * row_nb,
                    rows * row_nb);
        }
        return lo;
    };

    bm.tail_mean_buf.resize((size_t) n_k_dim);
    bm.loc_mean_buf.resize((size_t) n_k_dim);

    if (!cache_ok) {
        // Cold start: single bulk DMA covering [0 .. N)
        const int32_t min_c = dma_span(0, N);
        accum_mean_from_buf(0, k_sink, min_c, kc.sink_mean.data());
        if (n_full > 0) {
            kc.blk_means.resize((size_t) n_full * (size_t) n_k_dim);
            kc.blk_cell0.resize((size_t) n_full);
            for (int32_t b = 0; b < n_full; ++b) {
                const int32_t p0 = mid_lo + b * k_blk;
                accum_mean_from_buf(p0, p0 + k_blk, min_c, kc.blk_means.data() + (size_t) b * (size_t) n_k_dim);
                kc.blk_cell0[(size_t) b] = cells_in[(size_t) p0];
            }
            kc.n_full_blocks = n_full;
        }
        if (tail_len > 0) {
            accum_mean_from_buf(mid_lo + n_full * k_blk, mid_hi, min_c, bm.tail_mean_buf.data());
        }
        accum_mean_from_buf(loc_lo, N, min_c, bm.loc_mean_buf.data());
    } else {
        // Warm steady-state: two tiny <=32KB DMAs (mid-new/tail and local-64) instead of spanning w_loc=512
        const int32_t mid_fetch_lo = mid_lo + b_start * k_blk;
        if (mid_fetch_lo < mid_hi) {
            const int32_t min_mid = dma_span(mid_fetch_lo, mid_hi);
            if (b_start < n_full) {
                kc.blk_means.resize((size_t) n_full * (size_t) n_k_dim);
                kc.blk_cell0.resize((size_t) n_full);
                for (int32_t b = b_start; b < n_full; ++b) {
                    const int32_t p0 = mid_lo + b * k_blk;
                    accum_mean_from_buf(p0, p0 + k_blk, min_mid, kc.blk_means.data() + (size_t) b * (size_t) n_k_dim);
                    kc.blk_cell0[(size_t) b] = cells_in[(size_t) p0];
                }
                kc.n_full_blocks = n_full;
            }
            if (tail_len > 0) {
                accum_mean_from_buf(mid_lo + n_full * k_blk, mid_hi, min_mid, bm.tail_mean_buf.data());
            }
        }
        const int32_t min_loc = dma_span(loc_lo, N);
        accum_mean_from_buf(loc_lo, N, min_loc, bm.loc_mean_buf.data());
    }

    const int32_t last_cached_idx  = (kc.n_full_blocks > 0) ? (mid_lo + kc.n_full_blocks * k_blk - 1) : (k_sink - 1);
    const int32_t last_cached_cell = cells_in[(size_t) last_cached_idx];
    const auto &  kv_cells_seq     = tgt_kv->get_cells(seq_id);
    const llama_pos cached_hi_pos  = ((uint32_t) last_cached_cell < kv_cells_seq.size())
            ? kv_cells_seq.pos_get((uint32_t) last_cached_cell)
            : (llama_pos) std::max<int32_t>(0, anc_pos);

    kc.tgt_kv            = tgt_kv;
    kc.k_type            = k_raw->type;
    kc.seq_id            = seq_id;
    kc.kv_gen            = kv_gen;
    kc.clear_gen         = clear_gen;
    kc.edit_gen          = tgt_kv->get_edit_gen();
    kc.cached_mid_hi_pos = cached_hi_pos;
    kc.tgt_lid           = tgt_lid;
    kc.stream_off     = kv_stream_off;
    kc.last_anc_pos   = anc_pos;
    kc.cached_n_cells = N;
    kc.cached_n_sink  = k_sink;
    kc.cached_w_loc   = w_loc;
    kc.sink_cell0     = cells_in[0];
    kc.sink_cell_last = cells_in[(size_t) (k_sink - 1)];
    kc.n_k_dim        = n_k_dim;

    const int64_t t1_us = prof ? ggml_time_us() : 0;

    auto block_mean_ptr = [&](int32_t b) -> const float * {
        return (b < n_full)
                ? (kc.blk_means.data() + (size_t) b * (size_t) n_k_dim)
                : bm.tail_mean_buf.data();
    };

    bm.block_scores_buf.assign((size_t) n_blocks, 0.0f);

    // When target K is Hadamard-rotated (attn_rot_k_n > 0), k_raw stores H_k * K;
    // skip unrotated target Q projection and use the orthogonal-invariant K_loc · K_blk cosine proxy.
    bool use_tgt_q = valid_prev && aux_prev != nullptr &&
                     tgt_kv->get_attn_rot_k_n() == 0 &&
                     dspine_ensure_bm_q_cache(model_dft, model_tgt, st, slot_idx, tgt_lid);
    if (use_tgt_q) {
        const auto & qc = bm.q_cache[(size_t) slot_idx];
        if (qc.aux_tap_idx < 0 || qc.aux_tap_idx >= 5 ||
            qc.n_embd != (int32_t) model_dft.hparams.n_embd ||
            qc.n_head <= 0 || qc.n_head_kv != n_head_kv || qc.n_hd != n_hd) {
            use_tgt_q = false;
        }
    }
    int64_t t2_us = t1_us;
    if (use_tgt_q) {
        const auto & qc = bm.q_cache[(size_t) slot_idx];
        const int32_t H = qc.n_embd;
        const float * x_in = aux_prev + (size_t) qc.aux_tap_idx * (size_t) H;

        // 1. RMSNorm(x_in) * attn_norm
        double ss = 0.0;
        for (int32_t i = 0; i < H; ++i) {
            ss += (double) x_in[i] * (double) x_in[i];
        }
        const float inv_rms = 1.0f / std::sqrt((float) (ss / (double) H) + qc.eps);
        bm.x_norm_buf.resize((size_t) H);
        for (int32_t i = 0; i < H; ++i) {
            bm.x_norm_buf[(size_t) i] = x_in[i] * inv_rms * qc.attn_norm[(size_t) i];
        }

        // 2. Fast parallel SIMD Q = W_q @ x_norm ([n_head * n_hd])
        const int32_t q_dim = qc.n_head * qc.n_hd;
        bm.q_vec_buf.resize((size_t) q_dim);
        const float * xn    = bm.x_norm_buf.data();
        float       * q_out = bm.q_vec_buf.data();

        dspine_mt_walk_guard pool(st, bm_threads);

        bool q_computed = false;
        if (!qc.wq_raw.empty()) {
            const auto * tc = ggml_get_type_traits_cpu(qc.wq_type);
            if (tc != nullptr && tc->vec_dot != nullptr) {
                const ggml_type vtype = tc->vec_dot_type;
                const void * x_ptr = nullptr;
                if (vtype == GGML_TYPE_F32) {
                    x_ptr = (const void *) xn;
                } else {
                    const auto * x_tc = ggml_get_type_traits_cpu(vtype);
                    if (x_tc != nullptr && x_tc->from_float != nullptr) {
                        bm.x_q_buf.resize(ggml_row_size(vtype, H));
                        x_tc->from_float(xn, bm.x_q_buf.data(), H);
                        x_ptr = bm.x_q_buf.data();
                    }
                }
                if (x_ptr != nullptr) {
                    const uint8_t * w_base   = qc.wq_raw.data();
                    const size_t    row_nb_q = qc.wq_row_bytes;
                    const ggml_vec_dot_t dot_fn = tc->vec_dot;
                    pool.parallel_rows(q_dim, [&](int32_t r0, int32_t r1) {
#if defined(__aarch64__) && (defined(__ARM_FEATURE_DOTPROD) || defined(DSPINE_ARM64_DOTPROD_RUNTIME))
                        if (qc.wq_type == GGML_TYPE_Q8_0 && vtype == GGML_TYPE_Q8_0 && (H & 31) == 0 && dspine_arm64_has_dotprod()) {
                            dspine_mt_matvec_q8_0_q8_0_neon(
                                    q_out + r0, w_base + (size_t) r0 * row_nb_q, row_nb_q,
                                    (const uint8_t *) x_ptr, H, r1 - r0, nullptr);
                            return;
                        }
#endif
                        for (int32_t r = r0; r < r1; ++r) {
                            dot_fn(H, q_out + r, 0, w_base + (size_t) r * row_nb_q, 0, x_ptr, 0, 1);
                        }
                    });
                    q_computed = true;
                }
            }
        }
        if (!q_computed && !qc.wq.empty()) {
            const float * w_f32 = qc.wq.data();
            pool.parallel_rows(q_dim, [&](int32_t r0, int32_t r1) {
                for (int32_t r = r0; r < r1; ++r) {
                    q_out[r] = dspine_sel_dot_f32(w_f32 + (size_t) r * (size_t) H, xn, H);
                }
            });
            q_computed = true;
        }
        t2_us = prof ? ggml_time_us() : 0;

        if (q_computed) {
            // 3. Optional per-head Q-norm + RoPE (NEOX or NORM) + parallel multi-head softmax block scoring
            const int32_t half_rot = qc.n_rot / 2;
            const float   pos_f    = (float) std::max<int32_t>(0, anc_pos);
            const float   kq_scale = 1.0f / std::sqrt((float) qc.n_hd);
            const int32_t gqa_grp  = std::max<int32_t>(1, qc.n_head / std::max<int32_t>(1, qc.n_head_kv));

            bm.cos_r_buf.resize((size_t) half_rot);
            bm.sin_r_buf.resize((size_t) half_rot);
            for (int32_t i = 0; i < half_rot; ++i) {
                const float ang = pos_f * qc.inv_freq[(size_t) i];
                bm.cos_r_buf[(size_t) i] = std::cos(ang);
                bm.sin_r_buf[(size_t) i] = std::sin(ang);
            }

            bm.head_scores_buf.resize((size_t) qc.n_head * (size_t) n_blocks);
            const float * cos_r  = bm.cos_r_buf.data();
            const float * sin_r  = bm.sin_r_buf.data();
            const float * sink_p = kc.sink_mean.data();
            const float * loc_p  = bm.loc_mean_buf.data();

            const auto * f32_tc = ggml_get_type_traits_cpu(GGML_TYPE_F32);
            const ggml_vec_dot_t f32_dot = (f32_tc != nullptr) ? f32_tc->vec_dot : nullptr;

            pool.parallel_items(qc.n_head, 8, 4, [&](int32_t h0, int32_t h1) {
                for (int32_t h = h0; h < h1; ++h) {
                    float * qh = q_out + (size_t) h * (size_t) qc.n_hd;
                    if (qc.has_q_norm) {
                        double hss = 0.0;
                        for (int32_t d = 0; d < qc.n_hd; ++d) {
                            hss += (double) qh[d] * (double) qh[d];
                        }
                        const float hinv = 1.0f / std::sqrt((float) (hss / (double) qc.n_hd) + qc.eps);
                        for (int32_t d = 0; d < qc.n_hd; ++d) {
                            qh[d] = qh[d] * hinv * qc.q_norm[(size_t) d];
                        }
                    }
                    if (qc.rope_neox) {
                        for (int32_t i = 0; i < half_rot; ++i) {
                            const float x0 = qh[i];
                            const float x1 = qh[i + half_rot];
                            const float c  = cos_r[i];
                            const float s  = sin_r[i];
                            qh[i]            = x0 * c - x1 * s;
                            qh[i + half_rot] = x0 * s + x1 * c;
                        }
                    } else {
                        for (int32_t i = 0; i < half_rot; ++i) {
                            const float x0 = qh[2 * i];
                            const float x1 = qh[2 * i + 1];
                            const float c  = cos_r[i];
                            const float s  = sin_r[i];
                            qh[2 * i]     = x0 * c - x1 * s;
                            qh[2 * i + 1] = x0 * s + x1 * c;
                        }
                    }

                    const int32_t kh    = std::min<int32_t>(h / gqa_grp, n_head_kv - 1);
                    const size_t  k_off = (size_t) kh * (size_t) n_hd;

                    auto dot_hd = [&](const float * kp) -> float {
                        float v = 0.0f;
                        if (f32_dot != nullptr) {
                            f32_dot(qc.n_hd, &v, 0, qh, 0, kp, 0, 1);
                        } else {
                            v = dspine_sel_dot_f32(qh, kp, qc.n_hd);
                        }
                        v *= kq_scale;
                        return std::isfinite(v) ? v : -1.0e30f;
                    };

                    float * hs = bm.head_scores_buf.data() + (size_t) h * (size_t) n_blocks;
                    const float s_sink = dot_hd(sink_p + k_off);
                    const float s_loc  = dot_hd(loc_p + k_off);
                    float max_l = std::max(s_sink, s_loc);
                    for (int32_t b = 0; b < n_blocks; ++b) {
                        const float l = dot_hd(block_mean_ptr(b) + k_off);
                        hs[b] = l;
                        if (l > max_l) max_l = l;
                    }
                    float denom = std::exp(s_sink - max_l) + std::exp(s_loc - max_l);
                    for (int32_t b = 0; b < n_blocks; ++b) {
                        const float w = std::exp(hs[b] - max_l);
                        hs[b] = w;
                        denom += w;
                    }
                    const float inv_z = (std::isfinite(denom) && denom > 0.0f) ? (1.0f / denom) : 0.0f;
                    for (int32_t b = 0; b < n_blocks; ++b) {
                        hs[b] *= inv_z;
                    }
                }
            });

            for (int32_t h = 0; h < qc.n_head; ++h) {
                const float * hs = bm.head_scores_buf.data() + (size_t) h * (size_t) n_blocks;
                for (int32_t b = 0; b < n_blocks; ++b) {
                    bm.block_scores_buf[(size_t) b] += hs[b];
                }
            }
        } else {
            use_tgt_q = false;
        }
    }
    if (!use_tgt_q) {
        for (int32_t kh = 0; kh < n_head_kv; ++kh) {
            const float * ql = bm.loc_mean_buf.data() + (size_t) kh * (size_t) n_hd;
            float nq = 1e-6f;
            for (int32_t d = 0; d < n_hd; ++d) {
                nq += ql[d] * ql[d];
            }
            const float inv_nq = 1.0f / std::sqrt(nq);
            for (int32_t b = 0; b < n_blocks; ++b) {
                const float * kb = block_mean_ptr(b) + (size_t) kh * (size_t) n_hd;
                float dot = 0.0f;
                float nk  = 1e-6f;
                for (int32_t d = 0; d < n_hd; ++d) {
                    dot += ql[d] * kb[d];
                    nk  += kb[d] * kb[d];
                }
                const float sim = dot * inv_nq / std::sqrt(nk);
                bm.block_scores_buf[(size_t) b] += std::isfinite(sim) ? sim : 0.0f;
            }
        }
    }

    // Sanitize scores so std::partial_sort always sees a strict weak ordering even under non-finite inputs.
    for (int32_t b = 0; b < n_blocks; ++b) {
        if (!std::isfinite(bm.block_scores_buf[(size_t) b])) {
            bm.block_scores_buf[(size_t) b] = -std::numeric_limits<float>::max();
        }
    }

    // Select top blocks by descending score (deterministic recency tie-break: higher block index wins)
    // until mid_budget cells are filled, then restore strictly ascending block order.
    const int32_t n_need_sort = std::min<int32_t>(
            n_blocks,
            (mid_budget + k_blk - 1) / k_blk + (tail_len > 0 ? 1 : 0));
    bm.order_buf.resize((size_t) n_blocks);
    for (int32_t b = 0; b < n_blocks; ++b) {
        bm.order_buf[(size_t) b] = b;
    }
    std::partial_sort(
            bm.order_buf.begin(), bm.order_buf.begin() + n_need_sort, bm.order_buf.end(),
            [&](int32_t a, int32_t b) {
                const float sa = bm.block_scores_buf[(size_t) a];
                const float sb = bm.block_scores_buf[(size_t) b];
                if (sa != sb) {
                    return sa > sb;
                }
                return a > b;
            });

    bm.chosen_buf.clear();
    bm.chosen_buf.reserve((size_t) n_need_sort);
    int32_t mid_taken = 0;
    for (int32_t i = 0; i < n_need_sort && mid_taken < mid_budget; ++i) {
        const int32_t b     = bm.order_buf[(size_t) i];
        const int32_t p0    = mid_lo + b * k_blk;
        const int32_t p1    = std::min<int32_t>(mid_hi, p0 + k_blk);
        const int32_t avail = std::min<int32_t>(p1 - p0, mid_budget - mid_taken);
        if (avail > 0) {
            bm.chosen_buf.emplace_back(b, avail);
            mid_taken += avail;
        }
    }
    std::sort(bm.chosen_buf.begin(), bm.chosen_buf.end(),
              [](const std::pair<int32_t, int32_t> & a, const std::pair<int32_t, int32_t> & b) {
                  return a.first < b.first;
              });

    out_cells.clear();
    out_cells.reserve((size_t) k_sel);
    out_cells.insert(out_cells.end(), cells_in.begin(), cells_in.begin() + k_sink);
    for (const auto & item : bm.chosen_buf) {
        const int32_t p0 = mid_lo + item.first * k_blk;
        out_cells.insert(out_cells.end(), cells_in.begin() + p0, cells_in.begin() + p0 + item.second);
    }
    out_cells.insert(out_cells.end(), cells_in.end() - w_loc, cells_in.end());

    if (prof) {
        const int64_t t3_us = ggml_time_us();
        bm.prof_calls  += 1;
        bm.prof_dma_us += (t1_us - t0_us);
        bm.prof_q_us   += (t2_us - t1_us);
        bm.prof_sc_us  += (t3_us - t2_us);
        bm.prof_tot_us += (t3_us - t0_us);
        if (bm.prof_calls == 1 || (bm.prof_calls % 200) == 0) {
            const double inv_c = 1.0 / (1000.0 * (double) bm.prof_calls);
            LLAMA_LOG_INFO("[bm-proxy] calls=%lld avg_tot=%.3f ms (dma=%.3f, q_proj=%.3f, score=%.3f) n_kv=%d n_blk=%d thr=%d\n",
                    (long long) bm.prof_calls,
                    (double) bm.prof_tot_us * inv_c,
                    (double) bm.prof_dma_us * inv_c,
                    (double) bm.prof_q_us   * inv_c,
                    (double) bm.prof_sc_us  * inv_c,
                    N, n_blocks, bm_threads);
        }
    }
    return true;
}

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

static bool dspine_tensor_is_htp_dev(const ggml_tensor * t) {
    if (!t || !t->buffer) {
        return false;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(t->buffer);
    ggml_backend_dev_t dev = buft ? ggml_backend_buft_get_device(buft) : nullptr;
    const char * name = dev ? ggml_backend_dev_name(dev) : nullptr;
    return name != nullptr && std::strncmp(name, "HTP", 3) == 0;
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
        const int32_t           * cand_data         = nullptr,
        const float             * unary_data        = nullptr,
        const float             * h_raw_data        = nullptr,
        const float             * gate_data         = nullptr,
        const float             * anc_embd_host_opt = nullptr) {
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

void ensure_dspine_env_loaded(llama_dspine_step_state & st) {
    if (!st.env_cfg.loaded) {
        st.env_cfg = llama_dspine_env_config::from_env();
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
            bool    use_host_embd,
            bool    valid_prev_graph,
            int32_t qsa_rot_k_n,
            int32_t qsa_rot_v_n,
            uint64_t tgt_kv_gen,
            uint64_t tgt_recr_gen,
            uint32_t tgt_kv_alloc,
            uint32_t tgt_kv_n_stream)
        : state(state),
          n_layer(n_layer),
          n_embd(n_embd),
          n_prop(n_prop),
          qsa_n_kv(qsa_n_kv),
          qsp_nh(qsp_nh),
          tail_nh(tail_nh),
          use_ext_clsm(use_ext_clsm),
          has_gdn_state(has_gdn_state),
          use_host_embd(use_host_embd),
          valid_prev_graph(valid_prev_graph),
          qsa_rot_k_n(qsa_rot_k_n),
          qsa_rot_v_n(qsa_rot_v_n),
          tgt_kv_gen(tgt_kv_gen),
          tgt_recr_gen(tgt_recr_gen),
          tgt_kv_alloc(tgt_kv_alloc),
          tgt_kv_n_stream(tgt_kv_n_stream) {}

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
        if (t_anc_rms != nullptr && t_anc_rms->buffer != nullptr) {
            GGML_ASSERT(state->anc_embd_host.size() == (size_t) n_embd);
            double ss = 0.0;
            const float * ep = state->anc_embd_host.data();
            for (int64_t i = 0; i < n_embd; ++i) {
                ss += (double) ep[i] * (double) ep[i];
            }
            const float mean_sq = std::clamp<float>((float) (ss / (double) n_embd), 1.0e-6f, 1.0e30f);
            const float rms     = std::sqrt(mean_sq);
            ggml_backend_tensor_set(t_anc_rms, &rms, 0, sizeof(float));
        }

        buf_pos.resize((size_t) n_prop);
        for (int64_t s = 0; s < n_prop; ++s) {
            buf_pos[s] = state->anc_pos + (int32_t) s;
        }
        ggml_backend_tensor_set(t_pos, buf_pos.data(), 0, sizeof(int32_t) * n_prop);

        if (t_valid_prev != nullptr) {
            const float vp = state->valid_prev ? 1.0f : 0.0f;
            ggml_backend_tensor_set(t_valid_prev, &vp, 0, sizeof(float));
        }

        const size_t h_bytes = (size_t) n_embd * sizeof(float);
        if (t_taps6 != nullptr) {
            buf_taps6.assign((size_t) (6 * n_embd), 0.0f);
            if (state->valid_prev) {
                if (state->aux_prev.size() == (size_t) (5 * n_embd)) {
                    std::memcpy(buf_taps6.data(), state->aux_prev.data(), 5 * h_bytes);
                }
                if (state->h_prev.size() == (size_t) n_embd) {
                    std::memcpy(buf_taps6.data() + 5 * n_embd, state->h_prev.data(), h_bytes);
                }
            }
            ggml_backend_tensor_set(t_taps6, buf_taps6.data(), 0, 6 * h_bytes);

            if (t_res_ctx_5 != nullptr) {
                GGML_ASSERT(state->layer_fusion_probs_loaded &&
                            state->layer_fusion_probs_host.size() == (size_t) (6 * n_layer));
                buf_res_ctx.assign((size_t) n_layer * (size_t) n_embd, 0.0f);
                if (state->valid_prev) {
                    for (int64_t li = 0; li < n_layer; ++li) {
                        const float * w   = state->layer_fusion_probs_host.data() + li * 6;
                        float *       dst = buf_res_ctx.data() + li * n_embd;
                        const float * t0  = buf_taps6.data() + 0 * n_embd;
                        const float * t1  = buf_taps6.data() + 1 * n_embd;
                        const float * t2  = buf_taps6.data() + 2 * n_embd;
                        const float * t3  = buf_taps6.data() + 3 * n_embd;
                        const float * t4  = buf_taps6.data() + 4 * n_embd;
                        const float * t5  = buf_taps6.data() + 5 * n_embd;
                        const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3], w4 = w[4], w5 = w[5];
                        for (int64_t j = 0; j < n_embd; ++j) {
                            dst[j] = w0 * t0[j] + w1 * t1[j] + w2 * t2[j] + w3 * t3[j] + w4 * t4[j] + w5 * t5[j];
                        }
                    }
                }
                ggml_backend_tensor_set(t_res_ctx_5, buf_res_ctx.data(), 0, buf_res_ctx.size() * sizeof(float));
            }
        } else {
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
        }

        // Pre-mask 3-token GDN boundary activations on host so invalid boundary slots are exact 0.
        if (t_gdn_bnd != nullptr && t_gdn_bnd->buffer != nullptr) {
            buf_bnd.assign((size_t) (6 * n_embd), 0.0f);
            if (state->gdn_bnd_34.size() == (size_t) (3 * n_embd)) {
                for (int t = 0; t < 3; ++t) {
                    if (state->gdn_bnd_valid[t]) {
                        std::memcpy(buf_bnd.data() + (size_t) t * n_embd,
                                    state->gdn_bnd_34.data() + (size_t) t * n_embd, h_bytes);
                    }
                }
            }
            if (state->gdn_bnd_38.size() == (size_t) (3 * n_embd)) {
                for (int t = 0; t < 3; ++t) {
                    if (state->gdn_bnd_valid[t]) {
                        std::memcpy(buf_bnd.data() + (size_t) (3 + t) * n_embd,
                                    state->gdn_bnd_38.data() + (size_t) t * n_embd, h_bytes);
                    }
                }
            }
            ggml_backend_tensor_set(t_gdn_bnd, buf_bnd.data(), 0, 6 * h_bytes);
        }

        // QSA attention mask: [qsa_n_kv + n_prop, n_prop]
        // Active prefix [0..n_valid-1] visible (0.0f); padded bucket tail [n_valid..qsa_n_kv-1] masked (-inf);
        // in-block j <= i visible (0.0f), j > i masked (-inf).
        // Cache host-side mask buffers when (n_valid, n_tot) is unchanged, but ALWAYS upload via
        // ggml_backend_tensor_set because gallocr may alias/reuse input tensor memory after its last consumer.
        {
            const int64_t n_valid = std::min<int64_t>(state->qsa_n_kv, qsa_n_kv);
            const int64_t n_tot   = qsa_n_kv + n_prop;
            if (n_valid != last_mask_n_valid || n_tot != last_mask_n_tot) {
                buf_mask.assign((size_t) (n_tot * n_prop), 0.0f);
                for (int64_t i = 0; i < n_prop; ++i) {
                    for (int64_t j = n_valid; j < qsa_n_kv; ++j) {
                        buf_mask[i * n_tot + j] = -INFINITY;
                    }
                    for (int64_t j = i + 1; j < n_prop; ++j) {
                        buf_mask[i * n_tot + (qsa_n_kv + j)] = -INFINITY;
                    }
                }
                if (t_qsa_mask_f16 != nullptr && t_qsa_mask_f16->buffer != nullptr) {
                    buf_mask_f16.resize(buf_mask.size());
                    for (size_t idx = 0; idx < buf_mask.size(); ++idx) {
                        buf_mask_f16[idx] = ggml_fp32_to_fp16(buf_mask[idx]);
                    }
                }
                last_mask_n_valid = n_valid;
                last_mask_n_tot   = n_tot;
            }
            if (t_qsa_mask != nullptr && t_qsa_mask->buffer != nullptr) {
                ggml_backend_tensor_set(t_qsa_mask, buf_mask.data(), 0, buf_mask.size() * sizeof(float));
            }
            if (t_qsa_mask_f16 != nullptr && t_qsa_mask_f16->buffer != nullptr) {
                ggml_backend_tensor_set(t_qsa_mask_f16, buf_mask_f16.data(), 0, buf_mask_f16.size() * sizeof(ggml_fp16_t));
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
                    if (t_gdn_s_ext[gi] != nullptr && t_gdn_s_ext[gi]->buffer != nullptr) {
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
            buf_cells.resize((size_t) qsa_n_kv);
            for (int li = 0; li < n_layer; ++li) {
                if (t_qsa_cells[li] != nullptr) {
                    GGML_ASSERT((int64_t) state->qsa_sel_slots[li].size() >= n_valid);
                    const int32_t pad_cell = (n_valid > 0) ? state->qsa_sel_slots[li][0] : 0;
                    if (n_valid > 0) {
                        std::memcpy(buf_cells.data(), state->qsa_sel_slots[li].data(), (size_t) n_valid * sizeof(int32_t));
                    }
                    for (int64_t j = n_valid; j < qsa_n_kv; ++j) {
                        buf_cells[j] = pad_cell;
                    }
                    ggml_backend_tensor_set(t_qsa_cells[li], buf_cells.data(),
                                            0, (size_t) qsa_n_kv * sizeof(int32_t));
                }
            }
        }

        if (t_gdn_slot != nullptr && t_gdn_slot->buffer != nullptr) {
            const int32_t slot = std::max<int32_t>(0, state->gdn_cell);
            ggml_backend_tensor_set(t_gdn_slot, &slot, 0, sizeof(int32_t));
        }
        if (t_gdn_rows != nullptr && t_gdn_rows->buffer != nullptr) {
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
               params.dspine_n_seq         == 1 &&
               params.dspine_n_prop_active == n_prop &&
               params.dspine_valid_prev    == valid_prev_graph &&
               params.dspine_qsa_n_kv      == qsa_n_kv &&
               params.dspine_use_ext_clsm  == use_ext_clsm &&
               params.dspine_has_gdn_state == has_gdn_state &&
               params.dspine_use_host_embd == use_host_embd &&
               params.dspine_qsa_rot_k_n   == qsa_rot_k_n &&
               params.dspine_qsa_rot_v_n   == qsa_rot_v_n &&
               params.dspine_tgt_kv_gen       == tgt_kv_gen &&
               params.dspine_tgt_recr_gen     == tgt_recr_gen &&
               params.dspine_tgt_kv_alloc     == tgt_kv_alloc &&
               params.dspine_tgt_kv_n_stream  == tgt_kv_n_stream;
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
    const bool    valid_prev_graph;
    const int32_t  qsa_rot_k_n;
    const int32_t  qsa_rot_v_n;
    const uint64_t tgt_kv_gen;
    const uint64_t tgt_recr_gen;
    const uint32_t tgt_kv_alloc;
    const uint32_t tgt_kv_n_stream;

    ggml_tensor * t_anc_tok    = nullptr; // I32 [1] (when !use_host_embd)
    ggml_tensor * t_raw_e_a    = nullptr; // F32 [n_embd, 1] (when use_host_embd)
    ggml_tensor * t_anc_rms    = nullptr; // F32 [1] (host-computed RMS when use_host_embd)
    ggml_tensor * t_pos        = nullptr; // I32 [n_prop]
    ggml_tensor * t_valid_prev = nullptr; // F32 [1] (when !valid_prev_graph)
    ggml_tensor * t_taps6      = nullptr; // F32 [n_embd, 6] combined [aux_prev(5), h_prev(1)]
    ggml_tensor * t_res_ctx_5  = nullptr; // F32 [n_embd, n_layer] host-computed taps6_t @ softmax(layer_fusion_weights)
    ggml_tensor * t_h_prev     = nullptr; // F32 [n_embd, 1]
    ggml_tensor * t_aux_prev   = nullptr; // F32 [n_embd, 5]
    ggml_tensor * t_gdn_bnd    = nullptr; // F32 [n_embd, 6] combined [bnd_34(3), bnd_38(3)]
    ggml_tensor * t_qsa_mask     = nullptr; // F32 [qsa_n_kv + n_prop, n_prop]
    ggml_tensor * t_qsa_mask_f16 = nullptr; // F16 [qsa_n_kv + n_prop, n_prop] (for FLASH_ATTN_EXT)
    ggml_tensor * t_qsp_alibi  = nullptr; // F32 [n_prop, n_prop, qsp_nh]
    ggml_tensor * t_tail_alibi = nullptr; // F32 [n_prop, n_prop, tail_nh]

    std::array<ggml_tensor *, 5> t_qsa_cells = {}; // I32 [qsa_n_kv]
    std::array<ggml_tensor *, 5> t_qsa_k_ext = {}; // F32 [256, 2, qsa_n_kv]
    std::array<ggml_tensor *, 5> t_qsa_v_ext = {}; // F32 [256, 2, qsa_n_kv]
    std::array<ggml_tensor *, 2> t_gdn_s_ext = {}; // F32 [128, 128, 32, 1]
    ggml_tensor *                t_gdn_slot  = nullptr; // I32 [1] direct runtime slot for HTP GDN
    ggml_tensor *                t_gdn_rows  = nullptr; // I32 [64] chunked GDN state row indices (when n_rs > 1)

    // Persistent scratch buffers & mask cache (zero per-step heap allocations)
    int64_t                  last_mask_n_valid = -1;
    int64_t                  last_mask_n_tot   = -1;
    std::vector<int32_t>     buf_pos;
    std::vector<float>       buf_taps6;
    std::vector<float>       buf_res_ctx;
    std::vector<float>       buf_bnd;
    std::vector<float>       buf_mask;
    std::vector<ggml_fp16_t> buf_mask_f16;
    std::vector<int32_t>     buf_cells;
};

// Graph input carrier for batched multi-sequence DSpine2 draft step (N > 1 active sequences,
// each with B = num_proposals = 7 draft slots; packed as [*, B, N] / [*, B * N]).
class llm_graph_input_dspine_batch : public llm_graph_input_i {
public:
    llm_graph_input_dspine_batch(
            const llama_dspine_step_state * state,
            int64_t  n_seq,
            int64_t  n_layer,
            int64_t  n_embd,
            int64_t  n_prop,
            int64_t  qsa_n_kv,
            int64_t  qsp_nh,
            int64_t  tail_nh,
            bool     any_gdn_state,
            bool     all_gdn_graph,
            bool     gdn_from_snap,
            int32_t  gdn_snap_base,
            bool     use_host_embd,
            int32_t  qsa_rot_k_n,
            int32_t  qsa_rot_v_n,
            uint64_t tgt_kv_gen,
            uint64_t tgt_recr_gen,
            uint32_t tgt_kv_alloc,
            uint32_t tgt_kv_n_stream)
        : state(state),
          n_seq(n_seq),
          n_layer(n_layer),
          n_embd(n_embd),
          n_prop(n_prop),
          qsa_n_kv(qsa_n_kv),
          qsp_nh(qsp_nh),
          tail_nh(tail_nh),
          any_gdn_state(any_gdn_state),
          all_gdn_graph(all_gdn_graph),
          gdn_from_snap(gdn_from_snap),
          gdn_snap_base(gdn_snap_base),
          use_host_embd(use_host_embd),
          qsa_rot_k_n(qsa_rot_k_n),
          qsa_rot_v_n(qsa_rot_v_n),
          tgt_kv_gen(tgt_kv_gen),
          tgt_recr_gen(tgt_recr_gen),
          tgt_kv_alloc(tgt_kv_alloc),
          tgt_kv_n_stream(tgt_kv_n_stream) {}

    void set_input(const llama_ubatch * ubatch) override {
        GGML_UNUSED(ubatch);
        GGML_ASSERT(state != nullptr && state->active && state->n_seq == n_seq);
        GGML_ASSERT((int64_t) state->batch_seqs.size() == n_seq);

        if (t_anc_tok != nullptr) {
            buf_anc_tok.resize((size_t) n_seq);
            for (int64_t b = 0; b < n_seq; ++b) {
                buf_anc_tok[b] = state->batch_seqs[b].anc_tok;
            }
            ggml_backend_tensor_set(t_anc_tok, buf_anc_tok.data(), 0, (size_t) n_seq * sizeof(int32_t));
        }
        if (t_raw_e_a != nullptr) {
            GGML_ASSERT(state->batch_anc_embd_host.size() == (size_t) (n_seq * n_embd));
            ggml_backend_tensor_set(t_raw_e_a, state->batch_anc_embd_host.data(), 0,
                    (size_t) (n_seq * n_embd) * sizeof(float));
        }
        if (t_anc_rms != nullptr) {
            GGML_ASSERT(state->batch_anc_rms_host.size() == (size_t) n_seq);
            ggml_backend_tensor_set(t_anc_rms, state->batch_anc_rms_host.data(), 0,
                    (size_t) n_seq * sizeof(float));
        }

        buf_pos.resize((size_t) (n_prop * n_seq));
        for (int64_t b = 0; b < n_seq; ++b) {
            const int32_t p0 = state->batch_seqs[b].anc_pos;
            for (int64_t s = 0; s < n_prop; ++s) {
                buf_pos[b * n_prop + s] = p0 + (int32_t) s;
            }
        }
        ggml_backend_tensor_set(t_pos, buf_pos.data(), 0, buf_pos.size() * sizeof(int32_t));

        buf_vp.resize((size_t) n_seq);
        for (int64_t b = 0; b < n_seq; ++b) {
            buf_vp[b] = state->batch_seqs[b].valid_prev ? 1.0f : 0.0f;
        }
        ggml_backend_tensor_set(t_valid_prev, buf_vp.data(), 0, buf_vp.size() * sizeof(float));

        const size_t h_bytes = (size_t) n_embd * sizeof(float);
        buf_taps6.assign((size_t) (6 * n_embd * n_seq), 0.0f);
        for (int64_t b = 0; b < n_seq; ++b) {
            const auto & seq = state->batch_seqs[b];
            if (seq.valid_prev) {
                float * dst_b = buf_taps6.data() + (size_t) b * (size_t) (6 * n_embd);
                if (seq.aux_prev != nullptr) {
                    std::memcpy(dst_b, seq.aux_prev, 5 * h_bytes);
                }
                if (seq.h_prev != nullptr) {
                    std::memcpy(dst_b + 5 * n_embd, seq.h_prev, h_bytes);
                }
            }
        }
        ggml_backend_tensor_set(t_taps6, buf_taps6.data(), 0, buf_taps6.size() * sizeof(float));

        if (t_res_ctx_5 != nullptr) {
            GGML_ASSERT(state->layer_fusion_probs_loaded &&
                        state->layer_fusion_probs_host.size() == (size_t) (6 * n_layer));
            buf_res_ctx.assign((size_t) (n_layer * n_embd * n_seq), 0.0f);
            for (int64_t b = 0; b < n_seq; ++b) {
                if (!state->batch_seqs[b].valid_prev) {
                    continue;
                }
                const float * taps_b = buf_taps6.data() + (size_t) b * (size_t) (6 * n_embd);
                const float * t0 = taps_b + 0 * n_embd;
                const float * t1 = taps_b + 1 * n_embd;
                const float * t2 = taps_b + 2 * n_embd;
                const float * t3 = taps_b + 3 * n_embd;
                const float * t4 = taps_b + 4 * n_embd;
                const float * t5 = taps_b + 5 * n_embd;
                float * res_b = buf_res_ctx.data() + (size_t) b * (size_t) (n_layer * n_embd);
                for (int64_t li = 0; li < n_layer; ++li) {
                    const float * w   = state->layer_fusion_probs_host.data() + li * 6;
                    float *       dst = res_b + li * n_embd;
                    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3], w4 = w[4], w5 = w[5];
                    for (int64_t j = 0; j < n_embd; ++j) {
                        dst[j] = w0 * t0[j] + w1 * t1[j] + w2 * t2[j] + w3 * t3[j] + w4 * t4[j] + w5 * t5[j];
                    }
                }
            }
            ggml_backend_tensor_set(t_res_ctx_5, buf_res_ctx.data(), 0, buf_res_ctx.size() * sizeof(float));
        }

        // Pre-mask per-sequence 3-token GDN boundary activations: [H, 3, N] for each of the 2 GDN target layers.
        if (t_gdn_bnd_0 != nullptr && t_gdn_bnd_0->buffer != nullptr) {
            buf_bnd_0.assign((size_t) (3 * n_embd * n_seq), 0.0f);
            for (int64_t b = 0; b < n_seq; ++b) {
                const auto & seq = state->batch_seqs[b];
                if (seq.gdn_bnd_34 != nullptr) {
                    float * dst_b = buf_bnd_0.data() + (size_t) b * (size_t) (3 * n_embd);
                    for (int t = 0; t < 3; ++t) {
                        if (seq.gdn_bnd_valid[t]) {
                            std::memcpy(dst_b + (size_t) t * n_embd, seq.gdn_bnd_34 + (size_t) t * n_embd, h_bytes);
                        }
                    }
                }
            }
            ggml_backend_tensor_set(t_gdn_bnd_0, buf_bnd_0.data(), 0, buf_bnd_0.size() * sizeof(float));
        }
        if (t_gdn_bnd_1 != nullptr && t_gdn_bnd_1->buffer != nullptr) {
            buf_bnd_1.assign((size_t) (3 * n_embd * n_seq), 0.0f);
            for (int64_t b = 0; b < n_seq; ++b) {
                const auto & seq = state->batch_seqs[b];
                if (seq.gdn_bnd_38 != nullptr) {
                    float * dst_b = buf_bnd_1.data() + (size_t) b * (size_t) (3 * n_embd);
                    for (int t = 0; t < 3; ++t) {
                        if (seq.gdn_bnd_valid[t]) {
                            std::memcpy(dst_b + (size_t) t * n_embd, seq.gdn_bnd_38 + (size_t) t * n_embd, h_bytes);
                        }
                    }
                }
            }
            ggml_backend_tensor_set(t_gdn_bnd_1, buf_bnd_1.data(), 0, buf_bnd_1.size() * sizeof(float));
        }

        // Per-sequence QSA attention mask: [qsa_n_kv + n_prop, n_prop, 1, n_seq]
        {
            const int64_t n_tot = qsa_n_kv + n_prop;
            const size_t  slice = (size_t) (n_tot * n_prop);
            buf_mask.assign(slice * (size_t) n_seq, 0.0f);
            for (int64_t b = 0; b < n_seq; ++b) {
                const int64_t n_valid = std::min<int64_t>(state->batch_seqs[b].qsa_n_kv, qsa_n_kv);
                float * mb = buf_mask.data() + (size_t) b * slice;
                for (int64_t i = 0; i < n_prop; ++i) {
                    for (int64_t j = n_valid; j < qsa_n_kv; ++j) {
                        mb[i * n_tot + j] = -INFINITY;
                    }
                    for (int64_t j = i + 1; j < n_prop; ++j) {
                        mb[i * n_tot + (qsa_n_kv + j)] = -INFINITY;
                    }
                }
            }
            if (t_qsa_mask != nullptr && t_qsa_mask->buffer != nullptr) {
                ggml_backend_tensor_set(t_qsa_mask, buf_mask.data(), 0, buf_mask.size() * sizeof(float));
            }
            if (t_qsa_mask_f16 != nullptr && t_qsa_mask_f16->buffer != nullptr) {
                buf_mask_f16.resize(buf_mask.size());
                for (size_t idx = 0; idx < buf_mask.size(); ++idx) {
                    buf_mask_f16[idx] = ggml_fp32_to_fp16(buf_mask[idx]);
                }
                ggml_backend_tensor_set(t_qsa_mask_f16, buf_mask_f16.data(), 0,
                        buf_mask_f16.size() * sizeof(ggml_fp16_t));
            }
        }

        if (t_qsp_alibi != nullptr && t_qsp_alibi->buffer != nullptr) {
            std::vector<float> alibi((size_t) (n_prop * n_prop * qsp_nh), 0.0f);
            for (int64_t h = 0; h < qsp_nh; ++h) {
                const float slope = -0.25f * std::pow(2.0f, (float) h / (float) std::max<int64_t>(1, qsp_nh - 1));
                for (int64_t i = 0; i < n_prop; ++i) {
                    for (int64_t j = 0; j < n_prop; ++j) {
                        alibi[(h * n_prop + i) * n_prop + j] = (j <= i) ? (slope * (float) (i - j)) : -INFINITY;
                    }
                }
            }
            ggml_backend_tensor_set(t_qsp_alibi, alibi.data(), 0, alibi.size() * sizeof(float));
        }

        if (t_tail_alibi != nullptr && t_tail_alibi->buffer != nullptr) {
            std::vector<float> alibi((size_t) (n_prop * n_prop * tail_nh), 0.0f);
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

        if (qsa_n_kv > 0) {
            buf_cells.resize((size_t) (qsa_n_kv * n_seq));
            for (int li = 0; li < n_layer; ++li) {
                if (t_qsa_cells[li] == nullptr) {
                    continue;
                }
                // Pick any guaranteed-written finite cell in the batch as fallback pad for sequences with qsa_n_kv == 0
                // (padded entries are always masked -INFINITY, and using a written cell eliminates any 0*NaN risk).
                int32_t fallback_cell = 0;
                for (int64_t b = 0; b < n_seq; ++b) {
                    if (state->batch_seqs[b].qsa_n_kv > 0 && !state->batch_seqs[b].qsa_sel_slots[li].empty()) {
                        fallback_cell = state->batch_seqs[b].qsa_sel_slots[li][0];
                        break;
                    }
                }
                for (int64_t b = 0; b < n_seq; ++b) {
                    const auto & seq = state->batch_seqs[b];
                    const int64_t n_valid = std::min<int64_t>(seq.qsa_n_kv, qsa_n_kv);
                    int32_t * dst_b = buf_cells.data() + (size_t) b * (size_t) qsa_n_kv;
                    GGML_ASSERT((int64_t) seq.qsa_sel_slots[li].size() >= n_valid);
                    const int32_t pad_cell = (n_valid > 0) ? seq.qsa_sel_slots[li][0] : fallback_cell;
                    if (n_valid > 0) {
                        std::memcpy(dst_b, seq.qsa_sel_slots[li].data(), (size_t) n_valid * sizeof(int32_t));
                    }
                    for (int64_t j = n_valid; j < qsa_n_kv; ++j) {
                        dst_b[j] = pad_cell;
                    }
                }
                ggml_backend_tensor_set(t_qsa_cells[li], buf_cells.data(), 0, buf_cells.size() * sizeof(int32_t));
            }
        }

        if (t_gdn_rows != nullptr && t_gdn_rows->buffer != nullptr) {
            static constexpr int32_t k_gdn_chunk_rows = 64;
            buf_gdn_rows.resize((size_t) (k_gdn_chunk_rows * n_seq));
            for (int64_t b = 0; b < n_seq; ++b) {
                const auto & seq = state->batch_seqs[b];
                int32_t slot = 0;
                if (seq.has_gdn_state) {
                    const int32_t raw_cell = std::max<int32_t>(0, seq.gdn_cell);
                    slot = gdn_from_snap ? std::max<int32_t>(0, raw_cell - gdn_snap_base) : raw_cell;
                }
                const int32_t base = slot * k_gdn_chunk_rows;
                for (int32_t r = 0; r < k_gdn_chunk_rows; ++r) {
                    buf_gdn_rows[b * k_gdn_chunk_rows + r] = base + r;
                }
            }
            ggml_backend_tensor_set(t_gdn_rows, buf_gdn_rows.data(), 0, buf_gdn_rows.size() * sizeof(int32_t));
        }

        if (t_has_gdn != nullptr && t_has_gdn->buffer != nullptr) {
            buf_has_gdn.resize((size_t) n_seq);
            for (int64_t b = 0; b < n_seq; ++b) {
                buf_has_gdn[b] = state->batch_seqs[b].has_gdn_state ? 1.0f : 0.0f;
            }
            ggml_backend_tensor_set(t_has_gdn, buf_has_gdn.data(), 0, buf_has_gdn.size() * sizeof(float));
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        return params.dspine_active &&
               params.dspine_n_seq            == n_seq &&
               params.dspine_valid_prev       == all_gdn_graph &&
               params.dspine_qsa_n_kv         == qsa_n_kv &&
               !params.dspine_use_ext_clsm &&
               params.dspine_has_gdn_state    == any_gdn_state &&
               params.dspine_gdn_from_snap    == gdn_from_snap &&
               params.dspine_use_host_embd    == use_host_embd &&
               params.dspine_qsa_rot_k_n      == qsa_rot_k_n &&
               params.dspine_qsa_rot_v_n      == qsa_rot_v_n &&
               params.dspine_tgt_kv_gen       == tgt_kv_gen &&
               params.dspine_tgt_recr_gen     == tgt_recr_gen &&
               params.dspine_tgt_kv_alloc     == tgt_kv_alloc &&
               params.dspine_tgt_kv_n_stream  == tgt_kv_n_stream;
    }

    const llama_dspine_step_state * state;
    const int64_t  n_seq;
    const int64_t  n_layer;
    const int64_t  n_embd;
    const int64_t  n_prop;
    const int64_t  qsa_n_kv;
    const int64_t  qsp_nh;
    const int64_t  tail_nh;
    const bool     any_gdn_state;
    const bool     all_gdn_graph;
    const bool     gdn_from_snap;
    const int32_t  gdn_snap_base;
    const bool     use_host_embd;
    const int32_t  qsa_rot_k_n;
    const int32_t  qsa_rot_v_n;
    const uint64_t tgt_kv_gen;
    const uint64_t tgt_recr_gen;
    const uint32_t tgt_kv_alloc;
    const uint32_t tgt_kv_n_stream;

    ggml_tensor * t_anc_tok      = nullptr; // I32 [n_seq]
    ggml_tensor * t_raw_e_a      = nullptr; // F32 [n_embd, n_seq]
    ggml_tensor * t_anc_rms      = nullptr; // F32 [1, 1, n_seq]
    ggml_tensor * t_pos          = nullptr; // I32 [n_prop * n_seq]
    ggml_tensor * t_valid_prev   = nullptr; // F32 [1, n_seq]
    ggml_tensor * t_taps6        = nullptr; // F32 [n_embd, 6, n_seq]
    ggml_tensor * t_res_ctx_5    = nullptr; // F32 [n_embd, n_layer, n_seq]
    ggml_tensor * t_gdn_bnd_0    = nullptr; // F32 [n_embd, 3, n_seq]
    ggml_tensor * t_gdn_bnd_1    = nullptr; // F32 [n_embd, 3, n_seq]
    ggml_tensor * t_qsa_mask     = nullptr; // F32 [qsa_n_kv + n_prop, n_prop, 1, n_seq]
    ggml_tensor * t_qsa_mask_f16 = nullptr; // F16 [qsa_n_kv + n_prop, n_prop, 1, n_seq]
    ggml_tensor * t_qsp_alibi    = nullptr; // F32 [n_prop, n_prop, qsp_nh]
    ggml_tensor * t_tail_alibi   = nullptr; // F32 [n_prop, n_prop, tail_nh]
    std::array<ggml_tensor *, 5> t_qsa_cells = {}; // I32 [qsa_n_kv * n_seq]
    ggml_tensor * t_gdn_rows     = nullptr; // I32 [64 * n_seq]
    ggml_tensor * t_has_gdn      = nullptr; // F32 [1, 1, 1, n_seq]

    std::vector<int32_t>     buf_anc_tok;
    std::vector<int32_t>     buf_pos;
    std::vector<float>       buf_vp;
    std::vector<float>       buf_taps6;
    std::vector<float>       buf_res_ctx;
    std::vector<float>       buf_bnd_0;
    std::vector<float>       buf_bnd_1;
    std::vector<float>       buf_mask;
    std::vector<ggml_fp16_t> buf_mask_f16;
    std::vector<int32_t>     buf_cells;
    std::vector<int32_t>     buf_gdn_rows;
    std::vector<float>       buf_has_gdn;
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

    {
        std::string mt_type_str;
        if (ml.get_key(LLM_KV_DSPINE_MINITAIL_TYPE, mt_type_str, false)) {
            if (mt_type_str == "gru") {
                hparams.dspine_minitail_type = LLAMA_DSPINE_MINITAIL_TYPE_GRU;
            } else if (mt_type_str.empty() || mt_type_str == "none") {
                hparams.dspine_minitail_type = LLAMA_DSPINE_MINITAIL_TYPE_NONE;
            } else {
                throw std::runtime_error("Unsupported dspine.minitail.type: '" + mt_type_str + "'");
            }
        }
        ml.get_key(LLM_KV_DSPINE_MINITAIL_DIM,   hparams.dspine_minitail_dim,   false);
        ml.get_key(LLM_KV_DSPINE_MINITAIL_TOP_K, hparams.dspine_minitail_top_k, false);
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

    LLAMA_LOG_INFO("%s: DSpine2/CLSM-DFlash block_size = %u (proposals = %u), n_layer = %u, k_sel = %u, w_loc = %u, sel_rank = %u, sel_topk = %u, minitail = %s (dim=%u, top_k=%u)\n",
            __func__, hparams.dflash_block_size, hparams.dflash_block_size - 1,
            hparams.n_layer, hparams.dspine_k_sel, hparams.dspine_w_loc,
            hparams.dflash_selector_rank, hparams.dflash_selector_top_k,
            hparams.dspine_minitail_type == LLAMA_DSPINE_MINITAIL_TYPE_GRU ? "gru" : "none",
            hparams.dspine_minitail_dim, hparams.dspine_minitail_top_k);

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

    // Resolve MiniTail activation before creating output.weight so CPU-only runs keep output.weight
    // in plain host CPU layout (zero-copy row dots instead of opaque CPU_REPACK).
    const struct ggml_tensor * mt_meta = ml.get_tensor_meta("minitail.h_proj.weight");
    if (hparams.dspine_minitail_type == LLAMA_DSPINE_MINITAIL_TYPE_GRU && mt_meta == nullptr) {
        throw std::runtime_error("DSpine2 dspine.minitail.type='gru' requires 'minitail.h_proj.weight'");
    }
    std::string mt_type_kv;
    const bool mt_type_explicit = ml.get_key(LLM_KV_DSPINE_MINITAIL_TYPE, mt_type_kv, false);
    const bool load_minitail = (mt_meta != nullptr) &&
            (hparams.dspine_minitail_type == LLAMA_DSPINE_MINITAIL_TYPE_GRU || !mt_type_explicit);
    if (load_minitail) {
        hparams.dspine_minitail_type = LLAMA_DSPINE_MINITAIL_TYPE_GRU;
    }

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

    // Optional CLSM-DFlash MiniTail-GRU reranker (ALL CPU host RAM — 0 MiB HTP0 ION;
    // supports both Pure MiniTail without Markov tables and Hybrid MiniTail + Markov)
    if (load_minitail) {
        if (hparams.dspine_minitail_dim == 0) {
            hparams.dspine_minitail_dim = (uint32_t) mt_meta->ne[1];
        }
        if (hparams.dspine_minitail_top_k == 0) {
            hparams.dspine_minitail_top_k = 32;
        }
        const int64_t d_mt = (int64_t) hparams.dspine_minitail_dim;
        dspine.minitail_h_proj   = create_tensor(tn(LLM_TENSOR_DSPINE_MINITAIL_H_PROJ,   "weight"), { n_embd, d_mt },     0);
        dspine.minitail_emb_proj = create_tensor(tn(LLM_TENSOR_DSPINE_MINITAIL_EMB_PROJ, "weight"), { n_embd, d_mt },     0);
        dspine.minitail_in_norm  = create_tensor(tn(LLM_TENSOR_DSPINE_MINITAIL_IN_NORM,  "weight"), { d_mt },             0);
        dspine.minitail_gru_ih_w = create_tensor(tn(LLM_TENSOR_DSPINE_MINITAIL_GRU_IH,   "weight"), { d_mt, 3 * d_mt },   0);
        dspine.minitail_gru_ih_b = create_tensor(tn(LLM_TENSOR_DSPINE_MINITAIL_GRU_IH,   "bias"),   { 3 * d_mt },         0);
        dspine.minitail_gru_hh_w = create_tensor(tn(LLM_TENSOR_DSPINE_MINITAIL_GRU_HH,   "weight"), { d_mt, 3 * d_mt },   0);
        dspine.minitail_gru_hh_b = create_tensor(tn(LLM_TENSOR_DSPINE_MINITAIL_GRU_HH,   "bias"),   { 3 * d_mt },         0);
        dspine.minitail_out_norm = create_tensor(tn(LLM_TENSOR_DSPINE_MINITAIL_OUT_NORM, "weight"), { d_mt },             0);
        dspine.minitail_out_proj = create_tensor(tn(LLM_TENSOR_DSPINE_MINITAIL_OUT_PROJ, "weight"), { d_mt, n_embd },     0);
        dspine.minitail_alpha    = create_tensor(tn(LLM_TENSOR_DSPINE_MINITAIL_ALPHA),              { 1 },                0);
        LLAMA_LOG_INFO("%s: CLSM-DFlash MiniTail-GRU loaded: dim = %u, top_k = %u, mode = %s (CPU host RAM, 0 MiB ION)\n",
                __func__, hparams.dspine_minitail_dim, hparams.dspine_minitail_top_k,
                dflash_selector_hidden != nullptr ? "hybrid" : "pure");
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
    const bool minimal_spine_mode = (n_hops > 0 && ml.get_tensor_meta("bridge_cluster_tok_ids") == nullptr);
    int64_t    n_minimal_hops     = 0;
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
            dl.clsm_h_down     = create_tensor(tn(LLM_TENSOR_DSPINE_CLSM_H_DOWN,     "weight", i), { n_embd, clsm_rank }, TENSOR_NOT_REQUIRED);
            dl.clsm_s_down     = create_tensor(tn(LLM_TENSOR_DSPINE_CLSM_S_DOWN,     "weight", i), { 2 * n_head, clsm_rank }, TENSOR_NOT_REQUIRED);
            dl.clsm_s_down_b   = create_tensor(tn(LLM_TENSOR_DSPINE_CLSM_S_DOWN,     "bias",   i), { clsm_rank }, TENSOR_NOT_REQUIRED);
            dl.clsm_gate_up    = create_tensor(tn(LLM_TENSOR_DSPINE_CLSM_GATE_UP,    "weight", i), { clsm_rank, n_embd }, TENSOR_NOT_REQUIRED);
        }

        const bool layer_has_bridge = minimal_spine_mode
                ? (ml.get_tensor_meta(tn(LLM_TENSOR_DSPINE_BRIDGE_READ_NORM, "weight", i).str().c_str()) != nullptr)
                : (i < n_hops);
        if (layer_has_bridge) {
            if (minimal_spine_mode) {
                ++n_minimal_hops;
            }
            dl.bridge_read_norm  = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_READ_NORM,  "weight", i), { n_embd }, 0);
            dl.bridge_read_gate  = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_READ_GATE,  "weight", i), { n_embd, trans_rank }, 0);
            dl.bridge_read_down  = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_READ_DOWN,  "weight", i), { n_embd, trans_rank }, 0);
            dl.bridge_read_up    = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_READ_UP,    "weight", i), { trans_rank, n_embd }, 0);
            dl.bridge_emb_norm   = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_EMB_NORM,   "weight", i), { n_embd }, 0);
            dl.bridge_state_norm = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_STATE_NORM, "weight", i), { n_embd }, 0);
            dl.bridge_write_proj = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_WRITE_PROJ, "weight", i), { spine_dim, n_embd }, 0);
            if (!minimal_spine_mode) {
                dl.bridge_router     = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_ROUTER,     "weight", i), { n_embd, n_clusters }, 0);
                dl.bridge_ctx_mod    = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_CTX_MOD,    "weight", i), { n_embd, spine_dim }, 0);
                dl.bridge_steer_e    = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_STEER_E,    "weight", i), { n_embd, spine_dim }, 0);
                dl.bridge_steer_out  = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_STEER_OUT,  "weight", i), { 2 * spine_dim, n_embd }, 0);
            }
        }
    }

    if (n_hops > 0) {
        if (minimal_spine_mode && n_minimal_hops > n_hops) {
            throw std::runtime_error(format(
                    "dspine minimal_spine per-layer bridge count (%" PRId64 ") exceeds dspine.bridge.hops (%" PRId64 ")",
                    n_minimal_hops, n_hops));
        }
        dspine.bridge_core_ids       = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_CORE_IDS),       { core_k }, 0);
        dspine.bridge_pfx_q          = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_PFX_Q, "weight"), { n_embd, spine_dim }, 0);
        dspine.bridge_pfx_k          = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_PFX_K, "weight"), { n_embd, spine_dim }, 0);
        dspine.bridge_pfx_v          = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_PFX_V, "weight"), { n_embd, spine_dim }, 0);
        dspine.bridge_raw_inv_temp   = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_RAW_INV_TEMP),   { n_hops }, 0);
        dspine.bridge_read_res_scale = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_READ_RES_SCALE), { n_hops }, 0);
        dspine.bridge_write_scale    = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_WRITE_SCALE),    { n_hops }, 0);
        if (!minimal_spine_mode) {
            dspine.bridge_cluster_toks   = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_CLUSTER_TOKS),   { cluster_cap, n_clusters }, 0);
            dspine.bridge_cluster_mask   = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_CLUSTER_MASK),   { cluster_cap, n_clusters }, 0);
            dspine.bridge_adj_v          = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_ADJ_V, "weight"), { n_embd, spine_dim }, 0);
            dspine.bridge_gate_q         = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_GATE_Q, "weight"), { n_embd, spine_dim }, 0);
            dspine.bridge_gate_e         = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_GATE_E, "weight"), { n_embd, spine_dim }, 0);
            dspine.bridge_gate_biases    = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_GATE_BIASES),    { spine_dim, n_hops }, 0);
            if (n_hops > 1) {
                dspine.bridge_rec_biases = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_REC_BIASES),     { spine_dim, n_hops - 1 }, 0);
            }
            dspine.bridge_steer_scale    = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_STEER_SCALE),    { n_hops }, 0);
            dspine.bridge_innov_norm     = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_INNOV_NORM, "weight"), { n_embd }, 0);
            dspine.bridge_spine_norm     = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_SPINE_NORM, "weight"), { spine_dim }, 0);
            dspine.bridge_innov_down     = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_INNOV_DOWN, "weight"), { n_embd + spine_dim, trans_rank }, 0);
            dspine.bridge_innov_up       = create_tensor(tn(LLM_TENSOR_DSPINE_BRIDGE_INNOV_UP,   "weight"), { trans_rank, n_embd }, 0);
        }
    }

    if (tail_steps > 0) {
        const bool tail_has_lm  = (ml.get_tensor_meta("tail_lm_norm.weight") != nullptr);
        const bool tail_has_pfx = (ml.get_tensor_meta("tail_pfx_q.weight")   != nullptr);
        const int64_t tail_in_dim = (tail_has_lm ? 3 : 2) * n_embd;
        dspine.tail_h_norm     = create_tensor(tn(LLM_TENSOR_DSPINE_TAIL_H_NORM,     "weight"), { n_embd }, 0);
        dspine.tail_embed_norm = create_tensor(tn(LLM_TENSOR_DSPINE_TAIL_EMBED_NORM, "weight"), { n_embd }, 0);
        if (tail_has_lm) {
            dspine.tail_lm_norm = create_tensor(tn(LLM_TENSOR_DSPINE_TAIL_LM_NORM,   "weight"), { n_embd }, 0);
        }
        dspine.tail_gate_proj  = create_tensor(tn(LLM_TENSOR_DSPINE_TAIL_GATE_PROJ,  "weight"), { tail_in_dim, tail_ff }, 0);
        dspine.tail_up_proj    = create_tensor(tn(LLM_TENSOR_DSPINE_TAIL_UP_PROJ,    "weight"), { tail_in_dim, tail_ff }, 0);
        dspine.tail_down_proj  = create_tensor(tn(LLM_TENSOR_DSPINE_TAIL_DOWN_PROJ,  "weight"), { tail_ff, n_embd }, 0);
        if (tail_has_pfx) {
            dspine.tail_pfx_norm = create_tensor(tn(LLM_TENSOR_DSPINE_TAIL_PFX_NORM, "weight"), { n_embd }, 0);
            dspine.tail_pfx_q    = create_tensor(tn(LLM_TENSOR_DSPINE_TAIL_PFX_Q,    "weight"), { n_embd, n_embd }, 0);
            dspine.tail_pfx_k    = create_tensor(tn(LLM_TENSOR_DSPINE_TAIL_PFX_K,    "weight"), { n_embd, n_embd }, 0);
            dspine.tail_pfx_v    = create_tensor(tn(LLM_TENSOR_DSPINE_TAIL_PFX_V,    "weight"), { n_embd, n_embd }, 0);
            dspine.tail_pfx_o    = create_tensor(tn(LLM_TENSOR_DSPINE_TAIL_PFX_O,    "weight"), { n_embd, n_embd }, 0);
        }
    }

    LLAMA_LOG_INFO("%s: DSpine2/CLSM-DFlash config: n_layer = %lld, bridge_hops = %lld, tail_steps = %lld, selector = %s, minitail = %s\n",
            __func__, (long long) n_layer, (long long) n_hops, (long long) tail_steps,
            dflash_selector_hidden != nullptr ? "on" : "off",
            dspine.minitail_h_proj != nullptr ? "gru" : "off");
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

    const int64_t B_full      = (int64_t) hparams.dflash_block_size - 1; // 7
    const int64_t S_snd_full  = B_full - 1;                              // 6
    const int64_t H           = n_embd;                                  // 2048
    const int64_t n_hd        = hparams.n_embd_head_k();                 // 256
    const int64_t qsa_n_kv    = params.dspine_qsa_n_kv;
    const int64_t core_k      = (int64_t) hparams.dspine_qsp_core_k;     // 8192
    const int64_t top_c_k     = (int64_t) hparams.dspine_qsp_top_clusters; // 2
    const int64_t cl_cap      = (int64_t) hparams.dspine_qsp_cluster_cap;  // 256
    const int64_t k_dyn       = top_c_k * cl_cap;                        // 512
    const int64_t spine_dim   = (int64_t) hparams.dspine_qsp_spine_dim;  // 512
    const int64_t qsp_nh      = (int64_t) hparams.dspine_qsp_num_heads;  // 8
    const int64_t qsp_hd      = spine_dim / qsp_nh;                      // 64
    const int64_t tail_nh     = (int64_t) hparams.dspine_tail_num_heads; // 16
    const int64_t tail_hd     = H / tail_nh;                             // 128
    const int32_t tail_steps     = (ds.tail_h_norm == nullptr) ? 0 : std::clamp<int32_t>(params.dspine_tail_steps, 0, (int32_t) B_full);
    const int64_t k_cand         = params.dspine_pass1_topk > 0 ? params.dspine_pass1_topk : (int64_t) hparams.dspine_pass1_topk_cand;
    const bool    no_bridge      = params.dspine_no_bridge || hparams.dspine_bridge_hops == 0 || ds.bridge_core_ids == nullptr;
    const bool    use_selector   = params.dspine_use_selector && tail_steps == 0 && model.dflash_selector_hidden != nullptr;
    const bool    use_minitail   = params.dspine_use_minitail && tail_steps == 0 && ds.minitail_h_proj != nullptr;
    const bool    use_host_embd  = params.dspine_use_host_embd && no_bridge && tail_steps == 0;
    const bool    use_ext        = params.dspine_use_ext_clsm;
    const bool    has_gdn        = params.dspine_has_gdn_state;
    const int32_t qsa_fa_mode    = params.dspine_qsa_fa_mode;
    const bool    has_core_cache = params.dspine_has_core_cache;
    const float   eps            = hparams.f_norm_rms_eps;

    // Causal active-slot shrinking: when zero-bridge/zero-tail single-sequence serving only
    // requests max_out < B_full tokens, every layer (slot_init, causal conv2, causal QSA,
    // causal GDN, per-slot FFN/LM-head) is strictly causal, so computing B < B_full slots
    // is mathematically bit-exact while dropping small batches from HMX into single/dual-pass HVX.
    const bool    can_shrink_b   = (params.dspine_n_seq == 1) && no_bridge && (tail_steps == 0) &&
                                   !params.dspine_capture_debug;
    const int64_t B              = (can_shrink_b && params.dspine_n_prop_active > 0 && params.dspine_n_prop_active < B_full)
            ? (int64_t) params.dspine_n_prop_active
            : B_full;
    const int64_t S_snd          = B - 1;
    const int64_t n_tot_kv       = qsa_n_kv + B;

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

    // Target CLSM memory pools (live mode: supports hybrid-idx Qwen4Exp, hybrid Qwen35MoE, and pure KV cache MiniCPM5)
    const llama_kv_cache         * tgt_kv   = nullptr;
    const llama_memory_recurrent * tgt_recr = nullptr;
    if (!use_ext) {
        bool has_hybrid_idx_unused = false;
        dspine_resolve_target_memory(cparams.ctx_other->get_memory(), tgt_kv, tgt_recr, has_hybrid_idx_unused);
        GGML_ASSERT(tgt_kv != nullptr && "DSpine2 live CLSM requires target KV cache (hybrid or pure KV)");
        if (dspine_model_uses_gdn(model)) {
            GGML_ASSERT(tgt_recr != nullptr && "DSpine2 with GDN readers requires hybrid target memory");
        }
    }

    const int64_t N = params.dspine_n_seq;
    if (N > 1) {
        // ===================================================================
        // Batched Multi-Sequence Graph Path (N > 1 active sequences in ONE graph)
        // Reads all model weights ONCE across M = B * N draft token slots while
        // preserving strict per-sequence isolation (RoPE pos, KV stream, QSA mask,
        // valid_prev, GDN boundary/state, bridge, tail/selector).
        // ===================================================================
        GGML_ASSERT(!use_ext && tgt_kv != nullptr);
        const int64_t M = B * N;
        const bool all_gdn_graph = params.dspine_valid_prev;
        const bool any_gdn_state = params.dspine_has_gdn_state && tgt_recr != nullptr;
        const bool use_host_res_ctx = st.layer_fusion_probs_loaded &&
                                      st.layer_fusion_probs_host.size() == (size_t) (6 * n_layer);
        const int32_t gdn_lid_0 = resolve_dspine_gdn_lid0(ds.gdn_target_layers);
        const ggml_tensor * s0_ref = (any_gdn_state && tgt_recr != nullptr && (size_t) gdn_lid_0 < tgt_recr->s_l.size())
                ? tgt_recr->s_l[gdn_lid_0]
                : nullptr;
        const int32_t gdn_snap_base = (s0_ref != nullptr) ? (int32_t) s0_ref->ne[1] : 1;

        const bool    use_qsa_rot_k = qsa_n_kv > 0 && params.dspine_qsa_rot_k_n > 0;
        const bool    use_qsa_rot_v = qsa_n_kv > 0 && params.dspine_qsa_rot_v_n > 0;
        ggml_tensor * t_qsa_rot_k   = use_qsa_rot_k ? st.t_qsa_rot_k : nullptr;
        ggml_tensor * t_qsa_rot_v   = use_qsa_rot_v ? st.t_qsa_rot_v : nullptr;
        if (use_qsa_rot_k) {
            GGML_ASSERT(t_qsa_rot_k != nullptr && t_qsa_rot_k->ne[0] == params.dspine_qsa_rot_k_n);
        }
        if (use_qsa_rot_v) {
            GGML_ASSERT(t_qsa_rot_v != nullptr && t_qsa_rot_v->ne[0] == params.dspine_qsa_rot_v_n);
        }

        // --- 0. Batched Graph Inputs ---
        auto inp = std::make_unique<llm_graph_input_dspine_batch>(
                &st, N, n_layer, H, B, qsa_n_kv, qsp_nh, tail_nh,
                any_gdn_state, all_gdn_graph, params.dspine_gdn_from_snap, gdn_snap_base,
                use_host_embd,
                params.dspine_qsa_rot_k_n, params.dspine_qsa_rot_v_n,
                params.dspine_tgt_kv_gen, params.dspine_tgt_recr_gen,
                params.dspine_tgt_kv_alloc, params.dspine_tgt_kv_n_stream);

        if (use_host_embd) {
            inp->t_raw_e_a = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, H, N);
            inp->t_anc_rms = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, 1, N);
            ggml_set_input(inp->t_raw_e_a);
            ggml_set_input(inp->t_anc_rms);
        } else {
            inp->t_anc_tok = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, N);
            ggml_set_input(inp->t_anc_tok);
        }
        inp->t_pos        = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, M);
        inp->t_valid_prev = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, N);
        inp->t_taps6      = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, H, 6, N);
        ggml_set_input(inp->t_pos);
        ggml_set_input(inp->t_valid_prev);
        ggml_set_input(inp->t_taps6);

        if (use_host_res_ctx) {
            inp->t_res_ctx_5 = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, H, n_layer, N);
            ggml_set_input(inp->t_res_ctx_5);
        }
        inp->t_gdn_bnd_0 = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, H, 3, N);
        inp->t_gdn_bnd_1 = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, H, 3, N);
        ggml_set_input(inp->t_gdn_bnd_0);
        ggml_set_input(inp->t_gdn_bnd_1);

        if (qsa_fa_mode < 2) {
            inp->t_qsa_mask = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, n_tot_kv, B, 1, N);
            ggml_set_input(inp->t_qsa_mask);
        }
        if (qsa_fa_mode >= 1) {
            inp->t_qsa_mask_f16 = ggml_new_tensor_4d(ctx0, GGML_TYPE_F16, n_tot_kv, B, 1, N);
            ggml_set_input(inp->t_qsa_mask_f16);
        }
        if (!no_bridge) {
            inp->t_qsp_alibi = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, B, B, qsp_nh);
            ggml_set_input(inp->t_qsp_alibi);
        }
        if (tail_steps > 1 && ds.tail_pfx_q != nullptr) {
            inp->t_tail_alibi = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, B, B, tail_nh);
            ggml_set_input(inp->t_tail_alibi);
        }
        if (qsa_n_kv > 0) {
            for (int li = 0; li < n_layer; ++li) {
                inp->t_qsa_cells[li] = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, qsa_n_kv * N);
                ggml_set_input(inp->t_qsa_cells[li]);
            }
        }
        if (any_gdn_state) {
            inp->t_gdn_rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 64 * N);
            ggml_set_input(inp->t_gdn_rows);
            if (!all_gdn_graph) {
                inp->t_has_gdn = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 1, 1, 1, N);
                ggml_set_input(inp->t_has_gdn);
            }
        }

        ggml_tensor * vp_1n  = inp->t_valid_prev;                            // [1, N]
        ggml_tensor * vp_11n = ggml_reshape_3d(ctx0, inp->t_valid_prev, 1, 1, N); // [1, 1, N]

        // --- 1. Batched Entry & 5-Layer Target Context Conditioning ---
        ggml_tensor * raw_e_a = use_host_embd
                ? inp->t_raw_e_a
                : ggml_get_rows(ctx0, tok_embd, inp->t_anc_tok); // [H, N]
        ggml_tensor * anc_rms = use_host_embd
                ? inp->t_anc_rms
                : ggml_reshape_3d(ctx0, ggml_sqrt(ctx0, ggml_clamp(ctx0,
                        ggml_scale(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, raw_e_a)), 1.0f / (float) H),
                        1.0e-6f, 1.0e30f)), 1, 1, N); // [1, 1, N]

        ggml_tensor * t_aux_v = ggml_cont(ctx0, ggml_view_3d(ctx0, inp->t_taps6, H, 5, N,
                inp->t_taps6->nb[1], inp->t_taps6->nb[2], 0)); // [H, 5, N]
        ggml_tensor * t_h_v   = ggml_cont_2d(ctx0, ggml_view_3d(ctx0, inp->t_taps6, H, 1, N,
                inp->t_taps6->nb[1], inp->t_taps6->nb[2], 5 * inp->t_taps6->nb[1]), H, N); // [H, N]

        ggml_tensor * aux_norm = ggml_mul(ctx0, ggml_mul(ctx0, ggml_rms_norm(ctx0, t_aux_v, eps), ds.aux_fusion_norm), vp_11n); // [H, 5, N]
        ggml_tensor * aux_cat  = ggml_reshape_2d(ctx0, aux_norm, 5 * H, N);
        ggml_tensor * aux_lat  = ggml_silu(ctx0, ggml_mul_mat(ctx0, ds.aux_fusion_down, aux_cat)); // [aux_rank, N]
        ggml_tensor * h_fused  = ggml_add(ctx0, t_h_v, ggml_mul_mat(ctx0, ds.aux_fusion_up, aux_lat)); // [H, N]

        // Slot-0 MTP delta
        ggml_tensor * mtp_e     = build_rms_norm_w(ctx0, raw_e_a, ds.mtp_slot0_enorm, eps);
        ggml_tensor * mtp_h     = ggml_mul(ctx0, build_rms_norm_w(ctx0, h_fused, ds.mtp_slot0_hnorm, eps), vp_1n);
        ggml_tensor * mtp_cat   = ggml_concat(ctx0, mtp_e, mtp_h, 0); // [2*H, N]
        ggml_tensor * mtp_delta = ggml_mul(ctx0,
                ggml_mul(ctx0, ggml_mul_mat(ctx0, ds.mtp_slot0_eh_proj, mtp_cat), ds.mtp_slot0_gate),
                vp_1n); // [H, N]

        // Slots 1..6 tail init delta
        ggml_tensor * si_e      = build_rms_norm_w(ctx0, raw_e_a, ds.slot_init_enorm, eps);
        ggml_tensor * si_h      = ggml_mul(ctx0, build_rms_norm_w(ctx0, h_fused, ds.slot_init_hnorm, eps), vp_1n);
        ggml_tensor * si_cat    = ggml_concat(ctx0, si_e, si_h, 0); // [2*H, N]
        ggml_tensor * si_lat    = ggml_silu(ctx0, ggml_mul_mat(ctx0, ds.slot_init_down, si_cat)); // [S_snd*rank, N]
        ggml_tensor * si_lat_3d = ggml_cont(ctx0, ggml_permute(ctx0,
                ggml_reshape_3d(ctx0, si_lat, hparams.dspine_ctx_slot_rank, S_snd, N), 0, 2, 1, 3)); // [rank, N, S_snd]
        ggml_tensor * tail_raw  = ggml_cont(ctx0, ggml_permute(ctx0,
                ggml_mul_mat(ctx0, ds.slot_init_up, si_lat_3d), 0, 2, 1, 3)); // [H, S_snd, N]
        ggml_tensor * tail_delta = ggml_mul(ctx0, tail_raw, vp_11n); // [H, S_snd, N]

        // 5-layer context conditioning deltas
        ggml_tensor * base_ctx  = ggml_reshape_3d(ctx0,
                ggml_mul_mat(ctx0, model.fc, ggml_reshape_2d(ctx0, inp->t_taps6, 6 * H, N)),
                H, 1, N); // [H, 1, N]
        ggml_tensor * res_ctx_5 = nullptr;
        if (use_host_res_ctx) {
            res_ctx_5 = inp->t_res_ctx_5; // [H, n_layer, N]
        } else {
            ggml_tensor * probs_5x6 = ggml_soft_max(ctx0, ds.layer_fusion_weights); // [6, n_layer]
            ggml_tensor * taps6_t   = ggml_cont(ctx0, ggml_transpose(ctx0, inp->t_taps6)); // [6, H, N]
            res_ctx_5 = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_mul_mat(ctx0, probs_5x6, taps6_t))); // [H, n_layer, N]
        }
        ggml_tensor * ctx5_n = build_rms_norm_w(ctx0, ggml_add(ctx0, res_ctx_5, base_ctx), model.output_norm_enc, eps); // [H, n_layer, N]

        std::vector<ggml_tensor *> ctx_deltas(n_layer, nullptr);
        for (int li = 0; li < n_layer; ++li) {
            ggml_tensor * cn_i = ggml_cont_2d(ctx0, ggml_view_3d(ctx0, ctx5_n, H, 1, N,
                    ctx5_n->nb[1], ctx5_n->nb[2], (size_t) li * ctx5_n->nb[1]), H, N); // [H, N]
            ggml_tensor * ci   = ggml_mul_mat(ctx0, model.layers[li].dspine.ctx_inject_proj, cn_i); // [H, N]
            ctx_deltas[li]     = ggml_reshape_3d(ctx0,
                    ggml_mul(ctx0, ggml_mul(ctx0, ci, model.layers[li].dspine.ctx_inject_gate), vp_1n),
                    H, 1, N); // [H, 1, N]
        }

        // Initial h [H, B * N] and hn = input_layernorm_0(h)
        ggml_tensor * h_slot0   = ggml_reshape_3d(ctx0, ggml_add(ctx0, raw_e_a, mtp_delta), H, 1, N); // [H, 1, N]
        ggml_tensor * h_slots16 = ggml_mul(ctx0, ggml_add(ctx0, tail_delta, ds.slot_init_embed), anc_rms); // [H, S_snd, N]
        ggml_tensor * h         = ggml_reshape_2d(ctx0,
                ggml_add(ctx0, ggml_concat(ctx0, h_slot0, h_slots16, 1), ctx_deltas[0]), H, M); // [H, B * N]
        ggml_tensor * hn        = build_rms_norm_w(ctx0, h, model.layers[0].attn_norm, eps);    // [H, B * N]

        const bool minimal_spine   = (!no_bridge && ds.bridge_cluster_toks == nullptr);
        ggml_tensor * lm_core    = nullptr;
        ggml_tensor * emb_core_t = nullptr;
        if (!no_bridge) {
            if (has_core_cache && st.t_lm_core != nullptr && (minimal_spine || st.t_emb_core_t != nullptr)) {
                lm_core    = st.t_lm_core;
                emb_core_t = st.t_emb_core_t;
            } else {
                lm_core = ggml_get_rows(ctx0, lm_head_full, ds.bridge_core_ids); // [H, core_k]
                if (!minimal_spine) {
                    ggml_tensor * emb_core = ggml_get_rows(ctx0, tok_embd, ds.bridge_core_ids);
                    emb_core_t = ggml_cont(ctx0, ggml_transpose(ctx0, emb_core));
                }
            }
        }

        // --- 2. Batched Five-Layer Backbone (QSA + CLSM GDN + Dense SwiGLU + QSP-Bridge) ---
        int32_t    minimal_hop_idx = 0;
        ggml_tensor * q_steer   = nullptr;
        ggml_tensor * u_spine   = nullptr;
        ggml_tensor * e_in_last = nullptr;

        ggml_tensor * s0_cached[2] = { nullptr, nullptr };
        auto get_gdn_state_batched = [&](int32_t target_lid) -> ggml_tensor * {
            const int gi = (target_lid == gdn_lid_0) ? 0 : 1;
            if (s0_cached[gi] != nullptr) {
                return s0_cached[gi];
            }
            ggml_tensor * s_out = nullptr;
            if (!any_gdn_state) {
                s_out = ggml_fill(ctx0, ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 128, 128, 32, N), 0.0f);
            } else {
                ggml_tensor * s_all  = tgt_recr->s_l.at(target_lid);
                ggml_tensor * s_snap = ((size_t) target_lid < tgt_recr->s_snap_l.size()) ? tgt_recr->s_snap_l[target_lid] : nullptr;
                GGML_ASSERT(s_all != nullptr && s_all->ne[0] == 128 * 128 * 32);
                GGML_ASSERT(inp->t_gdn_rows != nullptr);
                ggml_tensor * s_src  = (params.dspine_gdn_from_snap && s_snap != nullptr) ? s_snap : s_all;
                ggml_tensor * s_2d   = ggml_reshape_2d(ctx0, s_src, 8192, 64 * s_src->ne[1]);
                ggml_tensor * s_gath = ggml_get_rows(ctx0, s_2d, inp->t_gdn_rows); // F32 [8192, 64 * N]
                s_out = ggml_reshape_4d(ctx0, s_gath, 128, 128, 32, N);
                if (!all_gdn_graph && inp->t_has_gdn != nullptr) {
                    s_out = ggml_mul(ctx0, s_out, inp->t_has_gdn);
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
            ggml_tensor * hn_conv  = build_dspine_conv2_batched(*this, hn, ak, layer.dflash_attn_conv_base, 0, B, N);

            ggml_tensor * q_in  = q_steer ? ggml_add(ctx0, hn_conv, q_steer) : hn_conv;
            ggml_tensor * kv_in = q_steer ? ggml_add(ctx0, hn_conv, ggml_scale(ctx0, q_steer, 0.5f)) : hn_conv;

            const int32_t gmode = ds.gdn_modes[li];

            // 2A. Batched QSA Reader
            ggml_tensor * Q_full = ggml_mul_mat(ctx0, layer.wq, q_in); // [n_head * 2 * n_hd, M]
            ggml_tensor * K_lin  = ggml_mul_mat(ctx0, layer.wk, kv_in); // [n_head_kv * n_hd, M]
            ggml_tensor * V_lin  = ggml_mul_mat(ctx0, layer.wv, kv_in); // [n_head_kv * n_hd, M]

            // Hoist GDN hn_conv projections so shared-input fan-out matmuls coalesce into
            // contiguous MUL_MAT_NX groups (up to HTP_OP_MAX_OUTPUTS = 4) and keep
            // RMS_NORM_MUL + GLU_SIGMOID and GDN_GATE_PREP + SIGMOID(b_lin) adjacent.
            ggml_tensor * z_lin = nullptr;
            ggml_tensor * lat_h = nullptr;
            ggml_tensor * a_lin = nullptr;
            ggml_tensor * b_lin = nullptr;
            if (gmode > 0) {
                z_lin = ggml_mul_mat(ctx0, dl.gdn_in_proj_z, hn_conv); // [4096, M]
                if (dl.clsm_h_down != nullptr) {
                    lat_h = ggml_mul_mat(ctx0, dl.clsm_h_down, hn_conv); // [128, M]
                }
                if (gmode != 1) {
                    a_lin = ggml_mul_mat(ctx0, dl.gdn_in_proj_a, hn_conv); // [32, M]
                    b_lin = ggml_mul_mat(ctx0, dl.gdn_in_proj_b, hn_conv); // [32, M]
                }
            }

            ggml_build_forward_expand(gf, Q_full);
            ggml_build_forward_expand(gf, K_lin);
            ggml_build_forward_expand(gf, V_lin);
            if (z_lin != nullptr) {
                ggml_build_forward_expand(gf, z_lin);
            }
            if (lat_h != nullptr) {
                ggml_build_forward_expand(gf, lat_h);
            }
            if (a_lin != nullptr) {
                ggml_build_forward_expand(gf, a_lin);
            }
            if (b_lin != nullptr) {
                ggml_build_forward_expand(gf, b_lin);
            }

            ggml_tensor * Q_raw  = ggml_view_3d(ctx0, Q_full, n_hd, n_head, M,
                    ggml_element_size(Q_full) * n_hd * 2,
                    ggml_element_size(Q_full) * n_hd * 2 * n_head, 0);
            ggml_tensor * Q_gate = ggml_cont_2d(ctx0, ggml_view_3d(ctx0, Q_full, n_hd, n_head, M,
                    ggml_element_size(Q_full) * n_hd * 2,
                    ggml_element_size(Q_full) * n_hd * 2 * n_head,
                    ggml_element_size(Q_full) * n_hd), n_hd * n_head, M);

            ggml_tensor * Q = build_rms_norm_w(ctx0, Q_raw, layer.attn_q_norm, eps);
            Q = ggml_rope_ext(ctx0, Q, inp->t_pos, nullptr,
                    n_rot, GGML_ROPE_TYPE_NEOX, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow);
            Q = ggml_mul(ctx0, Q, dl.qsa_q_scale); // [n_hd, n_head, M]

            ggml_tensor * K_blk = ggml_reshape_3d(ctx0, K_lin, n_hd, n_head_kv, M);
            K_blk = build_rms_norm_w(ctx0, K_blk, layer.attn_k_norm, eps);
            K_blk = ggml_rope_ext(ctx0, K_blk, inp->t_pos, nullptr,
                    n_rot, GGML_ROPE_TYPE_NEOX, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow);
            ggml_tensor * V_blk = ggml_reshape_3d(ctx0, V_lin, n_hd, n_head_kv, M);

            if (t_qsa_rot_k != nullptr) {
                Q     = llama_mul_mat_hadamard(ctx0, Q,     t_qsa_rot_k);
                K_blk = llama_mul_mat_hadamard(ctx0, K_blk, t_qsa_rot_k);
            }
            if (t_qsa_rot_v != nullptr) {
                V_blk = llama_mul_mat_hadamard(ctx0, V_blk, t_qsa_rot_v);
            }

            ggml_tensor * Q_4d     = ggml_reshape_4d(ctx0, Q,     n_hd, n_head,    B, N);
            ggml_tensor * K_blk_4d = ggml_reshape_4d(ctx0, K_blk, n_hd, n_head_kv, B, N);
            ggml_tensor * V_blk_4d = ggml_reshape_4d(ctx0, V_blk, n_hd, n_head_kv, B, N);

            ggml_tensor * K_pre = nullptr;
            ggml_tensor * V_pre = nullptr;
            if (qsa_n_kv > 0) {
                const int32_t tl = ds.qsa_target_layers[li];
                ggml_tensor * k_raw = tgt_kv->get_k_raw(tl);
                ggml_tensor * v_raw = tgt_kv->get_v_raw(tl);
                GGML_ASSERT(k_raw != nullptr && v_raw != nullptr);
                const int64_t kv_alloc   = (int64_t) tgt_kv->get_kv_alloc_size();
                const int64_t kv_streams = std::max<int64_t>(1, k_raw->ne[2]);
                const int64_t kv_tot     = kv_alloc * kv_streams;
                GGML_ASSERT(k_raw->ne[1] == kv_alloc && v_raw->ne[1] == kv_alloc);
                GGML_ASSERT(std::max<int64_t>(1, v_raw->ne[2]) == kv_streams);
                GGML_ASSERT(kv_streams == 1 || (size_t) k_raw->nb[2] == (size_t) k_raw->nb[1] * (size_t) kv_alloc);
                ggml_tensor * k_2d = ggml_view_2d(ctx0, k_raw, n_hd * n_head_kv, kv_tot, k_raw->nb[1], 0);
                K_pre = ggml_reshape_4d(ctx0, ggml_get_rows(ctx0, k_2d, inp->t_qsa_cells[li]), n_hd, n_head_kv, qsa_n_kv, N);

                if (!tgt_kv->get_v_trans()) {
                    GGML_ASSERT(kv_streams == 1 || (size_t) v_raw->nb[2] == (size_t) v_raw->nb[1] * (size_t) kv_alloc);
                    ggml_tensor * v_2d = ggml_view_2d(ctx0, v_raw, n_hd * n_head_kv, kv_tot, v_raw->nb[1], 0);
                    V_pre = ggml_reshape_4d(ctx0, ggml_get_rows(ctx0, v_2d, inp->t_qsa_cells[li]), n_hd, n_head_kv, qsa_n_kv, N);
                } else if (kv_streams == 1) {
                    ggml_tensor * v_3d = ggml_view_3d(ctx0, v_raw, kv_alloc, n_head_kv, n_hd,
                            ggml_row_size(v_raw->type, kv_alloc * n_hd),
                            ggml_row_size(v_raw->type, kv_alloc), 0);
                    ggml_tensor * v_nt = ggml_cont(ctx0, ggml_permute(ctx0, v_3d, 2, 1, 0, 3));
                    ggml_tensor * v_2d = ggml_reshape_2d(ctx0, v_nt, n_hd * n_head_kv, kv_alloc);
                    V_pre = ggml_reshape_4d(ctx0, ggml_get_rows(ctx0, v_2d, inp->t_qsa_cells[li]), n_hd, n_head_kv, qsa_n_kv, N);
                } else {
                    ggml_tensor * v_4d = ggml_view_4d(ctx0, v_raw, kv_alloc, n_head_kv, n_hd, kv_streams,
                            ggml_row_size(v_raw->type, kv_alloc * n_hd),
                            ggml_row_size(v_raw->type, kv_alloc),
                            v_raw->nb[2], 0);
                    ggml_tensor * v_nt = ggml_cont(ctx0, ggml_permute(ctx0, v_4d, 2, 1, 0, 3));
                    ggml_tensor * v_2d = ggml_reshape_2d(ctx0, v_nt, n_hd * n_head_kv, kv_tot);
                    V_pre = ggml_reshape_4d(ctx0, ggml_get_rows(ctx0, v_2d, inp->t_qsa_cells[li]), n_hd, n_head_kv, qsa_n_kv, N);
                }
            }

            // Concat in F32 before any F16 cast so CUDA concat (F32-only) works natively for both QSA_FA=0 and QSA_FA=2.
            ggml_tensor * K_all = (qsa_n_kv > 0) ? ggml_concat(ctx0, K_pre, K_blk_4d, 2) : K_blk_4d; // [n_hd, n_head_kv, n_tot_kv, N]
            ggml_tensor * V_all = (qsa_n_kv > 0) ? ggml_concat(ctx0, V_pre, V_blk_4d, 2) : V_blk_4d;
            ggml_tensor * Q_p   = ggml_permute(ctx0, Q_4d,  0, 2, 1, 3); // [n_hd, B, n_head, N]
            ggml_tensor * K_p   = ggml_permute(ctx0, K_all, 0, 2, 1, 3); // [n_hd, n_tot_kv, n_head_kv, N]
            ggml_tensor * V_p   = ggml_permute(ctx0, V_all, 0, 2, 1, 3); // [n_hd, n_tot_kv, n_head_kv, N]

            const float   kq_scale  = 1.0f / std::sqrt((float) n_hd);
            ggml_tensor * O_flat    = nullptr;
            ggml_tensor * qsa_stats = nullptr;

            const bool use_qsa_fa = (qsa_fa_mode >= 1 && gmode == 0) || (qsa_fa_mode >= 2 && gmode > 0);
            if (use_qsa_fa) {
                ggml_tensor * K_f16 = ggml_cast(ctx0, K_p, GGML_TYPE_F16);
                ggml_tensor * V_f16 = ggml_cast(ctx0, V_p, GGML_TYPE_F16);

                if (gmode == 0 || dl.clsm_h_down == nullptr) {
                    ggml_tensor * O_fa = ggml_flash_attn_ext(ctx0, Q_p, K_f16, V_f16, inp->t_qsa_mask_f16, kq_scale, 0.0f, 0.0f);
                    ggml_flash_attn_ext_add_sinks(O_fa, layer.attn_sinks);
                    O_flat = ggml_reshape_2d(ctx0, O_fa, n_hd * n_head, M);
                } else {
                    ggml_tensor * O_kv_fa = ggml_flash_attn_ext(ctx0, Q_p, K_f16, V_f16, inp->t_qsa_mask_f16, kq_scale, 0.0f, 0.0f);
                    ggml_tensor * O_sk_fa = ggml_flash_attn_ext(ctx0, Q_p, K_f16, V_f16, inp->t_qsa_mask_f16, kq_scale, 0.0f, 0.0f);
                    ggml_flash_attn_ext_add_sinks(O_sk_fa, layer.attn_sinks);

                    ggml_tensor * sq_kv      = ggml_clamp(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, O_kv_fa)), 1.0e-12f, 1.0e30f);
                    ggml_tensor * sq_sk      = ggml_sum_rows(ctx0, ggml_sqr(ctx0, O_sk_fa));
                    ggml_tensor * w_kv_t     = ggml_reshape_2d(ctx0,
                            ggml_clamp(ctx0, ggml_sqrt(ctx0, ggml_div(ctx0, sq_sk, sq_kv)), 1.0e-6f, 1.0f - 1.0e-6f),
                            n_head, M);
                    ggml_tensor * p_sink_t   = ggml_scale_bias(ctx0, w_kv_t, -1.0f, 1.0f);
                    ggml_tensor * lse_kv_t   = ggml_add(ctx0, ggml_sub(ctx0, ggml_log(ctx0, w_kv_t), ggml_log(ctx0, p_sink_t)), layer.attn_sinks);
                    ggml_tensor * tanh_lse_t = ggml_tanh(ctx0, ggml_scale(ctx0, lse_kv_t, 0.1f));
                    qsa_stats = ggml_concat(ctx0, p_sink_t, tanh_lse_t, 0); // [2*n_head, M]
                    O_flat    = ggml_reshape_2d(ctx0, O_sk_fa, n_hd * n_head, M);
                }
            } else {
                ggml_tensor * V_t      = ggml_cont(ctx0, ggml_transpose(ctx0, V_p)); // [n_tot_kv, n_hd, n_head_kv, N]
                ggml_tensor * scores   = ggml_add(ctx0,
                        ggml_scale(ctx0, ggml_mul_mat(ctx0, K_p, Q_p), kq_scale),
                        inp->t_qsa_mask); // [n_tot_kv, B, n_head, N]
                ggml_tensor * probs_kv = ggml_soft_max(ctx0, scores); // [n_tot_kv, B, n_head, N]
                ggml_tensor * O_kv     = ggml_mul_mat(ctx0, V_t, probs_kv); // [n_hd, B, n_head, N]

                const int64_t bh      = B * n_head * N;
                ggml_tensor * sc_2d   = ggml_reshape_2d(ctx0, scores,   n_tot_kv, bh);
                ggml_tensor * pr_2d   = ggml_reshape_2d(ctx0, probs_kv, n_tot_kv, bh);
                ggml_tensor * arg_max = ggml_argmax(ctx0, sc_2d); // I32 [bh]
                ggml_tensor * idx_2d  = ggml_reshape_2d(ctx0, arg_max, 1, bh);

                ggml_tensor * sc_max = ggml_reshape_1d(ctx0,
                        ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, sc_2d, 1, n_tot_kv, bh), idx_2d), bh);
                ggml_tensor * p_max  = ggml_reshape_1d(ctx0,
                        ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, pr_2d, 1, n_tot_kv, bh), idx_2d), bh);
                ggml_tensor * lse_kv = ggml_reshape_3d(ctx0, ggml_sub(ctx0, sc_max, ggml_log(ctx0, p_max)), B, n_head, N); // [B, n_head, N]

                ggml_tensor * lse_minus_s = ggml_sub(ctx0, lse_kv, ggml_reshape_3d(ctx0, layer.attn_sinks, 1, n_head, 1)); // [B, n_head, N]
                ggml_tensor * w_kv        = ggml_sigmoid(ctx0, lse_minus_s);
                ggml_tensor * O_sink      = ggml_mul(ctx0, O_kv, ggml_reshape_4d(ctx0, w_kv, 1, B, n_head, N));

                if (gmode > 0 && dl.clsm_h_down != nullptr) {
                    ggml_tensor * p_sink     = ggml_sigmoid(ctx0, ggml_scale(ctx0, lse_minus_s, -1.0f)); // [B, n_head, N]
                    ggml_tensor * p_sink_t   = ggml_cont(ctx0, ggml_transpose(ctx0, p_sink));            // [n_head, B, N]
                    ggml_tensor * tanh_lse_t = ggml_tanh(ctx0, ggml_scale(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, lse_kv)), 0.1f)); // [n_head, B, N]
                    qsa_stats = ggml_reshape_2d(ctx0, ggml_concat(ctx0, p_sink_t, tanh_lse_t, 0), 2 * n_head, M);
                }

                O_flat = ggml_reshape_2d(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, O_sink, 0, 2, 1, 3)), n_hd * n_head, M);
            }

            if (t_qsa_rot_v != nullptr) {
                O_flat = llama_mul_mat_hadamard(ctx0, O_flat, t_qsa_rot_v);
            }

            ggml_tensor * ao_heads = ggml_mul(ctx0, O_flat, ggml_sigmoid(ctx0, Q_gate));
            ggml_tensor * ao       = ggml_mul_mat(ctx0, layer.wo, ao_heads); // [H, M]
            ao = ggml_add(ctx0, ao, ggml_mul_mat(ctx0, dl.qsa_oadapt_up,
                    ggml_silu(ctx0, ggml_mul_mat(ctx0, dl.qsa_oadapt_down, ao))));

            // 2B. Batched CLSM GDN Reader (L2 readonly, L3 & L4 inblock_wy) + CLSM Gate
            if (gmode > 0) {
                const int32_t g_lid = ds.gdn_target_layers[li];
                ggml_tensor * bnd_x = (g_lid == gdn_lid_0) ? inp->t_gdn_bnd_0 : inp->t_gdn_bnd_1; // [H, 3, N]
                ggml_tensor * s0    = get_gdn_state_batched(g_lid); // [128(K), 128(V), 32(H), N]

                ggml_tensor * q_in_cat = ggml_reshape_2d(ctx0,
                        ggml_concat(ctx0, bnd_x, ggml_reshape_3d(ctx0, q_in, H, B, N), 1),
                        H, (3 + B) * N);
                ggml_tensor * q_cat    = ggml_mul_mat(ctx0, dl.gdn_q_proj, q_in_cat); // [2048, (3 + B) * N]
                ggml_tensor * q_sx     = ggml_cont(ctx0, ggml_transpose(ctx0,
                        ggml_reshape_3d(ctx0, q_cat, 2048, 3 + B, N))); // [3 + B, 2048, N]
                ggml_tensor * q_conv   = ggml_silu(ctx0, ggml_ssm_conv(ctx0, q_sx, dl.gdn_conv_q)); // [2048, B, N]

                ggml_tensor * z     = ggml_reshape_4d(ctx0, z_lin, 128, 32, B, N);
                ggml_tensor * gdn_o = nullptr;

                if (gmode == 1) {
                    ggml_tensor * q_l2   = ggml_l2_norm(ctx0, ggml_reshape_4d(ctx0, q_conv, 128, 16, B, N), eps); // [128, 16, B, N]
                    ggml_tensor * q_32   = ggml_repeat_4d(ctx0, q_l2, 128, 32, B, N);
                    ggml_tensor * q_perm = ggml_cont(ctx0, ggml_permute(ctx0, q_32, 0, 2, 1, 3)); // [128(K), B, 32(H), N]
                    ggml_tensor * o_perm = ggml_scale(ctx0, ggml_mul_mat(ctx0, s0, q_perm), 0.08838834764831845f); // [128(V), B, 32(H), N]
                    gdn_o = ggml_cont(ctx0, ggml_permute(ctx0, o_perm, 0, 2, 1, 3)); // [128, 32, B, N]
                } else {
                    ggml_tensor * kv_in_cat = (q_in == hn_conv)
                            ? q_in_cat
                            : ggml_reshape_2d(ctx0, ggml_concat(ctx0, bnd_x, ggml_reshape_3d(ctx0, hn_conv, H, B, N), 1), H, (3 + B) * N);
                    ggml_tensor * kv_cat    = ggml_mul_mat(ctx0, dl.gdn_kv_proj, kv_in_cat); // [6144, (3 + B) * N]
                    if (q_in == hn_conv) {
                        ggml_build_forward_expand(gf, q_cat);
                        ggml_build_forward_expand(gf, kv_cat);
                    }
                    ggml_tensor * kv_sx     = ggml_cont(ctx0, ggml_transpose(ctx0,
                            ggml_reshape_3d(ctx0, kv_cat, 6144, 3 + B, N))); // [3 + B, 6144, N]
                    ggml_tensor * kv_c      = ggml_silu(ctx0, ggml_ssm_conv(ctx0, kv_sx, dl.gdn_conv_kv)); // [6144, B, N]

                    const size_t nb1_kv = kv_c->nb[1];
                    const size_t nb2_kv = kv_c->nb[2];
                    ggml_tensor * k_4d  = ggml_view_4d(ctx0, kv_c, 128, 16, B, N,
                            128 * sizeof(float), nb1_kv, nb2_kv, 0);
                    ggml_tensor * v_4d  = ggml_view_4d(ctx0, kv_c, 128, 32, B, N,
                            128 * sizeof(float), nb1_kv, nb2_kv, 2048 * sizeof(float));

                    ggml_tensor * g_val = ggml_mul(ctx0, ggml_softplus(ctx0, ggml_add(ctx0, a_lin, dl.gdn_dt_bias)), dl.gdn_a); // [32, M]
                    ggml_tensor * g_4d  = ggml_reshape_4d(ctx0, g_val, 1, 32, B, N);
                    ggml_tensor * b_4d  = ggml_reshape_4d(ctx0, ggml_sigmoid(ctx0, b_lin), 1, 32, B, N);

                    ggml_build_forward_expand(gf, q_conv);
                    ggml_build_forward_expand(gf, kv_c);
                    ggml_build_forward_expand(gf, a_lin);
                    ggml_build_forward_expand(gf, b_lin);
                    ggml_build_forward_expand(gf, g_4d);
                    ggml_build_forward_expand(gf, b_4d);
                    ggml_build_forward_expand(gf, s0);

                    ggml_tensor * q_l2    = ggml_l2_norm(ctx0, ggml_reshape_4d(ctx0, q_conv, 128, 16, B, N), eps);
                    ggml_tensor * k_l2    = ggml_l2_norm(ctx0, k_4d, eps);
                    ggml_tensor * gdn_res = ggml_gated_delta_net(ctx0, q_l2, k_l2, v_4d, g_4d, b_4d, s0, /*K=*/1);
                    gdn_o = ggml_view_4d(ctx0, gdn_res, 128, 32, B, N,
                            128 * sizeof(float), 128 * 32 * sizeof(float), (size_t) (128 * 32 * B) * sizeof(float), 0);
                }

                ggml_tensor * o_gated = ggml_mul(ctx0, build_rms_norm_w(ctx0, gdn_o, dl.gdn_norm, eps), ggml_sigmoid(ctx0, z));
                ggml_tensor * go      = ggml_mul_mat(ctx0, dl.gdn_out_proj, ggml_reshape_2d(ctx0, o_gated, 4096, M)); // [H, M]

                if (dl.clsm_h_down != nullptr) {
                    ggml_tensor * lat_s  = ggml_add(ctx0, ggml_mul_mat(ctx0, dl.clsm_s_down, qsa_stats), dl.clsm_s_down_b);
                    ggml_tensor * lat_g  = ggml_silu(ctx0, ggml_add(ctx0, lat_h, lat_s));
                    ggml_tensor * dyn_g  = ggml_mul_mat(ctx0, dl.clsm_gate_up, lat_g);
                    ggml_tensor * gate_c = ggml_add(ctx0, ggml_scale(ctx0, ggml_tanh(ctx0, dyn_g), 0.5f), dl.clsm_base_scale);
                    ao = ggml_add(ctx0, ao, ggml_mul(ctx0, go, gate_c));
                } else {
                    ao = ggml_add(ctx0, ao, ggml_mul(ctx0, go, dl.clsm_base_scale));
                }
            }

            // 2C. Finish Attn Conv + Residual + Optional Pre-MLP Top-16 Minimal Spine Hop -> Post-Attn RMSNorm
            ggml_tensor * ao_fin = build_dspine_conv2_batched(*this, ao, ak, layer.dflash_attn_conv_base, 1, B, N);
            h                    = ggml_add(ctx0, res_attn, ao_fin);
            if (minimal_spine && dl.bridge_read_norm != nullptr) {
                const int32_t hop = minimal_hop_idx++;
                GGML_ASSERT(ds.bridge_read_res_scale != nullptr && hop < ds.bridge_read_res_scale->ne[0]);
                GGML_ASSERT(ds.bridge_raw_inv_temp   != nullptr && hop < ds.bridge_raw_inv_temp->ne[0]);
                GGML_ASSERT(ds.bridge_write_scale    != nullptr && hop < ds.bridge_write_scale->ne[0]);
                GGML_ASSERT(core_k > 0);
                const int32_t k_top_m = (int32_t) std::min<int64_t>(16, core_k);
                const int64_t M_snd = S_snd * N;

                ggml_tensor * h_3d  = ggml_reshape_3d(ctx0, h, H, B, N);
                ggml_tensor * h_snd = ggml_cont_2d(ctx0, ggml_view_3d(ctx0, h_3d, H, S_snd, N,
                        h_3d->nb[1], h_3d->nb[2], 0), H, M_snd); // [H, 6 * N]
                ggml_tensor * hq_n  = build_rms_norm_w(ctx0, h_snd, dl.bridge_read_norm,  eps); // [H, 6 * N]
                ggml_tensor * hn_7  = build_rms_norm_w(ctx0, h,     dl.bridge_state_norm, eps); // [H, 7 * N]

                ggml_tensor * v_act = ggml_swiglu_split(ctx0,
                        ggml_mul_mat(ctx0, dl.bridge_read_gate, hq_n),
                        ggml_mul_mat(ctx0, dl.bridge_read_down, hq_n)); // [trans_rank, 6 * N]
                ggml_tensor * r_sc  = ggml_view_1d(ctx0, ds.bridge_read_res_scale, 1, (size_t) hop * sizeof(float));
                ggml_tensor * h_q   = ggml_add(ctx0, hq_n, ggml_mul(ctx0, ggml_mul_mat(ctx0, dl.bridge_read_up, v_act), r_sc)); // [H, 6 * N]

                // Core-8192 Top-16 Sharp Soft-Token Readout (batched across all N sequences!)
                ggml_tensor * logits_core = ggml_mul_mat(ctx0, lm_core, h_q); // [8192, 6 * N]
                ggml_tensor * top_loc     = ggml_top_k(ctx0, logits_core, k_top_m); // I32 [16, 6 * N]
                ggml_tensor * top_loc_1d  = ggml_reshape_1d(ctx0, top_loc, (int64_t) k_top_m * M_snd);

                ggml_tensor * top_logits  = ggml_reshape_2d(ctx0,
                        ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, logits_core, 1, core_k, M_snd), top_loc),
                        k_top_m, M_snd); // [16, 6 * N]

                ggml_tensor * raw_t  = ggml_view_1d(ctx0, ds.bridge_raw_inv_temp, 1, (size_t) hop * sizeof(float));
                ggml_tensor * beta_t = ggml_scale_bias(ctx0, ggml_sigmoid(ctx0, raw_t), 11.5f, 0.5f); // [1]
                ggml_tensor * p_top  = ggml_soft_max(ctx0, ggml_mul(ctx0, top_logits, beta_t)); // [16, 6 * N]

                ggml_tensor * core_2d   = ggml_reshape_2d(ctx0, ds.bridge_core_ids, 1, core_k);
                ggml_tensor * top_gid   = ggml_reshape_1d(ctx0, ggml_get_rows(ctx0, core_2d, top_loc_1d), (int64_t) k_top_m * M_snd);
                ggml_tensor * emb_top   = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, tok_embd, top_gid), H, k_top_m, M_snd);
                ggml_tensor * emb_top_t = ggml_cont(ctx0, ggml_transpose(ctx0, emb_top)); // [16, H, 6 * N]
                ggml_tensor * e_pred    = ggml_reshape_3d(ctx0,
                        ggml_mul_mat(ctx0, emb_top_t, ggml_reshape_3d(ctx0, p_top, k_top_m, 1, M_snd)), H, S_snd, N); // [H, 6, N]

                ggml_tensor * e_in_7 = ggml_reshape_2d(ctx0,
                        ggml_concat(ctx0, ggml_reshape_3d(ctx0, raw_e_a, H, 1, N), e_pred, 1), H, M); // [H, 7 * N]
                ggml_tensor * en_7   = build_rms_norm_w(ctx0, e_in_7, dl.bridge_emb_norm, eps); // [H, 7 * N]

                // Batched 8-Head 7x7 Causal ALiBi Minimal Spine ([64, 7, 8, N])
                ggml_tensor * q_p   = ggml_mul_mat(ctx0, ds.bridge_pfx_q, hn_7); // [512, 7 * N]
                ggml_tensor * k_p   = ggml_mul_mat(ctx0, ds.bridge_pfx_k, en_7); // [512, 7 * N]
                ggml_tensor * v_p   = ggml_mul_mat(ctx0, ds.bridge_pfx_v, en_7); // [512, 7 * N]

                ggml_tensor * qp_4d = ggml_permute(ctx0, ggml_reshape_4d(ctx0, q_p, qsp_hd, qsp_nh, B, N), 0, 2, 1, 3); // [64, 7, 8, N]
                ggml_tensor * kp_4d = ggml_permute(ctx0, ggml_reshape_4d(ctx0, k_p, qsp_hd, qsp_nh, B, N), 0, 2, 1, 3);
                ggml_tensor * vp_4d = ggml_permute(ctx0, ggml_reshape_4d(ctx0, v_p, qsp_hd, qsp_nh, B, N), 0, 2, 1, 3);
                ggml_tensor * vp_t  = ggml_cont(ctx0, ggml_transpose(ctx0, vp_4d)); // [7, 64, 8, N]

                ggml_tensor * sp_sc  = ggml_add(ctx0, ggml_scale(ctx0, ggml_mul_mat(ctx0, kp_4d, qp_4d), 0.125f), inp->t_qsp_alibi);
                ggml_tensor * sp_pr  = ggml_soft_max(ctx0, sp_sc); // [7, 7, 8, N]
                ggml_tensor * agg_v  = ggml_reshape_2d(ctx0,
                        ggml_cont(ctx0, ggml_permute(ctx0, ggml_mul_mat(ctx0, vp_t, sp_pr), 0, 2, 1, 3)),
                        spine_dim, M); // [512, 7 * N]
                ggml_tensor * wp_out = ggml_mul_mat(ctx0, dl.bridge_write_proj, agg_v); // [H, 7 * N]

                ggml_tensor * h_sqm  = ggml_scale(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, h)), 1.0f / (float) H);
                ggml_tensor * h_rms  = ggml_sqrt(ctx0, ggml_clamp(ctx0, h_sqm, 1.0e-30f, 1.0e30f)); // [1, 7 * N]
                ggml_tensor * w_sc   = ggml_view_1d(ctx0, ds.bridge_write_scale, 1, (size_t) hop * sizeof(float));
                h = ggml_add(ctx0, h, ggml_mul(ctx0, ggml_mul(ctx0, wp_out, h_rms), w_sc));
            }
            hn = build_rms_norm_w(ctx0, h, layer.ffn_norm, eps);

            ggml_tensor * res_mlp = h;
            ggml_tensor * mk      = ggml_mul_mat(ctx0, layer.dflash_ffn_conv_proj, hn);
            ggml_tensor * mlp_in  = build_dspine_conv2_batched(*this, hn, mk, layer.dflash_ffn_conv_base, 0, B, N);

            ggml_tensor * mlp_act = ggml_swiglu_split(ctx0,
                    ggml_mul_mat(ctx0, layer.ffn_gate, mlp_in),
                    ggml_mul_mat(ctx0, layer.ffn_up, mlp_in));
            ggml_tensor * mo      = ggml_mul_mat(ctx0, layer.ffn_down, mlp_act);
            ggml_tensor * mo_fin  = build_dspine_conv2_batched(*this, mo, mk, layer.dflash_ffn_conv_base, 1, B, N);
            h                     = ggml_add(ctx0, res_mlp, mo_fin);

            const bool is_last        = (li == n_layer - 1);
            const bool has_bridge_hop = (!no_bridge) && (!minimal_spine) && (!is_last) && (li < (int) hparams.dspine_bridge_hops);

            if (has_bridge_hop) {
                // 2D. Batched Full Inter-Layer QSP-Bridge Hop
                const int64_t M_snd = S_snd * N;
                ggml_tensor * h_3d  = ggml_reshape_3d(ctx0, h, H, B, N);
                ggml_tensor * h_snd = ggml_cont_2d(ctx0, ggml_view_3d(ctx0, h_3d, H, S_snd, N,
                        h_3d->nb[1], h_3d->nb[2], 0), H, M_snd); // [H, 6 * N]
                ggml_tensor * hq_n  = build_rms_norm_w(ctx0, h_snd, dl.bridge_read_norm, eps);
                ggml_tensor * v_act = ggml_swiglu_split(ctx0,
                        ggml_mul_mat(ctx0, dl.bridge_read_gate, hq_n),
                        ggml_mul_mat(ctx0, dl.bridge_read_down, hq_n));
                ggml_tensor * r_sc  = ggml_view_1d(ctx0, ds.bridge_read_res_scale, 1, (size_t) li * sizeof(float));
                ggml_tensor * h_q   = ggml_add(ctx0, hq_n, ggml_mul(ctx0, ggml_mul_mat(ctx0, dl.bridge_read_up, v_act), r_sc));

                ggml_tensor * logits_core = ggml_mul_mat(ctx0, lm_core, h_q); // [8192, 6 * N]
                ggml_tensor * c_logits    = ggml_mul_mat(ctx0, dl.bridge_router, h_q); // [1024, 6 * N]
                ggml_tensor * top_c       = ggml_top_k(ctx0, c_logits, (int) top_c_k); // I32 [2, 6 * N]
                ggml_tensor * top_c_1d    = ggml_reshape_1d(ctx0, top_c, top_c_k * M_snd);

                ggml_tensor * dyn_ids_raw = ggml_get_rows(ctx0, ds.bridge_cluster_toks, top_c_1d);
                ggml_tensor * dyn_ids_1d  = ggml_reshape_1d(ctx0, dyn_ids_raw, k_dyn * M_snd);
                ggml_tensor * dyn_msk     = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, ds.bridge_cluster_mask, top_c_1d), k_dyn, M_snd);

                ggml_tensor * dyn_lm      = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, lm_head_full, dyn_ids_1d), H, k_dyn, M_snd);
                ggml_tensor * h_q_3d      = ggml_reshape_3d(ctx0, h_q, H, 1, M_snd);
                ggml_tensor * logits_dyn  = ggml_add(ctx0,
                        ggml_reshape_2d(ctx0, ggml_mul_mat(ctx0, dyn_lm, h_q_3d), k_dyn, M_snd),
                        dyn_msk); // [512, 6 * N]

                ggml_tensor * raw_t      = ggml_view_1d(ctx0, ds.bridge_raw_inv_temp, 1, (size_t) li * sizeof(float));
                ggml_tensor * beta_t     = ggml_scale_bias(ctx0, ggml_sigmoid(ctx0, raw_t), 11.5f, 0.5f);
                ggml_tensor * logits_all = ggml_mul(ctx0, ggml_concat(ctx0, logits_core, logits_dyn, 0), beta_t);
                ggml_tensor * p_all      = ggml_soft_max(ctx0, logits_all);

                ggml_tensor * p_core = ggml_cont(ctx0, ggml_view_2d(ctx0, p_all, core_k, M_snd, p_all->nb[1], 0));
                ggml_tensor * p_dyn  = ggml_cont(ctx0, ggml_view_2d(ctx0, p_all, k_dyn,  M_snd, p_all->nb[1], (size_t) core_k * sizeof(float)));

                ggml_tensor * e_core  = ggml_mul_mat(ctx0, emb_core_t, p_core); // [H, 6 * N]
                ggml_tensor * dyn_emb = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, tok_embd, dyn_ids_1d), H, k_dyn, M_snd);
                ggml_tensor * dyn_et  = ggml_cont(ctx0, ggml_transpose(ctx0, dyn_emb));
                ggml_tensor * e_dyn   = ggml_reshape_2d(ctx0, ggml_mul_mat(ctx0, dyn_et, ggml_reshape_3d(ctx0, p_dyn, k_dyn, 1, M_snd)), H, M_snd);
                ggml_tensor * e_pred  = ggml_reshape_3d(ctx0, ggml_add(ctx0, e_core, e_dyn), H, S_snd, N); // [H, 6, N]

                ggml_tensor * e_in_7 = ggml_reshape_2d(ctx0,
                        ggml_concat(ctx0, ggml_reshape_3d(ctx0, raw_e_a, H, 1, N), e_pred, 1), H, M); // [H, 7 * N]
                e_in_last = e_in_7;

                ggml_tensor * en_7  = build_rms_norm_w(ctx0, e_in_7, dl.bridge_emb_norm,   eps);
                ggml_tensor * hn_7  = build_rms_norm_w(ctx0, h,      dl.bridge_state_norm, eps);

                ggml_tensor * q_p   = ggml_mul_mat(ctx0, ds.bridge_pfx_q,   hn_7);
                ggml_tensor * gq_p  = ggml_mul_mat(ctx0, ds.bridge_gate_q,  hn_7);
                ggml_tensor * ctx_r = ggml_mul_mat(ctx0, dl.bridge_ctx_mod, hn_7);

                ggml_tensor * k_p   = ggml_mul_mat(ctx0, ds.bridge_pfx_k,   en_7);
                ggml_tensor * v_p   = ggml_mul_mat(ctx0, ds.bridge_pfx_v,   en_7);
                ggml_tensor * adj_v = ggml_mul_mat(ctx0, ds.bridge_adj_v,   en_7);
                ggml_tensor * ge_p  = ggml_mul_mat(ctx0, ds.bridge_gate_e,  en_7);
                ggml_tensor * e_lat = ggml_mul_mat(ctx0, dl.bridge_steer_e, en_7);

                ggml_tensor * qp_4d = ggml_permute(ctx0, ggml_reshape_4d(ctx0, q_p, qsp_hd, qsp_nh, B, N), 0, 2, 1, 3);
                ggml_tensor * kp_4d = ggml_permute(ctx0, ggml_reshape_4d(ctx0, k_p, qsp_hd, qsp_nh, B, N), 0, 2, 1, 3);
                ggml_tensor * vp_4d = ggml_permute(ctx0, ggml_reshape_4d(ctx0, v_p, qsp_hd, qsp_nh, B, N), 0, 2, 1, 3);
                ggml_tensor * vp_t  = ggml_cont(ctx0, ggml_transpose(ctx0, vp_4d));

                ggml_tensor * sp_sc = ggml_add(ctx0, ggml_scale(ctx0, ggml_mul_mat(ctx0, kp_4d, qp_4d), 0.125f), inp->t_qsp_alibi);
                ggml_tensor * sp_pr = ggml_soft_max(ctx0, sp_sc);
                ggml_tensor * agg_v = ggml_reshape_2d(ctx0,
                        ggml_cont(ctx0, ggml_permute(ctx0, ggml_mul_mat(ctx0, vp_t, sp_pr), 0, 2, 1, 3)),
                        spine_dim, M);

                ggml_tensor * g_bias = ggml_view_1d(ctx0, ds.bridge_gate_biases, spine_dim, (size_t) li * ds.bridge_gate_biases->nb[1]);
                ggml_tensor * gate_s = ggml_sigmoid(ctx0, ggml_add(ctx0, ggml_add(ctx0, gq_p, ge_p), g_bias));
                ggml_tensor * msg    = ggml_mul(ctx0, gate_s, ggml_add(ctx0, agg_v, adj_v));

                if (li > 0 && u_spine != nullptr) {
                    ggml_tensor * r_bias = ggml_view_1d(ctx0, ds.bridge_rec_biases, spine_dim, (size_t) (li - 1) * ds.bridge_rec_biases->nb[1]);
                    u_spine = ggml_add(ctx0, ggml_mul(ctx0, u_spine, ggml_sigmoid(ctx0, r_bias)), msg);
                } else {
                    u_spine = msg;
                }

                ggml_tensor * ctx_m  = ggml_tanh(ctx0, ctx_r);
                ggml_tensor * u_mod  = ggml_mul(ctx0, u_spine, ggml_scale_bias(ctx0, ctx_m, 1.0f, 1.0f));
                ggml_tensor * wp_out = ggml_mul_mat(ctx0, dl.bridge_write_proj, u_mod);

                ggml_tensor * h_sqm  = ggml_scale(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, h)), 1.0f / (float) H);
                ggml_tensor * h_rms  = ggml_sqrt(ctx0, ggml_clamp(ctx0, h_sqm, 1.0e-30f, 1.0e30f));
                ggml_tensor * w_sc   = ggml_view_1d(ctx0, ds.bridge_write_scale, 1, (size_t) li * sizeof(float));
                h = ggml_add(ctx0, h, ggml_mul(ctx0, ggml_mul(ctx0, wp_out, h_rms), w_sc));
                h = ggml_reshape_2d(ctx0, ggml_add(ctx0, ggml_reshape_3d(ctx0, h, H, B, N), ctx_deltas[li + 1]), H, M);
                hn = build_rms_norm_w(ctx0, h, model.layers[li + 1].attn_norm, eps);

                ggml_tensor * st_in = ggml_concat(ctx0, e_lat, u_spine, 0);
                ggml_tensor * st_sc = ggml_view_1d(ctx0, ds.bridge_steer_scale, 1, (size_t) li * sizeof(float));
                q_steer = ggml_mul(ctx0, ggml_mul_mat(ctx0, dl.bridge_steer_out, st_in), st_sc);
            } else if (!is_last) {
                h  = ggml_reshape_2d(ctx0, ggml_add(ctx0, ggml_reshape_3d(ctx0, h, H, B, N), ctx_deltas[li + 1]), H, M);
                hn = build_rms_norm_w(ctx0, h, model.layers[li + 1].attn_norm, eps);
            } else {
                hn = build_rms_norm_w(ctx0, h, model.output_norm, eps);
            }
        }

        ggml_tensor * h_raw = hn; // [H, M]
        if (params.dspine_capture_debug) {
            ggml_set_output(h_raw);
            res->t_dspine_h_raw = h_raw;
            ggml_build_forward_expand(gf, h_raw);
        }

        // --- 3. Batched Pass-1 LM-Head (reads lm_head weights ONCE across all B * N slots!) ---
        ggml_tensor * p1_logits = ggml_mul_mat(ctx0, lm_head_p1, h_raw); // [V_head, M]
        if (params.dspine_capture_debug) {
            ggml_set_output(p1_logits);
            res->t_dspine_p1_logits = p1_logits;
            ggml_build_forward_expand(gf, p1_logits);
        }

        if (tail_steps == 0) {
            if (use_selector || use_minitail) {
                if (use_selector) {
                    // Hoist sel_gate adjacent to p1_logits (shared input h_raw) BEFORE TOP_K + GET_ROWS
                    // so HTP fuses {lm_head_p1, dflash_selector_hidden} into a 2-weight MUL_MAT_NX.
                    ggml_build_forward_expand(gf, p1_logits);
                    ggml_tensor * sel_gate = ggml_mul_mat(ctx0, model.dflash_selector_hidden, h_raw); // F32 [rank, M]
                    ggml_set_output(sel_gate);
                    res->t_dspine_sel_gate = sel_gate;
                    ggml_build_forward_expand(gf, sel_gate);
                }

                const int64_t raw_top_k = params.dspine_sel_topk > 0
                        ? (int64_t) params.dspine_sel_topk
                        : (use_minitail
                                ? (int64_t) (hparams.dspine_minitail_top_k > 0 ? hparams.dspine_minitail_top_k : 32)
                                : (int64_t) hparams.dflash_selector_top_k);
                const int64_t top_k = std::clamp<int64_t>(raw_top_k > 0 ? raw_top_k : (use_minitail ? 32 : 16), 1, p1_logits->ne[0]);
                ggml_tensor * sel_cand    = ggml_top_k(ctx0, p1_logits, (int) top_k); // I32 [top_k, M]
                ggml_tensor * logits_rows = ggml_reshape_3d(ctx0, p1_logits, 1, p1_logits->ne[0], M);
                ggml_tensor * sel_unary   = ggml_get_rows(ctx0, logits_rows, sel_cand); // F32 [1, top_k, M]

                ggml_set_output(sel_cand);
                ggml_set_output(sel_unary);
                res->t_dspine_sel_cand  = sel_cand;
                res->t_dspine_sel_unary = sel_unary;
                ggml_build_forward_expand(gf, sel_cand);
                ggml_build_forward_expand(gf, sel_unary);

                if (use_minitail && res->t_dspine_h_raw == nullptr) {
                    ggml_set_output(h_raw);
                    res->t_dspine_h_raw = h_raw;
                    ggml_build_forward_expand(gf, h_raw);
                }
                res->add_input(std::move(inp));
                return;
            }

            ggml_tensor * p1_argmax_local = ggml_argmax(ctx0, p1_logits); // I32 [M]
            ggml_tensor * p1_out = p1_argmax_local;
            if (sl_ids != nullptr && !dspine_host_table_readable(sl_ids)) {
                ggml_tensor * sl_2d = ggml_reshape_2d(ctx0, sl_ids, 1, sl_ids->ne[0]);
                p1_out = ggml_reshape_1d(ctx0, ggml_get_rows(ctx0, sl_2d, p1_argmax_local), M);
            }
            ggml_set_output(p1_out);
            res->t_dspine_tokens = p1_out;
            ggml_build_forward_expand(gf, p1_out);
            res->add_input(std::move(inp));
            return;
        }

        // --- 4. Batched CausalTailCorrector Walk (0..tail_steps-1 across all N sequences) ---
        // Emits per-step I32 [N] outputs in res->t_dspine_tail_tokens instead of I32 ggml_concat,
        // avoiding CPU fallback splits on CUDA!
        ggml_tensor * p1_argmax_local = ggml_argmax(ctx0, p1_logits); // I32 [M]
        ggml_tensor * p1_argmax = p1_argmax_local;
        ggml_tensor * sl_2d = (sl_ids != nullptr)
                ? ggml_reshape_2d(ctx0, sl_ids, 1, sl_ids->ne[0])
                : nullptr;
        if (sl_2d != nullptr) {
            p1_argmax = ggml_reshape_1d(ctx0, ggml_get_rows(ctx0, sl_2d, p1_argmax_local), M);
        }

        const int64_t k_eff = std::min<int64_t>(k_cand, p1_logits->ne[0]);
        ggml_tensor * p1_cand_local = ggml_top_k(ctx0, p1_logits, (int) k_eff); // I32 [k_eff, M]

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
            dummy_idx.nb[0] = sizeof(int32_t); dummy_idx.nb[1] = sizeof(int32_t);
            dummy_idx.nb[2] = sizeof(int32_t); dummy_idx.nb[3] = sizeof(int32_t);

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
                    ggml_get_rows(ctx0, sl_2d, ggml_reshape_1d(ctx0, p1_cand_local, k_eff * M)),
                    k_eff, M);
        }

        const bool use_innov    = (u_spine != nullptr && e_in_last != nullptr);
        const bool tail_has_lm  = (ds.tail_lm_norm != nullptr);
        const bool tail_has_pfx = (ds.tail_pfx_q   != nullptr);

        ggml_tensor * h_raw_3d      = ggml_reshape_3d(ctx0, h_raw, H, B, N);
        ggml_tensor * e_in_last_3d  = use_innov ? ggml_reshape_3d(ctx0, e_in_last, H, B, N) : nullptr;
        ggml_tensor * u_spine_3d    = use_innov ? ggml_reshape_3d(ctx0, u_spine, spine_dim, B, N) : nullptr;
        ggml_tensor * cand_src      = use_p1_for_tail ? lm_head_p1 : lm_head_full;
        ggml_tensor * cand_pool_3d  = ggml_reshape_3d(ctx0,
                (sl_2d != nullptr && !use_p1_for_tail) ? p1_cand_global : p1_cand_local,
                k_eff, B, N);

        ggml_tensor * cur_tok   = inp->t_anc_tok; // I32 [N]
        ggml_tensor * cur_local = nullptr;        // I32 [N]
        ggml_tensor * w_anc     = tail_has_lm ? ggml_get_rows(ctx0, lm_head_full, inp->t_anc_tok) : nullptr; // [H, N]
        ggml_tensor * k_hist    = nullptr;        // [tail_hd, s+1, tail_nh, N]
        ggml_tensor * v_hist    = nullptr;        // [tail_hd, s+1, tail_nh, N]

        res->t_dspine_tail_tokens.clear();
        res->t_dspine_tail_tokens.reserve((size_t) tail_steps);

        for (int32_t s = 0; s < tail_steps; ++s) {
            ggml_tensor * hs = ggml_cont_2d(ctx0, ggml_view_3d(ctx0, h_raw_3d, H, 1, N,
                    h_raw_3d->nb[1], h_raw_3d->nb[2], (size_t) s * h_raw_3d->nb[1]), H, N); // [H, N]
            ggml_tensor * e  = (s == 0) ? raw_e_a : ggml_get_rows(ctx0, tok_embd, cur_tok); // [H, N]

            ggml_tensor * h_base = hs;
            if (use_innov) {
                ggml_tensor * eh     = ggml_cont_2d(ctx0, ggml_view_3d(ctx0, e_in_last_3d, H, 1, N,
                        e_in_last_3d->nb[1], e_in_last_3d->nb[2], (size_t) s * e_in_last_3d->nb[1]), H, N);
                ggml_tensor * us     = ggml_cont_2d(ctx0, ggml_view_3d(ctx0, u_spine_3d, spine_dim, 1, N,
                        u_spine_3d->nb[1], u_spine_3d->nb[2], (size_t) s * u_spine_3d->nb[1]), spine_dim, N);
                ggml_tensor * diff_n = build_rms_norm_w(ctx0, ggml_sub(ctx0, e, eh), ds.bridge_innov_norm, eps);
                ggml_tensor * us_n   = build_rms_norm_w(ctx0, us,                    ds.bridge_spine_norm, eps);
                ggml_tensor * in_lat = ggml_silu(ctx0, ggml_mul_mat(ctx0, ds.bridge_innov_down, ggml_concat(ctx0, diff_n, us_n, 0)));
                h_base = ggml_add(ctx0, hs, ggml_mul_mat(ctx0, ds.bridge_innov_up, in_lat));
            }

            ggml_tensor * hn_s = build_rms_norm_w(ctx0, h_base, ds.tail_h_norm,     eps);
            ggml_tensor * en_s = build_rms_norm_w(ctx0, e,      ds.tail_embed_norm, eps);
            ggml_tensor * tcat = nullptr;
            if (tail_has_lm) {
                ggml_tensor * w = (s == 0) ? w_anc
                        : (use_p1_for_tail ? ggml_get_rows(ctx0, lm_head_p1, cur_local)
                                           : ggml_get_rows(ctx0, lm_head_full, cur_tok));
                ggml_tensor * wn_s = build_rms_norm_w(ctx0, w, ds.tail_lm_norm, eps);
                tcat = ggml_concat(ctx0, ggml_concat(ctx0, hn_s, en_s, 0), wn_s, 0); // [3*H, N]
            } else {
                tcat = ggml_concat(ctx0, hn_s, en_s, 0); // [2*H, N]
            }

            ggml_tensor * sw_act = ggml_swiglu_split(ctx0,
                    ggml_mul_mat(ctx0, ds.tail_gate_proj, tcat),
                    ggml_mul_mat(ctx0, ds.tail_up_proj, tcat));
            ggml_tensor * sw_del = ggml_mul_mat(ctx0, ds.tail_down_proj, sw_act); // [H, N]

            ggml_tensor * m_s   = ggml_add(ctx0, h_base, sw_del); // [H, N]
            ggml_tensor * fin_h = m_s;
            if (tail_has_pfx) {
                ggml_tensor * mn_s = build_rms_norm_w(ctx0, m_s, ds.tail_pfx_norm, eps); // [H, N]
                ggml_tensor * qt   = ggml_cont(ctx0, ggml_permute(ctx0,
                        ggml_reshape_4d(ctx0, ggml_mul_mat(ctx0, ds.tail_pfx_q, mn_s), tail_hd, tail_nh, 1, N), 0, 2, 1, 3)); // [tail_hd, 1, tail_nh, N]
                ggml_tensor * kt   = ggml_cont(ctx0, ggml_permute(ctx0,
                        ggml_reshape_4d(ctx0, ggml_mul_mat(ctx0, ds.tail_pfx_k, mn_s), tail_hd, tail_nh, 1, N), 0, 2, 1, 3));
                ggml_tensor * vt   = ggml_cont(ctx0, ggml_permute(ctx0,
                        ggml_reshape_4d(ctx0, ggml_mul_mat(ctx0, ds.tail_pfx_v, mn_s), tail_hd, tail_nh, 1, N), 0, 2, 1, 3));

                k_hist = k_hist ? ggml_concat(ctx0, k_hist, kt, 1) : kt;
                v_hist = v_hist ? ggml_concat(ctx0, v_hist, vt, 1) : vt;

                ggml_tensor * ao_t = nullptr;
                if (s == 0) {
                    ao_t = ggml_reshape_2d(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, vt, 0, 2, 1, 3)), H, N);
                } else {
                    const float t_scale = 1.0f / std::sqrt((float) tail_hd);
                    ggml_tensor * sc_t  = ggml_scale(ctx0, ggml_mul_mat(ctx0, k_hist, qt), t_scale); // [s+1, 1, tail_nh, N]
                    ggml_tensor * ab_s  = ggml_cont(ctx0, ggml_view_3d(ctx0, inp->t_tail_alibi, s + 1, 1, tail_nh,
                            inp->t_tail_alibi->nb[1], inp->t_tail_alibi->nb[2], (size_t) s * inp->t_tail_alibi->nb[1]));
                    ggml_tensor * p_t   = ggml_soft_max(ctx0, ggml_add(ctx0, sc_t, ab_s)); // [s+1, 1, tail_nh, N]
                    ggml_tensor * vh_t  = ggml_cont(ctx0, ggml_transpose(ctx0, v_hist));   // [s+1, tail_hd, tail_nh, N]
                    ao_t = ggml_reshape_2d(ctx0,
                            ggml_cont(ctx0, ggml_permute(ctx0, ggml_mul_mat(ctx0, vh_t, p_t), 0, 2, 1, 3)), H, N);
                }
                ggml_tensor * pfx_del = ggml_mul_mat(ctx0, ds.tail_pfx_o, ao_t);
                fin_h                 = ggml_add(ctx0, m_s, pfx_del);
            }

            ggml_tensor * cids_s  = ggml_cont_2d(ctx0, ggml_view_3d(ctx0, cand_pool_3d, k_eff, 1, N,
                    cand_pool_3d->nb[1], cand_pool_3d->nb[2], (size_t) s * cand_pool_3d->nb[1]), k_eff, N); // I32 [k_eff, N]
            ggml_tensor * cids_1d = ggml_reshape_1d(ctx0, cids_s, k_eff * N);
            ggml_tensor * cand_w  = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, cand_src, cids_1d), H, k_eff, N); // [H, k_eff, N]
            ggml_tensor * cand_sc = ggml_reshape_2d(ctx0,
                    ggml_mul_mat(ctx0, cand_w, ggml_reshape_3d(ctx0, fin_h, H, 1, N)), k_eff, N); // [k_eff, N]
            ggml_tensor * best_i  = ggml_argmax(ctx0, cand_sc); // I32 [N]
            ggml_tensor * best_p  = ggml_reshape_1d(ctx0,
                    ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, cids_s, 1, k_eff, N), ggml_reshape_2d(ctx0, best_i, 1, N)),
                    N); // I32 [N]
            ggml_tensor * best_t  = use_p1_for_tail
                    ? ggml_reshape_1d(ctx0, ggml_get_rows(ctx0, sl_2d, best_p), N)
                    : best_p; // I32 [N]

            cur_local = use_p1_for_tail ? best_p : nullptr;
            cur_tok   = best_t;
            ggml_set_output(best_t);
            res->t_dspine_tail_tokens.push_back(best_t);
            ggml_build_forward_expand(gf, best_t);
        }

        if (tail_steps < (int32_t) B) {
            ggml_set_output(p1_argmax);
            res->t_dspine_tokens = p1_argmax;
            ggml_build_forward_expand(gf, p1_argmax);
        }

        res->add_input(std::move(inp));
        return;
    }

    const bool valid_prev_graph = params.dspine_valid_prev;
    const bool use_host_res_ctx = st.layer_fusion_probs_loaded &&
                                  st.layer_fusion_probs_host.size() == (size_t) (6 * n_layer);

    const int32_t gdn_lid_0 = resolve_dspine_gdn_lid0(ds.gdn_target_layers);
    const ggml_tensor * s0_ref = (!use_ext && has_gdn && tgt_recr != nullptr &&
                                  (size_t) gdn_lid_0 < tgt_recr->s_l.size())
            ? tgt_recr->s_l[gdn_lid_0]
            : nullptr;
    const bool htp_gdn_direct = !use_ext && has_gdn && tgt_recr != nullptr && s0_ref != nullptr &&
                                dspine_same_htp_dev(model.layers[0].wq, s0_ref);

    const bool    use_qsa_rot_k  = !use_ext && qsa_n_kv > 0 && params.dspine_qsa_rot_k_n > 0;
    const bool    use_qsa_rot_v  = !use_ext && qsa_n_kv > 0 && params.dspine_qsa_rot_v_n > 0;
    ggml_tensor * t_qsa_rot_k    = use_qsa_rot_k ? st.t_qsa_rot_k : nullptr;
    ggml_tensor * t_qsa_rot_v    = use_qsa_rot_v ? st.t_qsa_rot_v : nullptr;
    if (use_qsa_rot_k) {
        GGML_ASSERT(t_qsa_rot_k != nullptr && t_qsa_rot_k->ne[0] == params.dspine_qsa_rot_k_n);
    }
    if (use_qsa_rot_v) {
        GGML_ASSERT(t_qsa_rot_v != nullptr && t_qsa_rot_v->ne[0] == params.dspine_qsa_rot_v_n);
    }

    // --- 0. Graph Inputs ---
    auto inp = std::make_unique<llm_graph_input_dspine>(
            &st, n_layer, H, B, qsa_n_kv, qsp_nh, tail_nh, use_ext, has_gdn, use_host_embd, valid_prev_graph,
            params.dspine_qsa_rot_k_n, params.dspine_qsa_rot_v_n,
            params.dspine_tgt_kv_gen, params.dspine_tgt_recr_gen, params.dspine_tgt_kv_alloc,
            params.dspine_tgt_kv_n_stream);

    if (use_host_embd) {
        inp->t_raw_e_a = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, H, 1);
        ggml_set_input(inp->t_raw_e_a);
        if (S_snd > 0) {
            inp->t_anc_rms = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, 1);
            ggml_set_input(inp->t_anc_rms);
        }
    } else {
        inp->t_anc_tok = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 1);
        ggml_set_input(inp->t_anc_tok);
    }
    inp->t_pos        = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, B);
    if (!valid_prev_graph) {
        inp->t_valid_prev = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, 1);
        ggml_set_input(inp->t_valid_prev);
    }
    inp->t_taps6 = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, H, 6);
    ggml_set_input(inp->t_taps6);
    if (use_host_res_ctx) {
        inp->t_res_ctx_5 = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, H, n_layer);
        ggml_set_input(inp->t_res_ctx_5);
    }
    inp->t_gdn_bnd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, H, 6);
    if (qsa_fa_mode < 2) {
        inp->t_qsa_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_tot_kv, B);
        ggml_set_input(inp->t_qsa_mask);
    }
    if (qsa_fa_mode >= 1) {
        inp->t_qsa_mask_f16 = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_tot_kv, B);
        ggml_set_input(inp->t_qsa_mask_f16);
    }
    ggml_set_input(inp->t_pos);
    ggml_set_input(inp->t_gdn_bnd);

    if (!no_bridge) {
        inp->t_qsp_alibi = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, B, B, qsp_nh);
        ggml_set_input(inp->t_qsp_alibi);
    }
    if (tail_steps > 1 && ds.tail_pfx_q != nullptr) {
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
    if (htp_gdn_direct) {
        inp->t_gdn_slot = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 1);
        ggml_set_input(inp->t_gdn_slot);
    } else if (!use_ext && has_gdn && tgt_recr != nullptr) {
        if (params.dspine_gdn_from_snap || (s0_ref != nullptr && s0_ref->ne[1] > 1)) {
            inp->t_gdn_rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 64);
            ggml_set_input(inp->t_gdn_rows);
        }
    }

    auto maybe_mask_vp = [&](ggml_tensor * x) -> ggml_tensor * {
        return valid_prev_graph ? x : ggml_mul(ctx0, x, inp->t_valid_prev);
    };

    // --- 1. Entry & 5-Layer Target Context Conditioning ---
    ggml_tensor * raw_e_a = use_host_embd
            ? inp->t_raw_e_a
            : ggml_get_rows(ctx0, tok_embd, inp->t_anc_tok); // [H, 1]
    ggml_tensor * anc_rms = nullptr;
    if (S_snd > 0) {
        anc_rms = use_host_embd
                ? inp->t_anc_rms
                : ggml_sqrt(ctx0, ggml_clamp(ctx0,
                        ggml_scale(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, raw_e_a)), 1.0f / (float) H),
                        1.0e-6f, 1.0e30f)); // [1]
    }

    ggml_tensor * t_aux_v = ggml_view_2d(ctx0, inp->t_taps6, H, 5, (size_t) H * sizeof(float), 0);
    ggml_tensor * t_h_v   = ggml_view_2d(ctx0, inp->t_taps6, H, 1, (size_t) H * sizeof(float), (size_t) (5 * H) * sizeof(float));

    // Aux 5-tap RMSNorm + SiLU bottleneck -> h_fused
    ggml_tensor * aux_norm = maybe_mask_vp(ggml_mul(ctx0, ggml_rms_norm(ctx0, t_aux_v, eps), ds.aux_fusion_norm)); // [H, 5]
    ggml_tensor * aux_cat  = ggml_reshape_2d(ctx0, aux_norm, 5 * H, 1);
    ggml_tensor * aux_lat  = ggml_silu(ctx0, ggml_mul_mat(ctx0, ds.aux_fusion_down, aux_cat)); // [512, 1]
    ggml_tensor * h_fused  = ggml_add(ctx0, t_h_v, ggml_mul_mat(ctx0, ds.aux_fusion_up, aux_lat)); // [H, 1]

    // Slot-0 MTP delta
    ggml_tensor * mtp_e     = build_rms_norm_w(ctx0, raw_e_a, ds.mtp_slot0_enorm, eps);
    ggml_tensor * mtp_h     = maybe_mask_vp(build_rms_norm_w(ctx0, h_fused, ds.mtp_slot0_hnorm, eps));
    ggml_tensor * mtp_cat   = ggml_concat(ctx0, mtp_e, mtp_h, 0); // [2*H, 1]
    ggml_tensor * mtp_delta = maybe_mask_vp(
            ggml_mul(ctx0, ggml_mul_mat(ctx0, ds.mtp_slot0_eh_proj, mtp_cat), ds.mtp_slot0_gate)); // [H, 1]

    // 5-layer context conditioning deltas
    // t_taps6 is already zeroed on host when !valid_prev.
    ggml_tensor * base_ctx  = ggml_mul_mat(ctx0, model.fc, ggml_reshape_2d(ctx0, inp->t_taps6, 6 * H, 1)); // [H, 1]
    ggml_tensor * res_ctx_5 = nullptr;
    if (use_host_res_ctx) {
        res_ctx_5 = inp->t_res_ctx_5; // [H, n_layer]
    } else {
        ggml_tensor * probs_5x6 = ggml_soft_max(ctx0, ds.layer_fusion_weights); // [6, 5]
        ggml_tensor * taps6_t   = ggml_cont(ctx0, ggml_transpose(ctx0, inp->t_taps6)); // [6, H]
        res_ctx_5 = ggml_mul_mat(ctx0, taps6_t, probs_5x6); // [H, 5]
    }
    ggml_tensor * ctx5_n    = build_rms_norm_w(ctx0, ggml_add(ctx0, res_ctx_5, base_ctx), model.output_norm_enc, eps); // [H, 5]

    std::vector<ggml_tensor *> ctx_deltas(n_layer, nullptr);
    for (int li = 0; li < n_layer; ++li) {
        ggml_tensor * cn_i = ggml_view_2d(ctx0, ctx5_n, H, 1, ctx5_n->nb[1], (size_t) li * ctx5_n->nb[1]);
        ggml_tensor * ci   = ggml_mul_mat(ctx0, model.layers[li].dspine.ctx_inject_proj, cn_i);
        ctx_deltas[li]     = maybe_mask_vp(ggml_mul(ctx0, ci, model.layers[li].dspine.ctx_inject_gate));
    }

    // Initial h [H, B] and hn = input_layernorm_0(h)
    ggml_tensor * h_slot0   = ggml_add(ctx0, raw_e_a, mtp_delta); // [H, 1]
    ggml_tensor * h_init    = h_slot0;
    if (S_snd > 0) {
        // Slots 1..S_snd_full tail init delta (sliced to S_snd when B < B_full)
        ggml_tensor * si_e       = build_rms_norm_w(ctx0, raw_e_a, ds.slot_init_enorm, eps);
        ggml_tensor * si_h       = maybe_mask_vp(build_rms_norm_w(ctx0, h_fused, ds.slot_init_hnorm, eps));
        ggml_tensor * si_cat     = ggml_concat(ctx0, si_e, si_h, 0); // [2*H, 1]
        ggml_tensor * si_lat     = ggml_silu(ctx0, ggml_mul_mat(ctx0, ds.slot_init_down, si_cat)); // [S_snd_full*512, 1]
        ggml_tensor * si_lat_3d  = ggml_reshape_3d(ctx0, si_lat, hparams.dspine_ctx_slot_rank, 1, S_snd_full);
        ggml_tensor * tail_delta = maybe_mask_vp(ggml_reshape_2d(ctx0, ggml_mul_mat(ctx0, ds.slot_init_up, si_lat_3d), H, S_snd_full)); // [H, S_snd_full]
        ggml_tensor * h_slots16  = ggml_mul(ctx0, ggml_add(ctx0, ds.slot_init_embed, tail_delta), anc_rms); // [H, S_snd_full]
        if (S_snd < S_snd_full) {
            h_slots16 = ggml_view_2d(ctx0, h_slots16, H, S_snd, h_slots16->nb[1], 0);
        }
        h_init = ggml_concat(ctx0, h_slot0, h_slots16, 1); // [H, B]
    }
    ggml_tensor * h         = ggml_add(ctx0, h_init, ctx_deltas[0]); // [H, B]
    ggml_tensor * hn        = build_rms_norm_w(ctx0, h, model.layers[0].attn_norm, eps); // [H, B]

    // Use persistent pre-materialized QSP-Bridge core tables when cached (zero per-step gather/transpose),
    // falling back to per-step get_rows only when caching is explicitly disabled.
    const bool minimal_spine   = (!no_bridge && ds.bridge_cluster_toks == nullptr);
    ggml_tensor * lm_core    = nullptr;
    ggml_tensor * emb_core_t = nullptr;
    if (!no_bridge) {
        if (has_core_cache && st.t_lm_core != nullptr && (minimal_spine || st.t_emb_core_t != nullptr)) {
            lm_core    = st.t_lm_core;
            emb_core_t = st.t_emb_core_t;
        } else {
            lm_core = ggml_get_rows(ctx0, lm_head_full, ds.bridge_core_ids); // [H, 8192]
            if (!minimal_spine) {
                ggml_tensor * emb_core = ggml_get_rows(ctx0, tok_embd, ds.bridge_core_ids); // [H, 8192]
                emb_core_t = ggml_cont(ctx0, ggml_transpose(ctx0, emb_core)); // [8192, H]
            }
        }
    }

    // --- 2. Five-Layer Backbone (QSA + CLSM GDN + Dense SwiGLU + QSP-Bridge) ---
    int32_t    minimal_hop_idx = 0;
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
                s_out = ggml_fill(ctx0, ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 128, 128, 32, 1), 0.0f);
            } else {
                s_out = inp->t_gdn_s_ext[gi];
            }
        } else if (!has_gdn || tgt_recr == nullptr) {
            s_out = ggml_fill(ctx0, ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 128, 128, 32, 1), 0.0f);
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

        const int32_t gmode = ds.gdn_modes[li];

        // 2A. QSA Reader (Target QSA KV prefix + causal 7-slot block + sink + output gate + QO adapter)
        ggml_tensor * Q_full = ggml_mul_mat(ctx0, layer.wq, q_in); // [n_head * 2 * n_hd, B]
        ggml_tensor * K_lin  = ggml_mul_mat(ctx0, layer.wk, kv_in); // [n_head_kv * n_hd, B]
        ggml_tensor * V_lin  = ggml_mul_mat(ctx0, layer.wv, kv_in); // [n_head_kv * n_hd, B]

        // Hoist GDN hn_conv projections so shared-input fan-out matmuls coalesce into
        // contiguous MUL_MAT_NX groups (up to HTP_OP_MAX_OUTPUTS = 4):
        //   Group 1: {wq, wk, wv[, gdn_in_proj_z]} when q_in == kv_in == hn_conv
        //            (or {wk, wv} on kv_in + {gdn_in_proj_z[, clsm_h_down, a_lin, b_lin]} on hn_conv)
        //   Group 2: {[clsm_h_down,] gdn_in_proj_a, gdn_in_proj_b} on GDN gmode==2 layers.
        // Expanding z_lin and {a_lin, b_lin} up front also keeps RMS_NORM_MUL + GLU_SIGMOID
        // adjacent (for HTP_FUSE_RMS_NORM_MUL_SIGMOID) and GDN_GATE_PREP + SIGMOID(b_lin)
        // adjacent (for HTP_FUSE_GDN_GATE_PREP -> GDN_GATE_BETA).
        ggml_tensor * z_lin = nullptr;
        ggml_tensor * lat_h = nullptr;
        ggml_tensor * a_lin = nullptr;
        ggml_tensor * b_lin = nullptr;
        if (gmode > 0) {
            z_lin = ggml_mul_mat(ctx0, dl.gdn_in_proj_z, hn_conv); // [4096, B]
            if (dl.clsm_h_down != nullptr) {
                lat_h = ggml_mul_mat(ctx0, dl.clsm_h_down, hn_conv); // [128, B]
            }
            if (gmode != 1) {
                a_lin = ggml_mul_mat(ctx0, dl.gdn_in_proj_a, hn_conv); // [32, B]
                b_lin = ggml_mul_mat(ctx0, dl.gdn_in_proj_b, hn_conv); // [32, B]
            }
        }

        ggml_build_forward_expand(gf, Q_full);
        ggml_build_forward_expand(gf, K_lin);
        ggml_build_forward_expand(gf, V_lin);
        if (z_lin != nullptr) {
            ggml_build_forward_expand(gf, z_lin);
        }
        if (lat_h != nullptr) {
            ggml_build_forward_expand(gf, lat_h);
        }
        if (a_lin != nullptr) {
            ggml_build_forward_expand(gf, a_lin);
        }
        if (b_lin != nullptr) {
            ggml_build_forward_expand(gf, b_lin);
        }

        ggml_tensor * Q_raw  = ggml_view_3d(ctx0, Q_full, n_hd, n_head, B,
                ggml_element_size(Q_full) * n_hd * 2,
                ggml_element_size(Q_full) * n_hd * 2 * n_head, 0);
        ggml_tensor * Q_gate = ggml_cont_2d(ctx0, ggml_view_3d(ctx0, Q_full, n_hd, n_head, B,
                ggml_element_size(Q_full) * n_hd * 2,
                ggml_element_size(Q_full) * n_hd * 2 * n_head,
                ggml_element_size(Q_full) * n_hd), n_hd * n_head, B);

        ggml_tensor * Q = build_rms_norm_w(ctx0, Q_raw, layer.attn_q_norm, eps);
        Q = ggml_rope_ext(ctx0, Q, inp->t_pos, nullptr,
                n_rot, GGML_ROPE_TYPE_NEOX, n_ctx_orig, freq_base, freq_scale,
                ext_factor, attn_factor, beta_fast, beta_slow);
        Q = ggml_mul(ctx0, Q, dl.qsa_q_scale); // [n_hd, n_head, B]

        ggml_tensor * K_blk = ggml_reshape_3d(ctx0, K_lin, n_hd, n_head_kv, B);
        K_blk = build_rms_norm_w(ctx0, K_blk, layer.attn_k_norm, eps);
        K_blk = ggml_rope_ext(ctx0, K_blk, inp->t_pos, nullptr,
                n_rot, GGML_ROPE_TYPE_NEOX, n_ctx_orig, freq_base, freq_scale,
                ext_factor, attn_factor, beta_fast, beta_slow);
        ggml_tensor * V_blk = ggml_reshape_3d(ctx0, V_lin, n_hd, n_head_kv, B);

        // When target KV cache uses Hadamard rotation (e.g. quantized Q8_0/Q4_0 KV), K_pre/V_pre
        // fetched from tgt_kv->get_{k,v}_raw() are already stored as H_k*K_pre / H_v*V_pre.
        // Rotate draft Q, K_blk, V_blk into the same Hadamard basis so K_pre/V_pre stay untouched
        // (preserving 100% fused HTP_GET_ROWS_KERNEL_HEAD_SPLIT_F16 and HTP_FUSE_FA_QSA_STATS).
        if (t_qsa_rot_k != nullptr) {
            Q     = llama_mul_mat_hadamard(ctx0, Q,     t_qsa_rot_k);
            K_blk = llama_mul_mat_hadamard(ctx0, K_blk, t_qsa_rot_k);
        }
        if (t_qsa_rot_v != nullptr) {
            V_blk = llama_mul_mat_hadamard(ctx0, V_blk, t_qsa_rot_v);
        }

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
                const int64_t kv_alloc   = (int64_t) tgt_kv->get_kv_alloc_size();
                const int64_t kv_streams = std::max<int64_t>(1, k_raw->ne[2]);
                const int64_t kv_tot     = kv_alloc * kv_streams;
                GGML_ASSERT(k_raw->ne[1] == kv_alloc);
                GGML_ASSERT(v_raw->ne[1] == kv_alloc);
                GGML_ASSERT(std::max<int64_t>(1, v_raw->ne[2]) == kv_streams);
                GGML_ASSERT(kv_streams == 1 || (size_t) k_raw->nb[2] == (size_t) k_raw->nb[1] * (size_t) kv_alloc);
                ggml_tensor * k_2d = ggml_view_2d(ctx0, k_raw, n_hd * n_head_kv, kv_tot, k_raw->nb[1], 0);
                K_pre = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, k_2d, inp->t_qsa_cells[li]), n_hd, n_head_kv, qsa_n_kv);

                if (!tgt_kv->get_v_trans()) {
                    GGML_ASSERT(kv_streams == 1 || (size_t) v_raw->nb[2] == (size_t) v_raw->nb[1] * (size_t) kv_alloc);
                    ggml_tensor * v_2d = ggml_view_2d(ctx0, v_raw, n_hd * n_head_kv, kv_tot, v_raw->nb[1], 0);
                    V_pre = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, v_2d, inp->t_qsa_cells[li]), n_hd, n_head_kv, qsa_n_kv);
                } else if (kv_streams == 1) {
                    // Transposed V layout: [kv_alloc, n_head_kv, n_hd] -> transpose to [n_hd, n_head_kv, kv_alloc]
                    ggml_tensor * v_3d = ggml_view_3d(ctx0, v_raw, kv_alloc, n_head_kv, n_hd,
                            ggml_row_size(v_raw->type, kv_alloc * n_hd),
                            ggml_row_size(v_raw->type, kv_alloc), 0);
                    ggml_tensor * v_nt = ggml_cont(ctx0, ggml_permute(ctx0, v_3d, 2, 1, 0, 3));
                    ggml_tensor * v_2d = ggml_reshape_2d(ctx0, v_nt, n_hd * n_head_kv, kv_alloc);
                    V_pre = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, v_2d, inp->t_qsa_cells[li]), n_hd, n_head_kv, qsa_n_kv);
                } else {
                    // Multi-stream transposed V layout: [kv_alloc, n_head_kv, n_hd, kv_streams]
                    // -> permute to [n_hd, n_head_kv, kv_alloc, kv_streams] -> flatten to [n_hd * n_head_kv, kv_tot]
                    ggml_tensor * v_4d = ggml_view_4d(ctx0, v_raw, kv_alloc, n_head_kv, n_hd, kv_streams,
                            ggml_row_size(v_raw->type, kv_alloc * n_hd),
                            ggml_row_size(v_raw->type, kv_alloc),
                            v_raw->nb[2], 0);
                    ggml_tensor * v_nt = ggml_cont(ctx0, ggml_permute(ctx0, v_4d, 2, 1, 0, 3));
                    ggml_tensor * v_2d = ggml_reshape_2d(ctx0, v_nt, n_hd * n_head_kv, kv_tot);
                    V_pre = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, v_2d, inp->t_qsa_cells[li]), n_hd, n_head_kv, qsa_n_kv);
                }
            }
        }

        ggml_tensor * Q_p = ggml_permute(ctx0, Q, 0, 2, 1, 3); // [n_hd, B, n_head]

        const float   kq_scale  = 1.0f / std::sqrt((float) n_hd); // 0.0625
        ggml_tensor * O_flat    = nullptr;
        ggml_tensor * qsa_stats = nullptr;

        const bool use_qsa_fa = (qsa_fa_mode >= 1 && gmode == 0) || (qsa_fa_mode >= 2 && gmode > 0);
        if (use_qsa_fa) {
            // Pass permuted Q directly to FLASH_ATTN_EXT (uses native q_transposed path, no CONT copy).
            // When target QSA KV cache is native Q8_0 on the same HTP device (non-transposed V), keep
            // K/V in native Q8_0 via HTP_GET_ROWS_KERNEL_HEAD_SPLIT_Q8_0 (zero Q8_0->F32->F16 dequant,
            // 2x smaller KV prefix writes/reads in DDR and ~3.4 MiB less draft compute buffer).
            const bool use_qsa_kv_q8 = qsa_n_kv > 0 && !use_ext && !tgt_kv->get_v_trans() &&
                    (n_hd % 32) == 0 &&
                    tgt_kv->get_k_raw(ds.qsa_target_layers[li]) != nullptr &&
                    tgt_kv->get_v_raw(ds.qsa_target_layers[li]) != nullptr &&
                    tgt_kv->get_k_raw(ds.qsa_target_layers[li])->type == GGML_TYPE_Q8_0 &&
                    tgt_kv->get_v_raw(ds.qsa_target_layers[li])->type == GGML_TYPE_Q8_0 &&
                    dspine_same_htp_dev(model.layers[li].wq, tgt_kv->get_k_raw(ds.qsa_target_layers[li])) &&
                    dspine_same_htp_dev(model.layers[li].wq, tgt_kv->get_v_raw(ds.qsa_target_layers[li]));
            const ggml_type qsa_kv_type = use_qsa_kv_q8 ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;

            ggml_tensor * Q_c = Q_p;
            ggml_tensor * K_f16 = nullptr;
            ggml_tensor * V_f16 = nullptr;
            const bool htp_kv_concat = dspine_same_htp_dev(model.layers[li].wq, model.layers[li].wq);
            if (htp_kv_concat || qsa_n_kv == 0) {
                ggml_tensor * K_blk_kv = ggml_cast(ctx0, ggml_permute(ctx0, K_blk, 0, 2, 1, 3), qsa_kv_type);
                ggml_tensor * V_blk_kv = ggml_cast(ctx0, ggml_permute(ctx0, V_blk, 0, 2, 1, 3), qsa_kv_type);
                K_f16 = K_blk_kv;
                V_f16 = V_blk_kv;
                if (qsa_n_kv > 0) {
                    // Expand tiny current-block K/V projections first so each
                    // GET_ROWS -> RESHAPE -> PERMUTE -> CPY(F16|Q8_0) -> CONCAT(dim=1) chain
                    // stays strictly adjacent for single-pass HTP_GET_ROWS_KERNEL_HEAD_SPLIT_{F16,Q8_0} fusion.
                    ggml_build_forward_expand(gf, K_blk_kv);
                    ggml_build_forward_expand(gf, V_blk_kv);
                    ggml_tensor * K_pre_kv = ggml_cast(ctx0, ggml_permute(ctx0, K_pre, 0, 2, 1, 3), qsa_kv_type);
                    ggml_tensor * V_pre_kv = ggml_cast(ctx0, ggml_permute(ctx0, V_pre, 0, 2, 1, 3), qsa_kv_type);
                    K_f16 = ggml_concat(ctx0, K_pre_kv, K_blk_kv, 1); // [n_hd, n_tot_kv, n_head_kv]
                    V_f16 = ggml_concat(ctx0, V_pre_kv, V_blk_kv, 1); // [n_hd, n_tot_kv, n_head_kv]
                }
            } else {
                // Non-HTP backends (e.g., CUDA ggml_cuda_op_concat) require F32 inputs to ggml_concat.
                ggml_tensor * K_all = ggml_concat(ctx0, K_pre, K_blk, 2); // [n_hd, n_head_kv, n_tot_kv]
                ggml_tensor * V_all = ggml_concat(ctx0, V_pre, V_blk, 2);
                K_f16 = ggml_cast(ctx0, ggml_permute(ctx0, K_all, 0, 2, 1, 3), GGML_TYPE_F16);
                V_f16 = ggml_cast(ctx0, ggml_permute(ctx0, V_all, 0, 2, 1, 3), GGML_TYPE_F16);
            }

            if (gmode == 0 || dl.clsm_h_down == nullptr) {
                // Non-GDN or static-CLSM layers need no qsa_stats -> direct FLASH_ATTN_EXT with learned sinks
                ggml_tensor * O_fa = ggml_flash_attn_ext(ctx0, Q_c, K_f16, V_f16, inp->t_qsa_mask_f16, kq_scale, 0.0f, 0.0f);
                ggml_flash_attn_ext_add_sinks(O_fa, layer.attn_sinks);
                O_flat = ggml_reshape_2d(ctx0, O_fa, n_hd * n_head, B);
            } else {
                // Dual-FA norm-ratio path on GDN layers (O_sink = w_kv * O_kv):
                // recovers w_kv = ||O_sink||_2 / ||O_kv||_2 and lse_kv = s_sink + log(w_kv / (1 - w_kv)).
                // Expanded contiguously so HTP_FUSE_FA_QSA_STATS collapses all 18 ops into 1 single FA pass!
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
                ggml_build_forward_expand(gf, O_sk_fa);
                ggml_build_forward_expand(gf, qsa_stats);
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

            if (gmode > 0 && dl.clsm_h_down != nullptr) {
                ggml_tensor * p_sink     = ggml_sigmoid(ctx0, ggml_scale(ctx0, lse_minus_s, -1.0f)); // [B, n_head]
                ggml_tensor * p_sink_t   = ggml_cont(ctx0, ggml_transpose(ctx0, p_sink)); // [n_head, B]
                ggml_tensor * tanh_lse_t = ggml_tanh(ctx0, ggml_scale(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, lse_kv)), 0.1f)); // [n_head, B]
                qsa_stats = ggml_concat(ctx0, p_sink_t, tanh_lse_t, 0); // [2*n_head, B]
            }

            O_flat = ggml_reshape_2d(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, O_sink, 0, 2, 1, 3)), n_hd * n_head, B);
        }

        // Unrotate V-side attention output after QSA stats (orthogonal H_v preserves ||O||_2 so
        // HTP_FUSE_FA_QSA_STATS stays exact, and H_v^2 = I restores unrotated [n_hd * n_head, B]).
        if (t_qsa_rot_v != nullptr) {
            O_flat = llama_mul_mat_hadamard(ctx0, O_flat, t_qsa_rot_v);
        }

        ggml_tensor * ao_heads = ggml_mul(ctx0, O_flat, ggml_sigmoid(ctx0, Q_gate));
        ggml_tensor * ao       = ggml_mul_mat(ctx0, layer.wo, ao_heads); // [H, B]
        ao = ggml_add(ctx0, ao, ggml_mul_mat(ctx0, dl.qsa_oadapt_up,
                ggml_silu(ctx0, ggml_mul_mat(ctx0, dl.qsa_oadapt_down, ao))));

        // 2B. CLSM GDN Reader (L2: readonly, L3 & L4: inblock_wy) + CLSM Gate
        if (gmode > 0) {
            const int32_t g_lid = ds.gdn_target_layers[li];
            ggml_tensor * bnd_x = (g_lid == gdn_lid_0)
                    ? ggml_view_2d(ctx0, inp->t_gdn_bnd, H, 3, (size_t) H * sizeof(float), 0)
                    : ggml_view_2d(ctx0, inp->t_gdn_bnd, H, 3, (size_t) H * sizeof(float), (size_t) (3 * H) * sizeof(float)); // [H, 3]
            ggml_tensor * s_all_direct  = htp_gdn_direct ? tgt_recr->s_l.at(g_lid) : nullptr;
            ggml_tensor * s_snap_direct = (htp_gdn_direct && (size_t) g_lid < tgt_recr->s_snap_l.size())
                    ? tgt_recr->s_snap_l[g_lid] : nullptr;
            ggml_tensor * s0 = htp_gdn_direct ? nullptr : get_gdn_state(g_lid); // [128(K), 128(V), 32(H), 1]

            // Concatenate [bnd_x(3), q_in(B)] BEFORE linear projection so gdn_q_proj (and gdn_kv_proj
            // below) read their Q4_0 weights ONCE on M=10 instead of twice (M=3 + M=7), and fuse
            // cleanly via MUL_MAT_NX when q_in == hn_conv.
            ggml_tensor * q_in_cat = ggml_concat(ctx0, bnd_x, q_in, 1);         // [H, 3 + B]
            ggml_tensor * q_cat    = ggml_mul_mat(ctx0, dl.gdn_q_proj, q_in_cat); // [2048, 3 + B]
            ggml_tensor * q_sx     = ggml_reshape_3d(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, q_cat)), 3 + B, 2048, 1);
            ggml_tensor * q_conv   = ggml_silu(ctx0, ggml_ssm_conv(ctx0, q_sx, dl.gdn_conv_q)); // [2048, B, 1]

            ggml_tensor * z      = ggml_reshape_4d(ctx0, z_lin, 128, 32, B, 1);
            ggml_tensor * gdn_o  = nullptr;

            if (gmode == 1) {
                if (htp_gdn_direct) {
                    // Direct HTP readonly query on FP32/FP16 target state (zero GET_ROWS, zero REPEAT/CONT/MUL_MAT,
                    // L2_NORM fused directly into GATED_DELTA_NET via HTP_FUSE_L2_NORM_GDN).
                    // Pass q_raw_4d as unused src[1] so q_l2 keeps use_count == 1 for L2_NORM_GDN fusion.
                    ggml_build_forward_expand(gf, z);
                    if (lat_h) {
                        ggml_build_forward_expand(gf, lat_h);
                    }
                    ggml_build_forward_expand(gf, q_conv);
                    ggml_tensor * q_raw_4d = ggml_reshape_4d(ctx0, q_conv, 128, 16, B, 1);
                    ggml_tensor * q_l2     = ggml_l2_norm(ctx0, q_raw_4d, eps);
                    ggml_tensor * dummy_g  = ggml_view_4d(ctx0, z, 1, 32, B, 1,
                            sizeof(float), 32 * sizeof(float), (size_t) (32 * B) * sizeof(float), 0);
                    ggml_tensor * gdn_res  = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 128 * 32, B);
                    gdn_res->op     = GGML_OP_GATED_DELTA_NET;
                    gdn_res->src[0] = q_l2;
                    gdn_res->src[1] = q_raw_4d;
                    gdn_res->src[2] = z;
                    gdn_res->src[3] = dummy_g;
                    gdn_res->src[4] = dummy_g;
                    gdn_res->src[5] = s_all_direct;
                    gdn_res->src[6] = inp->t_gdn_slot;
                    gdn_res->src[7] = s_snap_direct;
                    gdn_res->op_params[0] = 1;
                    gdn_res->op_params[6] = 3; // NO_STATE_OUT | READONLY_QUERY
                    gdn_o = ggml_reshape_4d(ctx0, gdn_res, 128, 32, B, 1);
                } else {
                    // Readonly state query: o = (1/sqrt(128)) * S_0 @ q_32
                    ggml_tensor * q_l2   = ggml_l2_norm(ctx0, ggml_reshape_4d(ctx0, q_conv, 128, 16, B, 1), eps); // [128, 16, 7, 1]
                    ggml_tensor * q_32   = ggml_repeat_4d(ctx0, q_l2, 128, 32, B, 1); // tiled [16 -> 32], matches target s_l!
                    ggml_tensor * q_perm = ggml_cont(ctx0, ggml_permute(ctx0, q_32, 0, 2, 1, 3)); // [128(K), 7(B), 32(H), 1]
                    ggml_tensor * o_perm = ggml_scale(ctx0, ggml_mul_mat(ctx0, s0, q_perm), 0.08838834764831845f); // [128(V), 7, 32, 1]
                    gdn_o = ggml_cont(ctx0, ggml_permute(ctx0, o_perm, 0, 2, 1, 3)); // [128, 32, 7, 1]
                }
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
                // Strided row-contiguous views directly into kv_c (zero intermediate CONT copies)
                ggml_tensor * k_4d  = ggml_view_4d(ctx0, kv_c, 128, 16, B, 1,
                        128 * sizeof(float), nb1_kv, nb1_kv * (size_t) B, 0);
                ggml_tensor * v_4d  = ggml_view_4d(ctx0, kv_c, 128, 32, B, 1,
                        128 * sizeof(float), nb1_kv, nb1_kv * (size_t) B, 2048 * sizeof(float));

                ggml_tensor * g_val = ggml_mul(ctx0, ggml_softplus(ctx0, ggml_add(ctx0, a_lin, dl.gdn_dt_bias)), dl.gdn_a); // [32, B]
                ggml_tensor * g_4d  = ggml_reshape_4d(ctx0, g_val, 1, 32, B, 1);
                ggml_tensor * b_4d  = ggml_reshape_4d(ctx0, ggml_sigmoid(ctx0, b_lin), 1, 32, B, 1);

                // Keep both L2_NORM ops immediately adjacent to GATED_DELTA_NET so HTP_FUSE_L2_NORM_GDN fuses them,
                // and expand a_lin/b_lin before g_4d so GDN_GATE_PREP + SIGMOID(b_lin) stay adjacent for GDN_GATE_BETA.
                ggml_build_forward_expand(gf, q_conv);
                ggml_build_forward_expand(gf, kv_c);
                ggml_build_forward_expand(gf, a_lin);
                ggml_build_forward_expand(gf, b_lin);
                ggml_build_forward_expand(gf, g_4d);
                ggml_build_forward_expand(gf, b_4d);
                if (!htp_gdn_direct) {
                    ggml_build_forward_expand(gf, s0);
                }
                ggml_tensor * q_l2  = ggml_l2_norm(ctx0, ggml_reshape_4d(ctx0, q_conv, 128, 16, B, 1), eps);
                ggml_tensor * k_l2  = ggml_l2_norm(ctx0, k_4d, eps);

                if (htp_gdn_direct) {
                    // Direct FP32/FP16 state input + NO_STATE_OUT (skips Pass 2 & 2 MiB state writeback).
                    ggml_tensor * gdn_res = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 128 * 32, B);
                    gdn_res->op     = GGML_OP_GATED_DELTA_NET;
                    gdn_res->src[0] = q_l2;
                    gdn_res->src[1] = k_l2;
                    gdn_res->src[2] = v_4d;
                    gdn_res->src[3] = g_4d;
                    gdn_res->src[4] = b_4d;
                    gdn_res->src[5] = s_all_direct;
                    gdn_res->src[6] = inp->t_gdn_slot;
                    gdn_res->src[7] = s_snap_direct;
                    gdn_res->op_params[0] = 1;
                    gdn_res->op_params[6] = 1; // NO_STATE_OUT
                    gdn_o = ggml_reshape_4d(ctx0, gdn_res, 128, 32, B, 1);
                } else {
                    ggml_tensor * gdn_res = ggml_gated_delta_net(ctx0, q_l2, k_l2, v_4d, g_4d, b_4d, s0, /*K=*/1);
                    // First 128*32*B floats are attn_out; discard trailing new_state (target s0 untouched)
                    gdn_o = ggml_view_4d(ctx0, gdn_res, 128, 32, B, 1,
                            128 * sizeof(float), 128 * 32 * sizeof(float), 128 * 32 * B * sizeof(float), 0);
                }
            }

            // NOTE: DSpine2 GDN reader uses sigmoid(z), NOT silu(z)!
            ggml_tensor * o_gated = ggml_mul(ctx0, build_rms_norm_w(ctx0, gdn_o, dl.gdn_norm, eps), ggml_sigmoid(ctx0, z));
            ggml_tensor * go      = ggml_mul_mat(ctx0, dl.gdn_out_proj, ggml_reshape_2d(ctx0, o_gated, 4096, B)); // [H, B]

            if (dl.clsm_h_down != nullptr) {
                // CLSM dynamic gate: ao += go * (base_scale + 0.5 * tanh(gate_up(silu(h_down(hn_conv) + s_down(qsa_stats) + b))))
                ggml_tensor * lat_s = ggml_add(ctx0, ggml_mul_mat(ctx0, dl.clsm_s_down, qsa_stats), dl.clsm_s_down_b);
                ggml_tensor * lat_g = ggml_silu(ctx0, ggml_add(ctx0, lat_h, lat_s));
                ggml_tensor * dyn_g = ggml_mul_mat(ctx0, dl.clsm_gate_up, lat_g);
                ggml_tensor * gate_c = ggml_add(ctx0, ggml_scale(ctx0, ggml_tanh(ctx0, dyn_g), 0.5f), dl.clsm_base_scale);
                ao = ggml_add(ctx0, ao, ggml_mul(ctx0, go, gate_c));
            } else {
                // Official DSpine2 static CLSM gate: ao += go * base_scale
                ao = ggml_add(ctx0, ao, ggml_mul(ctx0, go, dl.clsm_base_scale));
            }
        }

        // 2C. Finish Attn Conv + Residual + Optional Pre-MLP Top-16 Minimal Spine Hop -> Post-Attn RMSNorm
        ggml_tensor * ao_fin  = build_dspine_conv2(*this, ao, ak, layer.dflash_attn_conv_base, 1);
        h                     = ggml_add(ctx0, res_attn, ao_fin);
        if (minimal_spine && dl.bridge_read_norm != nullptr) {
            const int32_t hop = minimal_hop_idx++;
            GGML_ASSERT(ds.bridge_read_res_scale != nullptr && hop < ds.bridge_read_res_scale->ne[0]);
            GGML_ASSERT(ds.bridge_raw_inv_temp   != nullptr && hop < ds.bridge_raw_inv_temp->ne[0]);
            GGML_ASSERT(ds.bridge_write_scale    != nullptr && hop < ds.bridge_write_scale->ne[0]);
            GGML_ASSERT(core_k > 0);
            const int32_t k_top_m = (int32_t) std::min<int64_t>(16, core_k);
            ggml_tensor * h_snd  = ggml_cont(ctx0, ggml_view_2d(ctx0, h, H, S_snd, h->nb[1], 0)); // [H, 6]
            ggml_tensor * hq_n   = build_rms_norm_w(ctx0, h_snd, dl.bridge_read_norm, eps);        // [H, 6]
            ggml_tensor * hn_7   = build_rms_norm_w(ctx0, h,     dl.bridge_state_norm, eps);       // [H, 7]

            ggml_tensor * v_act  = ggml_swiglu_split(ctx0,
                    ggml_mul_mat(ctx0, dl.bridge_read_gate, hq_n),
                    ggml_mul_mat(ctx0, dl.bridge_read_down, hq_n)); // [384, 6]
            ggml_tensor * r_sc   = ggml_view_1d(ctx0, ds.bridge_read_res_scale, 1, (size_t) hop * sizeof(float));
            ggml_tensor * h_q    = ggml_add(ctx0, hq_n, ggml_mul(ctx0, ggml_mul_mat(ctx0, dl.bridge_read_up, v_act), r_sc)); // [H, 6]

            // Core-8192 Top-16 Sharp Soft-Token Readout
            ggml_tensor * logits_core = ggml_mul_mat(ctx0, lm_core, h_q); // [8192, 6]
            ggml_tensor * top_loc     = ggml_top_k(ctx0, logits_core, k_top_m); // I32 [16, 6]
            ggml_tensor * top_loc_1d  = ggml_reshape_1d(ctx0, top_loc, (int64_t) k_top_m * S_snd); // I32 [96]

            ggml_tensor * top_logits  = ggml_reshape_2d(ctx0,
                    ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, logits_core, 1, core_k, S_snd), top_loc),
                    k_top_m, S_snd); // [16, 6]

            ggml_tensor * raw_t  = ggml_view_1d(ctx0, ds.bridge_raw_inv_temp, 1, (size_t) hop * sizeof(float));
            ggml_tensor * beta_t = ggml_scale_bias(ctx0, ggml_sigmoid(ctx0, raw_t), 11.5f, 0.5f); // [1]
            ggml_tensor * p_top  = ggml_soft_max(ctx0, ggml_mul(ctx0, top_logits, beta_t)); // [16, 6]

            ggml_tensor * core_2d   = ggml_reshape_2d(ctx0, ds.bridge_core_ids, 1, core_k);
            ggml_tensor * top_gid   = ggml_reshape_1d(ctx0, ggml_get_rows(ctx0, core_2d, top_loc_1d), (int64_t) k_top_m * S_snd);
            ggml_tensor * emb_top   = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, tok_embd, top_gid), H, k_top_m, S_snd);
            ggml_tensor * emb_top_t = ggml_cont(ctx0, ggml_transpose(ctx0, emb_top)); // [16, H, 6]
            ggml_tensor * e_pred    = ggml_reshape_2d(ctx0,
                    ggml_mul_mat(ctx0, emb_top_t, ggml_reshape_3d(ctx0, p_top, k_top_m, 1, S_snd)), H, S_snd); // [H, 6]

            ggml_tensor * e_in_7 = ggml_concat(ctx0, raw_e_a, e_pred, 1); // [H, 7]
            ggml_tensor * en_7   = build_rms_norm_w(ctx0, e_in_7, dl.bridge_emb_norm, eps); // [H, 7]

            // 8-Head 7x7 Causal ALiBi Minimal Spine
            ggml_tensor * q_p    = ggml_mul_mat(ctx0, ds.bridge_pfx_q, hn_7); // [512, 7]
            ggml_tensor * k_p    = ggml_mul_mat(ctx0, ds.bridge_pfx_k, en_7); // [512, 7]
            ggml_tensor * v_p    = ggml_mul_mat(ctx0, ds.bridge_pfx_v, en_7); // [512, 7]

            ggml_tensor * qp_3d  = ggml_permute(ctx0, ggml_reshape_3d(ctx0, q_p, qsp_hd, qsp_nh, B), 0, 2, 1, 3); // [64, 7, 8]
            ggml_tensor * kp_3d  = ggml_permute(ctx0, ggml_reshape_3d(ctx0, k_p, qsp_hd, qsp_nh, B), 0, 2, 1, 3); // [64, 7, 8]
            ggml_tensor * vp_3d  = ggml_permute(ctx0, ggml_reshape_3d(ctx0, v_p, qsp_hd, qsp_nh, B), 0, 2, 1, 3); // [64, 7, 8]
            ggml_tensor * vp_t   = ggml_cont(ctx0, ggml_transpose(ctx0, vp_3d)); // [7, 64, 8]

            ggml_tensor * sp_sc  = ggml_add(ctx0, ggml_scale(ctx0, ggml_mul_mat(ctx0, kp_3d, qp_3d), 0.125f), inp->t_qsp_alibi);
            ggml_tensor * sp_pr  = ggml_soft_max(ctx0, sp_sc); // [7, 7, 8]
            ggml_tensor * agg_v  = ggml_reshape_2d(ctx0,
                    ggml_cont(ctx0, ggml_permute(ctx0, ggml_mul_mat(ctx0, vp_t, sp_pr), 0, 2, 1, 3)),
                    spine_dim, B); // [512, 7]
            ggml_tensor * wp_out = ggml_mul_mat(ctx0, dl.bridge_write_proj, agg_v); // [H, 7]

            // RMS-scaled writeback
            ggml_tensor * h_sqm  = ggml_scale(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, h)), 1.0f / (float) H);
            ggml_tensor * h_rms  = ggml_sqrt(ctx0, ggml_clamp(ctx0, h_sqm, 1.0e-30f, 1.0e30f)); // [1, 7]
            ggml_tensor * w_sc   = ggml_view_1d(ctx0, ds.bridge_write_scale, 1, (size_t) hop * sizeof(float));
            h = ggml_add(ctx0, h, ggml_mul(ctx0, ggml_mul(ctx0, wp_out, h_rms), w_sc));
        }
        hn                    = build_rms_norm_w(ctx0, h, layer.ffn_norm, eps);

        ggml_tensor * res_mlp = h;
        ggml_tensor * mk      = ggml_mul_mat(ctx0, layer.dflash_ffn_conv_proj, hn);
        ggml_tensor * mlp_in  = build_dspine_conv2(*this, hn, mk, layer.dflash_ffn_conv_base, 0);

        ggml_tensor * mlp_act = ggml_swiglu_split(ctx0,
                ggml_mul_mat(ctx0, layer.ffn_gate, mlp_in),
                ggml_mul_mat(ctx0, layer.ffn_up, mlp_in));
        ggml_tensor * mo      = ggml_mul_mat(ctx0, layer.ffn_down, mlp_act);
        ggml_tensor * mo_fin  = build_dspine_conv2(*this, mo, mk, layer.dflash_ffn_conv_base, 1);
        h                     = ggml_add(ctx0, res_mlp, mo_fin);

        const bool is_last        = (li == n_layer - 1);
        const bool has_bridge_hop = (!no_bridge) && (!minimal_spine) && (!is_last) && (li < (int) hparams.dspine_bridge_hops);

        if (has_bridge_hop) {
            // 2D. Inter-Layer QSP-Bridge Hop (L0->L1 .. L3->L4)
            ggml_tensor * h_snd  = ggml_cont(ctx0, ggml_view_2d(ctx0, h, H, S_snd, h->nb[1], 0)); // [H, 6]
            ggml_tensor * hq_n   = build_rms_norm_w(ctx0, h_snd, dl.bridge_read_norm, eps);        // [H, 6]
            ggml_tensor * v_act  = ggml_swiglu_split(ctx0,
                    ggml_mul_mat(ctx0, dl.bridge_read_gate, hq_n),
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
        if (use_selector || use_minitail) {
            // CLSM-DFlash direct host reranker (Markov Selector / MiniTail-GRU / Hybrid):
            // keep only TOP_K + GET_ROWS(unary) (+ optional selector_hidden) on the draft device
            // (zero HTP->CPU graph split), and run the 7-step walk directly on host CPU.
            if (use_selector) {
                // Hoist sel_gate adjacent to p1_logits (shared input h_raw) BEFORE TOP_K + GET_ROWS
                // so HTP fuses {lm_head_p1, dflash_selector_hidden} into a 2-weight MUL_MAT_NX
                // while keeping TOP_K + GET_ROWS strictly adjacent for HTP_FUSE_TOP_K_VALUES.
                ggml_build_forward_expand(gf, p1_logits);
                ggml_tensor * sel_gate = ggml_mul_mat(ctx0, model.dflash_selector_hidden, h_raw); // F32 [rank, B]
                ggml_set_output(sel_gate);
                res->t_dspine_sel_gate = sel_gate;
                ggml_build_forward_expand(gf, sel_gate);
            }

            const int64_t raw_top_k = params.dspine_sel_topk > 0
                    ? (int64_t) params.dspine_sel_topk
                    : (use_minitail
                            ? (int64_t) (hparams.dspine_minitail_top_k > 0 ? hparams.dspine_minitail_top_k : 32)
                            : (int64_t) hparams.dflash_selector_top_k);
            const int64_t top_k = std::clamp<int64_t>(raw_top_k > 0 ? raw_top_k : (use_minitail ? 32 : 16), 1, p1_logits->ne[0]);
            ggml_tensor * sel_cand    = ggml_top_k(ctx0, p1_logits, (int) top_k); // I32 [top_k, B]
            ggml_tensor * logits_rows = ggml_reshape_3d(ctx0, p1_logits, 1, p1_logits->ne[0], B);
            ggml_tensor * sel_unary   = ggml_get_rows(ctx0, logits_rows, sel_cand); // F32 [1, top_k, B]

            ggml_set_output(sel_cand);
            ggml_set_output(sel_unary);
            res->t_dspine_sel_cand  = sel_cand;
            res->t_dspine_sel_unary = sel_unary;
            ggml_build_forward_expand(gf, sel_cand);
            ggml_build_forward_expand(gf, sel_unary);

            if (use_minitail && res->t_dspine_h_raw == nullptr) {
                ggml_set_output(h_raw);
                res->t_dspine_h_raw = h_raw;
                ggml_build_forward_expand(gf, h_raw);
            }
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
    const bool use_innov    = (u_spine != nullptr && e_in_last != nullptr);
    const bool tail_has_lm  = (ds.tail_lm_norm != nullptr);
    const bool tail_has_pfx = (ds.tail_pfx_q   != nullptr);
    ggml_tensor * cur_tok   = inp->t_anc_tok; // I32 [1] (global vocab ID)
    ggml_tensor * cur_local = nullptr;        // I32 [1] (local index into lm_head_p1 for s > 0)
    ggml_tensor * w_anc     = tail_has_lm ? ggml_get_rows(ctx0, lm_head_full, inp->t_anc_tok) : nullptr; // [H, 1]
    ggml_tensor * k_hist    = nullptr;        // [tail_hd, s+1, tail_nh]
    ggml_tensor * v_hist    = nullptr;        // [tail_hd, s+1, tail_nh]
    ggml_tensor * out_cat   = nullptr;        // I32 [B]

    for (int32_t s = 0; s < tail_steps; ++s) {
        ggml_tensor * hs = ggml_cont(ctx0, ggml_view_2d(ctx0, h_raw, H, 1, h_raw->nb[1], (size_t) s * h_raw->nb[1]));
        ggml_tensor * e  = (s == 0) ? raw_e_a : ggml_get_rows(ctx0, tok_embd, cur_tok); // [H, 1]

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
        ggml_tensor * tcat = nullptr;
        if (tail_has_lm) {
            ggml_tensor * w = (s == 0) ? w_anc
                    : (use_p1_for_tail ? ggml_get_rows(ctx0, lm_head_p1, cur_local)
                                       : ggml_get_rows(ctx0, lm_head_full, cur_tok)); // [H, 1]
            ggml_tensor * wn_s = build_rms_norm_w(ctx0, w, ds.tail_lm_norm, eps);
            tcat = ggml_concat(ctx0, ggml_concat(ctx0, hn_s, en_s, 0), wn_s, 0); // [3*H, 1]
        } else {
            tcat = ggml_concat(ctx0, hn_s, en_s, 0); // [2*H, 1]
        }

        ggml_tensor * sw_act = ggml_swiglu_split(ctx0,
                ggml_mul_mat(ctx0, ds.tail_gate_proj, tcat),
                ggml_mul_mat(ctx0, ds.tail_up_proj, tcat));
        ggml_tensor * sw_del = ggml_mul_mat(ctx0, ds.tail_down_proj, sw_act); // [H, 1]

        ggml_tensor * m_s   = ggml_add(ctx0, h_base, sw_del); // [H, 1]
        ggml_tensor * fin_h = m_s;
        if (tail_has_pfx) {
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
            fin_h                 = ggml_add(ctx0, m_s, pfx_del);            // [H, 1]
        }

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

bool llama_model_dspine_has_minitail(const struct llama_model * model) {
    return llama_model_is_dspine(model) &&
           model->hparams.dspine_minitail_type == LLAMA_DSPINE_MINITAIL_TYPE_GRU &&
           model->dspine.minitail_h_proj   != nullptr &&
           model->dspine.minitail_emb_proj != nullptr &&
           model->dspine.minitail_in_norm  != nullptr &&
           model->dspine.minitail_gru_ih_w != nullptr &&
           model->dspine.minitail_gru_ih_b != nullptr &&
           model->dspine.minitail_gru_hh_w != nullptr &&
           model->dspine.minitail_gru_hh_b != nullptr &&
           model->dspine.minitail_out_norm != nullptr &&
           model->dspine.minitail_out_proj != nullptr &&
           model->dspine.minitail_alpha    != nullptr;
}

bool llama_model_dspine_has_selector(const struct llama_model * model) {
    const bool has_markov = llama_model_is_dspine(model) &&
                            model->dflash_selector_hidden != nullptr &&
                            model->dflash_selector_prev != nullptr &&
                            model->dflash_selector_next != nullptr;
    return has_markov || llama_model_dspine_has_minitail(model);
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
    const bool need_emb_core_t = (ds.bridge_cluster_toks != nullptr);
    if (!model_tgt || !model_tgt->output || !ds.bridge_core_ids || (need_emb_core_t && !model_tgt->tok_embd)) {
        return false;
    }

    // Determine desired persistent core dtype:
    // - Quantized drafts (e.g. Q4_0) default to Q4_0 (~18 MiB total for lm_core + emb_core_t, or ~9 MiB for minimal_spine)
    // - Full-precision drafts (F16/BF16/F32) default to F16 (~64 MiB total, or ~32 MiB for minimal_spine)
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

    if (st.t_lm_core != nullptr && (!need_emb_core_t || st.t_emb_core_t != nullptr) &&
        st.core_tgt_model == model_tgt && st.core_type == want_type) {
        return true;
    }

    const int64_t t_start = ggml_time_us();
    const int64_t H       = model.hparams.n_embd;
    const int64_t core_k  = ds.bridge_core_ids->ne[0];

    // Materialize lm_core [H, core_k] (and emb_core_t [core_k, H] for full QSP-Bridge only) once via a
    // short-lived local ggml_backend_sched so F32 scratch is freed immediately on return instead of
    // permanently high-water-marking ctx_dft->sched's compute buffer.
    synchronize();

    std::vector<float> lm_host((size_t) H * (size_t) core_k);
    std::vector<float> emb_t_host;
    if (need_emb_core_t) {
        emb_t_host.resize((size_t) core_k * (size_t) H);
    }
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

        ggml_cgraph * gf = ggml_new_graph_custom(tmp_ctx.get(), 16, false);
        ggml_tensor * lm_f32    = ggml_get_rows(tmp_ctx.get(), model_tgt->output, ds.bridge_core_ids); // [H, core_k]
        ggml_set_output(lm_f32);
        ggml_build_forward_expand(gf, lm_f32);

        ggml_tensor * emb_t_f32 = nullptr;
        if (need_emb_core_t) {
            ggml_tensor * src_emb = (st.t_tok_embd_dev != nullptr) ? st.t_tok_embd_dev : model_tgt->tok_embd;
            ggml_tensor * emb_f32 = ggml_get_rows(tmp_ctx.get(), src_emb, ds.bridge_core_ids); // [H, core_k]
            emb_t_f32 = ggml_cont(tmp_ctx.get(), ggml_transpose(tmp_ctx.get(), emb_f32));      // [core_k, H]
            ggml_set_output(emb_t_f32);
            ggml_build_forward_expand(gf, emb_t_f32);
        }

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

        ggml_backend_tensor_get(lm_f32, lm_host.data(), 0, lm_host.size() * sizeof(float));
        if (need_emb_core_t) {
            ggml_backend_tensor_get(emb_t_f32, emb_t_host.data(), 0, emb_t_host.size() * sizeof(float));
        }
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
    ggml_set_name(t_lm,  "dspine.bridge_lm_core");
    ggml_tensor * t_emb = nullptr;
    if (need_emb_core_t) {
        t_emb = ggml_new_tensor_2d(st.core_ctx.get(), want_type, core_k, H);
        ggml_set_name(t_emb, "dspine.bridge_emb_core_t");
    }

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

    upload_converted(t_lm, lm_host, core_k, H);
    if (need_emb_core_t) {
        upload_converted(t_emb, emb_t_host, H, core_k);
    }

    st.t_lm_core      = t_lm;
    st.t_emb_core_t   = t_emb;
    st.core_tgt_model = model_tgt;
    st.core_type      = want_type;

    const double mb = (double) ggml_backend_buffer_get_size(st.core_buf.get()) / (1024.0 * 1024.0);
    const double ms = (double) (ggml_time_us() - t_start) / 1000.0;
    if (need_emb_core_t) {
        LLAMA_LOG_INFO("%s: materialized persistent lm_core [%" PRId64 ", %" PRId64 "] + emb_core_t [%" PRId64 ", %" PRId64 "] "
                "(type=%s, buft=%s, %.2f MiB) in %.1f ms\n",
                __func__, H, core_k, core_k, H, ggml_type_name(want_type), ggml_backend_buft_name(buft), mb, ms);
    } else {
        LLAMA_LOG_INFO("%s: materialized persistent lm_core [%" PRId64 ", %" PRId64 "] (minimal_spine: skipped unused emb_core_t, "
                "type=%s, buft=%s, %.2f MiB) in %.1f ms\n",
                __func__, H, core_k, ggml_type_name(want_type), ggml_backend_buft_name(buft), mb, ms);
    }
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

bool llama_context::dspine_ensure_qsa_rot_tensors(const llama_kv_cache * tgt_kv) {
    auto & st = dspine_step_state;
    const int32_t want_k_n = tgt_kv ? tgt_kv->get_attn_rot_k_n() : 0;
    const int32_t want_v_n = tgt_kv ? tgt_kv->get_attn_rot_v_n() : 0;

    if (want_k_n <= 0 && want_v_n <= 0) {
        if (st.t_qsa_rot_k != nullptr || st.t_qsa_rot_v != nullptr || st.qsa_rot_buf != nullptr) {
            synchronize();
            graph_cache_invalidate();
            st.t_qsa_rot_k        = nullptr;
            st.t_qsa_rot_v        = nullptr;
            st.qsa_rot_buf.reset();
            st.qsa_rot_ctx.reset();
            st.qsa_rot_cached_k_n = 0;
            st.qsa_rot_cached_v_n = 0;
            st.qsa_rot_tgt_kv     = nullptr;
        }
        return true;
    }

    const int64_t n_hd = model.hparams.n_embd_head_k();
    if ((want_k_n > 0 && (n_hd % want_k_n != 0)) ||
        (want_v_n > 0 && (n_hd % want_v_n != 0))) {
        LLAMA_LOG_ERROR("%s: target KV Hadamard rotation size (k=%d, v=%d) does not divide draft n_embd_head=%" PRId64 "\n",
                __func__, want_k_n, want_v_n, n_hd);
        return false;
    }

    if (st.qsa_rot_tgt_kv == tgt_kv &&
        st.qsa_rot_cached_k_n == want_k_n &&
        st.qsa_rot_cached_v_n == want_v_n &&
        (want_k_n == 0 || st.t_qsa_rot_k != nullptr) &&
        (want_v_n == 0 || st.t_qsa_rot_v != nullptr)) {
        return true;
    }

    const float * h_k = (want_k_n > 0) ? tgt_kv->get_attn_rot_hadamard(want_k_n) : nullptr;
    const float * h_v = (want_v_n > 0) ? tgt_kv->get_attn_rot_hadamard(want_v_n) : nullptr;
    if ((want_k_n > 0 && h_k == nullptr) || (want_v_n > 0 && h_v == nullptr)) {
        LLAMA_LOG_ERROR("%s: missing precomputed Hadamard matrix in target KV cache (k=%d, v=%d)\n",
                __func__, want_k_n, want_v_n);
        return false;
    }

    if (st.t_qsa_rot_k != nullptr || st.t_qsa_rot_v != nullptr || st.qsa_rot_buf != nullptr) {
        synchronize();
        graph_cache_invalidate();
    }
    st.t_qsa_rot_k        = nullptr;
    st.t_qsa_rot_v        = nullptr;
    st.qsa_rot_buf.reset();
    st.qsa_rot_ctx.reset();
    st.qsa_rot_cached_k_n = 0;
    st.qsa_rot_cached_v_n = 0;
    st.qsa_rot_tgt_kv     = nullptr;

    ggml_backend_dev_t dev = model.dev_layer(0);
    ggml_backend_buffer_type_t buft = dev
        ? ggml_backend_dev_buffer_type(dev)
        : ((!model.layers.empty() && model.layers[0].wq && model.layers[0].wq->buffer)
            ? ggml_backend_buffer_get_type(model.layers[0].wq->buffer)
            : ggml_backend_cpu_buffer_type());

    ggml_init_params rot_init = { ggml_tensor_overhead() * 4, nullptr, /*no_alloc=*/ true };
    st.qsa_rot_ctx.reset(ggml_init(rot_init));
    if (!st.qsa_rot_ctx) {
        return false;
    }

    ggml_tensor * tk = nullptr;
    ggml_tensor * tv = nullptr;
    if (want_k_n > 0) {
        tk = ggml_new_tensor_2d(st.qsa_rot_ctx.get(), GGML_TYPE_F32, want_k_n, want_k_n);
        // Prefix with "cache_" so backends that auto-tile weights keep this flat F32.
        ggml_set_name(tk, "cache_dspine_qsa_rot_k");
    }
    if (want_v_n > 0) {
        if (want_v_n == want_k_n && tk != nullptr) {
            tv = tk;
        } else {
            tv = ggml_new_tensor_2d(st.qsa_rot_ctx.get(), GGML_TYPE_F32, want_v_n, want_v_n);
            ggml_set_name(tv, "cache_dspine_qsa_rot_v");
        }
    }

    st.qsa_rot_buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(st.qsa_rot_ctx.get(), buft));
    if (!st.qsa_rot_buf) {
        st.qsa_rot_ctx.reset();
        LLAMA_LOG_ERROR("%s: failed to allocate QSA Hadamard rotation buffer on %s\n",
                __func__, ggml_backend_buft_name(buft));
        return false;
    }
    ggml_backend_buffer_set_usage(st.qsa_rot_buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    if (tk != nullptr) {
        ggml_backend_tensor_set(tk, h_k, 0, ggml_nbytes(tk));
    }
    if (tv != nullptr && tv != tk) {
        ggml_backend_tensor_set(tv, h_v, 0, ggml_nbytes(tv));
    }

    st.t_qsa_rot_k        = tk;
    st.t_qsa_rot_v        = tv;
    st.qsa_rot_cached_k_n = want_k_n;
    st.qsa_rot_cached_v_n = want_v_n;
    st.qsa_rot_tgt_kv     = tgt_kv;

    LLAMA_LOG_INFO("%s: staged persistent QSA Hadamard rotation tensors (k=%d, v=%d, buft=%s, %.1f KiB)\n",
            __func__, want_k_n, want_v_n, ggml_backend_buft_name(buft),
            (double) ggml_backend_buffer_get_size(st.qsa_rot_buf.get()) / 1024.0);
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

    const bool model_has_bridge   = (model.hparams.dspine_bridge_hops > 0 && model.dspine.bridge_core_ids != nullptr);
    const bool model_has_tail     = (model.hparams.dspine_tail_steps > 0 && model.dspine.tail_h_norm != nullptr);
    const bool model_has_sel      = (model.dflash_selector_hidden != nullptr &&
                                     model.dflash_selector_prev   != nullptr &&
                                     model.dflash_selector_next   != nullptr);
    const bool model_has_minitail = llama_model_dspine_has_minitail(&model);

    auto & st = dspine_step_state;
    ensure_dspine_env_loaded(st);
    const int64_t t_step0 = st.env_cfg.profile_sel ? ggml_time_us() : 0;
    st.active        = true;
    st.n_seq         = 1;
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
    const bool bypass_rerank = inp->no_selector || st.env_cfg.no_selector_ovr;
    st.use_selector = (st.tail_steps == 0) && model_has_sel && !bypass_rerank;
    st.use_minitail = (st.tail_steps == 0) && model_has_minitail && !bypass_rerank && !st.env_cfg.no_minitail_ovr;
    const int32_t meta_sel_topk = st.use_minitail
            ? (model.hparams.dspine_minitail_top_k > 0
                    ? (int32_t) model.hparams.dspine_minitail_top_k
                    : (model.hparams.dflash_selector_top_k > 0 ? (int32_t) model.hparams.dflash_selector_top_k : 32))
            : (model.hparams.dflash_selector_top_k > 0 ? (int32_t) model.hparams.dflash_selector_top_k : 16);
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

    // Precompute softmax(layer_fusion_weights) once on host (30 floats) to eliminate
    // 5 small DSP ops (SOFT_MAX + CONT(TRANSPOSE) + MUL_MAT) on every draft step.
    if (!st.layer_fusion_probs_loaded && model.dspine.layer_fusion_weights != nullptr &&
        model.dspine.layer_fusion_weights->type == GGML_TYPE_F32 &&
        model.dspine.layer_fusion_weights->ne[0] == 6 &&
        model.dspine.layer_fusion_weights->ne[1] == n_layer) {
        std::vector<float> w_raw((size_t) (6 * n_layer));
        if (dspine_host_table_readable(model.dspine.layer_fusion_weights)) {
            std::memcpy(w_raw.data(), model.dspine.layer_fusion_weights->data, w_raw.size() * sizeof(float));
        } else {
            ggml_backend_tensor_get(model.dspine.layer_fusion_weights, w_raw.data(), 0, w_raw.size() * sizeof(float));
        }
        st.layer_fusion_probs_host.resize(w_raw.size());
        for (int32_t li = 0; li < n_layer; ++li) {
            const float * src = w_raw.data() + (size_t) li * 6;
            float *       dst = st.layer_fusion_probs_host.data() + (size_t) li * 6;
            float mx = src[0];
            for (int k = 1; k < 6; ++k) mx = std::max(mx, src[k]);
            float sum = 0.0f;
            for (int k = 0; k < 6; ++k) {
                dst[k] = std::exp(src[k] - mx);
                sum += dst[k];
            }
            const float inv = (sum > 0.0f) ? (1.0f / sum) : (1.0f / 6.0f);
            for (int k = 0; k < 6; ++k) dst[k] *= inv;
        }
        st.layer_fusion_probs_loaded = true;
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
        st.qsa_rot_k_n   = 0;
        st.qsa_rot_v_n   = 0;
        st.tgt_kv_gen      = 0;
        st.tgt_recr_gen    = 0;
        st.tgt_kv_alloc    = 0;
        st.tgt_kv_n_stream = 0;
    } else {
        GGML_ASSERT(cparams.ctx_other != nullptr);
        // Ensure target deferred GDN state is flushed before reading s_l
        if (!cparams.ctx_other->flush_pending_gdn_commit(true)) {
            st.active = false;
            return -1;
        }
        cparams.ctx_other->synchronize();

        const llama_kv_cache         * tgt_kv         = nullptr;
        const llama_memory_recurrent * tgt_recr       = nullptr;
        bool                           has_hybrid_idx = false;
        dspine_resolve_target_memory(cparams.ctx_other->get_memory(), tgt_kv, tgt_recr, has_hybrid_idx);
        const bool uses_gdn = dspine_model_uses_gdn(model);
        if (tgt_kv == nullptr || (uses_gdn && tgt_recr == nullptr)) {
            st.active = false;
            return 0;
        }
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

        if (!dspine_ensure_qsa_rot_tensors(tgt_kv)) {
            st.active = false;
            return -1;
        }
        st.qsa_rot_k_n  = tgt_kv->get_attn_rot_k_n();
        st.qsa_rot_v_n  = tgt_kv->get_attn_rot_v_n();
        st.tgt_kv_gen      = tgt_kv->get_storage_gen();
        st.tgt_recr_gen    = tgt_recr ? tgt_recr->buffer_generation() : 0;
        st.tgt_kv_alloc    = tgt_kv->get_kv_alloc_size();
        st.tgt_kv_n_stream = std::max<uint32_t>(1u, tgt_kv->get_n_stream());

        const uint32_t seq_stream   = tgt_kv->get_seq_stream(inp->seq_id);
        GGML_ASSERT(seq_stream < st.tgt_kv_n_stream);
        const int64_t kv_tot_i64    = (int64_t) st.tgt_kv_alloc * (int64_t) st.tgt_kv_n_stream;
        const int64_t stream_off64  = (int64_t) seq_stream * (int64_t) st.tgt_kv_alloc;
        GGML_ASSERT(kv_tot_i64 <= (int64_t) INT32_MAX);
        const int32_t kv_stream_off = (int32_t) stream_off64;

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
                    for (int32_t & c_idx : st.qsa_sel_slots[li]) {
                        GGML_ASSERT(c_idx >= 0 && (uint32_t) c_idx < st.tgt_kv_alloc);
                        c_idx += kv_stream_off;
                    }
                } else {
                    st.qsa_sel_slots[li].clear();
                }
            }
        } else {
            std::vector<int32_t> cells;
            tgt_kv->get_seq_cells(inp->seq_id, cells);
            const int32_t k_sel = st.env_cfg.k_sel_ovr > 0
                    ? st.env_cfg.k_sel_ovr
                    : (int32_t) model.hparams.dspine_k_sel;
            if ((st.env_cfg.fallback_mode == 2 || st.env_cfg.fallback_mode == 3) &&
                k_sel > 0 && (int32_t) cells.size() > k_sel && !model.dspine.qsa_target_layers.empty()) {
                const llama_model * model_tgt = llama_get_model(cparams.ctx_other);
                if (st.env_cfg.fallback_mode == 3) {
                    int32_t min_sz = INT32_MAX;
                    for (int li = 0; li < n_layer; ++li) {
                        std::vector<int32_t> sel;
                        dspine_select_block_mean_kv_cells(
                                model, model_tgt, tgt_kv, st, li, model.dspine.qsa_target_layers[li],
                                inp->seq_id, kv_stream_off, (int32_t) inp->anc_pos,
                                inp->aux_prev, inp->valid_prev, cells, k_sel, st.env_cfg.fallback_wloc,
                                (int32_t) cparams.n_threads, sel);
                        for (int32_t & c_idx : sel) {
                            GGML_ASSERT(c_idx >= 0 && (uint32_t) c_idx < st.tgt_kv_alloc);
                            c_idx += kv_stream_off;
                        }
                        min_sz = std::min<int32_t>(min_sz, (int32_t) sel.size());
                        st.qsa_sel_slots[li].swap(sel);
                    }
                    st.qsa_n_kv = (min_sz == INT32_MAX) ? 0 : min_sz;
                    for (int li = 0; li < n_layer; ++li) {
                        if ((int32_t) st.qsa_sel_slots[li].size() > st.qsa_n_kv) {
                            const int32_t drop = (int32_t) st.qsa_sel_slots[li].size() - st.qsa_n_kv;
                            // Preserve the sink prefix and local tail if sizes ever diverge.
                            const int32_t erase_pos = std::min<int32_t>(64, st.qsa_n_kv);
                            st.qsa_sel_slots[li].erase(
                                    st.qsa_sel_slots[li].begin() + erase_pos,
                                    st.qsa_sel_slots[li].begin() + erase_pos + drop);
                        }
                    }
                } else {
                    const int32_t ref_lid = model.dspine.qsa_target_layers.back();
                    std::vector<int32_t> sel;
                    dspine_select_block_mean_kv_cells(
                            model, model_tgt, tgt_kv, st, 0, ref_lid,
                            inp->seq_id, kv_stream_off, (int32_t) inp->anc_pos,
                            inp->aux_prev, inp->valid_prev, cells, k_sel, st.env_cfg.fallback_wloc,
                            (int32_t) cparams.n_threads, sel);
                    for (int32_t & c_idx : sel) {
                        GGML_ASSERT(c_idx >= 0 && (uint32_t) c_idx < st.tgt_kv_alloc);
                        c_idx += kv_stream_off;
                    }
                    st.qsa_n_kv = (int32_t) sel.size();
                    for (int li = 0; li < n_layer; ++li) {
                        st.qsa_sel_slots[li] = sel;
                    }
                }
            } else {
                const int32_t w_loc = llama_dspine_env_config::resolve_fallback_w_loc(
                        k_sel,
                        (int32_t) model.hparams.dspine_w_loc,
                        st.env_cfg.fallback_wloc,
                        has_hybrid_idx);
                llama_dspine_env_config::select_fallback_kv_cells(
                        cells, k_sel, w_loc, st.env_cfg.fallback_mode);
                for (int32_t & c_idx : cells) {
                    GGML_ASSERT(c_idx >= 0 && (uint32_t) c_idx < st.tgt_kv_alloc);
                    c_idx += kv_stream_off;
                }
                st.qsa_n_kv = (int32_t) cells.size();
                for (int li = 0; li < n_layer; ++li) {
                    st.qsa_sel_slots[li] = cells;
                }
            }
        }

        if (uses_gdn && tgt_recr != nullptr) {
            const int32_t gdn_lid_0 = resolve_dspine_gdn_lid0(model.dspine.gdn_target_layers);
            st.gdn_cell      = tgt_recr->find_seq_cell(inp->seq_id);
            st.has_gdn_state = (st.gdn_cell >= 0 && inp->valid_prev);
            ggml_tensor * s0_all  = ((size_t) gdn_lid_0 < tgt_recr->s_l.size())      ? tgt_recr->s_l[gdn_lid_0]      : nullptr;
            ggml_tensor * s0_snap = ((size_t) gdn_lid_0 < tgt_recr->s_snap_l.size()) ? tgt_recr->s_snap_l[gdn_lid_0] : nullptr;
            const bool direct_slot = st.has_gdn_state && s0_all != nullptr &&
                                     dspine_same_htp_dev(model.layers[0].wq, s0_all);
            // When HTP direct-slot GDN is active, a single runtime slot tensor selects both FP32 s_l[0]
            // and FP16 s_snap_l[slot-1] without changing graph topology between call 1 and call 2.
            st.gdn_from_snap = !direct_slot && (st.has_gdn_state && st.gdn_cell > 0 && s0_snap != nullptr);
        } else {
            st.gdn_cell      = -1;
            st.has_gdn_state = false;
            st.gdn_from_snap = false;
        }
    }

    const bool can_shrink_b = st.no_bridge && (st.tail_steps == 0) && !st.capture_debug;
    auto bucket_active_proposals = [&](int32_t req_out) -> int32_t {
        if (!can_shrink_b || n_prop <= 1 || req_out >= n_prop) {
            return n_prop;
        }
        const int32_t n_need = std::min<int32_t>(n_prop, std::max<int32_t>(1, req_out));
        // Causal active-slot buckets {1, 2, 6, n_prop}:
        //  1    -> 1 (single-pass 32x1 HVX GEMV; skips slot_init_* & t_anc_rms)
        //  2    -> 2 (single-pass 32x2 HVX; skips dead conv taps >= 2)
        //  3..6 -> 6 (stays on single-tile HMX across v79/v81/v85 — avoiding v79's
        //             slower 32x4 HVX path at m=3..4 under thermal throttle — while
        //             dropping the dead 7th slot when n_prop == 7 and keeping only 3
        //             graph-cache variants)
        if (n_need <= 1) return 1;
        if (n_need <= 2) return std::min<int32_t>(2, n_prop);
        if (n_need <= 6) return std::min<int32_t>(6, n_prop);
        return n_prop;
    };
    const int32_t n_prop_eff = bucket_active_proposals(max_out);
    st.n_prop_active = n_prop_eff;

    // Bucket QSA prefix KV capacity into fixed power-of-two total-KV tiers so graph reuse hits ~99%
    // across decoding steps instead of rebuilding/reallocating every step as L_c increments.
    auto bucket_qsa_n_kv = [&](int32_t n_kv) -> int32_t {
        if (inp->use_ext_clsm || n_kv <= 0 || !st.env_cfg.qsa_bucket) {
            return n_kv;
        }
        static constexpr int32_t k_tot_buckets[] = { 64, 128, 256, 512, 1024 };
        for (int32_t tot : k_tot_buckets) {
            const int32_t cap = tot - n_prop_eff;
            if (cap > 0 && n_kv <= cap) {
                return cap;
            }
        }
        static constexpr int32_t k_large_buckets[] = { 2048, 4096, 8192, 16384 };
        for (int32_t bk : k_large_buckets) {
            if (n_kv <= bk) {
                return bk;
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
    const bool have_markov_out   = (res != nullptr &&
                                    res->get_dspine_sel_cand()  != nullptr &&
                                    res->get_dspine_sel_unary() != nullptr &&
                                    res->get_dspine_sel_gate()  != nullptr);
    const bool have_minitail_out = (res != nullptr &&
                                    st.use_minitail &&
                                    res->get_dspine_sel_cand()  != nullptr &&
                                    res->get_dspine_sel_unary() != nullptr &&
                                    res->get_dspine_h_raw()     != nullptr);
    const bool have_tok_out      = (res != nullptr && res->get_dspine_tokens() != nullptr);
    if (res == nullptr || status != GGML_STATUS_SUCCESS || (!have_markov_out && !have_minitail_out && !have_tok_out)) {
        LLAMA_LOG_ERROR("%s: DSpine2/CLSM-DFlash graph compute failed (status=%d)\n", __func__, (int) status);
        return -1;
    }

    synchronize();

    const int32_t n_copy = std::min<int32_t>(n_prop_eff, max_out);
    st.out_tokens.resize(n_prop_eff);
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

    if (have_minitail_out) {
        ggml_tensor * t_cand  = res->get_dspine_sel_cand();
        ggml_tensor * t_unary = res->get_dspine_sel_unary();
        ggml_tensor * t_h_raw = res->get_dspine_h_raw();
        ggml_tensor * t_gate  = have_markov_out ? res->get_dspine_sel_gate() : nullptr;
        const int32_t top_k = (int32_t) t_cand->ne[0];
        const int32_t rank  = (t_gate != nullptr) ? (int32_t) t_gate->ne[0] : 0;

        st.sel_cand .resize((size_t) top_k * (size_t) n_prop_eff);
        st.sel_unary.resize((size_t) top_k * (size_t) n_prop_eff);
        st.mt_h_raw .resize((size_t) H     * (size_t) n_prop_eff);
        ggml_backend_tensor_get(t_cand,  st.sel_cand .data(), 0, st.sel_cand .size() * sizeof(int32_t));
        ggml_backend_tensor_get(t_unary, st.sel_unary.data(), 0, st.sel_unary.size() * sizeof(float));
        ggml_backend_tensor_get(t_h_raw, st.mt_h_raw .data(), 0, st.mt_h_raw .size() * sizeof(float));
        if (t_gate != nullptr) {
            st.sel_gate.resize((size_t) rank * (size_t) n_prop_eff);
            ggml_backend_tensor_get(t_gate, st.sel_gate.data(), 0, st.sel_gate.size() * sizeof(float));
        }

        const llama_model * model_tgt = (cparams.ctx_other != nullptr) ? llama_get_model(cparams.ctx_other) : nullptr;
        const int64_t t_mt0 = ggml_time_us();
        if (!dspine_run_minitail_walk(model, model_tgt, st, cparams.n_threads, n_prop_eff, n_copy, top_k, rank, sl_ptr, n_sl, (int32_t) inp->anc_tok, st.out_tokens.data(), st.out_probs.data())) {
            LLAMA_LOG_ERROR("%s: CLSM-DFlash host MiniTail-GRU walk failed\n", __func__);
            return -1;
        }
        const int64_t minitail_us = ggml_time_us() - t_mt0;
        st.mt_walk_calls += 1;
        st.mt_walk_us    += minitail_us;
        if (st.env_cfg.profile_sel) {
            const int64_t step_dt = ggml_time_us() - t_step0;
            st.step_calls += 1;
            st.step_us    += step_dt;
            if (st.step_calls <= 5 || (st.step_calls % 20) == 0) {
                const int n_splits = sched ? ggml_backend_sched_get_n_splits(sched.get()) : -1;
                const ggml_tensor * lm_head_t = (model.output != nullptr) ? model.output : (model_tgt ? model_tgt->output : nullptr);
                const int64_t cache_tot = st.mt_lm_cache.hits + st.mt_lm_cache.misses;
                const double  cache_pct = cache_tot > 0 ? (100.0 * (double) st.mt_lm_cache.hits / (double) cache_tot) : 0.0;
                LLAMA_LOG_INFO("%s: [minitail-walk] call=%" PRId64 " t_dft=%.2f ms (avg=%.2f ms) minitail_us=%" PRId64 " (avg=%.3f ms, lm_get=%.3f ms, lm_dot=%.3f ms, cache=%.1f%% [%" PRId64 "/%" PRId64 "]) splits=%d reused=%d/%" PRId64 " b=%d/%d qsa_kv=%d/%d (mode=%s, d_mt=%u, top_k=%d, n_walk=%d, w=%s, lm=%s/%s)\n",
                        __func__, st.step_calls,
                        (double) step_dt / 1000.0, (double) st.step_us / (1000.0 * (double) st.step_calls),
                        minitail_us, (double) st.mt_walk_us / (1000.0 * (double) st.mt_walk_calls),
                        (double) st.mt_lm_get_us / (1000.0 * (double) st.mt_walk_calls),
                        (double) st.mt_lm_dot_us / (1000.0 * (double) st.mt_walk_calls),
                        cache_pct, st.mt_lm_cache.hits, cache_tot,
                        n_splits, n_reused, st.step_calls, n_prop_eff, n_prop, st.qsa_n_kv, st.qsa_n_kv_cap,
                        t_gate != nullptr ? "hybrid" : "pure",
                        model.hparams.dspine_minitail_dim, top_k, n_copy,
                        ggml_type_name(model.dspine.minitail_h_proj->type),
                        lm_head_t ? ggml_type_name(lm_head_t->type) : "none",
                        (lm_head_t && dspine_host_table_readable(lm_head_t)) ? "host" : "get");
            }
        }
    } else if (have_markov_out) {
        ggml_tensor * t_cand  = res->get_dspine_sel_cand();
        ggml_tensor * t_unary = res->get_dspine_sel_unary();
        ggml_tensor * t_gate  = res->get_dspine_sel_gate();
        const int32_t top_k = (int32_t) t_cand->ne[0];
        const int32_t rank  = (int32_t) t_gate->ne[0];

        st.sel_cand .resize((size_t) top_k * (size_t) n_prop_eff);
        st.sel_unary.resize((size_t) top_k * (size_t) n_prop_eff);
        st.sel_gate .resize((size_t) rank  * (size_t) n_prop_eff);
        ggml_backend_tensor_get(t_cand,  st.sel_cand .data(), 0, st.sel_cand .size() * sizeof(int32_t));
        ggml_backend_tensor_get(t_unary, st.sel_unary.data(), 0, st.sel_unary.size() * sizeof(float));
        ggml_backend_tensor_get(t_gate,  st.sel_gate .data(), 0, st.sel_gate .size() * sizeof(float));

        const int64_t t_sel0 = ggml_time_us();
        if (!dspine_run_selector_walk(model, st, n_prop_eff, n_copy, top_k, rank, sl_ptr, n_sl, (int32_t) inp->anc_tok, st.out_tokens.data(), st.out_probs.data())) {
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
                LLAMA_LOG_INFO("%s: [sel-walk] call=%" PRId64 " t_dft=%.2f ms (avg=%.2f ms) sel=%.3f ms (avg=%.3f ms) splits=%d reused=%d/%" PRId64 " b=%d/%d qsa_kv=%d/%d (top_k=%d, rank=%d, rec=%d, prev=%s, next=%s)\n",
                        __func__, st.step_calls,
                        (double) step_dt / 1000.0, (double) st.step_us / (1000.0 * (double) st.step_calls),
                        (double) sel_dt / 1000.0, (double) st.sel_walk_us / (1000.0 * (double) st.sel_walk_calls),
                        n_splits, n_reused, st.step_calls, n_prop_eff, n_prop, st.qsa_n_kv, st.qsa_n_kv_cap,
                        top_k, rank, model.dflash_selector_decay != nullptr ? 1 : 0,
                        ggml_type_name(model.dflash_selector_prev->type),
                        ggml_type_name(model.dflash_selector_next->type));
            }
        }
    } else {
        ggml_backend_tensor_get(res->get_dspine_tokens(), st.out_tokens.data(), 0, (size_t) n_prop_eff * sizeof(int32_t));
        if (st.tail_steps == 0 && model.dspine.shortlist_ids != nullptr && dspine_host_table_readable(model.dspine.shortlist_ids)) {
            for (int32_t i = 0; i < n_prop_eff; ++i) {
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
                LLAMA_LOG_INFO("%s: [step] call=%" PRId64 " t_dft=%.2f ms (avg=%.2f ms) splits=%d reused=%d/%" PRId64 " b=%d/%d qsa_kv=%d/%d\n",
                        __func__, st.step_calls,
                        (double) step_dt / 1000.0, (double) st.step_us / (1000.0 * (double) st.step_calls),
                        n_splits, n_reused, st.step_calls, n_prop_eff, n_prop, st.qsa_n_kv, st.qsa_n_kv_cap);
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

int32_t llama_context::dspine_draft_batch(
        int32_t                         n_seqs,
        const llama_dspine_step_input * inps,
        llama_token                  ** out_tokens,
        const int32_t                 * max_out_per_seq,
        int32_t                       * out_counts,
        float                        ** out_probs) {
    if (model.arch != LLM_ARCH_DSPINE || n_seqs < 0) {
        return -1;
    }
    if (n_seqs == 0) {
        return 0;
    }
    if (inps == nullptr || out_tokens == nullptr || max_out_per_seq == nullptr || out_counts == nullptr) {
        return -1;
    }

    auto run_serial_fallback = [&]() -> int32_t {
        for (int32_t b = 0; b < n_seqs; ++b) {
            if (out_tokens[b] == nullptr || max_out_per_seq[b] <= 0) {
                out_counts[b] = 0;
                continue;
            }
            const int32_t n_out = dspine_draft_step(&inps[b], out_tokens[b], max_out_per_seq[b]);
            if (n_out < 0) {
                return -1;
            }
            out_counts[b] = n_out;
            if (out_probs != nullptr && out_probs[b] != nullptr && n_out > 0) {
                const auto & probs = dspine_step_state.out_probs;
                for (int32_t i = 0; i < n_out; ++i) {
                    out_probs[b][i] = ((size_t) i < probs.size()) ? probs[i] : 1.0f;
                }
            }
        }
        return n_seqs;
    };

    // Fastpath: N == 1 routes directly to single-sequence dspine_draft_step() (zero overhead, untouched mobile HTP path).
    if (n_seqs == 1) {
        return run_serial_fallback();
    }

    // Check LLAMA_DSPINE_BATCH_MULTI_SEQ toggle (default: enabled on non-HTP backends, disabled on HTP unless explicitly set=1).
    const bool is_htp = !model.layers.empty() && dspine_tensor_is_htp_dev(model.layers[0].wq);
    const bool batch_enabled = llama_dspine_env_config::batch_multi_seq_from_env(is_htp);
    if (!batch_enabled || cparams.ctx_other == nullptr) {
        return run_serial_fallback();
    }

    // Validate eligibility: no external CLSM buffers, valid output buffers, and homogeneous topology flags across the batch.
    for (int32_t b = 0; b < n_seqs; ++b) {
        if (out_tokens[b] == nullptr || max_out_per_seq[b] <= 0 || inps[b].use_ext_clsm) {
            return run_serial_fallback();
        }
        if (b > 0) {
            if (inps[b].no_bridge     != inps[0].no_bridge ||
                inps[b].no_selector   != inps[0].no_selector ||
                inps[b].tail_steps    != inps[0].tail_steps ||
                inps[b].pass1_topk    != inps[0].pass1_topk ||
                inps[b].capture_debug != inps[0].capture_debug) {
                return run_serial_fallback();
            }
        }
    }

    const int64_t H       = model.hparams.n_embd;
    const int32_t n_layer = (int32_t) model.hparams.n_layer;
    const int32_t n_prop  = std::max<int32_t>(1, (int32_t) model.hparams.dflash_block_size - 1);

    const bool model_has_bridge   = (model.hparams.dspine_bridge_hops > 0 && model.dspine.bridge_core_ids != nullptr);
    const bool model_has_tail     = (model.hparams.dspine_tail_steps > 0 && model.dspine.tail_h_norm != nullptr);
    const bool model_has_sel      = (model.dflash_selector_hidden != nullptr &&
                                     model.dflash_selector_prev   != nullptr &&
                                     model.dflash_selector_next   != nullptr);
    const bool model_has_minitail = llama_model_dspine_has_minitail(&model);

    auto & st = dspine_step_state;
    ensure_dspine_env_loaded(st);
    const int64_t t_step0 = st.env_cfg.profile_sel ? ggml_time_us() : 0;

    // Ensure target deferred GDN state is flushed before reading live CLSM KV & recurrent states.
    if (!cparams.ctx_other->flush_pending_gdn_commit(true)) {
        return -1;
    }
    cparams.ctx_other->synchronize();

    const llama_kv_cache         * tgt_kv         = nullptr;
    const llama_memory_recurrent * tgt_recr       = nullptr;
    bool                           has_hybrid_idx = false;
    dspine_resolve_target_memory(cparams.ctx_other->get_memory(), tgt_kv, tgt_recr, has_hybrid_idx);
    const bool uses_gdn = dspine_model_uses_gdn(model);
    if (tgt_kv == nullptr || (uses_gdn && tgt_recr == nullptr) || st.env_cfg.fallback_mode >= 2) {
        return run_serial_fallback();
    }
    if (tgt_kv->is_flash_streaming()) {
        if (!st.flash_stream_warned) {
            LLAMA_LOG_WARN("%s: target KV cache is in flash-streaming mode; skipping live DSpine2 CLSM draft batch\n", __func__);
            st.flash_stream_warned = true;
        }
        for (int32_t b = 0; b < n_seqs; ++b) {
            out_counts[b] = 0;
        }
        return n_seqs;
    }

    if (!dspine_ensure_qsa_rot_tensors(tgt_kv)) {
        return -1;
    }

    const llama_model * model_tgt = llama_get_model(cparams.ctx_other);
    const int32_t gdn_lid_0 = resolve_dspine_gdn_lid0(model.dspine.gdn_target_layers);
    ggml_tensor * s0_all  = (uses_gdn && tgt_recr != nullptr && (size_t) gdn_lid_0 < tgt_recr->s_l.size())      ? tgt_recr->s_l[gdn_lid_0]      : nullptr;
    ggml_tensor * s0_snap = (uses_gdn && tgt_recr != nullptr && (size_t) gdn_lid_0 < tgt_recr->s_snap_l.size()) ? tgt_recr->s_snap_l[gdn_lid_0] : nullptr;
    const int32_t gdn_snap_base = (s0_all != nullptr) ? (int32_t) s0_all->ne[1] : 1;

    // Stage per-sequence metadata & check for mixed s_l / s_snap_l GDN state planes.
    st.batch_seqs.resize((size_t) n_seqs);
    auto clear_batch_seq_ptrs = [&]() {
        for (auto & seq : st.batch_seqs) {
            seq.h_prev     = nullptr;
            seq.aux_prev   = nullptr;
            seq.gdn_bnd_34 = nullptr;
            seq.gdn_bnd_38 = nullptr;
        }
    };
    struct batch_seq_ptr_guard {
        decltype(clear_batch_seq_ptrs) & clear;
        ~batch_seq_ptr_guard() { clear(); }
    } seq_ptr_guard{ clear_batch_seq_ptrs };
    const uint32_t kv_alloc    = tgt_kv->get_kv_alloc_size();
    const uint32_t kv_n_stream = std::max<uint32_t>(1u, tgt_kv->get_n_stream());
    const int64_t  kv_tot_i64  = (int64_t) kv_alloc * (int64_t) kv_n_stream;
    GGML_ASSERT(kv_tot_i64 <= (int64_t) INT32_MAX);

    int32_t max_qsa_n_kv = 0;
    bool any_gdn = false;
    bool all_gdn = true;
    bool any_gdn_snap = false;
    bool any_gdn_main = false;

    for (int32_t b = 0; b < n_seqs; ++b) {
        const auto & src = inps[b];
        auto & dst       = st.batch_seqs[b];
        dst.valid_prev   = src.valid_prev;
        dst.anc_tok      = src.anc_tok;
        dst.anc_pos      = src.anc_pos;
        dst.seq_id       = src.seq_id;
        dst.h_prev       = src.valid_prev ? src.h_prev   : nullptr;
        dst.aux_prev     = src.valid_prev ? src.aux_prev : nullptr;
        dst.gdn_bnd_34   = src.gdn_bnd_34;
        dst.gdn_bnd_38   = src.gdn_bnd_38;
        for (int t = 0; t < 3; ++t) {
            dst.gdn_bnd_valid[t] = src.gdn_bnd_valid[t];
        }

        const uint32_t seq_stream = tgt_kv->get_seq_stream(src.seq_id);
        GGML_ASSERT(seq_stream < kv_n_stream);
        dst.kv_stream_off = (int32_t) ((int64_t) seq_stream * (int64_t) kv_alloc);

        bool have_explicit_qsa = (src.qsa_n_kv >= 0);
        for (int li = 0; have_explicit_qsa && li < n_layer; ++li) {
            if (src.qsa_n_kv > 0 && src.qsa_sel_slots[li] == nullptr) {
                have_explicit_qsa = false;
            }
        }
        if (have_explicit_qsa) {
            dst.qsa_n_kv = src.qsa_n_kv;
            for (int li = 0; li < n_layer; ++li) {
                if (dst.qsa_n_kv > 0) {
                    dst.qsa_sel_slots[li].assign(src.qsa_sel_slots[li], src.qsa_sel_slots[li] + dst.qsa_n_kv);
                    for (int32_t & c_idx : dst.qsa_sel_slots[li]) {
                        GGML_ASSERT(c_idx >= 0 && (uint32_t) c_idx < kv_alloc);
                        c_idx += dst.kv_stream_off;
                    }
                } else {
                    dst.qsa_sel_slots[li].clear();
                }
            }
        } else {
            std::vector<int32_t> cells;
            tgt_kv->get_seq_cells(src.seq_id, cells);
            const int32_t k_sel = st.env_cfg.k_sel_ovr > 0
                    ? st.env_cfg.k_sel_ovr
                    : (int32_t) model.hparams.dspine_k_sel;
            const int32_t w_loc = llama_dspine_env_config::resolve_fallback_w_loc(
                    k_sel,
                    (int32_t) model.hparams.dspine_w_loc,
                    st.env_cfg.fallback_wloc,
                    has_hybrid_idx);
            llama_dspine_env_config::select_fallback_kv_cells(
                    cells, k_sel, w_loc, st.env_cfg.fallback_mode);
            for (int32_t & c_idx : cells) {
                GGML_ASSERT(c_idx >= 0 && (uint32_t) c_idx < kv_alloc);
                c_idx += dst.kv_stream_off;
            }
            dst.qsa_n_kv = (int32_t) cells.size();
            for (int li = 0; li < n_layer; ++li) {
                dst.qsa_sel_slots[li] = cells;
            }
        }
        max_qsa_n_kv = std::max(max_qsa_n_kv, dst.qsa_n_kv);

        if (uses_gdn && tgt_recr != nullptr) {
            dst.gdn_cell      = tgt_recr->find_seq_cell(src.seq_id);
            dst.has_gdn_state = (dst.gdn_cell >= 0 && src.valid_prev);
            if (dst.has_gdn_state) {
                any_gdn = true;
                const bool is_snap = (s0_snap != nullptr && dst.gdn_cell >= gdn_snap_base);
                if (is_snap) any_gdn_snap = true;
                else         any_gdn_main = true;
            } else {
                all_gdn = false;
            }
        } else {
            dst.gdn_cell      = -1;
            dst.has_gdn_state = false;
            all_gdn           = false;
        }
    }

    if (any_gdn_snap && any_gdn_main) {
        // Mixed FP32 main GDN state + FP16 rollback snapshot planes in one batch: fall back safely to serial.
        return run_serial_fallback();
    }

    st.active        = true;
    st.n_seq         = n_seqs;
    st.valid_prev    = any_gdn && all_gdn; // encodes all_gdn_graph for batched cache reuse
    st.no_bridge     = !model_has_bridge || inps[0].no_bridge || st.env_cfg.no_bridge_ovr;
    st.use_ext_clsm  = false;
    st.capture_debug = inps[0].capture_debug;

    const int32_t ts_base = inps[0].tail_steps >= 0 ? inps[0].tail_steps : (model_has_tail ? n_prop : 0);
    const int32_t ts      = st.env_cfg.tail_steps_ovr >= 0 ? st.env_cfg.tail_steps_ovr : ts_base;
    st.tail_steps         = model_has_tail ? std::clamp<int32_t>(ts, 0, n_prop) : 0;
    const bool bypass_rerank = inps[0].no_selector || st.env_cfg.no_selector_ovr;
    st.use_selector       = (st.tail_steps == 0) && model_has_sel && !bypass_rerank;
    st.use_minitail       = (st.tail_steps == 0) && model_has_minitail && !bypass_rerank && !st.env_cfg.no_minitail_ovr;
    const int32_t meta_sel_topk = st.use_minitail
            ? (model.hparams.dspine_minitail_top_k > 0
                    ? (int32_t) model.hparams.dspine_minitail_top_k
                    : (model.hparams.dflash_selector_top_k > 0 ? (int32_t) model.hparams.dflash_selector_top_k : 32))
            : (model.hparams.dflash_selector_top_k > 0 ? (int32_t) model.hparams.dflash_selector_top_k : 16);
    st.sel_topk = st.env_cfg.sel_topk_ovr > 0 ? st.env_cfg.sel_topk_ovr : meta_sel_topk;

    const int32_t k_meta    = (int32_t) model.hparams.dspine_pass1_topk_cand;
    const int32_t k_default = inps[0].pass1_topk > 0 ? inps[0].pass1_topk
            : (inps[0].capture_debug ? k_meta : std::min<int32_t>(k_meta, 256));
    st.pass1_topk = st.env_cfg.topk_cand_ovr > 0 ? st.env_cfg.topk_cand_ovr : k_default;

    const int32_t default_fa_mode = cparams.flash_attn ? 2 : 0;
    const int32_t raw_fa_mode     = st.env_cfg.qsa_fa_ovr >= 0 ? st.env_cfg.qsa_fa_ovr : default_fa_mode;
    st.qsa_fa_mode = std::clamp<int32_t>(raw_fa_mode, 0, 2);

    // Host anchor embedding path when bridge & tail are disabled and tok_embd is host-readable.
    st.use_host_embd = false;
    bool all_tok_valid_host = (st.no_bridge && st.tail_steps == 0 &&
            model_tgt != nullptr && dspine_host_table_readable(model_tgt->tok_embd) &&
            model_tgt->tok_embd->ne[0] == H);
    for (int32_t b = 0; all_tok_valid_host && b < n_seqs; ++b) {
        if (inps[b].anc_tok < 0 || inps[b].anc_tok >= model_tgt->tok_embd->ne[1]) {
            all_tok_valid_host = false;
        }
    }
    if (all_tok_valid_host) {
        st.use_host_embd = true;
        st.batch_anc_embd_host.resize((size_t) n_seqs * (size_t) H);
        st.batch_anc_rms_host.resize((size_t) n_seqs);
        std::vector<float> scratch((size_t) H);
        for (int32_t b = 0; b < n_seqs; ++b) {
            float * dst_row = st.batch_anc_embd_host.data() + (size_t) b * (size_t) H;
            const float * row_ptr = dspine_dequant_row(model_tgt->tok_embd, (int32_t) inps[b].anc_tok, scratch);
            std::memcpy(dst_row, row_ptr, (size_t) H * sizeof(float));
            double ss = 0.0;
            for (int64_t i = 0; i < H; ++i) {
                ss += (double) dst_row[i] * (double) dst_row[i];
            }
            const float mean_sq = std::clamp<float>((float) (ss / (double) H), 1.0e-6f, 1.0e30f);
            st.batch_anc_rms_host[b] = std::sqrt(mean_sq);
        }
    } else if (model_tgt != nullptr) {
        dspine_ensure_tok_embd_dev(model_tgt);
        if (!st.no_bridge) {
            dspine_ensure_core_cache(model_tgt);
        }
    }

    // Ensure softmax(layer_fusion_weights) host table is loaded once.
    if (!st.layer_fusion_probs_loaded && model.dspine.layer_fusion_weights != nullptr &&
        model.dspine.layer_fusion_weights->type == GGML_TYPE_F32 &&
        model.dspine.layer_fusion_weights->ne[0] == 6 &&
        model.dspine.layer_fusion_weights->ne[1] == n_layer) {
        std::vector<float> w_raw((size_t) (6 * n_layer));
        if (dspine_host_table_readable(model.dspine.layer_fusion_weights)) {
            std::memcpy(w_raw.data(), model.dspine.layer_fusion_weights->data, w_raw.size() * sizeof(float));
        } else {
            ggml_backend_tensor_get(model.dspine.layer_fusion_weights, w_raw.data(), 0, w_raw.size() * sizeof(float));
        }
        st.layer_fusion_probs_host.resize(w_raw.size());
        for (int32_t li = 0; li < n_layer; ++li) {
            const float * src = w_raw.data() + (size_t) li * 6;
            float *       dst = st.layer_fusion_probs_host.data() + (size_t) li * 6;
            float mx = src[0];
            for (int k = 1; k < 6; ++k) mx = std::max(mx, src[k]);
            float sum = 0.0f;
            for (int k = 0; k < 6; ++k) {
                dst[k] = std::exp(src[k] - mx);
                sum += dst[k];
            }
            const float inv = (sum > 0.0f) ? (1.0f / sum) : (1.0f / 6.0f);
            for (int k = 0; k < 6; ++k) dst[k] *= inv;
        }
        st.layer_fusion_probs_loaded = true;
    }

    st.qsa_rot_k_n     = tgt_kv->get_attn_rot_k_n();
    st.qsa_rot_v_n     = tgt_kv->get_attn_rot_v_n();
    st.tgt_kv_gen      = tgt_kv->get_storage_gen();
    st.tgt_recr_gen    = tgt_recr ? tgt_recr->buffer_generation() : 0;
    st.tgt_kv_alloc    = kv_alloc;
    st.tgt_kv_n_stream = kv_n_stream;
    st.n_prop_active   = n_prop;
    st.qsa_n_kv        = max_qsa_n_kv;
    st.has_gdn_state   = any_gdn;
    st.gdn_from_snap   = any_gdn_snap;

    auto bucket_qsa_n_kv = [&](int32_t n_kv) -> int32_t {
        if (n_kv <= 0 || !st.env_cfg.qsa_bucket) {
            return n_kv;
        }
        static constexpr int32_t k_buckets[] = { 57, 121, 249, 505, 1017, 2048, 4096, 8192, 16384 };
        for (int32_t bk : k_buckets) {
            if (n_kv <= bk) {
                return bk;
            }
        }
        return n_kv;
    };
    st.qsa_n_kv_cap = bucket_qsa_n_kv(max_qsa_n_kv);

    sched_reserve();

    llama_token  dummy_tok     = inps[0].anc_tok;
    llama_pos    dummy_pos     = inps[0].anc_pos;
    int32_t      dummy_nseq    = 1;
    llama_seq_id dummy_sid     = inps[0].seq_id;
    llama_seq_id * dummy_sid_p = &dummy_sid;
    int8_t       dummy_out     = 0;

    llama_ubatch ubatch = {};
    ubatch.b_equal_seqs = false;
    ubatch.n_tokens     = 1;
    ubatch.n_seq_tokens = 1;
    ubatch.n_seqs       = 1;
    ubatch.n_seqs_unq   = 1;
    ubatch.token        = &dummy_tok;
    ubatch.pos          = &dummy_pos;
    ubatch.n_seq_id     = &dummy_nseq;
    ubatch.seq_id       = &dummy_sid_p;
    ubatch.seq_id_unq   = &dummy_sid;
    ubatch.output       = &dummy_out;

    ggml_status status = GGML_STATUS_SUCCESS;
    llm_graph_result * res = process_ubatch(ubatch, LLM_GRAPH_TYPE_DECODER, nullptr, status);
    st.active = false;
    st.n_seq  = 1;
    clear_batch_seq_ptrs();

    const bool have_markov_out   = (res != nullptr &&
                                    res->get_dspine_sel_cand()  != nullptr &&
                                    res->get_dspine_sel_unary() != nullptr &&
                                    res->get_dspine_sel_gate()  != nullptr);
    const bool have_minitail_out = (res != nullptr &&
                                    st.use_minitail &&
                                    res->get_dspine_sel_cand()  != nullptr &&
                                    res->get_dspine_sel_unary() != nullptr &&
                                    res->get_dspine_h_raw()     != nullptr);
    const bool have_tail_out     = (res != nullptr && !res->get_dspine_tail_tokens().empty());
    const bool have_tok_out      = (res != nullptr && res->get_dspine_tokens() != nullptr);
    if (res == nullptr || status != GGML_STATUS_SUCCESS ||
        (!have_markov_out && !have_minitail_out && !have_tail_out && !have_tok_out)) {
        LLAMA_LOG_ERROR("%s: batched DSpine2 graph compute failed (n_seqs=%d, status=%d)\n",
                __func__, n_seqs, (int) status);
        return -1;
    }

    synchronize();

    // Resolve host shortlist pointer once.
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

    const int64_t M = (int64_t) n_prop * (int64_t) n_seqs;
    std::vector<float> tmp_probs((size_t) n_prop, 1.0f);

    if (have_minitail_out) {
        ggml_tensor * t_cand  = res->get_dspine_sel_cand();
        ggml_tensor * t_unary = res->get_dspine_sel_unary();
        ggml_tensor * t_h_raw = res->get_dspine_h_raw();
        ggml_tensor * t_gate  = have_markov_out ? res->get_dspine_sel_gate() : nullptr;
        const int32_t top_k = (int32_t) t_cand->ne[0];
        const int32_t rank  = (t_gate != nullptr) ? (int32_t) t_gate->ne[0] : 0;

        st.sel_cand .resize((size_t) top_k * (size_t) M);
        st.sel_unary.resize((size_t) top_k * (size_t) M);
        st.mt_h_raw .resize((size_t) H     * (size_t) M);
        ggml_backend_tensor_get(t_cand,  st.sel_cand .data(), 0, st.sel_cand .size() * sizeof(int32_t));
        ggml_backend_tensor_get(t_unary, st.sel_unary.data(), 0, st.sel_unary.size() * sizeof(float));
        ggml_backend_tensor_get(t_h_raw, st.mt_h_raw .data(), 0, st.mt_h_raw .size() * sizeof(float));
        if (t_gate != nullptr) {
            st.sel_gate.resize((size_t) rank * (size_t) M);
            ggml_backend_tensor_get(t_gate, st.sel_gate.data(), 0, st.sel_gate.size() * sizeof(float));
        }

        const int64_t t_mt0 = ggml_time_us();
        for (int32_t b = 0; b < n_seqs; ++b) {
            const int32_t n_copy = std::min<int32_t>(n_prop, max_out_per_seq[b]);
            float * p_dst = (out_probs != nullptr && out_probs[b] != nullptr) ? out_probs[b] : tmp_probs.data();
            const int32_t * cand_b  = st.sel_cand .data() + (size_t) b * (size_t) (n_prop * top_k);
            const float   * unary_b = st.sel_unary.data() + (size_t) b * (size_t) (n_prop * top_k);
            const float   * h_raw_b = st.mt_h_raw .data() + (size_t) b * (size_t) (n_prop * H);
            const float   * gate_b  = (t_gate != nullptr) ? (st.sel_gate.data() + (size_t) b * (size_t) (n_prop * rank)) : nullptr;
            const float   * emb_b   = st.use_host_embd ? (st.batch_anc_embd_host.data() + (size_t) b * (size_t) H) : nullptr;
            if (!dspine_run_minitail_walk(model, model_tgt, st, cparams.n_threads, n_prop, n_copy, top_k, rank,
                    sl_ptr, n_sl, (int32_t) inps[b].anc_tok, out_tokens[b], p_dst,
                    cand_b, unary_b, h_raw_b, gate_b, emb_b)) {
                LLAMA_LOG_ERROR("%s: batched MiniTail-GRU walk failed for seq idx %d\n", __func__, b);
                return -1;
            }
            out_counts[b] = n_copy;
        }
        const int64_t mt_dt = ggml_time_us() - t_mt0;
        st.mt_walk_calls += 1;
        st.mt_walk_us    += mt_dt;
        if (st.env_cfg.profile_sel) {
            const int64_t step_dt = ggml_time_us() - t_step0;
            st.step_calls += 1;
            st.step_us    += step_dt;
            if (st.step_calls <= 5 || (st.step_calls % 20) == 0) {
                const int n_splits = sched ? ggml_backend_sched_get_n_splits(sched.get()) : -1;
                LLAMA_LOG_INFO("%s: [batch-minitail] n_seq=%d call=%" PRId64 " t_dft=%.2f ms (avg=%.2f ms) mt=%.3f ms splits=%d reused=%d/%" PRId64 " qsa_kv=%d/%d\n",
                        __func__, n_seqs, st.step_calls,
                        (double) step_dt / 1000.0, (double) st.step_us / (1000.0 * (double) st.step_calls),
                        (double) mt_dt / 1000.0, n_splits, n_reused, st.step_calls, st.qsa_n_kv, st.qsa_n_kv_cap);
            }
        }
    } else if (have_markov_out) {
        ggml_tensor * t_cand  = res->get_dspine_sel_cand();
        ggml_tensor * t_unary = res->get_dspine_sel_unary();
        ggml_tensor * t_gate  = res->get_dspine_sel_gate();
        const int32_t top_k = (int32_t) t_cand->ne[0];
        const int32_t rank  = (int32_t) t_gate->ne[0];

        st.sel_cand .resize((size_t) top_k * (size_t) M);
        st.sel_unary.resize((size_t) top_k * (size_t) M);
        st.sel_gate .resize((size_t) rank  * (size_t) M);
        ggml_backend_tensor_get(t_cand,  st.sel_cand .data(), 0, st.sel_cand .size() * sizeof(int32_t));
        ggml_backend_tensor_get(t_unary, st.sel_unary.data(), 0, st.sel_unary.size() * sizeof(float));
        ggml_backend_tensor_get(t_gate,  st.sel_gate .data(), 0, st.sel_gate .size() * sizeof(float));

        const int64_t t_sel0 = ggml_time_us();
        for (int32_t b = 0; b < n_seqs; ++b) {
            const int32_t n_copy = std::min<int32_t>(n_prop, max_out_per_seq[b]);
            float * p_dst = (out_probs != nullptr && out_probs[b] != nullptr) ? out_probs[b] : tmp_probs.data();
            const int32_t * cand_b  = st.sel_cand .data() + (size_t) b * (size_t) (n_prop * top_k);
            const float   * unary_b = st.sel_unary.data() + (size_t) b * (size_t) (n_prop * top_k);
            const float   * gate_b  = st.sel_gate .data() + (size_t) b * (size_t) (n_prop * rank);
            if (!dspine_run_selector_walk(model, st, n_prop, n_copy, top_k, rank,
                    sl_ptr, n_sl, (int32_t) inps[b].anc_tok, out_tokens[b], p_dst,
                    cand_b, unary_b, gate_b)) {
                LLAMA_LOG_ERROR("%s: batched host Markov selector walk failed for seq idx %d\n", __func__, b);
                return -1;
            }
            out_counts[b] = n_copy;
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
                LLAMA_LOG_INFO("%s: [batch-sel-walk] n_seq=%d call=%" PRId64 " t_dft=%.2f ms (avg=%.2f ms) sel=%.3f ms splits=%d reused=%d/%" PRId64 " qsa_kv=%d/%d (top_k=%d, rank=%d)\n",
                        __func__, n_seqs, st.step_calls,
                        (double) step_dt / 1000.0, (double) st.step_us / (1000.0 * (double) st.step_calls),
                        (double) sel_dt / 1000.0, n_splits, n_reused, st.step_calls, st.qsa_n_kv, st.qsa_n_kv_cap,
                        top_k, rank);
            }
        }
    } else if (have_tail_out) {
        const auto & tail_ts = res->get_dspine_tail_tokens();
        const int32_t n_tail = (int32_t) tail_ts.size();
        std::vector<int32_t> tail_buf((size_t) n_tail * (size_t) n_seqs);
        for (int32_t s = 0; s < n_tail; ++s) {
            ggml_backend_tensor_get(tail_ts[s], tail_buf.data() + (size_t) s * (size_t) n_seqs,
                    0, (size_t) n_seqs * sizeof(int32_t));
        }
        std::vector<int32_t> p1_buf;
        if (n_tail < n_prop && res->get_dspine_tokens() != nullptr) {
            p1_buf.resize((size_t) M);
            ggml_backend_tensor_get(res->get_dspine_tokens(), p1_buf.data(), 0, (size_t) M * sizeof(int32_t));
        }
        if (n_tail < n_prop && p1_buf.size() < (size_t) M) {
            LLAMA_LOG_ERROR("%s: batched tail output incomplete (n_tail=%d < n_prop=%d) without Pass-1 fallback buffer\n",
                    __func__, n_tail, n_prop);
            return -1;
        }
        for (int32_t b = 0; b < n_seqs; ++b) {
            const int32_t n_copy = std::min<int32_t>(n_prop, max_out_per_seq[b]);
            for (int32_t s = 0; s < n_copy; ++s) {
                out_tokens[b][s] = (s < n_tail) ? tail_buf[(size_t) s * (size_t) n_seqs + b]
                                                : p1_buf[(size_t) b * (size_t) n_prop + s];
            }
            out_counts[b] = n_copy;
            if (out_probs != nullptr && out_probs[b] != nullptr) {
                for (int32_t s = 0; s < n_copy; ++s) {
                    out_probs[b][s] = 1.0f;
                }
            }
        }
        if (st.env_cfg.profile_sel) {
            const int64_t step_dt = ggml_time_us() - t_step0;
            st.step_calls += 1;
            st.step_us    += step_dt;
            if (st.step_calls <= 5 || (st.step_calls % 20) == 0) {
                const int n_splits = sched ? ggml_backend_sched_get_n_splits(sched.get()) : -1;
                LLAMA_LOG_INFO("%s: [batch-tail] n_seq=%d call=%" PRId64 " t_dft=%.2f ms (avg=%.2f ms) splits=%d reused=%d/%" PRId64 " qsa_kv=%d/%d tail=%d\n",
                        __func__, n_seqs, st.step_calls,
                        (double) step_dt / 1000.0, (double) st.step_us / (1000.0 * (double) st.step_calls),
                        n_splits, n_reused, st.step_calls, st.qsa_n_kv, st.qsa_n_kv_cap, n_tail);
            }
        }
    } else {
        st.out_tokens.resize((size_t) M);
        ggml_backend_tensor_get(res->get_dspine_tokens(), st.out_tokens.data(), 0, (size_t) M * sizeof(int32_t));
        const bool host_map_sl = (st.tail_steps == 0 && model.dspine.shortlist_ids != nullptr &&
                                  dspine_host_table_readable(model.dspine.shortlist_ids));
        for (int32_t b = 0; b < n_seqs; ++b) {
            const int32_t n_copy = std::min<int32_t>(n_prop, max_out_per_seq[b]);
            for (int32_t s = 0; s < n_copy; ++s) {
                int32_t tok = st.out_tokens[(size_t) b * (size_t) n_prop + s];
                if (host_map_sl) {
                    if (tok < 0 || tok >= n_sl) {
                        LLAMA_LOG_ERROR("%s: batched shortlist argmax local index %d out of range [0, %" PRId64 ")\n",
                                __func__, tok, n_sl);
                        return -1;
                    }
                    tok = sl_ptr[tok];
                }
                out_tokens[b][s] = tok;
            }
            out_counts[b] = n_copy;
            if (out_probs != nullptr && out_probs[b] != nullptr) {
                for (int32_t s = 0; s < n_copy; ++s) {
                    out_probs[b][s] = 1.0f;
                }
            }
        }
        if (st.env_cfg.profile_sel) {
            const int64_t step_dt = ggml_time_us() - t_step0;
            st.step_calls += 1;
            st.step_us    += step_dt;
            if (st.step_calls <= 5 || (st.step_calls % 20) == 0) {
                const int n_splits = sched ? ggml_backend_sched_get_n_splits(sched.get()) : -1;
                LLAMA_LOG_INFO("%s: [batch-step] n_seq=%d call=%" PRId64 " t_dft=%.2f ms (avg=%.2f ms) splits=%d reused=%d/%" PRId64 " qsa_kv=%d/%d\n",
                        __func__, n_seqs, st.step_calls,
                        (double) step_dt / 1000.0, (double) st.step_us / (1000.0 * (double) st.step_calls),
                        n_splits, n_reused, st.step_calls, st.qsa_n_kv, st.qsa_n_kv_cap);
            }
        }
    }

    if (inps[0].capture_debug) {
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

    return n_seqs;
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

    // Pre-stage QSA Hadamard rotation matrices if target uses quantized KV with attn_rot enabled
    // (0 bytes when disabled).
    {
        const llama_kv_cache         * tgt_kv = nullptr;
        const llama_memory_recurrent * tgt_recr_unused = nullptr;
        bool has_hyb_unused = false;
        dspine_resolve_target_memory(cp.ctx_other->get_memory(), tgt_kv, tgt_recr_unused, has_hyb_unused);
        if (tgt_kv != nullptr) {
            ctx_dft->dspine_ensure_qsa_rot_tensors(tgt_kv);
        }
    }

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

int32_t llama_dspine_draft_batch(
        struct llama_context          * ctx_dft,
        int32_t                         n_seqs,
        const llama_dspine_step_input * inps,
        llama_token                  ** out_tokens,
        const int32_t                 * max_out_per_seq,
        int32_t                       * out_counts,
        float                        ** out_probs) {
    if (ctx_dft == nullptr) {
        return -1;
    }
    return ctx_dft->dspine_draft_batch(n_seqs, inps, out_tokens, max_out_per_seq, out_counts, out_probs);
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
