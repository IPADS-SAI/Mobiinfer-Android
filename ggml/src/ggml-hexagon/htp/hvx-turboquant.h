#ifndef HVX_TURBOQUANT_H
#define HVX_TURBOQUANT_H

// Pure Hexagon HVX TurboQuant KV-Cache Quantization & Dequantization Kernels
//
// Implements Hadamard-rotated Gaussian Lloyd-Max scalar quantization (TurboQuant-4bit,
// TurboQuant-3bit MSE) and unbiased QJL 1-bit residual inner-product compression
// (TurboQuant-3bit + QJL = 2-bit MSE + 1-bit QJL, and composable 3-bit MSE + 1-bit QJL),
// targeting Snapdragon Hexagon HVX v73..v85 with ZERO per-32-block scale overhead and
// ZERO scalar VTCM loads (100% HVX vector loads + vdelta scale splat / vextract).
//
// Payload-first HVX-native memory layouts:
//   - TQ4_0 / TQ3_0: n must be a multiple of 128 (e.g. d=128, 256, 384, 512).
//   - TQ3_QJL / TQ4_QJL quantizers: n must be a power of 2 >= 128 (e.g. d=128, 256, 512)
//     because residual projection applies an in-place n-point FWHT (hvx_fwht_blocks_f32_inplace).
//
// 1. TurboQuant-4bit (TQ4_0): n/2 + 2 bytes (66 B @ d=128 = 4.125 b/v; 130 B @ d=256 = 4.0625 b/v)
//      [0 .. n/2-1]     : packed 4-bit sign-magnitude Lloyd-Max codes (code = (sign<<3) | mag)
//                         For each 128-element chunk (64 B), byte j (0..63) packs:
//                           low nibble  [3:0] = code[j]
//                           high nibble [7:4] = code[j + 64]
//                         so Q6_W_vshuff_VVR(hi, lo, -1) + Q6_Wh_vlut16_VbVhR emits sequential
//                         IEEE FP16 centroids [0..63] and [64..127] directly in one LUT pass.
//      [n/2 .. n/2+1]   : ggml_fp16_t sigma = ||y||_2 / sqrt(n)
//                         (d=128 fits in ONE 128B HVX load; d=256 payload is 128B-aligned!)
//
// 2. TurboQuant-3bit MSE (TQ3_0): 3*n/8 + 2 bytes (50 B @ d=128 = 3.125 b/v; 98 B @ d=256 = 3.0625 b/v)
//      [0 .. n/4-1]         : lo2 plane (2-bit magnitude mag in 0..3), 32 B per 128-elem chunk:
//                               byte k (0..31) = mag[k] | (mag[k+64]<<2) | (mag[k+32]<<4) | (mag[k+96]<<6)
//      [n/4 .. 3*n/8-1]     : hi1 plane (1-bit sign in vlut16 interleaved order), 16 B per 128-elem chunk:
//                               bit (i&7) of byte (i>>3) = sign for idx[i], where
//                               idx[2*j] = elem j, idx[2*j+1] = elem j+64 (j=0..63).
//      [3*n/8 .. 3*n/8+1]   : ggml_fp16_t sigma = ||y||_2 / sqrt(n)
//                             (BOTH d=128 [50 B] and d=256 [98 B] fit in ONE 128B HVX load!)
//
// 3. TurboQuant-3bit + QJL (TQ3_QJL, exact TurboQuant_prod 3-bit): 3*n/8 + 4 bytes
//    (52 B @ d=128 = 3.25 b/v; 100 B @ d=256 = 3.125 b/v)
//      [0 .. n/4-1]         : mse2 plane (2-bit Lloyd-Max code = (sign<<1) | mag in 0..3), same layout as lo2
//      [n/4 .. 3*n/8-1]     : qjl1 plane (1-bit QJL signs of H_n D_qjl r in sequential order):
//                               bit (j&7) of byte (j>>3) = 1 iff u[j] >= 0, else 0.
//      [3*n/8 .. 3*n/8+1]   : ggml_fp16_t sigma    = ||y||_2 / sqrt(n)
//      [3*n/8+2 .. 3*n/8+3] : ggml_fp16_t gamma_pi = sqrt(pi/2) * ||r||_2 / sqrt(n)
//                             (BOTH d=128 [52 B] and d=256 [100 B] fit in ONE 128B HVX load!)
//
// 4. TurboQuant-4bit + QJL (TQ4_QJL, 3-bit MSE + 1-bit QJL): n/2 + 4 bytes
//    (68 B @ d=128 = 4.25 b/v; 132 B @ d=256 = 4.125 b/v)
//      [0 .. n/4-1]         : lo2 plane
//      [n/4 .. 3*n/8-1]     : hi1 plane
//      [3*n/8 .. n/2-1]     : qjl1 plane
//      [n/2 .. n/2+3]       : { ggml_fp16_t sigma, ggml_fp16_t gamma_pi }
//
// All top-level entrypoints are static __attribute__((noinline, unused)) to guarantee
// 0 HVX register/predicate spills when called from FlashAttention (flash-attn-ops.c).
//
// Read precondition for dequant/dot helpers: caller provides >= 128 readable bytes past the
// last loaded vector start (satisfied by all 128B-padded VTCM rows and KV buffers); all
// writes are strictly exact-length via aligned vector stores or hvx_vec_store_u.

#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "hvx-base.h"
#include "hvx-hadamard.h"
#include "hvx-reduce.h"
#include "hvx-utils.h"

#ifndef GGML_COMMON_DECL_C
#define GGML_COMMON_DECL_C
#endif
#include "ggml-common.h"
#include "ggml-impl.h"

#define HVX_TQ4_ROW_BYTES(n)      (((uint32_t) (n) >> 1) + 2u)
#define HVX_TQ3_ROW_BYTES(n)      ((3u * (uint32_t) (n) >> 3) + 2u)
#define HVX_TQ3_QJL_ROW_BYTES(n)  ((3u * (uint32_t) (n) >> 3) + 4u)
#define HVX_TQ4_QJL_ROW_BYTES(n)  (((uint32_t) (n) >> 1) + 4u)

#define HVX_TQ_SQRT_PI_OVER_2     1.2533141373155001f

// ============================================================================
// Optimal N(0,1) Lloyd-Max FP16 codebooks for Q6_Wh_vlut16_VbVhR (even halfwords)
// ============================================================================

static const uint16_t hvx_tq4_lloyd_fp16_lut[64] __attribute__((aligned(128))) = {
    0x301du, 0u, 0x3638u, 0u, 0x3943u, 0u, 0x3b8cu, 0u,
    0x3d08u, 0u, 0x3e7au, 0u, 0x4024u, 0u, 0x4178u, 0u,
    0xb01du, 0u, 0xb638u, 0u, 0xb943u, 0u, 0xbb8cu, 0u,
    0xbd08u, 0u, 0xbe7au, 0u, 0xc024u, 0u, 0xc178u, 0u,
    0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
    0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
};

static const uint16_t hvx_tq3_lloyd_fp16_lut[64] __attribute__((aligned(128))) = {
    0x33d8u, 0u, 0x3a0du, 0u, 0x3d60u, 0u, 0x404eu, 0u,
    0xb3d8u, 0u, 0xba0du, 0u, 0xbd60u, 0u, 0xc04eu, 0u,
    0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
    0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
    0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
};

static const uint16_t hvx_tq2_lloyd_fp16_lut[64] __attribute__((aligned(128))) = {
    0x373fu, 0u, 0x3e0bu, 0u, 0xb73fu, 0u, 0xbe0bu, 0u,
    0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
    0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
    0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
    0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
};

// ============================================================================
// Verified vdelta control tables & bit-masks (0 scalar VTCM loads!)
// ============================================================================

// Broadcast halfword 0 (bytes 0..1) across all 64 halfwords
static const uint8_t hvx_tq_ctrl_splat_h0[128] __attribute__((aligned(128))) = {
    0x00, 0x00, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x10, 0x10, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x20, 0x20, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x10, 0x10, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x40, 0x40, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x10, 0x10, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x20, 0x20, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x10, 0x10, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
};

// Broadcast halfword 24 (bytes 48..49) across all 64 halfwords (TQ3/TQ3_QJL d=128)
static const uint8_t hvx_tq_ctrl_splat_h24[128] __attribute__((aligned(128))) = {
    0x10, 0x10, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x20, 0x20, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x10, 0x10, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x00, 0x00, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x10, 0x10, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x20, 0x20, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x10, 0x10, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x40, 0x40, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
};

// Broadcast halfword 32 (bytes 64..65) across all 64 halfwords (TQ4 d=128)
static const uint8_t hvx_tq_ctrl_splat_h32[128] __attribute__((aligned(128))) = {
    0x40, 0x40, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x10, 0x10, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x20, 0x20, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x10, 0x10, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x00, 0x00, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x10, 0x10, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x20, 0x20, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x10, 0x10, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
};

// Broadcast halfword 48 (bytes 96..97) across all 64 halfwords (TQ3/TQ3_QJL d=256)
static const uint8_t hvx_tq_ctrl_splat_h48[128] __attribute__((aligned(128))) = {
    0x20, 0x20, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x10, 0x10, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x40, 0x40, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x10, 0x10, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x20, 0x20, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x10, 0x10, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x00, 0x00, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x10, 0x10, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
};

// Replicate bytes [0..15] 8x each -> dst[8*m + r] = src[m] (m=0..15, r=0..7)
static const uint8_t hvx_tq_ctrl_rep8[128] __attribute__((aligned(128))) = {
    0x00, 0x01, 0x02, 0x01, 0x04, 0x01, 0x02, 0x01, 0x01, 0x08, 0x01, 0x02, 0x01, 0x04, 0x01, 0x02,
    0x02, 0x01, 0x10, 0x11, 0x02, 0x01, 0x04, 0x01, 0x01, 0x02, 0x01, 0x08, 0x01, 0x02, 0x01, 0x04,
    0x04, 0x01, 0x02, 0x01, 0x20, 0x21, 0x22, 0x21, 0x01, 0x04, 0x01, 0x02, 0x01, 0x08, 0x01, 0x02,
    0x02, 0x01, 0x04, 0x01, 0x02, 0x01, 0x10, 0x11, 0x01, 0x02, 0x01, 0x04, 0x01, 0x02, 0x01, 0x08,
    0x08, 0x01, 0x02, 0x01, 0x04, 0x01, 0x02, 0x01, 0x41, 0x40, 0x41, 0x42, 0x41, 0x44, 0x41, 0x42,
    0x02, 0x01, 0x08, 0x01, 0x02, 0x01, 0x04, 0x01, 0x01, 0x02, 0x11, 0x10, 0x01, 0x02, 0x01, 0x04,
    0x04, 0x01, 0x02, 0x01, 0x08, 0x01, 0x02, 0x01, 0x01, 0x04, 0x01, 0x02, 0x21, 0x20, 0x21, 0x22,
    0x02, 0x01, 0x04, 0x01, 0x02, 0x01, 0x08, 0x01, 0x01, 0x02, 0x01, 0x04, 0x01, 0x02, 0x11, 0x10,
};

// Replicate bytes [0..7] 16x each -> dst[16*m + r] = src[m] (m=0..7, r=0..15)
static const uint8_t hvx_tq_ctrl_rep16[128] __attribute__((aligned(128))) = {
    0x00, 0x01, 0x02, 0x01, 0x04, 0x01, 0x02, 0x01, 0x08, 0x01, 0x02, 0x01, 0x04, 0x01, 0x02, 0x01,
    0x01, 0x10, 0x01, 0x02, 0x01, 0x04, 0x01, 0x02, 0x01, 0x08, 0x01, 0x02, 0x01, 0x04, 0x01, 0x02,
    0x02, 0x01, 0x20, 0x21, 0x02, 0x01, 0x04, 0x01, 0x02, 0x01, 0x08, 0x01, 0x02, 0x01, 0x04, 0x01,
    0x01, 0x02, 0x01, 0x10, 0x01, 0x02, 0x01, 0x04, 0x01, 0x02, 0x01, 0x08, 0x01, 0x02, 0x01, 0x04,
    0x04, 0x01, 0x02, 0x01, 0x40, 0x41, 0x42, 0x41, 0x04, 0x01, 0x02, 0x01, 0x08, 0x01, 0x02, 0x01,
    0x01, 0x04, 0x01, 0x02, 0x01, 0x10, 0x01, 0x02, 0x01, 0x04, 0x01, 0x02, 0x01, 0x08, 0x01, 0x02,
    0x02, 0x01, 0x04, 0x01, 0x02, 0x01, 0x20, 0x21, 0x02, 0x01, 0x04, 0x01, 0x02, 0x01, 0x08, 0x01,
    0x01, 0x02, 0x01, 0x04, 0x01, 0x02, 0x01, 0x10, 0x01, 0x02, 0x01, 0x04, 0x01, 0x02, 0x01, 0x08,
};

// Byte-level bit masks [1, 2, 4, 8, 16, 32, 64, 128] x 16
static const uint8_t hvx_tq_bit8_mask[128] __attribute__((aligned(128))) = {
    0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
    0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
    0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
    0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
    0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
    0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
    0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
    0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
};

// Halfword-level bit masks [0x0101, 0x0202, ..., 0x8080] x 8 (for 64 FP16 lanes)
static const uint16_t hvx_tq_bit16_mask[64] __attribute__((aligned(128))) = {
    0x0101u, 0x0202u, 0x0404u, 0x0808u, 0x1010u, 0x2020u, 0x4040u, 0x8080u,
    0x0101u, 0x0202u, 0x0404u, 0x0808u, 0x1010u, 0x2020u, 0x4040u, 0x8080u,
    0x0101u, 0x0202u, 0x0404u, 0x0808u, 0x1010u, 0x2020u, 0x4040u, 0x8080u,
    0x0101u, 0x0202u, 0x0404u, 0x0808u, 0x1010u, 0x2020u, 0x4040u, 0x8080u,
    0x0101u, 0x0202u, 0x0404u, 0x0808u, 0x1010u, 0x2020u, 0x4040u, 0x8080u,
    0x0101u, 0x0202u, 0x0404u, 0x0808u, 0x1010u, 0x2020u, 0x4040u, 0x8080u,
    0x0101u, 0x0202u, 0x0404u, 0x0808u, 0x1010u, 0x2020u, 0x4040u, 0x8080u,
    0x0101u, 0x0202u, 0x0404u, 0x0808u, 0x1010u, 0x2020u, 0x4040u, 0x8080u,
};

// ============================================================================
// Internal inline helpers (0 predicate spills, 0 XQF32, 0 scalar VTCM loads)
// ============================================================================

static inline uint16_t hvx_tq_f32_to_fp16_bits(float x) {
    union { __fp16 h; uint16_t u; } cvt;
    cvt.h = (__fp16) x;
    return cvt.u;
}

// Branch-minimal inline FP16->FP32 conversion (zero __gnu_h2f_ieee libcall -> zero HVX register clobber/spills).
static inline float hvx_tq_fp16_bits_to_f32(uint16_t u) {
    const uint32_t s = ((uint32_t) (u & 0x8000u)) << 16;
    const uint32_t e = (u >> 10) & 0x1Fu;
    uint32_t       m = u & 0x03FFu;
    uint32_t       bits;
    if (__builtin_expect(e != 0u && e != 31u, 1)) {
        bits = s | ((e + 112u) << 23) | (m << 13);
    } else if (e == 0u) {
        if (m == 0u) {
            bits = s;
        } else {
            int lz = __builtin_clz(m) - 21;
            m = (m << lz) & 0x03FFu;
            bits = s | ((uint32_t) (113 - lz) << 23) | (m << 13);
        }
    } else {
        bits = s | 0x7F800000u | (m << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline float hvx_tq_extract_f32_0(HVX_Vector v) {
    union { uint32_t u; float f; } cvt = { .u = (uint32_t) Q6_R_vextract_VR(v, 0) };
    return cvt.f;
}

static inline uint16_t hvx_tq_load_u16(const uint8_t * p) {
    uint16_t u;
    memcpy(&u, p, sizeof(u));
    return u;
}

static inline void hvx_tq_store_u16(uint8_t * p, uint16_t u) {
    memcpy(p, &u, sizeof(u));
}

// Compute per-row RMS = sqrt(sum_i x_i^2 / n) in IEEE FP32 (noinline so callers
// never hoist HVX constants across libm sqrtf calls -> 0 HVX stack spills across v73..v85).
static __attribute__((noinline, unused)) float hvx_tq_row_rms_scalar_f32(
        const float * restrict src, uint32_t n) {
    const uint32_t nvec = n / VLEN_FP32;
    HVX_Vector s0 = Q6_V_vzero();
    HVX_Vector s1 = Q6_V_vzero();
    HVX_Vector s2 = Q6_V_vzero();
    HVX_Vector s3 = Q6_V_vzero();

    for (uint32_t i = 0; i < nvec; i += 4u) {
        const HVX_Vector x0 = *(const HVX_UVector *) (src + (i + 0u) * VLEN_FP32);
        const HVX_Vector x1 = *(const HVX_UVector *) (src + (i + 1u) * VLEN_FP32);
        const HVX_Vector x2 = *(const HVX_UVector *) (src + (i + 2u) * VLEN_FP32);
        const HVX_Vector x3 = *(const HVX_UVector *) (src + (i + 3u) * VLEN_FP32);
        s0 = hvx_vec_add_f32_f32(s0, hvx_vec_mul_f32_f32(x0, x0));
        s1 = hvx_vec_add_f32_f32(s1, hvx_vec_mul_f32_f32(x1, x1));
        s2 = hvx_vec_add_f32_f32(s2, hvx_vec_mul_f32_f32(x2, x2));
        s3 = hvx_vec_add_f32_f32(s3, hvx_vec_mul_f32_f32(x3, x3));
    }

    HVX_Vector sum_v = hvx_vec_add_f32_f32(hvx_vec_add_f32_f32(s0, s1), hvx_vec_add_f32_f32(s2, s3));
    float sum_sq = hvx_tq_extract_f32_0(hvx_vec_reduce_sum_f32(sum_v));
    if (!(sum_sq > 0.0f) || isinf(sum_sq) || isnan(sum_sq)) {
        return 0.0f;
    }
    return sqrtf(sum_sq / (float) n);
}

// Compute FP16-rounded sigma bits and guarded inverse scale (0 if sigma == 0 or subnormal/non-finite).
static __attribute__((noinline, unused)) float hvx_tq_row_rms_f32(
        const float * restrict src, uint32_t n, uint16_t * out_sigma_u16) {
    float rms = hvx_tq_row_rms_scalar_f32(src, n);
    if (!(rms > 0.0f) || isinf(rms) || isnan(rms)) {
        *out_sigma_u16 = 0u;
        return 0.0f;
    }
    if (rms > 65504.0f) {
        rms = 65504.0f;
    }
    uint16_t sig_u16 = hvx_tq_f32_to_fp16_bits(rms);
    // Flush subnormal/zero FP16 scales (< 2^-14 = 0x0400) to exact zero to prevent huge inv_scale / Inf.
    if ((sig_u16 & 0x7FFFu) < 0x0400u || (sig_u16 & 0x7C00u) == 0x7C00u) {
        *out_sigma_u16 = 0u;
        return 0.0f;
    }
    *out_sigma_u16 = sig_u16;
    float sig_q = hvx_tq_fp16_bits_to_f32(sig_u16);
    return (sig_q > 0.0f) ? (1.0f / sig_q) : 0.0f;
}

// Pack 128 byte flags (0xFF or 0x00 in bytes 0..127) into 16 packed bytes in bytes 0..15.
static inline HVX_Vector hvx_tq_pack_128bits(HVX_Vector b128_ff, HVX_Vector v_bit8) {
    HVX_Vector m = Q6_V_vand_VV(b128_ff, v_bit8);
    m = Q6_V_vor_VV(m, Q6_V_vror_VR(m, 1));
    m = Q6_V_vor_VV(m, Q6_V_vror_VR(m, 2));
    m = Q6_V_vor_VV(m, Q6_V_vror_VR(m, 4));
    HVX_Vector t1 = Q6_Vb_vpacke_VhVh(m, m);
    HVX_Vector t2 = Q6_Vb_vpacke_VhVh(t1, t1);
    return Q6_Vb_vpacke_VhVh(t2, t2);
}

// Quantize 64 normalized FP16 values to 4-bit sign-magnitude Lloyd-Max codes in halfwords (0..15).
static inline HVX_Vector hvx_tq4_quant64_hf(HVX_Vector h) {
    const HVX_Vector zero   = Q6_V_vzero();
    const HVX_Vector abs_h  = Q6_V_vand_VV(h, Q6_Vh_vsplat_R(0x7fff));
    HVX_Vector       mag    = zero;

    mag = Q6_Vh_vadd_VhVh(mag, Q6_V_vand_QR(Q6_Q_vcmp_gt_VhVh(abs_h, Q6_Vh_vsplat_R(0x3423)), 0x00010001));
    mag = Q6_Vh_vadd_VhVh(mag, Q6_V_vand_QR(Q6_Q_vcmp_gt_VhVh(abs_h, Q6_Vh_vsplat_R(0x382f)), 0x00010001));
    mag = Q6_Vh_vadd_VhVh(mag, Q6_V_vand_QR(Q6_Q_vcmp_gt_VhVh(abs_h, Q6_Vh_vsplat_R(0x3a67)), 0x00010001));
    mag = Q6_Vh_vadd_VhVh(mag, Q6_V_vand_QR(Q6_Q_vcmp_gt_VhVh(abs_h, Q6_Vh_vsplat_R(0x3c67)), 0x00010001));
    mag = Q6_Vh_vadd_VhVh(mag, Q6_V_vand_QR(Q6_Q_vcmp_gt_VhVh(abs_h, Q6_Vh_vsplat_R(0x3dc1)), 0x00010001));
    mag = Q6_Vh_vadd_VhVh(mag, Q6_V_vand_QR(Q6_Q_vcmp_gt_VhVh(abs_h, Q6_Vh_vsplat_R(0x3f61)), 0x00010001));
    mag = Q6_Vh_vadd_VhVh(mag, Q6_V_vand_QR(Q6_Q_vcmp_gt_VhVh(abs_h, Q6_Vh_vsplat_R(0x40ce)), 0x00010001));

    const HVX_VectorPred q_neg = Q6_Q_vcmp_gt_VhfVhf(zero, h);
    return Q6_V_vandor_VQR(mag, q_neg, 0x00080008);
}

// Quantize 64 normalized FP16 values to 3-bit magnitude (0..3) in halfwords.
static inline HVX_Vector hvx_tq3_mag64_hf(HVX_Vector h) {
    const HVX_Vector abs_h = Q6_V_vand_VV(h, Q6_Vh_vsplat_R(0x7fff));
    HVX_Vector       mag   = Q6_V_vzero();
    mag = Q6_Vh_vadd_VhVh(mag, Q6_V_vand_QR(Q6_Q_vcmp_gt_VhVh(abs_h, Q6_Vh_vsplat_R(0x3801)), 0x00010001));
    mag = Q6_Vh_vadd_VhVh(mag, Q6_V_vand_QR(Q6_Q_vcmp_gt_VhVh(abs_h, Q6_Vh_vsplat_R(0x3c33)), 0x00010001));
    mag = Q6_Vh_vadd_VhVh(mag, Q6_V_vand_QR(Q6_Q_vcmp_gt_VhVh(abs_h, Q6_Vh_vsplat_R(0x3efe)), 0x00010001));
    return mag;
}

// Quantize 64 normalized FP16 values to 2-bit sign-magnitude Lloyd-Max codes (0..3) in halfwords.
static inline HVX_Vector hvx_tq2_quant64_hf(HVX_Vector h) {
    const HVX_Vector zero  = Q6_V_vzero();
    const HVX_Vector abs_h = Q6_V_vand_VV(h, Q6_Vh_vsplat_R(0x7fff));
    HVX_Vector       code  = Q6_V_vand_QR(Q6_Q_vcmp_gt_VhVh(abs_h, Q6_Vh_vsplat_R(0x3bdb)), 0x00010001);
    const HVX_VectorPred q_neg = Q6_Q_vcmp_gt_VhfVhf(zero, h);
    return Q6_V_vandor_VQR(code, q_neg, 0x00020002);
}

// Pack 2 x 64 halfword 2-bit codes into 32 bytes in bytes 0..31.
static inline HVX_Vector hvx_tq_pack_2bit_128(HVX_Vector c0_h, HVX_Vector c1_h) {
    const HVX_Vector zero   = Q6_V_vzero();
    const HVX_Vector c01_h  = Q6_V_vor_VV(c0_h, Q6_Vh_vasl_VhR(c1_h, 2));
    const HVX_Vector c01_b  = Q6_Vb_vpacke_VhVh(zero, c01_h);
    const HVX_Vector hi4    = Q6_V_vand_VV(Q6_Vh_vasl_VhR(Q6_V_vror_VR(c01_b, 32), 4), Q6_Vb_vsplat_R(0xF0));
    return Q6_V_vor_VV(c01_b, hi4);
}

// Unpack 64 bytes (2 x 32-byte chunks = 256 2-bit codes) into 2 vlut16-ready index vectors.
static inline HVX_VectorPair hvx_tq_unpack_2bit_256(HVX_Vector v_lo2) {
    const HVX_Vector m03 = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector b0  = Q6_V_vand_VV(v_lo2, m03);
    const HVX_Vector b1  = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_lo2, 2), m03);
    const HVX_Vector b2  = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_lo2, 4), m03);
    const HVX_Vector b3  = Q6_Vub_vlsr_VubR(v_lo2, 6);
    const HVX_VectorPair sh01 = Q6_W_vshuff_VVR(b1, b0, -1);
    const HVX_VectorPair sh23 = Q6_W_vshuff_VVR(b3, b2, -1);
    return Q6_W_vshuff_VVR(Q6_V_lo_W(sh23), Q6_V_lo_W(sh01), -64);
}

static inline HVX_Vector hvx_tq_unpack_2bit_128(HVX_Vector v_lo2) {
    return Q6_V_lo_W(hvx_tq_unpack_2bit_256(v_lo2));
}

// Inline 1-bit QJL dot accumulate over 128 elements (2 FP16 vectors) from vb[0..15].
static inline void hvx_tq_qjl_acc128_f16(
        HVX_VectorPair * acc0, HVX_VectorPair * acc1,
        const __fp16 * q_qjl, HVX_Vector vb,
        HVX_Vector ctrl_rep16, HVX_Vector v_bit16, HVX_Vector v_one_f16, HVX_Vector zero) {
    const HVX_Vector r0 = Q6_V_vdelta_VV(vb, ctrl_rep16);
    const HVX_Vector s0 = Q6_V_vand_QR(Q6_Q_vcmp_eq_VhVh(Q6_V_vand_VV(r0, v_bit16), zero), (int32_t) 0x80008000u);
    *acc0 = hvx_vec_mpyacc_f32_f16(*acc0, Q6_V_vxor_VV(*(const HVX_UVector *) (q_qjl +  0u), s0), v_one_f16);

    const HVX_Vector r1 = Q6_V_vdelta_VV(Q6_V_vror_VR(vb, 8), ctrl_rep16);
    const HVX_Vector s1 = Q6_V_vand_QR(Q6_Q_vcmp_eq_VhVh(Q6_V_vand_VV(r1, v_bit16), zero), (int32_t) 0x80008000u);
    *acc1 = hvx_vec_mpyacc_f32_f16(*acc1, Q6_V_vxor_VV(*(const HVX_UVector *) (q_qjl + 64u), s1), v_one_f16);
}

// ============================================================================
// Public HVX API (noinline to keep 0 HVX register/predicate spills in callers)
// ============================================================================

static __attribute__((noinline, unused)) void hvx_tq_apply_signs_f32(
        float * dst, const float * src, const uint32_t * restrict sign_xor_mask, uint32_t n) {
    const uint32_t nvec = n / VLEN_FP32;
    for (uint32_t i = 0; i < nvec; ++i) {
        const HVX_Vector vx = *(const HVX_UVector *) (src + i * VLEN_FP32);
        const HVX_Vector vm = *(const HVX_UVector *) (sign_xor_mask + i * VLEN_FP32);
        *(HVX_UVector *) (dst + i * VLEN_FP32) = Q6_V_vxor_VV(vx, vm);
    }
}

// ----------------------------------------------------------------------------
// 1. TurboQuant-4bit (TQ4_0: qs[n/2] + sigma[2], 4.0625 b/v @ d=256)
// ----------------------------------------------------------------------------

static __attribute__((noinline, unused)) void hvx_tq4_quantize_row_f32(
        uint8_t * restrict dst, const float * restrict src, uint32_t n) {
    assert((n & 127u) == 0u && n >= 128u);

    uint16_t sig_u16 = 0u;
    const float inv  = hvx_tq_row_rms_f32(src, n, &sig_u16);
    const HVX_Vector v_inv = hvx_vec_splat_f32(inv);

    uint32_t i = 0u;
    for (; i + 256u <= n; i += 256u) {
        const HVX_Vector x0 = hvx_vec_mul_f32_f32(*(const HVX_UVector *) (src + i +   0u), v_inv);
        const HVX_Vector x1 = hvx_vec_mul_f32_f32(*(const HVX_UVector *) (src + i +  32u), v_inv);
        const HVX_Vector x2 = hvx_vec_mul_f32_f32(*(const HVX_UVector *) (src + i +  64u), v_inv);
        const HVX_Vector x3 = hvx_vec_mul_f32_f32(*(const HVX_UVector *) (src + i +  96u), v_inv);
        const HVX_Vector c0 = hvx_tq4_quant64_hf(hvx_vec_f32_to_f16(x0, x1));
        const HVX_Vector c1 = hvx_tq4_quant64_hf(hvx_vec_f32_to_f16(x2, x3));
        const HVX_Vector p0 = Q6_V_vor_VV(c0, Q6_Vh_vasl_VhR(c1, 4));

        const HVX_Vector x4 = hvx_vec_mul_f32_f32(*(const HVX_UVector *) (src + i + 128u), v_inv);
        const HVX_Vector x5 = hvx_vec_mul_f32_f32(*(const HVX_UVector *) (src + i + 160u), v_inv);
        const HVX_Vector x6 = hvx_vec_mul_f32_f32(*(const HVX_UVector *) (src + i + 192u), v_inv);
        const HVX_Vector x7 = hvx_vec_mul_f32_f32(*(const HVX_UVector *) (src + i + 224u), v_inv);
        const HVX_Vector c2 = hvx_tq4_quant64_hf(hvx_vec_f32_to_f16(x4, x5));
        const HVX_Vector c3 = hvx_tq4_quant64_hf(hvx_vec_f32_to_f16(x6, x7));
        const HVX_Vector p1 = Q6_V_vor_VV(c2, Q6_Vh_vasl_VhR(c3, 4));

        *(HVX_UVector *) (dst + (i >> 1)) = Q6_Vb_vpacke_VhVh(p1, p0);
    }

    if (i < n) {
        const HVX_Vector x0 = hvx_vec_mul_f32_f32(*(const HVX_UVector *) (src + i +  0u), v_inv);
        const HVX_Vector x1 = hvx_vec_mul_f32_f32(*(const HVX_UVector *) (src + i + 32u), v_inv);
        const HVX_Vector x2 = hvx_vec_mul_f32_f32(*(const HVX_UVector *) (src + i + 64u), v_inv);
        const HVX_Vector x3 = hvx_vec_mul_f32_f32(*(const HVX_UVector *) (src + i + 96u), v_inv);
        const HVX_Vector c0 = hvx_tq4_quant64_hf(hvx_vec_f32_to_f16(x0, x1));
        const HVX_Vector c1 = hvx_tq4_quant64_hf(hvx_vec_f32_to_f16(x2, x3));
        const HVX_Vector p0 = Q6_V_vor_VV(c0, Q6_Vh_vasl_VhR(c1, 4));
        const HVX_Vector b64 = Q6_Vb_vpacke_VhVh(Q6_V_vzero(), p0);
        hvx_vec_store_u(dst + (i >> 1), 64u, b64);
    }

    hvx_vec_store_u(dst + (n >> 1), 2u, Q6_Vh_vsplat_R((int32_t) (int16_t) sig_u16));
}

// Pure HVX row dequantizer (ZERO scalar VTCM loads!)
static __attribute__((noinline, unused)) void hvx_tq4_dequantize_row_f16(
        __fp16 * restrict dst, const uint8_t * restrict src, uint32_t n) {
    assert((n & 127u) == 0u && n >= 128u);

    const HVX_Vector vlut    = hvx_vmem(hvx_tq4_lloyd_fp16_lut);
    const HVX_Vector mask_0f = Q6_Vb_vsplat_R(0x0F);

    if (n == 128u) {
        // Single 128B HVX load holds BOTH qs[0..63] AND sigma[64..65]!
        const HVX_Vector v0      = *(const HVX_UVector *) src;
        const HVX_Vector v_scale = Q6_V_vdelta_VV(v0, hvx_vmem(hvx_tq_ctrl_splat_h32));
        const HVX_VectorPair sh  = Q6_W_vshuff_VVR(Q6_Vub_vlsr_VubR(v0, 4), Q6_V_vand_VV(v0, mask_0f), -1);
        const HVX_VectorPair p0  = Q6_Wh_vlut16_VbVhR(Q6_V_lo_W(sh), vlut, 0);
        *(HVX_UVector *) (dst +  0u) = hvx_vec_mul_f16_f16(Q6_V_lo_W(p0), v_scale);
        *(HVX_UVector *) (dst + 64u) = hvx_vec_mul_f16_f16(Q6_V_hi_W(p0), v_scale);
        return;
    }

    const HVX_Vector v_hdr   = *(const HVX_UVector *) (src + (n >> 1));
    const HVX_Vector v_scale = Q6_V_vdelta_VV(v_hdr, hvx_vmem(hvx_tq_ctrl_splat_h0));

    uint32_t i = 0u;
    for (; i + 256u <= n; i += 256u) {
        const HVX_Vector     vq = *(const HVX_UVector *) (src + (i >> 1));
        const HVX_VectorPair sh = Q6_W_vshuff_VVR(Q6_Vub_vlsr_VubR(vq, 4), Q6_V_vand_VV(vq, mask_0f), -1);
        const HVX_VectorPair p0 = Q6_Wh_vlut16_VbVhR(Q6_V_lo_W(sh), vlut, 0);
        const HVX_VectorPair p1 = Q6_Wh_vlut16_VbVhR(Q6_V_hi_W(sh), vlut, 0);

        *(HVX_UVector *) (dst + i +   0u) = hvx_vec_mul_f16_f16(Q6_V_lo_W(p0), v_scale);
        *(HVX_UVector *) (dst + i +  64u) = hvx_vec_mul_f16_f16(Q6_V_hi_W(p0), v_scale);
        *(HVX_UVector *) (dst + i + 128u) = hvx_vec_mul_f16_f16(Q6_V_lo_W(p1), v_scale);
        *(HVX_UVector *) (dst + i + 192u) = hvx_vec_mul_f16_f16(Q6_V_hi_W(p1), v_scale);
    }

    if (i < n) {
        const HVX_Vector     vq = *(const HVX_UVector *) (src + (i >> 1));
        const HVX_VectorPair sh = Q6_W_vshuff_VVR(Q6_Vub_vlsr_VubR(vq, 4), Q6_V_vand_VV(vq, mask_0f), -1);
        const HVX_VectorPair p0 = Q6_Wh_vlut16_VbVhR(Q6_V_lo_W(sh), vlut, 0);

        *(HVX_UVector *) (dst + i +  0u) = hvx_vec_mul_f16_f16(Q6_V_lo_W(p0), v_scale);
        *(HVX_UVector *) (dst + i + 64u) = hvx_vec_mul_f16_f16(Q6_V_hi_W(p0), v_scale);
    }
}

// Multi-row VTCM block dequantizer (mirrors hvx_dequantize_block_q8_0_f16 for FlashAttention).
// 100% aligned HVX vector loads, ZERO scalar VTCM loads, 2x row-paired VLIW ILP.
static __attribute__((noinline, unused)) void hvx_tq4_dequantize_block_f16(
        uint8_t * restrict dst_base, size_t dst_stride,
        const uint8_t * restrict src_base, size_t src_stride,
        uint32_t nrows, uint32_t n) {
    assert((((uintptr_t) dst_base) & 127u) == 0u);
    assert((dst_stride & 127u) == 0u);
    assert((n & 127u) == 0u && n >= 128u);

    const HVX_Vector vlut    = hvx_vmem(hvx_tq4_lloyd_fp16_lut);
    const HVX_Vector mask_0f = Q6_Vb_vsplat_R(0x0F);

    if (n == 256u && (((uintptr_t) src_base) & 127u) == 0u && (src_stride & 127u) == 0u) {
        const HVX_Vector ctrl_s0 = hvx_vmem(hvx_tq_ctrl_splat_h0);
        uint32_t r = 0u;
        for (; r + 1u < nrows; r += 2u) {
            const HVX_Vector * s0 = (const HVX_Vector *) (src_base + (size_t) r * src_stride);
            const HVX_Vector * s1 = (const HVX_Vector *) (src_base + (size_t) (r + 1u) * src_stride);
            HVX_Vector *       d0 = (HVX_Vector *) (dst_base + (size_t) r * dst_stride);
            HVX_Vector *       d1 = (HVX_Vector *) (dst_base + (size_t) (r + 1u) * dst_stride);

            const HVX_Vector vq0 = s0[0];
            const HVX_Vector sc0 = Q6_V_vdelta_VV(s0[1], ctrl_s0);
            const HVX_Vector vq1 = s1[0];
            const HVX_Vector sc1 = Q6_V_vdelta_VV(s1[1], ctrl_s0);

            const HVX_VectorPair sh0 = Q6_W_vshuff_VVR(Q6_Vub_vlsr_VubR(vq0, 4), Q6_V_vand_VV(vq0, mask_0f), -1);
            const HVX_VectorPair sh1 = Q6_W_vshuff_VVR(Q6_Vub_vlsr_VubR(vq1, 4), Q6_V_vand_VV(vq1, mask_0f), -1);

            const HVX_VectorPair p0a = Q6_Wh_vlut16_VbVhR(Q6_V_lo_W(sh0), vlut, 0);
            const HVX_VectorPair p0b = Q6_Wh_vlut16_VbVhR(Q6_V_hi_W(sh0), vlut, 0);
            const HVX_VectorPair p1a = Q6_Wh_vlut16_VbVhR(Q6_V_lo_W(sh1), vlut, 0);
            const HVX_VectorPair p1b = Q6_Wh_vlut16_VbVhR(Q6_V_hi_W(sh1), vlut, 0);

            d0[0] = hvx_vec_mul_f16_f16(Q6_V_lo_W(p0a), sc0);
            d0[1] = hvx_vec_mul_f16_f16(Q6_V_hi_W(p0a), sc0);
            d0[2] = hvx_vec_mul_f16_f16(Q6_V_lo_W(p0b), sc0);
            d0[3] = hvx_vec_mul_f16_f16(Q6_V_hi_W(p0b), sc0);

            d1[0] = hvx_vec_mul_f16_f16(Q6_V_lo_W(p1a), sc1);
            d1[1] = hvx_vec_mul_f16_f16(Q6_V_hi_W(p1a), sc1);
            d1[2] = hvx_vec_mul_f16_f16(Q6_V_lo_W(p1b), sc1);
            d1[3] = hvx_vec_mul_f16_f16(Q6_V_hi_W(p1b), sc1);
        }
        if (r < nrows) {
            hvx_tq4_dequantize_row_f16((__fp16 *) (dst_base + (size_t) r * dst_stride),
                                       src_base + (size_t) r * src_stride, n);
        }
        return;
    }

    if (n == 128u && (((uintptr_t) src_base) & 127u) == 0u && (src_stride & 127u) == 0u) {
        const HVX_Vector ctrl_s32 = hvx_vmem(hvx_tq_ctrl_splat_h32);
        uint32_t r = 0u;
        for (; r + 1u < nrows; r += 2u) {
            const HVX_Vector * s0 = (const HVX_Vector *) (src_base + (size_t) r * src_stride);
            const HVX_Vector * s1 = (const HVX_Vector *) (src_base + (size_t) (r + 1u) * src_stride);
            HVX_Vector *       d0 = (HVX_Vector *) (dst_base + (size_t) r * dst_stride);
            HVX_Vector *       d1 = (HVX_Vector *) (dst_base + (size_t) (r + 1u) * dst_stride);

            // ONE aligned HVX load per row brings both qs[0..63] and sigma[64..65]!
            const HVX_Vector v0  = s0[0];
            const HVX_Vector v1  = s1[0];
            const HVX_Vector sc0 = Q6_V_vdelta_VV(v0, ctrl_s32);
            const HVX_Vector sc1 = Q6_V_vdelta_VV(v1, ctrl_s32);

            const HVX_VectorPair sh0 = Q6_W_vshuff_VVR(Q6_Vub_vlsr_VubR(v0, 4), Q6_V_vand_VV(v0, mask_0f), -1);
            const HVX_VectorPair sh1 = Q6_W_vshuff_VVR(Q6_Vub_vlsr_VubR(v1, 4), Q6_V_vand_VV(v1, mask_0f), -1);
            const HVX_VectorPair p0  = Q6_Wh_vlut16_VbVhR(Q6_V_lo_W(sh0), vlut, 0);
            const HVX_VectorPair p1  = Q6_Wh_vlut16_VbVhR(Q6_V_lo_W(sh1), vlut, 0);

            d0[0] = hvx_vec_mul_f16_f16(Q6_V_lo_W(p0), sc0);
            d0[1] = hvx_vec_mul_f16_f16(Q6_V_hi_W(p0), sc0);
            d1[0] = hvx_vec_mul_f16_f16(Q6_V_lo_W(p1), sc1);
            d1[1] = hvx_vec_mul_f16_f16(Q6_V_hi_W(p1), sc1);
        }
        if (r < nrows) {
            hvx_tq4_dequantize_row_f16((__fp16 *) (dst_base + (size_t) r * dst_stride),
                                       src_base + (size_t) r * src_stride, n);
        }
        return;
    }

    for (uint32_t r = 0u; r < nrows; ++r) {
        hvx_tq4_dequantize_row_f16((__fp16 *) (dst_base + (size_t) r * dst_stride),
                                   src_base + (size_t) r * src_stride, n);
    }
}

// Fused TurboQuant-4bit inner product <q_rot_f16, k_tq4> (ZERO scalar VTCM loads, zero pre-loop vextract stall!)
static __attribute__((noinline, unused)) float hvx_tq4_dot_f16(
        const __fp16 * restrict q_rot, const uint8_t * restrict k_tq4, uint32_t n) {
    assert((n & 127u) == 0u && n >= 128u);

    const HVX_Vector vlut    = hvx_vmem(hvx_tq4_lloyd_fp16_lut);
    const HVX_Vector mask_0f = Q6_Vb_vsplat_R(0x0F);

    if (n == 256u) {
        // Dedicated zero-loop-overhead d=256 fast path: overlap v_hdr load behind vlut16 + mpyacc!
        const HVX_Vector     vq    = *(const HVX_UVector *) k_tq4;
        const HVX_Vector     v_hdr = *(const HVX_UVector *) (k_tq4 + 128u);
        const HVX_VectorPair sh    = Q6_W_vshuff_VVR(Q6_Vub_vlsr_VubR(vq, 4), Q6_V_vand_VV(vq, mask_0f), -1);
        const HVX_VectorPair p0    = Q6_Wh_vlut16_VbVhR(Q6_V_lo_W(sh), vlut, 0);
        const HVX_VectorPair p1    = Q6_Wh_vlut16_VbVhR(Q6_V_hi_W(sh), vlut, 0);

        HVX_VectorPair acc0 = Q6_W_vcombine_VV(Q6_V_vzero(), Q6_V_vzero());
        HVX_VectorPair acc1 = Q6_W_vcombine_VV(Q6_V_vzero(), Q6_V_vzero());
        acc0 = hvx_vec_mpyacc_f32_f16(acc0, *(const HVX_UVector *) (q_rot +   0u), Q6_V_lo_W(p0));
        acc1 = hvx_vec_mpyacc_f32_f16(acc1, *(const HVX_UVector *) (q_rot +  64u), Q6_V_hi_W(p0));
        acc0 = hvx_vec_mpyacc_f32_f16(acc0, *(const HVX_UVector *) (q_rot + 128u), Q6_V_lo_W(p1));
        acc1 = hvx_vec_mpyacc_f32_f16(acc1, *(const HVX_UVector *) (q_rot + 192u), Q6_V_hi_W(p1));

        const HVX_Vector sum_v = hvx_vec_add_f32_f32(
            hvx_vec_add_f32_f32(Q6_V_lo_W(acc0), Q6_V_hi_W(acc0)),
            hvx_vec_add_f32_f32(Q6_V_lo_W(acc1), Q6_V_hi_W(acc1)));
        const float dot_raw = hvx_tq_extract_f32_0(hvx_vec_reduce_sum_f32(sum_v));
        const float sigma   = hvx_tq_fp16_bits_to_f32((uint16_t) Q6_R_vextract_VR(v_hdr, 0));
        return sigma * dot_raw;
    }

    if (n == 128u) {
        const HVX_Vector     v0  = *(const HVX_UVector *) k_tq4;
        const HVX_VectorPair sh  = Q6_W_vshuff_VVR(Q6_Vub_vlsr_VubR(v0, 4), Q6_V_vand_VV(v0, mask_0f), -1);
        const HVX_VectorPair p0  = Q6_Wh_vlut16_VbVhR(Q6_V_lo_W(sh), vlut, 0);
        HVX_VectorPair acc = Q6_W_vcombine_VV(Q6_V_vzero(), Q6_V_vzero());
        acc = hvx_vec_mpyacc_f32_f16(acc, *(const HVX_UVector *) (q_rot +  0u), Q6_V_lo_W(p0));
        acc = hvx_vec_mpyacc_f32_f16(acc, *(const HVX_UVector *) (q_rot + 64u), Q6_V_hi_W(p0));
        const float dot_raw = hvx_tq_extract_f32_0(hvx_vec_reduce_sum_f32(hvx_vec_add_f32_f32(Q6_V_lo_W(acc), Q6_V_hi_W(acc))));
        const float sigma   = hvx_tq_fp16_bits_to_f32((uint16_t) Q6_R_vextract_VR(v0, 64));
        return sigma * dot_raw;
    }

    const HVX_Vector v_hdr = *(const HVX_UVector *) (k_tq4 + (n >> 1));
    HVX_VectorPair acc0 = Q6_W_vcombine_VV(Q6_V_vzero(), Q6_V_vzero());
    HVX_VectorPair acc1 = Q6_W_vcombine_VV(Q6_V_vzero(), Q6_V_vzero());

    uint32_t i = 0u;
    for (; i + 256u <= n; i += 256u) {
        const HVX_Vector     vq = *(const HVX_UVector *) (k_tq4 + (i >> 1));
        const HVX_VectorPair sh = Q6_W_vshuff_VVR(Q6_Vub_vlsr_VubR(vq, 4), Q6_V_vand_VV(vq, mask_0f), -1);
        const HVX_VectorPair p0 = Q6_Wh_vlut16_VbVhR(Q6_V_lo_W(sh), vlut, 0);
        const HVX_VectorPair p1 = Q6_Wh_vlut16_VbVhR(Q6_V_hi_W(sh), vlut, 0);

        acc0 = hvx_vec_mpyacc_f32_f16(acc0, *(const HVX_UVector *) (q_rot + i +   0u), Q6_V_lo_W(p0));
        acc1 = hvx_vec_mpyacc_f32_f16(acc1, *(const HVX_UVector *) (q_rot + i +  64u), Q6_V_hi_W(p0));
        acc0 = hvx_vec_mpyacc_f32_f16(acc0, *(const HVX_UVector *) (q_rot + i + 128u), Q6_V_lo_W(p1));
        acc1 = hvx_vec_mpyacc_f32_f16(acc1, *(const HVX_UVector *) (q_rot + i + 192u), Q6_V_hi_W(p1));
    }

    if (i < n) {
        const HVX_Vector     vq = *(const HVX_UVector *) (k_tq4 + (i >> 1));
        const HVX_VectorPair sh = Q6_W_vshuff_VVR(Q6_Vub_vlsr_VubR(vq, 4), Q6_V_vand_VV(vq, mask_0f), -1);
        const HVX_VectorPair p0 = Q6_Wh_vlut16_VbVhR(Q6_V_lo_W(sh), vlut, 0);

        acc0 = hvx_vec_mpyacc_f32_f16(acc0, *(const HVX_UVector *) (q_rot + i +  0u), Q6_V_lo_W(p0));
        acc1 = hvx_vec_mpyacc_f32_f16(acc1, *(const HVX_UVector *) (q_rot + i + 64u), Q6_V_hi_W(p0));
    }

    HVX_Vector sum_v = hvx_vec_add_f32_f32(
        hvx_vec_add_f32_f32(Q6_V_lo_W(acc0), Q6_V_hi_W(acc0)),
        hvx_vec_add_f32_f32(Q6_V_lo_W(acc1), Q6_V_hi_W(acc1)));
    const float dot_raw = hvx_tq_extract_f32_0(hvx_vec_reduce_sum_f32(sum_v));
    const float sigma   = hvx_tq_fp16_bits_to_f32((uint16_t) Q6_R_vextract_VR(v_hdr, 0));
    return sigma * dot_raw;
}

// ----------------------------------------------------------------------------
// 2. TurboQuant-3bit Pure MSE (TQ3_0: lo2[n/4] + hi1[n/8] + sigma[2])
// ----------------------------------------------------------------------------

static __attribute__((noinline, unused)) void hvx_tq3_quantize_row_f32(
        uint8_t * restrict dst, const float * restrict src, uint32_t n) {
    assert((n & 127u) == 0u && n >= 128u);

    uint16_t sig_u16 = 0u;
    const float inv  = hvx_tq_row_rms_f32(src, n, &sig_u16);

    uint8_t * restrict lo2_out = dst;
    uint8_t * restrict hi1_out = dst + (n >> 2);
    const HVX_Vector   v_inv   = hvx_vec_splat_f32(inv);
    const HVX_Vector   v_bit8  = hvx_vmem(hvx_tq_bit8_mask);
    const HVX_Vector   zero    = Q6_V_vzero();

    for (uint32_t i = 0u; i < n; i += 128u) {
        const HVX_Vector x0 = hvx_vec_mul_f32_f32(*(const HVX_UVector *) (src + i +  0u), v_inv);
        const HVX_Vector x1 = hvx_vec_mul_f32_f32(*(const HVX_UVector *) (src + i + 32u), v_inv);
        const HVX_Vector x2 = hvx_vec_mul_f32_f32(*(const HVX_UVector *) (src + i + 64u), v_inv);
        const HVX_Vector x3 = hvx_vec_mul_f32_f32(*(const HVX_UVector *) (src + i + 96u), v_inv);

        const HVX_Vector h0 = hvx_vec_f32_to_f16(x0, x1);
        const HVX_Vector h1 = hvx_vec_f32_to_f16(x2, x3);

        const HVX_Vector m0 = hvx_tq3_mag64_hf(h0);
        const HVX_Vector m1 = hvx_tq3_mag64_hf(h1);
        hvx_vec_store_u(lo2_out + (i >> 2), 32u, hvx_tq_pack_2bit_128(m0, m1));

        const HVX_Vector s0_h = Q6_V_vand_QR(Q6_Q_vcmp_gt_VhfVhf(zero, h0), 0x00FF00FF);
        const HVX_Vector s1_h = Q6_V_vand_QR(Q6_Q_vcmp_gt_VhfVhf(zero, h1), 0x00FF00FF);
        const HVX_Vector s128 = Q6_Vb_vshuffe_VbVb(s1_h, s0_h);
        hvx_vec_store_u(hi1_out + (i >> 3), 16u, hvx_tq_pack_128bits(s128, v_bit8));
    }

    hvx_vec_store_u(dst + (3u * n >> 3), 2u, Q6_Vh_vsplat_R((int32_t) (int16_t) sig_u16));
}

// Pure HVX row dequantizer (ZERO scalar VTCM loads; d=128 & d=256 use 1 single HVX load!)
static __attribute__((noinline, unused)) void hvx_tq3_dequantize_row_f16(
        __fp16 * restrict dst, const uint8_t * restrict src, uint32_t n) {
    assert((n & 127u) == 0u && n >= 128u);

    const HVX_Vector vlut      = hvx_vmem(hvx_tq3_lloyd_fp16_lut);
    const HVX_Vector ctrl_rep8 = hvx_vmem(hvx_tq_ctrl_rep8);
    const HVX_Vector v_bit8    = hvx_vmem(hvx_tq_bit8_mask);

    if (n == 256u) {
        // ONE single 128B HVX load holds lo2[0..63] + hi1[64..95] + sigma[96..97]!
        const HVX_Vector     v_row   = *(const HVX_UVector *) src;
        const HVX_Vector     v_scale = Q6_V_vdelta_VV(v_row, hvx_vmem(hvx_tq_ctrl_splat_h48));
        const HVX_VectorPair lo_p    = hvx_tq_unpack_2bit_256(v_row);
        const HVX_Vector     v_rep0  = Q6_V_vdelta_VV(Q6_V_vror_VR(v_row, 64), ctrl_rep8);
        const HVX_Vector     v_rep1  = Q6_V_vdelta_VV(Q6_V_vror_VR(v_row, 80), ctrl_rep8);

        const HVX_Vector idx0 = Q6_V_vandor_VQR(Q6_V_lo_W(lo_p),
            Q6_Q_vcmp_eq_VbVb(Q6_V_vand_VV(v_rep0, v_bit8), v_bit8), 0x04040404);
        const HVX_Vector idx1 = Q6_V_vandor_VQR(Q6_V_hi_W(lo_p),
            Q6_Q_vcmp_eq_VbVb(Q6_V_vand_VV(v_rep1, v_bit8), v_bit8), 0x04040404);

        const HVX_VectorPair p0 = Q6_Wh_vlut16_VbVhR(idx0, vlut, 0);
        const HVX_VectorPair p1 = Q6_Wh_vlut16_VbVhR(idx1, vlut, 0);

        *(HVX_UVector *) (dst +   0u) = hvx_vec_mul_f16_f16(Q6_V_lo_W(p0), v_scale);
        *(HVX_UVector *) (dst +  64u) = hvx_vec_mul_f16_f16(Q6_V_hi_W(p0), v_scale);
        *(HVX_UVector *) (dst + 128u) = hvx_vec_mul_f16_f16(Q6_V_lo_W(p1), v_scale);
        *(HVX_UVector *) (dst + 192u) = hvx_vec_mul_f16_f16(Q6_V_hi_W(p1), v_scale);
        return;
    }

    if (n == 128u) {
        // ONE single 128B HVX load holds lo2[0..31] + hi1[32..47] + sigma[48..49]!
        const HVX_Vector v_row   = *(const HVX_UVector *) src;
        const HVX_Vector v_scale = Q6_V_vdelta_VV(v_row, hvx_vmem(hvx_tq_ctrl_splat_h24));
        const HVX_Vector lo_0    = hvx_tq_unpack_2bit_128(v_row);
        const HVX_Vector v_rep   = Q6_V_vdelta_VV(Q6_V_vror_VR(v_row, 32), ctrl_rep8);
        const HVX_Vector idx0    = Q6_V_vandor_VQR(lo_0,
            Q6_Q_vcmp_eq_VbVb(Q6_V_vand_VV(v_rep, v_bit8), v_bit8), 0x04040404);
        const HVX_VectorPair p0  = Q6_Wh_vlut16_VbVhR(idx0, vlut, 0);

        *(HVX_UVector *) (dst +  0u) = hvx_vec_mul_f16_f16(Q6_V_lo_W(p0), v_scale);
        *(HVX_UVector *) (dst + 64u) = hvx_vec_mul_f16_f16(Q6_V_hi_W(p0), v_scale);
        return;
    }

    const HVX_Vector v_hdr   = *(const HVX_UVector *) (src + (3u * n >> 3));
    const HVX_Vector v_scale = Q6_V_vdelta_VV(v_hdr, hvx_vmem(hvx_tq_ctrl_splat_h0));
    const uint8_t *  lo2_in  = src;
    const uint8_t *  hi1_in  = src + (n >> 2);

    uint32_t i = 0u;
    for (; i + 256u <= n; i += 256u) {
        const HVX_VectorPair lo_p     = hvx_tq_unpack_2bit_256(*(const HVX_UVector *) (lo2_in + (i >> 2)));
        const HVX_Vector     v_hi_raw = *(const HVX_UVector *) (hi1_in + (i >> 3));
        const HVX_Vector     v_rep0   = Q6_V_vdelta_VV(v_hi_raw, ctrl_rep8);
        const HVX_Vector     v_rep1   = Q6_V_vdelta_VV(Q6_V_vror_VR(v_hi_raw, 16), ctrl_rep8);

        const HVX_Vector idx0 = Q6_V_vandor_VQR(Q6_V_lo_W(lo_p),
            Q6_Q_vcmp_eq_VbVb(Q6_V_vand_VV(v_rep0, v_bit8), v_bit8), 0x04040404);
        const HVX_Vector idx1 = Q6_V_vandor_VQR(Q6_V_hi_W(lo_p),
            Q6_Q_vcmp_eq_VbVb(Q6_V_vand_VV(v_rep1, v_bit8), v_bit8), 0x04040404);

        const HVX_VectorPair p0 = Q6_Wh_vlut16_VbVhR(idx0, vlut, 0);
        const HVX_VectorPair p1 = Q6_Wh_vlut16_VbVhR(idx1, vlut, 0);

        *(HVX_UVector *) (dst + i +   0u) = hvx_vec_mul_f16_f16(Q6_V_lo_W(p0), v_scale);
        *(HVX_UVector *) (dst + i +  64u) = hvx_vec_mul_f16_f16(Q6_V_hi_W(p0), v_scale);
        *(HVX_UVector *) (dst + i + 128u) = hvx_vec_mul_f16_f16(Q6_V_lo_W(p1), v_scale);
        *(HVX_UVector *) (dst + i + 192u) = hvx_vec_mul_f16_f16(Q6_V_hi_W(p1), v_scale);
    }

    if (i < n) {
        const HVX_Vector lo_0  = hvx_tq_unpack_2bit_128(*(const HVX_UVector *) (lo2_in + (i >> 2)));
        const HVX_Vector v_rep = Q6_V_vdelta_VV(*(const HVX_UVector *) (hi1_in + (i >> 3)), ctrl_rep8);
        const HVX_Vector idx0  = Q6_V_vandor_VQR(lo_0,
            Q6_Q_vcmp_eq_VbVb(Q6_V_vand_VV(v_rep, v_bit8), v_bit8), 0x04040404);
        const HVX_VectorPair p0 = Q6_Wh_vlut16_VbVhR(idx0, vlut, 0);

        *(HVX_UVector *) (dst + i +  0u) = hvx_vec_mul_f16_f16(Q6_V_lo_W(p0), v_scale);
        *(HVX_UVector *) (dst + i + 64u) = hvx_vec_mul_f16_f16(Q6_V_hi_W(p0), v_scale);
    }
}

// Multi-row VTCM block dequantizer for TQ3_0 (1 aligned HVX load per row for d=128 & d=256!)
static __attribute__((noinline, unused)) void hvx_tq3_dequantize_block_f16(
        uint8_t * restrict dst_base, size_t dst_stride,
        const uint8_t * restrict src_base, size_t src_stride,
        uint32_t nrows, uint32_t n) {
    assert((((uintptr_t) dst_base) & 127u) == 0u);
    assert((dst_stride & 127u) == 0u);
    assert((n & 127u) == 0u && n >= 128u);

    const HVX_Vector vlut      = hvx_vmem(hvx_tq3_lloyd_fp16_lut);
    const HVX_Vector ctrl_rep8 = hvx_vmem(hvx_tq_ctrl_rep8);
    const HVX_Vector v_bit8    = hvx_vmem(hvx_tq_bit8_mask);

    if (n == 256u && (((uintptr_t) src_base) & 127u) == 0u && (src_stride & 127u) == 0u) {
        const HVX_Vector ctrl_s48 = hvx_vmem(hvx_tq_ctrl_splat_h48);
        for (uint32_t r = 0u; r < nrows; ++r) {
            const HVX_Vector     v_row   = *(const HVX_Vector *) (src_base + (size_t) r * src_stride);
            HVX_Vector *         d0      = (HVX_Vector *) (dst_base + (size_t) r * dst_stride);
            const HVX_Vector     v_scale = Q6_V_vdelta_VV(v_row, ctrl_s48);
            const HVX_VectorPair lo_p    = hvx_tq_unpack_2bit_256(v_row);
            const HVX_Vector     v_rep0  = Q6_V_vdelta_VV(Q6_V_vror_VR(v_row, 64), ctrl_rep8);
            const HVX_Vector     v_rep1  = Q6_V_vdelta_VV(Q6_V_vror_VR(v_row, 80), ctrl_rep8);

            const HVX_Vector idx0 = Q6_V_vandor_VQR(Q6_V_lo_W(lo_p),
                Q6_Q_vcmp_eq_VbVb(Q6_V_vand_VV(v_rep0, v_bit8), v_bit8), 0x04040404);
            const HVX_Vector idx1 = Q6_V_vandor_VQR(Q6_V_hi_W(lo_p),
                Q6_Q_vcmp_eq_VbVb(Q6_V_vand_VV(v_rep1, v_bit8), v_bit8), 0x04040404);

            const HVX_VectorPair p0 = Q6_Wh_vlut16_VbVhR(idx0, vlut, 0);
            const HVX_VectorPair p1 = Q6_Wh_vlut16_VbVhR(idx1, vlut, 0);

            d0[0] = hvx_vec_mul_f16_f16(Q6_V_lo_W(p0), v_scale);
            d0[1] = hvx_vec_mul_f16_f16(Q6_V_hi_W(p0), v_scale);
            d0[2] = hvx_vec_mul_f16_f16(Q6_V_lo_W(p1), v_scale);
            d0[3] = hvx_vec_mul_f16_f16(Q6_V_hi_W(p1), v_scale);
        }
        return;
    }

    if (n == 128u && (((uintptr_t) src_base) & 127u) == 0u && (src_stride & 127u) == 0u) {
        const HVX_Vector ctrl_s24 = hvx_vmem(hvx_tq_ctrl_splat_h24);
        for (uint32_t r = 0u; r < nrows; ++r) {
            const HVX_Vector v_row   = *(const HVX_Vector *) (src_base + (size_t) r * src_stride);
            HVX_Vector *     d0      = (HVX_Vector *) (dst_base + (size_t) r * dst_stride);
            const HVX_Vector v_scale = Q6_V_vdelta_VV(v_row, ctrl_s24);
            const HVX_Vector lo_0    = hvx_tq_unpack_2bit_128(v_row);
            const HVX_Vector v_rep   = Q6_V_vdelta_VV(Q6_V_vror_VR(v_row, 32), ctrl_rep8);
            const HVX_Vector idx0    = Q6_V_vandor_VQR(lo_0,
                Q6_Q_vcmp_eq_VbVb(Q6_V_vand_VV(v_rep, v_bit8), v_bit8), 0x04040404);
            const HVX_VectorPair p0  = Q6_Wh_vlut16_VbVhR(idx0, vlut, 0);

            d0[0] = hvx_vec_mul_f16_f16(Q6_V_lo_W(p0), v_scale);
            d0[1] = hvx_vec_mul_f16_f16(Q6_V_hi_W(p0), v_scale);
        }
        return;
    }

    for (uint32_t r = 0u; r < nrows; ++r) {
        hvx_tq3_dequantize_row_f16((__fp16 *) (dst_base + (size_t) r * dst_stride),
                                   src_base + (size_t) r * src_stride, n);
    }
}

// Fused TQ3_0 inner product (ZERO scalar VTCM loads; 1 single HVX load for d=128 & d=256!)
static __attribute__((noinline, unused)) float hvx_tq3_dot_f16(
        const __fp16 * restrict q_rot, const uint8_t * restrict k_tq3, uint32_t n) {
    assert((n & 127u) == 0u && n >= 128u);

    const HVX_Vector vlut      = hvx_vmem(hvx_tq3_lloyd_fp16_lut);
    const HVX_Vector ctrl_rep8 = hvx_vmem(hvx_tq_ctrl_rep8);
    const HVX_Vector v_bit8    = hvx_vmem(hvx_tq_bit8_mask);

    if (n == 256u) {
        const HVX_Vector     v_row  = *(const HVX_UVector *) k_tq3;
        const HVX_VectorPair lo_p   = hvx_tq_unpack_2bit_256(v_row);
        const HVX_Vector     v_rep0 = Q6_V_vdelta_VV(Q6_V_vror_VR(v_row, 64), ctrl_rep8);
        const HVX_Vector     v_rep1 = Q6_V_vdelta_VV(Q6_V_vror_VR(v_row, 80), ctrl_rep8);
        const HVX_Vector     idx0   = Q6_V_vandor_VQR(Q6_V_lo_W(lo_p),
            Q6_Q_vcmp_eq_VbVb(Q6_V_vand_VV(v_rep0, v_bit8), v_bit8), 0x04040404);
        const HVX_Vector     idx1   = Q6_V_vandor_VQR(Q6_V_hi_W(lo_p),
            Q6_Q_vcmp_eq_VbVb(Q6_V_vand_VV(v_rep1, v_bit8), v_bit8), 0x04040404);
        const HVX_VectorPair p0     = Q6_Wh_vlut16_VbVhR(idx0, vlut, 0);
        const HVX_VectorPair p1     = Q6_Wh_vlut16_VbVhR(idx1, vlut, 0);

        HVX_VectorPair acc0 = Q6_W_vcombine_VV(Q6_V_vzero(), Q6_V_vzero());
        HVX_VectorPair acc1 = Q6_W_vcombine_VV(Q6_V_vzero(), Q6_V_vzero());
        acc0 = hvx_vec_mpyacc_f32_f16(acc0, *(const HVX_UVector *) (q_rot +   0u), Q6_V_lo_W(p0));
        acc1 = hvx_vec_mpyacc_f32_f16(acc1, *(const HVX_UVector *) (q_rot +  64u), Q6_V_hi_W(p0));
        acc0 = hvx_vec_mpyacc_f32_f16(acc0, *(const HVX_UVector *) (q_rot + 128u), Q6_V_lo_W(p1));
        acc1 = hvx_vec_mpyacc_f32_f16(acc1, *(const HVX_UVector *) (q_rot + 192u), Q6_V_hi_W(p1));
        HVX_Vector sum_v = hvx_vec_add_f32_f32(
            hvx_vec_add_f32_f32(Q6_V_lo_W(acc0), Q6_V_hi_W(acc0)),
            hvx_vec_add_f32_f32(Q6_V_lo_W(acc1), Q6_V_hi_W(acc1)));
        const float dot_raw = hvx_tq_extract_f32_0(hvx_vec_reduce_sum_f32(sum_v));
        const float sigma   = hvx_tq_fp16_bits_to_f32((uint16_t) Q6_R_vextract_VR(v_row, 96));
        return sigma * dot_raw;
    }

    if (n == 128u) {
        const HVX_Vector v_row = *(const HVX_UVector *) k_tq3;
        const HVX_Vector lo_0  = hvx_tq_unpack_2bit_128(v_row);
        const HVX_Vector v_rep = Q6_V_vdelta_VV(Q6_V_vror_VR(v_row, 32), ctrl_rep8);
        const HVX_Vector idx0  = Q6_V_vandor_VQR(lo_0,
            Q6_Q_vcmp_eq_VbVb(Q6_V_vand_VV(v_rep, v_bit8), v_bit8), 0x04040404);
        const HVX_VectorPair p0 = Q6_Wh_vlut16_VbVhR(idx0, vlut, 0);
        HVX_VectorPair acc = Q6_W_vcombine_VV(Q6_V_vzero(), Q6_V_vzero());
        acc = hvx_vec_mpyacc_f32_f16(acc, *(const HVX_UVector *) (q_rot +  0u), Q6_V_lo_W(p0));
        acc = hvx_vec_mpyacc_f32_f16(acc, *(const HVX_UVector *) (q_rot + 64u), Q6_V_hi_W(p0));
        const float dot_raw = hvx_tq_extract_f32_0(hvx_vec_reduce_sum_f32(hvx_vec_add_f32_f32(Q6_V_lo_W(acc), Q6_V_hi_W(acc))));
        const float sigma   = hvx_tq_fp16_bits_to_f32((uint16_t) Q6_R_vextract_VR(v_row, 48));
        return sigma * dot_raw;
    }

    const HVX_Vector v_hdr = *(const HVX_UVector *) (k_tq3 + (3u * n >> 3));
    const float      sigma = hvx_tq_fp16_bits_to_f32((uint16_t) Q6_R_vextract_VR(v_hdr, 0));
    if (sigma == 0.0f) return 0.0f;

    const uint8_t * lo2_in = k_tq3;
    const uint8_t * hi1_in = k_tq3 + (n >> 2);
    HVX_VectorPair acc0 = Q6_W_vcombine_VV(Q6_V_vzero(), Q6_V_vzero());
    HVX_VectorPair acc1 = Q6_W_vcombine_VV(Q6_V_vzero(), Q6_V_vzero());

    uint32_t i = 0u;
    for (; i + 256u <= n; i += 256u) {
        const HVX_VectorPair lo_p     = hvx_tq_unpack_2bit_256(*(const HVX_UVector *) (lo2_in + (i >> 2)));
        const HVX_Vector     v_hi_raw = *(const HVX_UVector *) (hi1_in + (i >> 3));
        const HVX_Vector     v_rep0   = Q6_V_vdelta_VV(v_hi_raw, ctrl_rep8);
        const HVX_Vector     v_rep1   = Q6_V_vdelta_VV(Q6_V_vror_VR(v_hi_raw, 16), ctrl_rep8);

        const HVX_Vector idx0 = Q6_V_vandor_VQR(Q6_V_lo_W(lo_p),
            Q6_Q_vcmp_eq_VbVb(Q6_V_vand_VV(v_rep0, v_bit8), v_bit8), 0x04040404);
        const HVX_Vector idx1 = Q6_V_vandor_VQR(Q6_V_hi_W(lo_p),
            Q6_Q_vcmp_eq_VbVb(Q6_V_vand_VV(v_rep1, v_bit8), v_bit8), 0x04040404);

        const HVX_VectorPair p0 = Q6_Wh_vlut16_VbVhR(idx0, vlut, 0);
        const HVX_VectorPair p1 = Q6_Wh_vlut16_VbVhR(idx1, vlut, 0);

        acc0 = hvx_vec_mpyacc_f32_f16(acc0, *(const HVX_UVector *) (q_rot + i +   0u), Q6_V_lo_W(p0));
        acc1 = hvx_vec_mpyacc_f32_f16(acc1, *(const HVX_UVector *) (q_rot + i +  64u), Q6_V_hi_W(p0));
        acc0 = hvx_vec_mpyacc_f32_f16(acc0, *(const HVX_UVector *) (q_rot + i + 128u), Q6_V_lo_W(p1));
        acc1 = hvx_vec_mpyacc_f32_f16(acc1, *(const HVX_UVector *) (q_rot + i + 192u), Q6_V_hi_W(p1));
    }

    if (i < n) {
        const HVX_Vector lo_0  = hvx_tq_unpack_2bit_128(*(const HVX_UVector *) (lo2_in + (i >> 2)));
        const HVX_Vector v_rep = Q6_V_vdelta_VV(*(const HVX_UVector *) (hi1_in + (i >> 3)), ctrl_rep8);
        const HVX_Vector idx0  = Q6_V_vandor_VQR(lo_0,
            Q6_Q_vcmp_eq_VbVb(Q6_V_vand_VV(v_rep, v_bit8), v_bit8), 0x04040404);
        const HVX_VectorPair p0 = Q6_Wh_vlut16_VbVhR(idx0, vlut, 0);

        acc0 = hvx_vec_mpyacc_f32_f16(acc0, *(const HVX_UVector *) (q_rot + i +  0u), Q6_V_lo_W(p0));
        acc1 = hvx_vec_mpyacc_f32_f16(acc1, *(const HVX_UVector *) (q_rot + i + 64u), Q6_V_hi_W(p0));
    }

    HVX_Vector sum_v = hvx_vec_add_f32_f32(
        hvx_vec_add_f32_f32(Q6_V_lo_W(acc0), Q6_V_hi_W(acc0)),
        hvx_vec_add_f32_f32(Q6_V_lo_W(acc1), Q6_V_hi_W(acc1)));
    return sigma * hvx_tq_extract_f32_0(hvx_vec_reduce_sum_f32(sum_v));
}

// ----------------------------------------------------------------------------
// 3. Modular QJL 1-bit Unbiased Residual Helpers (pure HVX, zero sign multiplies)
// ----------------------------------------------------------------------------

static __attribute__((noinline, unused)) void hvx_tq_qjl_encode_f32(
        uint8_t * restrict dst_bits, uint16_t * restrict out_gamma_pi_u16,
        const float * restrict u_rot, uint32_t n) {
    assert((n & 127u) == 0u && n >= 128u);

    const float rms = hvx_tq_row_rms_scalar_f32(u_rot, n);
    if (!(rms > 0.0f) || isinf(rms) || isnan(rms)) {
        *out_gamma_pi_u16 = 0u;
    } else {
        float g = HVX_TQ_SQRT_PI_OVER_2 * rms;
        if (g > 65504.0f) {
            g = 65504.0f;
        }
        uint16_t gu16 = hvx_tq_f32_to_fp16_bits(g);
        *out_gamma_pi_u16 = ((gu16 & 0x7C00u) == 0x7C00u) ? 0u : gu16;
    }

    const HVX_Vector zero   = Q6_V_vzero();
    const HVX_Vector v_bit8 = hvx_vmem(hvx_tq_bit8_mask);

    for (uint32_t i = 0u; i < n; i += 128u) {
        const HVX_Vector u0 = *(const HVX_UVector *) (u_rot + i +  0u);
        const HVX_Vector u1 = *(const HVX_UVector *) (u_rot + i + 32u);
        const HVX_Vector u2 = *(const HVX_UVector *) (u_rot + i + 64u);
        const HVX_Vector u3 = *(const HVX_UVector *) (u_rot + i + 96u);

        const HVX_Vector p0 = Q6_V_vand_QR(Q6_Q_not_Q(Q6_Q_vcmp_gt_VsfVsf(zero, u0)), 0x000000FF);
        const HVX_Vector p1 = Q6_V_vand_QR(Q6_Q_not_Q(Q6_Q_vcmp_gt_VsfVsf(zero, u1)), 0x000000FF);
        const HVX_Vector p2 = Q6_V_vand_QR(Q6_Q_not_Q(Q6_Q_vcmp_gt_VsfVsf(zero, u2)), 0x000000FF);
        const HVX_Vector p3 = Q6_V_vand_QR(Q6_Q_not_Q(Q6_Q_vcmp_gt_VsfVsf(zero, u3)), 0x000000FF);

        const HVX_Vector h01  = Q6_Vh_vpacke_VwVw(p1, p0);
        const HVX_Vector h23  = Q6_Vh_vpacke_VwVw(p3, p2);
        const HVX_Vector b128 = Q6_Vb_vpacke_VhVh(h23, h01);

        hvx_vec_store_u(dst_bits + (i >> 3), 16u, hvx_tq_pack_128bits(b128, v_bit8));
    }
}

static __attribute__((noinline, unused)) float hvx_tq_qjl_dot_f16(
        const __fp16 * restrict q_qjl, const uint8_t * restrict qjl_bits,
        uint16_t gamma_pi_u16, uint32_t n) {
    assert((n & 127u) == 0u && n >= 128u);

    const float gamma_pi = hvx_tq_fp16_bits_to_f32(gamma_pi_u16);
    if (gamma_pi == 0.0f) {
        return 0.0f;
    }

    const HVX_Vector ctrl_rep16 = hvx_vmem(hvx_tq_ctrl_rep16);
    const HVX_Vector v_bit16    = hvx_vmem(hvx_tq_bit16_mask);
    const HVX_Vector v_one_f16  = Q6_Vh_vsplat_R(0x3C00);
    const HVX_Vector zero       = Q6_V_vzero();

    HVX_VectorPair acc0 = Q6_W_vcombine_VV(Q6_V_vzero(), Q6_V_vzero());
    HVX_VectorPair acc1 = Q6_W_vcombine_VV(Q6_V_vzero(), Q6_V_vzero());

    uint32_t i = 0u;
    for (; i + 256u <= n; i += 256u) {
        HVX_Vector vb = *(const HVX_UVector *) (qjl_bits + (i >> 3));
        hvx_tq_qjl_acc128_f16(&acc0, &acc1, q_qjl + i +   0u, vb, ctrl_rep16, v_bit16, v_one_f16, zero);
        vb = Q6_V_vror_VR(vb, 16);
        hvx_tq_qjl_acc128_f16(&acc0, &acc1, q_qjl + i + 128u, vb, ctrl_rep16, v_bit16, v_one_f16, zero);
    }

    if (i < n) {
        const HVX_Vector vb = *(const HVX_UVector *) (qjl_bits + (i >> 3));
        hvx_tq_qjl_acc128_f16(&acc0, &acc1, q_qjl + i + 0u, vb, ctrl_rep16, v_bit16, v_one_f16, zero);
    }

    HVX_Vector sum_v = hvx_vec_add_f32_f32(
        hvx_vec_add_f32_f32(Q6_V_lo_W(acc0), Q6_V_hi_W(acc0)),
        hvx_vec_add_f32_f32(Q6_V_lo_W(acc1), Q6_V_hi_W(acc1)));
    return gamma_pi * hvx_tq_extract_f32_0(hvx_vec_reduce_sum_f32(sum_v));
}

// ----------------------------------------------------------------------------
// 4. TurboQuant-3bit + QJL (TQ3_QJL: mse2[n/4] + qjl1[n/8] + {sigma, gamma_pi})
//    3.125 b/v @ d=256 (100 B -> ONE single 128B HVX vector load!)
// ----------------------------------------------------------------------------

static __attribute__((noinline, unused)) void hvx_tq3_qjl_quantize_row_f32(
        uint8_t * restrict dst, const float * restrict src,
        const uint32_t * restrict qjl_sign_mask, float * restrict scratch_f32, uint32_t n) {
    assert(n >= 128u && (n & (n - 1u)) == 0u);
    assert((((uintptr_t) scratch_f32) & 127u) == 0u);
    if (n < 128u || (n & (n - 1u)) != 0u) {
        return;
    }

    uint16_t sig_u16 = 0u;
    const float inv  = hvx_tq_row_rms_f32(src, n, &sig_u16);

    uint8_t * restrict mse2_out = dst;
    uint8_t * restrict qjl1_out = dst + (n >> 2);

    const HVX_Vector v_inv   = hvx_vec_splat_f32(inv);
    const HVX_Vector v_scale = Q6_Vh_vsplat_R((int32_t) (int16_t) sig_u16);
    const HVX_Vector vlut2   = hvx_vmem(hvx_tq2_lloyd_fp16_lut);

    for (uint32_t i = 0u; i < n; i += 128u) {
        const HVX_Vector y0 = *(const HVX_UVector *) (src + i +  0u);
        const HVX_Vector y1 = *(const HVX_UVector *) (src + i + 32u);
        const HVX_Vector y2 = *(const HVX_UVector *) (src + i + 64u);
        const HVX_Vector y3 = *(const HVX_UVector *) (src + i + 96u);

        const HVX_Vector h0 = hvx_vec_f32_to_f16(hvx_vec_mul_f32_f32(y0, v_inv), hvx_vec_mul_f32_f32(y1, v_inv));
        const HVX_Vector h1 = hvx_vec_f32_to_f16(hvx_vec_mul_f32_f32(y2, v_inv), hvx_vec_mul_f32_f32(y3, v_inv));

        const HVX_Vector c0 = hvx_tq2_quant64_hf(h0);
        const HVX_Vector c1 = hvx_tq2_quant64_hf(h1);
        hvx_vec_store_u(mse2_out + (i >> 2), 32u, hvx_tq_pack_2bit_128(c0, c1));

        const HVX_Vector     idx = Q6_Vb_vshuffe_VbVb(c1, c0);
        const HVX_VectorPair lut = Q6_Wh_vlut16_VbVhR(idx, vlut2, 0);
        const HVX_Vector     q0  = hvx_vec_mul_f16_f16(Q6_V_lo_W(lut), v_scale);
        const HVX_Vector     q1  = hvx_vec_mul_f16_f16(Q6_V_hi_W(lut), v_scale);
        const HVX_VectorPair f01 = hvx_vec_f16_to_f32(q0);
        const HVX_VectorPair f23 = hvx_vec_f16_to_f32(q1);

        HVX_Vector * v_scr = (HVX_Vector *) (scratch_f32 + i);
        v_scr[0] = Q6_V_vxor_VV(hvx_vec_sub_f32_f32(y0, Q6_V_lo_W(f01)), *(const HVX_UVector *) (qjl_sign_mask + i +  0u));
        v_scr[1] = Q6_V_vxor_VV(hvx_vec_sub_f32_f32(y1, Q6_V_hi_W(f01)), *(const HVX_UVector *) (qjl_sign_mask + i + 32u));
        v_scr[2] = Q6_V_vxor_VV(hvx_vec_sub_f32_f32(y2, Q6_V_lo_W(f23)), *(const HVX_UVector *) (qjl_sign_mask + i + 64u));
        v_scr[3] = Q6_V_vxor_VV(hvx_vec_sub_f32_f32(y3, Q6_V_hi_W(f23)), *(const HVX_UVector *) (qjl_sign_mask + i + 96u));
    }

    hvx_fwht_blocks_f32_inplace((uint8_t *) scratch_f32, n, n);

    uint16_t gamma_pi_u16 = 0u;
    hvx_tq_qjl_encode_f32(qjl1_out, &gamma_pi_u16, scratch_f32, n);
    const uint32_t hdr_u32 = ((uint32_t) gamma_pi_u16 << 16) | (uint32_t) sig_u16;
    hvx_vec_store_u(dst + (3u * n >> 3), 4u, Q6_V_vsplat_R((int32_t) hdr_u32));
}

// Pure HVX 2-bit MSE dequantize (1 single HVX load for d=128 & d=256, 0 scalar VTCM loads!)
static __attribute__((noinline, unused)) void hvx_tq3_qjl_dequantize_mse_f16(
        __fp16 * restrict dst, const uint8_t * restrict src, uint32_t n) {
    assert((n & 127u) == 0u && n >= 128u);

    const HVX_Vector vlut2 = hvx_vmem(hvx_tq2_lloyd_fp16_lut);

    if (n == 256u) {
        const HVX_Vector     v_row   = *(const HVX_UVector *) src;
        const HVX_Vector     v_scale = Q6_V_vdelta_VV(v_row, hvx_vmem(hvx_tq_ctrl_splat_h48));
        const HVX_VectorPair lo_p    = hvx_tq_unpack_2bit_256(v_row);
        const HVX_VectorPair p0      = Q6_Wh_vlut16_VbVhR(Q6_V_lo_W(lo_p), vlut2, 0);
        const HVX_VectorPair p1      = Q6_Wh_vlut16_VbVhR(Q6_V_hi_W(lo_p), vlut2, 0);

        *(HVX_UVector *) (dst +   0u) = hvx_vec_mul_f16_f16(Q6_V_lo_W(p0), v_scale);
        *(HVX_UVector *) (dst +  64u) = hvx_vec_mul_f16_f16(Q6_V_hi_W(p0), v_scale);
        *(HVX_UVector *) (dst + 128u) = hvx_vec_mul_f16_f16(Q6_V_lo_W(p1), v_scale);
        *(HVX_UVector *) (dst + 192u) = hvx_vec_mul_f16_f16(Q6_V_hi_W(p1), v_scale);
        return;
    }

    if (n == 128u) {
        const HVX_Vector     v_row   = *(const HVX_UVector *) src;
        const HVX_Vector     v_scale = Q6_V_vdelta_VV(v_row, hvx_vmem(hvx_tq_ctrl_splat_h24));
        const HVX_Vector     idx0    = hvx_tq_unpack_2bit_128(v_row);
        const HVX_VectorPair p0      = Q6_Wh_vlut16_VbVhR(idx0, vlut2, 0);

        *(HVX_UVector *) (dst +  0u) = hvx_vec_mul_f16_f16(Q6_V_lo_W(p0), v_scale);
        *(HVX_UVector *) (dst + 64u) = hvx_vec_mul_f16_f16(Q6_V_hi_W(p0), v_scale);
        return;
    }

    const HVX_Vector v_hdr   = *(const HVX_UVector *) (src + (3u * n >> 3));
    const HVX_Vector v_scale = Q6_V_vdelta_VV(v_hdr, hvx_vmem(hvx_tq_ctrl_splat_h0));

    uint32_t i = 0u;
    for (; i + 256u <= n; i += 256u) {
        const HVX_VectorPair lo_p = hvx_tq_unpack_2bit_256(*(const HVX_UVector *) (src + (i >> 2)));
        const HVX_VectorPair p0   = Q6_Wh_vlut16_VbVhR(Q6_V_lo_W(lo_p), vlut2, 0);
        const HVX_VectorPair p1   = Q6_Wh_vlut16_VbVhR(Q6_V_hi_W(lo_p), vlut2, 0);

        *(HVX_UVector *) (dst + i +   0u) = hvx_vec_mul_f16_f16(Q6_V_lo_W(p0), v_scale);
        *(HVX_UVector *) (dst + i +  64u) = hvx_vec_mul_f16_f16(Q6_V_hi_W(p0), v_scale);
        *(HVX_UVector *) (dst + i + 128u) = hvx_vec_mul_f16_f16(Q6_V_lo_W(p1), v_scale);
        *(HVX_UVector *) (dst + i + 192u) = hvx_vec_mul_f16_f16(Q6_V_hi_W(p1), v_scale);
    }

    if (i < n) {
        const HVX_Vector     idx0 = hvx_tq_unpack_2bit_128(*(const HVX_UVector *) (src + (i >> 2)));
        const HVX_VectorPair p0   = Q6_Wh_vlut16_VbVhR(idx0, vlut2, 0);

        *(HVX_UVector *) (dst + i +  0u) = hvx_vec_mul_f16_f16(Q6_V_lo_W(p0), v_scale);
        *(HVX_UVector *) (dst + i + 64u) = hvx_vec_mul_f16_f16(Q6_V_hi_W(p0), v_scale);
    }
}

// Single-pass fused unbiased inner product for TQ3_QJL (d=128 & d=256 use ONE 128B HVX load!)
static __attribute__((noinline, unused)) float hvx_tq3_qjl_dot_f16(
        const __fp16 * restrict q_rot, const __fp16 * restrict q_qjl,
        const uint8_t * restrict k_tq3_qjl, uint32_t n) {
    assert((n & 127u) == 0u && n >= 128u);

    const HVX_Vector vlut2      = hvx_vmem(hvx_tq2_lloyd_fp16_lut);
    const HVX_Vector ctrl_rep16 = hvx_vmem(hvx_tq_ctrl_rep16);
    const HVX_Vector v_bit16    = hvx_vmem(hvx_tq_bit16_mask);
    const HVX_Vector v_one_f16  = Q6_Vh_vsplat_R(0x3C00);
    const HVX_Vector zero       = Q6_V_vzero();

    if (n == 256u) {
        // ONE single 128B HVX load brings mse2[0..63] + qjl1[64..95] + {sigma, gamma_pi}[96..99]!
        // Compute HVX dot sums BEFORE extracting scalar header (eliminates vextract-to-branch stall on v85!).
        const HVX_Vector     v_row = *(const HVX_UVector *) k_tq3_qjl;
        const HVX_VectorPair lo_p  = hvx_tq_unpack_2bit_256(v_row);
        const HVX_VectorPair p0    = Q6_Wh_vlut16_VbVhR(Q6_V_lo_W(lo_p), vlut2, 0);
        const HVX_VectorPair p1    = Q6_Wh_vlut16_VbVhR(Q6_V_hi_W(lo_p), vlut2, 0);

        HVX_VectorPair m0 = Q6_W_vcombine_VV(zero, zero);
        HVX_VectorPair m1 = Q6_W_vcombine_VV(zero, zero);
        m0 = hvx_vec_mpyacc_f32_f16(m0, *(const HVX_UVector *) (q_rot +   0u), Q6_V_lo_W(p0));
        m1 = hvx_vec_mpyacc_f32_f16(m1, *(const HVX_UVector *) (q_rot +  64u), Q6_V_hi_W(p0));
        m0 = hvx_vec_mpyacc_f32_f16(m0, *(const HVX_UVector *) (q_rot + 128u), Q6_V_lo_W(p1));
        m1 = hvx_vec_mpyacc_f32_f16(m1, *(const HVX_UVector *) (q_rot + 192u), Q6_V_hi_W(p1));
        const HVX_Vector m_sum = hvx_vec_add_f32_f32(
            hvx_vec_add_f32_f32(Q6_V_lo_W(m0), Q6_V_hi_W(m0)),
            hvx_vec_add_f32_f32(Q6_V_lo_W(m1), Q6_V_hi_W(m1)));

        HVX_VectorPair q0 = Q6_W_vcombine_VV(zero, zero);
        HVX_VectorPair q1 = Q6_W_vcombine_VV(zero, zero);
        hvx_tq_qjl_acc128_f16(&q0, &q1, q_qjl +   0u, Q6_V_vror_VR(v_row, 64), ctrl_rep16, v_bit16, v_one_f16, zero);
        hvx_tq_qjl_acc128_f16(&q0, &q1, q_qjl + 128u, Q6_V_vror_VR(v_row, 80), ctrl_rep16, v_bit16, v_one_f16, zero);
        const HVX_Vector q_sum = hvx_vec_add_f32_f32(
            hvx_vec_add_f32_f32(Q6_V_lo_W(q0), Q6_V_hi_W(q0)),
            hvx_vec_add_f32_f32(Q6_V_lo_W(q1), Q6_V_hi_W(q1)));

        const uint32_t hdr    = (uint32_t) Q6_R_vextract_VR(v_row, 96);
        const float    sigma  = hvx_tq_fp16_bits_to_f32((uint16_t) (hdr & 0xFFFFu));
        const float    gam_pi = hvx_tq_fp16_bits_to_f32((uint16_t) (hdr >> 16));
        const HVX_Vector comb = hvx_vec_add_f32_f32(
            hvx_vec_mul_f32_f32(m_sum, hvx_vec_splat_f32(sigma)),
            hvx_vec_mul_f32_f32(q_sum, hvx_vec_splat_f32(gam_pi)));
        return hvx_tq_extract_f32_0(hvx_vec_reduce_sum_f32(comb));
    }

    if (n == 128u) {
        const HVX_Vector     v_row = *(const HVX_UVector *) k_tq3_qjl;
        const HVX_VectorPair p0    = Q6_Wh_vlut16_VbVhR(hvx_tq_unpack_2bit_128(v_row), vlut2, 0);
        HVX_VectorPair m0 = Q6_W_vcombine_VV(zero, zero);
        m0 = hvx_vec_mpyacc_f32_f16(m0, *(const HVX_UVector *) (q_rot +  0u), Q6_V_lo_W(p0));
        m0 = hvx_vec_mpyacc_f32_f16(m0, *(const HVX_UVector *) (q_rot + 64u), Q6_V_hi_W(p0));
        const HVX_Vector m_sum = hvx_vec_add_f32_f32(Q6_V_lo_W(m0), Q6_V_hi_W(m0));

        HVX_VectorPair q0 = Q6_W_vcombine_VV(zero, zero);
        HVX_VectorPair q1 = Q6_W_vcombine_VV(zero, zero);
        hvx_tq_qjl_acc128_f16(&q0, &q1, q_qjl, Q6_V_vror_VR(v_row, 32), ctrl_rep16, v_bit16, v_one_f16, zero);
        const HVX_Vector q_sum = hvx_vec_add_f32_f32(
            hvx_vec_add_f32_f32(Q6_V_lo_W(q0), Q6_V_hi_W(q0)),
            hvx_vec_add_f32_f32(Q6_V_lo_W(q1), Q6_V_hi_W(q1)));

        const uint32_t hdr    = (uint32_t) Q6_R_vextract_VR(v_row, 48);
        const float    sigma  = hvx_tq_fp16_bits_to_f32((uint16_t) (hdr & 0xFFFFu));
        const float    gam_pi = hvx_tq_fp16_bits_to_f32((uint16_t) (hdr >> 16));
        const HVX_Vector comb = hvx_vec_add_f32_f32(
            hvx_vec_mul_f32_f32(m_sum, hvx_vec_splat_f32(sigma)),
            hvx_vec_mul_f32_f32(q_sum, hvx_vec_splat_f32(gam_pi)));
        return hvx_tq_extract_f32_0(hvx_vec_reduce_sum_f32(comb));
    }

    const HVX_Vector v_hdr        = *(const HVX_UVector *) (k_tq3_qjl + (3u * n >> 3));
    const uint32_t   hdr          = (uint32_t) Q6_R_vextract_VR(v_hdr, 0);
    const float      sigma        = hvx_tq_fp16_bits_to_f32((uint16_t) (hdr & 0xFFFFu));
    const uint16_t   gamma_pi_u16 = (uint16_t) (hdr >> 16);
    const uint8_t *  mse2_in      = k_tq3_qjl;
    const uint8_t *  qjl1_in      = k_tq3_qjl + (n >> 2);

    float mse_dot = 0.0f;
    if (sigma != 0.0f) {
        HVX_VectorPair acc0 = Q6_W_vcombine_VV(zero, zero);
        HVX_VectorPair acc1 = Q6_W_vcombine_VV(zero, zero);
        uint32_t i = 0u;
        for (; i + 256u <= n; i += 256u) {
            const HVX_VectorPair lo_p = hvx_tq_unpack_2bit_256(*(const HVX_UVector *) (mse2_in + (i >> 2)));
            const HVX_VectorPair p0   = Q6_Wh_vlut16_VbVhR(Q6_V_lo_W(lo_p), vlut2, 0);
            const HVX_VectorPair p1   = Q6_Wh_vlut16_VbVhR(Q6_V_hi_W(lo_p), vlut2, 0);

            acc0 = hvx_vec_mpyacc_f32_f16(acc0, *(const HVX_UVector *) (q_rot + i +   0u), Q6_V_lo_W(p0));
            acc1 = hvx_vec_mpyacc_f32_f16(acc1, *(const HVX_UVector *) (q_rot + i +  64u), Q6_V_hi_W(p0));
            acc0 = hvx_vec_mpyacc_f32_f16(acc0, *(const HVX_UVector *) (q_rot + i + 128u), Q6_V_lo_W(p1));
            acc1 = hvx_vec_mpyacc_f32_f16(acc1, *(const HVX_UVector *) (q_rot + i + 192u), Q6_V_hi_W(p1));
        }
        if (i < n) {
            const HVX_VectorPair p0 = Q6_Wh_vlut16_VbVhR(hvx_tq_unpack_2bit_128(*(const HVX_UVector *) (mse2_in + (i >> 2))), vlut2, 0);
            acc0 = hvx_vec_mpyacc_f32_f16(acc0, *(const HVX_UVector *) (q_rot + i +  0u), Q6_V_lo_W(p0));
            acc1 = hvx_vec_mpyacc_f32_f16(acc1, *(const HVX_UVector *) (q_rot + i + 64u), Q6_V_hi_W(p0));
        }
        HVX_Vector sum_v = hvx_vec_add_f32_f32(
            hvx_vec_add_f32_f32(Q6_V_lo_W(acc0), Q6_V_hi_W(acc0)),
            hvx_vec_add_f32_f32(Q6_V_lo_W(acc1), Q6_V_hi_W(acc1)));
        mse_dot = sigma * hvx_tq_extract_f32_0(hvx_vec_reduce_sum_f32(sum_v));
    }

    return mse_dot + hvx_tq_qjl_dot_f16(q_qjl, qjl1_in, gamma_pi_u16, n);
}

// ----------------------------------------------------------------------------
// 5. TurboQuant-4bit_prod (3-bit MSE + 1-bit QJL, 4.125 b/v @ d=256)
//    Layout: lo2[n/4] + hi1[n/8] + qjl1[n/8] + {sigma, gamma_pi}[4]
// ----------------------------------------------------------------------------

static __attribute__((noinline, unused)) void hvx_tq4_qjl_quantize_row_f32(
        uint8_t * restrict dst, const float * restrict src,
        const uint32_t * restrict qjl_sign_mask, float * restrict scratch_f32, uint32_t n) {
    assert(n >= 128u && (n & (n - 1u)) == 0u);
    assert((((uintptr_t) scratch_f32) & 127u) == 0u);
    if (n < 128u || (n & (n - 1u)) != 0u) {
        return;
    }

    uint16_t sig_u16 = 0u;
    const float inv  = hvx_tq_row_rms_f32(src, n, &sig_u16);

    uint8_t * restrict lo2_out  = dst;
    uint8_t * restrict hi1_out  = dst + (n >> 2);
    uint8_t * restrict qjl1_out = dst + (3u * n >> 3);

    const HVX_Vector v_inv   = hvx_vec_splat_f32(inv);
    const HVX_Vector v_scale = Q6_Vh_vsplat_R((int32_t) (int16_t) sig_u16);
    const HVX_Vector vlut3   = hvx_vmem(hvx_tq3_lloyd_fp16_lut);
    const HVX_Vector v_bit8  = hvx_vmem(hvx_tq_bit8_mask);
    const HVX_Vector zero    = Q6_V_vzero();

    for (uint32_t i = 0u; i < n; i += 128u) {
        const HVX_Vector y0 = *(const HVX_UVector *) (src + i +  0u);
        const HVX_Vector y1 = *(const HVX_UVector *) (src + i + 32u);
        const HVX_Vector y2 = *(const HVX_UVector *) (src + i + 64u);
        const HVX_Vector y3 = *(const HVX_UVector *) (src + i + 96u);

        const HVX_Vector h0 = hvx_vec_f32_to_f16(hvx_vec_mul_f32_f32(y0, v_inv), hvx_vec_mul_f32_f32(y1, v_inv));
        const HVX_Vector h1 = hvx_vec_f32_to_f16(hvx_vec_mul_f32_f32(y2, v_inv), hvx_vec_mul_f32_f32(y3, v_inv));

        const HVX_Vector m0 = hvx_tq3_mag64_hf(h0);
        const HVX_Vector m1 = hvx_tq3_mag64_hf(h1);
        hvx_vec_store_u(lo2_out + (i >> 2), 32u, hvx_tq_pack_2bit_128(m0, m1));

        const HVX_VectorPred qn0 = Q6_Q_vcmp_gt_VhfVhf(zero, h0);
        const HVX_VectorPred qn1 = Q6_Q_vcmp_gt_VhfVhf(zero, h1);
        const HVX_Vector s128    = Q6_Vb_vshuffe_VbVb(Q6_V_vand_QR(qn1, 0x00FF00FF), Q6_V_vand_QR(qn0, 0x00FF00FF));
        hvx_vec_store_u(hi1_out + (i >> 3), 16u, hvx_tq_pack_128bits(s128, v_bit8));

        const HVX_Vector c0 = Q6_V_vandor_VQR(m0, qn0, 0x00040004);
        const HVX_Vector c1 = Q6_V_vandor_VQR(m1, qn1, 0x00040004);
        const HVX_VectorPair lut = Q6_Wh_vlut16_VbVhR(Q6_Vb_vshuffe_VbVb(c1, c0), vlut3, 0);
        const HVX_VectorPair f01 = hvx_vec_f16_to_f32(hvx_vec_mul_f16_f16(Q6_V_lo_W(lut), v_scale));
        const HVX_VectorPair f23 = hvx_vec_f16_to_f32(hvx_vec_mul_f16_f16(Q6_V_hi_W(lut), v_scale));

        HVX_Vector * v_scr = (HVX_Vector *) (scratch_f32 + i);
        v_scr[0] = Q6_V_vxor_VV(hvx_vec_sub_f32_f32(y0, Q6_V_lo_W(f01)), *(const HVX_UVector *) (qjl_sign_mask + i +  0u));
        v_scr[1] = Q6_V_vxor_VV(hvx_vec_sub_f32_f32(y1, Q6_V_hi_W(f01)), *(const HVX_UVector *) (qjl_sign_mask + i + 32u));
        v_scr[2] = Q6_V_vxor_VV(hvx_vec_sub_f32_f32(y2, Q6_V_lo_W(f23)), *(const HVX_UVector *) (qjl_sign_mask + i + 64u));
        v_scr[3] = Q6_V_vxor_VV(hvx_vec_sub_f32_f32(y3, Q6_V_hi_W(f23)), *(const HVX_UVector *) (qjl_sign_mask + i + 96u));
    }

    hvx_fwht_blocks_f32_inplace((uint8_t *) scratch_f32, n, n);

    uint16_t gamma_pi_u16 = 0u;
    hvx_tq_qjl_encode_f32(qjl1_out, &gamma_pi_u16, scratch_f32, n);
    const uint32_t hdr_u32 = ((uint32_t) gamma_pi_u16 << 16) | (uint32_t) sig_u16;
    hvx_vec_store_u(dst + (n >> 1), 4u, Q6_V_vsplat_R((int32_t) hdr_u32));
}

static __attribute__((noinline, unused)) float hvx_tq4_qjl_dot_f16(
        const __fp16 * restrict q_rot, const __fp16 * restrict q_qjl,
        const uint8_t * restrict k_tq4_qjl, uint32_t n) {
    assert((n & 127u) == 0u && n >= 128u);

    const HVX_Vector vlut3      = hvx_vmem(hvx_tq3_lloyd_fp16_lut);
    const HVX_Vector ctrl_rep8  = hvx_vmem(hvx_tq_ctrl_rep8);
    const HVX_Vector v_bit8     = hvx_vmem(hvx_tq_bit8_mask);
    const HVX_Vector ctrl_rep16 = hvx_vmem(hvx_tq_ctrl_rep16);
    const HVX_Vector v_bit16    = hvx_vmem(hvx_tq_bit16_mask);
    const HVX_Vector v_one_f16  = Q6_Vh_vsplat_R(0x3C00);
    const HVX_Vector zero       = Q6_V_vzero();

    if (n == 256u) {
        const HVX_Vector     v_row  = *(const HVX_UVector *) k_tq4_qjl;
        const HVX_Vector     v_hdr  = *(const HVX_UVector *) (k_tq4_qjl + 128u);
        const uint32_t       hdr    = (uint32_t) Q6_R_vextract_VR(v_hdr, 0);
        const float          sigma  = hvx_tq_fp16_bits_to_f32((uint16_t) (hdr & 0xFFFFu));
        const float          gam_pi = hvx_tq_fp16_bits_to_f32((uint16_t) (hdr >> 16));
        const HVX_VectorPair lo_p   = hvx_tq_unpack_2bit_256(v_row);
        const HVX_Vector     v_rep0 = Q6_V_vdelta_VV(Q6_V_vror_VR(v_row, 64), ctrl_rep8);
        const HVX_Vector     v_rep1 = Q6_V_vdelta_VV(Q6_V_vror_VR(v_row, 80), ctrl_rep8);
        const HVX_Vector     idx0   = Q6_V_vandor_VQR(Q6_V_lo_W(lo_p),
            Q6_Q_vcmp_eq_VbVb(Q6_V_vand_VV(v_rep0, v_bit8), v_bit8), 0x04040404);
        const HVX_Vector     idx1   = Q6_V_vandor_VQR(Q6_V_hi_W(lo_p),
            Q6_Q_vcmp_eq_VbVb(Q6_V_vand_VV(v_rep1, v_bit8), v_bit8), 0x04040404);
        const HVX_VectorPair p0     = Q6_Wh_vlut16_VbVhR(idx0, vlut3, 0);
        const HVX_VectorPair p1     = Q6_Wh_vlut16_VbVhR(idx1, vlut3, 0);

        HVX_VectorPair m0 = Q6_W_vcombine_VV(zero, zero);
        HVX_VectorPair m1 = Q6_W_vcombine_VV(zero, zero);
        m0 = hvx_vec_mpyacc_f32_f16(m0, *(const HVX_UVector *) (q_rot +   0u), Q6_V_lo_W(p0));
        m1 = hvx_vec_mpyacc_f32_f16(m1, *(const HVX_UVector *) (q_rot +  64u), Q6_V_hi_W(p0));
        m0 = hvx_vec_mpyacc_f32_f16(m0, *(const HVX_UVector *) (q_rot + 128u), Q6_V_lo_W(p1));
        m1 = hvx_vec_mpyacc_f32_f16(m1, *(const HVX_UVector *) (q_rot + 192u), Q6_V_hi_W(p1));
        const HVX_Vector m_sum = hvx_vec_add_f32_f32(
            hvx_vec_add_f32_f32(Q6_V_lo_W(m0), Q6_V_hi_W(m0)),
            hvx_vec_add_f32_f32(Q6_V_lo_W(m1), Q6_V_hi_W(m1)));

        HVX_VectorPair q0 = Q6_W_vcombine_VV(zero, zero);
        HVX_VectorPair q1 = Q6_W_vcombine_VV(zero, zero);
        hvx_tq_qjl_acc128_f16(&q0, &q1, q_qjl +   0u, Q6_V_vror_VR(v_row, 96),  ctrl_rep16, v_bit16, v_one_f16, zero);
        hvx_tq_qjl_acc128_f16(&q0, &q1, q_qjl + 128u, Q6_V_vror_VR(v_row, 112), ctrl_rep16, v_bit16, v_one_f16, zero);
        const HVX_Vector q_sum = hvx_vec_add_f32_f32(
            hvx_vec_add_f32_f32(Q6_V_lo_W(q0), Q6_V_hi_W(q0)),
            hvx_vec_add_f32_f32(Q6_V_lo_W(q1), Q6_V_hi_W(q1)));

        const HVX_Vector comb = hvx_vec_add_f32_f32(
            hvx_vec_mul_f32_f32(m_sum, hvx_vec_splat_f32(sigma)),
            hvx_vec_mul_f32_f32(q_sum, hvx_vec_splat_f32(gam_pi)));
        return hvx_tq_extract_f32_0(hvx_vec_reduce_sum_f32(comb));
    }

    if (n == 128u) {
        const HVX_Vector     v_row  = *(const HVX_UVector *) k_tq4_qjl;
        const uint32_t       hdr    = (uint32_t) Q6_R_vextract_VR(v_row, 64);
        const float          sigma  = hvx_tq_fp16_bits_to_f32((uint16_t) (hdr & 0xFFFFu));
        const float          gam_pi = hvx_tq_fp16_bits_to_f32((uint16_t) (hdr >> 16));
        const HVX_Vector     lo_0   = hvx_tq_unpack_2bit_128(v_row);
        const HVX_Vector     v_rep  = Q6_V_vdelta_VV(Q6_V_vror_VR(v_row, 32), ctrl_rep8);
        const HVX_Vector     idx0   = Q6_V_vandor_VQR(lo_0,
            Q6_Q_vcmp_eq_VbVb(Q6_V_vand_VV(v_rep, v_bit8), v_bit8), 0x04040404);
        const HVX_VectorPair p0     = Q6_Wh_vlut16_VbVhR(idx0, vlut3, 0);

        HVX_VectorPair m0 = Q6_W_vcombine_VV(zero, zero);
        m0 = hvx_vec_mpyacc_f32_f16(m0, *(const HVX_UVector *) (q_rot +  0u), Q6_V_lo_W(p0));
        m0 = hvx_vec_mpyacc_f32_f16(m0, *(const HVX_UVector *) (q_rot + 64u), Q6_V_hi_W(p0));
        const HVX_Vector m_sum = hvx_vec_add_f32_f32(Q6_V_lo_W(m0), Q6_V_hi_W(m0));

        HVX_VectorPair q0 = Q6_W_vcombine_VV(zero, zero);
        HVX_VectorPair q1 = Q6_W_vcombine_VV(zero, zero);
        hvx_tq_qjl_acc128_f16(&q0, &q1, q_qjl, Q6_V_vror_VR(v_row, 48), ctrl_rep16, v_bit16, v_one_f16, zero);
        const HVX_Vector q_sum = hvx_vec_add_f32_f32(
            hvx_vec_add_f32_f32(Q6_V_lo_W(q0), Q6_V_hi_W(q0)),
            hvx_vec_add_f32_f32(Q6_V_lo_W(q1), Q6_V_hi_W(q1)));

        const HVX_Vector comb = hvx_vec_add_f32_f32(
            hvx_vec_mul_f32_f32(m_sum, hvx_vec_splat_f32(sigma)),
            hvx_vec_mul_f32_f32(q_sum, hvx_vec_splat_f32(gam_pi)));
        return hvx_tq_extract_f32_0(hvx_vec_reduce_sum_f32(comb));
    }

    const HVX_Vector v_hdr        = *(const HVX_UVector *) (k_tq4_qjl + (n >> 1));
    const uint32_t   hdr          = (uint32_t) Q6_R_vextract_VR(v_hdr, 0);
    const float      sigma        = hvx_tq_fp16_bits_to_f32((uint16_t) (hdr & 0xFFFFu));
    const uint16_t   gamma_pi_u16 = (uint16_t) (hdr >> 16);
    const uint8_t *  lo2_in       = k_tq4_qjl;
    const uint8_t *  hi1_in       = k_tq4_qjl + (n >> 2);
    const uint8_t *  qjl1_in      = k_tq4_qjl + (3u * n >> 3);

    float mse_dot = 0.0f;
    if (sigma != 0.0f) {
        HVX_VectorPair acc0 = Q6_W_vcombine_VV(zero, zero);
        HVX_VectorPair acc1 = Q6_W_vcombine_VV(zero, zero);
        uint32_t i = 0u;
        for (; i + 256u <= n; i += 256u) {
            const HVX_VectorPair lo_p     = hvx_tq_unpack_2bit_256(*(const HVX_UVector *) (lo2_in + (i >> 2)));
            const HVX_Vector     v_hi_raw = *(const HVX_UVector *) (hi1_in + (i >> 3));
            const HVX_Vector     v_rep0   = Q6_V_vdelta_VV(v_hi_raw, ctrl_rep8);
            const HVX_Vector     v_rep1   = Q6_V_vdelta_VV(Q6_V_vror_VR(v_hi_raw, 16), ctrl_rep8);

            const HVX_Vector idx0 = Q6_V_vandor_VQR(Q6_V_lo_W(lo_p),
                Q6_Q_vcmp_eq_VbVb(Q6_V_vand_VV(v_rep0, v_bit8), v_bit8), 0x04040404);
            const HVX_Vector idx1 = Q6_V_vandor_VQR(Q6_V_hi_W(lo_p),
                Q6_Q_vcmp_eq_VbVb(Q6_V_vand_VV(v_rep1, v_bit8), v_bit8), 0x04040404);

            const HVX_VectorPair p0 = Q6_Wh_vlut16_VbVhR(idx0, vlut3, 0);
            const HVX_VectorPair p1 = Q6_Wh_vlut16_VbVhR(idx1, vlut3, 0);

            acc0 = hvx_vec_mpyacc_f32_f16(acc0, *(const HVX_UVector *) (q_rot + i +   0u), Q6_V_lo_W(p0));
            acc1 = hvx_vec_mpyacc_f32_f16(acc1, *(const HVX_UVector *) (q_rot + i +  64u), Q6_V_hi_W(p0));
            acc0 = hvx_vec_mpyacc_f32_f16(acc0, *(const HVX_UVector *) (q_rot + i + 128u), Q6_V_lo_W(p1));
            acc1 = hvx_vec_mpyacc_f32_f16(acc1, *(const HVX_UVector *) (q_rot + i + 192u), Q6_V_hi_W(p1));
        }
        if (i < n) {
            const HVX_Vector lo_0  = hvx_tq_unpack_2bit_128(*(const HVX_UVector *) (lo2_in + (i >> 2)));
            const HVX_Vector v_rep = Q6_V_vdelta_VV(*(const HVX_UVector *) (hi1_in + (i >> 3)), ctrl_rep8);
            const HVX_Vector idx0  = Q6_V_vandor_VQR(lo_0,
                Q6_Q_vcmp_eq_VbVb(Q6_V_vand_VV(v_rep, v_bit8), v_bit8), 0x04040404);
            const HVX_VectorPair p0 = Q6_Wh_vlut16_VbVhR(idx0, vlut3, 0);

            acc0 = hvx_vec_mpyacc_f32_f16(acc0, *(const HVX_UVector *) (q_rot + i +  0u), Q6_V_lo_W(p0));
            acc1 = hvx_vec_mpyacc_f32_f16(acc1, *(const HVX_UVector *) (q_rot + i + 64u), Q6_V_hi_W(p0));
        }
        HVX_Vector sum_v = hvx_vec_add_f32_f32(
            hvx_vec_add_f32_f32(Q6_V_lo_W(acc0), Q6_V_hi_W(acc0)),
            hvx_vec_add_f32_f32(Q6_V_lo_W(acc1), Q6_V_hi_W(acc1)));
        mse_dot = sigma * hvx_tq_extract_f32_0(hvx_vec_reduce_sum_f32(sum_v));
    }

    return mse_dot + hvx_tq_qjl_dot_f16(q_qjl, qjl1_in, gamma_pi_u16, n);
}

// ============================================================================
// 6. GGML Block-128 KV-Cache Kernels (GGML_TYPE_TQ4_0 = 66B/128, TQ3_0 = 50B/128)
//    Exact bit-for-bit parity with quantize_row_tq{4,3}_0_ref / dequantize_row_tq{4,3}_0.
//    Used by FlashAttention (HVX/HMX/QSA), SET_ROWS, ROPE+SET_ROWS, CPY, GET_ROWS.
// ============================================================================

// Inline decode of one block_tq4_0 (66 B: qs[0..63] + d[64..65]) in bytes [0..65] of v0.
static inline void hvx_tq4_dequant_blk128_vec(
        HVX_Vector v0, HVX_Vector vlut, HVX_Vector ctrl_s32, HVX_Vector mask_0f,
        HVX_Vector * out0, HVX_Vector * out1) {
    const HVX_Vector     sc = Q6_V_vdelta_VV(v0, ctrl_s32);
    const HVX_VectorPair sh = Q6_W_vshuff_VVR(Q6_Vub_vlsr_VubR(v0, 4), Q6_V_vand_VV(v0, mask_0f), -1);
    const HVX_VectorPair p  = Q6_Wh_vlut16_VbVhR(Q6_V_lo_W(sh), vlut, 0);
    *out0 = hvx_vec_mul_f16_f16(Q6_V_lo_W(p), sc);
    *out1 = hvx_vec_mul_f16_f16(Q6_V_hi_W(p), sc);
}

// Inline decode of one block_tq3_0 (50 B: lo2[0..31] + hi1[32..47] + d[48..49]) in bytes [0..49] of v0.
static inline void hvx_tq3_dequant_blk128_vec(
        HVX_Vector v0, HVX_Vector vlut, HVX_Vector ctrl_s24, HVX_Vector ctrl_rep8, HVX_Vector v_bit8,
        HVX_Vector * out0, HVX_Vector * out1) {
    const HVX_Vector     sc    = Q6_V_vdelta_VV(v0, ctrl_s24);
    const HVX_Vector     lo_0  = hvx_tq_unpack_2bit_128(v0);
    const HVX_Vector     v_rep = Q6_V_vdelta_VV(Q6_V_vror_VR(v0, 32), ctrl_rep8);
    const HVX_Vector     idx0  = Q6_V_vandor_VQR(lo_0,
        Q6_Q_vcmp_eq_VbVb(Q6_V_vand_VV(v_rep, v_bit8), v_bit8), 0x04040404);
    const HVX_VectorPair p     = Q6_Wh_vlut16_VbVhR(idx0, vlut, 0);
    *out0 = hvx_vec_mul_f16_f16(Q6_V_lo_W(p), sc);
    *out1 = hvx_vec_mul_f16_f16(Q6_V_hi_W(p), sc);
}

// Quantize F32 row (n % 128 == 0) into contiguous GGML block_tq4_0 blocks (66 B / 128 elems).
static __attribute__((noinline, unused)) void hvx_quantize_row_tq4_0_f32(
        uint8_t * restrict dst, const float * restrict src, uint32_t n) {
    assert((n & 127u) == 0u && n >= 128u);
    const uint32_t nb = n >> 7;
    for (uint32_t b = 0u; b < nb; ++b) {
        hvx_tq4_quantize_row_f32(dst + (size_t) b * sizeof(block_tq4_0), src + (size_t) b * 128u, 128u);
    }
}

// Quantize F32 row (n % 128 == 0) into contiguous GGML block_tq3_0 blocks (50 B / 128 elems).
static __attribute__((noinline, unused)) void hvx_quantize_row_tq3_0_f32(
        uint8_t * restrict dst, const float * restrict src, uint32_t n) {
    assert((n & 127u) == 0u && n >= 128u);
    const uint32_t nb = n >> 7;
    for (uint32_t b = 0u; b < nb; ++b) {
        hvx_tq3_quantize_row_f32(dst + (size_t) b * sizeof(block_tq3_0), src + (size_t) b * 128u, 128u);
    }
}

// In-place VTCM multi-row dequantizer: GGML block_tq4_0 -> FP16 (row_stride >= 2*n, 128B aligned).
static __attribute__((noinline, unused)) void hvx_dequantize_block_tq4_0_f16(
        uint8_t * base, size_t row_stride, uint32_t nrows, uint32_t n) {
    assert((((uintptr_t) base) & 127u) == 0u);
    assert((row_stride & 127u) == 0u);
    assert((n & 127u) == 0u && n >= 128u);

    const HVX_Vector vlut     = hvx_vmem(hvx_tq4_lloyd_fp16_lut);
    const HVX_Vector ctrl_s32 = hvx_vmem(hvx_tq_ctrl_splat_h32);
    const HVX_Vector mask_0f  = Q6_Vb_vsplat_R(0x0F);

    if (n == 256u) {
        uint32_t r = 0u;
        for (; r + 1u < nrows; r += 2u) {
            HVX_Vector * p0 = (HVX_Vector *) (base + (size_t) r * row_stride);
            HVX_Vector * p1 = (HVX_Vector *) (base + (size_t) (r + 1u) * row_stride);
            const HVX_Vector w0a = p0[0], w1a = p0[1];
            const HVX_Vector w0b = p1[0], w1b = p1[1];
            HVX_Vector a0, a1, b0, b1;
            hvx_tq4_dequant_blk128_vec(w0a, vlut, ctrl_s32, mask_0f, &a0, &a1);
            hvx_tq4_dequant_blk128_vec(w0b, vlut, ctrl_s32, mask_0f, &b0, &b1);
            p0[0] = a0; p0[1] = a1;
            p1[0] = b0; p1[1] = b1;
            hvx_tq4_dequant_blk128_vec(Q6_V_valign_VVR(w1a, w0a, 66), vlut, ctrl_s32, mask_0f, &a0, &a1);
            hvx_tq4_dequant_blk128_vec(Q6_V_valign_VVR(w1b, w0b, 66), vlut, ctrl_s32, mask_0f, &b0, &b1);
            p0[2] = a0; p0[3] = a1;
            p1[2] = b0; p1[3] = b1;
        }
        if (r < nrows) {
            HVX_Vector * p0 = (HVX_Vector *) (base + (size_t) r * row_stride);
            const HVX_Vector w0 = p0[0], w1 = p0[1];
            HVX_Vector a0, a1, b0, b1;
            hvx_tq4_dequant_blk128_vec(w0, vlut, ctrl_s32, mask_0f, &a0, &a1);
            hvx_tq4_dequant_blk128_vec(Q6_V_valign_VVR(w1, w0, 66), vlut, ctrl_s32, mask_0f, &b0, &b1);
            p0[0] = a0; p0[1] = a1; p0[2] = b0; p0[3] = b1;
        }
        return;
    }

    if (n == 128u) {
        uint32_t r = 0u;
        for (; r + 1u < nrows; r += 2u) {
            HVX_Vector * p0 = (HVX_Vector *) (base + (size_t) r * row_stride);
            HVX_Vector * p1 = (HVX_Vector *) (base + (size_t) (r + 1u) * row_stride);
            const HVX_Vector w0a = p0[0];
            const HVX_Vector w0b = p1[0];
            HVX_Vector a0, a1, b0, b1;
            hvx_tq4_dequant_blk128_vec(w0a, vlut, ctrl_s32, mask_0f, &a0, &a1);
            hvx_tq4_dequant_blk128_vec(w0b, vlut, ctrl_s32, mask_0f, &b0, &b1);
            p0[0] = a0; p0[1] = a1;
            p1[0] = b0; p1[1] = b1;
        }
        if (r < nrows) {
            HVX_Vector * p0 = (HVX_Vector *) (base + (size_t) r * row_stride);
            HVX_Vector a0, a1;
            hvx_tq4_dequant_blk128_vec(p0[0], vlut, ctrl_s32, mask_0f, &a0, &a1);
            p0[0] = a0; p0[1] = a1;
        }
        return;
    }

    // General n = 128 * nb (nb >= 3): iterate backwards so in-place writes never overlap unread blocks.
    const int nb = (int) (n >> 7);
    for (uint32_t r = 0u; r < nrows; ++r) {
        uint8_t *    row = base + (size_t) r * row_stride;
        HVX_Vector * dst = (HVX_Vector *) row;
        for (int b = nb - 1; b >= 0; --b) {
            const HVX_Vector v0 = *(const HVX_UVector *) (row + (size_t) b * sizeof(block_tq4_0));
            HVX_Vector a0, a1;
            hvx_tq4_dequant_blk128_vec(v0, vlut, ctrl_s32, mask_0f, &a0, &a1);
            dst[2 * b + 0] = a0;
            dst[2 * b + 1] = a1;
        }
    }
}

// In-place VTCM multi-row dequantizer: GGML block_tq3_0 -> FP16 (row_stride >= 2*n, 128B aligned).
// For BOTH n=128 (50 B) and n=256 (100 B), each row is decoded from ONE SINGLE aligned 128B HVX load!
static __attribute__((noinline, unused)) void hvx_dequantize_block_tq3_0_f16(
        uint8_t * base, size_t row_stride, uint32_t nrows, uint32_t n) {
    assert((((uintptr_t) base) & 127u) == 0u);
    assert((row_stride & 127u) == 0u);
    assert((n & 127u) == 0u && n >= 128u);

    const HVX_Vector vlut      = hvx_vmem(hvx_tq3_lloyd_fp16_lut);
    const HVX_Vector ctrl_s24  = hvx_vmem(hvx_tq_ctrl_splat_h24);
    const HVX_Vector ctrl_rep8 = hvx_vmem(hvx_tq_ctrl_rep8);
    const HVX_Vector v_bit8    = hvx_vmem(hvx_tq_bit8_mask);

    if (n == 256u) {
        for (uint32_t r = 0u; r < nrows; ++r) {
            HVX_Vector *     p0 = (HVX_Vector *) (base + (size_t) r * row_stride);
            const HVX_Vector w0 = p0[0];
            HVX_Vector a0, a1, b0, b1;
            hvx_tq3_dequant_blk128_vec(w0, vlut, ctrl_s24, ctrl_rep8, v_bit8, &a0, &a1);
            hvx_tq3_dequant_blk128_vec(Q6_V_vror_VR(w0, 50), vlut, ctrl_s24, ctrl_rep8, v_bit8, &b0, &b1);
            p0[0] = a0; p0[1] = a1; p0[2] = b0; p0[3] = b1;
        }
        return;
    }

    if (n == 128u) {
        for (uint32_t r = 0u; r < nrows; ++r) {
            HVX_Vector *     p0 = (HVX_Vector *) (base + (size_t) r * row_stride);
            const HVX_Vector w0 = p0[0];
            HVX_Vector a0, a1;
            hvx_tq3_dequant_blk128_vec(w0, vlut, ctrl_s24, ctrl_rep8, v_bit8, &a0, &a1);
            p0[0] = a0; p0[1] = a1;
        }
        return;
    }

    // General n = 128 * nb (nb >= 3): iterate backwards so in-place writes never overlap unread blocks.
    const int nb = (int) (n >> 7);
    for (uint32_t r = 0u; r < nrows; ++r) {
        uint8_t *    row = base + (size_t) r * row_stride;
        HVX_Vector * dst = (HVX_Vector *) row;
        for (int b = nb - 1; b >= 0; --b) {
            const HVX_Vector v0 = *(const HVX_UVector *) (row + (size_t) b * sizeof(block_tq3_0));
            HVX_Vector a0, a1;
            hvx_tq3_dequant_blk128_vec(v0, vlut, ctrl_s24, ctrl_rep8, v_bit8, &a0, &a1);
            dst[2 * b + 0] = a0;
            dst[2 * b + 1] = a1;
        }
    }
}

// Flat row dequantizer: GGML block_tq4_0 -> F32 (bounds-safe tail copy for arbitrary src buffers).
static __attribute__((noinline, unused)) void hvx_dequantize_row_flat_tq4_0_f32(
        float * restrict dst_ptr, const void * restrict src_ptr, uint32_t n) {
    assert((n & 127u) == 0u && n >= 128u);
    const uint8_t *  src      = (const uint8_t *) src_ptr;
    const uint32_t   nb       = n >> 7;
    const HVX_Vector vlut     = hvx_vmem(hvx_tq4_lloyd_fp16_lut);
    const HVX_Vector ctrl_s32 = hvx_vmem(hvx_tq_ctrl_splat_h32);
    const HVX_Vector mask_0f  = Q6_Vb_vsplat_R(0x0F);

    for (uint32_t b = 0u; b < nb; ++b) {
        HVX_Vector v0;
        if ((nb - b) * sizeof(block_tq4_0) >= 128u) {
            v0 = *(const HVX_UVector *) (src + (size_t) b * sizeof(block_tq4_0));
        } else {
            uint8_t tmp[128] __attribute__((aligned(128)));
            memcpy(tmp, src + (size_t) b * sizeof(block_tq4_0), sizeof(block_tq4_0));
            v0 = *(const HVX_Vector *) tmp;
        }
        HVX_Vector h0, h1;
        hvx_tq4_dequant_blk128_vec(v0, vlut, ctrl_s32, mask_0f, &h0, &h1);
        const HVX_VectorPair f01 = hvx_vec_f16_to_f32(h0);
        const HVX_VectorPair f23 = hvx_vec_f16_to_f32(h1);
        *(HVX_UVector *) (dst_ptr + (size_t) b * 128u +  0u) = Q6_V_lo_W(f01);
        *(HVX_UVector *) (dst_ptr + (size_t) b * 128u + 32u) = Q6_V_hi_W(f01);
        *(HVX_UVector *) (dst_ptr + (size_t) b * 128u + 64u) = Q6_V_lo_W(f23);
        *(HVX_UVector *) (dst_ptr + (size_t) b * 128u + 96u) = Q6_V_hi_W(f23);
    }
}

// Flat row dequantizer: GGML block_tq3_0 -> F32 (bounds-safe tail copy for arbitrary src buffers).
static __attribute__((noinline, unused)) void hvx_dequantize_row_flat_tq3_0_f32(
        float * restrict dst_ptr, const void * restrict src_ptr, uint32_t n) {
    assert((n & 127u) == 0u && n >= 128u);
    const uint8_t *  src       = (const uint8_t *) src_ptr;
    const uint32_t   nb        = n >> 7;
    const HVX_Vector vlut      = hvx_vmem(hvx_tq3_lloyd_fp16_lut);
    const HVX_Vector ctrl_s24  = hvx_vmem(hvx_tq_ctrl_splat_h24);
    const HVX_Vector ctrl_rep8 = hvx_vmem(hvx_tq_ctrl_rep8);
    const HVX_Vector v_bit8    = hvx_vmem(hvx_tq_bit8_mask);

    for (uint32_t b = 0u; b < nb; ++b) {
        HVX_Vector v0;
        if ((nb - b) * sizeof(block_tq3_0) >= 128u) {
            v0 = *(const HVX_UVector *) (src + (size_t) b * sizeof(block_tq3_0));
        } else {
            uint8_t tmp[128] __attribute__((aligned(128)));
            memcpy(tmp, src + (size_t) b * sizeof(block_tq3_0), sizeof(block_tq3_0));
            v0 = *(const HVX_Vector *) tmp;
        }
        HVX_Vector h0, h1;
        hvx_tq3_dequant_blk128_vec(v0, vlut, ctrl_s24, ctrl_rep8, v_bit8, &h0, &h1);
        const HVX_VectorPair f01 = hvx_vec_f16_to_f32(h0);
        const HVX_VectorPair f23 = hvx_vec_f16_to_f32(h1);
        *(HVX_UVector *) (dst_ptr + (size_t) b * 128u +  0u) = Q6_V_lo_W(f01);
        *(HVX_UVector *) (dst_ptr + (size_t) b * 128u + 32u) = Q6_V_hi_W(f01);
        *(HVX_UVector *) (dst_ptr + (size_t) b * 128u + 64u) = Q6_V_lo_W(f23);
        *(HVX_UVector *) (dst_ptr + (size_t) b * 128u + 96u) = Q6_V_hi_W(f23);
    }
}

#endif // HVX_TURBOQUANT_H
