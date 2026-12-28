#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

// Pack RGBA8888 rows (with arbitrary row stride >= width * 4) into tightly
// packed RGB888 (width * height * 3 bytes), dropping the alpha channel.
// Uses ARM64 NEON vld4q_u8/vst3q_u8 when available (16 pixels/iteration) with
// a scalar tail for non-multiple-of-16 widths.
static inline void mtmd_rgba_to_rgb_packed(
        const uint8_t * rgba,
        size_t          rgba_stride,
        uint8_t *       rgb,
        int             width,
        int             height) {
    if (!rgba || !rgb || width <= 0 || height <= 0) {
        return;
    }
    const size_t min_stride = static_cast<size_t>(width) * 4u;
    if (rgba_stride < min_stride) {
        return;
    }

    for (int y = 0; y < height; ++y) {
        const uint8_t * src = rgba + static_cast<size_t>(y) * rgba_stride;
        uint8_t *       dst = rgb  + static_cast<size_t>(y) * static_cast<size_t>(width) * 3u;
        int x = 0;

#if defined(__ARM_NEON) || defined(__aarch64__)
        for (; x + 16 <= width; x += 16) {
            const uint8x16x4_t px = vld4q_u8(src);
            uint8x16x3_t out_px;
            out_px.val[0] = px.val[0];
            out_px.val[1] = px.val[1];
            out_px.val[2] = px.val[2];
            vst3q_u8(dst, out_px);
            src += 64;
            dst += 48;
        }
#endif
        for (; x < width; ++x) {
            dst[0] = src[0];
            dst[1] = src[1];
            dst[2] = src[2];
            src += 4;
            dst += 3;
        }
    }
}

// Choose a power-of-2 image decode subsampling factor (1, 2, 4, or 8) that keeps
// at least 2x pixel headroom above the vision encoder's max_pixels budget
// (~1.4x-2.0x linear oversampling before final bicubic resize) while letting
// Android AImageDecoder / libjpeg-turbo use fast DCT-domain IDCT scaling on
// high-resolution (e.g. 12MP+) opaque photos.
static inline int mtmd_choose_decode_sample_size(int src_w, int src_h, int64_t max_pixels) {
    if (src_w <= 0 || src_h <= 0 || max_pixels <= 0) {
        return 1;
    }
    const int64_t target_min_pixels = max_pixels * 2;
    int sample = 1;
    for (int cand : { 2, 4, 8 }) {
        const int sw = src_w / cand;
        const int sh = src_h / cand;
        if (sw < 64 || sh < 64) {
            break;
        }
        if (static_cast<int64_t>(sw) * static_cast<int64_t>(sh) >= target_min_pixels) {
            sample = cand;
        } else {
            break;
        }
    }
    return sample;
}

// Fast bicubic resize on tightly packed RGB888 buffers.
// Precomputes horizontal clamped offsets and 4-tap Lagrange cubic weights once
// per output column and performs the vertical cubic pass once per output pixel
// (eliminating both the upstream 4x redundant vertical loop inside jj=0..3 and
// redundant per-pixel double-precision weight recomputation).
static inline void mtmd_resize_bicubic_rgb_u8(
        const uint8_t * src,
        int             nx,
        int             ny,
        uint8_t *       dst,
        int             target_width,
        int             target_height) {
    if (!src || !dst || nx <= 0 || ny <= 0 || target_width <= 0 || target_height <= 0) {
        return;
    }

    auto clip_idx = [](int idx, int lo, int hi) -> int {
        return idx < lo ? lo : (idx > hi ? hi : idx);
    };

    auto cubic_weights = [](float t, float w[4]) {
        const float t2 = t * t;
        const float t3 = t2 * t;
        w[0] = (-1.0f / 3.0f) * t + 0.5f * t2 - (1.0f / 6.0f) * t3;
        w[2] = t + 0.5f * t2 - 0.5f * t3;
        w[3] = (-1.0f / 6.0f) * t + (1.0f / 6.0f) * t3;
        w[1] = 1.0f - w[0] - w[2] - w[3];
    };

    const float tx = static_cast<float>(nx) / static_cast<float>(target_width);
    const float ty = static_cast<float>(ny) / static_cast<float>(target_height);

    struct ColTap {
        int   o0, o1, o2, o3; // byte offsets within a row (col * 3)
        float w0, w1, w2, w3;
    };
    std::vector<ColTap> cols(static_cast<size_t>(target_width));
    for (int j = 0; j < target_width; ++j) {
        const int   x  = static_cast<int>(tx * j);
        const float dx = tx * j - x;
        float wx[4];
        cubic_weights(dx, wx);
        cols[j] = ColTap{
            clip_idx(x - 1, 0, nx - 1) * 3,
            clip_idx(x,     0, nx - 1) * 3,
            clip_idx(x + 1, 0, nx - 1) * 3,
            clip_idx(x + 2, 0, nx - 1) * 3,
            wx[0], wx[1], wx[2], wx[3],
        };
    }

    const size_t src_row_bytes = static_cast<size_t>(nx) * 3u;
    const size_t dst_row_bytes = static_cast<size_t>(target_width) * 3u;

    for (int i = 0; i < target_height; ++i) {
        const int   y  = static_cast<int>(ty * i);
        const float dy = ty * i - y;
        float wy[4];
        cubic_weights(dy, wy);

        const uint8_t * r0 = src + static_cast<size_t>(clip_idx(y - 1, 0, ny - 1)) * src_row_bytes;
        const uint8_t * r1 = src + static_cast<size_t>(clip_idx(y,     0, ny - 1)) * src_row_bytes;
        const uint8_t * r2 = src + static_cast<size_t>(clip_idx(y + 1, 0, ny - 1)) * src_row_bytes;
        const uint8_t * r3 = src + static_cast<size_t>(clip_idx(y + 2, 0, ny - 1)) * src_row_bytes;
        uint8_t *       dp = dst + static_cast<size_t>(i) * dst_row_bytes;

        for (int j = 0; j < target_width; ++j) {
            const ColTap & c = cols[j];
            for (int k = 0; k < 3; ++k) {
                const float c0 = c.w0 * r0[c.o0 + k] + c.w1 * r0[c.o1 + k] + c.w2 * r0[c.o2 + k] + c.w3 * r0[c.o3 + k];
                const float c1 = c.w0 * r1[c.o0 + k] + c.w1 * r1[c.o1 + k] + c.w2 * r1[c.o2 + k] + c.w3 * r1[c.o3 + k];
                const float c2 = c.w0 * r2[c.o0 + k] + c.w1 * r2[c.o1 + k] + c.w2 * r2[c.o2 + k] + c.w3 * r2[c.o3 + k];
                const float c3 = c.w0 * r3[c.o0 + k] + c.w1 * r3[c.o1 + k] + c.w2 * r3[c.o2 + k] + c.w3 * r3[c.o3 + k];
                const float v  = wy[0] * c0 + wy[1] * c1 + wy[2] * c2 + wy[3] * c3;
                const float clamped = v < 0.0f ? 0.0f : (v > 255.0f ? 255.0f : v);
                dp[j * 3 + k] = static_cast<uint8_t>(clamped + 0.5f);
            }
        }
    }
}
