#include "htp-repack.h"

#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#include "ggml-impl.h"
#include "ggml-quants.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <thread>

#if defined(__ARM_NEON) || defined(__aarch64__)
#    include <arm_neon.h>
#endif

// --- 4-bit block-32 nibble helpers (shared by Q4_0, IQ4_NL, Q4_1, MXFP4) ---

static inline void unpack_nibbles_32(uint8_t * dst, const uint8_t * qs) {
    for (unsigned int i = 0; i < 16; ++i) {
        dst[i + 0]  = qs[i] & 0x0F;
        dst[i + 16] = qs[i] >> 4;
    }
}

static inline void pack_nibbles_32(uint8_t * qs, const uint8_t * src) {
    for (unsigned int i = 0; i < 16; ++i) {
        qs[i] = src[i + 0] | (src[i + 16] << 4);
    }
}

static inline void transpose_nibbles_to_tile(uint8_t * tile_dst, const uint8_t tile_quants[32][32]) {
    for (int cp = 0; cp < 16; cp++) {
        for (int row = 0; row < 32; row++) {
            tile_dst[cp * 32 + row] = (tile_quants[row][2 * cp + 1] << 4) | tile_quants[row][2 * cp];
        }
    }
}

static inline void unpack_tile_row_4bit(uint8_t qs[16], const uint8_t * tile_src, int row) {
    // Direct bit-exact extraction of a single row from a 32x32 4-bit HTP tile (16 column pairs x 32 rows),
    // avoiding 32x amplification when reading single rows (e.g., MiniTail lm_head Top-K candidate dots).
    for (int i = 0; i < 8; ++i) {
        const uint8_t lo = tile_src[i * 32 + row];
        const uint8_t hi = tile_src[(i + 8) * 32 + row];
        qs[2 * i + 0] = (uint8_t) ((lo & 0x0Fu) | ((hi & 0x0Fu) << 4));
        qs[2 * i + 1] = (uint8_t) ((lo >> 4)    | (hi & 0xF0u));
    }
}

static inline void transpose_tile_to_nibbles(uint8_t tile_quants[32][32], const uint8_t * tile_src) {
    for (int cp = 0; cp < 16; cp++) {
        for (int row = 0; row < 32; row++) {
            const uint8_t val = tile_src[cp * 32 + row];
            tile_quants[row][2 * cp + 0] = val & 0x0F;
            tile_quants[row][2 * cp + 1] = val >> 4;
        }
    }
}

#if defined(__ARM_NEON) || defined(__aarch64__)
static void repack_neon_transpose8x8(const uint8x8_t rows[8], uint8x8_t columns[8]) {
    const uint8x8x2_t t0 = vtrn_u8(rows[0], rows[1]);
    const uint8x8x2_t t1 = vtrn_u8(rows[2], rows[3]);
    const uint8x8x2_t t2 = vtrn_u8(rows[4], rows[5]);
    const uint8x8x2_t t3 = vtrn_u8(rows[6], rows[7]);
    const uint16x4x2_t t4 = vtrn_u16(vreinterpret_u16_u8(t0.val[0]), vreinterpret_u16_u8(t1.val[0]));
    const uint16x4x2_t t5 = vtrn_u16(vreinterpret_u16_u8(t0.val[1]), vreinterpret_u16_u8(t1.val[1]));
    const uint16x4x2_t t6 = vtrn_u16(vreinterpret_u16_u8(t2.val[0]), vreinterpret_u16_u8(t3.val[0]));
    const uint16x4x2_t t7 = vtrn_u16(vreinterpret_u16_u8(t2.val[1]), vreinterpret_u16_u8(t3.val[1]));
    const uint32x2x2_t t8 = vtrn_u32(vreinterpret_u32_u16(t4.val[0]), vreinterpret_u32_u16(t6.val[0]));
    const uint32x2x2_t t9 = vtrn_u32(vreinterpret_u32_u16(t4.val[1]), vreinterpret_u32_u16(t6.val[1]));
    const uint32x2x2_t ta = vtrn_u32(vreinterpret_u32_u16(t5.val[0]), vreinterpret_u32_u16(t7.val[0]));
    const uint32x2x2_t tb = vtrn_u32(vreinterpret_u32_u16(t5.val[1]), vreinterpret_u32_u16(t7.val[1]));
    columns[0] = vreinterpret_u8_u32(t8.val[0]);
    columns[1] = vreinterpret_u8_u32(ta.val[0]);
    columns[2] = vreinterpret_u8_u32(t9.val[0]);
    columns[3] = vreinterpret_u8_u32(tb.val[0]);
    columns[4] = vreinterpret_u8_u32(t8.val[1]);
    columns[5] = vreinterpret_u8_u32(ta.val[1]);
    columns[6] = vreinterpret_u8_u32(t9.val[1]);
    columns[7] = vreinterpret_u8_u32(tb.val[1]);
}

static uint8x8_t repack_neon_pack_4bit_pairs(uint8x8_t first, uint8x8_t second, bool high) {
    const uint8x8x2_t separated = vuzp_u8(first, second);
    const uint8x8_t mask = vdup_n_u8(0x0F);
    uint8x8_t even = separated.val[0];
    uint8x8_t odd  = separated.val[1];

    if (high) {
        even = vshr_n_u8(even, 4);
        odd  = vshr_n_u8(odd, 4);
    }

    even = vand_u8(even, mask);
    odd  = vand_u8(odd, mask);
    return vorr_u8(vshl_n_u8(odd, 4), even);
}

static void repack_neon_4bit_rows(const uint8_t * qs[8], uint8_t * tile_dst, int row0) {
    uint8x8_t low_rows[8];
    uint8x8_t high_rows[8];
    uint8x8_t columns[8];

    for (int rr = 0; rr < 8; ++rr) {
        const uint8x16_t packed = vld1q_u8(qs[rr]);
        const uint8x8_t first = vget_low_u8(packed);
        const uint8x8_t second = vget_high_u8(packed);
        low_rows[rr]  = repack_neon_pack_4bit_pairs(first, second, false);
        high_rows[rr] = repack_neon_pack_4bit_pairs(first, second, true);
    }

    repack_neon_transpose8x8(low_rows, columns);
    for (int cp = 0; cp < 8; ++cp) {
        vst1_u8(tile_dst + cp * 32 + row0, columns[cp]);
    }

    repack_neon_transpose8x8(high_rows, columns);
    for (int cp = 0; cp < 8; ++cp) {
        vst1_u8(tile_dst + (cp + 8) * 32 + row0, columns[cp]);
    }
}

static void repack_neon_k4_rows(const uint8_t * qs[8], uint8_t * tile_dst, int row0, bool high) {
    uint8x8_t first_rows[8];
    uint8x8_t second_rows[8];
    uint8x8_t columns[8];

    for (int rr = 0; rr < 8; ++rr) {
        first_rows[rr] = repack_neon_pack_4bit_pairs(vld1_u8(qs[rr]), vld1_u8(qs[rr] + 8), high);
        second_rows[rr] = repack_neon_pack_4bit_pairs(vld1_u8(qs[rr] + 16), vld1_u8(qs[rr] + 24), high);
    }

    repack_neon_transpose8x8(first_rows, columns);
    for (int cp = 0; cp < 8; ++cp) {
        vst1_u8(tile_dst + cp * 32 + row0, columns[cp]);
    }

    repack_neon_transpose8x8(second_rows, columns);
    for (int cp = 0; cp < 8; ++cp) {
        vst1_u8(tile_dst + (cp + 8) * 32 + row0, columns[cp]);
    }
}

static void repack_neon_q8_rows(const uint8_t * qs[8], uint8_t * tile_dst, int row0) {
    uint8x8_t rows[8];
    uint8x8_t columns[8];

    for (int cp = 0; cp < 16; cp += 4) {
        for (int rr = 0; rr < 8; ++rr) {
            rows[rr] = vld1_u8(qs[rr] + 2 * cp);
        }
        repack_neon_transpose8x8(rows, columns);

        for (int pair = 0; pair < 4; ++pair) {
            const uint8x8x2_t interleaved = vzip_u8(columns[2 * pair], columns[2 * pair + 1]);
            uint8_t * dst = tile_dst + (cp + pair) * 64 + 2 * row0;
            vst1_u8(dst, interleaved.val[0]);
            vst1_u8(dst + 8, interleaved.val[1]);
        }
    }
}

static inline void repack_store_u32(uint8_t * dst, uint32_t v) {
    memcpy(dst, &v, sizeof(v));
}

static inline uint32x4_t repack_neon_transpose_2bit_4x4(uint32x4_t w) {
    uint32x4_t t = vandq_u32(veorq_u32(w, vshrq_n_u32(w, 6)), vdupq_n_u32(0x00CC00CCu));
    w = veorq_u32(w, veorq_u32(t, vshlq_n_u32(t, 6)));
    t = vandq_u32(veorq_u32(w, vshrq_n_u32(w, 12)), vdupq_n_u32(0x0000F0F0u));
    return veorq_u32(w, veorq_u32(t, vshlq_n_u32(t, 12)));
}

static inline void repack_neon_q2_0_block(const uint8_t * qs, uint8_t * tile, int row) {
    const uint32x4_t w = repack_neon_transpose_2bit_4x4(vreinterpretq_u32_u8(vld1q_u8(qs)));
    repack_store_u32(tile + 0 * 128 + 4 * row, vgetq_lane_u32(w, 0));
    repack_store_u32(tile + 1 * 128 + 4 * row, vgetq_lane_u32(w, 1));
    repack_store_u32(tile + 2 * 128 + 4 * row, vgetq_lane_u32(w, 2));
    repack_store_u32(tile + 3 * 128 + 4 * row, vgetq_lane_u32(w, 3));
}

static inline void repack_neon_q1_0_block(const uint8_t * qs, uint8_t * tile, int row) {
    uint32x4_t w = vreinterpretq_u32_u8(vld1q_u8(qs));
    uint32x4_t t = vandq_u32(veorq_u32(w, vshrq_n_u32(w, 1)), vdupq_n_u32(0x22222222u));
    w = veorq_u32(w, veorq_u32(t, vshlq_n_u32(t, 1)));
    t = vandq_u32(veorq_u32(w, vshrq_n_u32(w, 3)), vdupq_n_u32(0x0A0A0A0Au));
    w = veorq_u32(w, veorq_u32(t, vshlq_n_u32(t, 3)));
    w = repack_neon_transpose_2bit_4x4(w);
    repack_store_u32(tile + 0 * 128 + 4 * row, vgetq_lane_u32(w, 0));
    repack_store_u32(tile + 1 * 128 + 4 * row, vgetq_lane_u32(w, 1));
    repack_store_u32(tile + 2 * 128 + 4 * row, vgetq_lane_u32(w, 2));
    repack_store_u32(tile + 3 * 128 + 4 * row, vgetq_lane_u32(w, 3));
}

static inline void repack_neon_pack_2bit_plane(uint8x16_t v0, uint8x16_t v1, uint8_t * dst, int row) {
    const uint32x4x2_t z   = vuzpq_u32(vreinterpretq_u32_u8(v0), vreinterpretq_u32_u8(v1));
    const uint32x4_t   p01 = vorrq_u32(z.val[0], vshlq_n_u32(z.val[1], 2));
    const uint32x2x2_t u   = vuzp_u32(vget_low_u32(p01), vget_high_u32(p01));
    const uint32x2_t   out = vorr_u32(u.val[0], vshl_n_u32(u.val[1], 4));
    repack_store_u32(dst + 0 * 128 + row * 4, vget_lane_u32(out, 0));
    repack_store_u32(dst + 1 * 128 + row * 4, vget_lane_u32(out, 1));
}

static inline void repack_neon_q2_3_k_low2(const uint8_t * qs, int kt_local, uint8_t * lo_pl, int row) {
    const uint8_t *  qs_sub = qs + (kt_local / 4) * 32;
    const int8x16_t  shift  = vdupq_n_s8(-2 * (kt_local % 4));
    const uint8x16_t mask   = vdupq_n_u8(0x03);
    const uint8x16_t v0     = vandq_u8(vshlq_u8(vld1q_u8(qs_sub +  0), shift), mask);
    const uint8x16_t v1     = vandq_u8(vshlq_u8(vld1q_u8(qs_sub + 16), shift), mask);
    repack_neon_pack_2bit_plane(v0, v1, lo_pl, row);
}

static inline void repack_neon_q3_k_hmask(const uint8_t * hmask, int kt_local, uint8_t * neg_pl, int row) {
    static const uint32_t mask_words[4] = { 0x01010101u, 0x02020202u, 0x04040404u, 0x08080808u };
    const uint8x16_t m0   = vreinterpretq_u8_u32(vld1q_u32(mask_words));
    const uint8x16_t m1   = vshlq_n_u8(m0, 4);
    const uint8x16_t hbit = vdupq_n_u8((uint8_t) (1u << kt_local));
    const uint8x16_t b0   = vbicq_u8(m0, vtstq_u8(vld1q_u8(hmask +  0), hbit));
    const uint8x16_t b1   = vbicq_u8(m1, vtstq_u8(vld1q_u8(hmask + 16), hbit));
    const uint32x4_t b01  = vreinterpretq_u32_u8(vorrq_u8(b0, b1));
    const uint32x2_t f0   = vorr_u32(vget_low_u32(b01), vget_high_u32(b01));
    const uint32x2_t f1   = vpadd_u32(f0, f0);
    repack_store_u32(neg_pl + row * 4, vget_lane_u32(f1, 0));
}

static inline void repack_neon_q6_k(const block_q6_K * b, int kt_local, uint8_t * lo_pl, uint8_t * hi_pl, int row) {
    const int        c      = kt_local / 4;
    const int        g_sb   = kt_local % 4;
    const uint8_t *  ql     = b->ql + c * 64 + (g_sb & 1) * 32;
    const uint8_t *  qh     = b->qh + c * 32;
    const int8x16_t  lshift = vdupq_n_s8((g_sb >= 2) ? -4 : 0);
    const int8x16_t  hshift = vdupq_n_s8(-2 * g_sb);
    const uint8x16_t mask4  = vdupq_n_u8(0x0F);
    const uint8x16_t mask2  = vdupq_n_u8(0x03);

    const uint8x16_t lo0  = vandq_u8(vshlq_u8(vld1q_u8(ql +  0), lshift), mask4);
    const uint8x16_t lo1  = vandq_u8(vshlq_u8(vld1q_u8(ql + 16), lshift), mask4);
    const uint32x4x2_t lz = vuzpq_u32(vreinterpretq_u32_u8(lo0), vreinterpretq_u32_u8(lo1));
    const uint32x4_t lout = vorrq_u32(lz.val[0], vshlq_n_u32(lz.val[1], 4));
    repack_store_u32(lo_pl + 0 * 128 + row * 4, vgetq_lane_u32(lout, 0));
    repack_store_u32(lo_pl + 1 * 128 + row * 4, vgetq_lane_u32(lout, 1));
    repack_store_u32(lo_pl + 2 * 128 + row * 4, vgetq_lane_u32(lout, 2));
    repack_store_u32(lo_pl + 3 * 128 + row * 4, vgetq_lane_u32(lout, 3));

    const uint8x16_t hi0 = vandq_u8(vshlq_u8(vld1q_u8(qh +  0), hshift), mask2);
    const uint8x16_t hi1 = vandq_u8(vshlq_u8(vld1q_u8(qh + 16), hshift), mask2);
    repack_neon_pack_2bit_plane(hi0, hi1, hi_pl, row);
}

static inline void repack_neon_q5_k_qh(const uint8_t * qh, uint8_t hbit, uint8_t * plane, int row) {
    static const uint8_t mask_bytes[16] = { 1, 2, 1, 2, 1, 2, 1, 2, 4, 8, 4, 8, 4, 8, 4, 8 };
    const uint8x16_t m0   = vld1q_u8(mask_bytes);
    const uint8x16_t m1   = vshlq_n_u8(m0, 4);
    const uint8x16_t vbit = vdupq_n_u8(hbit);
    const uint8x16_t b0   = vandq_u8(vtstq_u8(vld1q_u8(qh +  0), vbit), m0);
    const uint8x16_t b1   = vandq_u8(vtstq_u8(vld1q_u8(qh + 16), vbit), m1);
    const uint8x16_t b01  = vorrq_u8(b0, b1);
    const uint8x8_t  fold = vorr_u8(vget_low_u8(b01), vget_high_u8(b01));
    const uint8x8_t  out  = vpadd_u8(fold, fold);
    plane[0 * 32 + row] = vget_lane_u8(out, 0);
    plane[1 * 32 + row] = vget_lane_u8(out, 1);
    plane[2 * 32 + row] = vget_lane_u8(out, 2);
    plane[3 * 32 + row] = vget_lane_u8(out, 3);
}

static inline uint16x8_t repack_neon_load_f16x8(const uint16_t * src) {
    return vld1q_u16(src);
}

#if defined(__aarch64__) || defined(__ARM_FP16_FORMAT_IEEE)
static inline uint16x8_t repack_neon_load_f16x8(const float * src) {
    const float16x4_t lo = vcvt_f16_f32(vld1q_f32(src));
    const float16x4_t hi = vcvt_f16_f32(vld1q_f32(src + 4));
    return vreinterpretq_u16_f16(vcombine_f16(lo, hi));
}

static inline uint16x8_t repack_neon_load_f16x8(const ggml_bf16_t * src) {
    const uint16x8_t  bf   = vld1q_u16((const uint16_t *) src);
    const float32x4_t f_lo = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(bf), 16));
    const float32x4_t f_hi = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(bf), 16));
    const float16x4_t lo   = vcvt_f16_f32(f_lo);
    const float16x4_t hi   = vcvt_f16_f32(f_hi);
    return vreinterpretq_u16_f16(vcombine_f16(lo, hi));
}
#else
static inline uint16x8_t repack_neon_load_f16x8(const float * src) {
    uint16_t tmp[8];
    for (int i = 0; i < 8; ++i) {
        tmp[i] = GGML_FP32_TO_FP16(src[i]);
    }
    return vld1q_u16(tmp);
}

static inline uint16x8_t repack_neon_load_f16x8(const ggml_bf16_t * src) {
    uint16_t tmp[8];
    for (int i = 0; i < 8; ++i) {
        tmp[i] = GGML_FP32_TO_FP16(GGML_BF16_TO_FP32(src[i]));
    }
    return vld1q_u16(tmp);
}
#endif

template <typename SrcT>
static void repack_neon_f16_tile(uint16_t * tile_dst, const SrcT * src_slice, int64_t row_stride, int ct, int kt) {
    for (int row0 = 0; row0 < 32; row0 += 4) {
        const SrcT * r0 = src_slice + (int64_t) (ct * 32 + row0 + 0) * row_stride + kt * 32;
        const SrcT * r1 = src_slice + (int64_t) (ct * 32 + row0 + 1) * row_stride + kt * 32;
        const SrcT * r2 = src_slice + (int64_t) (ct * 32 + row0 + 2) * row_stride + kt * 32;
        const SrcT * r3 = src_slice + (int64_t) (ct * 32 + row0 + 3) * row_stride + kt * 32;
        for (int cp = 0; cp < 16; cp += 4) {
            const uint32x4_t v0 = vreinterpretq_u32_u16(repack_neon_load_f16x8(r0 + 2 * cp));
            const uint32x4_t v1 = vreinterpretq_u32_u16(repack_neon_load_f16x8(r1 + 2 * cp));
            const uint32x4_t v2 = vreinterpretq_u32_u16(repack_neon_load_f16x8(r2 + 2 * cp));
            const uint32x4_t v3 = vreinterpretq_u32_u16(repack_neon_load_f16x8(r3 + 2 * cp));

            const uint32x2x2_t t0 = vtrn_u32(vget_low_u32(v0),  vget_low_u32(v1));
            const uint32x2x2_t t1 = vtrn_u32(vget_high_u32(v0), vget_high_u32(v1));
            const uint32x2x2_t t2 = vtrn_u32(vget_low_u32(v2),  vget_low_u32(v3));
            const uint32x2x2_t t3 = vtrn_u32(vget_high_u32(v2), vget_high_u32(v3));

            vst1q_u16(tile_dst + (cp + 0) * 64 + row0 * 2, vreinterpretq_u16_u32(vcombine_u32(t0.val[0], t2.val[0])));
            vst1q_u16(tile_dst + (cp + 1) * 64 + row0 * 2, vreinterpretq_u16_u32(vcombine_u32(t0.val[1], t2.val[1])));
            vst1q_u16(tile_dst + (cp + 2) * 64 + row0 * 2, vreinterpretq_u16_u32(vcombine_u32(t1.val[0], t3.val[0])));
            vst1q_u16(tile_dst + (cp + 3) * 64 + row0 * 2, vreinterpretq_u16_u32(vcombine_u32(t1.val[1], t3.val[1])));
        }
    }
}
#endif

// --- Generic 32x32 tile grid walkers for block-32 and float types ---

static thread_local bool g_repack_single_thread = false;

template <typename Fn>
static void repack_parallel_for_ct(size_t slice_bytes, int n_col_tiles, Fn && fn) {
    int n_threads = 1;
    if (!g_repack_single_thread && slice_bytes > 128 * 1024 && n_col_tiles >= 2) {
        n_threads = std::min(4, n_col_tiles);
    }

    if (n_threads <= 1) {
        fn(0, n_col_tiles);
        return;
    }

    std::thread workers[3];
    for (int i = 0; i < n_threads - 1; ++i) {
        const int ct0 = (n_col_tiles * i) / n_threads;
        const int ct1 = (n_col_tiles * (i + 1)) / n_threads;
        workers[i] = std::thread([&fn, ct0, ct1]() {
            fn(ct0, ct1);
        });
    }
    const int last_ct0 = (n_col_tiles * (n_threads - 1)) / n_threads;
    fn(last_ct0, n_col_tiles);
    for (int i = 0; i < n_threads - 1; ++i) {
        workers[i].join();
    }
}

template <typename SrcElemT, int ELEMS_PER_KTILE, typename PackTileFn>
static void repack_to_tiled_grid_32(ggml_tensor * t, const void * data, size_t offset, size_t size,
                                    size_t tile_size, PackTileFn && pack_tile) {
    const SrcElemT * src_matrix = (const SrcElemT *) data;
    const int64_t ne0 = t->ne[0];
    const int64_t ne1 = t->ne[1];
    const int64_t ne2 = t->ne[2];
    const int64_t ne3 = t->ne[3];
    const int n_col_tiles = hex_round_up(ne1, 32) / 32;
    const int n_k_tiles   = hex_round_up(ne0, 32) / 32;
    const size_t matrix_size = (size_t) n_col_tiles * n_k_tiles * tile_size;

    const size_t slice_size = (size_t) ne1 * ggml_row_size(t->type, ne0);
    const int64_t start_slice = offset / slice_size;
    int64_t end_slice = (offset + size + slice_size - 1) / slice_size;
    if (end_slice > ne2 * ne3) {
        end_slice = ne2 * ne3;
    }

    const int64_t row_stride = (ne0 / (32 / ELEMS_PER_KTILE));

    for (int64_t slice_idx = start_slice; slice_idx < end_slice; slice_idx++) {
        const SrcElemT * src_slice = src_matrix + (slice_idx - start_slice) * (ne1 * row_stride);
        uint8_t * matrix_dst = (uint8_t *) t->data + slice_idx * matrix_size;

        repack_parallel_for_ct(matrix_size, n_col_tiles, [&](int ct0, int ct1) {
            for (int ct = ct0; ct < ct1; ct++) {
                for (int kt = 0; kt < n_k_tiles; kt++) {
                    uint8_t * tile_dst = matrix_dst + ((size_t) ct * n_k_tiles + kt) * tile_size;
                    pack_tile(tile_dst, src_slice, ne0, ne1, row_stride, ct, kt);
                }
            }
        });
    }
}

template <typename DstElemT, int ELEMS_PER_KTILE, typename UnpackTileFn>
static void unpack_from_tiled_grid_32(void * data, const ggml_tensor * t, size_t offset, size_t size,
                                      size_t tile_size, UnpackTileFn && unpack_tile) {
    if (size == 0) {
        return;
    }

    uint8_t * dst_bytes = (uint8_t *) data;
    const int64_t ne0 = t->ne[0];
    const int64_t ne1 = t->ne[1];
    const int64_t ne2 = t->ne[2];
    const int64_t ne3 = t->ne[3];
    const int n_col_tiles = hex_round_up(ne1, 32) / 32;
    const int n_k_tiles   = hex_round_up(ne0, 32) / 32;
    const size_t matrix_size = (size_t) n_col_tiles * n_k_tiles * tile_size;

    const size_t row_size_bytes = ggml_row_size(t->type, ne0);
    const size_t slice_size     = (size_t) ne1 * row_size_bytes;
    const int64_t start_slice   = offset / slice_size;
    int64_t end_slice           = (offset + size + slice_size - 1) / slice_size;
    if (end_slice > ne2 * ne3) {
        end_slice = ne2 * ne3;
    }

    const int64_t row_stride = (ne0 / (32 / ELEMS_PER_KTILE));
    std::vector<DstElemT> strip_buf;

    for (int64_t slice_idx = start_slice; slice_idx < end_slice; slice_idx++) {
        const size_t cur_start_byte     = (std::max)(offset, (size_t) slice_idx * slice_size);
        const size_t cur_end_byte       = (std::min)(offset + size, (size_t) (slice_idx + 1) * slice_size);
        const size_t slice_offset_start = cur_start_byte - (size_t) slice_idx * slice_size;
        const size_t slice_offset_end   = cur_end_byte - (size_t) slice_idx * slice_size;

        const int64_t start_row = slice_offset_start / row_size_bytes;
        const int64_t end_row   = (std::min)((int64_t) ((slice_offset_end + row_size_bytes - 1) / row_size_bytes), ne1);

        const int start_ct = (int) (start_row / 32);
        const int end_ct   = (std::min)((int) ((end_row + 31) / 32), n_col_tiles);

        uint8_t * slice_dst_bytes  = dst_bytes + (cur_start_byte - offset);
        const uint8_t * matrix_src = (const uint8_t *) t->data + slice_idx * matrix_size;

        const bool row_aligned = (slice_offset_start % row_size_bytes) == 0 &&
                                 (slice_offset_end   % row_size_bytes) == 0 &&
                                 ((uintptr_t) slice_dst_bytes % alignof(DstElemT)) == 0;

        if (row_aligned) {
            DstElemT * dst_slice = (DstElemT *) slice_dst_bytes;
            for (int ct = start_ct; ct < end_ct; ct++) {
                for (int kt = 0; kt < n_k_tiles; kt++) {
                    const uint8_t * tile_src = matrix_src + ((size_t) ct * n_k_tiles + kt) * tile_size;
                    unpack_tile(dst_slice, tile_src, ne0, start_row, end_row, row_stride, ct, kt);
                }
            }
        } else {
            for (int ct = start_ct; ct < end_ct; ct++) {
                const int64_t ct_row_lo = (std::max)(start_row, (int64_t) ct * 32);
                const int64_t ct_row_hi = (std::min)(end_row,   (int64_t) (ct + 1) * 32);
                if (ct_row_lo >= ct_row_hi) {
                    continue;
                }
                const size_t strip_rows = (size_t) (ct_row_hi - ct_row_lo);
                strip_buf.resize(strip_rows * (size_t) row_stride);
                for (int kt = 0; kt < n_k_tiles; kt++) {
                    const uint8_t * tile_src = matrix_src + ((size_t) ct * n_k_tiles + kt) * tile_size;
                    unpack_tile(strip_buf.data(), tile_src, ne0, ct_row_lo, ct_row_hi, row_stride, ct, kt);
                }
                const size_t strip_byte_lo = (size_t) ct_row_lo * row_size_bytes;
                const size_t strip_byte_hi = (size_t) ct_row_hi * row_size_bytes;
                const size_t copy_lo       = (std::max)(strip_byte_lo, slice_offset_start);
                const size_t copy_hi       = (std::min)(strip_byte_hi, slice_offset_end);
                memcpy(slice_dst_bytes + (copy_lo - slice_offset_start),
                       (const uint8_t *) strip_buf.data() + (copy_lo - strip_byte_lo),
                       copy_hi - copy_lo);
            }
        }
    }
}

// --- Block-32 Quantized Types (Q4_0, IQ4_NL, Q4_1, Q8_0, MXFP4) ---

static void repack_q4_0_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    repack_to_tiled_grid_32<block_q4_0, 1>(t, data, offset, size, HTP_TENSOR_TILE_SIZE_Q4_0,
        [](uint8_t * tile_dst, const block_q4_0 * src_slice, int64_t ne0, int64_t ne1, int64_t row_stride, int ct, int kt) {
            ggml_half * scale_dst = (ggml_half *) (tile_dst + 512);
#if defined(__ARM_NEON) || defined(__aarch64__)
            if (ct * 32 + 32 <= ne1 && kt < ne0 / 32) {
                for (int row0 = 0; row0 < 32; row0 += 8) {
                    const uint8_t * qs[8];
                    for (int rr = 0; rr < 8; ++rr) {
                        qs[rr] = src_slice[(ct * 32 + row0 + rr) * row_stride + kt].qs;
                    }
                    repack_neon_4bit_rows(qs, tile_dst, row0);
                }

                for (int row = 0; row < 32; ++row) {
                    scale_dst[row] = src_slice[(ct * 32 + row) * row_stride + kt].d;
                }
                return;
            }
#endif
            uint8_t tile_quants[32][32];
            for (int row = 0; row < 32; row++) {
                const int64_t r = ct * 32 + row;
                if (r < ne1 && kt < ne0 / 32) {
                    const block_q4_0 & b = src_slice[r * row_stride + kt];
                    unpack_nibbles_32(tile_quants[row], b.qs);
                    scale_dst[row] = b.d;
                } else {
                    memset(tile_quants[row], 8, 32);
                    scale_dst[row] = 0;
                }
            }
            transpose_nibbles_to_tile(tile_dst, tile_quants);
        });
}

static void repack_tiled_q4_0(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    unpack_from_tiled_grid_32<block_q4_0, 1>(data, t, offset, size, HTP_TENSOR_TILE_SIZE_Q4_0,
        [](block_q4_0 * dst_slice, const uint8_t * tile_src, int64_t ne0, int64_t start_row, int64_t end_row, int64_t row_stride, int ct, int kt) {
            if (kt >= ne0 / 32) {
                return;
            }
            const int64_t tile_base = (int64_t) ct * 32;
            const int row_lo = (int) (std::max)(int64_t(0),  start_row - tile_base);
            const int row_hi = (int) (std::min)(int64_t(32), end_row   - tile_base);
            const ggml_half * scale_src = (const ggml_half *) (tile_src + 512);
            for (int row = row_lo; row < row_hi; ++row) {
                const int64_t r = tile_base + row;
                block_q4_0 & b = dst_slice[(r - start_row) * row_stride + kt];
                unpack_tile_row_4bit(b.qs, tile_src, row);
                b.d = scale_src[row];
            }
        });
}

static void repack_q4_1_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    repack_to_tiled_grid_32<block_q4_1, 1>(t, data, offset, size, HTP_TENSOR_TILE_SIZE_Q4_1,
        [](uint8_t * tile_dst, const block_q4_1 * src_slice, int64_t ne0, int64_t ne1, int64_t row_stride, int ct, int kt) {
            ggml_half * scale_dst = (ggml_half *) (tile_dst + 512);
#if defined(__ARM_NEON) || defined(__aarch64__)
            if (ct * 32 + 32 <= ne1 && kt < ne0 / 32) {
                for (int row0 = 0; row0 < 32; row0 += 8) {
                    const uint8_t * qs[8];
                    for (int rr = 0; rr < 8; ++rr) {
                        qs[rr] = src_slice[(ct * 32 + row0 + rr) * row_stride + kt].qs;
                    }
                    repack_neon_4bit_rows(qs, tile_dst, row0);
                }

                for (int row = 0; row < 32; ++row) {
                    const block_q4_1 & src_block = src_slice[(ct * 32 + row) * row_stride + kt];
                    scale_dst[2 * row + 0] = src_block.d;
                    scale_dst[2 * row + 1] = src_block.m;
                }
                return;
            }
#endif
            uint8_t tile_quants[32][32];
            for (int row = 0; row < 32; row++) {
                const int64_t r = ct * 32 + row;
                if (r < ne1 && kt < ne0 / 32) {
                    const block_q4_1 & b = src_slice[r * row_stride + kt];
                    unpack_nibbles_32(tile_quants[row], b.qs);
                    scale_dst[2 * row + 0] = b.d;
                    scale_dst[2 * row + 1] = b.m;
                } else {
                    memset(tile_quants[row], 0, 32);
                    scale_dst[2 * row + 0] = 0;
                    scale_dst[2 * row + 1] = 0;
                }
            }
            transpose_nibbles_to_tile(tile_dst, tile_quants);
        });
}

static void repack_tiled_q4_1(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    unpack_from_tiled_grid_32<block_q4_1, 1>(data, t, offset, size, HTP_TENSOR_TILE_SIZE_Q4_1,
        [](block_q4_1 * dst_slice, const uint8_t * tile_src, int64_t ne0, int64_t start_row, int64_t end_row, int64_t row_stride, int ct, int kt) {
            if (kt >= ne0 / 32) {
                return;
            }
            const int64_t tile_base = (int64_t) ct * 32;
            const int row_lo = (int) (std::max)(int64_t(0),  start_row - tile_base);
            const int row_hi = (int) (std::min)(int64_t(32), end_row   - tile_base);
            const ggml_half * scale_src = (const ggml_half *) (tile_src + 512);
            for (int row = row_lo; row < row_hi; ++row) {
                const int64_t r = tile_base + row;
                block_q4_1 & b = dst_slice[(r - start_row) * row_stride + kt];
                unpack_tile_row_4bit(b.qs, tile_src, row);
                b.d = scale_src[2 * row + 0];
                b.m = scale_src[2 * row + 1];
            }
        });
}

// Pack 32 high bits qh[0..3] (bit k = 5th bit of element k, k=0..31) into the 128B HTP 5-bit plane:
// plane[c * 32 + row] has bits (2*i, 2*i+1) = elements (8*i + 2*c, 8*i + 2*c + 1) for i=0..3.
static inline void pack_q5_qh_row(uint8_t * plane, const uint8_t qh[4], int row) {
    for (int c = 0; c < 4; ++c) {
        const int sh = 2 * c;
        plane[c * 32 + row] = (uint8_t) (
            (((qh[0] >> sh) & 3u) << 0) |
            (((qh[1] >> sh) & 3u) << 2) |
            (((qh[2] >> sh) & 3u) << 4) |
            (((qh[3] >> sh) & 3u) << 6));
    }
}

static inline void unpack_q5_qh_row(uint8_t qh[4], const uint8_t * plane, int row) {
    const uint8_t p0 = plane[0 * 32 + row];
    const uint8_t p1 = plane[1 * 32 + row];
    const uint8_t p2 = plane[2 * 32 + row];
    const uint8_t p3 = plane[3 * 32 + row];
    for (int i = 0; i < 4; ++i) {
        const int sh = 2 * i;
        qh[i] = (uint8_t) (
            (((p0 >> sh) & 3u) << 0) |
            (((p1 >> sh) & 3u) << 2) |
            (((p2 >> sh) & 3u) << 4) |
            (((p3 >> sh) & 3u) << 6));
    }
}

// Q5_0 tile layout (704 B = 32 * sizeof(block_q5_0), padded to 768 B in VTCM):
//   [0..511]   : 512 B low 4-bit nibbles (transposed 32x32, identical to Q4_0 / Q5_K)
//   [512..639] : 128 B 5th-bit plane (128B-aligned, identical encoding to Q5_K)
//   [640..703] :  64 B fp16 scales d[0..31] (128B-aligned)
static void repack_q5_0_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    repack_to_tiled_grid_32<block_q5_0, 1>(t, data, offset, size, HTP_TENSOR_TILE_SIZE_Q5_0,
        [](uint8_t * tile_dst, const block_q5_0 * src_slice, int64_t ne0, int64_t ne1, int64_t row_stride, int ct, int kt) {
            uint8_t *   plane_dst = tile_dst + 512;
            ggml_half * scale_dst = (ggml_half *) (tile_dst + 640);
#if defined(__ARM_NEON) || defined(__aarch64__)
            if (ct * 32 + 32 <= ne1 && kt < ne0 / 32) {
                for (int row0 = 0; row0 < 32; row0 += 8) {
                    const uint8_t * qs[8];
                    for (int rr = 0; rr < 8; ++rr) {
                        qs[rr] = src_slice[(ct * 32 + row0 + rr) * row_stride + kt].qs;
                    }
                    repack_neon_4bit_rows(qs, tile_dst, row0);
                }

                for (int row = 0; row < 32; ++row) {
                    const block_q5_0 & b = src_slice[(ct * 32 + row) * row_stride + kt];
                    pack_q5_qh_row(plane_dst, b.qh, row);
                    scale_dst[row] = b.d;
                }
                return;
            }
#endif
            uint8_t tile_quants[32][32];
            for (int row = 0; row < 32; row++) {
                const int64_t r = ct * 32 + row;
                if (r < ne1 && kt < ne0 / 32) {
                    const block_q5_0 & b = src_slice[r * row_stride + kt];
                    unpack_nibbles_32(tile_quants[row], b.qs);
                    pack_q5_qh_row(plane_dst, b.qh, row);
                    scale_dst[row] = b.d;
                } else {
                    memset(tile_quants[row], 0, 32);
                    for (int c = 0; c < 4; ++c) {
                        plane_dst[c * 32 + row] = 0xFF; // q = 16 -> q - 16 = 0
                    }
                    scale_dst[row] = 0;
                }
            }
            transpose_nibbles_to_tile(tile_dst, tile_quants);
        });
}

static void repack_tiled_q5_0(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    unpack_from_tiled_grid_32<block_q5_0, 1>(data, t, offset, size, HTP_TENSOR_TILE_SIZE_Q5_0,
        [](block_q5_0 * dst_slice, const uint8_t * tile_src, int64_t ne0, int64_t start_row, int64_t end_row, int64_t row_stride, int ct, int kt) {
            if (kt >= ne0 / 32) {
                return;
            }
            const int64_t tile_base = (int64_t) ct * 32;
            const int row_lo = (int) (std::max)(int64_t(0),  start_row - tile_base);
            const int row_hi = (int) (std::min)(int64_t(32), end_row   - tile_base);
            const uint8_t *   plane_src = tile_src + 512;
            const ggml_half * scale_src = (const ggml_half *) (tile_src + 640);
            for (int row = row_lo; row < row_hi; ++row) {
                const int64_t r = tile_base + row;
                block_q5_0 & b = dst_slice[(r - start_row) * row_stride + kt];
                unpack_tile_row_4bit(b.qs, tile_src, row);
                unpack_q5_qh_row(b.qh, plane_src, row);
                b.d = scale_src[row];
            }
        });
}

// Q5_1 tile layout (768 B = 32 * sizeof(block_q5_1), identical to HTP_TENSOR_TILE_SIZE_Q5_K):
//   [0..511]   : 512 B low 4-bit nibbles
//   [512..639] : 128 B interleaved fp16 (d[r], m[r]) pairs
//   [640..767] : 128 B 5th-bit plane
static void repack_q5_1_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    repack_to_tiled_grid_32<block_q5_1, 1>(t, data, offset, size, HTP_TENSOR_TILE_SIZE_Q5_1,
        [](uint8_t * tile_dst, const block_q5_1 * src_slice, int64_t ne0, int64_t ne1, int64_t row_stride, int ct, int kt) {
            ggml_half * scale_dst = (ggml_half *) (tile_dst + 512);
            uint8_t *   plane_dst = tile_dst + 640;
#if defined(__ARM_NEON) || defined(__aarch64__)
            if (ct * 32 + 32 <= ne1 && kt < ne0 / 32) {
                for (int row0 = 0; row0 < 32; row0 += 8) {
                    const uint8_t * qs[8];
                    for (int rr = 0; rr < 8; ++rr) {
                        qs[rr] = src_slice[(ct * 32 + row0 + rr) * row_stride + kt].qs;
                    }
                    repack_neon_4bit_rows(qs, tile_dst, row0);
                }

                for (int row = 0; row < 32; ++row) {
                    const block_q5_1 & b = src_slice[(ct * 32 + row) * row_stride + kt];
                    scale_dst[2 * row + 0] = b.d;
                    scale_dst[2 * row + 1] = b.m;
                    pack_q5_qh_row(plane_dst, b.qh, row);
                }
                return;
            }
#endif
            uint8_t tile_quants[32][32];
            for (int row = 0; row < 32; row++) {
                const int64_t r = ct * 32 + row;
                if (r < ne1 && kt < ne0 / 32) {
                    const block_q5_1 & b = src_slice[r * row_stride + kt];
                    unpack_nibbles_32(tile_quants[row], b.qs);
                    scale_dst[2 * row + 0] = b.d;
                    scale_dst[2 * row + 1] = b.m;
                    pack_q5_qh_row(plane_dst, b.qh, row);
                } else {
                    memset(tile_quants[row], 0, 32);
                    scale_dst[2 * row + 0] = 0;
                    scale_dst[2 * row + 1] = 0;
                    for (int c = 0; c < 4; ++c) {
                        plane_dst[c * 32 + row] = 0;
                    }
                }
            }
            transpose_nibbles_to_tile(tile_dst, tile_quants);
        });
}

static void repack_tiled_q5_1(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    unpack_from_tiled_grid_32<block_q5_1, 1>(data, t, offset, size, HTP_TENSOR_TILE_SIZE_Q5_1,
        [](block_q5_1 * dst_slice, const uint8_t * tile_src, int64_t ne0, int64_t start_row, int64_t end_row, int64_t row_stride, int ct, int kt) {
            if (kt >= ne0 / 32) {
                return;
            }
            const int64_t tile_base = (int64_t) ct * 32;
            const int row_lo = (int) (std::max)(int64_t(0),  start_row - tile_base);
            const int row_hi = (int) (std::min)(int64_t(32), end_row   - tile_base);
            const ggml_half * scale_src = (const ggml_half *) (tile_src + 512);
            const uint8_t *   plane_src = tile_src + 640;
            for (int row = row_lo; row < row_hi; ++row) {
                const int64_t r = tile_base + row;
                block_q5_1 & b = dst_slice[(r - start_row) * row_stride + kt];
                unpack_tile_row_4bit(b.qs, tile_src, row);
                unpack_q5_qh_row(b.qh, plane_src, row);
                b.d = scale_src[2 * row + 0];
                b.m = scale_src[2 * row + 1];
            }
        });
}

static void repack_mxfp4_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    repack_to_tiled_grid_32<block_mxfp4, 1>(t, data, offset, size, HTP_TENSOR_TILE_SIZE_MXFP4,
        [](uint8_t * tile_dst, const block_mxfp4 * src_slice, int64_t ne0, int64_t ne1, int64_t row_stride, int ct, int kt) {
            uint8_t * scale_dst = tile_dst + 512;
#if defined(__ARM_NEON) || defined(__aarch64__)
            if (ct * 32 + 32 <= ne1 && kt < ne0 / 32) {
                for (int row0 = 0; row0 < 32; row0 += 8) {
                    const uint8_t * qs[8];
                    for (int rr = 0; rr < 8; ++rr) {
                        qs[rr] = src_slice[(ct * 32 + row0 + rr) * row_stride + kt].qs;
                    }
                    repack_neon_4bit_rows(qs, tile_dst, row0);
                }

                for (int row = 0; row < 32; ++row) {
                    scale_dst[row] = src_slice[(ct * 32 + row) * row_stride + kt].e;
                }
                return;
            }
#endif
            uint8_t tile_quants[32][32];
            for (int row = 0; row < 32; row++) {
                const int64_t r = ct * 32 + row;
                if (r < ne1 && kt < ne0 / 32) {
                    const block_mxfp4 & b = src_slice[r * row_stride + kt];
                    unpack_nibbles_32(tile_quants[row], b.qs);
                    scale_dst[row] = b.e;
                } else {
                    memset(tile_quants[row], 0, 32);
                    scale_dst[row] = 0;
                }
            }
            transpose_nibbles_to_tile(tile_dst, tile_quants);
        });
}

static void repack_tiled_mxfp4(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    unpack_from_tiled_grid_32<block_mxfp4, 1>(data, t, offset, size, HTP_TENSOR_TILE_SIZE_MXFP4,
        [](block_mxfp4 * dst_slice, const uint8_t * tile_src, int64_t ne0, int64_t start_row, int64_t end_row, int64_t row_stride, int ct, int kt) {
            if (kt >= ne0 / 32) {
                return;
            }
            const int64_t tile_base = (int64_t) ct * 32;
            const int row_lo = (int) (std::max)(int64_t(0),  start_row - tile_base);
            const int row_hi = (int) (std::min)(int64_t(32), end_row   - tile_base);
            const uint8_t * scale_src = tile_src + 512;
            for (int row = row_lo; row < row_hi; ++row) {
                const int64_t r = tile_base + row;
                block_mxfp4 & b = dst_slice[(r - start_row) * row_stride + kt];
                unpack_tile_row_4bit(b.qs, tile_src, row);
                b.e = scale_src[row];
            }
        });
}

static void repack_q8_0_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    repack_to_tiled_grid_32<block_q8_0, 1>(t, data, offset, size, HTP_TENSOR_TILE_SIZE_Q8_0,
        [](uint8_t * tile_dst, const block_q8_0 * src_slice, int64_t ne0, int64_t ne1, int64_t row_stride, int ct, int kt) {
            ggml_half * scale_dst = (ggml_half *) (tile_dst + 1024);
#if defined(__ARM_NEON) || defined(__aarch64__)
            if (ct * 32 + 32 <= ne1 && kt < ne0 / 32) {
                for (int row0 = 0; row0 < 32; row0 += 8) {
                    const uint8_t * qs[8];
                    for (int rr = 0; rr < 8; ++rr) {
                        qs[rr] = (const uint8_t *) src_slice[(ct * 32 + row0 + rr) * row_stride + kt].qs;
                    }
                    repack_neon_q8_rows(qs, tile_dst, row0);
                }

                for (int row = 0; row < 32; ++row) {
                    scale_dst[row] = src_slice[(ct * 32 + row) * row_stride + kt].d;
                }
                return;
            }
#endif
            for (int cp = 0; cp < 16; cp++) {
                const int col0 = cp * 2;
                const int col1 = col0 + 1;
                for (int row = 0; row < 32; row++) {
                    const int64_t r = ct * 32 + row;
                    const block_q8_0 * b = (r < ne1 && kt < ne0 / 32) ? &src_slice[r * row_stride + kt] : nullptr;
                    tile_dst[cp * 64 + 2 * row + 0] = b ? b->qs[col0] : 0;
                    tile_dst[cp * 64 + 2 * row + 1] = b ? b->qs[col1] : 0;
                }
            }
            for (int row = 0; row < 32; row++) {
                const int64_t r = ct * 32 + row;
                scale_dst[row] = (r < ne1 && kt < ne0 / 32) ? src_slice[r * row_stride + kt].d : 0;
            }
        });
}

static void repack_tiled_q8_0(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    unpack_from_tiled_grid_32<block_q8_0, 1>(data, t, offset, size, HTP_TENSOR_TILE_SIZE_Q8_0,
        [](block_q8_0 * dst_slice, const uint8_t * tile_src, int64_t ne0, int64_t start_row, int64_t end_row, int64_t row_stride, int ct, int kt) {
            if (kt >= ne0 / 32) {
                return;
            }
            const int64_t tile_base = (int64_t) ct * 32;
            const int row_lo = (int) (std::max)(int64_t(0),  start_row - tile_base);
            const int row_hi = (int) (std::min)(int64_t(32), end_row   - tile_base);
            const ggml_half * scale_src = (const ggml_half *) (tile_src + 1024);
            for (int row = row_lo; row < row_hi; ++row) {
                const int64_t r = tile_base + row;
                block_q8_0 & b = dst_slice[(r - start_row) * row_stride + kt];
                for (int cp = 0; cp < 16; ++cp) {
                    b.qs[cp * 2 + 0] = (int8_t) tile_src[cp * 64 + 2 * row + 0];
                    b.qs[cp * 2 + 1] = (int8_t) tile_src[cp * 64 + 2 * row + 1];
                }
                b.d = scale_src[row];
            }
        });
}

// --- Float Types (F16, F32, BF16 -> f16_tiled HMX layout) ---

static void repack_q2_0_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(offset == 0);
    GGML_ASSERT(t->ne[0] % 64 == 0);
    GGML_ASSERT(size == ggml_nbytes(t));

    const block_q2_0 * src = (const block_q2_0 *) data;
    const int64_t blocks_per_row = t->ne[0] / 64;
    const int64_t n_col_tiles = hex_round_up(t->ne[1], 32) / 32;
    const int64_t n_weight_tiles = blocks_per_row;
    const size_t matrix_size = (size_t) n_col_tiles * n_weight_tiles * HTP_TENSOR_TILE_SIZE_Q2_0;

    for (int64_t slice = 0; slice < t->ne[2] * t->ne[3]; ++slice) {
        const block_q2_0 * src_slice = src + slice * t->ne[1] * blocks_per_row;
        uint8_t * dst_slice = (uint8_t *) t->data + slice * matrix_size;
        const size_t ct_bytes = (size_t) n_weight_tiles * HTP_TENSOR_TILE_SIZE_Q2_0;

        repack_parallel_for_ct(matrix_size, (int) n_col_tiles, [&](int ct0, int ct1) {
            memset(dst_slice + (size_t) ct0 * ct_bytes, 0, (size_t) (ct1 - ct0) * ct_bytes);
            const int64_t r0 = (int64_t) ct0 * 32;
            const int64_t r1 = (std::min)((int64_t) ct1 * 32, t->ne[1]);
            for (int64_t row_index = r0; row_index < r1; ++row_index) {
                const int64_t ct = row_index / 32;
                const int row = (int) (row_index % 32);
                for (int64_t kt = 0; kt < n_weight_tiles; ++kt) {
                    const block_q2_0 * block = src_slice + row_index * blocks_per_row + kt;
                    uint8_t * tile = dst_slice + (ct * n_weight_tiles + kt) * HTP_TENSOR_TILE_SIZE_Q2_0;
#if defined(__ARM_NEON) || defined(__aarch64__)
                    repack_neon_q2_0_block(block->qs, tile, row);
#else
                    for (int group = 0; group < 16; ++group) {
                        for (int byte = 0; byte < 4; ++byte) {
                            const int k = 4 * group + byte;
                            const uint8_t code = (block->qs[k / 4] >> (2 * (k % 4))) & 3;
                            tile[(group >> 2) * 128 + 4 * row + byte] |= code << (2 * (group & 3));
                        }
                    }
#endif
                    memcpy(tile + 512 + 2 * row, &block->d, sizeof(block->d));
                }
            }
        });
    }
}

static void repack_tiled_q2_0(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    GGML_ASSERT(t->ne[0] % 64 == 0);
    GGML_ASSERT(offset + size <= ggml_nbytes(t));

    const size_t first_block = offset / sizeof(block_q2_0);
    const size_t end_block = (offset + size + sizeof(block_q2_0) - 1) / sizeof(block_q2_0);
    const size_t blocks_per_row = t->ne[0] / 64;
    const size_t blocks_per_slice = t->ne[1] * blocks_per_row;
    const size_t n_weight_tiles = blocks_per_row;
    const size_t n_col_tiles = hex_round_up(t->ne[1], 32) / 32;
    const size_t matrix_size = n_col_tiles * n_weight_tiles * HTP_TENSOR_TILE_SIZE_Q2_0;

    for (size_t block_index = first_block; block_index < end_block; ++block_index) {
        const size_t slice = block_index / blocks_per_slice;
        const size_t in_slice = block_index % blocks_per_slice;
        const size_t row_index = in_slice / blocks_per_row;
        const size_t kt = in_slice % blocks_per_row;
        const size_t ct = row_index / 32;
        const size_t row = row_index % 32;
        const uint8_t * tile = (const uint8_t *) t->data + slice * matrix_size +
            (ct * n_weight_tiles + kt) * HTP_TENSOR_TILE_SIZE_Q2_0;

        block_q2_0 block = {};
        memcpy(&block.d, tile + 512 + 2 * row, sizeof(block.d));
        for (int group = 0; group < 16; ++group) {
            for (int byte = 0; byte < 4; ++byte) {
                const uint8_t packed = tile[(group >> 2) * 128 + 4 * row + byte];
                const uint8_t code = (packed >> (2 * (group & 3))) & 3;
                block.qs[group] |= code << (2 * byte);
            }
        }

        const size_t block_begin = block_index * sizeof(block_q2_0);
        const size_t copy_begin = (std::max)(block_begin, offset);
        const size_t copy_end = (std::min)(block_begin + sizeof(block_q2_0), offset + size);
        memcpy((uint8_t *) data + copy_begin - offset, (const uint8_t *) &block + copy_begin - block_begin, copy_end - copy_begin);
    }
}

// --- IQ2_NL (640 B / 32x64 tile = 5 x 128B, 0 B padding, g = 32) ---
// Tile layout:
//   [0..255]   : half 0 (k=0..31)  packed 2-bit quants (2 x 128B, 4*row + l, 2*g)
//   [256..511] : half 1 (k=32..63) packed 2-bit quants (2 x 128B, 4*row + l, 2*g)
//   [512..575] : d_lo[0..31] (FP16 scales for half 0)
//   [576..639] : d_hi[0..31] (FP16 scales for half 1)

static void repack_iq2_nl_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(offset == 0);
    GGML_ASSERT(t->ne[0] % 64 == 0);
    GGML_ASSERT(size == ggml_nbytes(t));

    const block_iq2_nl * src = (const block_iq2_nl *) data;
    const int64_t blocks_per_row = t->ne[0] / QK2_NL;
    const int64_t n_col_tiles    = hex_round_up(t->ne[1], 32) / 32;
    const int64_t n_weight_tiles = t->ne[0] / HTP_TENSOR_TILE_K_IQ2_NL;
    const size_t  matrix_size    = (size_t) n_col_tiles * n_weight_tiles * HTP_TENSOR_TILE_SIZE_IQ2_NL;

    for (int64_t slice = 0; slice < t->ne[2] * t->ne[3]; ++slice) {
        const block_iq2_nl * src_slice = src + slice * t->ne[1] * blocks_per_row;
        uint8_t * dst_slice = (uint8_t *) t->data + slice * matrix_size;
        const size_t ct_bytes = (size_t) n_weight_tiles * HTP_TENSOR_TILE_SIZE_IQ2_NL;

        repack_parallel_for_ct(matrix_size, (int) n_col_tiles, [&](int ct0, int ct1) {
            memset(dst_slice + (size_t) ct0 * ct_bytes, 0, (size_t) (ct1 - ct0) * ct_bytes);
            const int64_t r0 = (int64_t) ct0 * 32;
            const int64_t r1 = (std::min)((int64_t) ct1 * 32, t->ne[1]);
            for (int64_t row_index = r0; row_index < r1; ++row_index) {
                const int64_t ct  = row_index / 32;
                const int     row = (int) (row_index % 32);
                const block_iq2_nl * row_src = src_slice + row_index * blocks_per_row;
                for (int64_t kt = 0; kt < n_weight_tiles; ++kt) {
                    uint8_t * tile = dst_slice + (ct * n_weight_tiles + kt) * HTP_TENSOR_TILE_SIZE_IQ2_NL;
                    for (int half = 0; half < 2; ++half) {
                        const block_iq2_nl * blk = row_src + 2 * kt + half;
                        uint8_t * qdst = tile + half * 256;
                        for (int group = 0; group < 8; ++group) {
                            const uint8_t b = blk->qs[group];
                            const int sub = group >> 2;
                            const int sh  = 2 * (group & 3);
                            uint8_t * out = qdst + sub * 128 + 4 * row;
                            out[0] |= (uint8_t) (((b >> 0) & 3u) << sh);
                            out[1] |= (uint8_t) (((b >> 2) & 3u) << sh);
                            out[2] |= (uint8_t) (((b >> 4) & 3u) << sh);
                            out[3] |= (uint8_t) (((b >> 6) & 3u) << sh);
                        }
                        memcpy(tile + 512 + half * 64 + 2 * row, &blk->d, sizeof(blk->d));
                    }
                }
            }
        });
    }
}

static inline void unpack_iq2_nl_half(block_iq2_nl & blk, const uint8_t * tile, size_t row, int half) {
    memcpy(&blk.d, tile + 512 + half * 64 + 2 * row, sizeof(blk.d));
    const uint8_t * q0 = tile + half * 256 + 4 * row;
    const uint8_t * q1 = q0 + 128;
    const uint8_t a0 = q0[0], a1 = q0[1], a2 = q0[2], a3 = q0[3];
    const uint8_t b0 = q1[0], b1 = q1[1], b2 = q1[2], b3 = q1[3];
    for (int g = 0; g < 4; ++g) {
        const int sh = 2 * g;
        blk.qs[g] = (uint8_t) ((((a0 >> sh) & 3u) << 0) |
                               (((a1 >> sh) & 3u) << 2) |
                               (((a2 >> sh) & 3u) << 4) |
                               (((a3 >> sh) & 3u) << 6));
        blk.qs[4 + g] = (uint8_t) ((((b0 >> sh) & 3u) << 0) |
                                   (((b1 >> sh) & 3u) << 2) |
                                   (((b2 >> sh) & 3u) << 4) |
                                   (((b3 >> sh) & 3u) << 6));
    }
}

static void repack_tiled_iq2_nl(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    GGML_ASSERT(t->ne[0] % 64 == 0);
    GGML_ASSERT(offset + size <= ggml_nbytes(t));
    if (size == 0) {
        return;
    }

    // Direct single-block / single-row unpack: touches only the requested row inside each 32x64 tile
    // (critical for MiniTail-GRU zero-copy candidate lm_head row reads).
    const size_t blocks_per_row   = (size_t) t->ne[0] / QK2_NL;
    const size_t row_bytes        = blocks_per_row * sizeof(block_iq2_nl);
    const size_t n_weight_tiles   = (size_t) t->ne[0] / HTP_TENSOR_TILE_K_IQ2_NL;
    const size_t n_col_tiles      = hex_round_up(t->ne[1], 32) / 32;
    const size_t matrix_size      = n_col_tiles * n_weight_tiles * HTP_TENSOR_TILE_SIZE_IQ2_NL;

    // Fast path for row-aligned reads (e.g. single candidate row gather in MiniTail):
    // hoists slice/row/ct division out of the tile loop and unpacks both halves per tile.
    if ((offset % row_bytes) == 0 && (size % row_bytes) == 0) {
        const size_t start_row_abs = offset / row_bytes;
        const size_t n_rows_read   = size / row_bytes;
        const size_t ne1           = (size_t) t->ne[1];
        block_iq2_nl * dst_blk     = (block_iq2_nl *) data;
        for (size_t ri = 0; ri < n_rows_read; ++ri) {
            const size_t row_abs    = start_row_abs + ri;
            const size_t slice      = row_abs / ne1;
            const size_t row_index  = row_abs % ne1;
            const size_t ct         = row_index >> 5;
            const size_t row        = row_index & 31u;
            const uint8_t * ct_base = (const uint8_t *) t->data + slice * matrix_size +
                ct * n_weight_tiles * HTP_TENSOR_TILE_SIZE_IQ2_NL;
            block_iq2_nl * out_row  = dst_blk + ri * blocks_per_row;
            for (size_t kt = 0; kt < n_weight_tiles; ++kt) {
                const uint8_t * tile = ct_base + kt * HTP_TENSOR_TILE_SIZE_IQ2_NL;
                unpack_iq2_nl_half(out_row[2 * kt + 0], tile, row, 0);
                unpack_iq2_nl_half(out_row[2 * kt + 1], tile, row, 1);
            }
        }
        return;
    }

    const size_t first_block      = offset / sizeof(block_iq2_nl);
    const size_t end_block        = (offset + size + sizeof(block_iq2_nl) - 1) / sizeof(block_iq2_nl);
    const size_t blocks_per_slice = (size_t) t->ne[1] * blocks_per_row;

    for (size_t block_index = first_block; block_index < end_block; ++block_index) {
        const size_t slice      = block_index / blocks_per_slice;
        const size_t in_slice   = block_index % blocks_per_slice;
        const size_t row_index  = in_slice / blocks_per_row;
        const size_t blk_in_row = in_slice % blocks_per_row;
        const size_t kt         = blk_in_row >> 1;
        const int    half       = (int) (blk_in_row & 1u);
        const size_t ct         = row_index / 32;
        const size_t row        = row_index % 32;
        const uint8_t * tile    = (const uint8_t *) t->data + slice * matrix_size +
            (ct * n_weight_tiles + kt) * HTP_TENSOR_TILE_SIZE_IQ2_NL;

        block_iq2_nl blk = {};
        unpack_iq2_nl_half(blk, tile, row, half);

        const size_t block_begin = block_index * sizeof(block_iq2_nl);
        const size_t copy_begin  = (std::max)(block_begin, offset);
        const size_t copy_end    = (std::min)(block_begin + sizeof(block_iq2_nl), offset + size);
        memcpy((uint8_t *) data + copy_begin - offset,
               (const uint8_t *) &blk + copy_begin - block_begin,
               copy_end - copy_begin);
    }
}

// --- IQ3_NL (896 B / 32x64 tile = 7 x 128B, 0 B padding, g = 32) ---
// Tile layout:
//   [0..255]   : half 0 (k=0..31)  low 2-bit quants (2 x 128B, 4*row + l, 2*g)
//   [256..383] : half 0 (k=0..31)  high 1-bit plane (128B, 4*row + l, bit = group 0..7)
//   [384..639] : half 1 (k=32..63) low 2-bit quants (2 x 128B, 4*row + l, 2*g)
//   [640..767] : half 1 (k=32..63) high 1-bit plane (128B, 4*row + l, bit = group 0..7)
//   [768..831] : d_lo[0..31] (FP16 scales for half 0)
//   [832..895] : d_hi[0..31] (FP16 scales for half 1)

static void repack_iq3_nl_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(offset == 0);
    GGML_ASSERT(t->ne[0] % 64 == 0);
    GGML_ASSERT(size == ggml_nbytes(t));

    const block_iq3_nl * src = (const block_iq3_nl *) data;
    const int64_t blocks_per_row = t->ne[0] / QK3_NL;
    const int64_t n_col_tiles    = hex_round_up(t->ne[1], 32) / 32;
    const int64_t n_weight_tiles = t->ne[0] / HTP_TENSOR_TILE_K_IQ3_NL;
    const size_t  matrix_size    = (size_t) n_col_tiles * n_weight_tiles * HTP_TENSOR_TILE_SIZE_IQ3_NL;

    for (int64_t slice = 0; slice < t->ne[2] * t->ne[3]; ++slice) {
        const block_iq3_nl * src_slice = src + slice * t->ne[1] * blocks_per_row;
        uint8_t * dst_slice = (uint8_t *) t->data + slice * matrix_size;
        const size_t ct_bytes = (size_t) n_weight_tiles * HTP_TENSOR_TILE_SIZE_IQ3_NL;

        repack_parallel_for_ct(matrix_size, (int) n_col_tiles, [&](int ct0, int ct1) {
            memset(dst_slice + (size_t) ct0 * ct_bytes, 0, (size_t) (ct1 - ct0) * ct_bytes);
            const int64_t r0 = (int64_t) ct0 * 32;
            const int64_t r1 = (std::min)((int64_t) ct1 * 32, t->ne[1]);
            for (int64_t row_index = r0; row_index < r1; ++row_index) {
                const int64_t ct  = row_index / 32;
                const int     row = (int) (row_index % 32);
                const block_iq3_nl * row_src = src_slice + row_index * blocks_per_row;
                for (int64_t kt = 0; kt < n_weight_tiles; ++kt) {
                    uint8_t * tile = dst_slice + (ct * n_weight_tiles + kt) * HTP_TENSOR_TILE_SIZE_IQ3_NL;
                    for (int half = 0; half < 2; ++half) {
                        const block_iq3_nl * blk = row_src + 2 * kt + half;
                        uint8_t * hdst = tile + half * 384;
                        uint8_t * ph   = hdst + 256 + 4 * row;
                        for (int group = 0; group < 8; ++group) {
                            const uint8_t b = blk->qs[group];
                            const int sub = group >> 2;
                            const int sh  = 2 * (group & 3);
                            uint8_t * out = hdst + sub * 128 + 4 * row;
                            out[0] |= (uint8_t) (((b >> 0) & 3u) << sh);
                            out[1] |= (uint8_t) (((b >> 2) & 3u) << sh);
                            out[2] |= (uint8_t) (((b >> 4) & 3u) << sh);
                            out[3] |= (uint8_t) (((b >> 6) & 3u) << sh);

                            const uint8_t h4 = (uint8_t) ((blk->qh[group >> 1] >> (4 * (group & 1))) & 0x0Fu);
                            ph[0] |= (uint8_t) (((h4 >> 0) & 1u) << group);
                            ph[1] |= (uint8_t) (((h4 >> 1) & 1u) << group);
                            ph[2] |= (uint8_t) (((h4 >> 2) & 1u) << group);
                            ph[3] |= (uint8_t) (((h4 >> 3) & 1u) << group);
                        }
                        memcpy(tile + 768 + half * 64 + 2 * row, &blk->d, sizeof(blk->d));
                    }
                }
            }
        });
    }
}

static inline void unpack_iq3_nl_half(block_iq3_nl & blk, const uint8_t * tile, size_t row, int half) {
    memcpy(&blk.d, tile + 768 + half * 64 + 2 * row, sizeof(blk.d));
    const uint8_t * hsrc = tile + half * 384;
    const uint8_t * q0   = hsrc + 4 * row;
    const uint8_t * q1   = q0 + 128;
    const uint8_t * ph   = hsrc + 256 + 4 * row;
    const uint8_t a0 = q0[0], a1 = q0[1], a2 = q0[2], a3 = q0[3];
    const uint8_t b0 = q1[0], b1 = q1[1], b2 = q1[2], b3 = q1[3];
    const uint8_t p0 = ph[0], p1 = ph[1], p2 = ph[2], p3 = ph[3];
    for (int g = 0; g < 4; ++g) {
        const int sh = 2 * g;
        blk.qs[g] = (uint8_t) ((((a0 >> sh) & 3u) << 0) |
                               (((a1 >> sh) & 3u) << 2) |
                               (((a2 >> sh) & 3u) << 4) |
                               (((a3 >> sh) & 3u) << 6));
        blk.qs[4 + g] = (uint8_t) ((((b0 >> sh) & 3u) << 0) |
                                   (((b1 >> sh) & 3u) << 2) |
                                   (((b2 >> sh) & 3u) << 4) |
                                   (((b3 >> sh) & 3u) << 6));
    }
    for (int g2 = 0; g2 < 4; ++g2) {
        const int g_lo = 2 * g2;
        const int g_hi = g_lo + 1;
        const uint8_t h_lo = (uint8_t) ((((p0 >> g_lo) & 1u) << 0) |
                                        (((p1 >> g_lo) & 1u) << 1) |
                                        (((p2 >> g_lo) & 1u) << 2) |
                                        (((p3 >> g_lo) & 1u) << 3));
        const uint8_t h_hi = (uint8_t) ((((p0 >> g_hi) & 1u) << 0) |
                                        (((p1 >> g_hi) & 1u) << 1) |
                                        (((p2 >> g_hi) & 1u) << 2) |
                                        (((p3 >> g_hi) & 1u) << 3));
        blk.qh[g2] = (uint8_t) (h_lo | (h_hi << 4));
    }
}

static void repack_tiled_iq3_nl(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    GGML_ASSERT(t->ne[0] % 64 == 0);
    GGML_ASSERT(offset + size <= ggml_nbytes(t));
    if (size == 0) {
        return;
    }

    // Direct single-block / single-row unpack (zero 32x amplification for MiniTail candidate rows).
    const size_t blocks_per_row   = (size_t) t->ne[0] / QK3_NL;
    const size_t row_bytes        = blocks_per_row * sizeof(block_iq3_nl);
    const size_t n_weight_tiles   = (size_t) t->ne[0] / HTP_TENSOR_TILE_K_IQ3_NL;
    const size_t n_col_tiles      = hex_round_up(t->ne[1], 32) / 32;
    const size_t matrix_size      = n_col_tiles * n_weight_tiles * HTP_TENSOR_TILE_SIZE_IQ3_NL;

    if ((offset % row_bytes) == 0 && (size % row_bytes) == 0) {
        const size_t start_row_abs = offset / row_bytes;
        const size_t n_rows_read   = size / row_bytes;
        const size_t ne1           = (size_t) t->ne[1];
        block_iq3_nl * dst_blk     = (block_iq3_nl *) data;
        for (size_t ri = 0; ri < n_rows_read; ++ri) {
            const size_t row_abs    = start_row_abs + ri;
            const size_t slice      = row_abs / ne1;
            const size_t row_index  = row_abs % ne1;
            const size_t ct         = row_index >> 5;
            const size_t row        = row_index & 31u;
            const uint8_t * ct_base = (const uint8_t *) t->data + slice * matrix_size +
                ct * n_weight_tiles * HTP_TENSOR_TILE_SIZE_IQ3_NL;
            block_iq3_nl * out_row  = dst_blk + ri * blocks_per_row;
            for (size_t kt = 0; kt < n_weight_tiles; ++kt) {
                const uint8_t * tile = ct_base + kt * HTP_TENSOR_TILE_SIZE_IQ3_NL;
                unpack_iq3_nl_half(out_row[2 * kt + 0], tile, row, 0);
                unpack_iq3_nl_half(out_row[2 * kt + 1], tile, row, 1);
            }
        }
        return;
    }

    const size_t first_block      = offset / sizeof(block_iq3_nl);
    const size_t end_block        = (offset + size + sizeof(block_iq3_nl) - 1) / sizeof(block_iq3_nl);
    const size_t blocks_per_slice = (size_t) t->ne[1] * blocks_per_row;

    for (size_t block_index = first_block; block_index < end_block; ++block_index) {
        const size_t slice      = block_index / blocks_per_slice;
        const size_t in_slice   = block_index % blocks_per_slice;
        const size_t row_index  = in_slice / blocks_per_row;
        const size_t blk_in_row = in_slice % blocks_per_row;
        const size_t kt         = blk_in_row >> 1;
        const int    half       = (int) (blk_in_row & 1u);
        const size_t ct         = row_index / 32;
        const size_t row        = row_index % 32;
        const uint8_t * tile    = (const uint8_t *) t->data + slice * matrix_size +
            (ct * n_weight_tiles + kt) * HTP_TENSOR_TILE_SIZE_IQ3_NL;

        block_iq3_nl blk = {};
        unpack_iq3_nl_half(blk, tile, row, half);

        const size_t block_begin = block_index * sizeof(block_iq3_nl);
        const size_t copy_begin  = (std::max)(block_begin, offset);
        const size_t copy_end    = (std::min)(block_begin + sizeof(block_iq3_nl), offset + size);
        memcpy((uint8_t *) data + copy_begin - offset,
               (const uint8_t *) &blk + copy_begin - block_begin,
               copy_end - copy_begin);
    }
}

// --- IQ2_NL_G16 (640 B / 32x64 tile = 5 x 128B, 0 B padding, g = 16, UE5M3 scale) ---
// Tile layout:
//   [0..127]   : qidx 0 (k=0..15)  packed 2-bit quants (4*row + l, 2*g)
//   [128..255] : qidx 1 (k=16..31) packed 2-bit quants (4*row + l, 2*g)
//   [256..383] : qidx 2 (k=32..47) packed 2-bit quants (4*row + l, 2*g)
//   [384..511] : qidx 3 (k=48..63) packed 2-bit quants (4*row + l, 2*g)
//   [512..543] : d0[0..31] (UE5M3 scales for k=0..15)
//   [544..575] : d1[0..31] (UE5M3 scales for k=16..31)
//   [576..607] : d2[0..31] (UE5M3 scales for k=32..47)
//   [608..639] : d3[0..31] (UE5M3 scales for k=48..63)

static void repack_iq2_nl_g16_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(offset == 0);
    GGML_ASSERT(t->ne[0] % 64 == 0);
    GGML_ASSERT(size == ggml_nbytes(t));

    const block_iq2_nl_g16 * src = (const block_iq2_nl_g16 *) data;
    const int64_t blocks_per_row = t->ne[0] / QK2_NL_G16;
    const int64_t n_col_tiles    = hex_round_up(t->ne[1], 32) / 32;
    const int64_t n_weight_tiles = t->ne[0] / HTP_TENSOR_TILE_K_IQ2_NL_G16;
    const size_t  matrix_size    = (size_t) n_col_tiles * n_weight_tiles * HTP_TENSOR_TILE_SIZE_IQ2_NL_G16;

    for (int64_t slice = 0; slice < t->ne[2] * t->ne[3]; ++slice) {
        const block_iq2_nl_g16 * src_slice = src + slice * t->ne[1] * blocks_per_row;
        uint8_t * dst_slice = (uint8_t *) t->data + slice * matrix_size;
        const size_t ct_bytes = (size_t) n_weight_tiles * HTP_TENSOR_TILE_SIZE_IQ2_NL_G16;

        repack_parallel_for_ct(matrix_size, (int) n_col_tiles, [&](int ct0, int ct1) {
            memset(dst_slice + (size_t) ct0 * ct_bytes, 0, (size_t) (ct1 - ct0) * ct_bytes);
            const int64_t r0 = (int64_t) ct0 * 32;
            const int64_t r1 = (std::min)((int64_t) ct1 * 32, t->ne[1]);
            for (int64_t row_index = r0; row_index < r1; ++row_index) {
                const int64_t ct  = row_index / 32;
                const int     row = (int) (row_index % 32);
                const block_iq2_nl_g16 * row_src = src_slice + row_index * blocks_per_row;
                for (int64_t kt = 0; kt < n_weight_tiles; ++kt) {
                    uint8_t * tile = dst_slice + (ct * n_weight_tiles + kt) * HTP_TENSOR_TILE_SIZE_IQ2_NL_G16;
                    for (int qidx = 0; qidx < 4; ++qidx) {
                        const block_iq2_nl_g16 * blk = row_src + 4 * kt + qidx;
                        uint8_t * out = tile + qidx * 128 + 4 * row;
                        for (int g = 0; g < 4; ++g) {
                            const uint8_t b = blk->qs[g];
                            const int sh = 2 * g;
                            out[0] |= (uint8_t) (((b >> 0) & 3u) << sh);
                            out[1] |= (uint8_t) (((b >> 2) & 3u) << sh);
                            out[2] |= (uint8_t) (((b >> 4) & 3u) << sh);
                            out[3] |= (uint8_t) (((b >> 6) & 3u) << sh);
                        }
                        tile[512 + qidx * 32 + row] = blk->d;
                    }
                }
            }
        });
    }
}

static inline void unpack_iq2_nl_g16_quarter(block_iq2_nl_g16 & blk, const uint8_t * tile, size_t row, int qidx) {
    blk.d = tile[512 + qidx * 32 + row];
    const uint8_t * q0 = tile + qidx * 128 + 4 * row;
    const uint8_t a0 = q0[0], a1 = q0[1], a2 = q0[2], a3 = q0[3];
    for (int g = 0; g < 4; ++g) {
        const int sh = 2 * g;
        blk.qs[g] = (uint8_t) ((((a0 >> sh) & 3u) << 0) |
                               (((a1 >> sh) & 3u) << 2) |
                               (((a2 >> sh) & 3u) << 4) |
                               (((a3 >> sh) & 3u) << 6));
    }
}

static void repack_tiled_iq2_nl_g16(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    GGML_ASSERT(t->ne[0] % 64 == 0);
    GGML_ASSERT(offset + size <= ggml_nbytes(t));
    if (size == 0) {
        return;
    }

    const size_t blocks_per_row   = (size_t) t->ne[0] / QK2_NL_G16;
    const size_t row_bytes        = blocks_per_row * sizeof(block_iq2_nl_g16);
    const size_t n_weight_tiles   = (size_t) t->ne[0] / HTP_TENSOR_TILE_K_IQ2_NL_G16;
    const size_t n_col_tiles      = hex_round_up(t->ne[1], 32) / 32;
    const size_t matrix_size      = n_col_tiles * n_weight_tiles * HTP_TENSOR_TILE_SIZE_IQ2_NL_G16;

    if ((offset % row_bytes) == 0 && (size % row_bytes) == 0) {
        const size_t start_row_abs = offset / row_bytes;
        const size_t n_rows_read   = size / row_bytes;
        const size_t ne1           = (size_t) t->ne[1];
        block_iq2_nl_g16 * dst_blk = (block_iq2_nl_g16 *) data;
        for (size_t ri = 0; ri < n_rows_read; ++ri) {
            const size_t row_abs    = start_row_abs + ri;
            const size_t slice      = row_abs / ne1;
            const size_t row_index  = row_abs % ne1;
            const size_t ct         = row_index >> 5;
            const size_t row        = row_index & 31u;
            const uint8_t * ct_base = (const uint8_t *) t->data + slice * matrix_size +
                ct * n_weight_tiles * HTP_TENSOR_TILE_SIZE_IQ2_NL_G16;
            block_iq2_nl_g16 * out_row = dst_blk + ri * blocks_per_row;
            for (size_t kt = 0; kt < n_weight_tiles; ++kt) {
                const uint8_t * tile = ct_base + kt * HTP_TENSOR_TILE_SIZE_IQ2_NL_G16;
                unpack_iq2_nl_g16_quarter(out_row[4 * kt + 0], tile, row, 0);
                unpack_iq2_nl_g16_quarter(out_row[4 * kt + 1], tile, row, 1);
                unpack_iq2_nl_g16_quarter(out_row[4 * kt + 2], tile, row, 2);
                unpack_iq2_nl_g16_quarter(out_row[4 * kt + 3], tile, row, 3);
            }
        }
        return;
    }

    const size_t first_block      = offset / sizeof(block_iq2_nl_g16);
    const size_t end_block        = (offset + size + sizeof(block_iq2_nl_g16) - 1) / sizeof(block_iq2_nl_g16);
    const size_t blocks_per_slice = (size_t) t->ne[1] * blocks_per_row;

    for (size_t block_index = first_block; block_index < end_block; ++block_index) {
        const size_t slice      = block_index / blocks_per_slice;
        const size_t in_slice   = block_index % blocks_per_slice;
        const size_t row_index  = in_slice / blocks_per_row;
        const size_t blk_in_row = in_slice % blocks_per_row;
        const size_t kt         = blk_in_row >> 2;
        const int    qidx       = (int) (blk_in_row & 3u);
        const size_t ct         = row_index / 32;
        const size_t row        = row_index % 32;
        const uint8_t * tile    = (const uint8_t *) t->data + slice * matrix_size +
            (ct * n_weight_tiles + kt) * HTP_TENSOR_TILE_SIZE_IQ2_NL_G16;

        block_iq2_nl_g16 blk = {};
        unpack_iq2_nl_g16_quarter(blk, tile, row, qidx);

        const size_t block_begin = block_index * sizeof(block_iq2_nl_g16);
        const size_t copy_begin  = (std::max)(block_begin, offset);
        const size_t copy_end    = (std::min)(block_begin + sizeof(block_iq2_nl_g16), offset + size);
        memcpy((uint8_t *) data + copy_begin - offset,
               (const uint8_t *) &blk + copy_begin - block_begin,
               copy_end - copy_begin);
    }
}

// --- IQ3_NL_G16 (896 B / 32x64 tile = 7 x 128B, 0 B padding, g = 16, UE5M3 scale) ---
// Tile layout:
//   [0..255]   : half 0 (k=0..31)  low 2-bit quants (sub 0: k=0..15, sub 1: k=16..31)
//   [256..383] : half 0 (k=0..31)  high 1-bit plane (128B, 4*row + l, bit = group 0..7)
//   [384..639] : half 1 (k=32..63) low 2-bit quants (sub 0: k=32..47, sub 1: k=48..63)
//   [640..767] : half 1 (k=32..63) high 1-bit plane (128B, 4*row + l, bit = group 0..7)
//   [768..799] : d0[0..31] (UE5M3 scales for k=0..15)
//   [800..831] : d1[0..31] (UE5M3 scales for k=16..31)
//   [832..863] : d2[0..31] (UE5M3 scales for k=32..47)
//   [864..895] : d3[0..31] (UE5M3 scales for k=48..63)

static void repack_iq3_nl_g16_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(offset == 0);
    GGML_ASSERT(t->ne[0] % 64 == 0);
    GGML_ASSERT(size == ggml_nbytes(t));

    const block_iq3_nl_g16 * src = (const block_iq3_nl_g16 *) data;
    const int64_t blocks_per_row = t->ne[0] / QK3_NL_G16;
    const int64_t n_col_tiles    = hex_round_up(t->ne[1], 32) / 32;
    const int64_t n_weight_tiles = t->ne[0] / HTP_TENSOR_TILE_K_IQ3_NL_G16;
    const size_t  matrix_size    = (size_t) n_col_tiles * n_weight_tiles * HTP_TENSOR_TILE_SIZE_IQ3_NL_G16;

    for (int64_t slice = 0; slice < t->ne[2] * t->ne[3]; ++slice) {
        const block_iq3_nl_g16 * src_slice = src + slice * t->ne[1] * blocks_per_row;
        uint8_t * dst_slice = (uint8_t *) t->data + slice * matrix_size;
        const size_t ct_bytes = (size_t) n_weight_tiles * HTP_TENSOR_TILE_SIZE_IQ3_NL_G16;

        repack_parallel_for_ct(matrix_size, (int) n_col_tiles, [&](int ct0, int ct1) {
            memset(dst_slice + (size_t) ct0 * ct_bytes, 0, (size_t) (ct1 - ct0) * ct_bytes);
            const int64_t r0 = (int64_t) ct0 * 32;
            const int64_t r1 = (std::min)((int64_t) ct1 * 32, t->ne[1]);
            for (int64_t row_index = r0; row_index < r1; ++row_index) {
                const int64_t ct  = row_index / 32;
                const int     row = (int) (row_index % 32);
                const block_iq3_nl_g16 * row_src = src_slice + row_index * blocks_per_row;
                for (int64_t kt = 0; kt < n_weight_tiles; ++kt) {
                    uint8_t * tile = dst_slice + (ct * n_weight_tiles + kt) * HTP_TENSOR_TILE_SIZE_IQ3_NL_G16;
                    for (int half = 0; half < 2; ++half) {
                        uint8_t * hdst = tile + half * 384;
                        uint8_t * ph   = hdst + 256 + 4 * row;
                        for (int sub = 0; sub < 2; ++sub) {
                            const int qidx = 2 * half + sub;
                            const block_iq3_nl_g16 * blk = row_src + 4 * kt + qidx;
                            uint8_t * out = hdst + sub * 128 + 4 * row;
                            for (int g = 0; g < 4; ++g) {
                                const uint8_t b = blk->qs[g];
                                const int sh = 2 * g;
                                out[0] |= (uint8_t) (((b >> 0) & 3u) << sh);
                                out[1] |= (uint8_t) (((b >> 2) & 3u) << sh);
                                out[2] |= (uint8_t) (((b >> 4) & 3u) << sh);
                                out[3] |= (uint8_t) (((b >> 6) & 3u) << sh);

                                const int group = sub * 4 + g;
                                const uint8_t h4 = (uint8_t) ((blk->qs[4 + (g >> 1)] >> (4 * (g & 1))) & 0x0Fu);
                                ph[0] |= (uint8_t) (((h4 >> 0) & 1u) << group);
                                ph[1] |= (uint8_t) (((h4 >> 1) & 1u) << group);
                                ph[2] |= (uint8_t) (((h4 >> 2) & 1u) << group);
                                ph[3] |= (uint8_t) (((h4 >> 3) & 1u) << group);
                            }
                            tile[768 + qidx * 32 + row] = blk->d;
                        }
                    }
                }
            }
        });
    }
}

static inline void unpack_iq3_nl_g16_quarter(block_iq3_nl_g16 & blk, const uint8_t * tile, size_t row, int qidx) {
    const int half = qidx >> 1;
    const int sub  = qidx & 1;
    blk.d = tile[768 + qidx * 32 + row];
    const uint8_t * hsrc = tile + half * 384;
    const uint8_t * q0   = hsrc + sub * 128 + 4 * row;
    const uint8_t * ph   = hsrc + 256 + 4 * row;
    const uint8_t a0 = q0[0], a1 = q0[1], a2 = q0[2], a3 = q0[3];
    const uint8_t p0 = ph[0], p1 = ph[1], p2 = ph[2], p3 = ph[3];
    for (int g = 0; g < 4; ++g) {
        const int sh = 2 * g;
        blk.qs[g] = (uint8_t) ((((a0 >> sh) & 3u) << 0) |
                               (((a1 >> sh) & 3u) << 2) |
                               (((a2 >> sh) & 3u) << 4) |
                               (((a3 >> sh) & 3u) << 6));
    }
    for (int g2 = 0; g2 < 2; ++g2) {
        const int g_lo = sub * 4 + 2 * g2;
        const int g_hi = g_lo + 1;
        const uint8_t h_lo = (uint8_t) ((((p0 >> g_lo) & 1u) << 0) |
                                        (((p1 >> g_lo) & 1u) << 1) |
                                        (((p2 >> g_lo) & 1u) << 2) |
                                        (((p3 >> g_lo) & 1u) << 3));
        const uint8_t h_hi = (uint8_t) ((((p0 >> g_hi) & 1u) << 0) |
                                        (((p1 >> g_hi) & 1u) << 1) |
                                        (((p2 >> g_hi) & 1u) << 2) |
                                        (((p3 >> g_hi) & 1u) << 3));
        blk.qs[4 + g2] = (uint8_t) (h_lo | (h_hi << 4));
    }
}

static void repack_tiled_iq3_nl_g16(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    GGML_ASSERT(t->ne[0] % 64 == 0);
    GGML_ASSERT(offset + size <= ggml_nbytes(t));
    if (size == 0) {
        return;
    }

    const size_t blocks_per_row   = (size_t) t->ne[0] / QK3_NL_G16;
    const size_t row_bytes        = blocks_per_row * sizeof(block_iq3_nl_g16);
    const size_t n_weight_tiles   = (size_t) t->ne[0] / HTP_TENSOR_TILE_K_IQ3_NL_G16;
    const size_t n_col_tiles      = hex_round_up(t->ne[1], 32) / 32;
    const size_t matrix_size      = n_col_tiles * n_weight_tiles * HTP_TENSOR_TILE_SIZE_IQ3_NL_G16;

    if ((offset % row_bytes) == 0 && (size % row_bytes) == 0) {
        const size_t start_row_abs = offset / row_bytes;
        const size_t n_rows_read   = size / row_bytes;
        const size_t ne1           = (size_t) t->ne[1];
        block_iq3_nl_g16 * dst_blk = (block_iq3_nl_g16 *) data;
        for (size_t ri = 0; ri < n_rows_read; ++ri) {
            const size_t row_abs    = start_row_abs + ri;
            const size_t slice      = row_abs / ne1;
            const size_t row_index  = row_abs % ne1;
            const size_t ct         = row_index >> 5;
            const size_t row        = row_index & 31u;
            const uint8_t * ct_base = (const uint8_t *) t->data + slice * matrix_size +
                ct * n_weight_tiles * HTP_TENSOR_TILE_SIZE_IQ3_NL_G16;
            block_iq3_nl_g16 * out_row = dst_blk + ri * blocks_per_row;
            for (size_t kt = 0; kt < n_weight_tiles; ++kt) {
                const uint8_t * tile = ct_base + kt * HTP_TENSOR_TILE_SIZE_IQ3_NL_G16;
                unpack_iq3_nl_g16_quarter(out_row[4 * kt + 0], tile, row, 0);
                unpack_iq3_nl_g16_quarter(out_row[4 * kt + 1], tile, row, 1);
                unpack_iq3_nl_g16_quarter(out_row[4 * kt + 2], tile, row, 2);
                unpack_iq3_nl_g16_quarter(out_row[4 * kt + 3], tile, row, 3);
            }
        }
        return;
    }

    const size_t first_block      = offset / sizeof(block_iq3_nl_g16);
    const size_t end_block        = (offset + size + sizeof(block_iq3_nl_g16) - 1) / sizeof(block_iq3_nl_g16);
    const size_t blocks_per_slice = (size_t) t->ne[1] * blocks_per_row;

    for (size_t block_index = first_block; block_index < end_block; ++block_index) {
        const size_t slice      = block_index / blocks_per_slice;
        const size_t in_slice   = block_index % blocks_per_slice;
        const size_t row_index  = in_slice / blocks_per_row;
        const size_t blk_in_row = in_slice % blocks_per_row;
        const size_t kt         = blk_in_row >> 2;
        const int    qidx       = (int) (blk_in_row & 3u);
        const size_t ct         = row_index / 32;
        const size_t row        = row_index % 32;
        const uint8_t * tile    = (const uint8_t *) t->data + slice * matrix_size +
            (ct * n_weight_tiles + kt) * HTP_TENSOR_TILE_SIZE_IQ3_NL_G16;

        block_iq3_nl_g16 blk = {};
        unpack_iq3_nl_g16_quarter(blk, tile, row, qidx);

        const size_t block_begin = block_index * sizeof(block_iq3_nl_g16);
        const size_t copy_begin  = (std::max)(block_begin, offset);
        const size_t copy_end    = (std::min)(block_begin + sizeof(block_iq3_nl_g16), offset + size);
        memcpy((uint8_t *) data + copy_begin - offset,
               (const uint8_t *) &blk + copy_begin - block_begin,
               copy_end - copy_begin);
    }
}

// --- IQ5_NL_G16 (1,408 B / 32x64 tile = 11 x 128B, 0 B padding, g = 16, UE5M3 scale) ---
// Tile layout:
//   [   0.. 511] : half 0 (k= 0..31) low 4-bit nibbles (4 x 128B, plane = g>>1, pos = 4*row + l, lo4=even g, hi4=odd g)
//   [ 512..1023] : half 1 (k=32..63) low 4-bit nibbles (4 x 128B, plane = g>>1, pos = 4*row + l, lo4=even g, hi4=odd g)
//   [1024..1151] : half 0 (k= 0..31) high 1-bit plane  (128B, pos = 4*row + l, bit = group 0..7)
//   [1152..1279] : half 1 (k=32..63) high 1-bit plane  (128B, pos = 4*row + l, bit = group 0..7)
//   [1280..1311] : d0[0..31] (UE5M3 scales for k= 0..15)
//   [1312..1343] : d1[0..31] (UE5M3 scales for k=16..31)
//   [1344..1375] : d2[0..31] (UE5M3 scales for k=32..47)
//   [1376..1407] : d3[0..31] (UE5M3 scales for k=48..63)

static void repack_iq5_nl_g16_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(offset == 0);
    GGML_ASSERT(t->ne[0] % 64 == 0);
    GGML_ASSERT(size == ggml_nbytes(t));

    const block_iq5_nl_g16 * src = (const block_iq5_nl_g16 *) data;
    const int64_t blocks_per_row = t->ne[0] / QK5_NL_G16;
    const int64_t n_col_tiles    = hex_round_up(t->ne[1], 32) / 32;
    const int64_t n_weight_tiles = t->ne[0] / HTP_TENSOR_TILE_K_IQ5_NL_G16;
    const size_t  matrix_size    = (size_t) n_col_tiles * n_weight_tiles * HTP_TENSOR_TILE_SIZE_IQ5_NL_G16;

    for (int64_t slice = 0; slice < t->ne[2] * t->ne[3]; ++slice) {
        const block_iq5_nl_g16 * src_slice = src + slice * t->ne[1] * blocks_per_row;
        uint8_t * dst_slice = (uint8_t *) t->data + slice * matrix_size;
        const size_t ct_bytes = (size_t) n_weight_tiles * HTP_TENSOR_TILE_SIZE_IQ5_NL_G16;

        repack_parallel_for_ct(matrix_size, (int) n_col_tiles, [&](int ct0, int ct1) {
            memset(dst_slice + (size_t) ct0 * ct_bytes, 0, (size_t) (ct1 - ct0) * ct_bytes);
            const int64_t r0 = (int64_t) ct0 * 32;
            const int64_t r1 = (std::min)((int64_t) ct1 * 32, t->ne[1]);
            for (int64_t row_index = r0; row_index < r1; ++row_index) {
                const int64_t ct  = row_index / 32;
                const int     row = (int) (row_index % 32);
                const block_iq5_nl_g16 * row_src = src_slice + row_index * blocks_per_row;
                for (int64_t kt = 0; kt < n_weight_tiles; ++kt) {
                    uint8_t * tile = dst_slice + (ct * n_weight_tiles + kt) * HTP_TENSOR_TILE_SIZE_IQ5_NL_G16;
                    for (int half = 0; half < 2; ++half) {
                        uint8_t * hlo = tile + half * 512;
                        uint8_t * ph  = tile + 1024 + half * 128 + 4 * row;
                        for (int sub = 0; sub < 2; ++sub) {
                            const int qidx = 2 * half + sub;
                            const block_iq5_nl_g16 * blk = row_src + 4 * kt + qidx;
                            for (int g = 0; g < 4; ++g) {
                                const int group = sub * 4 + g;
                                uint8_t * out = hlo + (group >> 1) * 128 + 4 * row;
                                const int sh = (group & 1) * 4;
                                const uint8_t b0 = blk->ql[2 * g + 0];
                                const uint8_t b1 = blk->ql[2 * g + 1];
                                out[0] |= (uint8_t) ((b0 & 0x0Fu) << sh);
                                out[1] |= (uint8_t) ((b0 >> 4)    << sh);
                                out[2] |= (uint8_t) ((b1 & 0x0Fu) << sh);
                                out[3] |= (uint8_t) ((b1 >> 4)    << sh);

                                const uint8_t h4 = (uint8_t) ((blk->qh[g >> 1] >> (4 * (g & 1))) & 0x0Fu);
                                ph[0] |= (uint8_t) (((h4 >> 0) & 1u) << group);
                                ph[1] |= (uint8_t) (((h4 >> 1) & 1u) << group);
                                ph[2] |= (uint8_t) (((h4 >> 2) & 1u) << group);
                                ph[3] |= (uint8_t) (((h4 >> 3) & 1u) << group);
                            }
                            tile[1280 + qidx * 32 + row] = blk->d;
                        }
                    }
                }
            }
        });
    }
}

static inline void unpack_iq5_nl_g16_quarter(block_iq5_nl_g16 & blk, const uint8_t * tile, size_t row, int qidx) {
    const int half = qidx >> 1;
    const int sub  = qidx & 1;
    blk.d = tile[1280 + qidx * 32 + row];
    const uint8_t * hlo = tile + half * 512;
    const uint8_t * ph  = tile + 1024 + half * 128 + 4 * row;
    blk.qh[0] = 0;
    blk.qh[1] = 0;
    for (int g = 0; g < 4; ++g) {
        const int group = sub * 4 + g;
        const uint8_t * in = hlo + (group >> 1) * 128 + 4 * row;
        const int sh = (group & 1) * 4;
        const uint8_t v0 = (in[0] >> sh) & 0x0Fu;
        const uint8_t v1 = (in[1] >> sh) & 0x0Fu;
        const uint8_t v2 = (in[2] >> sh) & 0x0Fu;
        const uint8_t v3 = (in[3] >> sh) & 0x0Fu;
        blk.ql[2 * g + 0] = (uint8_t) (v0 | (v1 << 4));
        blk.ql[2 * g + 1] = (uint8_t) (v2 | (v3 << 4));

        const uint8_t h4 = (uint8_t) ((((ph[0] >> group) & 1u) << 0) |
                                      (((ph[1] >> group) & 1u) << 1) |
                                      (((ph[2] >> group) & 1u) << 2) |
                                      (((ph[3] >> group) & 1u) << 3));
        blk.qh[g >> 1] |= (uint8_t) (h4 << (4 * (g & 1)));
    }
}

static void repack_tiled_iq5_nl_g16(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    GGML_ASSERT(t->ne[0] % 64 == 0);
    GGML_ASSERT(offset + size <= ggml_nbytes(t));
    if (size == 0) {
        return;
    }

    const size_t blocks_per_row   = (size_t) t->ne[0] / QK5_NL_G16;
    const size_t row_bytes        = blocks_per_row * sizeof(block_iq5_nl_g16);
    const size_t n_weight_tiles   = (size_t) t->ne[0] / HTP_TENSOR_TILE_K_IQ5_NL_G16;
    const size_t n_col_tiles      = (size_t) hex_round_up(t->ne[1], 32) / 32;
    const size_t matrix_size      = n_col_tiles * n_weight_tiles * HTP_TENSOR_TILE_SIZE_IQ5_NL_G16;
    const size_t slice_bytes      = (size_t) t->ne[1] * row_bytes;

    if (offset % row_bytes == 0 && size % row_bytes == 0) {
        const size_t first_row = offset / row_bytes;
        const size_t n_rows    = size / row_bytes;
        block_iq5_nl_g16 * dst = (block_iq5_nl_g16 *) data;
        for (size_t r = 0; r < n_rows; ++r) {
            const size_t global_row = first_row + r;
            const size_t slice      = global_row / (size_t) t->ne[1];
            const size_t row_index  = global_row % (size_t) t->ne[1];
            const size_t ct         = row_index / 32;
            const size_t row        = row_index % 32;
            const uint8_t * ct_base = (const uint8_t *) t->data + slice * matrix_size +
                ct * n_weight_tiles * HTP_TENSOR_TILE_SIZE_IQ5_NL_G16;
            block_iq5_nl_g16 * dst_row = dst + r * blocks_per_row;
            for (size_t kt = 0; kt < n_weight_tiles; ++kt) {
                const uint8_t * tile = ct_base + kt * HTP_TENSOR_TILE_SIZE_IQ5_NL_G16;
                for (int qidx = 0; qidx < 4; ++qidx) {
                    unpack_iq5_nl_g16_quarter(dst_row[4 * kt + qidx], tile, row, qidx);
                }
            }
        }
        return;
    }

    const size_t first_block      = offset / sizeof(block_iq5_nl_g16);
    const size_t end_block        = (offset + size + sizeof(block_iq5_nl_g16) - 1) / sizeof(block_iq5_nl_g16);
    const size_t blocks_per_slice = slice_bytes / sizeof(block_iq5_nl_g16);

    for (size_t block_index = first_block; block_index < end_block; ++block_index) {
        const size_t slice      = block_index / blocks_per_slice;
        const size_t in_slice   = block_index % blocks_per_slice;
        const size_t row_index  = in_slice / blocks_per_row;
        const size_t blk_in_row = in_slice % blocks_per_row;
        const size_t kt         = blk_in_row >> 2;
        const int    qidx       = (int) (blk_in_row & 3u);
        const size_t ct         = row_index / 32;
        const size_t row        = row_index % 32;
        const uint8_t * tile    = (const uint8_t *) t->data + slice * matrix_size +
            (ct * n_weight_tiles + kt) * HTP_TENSOR_TILE_SIZE_IQ5_NL_G16;

        block_iq5_nl_g16 blk = {};
        unpack_iq5_nl_g16_quarter(blk, tile, row, qidx);

        const size_t block_begin = block_index * sizeof(block_iq5_nl_g16);
        const size_t copy_begin  = (std::max)(block_begin, offset);
        const size_t copy_end    = (std::min)(block_begin + sizeof(block_iq5_nl_g16), offset + size);
        memcpy((uint8_t *) data + copy_begin - offset,
               (const uint8_t *) &blk + copy_begin - block_begin,
               copy_end - copy_begin);
    }
}

template <typename SrcT, typename ToFp16Fn>
static void repack_float_to_f16_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size, ToFp16Fn && to_fp16) {
    repack_to_tiled_grid_32<SrcT, 32>(t, data, offset, size, HTP_TENSOR_TILE_SIZE_F16,
        [&](uint8_t * tile_bytes, const SrcT * src_slice, int64_t ne0, int64_t ne1, int64_t row_stride, int ct, int kt) {
            uint16_t * tile_dst = (uint16_t *) tile_bytes;
#if defined(__ARM_NEON) || defined(__aarch64__)
            if (ct * 32 + 32 <= ne1 && kt * 32 + 32 <= ne0) {
                repack_neon_f16_tile(tile_dst, src_slice, row_stride, ct, kt);
                return;
            }
#endif
            for (int cp = 0; cp < 16; cp++) {
                const int64_t c0 = kt * 32 + cp * 2;
                const int64_t c1 = c0 + 1;
                for (int row = 0; row < 32; row++) {
                    const int64_t r = ct * 32 + row;
                    const SrcT * r_ptr = (r < ne1) ? &src_slice[r * row_stride] : nullptr;
                    tile_dst[cp * 64 + row * 2 + 0] = (r_ptr && c0 < ne0) ? to_fp16(r_ptr[c0]) : 0;
                    tile_dst[cp * 64 + row * 2 + 1] = (r_ptr && c1 < ne0) ? to_fp16(r_ptr[c1]) : 0;
                }
            }
        });
}

template <typename DstT, typename FromFp16Fn>
static void unpack_f16_tiled_to_float(void * data, const ggml_tensor * t, size_t offset, size_t size, FromFp16Fn && from_fp16) {
    unpack_from_tiled_grid_32<DstT, 32>(data, t, offset, size, HTP_TENSOR_TILE_SIZE_F16,
        [&](DstT * dst_slice, const uint8_t * tile_bytes, int64_t ne0, int64_t start_row, int64_t end_row, int64_t row_stride, int ct, int kt) {
            const uint16_t * tile_src = (const uint16_t *) tile_bytes;
            for (int cp = 0; cp < 16; cp++) {
                const int64_t c0 = kt * 32 + cp * 2;
                const int64_t c1 = c0 + 1;
                for (int row = 0; row < 32; row++) {
                    const int64_t r = ct * 32 + row;
                    if (r >= start_row && r < end_row) {
                        DstT * r_ptr = dst_slice + (r - start_row) * row_stride;
                        if (c0 < ne0) r_ptr[c0] = from_fp16(tile_src[cp * 64 + row * 2 + 0]);
                        if (c1 < ne0) r_ptr[c1] = from_fp16(tile_src[cp * 64 + row * 2 + 1]);
                    }
                }
            }
        });
}

// --- Generic K-Quant (super-block 256) grid walkers ---

template <typename BlockT, typename PackKtFn>
static void repack_kquant_to_tiled_grid(ggml_tensor * t, const void * data, size_t offset, size_t size,
                                        size_t tile_size, PackKtFn && pack_kt) {
    GGML_ASSERT(offset == 0);
    GGML_UNUSED(size);

    const BlockT * src_matrix = (const BlockT *) data;
    const int64_t ne0 = t->ne[0];
    const int64_t ne1 = t->ne[1];
    const int64_t ne2 = t->ne[2];
    const int64_t ne3 = t->ne[3];
    GGML_ASSERT(ne0 % QK_K == 0);

    const int n_col_tiles    = hex_round_up(ne1, 32) / 32;
    const int n_k_tiles      = hex_round_up(ne0, 32) / 32;
    const size_t matrix_size = (size_t) n_col_tiles * n_k_tiles * tile_size;
    const int64_t sb_per_row = ne0 / QK_K;

    for (int64_t slice_idx = 0; slice_idx < ne2 * ne3; slice_idx++) {
        const BlockT * src_slice = src_matrix + slice_idx * (ne1 * sb_per_row);
        uint8_t * matrix_dst     = (uint8_t *) t->data + slice_idx * matrix_size;
        const size_t ct_bytes    = (size_t) n_k_tiles * tile_size;

        repack_parallel_for_ct(matrix_size, n_col_tiles, [&](int ct0, int ct1) {
            // Padding rows and OR-ed bit planes require zeroed tiles
            memset(matrix_dst + (size_t) ct0 * ct_bytes, 0, (size_t) (ct1 - ct0) * ct_bytes);

            const int64_t r0 = (int64_t) ct0 * 32;
            const int64_t r1 = (std::min)((int64_t) ct1 * 32, ne1);
            for (int64_t r = r0; r < r1; r++) {
                const int ct  = (int) (r / 32);
                const int row = (int) (r % 32);
                const BlockT * src_row = src_slice + r * sb_per_row;

                for (int kt = 0; kt < n_k_tiles; kt++) {
                    uint8_t * tile = matrix_dst + ((size_t) ct * n_k_tiles + kt) * tile_size;
                    pack_kt(tile, &src_row[kt / 8], row, kt % 8);
                }
            }
        });
    }
}

template <typename BlockT, typename UnpackSbFn>
static void unpack_kquant_from_tiled_grid(void * data, const ggml_tensor * t, size_t offset, size_t size,
                                          size_t tile_size, UnpackSbFn && unpack_sb) {
    if (size == 0) {
        return;
    }

    uint8_t * dst_bytes = (uint8_t *) data;
    const int64_t ne0 = t->ne[0];
    const int64_t ne1 = t->ne[1];
    const int64_t ne2 = t->ne[2];
    const int64_t ne3 = t->ne[3];
    GGML_ASSERT(ne0 % QK_K == 0);

    const int n_col_tiles    = hex_round_up(ne1, 32) / 32;
    const int n_k_tiles      = hex_round_up(ne0, 32) / 32;
    const size_t matrix_size = (size_t) n_col_tiles * n_k_tiles * tile_size;
    const int64_t sb_per_row = ne0 / QK_K;

    const size_t row_size_bytes = ggml_row_size(t->type, ne0);
    const size_t slice_size     = (size_t) ne1 * row_size_bytes;
    const int64_t start_slice   = offset / slice_size;
    int64_t end_slice           = (offset + size + slice_size - 1) / slice_size;
    if (end_slice > ne2 * ne3) {
        end_slice = ne2 * ne3;
    }

    std::vector<BlockT> row_buf;

    for (int64_t slice_idx = start_slice; slice_idx < end_slice; slice_idx++) {
        const size_t cur_start_byte     = (std::max)(offset, (size_t) slice_idx * slice_size);
        const size_t cur_end_byte       = (std::min)(offset + size, (size_t) (slice_idx + 1) * slice_size);
        const size_t slice_offset_start = cur_start_byte - (size_t) slice_idx * slice_size;
        const size_t slice_offset_end   = cur_end_byte - (size_t) slice_idx * slice_size;

        const int64_t start_row = slice_offset_start / row_size_bytes;
        const int64_t end_row   = (std::min)((int64_t) ((slice_offset_end + row_size_bytes - 1) / row_size_bytes), ne1);

        uint8_t * slice_dst_bytes  = dst_bytes + (cur_start_byte - offset);
        const uint8_t * matrix_src = (const uint8_t *) t->data + slice_idx * matrix_size;

        const bool row_aligned = (slice_offset_start % row_size_bytes) == 0 &&
                                 (slice_offset_end   % row_size_bytes) == 0 &&
                                 ((uintptr_t) slice_dst_bytes % alignof(BlockT)) == 0;

        if (row_aligned) {
            BlockT * dst_slice = (BlockT *) slice_dst_bytes;
            for (int64_t r = start_row; r < end_row; r++) {
                const int ct  = (int) (r / 32);
                const int row = (int) (r % 32);
                BlockT * dst_row = dst_slice + (r - start_row) * sb_per_row;

                for (int64_t sb = 0; sb < sb_per_row; sb++) {
                    BlockT * b = &dst_row[sb];
                    memset(b, 0, sizeof(BlockT));
                    const uint8_t * sb_tiles = matrix_src + ((size_t) ct * n_k_tiles + sb * 8) * tile_size;
                    unpack_sb(b, sb_tiles, tile_size, row);
                }
            }
        } else {
            row_buf.resize((size_t) sb_per_row);
            for (int64_t r = start_row; r < end_row; r++) {
                const int ct  = (int) (r / 32);
                const int row = (int) (r % 32);
                for (int64_t sb = 0; sb < sb_per_row; sb++) {
                    BlockT * b = &row_buf[(size_t) sb];
                    memset(b, 0, sizeof(BlockT));
                    const uint8_t * sb_tiles = matrix_src + ((size_t) ct * n_k_tiles + sb * 8) * tile_size;
                    unpack_sb(b, sb_tiles, tile_size, row);
                }
                const size_t row_byte_lo = (size_t) r * row_size_bytes;
                const size_t row_byte_hi = row_byte_lo + row_size_bytes;
                const size_t copy_lo     = (std::max)(row_byte_lo, slice_offset_start);
                const size_t copy_hi     = (std::min)(row_byte_hi, slice_offset_end);
                memcpy(slice_dst_bytes + (copy_lo - slice_offset_start),
                       (const uint8_t *) row_buf.data() + (copy_lo - row_byte_lo),
                       copy_hi - copy_lo);
            }
        }
    }
}

// --- K-Quant Helpers & Per-Type Implementations (Q2_K, Q3_K, Q4_K, Q5_K, Q6_K) ---

#if !defined(__ARM_NEON) && !defined(__aarch64__)
// unsigned 6-bit value (0..63) of element e of a Q6_K block, same bit layout as dequantize_row_q6_K
static inline uint8_t q6_K_get_quant(const block_q6_K * b, int e) {
    const int c = e / 128;
    const int w = e % 128;
    const int g = w / 32;
    const int l = w % 32;
    const uint8_t * ql = b->ql + c * 64;
    const uint8_t * qh = b->qh + c * 32;
    uint8_t lo, hi;
    switch (g) {
        case 0:  lo = ql[l]      & 0xF; hi = (qh[l] >> 0) & 3; break;
        case 1:  lo = ql[l + 32] & 0xF; hi = (qh[l] >> 2) & 3; break;
        case 2:  lo = ql[l]      >> 4;  hi = (qh[l] >> 4) & 3; break;
        default: lo = ql[l + 32] >> 4;  hi = (qh[l] >> 6) & 3; break;
    }
    return (uint8_t) (lo | (hi << 4));
}
#endif

static void repack_q6_K_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    repack_kquant_to_tiled_grid<block_q6_K>(t, data, offset, size, HTP_TENSOR_TILE_SIZE_Q6_K,
        [](uint8_t * tile, const block_q6_K * b, int row, int kt_local) {
            const float d     = GGML_FP16_TO_FP32(b->d);
            uint8_t * lo_pl   = tile;
            uint8_t * hi_pl   = tile + 512;
            ggml_half * sc_pl = (ggml_half *) (tile + 768);

#if defined(__ARM_NEON) || defined(__aarch64__)
            repack_neon_q6_k(b, kt_local, lo_pl, hi_pl, row);
#else
            for (int lk = 0; lk < 32; lk++) {
                const uint8_t q6 = q6_K_get_quant(b, kt_local * 32 + lk);
                const int g   = lk >> 2;
                const int pos = row * 4 + (lk & 3);
                lo_pl[(g >> 1) * 128 + pos] |= (uint8_t) ((q6 & 0xF) << ((g & 1) * 4));
                hi_pl[(g >> 2) * 128 + pos] |= (uint8_t) ((q6 >> 4) << ((g & 3) * 2));
            }
#endif
            for (int sub = 0; sub < 2; sub++) {
                sc_pl[sub * 32 + row] = GGML_FP32_TO_FP16(d * (float) b->scales[kt_local * 2 + sub]);
            }
        });
}

static void repack_tiled_q6_K(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    unpack_kquant_from_tiled_grid<block_q6_K>(data, t, offset, size, HTP_TENSOR_TILE_SIZE_Q6_K,
        [](block_q6_K * b, const uint8_t * sb_tiles, size_t tile_size, int row) {
            float sub_scales[16];
            for (int kt_local = 0; kt_local < 8; kt_local++) {
                const uint8_t *   tile  = sb_tiles + kt_local * tile_size;
                const uint8_t *   lo_pl = tile;
                const uint8_t *   hi_pl = tile + 512;
                const ggml_half * sc_pl = (const ggml_half *) (tile + 768);

                const int c  = kt_local / 4;
                const int g  = kt_local % 4;
                uint8_t * ql = b->ql + c * 64;
                uint8_t * qh = b->qh + c * 32;

                for (int lk = 0; lk < 32; lk++) {
                    const int g_tile = lk >> 2;
                    const int pos    = row * 4 + (lk & 3);
                    const uint8_t lo = (lo_pl[(g_tile >> 1) * 128 + pos] >> ((g_tile & 1) * 4)) & 0xF;
                    const uint8_t hi = (hi_pl[(g_tile >> 2) * 128 + pos] >> ((g_tile & 3) * 2)) & 3;

                    switch (g) {
                        case 0:  ql[lk]      |= lo;        qh[lk] |= (hi << 0); break;
                        case 1:  ql[lk + 32] |= lo;        qh[lk] |= (hi << 2); break;
                        case 2:  ql[lk]      |= (lo << 4); qh[lk] |= (hi << 4); break;
                        default: ql[lk + 32] |= (lo << 4); qh[lk] |= (hi << 6); break;
                    }
                }

                for (int sub = 0; sub < 2; sub++) {
                    sub_scales[kt_local * 2 + sub] = GGML_FP16_TO_FP32(sc_pl[sub * 32 + row]);
                }
            }

            float max_abs_scale = 0.0f;
            for (int s = 0; s < 16; s++) {
                max_abs_scale = (std::max)(max_abs_scale, fabsf(sub_scales[s]));
            }

            if (max_abs_scale == 0.0f) {
                b->d = GGML_FP32_TO_FP16(0.0f);
            } else {
                b->d = GGML_FP32_TO_FP16(max_abs_scale / 127.0f);
                const float d_actual = GGML_FP16_TO_FP32(b->d);
                const float inv_d    = (d_actual != 0.0f) ? (1.0f / d_actual) : 0.0f;
                for (int s = 0; s < 16; s++) {
                    const int sc = (int) roundf(sub_scales[s] * inv_d);
                    b->scales[s] = (int8_t) (std::max)(-128, (std::min)(127, sc));
                }
            }
        });
}

#if !defined(__ARM_NEON) && !defined(__aarch64__)
// low 2 bits (0..3) of element e of a Q2_K or Q3_K block, same bit layout as dequantize_row_q2_K / q3_K
static inline uint8_t q2_3_K_get_low2(const uint8_t * qs, int e) {
    const int c = e / 128;
    const int j = (e % 128) / 32;
    const int l = e % 32;
    return (qs[c * 32 + l] >> (2 * j)) & 3;
}

// hmask bit of element e of a Q3_K block, same bit layout as dequantize_row_q3_K
static inline bool q3_K_get_hbit(const block_q3_K * b, int e) {
    const int c = e / 128;
    const int j = (e % 128) / 32;
    const int l = e % 32;
    return (b->hmask[l] >> (c * 4 + j)) & 1;
}
#endif

// signed 6-bit scale j (-32..31) of a Q3_K block, same packing as quantize_row_q3_K_ref
static inline int q3_K_get_scale(const uint8_t * scales, int j) {
    const int lo = (j < 8) ? (scales[j] & 0xF) : (scales[j - 8] >> 4);
    const int hi = (scales[8 + j % 4] >> (2 * (j / 4))) & 3;
    return (lo | (hi << 4)) - 32;
}

// read-back: find fp16 d and l[j] in [lmin, lmax] with fp16(d * l[j]) == prod[j] for all j, false if none
static bool hexagon_recover_k_scales(const ggml_half * prod, int n, int lmin, int lmax, ggml_half * d_out, int * l_out) {
    GGML_ASSERT(n <= 16);
    float pf[16];
    int jmax = 0;
    float abs_max = 0.0f;
    for (int j = 0; j < n; j++) {
        pf[j] = GGML_FP16_TO_FP32(prod[j]);
        const float a = fabsf(pf[j]);
        if (a > abs_max) {
            abs_max = a;
            jmax = j;
        }
    }
    const float pmax = pf[jmax];
    if (pmax == 0.0f) {
        *d_out = GGML_FP32_TO_FP16(0.0f);
        for (int j = 0; j < n; j++) {
            l_out[j] = 0;
        }
        return true;
    }

    // Pick a secondary non-zero index (preferably distinct magnitude) to reject wrong candidates in O(1)
    int jcheck = -1;
    float abs_chk = 0.0f;
    for (int j = 0; j < n; j++) {
        if (j == jmax) {
            continue;
        }
        const float a = fabsf(pf[j]);
        if (a > abs_chk && a < abs_max) {
            abs_chk = a;
            jcheck = j;
        }
    }
    if (jcheck < 0) {
        for (int j = 0; j < n; j++) {
            if (j != jmax && pf[j] != 0.0f) {
                jcheck = j;
                break;
            }
        }
    }

    // the quantizers put the largest scale at or near the range end, so try large |l| first
    const int lext = (std::max)(-lmin, lmax);
    for (int a = lext; a >= 1; a--) {
        for (int sign : { -1, 1 }) {
            const int lj = sign * a;
            if (lj < lmin || lj > lmax) {
                continue;
            }
            const ggml_half d0 = GGML_FP32_TO_FP16(pmax / (float) lj);
            uint16_t d0_bits;
            memcpy(&d0_bits, &d0, sizeof(d0_bits));
            for (int ulp : { 0, -1, 1 }) {
                const uint16_t bits = (uint16_t) (d0_bits + ulp);
                ggml_half d;
                memcpy(&d, &bits, sizeof(d));

                const float df = GGML_FP16_TO_FP32(d);
                if (!std::isfinite(df) || df == 0.0f) {
                    continue;
                }
                const float inv_df = 1.0f / df;
                if (jcheck >= 0) {
                    const int lc = (int) roundf(pf[jcheck] * inv_df);
                    if (lc < lmin || lc > lmax || GGML_FP32_TO_FP16(df * (float) lc) != prod[jcheck]) {
                        continue;
                    }
                }
                bool ok = true;
                for (int j = 0; j < n; j++) {
                    const int l = (int) roundf(pf[j] * inv_df);
                    if (l < lmin || l > lmax || GGML_FP32_TO_FP16(df * (float) l) != prod[j]) {
                        ok = false;
                        break;
                    }
                    l_out[j] = l;
                }
                if (ok) {
                    *d_out = d;
                    return true;
                }
            }
        }
    }
    return false;
}

static inline void repack_q3_K_quant_tile(uint8_t * tile, const block_q3_K * b, int row, int kt_local) {
    uint8_t * lo_pl  = tile;
    uint8_t * neg_pl = tile + 256;

#if defined(__ARM_NEON) || defined(__aarch64__)
    repack_neon_q2_3_k_low2(b->qs, kt_local, lo_pl, row);
    repack_neon_q3_k_hmask(b->hmask, kt_local, neg_pl, row);
#else
    for (int lk = 0; lk < 32; lk++) {
        const int e   = kt_local * 32 + lk;
        const int g   = lk >> 2;
        const int pos = row * 4 + (lk & 3);
        lo_pl[(g >> 2) * 128 + pos] |= (uint8_t) (q2_3_K_get_low2(b->qs, e) << ((g & 3) * 2));
        if (!q3_K_get_hbit(b, e)) {
            neg_pl[pos] |= (uint8_t) (1 << g);
        }
    }
#endif
}

static inline void unpack_q3_K_quant_tile(block_q3_K & block, const uint8_t * tile, int row, int kt) {
    const uint8_t * lo0 = tile + row * 4;
    const uint8_t * lo1 = lo0 + 128;
    const uint8_t * neg = tile + 256 + row * 4;
    uint8_t * qs_dst    = block.qs + (kt >> 2) * 32;
    const int q_shift   = 2 * (kt & 3);

    const uint8_t a0 = lo0[0], a1 = lo0[1], a2 = lo0[2], a3 = lo0[3];
    const uint8_t b0 = lo1[0], b1 = lo1[1], b2 = lo1[2], b3 = lo1[3];
    const uint8_t n0 = (uint8_t) ~neg[0], n1 = (uint8_t) ~neg[1];
    const uint8_t n2 = (uint8_t) ~neg[2], n3 = (uint8_t) ~neg[3];

    for (int g = 0; g < 4; ++g) {
        const int sh   = 2 * g;
        const int base = 4 * g;
        qs_dst[base + 0] |= (uint8_t) (((a0 >> sh) & 3u) << q_shift);
        qs_dst[base + 1] |= (uint8_t) (((a1 >> sh) & 3u) << q_shift);
        qs_dst[base + 2] |= (uint8_t) (((a2 >> sh) & 3u) << q_shift);
        qs_dst[base + 3] |= (uint8_t) (((a3 >> sh) & 3u) << q_shift);
        block.hmask[base + 0] |= (uint8_t) (((n0 >> g) & 1u) << kt);
        block.hmask[base + 1] |= (uint8_t) (((n1 >> g) & 1u) << kt);
        block.hmask[base + 2] |= (uint8_t) (((n2 >> g) & 1u) << kt);
        block.hmask[base + 3] |= (uint8_t) (((n3 >> g) & 1u) << kt);
    }
    for (int g = 0; g < 4; ++g) {
        const int sh   = 2 * g;
        const int base = 16 + 4 * g;
        const int hg   = 4 + g;
        qs_dst[base + 0] |= (uint8_t) (((b0 >> sh) & 3u) << q_shift);
        qs_dst[base + 1] |= (uint8_t) (((b1 >> sh) & 3u) << q_shift);
        qs_dst[base + 2] |= (uint8_t) (((b2 >> sh) & 3u) << q_shift);
        qs_dst[base + 3] |= (uint8_t) (((b3 >> sh) & 3u) << q_shift);
        block.hmask[base + 0] |= (uint8_t) (((n0 >> hg) & 1u) << kt);
        block.hmask[base + 1] |= (uint8_t) (((n1 >> hg) & 1u) << kt);
        block.hmask[base + 2] |= (uint8_t) (((n2 >> hg) & 1u) << kt);
        block.hmask[base + 3] |= (uint8_t) (((n3 >> hg) & 1u) << kt);
    }
}

// The compact layout is a plain re-packing of Q3_K super-blocks, so its constants
// must stay in sync with block_q3_K: 32 rows of one 256-value super-block per group,
// and 8 k32 tiles of (256 B low-2-bit quants + 128 B sign bits) per group.
static_assert(32 * sizeof(block_q3_K) == HTP_Q3K_COMPACT_GROUP_BYTES,
              "HTP_Q3K_COMPACT_GROUP_BYTES must match 32 block_q3_K");
static_assert(8 * (256 + 128) == HTP_Q3K_COMPACT_QUANTS_BYTES,
              "HTP_Q3K_COMPACT_QUANTS_BYTES must match 8 k32 quant tiles");
static_assert(HTP_Q3K_COMPACT_QUANTS_BYTES + 32 * sizeof(ggml_half) + 12 * 32 == HTP_Q3K_COMPACT_GROUP_BYTES,
              "group must be quants + 32 fp16 multipliers + 12x32 scale bytes");
static_assert(HTP_Q3K_COMPACT_SCALES_OFFSET == HTP_Q3K_COMPACT_QUANTS_BYTES + 32 * sizeof(ggml_half),
              "HTP_Q3K_COMPACT_SCALES_OFFSET must follow the multipliers");

void htp_repack_q3k_compact(void * dst, const void * raw, int64_t ne0, int64_t ne1) {
    GGML_ASSERT(ne0 > 0 && ne0 <= UINT32_MAX && ne0 % QK_K == 0 && ne1 > 0);
    const size_t blocks_per_row = ne0 / QK_K;
    const size_t slab_size = htp_q3k_compact_slab_size((uint32_t) ne0);
    const uint64_t slab_count = ((uint64_t) ne1 + 31) / 32;
    GGML_ASSERT(slab_size > 0 && slab_count <= SIZE_MAX / slab_size);

    const auto * blocks = (const block_q3_K *) raw;
    auto * slab = (uint8_t *) dst;
    for (int64_t n = 0; n < ne1; n += 32, slab += slab_size) {
        const int rows = (int) std::min<int64_t>(32, ne1 - n);
        memset(slab, 0, slab_size);
        for (size_t kb = 0; kb < blocks_per_row; kb++) {
            uint8_t * group = slab + kb * HTP_Q3K_COMPACT_GROUP_BYTES;
            uint8_t * multipliers = group + HTP_Q3K_COMPACT_QUANTS_BYTES;
            uint8_t * scales = group + HTP_Q3K_COMPACT_SCALES_OFFSET;

            for (int row = 0; row < rows; row++) {
                const block_q3_K * b = blocks + ((size_t) n + row) * blocks_per_row + kb;
                for (int kt = 0; kt < 8; kt++) {
                    repack_q3_K_quant_tile(group + kt * (HTP_Q3K_COMPACT_QUANTS_BYTES / 8), b, row, kt);
                }
                memcpy(multipliers + row * sizeof(b->d), &b->d, sizeof(b->d));
                for (size_t i = 0; i < sizeof(b->scales); i++) {
                    scales[i * 32 + row] = b->scales[i];
                }
            }

            // A zero signed scale is encoded as 32. Together with a +0 multiplier,
            // this makes the expanded padding match the tiled layout's +0 scales.
            if (rows < 32) {
                for (int i = 8; i < 12; i++) {
                    memset(scales + i * 32 + rows, 0xAA, 32 - rows);
                }
            }
        }
    }
}

void htp_unpack_q3k_compact(void * raw, const ggml_tensor * tensor, size_t offset, size_t size) {
    GGML_ASSERT(offset <= ggml_nbytes(tensor) && size <= ggml_nbytes(tensor) - offset);
    const size_t blocks_per_row = tensor->ne[0] / QK_K;
    const size_t rows_per_slot = tensor->ne[1];
    const size_t slab_size = htp_q3k_compact_slab_size((uint32_t) tensor->ne[0]);
    const size_t slot_size = ((rows_per_slot + 31) / 32) * slab_size;
    auto * dst = static_cast<uint8_t *>(raw);
    const auto * packed = static_cast<const uint8_t *>(tensor->data);

    while (size != 0) {
        const size_t block_index = offset / sizeof(block_q3_K);
        const size_t row_index = block_index / blocks_per_row;
        const size_t slot = row_index / rows_per_slot;
        const size_t slot_row = row_index % rows_per_slot;
        const size_t row = slot_row % 32;
        const uint8_t * group = packed + slot * slot_size + (slot_row / 32) * slab_size
            + (block_index % blocks_per_row) * HTP_Q3K_COMPACT_GROUP_BYTES;
        block_q3_K block = {};
        for (int kt = 0; kt < 8; kt++) {
            unpack_q3_K_quant_tile(block, group + kt * (HTP_Q3K_COMPACT_QUANTS_BYTES / 8), row, kt);
        }
        memcpy(&block.d, group + HTP_Q3K_COMPACT_QUANTS_BYTES + row * sizeof(block.d), sizeof(block.d));
        for (size_t i = 0; i < sizeof(block.scales); i++) {
            block.scales[i] = group[HTP_Q3K_COMPACT_SCALES_OFFSET + i * 32 + row];
        }
        const size_t inside = offset % sizeof(block);
        const size_t bytes = (std::min)(size, sizeof(block) - inside);
        memcpy(dst, reinterpret_cast<const uint8_t *>(&block) + inside, bytes);
        dst += bytes;
        offset += bytes;
        size -= bytes;
    }
}

static void repack_q3_K_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    repack_kquant_to_tiled_grid<block_q3_K>(t, data, offset, size, HTP_TENSOR_TILE_SIZE_Q3_K,
        [](uint8_t * tile, const block_q3_K * b, int row, int kt_local) {
            const float d     = GGML_FP16_TO_FP32(b->d);
            ggml_half * sc_pl = (ggml_half *) (tile + 384);

            repack_q3_K_quant_tile(tile, b, row, kt_local);
            for (int sub = 0; sub < 2; sub++) {
                sc_pl[sub * 32 + row] = GGML_FP32_TO_FP16(d * (float) q3_K_get_scale(b->scales, kt_local * 2 + sub));
            }
        });
}

static void repack_tiled_q3_K(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    unpack_kquant_from_tiled_grid<block_q3_K>(data, t, offset, size, HTP_TENSOR_TILE_SIZE_Q3_K,
        [](block_q3_K * b, const uint8_t * sb_tiles, size_t tile_size, int row) {
            ggml_half sub_scales[16];
            for (int kt_local = 0; kt_local < 8; kt_local++) {
                const uint8_t *   tile   = sb_tiles + kt_local * tile_size;
                const ggml_half * sc_pl  = (const ggml_half *) (tile + 384);

                unpack_q3_K_quant_tile(*b, tile, row, kt_local);

                for (int sub = 0; sub < 2; sub++) {
                    sub_scales[kt_local * 2 + sub] = sc_pl[sub * 32 + row];
                }
            }

            int ls[16];
            if (!hexagon_recover_k_scales(sub_scales, 16, -32, 31, &b->d, ls)) {
                float max_scale = 0.0f;
                for (int s = 0; s < 16; s++) {
                    if (fabsf(GGML_FP16_TO_FP32(sub_scales[s])) > fabsf(max_scale)) {
                        max_scale = GGML_FP16_TO_FP32(sub_scales[s]);
                    }
                }
                b->d = GGML_FP32_TO_FP16(-max_scale / 32.0f);
                const float d_actual = GGML_FP16_TO_FP32(b->d);
                const float inv_d    = (d_actual != 0.0f) ? (1.0f / d_actual) : 0.0f;
                for (int s = 0; s < 16; s++) {
                    ls[s] = (std::max)(-32, (std::min)(31, (int) roundf(GGML_FP16_TO_FP32(sub_scales[s]) * inv_d)));
                }
            }

            for (int s = 0; s < 16; s++) {
                const int l = ls[s] + 32;
                if (s < 8) {
                    b->scales[s] = l & 0xF;
                } else {
                    b->scales[s - 8] |= (uint8_t) ((l & 0xF) << 4);
                }
                b->scales[s % 4 + 8] |= (uint8_t) ((l >> 4) << (2 * (s / 4)));
            }
        });
}

static void repack_q2_K_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    repack_kquant_to_tiled_grid<block_q2_K>(t, data, offset, size, HTP_TENSOR_TILE_SIZE_Q2_K,
        [](uint8_t * tile, const block_q2_K * b, int row, int kt_local) {
            uint8_t * lo_pl   = tile;
            uint8_t * sc_pl   = tile + 256;
            ggml_half * dd_pl = (ggml_half *) (tile + 320);

#if defined(__ARM_NEON) || defined(__aarch64__)
            repack_neon_q2_3_k_low2(b->qs, kt_local, lo_pl, row);
#else
            for (int lk = 0; lk < 32; lk++) {
                const int g   = lk >> 2;
                const int pos = row * 4 + (lk & 3);
                lo_pl[(g >> 2) * 128 + pos] |= (uint8_t) (q2_3_K_get_low2(b->qs, kt_local * 32 + lk) << ((g & 3) * 2));
            }
#endif
            for (int sub = 0; sub < 2; sub++) {
                sc_pl[sub * 32 + row] = b->scales[kt_local * 2 + sub];
            }
            if (row / 8 == kt_local % 4) {
                dd_pl[row % 8] = kt_local < 4 ? b->d : (ggml_half) (b->dmin ^ 0x8000);
            }
        });
}

static void repack_tiled_q2_K(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    unpack_kquant_from_tiled_grid<block_q2_K>(data, t, offset, size, HTP_TENSOR_TILE_SIZE_Q2_K,
        [](block_q2_K * b, const uint8_t * sb_tiles, size_t tile_size, int row) {
            for (int kt_local = 0; kt_local < 8; kt_local++) {
                const uint8_t *   tile  = sb_tiles + kt_local * tile_size;
                const uint8_t *   lo_pl = tile;
                const uint8_t *   sc_pl = tile + 256;
                const ggml_half * dd_pl = (const ggml_half *) (tile + 320);

                for (int lk = 0; lk < 32; lk++) {
                    const int e   = kt_local * 32 + lk;
                    const int g   = lk >> 2;
                    const int pos = row * 4 + (lk & 3);
                    const uint8_t lo = (lo_pl[(g >> 2) * 128 + pos] >> ((g & 3) * 2)) & 3;
                    b->qs[(e / 128) * 32 + e % 32] |= (uint8_t) (lo << (2 * ((e % 128) / 32)));
                }

                for (int sub = 0; sub < 2; sub++) {
                    b->scales[kt_local * 2 + sub] = sc_pl[sub * 32 + row];
                }
                if (row / 8 == kt_local % 4) {
                    if (kt_local < 4) {
                        b->d = dd_pl[row % 8];
                    } else {
                        b->dmin = (ggml_half) (dd_pl[row % 8] ^ 0x8000);
                    }
                }
            }
        });
}

static inline void get_scale_min_k4(int j, const uint8_t * q, uint8_t * d, uint8_t * m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >>  4) | ((q[j - 0] >> 6) << 4);
    }
}

static inline void pack_k4_scales_mins(uint8_t * scales, ggml_half * d, ggml_half * dmin,
                                       const float * sub_scales, const float * sub_mins) {
    float max_scale = 0.0f;
    float max_min   = 0.0f;
    for (int j = 0; j < 8; j++) {
        if (sub_scales[j] > max_scale) max_scale = sub_scales[j];
        if (sub_mins[j]   > max_min)   max_min   = sub_mins[j];
    }

    float inv_scale = 0.0f;
    if (max_scale > 0.0f) {
        *d = GGML_FP32_TO_FP16(max_scale / 63.0f);
        const float d_actual = GGML_FP16_TO_FP32(*d);
        inv_scale = (d_actual > 0.0f) ? (1.0f / d_actual) : 0.0f;
    } else {
        *d = GGML_FP32_TO_FP16(0.0f);
    }

    float inv_min = 0.0f;
    if (max_min > 0.0f) {
        *dmin = GGML_FP32_TO_FP16(max_min / 63.0f);
        const float dmin_actual = GGML_FP16_TO_FP32(*dmin);
        inv_min = (dmin_actual > 0.0f) ? (1.0f / dmin_actual) : 0.0f;
    } else {
        *dmin = GGML_FP32_TO_FP16(0.0f);
    }

    for (int j = 0; j < 8; j++) {
        uint8_t ls = (std::min)((uint8_t) 63, (uint8_t) roundf(inv_scale * sub_scales[j]));
        uint8_t lm = (std::min)((uint8_t) 63, (uint8_t) roundf(inv_min * sub_mins[j]));
        if (j < 4) {
            scales[j]     = ls;
            scales[j + 4] = lm;
        } else {
            scales[j + 4] = (ls & 0xF) | ((lm & 0xF) << 4);
            scales[j - 4] |= ((ls >> 4) << 6);
            scales[j - 0] |= ((lm >> 4) << 6);
        }
    }
}

template <typename BlockT>
static inline void repack_k4_quants(uint8_t * tile_dst, const BlockT * b, int row, int kt_local,
                                    int64_t sb_per_row, bool use_neon) {
#if defined(__ARM_NEON) || defined(__aarch64__)
    if (use_neon) {
        if ((row & 7) == 0) {
            const uint8_t * qs[8];
            for (int rr = 0; rr < 8; ++rr) {
                qs[rr] = b[rr * sb_per_row].qs + (kt_local / 2) * 32;
            }
            repack_neon_k4_rows(qs, tile_dst, row, (kt_local & 1) != 0);
        }
        return;
    }
#else
    GGML_UNUSED(sb_per_row);
    GGML_UNUSED(use_neon);
#endif
    const uint8_t * qs_sub = b->qs + (kt_local / 2) * 32;
    const int shift = (kt_local & 1) ? 4 : 0;

    for (int cp = 0; cp < 16; cp++) {
        const uint8_t q0 = (qs_sub[2 * cp + 0] >> shift) & 0x0F;
        const uint8_t q1 = (qs_sub[2 * cp + 1] >> shift) & 0x0F;
        tile_dst[cp * 32 + row] = (uint8_t) ((q1 << 4) | q0);
    }
}

static void repack_q4_K_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    const int64_t sb_per_row = t->ne[0] / QK_K;
    const bool    use_neon   = (t->ne[1] % 8 == 0);
    repack_kquant_to_tiled_grid<block_q4_K>(t, data, offset, size, HTP_TENSOR_TILE_SIZE_Q4_K,
        [sb_per_row, use_neon](uint8_t * tile_dst, const block_q4_K * b, int row, int kt_local) {
            const float d    = GGML_FP16_TO_FP32(b->d);
            const float dmin = GGML_FP16_TO_FP32(b->dmin);

            uint8_t sc, m;
            get_scale_min_k4(kt_local, b->scales, &sc, &m);

            repack_k4_quants(tile_dst, b, row, kt_local, sb_per_row, use_neon);

            ggml_half * scale_dst = (ggml_half *) (tile_dst + 512);
            scale_dst[2 * row + 0] = GGML_FP32_TO_FP16(d * (float) sc);
            scale_dst[2 * row + 1] = GGML_FP32_TO_FP16(-dmin * (float) m);
        });
}

static void repack_tiled_q4_K(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    unpack_kquant_from_tiled_grid<block_q4_K>(data, t, offset, size, HTP_TENSOR_TILE_SIZE_Q4_K,
        [](block_q4_K * b, const uint8_t * sb_tiles, size_t tile_size, int row) {
            float sub_scales[8];
            float sub_mins[8];

            for (int kt_local = 0; kt_local < 8; kt_local++) {
                const uint8_t *   tile_src  = sb_tiles + kt_local * tile_size;
                const ggml_half * scale_src = (const ggml_half *) (tile_src + 512);

                uint8_t * qs_sub = b->qs + (kt_local / 2) * 32;
                const int shift  = (kt_local & 1) ? 4 : 0;

                for (int cp = 0; cp < 16; cp++) {
                    const uint8_t val = tile_src[cp * 32 + row];
                    qs_sub[2 * cp + 0] |= (uint8_t) ((val & 0x0F) << shift);
                    qs_sub[2 * cp + 1] |= (uint8_t) ((val >> 4)   << shift);
                }

                const float D = GGML_FP16_TO_FP32(scale_src[2 * row + 0]);
                const float M = GGML_FP16_TO_FP32(scale_src[2 * row + 1]);
                sub_scales[kt_local] = (D > 0.0f) ? D : 0.0f;
                sub_mins[kt_local]   = (-M > 0.0f) ? -M : 0.0f;
            }

            pack_k4_scales_mins(b->scales, &b->d, &b->dmin, sub_scales, sub_mins);
        });
}

static void repack_q5_K_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    const int64_t sb_per_row = t->ne[0] / QK_K;
    const bool    use_neon   = (t->ne[1] % 8 == 0);
    repack_kquant_to_tiled_grid<block_q5_K>(t, data, offset, size, HTP_TENSOR_TILE_SIZE_Q5_K,
        [sb_per_row, use_neon](uint8_t * tile_dst, const block_q5_K * b, int row, int kt_local) {
            const float d     = GGML_FP16_TO_FP32(b->d);
            const float dmin  = GGML_FP16_TO_FP32(b->dmin);
            uint8_t * plane   = tile_dst + 640;

            uint8_t sc, m;
            get_scale_min_k4(kt_local, b->scales, &sc, &m);

            repack_k4_quants(tile_dst, b, row, kt_local, sb_per_row, use_neon);

            const uint8_t hbit = (uint8_t) (1 << kt_local);
#if defined(__ARM_NEON) || defined(__aarch64__)
            repack_neon_q5_k_qh(b->qh, hbit, plane, row);
#else
            for (int cp = 0; cp < 16; cp++) {
                const int i    = cp / 4;
                const int lane = (cp % 4) * 32 + row;
                if (b->qh[2 * cp + 0] & hbit) {
                    plane[lane] |= (uint8_t) (1 << (2 * i));
                }
                if (b->qh[2 * cp + 1] & hbit) {
                    plane[lane] |= (uint8_t) (1 << (2 * i + 1));
                }
            }
#endif

            ggml_half * scale_dst = (ggml_half *) (tile_dst + 512);
            scale_dst[2 * row + 0] = GGML_FP32_TO_FP16(d * (float) sc);
            scale_dst[2 * row + 1] = GGML_FP32_TO_FP16(-dmin * (float) m);
        });
}

static void repack_tiled_q5_K(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    unpack_kquant_from_tiled_grid<block_q5_K>(data, t, offset, size, HTP_TENSOR_TILE_SIZE_Q5_K,
        [](block_q5_K * b, const uint8_t * sb_tiles, size_t tile_size, int row) {
            float sub_scales[8];
            float sub_mins[8];

            for (int kt_local = 0; kt_local < 8; kt_local++) {
                const uint8_t *   tile_src  = sb_tiles + kt_local * tile_size;
                const uint8_t *   plane     = tile_src + 640;
                const ggml_half * scale_src = (const ggml_half *) (tile_src + 512);

                uint8_t * qs_sub   = b->qs + (kt_local / 2) * 32;
                const int shift    = (kt_local & 1) ? 4 : 0;
                const uint8_t hbit = (uint8_t) (1 << kt_local);

                for (int cp = 0; cp < 16; cp++) {
                    const uint8_t val = tile_src[cp * 32 + row];
                    qs_sub[2 * cp + 0] |= (uint8_t) ((val & 0x0F) << shift);
                    qs_sub[2 * cp + 1] |= (uint8_t) ((val >> 4)   << shift);

                    const int i    = cp / 4;
                    const int lane = (cp % 4) * 32 + row;
                    if (plane[lane] & (1 << (2 * i))) {
                        b->qh[2 * cp + 0] |= hbit;
                    }
                    if (plane[lane] & (1 << (2 * i + 1))) {
                        b->qh[2 * cp + 1] |= hbit;
                    }
                }

                const float D = GGML_FP16_TO_FP32(scale_src[2 * row + 0]);
                const float M = GGML_FP16_TO_FP32(scale_src[2 * row + 1]);
                sub_scales[kt_local] = (D > 0.0f) ? D : 0.0f;
                sub_mins[kt_local]   = (-M > 0.0f) ? -M : 0.0f;
            }

            pack_k4_scales_mins(b->scales, &b->d, &b->dmin, sub_scales, sub_mins);
        });
}

static inline void q1_0_tiled_bit_location(int k, int row, int & byte_offset, int & bit) {
    const int quarter = k / 32;
    const int kq      = k % 32;

    byte_offset = quarter * 128 + 4 * row + (kq % 4);
    bit         = kq / 4;
}

static void repack_q1_0_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    const block_q1_0 * src_matrix = (const block_q1_0 *) data;
    const int64_t ne0 = t->ne[0];
    const int64_t ne1 = t->ne[1];
    const int64_t ne2 = t->ne[2];
    const int64_t ne3 = t->ne[3];
    const int n_col_tiles = hex_round_up(ne1, 32) / 32;
    const int n_k_tiles = ne0 / QK1_0;
    const size_t tile_size = HTP_TENSOR_TILE_SIZE_Q1_0;
    const size_t matrix_size = (size_t) n_col_tiles * n_k_tiles * tile_size;
    const size_t slice_size = ne1 * ggml_row_size(t->type, ne0);
    const int64_t start_slice = offset / slice_size;
    const int64_t end_slice = (std::min)((int64_t) ((offset + size + slice_size - 1) / slice_size), ne2 * ne3);

    GGML_ASSERT(ne0 % QK1_0 == 0);

    for (int64_t slice_idx = start_slice; slice_idx < end_slice; slice_idx++) {
        const block_q1_0 * src_slice = src_matrix + (slice_idx - start_slice) * ne1 * n_k_tiles;
        uint8_t * matrix_dst = (uint8_t *) t->data + slice_idx * matrix_size;

        repack_parallel_for_ct(matrix_size, n_col_tiles, [&](int ct0, int ct1) {
            for (int ct = ct0; ct < ct1; ct++) {
                for (int kt = 0; kt < n_k_tiles; kt++) {
                    uint8_t * tile_dst = matrix_dst + ((size_t) ct * n_k_tiles + kt) * tile_size;
                    ggml_half * scale_dst = (ggml_half *) (tile_dst + 512);
                    memset(tile_dst, 0, tile_size);

                    for (int row = 0; row < 32; row++) {
                        const int64_t r = ct * 32 + row;
                        if (r >= ne1) {
                            continue;
                        }

                        const block_q1_0 & block = src_slice[r * n_k_tiles + kt];
                        scale_dst[row] = block.d;
#if defined(__ARM_NEON) || defined(__aarch64__)
                        repack_neon_q1_0_block(block.qs, tile_dst, row);
#else
                        for (int k = 0; k < QK1_0; k++) {
                            int byte_offset;
                            int bit;
                            q1_0_tiled_bit_location(k, row, byte_offset, bit);
                            if (block.qs[k / 8] & (1u << (k % 8))) {
                                tile_dst[byte_offset] |= (uint8_t) (1u << bit);
                            }
                        }
#endif
                    }
                }
            }
        });
    }
}

static void repack_tiled_q1_0(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    if (size == 0) {
        return;
    }

    uint8_t * dst_bytes = (uint8_t *) data;
    const int64_t ne0 = t->ne[0];
    const int64_t ne1 = t->ne[1];
    const int64_t ne2 = t->ne[2];
    const int64_t ne3 = t->ne[3];
    const int n_col_tiles = hex_round_up(ne1, 32) / 32;
    const int n_k_tiles = ne0 / QK1_0;
    const size_t tile_size = HTP_TENSOR_TILE_SIZE_Q1_0;
    const size_t matrix_size = (size_t) n_col_tiles * n_k_tiles * tile_size;
    const size_t row_size_bytes = ggml_row_size(t->type, ne0);
    const size_t slice_size = (size_t) ne1 * row_size_bytes;
    const int64_t start_slice = offset / slice_size;
    const int64_t end_slice = (std::min)((int64_t) ((offset + size + slice_size - 1) / slice_size), ne2 * ne3);

    GGML_ASSERT(ne0 % QK1_0 == 0);
    std::vector<block_q1_0> strip_buf;

    auto unpack_ct = [&](block_q1_0 * out, const uint8_t * matrix_src, int ct, int64_t base_row, int64_t lo_row, int64_t hi_row) {
        const int64_t tile_base = (int64_t) ct * 32;
        const int row_lo = (int) (std::max)(int64_t(0),  lo_row - tile_base);
        const int row_hi = (int) (std::min)(int64_t(32), hi_row - tile_base);
        for (int kt = 0; kt < n_k_tiles; kt++) {
            const uint8_t * tile_src = matrix_src + ((size_t) ct * n_k_tiles + kt) * tile_size;
            const ggml_half * scale_src = (const ggml_half *) (tile_src + 512);

            for (int row = row_lo; row < row_hi; row++) {
                const int64_t r = tile_base + row;
                block_q1_0 & block = out[(r - base_row) * n_k_tiles + kt];
                memset(block.qs, 0, sizeof(block.qs));
                block.d = scale_src[row];
                for (int k = 0; k < QK1_0; k++) {
                    int byte_offset;
                    int bit;
                    q1_0_tiled_bit_location(k, row, byte_offset, bit);
                    if (tile_src[byte_offset] & (1u << bit)) {
                        block.qs[k / 8] |= (uint8_t) (1u << (k % 8));
                    }
                }
            }
        }
    };

    for (int64_t slice_idx = start_slice; slice_idx < end_slice; slice_idx++) {
        const size_t cur_start_byte     = (std::max)(offset, (size_t) slice_idx * slice_size);
        const size_t cur_end_byte       = (std::min)(offset + size, (size_t) (slice_idx + 1) * slice_size);
        const size_t slice_offset_start = cur_start_byte - (size_t) slice_idx * slice_size;
        const size_t slice_offset_end   = cur_end_byte - (size_t) slice_idx * slice_size;
        const int64_t start_row         = slice_offset_start / row_size_bytes;
        const int64_t end_row           = (std::min)((int64_t) ((slice_offset_end + row_size_bytes - 1) / row_size_bytes), ne1);
        uint8_t * slice_dst_bytes       = dst_bytes + (cur_start_byte - offset);
        const uint8_t * matrix_src      = (const uint8_t *) t->data + slice_idx * matrix_size;

        const bool row_aligned = (slice_offset_start % row_size_bytes) == 0 &&
                                 (slice_offset_end   % row_size_bytes) == 0 &&
                                 ((uintptr_t) slice_dst_bytes % alignof(block_q1_0)) == 0;

        if (row_aligned) {
            block_q1_0 * dst_slice = (block_q1_0 *) slice_dst_bytes;
            for (int ct = (int) (start_row / 32); ct < (int) ((end_row + 31) / 32); ct++) {
                unpack_ct(dst_slice, matrix_src, ct, start_row, start_row, end_row);
            }
        } else {
            for (int ct = (int) (start_row / 32); ct < (int) ((end_row + 31) / 32); ct++) {
                const int64_t ct_row_lo = (std::max)(start_row, (int64_t) ct * 32);
                const int64_t ct_row_hi = (std::min)(end_row,   (int64_t) (ct + 1) * 32);
                if (ct_row_lo >= ct_row_hi) {
                    continue;
                }
                strip_buf.resize((size_t) (ct_row_hi - ct_row_lo) * (size_t) n_k_tiles);
                unpack_ct(strip_buf.data(), matrix_src, ct, ct_row_lo, ct_row_lo, ct_row_hi);
                const size_t strip_byte_lo = (size_t) ct_row_lo * row_size_bytes;
                const size_t strip_byte_hi = (size_t) ct_row_hi * row_size_bytes;
                const size_t copy_lo       = (std::max)(strip_byte_lo, slice_offset_start);
                const size_t copy_hi       = (std::min)(strip_byte_hi, slice_offset_end);
                memcpy(slice_dst_bytes + (copy_lo - slice_offset_start),
                       (const uint8_t *) strip_buf.data() + (copy_lo - strip_byte_lo),
                       copy_hi - copy_lo);
            }
        }
    }
}

// IQ3_XXS tiled layout (392 B per 32x32 tile; 8 tiles = 3136 B = 32 x 98 B, zero byte inflation):
//   [  0..127]: qs grid indices for groups g=0..3 (byte g*32 + row)
//   [128..255]: qs grid indices for groups g=4..7 (byte (g-4)*32 + row)
//   [256..383]: scales_and_signs uint32_t for row 0..31 (4 B/row)
//   [384..391]: fp16 super-block scale d for 4 rows per tile (row = kt_local*4 + 0..3)
static void repack_iq3_xxs_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    repack_kquant_to_tiled_grid<block_iq3_xxs>(t, data, offset, size, HTP_TENSOR_TILE_SIZE_IQ3_XXS,
        [](uint8_t * tile, const block_iq3_xxs * b, int row, int kt_local) {
            const uint8_t * qs  = b->qs + kt_local * 8;
            const uint8_t * sas = b->qs + QK_K / 4 + kt_local * 4;
            for (int g = 0; g < 4; g++) {
                tile[g * 32 + row]       = qs[g];
                tile[128 + g * 32 + row] = qs[4 + g];
            }
            memcpy(tile + 256 + row * 4, sas, 4);
            if (row / 4 == kt_local) {
                memcpy(tile + 384 + (row % 4) * 2, &b->d, sizeof(b->d));
            }
        });
}

static void repack_tiled_iq3_xxs(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    unpack_kquant_from_tiled_grid<block_iq3_xxs>(data, t, offset, size, HTP_TENSOR_TILE_SIZE_IQ3_XXS,
        [](block_iq3_xxs * b, const uint8_t * sb_tiles, size_t tile_size, int row) {
            for (int kt_local = 0; kt_local < 8; kt_local++) {
                const uint8_t * tile = sb_tiles + kt_local * tile_size;
                uint8_t * qs  = b->qs + kt_local * 8;
                uint8_t * sas = b->qs + QK_K / 4 + kt_local * 4;
                for (int g = 0; g < 4; g++) {
                    qs[g]     = tile[g * 32 + row];
                    qs[4 + g] = tile[128 + g * 32 + row];
                }
                memcpy(sas, tile + 256 + row * 4, 4);
                if (row / 4 == kt_local) {
                    memcpy(&b->d, tile + 384 + (row % 4) * 2, sizeof(b->d));
                }
            }
        });
}

// --- Top-level Repack / Unpack Dispatchers ---

void htp_repack_tensor_tiled(ggml_tensor * tensor, const void * data, size_t size) {
    switch (tensor->type) {
        case GGML_TYPE_Q1_0:
            repack_q1_0_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_IQ4_NL:
            repack_q4_0_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_Q4_1:
            repack_q4_1_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_Q5_0:
            repack_q5_0_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_Q5_1:
            repack_q5_1_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_Q8_0:
            repack_q8_0_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_MXFP4:
            repack_mxfp4_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_Q2_0:
            repack_q2_0_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_IQ2_NL:
            repack_iq2_nl_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_IQ3_NL:
            repack_iq3_nl_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_IQ2_NL_G16:
            repack_iq2_nl_g16_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_IQ3_NL_G16:
            repack_iq3_nl_g16_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_IQ5_NL_G16:
            repack_iq5_nl_g16_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_Q2_K:
            repack_q2_K_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_IQ3_XXS:
            repack_iq3_xxs_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_Q3_K:
            repack_q3_K_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_Q4_K:
            repack_q4_K_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_Q5_K:
            repack_q5_K_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_Q6_K:
            repack_q6_K_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_F16:
            repack_float_to_f16_tiled<uint16_t>(tensor, data, 0, size,
                [](uint16_t v) { return v; });
            break;
        case GGML_TYPE_F32:
            repack_float_to_f16_tiled<float>(tensor, data, 0, size,
                [](float v) { return (uint16_t) GGML_FP32_TO_FP16(v); });
            break;
        case GGML_TYPE_BF16:
            repack_float_to_f16_tiled<ggml_bf16_t>(tensor, data, 0, size,
                [](ggml_bf16_t v) { return (uint16_t) GGML_FP32_TO_FP16(GGML_BF16_TO_FP32(v)); });
            break;
        default:
            break;
    }
}

void htp_repack_tensor_tiled_st(ggml_tensor * tensor, const void * data, size_t size) {
    struct guard {
        bool prev;
        guard() : prev(g_repack_single_thread) { g_repack_single_thread = true; }
        ~guard() { g_repack_single_thread = prev; }
    } g;
    htp_repack_tensor_tiled(tensor, data, size);
}

void htp_unpack_tensor_tiled(void * data, const ggml_tensor * tensor, size_t offset, size_t size) {
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor));

    switch (tensor->type) {
        case GGML_TYPE_Q1_0:
            repack_tiled_q1_0(data, tensor, offset, size);
            break;
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_IQ4_NL:
            repack_tiled_q4_0(data, tensor, offset, size);
            break;
        case GGML_TYPE_Q4_1:
            repack_tiled_q4_1(data, tensor, offset, size);
            break;
        case GGML_TYPE_Q5_0:
            repack_tiled_q5_0(data, tensor, offset, size);
            break;
        case GGML_TYPE_Q5_1:
            repack_tiled_q5_1(data, tensor, offset, size);
            break;
        case GGML_TYPE_Q8_0:
            repack_tiled_q8_0(data, tensor, offset, size);
            break;
        case GGML_TYPE_MXFP4:
            repack_tiled_mxfp4(data, tensor, offset, size);
            break;
        case GGML_TYPE_Q2_0:
            repack_tiled_q2_0(data, tensor, offset, size);
            break;
        case GGML_TYPE_IQ2_NL:
            repack_tiled_iq2_nl(data, tensor, offset, size);
            break;
        case GGML_TYPE_IQ3_NL:
            repack_tiled_iq3_nl(data, tensor, offset, size);
            break;
        case GGML_TYPE_IQ2_NL_G16:
            repack_tiled_iq2_nl_g16(data, tensor, offset, size);
            break;
        case GGML_TYPE_IQ3_NL_G16:
            repack_tiled_iq3_nl_g16(data, tensor, offset, size);
            break;
        case GGML_TYPE_IQ5_NL_G16:
            repack_tiled_iq5_nl_g16(data, tensor, offset, size);
            break;
        case GGML_TYPE_Q2_K:
            repack_tiled_q2_K(data, tensor, offset, size);
            break;
        case GGML_TYPE_IQ3_XXS:
            repack_tiled_iq3_xxs(data, tensor, offset, size);
            break;
        case GGML_TYPE_Q3_K:
            repack_tiled_q3_K(data, tensor, offset, size);
            break;
        case GGML_TYPE_Q4_K:
            repack_tiled_q4_K(data, tensor, offset, size);
            break;
        case GGML_TYPE_Q5_K:
            repack_tiled_q5_K(data, tensor, offset, size);
            break;
        case GGML_TYPE_Q6_K:
            repack_tiled_q6_K(data, tensor, offset, size);
            break;
        case GGML_TYPE_F16:
            unpack_f16_tiled_to_float<uint16_t>(data, tensor, offset, size,
                [](uint16_t v) { return v; });
            break;
        case GGML_TYPE_F32:
            unpack_f16_tiled_to_float<float>(data, tensor, offset, size,
                [](uint16_t v) { return ggml_fp16_to_fp32((ggml_fp16_t) v); });
            break;
        case GGML_TYPE_BF16:
            unpack_f16_tiled_to_float<ggml_bf16_t>(data, tensor, offset, size,
                [](uint16_t v) { return ggml_fp32_to_bf16(ggml_fp16_to_fp32((ggml_fp16_t) v)); });
            break;
        default:
            memcpy(data, (const char *) tensor->data + offset, size);
            break;
    }
}
