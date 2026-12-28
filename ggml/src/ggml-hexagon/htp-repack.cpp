#include "htp-repack-internal.h"

// --- 4-bit block-32 nibble helpers (shared by Q4_0, IQ4_NL, Q4_1, MXFP4) ---

static inline void unpack_nibbles_32(uint8_t * dst, const uint8_t * qs) {
    for (unsigned int i = 0; i < 16; ++i) {
        dst[i + 0]  = qs[i] & 0x0F;
        dst[i + 16] = qs[i] >> 4;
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

#if defined(__ARM_NEON) || defined(__aarch64__)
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

int htp_repack_num_threads(size_t slice_bytes, int n_col_tiles) {
    if (!g_repack_single_thread && slice_bytes > 128 * 1024 && n_col_tiles >= 2) {
        return std::min(4, n_col_tiles);
    }
    return 1;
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

// --- Q2_0 (576 B / 32x64 tile) ---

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

// --- Q1_0 (576 B / 32x128 tile) ---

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

// --- Float Types (F16, F32, BF16 -> f16_tiled HMX layout) ---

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
            htp_repack_iq2_nl_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_IQ3_NL:
            htp_repack_iq3_nl_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_IQ2_NL_G16:
            htp_repack_iq2_nl_g16_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_IQ3_NL_G16:
            htp_repack_iq3_nl_g16_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_IQ5_NL_G16:
            htp_repack_iq5_nl_g16_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_Q2_K:
            htp_repack_q2_K_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_IQ3_XXS:
            htp_repack_iq3_xxs_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_Q3_K:
            htp_repack_q3_K_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_Q4_K:
            htp_repack_q4_K_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_Q5_K:
            htp_repack_q5_K_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_Q6_K:
            htp_repack_q6_K_tiled(tensor, data, 0, size);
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
            htp_unpack_iq2_nl_tiled(data, tensor, offset, size);
            break;
        case GGML_TYPE_IQ3_NL:
            htp_unpack_iq3_nl_tiled(data, tensor, offset, size);
            break;
        case GGML_TYPE_IQ2_NL_G16:
            htp_unpack_iq2_nl_g16_tiled(data, tensor, offset, size);
            break;
        case GGML_TYPE_IQ3_NL_G16:
            htp_unpack_iq3_nl_g16_tiled(data, tensor, offset, size);
            break;
        case GGML_TYPE_IQ5_NL_G16:
            htp_unpack_iq5_nl_g16_tiled(data, tensor, offset, size);
            break;
        case GGML_TYPE_Q2_K:
            htp_unpack_q2_K_tiled(data, tensor, offset, size);
            break;
        case GGML_TYPE_IQ3_XXS:
            htp_unpack_iq3_xxs_tiled(data, tensor, offset, size);
            break;
        case GGML_TYPE_Q3_K:
            htp_unpack_q3_K_tiled(data, tensor, offset, size);
            break;
        case GGML_TYPE_Q4_K:
            htp_unpack_q4_K_tiled(data, tensor, offset, size);
            break;
        case GGML_TYPE_Q5_K:
            htp_unpack_q5_K_tiled(data, tensor, offset, size);
            break;
        case GGML_TYPE_Q6_K:
            htp_unpack_q6_K_tiled(data, tensor, offset, size);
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
