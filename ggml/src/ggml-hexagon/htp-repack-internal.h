#ifndef HTP_REPACK_INTERNAL_H
#define HTP_REPACK_INTERNAL_H

#include "htp-repack.h"

#include "ggml-impl.h"
#include "ggml-quants.h"

#include <algorithm>
#include <cstring>
#include <thread>
#include <vector>

#if defined(__ARM_NEON) || defined(__aarch64__)
#    include <arm_neon.h>
#endif

// Private cross-TU declarations for ggml/src/ggml-hexagon/htp-repack*.cpp.
// Public ABI remains exclusively in htp-repack.h.

int htp_repack_num_threads(size_t slice_bytes, int n_col_tiles);

template <typename Fn>
static inline void repack_parallel_for_ct(size_t slice_bytes, int n_col_tiles, Fn && fn) {
    const int n_threads = htp_repack_num_threads(slice_bytes, n_col_tiles);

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

#if defined(__ARM_NEON) || defined(__aarch64__)
static inline void repack_neon_transpose8x8(const uint8x8_t rows[8], uint8x8_t columns[8]) {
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

static inline uint8x8_t repack_neon_pack_4bit_pairs(uint8x8_t first, uint8x8_t second, bool high) {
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

static inline void repack_store_u32(uint8_t * dst, uint32_t v) {
    memcpy(dst, &v, sizeof(v));
}
#endif

// K-quant and IQ codebook tiled repackers / unpackers (htp-repack-kquant-iq.cpp)
void htp_repack_iq2_nl_tiled(struct ggml_tensor * t, const void * data, size_t offset, size_t size);
void htp_unpack_iq2_nl_tiled(void * data, const struct ggml_tensor * t, size_t offset, size_t size);
void htp_repack_iq3_nl_tiled(struct ggml_tensor * t, const void * data, size_t offset, size_t size);
void htp_unpack_iq3_nl_tiled(void * data, const struct ggml_tensor * t, size_t offset, size_t size);
void htp_repack_iq2_nl_g16_tiled(struct ggml_tensor * t, const void * data, size_t offset, size_t size);
void htp_unpack_iq2_nl_g16_tiled(void * data, const struct ggml_tensor * t, size_t offset, size_t size);
void htp_repack_iq3_nl_g16_tiled(struct ggml_tensor * t, const void * data, size_t offset, size_t size);
void htp_unpack_iq3_nl_g16_tiled(void * data, const struct ggml_tensor * t, size_t offset, size_t size);
void htp_repack_iq5_nl_g16_tiled(struct ggml_tensor * t, const void * data, size_t offset, size_t size);
void htp_unpack_iq5_nl_g16_tiled(void * data, const struct ggml_tensor * t, size_t offset, size_t size);

void htp_repack_q2_K_tiled(struct ggml_tensor * t, const void * data, size_t offset, size_t size);
void htp_unpack_q2_K_tiled(void * data, const struct ggml_tensor * t, size_t offset, size_t size);
void htp_repack_q3_K_tiled(struct ggml_tensor * t, const void * data, size_t offset, size_t size);
void htp_unpack_q3_K_tiled(void * data, const struct ggml_tensor * t, size_t offset, size_t size);
void htp_repack_q4_K_tiled(struct ggml_tensor * t, const void * data, size_t offset, size_t size);
void htp_unpack_q4_K_tiled(void * data, const struct ggml_tensor * t, size_t offset, size_t size);
void htp_repack_q5_K_tiled(struct ggml_tensor * t, const void * data, size_t offset, size_t size);
void htp_unpack_q5_K_tiled(void * data, const struct ggml_tensor * t, size_t offset, size_t size);
void htp_repack_q6_K_tiled(struct ggml_tensor * t, const void * data, size_t offset, size_t size);
void htp_unpack_q6_K_tiled(void * data, const struct ggml_tensor * t, size_t offset, size_t size);
void htp_repack_iq3_xxs_tiled(struct ggml_tensor * t, const void * data, size_t offset, size_t size);
void htp_unpack_iq3_xxs_tiled(void * data, const struct ggml_tensor * t, size_t offset, size_t size);

#endif // HTP_REPACK_INTERNAL_H
