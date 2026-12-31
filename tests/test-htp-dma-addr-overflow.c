// Regression test for ILP32 32-bit multiplication overflow before widening to
// 64-bit dma_addr_t (40-bit DMA64 addressing on Hexagon v81/v85).
//
// Exercises exact production code in:
//   - ggml/src/ggml-hexagon/htp/dma-queue.c (dma_queue_push_fallback_2d / 1d)
//   - ggml/src/ggml-hexagon/htp/dma-queue.h (dma_queue_push contiguous path)
//   - ggml/src/ggml-hexagon/htp/dma-copy.h  (dma_cpy_push_2d_chunked,
//     dma_cpy_sametype_reshape_contig, dma_cpy_sametype_sameshape_range)
//
// Can be built and run both on LP64 hosts (CTest + ASan/UBSan) and natively as
// ILP32 on Hexagon v81/v85 via hexagon-clang + hexagon-sim.

#include <inttypes.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HTP_DMA_HOST_TEST 1
#ifndef __HVX_ARCH__
#define __HVX_ARCH__ 81
#endif

#ifndef FARF
#define FARF(level, ...) ((void) 0)
#endif

#include "htp-ops.h"
#include "hex-common.h"

// ---------------------------------------------------------------------------
// Deterministic mock DMA engine hooks for capturing 40-bit DMA64 descriptors
// ---------------------------------------------------------------------------
#define MAX_RECORDED_DESCS 1024

typedef struct {
    uint64_t dst;
    uint64_t src;
    uint32_t dst_stride;
    uint32_t src_stride;
    uint32_t row_size;
    uint32_t nrows;
    uint32_t desc_size;
    uint32_t desc_type;
} recorded_desc_t;

typedef struct {
    recorded_desc_t descs[MAX_RECORDED_DESCS];
    uint32_t        recorded_count;
    uint64_t        total_count;
    uint64_t        total_bytes;
    uint64_t        last_dst;
    uint64_t        last_src;
    uint32_t        last_row_size;
    uint32_t        last_nrows;
    uint32_t        last_dst_stride;
    uint32_t        last_src_stride;
} dma_recorder_t;

static dma_recorder_t g_rec;

static void recorder_reset(void) {
    memset(&g_rec, 0, sizeof(g_rec));
}

static inline uint64_t hex_get_cycles(void) {
    return 0;
}

static inline void hex_pause(void) {
}

static inline unsigned int dmpoll(void) {
    return 0;
}

static inline void dmlink_impl(void * cur, void * next);
#define dmlink(cur, next) dmlink_impl((cur), (next))

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunknown-pragmas"
#endif
#include "dma-queue.c"
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
#include "dma-copy.h"

static inline void dmlink_impl(void * cur, void * next) {
    (void) cur;
    dma_descriptor_2d * d = (dma_descriptor_2d *) next;

    recorded_desc_t rec;
    memset(&rec, 0, sizeof(rec));
    rec.desc_size = d->desc_size;

    if (d->desc_size == 1) {
        rec.dst        = ((uint64_t) d->dst_upper << 32) | (uint64_t) d->dst;
        rec.src        = ((uint64_t) d->src_upper << 32) | (uint64_t) d->src;
        rec.dst_stride = d->dst_stride;
        rec.src_stride = d->src_stride;
        rec.row_size   = d->row_size;
        rec.nrows      = ((uint32_t) d->nrows_hi << 8) | (uint32_t) d->nrows_lo;
        rec.desc_type  = d->desc_type;
    } else {
        dma_descriptor_1d * d1 = (dma_descriptor_1d *) next;
        rec.dst        = (uint64_t) d1->dst;
        rec.src        = (uint64_t) d1->src;
        rec.dst_stride = d1->size;
        rec.src_stride = d1->size;
        rec.row_size   = d1->size;
        rec.nrows      = d1->size ? 1u : 0u;
        rec.desc_type  = 0;
    }

    if (g_rec.recorded_count < MAX_RECORDED_DESCS) {
        g_rec.descs[g_rec.recorded_count++] = rec;
    }
    g_rec.total_count++;
    g_rec.total_bytes     += (uint64_t) rec.row_size * (uint64_t) rec.nrows;
    g_rec.last_dst         = rec.dst;
    g_rec.last_src         = rec.src;
    g_rec.last_row_size    = rec.row_size;
    g_rec.last_nrows       = rec.nrows;
    g_rec.last_dst_stride  = rec.dst_stride;
    g_rec.last_src_stride  = rec.src_stride;

    // Immediately complete descriptor so flush/pop never spins.
    d->done = 1;
}

static uint8_t g_queue_mem[4096] __attribute__((aligned(128)));

static dma_queue_t init_test_queue(void) {
    memset(g_queue_mem, 0, sizeof(g_queue_mem));
    dma_queue_t q = dma_queue_init(g_queue_mem, 16, NULL);
    return q;
}

static int g_failures = 0;

#define CHECK_EQ_U64(label, actual, expected)                                                      \
    do {                                                                                           \
        const uint64_t _a = (uint64_t) (actual);                                                   \
        const uint64_t _e = (uint64_t) (expected);                                                 \
        if (_a != _e) {                                                                            \
            fprintf(stderr, "[FAIL] %s: actual=0x%" PRIx64 " (%" PRIu64 ") != expected=0x%" PRIx64 \
                            " (%" PRIu64 ")\n",                                                    \
                    (label), _a, _a, _e, _e);                                                      \
            g_failures++;                                                                          \
        }                                                                                          \
    } while (0)

// 1. dma_queue_push_fallback_2d: cur_rows * stride >= 4 GiB must not wrap on ILP32.
static void test_fallback_2d_addr_overflow(void) {
    dma_queue_t q = init_test_queue();
    recorder_reset();

    const dma_addr_t dst_base   = 0x1000000000ULL;
    const dma_addr_t src_base   = 0x2000000000ULL;
    const size_t     dst_stride = 65538u; // 65535 * 65538 = 0x10000FFFE (> UINT32_MAX)
    const size_t     src_stride = 65540u; // 65535 * 65540 = 0x10002FFFC (> UINT32_MAX)
    const size_t     row_size   = 64u;
    const size_t     nrows      = (size_t) DMA_MAX_NROWS + 1u; // 65536

    const bool ok = dma_queue_push_fallback_2d(
            q, dma_make_data(dst_base, src_base), dst_stride, src_stride, row_size, nrows);
    dma_queue_flush(q);

    CHECK_EQ_U64("fallback_2d ok", ok ? 1u : 0u, 1u);
    CHECK_EQ_U64("fallback_2d desc count", g_rec.total_count, 2u);
    if (g_rec.recorded_count >= 2) {
        CHECK_EQ_U64("fallback_2d chunk0 dst", g_rec.descs[0].dst, dst_base);
        CHECK_EQ_U64("fallback_2d chunk0 src", g_rec.descs[0].src, src_base);
        CHECK_EQ_U64("fallback_2d chunk0 nrows", g_rec.descs[0].nrows, DMA_MAX_NROWS);
        CHECK_EQ_U64("fallback_2d chunk1 dst",
                     g_rec.descs[1].dst,
                     dst_base + (uint64_t) DMA_MAX_NROWS * (uint64_t) dst_stride);
        CHECK_EQ_U64("fallback_2d chunk1 src",
                     g_rec.descs[1].src,
                     src_base + (uint64_t) DMA_MAX_NROWS * (uint64_t) src_stride);
        CHECK_EQ_U64("fallback_2d chunk1 nrows", g_rec.descs[1].nrows, 1u);
        CHECK_EQ_U64("fallback_2d chunk1 desc_type", g_rec.descs[1].desc_type, 10u);
    }
}

// 2. dma_queue_push contiguous path: row_size * nrows >= 4 GiB must not wrap/truncate.
static void test_push_contig_4gib_no_truncation(void) {
    // 2a. Exact 4 GiB: 65536 * 65536 wraps to 0 on 32-bit!
    {
        dma_queue_t q = init_test_queue();
        recorder_reset();

        const dma_addr_t dst_base = 0x1000000000ULL;
        const dma_addr_t src_base = 0x2000000000ULL;
        const size_t     row_size = 65536u;
        const size_t     nrows    = 65536u;
        const uint64_t   expected = (uint64_t) row_size * (uint64_t) nrows;

        const bool ok = dma_queue_push(
                q, dma_make_data(dst_base, src_base), row_size, row_size, row_size, nrows);
        dma_queue_flush(q);

        CHECK_EQ_U64("contig_4gib exact ok", ok ? 1u : 0u, 1u);
        CHECK_EQ_U64("contig_4gib exact total_bytes", g_rec.total_bytes, expected);
        CHECK_EQ_U64("contig_4gib exact end_dst",
                     g_rec.last_dst + (uint64_t) g_rec.last_nrows * (uint64_t) g_rec.last_dst_stride,
                     dst_base + expected);
        CHECK_EQ_U64("contig_4gib exact end_src",
                     g_rec.last_src + (uint64_t) g_rec.last_nrows * (uint64_t) g_rec.last_src_stride,
                     src_base + expected);
    }

    // 2b. 4 GiB + 64 KiB: 65536 * 65537 wraps to 65536 (<= DMA_MAX_SIZE_24B) on 32-bit!
    {
        dma_queue_t q = init_test_queue();
        recorder_reset();

        const dma_addr_t dst_base = 0x1200000000ULL;
        const dma_addr_t src_base = 0x2200000000ULL;
        const size_t     row_size = 65536u;
        const size_t     nrows    = 65537u;
        const uint64_t   expected = (uint64_t) row_size * (uint64_t) nrows;

        const bool ok = dma_queue_push(
                q, dma_make_data(dst_base, src_base), row_size, row_size, row_size, nrows);
        dma_queue_flush(q);

        CHECK_EQ_U64("contig_4gib+64k ok", ok ? 1u : 0u, 1u);
        CHECK_EQ_U64("contig_4gib+64k total_bytes", g_rec.total_bytes, expected);
        CHECK_EQ_U64("contig_4gib+64k end_dst",
                     g_rec.last_dst + (uint64_t) g_rec.last_nrows * (uint64_t) g_rec.last_dst_stride,
                     dst_base + expected);
    }

    // 2c. Contiguous > 4 GiB with row_size > DMA_MAX_2D_ROW_SIZE (falls back to 1D chunking).
    {
        dma_queue_t q = init_test_queue();
        recorder_reset();

        const dma_addr_t dst_base = 0x1400000000ULL;
        const dma_addr_t src_base = 0x2400000000ULL;
        const size_t     row_size = 0x01000000u; // 16 MiB (> DMA_MAX_2D_ROW_SIZE)
        const size_t     nrows    = 257u;        // 4 GiB + 16 MiB
        const uint64_t   expected = (uint64_t) row_size * (uint64_t) nrows;

        const bool ok = dma_queue_push(
                q, dma_make_data(dst_base, src_base), row_size, row_size, row_size, nrows);
        dma_queue_flush(q);

        CHECK_EQ_U64("contig_large_row ok", ok ? 1u : 0u, 1u);
        CHECK_EQ_U64("contig_large_row total_bytes", g_rec.total_bytes, expected);
        CHECK_EQ_U64("contig_large_row end_dst",
                     g_rec.last_dst + (uint64_t) g_rec.last_row_size * (uint64_t) g_rec.last_nrows,
                     dst_base + expected);
    }
}

// 3. dma_cpy_push_2d_chunked: cur_rows * stride >= 4 GiB must not wrap on ILP32.
static void test_dma_cpy_push_2d_chunked_overflow(void) {
    dma_queue_t q = init_test_queue();
    recorder_reset();

    const dma_addr_t dst_base   = 0x1800000000ULL;
    const dma_addr_t src_base   = 0x2800000000ULL;
    const size_t     dst_stride = 65538u;
    const size_t     src_stride = 65540u;
    const size_t     row_size   = 128u;
    const uint32_t   nrows      = DMA_MAX_NROWS + 1u;

    dma_cpy_push_2d_chunked(q, dst_base, src_base, dst_stride, src_stride, row_size, nrows);
    dma_queue_flush(q);

    CHECK_EQ_U64("cpy_2d_chunked desc count", g_rec.total_count, 2u);
    if (g_rec.recorded_count >= 2) {
        CHECK_EQ_U64("cpy_2d_chunked chunk1 dst",
                     g_rec.descs[1].dst,
                     dst_base + (uint64_t) DMA_MAX_NROWS * (uint64_t) dst_stride);
        CHECK_EQ_U64("cpy_2d_chunked chunk1 src",
                     g_rec.descs[1].src,
                     src_base + (uint64_t) DMA_MAX_NROWS * (uint64_t) src_stride);
        CHECK_EQ_U64("cpy_2d_chunked chunk1 nrows", g_rec.descs[1].nrows, 1u);
    }
}

// 4. dma_cpy_sametype_sameshape_range contiguous path: >= 4 GiB must not truncate uint32_t total_bytes.
static void test_dma_cpy_sameshape_range_contig_4gib(void) {
    dma_queue_t q = init_test_queue();
    recorder_reset();

    struct htp_tensor src0;
    struct htp_tensor dst;
    memset(&src0, 0, sizeof(src0));
    memset(&dst, 0, sizeof(dst));

    const uint32_t elem_size = 4u;
    const uint32_t ne00      = 16384u; // 64 KiB per row
    const uint32_t ne01      = 65537u; // 4 GiB + 64 KiB total

    src0.data  = 0x2a00000000ULL;
    src0.ne[0] = ne00;
    src0.ne[1] = ne01;
    src0.ne[2] = 1u;
    src0.ne[3] = 1u;
    src0.nb[0] = elem_size;
    src0.nb[1] = ne00 * elem_size;
    src0.nb[2] = 0u;
    src0.nb[3] = 0u;

    dst      = src0;
    dst.data = 0x1a00000000ULL;

    const uint64_t expected_bytes = (uint64_t) ne01 * (uint64_t) ne00 * (uint64_t) elem_size;

    dma_cpy_sametype_sameshape_range(q, &dst, &src0, elem_size, 0u, ne01);
    dma_queue_flush(q);

    CHECK_EQ_U64("sameshape_contig_4gib total_bytes", g_rec.total_bytes, expected_bytes);
    CHECK_EQ_U64("sameshape_contig_4gib end_dst",
                 g_rec.last_dst + (uint64_t) g_rec.last_row_size * (uint64_t) g_rec.last_nrows,
                 dst.data + expected_bytes);
    CHECK_EQ_U64("sameshape_contig_4gib end_src",
                 g_rec.last_src + (uint64_t) g_rec.last_row_size * (uint64_t) g_rec.last_nrows,
                 src0.data + expected_bytes);
}

// 5. dma_cpy_sametype_sameshape_range contiguous_outer check:
//    ne01 * nb01 overflow in uint32_t must not falsely match nb02.
static void test_dma_cpy_contiguous_outer_no_false_positive(void) {
    dma_queue_t q = init_test_queue();
    recorder_reset();

    struct htp_tensor src0;
    struct htp_tensor dst;
    memset(&src0, 0, sizeof(src0));
    memset(&dst, 0, sizeof(dst));

    const uint32_t elem_size = 4u;
    const uint32_t ne00      = 16u;    // 64 B row_size
    const uint32_t ne01      = 65536u;
    const uint32_t nb01      = 65538u; // (uint32_t)(ne01 * nb01) == 0x20000 != 0x100020000ULL
    const uint32_t nb02      = 0x20000u;

    src0.data  = 0x2c00000000ULL;
    src0.ne[0] = ne00;
    src0.ne[1] = ne01;
    src0.ne[2] = 2u;
    src0.ne[3] = 1u;
    src0.nb[0] = elem_size;
    src0.nb[1] = nb01;
    src0.nb[2] = nb02;
    src0.nb[3] = nb02 * 2u;

    dst      = src0;
    dst.data = 0x1c00000000ULL;

    // Copy 2 rows straddling the plane boundary: row (ne01 - 1) of plane 0, and row 0 of plane 1.
    dma_cpy_sametype_sameshape_range(q, &dst, &src0, elem_size, ne01 - 1u, 2u);
    dma_queue_flush(q);

    // Must NOT flatten across the plane boundary (would emit 1 descriptor instead of 2).
    CHECK_EQ_U64("contiguous_outer_no_wrap desc count", g_rec.total_count, 2u);
    if (g_rec.recorded_count >= 2) {
        CHECK_EQ_U64("contiguous_outer_no_wrap plane0 dst",
                     g_rec.descs[0].dst,
                     dst.data + (uint64_t) (ne01 - 1u) * (uint64_t) nb01);
        CHECK_EQ_U64("contiguous_outer_no_wrap plane1 dst",
                     g_rec.descs[1].dst,
                     dst.data + (uint64_t) nb02);
        CHECK_EQ_U64("contiguous_outer_no_wrap plane1 src",
                     g_rec.descs[1].src,
                     src0.data + (uint64_t) nb02);
    }
}

int main(void) {
    printf("Running test-htp-dma-addr-overflow (sizeof(size_t)=%zu, sizeof(dma_addr_t)=%zu, __HVX_ARCH__=%d)\n",
           sizeof(size_t), sizeof(dma_addr_t), __HVX_ARCH__);

    test_fallback_2d_addr_overflow();
    test_push_contig_4gib_no_truncation();
    test_dma_cpy_push_2d_chunked_overflow();
    test_dma_cpy_sameshape_range_contig_4gib();
    test_dma_cpy_contiguous_outer_no_false_positive();

    if (g_failures != 0) {
        fprintf(stderr, "FAILED: %d check(s) failed\n", g_failures);
        return 1;
    }

    printf("PASS: all HTP DMA 64-bit address overflow tests passed\n");
    return 0;
}
