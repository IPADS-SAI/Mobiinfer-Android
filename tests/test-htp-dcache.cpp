// Host unit tests for Hexagon HTP data-cache line range & dirty-range helpers.
// Verifies that cache maintenance covers every 64-byte hardware cache line
// (including odd 64-byte lines within 128-byte aligned spans) without uint32
// wraparound and that dirty-range alignment catches shared-line tensors.
#include "../ggml/src/ggml-hexagon/htp/hex-common.h"
#include "../ggml/src/ggml-hexagon/htp/htp-dcache.h"

#include <cstdio>
#include <cstring>
#include <initializer_list>

static int failures = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        ++failures; \
    } \
} while (0)

static void test_dcache_constants() {
    CHECK(HEX_DCACHE_LINE_SIZE == 64);
    CHECK(HEX_L2_LINE_SIZE == 128);
    CHECK((HEX_L2_LINE_SIZE % HEX_DCACHE_LINE_SIZE) == 0);
    CHECK((HTP_DCACHE_BLOCK_SIZE % HEX_DCACHE_LINE_SIZE) == 0);
    CHECK(HTP_DCACHE_MAX_BATCH_TENSORS >= HTP_OP_MAX_INPUTS);
    CHECK(HTP_DCACHE_MAX_BATCH_TENSORS >= HTP_OP_MAX_OUTPUTS);
}

static void test_dcache_line_range_regression() {
    uint32_t start = 0;
    uint32_t n_lines = 0;

    // Empty range
    hex_dcache_line_range(0xf0aa2300u, 0u, &start, &n_lines);
    CHECK(n_lines == 0u);

    // Regression case: 3-token (96B) and 4-token (128B) MoE top-k index buffers
    // aligned to 128 bytes must flush both line 0 (+0x00) and line 1 (+0x40).
    for (uint32_t sz : { 96u, 128u }) {
        hex_dcache_line_range(0xf0aa2300u, sz, &start, &n_lines);
        CHECK(start == 0xf0aa2300u);
        CHECK(n_lines == 2u);
        CHECK(start + 0u * HEX_DCACHE_LINE_SIZE == 0xf0aa2300u);
        CHECK(start + 1u * HEX_DCACHE_LINE_SIZE == 0xf0aa2340u);
    }

    // Odd-64B aligned start
    hex_dcache_line_range(0xf0aa2340u, 64u, &start, &n_lines);
    CHECK(start == 0xf0aa2340u);
    CHECK(n_lines == 1u);

    // Unaligned boundary crossing across a 64B line
    hex_dcache_line_range(0x1003fu, 2u, &start, &n_lines);
    CHECK(start == 0x10000u);
    CHECK(n_lines == 2u);

    hex_dcache_line_range(0x1003fu, 66u, &start, &n_lines);
    CHECK(start == 0x10000u);
    CHECK(n_lines == 3u);

    // Top of 32-bit VA space: no uint32 wraparound
    hex_dcache_line_range(0xffffffc0u, 64u, &start, &n_lines);
    CHECK(start == 0xffffffc0u);
    CHECK(n_lines == 1u);

    hex_dcache_line_range(0xffffff80u, 128u, &start, &n_lines);
    CHECK(start == 0xffffff80u);
    CHECK(n_lines == 2u);

    hex_dcache_line_range(0xffffffbfu, 65u, &start, &n_lines);
    CHECK(start == 0xffffff80u);
    CHECK(n_lines == 2u);
}

static void test_dcache_line_range_exhaustive() {
    const uint32_t base = 0x80000000u;
    for (uint32_t off = 0; off < 128u; off += 7u) {
        for (uint32_t sz = 1; sz <= 320u; sz += 13u) {
            uint32_t start = 0;
            uint32_t n_lines = 0;
            const uint32_t addr = base + off;
            hex_dcache_line_range(addr, sz, &start, &n_lines);

            CHECK((start & (HEX_DCACHE_LINE_SIZE - 1u)) == 0u);
            CHECK(n_lines >= 1u);

            const uint32_t first_line = addr & ~(HEX_DCACHE_LINE_SIZE - 1u);
            const uint32_t last_line  = (addr + sz - 1u) & ~(HEX_DCACHE_LINE_SIZE - 1u);
            CHECK(start == first_line);
            CHECK(start + (n_lines - 1u) * HEX_DCACHE_LINE_SIZE == last_line);

            // Verify every byte in [addr, addr + sz) falls in a covered 64B line.
            for (uint32_t b = 0; b < sz; ++b) {
                const uint32_t line = (addr + b) & ~(HEX_DCACHE_LINE_SIZE - 1u);
                const uint32_t idx  = (line - start) / HEX_DCACHE_LINE_SIZE;
                CHECK(idx < n_lines);
                CHECK(start + idx * HEX_DCACHE_LINE_SIZE == line);
            }
        }
    }
}

static void test_dcache_tensor_range() {
    struct htp_tensor t;
    std::memset(&t, 0, sizeof(t));
    uint32_t s = 0, e = 0;

    // Null / empty / weight / fence / extended VA / zero VA rejected
    CHECK(!htp_dcache_tensor_range(nullptr, &s, &e));

    t.data = 0xf0aa2300ULL;
    t.size = 0;
    CHECK(!htp_dcache_tensor_range(&t, &s, &e));

    t.size = 96;
    t.flags = HTP_TENSOR_WEIGHT;
    CHECK(!htp_dcache_tensor_range(&t, &s, &e));

    t.flags = HTP_TENSOR_FENCE;
    CHECK(!htp_dcache_tensor_range(&t, &s, &e));

    t.flags = 0;
    t.data = 0x100000000ULL; // 64-bit extended VA
    CHECK(!htp_dcache_tensor_range(&t, &s, &e));

    t.data = 0x0ULL; // unmapped / sentinel zero
    CHECK(!htp_dcache_tensor_range(&t, &s, &e));

    t.data = 0xffffffe0ULL; // aligns past 32-bit end
    t.size = 64;
    CHECK(!htp_dcache_tensor_range(&t, &s, &e));

    // Normal 96B tensor aligns to exact 2-line 64B span [0xf0aa2300, 0xf0aa2380)
    t.data = 0xf0aa2300ULL;
    t.size = 96;
    CHECK(htp_dcache_tensor_range(&t, &s, &e));
    CHECK(s == 0xf0aa2300u);
    CHECK(e == 0xf0aa2380u);

    // Adjacent 32B tensors sharing one 64B cache line map to overlapping ranges
    struct htp_tensor t_lo = t;
    struct htp_tensor t_hi = t;
    t_lo.data = 0x10000ULL; t_lo.size = 32;
    t_hi.data = 0x10020ULL; t_hi.size = 32;
    uint32_t s_lo = 0, e_lo = 0, s_hi = 0, e_hi = 0;
    CHECK(htp_dcache_tensor_range(&t_lo, &s_lo, &e_lo));
    CHECK(htp_dcache_tensor_range(&t_hi, &s_hi, &e_hi));
    CHECK(s_lo == 0x10000u && e_lo == 0x10040u);
    CHECK(s_hi == 0x10000u && e_hi == 0x10040u);
    CHECK(s_lo < e_hi && s_hi < e_lo);
}

static void test_dcache_collect_overlaps() {
    struct htp_dirty_range dirty[HTP_MAX_DIRTY_RANGES];
    struct htp_dirty_range out[HTP_MAX_DIRTY_RANGES];
    std::memset(dirty, 0, sizeof(dirty));
    std::memset(out, 0, sizeof(out));

    // Regression: a large 5.68 MiB output tensor (6 * 248320 * 4 > 4 MiB FLUSH_ALL
    // threshold) overlapping a small 48 KiB prior dirty compute tensor must flush
    // only the 48 KiB intersection, never the full 5.68 MiB tensor.
    dirty[0].start = 0x20000000u;
    dirty[0].end   = 0x2000c000u; // 48 KiB

    struct htp_tensor big_dst;
    std::memset(&big_dst, 0, sizeof(big_dst));
    big_dst.data = 0x20000000ULL;
    big_dst.size = 6u * 248320u * 4u; // 5,959,680 B > HTP_DCACHE_FLUSH_ALL_THRESHOLD

    const struct htp_tensor * list1[1] = { &big_dst };
    uint64_t total_dirty = 0;
    uint32_t n_out = htp_dcache_collect_overlaps(dirty, list1, 1, out, &total_dirty);
    CHECK(n_out == 1u);
    CHECK(out[0].start == 0x20000000u);
    CHECK(out[0].end   == 0x2000c000u);
    CHECK(total_dirty  == 49152ULL);
    CHECK(total_dirty  <= HTP_DCACHE_FLUSH_ALL_THRESHOLD);

    // Partial overlaps across multiple disjoint dirty slots + one non-overlapping slot
    std::memset(dirty, 0, sizeof(dirty));
    dirty[0].start = 0x30000000u; dirty[0].end = 0x30002000u; // [0x0000, 0x2000) -> clips to [0x1000, 0x2000)
    dirty[3].start = 0x30004000u; dirty[3].end = 0x30008000u; // [0x4000, 0x8000) -> clips to [0x4000, 0x5000)
    dirty[7].start = 0x40000000u; dirty[7].end = 0x40010000u; // disjoint -> ignored

    struct htp_tensor mid;
    std::memset(&mid, 0, sizeof(mid));
    mid.data = 0x30001000ULL;
    mid.size = 0x4000u; // [0x30001000, 0x30005000)

    const struct htp_tensor * list2[1] = { &mid };
    n_out = htp_dcache_collect_overlaps(dirty, list2, 1, out, &total_dirty);
    CHECK(n_out == 2u);
    CHECK(out[0].start == 0x30001000u && out[0].end == 0x30002000u);
    CHECK(out[1].start == 0x30004000u && out[1].end == 0x30005000u);
    CHECK(total_dirty  == 0x2000ULL);

    // Weight / fence / extended-VA tensors never contribute overlaps
    struct htp_tensor wt = big_dst;
    wt.flags = HTP_TENSOR_WEIGHT;
    struct htp_tensor ext = big_dst;
    ext.data = 0x120000000ULL;
    const struct htp_tensor * list3[2] = { &wt, &ext };
    n_out = htp_dcache_collect_overlaps(dirty, list3, 2, out, &total_dirty);
    CHECK(n_out == 0u);
    CHECK(total_dirty == 0ULL);
}

static void test_dcache_scope_set_rows_dst() {
    struct htp_tensor src0, src1, dst, scoped;
    std::memset(&src0, 0, sizeof(src0));
    std::memset(&src1, 0, sizeof(src1));
    std::memset(&dst,  0, sizeof(dst));

    // 6-row decode write into a 16 MiB F16 layer KV cache (16384 rows x 512 f16 = 1024 B/row)
    src0.ne[0] = 512; src0.ne[1] = 6; src0.ne[2] = 1; src0.ne[3] = 1;
    dst.data   = 0x50000000ULL;
    dst.type   = HTP_TYPE_F16;
    dst.ne[0]  = 512; dst.ne[1] = 16384; dst.ne[2] = 1; dst.ne[3] = 1;
    dst.nb[1]  = 1024;
    dst.size   = 16384u * 1024u; // 16 MiB > HTP_DCACHE_FLUSH_ALL_THRESHOLD

    const int64_t idx64[6] = { 1024, 1025, 1026, 1027, 1028, 1029 };
    src1.data  = 0x60000000ULL;
    src1.type  = HTP_TYPE_I64;
    src1.ne[0] = 6; src1.ne[1] = 1; src1.ne[2] = 1; src1.ne[3] = 1;
    src1.nb[0] = sizeof(int64_t);
    src1.size  = sizeof(idx64);

    int rc = htp_dcache_scope_set_rows_dst(&src0, &src1, idx64, &dst, &scoped);
    CHECK(rc == 1);
    CHECK(scoped.data == dst.data + 1024ULL * 1024ULL);
    CHECK(scoped.size == 6u * 1024u);
    CHECK(scoped.size < HTP_DCACHE_FLUSH_ALL_THRESHOLD);

    // F32 and Q8_0 dst row-stride validation
    {
        struct htp_tensor dst_f32 = dst;
        dst_f32.type = HTP_TYPE_F32;
        dst_f32.nb[1] = 512u * 4u;
        dst_f32.size  = 16384u * dst_f32.nb[1];
        CHECK(htp_dcache_scope_set_rows_dst(&src0, &src1, idx64, &dst_f32, &scoped) == 1);
        CHECK(scoped.size == 6u * 2048u);
        dst_f32.nb[1] = 2044u; // < ne0 * 4 -> reject
        CHECK(htp_dcache_scope_set_rows_dst(&src0, &src1, idx64, &dst_f32, &scoped) == -1);

        struct htp_tensor dst_q8 = dst;
        dst_q8.type  = HTP_TYPE_Q8_0;
        dst_q8.nb[1] = (512u / 32u) * 34u; // 544 B/row
        dst_q8.size  = 16384u * dst_q8.nb[1];
        CHECK(htp_dcache_scope_set_rows_dst(&src0, &src1, idx64, &dst_q8, &scoped) == 1);
        CHECK(scoped.size == 6u * 544u);
        dst_q8.nb[1] = 543u; // < row_bytes -> reject
        CHECK(htp_dcache_scope_set_rows_dst(&src0, &src1, idx64, &dst_q8, &scoped) == -1);
        struct htp_tensor src0_q8_bad = src0;
        dst_q8.nb[1] = 544u;
        src0_q8_bad.ne[0] = 510u; // not a multiple of 32
        dst_q8.ne[0] = 510u;
        CHECK(htp_dcache_scope_set_rows_dst(&src0_q8_bad, &src1, idx64, &dst_q8, &scoped) == -1);

        // Unsupported dst type -> reject
        struct htp_tensor dst_q4 = dst;
        dst_q4.type = HTP_TYPE_Q4_0;
        CHECK(htp_dcache_scope_set_rows_dst(&src0, &src1, idx64, &dst_q4, &scoped) == -1);

        // Row width mismatch (dst.ne[0] != src0.ne[0]) -> reject
        struct htp_tensor dst_mismatch = dst;
        dst_mismatch.ne[0] = 256;
        CHECK(htp_dcache_scope_set_rows_dst(&src0, &src1, idx64, &dst_mismatch, &scoped) == -1);

        // Regression: ne00 == 1 triggers set-rows-ops.c use_bulk_scalar full-slice
        // DMA read-modify-write and must fall back to full dst (even when nr == 0).
        struct htp_tensor src0_scalar = src0;
        struct htp_tensor dst_scalar  = dst;
        src0_scalar.ne[0] = 1;
        dst_scalar.ne[0]  = 1;
        dst_scalar.nb[1]  = 2;
        CHECK(htp_dcache_scope_set_rows_dst(&src0_scalar, &src1, idx64, &dst_scalar, &scoped) == -1);
        src0_scalar.ne[1] = 0;
        CHECK(htp_dcache_scope_set_rows_dst(&src0_scalar, &src1, idx64, &dst_scalar, &scoped) == -1);
    }

    // Unsorted I32 indices mixed with negative & out-of-bounds indices
    const int32_t idx32[5] = { 502, -1, 505, 16384, 500 };
    src0.ne[1] = 5;
    src1.type  = HTP_TYPE_I32;
    src1.ne[0] = 5;
    src1.nb[0] = sizeof(int32_t);
    src1.size  = sizeof(idx32);

    rc = htp_dcache_scope_set_rows_dst(&src0, &src1, idx32, &dst, &scoped);
    CHECK(rc == 1);
    CHECK(scoped.data == dst.data + 500ULL * 1024ULL);
    CHECK(scoped.size == 6u * 1024u); // rows 500..505 inclusive

    // All invalid indices -> 0 rows written
    const int32_t idx_bad[3] = { -1, -42, 16384 };
    src0.ne[1] = 3;
    src1.ne[0] = 3;
    src1.size  = sizeof(idx_bad);
    rc = htp_dcache_scope_set_rows_dst(&src0, &src1, idx_bad, &dst, &scoped);
    CHECK(rc == 0);

    // Padded-stride tail row clamp (dst.size < ne1 * nb1, nb1 >= row_bytes)
    const int32_t idx_last[1] = { 16383 };
    src0.ne[1] = 1;
    src1.ne[0] = 1;
    src1.size  = sizeof(idx_last);
    struct htp_tensor dst_tail = dst;
    dst_tail.nb[1] = 1280u;
    dst_tail.size  = 16383u * 1280u + 1024u;
    rc = htp_dcache_scope_set_rows_dst(&src0, &src1, idx_last, &dst_tail, &scoped);
    CHECK(rc == 1);
    CHECK(scoped.data == dst_tail.data + 16383ULL * 1280ULL);
    CHECK(scoped.size == 1024u);

    // Fallbacks (-1): 3D src0, >64 rows, extended VA src1/dst, null src1_data
    src0.ne[1] = 1; src0.ne[2] = 2;
    CHECK(htp_dcache_scope_set_rows_dst(&src0, &src1, idx_last, &dst, &scoped) == -1);
    src0.ne[2] = 1; src0.ne[1] = 65;
    CHECK(htp_dcache_scope_set_rows_dst(&src0, &src1, idx_last, &dst, &scoped) == -1);
    src0.ne[1] = 1;
    CHECK(htp_dcache_scope_set_rows_dst(&src0, &src1, nullptr, &dst, &scoped) == -1);
    src1.data = 0x160000000ULL;
    CHECK(htp_dcache_scope_set_rows_dst(&src0, &src1, idx_last, &dst, &scoped) == -1);
    src1.data = 0x60000000ULL;
    dst.data = 0x150000000ULL;
    CHECK(htp_dcache_scope_set_rows_dst(&src0, &src1, idx_last, &dst, &scoped) == -1);
}

int main() {
    test_dcache_constants();
    test_dcache_line_range_regression();
    test_dcache_line_range_exhaustive();
    test_dcache_tensor_range();
    test_dcache_collect_overlaps();
    test_dcache_scope_set_rows_dst();

    std::fprintf(stderr, "HTP-DCACHE %s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
