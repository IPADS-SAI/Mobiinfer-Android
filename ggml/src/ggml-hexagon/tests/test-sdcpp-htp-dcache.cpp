// Host unit tests for vendored sdcpp Hexagon HTP data-cache line range &
// dirty-range overlap helpers (PR #85 64-byte dcache port to sdcpp htp-core).
// Verifies that cache maintenance covers every 64-byte hardware cache line
// (including odd 64-byte lines within 128-byte aligned spans) without uint32
// wraparound, aligns shared-line tensors, filters extended-VA tensors, and
// clips flush ranges to exact dirty intersections.
#include "hex-common.h"
#include "htp-dcache.h"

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
    CHECK(HTP_MAX_DIRTY_RANGES >= 64);
    CHECK(HTP_DCACHE_MAX_BATCH_TENSORS >= HTP_OP_MAX_INPUTS);
    CHECK(HTP_DCACHE_MAX_BATCH_TENSORS >= HTP_OP_MAX_OUTPUTS);
}

static void test_dcache_line_range_regression() {
    uint32_t start = 0;
    uint32_t n_lines = 0;

    // Empty range
    hex_dcache_line_range(0xf0aa2300u, 0u, &start, &n_lines);
    CHECK(n_lines == 0u);

    // 96B and 128B buffers aligned to 128B must flush both +0x00 and odd +0x40 line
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

    // Unaligned boundary crossings across 64B cache lines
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

    // Null / empty / weight / fence / 64-bit extended VA / zero VA / overflow rejected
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
    t.data = 0x100000000ULL; // 64-bit extended VA (DMA64)
    CHECK(!htp_dcache_tensor_range(&t, &s, &e));

    t.data = 0x0ULL;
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

    // Large 10 MiB image/video dst tensor overlapping a small 48 KiB prior dirty
    // range must flush only the 48 KiB intersection, never a full-cache wipe.
    dirty[0].start = 0x20000000u;
    dirty[0].end   = 0x2000c000u; // 48 KiB

    struct htp_tensor big_dst;
    std::memset(&big_dst, 0, sizeof(big_dst));
    big_dst.data = 0x20000000ULL;
    big_dst.size = 10u * 1024u * 1024u;

    const struct htp_tensor * list1[1] = { &big_dst };
    uint64_t total_dirty = 0;
    uint32_t n_out = htp_dcache_collect_overlaps(dirty, list1, 1, out, &total_dirty);
    CHECK(n_out == 1u);
    CHECK(out[0].start == 0x20000000u);
    CHECK(out[0].end   == 0x2000c000u);
    CHECK(total_dirty  == 49152ULL);

    // Partial overlaps across multiple disjoint dirty slots + ignored disjoint slot
    std::memset(dirty, 0, sizeof(dirty));
    dirty[0].start = 0x30000000u; dirty[0].end = 0x30002000u; // clips to [0x1000, 0x2000)
    dirty[3].start = 0x30004000u; dirty[3].end = 0x30008000u; // clips to [0x4000, 0x5000)
    dirty[7].start = 0x40000000u; dirty[7].end = 0x40010000u; // disjoint

    struct htp_tensor mid;
    std::memset(&mid, 0, sizeof(mid));
    mid.data = 0x30001000ULL;
    mid.size = 0x4000u;

    const struct htp_tensor * list2[1] = { &mid };
    n_out = htp_dcache_collect_overlaps(dirty, list2, 1, out, &total_dirty);
    CHECK(n_out == 2u);
    CHECK(out[0].start == 0x30001000u && out[0].end == 0x30002000u);
    CHECK(out[1].start == 0x30004000u && out[1].end == 0x30005000u);
    CHECK(total_dirty  == 0x2000ULL);

    // Extended VA, weight, and fence tensors never contribute overlaps
    struct htp_tensor ext = mid;
    ext.data = 0x130001000ULL;
    struct htp_tensor wt = mid;
    wt.flags = HTP_TENSOR_WEIGHT;
    struct htp_tensor fn = mid;
    fn.flags = HTP_TENSOR_FENCE;
    const struct htp_tensor * list3[3] = { &ext, &wt, &fn };
    n_out = htp_dcache_collect_overlaps(dirty, list3, 3, out, &total_dirty);
    CHECK(n_out == 0u);
    CHECK(total_dirty == 0ULL);

    // Shared 64B cache line between dirty [0x50000000, 0x50000040) and dst at +0x20
    std::memset(dirty, 0, sizeof(dirty));
    dirty[0].start = 0x50000000u; dirty[0].end = 0x50000040u;
    struct htp_tensor adj;
    std::memset(&adj, 0, sizeof(adj));
    adj.data = 0x50000020ULL;
    adj.size = 32;
    const struct htp_tensor * list4[1] = { &adj };
    n_out = htp_dcache_collect_overlaps(dirty, list4, 1, out, &total_dirty);
    CHECK(n_out == 1u);
    CHECK(out[0].start == 0x50000000u && out[0].end == 0x50000040u);
    CHECK(total_dirty == 64ULL);
}

int main() {
    test_dcache_constants();
    test_dcache_line_range_regression();
    test_dcache_line_range_exhaustive();
    test_dcache_tensor_range();
    test_dcache_collect_overlaps();

    if (failures != 0) {
        std::fprintf(stderr, "test-sdcpp-htp-dcache: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("test-sdcpp-htp-dcache: PASS\n");
    return 0;
}
