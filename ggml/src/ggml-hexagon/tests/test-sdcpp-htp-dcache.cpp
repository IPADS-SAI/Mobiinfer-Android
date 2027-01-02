// Host unit tests for vendored sdcpp Hexagon HTP data-cache line range,
// dirty-range overlap helpers, and multi-thread flush / eviction paths in
// htp-tensor.c (PR #85 64-byte dcache port to sdcpp htp-core).
// Verifies that cache maintenance covers every 64-byte hardware cache line
// (including odd 64-byte lines within 128-byte aligned spans) without uint32
// wraparound, aligns shared-line tensors, filters extended-VA tensors, clips
// flush ranges to exact dirty intersections, avoids 32-bit VA wraparound in
// l2flush_multi_worker(), and preserves all outputs on full-table eviction.
#include "hex-common.h"
#include "htp-dcache.h"

#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <set>
#include <vector>

extern "C" {
void host_htp_ctx_init(uint32_t n_threads);
void host_htp_ctx_set_dirty_slot(uint32_t idx, uint32_t start, uint32_t end);
void host_htp_ctx_get_dirty_slot(uint32_t idx, uint32_t * start_out, uint32_t * end_out);
void host_htp_flush_dirty_ranges(void);
void host_htp_tensor_dirty_all(const struct htp_tensor * const * tensors, uint32_t n);
void host_htp_tensor_flush_all(const struct htp_tensor * const * tensors, uint32_t n);
}

static int failures = 0;

static std::vector<uint32_t> g_flushed_lines;
static uint32_t g_flush_all_count = 0;

extern "C" void host_dcache_on_flush_line(uint32_t line_addr) {
    g_flushed_lines.push_back(line_addr);
}

extern "C" void host_dcache_on_flush_all(void) {
    ++g_flush_all_count;
}

static void reset_flush_log() {
    g_flushed_lines.clear();
    g_flush_all_count = 0;
}

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        ++failures; \
    } \
} while (0)

static void verify_exact_flushed_ranges(
        std::initializer_list<std::pair<uint32_t, uint32_t>> expected_ranges) {
    std::set<uint32_t> expected_lines;
    for (const auto & rg : expected_ranges) {
        CHECK((rg.first & (HEX_DCACHE_LINE_SIZE - 1u)) == 0u);
        CHECK((rg.second & (HEX_DCACHE_LINE_SIZE - 1u)) == 0u);
        CHECK(rg.first < rg.second);
        const uint32_t n_lines = (rg.second - rg.first) / HEX_DCACHE_LINE_SIZE;
        for (uint32_t k = 0; k < n_lines; ++k) {
            expected_lines.insert(rg.first + k * HEX_DCACHE_LINE_SIZE);
        }
    }

    CHECK(g_flush_all_count == 0u);

    std::set<uint32_t> actual_lines;
    uint32_t oob_count = 0;
    uint32_t dup_count = 0;
    for (uint32_t addr : g_flushed_lines) {
        if (expected_lines.find(addr) == expected_lines.end()) {
            ++oob_count;
        }
        if (!actual_lines.insert(addr).second) {
            ++dup_count;
        }
    }
    CHECK(oob_count == 0u);
    CHECK(dup_count == 0u);
    CHECK(actual_lines.size() == expected_lines.size());
    CHECK(actual_lines == expected_lines);
}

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

static void test_l2flush_multi_worker_high_va_no_wraparound() {
    // Regression for 32-bit VA wraparound in l2flush_multi_worker():
    // htp_dcache_tensor_range() accepts high 32-bit ranges up to 0xffffffc0
    // (e.g. [0xfffffc40, 0xffffffc0)). When flushed via the multi-thread
    // work-queue path, computing `rg->start + (hi - rb_first) * HEX_L2_BLOCK_SIZE`
    // overflows uint32_t, bypasses clamping against rg->end, and issues cache
    // flushes past rg->end / at 0x00000000.
    for (uint32_t n_threads : { 2u, 4u, 8u }) {
        // Case 1: 8 KiB base range + high-VA partial-tail range [0xfffffc40, 0xffffffc0)
        // where rg->start + 2 * 512 wraps around 2^32 to 0x00000040.
        reset_flush_log();
        host_htp_ctx_init(n_threads);
        host_htp_ctx_set_dirty_slot(0, 0x20000000u, 0x20002000u);
        host_htp_ctx_set_dirty_slot(1, 0xfffffc40u, 0xffffffc0u);
        host_htp_flush_dirty_ranges();
        verify_exact_flushed_ranges({
            { 0x20000000u, 0x20002000u },
            { 0xfffffc40u, 0xffffffc0u },
        });

        // Case 2: high-VA range whose block ceiling wraps exactly to 0x00000000
        // (0xfffffe00 + 512 == 0x100000000 -> 0x00000000).
        reset_flush_log();
        host_htp_ctx_init(n_threads);
        host_htp_ctx_set_dirty_slot(0, 0x20000000u, 0x20002000u);
        host_htp_ctx_set_dirty_slot(1, 0xfffffe00u, 0xffffffc0u);
        host_htp_flush_dirty_ranges();
        verify_exact_flushed_ranges({
            { 0x20000000u, 0x20002000u },
            { 0xfffffe00u, 0xffffffc0u },
        });

        // Case 3: single multi-block high-VA range >= HEX_L2_FLUSH_WQ_THRESHOLD
        // ending at 0xffffffc0 with odd-64B start.
        reset_flush_log();
        host_htp_ctx_init(n_threads);
        host_htp_ctx_set_dirty_slot(0, 0xffffe040u, 0xffffffc0u);
        host_htp_flush_dirty_ranges();
        verify_exact_flushed_ranges({
            { 0xffffe040u, 0xffffffc0u },
        });
    }

    // Case 4: end-to-end htp_tensor_dirty_all() + htp_tensor_flush_all() with
    // a high-VA tensor accepted by htp_dcache_tensor_range().
    struct htp_tensor t_base;
    struct htp_tensor t_high;
    std::memset(&t_base, 0, sizeof(t_base));
    std::memset(&t_high, 0, sizeof(t_high));
    t_base.data = 0x20000000ULL;
    t_base.size = 0x2000u;
    t_high.data = 0xfffffc40ULL;
    t_high.size = 0x380u; // [0xfffffc40, 0xffffffc0)

    uint32_t s = 0, e = 0;
    CHECK(htp_dcache_tensor_range(&t_high, &s, &e));
    CHECK(s == 0xfffffc40u && e == 0xffffffc0u);

    reset_flush_log();
    host_htp_ctx_init(4u);
    const struct htp_tensor * list[2] = { &t_base, &t_high };
    host_htp_tensor_dirty_all(list, 2u);
    host_htp_tensor_flush_all(list, 2u);
    verify_exact_flushed_ranges({
        { 0x20000000u, 0x20002000u },
        { 0xfffffc40u, 0xffffffc0u },
    });

    for (uint32_t i = 0; i < HTP_MAX_DIRTY_RANGES; ++i) {
        uint32_t ds = 0, de = 0;
        host_htp_ctx_get_dirty_slot(i, &ds, &de);
        CHECK(ds == 0u && de == 0u);
    }
}

static void test_htp_tensor_dirty_all_full_table_eviction() {
    reset_flush_log();
    host_htp_ctx_init(4u);

    // Fill all HTP_MAX_DIRTY_RANGES slots with disjoint 64B ranges.
    for (uint32_t i = 0; i < HTP_MAX_DIRTY_RANGES; ++i) {
        const uint32_t base = 0x10000000u + i * 0x1000u;
        host_htp_ctx_set_dirty_slot(i, base, base + 0x40u);
    }

    // Insert 4 outputs where dst[0] overlaps slot 0 and dst[1..3] are disjoint.
    struct htp_tensor dsts[4];
    std::memset(dsts, 0, sizeof(dsts));
    dsts[0].data = 0x10000000ULL; dsts[0].size = 0x80u;
    dsts[1].data = 0x20000000ULL; dsts[1].size = 0x40u;
    dsts[2].data = 0x20001000ULL; dsts[2].size = 0x40u;
    dsts[3].data = 0x20002000ULL; dsts[3].size = 0x40u;
    const struct htp_tensor * list[4] = { &dsts[0], &dsts[1], &dsts[2], &dsts[3] };

    host_htp_tensor_dirty_all(list, 4u);
    // Pre-insert eviction must have flushed 4 pre-existing slots.
    verify_exact_flushed_ranges({
        { 0x10000000u, 0x10000040u },
        { 0x10001000u, 0x10001040u },
        { 0x10002000u, 0x10002040u },
        { 0x10003000u, 0x10003040u },
    });

    // All 4 newly inserted outputs must still be tracked and flushed on demand.
    reset_flush_log();
    host_htp_tensor_flush_all(list, 4u);
    verify_exact_flushed_ranges({
        { 0x10000000u, 0x10000080u },
        { 0x20000000u, 0x20000040u },
        { 0x20001000u, 0x20001040u },
        { 0x20002000u, 0x20002040u },
    });
}

int main() {
    test_dcache_constants();
    test_dcache_line_range_regression();
    test_dcache_line_range_exhaustive();
    test_dcache_tensor_range();
    test_dcache_collect_overlaps();
    test_l2flush_multi_worker_high_va_no_wraparound();
    test_htp_tensor_dirty_all_full_table_eviction();

    if (failures != 0) {
        std::fprintf(stderr, "test-sdcpp-htp-dcache: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("test-sdcpp-htp-dcache: PASS\n");
    return 0;
}
