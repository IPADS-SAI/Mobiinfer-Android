// Deterministic host unit tests for the Hexagon DSP mmap table helpers
// (ggml/src/ggml-hexagon/htp/htp-mmap.h):
//   1. 64-bit m_reuse bitmask preserves reused slots 32..63 during 32-bit VMEM
//      eviction (regression for the uint32_t m_reuse / 1<<i UB bug on HTP_MAX_MMAPS=64).
//   2. Recycled fd with mismatched view size or flags drops the stale slot and
//      forces a fresh remap in both reuse_buf and iface_mmap.
//   3. munmap_fd unmaps only active slots (m->size != 0) for specific fd or
//      UINT32_MAX (unmap-all), never invoking unmap on empty slots.
#include "htp-mmap.h"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr uint32_t kExtFlag = 1u << 0;

struct MockOps {
    struct UnmapRec {
        uint64_t va;
        uint64_t size;
        uint32_t flags;
        uint32_t fd;
    };
    uint64_t next_va = 0x10000000ULL;
    bool fail_map    = false;
    std::vector<UnmapRec> unmaps;

    static uint64_t map_cb(void * user, uint32_t /*fd*/, uint64_t size, uint32_t /*flags*/) {
        auto * self = static_cast<MockOps *>(user);
        if (self->fail_map || size == 0) {
            return 0;
        }
        const uint64_t va = self->next_va;
        self->next_va += 0x1000000ULL;
        return va;
    }

    static void unmap_cb(void * user, uint64_t va, uint64_t size, uint32_t flags, uint32_t fd) {
        auto * self = static_cast<MockOps *>(user);
        self->unmaps.push_back({va, size, flags, fd});
    }
};

void test_64_slot_reuse_and_eviction() {
    struct htp_mmap table[HTP_MAX_MMAPS];
    std::memset(table, 0, sizeof(table));
    MockOps ops;

    // Populate all 64 slots: slot 50 is extended (DMA64), all others are 32-bit VMEM.
    for (uint32_t i = 0; i < HTP_MAX_MMAPS; ++i) {
        table[i].fd    = 100u + i;
        table[i].size  = 64ULL * 1024 * 1024;
        table[i].base  = 0x20000000ULL + i * 0x1000000ULL;
        table[i].flags = (i == 50u) ? kExtFlag : 0u;
    }

    // Reuse slots spanning both halves of the 64-entry table: 0, 31, 32, 47, 63.
    const uint32_t reused_slots[] = { 0u, 31u, 32u, 47u, 63u };
    uint64_t m_reuse = 0;
    for (uint32_t slot : reused_slots) {
        uint64_t base = 0;
        const bool ok = htp_mmap_table_reuse_buf(
            table, HTP_MAX_MMAPS, &m_reuse,
            100u + slot, 64ULL * 1024 * 1024, 0u, &base,
            MockOps::unmap_cb, &ops);
        assert(ok);
        assert(base == 0x20000000ULL + slot * 0x1000000ULL);
    }
    assert(ops.unmaps.empty());

    // Evict all unused 32-bit mappings: slots 32, 47, 63 MUST survive along with 0, 31, and extended slot 50.
    htp_mmap_table_evict_unused_32bit(table, HTP_MAX_MMAPS, m_reuse, kExtFlag, MockOps::unmap_cb, &ops);
    assert(ops.unmaps.size() == HTP_MAX_MMAPS - 6u);

    for (uint32_t slot : reused_slots) {
        assert(table[slot].size == 64ULL * 1024 * 1024);
        assert(table[slot].fd == 100u + slot);
        assert(table[slot].base == 0x20000000ULL + slot * 0x1000000ULL);
    }
    assert(table[50].size == 64ULL * 1024 * 1024 && table[50].flags == kExtFlag);

    // Spot check dropped slots in both halves (1 and 33).
    assert(table[1].size == 0 && table[1].base == 0 && table[1].fd == UINT32_MAX);
    assert(table[33].size == 0 && table[33].base == 0 && table[33].fd == UINT32_MAX);
}

void test_recycled_fd_size_and_flags_mismatch() {
    struct htp_mmap table[HTP_MAX_MMAPS];
    std::memset(table, 0, sizeof(table));
    MockOps ops;

    // Install fd=42 at size=96 MiB via iface_mmap.
    assert(htp_mmap_table_iface_mmap(
               table, HTP_MAX_MMAPS, 42u, 96ULL * 1024 * 1024,
               MockOps::map_cb, MockOps::unmap_cb, &ops) == HTP_MMAP_TABLE_OK);
    const uint64_t orig_va = table[0].base;
    assert(orig_va != 0 && ops.unmaps.empty());

    // Exact match is an idempotent hit.
    assert(htp_mmap_table_iface_mmap(
               table, HTP_MAX_MMAPS, 42u, 96ULL * 1024 * 1024,
               MockOps::map_cb, MockOps::unmap_cb, &ops) == HTP_MMAP_TABLE_OK);
    assert(table[0].base == orig_va && ops.unmaps.empty());

    // Recycled fd=42 with larger view size=200 MiB in reuse_buf MUST drop stale 96 MiB mapping and return false.
    uint64_t m_reuse = 0;
    uint64_t base    = 0xdeadbeefULL;
    assert(!htp_mmap_table_reuse_buf(
        table, HTP_MAX_MMAPS, &m_reuse,
        42u, 200ULL * 1024 * 1024, 0u, &base,
        MockOps::unmap_cb, &ops));
    assert(base == 0 && m_reuse == 0);
    assert(ops.unmaps.size() == 1 && ops.unmaps[0].fd == 42u && ops.unmaps[0].size == 96ULL * 1024 * 1024);
    assert(table[0].size == 0);

    // Re-install fd=42 at 200 MiB, then recycle with different size via iface_mmap -> drops old and remaps.
    assert(htp_mmap_table_iface_mmap(
               table, HTP_MAX_MMAPS, 42u, 200ULL * 1024 * 1024,
               MockOps::map_cb, MockOps::unmap_cb, &ops) == HTP_MMAP_TABLE_OK);
    const uint64_t va_200 = table[0].base;
    assert(htp_mmap_table_iface_mmap(
               table, HTP_MAX_MMAPS, 42u, 128ULL * 1024 * 1024,
               MockOps::map_cb, MockOps::unmap_cb, &ops) == HTP_MMAP_TABLE_OK);
    assert(ops.unmaps.size() == 2 && ops.unmaps[1].va == va_200 && ops.unmaps[1].size == 200ULL * 1024 * 1024);
    assert(table[0].size == 128ULL * 1024 * 1024 && table[0].base != va_200);

    // Flags mismatch in reuse_buf also drops stale mapping.
    assert(!htp_mmap_table_reuse_buf(
        table, HTP_MAX_MMAPS, &m_reuse,
        42u, 128ULL * 1024 * 1024, kExtFlag, &base,
        MockOps::unmap_cb, &ops));
    assert(base == 0 && ops.unmaps.size() == 3 && table[0].size == 0);
}

void test_munmap_fd_and_all() {
    struct htp_mmap table[HTP_MAX_MMAPS];
    std::memset(table, 0, sizeof(table));
    MockOps ops;

    // Empty table: munmap specific or all must NOT call unmap_cb.
    htp_mmap_table_munmap_fd(table, HTP_MAX_MMAPS, 0u, MockOps::unmap_cb, &ops);
    htp_mmap_table_munmap_fd(table, HTP_MAX_MMAPS, UINT32_MAX, MockOps::unmap_cb, &ops);
    assert(ops.unmaps.empty());

    assert(htp_mmap_table_iface_mmap(table, HTP_MAX_MMAPS, 7u, 4096u, MockOps::map_cb, MockOps::unmap_cb, &ops) == HTP_MMAP_TABLE_OK);
    assert(htp_mmap_table_iface_mmap(table, HTP_MAX_MMAPS, 9u, 8192u, MockOps::map_cb, MockOps::unmap_cb, &ops) == HTP_MMAP_TABLE_OK);

    // Unmap fd=7 only.
    htp_mmap_table_munmap_fd(table, HTP_MAX_MMAPS, 7u, MockOps::unmap_cb, &ops);
    assert(ops.unmaps.size() == 1 && ops.unmaps[0].fd == 7u);
    assert(table[0].size == 0 && table[1].size == 8192u);

    // Unmap all (UINT32_MAX) drops only the remaining active slot (fd=9).
    htp_mmap_table_munmap_fd(table, HTP_MAX_MMAPS, UINT32_MAX, MockOps::unmap_cb, &ops);
    assert(ops.unmaps.size() == 2 && ops.unmaps[1].fd == 9u);
    assert(table[1].size == 0);
}

} // namespace

int main() {
    test_64_slot_reuse_and_eviction();
    test_recycled_fd_size_and_flags_mismatch();
    test_munmap_fd_and_all();
    std::puts("Hexagon HTP mmap table tests passed");
    return 0;
}
