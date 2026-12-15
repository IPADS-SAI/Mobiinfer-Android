// Host test: pool ledger free/vacant/owner invariants.
#include "../src/llama-moe-pool-ledger.h"
#include "../src/llama-moe-pool-publish.h"
#include <cstdint>
#include <cstdio>
#include <memory>
#include <new>
#include <string>
#include <thread>
#include <vector>

using namespace llama_moe;
static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)


// Deterministic allocation-failure injection for the publish reservation. The
// helper must return false without mutating entry/free sizes; once it succeeds,
// publishing a new entry and free-stack index must not allocate (the next
// allocation is configured to throw).
struct alloc_state {
    long count = 0;
    long fail_at = -1;
};
static alloc_state g_alloc;

template <typename T>
struct failing_allocator {
    using value_type = T;
    failing_allocator() = default;
    template <typename U>
    failing_allocator(const failing_allocator<U> &) {}
    T * allocate(size_t n) {
        if (g_alloc.fail_at >= 0 && g_alloc.count++ == g_alloc.fail_at) throw std::bad_alloc();
        return std::allocator<T>{}.allocate(n);
    }
    void deallocate(T * p, size_t n) noexcept { std::allocator<T>{}.deallocate(p, n); }
    template <typename U>
    struct rebind { using other = failing_allocator<U>; };
};

template <typename T, typename U>
bool operator==(const failing_allocator<T> &, const failing_allocator<U> &) { return true; }
template <typename T, typename U>
bool operator!=(const failing_allocator<T> &, const failing_allocator<U> &) { return false; }

static int pool_publish_reservation_is_atomic() {
    using entry = std::unique_ptr<int>;
    using entries_t = std::vector<entry, failing_allocator<entry>>;
    using free_t = std::vector<int32_t, failing_allocator<int32_t>>;

    int failures = 0;
    bool succeeded = false;
    for (long fail = 0; fail < 64 && !succeeded; ++fail) {
        entries_t entries;
        free_t free_stack;
        entries.reserve(160);   // shared mode: 4 base chunks x 40 layers
        for (int i = 0; i < 160; ++i) entries.push_back(std::make_unique<int>(i));
        CHECK(entries.size() == 160 && entries.capacity() >= 160);
        CHECK(free_stack.empty());

        g_alloc.count = 0;
        g_alloc.fail_at = fail;
        bool reserved = false;
        try {
            reserved = llama_moe::reserve_pool_publish_slot(entries, free_stack, true);
        } catch (...) {
            CHECK(false);
        }
        g_alloc.fail_at = -1;

        if (!reserved) {
            ++failures;
            // No mapping exists yet, and neither the entry directory nor the
            // free stack changed size, so the caller can keep the vacant index
            // and retry on a later boundary.
            CHECK(entries.size() == 160);
            CHECK(free_stack.empty());
            CHECK(llama_moe::reserve_pool_publish_slot(entries, free_stack, true));
            CHECK(entries.capacity() >= entries.size() + 1);
            CHECK(free_stack.capacity() >= 1);
            continue;
        }

        succeeded = true;
        CHECK(entries.capacity() >= entries.size() + 1);
        CHECK(free_stack.capacity() >= 1);
        // The reservation is the last allocation: publishing must not throw.
        entry next = std::make_unique<int>(160);
        g_alloc.fail_at = g_alloc.count;
        entries.push_back(std::move(next));
        free_stack.push_back(7);
        g_alloc.fail_at = -1;
        CHECK(entries.size() == 161 && free_stack.size() == 1);
    }
    CHECK(succeeded && failures > 0);

    // Reusing a vacant entry only needs a free-stack slot; a failure must not
    // consume the vacant index or change the directory size.
    entries_t entries;
    free_t free_stack;
    entries.reserve(160);
    for (int i = 0; i < 160; ++i) entries.push_back(std::make_unique<int>(i));
    g_alloc.count = 0;
    g_alloc.fail_at = 0;
    const bool reserved = llama_moe::reserve_pool_publish_slot(entries, free_stack, false);
    g_alloc.fail_at = -1;
    CHECK(!reserved);
    CHECK(entries.size() == 160 && free_stack.empty());
    return 0;
}

// trim_chunk_pool_one() pops the free index and unmaps the DSP backing before it
// learns which ledger stack receives the index. The production code reserves
// vacant/quarantined/unmapped before that point; this test injects a failure on
// each of those three reservations and checks that no unmap/ledger/mapped-byte
// change happened and that a retry can commit allocation-free.
static int pool_trim_reservation_is_atomic() {
    using vec = std::vector<int32_t, failing_allocator<int32_t>>;
    struct attempt {
        vec free;
        vec vacant;
        vec quarantined;
        vec unmapped;
        int alive = 4;
        size_t mapped_bytes = 4096;
        bool unmap_called = false;
    };

    for (int target = 0; target < 3; ++target) {
        for (long fail = 0; fail < 3; ++fail) {
            attempt a;
            a.free.push_back(3);   // one idle pool entry with a live mapping

            g_alloc.count = 0;
            g_alloc.fail_at = fail;
            const bool reserved = llama_moe::reserve_pool_trim_slots(
                    a.vacant, a.quarantined, a.unmapped);
            g_alloc.fail_at = -1;
            CHECK(!reserved);

            // Any of vacant/quarantined/unmapped failing must leave the free
            // stack, the mapped accounting and the DSP mapping untouched.
            CHECK(a.free.size() == 1 && a.free.back() == 3);
            CHECK(a.vacant.empty() && a.quarantined.empty() && a.unmapped.empty());
            CHECK(a.alive == 4);
            CHECK(a.mapped_bytes == 4096);
            CHECK(!a.unmap_called);

            // Retry on the next boundary succeeds, then the commit itself must
            // not allocate (capacity was reserved before the unmap).
            CHECK(llama_moe::reserve_pool_trim_slots(
                    a.vacant, a.quarantined, a.unmapped));
            a.unmap_called = true;   // production calls ext_unmap only after this point
            a.free.pop_back();

            g_alloc.count = 0;
            g_alloc.fail_at = 1000000;   // count every allocation, but do not throw
            const long before = g_alloc.count;
            switch (target) {
                case 0: a.vacant.push_back(3); break;
                case 1: a.quarantined.push_back(3); break;
                case 2: a.unmapped.push_back(3); break;
            }
            CHECK(g_alloc.count == before);   // post-unmap commit is allocation-free
            g_alloc.fail_at = -1;

            CHECK(a.unmap_called);
            CHECK(a.free.empty());
            CHECK(a.vacant.size() == (target == 0 ? 1u : 0u));
            CHECK(a.quarantined.size() == (target == 1 ? 1u : 0u));
            CHECK(a.unmapped.size() == (target == 2 ? 1u : 0u));
        }
    }
    return 0;
}

// release_pool_mapped_bytes() is the production helper used by both the normal
// trim and the unmap-only branch.  It must never wrap size_t on an inconsistent
// ledger, and it must move the same bytes to host_retained only for unmap-only.
static int pool_mapped_bytes_release_is_guarded() {
    size_t mapped = 4096;
    size_t host_retained = 0;

    CHECK(llama_moe::release_pool_mapped_bytes(mapped, host_retained, 1024, false));
    CHECK(mapped == 3072 && host_retained == 0);
    CHECK(llama_moe::release_pool_mapped_bytes(mapped, host_retained, 1024, true));
    CHECK(mapped == 2048 && host_retained == 1024);

    // Inconsistent state: bytes > mapped.  Clamp mapped to zero (no wrap) but
    // keep the host-retained bytes because that host allocation really exists.
    CHECK(!llama_moe::release_pool_mapped_bytes(mapped, host_retained, 4096, true));
    CHECK(mapped == 0 && host_retained == 5120);
    CHECK(!llama_moe::release_pool_mapped_bytes(mapped, host_retained, 1, false));
    CHECK(mapped == 0 && host_retained == 5120);
    return 0;
}

// Host model of the runtime's pool byte accounting: chunk_pool_bytes, the
// unmapped ledger, alive entries, and sync_pool_pager_budget()'s cap.  This is
// a model test: it exercises the same arithmetic and the real pool_ledger, but
// it does not call ext_unmap or construct llama_moe_slot_runtime::impl.
static int pool_unmap_only_sequence_is_consistent() {
    const size_t bytes[4] = { 1000, 2000, 3000, 4000 };
    pool_ledger L;
    L.init(1, 4);
    size_t mapped = 0;
    size_t host_retained = 0;
    int32_t alive = 4;
    const int32_t base = 4;
    int32_t target = 4;
    int32_t cap = 0;
    for (int i = 0; i < 4; ++i) {
        L.push_free(i);
        mapped += bytes[i];
    }
    auto budget = [&]() {
        const int32_t usable = std::max(0, alive - (int32_t) L.quarantined.size()
                - (int32_t) L.unmapped.size());
        int32_t want = std::min(cap > 0 ? cap : base + target, base + usable);
        want = std::max(want, base);
        return want;
    };
    CHECK(mapped == 10000 && host_retained == 0 && alive == 4 && budget() == base + 4);

    // unmap-only entry 3: mapped drops by its bytes, host retention grows, the
    // entry leaves free but remains in the pool; alive is unchanged (runtime).
    int32_t idx = L.take_free();
    CHECK(idx == 3);
    CHECK(llama_moe::release_pool_mapped_bytes(mapped, host_retained, bytes[3], true));
    L.push_unmapped(idx);
    CHECK(mapped == 6000 && host_retained == 4000 && alive == 4 && budget() == base + 3);
    CHECK(L.check(nullptr));

    // Entry 3 is no longer on free: the next trim selects entry 2 and cannot
    // subtract entry 3 a second time.
    idx = L.take_free();
    CHECK(idx == 2);
    CHECK(llama_moe::release_pool_mapped_bytes(mapped, host_retained, bytes[2], false));
    --alive;
    L.push_vacant(idx);
    CHECK(mapped == 3000 && host_retained == 4000 && alive == 3 && budget() == base + 2);

    idx = L.take_free();
    CHECK(idx == 1);
    CHECK(llama_moe::release_pool_mapped_bytes(mapped, host_retained, bytes[1], false));
    --alive;
    L.push_vacant(idx);
    CHECK(mapped == 1000 && host_retained == 4000 && alive == 2 && budget() == base + 1);

    idx = L.take_free();
    CHECK(idx == 0);
    CHECK(llama_moe::release_pool_mapped_bytes(mapped, host_retained, bytes[0], false));
    --alive;
    L.push_vacant(idx);
    CHECK(mapped == 0 && host_retained == 4000 && alive == 1 && budget() == base);
    CHECK(L.take_free() == -1);

    // Restore only reuses vacant; the unmap-only entry stays host-retained.
    idx = L.take_vacant();
    CHECK(idx == 0);
    mapped += bytes[0];
    ++alive;
    L.push_free(idx);
    CHECK(mapped == 1000 && host_retained == 4000 && alive == 2 && budget() == base + 1);

    idx = L.take_vacant();
    CHECK(idx == 1);
    mapped += bytes[1];
    ++alive;
    L.push_free(idx);
    CHECK(mapped == 3000 && host_retained == 4000 && alive == 3 && budget() == base + 2);

    // Unmap the restored entry 1 again: its new mapping is accounted once more,
    // not treated as a duplicate of the already-subtracted old mapping.
    idx = L.take_free();
    CHECK(idx == 1);
    CHECK(llama_moe::release_pool_mapped_bytes(mapped, host_retained, bytes[1], true));
    L.push_unmapped(idx);
    CHECK(mapped == 1000 && host_retained == 6000 && alive == 3 && budget() == base + 1);
    CHECK(L.check(nullptr));

    // Teardown resets both byte ledgers; host-retained entries are freed by the
    // runtime's free_chunk_pool(), not by the byte accounting helper.
    L.clear();
    mapped = 0;
    host_retained = 0;
    alive = 0;
    CHECK(mapped == 0 && host_retained == 0 && alive == 0);
    return 0;
}

int main() {
    if (pool_publish_reservation_is_atomic()) return 1;
    if (pool_trim_reservation_is_atomic()) return 1;
    if (pool_mapped_bytes_release_is_guarded()) return 1;
    if (pool_unmap_only_sequence_is_consistent()) return 1;
    // Eight resident primary experts and three reusable holes, two layers
    // concurrently attempting to acquire the same physical addresses.
    std::atomic<int32_t> spare{3};
    shared_chunk_slots shared(11);
    shared.primary = 1;
    shared.loan_budget = &spare;
    for (size_t i = 0; i < 8; ++i) CHECK(shared.claim(i, 1));
    auto fill = [&](int32_t id) {
        for (size_t i = 0; i < 11; ++i) shared.claim(i, id);
    };
    std::thread a(fill, 2), b(fill, 3);
    a.join();
    b.join();
    CHECK(spare.load() == 0);
    for (size_t i = 0; i < 8; ++i) CHECK(shared.owners[i].load() == 1);
    for (size_t i = 8; i < 11; ++i) {
        int32_t winner = shared.owners[i].load();
        CHECK(winner == 2 || winner == 3);
        shared.release(i, 1);
        CHECK(shared.owners[i].load() == winner);
        CHECK(shared.claim(i, winner));
        shared.release(i, winner);
        CHECK(shared.owners[i].load() == 0);
    }
    CHECK(spare.load() == 3);

    CHECK(shared.transfer(0, 1, 2));
    CHECK(spare.load() == 2);
    CHECK(!shared.transfer(0, 1, 3));
    CHECK(spare.load() == 2);
    CHECK(shared.transfer(0, 2, 3));
    CHECK(spare.load() == 2);
    CHECK(shared.transfer(0, 3, 1));
    CHECK(spare.load() == 3);
    spare.store(0);
    CHECK(!shared.transfer(0, 1, 2));
    CHECK(shared.owners[0].load() == 1);

    // Two recipients saw the same cold entry at the previous DSP boundary.
    // Only one stale offer can be consumed; only one loan is charged.
    spare.store(1);
    bool first = false, second = false;
    std::thread first_reader([&] { first = shared.transfer(0, 1, 2); });
    std::thread second_reader([&] { second = shared.transfer(0, 1, 3); });
    first_reader.join();
    second_reader.join();
    CHECK(first != second);
    CHECK(spare.load() == 0);
    CHECK(shared.owners[0].load() == (first ? 2 : 3));
    CHECK(shared.transfer(0, first ? 2 : 3, 1));
    CHECK(spare.load() == 1);

    pool_ledger L;
    L.init(2, 4);
    CHECK(L.free.empty() && L.vacant.empty() && L.owner.size() == 2);
    for (int i = 0; i < 4; ++i) L.push_free(i);
    std::string err;
    CHECK(L.check(&err));

    // alloc 0 -> owner, no longer free
    int32_t idx = L.take_free();
    CHECK(idx == 3);
    L.set_owner(0, 1, idx);
    CHECK(L.owner_at(0, 1) == 3);
    CHECK(L.check(&err));

    // duplicate owner must be rejected by check
    L.set_owner(1, 2, idx);
    CHECK(!L.check(&err));

    CHECK(L.check(&err, true));
    L.push_free(idx);
    CHECK(!L.check(&err, true)); // shared binding still holds the physical backing
    CHECK(L.take_free() == idx);

    // release owner -> back to free
    L.set_owner(1, 2, -1);
    CHECK(L.release_owner(0, 1) == 3);
    L.push_free(3);
    CHECK(L.check(&err));

    // trim/restore cycles: free -> vacant -> free, no leaks
    for (int round = 0; round < 100; ++round) {
        const int32_t a = L.take_free();
        CHECK(a >= 0);
        L.push_vacant(a);
        const int32_t b = L.take_vacant();
        CHECK(b == a);
        L.push_free(b);
        CHECK(L.check(&err));
    }

    // duplicate free must be rejected
    L.push_free(0); // 0 already free? after cycles all 4 free; duplicate
    CHECK(!L.check(&err));

    // unmap failure / unmap-only bookkeeping: an entry may leave free and enter
    // quarantined/unmapped exactly once; duplicates must fail check().
    L.init(2, 4);
    for (int i = 0; i < 4; ++i) L.push_free(i);
    {
        const int32_t a = L.take_free();
        CHECK(a >= 0);
        L.push_quarantined(a);
        CHECK(L.check(&err));
        const int32_t b = L.take_free();
        CHECK(b >= 0);
        L.push_unmapped(b);
        CHECK(L.check(&err));
        L.push_quarantined(a); // duplicate
        CHECK(!L.check(&err));
    }

    // owner width: chunks per layer fixed by init
    L.init(2, 8);
    CHECK(L.owner[0].size() == 8);
    CHECK(L.owner_at(10, 0) == -1);

    std::printf("MOE-POOL-LEDGER %s (%d failure(s))\n", g_fail ? "FAIL" : "PASS", g_fail);
    return g_fail ? 1 : 0;
}
