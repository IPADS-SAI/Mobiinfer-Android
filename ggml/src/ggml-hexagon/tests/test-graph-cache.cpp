// Host-only unit test for ggml-hexagon-graph-cache.h (per-split-uid LRU).
//
// No Hexagon SDK, DSP, or device is touched; only a host C++17 compiler is
// required. Build and run with:
//   bash ggml/src/ggml-hexagon/tests/run-graph-cache-test.sh

#include "ggml-hexagon-graph-cache.h"
#include "ggml-hexagon-stage2-replay.h"

#include <cstdio>
#include <memory>
#include <utility>
#include <vector>

using intvec  = std::vector<int>;
using cache_t = ggml_hexagon_graph_cache<intvec>;

static int g_failures = 0;

static void expect(bool got, bool want, const char * what) {
    if (got != want) {
        std::printf("FAIL %-64s got=%d want=%d\n", what, got ? 1 : 0, want ? 1 : 0);
        ++g_failures;
    } else {
        std::printf("ok   %-64s %d\n", what, got ? 1 : 0);
    }
}

static void expect_size(size_t got, size_t want, const char * what) {
    if (got != want) {
        std::printf("FAIL %-64s got=%zu want=%zu\n", what, got, want);
        ++g_failures;
    } else {
        std::printf("ok   %-64s %zu\n", what, got);
    }
}

static void expect_u64(uint64_t got, uint64_t want, const char * what) {
    if (got != want) {
        std::printf("FAIL %-64s got=%llu want=%llu\n", what,
                    (unsigned long long) got, (unsigned long long) want);
        ++g_failures;
    } else {
        std::printf("ok   %-64s %llu\n", what, (unsigned long long) got);
    }
}

// 1. capacity=1 must reproduce exact legacy single-slot cached_uid behavior.
static void test_capacity_one_legacy_parity() {
    std::printf("\n[1] capacity=1: legacy single-slot parity\n");
    cache_t cache(1);
    expect_size(cache.capacity(), 1, "capacity=1 reports capacity 1");
    expect(cache.empty(), true, "capacity=1 starts empty");

    cache.put(10, intvec{ 1, 2 });
    expect(cache.get(10) != nullptr, true, "capacity=1 immediate repeat hits");
    expect_size(cache.total_nodes(), 2, "capacity=1 total_nodes is 2");

    // Alternating target (10) <-> draft (11) causes 100% miss after cold fill.
    cache.put(11, intvec{ 3, 4, 5 });
    expect(cache.get(10) == nullptr, true, "capacity=1 get(target=10) misses after draft put");
    const intvec * b = cache.get(11);
    expect(b != nullptr, true, "capacity=1 get(draft=11) hits");
    if (b != nullptr) {
        expect_size(b->size(), 3, "capacity=1 draft node count");
        expect((*b)[2] == 5, true, "capacity=1 draft content");
    }
    expect_size(cache.size(), 1, "capacity=1 size stays 1");
    expect_size(cache.total_nodes(), 3, "capacity=1 total_nodes updated to 3");
    expect_u64(cache.evictions(), 1, "capacity=1 second distinct uid evicted first");
}

// 2. capacity=2: LRU eviction order after recency refresh.
static void test_capacity_two_lru() {
    std::printf("\n[2] capacity=2: put A,B; get A; put C evicts B\n");
    cache_t cache(2);

    cache.put(1, intvec{ 1 });
    cache.put(2, intvec{ 2 });
    expect(cache.get(1) != nullptr, true, "capacity=2 get(A) hits and refreshes recency");

    cache.put(3, intvec{ 3 });

    expect(cache.get(1) != nullptr, true, "capacity=2 get(A) still hits (MRU)");
    expect(cache.get(2) == nullptr, true, "capacity=2 get(B) misses (LRU evicted)");
    expect(cache.get(3) != nullptr, true, "capacity=2 get(C) hits");
    expect_size(cache.size(), 2, "capacity=2 size stays 2");
    expect_size(cache.total_nodes(), 2, "capacity=2 total_nodes stays 2");
    expect_u64(cache.evictions(), 1, "capacity=2 exactly one eviction");
}

// 3. Default capacity (64): 41 target MoE-SSD splits + 4 draft splits = 45-split ping-pong.
static void test_default_45_split_speculative_pingpong() {
    std::printf("\n[3] default capacity=64: 41 target + 4 draft (45-split) ping-pong\n");
    cache_t cache; // default constructor -> capacity 512, max_total_nodes 65536
    expect_size(cache.capacity(), GGML_HEXAGON_GRAPH_CACHE_DEFAULT_ENTRIES, "default capacity is 512");
    expect_size(cache.max_total_nodes(), GGML_HEXAGON_GRAPH_CACHE_DEFAULT_MAX_NODES,
                "default max_total_nodes is 65536");

    constexpr size_t N_TARGET = 41;
    constexpr size_t N_DRAFT  = 4;
    constexpr size_t N_TOTAL  = N_TARGET + N_DRAFT; // 45 splits
    constexpr size_t NODES_PER_TARGET_SPLIT = 80;   // 41 * 80 = 3280 nodes
    constexpr size_t NODES_PER_DRAFT_SPLIT  = 120;  // 4 * 120 = 480 nodes

    // Cold round: 45 misses, 45 puts.
    bool cold_all_miss = true;
    for (size_t i = 0; i < N_TARGET; ++i) {
        const uint64_t uid = 1000 + i;
        cold_all_miss = cold_all_miss && (cache.get(uid) == nullptr);
        cache.put(uid, intvec(NODES_PER_TARGET_SPLIT, (int) uid));
    }
    for (size_t i = 0; i < N_DRAFT; ++i) {
        const uint64_t uid = 2000 + i;
        cold_all_miss = cold_all_miss && (cache.get(uid) == nullptr);
        cache.put(uid, intvec(NODES_PER_DRAFT_SPLIT, (int) uid));
    }
    expect(cold_all_miss, true, "45-split cold round: all 45 splits miss");
    expect_size(cache.size(), N_TOTAL, "45 unique splits cached");
    expect_size(cache.total_nodes(),
                N_TARGET * NODES_PER_TARGET_SPLIT + N_DRAFT * NODES_PER_DRAFT_SPLIT,
                "total_nodes matches 45 cached splits");
    expect_u64(cache.evictions(), 0, "0 evictions for 45 splits in default cap=256");

    // Steady-state rounds 1..10: alternating 41 target <-> 4 draft must be 100% hits.
    bool steady_all_hit = true;
    for (int step = 0; step < 10; ++step) {
        for (size_t i = 0; i < N_TARGET; ++i) {
            const uint64_t uid = 1000 + i;
            const intvec * v = cache.get(uid);
            steady_all_hit = steady_all_hit &&
                             (v != nullptr && v->size() == NODES_PER_TARGET_SPLIT && (*v)[0] == (int) uid);
        }
        for (size_t i = 0; i < N_DRAFT; ++i) {
            const uint64_t uid = 2000 + i;
            const intvec * v = cache.get(uid);
            steady_all_hit = steady_all_hit &&
                             (v != nullptr && v->size() == NODES_PER_DRAFT_SPLIT && (*v)[0] == (int) uid);
        }
    }
    expect(steady_all_hit, true, "10 alternating 45-split target/draft rounds 100% hit");
    expect_u64(cache.hits(), (uint64_t) (10 * N_TOTAL), "450 steady-state hits across 10 rounds");
    expect_u64(cache.misses(), (uint64_t) N_TOTAL, "misses unchanged (only cold 45)");
    expect_u64(cache.evictions(), 0, "still 0 evictions in steady state");
}

// 4. capacity=128 (max): fill 128, 129th evicts LRU, size never exceeds 128.
static void test_capacity_max() {
    std::printf("\n[4] capacity=128: fill 128, 129th evicts LRU, size <= 128\n");
    {
        cache_t cache(128);
        for (uint64_t uid = 1; uid <= 128; ++uid) {
            cache.put(uid, intvec{ (int) uid });
        }
        expect_size(cache.size(), 128, "capacity=128 size after 128 puts");
        bool all_hit = true;
        for (uint64_t uid = 1; uid <= 128; ++uid) {
            all_hit = all_hit && (cache.get(uid) != nullptr);
        }
        expect(all_hit, true, "capacity=128 all 128 uids hit");
        // Refreshing 1..128 in order leaves uid 1 as LRU and uid 128 as MRU.
        cache.put(129, intvec{ 129 });
        expect_size(cache.size(), 128, "capacity=128 size after 129th put");
        expect(cache.get(1) == nullptr, true, "capacity=128 129th put evicted LRU uid 1");
        expect(cache.get(128) != nullptr, true, "capacity=128 MRU uid 128 kept");
        expect(cache.get(129) != nullptr, true, "capacity=128 new uid 129 hit");
    }
    {
        // Touch uid 1 right before overflow: now uid 2 must be evicted.
        cache_t cache(128);
        for (uint64_t uid = 1; uid <= 128; ++uid) {
            cache.put(uid, intvec{ (int) uid });
        }
        expect(cache.get(1) != nullptr, true, "capacity=128 refresh uid 1");
        cache.put(129, intvec{ 129 });
        expect(cache.get(1) != nullptr, true, "capacity=128 refreshed uid 1 survives");
        expect(cache.get(2) == nullptr, true, "capacity=128 unrefreshed uid 2 evicted");
        expect(cache.get(129) != nullptr, true, "capacity=128 uid 129 hit");
        expect_size(cache.size(), 128, "capacity=128 size stays 128");
    }
}

// 5. uid == 0 always bypasses the cache.
static void test_uid_zero_bypass() {
    std::printf("\n[5] uid=0: put ignored, get always null, no eviction\n");
    cache_t cache(2);

    intvec v0{ 7, 8 };
    expect(cache.put(0, std::move(v0)) == nullptr, true, "put(0) returns null");
    expect_size(v0.size(), 2, "put(0) does not move caller vector");
    expect_size(cache.size(), 0, "put(0) does not create an entry");
    expect(cache.get(0) == nullptr, true, "get(0) returns null");
    expect_u64(cache.ignored_puts(), 1, "put(0) counted as ignored");
    expect_u64(cache.misses(), 1, "get(0) counted as miss");

    cache.put(5, intvec{ 5 });
    cache.put(6, intvec{ 6 });
    expect(cache.put(0, intvec{ 99 }) == nullptr, true, "put(0) on full cache returns null");
    expect(cache.get(5) != nullptr, true, "put(0) does not evict uid 5");
    expect(cache.get(6) != nullptr, true, "put(0) does not evict uid 6");
    expect_u64(cache.evictions(), 0, "put(0) causes 0 evictions");
    expect_u64(cache.ignored_puts(), 2, "second put(0) counted as ignored");
}

// 6. Duplicate/update behavior & move semantics.
static void test_duplicate_update_and_move() {
    std::printf("\n[6] duplicate put updates in place and refreshes LRU; move semantics\n");
    cache_t cache(2);

    intvec source{ 11, 22, 33, 44 };
    const intvec * p1 = cache.put(42, std::move(source));
    expect(source.empty(), true, "source vector is empty after move put");
    expect(p1 != nullptr && p1->size() == 4 && (*p1)[3] == 44, true, "stored content preserved");

    cache.put(43, intvec{ 1 });
    expect_size(cache.total_nodes(), 5, "total_nodes is 4 + 1 = 5");

    // Duplicate put on uid 42 replaces value and refreshes LRU stamp above uid 43.
    const intvec * p1_updated = cache.put(42, intvec{ 99, 100 });
    expect(p1_updated == p1, true, "duplicate put updates slot in place");
    expect(p1_updated != nullptr && p1_updated->size() == 2 && (*p1_updated)[0] == 99, true,
           "duplicate put replaced payload");
    expect_size(cache.size(), 2, "duplicate put keeps size 2");
    expect_size(cache.total_nodes(), 3, "duplicate put adjusts total_nodes to 2 + 1 = 3");
    expect_u64(cache.evictions(), 0, "duplicate put does not increment evictions");

    // Inserting uid 44 must now evict uid 43 (not refreshed uid 42).
    cache.put(44, intvec{ 2 });
    expect(cache.get(42) != nullptr, true, "refreshed uid 42 survives eviction");
    expect(cache.get(43) == nullptr, true, "older uid 43 evicted");
    expect(cache.get(44) != nullptr, true, "new uid 44 hits");
    expect_size(cache.total_nodes(), 3, "total_nodes is 2 + 1 = 3 after eviction");
}

// 7. clear() drops everything and resets counters; cache remains usable afterwards.
static void test_clear_and_reuse() {
    std::printf("\n[7] clear: resets entries, total_nodes, and counters; cache reusable\n");
    cache_t cache(4, 10);
    cache.put(1, intvec{ 1, 2 });
    cache.put(2, intvec{ 3, 4, 5 });
    cache.get(1);
    cache.put(0, intvec{ 0 });
    cache.put(3, intvec(20, 9)); // oversized skip

    cache.clear();
    expect(cache.empty(), true, "empty() is true after clear");
    expect_size(cache.size(), 0, "size is 0 after clear");
    expect_size(cache.total_nodes(), 0, "total_nodes is 0 after clear");
    expect_u64(cache.hits(), 0, "hits reset by clear");
    expect_u64(cache.misses(), 0, "misses reset by clear");
    expect_u64(cache.puts(), 0, "puts reset by clear");
    expect_u64(cache.evictions(), 0, "evictions reset by clear");
    expect_u64(cache.ignored_puts(), 0, "ignored_puts reset by clear");
    expect_u64(cache.oversized_skips(), 0, "oversized_skips reset by clear");

    expect(cache.get(1) == nullptr, true, "get(1) misses after clear");
    expect(cache.get(2) == nullptr, true, "get(2) misses after clear");
    expect_u64(cache.misses(), 2, "2 misses recorded after clear");

    // Re-populating after clear works identically.
    cache.put(1, intvec{ 7, 8 });
    const intvec * v = cache.get(1);
    expect(v != nullptr && v->size() == 2 && (*v)[1] == 8, true, "cache usable after clear");
    expect_size(cache.total_nodes(), 2, "total_nodes tracks new entries after clear");
}

// 8. Hit/miss/put/eviction counters match exact LRU trace.
static void test_stats() {
    std::printf("\n[8] stats and LRU order accounting\n");
    cache_t cache(3);

    cache.put(1, intvec{ 1 });
    cache.put(2, intvec{ 2 });
    cache.put(3, intvec{ 3 });

    expect(cache.get(1) != nullptr, true, "stats get(1) hit");
    expect(cache.get(9) == nullptr, true, "stats get(9) miss");

    cache.put(4, intvec{ 4 });       // evicts LRU uid 2
    expect(cache.get(2) == nullptr, true, "stats uid 2 evicted");
    cache.put(3, intvec{ 3, 3 });    // refresh existing uid 3
    cache.put(5, intvec{ 5 });       // evicts LRU uid 1

    expect(cache.get(1) == nullptr, true, "stats uid 1 evicted after refresh");
    expect(cache.get(3) != nullptr, true, "stats uid 3 hit");
    expect(cache.get(4) != nullptr, true, "stats uid 4 hit");
    expect(cache.get(5) != nullptr, true, "stats uid 5 hit");
    expect_size(cache.size(), 3, "stats size stays at capacity 3");
    expect_size(cache.total_nodes(), 4, "stats total_nodes (uid3:2 + uid4:1 + uid5:1)");
    expect_u64(cache.hits(), 4, "stats hits");
    expect_u64(cache.misses(), 3, "stats misses (uid 9, uid 2, uid 1)");
    expect_u64(cache.puts(), 6, "stats puts (3 fill + uid4 + uid3 refresh + uid5)");
    expect_u64(cache.evictions(), 2, "stats evictions");
}

// 9. Total-node budget eviction & oversized-entry skip.
static void test_node_budget_and_oversized() {
    std::printf("\n[9] total-node budget eviction and oversized-entry skip\n");
    // Entry cap = 16, total-node budget = 100.
    cache_t cache(16, 100);
    expect_size(cache.max_total_nodes(), 100, "max_total_nodes configured to 100");

    // Insert 4 entries of 25 nodes each -> total_nodes == 100 (exact budget).
    cache.put(1, intvec(25, 1));
    cache.put(2, intvec(25, 2));
    cache.put(3, intvec(25, 3));
    cache.put(4, intvec(25, 4));
    expect_size(cache.size(), 4, "4 entries fit within 100-node budget");
    expect_size(cache.total_nodes(), 100, "total_nodes == 100");
    expect_u64(cache.evictions(), 0, "0 evictions at exact budget");

    // Touch uid 1 so LRU order (oldest -> newest) is: 2, 3, 4, 1.
    expect(cache.get(1) != nullptr, true, "refresh uid 1 before budget eviction");

    // Insert uid 5 with 60 nodes -> must evict 3 LRU entries (2, 3, 4 = 75 nodes)
    // so remaining 1 (25) + 5 (60) = 85 <= 100.
    const intvec * p5 = cache.put(5, intvec(60, 5));
    expect(p5 != nullptr && p5->size() == 60, true, "uid 5 stored after node-budget eviction");
    expect_size(cache.size(), 2, "size reduced to 2 by node budget");
    expect_size(cache.total_nodes(), 85, "total_nodes == 25 + 60 = 85");
    expect_u64(cache.evictions(), 3, "3 LRU entries evicted to satisfy node budget");
    expect(cache.get(2) == nullptr, true, "LRU uid 2 evicted");
    expect(cache.get(3) == nullptr, true, "LRU uid 3 evicted");
    expect(cache.get(4) == nullptr, true, "LRU uid 4 evicted");
    expect(cache.get(1) != nullptr, true, "refreshed uid 1 survived budget eviction");
    expect(cache.get(5) != nullptr, true, "new uid 5 hits");

    // Oversized new entry (> 100 nodes): must skip cleanly without moving caller's
    // vector and without evicting existing entries.
    intvec huge(101, 77);
    const intvec * p_huge = cache.put(6, std::move(huge));
    expect(p_huge == nullptr, true, "oversized new split returns nullptr");
    expect_size(huge.size(), 101, "oversized split leaves caller vector intact");
    expect(huge[0] == 77 && huge[100] == 77, true, "caller fallback payload preserved");
    expect_u64(cache.oversized_skips(), 1, "oversized_skips incremented to 1");
    expect_size(cache.size(), 2, "oversized skip does not evict existing entries");
    expect_size(cache.total_nodes(), 85, "total_nodes unchanged after oversized skip");
    expect(cache.get(1) != nullptr && cache.get(5) != nullptr, true,
           "existing entries still hit after oversized skip");

    // Duplicate-key growth beyond budget: growing uid 1 from 25 -> 80 nodes
    // must evict peer uid 5 (60 nodes) so total_nodes == 80 <= 100.
    const intvec * p1_big = cache.put(1, intvec(80, 11));
    expect(p1_big != nullptr && p1_big->size() == 80 && (*p1_big)[0] == 11, true,
           "duplicate-key growth succeeds");
    expect_size(cache.size(), 1, "peer evicted on duplicate-key growth");
    expect_size(cache.total_nodes(), 80, "total_nodes == 80 after duplicate growth");
    expect(cache.get(5) == nullptr, true, "peer uid 5 evicted on uid 1 growth");
    expect(cache.get(1) != nullptr, true, "grown uid 1 hits");

    // Duplicate-key replaced by oversized entry: removes stale uid 1 so stale
    // payload is never served, leaves caller vector intact, increments oversized_skips.
    intvec huge_dup(150, 88);
    expect(cache.put(1, std::move(huge_dup)) == nullptr, true,
           "oversized duplicate put returns nullptr");
    expect_size(huge_dup.size(), 150, "oversized duplicate put leaves caller vector intact");
    expect(cache.get(1) == nullptr, true, "stale uid 1 removed on oversized duplicate put");
    expect_size(cache.size(), 0, "size drops to 0 after removing stale uid 1");
    expect_size(cache.total_nodes(), 0, "total_nodes drops to 0");
    expect_u64(cache.oversized_skips(), 2, "oversized_skips incremented to 2");

    // Exact budget boundary (single split == max_total_nodes) IS cached.
    const intvec * p_exact = cache.put(7, intvec(100, 7));
    expect(p_exact != nullptr && p_exact->size() == 100, true,
           "split equal to max_total_nodes is cached");
    expect_size(cache.total_nodes(), 100, "total_nodes == 100 at boundary");
}

// 10. Pointer & entry lifetime invariants:
//     - Non-owning raw pointers (simulating ggml_tensor*) inside evicted/cleared
//       entries are never dereferenced on destruction.
//     - Owned resources (simulating htp_opnode::dummy shared_ptr) are destroyed
//       exactly once on overwrite, eviction, clear(), or cache teardown.
//     - Reserved storage keeps pointers to non-evicted entries stable across
//       non-evicting puts up to capacity.
struct mock_opnode {
    const int *          non_owning_tensor = nullptr; // simulates const ggml_tensor *
    std::shared_ptr<int> owned_dummy;                 // simulates std::shared_ptr<ggml_tensor>
    int *                live_counter      = nullptr;

    mock_opnode(const int * ext, std::shared_ptr<int> dummy, int * counter)
        : non_owning_tensor(ext), owned_dummy(std::move(dummy)), live_counter(counter) {
        if (live_counter) {
            ++(*live_counter);
        }
    }
    mock_opnode(const mock_opnode & o)
        : non_owning_tensor(o.non_owning_tensor), owned_dummy(o.owned_dummy), live_counter(o.live_counter) {
        if (live_counter) {
            ++(*live_counter);
        }
    }
    mock_opnode(mock_opnode && o) noexcept
        : non_owning_tensor(o.non_owning_tensor),
          owned_dummy(std::move(o.owned_dummy)),
          live_counter(o.live_counter) {
        o.live_counter = nullptr;
    }
    mock_opnode & operator=(const mock_opnode &) = delete;
    mock_opnode & operator=(mock_opnode && o) noexcept {
        if (this != &o) {
            if (live_counter) {
                --(*live_counter);
            }
            non_owning_tensor = o.non_owning_tensor;
            owned_dummy       = std::move(o.owned_dummy);
            live_counter      = o.live_counter;
            o.live_counter    = nullptr;
        }
        return *this;
    }
    ~mock_opnode() {
        // Deliberately never dereferences non_owning_tensor (may already be freed
        // after a graph rebuild, mirroring ~htp_opnode()).
        if (live_counter) {
            --(*live_counter);
        }
    }
};

static void test_pointer_and_lifetime_invariants() {
    std::printf("\n[10] pointer stability and entry lifetime invariants\n");
    int live_nodes = 0;

    {
        ggml_hexagon_graph_cache<std::vector<mock_opnode>> cache(4);

        // Simulate a graph whose external ggml_tensor storage is freed after rebuild.
        auto ext_graph1 = std::make_unique<int>(12345);
        std::weak_ptr<int> weak_dummy1;
        {
            auto dummy1 = std::make_shared<int>(77);
            weak_dummy1 = dummy1;
            std::vector<mock_opnode> nodes1;
            nodes1.emplace_back(ext_graph1.get(), dummy1, &live_nodes);
            const auto * ptr1 = cache.put(100, std::move(nodes1));

            // Insert 3 more entries (filling capacity=4 without reallocation).
            auto dummy2 = std::make_shared<int>(88);
            std::vector<mock_opnode> nodes2;
            nodes2.emplace_back(nullptr, dummy2, &live_nodes);
            cache.put(101, std::move(nodes2));

            std::vector<mock_opnode> nodes3;
            nodes3.emplace_back(nullptr, std::make_shared<int>(89), &live_nodes);
            cache.put(102, std::move(nodes3));

            std::vector<mock_opnode> nodes4;
            nodes4.emplace_back(nullptr, std::make_shared<int>(90), &live_nodes);
            cache.put(103, std::move(nodes4));

            // Reserved storage keeps ptr1 stable across non-evicting puts.
            expect(cache.get(100) == ptr1, true, "reserved vector keeps non-evicted entry address stable");
            expect(live_nodes == 4, true, "4 live mock_opnode instances in full cache");
        }

        // Destroy external "graph 1" tensor storage BEFORE uid 100 is evicted.
        // Because graph rebuild assigns fresh UIDs (never 100 again), uid 100 is
        // never looked up again; evicting or clearing it must cleanly free dummy1
        // without dereferencing ext_graph1.
        ext_graph1.reset();
        expect(!weak_dummy1.expired(), true, "owned dummy alive while cached");

        // Touch 101, 102, 103 so 100 becomes LRU, then evict 100 with uid 104.
        cache.get(101);
        cache.get(102);
        cache.get(103);
        std::vector<mock_opnode> nodes5;
        nodes5.emplace_back(nullptr, std::make_shared<int>(91), &live_nodes);
        cache.put(104, std::move(nodes5));

        expect(weak_dummy1.expired(), true, "evicted entry destroyed owned dummy");
        expect(live_nodes == 4, true, "live node count stays 4 after eviction");

        cache.clear();
        expect(live_nodes == 0, true, "clear() destroys all cached mock_opnode instances");

        // Re-insert one entry and verify cache destructor cleans it up.
        std::vector<mock_opnode> nodes6;
        nodes6.emplace_back(nullptr, std::make_shared<int>(92), &live_nodes);
        cache.put(200, std::move(nodes6));
        expect(live_nodes == 1, true, "1 live mock_opnode before cache destruction");
    }

    expect(live_nodes == 0, true, "cache destructor destroys all remaining entries (0 leaks)");
}

// 11. Environment variable normalization.
static void test_normalization() {
    std::printf("\n[11] GGML_HEXAGON_GRAPH_CACHE_ENTRIES normalization\n");
    bool invalid = false;
    bool clamped = false;

    expect_size(ggml_hexagon_graph_cache_capacity(nullptr, invalid, clamped), 512, "unset -> default 512");
    expect(invalid || clamped, false, "unset sets no warning flags");

    expect_size(ggml_hexagon_graph_cache_capacity("", invalid, clamped), 512, "empty -> default 512");
    expect(invalid || clamped, false, "empty sets no warning flags");

    expect_size(ggml_hexagon_graph_cache_capacity("1", invalid, clamped), 1, "1 -> legacy 1");
    expect(invalid || clamped, false, "1 sets no warning flags");

    expect_size(ggml_hexagon_graph_cache_capacity("2", invalid, clamped), 2, "2 -> 2");
    expect_size(ggml_hexagon_graph_cache_capacity("64", invalid, clamped), 64, "64 -> 64");
    expect_size(ggml_hexagon_graph_cache_capacity("512", invalid, clamped), 512, "512 -> 512");
    expect_size(ggml_hexagon_graph_cache_capacity("1024", invalid, clamped), 1024, "1024 -> 1024");
    expect(invalid || clamped, false, "1024 sets no warning flags");

    expect_size(ggml_hexagon_graph_cache_capacity("1025", invalid, clamped), 1024, "1025 -> clamped 1024");
    expect(clamped, true, "1025 sets clamped flag");
    expect(invalid, false, "1025 is not invalid");

    expect_size(ggml_hexagon_graph_cache_capacity("999999999999999999999999", invalid, clamped), 1024,
                "positive overflow -> clamped 1024");
    expect(clamped, true, "positive overflow sets clamped flag");
    expect(invalid, false, "positive overflow is not invalid");

    expect_size(ggml_hexagon_graph_cache_capacity("-999999999999999999999999", invalid, clamped), 512,
                "negative overflow -> fallback 512");
    expect(invalid, true, "negative overflow sets invalid flag");
    expect(clamped, false, "negative overflow is not clamped");

    expect_size(ggml_hexagon_graph_cache_capacity("0", invalid, clamped), 512, "0 -> fallback 512");
    expect(invalid, true, "0 sets invalid flag");
    expect_size(ggml_hexagon_graph_cache_capacity("-3", invalid, clamped), 512, "negative -> fallback 512");
    expect(invalid, true, "negative sets invalid flag");
    expect_size(ggml_hexagon_graph_cache_capacity("abc", invalid, clamped), 512, "non-integer -> fallback 512");
    expect(invalid, true, "non-integer sets invalid flag");
    expect_size(ggml_hexagon_graph_cache_capacity("64x", invalid, clamped), 512, "trailing junk -> fallback 512");
    expect(invalid, true, "trailing junk sets invalid flag");
    expect_size(ggml_hexagon_graph_cache_capacity("   ", invalid, clamped), 512, "whitespace only -> fallback 512");
    expect(invalid, true, "whitespace only sets invalid flag");

    // Constructor defensive clamping.
    cache_t def;
    expect_size(def.capacity(), 512, "default constructor capacity is 512");
    cache_t big(2048);
    expect_size(big.capacity(), 1024, "constructor clamps capacity > 1024 to 1024");
    cache_t zero(0);
    expect_size(zero.capacity(), 1, "constructor clamps capacity 0 to 1");

    // Full 7-width decode-split speculative verify working set:
    // widths 1..3 (3*41=123) + widths 4..7 (4*81=324) + draft (20) = 467 UIDs
    // fits completely inside default 512-entry / 65536-node cache with 0 evictions.
    for (uint64_t uid = 1; uid <= 467; ++uid) {
        def.put(uid, intvec(80, (int) uid));
    }
    expect_size(def.evictions(), 0, "467 active decode-split MoE UIDs cause 0 evictions");
    const uint64_t hits_before = def.hits();
    for (uint64_t uid = 1; uid <= 467; ++uid) {
        expect(def.get(uid) != nullptr, true, "467 active decode-split MoE UIDs all hit");
    }
    expect_u64(def.hits() - hits_before, 467, "100% cache hit rate across 467 decode-split UIDs");
}

// 12. Sequential O(1) cursor hint + put_mut() compiled-entry mutation + eviction safety.
static void test_sequential_o1_cursor_and_put_mut() {
    std::printf("\n[12] sequential O(1) cursor hint + put_mut + eviction safety\n");

    struct compiled_entry {
        std::vector<int> nodes;
        bool             compiled_valid = false;
        int              compiled_tag   = 0;
        size_t           size() const { return nodes.size(); }
    };

    ggml_hexagon_graph_cache<compiled_entry> cache(4, 100);
    for (uint64_t uid = 100; uid < 104; ++uid) {
        compiled_entry e;
        e.nodes = { (int) uid, (int) uid + 1 };
        compiled_entry * p = cache.put_mut(uid, std::move(e));
        expect(p != nullptr, true, "put_mut returns non-null mutable pointer");
        if (p) {
            p->compiled_valid = true;
            p->compiled_tag   = (int) uid * 10;
        }
    }

    // Sequential cyclic traversal across 4 splits (exercises (last_hit_idx_ + 1) % n).
    bool seq_ok = true;
    for (int round = 0; round < 5; ++round) {
        for (uint64_t uid = 100; uid < 104; ++uid) {
            compiled_entry * p = cache.get_mut(uid);
            if (!p || !p->compiled_valid || p->compiled_tag != (int) uid * 10) {
                seq_ok = false;
            }
        }
    }
    expect(seq_ok, true, "sequential cyclic get_mut preserves compiled state");

    // Repeated same-uid lookup (exercises last_hit_idx_ self-check).
    compiled_entry * same = cache.get_mut(103);
    expect(same != nullptr && same->compiled_tag == 1030, true, "repeat get_mut(103) hits");

    // Evict LRU entry (uid=100) while cursor sits at 103; verify remaining entries still resolve.
    compiled_entry ev;
    ev.nodes = { 200 };
    compiled_entry * p200 = cache.put_mut(200, std::move(ev));
    expect(p200 != nullptr, true, "put_mut(200) inserts and evicts LRU");
    expect(cache.get_mut(100) == nullptr, true, "evicted uid=100 misses");
    expect(cache.get_mut(101) != nullptr, true, "uid=101 still hits after eviction");
    expect(cache.get_mut(102) != nullptr, true, "uid=102 still hits after eviction");
    expect(cache.get_mut(103) != nullptr, true, "uid=103 still hits after eviction");
    expect(cache.get_mut(200) != nullptr, true, "uid=200 hits");

    cache.clear();
    expect(cache.empty(), true, "clear resets sequential cursor and entries");
    expect(cache.get_mut(200) == nullptr, true, "get_mut misses after clear");
}

// 13. Zero-allocation ggml_hexagon_seq_flag_ring<256> unit tests.
static void test_seq_flag_ring() {
    std::printf("\n[13] ggml_hexagon_seq_flag_ring<256>\n");
    ggml_hexagon_seq_flag_ring<16> ring;
    expect(ring.empty(), true, "ring starts empty");
    expect_size(ring.size(), 0, "ring starts size 0");
    expect(ring.get_nonzero(0), false, "seq=0 always returns false");
    expect(ring.get_nonzero(1), false, "missing seq returns false");

    // seq=0 set/erase are no-ops.
    ring.set(0, 1);
    expect(ring.empty(), true, "set(0, 1) is ignored");
    ring.erase(0);
    expect(ring.empty(), true, "erase(0) is ignored");

    // Normal in-flight window (depth 8 across 1000 sequential batches).
    bool window_ok = true;
    for (uint64_t seq = 1; seq <= 1000; ++seq) {
        const uint8_t flag = (uint8_t) (seq % 3 == 0 ? 1 : 0);
        ring.set(seq, flag);
        if (seq > 8) {
            const uint64_t done = seq - 8;
            const bool want = (done % 3 == 0);
            if (ring.get_nonzero(done) != want) {
                window_ok = false;
            }
            ring.erase(done);
        }
    }
    expect(window_ok, true, "1000-seq sliding window matches exact flag values");
    expect_size(ring.size(), 8, "8 in-flight entries remain");

    for (uint64_t seq = 993; seq <= 1000; ++seq) {
        ring.erase(seq);
    }
    expect(ring.empty(), true, "ring empty after draining remaining 8 entries");

    // Overwrite collision safety: if seq+16 overwrites seq, querying old seq returns false.
    ring.set(5, 1);
    expect(ring.get_nonzero(5), true, "seq=5 reads true before overwrite");
    ring.set(21, 1); // 21 & 15 == 5 & 15
    expect(ring.get_nonzero(5), false, "overwritten seq=5 conservatively returns false");
    expect(ring.get_nonzero(21), true, "newer seq=21 reads true");
    expect_size(ring.size(), 1, "overwrite does not double-count live_count");

    ring.erase(5); // stale erase must not wipe seq=21
    expect(ring.get_nonzero(21), true, "stale erase(5) leaves seq=21 intact");
    ring.clear();
    expect(ring.empty(), true, "clear empties ring");
    expect(ring.get_nonzero(21), false, "seq=21 returns false after clear");
}

// 14. Stage-2 MoE compiled-batch slice-resume replay & HTP_STATUS_MOE_MISS invariants.
static void test_stage2_compiled_replay() {
    std::printf("\n[14] Stage-2 MoE compiled-batch slice-resume replay & safety invariants\n");

    struct mock_op_desc {
        uint32_t opcode = 0;
        int32_t  params[4] = {};
    };
    struct mock_compiled_batch {
        std::vector<mock_op_desc> h_ops;
    };
    struct mock_tensor {
        int layer = 0;
    };

    constexpr uint32_t kOpOther   = 10;
    constexpr uint32_t kOpMoeMap  = 89; // HTP_OP_MOE_MAP_SLOTS

    auto pack_miss = [](uint32_t rel_op, uint32_t node_idx) -> uint32_t {
        return ((rel_op & 0xFFFFu) << 16) | (node_idx & 0xFFFFu);
    };

    mock_tensor t_l0{ 0 }, t_l1{ 1 }, t_l2{ 2 };
    std::vector<ggml_hexagon_moe_slot_map_ref<const mock_tensor *>> refs = {
        { 3,  &t_l0 },
        { 10, &t_l1 },
        { 20, &t_l2 },
    };

    // Batch 0: ops [0..5], with MOE_MAP at op 1 (node 3) and op 4 (node 10).
    // Batch 1: ops [0..2], with MOE_MAP at op 2 (last op of batch!, node 20).
    mock_compiled_batch b0{{
        { kOpOther,  { 0, 0, 0, 0 } },
        { kOpMoeMap, { 0, 3, 160, 8 } },
        { kOpOther,  { 0, 0, 0, 0 } },
        { kOpOther,  { 0, 0, 0, 0 } },
        { kOpMoeMap, { 1, 10, 160, 8 } },
        { kOpOther,  { 0, 0, 0, 0 } },
    }};
    mock_compiled_batch b1{{
        { kOpOther,  { 0, 0, 0, 0 } },
        { kOpOther,  { 0, 0, 0, 0 } },
        { kOpMoeMap, { 2, 20, 160, 8 } },
    }};
    std::vector<mock_compiled_batch> batches = { b0, b1 };

    // 14a. Zero-miss fast replay: 1 flush_peers + 1 slice submit per batch.
    {
        int flush_peers_calls = 0;
        std::vector<std::pair<size_t, uint32_t>> submits;
        int on_miss_calls = 0;

        auto st = ggml_hexagon_stage2_replay_batches(
                batches, 25, refs, kOpMoeMap,
                [&]() { ++flush_peers_calls; },
                [&](const mock_compiled_batch & cb, uint32_t slice_start,
                    bool & miss_pending, uint32_t & miss_packed, bool & backend_error) {
                    (void) miss_pending; (void) miss_packed; (void) backend_error;
                    const size_t bi = (&cb == &batches[0]) ? 0u : 1u;
                    submits.push_back({ bi, slice_start });
                },
                [&](const mock_tensor *, uint32_t, bool &) {
                    ++on_miss_calls;
                    return true;
                });

        expect(st == ggml_hexagon_stage2_replay_status::OK, true, "0-miss replay returns OK");
        expect_size((size_t) flush_peers_calls, 2, "0-miss calls flush_peers once per batch");
        expect_size(submits.size(), 2, "0-miss submits 2 compiled batches");
        expect(submits[0].first == 0 && submits[0].second == 0, true, "batch 0 starts at slice 0");
        expect(submits[1].first == 1 && submits[1].second == 0, true, "batch 1 starts at slice 0");
        expect_size((size_t) on_miss_calls, 0, "0-miss invokes on_miss 0 times");
    }

    // 14b. Multi-miss within same batch + miss on very last op of batch 1.
    {
        std::vector<std::pair<size_t, uint32_t>> submits;
        std::vector<int> missed_layers;

        auto st = ggml_hexagon_stage2_replay_batches(
                batches, 25, refs, kOpMoeMap,
                []() {},
                [&](const mock_compiled_batch & cb, uint32_t slice_start,
                    bool & miss_pending, uint32_t & miss_packed, bool & backend_error) {
                    (void) backend_error;
                    const size_t bi = (&cb == &batches[0]) ? 0u : 1u;
                    submits.push_back({ bi, slice_start });
                    if (bi == 0 && slice_start == 0) {
                        // Miss at abs_op=1 (rel_op=1), node_idx=3 (layer 0)
                        miss_pending = true;
                        miss_packed  = pack_miss(1, 3);
                    } else if (bi == 0 && slice_start == 2) {
                        // Second miss in SAME batch: abs_op=4 -> rel_op=4-2=2, node_idx=10 (layer 1)
                        miss_pending = true;
                        miss_packed  = pack_miss(2, 10);
                    } else if (bi == 1 && slice_start == 0) {
                        // Miss on VERY LAST op of batch 1: abs_op=2 (rel_op=2), node_idx=20 (layer 2)
                        miss_pending = true;
                        miss_packed  = pack_miss(2, 20);
                    }
                },
                [&](const mock_tensor * t, uint32_t node_idx, bool & gen_changed) {
                    (void) node_idx;
                    gen_changed = false;
                    missed_layers.push_back(t->layer);
                    return true;
                });

        expect(st == ggml_hexagon_stage2_replay_status::OK, true, "multi-miss + tail-miss replay returns OK");
        expect_size(missed_layers.size(), 3, "all 3 misses handled");
        expect(missed_layers[0] == 0 && missed_layers[1] == 1 && missed_layers[2] == 2, true,
               "missed layers handled in exact order 0,1,2");
        // Batch 0: slice 0 -> miss@1 -> slice 2 -> miss@4 -> slice 5 (ok)
        // Batch 1: slice 0 -> miss@2 (last op -> slice_start=3 == n_ops -> done, NO empty submit!)
        expect_size(submits.size(), 4, "4 total slice submits (no empty submit after tail miss)");
        expect(submits[0].first == 0 && submits[0].second == 0, true, "submit 0: batch 0 slice 0");
        expect(submits[1].first == 0 && submits[1].second == 2, true, "submit 1: batch 0 slice 2");
        expect(submits[2].first == 0 && submits[2].second == 5, true, "submit 2: batch 0 slice 5");
        expect(submits[3].first == 1 && submits[3].second == 0, true, "submit 3: batch 1 slice 0");
    }

    // 14c. Invalid miss payload (wrong opcode / mismatched params[1] / out-of-range rel_op) fails closed.
    {
        ggml_hexagon_stage2_replay_diag diag{};
        auto st = ggml_hexagon_stage2_replay_batches(
                batches, 25, refs, kOpMoeMap,
                []() {},
                [&](const mock_compiled_batch &, uint32_t, bool & miss_pending, uint32_t & miss_packed, bool &) {
                    miss_pending = true;
                    miss_packed  = pack_miss(0, 3); // op 0 is kOpOther, NOT kOpMoeMap!
                },
                [](const mock_tensor *, uint32_t, bool &) { return true; },
                &diag);
        expect(st == ggml_hexagon_stage2_replay_status::INVALID_MISS_PAYLOAD, true,
               "non-MOE_MAP_SLOTS miss opcode fails closed");

        st = ggml_hexagon_stage2_replay_batches(
                batches, 25, refs, kOpMoeMap,
                []() {},
                [&](const mock_compiled_batch &, uint32_t, bool & miss_pending, uint32_t & miss_packed, bool &) {
                    miss_pending = true;
                    miss_packed  = pack_miss(1, 10); // op 1 has params[1]==3, not 10
                },
                [](const mock_tensor *, uint32_t, bool &) { return true; },
                &diag);
        expect(st == ggml_hexagon_stage2_replay_status::INVALID_MISS_PAYLOAD, true,
               "mismatched miss node_idx fails closed");
    }

    // 14d. Mid-graph slab_gen / buf_gen mutation inside on_miss fails closed immediately.
    {
        int submit_count = 0;
        auto st = ggml_hexagon_stage2_replay_batches(
                batches, 25, refs, kOpMoeMap,
                []() {},
                [&](const mock_compiled_batch &, uint32_t, bool & miss_pending, uint32_t & miss_packed, bool &) {
                    ++submit_count;
                    miss_pending = true;
                    miss_packed  = pack_miss(1, 3);
                },
                [](const mock_tensor *, uint32_t, bool & gen_changed) {
                    gen_changed = true;
                    return true;
                });
        expect(st == ggml_hexagon_stage2_replay_status::GEN_CHANGED_MID_GRAPH, true,
               "mid-graph slab/buf gen mutation fails closed");
        expect_size((size_t) submit_count, 1, "does not submit stale compiled slice after gen change");
    }

    // 14e. on_miss returning false fails closed.
    {
        auto st = ggml_hexagon_stage2_replay_batches(
                batches, 25, refs, kOpMoeMap,
                []() {},
                [&](const mock_compiled_batch &, uint32_t, bool & miss_pending, uint32_t & miss_packed, bool &) {
                    miss_pending = true;
                    miss_packed  = pack_miss(1, 3);
                },
                [](const mock_tensor *, uint32_t, bool &) { return false; });
        expect(st == ggml_hexagon_stage2_replay_status::ON_MISS_FAILED, true,
               "on_miss failure fails closed");
    }

    // 14f. Paged DMA64 mid-graph slab/buf gen change recovery & rebuild validation.
    {
        // Simulate a 25-node graph where node 3 (t_l0), node 10 (t_l1), node 20 (t_l2)
        // are HTP_OP_MOE_MAP_SLOTS, and compiled replay hits GEN_CHANGED_MID_GRAPH at node 3.
        ggml_hexagon_stage2_replay_diag diag{};
        auto st = ggml_hexagon_stage2_replay_batches(
                batches, 25, refs, kOpMoeMap,
                []() {},
                [&](const mock_compiled_batch &, uint32_t, bool & miss_pending, uint32_t & miss_packed, bool &) {
                    miss_pending = true;
                    miss_packed  = pack_miss(1, 3);
                },
                [](const mock_tensor *, uint32_t, bool & gen_changed) {
                    gen_changed = true;
                    return true;
                },
                &diag);
        expect(st == ggml_hexagon_stage2_replay_status::GEN_CHANGED_MID_GRAPH, true,
               "compiled replay reports GEN_CHANGED_MID_GRAPH");
        expect_size((size_t) diag.miss_node_idx, 3, "diag records exact missed node_idx=3");

        const mock_tensor * miss_t = ggml_hexagon_find_moe_slot_map_ref(refs, diag.miss_node_idx);
        expect(miss_t == &t_l0, true, "captured miss_tensor before cache clear matches t_l0");

        std::vector<uint32_t>            rebuilt_opcodes(25, kOpOther);
        std::vector<const mock_tensor *> rebuilt_tensors(25, nullptr);
        rebuilt_opcodes[3]  = kOpMoeMap; rebuilt_tensors[3]  = &t_l0;
        rebuilt_opcodes[10] = kOpMoeMap; rebuilt_tensors[10] = &t_l1;
        rebuilt_opcodes[20] = kOpMoeMap; rebuilt_tensors[20] = &t_l2;

        size_t resume_cursor = 0;
        bool ok = ggml_hexagon_stage2_validate_rebuild_resume(
                diag.miss_node_idx, miss_t, rebuilt_opcodes.size(),
                [&](uint32_t i) { return rebuilt_opcodes[i]; },
                [&](uint32_t i) { return rebuilt_tensors[i]; },
                kOpMoeMap, resume_cursor);
        expect(ok, true, "valid rebuild after gen change passes validation");
        expect_size(resume_cursor, 4, "resume cursor strictly advances to miss_node_idx + 1 (4)");

        // Second mid-graph gen change at node 20 (last MOE_MAP node) advances to 21.
        ok = ggml_hexagon_stage2_validate_rebuild_resume(
                20u, &t_l2, rebuilt_opcodes.size(),
                [&](uint32_t i) { return rebuilt_opcodes[i]; },
                [&](uint32_t i) { return rebuilt_tensors[i]; },
                kOpMoeMap, resume_cursor);
        expect(ok && resume_cursor == 21u, true, "second gen change advances cursor to 21");

        // Tail-node miss (miss_node_idx == node_count - 1) advances to node_count (clean completion).
        rebuilt_opcodes[24] = kOpMoeMap; rebuilt_tensors[24] = &t_l2;
        ok = ggml_hexagon_stage2_validate_rebuild_resume(
                24u, &t_l2, rebuilt_opcodes.size(),
                [&](uint32_t i) { return rebuilt_opcodes[i]; },
                [&](uint32_t i) { return rebuilt_tensors[i]; },
                kOpMoeMap, resume_cursor);
        expect(ok && resume_cursor == 25u, true, "tail-node gen change advances cursor to node_count");

        // Fail-closed negative cases:
        expect(!ggml_hexagon_stage2_validate_rebuild_resume(
                3u, static_cast<const mock_tensor *>(nullptr), rebuilt_opcodes.size(),
                [&](uint32_t i) { return rebuilt_opcodes[i]; },
                [&](uint32_t i) { return rebuilt_tensors[i]; },
                kOpMoeMap, resume_cursor),
               true, "null expected_miss_tensor fails closed");
        expect(!ggml_hexagon_stage2_validate_rebuild_resume(
                25u, &t_l0, rebuilt_opcodes.size(),
                [&](uint32_t i) { return rebuilt_opcodes[i]; },
                [&](uint32_t i) { return rebuilt_tensors[i]; },
                kOpMoeMap, resume_cursor),
               true, "out-of-range miss_node_idx fails closed");
        expect(!ggml_hexagon_stage2_validate_rebuild_resume(
                4u, &t_l0, rebuilt_opcodes.size(),
                [&](uint32_t i) { return rebuilt_opcodes[i]; },
                [&](uint32_t i) { return rebuilt_tensors[i]; },
                kOpMoeMap, resume_cursor),
               true, "wrong opcode at miss_node_idx fails closed");
        expect(!ggml_hexagon_stage2_validate_rebuild_resume(
                3u, &t_l1, rebuilt_opcodes.size(),
                [&](uint32_t i) { return rebuilt_opcodes[i]; },
                [&](uint32_t i) { return rebuilt_tensors[i]; },
                kOpMoeMap, resume_cursor),
               true, "mismatched tensor pointer at miss_node_idx fails closed");
    }
}

static void test_stage2_suffix_compaction() {
    std::printf("\n--- test 15: Stage-2 compiled suffix slice compaction ---\n");

    struct mock_buf {
        int      fd   = 0;
        uint64_t base = 0;
    };
    struct mock_tens {
        uint64_t data = 0;
        uint16_t bi   = 0;
        uint16_t ti   = 0;
    };
    struct mock_op {
        uint32_t opcode    = 0;
        int32_t  params[4] = {};
        uint16_t src[4]    = { 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu };
        uint16_t dst[2]    = { 0xFFFFu, 0xFFFFu };
    };
    struct mock_batch {
        std::vector<mock_buf>  h_bufs;
        std::vector<mock_tens> h_tens;
        std::vector<mock_op>   h_ops;
    };
    struct mock_slice {
        uint32_t               start_op = 0;
        std::vector<mock_buf>  h_bufs;
        std::vector<mock_tens> h_tens;
        std::vector<mock_op>   h_ops;
    };

    // Build a 3-layer batch with 6 buffers and 9 tensors:
    //   Layer 0 (ops 0,1): bufs {0, 1}, tens {0, 1, 2}
    //   Layer 1 (ops 2,3): bufs {0, 2, 3}, tens {0, 3, 4, 5}  (op 2 = MOE_MAP_SLOTS, op 3 = MUL_MAT_ID)
    //   Layer 2 (ops 4,5): bufs {0, 4, 5}, tens {0, 6, 7, 8}  (buf 0 is shared compute buffer)
    mock_batch cb;
    for (int i = 0; i < 6; ++i) {
        cb.h_bufs.push_back({ 100 + i, (uint64_t) (0x1000 * (i + 1)) });
    }
    cb.h_tens = {
        { 0x00, 0, 0 }, // shared compute
        { 0x10, 1, 1 }, { 0x20, 1, 2 }, // layer 0 only
        { 0x30, 2, 3 }, { 0x40, 3, 4 }, { 0x50, 0, 5 }, // layer 1
        { 0x60, 4, 6 }, { 0x70, 5, 7 }, { 0x80, 0, 8 }, // layer 2
    };
    cb.h_ops = {
        { 4,  { 0, 1, 0, 0 },  { 1, 0, 0xFFFFu, 0xFFFFu }, { 2, 0xFFFFu } },
        { 89, { 0, 2, 64, 8 }, { 2, 0, 0xFFFFu, 0xFFFFu }, { 0, 0xFFFFu } },
        { 89, { 1, 5, 64, 8 }, { 3, 0, 0xFFFFu, 0xFFFFu }, { 5, 0xFFFFu } },
        { 84, { 1, 6, 77, 8 }, { 4, 0, 5, 0xFFFFu },       { 0, 0xFFFFu } },
        { 89, { 2, 9, 64, 8 }, { 6, 0, 0xFFFFu, 0xFFFFu }, { 8, 0xFFFFu } },
        { 84, { 2, 10, 99, 8 },{ 7, 0, 8, 0xFFFFu },       { 0, 0xFFFFu } },
    };

    // 15a. Resume at start_op=3 (after miss at op 2): drops layer 0 bufs {1} and op 2's buf {2}!
    {
        mock_slice sl;
        const bool ok = ggml_hexagon_compact_compiled_slice(cb, 3, sl);
        expect(ok, true, "suffix compaction at start_op=3 succeeds");
        expect_size(sl.h_ops.size(), 3, "3 remaining ops [3..5]");
        // Active tens: {0, 4, 5, 6, 7, 8} -> 6 tensors (dropped 1,2,3)
        expect_size(sl.h_tens.size(), 6, "compacted to 6 active tensors");
        // Active bufs: {0, 3, 4, 5} -> 4 buffers (dropped 1,2) in ascending fd order
        expect_size(sl.h_bufs.size(), 4, "compacted to 4 active buffers");
        expect(sl.h_bufs[0].fd == 100 && sl.h_bufs[1].fd == 103 &&
               sl.h_bufs[2].fd == 104 && sl.h_bufs[3].fd == 105,
               true, "compacted buffers preserve ascending order");
        // Verify every remapped op resolves to the exact original tensor data & buffer fd!
        for (size_t k = 0; k < sl.h_ops.size(); ++k) {
            const auto & orig_op = cb.h_ops[3 + k];
            const auto & new_op  = sl.h_ops[k];
            expect(new_op.opcode == orig_op.opcode && new_op.params[1] == orig_op.params[1] &&
                   new_op.params[2] == orig_op.params[2],
                   true, "op opcode & params preserved verbatim");
            for (int s = 0; s < 4; ++s) {
                if (orig_op.src[s] == 0xFFFFu) {
                    expect(new_op.src[s] == 0xFFFFu, true, "unused src stays 0xFFFF");
                } else {
                    const auto & ot = cb.h_tens[orig_op.src[s]];
                    const auto & nt = sl.h_tens[new_op.src[s]];
                    expect(nt.ti == new_op.src[s], true, "remapped tensor.ti matches index");
                    expect(nt.data == ot.data && sl.h_bufs[nt.bi].fd == cb.h_bufs[ot.bi].fd,
                           true, "remapped src resolves to identical data & buffer fd");
                }
            }
            for (int d = 0; d < 2; ++d) {
                if (orig_op.dst[d] == 0xFFFFu) {
                    expect(new_op.dst[d] == 0xFFFFu, true, "unused dst stays 0xFFFF");
                } else {
                    const auto & ot = cb.h_tens[orig_op.dst[d]];
                    const auto & nt = sl.h_tens[new_op.dst[d]];
                    expect(nt.ti == new_op.dst[d], true, "remapped dst tensor.ti matches index");
                    expect(nt.data == ot.data && sl.h_bufs[nt.bi].fd == cb.h_bufs[ot.bi].fd,
                           true, "remapped dst resolves to identical data & buffer fd");
                }
            }
        }
    }

    // 15b. Late-layer resume at start_op=5: drops to 1 op, 3 tensors, 2 buffers!
    {
        mock_slice sl;
        const bool ok = ggml_hexagon_compact_compiled_slice(cb, 5, sl);
        expect(ok, true, "suffix compaction at start_op=5 succeeds");
        expect_size(sl.h_ops.size(), 1, "1 remaining op [5]");
        expect_size(sl.h_tens.size(), 3, "3 active tensors {0,7,8}");
        expect_size(sl.h_bufs.size(), 2, "2 active buffers {0,5}");
        expect(sl.h_bufs[0].fd == 100 && sl.h_bufs[1].fd == 105, true, "late slice keeps only shared+L2 bufs");
    }

    // 15c. Fail-closed on start_op==0, start_op>=n_ops, or OOB tensor/buffer index.
    {
        mock_slice sl;
        expect(ggml_hexagon_compact_compiled_slice(cb, 0, sl), false, "start_op=0 rejected");
        expect(ggml_hexagon_compact_compiled_slice(cb, 6, sl), false, "start_op==n_ops rejected");

        mock_batch bad_ti = cb;
        bad_ti.h_ops[5].src[0] = 99;
        expect(ggml_hexagon_compact_compiled_slice(bad_ti, 5, sl), false, "OOB src tensor fails closed");

        mock_batch bad_bi = cb;
        bad_bi.h_tens[7].bi = 99;
        expect(ggml_hexagon_compact_compiled_slice(bad_bi, 5, sl), false, "OOB buffer index fails closed");
    }
}

int main() {
    test_capacity_one_legacy_parity();
    test_capacity_two_lru();
    test_default_45_split_speculative_pingpong();
    test_capacity_max();
    test_uid_zero_bypass();
    test_duplicate_update_and_move();
    test_clear_and_reuse();
    test_stats();
    test_node_budget_and_oversized();
    test_pointer_and_lifetime_invariants();
    test_normalization();
    test_sequential_o1_cursor_and_put_mut();
    test_seq_flag_ring();
    test_stage2_compiled_replay();
    test_stage2_suffix_compaction();

    if (g_failures != 0) {
        std::printf("\n%d FAILURE(S)\n", g_failures);
        return 1;
    }
    std::printf("\nall graph-cache tests passed (0 FAIL)\n");
    return 0;
}
