// Host-only unit test for sdcpp's multi-slot Hexagon graph cache
// (ggml-hexagon-sd-graph-cache.h).

#include "ggml-hexagon-sd-config.h"
#include "ggml-hexagon-sd-graph-cache.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <vector>

#define CHECK(cond)                                                               \
    do {                                                                          \
        if (!(cond)) {                                                            \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__,         \
                         __LINE__, #cond);                                        \
            std::exit(1);                                                         \
        }                                                                         \
    } while (0)

using nodes_t = std::vector<int>;
using cache_t = ggml_hexagon_sd_graph_cache<nodes_t>;

static std::vector<uint8_t> make_sig(uint8_t tag, size_t len) {
    return std::vector<uint8_t>(len, tag);
}

static void test_krea2_30_segment_hits() {
    cache_t cache; // default 64 entries, 16384 nodes, 16 MiB sigs
    CHECK(cache.capacity() == GGML_HEXAGON_SD_GRAPH_CACHE_DEFAULT_ENTRIES);

    const uint64_t base = (1ULL << 63) | (1ULL << 20);
    // Step 1 cold fill: 30 segments (prelude + 28 blocks + final)
    for (size_t seg = 0; seg < 30; ++seg) {
        const uint64_t uid = base | (seg + 1);
        const auto sig = make_sig(static_cast<uint8_t>(seg + 1), 32768);
        CHECK(cache.lookup(uid, sig) == nullptr);
        const auto * stored = cache.store(uid, sig, nodes_t(77, static_cast<int>(seg)));
        CHECK(stored != nullptr && stored->size() == 77);
    }
    CHECK(cache.size() == 30);
    CHECK(cache.evictions() == 0);
    CHECK(cache.misses() == 30);
    CHECK(cache.hits() == 0);

    // Steps 2..8: all 30 segments must hit 100% with 0 evictions.
    for (int step = 2; step <= 8; ++step) {
        for (size_t seg = 0; seg < 30; ++seg) {
            const uint64_t uid = base | (seg + 1);
            const auto sig = make_sig(static_cast<uint8_t>(seg + 1), 32768);
            const auto * hit = cache.lookup(uid, sig);
            CHECK(hit != nullptr && hit->size() == 77 && (*hit)[0] == static_cast<int>(seg));
        }
    }
    CHECK(cache.hits() == 7 * 30);
    CHECK(cache.misses() == 30);
    CHECK(cache.evictions() == 0);
}

static void test_signature_mismatch_prevents_stale_replay() {
    cache_t cache(8);
    const uint64_t uid = (1ULL << 63) | 7;
    const auto sig_v1 = make_sig(0x11, 512);
    const auto sig_v2 = make_sig(0x22, 512);

    cache.store(uid, sig_v1, nodes_t{1, 2, 3});
    CHECK(cache.lookup(uid, sig_v1) != nullptr);
    // Weight eviction/reload changes data pointer -> signature differs -> miss!
    CHECK(cache.lookup(uid, sig_v2) == nullptr);
    // Re-storing replaces in place without growing entry count or leaking totals.
    cache.store(uid, sig_v2, nodes_t{4, 5});
    CHECK(cache.size() == 1);
    CHECK(cache.total_nodes() == 2);
    CHECK(cache.total_sig_bytes() == 512);
    const auto * hit = cache.lookup(uid, sig_v2);
    CHECK(hit != nullptr && hit->size() == 2 && (*hit)[0] == 4);
}

static void test_lru_and_memory_caps() {
    // Entry cap = 2
    {
        cache_t cache(2);
        cache.store(1, make_sig(1, 64), nodes_t{1});
        cache.store(2, make_sig(2, 64), nodes_t{2});
        CHECK(cache.lookup(1, make_sig(1, 64)) != nullptr); // 1 is MRU, 2 is LRU
        cache.store(3, make_sig(3, 64), nodes_t{3});        // evicts 2
        CHECK(cache.lookup(1, make_sig(1, 64)) != nullptr);
        CHECK(cache.lookup(2, make_sig(2, 64)) == nullptr);
        CHECK(cache.lookup(3, make_sig(3, 64)) != nullptr);
        CHECK(cache.evictions() == 1);
    }
    // Signature byte cap = 1024
    {
        cache_t cache(64, 16384, 1024);
        cache.store(1, make_sig(1, 600), nodes_t{1});
        cache.store(2, make_sig(2, 600), nodes_t{2}); // evicts 1
        CHECK(cache.size() == 1);
        CHECK(cache.total_sig_bytes() == 600);
        CHECK(cache.lookup(1, make_sig(1, 600)) == nullptr);
        CHECK(cache.lookup(2, make_sig(2, 600)) != nullptr);
        // Oversized single entry is skipped cleanly without corrupting cache
        CHECK(cache.store(3, make_sig(3, 2048), nodes_t{3}) == nullptr);
        CHECK(cache.size() == 1);
    }
    // uid=0 bypass & clear()
    {
        cache_t cache(4);
        CHECK(cache.store(0, make_sig(1, 32), nodes_t{1}) == nullptr);
        CHECK(cache.lookup(0, make_sig(1, 32)) == nullptr);
        cache.store(9, make_sig(9, 32), nodes_t{9, 10});
        cache.clear();
        CHECK(cache.size() == 0);
        CHECK(cache.total_nodes() == 0);
        CHECK(cache.total_sig_bytes() == 0);
        CHECK(cache.lookup(9, make_sig(9, 32)) == nullptr);
    }
}

static void test_signature_budget_small_oversized_small() {
    cache_t cache;
    std::vector<uint8_t> scratch;

    // Small graph: build and retain a normal signature-sized scratch buffer.
    CHECK(ggml_hexagon_sd_graph_cache_signature_eligible(128, 64));
    scratch.resize(40984, 0x11);
    CHECK(scratch.size() == 40984);
    CHECK(scratch.capacity() < GGML_HEXAGON_SD_GRAPH_CACHE_MAX_SIG_BYTES);

    // The maintainer regression shape is rejected before serialization. Simulate
    // the caller's full computed-node fallback and ensure no cache mutation occurs.
    const size_t oversized_nodes = 16384;
    const size_t oversized_leaves = 24000;
    CHECK(!ggml_hexagon_sd_graph_cache_signature_eligible(oversized_nodes, oversized_leaves));
    std::vector<int> fallback(oversized_nodes, 7);
    const size_t fallback_size = fallback.size();
    scratch.reserve(27ULL * 1024 * 1024);
    ggml_hexagon_sd_graph_cache_trim_signature_scratch(scratch);
    CHECK(scratch.empty());
    CHECK(scratch.capacity() <= GGML_HEXAGON_SD_GRAPH_CACHE_MAX_SIG_BYTES);
    CHECK(fallback.size() == fallback_size);
    CHECK(fallback.front() == 7 && fallback.back() == 7);

    // A later small graph can use the same session without inheriting the
    // oversized capacity, and its fallback candidates remain complete.
    CHECK(ggml_hexagon_sd_graph_cache_signature_eligible(64, 32));
    scratch.assign(40984, 0x22);
    std::vector<int> small_nodes(128);
    for (size_t i = 0; i < small_nodes.size(); ++i) {
        small_nodes[i] = static_cast<int>(i);
    }
    CHECK(cache.store(1, scratch, small_nodes) != nullptr);
    CHECK(scratch.size() == 40984);
    CHECK(small_nodes.empty());
    CHECK(cache.size() == 1);
    const auto * hit = cache.lookup(1, scratch);
    CHECK(hit != nullptr && hit->size() == 128);
}

static void test_rejection_fallback_executes_every_node_once() {
    auto verify_exec_once = [](const nodes_t * nodes_ptr, size_t expected_count) {
        CHECK(nodes_ptr != nullptr);
        CHECK(nodes_ptr->size() == expected_count);
        std::vector<int> exec_counts(expected_count, 0);
        for (int id : *nodes_ptr) {
            CHECK(id >= 0 && static_cast<size_t>(id) < expected_count);
            exec_counts[static_cast<size_t>(id)]++;
        }
        for (size_t i = 0; i < expected_count; ++i) {
            CHECK(exec_counts[i] == 1);
        }
    };

    cache_t cache; // default caps: 64 entries, 16384 nodes, 16 MiB signatures
    const uint64_t seed_uid = (1ULL << 63) | 1;
    CHECK(cache.store(seed_uid, make_sig(0x01, 256), nodes_t{10, 20, 30}) != nullptr);
    CHECK(cache.size() == 1);

    // 1. Rejection path A: node count > 16384 (default max_nodes_).
    // Verify BOTH std::move(computed_nodes) and lvalue-ref calls keep
    // computed_nodes intact and fallback executes every node exactly once.
    {
        const size_t over_nodes = GGML_HEXAGON_SD_GRAPH_CACHE_MAX_NODES + 1;
        nodes_t computed_nodes(over_nodes);
        for (size_t i = 0; i < over_nodes; ++i) {
            computed_nodes[i] = static_cast<int>(i);
        }
        const uint64_t uid = (1ULL << 63) | 100;
        const auto sig = make_sig(0xAA, 512);
        const nodes_t * stored = cache.store(uid, sig, std::move(computed_nodes));
        CHECK(stored == nullptr);
        CHECK(cache.size() == 1);
        CHECK(cache.total_nodes() == 3);
        const nodes_t * nodes_ptr = stored != nullptr ? stored : &computed_nodes;
        verify_exec_once(nodes_ptr, over_nodes);

        // Also check lvalue-ref store call keeps computed_nodes intact.
        const nodes_t * stored_lval = cache.store(uid, sig, computed_nodes);
        CHECK(stored_lval == nullptr);
        verify_exec_once(stored_lval != nullptr ? stored_lval : &computed_nodes, over_nodes);
    }

    // 2. Rejection path B: signature > 16 MiB (default max_sig_bytes_).
    {
        const size_t n_nodes = 256;
        nodes_t computed_nodes(n_nodes);
        for (size_t i = 0; i < n_nodes; ++i) {
            computed_nodes[i] = static_cast<int>(i);
        }
        const uint64_t uid = (1ULL << 63) | 101;
        const auto big_sig = make_sig(0xBB, GGML_HEXAGON_SD_GRAPH_CACHE_MAX_SIG_BYTES + 1);
        const nodes_t * stored = cache.store(uid, big_sig, std::move(computed_nodes));
        CHECK(stored == nullptr);
        CHECK(cache.size() == 1);
        CHECK(cache.total_nodes() == 3);
        const nodes_t * nodes_ptr = stored != nullptr ? stored : &computed_nodes;
        verify_exec_once(nodes_ptr, n_nodes);

        const nodes_t * stored_lval = cache.store(uid, big_sig, computed_nodes);
        CHECK(stored_lval == nullptr);
        verify_exec_once(stored_lval != nullptr ? stored_lval : &computed_nodes, n_nodes);
    }

    // 3. Rejection path C: uid == 0 with std::move(computed_nodes).
    {
        const size_t n_nodes = 64;
        nodes_t computed_nodes(n_nodes);
        for (size_t i = 0; i < n_nodes; ++i) {
            computed_nodes[i] = static_cast<int>(i);
        }
        const auto sig = make_sig(0xCC, 128);
        const nodes_t * stored = cache.store(0, sig, std::move(computed_nodes));
        CHECK(stored == nullptr);
        verify_exec_once(stored != nullptr ? stored : &computed_nodes, n_nodes);
    }

    // 4. Accepted insertion via the same fallback pattern executes every node once.
    {
        const size_t n_nodes = 128;
        nodes_t computed_nodes(n_nodes);
        for (size_t i = 0; i < n_nodes; ++i) {
            computed_nodes[i] = static_cast<int>(i);
        }
        const uint64_t uid = (1ULL << 63) | 102;
        const auto sig = make_sig(0xDD, 512);
        const nodes_t * stored = cache.store(uid, sig, std::move(computed_nodes));
        CHECK(stored != nullptr);
        CHECK(cache.size() == 2);
        verify_exec_once(stored != nullptr ? stored : &computed_nodes, n_nodes);
    }
}

static void test_resolved_config_default_drives_30_segment_hits() {
    auto lookup_from = [](const std::unordered_map<std::string, std::string> & env) {
        return [env](const char * name) -> const char * {
            const auto it = env.find(name);
            return it == env.end() ? nullptr : it->second.c_str();
        };
    };

    const ggml_hexagon_sd_runtime_overrides none;
    // Default resolved config (with legacy GGML_HEXAGON_GRAPH_CACHE_ENTRIES ignored)
    // must keep 64 entries so a 30-segment x 8-step Krea 2 diffusion loop hits 100%
    // after step 1 (210 hits, 30 misses, 0 evictions).
    const auto cfg_def = ggml_hexagon_sd_resolve_config(81, none, lookup_from({
        { "GGML_HEXAGON_GRAPH_CACHE_ENTRIES", "16" },
    }));
    CHECK(cfg_def.graph_cache_entries == GGML_HEXAGON_SD_GRAPH_CACHE_DEFAULT_ENTRIES);
    CHECK(cfg_def.graph_cache_entries == 64u);
    CHECK(cfg_def.warnings.empty());
    CHECK(cfg_def.ignored_legacy_envs.size() == 1u);

    cache_t cache(cfg_def.graph_cache_entries);
    CHECK(cache.capacity() == 64u);
    const uint64_t base = (1ULL << 63) | (1ULL << 24);
    for (int step = 1; step <= 8; ++step) {
        for (size_t seg = 0; seg < 30; ++seg) {
            const uint64_t uid = base | (seg + 1);
            const auto sig = make_sig(static_cast<uint8_t>(seg + 1), 16384);
            const auto * hit = cache.lookup(uid, sig);
            if (step == 1) {
                CHECK(hit == nullptr);
                CHECK(cache.store(uid, sig, nodes_t(64, static_cast<int>(seg))) != nullptr);
            } else {
                CHECK(hit != nullptr && hit->size() == 64 && (*hit)[0] == static_cast<int>(seg));
            }
        }
    }
    CHECK(cache.hits() == 210u);
    CHECK(cache.misses() == 30u);
    CHECK(cache.evictions() == 0u);

    // Explicit max boundary 128 must succeed without warning; 129 must warn and fall back to 64.
    const auto cfg_128 = ggml_hexagon_sd_resolve_config(81, none, lookup_from({
        { "SD_HEXAGON_GRAPH_CACHE_ENTRIES", "128" },
    }));
    CHECK(cfg_128.graph_cache_entries == 128u);
    CHECK(cfg_128.warnings.empty());

    const auto cfg_129 = ggml_hexagon_sd_resolve_config(81, none, lookup_from({
        { "SD_HEXAGON_GRAPH_CACHE_ENTRIES", "129" },
    }));
    CHECK(cfg_129.graph_cache_entries == 64u);
    CHECK(cfg_129.warnings.size() == 1u);
}

int main() {
    test_krea2_30_segment_hits();
    test_resolved_config_default_drives_30_segment_hits();
    test_signature_mismatch_prevents_stale_replay();
    test_lru_and_memory_caps();
    test_signature_budget_small_oversized_small();
    test_rejection_fallback_executes_every_node_once();
    std::printf("test_sd_graph_cache: ALL PASS\n");
    return 0;
}
