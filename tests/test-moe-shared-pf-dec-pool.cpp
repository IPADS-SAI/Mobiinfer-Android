#include "llama-moe-shared-pf-pool.h"
#include "llama-moe-slot-manager.h"
#include "minicpm47_memory.h"

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <set>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg, ...) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        ++g_fail; \
    } else { \
        ++g_pass; \
    } \
} while (0)

static constexpr int64_t kMiB   = 1024LL * 1024LL;
static constexpr int64_t kGiB   = 1024LL * kMiB;
static constexpr int64_t kDecMB = 1000000LL;

static void test_pool_plan_accounting() {
    // Qwen4 Q2_K: 40L, 256E, 252 MiB/layer -> 1,032,192 B/expert
    const int64_t q2_exp = 264241152LL / 256;
    const auto q2_1b = llama_moe::plan_shared_pf_pool(256, 160, 88, 44, 1, q2_exp, 40);
    CHECK(q2_1b.steady_delta_slots == 96, "Q2_K steady delta=%d", q2_1b.steady_delta_slots);
    CHECK(q2_1b.shrink_delta_slots == 168, "Q2_K shrink delta=%d", q2_1b.shrink_delta_slots);
    CHECK(q2_1b.steady_delta_chunks_per_bank == 3, "Q2_K delta chunks/bank=%d", q2_1b.steady_delta_chunks_per_bank);
    CHECK(q2_1b.stub_bytes == q2_exp, "Q2_K 1-bank stub=%lld", (long long) q2_1b.stub_bytes);
    CHECK(q2_1b.decode_ram_saved_bytes == 255LL * q2_exp,
          "Q2_K 1-bank decode RAM saved=%.2f MiB", q2_1b.decode_ram_saved_bytes / (double) kMiB);
    CHECK(q2_1b.peak_ram_saved_bytes > 100LL * kMiB,
          "Q2_K 1-bank peak RAM saved=%.2f MiB", q2_1b.peak_ram_saved_bytes / (double) kMiB);
    CHECK(q2_1b.extra_decode_slots_decode == 6,
          "Q2_K 1-bank decode-saved slots=%d", q2_1b.extra_decode_slots_decode);

    const auto q2_2b = llama_moe::plan_shared_pf_pool(256, 160, 88, 44, 2, q2_exp, 40);
    CHECK(q2_2b.decode_ram_saved_bytes == 510LL * q2_exp,
          "Q2_K 2-bank decode RAM saved=%.2f MiB", q2_2b.decode_ram_saved_bytes / (double) kMiB);
    CHECK(q2_2b.extra_decode_slots_decode == 12,
          "Q2_K 2-bank decode-saved slots=%d", q2_2b.extra_decode_slots_decode);

    // Qwen4 Q3_K: 40L, 256E, 384 MiB/layer -> 1,572,864 B/expert
    const int64_t q3_exp = 402653184LL / 256;
    const auto q3_1b = llama_moe::plan_shared_pf_pool(256, 100, 56, 28, 1, q3_exp, 40);
    CHECK(q3_1b.steady_delta_slots == 156, "Q3_K steady delta=%d", q3_1b.steady_delta_slots);
    CHECK(q3_1b.steady_delta_chunks_per_bank == 6, "Q3_K delta chunks/bank=%d", q3_1b.steady_delta_chunks_per_bank);
    CHECK(q3_1b.decode_ram_saved_bytes == 255LL * q3_exp,
          "Q3_K 1-bank decode RAM saved=%.2f MiB", q3_1b.decode_ram_saved_bytes / (double) kMiB);
    CHECK(q3_1b.extra_decode_slots_decode == 6,
          "Q3_K 1-bank decode-saved slots=%d", q3_1b.extra_decode_slots_decode);

    const auto q3_2b = llama_moe::plan_shared_pf_pool(256, 100, 56, 28, 2, q3_exp, 40);
    CHECK(q3_2b.extra_decode_slots_decode == 12,
          "Q3_K 2-bank decode-saved slots=%d", q3_2b.extra_decode_slots_decode);
}

static void test_zero_evict_router_and_multi_chunk_pp3072() {
    constexpr int32_t N = 256;
    constexpr int32_t W_cache = 160;

    std::vector<std::pair<int32_t, int32_t>> all_experts;
    all_experts.reserve(N);
    for (int32_t e = 0; e < N; ++e) {
        all_experts.emplace_back(e, e);
    }

    // Turn 1, Chunk 1 (cold start): 0 resident, 160 empty Decode slots.
    std::vector<int32_t> dec_resident(N, -1);
    std::vector<int32_t> free_slots;
    free_slots.reserve(W_cache);
    for (int32_t s = 0; s < W_cache; ++s) free_slots.push_back(s);

    const auto chunk1 = llama_moe::plan_shared_prefill_layer(
        all_experts, dec_resident, free_slots, 0, true);
    CHECK(chunk1.in_place_hits.empty(), "cold start in_place_hits=%zu", chunk1.in_place_hits.size());
    CHECK(chunk1.cold_dec_fills.size() == (size_t) W_cache,
          "cold start cold_dec_fills=%zu (expected %d)", chunk1.cold_dec_fills.size(), W_cache);
    CHECK(chunk1.delta_misses.size() == (size_t) (N - W_cache),
          "cold start delta_misses=%zu (expected %d)", chunk1.delta_misses.size(), N - W_cache);
    CHECK(chunk1.total_experts() == (size_t) N, "all 256 experts accounted for");
    CHECK(chunk1.next_delta_cursor == N - W_cache, "delta cursor=%d", chunk1.next_delta_cursor);

    // Apply cold fills into Decode resident map (simulating direct SSD->Decode write).
    for (const auto & cf : chunk1.cold_dec_fills) {
        dec_resident[(size_t) cf.expert] = cf.target_slot;
    }
    const std::vector<int32_t> snapshot_resident = dec_resident;

    // Chunks 2..12 of pp3072 (u256 x 12 = 3072 tokens): Decode cache full, 0 free slots.
    uint64_t total_zc_hits = 0;
    uint64_t total_delta   = 0;
    for (int chunk_idx = 2; chunk_idx <= 12; ++chunk_idx) {
        const auto plan = llama_moe::plan_shared_prefill_layer(
            all_experts, dec_resident, /*free_dec_slots=*/{}, 0, true);
        CHECK(plan.in_place_hits.size() == (size_t) W_cache,
              "chunk %d in_place_hits=%zu", chunk_idx, plan.in_place_hits.size());
        CHECK(plan.cold_dec_fills.empty(), "chunk %d cold_dec_fills=0", chunk_idx);
        CHECK(plan.delta_misses.size() == (size_t) (N - W_cache),
              "chunk %d delta_misses=%zu", chunk_idx, plan.delta_misses.size());
        // Verify zero-evict invariant: every resident expert keeps its exact slot!
        for (const auto & h : plan.in_place_hits) {
            CHECK(h.target_slot == snapshot_resident[(size_t) h.expert],
                  "resident expert %d kept slot %d", h.expert, h.target_slot);
        }
        total_zc_hits += plan.in_place_hits.size();
        total_delta   += plan.delta_misses.size();
    }
    // Across 40 layers on pp3072 (11 warm chunks + 1 cold warm):
    // 11 * 40 * 160 = 70,400 zero-copy hits (~70.9 GB? no: 70,400 * 1 MiB / 1024 = 68.75 GiB? wait:
    // 11 chunks * 160 experts/layer = 1760/layer -> * 40 layers = 70,400 experts -> ~69.3 GiB for 11 full-256 chunks,
    // or at ~120 hits/layer across 6 chunks = ~28.8 GB! Zero memcpy!)
    CHECK(total_zc_hits == 11ULL * (uint64_t) W_cache,
          "pp3072 per-layer zero-copy hits=%llu", (unsigned long long) total_zc_hits);
    CHECK(total_delta == 11ULL * (uint64_t) (N - W_cache),
          "pp3072 per-layer delta misses=%llu", (unsigned long long) total_delta);

    // Multi-wave split prefill (Wave 1 = 128 experts, Wave 2 = 128 experts on SAME layer):
    // delta_cursor must advance without colliding!
    std::vector<std::pair<int32_t, int32_t>> wave1(all_experts.begin(), all_experts.begin() + 128);
    std::vector<std::pair<int32_t, int32_t>> wave2(all_experts.begin() + 128, all_experts.end());
    const auto p1 = llama_moe::plan_shared_prefill_layer(wave1, dec_resident, {}, 0, true);
    const auto p2 = llama_moe::plan_shared_prefill_layer(wave2, dec_resident, {}, p1.next_delta_cursor, true);
    std::set<int32_t> delta_slots_used;
    for (const auto & d : p1.delta_misses) delta_slots_used.insert(d.target_slot);
    for (const auto & d : p2.delta_misses) delta_slots_used.insert(d.target_slot);
    CHECK(delta_slots_used.size() == p1.delta_misses.size() + p2.delta_misses.size(),
          "multi-wave delta slots disjoint: unique=%zu sum=%zu",
          delta_slots_used.size(), p1.delta_misses.size() + p2.delta_misses.size());
    CHECK(p2.next_delta_cursor == N - W_cache,
          "multi-wave final delta cursor=%d == %d", p2.next_delta_cursor, N - W_cache);

    // Shrunk Decode (pressure shrank W from 160 -> 88): 50 resident + 38 free.
    std::vector<int32_t> shrunk_res(N, -1);
    for (int32_t i = 0; i < 50; ++i) shrunk_res[(size_t) (i * 5)] = i;
    std::vector<int32_t> shrunk_free;
    for (int32_t s = 50; s < 88; ++s) shrunk_free.push_back(s);
    const auto ps = llama_moe::plan_shared_prefill_layer(all_experts, shrunk_res, shrunk_free, 0, true);
    CHECK(ps.in_place_hits.size() == 50, "shrunk in_place_hits=%zu", ps.in_place_hits.size());
    CHECK(ps.cold_dec_fills.size() == 38, "shrunk cold_dec_fills=%zu", ps.cold_dec_fills.size());
    CHECK(ps.delta_misses.size() == (size_t) (N - 88),
          "shrunk delta_misses=%zu == %d (pigeonhole bound)", ps.delta_misses.size(), N - 88);
}

static void test_slot_manager_acquire_free_no_evict() {
    std::mutex mu;
    constexpr int32_t N = 256;
    constexpr int32_t W = 176;
    constexpr int32_t C = 160;
    llama_moe::slot_manager mgr(mu, N, W, C, /*unified=*/false);

    // Unback chunks 2 and 3 (slots [88, 176)), leaving only base chunks [0, 88) backed!
    {
        std::lock_guard<std::mutex> lk(mu);
        mgr.set_slot_backed_range(88, 176, false);
    }
    CHECK(mgr.backed_slots() == 88, "backed_slots=%d", mgr.backed_slots());

    // Cold-fill 88 experts using acquire_free_no_evict: all 88 must succeed with victim == {}!
    {
        std::lock_guard<std::mutex> lk(mu);
        for (int32_t e = 0; e < 88; ++e) {
            const auto r = mgr.acquire_free_no_evict(e, {1, 0});
            CHECK(r.owner && r.request.slot >= 0 && r.request.slot < 88 && !r.victim,
                  "cold fill e=%d slot=%d", e, r.request.slot);
            CHECK(mgr.complete(r.request), "complete e=%d", e);
        }
        // Re-acquiring an already-resident expert must return outcome::reused (0 eviction).
        const auto reused = mgr.acquire_free_no_evict(42, {1, 0});
        CHECK(!reused.owner && reused.action == llama_moe::slot_manager::outcome::reused &&
              reused.request.slot >= 0,
              "reused resident expert 42");

        // Trying to cold-fill expert 88 when all 88 backed slots are full MUST fail with capacity (0 eviction!).
        const auto full = mgr.acquire_free_no_evict(88, {1, 0});
        CHECK(!full.owner && full.action == llama_moe::slot_manager::outcome::capacity && !full.victim,
              "zero-evict refuses to evict resident expert when backed slots full");

        // Verify ALL 88 original experts are still resident!
        for (int32_t e = 0; e < 88; ++e) {
            CHECK(mgr.resident_slot(e) >= 0, "expert %d still resident after full check", e);
        }
    }
}

static void test_delta_ledger_2bank_and_reclaim() {
    llama_moe::pf_delta_bank_ledger ledgers[2];
    std::vector<int32_t> mock_chunk_pool_free = { 10, 11, 12, 13 };
    int32_t temp_allocs = 0;

    // Simulate 40 layers of prefill with 96 delta misses/layer and chunk_slots=44 (3 chunks/bank = 6 total).
    for (int32_t layer = 0; layer < 40; ++layer) {
        const int bank = layer & 1;
        auto & L = ledgers[bank];
        L.begin_layer(layer);
        const int32_t need_chunks = llama_moe::pf_delta_bank_ledger::required_chunks_for_slot(95, 44);
        CHECK(need_chunks == 3, "need_chunks=%d", need_chunks);
        while ((int32_t) L.chunks.size() < need_chunks) {
            if (!mock_chunk_pool_free.empty()) {
                const int32_t idx = mock_chunk_pool_free.back();
                mock_chunk_pool_free.pop_back();
                L.chunks.push_back({ true, idx });
            } else {
                L.chunks.push_back({ false, temp_allocs++ });
            }
        }
        L.cursor = 96;
    }
    // Across all 40 layers, bank 0 reused its 3 chunks and bank 1 reused its 3 chunks:
    // 4 borrowed from chunk_pool_free + only 2 temp allocated!
    CHECK(mock_chunk_pool_free.empty(), "all 4 free pool chunks borrowed");
    CHECK(temp_allocs == 2, "only 2 temp delta chunks allocated across 40 layers (got %d)", temp_allocs);

    // Prefill -> Decode transition: return all borrowed chunks and free all temp chunks!
    int32_t temp_freed = 0;
    for (int b = 0; b < 2; ++b) {
        for (const auto & ref : ledgers[b].chunks) {
            if (ref.borrowed) mock_chunk_pool_free.push_back(ref.pool_idx);
            else ++temp_freed;
        }
        ledgers[b].reset_all();
    }
    CHECK(mock_chunk_pool_free.size() == 4, "all 4 borrowed pool chunks returned to Decode");
    CHECK(temp_freed == 2, "all 2 temp delta chunks freed on Decode");
    CHECK(ledgers[0].chunks.empty() && ledgers[1].chunks.empty(), "0 idle delta chunks during Decode");
}

static void test_memory_plan_shared_pf_dec_pool() {
    auto make_probe = [](int budget_mb, int64_t ram_gb, int64_t l0_bytes, bool is_qwen4, bool shared) {
        MoeMemoryProbe p{};
        p.budget_mb          = budget_mb;
        p.phys_ram_bytes     = ram_gb * kGiB;
        p.n_active_layers    = 40;
        p.n_expert           = 256;
        p.n_expert_used      = 8;
        p.layer0_bytes       = l0_bytes;
        p.total_expert_bytes = 40LL * l0_bytes;
        p.dense_bytes        = 13089000096LL;
        p.draft_bytes        = (l0_bytes < 300LL * kMiB) ? 233599104LL : 431124608LL;
        p.draft_n_max        = (l0_bytes < 300LL * kMiB) ? 5 : 3;
        p.is_qwen4           = is_qwen4;
        p.phase_reuse        = true;
        p.chunk_paging       = true;
        p.shared_pf_dec_pool = shared;
        return p;
    };

    // Qwen4 Q2_K 16G elastic: shared pool shrinks prefill bank from 252 MiB -> ~1 MiB stub + ~138 MiB delta
    // freeing Decode RAM and growing W strictly within 10.2 GB!
    {
        const auto base   = moe_plan_memory(make_probe(10200, 16, 264241152LL, true, false));
        const auto shared = moe_plan_memory(make_probe(10200, 16, 264241152LL, true, true));
        CHECK(shared.shared_pf_dec_pool, "shared flag set");
        CHECK(shared.total_slots > base.total_slots,
              "Qwen4 Q2_K 16G shared total=%d > base=%d", shared.total_slots, base.total_slots);
        CHECK(shared.estimated_bytes <= 10200LL * kDecMB,
              "Qwen4 Q2_K 16G shared peak=%.2f GB <= 10.2 GB", shared.estimated_bytes / 1e9);
        CHECK(shared.decode_estimated_bytes < shared.estimated_bytes,
              "Qwen4 Q2_K 16G decode=%.2f GB < peak=%.2f GB (delta released)",
              shared.decode_estimated_bytes / 1e9, shared.estimated_bytes / 1e9);
        CHECK(shared.prefill_delta_slots == 256 - shared.cache_slots,
              "Q2_K delta_slots=%d == 256 - %d", shared.prefill_delta_slots, shared.cache_slots);
        CHECK(shared.chunk.k == 4 && shared.chunk.base_chunks < shared.chunk.k,
              "Q2_K valid K=%d base=%d", shared.chunk.k, shared.chunk.base_chunks);
    }

    // Qwen4 Q3_K 16G elastic
    {
        const auto base   = moe_plan_memory(make_probe(10200, 16, 402653184LL, true, false));
        const auto shared = moe_plan_memory(make_probe(10200, 16, 402653184LL, true, true));
        CHECK(shared.total_slots > base.total_slots,
              "Qwen4 Q3_K 16G shared total=%d > base=%d", shared.total_slots, base.total_slots);
        CHECK(shared.estimated_bytes <= 10200LL * kDecMB,
              "Qwen4 Q3_K 16G shared peak=%.2f GB <= 10.2 GB", shared.estimated_bytes / 1e9);
        CHECK(shared.decode_estimated_bytes < shared.estimated_bytes,
              "Qwen4 Q3_K 16G decode=%.2f GB < peak=%.2f GB",
              shared.decode_estimated_bytes / 1e9, shared.estimated_bytes / 1e9);
    }

    // 12 GB & low-budget sweep: always valid, strictly within peak budget, never regresses slots!
    for (int b : { 5600, 6500, 7200, 8500, 10200, 12000 }) {
        for (int64_t l0 : { 264241152LL, 402653184LL }) {
            const auto base   = moe_plan_memory(make_probe(b, b >= 10000 ? 16 : 12, l0, true, false));
            const auto shared = moe_plan_memory(make_probe(b, b >= 10000 ? 16 : 12, l0, true, true));
            CHECK(shared.total_slots >= base.total_slots,
                  "budget=%d l0=%lld shared W=%d >= base W=%d",
                  b, (long long) l0, shared.total_slots, base.total_slots);
            CHECK(shared.estimated_bytes <= (int64_t) b * kDecMB,
                  "budget=%d l0=%lld shared peak=%.2f GB <= %.2f GB",
                  b, (long long) l0, shared.estimated_bytes / 1e9, b / 1e3);
            if (shared.chunk.k > 0) {
                CHECK(shared.chunk.base_chunks < shared.chunk.k &&
                      shared.chunk.total_slots == shared.total_slots,
                      "budget=%d valid chunk K=%d base=%d", b, shared.chunk.k, shared.chunk.base_chunks);
            }
        }
    }
}

int main() {
    test_pool_plan_accounting();
    test_zero_evict_router_and_multi_chunk_pp3072();
    test_slot_manager_acquire_free_no_evict();
    test_delta_ledger_2bank_and_reclaim();
    test_memory_plan_shared_pf_dec_pool();
    std::printf("test-moe-shared-pf-dec-pool: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
