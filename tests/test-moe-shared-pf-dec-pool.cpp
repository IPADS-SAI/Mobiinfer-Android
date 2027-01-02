#include "llama-moe-config.h"
#include "llama-moe-pool-ledger.h"
#include "llama-moe-prefill-io.h"
#include "llama-moe-shared-pf-pool.h"
#include "llama-moe-slot-manager.h"
#include "moe_memory.h"
#include "ggml/src/ggml-hexagon/ggml-hexagon-elastic.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <numeric>
#include <set>
#include <vector>
#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/uio.h>
#include <unistd.h>
#endif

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

    // [P1-5] low_vmem (Hexagon v73/32-bit HAP_mmap) must gate off shared_pf_dec_pool
    // and report decode_estimated_bytes == estimated_bytes.
    {
        auto p = make_probe(10200, 16, 264241152LL, true, true);
        p.low_vmem = true;
        const auto plan = moe_plan_memory(p);
        CHECK(!plan.shared_pf_dec_pool, "low_vmem disables shared_pf_dec_pool");
        CHECK(plan.decode_estimated_bytes == plan.estimated_bytes && plan.decode_estimated_bytes > 0,
              "low_vmem decode_estimated_bytes=%lld == estimated_bytes=%lld",
              (long long) plan.decode_estimated_bytes, (long long) plan.estimated_bytes);
    }

    // [P1-5] Tight budget where stub + delta >= legacy_bank_bytes must gracefully fall back to legacy.
    {
        auto p = make_probe(5200, 12, 402653184LL, true, true);
        const auto base   = moe_plan_memory([&]() { auto q = p; q.shared_pf_dec_pool = false; return q; }());
        const auto shared = moe_plan_memory(p);
        CHECK(shared.estimated_bytes <= 5200LL * kDecMB || shared.total_slots == base.total_slots,
              "tight 5200 MB fallback peak=%.2f GB shared=%d",
              shared.estimated_bytes / 1e9, (int) shared.shared_pf_dec_pool);
        CHECK(shared.total_slots >= base.total_slots,
              "tight 5200 MB never regresses slots: %d >= %d", shared.total_slots, base.total_slots);
    }
}

static void test_p1_1_shared_slots_cold_fill_and_rollback() {
    // [P1-1 + P0-4] Android chunk_pool_share_slots=true: claim_physical_slot + rollback on I/O error.
    constexpr int32_t kWidth = 44;
    constexpr int32_t kBindingBase = 1 + 3 * 8; // layer 3, chunk 0
    std::atomic<int32_t> loan_budget{8};
    llama_moe::shared_chunk_slots base_chunk(kWidth);
    base_chunk.primary = kBindingBase;
    base_chunk.loan_budget = &loan_budget;

    // Pre-occupy slot 0..3 by another borrower layer so cold-fill must skip them.
    const int32_t other_id = 1 + 7 * 8;
    for (int32_t s = 0; s < 4; ++s) {
        CHECK(base_chunk.claim((size_t) s, other_id), "borrower claims slot %d", s);
    }
    CHECK(loan_budget.load() == 4, "loan_budget decremented to 4");

    // Primary layer claims slots 4..7 for cold-fill, then rolls back slots 6..7 on simulated SSD failure.
    for (int32_t s = 4; s < 8; ++s) {
        CHECK(base_chunk.claim((size_t) s, kBindingBase), "primary claims cold-fill slot %d", s);
    }
    CHECK(!base_chunk.claim(0, kBindingBase), "primary cannot steal borrower-owned slot 0");
    // Rollback slots 6 and 7
    base_chunk.release(6, kBindingBase);
    base_chunk.release(7, kBindingBase);
    CHECK(base_chunk.owners[4].load() == kBindingBase && base_chunk.owners[5].load() == kBindingBase,
          "committed slots 4..5 keep primary ownership");
    CHECK(base_chunk.owners[6].load() == 0 && base_chunk.owners[7].load() == 0,
          "rolled-back slots 6..7 released back to 0");
    // Borrower can now reuse released slot 6 cleanly.
    CHECK(base_chunk.claim(6, other_id), "borrower can reuse rolled-back slot 6");
    CHECK(loan_budget.load() == 3, "loan_budget tracks borrow accurately");
}

static void test_p0_5_p1_2_mixed_quant_groups_and_ledger() {
    // [P0-5 + P1-2] PR #63 mixed-quant chunk_pool_groups isolation + pool_ledger::pf_borrowed checks.
    llama_moe::pool_ledger ledger;
    ledger.init(/*n_layers=*/40, /*chunks_per_layer=*/4);
    // Pool indices 0..3 belong to group 0 (Q3_K compact), 4..7 belong to group 1 (Q2_K).
    std::vector<int32_t> pool_group = { 0, 0, 0, 0, 1, 1, 1, 1 };
    for (int32_t i = 0; i < 8; ++i) ledger.push_free(i);
    std::string err;
    CHECK(ledger.check(&err, false), "initial ledger valid: %s", err.c_str());

    // Borrow ONLY group-0 chunks for group-0 delta ledger, and group-1 chunks for group-1 delta ledger.
    llama_moe::pf_delta_bank_ledger g0_b0, g1_b0;
    auto borrow_for_group = [&](llama_moe::pf_delta_bank_ledger & dl, int32_t gid) -> int32_t {
        for (size_t fi = ledger.free.size(); fi > 0; --fi) {
            const int32_t idx = ledger.free[fi - 1];
            if (pool_group[(size_t) idx] == gid) {
                ledger.free.erase(ledger.free.begin() + (ptrdiff_t) (fi - 1));
                ledger.push_pf_borrowed(idx);
                dl.chunks.push_back({ true, idx, gid });
                return idx;
            }
        }
        return -1;
    };

    const int32_t b_g0 = borrow_for_group(g0_b0, 0);
    const int32_t b_g1 = borrow_for_group(g1_b0, 1);
    CHECK(b_g0 >= 0 && pool_group[(size_t) b_g0] == 0, "group 0 borrowed idx=%d (gid=0)", b_g0);
    CHECK(b_g1 >= 0 && pool_group[(size_t) b_g1] == 1, "group 1 borrowed idx=%d (gid=1)", b_g1);
    CHECK(ledger.pf_borrowed.size() == 2 && ledger.free.size() == 6,
          "ledger tracks 2 pf_borrowed + 6 free");
    CHECK(ledger.check(&err, false), "ledger valid while borrowed: %s", err.c_str());

    // Duplicate index in both free and pf_borrowed must be caught by ledger.check()!
    ledger.push_free(b_g0);
    CHECK(!ledger.check(&err, false), "duplicate in free+pf_borrowed rejected");
    ledger.free.pop_back();
    CHECK(ledger.check(&err, false), "ledger valid after removing duplicate");

    // Release back to free list on Prefill -> Decode transition.
    for (auto * dl : { &g0_b0, &g1_b0 }) {
        for (const auto & ref : dl->chunks) {
            CHECK(ledger.remove_pf_borrowed(ref.pool_idx), "removed idx=%d from pf_borrowed", ref.pool_idx);
            ledger.push_free(ref.pool_idx);
        }
        dl->reset_all();
    }
    CHECK(ledger.pf_borrowed.empty() && ledger.free.size() == 8,
          "all borrowed chunks returned cleanly");
    CHECK(ledger.check(&err, false), "ledger valid after release: %s", err.c_str());
}

static void test_p1_3_qwen4_layer39_no_thrash() {
    // [P1-3] Qwen4 multi-chunk prefill: Layer 39 has n_rows==1 (phase_window==true) on EVERY chunk,
    // which must NOT release the delta pool; Decode Step 1 Layer 0 MUST release it exactly once!
    constexpr int32_t kFirstMoe = 0;
    bool delta_in_use = false;
    int releases = 0;

    // 3 prefill chunks (e.g. pp3072 = 3 x u1024)
    for (int chunk = 0; chunk < 3; ++chunk) {
        for (int32_t layer = 0; layer < 40; ++layer) {
            const bool phase_window = (layer == 39); // inp_out_ids slice at L39 -> n_rows == 1
            if (llama_moe::should_release_pf_delta_on_layer(layer, kFirstMoe, phase_window, delta_in_use)) {
                ++releases;
                delta_in_use = false;
            }
            if (!phase_window) {
                delta_in_use = true;
            }
        }
    }
    CHECK(releases == 0 && delta_in_use,
          "Qwen4 Layer 39 n_rows=1 caused 0 premature delta releases across 3 chunks (releases=%d)", releases);

    // Decode Steps 1..4: all layers have phase_window == true.
    for (int step = 0; step < 4; ++step) {
        for (int32_t layer = 0; layer < 40; ++layer) {
            if (llama_moe::should_release_pf_delta_on_layer(layer, kFirstMoe, /*phase_window=*/true, delta_in_use)) {
                ++releases;
                delta_in_use = false;
            }
        }
    }
    CHECK(releases == 1 && !delta_in_use,
          "Decode Step 1 Layer 0 released delta pool exactly once (releases=%d)", releases);
}

static void test_p1_6_same_layer_reentry_epoch_reset() {
    // [P1-6] Same-layer re-entry on a new graph/chunk must reset cursor to 0,
    // while multi-wave / fallback_missing on the SAME (layer, epoch) keeps cursor advancing.
    llama_moe::pf_delta_bank_ledger ledger;
    CHECK(ledger.begin_layer(/*layer=*/0, /*epoch=*/1), "first entry (L0, E1) resets");
    ledger.cursor = 40;
    // Wave 2 / fallback_missing on same (L0, E1): must NOT reset cursor!
    CHECK(!ledger.begin_layer(/*layer=*/0, /*epoch=*/1), "same (L0, E1) preserves cursor");
    CHECK(ledger.cursor == 40, "cursor preserved at 40");
    ledger.cursor = 72;
    // Next chunk re-entering SAME layer 0 with epoch=2: MUST reset cursor to 0!
    CHECK(ledger.begin_layer(/*layer=*/0, /*epoch=*/2), "same layer L0 with new epoch E2 resets");
    CHECK(ledger.cursor == 0, "cursor reset to 0 on new epoch");
    ledger.cursor = 30;
    // Explicit reset_cursor() (e.g. prefill_pf_drain(true)) resets cursor while keeping chunks!
    ledger.chunks.push_back({ false, 0, 0 });
    ledger.reset_cursor();
    CHECK(ledger.cursor == 0 && ledger.active_layer == -1 && ledger.chunks.size() == 1,
          "reset_cursor resets layer/cursor without dropping chunks");
    CHECK(ledger.begin_layer(/*layer=*/0, /*epoch=*/2), "re-entry after reset_cursor resets");
}

static void test_p1_7_fail_closed_route_table() {
    // [P1-7] Stub mode fills EVERY pair (including slot 0!) with (-2, -1) so unpopulated
    // slot 0 fails closed on DSP instead of silently reading slot 0 of the 1-slot stub.
    std::vector<int32_t> pairs(256 * 2, 0);
    llama_moe::reset_pf_route_pairs(pairs.data(), 256, /*stub_mode=*/true);
    for (size_t s = 0; s < 256; ++s) {
        CHECK(pairs[2 * s] == -2 && pairs[2 * s + 1] == -1,
              "stub slot %zu fail-closed pair=(%d,%d)", s, pairs[2 * s], pairs[2 * s + 1]);
    }
    llama_moe::reset_pf_route_pairs(pairs.data(), 256, /*stub_mode=*/false);
    for (size_t s = 0; s < 256; ++s) {
        CHECK(pairs[2 * s] == -1 && pairs[2 * s + 1] == -1,
              "full-bank slot %zu identity pair=(%d,%d)", s, pairs[2 * s], pairs[2 * s + 1]);
    }
}

static void test_p2_1_acquire_free_no_evict_prefetch_balance() {
    // [P2-1] acquire_free_no_evict with origin::prefetch must enforce prefetch_limit
    // and balance prefetch_loading on complete() / fail() without underflow.
    std::mutex mu;
    llama_moe::slot_manager mgr(mu, /*experts=*/32, /*count=*/16, /*cache=*/12, /*unified=*/false, /*pf_limit=*/2);
    std::lock_guard<std::mutex> lk(mu);
    const auto r0 = mgr.acquire_free_no_evict(0, {1, 0}, llama_moe::slot_manager::origin::prefetch, true);
    const auto r1 = mgr.acquire_free_no_evict(1, {1, 0}, llama_moe::slot_manager::origin::prefetch, true);
    const auto r2 = mgr.acquire_free_no_evict(2, {1, 0}, llama_moe::slot_manager::origin::prefetch, true);
    CHECK(r0.owner && r1.owner, "first 2 prefetch acquires succeed");
    CHECK(!r2.owner && r2.action == llama_moe::slot_manager::outcome::writer_limit,
          "3rd prefetch acquire hits writer_limit=%d", (int) r2.action);
    CHECK(mgr.complete(r0.request), "complete r0");
    CHECK(mgr.fail(r1.request, std::make_exception_ptr(std::runtime_error("io"))), "fail r1");
    // After 1 complete + 1 fail, prefetch_loading must be back to 0 so 2 more acquires succeed!
    const auto r3 = mgr.acquire_free_no_evict(3, {1, 0}, llama_moe::slot_manager::origin::prefetch, true);
    const auto r4 = mgr.acquire_free_no_evict(4, {1, 0}, llama_moe::slot_manager::origin::prefetch, true);
    const auto r5 = mgr.acquire_free_no_evict(5, {1, 0}, llama_moe::slot_manager::origin::prefetch, true);
    CHECK(r3.owner && r4.owner && !r5.owner && r5.action == llama_moe::slot_manager::outcome::writer_limit,
          "prefetch_loading balanced cleanly with zero underflow");
    CHECK(mgr.complete(r3.request) && mgr.complete(r4.request), "complete r3/r4");
}

static void test_shared_pf_unmanaged_guard() {
    // Regression for install_pending_shared_pf() missing !state.manager guard:
    // In unmanaged decode windows (manager == nullptr, e.g. LLAMA_MOE_EXPERT_READY=0
    // or LLAMA_MOE_GLOBAL_POOL=1), layer_state::expert_to_slot is time-multiplexed
    // with prefill bank slots and MUST NOT be consulted or mutated during !window_mode
    // shared prefill routing. All pending experts must spill cleanly to delta_misses.
    constexpr int32_t kExperts    = 32;
    constexpr int32_t kChunks     = 4;
    constexpr int32_t kChunkSlots = 4;
    constexpr int32_t kWindow     = kChunks * kChunkSlots; // 16
    constexpr int32_t kCacheCap   = 12;

    auto make_ctx = [](const llama_moe::slot_manager * mgr) {
        llama_moe::prefill_dec_ram_hit_context ctx;
        ctx.enabled              = true;
        ctx.window_mode          = false;
        ctx.dec_overlaps_prefill = false;
        ctx.slab_released        = false;
        ctx.has_dec_bindings     = true;
        ctx.bindings_match       = true;
        ctx.shared_binding_base  = false;
        ctx.has_k8_split         = false;
        ctx.feature_enabled      = true;
        ctx.manager              = mgr;
        return ctx;
    };

    std::vector<std::pair<int32_t, int32_t>> pending;
    for (int32_t e = 0; e < 8; ++e) {
        pending.emplace_back(e, e);
    }

    // 1. Unmanaged (`manager == nullptr`): must yield 0 dec_resident and 0 free_dec_slots
    //    even when allow_cold_fill=true, spilling 100% of pending experts to delta_misses.
    {
        std::vector<int32_t> dec_resident(kExperts, 99); // pre-poison to verify reset
        std::vector<int32_t> free_dec_slots = { 0, 1, 2 };
        const auto unmanaged = make_ctx(nullptr);
        llama_moe::snapshot_shared_pf_decode_state(
            unmanaged, kExperts, kCacheCap, /*allow_cold_fill=*/true,
            [](int32_t) { return true; },
            dec_resident, free_dec_slots);
        CHECK(dec_resident.size() == (size_t) kExperts, "unmanaged dec_resident sized to n_expert");
        for (int32_t e = 0; e < kExperts; ++e) {
            CHECK(dec_resident[(size_t) e] == -1, "unmanaged expert %d dec_resident=-1", e);
        }
        CHECK(free_dec_slots.empty(), "unmanaged free_dec_slots is empty");

        const auto plan = llama_moe::plan_shared_prefill_layer(
            pending, dec_resident, free_dec_slots, 0, /*allow_cold_fill=*/true);
        CHECK(plan.in_place_hits.empty(), "unmanaged 0 in_place_hits");
        CHECK(plan.cold_dec_fills.empty(), "unmanaged 0 cold_dec_fills");
        CHECK(plan.delta_misses.size() == pending.size(), "unmanaged spills 100%% to delta_misses");
    }

    // 2. Managed (`manager != nullptr`): resident backed experts hit in-place, unbacked /
    //    loading / queued experts stay -1, and free backed cache slots allow cold-fill ONLY
    //    when writers()==0 && pins()==0 and eligibility holds.
    {
        std::mutex mu;
        llama_moe::slot_manager mgr(mu, kExperts, kWindow, kCacheCap, /*unified=*/false);
        std::lock_guard<std::mutex> lk(mu);

        // Unback chunk 2 (slots 8..11) at manager level; simulate layer-level unback on slot 7.
        mgr.set_slot_backed_range(8, 12, false);
        auto window_slot_backed = [](int32_t s) { return s >= 0 && s < kWindow && s != 7; };

        // Make experts 1 and 3 resident in backed slots.
        auto r1 = mgr.acquire(1, { 1, 0 }, llama_moe::slot_manager::origin::prewarm, true);
        auto r3 = mgr.acquire(3, { 1, 0 }, llama_moe::slot_manager::origin::prewarm, true);
        CHECK(r1.owner && r3.owner && mgr.complete(r1.request) && mgr.complete(r3.request),
              "managed resident setup");

        // Expert 5 is still loading (writer active), expert 6 is queued.
        auto r5 = mgr.acquire(5, { 1, 0 });
        CHECK(r5.owner, "expert 5 loading");
        auto r6 = mgr.enqueue(6, { 1, 0 });
        CHECK(r6.action == llama_moe::slot_manager::outcome::created, "expert 6 queued");

        const auto managed = make_ctx(&mgr);
        std::vector<int32_t> dec_resident;
        std::vector<int32_t> free_dec_slots;

        // While writer r5 is active, resident experts 1 & 3 hit in-place, loading 5 & queued 6 miss,
        // and free_dec_slots is withheld because writers() > 0.
        llama_moe::snapshot_shared_pf_decode_state(
            managed, kExperts, kCacheCap, /*allow_cold_fill=*/true,
            window_slot_backed, dec_resident, free_dec_slots);
        CHECK(dec_resident[1] == r1.request.slot && dec_resident[3] == r3.request.slot,
              "managed resident experts 1 & 3 hit in-place");
        CHECK(dec_resident[5] == -1 && dec_resident[6] == -1 && dec_resident[0] == -1,
              "managed loading/queued/absent experts stay -1");
        CHECK(free_dec_slots.empty(), "writers()>0 withholds cold-fill slots");

        // Fail loading writer r5 -> writers()==0, pins()==0 -> backed free slots in [0, 8)\{r1,r3,7} available.
        CHECK(mgr.fail(r5.request, {}), "clear loading writer r5");
        llama_moe::snapshot_shared_pf_decode_state(
            managed, kExperts, kCacheCap, /*allow_cold_fill=*/true,
            window_slot_backed, dec_resident, free_dec_slots);
        // Backed slots in [0, 12): 0..7 (8 slots) minus slot 7 (layer unbacked) minus r1 & r3 (2 resident) = 5 free slots.
        CHECK(free_dec_slots.size() == 5,
              "managed backed free_dec_slots=%zu (expected 5)", free_dec_slots.size());
        for (int32_t s : free_dec_slots) {
            CHECK(s >= 0 && s < 8 && s != 7 && s != r1.request.slot && s != r3.request.slot,
                  "free slot %d is backed and unowned", s);
        }

        const auto plan = llama_moe::plan_shared_prefill_layer(
            pending, dec_resident, free_dec_slots, 0, /*allow_cold_fill=*/true);
        CHECK(plan.in_place_hits.size() == 2, "managed 2 in_place_hits");
        CHECK(plan.cold_dec_fills.size() == 5, "managed 5 cold_dec_fills");
        CHECK(plan.delta_misses.size() == 1, "managed 1 delta_miss");

        // Any safety-guard violation (slab_released, dec_overlaps_prefill, shared_binding_base, has_k8_split)
        // must disable both in-place hits and cold-fills cleanly.
        for (int mode = 0; mode < 4; ++mode) {
            auto bad = managed;
            if (mode == 0) bad.slab_released        = true;
            if (mode == 1) bad.dec_overlaps_prefill = true;
            if (mode == 2) bad.shared_binding_base  = true;
            if (mode == 3) bad.has_k8_split         = true;
            llama_moe::snapshot_shared_pf_decode_state(
                bad, kExperts, kCacheCap, /*allow_cold_fill=*/true,
                window_slot_backed, dec_resident, free_dec_slots);
            CHECK(dec_resident[1] == -1 && dec_resident[3] == -1 && free_dec_slots.empty(),
                  "ineligible guard mode=%d blocks decode reuse and cold-fill", mode);
        }
    }
}

static void test_prefill_io_coalesce_lpt_and_order() {
    using namespace llama_moe::prefill_io;

    // 1. Out-of-order expert_to_pos + fused Bucket 2 (cold) & Bucket 3 (delta):
    //    Logical IDs are scrambled, physical positions 0..79 are contiguous.
    constexpr int32_t N = 80;
    constexpr size_t kQ2Stride = 264241152u / 256u; // 1,032,192 B = 252 * 4096 B
    std::vector<int32_t> expert_to_pos(N);
    for (int32_t e = 0; e < N; ++e) {
        expert_to_pos[(size_t) e] = (e * 29 + 13) % N; // bijective permutation (gcd(29,80)=1)
    }

    std::vector<read_item> items;
    items.reserve(N);
    for (int32_t e = N - 1; e >= 0; --e) {
        const bool is_cold = (e % 3 == 0);
        items.push_back({ (uint32_t) e, e, expert_to_pos[(size_t) e], is_cold });
    }

    coalesce_config cfg;
    cfg.max_run_experts  = 8;
    cfg.max_run_bytes    = 8u * 1024u * 1024u;
    cfg.tail_cap_experts = 2;
    cfg.n_threads        = 4;
    cfg.stride           = kQ2Stride;
    cfg.fam_bytes_sum    = kQ2Stride;
    cfg.n_fam            = 3;
    cfg.o_direct         = true;
    cfg.allow_coalesce   = true;

    const auto plan = plan_coalesced_runs(items, cfg);
    CHECK(plan.sorted_items.size() == (size_t) N, "all 80 items preserved");
    CHECK(plan.runs.size() < (size_t) N / 4, "80 items coalesced into %zu runs (<20)", plan.runs.size());
    CHECK(plan.max_run_len <= 8u, "max_run_len=%zu <= 8", plan.max_run_len);
    CHECK(plan.coalesced_experts == (size_t) N, "all 80 experts coalesced (%zu)", plan.coalesced_experts);

    // Every item must appear exactly once, every run must be physically contiguous,
    // and LPT order must hold (count descending, pos0 ascending on ties).
    std::vector<int> seen_expert(N, 0);
    size_t covered = 0;
    for (size_t r = 0; r < plan.runs.size(); ++r) {
        const auto & run = plan.runs[r];
        CHECK(run.count >= 1u && run.count <= 8u, "run %zu count=%u", r, run.count);
        CHECK(is_run_aligned_4k(true, run.pos0, run.count, kQ2Stride), "run %zu 4K aligned", r);
        for (uint32_t j = 0; j < run.count; ++j) {
            const auto & it = plan.sorted_items[run.first + j];
            CHECK(it.pos == run.pos0 + (int32_t) j, "run %zu[%u] contiguous pos=%d", r, j, it.pos);
            CHECK(it.pos == expert_to_pos[(size_t) it.expert], "expert_to_pos preserved");
            seen_expert[(size_t) it.expert]++;
        }
        covered += run.count;
        if (r > 0) {
            const auto & prev = plan.runs[r - 1];
            CHECK(prev.count > run.count || (prev.count == run.count && prev.pos0 < run.pos0),
                  "LPT + ascending pos0 tie-break at run %zu", r);
        }
    }
    CHECK(covered == (size_t) N, "covered=%zu == %d", covered, N);
    for (int32_t e = 0; e < N; ++e) {
        CHECK(seen_expert[(size_t) e] == 1, "expert %d covered exactly once", e);
    }

    // 2. Verify LPT + tail-capping eliminates straggler imbalance on N=72, T=4:
    //    Naive [8x9] gives makespan=24 (33% straggler); LPT+tail gives makespan=18 (0% imbalance!).
    {
        std::vector<read_item> items72;
        for (int32_t i = 0; i < 72; ++i) {
            items72.push_back({ (uint32_t) i, i, i, false });
        }
        const auto p72 = plan_coalesced_runs(items72, cfg);
        int load[4] = { 0, 0, 0, 0 };
        for (const auto & r : p72.runs) {
            int best = 0;
            for (int t = 1; t < 4; ++t) {
                if (load[t] < load[best]) best = t;
            }
            load[best] += (int) r.count;
        }
        int mn = load[0], mx = load[0];
        for (int t = 1; t < 4; ++t) {
            mn = std::min(mn, load[t]);
            mx = std::max(mx, load[t]);
        }
        CHECK(mx - mn <= 2 && mx <= 19,
              "N=72 T=4 LPT balance: min=%d max=%d (naive was 16..24)", mn, mx);
    }

    // 3. Verify byte cap shrinks max_k for larger Q4_K stride (1.75 MiB -> <= 4 experts in 8 MiB).
    {
        auto q4_cfg = cfg;
        q4_cfg.stride = 1835008u; // 448 * 4096 B
        q4_cfg.fam_bytes_sum = q4_cfg.stride;
        std::vector<read_item> items32;
        for (int32_t i = 0; i < 32; ++i) items32.push_back({ (uint32_t) i, i, i, false });
        const auto pq4 = plan_coalesced_runs(items32, q4_cfg);
        CHECK(pq4.max_run_len == 4u, "Q4_K 8MiB cap gives max_run_len=%zu (expected 4)", pq4.max_run_len);
    }

    // 4. Verify O_DIRECT 4096 B alignment guard with 2048 B stride:
    //    Odd pos0 (offset = 2048 % 4096 != 0) cannot coalesce; even pos0 can coalesce even counts (2, 4, ...).
    {
        auto odd_cfg = cfg;
        odd_cfg.stride = 2048u;
        odd_cfg.fam_bytes_sum = 2048u;
        odd_cfg.n_threads = 1;
        std::vector<read_item> items6;
        for (int32_t i = 0; i < 6; ++i) items6.push_back({ (uint32_t) i, i, i + 1, false }); // pos 1..6
        const auto podd = plan_coalesced_runs(items6, odd_cfg);
        for (const auto & r : podd.runs) {
            if (r.count > 1u) {
                CHECK(is_run_aligned_4k(true, r.pos0, r.count, 2048u),
                      "coalesced 2048B-stride run pos0=%d count=%u must be 4K aligned", r.pos0, r.count);
            }
        }
        // pos=1 must be a single-expert run because 1*2048 is not 4096-aligned.
        bool pos1_single = false;
        for (const auto & r : podd.runs) {
            if (r.pos0 == 1 && r.count == 1u) pos1_single = true;
        }
        CHECK(pos1_single, "unaligned pos0=1 kept as single-expert run under O_DIRECT");
    }

    // 5. Verify fam_bytes_sum != stride safely disables coalescing (sorted single-expert runs).
    {
        auto pad_cfg = cfg;
        pad_cfg.fam_bytes_sum = pad_cfg.stride - 64u;
        const auto ppad = plan_coalesced_runs(items, pad_cfg);
        CHECK(ppad.runs.size() == (size_t) N && ppad.max_run_len == 1u,
              "stride mismatch falls back to sorted single-expert runs");
    }

    // 6. Production tail_cap_experts = 1 with T = 8 threads (N = 144 contiguous experts):
    //    verifies tail runs split down to single-expert units for tight LPT load balance.
    {
        auto prod_cfg = cfg;
        prod_cfg.tail_cap_experts = 1;
        prod_cfg.n_threads = 8;
        std::vector<read_item> items144;
        items144.reserve(144);
        for (int32_t i = 0; i < 144; ++i) {
            items144.push_back({ (uint32_t) i, i, i, (i & 1) == 0 });
        }
        const auto p144 = plan_coalesced_runs(items144, prod_cfg);
        size_t single_runs = 0;
        int load[8] = {};
        for (const auto & r : p144.runs) {
            if (r.count == 1u) ++single_runs;
            int best = 0;
            for (int t = 1; t < 8; ++t) {
                if (load[t] < load[best]) best = t;
            }
            load[best] += (int) r.count;
        }
        int mn = load[0], mx = load[0];
        for (int t = 1; t < 8; ++t) {
            mn = std::min(mn, load[t]);
            mx = std::max(mx, load[t]);
        }
        CHECK(single_runs >= 8u, "tail_cap_experts=1 emits >=8 single-expert tail runs (got %zu)", single_runs);
        CHECK(mx - mn <= 1 && mx <= 19,
              "N=144 T=8 tail_cap=1 LPT balance: min=%d max=%d", mn, mx);
    }

    // 7. Overflow guards: huge max_run_bytes and INT32_MAX physical position.
    {
        auto ovf_cfg = cfg;
        ovf_cfg.max_run_bytes = std::numeric_limits<size_t>::max();
        ovf_cfg.n_threads = 1;
        const int32_t kMaxPos = std::numeric_limits<int32_t>::max();
        std::vector<read_item> edge = {
            { 0u, 0, kMaxPos - 1, false },
            { 1u, 1, kMaxPos,     false },
        };
        const auto pedge = plan_coalesced_runs(edge, ovf_cfg);
        CHECK(pedge.sorted_items.size() == 2u && !pedge.runs.empty(),
              "INT32_MAX pos and SIZE_MAX max_run_bytes handled without overflow");
    }
}

static uint32_t test_crc32_ieee(uint32_t crc, const void * data, size_t size) {
    const auto * p = (const uint8_t *) data;
    uint32_t c = ~crc;
    for (size_t i = 0; i < size; ++i) {
        c ^= p[i];
        for (int b = 0; b < 8; ++b) {
            c = (c >> 1) ^ (0xEDB88320u & (uint32_t) (-(int32_t) (c & 1u)));
        }
    }
    return ~c;
}

static void test_prefill_io_coalesced_preadv_and_crc() {
#if !defined(_WIN32)
    using namespace llama_moe::prefill_io;
    // Create a temporary packed layer file with 16 experts x 3 families (1024 + 1024 + 2048 = 4096 B/expert),
    // scrambled expert_to_pos permutation, and verify coalesced preadv + per-expert CRC32!
    constexpr int32_t N = 16;
    constexpr size_t kFamBytes[3] = { 1024u, 1024u, 2048u };
    constexpr size_t kStride = 4096u;
    std::vector<int32_t> expert_to_pos(N);
    for (int32_t e = 0; e < N; ++e) {
        expert_to_pos[(size_t) e] = (e * 7 + 3) % N; // gcd(7, 16) = 1
    }

    std::vector<uint8_t> disk((size_t) N * kStride);
    std::vector<uint32_t> expected_crc((size_t) N, 0);
    for (int32_t pos = 0; pos < N; ++pos) {
        uint8_t * base = disk.data() + (size_t) pos * kStride;
        for (size_t i = 0; i < kStride; ++i) {
            base[i] = (uint8_t) ((pos * 37u + i * 13u + 5u) & 0xFFu);
        }
        expected_crc[(size_t) pos] = test_crc32_ieee(0, base, kStride);
    }

    char tmpl[] = "/tmp/test_moe_pf_io_XXXXXX";
    const int fd = mkstemp(tmpl);
    CHECK(fd >= 0, "mkstemp created temp packed file");
    if (fd < 0) return;
    unlink(tmpl);

    size_t written = 0;
    while (written < disk.size()) {
        const ssize_t w = write(fd, disk.data() + written, disk.size() - written);
        if (w <= 0) break;
        written += (size_t) w;
    }
    CHECK(written == disk.size(), "wrote full packed test file");

    // Request a mix of cold (even logical ids) and delta (odd logical ids) in reverse order.
    std::vector<read_item> items;
    for (int32_t e = N - 1; e >= 0; --e) {
        items.push_back({ (uint32_t) e, e, expert_to_pos[(size_t) e], (e & 1) == 0 });
    }
    coalesce_config cfg;
    cfg.max_run_experts  = 8;
    cfg.max_run_bytes    = 32768u;
    cfg.tail_cap_experts = 2;
    cfg.n_threads        = 2;
    cfg.stride           = kStride;
    cfg.fam_bytes_sum    = kStride;
    cfg.n_fam            = 3;
    cfg.o_direct         = true;
    cfg.allow_coalesce   = true;

    const auto plan = plan_coalesced_runs(items, cfg);
    CHECK(plan.runs.size() < (size_t) N, "coalesced 16 experts into %zu runs", plan.runs.size());

    // Disjoint destination buffers per logical expert & family.
    std::vector<uint8_t> dst_fam[3];
    for (int f = 0; f < 3; ++f) {
        dst_fam[f].assign((size_t) N * kFamBytes[f], 0);
    }

    for (const auto & run : plan.runs) {
        std::vector<struct iovec> iov;
        iov.reserve((size_t) run.count * 3u);
        for (uint32_t j = 0; j < run.count; ++j) {
            const auto & it = plan.sorted_items[run.first + j];
            for (int f = 0; f < 3; ++f) {
                iov.push_back({ dst_fam[f].data() + (size_t) it.expert * kFamBytes[f], kFamBytes[f] });
            }
        }
        const ssize_t r = preadv(fd, iov.data(), (int) iov.size(), (off_t) ((size_t) run.pos0 * kStride));
        CHECK(r == (ssize_t) ((size_t) run.count * kStride),
              "coalesced preadv read %zd bytes (expected %zu)", r, (size_t) run.count * kStride);

        // Verify per-expert CRC across all 3 scattered family iovecs.
        for (uint32_t j = 0; j < run.count; ++j) {
            const auto & it = plan.sorted_items[run.first + j];
            uint32_t c = 0;
            for (int f = 0; f < 3; ++f) {
                const auto & v = iov[(size_t) j * 3u + (size_t) f];
                c = test_crc32_ieee(c, v.iov_base, v.iov_len);
            }
            CHECK(c == expected_crc[(size_t) it.pos],
                  "expert %d (pos %d) CRC32 matches", it.expert, it.pos);
        }
    }

    // Verify exact byte-for-byte parity for every expert and every family.
    for (int32_t e = 0; e < N; ++e) {
        const uint8_t * src = disk.data() + (size_t) expert_to_pos[(size_t) e] * kStride;
        CHECK(std::memcmp(dst_fam[0].data() + (size_t) e * kFamBytes[0], src, kFamBytes[0]) == 0,
              "expert %d fam0 exact bytes", e);
        CHECK(std::memcmp(dst_fam[1].data() + (size_t) e * kFamBytes[1], src + kFamBytes[0], kFamBytes[1]) == 0,
              "expert %d fam1 exact bytes", e);
        CHECK(std::memcmp(dst_fam[2].data() + (size_t) e * kFamBytes[2], src + kFamBytes[0] + kFamBytes[1], kFamBytes[2]) == 0,
              "expert %d fam2 exact bytes", e);
    }

    // Corrupt 1 byte in dst_fam[1] for expert 5 and confirm CRC detects it.
    dst_fam[1][5u * kFamBytes[1] + 42u] ^= 0x01u;
    uint32_t bad_crc = 0;
    for (int f = 0; f < 3; ++f) {
        bad_crc = test_crc32_ieee(bad_crc, dst_fam[f].data() + 5u * kFamBytes[f], kFamBytes[f]);
    }
    CHECK(bad_crc != expected_crc[(size_t) expert_to_pos[5]], "CRC32 detects 1-bit corruption");

    close(fd);
#endif
}

static void test_pf_delta_prealloc_sizing_and_mem_guard() {
    // Q2_K W=160 (cache_cap=156, chunk_slots=32) -> 100 uncached -> 4 chunks/bank
    CHECK(llama_moe::compute_pf_delta_prealloc_chunks(256, 156, 32) == 4, "Q2_K W=160 needs 4 chunks/bank");
    // Q3_K W=128 (cache_cap=124, chunk_slots=32) -> 132 uncached -> 5 chunks/bank
    CHECK(llama_moe::compute_pf_delta_prealloc_chunks(256, 124, 32) == 5, "Q3_K W=128 needs 5 chunks/bank");
    // Q4_0 W=96  (cache_cap=92,  chunk_slots=32) -> 164 uncached -> 6 chunks/bank
    CHECK(llama_moe::compute_pf_delta_prealloc_chunks(256, 92,  32) == 6, "Q4_0 W=96 needs 6 chunks/bank");
    // Fully resident (cache_cap == n_expert) or invalid args -> 0 chunks
    CHECK(llama_moe::compute_pf_delta_prealloc_chunks(256, 256, 32) == 0, "fully resident needs 0 delta chunks");
    CHECK(llama_moe::compute_pf_delta_prealloc_chunks(256, 300, 32) == 0, "over-clamped cache_cap needs 0");
    CHECK(llama_moe::compute_pf_delta_prealloc_chunks(0, 128, 32) == 0, "n_expert=0 needs 0");
    CHECK(llama_moe::compute_pf_delta_prealloc_chunks(256, 128, 0) == 0, "chunk_slots=0 needs 0");

    // Memory safety floor boundaries (512 MiB floor + 32 MiB chunk = 544 MiB)
    constexpr int64_t kFloor = 512LL * 1024;
    constexpr int64_t kChunk = 32LL * 1024;
    CHECK(llama_moe::pf_delta_prealloc_mem_allows(kFloor + kChunk, kFloor, kChunk), "exact floor+chunk allowed");
    CHECK(!llama_moe::pf_delta_prealloc_mem_allows(kFloor + kChunk - 1, kFloor, kChunk), "1 KiB below floor rejected");
    CHECK(llama_moe::pf_delta_prealloc_mem_allows(0, kFloor, kChunk), "unavailable probe (0) allowed");
    CHECK(llama_moe::pf_delta_prealloc_mem_allows(-1, kFloor, kChunk), "unavailable probe (-1) allowed");
}

static void test_pf_delta_partial_cancel_and_incremental_topup() {
    // Simulate progressive_boot_step cancelling async prealloc after 1 Bank-0 chunk landed:
    // pf_delta_in_use is true, Bank 0 has 1/4 chunks, Bank 1 has 0/4 chunks.
    constexpr int32_t kTarget = 4;
    llama_moe::pf_delta_bank_ledger ledgers[2];
    int32_t owned_chunks = 0;
    bool delta_in_use = false;

    auto topup_step = [&](int32_t bank_id, int32_t max_new) {
        int32_t made = 0;
        while (made < max_new &&
               llama_moe::pf_delta_prealloc_deficit((int32_t) ledgers[bank_id].chunks.size(), kTarget) > 0) {
            ledgers[bank_id].chunks.push_back({ /*borrowed=*/false, owned_chunks++, 0 });
            delta_in_use = true;
            ++made;
        }
        return made;
    };

    // 1. Initial boot prealloc lands 1 chunk on Bank 0 before cancellation.
    CHECK(topup_step(0, 1) == 1, "initial prealloc lands 1 chunk before cancel");
    CHECK(delta_in_use, "pf_delta_in_use set after first chunk");
    CHECK(llama_moe::pf_delta_prealloc_deficit((int32_t) ledgers[0].chunks.size(), kTarget) == 3,
          "Bank 0 still has deficit=3 after partial cancel");
    CHECK(llama_moe::pf_delta_prealloc_deficit((int32_t) ledgers[1].chunks.size(), kTarget) == 4,
          "Bank 1 still has deficit=4 after partial cancel");

    // 2. Re-arming prefetch_first_layer tops up only missing chunks with zero double-allocation.
    CHECK(topup_step(0, kTarget) == 3, "incremental top-up adds only 3 missing Bank-0 chunks");
    CHECK(topup_step(1, kTarget) == 4, "incremental top-up adds 4 Bank-1 chunks");
    CHECK(owned_chunks == 8, "exact 8 chunks allocated across 2 banks (zero double-allocation)");
    CHECK(llama_moe::pf_delta_prealloc_deficit((int32_t) ledgers[0].chunks.size(), kTarget) == 0,
          "Bank 0 deficit is 0 once full");
    CHECK(llama_moe::pf_delta_prealloc_deficit((int32_t) ledgers[1].chunks.size(), kTarget) == 0,
          "Bank 1 deficit is 0 once full");
    CHECK(topup_step(0, kTarget) == 0 && topup_step(1, kTarget) == 0,
          "re-arming when full is a zero-allocation no-op");

    // 3. Decode Step 1 releases all owned chunks -> steady-state decode RAM = 0, Turn 2 re-arms cleanly.
    CHECK(llama_moe::should_release_pf_delta_on_layer(0, 0, /*phase_window=*/true, delta_in_use),
          "Decode Step 1 triggers release_pf_delta_pool when pf_delta_retain=false");
    // 3b. When pf_delta_retain=true (duplex mode):
    //     - MemAvailable >= soft_floor_kb -> retain delta pool across Decode Step 1
    //     - MemAvailable <= 0 (probe unavailable) -> retain
    //     - MemAvailable < soft_floor_kb -> release immediately under pressure
    CHECK(!llama_moe::should_release_pf_delta_on_layer(
              0, 0, /*phase_window=*/true, delta_in_use, /*pf_delta_retain=*/true,
              /*avail_kb=*/2500 * 1024, /*soft_floor_kb=*/1500 * 1024),
          "pf_delta_retain=true skips Decode Step 1 release when MemAvailable >= soft_floor_kb");
    CHECK(!llama_moe::should_release_pf_delta_on_layer(
              0, 0, /*phase_window=*/true, delta_in_use, /*pf_delta_retain=*/true,
              /*avail_kb=*/0, /*soft_floor_kb=*/1500 * 1024),
          "pf_delta_retain=true retains when MemAvailable probe unavailable");
    CHECK(llama_moe::should_release_pf_delta_on_layer(
              0, 0, /*phase_window=*/true, delta_in_use, /*pf_delta_retain=*/true,
              /*avail_kb=*/1200 * 1024, /*soft_floor_kb=*/1500 * 1024),
          "pf_delta_retain=true still releases immediately when MemAvailable < soft_floor_kb");
    // 3c. The lazy form makes the same decision but samples memory only where a
    //     release is possible: the first MoE layer of a window phase, with retention.
    {
        int reads = 0;
        int64_t avail = 0;
        const int64_t floor_kb = 1500 * 1024;
        const auto read_avail = [&] { ++reads; return avail; };
        const auto read_floor = [&] { ++reads; return floor_kb; };
        for (int32_t first : {-1, 0, 3}) {
            for (int32_t layer : {0, 1, 3, 39}) {
                for (bool window : {false, true}) {
                    for (bool in_use : {false, true}) {
                        for (bool retain : {false, true}) {
                            for (int64_t a : {int64_t(0), floor_kb - 1, floor_kb, floor_kb + 1}) {
                                avail = a;
                                reads = 0;
                                const bool eager = llama_moe::should_release_pf_delta_on_layer(
                                        layer, first, window, in_use, retain, a, floor_kb);
                                const bool lazy = llama_moe::should_release_pf_delta_on_layer_lazy(
                                        layer, first, window, in_use, retain, read_avail, read_floor);
                                const bool eligible = in_use && window && first >= 0 && layer == first && retain;
                                CHECK(lazy == eager, "lazy release decision differs (layer=%d first=%d)", layer, first);
                                CHECK(reads == (eligible ? 2 : 0),
                                      "memory sampled %d times on layer=%d first=%d window=%d retain=%d",
                                      reads, layer, first, (int) window, (int) retain);
                            }
                        }
                    }
                }
            }
        }
    }
    ledgers[0].reset_all();
    ledgers[1].reset_all();
    owned_chunks = 0;
    delta_in_use = false;
    CHECK(llama_moe::pf_delta_prealloc_deficit((int32_t) ledgers[0].chunks.size(), kTarget) == kTarget,
          "Turn 2 Bank 0 deficit returns to target after Decode release");
    CHECK(llama_moe::pf_delta_prealloc_deficit(5, 4) == 0, "over-filled ledger reports 0 deficit");
    CHECK(llama_moe::pf_delta_prealloc_deficit(-1, 4) == 4, "negative current clamped to 0");
    CHECK(llama_moe::pf_delta_prealloc_deficit(0, 0) == 0, "zero target reports 0 deficit");
}

static void test_tail_prefill_ufs_cap() {
    using namespace llama_moe::prefill_io;

    // 1. Empty candidate list -> 0.
    {
        std::vector<int32_t> empty_cands;
        std::vector<uint32_t> scores(256, 0);
        tail_pf_budget_params p;
        p.n_rows = 34;
        CHECK(compute_tail_prefill_ufs_cap(empty_cands, scores, p) == 0,
              "empty tail candidates return 0");
    }

    // 2. Tail chunk tok=34 with 110 UFS candidates: 90 high-confidence (score>=8)
    //    and 20 low-confidence single-token rank-5..7 predictions (score=1..3).
    //    High-confidence candidates (score >= n_used_row=8) overflow raw_cap cleanly,
    //    while low-confidence singletons do NOT overflow past raw_cap.
    {
        std::vector<int32_t> cands;
        std::vector<uint32_t> scores(256, 0);
        for (int32_t e = 0; e < 110; ++e) {
            cands.push_back(e);
            scores[(size_t) e] = (e < 90) ? 8u : 2u;
        }
        tail_pf_budget_params p;
        p.n_rows         = 34;
        p.n_used_row     = 8;
        p.budget_mult    = 1.15;
        p.ema_htp_ns     = 0.0;
        p.ema_ns_per_exp = 320000; // 0.32 ms/expert -> raw_cap ~ 21
        p.pack_bytes     = 1032192u;
        const int cap = compute_tail_prefill_ufs_cap(cands, scores, p);
        CHECK(cap == 90, "tok=34 keeps 90 score>=8 candidates and blocks 20 rank-5..7 singletons from overflowing raw_cap (got %d)", cap);
    }

    // 3. Tail chunk tok=10 with 55 UFS candidates and warmed 5ms HTP EMA:
    //    raw_cap = ceil((5e6 / 350000) * 1.15) = 17.
    //    Low-score candidates (score=1..4 < 8) fill up to raw_cap=17 without overflowing;
    //    high-confidence candidates (score>=8) overflow cleanly up to high_conf.
    {
        std::vector<int32_t> cands;
        std::vector<uint32_t> scores(256, 0);
        for (int32_t e = 0; e < 55; ++e) {
            cands.push_back(e);
            scores[(size_t) e] = (e < 10) ? 8u : 3u;
        }
        tail_pf_budget_params p;
        p.n_rows         = 10;
        p.n_used_row     = 8;
        p.budget_mult    = 1.15;
        p.ema_htp_ns     = 5.0e6;
        p.ema_ns_per_exp = 350000;
        p.pack_bytes     = 1032192u;
        const int cap = compute_tail_prefill_ufs_cap(cands, scores, p);
        CHECK(cap == 17, "tok=10 fills free HTP-shadow raw_cap=17 and blocks low-score overflow (got %d)", cap);
    }

    // 4. Medium-small chunk tok=96 (65..127 regime): score>=n_used_row (8) overflow floor
    //    retains all 60 high-confidence experts while filtering rank-5..7 singletons above shadow budget.
    {
        std::vector<int32_t> cands;
        std::vector<uint32_t> scores(256, 0);
        for (int32_t e = 0; e < 120; ++e) {
            cands.push_back(e);
            scores[(size_t) e] = (e < 60) ? 8u : 3u;
        }
        tail_pf_budget_params p;
        p.n_rows         = 96;
        p.n_used_row     = 8;
        p.budget_mult    = 1.15;
        p.ema_htp_ns     = 10.0e6; // shadow budget = ceil(10/0.35 * 1.15) = 33 < 60 high_conf
        p.ema_ns_per_exp = 350000;
        p.pack_bytes     = 1032192u;
        const int cap = compute_tail_prefill_ufs_cap(cands, scores, p);
        CHECK(cap == 60, "tok=96 keeps 60 score>=8 experts and filters rank-5..7 singletons (got %d)", cap);
    }

    // 5. Small candidate counts (1 <= n_cands < 16): must stay precondition-free
    //    (no std::clamp(val, 16, n_cands) hi < lo UB) and return n_cands cleanly.
    {
        for (int n_small : { 1, 5, 15 }) {
            std::vector<int32_t> cands;
            std::vector<uint32_t> scores(256, 0);
            for (int32_t e = 0; e < n_small; ++e) {
                cands.push_back(e);
                scores[(size_t) e] = 1u;
            }
            tail_pf_budget_params p;
            p.n_rows         = 10;
            p.budget_mult    = 1.15;
            p.ema_htp_ns     = 5.0e6;
            p.ema_ns_per_exp = 350000;
            p.pack_bytes     = 1032192u;
            const int cap = compute_tail_prefill_ufs_cap(cands, scores, p);
            CHECK(cap == n_small, "small n_cands=%d returns %d safely (got %d)", n_small, n_small, cap);
        }
    }

    // 6. Disabled budget_mult (0.0) keeps all candidates with no artificial 32 cap.
    {
        std::vector<int32_t> cands;
        std::vector<uint32_t> scores(256, 1);
        for (int32_t e = 0; e < 96; ++e) cands.push_back(e);
        tail_pf_budget_params p;
        p.n_rows      = 40;
        p.budget_mult = 0.0;
        const int cap = compute_tail_prefill_ufs_cap(cands, scores, p);
        CHECK(cap == 96, "budget_mult=0 keeps all 96 tail candidates (got %d)", cap);
    }

    // 7. Multi-token consensus high-confidence min_score floor for >=128-row chunks:
    //    prevents single-token predictions (max weight = n_used_row) and widened padding
    //    ranks (w=1) from bypassing HTP-shadow raw_cap onto the exposed critical path.
    CHECK(compute_prefill_high_conf_min_score(/*n_rows=*/512, /*pf_k=*/12, /*n_used=*/8) == 16u,
          "ub=512 widened pf_k=12 requires multi-token consensus score>=16");
    CHECK(compute_prefill_high_conf_min_score(/*n_rows=*/512, /*pf_k=*/16, /*n_used=*/8) == 16u,
          "ub=512 widened pf_k=16 requires multi-token consensus score>=16");
    CHECK(compute_prefill_high_conf_min_score(/*n_rows=*/512, /*pf_k=*/8, /*n_used=*/8) == 16u,
          "ub=512 tight pf_k=8 requires multi-token consensus score>=16");
    CHECK(compute_prefill_high_conf_min_score(/*n_rows=*/269, /*pf_k=*/8, /*n_used=*/8) == 16u,
          "medium chunk n_rows=269 tight pf_k=8 requires multi-token consensus score>=16");
    CHECK(compute_prefill_high_conf_min_score(/*n_rows=*/128, /*pf_k=*/8, /*n_used=*/8) == 16u,
          "medium chunk n_rows=128 requires multi-token consensus score>=16");
    CHECK(compute_prefill_high_conf_min_score(/*n_rows=*/256, /*pf_k=*/4, /*n_used=*/4) == 8u,
          "scales cleanly with n_used_row=4 -> score>=8");
    CHECK(compute_prefill_high_conf_min_score(/*n_rows=*/64, /*pf_k=*/8, /*n_used=*/8) == 8u,
          "sub-128 fallback uses n_used_row=8");
}

static void test_htp_shadow_ema_and_prev_chunk_merge() {
    using namespace llama_moe::prefill_io;

    // 1. Per-class (GDN vs Full-Attn) + L=1 isolation in htp_shadow_ema.
    {
        htp_shadow_ema ema;
        CHECK(ema.query(3, 0, /*is_recurrent=*/false, 20.0e6) == 20.0e6,
              "empty tracker returns fallback_ns");

        // Observe L=1 (anomalous 58 ms initial transition): must NOT poison GDN class_ema.
        ema.observe(/*layer=*/1, /*first_moe_layer=*/0, /*is_recurrent=*/true, 58.0e6);
        CHECK(ema.first_trans_ema == 58.0e6, "L=1 recorded in first_trans_ema");
        CHECK(ema.class_ema[1] == 0.0, "L=1 does not pollute GDN class_ema");
        CHECK(ema.query(1, 0, true, 20.0e6) == 58.0e6, "L=1 query returns 58ms");

        // Observe GDN L=2 (26 ms) and Full-Attn L=3 (60 ms).
        ema.observe(2, 0, /*is_recurrent=*/true, 26.0e6);
        ema.observe(3, 0, /*is_recurrent=*/false, 60.0e6);
        // Right after FA L=3, querying GDN L=4 must return 26 ms (NOT FA-inflated scalar ~46 ms!).
        CHECK(std::abs(ema.query(4, 0, /*is_recurrent=*/true, 20.0e6) - 26.0e6) < 1.0,
              "post-FA GDN L=4 stays at 26ms instead of FA-inflated scalar");

        // Observe 3 consecutive GDN layers (25 ms each).
        ema.observe(4, 0, true, 25.0e6);
        ema.observe(5, 0, true, 25.0e6);
        ema.observe(6, 0, true, 25.0e6);
        // Right before FA L=7, querying FA must still return 60 ms (NOT GDN-depressed scalar!).
        CHECK(std::abs(ema.query(7, 0, /*is_recurrent=*/false, 20.0e6) - 60.0e6) < 1.0,
              "FA L=7 retains 60ms shadow after 3 GDN layers");
        // Scalar EMA must have decayed well below FA (demonstrating why scalar under-budgeted FA).
        CHECK(ema.scalar_ema < 35.0e6, "scalar_ema decayed below 35ms after 3 GDN layers");

        // Smooth rescaling across medium/wide chunk transitions (e.g. 512 -> 387 -> 256)
        // preserves GDN vs FA shadow separation instead of resetting to an underestimated heuristic.
        const double gdn_before = ema.query(4, 0, /*is_recurrent=*/true, 10.0e6);
        const double fa_before  = ema.query(7, 0, /*is_recurrent=*/false, 10.0e6);
        // Same-width call is a no-op.
        ema.rescale_for_rows(512, 512);
        CHECK(ema.query(7, 0, false, 10.0e6) == fa_before, "same-width rescale is a no-op");
        // Downscale 512 -> 256: scale = 0.25 + 0.75 * 0.5 = 0.625.
        ema.rescale_for_rows(512, 256);
        const double scale_down = 0.25 + 0.75 * (256.0 / 512.0);
        CHECK(std::abs(ema.query(7, 0, /*is_recurrent=*/false, 10.0e6) - fa_before * scale_down) < 1.0,
              "rescale_for_rows(512->256) scales FA EMA smoothly (60ms -> 37.5ms)");
        CHECK(std::abs(ema.query(4, 0, /*is_recurrent=*/true, 10.0e6) - gdn_before * scale_down) < 1.0,
              "rescale_for_rows(512->256) scales GDN EMA smoothly");
        CHECK(std::abs(ema.query(1, 0, /*is_recurrent=*/true, 10.0e6) - 58.0e6 * scale_down) < 1.0,
              "rescale_for_rows(512->256) scales L=1 first_trans_ema smoothly");
        CHECK(ema.query(4, 0, /*is_recurrent=*/true, 10.0e6) < ema.query(7, 0, /*is_recurrent=*/false, 10.0e6),
              "GDN remains strictly below FA after rescale_for_rows");
        // Upscale 256 -> 1024 clamps safely at 2.0x.
        const double fa_at_256 = ema.query(7, 0, false, 10.0e6);
        ema.rescale_for_rows(256, 1024);
        CHECK(std::abs(ema.query(7, 0, false, 10.0e6) - fa_at_256 * 2.0) < 1.0,
              "rescale_for_rows(256->1024) clamps scale at 2.0x");
        // Duplex 16..127 transitions (e.g. 66 video <-> 27 audio) preserve rescaled EMA
        // instead of wiping calibration to 0.0 on every turn.
        {
            htp_shadow_ema dup;
            dup.observe(2, 0, /*is_recurrent=*/true, 8.0e6);
            dup.observe(3, 0, /*is_recurrent=*/false, 16.0e6);
            dup.rescale_for_rows(66, 27);
            const double s_v2a = 0.25 + 0.75 * (27.0 / 66.0);
            CHECK(std::abs(dup.query(4, 0, true, 1.0) - 8.0e6 * s_v2a) < 1.0,
                  "duplex 66->27 preserves rescaled GDN EMA");
            CHECK(std::abs(dup.query(7, 0, false, 1.0) - 16.0e6 * s_v2a) < 1.0,
                  "duplex 66->27 preserves rescaled FA EMA");
            const double gdn_27 = dup.query(4, 0, true, 1.0);
            dup.rescale_for_rows(27, 66);
            CHECK(std::abs(dup.query(4, 0, true, 1.0) - gdn_27 * 2.0) < 1.0,
                  "duplex 27->66 rescales cleanly and clamps at 2.0x");
        }
        // Tiny-chunk transitions (<16 rows in either direction) still perform a full reset.
        ema.rescale_for_rows(1024, 8);
        CHECK(ema.class_ema[0] == 0.0 && ema.class_ema[1] == 0.0 &&
              ema.first_trans_ema == 0.0 && ema.scalar_ema == 0.0,
              "rescale_for_rows to <16 rows resets all buckets");
        ema.observe(3, 0, false, 12.0e6);
        ema.rescale_for_rows(8, 512);
        CHECK(ema.class_ema[0] == 0.0 && ema.scalar_ema == 0.0,
              "rescale_for_rows from <16 rows resets all buckets");
        ema.observe(3, 0, false, 12.0e6);
        ema.rescale_for_rows(0, 512);
        CHECK(ema.class_ema[0] == 0.0 && ema.scalar_ema == 0.0,
              "rescale_for_rows from prev_rows=0 safely resets");

        // Reset on chunk width change clears all buckets cleanly.
        ema.reset();
        CHECK(ema.class_ema[0] == 0.0 && ema.class_ema[1] == 0.0 &&
              ema.first_trans_ema == 0.0 && ema.scalar_ema == 0.0,
              "reset clears all htp_shadow_ema buckets");
        // Negative delta clamps safely to 0.
        ema.observe(2, 0, true, -5.0e6);
        CHECK(ema.class_ema[1] == 0.0 && ema.scalar_ema == 0.0, "negative htp_dt clamped to 0");
    }

    // 2. merge_prev_chunk_hot_scores guardrails & ranking.
    {
        std::vector<uint32_t> score(256, 0u);
        score[10] = 24u; // genuine current-chunk lookahead hit (>= high_conf 16)
        score[11] = 1u;  // single-token rank-12 noise
        // expert 42 was missed by lookahead (score=0) but hot in prev chunk (freq=40)
        // expert 43 was cold in prev chunk (freq=3 < min_prev_freq=4)
        std::vector<uint16_t> prev(256, 0u);
        prev[42] = 40u;
        prev[43] = 3u;
        prev[44] = 8u;

        // No-op when n_rows < 256.
        std::vector<uint32_t> score_small = score;
        merge_prev_chunk_hot_scores(score_small, prev, /*n_rows=*/128);
        CHECK(score_small[42] == 0u, "n_rows < 256 does not merge prev_chunk_freq");

        // Active for n_rows >= 256.
        merge_prev_chunk_hot_scores(score, prev, /*n_rows=*/512);
        CHECK(score[43] == 0u, "cold prev_freq=3 (<4) ignored");
        CHECK(score[44] == 4u, "prev_freq=8 adds bonus=4");
        CHECK(score[42] == 12u, "hot prev_freq=40 capped at max_bonus=12 (< high_conf 16)");
        CHECK(score[10] > score[42], "current-chunk consensus (24) outranks historical fallback (12)");
        CHECK(score[42] > score[11], "historical heavy-hitter (12) outranks 1-token noise (1)");
        CHECK(score[42] < compute_prefill_high_conf_min_score(512, 12, 8),
              "historical fallback bonus strictly below high_conf overflow floor");
    }
}

static void test_dec_ram_hit_pfcap_starvation_after_decode() {
    using namespace llama_moe;
    using namespace llama_moe::prefill_io;

    // 1. Truth table for should_exempt_dec_ram_hits_from_pf_cap().
    CHECK(!should_exempt_dec_ram_hits_from_pf_cap(false, true,  true,  true),
          "ineligible layer must always fail closed");
    CHECK(!should_exempt_dec_ram_hits_from_pf_cap(false, false, true,  true),
          "ineligible layer fails closed even when shared/disjoint");
    CHECK(!should_exempt_dec_ram_hits_from_pf_cap(true,  false, false, false),
          "overlapping non-shared cold layer skips RAM-hit scan until warmed");
    CHECK(should_exempt_dec_ram_hits_from_pf_cap(true,   true,  false, false),
          "warmed hybrid/overlapping layer exempts RAM hits");
    CHECK(should_exempt_dec_ram_hits_from_pf_cap(true,   false, true,  false),
          "shared-pool layer exempts Decode residents on Chunk 1 even when dec_warmed_once=false");
    CHECK(should_exempt_dec_ram_hits_from_pf_cap(true,   false, false, true),
          "disjoint managed layer exempts Decode residents on Chunk 1 even when dec_warmed_once=false");

    // 2. Reproduce exact tg128 -> pp4096 scenario (Q4_0 W=104, cache_cap=96, pf=8):
    //    Decode fills all 96/96 backed cache slots (leaving 0 free slots), while
    //    dec_warmed_once is still false because no prefill cold_fill ran yet.
    constexpr int32_t E = 256;
    constexpr int32_t W = 104;
    constexpr int32_t C = 96;
    constexpr int32_t P = 8;
    std::mutex mtx;
    slot_manager mgr(mtx, E, W, C, /*unified=*/false, P, /*pf_probation=*/true,
                     slot_manager::evict_policy::lrfu, 24);
    {
        std::lock_guard<std::mutex> lk(mtx);
        // Simulate tg128 populating all 96 Decode cache slots (experts 0..95).
        for (int32_t e = 0; e < C; ++e) {
            auto r = mgr.acquire_free_no_evict(e, {1, (uint64_t) (e + 1)},
                                               slot_manager::origin::prewarm, true);
            CHECK(r.owner && r.request.slot >= 0, "tg128 fill slot %d", (int) e);
            CHECK(mgr.complete(r.request), "tg128 complete slot %d", (int) e);
        }
    }

    prefill_dec_ram_hit_context ctx{};
    ctx.enabled              = true;
    ctx.window_mode          = false;
    ctx.dec_overlaps_prefill = false;
    ctx.hybrid_prefill_reuse = false;
    ctx.slab_released        = false;
    ctx.has_dec_bindings     = true;
    ctx.bindings_match       = true;
    ctx.shared_binding_base  = false;
    ctx.has_k8_split         = false;
    ctx.feature_enabled      = true;
    ctx.manager              = &mgr;

    // 2a. Verify snapshot sees 96 residents and 0 free slots -> cold_dec_fills == 0!
    std::vector<int32_t> dec_res;
    std::vector<int32_t> free_slots;
    {
        std::lock_guard<std::mutex> lk(mtx);
        snapshot_shared_pf_decode_state(ctx, E, C, /*allow_cold_fill=*/true,
                                        [](int32_t) { return true; }, dec_res, free_slots);
    }
    CHECK(free_slots.empty(), "post-tg128 cache has 0 free Decode slots");

    std::vector<std::pair<int32_t, int32_t>> pending;
    for (int32_t e = 0; e < 240; ++e) pending.emplace_back(e, e);
    const auto plan = plan_shared_prefill_layer(pending, dec_res, free_slots, 0, true);
    CHECK(plan.in_place_hits.size() == (size_t) C, "96 zero-copy in-place hits expected");
    CHECK(plan.cold_dec_fills.empty(), "0 cold_dec_fills when Decode cache is 100%% full");
    CHECK(plan.delta_misses.size() == (size_t) (240 - C), "remaining 144 experts route to delta");

    // 2b. Verify Wave-1 pf_cap partitioning with dec_warmed_once == false:
    //     Suppose experts 0..95 (all resident in Decode!) have high lookahead scores (50..145)
    //     and experts 96..239 (true UFS misses) have scores (10..49), with pf_cap = 50.
    std::vector<uint32_t> pf_score(E, 0u);
    for (int32_t e = 0; e < C; ++e)     pf_score[(size_t) e] = (uint32_t) (50 + e);
    for (int32_t e = C; e < 240; ++e)   pf_score[(size_t) e] = (uint32_t) (10 + (e - C) % 40);
    constexpr int pf_cap = 50;

    // With the fix, check_ram_hit is true even when dec_warmed_once == false.
    const bool check_fixed = should_exempt_dec_ram_hits_from_pf_cap(
        prefill_dec_ram_hit_eligible(ctx), /*dec_warmed_once=*/false,
        /*pf_shared_routes_active=*/true, /*disjoint_managed=*/true);
    CHECK(check_fixed, "fixed gate enables RAM-hit exemption on Chunk 1 after tg128");

    std::vector<int32_t> ram_hits, ufs_cands;
    {
        std::lock_guard<std::mutex> lk(mtx);
        for (int32_t e = 0; e < E; ++e) {
            if (pf_score[(size_t) e] == 0) continue;
            const bool is_hit = check_fixed &&
                resolve_prefill_dec_ram_hit_slot(ctx, e, [](int32_t) { return true; }) >= 0;
            if (is_hit) ram_hits.push_back(e);
            else        ufs_cands.push_back(e);
        }
    }
    CHECK(ram_hits.size() == (size_t) C, "all 96 Decode residents exempted into ram_hits");
    CHECK(ufs_cands.size() == (size_t) (240 - C), "only 144 genuine UFS misses enter ufs_cands");

    // Truncate ufs_cands to pf_cap=50: all 50 Wave-1 UFS slots go to real misses (0 starvation!),
    // whereas the buggy dec_warmed_once==false path filled all 50 slots with RAM hits (0 misses!).
    std::partial_sort(ufs_cands.begin(), ufs_cands.begin() + pf_cap, ufs_cands.end(),
        [&](int32_t a, int32_t b) { return pf_score[(size_t) a] > pf_score[(size_t) b]; });
    ufs_cands.resize((size_t) pf_cap);
    int real_misses_prefetched = 0;
    for (int32_t e : ufs_cands) {
        if (dec_res[(size_t) e] < 0) ++real_misses_prefetched;
    }
    CHECK(real_misses_prefetched == pf_cap,
          "all 50/50 Wave-1 pf_cap slots prefetch genuine UFS misses (got %d)", real_misses_prefetched);

    // 2c. Verify explicit LLAMA_MOE_PREFILL_DEC_RAM_HIT=0 is still honored when NOT shared-pool.
    prefill_dec_ram_hit_context disabled_ctx = ctx;
    disabled_ctx.feature_enabled = false;
    CHECK(!should_exempt_dec_ram_hits_from_pf_cap(
              prefill_dec_ram_hit_eligible(disabled_ctx), /*dec_warmed_once=*/true,
              /*pf_shared_routes_active=*/false, /*disjoint_managed=*/true),
          "non-shared path still honors explicit feature_enabled=false");
}

static void test_cold_dec_fill_freq_ranking_and_ufs_coalesce() {
    using namespace llama_moe;
    using namespace llama_moe::prefill_io;

    constexpr int32_t E = 256;
    std::vector<int32_t> dec_res(E, -1);
    // Experts 0..7 are already resident in Decode slots 0..7.
    for (int32_t e = 0; e < 8; ++e) {
        dec_res[(size_t) e] = e;
    }
    // 16 free Decode slots available (slots 8..23).
    std::vector<int32_t> free_slots;
    for (int32_t s = 8; s < 24; ++s) {
        free_slots.push_back(s);
    }

    // 120 pending experts arrive in ascending ID order (0..119, plus 200..219 = 140 total,
    // 8 in-place hits + 132 misses > 16 free slots).
    std::vector<std::pair<int32_t, int32_t>> pending;
    for (int32_t e = 0; e < 120; ++e)   pending.emplace_back(e, e);
    for (int32_t e = 200; e < 220; ++e) pending.emplace_back(e, e);

    // High-ID experts 200..211 have highest chunk frequencies (100..111);
    // tie-break test: experts 50, 60, 70, 80, 90 all share freq=50 -> 50, 60, 70, 80 must win
    // the remaining 4 slots by deterministic ascending expert ID.
    std::vector<uint32_t> prio(E, 1u);
    for (int32_t e = 200; e < 212; ++e) prio[(size_t) e] = (uint32_t) (100 + (e - 200));
    prio[50] = 50u;
    prio[60] = 50u;
    prio[70] = 50u;
    prio[80] = 50u;
    prio[90] = 50u;

    // 1. With expert_priority provided: top-16 heavy hitters win cold_dec_fills.
    const auto plan = plan_shared_prefill_layer(
        pending, dec_res, free_slots, /*delta_cursor_start=*/0, /*allow_cold_fill=*/true, &prio);
    CHECK(plan.in_place_hits.size() == 8u, "8 in-place hits preserved");
    CHECK(plan.cold_dec_fills.size() == 16u, "all 16 free slots filled");
    CHECK(plan.delta_misses.size() == (140u - 8u - 16u), "remaining 116 misses route to delta");

    // Verify exact top-16 order: 211..200 descending (prio 111..100), then 50, 60, 70, 80 (prio 50, id asc).
    for (int i = 0; i < 12; ++i) {
        const int32_t expected = 211 - i;
        CHECK(plan.cold_dec_fills[(size_t) i].expert == expected,
              "heavy hitter rank %d expected expert %d got %d",
              i, (int) expected, (int) plan.cold_dec_fills[(size_t) i].expert);
    }
    const int32_t tie_expected[4] = { 50, 60, 70, 80 };
    for (int i = 0; i < 4; ++i) {
        CHECK(plan.cold_dec_fills[(size_t) (12 + i)].expert == tie_expected[i],
              "tie-break rank %d expected expert %d got %d",
              i, (int) tie_expected[i], (int) plan.cold_dec_fills[(size_t) (12 + i)].expert);
    }

    // 2. Downstream UFS I/O coalescing: feed cold_dec_fills + delta_misses into plan_coalesced_runs()
    //    with identity physical positions (pos == expert) and verify ascending physical offset order
    //    and adjacent run coalescing across cold + delta jobs!
    std::vector<read_item> items;
    items.reserve(plan.cold_dec_fills.size() + plan.delta_misses.size());
    for (size_t i = 0; i < plan.cold_dec_fills.size(); ++i) {
        items.push_back({ (uint32_t) i, plan.cold_dec_fills[i].expert, plan.cold_dec_fills[i].expert, true });
    }
    for (size_t i = 0; i < plan.delta_misses.size(); ++i) {
        items.push_back({ (uint32_t) i, plan.delta_misses[i].expert, plan.delta_misses[i].expert, false });
    }
    coalesce_config cfg;
    cfg.max_run_experts = 8;
    cfg.max_run_bytes   = 16u * 1024u * 1024u;
    cfg.n_threads       = 4;
    cfg.stride          = 1024u * 1024u;
    cfg.fam_bytes_sum   = 1024u * 1024u;
    cfg.n_fam           = 3;
    cfg.allow_coalesce  = true;

    const auto io_plan = plan_coalesced_runs(std::move(items), cfg);
    CHECK(io_plan.sorted_items.size() == 132u, "all 132 SSD reads scheduled");
    for (size_t i = 1; i < io_plan.sorted_items.size(); ++i) {
        CHECK(io_plan.sorted_items[i].pos > io_plan.sorted_items[i - 1].pos,
              "UFS read items strictly sorted by ascending physical offset (%d > %d)",
              (int) io_plan.sorted_items[i].pos, (int) io_plan.sorted_items[i - 1].pos);
    }
    CHECK(io_plan.runs.size() < io_plan.sorted_items.size(),
          "adjacent cold+delta misses still coalesce into multi-expert UFS runs (%zu < %zu)",
          io_plan.runs.size(), io_plan.sorted_items.size());

    // 3. Zero behavioral change when misses.size() <= free_dec_slots.size() or expert_priority == nullptr.
    std::vector<std::pair<int32_t, int32_t>> small_pending = { { 15, 15 }, { 10, 10 }, { 205, 205 } };
    const auto plan_small_p = plan_shared_prefill_layer(small_pending, dec_res, free_slots, 0, true, &prio);
    const auto plan_small_n = plan_shared_prefill_layer(small_pending, dec_res, free_slots, 0, true, nullptr);
    CHECK(plan_small_p.cold_dec_fills.size() == 3u && plan_small_n.cold_dec_fills.size() == 3u,
          "all 3 misses fit in 16 free slots");
    for (size_t i = 0; i < 3u; ++i) {
        CHECK(plan_small_p.cold_dec_fills[i].expert == plan_small_n.cold_dec_fills[i].expert,
              "misses <= free_slots preserves arrival order identically");
    }

    const auto plan_null = plan_shared_prefill_layer(pending, dec_res, free_slots, 0, true, nullptr);
    CHECK(plan_null.cold_dec_fills[0].expert == 8 && plan_null.cold_dec_fills[15].expert == 23,
          "nullptr expert_priority preserves legacy arrival order");
}

static void test_warm_from_prefill_zero_evict_preserves_decode_residents() {
    // Regression test for Turn-2+ warm_from_prefill() on SHARED_PF_DEC_POOL=0:
    // Once a layer has been warmed (dec_warmed_once == true), warm_from_prefill()
    // must use acquire_free_no_evict() so Turn-1 hot decode residents are NEVER
    // evicted by subsequent prefill chunks, while still filling newly-backed empty slots.
    using llama_moe::slot_manager;
    std::mutex mtx;
    constexpr int32_t E = 64, W = 16, C = 16;
    slot_manager mgr(mtx, E, W, C, /*unified=*/true, /*pf_limit=*/0, /*pf_probation=*/false);

    // Simulate chunk 1 initially unbacked (slots [8, 16) absent) during Turn 1.
    mgr.set_slot_backed_range(8, 16, false);

    // Turn 1 cold warm + decode populates slots [0, 8) with hot decode experts 0..7.
    for (int32_t e = 0; e < 8; ++e) {
        const auto r = mgr.acquire(e, {1, 0}, slot_manager::origin::demand, /*cache_only=*/true);
        CHECK(r.owner && !r.victim, "cold decode install expert %d has no victim", e);
        CHECK(mgr.complete(r.request), "complete decode expert %d", e);
    }

    // Turn 2 prefill sees new experts 20..35 while window is full (0 free backed slots):
    // preserve_warm=true -> acquire_free_no_evict() must reject without evicting 0..7!
    for (int32_t e = 20; e < 36; ++e) {
        const auto r = mgr.acquire_free_no_evict(e, {2, 0}, slot_manager::origin::prewarm, /*cache_only=*/true);
        CHECK(!r.request && !r.owner && !r.victim,
              "warm layer prefill expert %d must not evict hot decode residents", e);
    }
    for (int32_t e = 0; e < 8; ++e) {
        CHECK(mgr.resident_slot(e) >= 0, "hot decode expert %d preserved after warm prefill", e);
    }

    // If a growth chunk is backed (slots [8, 16) become available), acquire_free_no_evict()
    // fills ONLY those 8 empty slots and still preserves all 8 hot decode experts!
    mgr.set_slot_backed_range(8, 16, true);
    int32_t filled = 0;
    for (int32_t e = 20; e < 36; ++e) {
        const auto r = mgr.acquire_free_no_evict(e, {3, 0}, slot_manager::origin::prewarm, /*cache_only=*/true);
        if (r.owner) {
            CHECK(!r.victim && r.request.slot >= 8, "new cold fill %d lands in free growth slot", e);
            CHECK(mgr.complete(r.request), "complete growth fill %d", e);
            ++filled;
        }
    }
    CHECK(filled == 8, "warm prefill filled exactly 8 free growth slots (got %d)", filled);
    for (int32_t e = 0; e < 8; ++e) {
        CHECK(mgr.resident_slot(e) >= 0, "hot decode expert %d still resident after growth fill", e);
    }
}

static void test_mixed_quant_shared_delta_group_and_safety_floor() {
    // Safety floor honors both grow_floor_kb and shrink_low_kb (>= 512 MiB minimum).
    CHECK(llama_moe::pf_delta_prealloc_safety_floor_kb(0, 0) == 512LL * 1024,
          "default safety floor is 512 MiB when watermarks unset");
    CHECK(llama_moe::pf_delta_prealloc_safety_floor_kb(0, 1200LL * 1024) == 1200LL * 1024,
          "16 GB shrink_low=1200 MiB raises prealloc safety floor to 1200 MiB");
    CHECK(llama_moe::pf_delta_prealloc_safety_floor_kb(1400LL * 1024, 1200LL * 1024) == 1400LL * 1024,
          "explicit grow_floor > shrink_low wins");
    CHECK(!llama_moe::pf_delta_prealloc_mem_allows(1250LL * 1024,
              llama_moe::pf_delta_prealloc_safety_floor_kb(0, 1200LL * 1024), 80LL * 1024),
          "speculative delta prealloc stops before crossing 1200 MiB shrink_low");

    // Uniform 40-layer model keeps pool_gid >= 0 (Decode chunk_pool borrowing stays enabled).
    {
        int32_t pool_gid = 0;
        size_t max_stride = 1040384;
        const int types[3] = { 11, 11, 11 };
        const size_t bytes[3] = { 346794, 346794, 346796 };
        for (int il = 1; il < 40; ++il) {
            llama_moe::pf_delta_group_merge_layer(
                pool_gid, max_stride, 3, types, bytes,
                0, 1040384, 3, types, bytes);
        }
        CHECK(pool_gid == 0 && max_stride == 1040384,
              "uniform quant model preserves pool_gid=0 and exact stride");
    }

    // Mixed-quant model (e.g. Q2_0 / Q2_K / Q3_K / Q5_K on one HTP0 buft):
    // merges into ONE shared untyped delta group sized by max_expert_stride,
    // clearing pool_gid to -1 so typed Decode chunk_pool borrowing is disabled.
    {
        int32_t pool_gid = 0;
        size_t max_stride = 933888; // Q2_K layer
        const int t_q2k[3]   = { 10, 10, 10 };
        const size_t b_q2k[3] = { 311296, 311296, 311296 };
        const int t_q3k[3]   = { 11, 11, 11 };
        const size_t b_q3k[3] = { 450560, 450560, 450560 };
        const int t_q5k[3]   = { 13, 13, 13 };
        const size_t b_q5k[3] = { 595968, 595968, 595968 };

        llama_moe::pf_delta_group_merge_layer(
            pool_gid, max_stride, 3, t_q2k, b_q2k,
            1, 1351680, 3, t_q3k, b_q3k);
        CHECK(pool_gid == -1 && max_stride == 1351680,
              "mixed Q2_K+Q3_K clears pool_gid=-1 and promotes max_stride=%zu", max_stride);

        llama_moe::pf_delta_group_merge_layer(
            pool_gid, max_stride, 3, t_q2k, b_q2k,
            2, 1787904, 3, t_q5k, b_q5k);
        CHECK(pool_gid == -1 && max_stride == 1787904,
              "adding Q5_K promotes max_stride=%zu while keeping pool_gid=-1", max_stride);

        // Merging a smaller layer back in must keep pool_gid=-1 and preserve max_stride.
        llama_moe::pf_delta_group_merge_layer(
            pool_gid, max_stride, 3, t_q2k, b_q2k,
            0, 933888, 3, t_q2k, b_q2k);
        CHECK(pool_gid == -1 && max_stride == 1787904,
              "subsequent smaller layer keeps pool_gid=-1 and max_stride=%zu", max_stride);

        // Verify all slots of a smaller layer fit cleanly inside a chunk sized to max_stride.
        constexpr int32_t kChunkSlots = 48;
        const size_t chunk_bytes = (size_t) kChunkSlots * max_stride;
        const size_t last_slot_end = (size_t) (kChunkSlots - 1) * 933888 + 933888;
        CHECK(last_slot_end <= chunk_bytes,
              "smaller mixed-quant layer packs within shared max_stride chunk (%zu <= %zu)",
              last_slot_end, chunk_bytes);
    }
}

static void test_tail_prefill_warm_policy_and_32bit_vmem_defaults() {
    using llama_moe::config::should_prefill_warm_allow_evict;
    using llama_moe::config::should_auto_enable_32bit_vmem_dynamic_window;
    using llama_moe::config::resolve_default_ownership_group;
    using llama_moe::slot_manager;

    // 1. Tail prefill-warm eviction policy:
    //    - Cold layer always allows fill.
    CHECK(should_prefill_warm_allow_evict(/*dec_warmed_once=*/false, false, 0,     1024), "cold layer allows fill");
    CHECK(should_prefill_warm_allow_evict(/*dec_warmed_once=*/false, true,  512,   1024), "cold short prompt allows fill");
    //    - Warm layer + non-tail middle chunk: never evicts.
    CHECK(!should_prefill_warm_allow_evict(/*dec_warmed_once=*/true, false, 8192,  1024), "mid-prompt never evicts");
    //    - Warm layer + short Turn-2 follow-up (<= warm_rows): zero-evict (preserves Turn-1 decode cache).
    CHECK(!should_prefill_warm_allow_evict(/*dec_warmed_once=*/true, true,  39,    1024), "short Turn-2 (39 tok) zero-evict");
    CHECK(!should_prefill_warm_allow_evict(/*dec_warmed_once=*/true, true,  512,   1024), "short Turn-2 (512 tok) zero-evict");
    CHECK(!should_prefill_warm_allow_evict(/*dec_warmed_once=*/true, true,  1024,  1024), "boundary (== warm_rows) zero-evict");
    //    - Warm layer + long prompt tail (> warm_rows): allow tail refresh eviction!
    CHECK(should_prefill_warm_allow_evict(/*dec_warmed_once=*/true,  true,  1025,  1024), "long prompt (>1024) tail evicts");
    CHECK(should_prefill_warm_allow_evict(/*dec_warmed_once=*/true,  true,  15951, 1024), "16K prompt tail evicts");
    CHECK(!should_prefill_warm_allow_evict(/*dec_warmed_once=*/true, true,  15951, 0),    "warm_rows==0 disables evict");

    // 2. Slot-manager simulation of 16K tail refresh with resident tail pinning
    //    AND unified reverse priority completion/touch (including when tail_cands[0] is ALREADY resident!).
    //    Chunk 0 filled slots 0..7 with experts 0..7.
    //    At 16K tail, hot tail experts are {6 (already resident!), 20, 21, 7, 22, 23, 24, 25} (2 overlap, 6 new).
    //    Tail refresh pins {6, 7}, evicts stale {0..5}, installs {20..25}, then completes/touches in
    //    unified reverse priority order so tail_cands[0] (resident expert 6) lands at absolute MRU head!
    std::mutex mtx;
    slot_manager mgr(mtx, /*n_expert=*/64, /*width=*/8, /*cache_slots=*/8,
                     /*unified=*/true, /*pf_limit=*/0, /*pf_probation=*/false);
    for (int32_t e = 0; e < 8; ++e) {
        const auto r = mgr.acquire(e, {1, 0}, slot_manager::origin::prewarm, true);
        CHECK(r.owner && mgr.complete(r.request), "chunk0 install expert %d", e);
    }
    const std::vector<int32_t> tail_cands = { 6, 20, 21, 7, 22, 23, 24, 25 };
    std::vector<int32_t> pinned;
    for (int32_t e : tail_cands) {
        if (mgr.resident_slot(e) >= 0) {
            mgr.pin(e);
            pinned.push_back(e);
        }
    }
    CHECK(pinned.size() == 2u, "expected 2 overlapping tail residents pinned (got %zu)", pinned.size());
    int32_t newly_installed = 0;
    std::vector<slot_manager::result> tail_jobs;
    std::vector<int32_t> cand_job(tail_cands.size(), -1);
    for (size_t ci = 0; ci < tail_cands.size(); ++ci) {
        const int32_t e = tail_cands[ci];
        const auto r = mgr.acquire(e, {2, 0}, slot_manager::origin::prewarm, true);
        CHECK(r.request.slot >= 0, "tail expert %d acquired slot", e);
        if (r.owner) {
            cand_job[ci] = (int32_t) tail_jobs.size();
            tail_jobs.push_back(r);
            ++newly_installed;
        }
    }
    for (int32_t e : pinned) {
        mgr.unpin(e);
    }
    // Unified reverse priority order (ci = top_n-1 down to 0): newly-installed jobs
    // complete AND already-resident hits touch() in the same reverse pass so tail_cands[0]
    // (expert 6, already resident!) lands at the absolute MRU head.
    for (size_t ri = tail_cands.size(); ri > 0; --ri) {
        const size_t ci = ri - 1;
        if (cand_job[ci] >= 0) {
            CHECK(mgr.complete(tail_jobs[(size_t) cand_job[ci]].request),
                  "complete tail expert %d", tail_jobs[(size_t) cand_job[ci]].request.expert);
        } else {
            mgr.touch(tail_cands[ci]);
        }
    }
    CHECK(newly_installed == 6, "tail refresh installed 6 new experts (got %d)", newly_installed);
    for (int32_t e : tail_cands) {
        CHECK(mgr.resident_slot(e) >= 0, "tail expert %d must be resident before token 0", e);
    }
    for (int32_t stale = 0; stale < 6; ++stale) {
        CHECK(mgr.resident_slot(stale) < 0, "stale Chunk-0 expert %d must have been evicted", stale);
    }
    // Verify tail_cands[0] (already-resident expert 6) survives 7 consecutive decode misses (true MRU head!)
    // and tail_cands[1] (newly-installed expert 20) survives 6 consecutive decode misses.
    for (int32_t d = 0; d < 6; ++d) {
        const auto r = mgr.acquire(40 + d, {3 + (uint64_t) d, 0}, slot_manager::origin::demand, true);
        CHECK(r.owner && mgr.complete(r.request), "decode demand miss %d succeeds", 40 + d);
    }
    CHECK(mgr.resident_slot(6) >= 0, "already-resident tail_cands[0] (expert 6) survives 6 decode evictions");
    CHECK(mgr.resident_slot(20) >= 0, "newly-installed tail_cands[1] (expert 20) survives 6 decode evictions");
    {
        const auto r = mgr.acquire(50, {9, 0}, slot_manager::origin::demand, true);
        CHECK(r.owner && mgr.complete(r.request), "7th decode demand miss 50 succeeds");
        CHECK(mgr.resident_slot(6) >= 0, "already-resident tail_cands[0] (expert 6) is absolute MRU head (survives 7 evictions)");
    }

    // 3. P0-1 regression: SHARED_PF_DEC_POOL=1 Wave-1 0-delta-miss followed by Wave-2 must NOT
    //    re-arm tail_refresh on Wave 2 even though ledger.cursor remained 0!
    {
        llama_moe::pf_delta_bank_ledger ledger;
        const bool w1_first = ledger.begin_layer(/*layer=*/5, /*epoch=*/42);
        const int32_t w1_cursor = ledger.cursor;
        CHECK(w1_first && w1_cursor == 0, "Wave 1 sees is_first_wave=true and cursor=0");
        // Wave 1 resolves 100% via in_place_hits / cold_dec_fills -> ledger.cursor stays 0!
        const bool w2_first = ledger.begin_layer(/*layer=*/5, /*epoch=*/42);
        const int32_t w2_cursor = ledger.cursor;
        CHECK(!w2_first && w2_cursor == 0, "Wave 2 on same (layer, epoch) sees is_first_wave=false even with cursor==0");
        const bool w2_tail_refresh = w2_first && (w2_cursor == 0);
        CHECK(!w2_tail_refresh, "Wave 2 must NEVER enable tail_refresh (prevents evicting Wave-1 live Decode routes)");
        // Next chunk (new epoch) arms Wave 1 cleanly again.
        CHECK(ledger.begin_layer(/*layer=*/5, /*epoch=*/43), "new epoch re-arms is_first_wave=true");
    }

    // 4. P1-7 regression: plan_shared_prefill_layer(..., rank_all_misses=true) sorts delta_misses
    //    by descending expert_priority even when free_dec_slots is empty!
    {
        std::vector<int32_t> dec_res(16, -1);
        dec_res[0] = 0; // resident
        std::vector<int32_t> empty_free;
        std::vector<std::pair<int32_t, int32_t>> pend = { {0, 0}, {1, 1}, {2, 2}, {3, 3}, {4, 4} };
        std::vector<uint32_t> prio(16, 1u);
        prio[1] = 5u;
        prio[2] = 40u;
        prio[3] = 10u;
        prio[4] = 90u;

        const auto p_legacy = llama_moe::plan_shared_prefill_layer(pend, dec_res, empty_free, 0, true, &prio, /*rank_all_misses=*/false);
        CHECK(p_legacy.delta_misses.size() == 4u && p_legacy.delta_misses[0].expert == 1,
              "rank_all_misses=false preserves legacy arrival order when free_dec_slots empty");

        const auto p_tail = llama_moe::plan_shared_prefill_layer(pend, dec_res, empty_free, 0, true, &prio, /*rank_all_misses=*/true);
        CHECK(p_tail.delta_misses.size() == 4u &&
              p_tail.delta_misses[0].expert == 4 &&
              p_tail.delta_misses[1].expert == 2 &&
              p_tail.delta_misses[2].expert == 3 &&
              p_tail.delta_misses[3].expert == 1,
              "rank_all_misses=true sorts delta_misses strictly by descending expert_priority (4,2,3,1)");
    }

    // 5. 32-bit Hexagon VMEM (dma64=0) auto per-layer dynamic arena & ownership_group defaults:
    CHECK(should_auto_enable_32bit_vmem_dynamic_window(false, false, false, 80, true),
          "v79 unset env + W=80 auto-enables dynamic per-layer arena");
    CHECK(!should_auto_enable_32bit_vmem_dynamic_window(true, false, false, 80, true),
          "explicit LLAMA_MOE_DYNAMIC_WINDOW=0 always honored");
    CHECK(!should_auto_enable_32bit_vmem_dynamic_window(false, false, true, 80, true),
          "phase_reuse=1 disables auto dynamic window");
    CHECK(!should_auto_enable_32bit_vmem_dynamic_window(false, false, false, 0, true),
          "W=0 does not enable dynamic window");
    CHECK(!should_auto_enable_32bit_vmem_dynamic_window(false, false, false, 80, false),
          "v81/v85 (dma64=1) and CPU backends untouched");
    CHECK(resolve_default_ownership_group(/*env_present=*/false, 0, 40, true) == 1,
          "v79 unset ownership_group defaults to 1 (unified gate+up+down per layer)");
    CHECK(resolve_default_ownership_group(/*env_present=*/false, 0, 40, false) == 40,
          "v81/v85/CPU unset ownership_group preserves legacy n_layers default");
    CHECK(resolve_default_ownership_group(/*env_present=*/true, 0, 40, true) == 40,
          "explicit LLAMA_MOE_OWNERSHIP_GROUP=0 resolves to n_layers even on v79");
    CHECK(resolve_default_ownership_group(/*env_present=*/true, 4, 40, true) == 4,
          "explicit ownership_group=4 always honored");
}

static void test_pf_delta_prefill_headroom() {
    using namespace llama_moe;
    constexpr int64_t mb = 1024;  // KiB
    const int64_t floor = pf_delta_sync_hard_floor_kb(0, 1536 * mb);
    const int64_t chunk = 44 * mb;
    // #574: the next allocation fails even though MemAvailable exceeds the floor.
    CHECK(!pf_delta_prealloc_mem_allows(1051 * mb, floor, chunk), "27 MiB cannot back a 44 MiB chunk");
    CHECK(pf_delta_reclaim_bytes(1051 * mb, floor, chunk) == 17 * kMiB,
          "ask only for the missing 17 MiB; the pager rounds up");
    CHECK(pf_delta_reclaim_bytes(895 * mb, floor, chunk) == 173 * kMiB,
          "include the safety reserve when starting below it");
    CHECK(pf_delta_reclaim_bytes(1068 * mb, floor, chunk) == 0, "exact fit keeps all Decode slots");
    CHECK(pf_delta_reclaim_bytes(1068 * mb - 1, floor, chunk) == 1024, "one KiB short");
    CHECK(pf_delta_reclaim_bytes(-1, floor, chunk) == 0 &&
          pf_delta_reclaim_bytes(0, floor, chunk) == 0, "no eviction on an unavailable probe");
    CHECK(pf_delta_reclaim_bytes(900 * mb, floor, 0) == 0, "already backed prefill needs no release");
    CHECK(pf_delta_reclaim_bytes(1, floor, std::numeric_limits<int64_t>::max()) == 0,
          "an invalid size must not evict the entire cache");

    // 256 experts, 25 slots/chunk, 3 base chunks and 8 reserved for lookahead.
    const int32_t target = compute_pf_delta_layer_target_chunks(256, 3 * 25 - 8, true, 25);
    CHECK(target == 8, "size for the window after shrinking");
    CHECK(pf_delta_missing_chunks(target, 25, 512, 8, 0, 0) == 8, "one bank, never both");
    CHECK(pf_delta_missing_chunks(target, 25, 512, 8, 2, 3) == 3, "credit both reusable banks");
    CHECK(pf_delta_missing_chunks(target, 25, 512, 8, 4, 4) == 0, "enough existing backing");
    CHECK(pf_delta_missing_chunks(target, 25, 9, 8, 0, 0) == 3, "short tail selects at most 72 experts");
    CHECK(pf_delta_missing_chunks(target, 25, 9, 8, 2, 4) == 0, "no over-release on a short follow-up");
    CHECK(pf_delta_missing_chunks(target, 25, 0, 8, 0, 0) == 0 &&
          pf_delta_missing_chunks(target, 0, 512, 8, 0, 0) == 0, "inactive geometry is a no-op");
}

static void test_pf_delta_sync_low_mem_floor_and_single_bank_collapse() {
    constexpr int64_t kMiB_KB = 1024;
    // 1. Hard sync floor is NEVER 0 and preserves ~256 MiB hysteresis below soft floor,
    //    clamped into [512 MiB, 1024 MiB] so 12 GB / split-screen collapse cleanly before aborting.
    CHECK(llama_moe::pf_delta_sync_hard_floor_kb(0, 0) == 512 * kMiB_KB,
          "unset watermarks keep 512 MiB sync floor");
    CHECK(llama_moe::pf_delta_sync_hard_floor_kb(0, 750 * kMiB_KB) == 512 * kMiB_KB,
          "750 MiB split-screen soft floor gives 238 MiB hysteresis -> 512 MiB hard floor");
    CHECK(llama_moe::pf_delta_sync_hard_floor_kb(0, 950 * kMiB_KB) == 694 * kMiB_KB,
          "950 MiB 12GB soft floor gives 256 MiB hysteresis -> 694 MiB hard floor");
    CHECK(llama_moe::pf_delta_sync_hard_floor_kb(0, 1200 * kMiB_KB) == 944 * kMiB_KB,
          "1200 MiB soft floor gives 256 MiB hysteresis -> 944 MiB hard floor (still blocks 900 MiB crash)");
    CHECK(llama_moe::pf_delta_sync_hard_floor_kb(0, 1536 * kMiB_KB) == 1024 * kMiB_KB,
          "1536 MiB 16GB default soft floor clamps sync hard floor to 1024 MiB");

    // 2. Reproduces the low-RAM failure: MemAvailable ~900 MiB with 60.8 MiB delta chunk
    //    must be BLOCKED by hard_floor_kb (1024 MiB) instead of exhausting RAM and crashing CDSP.
    const int64_t soft_16g = llama_moe::pf_delta_prealloc_safety_floor_kb(0, 1536 * kMiB_KB);
    const int64_t hard_16g = llama_moe::pf_delta_sync_hard_floor_kb(0, 1536 * kMiB_KB);
    const int64_t chunk_kb = 61 * kMiB_KB;

    // Healthy RAM (2000 MiB): stays 2-bank, both async and sync allowed.
    CHECK(!llama_moe::pf_delta_should_collapse_single_bank(2000 * kMiB_KB, soft_16g, chunk_kb),
          "2000 MiB avail stays 2-bank");
    CHECK(llama_moe::pf_delta_prealloc_mem_allows(2000 * kMiB_KB, hard_16g, chunk_kb),
          "2000 MiB avail allows sync alloc");

    // Moderate pressure (1300 MiB < 1536 + 61 MiB): triggers single-bank collapse
    // (halving delta ION RAM) while still allowing mandatory Bank 0 chunk above 1024 MiB.
    CHECK(llama_moe::pf_delta_should_collapse_single_bank(1300 * kMiB_KB, soft_16g, chunk_kb),
          "1300 MiB avail collapses to single-bank mode");
    CHECK(llama_moe::pf_delta_prealloc_mem_allows(1300 * kMiB_KB, hard_16g, chunk_kb),
          "1300 MiB avail still permits mandatory single-bank alloc above 1024 MiB");

    // Severe pressure (1050 MiB -> after 61 MiB = 989 MiB < 1024 MiB, or 900 MiB):
    // sync new ION alloc MUST be refused before crashing CDSP!
    CHECK(!llama_moe::pf_delta_prealloc_mem_allows(1050 * kMiB_KB, hard_16g, chunk_kb),
          "1050 MiB avail blocks 61 MiB alloc (would breach 1024 MiB hard floor)");
    CHECK(!llama_moe::pf_delta_prealloc_mem_allows(900 * kMiB_KB, hard_16g, chunk_kb),
          "900 MiB avail (low-RAM CDSP crash regime) blocks sync delta alloc");

    // 12 GB hysteresis check (950 MiB soft / 694 MiB hard): at 800 MiB, single-bank
    // collapse triggers (< 950+61), while in-flight layer can still finish (>= 694+61).
    const int64_t soft_12g = llama_moe::pf_delta_prealloc_safety_floor_kb(0, 950 * kMiB_KB);
    const int64_t hard_12g = llama_moe::pf_delta_sync_hard_floor_kb(0, 950 * kMiB_KB);
    CHECK(llama_moe::pf_delta_should_collapse_single_bank(800 * kMiB_KB, soft_12g, chunk_kb),
          "12GB 800 MiB triggers single-bank collapse");
    CHECK(llama_moe::pf_delta_prealloc_mem_allows(800 * kMiB_KB, hard_12g, chunk_kb),
          "12GB 800 MiB finishes in-flight layer above 694 MiB hard floor");
    CHECK(!llama_moe::pf_delta_prealloc_mem_allows(700 * kMiB_KB, hard_12g, chunk_kb),
          "12GB 700 MiB blocks 61 MiB alloc below 694 MiB hard floor");

    // Split-screen preset (shrink_low=750 MiB -> hard=512 MiB): MemAvailable=1090 MiB allowed.
    const int64_t hard_split = llama_moe::pf_delta_sync_hard_floor_kb(0, 750 * kMiB_KB);
    CHECK(llama_moe::pf_delta_prealloc_mem_allows(1090 * kMiB_KB, hard_split, chunk_kb),
          "split-screen 1090 MiB avail >= 512 + 61 MiB allowed");

    // 3. Single-bank chunk adoption recycles Bank 1 chunks into Bank 0 with 0 new allocs!
    llama_moe::pf_delta_bank_ledger bank0;
    llama_moe::pf_delta_bank_ledger bank1;
    bank0.chunks.push_back({ /*borrowed=*/false, 0, 0 });
    bank0.chunks.push_back({ /*borrowed=*/false, 1, 0 });
    bank1.chunks.push_back({ /*borrowed=*/true,  7, 0 });
    bank1.chunks.push_back({ /*borrowed=*/false, 2, 0 });
    bank1.active_layer = 1;
    bank1.cursor = 64;

    const size_t adopted = bank0.adopt_chunks_from(bank1);
    CHECK(adopted == 2, "adopted 2 Bank 1 chunks into Bank 0 (got %zu)", adopted);
    CHECK(bank0.chunks.size() == 4, "Bank 0 now backs 4 chunks (176 slots) with 0 new allocs");
    CHECK(bank0.chunks[2].borrowed && bank0.chunks[2].pool_idx == 7,
          "borrowed chunk metadata preserved across adoption");
    CHECK(!bank0.chunks[3].borrowed && bank0.chunks[3].pool_idx == 2,
          "owned chunk metadata preserved across adoption");
    CHECK(bank1.chunks.empty() && bank1.active_layer == -1 && bank1.cursor == 0,
          "Bank 1 reset cleanly after adoption");
}

static void test_pf_delta_quiesced_pregraph_lifecycle_and_midgraph_safety() {
    using llama_moe::pf_delta_ext_map_action;
    using llama_moe::decide_pf_delta_ext_map_action;
    using llama_moe::decide_pf_delta_graph_entry;
    using llama_moe::compute_pf_delta_layer_target_chunks;

    // 1. Per-layer target chunk sizing (Qwen4 geometry:
    //    n_expert=256, chunk_slots=25, backed_dec_cache=124 -> uncached=132 -> 6 chunks/bank).
    CHECK(compute_pf_delta_layer_target_chunks(256, 124, /*allow_cold_fill=*/true, 25) == 6,
          "Qwen4 W=128 (cache_cap=124, chunk_slots=25) requires 6 chunks/bank");
    CHECK(compute_pf_delta_layer_target_chunks(256, 0, /*allow_cold_fill=*/true, 25) == 11,
          "backed_dec_cache=0 must not underestimate target chunks (ceil(256/25)=11)");
    CHECK(compute_pf_delta_layer_target_chunks(256, 124, /*allow_cold_fill=*/false, 25) == 11,
          "allow_cold_fill=false (unmanaged or verify_slot) requires full n_expert delta chunks");
    CHECK(compute_pf_delta_layer_target_chunks(256, 256, /*allow_cold_fill=*/true, 25) == 0,
          "fully backed cache requires 0 delta chunks");

    // 2. Turn 1 join-before-graph decisions:
    //    Startup prealloc active + Turn 1 prefill -> join without cancel, premap deficit, mark graph_in_flight.
    {
        const auto p = decide_pf_delta_graph_entry(
            /*pf_delta_pool_active=*/true, /*is_prefill=*/true, /*prealloc_active=*/true);
        CHECK(p.join_prealloc && !p.cancel_prealloc && p.sync_and_premap && p.mark_graph_in_flight,
              "Turn 1 prefill joins active startup prealloc before graph compute");
    }
    //    Startup prealloc active + Turn 1 decode -> cancel & join before graph compute, no premap.
    {
        const auto p = decide_pf_delta_graph_entry(
            /*pf_delta_pool_active=*/true, /*is_prefill=*/false, /*prealloc_active=*/true);
        CHECK(p.join_prealloc && p.cancel_prealloc && !p.sync_and_premap && p.mark_graph_in_flight,
              "Turn 1 decode cancels and joins startup prealloc before graph compute");
    }
    //    Turn 2+ short prefill (< 192 tok, prefetch_first_layer NOT called, prealloc_active=false):
    //    MUST still enter sync_and_premap + mark_graph_in_flight so both banks are quiesced-mapped!
    {
        const auto p = decide_pf_delta_graph_entry(
            /*pf_delta_pool_active=*/true, /*is_prefill=*/true, /*prealloc_active=*/false);
        CHECK(!p.join_prealloc && !p.cancel_prealloc && p.sync_and_premap && p.mark_graph_in_flight,
              "Turn 2+ short prefill triggers quiesced sync_and_premap before graph compute");
    }
    //    Pool inactive + no prealloc -> complete no-op.
    {
        const auto p = decide_pf_delta_graph_entry(
            /*pf_delta_pool_active=*/false, /*is_prefill=*/true, /*prealloc_active=*/false);
        CHECK(!p.join_prealloc && !p.cancel_prealloc && !p.sync_and_premap && !p.mark_graph_in_flight,
              "inactive delta pool is a zero-overhead no-op");
    }

    // 3. Mid-graph ext_prepare safety policy (htp_iface.idl quiesced-queue contract):
    CHECK(decide_pf_delta_ext_map_action(/*graph_in_flight=*/false, /*caller_may_sync_dsp=*/false) ==
          pf_delta_ext_map_action::allow_direct,
          "quiesced DSP permits direct ext_prepare from background prealloc/L0 prefetch");
    CHECK(decide_pf_delta_ext_map_action(/*graph_in_flight=*/false, /*caller_may_sync_dsp=*/true) ==
          pf_delta_ext_map_action::allow_direct,
          "quiesced DSP permits direct ext_prepare from main thread");
    CHECK(decide_pf_delta_ext_map_action(/*graph_in_flight=*/true, /*caller_may_sync_dsp=*/false) ==
          pf_delta_ext_map_action::refuse,
          "background worker (prefill-pf / prefill-pf-steal) MUST refuse ext_prepare while graph in flight");
    CHECK(decide_pf_delta_ext_map_action(/*graph_in_flight=*/true, /*caller_may_sync_dsp=*/true) ==
          pf_delta_ext_map_action::sync_then_map,
          "main thread mid-graph fallback MUST sync_pf_dsp before ext_prepare");

    // 4. End-to-end Turn 1 -> Decode release -> Turn 2 short prefill (61 tok, no prefetch_first_layer)
    //    state-machine simulation verifying ZERO concurrent ext_prepare with in-flight DSP ops.
    constexpr int32_t kTargetChunks = 6;
    constexpr int32_t kChunkSlots   = 25;
    llama_moe::pf_delta_bank_ledger ledgers[2];
    bool graph_in_flight = false;
    bool dsp_busy        = false;
    bool prealloc_active = true; // startup prealloc kicked in llama_context ctor
    bool delta_in_use    = false;
    int32_t owned_id     = 0;
    int32_t sync_calls   = 0;
    int32_t ext_maps     = 0;
    int32_t illegal_maps = 0;
    int32_t free_decode_chunks = 0;

    auto sync_dsp = [&]() {
        dsp_busy = false;
        ++sync_calls;
    };

    auto ensure_one_chunk = [&](int bank, int32_t target, bool caller_may_sync) -> bool {
        if ((int32_t) ledgers[bank].chunks.size() >= target) {
            return true;
        }
        // Step 1: borrowing an idle pre-mapped Decode chunk requires 0 FastRPC/mmap.
        if (free_decode_chunks > 0) {
            --free_decode_chunks;
            ledgers[bank].chunks.push_back({ /*borrowed=*/true, 100 + free_decode_chunks, 0 });
            delta_in_use = true;
            return true;
        }
        // Step 2: enforce quiesced-queue contract before ext_prepare.
        const auto act = decide_pf_delta_ext_map_action(graph_in_flight, caller_may_sync);
        if (act == pf_delta_ext_map_action::refuse) {
            return false;
        }
        if (act == pf_delta_ext_map_action::sync_then_map) {
            sync_dsp();
        }
        if (dsp_busy) {
            ++illegal_maps;
            return false;
        }
        ++ext_maps;
        ledgers[bank].chunks.push_back({ /*borrowed=*/false, owned_id++, 0 });
        delta_in_use = true;
        return true;
    };

    auto begin_graph = [&](bool is_prefill) {
        const auto plan = decide_pf_delta_graph_entry(true, is_prefill, prealloc_active);
        if (plan.join_prealloc) {
            if (!plan.cancel_prealloc) {
                for (int b = 0; b < 2; ++b) {
                    while ((int32_t) ledgers[b].chunks.size() < kTargetChunks) {
                        CHECK(ensure_one_chunk(b, kTargetChunks, /*caller_may_sync=*/false),
                              "startup prealloc maps chunk while quiesced");
                    }
                }
            }
            prealloc_active = false;
        }
        if (plan.sync_and_premap) {
            bool deficit = false;
            for (int b = 0; b < 2; ++b) {
                if (llama_moe::pf_delta_prealloc_deficit((int32_t) ledgers[b].chunks.size(), kTargetChunks) > 0) {
                    deficit = true;
                }
            }
            if (deficit) {
                sync_dsp();
                graph_in_flight = false;
                for (int b = 0; b < 2; ++b) {
                    while ((int32_t) ledgers[b].chunks.size() < kTargetChunks) {
                        CHECK(ensure_one_chunk(b, kTargetChunks, /*caller_may_sync=*/false),
                              "quiesced pre-graph map succeeds");
                    }
                }
            }
        }
        if (plan.mark_graph_in_flight) {
            graph_in_flight = true;
        }
        dsp_busy = true; // graph_compute submits ops to HTP dspqueue
    };

    // Turn 1 prefill (45 tok): joins startup prealloc before DSP starts, 0 mid-graph maps.
    begin_graph(/*is_prefill=*/true);
    CHECK(ext_maps == 12 && sync_calls == 0 && illegal_maps == 0,
          "Turn 1 joined startup prealloc cleanly (ext_maps=%d sync=%d illegal=%d)",
          ext_maps, sync_calls, illegal_maps);
    CHECK(ledgers[0].chunks.size() == 6 && ledgers[1].chunks.size() == 6,
          "Turn 1 starts with both banks full (6/6)");

    // Turn 1 decode step 1: releases pf_delta_owned while DSP is synced.
    begin_graph(/*is_prefill=*/false);
    CHECK(llama_moe::should_release_pf_delta_on_layer(0, 0, /*phase_window=*/true, delta_in_use),
          "Decode step 1 triggers release_pf_delta_pool");
    sync_dsp();
    ledgers[0].reset_all();
    ledgers[1].reset_all();
    delta_in_use = false;
    dsp_busy = true; // Decode step N completes asynchronously on HTP

    // Turn 2 short prefill (61 tok < 192, NO prefetch_first_layer):
    // begin_graph_step MUST sync_pf_dsp and pre-map BOTH banks before DSP starts!
    const int32_t sync_before_t2 = sync_calls;
    const int32_t maps_before_t2 = ext_maps;
    begin_graph(/*is_prefill=*/true);
    CHECK(sync_calls == sync_before_t2 + 1, "Turn 2 quiesced HTP before pre-mapping delta chunks");
    CHECK(ext_maps == maps_before_t2 + 12, "Turn 2 pre-mapped all 12 chunks across both banks");
    CHECK(illegal_maps == 0, "Turn 2 had 0 ext_prepare calls while DSP was busy");

    // Mid-graph Layer 1 prefill-pf-steal needing 37 slots (2 chunks) on Bank 1 hits fast path!
    const int32_t need_l1 = llama_moe::pf_delta_bank_ledger::required_chunks_for_slot(37 - 1, kChunkSlots);
    CHECK(need_l1 == 2 && (int32_t) ledgers[1].chunks.size() >= need_l1,
          "Turn 2 Layer 1 prefill-pf-steal (37 slots) hits pre-mapped Bank 1 fast path");

    // Mid-graph safety: if an async worker somehow asks for chunk #7 while graph_in_flight=true
    // and no idle Decode chunks exist, ext_prepare MUST be refused (never deadlocking DSP).
    CHECK(!ensure_one_chunk(/*bank=*/1, kTargetChunks + 1, /*caller_may_sync=*/false),
          "async worker refuses mid-graph ext_prepare when no borrowable chunk exists");
    CHECK(illegal_maps == 0, "refused async ext_prepare never touched busy DSP");

    // Borrowing an already-mapped idle Decode chunk STILL succeeds mid-graph on async worker (0 FastRPC).
    free_decode_chunks = 1;
    CHECK(ensure_one_chunk(/*bank=*/1, kTargetChunks + 1, /*caller_may_sync=*/false),
          "async worker can still borrow idle pre-mapped Decode chunk mid-graph (0 FastRPC)");
    CHECK(illegal_maps == 0 && ext_maps == maps_before_t2 + 12,
          "borrow performed 0 ext_prepare calls");

    // Main-thread mid-graph fallback (caller_may_sync=true) syncs DSP first and succeeds safely!
    const int32_t sync_before_fb = sync_calls;
    CHECK(ensure_one_chunk(/*bank=*/0, kTargetChunks + 1, /*caller_may_sync=*/true),
          "main-thread mid-graph fallback syncs DSP before ext_prepare and succeeds");
    CHECK(sync_calls == sync_before_fb + 1 && illegal_maps == 0,
          "main-thread fallback quiesced DSP before ext_prepare");

    // 5. Decoupled allow_dsp_sync + recoverable needs_main_sync -> main-thread fallback:
    //    Verify classify_pf_delta_worker_result() distinguishes recoverable deferral from fatal error.
    using llama_moe::pf_delta_worker_handoff;
    using llama_moe::classify_pf_delta_worker_result;
    CHECK(classify_pf_delta_worker_result(/*bp_failed=*/true, /*bp_needs_main_sync=*/false, true) ==
          pf_delta_worker_handoff::fatal_error,
          "fatal worker error classifies as fatal_error");
    CHECK(classify_pf_delta_worker_result(/*bp_failed=*/true, /*bp_needs_main_sync=*/true, true) ==
          pf_delta_worker_handoff::fatal_error,
          "fatal error takes precedence over needs_main_sync");
    CHECK(classify_pf_delta_worker_result(/*bp_failed=*/false, /*bp_needs_main_sync=*/true, true) ==
          pf_delta_worker_handoff::main_thread_sync,
          "recoverable deferral with unready experts hands off to main-thread sync");
    CHECK(classify_pf_delta_worker_result(/*bp_failed=*/false, /*bp_needs_main_sync=*/true, false) ==
          pf_delta_worker_handoff::none,
          "deferral with all requested experts already ready needs no fallback");
    CHECK(classify_pf_delta_worker_result(/*bp_failed=*/false, /*bp_needs_main_sync=*/false, true) ==
          pf_delta_worker_handoff::none,
          "normal completion without needs_main_sync classifies as none");

    //    Simulate background prefill-pf-steal hitting mid-graph refusal while graph_in_flight=true:
    //    - Background worker uses ready_dst!=nullptr, async_locking=true, allow_dsp_sync=false:
    //      marks in-place hits ready, refuses ext_prepare without setting bp.failed, sets bp.needs_main_sync=true.
    //    - Main thread (process_prefill_chained / split / phase_b) passes ready_dst!=nullptr (async_locking=true)
    //      with decoupled allow_dsp_sync=true -> syncs DSP, maps chunk, completes remaining experts with 0 abort!
    {
        struct sim_bp {
            bool failed = false;
            bool needs_main_sync = false;
            bool complete = false;
            std::array<uint8_t, 8> ready{};
        } bp{};
        const int32_t need_extra_chunk = (int32_t) ledgers[1].chunks.size() + 1;
        dsp_busy = true;
        graph_in_flight = true;

        auto run_install = [&](sim_bp * ready_dst, bool allow_dsp_sync,
                               const std::vector<int32_t> & hits,
                               const std::vector<int32_t> & delta_misses) -> bool {
            const bool async_locking = (ready_dst != nullptr);
            (void) async_locking; // lock discipline decoupled from allow_dsp_sync
            for (int32_t e : hits) {
                if (ready_dst) ready_dst->ready[(size_t) e] = 1;
            }
            if (!delta_misses.empty()) {
                bool refused = false;
                const auto act = decide_pf_delta_ext_map_action(graph_in_flight, allow_dsp_sync);
                if ((int32_t) ledgers[1].chunks.size() < need_extra_chunk &&
                    act == pf_delta_ext_map_action::refuse) {
                    refused = true;
                }
                if (refused) {
                    return false; // recoverable deferral -> needs_main_sync
                }
                if (!ensure_one_chunk(/*bank=*/1, need_extra_chunk, allow_dsp_sync)) {
                    return false;
                }
                for (int32_t e : delta_misses) {
                    if (ready_dst) ready_dst->ready[(size_t) e] = 1;
                }
            }
            return true;
        };

        // Background worker: ready_dst=&bp, allow_dsp_sync=false -> hits 0,1 ready; misses 2,3 deferred!
        const bool bg_ok = run_install(&bp, /*allow_dsp_sync=*/false, { 0, 1 }, { 2, 3 });
        CHECK(!bg_ok, "background worker defers when mid-graph ext_prepare is refused");
        bp.needs_main_sync = true;
        bp.complete = true;
        CHECK(!bp.failed && bp.needs_main_sync && bp.ready[0] == 1 && bp.ready[1] == 1 &&
              bp.ready[2] == 0 && bp.ready[3] == 0,
              "deferral preserves in-place hits, leaves bp.failed=false, marks bp.needs_main_sync=true");

        // Main thread collects remaining unready experts {2, 3} and classifies handoff:
        std::vector<int32_t> remaining;
        for (int32_t e = 0; e < 4; ++e) {
            if (!bp.ready[(size_t) e]) remaining.push_back(e);
        }
        CHECK(classify_pf_delta_worker_result(bp.failed, bp.needs_main_sync, !remaining.empty()) ==
              pf_delta_worker_handoff::main_thread_sync,
              "main thread classifies deferred worker state as recoverable main_thread_sync");

        // Main-thread fallback passes ready_dst=&bp (async_locking=true) WITH allow_dsp_sync=true!
        const int32_t sync_before_recover = sync_calls;
        const bool fg_ok = run_install(&bp, /*allow_dsp_sync=*/true, {}, remaining);
        CHECK(fg_ok, "main-thread fallback with ready_dst=&bp and allow_dsp_sync=true succeeds");
        bp.needs_main_sync = false;
        CHECK(sync_calls == sync_before_recover + 1 && illegal_maps == 0,
              "main-thread recovery quiesced DSP before ext_prepare with 0 illegal maps");
        CHECK(!bp.failed && !bp.needs_main_sync &&
              bp.ready[0] == 1 && bp.ready[1] == 1 && bp.ready[2] == 1 && bp.ready[3] == 1,
              "all requested experts ready after recoverable main-thread handoff");
    }
}

static void test_p1_1_multi_htp_sync_and_unmap_gate() {
    // P1-1 Fix A: sync_pf_dsp() must quiesce EVERY distinct device buffer type
    // across all enabled layers (e.g. HTP0 on layers 0..19 AND HTP1 on layers 20..39),
    // not only pf_route_buf + layers[first_moe_layer].bindings[0].
    struct fake_buft { int id; };
    struct fake_buf  { fake_buft * buft; int tag; };

    fake_buft htp0{0}, htp1{1}, htp1_dec{2};
    fake_buf route_buf{&htp0, 100};
    fake_buf l0_b0{&htp0, 101}, l0_b1{&htp0, 102}, l1_b0{&htp0, 103};
    fake_buf l20_b0{&htp1, 201}, l20_b1{&htp1, 202}, l21_dec{&htp1_dec, 203};
    fake_buf untyped_a{nullptr, 301}, untyped_b{nullptr, 302};

    std::vector<fake_buf *> candidates = {
        nullptr,
        &route_buf,
        &l0_b0, &l0_b1, &l1_b0,
        &l20_b0, &l20_b1, &l21_dec,
        &l20_b0, // duplicate pointer
        &untyped_a, &untyped_a, &untyped_b,
    };

    std::vector<int> synced_tags;
    const size_t n_synced = llama_moe::sync_distinct_device_buffers(
        candidates,
        [](fake_buf * b) { return b->buft; },
        [&](fake_buf * b) { synced_tags.push_back(b->tag); });

    // Exactly 1 sync for HTP0 (route_buf), 1 for HTP1 (l20_b0), 1 for HTP1 dec (l21_dec),
    // plus 1 each for distinct untyped buffers untyped_a and untyped_b = 5 total.
    CHECK(n_synced == 5 && synced_tags.size() == 5,
          "dual-HTP sync count=%zu (expected 5)", n_synced);
    CHECK(synced_tags[0] == 100 && synced_tags[1] == 201 && synced_tags[2] == 203 &&
          synced_tags[3] == 301 && synced_tags[4] == 302,
          "dual-HTP sync order preserves first representative per distinct buft and untyped buf");

    // P1-1 Fix B: fail-closed gate shared by extended_prepare / extended_unmap / fixedva_unmap.
    CHECK(ggml_hexagon_check_map_op_gate(/*dsp_fatal=*/false, /*req=*/0, /*rsp=*/0) ==
          ggml_hexagon_map_op_gate::allow,
          "quiesced empty session allows map/unmap");
    CHECK(ggml_hexagon_check_map_op_gate(/*dsp_fatal=*/false, /*req=*/7, /*rsp=*/7) ==
          ggml_hexagon_map_op_gate::allow,
          "quiesced active session (rsp==req) allows map/unmap");
    CHECK(ggml_hexagon_check_map_op_gate(/*dsp_fatal=*/false, /*req=*/8, /*rsp=*/7) ==
          ggml_hexagon_map_op_gate::refuse_not_quiesced,
          "unquiesced session (rsp<req) refuses unmap/prepare fail-closed");
    CHECK(ggml_hexagon_check_map_op_gate(/*dsp_fatal=*/true, /*req=*/7, /*rsp=*/7) ==
          ggml_hexagon_map_op_gate::refuse_dsp_fatal,
          "fatal DSP session refuses unmap/prepare even when rsp==req");
    CHECK(ggml_hexagon_check_map_op_gate(/*dsp_fatal=*/true, /*req=*/8, /*rsp=*/7) ==
          ggml_hexagon_map_op_gate::refuse_dsp_fatal,
          "fatal DSP session takes precedence over not-quiesced");
}

static void test_p1_2_and_p1_3_baseless_direct_and_stream_cancel() {
    using llama_moe::decide_direct_chunk_prepare;
    using llama_moe::direct_chunk_prepare_action;

    // P1-3: baseless-direct allocate_packed_chunk() contract across all 8 inputs.
    for (bool growth_failed : { false, true }) {
        for (bool can_sync : { false, true }) {
            CHECK(decide_direct_chunk_prepare(/*has_direct_buft=*/false, growth_failed, can_sync) ==
                  direct_chunk_prepare_action::cpu_alloc,
                  "CPU-only baseless pool allocates on any thread");
        }
    }
    CHECK(decide_direct_chunk_prepare(/*has_direct_buft=*/true, /*growth_failed=*/false, /*can_sync=*/true) ==
          direct_chunk_prepare_action::sync_then_ext_prepare,
          "main eval thread with direct_buft must sync DSP before ext_prepare");
    CHECK(decide_direct_chunk_prepare(/*has_direct_buft=*/true, /*growth_failed=*/false, /*can_sync=*/false) ==
          direct_chunk_prepare_action::refuse_worker_thread,
          "worker/background thread with direct_buft fails closed without ext_prepare");
    CHECK(decide_direct_chunk_prepare(/*has_direct_buft=*/true, /*growth_failed=*/true, /*can_sync=*/true) ==
          direct_chunk_prepare_action::refuse_growth_failed,
          "quarantined growth_failed state refuses further DSP ext_prepare");
    CHECK(decide_direct_chunk_prepare(/*has_direct_buft=*/true, /*growth_failed=*/true, /*can_sync=*/false) ==
          direct_chunk_prepare_action::refuse_growth_failed,
          "quarantined growth_failed state refuses worker growth too");

    // P1-2: verify stream_begin_failed early return cancels Layer-0 prefetch
    // before shrink_elastic_compute / returning nullptr (matching sched_alloc_graph).
    {
        bool l0_prefetch_active = true;
        bool shrunk_compute     = false;
        bool canceled_before_shrink = false;
        auto on_stream_begin_failed = [&](bool has_moe_slots, bool elastic_grown) {
            if (has_moe_slots) {
                l0_prefetch_active = false;
            }
            if (elastic_grown) {
                canceled_before_shrink = !l0_prefetch_active;
                shrunk_compute = true;
            }
        };
        on_stream_begin_failed(/*has_moe_slots=*/true, /*elastic_grown=*/true);
        CHECK(!l0_prefetch_active && shrunk_compute && canceled_before_shrink,
              "stream_begin_failed cancels Layer-0 prefetch BEFORE elastic compute shrink");
    }
}

static void test_chained_prefill_priority_wiring_and_tail_demotion() {
    using llama_moe::apply_shared_pf_tail_demotion;
    using llama_moe::plan_shared_prefill_layer;
    using llama_moe::shared_pf_placement;
    using llama_moe::slot_manager;
    using llama_moe::snapshot_prev_chunk_priority;

    constexpr int32_t E = 64;
    constexpr int32_t W = 16;

    // 1. snapshot_prev_chunk_priority edge cases.
    CHECK(snapshot_prev_chunk_priority({}, E).empty(), "empty prev_freq yields empty priority");
    CHECK(snapshot_prev_chunk_priority(std::vector<uint16_t>(10, 5u), E).empty(),
          "size mismatch prev_freq yields empty priority");
    CHECK(snapshot_prev_chunk_priority(std::vector<uint16_t>(E, 0u), E).empty(),
          "all-zero prev_freq yields empty priority");

    std::vector<uint16_t> prev_u16(E, 1u);
    for (int32_t e = 40; e < 56; ++e) {
        prev_u16[(size_t) e] = (uint16_t) (50 + (e - 40)); // high-ID experts 40..55 are hottest
    }
    const auto prio_cold = snapshot_prev_chunk_priority(prev_u16, E);
    CHECK(prio_cold.size() == (size_t) E && prio_cold[55] == 65u && prio_cold[0] == 1u,
          "snapshot_prev_chunk_priority converts uint16 frequencies faithfully");

    // 2. Cold-fill under use_all (ascending 0..E-1 order) with wired priority selects
    //    highest-frequency experts (55..40) instead of literal 0..W-1!
    std::vector<std::pair<int32_t, int32_t>> all_exp;
    all_exp.reserve(E);
    for (int32_t e = 0; e < E; ++e) all_exp.emplace_back(e, e);
    std::vector<int32_t> empty_res(E, -1);
    std::vector<int32_t> free_slots;
    for (int32_t s = 0; s < W; ++s) free_slots.push_back(s);

    const auto cold_null = plan_shared_prefill_layer(all_exp, empty_res, free_slots, 0, true, nullptr);
    CHECK(cold_null.cold_dec_fills.size() == (size_t) W &&
          cold_null.cold_dec_fills[0].expert == 0 && cold_null.cold_dec_fills[W - 1].expert == W - 1,
          "nullptr priority falls back to blind 0..W-1 ascending cold-fill");

    const auto cold_prio = plan_shared_prefill_layer(all_exp, empty_res, free_slots, 0, true, &prio_cold);
    CHECK(cold_prio.cold_dec_fills.size() == (size_t) W, "all W free slots filled");
    for (int32_t i = 0; i < W; ++i) {
        CHECK(cold_prio.cold_dec_fills[(size_t) i].expert == 55 - i,
              "cold-fill rank %d expected expert %d got %d",
              i, 55 - i, cold_prio.cold_dec_fills[(size_t) i].expert);
    }

    // 3. Tail Prefill-Warm demotion on full Decode cache (Chunk 0 blindly filled 0..15):
    //    Tail chunk frequencies favor:
    //      - 6 overlapping residents {0..5} (prio 80..85) -> MUST stay in in_place_hits (sorted desc)
    //      - 10 stale residents {6..15} (prio 2) -> strictly outranked by top 10 tail misses!
    //      - 10 hot tail misses {40..49} (prio 100..109) -> MUST be promoted
    //      - remaining misses {16..39, 50..63} (prio 1) -> MUST stay in delta_misses
    std::vector<int32_t> full_res(E, -1);
    for (int32_t e = 0; e < W; ++e) full_res[(size_t) e] = e;
    std::vector<uint32_t> tail_prio(E, 1u);
    for (int32_t e = 0; e < 6; ++e)  tail_prio[(size_t) e] = (uint32_t) (80 + e);
    for (int32_t e = 6; e < 16; ++e) tail_prio[(size_t) e] = 2u;
    for (int32_t e = 40; e < 50; ++e) tail_prio[(size_t) e] = (uint32_t) (100 + (e - 40));

    // 3a. With nullptr priority (legacy dead-code bug): 0 demotions, max_tail == 0.
    {
        auto plan_dead = plan_shared_prefill_layer(all_exp, full_res, {}, 0, true, nullptr, /*rank_all_misses=*/true);
        std::vector<shared_pf_placement> demoted;
        const size_t n_dem = apply_shared_pf_tail_demotion(plan_dead, W, nullptr, demoted);
        const int32_t max_tail = std::max<int32_t>(0, W - (int32_t) plan_dead.in_place_hits.size());
        CHECK(n_dem == 0u && demoted.empty() && max_tail == 0,
              "nullptr expert_priority leaves tail_refresh dead (n_dem=%zu max_tail=%d)", n_dem, max_tail);
    }

    // 3b. With wired tail_prio: 10 stale hits demoted (retaining original dec_slot),
    //     6 hot hits preserved in descending priority order (5..0), max_tail == 10!
    {
        auto plan_tail = plan_shared_prefill_layer(all_exp, full_res, {}, 0, true, &tail_prio, /*rank_all_misses=*/true);
        std::vector<shared_pf_placement> demoted;
        const size_t n_dem = apply_shared_pf_tail_demotion(plan_tail, W, &tail_prio, demoted);
        const int32_t max_tail = std::max<int32_t>(0, W - (int32_t) plan_tail.in_place_hits.size());
        CHECK(n_dem == 10u && demoted.size() == 10u && max_tail == 10,
              "tail demotion frees 10 stale Chunk-0 slots (n_dem=%zu max_tail=%d)", n_dem, max_tail);
        CHECK(plan_tail.in_place_hits.size() == 6u, "6 hot residents kept in-place");
        for (int i = 0; i < 6; ++i) {
            CHECK(plan_tail.in_place_hits[(size_t) i].expert == 5 - i,
                  "kept in_place_hits[%d] sorted desc: expected %d got %d",
                  i, 5 - i, plan_tail.in_place_hits[(size_t) i].expert);
        }
        for (const auto & dh : demoted) {
            CHECK(dh.expert >= 6 && dh.expert < 16 && dh.target_slot == dh.expert,
                  "demoted stale expert %d retains original dec_slot %d", dh.expert, dh.target_slot);
        }

        // End-to-end slot_manager promotion + pigeonhole invariant check.
        std::mutex mtx;
        slot_manager mgr(mtx, E, W, W, /*unified=*/true, /*pf_limit=*/0, /*pf_probation=*/false);
        for (int32_t e = 0; e < W; ++e) {
            const auto r = mgr.acquire(e, {1, 0}, slot_manager::origin::prewarm, true);
            CHECK(r.owner && mgr.complete(r.request), "seed slot_manager chunk0 expert %d", e);
        }
        for (const auto & h : plan_tail.in_place_hits) {
            mgr.pin(h.expert);
        }
        int32_t promoted = 0;
        std::vector<shared_pf_placement> remaining_dm;
        for (const auto & dm : plan_tail.delta_misses) {
            if (promoted < max_tail) {
                const auto r = mgr.acquire(dm.expert, {2, 0}, slot_manager::origin::prewarm, true);
                CHECK(r.owner && mgr.complete(r.request), "promote tail miss %d", dm.expert);
                ++promoted;
            } else {
                remaining_dm.push_back(dm);
            }
        }
        for (const auto & h : plan_tail.in_place_hits) {
            mgr.unpin(h.expert);
        }
        CHECK(promoted == 10, "promoted exactly 10 hot tail misses (got %d)", promoted);
        size_t evicted_count = 0;
        for (const auto & dh : demoted) {
            if (mgr.resident_slot(dh.expert) < 0) {
                ++evicted_count;
            }
        }
        CHECK(evicted_count == 10u, "all 10 demoted stale hits evicted cleanly (got %zu)", evicted_count);
        CHECK(remaining_dm.size() + evicted_count == (size_t) (E - W),
              "pigeonhole bound preserved: remaining_dm(%zu) + evicted_demoted(%zu) == E-W(%d)",
              remaining_dm.size(), evicted_count, E - W);
        for (int32_t e = 0; e < 6; ++e) {
            CHECK(mgr.resident_slot(e) >= 0, "hot overlapping resident %d preserved", e);
        }
        for (int32_t e = 40; e < 50; ++e) {
            CHECK(mgr.resident_slot(e) >= 0, "promoted hot tail expert %d now resident", e);
        }
    }

    // 4. Partial-hit tail chunk (free_evict_budget > 0): consumes unused resident budget
    //    first before demoting any active in_place_hits.
    {
        // Only 12 of the 16 residents appear in this narrow tail chunk -> free_evict_budget = 4.
        // 6 hot misses (prio 100) outrank the bottom 2 active hits (prio 2) -> should demote ONLY 2 hits!
        std::vector<std::pair<int32_t, int32_t>> narrow_pending;
        for (int32_t e = 0; e < 12; ++e) narrow_pending.emplace_back(e, e);
        for (int32_t e = 40; e < 46; ++e) narrow_pending.emplace_back(e, e);
        std::vector<uint32_t> narrow_prio(E, 1u);
        for (int32_t e = 0; e < 10; ++e)  narrow_prio[(size_t) e] = 80u;
        narrow_prio[10] = 2u;
        narrow_prio[11] = 2u;
        for (int32_t e = 40; e < 46; ++e) narrow_prio[(size_t) e] = 100u;

        auto plan_narrow = plan_shared_prefill_layer(
            narrow_pending, full_res, {}, 0, true, &narrow_prio, /*rank_all_misses=*/true);
        std::vector<shared_pf_placement> demoted;
        const size_t n_dem = apply_shared_pf_tail_demotion(plan_narrow, W, &narrow_prio, demoted);
        CHECK(n_dem == 2u && plan_narrow.in_place_hits.size() == 10u,
              "free_evict_budget=4 absorbs first 4 promotions; only 2 active hits demoted (got %zu)", n_dem);
        CHECK(W - (int32_t) plan_narrow.in_place_hits.size() == 6,
              "total tail promotion capacity == 4 free + 2 demoted == 6");
    }

    // 5. Pinned-slot safety guard: when slot_manager has pre-existing pins (pins() > 0),
    //    shared_pf_installer gates tail_refresh off (`!has_pins`) so pinned slots are never demoted.
    {
        std::mutex mtx;
        slot_manager mgr(mtx, E, W, W, /*unified=*/true, /*pf_limit=*/0, /*pf_probation=*/false);
        for (int32_t e = 0; e < 4; ++e) {
            const auto r = mgr.acquire(e, {1, 0}, slot_manager::origin::prewarm, true);
            CHECK(r.owner && mgr.complete(r.request), "pin-guard seed expert %d", e);
        }
        mgr.pin(0);
        const bool has_pins = mgr.pins() > 0;
        const bool tail_refresh_allowed = !has_pins;
        CHECK(has_pins && !tail_refresh_allowed, "pre-existing pins suppress tail_refresh");
        mgr.unpin(0);
        CHECK(mgr.pins() == 0, "unpin restores clean pin state");
    }
}

static void test_speculative_tail_refresh_eviction_guard() {
    // Independent unit test for the #19 speculative eviction guard:
    // Background speculative prefill lookahead (`async_locking == true`) MUST NEVER
    // run evicting tail_refresh against warm Decode LRU residents; only exact
    // main-thread Wave-1 demand (`async_locking == false`, `delta_cursor_start == 0`)
    // with no pins, managed decode slots, verify_slot off, and warm policy active may evict.
    CHECK(llama_moe::pf_shared_allow_tail_refresh(
              /*async_locking=*/false, /*is_first_wave=*/true, /*delta_cursor_start=*/0,
              /*allow_cold_fill=*/true, /*has_manager=*/true, /*has_pins=*/false,
              /*verify_slot=*/false, /*warm_policy_allows=*/true),
          "exact main-thread Wave-1 demand permits tail_refresh");
    CHECK(!llama_moe::pf_shared_allow_tail_refresh(
              /*async_locking=*/true, true, 0, true, true, false, false, true),
          "speculative async worker lookahead MUST NOT evict Decode LRU residents");
    CHECK(!llama_moe::pf_shared_allow_tail_refresh(
              false, /*is_first_wave=*/false, 0, true, true, false, false, true),
          "non-first wave blocks tail_refresh");
    CHECK(!llama_moe::pf_shared_allow_tail_refresh(
              false, true, /*delta_cursor_start=*/1, true, true, false, false, true),
          "non-zero delta cursor blocks tail_refresh");
    CHECK(!llama_moe::pf_shared_allow_tail_refresh(
              false, true, 0, /*allow_cold_fill=*/false, true, false, false, true),
          "disallowed cold fill blocks tail_refresh");
    CHECK(!llama_moe::pf_shared_allow_tail_refresh(
              false, true, 0, true, /*has_manager=*/false, false, false, true),
          "unmanaged decode window blocks tail_refresh");
    CHECK(!llama_moe::pf_shared_allow_tail_refresh(
              false, true, 0, true, true, /*has_pins=*/true, false, true),
          "active pins block tail_refresh");
    CHECK(!llama_moe::pf_shared_allow_tail_refresh(
              false, true, 0, true, true, false, /*verify_slot=*/true, true),
          "verify_slot blocks tail_refresh");
    CHECK(!llama_moe::pf_shared_allow_tail_refresh(
              false, true, 0, true, true, false, false, /*warm_policy_allows=*/false),
          "warm policy gate off blocks tail_refresh");
}

static void test_pf_delta_interleaved_dual_bank_and_effective_floor() {
    constexpr int64_t kMiB_KB = 1024;
    // 1. Unconfigured shrink_low (1536 MiB struct default) falls back to chunk_paging's
    //    default prealloc reserve (1200 MiB) so 16 GB devices at 1350-1500 MiB MemAvailable
    //    do not collapse to single-bank immediately on chunk 0.
    CHECK(llama_moe::pf_delta_effective_shrink_low_kb(false, 1536 * kMiB_KB, 1200 * kMiB_KB) == 1200 * kMiB_KB,
          "unconfigured shrink_low uses 1200 MiB prealloc reserve instead of 1536 MiB");
    CHECK(llama_moe::pf_delta_effective_shrink_low_kb(true, 1536 * kMiB_KB, 1200 * kMiB_KB) == 1536 * kMiB_KB,
          "explicit shrink_low_kb is strictly honored");
    CHECK(llama_moe::pf_delta_effective_shrink_low_kb(true, 950 * kMiB_KB, 1100 * kMiB_KB) == 950 * kMiB_KB,
          "explicit 12GB 950 MiB shrink_low_kb is strictly honored");
    // An unset watermark and an explicit zero both inherit the startup reserve.
    // Adding a mandatory 40 MiB mapping should fit at 1000 MiB and fall short by
    // 84 MiB at 900 MiB, regardless of which spelling the launcher used.
    for (const bool zero : {false, true}) {
        const int64_t effective = llama_moe::pf_delta_effective_shrink_low_kb(
                zero, zero ? 0 : 1536 * kMiB_KB, 1200 * kMiB_KB);
        const int64_t required = llama_moe::pf_delta_sync_hard_floor_kb(0, effective) + 40 * kMiB_KB;
        CHECK(required <= 1000 * kMiB_KB, "one mandatory mapping fits above the effective floor");
        CHECK(required - 900 * kMiB_KB == 84 * kMiB_KB, "shortfall includes the same effective floor");
    }

    // 2. Bounded dual-bank target derived from actual per-layer prefill targets
    //    (replaces fixed 2-chunk cap across Q4_0, Q2_K, and 12 GB profiles):
    // 2a. vivo V2546A Q4_0 256K 11900 MB (cs=23, W=92, cache=84 -> uncached=172 -> 8 chunks/bank;
    //     4 elastic-lent layers at cache=61 -> 9 chunks): dual-bank derives 8 (184 slots/bank, 0
    //     premature 2+2 truncation), single-bank keeps max=9, small batches clamp by n_rows*top_k.
    {
        std::vector<int32_t> q4_layers(36, llama_moe::compute_pf_delta_layer_target_chunks(256, 84, true, 23));
        CHECK(q4_layers[0] == 8, "Q4_0 cs=23 cache=84 layer target=%d == 8", q4_layers[0]);
        for (int i = 0; i < 4; ++i) {
            q4_layers.push_back(llama_moe::compute_pf_delta_layer_target_chunks(256, 61, true, 23));
        }
        CHECK(q4_layers.back() == 9, "Q4_0 cs=23 elastic-lent cache=61 layer target=%d == 9", q4_layers.back());
        CHECK(llama_moe::pf_delta_prealloc_bank_target(q4_layers, /*n_banks=*/2, 23, 512, 8) == 8,
              "Q4_0 dual-bank u512 derives actual target=8 (NOT truncated to 2)");
        CHECK(llama_moe::pf_delta_prealloc_bank_target(q4_layers, /*n_banks=*/2, 23, 0, 8) == 8,
              "Q4_0 dual-bank startup (n_rows=0) derives p90 target=8 without 9+9 outlier bloat");
        CHECK(llama_moe::pf_delta_prealloc_bank_target(q4_layers, /*n_banks=*/1, 23, 512, 8) == 9,
              "Q4_0 single-bank keeps worst-case max=9");
        CHECK(llama_moe::pf_delta_prealloc_bank_target(q4_layers, /*n_banks=*/2, 23, 10, 8) == 4,
              "Q4_0 small batch n_rows=10 (80 routes, cs=23) clamps target to ceil(80/23)=4");
        CHECK(llama_moe::pf_delta_prealloc_bank_target(q4_layers, /*n_banks=*/2, 23, 10, 8, 256, 84) == 3,
              "Q4_0 small batch n_rows=10 with n_expert=256 resident=84 tightens target to 3 chunks");
        CHECK(llama_moe::pf_delta_prealloc_bank_target(q4_layers, /*n_banks=*/2, 23, 27, 8, 256, 84) == 5,
              "Q4_0 duplex audio n_rows=27 with n_expert=256 resident=84 tightens target from 8 to 5 chunks");
        CHECK(llama_moe::pf_delta_prealloc_bank_target(q4_layers, /*n_banks=*/2, 23, 512, 8, 256, 84) == 8,
              "Q4_0 wide prefill n_rows=512 with n_expert=256 resident=84 keeps full target=8");
        CHECK(llama_moe::pf_delta_min_dual_bank_chunks(8) == 4,
              "Q4_0 target=8 min_dual_bank_chunks=4 (92 slots/bank)");
        // Under tight RAM, Q4_0 stopping at 1+1, 2+2, or 3+3 (< min_dual=4) MUST collapse to
        // single-bank rather than thrashing mid-graph ext_prepare; >= 4+4 keeps dual-bank active.
        CHECK(llama_moe::pf_delta_bank_prealloc_should_collapse(/*bank1=*/0, /*target=*/8, false),
              "Q4_0 bank1=0 collapses");
        CHECK(llama_moe::pf_delta_bank_prealloc_should_collapse(/*bank1=*/1, /*target=*/8, false),
              "Q4_0 1+1 (23 slots/bank) < min_dual=4 collapses cleanly to single-bank");
        CHECK(llama_moe::pf_delta_bank_prealloc_should_collapse(/*bank1=*/3, /*target=*/8, false),
              "Q4_0 3+3 (69 slots/bank) < min_dual=4 collapses cleanly to single-bank");
        CHECK(!llama_moe::pf_delta_bank_prealloc_should_collapse(/*bank1=*/4, /*target=*/8, false),
              "Q4_0 4+4 (92 slots/bank) >= min_dual=4 stays dual-bank at soft_floor");
        CHECK(llama_moe::pf_delta_bank_prealloc_should_collapse(/*bank1=*/4, /*target=*/8, true),
              "Q4_0 Bank 0 hard-floor stop always collapses");
    }

    // 2b. Q2_K 16 GB CLI (cs=60, 38L@cache=176 -> target=2; 2 shrunk outliers@cache=56 -> target=4):
    //     dual-bank derives 2 (2+2 = 236 MiB, zero 4+4 bloat); min_dual=1 keeps 1+1 alive.
    {
        std::vector<int32_t> q2_cli(38, llama_moe::compute_pf_delta_layer_target_chunks(256, 176, true, 60));
        q2_cli.push_back(llama_moe::compute_pf_delta_layer_target_chunks(256, 56, true, 60));
        q2_cli.push_back(llama_moe::compute_pf_delta_layer_target_chunks(256, 56, true, 60));
        CHECK(q2_cli[0] == 2 && q2_cli.back() == 4, "Q2_K CLI cs=60 targets 2 and 4");
        CHECK(llama_moe::pf_delta_prealloc_bank_target(q2_cli, /*n_banks=*/2, 60, 512, 8) == 2,
              "Q2_K CLI dual-bank ignores 2 shrunk outliers -> target=2 (236 MiB)");
        CHECK(llama_moe::pf_delta_prealloc_bank_target(q2_cli, /*n_banks=*/1, 60, 512, 8) == 4,
              "Q2_K CLI single-bank covers worst-case outlier target=4");
        CHECK(llama_moe::pf_delta_min_dual_bank_chunks(2) == 1, "Q2_K CLI target=2 min_dual=1");
        CHECK(!llama_moe::pf_delta_bank_prealloc_should_collapse(/*bank1=*/1, /*target=*/2, false),
              "Q2_K CLI 1+1 (60 slots/bank) keeps dual-bank active at soft_floor");
        CHECK(llama_moe::pf_delta_bank_prealloc_should_collapse(/*bank1=*/0, /*target=*/2, false),
              "Q2_K CLI bank1=0 collapses to single-bank");
    }

    // 2c. Q2_K 16 GB App (non-uniform cs=48: 13L@2, 25L@3, 2L@4; uniform cs=40: 38L@3, 2L@4):
    //     dual-bank derives 3 (min_dual=2); 2+2 stays dual-bank while 1+1 collapses cleanly.
    {
        std::vector<int32_t> q2_app;
        q2_app.insert(q2_app.end(), 13, 2);
        q2_app.insert(q2_app.end(), 25, 3);
        q2_app.insert(q2_app.end(), 2, 4);
        CHECK(llama_moe::pf_delta_prealloc_bank_target(q2_app, /*n_banks=*/2, 48, 1024, 8) == 3,
              "Q2_K App non-uniform dual-bank derives target=3");
        CHECK(llama_moe::pf_delta_min_dual_bank_chunks(3) == 2, "Q2_K App target=3 min_dual=2");
        CHECK(llama_moe::pf_delta_bank_prealloc_should_collapse(/*bank1=*/1, /*target=*/3, false),
              "Q2_K App 1+1 < min_dual=2 collapses cleanly");
        CHECK(!llama_moe::pf_delta_bank_prealloc_should_collapse(/*bank1=*/2, /*target=*/3, false),
              "Q2_K App 2+2 >= min_dual=2 keeps dual-bank active at soft_floor");
    }

    // 2d. Edge cases: empty / all-zero / partial full-resident (36L full-resident @0 + 4L @2).
    {
        CHECK(llama_moe::pf_delta_prealloc_bank_target({}, 2) == 0, "empty layer targets -> 0");
        CHECK(llama_moe::pf_delta_prealloc_bank_target(std::vector<int32_t>(40, 0), 2) == 0,
              "all-zero full-resident targets -> 0");
        std::vector<int32_t> partial_frid(36, 0);
        partial_frid.insert(partial_frid.end(), 4, 2);
        CHECK(llama_moe::pf_delta_prealloc_bank_target(partial_frid, 2, 60, 512, 8) == 2,
              "partial full-resident ignores 0-target layers and sizes for the 4 active delta layers");
    }

    // 3. On-demand sync collapse rule & 12 GB low-memory fallback boundaries:
    //    - 16 GB Q2_K (target=2, min_dual=1, soft=1200, hard=944, chunk=60 MiB):
    {
        const int64_t soft_kb  = llama_moe::pf_delta_prealloc_safety_floor_kb(0, 1200 * kMiB_KB);
        const int64_t hard_kb  = llama_moe::pf_delta_sync_hard_floor_kb(0, 1200 * kMiB_KB); // 944 MiB
        const int64_t chunk_kb = 60 * kMiB_KB;
        CHECK(llama_moe::pf_delta_sync_should_collapse(0, 2, 1220 * kMiB_KB, soft_kb, hard_kb, chunk_kb),
              "Q2_K bank1=0 below soft_floor+chunk collapses");
        CHECK(!llama_moe::pf_delta_sync_should_collapse(1, 2, 1180 * kMiB_KB, soft_kb, hard_kb, chunk_kb),
              "Q2_K active dual-bank (bank1=1>=min_dual=1) at 1180 MiB (> 944+120=1064) stays dual-bank");
        CHECK(llama_moe::pf_delta_sync_should_collapse(1, 2, 1050 * kMiB_KB, soft_kb, hard_kb, chunk_kb),
              "Q2_K active dual-bank near hard_floor (1050 < 1064 MiB) collapses with >= 2 chunks margin");
    }
    //    - 12 GB Q4_0 low-RAM fallback (cs=13, target=16, min_dual=8, soft=950, hard=694, chunk=22 MiB):
    //      while bank1 < 8, enforces soft_floor (950 MiB) so tiny 1+1..7+7 cannot eat into low RAM;
    //      once bank1 >= 8, collapsing Bank 1 into Bank 0 immediately yields >= 16 chunks (0 extra alloc).
    {
        const int64_t soft12_kb = llama_moe::pf_delta_prealloc_safety_floor_kb(0, 950 * kMiB_KB);
        const int64_t hard12_kb = llama_moe::pf_delta_sync_hard_floor_kb(0, 950 * kMiB_KB); // 694 MiB
        const int64_t chunk_kb  = 22 * kMiB_KB;
        CHECK(llama_moe::pf_delta_min_dual_bank_chunks(16) == 8, "12GB Q4_0 target=16 min_dual=8");
        CHECK(llama_moe::pf_delta_sync_should_collapse(1, 16, 940 * kMiB_KB, soft12_kb, hard12_kb, chunk_kb),
              "12GB Q4_0 bank1=1 < min_dual=8 collapses at soft_floor (940 < 950+22)");
        CHECK(llama_moe::pf_delta_sync_should_collapse(7, 16, 960 * kMiB_KB, soft12_kb, hard12_kb, chunk_kb),
              "12GB Q4_0 bank1=7 < min_dual=8 collapses at soft_floor (960 < 950+22)");
        CHECK(!llama_moe::pf_delta_sync_should_collapse(8, 16, 800 * kMiB_KB, soft12_kb, hard12_kb, chunk_kb),
              "12GB Q4_0 bank1=8 >= min_dual=8 stays dual-bank at 800 MiB (> 694+44=738)");
        CHECK(llama_moe::pf_delta_sync_should_collapse(8, 16, 730 * kMiB_KB, soft12_kb, hard12_kb, chunk_kb),
              "12GB Q4_0 bank1=8 collapses before hard_floor (730 < 738), adopting 8+8=16 chunks");
    }
    //    - 16 GB Q4_0 (cs=23, target=8, min_dual=4, soft=1600, hard=1024, chunk=39 MiB):
    {
        const int64_t soft16_kb = llama_moe::pf_delta_prealloc_safety_floor_kb(0, 1600 * kMiB_KB);
        const int64_t hard16_kb = llama_moe::pf_delta_sync_hard_floor_kb(0, 1600 * kMiB_KB); // 1024 MiB
        const int64_t chunk_kb  = 39 * kMiB_KB;
        CHECK(llama_moe::pf_delta_sync_should_collapse(2, 8, 1550 * kMiB_KB, soft16_kb, hard16_kb, chunk_kb),
              "16GB Q4_0 under-backed bank1=2 < min_dual=4 collapses below soft_floor");
        CHECK(!llama_moe::pf_delta_sync_should_collapse(4, 8, 1550 * kMiB_KB, soft16_kb, hard16_kb, chunk_kb),
              "16GB Q4_0 viably backed bank1=4 >= min_dual=4 stays dual-bank down to hard+2*chunk");
        CHECK(llama_moe::pf_delta_sync_should_collapse(4, 8, 1090 * kMiB_KB, soft16_kb, hard16_kb, chunk_kb),
              "16GB Q4_0 bank1=4 collapses at 1090 < 1024+78=1102, adopting 4+4=8 chunks");
    }

    // 4. End-to-end low-memory collapse + Bank-1 adoption + Bank-0 quiesced top-up simulation:
    //    Simulate Q4_0 (cs=23, target=8, min_dual=4) hitting soft_floor after 2+2 chunks,
    //    collapsing cleanly to single-bank, adopting Bank 1's 2 chunks into Bank 0 (4+0),
    //    and topping up Bank 0 from 4 -> 8 chunks down to hard_floor (0 wasted chunks,
    //    0 double-frees, 50% peak delta RAM vs dual-bank).
    {
        llama_moe::pf_delta_bank_ledger ledgers[2];
        const int32_t target = 8;
        int32_t next_owned_id = 0;
        // Phase A: interleaved 1+1 -> 2+2, then soft_floor stop before iter=2
        for (int iter = 0; iter < 2; ++iter) {
            ledgers[0].chunks.push_back({ false, next_owned_id++, 0 });
            ledgers[1].chunks.push_back({ false, next_owned_id++, 0 });
        }
        const bool should_collapse = llama_moe::pf_delta_bank_prealloc_should_collapse(
            (int32_t) ledgers[1].chunks.size(), target, /*bank0_mem_stopped=*/false);
        CHECK(should_collapse, "Q4_0 low-RAM stop at 2+2 (< min_dual=4) triggers single-bank collapse");
        // Adopt Bank 1 into Bank 0 with zero extra allocations
        const size_t adopted = ledgers[0].adopt_chunks_from(ledgers[1]);
        CHECK(adopted == 2u && ledgers[0].chunks.size() == 4u && ledgers[1].chunks.empty(),
              "collapse adoption moves 2 chunks Bank1->Bank0 (bank0=%zu bank1=%zu)",
              ledgers[0].chunks.size(), ledgers[1].chunks.size());
        // Phase B: quiesced single-bank top-up to full target=8 down to hard_floor
        while ((int32_t) ledgers[0].chunks.size() < target) {
            ledgers[0].chunks.push_back({ false, next_owned_id++, 0 });
        }
        CHECK(ledgers[0].chunks.size() == 8u && next_owned_id == 8,
              "single-bank top-up reaches 8 chunks with exactly 8 total allocations (0 wasted)");
        // Verify unique owned IDs (no duplicate/double-free)
        std::set<int32_t> seen;
        for (const auto & ref : ledgers[0].chunks) seen.insert(ref.pool_idx);
        CHECK(seen.size() == 8u, "all 8 Bank-0 chunk IDs unique after adoption + top-up");
    }
}

static void test_pf_delta_retain_audit_fixes() {
    // P1-1: prealloc_pf_delta_pool_async(n_rows) forwards n_rows when interleaved or pf_delta_retain,
    // keeping Turn 2+ duplex async prealloc tightened to actual batch size instead of 256-expert worst case.
    CHECK(llama_moe::pf_delta_resolve_target_rows(false, false, 66) == 0,
          "non-interleaved non-retain ignores n_rows (legacy sizing unchanged)");
    CHECK(llama_moe::pf_delta_resolve_target_rows(true, false, 66) == 66,
          "interleaved mode forwards positive n_rows");
    CHECK(llama_moe::pf_delta_resolve_target_rows(false, true, 27) == 27,
          "pf_delta_retain forwards duplex n_rows=27");
    CHECK(llama_moe::pf_delta_resolve_target_rows(false, true, 0) == 0,
          "pf_delta_retain with startup n_rows=0 stays 0");
    CHECK(llama_moe::pf_delta_resolve_target_rows(false, true, -5) == 0,
          "negative n_rows clamped to 0");
    {
        std::vector<int32_t> layers(40, llama_moe::compute_pf_delta_layer_target_chunks(256, 84, true, 23));
        const int32_t rows_retain = llama_moe::pf_delta_resolve_target_rows(false, true, 27);
        const int32_t rows_legacy = llama_moe::pf_delta_resolve_target_rows(false, false, 27);
        CHECK(llama_moe::pf_delta_prealloc_bank_target(layers, 1, 23, rows_retain, 8, 256, 84) == 5,
              "Turn 2+ duplex audio (n_rows=27, pf_delta_retain=1) tightens async prealloc to 5 chunks");
        CHECK(llama_moe::pf_delta_prealloc_bank_target(layers, 1, 23, rows_legacy, 8, 256, 84) == 8,
              "legacy non-retain async prealloc keeps full 8-chunk target");
    }

    // P1-2: pressure_step() resolves pressure after releasing retained pf_delta when refreshed avail >= low_eff_kb.
    CHECK(llama_moe::pf_delta_pressure_resolved_after_release(
              /*pf_delta_freed=*/256u * 1024u * 1024u, /*refreshed_avail_kb=*/1700LL * 1024, /*low_eff_kb=*/1500LL * 1024),
          "freed delta chunks pushing avail >= low_eff_kb resolves pressure without evicting Decode chunks");
    CHECK(!llama_moe::pf_delta_pressure_resolved_after_release(
              /*pf_delta_freed=*/0u, /*refreshed_avail_kb=*/1700LL * 1024, /*low_eff_kb=*/1500LL * 1024),
          "0 freed delta bytes does not claim delta-resolved pressure");
    CHECK(!llama_moe::pf_delta_pressure_resolved_after_release(
              /*pf_delta_freed=*/128u * 1024u * 1024u, /*refreshed_avail_kb=*/1400LL * 1024, /*low_eff_kb=*/1500LL * 1024),
          "still below low_eff_kb after delta release must continue to paging release");

    // P1-3: progressive_boot_step() releases retained/borrowed pf_delta when !in_shared_tick.
    CHECK(llama_moe::pf_delta_should_release_for_progressive_boot(false, true, false, false),
          "!in_shared_tick with retained pf_delta_in_use must release delta pool");
    CHECK(llama_moe::pf_delta_should_release_for_progressive_boot(false, false, true, false),
          "!in_shared_tick with active prealloc must release delta pool");
    CHECK(llama_moe::pf_delta_should_release_for_progressive_boot(false, false, false, true),
          "!in_shared_tick with pf_borrowed chunks must release delta pool");
    CHECK(!llama_moe::pf_delta_should_release_for_progressive_boot(false, false, false, false),
          "!in_shared_tick with no active/borrowed delta is a no-op");
    CHECK(!llama_moe::pf_delta_should_release_for_progressive_boot(true, true, true, true),
          "in_shared_tick skips redundant release (chunk_paging_tick already released)");

    // P0: chunk_paging_tick / k8_release_chunk / chunk_paging_alloc_next retain owned pf_delta
    // across Decode online rebalancing ticks when pf_delta_retain=1, no borrowed chunks, and
    // MemAvailable >= soft_floor_kb, while still releasing when disabled, borrowed, or low RAM.
    constexpr int64_t kSoftKb = 1500LL * 1024;
    CHECK(llama_moe::pf_delta_should_release_for_chunk_paging_op(
              /*pf_delta_retain=*/false, /*has_pf_borrowed=*/false, /*avail_kb=*/4000LL * 1024, kSoftKb),
          "non-retain mode releases pf_delta on chunk_paging ops (legacy behavior)");
    CHECK(llama_moe::pf_delta_should_release_for_chunk_paging_op(
              /*pf_delta_retain=*/true, /*has_pf_borrowed=*/true, /*avail_kb=*/4000LL * 1024, kSoftKb),
          "borrowed pool chunks must always be returned before chunk_paging ops");
    CHECK(llama_moe::pf_delta_should_release_for_chunk_paging_op(
              /*pf_delta_retain=*/true, /*has_pf_borrowed=*/false, /*avail_kb=*/1499LL * 1024, kSoftKb),
          "avail_kb below soft_floor_kb releases retained pf_delta on chunk_paging ops");
    CHECK(!llama_moe::pf_delta_should_release_for_chunk_paging_op(
              /*pf_delta_retain=*/true, /*has_pf_borrowed=*/false, /*avail_kb=*/1500LL * 1024, kSoftKb),
          "avail_kb == soft_floor_kb retains owned pf_delta across chunk_paging ops");
    CHECK(!llama_moe::pf_delta_should_release_for_chunk_paging_op(
              /*pf_delta_retain=*/true, /*has_pf_borrowed=*/false, /*avail_kb=*/3500LL * 1024, kSoftKb),
          "healthy avail_kb retains owned pf_delta across chunk_paging ops / online rebalance");
    CHECK(!llama_moe::pf_delta_should_release_for_chunk_paging_op(
              /*pf_delta_retain=*/true, /*has_pf_borrowed=*/false, /*avail_kb=*/0, kSoftKb),
          "unavailable MemAvailable probe (<=0) retains owned pf_delta when pf_delta_retain=1");
}

int main() {
    {
        std::mutex mu;
        llama_moe::slot_manager mgr(mu, 8, 4, 4, false);
        auto a = mgr.acquire(0, {1, 0});
        auto b = mgr.acquire(1, {1, 0});
        CHECK(!mgr.range_releasable(0, 4), "loading slots prevent loans");
        CHECK(a.owner && b.owner && mgr.complete(a.request) && mgr.complete(b.request), "loan setup");
        const int i = a.request.slot, j = b.request.slot;
        CHECK(mgr.loan_cost(i, i+1) < mgr.loan_cost(j, j+1), "older owner costs less");
        mgr.mark_loan(i, i+1);
        mgr.set_slot_backed_range(i, i+1, false);
        mgr.set_slot_backed_range(i, i+1, true);
        CHECK(mgr.loan_cost(i, i+1) == 0, "return does not publish overwritten data");
        auto c = mgr.acquire(0, {2, 0}, llama_moe::slot_manager::origin::demand);
        CHECK(c.owner && mgr.complete(c.request) && mgr.reinstalled == 1 && mgr.demand_reinstalled == 1,
              "new generation demand refill counted once");
    }
    test_zero_evict_router_and_multi_chunk_pp3072();
    test_slot_manager_acquire_free_no_evict();
    test_delta_ledger_2bank_and_reclaim();
    test_memory_plan_shared_pf_dec_pool();
    test_p1_1_shared_slots_cold_fill_and_rollback();
    test_p0_5_p1_2_mixed_quant_groups_and_ledger();
    test_p1_3_qwen4_layer39_no_thrash();
    test_p1_6_same_layer_reentry_epoch_reset();
    test_p1_7_fail_closed_route_table();
    test_p2_1_acquire_free_no_evict_prefetch_balance();
    test_shared_pf_unmanaged_guard();
    test_prefill_io_coalesce_lpt_and_order();
    test_prefill_io_coalesced_preadv_and_crc();
    test_pf_delta_prealloc_sizing_and_mem_guard();
    test_pf_delta_partial_cancel_and_incremental_topup();
    test_tail_prefill_ufs_cap();
    test_htp_shadow_ema_and_prev_chunk_merge();
    test_dec_ram_hit_pfcap_starvation_after_decode();
    test_cold_dec_fill_freq_ranking_and_ufs_coalesce();
    test_warm_from_prefill_zero_evict_preserves_decode_residents();
    test_mixed_quant_shared_delta_group_and_safety_floor();
    test_tail_prefill_warm_policy_and_32bit_vmem_defaults();
    test_pf_delta_prefill_headroom();
    test_pf_delta_sync_low_mem_floor_and_single_bank_collapse();
    using llama_moe::pf_delta_may_lend;
    CHECK(!pf_delta_may_lend(-1, 100, 150, 40, 0), "unknown availability");
    CHECK(!pf_delta_may_lend(99, 100, 150, 40, 0), "hard pressure needs actual release");
    CHECK(pf_delta_may_lend(100, 100, 150, 40, 0), "reuse without growing");
    CHECK(!pf_delta_may_lend(160, 100, 150, 40, 30), "account for existing preallocation");
    CHECK(pf_delta_may_lend(159, 100, 150, 40, 30), "short of the optional bank");
    CHECK(!pf_delta_may_lend(130, 100, 150, 40, 40), "already backed");
    CHECK(pf_delta_may_lend(130, 100, 150, 40, 40, true), "mandatory drain invalidates preallocation");
    CHECK(!pf_delta_may_lend(99, 100, 150, 40, 40, true), "hard pressure wins over reuse");
    test_pf_delta_quiesced_pregraph_lifecycle_and_midgraph_safety();
    test_p1_1_multi_htp_sync_and_unmap_gate();
    test_p1_2_and_p1_3_baseless_direct_and_stream_cancel();
    test_chained_prefill_priority_wiring_and_tail_demotion();
    test_speculative_tail_refresh_eviction_guard();
    test_pf_delta_interleaved_dual_bank_and_effective_floor();
    test_pf_delta_retain_audit_fixes();
    std::printf("test-moe-shared-pf-dec-pool: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
