// Host test: semi-global pool sizing plan (BUDGET/MAX_MAPS/reserve/slots).
#include "../src/llama-moe-pool-plan.h"
#include "../src/llama-moe-pool-ledger.h"
#include <cstdio>

using namespace llama_moe;
static int g_fail = 0;
#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #cond); ++g_fail; } } while (0)

int main() {
    const size_t c10 = 10 * 1024 * 1024 * 3 / 2; // 15 MiB payload
    const size_t c20 = c10 * 2;
    // c10: 40 layers, 8 chunks/layer, MAX_MAPS 224 + reserve 8 → pool 176, budget 216
    {
        auto p = plan_chunk_pool(999, 40, 8, 0, c10, 224, 8, true);
        CHECK(p.pool_chunks == 176);
        CHECK(p.resident_budget == 216);
    }
    // live request is smaller than cap → request wins; churn budget = base + pool
    {
        auto p = plan_chunk_pool(32, 40, 8, 0, c10, 224, 8, true);
        CHECK(p.pool_chunks == 32);
        CHECK(p.resident_budget == 72);
    }
    // BUDGET_MB=1600, 15 MiB chunk → 106 resident total → pool 66
    {
        auto p = plan_chunk_pool(999, 40, 8, 1600, c10, 224, 8, true);
        CHECK(p.pool_chunks == 66);
        CHECK(p.resident_budget == 106);
    }
    // no churn → no resident budget
    {
        auto p = plan_chunk_pool(96, 40, 8, 0, c10, 224, 8, false);
        CHECK(p.pool_chunks == 96);
        CHECK(p.resident_budget == 0);
    }
    // MAX_MAPS too small → reserve can clamp pool to 0
    {
        auto p = plan_chunk_pool(32, 40, 8, 0, c10, 48, 8, true);
        CHECK(p.pool_chunks == 0);
        CHECK(p.resident_budget == 40);
    }
    // c20: 4 chunks/layer → per-layer extra caps at 120
    {
        auto p = plan_chunk_pool(999, 40, 4, 0, c20, 224, 8, true);
        CHECK(p.pool_chunks == 120);
        CHECK(p.resident_budget == 160);
    }
    // c40: 2 chunks/layer → extra caps at 40
    {
        auto p = plan_chunk_pool(999, 40, 2, 0, c20 * 2, 224, 8, true);
        CHECK(p.pool_chunks == 40);
        CHECK(p.resident_budget == 80);
    }
    // ── P1: context construction gate must use the physical HTP arena bytes,
    // not the raw prefill estimate. 40L W80/D8, 7 base chunks/layer:
    // raw 14,868,480 B/chunk; actual get_size 17,301,504 B/chunk.
    const size_t est = 14868480;
    const size_t act = 17301504;
    const size_t base_bytes = (size_t) 40 * 7 * act;   // 4,844,421,120 B
    CHECK(pool_chunk_bytes_from_base(base_bytes, 40, 7) == act);
    // 4620 MiB is exactly base_total; 4636 MiB is below the 281st chunk
    // (281*act = 4,861,722,624 B = 4636.5 MiB); 4637 MiB fits one growth chunk.
    CHECK(!pool_auto_growth_capacity_from_base(24, 40, 8, 4620, base_bytes, 224, 8, 7));
    CHECK(!pool_auto_growth_capacity_from_base(24, 40, 8, 4636, base_bytes, 224, 8, 7));
    CHECK(pool_auto_growth_capacity_from_base(24, 40, 8, 4637, base_bytes, 224, 8, 7));
    CHECK(pool_auto_growth_capacity_from_base(24, 40, 8, 6000, base_bytes, 224, 8, 7));
    // The old raw estimate would wrongly accept 4620 and let init clamp to 0.
    CHECK(pool_auto_growth_capacity(24, 40, 8, 4620, est, 224, 8, 7));
    CHECK(plan_chunk_pool(24, 40, 8, 4620, act, 224, 8, true, 7).pool_chunks == 0);
    CHECK(plan_chunk_pool(24, 40, 8, 4637, act, 224, 8, true, 7).pool_chunks == 1);
    CHECK(plan_chunk_pool(24, 40, 8, 6000, act, 224, 8, true, 7).pool_chunks == 24);
    // MAX_MAPS=48, reserve=8, 40 layers leaves zero growth maps regardless of
    // the byte budget. This is the original review's P1 context-construction case.
    CHECK(!pool_auto_growth_capacity(24, 40, 8, 0, 1, 48, 8, 7));
    CHECK(pool_auto_growth_capacity(24, 40, 8, 0, 1, 224, 8, 7));
    CHECK(!pool_auto_growth_capacity_from_base(24, 40, 8, 6000, base_bytes, 48, 8, 7));
    // Explicit LLAMA_MOE_GLOBAL_POOL=1 is not an auto gate: zero growth keeps
    // the original hard error in init_chunk_paging() instead of falling back.
    CHECK(auto_paging_byte_gate_applies(true, false));
    CHECK(!auto_paging_byte_gate_applies(true, true));
    CHECK(!auto_paging_byte_gate_applies(false, false));
    CHECK(plan_chunk_pool(24, 40, 8, 4620, act, 224, 8, true, 7).pool_chunks == 0);
    // Heterogeneous layers use the total / n_layers / base_chunks arithmetic,
    // matching init_chunk_paging()'s scalar budget.
    const size_t base_bytes_hetero = (size_t) 2 * 5 * 1024 * 1024;
    CHECK(pool_auto_growth_capacity_from_base(1, 2, 2, 15, base_bytes_hetero, 0, 0, 1));
    CHECK(!pool_auto_growth_capacity_from_base(1, 2, 2, 10, base_bytes_hetero, 0, 0, 1));
    CHECK(!pool_auto_growth_capacity_from_base(24, 40, 8, 4620, 0, 224, 8, 7));

    // pressure full bytes: pool vs budget vs full window
    const auto multi_base = plan_chunk_pool(999, 40, 8, 0, c10, 224, 8, true, 7);
    CHECK(multi_base.pool_chunks == 40 && multi_base.resident_budget == 320);
    CHECK(pool_pressure_full_bytes(40, 280, 40, c10, c10 * 320, 0) == c10 * 320);
    CHECK(pool_pressure_full_bytes(32, 40, 32, c10, c10 * 320, 0) == c10 * 72);
    CHECK(pool_pressure_full_bytes(0, 40, 0, c10, c10 * 320, 106) == c10 * 106);
    CHECK(pool_pressure_full_bytes(0, 40, 0, c10, c10 * 320, 0) == c10 * 320);

    // A mixed layout has two independent rounding effects: base bytes do
    // not divide evenly, and 24 growth chunks partition as 7/17, not 30/70%.
    {
        struct group { int32_t target; size_t chunk_bytes; };
        const size_t mib = 1ULL << 20;
        const size_t base = 2 * (12 * 24 + 28 * 16) * mib;
        const size_t average = pool_chunk_bytes_from_base(base, 40, 2);
        const auto targets = partition_chunk_pool_targets(24, {12, 28}, {24, 56});
        std::vector<group> groups = {{targets[0], 24 * mib}, {targets[1], 16 * mib}};
        const size_t snapshot = pool_group_pressure_full_bytes(base, groups, average);
        CHECK(snapshot == base + (7 * 24 + 17 * 16) * mib);
        CHECK(snapshot != pool_pressure_full_bytes(24, 80, 24, average, 0, 0));
        for (size_t g = 0; g < groups.size(); ++g) {
            auto alive = targets;
            --alive[g];
            const int32_t gid = select_pool_group_for_restore(alive, targets);
            CHECK(gid == (int32_t) g);
            if (gid != (int32_t) g) continue;
            const size_t bytes = pool_group_chunk_bytes(groups[(size_t) gid], average);
            const int64_t chunk_kb = (int64_t) ((bytes + 1023) / 1024);
            const int64_t boundary = (3072 + (g == 0 ? 24 : 16)) * 1024;
            CHECK(!pressure_restore_watermark_ok(boundary - 1, 3072 * 1024, 3072, 0, chunk_kb));
            CHECK(pressure_restore_watermark_ok(boundary, 3072 * 1024, 3072, 0, chunk_kb));
        }
        // Cap changes must use the current targets, even after contraction
        // to base only. Equal-sized layouts and missing costs retain fallback.
        --groups[0].target;
        CHECK(pool_group_pressure_full_bytes(base, groups, average) == snapshot - 24 * mib);
        groups[0].target = groups[1].target = 0;
        CHECK(pool_group_pressure_full_bytes(base, groups, average) == base);
        groups = {{-1, c10}, {2, c10}, {-5, 0}};
        CHECK(pool_group_pressure_full_bytes(5 * c10, groups, c10) == 7 * c10);
        groups = {{2, c10}, {3, 0}};
        CHECK(pool_group_pressure_full_bytes(5 * c10, groups, c10) == 10 * c10);

        // Rounding in the other direction used to suppress the Android
        // poller's cur < full check with a 4 MiB backing still missing.
        const auto skewed = partition_chunk_pool_targets(3, {1, 9}, {3, 27});
        groups = {{skewed[0], 40 * mib}, {skewed[1], 4 * mib}};
        const size_t skewed_base = (40 + 9 * 4) * mib;
        const size_t skewed_average = pool_chunk_bytes_from_base(skewed_base, 10, 1);
        const size_t current = skewed_base + (40 + 4) * mib;
        CHECK(current > pool_pressure_full_bytes(3, 10, 3, skewed_average, 0, 0));
        CHECK(pool_group_pressure_full_bytes(skewed_base, groups, skewed_average) == current + 4 * mib);
    }

    // ── P1: physical pool pressure must not be gated on logical resident.
    // Initial explicit pool: every growth backing is mapped but no logical
    // growth chunk is resident (resident == base_total). Low water still has
    // to trim the idle free-stack backings.
    {
        pool_pressure_state s;
        s.alive = 24; s.target = 24; s.floor = 0; s.free_entries = 24;
        s.trim_enabled = true;
        CHECK(decide_pool_pressure(true, false, s) == pool_pressure_action::trim_one);
        // Decode in flight: never unmap under an active graph.
        s.decode_active = true;
        CHECK(decide_pool_pressure(true, false, s) == pool_pressure_action::unbind_logical);
        s.decode_active = false;
        // trim disabled: physical unmap is not allowed; fall through to the
        // logical pager release path.
        s.trim_enabled = false;
        CHECK(decide_pool_pressure(true, false, s) == pool_pressure_action::unbind_logical);
        s.trim_enabled = true;
        // Free stack empty: need the pager (protection/base floor) before
        // unbinding a resident chunk.
        s.free_entries = 0;
        CHECK(decide_pool_pressure(true, false, s) == pool_pressure_action::unbind_logical);
        // floor protects the last mapped backings.
        s.free_entries = 4; s.alive = 2; s.floor = 2;
        CHECK(decide_pool_pressure(true, false, s) == pool_pressure_action::unbind_logical);
    }
    // Trim -> restore: the logical churn budget may have shrunk to base, but
    // the physical pool can still be restored up to its target.
    {
        pool_pressure_state s;
        s.alive = 0; s.target = 24; s.floor = 0; s.free_entries = 0;
        s.trim_enabled = true;
        CHECK(decide_pool_pressure(false, true, s) == pool_pressure_action::restore_one);
        CHECK(decide_pool_pressure(false, false, s) == pool_pressure_action::hold);
        s.alloc_blocked = true;
        CHECK(decide_pool_pressure(false, true, s) == pool_pressure_action::hold);
        s.alloc_blocked = false;
        s.alive = 24;
        CHECK(decide_pool_pressure(false, true, s) == pool_pressure_action::hold);
    }

    // ── P1: ordinary paging restore must satisfy BOTH the internal growth
    // watermark and the caller's high_mb + need_mb reserve, in 64-bit KiB.
    {
        const int64_t mib = 1024;
        const int64_t gib = 1024 * mib;
        // 4 GiB available: above internal 3 GiB, below caller 6 GiB reserve.
        CHECK(!pressure_restore_watermark_ok(4 * gib, 3 * gib, 6 * 1024, 0, 16 * mib));
        // Caller requirement met and chunk fits.
        CHECK(pressure_restore_watermark_ok(7 * gib, 3 * gib, 6 * 1024, 0, 16 * mib));
        // need_mb is added; negative is treated as zero.
        CHECK(!pressure_restore_watermark_ok(7 * gib, 3 * gib, 6 * 1024, 2048, 16 * mib));
        CHECK(pressure_restore_watermark_ok(8 * gib + 16 * mib, 3 * gib, 6 * 1024, 2048, 16 * mib));
        CHECK(pressure_restore_watermark_ok(7 * gib, 3 * gib, 6 * 1024, -5, 16 * mib));
        // Internal watermark is the stricter one.
        CHECK(!pressure_restore_watermark_ok(4 * gib, 5 * gib, 1024, 0, 16 * mib));
        // The next chunk's mapped bytes must fit above the reserve.
        CHECK(!pressure_restore_watermark_ok(6 * gib + 8 * mib, 3 * gib, 6 * 1024, 0, 16 * mib));
        CHECK(pressure_restore_watermark_ok(6 * gib + 16 * mib, 3 * gib, 6 * 1024, 0, 16 * mib));
    }

    // ── Mixed-quant chunk_pool partitioning (e.g. mix12_hybrid: 12 Q3_K + 28 Q2_K)
    {
        // Single homogeneous group: unchanged exact target.
        const auto single = partition_chunk_pool_targets(24, {40}, {80});
        CHECK(single.size() == 1 && single[0] == 24);

        // mix12_hybrid: 12 Q3_K compact + 28 Q2_K layers, 24 growth chunks -> 7 + 17 = 24.
        const auto mix12 = partition_chunk_pool_targets(24, {12, 28}, {24, 56});
        CHECK(mix12.size() == 2 && mix12[0] == 7 && mix12[1] == 17);

        // Minority group protection: {1, 39} with total=10 must not starve group 0.
        const auto minority = partition_chunk_pool_targets(10, {1, 39}, {2, 78});
        CHECK(minority.size() == 2 && minority[0] == 1 && minority[1] == 9);

        // Tiny budget smaller than group count: largest group gets the single chunk.
        const auto tiny = partition_chunk_pool_targets(1, {12, 28}, {24, 56});
        CHECK(tiny.size() == 2 && tiny[0] == 0 && tiny[1] == 1);

        // Tight per-group cap redistributes surplus cleanly to uncapped groups.
        const auto capped = partition_chunk_pool_targets(20, {20, 20}, {4, 40});
        CHECK(capped.size() == 2 && capped[0] == 4 && capped[1] == 16);

        // 3-way heterogeneous mix: {8, 12, 20}, total=30 -> {6, 9, 15}.
        const auto tri = partition_chunk_pool_targets(30, {8, 12, 20}, {16, 24, 40});
        CHECK(tri.size() == 3 && tri[0] == 6 && tri[1] == 9 && tri[2] == 15);

        // Balanced restore selection across mixed groups (lowest alive/target ratio first).
        std::vector<int32_t> alive = {0, 0};
        const std::vector<int32_t> target = {7, 17};
        for (int step = 0; step < 24; ++step) {
            const int32_t gid = select_pool_group_for_restore(alive, target);
            CHECK(gid == 0 || gid == 1);
            ++alive[(size_t) gid];
            // After step 0 (larger-deficit group 1 gets 1), step 1 immediately gives group 0 its first chunk.
            if (step == 0) CHECK(gid == 1);
            if (step == 1) CHECK(gid == 0);
        }
        CHECK(alive[0] == 7 && alive[1] == 17);
        CHECK(select_pool_group_for_restore(alive, target) == -1);
    }

    // ── Host model of mixed-quant chunk_pool alloc/steal/trim/restore isolation:
    // Group 0 = 12 Q3_K layers (target 7, chunk 24 MiB), Group 1 = 28 Q2_K layers (target 17, chunk 16 MiB).
    // Verifies zero cross-group ownership, balanced trim/restore, and ledger invariants.
    {
        struct entry { int32_t group = -1; size_t bytes = 0; bool alive = false; };
        const int32_t n_layers = 40;
        const int32_t k_chunks = 4;
        const int32_t base_chunks = 2;
        std::vector<int32_t> layer_group(n_layers, 1);
        for (int32_t il = 0; il < 12; ++il) layer_group[(size_t) il] = 0;
        const std::vector<int32_t> targets = partition_chunk_pool_targets(24, {12, 28}, {24, 56});
        const size_t group_bytes[2] = { 24ULL << 20, 16ULL << 20 };

        pool_ledger ledger;
        ledger.init((size_t) n_layers, (size_t) k_chunks);
        std::vector<entry> pool;
        std::vector<int32_t> grp_alive = {0, 0};
        size_t mapped_bytes = 0;

        // Allocate all 24 growth backings balanced across groups.
        for (int i = 0; i < 24; ++i) {
            const int32_t gid = select_pool_group_for_restore(grp_alive, targets);
            CHECK(gid >= 0);
            const int32_t idx = (int32_t) pool.size();
            pool.push_back({ gid, group_bytes[gid], true });
            ledger.push_free(idx);
            ++grp_alive[(size_t) gid];
            mapped_bytes += group_bytes[gid];
        }
        CHECK(grp_alive[0] == 7 && grp_alive[1] == 17);
        CHECK(mapped_bytes == 7 * group_bytes[0] + 17 * group_bytes[1]);

        auto take_free_group = [&](int32_t gid) -> int32_t {
            for (int32_t p = (int32_t) ledger.free.size() - 1; p >= 0; --p) {
                const int32_t idx = ledger.free[(size_t) p];
                if (pool[(size_t) idx].group == gid) {
                    ledger.free.erase(ledger.free.begin() + p);
                    return idx;
                }
            }
            return -1;
        };

        // Bind all 7 Q3_K chunks to group-0 layers; 8th Q3_K request must NOT steal a free Q2_K chunk!
        for (int32_t il = 0; il < 7; ++il) {
            const int32_t idx = take_free_group(0);
            CHECK(idx >= 0 && pool[(size_t) idx].group == 0);
            ledger.set_owner((size_t) il, (size_t) base_chunks, idx);
        }
        CHECK(take_free_group(0) == -1);           // Q3_K free list exhausted
        CHECK(ledger.free.size() == 17);           // all 17 Q2_K chunks remain untouched

        // Bind 10 Q2_K chunks to group-1 layers.
        for (int32_t il = 12; il < 22; ++il) {
            const int32_t idx = take_free_group(1);
            CHECK(idx >= 0 && pool[(size_t) idx].group == 1);
            ledger.set_owner((size_t) il, (size_t) base_chunks, idx);
        }
        CHECK(ledger.free.size() == 7);

        // Verify zero cross-group ownership across all layers and chunks.
        for (size_t il = 0; il < (size_t) n_layers; ++il) {
            for (size_t g = 0; g < (size_t) k_chunks; ++g) {
                const int32_t idx = ledger.owner_at(il, g);
                if (idx >= 0) {
                    CHECK(pool[(size_t) idx].group == layer_group[il]);
                }
            }
        }
        CHECK(ledger.check(nullptr, false));

        // Release one Q3_K chunk (il=0) and trim it to vacant, then restore it into Q3_K again.
        const int32_t rel = ledger.release_owner(0, (size_t) base_chunks);
        CHECK(rel >= 0 && pool[(size_t) rel].group == 0);
        ledger.push_free(rel);
        const int32_t trim_idx = take_free_group(0);
        CHECK(trim_idx == rel);
        mapped_bytes -= pool[(size_t) trim_idx].bytes;
        pool[(size_t) trim_idx] = { -1, 0, false };
        --grp_alive[0];
        ledger.push_vacant(trim_idx);
        CHECK(grp_alive[0] == 6 && grp_alive[1] == 17);
        CHECK(ledger.check(nullptr, false));

        // Restore must pick group 0 (6/7 < 17/17) and reuse the vacant slot with Q3_K layout.
        const int32_t restore_gid = select_pool_group_for_restore(grp_alive, targets);
        CHECK(restore_gid == 0);
        const int32_t reuse_idx = ledger.take_vacant();
        CHECK(reuse_idx == trim_idx);
        pool[(size_t) reuse_idx] = { restore_gid, group_bytes[restore_gid], true };
        ledger.push_free(reuse_idx);
        ++grp_alive[0];
        mapped_bytes += group_bytes[restore_gid];
        CHECK(grp_alive[0] == 7 && mapped_bytes == 7 * group_bytes[0] + 17 * group_bytes[1]);
        CHECK(ledger.check(nullptr, false));
    }

    std::printf("MOE-POOL-PLAN %s (%d failure(s))\n", g_fail ? "FAIL" : "PASS", g_fail);
    return g_fail ? 1 : 0;
}
