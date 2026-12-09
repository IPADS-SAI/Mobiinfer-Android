// Host test: semi-global pool sizing plan (BUDGET/MAX_MAPS/reserve/slots).
#include "../src/llama-moe-pool-plan.h"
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

    std::printf("MOE-POOL-PLAN %s (%d failure(s))\n", g_fail ? "FAIL" : "PASS", g_fail);
    return g_fail ? 1 : 0;
}
