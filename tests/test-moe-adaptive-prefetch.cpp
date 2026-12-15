// Host unit tests for residency- and utility-aware adaptive lookahead depth
// control (src/llama-moe-adaptive-prefetch.h) and slot_manager exact prefetch
// utility tracking (src/llama-moe-slot-manager.h).

#include "llama-moe-adaptive-prefetch.h"
#include "llama-moe-config.h"
#include "llama-moe-slot-manager.h"

#include <cstdio>
#include <cstdlib>
#include <mutex>

static int g_failures = 0;

static void expect_true(const char * expr, bool ok, int line) {
    if (!ok) {
        ++g_failures;
        std::printf("FAIL %s:%d: %s\n", __FILE__, line, expr);
    }
}

static void expect_eq_ll(const char * expr, long long got, long long want, int line) {
    if (got != want) {
        ++g_failures;
        std::printf("FAIL %s:%d: %s = %lld, want %lld\n", __FILE__, line, expr, got, want);
    }
}

#define EXPECT_TRUE(expr)     expect_true(#expr, (bool)(expr), __LINE__)
#define EXPECT_EQ(expr, want) expect_eq_ll(#expr, (long long)(expr), (long long)(want), __LINE__)

static llama_moe::adaptive_lookahead_sample make_sample(
        uint32_t unique, uint32_t misses, uint32_t pf_pub, uint32_t pf_used,
        uint32_t res_slots = 208, uint32_t n_expert = 256) {
    llama_moe::adaptive_lookahead_sample s{};
    s.unique_experts = unique;
    s.demand_misses  = misses;
    s.pf_published   = pf_pub;
    s.pf_used        = pf_used;
    s.residency_num  = res_slots * 40;
    s.residency_den  = n_expert * 40;
    return s;
}

static void test_cold_stays_deep() {
    llama_moe::adaptive_lookahead_controller ctrl;
    llama_moe::adaptive_lookahead_config cfg;
    ctrl.configure(16, cfg);
    EXPECT_TRUE(ctrl.enabled());
    EXPECT_EQ(ctrl.effective_depth(), 16);

    // Cold R1: 75% hit rate, 55% prefetch hit rate -> must retain full depth=16
    for (int step = 0; step < 12; ++step) {
        const auto dec = ctrl.observe_decode_step(make_sample(1200, 300, 200, 110));
        EXPECT_TRUE(!dec.changed);
        EXPECT_EQ(ctrl.effective_depth(), 16);
    }
    const auto st = ctrl.snapshot();
    EXPECT_EQ(st.transitions_down, 0);
    EXPECT_EQ(st.transitions_up, 0);
}

static void test_warm_high_residency_steps_16_to_4_to_0() {
    llama_moe::adaptive_lookahead_controller ctrl;
    llama_moe::adaptive_lookahead_config cfg;
    ctrl.configure(16, cfg);

    // 4 warm steps with 95% cache hit and 23.5% prefetch hit -> step 16 -> 4
    llama_moe::adaptive_lookahead_decision dec{};
    for (int step = 0; step < 3; ++step) {
        dec = ctrl.observe_decode_step(make_sample(1200, 60, 400, 94));
        EXPECT_TRUE(!dec.changed);
        EXPECT_EQ(ctrl.effective_depth(), 16);
    }
    dec = ctrl.observe_decode_step(make_sample(1200, 60, 400, 94));
    EXPECT_TRUE(dec.changed);
    EXPECT_EQ(dec.prev_depth, 16);
    EXPECT_EQ(dec.new_depth, 4);
    EXPECT_EQ(ctrl.effective_depth(), 4);

    // Next 4 warm steps at depth=4 with 96.5% hit rate -> step 4 -> 0
    for (int step = 0; step < 3; ++step) {
        dec = ctrl.observe_decode_step(make_sample(1200, 42, 40, 14));
        EXPECT_TRUE(!dec.changed);
        EXPECT_EQ(ctrl.effective_depth(), 4);
    }
    dec = ctrl.observe_decode_step(make_sample(1200, 42, 40, 14));
    EXPECT_TRUE(dec.changed);
    EXPECT_EQ(dec.prev_depth, 4);
    EXPECT_EQ(dec.new_depth, 0);
    EXPECT_EQ(ctrl.effective_depth(), 0);

    // Further warm steps stay cleanly at 0
    for (int step = 0; step < 10; ++step) {
        dec = ctrl.observe_decode_step(make_sample(1200, 30, 0, 0));
        EXPECT_TRUE(!dec.changed);
        EXPECT_EQ(ctrl.effective_depth(), 0);
    }

    const auto st = ctrl.snapshot();
    EXPECT_EQ(st.transitions_down, 2);
    EXPECT_EQ(st.transitions_up, 0);
}

static void test_cold_shift_recovers_0_to_4_to_16() {
    llama_moe::adaptive_lookahead_controller ctrl;
    llama_moe::adaptive_lookahead_config cfg;
    ctrl.configure(16, cfg);

    // Reach depth=0 first
    for (int i = 0; i < 4; ++i) ctrl.observe_decode_step(make_sample(1200, 36, 400, 80));
    EXPECT_EQ(ctrl.effective_depth(), 4);
    for (int i = 0; i < 4; ++i) ctrl.observe_decode_step(make_sample(1200, 36, 30, 6));
    EXPECT_EQ(ctrl.effective_depth(), 0);

    // Deadband check: 93% hit (7% miss < 8% up threshold) stays at 0 (no oscillation!)
    for (int i = 0; i < 6; ++i) {
        const auto dec = ctrl.observe_decode_step(make_sample(1200, 84, 0, 0));
        EXPECT_TRUE(!dec.changed);
        EXPECT_EQ(ctrl.effective_depth(), 0);
    }

    // 1-step outlier blip (18% miss) followed by normal warm step (4% miss) must NOT flip
    EXPECT_TRUE(!ctrl.observe_decode_step(make_sample(1200, 216, 0, 0)).changed);
    EXPECT_TRUE(!ctrl.observe_decode_step(make_sample(1200, 48, 0, 0)).changed);
    EXPECT_EQ(ctrl.effective_depth(), 0);

    // Topic shift: 12% miss rate (88% hit) for 2 consecutive steps -> fast step-up 0 -> 4
    auto dec = ctrl.observe_decode_step(make_sample(1200, 144, 0, 0));
    EXPECT_TRUE(!dec.changed);
    dec = ctrl.observe_decode_step(make_sample(1200, 144, 0, 0));
    EXPECT_TRUE(dec.changed);
    EXPECT_EQ(dec.prev_depth, 0);
    EXPECT_EQ(dec.new_depth, 4);

    // Severe cold shift: 20% miss rate (80% hit) for 2 steps -> step-up 4 -> 16
    dec = ctrl.observe_decode_step(make_sample(1200, 240, 80, 48));
    EXPECT_TRUE(!dec.changed);
    dec = ctrl.observe_decode_step(make_sample(1200, 240, 80, 48));
    EXPECT_TRUE(dec.changed);
    EXPECT_EQ(dec.prev_depth, 4);
    EXPECT_EQ(dec.new_depth, 16);

    const auto st = ctrl.snapshot();
    EXPECT_EQ(st.transitions_up, 2);
}

static void test_prefill_reset_short_vs_long() {
    llama_moe::adaptive_lookahead_controller ctrl;
    llama_moe::adaptive_lookahead_config cfg;
    ctrl.configure(16, cfg);

    // Warm up to depth=0
    for (int i = 0; i < 4; ++i) ctrl.observe_decode_step(make_sample(1200, 30, 300, 60));
    for (int i = 0; i < 4; ++i) ctrl.observe_decode_step(make_sample(1200, 30, 20, 4));
    EXPECT_EQ(ctrl.effective_depth(), 0);

    // Short warm prompt (e.g. follow-up turn, 32 tokens, 0 cleared layers) preserves depth=0!
    auto dec = ctrl.on_prefill(32, 0);
    EXPECT_TRUE(!dec.changed);
    EXPECT_EQ(ctrl.effective_depth(), 0);

    // Long prompt (e.g. pp1024, 1024 tokens) proactively re-arms mid tier (4)
    dec = ctrl.on_prefill(1024, 0);
    EXPECT_TRUE(dec.changed);
    EXPECT_EQ(dec.prev_depth, 0);
    EXPECT_EQ(dec.new_depth, 4);

    // Prefill that clears >=4 decode layers immediately restores full depth (16)
    dec = ctrl.on_prefill(64, 8);
    EXPECT_TRUE(dec.changed);
    EXPECT_EQ(dec.prev_depth, 4);
    EXPECT_EQ(dec.new_depth, 16);
    EXPECT_EQ(ctrl.snapshot().prefill_resets, 2);
}

static void test_low_residency_device_protected_from_zero() {
    llama_moe::adaptive_lookahead_controller ctrl;
    llama_moe::adaptive_lookahead_config cfg;
    ctrl.configure(16, cfg);

    // Low-RAM / low-residency device: W=128/256 (50% < 60% min_residency_pct)
    // Trim 16->4 works on noisy tail, but depth=4 with 95% total hit (83% self-hit,
    // 70% pf_hit) MUST stay at depth=4 (zero 4<->0 oscillation!).
    for (int i = 0; i < 4; ++i) {
        ctrl.observe_decode_step(make_sample(1200, 72, 300, 75, /*res_slots=*/128, 256));
    }
    EXPECT_EQ(ctrl.effective_depth(), 4);

    for (int i = 0; i < 12; ++i) {
        const auto dec = ctrl.observe_decode_step(make_sample(1200, 56, 200, 140, /*res_slots=*/128, 256));
        EXPECT_TRUE(!dec.changed);
        EXPECT_EQ(ctrl.effective_depth(), 4);
    }

    // Even at high residency (208/256 = 81.25%), if depth=4 is actively hiding
    // 10% of accesses (self_hit=85% < 93.5%, pf_hit=60%), do NOT drop to 0!
    for (int i = 0; i < 8; ++i) {
        const auto dec = ctrl.observe_decode_step(make_sample(1200, 60, 200, 120, /*res_slots=*/208, 256));
        EXPECT_TRUE(!dec.changed);
        EXPECT_EQ(ctrl.effective_depth(), 4);
    }

    // Only when cache is genuinely self-sufficient (>=97.5% self_hit) does
    // a lower-residency window allow 0
    for (int i = 0; i < 4; ++i) {
        ctrl.observe_decode_step(make_sample(1200, 12, 10, 2, /*res_slots=*/96, 256));
    }
    EXPECT_EQ(ctrl.effective_depth(), 0);
}

static void test_rank_cap_expand_predicted_experts() {
    // 2 rows, horizon=2, block_stride=8 (ranks_total=16), active_width=2 ->
    // must slice only top-2 ranks of block kb without reading ranks 2..7!
    int32_t ids[32];
    for (int row = 0; row < 2; ++row) {
        for (int kb = 0; kb < 2; ++kb) {
            for (int r = 0; r < 8; ++r) {
                ids[row * 16 + kb * 8 + r] = kb * 100 + row * 10 + r;
            }
        }
    }
    std::vector<int32_t> pred;
    std::vector<uint8_t> seen;
    llama_moe::config::expand_predicted_experts(ids, 2, 16, /*kb=*/1, /*block_stride=*/8, /*active_width=*/2, 256, pred, seen);
    // Expected interleaved top-2 of block 1: row0 r0 (100), row1 r0 (110), row0 r1 (101), row1 r1 (111)
    EXPECT_EQ(pred.size(), 4);
    EXPECT_EQ(pred[0], 100);
    EXPECT_EQ(pred[1], 110);
    EXPECT_EQ(pred[2], 101);
    EXPECT_EQ(pred[3], 111);
}

static void test_configured_depths_and_disabled() {
    llama_moe::adaptive_lookahead_controller ctrl;
    llama_moe::adaptive_lookahead_config cfg;

    // Configured depth=4 -> 2 tiers [4, 0]
    ctrl.configure(4, cfg);
    EXPECT_EQ(ctrl.tier_count(), 2);
    EXPECT_EQ(ctrl.effective_depth(), 4);
    for (int i = 0; i < 4; ++i) ctrl.observe_decode_step(make_sample(1200, 24, 20, 4));
    EXPECT_EQ(ctrl.effective_depth(), 0);

    // Configured depth=0 -> inert
    ctrl.configure(0, cfg);
    EXPECT_TRUE(!ctrl.enabled());
    EXPECT_EQ(ctrl.effective_depth(), 0);

    // Disabled config -> stays fixed at 16
    cfg.enabled = false;
    ctrl.configure(16, cfg);
    EXPECT_TRUE(!ctrl.enabled());
    EXPECT_EQ(ctrl.effective_depth(), 16);
    for (int i = 0; i < 10; ++i) {
        const auto dec = ctrl.observe_decode_step(make_sample(1200, 0, 200, 0));
        EXPECT_TRUE(!dec.changed);
        EXPECT_EQ(ctrl.effective_depth(), 16);
    }
}

static void test_slot_manager_pf_fresh_tracking() {
    std::mutex mtx;
    // 16 experts, 4 slots, all cache, unified, pf_probation=false
    llama_moe::slot_manager mgr(mtx, 16, 4, 4, true, 4, /*pf_probation=*/false);

    // Prefetch experts 0 and 1
    auto q0 = mgr.enqueue(0, {1, 1});
    auto s0 = mgr.start_queued(q0.request);
    EXPECT_TRUE(s0.owner);
    EXPECT_TRUE(mgr.complete(s0.request));

    auto q1 = mgr.enqueue(1, {1, 1});
    auto s1 = mgr.start_queued(q1.request);
    EXPECT_TRUE(s1.owner);
    EXPECT_TRUE(mgr.complete(s1.request));

    // Demand-touch expert 0 -> counts as 1 pf_fresh hit; second touch does NOT double-count
    bool fresh_hit = false;
    mgr.touch(0, &fresh_hit);
    EXPECT_TRUE(fresh_hit);
    EXPECT_EQ(mgr.pf_utility_stats().used, 1);

    fresh_hit = true;
    mgr.touch(0, &fresh_hit);
    EXPECT_TRUE(!fresh_hit);
    EXPECT_EQ(mgr.pf_utility_stats().used, 1);

    // Fill remaining 2 free slots with demand experts 2, 3, then demand expert 4 evicts
    // oldest unused prefetch expert 1 -> counts as 1 wasted_evict!
    auto d2 = mgr.acquire(2, {2, 0});
    EXPECT_TRUE(d2.owner && mgr.complete(d2.request));
    auto d3 = mgr.acquire(3, {2, 0});
    EXPECT_TRUE(d3.owner && mgr.complete(d3.request));
    EXPECT_EQ(mgr.pf_utility_stats().wasted_evict, 0);

    auto d4 = mgr.acquire(4, {3, 0});
    EXPECT_TRUE(d4.owner && mgr.complete(d4.request));
    EXPECT_EQ(d4.victim.expert, 1);
    EXPECT_EQ(mgr.pf_utility_stats().wasted_evict, 1);
    EXPECT_EQ(mgr.pf_utility_stats().used, 1);
}

static void test_clear_legacy_pf_fresh_slot() {
    std::vector<uint8_t> fresh = { 0, 1, 1, 0 };

    // Evicting an unused fresh slot counts wasted once and clears the flag.
    EXPECT_TRUE(llama_moe::clear_legacy_pf_fresh_slot(fresh, 1, /*count_wasted=*/true));
    EXPECT_EQ(fresh[1], 0);
    EXPECT_TRUE(!llama_moe::clear_legacy_pf_fresh_slot(fresh, 1, /*count_wasted=*/true));

    // Discarding/rolling back/reusing a fresh slot with count_wasted=false clears
    // the stale bit without incrementing wasted evictions.
    EXPECT_TRUE(!llama_moe::clear_legacy_pf_fresh_slot(fresh, 2, /*count_wasted=*/false));
    EXPECT_EQ(fresh[2], 0);

    // Clearing a non-fresh slot never counts as wasted.
    EXPECT_TRUE(!llama_moe::clear_legacy_pf_fresh_slot(fresh, 0, /*count_wasted=*/true));
    EXPECT_EQ(fresh[0], 0);

    // Negative and out-of-bounds indices are safe no-ops.
    fresh[3] = 1;
    EXPECT_TRUE(!llama_moe::clear_legacy_pf_fresh_slot(fresh, -1, true));
    EXPECT_TRUE(!llama_moe::clear_legacy_pf_fresh_slot(fresh, 4, true));
    EXPECT_EQ(fresh[3], 1);
}

static void test_step_telemetry_keep_cleared() {
    llama_moe::adaptive_lookahead_controller ctrl;
    llama_moe::adaptive_lookahead_config cfg;
    ctrl.configure(16, cfg);

    // Converge to depth=0 first.
    for (int i = 0; i < 4; ++i) ctrl.observe_decode_step(make_sample(1200, 30, 300, 60));
    for (int i = 0; i < 4; ++i) ctrl.observe_decode_step(make_sample(1200, 30, 20, 4));
    EXPECT_EQ(ctrl.effective_depth(), 0);

    // Simulate prefetch_first_layer() clearing overlapping decode layers before
    // process(first_moe_layer) runs reset(/*keep_cleared=*/true).
    llama_moe::adaptive_step_telemetry tel{};
    tel.decode_layers         = 40;
    tel.unique                = 1200;
    tel.misses                = 24;
    tel.pf_used               = 5;
    tel.prefill_rows          = 16;
    tel.cleared_decode_layers = 8;

    tel.reset(/*keep_cleared=*/true);
    EXPECT_EQ(tel.decode_layers, 0);
    EXPECT_EQ(tel.unique, 0);
    EXPECT_EQ(tel.misses, 0);
    EXPECT_EQ(tel.pf_used, 0);
    EXPECT_EQ(tel.prefill_rows, 0);
    EXPECT_EQ(tel.cleared_decode_layers, 8);

    // Prefill step records prefill_rows=64 and commits: preserved cleared count
    // must trigger immediate full-depth restoration (0 -> 16).
    tel.prefill_rows = 64;
    auto dec = ctrl.on_prefill(tel.prefill_rows, tel.cleared_decode_layers);
    EXPECT_TRUE(dec.changed);
    EXPECT_EQ(dec.prev_depth, 0);
    EXPECT_EQ(dec.new_depth, 16);
    EXPECT_EQ(ctrl.effective_depth(), 16);

    // Commit boundary resets everything including cleared_decode_layers.
    tel.reset(/*keep_cleared=*/false);
    EXPECT_EQ(tel.cleared_decode_layers, 0);
}

int main() {
    test_cold_stays_deep();
    test_warm_high_residency_steps_16_to_4_to_0();
    test_cold_shift_recovers_0_to_4_to_16();
    test_prefill_reset_short_vs_long();
    test_low_residency_device_protected_from_zero();
    test_rank_cap_expand_predicted_experts();
    test_configured_depths_and_disabled();
    test_slot_manager_pf_fresh_tracking();
    test_clear_legacy_pf_fresh_slot();
    test_step_telemetry_keep_cleared();

    if (g_failures == 0) {
        std::printf("ALL test-moe-adaptive-prefetch checks PASSED\n");
        return 0;
    }
    std::printf("FAILED: %d check(s)\n", g_failures);
    return 1;
}
