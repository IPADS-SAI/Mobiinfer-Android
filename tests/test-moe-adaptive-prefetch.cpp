// Host unit tests for residency- and utility-aware adaptive lookahead depth
// control (src/llama-moe-adaptive-prefetch.h) and slot_manager exact prefetch
// utility tracking (src/llama-moe-slot-manager.h).

#include "llama-moe-adaptive-prefetch.h"
#include "llama-moe-config.h"
#include "llama-moe-prefetch-schedule.h"
#include "llama-moe-slot-manager.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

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

    // Next 4 warm steps at depth=4 with 96.5% hit rate and low prefetch hit
    // rate (30% < 35%) -> step 4 -> 0
    for (int step = 0; step < 3; ++step) {
        dec = ctrl.observe_decode_step(make_sample(1200, 42, 40, 12));
        EXPECT_TRUE(!dec.changed);
        EXPECT_EQ(ctrl.effective_depth(), 4);
    }
    dec = ctrl.observe_decode_step(make_sample(1200, 42, 40, 12));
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

static void test_precision_consensus_filter_far_and_near() {
    // 6 verify rows x ranks_total=16 (horizon=2, block_stride=8, active_width=8)
    // Layout: [ranks_total=16, rows=6], block kb=0 = cols 0..7 (near), kb=1 = cols 8..15 (far).
    std::vector<int32_t> ids(6 * 16, -1);
    auto set_row = [&](int row, int kb, const std::vector<int32_t> & vals) {
        for (size_t r = 0; r < vals.size(); ++r) {
            ids[(size_t) row * 16 + (size_t) kb * 8 + r] = vals[r];
        }
    };

    // Expert 42: 4-token consensus at ranks 2,2,3,2 -> score = 9+9+7+9 + 3*8 = 58 (#1!)
    // Expert 10: 2-token consensus at ranks 0,1     -> score = 16+12   + 1*8 = 36 (#2!)
    // Expert 20: single-token rank 0 (row 0)        -> score = 16            (#3!)
    // Expert 30: single-token rank 1 (row 1)        -> score = 12            (#4!)
    // Expert 50: single-token rank 2 (row 2)        -> score = 9  (kept near, dropped far!)
    // Expert 60: single-token rank 5 (row 3)        -> score = 4  (dropped both near & far!)
    // Expert 70: 2-token consensus at rank 6,7      -> dropped far (rank>=6), kept near!
    set_row(0, 1, { 20, 10, 42, 61, 62, 63, 70, 71 });
    set_row(1, 1, { 10, 30, 42, 64, 65, 66, 72, 70 });
    set_row(2, 1, { 21, 31, 50, 42, 67, 68, 73, 74 });
    set_row(3, 1, { 22, 32, 42, 69, 75, 60, 76, 77 });
    set_row(4, 1, { 23, 33, 78, 79, 80, 81, 82, 83 });
    set_row(5, 1, { 24, 34, 84, 85, 86, 87, 88, 89 });

    std::vector<int32_t> pred;
    // Far horizon (k=2): consensus 42 (#1), consensus 10 (#2), then rank-0/1 singles;
    // single-token rank>=2 (50, 60) and out-of-scan rank>=6 consensus (70) MUST be excluded!
    llama_moe::precision_filter_predicted_experts(
        ids.data(), /*rows=*/6, /*ranks_total=*/16, /*kb=*/1,
        /*block_stride=*/8, /*active_width=*/8, /*n_expert=*/256,
        /*far_horizon=*/true, pred);
    EXPECT_TRUE(pred.size() >= 4);
    EXPECT_EQ(pred[0], 42);
    EXPECT_EQ(pred[1], 10);
    EXPECT_EQ(pred[2], 20);
    EXPECT_TRUE(std::find(pred.begin(), pred.end(), 30) != pred.end());
    EXPECT_TRUE(std::find(pred.begin(), pred.end(), 50) == pred.end());
    EXPECT_TRUE(std::find(pred.begin(), pred.end(), 60) == pred.end());
    EXPECT_TRUE(std::find(pred.begin(), pred.end(), 70) == pred.end());

    // Near horizon (k=1) on same matrix: 50 (single rank 2) and 70 (2-vote rank 6,7) admitted;
    // single-token rank>=4 (60) rejected!
    llama_moe::precision_filter_predicted_experts(
        ids.data(), 6, 16, /*kb=*/1, 8, 8, 256,
        /*far_horizon=*/false, pred);
    EXPECT_EQ(pred[0], 42);
    EXPECT_EQ(pred[1], 10);
    EXPECT_TRUE(std::find(pred.begin(), pred.end(), 50) != pred.end());
    EXPECT_TRUE(std::find(pred.begin(), pred.end(), 70) != pred.end());
    EXPECT_TRUE(std::find(pred.begin(), pred.end(), 60) == pred.end());

    // Hard candidate cap respected.
    llama_moe::precision_filter_predicted_experts(
        ids.data(), 6, 16, /*kb=*/1, 8, 8, 256,
        /*far_horizon=*/false, pred, /*max_candidates=*/3);
    EXPECT_EQ(pred.size(), 3);
    EXPECT_EQ(pred[0], 42);
    EXPECT_EQ(pred[1], 10);
    EXPECT_EQ(pred[2], 20);
}

static void test_high_byte_pack_waste_aware_uncached_cap() {
    // Q4_K (~1.79 MiB/expert): base uncached cap 4 (far=2), tightens to 3/1 and 2/1 under waste.
    llama_moe::adaptive_lookahead_controller q4;
    llama_moe::adaptive_lookahead_config cfg;
    q4.configure(16, cfg);
    q4.set_pack_bytes(1871872u); // ~1.79 MiB
    EXPECT_EQ(q4.effective_uncached_cap(/*far=*/false), 4);
    EXPECT_EQ(q4.effective_uncached_cap(/*far=*/true), 2);

    // 2 steps at 45% pf_hit (<52%) -> tightens to 3/1 without stepping depth down
    q4.observe_decode_step(make_sample(1200, 144, 100, 45, /*res_slots=*/96, 256));
    q4.observe_decode_step(make_sample(1200, 144, 100, 45, /*res_slots=*/96, 256));
    EXPECT_EQ(q4.effective_uncached_cap(false), 3);
    EXPECT_EQ(q4.effective_uncached_cap(true), 1);

    // 4 steps at 32% pf_hit (<38% severe waste on Q4_K) -> tightens to 2/1 AND steps depth 16->4!
    llama_moe::adaptive_lookahead_decision dec{};
    for (int i = 0; i < 4; ++i) {
        dec = q4.observe_decode_step(make_sample(1200, 144, 100, 32, /*res_slots=*/96, 256));
    }
    EXPECT_EQ(q4.effective_depth(), 4);

    // Good utility (>=52% pf_hit) restores cap to 4/2
    for (int i = 0; i < 2; ++i) {
        q4.observe_decode_step(make_sample(1200, 144, 80, 56, /*res_slots=*/96, 256));
    }
    EXPECT_EQ(q4.effective_uncached_cap(false), 4);
    EXPECT_EQ(q4.effective_uncached_cap(true), 2);

    // Q2_K (~1.01 MiB/expert) at W=192 (75% residency): generous 8/4 base cap so W=192 has zero regression
    llama_moe::adaptive_lookahead_controller q2;
    q2.configure(16, cfg);
    q2.set_pack_profile(1064960u, 75.0);
    EXPECT_EQ(q2.effective_uncached_cap(false), 8);
    EXPECT_EQ(q2.effective_uncached_cap(true), 4);

    // Q2_K extreme low-RAM W=32 (12.5% residency): tight 3/1 base cap, 2/1 on waste, 4/2 on >=62% pf_hit
    llama_moe::adaptive_lookahead_controller q2_w32;
    q2_w32.configure(16, cfg);
    q2_w32.set_pack_profile(1064960u, 12.5);
    EXPECT_EQ(q2_w32.effective_uncached_cap(false), 3);
    EXPECT_EQ(q2_w32.effective_uncached_cap(true), 1);
    q2_w32.observe_decode_step(make_sample(1200, 500, 80, 28, /*res_slots=*/32, 256));
    q2_w32.observe_decode_step(make_sample(1200, 500, 80, 28, /*res_slots=*/32, 256));
    EXPECT_EQ(q2_w32.effective_uncached_cap(false), 2);
    EXPECT_EQ(q2_w32.effective_uncached_cap(true), 1);

    // Q2_K low-RAM W=64 (25.0% residency): 4/2 base cap, tightens to 2/1 under waste
    // WITHOUT oscillating 16 <-> 4 when hit_pct=80% (< 88% hysteresis floor).
    llama_moe::adaptive_lookahead_controller q2_w64;
    q2_w64.configure(16, cfg);
    q2_w64.set_pack_profile(1064960u, 25.0);
    EXPECT_EQ(q2_w64.effective_uncached_cap(false), 4);
    EXPECT_EQ(q2_w64.effective_uncached_cap(true), 2);
    for (int i = 0; i < 8; ++i) {
        const auto d = q2_w64.observe_decode_step(make_sample(1200, 240, 100, 34, /*res_slots=*/64, 256));
        EXPECT_TRUE(!d.changed);
    }
    EXPECT_EQ(q2_w64.effective_depth(), 16);
    EXPECT_EQ(q2_w64.effective_uncached_cap(false), 2);
    EXPECT_EQ(q2_w64.effective_uncached_cap(true), 1);

    // Q2_K W=192 warm self-sufficient where prefetch rescues a negligible share
    // of misses (pf_saved_share = 2/24 = 8.3% < 10%) MUST still step 16 -> 4 -> 0
    // even when precision-gated pf_hit is high (66.7% > 42%)!
    llama_moe::adaptive_lookahead_controller q2_warm;
    q2_warm.configure(16, cfg);
    q2_warm.set_pack_profile(1064960u, 75.0);
    for (int i = 0; i < 4; ++i) {
        q2_warm.observe_decode_step(make_sample(1200, 22, 3, 2, /*res_slots=*/192, 256));
    }
    EXPECT_EQ(q2_warm.effective_depth(), 4);
    for (int i = 0; i < 4; ++i) {
        q2_warm.observe_decode_step(make_sample(1200, 22, 3, 2, /*res_slots=*/192, 256));
    }
    EXPECT_EQ(q2_warm.effective_depth(), 0);
}

static void test_saved_miss_share_retains_active_prefetch_and_steps_down_low_utility() {
    llama_moe::adaptive_lookahead_config cfg;

    // 1. Regression for pf_share denominator bug:
    //    High-residency warm/long-ctx decode (W=192/256 = 75%, self_hit = 97.5%)
    //    with pf_used = 10/step, unique = 1200, misses = 20, pf_pub = 22:
    //      - Old pf_share = 10/1200 = 0.83% (< 1.5%) falsely killed depth 4 -> 0!
    //      - True saved-miss share = 10/(10+20) = 33.3% (>= 12%), pf_hit = 45.5% (>= 35%).
    //    MUST stay active at depth=4 and never drop to 0!
    {
        llama_moe::adaptive_lookahead_controller ctrl;
        ctrl.configure(16, cfg);
        ctrl.set_pack_profile(1064960u, 75.0);

        // Trim 16 -> 4 via noisy tail first
        for (int i = 0; i < 4; ++i) {
            ctrl.observe_decode_step(make_sample(1200, 30, 80, 24, /*res_slots=*/192, 256));
        }
        EXPECT_EQ(ctrl.effective_depth(), 4);

        // At depth=4: rescuing 10 out of 30 non-resident experts (33.3%) at 45.5% pf_hit
        for (int i = 0; i < 16; ++i) {
            const auto dec = ctrl.observe_decode_step(make_sample(1200, 20, 22, 10, /*res_slots=*/192, 256));
            EXPECT_TRUE(!dec.changed);
            EXPECT_EQ(ctrl.effective_depth(), 4);
        }

        // Even right at the 35.0% pf_hit boundary (pf_pub=20, pf_used=7, misses=20 ->
        // saved_share = 7/27 = 25.9%, pf_hit = 35.0%), MUST stay at depth=4!
        for (int i = 0; i < 8; ++i) {
            const auto dec = ctrl.observe_decode_step(make_sample(1200, 20, 20, 7, /*res_slots=*/192, 256));
            EXPECT_TRUE(!dec.changed);
            EXPECT_EQ(ctrl.effective_depth(), 4);
        }

        // High-precision moderate saved-share (saved_share = 8/68 = 11.8% >= 10%,
        // pf_hit = 66.7%) MUST also stay at depth=4 without 4->0->4 churn!
        for (int i = 0; i < 8; ++i) {
            const auto dec = ctrl.observe_decode_step(make_sample(1200, 60, 12, 8, /*res_slots=*/192, 256));
            EXPECT_TRUE(!dec.changed);
            EXPECT_EQ(ctrl.effective_depth(), 4);
        }

        // B=1 decode scale (unique=320, misses=10, pf_pub=10, pf_used=4 ->
        // saved_share = 4/14 = 28.6%, pf_hit = 40.0%) MUST also stay at depth=4!
        for (int i = 0; i < 8; ++i) {
            const auto dec = ctrl.observe_decode_step(make_sample(320, 10, 10, 4, /*res_slots=*/192, 256));
            EXPECT_TRUE(!dec.changed);
            EXPECT_EQ(ctrl.effective_depth(), 4);
        }
    }

    // 2. Edge case: non_self == 0 (sum_misses == 0 && sum_pf_use == 0, 100% cache hit).
    //    Must not divide by zero and must cleanly step 16 -> 4 -> 0 with zero oscillation.
    {
        llama_moe::adaptive_lookahead_controller ctrl;
        ctrl.configure(16, cfg);
        for (int i = 0; i < 4; ++i) {
            ctrl.observe_decode_step(make_sample(1200, 0, 0, 0, /*res_slots=*/236, 256));
        }
        EXPECT_EQ(ctrl.effective_depth(), 4);
        llama_moe::adaptive_lookahead_decision dec{};
        for (int i = 0; i < 4; ++i) {
            dec = ctrl.observe_decode_step(make_sample(1200, 0, 0, 0, /*res_slots=*/236, 256));
        }
        EXPECT_TRUE(dec.changed);
        EXPECT_EQ(dec.new_depth, 0);
        EXPECT_EQ(ctrl.effective_depth(), 0);
        EXPECT_TRUE(dec.win_pf_saved_share_pct == 0.0);
        EXPECT_TRUE(std::string(dec.reason) == "warm_self_sufficient");
    }

    // 3. Edge case: ultra-warm cache (99.8% self_hit, misses=1, pf_pub=2, pf_used=1 ->
    //    saved_share=50% and pf_hit=50%, but only 1 expert/step rescued < 2.0 min floor).
    //    Must still step 4 -> 0 cleanly without getting stuck at depth=4 for 1 expert/step.
    {
        llama_moe::adaptive_lookahead_controller ctrl;
        ctrl.configure(4, cfg);
        llama_moe::adaptive_lookahead_decision dec{};
        for (int i = 0; i < 4; ++i) {
            dec = ctrl.observe_decode_step(make_sample(1200, 1, 2, 1, /*res_slots=*/236, 256));
        }
        EXPECT_TRUE(dec.changed);
        EXPECT_EQ(dec.new_depth, 0);
        EXPECT_EQ(ctrl.effective_depth(), 0);
        EXPECT_TRUE(std::string(dec.reason) == "warm_self_sufficient");
    }

    // 4. Genuine low-utility step-down (both low pf_hit AND low saved_share) + no oscillation:
    //    a) Low pf_hit (25% < 35%) even with high saved_share (33.3%) -> warm_low_pf_util
    {
        llama_moe::adaptive_lookahead_controller ctrl;
        ctrl.configure(4, cfg);
        llama_moe::adaptive_lookahead_decision dec{};
        for (int i = 0; i < 4; ++i) {
            dec = ctrl.observe_decode_step(make_sample(1200, 20, 40, 10, /*res_slots=*/192, 256));
        }
        EXPECT_TRUE(dec.changed);
        EXPECT_EQ(dec.new_depth, 0);
        EXPECT_TRUE(std::string(dec.reason) == "warm_low_pf_util");

        // After stepping to 0, total misses = 30/1200 = 2.5% (< 8% up threshold) -> zero oscillation!
        for (int i = 0; i < 12; ++i) {
            const auto d = ctrl.observe_decode_step(make_sample(1200, 30, 0, 0, /*res_slots=*/192, 256));
            EXPECT_TRUE(!d.changed);
            EXPECT_EQ(ctrl.effective_depth(), 0);
        }
        EXPECT_EQ(ctrl.snapshot().transitions_up, 0);
    }

    //    b) High pf_hit (66.7% >= 35%) but low saved_share (3/48 = 6.25% < 12%) -> warm_self_sufficient
    {
        llama_moe::adaptive_lookahead_controller ctrl;
        ctrl.configure(4, cfg);
        llama_moe::adaptive_lookahead_decision dec{};
        for (int i = 0; i < 4; ++i) {
            dec = ctrl.observe_decode_step(make_sample(1200, 45, 5, 3, /*res_slots=*/192, 256));
        }
        EXPECT_TRUE(dec.changed);
        EXPECT_EQ(dec.new_depth, 0);
        EXPECT_TRUE(std::string(dec.reason) == "warm_self_sufficient");

        // After stepping to 0, total misses = 48/1200 = 4.0% (< 8% up threshold) -> zero oscillation!
        for (int i = 0; i < 12; ++i) {
            const auto d = ctrl.observe_decode_step(make_sample(1200, 48, 0, 0, /*res_slots=*/192, 256));
            EXPECT_TRUE(!d.changed);
            EXPECT_EQ(ctrl.effective_depth(), 0);
        }
        EXPECT_EQ(ctrl.snapshot().transitions_up, 0);
    }
}

static void test_non_tight_w128_no_oscillation_and_median_pack_bytes() {
    llama_moe::adaptive_lookahead_config cfg;

    // 1. P1-2b: Non-tight regime (IQ2_NL_G16 / Q2_K ~1.01 MiB/expert at W=128/256 = 50%
    //    residency > 40%): hit_pct = 80% (miss_pct = 20% >= 16% up_to_high_miss_pct) with
    //    severe waste (pf_hit = 20% < 28%). Must NOT oscillate 16 -> 4 (severe_pf_waste)
    //    and 4 -> 16 (miss_spike_to_high); must stay at depth=16 and throttle uncached cap.
    {
        llama_moe::adaptive_lookahead_controller ctrl;
        ctrl.configure(16, cfg);
        ctrl.set_pack_profile(1064960u, 50.0);
        EXPECT_EQ(ctrl.effective_uncached_cap(false), 8);
        EXPECT_EQ(ctrl.effective_uncached_cap(true), 4);

        for (int i = 0; i < 20; ++i) {
            const auto dec = ctrl.observe_decode_step(make_sample(1200, 240, 100, 20, /*res_slots=*/128, 256));
            EXPECT_TRUE(!dec.changed);
            EXPECT_EQ(ctrl.effective_depth(), 16);
        }
        EXPECT_EQ(ctrl.snapshot().transitions_down, 0);
        EXPECT_EQ(ctrl.snapshot().transitions_up, 0);
        EXPECT_EQ(ctrl.effective_uncached_cap(false), 4);
        EXPECT_EQ(ctrl.effective_uncached_cap(true), 2);

        // Once hit_pct rises into [88%, 90%) (above the anti-oscillation floor, below
        // trim_hit_rate_pct), severe_pf_waste cleanly steps 16 -> 4 with zero bounce-back.
        llama_moe::adaptive_lookahead_decision dec{};
        for (int i = 0; i < 4; ++i) {
            dec = ctrl.observe_decode_step(make_sample(1200, 132, 100, 20, /*res_slots=*/128, 256));
        }
        EXPECT_TRUE(dec.changed);
        EXPECT_EQ(dec.prev_depth, 16);
        EXPECT_EQ(dec.new_depth, 4);
        EXPECT_TRUE(std::string(dec.reason) == "severe_pf_waste");
    }

    // 2. P1-3: compute_median_pack_bytes() handles uniform, mixed-quant (Mix23 where L0 and
    //    last layer are Q4_K while interior layers are Q2_K), 50/50 split (conservative upper
    //    median), zero-only, and empty inputs.
    {
        constexpr size_t kQ2 = 1064960u; // ~1.01 MiB
        constexpr size_t kQ3 = 1363148u; // ~1.30 MiB
        constexpr size_t kQ4 = 1871872u; // ~1.79 MiB

        EXPECT_EQ(llama_moe::compute_median_pack_bytes({}), 0);
        EXPECT_EQ(llama_moe::compute_median_pack_bytes({0, 0, 0}), 0);
        EXPECT_EQ(llama_moe::compute_median_pack_bytes({kQ2, kQ2, kQ2}), kQ2);

        // Mix23-like: L0 and L39 are Q4_K, L1..L38 are Q2_K, plus disabled 0 entries -> median is Q2_K!
        std::vector<size_t> mix23 = { kQ4, 0, kQ2, kQ2, kQ2, kQ2, kQ2, kQ3, kQ4 };
        EXPECT_EQ(llama_moe::compute_median_pack_bytes(mix23), kQ2);

        // 50/50 split -> upper median picks tighter Q4_K cap
        EXPECT_EQ(llama_moe::compute_median_pack_bytes({kQ2, kQ4, kQ2, kQ4}), kQ4);
    }
}

static void test_configure_initial_residency_and_zero_pub_guard() {
    llama_moe::adaptive_lookahead_config cfg{};
    cfg.enabled = true;
    cfg.pack_bytes_per_expert = 1064960u;
    cfg.initial_residency_pct = 15.0; // <= 20% -> tight cap (3/1) immediately from configure()!
    cfg.severe_waste_min_pub  = 0;    // edge case: must NOT divide by zero when r_pub == 0!

    llama_moe::adaptive_lookahead_controller ctrl;
    ctrl.configure(16, cfg);
    EXPECT_EQ(ctrl.effective_uncached_cap(false), 3);
    EXPECT_EQ(ctrl.effective_uncached_cap(true), 1);

    // 2 decode steps with pf_published == 0 must not divide by zero or corrupt caps.
    ctrl.observe_decode_step(make_sample(1200, 400, 0, 0, /*res_slots=*/32, 256));
    ctrl.observe_decode_step(make_sample(1200, 400, 0, 0, /*res_slots=*/32, 256));
    EXPECT_EQ(ctrl.effective_uncached_cap(false), 3);
    EXPECT_EQ(ctrl.effective_uncached_cap(true), 1);

    // Re-configuring with fresh config resets last_residency_pct_ cleanly.
    cfg.initial_residency_pct = 75.0;
    ctrl.configure(16, cfg);
    EXPECT_EQ(ctrl.effective_uncached_cap(false), 8);
    EXPECT_EQ(ctrl.effective_uncached_cap(true), 4);
}

static void test_phase_b_demand_gate_concurrency_and_unwind() {
    llama_moe::demand_priority_gate gate;

    // 1. Scoped before wait_managed(): background prefetch blocks during Phase-B
    //    install_pending(), then wakes immediately when scope exits so a subsequent
    //    wait_managed() on that prefetch completes with zero deadlock.
    auto wait_for_prefetch = [&](uint64_t previous_waits) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (gate.snapshot().prefetch_waits == previous_waits && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::yield();
        }
        EXPECT_EQ(gate.snapshot().prefetch_waits, previous_waits + 1);
    };

    std::atomic<bool> install_done{false};
    std::atomic<bool> pf_passed{false};
    bool saw_install = false;
    std::thread prefetch_worker;
    {
        // Establish demand before the worker can take the no-demand fast path.
        auto demand_guard = gate.acquire_demand();
        const auto waits = gate.snapshot().prefetch_waits;
        prefetch_worker = std::thread([&]() {
            const bool ok = gate.wait_if_demand_active();
            saw_install = install_done.load(std::memory_order_acquire);
            pf_passed.store(ok, std::memory_order_release);
        });
        wait_for_prefetch(waits);
        EXPECT_TRUE(!pf_passed.load(std::memory_order_acquire));
        install_done.store(true, std::memory_order_release);
    } // Release demand before joining the prefetch worker.
    prefetch_worker.join();
    EXPECT_TRUE(pf_passed.load());
    EXPECT_TRUE(saw_install);

    // 2. Exception unwind inside Phase-B releases demand_guard cleanly.
    try {
        auto demand_guard = gate.acquire_demand();
        throw std::runtime_error("simulated Phase-B UFS error");
    } catch (const std::runtime_error &) {
    }
    EXPECT_TRUE(gate.wait_if_demand_active());

    // 3. Shutdown close() wakes a blocked prefetch worker immediately.
    auto hold = gate.acquire_demand();
    std::atomic<bool> woke_false{false};
    const auto waits = gate.snapshot().prefetch_waits;
    std::thread blocked_pf([&]() {
        const bool ok = gate.wait_if_demand_active();
        woke_false.store(!ok, std::memory_order_release);
    });
    wait_for_prefetch(waits);
    gate.close();
    blocked_pf.join();
    EXPECT_TRUE(woke_false.load());
}

static void test_high_precision_pf_retention_and_severe_cold_wake() {
    llama_moe::adaptive_lookahead_controller ctrl;
    llama_moe::adaptive_lookahead_config cfg;
    ctrl.configure(4, cfg);

    // 12 of the 49 non-resident experts are prefetched, even though
    // prefetch contributes only 1.2% of all hits.
    for (int step = 0; step < 8; ++step) {
        const auto dec = ctrl.observe_decode_step(make_sample(1000, 37, 16, 12, /*res_slots=*/192, 256));
        EXPECT_TRUE(!dec.changed);
        EXPECT_EQ(ctrl.effective_depth(), 4);
    }

    // At 97.5% self-hit, six saved reads still rescue 24% of misses.
    // Keep the saved-miss gate from dev even at this high residency.
    for (int step = 0; step < 4; ++step) {
        const auto dec = ctrl.observe_decode_step(make_sample(1000, 19, 10, 6, 192, 256));
        EXPECT_TRUE(!dec.changed);
    }

    // A negligible number of saved reads permits a transition to zero.
    llama_moe::adaptive_lookahead_decision dec{};
    for (int step = 0; step < 4; ++step) {
        dec = ctrl.observe_decode_step(make_sample(1000, 1, 1, 1, 192, 256));
    }
    EXPECT_TRUE(dec.changed);
    EXPECT_EQ(dec.prev_depth, 4);
    EXPECT_EQ(dec.new_depth, 0);
    EXPECT_EQ(ctrl.effective_depth(), 0);

    // Wait out up_cooldown (2 steps) in warm state
    ctrl.observe_decode_step(make_sample(1000, 20, 0, 0, 192, 256));
    ctrl.observe_decode_step(make_sample(1000, 20, 0, 0, 192, 256));
    EXPECT_EQ(ctrl.effective_depth(), 0);

    // 1-step moderate outlier (18% miss < 22% severe threshold) stays at 0
    dec = ctrl.observe_decode_step(make_sample(1000, 180, 0, 0, 192, 256));
    EXPECT_TRUE(!dec.changed);
    EXPECT_EQ(ctrl.effective_depth(), 0);
    ctrl.observe_decode_step(make_sample(1000, 20, 0, 0, 192, 256));

    // Severe domain-switch cold storm (24% miss >= 22%): wakes 0 -> 4 in 1 step!
    dec = ctrl.observe_decode_step(make_sample(1000, 240, 0, 0, 192, 256));
    EXPECT_TRUE(dec.changed);
    EXPECT_EQ(dec.prev_depth, 0);
    EXPECT_EQ(dec.new_depth, 4);
    EXPECT_EQ(ctrl.effective_depth(), 4);
}

static void test_graph_flip_hysteresis_and_dwell_cooldown() {
    llama_moe::adaptive_lookahead_config cfg;

    // 1. Wide 5.0 pp deadband (enter 0 at >= 95.0% self-hit vs exit 0 at <= 90.0% hit):
    //    noisy prose fluctuating between 90.5% and 94.5% hit rate must trigger ZERO graph flips.
    {
        llama_moe::adaptive_lookahead_controller ctrl;
        ctrl.configure(4, cfg);
        for (int i = 0; i < 4; ++i) {
            ctrl.observe_decode_step(make_sample(1200, 36, 10, 2, /*res_slots=*/192, 256)); // 96.8% self-hit -> 0
        }
        EXPECT_EQ(ctrl.effective_depth(), 0);
        uint64_t flips = 0;
        for (int step = 0; step < 120; ++step) {
            // Alternating 90.8% hit (9.2% miss < 10.0%) and 94.2% hit (5.8% miss)
            const uint32_t misses = (step % 4 < 2) ? 110u : 70u;
            const auto dec = ctrl.observe_decode_step(make_sample(1200, misses, 0, 0, /*res_slots=*/192, 256));
            if (dec.changed && ((dec.prev_depth == 0) != (dec.new_depth == 0))) {
                ++flips;
            }
        }
        EXPECT_EQ(flips, 0);
        EXPECT_EQ(ctrl.effective_depth(), 0);
    }

    // 2. Adversarial 500-step alternating 96.5% / 88.0% workload (historically caused >100
    //    4<->0 HTP graph_flip=1 rebuilds): dwell cooldown + exponential backoff must keep
    //    graph flips <= 12 (>90% reduction vs legacy ~121 flips).
    {
        llama_moe::adaptive_lookahead_controller ctrl;
        ctrl.configure(16, cfg);
        uint64_t graph_flips = 0;
        for (int step = 0; step < 500; ++step) {
            const bool warm_burst = ((step / 6) % 2) == 0;
            const uint32_t misses = warm_burst ? 42u : 144u; // 96.5% vs 88.0% hit
            const uint32_t pf_pub = ctrl.effective_depth() > 0 ? 20u : 0u;
            const uint32_t pf_use = ctrl.effective_depth() > 0 ? 4u  : 0u;
            const auto dec = ctrl.observe_decode_step(make_sample(1200, misses, pf_pub, pf_use, /*res_slots=*/192, 256));
            if (dec.changed && ((dec.prev_depth == 0) != (dec.new_depth == 0))) {
                ++graph_flips;
            }
        }
        EXPECT_TRUE(graph_flips <= 12);

        // Long prefill resets exponential dwell backoff so a new prompt converges promptly.
        ctrl.on_prefill(512, 8);
        EXPECT_EQ(ctrl.effective_depth(), 16);
        for (int i = 0; i < 4; ++i) ctrl.observe_decode_step(make_sample(1200, 36, 400, 80, /*res_slots=*/192, 256));
        EXPECT_EQ(ctrl.effective_depth(), 4);
        for (int i = 0; i < 4; ++i) ctrl.observe_decode_step(make_sample(1200, 36, 20, 4, /*res_slots=*/192, 256));
        EXPECT_EQ(ctrl.effective_depth(), 0);
    }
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
    test_precision_consensus_filter_far_and_near();
    test_high_byte_pack_waste_aware_uncached_cap();
    test_saved_miss_share_retains_active_prefetch_and_steps_down_low_utility();
    test_non_tight_w128_no_oscillation_and_median_pack_bytes();
    test_configure_initial_residency_and_zero_pub_guard();
    test_phase_b_demand_gate_concurrency_and_unwind();
    test_high_precision_pf_retention_and_severe_cold_wake();
    test_graph_flip_hysteresis_and_dwell_cooldown();

    if (g_failures == 0) {
        std::printf("ALL test-moe-adaptive-prefetch checks PASSED\n");
        return 0;
    }
    std::printf("FAILED: %d check(s)\n", g_failures);
    return 1;
}
