// Host-only unit test for P1-I.1 Adaptive DMA Transfer / Bus-Master Pacing.
// Exercises BOTH:
//   1) Exact production in-DSP pacing & single-flight drain code in htp/dma-queue.h
//   2) Host-side htp-bw-controller.h (Modes 0/1/2/3, Mode 3 fallback, prefill guard)
//   3) Shared opbatch ABI invariants (htp_opbatch_req / htp_opbatch_rsp / htp_dma_stats)
//
// Build/run with:
//   ggml/src/ggml-hexagon/tests/run-p1i-dsp-shaping-test.sh

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "htp/htp-ops.h"
#include "htp-bw-controller.h"

// ---------------------------------------------------------------------------
// Deterministic mock DSP clock / DMA hooks for testing exact htp/dma-queue.h
// ---------------------------------------------------------------------------
#define HTP_DMA_HOST_TEST 1
#define __HVX_ARCH__ 81

struct mock_dsp_state {
    uint64_t cycles             = 1000000ULL;
    uint64_t pause_calls        = 0;
    uint64_t dmpoll_calls       = 0;
    uint64_t dmlink_calls       = 0;
    uint64_t pause_step_cycles  = 256ULL;
    uint64_t dmpoll_step_cycles = 100ULL;
    // Pointer to descriptor whose `done` bit clears after `poll_countdown` dmpoll() calls.
    void *   pending_desc       = nullptr;
    int      poll_countdown     = 0;
    // Order verification: record event sequence bits (1 = dmpoll, 2 = hex_pause)
    uint64_t first_poll_cycle   = 0;
    uint64_t first_pause_cycle  = 0;
};

static mock_dsp_state g_dsp;

static inline uint64_t hex_get_cycles(void) {
    return g_dsp.cycles;
}

static inline void hex_pause(void) {
    if (g_dsp.first_pause_cycle == 0) {
        g_dsp.first_pause_cycle = g_dsp.cycles;
    }
    g_dsp.pause_calls++;
    g_dsp.cycles += g_dsp.pause_step_cycles;
}

static inline void dmstart(void * next) {
    (void) next;
}

static inline void dmlink(void * cur, void * next) {
    (void) cur;
    (void) next;
    g_dsp.dmlink_calls++;
}

static inline unsigned int dmwait(void) {
    return 0;
}

// Forward-declare dmpoll; defined right after dma_descriptor_2d is visible.
static inline unsigned int dmpoll_impl(void);
#define dmpoll() dmpoll_impl()

#include "htp/dma-queue.h"

static inline unsigned int dmpoll_impl(void) {
    if (g_dsp.first_poll_cycle == 0) {
        g_dsp.first_poll_cycle = g_dsp.cycles;
    }
    g_dsp.dmpoll_calls++;
    g_dsp.cycles += g_dsp.dmpoll_step_cycles;
    if (g_dsp.pending_desc != nullptr) {
        if (--g_dsp.poll_countdown <= 0) {
            volatile dma_descriptor_2d * d = (volatile dma_descriptor_2d *) g_dsp.pending_desc;
            d->done = 1;
            g_dsp.pending_desc = nullptr;
        }
    }
    return 0;
}

struct mock_ring_harness {
    static constexpr uint32_t kCap = 16;
    dma_ring          ring {};
    dma_descriptor_2d descs[kCap] {};
    dma_data          datas[kCap] {};

    mock_ring_harness() {
        reset();
    }

    void reset() {
        std::memset(&ring, 0, sizeof(ring));
        std::memset(descs, 0, sizeof(descs));
        std::memset(datas, 0, sizeof(datas));
        ring.desc     = descs;
        ring.data     = datas;
        ring.tail     = &descs[kCap - 1];
        ring.capacity = kCap;
        ring.idx_mask = kCap - 1;
        ring.push_idx = 0;
        ring.pop_idx  = 0;
        ring.trace    = nullptr;
    }
};

static uint32_t make_dsp_flags(uint32_t mode, bool sf, uint32_t auto_thresh, uint32_t auto_max) {
    uint32_t flags = mode & 3u;
    if (sf) flags |= 4u;
    flags |= (auto_thresh & 0xFFFFu) << 8;
    const uint32_t max_x16 = std::min<uint32_t>(255u, (auto_max + 15u) >> 4);
    flags |= (max_x16 & 0xFFu) << 24;
    return flags;
}

// ---------------------------------------------------------------------------
// 1. ABI Invariants
// ---------------------------------------------------------------------------
static void test_abi_invariants() {
    static_assert(sizeof(struct htp_opbuf_stats) == 72, "htp_opbuf_stats size");
    static_assert(sizeof(struct htp_dma_stats)   == 24, "htp_dma_stats size");
    static_assert(sizeof(struct htp_opbatch_req) == 32, "htp_opbatch_req size");
    static_assert(sizeof(struct htp_opbatch_rsp) == 192, "htp_opbatch_rsp size");
    static_assert(sizeof(struct htp_opbatch_req) % 8 == 0, "htp_opbatch_req 8B alignment");
    static_assert(sizeof(struct htp_opbatch_rsp) % 8 == 0, "htp_opbatch_rsp 8B alignment");
    assert(HTP_OPBATCH_ABI_MAGIC == 0x4f505332u);
    assert(HTP_OPBUF_STATS_VERSION == 2u);
    assert(htp_opbatch_rsp_size_ok(192, 1) == 1);
    assert(htp_opbatch_rsp_size_ok(168, 1) == 0); // OPS1 rejected
    assert(htp_opbatch_rsp_size_ok(88, 1) == 0);  // legacy rejected
    assert(htp_opbatch_rsp_magic_ok(HTP_OPBATCH_ABI_MAGIC) == 1);
    assert(htp_opbatch_rsp_magic_ok(0x4f505331u) == 0); // OPS1 magic rejected
    std::printf("[PASS] test_abi_invariants\n");
}

// ---------------------------------------------------------------------------
// 2. In-DSP Mode 0 fast-path & < 4096 B gate
// ---------------------------------------------------------------------------
static void test_dsp_mode0_fastpath_and_size_gate() {
    mock_ring_harness h;
    g_dsp = mock_dsp_state{};

    dma_ring_reset_stats(&h.ring);
    dma_ring_configure_pace(&h.ring, 0, 0);

    // Push large 1D (16 KiB) and 2D (32 KiB) in mode 0: zero pauses, zero polls, stats tracked.
    assert(dma_ring_push_single_1d(&h.ring, dma_make_data(0x1000, 0x2000), 16384));
    assert(dma_ring_push_single_2d(&h.ring, dma_make_data(0x3000, 0x4000), 4096, 4096, 4096, 8));
    assert(g_dsp.pause_calls == 0);
    assert(g_dsp.dmpoll_calls == 0);
    assert(h.ring.stat_bytes == 16384u + 32768u);
    assert(h.ring.pace_active_cyc_per_kb == 0);

    // Mark descriptors done and pop
    h.descs[0].done = 1;
    h.descs[1].done = 1;
    (void) dma_ring_pop(&h.ring);
    (void) dma_ring_pop(&h.ring);
    assert(h.ring.stat_pops == 2);
    assert(h.ring.stat_stalled_pops == 0);

    // Small transfers (< 4096 B) MUST bypass pacing even when mode=1, pace=400!
    dma_ring_reset_stats(&h.ring);
    dma_ring_configure_pace(&h.ring, 400, make_dsp_flags(1, true, 0, 560));
    assert(dma_ring_push_single_1d(&h.ring, dma_make_data(0x1000, 0x2000), 2048));
    assert(dma_ring_push_single_2d(&h.ring, dma_make_data(0x3000, 0x4000), 64, 64, 64, 32)); // 2048 B
    assert(h.ring.stat_bytes == 0);
    assert(g_dsp.pause_calls == 0);
    assert(g_dsp.dmpoll_calls == 0);
    std::printf("[PASS] test_dsp_mode0_fastpath_and_size_gate\n");
}

// ---------------------------------------------------------------------------
// 3. In-DSP Single-flight drain & stall accounting (prevents sensor self-blinding)
// ---------------------------------------------------------------------------
static void test_dsp_single_flight_drain_accounting() {
    mock_ring_harness h;
    g_dsp = mock_dsp_state{};
    g_dsp.cycles = 500000ULL;
    g_dsp.dmpoll_step_cycles = 120ULL;
    g_dsp.pause_step_cycles  = 100ULL;

    dma_ring_reset_stats(&h.ring);
    const uint32_t flags = make_dsp_flags(1, /*sf=*/true, 0, 560);
    dma_ring_configure_pace(&h.ring, /*ap_cyc_per_kb=*/240, flags);

    // Push first 8 KiB transfer -> sets pace_next_cyc = cur + 8 * 240 = cur + 1920
    assert(dma_ring_push_single_2d(&h.ring, dma_make_data(0x1000, 0x2000), 4096, 4096, 4096, 2));
    assert(h.ring.pace_active_cyc_per_kb == 240);
    assert(h.descs[0].done == 0);
    assert(g_dsp.pause_calls == 0);

    // Desc 0 is still in-flight and needs 5 dmpoll() iterations (600 cycles) to finish.
    // Push second 8 KiB transfer -> MUST drain desc 0 FIRST (accounting 600 cycles into
    // stat_wait_cyc & pace_win_wait_cyc), THEN hex_pause() for the remaining pacing budget!
    g_dsp.pending_desc   = &h.descs[0];
    g_dsp.poll_countdown = 5;
    assert(dma_ring_push_single_2d(&h.ring, dma_make_data(0x3000, 0x4000), 4096, 4096, 4096, 2));

    assert(h.descs[0].done == 1);
    assert(g_dsp.dmpoll_calls == 5);
    assert(g_dsp.pause_calls > 0);
    assert(g_dsp.first_poll_cycle < g_dsp.first_pause_cycle); // drain strictly before hex_pause
    assert(h.ring.stat_stalled_pops == 1);
    assert(h.ring.stat_wait_cyc == 600ULL);
    assert(h.ring.pace_win_wait_cyc == 600ULL);

    // Popping desc 0 now sees done == 1 -> MUST NOT double-count stall!
    (void) dma_ring_pop(&h.ring);
    assert(h.ring.stat_pops == 1);
    assert(h.ring.stat_stalled_pops == 1);
    assert(h.ring.stat_wait_cyc == 600ULL);

    // Popping desc 1 (not done, takes 3 polls = 360 cycles) accounts into stat_wait_cyc too.
    g_dsp.pending_desc   = &h.descs[1];
    g_dsp.poll_countdown = 3;
    (void) dma_ring_pop(&h.ring);
    assert(h.ring.stat_pops == 2);
    assert(h.ring.stat_stalled_pops == 2);
    assert(h.ring.stat_wait_cyc == 960ULL);
    std::printf("[PASS] test_dsp_single_flight_drain_accounting\n");
}

// ---------------------------------------------------------------------------
// 4. In-DSP Mode 2 autonomous 4 MiB Schmitt-trigger hysteresis (ramp / hold / decay)
// ---------------------------------------------------------------------------
static void test_dsp_mode2_autonomous_schmitt_hysteresis() {
    mock_ring_harness h;
    g_dsp = mock_dsp_state{};

    dma_ring_reset_stats(&h.ring);
    // Mode 2: thresh = 100 cyc/KiB -> decay_thresh = 75 cyc/KiB, deadband = [75, 100], max = 560
    const uint32_t flags = make_dsp_flags(2, /*sf=*/true, /*thresh=*/100, /*max=*/560);
    dma_ring_configure_pace(&h.ring, 0, flags);

    auto run_4mb_window = [&](uint32_t target_wait_cyc_per_kb) {
        // 64 x 64 KiB = 4 MiB
        for (int i = 0; i < 64; ++i) {
            // Simulate wait accumulated on previous pops before final 64 KiB crosses 4 MiB
            if (i < 63) {
                h.ring.pace_win_wait_cyc += 64ULL * (uint64_t) target_wait_cyc_per_kb;
            } else {
                h.ring.pace_win_wait_cyc += 64ULL * (uint64_t) target_wait_cyc_per_kb;
            }
            // Keep ring empty so push always succeeds and only tests window evaluation + pacing
            h.ring.push_idx = 0;
            h.ring.pop_idx  = 0;
            dma_ring_pace_before_issue(&h.ring, 64u * 1024u);
        }
    };

    // Single transient spike (140 > 100): MUST NOT ramp on 1 window (2-window Schmitt trigger!)
    run_4mb_window(140);
    assert(h.ring.pace_auto_cyc_per_kb == 0);
    assert(h.ring.pace_auto_up_streak == 1);

    // Clean window resets transient spike
    run_4mb_window(50);
    assert(h.ring.pace_auto_cyc_per_kb == 0);
    assert(h.ring.pace_auto_up_streak == 0);

    // Sustained contention (140 > 100): window 1 arms streak, window 2 ramps 0 -> 120
    run_4mb_window(140);
    assert(h.ring.pace_auto_cyc_per_kb == 0);
    run_4mb_window(140);
    assert(h.ring.pace_auto_cyc_per_kb == 120);
    assert(h.ring.pace_active_cyc_per_kb == 120);

    // Continued contention ramps +120 per window up to max_pace = 560
    run_4mb_window(140);
    assert(h.ring.pace_auto_cyc_per_kb == 240);
    run_4mb_window(140);
    assert(h.ring.pace_auto_cyc_per_kb == 360);
    run_4mb_window(140);
    assert(h.ring.pace_auto_cyc_per_kb == 480);
    run_4mb_window(140);
    assert(h.ring.pace_auto_cyc_per_kb == 560);
    run_4mb_window(140);
    assert(h.ring.pace_auto_cyc_per_kb == 560); // clamped at max_pace

    // Deadband [75, 100]: holds steady at 560
    run_4mb_window(85);
    assert(h.ring.pace_auto_cyc_per_kb == 560);
    assert(h.ring.pace_auto_up_streak == 0);
    assert(h.ring.pace_auto_down_streak == 0);

    // Clean (< 75): 1 window arms down_streak (no decay yet), 2nd window decays -60 -> 500
    run_4mb_window(50);
    assert(h.ring.pace_auto_cyc_per_kb == 560);
    assert(h.ring.pace_auto_down_streak == 1);
    run_4mb_window(50);
    assert(h.ring.pace_auto_cyc_per_kb == 500);

    // Repeated clean windows decay smoothly back to 0
    for (int w = 0; w < 10; ++w) {
        run_4mb_window(50);
    }
    assert(h.ring.pace_auto_cyc_per_kb == 0);

    // Transition mode 0 -> mode 2 cleanly resets stale window state
    dma_ring_configure_pace(&h.ring, 0, 0);
    h.ring.pace_win_bytes = 2u << 20;
    h.ring.pace_win_wait_cyc = 999999ULL;
    dma_ring_configure_pace(&h.ring, 0, flags);
    assert(h.ring.pace_win_bytes == 0);
    assert(h.ring.pace_win_wait_cyc == 0);
    assert(h.ring.pace_auto_cyc_per_kb == 0);
    std::printf("[PASS] test_dsp_mode2_autonomous_schmitt_hysteresis\n");
}

// ---------------------------------------------------------------------------
// 5. Host controller: Mode 3 Hybrid (vddrbw + GPU/ISP DSP slack)
// ---------------------------------------------------------------------------
static htp_dma_stats make_stats(uint32_t bytes_kb, uint32_t wait_kcyc, uint32_t pops,
                                uint32_t stalled, uint32_t batch_kcyc = 180000u, uint32_t pace = 0u) {
    htp_dma_stats s {};
    s.bytes_kb     = bytes_kb;
    s.wait_kcyc    = wait_kcyc;
    s.pops         = pops;
    s.stalled_pops = stalled;
    s.batch_kcyc   = batch_kcyc;
    s.pace_applied = pace;
    return s;
}

static void test_host_mode3_hybrid_and_gpu_contender() {
    htp_bw_controller bw;
    htp_bw_config cfg;
    cfg.pace_mode = 3;
    bw.init(cfg);

    // 1) Clean solo decode: CPU-port hw=2.6 GB/s, self_cpu=2.5 -> fg=0.1 GB/s => ZERO false triggers!
    for (int i = 0; i < 6; ++i) {
        bw.on_batch_complete(make_stats(1500u * 1024u, 85000u, 10000u, 4000u),
                             100000u, /*is_decode=*/true, /*hw_gbps=*/2.6, /*self_cpu=*/2.5);
    }
    assert(bw.ddr_level == 0);
    assert(bw.desired_pace_ap(true) == 0);
    assert(bw.ewma_fg_ddr_gbps < 2.0);
    assert(bw.ddr_yield_steps == 0);

    // 2) Foreground CPU STREAM hits: hw=33.0 GB/s -> fg ~= 30.5 GB/s => ddr_level=2, pace=400!
    for (int i = 0; i < 4; ++i) {
        bw.on_batch_complete(make_stats(1200u * 1024u, 138000u, 10000u, 6000u),
                             110000u, /*is_decode=*/true, /*hw_gbps=*/33.0, /*self_cpu=*/2.5);
    }
    assert(bw.ddr_level == 2);
    assert(bw.desired_pace_ap(true) == 400u);
    assert((bw.desired_pace_flags(true) & 4u) != 0u); // single-flight bit set
    assert(bw.ewma_fg_ddr_gbps > 20.0);

    // 3) Foreground stops -> smoothly decays back to L0
    for (int i = 0; i < 8; ++i) {
        bw.on_batch_complete(make_stats(1500u * 1024u, 85000u, 10000u, 4000u),
                             100000u, /*is_decode=*/true, /*hw_gbps=*/2.5, /*self_cpu=*/2.5);
    }
    assert(bw.ddr_level == 0);
    assert(bw.desired_pace_ap(true) == 0);

    // 4) Foreground GPU/ISP contender (invisible to CPU bwmon: hw=2.5 GB/s, DSP wait spikes 1.94x!)
    for (int i = 0; i < 7; ++i) {
        bw.on_batch_complete(make_stats(1500u * 1024u, 165000u, 10000u, 7000u),
                             100000u, /*is_decode=*/true, /*hw_gbps=*/2.5, /*self_cpu=*/2.5);
    }
    assert(bw.ddr_level == 2);
    assert(bw.desired_pace_ap(true) == 400u);
    std::printf("[PASS] test_host_mode3_hybrid_and_gpu_contender\n");
}

// ---------------------------------------------------------------------------
// 6. Host controller: Mode 3 Fallback (no vddrbw sysfs) & Mode 2 Pure DSP-Auto
// ---------------------------------------------------------------------------
static void test_host_mode3_fallback_and_mode2() {
    // Mode 3 on non-SM8850 / SM8750 (vddrbw_throughput absent)
    htp_bw_controller bw;
    htp_bw_config cfg;
    cfg.pace_mode = 3;
    bw.init(cfg);
    bw.hw_ddr_probed    = true;
    bw.hw_ddr_available = false;

    // Calibrate clean DSP DMA slack: 100 MiB, 4000 kcyc wait -> ~40 cyc/KiB
    for (int i = 0; i < 4; ++i) {
        bw.on_batch_complete(make_stats(100u * 1024u, 4000u, 4000u, 400u), 80000u, true);
    }
    assert(bw.ddr_level == 0);
    assert(bw.dsp_wait_base_cyc_kb > 35.0 && bw.dsp_wait_base_cyc_kb < 45.0);

    // Contention spikes DMA wait to 95 cyc/KiB (> 1.75x base) -> ddr_level == 2 without sysfs!
    for (int i = 0; i < 5; ++i) {
        bw.on_batch_complete(make_stats(100u * 1024u, 9500u, 4000u, 2200u), 100000u, true);
    }
    assert(bw.ddr_level == 2);
    assert(bw.desired_pace_ap(true) == bw.pace_l2);
    const uint32_t auto_thr = (bw.desired_pace_flags(true) >> 8) & 0xFFFFu;
    assert(auto_thr >= 55u && auto_thr <= 65u); // ~1.48 * 40 = 59

    // Mode 2 Pure DSP-Auto: never probes sysfs, ap_pace == 0, flags carry mode=2 + threshold
    htp_bw_controller bw2;
    htp_bw_config cfg2;
    cfg2.pace_mode = 2;
    bw2.init(cfg2);
    for (int i = 0; i < 3; ++i) {
        bw2.on_batch_complete(make_stats(100u * 1024u, 10000u, 4000u, 800u), 80000u, true);
    }
    assert(bw2.hw_ddr_probed == false); // zero sysfs touch!
    assert(bw2.desired_pace_ap(true) == 0u);
    const uint32_t f2 = bw2.desired_pace_flags(true);
    assert((f2 & 3u) == 2u);
    assert((f2 & 4u) != 0u);
    assert(((f2 >> 8) & 0xFFFFu) == 148u); // 1.48 * 100 = 148
    assert((((f2 >> 24) & 0xFFu) << 4) == 560u);

    // Force override
    bw2.pace_force = 300u;
    assert(bw2.desired_pace_ap(true) == 300u);
    assert((bw2.desired_pace_flags(true) & 3u) == 1u);
    std::printf("[PASS] test_host_mode3_fallback_and_mode2\n");
}

// ---------------------------------------------------------------------------
// 7. CRITICAL Qwen4 Prefill Guard & Android Lifecycle Mode Switching (0 <-> 3)
// ---------------------------------------------------------------------------
static void test_prefill_guard_and_lifecycle_switching() {
    htp_bw_controller bw;
    htp_bw_config cfg;
    cfg.pace_mode = 3;
    bw.init(cfg);
    bw.hw_ddr_probed    = true;
    bw.hw_ddr_available = false;

    // 1) Prefill chunks BEFORE decode calibration MUST NOT poison baseline or self-throttle!
    for (int i = 0; i < 10; ++i) {
        assert(bw.desired_pace_ap(/*is_decode=*/false) == 0u);
        assert(bw.desired_pace_flags(/*is_decode=*/false) == 0u);
        // Simulate wildly different HMX compute-bound prefill wait (e.g. 250 cyc/KiB)
        bw.on_batch_complete(make_stats(200u * 1024u, 50000u, 5000u, 4000u),
                             200000u, /*is_decode=*/false, /*hw_gbps=*/40.0);
    }
    assert(bw.ignored_prefill_batches == 10);
    assert(bw.dsp_dma_samples == 0);
    assert(bw.dsp_wait_base_cyc_kb == 0.0);
    assert(bw.ddr_level == 0);

    // 2) Calibrate clean decode baseline (~50 cyc/KiB)
    for (int i = 0; i < 4; ++i) {
        bw.on_batch_complete(make_stats(100u * 1024u, 5000u, 4000u, 1000u), 80000u, /*is_decode=*/true);
    }
    assert(bw.dsp_dma_samples == 4);
    assert(bw.dsp_wait_base_cyc_kb > 45.0 && bw.dsp_wait_base_cyc_kb < 55.0);
    assert(bw.ddr_level == 0);

    // 3) Next turn's prefill chunk MUST still bypass pacing, clear bwmon anchor & leave decode state untouched!
    bw.hw_ddr_have_prev = true;
    for (int i = 0; i < 5; ++i) {
        assert(bw.desired_pace_ap(/*is_decode=*/false) == 0u);
        assert(bw.desired_pace_flags(/*is_decode=*/false) == 0u);
        bw.on_batch_complete(make_stats(200u * 1024u, 80000u, 5000u, 4500u),
                             200000u, /*is_decode=*/false, /*hw_gbps=*/45.0);
    }
    assert(bw.hw_ddr_have_prev == false);
    assert(bw.ignored_prefill_batches == 15);
    assert(bw.ddr_level == 0);

    // 4) Trigger contention in background (mode=3), then resume foreground (mode=0)
    for (int i = 0; i < 5; ++i) {
        bw.on_batch_complete(make_stats(100u * 1024u, 11000u, 4000u, 3000u), 100000u, /*is_decode=*/true);
    }
    assert(bw.ddr_level == 2);
    assert(bw.desired_pace_ap(true) == 400u);

    // onResume -> mode 0: immediately disables pacing with zero overhead
    bw.sync_mode(0);
    assert(!bw.is_active());
    assert(bw.ddr_level == 0);
    assert(bw.desired_pace_ap(true) == 0u);
    assert(bw.desired_pace_flags(true) == 0u);

    // onPause / multi-window -> mode 3: retains clean baseline and starts at L0
    bw.sync_mode(3);
    assert(bw.is_active());
    assert(bw.ddr_level == 0);
    assert(!bw.should_yield_cpu_poll());
    assert(bw.dsp_wait_base_cyc_kb > 45.0 && bw.dsp_wait_base_cyc_kb < 55.0);
    assert(((bw.desired_pace_flags(true) >> 8) & 0xFFFFu) >= 68u); // immediately armed!

    // 5) MoE solo self-traffic (~7.7 GB/s) must NOT false-trigger L1 (hw_l1_gbps=10.0),
    //    MUST still calibrate dsp_wait_base_cyc_kb & auto_thresh (for Mode-3 DSP fallback
    //    and pure GPU/ISP contention), and real GPU/ISP (>=1.80x) or CPU (>10 GB/s)
    //    contention triggers cleanly and enables should_yield_cpu_poll().
    htp_bw_controller bw_moe;
    bw_moe.init(cfg);
    for (int i = 0; i < 6; ++i) {
        bw_moe.on_batch_complete(make_stats(1500u * 1024u, 85000u, 10000u, 4000u),
                                 100000u, /*is_decode=*/true, /*hw_gbps=*/7.7, /*self_cpu=*/0.0);
    }
    assert(bw_moe.ddr_level == 0);
    assert(!bw_moe.should_yield_cpu_poll());
    assert(bw_moe.dsp_wait_base_cyc_kb > 0.0);
    assert(((bw_moe.desired_pace_flags(true) >> 8) & 0xFFFFu) > 0u); // auto_thresh armed!

    // Pure GPU/ISP contention spike (>=1.80x wait ratio) while CPU bwmon stays at solo 7.7 GB/s
    for (int i = 0; i < 7; ++i) {
        bw_moe.on_batch_complete(make_stats(1500u * 1024u, 165000u, 10000u, 7000u),
                                 100000u, /*is_decode=*/true, /*hw_gbps=*/7.7, /*self_cpu=*/0.0);
    }
    assert(bw_moe.ddr_level == 2);
    assert(bw_moe.should_yield_cpu_poll());

    // sync_mode(0) clears stale pressure & last_dsp_pace_max
    bw_moe.last_dsp_pace_max = 240u;
    assert(bw_moe.sync_mode(0));
    assert(bw_moe.last_dsp_pace_max == 0u);
    assert(!bw_moe.should_yield_cpu_poll());

    // Re-enable mode 3 and confirm CPU contention (15 GB/s > hw_l1_gbps=10.0) triggers L1
    assert(bw_moe.sync_mode(3));
    for (int i = 0; i < 4; ++i) {
        bw_moe.on_batch_complete(make_stats(1500u * 1024u, 85000u, 10000u, 4000u),
                                 100000u, /*is_decode=*/true, /*hw_gbps=*/15.0, /*self_cpu=*/0.0);
    }
    assert(bw_moe.ddr_level == 1);
    assert(bw_moe.should_yield_cpu_poll());
    assert(bw_moe.sync_mode(0));
    assert(!bw_moe.should_yield_cpu_poll());
    std::printf("[PASS] test_prefill_guard_and_lifecycle_switching\n");
}

int main() {
    test_abi_invariants();
    test_dsp_mode0_fastpath_and_size_gate();
    test_dsp_single_flight_drain_accounting();
    test_dsp_mode2_autonomous_schmitt_hysteresis();
    test_host_mode3_hybrid_and_gpu_contender();
    test_host_mode3_fallback_and_mode2();
    test_prefill_guard_and_lifecycle_switching();
    std::printf("ALL 7 P1-I.1 ADAPTIVE DMA PACING HOST TESTS PASSED!\n");
    return 0;
}
