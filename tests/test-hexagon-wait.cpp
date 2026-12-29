// Host unit tests for Hexagon DSP wait/poll watchdog and fatal FastRPC error
// classification (ggml-hexagon-wait.h).
//
// Verifies:
//   1. Fatal FastRPC error classification (0x8000040d AEE_EBADSTATE,
//      AEE_ECONNRESET, AEE_ERPC) vs retryable / recoverable codes.
//   2. Fast-path noblock decode completion pays zero clock calls and zero
//      blocking reads.
//   3. Concurrent async CDSP SSR (dsp_fatal flipped from another thread while
//      spinning on AEE_EWOULDBLOCK) exits immediately with FATAL_SESSION
//      instead of spinning at 100% CPU forever.
//   4. Silent noblock stall escalates from noblock (timeo=0) to blocking read
//      after spin_escalate_ms, surfacing FastRPC 0x8000040d cleanly.
//   5. Hard watchdog timeout exits cleanly with TIMEOUT when the DSP hangs
//      silently without producing responses.
//   6. Multi-packet progress resets the per-sequence stall clock.

#include "ggml-hexagon-wait.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <deque>
#include <thread>
#include <utility>

namespace {

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond, msg, ...) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        ++g_fail; \
    } else { \
        ++g_pass; \
    } \
} while (0)

void test_fatal_fastrpc_error_classification() {
    // DSP-offset (AEE_EOFFSET = 0x80000400) encodings:
    CHECK(ggml_hexagon_is_fatal_fastrpc_err(static_cast<int>(0x8000040Du)),
          "0x8000040d (DSP AEE_EBADSTATE / CDSP SSR) is fatal");
    CHECK(ggml_hexagon_is_fatal_fastrpc_err(static_cast<int>(0x80000600u)),
          "0x80000600 (DSP AEE_ERPC) is fatal");
    // HLOS (AEE_EOFFSET = 0x00000000) encodings:
    CHECK(ggml_hexagon_is_fatal_fastrpc_err(static_cast<int>(0x0000000Du)),
          "0x0000000d (HLOS AEE_EBADSTATE) is fatal");
    CHECK(ggml_hexagon_is_fatal_fastrpc_err(static_cast<int>(0x00000200u)),
          "0x00000200 (HLOS AEE_ERPC) is fatal");
    CHECK(ggml_hexagon_is_fatal_fastrpc_err(static_cast<int>(GGML_HEXAGON_AEE_ECONNRESET)),
          "104 (AEE_ECONNRESET) is fatal");

    CHECK(!ggml_hexagon_is_fatal_fastrpc_err(0), "AEE_SUCCESS is not fatal");
    CHECK(!ggml_hexagon_is_fatal_fastrpc_err(static_cast<int>(GGML_HEXAGON_AEE_EWOULDBLOCK)),
          "AEE_EWOULDBLOCK is not fatal");
    CHECK(!ggml_hexagon_is_fatal_fastrpc_err(static_cast<int>(GGML_HEXAGON_AEE_EEXPIRED_DSP)),
          "DSP AEE_EEXPIRED is not fatal (blocking read timeout)");
    CHECK(!ggml_hexagon_is_fatal_fastrpc_err(static_cast<int>(GGML_HEXAGON_AEE_EEXPIRED_HLOS)),
          "HLOS AEE_EEXPIRED (0x0C) is not fatal (blocking read timeout)");
    CHECK(!ggml_hexagon_is_fatal_fastrpc_err(static_cast<int>(0x80000401u)),
          "DSP AEE_EFAILED is not classified as transport-fatal");
    CHECK(!ggml_hexagon_is_fatal_fastrpc_err(static_cast<int>(0x00000001u)),
          "HLOS AEE_EFAILED is not classified as transport-fatal");
    CHECK(!ggml_hexagon_is_fatal_fastrpc_err(static_cast<int>(0x80000402u)),
          "DSP AEE_ENOMEMORY is not classified as transport-fatal");
    CHECK(!ggml_hexagon_is_fatal_fastrpc_err(static_cast<int>(0x00000002u)),
          "HLOS AEE_ENOMEMORY is not classified as transport-fatal");

    CHECK(ggml_hexagon_is_retryable_read_err(static_cast<int>(GGML_HEXAGON_AEE_EWOULDBLOCK)),
          "AEE_EWOULDBLOCK is retryable");
    CHECK(ggml_hexagon_is_retryable_read_err(static_cast<int>(GGML_HEXAGON_AEE_EEXPIRED_DSP)),
          "DSP AEE_EEXPIRED (0x8000040c) is retryable");
    CHECK(ggml_hexagon_is_retryable_read_err(static_cast<int>(GGML_HEXAGON_AEE_EEXPIRED_HLOS)),
          "HLOS AEE_EEXPIRED (0x0000000c) is retryable");
    CHECK(!ggml_hexagon_is_retryable_read_err(static_cast<int>(0x8000040Du)),
          "DSP 0x8000040d is NOT retryable");
    CHECK(!ggml_hexagon_is_retryable_read_err(static_cast<int>(0x0000000Du)),
          "HLOS 0x0000000d is NOT retryable");
}

void test_fast_path_noblock_zero_clock_overhead() {
    ggml_hexagon_wait_policy policy{};
    policy.spin_escalate_ms  = 50;
    policy.wait_timeout_ms   = 5000;
    policy.spin_check_stride = 4096;

    uint64_t req = 1;
    uint64_t rsp = 0;
    int polls_until_ready = 16;
    uint64_t clock_calls = 0;

    const auto res = ggml_hexagon_run_poll_loop(
        /*all=*/true, policy,
        [&]() { return rsp < req; },
        []() { return true; },
        []() { return false; },
        [&](bool blocking) -> int {
            CHECK(!blocking, "fast decode path must stay noblock");
            if (--polls_until_ready > 0) {
                return static_cast<int>(GGML_HEXAGON_AEE_EWOULDBLOCK);
            }
            return 0;
        },
        [&]() { ++rsp; },
        [&]() -> uint64_t {
            ++clock_calls;
            return 1000;
        });

    CHECK(res.status == ggml_hexagon_poll_status::OK, "fast path status OK");
    CHECK(res.packets_read == 1 && rsp == 1, "fast path read 1 packet");
    CHECK(res.blocking_polls == 0, "fast path did 0 blocking polls");
    CHECK(res.noblock_polls == 16, "fast path did 16 noblock polls");
    CHECK(clock_calls == 0, "fast path (< stride spins) did 0 clock syscalls (got %llu)",
          (unsigned long long) clock_calls);
}

void test_async_cdsp_fatal_aborts_spin_immediately() {
    // Reproduces the 103% CPU hang on CDSP SSR:
    //   - Inference thread spins with opt_oppoll=1 (dspqueue_read_noblock -> AEE_EWOULDBLOCK)
    //   - Background thread hits htp_iface_mmap_extended 0x8000040d (or dspqueue error_callback)
    //     and sets session dsp_fatal = true.
    //   - Inference thread MUST exit immediately with FATAL_SESSION, not hang forever!
    std::atomic<bool> dsp_fatal{false};
    std::atomic<bool> spinner_started{false};

    ggml_hexagon_wait_policy policy{};
    policy.spin_escalate_ms  = 50;
    policy.wait_timeout_ms   = 30000;
    policy.spin_check_stride = 64;

    const auto t0 = std::chrono::steady_clock::now();

    std::thread killer([&]() {
        while (!spinner_started.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        dsp_fatal.store(true, std::memory_order_release);
    });

    const auto res = ggml_hexagon_run_poll_loop(
        /*all=*/true, policy,
        []() { return true; },
        []() { return true; },
        [&]() { return dsp_fatal.load(std::memory_order_acquire); },
        [&](bool /*blocking*/) -> int {
            spinner_started.store(true, std::memory_order_release);
            return static_cast<int>(GGML_HEXAGON_AEE_EWOULDBLOCK);
        },
        []() {},
        []() -> uint64_t {
            return (uint64_t) std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
        });

    killer.join();
    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();

    CHECK(res.status == ggml_hexagon_poll_status::FATAL_SESSION,
          "async CDSP fatal must abort noblock spin with FATAL_SESSION");
    CHECK(elapsed_ms < 2000,
          "async CDSP fatal aborted promptly (elapsed=%lld ms)", (long long) elapsed_ms);
}

void test_spin_escalates_to_blocking_and_surfaces_0x8000040d() {
    // Even if error_callback / concurrent htp_iface_* never fired, after
    // spin_escalate_ms of empty AEE_EWOULDBLOCK spins, the loop escalates to
    // blocking dspqueue_read() which enters the FastRPC driver and immediately
    // returns 0x8000040d (AEE_EBADSTATE).
    ggml_hexagon_wait_policy policy{};
    policy.spin_escalate_ms  = 50;
    policy.wait_timeout_ms   = 5000;
    policy.spin_check_stride = 4;

    uint64_t fake_now_ms = 1000;
    const auto res = ggml_hexagon_run_poll_loop(
        /*all=*/true, policy,
        []() { return true; },
        []() { return true; },
        []() { return false; },
        [&](bool blocking) -> int {
            if (!blocking) {
                return static_cast<int>(GGML_HEXAGON_AEE_EWOULDBLOCK);
            }
            return static_cast<int>(GGML_HEXAGON_AEE_EBADSTATE);
        },
        []() {},
        [&]() -> uint64_t {
            const uint64_t cur = fake_now_ms;
            fake_now_ms += 20;
            return cur;
        });

    CHECK(res.status == ggml_hexagon_poll_status::READ_ERROR,
          "escalated blocking read surfaced READ_ERROR");
    CHECK(static_cast<uint32_t>(res.err) == GGML_HEXAGON_AEE_EBADSTATE,
          "surfaced exact 0x8000040d error (got 0x%08x)", (unsigned) res.err);
    CHECK(res.noblock_polls > 0 && res.blocking_polls == 1,
          "did noblock polls (%llu) then escalated to 1 blocking poll (%llu)",
          (unsigned long long) res.noblock_polls, (unsigned long long) res.blocking_polls);
}

void test_watchdog_timeout_on_silent_dsp_hang() {
    ggml_hexagon_wait_policy policy{};
    policy.spin_escalate_ms  = 50;
    policy.wait_timeout_ms   = 500;
    policy.spin_check_stride = 2;

    uint64_t fake_now_ms = 0;
    const auto res = ggml_hexagon_run_poll_loop(
        /*all=*/true, policy,
        []() { return true; },
        []() { return true; },
        []() { return false; },
        [](bool blocking) -> int {
            return static_cast<int>(blocking ? GGML_HEXAGON_AEE_EEXPIRED : GGML_HEXAGON_AEE_EWOULDBLOCK);
        },
        []() {},
        [&]() -> uint64_t {
            const uint64_t cur = fake_now_ms;
            fake_now_ms += 100;
            return cur;
        });

    CHECK(res.status == ggml_hexagon_poll_status::TIMEOUT,
          "silent DSP hang must terminate with TIMEOUT");
    CHECK(static_cast<uint32_t>(res.err) == GGML_HEXAGON_AEE_EEXPIRED,
          "timeout reports AEE_EEXPIRED");
    CHECK(res.blocking_polls >= 1, "escalated to blocking polls before timing out");
}

void test_multi_packet_progress_resets_watchdog() {
    ggml_hexagon_wait_policy policy{};
    policy.spin_escalate_ms  = 50;
    policy.wait_timeout_ms   = 200;
    policy.spin_check_stride = 1;

    uint64_t req = 5;
    uint64_t rsp = 0;
    uint64_t fake_now_ms = 0;
    int empty_per_pkt = 0;

    // Each packet takes 3 empty polls * 50ms = 150ms (< 200ms timeout),
    // total wall time = 750ms (> 200ms timeout), proving per-seq reset works.
    const auto res = ggml_hexagon_run_poll_loop(
        /*all=*/true, policy,
        [&]() { return rsp < req; },
        []() { return true; },
        []() { return false; },
        [&](bool /*blocking*/) -> int {
            if (empty_per_pkt < 3) {
                ++empty_per_pkt;
                return static_cast<int>(GGML_HEXAGON_AEE_EWOULDBLOCK);
            }
            empty_per_pkt = 0;
            return 0;
        },
        [&]() { ++rsp; },
        [&]() -> uint64_t {
            const uint64_t cur = fake_now_ms;
            fake_now_ms += 50;
            return cur;
        });

    CHECK(res.status == ggml_hexagon_poll_status::OK,
          "multi-packet progress within per-seq budget completes OK");
    CHECK(res.packets_read == 5 && rsp == 5, "all 5 packets delivered");
}

void test_hlos_encoding_retry_and_fatal_read() {
    // HLOS AEE_EEXPIRED (0x0000000C) is retried cleanly; HLOS AEE_EBADSTATE (0x0000000D)
    // immediately terminates the poll loop with READ_ERROR.
    ggml_hexagon_wait_policy policy{};
    policy.spin_escalate_ms  = 50;
    policy.wait_timeout_ms   = 5000;
    policy.spin_check_stride = 1;

    uint64_t fake_now_ms = 0;
    int calls = 0;
    const auto res = ggml_hexagon_run_poll_loop(
        /*all=*/true, policy,
        []() { return true; },
        []() { return false; },
        []() { return false; },
        [&](bool blocking) -> int {
            CHECK(blocking, "non-spin mode uses blocking read");
            ++calls;
            if (calls <= 2) {
                return static_cast<int>(GGML_HEXAGON_AEE_EEXPIRED_HLOS);
            }
            return static_cast<int>(GGML_HEXAGON_AEE_EBADSTATE_HLOS);
        },
        []() {},
        [&]() -> uint64_t {
            fake_now_ms += 100;
            return fake_now_ms;
        });

    CHECK(res.status == ggml_hexagon_poll_status::READ_ERROR,
          "HLOS 0x0000000d terminated with READ_ERROR");
    CHECK(static_cast<uint32_t>(res.err) == GGML_HEXAGON_AEE_EBADSTATE_HLOS,
          "surfaced exact HLOS 0x0000000d (got 0x%08x)", (unsigned) res.err);
    CHECK(calls == 3, "retried 2 HLOS AEE_EEXPIRED timeouts before failing on 0x0d (got %d)", calls);
}

void test_session_error_recovery_state_machine() {
    // Healthy session requires no recovery regardless of active references.
    CHECK(ggml_hexagon_plan_session_recovery(false, false, 0, 0, 0) ==
              ggml_hexagon_session_recovery_action::none,
          "healthy idle session -> none");
    CHECK(ggml_hexagon_plan_session_recovery(false, false, 1, 10, 2) ==
              ggml_hexagon_session_recovery_action::none,
          "healthy active session -> none");

    // Non-fatal DSP error (e.g. HTP_STATUS_VTCM_TOO_SMALL / NO_SUPPORT / INTERNAL_ERR):
    // MUST stay sticky while any backend of the failing context is still active (PR #469),
    // and MUST drain & clear once live_backends drops to 0 (e.g. context switch 8K/16K -> 4K),
    // even if buffers are still being freed or reused.
    CHECK(ggml_hexagon_plan_session_recovery(true, false, 1, 5, 1) ==
              ggml_hexagon_session_recovery_action::keep_sticky_active,
          "non-fatal error with active backend stays sticky (PR #469 invariant)");
    CHECK(ggml_hexagon_plan_session_recovery(true, false, 2, 0, 0) ==
              ggml_hexagon_session_recovery_action::keep_sticky_active,
          "non-fatal error with multiple active backends stays sticky");
    CHECK(ggml_hexagon_plan_session_recovery(true, false, 0, 5, 1) ==
              ggml_hexagon_session_recovery_action::drain_and_clear_error,
          "non-fatal error with 0 live backends drains & clears even if buffers/events exist");
    CHECK(ggml_hexagon_plan_session_recovery(true, false, 0, 0, 0) ==
              ggml_hexagon_session_recovery_action::drain_and_clear_error,
          "non-fatal error with 0 refs drains & clears");

    // Fatal DSP/FastRPC error (SSR, broken transport, watchdog timeout):
    // MUST fail closed while ANY external handle (backend, buffer, event, or
    // scoped borrow) holds a raw session pointer or any sibling device is
    // non-quiescent, and MUST recreate once all references reach zero globally.
    CHECK(ggml_hexagon_plan_session_recovery(true, true, 1, 0, 0) ==
              ggml_hexagon_session_recovery_action::keep_fatal_referenced,
          "fatal error with live backend fails closed");
    CHECK(ggml_hexagon_plan_session_recovery(false, true, 0, 1, 0) ==
              ggml_hexagon_session_recovery_action::keep_fatal_referenced,
          "fatal error with live buffer fails closed (zero UAF)");
    CHECK(ggml_hexagon_plan_session_recovery(true, true, 0, 1, 0) ==
              ggml_hexagon_session_recovery_action::keep_fatal_referenced,
          "fatal+nonfatal error with live buffer fails closed (zero UAF)");
    CHECK(ggml_hexagon_plan_session_recovery(false, true, 0, 0, 1) ==
              ggml_hexagon_session_recovery_action::keep_fatal_referenced,
          "fatal error with live event fails closed (zero UAF)");
    CHECK(ggml_hexagon_plan_session_recovery(false, true, 0, 0, 0, 1, true) ==
              ggml_hexagon_session_recovery_action::keep_fatal_referenced,
          "fatal error with live scoped borrow fails closed (zero UAF)");
    CHECK(ggml_hexagon_plan_session_recovery(true, true, 0, 0, 0, 0, false) ==
              ggml_hexagon_session_recovery_action::keep_fatal_referenced,
          "fatal error while sibling device non-quiescent fails closed (zero cross-device UAF)");
    CHECK(ggml_hexagon_plan_session_recovery(true, true, 0, 0, 0, 0, true) ==
              ggml_hexagon_session_recovery_action::recreate_session,
          "fatal error with 0 refs and global quiescence recreates fresh session");
    CHECK(ggml_hexagon_plan_session_recovery(false, true, 0, 0, 0, 0, true) ==
              ggml_hexagon_session_recovery_action::recreate_session,
          "fatal-only error with 0 refs and global quiescence recreates fresh session");
}

void test_e2e_nonfatal_context_reload_transition() {
    // End-to-end multi-step simulation of the 4K -> 8K/16K failure -> 4K reload
    // lifecycle in one single process (PR #469 stickiness + PR #544 reload recovery),
    // including a persistent model weight buffer kept alive across backend unload/reload.
    struct sim_device_session {
        bool     has_nonfatal_error = false;
        bool     dsp_fatal          = false;
        bool     sync_reported      = false;
        uint32_t live_backends      = 0;
        uint32_t live_buffers       = 0;
        uint32_t live_events        = 0;
        uint32_t live_borrows       = 0;
        uint64_t recovery_gen       = 0;
        uint64_t session_epoch      = 1;

        ggml_hexagon_session_recovery_action step_recover(bool allow_recreate, bool all_quiescent, bool drain_ok = true) {
            const auto act = ggml_hexagon_plan_session_recovery(
                has_nonfatal_error, dsp_fatal,
                live_backends, live_buffers, live_events, live_borrows, all_quiescent);
            if (act == ggml_hexagon_session_recovery_action::drain_and_clear_error) {
                if (drain_ok) {
                    has_nonfatal_error = false;
                    sync_reported      = false;
                    ++recovery_gen;
                } else {
                    dsp_fatal = true;
                }
            } else if (act == ggml_hexagon_session_recovery_action::recreate_session && allow_recreate) {
                has_nonfatal_error = false;
                dsp_fatal          = false;
                sync_reported      = false;
                ++recovery_gen;
                ++session_epoch;
            }
            return act;
        }
    };

    sim_device_session s{};

    // Phase 1: Healthy 4K baseline with 1 backend + 1 persistent model weight buffer.
    s.live_backends = 1;
    s.live_buffers  = 1;
    CHECK(s.step_recover(true, false) == ggml_hexagon_session_recovery_action::none,
          "e2e phase 1: healthy baseline needs no recovery");

    // Phase 2: Non-fatal DSP error (e.g. HTP_STATUS_VTCM_TOO_SMALL) during 8K/16K turn.
    // Must stay sticky across remaining splits while backend is still alive (PR #469).
    s.has_nonfatal_error = true;
    s.sync_reported      = true;
    CHECK(s.step_recover(false, false) == ggml_hexagon_session_recovery_action::keep_sticky_active,
          "e2e phase 2: non-fatal error stays sticky while backend is alive");

    // Multi-backend guard: if a second backend shares the session and only one frees,
    // error MUST remain sticky until live_backends drops to 0.
    s.live_backends = 2;
    s.live_backends--; // 2 -> 1
    CHECK(s.step_recover(false, false) == ggml_hexagon_session_recovery_action::keep_sticky_active,
          "e2e phase 2b: freeing 1 of 2 backends keeps error sticky");

    // Phase 3: Last failing backend unloads (live_backends 1 -> 0) while persistent
    // model weight buffer stays alive (live_buffers == 1, all_quiescent == false).
    // PR #544 MUST drain & clear non-fatal error and increment recovery_gen.
    s.live_backends--; // 1 -> 0
    CHECK(s.step_recover(false, false, /*drain_ok=*/true) ==
              ggml_hexagon_session_recovery_action::drain_and_clear_error,
          "e2e phase 3: backend teardown with live weight buffer drains & clears non-fatal error");
    CHECK(!s.has_nonfatal_error && !s.sync_reported && !s.dsp_fatal,
          "e2e phase 3: session error & sync_reported cleared");
    CHECK(s.recovery_gen == 1 && s.session_epoch == 1,
          "e2e phase 3: recovery_gen bumped without destroying persistent-buffer session");

    // Reload 4K backend in the same process: session is immediately healthy.
    s.live_backends = 1;
    CHECK(s.step_recover(true, false) == ggml_hexagon_session_recovery_action::none,
          "e2e phase 3: reloaded 4K backend runs healthy");

    // Phase 4: Escalation path — non-fatal error whose drain fails (timeout/SSR)
    // escalates to fatal, fails closed while ANY buffer/event/borrow/sibling holds a ref,
    // and recreates a fresh session epoch only upon global quiescence.
    s.has_nonfatal_error = true;
    s.live_events        = 1;
    s.live_borrows       = 1;
    s.live_backends      = 0;
    CHECK(s.step_recover(false, false, /*drain_ok=*/false) ==
              ggml_hexagon_session_recovery_action::drain_and_clear_error,
          "e2e phase 4: drain attempted on backend teardown");
    CHECK(s.dsp_fatal, "e2e phase 4: failed drain escalated session to fatal");

    // Still referenced by buffer + event + borrow -> fail closed.
    CHECK(s.step_recover(true, false) == ggml_hexagon_session_recovery_action::keep_fatal_referenced,
          "e2e phase 4: fatal session stays closed with buffer+event+borrow");
    s.live_buffers = 0;
    CHECK(s.step_recover(true, false) == ggml_hexagon_session_recovery_action::keep_fatal_referenced,
          "e2e phase 4: fatal session stays closed with event+borrow");
    s.live_events = 0;
    CHECK(s.step_recover(true, false) == ggml_hexagon_session_recovery_action::keep_fatal_referenced,
          "e2e phase 4: fatal session stays closed with active borrow");
    s.live_borrows = 0;
    CHECK(s.step_recover(true, /*all_quiescent=*/false) ==
              ggml_hexagon_session_recovery_action::keep_fatal_referenced,
          "e2e phase 4: fatal session stays closed while sibling device non-quiescent");

    // Global quiescence reached -> safe to recreate session on next acquire!
    CHECK(s.step_recover(true, /*all_quiescent=*/true) ==
              ggml_hexagon_session_recovery_action::recreate_session,
          "e2e phase 4: global quiescence recreates fresh session");
    CHECK(!s.dsp_fatal && !s.has_nonfatal_error && s.session_epoch == 2 && s.recovery_gen == 2,
          "e2e phase 4: recreated session is healthy with incremented epoch & recovery_gen");
}

void test_e2e_pipelined_unread_drain_sequence() {
    // Models the pipelined dspqueue drain sequence exercised in PR #544:
    //   - 3 batches submitted (req=3, rsp=0)
    //   - Batch 1 surfaces a non-fatal DSP error -> flush_pending breaks early
    //     leaving batches 2 & 3 unread in dspqueue.
    //   - On backend teardown, drain_and_clear_nonfatal_error drains batches 2 & 3
    //     using blocking reads (tolerating retryable AEE_EEXPIRED timeouts).
    ggml_hexagon_wait_policy policy{};
    policy.spin_escalate_ms  = 50;
    policy.wait_timeout_ms   = 5000;
    policy.spin_check_stride = 1;

    uint64_t req = 3;
    uint64_t rsp = 0;
    bool     has_error = false;
    uint64_t fake_now_ms = 0;

    // Step 1: flush_pending reads packet #1 which fails -> stops with 2 unread packets.
    const auto r1 = ggml_hexagon_run_poll_loop(
        /*all=*/true, policy,
        [&]() { return rsp < req && !has_error; },
        []() { return true; },
        []() { return false; },
        [&](bool /*blocking*/) -> int { return 0; },
        [&]() {
            ++rsp;
            if (rsp == 1) {
                has_error = true; // non-fatal DSP op error on batch #1
            }
        },
        [&]() -> uint64_t { return fake_now_ms; });

    CHECK(r1.status == ggml_hexagon_poll_status::OK && rsp == 1 && has_error,
          "pipelined step 1: stopped after failing batch #1 with 2 batches still unread");

    // Step 2: backend teardown drains remaining 2 unread batches (with 1 transient
    // retryable timeout before packet #2 arrives).
    int transient_timeouts = 1;
    const auto r2 = ggml_hexagon_run_poll_loop(
        /*all=*/true, policy,
        [&]() { return rsp < req; },
        []() { return false; }, // drain uses blocking reads
        []() { return false; },
        [&](bool blocking) -> int {
            CHECK(blocking, "error drain uses blocking reads");
            if (rsp == 1 && transient_timeouts > 0) {
                --transient_timeouts;
                return static_cast<int>(GGML_HEXAGON_AEE_EEXPIRED_DSP);
            }
            return 0;
        },
        [&]() { ++rsp; },
        [&]() -> uint64_t {
            fake_now_ms += 100;
            return fake_now_ms;
        });

    CHECK(r2.status == ggml_hexagon_poll_status::OK, "pipelined step 2: unread batches drained cleanly");
    CHECK(r2.packets_read == 2 && rsp == 3, "pipelined step 2: drained exact 2 remaining batches (rsp=%llu)",
          (unsigned long long) rsp);
}

// Simulated HTP session state for exercising ggml_hexagon_run_event_sync_wait()
// directly on the host without SDK/FastRPC stubs.
struct sim_event_session {
    bool     dsp_fatal        = false;
    bool     has_error        = false;
    uint32_t last_error       = GGML_HEXAGON_HTP_STATUS_OK;
    uint64_t req_seq          = 0;
    uint64_t rsp_seq          = 0;
    bool     has_buffered_ops = false;
    uint64_t recovery_gen     = 0;
    uint32_t fence_val        = 0;
    uint32_t fence_status     = 0;
    int      flush_calls      = 0;
    int      timeout_calls    = 0;
    int      fence_err_calls  = 0;
    int      sleep_calls      = 0;
    int      yield_calls      = 0;
    uint64_t max_cap_seen     = 0;
    uint64_t fake_now_ms      = 0;
    uint64_t clock_step_ms    = 25;

    struct queued_rsp {
        uint64_t seq;
        uint32_t status;    // HTP_STATUS_*
        int      read_err;  // 0 = packet delivered, else FastRPC read err
        uint32_t write_fence_seq;    // optional: simulate DSP writing fence when executed
        uint32_t write_fence_status;
    };
    std::deque<queued_rsp> responses;

    ggml_hexagon_event_sync_result run_sync(
            bool use_batch_seq,
            uint64_t target_batch_seq,
            uint32_t fence_seq,
            uint64_t event_recovery_gen,
            const ggml_hexagon_wait_policy & policy,
            bool want_spin = true,
            uint64_t bump_recovery_gen_on_poll = 0) {
        uint64_t poll_idx = 0;
        return ggml_hexagon_run_event_sync_wait(
            use_batch_seq,
            target_batch_seq,
            fence_seq,
            policy,
            [this]() { return dsp_fatal; },
            [this]() { return has_error || dsp_fatal; },
            [this, event_recovery_gen]() { return recovery_gen != event_recovery_gen; },
            [this]() { return req_seq; },
            [this]() { return rsp_seq; },
            [this](uint32_t & seq_out, uint32_t & status_out) {
                seq_out    = fence_val;
                status_out = fence_status;
            },
            [want_spin]() { return want_spin; },
            [this](uint64_t target) {
                ++flush_calls;
                if (req_seq < target && has_buffered_ops) {
                    ++req_seq;
                    has_buffered_ops = false;
                }
            },
            [this, &poll_idx, bump_recovery_gen_on_poll](uint64_t cap, bool blocking) -> int {
                if (cap > max_cap_seen) {
                    max_cap_seen = cap;
                }
                ++poll_idx;
                if (bump_recovery_gen_on_poll > 0 && poll_idx == bump_recovery_gen_on_poll) {
                    ++recovery_gen;
                    return static_cast<int>(GGML_HEXAGON_AEE_EWOULDBLOCK);
                }
                if (rsp_seq >= cap) {
                    return static_cast<int>(GGML_HEXAGON_AEE_EWOULDBLOCK);
                }
                if (responses.empty()) {
                    return static_cast<int>(blocking ? GGML_HEXAGON_AEE_EEXPIRED_DSP
                                                     : GGML_HEXAGON_AEE_EWOULDBLOCK);
                }
                const auto pkt = responses.front();
                responses.pop_front();
                if (pkt.read_err != 0) {
                    if (!ggml_hexagon_is_retryable_read_err(pkt.read_err)) {
                        dsp_fatal = true;
                        has_error = true;
                    }
                    return pkt.read_err;
                }
                if (pkt.write_fence_seq != 0) {
                    fence_status = pkt.write_fence_status;
                    fence_val    = pkt.write_fence_seq;
                }
                if (pkt.status > GGML_HEXAGON_HTP_STATUS_OK) {
                    has_error  = true;
                    last_error = pkt.status;
                }
                rsp_seq = pkt.seq;
                return 0;
            },
            [this](uint32_t status) {
                ++fence_err_calls;
                has_error  = true;
                last_error = status;
            },
            [this]() {
                ++timeout_calls;
                dsp_fatal  = true;
                has_error  = true;
                last_error = 4u; // HTP_STATUS_INTERNAL_ERR
            },
            [this](bool use_blocking_sleep) {
                if (use_blocking_sleep) {
                    ++sleep_calls;
                } else {
                    ++yield_calls;
                }
            },
            [this]() -> uint64_t {
                const uint64_t cur = fake_now_ms;
                fake_now_ms += clock_step_ms;
                return cur;
            });
    }
};

void test_dual_session_event_sync_unchanged_fence_with_error_response() {
    // Reproduces the dual-HTP bug reported in PR #581 review:
    //   - Two HTP sessions -> event_record(HTP0) uses an actual fence (use_batch_seq=false)
    //     and tracks the signal's batch (batch 2, buffered behind in-flight batch 1).
    //   - Same host thread calls event_synchronize() with no further work.
    //   - DSP finishes batch 1 OK, then rejects batch 2 BEFORE HTP_OP_FENCE executes:
    //     fence remains completely unchanged (0 < 0x1001), while an error response
    //     (HTP_STATUS_VTCM_TOO_SMALL = 5) is queued on dspqueue.
    //   - Wait loop MUST flush batch 2, advance response handling up to batch 2,
    //     and return RECOVERABLE_ERROR immediately (NOT a fatal 30 s timeout).
    ggml_hexagon_wait_policy policy{};
    policy.spin_escalate_ms  = 50;
    policy.wait_timeout_ms   = 30000;
    policy.spin_check_stride = 2;

    sim_event_session s{};
    s.req_seq          = 1;    // batch 1 already in flight
    s.rsp_seq          = 0;
    s.has_buffered_ops = true; // batch 2 holds HTP_OP_FENCE signal
    s.fence_val        = 0;    // fence stays unchanged!
    s.fence_status     = 0;
    // Batch 1 succeeds; batch 2 fails pre-fence without writing fence_val.
    s.responses.push_back({ 1, GGML_HEXAGON_HTP_STATUS_OK, 0, 0, 0 });
    s.responses.push_back({ 2, 5u /* HTP_STATUS_VTCM_TOO_SMALL */, 0, 0, 0 });
    // Batch 3 response must NEVER be touched (we only advance up to signal batch 2).
    s.responses.push_back({ 3, GGML_HEXAGON_HTP_STATUS_OK, 0, 0, 0 });

    const auto res = s.run_sync(
        /*use_batch_seq=*/false,
        /*target_batch_seq=*/2,
        /*fence_seq=*/0x1001u,
        /*event_recovery_gen=*/0,
        policy);

    CHECK(res.status == ggml_hexagon_event_sync_status::RECOVERABLE_ERROR,
          "dual-session unchanged fence + error rsp must return RECOVERABLE_ERROR (got %d)",
          (int) res.status);
    CHECK(!s.dsp_fatal && !res.timed_out && s.timeout_calls == 0,
          "recoverable pre-fence DSP rejection must NOT escalate to fatal 30 s timeout");
    CHECK(s.has_error && s.last_error == 5u,
          "surfaced exact recoverable HTP_STATUS_VTCM_TOO_SMALL (got %u)", (unsigned) s.last_error);
    CHECK(s.flush_calls == 1 && s.req_seq == 2,
          "flushed signal batch 2 before waiting");
    CHECK(s.rsp_seq == 2 && res.responses_read == 2 && s.responses.size() == 1,
          "advanced responses exactly up to signal batch 2 without reading past it");
    CHECK(s.fence_val == 0 && s.fence_status == 0,
          "confirmed fence remained genuinely unchanged (not post-execution override)");

    // Anti-regression proof: with untracked signal batch (target_batch_seq == 0,
    // reproducing the pre-fix fence-only poll), the exact same queued error response
    // stays unread until wait_timeout_ms escalates it into a fatal timeout.
    {
        ggml_hexagon_wait_policy short_policy = policy;
        short_policy.wait_timeout_ms          = 300;
        sim_event_session untracked{};
        untracked.req_seq          = 2;
        untracked.rsp_seq          = 0;
        untracked.fence_val        = 0;
        untracked.fence_status     = 0;
        untracked.clock_step_ms    = 50;
        untracked.responses.push_back({ 1, GGML_HEXAGON_HTP_STATUS_OK, 0, 0, 0 });
        untracked.responses.push_back({ 2, 5u /* HTP_STATUS_VTCM_TOO_SMALL */, 0, 0, 0 });

        const auto bad = untracked.run_sync(
            /*use_batch_seq=*/false,
            /*target_batch_seq=*/0,
            /*fence_seq=*/0x1001u,
            /*event_recovery_gen=*/0,
            short_policy);
        CHECK(bad.status == ggml_hexagon_event_sync_status::FATAL_ERROR &&
                  bad.timed_out && untracked.dsp_fatal && bad.responses_read == 0,
              "untracked fence wait proves pre-fix failure mode (error stays unread until fatal timeout)");
    }
}

void test_dual_session_event_sync_real_missing_response_timeout() {
    // Real missing-response hang in dual-session fence mode:
    //   - Fence stays unchanged (0 < 0x2001) AND dspqueue never produces any response.
    //   - Must escalate from noblock spin to blocking read and terminate with
    //     FATAL_ERROR + timed_out == true after wait_timeout_ms.
    ggml_hexagon_wait_policy policy{};
    policy.spin_escalate_ms  = 50;
    policy.wait_timeout_ms   = 300;
    policy.spin_check_stride = 2;

    sim_event_session s{};
    s.req_seq          = 0;
    s.rsp_seq          = 0;
    s.has_buffered_ops = true; // batch 1 contains HTP_OP_FENCE signal
    s.clock_step_ms    = 50;

    const auto res = s.run_sync(
        /*use_batch_seq=*/false,
        /*target_batch_seq=*/1,
        /*fence_seq=*/0x2001u,
        /*event_recovery_gen=*/0,
        policy);

    CHECK(res.status == ggml_hexagon_event_sync_status::FATAL_ERROR,
          "real missing-response hang must terminate with FATAL_ERROR");
    CHECK(res.timed_out && s.timeout_calls == 1 && s.dsp_fatal,
          "missing-response timeout marks session fatal once");
    CHECK(res.noblock_polls > 0 && res.blocking_polls >= 1,
          "missing-response wait escalated from noblock (%llu) to blocking (%llu)",
          (unsigned long long) res.noblock_polls, (unsigned long long) res.blocking_polls);
    CHECK(res.responses_read == 0 && s.fence_val == 0,
          "no phantom responses or fence writes on silent hang");
}

void test_single_session_event_sync_control() {
    // Single-session control (use_batch_seq == true, opt_ndev == 1 && mdev.count == 1):
    //   1. Healthy batch completion -> OK, zero fence polls, never reads past target_batch_seq.
    //   2. Recoverable DSP error response -> RECOVERABLE_ERROR, not fatal, no timeout.
    //   3. Real missing-response hang -> FATAL_ERROR + timed_out.
    ggml_hexagon_wait_policy policy{};
    policy.spin_escalate_ms  = 50;
    policy.wait_timeout_ms   = 300;
    policy.spin_check_stride = 2;

    // Control 1: Healthy completion (req_seq already ahead at 2; event targets batch 1).
    {
        sim_event_session s{};
        s.req_seq = 2;
        s.rsp_seq = 0;
        s.responses.push_back({ 1, GGML_HEXAGON_HTP_STATUS_OK, 0, 0, 0 });
        s.responses.push_back({ 2, GGML_HEXAGON_HTP_STATUS_OK, 0, 0, 0 });

        const auto res = s.run_sync(
            /*use_batch_seq=*/true,
            /*target_batch_seq=*/1,
            /*fence_seq=*/0,
            /*event_recovery_gen=*/0,
            policy);
        CHECK(res.status == ggml_hexagon_event_sync_status::OK,
              "single-session healthy control -> OK");
        CHECK(res.fence_polls == 0 && res.responses_read == 1 && s.rsp_seq == 1 && s.responses.size() == 1,
              "single-session control polled 0 fences and stopped at target batch 1");
    }

    // Control 2: Recoverable DSP error response.
    {
        sim_event_session s{};
        s.req_seq          = 0;
        s.rsp_seq          = 0;
        s.has_buffered_ops = true;
        s.responses.push_back({ 1, 3u /* HTP_STATUS_INVAL_PARAMS */, 0, 0, 0 });

        const auto res = s.run_sync(
            /*use_batch_seq=*/true,
            /*target_batch_seq=*/1,
            /*fence_seq=*/0,
            /*event_recovery_gen=*/0,
            policy);
        CHECK(res.status == ggml_hexagon_event_sync_status::RECOVERABLE_ERROR,
              "single-session error control -> RECOVERABLE_ERROR");
        CHECK(!s.dsp_fatal && !res.timed_out && s.last_error == 3u && res.fence_polls == 0,
              "single-session error control stayed non-fatal without touching fence");
    }

    // Control 3: Real missing-response timeout.
    {
        sim_event_session s{};
        s.req_seq          = 0;
        s.rsp_seq          = 0;
        s.has_buffered_ops = true;
        s.clock_step_ms    = 50;

        const auto res = s.run_sync(
            /*use_batch_seq=*/true,
            /*target_batch_seq=*/1,
            /*fence_seq=*/0,
            /*event_recovery_gen=*/0,
            policy);
        CHECK(res.status == ggml_hexagon_event_sync_status::FATAL_ERROR,
              "single-session timeout control -> FATAL_ERROR");
        CHECK(res.timed_out && s.timeout_calls == 1 && s.dsp_fatal && res.fence_polls == 0,
              "single-session timeout control marked fatal with 0 fence polls");
    }
}

void test_dual_session_event_sync_edge_cases() {
    ggml_hexagon_wait_policy policy{};
    policy.spin_escalate_ms  = 50;
    policy.wait_timeout_ms   = 300;
    policy.spin_check_stride = 2;

    // Edge 1: Earlier batch 1 failed with queued error response BEFORE batch 2 wrote
    // a healthy fence -> ready-response drain catches batch 1's error immediately.
    {
        sim_event_session s{};
        s.req_seq      = 2;
        s.rsp_seq      = 0;
        s.fence_val    = 0x3001u;
        s.fence_status = GGML_HEXAGON_HTP_STATUS_OK;
        s.responses.push_back({ 1, 5u /* HTP_STATUS_VTCM_TOO_SMALL */, 0, 0, 0 });
        s.responses.push_back({ 2, GGML_HEXAGON_HTP_STATUS_OK, 0, 0, 0 });

        const auto res = s.run_sync(false, 2, 0x3001u, 0, policy);
        CHECK(res.status == ggml_hexagon_event_sync_status::RECOVERABLE_ERROR,
              "earlier queued batch error must not be masked by healthy later fence");
        CHECK(!s.dsp_fatal && s.last_error == 5u && s.rsp_seq == 1,
              "drained batch 1 error response and stopped before reading batch 2");
    }

    // Edge 2: Healthy dual-session fence updates before response packet arrives -> OK immediately.
    {
        sim_event_session s{};
        s.req_seq      = 2;
        s.rsp_seq      = 0;
        s.fence_val    = 0x3002u;
        s.fence_status = GGML_HEXAGON_HTP_STATUS_OK;
        // No response queued yet (EWOULDBLOCK on non-blocking peek).
        const auto res = s.run_sync(false, 1, 0x3002u, 0, policy);
        CHECK(res.status == ggml_hexagon_event_sync_status::OK,
              "healthy dual-session fence fast-path returns OK without blocking");
        CHECK(res.blocking_polls == 0 && s.max_cap_seen == 1,
              "healthy fence fast-path did 0 blocking polls and capped peek at target batch 1");
    }

    // Edge 3: Fence itself carries DSP error status -> RECOVERABLE_ERROR.
    {
        sim_event_session s{};
        s.req_seq      = 1;
        s.rsp_seq      = 0;
        s.fence_val    = 0x3003u;
        s.fence_status = 4u /* HTP_STATUS_INTERNAL_ERR */;
        const auto res = s.run_sync(false, 1, 0x3003u, 0, policy);
        CHECK(res.status == ggml_hexagon_event_sync_status::RECOVERABLE_ERROR,
              "fence error status -> RECOVERABLE_ERROR");
        CHECK(!s.dsp_fatal && s.fence_err_calls == 1 && res.fence_status == 4u && s.last_error == 4u,
              "fence error status latched via on_fence_error_fn");
    }

    // Edge 4: Stale recovery_gen changed mid-wait -> RECOVERY_GEN_CHANGED.
    {
        sim_event_session s{};
        s.req_seq = 1;
        s.rsp_seq = 0;
        const auto res = s.run_sync(false, 1, 0x3004u, 0, policy, true, /*bump_recovery_gen_on_poll=*/1);
        CHECK(res.status == ggml_hexagon_event_sync_status::RECOVERY_GEN_CHANGED,
              "stale event recovery_gen change -> RECOVERY_GEN_CHANGED");
        CHECK(!s.dsp_fatal && !res.timed_out,
              "recovery_gen change exits cleanly without fatal or timeout");
    }

    // Edge 5: Fatal FastRPC read error (0x8000040d) surfaces immediately without 30 s wait.
    {
        sim_event_session s{};
        s.req_seq = 1;
        s.rsp_seq = 0;
        s.responses.push_back({ 1, 0, static_cast<int>(GGML_HEXAGON_AEE_EBADSTATE), 0, 0 });
        const auto res = s.run_sync(false, 1, 0x3005u, 0, policy);
        CHECK(res.status == ggml_hexagon_event_sync_status::FATAL_ERROR,
              "fatal FastRPC read error during fence wait -> FATAL_ERROR");
        CHECK(s.dsp_fatal && !res.timed_out && s.timeout_calls == 0,
              "fatal FastRPC read error exited immediately without timing out");
    }
}

void test_session_handshake_ready() {
    // Primary HTP0 session (virt_idx == 0) never calls FASTRPC_RESERVE_NEW_SESSION,
    // so valid_session stays false; handshake completion requires handle + queue + iface.
    CHECK(ggml_hexagon_session_handshake_ready(0, false, true, true, true),
          "HTP0 (virt_idx=0) with valid_session=false and handle/queue/iface ready must pass");
    CHECK(ggml_hexagon_session_handshake_ready(0, true, true, true, true),
          "HTP0 (virt_idx=0) with valid_session=true and handle/queue/iface ready must pass");
    CHECK(!ggml_hexagon_session_handshake_ready(0, false, false, true, true),
          "HTP0 missing valid_handle must fail");
    CHECK(!ggml_hexagon_session_handshake_ready(0, false, true, false, true),
          "HTP0 missing valid_queue must fail");
    CHECK(!ggml_hexagon_session_handshake_ready(0, false, true, true, false),
          "HTP0 missing valid_iface must fail");

    // Secondary virtual sessions (virt_idx > 0) require FASTRPC_RESERVE_NEW_SESSION.
    CHECK(!ggml_hexagon_session_handshake_ready(1, false, true, true, true),
          "HTP1 (virt_idx=1) without valid_session must fail");
    CHECK(ggml_hexagon_session_handshake_ready(1, true, true, true, true),
          "HTP1 (virt_idx=1) with valid_session and handle/queue/iface ready must pass");
    CHECK(!ggml_hexagon_session_handshake_ready(1, true, false, true, true),
          "HTP1 missing valid_handle must fail");
    CHECK(!ggml_hexagon_session_handshake_ready(1, true, true, false, true),
          "HTP1 missing valid_queue must fail");
    CHECK(!ggml_hexagon_session_handshake_ready(1, true, true, true, false),
          "HTP1 missing valid_iface must fail");
    CHECK(ggml_hexagon_session_handshake_ready(2, true, true, true, true),
          "HTP2 (virt_idx=2) with all flags valid must pass");
    CHECK(!ggml_hexagon_session_handshake_ready(2, false, true, true, true),
          "HTP2 (virt_idx=2) without valid_session must fail");

    // Negative virtual index is always invalid.
    CHECK(!ggml_hexagon_session_handshake_ready(-1, true, true, true, true),
          "negative virt_idx must fail");
}

} // namespace

int main() {
    CHECK(ggml_hexagon_skip_env_open(0x72u, 0x72u), "repeated 0x72 stops before env");
    CHECK(ggml_hexagon_skip_env_open(0x80000600u, 0x80000600u), "repeated DSP RPC error stops before env");
    CHECK(!ggml_hexagon_skip_env_open(0x72u, 0x80000600u), "mixed errors preserve env retry");
    CHECK(!ggml_hexagon_skip_env_open(2u, 2u), "unrelated errors preserve env retry");
    CHECK(!ggml_hexagon_skip_env_open(0x72u, 0u), "successful search is usable");
    test_session_handshake_ready();
    test_fatal_fastrpc_error_classification();
    test_fast_path_noblock_zero_clock_overhead();
    test_async_cdsp_fatal_aborts_spin_immediately();
    test_spin_escalates_to_blocking_and_surfaces_0x8000040d();
    test_watchdog_timeout_on_silent_dsp_hang();
    test_multi_packet_progress_resets_watchdog();
    test_hlos_encoding_retry_and_fatal_read();
    test_session_error_recovery_state_machine();
    test_e2e_nonfatal_context_reload_transition();
    test_e2e_pipelined_unread_drain_sequence();
    test_dual_session_event_sync_unchanged_fence_with_error_response();
    test_dual_session_event_sync_real_missing_response_timeout();
    test_single_session_event_sync_control();
    test_dual_session_event_sync_edge_cases();
    std::printf("test-hexagon-wait: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
