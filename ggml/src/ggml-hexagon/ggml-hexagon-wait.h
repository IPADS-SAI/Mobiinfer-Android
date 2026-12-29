#ifndef GGML_HEXAGON_WAIT_H
#define GGML_HEXAGON_WAIT_H

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>

// Host-side Hexagon DSP wait/poll watchdog and fatal FastRPC error classifier.
//
// Motivation:
//   When GGML_HEXAGON_OPPOLL=1 (or =2 on decode batches), flush_pending() calls
//   dspqueue_read(..., timeo = 0) -> dspqueue_read_noblock(). That user-space
//   ring-buffer poll returns AEE_EWOULDBLOCK whenever the response queue is
//   empty and NEVER enters the FastRPC kernel driver. If the CDSP crashes (SSR,
//   status notification 3, FastRPC 0x8000040d / AEE_EBADSTATE), a pure
//   noblock spin loop spins at 100% CPU forever unless:
//     1. Fatal FastRPC errors (from dspqueue error_callback or concurrent
//        htp_iface_* calls) immediately flag the session fatal and break wait
//        loops.
//     2. Extended empty noblock spinning escalates to blocking dspqueue_read()
//        so the kernel driver surfaces CDSP death AND host CPU drops to 0%.
//     3. A hard per-sequence stall timeout guarantees bounded termination even
//        on silent DSP hangs.
//
// This header is deliberately dependency-free (no Hexagon SDK / AEEStdErr.h)
// so the state machine and poll loop can be unit-tested on the host.

// Both HLOS (AEE_EOFFSET == 0x00000000) and DSP (AEE_EOFFSET == 0x80000400)
// encodings can be returned across Android FastRPC / libcdsprpc builds.
static constexpr uint32_t GGML_HEXAGON_AEE_EOFFSET        = 0x80000400u;
static constexpr uint32_t GGML_HEXAGON_AEE_EEXPIRED_HLOS  = 0x0000000Cu;
static constexpr uint32_t GGML_HEXAGON_AEE_EEXPIRED_DSP   = 0x8000040Cu; // AEE_EOFFSET + 0x00C
static constexpr uint32_t GGML_HEXAGON_AEE_EEXPIRED       = GGML_HEXAGON_AEE_EEXPIRED_DSP;
static constexpr uint32_t GGML_HEXAGON_AEE_EBADSTATE_HLOS = 0x0000000Du;
static constexpr uint32_t GGML_HEXAGON_AEE_EBADSTATE_DSP  = 0x8000040Du; // AEE_EOFFSET + 0x00D (CDSP PD down / SSR)
static constexpr uint32_t GGML_HEXAGON_AEE_EBADSTATE      = GGML_HEXAGON_AEE_EBADSTATE_DSP;
static constexpr uint32_t GGML_HEXAGON_AEE_ERPC_HLOS      = 0x00000200u;
static constexpr uint32_t GGML_HEXAGON_AEE_ERPC_DSP       = 0x80000600u; // AEE_EOFFSET + 0x200
static constexpr uint32_t GGML_HEXAGON_AEE_ERPC           = GGML_HEXAGON_AEE_ERPC_DSP;
static constexpr uint32_t GGML_HEXAGON_AEE_ECONNRESET     = 104u;        // ECONNRESET / AEE_ECONNRESET
static constexpr uint32_t GGML_HEXAGON_AEE_EWOULDBLOCK    = 516u;        // AEE_EWOULDBLOCK

// On Android the vendor runtime can abort inside the third remote_handle64_open
// after both URI strategies failed with the same code. A skipped search has
// no result, so it must not suppress the environment fallback.
static inline bool ggml_hexagon_skip_env_open(uint32_t absolute_rc, uint32_t search_rc) {
    return absolute_rc == search_rc && (search_rc == 0x72u || search_rc == GGML_HEXAGON_AEE_ERPC_DSP);
}

// Session handshake readiness check shared by ggml_backend_hexagon_get_hwinfo()
// and host unit tests (tests/test-hexagon-wait.cpp).
//
// In ggml_hexagon_session::allocate(), `valid_session` is only set for
// secondary virtual sessions (`virt_idx > 0`) via FASTRPC_RESERVE_NEW_SESSION.
// The primary HTP0 session (`virt_idx == 0`) uses the default domain session,
// so handshake completion is established by `valid_handle && valid_queue &&
// valid_iface` (plus `valid_session` when `virt_idx > 0`).
static inline bool ggml_hexagon_session_handshake_ready(
        int  virt_idx,
        bool valid_session,
        bool valid_handle,
        bool valid_queue,
        bool valid_iface) {
    if (virt_idx < 0) {
        return false;
    }
    return ((virt_idx == 0) || valid_session) &&
           valid_handle &&
           valid_queue &&
           valid_iface;
}

static constexpr uint64_t GGML_HEXAGON_SPIN_ESCALATE_MS  = 50ULL;
static constexpr uint64_t GGML_HEXAGON_WAIT_TIMEOUT_MS   = 30000ULL;
static constexpr uint32_t GGML_HEXAGON_SPIN_CHECK_STRIDE = 4096u;

// Classify FastRPC / htp_iface_* return codes that indicate an unrecoverable
// CDSP / remote-PD death (SSR / status 3 / broken transport).
// Accepts both HLOS (AEE_EOFFSET=0) and DSP (AEE_EOFFSET=0x80000400) encodings.
// Normal recoverable errors (e.g. AEE_ENOMEMORY, AEE_EFAILED, AEE_EWOULDBLOCK,
// AEE_EEXPIRED on a blocking timeout) return false.
inline bool ggml_hexagon_is_fatal_fastrpc_err(int err) {
    if (err == 0) {
        return false;
    }
    const uint32_t u = static_cast<uint32_t>(err);
    return u == GGML_HEXAGON_AEE_EBADSTATE_HLOS ||
           u == GGML_HEXAGON_AEE_EBADSTATE_DSP  ||
           u == GGML_HEXAGON_AEE_ECONNRESET     ||
           u == GGML_HEXAGON_AEE_ERPC_HLOS      ||
           u == GGML_HEXAGON_AEE_ERPC_DSP;
}

// Return true if `err` from dspqueue_read() is a retryable empty/timeout code
// under either HLOS or DSP AEE_EOFFSET encoding.
inline bool ggml_hexagon_is_retryable_read_err(int err) {
    const uint32_t u = static_cast<uint32_t>(err);
    return u == GGML_HEXAGON_AEE_EWOULDBLOCK   ||
           u == GGML_HEXAGON_AEE_EEXPIRED_HLOS ||
           u == GGML_HEXAGON_AEE_EEXPIRED_DSP;
}

struct ggml_hexagon_wait_policy {
    uint64_t spin_escalate_ms  = GGML_HEXAGON_SPIN_ESCALATE_MS;
    uint64_t wait_timeout_ms   = GGML_HEXAGON_WAIT_TIMEOUT_MS;
    uint32_t spin_check_stride = GGML_HEXAGON_SPIN_CHECK_STRIDE;
};

struct ggml_hexagon_wait_decision {
    bool use_blocking_read = false;
    bool timed_out         = false;
};

// Per-sequence wait state used by flush_pending() and fence wait loops.
// On the hot decode spin path (< 1 ms), `now_ms_fn` is only invoked once every
// `spin_check_stride` empty polls so steady-state decode pays zero clock overhead.
struct ggml_hexagon_wait_state {
    ggml_hexagon_wait_policy policy{};
    bool     clock_started   = false;
    bool     escalated       = false;
    uint64_t start_ms        = 0;
    uint32_t empty_spins     = 0;

    explicit ggml_hexagon_wait_state(ggml_hexagon_wait_policy p = {}) : policy(p) {}

    void reset_for_next_seq() {
        clock_started = false;
        escalated     = false;
        start_ms      = 0;
        empty_spins   = 0;
    }

    // Whether the next read should use blocking timeout instead of noblock (0).
    bool should_block(bool want_spin) const {
        return !want_spin || escalated;
    }

    // Called after an empty/timeout poll (`AEE_EWOULDBLOCK` or `AEE_EEXPIRED`).
    // `was_blocking` is true when the call just used a blocking timeout.
    template <typename NowMsFn>
    ggml_hexagon_wait_decision on_empty(bool want_spin, bool was_blocking, NowMsFn && now_ms_fn) {
        ggml_hexagon_wait_decision dec{};
        dec.use_blocking_read = !want_spin || escalated;

        if (!was_blocking) {
            ++empty_spins;
            const uint32_t stride = policy.spin_check_stride > 0 ? policy.spin_check_stride : 1u;
            if ((empty_spins % stride) != 0u) {
                return dec;
            }
        }

        const uint64_t now_ms = now_ms_fn();
        if (!clock_started) {
            clock_started = true;
            start_ms      = now_ms;
            return dec;
        }

        const uint64_t elapsed = (now_ms >= start_ms) ? (now_ms - start_ms) : 0ULL;
        if (policy.wait_timeout_ms > 0 && elapsed >= policy.wait_timeout_ms) {
            dec.use_blocking_read = true;
            dec.timed_out         = true;
            return dec;
        }
        if (want_spin && !escalated && elapsed >= policy.spin_escalate_ms) {
            escalated             = true;
            dec.use_blocking_read = true;
        }
        return dec;
    }
};

enum class ggml_hexagon_poll_status {
    OK = 0,
    FATAL_SESSION,
    READ_ERROR,
    TIMEOUT,
};

struct ggml_hexagon_poll_result {
    ggml_hexagon_poll_status status = ggml_hexagon_poll_status::OK;
    int                      err    = 0;
    uint64_t                 packets_read = 0;
    uint64_t                 noblock_polls = 0;
    uint64_t                 blocking_polls = 0;
};

// Generic bounded poll driver shared by unit tests and session wait logic.
// - `has_pending_fn()` returns true while more responses are expected.
// - `want_spin_fn()` returns true if the current sequence prefers noblock spin.
// - `is_fatal_fn()` returns true if the session was asynchronously marked fatal.
// - `read_fn(bool blocking)` attempts to read one response packet; returns 0 on
//   packet received, AEE_EWOULDBLOCK / AEE_EEXPIRED when empty, or an error code.
// - `on_packet_fn()` consumes the received packet and advances sequence state.
// - `now_ms_fn()` returns monotonic milliseconds.
template <typename HasPendingFn, typename WantSpinFn, typename IsFatalFn,
          typename ReadFn, typename OnPacketFn, typename NowMsFn>
inline ggml_hexagon_poll_result ggml_hexagon_run_poll_loop(
        bool all,
        const ggml_hexagon_wait_policy & policy,
        HasPendingFn && has_pending_fn,
        WantSpinFn && want_spin_fn,
        IsFatalFn && is_fatal_fn,
        ReadFn && read_fn,
        OnPacketFn && on_packet_fn,
        NowMsFn && now_ms_fn) {
    ggml_hexagon_poll_result res{};
    ggml_hexagon_wait_state  wait(policy);

    while (has_pending_fn()) {
        if (is_fatal_fn()) {
            res.status = ggml_hexagon_poll_status::FATAL_SESSION;
            return res;
        }

        const bool want_spin = want_spin_fn();
        const bool blocking  = wait.should_block(want_spin);
        if (blocking) {
            ++res.blocking_polls;
        } else {
            ++res.noblock_polls;
        }

        const int err = read_fn(blocking);
        if (err == 0) {
            on_packet_fn();
            ++res.packets_read;
            wait.reset_for_next_seq();
            if (!all) {
                break;
            }
            continue;
        }

        if (ggml_hexagon_is_retryable_read_err(err)) {
            if (is_fatal_fn()) {
                res.status = ggml_hexagon_poll_status::FATAL_SESSION;
                return res;
            }
            const auto dec = wait.on_empty(want_spin, blocking, now_ms_fn);
            if (dec.timed_out) {
                res.status = ggml_hexagon_poll_status::TIMEOUT;
                res.err    = static_cast<int>(GGML_HEXAGON_AEE_EEXPIRED);
                return res;
            }
            continue;
        }

        res.status = ggml_hexagon_poll_status::READ_ERROR;
        res.err    = err;
        return res;
    }

    return res;
}

// Recovery action for a process-global ggml_hexagon_session when a backend
// finishes teardown or a new backend/buffer/event/borrow requests the session.
//
// Invariants:
//   - While any ggml_backend handle is still alive (live_backends > 0), a
//     non-fatal DSP op error MUST stay sticky across graph splits of that
//     context so no downstream split consumes corrupt outputs (PR #469).
//   - Once the last backend handle is freed (live_backends == 0), a non-fatal
//     error can be safely drained and cleared so a subsequent model/context
//     reload (e.g. switching 8K/16K -> 4K after a failed turn) works cleanly.
//   - A fatal DSP/FastRPC error (SSR, broken transport, watchdog timeout) can
//     only destroy and recreate the session once ALL external references
//     (live_backends, live_buffers, live_events, live_borrows) have reached
//     zero AND all Hexagon device contexts are quiescent (preventing any
//     cross-device cloned-buffer or peer UAF); otherwise fail closed.
enum class ggml_hexagon_session_recovery_action {
    none = 0,
    keep_sticky_active,
    drain_and_clear_error,
    recreate_session,
    keep_fatal_referenced,
};

inline ggml_hexagon_session_recovery_action ggml_hexagon_plan_session_recovery(
        bool     has_nonfatal_error,
        bool     dsp_fatal,
        uint32_t live_backends,
        uint32_t live_buffers,
        uint32_t live_events,
        uint32_t live_borrows          = 0,
        bool     all_devices_quiescent = true) {
    if (!has_nonfatal_error && !dsp_fatal) {
        return ggml_hexagon_session_recovery_action::none;
    }
    if (dsp_fatal) {
        if (all_devices_quiescent &&
            live_backends == 0 && live_buffers == 0 && live_events == 0 && live_borrows == 0) {
            return ggml_hexagon_session_recovery_action::recreate_session;
        }
        return ggml_hexagon_session_recovery_action::keep_fatal_referenced;
    }
    if (live_backends > 0) {
        return ggml_hexagon_session_recovery_action::keep_sticky_active;
    }
    return ggml_hexagon_session_recovery_action::drain_and_clear_error;
}

// Mirrors HTP_STATUS_OK (1) from htp/htp-ops.h without dragging SDK/HTP wire
// headers into this host-testable wait state machine (static_assert'd in ggml-hexagon.cpp).
static constexpr uint32_t GGML_HEXAGON_HTP_STATUS_OK = 1u;

enum class ggml_hexagon_event_sync_status {
    OK = 0,
    RECOVERABLE_ERROR,
    FATAL_ERROR,
    RECOVERY_GEN_CHANGED,
};

struct ggml_hexagon_event_sync_result {
    ggml_hexagon_event_sync_status status         = ggml_hexagon_event_sync_status::OK;
    uint32_t                       fence_status   = 0;
    uint64_t                       responses_read = 0;
    uint64_t                       noblock_polls  = 0;
    uint64_t                       blocking_polls = 0;
    uint64_t                       fence_polls    = 0;
    bool                           timed_out      = false;
};

// Bounded event-synchronize wait loop shared by ggml_hexagon_event_synchronize()
// and host unit tests (tests/test-hexagon-wait.cpp).
//
// Supports both modes:
//   - Single-session batch-seq mode (`use_batch_seq == true`): flushes up to
//     `target_batch_seq` and advances response handling until `rsp_seq >= target`.
//   - Dual/multi-session fence mode (`use_batch_seq == false`): tracks the
//     fence signal's `target_batch_seq` and advances response handling up to that
//     batch while polling the fence. If the DSP rejects that batch (or an earlier
//     queued batch) before executing HTP_OP_FENCE, the error response packet is
//     consumed immediately and surfaced as RECOVERABLE_ERROR instead of stalling
//     until the 30 s fatal watchdog timeout.
template <typename IsFatalFn, typename HasErrorFn, typename RecoveryGenChangedFn,
          typename GetReqSeqFn, typename GetRspSeqFn, typename ReadFenceFn,
          typename WantSpinFn, typename FlushIfNeededFn, typename AdvanceOneResponseFn,
          typename OnFenceErrorFn, typename OnTimeoutFn, typename SleepOrYieldFn,
          typename NowMsFn>
inline ggml_hexagon_event_sync_result ggml_hexagon_run_event_sync_wait(
        bool use_batch_seq,
        uint64_t target_batch_seq,
        uint32_t fence_seq,
        const ggml_hexagon_wait_policy & policy,
        IsFatalFn && is_fatal_fn,
        HasErrorFn && has_error_fn,
        RecoveryGenChangedFn && recovery_gen_changed_fn,
        GetReqSeqFn && get_req_seq_fn,
        GetRspSeqFn && get_rsp_seq_fn,
        ReadFenceFn && read_fence_fn,
        WantSpinFn && want_spin_fn,
        FlushIfNeededFn && flush_if_needed_fn,
        AdvanceOneResponseFn && advance_one_response_fn,
        OnFenceErrorFn && on_fence_error_fn,
        OnTimeoutFn && on_timeout_fn,
        SleepOrYieldFn && sleep_or_yield_fn,
        NowMsFn && now_ms_fn) {
    ggml_hexagon_event_sync_result res{};

    auto check_state = [&]() -> bool {
        if (is_fatal_fn()) {
            res.status = ggml_hexagon_event_sync_status::FATAL_ERROR;
            return false;
        }
        if (has_error_fn()) {
            res.status = ggml_hexagon_event_sync_status::RECOVERABLE_ERROR;
            return false;
        }
        if (recovery_gen_changed_fn()) {
            res.status = ggml_hexagon_event_sync_status::RECOVERY_GEN_CHANGED;
            return false;
        }
        return true;
    };

    if (!check_state()) {
        return res;
    }

    if (use_batch_seq) {
        if (target_batch_seq == 0) {
            return res;
        }
        if (get_rsp_seq_fn() >= target_batch_seq) {
            (void) check_state();
            return res;
        }

        flush_if_needed_fn(target_batch_seq);
        if (!check_state()) {
            return res;
        }

        const uint64_t target = std::min(target_batch_seq, get_req_seq_fn());
        ggml_hexagon_wait_state wait(policy);
        while (get_rsp_seq_fn() < target) {
            if (!check_state()) {
                return res;
            }
            const bool want_spin = want_spin_fn();
            const bool blocking  = wait.should_block(want_spin);
            if (blocking) {
                ++res.blocking_polls;
            } else {
                ++res.noblock_polls;
            }
            const int err = advance_one_response_fn(target, blocking);
            if (err == 0) {
                ++res.responses_read;
                wait.reset_for_next_seq();
                if (!check_state()) {
                    return res;
                }
                continue;
            }
            if (ggml_hexagon_is_retryable_read_err(err)) {
                if (!check_state()) {
                    return res;
                }
                const auto dec = wait.on_empty(want_spin, blocking, now_ms_fn);
                if (dec.timed_out) {
                    res.timed_out = true;
                    on_timeout_fn();
                    res.status = ggml_hexagon_event_sync_status::FATAL_ERROR;
                    return res;
                }
                continue;
            }
            res.status = ggml_hexagon_event_sync_status::FATAL_ERROR;
            return res;
        }
        (void) check_state();
        return res;
    }

    if (fence_seq == 0) {
        return res;
    }

    auto drain_ready_responses_up_to = [&](uint64_t cap) -> bool {
        while (cap > 0 && get_rsp_seq_fn() < cap) {
            if (!check_state()) {
                return false;
            }
            ++res.noblock_polls;
            const int err = advance_one_response_fn(cap, /*blocking=*/false);
            if (err == 0) {
                ++res.responses_read;
                if (!check_state()) {
                    return false;
                }
                continue;
            }
            if (ggml_hexagon_is_retryable_read_err(err)) {
                return check_state();
            }
            res.status = ggml_hexagon_event_sync_status::FATAL_ERROR;
            return false;
        }
        return check_state();
    };

    auto check_fence_done = [&](uint64_t cap, bool & done) -> bool {
        done = false;
        uint32_t fseq    = 0;
        uint32_t fstatus = 0;
        ++res.fence_polls;
        read_fence_fn(fseq, fstatus);
        if (static_cast<int32_t>(fseq - fence_seq) >= 0) {
            if (fstatus > GGML_HEXAGON_HTP_STATUS_OK) {
                res.fence_status = fstatus;
                on_fence_error_fn(fstatus);
                res.status = ggml_hexagon_event_sync_status::RECOVERABLE_ERROR;
                return false;
            }
            if (!drain_ready_responses_up_to(cap)) {
                return false;
            }
            done = true;
            return true;
        }
        return true;
    };

    // Fast path: check if the fence already signaled before flushing.
    {
        const uint64_t initial_cap = target_batch_seq > 0
            ? std::min(target_batch_seq, get_req_seq_fn())
            : 0ULL;
        bool done = false;
        if (!check_fence_done(initial_cap, done)) {
            return res;
        }
        if (done) {
            return res;
        }
    }

    flush_if_needed_fn(target_batch_seq);
    if (!check_state()) {
        return res;
    }

    const uint64_t target = target_batch_seq > 0
        ? std::min(target_batch_seq, get_req_seq_fn())
        : 0ULL;

    ggml_hexagon_wait_state wait(policy);
    while (true) {
        if (!check_state()) {
            return res;
        }
        bool done = false;
        if (!check_fence_done(target, done)) {
            return res;
        }
        if (done) {
            return res;
        }

        if (target > 0 && get_rsp_seq_fn() < target) {
            const bool want_spin = want_spin_fn();
            const bool blocking  = wait.should_block(want_spin);
            if (blocking) {
                ++res.blocking_polls;
            } else {
                ++res.noblock_polls;
            }
            const int err = advance_one_response_fn(target, blocking);
            if (err == 0) {
                ++res.responses_read;
                wait.reset_for_next_seq();
                continue;
            }
            if (ggml_hexagon_is_retryable_read_err(err)) {
                if (!check_state()) {
                    return res;
                }
                const auto dec = wait.on_empty(want_spin, blocking, now_ms_fn);
                if (dec.timed_out) {
                    res.timed_out = true;
                    on_timeout_fn();
                    res.status = ggml_hexagon_event_sync_status::FATAL_ERROR;
                    return res;
                }
                if (!blocking) {
                    sleep_or_yield_fn(/*use_blocking_sleep=*/false);
                }
                continue;
            }
            res.status = ggml_hexagon_event_sync_status::FATAL_ERROR;
            return res;
        }

        // All responses up to target have already been drained (or target == 0),
        // yet the fence is still unchanged: keep polling with bounded watchdog.
        const auto dec = wait.on_empty(/*want_spin=*/true, /*was_blocking=*/wait.escalated, now_ms_fn);
        if (dec.timed_out) {
            res.timed_out = true;
            on_timeout_fn();
            res.status = ggml_hexagon_event_sync_status::FATAL_ERROR;
            return res;
        }
        sleep_or_yield_fn(dec.use_blocking_read);
    }
}

#endif // GGML_HEXAGON_WAIT_H
