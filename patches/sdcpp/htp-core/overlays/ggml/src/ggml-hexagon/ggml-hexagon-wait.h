#ifndef GGML_HEXAGON_WAIT_H
#define GGML_HEXAGON_WAIT_H

#include <atomic>
#include <cstddef>
#include <cstdint>

// Host-side Hexagon DSP wait/poll watchdog, fatal FastRPC error classifier,
// and process-global session recovery state machine for vendored sdcpp.
//
// Motivation:
//   1. `dspqueue_read()` returns AEE_EEXPIRED under either HLOS (`0x0000000C`)
//      or DSP (`0x8000040C`) encoding when a blocking read times out, and
//      `AEE_EWOULDBLOCK` (`516`) under noblock polling (`timeo = 0`).
//   2. Without a bounded per-sequence watchdog and spin-to-block escalation,
//      a hung or crashed CDSP either loops forever on `0xc` / `AEE_EWOULDBLOCK`
//      or aborts the process on FastRPC errors instead of propagating
//      `GGML_STATUS_FAILED` cleanly to the imagegen pipeline.
//   3. Process-global `ggml_hexagon_session` instances outlive individual
//      `sd_ctx_t` contexts; once all handles drop to zero on context teardown,
//      non-fatal errors can be drained/cleared and fatal sessions recreated.
//
// Deliberately dependency-free (no Hexagon SDK / AEEStdErr.h) so the state
// machines can be unit-tested on the host.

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

static constexpr uint64_t GGML_HEXAGON_SPIN_ESCALATE_MS   = 50ULL;
static constexpr uint64_t GGML_HEXAGON_WAIT_TIMEOUT_MS    = 30000ULL;
static constexpr uint32_t GGML_HEXAGON_SPIN_CHECK_STRIDE  = 4096u;

// Classify FastRPC / htp_iface_* return codes that indicate an unrecoverable
// CDSP / remote-PD death (SSR / status 3 / broken transport).
// Accepts both HLOS (AEE_EOFFSET=0) and DSP (AEE_EOFFSET=0x80000400) encodings.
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

    bool should_block(bool want_spin) const {
        return !want_spin || escalated;
    }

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
    ggml_hexagon_poll_status status         = ggml_hexagon_poll_status::OK;
    int                      err            = 0;
    uint64_t                 packets_read   = 0;
    uint64_t                 noblock_polls  = 0;
    uint64_t                 blocking_polls = 0;
};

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
                res.err    = err;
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

enum class ggml_hexagon_rsp_check_status {
    ok = 0,
    bad_packet_shape,
    seq_mismatch,
};

// Validate response packet byte count and buffer count BEFORE reading any
// payload field (such as `rsp.seq`).
inline bool ggml_hexagon_validate_opbatch_rsp_shape(
        uint32_t rsp_size,
        uint32_t expected_rsp_size,
        uint32_t n_dbufs) {
    return rsp_size == expected_rsp_size && n_dbufs == 1u;
}

// Validate response packet size, buffer count, and expected sequence BEFORE
// indexing op_queue->op_cache or invoking op_queue->pop().
// Prefer ggml_hexagon_validate_opbatch_rsp_shape() or
// ggml_hexagon_drain_opbatch_responses() at call sites reading raw packets so
// `rsp.seq` is never read until `rsp_size == sizeof(rsp)` has been verified.
inline ggml_hexagon_rsp_check_status ggml_hexagon_validate_opbatch_rsp(
        uint32_t rsp_size,
        uint32_t expected_rsp_size,
        uint32_t n_dbufs,
        uint64_t rsp_seq,
        uint64_t expected_seq) {
    if (!ggml_hexagon_validate_opbatch_rsp_shape(rsp_size, expected_rsp_size, n_dbufs)) {
        return ggml_hexagon_rsp_check_status::bad_packet_shape;
    }
    if (rsp_seq != expected_seq) {
        return ggml_hexagon_rsp_check_status::seq_mismatch;
    }
    return ggml_hexagon_rsp_check_status::ok;
}

enum class ggml_hexagon_drain_status {
    OK = 0,
    FATAL_SESSION,
    READ_ERROR,
    TIMEOUT,
    BAD_RESPONSE,
    SEQ_MISMATCH,
};

struct ggml_hexagon_drain_result {
    ggml_hexagon_drain_status status          = ggml_hexagon_drain_status::OK;
    int                       err             = 0;
    uint32_t                  last_rsp_size   = 0;
    uint32_t                  last_n_dbufs    = 0;
    uint64_t                  got_seq         = 0;
    uint64_t                  expected_seq    = 0;
    uint64_t                  packets_drained = 0;
};

// Shared response-drain loop used by BOTH ggml_hexagon_session::flush_pending()
// and ggml_hexagon_session::drain_and_clear_nonfatal_error().
// Zero-initializes the response buffer and metadata on every iteration and
// validates byte count + buffer count BEFORE reading `rsp.seq` or invoking
// `on_valid_rsp_fn` (preventing uninitialized reads on short responses and
// out-of-bounds op_cache indexing on sequence mismatch). A nonblocking poll
// returns on an empty queue and leaves timeout handling to the caller.
template <typename RspT, typename DbufT,
          typename HasPendingFn, typename IsFatalFn,
          typename ReadFn, typename ExpectedSeqFn,
          typename OnValidRspFn, typename NowMsFn>
inline ggml_hexagon_drain_result ggml_hexagon_drain_opbatch_responses(
        bool                             all,
        bool                             want_spin,
        const ggml_hexagon_wait_policy & policy,
        HasPendingFn &&                  has_pending_fn,
        IsFatalFn &&                     is_fatal_fn,
        ReadFn &&                        read_fn,
        ExpectedSeqFn &&                 expected_seq_fn,
        OnValidRspFn &&                  on_valid_rsp_fn,
        NowMsFn &&                       now_ms_fn,
        bool                             nonblocking = false) {
    ggml_hexagon_drain_result res{};
    ggml_hexagon_wait_state   wait_state(policy);

    while (has_pending_fn()) {
        if (is_fatal_fn()) {
            res.status = ggml_hexagon_drain_status::FATAL_SESSION;
            return res;
        }

        RspT     rsp{};
        uint32_t rsp_size = 0;
        uint32_t flags    = 0;
        DbufT    dbuf{};
        uint32_t n_dbufs  = 0;

        const bool blocking = !nonblocking && wait_state.should_block(want_spin);
        const int  err      = read_fn(blocking, &flags, &n_dbufs, &dbuf,
                                      static_cast<uint32_t>(sizeof(rsp)), &rsp_size, &rsp);
        if (ggml_hexagon_is_retryable_read_err(err)) {
            if (is_fatal_fn()) {
                res.status = ggml_hexagon_drain_status::FATAL_SESSION;
                return res;
            }
            if (nonblocking) {
                return res;
            }
            const auto dec = wait_state.on_empty(want_spin, blocking, now_ms_fn);
            if (dec.timed_out) {
                res.status = ggml_hexagon_drain_status::TIMEOUT;
                res.err    = err;
                return res;
            }
            continue;
        }

        if (err != 0) {
            res.status = ggml_hexagon_drain_status::READ_ERROR;
            res.err    = err;
            return res;
        }

        wait_state.reset_for_next_seq();
        res.last_rsp_size = rsp_size;
        res.last_n_dbufs  = n_dbufs;

        // Validate byte count and buffer count BEFORE reading rsp.seq.
        if (!ggml_hexagon_validate_opbatch_rsp_shape(
                rsp_size, static_cast<uint32_t>(sizeof(RspT)), n_dbufs)) {
            res.status = ggml_hexagon_drain_status::BAD_RESPONSE;
            return res;
        }

        const uint64_t expected_seq = expected_seq_fn();
        const uint64_t got_seq      = static_cast<uint64_t>(rsp.seq);
        if (got_seq != expected_seq) {
            res.status       = ggml_hexagon_drain_status::SEQ_MISMATCH;
            res.got_seq      = got_seq;
            res.expected_seq = expected_seq;
            return res;
        }

        on_valid_rsp_fn(rsp, dbuf);
        ++res.packets_drained;
        if (!all) {
            break;
        }
    }

    return res;
}

enum class ggml_hexagon_fence_wait_status {
    READY,
    SESSION_ERROR,
    TIMEOUT,
};

template <typename StopFn, typename FenceReadyFn, typename PollFn, typename PauseFn, typename NowMsFn>
inline ggml_hexagon_fence_wait_status ggml_hexagon_wait_for_fence(
        const ggml_hexagon_wait_policy & policy,
        StopFn && stop,
        FenceReadyFn && fence_ready,
        PollFn && poll,
        PauseFn && pause,
        NowMsFn && now_ms) {
    ggml_hexagon_wait_state wait(policy);
    while (true) {
        if (stop()) {
            return ggml_hexagon_fence_wait_status::SESSION_ERROR;
        }
        if (fence_ready()) {
            return ggml_hexagon_fence_wait_status::READY;
        }

        poll();
        // A failed batch may skip the fence signal. Check the response
        // before applying the fence watchdog on this iteration.
        if (stop()) {
            return ggml_hexagon_fence_wait_status::SESSION_ERROR;
        }
        if (fence_ready()) {
            return ggml_hexagon_fence_wait_status::READY;
        }

        const auto decision = wait.on_empty(/*want_spin=*/true, wait.escalated, now_ms);
        if (decision.timed_out) {
            return ggml_hexagon_fence_wait_status::TIMEOUT;
        }
        pause(decision.use_blocking_read);
    }
}

enum class ggml_hexagon_event_wait_status {
    ok = 0,
    noop_unrecorded,
    consumer_in_error,
    producer_in_error,
    stale_producer_event,
};

// Validate a producer event BEFORE submitting a cross-device fence wait or
// recording peer dependencies on a consumer session.
inline ggml_hexagon_event_wait_status ggml_hexagon_check_event_wait(
        uint32_t event_seq,
        bool     consumer_has_error,
        bool     producer_has_error,
        uint64_t event_recovery_gen,
        uint64_t producer_recovery_gen) {
    if (consumer_has_error) {
        return ggml_hexagon_event_wait_status::consumer_in_error;
    }
    if (producer_has_error) {
        return ggml_hexagon_event_wait_status::producer_in_error;
    }
    if (event_seq == 0u) {
        return ggml_hexagon_event_wait_status::noop_unrecorded;
    }
    if (event_recovery_gen != producer_recovery_gen) {
        return ggml_hexagon_event_wait_status::stale_producer_event;
    }
    return ggml_hexagon_event_wait_status::ok;
}

struct ggml_hexagon_teardown_decision {
    bool call_iface_stop        = false;
    bool pre_unmap_before_stop  = false;
    bool quarantine_opqueue_shm = false;
    bool retain_quarantine      = false;
};

// Decide session teardown steps for vendored sdcpp's htp/main.c contract:
//   - htp_iface_stop() MUST run whenever valid_iface is true (even on fatal
//     0xc timeouts) so the DSP main_thread exits, closes dsp_queue, and
//     frees VTCM/ctx; otherwise htp_iface_close() returns AEE_EITEMBUSY.
//   - Healthy sessions pre-unmap fence/cloned buffers while h->ctx is alive.
//   - If htp_iface_stop() fails, op_queue->shm_buf must also be quarantined
//     because DSP thread quiescence is unconfirmed.
//   - Because vendored sdcpp's htp_iface_stop() frees ctx without walking
//     ctx->mmap[], any quarantined rpcmem block has an unconfirmed DSP unmap
//     and must be retained (never unmapped/pooled/freed) at release() end.
inline ggml_hexagon_teardown_decision ggml_hexagon_plan_session_teardown(
        bool   valid_iface,
        bool   dsp_fatal,
        int    stop_err,
        size_t quarantined_count) {
    ggml_hexagon_teardown_decision dec{};
    dec.call_iface_stop        = valid_iface;
    dec.pre_unmap_before_stop  = valid_iface && !dsp_fatal;
    dec.quarantine_opqueue_shm = valid_iface && (stop_err != 0);
    dec.retain_quarantine      = (quarantined_count > 0) || dec.quarantine_opqueue_shm;
    return dec;
}

#endif // GGML_HEXAGON_WAIT_H
