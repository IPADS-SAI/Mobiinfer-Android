#pragma once

// Per-submission MoE step state shared by llama_context and the slot runtime.
// This is an internal header: no public C ABI or model-facing configuration.
// A step is issued at graph submission, completed only at an existing
// completion boundary (callback-synchronous compute, explicit Stage-2 sync,
// or llama_context::synchronize), and settled exactly once in submission order.

#include "ggml.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace llama_moe {

enum class step_failure : uint8_t {
    STEP_FAILURE_NONE = 0,
    STEP_FAILURE_SUBMIT,
    STEP_FAILURE_KV_STREAM,
    STEP_FAILURE_REQUIRED_IO,
};

enum class step_cancel : uint8_t {
    STEP_CANCEL_NONE = 0,
    STEP_CANCEL_CALLBACK,
    STEP_CANCEL_EXTERNAL,
};

// Owned by one submission until FIFO settlement. The vectors exchange storage
// with the compute scratch so a synchronous step reuses its original buffers.
struct step_history {
    std::vector<int32_t> tokens;
    std::vector<int32_t> experts;
    int32_t l0_stride = 0;
    int32_t rows      = 0;
};

struct step_runtime_state {
    uint32_t decode_layers         = 0;
    uint32_t unique                = 0;
    uint32_t misses                = 0;
    uint32_t pf_used               = 0;
    int32_t  prefill_rows          = 0;
    int32_t  cleared_decode_layers = 0;
    uint32_t residency_num         = 0;
    uint32_t residency_den         = 0;
    uint64_t pf_published_end      = 0;
    bool     touched               = false;
    step_history history;
};

struct step_result {
    uint64_t           epoch         = 0;
    step_runtime_state runtime       = {};
    bool               issued        = false;
    bool               submitted     = false;
    bool               submit_ok     = false;
    bool               completed     = false;
    bool               settled       = false;
    bool               committed     = false;
    step_failure       failure       = step_failure::STEP_FAILURE_NONE;
    step_cancel        cancel_reason = step_cancel::STEP_CANCEL_NONE;

    void begin(uint64_t new_epoch) {
        auto buffers = std::move(runtime.history);
        buffers.tokens.clear();
        buffers.experts.clear();
        buffers.l0_stride = 0;
        buffers.rows = 0;
        *this = step_result{};
        runtime.history = std::move(buffers);
        epoch = new_epoch;
        issued = true;
    }

    bool failed() const { return failure != step_failure::STEP_FAILURE_NONE; }
    bool cancelled() const { return cancel_reason != step_cancel::STEP_CANCEL_NONE; }

    void fail(step_failure reason) {
        if (!failed()) {
            failure = reason;
        }
    }

    void cancel(step_cancel reason) {
        if (!cancelled()) {
            cancel_reason = reason;
        }
    }

    void note_submitted(ggml_status status) {
        submitted = true;
        submit_ok = status == GGML_STATUS_SUCCESS;
        if (status == GGML_STATUS_ABORTED) {
            cancel(step_cancel::STEP_CANCEL_EXTERNAL);
        } else if (!submit_ok) {
            fail(step_failure::STEP_FAILURE_SUBMIT);
        }
    }

    void note_completed() {
        completed = true;
    }

    // ask=true returning false simply means "no observation needed". A false
    // answer to ask=false makes the scheduler abandon the remaining nodes
    // while still returning SUCCESS, so it must latch an interruption here.
    bool note_eval(bool ask, bool result, bool kv_failure = false) {
        if (!ask && !result) {
            if (kv_failure) {
                fail(step_failure::STEP_FAILURE_KV_STREAM);
            } else {
                cancel(step_cancel::STEP_CANCEL_CALLBACK);
            }
        }
        return result;
    }

    bool can_commit() const {
        return issued && submitted && submit_ok && completed && !failed() && !cancelled();
    }

    // Returns true exactly once, on the first settlement after completion.
    bool settle() {
        if (!issued || settled || !completed) {
            return false;
        }
        settled = true;
        committed = can_commit();
        return true;
    }
};

template <size_t Capacity>
class step_ledger {
    static_assert(Capacity > 0, "step_ledger capacity must be positive");

public:
    static constexpr size_t capacity() { return Capacity; }

    size_t size() const { return count; }
    bool empty() const { return count == 0; }

    step_result * begin() {
        if (count == Capacity) {
            return nullptr;
        }
        const size_t idx = (head + count) % Capacity;
        records[idx].begin(++next_epoch);
        ++count;
        return &records[idx];
    }

    void note_drained() {
        for (size_t i = 0; i < count; ++i) {
            records[(head + i) % Capacity].note_completed();
        }
    }

    // Marks all records completed when the caller drained the whole backend
    // (drained=true), then settles the ready prefix in submission order.
    template <class Finish>
    size_t settle_ready(bool drained, Finish && finish) {
        if (drained) {
            note_drained();
        }
        size_t n = 0;
        while (count > 0) {
            step_result & r = records[head];
            if (!r.settle()) {
                break;
            }
            finish(r);
            head = (head + 1) % Capacity;
            --count;
            ++n;
        }
        // Prefer the same warmed records on each drain.
        if (count == 0) {
            head = 0;
        }
        return n;
    }

private:
    std::array<step_result, Capacity> records{};
    size_t   head       = 0;
    size_t   count      = 0;
    uint64_t next_epoch = 0;
};

} // namespace llama_moe
