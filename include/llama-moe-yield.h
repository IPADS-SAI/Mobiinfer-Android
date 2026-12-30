#pragma once

#include "llama.h"

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Optional per-thread cooperative yield hooks invoked by the MoE slot runtime
// during pure host-RAM/storage I/O waits (e.g., synchronous UFS demand installs
// or background prefill/decode I/O waits) when the accelerator backend has
// already synchronized at a CPU custom-op split boundary.
//
// Invariants enforced by the runtime before invoking begin_bubble:
//  - The current thread is NOT inside an in-graph DSP callback (such as
//    Stage-2 on_miss).
//  - The I/O wait only touches storage and host-addressable memory and does
//    not invoke backend session APIs while yielded.
//  - If begin_bubble returns a non-zero token, end_bubble(user_data, token)
//    is guaranteed to be called on the same thread before execution resumes
//    (including on exception unwind).
struct llama_moe_bubble_yield_hooks {
    void * user_data;
    bool (*wants_yield)(void * user_data);
    uint64_t (*begin_bubble)(void * user_data, int32_t layer, int32_t n_experts, bool is_prefill);
    void (*end_bubble)(void * user_data, uint64_t token);
};

// Installs bubble-yield hooks for the calling thread and returns the previous
// hooks so callers can stack/restore them cleanly via RAII.
LLAMA_API struct llama_moe_bubble_yield_hooks llama_moe_set_thread_bubble_yield_hooks(
    struct llama_moe_bubble_yield_hooks hooks);

// Synchronizes only HTP* backends registered in ctx's scheduler without
// mutating MoE step state or perf counters, safe to invoke mid-graph before
// yielding a shared HTP session during a synchronized UFS bubble.
LLAMA_API void llama_moe_sync_htp_backends(struct llama_context * ctx);

#ifdef __cplusplus
}
#endif
