#pragma once

// Process-wide LRU disk session KV snapshot store bridge for Android JNI.
// Coordinates lifecycle, stats aggregation (including sysprompt `.kvsnap`
// storage), and propagation into MoeRuntime without duplicating mutex/store
// management across llama_jni.cpp.

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>

class MoeRuntime;

namespace mobiinfer {

struct SessionKvSnapshotConfigResult {
    bool     enabled    = true;
    uint64_t max_bytes  = 0;
    bool     reopened   = false;
    bool     propagated = false;
    bool     store_open = false;
    uint32_t min_tokens = 0;
};

// Configure or reopen the session KV snapshot store and propagate to any active MoeRuntime.
SessionKvSnapshotConfigResult configure_session_kv_snapshots(
        const std::string & dir,
        bool enabled,
        int64_t max_bytes,
        std::mutex & moe_runtime_mtx,
        std::unique_ptr<MoeRuntime> & moe_runtime);

// Attach the process-wide session KV snapshot store (lazy-opening if configured) to `runtime`.
void attach_session_kv_snapshots(MoeRuntime & runtime);

// Return [total_bytes, max_bytes, entry_count, max_entries], combining both
// session snapshots and system-prompt `.kvsnap` files.
std::array<int64_t, 4> get_session_kv_snapshot_stats();

// Clear session snapshots + system-prompt `.kvsnap` files and invalidate MoeRuntime preload.
bool clear_session_kv_snapshots(
        std::mutex & moe_runtime_mtx,
        std::unique_ptr<MoeRuntime> & moe_runtime,
        size_t * out_sys_removed = nullptr);

bool     is_session_kv_snapshots_enabled();
uint32_t session_kv_snapshot_min_tokens();

} // namespace mobiinfer
