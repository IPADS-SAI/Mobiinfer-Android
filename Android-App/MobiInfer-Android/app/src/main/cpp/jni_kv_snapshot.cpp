#include "jni_kv_snapshot.h"

#include "moe_kvsnap.h"
#include "moe_pressure_bridge.h"
#include "moe_runtime.h"
#include "src/llama-kv-snapshot-store.h"

#include <atomic>
#include <filesystem>

namespace mobiinfer {

namespace {

constexpr size_t   kSessionKvSnapMaxEntries = k_llama_kv_snapshot_default_max_entries;
constexpr uint32_t kSessionKvSnapMinTokens  = k_llama_kv_snapshot_default_min_tokens;

struct SessionKvSnapshotState {
    std::mutex                               mtx;
    std::string                              dir;
    uint64_t                                 max_bytes = k_llama_kv_snapshot_default_max_bytes;
    std::shared_ptr<std::atomic<bool>>       enabled   = std::make_shared<std::atomic<bool>>(true);
    std::shared_ptr<llama_kv_snapshot_store> store;
};

SessionKvSnapshotState & snapshot_state() {
    static SessionKvSnapshotState state;
    return state;
}

std::shared_ptr<llama_kv_snapshot_store> ensure_store_locked(SessionKvSnapshotState & st) {
    if (!st.store && !st.dir.empty()) {
        llama_kv_snapshot_store_config cfg{};
        cfg.snapshot_dir = st.dir;
        cfg.max_bytes    = st.max_bytes;
        cfg.max_entries  = kSessionKvSnapMaxEntries;
        st.store = std::make_shared<llama_kv_snapshot_store>(cfg);
    }
    return st.store;
}

} // namespace

SessionKvSnapshotConfigResult configure_session_kv_snapshots(
        const std::string & dir,
        bool enabled,
        int64_t max_bytes,
        std::mutex & moe_runtime_mtx,
        std::unique_ptr<MoeRuntime> & moe_runtime) {
    auto & st = snapshot_state();
    st.enabled->store(enabled, std::memory_order_release);

    const uint64_t clamped_max_bytes = (max_bytes > 0)
        ? static_cast<uint64_t>(max_bytes)
        : k_llama_kv_snapshot_default_max_bytes;

    bool reopened = false;
    std::shared_ptr<llama_kv_snapshot_store> active_store;
    {
        std::lock_guard<std::mutex> lock(st.mtx);
        const bool dir_changed = !dir.empty() && dir != st.dir;
        const bool cap_changed = (clamped_max_bytes != st.max_bytes);
        if (!dir.empty()) {
            st.dir = dir;
        }
        st.max_bytes = clamped_max_bytes;
        if (!st.dir.empty() && (!st.store || dir_changed || cap_changed)) {
            llama_kv_snapshot_store_config cfg{};
            cfg.snapshot_dir = st.dir;
            cfg.max_bytes    = st.max_bytes;
            cfg.max_entries  = kSessionKvSnapMaxEntries;
            st.store = std::make_shared<llama_kv_snapshot_store>(cfg);
            reopened = true;
        }
        active_store = (st.store && st.store->is_open()) ? st.store : nullptr;
    }

    bool propagated = false;
    if (reopened) {
        std::lock_guard<std::mutex> lock(moe_runtime_mtx);
        if (moe_runtime) {
            moe_runtime->setSessionKvSnapshotStore(
                active_store, st.enabled, kSessionKvSnapMinTokens);
            propagated = true;
        }
    }

    SessionKvSnapshotConfigResult result{};
    result.enabled    = enabled;
    result.max_bytes  = clamped_max_bytes;
    result.reopened   = reopened;
    result.propagated = propagated;
    result.store_open = (active_store != nullptr);
    result.min_tokens = kSessionKvSnapMinTokens;
    return result;
}

void attach_session_kv_snapshots(MoeRuntime & runtime) {
    auto & st = snapshot_state();
    std::shared_ptr<llama_kv_snapshot_store> snap_store;
    std::shared_ptr<std::atomic<bool>>       snap_flag;
    {
        std::lock_guard<std::mutex> lock(st.mtx);
        auto store = ensure_store_locked(st);
        snap_store = (store && store->is_open()) ? store : nullptr;
        snap_flag  = st.enabled;
    }
    runtime.setSessionKvSnapshotStore(
        std::move(snap_store), std::move(snap_flag), kSessionKvSnapMinTokens);
}

std::array<int64_t, 4> get_session_kv_snapshot_stats() {
    auto & st = snapshot_state();
    std::array<int64_t, 4> values = {
        0,
        static_cast<int64_t>(k_llama_kv_snapshot_default_max_bytes),
        0,
        static_cast<int64_t>(kSessionKvSnapMaxEntries),
    };
    std::shared_ptr<llama_kv_snapshot_store> store;
    {
        std::lock_guard<std::mutex> lock(st.mtx);
        values[1] = static_cast<int64_t>(st.max_bytes);
        store = ensure_store_locked(st);
    }
    if (store && store->is_open()) {
        const auto stats = store->stats();
        values[0] = static_cast<int64_t>(stats.total_bytes);
        values[1] = static_cast<int64_t>(stats.max_bytes);
        values[2] = static_cast<int64_t>(stats.entry_count);
        values[3] = static_cast<int64_t>(stats.max_entries);
    }
    // Include system-prompt `.kvsnap` store bytes/entries so UI "KV Snapshots"
    // reflects ALL persisted snapshot storage rather than hiding up to 256 MiB.
    const std::string sys_dir = pressure_controller().resolve_sysprompt_kvsnap_dir();
    if (!sys_dir.empty()) {
        std::error_code ec;
        if (std::filesystem::is_directory(sys_dir, ec)) {
            const KvSnapStore sys_store(sys_dir);
            const auto sys_st = sys_store.stats();
            values[0] += static_cast<int64_t>(sys_st.total_bytes);
            values[2] += static_cast<int64_t>(sys_st.entry_count);
        }
    }
    return values;
}

bool clear_session_kv_snapshots(
        std::mutex & moe_runtime_mtx,
        std::unique_ptr<MoeRuntime> & moe_runtime,
        size_t * out_sys_removed) {
    auto & st = snapshot_state();
    std::shared_ptr<llama_kv_snapshot_store> store;
    {
        std::lock_guard<std::mutex> lock(st.mtx);
        store = ensure_store_locked(st);
    }
    bool cleared_any = false;
    if (store && store->is_open()) {
        store->clear_all();
        cleared_any = true;
    }
    size_t sys_removed = 0;
    const std::string sys_dir = pressure_controller().resolve_sysprompt_kvsnap_dir();
    if (!sys_dir.empty()) {
        std::error_code ec;
        if (std::filesystem::is_directory(sys_dir, ec)) {
            KvSnapStore sys_store(sys_dir);
            sys_removed = sys_store.clear_all();
            cleared_any = true;
        }
    }
    {
        std::lock_guard<std::mutex> lock(moe_runtime_mtx);
        if (moe_runtime) {
            moe_runtime->invalidateKvSnapPreload();
        }
    }
    if (out_sys_removed) {
        *out_sys_removed = sys_removed;
    }
    return cleared_any;
}

bool is_session_kv_snapshots_enabled() {
    auto & st = snapshot_state();
    return st.enabled && st.enabled->load(std::memory_order_acquire);
}

uint32_t session_kv_snapshot_min_tokens() {
    return kSessionKvSnapMinTokens;
}

} // namespace mobiinfer
