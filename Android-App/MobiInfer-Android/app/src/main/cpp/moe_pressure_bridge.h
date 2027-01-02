#pragma once

#include "android_env_guard.h"
#include "android_prop_registry.h"
#include "llama.h"
#include "moe_runtime.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <unordered_map>

namespace mobiinfer {

inline constexpr int32_t kPressureBgIdleKvOffloadSentinel = -1;

// Single source of truth for populating MoeWindowStats from a live llama_context
// and llama_pressure_stats snapshot (shared by llama_jni.cpp and moe_runtime.cpp).
inline MoeWindowStats populate_moe_window_stats(
        llama_context * ctx,
        const llama_pressure_stats & pstats,
        size_t kv_freed_idle = 0,
        size_t kv_offloaded_bg = 0) {
    MoeWindowStats stats{};
    stats.dynamic_window_env = android_env_leading_nonzero("LLAMA_MOE_DYNAMIC_WINDOW") == 1;
    if (!ctx) {
        return stats;
    }
    stats.has_context = true;
    stats.context_size = (int32_t) llama_n_ctx(ctx);
    stats.width = llama_moe_window_width(ctx);
    const size_t mapped = llama_moe_chunk_paging_mapped_bytes(ctx);
    stats.window_bytes = mapped > 0 ? mapped : llama_moe_window_bytes(ctx);
    stats.full_bytes = llama_moe_pressure_full_bytes(ctx);
    stats.pool_bytes = llama_moe_pool_bytes(ctx);
    stats.generation = llama_moe_window_generation(ctx);
    stats.unique_experts = llama_moe_total_unique(ctx);
    stats.miss_experts = llama_moe_total_miss(ctx);
    stats.pressure_tier = pstats.pressure_tier;
    if (kv_offloaded_bg > 0 && stats.pressure_tier < LLAMA_PRESSURE_TIER_KV_FLASH_OFFLOAD) {
        stats.pressure_tier = LLAMA_PRESSURE_TIER_KV_FLASH_OFFLOAD;
    } else if (kv_freed_idle > 0 && stats.pressure_tier == LLAMA_PRESSURE_TIER_NONE) {
        stats.pressure_tier = LLAMA_PRESSURE_TIER_KV_TRIM;
    }
    stats.kv_offload_mode           = pstats.kv_offload_mode;
    stats.kv_trimmed_bytes          = pstats.kv_trimmed_bytes + (uint64_t) kv_freed_idle;
    stats.kv_offloaded_bytes        = pstats.kv_offloaded_bytes;
    stats.last_kv_trimmed_bytes     = pstats.last_kv_trimmed_bytes + (uint64_t) kv_freed_idle;
    stats.last_kv_offloaded_bytes   = pstats.last_kv_offloaded_bytes + (uint64_t) kv_offloaded_bg;
    stats.last_moe_freed_bytes      = pstats.last_moe_freed_bytes;
    stats.last_step_us              = pstats.last_step_us;
    stats.moe_slots_cur             = pstats.moe_window_slots_cur;
    stats.moe_slots_max             = pstats.moe_window_slots_max;
    stats.streamer_prefetch_io_us   = pstats.streamer_prefetch_io_us;
    stats.streamer_acquire_stall_us = pstats.streamer_acquire_stall_us;
    stats.streamer_qsa_gather_us    = pstats.streamer_qsa_gather_us;
    stats.streamer_bytes_read       = pstats.streamer_bytes_read;
    stats.streamer_prefetch_reqs    = pstats.streamer_prefetch_reqs;
    stats.streamer_qsa_gather_calls = pstats.streamer_qsa_gather_calls;
    return stats;
}

inline nlohmann::json moe_window_stats_to_json(const MoeWindowStats & stats) {
    return nlohmann::json{
        { "ready",                     stats.has_context },
        { "dynamic_env",               stats.dynamic_window_env },
        { "mmproj_loaded",             stats.mmproj_loaded },
        { "context_size",              stats.context_size },
        { "startup_budget_mb",         stats.startup_budget_mb },
        { "active_draft_family",         stats.active_draft_family },
        { "width",                     stats.width },
        { "window_bytes",              stats.window_bytes },
        { "full_bytes",                stats.full_bytes },
        { "pool_bytes",                stats.pool_bytes },
        { "generation",                stats.generation },
        { "unique",                    stats.unique_experts },
        { "miss",                      stats.miss_experts },
        { "pressure_tier",             stats.pressure_tier },
        { "kv_offload_mode",           stats.kv_offload_mode },
        { "kv_trimmed_bytes",          stats.kv_trimmed_bytes },
        { "kv_offloaded_bytes",        stats.kv_offloaded_bytes },
        { "last_kv_trimmed_bytes",     stats.last_kv_trimmed_bytes },
        { "last_kv_offloaded_bytes",   stats.last_kv_offloaded_bytes },
        { "last_moe_freed_bytes",      stats.last_moe_freed_bytes },
        { "last_step_us",              stats.last_step_us },
        { "moe_window_slots_cur",      stats.moe_slots_cur },
        { "moe_window_slots_max",      stats.moe_slots_max },
        { "streamer_prefetch_io_us",   stats.streamer_prefetch_io_us },
        { "streamer_acquire_stall_us", stats.streamer_acquire_stall_us },
        { "streamer_qsa_gather_us",    stats.streamer_qsa_gather_us },
        { "streamer_bytes_read",       stats.streamer_bytes_read },
        { "streamer_prefetch_reqs",    stats.streamer_prefetch_reqs },
        { "streamer_qsa_gather_calls", stats.streamer_qsa_gather_calls },
    };
}

// Resolve effective shrink/grow watermarks, need margin, and cooldown.
// Returns the exact effective grow threshold (`high + max(0, need)`) so active
// polls match llama_moe_pressure_step() / llama-context.cpp unconditionally.
inline int32_t resolve_pressure_watermarks(
        int32_t & low, int32_t & high, int32_t & need, int32_t & cooldown) {
    const int32_t env_shrink_low = android_env_get_int_bounded("LLAMA_MOE_CHUNK_SHRINK_LOW_MB", -1, 1, 65536);
    const int32_t env_grow_high  = android_env_get_int_bounded("LLAMA_MOE_CHUNK_GROW_HIGH_MB",  -1, 1, 65536);
    if (env_shrink_low > 0) {
        low = env_shrink_low;
    }
    if (env_grow_high > 0) {
        high = env_grow_high;
        // LLAMA_MOE_CHUNK_GROW_HIGH_MB specifies the exact restore threshold;
        // clear the default need margin so L3 (`high + max(0, need)`) agrees
        // with `grow_thresh_mb` unless debug.mobiinfer.pressure_need_mb overrides it.
        need = 0;
    }
    const auto prop_wm = read_android_pressure_props(low, high, need, cooldown);
    low  = prop_wm.low_mb;
    high = prop_wm.high_mb;
    if (high <= low) {
        if (env_shrink_low > 0 && env_grow_high <= 0) {
            high = low + 256;
        } else if (env_grow_high > 0 && env_shrink_low <= 0) {
            low = std::max<int32_t>(1, high - 256);
        }
    }
    if (high <= low) {
        high = low + 256;
    }
    need     = prop_wm.need_mb;
    cooldown = prop_wm.cooldown_ms;
    return high + std::max<int32_t>(0, need);
}

struct PressureSyncRequest {
    uint64_t seq             = 0;
    int32_t  low_mb          = 2500;
    int32_t  high_mb         = 3800;
    int32_t  need_mb         = 600;
    int32_t  cooldown_ms     = 500;
    int64_t  requested_at_ms = 0;
};

struct PressureSyncResult {
    int64_t        delta_bytes = 0;
    MoeWindowStats stats{};
    bool           busy        = false;
};

// Encapsulates the decode-owner pressure hand-off state, app cache/files dirs,
// progressive boot kick, and mutex-protected sync request queue shared between
// llama_jni.cpp and moe_runtime.cpp.
class PressureControllerState {
public:
    void set_elastic(bool active);
    void set_kv_paged(bool active);
    void set_kv_streaming_pinned(bool pinned);
    void set_co_resident(bool co_resident);

    bool is_elastic() const { return elastic_active_.load(std::memory_order_acquire); }
    bool is_kv_paged() const { return kv_paged_active_.load(std::memory_order_acquire); }
    bool is_co_resident() const { return co_resident_.load(std::memory_order_acquire); }

    void notify_async(int64_t requested_at_ms);
    void cancel();
    int64_t handled_at_ms() const { return handled_ms_.load(std::memory_order_acquire); }
    void record_handled_ms(int64_t requested_at_ms);

    uint64_t submit_sync(int32_t low_mb, int32_t high_mb,
                         int32_t need_mb, int32_t cooldown_ms,
                         int64_t requested_at_ms);
    bool wait_sync(uint64_t seq, int32_t timeout_ms,
                   int64_t * out_delta_bytes,
                   MoeWindowStats * out_stats,
                   bool * out_busy = nullptr);

    // Executed EXCLUSIVELY on server_context's sole owner thread (impl->worker).
    // `all_slots_idle` indicates whether every server slot is currently idle.
    int worker_step(llama_context * ctx, bool all_slots_idle = true);

    void kick_progressive_boot() {
        progressive_boot_kick_.store(true, std::memory_order_release);
    }

    // App storage directories shared with MoeRuntime and KV offload / snapshot stores.
    // files_dir_ is injected by Context.filesDir. An unset value is intentional
    // and keeps diagnostics fail-closed instead of guessing an Android package path.
    void set_cache_dir(const std::string & dir);
    std::string get_cache_dir() const;
    void apply_kv_offload_dir(llama_context * ctx) const;

    void set_files_dir(const std::string & dir);
    std::string get_files_dir() const;

    // Resolves the system-prompt `.kvsnap` directory (LLAMA_KVSNAP_DIR env or `<cache_dir>/kvsnap`).
    std::string resolve_sysprompt_kvsnap_dir() const;

private:
    void reset_poll_backoff();

    std::atomic<bool>    elastic_active_{false};
    std::atomic<bool>    kv_paged_active_{false};
    std::atomic<bool>    kv_streaming_pinned_{false};
    std::atomic<bool>    pending_{false};
    std::atomic<int64_t> handled_ms_{0};
    std::atomic<bool>    co_resident_{false};
    std::atomic<int64_t> last_poll_ms_{0};
    std::atomic<int64_t> shrink_backoff_until_ms_{0};
    std::atomic<int32_t> shrink_backoff_ms_{0};
    std::atomic<int32_t> shrink_backoff_pos_max_{-1};
    std::atomic<int64_t> grow_backoff_until_ms_{0};
    std::atomic<bool>    progressive_boot_kick_{false};

    std::mutex                                     mtx_;
    std::condition_variable                        cv_;
    int64_t                                        async_ms_ = 0;
    uint64_t                                       sync_seq_ = 0;
    uint64_t                                       cancel_epoch_ = 0;
    std::deque<PressureSyncRequest>                sync_queue_;
    std::unordered_map<uint64_t, PressureSyncResult> sync_results_;

    mutable std::mutex dirs_mtx_;
    std::string        cache_dir_;
    std::string        files_dir_;
};

// Process-wide bridge accessors (pressure_controller() in moe_pressure_controller.cpp;
// remaining hardware probes in llama_jni.cpp).
PressureControllerState & pressure_controller();
int  htp_session_count();
int  hexagon_htp_arch();
bool low_vmem_required();

} // namespace mobiinfer
