#include "moe_pressure_bridge.h"

#include "logging.h"

#include <algorithm>
#include <chrono>
#include <cstdio>

// Single-owner pressure controller hand-off.
//
// ALL llama_synchronize() and llama_moe_pressure_step() calls run exclusively
// on impl->worker inside tools/server/server-context.cpp::update_slots().
// Neither the UI thread nor llamaDispatcher ever touches ctx_tgt directly.
// When elastic_active_ == false (default-off), all entry points return
// immediately with strictly zero synchronization or /proc/meminfo I/O.
namespace mobiinfer {

namespace {

int32_t read_proc_memavailable_mb() {
    FILE * f = std::fopen("/proc/meminfo", "r");
    if (!f) return -1;
    char line[128];
    int32_t avail_mb = -1;
    while (std::fgets(line, sizeof(line), f)) {
        long kb = 0;
        if (std::sscanf(line, "MemAvailable: %ld kB", &kb) == 1) {
            avail_mb = (int32_t) (kb / 1024);
            break;
        }
    }
    std::fclose(f);
    return avail_mb;
}

int64_t pressure_steady_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
}

} // namespace

PressureControllerState & pressure_controller() {
    static PressureControllerState instance;
    return instance;
}

void PressureControllerState::reset_poll_backoff() {
    shrink_backoff_until_ms_.store(0, std::memory_order_release);
    shrink_backoff_ms_.store(0, std::memory_order_release);
    shrink_backoff_pos_max_.store(-1, std::memory_order_release);
    grow_backoff_until_ms_.store(0, std::memory_order_release);
}

void PressureControllerState::set_cache_dir(const std::string & dir) {
    if (dir.empty()) return;
    std::lock_guard<std::mutex> lock(dirs_mtx_);
    cache_dir_ = dir;
}

std::string PressureControllerState::get_cache_dir() const {
    std::lock_guard<std::mutex> lock(dirs_mtx_);
    return cache_dir_;
}

void PressureControllerState::apply_kv_offload_dir(llama_context * ctx) const {
    if (!ctx) return;
    // Explicit LLAMA_KV_OFFLOAD_DIR env takes precedence over app cache dir.
    if (android_env_is_nonempty("LLAMA_KV_OFFLOAD_DIR")) {
        return;
    }
    const std::string dir = get_cache_dir();
    if (!dir.empty()) {
        llama_context_set_kv_offload_dir(ctx, dir.c_str());
    }
}

void PressureControllerState::set_files_dir(const std::string & dir) {
    if (dir.empty()) return;
    std::lock_guard<std::mutex> lock(dirs_mtx_);
    files_dir_ = dir;
}

void PressureControllerState::set_files_dir_if_unset(const std::string & dir) {
    if (dir.empty()) return;
    std::lock_guard<std::mutex> lock(dirs_mtx_);
    if (files_dir_.empty()) {
        files_dir_ = dir;
    }
}

std::string PressureControllerState::get_files_dir() const {
    std::lock_guard<std::mutex> lock(dirs_mtx_);
    return !files_dir_.empty() ? files_dir_ : std::string(kDefaultFallbackAppFilesDir);
}

std::string PressureControllerState::resolve_sysprompt_kvsnap_dir() const {
    std::string root = android_env_get_string("LLAMA_KVSNAP_DIR");
    if (!root.empty()) {
        return root;
    }
    const std::string cache = get_cache_dir();
    if (!cache.empty()) {
        return cache + "/kvsnap";
    }
    return {};
}

void PressureControllerState::set_elastic(bool active) {
    {
        std::lock_guard<std::mutex> lock(mtx_);
        elastic_active_.store(active, std::memory_order_release);
        last_poll_ms_.store(0, std::memory_order_release);
        if (!active) {
            progressive_boot_kick_.store(false, std::memory_order_release);
        }
        reset_poll_backoff();
        if (!active && !kv_paged_active_.load(std::memory_order_acquire)) {
            async_ms_ = 0;
            ++cancel_epoch_;
            sync_queue_.clear();
            sync_results_.clear();
            pending_.store(false, std::memory_order_release);
        }
    }
    cv_.notify_all();
}

void PressureControllerState::set_kv_streaming_pinned(bool pinned) {
    kv_streaming_pinned_.store(pinned, std::memory_order_release);
}

void PressureControllerState::set_kv_paged(bool active) {
    {
        std::lock_guard<std::mutex> lock(mtx_);
        kv_paged_active_.store(active, std::memory_order_release);
        if (!active && !elastic_active_.load(std::memory_order_acquire)) {
            async_ms_ = 0;
            ++cancel_epoch_;
            sync_queue_.clear();
            sync_results_.clear();
            pending_.store(false, std::memory_order_release);
        }
    }
    cv_.notify_all();
}

void PressureControllerState::set_co_resident(bool co_resident) {
    co_resident_.store(co_resident, std::memory_order_release);
    last_poll_ms_.store(0, std::memory_order_release);
    reset_poll_backoff();
}

void PressureControllerState::notify_async(int64_t requested_at_ms) {
    if (!elastic_active_.load(std::memory_order_acquire) || requested_at_ms <= 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(mtx_);
    if (requested_at_ms > async_ms_) {
        async_ms_ = requested_at_ms;
    }
    reset_poll_backoff();
    pending_.store(true, std::memory_order_release);
}

void PressureControllerState::cancel() {
    {
        std::lock_guard<std::mutex> lock(mtx_);
        async_ms_ = 0;
        ++cancel_epoch_;
        sync_queue_.clear();
        sync_results_.clear();
        pending_.store(false, std::memory_order_release);
    }
    cv_.notify_all();
}

void PressureControllerState::record_handled_ms(int64_t requested_at_ms) {
    if (requested_at_ms <= 0) return;
    int64_t prev = handled_ms_.load(std::memory_order_relaxed);
    while (requested_at_ms > prev &&
           !handled_ms_.compare_exchange_weak(prev, requested_at_ms,
                                              std::memory_order_release,
                                              std::memory_order_relaxed)) {
    }
}

uint64_t PressureControllerState::submit_sync(
        int32_t low_mb, int32_t high_mb,
        int32_t need_mb, int32_t cooldown_ms,
        int64_t requested_at_ms) {
    std::lock_guard<std::mutex> lock(mtx_);
    const uint64_t seq = ++sync_seq_;
    sync_queue_.push_back(PressureSyncRequest{
        seq, low_mb, high_mb, need_mb, cooldown_ms, requested_at_ms
    });
    pending_.store(true, std::memory_order_release);
    return seq;
}

bool PressureControllerState::wait_sync(
        uint64_t seq, int32_t timeout_ms,
        int64_t * out_delta_bytes,
        MoeWindowStats * out_stats,
        bool * out_busy) {
    if (out_busy) *out_busy = false;
    std::unique_lock<std::mutex> lock(mtx_);
    const uint64_t start_cancel_epoch = cancel_epoch_;
    const bool done = cv_.wait_for(
            lock, std::chrono::milliseconds(timeout_ms), [&] {
                return sync_results_.find(seq) != sync_results_.end() ||
                       cancel_epoch_ != start_cancel_epoch ||
                       (!elastic_active_.load(std::memory_order_acquire) &&
                        !kv_paged_active_.load(std::memory_order_acquire));
            });
    const auto it = sync_results_.find(seq);
    if (!done || it == sync_results_.end()) {
        // Drop any abandoned queued entry so a timed-out caller never leaves
        // stale work for a later unrelated wakeup.
        for (auto qit = sync_queue_.begin(); qit != sync_queue_.end(); ++qit) {
            if (qit->seq == seq) {
                sync_queue_.erase(qit);
                break;
            }
        }
        if (sync_queue_.empty() && async_ms_ <= 0) {
            pending_.store(false, std::memory_order_release);
        }
        return false;
    }
    if (out_delta_bytes) *out_delta_bytes = it->second.delta_bytes;
    if (out_stats) *out_stats = it->second.stats;
    if (out_busy) *out_busy = it->second.busy;
    sync_results_.erase(it);
    return true;
}

// Executed EXCLUSIVELY on server_context's sole owner thread (impl->worker).
int PressureControllerState::worker_step(llama_context * ctx, bool all_slots_idle) {
    const bool elastic_on = elastic_active_.load(std::memory_order_acquire);
    const bool kv_paged_on = kv_paged_active_.load(std::memory_order_acquire);
    if ((!elastic_on && !kv_paged_on) || !ctx) {
        return 0;
    }

    int handled_steps = 0;
    while (true) {
        bool is_sync = false;
        bool is_poll = false;
        bool is_bg_idle_kv_offload = false;
        uint64_t sync_seq = 0;
        const bool co_resident = co_resident_.load(std::memory_order_acquire);
        int32_t low = co_resident ? 750 : 350;
        int32_t high = co_resident ? 1350 : 480;
        int32_t need = co_resident ? 400 : 70;
        int32_t cooldown = 500;
        int32_t grow_thresh_mb = high + need;
        int64_t requested = 0;

        int32_t avail_mb = -1;
        int64_t poll_now_ms = 0;
        llama_pressure_stats pstats_pre{};
        int32_t kv_pos_max_pre = -1;

        if (!pending_.load(std::memory_order_acquire)) {
            if (handled_steps > 0) {
                break;
            }
            if (elastic_on &&
                progressive_boot_kick_.exchange(false, std::memory_order_acq_rel) &&
                llama_moe_progressive_boot_pending(ctx)) {
                const int64_t expanded = llama_moe_progressive_boot_step(ctx, /*max_chunks=*/0, /*max_ms=*/20);
                if (expanded > 0) {
                    return 1;
                }
            }
            if (!elastic_on) {
                return 0;
            }
            // Active throttled MemAvailable check (100 ms interval, ~40 us procfs read).
            // Never calls llama_synchronize(ctx) unless a watermark is actually crossed,
            // keeping steady-state decode overhead strictly near zero while still catching
            // foreground co-residency pressure even if Android never sends onTrimMemory(),
            // and regrowing automatically once RAM frees up.
            poll_now_ms = pressure_steady_ms();
            const int64_t last_ms = last_poll_ms_.load(std::memory_order_relaxed);
            if (last_ms > 0 && poll_now_ms - last_ms < 100) {
                return 0;
            }
            last_poll_ms_.store(poll_now_ms, std::memory_order_relaxed);

            avail_mb = read_proc_memavailable_mb();
            if (avail_mb < 0) {
                return 0;
            }
            grow_thresh_mb = resolve_pressure_watermarks(low, high, need, cooldown);

            if (avail_mb >= low) {
                shrink_backoff_until_ms_.store(0, std::memory_order_relaxed);
                shrink_backoff_ms_.store(0, std::memory_order_relaxed);
            }
            if (avail_mb < grow_thresh_mb) {
                grow_backoff_until_ms_.store(0, std::memory_order_relaxed);
            }

            const size_t mapped_bytes = llama_moe_chunk_paging_mapped_bytes(ctx);
            const size_t cur_bytes = mapped_bytes > 0 ? mapped_bytes : llama_moe_window_bytes(ctx);
            const size_t full_bytes = llama_moe_pressure_full_bytes(ctx);
            pstats_pre = llama_context_get_pressure_stats(ctx);
            const bool streaming_pinned = kv_streaming_pinned_.load(std::memory_order_acquire);
            const bool kv_offloaded = pstats_pre.kv_offloaded_bytes > 0 || pstats_pre.kv_offload_mode != LLAMA_KV_OFFLOAD_MODE_NONE;
            // Pinned streaming keeps the full KV offloaded. Its QSA cache can still
            // recover independently, including when the expert window is already full.
            const bool pinned = streaming_pinned && pstats_pre.kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_STREAMING;
            const int64_t headroom_kb = ((int64_t) avail_mb - grow_thresh_mb) * 1024;
            const bool kv_restorable = kv_offloaded && (!pinned || llama_context_can_restore_qsa_cache(ctx, headroom_kb));
            const bool want_shrink = (avail_mb < low) &&
                    (cur_bytes > 0 || (!kv_offloaded && pstats_pre.pressure_tier < LLAMA_PRESSURE_TIER_MOE_EXPERT_SHRINK));
            const bool want_grow = (avail_mb >= grow_thresh_mb) &&
                    (((full_bytes > 0) && (cur_bytes < full_bytes)) || kv_restorable);
            if (!want_shrink && !want_grow) {
                return 0;
            }
            if (llama_memory_t mem = llama_get_memory(ctx); mem && !llama_memory_is_evicted(mem)) {
                kv_pos_max_pre = llama_memory_seq_pos_max(mem, 0);
            }
            // Exponential backoff prevents 10 Hz DSP pipeline stalls when shrink or
            // grow has already reached its floor/cooldown and cannot make progress yet.
            if (want_shrink) {
                const int64_t until_ms = shrink_backoff_until_ms_.load(std::memory_order_relaxed);
                if (until_ms > 0 && poll_now_ms < until_ms) {
                    const int32_t prev_pos = shrink_backoff_pos_max_.load(std::memory_order_relaxed);
                    if (kv_pos_max_pre < 0 || prev_pos < 0 || kv_pos_max_pre - prev_pos < 256) {
                        return 0;
                    }
                    // KV grew significantly since backoff started — retry immediately.
                    shrink_backoff_until_ms_.store(0, std::memory_order_relaxed);
                    shrink_backoff_ms_.store(0, std::memory_order_relaxed);
                }
            } else if (want_grow) {
                const int64_t until_ms = grow_backoff_until_ms_.load(std::memory_order_relaxed);
                if (until_ms > 0 && poll_now_ms < until_ms) {
                    return 0;
                }
            }
            is_poll = true;
        } else {
            // Explicit event (onTrimMemory / onLowMemory / lifecycle sync) uses the
            // split-screen watermark when co-resident or solo 1000/2200 otherwise,
            // unless caller passed custom sync thresholds or explicit env overrides.
            low = co_resident ? 750 : 1000;
            high = co_resident ? 1350 : 2200;
            {
                std::lock_guard<std::mutex> lock(mtx_);
                if (sync_queue_.empty() && async_ms_ <= 0) {
                    pending_.store(false, std::memory_order_release);
                    break;
                }
                if (!sync_queue_.empty()) {
                    const PressureSyncRequest req = sync_queue_.front();
                    sync_queue_.pop_front();
                    is_sync = true;
                    sync_seq = req.seq;
                    low = req.low_mb;
                    high = req.high_mb;
                    need = req.need_mb;
                    cooldown = req.cooldown_ms;
                    requested = std::max(req.requested_at_ms, async_ms_);
                    async_ms_ = 0;
                } else {
                    requested = async_ms_;
                    async_ms_ = 0;
                }
                pending_.store(!sync_queue_.empty(), std::memory_order_release);
                reset_poll_backoff();
            }

            if (!is_sync && !elastic_on) {
                break;
            }

            is_bg_idle_kv_offload =
                    is_sync &&
                    low == kPressureBgIdleKvOffloadSentinel &&
                    high == kPressureBgIdleKvOffloadSentinel;

            if (!is_bg_idle_kv_offload) {
                grow_thresh_mb = resolve_pressure_watermarks(low, high, need, cooldown);
                avail_mb = read_proc_memavailable_mb();
            }
            pstats_pre = llama_context_get_pressure_stats(ctx);
        }

        apply_kv_offload_dir(ctx);

        int64_t delta = 0;
        size_t kv_freed_idle = 0;
        size_t kv_offloaded_bg = 0;
        bool sync_busy = false;
        if (is_bg_idle_kv_offload) {
            // Debounced UI_HIDDEN background idle KV offload:
            // Tier 1 lossless trim + Tier 2 IDLE_EVICT Flash offload ONLY.
            // Strictly leaves Tier 3 MoE expert slots untouched and must NEVER
            // evict KV while any server slot is active or still draining a cancel
            // (e.g. external Local API or Server-First traffic).
            if (!all_slots_idle) {
                sync_busy = true;
            } else if (pstats_pre.kv_offload_mode != LLAMA_KV_OFFLOAD_MODE_IDLE_EVICT) {
                if (llama_memory_t mem = llama_get_memory(ctx); mem && !llama_memory_is_evicted(mem)) {
                    llama_synchronize(ctx);
                    kv_freed_idle = llama_memory_trim(mem);
                    if (kv_freed_idle > 0) {
                        delta += (int64_t) kv_freed_idle;
                        LOGi("moe-pressure-worker: bg-idle trimmed paged KV cache, reclaimed %.2f MiB (%zu bytes)",
                             (double) kv_freed_idle / (1024.0 * 1024.0), kv_freed_idle);
                    }
                    if (llama_memory_seq_pos_max(mem, 0) >= 0) {
                        kv_offloaded_bg = llama_context_kv_flash_offload(ctx, /*idle_full_evict=*/true);
                        if (kv_offloaded_bg > 0) {
                            delta += (int64_t) kv_offloaded_bg;
                            LOGi("moe-pressure-worker: bg-idle offloaded KV to flash (IDLE_EVICT), reclaimed %.2f MiB (%zu bytes)",
                                 (double) kv_offloaded_bg / (1024.0 * 1024.0), kv_offloaded_bg);
                        }
                    }
                }
            }
        } else {
            if (elastic_on) {
                // Hint idle/background vs active inference to Tier 2 Flash KV offload:
                // only treat a sync pressure step as idle when EVERY server slot is
                // genuinely idle (not serving Local API / Server-First or draining cancel).
                llama_context_set_pressure_idle(ctx, is_sync && all_slots_idle);
                llama_synchronize(ctx);
                delta = llama_moe_pressure_step(ctx, low, high, need, cooldown);
                if (kv_streaming_pinned_.load(std::memory_order_acquire)) {
                    const llama_pressure_stats post_step = llama_context_get_pressure_stats(ctx);
                    if (post_step.kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_NONE) {
                        if (llama_memory_t mem = llama_get_memory(ctx); mem && !llama_memory_is_evicted(mem)) {
                            const size_t re_saved = llama_context_kv_flash_offload(ctx, /*idle_full_evict=*/false);
                            if (re_saved > 0) {
                                LOGi("moe-pressure-worker: re-engaged pinned streaming KV offload (%.2f MiB)",
                                     re_saved / (1024.0 * 1024.0));
                            }
                        }
                    }
                }
            }

            if (is_sync && all_slots_idle && (!elastic_on || avail_mb < 0 || avail_mb >= low)) {
                // Preserve lossless idle paged-KV trim when not already handled by
                // Tier 1 shrink inside llama_moe_pressure_step() (avail_mb < low).
                if (llama_memory_t mem = llama_get_memory(ctx); mem && !llama_memory_is_evicted(mem)) {
                    kv_freed_idle = llama_memory_trim(mem);
                    if (kv_freed_idle > 0) {
                        delta += (int64_t) kv_freed_idle;
                        LOGi("moe-pressure-worker: trimmed paged KV cache, reclaimed %.2f MiB (%zu bytes)",
                             (double) kv_freed_idle / (1024.0 * 1024.0), kv_freed_idle);
                    }
                }
            }
        }

        const llama_pressure_stats pstats = llama_context_get_pressure_stats(ctx);
        if (is_poll) {
            if (avail_mb >= 0 && avail_mb < low) {
                if (delta == 0 && pstats.pressure_tier <= pstats_pre.pressure_tier) {
                    const int32_t prev_b = shrink_backoff_ms_.load(std::memory_order_relaxed);
                    const int32_t next_b = prev_b <= 0 ? 2000 : std::min(5000, prev_b * 2);
                    shrink_backoff_ms_.store(next_b, std::memory_order_relaxed);
                    shrink_backoff_until_ms_.store(poll_now_ms + next_b, std::memory_order_relaxed);
                    shrink_backoff_pos_max_.store(kv_pos_max_pre, std::memory_order_relaxed);
                } else if (delta > 0 || pstats.pressure_tier > pstats_pre.pressure_tier) {
                    shrink_backoff_ms_.store(0, std::memory_order_relaxed);
                    shrink_backoff_until_ms_.store(0, std::memory_order_relaxed);
                }
            } else if (avail_mb >= grow_thresh_mb) {
                if (delta == 0) {
                    const int32_t wait_ms = std::max<int32_t>(500, std::min<int32_t>(2000, cooldown > 0 ? cooldown : 500));
                    grow_backoff_until_ms_.store(poll_now_ms + wait_ms, std::memory_order_relaxed);
                } else {
                    grow_backoff_until_ms_.store(0, std::memory_order_relaxed);
                }
            }
        }

        const MoeWindowStats stats = populate_moe_window_stats(ctx, pstats, kv_freed_idle, kv_offloaded_bg);

        if (!is_poll || delta != 0) {
            LOGi("moe-pressure-worker: mode=%s co_resident=%d requested_ms=%lld low=%d high=%d need=%d cooldown=%d "
                 "executed=%d busy=%d tier=%d kv_mode=%d delta=%lld kv_trim=%llu kv_offload=%llu moe_slots=%d/%d "
                 "window=%zu pool=%zu full=%zu generation=%llu step_us=%llu "
                 "streamer(io_us=%llu stall_us=%llu qsa_us=%llu read_bytes=%llu)",
                 is_bg_idle_kv_offload ? "bg_idle_kv" : (is_sync ? "sync" : (is_poll ? "poll" : "async")), co_resident ? 1 : 0,
                 (long long) requested, low, high, need, cooldown,
                 sync_busy ? 0 : 1, sync_busy ? 1 : 0,
                 stats.pressure_tier, stats.kv_offload_mode, (long long) delta,
                 (unsigned long long) stats.kv_trimmed_bytes,
                 (unsigned long long) stats.kv_offloaded_bytes,
                 stats.moe_slots_cur, stats.moe_slots_max,
                 stats.window_bytes, stats.pool_bytes, stats.full_bytes,
                 (unsigned long long) stats.generation,
                 (unsigned long long) stats.last_step_us,
                 (unsigned long long) stats.streamer_prefetch_io_us,
                 (unsigned long long) stats.streamer_acquire_stall_us,
                 (unsigned long long) stats.streamer_qsa_gather_us,
                 (unsigned long long) stats.streamer_bytes_read);
        }

        if (!is_bg_idle_kv_offload && !sync_busy && requested > 0) {
            record_handled_ms(requested);
        }
        if (is_sync) {
            {
                std::lock_guard<std::mutex> lock(mtx_);
                // Prune stale unclaimed results defensively if a waiter never collected them.
                if (sync_results_.size() >= 32) {
                    sync_results_.clear();
                }
                sync_results_[sync_seq] = PressureSyncResult{delta, stats, sync_busy};
            }
            cv_.notify_all();
        }
        ++handled_steps;
        if (is_poll) {
            break;
        }
    }
    return handled_steps > 0 ? 1 : 0;
}

} // namespace mobiinfer
