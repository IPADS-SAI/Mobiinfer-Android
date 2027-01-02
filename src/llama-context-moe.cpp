#include "llama-context.h"

#include "ggml.h"
#include "llama-arch.h"
#include "llama-impl.h"
#include "llama-kv-cache.h"
#include "llama-memory.h"
#include "llama-memory-hybrid.h"
#include "llama-model.h"
#include "llama-moe-slot.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <unistd.h>

void llama_context::set_moe_lookahead_prefetch_depth(int32_t depth) {
    if (!moe_slots) {
        return;
    }
    if (depth < 0) {
        depth = 0;
    }
    if (depth > 16) {
        depth = 16;
    }
    if (moe_slots->lookahead_prefetch_depth() == depth) {
        return;
    }
    synchronize();
    moe_slots->set_lookahead_prefetch_depth(depth);
    // prefetch on/off and depth change the decode graph (router x hidden + top-k).
    sched_need_reserve = true;
}

int32_t llama_context::get_moe_lookahead_prefetch_depth() const {
    return moe_slots ? moe_slots->lookahead_prefetch_depth() : 0;
}

void llama_context::park_moe_expert_memory() {
    if (!moe_slots) {
        return;
    }
    synchronize();
    shrink_elastic_compute("park_moe_expert_memory", /*restore_chunks=*/false, /*already_synced=*/true);
    moe_slots->park_expert_memory();
}

void llama_context::set_moe_prefill_final(bool value) {
    moe_prefill_final_explicit = true;
    if (!moe_slots) return;
    if (!value && moe_prefill_final) {
        synchronize();
        moe_slots->set_prefill_warm_enabled(false);
    }
    moe_prefill_final = value;
}

void llama_context::prewarm_moe_experts() {
    if (!moe_slots) {
        return;
    }
    synchronize();
    moe_slots->prewarm_experts();
}

bool llama_context::save_moe_hot_cache(bool force) {
    if (!moe_slots) {
        return false;
    }
    return moe_slots->save_hot_cache(force);
}

void llama_context::set_n_expert_used(int32_t n) {
    const int32_t n_max = (int32_t) model.hparams.n_expert_used;
    if (n < 0) {
        n = 0;
    }
    if (n > n_max) {
        LLAMA_LOG_WARN("%s: n_expert_used %d > hparams max %d; clamping\n", __func__, n, n_max);
        n = n_max;
    }
    if (cparams.n_expert_used == n) {
        return;
    }
    synchronize();
    cparams.n_expert_used = n;
    LLAMA_LOG_DEBUG("%s: n_expert_used = %d (hparams max %d)\n", __func__, n, n_max);
    sched_need_reserve = true;
}

int32_t llama_context::n_expert_used() const {
    if (cparams.n_expert_used > 0) {
        return cparams.n_expert_used;
    }
    return (int32_t) model.hparams.n_expert_used;
}

int32_t llama_context::moe_prefill_warm_rows() const {
    return moe_slots ? moe_slots->prefill_warm_rows() : 0;
}

int32_t llama_context::moe_window_width() const {
    return moe_slots ? moe_slots->decode_window() : 0;
}

uint64_t llama_context::moe_window_generation() const {
    return moe_slots ? moe_slots->window_generation() : 0;
}

int64_t llama_context::moe_total_unique() const {
    return moe_slots ? moe_slots->total_unique() : 0;
}

int64_t llama_context::moe_total_miss() const {
    return moe_slots ? moe_slots->total_miss() : 0;
}

int32_t llama_context::moe_window_max_rows() const {
    return (moe_slots && moe_slots->decode_window() > 0 && !moe_slots->full_resident_identity())
        ? moe_slots->window_max_rows()
        : 0;
}

bool llama_context::moe_get_io_telemetry(llama_moe_io_telemetry * out) const {
    if (!moe_slots || !out || moe_slots->full_resident_identity()) {
        return false;
    }
    const int32_t win_w = (int32_t) moe_slots->decode_window();
    out->total_unique      = moe_slots->total_unique();
    out->total_miss        = moe_slots->total_demand_miss();
    out->total_wait_ns     = moe_slots->total_wait_ns();
    out->total_pread_bytes = moe_slots->total_pread_bytes();
    out->window_width      = win_w;
    out->window_max_rows   = win_w > 0 ? (int32_t) moe_slots->window_max_rows() : 0;
    return true;
}

size_t llama_context::moe_pool_bytes() const {
    return moe_slots ? moe_slots->pool_bytes() : 0;
}

size_t llama_context::moe_pressure_full_bytes() const {
    return moe_slots ? moe_slots->pressure_full_bytes() : 0;
}

size_t llama_context::moe_window_bytes() const {
    return moe_slots ? moe_slots->decode_window_bytes() : 0;
}

bool llama_context::moe_resize_window(int32_t width) {
    if (!moe_slots) {
        return false;
    }
    if (!moe_step_ledger.empty()) {
        synchronize();
    }
    return moe_slots->resize_decode_window((int) width);
}

bool llama_context::moe_resize_window_layers(const int32_t * widths, int32_t n_widths) {
    if (!moe_slots || !widths || n_widths <= 0) {
        return false;
    }
    if (!moe_step_ledger.empty()) {
        synchronize();
    }
    return moe_slots->resize_decode_window_layers(
        std::vector<int32_t>(widths, widths + n_widths));
}

int32_t llama_context::moe_layer_cached_experts(int32_t layer) const {
    return moe_slots ? moe_slots->layer_cached_experts(layer) : -1;
}

size_t llama_context::moe_release_window_slabs(size_t target_bytes) {
    if (!moe_slots || moe_slots->decode_in_flight()) {
        return 0;
    }
    synchronize();
    return moe_slots->release_window_slabs(target_bytes);
}

size_t llama_context::moe_restore_window_slabs(size_t target_bytes) {
    if (!moe_slots || moe_slots->decode_in_flight()) {
        return 0;
    }
    synchronize();
    return moe_slots->restore_window_slabs(target_bytes);
}

namespace {
static int64_t kv_pressure_now_us() {
    // Dynamic per-step test-clock hook (mutated mid-lifetime by pressure-ladder tests).
    int64_t ms = 0;
    if (llama_context_runtime_config::try_read_test_now_ms(ms)) {
        return ms * 1000;
    }
    return (int64_t) std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
}

static long kv_pressure_read_avail_kb() {
    // Dynamic per-step test-meminfo hook (mutated mid-lifetime by pressure-ladder tests).
    int64_t kb_override = 0;
    if (llama_context_runtime_config::try_read_test_memavail_kb(kb_override)) {
        return (long) kb_override;
    }
    FILE * f = std::fopen("/proc/meminfo", "r");
    if (!f) {
        return -1;
    }
    char line[128];
    long avail_kb = -1;
    while (std::fgets(line, sizeof(line), f)) {
        long kb = 0;
        if (std::sscanf(line, "MemAvailable: %ld kB", &kb) == 1) {
            avail_kb = kb;
            break;
        }
    }
    std::fclose(f);
    return avail_kb;
}

static size_t kv_memory_live_bytes(const llama_memory_i * mem) {
    if (!mem) {
        return 0;
    }
    size_t total = 0;
    for (const auto & kv : mem->memory_breakdown()) {
        total += kv.second;
    }
    return total;
}

static std::atomic<uint64_t> g_kv_offload_file_seq{ 1 };
} // namespace

llama_kv_cache * llama_context::get_attn_kv_cache() const {
    if (!memory) {
        return nullptr;
    }
    if (auto * hyb = dynamic_cast<llama_memory_hybrid *>(memory.get())) {
        return hyb->get_mem_attn();
    }
    return dynamic_cast<llama_kv_cache *>(memory.get());
}

std::string llama_context::resolve_kv_offload_dir() const {
    {
        std::lock_guard<std::mutex> lk(pressure_stats_mu);
        if (!kv_pressure.offload_dir.empty()) {
            return kv_pressure.offload_dir;
        }
    }
    if (!runtime_cfg.kv_offload_dir.empty()) {
        return runtime_cfg.kv_offload_dir;
    }
    if (!runtime_cfg.tmpdir.empty()) {
        return runtime_cfg.tmpdir;
    }
    return "/tmp";
}

void llama_context::set_kv_offload_dir(const char * dir) {
    {
        std::lock_guard<std::mutex> lk(pressure_stats_mu);
        kv_pressure.offload_dir = (dir && *dir) ? std::string(dir) : std::string();
    }
    maybe_auto_enable_kv_streaming();
}

bool llama_context::should_auto_enable_kv_streaming() const {
    if (runtime_cfg.kv_streaming == 0) {
        return false;
    }
    if (runtime_cfg.kv_streaming == 1) {
        return true;
    }
    const bool arch_eligible = (model.arch == LLM_ARCH_QWEN4EXP) ||
            (model.arch == LLM_ARCH_QWEN35MOE) ||
            (model.arch == LLM_ARCH_QWEN35) ||
            runtime_cfg.kv_offload_all_arch;
    return arch_eligible && cparams.n_ctx > 131072u;
}

bool llama_context::maybe_auto_enable_kv_streaming() {
    if (!memory || memory->is_evicted() || !should_auto_enable_kv_streaming()) {
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(pressure_stats_mu);
        if (kv_pressure.mode != LLAMA_KV_OFFLOAD_MODE_NONE) {
            return false;
        }
    }
    llama_kv_cache * attn_kv = get_attn_kv_cache();
    if (!attn_kv || !attn_kv->can_enable_flash_streaming()) {
        return false;
    }
    const std::string dir = resolve_kv_offload_dir();
    if (dir.empty()) {
        return false;
    }
#if !defined(_WIN32)
    if (::access(dir.c_str(), W_OK) != 0) {
        // Defer quietly (e.g. Android before set_kv_offload_dir provides app cache dir).
        return false;
    }
#endif
    const size_t saved = kv_flash_offload(/*idle_full_evict=*/false);
    if (saved > 0) {
        LLAMA_LOG_INFO("%s: auto-activated Flash KV streaming for n_ctx=%u (saved=%.2f MiB, dir=%s)\n",
                __func__, cparams.n_ctx, saved / (1024.0 * 1024.0), dir.c_str());
        return true;
    }
    return false;
}

void llama_context::set_pressure_idle(bool idle) {
    std::lock_guard<std::mutex> lk(pressure_stats_mu);
    kv_pressure.pressure_idle = idle;
}

void llama_context::set_kv_restore_priority(bool prioritize_over_moe) {
    std::lock_guard<std::mutex> lk(pressure_stats_mu);
    kv_pressure.prioritize_kv_restore_over_moe = prioritize_over_moe;
}

bool llama_context::kv_restore_streaming_if_unpinned(bool already_synced) {
    (void) sync_live_kv_offload_state();
    llama_kv_offload_mode mode_cur = LLAMA_KV_OFFLOAD_MODE_NONE;
    {
        std::lock_guard<std::mutex> lk(pressure_stats_mu);
        mode_cur = kv_pressure.mode;
    }
    if (mode_cur != LLAMA_KV_OFFLOAD_MODE_STREAMING) {
        return true;
    }
    if (should_auto_enable_kv_streaming()) {
        return true;
    }
    const bool restored = kv_flash_restore(already_synced);
    if (restored) {
        std::lock_guard<std::mutex> lk(pressure_stats_mu);
        kv_pressure.kv_restore_high_since_us = 0;
    }
    return restored;
}

void llama_context::set_moe_pressure_test_delegate(moe_pressure_test_delegate delegate) {
    std::lock_guard<std::mutex> lk(pressure_stats_mu);
    kv_pressure.moe_test_delegate = std::move(delegate);
}

size_t llama_context::sync_live_kv_offload_state() {
    llama_kv_offload_mode mode_cur = LLAMA_KV_OFFLOAD_MODE_NONE;
    size_t stored_bytes = 0;
    {
        std::lock_guard<std::mutex> lk(pressure_stats_mu);
        mode_cur     = kv_pressure.mode;
        stored_bytes = kv_pressure.offloaded_bytes;
    }
    if (mode_cur == LLAMA_KV_OFFLOAD_MODE_STREAMING) {
        const llama_kv_cache * attn_kv = get_attn_kv_cache();
        if (!attn_kv || !attn_kv->is_flash_streaming()) {
            std::lock_guard<std::mutex> lk(pressure_stats_mu);
            kv_pressure.mode            = LLAMA_KV_OFFLOAD_MODE_NONE;
            kv_pressure.offloaded_bytes = 0;
            if (kv_pressure.last_tier == LLAMA_PRESSURE_TIER_KV_FLASH_OFFLOAD) {
                kv_pressure.last_tier = LLAMA_PRESSURE_TIER_NONE;
            }
            return 0;
        }
        const size_t live_saved = attn_kv->flash_streaming_saved_bytes();
        std::lock_guard<std::mutex> lk(pressure_stats_mu);
        kv_pressure.offloaded_bytes = live_saved;
        return live_saved;
    }
    if (mode_cur == LLAMA_KV_OFFLOAD_MODE_IDLE_EVICT) {
        if (memory && !memory->is_evicted()) {
            std::string stale_path;
            {
                std::lock_guard<std::mutex> lk(pressure_stats_mu);
                stale_path                  = std::move(kv_pressure.idle_file_path);
                kv_pressure.idle_file_path.clear();
                kv_pressure.mode            = LLAMA_KV_OFFLOAD_MODE_NONE;
                kv_pressure.offloaded_bytes = 0;
                if (kv_pressure.last_tier == LLAMA_PRESSURE_TIER_KV_FLASH_OFFLOAD) {
                    kv_pressure.last_tier = LLAMA_PRESSURE_TIER_NONE;
                }
            }
            if (!stale_path.empty()) {
                std::remove(stale_path.c_str());
            }
            return 0;
        }
        return stored_bytes;
    }
    return 0;
}

bool llama_context::is_tier3_moe_shrunk() const {
    if (moe_slots) {
        return moe_slots->pressure_shrunk();
    }
    std::function<bool()> fn;
    {
        std::lock_guard<std::mutex> lk(pressure_stats_mu);
        fn = kv_pressure.moe_test_delegate.is_shrunk;
    }
    if (fn) {
        return fn();
    }
    return false;
}

int64_t llama_context::run_tier3_moe_step(int32_t low_mb, int32_t high_mb, int32_t need_mb, int32_t cooldown_ms) {
    if (moe_slots) {
        return moe_slots->pressure_step(low_mb, high_mb, need_mb, cooldown_ms);
    }
    std::function<int64_t(int32_t, int32_t, int32_t, int32_t)> fn;
    {
        std::lock_guard<std::mutex> lk(pressure_stats_mu);
        fn = kv_pressure.moe_test_delegate.step;
    }
    if (fn) {
        return fn(low_mb, high_mb, need_mb, cooldown_ms);
    }
    return 0;
}

bool llama_context::ensure_kv_resident_from_idle_offload() {
    llama_kv_offload_mode mode_cur = LLAMA_KV_OFFLOAD_MODE_NONE;
    uint64_t saved_clear_gen = 0;
    {
        std::lock_guard<std::mutex> lk(pressure_stats_mu);
        mode_cur        = kv_pressure.mode;
        saved_clear_gen = kv_pressure.offload_clear_gen;
    }
    if (mode_cur != LLAMA_KV_OFFLOAD_MODE_IDLE_EVICT) {
        return true;
    }
    if (memory && (!memory->is_evicted() || memory->clear_generation() != saved_clear_gen)) {
        // User cleared or externally reloaded memory while idle-evicted: discard the stale Flash snapshot.
        std::string stale_path;
        {
            std::lock_guard<std::mutex> lk(pressure_stats_mu);
            stale_path                  = std::move(kv_pressure.idle_file_path);
            kv_pressure.idle_file_path.clear();
            kv_pressure.mode            = LLAMA_KV_OFFLOAD_MODE_NONE;
            kv_pressure.offloaded_bytes = 0;
            if (kv_pressure.last_tier == LLAMA_PRESSURE_TIER_KV_FLASH_OFFLOAD) {
                kv_pressure.last_tier = LLAMA_PRESSURE_TIER_NONE;
            }
        }
        if (!stale_path.empty()) {
            std::remove(stale_path.c_str());
        }
        return true;
    }
    return kv_flash_restore();
}

size_t llama_context::kv_flash_offload(bool idle_full_evict, bool already_synced) {
    if (!memory) {
        return 0;
    }
    if (!already_synced) {
        sync_backends_no_perf();
    }
    (void) sync_live_kv_offload_state();

    const std::string dir = resolve_kv_offload_dir();
    const uint64_t seq    = g_kv_offload_file_seq.fetch_add(1, std::memory_order_relaxed);
    const std::string sep = (!dir.empty() && dir.back() == '/') ? "" : "/";

    llama_kv_offload_mode cur_mode = LLAMA_KV_OFFLOAD_MODE_NONE;
    {
        std::lock_guard<std::mutex> lk(pressure_stats_mu);
        cur_mode = kv_pressure.mode;
    }

    const size_t shared_before = moe_slots && runtime_cfg.unified_window_mib ? moe_slots->shared_kv_bytes() : 0;
    auto physical_saved = [&](size_t logical) {
        if (!shared_before) return logical;
        const size_t remaining = moe_slots->shared_kv_bytes();
        const size_t detached = shared_before - std::min(shared_before, remaining);
        const size_t released = moe_slots->release_unused_frames();
        return logical + released - std::min(logical + released, detached);
    };
    if (idle_full_evict) {
        if (cur_mode == LLAMA_KV_OFFLOAD_MODE_IDLE_EVICT || memory->is_evicted()) {
            return 0;
        }
        llama_kv_cache * attn_kv = get_attn_kv_cache();
        const auto usage = attn_kv ? attn_kv->flash_streaming_usage() : llama_kv_cache::stream_usage{};
        const size_t backend_before = kv_memory_live_bytes(memory.get());
        // Idle frees the current streaming footprint. The equivalent resident
        // state excludes temporary host buffers, even when net savings hit zero.
        const size_t live_before = backend_before + usage.host;
        const size_t total_offloaded = backend_before + usage.backend_saved;
        const size_t window_kv = runtime_cfg.unified_window_mib && moe_slots ? moe_slots->resident_window_kv_bytes() : 0;
        if (live_before == 0) {
            return 0;
        }
        const std::string path = dir + sep + "llama_kv_idle_" + std::to_string((long long) getpid()) +
                "_" + std::to_string((unsigned long long) seq) + ".bin";
        const bool compact_recr = runtime_cfg.kv_offload_idle_compact;
        const llama_state_seq_flags flags =
                LLAMA_STATE_SEQ_FLAGS_RELEASE_BUFFERS |
                (compact_recr ? LLAMA_STATE_SEQ_FLAGS_COMPACT_RECURRENT : 0u);
        size_t written = 0;
        try {
            written = state_seq_save_file(/*seq_id=*/ -1, path.c_str(), nullptr, 0, flags,
                    /*prealloc_bytes=*/ 0, /*atomic_rename=*/ true, /*already_synced=*/ true);
        } catch (const std::exception & e) {
            LLAMA_LOG_WARN("%s: Tier 2 idle Flash KV offload failed at '%s': %s\n",
                    __func__, path.c_str(), e.what());
            std::remove(path.c_str());
            return 0;
        }
        if (written == 0 || !memory->is_evicted()) {
            std::remove(path.c_str());
            return 0;
        }
        std::string old_idle_path;
        {
            std::lock_guard<std::mutex> lk(pressure_stats_mu);
            if (!kv_pressure.idle_file_path.empty() && kv_pressure.idle_file_path != path) {
                old_idle_path = std::move(kv_pressure.idle_file_path);
            }
            kv_pressure.idle_file_path    = path;
            kv_pressure.mode              = LLAMA_KV_OFFLOAD_MODE_IDLE_EVICT;
            kv_pressure.offloaded_bytes   = total_offloaded;
            kv_pressure.idle_window_kv_bytes = window_kv;
            kv_pressure.offload_clear_gen = memory->clear_generation();
        }
        if (!old_idle_path.empty()) {
            std::remove(old_idle_path.c_str());
        }
        graph_cache_invalidate();
        last_layout_epoch = current_layout_epoch();
        LLAMA_LOG_INFO("%s: Tier 2 idle Flash KV offload succeeded (freed=%.2f MiB, total_offloaded=%.2f MiB, "
                       "file=%.2f MiB, compact=%d, path=%s)\n",
                       __func__, live_before / (1024.0 * 1024.0),
                       total_offloaded / (1024.0 * 1024.0),
                       written / (1024.0 * 1024.0), compact_recr ? 1 : 0, path.c_str());
        return physical_saved(live_before);
    }

    // Active inference mode: activate 2-slot double-buffered Flash KV streamer on Full-Attn KV cache
    if (cur_mode != LLAMA_KV_OFFLOAD_MODE_NONE || memory->is_evicted()) {
        return 0;
    }
    llama_kv_cache * attn_kv = get_attn_kv_cache();
    if (!attn_kv || !attn_kv->can_enable_flash_streaming()) {
        return 0;
    }
    const std::string path = dir + sep + "llama_kv_stream_" + std::to_string((long long) getpid()) +
            "_" + std::to_string((unsigned long long) seq) + ".bin";
    const size_t saved = attn_kv->enable_flash_streaming(path);
    if (saved == 0) {
        return 0;
    }
    {
        std::lock_guard<std::mutex> lk(pressure_stats_mu);
        kv_pressure.mode            = LLAMA_KV_OFFLOAD_MODE_STREAMING;
        kv_pressure.offloaded_bytes = saved;
    }
    graph_cache_invalidate();
    last_layout_epoch = current_layout_epoch();
    return physical_saved(saved);
}

bool llama_context::kv_flash_restore(bool already_synced) {
    (void) sync_live_kv_offload_state();
    llama_kv_offload_mode cur_mode = LLAMA_KV_OFFLOAD_MODE_NONE;
    std::string idle_path;
    size_t idle_window_kv = 0;
    {
        std::lock_guard<std::mutex> lk(pressure_stats_mu);
        cur_mode  = kv_pressure.mode;
        idle_path = kv_pressure.idle_file_path;
        idle_window_kv = kv_pressure.idle_window_kv_bytes;
    }
    if (cur_mode == LLAMA_KV_OFFLOAD_MODE_NONE) {
        return true;
    }
    if (!memory) {
        return false;
    }
    if (!already_synced) {
        sync_backends_no_perf();
    }

    if (cur_mode == LLAMA_KV_OFFLOAD_MODE_STREAMING) {
        llama_kv_cache * attn_kv = get_attn_kv_cache();
        if (!attn_kv) {
            return false;
        }
        if (runtime_cfg.unified_window_mib &&
            (!attn_kv->full_kv_fits_unified_window() ||
             (moe_slots && !moe_slots->admit_window_restore(moe_slots->resident_window_kv_bytes())))) return false;
        if (!attn_kv->disable_flash_streaming()) {
            return false;
        }
        {
            std::lock_guard<std::mutex> lk(pressure_stats_mu);
            kv_pressure.mode            = LLAMA_KV_OFFLOAD_MODE_NONE;
            kv_pressure.offloaded_bytes = 0;
            if (kv_pressure.last_tier == LLAMA_PRESSURE_TIER_KV_FLASH_OFFLOAD) {
                kv_pressure.last_tier = LLAMA_PRESSURE_TIER_NONE;
            }
        }
        graph_cache_invalidate();
        last_layout_epoch = current_layout_epoch();
        return true;
    }

    if (cur_mode == LLAMA_KV_OFFLOAD_MODE_IDLE_EVICT) {
        if (idle_path.empty()) {
            return false;
        }
        // A denied restore must leave the on-disk snapshot available to retry.
        if (runtime_cfg.unified_window_mib && moe_slots && !moe_slots->admit_window_restore(idle_window_kv)) return false;
        const auto t0 = std::chrono::steady_clock::now();
        size_t n_tok_dummy = 0;
        size_t n_read = 0;
        bool load_failed = false;
        try {
            n_read = state_seq_load_file(/*seq_id=*/ -1, idle_path.c_str(),
                    nullptr, 0, &n_tok_dummy, /*flags=*/ 0, /*already_synced=*/ true);
        } catch (const std::exception & e) {
            LLAMA_LOG_ERROR("%s: failed to reload idle Flash KV state from '%s': %s\n",
                    __func__, idle_path.c_str(), e.what());
            load_failed = true;
        }
        if (load_failed || n_read == 0 || memory->is_evicted()) {
            if (!load_failed) {
                LLAMA_LOG_ERROR("%s: reload of idle Flash KV state returned 0 bytes from '%s'\n",
                        __func__, idle_path.c_str());
            }
            if (!memory->is_evicted()) {
                // Buffers were reallocated before mid-read failure (e.g. truncated/corrupt file).
                // Wipe any partially populated KV/RS cells so callers never observe half-corrupt state.
                memory->clear(false);
                graph_cache_invalidate();
                last_layout_epoch = current_layout_epoch();
                std::remove(idle_path.c_str());
                {
                    std::lock_guard<std::mutex> lk(pressure_stats_mu);
                    kv_pressure.idle_file_path.clear();
                    kv_pressure.mode            = LLAMA_KV_OFFLOAD_MODE_NONE;
                    kv_pressure.offloaded_bytes = 0;
                    if (kv_pressure.last_tier == LLAMA_PRESSURE_TIER_KV_FLASH_OFFLOAD) {
                        kv_pressure.last_tier = LLAMA_PRESSURE_TIER_NONE;
                    }
                }
            }
            return false;
        }
        const double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
        LLAMA_LOG_INFO("%s: restored idle Flash KV state (file=%.2f MiB, ram=%.2f MiB, elapsed=%.2f ms)\n",
                __func__, n_read / (1024.0 * 1024.0),
                kv_memory_live_bytes(memory.get()) / (1024.0 * 1024.0), ms);
        std::remove(idle_path.c_str());
        {
            std::lock_guard<std::mutex> lk(pressure_stats_mu);
            kv_pressure.idle_file_path.clear();
            kv_pressure.mode            = LLAMA_KV_OFFLOAD_MODE_NONE;
            kv_pressure.offloaded_bytes = 0;
            if (kv_pressure.last_tier == LLAMA_PRESSURE_TIER_KV_FLASH_OFFLOAD) {
                kv_pressure.last_tier = LLAMA_PRESSURE_TIER_NONE;
            }
        }
        graph_cache_invalidate();
        last_layout_epoch = current_layout_epoch();
        return true;
    }

    return true;
}

bool llama_context::can_restore_qsa_cache(int64_t headroom_kb) const {
    if (headroom_kb <= 0) {
        return false;
    }
    const auto * kv = get_attn_kv_cache();
    const size_t bytes = kv ? kv->flash_streaming_qsa_cache_restore_bytes() : 0;
    return bytes > 0 && (uint64_t) headroom_kb >= (bytes - 1) / 1024 + 1;
}

llama_pressure_stats llama_context::get_pressure_stats() const {
    llama_pressure_stats st{};
    llama_kv_offload_mode mode_snap = LLAMA_KV_OFFLOAD_MODE_NONE;
    std::function<std::pair<int32_t, int32_t>()> slots_fn;
    {
        std::lock_guard<std::mutex> lk(pressure_stats_mu);
        mode_snap                  = kv_pressure.mode;
        st.pressure_tier           = kv_pressure.last_tier;
        st.kv_offload_mode         = (int32_t) mode_snap;
        st.kv_trimmed_bytes        = kv_pressure.kv_trimmed_total;
        st.kv_offloaded_bytes      = kv_pressure.offloaded_bytes;
        st.last_kv_trimmed_bytes   = kv_pressure.last_kv_trimmed;
        st.last_kv_offloaded_bytes = kv_pressure.last_kv_offloaded;
        st.last_moe_freed_bytes    = kv_pressure.last_moe_freed;
        st.last_step_us            = kv_pressure.last_step_us;
        slots_fn                   = kv_pressure.moe_test_delegate.slots;
    }

    if (moe_slots) {
        const int32_t max_w = moe_slots->decode_window();
        const size_t full   = moe_slots->pressure_full_bytes();
        const size_t mapped = moe_slots->chunk_paging_mapped_bytes();
        const size_t cur    = mapped > 0 ? mapped : moe_slots->decode_window_bytes();
        st.moe_window_slots_max = max_w;
        if (full > 0 && max_w > 0) {
            st.moe_window_slots_cur = (int32_t) std::llround((double) max_w * (double) std::min(cur, full) / (double) full);
        } else {
            st.moe_window_slots_cur = max_w;
        }
    } else if (slots_fn) {
        const auto p = slots_fn();
        st.moe_window_slots_cur = p.first;
        st.moe_window_slots_max = p.second;
    }

    const llama_kv_cache * attn_kv = get_attn_kv_cache();
    if (attn_kv) {
        llama_kv_cache::stream_usage usage;
        const auto sst = attn_kv->flash_streaming_stats(
                mode_snap == LLAMA_KV_OFFLOAD_MODE_STREAMING ? &usage : nullptr);
        if (mode_snap == LLAMA_KV_OFFLOAD_MODE_STREAMING) {
            if (attn_kv->is_flash_streaming()) {
                st.kv_offloaded_bytes = usage.saved();
            } else {
                st.kv_offload_mode    = LLAMA_KV_OFFLOAD_MODE_NONE;
                st.kv_offloaded_bytes = 0;
                if (st.pressure_tier == LLAMA_PRESSURE_TIER_KV_FLASH_OFFLOAD) {
                    st.pressure_tier = LLAMA_PRESSURE_TIER_NONE;
                }
            }
        }
        st.streamer_prefetch_io_us    = sst.prefetch_io_us;
        st.streamer_acquire_stall_us  = sst.acquire_stall_us;
        st.streamer_qsa_gather_us     = sst.qsa_gather_us;
        st.streamer_bytes_read        = sst.prefetch_bytes + sst.qsa_gather_bytes;
        st.streamer_prefetch_reqs     = sst.prefetch_reqs;
        st.streamer_qsa_gather_calls  = sst.qsa_gather_calls;
    } else if (mode_snap == LLAMA_KV_OFFLOAD_MODE_STREAMING) {
        st.kv_offload_mode    = LLAMA_KV_OFFLOAD_MODE_NONE;
        st.kv_offloaded_bytes = 0;
    }
    return st;
}

int64_t llama_context::moe_pressure_step(int32_t low_mb, int32_t high_mb, int32_t need_mb, int32_t cooldown_ms) {
    if (low_mb <= 0 || high_mb <= low_mb) {
        return 0;
    }
    if (moe_slots && moe_slots->decode_in_flight()) {
        return 0;
    }
    bool has_test_step = false;
    {
        std::lock_guard<std::mutex> lk(pressure_stats_mu);
        has_test_step = (bool) kv_pressure.moe_test_delegate.step;
    }
    const bool has_tier3 = (moe_slots != nullptr) || has_test_step;
    if (!has_tier3 && !memory) {
        return 0;
    }

    const auto wall_t0 = std::chrono::steady_clock::now();
    const bool kv_first = runtime_cfg.kv_first_pressure;
    if (!kv_first) {
        if (!has_tier3) {
            return 0;
        }
        synchronize();
        if (elastic_compute_grown) {
            shrink_elastic_compute("pressure_step", /*restore_chunks=*/false, /*already_synced=*/true);
        }
        const int64_t rc = run_tier3_moe_step(low_mb, high_mb, need_mb, cooldown_ms);
        const bool shrunk_now = is_tier3_moe_shrunk();
        {
            std::lock_guard<std::mutex> lk(pressure_stats_mu);
            kv_pressure.last_kv_trimmed   = 0;
            kv_pressure.last_kv_offloaded = 0;
            kv_pressure.last_moe_freed    = rc > 0 ? (uint64_t) rc : 0;
            kv_pressure.last_tier         = rc > 0 ? LLAMA_PRESSURE_TIER_MOE_EXPERT_SHRINK :
                                            (shrunk_now ? LLAMA_PRESSURE_TIER_MOE_EXPERT_SHRINK : LLAMA_PRESSURE_TIER_NONE);
            kv_pressure.last_step_us      = (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - wall_t0).count();
        }
        return rc;
    }

    const long avail_kb = kv_pressure_read_avail_kb();
    if (avail_kb < 0) {
        return 0;
    }
    const int64_t now_us   = kv_pressure_now_us();
    const int64_t avail_mb = avail_kb / 1024;
    const int64_t restore_high_mb = (int64_t) high_mb + std::max(0, need_mb);

    // Refresh live streaming/evicted state before making tier decisions.
    const size_t live_offloaded = sync_live_kv_offload_state();

    {
        std::lock_guard<std::mutex> lk(pressure_stats_mu);
        kv_pressure.last_kv_trimmed   = 0;
        kv_pressure.last_kv_offloaded = 0;
        kv_pressure.last_moe_freed    = 0;
    }

    auto finish = [&](int64_t delta) -> int64_t {
        {
            std::lock_guard<std::mutex> lk(pressure_stats_mu);
            kv_pressure.last_step_us = (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - wall_t0).count();
        }
        if (delta != 0) {
            const auto st = get_pressure_stats();
            LLAMA_LOG_INFO("pressure-ladder: avail=%lldMB low=%d high=%d need=%d tier=%d mode=%d "
                           "delta=%lld kv_trim=%zu kv_offload=%zu moe_freed=%zu moe_slots=%d/%d "
                           "step_ms=%.2f streamer(io_us=%llu stall_us=%llu qsa_us=%llu read_bytes=%llu)\n",
                           (long long) avail_mb, low_mb, high_mb, need_mb,
                           st.pressure_tier, st.kv_offload_mode, (long long) delta,
                           (size_t) st.last_kv_trimmed_bytes, (size_t) st.kv_offloaded_bytes,
                           (size_t) st.last_moe_freed_bytes,
                           st.moe_window_slots_cur, st.moe_window_slots_max,
                           st.last_step_us / 1000.0,
                           (unsigned long long) st.streamer_prefetch_io_us,
                           (unsigned long long) st.streamer_acquire_stall_us,
                           (unsigned long long) st.streamer_qsa_gather_us,
                           (unsigned long long) st.streamer_bytes_read);
        }
        return delta;
    };

    auto reset_kv_restore_timer = [&]() {
        std::lock_guard<std::mutex> lk(pressure_stats_mu);
        kv_pressure.kv_restore_high_since_us = 0;
    };

    // ------------------------------------------------------------------
    // SHRINK PATH (avail_mb < low_mb): Strict Tier 1 -> Tier 2 -> Tier 3
    // ------------------------------------------------------------------
    if (avail_mb < low_mb) {
        reset_kv_restore_timer();
        synchronize();

        const size_t deficit_bytes = (size_t) ((int64_t) low_mb * 1024 - avail_kb) * 1024ULL;

        // Tier 1: Lossless zero-slowdown reclaim (elastic compute buffer + unused paged KV pages)
        size_t tier1_compute_freed = 0;
        if (elastic_compute_grown) {
            tier1_compute_freed = shrink_elastic_compute("pressure_step_tier1", /*restore_chunks=*/false, /*already_synced=*/true);
        }
        size_t tier1_kv_freed = 0;
        if (memory && !memory->is_evicted()) {
            tier1_kv_freed = memory->trim();
            if (moe_slots && runtime_cfg.unified_window_mib) {
                tier1_kv_freed += moe_slots->release_unused_frames();
            }
        }
        const size_t tier1_freed = tier1_compute_freed + tier1_kv_freed;
        if (tier1_freed > 0) {
            std::lock_guard<std::mutex> lk(pressure_stats_mu);
            kv_pressure.kv_trimmed_total += tier1_kv_freed;
            kv_pressure.last_kv_trimmed   = tier1_kv_freed;
            kv_pressure.last_tier         = LLAMA_PRESSURE_TIER_KV_TRIM;
        }
        if (tier1_freed > 0 && tier1_freed >= deficit_bytes) {
            // Tier 1 completely satisfied memory deficit: 0% decode slowdown, MoE slots untouched!
            return finish((int64_t) tier1_freed);
        }

        // Tier 2B (pre-Tier 3): If active Flash KV streaming is already enabled and pressure escalates
        // further, immediately release the QSA hot-block RAM LRU cache back to 0 bytes before
        // shrinking MoE expert slots (skipped only when we are about to perform full IDLE_EVICT).
        size_t tier2_qsa_cache_freed = 0;
        if (llama_kv_cache * attn_kv = get_attn_kv_cache(); attn_kv && attn_kv->is_flash_streaming()) {
            bool want_idle_now = false;
            {
                std::lock_guard<std::mutex> lk(pressure_stats_mu);
                want_idle_now = kv_pressure.pressure_idle;
            }
            if (runtime_cfg.kv_offload_force_mode == llama_kv_offload_force_mode::idle) {
                want_idle_now = true;
            } else if (runtime_cfg.kv_offload_force_mode == llama_kv_offload_force_mode::streaming) {
                want_idle_now = false;
            }
            if (!want_idle_now) {
                tier2_qsa_cache_freed = attn_kv->release_flash_qsa_cache();
                if (tier2_qsa_cache_freed > 0) {
                    std::lock_guard<std::mutex> lk(pressure_stats_mu);
                    kv_pressure.kv_trimmed_total += tier2_qsa_cache_freed;
                    kv_pressure.last_kv_trimmed  += tier2_qsa_cache_freed;
                    kv_pressure.last_tier         = LLAMA_PRESSURE_TIER_KV_FLASH_OFFLOAD;
                }
                if (tier1_freed + tier2_qsa_cache_freed >= deficit_bytes) {
                    return finish((int64_t) (tier1_freed + tier2_qsa_cache_freed));
                }
            }
        }

        // Tier 2: Hybrid GDN (Qwen4 / Qwen3.5) Flash KV priority offload.
        // Default order: Tier 2 BEFORE Tier 3 MoE expert slot shrink.
        // Exception: when prioritize_kv_restore_over_moe is set (speculative draft
        // model such as DSpine2 is active and disabled under flash-streaming) and we
        // are NOT doing IDLE_EVICT, shrink MoE expert chunks FIRST (~55 MiB/chunk at
        // <2% decode cost) and only fall back to active STREAMING (~77% decode drop)
        // once MoE can no longer free RAM.
        bool prioritize_kv_over_moe = false;
        bool want_idle_evict = false;
        llama_kv_offload_mode mode_cur = LLAMA_KV_OFFLOAD_MODE_NONE;
        {
            std::lock_guard<std::mutex> lk(pressure_stats_mu);
            prioritize_kv_over_moe = kv_pressure.prioritize_kv_restore_over_moe;
            want_idle_evict        = kv_pressure.pressure_idle;
            mode_cur               = kv_pressure.mode;
        }
        if (runtime_cfg.kv_offload_force_mode == llama_kv_offload_force_mode::idle) {
            want_idle_evict = true;
        } else if (runtime_cfg.kv_offload_force_mode == llama_kv_offload_force_mode::streaming) {
            want_idle_evict = false;
        }

        bool tier3_already_tried = false;
        if (prioritize_kv_over_moe && has_tier3 && !want_idle_evict &&
            mode_cur == LLAMA_KV_OFFLOAD_MODE_NONE) {
            tier3_already_tried = true;
            const int64_t moe_rc = run_tier3_moe_step(low_mb, high_mb, need_mb, cooldown_ms);
            if (moe_rc > 0) {
                {
                    std::lock_guard<std::mutex> lk(pressure_stats_mu);
                    kv_pressure.last_moe_freed = (uint64_t) moe_rc;
                    kv_pressure.last_tier      = LLAMA_PRESSURE_TIER_MOE_EXPERT_SHRINK;
                }
                return finish((int64_t) (tier1_freed + tier2_qsa_cache_freed) + moe_rc);
            }
        }

        const bool arch_eligible = (model.arch == LLM_ARCH_QWEN4EXP) ||
                (model.arch == LLM_ARCH_QWEN35MOE) ||
                (model.arch == LLM_ARCH_QWEN35) ||
                runtime_cfg.kv_offload_all_arch;
        if (arch_eligible && memory && !memory->is_evicted()) {
            const bool can_try_tier2 = want_idle_evict
                ? (mode_cur != LLAMA_KV_OFFLOAD_MODE_IDLE_EVICT)
                : (mode_cur == LLAMA_KV_OFFLOAD_MODE_NONE);

            if (can_try_tier2) {
                const size_t   min_bytes  = runtime_cfg.kv_offload_min_bytes;
                const uint32_t min_tokens = runtime_cfg.kv_offload_min_tokens;

                llama_kv_cache * attn_kv = get_attn_kv_cache();
                const uint32_t n_kv_live = attn_kv ? attn_kv->get_used_cells_max_p1() : 0;
                const size_t reclaimable = want_idle_evict
                    ? (kv_memory_live_bytes(memory.get()) + (attn_kv ? attn_kv->flash_streaming_host_bytes() : 0))
                    : (attn_kv ? attn_kv->estimate_flash_streaming_savings() : 0);

                const bool meets_threshold = reclaimable > 0 &&
                        (reclaimable >= min_bytes || n_kv_live >= min_tokens);

                if (meets_threshold) {
                    const size_t tier2_freed = kv_flash_offload(want_idle_evict, /*already_synced=*/true);
                    if (tier2_freed > 0) {
                        {
                            std::lock_guard<std::mutex> lk(pressure_stats_mu);
                            kv_pressure.last_kv_offloaded = tier2_freed;
                            kv_pressure.last_tier         = LLAMA_PRESSURE_TIER_KV_FLASH_OFFLOAD;
                        }
                        // Return before Tier 3 so MoE expert slots remain 100% protected!
                        return finish((int64_t) (tier1_freed + tier2_qsa_cache_freed + tier2_freed));
                    }
                    LLAMA_LOG_WARN("%s: Tier 2 Flash KV offload (%s) unavailable/failed; falling back to Tier 3 MoE shrink\n",
                            __func__, want_idle_evict ? "idle" : "streaming");
                }
            }
        }

        // If still streaming (e.g. IDLE_EVICT failed or below threshold), ensure QSA hot-block RAM
        // cache is released to 0 bytes before Tier 3 shrinks MoE expert slots.
        if (llama_kv_cache * attn_kv = get_attn_kv_cache(); attn_kv && attn_kv->is_flash_streaming()) {
            const size_t extra_qsa_freed = attn_kv->release_flash_qsa_cache();
            if (extra_qsa_freed > 0) {
                tier2_qsa_cache_freed += extra_qsa_freed;
                std::lock_guard<std::mutex> lk(pressure_stats_mu);
                kv_pressure.kv_trimmed_total += extra_qsa_freed;
                kv_pressure.last_kv_trimmed  += extra_qsa_freed;
                kv_pressure.last_tier         = LLAMA_PRESSURE_TIER_KV_FLASH_OFFLOAD;
            }
        }

        // Tier 3: MoE expert slot shrink (LAST RESORT when Tier 1 + Tier 2 are exhausted/ineligible/failed)
        const int64_t moe_rc = (has_tier3 && !tier3_already_tried)
            ? run_tier3_moe_step(low_mb, high_mb, need_mb, cooldown_ms)
            : 0;
        if (moe_rc > 0) {
            std::lock_guard<std::mutex> lk(pressure_stats_mu);
            kv_pressure.last_moe_freed = (uint64_t) moe_rc;
            kv_pressure.last_tier      = LLAMA_PRESSURE_TIER_MOE_EXPERT_SHRINK;
        }
        return finish((int64_t) (tier1_freed + tier2_qsa_cache_freed) + moe_rc);
    }

    // ------------------------------------------------------------------
    // RESTORE PATH (avail_mb >= high_mb + need_mb):
    // Default order: MoE expert slots FIRST, Flash KV SECOND.
    // Exception: when prioritize_kv_restore_over_moe is set (e.g. a
    // speculative draft model such as DSpine2 is active and disabled under
    // flash-streaming), restore unpinned Flash KV streaming FIRST once
    // headroom covers need_kv_kb so 16 GB devices whose MoE window never
    // reaches 100% capacity do not stay permanently trapped in streaming.
    // ------------------------------------------------------------------
    if (avail_mb >= restore_high_mb) {
        bool synced = false;
        auto ensure_synced = [&]() {
            if (!synced) {
                synchronize();
                synced = true;
            }
        };

        llama_kv_offload_mode mode_cur = LLAMA_KV_OFFLOAD_MODE_NONE;
        bool prioritize_kv_over_moe = false;
        {
            std::lock_guard<std::mutex> lk(pressure_stats_mu);
            mode_cur               = kv_pressure.mode;
            prioritize_kv_over_moe = kv_pressure.prioritize_kv_restore_over_moe;
        }
        const bool streaming_pinned =
            (mode_cur == LLAMA_KV_OFFLOAD_MODE_STREAMING) && should_auto_enable_kv_streaming();
        const int64_t reserve_kb = restore_high_mb * 1024;

        enum class kv_restore_attempt {
            not_applicable,
            insufficient_headroom,
            cooldown_pending,
            restored,
            failed,
        };
        auto attempt_kv_restore = [&]() -> kv_restore_attempt {
            if (mode_cur == LLAMA_KV_OFFLOAD_MODE_NONE || streaming_pinned) {
                return kv_restore_attempt::not_applicable;
            }
            const auto * attn_kv = mode_cur == LLAMA_KV_OFFLOAD_MODE_STREAMING ? get_attn_kv_cache() : nullptr;
            if (runtime_cfg.unified_window_mib && attn_kv && !attn_kv->full_kv_fits_unified_window()) {
                reset_kv_restore_timer();
                return kv_restore_attempt::insufficient_headroom;
            }
            const size_t peak_bytes = attn_kv ? attn_kv->flash_streaming_restore_peak_bytes() : live_offloaded;
            const int64_t need_kv_kb = (int64_t) ((peak_bytes + 1023) / 1024);
            if (avail_kb < reserve_kb + need_kv_kb) {
                reset_kv_restore_timer();
                return kv_restore_attempt::insufficient_headroom;
            }
            const int64_t cooldown_us = (int64_t) std::max(0, cooldown_ms) * 1000;
            if (cooldown_us > 0) {
                bool cooldown_pending = false;
                {
                    std::lock_guard<std::mutex> lk(pressure_stats_mu);
                    if (kv_pressure.kv_restore_high_since_us == 0) {
                        kv_pressure.kv_restore_high_since_us = now_us;
                        cooldown_pending = true;
                    } else if (now_us - kv_pressure.kv_restore_high_since_us < cooldown_us) {
                        cooldown_pending = true;
                    }
                }
                if (cooldown_pending) {
                    return kv_restore_attempt::cooldown_pending;
                }
            }
            ensure_synced();
            const bool restored = kv_flash_restore(/*already_synced=*/true);
            const bool moe_still_shrunk = restored && is_tier3_moe_shrunk();
            {
                std::lock_guard<std::mutex> lk(pressure_stats_mu);
                kv_pressure.kv_restore_high_since_us = 0;
                if (restored) {
                    kv_pressure.last_tier = moe_still_shrunk
                        ? LLAMA_PRESSURE_TIER_MOE_EXPERT_SHRINK
                        : LLAMA_PRESSURE_TIER_NONE;
                }
            }
            return restored ? kv_restore_attempt::restored : kv_restore_attempt::failed;
        };

        // Speculative-priority fast path: restore unpinned STREAMING KV before MoE
        // consumes all free headroom below 100% MoE capacity.
        if (prioritize_kv_over_moe && mode_cur == LLAMA_KV_OFFLOAD_MODE_STREAMING && !streaming_pinned) {
            const auto kv_rc = attempt_kv_restore();
            if (kv_rc == kv_restore_attempt::restored) {
                return finish(-(int64_t) live_offloaded);
            }
            if (kv_rc == kv_restore_attempt::cooldown_pending ||
                kv_rc == kv_restore_attempt::insufficient_headroom) {
                // Hold headroom while waiting for restore headroom or cooldown so MoE
                // growth does not repeatedly consume 55 MiB chunks and starve KV restore.
                return finish(0);
            }
        }

        // Step R1: Restore MoE expert slots FIRST (largest decode tok/s recovery when KV restore is not prioritized)
        const bool moe_shrunk_before = is_tier3_moe_shrunk();
        if (has_tier3) {
            ensure_synced();
            const int64_t moe_rc = run_tier3_moe_step(low_mb, high_mb, need_mb, cooldown_ms);
            if (moe_rc < 0) {
                const bool shrunk_after = is_tier3_moe_shrunk();
                {
                    std::lock_guard<std::mutex> lk(pressure_stats_mu);
                    kv_pressure.kv_restore_high_since_us = 0;
                    if (shrunk_after) {
                        kv_pressure.last_tier = LLAMA_PRESSURE_TIER_MOE_EXPERT_SHRINK;
                    } else if (kv_pressure.mode != LLAMA_KV_OFFLOAD_MODE_NONE) {
                        kv_pressure.last_tier = LLAMA_PRESSURE_TIER_KV_FLASH_OFFLOAD;
                    } else {
                        kv_pressure.last_tier = LLAMA_PRESSURE_TIER_NONE;
                    }
                }
                return finish(moe_rc);
            }
            if (moe_shrunk_before || is_tier3_moe_shrunk()) {
                // A shared pager may stay below its nominal maximum while KV
                // owns borrowed frames. Permit only the LRU space left after
                // pricing experts at the last synchronized graph boundary.
                reset_kv_restore_timer();
                if (runtime_cfg.unified_window_mib && can_restore_qsa_cache(avail_kb - reserve_kb)) {
                    get_attn_kv_cache()->restore_flash_qsa_cache(/*require_window=*/true);
                }
                return finish(0);
            }
        }

        // Step R2: MoE slots are at 100% full capacity — now restore Flash KV back into RAM if headroom allows.
        // Keep streaming pinned when auto-enabled for ultra-long contexts (>128K) or LLAMA_KV_STREAMING=1
        // so background pressure polls never pull a multi-GB 1M KV cache back into RAM.
        // Restore pressure-released QSA hot-block LRU capacity whenever streaming is active and
        // headroom covers the default QSA cache budget (including when streaming_pinned == true
        // and even when full resident KV restore cannot yet fit).
        if (mode_cur == LLAMA_KV_OFFLOAD_MODE_STREAMING && can_restore_qsa_cache(avail_kb - reserve_kb)) {
            get_attn_kv_cache()->restore_flash_qsa_cache();
        }
        if (mode_cur != LLAMA_KV_OFFLOAD_MODE_NONE && !streaming_pinned) {
            const auto kv_rc = attempt_kv_restore();
            if (kv_rc == kv_restore_attempt::restored) {
                return finish(-(int64_t) live_offloaded);
            }
            return finish(0);
        }

        {
            std::lock_guard<std::mutex> lk(pressure_stats_mu);
            kv_pressure.last_tier = LLAMA_PRESSURE_TIER_NONE;
        }
        return finish(0);
    }

    // Hysteresis band (low_mb <= avail_mb < high_mb + need_mb): preserve existing pool pre-grow / idle pool trim
    reset_kv_restore_timer();
    if (moe_slots) {
        synchronize();
        return finish(moe_slots->pressure_step(low_mb, high_mb, need_mb, cooldown_ms));
    }
    return finish(0);
}

size_t llama_context::moe_reclaim_growth(int32_t low_mb) {
    if (low_mb <= 0) {
        return 0;
    }
    if (moe_slots && moe_slots->decode_in_flight()) {
        return 0;
    }
    if (!elastic_compute_grown && !moe_slots) {
        return 0;
    }
    const long avail_kb = kv_pressure_read_avail_kb();
    if (avail_kb < 0 || avail_kb >= (int64_t) low_mb * 1024) {
        return 0;
    }
    synchronize();
    size_t freed = 0;
    if (elastic_compute_grown) {
        freed += shrink_elastic_compute("conversation_reset", /*restore_chunks=*/false, /*already_synced=*/true);
    }
    if (moe_slots) {
        freed += moe_slots->reclaim_growth_for_reset(low_mb);
    }
    return freed;
}

uint64_t llama_context::moe_layer_generation(int32_t layer) const {
    return moe_slots ? moe_slots->layer_generation(layer) : 0;
}

uint64_t llama_context::moe_layer_cache_digest(int32_t layer) const {
    return moe_slots ? moe_slots->layer_cache_digest(layer) : 0;
}

size_t llama_context::moe_chunk_paging_mapped_bytes() const {
    return moe_slots ? moe_slots->chunk_paging_mapped_bytes() : 0;
}

int32_t llama_context::moe_chunk_paging_resident_chunks() const {
    return moe_slots ? moe_slots->chunk_paging_resident_chunks() : -1;
}

bool llama_context::moe_progressive_boot_pending() const {
    return moe_slots ? moe_slots->progressive_boot_pending() : false;
}

int64_t llama_context::moe_progressive_boot_step(int32_t max_chunks, int32_t max_ms) {
    if (!moe_slots || !moe_slots->progressive_boot_pending()) {
        return 0;
    }
    synchronize();
    return moe_slots->progressive_boot_step(max_chunks, max_ms);
}

void llama_context::get_kv_attn_rot_dims(int32_t * out_rot_k, int32_t * out_rot_v) const {
    int32_t rk = 0;
    int32_t rv = 0;
    if (const llama_kv_cache * attn_kv = get_attn_kv_cache()) {
        rk = std::max<int32_t>(0, attn_kv->get_attn_rot_k_n());
        rv = std::max<int32_t>(0, attn_kv->get_attn_rot_v_n());
    }
    if (out_rot_k != nullptr) {
        *out_rot_k = rk;
    }
    if (out_rot_v != nullptr) {
        *out_rot_v = rv;
    }
}

void llama_context::moe_spec_feedback(int32_t n_accepted) {
    if (moe_slots) {
        moe_slots->spec_feedback(n_accepted);
    }
}

void llama_context::moe_prefetch_anchor(const llama_token * tokens, int32_t n_tokens) {
    if (moe_slots && tokens && n_tokens > 0) {
        moe_slots->prefetch_anchor(tokens, n_tokens);
    }
}

