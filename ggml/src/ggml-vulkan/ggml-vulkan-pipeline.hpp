#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>

// Dense activations are [K, tokens, ...]. Indexed matmul uses [K, experts, tokens]
// with the expert dimension optionally broadcast to all selected experts.
static constexpr uint64_t ggml_vk_adreno_matmul_work_scale(bool indexed, int64_t ne11, int64_t ne12) {
    return std::max<int64_t>(1, (indexed ? ne12 : ne11) / 8);
}

static constexpr uint32_t ggml_vk_adreno_fa_rows(uint32_t rows, uint32_t subgroup_size, uint32_t hsk, uint32_t hsv) {
    if (subgroup_size == 64) {
        // A low bit of 8 forces D_split <= 2 in the scalar shader.
        return std::min(rows, ((hsk | hsv) & 8u) || std::max(hsk, hsv) > 192 ? 4u : 8u);
    }
    // Preserve the existing register-spill workaround for other Qualcomm GPUs.
    return std::max(hsk, hsv) > 128 ? std::min(rows, 8u) : rows;
}

struct vk_pipeline_failure : std::runtime_error {
    std::string pipeline_name;

    vk_pipeline_failure()
        : std::runtime_error("compute pipeline failure") {}

    vk_pipeline_failure(std::string name, const std::string & detail)
        : std::runtime_error("pipeline " + name + " failed: " + detail),
          pipeline_name(std::move(name)) {}
};

// Internal runtime failure converted at Vulkan C-ABI boundaries into
// GGML_STATUS_FAILED / synchronize_checked() == false instead of exit/abort.
struct vk_runtime_failure : std::runtime_error {
    bool device_lost = false;
    int vk_result = 0;

    explicit vk_runtime_failure(const std::string & detail, bool is_device_lost = false, int result = 0)
        : std::runtime_error(detail), device_lost(is_device_lost), vk_result(result) {}
};

// Single source of truth for per-context Vulkan fault state.
// - async_error: latched by void-returning async ops (set/get_tensor_async,
//   event_record/wait, void synchronize); checked at the next graph_compute
//   or synchronize_checked and cleared once surfaced (unless device_lost).
// - sync_error: latched when graph_compute fails so an immediately following
//   synchronize_checked also reports failure; cleared by a fresh graph_compute
//   retry when !device_lost && !async_error.
// - device_lost: sticky once VK_ERROR_DEVICE_LOST occurs; prevents blocking
//   waitForFences / waitSemaphores during recovery or teardown and causes all
//   subsequent submissions/syncs on this context to fail fast.
struct vk_error_state {
    bool async_error = false;
    bool sync_error = false;
    bool device_lost = false;
    bool reported = false;
    std::string last_error;

    bool has_error() const noexcept {
        return async_error || sync_error || device_lost;
    }

    bool is_device_lost() const noexcept {
        return device_lost;
    }

    void record_async_error(const char * site, const char * detail, bool is_device_lost) noexcept {
        async_error = true;
        if (is_device_lost) {
            device_lost = true;
        }
        store_message(site, detail);
    }

    void record_graph_failure(const char * site, const char * detail, bool is_device_lost) noexcept {
        sync_error = true;
        if (is_device_lost) {
            device_lost = true;
        }
        store_message(site, detail);
    }

    void mark_device_lost(const char * site, const char * detail) noexcept {
        async_error = true;
        sync_error = true;
        device_lost = true;
        store_message(site, detail);
    }

    // Consume an async failure observed before graph_compute starts.
    bool consume_async_error() noexcept {
        if (device_lost) {
            return true;
        }
        if (!async_error) {
            return false;
        }
        async_error = false;
        sync_error = true;
        return true;
    }

    // Clear a previously-reported recoverable graph failure when a fresh graph
    // retry begins with no pending async error and no device loss.
    void clear_stale_sync_error() noexcept {
        if (!device_lost && !async_error) {
            sync_error = false;
            reported = false;
            last_error.clear();
        }
    }

    // Consume any pending recoverable error for synchronize_checked().
    // Returns true if an error was already pending (caller must return false).
    bool consume_for_checked_sync() noexcept {
        if (device_lost) {
            return true;
        }
        const bool had = async_error || sync_error;
        async_error = false;
        sync_error = false;
        reported = false;
        last_error.clear();
        return had;
    }

    bool consume_unreported() noexcept {
        if (reported) {
            return false;
        }
        reported = true;
        return true;
    }

private:
    void store_message(const char * site, const char * detail) noexcept {
        if (!last_error.empty()) {
            return;
        }
        try {
            if (site && *site) {
                last_error = site;
                if (detail && *detail) {
                    last_error += ": ";
                    last_error += detail;
                }
            } else if (detail && *detail) {
                last_error = detail;
            }
            if (last_error.size() > 256) {
                last_error.resize(256);
            }
        } catch (...) {
            // Never throw while recording a failure.
        }
    }
};

// Single source of truth for device-wide Vulkan faults raised across the
// buffer/device boundary (e.g. void buffer set/get/2d/memset/clear and
// device event synchronize) where no ggml_backend_vk_context* is in scope.
// Each backend context tracks observed_epoch so any pending device failure
// (both non-DeviceLost and unknown catch(...) errors, as well as sticky
// device_lost) propagates into ctx->error_state on the next graph_compute
// or synchronize_checked().
struct vk_device_error_state {
    std::atomic<bool> device_lost { false };
    std::atomic<uint64_t> error_epoch { 0 };

    mutable std::mutex mutex;
    uint64_t consumed_epoch = 0;
    std::string last_site;
    std::string last_error;

    bool is_device_lost() const noexcept {
        return device_lost.load(std::memory_order_acquire);
    }

    void mark_device_lost(const char * site, const char * detail) noexcept {
        record_error(site, detail, true);
    }

    void record_error(const char * site, const char * detail, bool is_lost) noexcept {
        try {
            std::lock_guard<std::mutex> lock(mutex);
            const uint64_t prev_epoch = error_epoch.load(std::memory_order_relaxed);
            const bool had_unconsumed = prev_epoch > consumed_epoch;
            const bool already_lost = device_lost.load(std::memory_order_relaxed);

            // Preserve the first unconsumed root message (and the first
            // device_lost message once lost), while allowing a fresh fault
            // after prior errors were consumed to record its own detail.
            const bool overwrite_msg =
                last_error.empty() ||
                (!already_lost && (is_lost || !had_unconsumed));
            if (overwrite_msg) {
                last_site = (site && *site) ? site : "";
                last_error = (detail && *detail) ? detail : "";
                if (last_error.size() > 256) {
                    last_error.resize(256);
                }
            }
            if (is_lost) {
                device_lost.store(true, std::memory_order_release);
            }
            error_epoch.store(prev_epoch + 1, std::memory_order_release);
        } catch (...) {
            if (is_lost) {
                device_lost.store(true, std::memory_order_release);
            }
            error_epoch.fetch_add(1, std::memory_order_release);
        }
    }

    // Initial epoch for a newly created backend context: equals consumed_epoch
    // so an unconsumed pre-init failure (e.g. failed weight upload before
    // ggml_backend_vk_init) is still detected, while already-consumed errors
    // from an earlier session do not spuriously poison a fresh session.
    uint64_t initial_observed_epoch() const noexcept {
        try {
            std::lock_guard<std::mutex> lock(mutex);
            return consumed_epoch;
        } catch (...) {
            return error_epoch.load(std::memory_order_acquire);
        }
    }

    // Lock-free fast path when healthy; when a newer device fault exists (or
    // device is lost), transfers site/detail into dst and advances
    // observed_epoch and consumed_epoch.
    bool propagate_to(uint64_t & observed_epoch, vk_error_state & dst) noexcept {
        const uint64_t cur_epoch = error_epoch.load(std::memory_order_acquire);
        const bool lost = device_lost.load(std::memory_order_acquire);
        if (cur_epoch == observed_epoch && !lost) {
            return false;
        }
        std::string site_copy;
        std::string err_copy;
        bool final_lost = lost;
        try {
            std::lock_guard<std::mutex> lock(mutex);
            const uint64_t locked_epoch = error_epoch.load(std::memory_order_relaxed);
            final_lost = device_lost.load(std::memory_order_relaxed);
            if (locked_epoch == observed_epoch && !final_lost) {
                return false;
            }
            site_copy = last_site;
            err_copy = last_error;
            if (locked_epoch > consumed_epoch) {
                consumed_epoch = locked_epoch;
            }
            observed_epoch = locked_epoch;
        } catch (...) {
            observed_epoch = cur_epoch;
        }
        const char * site_cstr = site_copy.empty() ? "device" : site_copy.c_str();
        const char * err_cstr = err_copy.empty()
            ? (final_lost ? "Vulkan device lost" : "Vulkan device buffer/transfer error")
            : err_copy.c_str();
        if (final_lost) {
            dst.mark_device_lost(site_cstr, err_cstr);
        } else {
            dst.record_async_error(site_cstr, err_cstr, false);
        }
        return true;
    }
};

// Only one shader variant is requested at a time. Keep the already compiled
// path lock-free and publish the handle only after registration succeeds.
template <typename Pipeline, typename Compile, typename Destroy, typename LogError>
static void ggml_vk_require_pipeline(
        std::recursive_mutex & mutex, Pipeline & p, Compile compile, Destroy destroy, LogError log_error) {
    if (p.compiled) {
        return;
    }
    std::lock_guard<std::recursive_mutex> guard(mutex);
    if (p.compiled) {
        return;
    }

    p.needed = true;
    try {
        compile();
        if (!p.pipeline) {
            throw std::runtime_error("missing compute pipeline");
        }
        p.compiled = true;
    } catch (const std::exception & e) {
        try {
            log_error(p.name, e.what());
        } catch (...) {
        }
        try {
            destroy();
        } catch (...) {
        }
        p.pipeline = nullptr;
        p.layout = nullptr;
        p.shader_module = nullptr;
        p.needed = false;
        throw vk_pipeline_failure(p.name, e.what());
    }
}

template <typename Pipeline, typename Compile, typename Destroy>
static void ggml_vk_require_pipeline(std::recursive_mutex & mutex, Pipeline & p, Compile compile, Destroy destroy) {
    ggml_vk_require_pipeline(mutex, p, compile, destroy, [](const std::string & name, const char * msg) {
        std::fprintf(stderr, "ggml_vulkan: pipeline %s failed: %s\n", name.c_str(), msg ? msg : "unknown");
    });
}

// Drop partial unsubmitted compute and transfer command buffers before
// synchronizing. The transfer timeline wait may have been recorded in the
// dropped compute buffer but never submitted; repeating a wait for an already
// reached timeline value is safe.
template <typename Context>
static void ggml_vk_discard_pipeline_batch(Context & ctx) {
    ctx.compute_ctx.reset();
    ctx.transfer_ctx.reset();
    if (ctx.device->async_use_transfer_queue && ctx.transfer_semaphore.value > 0) {
        ctx.transfer_semaphore_last_submitted = ctx.transfer_semaphore.value - 1;
        ctx.submit_pending = true;
    }
    ctx.num_additional_fused_ops = 0;
    ctx.fused_ops_write_mask = 0;
}

// Exception-safe recovery helper for failed graph computation.
// Discards unsubmitted batches, drains prior submitted work only when the
// device is not lost, classifies secondary exceptions (including native
// vk::DeviceLostError) via is_device_lost_fn, and guarantees no exception
// escapes the catch handler.
template <typename Context, typename SyncFn, typename CleanupFn, typename IsDeviceLostFn, typename OnSecondaryError>
static void ggml_vk_recover_graph_failure(
        Context & ctx, SyncFn sync_fn, CleanupFn cleanup_fn,
        IsDeviceLostFn is_device_lost_fn, OnSecondaryError on_secondary_error) noexcept {
    ggml_vk_discard_pipeline_batch(ctx);
    if (ctx.error_state.is_device_lost()) {
        ctx.submit_pending = false;
        try {
            cleanup_fn();
        } catch (...) {
        }
        return;
    }
    try {
        sync_fn();
    } catch (const std::exception & e) {
        bool lost = false;
        try {
            lost = is_device_lost_fn(e);
        } catch (...) {
        }
        on_secondary_error(e.what(), lost);
        ctx.submit_pending = false;
    } catch (...) {
        on_secondary_error("unknown error during failure recovery", false);
        ctx.submit_pending = false;
    }
    try {
        cleanup_fn();
    } catch (...) {
    }
}

template <typename Context, typename SyncFn, typename CleanupFn, typename OnSecondaryError>
static void ggml_vk_recover_graph_failure(
        Context & ctx, SyncFn sync_fn, CleanupFn cleanup_fn, OnSecondaryError on_secondary_error) noexcept {
    ggml_vk_recover_graph_failure(
        ctx, sync_fn, cleanup_fn,
        [](const std::exception & e) noexcept {
            const auto * rf = dynamic_cast<const vk_runtime_failure *>(&e);
            return rf != nullptr && rf->device_lost;
        },
        on_secondary_error);
}
