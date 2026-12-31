#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>

// mul_mm.comp partitions WM and WN by the matrix shape and stores WARP / TM
// columns at a time. The same shape must also work for the smallest K tile.
static constexpr bool ggml_vk_adreno_coopmat_fits(uint32_t m, uint32_t n, uint32_t k, uint32_t subgroup) {
    const uint32_t wm = subgroup == 8 ? 8 : 32;
    return m && n && k && subgroup && wm % m == 0 && subgroup % m == 0 && 32 % n == 0 && 16 % k == 0;
}

// ARM Mali's non-coopmat small tile can produce invalid values for narrow,
// long-prefill matmuls. Keep this pure so the pipeline choice is host-testable.
static constexpr bool ggml_vk_use_medium_for_arm_mali_narrow_long_prefill(
        bool is_arm_vendor, bool coopmat2, uint32_t m, uint32_t n) {
    return is_arm_vendor && !coopmat2 && m <= 32 && n > 32;
}

enum class ggml_vk_matmul_tile {
    small,
    medium,
    large,
};

// Pad N up to a multiple of 8 for the Adreno 4x8 register-tiled GEMM B_T buffer.
static constexpr uint32_t ggml_vk_adreno_fast_mm_pad_n(uint32_t n) {
    return (n + 7u) & ~7u;
}

// Select the Adreno 4x8 GEMM workgroup tier (local_x x local_y):
//   tier 0 (N <= 32):  4 x 16 = 64 threads  -> 32 cols x 64 rows
//   tier 1 (N <= 64):  8 x  8 = 64 threads  -> 64 cols x 32 rows
//   tier 2 (N >  64): 16 x  8 = 128 threads -> 128 cols x 32 rows
static constexpr uint32_t ggml_vk_adreno_fast_mm_tier(uint32_t n) {
    return n <= 32u ? 0u : (n <= 64u ? 1u : 2u);
}

enum class ggml_vk_adreno_fast_mm_mode {
    none,
    f16_acc,
    f32_acc,
};

// Select the Adreno 4x8 register-tiled GEMM accumulation mode:
// - Explicit GGML_PREC_F32 on F32 activations falls back to the standard FP32 path
//   so B_T FP16 packing never truncates F32 activations.
// - Explicit GGML_PREC_F32 on F16 activations (lossless F16 B_T transpose) selects f32_acc.
// - GGML_PREC_DEFAULT uses f16_acc by default (peak Adreno throughput) or f32_acc when
//   force_f32_acc (GGML_VK_ADRENO_FAST_MM_FP32=1) is enabled.
static constexpr ggml_vk_adreno_fast_mm_mode ggml_vk_adreno_fast_mm_select_mode(
        bool is_default_prec,
        bool src1_is_f16,
        bool force_f32_acc) {
    if (!is_default_prec) {
        return src1_is_f16 ? ggml_vk_adreno_fast_mm_mode::f32_acc : ggml_vk_adreno_fast_mm_mode::none;
    }
    return force_f32_acc ? ggml_vk_adreno_fast_mm_mode::f32_acc : ggml_vk_adreno_fast_mm_mode::f16_acc;
}

// Eligibility gate for the zero-shared-memory Adreno register-tiled GEMM path.
// Kept pure so every boundary and overflow invariant is host unit-testable.
static constexpr bool ggml_vk_adreno_fast_mm_eligible(
        bool enabled,
        bool fp16,
        bool prec_allows_f16,
        bool src0_supported_type,
        bool src1_is_f32_or_f16,
        bool src0_contiguous,
        bool src1_dim01_contiguous,
        uint32_t m,
        uint32_t n,
        uint32_t k,
        uint32_t k_align,
        uint32_t ne02,
        uint32_t ne03,
        uint32_t ne12,
        uint32_t ne13,
        uint64_t stride_d,
        uint64_t src0_nbytes,
        uint64_t src1_span_bytes,
        uint64_t max_storage_buffer_range,
        uint32_t max_wg_x,
        uint32_t max_wg_y) {
    if (!enabled || !fp16 || !prec_allows_f16 || !src0_supported_type || !src1_is_f32_or_f16 ||
        !src0_contiguous || !src1_dim01_contiguous) {
        return false;
    }
    if (m == 0u || n < 8u || k == 0u || k_align == 0u || (k % k_align) != 0u || (k % 4u) != 0u) {
        return false;
    }
    if (ne02 == 0u || ne03 == 0u || ne12 == 0u || ne13 == 0u || (ne12 % ne02) != 0u || (ne13 % ne03) != 0u) {
        return false;
    }
    if (n > UINT32_MAX - 7u) {
        return false;
    }
    const uint64_t n_pad = ggml_vk_adreno_fast_mm_pad_n(n);
    const uint64_t batch_b = uint64_t(ne12) * uint64_t(ne13);
    const uint64_t batch_a = uint64_t(ne02) * uint64_t(ne03);
    const uint64_t num_blocks_row = uint64_t(k) / uint64_t(k_align);
    // 32-bit shader indexing bounds for A blocks, B_T f16vec4 elements, src1 vec4 elements,
    // and D floats (including stride_d padding).
    if (batch_a > UINT32_MAX || batch_b > UINT32_MAX) {
        return false;
    }
    if (num_blocks_row > UINT32_MAX / uint64_t(m)) {
        return false;
    }
    const uint64_t a_blocks_per_batch = num_blocks_row * uint64_t(m);
    if (batch_a > UINT32_MAX / a_blocks_per_batch) {
        return false;
    }
    const uint64_t n_pad4 = n_pad >> 2u;
    if (uint64_t(k) > UINT32_MAX / n_pad4) {
        return false;
    }
    const uint64_t b_vec4_per_batch = uint64_t(k) * n_pad4;
    if (batch_b > UINT32_MAX / b_vec4_per_batch) {
        return false;
    }
    const uint64_t b_t_bytes = b_vec4_per_batch * batch_b * 8u;
    if (stride_d < uint64_t(m) || stride_d > UINT32_MAX || stride_d > UINT32_MAX / uint64_t(n)) {
        return false;
    }
    const uint64_t d_elems_per_batch = stride_d * uint64_t(n);
    if (batch_b > UINT32_MAX / d_elems_per_batch) {
        return false;
    }
    const uint64_t d_bytes = d_elems_per_batch * batch_b * 4u;
    if (src0_nbytes == 0u || src1_span_bytes == 0u ||
        (src1_span_bytes >> 3u) > UINT32_MAX ||
        src0_nbytes > max_storage_buffer_range ||
        src1_span_bytes > max_storage_buffer_range ||
        b_t_bytes > max_storage_buffer_range ||
        d_bytes > max_storage_buffer_range) {
        return false;
    }
    const uint32_t tier = ggml_vk_adreno_fast_mm_tier(n);
    const uint32_t mm_denom_x = tier == 0u ? 32u : (tier == 1u ? 64u : 128u);
    const uint32_t mm_denom_y = tier == 0u ? 64u : 32u;
    const uint64_t mm_wg_x = (n_pad + mm_denom_x - 1u) / mm_denom_x;
    const uint64_t mm_wg_y = (uint64_t(m) + mm_denom_y - 1u) / mm_denom_y;
    const uint64_t tr_wg_x = (uint64_t(k) + 63u) / 64u;
    const uint64_t tr_wg_y = (n_pad + 31u) / 32u;
    return mm_wg_x <= max_wg_x && mm_wg_y <= max_wg_y &&
           tr_wg_x <= max_wg_x && tr_wg_y <= max_wg_y;
}

// Select the non-coopmat tile while preserving the existing availability
// fallbacks. The coopmat2 selector has additional occupancy inputs and stays
// in the Vulkan backend beside its existing logic.
static constexpr ggml_vk_matmul_tile ggml_vk_select_noncoopmat_matmul_tile(
        bool is_arm_vendor, uint32_t m, uint32_t n, bool mm_l, bool mm_m, bool mm_s) {
    return ((mm_s && (m <= 32 || n <= 32) &&
             !ggml_vk_use_medium_for_arm_mali_narrow_long_prefill(is_arm_vendor, false, m, n)) ||
            (!mm_m && !mm_l)) ?
        ggml_vk_matmul_tile::small :
        (((mm_m && (m <= 64 || n <= 64)) || !mm_l) ?
            ggml_vk_matmul_tile::medium : ggml_vk_matmul_tile::large);
}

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
// - context_retired: sticky per-context flag set when submitted GPU work
//   cannot be verified complete after a non-device-lost sync/recovery failure;
//   prevents resetting in-use command pools or reusing mapped buffers while
//   leaving other contexts on the same device unaffected.
struct vk_error_state {
    bool async_error = false;
    bool sync_error = false;
    bool device_lost = false;
    bool context_retired = false;
    bool reported = false;
    std::string last_error;

    bool has_error() const noexcept {
        return async_error || sync_error || device_lost || context_retired;
    }

    bool is_device_lost() const noexcept {
        return device_lost;
    }

    bool is_context_retired() const noexcept {
        return context_retired;
    }

    bool is_unusable() const noexcept {
        return device_lost || context_retired;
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

    void retire_context(const char * site, const char * detail) noexcept {
        async_error = true;
        sync_error = true;
        context_retired = true;
        store_message(site, detail);
    }

    // Consume an async failure observed before graph_compute starts.
    bool consume_async_error() noexcept {
        if (device_lost || context_retired) {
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
    // retry begins with no pending async error and no device loss / retirement.
    void clear_stale_sync_error() noexcept {
        if (!device_lost && !context_retired && !async_error) {
            sync_error = false;
            reported = false;
            last_error.clear();
        }
    }

    // Consume any pending recoverable error for synchronize_checked().
    // Returns true if an error was already pending (caller must return false).
    bool consume_for_checked_sync() noexcept {
        if (device_lost || context_retired) {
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

// Transactional event record helper: reserves vector capacity and acquires the
// candidate event handle BEFORE mutating any visible event state, and publishes
// the new handle, timeline value, and command-buffer metadata ONLY after
// submission succeeds. On failure before publish:
//  - newly created event handles are destroyed via destroy_event_fn (one release),
//  - reused free-list handles remain in events_free (one release at event_free),
//  - prior submitted handle stays solely in vkev.event (never duplicated),
//  - vkev.has_event and vkev.tl_semaphore.value stay unchanged so event_synchronize
//    never waits indefinitely for a timeline value with no producer.
template <typename EventState, typename SignalVec, typename CreateEventFn,
          typename DestroyEventFn, typename RecordAndSubmitFn, typename PublishCmdFn>
static void ggml_vk_record_event_tx(
        EventState & vkev,
        SignalVec & signal_semaphores,
        CreateEventFn create_event_fn,
        DestroyEventFn destroy_event_fn,
        RecordAndSubmitFn record_and_submit_fn,
        PublishCmdFn publish_cmd_fn) {
    if (vkev.has_event) {
        vkev.events_submitted.reserve(vkev.events_submitted.size() + 1);
    }
    signal_semaphores.reserve(signal_semaphores.size() + 1);

    const bool reused_from_free = !vkev.events_free.empty();
    auto candidate_event = reused_from_free
        ? vkev.events_free.back()
        : create_event_fn();

    const uint64_t next_val = vkev.tl_semaphore.value + 1;
    auto sig_sem = vkev.tl_semaphore;
    sig_sem.value = next_val;

    try {
        record_and_submit_fn(candidate_event, sig_sem);
    } catch (...) {
        if (!reused_from_free) {
            try {
                destroy_event_fn(candidate_event);
            } catch (...) {
            }
        }
        throw;
    }

    // No-throw commit phase: only runs after submission succeeded.
    if (reused_from_free) {
        vkev.events_free.pop_back();
    }
    if (vkev.has_event) {
        vkev.events_submitted.push_back(vkev.event);
    }
    vkev.event = candidate_event;
    vkev.has_event = true;
    vkev.tl_semaphore.value = next_val;
    publish_cmd_fn();
}

// Completion guard for two-step Vulkan synchronization where GPU work was
// already submitted before the separate completion-fence submit or wait runs.
// Clears ctx.submit_pending ONLY when completion is verified (fence wait
// succeeded, fallback queue waitIdle succeeded, or device_lost). When
// completion cannot be verified for a non-device-lost error, retires the
// context via on_retired_fn so callers never reset in-use command pools or
// reuse mapped buffers while prior work remains outstanding.
template <typename Context, typename SubmitFenceFn, typename WaitFenceFn,
          typename FallbackWaitIdleFn, typename IsDeviceLostFn,
          typename OnDeviceLostFn, typename OnRetiredFn>
static void ggml_vk_complete_pending_submit(
        Context & ctx,
        SubmitFenceFn submit_fence_fn,
        WaitFenceFn wait_fence_fn,
        FallbackWaitIdleFn fallback_wait_idle_fn,
        IsDeviceLostFn is_device_lost_fn,
        OnDeviceLostFn on_device_lost_fn,
        OnRetiredFn on_retired_fn) {
    if (!ctx.submit_pending) {
        return;
    }
    bool fence_submitted = false;
    try {
        submit_fence_fn();
        fence_submitted = true;
        wait_fence_fn();
        ctx.submit_pending = false;
    } catch (const std::exception & e) {
        if (is_device_lost_fn(e)) {
            on_device_lost_fn(e.what());
            ctx.submit_pending = false;
            throw;
        }
        bool idle_lost = false;
        bool verified = false;
        try {
            verified = fallback_wait_idle_fn(fence_submitted, idle_lost);
        } catch (const std::exception & idle_e) {
            idle_lost = is_device_lost_fn(idle_e);
            if (idle_lost) {
                on_device_lost_fn(idle_e.what());
            }
            verified = false;
        } catch (...) {
            verified = false;
        }
        if (idle_lost || verified) {
            ctx.submit_pending = false;
        } else {
            on_retired_fn(e.what());
        }
        throw;
    } catch (...) {
        bool idle_lost = false;
        bool verified = false;
        try {
            verified = fallback_wait_idle_fn(fence_submitted, idle_lost);
        } catch (const std::exception & idle_e) {
            idle_lost = is_device_lost_fn(idle_e);
            if (idle_lost) {
                on_device_lost_fn(idle_e.what());
            }
            verified = false;
        } catch (...) {
            verified = false;
        }
        if (idle_lost || verified) {
            ctx.submit_pending = false;
        } else {
            on_retired_fn("unknown error during synchronize completion");
        }
        throw;
    }
}

// Exception-safe recovery helper for failed graph computation.
// Discards unsubmitted batches, drains prior submitted work only when the
// device is not lost and context is not retired, classifies secondary
// exceptions (including native vk::DeviceLostError) via is_device_lost_fn,
// retires the context if prior submitted work cannot be verified complete, and
// guarantees no exception escapes the catch handler.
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
    if (ctx.error_state.is_context_retired()) {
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
        if (lost) {
            ctx.submit_pending = false;
        } else if (ctx.submit_pending) {
            ctx.error_state.retire_context("graph_compute_recovery", e.what());
        }
    } catch (...) {
        on_secondary_error("unknown error during failure recovery", false);
        if (ctx.submit_pending) {
            ctx.error_state.retire_context("graph_compute_recovery", "unknown error during failure recovery");
        }
    }
    if (!ctx.error_state.is_context_retired() || ctx.error_state.is_device_lost()) {
        try {
            cleanup_fn();
        } catch (...) {
        }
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
