#pragma once

#include <cstddef>
#include <vector>

static constexpr size_t GGML_VK_UMA_UNCACHED_DIRECT_READ_MAX_BYTES = 4096;

struct ggml_vk_uma_queue_state {
    bool has_pending_compute = false;
    bool has_pending_transfer = false;
    bool submit_pending = false;
    bool has_unwaited_transfer = false;
    bool almost_ready_fence_pending = false;
};

enum class ggml_vk_uma_async_transfer_action {
    FALLBACK_QUEUE,
    DIRECT_IMMEDIATE,
    SYNC_THEN_DIRECT,
};

template <typename Flags>
static Flags ggml_vk_resolve_memory_property_flags(
    Flags req_flags, Flags actual_flags, Flags host_visible_bit, Flags host_coherent_bit) {
    // Preserve actual flags (e.g. eHostCached on UMA) when host-visible coherent
    // memory was requested; keep req_flags for explicit non-host-visible requests.
    if (bool(req_flags & host_visible_bit) && bool(actual_flags & host_coherent_bit)) {
        return actual_flags;
    }
    return req_flags;
}

template <typename Flags>
static std::vector<Flags> ggml_vk_uma_device_buffer_flag_priority(
    bool disable_host_visible_vidmem,
    Flags device_local_bit,
    Flags host_visible_bit,
    Flags host_coherent_bit,
    Flags host_cached_bit) {
    if (disable_host_visible_vidmem) {
        return {
            device_local_bit,
            host_visible_bit | host_coherent_bit,
        };
    }
    // On UMA devices (e.g. mobile SoCs), prefer cached coherent host-visible device-local
    // memory so host<->device transfers bypass staging buffers and redundant copies.
    return {
        device_local_bit | host_visible_bit | host_coherent_bit | host_cached_bit,
        device_local_bit | host_visible_bit | host_coherent_bit,
        device_local_bit,
        host_visible_bit | host_coherent_bit,
    };
}

template <typename Flags>
static bool ggml_vk_uma_can_direct_write(
    bool uma, bool has_mapped_ptr, Flags flags, Flags host_visible_bit, Flags host_coherent_bit) {
    return uma && has_mapped_ptr && bool(flags & host_visible_bit) && bool(flags & host_coherent_bit);
}

template <typename Flags>
static bool ggml_vk_uma_can_direct_read(
    bool uma, bool has_mapped_ptr, Flags flags, size_t transfer_bytes,
    Flags host_visible_bit, Flags host_coherent_bit, Flags host_cached_bit) {
    if (!uma || !has_mapped_ptr || !bool(flags & host_visible_bit) || !bool(flags & host_coherent_bit)) {
        return false;
    }
    return bool(flags & host_cached_bit) || transfer_bytes <= GGML_VK_UMA_UNCACHED_DIRECT_READ_MAX_BYTES;
}

static bool ggml_vk_uma_is_context_busy(const ggml_vk_uma_queue_state & state) {
    return state.has_pending_compute ||
           state.has_pending_transfer ||
           state.submit_pending ||
           state.has_unwaited_transfer ||
           state.almost_ready_fence_pending;
}

static ggml_vk_uma_async_transfer_action ggml_vk_uma_plan_async_transfer(
    bool can_direct, const ggml_vk_uma_queue_state & state, bool is_host_pinned) {
    if (!can_direct) {
        return ggml_vk_uma_async_transfer_action::FALLBACK_QUEUE;
    }
    if (!ggml_vk_uma_is_context_busy(state)) {
        return ggml_vk_uma_async_transfer_action::DIRECT_IMMEDIATE;
    }
    // Keep host-pinned transfers on the async GPU queue while work is in flight so they
    // overlap with execution instead of forcing a full synchronize.
    if (is_host_pinned) {
        return ggml_vk_uma_async_transfer_action::FALLBACK_QUEUE;
    }
    // Unpinned direct UMA transfers must drain all pending compute/transfer work first so
    // CPU memcpy strictly preserves RAW/WAR/WAW stream order.
    return ggml_vk_uma_async_transfer_action::SYNC_THEN_DIRECT;
}
