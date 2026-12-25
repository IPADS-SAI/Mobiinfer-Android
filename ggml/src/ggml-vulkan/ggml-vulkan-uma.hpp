#pragma once

#include <cstddef>
#include <vector>

static constexpr size_t GGML_VK_UMA_UNCACHED_DIRECT_READ_MAX_BYTES = 4096;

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
