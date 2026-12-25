#include "../ggml/src/ggml-vulkan/ggml-vulkan-uma.hpp"

#include <cstdint>
#include <cstdio>

namespace {

constexpr uint32_t FLAG_DEVICE_LOCAL  = 1u << 0;
constexpr uint32_t FLAG_HOST_VISIBLE  = 1u << 1;
constexpr uint32_t FLAG_HOST_COHERENT = 1u << 2;
constexpr uint32_t FLAG_HOST_CACHED   = 1u << 3;

int select_memory_type(const std::vector<uint32_t> & device_types, const std::vector<uint32_t> & priorities) {
    for (uint32_t req : priorities) {
        for (size_t i = 0; i < device_types.size(); ++i) {
            if ((device_types[i] & req) == req) {
                return static_cast<int>(i);
            }
        }
    }
    return -1;
}

} // namespace

int main() {
    // 1. Mobile UMA layout (e.g. Adreno 830/850): type 0 is DEVICE_LOCAL only,
    //    type 1 is DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT | HOST_CACHED.
    const std::vector<uint32_t> adreno_types = {
        FLAG_DEVICE_LOCAL,
        FLAG_DEVICE_LOCAL | FLAG_HOST_VISIBLE | FLAG_HOST_COHERENT | FLAG_HOST_CACHED,
    };

    const auto uma_prios = ggml_vk_uma_device_buffer_flag_priority(
        false, FLAG_DEVICE_LOCAL, FLAG_HOST_VISIBLE, FLAG_HOST_COHERENT, FLAG_HOST_CACHED);
    const int uma_idx = select_memory_type(adreno_types, uma_prios);
    if (uma_idx != 1) {
        std::fprintf(stderr, "expected cached UMA memory type index 1, got %d\n", uma_idx);
        return 1;
    }

    // Disabling host-visible vidmem restores the DEVICE_LOCAL-only fallback.
    const auto staging_prios = ggml_vk_uma_device_buffer_flag_priority(
        true, FLAG_DEVICE_LOCAL, FLAG_HOST_VISIBLE, FLAG_HOST_COHERENT, FLAG_HOST_CACHED);
    const int staging_idx = select_memory_type(adreno_types, staging_prios);
    if (staging_idx != 0) {
        std::fprintf(stderr, "expected fallback DEVICE_LOCAL memory type index 0, got %d\n", staging_idx);
        return 2;
    }

    // 2. Actual property flag preservation.
    const uint32_t resolved_cached = ggml_vk_resolve_memory_property_flags(
        FLAG_DEVICE_LOCAL | FLAG_HOST_VISIBLE | FLAG_HOST_COHERENT,
        adreno_types[1],
        FLAG_HOST_VISIBLE,
        FLAG_HOST_COHERENT);
    if ((resolved_cached & FLAG_HOST_CACHED) == 0 || (resolved_cached & FLAG_HOST_VISIBLE) == 0) {
        std::fprintf(stderr, "expected actual eHostCached flag to be preserved\n");
        return 3;
    }

    // Explicit non-host-visible request must NOT expose host-visible flags even if actual type has them.
    const uint32_t resolved_device_only = ggml_vk_resolve_memory_property_flags(
        FLAG_DEVICE_LOCAL,
        adreno_types[1],
        FLAG_HOST_VISIBLE,
        FLAG_HOST_COHERENT);
    if (resolved_device_only != FLAG_DEVICE_LOCAL) {
        std::fprintf(stderr, "expected req_flags to be preserved for non-host-visible request\n");
        return 4;
    }

    // 3. Direct UMA read/write gating.
    const uint32_t cached_uma = FLAG_DEVICE_LOCAL | FLAG_HOST_VISIBLE | FLAG_HOST_COHERENT | FLAG_HOST_CACHED;
    const uint32_t uncached_uma = FLAG_DEVICE_LOCAL | FLAG_HOST_VISIBLE | FLAG_HOST_COHERENT;
    const uint32_t noncoherent_uma = FLAG_DEVICE_LOCAL | FLAG_HOST_VISIBLE | FLAG_HOST_CACHED;
    const size_t mb38 = 38u * 1024u * 1024u;

    if (!ggml_vk_uma_can_direct_write(true, true, cached_uma, FLAG_HOST_VISIBLE, FLAG_HOST_COHERENT)) {
        return 5;
    }
    if (!ggml_vk_uma_can_direct_read(true, true, cached_uma, mb38, FLAG_HOST_VISIBLE, FLAG_HOST_COHERENT, FLAG_HOST_CACHED)) {
        return 6;
    }

    // Uncached UMA allows direct write and small (<= 4 KiB) read, but blocks large (38 MiB) direct read.
    if (!ggml_vk_uma_can_direct_write(true, true, uncached_uma, FLAG_HOST_VISIBLE, FLAG_HOST_COHERENT)) {
        return 7;
    }
    if (!ggml_vk_uma_can_direct_read(true, true, uncached_uma, 4096, FLAG_HOST_VISIBLE, FLAG_HOST_COHERENT, FLAG_HOST_CACHED)) {
        return 8;
    }
    if (ggml_vk_uma_can_direct_read(true, true, uncached_uma, mb38, FLAG_HOST_VISIBLE, FLAG_HOST_COHERENT, FLAG_HOST_CACHED)) {
        return 9;
    }

    // Non-UMA (discrete GPU ReBAR), unmapped pointer, or non-coherent memory must stay off UMA direct path.
    if (ggml_vk_uma_can_direct_write(false, true, cached_uma, FLAG_HOST_VISIBLE, FLAG_HOST_COHERENT) ||
        ggml_vk_uma_can_direct_read(false, true, cached_uma, 256, FLAG_HOST_VISIBLE, FLAG_HOST_COHERENT, FLAG_HOST_CACHED) ||
        ggml_vk_uma_can_direct_write(true, false, cached_uma, FLAG_HOST_VISIBLE, FLAG_HOST_COHERENT) ||
        ggml_vk_uma_can_direct_read(true, false, cached_uma, 256, FLAG_HOST_VISIBLE, FLAG_HOST_COHERENT, FLAG_HOST_CACHED) ||
        ggml_vk_uma_can_direct_write(true, true, noncoherent_uma, FLAG_HOST_VISIBLE, FLAG_HOST_COHERENT) ||
        ggml_vk_uma_can_direct_read(true, true, noncoherent_uma, 256, FLAG_HOST_VISIBLE, FLAG_HOST_COHERENT, FLAG_HOST_CACHED)) {
        return 10;
    }

    return 0;
}
