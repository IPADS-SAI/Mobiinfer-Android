#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace portable_moe {

enum class AdapterKind : uint8_t {
    other          = 0,
    integrated_gpu = 1,
    discrete_gpu   = 2,
    virtual_gpu    = 3,
    cpu            = 4,
};

struct AdapterCandidate {
    AdapterKind kind = AdapterKind::other;
    bool has_compute_queue = false;
    bool has_host_visible_device_local = false;
    uint32_t max_workgroup_invocations = 0;
    uint32_t max_workgroup_size_x = 0;
    uint32_t max_workgroup_count_y = 0;
    uint32_t max_shared_memory_size = 0;
    uint32_t max_storage_buffers = 0;
    uint32_t max_push_constants_size = 0;
    uint64_t max_storage_buffer_range = 0;
    uint64_t max_host_visible_heap_bytes = 0;
};

struct AdapterRequirements {
    uint32_t min_workgroup_invocations = 64;
    uint32_t min_workgroup_size_x = 64;
    uint32_t min_workgroup_count_y = 2;
    uint32_t min_shared_memory_size = 1024;
    uint32_t min_storage_buffers = 3;
    uint32_t min_push_constants_size = 12;
    uint64_t min_storage_buffer_range = 0;
    uint64_t min_host_visible_heap_bytes = 0;
};

inline constexpr unsigned kAutoSelectGpu = ~0u;

inline bool adapter_qualifies(const AdapterCandidate & c, const AdapterRequirements & req) noexcept {
    if (c.kind == AdapterKind::cpu || !c.has_compute_queue) return false;
    if (c.max_workgroup_invocations < req.min_workgroup_invocations) return false;
    if (c.max_workgroup_size_x < req.min_workgroup_size_x) return false;
    if (c.max_workgroup_count_y < req.min_workgroup_count_y) return false;
    if (c.max_shared_memory_size < req.min_shared_memory_size) return false;
    if (c.max_storage_buffers < req.min_storage_buffers) return false;
    if (c.max_push_constants_size < req.min_push_constants_size) return false;
    if (c.max_storage_buffer_range < req.min_storage_buffer_range) return false;
    if (c.max_host_visible_heap_bytes < req.min_host_visible_heap_bytes) return false;
    return true;
}

// Select the highest-ranked qualifying Vulkan compute adapter, or validate an
// explicit index when `requested_index != kAutoSelectGpu`. Returns -1 when no
// suitable hardware adapter exists (caller must fall back cleanly to CPU).
inline int select_best_adapter(
        const std::vector<AdapterCandidate> & candidates,
        const AdapterRequirements & req,
        unsigned requested_index = kAutoSelectGpu) noexcept {
    if (candidates.empty()) return -1;
    if (requested_index != kAutoSelectGpu) {
        if (requested_index >= candidates.size()) return -1;
        return adapter_qualifies(candidates[requested_index], req) ? int(requested_index) : -1;
    }
    auto rank_of = [](AdapterKind k) noexcept -> int {
        switch (k) {
            case AdapterKind::discrete_gpu:
            case AdapterKind::integrated_gpu: return 3;
            case AdapterKind::virtual_gpu:    return 2;
            case AdapterKind::other:          return 1;
            case AdapterKind::cpu:            return 0;
        }
        return 0;
    };
    int best = -1;
    int best_rank = -1;
    bool best_local = false;
    uint64_t best_heap = 0;
    for (size_t i = 0; i < candidates.size(); ++i) {
        const auto & c = candidates[i];
        if (!adapter_qualifies(c, req)) continue;
        const int r = rank_of(c.kind);
        const bool better =
            best < 0 ||
            r > best_rank ||
            (r == best_rank && c.has_host_visible_device_local && !best_local) ||
            (r == best_rank && c.has_host_visible_device_local == best_local &&
             c.max_host_visible_heap_bytes > best_heap);
        if (better) {
            best = int(i);
            best_rank = r;
            best_local = c.has_host_visible_device_local;
            best_heap = c.max_host_visible_heap_bytes;
        }
    }
    return best;
}

} // namespace portable_moe
