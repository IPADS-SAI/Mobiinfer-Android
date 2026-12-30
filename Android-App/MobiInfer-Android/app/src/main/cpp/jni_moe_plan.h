#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace mobiinfer {

struct StandardMoePlan {
    size_t cache_mib = 0; // zero keeps the original CPU mmap path
    bool vulkan = false;
};

// A shared-memory mobile GPU draws from system RAM. Count it once. The
// context allowance is a guardrail, not an exact KV size for every graph.
inline StandardMoePlan plan_standard_moe(
        uint64_t physical_mib, int64_t available_mib, uint64_t vulkan_mib,
        uint64_t resident_bytes, int context, size_t experts, size_t expert_bytes,
        size_t lookahead) {
    constexpr uint64_t mib = 1024 * 1024;
    if (!physical_mib || available_mib <= 0 || context <= 0 || !experts || !expert_bytes) return {};
    const uint64_t available = std::min(physical_mib, uint64_t(available_mib));
    const uint64_t reserve = 2048 + (uint64_t(context) + 7) / 8; // OS, graph, routers and KV
    const uint64_t resident = resident_bytes / mib + (resident_bytes % mib != 0);
    if (available <= reserve + resident) return {};
    const uint64_t cache = std::min({available - reserve - resident, physical_mib / 12, uint64_t(1280)});
    // One scratch layer plus lookahead and at least one occupied slot.
    const uint64_t count = cache * mib / expert_bytes;
    if (count <= experts || count - experts <= lookahead) return {};
    return {size_t(cache), vulkan_mib >= resident + reserve / 2};
}

} // namespace mobiinfer
