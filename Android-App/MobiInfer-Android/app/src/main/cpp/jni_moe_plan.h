#pragma once

#if __has_include("common/ram_tier.h")
#include "common/ram_tier.h"
#elif __has_include("ram_tier.h")
#include "ram_tier.h"
#elif __has_include("../../../../../../common/ram_tier.h")
#include "../../../../../../common/ram_tier.h"
#else
#error "ram_tier.h is required"
#endif

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace mobiinfer {

// Aligned with EngineCapabilityArbitrator.HYPEROS_DMABUF_HARD_CAP_MIB (1.5 GiB).
inline constexpr uint64_t kHyperOsDmaBufHardCapMib     = 1536;
inline constexpr uint64_t kHyperOsDmaBufSafeHeadroomMib = 256;
inline constexpr uint64_t kPortableMoeVulkanStagingMib  = 32;

struct StandardMoePlan {
    size_t  cache_mib = 0; // zero keeps the original CPU mmap path
    bool    vulkan    = false;
    RamTier ram_tier  = RamTier::UNKNOWN;
};

struct StandardMoeConstraints {
    // Optional upper bound on expert cache MiB supplied by capability
    // arbitration or session policy (0 = use RamTier ceiling only).
    uint64_t max_cache_mib = 0;

    // Optional per-process DMA-BUF / GPU allocation hard cap in MiB
    // (0 = uncapped unless hyperos_dmabuf_cap is true, which applies
    // kHyperOsDmaBufHardCapMib).
    uint64_t dmabuf_hard_cap_mib = 0;

    // True when HyperOS per-process 1.5 GiB DMA-BUF enforcement is active.
    bool hyperos_dmabuf_cap = false;

    // True when OS/arbitrator reports active low memory (forces clean mmap).
    bool low_memory = false;

    // True when a peer engine stack (ImageGen / TTS) is co-resident.
    bool co_resident = false;
};

enum class StandardMoeTrimLevel : uint8_t {
    moderate = 0,
    low      = 1,
    critical = 2,
};

// Derive the portable MoE trim severity from live MemAvailable, device RamTier,
// and HyperOS DMA-BUF policy. Unreadable MemAvailable (<0) fails safe to critical.
inline StandardMoeTrimLevel resolve_dense_pressure_trim_level(
        int64_t available_mib, uint64_t physical_bytes, bool hyperos_dmabuf_cap) noexcept {
    if (available_mib < 0) {
        return StandardMoeTrimLevel::critical;
    }
    const RamTier tier = ram_tier_from_bytes(physical_bytes);
    const bool constrained = hyperos_dmabuf_cap ||
                             tier == RamTier::UNKNOWN ||
                             tier == RamTier::RAM_LE_6G ||
                             tier == RamTier::RAM_8G;
    const int64_t critical_mib = constrained ? 2048 : 1536;
    const int64_t low_mib      = constrained ? 3072 : 2560;
    if (available_mib < critical_mib) {
        return StandardMoeTrimLevel::critical;
    }
    if (available_mib < low_mib) {
        return StandardMoeTrimLevel::low;
    }
    return StandardMoeTrimLevel::moderate;
}

// A shared-memory mobile GPU draws from system RAM. Count it once. The
// context allowance is a guardrail, not an exact KV size for every graph.
// Physical RAM classification delegates strictly to common/ram_tier.h.
inline StandardMoePlan plan_standard_moe(
        uint64_t physical_mib, int64_t available_mib, uint64_t vulkan_mib,
        uint64_t resident_bytes, int context, size_t experts, size_t expert_bytes,
        size_t lookahead, const StandardMoeConstraints & constraints) {
    constexpr uint64_t mib = 1024ULL * 1024ULL;
    if (!physical_mib || available_mib <= 0 || context <= 0 || !experts || !expert_bytes) {
        return {};
    }

    const uint64_t phys_bytes = (physical_mib > std::numeric_limits<uint64_t>::max() / mib)
        ? std::numeric_limits<uint64_t>::max()
        : physical_mib * mib;
    const RamTier tier = ram_tier_from_bytes(phys_bytes);
    if (constraints.low_memory) {
        return {0, false, tier};
    }

    // Per-RamTier OS/scratch reserve and expert cache ceiling, aligned with
    // moe_memory.h (2560 MiB on <14 GB and 24 GB+, 2048 MiB on 16 GB).
    uint64_t base_reserve_mib = 2560;
    uint64_t tier_cap_mib     = 0;
    switch (tier) {
        case RamTier::UNKNOWN:
        case RamTier::RAM_LE_6G:
            return {0, false, tier};
        case RamTier::RAM_8G:
            base_reserve_mib = 2560;
            tier_cap_mib     = 384;
            break;
        case RamTier::RAM_12G:
            base_reserve_mib = 2560;
            tier_cap_mib     = 768;
            break;
        case RamTier::RAM_16G:
            base_reserve_mib = 2048;
            tier_cap_mib     = 1280;
            break;
        case RamTier::RAM_24G_PLUS:
            base_reserve_mib = 2560;
            tier_cap_mib     = 1280;
            break;
    }

    const uint64_t available = std::min<uint64_t>(physical_mib, static_cast<uint64_t>(available_mib));
    const uint64_t kv_guard_mib = (static_cast<uint64_t>(context) + 7ULL) / 8ULL; // OS, graph, routers and KV
    const uint64_t extra_reserve_mib =
        (constraints.co_resident ? 1024ULL : 0ULL) +
        (constraints.hyperos_dmabuf_cap ? 512ULL : 0ULL);
    const uint64_t reserve = base_reserve_mib + extra_reserve_mib + kv_guard_mib;
    const uint64_t resident = resident_bytes / mib + (resident_bytes % mib != 0 ? 1ULL : 0ULL);
    if (available <= reserve || available - reserve <= resident) {
        return {0, false, tier};
    }

    const uint64_t headroom = available - reserve - resident;
    uint64_t cache_cap = std::min<uint64_t>(physical_mib / 12ULL, tier_cap_mib);
    if (constraints.max_cache_mib > 0) {
        cache_cap = std::min<uint64_t>(cache_cap, constraints.max_cache_mib);
    }
    if (constraints.co_resident) {
        cache_cap /= 2ULL;
    }
    const uint64_t cache = std::min<uint64_t>(headroom, cache_cap);
    if (cache == 0 || cache > std::numeric_limits<size_t>::max()) {
        return {0, false, tier};
    }

    // One scratch layer plus lookahead and at least one occupied slot.
    uint64_t count = 0;
    if (cache > std::numeric_limits<uint64_t>::max() / mib) {
        count = (cache / expert_bytes) * mib;
    } else {
        count = (cache * mib) / expert_bytes;
    }
    if (count <= experts || count - experts <= lookahead) {
        return {0, false, tier};
    }

    const uint64_t half_reserve = reserve / 2ULL;
    bool allow_vulkan = (tier != RamTier::RAM_8G) &&
                        !constraints.co_resident &&
                        vulkan_mib >= resident &&
                        (vulkan_mib - resident) >= half_reserve;

    uint64_t dmabuf_cap = constraints.dmabuf_hard_cap_mib;
    if (constraints.hyperos_dmabuf_cap) {
        // HyperOS 1.5 GiB per-process DMA-BUF cap is a hard OS kill ceiling:
        // an explicit cap may tighten it further, never widen past it.
        dmabuf_cap = (dmabuf_cap > 0)
            ? std::min<uint64_t>(dmabuf_cap, kHyperOsDmaBufHardCapMib)
            : kHyperOsDmaBufHardCapMib;
    }
    if (allow_vulkan && dmabuf_cap > 0) {
        // Vulkan hybrid offload holds resident weights + KV + 32 MiB double-wave
        // staging in DMA-BUF/GPU allocations while leaving system UI headroom.
        const uint64_t overhead =
            kv_guard_mib + kPortableMoeVulkanStagingMib + kHyperOsDmaBufSafeHeadroomMib;
        if (resident > dmabuf_cap || overhead > dmabuf_cap - resident) {
            allow_vulkan = false;
        }
    }

    return {static_cast<size_t>(cache), allow_vulkan, tier};
}

inline StandardMoePlan plan_standard_moe(
        uint64_t physical_mib, int64_t available_mib, uint64_t vulkan_mib,
        uint64_t resident_bytes, int context, size_t experts, size_t expert_bytes,
        size_t lookahead) {
    return plan_standard_moe(
        physical_mib, available_mib, vulkan_mib, resident_bytes,
        context, experts, expert_bytes, lookahead, StandardMoeConstraints{});
}

} // namespace mobiinfer
