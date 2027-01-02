#pragma once

#include "expert_index.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>

struct llama_model;

namespace portable_moe {

enum class VulkanMode { disabled, fused, overlap };

enum class TrimLevel {
    moderate, // release idle scratch/hints + Vulkan overlap wave and keep <= 50% cache bytes
    low,      // release idle scratch/hints + Vulkan staging and keep <= 25% cache bytes
    critical, // full reclaim: release all evictable cache slots, scratch, hints, and Vulkan staging
};

struct TrimStats {
    size_t bytes_before     = 0; // total allocated CPU + Vulkan bytes before trim
    size_t bytes_after      = 0; // total allocated CPU + Vulkan bytes after trim
    size_t reclaimed_bytes  = 0; // bytes_before - bytes_after
    size_t cpu_reclaimed    = 0; // CPU cache slots + scratch + hint bytes freed
    size_t vulkan_reclaimed = 0; // Vulkan staging / wave bytes freed
    size_t slots_evicted    = 0; // resident cache slots evicted
    size_t scratch_released = 0; // transient scratch/hint buffers released
    size_t slots_remaining  = 0; // resident cache slots remaining allocated
};

struct ProviderOptions {
    size_t cache_mib = 512;   // all resident, transient and speculative expert buffers
    size_t readers = 4;       // zero: synchronous demand only
    size_t prefetch_limit = 2;
    bool adaptive = false;
    VulkanMode vulkan = VulkanMode::disabled; // only direct hybrid sessions are eligible
};

struct Counters {
    uint64_t groups = 0, selected = 0, hits = 0, demand = 0;
    uint64_t predictions = 0, useful = 0, errors = 0;
    uint64_t prefill_admitted = 0, prefill_hits = 0;
    uint64_t merged_runs = 0, merged_experts = 0;
    uint64_t reads = 0, fallbacks = 0;
    double wait_us = 0;

    struct Vulkan {
        uint64_t fused = 0, split = 0, early_experts = 0, checks = 0;
        uint64_t declined = 0, errors = 0, submissions = 0, waits = 0, bytes = 0;
        uint64_t zero_copy_dispatches = 0;
        double max_relative_l2 = 0;
    } gpu;
};

// Owns one CPU cache and registrations for a single model. Bind before
// scheduling work and destroy before llama_model_free, after draining contexts.
class Provider {
public:
    Provider(const char * path, const ProviderOptions & options);
    ~Provider();
    Provider(const Provider &) = delete;
    Provider & operator=(const Provider &) = delete;

    size_t bind(const llama_model * model);
    Counters counters() const;
    bool vulkan_zero_copy_enabled() const noexcept;

    // Pressure-reclamation APIs: thread-safe, idempotent, and noexcept.
    size_t    allocated_bytes() const noexcept;
    TrimStats trim_to_bytes(size_t target_bytes) noexcept;
    TrimStats trim_ratio(double keep_ratio) noexcept;
    TrimStats trim(TrimLevel level = TrimLevel::low) noexcept;
    TrimStats reclaim() noexcept;

private:
    struct Data;
    std::unique_ptr<Data> data_;
};

} // namespace portable_moe
