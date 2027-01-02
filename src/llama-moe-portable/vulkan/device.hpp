#pragma once

#include "../block_pool.hpp"
#include "adapter_select.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace portable_moe {

enum class QuantType : uint8_t {
    q2_k = 0,
    q3_k = 1,
    q4_k = 2,
    q5_k = 3,
    q6_k = 4,
    q4_0 = 5,
};

// A key identifies immutable bytes (the file offset in one model). CPU cache
// pointers alone are not identities: other experts can reuse the same slot.
// When `gpu_addr != 0` and `device_gen` matches the active VulkanDot device,
// execution reads the expert directly from UMA memory with zero staging copies.
struct Matrix {
    uint64_t key = 0;
    const void * bytes = nullptr;
    size_t size = 0;
    uint64_t gpu_addr = 0;
    uint64_t device_gen = 0;
};

struct Shape {
    uint32_t columns = 0, rows = 0, n = 0;
    bool broadcast = true;
    QuantType up_type = QuantType::q2_k;
    QuantType down_type = QuantType::q2_k;
};

struct Limits {
    uint32_t max_columns, max_rows, max_routed;
    size_t weight_budget = 32u << 20; // divided between two independently owned waves (staging fallback)
};

struct Uploads {
    uint64_t bytes = 0, hits = 0, dispatches = 0, submissions = 0, waits = 0;
    uint64_t zero_copy_dispatches = 0;
};

struct Overlap {
    uint32_t ready;
    std::function<void()> fill_tail;
};

// One serialized caller per provider. Unsupported inputs return false. A
// driver error throws, so the owning provider can disable this accelerator.
class VulkanDot {
public:
    explicit VulkanDot(Limits limits, unsigned gpu_index = kAutoSelectGpu);
    ~VulkanDot();

    std::string description() const;
    Uploads stats() const;
    size_t allocated_bytes() const noexcept;
    size_t release_overlap() noexcept;
    bool prepare_overlap(uint32_t routed);

    bool zero_copy_enabled() const noexcept;
    uint64_t device_gen() const noexcept;
    std::shared_ptr<BlockAllocator> block_allocator() const noexcept;

    // Weights are [up[n], gate[n], down[n]], with one shared quantized row
    // (Q8_K for K-quants, aligned Q8_0 for Q4_0).
    // For split execution, supply only the ready matrices initially. After
    // the first submit, fill_tail replaces weights with the rest. Output is
    // [ready, tail] order. No borrowed data survives a return or exception.
    bool fused(Shape s, const std::vector<Matrix> & weights, const void * act, size_t act_size,
               float * out, size_t out_count, const Overlap * overlap = nullptr);

private:
    struct State;
    std::unique_ptr<State> p;
};

} // namespace portable_moe
