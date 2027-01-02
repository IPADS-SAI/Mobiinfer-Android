#pragma once

#include "adapter_select.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace portable_moe {

// A key identifies immutable bytes (the file offset in one model). CPU cache
// pointers alone are not identities: other experts can reuse the same slot.
struct Matrix {
    uint64_t key;
    const void * bytes;
    size_t size;
};

struct Shape {
    uint32_t columns, rows, n;
    bool broadcast;
    bool down_q3 = false; // up and gate stay Q2_K
};

struct Limits {
    uint32_t max_columns, max_rows, max_routed;
    size_t weight_budget = 32u << 20; // divided between two independently owned waves
};

struct Uploads {
    uint64_t bytes = 0, hits = 0, dispatches = 0, submissions = 0, waits = 0;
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

    // Weights are [up[n], gate[n], down[n]], with one shared Q8_K row.
    // For split execution, supply only the ready matrices initially. After
    // the first submit, fill_tail replaces weights with the rest. Output is
    // [ready, tail] order. No borrowed data survives a return or exception.
    bool fused(Shape s, const std::vector<Matrix> & weights, const void * q8, size_t q8_size,
               float * out, size_t out_count, const Overlap * overlap = nullptr);

private:
    struct State;
    std::unique_ptr<State> p;
};

} // namespace portable_moe
