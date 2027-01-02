#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

namespace portable_moe {

// Owns one 64-byte-aligned expert slot buffer. When backed by a Vulkan UMA
// buffer with VK_KHR_buffer_device_address, `gpu_addr` holds its device VA and
// `owner` keeps the VkBuffer, VkDeviceMemory, and VkDevice alive until release.
struct BlockAllocation {
    uint8_t * data = nullptr;
    uint64_t gpu_addr = 0;
    uint64_t device_gen = 0;
    std::shared_ptr<void> owner;

    explicit operator bool() const noexcept { return data != nullptr; }

    void reset() noexcept {
        data = nullptr;
        gpu_addr = 0;
        device_gen = 0;
        owner.reset();
    }
};

struct BlockAllocator {
    virtual ~BlockAllocator() = default;
    virtual BlockAllocation allocate(size_t bytes) noexcept = 0;
};

} // namespace portable_moe
