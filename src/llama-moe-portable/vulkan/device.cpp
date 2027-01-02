#include "device.hpp"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <tuple>
#include <unordered_map>

namespace portable_moe {
namespace {

constexpr uint32_t q2k_code[] =
#include "packed.inc"
;
constexpr uint32_t q3k_code[] =
#include "q3k.inc"
;
constexpr uint32_t q4k_code[] =
#include "q4k.inc"
;
constexpr uint32_t q5k_code[] =
#include "q5k.inc"
;
constexpr uint32_t q6k_code[] =
#include "q6k.inc"
;
constexpr uint32_t q40_code[] =
#include "q40.inc"
;
constexpr uint32_t q2k_bda_code[] =
#include "packed_bda.inc"
;
constexpr uint32_t q3k_bda_code[] =
#include "q3k_bda.inc"
;
constexpr uint32_t q4k_bda_code[] =
#include "q4k_bda.inc"
;
constexpr uint32_t q5k_bda_code[] =
#include "q5k_bda.inc"
;
constexpr uint32_t q6k_bda_code[] =
#include "q6k_bda.inc"
;
constexpr uint32_t q40_bda_code[] =
#include "q40_bda.inc"
;
constexpr uint32_t activate_code[] =
#include "activate.inc"
;
constexpr uint32_t activate_q80_code[] =
#include "activate_q80.inc"
;

constexpr uint32_t block_size = 256;
constexpr uint32_t q8k_bytes = 292;
constexpr uint32_t q80_aligned_bytes = 320; // 8 * (4 + 32 + 4) = 80 uint32 words per 256 elems
constexpr uint32_t max_act_block_bytes = q80_aligned_bytes;
constexpr uint32_t group_size = 64;
constexpr size_t kNumQuants = 6;

uint32_t quant_block_bytes(QuantType q) noexcept {
    switch (q) {
        case QuantType::q2_k: return 84;
        case QuantType::q3_k: return 110;
        case QuantType::q4_k: return 144;
        case QuantType::q5_k: return 176;
        case QuantType::q6_k: return 210;
        case QuantType::q4_0: return 144; // 8 * 18 bytes per 256 elems
    }
    return 0;
}

uint32_t act_block_bytes(QuantType q) noexcept {
    return q == QuantType::q4_0 ? q80_aligned_bytes : q8k_bytes;
}

struct ShaderBlob {
    const uint32_t * words;
    size_t bytes;
};

ShaderBlob quant_shader_blob(QuantType q, bool bda) noexcept {
    if (bda) {
        switch (q) {
            case QuantType::q2_k: return {q2k_bda_code, sizeof(q2k_bda_code)};
            case QuantType::q3_k: return {q3k_bda_code, sizeof(q3k_bda_code)};
            case QuantType::q4_k: return {q4k_bda_code, sizeof(q4k_bda_code)};
            case QuantType::q5_k: return {q5k_bda_code, sizeof(q5k_bda_code)};
            case QuantType::q6_k: return {q6k_bda_code, sizeof(q6k_bda_code)};
            case QuantType::q4_0: return {q40_bda_code, sizeof(q40_bda_code)};
        }
    } else {
        switch (q) {
            case QuantType::q2_k: return {q2k_code, sizeof(q2k_code)};
            case QuantType::q3_k: return {q3k_code, sizeof(q3k_code)};
            case QuantType::q4_k: return {q4k_code, sizeof(q4k_code)};
            case QuantType::q5_k: return {q5k_code, sizeof(q5k_code)};
            case QuantType::q6_k: return {q6k_code, sizeof(q6k_code)};
            case QuantType::q4_0: return {q40_code, sizeof(q40_code)};
        }
    }
    return {nullptr, 0};
}

void check(VkResult result, const char * operation) {
    if (result != VK_SUCCESS) {
        throw std::runtime_error(std::string(operation) + " (" + std::to_string(result) + ")");
    }
}

template<class T>
T info(VkStructureType type) {
    T value{};
    value.sType = type;
    return value;
}

size_t align_up(size_t value, size_t alignment) noexcept {
    if (alignment <= 1) return value;
    return ((value + alignment - 1) / alignment) * alignment;
}

// Choose power-of-two (WIDTH, PARTS) for any blocks >= 1 without collapsing on
// non-power-of-two block counts (e.g. blocks=3 for 768, blocks=6 for 1536).
std::pair<uint32_t, uint32_t> choose_layout(uint32_t blocks) noexcept {
    if (blocks <= 1) return {8, 8};
    if (blocks == 2) return {16, 8};
    if (blocks <= 4) return {32, 8};
    if (blocks <= 8) return {32, 4};
    if (blocks <= 16) return {32, 2};
    return {32, 1};
}

uint32_t groups(uint32_t columns, uint32_t rows) noexcept {
    const auto [width, parts] = choose_layout(columns / block_size);
    (void) parts;
    return (rows * width + group_size - 1) / group_size;
}

struct Params {
    uint32_t rows, xstride, n;
};

struct Buffer {
    VkBuffer handle{};
    VkDeviceMemory memory{};
    void * host = nullptr;
    VkDeviceSize size = 0;
    bool coherent = false;

    void sync(VkDevice device, bool written) const {
        if (coherent || !memory) return;
        const VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, memory, 0, VK_WHOLE_SIZE};
        if (written) check(vkFlushMappedMemoryRanges(device, 1, &range), "flush");
        else check(vkInvalidateMappedMemoryRanges(device, 1, &range), "invalidate");
    }

    void release(VkDevice device) noexcept {
        if (host && memory) vkUnmapMemory(device, memory);
        if (handle) vkDestroyBuffer(device, handle, nullptr);
        if (memory) vkFreeMemory(device, memory, nullptr);
        host = nullptr;
        handle = VK_NULL_HANDLE;
        memory = VK_NULL_HANDLE;
        size = 0;
        coherent = false;
    }
};

struct Slot {
    uint64_t key = 0;
    uint64_t stamp = 0;
};

struct RecordKey {
    uint32_t n = 0, columns = 0, rows = 0;
    QuantType up_type = QuantType::q2_k, down_type = QuantType::q2_k;
    bool use_bda = false;

    bool operator<(const RecordKey & o) const noexcept {
        return std::tie(n, columns, rows, up_type, down_type, use_bda) <
               std::tie(o.n, o.columns, o.rows, o.up_type, o.down_type, o.use_bda);
    }
};

// Shared device lifetime handle so Cache blocks allocated from UMA BDA memory
// can safely outlive VulkanDot teardown/reclaim without use-after-free.
struct DeviceCore {
    VkInstance instance{};
    VkDevice device{};
    VkPhysicalDeviceProperties props{};
    VkPhysicalDeviceMemoryProperties mem{};
    PFN_vkGetBufferDeviceAddress pfn_get_bda = nullptr;
    uint32_t bda_mem_type = UINT32_MAX;
    uint64_t device_gen = 0;
    bool bda_ok = false;
    std::mutex alloc_mu;

    ~DeviceCore() {
        if (device) {
            vkDeviceWaitIdle(device);
            vkDestroyDevice(device, nullptr);
        }
        if (instance) {
            vkDestroyInstance(instance, nullptr);
        }
    }
};

std::atomic<uint64_t> g_next_device_gen{1};

struct UmaBlockHolder {
    std::shared_ptr<DeviceCore> core;
    VkBuffer buffer{};
    VkDeviceMemory memory{};
    void * host = nullptr;

    ~UmaBlockHolder() {
        if (!core || !core->device) return;
        std::lock_guard<std::mutex> lock(core->alloc_mu);
        if (host && memory) vkUnmapMemory(core->device, memory);
        if (buffer) vkDestroyBuffer(core->device, buffer, nullptr);
        if (memory) vkFreeMemory(core->device, memory, nullptr);
    }
};

class UmaBlockAllocator final : public BlockAllocator {
    std::shared_ptr<DeviceCore> core_;

public:
    explicit UmaBlockAllocator(std::shared_ptr<DeviceCore> core) noexcept
        : core_(std::move(core)) {}

    BlockAllocation allocate(size_t bytes) noexcept override {
        BlockAllocation out{};
        if (!core_ || !core_->bda_ok || !core_->device || !core_->pfn_get_bda ||
            !bytes || bytes > core_->props.limits.maxStorageBufferRange) {
            return out;
        }
        try {
            auto holder = std::make_shared<UmaBlockHolder>();
            holder->core = core_;
            std::lock_guard<std::mutex> lock(core_->alloc_mu);

            auto create = info<VkBufferCreateInfo>(VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO);
            create.size = bytes;
            create.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
            if (vkCreateBuffer(core_->device, &create, nullptr, &holder->buffer) != VK_SUCCESS) {
                return out;
            }
            VkMemoryRequirements req{};
            vkGetBufferMemoryRequirements(core_->device, holder->buffer, &req);

            uint32_t chosen = UINT32_MAX;
            if (core_->bda_mem_type < core_->mem.memoryTypeCount &&
                (req.memoryTypeBits & (1u << core_->bda_mem_type)) &&
                req.size <= core_->mem.memoryHeaps[core_->mem.memoryTypes[core_->bda_mem_type].heapIndex].size) {
                chosen = core_->bda_mem_type;
            } else {
                for (uint32_t i = 0; i < core_->mem.memoryTypeCount; ++i) {
                    const auto & t = core_->mem.memoryTypes[i];
                    const auto f = t.propertyFlags;
                    constexpr VkMemoryPropertyFlags kUmaFlags =
                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                        VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
                    if ((req.memoryTypeBits & (1u << i)) && ((f & kUmaFlags) == kUmaFlags) &&
                        !(f & VK_MEMORY_PROPERTY_PROTECTED_BIT) &&
                        req.size <= core_->mem.memoryHeaps[t.heapIndex].size) {
                        chosen = i;
                        break;
                    }
                }
            }
            if (chosen == UINT32_MAX) return out;

            auto flags_info = info<VkMemoryAllocateFlagsInfo>(VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO);
            flags_info.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
            auto ai = info<VkMemoryAllocateInfo>(VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO);
            ai.pNext = &flags_info;
            ai.allocationSize = req.size;
            ai.memoryTypeIndex = chosen;
            if (vkAllocateMemory(core_->device, &ai, nullptr, &holder->memory) != VK_SUCCESS) {
                return out;
            }
            if (vkBindBufferMemory(core_->device, holder->buffer, holder->memory, 0) != VK_SUCCESS) {
                return out;
            }
            if (vkMapMemory(core_->device, holder->memory, 0, VK_WHOLE_SIZE, 0, &holder->host) != VK_SUCCESS ||
                !holder->host) {
                return out;
            }
            auto bdai = info<VkBufferDeviceAddressInfo>(VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO);
            bdai.buffer = holder->buffer;
            const uint64_t addr = core_->pfn_get_bda(core_->device, &bdai);
            if (!addr) return out;

            out.data = static_cast<uint8_t *>(holder->host);
            out.gpu_addr = addr;
            out.device_gen = core_->device_gen;
            out.owner = std::move(holder);
            return out;
        } catch (...) {
            return {};
        }
    }
};

// The two waves share immutable pipelines, but never buffers, mappings or
// command recordings. In particular, flushing the tail cannot affect wave A.
struct Wave {
    Buffer weights, addrs, input, intermediate, quantized, output;
    size_t addrs_down_offset = 0;
    std::array<VkDescriptorSet, 3> sets_v10{};
    std::array<VkDescriptorSet, 3> sets_bda{};
    std::map<RecordKey, VkCommandBuffer> recordings;
    size_t stride = 0, down_stride = 0;
    uint64_t stamp = 0;
    std::vector<Slot> slots;
    std::unordered_map<uint64_t, size_t> slot_map;

    size_t allocated_bytes() const noexcept {
        return size_t(weights.size) + size_t(addrs.size) + size_t(input.size) +
               size_t(intermediate.size) + size_t(quantized.size) + size_t(output.size);
    }

    void release(VkDevice device, VkDescriptorPool pool = VK_NULL_HANDLE,
                 VkCommandPool cmd_pool = VK_NULL_HANDLE) noexcept {
        if (device && cmd_pool) {
            for (auto & kv : recordings) {
                if (kv.second) vkFreeCommandBuffers(device, cmd_pool, 1, &kv.second);
            }
        }
        recordings.clear();
        if (device && pool) {
            for (auto & s : sets_v10) {
                if (s) {
                    vkFreeDescriptorSets(device, pool, 1, &s);
                    s = VK_NULL_HANDLE;
                }
            }
            for (auto & s : sets_bda) {
                if (s) {
                    vkFreeDescriptorSets(device, pool, 1, &s);
                    s = VK_NULL_HANDLE;
                }
            }
        } else {
            sets_v10 = {};
            sets_bda = {};
        }
        for (auto * b : {&weights, &addrs, &input, &intermediate, &quantized, &output}) b->release(device);
        addrs_down_offset = 0;
        slots.clear();
        slot_map.clear();
        stride = 0;
        down_stride = 0;
        stamp = 0;
    }
};

} // namespace

struct VulkanDot::State {
    std::shared_ptr<DeviceCore> core;
    std::shared_ptr<BlockAllocator> allocator;
    VkQueue queue{};
    VkDescriptorSetLayout set_layout{};
    VkDescriptorPool pool{};
    VkPipelineLayout layout{};
    VkCommandPool cmd_pool{};
    VkFence fence{};
    std::array<VkShaderModule, kNumQuants> mods_v10{};
    std::array<VkShaderModule, kNumQuants> mods_bda{};
    VkShaderModule activation{}, activation_q80{};
    VkPipeline activate{}, activate_q80{};
    std::map<std::tuple<uint32_t, QuantType, bool>, VkPipeline> kernels;
    Limits limits{};
    Uploads counter{};
    Wave normal, early;
    bool has_early = false, early_disabled = false;

    VkDevice dev() const noexcept { return core ? core->device : VK_NULL_HANDLE; }

    ~State() {
        VkDevice d = dev();
        if (d) {
            vkDeviceWaitIdle(d);
            if (fence) vkDestroyFence(d, fence, nullptr);
            if (cmd_pool) vkDestroyCommandPool(d, cmd_pool, nullptr);
            for (const auto & entry : kernels) {
                if (entry.second) vkDestroyPipeline(d, entry.second, nullptr);
            }
            if (activate) vkDestroyPipeline(d, activate, nullptr);
            if (activate_q80) vkDestroyPipeline(d, activate_q80, nullptr);
            if (activation) vkDestroyShaderModule(d, activation, nullptr);
            if (activation_q80) vkDestroyShaderModule(d, activation_q80, nullptr);
            for (auto m : mods_v10) if (m) vkDestroyShaderModule(d, m, nullptr);
            for (auto m : mods_bda) if (m) vkDestroyShaderModule(d, m, nullptr);
            if (layout) vkDestroyPipelineLayout(d, layout, nullptr);
            if (pool) vkDestroyDescriptorPool(d, pool, nullptr);
            if (set_layout) vkDestroyDescriptorSetLayout(d, set_layout, nullptr);
            normal.release(d);
            early.release(d);
        }
        allocator.reset();
        core.reset();
    }

    void allocate(Buffer & b, size_t size, bool readback = false) {
        if (!size || size > core->props.limits.maxStorageBufferRange) throw std::runtime_error("storage range");
        auto create = info<VkBufferCreateInfo>(VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO);
        create.size = size;
        create.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        check(vkCreateBuffer(dev(), &create, nullptr, &b.handle), "buffer");
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(dev(), b.handle, &req);
        auto allocation = info<VkMemoryAllocateInfo>(VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO);
        allocation.allocationSize = req.size;
        int best = -1;
        for (uint32_t i = 0; i < core->mem.memoryTypeCount; ++i) {
            const auto & type = core->mem.memoryTypes[i];
            const auto flags = type.propertyFlags;
            if (!(req.memoryTypeBits & (1u << i)) || !(flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) ||
                (flags & VK_MEMORY_PROPERTY_PROTECTED_BIT) || req.size > core->mem.memoryHeaps[type.heapIndex].size) {
                continue;
            }
            const bool coherent = (flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
            const bool cached = (flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0;
            const bool local = (flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
            const bool preferred = readback ? cached : local;
            // Tie-break in favor of HOST_CACHED when coherent+local (UMA flags=15).
            const int score = 4 * int(preferred) + 2 * int(coherent) + int(cached && local);
            if (score > best) {
                best = score;
                allocation.memoryTypeIndex = i;
                b.coherent = coherent;
            }
        }
        if (best < 0) throw std::runtime_error("host-visible storage unavailable");
        check(vkAllocateMemory(dev(), &allocation, nullptr, &b.memory), "allocate");
        check(vkBindBufferMemory(dev(), b.handle, b.memory, 0), "bind");
        void * mapped = nullptr;
        check(vkMapMemory(dev(), b.memory, 0, VK_WHOLE_SIZE, 0, &mapped), "map");
        b.host = mapped;
        b.size = size;
    }

    void write_sets(std::array<VkDescriptorSet, 3> & dst,
                    const VkDescriptorBufferInfo (&infos)[3][3]) {
        auto ai = info<VkDescriptorSetAllocateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO);
        ai.descriptorPool = pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &set_layout;
        for (uint32_t op = 0; op < 3; ++op) {
            if (!dst[op]) {
                check(vkAllocateDescriptorSets(dev(), &ai, &dst[op]), "descriptor set");
            }
            VkWriteDescriptorSet write[3]{};
            for (uint32_t i = 0; i < 3; ++i) {
                write[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                write[i].dstSet = dst[op];
                write[i].dstBinding = i;
                write[i].descriptorCount = 1;
                write[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                write[i].pBufferInfo = &infos[op][i];
            }
            vkUpdateDescriptorSets(dev(), 3, write, 0, nullptr);
        }
    }

    void ensure_v10_staging(Wave & w) {
        if (w.weights.handle) return;
        allocate(w.weights, limits.weight_budget / 2);
        const VkDescriptorBufferInfo infos[3][3] = {
            {{w.weights.handle, 0, w.weights.size}, {w.input.handle, 0, w.input.size}, {w.intermediate.handle, 0, w.intermediate.size}},
            {{w.weights.handle, 0, w.weights.size}, {w.quantized.handle, 0, w.quantized.size}, {w.intermediate.handle, 0, w.intermediate.size}},
            {{w.weights.handle, 0, w.weights.size}, {w.quantized.handle, 0, w.quantized.size}, {w.output.handle, 0, w.output.size}},
        };
        write_sets(w.sets_v10, infos);
    }

    void init_wave(Wave & w) {
        const size_t n = limits.max_routed;
        const size_t max_act = size_t(limits.max_columns / block_size) * max_act_block_bytes;
        const size_t max_inter_act = size_t(limits.max_rows / block_size) * max_act_block_bytes;
        allocate(w.input, 2 * n * sizeof(uint32_t) + max_act);
        allocate(w.intermediate, 2 * n * limits.max_rows * sizeof(float));
        allocate(w.quantized, n * (sizeof(uint32_t) + std::max(max_act, max_inter_act)));
        allocate(w.output, n * limits.max_rows * sizeof(float), true);

        if (core->bda_ok) {
            const size_t align = std::max<size_t>(size_t(core->props.limits.minStorageBufferOffsetAlignment), 256);
            w.addrs_down_offset = align_up(2 * n * sizeof(uint64_t), align);
            const size_t down_bytes = align_up(n * sizeof(uint64_t), align);
            allocate(w.addrs, w.addrs_down_offset + down_bytes);
            const VkDescriptorBufferInfo infos[3][3] = {
                {{w.addrs.handle, 0, w.addrs_down_offset}, {w.input.handle, 0, w.input.size}, {w.intermediate.handle, 0, w.intermediate.size}},
                {{w.addrs.handle, 0, w.addrs_down_offset}, {w.quantized.handle, 0, w.quantized.size}, {w.intermediate.handle, 0, w.intermediate.size}},
                {{w.addrs.handle, w.addrs_down_offset, down_bytes}, {w.quantized.handle, 0, w.quantized.size}, {w.output.handle, 0, w.output.size}},
            };
            write_sets(w.sets_bda, infos);
        } else {
            ensure_v10_staging(w);
        }
    }

    VkShaderModule make_module(const uint32_t * code, size_t size) const {
        VkShaderModule result{};
        auto shader = info<VkShaderModuleCreateInfo>(VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO);
        shader.codeSize = size;
        shader.pCode = code;
        check(vkCreateShaderModule(dev(), &shader, nullptr, &result), "shader");
        return result;
    }

    VkPipeline activate_pipeline(bool q8_0) {
        auto & pipe = q8_0 ? activate_q80 : activate;
        if (pipe) return pipe;
        auto & mod = q8_0 ? activation_q80 : activation;
        if (!mod) {
            mod = q8_0 ? make_module(activate_q80_code, sizeof(activate_q80_code))
                       : make_module(activate_code, sizeof(activate_code));
        }
        auto pi = info<VkComputePipelineCreateInfo>(VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO);
        pi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        pi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pi.stage.module = mod;
        pi.stage.pName = "main";
        pi.layout = layout;
        check(vkCreateComputePipelines(dev(), VK_NULL_HANDLE, 1, &pi, nullptr, &pipe), "activate pipeline");
        return pipe;
    }

    VkPipeline dot_pipeline(uint32_t columns, QuantType qt, bool use_bda) {
        const uint32_t blocks = columns / block_size;
        const auto key = std::make_tuple(blocks, qt, use_bda);
        auto & pipe = kernels[key];
        if (pipe) return pipe;
        auto & mod = (use_bda ? mods_bda : mods_v10)[size_t(qt)];
        if (!mod) {
            const auto blob = quant_shader_blob(qt, use_bda);
            if (!blob.words) throw std::invalid_argument("unsupported Vulkan quant type");
            mod = make_module(blob.words, blob.bytes);
        }
        const auto [width, parts] = choose_layout(blocks);
        const VkSpecializationMapEntry entries[] = {{0, 0, 4}, {1, 4, 4}, {2, 8, 4}};
        const uint32_t values[] = {width, blocks, parts};
        const VkSpecializationInfo spec{3, entries, sizeof(values), values};
        auto pi = info<VkComputePipelineCreateInfo>(VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO);
        pi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        pi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pi.stage.module = mod;
        pi.stage.pName = "main";
        pi.stage.pSpecializationInfo = &spec;
        pi.layout = layout;
        check(vkCreateComputePipelines(dev(), VK_NULL_HANDLE, 1, &pi, nullptr, &pipe), "dot pipeline");
        return pipe;
    }

    void init(Limits lim, unsigned index) {
        const auto valid_extent = [](uint32_t extent) {
            return extent && extent <= 65536 && extent % block_size == 0;
        };
        if (!valid_extent(lim.max_columns) || !valid_extent(lim.max_rows) ||
            !lim.max_routed || lim.max_routed > 256 || lim.weight_budget < 2) {
            throw std::invalid_argument("invalid Vulkan expert capacity");
        }
        limits = lim;
        core = std::make_shared<DeviceCore>();
        core->device_gen = g_next_device_gen.fetch_add(1, std::memory_order_relaxed);

        // Request Vulkan 1.2 if loader supports it (resolved dynamically for Android minSdk=24).
        uint32_t loader_version = VK_API_VERSION_1_0;
        auto pfn_enum_ver = reinterpret_cast<PFN_vkEnumerateInstanceVersion>(
            vkGetInstanceProcAddr(nullptr, "vkEnumerateInstanceVersion"));
        if (pfn_enum_ver && pfn_enum_ver(&loader_version) != VK_SUCCESS) {
            loader_version = VK_API_VERSION_1_0;
        }
        const uint32_t requested_api = loader_version >= VK_API_VERSION_1_2 ? VK_API_VERSION_1_2 : VK_API_VERSION_1_0;
        auto app = info<VkApplicationInfo>(VK_STRUCTURE_TYPE_APPLICATION_INFO);
        app.apiVersion = requested_api;
        auto ic = info<VkInstanceCreateInfo>(VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO);
        ic.pApplicationInfo = &app;
        if (vkCreateInstance(&ic, nullptr, &core->instance) != VK_SUCCESS) {
            app.apiVersion = VK_API_VERSION_1_0;
            check(vkCreateInstance(&ic, nullptr, &core->instance), "instance");
        }

        uint32_t n = 0;
        check(vkEnumeratePhysicalDevices(core->instance, &n, nullptr), "adapter count");
        if (n == 0) throw std::runtime_error("no Vulkan adapters");
        std::vector<VkPhysicalDevice> adapters(n);
        const VkResult enum_res = vkEnumeratePhysicalDevices(core->instance, &n, adapters.data());
        if (enum_res != VK_SUCCESS && enum_res != VK_INCOMPLETE) {
            check(enum_res, "adapter list");
        }
        adapters.resize(n);
        if (adapters.empty()) throw std::runtime_error("Vulkan adapter removed");

        const size_t n_routed = lim.max_routed;
        const size_t max_act = size_t(lim.max_columns / block_size) * max_act_block_bytes;
        const size_t max_inter_act = size_t(lim.max_rows / block_size) * max_act_block_bytes;
        const size_t weight_bytes = lim.weight_budget / 2;
        const size_t input_bytes = 2 * n_routed * sizeof(uint32_t) + max_act;
        const size_t inter_bytes = 2 * n_routed * lim.max_rows * sizeof(float);
        const size_t quant_bytes = n_routed * (sizeof(uint32_t) + std::max(max_act, max_inter_act));
        const size_t out_bytes = n_routed * lim.max_rows * sizeof(float);
        auto sat_add = [](uint64_t a, uint64_t b) noexcept {
            return a > UINT64_MAX - b ? UINT64_MAX : a + b;
        };
        const uint64_t max_single_buf = uint64_t(std::max({weight_bytes, input_bytes, inter_bytes, quant_bytes, out_bytes}));
        const uint64_t total_wave_bytes = sat_add(
            sat_add(sat_add(uint64_t(weight_bytes), uint64_t(input_bytes)), uint64_t(inter_bytes)),
            sat_add(uint64_t(quant_bytes), uint64_t(out_bytes)));

        AdapterRequirements req{};
        req.min_workgroup_invocations = group_size;
        req.min_workgroup_size_x = group_size;
        req.min_workgroup_count_y = 2 * lim.max_routed;
        req.min_shared_memory_size = 1024;
        req.min_storage_buffers = 3;
        req.min_push_constants_size = sizeof(Params);
        req.min_storage_buffer_range = max_single_buf;
        req.min_host_visible_heap_bytes = total_wave_bytes;

        auto map_kind = [](VkPhysicalDeviceType t) noexcept -> AdapterKind {
            switch (t) {
                case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return AdapterKind::integrated_gpu;
                case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:   return AdapterKind::discrete_gpu;
                case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:    return AdapterKind::virtual_gpu;
                case VK_PHYSICAL_DEVICE_TYPE_CPU:            return AdapterKind::cpu;
                default:                                     return AdapterKind::other;
            }
        };

        std::vector<AdapterCandidate> candidates;
        candidates.reserve(adapters.size());
        std::vector<uint32_t> compute_families(adapters.size(), UINT32_MAX);
        for (size_t i = 0; i < adapters.size(); ++i) {
            VkPhysicalDeviceProperties p_i{};
            VkPhysicalDeviceMemoryProperties m_i{};
            vkGetPhysicalDeviceProperties(adapters[i], &p_i);
            vkGetPhysicalDeviceMemoryProperties(adapters[i], &m_i);

            uint32_t qn = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(adapters[i], &qn, nullptr);
            std::vector<VkQueueFamilyProperties> qs(qn);
            if (qn > 0) vkGetPhysicalDeviceQueueFamilyProperties(adapters[i], &qn, qs.data());
            uint32_t fam = UINT32_MAX;
            for (uint32_t f = 0; f < qn; ++f) {
                if (qs[f].queueCount && (qs[f].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
                    fam = f;
                    break;
                }
            }
            compute_families[i] = fam;

            uint64_t max_hv_heap = 0;
            bool has_hv_dl = false;
            for (uint32_t mt = 0; mt < m_i.memoryTypeCount; ++mt) {
                const auto & type = m_i.memoryTypes[mt];
                const auto flags = type.propertyFlags;
                if (!(flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) ||
                    (flags & VK_MEMORY_PROPERTY_PROTECTED_BIT) ||
                    type.heapIndex >= m_i.memoryHeapCount) continue;
                const uint64_t heap_sz = m_i.memoryHeaps[type.heapIndex].size;
                if (heap_sz > max_hv_heap) max_hv_heap = heap_sz;
                if ((flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) && heap_sz >= total_wave_bytes) {
                    has_hv_dl = true;
                }
            }

            AdapterCandidate cand{};
            cand.kind = map_kind(p_i.deviceType);
            cand.has_compute_queue = (fam != UINT32_MAX);
            cand.has_host_visible_device_local = has_hv_dl;
            cand.max_workgroup_invocations = p_i.limits.maxComputeWorkGroupInvocations;
            cand.max_workgroup_size_x = p_i.limits.maxComputeWorkGroupSize[0];
            cand.max_workgroup_count_y = p_i.limits.maxComputeWorkGroupCount[1];
            cand.max_shared_memory_size = p_i.limits.maxComputeSharedMemorySize;
            cand.max_storage_buffers = p_i.limits.maxPerStageDescriptorStorageBuffers;
            cand.max_push_constants_size = p_i.limits.maxPushConstantsSize;
            cand.max_storage_buffer_range = p_i.limits.maxStorageBufferRange;
            cand.max_host_visible_heap_bytes = max_hv_heap;
            candidates.push_back(cand);
        }

        const int chosen = select_best_adapter(candidates, req, index);
        if (chosen < 0) {
            throw std::runtime_error("no suitable Vulkan compute adapter");
        }
        const auto gpu = adapters[size_t(chosen)];
        const uint32_t family = compute_families[size_t(chosen)];
        vkGetPhysicalDeviceProperties(gpu, &core->props);
        vkGetPhysicalDeviceMemoryProperties(gpu, &core->mem);

        // Probe Vulkan 1.2 zero-copy UMA BDA + subgroup shuffle capability.
        bool want_bda = false;
        if (requested_api >= VK_API_VERSION_1_2 && core->props.apiVersion >= VK_API_VERSION_1_2) {
            auto pfn_f2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
                vkGetInstanceProcAddr(core->instance, "vkGetPhysicalDeviceFeatures2"));
            auto pfn_p2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
                vkGetInstanceProcAddr(core->instance, "vkGetPhysicalDeviceProperties2"));
            if (pfn_f2 && pfn_p2) {
                auto bda_feat = info<VkPhysicalDeviceBufferDeviceAddressFeatures>(
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES);
                auto feats2 = info<VkPhysicalDeviceFeatures2>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2);
                feats2.pNext = &bda_feat;
                pfn_f2(gpu, &feats2);

                auto sub_props = info<VkPhysicalDeviceSubgroupProperties>(
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES);
                auto props2 = info<VkPhysicalDeviceProperties2>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2);
                props2.pNext = &sub_props;
                pfn_p2(gpu, &props2);

                const bool subgroup_ok =
                    sub_props.subgroupSize >= 32 &&
                    (sub_props.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0 &&
                    (sub_props.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) != 0;

                uint32_t uma_mt = UINT32_MAX;
                constexpr VkMemoryPropertyFlags kUmaFlags =
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                    VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
                for (uint32_t mt = 0; mt < core->mem.memoryTypeCount; ++mt) {
                    const auto & t = core->mem.memoryTypes[mt];
                    if (((t.propertyFlags & kUmaFlags) == kUmaFlags) &&
                        !(t.propertyFlags & VK_MEMORY_PROPERTY_PROTECTED_BIT) &&
                        t.heapIndex < core->mem.memoryHeapCount &&
                        core->mem.memoryHeaps[t.heapIndex].size >= total_wave_bytes) {
                        uma_mt = mt;
                        break;
                    }
                }
                if (bda_feat.bufferDeviceAddress == VK_TRUE &&
                    feats2.features.shaderInt64 == VK_TRUE &&
                    subgroup_ok && uma_mt != UINT32_MAX) {
                    core->bda_mem_type = uma_mt;
                    want_bda = true;
                }
            }
        }

        const float priority = 1;
        auto qi = info<VkDeviceQueueCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO);
        qi.queueFamilyIndex = family;
        qi.queueCount = 1;
        qi.pQueuePriorities = &priority;
        auto di = info<VkDeviceCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO);
        di.queueCreateInfoCount = 1;
        di.pQueueCreateInfos = &qi;

        VkPhysicalDeviceFeatures enabled_features{};
        enabled_features.shaderInt64 = VK_TRUE;
        auto enable_bda = info<VkPhysicalDeviceBufferDeviceAddressFeatures>(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES);
        enable_bda.bufferDeviceAddress = VK_TRUE;
        if (want_bda) {
            di.pNext = &enable_bda;
            di.pEnabledFeatures = &enabled_features;
            if (vkCreateDevice(gpu, &di, nullptr, &core->device) != VK_SUCCESS) {
                want_bda = false;
                di.pNext = nullptr;
                di.pEnabledFeatures = nullptr;
                check(vkCreateDevice(gpu, &di, nullptr, &core->device), "device");
            }
        } else {
            check(vkCreateDevice(gpu, &di, nullptr, &core->device), "device");
        }

        if (want_bda) {
            core->pfn_get_bda = reinterpret_cast<PFN_vkGetBufferDeviceAddress>(
                vkGetDeviceProcAddr(core->device, "vkGetBufferDeviceAddress"));
            if (core->pfn_get_bda) {
                core->bda_ok = true;
                allocator = std::make_shared<UmaBlockAllocator>(core);
            }
        }

        vkGetDeviceQueue(dev(), family, 0, &queue);

        VkDescriptorSetLayoutBinding bindings[3]{};
        for (uint32_t i = 0; i < 3; ++i) {
            bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        }
        auto ci = info<VkDescriptorSetLayoutCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO);
        ci.bindingCount = 3;
        ci.pBindings = bindings;
        check(vkCreateDescriptorSetLayout(dev(), &ci, nullptr, &set_layout), "descriptor layout");
        const VkDescriptorPoolSize storage{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 36};
        auto dp = info<VkDescriptorPoolCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO);
        dp.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
        dp.maxSets = 12;
        dp.poolSizeCount = 1;
        dp.pPoolSizes = &storage;
        check(vkCreateDescriptorPool(dev(), &dp, nullptr, &pool), "descriptor pool");
        const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Params)};
        auto pl = info<VkPipelineLayoutCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO);
        pl.setLayoutCount = 1;
        pl.pSetLayouts = &set_layout;
        pl.pushConstantRangeCount = 1;
        pl.pPushConstantRanges = &range;
        check(vkCreatePipelineLayout(dev(), &pl, nullptr, &layout), "pipeline layout");
        auto cp = info<VkCommandPoolCreateInfo>(VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO);
        cp.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cp.queueFamilyIndex = family;
        check(vkCreateCommandPool(dev(), &cp, nullptr, &cmd_pool), "command pool");
        const auto fi = info<VkFenceCreateInfo>(VK_STRUCTURE_TYPE_FENCE_CREATE_INFO);
        check(vkCreateFence(dev(), &fi, nullptr, &fence), "fence");
        init_wave(normal);
    }

    bool can_use_bda(const std::vector<Matrix> & matrices, Shape s) const noexcept {
        if (!core->bda_ok || matrices.size() != 3 * s.n) return false;
        const size_t blocks = size_t(s.columns / block_size) * s.rows;
        const size_t up_stride = blocks * quant_block_bytes(s.up_type);
        const size_t down_stride = blocks * quant_block_bytes(s.down_type);
        for (size_t i = 0; i < matrices.size(); ++i) {
            const auto & m = matrices[i];
            if (!m.gpu_addr || m.device_gen != core->device_gen ||
                m.size != (i < 2 * s.n ? up_stride : down_stride)) {
                return false;
            }
        }
        return true;
    }

    bool stage_bda(Wave & w, Shape s, const std::vector<Matrix> & matrices, const void * act, size_t act_size) {
        if (!w.addrs.host) return false;
        auto * ug_addrs = static_cast<uint64_t *>(w.addrs.host);
        auto * dn_addrs = reinterpret_cast<uint64_t *>(static_cast<uint8_t *>(w.addrs.host) + w.addrs_down_offset);
        for (uint32_t i = 0; i < 2 * s.n; ++i) ug_addrs[i] = matrices[i].gpu_addr;
        for (uint32_t i = 0; i < s.n; ++i) dn_addrs[i] = matrices[2 * s.n + i].gpu_addr;
        w.addrs.sync(dev(), true);
        std::memcpy(w.input.host, act, act_size);
        w.input.sync(dev(), true);
        ++counter.zero_copy_dispatches;
        return true;
    }

    // Staging fallback for non-UMA GPUs or callers supplying host-heap pointers.
    // Mixed up/down strides use separate regions so neither projection pads to the other.
    bool stage_v10(Wave & w, Shape s, const std::vector<Matrix> & matrices, const void * act, size_t act_size) {
        ensure_v10_staging(w);
        const size_t blocks = size_t(s.columns / block_size) * s.rows;
        const size_t stride = blocks * quant_block_bytes(s.up_type);
        const size_t down_stride = blocks * quant_block_bytes(s.down_type);
        const bool split_pool = stride != down_stride;
        const size_t denom = 2 * stride + down_stride;
        if (!denom || denom > w.weights.size) return false;
        const size_t capacity = std::min<size_t>(w.weights.size / denom, 256);
        if (matrices.size() != 3 * s.n || s.n > capacity) return false;
        for (size_t i = 0; i < matrices.size(); ++i) {
            if (!matrices[i].bytes || matrices[i].size != (i < 2 * s.n ? stride : down_stride)) return false;
        }
        if (stride != w.stride || down_stride != w.down_stride) {
            w.slots.assign(split_pool ? 3 * capacity : std::min<size_t>(w.weights.size / stride, 768), {});
            w.slot_map.clear();
            w.slot_map.reserve(w.slots.size() * 2);
            w.stride = stride;
            w.down_stride = down_stride;
        }
        // Pin hits before choosing any victim. Later ranks may reuse a key.
        ++w.stamp;
        for (const auto & m : matrices) {
            const auto it = w.slot_map.find(m.key);
            if (it != w.slot_map.end() && w.slots[it->second].stamp) {
                w.slots[it->second].stamp = w.stamp;
            }
        }
        bool dirty = false;
        auto * up = static_cast<uint32_t *>(w.input.host);
        auto * down = static_cast<uint32_t *>(w.quantized.host);
        const size_t split_idx = 2 * capacity;
        for (size_t i = 0; i < matrices.size(); ++i) {
            const auto & m = matrices[i];
            const bool separate = split_pool && i >= 2 * s.n;
            const size_t first_idx = separate ? split_idx : 0;
            const size_t end_idx = (split_pool && !separate) ? split_idx : w.slots.size();
            size_t slot_idx = end_idx;
            const auto it = w.slot_map.find(m.key);
            if (it != w.slot_map.end() && it->second >= first_idx && it->second < end_idx &&
                w.slots[it->second].stamp && w.slots[it->second].key == m.key) {
                slot_idx = it->second;
            }
            const bool miss = (slot_idx == end_idx);
            if (miss) {
                auto pos = std::min_element(w.slots.begin() + first_idx, w.slots.begin() + end_idx,
                    [](const Slot & a, const Slot & b) { return a.stamp < b.stamp; });
                if (pos->stamp == w.stamp) throw std::logic_error("no free Vulkan expert slot");
                slot_idx = size_t(pos - w.slots.begin());
                if (pos->stamp) w.slot_map.erase(pos->key);
            }
            const size_t offset = (separate ? 2 * capacity * stride : 0) + (slot_idx - first_idx) * m.size;
            if (miss) {
                auto * dst = static_cast<uint8_t *>(w.weights.host) + offset;
                std::memcpy(dst, m.bytes, m.size);
                w.slots[slot_idx] = {m.key, w.stamp};
                w.slot_map[m.key] = slot_idx;
                counter.bytes += m.size;
                dirty = true;
            } else {
                ++counter.hits;
            }
            if (i < 2 * s.n) up[i] = uint32_t(offset / 4);
            else down[i - 2 * s.n] = uint32_t(offset / 4);
        }
        if (dirty) w.weights.sync(dev(), true);
        std::memcpy(up + 2 * s.n, act, act_size);
        w.input.sync(dev(), true);
        w.quantized.sync(dev(), true);
        return true;
    }

    void submit(Wave & w, Shape s, bool use_bda, VkFence done) {
        const RecordKey rkey{s.n, s.columns, s.rows, s.up_type, s.down_type, use_bda};
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        const auto it = w.recordings.find(rkey);
        if (it != w.recordings.end()) {
            cmd = it->second;
        } else {
            auto ca = info<VkCommandBufferAllocateInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO);
            ca.commandPool = cmd_pool;
            ca.commandBufferCount = 1;
            check(vkAllocateCommandBuffers(dev(), &ca, &cmd), "command buffer");
            struct CmdGuard {
                VkDevice device;
                VkCommandPool pool;
                VkCommandBuffer handle;
                ~CmdGuard() { if (handle) vkFreeCommandBuffers(device, pool, 1, &handle); }
            } guard{dev(), cmd_pool, cmd};
            const auto & sets = use_bda ? w.sets_bda : w.sets_v10;
            const auto dispatch = [&](uint32_t op, VkPipeline pipe, Params params, uint32_t x) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &sets[op], 0, nullptr);
                vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(params), &params);
                vkCmdDispatch(cmd, x, params.n, 1);
                auto b = info<VkMemoryBarrier>(VK_STRUCTURE_TYPE_MEMORY_BARRIER);
                b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                b.dstAccessMask = op == 2 ? VK_ACCESS_HOST_READ_BIT : VK_ACCESS_SHADER_READ_BIT;
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    op == 2 ? VK_PIPELINE_STAGE_HOST_BIT : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0, 1, &b, 0, nullptr, 0, nullptr);
            };
            const auto begin = info<VkCommandBufferBeginInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO);
            check(vkBeginCommandBuffer(cmd, &begin), "begin command buffer");
            const uint32_t act_hdr_words = use_bda ? 0u : s.n;
            const uint32_t down_xstride = (s.rows / block_size) * (act_block_bytes(s.down_type) / 4);
            dispatch(0, dot_pipeline(s.columns, s.up_type, use_bda), {s.rows, 0, 2 * s.n}, groups(s.columns, s.rows));
            dispatch(1, activate_pipeline(s.down_type == QuantType::q4_0), {s.rows, act_hdr_words, s.n}, s.rows / block_size);
            dispatch(2, dot_pipeline(s.rows, s.down_type, use_bda), {s.columns, down_xstride, s.n}, groups(s.rows, s.columns));
            check(vkEndCommandBuffer(cmd), "end command buffer");
            w.recordings.emplace(rkey, cmd);
            guard.handle = VK_NULL_HANDLE;
        }
        auto si = info<VkSubmitInfo>(VK_STRUCTURE_TYPE_SUBMIT_INFO);
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        check(vkQueueSubmit(queue, 1, &si, done), "submit");
        ++counter.submissions;
        counter.dispatches += 3;
    }
};

VulkanDot::VulkanDot(Limits limits, unsigned index) : p(new State) {
    p->init(limits, index);
}
VulkanDot::~VulkanDot() = default;

std::string VulkanDot::description() const {
    return std::string(p->core->props.deviceName) +
           (p->core->bda_ok ? " UMA zero-copy BDA (Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/Q4_0)"
                            : " staged (Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/Q4_0), staging bytes/wave=" +
                              std::to_string(p->normal.weights.size));
}

Uploads VulkanDot::stats() const {
    return p->counter;
}

size_t VulkanDot::allocated_bytes() const noexcept {
    if (!p) return 0;
    return p->normal.allocated_bytes() + p->early.allocated_bytes();
}

bool VulkanDot::zero_copy_enabled() const noexcept {
    return p && p->core && p->core->bda_ok;
}

uint64_t VulkanDot::device_gen() const noexcept {
    return (p && p->core) ? p->core->device_gen : 0;
}

std::shared_ptr<BlockAllocator> VulkanDot::block_allocator() const noexcept {
    return p ? p->allocator : nullptr;
}

size_t VulkanDot::release_overlap() noexcept {
    if (!p || !p->dev() || !p->has_early) return 0;
    const size_t before = p->early.allocated_bytes();
    if (p->queue) vkQueueWaitIdle(p->queue);
    p->early.release(p->dev(), p->pool, p->cmd_pool);
    p->has_early = false;
    return before;
}

bool VulkanDot::prepare_overlap(uint32_t routed) {
    if (routed < 2 || routed > p->limits.max_routed || p->early_disabled) return false;
    if (!p->has_early) {
        try {
            p->init_wave(p->early);
            p->has_early = true;
        } catch (const std::exception &) {
            p->early.release(p->dev(), p->pool, p->cmd_pool);
            p->early_disabled = true;
            return false;
        }
    }
    return true;
}

bool VulkanDot::fused(Shape s, const std::vector<Matrix> & weights, const void * act, size_t act_size,
                      float * out, size_t count, const Overlap * overlap) {
    auto & d = *p;
    const auto size_limit = std::min(d.limits.max_rows, d.limits.max_columns);
    const auto max_x = d.core->props.limits.maxComputeWorkGroupCount[0];
    const size_t expected_act = size_t(s.columns / block_size) * act_block_bytes(s.up_type);
    if (!s.broadcast || !s.n || s.n > d.limits.max_routed || !s.columns || !s.rows ||
        s.rows % block_size || s.columns % block_size || s.rows > size_limit || s.columns > size_limit ||
        groups(s.columns, s.rows) > max_x || groups(s.rows, s.columns) > max_x ||
        !out || !act || count < size_t(s.n) * s.columns || act_size != expected_act) {
        return false;
    }
    // A rejected tail, failed driver call or throwing fill callback must not
    // let the next call overwrite buffers still referenced by the first wave.
    struct Drain {
        VkQueue active{};
        ~Drain() { if (active) vkQueueWaitIdle(active); }
    } drain;
    const uint32_t ready = overlap ? overlap->ready : 0;
    if (overlap) {
        if (!d.has_early || !ready || ready >= s.n || !overlap->fill_tail) return false;
        const Shape first{s.columns, s.rows, ready, true, s.up_type, s.down_type};
        const bool first_bda = d.can_use_bda(weights, first);
        const bool staged = first_bda
            ? d.stage_bda(d.early, first, weights, act, act_size)
            : d.stage_v10(d.early, first, weights, act, act_size);
        if (!staged) return false;
        d.submit(d.early, first, first_bda, VK_NULL_HANDLE);
        drain.active = d.queue;
        overlap->fill_tail();
        s.n -= ready;
    }
    const bool tail_bda = d.can_use_bda(weights, s);
    const bool staged = tail_bda
        ? d.stage_bda(d.normal, s, weights, act, act_size)
        : d.stage_v10(d.normal, s, weights, act, act_size);
    if (!staged) return false;
    check(vkResetFences(d.dev(), 1, &d.fence), "reset fence");
    d.submit(d.normal, s, tail_bda, d.fence);
    drain.active = d.queue;
    // One trailing fence covers all earlier submissions to this queue.
    check(vkWaitForFences(d.dev(), 1, &d.fence, VK_TRUE, UINT64_MAX), "expert fence");
    drain.active = VK_NULL_HANDLE;
    ++d.counter.waits;
    d.normal.output.sync(d.dev(), false);
    if (ready) {
        d.early.output.sync(d.dev(), false);
        const size_t elements = size_t(s.columns) * ready;
        std::memcpy(out, d.early.output.host, elements * sizeof(float));
        out += elements;
    }
    std::memcpy(out, d.normal.output.host, size_t(s.columns) * s.n * sizeof(float));
    return true;
}

} // namespace portable_moe
