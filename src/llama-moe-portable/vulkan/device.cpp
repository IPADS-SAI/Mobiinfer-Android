#include "device.hpp"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <map>
#include <stdexcept>

namespace portable_moe {
namespace {

constexpr uint32_t packed_code[] =
#include "packed.inc"
;
constexpr uint32_t q3_code[] =
#include "q3k.inc"
;
constexpr uint32_t activate_code[] =
#include "activate.inc"
;

// Use core Vulkan only. No subgroup size, half arithmetic or dot extension
// is assumed. Q3_K blocks alternate between the two half-word alignments.
constexpr uint32_t block_size = 256;
constexpr uint32_t q2_bytes = 84;
constexpr uint32_t q3_bytes = 110;
constexpr uint32_t q8_bytes = 292;
constexpr uint32_t group_size = 64;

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
        if (coherent) return;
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

struct Recording {
    VkCommandBuffer cmd{};
    uint32_t columns = 0, rows = 0;
    bool down_q3 = false;
};

// The two waves share immutable pipelines, but never buffers, mappings or
// command recordings. In particular, flushing the tail cannot affect wave A.
struct Wave {
    Buffer weights, input, intermediate, quantized, output;
    std::array<VkDescriptorSet, 3> sets{};
    std::vector<Recording> recordings;
    size_t stride = 0, down_stride = 0;
    uint64_t stamp = 0;
    std::vector<Slot> slots;

    size_t allocated_bytes() const noexcept {
        return size_t(weights.size) + size_t(input.size) + size_t(intermediate.size) +
               size_t(quantized.size) + size_t(output.size);
    }

    void release(VkDevice device, VkDescriptorPool pool = VK_NULL_HANDLE,
                 VkCommandPool cmd_pool = VK_NULL_HANDLE) noexcept {
        if (device && cmd_pool) {
            for (auto & r : recordings) {
                if (r.cmd) {
                    vkFreeCommandBuffers(device, cmd_pool, 1, &r.cmd);
                    r.cmd = VK_NULL_HANDLE;
                }
            }
        }
        recordings.clear();
        if (device && pool) {
            for (auto & s : sets) {
                if (s) {
                    vkFreeDescriptorSets(device, pool, 1, &s);
                    s = VK_NULL_HANDLE;
                }
            }
        } else {
            sets = {};
        }
        for (auto * b : {&weights, &input, &intermediate, &quantized, &output}) b->release(device);
        slots.clear();
        stride = 0;
        down_stride = 0;
        stamp = 0;
    }
};

// Power-of-two lane counts partition the 64-thread workgroup. If several
// lanes share one block each block must have the same number of lanes.
uint32_t lane_count(uint32_t blocks) {
    uint32_t width = 32;
    while (width > blocks && (width % blocks || width / blocks > 8)) width /= 2;
    return width;
}

uint32_t groups(uint32_t columns, uint32_t rows) {
    return (rows * lane_count(columns / block_size) + group_size - 1) / group_size;
}

} // namespace

struct VulkanDot::State {
    VkInstance instance{};
    VkPhysicalDeviceProperties props{};
    VkPhysicalDeviceMemoryProperties mem{};
    VkDevice device{};
    VkQueue queue{};
    VkDescriptorSetLayout set_layout{};
    VkDescriptorPool pool{};
    VkPipelineLayout layout{};
    VkCommandPool cmd_pool{};
    VkFence fence{};
    VkShaderModule packed{}, q3{}, activation{};
    VkPipeline activate{};
    std::map<std::pair<uint32_t, bool>, VkPipeline> kernels;
    Limits limits{};
    Uploads counter{};
    Wave normal, early;
    bool has_early = false, early_disabled = false;

    ~State() {
        if (device) {
            vkDeviceWaitIdle(device);
            if (fence) vkDestroyFence(device, fence, nullptr);
            if (cmd_pool) vkDestroyCommandPool(device, cmd_pool, nullptr);
            for (const auto & entry : kernels) {
                if (entry.second) vkDestroyPipeline(device, entry.second, nullptr);
            }
            if (activate) vkDestroyPipeline(device, activate, nullptr);
            if (activation) vkDestroyShaderModule(device, activation, nullptr);
            if (q3) vkDestroyShaderModule(device, q3, nullptr);
            if (packed) vkDestroyShaderModule(device, packed, nullptr);
            if (layout) vkDestroyPipelineLayout(device, layout, nullptr);
            if (pool) vkDestroyDescriptorPool(device, pool, nullptr);
            if (set_layout) vkDestroyDescriptorSetLayout(device, set_layout, nullptr);
            normal.release(device);
            early.release(device);
            vkDestroyDevice(device, nullptr);
        }
        if (instance) vkDestroyInstance(instance, nullptr);
    }

    void allocate(Buffer & b, size_t size, bool readback = false) {
        if (!size || size > props.limits.maxStorageBufferRange) throw std::runtime_error("storage range");
        auto create = info<VkBufferCreateInfo>(VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO);
        create.size = size;
        create.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        check(vkCreateBuffer(device, &create, nullptr, &b.handle), "buffer");
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(device, b.handle, &req);
        auto allocation = info<VkMemoryAllocateInfo>(VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO);
        allocation.allocationSize = req.size;
        int best = -1;
        for (uint32_t i = 0; i < mem.memoryTypeCount; ++i) {
            const auto & type = mem.memoryTypes[i];
            const auto flags = type.propertyFlags;
            if (!(req.memoryTypeBits & (1u << i)) || !(flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) ||
                (flags & VK_MEMORY_PROPERTY_PROTECTED_BIT) || req.size > mem.memoryHeaps[type.heapIndex].size) continue;
            const bool coherent = flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            const bool preferred = flags & (readback ? VK_MEMORY_PROPERTY_HOST_CACHED_BIT : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            const int score = 2 * coherent + 3 * preferred;
            if (score > best) {
                best = score;
                allocation.memoryTypeIndex = i;
                b.coherent = coherent;
            }
        }
        if (best < 0) throw std::runtime_error("host-visible storage unavailable");
        check(vkAllocateMemory(device, &allocation, nullptr, &b.memory), "allocate");
        check(vkBindBufferMemory(device, b.handle, b.memory, 0), "bind");
        void * mapped = nullptr;
        check(vkMapMemory(device, b.memory, 0, VK_WHOLE_SIZE, 0, &mapped), "map");
        b.host = mapped;
        b.size = size;
    }

    void init_wave(Wave & w) {
        const size_t n = limits.max_routed;
        const size_t q8 = limits.max_columns / block_size * q8_bytes;
        allocate(w.weights, limits.weight_budget / 2);
        allocate(w.input, 2 * n * sizeof(uint32_t) + q8);
        allocate(w.intermediate, 2 * n * limits.max_rows * sizeof(float));
        allocate(w.quantized, n * (sizeof(uint32_t) + q8));
        allocate(w.output, n * limits.max_rows * sizeof(float), true);
        w.recordings.resize(n + 1);
        const Buffer * bindings[3][3] = {
            {&w.weights, &w.input, &w.intermediate},
            {&w.weights, &w.quantized, &w.intermediate},
            {&w.weights, &w.quantized, &w.output},
        };
        auto ai = info<VkDescriptorSetAllocateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO);
        ai.descriptorPool = pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &set_layout;
        for (uint32_t op = 0; op < 3; ++op) {
            check(vkAllocateDescriptorSets(device, &ai, &w.sets[op]), "descriptor set");
            VkDescriptorBufferInfo bi[3]{};
            VkWriteDescriptorSet write[3]{};
            for (uint32_t i = 0; i < 3; ++i) {
                const auto & b = *bindings[op][i];
                bi[i] = {b.handle, 0, b.size};
                write[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                write[i].dstSet = w.sets[op];
                write[i].dstBinding = i;
                write[i].descriptorCount = 1;
                write[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                write[i].pBufferInfo = &bi[i];
            }
            vkUpdateDescriptorSets(device, 3, write, 0, nullptr);
        }
    }

    VkShaderModule module(const uint32_t * code, size_t size) const {
        VkShaderModule result{};
        auto shader = info<VkShaderModuleCreateInfo>(VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO);
        shader.codeSize = size;
        shader.pCode = code;
        check(vkCreateShaderModule(device, &shader, nullptr, &result), "shader");
        return result;
    }

    VkPipeline pipeline(uint32_t columns, bool use_q3 = false) {
        const auto blocks = columns / block_size;
        auto & pipe = blocks ? kernels[{blocks, use_q3}] : activate;
        if (pipe) return pipe;
        if (use_q3 && !q3) q3 = module(q3_code, sizeof(q3_code));
        const VkSpecializationMapEntry entries[] = {{0, 0, 4}, {1, 4, 4}};
        const uint32_t values[] = {blocks ? lane_count(blocks) : 1, blocks};
        const VkSpecializationInfo spec{2, entries, sizeof(values), values};
        auto pi = info<VkComputePipelineCreateInfo>(VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO);
        pi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        pi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pi.stage.module = use_q3 ? q3 : (blocks ? packed : activation);
        pi.stage.pName = "main";
        pi.stage.pSpecializationInfo = blocks ? &spec : nullptr;
        pi.layout = layout;
        check(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pi, nullptr, &pipe), "pipeline");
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
        auto ic = info<VkInstanceCreateInfo>(VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO);
        check(vkCreateInstance(&ic, nullptr, &instance), "instance");
        uint32_t n = 0;
        check(vkEnumeratePhysicalDevices(instance, &n, nullptr), "adapter count");
        if (n == 0) throw std::runtime_error("no Vulkan adapters");
        std::vector<VkPhysicalDevice> adapters(n);
        const VkResult enum_res = vkEnumeratePhysicalDevices(instance, &n, adapters.data());
        if (enum_res != VK_SUCCESS && enum_res != VK_INCOMPLETE) {
            check(enum_res, "adapter list");
        }
        adapters.resize(n);
        if (adapters.empty()) throw std::runtime_error("Vulkan adapter removed");

        const size_t n_routed = lim.max_routed;
        const size_t q8 = size_t(lim.max_columns / block_size) * q8_bytes;
        const size_t weight_bytes = lim.weight_budget / 2;
        const size_t input_bytes = 2 * n_routed * sizeof(uint32_t) + q8;
        const size_t inter_bytes = 2 * n_routed * lim.max_rows * sizeof(float);
        const size_t quant_bytes = n_routed * (sizeof(uint32_t) + q8);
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
        vkGetPhysicalDeviceProperties(gpu, &props);
        vkGetPhysicalDeviceMemoryProperties(gpu, &mem);
        const float priority = 1;
        auto qi = info<VkDeviceQueueCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO);
        qi.queueFamilyIndex = family;
        qi.queueCount = 1;
        qi.pQueuePriorities = &priority;
        auto di = info<VkDeviceCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO);
        di.queueCreateInfoCount = 1;
        di.pQueueCreateInfos = &qi;
        check(vkCreateDevice(gpu, &di, nullptr, &device), "device");
        vkGetDeviceQueue(device, family, 0, &queue);
        packed = module(packed_code, sizeof(packed_code));
        activation = module(activate_code, sizeof(activate_code));

        VkDescriptorSetLayoutBinding bindings[3]{};
        for (uint32_t i = 0; i < 3; ++i) {
            bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        }
        auto ci = info<VkDescriptorSetLayoutCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO);
        ci.bindingCount = 3;
        ci.pBindings = bindings;
        check(vkCreateDescriptorSetLayout(device, &ci, nullptr, &set_layout), "descriptor layout");
        const VkDescriptorPoolSize storage{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 18};
        auto dp = info<VkDescriptorPoolCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO);
        dp.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
        dp.maxSets = 6;
        dp.poolSizeCount = 1;
        dp.pPoolSizes = &storage;
        check(vkCreateDescriptorPool(device, &dp, nullptr, &pool), "descriptor pool");
        const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Params)};
        auto pl = info<VkPipelineLayoutCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO);
        pl.setLayoutCount = 1;
        pl.pSetLayouts = &set_layout;
        pl.pushConstantRangeCount = 1;
        pl.pPushConstantRanges = &range;
        check(vkCreatePipelineLayout(device, &pl, nullptr, &layout), "pipeline layout");
        auto cp = info<VkCommandPoolCreateInfo>(VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO);
        cp.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cp.queueFamilyIndex = family;
        check(vkCreateCommandPool(device, &cp, nullptr, &cmd_pool), "command pool");
        const auto fi = info<VkFenceCreateInfo>(VK_STRUCTURE_TYPE_FENCE_CREATE_INFO);
        check(vkCreateFence(device, &fi, nullptr, &fence), "fence");
        init_wave(normal);
    }

    // Q2_K projections share a pool. A Q3_K down projection uses its own
    // stride and region, so up/gate never have to be padded to its size.
    bool stage(Wave & w, Shape s, const std::vector<Matrix> & matrices, const void * q8, size_t q8_size) {
        const auto blocks = size_t(s.columns / block_size) * s.rows;
        const auto stride = blocks * q2_bytes;
        const auto down_stride = blocks * (s.down_q3 ? q3_bytes : q2_bytes);
        const auto capacity = std::min<size_t>(w.weights.size / (2 * stride + down_stride), 256);
        if (matrices.size() != 3 * s.n || s.n > capacity) return false;
        for (size_t i = 0; i < matrices.size(); ++i) {
            if (!matrices[i].bytes || matrices[i].size != (i < 2 * s.n ? stride : down_stride)) return false;
        }
        if (stride != w.stride || down_stride != w.down_stride) {
            w.slots.assign(s.down_q3 ? 3 * capacity : std::min<size_t>(w.weights.size / stride, 768), {});
            w.stride = stride;
            w.down_stride = down_stride;
        }
        // Pin hits before choosing any victim. Later ranks may reuse a key.
        ++w.stamp;
        for (const auto & m : matrices) {
            for (auto & slot : w.slots) {
                if (slot.stamp && slot.key == m.key) slot.stamp = w.stamp;
            }
        }
        bool dirty = false;
        auto * up = static_cast<uint32_t *>(w.input.host);
        auto * down = static_cast<uint32_t *>(w.quantized.host);
        for (size_t i = 0; i < matrices.size(); ++i) {
            const auto & m = matrices[i];
            const bool separate = s.down_q3 && i >= 2 * s.n;
            const auto split = w.slots.begin() + 2 * capacity;
            const auto first = separate ? split : w.slots.begin();
            const auto end = s.down_q3 && !separate ? split : w.slots.end();
            auto pos = std::find_if(first, end, [&](const Slot & a) {
                return a.stamp && a.key == m.key;
            });
            const bool miss = pos == end;
            if (miss) {
                pos = std::min_element(first, end, [](const Slot & a, const Slot & b) {
                    return a.stamp < b.stamp;
                });
                if (pos->stamp == w.stamp) throw std::logic_error("no free Vulkan expert slot");
            }
            const auto offset = (separate ? 2 * capacity * stride : 0) + (pos - first) * m.size;
            if (miss) {
                auto * dst = static_cast<uint8_t *>(w.weights.host) + offset;
                std::memcpy(dst, m.bytes, m.size);
                *pos = {m.key, w.stamp};
                counter.bytes += m.size;
                dirty = true;
            } else {
                ++counter.hits;
            }
            if (i < 2 * s.n) up[i] = uint32_t(offset / 4);
            else down[i - 2 * s.n] = uint32_t(offset / 4);
        }
        if (dirty) w.weights.sync(device, true);
        std::memcpy(up + 2 * s.n, q8, q8_size);
        w.input.sync(device, true);
        w.quantized.sync(device, true);
        return true;
    }

    void submit(Wave & w, Shape s, VkFence done) {
        // Only the dimensions affect the command stream. IDs and offsets are
        // loaded from mapped storage when the command executes.
        auto & record = w.recordings[s.n];
        auto & cmd = record.cmd;
        if (!cmd) {
            auto ca = info<VkCommandBufferAllocateInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO);
            ca.commandPool = cmd_pool;
            ca.commandBufferCount = 1;
            check(vkAllocateCommandBuffers(device, &ca, &cmd), "command buffer");
        }
        if (record.columns != s.columns || record.rows != s.rows || record.down_q3 != s.down_q3) {
            const auto dispatch = [&](uint32_t op, VkPipeline pipe, Params params, uint32_t x) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &w.sets[op], 0, nullptr);
                vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(params), &params);
                vkCmdDispatch(cmd, x, params.n, 1);
                auto b = info<VkMemoryBarrier>(VK_STRUCTURE_TYPE_MEMORY_BARRIER);
                b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                b.dstAccessMask = op == 2 ? VK_ACCESS_HOST_READ_BIT : VK_ACCESS_SHADER_READ_BIT;
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    op == 2 ? VK_PIPELINE_STAGE_HOST_BIT : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0, 1, &b, 0, nullptr, 0, nullptr);
            };
            record.columns = 0;
            check(vkResetCommandBuffer(cmd, 0), "reset command buffer");
            const auto begin = info<VkCommandBufferBeginInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO);
            check(vkBeginCommandBuffer(cmd, &begin), "begin command buffer");
            dispatch(0, pipeline(s.columns), {s.rows, 0, 2 * s.n}, groups(s.columns, s.rows));
            dispatch(1, pipeline(0), {s.rows, 0, s.n}, s.rows / block_size);
            dispatch(2, pipeline(s.rows, s.down_q3), {s.columns, s.rows / block_size * (q8_bytes / 4), s.n},
                     groups(s.rows, s.columns));
            check(vkEndCommandBuffer(cmd), "end command buffer");
            record.columns = s.columns;
            record.rows = s.rows;
            record.down_q3 = s.down_q3;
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
    return std::string(p->props.deviceName) + " packed Q2_K, staging bytes/wave=" + std::to_string(p->normal.weights.size);
}

Uploads VulkanDot::stats() const {
    return p->counter;
}

size_t VulkanDot::allocated_bytes() const noexcept {
    if (!p) return 0;
    return p->normal.allocated_bytes() + p->early.allocated_bytes();
}

size_t VulkanDot::release_overlap() noexcept {
    if (!p || !p->device || !p->has_early) return 0;
    const size_t before = p->early.allocated_bytes();
    if (p->queue) vkQueueWaitIdle(p->queue);
    p->early.release(p->device, p->pool, p->cmd_pool);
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
            p->early.release(p->device, p->pool, p->cmd_pool);
            p->early_disabled = true;
            return false;
        }
    }
    return true;
}

bool VulkanDot::fused(Shape s, const std::vector<Matrix> & weights, const void * q8, size_t q8_size,
                      float * out, size_t count, const Overlap * overlap) {
    auto & d = *p;
    const auto size_limit = std::min(d.limits.max_rows, d.limits.max_columns);
    const auto max_x = d.props.limits.maxComputeWorkGroupCount[0];
    if (!s.broadcast || !s.n || s.n > d.limits.max_routed || !s.columns || !s.rows ||
        s.rows % block_size || s.columns % block_size || s.rows > size_limit || s.columns > size_limit ||
        groups(s.columns, s.rows) > max_x || groups(s.rows, s.columns) > max_x ||
        !out || !q8 || count < size_t(s.n) * s.columns || q8_size != size_t(s.columns / block_size) * q8_bytes) {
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
        const Shape first{s.columns, s.rows, ready, true, s.down_q3};
        if (!d.stage(d.early, first, weights, q8, q8_size)) return false;
        d.submit(d.early, first, VK_NULL_HANDLE);
        drain.active = d.queue;
        overlap->fill_tail();
        s.n -= ready;
    }
    if (!d.stage(d.normal, s, weights, q8, q8_size)) return false;
    check(vkResetFences(d.device, 1, &d.fence), "reset fence");
    d.submit(d.normal, s, d.fence);
    drain.active = d.queue;
    // One trailing fence covers all earlier submissions to this queue.
    check(vkWaitForFences(d.device, 1, &d.fence, VK_TRUE, UINT64_MAX), "expert fence");
    drain.active = VK_NULL_HANDLE;
    ++d.counter.waits;
    d.normal.output.sync(d.device, false);
    if (ready) {
        d.early.output.sync(d.device, false);
        const size_t elements = size_t(s.columns) * ready;
        std::memcpy(out, d.early.output.host, elements * sizeof(float));
        out += elements;
    }
    std::memcpy(out, d.normal.output.host, size_t(s.columns) * s.n * sizeof(float));
    return true;
}

} // namespace portable_moe
