#pragma once

#include "ggml.h"
#include "llama-moe-plan.h"
#include "llama-moe-layout.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

struct llama_moe_packed_shard {
    size_t stride = 0;
    std::vector<uint32_t> checksums;
    /// Sparse packs list the materialized experts explicitly; legacy/full shards
    /// leave this empty and are treated as fully materialized.
    std::vector<uint8_t> materialized;
};

// Incremental IEEE CRC32. Start with zero, then pass the return value for each span in file order.
uint32_t llama_moe_expert_crc32(uint32_t checksum, const void * data, size_t size);

struct llama_moe_experts_entry {
    int32_t layer = -1;
    std::string tensor_name;
    std::string tensor_family;
    std::string path;
    ggml_type type = GGML_TYPE_COUNT;
    size_t offset = 0;
    size_t tensor_bytes = 0;
    size_t bytes_per_expert = 0;
    size_t expert_stride = 0;
    int32_t expert_count = 0;
    // Optional manifest shape [ne0, ne1, n_expert]; zero when absent.
    std::array<int64_t, 3> shape = { 0, 0, 0 };
    bool compact_q3k = false;
    bool tiled_source = false;
    std::shared_ptr<const llama_moe_packed_shard> packed;
};

struct llama_moe_expert_layer_layout {
    uint8_t families = 0;
};

class llama_moe_experts {
public:
    llama_moe_experts(const char * input_path, const char * packed_dir);

    const std::string & source() const { return source_path; }
    llama_moe::expert_layout plan_layout(const llama_moe::moe_model_declaration & decl,
            const std::vector<ggml_backend_dev_t> & layer_devices) const;

    const llama_moe_experts_entry * find(const char * tensor_name) const;

    /// 每个 routed 专家 entry 是否都带 packed 校验索引（manifest 的 expert_checksums）。
    /// 共享 decode 的槽位校验依赖它，所以模型加载期就要能问这个问题。
    bool packed_index_complete() const;
    std::vector<llama_moe::moe_layer_execution> compile_execution(
            const llama_moe::moe_model_declaration & decl) const;

    /// 逻辑 expert id -> 打包文件里的位置（position）映射。
    ///
    /// manifest 的 `expert_order.orders["<layer>"]` 是 **position -> logical**
    /// （`dpsk-pack-order-v1`，见 tools/moe/pack_hexagon.py）。这里在加载时转成
    /// logical -> position，运行时只做 `position * stride` 的 offset 计算。
    /// 未提供 expert_order 时返回 nullptr。是否采用映射由模型配置决定。
    const std::vector<int32_t> * expert_order(int32_t layer) const;

private:
    std::string source_path;
    std::string model_arch;
    bool tiled = false;
    int32_t n_expert = 0;
    int32_t n_expert_used = 0;
    std::map<std::string, size_t> shard_sizes;
    std::map<int32_t, std::vector<int32_t>> expert_order_; // layer -> (logical -> position)
    std::map<int32_t, llama_moe_expert_layer_layout> layer_layouts_;
    std::unordered_map<std::string, llama_moe_experts_entry> entries;
};

namespace llama_moe_detail {
// Backend mapping, including any guard/alignment. Query only leaf buffers.
uint64_t moe_backing_bytes(ggml_backend_buffer_t buffer);
size_t moe_packed_slot_bytes(ggml_backend_buffer_type_t buft, const ggml_tensor * src, bool compact_q3k);
}
