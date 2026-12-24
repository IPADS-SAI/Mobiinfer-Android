#pragma once

// Session-scoped, read-only expert weight store decoupled from llama_model.
// Supports both file-backed layer_major_expert manifests (with optional
// expert_order bijection and IEEE CRC32 checksums) and in-memory buffers
// for synthetic unit tests.

#include "ggml.h"
#include "sd_moe_abi.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace mobi_moe {

enum class expert_role : uint8_t {
    GATE = 0,
    UP   = 1,
    DOWN = 2,
};

enum class expert_pack_layout : uint8_t {
    RAW                        = 0, // linear layer_major_expert records
    HEXAGON_TILED_V1           = 1, // "hexagon-tiled-v1" (pack_hexagon.py record layout)
    HEXAGON_TILED_Q3K_COMPACT  = 2, // reserved; rejected until Q3_K ABI lands
};

struct packed_record_meta {
    std::string shard_path;
    size_t record_stride = 0;
    std::vector<uint32_t> crc32;        // per-file-position CRC32 over full packed record
    std::vector<uint8_t> materialized;  // empty => all present; else size E (1 = present)
};

struct expert_family_desc {
    std::string tensor_name;
    std::string shard_path;
    ggml_type type = GGML_TYPE_COUNT;
    std::array<int64_t, 3> shape = { 0, 0, 0 }; // [ne0, ne1, n_expert]
    size_t offset = 0;
    size_t bytes_per_expert = 0;
    size_t expert_stride = 0;
    std::vector<uint8_t> memory_data;  // non-empty only for in-memory test entries
    std::vector<uint32_t> crc32;       // optional per-file-position checksums (raw packs)
    bool prepacked_tiled = false;
    std::vector<uint8_t> materialized; // empty => all present; else size E (1 = present)
    std::shared_ptr<const packed_record_meta> packed_record; // non-null for hexagon-tiled-v1
};

struct expert_layer_desc {
    int32_t layer_index = -1;
    std::string layer_path;      // stable key, e.g. "model.layers.0.mlp"
    std::string component;       // e.g. "conditioner"
    int32_t hidden = 0;
    int32_t intermediate = 0;
    int32_t num_experts = 0;
    int32_t top_k = 0;
    expert_family_desc gate;
    expert_family_desc up;
    expert_family_desc down;
    // logical -> file record position (empty means identity).
    std::vector<int32_t> logical_to_file_pos;

    int32_t file_pos_for(int32_t logical_id) const;
    size_t bytes_per_expert_total() const;
    const expert_family_desc & family(expert_role role) const;
};

struct store_io_stats {
    uint64_t expert_reads = 0;
    uint64_t bytes_read   = 0;
};

class expert_store {
public:
    expert_store() = default;

    // Load a layer_major_expert manifest.json from disk.
    // Does not read LLAMA_MOE_HTP_PACKED_DIR or any global env vars.
    static std::shared_ptr<expert_store> from_manifest(
        const std::string & manifest_path,
        std::string * err_out = nullptr);

    // Register an in-memory layer (used by host tests / synthetic replay).
    void add_layer(expert_layer_desc layer);

    // Lookup by stable layer_path, or by source down_tensor_name fallback.
    const expert_layer_desc * find_by_path(const std::string & layer_path) const;
    const expert_layer_desc * find_by_down_tensor(const std::string & tensor_name) const;

    const std::string & pack_id() const { return pack_id_; }
    expert_pack_layout pack_layout() const { return pack_layout_; }
    bool is_tiled_pack() const { return pack_layout_ != expert_pack_layout::RAW; }
    size_t layer_count() const { return layers_by_path_.size(); }

    // Read one raw expert's matrix bytes for `logical_id` into `dst`.
    // Validates bounds, file sizes, short reads, and optional CRC32.
    sd_moe_status_t read_expert_family(
        const expert_layer_desc & layer,
        expert_role role,
        int32_t logical_id,
        void * dst,
        size_t dst_bytes,
        store_io_stats * stats_out = nullptr,
        std::string * err_out = nullptr) const;

    // Read a whole packed hexagon-tiled-v1 expert record (gate|up|down) and
    // verify its whole-record CRC32 matching tools/moe/pack_hexagon.py.
    sd_moe_status_t read_packed_record(
        const expert_layer_desc & layer,
        int32_t logical_id,
        void * dst,
        size_t dst_bytes,
        store_io_stats * stats_out = nullptr,
        std::string * err_out = nullptr) const;

    static ggml_type abi_dtype_to_ggml(uint32_t dtype);
    static bool ggml_type_to_abi_dtype(ggml_type type, uint32_t * out);
    static size_t expected_matrix_bytes(ggml_type type, int64_t ne0, int64_t ne1);

private:
    std::string pack_id_;
    expert_pack_layout pack_layout_ = expert_pack_layout::RAW;
    std::unordered_map<std::string, expert_layer_desc> layers_by_path_;
    std::unordered_map<std::string, std::string> down_tensor_to_path_;
};

} // namespace mobi_moe
