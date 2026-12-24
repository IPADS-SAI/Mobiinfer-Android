#include "expert_store.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <unordered_set>
#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace mobi_moe {
namespace {

namespace fs = std::filesystem;

uint32_t crc32_update(uint32_t crc, const void * data, size_t size) {
    const auto * bytes = static_cast<const uint8_t *>(data);
    crc = ~crc;
    for (size_t i = 0; i < size; ++i) {
        crc ^= bytes[i];
        for (int b = 0; b < 8; ++b) {
            const uint32_t mask = -(crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

bool valid_relative_shard(const fs::path & rel) {
    if (rel.empty() || rel.is_absolute()) {
        return false;
    }
    for (const auto & part : rel) {
        if (part == "..") {
            return false;
        }
    }
    return true;
}

ggml_type parse_quant_type(const std::string & name) {
    if (name == "F32")  return GGML_TYPE_F32;
    if (name == "F16")  return GGML_TYPE_F16;
    if (name == "Q4_0") return GGML_TYPE_Q4_0;
    if (name == "Q4_1") return GGML_TYPE_Q4_1;
    if (name == "Q8_0") return GGML_TYPE_Q8_0;
    if (name == "Q4_K") return GGML_TYPE_Q4_K;
    if (name == "Q5_K") return GGML_TYPE_Q5_K;
    if (name == "Q6_K") return GGML_TYPE_Q6_K;
    return GGML_TYPE_COUNT;
}

bool read_exact_file(const std::string & path, uint8_t * dst, size_t count, uint64_t offset, std::string * err_out) {
#if defined(_WIN32)
    if (offset > static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max())) {
        if (err_out) *err_out = "file offset exceeds streamoff";
        return false;
    }
    std::ifstream ifs(fs::path(path), std::ios::binary);
    if (!ifs.is_open()) {
        if (err_out) *err_out = "failed to open shard " + path;
        return false;
    }
    ifs.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    if (!ifs.good()) {
        if (err_out) *err_out = "seek failed on shard " + path;
        return false;
    }
    size_t done = 0;
    while (done < count) {
        const size_t chunk = std::min<size_t>(
            count - done,
            static_cast<size_t>(std::numeric_limits<std::streamsize>::max()));
        ifs.read(reinterpret_cast<char *>(dst + done), static_cast<std::streamsize>(chunk));
        const std::streamsize got = ifs.gcount();
        if (got <= 0) {
            if (err_out) *err_out = "short read (unexpected EOF) on shard " + path;
            return false;
        }
        done += static_cast<size_t>(got);
    }
    return true;
#else
    if (offset > static_cast<uint64_t>(std::numeric_limits<off_t>::max())) {
        if (err_out) *err_out = "file offset exceeds off_t";
        return false;
    }
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        if (err_out) *err_out = "failed to open shard " + path + ": " + std::strerror(errno);
        return false;
    }
    size_t done = 0;
    bool ok = true;
    while (done < count) {
        const ssize_t n = ::pread(fd, dst + done, count - done, static_cast<off_t>(offset) + static_cast<off_t>(done));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            if (err_out) {
                *err_out = std::string("pread failed: ") + std::strerror(errno);
            }
            ok = false;
            break;
        }
        if (n == 0) {
            if (err_out) {
                *err_out = "short read (unexpected EOF)";
            }
            ok = false;
            break;
        }
        done += static_cast<size_t>(n);
    }
    ::close(fd);
    return ok;
#endif
}

} // namespace

int32_t expert_layer_desc::file_pos_for(int32_t logical_id) const {
    if (num_experts <= 0 || logical_id < 0 || logical_id >= num_experts) {
        return -1;
    }
    if (logical_to_file_pos.empty()) {
        return logical_id;
    }
    if (static_cast<size_t>(logical_id) >= logical_to_file_pos.size()) {
        return -1;
    }
    const int32_t pos = logical_to_file_pos[static_cast<size_t>(logical_id)];
    return (pos >= 0 && pos < num_experts) ? pos : -1;
}

size_t expert_layer_desc::bytes_per_expert_total() const {
    return gate.bytes_per_expert + up.bytes_per_expert + down.bytes_per_expert;
}

const expert_family_desc & expert_layer_desc::family(expert_role role) const {
    switch (role) {
        case expert_role::GATE: return gate;
        case expert_role::UP:   return up;
        case expert_role::DOWN: return down;
    }
    return gate;
}

ggml_type expert_store::abi_dtype_to_ggml(uint32_t dtype) {
    switch (dtype) {
        case SD_MOE_DTYPE_F32:  return GGML_TYPE_F32;
        case SD_MOE_DTYPE_F16:  return GGML_TYPE_F16;
        case SD_MOE_DTYPE_Q4_0: return GGML_TYPE_Q4_0;
        case SD_MOE_DTYPE_Q4_1: return GGML_TYPE_Q4_1;
        case SD_MOE_DTYPE_Q8_0: return GGML_TYPE_Q8_0;
        case SD_MOE_DTYPE_Q4_K: return GGML_TYPE_Q4_K;
        case SD_MOE_DTYPE_Q5_K: return GGML_TYPE_Q5_K;
        case SD_MOE_DTYPE_Q6_K: return GGML_TYPE_Q6_K;
        default:                return GGML_TYPE_COUNT;
    }
}

bool expert_store::ggml_type_to_abi_dtype(ggml_type type, uint32_t * out) {
    if (!out) return false;
    switch (type) {
        case GGML_TYPE_F32:  *out = SD_MOE_DTYPE_F32;  return true;
        case GGML_TYPE_F16:  *out = SD_MOE_DTYPE_F16;  return true;
        case GGML_TYPE_Q4_0: *out = SD_MOE_DTYPE_Q4_0; return true;
        case GGML_TYPE_Q4_1: *out = SD_MOE_DTYPE_Q4_1; return true;
        case GGML_TYPE_Q8_0: *out = SD_MOE_DTYPE_Q8_0; return true;
        case GGML_TYPE_Q4_K: *out = SD_MOE_DTYPE_Q4_K; return true;
        case GGML_TYPE_Q5_K: *out = SD_MOE_DTYPE_Q5_K; return true;
        case GGML_TYPE_Q6_K: *out = SD_MOE_DTYPE_Q6_K; return true;
        default:             return false;
    }
}

size_t expert_store::expected_matrix_bytes(ggml_type type, int64_t ne0, int64_t ne1) {
    if (type == GGML_TYPE_COUNT || ne0 <= 0 || ne1 <= 0) {
        return 0;
    }
    const int64_t blck = ggml_blck_size(type);
    if (blck <= 0 || (ne0 % blck) != 0) {
        return 0;
    }
    const size_t type_sz = ggml_type_size(type);
    const size_t blocks_per_row = static_cast<size_t>(ne0 / blck);
    if (blocks_per_row > std::numeric_limits<size_t>::max() / type_sz) {
        return 0;
    }
    const size_t row_bytes = blocks_per_row * type_sz;
    if (static_cast<size_t>(ne1) > std::numeric_limits<size_t>::max() / row_bytes) {
        return 0;
    }
    return row_bytes * static_cast<size_t>(ne1);
}

void expert_store::add_layer(expert_layer_desc layer) {
    if (!layer.down.tensor_name.empty()) {
        down_tensor_to_path_[layer.down.tensor_name] = layer.layer_path;
    }
    layers_by_path_[layer.layer_path] = std::move(layer);
}

const expert_layer_desc * expert_store::find_by_path(const std::string & layer_path) const {
    const auto it = layers_by_path_.find(layer_path);
    return it == layers_by_path_.end() ? nullptr : &it->second;
}

const expert_layer_desc * expert_store::find_by_down_tensor(const std::string & tensor_name) const {
    const auto it = down_tensor_to_path_.find(tensor_name);
    if (it == down_tensor_to_path_.end()) {
        return nullptr;
    }
    return find_by_path(it->second);
}

std::shared_ptr<expert_store> expert_store::from_manifest(
        const std::string & manifest_path,
        std::string * err_out) {
    auto fail = [&](const std::string & msg) -> std::shared_ptr<expert_store> {
        if (err_out) *err_out = msg;
        return nullptr;
    };

    try {
    std::error_code path_ec;
    const fs::path mpath(manifest_path);
    if (!fs::is_regular_file(mpath, path_ec) || path_ec) {
        return fail("expert manifest not found: " + manifest_path);
    }
    fs::path mdir = fs::canonical(mpath).parent_path();

    nlohmann::json manifest;
    {
        std::ifstream ifs(mpath);
        ifs >> manifest;
    }

    if (!manifest.is_object()) {
        return fail("expert manifest root must be a JSON object");
    }
    if (!manifest.contains("schema_version") || !manifest["schema_version"].is_number_integer() ||
        manifest["schema_version"].get<int64_t>() != 1) {
        return fail("unsupported expert manifest schema_version");
    }
    const std::string layout = manifest.value("layout", std::string());
    if (layout != "layer_major_expert") {
        return fail("unsupported expert manifest layout: " + layout);
    }
    const std::string backend_layout = manifest.value("backend_layout", std::string());
    expert_pack_layout pack_layout = expert_pack_layout::RAW;
    if (backend_layout.empty()) {
        pack_layout = expert_pack_layout::RAW;
    } else if (backend_layout == "hexagon-tiled-v1") {
        pack_layout = expert_pack_layout::HEXAGON_TILED_V1;
    } else if (backend_layout == "hexagon-tiled-q3k-compact-v1") {
        return fail("hexagon-tiled-q3k-compact-v1 is not yet supported by sd_moe_abi_v1 (missing Q3_K dtype)");
    } else {
        return fail("unsupported backend_layout: " + backend_layout);
    }

    const auto & model = manifest.value("model", nlohmann::json::object());
    const int32_t n_expert = model.value("expert_count", 0);
    const int32_t n_expert_used = model.value("expert_used_count", 0);
    if (n_expert <= 0 || n_expert_used <= 0 || n_expert_used > n_expert) {
        return fail("invalid expert counts in manifest");
    }

    // Optional per-layer expert_order bijection: orders[layer] is position -> logical.
    std::map<int32_t, std::vector<int32_t>> orders_by_layer;
    if (manifest.contains("expert_order")) {
        const auto & eo = manifest["expert_order"];
        const auto & orders = eo.value("orders", nlohmann::json::object());
        for (const auto & [k, arr] : orders.items()) {
            const int32_t layer_idx = std::stoi(k);
            if (!arr.is_array() || arr.size() != static_cast<size_t>(n_expert)) {
                return fail("invalid expert_order size for layer " + k);
            }
            std::vector<int32_t> logical_to_pos(static_cast<size_t>(n_expert), -1);
            std::vector<uint8_t> seen(static_cast<size_t>(n_expert), 0);
            for (int32_t pos = 0; pos < n_expert; ++pos) {
                if (!arr[pos].is_number_integer()) {
                    return fail("non-integer expert_order entry for layer " + k);
                }
                const int32_t logical = arr[pos].get<int32_t>();
                if (logical < 0 || logical >= n_expert || seen[static_cast<size_t>(logical)]) {
                    return fail("expert_order is not a bijection for layer " + k);
                }
                seen[static_cast<size_t>(logical)] = 1;
                logical_to_pos[static_cast<size_t>(logical)] = pos;
            }
            orders_by_layer[layer_idx] = std::move(logical_to_pos);
        }
    }

    // Optional checksums per shard/family.
    std::unordered_map<std::string, std::vector<uint32_t>> family_crc;
    if (manifest.contains("entry_checksums") && manifest["entry_checksums"].is_object()) {
        for (const auto & [tname, arr] : manifest["entry_checksums"].items()) {
            if (!arr.is_array() || arr.size() != static_cast<size_t>(n_expert)) {
                return fail("invalid entry_checksums size for " + tname);
            }
            std::vector<uint32_t> crcs;
            crcs.reserve(static_cast<size_t>(n_expert));
            for (const auto & v : arr) {
                if (!v.is_number_unsigned() || v.get<uint64_t>() > UINT32_MAX) {
                    return fail("invalid CRC32 value for " + tname);
                }
                crcs.push_back(v.get<uint32_t>());
            }
            family_crc[tname] = std::move(crcs);
        }
    }

    // Optional packed Hexagon shard index (hexagon_conversion.expert_checksums).
    // Matches tools/moe/pack_hexagon.py: stride and crc32 cover the FULL
    // concatenated expert record (gate|up|down) in each shard file.
    std::unordered_map<std::string, std::shared_ptr<packed_record_meta>> packed_meta_by_name;
    const auto conversion = manifest.value("hexagon_conversion", nlohmann::json::object());
    if (conversion.contains("expert_checksums")) {
        const auto & index = conversion.at("expert_checksums");
        if (pack_layout == expert_pack_layout::RAW || !index.is_object() || index.empty()) {
            return fail("invalid Hexagon expert checksum index");
        }
        for (const auto & [name, shard] : index.items()) {
            if (!valid_relative_shard(fs::path(name))) {
                return fail("invalid Hexagon packed expert shard: " + name);
            }
            if (!shard.is_object() || !shard.contains("stride") || !shard.contains("crc32")) {
                return fail("incomplete Hexagon packed expert shard metadata: " + name);
            }
            const auto & stride_j = shard.at("stride");
            const auto & crc_j = shard.at("crc32");
            if (!stride_j.is_number_unsigned() || stride_j.get<uint64_t>() == 0 ||
                stride_j.get<uint64_t>() > std::numeric_limits<size_t>::max() / static_cast<size_t>(n_expert) ||
                !crc_j.is_array() || crc_j.size() != static_cast<size_t>(n_expert)) {
                return fail("invalid Hexagon packed expert shard metadata: " + name);
            }
            auto meta = std::make_shared<packed_record_meta>();
            meta->shard_path = fs::weakly_canonical(mdir / fs::path(name)).string();
            meta->record_stride = stride_j.get<size_t>();
            meta->crc32.reserve(static_cast<size_t>(n_expert));
            for (const auto & v : crc_j) {
                if (!v.is_number_unsigned() || v.get<uint64_t>() > UINT32_MAX) {
                    return fail("invalid Hexagon expert checksum: " + name);
                }
                meta->crc32.push_back(v.get<uint32_t>());
            }
            if (shard.contains("materialized_experts")) {
                const auto & mat_j = shard.at("materialized_experts");
                if (!mat_j.is_array()) {
                    return fail("invalid materialized_experts list: " + name);
                }
                meta->materialized.assign(static_cast<size_t>(n_expert), 0);
                for (const auto & v : mat_j) {
                    if (!v.is_number_unsigned() || v.get<uint64_t>() >= static_cast<uint64_t>(n_expert)) {
                        return fail("invalid materialized expert index: " + name);
                    }
                    meta->materialized[v.get<size_t>()] = 1;
                }
            }
            packed_meta_by_name.emplace(name, std::move(meta));
        }
    }

    auto store = std::make_shared<expert_store>();
    store->pack_id_ = manifest.value("pack_id", mdir.filename().string());
    store->pack_layout_ = pack_layout;

    // Group entries by layer index (and optional sdcpp_layer_path binding).
    std::map<int32_t, expert_layer_desc> by_layer;
    std::map<int32_t, uint8_t> seen_mask;
    std::map<int32_t, size_t> raw_stride_by_layer;

    if (!manifest.contains("entries") || !manifest["entries"].is_array()) {
        return fail("manifest missing 'entries' array");
    }

    for (const auto & item : manifest["entries"]) {
        const std::string family = item.value("tensor_family", std::string());
        expert_role role;
        uint8_t bit = 0;
        if (family == "ffn_gate_exps" || family == "experts.gate_proj") {
            role = expert_role::GATE;
            bit = 1;
        } else if (family == "ffn_up_exps" || family == "experts.up_proj") {
            role = expert_role::UP;
            bit = 2;
        } else if (family == "ffn_down_exps" || family == "experts.down_proj") {
            role = expert_role::DOWN;
            bit = 4;
        } else {
            continue;
        }

        const int32_t layer_idx = item.value("layer", -1);
        if (layer_idx < 0) {
            return fail("negative layer index in manifest");
        }
        const std::string rel_name = item.value("repacked_file", std::string());
        const fs::path rel_path(rel_name);
        if (!valid_relative_shard(rel_path)) {
            return fail("invalid shard path: " + rel_name);
        }
        const fs::path full_path = fs::weakly_canonical(mdir / rel_path);
        const fs::path rel_check = fs::relative(full_path, mdir);
        if (!valid_relative_shard(rel_check)) {
            return fail("shard path escapes manifest directory: " + rel_name);
        }

        const ggml_type qtype = parse_quant_type(item.value("quant_type", std::string()));
        if (qtype == GGML_TYPE_COUNT) {
            return fail("unsupported quant_type in manifest: " + item.value("quant_type", std::string()));
        }
        if (!item.contains("shape") || !item["shape"].is_array() || item["shape"].size() != 3) {
            return fail("manifest entry missing 3D shape");
        }
        const int64_t ne0 = item["shape"][0].get<int64_t>();
        const int64_t ne1 = item["shape"][1].get<int64_t>();
        const int64_t ne2 = item["shape"][2].get<int64_t>();
        if (ne0 <= 0 || ne1 <= 0 || ne2 != n_expert) {
            return fail("invalid shape in manifest entry");
        }
        const bool tiled_entry = (pack_layout != expert_pack_layout::RAW);
        const size_t expected_bpe = expected_matrix_bytes(qtype, ne0, ne1);
        const size_t bpe = item.value("bytes_per_expert", size_t{0});
        const size_t offset = item.value("repacked_offset", size_t{0});
        const size_t raw_stride = item.value("expert_stride", size_t{0});
        const auto pmit = packed_meta_by_name.find(rel_name);
        if (expected_bpe == 0 || bpe != expected_bpe) {
            return fail("bytes_per_expert disagrees with shape/type for layer " + std::to_string(layer_idx));
        }
        if (offset > std::numeric_limits<size_t>::max() - bpe || raw_stride < offset + bpe) {
            return fail("invalid offset/stride for layer " + std::to_string(layer_idx));
        }
        size_t stride = raw_stride;
        if (tiled_entry) {
            if (pmit == packed_meta_by_name.end()) {
                return fail("tiled manifest missing hexagon_conversion.expert_checksums for shard " + rel_name);
            }
            // In pack_hexagon.py format, entry bytes_per_expert/offset/stride keep
            // the raw metadata; packed record stride lives in expert_checksums.
            const auto rs_it = raw_stride_by_layer.find(layer_idx);
            if (rs_it == raw_stride_by_layer.end()) {
                raw_stride_by_layer.emplace(layer_idx, raw_stride);
            } else if (rs_it->second != raw_stride) {
                return fail("inconsistent raw expert_stride across tiled families for layer " + std::to_string(layer_idx));
            }
            stride = pmit->second->record_stride;
            if (stride == 0) {
                return fail("zero packed record stride for shard " + rel_name);
            }
            const size_t min_file_size = static_cast<size_t>(n_expert) * stride;
            std::error_code ec;
            const auto fsize = fs::file_size(full_path, ec);
            if (ec || fsize < min_file_size) {
                return fail("packed shard file missing or truncated: " + full_path.string());
            }
        } else {
            const size_t end_off = offset + bpe;
            if (static_cast<size_t>(n_expert - 1) > (std::numeric_limits<size_t>::max() - end_off) / stride) {
                return fail("expert file extent overflow for layer " + std::to_string(layer_idx));
            }
            const size_t min_file_size = static_cast<size_t>(n_expert - 1) * stride + end_off;
            std::error_code ec;
            const auto fsize = fs::file_size(full_path, ec);
            if (ec || fsize < min_file_size) {
                return fail("shard file missing or truncated: " + full_path.string());
            }
        }

        expert_family_desc fam;
        fam.tensor_name = item.value("source_tensor_name", item.value("tensor_name", std::string()));
        fam.shard_path = full_path.string();
        fam.type = qtype;
        fam.shape = { ne0, ne1, ne2 };
        fam.offset = offset;
        fam.bytes_per_expert = bpe;
        fam.expert_stride = stride;
        fam.prepacked_tiled = tiled_entry;
        if (tiled_entry && pmit != packed_meta_by_name.end()) {
            fam.packed_record = pmit->second;
            fam.materialized = pmit->second->materialized;
        } else {
            const auto crc_it = family_crc.find(fam.tensor_name);
            if (crc_it != family_crc.end()) {
                fam.crc32 = crc_it->second;
            } else {
                const auto alt_it = family_crc.find(item.value("tensor_name", std::string()));
                if (alt_it != family_crc.end()) {
                    fam.crc32 = alt_it->second;
                }
            }
        }

        auto & layer = by_layer[layer_idx];
        layer.layer_index = layer_idx;
        layer.num_experts = n_expert;
        layer.top_k = n_expert_used;
        if (item.contains("sdcpp_component")) {
            layer.component = item["sdcpp_component"].get<std::string>();
        }
        if (item.contains("sdcpp_layer_path")) {
            layer.layer_path = item["sdcpp_layer_path"].get<std::string>();
        } else if (layer.layer_path.empty()) {
            layer.layer_path = "model.layers." + std::to_string(layer_idx) + ".mlp";
        }
        if ((seen_mask[layer_idx] & bit) != 0) {
            return fail("duplicate expert role in manifest for layer " + std::to_string(layer_idx));
        }
        seen_mask[layer_idx] |= bit;

        if (role == expert_role::GATE) {
            layer.gate = std::move(fam);
            layer.hidden = static_cast<int32_t>(ne0);
            layer.intermediate = static_cast<int32_t>(ne1);
        } else if (role == expert_role::UP) {
            layer.up = std::move(fam);
        } else {
            layer.down = std::move(fam);
        }
    }

    if (by_layer.empty()) {
        return fail("manifest contains no separate gate/up/down routed layers");
    }

    std::unordered_set<std::string> seen_layer_paths;
    std::unordered_set<std::string> seen_down_names;
    for (auto & [layer_idx, layer] : by_layer) {
        if (seen_mask[layer_idx] != 7) {
            return fail("incomplete gate/up/down role set for layer " + std::to_string(layer_idx));
        }
        if (layer.up.shape != layer.gate.shape ||
            layer.down.shape[0] != layer.gate.shape[1] ||
            layer.down.shape[1] != layer.gate.shape[0]) {
            return fail("mismatched gate/up/down shapes for layer " + std::to_string(layer_idx));
        }
        if (pack_layout != expert_pack_layout::RAW) {
            if (!layer.gate.packed_record || !layer.up.packed_record || !layer.down.packed_record ||
                layer.gate.packed_record.get() != layer.up.packed_record.get() ||
                layer.gate.packed_record.get() != layer.down.packed_record.get()) {
                return fail("tiled layer " + std::to_string(layer_idx) + " must share one packed shard record");
            }
            // Verify raw family offsets are unique, contiguous from 0, and match raw_stride.
            std::array<std::pair<size_t, size_t>, 3> spans = {{
                { layer.gate.offset, layer.gate.bytes_per_expert },
                { layer.up.offset,   layer.up.bytes_per_expert   },
                { layer.down.offset, layer.down.bytes_per_expert },
            }};
            std::sort(spans.begin(), spans.end(), [](const auto & a, const auto & b) {
                return a.first < b.first;
            });
            if (spans[0].first != 0 ||
                spans[1].first != spans[0].first + spans[0].second ||
                spans[2].first != spans[1].first + spans[1].second ||
                spans[2].first + spans[2].second != raw_stride_by_layer[layer_idx]) {
                return fail("tiled layer " + std::to_string(layer_idx) + " has non-contiguous or overlapping raw family offsets");
            }
        } else {
            // For RAW packs, any families sharing the same shard file must use a
            // consistent expert_stride and strictly non-overlapping byte ranges.
            std::unordered_map<std::string, std::vector<const expert_family_desc *>> by_shard;
            by_shard[layer.gate.shard_path].push_back(&layer.gate);
            by_shard[layer.up.shard_path].push_back(&layer.up);
            by_shard[layer.down.shard_path].push_back(&layer.down);
            for (auto & [shard, fams] : by_shard) {
                if (fams.size() < 2) {
                    continue;
                }
                const size_t stride = fams[0]->expert_stride;
                for (size_t i = 1; i < fams.size(); ++i) {
                    if (fams[i]->expert_stride != stride) {
                        return fail("RAW layer " + std::to_string(layer_idx) +
                            " has inconsistent expert_stride in shared shard " + shard);
                    }
                }
                std::sort(fams.begin(), fams.end(), [](const expert_family_desc * a, const expert_family_desc * b) {
                    return a->offset < b->offset;
                });
                for (size_t i = 1; i < fams.size(); ++i) {
                    if (fams[i - 1]->offset + fams[i - 1]->bytes_per_expert > fams[i]->offset) {
                        return fail("RAW layer " + std::to_string(layer_idx) +
                            " has overlapping family offsets in shard " + shard);
                    }
                }
            }
        }
        if (!seen_layer_paths.insert(layer.layer_path).second) {
            return fail("duplicate sdcpp_layer_path in manifest: " + layer.layer_path);
        }
        if (!layer.down.tensor_name.empty() && !seen_down_names.insert(layer.down.tensor_name).second) {
            return fail("duplicate down tensor name in manifest: " + layer.down.tensor_name);
        }
        const auto oit = orders_by_layer.find(layer_idx);
        if (oit != orders_by_layer.end()) {
            layer.logical_to_file_pos = oit->second;
        }
        store->add_layer(std::move(layer));
    }

    return store;
    } catch (const std::exception & exc) {
        return fail(std::string("failed to load expert manifest: ") + exc.what());
    } catch (...) {
        return fail("unknown exception while loading expert manifest");
    }
}

sd_moe_status_t expert_store::read_packed_record(
        const expert_layer_desc & layer,
        int32_t logical_id,
        void * dst,
        size_t dst_bytes,
        store_io_stats * stats_out,
        std::string * err_out) const {
    if (!dst) {
        if (err_out) *err_out = "null destination buffer";
        return SD_MOE_BAD_ARG;
    }
    const int32_t file_pos = layer.file_pos_for(logical_id);
    if (file_pos < 0) {
        if (err_out) *err_out = "logical expert id out of range";
        return SD_MOE_BAD_ARG;
    }
    const auto meta = layer.gate.packed_record;
    if (!meta || meta->record_stride == 0 || meta->shard_path.empty()) {
        if (err_out) *err_out = "layer has no hexagon-tiled-v1 packed record metadata";
        return SD_MOE_BAD_PACK;
    }
    if (!meta->materialized.empty() && !meta->materialized[static_cast<size_t>(file_pos)]) {
        if (err_out) *err_out = "requested expert is not materialized in packed shard";
        return SD_MOE_BAD_PACK;
    }
    if (dst_bytes < meta->record_stride) {
        if (err_out) *err_out = "destination buffer smaller than packed expert record";
        return SD_MOE_BAD_PACK;
    }
    const size_t pos = static_cast<size_t>(file_pos);
    if (pos > std::numeric_limits<size_t>::max() / meta->record_stride) {
        if (err_out) *err_out = "packed record offset overflow";
        return SD_MOE_BAD_PACK;
    }
    const uint64_t byte_off = static_cast<uint64_t>(pos) * static_cast<uint64_t>(meta->record_stride);
    if (!read_exact_file(meta->shard_path, static_cast<uint8_t *>(dst), meta->record_stride, byte_off, err_out)) {
        return SD_MOE_IO_ERROR;
    }
    if (!meta->crc32.empty()) {
        const uint32_t expected = meta->crc32[pos];
        const uint32_t actual = crc32_update(0, dst, meta->record_stride);
        if (actual != expected) {
            if (err_out) *err_out = "packed expert record CRC32 mismatch";
            return SD_MOE_BAD_PACK;
        }
    }
    if (stats_out) {
        stats_out->expert_reads += 1;
        stats_out->bytes_read += meta->record_stride;
    }
    return SD_MOE_OK;
}

sd_moe_status_t expert_store::read_expert_family(
        const expert_layer_desc & layer,
        expert_role role,
        int32_t logical_id,
        void * dst,
        size_t dst_bytes,
        store_io_stats * stats_out,
        std::string * err_out) const {
    if (!dst) {
        if (err_out) *err_out = "null destination buffer";
        return SD_MOE_BAD_ARG;
    }
    const int32_t file_pos = layer.file_pos_for(logical_id);
    if (file_pos < 0) {
        if (err_out) *err_out = "logical expert id out of range";
        return SD_MOE_BAD_ARG;
    }
    const expert_family_desc & fam = layer.family(role);
    if (fam.prepacked_tiled) {
        if (err_out) *err_out = "prepacked hexagon-tiled-v1 entry must be read via read_packed_record()";
        return SD_MOE_BAD_PACK;
    }
    if (!fam.materialized.empty() && !fam.materialized[static_cast<size_t>(file_pos)]) {
        if (err_out) *err_out = "requested expert is not materialized in packed shard: " + fam.tensor_name;
        return SD_MOE_BAD_PACK;
    }
    if (dst_bytes < fam.bytes_per_expert || fam.bytes_per_expert == 0) {
        if (err_out) *err_out = "destination buffer smaller than expert record";
        return SD_MOE_BAD_PACK;
    }

    if (!fam.memory_data.empty()) {
        const size_t pos = static_cast<size_t>(file_pos);
        if (fam.expert_stride == 0 || fam.expert_stride < fam.bytes_per_expert ||
            fam.memory_data.size() < fam.bytes_per_expert) {
            if (err_out) *err_out = "in-memory expert buffer/stride too small";
            return SD_MOE_BAD_PACK;
        }
        if (pos > (std::numeric_limits<size_t>::max() - fam.offset) / fam.expert_stride) {
            if (err_out) *err_out = "in-memory expert offset overflow";
            return SD_MOE_BAD_PACK;
        }
        const size_t off = pos * fam.expert_stride + fam.offset;
        if (off > fam.memory_data.size() - fam.bytes_per_expert) {
            if (err_out) *err_out = "in-memory expert offset out of bounds";
            return SD_MOE_BAD_PACK;
        }
        std::memcpy(dst, fam.memory_data.data() + off, fam.bytes_per_expert);
    } else {
        if (fam.shard_path.empty() || fam.expert_stride == 0) {
            if (err_out) *err_out = "expert entry has no shard path or invalid stride";
            return SD_MOE_BAD_PACK;
        }
        const size_t pos = static_cast<size_t>(file_pos);
        if (pos > (std::numeric_limits<size_t>::max() - fam.offset) / fam.expert_stride) {
            if (err_out) *err_out = "expert file offset overflow";
            return SD_MOE_BAD_PACK;
        }
        const uint64_t byte_off = static_cast<uint64_t>(pos) * static_cast<uint64_t>(fam.expert_stride) +
                                  static_cast<uint64_t>(fam.offset);
        if (!read_exact_file(fam.shard_path, static_cast<uint8_t *>(dst), fam.bytes_per_expert, byte_off, err_out)) {
            return SD_MOE_IO_ERROR;
        }
    }

    if (!fam.crc32.empty()) {
        const uint32_t expected = fam.crc32[static_cast<size_t>(file_pos)];
        const uint32_t actual = crc32_update(0, dst, fam.bytes_per_expert);
        if (actual != expected) {
            if (err_out) *err_out = "expert CRC32 mismatch for " + fam.tensor_name;
            return SD_MOE_BAD_PACK;
        }
    }

    if (stats_out) {
        stats_out->expert_reads += 1;
        stats_out->bytes_read += fam.bytes_per_expert;
    }
    return SD_MOE_OK;
}

} // namespace mobi_moe
