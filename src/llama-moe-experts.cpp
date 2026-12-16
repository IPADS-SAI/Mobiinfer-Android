#include "llama-moe-experts.h"

#include "llama-impl.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>
#include <stdexcept>

#if defined(__linux__) && defined(__aarch64__) && !defined(__AARCH64EB__) && (defined(__GNUC__) || defined(__clang__))
#define LLAMA_MOE_ARM_CRC32
#include <arm_acle.h>
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif

namespace {

constexpr uint32_t crc32_polynomial = 0xedb88320u;

#ifdef LLAMA_MOE_ARM_CRC32
// Multiply reflected IEEE CRC32 residues to shift a lane by a number of bytes.
uint32_t crc_multiply(uint32_t a, uint32_t b) {
    uint32_t product = 0;
    while (a) {
        if (a & 0x80000000u) {
            product ^= b;
        }
        a <<= 1;
        b = (b >> 1) ^ ((0u - (b & 1u)) & crc32_polynomial);
    }
    return product;
}

uint32_t crc_shift(size_t bytes) {
    uint32_t result = 0x80000000u;
    uint32_t power = 0x00800000u;
    while (bytes) {
        if (bytes & 1u) {
            result = crc_multiply(result, power);
        }
        bytes >>= 1;
        if (bytes) {
            power = crc_multiply(power, power);
        }
    }
    return result;
}

__attribute__((target("+crc")))
uint32_t crc32_arm(uint32_t crc, const uint8_t * data, size_t size) {
    const auto load_word = [](const uint8_t * ptr) {
        uint64_t word;
        std::memcpy(&word, ptr, sizeof(word));
        return word;
    };

    if (size >= 32 * 1024) {
        const size_t lane_size = size / (3 * sizeof(uint64_t)) * sizeof(uint64_t);
        uint32_t crc1 = 0;
        uint32_t crc2 = 0;
        for (size_t i = 0; i < lane_size; i += sizeof(uint64_t)) {
            crc  = __crc32d(crc,  load_word(data + i));
            crc1 = __crc32d(crc1, load_word(data + lane_size + i));
            crc2 = __crc32d(crc2, load_word(data + 2 * lane_size + i));
        }
        const uint32_t advance = crc_shift(lane_size);
        crc = crc_multiply(advance, crc) ^ crc1;
        crc = crc_multiply(advance, crc) ^ crc2;
        data += 3 * lane_size;
        size -= 3 * lane_size;
    }
    while (size >= sizeof(uint64_t)) {
        crc = __crc32d(crc, load_word(data));
        data += sizeof(uint64_t);
        size -= sizeof(uint64_t);
    }
    while (size--) {
        crc = __crc32b(crc, *data++);
    }
    return crc;
}
#endif

ggml_type parse_type(std::string name) {
    std::transform(name.begin(), name.end(), name.begin(), [](unsigned char value) {
        return (char) std::tolower(value);
    });

    for (int value = 0; value < GGML_TYPE_COUNT; ++value) {
        const auto type = (ggml_type) value;
        const char * type_name = ggml_type_name(type);
        if (!type_name) {
            continue;
        }
        std::string candidate(type_name);
        std::transform(candidate.begin(), candidate.end(), candidate.begin(), [](unsigned char item) {
            return (char) std::tolower(item);
        });
        if (candidate == name) {
            return type;
        }
    }

    throw std::runtime_error(format("unknown MoE experts quant type '%s'", name.c_str()));
}

bool valid_expert_size(const llama_moe_experts_entry & e, int64_t cols, int64_t rows) {
    const int64_t block = ggml_blck_size(e.type);
    const size_t bytes = ggml_type_size(e.type);
    return cols > 0 && rows > 0 && block > 0 && bytes > 0 && cols % block == 0 &&
           uint64_t(cols / block) <= SIZE_MAX / bytes / uint64_t(rows) &&
           (cols / block) * bytes * rows == e.bytes_per_expert;
}

std::pair<int64_t, int64_t> expert_shape(uint8_t family, const llama_moe::moe_model_meta & meta) {
    const auto ff = meta.n_ff_exp;
    if (ff <= 0 || ff > INT64_MAX / 2 || meta.n_embd <= 0) {
        throw std::runtime_error("MoE expert shape mismatch: invalid model dimensions");
    }
    if (family == llama_moe::MOE_EXPERT_FAMILY_BIT_DOWN) return {ff, meta.n_embd};
    return {meta.n_embd, family == llama_moe::MOE_EXPERT_FAMILY_BIT_GATE_UP ? 2 * ff : ff};
}

/// Parse a JSON array that must be a permutation of [0, n_expert).
std::vector<int32_t> parse_bijection(const nlohmann::json & value, int32_t n_expert,
                                     const std::string & where) {
    if (!value.is_array() || value.size() != (size_t) n_expert) {
        throw std::runtime_error(format(
            "MoE expert order '%s' must be an array of length %d", where.c_str(), n_expert));
    }
    std::vector<int32_t> result((size_t) n_expert);
    std::vector<uint8_t> seen((size_t) n_expert, 0);
    for (size_t i = 0; i < result.size(); ++i) {
        if (!value[i].is_number_integer()) {
            throw std::runtime_error(format(
                "MoE expert order '%s' contains a non-integer at index %zu", where.c_str(), i));
        }
        const int64_t raw = value[i].get<int64_t>();
        if (raw < 0 || raw >= n_expert) {
            throw std::runtime_error(format(
                "MoE expert order '%s' has out-of-range value %lld at index %zu",
                where.c_str(), (long long) raw, i));
        }
        const int32_t id = (int32_t) raw;
        if (seen[(size_t) id]) {
            throw std::runtime_error(format(
                "MoE expert order '%s' repeats expert %d (not a bijection)", where.c_str(), id));
        }
        seen[(size_t) id] = 1;
        result[i] = id;
    }
    return result;
}

int32_t parse_layer_key(const std::string & key) {
    if (key.empty()) {
        throw std::runtime_error("MoE expert order has an empty layer key");
    }
    size_t used = 0;
    long value = 0;
    try {
        value = std::stol(key, &used);
    } catch (const std::exception &) {
        throw std::runtime_error(format("MoE expert order has invalid layer key '%s'", key.c_str()));
    }
    if (used != key.size() || value < 0 || value > std::numeric_limits<int32_t>::max()) {
        throw std::runtime_error(format("MoE expert order has invalid layer key '%s'", key.c_str()));
    }
    return (int32_t) value;
}
}

uint32_t llama_moe_expert_crc32(uint32_t checksum, const void * bytes, size_t size) {
    const auto * data = static_cast<const uint8_t *>(bytes);
#ifdef LLAMA_MOE_ARM_CRC32
    static const bool has_crc32 = getauxval(AT_HWCAP) & HWCAP_CRC32;
    if (has_crc32) {
        return ~crc32_arm(~checksum, data, size);
    }
#endif
    static constexpr auto table = [] {
        std::array<uint32_t, 256> table {};
        for (uint32_t i = 0; i < table.size(); ++i) {
            uint32_t crc = i;
            for (int bit = 0; bit < 8; ++bit) {
                crc = (crc >> 1) ^ ((crc & 1) ? crc32_polynomial : 0);
            }
            table[i] = crc;
        }
        return table;
    }();

    uint32_t crc = ~checksum;
    for (size_t i = 0; i < size; ++i) {
        crc = (crc >> 8) ^ table[(crc ^ data[i]) & 0xff];
    }
    return ~crc;
}

llama_moe_experts::llama_moe_experts(const char * input_path, const char * packed_dir) {
    namespace fs = std::filesystem;

    if (!input_path || input_path[0] == '\0') {
        throw std::invalid_argument("MoE experts path is empty");
    }

    source_path = input_path;
    const fs::path input(input_path);
    const fs::path manifest_path = fs::is_directory(input) ? input / "manifest.json" : input;
    const fs::path manifest_dir = manifest_path.parent_path();

    std::ifstream stream(manifest_path);
    if (!stream.is_open()) {
        throw std::runtime_error(format("failed to open MoE experts manifest '%s'", manifest_path.string().c_str()));
    }

    nlohmann::json manifest;
    try {
        stream >> manifest;
    } catch (const std::exception & error) {
        throw std::runtime_error(format("failed to parse MoE experts manifest '%s': %s",
            manifest_path.string().c_str(), error.what()));
    }
    if (!manifest.is_object()) {
        throw std::runtime_error(format("MoE experts manifest '%s' must be a JSON object",
            manifest_path.string().c_str()));
    }

    if (manifest.value("schema_version", 0) != 1) {
        throw std::runtime_error("unsupported MoE experts schema version");
    }
    // 兼容旧 manifest：早期写的是 `sidecar_kind`。数据格式改名不该让已生成的
    // 13 GiB 产物作废，所以这里两个 key 都收。
    const std::string kind = manifest.contains("experts_kind")
        ? manifest.value("experts_kind", std::string())
        : manifest.value("sidecar_kind", std::string());
    if (kind != "omni_moe_gguf" && kind != "flashmoe_gguf") {
        throw std::runtime_error(format("unsupported MoE experts kind '%s'", kind.c_str()));
    }
    const std::string layout = manifest.value("layout", std::string());
    if (layout != "layer_major_expert" && layout != "expert_major") {
        throw std::runtime_error(format("MoE experts layout '%s' is not expert-major", layout.c_str()));
    }

    const auto backend_layout = manifest.value("backend_layout", std::string());
    const bool compact = backend_layout == "hexagon-tiled-q3k-compact-v1";
    tiled = manifest.contains("backend_layout");
    if (tiled) {
        if (backend_layout != "hexagon-tiled-v1" && !compact) {
            throw std::runtime_error("unsupported backend expert layout");
        }
        if (!packed_dir || !*packed_dir || !fs::equivalent(fs::path(packed_dir), manifest_dir)) {
            throw std::runtime_error("tiled expert manifest requires LLAMA_MOE_HTP_PACKED_DIR pointing at its directory");
        }
    } else if (packed_dir && *packed_dir) {
        const fs::path packed_manifest = fs::path(packed_dir) / "manifest.json";
        if (fs::is_regular_file(packed_manifest) && !fs::equivalent(manifest_path, packed_manifest)) {
            std::ifstream packed_stream(packed_manifest);
            const auto packed = nlohmann::json::parse(packed_stream);
            const auto packed_layout = packed.value("backend_layout", std::string());
            if ((!packed_layout.empty() && packed_layout != "hexagon-tiled-v1") ||
                    packed.value("hexagon_conversion", nlohmann::json::object()).contains("expert_checksums")) {
                throw std::runtime_error("this Hexagon expert layout requires --moe-experts pointing at its packed manifest");
            }
        }
    }

    const auto count = [](const nlohmann::json & value, const char * key) {
        if (!value.is_number_integer() || value.get<uint64_t>() > INT32_MAX) {
            throw std::runtime_error(format("invalid MoE %s", key));
        }
        return value.get<int32_t>();
    };
    const auto & model = manifest.at("model");
    model_arch = model.value("arch", std::string());
    n_expert = count(model.at("expert_count"), "expert_count");
    n_expert_used = count(model.at("expert_used_count"), "expert_used_count");
    if (n_expert <= 0 || n_expert_used <= 0 || n_expert_used > n_expert) {
        throw std::runtime_error("invalid expert counts in MoE experts manifest");
    }

    std::unordered_map<std::string, std::shared_ptr<const llama_moe_packed_shard>> packed_shards;
    const auto conversion = manifest.value("hexagon_conversion", nlohmann::json::object());
    if (conversion.contains("expert_checksums")) {
        const auto & index = conversion.at("expert_checksums");
        if (backend_layout.empty() || !index.is_object() || index.empty()) {
            throw std::runtime_error("invalid Hexagon expert checksum index");
        }
        for (const auto & [name, shard] : index.items()) {
            try {
                const fs::path filename(name);
                auto packed = std::make_shared<llama_moe_packed_shard>();
                const auto & stride = shard.at("stride");
                const auto & checksums = shard.at("crc32");
                if (!llama_moe::valid_shard_path(filename) ||
                    !stride.is_number_unsigned() || stride.get<uint64_t>() == 0 ||
                    stride.get<uint64_t>() > std::numeric_limits<size_t>::max() / (size_t) n_expert ||
                    !checksums.is_array() || checksums.size() != (size_t) n_expert) {
                    throw std::runtime_error("invalid path/stride/crc32 layout");
                }
                packed->stride = stride.get<size_t>();
                packed->checksums.reserve(n_expert);
                for (const auto & value : checksums) {
                    if (!value.is_number_unsigned() || value.get<uint64_t>() > UINT32_MAX) {
                        throw std::runtime_error("invalid crc32 value");
                    }
                    packed->checksums.push_back(value.get<uint32_t>());
                }
                if (shard.contains("materialized_experts")) {
                    const auto & materialized = shard.at("materialized_experts");
                    if (!materialized.is_array()) {
                        throw std::runtime_error("materialized_experts must be an array");
                    }
                    packed->materialized.assign((size_t) n_expert, 0);
                    for (size_t mi = 0; mi < materialized.size(); ++mi) {
                        const auto & value = materialized[mi];
                        if (!value.is_number_unsigned() || value.get<uint64_t>() >= (uint64_t) n_expert) {
                            throw std::runtime_error(format(
                                "materialized_experts[%zu] is not an expert position", mi));
                        }
                        const size_t expert = value.get<size_t>();
                        if (packed->materialized[expert]) {
                            throw std::runtime_error(format(
                                "duplicate materialized expert position %zu", expert));
                        }
                        packed->materialized[expert] = 1;
                    }
                }
                packed_shards.emplace(name, std::move(packed));
            } catch (const std::exception & error) {
                throw std::runtime_error(format(
                    "invalid Hexagon packed expert shard '%s': %s", name.c_str(), error.what()));
            }
        }
    }
    if (compact && packed_shards.empty()) {
        throw std::runtime_error("compact Q3_K experts require a checksum index");
    }

    // Keep the physical spans only while admitting the pack. Per-tensor
    // shapes are checked against the model when binding routed tensors.
    std::map<std::string, std::vector<const llama_moe_experts_entry *>> spans;
    std::map<int32_t, const llama_moe_experts_entry *> last_family;
    std::set<std::string> used_files;
    size_t entry_index = 0;
    if (!manifest.at("entries").is_array()) {
        throw std::runtime_error("MoE expert entries must be an array");
    }
    for (const auto & item : manifest.at("entries")) {
        std::string family;
        try {
            family = item.at("tensor_family").get<std::string>();
        } catch (const std::exception & error) {
            throw std::runtime_error(format("invalid MoE experts entries[%zu]: %s",
                entry_index, error.what()));
        }
        const uint8_t family_bit = llama_moe::routed_family_bit(family);
        if (!family_bit) {
            ++entry_index;
            continue;
        }

        llama_moe_experts_entry entry;
        std::string filename;
        try {
            entry.layer = count(item.at("layer"), "layer");
            entry.tensor_name = item.at("tensor_name").get<std::string>();
            entry.tensor_family = family;
            filename = item.at("repacked_file").get<std::string>();
            entry.type = parse_type(item.at("quant_type").get<std::string>());
            for (const char * key : {"repacked_offset", "exact_byte_length", "bytes_per_expert", "expert_stride"}) {
                const auto & value = item.at(key);
                if (!value.is_number_unsigned() || value.get<uint64_t>() > SIZE_MAX) {
                    throw std::runtime_error(format("invalid %s", key));
                }
            }
            entry.offset = item.at("repacked_offset").get<size_t>();
            entry.tensor_bytes = item.at("exact_byte_length").get<size_t>();
            entry.bytes_per_expert = item.at("bytes_per_expert").get<size_t>();
            entry.expert_stride = item.at("expert_stride").get<size_t>();
            entry.expert_count = item.contains("expert_count")
                ? count(item.at("expert_count"), "expert_count") : n_expert;
        } catch (const std::exception & error) {
            throw std::runtime_error(format("invalid MoE experts entries[%zu] ('%s'): %s",
                entry_index, family.c_str(), error.what()));
        }

        const std::string where = format("MoE experts entry '%s' (layer %d)",
            entry.tensor_name.c_str(), entry.layer);
        if (entry.layer < 0 || entry.tensor_name.empty()) {
            throw std::runtime_error(where + ": invalid layer or tensor name");
        }
        const fs::path relative_file(filename);
        if (!llama_moe::valid_shard_path(relative_file)) {
            throw std::runtime_error(format("%s: invalid repacked_file '%s'", where.c_str(), filename.c_str()));
        }
        entry.path = (manifest_dir / relative_file).lexically_normal().string();

        const bool has_shape = item.contains("shape");
        if (has_shape) {
            const auto & shape = item.at("shape");
            if (!shape.is_array() || shape.size() != entry.shape.size()) {
                throw std::runtime_error(format("%s: shape must be [ne0, ne1, n_expert]", where.c_str()));
            }
            for (size_t i = 0; i < entry.shape.size(); ++i) {
                if (!shape[i].is_number_integer()) {
                    throw std::runtime_error(format("%s: shape[%zu] is not an integer", where.c_str(), i));
                }
                entry.shape[i] = shape[i].get<int64_t>();
                if (entry.shape[i] <= 0) {
                    throw std::runtime_error(format("%s: shape[%zu]=%lld must be positive",
                        where.c_str(), i, (long long) entry.shape[i]));
                }
            }
            if (entry.shape[2] != n_expert) {
                throw std::runtime_error(format("%s: shape[2]=%lld does not match expert_count=%d",
                    where.c_str(), (long long) entry.shape[2], n_expert));
            }
        }

        if (entry.expert_count != n_expert) {
            throw std::runtime_error(format("%s: expert_count=%d does not match model.expert_count=%d",
                where.c_str(), entry.expert_count, n_expert));
        }
        if (entry.bytes_per_expert == 0 ||
            entry.bytes_per_expert > std::numeric_limits<size_t>::max() / (size_t) n_expert) {
            throw std::runtime_error(format("%s: invalid bytes_per_expert=%zu", where.c_str(), entry.bytes_per_expert));
        }
        const size_t expected_tensor_bytes = entry.bytes_per_expert * (size_t) n_expert;
        if (entry.tensor_bytes != expected_tensor_bytes) {
            throw std::runtime_error(format(
                "%s: exact_byte_length=%zu does not match bytes_per_expert=%zu * expert_count=%d (%zu)",
                where.c_str(), entry.tensor_bytes, entry.bytes_per_expert, n_expert, expected_tensor_bytes));
        }
        if (has_shape && !valid_expert_size(entry, entry.shape[0], entry.shape[1])) {
            throw std::runtime_error(format("%s: quant_type/shape disagree with bytes_per_expert=%zu",
                                            where.c_str(), entry.bytes_per_expert));
        }
        entry.compact_q3k = compact && entry.type == GGML_TYPE_Q3_K;
        entry.tiled_source = tiled;
        if (!packed_shards.empty()) {
            const auto found = packed_shards.find(filename);
            if (found == packed_shards.end()) {
                throw std::runtime_error(format("%s: missing Hexagon expert checksum index for '%s'",
                    where.c_str(), filename.c_str()));
            }
            entry.packed = found->second;
        }

        if (entry.offset > std::numeric_limits<size_t>::max() - entry.bytes_per_expert) {
            throw std::runtime_error(format("%s: overflows family extent", where.c_str()));
        }
        const size_t family_end = entry.offset + entry.bytes_per_expert;
        if (entry.expert_stride == 0 || entry.expert_stride < family_end) {
            throw std::runtime_error(format(
                "%s: repacked_offset=%zu + bytes_per_expert=%zu exceeds expert_stride=%zu",
                where.c_str(), entry.offset, entry.bytes_per_expert, entry.expert_stride));
        }
        if ((size_t) (entry.expert_count - 1) >
            (std::numeric_limits<size_t>::max() - family_end) / entry.expert_stride) {
            throw std::runtime_error(format("%s: overflows file extent", where.c_str()));
        }

        const size_t required = (size_t) (entry.expert_count - 1) * entry.expert_stride +
                                family_end;
        auto file = shard_sizes.try_emplace(entry.path, 0);
        if (file.second) {
            std::error_code error;
            const auto length = fs::file_size(entry.path, error);
            if (error || length > SIZE_MAX) {
                throw std::runtime_error(format("%s: cannot determine size of '%s': %s",
                    where.c_str(), entry.path.c_str(), error.message().c_str()));
            }
            file.first->second = (size_t) length;
        }
        const size_t file_size = file.first->second;
        if (entry.packed) {
            const size_t packed_required = entry.packed->stride * (size_t) n_expert;
            if (file_size < packed_required) {
                throw std::runtime_error(format(
                    "%s: file '%s' size %zu is smaller than checksum stride %zu x %d (%zu)",
                    where.c_str(), entry.path.c_str(), file_size, entry.packed->stride,
                    n_expert, packed_required));
            }
        } else if (!tiled && file_size < required) {
            throw std::runtime_error(format(
                "%s: file '%s' size %zu is smaller than required %zu",
                where.c_str(), entry.path.c_str(), file_size, required));
        }

        auto & layer = layer_layouts_[entry.layer];
        if (layer.families & family_bit) throw std::runtime_error(where + ": duplicate " + family);
        auto inserted = entries.emplace(entry.tensor_name, std::move(entry));
        if (!inserted.second) {
            throw std::runtime_error(format("duplicate tensor '%s' in MoE experts manifest",
                inserted.first->first.c_str()));
        }
        const auto & stored = inserted.first->second;
        layer.families |= family_bit;
        spans[stored.path].push_back(&stored);
        used_files.insert(filename);
        ++entry_index;
    }

    if (entries.empty()) {
        throw std::runtime_error("MoE experts manifest has no routed expert tensors");
    }
    for (const auto & [name, shard] : packed_shards) {
        (void) shard;
        if (used_files.find(name) == used_files.end()) {
            throw std::runtime_error(format(
                "MoE expert checksum index references unused file '%s'", name.c_str()));
        }
    }

    for (const auto & [il, info] : layer_layouts_) {
        if (!llama_moe::moe_expert_layout_valid(info.families)) {
            throw std::runtime_error(format("MoE layer %d requires gate+up+down or gate_up+down", il));
        }
    }
    // A raw preadv may skip padding at either end, but never between
    // families. A checksum covers a complete tiled record in manifest order.
    const bool raw = !packed_dir || !*packed_dir;
    for (auto & [path, group] : spans) {
        std::sort(group.begin(), group.end(), [](const auto * a, const auto * b) { return a->offset < b->offset; });
        const auto * first = group.front();
        size_t end = 0;
        for (const auto * e : group) {
            if (e->expert_stride != first->expert_stride || e->offset < end ||
                (tiled && e->layer != first->layer) || (e->packed && e->offset != end)) {
                throw std::runtime_error(format("MoE layer %d: inconsistent or overlapping %s in '%s'",
                    e->layer, e->tensor_family.c_str(), path.c_str()));
            }
            auto & prev = last_family[e->layer];
            if (prev && (prev->path != path || (raw && e->offset != prev->offset + prev->bytes_per_expert))) {
                throw std::runtime_error(format("MoE layer %d: expert families require one file and contiguous raw ranges", e->layer));
            }
            prev = e;
            end = e->offset + e->bytes_per_expert;
        }
        if (first->packed && end != first->expert_stride) {
            throw std::runtime_error("offline tiled expert families do not cover the manifest record");
        }
    }

    // 可选：打包文件里的专家置换。T-0055 的 order.json 与 pack_hexagon.py 都采用
    // `orders[layer]` = position -> logical；这里在加载时转成 logical -> position，
    // 运行时只拿它算文件 offset，slot/LRU/router 仍全部使用逻辑 id。
    // 旧包可能没有 expert_order；打包期元数据不参与加载期重算。
    if (manifest.contains("expert_order")) {
        const auto & order_doc = manifest.at("expert_order");
        if (!order_doc.is_object()) {
            throw std::runtime_error("MoE expert_order must be an object");
        }
        if (order_doc.contains("format") &&
            order_doc.value("format", std::string()) != "dpsk-pack-order-v1") {
            throw std::runtime_error(format("unsupported MoE expert_order format '%s'",
                order_doc.value("format", std::string()).c_str()));
        }
        const std::string direction = order_doc.value("direction", std::string("position_to_logical"));
        bool position_to_logical = true;
        if (direction == "position_to_logical" || direction == "position->logical") {
            position_to_logical = true;
        } else if (direction == "logical_to_position" || direction == "logical->position") {
            position_to_logical = false;
        } else {
            throw std::runtime_error(format("unsupported MoE expert_order direction '%s'",
                direction.c_str()));
        }
        if (!order_doc.contains("orders") || !order_doc.at("orders").is_object()) {
            throw std::runtime_error("MoE expert_order.orders must be an object keyed by layer");
        }
        for (const auto & item : order_doc.at("orders").items()) {
            const int32_t layer = parse_layer_key(item.key());
            if (layer_layouts_.find(layer) == layer_layouts_.end()) {
                throw std::runtime_error(format(
                    "MoE expert_order has layer %d with no routed expert tensors", layer));
            }
            const std::string where = "orders[" + item.key() + "]";
            const std::vector<int32_t> values = parse_bijection(item.value(), n_expert, where);
            std::vector<int32_t> logical_to_position((size_t) n_expert);
            if (position_to_logical) {
                for (int32_t position = 0; position < n_expert; ++position) {
                    logical_to_position[(size_t) values[(size_t) position]] = position;
                }
            } else {
                logical_to_position = values;
            }
            if (!expert_order_.emplace(layer, std::move(logical_to_position)).second) {
                throw std::runtime_error(format("MoE expert_order repeats layer %d", layer));
            }
        }
        for (const auto & item : layer_layouts_) {
            const auto layer = item.first;
            if (expert_order_.find(layer) == expert_order_.end()) {
                throw std::runtime_error(format(
                    "MoE expert_order is missing layer %d", layer));
            }
        }
        LLAMA_LOG_INFO("%s: loaded expert order for %zu layers (%s)\n",
            __func__, expert_order_.size(), direction.c_str());
    }
}

std::vector<llama_moe::moe_layer_execution> llama_moe_experts::compile_execution(
        const llama_moe::moe_model_declaration & decl) const {
    using namespace llama_moe;
    if (decl.meta.n_expert != (uint32_t) n_expert || decl.meta.n_expert_used != (uint32_t) n_expert_used) {
        throw std::runtime_error("MoE experts expert counts do not match model metadata");
    }
    if (!model_arch.empty() && decl.arch != LLM_ARCH_UNKNOWN && model_arch != llm_arch_name(decl.arch)) {
        throw std::runtime_error(format("MoE expert manifest arch '%s' differs from GGUF '%s'",
            model_arch.c_str(), llm_arch_name(decl.arch)));
    }
    for (const auto & [il, layout] : layer_layouts_) {
        const auto * layer = decl.at(il);
        if (!layer || layer->ffn != moe_layer_ffn::MOE_LAYER_FFN_ROUTED ||
                !moe_model_supports_layout(decl.spec, layout.families) ||
                !moe_model_supports_layer_layout(*layer, layout.families)) {
            throw std::runtime_error(format("MoE expert layer %d: incompatible %s layout",
                il, moe_expert_layout_name(layout.families)));
        }
    }
    std::vector<moe_layer_execution> plan;
    plan.reserve(decl.layers.size());
    for (size_t il = 0; il < decl.layers.size(); ++il) {
        const auto & layer = decl.layers[il];
        const auto it = layer_layouts_.find((int32_t) il);
        const uint8_t families = it == layer_layouts_.end() ? 0 : it->second.families;
        plan.push_back(compile_moe_layer_execution(decl.spec, layer, families, true));
        if (layer.stage == moe_layer_stage::MOE_LAYER_STAGE_TRUNK && layer.ffn == moe_layer_ffn::MOE_LAYER_FFN_ROUTED && !plan.back().slots) {
            throw std::runtime_error(format("MoE experts missing routed layer %zu", il));
        }
    }

    // This is before allocating the bank. The binding site also checks the
    // actual GGUF tensor because it may have a different quantization.
    for (const auto & [name, e] : entries) {
        const auto family = routed_family_bit(e.tensor_family);
        const auto role = expert_families[expert_family_index(family)].tensor;
        if (name != LLM_TN(decl.arch)(role, "weight", e.layer)) {
            throw std::runtime_error(format("MoE expert name '%s' differs from declared layer %d and family '%s'",
                name.c_str(), e.layer, e.tensor_family.c_str()));
        }
        const auto [cols, rows] = expert_shape(family, decl.meta);
        if (e.shape[0] && (e.shape[0] != cols || e.shape[1] != rows)) {
            throw std::runtime_error(format("MoE expert layer %d: shape mismatch for '%s'", e.layer, name.c_str()));
        }
        if (!valid_expert_size(e, cols, rows)) {
            throw std::runtime_error(format("MoE expert layer %d: byte size mismatch for '%s'", e.layer, name.c_str()));
        }
    }
    return plan;
}

const llama_moe_experts_entry * llama_moe_experts::find(const char * tensor_name) const {
    const auto found = entries.find(tensor_name);
    return found == entries.end() ? nullptr : &found->second;
}

bool llama_moe_experts::packed_index_complete() const {
    return !entries.empty() && std::all_of(entries.begin(), entries.end(),
        [](const auto & item) { return item.second.packed != nullptr; });
}

const std::vector<int32_t> * llama_moe_experts::expert_order(int32_t layer) const {
    const auto found = expert_order_.find(layer);
    return found == expert_order_.end() ? nullptr : &found->second;
}

llama_moe::expert_layout llama_moe_experts::plan_layout(
        const llama_moe::moe_model_declaration & decl,
        const std::vector<ggml_backend_dev_t> & layer_devices) const {
    using namespace llama_moe;
    expert_layout out;
    std::map<std::string, size_t> shard_strides;
    for (const auto & item : entries) {
        const auto & e = item.second;
        if (size_t(e.layer) >= layer_devices.size()) continue; // MTP tail loaded separately
        const auto family = routed_family_bit(e.tensor_family);
        const int index = expert_family_index(family);
        const auto [cols, rows] = expert_shape(family, decl.meta);
        auto dev = layer_devices[e.layer];
        auto buft = dev ? ggml_backend_dev_buffer_type(dev) : nullptr;
        ggml_tensor src{};
        src.type = e.type;
        src.ne[0] = cols;
        src.ne[1] = rows;
        const size_t packed = llama_moe_detail::moe_packed_slot_bytes(buft, &src, e.compact_q3k);
        if (tiled) {
            if (!packed) throw std::runtime_error("backend cannot pack tiled expert " + e.tensor_name);
            auto & stride = shard_strides[e.path];
            if (packed > SIZE_MAX - stride) throw std::overflow_error("MoE tiled stride overflow");
            stride += packed;
        }
        out.add(e.layer, {index, dev, e.type, cols, rows, e.compact_q3k, e.bytes_per_expert, packed,
                          buft ? ggml_backend_buft_get_alignment(buft) : 1});
    }
    for (const auto & item : entries) {
        const auto & e = item.second;
        if (!tiled || size_t(e.layer) >= layer_devices.size()) continue;
        const auto it = shard_strides.find(e.path);
        if (it == shard_strides.end()) continue;
        const auto stride = it->second;
        if ((e.packed && e.packed->stride != stride) || stride > SIZE_MAX / size_t(n_expert) ||
            shard_sizes.at(e.path) < stride * size_t(n_expert)) {
            throw std::runtime_error("MoE tiled shard does not match the backend stride: " + e.path);
        }
        shard_strides.erase(e.path);
    }
    out.finish();
    return out;
}

uint64_t llama_moe_detail::moe_backing_bytes(ggml_backend_buffer_t buffer) {
    auto dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buffer));
    auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    using size_fn = uint64_t (*)(ggml_backend_buffer_t);
    auto query = reg ? (size_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_fixedva_map_size") : nullptr;
    const auto bytes = query ? query(buffer) : 0;
    return bytes ? bytes : ggml_backend_buffer_get_size(buffer);
}

size_t llama_moe_detail::moe_packed_slot_bytes(ggml_backend_buffer_type_t buft, const ggml_tensor * src, bool compact_q3k) {
    if (!buft || !src) {
        return 0;
    }
    auto dev = ggml_backend_buft_get_device(buft);
    auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (!reg) {
        return 0;
    }
    if (src->buffer) {
        using slot_size_fn = size_t (*)(const ggml_tensor *);
        if (auto slot_size = (slot_size_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_moe_expert_slot_size")) {
            return slot_size(src);
        }
    }
    using pack_fn = size_t (*)(void *, const void *, int, int64_t, int64_t);
    auto pack = (pack_fn) ggml_backend_reg_get_proc_address(reg, compact_q3k ?
        "ggml_backend_pack_moe_expert_compact" : "ggml_backend_pack_moe_expert");
    return pack ? pack(nullptr, nullptr, src->type, src->ne[0], src->ne[1]) : 0;
}

bool llama_moe::expert_layout::supports_shared_prefill() const {
    using wide_ok_fn = bool (*)(ggml_backend_buffer_type_t);
    std::set<ggml_backend_dev_t> checked;
    for (const auto & group : groups) {
        auto dev = group.first.device;
        if (!checked.insert(dev).second) continue;
        auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        auto buft = dev ? ggml_backend_dev_buffer_type(dev) : nullptr;
        if (!reg || !buft) return false;
        auto wide_ok = (wide_ok_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_chunk_routes_wide_supported");
        if (!wide_ok || !wide_ok(buft) ||
            !ggml_backend_reg_get_proc_address(reg, "ggml_backend_chunk_routes_bind_wide") ||
            !ggml_backend_reg_get_proc_address(reg, "ggml_backend_chunk_routes_unbind") ||
            !ggml_backend_reg_get_proc_address(reg, "ggml_backend_chunk_fd") ||
            !ggml_backend_reg_get_proc_address(reg, "ggml_backend_buffer_sync")) return false;
    }
    return !checked.empty();
}
