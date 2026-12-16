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
#include <stdexcept>
#include <unordered_set>

#if defined(__linux__) && defined(__aarch64__) && !defined(__AARCH64EB__) && (defined(__GNUC__) || defined(__clang__))
#define LLAMA_MOE_ARM_CRC32
#include <arm_acle.h>
#include <arm_neon.h>
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif

namespace {

constexpr uint32_t crc32_polynomial = 0xedb88320u;

#ifdef LLAMA_MOE_ARM_CRC32
// Multiply reflected IEEE CRC32 residues to shift a lane by a number of bytes.
constexpr uint32_t crc_multiply(uint32_t a, uint32_t b) {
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

constexpr uint32_t crc_shift(size_t bytes) {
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

constexpr size_t   k_arm_crc_lane_bytes = 4096u;
constexpr uint32_t k_arm_crc_shift_4096 = crc_shift(k_arm_crc_lane_bytes);
static_assert(k_arm_crc_shift_4096 == 0x09fe548fu, "unexpected IEEE CRC32 4096-byte shift constant");

static inline uint64_t load_u64_le(const uint8_t * ptr) {
    uint64_t word = 0;
    std::memcpy(&word, ptr, sizeof(word));
    return word;
}

static inline uint32_t load_u32_le(const uint8_t * ptr) {
    uint32_t word = 0;
    std::memcpy(&word, ptr, sizeof(word));
    return word;
}

static inline uint16_t load_u16_le(const uint8_t * ptr) {
    uint16_t word = 0;
    std::memcpy(&word, ptr, sizeof(word));
    return word;
}

__attribute__((target("+crc")))
uint32_t crc32_arm_tail(uint32_t crc, const uint8_t * data, size_t size) {
    while (size >= sizeof(uint64_t)) {
        crc = __crc32d(crc, load_u64_le(data));
        data += sizeof(uint64_t);
        size -= sizeof(uint64_t);
    }
    if (size >= sizeof(uint32_t)) {
        crc = __crc32w(crc, load_u32_le(data));
        data += sizeof(uint32_t);
        size -= sizeof(uint32_t);
    }
    if (size >= sizeof(uint16_t)) {
        crc = __crc32h(crc, load_u16_le(data));
        data += sizeof(uint16_t);
        size -= sizeof(uint16_t);
    }
    if (size) {
        crc = __crc32b(crc, *data);
    }
    return crc;
}

#ifdef HWCAP_PMULL
// ARMv8 NEON 4-way 128-bit PMULL folding (64 B/iter = 1 cache line/iter) with
// hardware __crc32d reduction & tail.
// Reflected IEEE 802.3 fold constants for shifting a 128-bit vector (lo64, hi64)
// forward by D bytes: k_lo = refl32(x^(8*D+32) mod P) << 1, k_hi = refl32(x^(8*D-32) mod P) << 1.
__attribute__((target("+crc,+crypto")))
static inline uint64x2_t pmull_fold_128(uint64x2_t v, poly64x2_t k_vec) {
    const poly64x2_t vp = vreinterpretq_p64_u64(v);
    const poly128_t lo = vmull_p64(vgetq_lane_p64(vp, 0), vgetq_lane_p64(k_vec, 0));
    const poly128_t hi = vmull_high_p64(vp, k_vec);
    return veorq_u64(vreinterpretq_u64_p128(lo), vreinterpretq_u64_p128(hi));
}

__attribute__((target("+crc,+crypto")))
uint32_t crc32_arm_pmull(uint32_t crc, const uint8_t * data, size_t size) {
    if (size < 64u) {
        return crc32_arm_tail(crc, data, size);
    }

    // Align pointer to 16 bytes so every 64-byte NEON load is cache-line aligned.
    const size_t align = (16u - ((uintptr_t) data & 15u)) & 15u;
    if (align > 0 && size >= align + 64u) {
        for (size_t i = 0; i < align; ++i) {
            crc = __crc32b(crc, *data++);
        }
        size -= align;
    }

    uint64x2_t v0 = vreinterpretq_u64_u8(vld1q_u8(data));
    uint64x2_t v1 = vreinterpretq_u64_u8(vld1q_u8(data + 16));
    uint64x2_t v2 = vreinterpretq_u64_u8(vld1q_u8(data + 32));
    uint64x2_t v3 = vreinterpretq_u64_u8(vld1q_u8(data + 48));
    const uint64x2_t init_vec = { (uint64_t) crc, 0ull };
    v0 = veorq_u64(v0, init_vec);
    data += 64u;
    size -= 64u;

    const poly64x2_t k64 = { (poly64_t) 0x154442bd4ull, (poly64_t) 0x1c6e41596ull };
    while (size >= 64u) {
        __builtin_prefetch(data + 512, 0, 0);
        const uint64x2_t d0 = vreinterpretq_u64_u8(vld1q_u8(data));
        const uint64x2_t d1 = vreinterpretq_u64_u8(vld1q_u8(data + 16));
        const uint64x2_t d2 = vreinterpretq_u64_u8(vld1q_u8(data + 32));
        const uint64x2_t d3 = vreinterpretq_u64_u8(vld1q_u8(data + 48));
        v0 = veorq_u64(pmull_fold_128(v0, k64), d0);
        v1 = veorq_u64(pmull_fold_128(v1, k64), d1);
        v2 = veorq_u64(pmull_fold_128(v2, k64), d2);
        v3 = veorq_u64(pmull_fold_128(v3, k64), d3);
        data += 64u;
        size -= 64u;
    }

    // Parallel fold 4 x 128-bit vectors -> 1 x 128-bit vector.
    const poly64x2_t k48 = { (poly64_t) 0x03db1ecdcull, (poly64_t) 0x174359406ull };
    const poly64x2_t k32 = { (poly64_t) 0x0f1da05aaull, (poly64_t) 0x15a546366ull };
    const poly64x2_t k16 = { (poly64_t) 0x1751997d0ull, (poly64_t) 0x0ccaa009eull };

    uint64x2_t v = veorq_u64(
        veorq_u64(v3, pmull_fold_128(v0, k48)),
        veorq_u64(pmull_fold_128(v1, k32), pmull_fold_128(v2, k16)));

    while (size >= 16u) {
        const uint64x2_t d = vreinterpretq_u64_u8(vld1q_u8(data));
        v = veorq_u64(pmull_fold_128(v, k16), d);
        data += 16u;
        size -= 16u;
    }

    // Exact 128-bit -> 32-bit reduction using two hardware __crc32d instructions.
    crc = __crc32d(0u, vgetq_lane_u64(v, 0));
    crc = __crc32d(crc, vgetq_lane_u64(v, 1));
    return crc32_arm_tail(crc, data, size);
}
#endif // HWCAP_PMULL

// Hardware CRC32 fallback when HWCAP_CRC32 is present without HWCAP_PMULL:
// fixed L1-resident 4 KiB x 3-lane chunks (12 KiB working set) with constexpr
// shift constant (zero runtime crc_shift calls) and 4x unrolled inner loop.
__attribute__((target("+crc")))
uint32_t crc32_arm(uint32_t crc, const uint8_t * data, size_t size) {
    constexpr size_t k_chunk = 3u * k_arm_crc_lane_bytes;
    while (size >= k_chunk) {
        const uint8_t * p0 = data;
        const uint8_t * p1 = data + k_arm_crc_lane_bytes;
        const uint8_t * p2 = data + 2u * k_arm_crc_lane_bytes;
        uint32_t crc1 = 0;
        uint32_t crc2 = 0;
        for (size_t i = 0; i < k_arm_crc_lane_bytes; i += 32u) {
            crc  = __crc32d(crc,  load_u64_le(p0 + i));
            crc1 = __crc32d(crc1, load_u64_le(p1 + i));
            crc2 = __crc32d(crc2, load_u64_le(p2 + i));
            crc  = __crc32d(crc,  load_u64_le(p0 + i + 8u));
            crc1 = __crc32d(crc1, load_u64_le(p1 + i + 8u));
            crc2 = __crc32d(crc2, load_u64_le(p2 + i + 8u));
            crc  = __crc32d(crc,  load_u64_le(p0 + i + 16u));
            crc1 = __crc32d(crc1, load_u64_le(p1 + i + 16u));
            crc2 = __crc32d(crc2, load_u64_le(p2 + i + 16u));
            crc  = __crc32d(crc,  load_u64_le(p0 + i + 24u));
            crc1 = __crc32d(crc1, load_u64_le(p1 + i + 24u));
            crc2 = __crc32d(crc2, load_u64_le(p2 + i + 24u));
        }
        crc = crc_multiply(k_arm_crc_shift_4096, crc) ^ crc1;
        crc = crc_multiply(k_arm_crc_shift_4096, crc) ^ crc2;
        data += k_chunk;
        size -= k_chunk;
    }
    return crc32_arm_tail(crc, data, size);
}
#endif

// Portable slice-by-8 IEEE 802.3 CRC32 fallback (4x-5x faster than byte-at-a-time on host CPUs).
const std::array<std::array<uint32_t, 256>, 8> & crc32_slice8_tables() {
    static const std::array<std::array<uint32_t, 256>, 8> tables = [] {
        std::array<std::array<uint32_t, 256>, 8> t {};
        for (uint32_t i = 0; i < 256u; ++i) {
            uint32_t crc = i;
            for (int bit = 0; bit < 8; ++bit) {
                crc = (crc >> 1) ^ ((crc & 1u) ? crc32_polynomial : 0u);
            }
            t[0][i] = crc;
        }
        for (size_t s = 1; s < 8u; ++s) {
            for (uint32_t i = 0; i < 256u; ++i) {
                const uint32_t prev = t[s - 1][i];
                t[s][i] = (prev >> 8) ^ t[0][prev & 0xffu];
            }
        }
        return t;
    }();
    return tables;
}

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

bool routed_family(const std::string & family) {
    return llama_moe::routed_family_bit(family) != 0;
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
    if (!bytes || size == 0) {
        return checksum;
    }
    const auto * data = static_cast<const uint8_t *>(bytes);
#ifdef LLAMA_MOE_ARM_CRC32
    static const unsigned long hwcap = getauxval(AT_HWCAP);
#ifdef HWCAP_PMULL
    static const bool has_pmull_crc = (hwcap & (HWCAP_CRC32 | HWCAP_PMULL)) == (HWCAP_CRC32 | HWCAP_PMULL);
    if (has_pmull_crc) {
        return ~crc32_arm_pmull(~checksum, data, size);
    }
#endif
    static const bool has_crc32 = (hwcap & HWCAP_CRC32) != 0;
    if (has_crc32) {
        return ~crc32_arm(~checksum, data, size);
    }
#endif
    const auto & t = crc32_slice8_tables();
    uint32_t crc = ~checksum;
    while (size >= 8u) {
        const uint32_t lo =
            (uint32_t) data[0] |
            ((uint32_t) data[1] << 8) |
            ((uint32_t) data[2] << 16) |
            ((uint32_t) data[3] << 24);
        const uint32_t hi =
            (uint32_t) data[4] |
            ((uint32_t) data[5] << 8) |
            ((uint32_t) data[6] << 16) |
            ((uint32_t) data[7] << 24);
        const uint32_t c0 = crc ^ lo;
        crc = t[7][c0 & 0xffu] ^
              t[6][(c0 >> 8) & 0xffu] ^
              t[5][(c0 >> 16) & 0xffu] ^
              t[4][(c0 >> 24) & 0xffu] ^
              t[3][hi & 0xffu] ^
              t[2][(hi >> 8) & 0xffu] ^
              t[1][(hi >> 16) & 0xffu] ^
              t[0][(hi >> 24) & 0xffu];
        data += 8u;
        size -= 8u;
    }
    while (size--) {
        crc = (crc >> 8) ^ t[0][(crc ^ *data++) & 0xffu];
    }
    return ~crc;
}

llama_moe_experts::llama_moe_experts(const char * input_path) {
    namespace fs = std::filesystem;

    if (!input_path || input_path[0] == '\0') {
        throw std::invalid_argument("MoE experts path is empty");
    }

    const fs::path input(input_path);
    const fs::path manifest_path = fs::is_directory(input) ? input / "manifest.json" : input;
    const fs::path manifest_dir = manifest_path.parent_path();

    std::ifstream stream(manifest_path);
    if (!stream.is_open()) {
        throw std::runtime_error(format("failed to open MoE experts manifest '%s'", manifest_path.string().c_str()));
    }

    nlohmann::json manifest;
    stream >> manifest;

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
    pack_layout_ = llama_moe::parse_moe_pack_layout(backend_layout);
    const bool compact = pack_layout_ == llama_moe::moe_pack_layout::MOE_PACK_LAYOUT_HEXAGON_TILED_Q3K_COMPACT_V1;
    const char * packed_dir = std::getenv("LLAMA_MOE_HTP_PACKED_DIR");
    if (manifest.contains("backend_layout")) {
        if (!llama_moe::moe_pack_is_tiled(pack_layout_)) {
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

    const auto & model = manifest.at("model");
    model_arch_ = model.value("arch", std::string());
    n_expert = model.at("expert_count").get<int32_t>();
    n_expert_used = model.at("expert_used_count").get<int32_t>();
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
            const fs::path filename(name);
            auto packed = std::make_shared<llama_moe_packed_shard>();
            const auto & stride = shard.at("stride");
            const auto & checksums = shard.at("crc32");
            if (!llama_moe::valid_shard_path(filename) ||
                !stride.is_number_unsigned() || stride.get<uint64_t>() == 0 ||
                stride.get<uint64_t>() > std::numeric_limits<size_t>::max() / (size_t) n_expert ||
                !checksums.is_array() || checksums.size() != (size_t) n_expert) {
                throw std::runtime_error("invalid Hexagon packed expert shard: " + name);
            }
            packed->stride = stride.get<size_t>();
            packed->checksums.reserve(n_expert);
            for (const auto & value : checksums) {
                if (!value.is_number_unsigned() || value.get<uint64_t>() > UINT32_MAX) {
                    throw std::runtime_error("invalid Hexagon expert checksum: " + name);
                }
                packed->checksums.push_back(value.get<uint32_t>());
            }
            if (shard.contains("materialized_experts")) {
                const auto & materialized = shard.at("materialized_experts");
                if (!materialized.is_array()) {
                    throw std::runtime_error("invalid Hexagon materialized expert list: " + name);
                }
                packed->materialized.assign((size_t) n_expert, 0);
                for (const auto & value : materialized) {
                    if (!value.is_number_unsigned() || value.get<uint64_t>() >= (uint64_t) n_expert) {
                        throw std::runtime_error("invalid Hexagon materialized expert index: " + name);
                    }
                    packed->materialized[value.get<size_t>()] = 1;
                }
            }
            packed_shards.emplace(name, std::move(packed));
        }
    }
    if (compact && packed_shards.empty()) {
        throw std::runtime_error("compact Q3_K experts require a checksum index");
    }

    std::unordered_set<int32_t> layers;
    for (const auto & item : manifest.at("entries")) {
        const std::string family = item.at("tensor_family").get<std::string>();
        if (!routed_family(family)) {
            continue;
        }

        llama_moe_experts_entry entry;
        entry.layer = item.at("layer").get<int32_t>();
        entry.tensor_name = item.at("tensor_name").get<std::string>();
        entry.tensor_family = family;
        const auto filename = item.at("repacked_file").get<std::string>();
        if (!llama_moe::valid_shard_path(filename)) {
            throw std::runtime_error(format("invalid MoE experts shard path '%s'", filename.c_str()));
        }
        entry.path = (manifest_dir / filename).string();
        entry.type = parse_type(item.at("quant_type").get<std::string>());
        entry.offset = item.at("repacked_offset").get<size_t>();
        entry.tensor_bytes = item.at("exact_byte_length").get<size_t>();
        entry.bytes_per_expert = item.at("bytes_per_expert").get<size_t>();
        entry.expert_stride = item.at("expert_stride").get<size_t>();
        entry.expert_count = item.value(
            "expert_count",
            entry.bytes_per_expert == 0 ? 0 : (int32_t) (entry.tensor_bytes / entry.bytes_per_expert));
        if (item.contains("shape") && item.at("shape").is_array() && item.at("shape").size() == 3) {
            const auto & shape = item.at("shape");
            if (shape[0].is_number_integer() && shape[1].is_number_integer() && shape[2].is_number_integer()) {
                entry.shape = { shape[0].get<int64_t>(), shape[1].get<int64_t>(), shape[2].get<int64_t>() };
            }
        }
        entry.compact_q3k = llama_moe::moe_pack_is_compact_q3k(pack_layout_, entry.type);
        if (!packed_shards.empty()) {
            const auto found = packed_shards.find(filename);
            if (found == packed_shards.end()) {
                throw std::runtime_error("missing Hexagon expert checksums: " + filename);
            }
            entry.packed = found->second;
        }

        if (entry.layer < 0 || entry.bytes_per_expert == 0 || entry.expert_count != n_expert) {
            throw std::runtime_error(format("invalid MoE experts entry '%s'", entry.tensor_name.c_str()));
        }
        if (entry.offset > std::numeric_limits<size_t>::max() - entry.bytes_per_expert) {
            throw std::runtime_error(format("MoE experts entry '%s' overflows family extent", entry.tensor_name.c_str()));
        }
        const size_t family_end = entry.offset + entry.bytes_per_expert;
        if (entry.expert_stride < family_end) {
            throw std::runtime_error(format("invalid expert stride for MoE experts entry '%s'", entry.tensor_name.c_str()));
        }
        if ((size_t) (entry.expert_count - 1) >
            (std::numeric_limits<size_t>::max() - family_end) / entry.expert_stride) {
            throw std::runtime_error(format("MoE experts entry '%s' overflows file extent", entry.tensor_name.c_str()));
        }

        const size_t required = (size_t) (entry.expert_count - 1) * entry.expert_stride +
                                family_end;
        std::error_code error;
        const size_t file_size = (size_t) fs::file_size(entry.path, error);
        if (error || (entry.packed ? file_size != entry.packed->stride * (size_t) n_expert : file_size < required)) {
            throw std::runtime_error(format(
                "MoE experts file '%s' is too small for tensor '%s'",
                entry.path.c_str(), entry.tensor_name.c_str()));
        }

        bytes_per_slot += entry.bytes_per_expert;
        layers.insert(entry.layer);
        layer_families_[entry.layer] |= llama_moe::routed_family_bit(family);
        if (!entries.emplace(entry.tensor_name, std::move(entry)).second) {
            throw std::runtime_error("duplicate tensor in MoE experts manifest");
        }
    }

    if (entries.empty()) {
        throw std::runtime_error("MoE experts manifest has no routed expert tensors");
    }
    n_layer = (int32_t) layers.size();

    // 可选：打包文件里的专家置换。T-0055 的 order.json 与 pack_hexagon.py 都采用
    // `orders[layer]` = position -> logical；这里在加载时转成 logical -> position，
    // 运行时只拿它算文件 offset，slot/LRU/router 仍全部使用逻辑 id。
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
            const std::string where = "orders[" + item.key() + "]";
            std::vector<int32_t> values = parse_bijection(item.value(), n_expert, where);
            if (position_to_logical) {
                // values 是 position -> logical；转成运行时要的 logical -> position。
                std::vector<int32_t> inverse((size_t) n_expert);
                for (int32_t position = 0; position < n_expert; ++position) {
                    inverse[(size_t) values[(size_t) position]] = position;
                }
                values.swap(inverse);
            }
            // direction=logical_to_position 时 values 已经是 logical -> position。
            if (!expert_order_.emplace(layer, std::move(values)).second) {
                throw std::runtime_error(format("MoE expert_order repeats layer %d", layer));
            }
        }
        for (const int32_t layer : layers) {
            if (expert_order_.find(layer) == expert_order_.end()) {
                throw std::runtime_error(format(
                    "MoE expert_order is missing layer %d", layer));
            }
        }
        if (expert_order_.size() != layers.size()) {
            throw std::runtime_error("MoE expert_order has layers with no routed expert tensors");
        }
        order_enabled = true;
        const char * env = std::getenv("LLAMA_MOE_EXPERT_ORDER");
        if (env && std::strcmp(env, "0") == 0) {
            order_enabled = false;
            LLAMA_LOG_INFO("%s: LLAMA_MOE_EXPERT_ORDER=0, using identity expert order\n", __func__);
        } else {
            LLAMA_LOG_INFO("%s: loaded expert order for %zu layers (position -> logical in manifest)\n",
                __func__, expert_order_.size());
        }
    }
}

const llama_moe_experts_entry * llama_moe_experts::find(const char * tensor_name) const {
    const auto found = entries.find(tensor_name);
    return found == entries.end() ? nullptr : &found->second;
}

bool llama_moe_experts::packed_index_complete() const {
    return !entries.empty() && std::all_of(entries.begin(), entries.end(),
        [](const auto & item) { return item.second.packed != nullptr; });
}

int32_t llama_moe_experts::expert_count() const {
    return n_expert;
}

int32_t llama_moe_experts::expert_used_count() const {
    return n_expert_used;
}

int32_t llama_moe_experts::layer_count() const {
    return n_layer;
}

size_t llama_moe_experts::bytes_per_slot_all_layers() const {
    return bytes_per_slot;
}

const std::vector<int32_t> * llama_moe_experts::expert_order(int32_t layer) const {
    if (!order_enabled) {
        return nullptr;
    }
    const auto found = expert_order_.find(layer);
    return found == expert_order_.end() ? nullptr : &found->second;
}

bool llama_moe_experts::has_expert_order() const {
    return order_enabled;
}

llama_moe::moe_pack_layout llama_moe_experts::pack_layout() const {
    return pack_layout_;
}

const std::string & llama_moe_experts::model_arch() const {
    return model_arch_;
}

uint8_t llama_moe_experts::layer_families(int32_t layer) const {
    const auto found = layer_families_.find(layer);
    return found == layer_families_.end() ? 0 : found->second;
}

llama_moe::moe_file_pos llama_moe_experts::file_pos_for(int32_t layer, llama_moe::moe_logical_id logical) const {
    return llama_moe::resolve_file_pos(logical, expert_order(layer), n_expert);
}

std::vector<llama_moe::moe_layer_execution> llama_moe_experts::compile_execution(
        const llama_moe::moe_model_declaration & decl) const {
    using namespace llama_moe;
    if (decl.meta.n_expert != (uint32_t) n_expert || decl.meta.n_expert_used != (uint32_t) n_expert_used) {
        throw std::runtime_error("MoE experts expert counts do not match model metadata");
    }
    if (!model_arch_.empty() && decl.arch != LLM_ARCH_UNKNOWN && model_arch_ != llm_arch_name(decl.arch)) {
        throw std::runtime_error(format("MoE expert manifest arch '%s' differs from GGUF '%s'",
            model_arch_.c_str(), llm_arch_name(decl.arch)));
    }
    for (const auto & [il, families] : layer_families_) {
        const auto * layer = il >= 0 ? decl.at((uint32_t) il) : nullptr;
        if (!layer || layer->ffn != moe_layer_ffn::MOE_LAYER_FFN_ROUTED ||
                !moe_model_supports_layout(decl.spec, families) ||
                !moe_model_supports_layer_layout(*layer, families)) {
            throw std::runtime_error(format("MoE expert layer %d: incompatible %s layout",
                il, moe_expert_layout_name(families)));
        }
    }

    std::vector<moe_layer_execution> plan;
    plan.reserve(decl.layers.size());
    for (size_t il = 0; il < decl.layers.size(); ++il) {
        const auto & layer = decl.layers[il];
        const uint8_t families = layer_families((int32_t) il);
        plan.push_back(compile_moe_layer_execution(decl.spec, layer, families, true));
        if (layer.stage == moe_layer_stage::MOE_LAYER_STAGE_TRUNK &&
                layer.ffn == moe_layer_ffn::MOE_LAYER_FFN_ROUTED &&
                !plan.back().slots) {
            throw std::runtime_error(format("MoE experts missing routed layer %zu", il));
        }
    }

    if (decl.meta.n_embd > 0 && decl.meta.n_ff_exp > 0) {
        for (const auto & [name, e] : entries) {
            const uint8_t family = routed_family_bit(e.tensor_family);
            const llm_tensor role = expert_families[(size_t) expert_family_index(family)].tensor;
            if (decl.arch != LLM_ARCH_UNKNOWN && name != LLM_TN(decl.arch)(role, "weight", e.layer)) {
                throw std::runtime_error(format(
                    "MoE expert name '%s' differs from declared layer %d and family '%s'",
                    name.c_str(), e.layer, e.tensor_family.c_str()));
            }
            const auto [cols, rows] = moe_expert_shape(family, decl.meta);
            if (e.shape[0] > 0 && (e.shape[0] != cols || e.shape[1] != rows)) {
                throw std::runtime_error(format(
                    "MoE expert layer %d: shape mismatch for '%s'", e.layer, name.c_str()));
            }
            if (!moe_expert_bytes_valid(e.type, cols, rows, e.bytes_per_expert)) {
                throw std::runtime_error(format(
                    "MoE expert layer %d: byte size mismatch for '%s'", e.layer, name.c_str()));
            }
        }
    }
    return plan;
}
