#pragma once

#include "llama-moe-model-spec.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace llama_moe {

inline constexpr int    kMoeProfileVersion         = 1;
inline constexpr size_t kMoeProfileMaxBytes        = 64u * 1024u;
inline constexpr size_t kMoeManifestMaxBytes       = 8u * 1024u * 1024u;
inline constexpr size_t kMoeProfileMaxTokenBytes   = 256u;
inline constexpr int    kMoeProfileMaxJsonDepth    = 16;

// Read-only target identity descriptor matched against a moe_profile v1 document.
struct moe_profile_target {
    std::string device;
    std::string soc;
    std::string backend = "hexagon";
    std::string model_id;
    std::string quant;
    std::string package_revision; // 64-char lowercase hex SHA-256
    std::string runtime_compat;
    std::string mode = "text";    // "text" or "vision"
    int64_t ram_tier_gib = 0;
    int64_t htp_sessions = 0;
    int64_t context_size = 0;
    int64_t budget_mb = 0;
};

// Optional tuning settings declared inside a moe_profile v1 document.
// std::optional preserves explicit 0 / false values distinct from absent fields.
struct moe_profile_settings {
    std::optional<int>  prefetch;
    std::optional<int>  lookahead_horizon;
    std::optional<int>  cache_slots;
    std::optional<int>  io_threads;
    std::optional<int>  draft_n_max;
    std::optional<bool> spec_io_adaptive;
};

struct moe_profile_result {
    bool matched = false;
    std::string profile_id;
    std::string reason;
    moe_profile_settings settings;
};

// Read-only result of inspecting an external MoE experts/manifest.json file.
struct moe_package_inspection {
    bool ok = false;
    std::string reason;
    std::vector<std::string> shard_paths; // sorted, deduplicated relative POSIX shard paths
    int32_t max_layer = -1;
};

namespace moe_profile_detail {

inline constexpr std::array<const char *, 8> kStringMatchKeys = {{
    "device", "soc", "backend", "model_id",
    "quant", "package_revision", "runtime_compat", "mode",
}};

inline constexpr std::array<const char *, 4> kIntMatchKeys = {{
    "ram_tier_gib", "htp_sessions", "context_size", "budget_mb",
}};

inline constexpr size_t kMatchFieldCount =
    kStringMatchKeys.size() + kIntMatchKeys.size();

inline bool valid_profile_token(const std::string & s, size_t max_len = kMoeProfileMaxTokenBytes) {
    if (s.empty() || s.size() > max_len) {
        return false;
    }
    for (unsigned char c : s) {
        if (c < 0x20u || c == 0x7fu) {
            return false;
        }
    }
    return true;
}

inline bool valid_hex_sha256(const std::string & s) {
    if (s.size() != 64u) {
        return false;
    }
    for (unsigned char c : s) {
        const bool is_digit = (c >= '0' && c <= '9');
        const bool is_lower_hex = (c >= 'a' && c <= 'f');
        if (!is_digit && !is_lower_hex) {
            return false;
        }
    }
    return true;
}

inline bool integer_in(const nlohmann::json & value, int64_t lo, int64_t hi) {
    if (lo > hi || !value.is_number_integer()) {
        return false;
    }
    if (value.is_number_unsigned()) {
        if (hi < 0) {
            return false;
        }
        const uint64_t u = value.get<uint64_t>();
        const uint64_t lo_u = lo > 0 ? static_cast<uint64_t>(lo) : 0u;
        return u >= lo_u && u <= static_cast<uint64_t>(hi);
    }
    const int64_t v = value.get<int64_t>();
    return lo <= v && v <= hi;
}

// Lightweight nesting depth check prior to JSON parsing so hostile inputs
// cannot trigger deep recursion inside the parser.
inline bool json_nesting_within_limit(const std::string & text, int max_depth) {
    int depth = 0;
    bool in_string = false;
    bool escaped = false;
    for (unsigned char c : text) {
        if (c == '\0') {
            return false;
        }
        if (in_string) {
            if (escaped) {
                escaped = false;
            } else if (c == '\\') {
                escaped = true;
            } else if (c == '"') {
                in_string = false;
            }
            continue;
        }
        if (c == '"') {
            in_string = true;
        } else if (c == '{' || c == '[') {
            if (++depth > max_depth) {
                return false;
            }
        } else if (c == '}' || c == ']') {
            if (--depth < 0) {
                return false;
            }
        }
    }
    return !in_string && depth == 0;
}

// Validate schema & value ranges before comparing targets so JSON numeric
// coercion (e.g. 1.0 == 1) or unexpected fields can never pass silently.
inline const char * invalid_target(const nlohmann::json & target) {
    if (!target.is_object()) {
        return "target";
    }
    for (const char * key : kStringMatchKeys) {
        const auto it = target.find(key);
        if (it == target.end() || !it->is_string() ||
            !valid_profile_token(it->get_ref<const std::string &>())) {
            return key;
        }
    }
    for (const char * key : kIntMatchKeys) {
        const auto it = target.find(key);
        if (it == target.end() || !integer_in(*it, 1, std::numeric_limits<int64_t>::max())) {
            return key;
        }
    }
    if (target.size() != kMatchFieldCount) {
        return "extra target field";
    }
    if (target.at("backend").get_ref<const std::string &>() != "hexagon") {
        return "backend";
    }
    const auto & mode = target.at("mode").get_ref<const std::string &>();
    if (mode != "text" && mode != "vision") {
        return "mode";
    }
    if (!valid_hex_sha256(target.at("package_revision").get_ref<const std::string &>())) {
        return "package_revision";
    }
    if (!integer_in(target.at("ram_tier_gib"), 1, 1024)) {
        return "ram_tier_gib";
    }
    if (!integer_in(target.at("htp_sessions"), 1, 2)) {
        return "htp_sessions";
    }
    if (!integer_in(target.at("context_size"), 1, 1048576)) {
        return "context_size";
    }
    if (!integer_in(target.at("budget_mb"), 1, 1048576)) {
        return "budget_mb";
    }
    return nullptr;
}

inline bool read_settings(const nlohmann::json & object, moe_profile_settings & out) {
    if (!object.is_object() || object.empty()) {
        return false;
    }
    size_t seen = 0;
    const auto read_int = [&](const char * key, int lo, int hi, std::optional<int> & dst) {
        const auto it = object.find(key);
        if (it == object.end()) {
            return true;
        }
        if (!integer_in(*it, lo, hi)) {
            return false;
        }
        dst = it->get<int>();
        ++seen;
        return true;
    };
    if (const auto it = object.find("spec_io_adaptive"); it != object.end()) {
        if (!it->is_boolean()) {
            return false;
        }
        out.spec_io_adaptive = it->get<bool>();
        ++seen;
    }
    return read_int("prefetch", 0, 16, out.prefetch) &&
           read_int("lookahead_horizon", 1, 4, out.lookahead_horizon) &&
           read_int("cache_slots", 8, 256, out.cache_slots) &&
           read_int("io_threads", 1, 32, out.io_threads) &&
           read_int("draft_n_max", 1, 15, out.draft_n_max) &&
           seen == object.size();
}

inline bool is_routed_family_name(const std::string & name) {
    for (const auto & fam : expert_families) {
        if (name == fam.name) {
            return true;
        }
    }
    return false;
}

// Path-component prefix containment check (immune to "/dir" matching "/dir2").
inline bool path_strictly_within(
        const std::filesystem::path & root,
        const std::filesystem::path & candidate) {
    auto r_it = root.begin();
    auto c_it = candidate.begin();
    for (; r_it != root.end(); ++r_it, ++c_it) {
        if (c_it == candidate.end() || *r_it != *c_it) {
            return false;
        }
    }
    return c_it != candidate.end();
}

} // namespace moe_profile_detail

inline nlohmann::json serialize_moe_profile_target(const moe_profile_target & target) {
    return nlohmann::json{
        { "device",           target.device },
        { "soc",              target.soc },
        { "backend",          target.backend },
        { "model_id",         target.model_id },
        { "quant",            target.quant },
        { "package_revision", target.package_revision },
        { "runtime_compat",   target.runtime_compat },
        { "mode",             target.mode },
        { "ram_tier_gib",     target.ram_tier_gib },
        { "htp_sessions",     target.htp_sessions },
        { "context_size",     target.context_size },
        { "budget_mb",        target.budget_mb },
    };
}

inline nlohmann::json serialize_moe_profile_settings(const moe_profile_settings & settings) {
    nlohmann::json obj = nlohmann::json::object();
    if (settings.prefetch.has_value()) {
        obj["prefetch"] = *settings.prefetch;
    }
    if (settings.lookahead_horizon.has_value()) {
        obj["lookahead_horizon"] = *settings.lookahead_horizon;
    }
    if (settings.cache_slots.has_value()) {
        obj["cache_slots"] = *settings.cache_slots;
    }
    if (settings.io_threads.has_value()) {
        obj["io_threads"] = *settings.io_threads;
    }
    if (settings.draft_n_max.has_value()) {
        obj["draft_n_max"] = *settings.draft_n_max;
    }
    if (settings.spec_io_adaptive.has_value()) {
        obj["spec_io_adaptive"] = *settings.spec_io_adaptive;
    }
    return obj;
}

inline nlohmann::json serialize_moe_profile_document(
        const std::string & profile_id,
        const moe_profile_target & match,
        const moe_profile_settings & settings) {
    return nlohmann::json{
        { "moe_profile", {
            { "version",    kMoeProfileVersion },
            { "profile_id", profile_id },
            { "match",      serialize_moe_profile_target(match) },
            { "settings",   serialize_moe_profile_settings(settings) },
        }},
    };
}

// Read-only parser & exact-target matcher for a moe_profile v1 JSON document.
inline moe_profile_result parse_moe_profile(
        const nlohmann::json & document,
        const nlohmann::json & actual) {
    using namespace moe_profile_detail;
    std::string id;
    const auto reject = [&](const std::string & reason) {
        return moe_profile_result{ false, id, reason, {} };
    };
    if (!document.is_object()) {
        return reject("invalid moe_profile document");
    }
    const auto it = document.find("moe_profile");
    if (it == document.end() || !it->is_object() || it->size() != 4 ||
        !it->contains("version") || !it->contains("profile_id") ||
        !it->contains("match") || !it->contains("settings")) {
        return reject("invalid moe_profile fields");
    }
    if (!integer_in(it->at("version"), kMoeProfileVersion, kMoeProfileVersion)) {
        return reject("unsupported moe_profile version");
    }
    if (!it->at("profile_id").is_string()) {
        return reject("invalid profile_id");
    }
    id = it->at("profile_id").get<std::string>();
    if (!valid_profile_token(id)) {
        return reject("invalid profile_id");
    }

    const auto & expected = it->at("match");
    if (const char * key = invalid_target(expected)) {
        return reject(std::string("invalid match: ") + key);
    }
    if (const char * key = invalid_target(actual)) {
        return reject(std::string("invalid actual target: ") + key);
    }
    for (const char * key : kStringMatchKeys) {
        if (expected.at(key) != actual.at(key)) {
            return reject(std::string("match mismatch: ") + key);
        }
    }
    for (const char * key : kIntMatchKeys) {
        if (expected.at(key) != actual.at(key)) {
            return reject(std::string("match mismatch: ") + key);
        }
    }

    moe_profile_settings settings;
    if (!read_settings(it->at("settings"), settings)) {
        return reject("invalid moe_profile settings");
    }
    return moe_profile_result{ true, std::move(id), {}, settings };
}

inline moe_profile_result parse_moe_profile(
        const nlohmann::json & document,
        const moe_profile_target & actual) {
    return parse_moe_profile(document, serialize_moe_profile_target(actual));
}

// Read-only bounded parser from untrusted UTF-8 JSON text. Never throws on malformed input.
inline moe_profile_result parse_moe_profile_text(
        const std::string & document_text,
        const nlohmann::json & actual,
        size_t max_bytes = kMoeProfileMaxBytes) {
    using namespace moe_profile_detail;
    if (document_text.empty() || document_text.size() > max_bytes) {
        return moe_profile_result{ false, {}, "moe_profile document size out of bounds", {} };
    }
    if (!json_nesting_within_limit(document_text, kMoeProfileMaxJsonDepth)) {
        return moe_profile_result{ false, {}, "invalid moe_profile JSON structure", {} };
    }
    const nlohmann::json parsed = nlohmann::json::parse(document_text, nullptr, /*allow_exceptions=*/false);
    if (parsed.is_discarded()) {
        return moe_profile_result{ false, {}, "malformed moe_profile JSON", {} };
    }
    return parse_moe_profile(parsed, actual);
}

inline moe_profile_result parse_moe_profile_text(
        const std::string & document_text,
        const moe_profile_target & actual,
        size_t max_bytes = kMoeProfileMaxBytes) {
    return parse_moe_profile_text(document_text, serialize_moe_profile_target(actual), max_bytes);
}

// Read-only inspector for an external MoE experts/manifest.json document.
// Validates every routed entry's repacked_file via llama_moe::valid_shard_path().
inline moe_package_inspection inspect_moe_expert_manifest(const nlohmann::json & manifest) {
    using namespace moe_profile_detail;
    moe_package_inspection out;
    if (!manifest.is_object()) {
        out.reason = "manifest root is not an object";
        return out;
    }
    const auto entries_it = manifest.find("entries");
    if (entries_it == manifest.end() || !entries_it->is_array() || entries_it->empty()) {
        out.reason = "manifest missing non-empty entries array";
        return out;
    }
    std::set<std::string> unique_shards;
    for (const auto & item : *entries_it) {
        if (!item.is_object()) {
            out.reason = "manifest entry is not an object";
            return out;
        }
        const auto fam_it = item.find("tensor_family");
        if (fam_it == item.end() || !fam_it->is_string()) {
            out.reason = "manifest entry missing string tensor_family";
            return out;
        }
        const std::string & family = fam_it->get_ref<const std::string &>();
        if (!is_routed_family_name(family)) {
            continue;
        }
        const auto file_it = item.find("repacked_file");
        if (file_it == item.end() || !file_it->is_string()) {
            out.reason = "routed manifest entry missing string repacked_file";
            return out;
        }
        const std::string & shard = file_it->get_ref<const std::string &>();
        if (!valid_shard_path(std::filesystem::path(shard))) {
            out.reason = "unsafe repacked_file path: " + shard;
            return out;
        }
        if (const auto layer_it = item.find("layer"); layer_it != item.end()) {
            if (!integer_in(*layer_it, 0, 4096)) {
                out.reason = "invalid layer index in manifest entry";
                return out;
            }
            out.max_layer = std::max(out.max_layer, layer_it->get<int32_t>());
        }
        unique_shards.insert(shard);
    }
    if (unique_shards.empty()) {
        out.reason = "manifest contains no routed expert entries";
        return out;
    }
    out.shard_paths.assign(unique_shards.begin(), unique_shards.end());
    out.ok = true;
    return out;
}

inline moe_package_inspection inspect_moe_expert_manifest_text(
        const std::string & manifest_text,
        size_t max_bytes = kMoeManifestMaxBytes) {
    moe_package_inspection out;
    if (manifest_text.empty() || manifest_text.size() > max_bytes) {
        out.reason = "manifest size out of bounds";
        return out;
    }
    if (!moe_profile_detail::json_nesting_within_limit(manifest_text, kMoeProfileMaxJsonDepth)) {
        out.reason = "invalid manifest JSON structure";
        return out;
    }
    const nlohmann::json parsed = nlohmann::json::parse(manifest_text, nullptr, /*allow_exceptions=*/false);
    if (parsed.is_discarded()) {
        out.reason = "malformed manifest JSON";
        return out;
    }
    return inspect_moe_expert_manifest(parsed);
}

// Read-only on-disk verification that experts_dir contains a regular, non-empty,
// readable manifest.json and every shard in inspection.shard_paths without
// allowing symlink traversal outside experts_dir.
inline bool verify_moe_package_on_disk(
        const std::filesystem::path & experts_dir,
        const moe_package_inspection & inspection,
        std::string * out_reason = nullptr) {
    const auto fail = [&](const std::string & msg) {
        if (out_reason) {
            *out_reason = msg;
        }
        return false;
    };
    if (!inspection.ok || inspection.shard_paths.empty()) {
        return fail("invalid package inspection");
    }
    std::error_code ec;
    const std::filesystem::path root = std::filesystem::canonical(experts_dir, ec);
    if (ec || !std::filesystem::is_directory(root, ec) || ec) {
        return fail("experts directory does not exist");
    }

    auto verify_one = [&](const std::string & rel) -> bool {
        if (!valid_shard_path(std::filesystem::path(rel))) {
            return fail("unsafe relative package path: " + rel);
        }
        const std::filesystem::path resolved = std::filesystem::canonical(root / rel, ec);
        if (ec) {
            return fail("missing package file: " + rel);
        }
        if (!moe_profile_detail::path_strictly_within(root, resolved)) {
            return fail("package file escapes experts directory: " + rel);
        }
        if (!std::filesystem::is_regular_file(resolved, ec) || ec) {
            return fail("package entry is not a regular file: " + rel);
        }
        const uintmax_t size = std::filesystem::file_size(resolved, ec);
        if (ec || size == 0) {
            return fail("package file is empty: " + rel);
        }
        std::ifstream probe(resolved, std::ios::binary);
        if (!probe.good()) {
            return fail("package file is not readable: " + rel);
        }
        return true;
    };

    if (!verify_one("manifest.json")) {
        return false;
    }
    for (const auto & shard : inspection.shard_paths) {
        if (!verify_one(shard)) {
            return false;
        }
    }
    return true;
}

} // namespace llama_moe
