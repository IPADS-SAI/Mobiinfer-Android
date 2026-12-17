#pragma once

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>

namespace mobiinfer {

struct MoeProfileSettings {
    std::optional<int> prefetch;
    std::optional<int> lookahead_horizon;
    std::optional<int> cache_slots;
    std::optional<int> io_threads;
    std::optional<int> draft_n_max;
    std::optional<bool> spec_io_adaptive;
};

struct MoeProfileResult {
    bool matched = false;
    std::string profile_id;
    std::string reason;
    MoeProfileSettings settings;
};

namespace moe_profile_detail {

constexpr const char * kStringMatchKeys[] = {
    "device", "soc", "backend", "model_id",
    "quant", "package_revision", "runtime_compat", "mode",
};
constexpr const char * kIntMatchKeys[] = {
    "ram_tier_gib", "htp_sessions", "context_size", "budget_mb",
};
constexpr std::size_t kMatchFieldCount =
    sizeof(kStringMatchKeys) / sizeof(kStringMatchKeys[0]) +
    sizeof(kIntMatchKeys) / sizeof(kIntMatchKeys[0]);

inline bool integer_in(const nlohmann::json & value, int64_t lo, int64_t hi) {
    if (!value.is_number_integer()) return false;
    if (value.is_number_unsigned() && value.get<uint64_t>() > uint64_t(hi)) return false;
    const auto v = value.get<int64_t>();
    return lo <= v && v <= hi;
}

// Validate before comparing: JSON equality alone would allow e.g. 1.0 == 1.
inline const char * invalid_target(const nlohmann::json & target) {
    if (!target.is_object()) return "target";
    for (const char * key : kStringMatchKeys) {
        const auto it = target.find(key);
        if (it == target.end() || !it->is_string() || it->get_ref<const std::string &>().empty()) return key;
    }
    for (const char * key : kIntMatchKeys) {
        const auto it = target.find(key);
        if (it == target.end() || !integer_in(*it, 1, std::numeric_limits<int64_t>::max())) return key;
    }
    if (target.size() != kMatchFieldCount) return "extra target field";
    if (target.at("backend") != "hexagon") return "backend";
    if (target.at("mode") != "text" && target.at("mode") != "vision") return "mode";
    if (target.at("htp_sessions") > 2) return "htp_sessions";
    return nullptr;
}

inline bool read_settings(const nlohmann::json & object, MoeProfileSettings & out) {
    if (!object.is_object() || object.empty()) return false;
    size_t seen = 0;
    const auto read = [&](const char * key, int lo, int hi, std::optional<int> & dst) {
        const auto it = object.find(key);
        if (it == object.end()) return true;
        if (!integer_in(*it, lo, hi)) return false;
        dst = it->get<int>();
        ++seen;
        return true;
    };
    if (const auto it = object.find("spec_io_adaptive"); it != object.end()) {
        if (!it->is_boolean()) return false;
        out.spec_io_adaptive = it->get<bool>();
        ++seen;
    }
    return read("prefetch", 0, 16, out.prefetch) &&
           read("lookahead_horizon", 1, 4, out.lookahead_horizon) &&
           read("cache_slots", 8, 256, out.cache_slots) &&
           read("io_threads", 1, 32, out.io_threads) &&
           read("draft_n_max", 1, 15, out.draft_n_max) && seen == object.size();
}

} // namespace moe_profile_detail

inline MoeProfileResult parse_moe_profile(const nlohmann::json & document, const nlohmann::json & actual) {
    using namespace moe_profile_detail;
    std::string id;
    const auto reject = [&](const std::string & reason) { return MoeProfileResult{false, id, reason, {}}; };
    if (!document.is_object()) return reject("invalid moe_profile document");
    const auto it = document.find("moe_profile");
    if (it == document.end() || !it->is_object() || it->size() != 4 ||
        !it->contains("version") || !it->contains("profile_id") ||
        !it->contains("match") || !it->contains("settings")) return reject("invalid moe_profile fields");
    if (!integer_in(it->at("version"), 1, 1)) return reject("unsupported moe_profile version");
    if (!it->at("profile_id").is_string()) return reject("invalid profile_id");
    id = it->at("profile_id").get<std::string>();
    if (id.empty()) return reject("empty profile_id");

    const auto & expected = it->at("match");
    if (auto key = invalid_target(expected)) return reject(std::string("invalid match: ") + key);
    if (auto key = invalid_target(actual)) return reject(std::string("invalid actual target: ") + key);
    for (const auto & item : expected.items()) {
        if (item.value() != actual.at(item.key())) return reject("match mismatch: " + item.key());
    }
    MoeProfileSettings settings;
    if (!read_settings(it->at("settings"), settings)) return reject("invalid moe_profile settings");
    return {true, std::move(id), {}, settings};
}

} // namespace mobiinfer
