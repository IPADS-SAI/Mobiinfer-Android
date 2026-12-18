#pragma once

#include "src/llama-moe-profile.h"

#include <nlohmann/json.hpp>

#include <limits>
#include <string>
#include <utility>

namespace mobiinfer {

// Reuse canonical MoE profile schema types and validators from src/llama-moe-profile.h
// instead of maintaining a duplicate parser/settings implementation.
using MoeProfileSettings = llama_moe::moe_profile_settings;
using MoeProfileResult   = llama_moe::moe_profile_result;

namespace moe_profile_detail {

// Validate target structure before comparing so JSON numeric coercion (e.g. 1.0 == 1)
// or unexpected fields cannot pass silently. Keeps relaxed non-empty package_revision
// matching compatible with existing Android envelope tests alongside canonical SHA-256 IDs.
inline const char * invalid_target(const nlohmann::json & target) {
    using namespace llama_moe::moe_profile_detail;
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

} // namespace moe_profile_detail

inline MoeProfileResult parse_moe_profile(const nlohmann::json & document, const nlohmann::json & actual) {
    using llama_moe::moe_profile_detail::integer_in;
    using llama_moe::moe_profile_detail::read_settings;
    std::string id;
    const auto reject = [&](const std::string & reason) { return MoeProfileResult{false, id, reason, {}}; };
    if (!document.is_object()) return reject("invalid moe_profile document");
    const auto it = document.find("moe_profile");
    if (it == document.end() || !it->is_object() || it->size() != 4 ||
        !it->contains("version") || !it->contains("profile_id") ||
        !it->contains("match") || !it->contains("settings")) return reject("invalid moe_profile fields");
    if (!integer_in(it->at("version"), llama_moe::kMoeProfileVersion, llama_moe::kMoeProfileVersion)) {
        return reject("unsupported moe_profile version");
    }
    if (!it->at("profile_id").is_string()) return reject("invalid profile_id");
    id = it->at("profile_id").get<std::string>();
    if (id.empty()) return reject("empty profile_id");

    const auto & expected = it->at("match");
    if (auto key = moe_profile_detail::invalid_target(expected)) return reject(std::string("invalid match: ") + key);
    if (auto key = moe_profile_detail::invalid_target(actual)) return reject(std::string("invalid actual target: ") + key);
    for (const auto & item : expected.items()) {
        if (item.value() != actual.at(item.key())) return reject("match mismatch: " + item.key());
    }
    MoeProfileSettings settings;
    if (!read_settings(it->at("settings"), settings)) return reject("invalid moe_profile settings");
    return {true, std::move(id), {}, settings};
}

} // namespace mobiinfer
