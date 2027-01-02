#pragma once

#include "android_env_guard.h"
#include "android_prop_registry.h"
#include "moe_memory.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>

namespace mobiinfer {

// Unified boolean-or-integer JSON field reader shared across runtime.json fields.
inline bool parse_json_bool_or_int(const nlohmann::json & obj, const char * key, bool & out) {
    if (!obj.is_object() || !key || *key == '\0' || !obj.contains(key)) {
        return false;
    }
    const auto & val = obj.at(key);
    if (val.is_boolean()) {
        out = val.get<bool>();
        return true;
    }
    if (val.is_number_integer()) {
        out = val.get<int64_t>() != 0;
        return true;
    }
    return false;
}

// Unified runtime.json paged-KV configuration shared by llama_jni.cpp (dense)
// and moe_runtime.cpp (MoE) so both paths parse and resolve identically.
struct RuntimeKvPagedConfig {
    bool     has_kv_paged = false;
    bool     kv_paged     = false;
    uint32_t page_size    = 0;
    uint32_t init_pages   = 0;
};

inline RuntimeKvPagedConfig parse_runtime_kv_paged_json(const nlohmann::json & cfg) {
    RuntimeKvPagedConfig out{};
    if (!cfg.is_object()) {
        return out;
    }
    out.has_kv_paged = parse_json_bool_or_int(cfg, "kv_paged", out.kv_paged);
    if (cfg.contains("kv_page_size") && cfg["kv_page_size"].is_number_integer()) {
        const int64_t v = cfg["kv_page_size"].get<int64_t>();
        if (v > 0 && v <= INT32_MAX) {
            out.page_size = static_cast<uint32_t>(v);
        }
    }
    if (cfg.contains("kv_paged_init_pages") && cfg["kv_paged_init_pages"].is_number_integer()) {
        const int64_t v = cfg["kv_paged_init_pages"].get<int64_t>();
        if (v > 0 && v <= INT32_MAX) {
            out.init_pages = static_cast<uint32_t>(v);
        }
    }
    return out;
}

inline constexpr size_t kMaxRuntimeJsonBytes = 256 * 1024; // 256 KiB

// Reads and parses `<model_dir>/runtime.json` with a strict 256 KiB cap and
// exception containment. Returns true if the file existed and parsed as a JSON
// object (stored in `out_json`). Returns false when absent (leaving `out_error`
// untouched) or when oversized/malformed/non-object (populating `out_error`).
inline bool load_runtime_json_file(
        const std::string & model_dir,
        nlohmann::json & out_json,
        std::string * out_error = nullptr) {
    if (model_dir.empty()) {
        return false;
    }
    std::ifstream cfg_file(model_dir + "/runtime.json", std::ios::binary);
    if (!cfg_file) {
        return false;
    }
    std::string content;
    content.reserve(4096);
    char buf[4096];
    while (cfg_file.read(buf, sizeof(buf)) || cfg_file.gcount() > 0) {
        const auto got = static_cast<size_t>(cfg_file.gcount());
        if (content.size() + got > kMaxRuntimeJsonBytes) {
            if (out_error) {
                *out_error = "runtime.json exceeds 256 KiB size cap";
            }
            return false;
        }
        content.append(buf, got);
        if (!cfg_file) {
            break;
        }
    }
    try {
        auto parsed = nlohmann::json::parse(content);
        if (!parsed.is_object()) {
            if (out_error) {
                *out_error = "runtime.json root is not a JSON object";
            }
            return false;
        }
        out_json = std::move(parsed);
        return true;
    } catch (const std::exception & e) {
        if (out_error) {
            *out_error = e.what();
        }
        return false;
    }
}

// Reads the optional app-level KV cache precision preference written by
// ModelPrefsStore into `<cache_dir>/kv_cache_type.pref` (any single type or
// mixed K/V pair accepted by `moe_parse_kv_type_pair`, e.g. "f16", "q8_0",
// "q4_0", "tq4_0", "tq3_0", "tq4_0/tq3_0", "k8v4").
// Returns empty string when absent, "auto", oversized, or unreadable so built-in
// defaults and explicit runtime.json / system-property overrides take precedence.
inline std::string read_app_kv_cache_pref(const std::string & cache_dir) {
    if (cache_dir.empty()) {
        return {};
    }
    std::ifstream pref_file(cache_dir + "/kv_cache_type.pref", std::ios::binary);
    if (!pref_file) {
        return {};
    }
    char buf[32] = {};
    pref_file.read(buf, sizeof(buf) - 1);
    const auto got = static_cast<size_t>(pref_file.gcount());
    if (got == 0 || !pref_file.eof()) {
        return {};
    }
    std::string raw(buf, got);
    while (!raw.empty() && std::isspace(static_cast<unsigned char>(raw.back()))) {
        raw.pop_back();
    }
    size_t start = 0;
    while (start < raw.size() && std::isspace(static_cast<unsigned char>(raw[start]))) {
        ++start;
    }
    raw.erase(0, start);
    std::transform(raw.begin(), raw.end(), raw.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    MoeKvType parsed_k = MoeKvType::DEFAULT;
    MoeKvType parsed_v = MoeKvType::DEFAULT;
    if (moe_parse_kv_type_pair(raw, parsed_k, parsed_v)) {
        return raw;
    }
    return {};
}

// Reads the optional app-level inference backend preference written by
// ModelPrefsStore into `<cache_dir>/inference_backend.pref` ("npu", "vulkan",
// or "cpu"). Returns empty string when absent, "auto", oversized, or unreadable
// so built-in defaults and `debug.mobiinfer.force_backend` take precedence.
inline std::string read_app_inference_backend_pref(const std::string & cache_dir) {
    if (cache_dir.empty()) {
        return {};
    }
    std::ifstream pref_file(cache_dir + "/inference_backend.pref", std::ios::binary);
    if (!pref_file) {
        return {};
    }
    char buf[32] = {};
    pref_file.read(buf, sizeof(buf) - 1);
    const auto got = static_cast<size_t>(pref_file.gcount());
    if (got == 0 || !pref_file.eof()) {
        return {};
    }
    std::string raw(buf, got);
    while (!raw.empty() && std::isspace(static_cast<unsigned char>(raw.back()))) {
        raw.pop_back();
    }
    size_t start = 0;
    while (start < raw.size() && std::isspace(static_cast<unsigned char>(raw[start]))) {
        ++start;
    }
    raw.erase(0, start);
    std::transform(raw.begin(), raw.end(), raw.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (raw == "npu" || raw == "htp" || raw == "vulkan" || raw == "gpu" || raw == "cpu") {
        return raw;
    }
    return {};
}

inline RuntimeKvPagedConfig load_runtime_kv_paged_config(
        const std::string & model_dir,
        std::string * out_error = nullptr) {
    nlohmann::json cfg;
    if (!load_runtime_json_file(model_dir, cfg, out_error)) {
        return {};
    }
    return parse_runtime_kv_paged_json(cfg);
}

inline KvPagedPolicy resolve_runtime_kv_paged_policy(
        int context_size,
        const RuntimeKvPagedConfig & cfg,
        bool low_vmem = false,
        int budget_mb = 0,
        const char * env_kv_paged = android_env_get("LLAMA_KV_PAGED"),
        const char * env_kv_page_size = android_env_get("LLAMA_KV_PAGED_BLOCK_SIZE"),
        const char * env_kv_paged_init_pages = android_env_get("LLAMA_KV_PAGED_INIT_PAGES")) {
    return moe_resolve_kv_paged_policy(
        context_size,
        cfg.has_kv_paged,
        cfg.kv_paged,
        cfg.page_size,
        cfg.init_pages,
        env_kv_paged,
        env_kv_page_size,
        env_kv_paged_init_pages,
        low_vmem,
        budget_mb);
}

// Concise, deterministic effective-config log summary emitted once on model load.
struct AndroidEffectiveConfigSummary {
    const char * runtime_mode  = "dense";
    const char * backend       = "cpu";
    int          budget_mb     = 0;
    int          context_size  = 0;
    const char * kv_type_k     = "f16";
    const char * kv_type_v     = "f16";
    bool         kv_paged      = false;
    uint32_t     kv_page_size  = 0;
    uint32_t     kv_init_pages = 0;
    bool         kv_streaming  = false;
    bool         thinking      = false;
    bool         elastic       = false;
    bool         chunk_paging  = false;
    int          cache_slots   = 0;
    int          prefetch      = 0;
    int          ubatch        = 0;
    int          draft_n_max   = 0;
    size_t       guarded_envs  = 0;
};

inline std::string format_android_effective_config(const AndroidEffectiveConfigSummary & cfg) {
    const auto safe_str = [](const char * s, const char * fallback) -> const char * {
        return (s && *s) ? s : fallback;
    };
    std::ostringstream oss;
    oss << "[android-cfg]"
        << " mode=" << safe_str(cfg.runtime_mode, "unknown")
        << " backend=" << safe_str(cfg.backend, "unknown")
        << " budget_mb=" << cfg.budget_mb
        << " ctx=" << cfg.context_size
        << " kv=" << safe_str(cfg.kv_type_k, "?") << "/" << safe_str(cfg.kv_type_v, "?")
        << " kv_paged=" << (cfg.kv_paged ? 1 : 0)
        << "(" << cfg.kv_page_size << "/" << cfg.kv_init_pages << ")"
        << " kv_stream=" << (cfg.kv_streaming ? 1 : 0)
        << " thinking=" << (cfg.thinking ? 1 : 0)
        << " elastic=" << (cfg.elastic ? 1 : 0)
        << " chunk_paging=" << (cfg.chunk_paging ? 1 : 0)
        << " cache=" << cfg.cache_slots
        << " prefetch=" << cfg.prefetch
        << " ubatch=" << cfg.ubatch
        << " draft_n_max=" << cfg.draft_n_max
        << " guarded_envs=" << cfg.guarded_envs;
    return oss.str();
}

} // namespace mobiinfer
