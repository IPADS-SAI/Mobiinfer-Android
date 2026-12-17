#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <string>

#if defined(__ANDROID__)
#include <sys/system_properties.h>
#endif

namespace llama_moe {

namespace detail {

inline bool parse_bool_str(const char * raw, bool default_val) {
    if (!raw || !*raw) {
        return default_val;
    }
    std::string s(raw);
    for (char & c : s) {
        c = (char) std::tolower((unsigned char) c);
    }
    if (s == "0" || s == "false" || s == "off" || s == "no") {
        return false;
    }
    if (s == "1" || s == "true" || s == "on" || s == "yes") {
        return true;
    }
    return default_val;
}

inline const char * default_env_lookup(const char * name) {
    return (name && *name) ? std::getenv(name) : nullptr;
}

inline std::string default_prop_lookup(const char * android_prop) {
#if defined(__ANDROID__)
    if (android_prop && *android_prop) {
        char buf[PROP_VALUE_MAX] = {};
        if (__system_property_get(android_prop, buf) > 0 && buf[0] != '\0') {
            return std::string(buf);
        }
    }
#else
    (void) android_prop;
#endif
    return std::string();
}

template <typename EnvLookup, typename PropLookup>
inline bool parse_env_bool_with_lookup(
        const char * name, const char * android_prop, bool default_val,
        const EnvLookup & env_lookup, const PropLookup & prop_lookup) {
    const char * raw = env_lookup ? env_lookup(name) : nullptr;
    if (raw && *raw) {
        return parse_bool_str(raw, default_val);
    }
    const std::string prop = (prop_lookup && android_prop && *android_prop)
            ? prop_lookup(android_prop) : std::string();
    if (!prop.empty()) {
        return parse_bool_str(prop.c_str(), default_val);
    }
    return default_val;
}

template <typename EnvLookup>
inline float parse_env_float_with_lookup(
        const char * name, float default_val, float lo, float hi, const EnvLookup & env_lookup) {
    const char * raw = env_lookup ? env_lookup(name) : nullptr;
    if (!raw || !*raw) {
        return default_val;
    }
    char * end = nullptr;
    const float v = std::strtof(raw, &end);
    if (end == raw || !std::isfinite(v)) {
        return default_val;
    }
    return std::max(lo, std::min(hi, v));
}

inline bool parse_env_bool_default(const char * name, const char * android_prop, bool default_val) {
    return parse_env_bool_with_lookup(
        name, android_prop, default_val, default_env_lookup, default_prop_lookup);
}

inline float parse_env_float_clamped(const char * name, float default_val, float lo, float hi) {
    return parse_env_float_with_lookup(name, default_val, lo, hi, default_env_lookup);
}

} // namespace detail

inline bool lookahead_momentum_env_enabled() {
    return detail::parse_env_bool_default(
        "LLAMA_MOE_LOOKAHEAD_MOMENTUM", "debug.mobiinfer.lookahead_momentum", true);
}

inline bool l0_lut_prefetch_env_enabled() {
    return detail::parse_env_bool_default(
        "LLAMA_MOE_L0_LUT_PREFETCH", "debug.mobiinfer.l0_lut_prefetch", true);
}

struct lookahead_momentum_config {
    bool    enabled      = true;
    float   gamma_gdn    = 0.50f; // recurrent / linear-attention layers
    float   gamma_full   = 0.75f; // full-attention layers
    float   row_decay    = 0.75f; // speculative draft row decay: gamma * 0.75^r
    int32_t max_horizons = 2;     // number of horizon offsets tracked in ring [1..4]
    int32_t max_rows     = 8;     // max decode/speculative rows tracked per step [1..16]

    using env_lookup_fn  = std::function<const char *(const char *)>;
    using prop_lookup_fn = std::function<std::string(const char *)>;

    static lookahead_momentum_config from_lookup(
            int32_t horizon, int32_t window_max_rows,
            const env_lookup_fn & env_lookup, const prop_lookup_fn & prop_lookup = {}) {
        lookahead_momentum_config cfg;
        cfg.enabled      = detail::parse_env_bool_with_lookup(
            "LLAMA_MOE_LOOKAHEAD_MOMENTUM", "debug.mobiinfer.lookahead_momentum", true,
            env_lookup, prop_lookup);
        cfg.gamma_gdn    = detail::parse_env_float_with_lookup(
            "LLAMA_MOE_LOOKAHEAD_MOMENTUM_GAMMA_GDN", 0.50f, 0.0f, 1.5f, env_lookup);
        cfg.gamma_full   = detail::parse_env_float_with_lookup(
            "LLAMA_MOE_LOOKAHEAD_MOMENTUM_GAMMA_FULL", 0.75f, 0.0f, 1.5f, env_lookup);
        cfg.row_decay    = detail::parse_env_float_with_lookup(
            "LLAMA_MOE_LOOKAHEAD_MOMENTUM_ROW_DECAY", 0.75f, 0.0f, 1.0f, env_lookup);
        cfg.max_horizons = std::max<int32_t>(1, std::min<int32_t>(horizon, 4));
        cfg.max_rows     = std::max<int32_t>(1, std::min<int32_t>(window_max_rows, 16));
        return cfg;
    }

    static lookahead_momentum_config from_env(int32_t horizon, int32_t window_max_rows) {
        return from_lookup(
            horizon, window_max_rows,
            detail::default_env_lookup, detail::default_prop_lookup);
    }
};

} // namespace llama_moe
