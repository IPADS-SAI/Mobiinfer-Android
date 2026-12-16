#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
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

inline bool parse_env_bool_default(const char * name, const char * android_prop, bool default_val) {
    const char * raw = std::getenv(name);
    if (raw && *raw) {
        return parse_bool_str(raw, default_val);
    }
#if defined(__ANDROID__)
    if (android_prop && *android_prop) {
        char buf[PROP_VALUE_MAX] = {};
        if (__system_property_get(android_prop, buf) > 0 && buf[0] != '\0') {
            return parse_bool_str(buf, default_val);
        }
    }
#else
    (void) android_prop;
#endif
    return default_val;
}

inline float parse_env_float_clamped(const char * name, float default_val, float lo, float hi) {
    const char * raw = std::getenv(name);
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

    static lookahead_momentum_config from_env(int32_t horizon, int32_t window_max_rows) {
        lookahead_momentum_config cfg;
        cfg.enabled      = lookahead_momentum_env_enabled();
        cfg.gamma_gdn    = detail::parse_env_float_clamped("LLAMA_MOE_LOOKAHEAD_MOMENTUM_GAMMA_GDN",  0.50f, 0.0f, 1.5f);
        cfg.gamma_full   = detail::parse_env_float_clamped("LLAMA_MOE_LOOKAHEAD_MOMENTUM_GAMMA_FULL", 0.75f, 0.0f, 1.5f);
        cfg.row_decay    = detail::parse_env_float_clamped("LLAMA_MOE_LOOKAHEAD_MOMENTUM_ROW_DECAY",  0.75f, 0.0f, 1.0f);
        cfg.max_horizons = std::max<int32_t>(1, std::min<int32_t>(horizon, 4));
        cfg.max_rows     = std::max<int32_t>(1, std::min<int32_t>(window_max_rows, 16));
        return cfg;
    }
};

} // namespace llama_moe
