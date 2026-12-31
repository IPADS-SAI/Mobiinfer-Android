#pragma once

// Architecture-driven memory buffer policy and scoped override resolution for
// the vendored stable-diffusion.cpp ggml-hexagon backend.
//
// Design goals:
//   1. Anchor default buffer caps, opt_vmem, opt_dma64, and reported device
//      memory on Hexagon architecture generation boundaries (v73 / v75 / v79 /
//      v81+) from a single source of truth.
//   2. Isolate the image backend from the process-global GGML_HEXAGON_MBUF
//      written by co-resident chat/LLM engines.
//   3. Stay header-only with standard C++17 dependencies so host unit tests
//      can verify every arch tier, precedence rule, cross-field clamp, and
//      fallback path without a Hexagon SDK or Android device.

#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

struct ggml_hexagon_arch_memory_profile {
    size_t mbuf_dyn;
    size_t mbuf_static;
    size_t default_reported_total;
    size_t default_vmem;
    bool   default_dma64;
};

struct ggml_hexagon_resolved_memory_policy {
    size_t                   mbuf_dyn               = 0;
    size_t                   mbuf_static            = 0;
    size_t                   mbuf_total             = 0;  // 0 = unconstrained
    size_t                   default_reported_total = 0;
    size_t                   reported_total         = 0;  // mbuf_total ? mbuf_total : default_reported_total
    std::string              source;
    std::vector<std::string> warnings;
};

namespace ggml_hexagon_mem_policy_detail {

// Use size_t (never `ul`) so 4 GiB+ byte counts never overflow on LLP64 (Windows x64).
constexpr size_t kKiB          = static_cast<size_t>(1024);
constexpr size_t kMiB          = kKiB * static_cast<size_t>(1024);
constexpr size_t kGiB          = kMiB * static_cast<size_t>(1024);
constexpr size_t kMinMbufBytes = static_cast<size_t>(16) * kMiB;

constexpr size_t mib(size_t n) {
    return n * kMiB;
}

inline std::string trim_ascii(const char * s, size_t len) {
    size_t begin = 0;
    while (begin < len && std::isspace(static_cast<unsigned char>(s[begin]))) {
        ++begin;
    }
    size_t end = len;
    while (end > begin && std::isspace(static_cast<unsigned char>(s[end - 1]))) {
        --end;
    }
    return std::string(s + begin, end - begin);
}

inline std::string trim_cstr(const char * s) {
    if (s == nullptr) {
        return {};
    }
    return trim_ascii(s, std::strlen(s));
}

inline std::string to_lower_ascii(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    return out;
}

// Strict size parser compatible with legacy parse_size() default-MiB semantics:
//   - Accepts non-negative integers or decimals with optional unit suffix:
//     "" (MiB), "b" (bytes), "k"/"kb"/"kib" (KiB), "m"/"mb"/"mib" (MiB),
//     "g"/"gb"/"gib" (GiB), case-insensitive.
//   - Rejects negative signs, NaN/Inf, trailing garbage, overflow, and values
//     below kMinMbufBytes (unless allow_zero is true and value == 0).
inline bool parse_mbuf_size(const std::string & token, bool allow_zero, size_t & out_bytes) {
    if (token.empty()) {
        return false;
    }
    if (token[0] == '-' || token[0] == '+') {
        return false;
    }
    if (!std::isdigit(static_cast<unsigned char>(token[0])) && token[0] != '.') {
        return false;
    }

    // strtod also accepts hexadecimal and exponential notation.
    if (token.find_first_of("xXeEpP") != std::string::npos) {
        return false;
    }
    errno = 0;
    char * end = nullptr;
    const double val = std::strtod(token.c_str(), &end);
    if (errno == ERANGE || end == token.c_str() || !std::isfinite(val) || val < 0.0) {
        return false;
    }

    const std::string suffix = to_lower_ascii(trim_cstr(end));
    double unit = static_cast<double>(kMiB);  // default unit matches ggml-hexagon parse_size()
    if (suffix.empty() || suffix == "m" || suffix == "mb" || suffix == "mib") {
        unit = static_cast<double>(kMiB);
    } else if (suffix == "b") {
        unit = 1.0;
    } else if (suffix == "k" || suffix == "kb" || suffix == "kib") {
        unit = static_cast<double>(kKiB);
    } else if (suffix == "g" || suffix == "gb" || suffix == "gib") {
        unit = static_cast<double>(kGiB);
    } else {
        return false;
    }

    const double scaled = val * unit;
    if (!std::isfinite(scaled) || scaled < 0.0 ||
        scaled >= std::ldexp(1.0, std::numeric_limits<size_t>::digits)) {
        return false;
    }

    const size_t bytes = static_cast<size_t>(scaled);
    if (bytes == 0) {
        if (!allow_zero || val != 0.0) {
            return false;
        }
        out_bytes = 0;
        return true;
    }
    if (bytes < kMinMbufBytes) {
        return false;
    }

    out_bytes = bytes;
    return true;
}

}  // namespace ggml_hexagon_mem_policy_detail

// Single source of truth for Hexagon architecture-generation memory defaults.
// Boundaries match opt_vmem (<75), tight 32-bit SMMU window (<79), and DMA64
// extended addressing (>79 / >=81).
inline ggml_hexagon_arch_memory_profile ggml_hexagon_get_arch_memory_profile(int arch) {
    using namespace ggml_hexagon_mem_policy_detail;
    if (arch < 75) {
        // v73 (and older): 32-bit tight SMMU window, 3000 MiB vmem, no DMA64.
        return { mib(256), mib(128), mib(2304), mib(3000), false };
    }
    if (arch < 79) {
        // v75: 32-bit tight SMMU window, 3200 MiB vmem, no DMA64.
        // 128 MiB static chunks maximize usable 32-bit VA while staying well
        // within HTP_MAX_MMAPS (64).
        return { mib(256), mib(128), mib(2560), mib(3200), false };
    }
    if (arch < 81) {
        // v79: wider delayed SMMU window, no DMA64.
        return { mib(512), mib(512), mib(4096), mib(3200), false };
    }
    // v81 / v85+: DMA64 extended weight addressing; preserves existing defaults.
    return { mib(512), mib(1024), mib(4608), mib(3200), true };
}

// Resolve effective memory policy with strict precedence:
//   1. param_override (sd_set_hexagon_mbuf / imagegen_params.hexagon_mbuf)
//   2. env_sd_mbuf    (SD_HEXAGON_MBUF)
//   3. architecture default profile
// Intentionally ignores process-global GGML_HEXAGON_MBUF.
inline ggml_hexagon_resolved_memory_policy ggml_hexagon_resolve_memory_policy(
        int          arch,
        const char * param_override,
        const char * env_sd_mbuf) {
    using namespace ggml_hexagon_mem_policy_detail;

    const ggml_hexagon_arch_memory_profile profile = ggml_hexagon_get_arch_memory_profile(arch);

    ggml_hexagon_resolved_memory_policy res;
    res.mbuf_dyn               = profile.mbuf_dyn;
    res.mbuf_static            = profile.mbuf_static;
    res.mbuf_total             = 0;
    res.default_reported_total = profile.default_reported_total;
    res.reported_total         = profile.default_reported_total;
    res.source                 = "arch_default";

    const std::string param_str = trim_cstr(param_override);
    const std::string env_str   = trim_cstr(env_sd_mbuf);

    std::string spec;
    std::string base_source;
    if (!param_str.empty()) {
        spec        = param_str;
        base_source = "param_override";
    } else if (!env_str.empty()) {
        spec        = env_str;
        base_source = "env:SD_HEXAGON_MBUF";
    } else {
        return res;
    }

    static const char * kFieldNames[3] = { "mbuf_dyn", "mbuf_static", "mbuf_total" };
    bool had_fallback = false;

    const char * p = spec.c_str();
    int idx = 0;
    while (p != nullptr) {
        const char * comma = std::strchr(p, ',');
        const size_t len   = comma ? static_cast<size_t>(comma - p) : std::strlen(p);
        const std::string token = trim_ascii(p, len);

        if (idx >= 3) {
            res.warnings.push_back(
                "ggml-hex: ignoring extra field in " + base_source + " ('" + spec + "')");
            had_fallback = true;
            break;
        }

        if (!token.empty()) {
            size_t parsed = 0;
            const bool allow_zero = (idx == 2);
            if (parse_mbuf_size(token, allow_zero, parsed)) {
                if (idx == 0) {
                    res.mbuf_dyn = parsed;
                } else if (idx == 1) {
                    res.mbuf_static = parsed;
                } else {
                    res.mbuf_total = parsed;
                }
            } else {
                res.warnings.push_back(
                    std::string("ggml-hex: invalid ") + kFieldNames[idx] + "='" + token +
                    "' in " + base_source + ", keeping v" + std::to_string(arch) + " default");
                had_fallback = true;
            }
        }

        if (comma == nullptr) {
            break;
        }
        p = comma + 1;
        ++idx;
    }

    // Cross-field consistency: per-buffer caps cannot exceed an explicit total cap.
    if (res.mbuf_total > 0) {
        if (res.mbuf_dyn > res.mbuf_total) {
            res.warnings.push_back(
                "ggml-hex: mbuf_dyn (" + std::to_string(res.mbuf_dyn / kMiB) +
                "M) exceeds mbuf_total (" + std::to_string(res.mbuf_total / kMiB) +
                "M) in " + base_source + ", clamping mbuf_dyn to mbuf_total");
            res.mbuf_dyn = res.mbuf_total;
            had_fallback = true;
        }
        if (res.mbuf_static > res.mbuf_total) {
            res.warnings.push_back(
                "ggml-hex: mbuf_static (" + std::to_string(res.mbuf_static / kMiB) +
                "M) exceeds mbuf_total (" + std::to_string(res.mbuf_total / kMiB) +
                "M) in " + base_source + ", clamping mbuf_static to mbuf_total");
            res.mbuf_static = res.mbuf_total;
            had_fallback = true;
        }
    }

    res.reported_total = res.mbuf_total ? res.mbuf_total : res.default_reported_total;
    res.source         = had_fallback ? (base_source + "+fallback") : base_source;
    return res;
}
