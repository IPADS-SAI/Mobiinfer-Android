#pragma once

#include <cctype>
#include <cstdint>
#include <string_view>

namespace mobiinfer {

// Canonical Hexagon HTP DSP architecture versions supported by MobiInfer.
enum class HexagonHtpArch : int {
    UNKNOWN = 0,
    V73     = 73,
    V75     = 75,
    V79     = 79,
    V81     = 81,
    V85     = 85,
};

inline constexpr int hexagon_htp_arch_version(HexagonHtpArch arch) noexcept {
    return static_cast<int>(arch);
}

inline constexpr HexagonHtpArch hexagon_htp_arch_from_version(int version) noexcept {
    switch (version) {
        case 73: return HexagonHtpArch::V73;
        case 75: return HexagonHtpArch::V75;
        case 79: return HexagonHtpArch::V79;
        case 81: return HexagonHtpArch::V81;
        case 85: return HexagonHtpArch::V85;
        default: return HexagonHtpArch::UNKNOWN;
    }
}

// Decode Hexagon FastRPC ARCH_VER capability word (low byte is BCD:
// e.g. 0x73 -> 73, 0x75 -> 75, 0x79 -> 79, 0x81 -> 81, 0x85 -> 85).
// Returns 0 when the BCD nibbles are invalid or outside the Hexagon range.
inline constexpr int decode_fastrpc_arch_ver(uint32_t capability) noexcept {
    const uint32_t val = capability & 0xffu;
    const uint32_t hi  = (val >> 4) & 0x0fu;
    const uint32_t lo  = val & 0x0fu;
    if (hi > 9u || lo > 9u) {
        return 0;
    }
    const int arch = static_cast<int>(hi * 10u + lo);
    return (arch >= 68 && arch <= 99) ? arch : 0;
}

namespace detail {

inline bool is_ascii_alnum(char c) noexcept {
    return std::isalnum(static_cast<unsigned char>(c)) != 0;
}

inline bool is_ascii_digit(char c) noexcept {
    return std::isdigit(static_cast<unsigned char>(c)) != 0;
}

inline char to_ascii_upper(char c) noexcept {
    return static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
}

// Case-insensitive SoC platform token match with safe boundaries:
// - Preceding character (if any) must not be ASCII alphanumeric (rejects "XSM8650").
// - Following character (if any) must not be ASCII digit (rejects "SM85500",
//   while allowing variants like "SM8850P", "SM8850-AB", "SM8850-AC", "QTI SM8750-AB").
inline bool contains_soc_token(std::string_view soc, std::string_view token) noexcept {
    if (token.empty() || soc.size() < token.size()) {
        return false;
    }
    const size_t limit = soc.size() - token.size();
    for (size_t pos = 0; pos <= limit; ++pos) {
        if (pos > 0 && is_ascii_alnum(soc[pos - 1])) {
            continue;
        }
        bool matched = true;
        for (size_t j = 0; j < token.size(); ++j) {
            if (to_ascii_upper(soc[pos + j]) != to_ascii_upper(token[j])) {
                matched = false;
                break;
            }
        }
        if (!matched) {
            continue;
        }
        const size_t after = pos + token.size();
        if (after < soc.size() && is_ascii_digit(soc[after])) {
            continue;
        }
        return true;
    }
    return false;
}

} // namespace detail

// Fallback HTP architecture mapping from Android ro.soc.model / Build.SOC_MODEL
// when hardware DSP probing has not run yet or is unavailable (e.g. host unit tests).
inline HexagonHtpArch hexagon_htp_arch_from_soc(std::string_view soc_model) noexcept {
    if (soc_model.empty()) {
        return HexagonHtpArch::UNKNOWN;
    }
    if (detail::contains_soc_token(soc_model, "SM8975")) {
        return HexagonHtpArch::V85;
    }
    if (detail::contains_soc_token(soc_model, "SM8850")) {
        return HexagonHtpArch::V81;
    }
    if (detail::contains_soc_token(soc_model, "SM8750")) {
        return HexagonHtpArch::V79;
    }
    if (detail::contains_soc_token(soc_model, "SM8650")) {
        return HexagonHtpArch::V75;
    }
    if (detail::contains_soc_token(soc_model, "SM8550") ||
        detail::contains_soc_token(soc_model, "SM8735") ||
        detail::contains_soc_token(soc_model, "SM8635") ||
        detail::contains_soc_token(soc_model, "SM7675") ||
        detail::contains_soc_token(soc_model, "SM7550") ||
        detail::contains_soc_token(soc_model, "SM7750") ||
        detail::contains_soc_token(soc_model, "SM7635") ||
        detail::contains_soc_token(soc_model, "SM6650")) {
        return HexagonHtpArch::V73;
    }
    if (detail::contains_soc_token(soc_model, "SM8845")) {
        return HexagonHtpArch::V81;
    }
    return HexagonHtpArch::UNKNOWN;
}

// Explicit verified NPU SoC allowlist, decoupled from silicon architecture
// identification (hexagon_htp_arch_from_soc). Mid-range v73 platforms, unlisted
// SoCs, and empty identifiers return false so AUTO defaults safely to Vulkan/CPU.
inline bool hexagon_is_verified_npu_soc(std::string_view soc_model) noexcept {
    if (soc_model.empty()) {
        return false;
    }
    return detail::contains_soc_token(soc_model, "SM8975") ||
           detail::contains_soc_token(soc_model, "SM8850") ||
           detail::contains_soc_token(soc_model, "SM8845") ||
           detail::contains_soc_token(soc_model, "SM8750") ||
           detail::contains_soc_token(soc_model, "SM8650") ||
           detail::contains_soc_token(soc_model, "SM8550");
}

// Resolve numeric Hexagon HTP architecture version (e.g. 73, 75, 79, 81, 85, or 0).
// Primary source of truth: hardware-probed DSP arch (from ggml-hexagon or FastRPC
// DSPRPC_GET_DSP_INFO). Falls back to SoC model prefix/token matching only when
// probed_dsp_arch <= 0.
inline int detect_hexagon_htp_arch_version(int probed_dsp_arch, std::string_view soc_model) noexcept {
    if (probed_dsp_arch > 0) {
        return probed_dsp_arch;
    }
    return hexagon_htp_arch_version(hexagon_htp_arch_from_soc(soc_model));
}

// Resolve canonical HexagonHtpArch enum. Hardware-probed DSP arch always takes
// precedence when probed_dsp_arch > 0; falls back to SoC token mapping otherwise.
inline HexagonHtpArch detect_hexagon_htp_arch(int probed_dsp_arch, std::string_view soc_model) noexcept {
    if (probed_dsp_arch > 0) {
        return hexagon_htp_arch_from_version(probed_dsp_arch);
    }
    return hexagon_htp_arch_from_soc(soc_model);
}

// Default HTP session count when FastRPC FASTRPC_GET_DOMAINS cannot be queried:
// v79 uses dual-CDSP (2 sessions); >= v81 and legacy/unknown architectures stay
// at a single session (1).
inline constexpr int default_htp_sessions_for_arch(HexagonHtpArch arch) noexcept {
    return arch == HexagonHtpArch::V79 ? 2 : 1;
}

inline constexpr int default_htp_sessions_for_arch(int htp_arch_version) noexcept {
    return htp_arch_version == hexagon_htp_arch_version(HexagonHtpArch::V79) ? 2 : 1;
}

} // namespace mobiinfer
