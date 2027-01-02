#pragma once

#include <algorithm>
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
#include "../../common/ram_tier.h"
#include "imagegen.h"

#if defined(__aarch64__) && (defined(__linux__) || defined(__ANDROID__))
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif

namespace imagegen_policy {

inline constexpr int64_t kMiB                = 1024LL * 1024LL;
inline constexpr int64_t kGiB                = 1024LL * 1024LL * 1024LL;
// Matches Android-App/MobiInfer-Android/app/src/main/cpp/moe_memory.h RAM tiers.
// Measured conv2dhmx VAE decode compute buffers at 1024x1024 (and tile sizes):
//   Untiled 1024x1024: ~2.75 GiB compute buffer -> 8.28 s (4.12x vs 49-tile)
//   576px, overlap=0.25 (2x2 = 4 tiles):  ~892 MiB -> 10.32 s (3.31x)
//   384px, overlap=0.25 (3x3 = 9 tiles):  ~396 MiB -> 10.44 s (3.27x)
//   256px, overlap=0.25 (5x5 = 25 tiles): ~176 MiB -> 16.90 s (2.02x)
inline constexpr double  kUntiledMemAvailGiBAt1024  = 6.0;
inline constexpr double  kUntiledMinMemAvailGiB     = 1.0;
inline constexpr double  kTile576MemAvailGiB        = 4.0;
inline constexpr double  kTile384MemAvailGiB        = 2.5;
inline constexpr double  kUntiledComputeBufGiB1024  = 2.80; // 2.75 GiB + safety margin
inline constexpr int64_t kTile576ComputeBufBytes    = 960LL * kMiB;
inline constexpr int64_t kTile384ComputeBufBytes    = 448LL * kMiB;

inline constexpr int     kTileSizeMedium            = 576;
inline constexpr int     kTileSizeCompact           = 384;
inline constexpr int     kTileSizeMinimal           = 256;
inline constexpr float   kDefaultTileOverlap        = 0.25f;

// Parse Hexagon DSP arch strings like "v85", "V81", "79". Returns 0 on invalid/empty.
inline int parse_hexagon_arch_version(const std::string & arch) {
    if (arch.empty()) {
        return 0;
    }
    size_t i = 0;
    while (i < arch.size() && std::isspace(static_cast<unsigned char>(arch[i]))) {
        ++i;
    }
    if (i < arch.size() && (arch[i] == 'v' || arch[i] == 'V')) {
        ++i;
    }
    if (i >= arch.size() || !std::isdigit(static_cast<unsigned char>(arch[i]))) {
        return 0;
    }
    int ver = 0;
    while (i < arch.size() && std::isdigit(static_cast<unsigned char>(arch[i]))) {
        const int digit = arch[i] - '0';
        if (ver > 1000) {
            return 0;
        }
        ver = ver * 10 + digit;
        ++i;
    }
    while (i < arch.size() && std::isspace(static_cast<unsigned char>(arch[i]))) {
        ++i;
    }
    if (i != arch.size()) {
        return 0;
    }
    return ver;
}

inline bool is_high_vmem_hexagon_arch(const std::string & arch) {
    return parse_hexagon_arch_version(arch) >= 81;
}

// Parse explicit boolean override strings:
//   "1" / "true" / "on"  (case-insensitive, trimmed) -> 1
//   "0" / "false" / "off" (case-insensitive, trimmed) -> 0
//   empty or unrecognized -> -1
inline int parse_tribool_override(const std::string & raw) {
    size_t b = 0;
    size_t e = raw.size();
    while (b < e && std::isspace(static_cast<unsigned char>(raw[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(raw[e - 1]))) --e;
    if (b >= e) {
        return -1;
    }
    std::string norm;
    norm.reserve(e - b);
    for (size_t i = b; i < e; ++i) {
        norm.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(raw[i]))));
    }
    if (norm == "1" || norm == "true" || norm == "on") {
        return 1;
    }
    if (norm == "0" || norm == "false" || norm == "off") {
        return 0;
    }
    return -1;
}

// Parse a size token matching ggml-hexagon parse_mbuf_size() semantics:
// supports integers, decimals ("1.5G", "0.5G"), and unit suffixes ("" defaults
// to MiB, "B" bytes, "K"/"KB"/"KiB", "M"/"MB"/"MiB", "G"/"GB"/"GiB",
// case-insensitive). Returns 0 on invalid/zero/overflow.
inline int64_t parse_size_token_bytes(const std::string & token) {
    size_t b = 0;
    size_t e = token.size();
    while (b < e && std::isspace(static_cast<unsigned char>(token[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(token[e - 1]))) --e;
    if (b >= e) {
        return 0;
    }
    const std::string trimmed = token.substr(b, e - b);
    // Reject sign prefixes or non-numeric starts (like hex/inf/nan).
    const unsigned char first = static_cast<unsigned char>(trimmed[0]);
    if (!std::isdigit(first) && first != '.') {
        return 0;
    }
    if (trimmed.size() >= 2 && trimmed[0] == '0' && (trimmed[1] == 'x' || trimmed[1] == 'X')) {
        return 0;
    }

    errno = 0;
    char * end = nullptr;
    const double val = std::strtod(trimmed.c_str(), &end);
    if (errno == ERANGE || end == trimmed.c_str() || !std::isfinite(val) || val <= 0.0) {
        return 0;
    }

    while (*end != '\0' && std::isspace(static_cast<unsigned char>(*end))) {
        ++end;
    }
    std::string unit;
    while (*end != '\0') {
        unit.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*end))));
        ++end;
    }

    double mult = static_cast<double>(kMiB);
    if (unit.empty() || unit == "m" || unit == "mb" || unit == "mib") {
        mult = static_cast<double>(kMiB);
    } else if (unit == "b") {
        mult = 1.0;
    } else if (unit == "k" || unit == "kb" || unit == "kib") {
        mult = 1024.0;
    } else if (unit == "g" || unit == "gb" || unit == "gib") {
        mult = static_cast<double>(kGiB);
    } else {
        return 0;
    }

    const double scaled = val * mult;
    if (!std::isfinite(scaled) || scaled < 1.0 ||
        scaled >= static_cast<double>(std::numeric_limits<int64_t>::max())) {
        return 0;
    }
    return static_cast<int64_t>(scaled);
}

// Extract the first field (opt_mbuf_dyn) from GGML_HEXAGON_MBUF="dyn,static,total".
inline int64_t parse_mbuf_dyn_bytes(const std::string & mbuf_spec) {
    if (mbuf_spec.empty()) {
        return 0;
    }
    const size_t comma = mbuf_spec.find(',');
    const std::string first = (comma == std::string::npos) ? mbuf_spec : mbuf_spec.substr(0, comma);
    return parse_size_token_bytes(first);
}

struct ImagegenHexagonEnvPolicy {
    std::string mbuf;
    std::string oppoll;
    int64_t     mbuf_dyn_bytes = 0;
    bool        mbuf_overridden = false;
    bool        oppoll_overridden = false;
};

inline int64_t default_arch_mbuf_dyn_bytes(const std::string & hexagon_arch) {
    // Mirrors ggml_hexagon_get_arch_memory_profile() in PR #445:
    // v73/v75 -> 256 MiB dyn; v79/v81+/auto -> 512 MiB dyn.
    const int ver = parse_hexagon_arch_version(hexagon_arch);
    return (ver > 0 && ver < 79) ? (256LL * kMiB) : (512LL * kMiB);
}

// Scoped MBUF & OPPOLL policy for libimagegen.so:
// - Passes effective MBUF directly through imagegen_init_with_mbuf() (PR #445
//   sd_set_hexagon_mbuf), never mutating process-global GGML_HEXAGON_MBUF.
// - On v81/v85 >= 16 GB: "3072M,1536M,6144M" (unlocks untiled 2.75 GiB VAE).
// - On v81/v85 12 GB:    "1536M,1536M,5120M" (supports 576px 4-tile VAE).
// - On v73/v75/v79:      "" (defers to PR #445's arch-generation defaults while
//   reporting the matching arch dyn cap for adaptive VAE tiling).
// - Keeps GGML_HEXAGON_OPPOLL=0 on first init so LLM's OPPOLL=1 does not leak.
inline ImagegenHexagonEnvPolicy resolve_imagegen_hexagon_env(
        int64_t phys_ram_bytes,
        const std::string & hexagon_arch,
        const std::string & prop_mbuf_override,
        const std::string & prop_oppoll_override) {
    ImagegenHexagonEnvPolicy out;
    if (!prop_mbuf_override.empty()) {
        out.mbuf = prop_mbuf_override;
        out.mbuf_overridden = true;
        const int64_t parsed_dyn = parse_mbuf_dyn_bytes(out.mbuf);
        out.mbuf_dyn_bytes = parsed_dyn > 0 ? parsed_dyn : default_arch_mbuf_dyn_bytes(hexagon_arch);
    } else if (is_high_vmem_hexagon_arch(hexagon_arch)) {
        if (phys_ram_bytes >= static_cast<int64_t>(mobiinfer::kRamTier16GbBytes)) {
            out.mbuf = "3072M,1536M,6144M";
            out.mbuf_dyn_bytes = 3072LL * kMiB;
        } else if (phys_ram_bytes >= static_cast<int64_t>(mobiinfer::kRamTier12GbBytes)) {
            out.mbuf = "1536M,1536M,5120M";
            out.mbuf_dyn_bytes = 1536LL * kMiB;
        } else {
            out.mbuf = "256M,512M,4096M";
            out.mbuf_dyn_bytes = 256LL * kMiB;
        }
    } else {
        // Defer to PR #445's arch-generation defaults on v73 / v75 / v79 / auto.
        out.mbuf.clear();
        out.mbuf_dyn_bytes = default_arch_mbuf_dyn_bytes(hexagon_arch);
    }

    if (!prop_oppoll_override.empty()) {
        out.oppoll = prop_oppoll_override;
        out.oppoll_overridden = true;
    } else {
        // Keep OPPOLL=0 for imagegen (long DiT/VAE graph ops do not benefit
        // from LLM busy-polling and avoid unnecessary CPU/thermal contention).
        out.oppoll = "0";
    }
    return out;
}

struct VaeTilingDecision {
    bool        enabled      = false;
    int         tile_size    = 0;     // <=0 -> sdcpp default
    float       tile_overlap = 0.0f;  // <=0 -> sdcpp default
    const char * reason      = "untiled";
};

inline int select_tiled_geometry_size(int64_t mem_avail_bytes, int64_t mbuf_dyn_bytes) {
    const bool avail_known = mem_avail_bytes > 0;
    const double avail_gib = static_cast<double>(mem_avail_bytes) / static_cast<double>(kGiB);

    const bool fits_576_mem = !avail_known || avail_gib >= kTile576MemAvailGiB;
    const bool fits_576_dyn = mbuf_dyn_bytes <= 0 || mbuf_dyn_bytes >= kTile576ComputeBufBytes;
    if (fits_576_mem && fits_576_dyn) {
        return kTileSizeMedium;
    }

    const bool fits_384_mem = !avail_known || avail_gib >= kTile384MemAvailGiB;
    const bool fits_384_dyn = mbuf_dyn_bytes <= 0 || mbuf_dyn_bytes >= kTile384ComputeBufBytes;
    if (fits_384_mem && fits_384_dyn) {
        return kTileSizeCompact;
    }

    return kTileSizeMinimal;
}

inline VaeTilingDecision resolve_vae_tiling_policy(
        int width,
        int height,
        int64_t mem_avail_bytes,
        int64_t mbuf_dyn_bytes,
        const std::string & prop_tiling_override,
        const std::string & env_tiling_override,
        int prop_tile_size_override,
        float prop_overlap_override) {
    VaeTilingDecision dec;
    const int safe_w = width  > 0 ? width  : 512;
    const int safe_h = height > 0 ? height : 512;

    int explicit_tribool = parse_tribool_override(prop_tiling_override);
    if (explicit_tribool < 0) {
        explicit_tribool = parse_tribool_override(env_tiling_override);
    }

    if (explicit_tribool >= 0) {
        dec.enabled = (explicit_tribool == 1);
        dec.reason  = dec.enabled ? "override-on" : "override-off";
        if (dec.enabled) {
            dec.tile_size    = select_tiled_geometry_size(mem_avail_bytes, mbuf_dyn_bytes);
            dec.tile_overlap = kDefaultTileOverlap;
        }
    } else {
        const double pixel_ratio =
            (static_cast<double>(safe_w) * static_cast<double>(safe_h)) / (1024.0 * 1024.0);
        const double untiled_req_bytes =
            std::max(kUntiledMinMemAvailGiB, kUntiledMemAvailGiBAt1024 * pixel_ratio) *
            static_cast<double>(kGiB);
        const double untiled_dyn_est_bytes =
            kUntiledComputeBufGiB1024 * pixel_ratio * static_cast<double>(kGiB);

        const bool enough_mem = (mem_avail_bytes <= 0) ||
                                (static_cast<double>(mem_avail_bytes) >= untiled_req_bytes);
        const bool fits_dyn = (mbuf_dyn_bytes <= 0) ||
                              (static_cast<double>(mbuf_dyn_bytes) >= untiled_dyn_est_bytes);

        if (enough_mem && fits_dyn) {
            dec.enabled = false;
            dec.reason  = "untiled-high-headroom";
        } else {
            const int tile_px = select_tiled_geometry_size(mem_avail_bytes, mbuf_dyn_bytes);
            // A 1x1 tile (image fits inside one tile) provides zero memory savings
            // while adding tiling overhead; keep untiled even under tight memory.
            if (std::max(safe_w, safe_h) <= tile_px) {
                dec.enabled = false;
                dec.reason  = "untiled-fits-single-tile";
            } else {
                dec.enabled      = true;
                dec.tile_size    = tile_px;
                dec.tile_overlap = kDefaultTileOverlap;
                if (!fits_dyn) {
                    dec.reason = (tile_px == kTileSizeMedium)
                                     ? "tiled-576-dyn-cap"
                                     : (tile_px == kTileSizeCompact ? "tiled-384-dyn-cap"
                                                                    : "tiled-256-dyn-cap");
                } else if (tile_px == kTileSizeMedium) {
                    dec.reason = "tiled-576-medium-headroom";
                } else if (tile_px == kTileSizeCompact) {
                    dec.reason = "tiled-384-tight-headroom";
                } else {
                    dec.reason = "tiled-256-low-headroom";
                }
            }
        }
    }

    if (dec.enabled) {
        if (prop_tile_size_override >= 64 && prop_tile_size_override <= 4096) {
            dec.tile_size = prop_tile_size_override;
        }
        if (std::isfinite(prop_overlap_override) &&
            prop_overlap_override > 0.0f &&
            prop_overlap_override <= 0.5f) {
            dec.tile_overlap = prop_overlap_override;
        }
    }
    return dec;
}

inline constexpr uint64_t kDegenerateCheckMinPixels = 64ULL;

struct GeneratedImageValidation {
    bool         valid         = false;
    const char * reason        = "";
    uint8_t      sample_rgb[3] = {0, 0, 0};
};

// Reject null/empty buffers and completely uniform (zero-variance) images across
// all RGB channels (e.g. solid mid-grey 128,128,128 from zeroed VAE output or
// solid black 0,0,0 from unwritten/NaN-clamped output). Exits on the first
// differing pixel, so valid images incur O(1) cost.
inline GeneratedImageValidation validate_generated_image(
        const uint8_t * data,
        uint32_t        width,
        uint32_t        height,
        uint32_t        channels) {
    GeneratedImageValidation out;
    if (data == nullptr || width == 0 || height == 0 || channels == 0) {
        out.reason = "empty image buffer";
        return out;
    }
    const uint64_t pixel_count = static_cast<uint64_t>(width) * static_cast<uint64_t>(height);
    if (pixel_count == 0 ||
        pixel_count > (std::numeric_limits<size_t>::max() / static_cast<size_t>(channels))) {
        out.reason = "invalid image dimensions";
        return out;
    }

    const uint32_t check_ch = std::min<uint32_t>(channels, 3u);
    const uint8_t  r0       = data[0];
    const uint8_t  g0       = (channels > 1u) ? data[1] : r0;
    const uint8_t  b0       = (channels > 2u) ? data[2] : r0;
    out.sample_rgb[0]       = r0;
    out.sample_rgb[1]       = g0;
    out.sample_rgb[2]       = b0;

    if (pixel_count < kDegenerateCheckMinPixels) {
        out.valid = true;
        return out;
    }

    const uint8_t ref[3] = {r0, g0, b0};
    for (uint64_t p = 1; p < pixel_count; ++p) {
        const uint8_t * px = data + static_cast<size_t>(p) * static_cast<size_t>(channels);
        for (uint32_t c = 0; c < check_ch; ++c) {
            if (px[c] != ref[c]) {
                out.valid = true;
                return out;
            }
        }
    }

    out.valid  = false;
    out.reason = "degenerate constant image output";
    return out;
}

inline std::string sanitize_single_line_error(const char * raw, size_t max_len = 180) {
    if (raw == nullptr || max_len == 0) {
        return {};
    }
    std::string out;
    out.reserve(std::min<size_t>(max_len, 180));
    bool prev_space = true;
    for (const unsigned char * p = reinterpret_cast<const unsigned char *>(raw); *p != '\0'; ++p) {
        const bool is_ws = (*p == '\n' || *p == '\r' || *p == '\t' || *p == ' ');
        if (is_ws) {
            if (!prev_space) {
                if (out.size() >= max_len) {
                    break;
                }
                out.push_back(' ');
                prev_space = true;
            }
            continue;
        }
        if (out.size() >= max_len) {
            break;
        }
        out.push_back(static_cast<char>(*p));
        prev_space = false;
    }
    while (!out.empty() && out.back() == ' ') {
        out.pop_back();
    }
    // Trim any incomplete trailing UTF-8 multi-byte sequence if truncation cut mid-codepoint.
    if (!out.empty()) {
        size_t tail = out.size();
        while (tail > 0 && (static_cast<unsigned char>(out[tail - 1]) & 0xC0u) == 0x80u) {
            --tail;
        }
        if (tail > 0) {
            const unsigned char lead = static_cast<unsigned char>(out[tail - 1]);
            size_t expected_len = 1;
            if ((lead & 0xE0u) == 0xC0u) {
                expected_len = 2;
            } else if ((lead & 0xF0u) == 0xE0u) {
                expected_len = 3;
            } else if ((lead & 0xF8u) == 0xF0u) {
                expected_len = 4;
            }
            if (expected_len > 1 && (out.size() - (tail - 1)) < expected_len) {
                out.resize(tail - 1);
            }
        }
    }
    while (!out.empty() && out.back() == ' ') {
        out.pop_back();
    }
    return out;
}

inline bool is_fatal_dsp_error_text(const char * text) {
    if (text == nullptr) {
        return false;
    }
    return std::strstr(text, "fatal DSP error") != nullptr ||
           std::strstr(text, "dspqueue_read timeout") != nullptr ||
           std::strstr(text, "event_synchronize watchdog timeout") != nullptr ||
           std::strstr(text, "async dspqueue error callback") != nullptr;
}

// Latch the first root-cause SD_LOG_ERROR for the active generation, while
// allowing a subsequent fatal DSP error (e.g. 0xc watchdog timeout) to
// supersede an earlier recoverable error (such as an initial untiled
// ALLOC_FAILED that was retried with tiling). Once a fatal DSP error is
// latched, keep that first fatal root cause.
inline bool should_capture_sd_error(const std::string & current, const char * candidate) {
    if (candidate == nullptr) {
        return false;
    }
    const std::string sanitized = sanitize_single_line_error(candidate, 180);
    if (sanitized.empty()) {
        return false;
    }
    if (current.empty()) {
        return true;
    }
    return is_fatal_dsp_error_text(sanitized.c_str()) &&
           !is_fatal_dsp_error_text(current.c_str());
}

// Canonical Linux/Android AArch64 ELF AT_HWCAP / AT_HWCAP2 bit definitions
// (arch/arm64/include/uapi/asm/hwcap.h). Verified via static_assert against
// <asm/hwcap.h> when compiling for Linux/Android AArch64.
inline constexpr uint64_t kArm64HwcapCrc32    = 1ULL << 7;   // HWCAP_CRC32
inline constexpr uint64_t kArm64HwcapAtomics  = 1ULL << 8;   // HWCAP_ATOMICS (LSE)
inline constexpr uint64_t kArm64HwcapFphp     = 1ULL << 9;   // HWCAP_FPHP
inline constexpr uint64_t kArm64HwcapAsimdhp  = 1ULL << 10;  // HWCAP_ASIMDHP
inline constexpr uint64_t kArm64HwcapAsimdrdm = 1ULL << 12;  // HWCAP_ASIMDRDM
inline constexpr uint64_t kArm64HwcapAsimddp  = 1ULL << 20;  // HWCAP_ASIMDDP
inline constexpr uint64_t kArm64HwcapSve      = 1ULL << 22;  // HWCAP_SVE
inline constexpr uint64_t kArm64Hwcap2Sve2    = 1ULL << 1;   // HWCAP2_SVE2
inline constexpr uint64_t kArm64Hwcap2I8mm    = 1ULL << 13;  // HWCAP2_I8MM
inline constexpr uint64_t kArm64Hwcap2Bf16    = 1ULL << 14;  // HWCAP2_BF16

#if defined(__aarch64__) && (defined(__linux__) || defined(__ANDROID__))
#ifdef HWCAP_CRC32
static_assert(kArm64HwcapCrc32 == static_cast<uint64_t>(HWCAP_CRC32), "HWCAP_CRC32 mismatch");
#endif
#ifdef HWCAP_ATOMICS
static_assert(kArm64HwcapAtomics == static_cast<uint64_t>(HWCAP_ATOMICS), "HWCAP_ATOMICS mismatch");
#endif
#ifdef HWCAP_FPHP
static_assert(kArm64HwcapFphp == static_cast<uint64_t>(HWCAP_FPHP), "HWCAP_FPHP mismatch");
#endif
#ifdef HWCAP_ASIMDHP
static_assert(kArm64HwcapAsimdhp == static_cast<uint64_t>(HWCAP_ASIMDHP), "HWCAP_ASIMDHP mismatch");
#endif
#ifdef HWCAP_ASIMDRDM
static_assert(kArm64HwcapAsimdrdm == static_cast<uint64_t>(HWCAP_ASIMDRDM), "HWCAP_ASIMDRDM mismatch");
#endif
#ifdef HWCAP_ASIMDDP
static_assert(kArm64HwcapAsimddp == static_cast<uint64_t>(HWCAP_ASIMDDP), "HWCAP_ASIMDDP mismatch");
#endif
#ifdef HWCAP_SVE
static_assert(kArm64HwcapSve == static_cast<uint64_t>(HWCAP_SVE), "HWCAP_SVE mismatch");
#endif
#ifdef HWCAP2_SVE2
static_assert(kArm64Hwcap2Sve2 == static_cast<uint64_t>(HWCAP2_SVE2), "HWCAP2_SVE2 mismatch");
#endif
#ifdef HWCAP2_I8MM
static_assert(kArm64Hwcap2I8mm == static_cast<uint64_t>(HWCAP2_I8MM), "HWCAP2_I8MM mismatch");
#endif
#ifdef HWCAP2_BF16
static_assert(kArm64Hwcap2Bf16 == static_cast<uint64_t>(HWCAP2_BF16), "HWCAP2_BF16 mismatch");
#endif
#endif

struct Arm64CpuRequirements {
    bool crc32    = false;
    bool atomics  = false;  // LSE (mandatory from armv8.1-a+)
    bool asimdrdm = false;  // RDMA (mandatory from armv8.1-a+)
    bool dotprod  = false;  // ASIMDDP (+dotprod / armv8.4-a+)
    bool fp16     = false;  // FPHP + ASIMDHP (+fp16 / armv9-a+)
    bool i8mm     = false;  // I8MM (+i8mm / armv8.6-a+)
    bool bf16     = false;  // BF16 (+bf16 / armv8.6-a+)
    bool sve      = false;  // SVE (+sve / armv9-a+)
    bool sve2     = false;  // SVE2 (+sve2 / armv9-a+)

    bool any_required() const {
        return crc32 || atomics || asimdrdm || dotprod || fp16 || i8mm || bf16 || sve || sve2;
    }
};

struct Arm64CpuFeatures {
    bool crc32       = false;
    bool atomics     = false;
    bool asimdrdm    = false;
    bool dotprod     = false;
    bool fp16_scalar = false;  // HWCAP_FPHP
    bool fp16_asimd  = false;  // HWCAP_ASIMDHP
    bool i8mm        = false;
    bool bf16        = false;
    bool sve         = false;
    bool sve2        = false;

    bool has_fp16() const { return fp16_scalar && fp16_asimd; }
};

inline Arm64CpuFeatures arm64_cpu_features_from_hwcap(uint64_t hwcap, uint64_t hwcap2) {
    Arm64CpuFeatures f;
    f.crc32       = (hwcap & kArm64HwcapCrc32) != 0;
    f.atomics     = (hwcap & kArm64HwcapAtomics) != 0;
    f.asimdrdm    = (hwcap & kArm64HwcapAsimdrdm) != 0;
    f.dotprod     = (hwcap & kArm64HwcapAsimddp) != 0;
    f.fp16_scalar = (hwcap & kArm64HwcapFphp) != 0;
    f.fp16_asimd  = (hwcap & kArm64HwcapAsimdhp) != 0;
    f.sve         = (hwcap & kArm64HwcapSve) != 0;
    f.sve2        = (hwcap2 & kArm64Hwcap2Sve2) != 0;
    f.i8mm        = (hwcap2 & kArm64Hwcap2I8mm) != 0;
    f.bf16        = (hwcap2 & kArm64Hwcap2Bf16) != 0;
    return f;
}

#if defined(__aarch64__) && (defined(__linux__) || defined(__ANDROID__))
inline Arm64CpuFeatures probe_arm64_cpu_features() {
    const uint64_t hwcap  = static_cast<uint64_t>(getauxval(AT_HWCAP));
#ifdef AT_HWCAP2
    const uint64_t hwcap2 = static_cast<uint64_t>(getauxval(AT_HWCAP2));
#else
    const uint64_t hwcap2 = 0;
#endif
    return arm64_cpu_features_from_hwcap(hwcap, hwcap2);
}
#endif

// Parse an ARM64 -march specification (such as "armv8.2-a+dotprod+fp16" or
// "armv8-a") into the hardware CPU feature requirements needed to execute
// compiled ggml-cpu code without SIGILL.
inline Arm64CpuRequirements parse_arm64_cpu_requirements(const std::string & raw_arch) {
    Arm64CpuRequirements req;
    size_t b = 0;
    size_t e = raw_arch.size();
    while (b < e && std::isspace(static_cast<unsigned char>(raw_arch[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(raw_arch[e - 1]))) --e;
    if (b >= e) {
        return req;
    }

    std::string norm;
    norm.reserve(e - b);
    for (size_t i = b; i < e; ++i) {
        norm.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(raw_arch[i]))));
    }

    size_t pos = 0;
    bool first_token = true;
    while (pos <= norm.size()) {
        const size_t plus = norm.find('+', pos);
        const std::string tok =
            (plus == std::string::npos) ? norm.substr(pos) : norm.substr(pos, plus - pos);
        if (first_token) {
            first_token = false;
            // Base architecture token: armv<major>[.<minor>]-a
            if (tok.rfind("armv", 0) == 0 && tok.size() >= 5 &&
                std::isdigit(static_cast<unsigned char>(tok[4]))) {
                size_t idx = 4;
                int major = 0;
                while (idx < tok.size() && std::isdigit(static_cast<unsigned char>(tok[idx]))) {
                    major = major * 10 + (tok[idx] - '0');
                    ++idx;
                }
                int minor = 0;
                if (idx < tok.size() && tok[idx] == '.') {
                    ++idx;
                    while (idx < tok.size() && std::isdigit(static_cast<unsigned char>(tok[idx]))) {
                        minor = minor * 10 + (tok[idx] - '0');
                        ++idx;
                    }
                }
                if (major >= 9 || (major == 8 && minor >= 1)) {
                    req.crc32    = true;
                    req.atomics  = true;
                    req.asimdrdm = true;
                }
                if (major >= 9 || (major == 8 && minor >= 4)) {
                    req.dotprod = true;
                }
                if (major >= 9 || (major == 8 && minor >= 6)) {
                    req.i8mm = true;
                    req.bf16 = true;
                }
                if (major >= 9) {
                    req.fp16 = true;
                    req.sve  = true;
                    req.sve2 = true;
                }
            }
        } else if (!tok.empty()) {
            if (tok == "crc" || tok == "crc32") {
                req.crc32 = true;
            } else if (tok == "nocrc" || tok == "nocrc32") {
                req.crc32 = false;
            } else if (tok == "lse" || tok == "atomics") {
                req.atomics = true;
            } else if (tok == "nolse" || tok == "noatomics") {
                req.atomics = false;
            } else if (tok == "rdma" || tok == "rdm" || tok == "asimdrdm") {
                req.asimdrdm = true;
            } else if (tok == "nordma" || tok == "nordm" || tok == "noasimdrdm") {
                req.asimdrdm = false;
            } else if (tok == "dotprod") {
                req.dotprod = true;
            } else if (tok == "nodotprod") {
                req.dotprod = false;
            } else if (tok == "fp16" || tok == "fullfp16" || tok == "fp16fml") {
                req.fp16 = true;
            } else if (tok == "nofp16" || tok == "nofullfp16") {
                req.fp16 = false;
            } else if (tok == "i8mm") {
                req.i8mm = true;
            } else if (tok == "noi8mm") {
                req.i8mm = false;
            } else if (tok == "bf16") {
                req.bf16 = true;
            } else if (tok == "nobf16") {
                req.bf16 = false;
            } else if (tok == "sve") {
                req.sve  = true;
                req.fp16 = true;
            } else if (tok == "nosve") {
                req.sve  = false;
                req.sve2 = false;
            } else if (tok == "sve2") {
                req.sve2 = true;
                req.sve  = true;
                req.fp16 = true;
            } else if (tok == "nosve2") {
                req.sve2 = false;
            }
        }
        if (plus == std::string::npos) {
            break;
        }
        pos = plus + 1;
    }
    return req;
}

inline bool check_arm64_cpu_compatibility(
        const std::string & compiled_arm_arch,
        const Arm64CpuFeatures & actual,
        std::string * reason_out = nullptr) {
    if (reason_out != nullptr) {
        reason_out->clear();
    }
    const Arm64CpuRequirements req = parse_arm64_cpu_requirements(compiled_arm_arch);
    if (!req.any_required()) {
        return true;
    }

    std::vector<const char *> missing;
    if (req.crc32 && !actual.crc32) {
        missing.push_back("crc32");
    }
    if (req.atomics && !actual.atomics) {
        missing.push_back("atomics (LSE)");
    }
    if (req.asimdrdm && !actual.asimdrdm) {
        missing.push_back("asimdrdm");
    }
    if (req.dotprod && !actual.dotprod) {
        missing.push_back("asimddp (dotprod)");
    }
    if (req.fp16) {
        if (!actual.fp16_scalar) {
            missing.push_back("fphp (fp16 scalar)");
        }
        if (!actual.fp16_asimd) {
            missing.push_back("asimdhp (fp16 vector)");
        }
    }
    if (req.i8mm && !actual.i8mm) {
        missing.push_back("i8mm");
    }
    if (req.bf16 && !actual.bf16) {
        missing.push_back("bf16");
    }
    if (req.sve && !actual.sve) {
        missing.push_back("sve");
    }
    if (req.sve2 && !actual.sve2) {
        missing.push_back("sve2");
    }

    if (missing.empty()) {
        return true;
    }
    if (reason_out != nullptr) {
        std::string msg = "ImageGen CPU backend compiled for '" + compiled_arm_arch +
                          "' requires unsupported ARM64 CPU features: ";
        for (size_t i = 0; i < missing.size(); ++i) {
            if (i > 0) {
                msg += ", ";
            }
            msg += missing[i];
        }
        *reason_out = std::move(msg);
    }
    return false;
}

// Compile-time parity between common/ram_tier.h and the C ABI enum in imagegen.h.
static_assert(static_cast<uint32_t>(mobiinfer::RamTier::UNKNOWN) == IMAGEGEN_RAM_TIER_UNKNOWN,
              "RamTier::UNKNOWN C ABI mismatch");
static_assert(static_cast<uint32_t>(mobiinfer::RamTier::RAM_LE_6G) == IMAGEGEN_RAM_TIER_LE_6G,
              "RamTier::RAM_LE_6G C ABI mismatch");
static_assert(static_cast<uint32_t>(mobiinfer::RamTier::RAM_8G) == IMAGEGEN_RAM_TIER_8G,
              "RamTier::RAM_8G C ABI mismatch");
static_assert(static_cast<uint32_t>(mobiinfer::RamTier::RAM_12G) == IMAGEGEN_RAM_TIER_12G,
              "RamTier::RAM_12G C ABI mismatch");
static_assert(static_cast<uint32_t>(mobiinfer::RamTier::RAM_16G) == IMAGEGEN_RAM_TIER_16G,
              "RamTier::RAM_16G C ABI mismatch");
static_assert(static_cast<uint32_t>(mobiinfer::RamTier::RAM_24G_PLUS) == IMAGEGEN_RAM_TIER_24G_PLUS,
              "RamTier::RAM_24G_PLUS C ABI mismatch");

inline constexpr int32_t kMinSupportedHexagonArch = 73;
inline constexpr int32_t kMaxSupportedHexagonArch = 1000;
inline constexpr int32_t kHyperOsCapacityMarginMb = 768;
inline constexpr int32_t kLowMemCapacityMarginMb  = 128;

inline imagegen_ram_tier ram_tier_to_imagegen_c(mobiinfer::RamTier tier) {
    return static_cast<imagegen_ram_tier>(static_cast<uint32_t>(tier));
}

inline const char * vmem_tier_name(uint32_t tier) {
    switch (tier) {
        case IMAGEGEN_VMEM_TIER_NONE:        return "NONE";
        case IMAGEGEN_VMEM_TIER_CONSTRAINED: return "CONSTRAINED";
        case IMAGEGEN_VMEM_TIER_STANDARD:    return "STANDARD";
        case IMAGEGEN_VMEM_TIER_HIGH:        return "HIGH";
        default:                             return "UNKNOWN";
    }
}

// Explicit 4-tier Hexagon VMEM policy matching Android VmemTier.resolve():
// - Rejects unsupported arches (< v73, including v68/v69) without upward clamping.
// - Rejects quarantined Hexagon or <=6 GiB physical RAM -> NONE.
// - Distinguishes v73, v75 (<=12G vs >=16G), v79 (8G vs >=12G), and v81+ (8G/12G/16G+).
// - Applies HyperOS ~1.5 GiB DMA-BUF cap (clamps at most CONSTRAINED) and
//   transient low-memory step-down (steps down one tier).
inline imagegen_vmem_tier derive_vmem_tier(
        int32_t hexagon_arch,
        uint32_t ram_tier,
        uint32_t flags = IMAGEGEN_CAP_FLAG_NONE) {
    if ((flags & IMAGEGEN_CAP_FLAG_HEXAGON_QUARANTINED) != 0u) {
        return IMAGEGEN_VMEM_TIER_NONE;
    }
    if (hexagon_arch < kMinSupportedHexagonArch || hexagon_arch > kMaxSupportedHexagonArch) {
        return IMAGEGEN_VMEM_TIER_NONE;
    }
    if (ram_tier == IMAGEGEN_RAM_TIER_LE_6G) {
        return IMAGEGEN_VMEM_TIER_NONE;
    }

    imagegen_vmem_tier tier = IMAGEGEN_VMEM_TIER_CONSTRAINED;
    if (ram_tier == IMAGEGEN_RAM_TIER_UNKNOWN || ram_tier == IMAGEGEN_RAM_TIER_8G) {
        tier = IMAGEGEN_VMEM_TIER_CONSTRAINED;
    } else if (hexagon_arch >= 81) {
        if (ram_tier >= IMAGEGEN_RAM_TIER_16G) {
            tier = IMAGEGEN_VMEM_TIER_HIGH;
        } else {
            // RAM_12G on v81+
            tier = IMAGEGEN_VMEM_TIER_STANDARD;
        }
    } else if (hexagon_arch >= 79) {
        // v79 with >= 12 GB RAM
        tier = IMAGEGEN_VMEM_TIER_STANDARD;
    } else if (hexagon_arch >= 75) {
        // v75 has a 2 GiB single-map / ~3.2 GiB total window:
        // 16G/24G+ devices can use STANDARD (within 3.2 GiB window), <=12G stay CONSTRAINED.
        tier = (ram_tier >= IMAGEGEN_RAM_TIER_16G)
                   ? IMAGEGEN_VMEM_TIER_STANDARD
                   : IMAGEGEN_VMEM_TIER_CONSTRAINED;
    } else {
        // v73 (73..74) stays CONSTRAINED regardless of host RAM.
        tier = IMAGEGEN_VMEM_TIER_CONSTRAINED;
    }

    if ((flags & IMAGEGEN_CAP_FLAG_HYPEROS_DMABUF_CAP) != 0u &&
        tier > IMAGEGEN_VMEM_TIER_CONSTRAINED) {
        tier = IMAGEGEN_VMEM_TIER_CONSTRAINED;
    }
    if ((flags & IMAGEGEN_CAP_FLAG_LOW_MEMORY_PRESSURE) != 0u) {
        if (tier == IMAGEGEN_VMEM_TIER_HIGH) {
            tier = IMAGEGEN_VMEM_TIER_STANDARD;
        } else if (tier == IMAGEGEN_VMEM_TIER_STANDARD) {
            tier = IMAGEGEN_VMEM_TIER_CONSTRAINED;
        }
    }
    return tier;
}

// Forward-compatible validator for imagegen_capability_config_v1:
// - Rejects NULL pointers.
// - Rejects truncated struct_size BEFORE reading fields past struct_size.
// - Rejects abi_version == 0; safely downgrades abi_version > 1 to v1 prefix.
// - Rejects out-of-range enum values and negative/implausible hexagon_arch.
// - Ignores unknown upper flag bits (recording NOTE_UNKNOWN_FLAGS_IGNORED).
inline uint32_t validate_capability_config_v1(
        const imagegen_capability_config_v1 * cfg,
        uint32_t * notes_out = nullptr) {
    if (notes_out != nullptr) {
        *notes_out = IMAGEGEN_POLICY_NOTE_NONE;
    }
    if (cfg == nullptr) {
        return IMAGEGEN_POLICY_ERR_NULL_ARG;
    }
    if (cfg->struct_size < sizeof(imagegen_capability_config_v1)) {
        return IMAGEGEN_POLICY_ERR_STRUCT_TOO_SMALL;
    }
    if (cfg->abi_version == 0u) {
        return IMAGEGEN_POLICY_ERR_INVALID_VERSION;
    }
    if (cfg->ram_tier > IMAGEGEN_RAM_TIER_24G_PLUS) {
        return IMAGEGEN_POLICY_ERR_INVALID_ENUM;
    }
    if (cfg->vmem_tier > IMAGEGEN_VMEM_TIER_HIGH) {
        return IMAGEGEN_POLICY_ERR_INVALID_ENUM;
    }
    if (cfg->hexagon_status > IMAGEGEN_BACKEND_STATUS_PENDING) {
        return IMAGEGEN_POLICY_ERR_INVALID_ENUM;
    }
    if (cfg->vulkan_status > IMAGEGEN_BACKEND_STATUS_PENDING) {
        return IMAGEGEN_POLICY_ERR_INVALID_ENUM;
    }
    if (cfg->hexagon_arch < 0 || cfg->hexagon_arch > kMaxSupportedHexagonArch) {
        return IMAGEGEN_POLICY_ERR_UNSUPPORTED_ARCH;
    }

    uint32_t notes = IMAGEGEN_POLICY_NOTE_NONE;
    if (cfg->abi_version > IMAGEGEN_CAPABILITY_CONFIG_ABI_VERSION) {
        notes |= IMAGEGEN_POLICY_NOTE_FORWARD_VERSION_DOWNGRADED;
    }
    if ((cfg->flags & ~IMAGEGEN_CAP_KNOWN_FLAGS_MASK) != 0u) {
        notes |= IMAGEGEN_POLICY_NOTE_UNKNOWN_FLAGS_IGNORED;
    }
    if (notes_out != nullptr) {
        *notes_out = notes;
    }
    return IMAGEGEN_POLICY_OK;
}

// Returns a static-storage-duration MBUF spec literal (or nullptr for arch
// default) matching the explicit VMEM tier, Hexagon generation, and HyperOS cap.
inline const char * mbuf_literal_for_capability_policy(
        int32_t hexagon_arch,
        uint32_t effective_vmem_tier,
        uint32_t known_flags,
        int64_t * dyn_bytes_out = nullptr) {
    int64_t dyn_bytes = 0;
    const char * spec = nullptr;

    if (effective_vmem_tier == IMAGEGEN_VMEM_TIER_NONE) {
        dyn_bytes = 0;
        spec      = nullptr;
    } else if ((known_flags & IMAGEGEN_CAP_FLAG_HYPEROS_DMABUF_CAP) != 0u) {
        // Keep total DMA-BUF footprint strictly below HyperOS's ~1.5 GiB kill cap.
        dyn_bytes = 256LL * kMiB;
        spec      = "256M,512M,1280M";
    } else {
        switch (effective_vmem_tier) {
            case IMAGEGEN_VMEM_TIER_HIGH:
                dyn_bytes = 3072LL * kMiB;
                spec      = "3072M,1536M,6144M";
                break;
            case IMAGEGEN_VMEM_TIER_STANDARD:
                if (hexagon_arch >= 81) {
                    dyn_bytes = 1536LL * kMiB;
                    spec      = "1536M,1536M,5120M";
                } else if (hexagon_arch >= 79) {
                    // Defer to arch-generation default (512 MiB dyn on v79).
                    dyn_bytes = 512LL * kMiB;
                    spec      = nullptr;
                } else {
                    // v75 >= 16 GB: stay within v75's ~3.2 GiB session window.
                    dyn_bytes = 512LL * kMiB;
                    spec      = "512M,1024M,3072M";
                }
                break;
            case IMAGEGEN_VMEM_TIER_CONSTRAINED:
            default:
                dyn_bytes = 256LL * kMiB;
                if (hexagon_arch >= 81) {
                    spec = "256M,512M,4096M";
                } else if (hexagon_arch >= 79) {
                    spec = "256M,512M,3072M";
                } else {
                    // v73/v75/unknown arch default is already 256 MiB dyn.
                    spec = nullptr;
                }
                break;
        }
    }

    if (dyn_bytes_out != nullptr) {
        *dyn_bytes_out = dyn_bytes;
    }
    return spec;
}

inline uint32_t resolve_capability_policy_v1(
        const imagegen_capability_config_v1 * cfg,
        imagegen_policy_resolution_v1 * out) {
    if (cfg == nullptr || out == nullptr) {
        return IMAGEGEN_POLICY_ERR_NULL_ARG;
    }
    if (out->struct_size < sizeof(imagegen_policy_resolution_v1)) {
        return IMAGEGEN_POLICY_ERR_STRUCT_TOO_SMALL;
    }

    uint32_t notes = IMAGEGEN_POLICY_NOTE_NONE;
    const uint32_t valid_rc = validate_capability_config_v1(cfg, &notes);
    if (valid_rc != IMAGEGEN_POLICY_OK) {
        return valid_rc;
    }

    const uint32_t known_flags = cfg->flags & IMAGEGEN_CAP_KNOWN_FLAGS_MASK;
    const bool hex_quarantined = (known_flags & IMAGEGEN_CAP_FLAG_HEXAGON_QUARANTINED) != 0u;
    const bool vk_quarantined  = (known_flags & IMAGEGEN_CAP_FLAG_VULKAN_QUARANTINED) != 0u;
    const bool hyperos_cap     = (known_flags & IMAGEGEN_CAP_FLAG_HYPEROS_DMABUF_CAP) != 0u;
    const bool low_mem         = (known_flags & IMAGEGEN_CAP_FLAG_LOW_MEMORY_PRESSURE) != 0u;
    const bool dual_htp        = (known_flags & IMAGEGEN_CAP_FLAG_DUAL_HTP_SUPPORTED) != 0u;

    bool allow_hex = false;
    if (hex_quarantined) {
        notes |= IMAGEGEN_POLICY_NOTE_HEXAGON_QUARANTINED;
        allow_hex = false;
    } else if (cfg->hexagon_arch > 0 && cfg->hexagon_arch < kMinSupportedHexagonArch) {
        // Hard safety gate: never clamp v68/v69 (or any < v73) upward to v73.
        notes |= IMAGEGEN_POLICY_NOTE_HEXAGON_REJECTED_LOW_ARCH;
        allow_hex = false;
    } else {
        // An architecture hint cannot replace the successful probe for this backend.
        allow_hex = cfg->hexagon_status == IMAGEGEN_BACKEND_STATUS_READY &&
                    cfg->hexagon_arch >= kMinSupportedHexagonArch;
    }

    bool allow_vk = false;
    if (vk_quarantined) {
        notes |= IMAGEGEN_POLICY_NOTE_VULKAN_QUARANTINED;
        allow_vk = false;
    } else if (cfg->vulkan_status == IMAGEGEN_BACKEND_STATUS_READY) {
        allow_vk = true;
    } else {
        allow_vk = false;
    }

    uint32_t effective_vmem = IMAGEGEN_VMEM_TIER_NONE;
    if (allow_hex) {
        const uint32_t hw_ceiling = static_cast<uint32_t>(
            derive_vmem_tier(cfg->hexagon_arch, cfg->ram_tier, known_flags));
        if (cfg->vmem_tier == IMAGEGEN_VMEM_TIER_NONE) {
            effective_vmem = hw_ceiling;
            if (effective_vmem != IMAGEGEN_VMEM_TIER_NONE) {
                notes |= IMAGEGEN_POLICY_NOTE_VMEM_AUTO_DERIVED;
            }
        } else if (cfg->vmem_tier > hw_ceiling) {
            effective_vmem = hw_ceiling;
            notes |= IMAGEGEN_POLICY_NOTE_VMEM_AUTO_DERIVED;
        } else {
            effective_vmem = cfg->vmem_tier;
        }

        if (effective_vmem == IMAGEGEN_VMEM_TIER_NONE) {
            // <=6 GiB RAM (or equivalent ceiling) cannot host Hexagon ImageGen VMEM pools.
            allow_hex = false;
        } else {
            if (hyperos_cap) {
                notes |= IMAGEGEN_POLICY_NOTE_HYPEROS_DMABUF_CAPPED;
            }
            if (low_mem) {
                notes |= IMAGEGEN_POLICY_NOTE_LOW_MEMORY_CLAMPED;
            }
        }
    }

    imagegen_policy_resolution_v1 local;
    imagegen_policy_resolution_v1_init(&local);
    local.effective_vmem_tier = effective_vmem;
    local.allow_hexagon       = allow_hex ? 1u : 0u;
    local.allow_vulkan        = allow_vk ? 1u : 0u;
    if (allow_hex) {
        local.preferred_backend = static_cast<uint32_t>(IMAGEGEN_BACKEND_HEXAGON);
    } else if (allow_vk) {
        local.preferred_backend = static_cast<uint32_t>(IMAGEGEN_BACKEND_VULKAN);
    } else {
        local.preferred_backend = static_cast<uint32_t>(IMAGEGEN_BACKEND_CPU);
    }

    if (!allow_hex) {
        local.recommended_htp_sessions = 0u;
        local.force_vae_tiling         = 1u;
        local.recommended_tile_size    = kTileSizeMinimal;
        local.capacity_margin_mb       = (hyperos_cap || low_mem) ? kLowMemCapacityMarginMb : 0;
        local.mbuf_dyn_bytes           = 0;
    } else {
        const bool can_dual_htp = dual_htp && !hyperos_cap && !low_mem &&
                                  effective_vmem >= IMAGEGEN_VMEM_TIER_STANDARD &&
                                  (cfg->ram_tier == IMAGEGEN_RAM_TIER_UNKNOWN ||
                                   cfg->ram_tier >= IMAGEGEN_RAM_TIER_12G);
        local.recommended_htp_sessions = can_dual_htp ? 2u : 1u;

        int64_t dyn_bytes = 0;
        const char * mbuf_lit = mbuf_literal_for_capability_policy(
            cfg->hexagon_arch, effective_vmem, known_flags, &dyn_bytes);
        local.mbuf_dyn_bytes = dyn_bytes;
        if (mbuf_lit != nullptr) {
            const size_t len = std::strlen(mbuf_lit);
            const size_t copy_len =
                len < (sizeof(local.hexagon_mbuf) - 1u) ? len : (sizeof(local.hexagon_mbuf) - 1u);
            std::memcpy(local.hexagon_mbuf, mbuf_lit, copy_len);
            local.hexagon_mbuf[copy_len] = '\0';
        }

        if (effective_vmem == IMAGEGEN_VMEM_TIER_HIGH && !hyperos_cap && !low_mem) {
            local.force_vae_tiling      = 0u;
            local.recommended_tile_size = 0;
            local.capacity_margin_mb    = 0;
        } else if (effective_vmem == IMAGEGEN_VMEM_TIER_STANDARD) {
            local.force_vae_tiling      = 1u;
            local.recommended_tile_size =
                (dyn_bytes >= kTile576ComputeBufBytes) ? kTileSizeMedium : kTileSizeCompact;
            local.capacity_margin_mb    = low_mem ? kLowMemCapacityMarginMb : 0;
        } else {
            local.force_vae_tiling      = 1u;
            local.recommended_tile_size = kTileSizeMinimal;
            local.capacity_margin_mb    =
                hyperos_cap ? kHyperOsCapacityMarginMb : (low_mem ? kLowMemCapacityMarginMb : 0);
        }
    }

    local.notes_flags = notes;
    local.status_code = static_cast<uint32_t>(IMAGEGEN_POLICY_OK);

    // Atomic publish into caller output struct after all checks succeed.
    *out = local;
    return IMAGEGEN_POLICY_OK;
}

inline uint32_t apply_capability_config_v1(
        const imagegen_capability_config_v1 * cfg,
        imagegen_runtime_config_v1 * runtime_cfg,
        imagegen_policy_resolution_v1 * resolution_out = nullptr) {
    if (cfg == nullptr || runtime_cfg == nullptr) {
        return IMAGEGEN_POLICY_ERR_NULL_ARG;
    }
    constexpr size_t kMinRuntimeCfgBytes =
        offsetof(imagegen_runtime_config_v1, struct_bytes) + sizeof(runtime_cfg->struct_bytes);
    if (runtime_cfg->struct_bytes < kMinRuntimeCfgBytes) {
        return IMAGEGEN_POLICY_ERR_STRUCT_TOO_SMALL;
    }
    if (runtime_cfg->abi_version != IMAGEGEN_RUNTIME_CONFIG_ABI_VERSION) {
        return IMAGEGEN_POLICY_ERR_INVALID_VERSION;
    }
    if (resolution_out != nullptr &&
        resolution_out->struct_size < sizeof(imagegen_policy_resolution_v1)) {
        return IMAGEGEN_POLICY_ERR_STRUCT_TOO_SMALL;
    }

    imagegen_policy_resolution_v1 local;
    imagegen_policy_resolution_v1_init(&local);
    const uint32_t rc = resolve_capability_policy_v1(cfg, &local);
    if (rc != IMAGEGEN_POLICY_OK) {
        return rc;
    }

    const uint32_t known_flags = cfg->flags & IMAGEGEN_CAP_KNOWN_FLAGS_MASK;
    const char * mbuf_lit = mbuf_literal_for_capability_policy(
        cfg->hexagon_arch, local.effective_vmem_tier, known_flags, nullptr);

    const size_t sb = runtime_cfg->struct_bytes;
    if (sb >= offsetof(imagegen_runtime_config_v1, hexagon_mbuf) + sizeof(runtime_cfg->hexagon_mbuf)) {
        if (runtime_cfg->hexagon_mbuf == nullptr || runtime_cfg->hexagon_mbuf[0] == '\0') {
            runtime_cfg->hexagon_mbuf = mbuf_lit;
        }
    }
    if (sb >= offsetof(imagegen_runtime_config_v1, capacity_margin_mb) +
                  sizeof(runtime_cfg->capacity_margin_mb)) {
        if (runtime_cfg->capacity_margin_mb <= 0 && local.capacity_margin_mb > 0) {
            runtime_cfg->capacity_margin_mb = local.capacity_margin_mb;
        }
    }
    if (sb >= offsetof(imagegen_runtime_config_v1, hexagon_oppoll) +
                  sizeof(runtime_cfg->hexagon_oppoll)) {
        if (runtime_cfg->hexagon_oppoll < 0) {
            runtime_cfg->hexagon_oppoll = 0;
        }
    }

    if (resolution_out != nullptr) {
        *resolution_out = local;
    }
    return IMAGEGEN_POLICY_OK;
}

struct H3PrefetchPolicyDecision {
    bool         disable_prefetch = false;
    const char * source           = "legacy_param";
    bool         overrode_legacy  = false;
    bool         invalid_env      = false;
};

// Resolve next-segment async prefetch policy. MiniMax-H3 video params stream
// quantized segments from disk (non-empty audio_vae_path marks the video
// family) and enable capacity-bounded async prefetch by default so callers do
// not need to flip the legacy switch. Resolution:
//   - Non-video models preserve the legacy imagegen_params.disable_prefetch.
//   - MiniMax-H3 video defaults prefetch ON (disable_prefetch = false).
//   - SD_H3_DISABLE_PREFETCH=1/true/on/yes opts out (disable_prefetch = true).
//   - SD_H3_DISABLE_PREFETCH=0/false/off/no explicitly enables prefetch.
//   - Any other non-empty env value is flagged invalid_env=true and falls back
//     to the H3 default (enabled).
inline H3PrefetchPolicyDecision resolve_h3_prefetch_policy(
        bool is_h3_video,
        bool legacy_disable_prefetch,
        const char * env_disable_prefetch) {
    H3PrefetchPolicyDecision dec;
    dec.disable_prefetch = legacy_disable_prefetch;
    dec.source           = "legacy_param";
    if (!is_h3_video) {
        return dec;
    }

    dec.disable_prefetch = false;
    dec.source           = "h3_default";
    if (env_disable_prefetch != nullptr && env_disable_prefetch[0] != '\0') {
        size_t b = 0;
        size_t e = std::strlen(env_disable_prefetch);
        while (b < e && std::isspace(static_cast<unsigned char>(env_disable_prefetch[b]))) ++b;
        while (e > b && std::isspace(static_cast<unsigned char>(env_disable_prefetch[e - 1]))) --e;
        if (b < e) {
            std::string value;
            value.reserve(e - b);
            for (size_t i = b; i < e; ++i) {
                value.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(env_disable_prefetch[i]))));
            }
            if (value == "1" || value == "true" || value == "on" || value == "yes") {
                dec.disable_prefetch = true;
                dec.source           = "env";
            } else if (value == "0" || value == "false" || value == "off" || value == "no") {
                dec.disable_prefetch = false;
                dec.source           = "env";
            } else {
                dec.invalid_env = true;
            }
        }
    }
    dec.overrode_legacy = legacy_disable_prefetch && !dec.disable_prefetch;
    return dec;
}

} // namespace imagegen_policy
