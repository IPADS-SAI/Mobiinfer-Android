#pragma once

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>

namespace imagegen_policy {

inline constexpr int64_t kMiB                = 1024LL * 1024LL;
inline constexpr int64_t kGiB                = 1024LL * 1024LL * 1024LL;
// Matches Android-App/MobiInfer-Android/app/src/main/cpp/moe_memory.h RAM tiers.
inline constexpr int64_t kRamTier12GbBytes   = 11000000000LL;
inline constexpr int64_t kRamTier16GbBytes   = 14000000000LL;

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
        if (phys_ram_bytes >= kRamTier16GbBytes) {
            out.mbuf = "3072M,1536M,6144M";
            out.mbuf_dyn_bytes = 3072LL * kMiB;
        } else if (phys_ram_bytes >= kRamTier12GbBytes) {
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

} // namespace imagegen_policy
