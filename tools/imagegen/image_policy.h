#pragma once

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

#if defined(__aarch64__) && (defined(__linux__) || defined(__ANDROID__))
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif

namespace imagegen_policy {

inline constexpr int64_t kMiB                = 1024LL * 1024LL;
inline constexpr int64_t kGiB                = 1024LL * 1024LL * 1024LL;
// Matches Android-App/MobiInfer-Android/app/src/main/cpp/moe_memory.h RAM tiers.
inline constexpr int64_t kRamTier12GbBytes   = 11000000000LL;
inline constexpr int64_t kRamTier16GbBytes   = 14000000000LL;

// Measured conv2dhmx 2D VAE (flux2-vae) decode compute buffers at 1024x1024:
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

// 3D Causal VAE (wan_vae: dec_dim=96, CausalConv3d 3x3x3 with T=1->3 pad +
// Hexagon IM2COL_3D) peak compute footprints (F16 im2col_3d + F32 padded input
// + residual/output + ~15% workspace margin):
//   Untiled 1024x1024: ~6.6 GiB raw -> 7.50 GiB budgeted (always tiled on 32-bit VMEM)
//   Untiled  768x768:  ~3.7 GiB raw -> 4.22 GiB budgeted (always tiled on 32-bit VMEM)
//   Untiled  512x512:  ~1.65 GiB raw -> 1.875 GiB budgeted (fits untiled on 16GB v81)
//   576px tile:        ~2.13 GiB raw -> 2432 MiB budgeted (4 tiles @ 1024 on 16GB v81)
//   384px tile:        ~0.93 GiB raw -> 1152 MiB budgeted (9 tiles @ 1024 on 12GB v81)
//   256px tile:        ~0.41 GiB raw -> fits v79 512 MiB dyn and v73/v75 3000/3200M vmem
inline constexpr double  kWan3dUntiledMemAvailGiBAt1024 = 10.0;
inline constexpr double  kWan3dTile576MemAvailGiB       = 5.0;
inline constexpr double  kWan3dTile384MemAvailGiB       = 3.0;
inline constexpr double  kWan3dUntiledComputeBufGiB1024 = 7.50;
inline constexpr int64_t kWan3dTile576ComputeBufBytes   = 2432LL * kMiB;
inline constexpr int64_t kWan3dTile384ComputeBufBytes   = 1152LL * kMiB;

// Reserve 256 MiB below opt_vmem (b_vmem_max = opt_vmem - opqueue_shm) for
// opqueue/fence/auxiliary non-extended buffers and DMA64 2 MiB guard rounding.
// On v81+ (3200 MiB vmem), 3200 - 256 = 2944 MiB (2.875 GiB), preserving
// untiled 2.80 GiB flux2-vae while blocking multi-chunk VMEM overflows.
inline constexpr int64_t kVmemBatchSafetyHeadroomBytes  = 256LL * kMiB;
inline constexpr int64_t kMinValidVmemOverrideBytes     = 512LL * kMiB;
inline constexpr int64_t kMinMbufFieldBytes             = 16LL * kMiB;

inline constexpr int     kTileSizeMedium            = 576;
inline constexpr int     kTileSizeCompact           = 384;
inline constexpr int     kTileSizeMinimal           = 256;
inline constexpr float   kDefaultTileOverlap        = 0.25f;

enum class VaeFamily {
    Flux2Or2d,
    Wan3d,
    Conservative3d,
};

struct VaeMemoryProfile {
    double  untiled_mem_avail_gib_1024;
    double  untiled_compute_buf_gib_1024;
    double  tile_576_mem_avail_gib;
    int64_t tile_576_compute_buf_bytes;
    double  tile_384_mem_avail_gib;
    int64_t tile_384_compute_buf_bytes;
};

inline const char * vae_family_name(VaeFamily family) {
    switch (family) {
        case VaeFamily::Flux2Or2d:      return "2d";
        case VaeFamily::Wan3d:          return "wan3d";
        case VaeFamily::Conservative3d: return "3d";
    }
    return "2d";
}

inline VaeFamily parse_vae_family(const std::string & vae_kind) {
    size_t b = 0;
    size_t e = vae_kind.size();
    while (b < e && std::isspace(static_cast<unsigned char>(vae_kind[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(vae_kind[e - 1]))) --e;
    if (b >= e) {
        return VaeFamily::Flux2Or2d;
    }
    std::string norm;
    norm.reserve(e - b);
    for (size_t i = b; i < e; ++i) {
        norm.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(vae_kind[i]))));
    }
    if (norm == "flux2" || norm == "flux" || norm == "kl" || norm == "taesd" || norm == "fake") {
        return VaeFamily::Flux2Or2d;
    }
    if (norm == "wan" || norm == "wan_vae") {
        return VaeFamily::Wan3d;
    }
    // 3D/video VAEs (hunyuan, ltxav, minimax_h3, mage) and unknown non-empty
    // VAE kinds fail safe to the conservative 3D budget.
    return VaeFamily::Conservative3d;
}

inline VaeMemoryProfile vae_memory_profile(VaeFamily family) {
    switch (family) {
        case VaeFamily::Flux2Or2d:
            return {
                kUntiledMemAvailGiBAt1024,
                kUntiledComputeBufGiB1024,
                kTile576MemAvailGiB,
                kTile576ComputeBufBytes,
                kTile384MemAvailGiB,
                kTile384ComputeBufBytes,
            };
        case VaeFamily::Wan3d:
        case VaeFamily::Conservative3d:
            return {
                kWan3dUntiledMemAvailGiBAt1024,
                kWan3dUntiledComputeBufGiB1024,
                kWan3dTile576MemAvailGiB,
                kWan3dTile576ComputeBufBytes,
                kWan3dTile384MemAvailGiB,
                kWan3dTile384ComputeBufBytes,
            };
    }
    return {
        kUntiledMemAvailGiBAt1024,
        kUntiledComputeBufGiB1024,
        kTile576MemAvailGiB,
        kTile576ComputeBufBytes,
        kTile384MemAvailGiB,
        kTile384ComputeBufBytes,
    };
}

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

// Extract a field from GGML_HEXAGON_MBUF="dyn,static,total" using the same
// 16 MiB minimum accepted by ggml-hexagon's parse_mbuf_size().
inline int64_t parse_mbuf_field_bytes(const std::string & mbuf_spec, size_t field_index) {
    size_t begin = 0;
    for (size_t index = 0; index <= field_index; ++index) {
        if (begin > mbuf_spec.size()) {
            return 0;
        }
        const size_t comma = mbuf_spec.find(',', begin);
        const size_t end = (comma == std::string::npos) ? mbuf_spec.size() : comma;
        if (index == field_index) {
            const int64_t parsed = parse_size_token_bytes(mbuf_spec.substr(begin, end - begin));
            return parsed >= kMinMbufFieldBytes ? parsed : 0;
        }
        if (comma == std::string::npos) {
            return 0;
        }
        begin = comma + 1;
    }
    return 0;
}

inline int64_t parse_mbuf_dyn_bytes(const std::string & mbuf_spec) {
    return parse_mbuf_field_bytes(mbuf_spec, 0);
}

inline int64_t parse_mbuf_total_bytes(const std::string & mbuf_spec) {
    return parse_mbuf_field_bytes(mbuf_spec, 2);
}

inline int64_t clamp_mbuf_dyn_bytes(
        int64_t requested_dyn_bytes,
        int64_t fallback_dyn_bytes,
        int64_t total_bytes,
        int64_t vmem_bytes) {
    int64_t effective = requested_dyn_bytes > 0 ? requested_dyn_bytes : fallback_dyn_bytes;
    if (total_bytes > 0) {
        effective = std::min(effective, total_bytes);
    }
    if (vmem_bytes > 0) {
        effective = std::min(effective, vmem_bytes);
    }
    return effective;
}

struct ImagegenHexagonEnvPolicy {
    std::string mbuf;
    std::string oppoll;
    int64_t     mbuf_dyn_bytes = 0;
    int64_t     vmem_bytes = 0;
    bool        mbuf_overridden = false;
    bool        oppoll_overridden = false;
};

inline int64_t default_arch_mbuf_dyn_bytes(const std::string & hexagon_arch) {
    // Mirrors ggml_hexagon_get_arch_memory_profile() in PR #445:
    // v73/v75 -> 256 MiB dyn; v79/v81+/auto -> 512 MiB dyn.
    const int ver = parse_hexagon_arch_version(hexagon_arch);
    return (ver > 0 && ver < 79) ? (256LL * kMiB) : (512LL * kMiB);
}

inline int64_t default_arch_vmem_bytes(const std::string & hexagon_arch) {
    // Mirrors ggml_hexagon_get_arch_memory_profile() in patches/sdcpp/90:
    // v73 (<75) -> 3000 MiB; v75/v79/v81+/auto -> 3200 MiB.
    const int ver = parse_hexagon_arch_version(hexagon_arch);
    return (ver > 0 && ver < 75) ? (3000LL * kMiB) : (3200LL * kMiB);
}

inline int64_t resolve_effective_vmem_bytes(
        const std::string & hexagon_arch,
        const std::string & env_sd_vmem) {
    const int64_t parsed = parse_size_token_bytes(env_sd_vmem);
    if (parsed >= kMinValidVmemOverrideBytes) {
        return parsed;
    }
    return default_arch_vmem_bytes(hexagon_arch);
}

inline int64_t effective_compute_buf_cap_bytes(int64_t mbuf_dyn_bytes, int64_t vmem_bytes) {
    int64_t cap = mbuf_dyn_bytes > 0 ? mbuf_dyn_bytes : 0;
    if (vmem_bytes > kVmemBatchSafetyHeadroomBytes) {
        const int64_t safe_vmem = vmem_bytes - kVmemBatchSafetyHeadroomBytes;
        cap = (cap > 0) ? std::min(cap, safe_vmem) : safe_vmem;
    }
    return cap;
}

// Scoped MBUF & OPPOLL policy for libimagegen.so:
// - Passes effective MBUF directly through imagegen_init_v2() (sd_set_hexagon_mbuf),
//   never mutating process-global GGML_HEXAGON_MBUF.
// - On v81/v85 >= 16 GB: "3072M,1536M,6144M" (unlocks untiled 2.75 GiB 2D VAE).
// - On v81/v85 12 GB:    "1536M,1536M,5120M" (supports 576px 2D / 384px 3D tiled VAE).
// - On v73/v75/v79:      "" (defers to arch-generation defaults while reporting
//   the matching arch dyn & vmem caps for adaptive VAE tiling).
// - Keeps OPPOLL=0 on first init so LLM's OPPOLL=1 does not leak.
inline ImagegenHexagonEnvPolicy resolve_imagegen_hexagon_env(
        int64_t phys_ram_bytes,
        const std::string & hexagon_arch,
        const std::string & prop_mbuf_override,
        const std::string & prop_oppoll_override) {
    ImagegenHexagonEnvPolicy out;
    out.vmem_bytes = default_arch_vmem_bytes(hexagon_arch);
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

    const int64_t requested_dyn = out.mbuf_overridden ? parse_mbuf_dyn_bytes(out.mbuf) : 0;
    const int64_t requested_total = out.mbuf_overridden ? parse_mbuf_total_bytes(out.mbuf) : 0;
    out.mbuf_dyn_bytes = clamp_mbuf_dyn_bytes(
        requested_dyn, out.mbuf_dyn_bytes, requested_total, out.vmem_bytes);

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

inline int select_tiled_geometry_size(
        int64_t mem_avail_bytes,
        int64_t mbuf_dyn_bytes,
        int64_t vmem_bytes = 0,
        VaeFamily vae_family = VaeFamily::Flux2Or2d) {
    const VaeMemoryProfile prof = vae_memory_profile(vae_family);
    const bool avail_known = mem_avail_bytes > 0;
    const double avail_gib = static_cast<double>(mem_avail_bytes) / static_cast<double>(kGiB);
    const int64_t buf_cap  = effective_compute_buf_cap_bytes(mbuf_dyn_bytes, vmem_bytes);

    const bool fits_576_mem = !avail_known || avail_gib >= prof.tile_576_mem_avail_gib;
    const bool fits_576_cap = buf_cap <= 0 || buf_cap >= prof.tile_576_compute_buf_bytes;
    if (fits_576_mem && fits_576_cap) {
        return kTileSizeMedium;
    }

    const bool fits_384_mem = !avail_known || avail_gib >= prof.tile_384_mem_avail_gib;
    const bool fits_384_cap = buf_cap <= 0 || buf_cap >= prof.tile_384_compute_buf_bytes;
    if (fits_384_mem && fits_384_cap) {
        return kTileSizeCompact;
    }

    return kTileSizeMinimal;
}

inline VaeTilingDecision resolve_vae_tiling_policy(
        int width,
        int height,
        int64_t mem_avail_bytes,
        int64_t mbuf_dyn_bytes,
        int64_t vmem_bytes,
        VaeFamily vae_family,
        const std::string & prop_tiling_override,
        const std::string & env_tiling_override,
        int prop_tile_size_override,
        float prop_overlap_override) {
    VaeTilingDecision dec;
    const int safe_w = width  > 0 ? width  : 512;
    const int safe_h = height > 0 ? height : 512;
    const VaeMemoryProfile prof = vae_memory_profile(vae_family);

    int explicit_tribool = parse_tribool_override(prop_tiling_override);
    if (explicit_tribool < 0) {
        explicit_tribool = parse_tribool_override(env_tiling_override);
    }

    if (explicit_tribool >= 0) {
        dec.enabled = (explicit_tribool == 1);
        dec.reason  = dec.enabled ? "override-on" : "override-off";
        if (dec.enabled) {
            dec.tile_size    = select_tiled_geometry_size(mem_avail_bytes, mbuf_dyn_bytes, vmem_bytes, vae_family);
            dec.tile_overlap = kDefaultTileOverlap;
        }
    } else {
        const double pixel_ratio =
            (static_cast<double>(safe_w) * static_cast<double>(safe_h)) / (1024.0 * 1024.0);
        const double untiled_req_bytes =
            std::max(kUntiledMinMemAvailGiB, prof.untiled_mem_avail_gib_1024 * pixel_ratio) *
            static_cast<double>(kGiB);
        const double untiled_compute_est_bytes =
            prof.untiled_compute_buf_gib_1024 * pixel_ratio * static_cast<double>(kGiB);

        const int64_t safe_vmem_bytes = (vmem_bytes > kVmemBatchSafetyHeadroomBytes)
                                            ? (vmem_bytes - kVmemBatchSafetyHeadroomBytes)
                                            : 0;
        const bool enough_mem = (mem_avail_bytes <= 0) ||
                                (static_cast<double>(mem_avail_bytes) >= untiled_req_bytes);
        const bool fits_dyn = (mbuf_dyn_bytes <= 0) ||
                              (static_cast<double>(mbuf_dyn_bytes) >= untiled_compute_est_bytes);
        const bool fits_vmem = (safe_vmem_bytes <= 0) ||
                               (static_cast<double>(safe_vmem_bytes) >= untiled_compute_est_bytes);

        if (enough_mem && fits_dyn && fits_vmem) {
            dec.enabled = false;
            dec.reason  = "untiled-high-headroom";
        } else {
            const int tile_px = select_tiled_geometry_size(mem_avail_bytes, mbuf_dyn_bytes, vmem_bytes, vae_family);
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
                } else if (!fits_vmem) {
                    dec.reason = (tile_px == kTileSizeMedium)
                                     ? "tiled-576-vmem-cap"
                                     : (tile_px == kTileSizeCompact ? "tiled-384-vmem-cap"
                                                                    : "tiled-256-vmem-cap");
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

// Backwards-compatible 8-argument overload defaulting to 2D VAE profile (Flux2/KL).
inline VaeTilingDecision resolve_vae_tiling_policy(
        int width,
        int height,
        int64_t mem_avail_bytes,
        int64_t mbuf_dyn_bytes,
        const std::string & prop_tiling_override,
        const std::string & env_tiling_override,
        int prop_tile_size_override,
        float prop_overlap_override) {
    return resolve_vae_tiling_policy(
        width, height, mem_avail_bytes, mbuf_dyn_bytes,
        /*vmem_bytes=*/0, VaeFamily::Flux2Or2d,
        prop_tiling_override, env_tiling_override,
        prop_tile_size_override, prop_overlap_override);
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

} // namespace imagegen_policy
