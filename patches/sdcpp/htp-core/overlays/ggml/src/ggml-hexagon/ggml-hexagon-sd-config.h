#pragma once

// Unified, strictly validated configuration parser for the vendored
// stable-diffusion.cpp ggml-hexagon backend.
//
// Design goals:
//   1. Completely isolate sdcpp's vendored ggml-hexagon from process-global
//      GGML_HEXAGON_* variables written by co-resident LLM/chat engines.
//      Only explicit runtime overrides (sd_set_runtime_options /
//      sd_set_hexagon_mbuf / sd_set_hexagon_arch) and SD_HEXAGON_* env vars
//      are consumed.
//   2. Eliminate raw atoi() silent-zero / negative-to-size_t wraparound bugs
//      and per-op hot-path getenv() calls.
//   3. Stay header-only with standard C++17 dependencies so host unit tests
//      verify every boundary, precedence rule, and isolation invariant without
//      a Hexagon SDK or Android device.

#include "ggml-hexagon-mem-policy.h"
#include "ggml-hexagon-sd-graph-cache.h"

#include <cerrno>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

struct ggml_hexagon_sd_runtime_overrides {
    // Tri-state / bounded fields: -1 = unset (defer to SD_HEXAGON_* env or default),
    // 0 = explicit off, 1 = explicit on (or bounded non-negative int for oppoll/profile).
    int hostbuf       = -1;
    int conv2d        = -1;
    int parallel_load = -1;
    int oppoll        = -1;
    int profile       = -1;
    int batch_stats   = -1;
};

struct ggml_hexagon_sd_resolved_config {
    // Memory / arch-derived bounds
    size_t vmem        = 0;
    bool   dma64       = false;

    // Runtime feature toggles (resolved once at backend init; no hot-path getenv)
    bool     hostbuf       = false;
    bool     conv2d        = false;
    bool     conv2d_debug  = false;
    uint32_t conv2d_dump   = 0;
    bool     parallel_load = false;
    size_t   fa_bc         = 0;      // 0 = auto
    bool     fa_debug      = false;
    bool     mm_debug      = false;
    bool     no_rope_apply = false;
    bool     rope_debug    = false;
    bool     im2col_debug  = false;

    // Queue / scheduler / kernel knobs (SD_HEXAGON_* only)
    int         verbose           = 0;
    size_t      opbatch           = 1024;
    size_t      opqueue           = 16;
    size_t      opbufs            = 16;
    size_t      optrace           = 0;      // 0 = derive opbatch * 256
    size_t      oppoll            = 0;
    uint64_t    wait_timeout_ms     = 30000;
    size_t      graph_cache_entries = GGML_HEXAGON_SD_GRAPH_CACHE_DEFAULT_ENTRIES;
    bool        mbuf_dynamic_guard  = true;
    bool        nx_swiglu           = true;
    bool        nx_swiglu_dead_alloc = true;
    bool        norm_mod_hoist_fuse = true;
    int         opfusion          = 1;
    std::string opfilter;
    bool        batch_stats       = false;
    int         profile           = 0;
    std::string profile_pmu_spec;
    int         etm               = 0;
    std::string power_mode;
    size_t      nhvx              = 0;
    int         nhmx              = 0;
    int         group_norm_scalar = 0;
    int         mm_select         = 2;
    int         fa_select         = 2;
    int         fa_head_split     = 1;
    int         gdn_select        = 2;
    int         ar_select         = 2;
    int         ar_scatter        = 1;
    std::string devices_spec;

    std::vector<std::string> ignored_legacy_envs;
    std::vector<std::string> warnings;
};

namespace ggml_hexagon_sd_config_detail {

using EnvLookupFn = std::function<const char *(const char *)>;

constexpr size_t kMinVmemBytes = ggml_hexagon_mem_policy_detail::mib(512);

inline const char * default_env_lookup(const char * name) {
    return (name && *name) ? std::getenv(name) : nullptr;
}

inline const char * lookup_nonempty(const EnvLookupFn & lookup, const char * name) {
    if (!lookup || !name || !*name) {
        return nullptr;
    }
    const char * v = lookup(name);
    return (v && *v) ? v : nullptr;
}

inline bool parse_int_bounded(const char * raw, int min_v, int max_v, int & out) {
    if (!raw || !*raw) {
        return false;
    }
    const std::string s = ggml_hexagon_mem_policy_detail::trim_cstr(raw);
    if (s.empty()) {
        return false;
    }
    errno = 0;
    char * end = nullptr;
    const long v = std::strtol(s.c_str(), &end, 10);
    if (errno == ERANGE || end == s.c_str() || !end || *end != '\0') {
        return false;
    }
    if (v < min_v || v > max_v) {
        return false;
    }
    out = static_cast<int>(v);
    return true;
}

inline bool parse_size_u64_bounded(const char * raw, size_t min_v, size_t max_v, size_t & out) {
    if (!raw || !*raw) {
        return false;
    }
    const std::string s = ggml_hexagon_mem_policy_detail::trim_cstr(raw);
    if (s.empty() || s[0] == '-' || s[0] == '+') {
        return false;
    }
    errno = 0;
    char * end = nullptr;
    const unsigned long long v = std::strtoull(s.c_str(), &end, 0);
    if (errno == ERANGE || end == s.c_str() || !end || *end != '\0') {
        return false;
    }
    if (v < min_v || v > max_v) {
        return false;
    }
    out = static_cast<size_t>(v);
    return true;
}

// Strict tri-state boolean parser: returns -1 on invalid, 0 on off, 1 on on.
inline int parse_bool_strict(const char * raw) {
    if (!raw || !*raw) {
        return -1;
    }
    const std::string s = ggml_hexagon_mem_policy_detail::to_lower_ascii(
        ggml_hexagon_mem_policy_detail::trim_cstr(raw));
    if (s == "1" || s == "true" || s == "on" || s == "yes") {
        return 1;
    }
    if (s == "0" || s == "false" || s == "off" || s == "no") {
        return 0;
    }
    return -1;
}

}  // namespace ggml_hexagon_sd_config_detail

// Resolve all sdcpp ggml-hexagon runtime options from explicit overrides and
// SD_HEXAGON_* env vars, while explicitly ignoring process-global
// GGML_HEXAGON_* variables written by co-resident chat/LLM engines.
inline ggml_hexagon_sd_resolved_config ggml_hexagon_sd_resolve_config(
        int                                          arch,
        const ggml_hexagon_sd_runtime_overrides &    overrides,
        const ggml_hexagon_sd_config_detail::EnvLookupFn & lookup =
            ggml_hexagon_sd_config_detail::default_env_lookup,
        size_t default_opbatch = 1024,
        size_t default_opqueue = 16,
        size_t default_opbufs  = 16,
        size_t default_oppoll  = 0,
        size_t default_nhvx    = 0,
        int    default_nhmx    = 0) {
    using namespace ggml_hexagon_sd_config_detail;
    using namespace ggml_hexagon_mem_policy_detail;

    const ggml_hexagon_arch_memory_profile profile = ggml_hexagon_get_arch_memory_profile(arch);

    ggml_hexagon_sd_resolved_config cfg;
    cfg.vmem    = profile.default_vmem;
    cfg.dma64   = profile.default_dma64;
    cfg.opbatch = default_opbatch;
    cfg.opqueue = default_opqueue;
    cfg.opbufs  = default_opbufs;
    cfg.oppoll  = default_oppoll;
    cfg.nhvx    = default_nhvx;
    cfg.nhmx    = default_nhmx;

    // Record any co-resident GGML_HEXAGON_* process env vars that we intentionally ignore.
    static const char * const kLegacyGlobalEnvs[] = {
        "GGML_HEXAGON_ARCH",
        "GGML_HEXAGON_MBUF",
        "GGML_HEXAGON_VMEM",
        "GGML_HEXAGON_DMA64",
        "GGML_HEXAGON_HOSTBUF",
        "GGML_HEXAGON_CONV2D",
        "GGML_HEXAGON_NO_CONV2D",
        "GGML_HEXAGON_DEVICES",
        "GGML_HEXAGON_NDEV",
        "GGML_HEXAGON_VERBOSE",
        "GGML_HEXAGON_OPBATCH",
        "GGML_HEXAGON_OPQUEUE",
        "GGML_HEXAGON_OPBUFS",
        "GGML_HEXAGON_OPTRACE",
        "GGML_HEXAGON_OPPOLL",
        "GGML_HEXAGON_WAIT_TIMEOUT_MS",
        "GGML_HEXAGON_GRAPH_CACHE_ENTRIES",
        "GGML_HEXAGON_MBUF_DYNAMIC_GUARD",
        "GGML_HEXAGON_NX_SWIGLU",
        "GGML_HEXAGON_NX_SWIGLU_DEAD_ALLOC",
        "GGML_HEXAGON_NORM_MOD_HOIST_FUSE",
        "GGML_HEXAGON_KREA_NORM_MOD_FUSE",
        "GGML_HEXAGON_OPFUSION",
        "GGML_HEXAGON_OPFILTER",
        "GGML_HEXAGON_BATCHSTATS",
        "GGML_HEXAGON_PROFILE",
        "GGML_HEXAGON_POWER_MODE",
        "GGML_HEXAGON_FA_BC",
        "GGML_HEXAGON_FA_DEBUG",
        "GGML_HEXAGON_CONV2D_DUMP",
        "GGML_HEXAGON_CONV2D_DEBUG",
        "GGML_HEXAGON_MM_DEBUG",
        "GGML_HEXAGON_NO_ROPE_APPLY",
        "GGML_HEXAGON_ROPE_DEBUG",
        "GGML_HEXAGON_IM2COL_DEBUG",
    };
    for (const char * legacy_name : kLegacyGlobalEnvs) {
        if (lookup_nonempty(lookup, legacy_name) != nullptr) {
            cfg.ignored_legacy_envs.emplace_back(legacy_name);
        }
    }

    auto resolve_tri_bool = [&](int override_val, const char * env_name, bool default_val) -> bool {
        if (override_val >= 0) {
            return override_val != 0;
        }
        if (const char * raw = lookup_nonempty(lookup, env_name)) {
            const int parsed = parse_bool_strict(raw);
            if (parsed >= 0) {
                return parsed != 0;
            }
            cfg.warnings.push_back(
                std::string("ggml-hex: invalid ") + env_name + "='" + raw +
                "', keeping default " + (default_val ? "1" : "0"));
        }
        return default_val;
    };

    cfg.hostbuf       = resolve_tri_bool(overrides.hostbuf,       "SD_HEXAGON_HOSTBUF",       false);
    cfg.conv2d        = resolve_tri_bool(overrides.conv2d,        "SD_HEXAGON_CONV2D",        false);
    cfg.parallel_load = resolve_tri_bool(overrides.parallel_load, "SD_HEXAGON_PARALLEL_LOAD", false);

    if (const char * raw = lookup_nonempty(lookup, "SD_HEXAGON_NO_CONV2D")) {
        const int parsed = parse_bool_strict(raw);
        if (parsed == 1) {
            cfg.conv2d = false;
        } else if (parsed < 0) {
            cfg.warnings.push_back(std::string("ggml-hex: invalid SD_HEXAGON_NO_CONV2D='") + raw + "', ignoring");
        }
    }

    if (const char * raw = lookup_nonempty(lookup, "SD_HEXAGON_CONV2D_DEBUG")) {
        const int parsed = parse_bool_strict(raw);
        if (parsed >= 0) {
            cfg.conv2d_debug = (parsed != 0);
        } else {
            cfg.warnings.push_back(std::string("ggml-hex: invalid SD_HEXAGON_CONV2D_DEBUG='") + raw + "', ignoring");
        }
    }

    if (const char * raw = lookup_nonempty(lookup, "SD_HEXAGON_CONV2D_DUMP")) {
        size_t parsed = 0;
        if (parse_size_u64_bounded(raw, 0, 1024, parsed)) {
            cfg.conv2d_dump = static_cast<uint32_t>(parsed);
        } else {
            cfg.warnings.push_back(std::string("ggml-hex: invalid SD_HEXAGON_CONV2D_DUMP='") + raw + "', keeping 0");
        }
    }

    if (const char * raw = lookup_nonempty(lookup, "SD_HEXAGON_FA_BC")) {
        size_t parsed = 0;
        if (parse_size_u64_bounded(raw, 1, 65536, parsed)) {
            cfg.fa_bc = parsed;
        } else {
            cfg.warnings.push_back(std::string("ggml-hex: invalid SD_HEXAGON_FA_BC='") + raw + "', keeping auto");
        }
    }

    if (const char * raw = lookup_nonempty(lookup, "SD_HEXAGON_FA_DEBUG")) {
        const int parsed = parse_bool_strict(raw);
        if (parsed >= 0) {
            cfg.fa_debug = (parsed != 0);
        } else {
            cfg.warnings.push_back(std::string("ggml-hex: invalid SD_HEXAGON_FA_DEBUG='") + raw + "', ignoring");
        }
    }

    auto read_bool_flag = [&](const char * name, bool & dst) {
        if (const char * raw = lookup_nonempty(lookup, name)) {
            const int parsed = parse_bool_strict(raw);
            if (parsed >= 0) {
                dst = (parsed != 0);
            } else {
                cfg.warnings.push_back(std::string("ggml-hex: invalid ") + name + "='" + raw + "', ignoring");
            }
        }
    };
    read_bool_flag("SD_HEXAGON_MM_DEBUG",      cfg.mm_debug);
    read_bool_flag("SD_HEXAGON_NO_ROPE_APPLY", cfg.no_rope_apply);
    read_bool_flag("SD_HEXAGON_ROPE_DEBUG",    cfg.rope_debug);
    read_bool_flag("SD_HEXAGON_IM2COL_DEBUG",  cfg.im2col_debug);

    if (const char * raw = lookup_nonempty(lookup, "SD_HEXAGON_VMEM")) {
        size_t parsed = 0;
        if (parse_mbuf_size(trim_cstr(raw), /*allow_zero=*/false, parsed) && parsed >= kMinVmemBytes) {
            cfg.vmem = parsed;
        } else {
            cfg.warnings.push_back(
                std::string("ggml-hex: invalid SD_HEXAGON_VMEM='") + raw +
                "', keeping v" + std::to_string(arch) + " default " + std::to_string(cfg.vmem / kMiB) + "M");
        }
    }

    if (const char * raw = lookup_nonempty(lookup, "SD_HEXAGON_DMA64")) {
        const int parsed = parse_bool_strict(raw);
        if (parsed >= 0) {
            if (parsed == 1 && !profile.default_dma64) {
                cfg.warnings.push_back(
                    "ggml-hex: SD_HEXAGON_DMA64=1 unsupported on v" + std::to_string(arch) + ", keeping disabled");
                cfg.dma64 = false;
            } else {
                cfg.dma64 = (parsed != 0);
            }
        } else {
            cfg.warnings.push_back(std::string("ggml-hex: invalid SD_HEXAGON_DMA64='") + raw + "', keeping default");
        }
    }

    auto read_int = [&](const char * name, int min_v, int max_v, int & dst) {
        if (const char * raw = lookup_nonempty(lookup, name)) {
            int parsed = 0;
            if (parse_int_bounded(raw, min_v, max_v, parsed)) {
                dst = parsed;
            } else {
                cfg.warnings.push_back(
                    std::string("ggml-hex: invalid ") + name + "='" + raw +
                    "', keeping default " + std::to_string(dst));
            }
        }
    };
    auto read_size = [&](const char * name, size_t min_v, size_t max_v, size_t & dst) {
        if (const char * raw = lookup_nonempty(lookup, name)) {
            size_t parsed = 0;
            if (parse_size_u64_bounded(raw, min_v, max_v, parsed)) {
                dst = parsed;
            } else {
                cfg.warnings.push_back(
                    std::string("ggml-hex: invalid ") + name + "='" + raw +
                    "', keeping default " + std::to_string(dst));
            }
        }
    };

    read_int("SD_HEXAGON_VERBOSE", 0, 10, cfg.verbose);
    read_size("SD_HEXAGON_OPBATCH", 1, 65536, cfg.opbatch);
    read_size("SD_HEXAGON_OPQUEUE", 1, 1024, cfg.opqueue);
    read_size("SD_HEXAGON_OPBUFS",  0, 64, cfg.opbufs);
    read_size("SD_HEXAGON_OPTRACE", 0, 1048576, cfg.optrace);
    if (overrides.oppoll >= 0) {
        if (overrides.oppoll <= 10000000) {
            cfg.oppoll = static_cast<size_t>(overrides.oppoll);
        } else {
            cfg.warnings.push_back(
                "ggml-hex: invalid runtime override oppoll=" + std::to_string(overrides.oppoll) +
                ", keeping default " + std::to_string(cfg.oppoll));
        }
    } else {
        read_size("SD_HEXAGON_OPPOLL", 0, 10000000, cfg.oppoll);
    }
    {
        size_t wait_ms = static_cast<size_t>(cfg.wait_timeout_ms);
        read_size("SD_HEXAGON_WAIT_TIMEOUT_MS", 1000, 600000, wait_ms);
        cfg.wait_timeout_ms = static_cast<uint64_t>(wait_ms);
    }
    read_size("SD_HEXAGON_GRAPH_CACHE_ENTRIES",
              GGML_HEXAGON_SD_GRAPH_CACHE_MIN_ENTRIES,
              GGML_HEXAGON_SD_GRAPH_CACHE_MAX_ENTRIES,
              cfg.graph_cache_entries);
    cfg.mbuf_dynamic_guard   = resolve_tri_bool(-1, "SD_HEXAGON_MBUF_DYNAMIC_GUARD", true);
    cfg.nx_swiglu            = resolve_tri_bool(-1, "SD_HEXAGON_NX_SWIGLU", true);
    cfg.nx_swiglu_dead_alloc = resolve_tri_bool(-1, "SD_HEXAGON_NX_SWIGLU_DEAD_ALLOC", true);
    if (lookup_nonempty(lookup, "SD_HEXAGON_NORM_MOD_HOIST_FUSE") != nullptr) {
        cfg.norm_mod_hoist_fuse = resolve_tri_bool(-1, "SD_HEXAGON_NORM_MOD_HOIST_FUSE", true);
    } else {
        cfg.norm_mod_hoist_fuse = resolve_tri_bool(-1, "SD_HEXAGON_KREA_NORM_MOD_FUSE", true);
    }
    read_int("SD_HEXAGON_OPFUSION", 0, 1, cfg.opfusion);
    read_int("SD_HEXAGON_ETM",      0, 1, cfg.etm);
    read_size("SD_HEXAGON_NHVX",    0, 32, cfg.nhvx);
    read_int("SD_HEXAGON_NHMX",     0, 8, cfg.nhmx);
    read_int("SD_HEXAGON_GROUP_NORM_SCALAR", 0, 1, cfg.group_norm_scalar);
    read_int("SD_HEXAGON_MM_SELECT",     0, 2, cfg.mm_select);
    read_int("SD_HEXAGON_FA_SELECT",     0, 2, cfg.fa_select);
    read_int("SD_HEXAGON_FA_HEAD_SPLIT", 0, 1, cfg.fa_head_split);
    read_int("SD_HEXAGON_GDN_SELECT",    0, 2, cfg.gdn_select);
    read_int("SD_HEXAGON_AR_SELECT",     0, 2, cfg.ar_select);
    read_int("SD_HEXAGON_AR_SCATTER",    0, 1, cfg.ar_scatter);

    if (const char * raw = lookup_nonempty(lookup, "SD_HEXAGON_OPFILTER")) {
        cfg.opfilter = raw;
    }
    cfg.batch_stats = resolve_tri_bool(overrides.batch_stats, "SD_HEXAGON_BATCHSTATS", false);
    if (overrides.profile >= 0) {
        if (overrides.profile <= 3) {
            cfg.profile = overrides.profile;
        } else {
            cfg.warnings.push_back(
                "ggml-hex: invalid runtime override profile=" + std::to_string(overrides.profile) +
                ", keeping default " + std::to_string(cfg.profile));
        }
    } else if (const char * raw = lookup_nonempty(lookup, "SD_HEXAGON_PROFILE")) {
        const std::string trimmed = trim_cstr(raw);
        if (trimmed.find(',') != std::string::npos) {
            cfg.profile          = 2;
            cfg.profile_pmu_spec = trimmed;
        } else {
            read_int("SD_HEXAGON_PROFILE", 0, 3, cfg.profile);
        }
    }
    if (const char * raw = lookup_nonempty(lookup, "SD_HEXAGON_POWER_MODE")) {
        cfg.power_mode = trim_cstr(raw);
    }
    if (const char * raw = lookup_nonempty(lookup, "SD_HEXAGON_DEVICES")) {
        cfg.devices_spec = trim_cstr(raw);
    }

    return cfg;
}

// MOSS-Image DiT fused HTP kernels (MOSS_MODULATE, RMS_NORM_MUL_MODULATE,
// MOSS_GATE_RESIDUAL, MOSS_GATE_RMS_MODULATE, GLU_SITU, and MUL_MAT_QK_NORM)
// rely on native HVX FP32 ops introduced in Hexagon v79
// (Q6_Vsf_vadd/vmpy_VsfVsf). All elementwise MOSS ops stream through 2D DMA
// (40-bit DMA64 safe on v81/v85); MUL_MAT_QK_NORM stages w_q/w_k via 40-bit
// 2D DMA on v81/v85 and guards its remaining 32-bit epilogue operands (plus
// extended w_q/w_k on <= v79) via DMA64 extended-buffer checks. Keep v73/v75 off.
static constexpr int kGgmlHexagonMossFusionMinArch = 79;

inline bool ggml_hexagon_sd_supports_moss_fusions(int arch) {
    return arch >= kGgmlHexagonMossFusionMinArch;
}

inline bool ggml_hexagon_sd_parse_moss_qkv_epi_fused(const char * env) {
    return !env || std::strcmp(env, "0") != 0;
}

inline bool ggml_hexagon_sd_supports_moss_qk_norm_fusion(
        int arch, bool env_enabled, bool single_device, bool fusion_flag_enabled) {
    return env_enabled && ggml_hexagon_sd_supports_moss_fusions(arch) &&
           single_device && fusion_flag_enabled;
}

// On v81+ (arch > 79), MUL_MAT_QK_NORM stages w_q and w_k into VTCM via 40-bit
// 2D DMA descriptors, so extended DMA64 w_q/w_k buffers are safe. On <= v79,
// 2D DMA is 32-bit only and any extended w_q or w_k must fall back.
inline bool ggml_hexagon_sd_qk_norm_weights_dma64_safe(
        int arch, bool dma64, bool w_q_extended, bool w_k_extended) {
    if (!dma64 || arch > 79) {
        return true;
    }
    return !w_q_extended && !w_k_extended;
}
