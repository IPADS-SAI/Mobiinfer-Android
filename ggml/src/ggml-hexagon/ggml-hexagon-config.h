#ifndef GGML_HEXAGON_CONFIG_H
#define GGML_HEXAGON_CONFIG_H

#include "ggml-hexagon-graph-cache.h"
#include "ggml-hexagon-oppoll.h"
#include "htp-bw-controller.h"
#include "htp/htp-ops.h"

#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#ifndef GGML_HEXAGON_MAX_SESSIONS
#define GGML_HEXAGON_MAX_SESSIONS 16
#endif

// Lookup callback signature for deterministic environment parsing in tests.
// When empty/null, callers default to std::getenv.
using ggml_hexagon_env_lookup_fn = std::function<const char *(const char *)>;

struct ggml_hexagon_device_config {
    int         physical_idx = 0;
    int         virtual_idx  = 0;
    int         domain_id    = 0;
    std::string domain_name;
    std::string name;

    std::vector<ggml_hexagon_device_config> mdev_group;
};

// Optional integer prefill. Keep the expert scope separate so it is possible
// to measure changes to routed projections without also changing attention.
struct ggml_hexagon_int_hmx_config {
    enum class scope { dense = 0, both = 1, experts = 2 };

    uint8_t group_tiles = 0;  // 32 K elements per tile, 0 disables the path
    scope   projections = scope::dense;
    bool    automatic   = false;
    bool    fwht        = false;

    bool enabled(bool routed) const {
        return group_tiles && (routed ? projections != scope::dense : projections != scope::experts);
    }

    // Encode the resolved settings, so aliases share a namespace and disabled
    // configurations remain compatible with pre-existing FP16 KV snapshots.
    uint32_t snapshot_id() const {
        if (!group_tiles) {
            return 0;
        }
        return group_tiles | (uint32_t(automatic) << 8) | (uint32_t(fwht) << 9) | (uint32_t(projections) << 10);
    }

    // Budget at least one full HMX tile per logical expert on average.
    // A single policy covers every selected expert, even on skewed routes.
    static bool auto_experts(int64_t tokens, int64_t routes, int64_t experts) {
        if (experts <= 0 || routes <= 0 || tokens / 64 < experts / routes + (experts % routes != 0)) {
            return false;
        }
        return (tokens >= 512 && routes >= 8) ||
               (tokens >= 1024 && (routes >= 4 || (routes >= 2 && experts <= 16)));
    }
};

// Single-point, immutable-at-init configuration for the Hexagon HTP backend.
// Populated once at backend registration via ggml_hexagon_config_parse().
struct ggml_hexagon_config {
    // ---- Architecture & device topology ----
    int         arch              = 0;     // resolved Hexagon arch (e.g. 73/75/79/81/85)

    std::vector<ggml_hexagon_device_config> devices; // GGML_HEXAGON_DEVICES / GGML_HEXAGON_NDEV

    size_t nhvx       = 0;                          // GGML_HEXAGON_NHVX (0 = use all)
    int    nhmx       = 1;                          // GGML_HEXAGON_NHMX (0 = HVX only)
    size_t vtcm_size  = 0;                          // GGML_HEXAGON_VTCM_SIZE (0 = auto)
    size_t vmem       = HTP_OP_MAX_VMEM_DEFAULT;    // GGML_HEXAGON_VMEM (arch<75 defaults to 3000 MiB)
    bool   hostbuf    = true;                       // GGML_HEXAGON_HOSTBUF
    bool   dma64      = false;                      // GGML_HEXAGON_DMA64 (defaults to arch > 79)
    int    power_mode = HTP_POWER_MODE_BURST;       // GGML_HEXAGON_POWER_MODE

    size_t mbuf_dyn    = 512ul * 1024 * 1024;       // GGML_HEXAGON_MBUF [0]
    size_t mbuf_static = 1ul * 1024 * 1024 * 1024;  // GGML_HEXAGON_MBUF [1]
    size_t mbuf_total  = 0;                         // GGML_HEXAGON_MBUF [2] (0 = unconstrained)

    // ---- Kernel selection & fusion ----
    int      mm_select                  = 2;     // GGML_HEXAGON_MM_SELECT
    bool     moe_hmx_pipeline           = true;  // GGML_HEXAGON_MOE_HMX_PIPELINE
    ggml_hexagon_int_hmx_config int_hmx;         // GGML_HEXAGON_INT_HMX{,_MOE,_FWHT}
    std::string int_hmx_policy;                  // Immutable dispatch settings for KV snapshots
    bool     moe_hmx_serial             = false; // GGML_HEXAGON_MOE_HMX_SERIAL
    bool     hmx_smallm_pipeline        = true;  // GGML_HEXAGON_HMX_SMALLM_PIPELINE
    bool     disable_vec_dot_32x4       = false; // GGML_HEXAGON_4ROW / GGML_HEXAGON_Q2K_4ROW
    int      mm_moe_hvx_first_max_nrows = 0;     // GGML_HEXAGON_MOE_HVX_FIRST_MAX_NROWS (0 = auto, [4, 4096])
    int      mm_dense_hvx_max_rows      = -1;    // GGML_HEXAGON_MM_DENSE_HVX_MAX_ROWS (-1 = auto)
    bool     has_mm_dense_hvx_override  = false;
    int      fa_select                  = 2;     // GGML_HEXAGON_FA_SELECT
    int      fa_split                   = 1;     // GGML_HEXAGON_FA_SPLIT
    int      li_select                  = 2;     // GGML_HEXAGON_LI_SELECT
    int      gdn_select                 = 2;     // GGML_HEXAGON_GDN_SELECT
    int      ar_select                  = 2;     // GGML_HEXAGON_AR_SELECT
    int      ar_scatter                 = 1;     // GGML_HEXAGON_AR_SCATTER
    uint64_t opfusion                   = 1;     // GGML_HEXAGON_OPFUSION
    int      vtcm_pin                   = 1;     // GGML_HEXAGON_VTCM_PIN
    int      fuse_wnorm                 = 1;     // GGML_HEXAGON_FUSE_WNORM
    int      fuse_router                = 1;     // GGML_HEXAGON_FUSE_ROUTER
    int      fuse_attn_rope             = 1;     // GGML_HEXAGON_FUSE_ATTN_ROPE
    int      fuse_qsa_expand_add        = 1;     // GGML_HEXAGON_FUSE_QSA_EXPAND_ADD
    int      rt_repack                  = 1;     // GGML_HEXAGON_RT_REPACK
    std::string opfilter;                        // GGML_HEXAGON_OPFILTER

    // ---- Batching, queues, caching, and DMA pacing ----
    int opbatch              = 2048;                                           // GGML_HEXAGON_OPBATCH
    int opqueue              = 8;                                              // GGML_HEXAGON_OPQUEUE
    int optrace              = 2048 * HTP_TRACE_MAX_EVENTS + 131072;           // GGML_HEXAGON_OPTRACE
    int oppoll               = 0;                                              // GGML_HEXAGON_OPPOLL (0|1|2)
    int graph_cache_entries  = (int) GGML_HEXAGON_GRAPH_CACHE_DEFAULT_ENTRIES; // GGML_HEXAGON_GRAPH_CACHE_ENTRIES
    int compiled_batch_cache = 1;                                              // GGML_HEXAGON_COMPILED_BATCH_CACHE
    htp_bw_config dma_bw;                                                      // GGML_HEXAGON_DMA_PACE_*

    // ---- Diagnostics, profiling & internal probes ----
    int                   verbose  = 0; // GGML_HEXAGON_VERBOSE
    int                   profile  = 0; // GGML_HEXAGON_PROFILE
    bool                  has_profile_override = false;
    std::vector<uint32_t> pmu_evt  = { 0x3, 0x111, 0x100, 0x105, 0x240, 0x256, 0x7D, 0x8C };
    int                   opbufstat = 0; // GGML_HEXAGON_OPBUFSTAT
    int                   etm       = 0; // GGML_HEXAGON_ETM
    std::string           rtt_trace;     // GGML_HEXAGON_RTT_TRACE
    int                   rtt_trace_v2 = 0; // GGML_HEXAGON_RTT_TRACE_V2
    bool                  trace_buf    = false; // GGML_HEXAGON_TRACE_BUF

    bool        moe_resize_profile     = false; // LLAMA_MOE_RESIZE_PROFILE
    bool        test_fail_k8_map       = false; // LLAMA_MOE_TEST_FAIL_K8_MAP
    uint32_t    test_inject_error_once = 0;     // GGML_HEXAGON_TEST_INJECT_ERROR_ONCE (0=off, valid non-fatal HTP_STATUS_*)
    int         q4_dsp_boundary    = 0;     // LLAMA_Q4_DSP_BOUNDARY (0..7)
    int         q4_boundary_op_mask = 0;    // LLAMA_Q4_BOUNDARY_OP_MASK (0..63)
    std::string q4_dsp_profile_path;        // LLAMA_Q4_DSP_PROFILE_PATH
    int         q4_fa_numerics      = 0;    // LLAMA_Q4_FA_NUMERICS
    int         q4_fa_fixed_bc      = 0;    // LLAMA_Q4_FA_FIXED_BC
    int         q4_indexer_numerics = 0;    // LLAMA_Q4_INDEXER_NUMERICS

    // ---- Parse diagnostics ----
    std::vector<std::string> warnings;
    std::vector<std::string> non_default_overrides;
};

// Parse helpers (pure host C++17, zero Hexagon SDK dependencies).
size_t       ggml_hexagon_config_parse_size(const char * str, size_t default_unit = 1024 * 1024);
int          ggml_hexagon_power_mode_from_str(const char * s);
const char * ggml_hexagon_power_mode_to_str(int mode);

// Step 1: Check explicit GGML_HEXAGON_ARCH override before hardware auto-detection.
// Returns parsed arch (>0) and sets *has_override = true when explicitly set and valid;
// otherwise returns 0 and sets *has_override = false.
int ggml_hexagon_config_parse_arch_override(
        const ggml_hexagon_env_lookup_fn & lookup = nullptr,
        bool * has_override = nullptr,
        std::vector<std::string> * warnings = nullptr);

// Step 2: Parse all Hexagon backend configuration parameters given the resolved arch.
// Throws std::invalid_argument if LLAMA_Q4_BOUNDARY_OP_MASK is malformed or out of [0, 63].
ggml_hexagon_config ggml_hexagon_config_parse(
        int resolved_arch,
        const ggml_hexagon_env_lookup_fn & lookup = nullptr,
        bool is_android = false);

// Format one deterministic single-line summary of the active Hexagon configuration
// (key active values + any non-default overrides).
std::string ggml_hexagon_config_format_summary(const ggml_hexagon_config & cfg);

static inline std::string ggml_hexagon_config_int_hmx_policy(const ggml_hexagon_config & cfg) {
    return std::to_string(cfg.arch) + "," + std::to_string(cfg.nhvx) + "," + std::to_string(cfg.vtcm_size) +
           "," + std::to_string(cfg.opfusion) + "," + cfg.opfilter;
}

// ---- Single-source inline helpers for dynamic per-model / test-mutable overrides ----
// Placed inline in the header so standalone unit tests linking htp-kparams.cpp or
// htp-fusion.cpp without ggml-hexagon-config.cpp stay link-compatible while sharing
// one exact parser definition with ggml_hexagon_config_parse().

static inline const char * ggml_hexagon_cfg_lookup_raw(
        const char * name,
        const ggml_hexagon_env_lookup_fn & lookup = nullptr) {
    return lookup ? lookup(name) : std::getenv(name);
}

static inline int ggml_hexagon_cfg_resolve_mm_dense_hvx_max_rows(
        int fallback,
        const ggml_hexagon_env_lookup_fn & lookup = nullptr) {
    const char * raw = ggml_hexagon_cfg_lookup_raw("GGML_HEXAGON_MM_DENSE_HVX_MAX_ROWS", lookup);
    return (raw && *raw) ? std::atoi(raw) : fallback;
}

static inline bool ggml_hexagon_cfg_resolve_moe_hmx_pipeline(
        bool fallback,
        const ggml_hexagon_env_lookup_fn & lookup = nullptr) {
    const char * raw = ggml_hexagon_cfg_lookup_raw("GGML_HEXAGON_MOE_HMX_PIPELINE", lookup);
    return (raw && *raw) ? (std::atoi(raw) != 0) : fallback;
}

static inline int ggml_hexagon_cfg_resolve_moe_hvx_first_max_nrows(
        int fallback,
        const ggml_hexagon_env_lookup_fn & lookup = nullptr,
        bool * invalid_out = nullptr) {
    if (invalid_out) {
        *invalid_out = false;
    }
    const char * raw = ggml_hexagon_cfg_lookup_raw("GGML_HEXAGON_MOE_HVX_FIRST_MAX_NROWS", lookup);
    if (raw && *raw) {
        char * end = nullptr;
        const long v = std::strtol(raw, &end, 10);
        if (end != raw && end && *end == '\0' && v >= 4 && v <= 4096) {
            return (int) v;
        }
        if (invalid_out) {
            *invalid_out = true;
        }
    }
    return fallback;
}

// The gate/up solver re-reads per-model overrides after backend registration.
// Use the same lookup here. Bits 0..11 describe the integer mode, bit 12
// distinguishes untiled weights and bits 13..26 describe the expert path.
static inline uint32_t ggml_hexagon_cfg_int_hmx_snapshot_id(
        const ggml_hexagon_int_hmx_config & hmx, bool repack, int moe_hvx_rows, bool moe_pipeline,
        const ggml_hexagon_env_lookup_fn & lookup = nullptr) {
    uint32_t id = hmx.snapshot_id();
    if (!id) {
        return 0;
    }
    id |= uint32_t(!repack) << 12;
    if (hmx.enabled(true)) {
        const int rows = ggml_hexagon_cfg_resolve_moe_hvx_first_max_nrows(moe_hvx_rows, lookup);
        id |= uint32_t(!ggml_hexagon_cfg_resolve_moe_hmx_pipeline(moe_pipeline, lookup)) << 13;
        // Fewer than 64 routed tokens cannot enter the integer kernel.
        id |= uint32_t(rows >= 64 ? rows : 0) << 14;
    }
    return id;
}

static inline bool ggml_hexagon_cfg_resolve_fuse_swiglu_mmid_hmx(
        const ggml_hexagon_env_lookup_fn & lookup = nullptr) {
    const char * raw = ggml_hexagon_cfg_lookup_raw("GGML_HEXAGON_FUSE_SWIGLU_MMID_HMX", lookup);
    return raw && raw[0] == '1';
}

static inline bool ggml_hexagon_cfg_resolve_q4_gdn_direct_slot(
        const ggml_hexagon_env_lookup_fn & lookup = nullptr) {
    const char * raw = ggml_hexagon_cfg_lookup_raw("LLAMA_Q4_GDN_DIRECT_SLOT", lookup);
    if (!raw) {
        return true;
    }
    const char * b = raw;
    while (*b && std::isspace((unsigned char) *b)) {
        ++b;
    }
    const char * e = b + std::strlen(b);
    while (e > b && std::isspace((unsigned char) e[-1])) {
        --e;
    }
    if (b == e) {
        return true;
    }
    std::string s(b, (size_t) (e - b));
    for (char & c : s) {
        c = (char) std::tolower((unsigned char) c);
    }
    if (s == "0" || s == "false" || s == "off" || s == "no") {
        return false;
    }
    if (s == "1" || s == "true" || s == "on" || s == "yes") {
        return true;
    }
    char * end = nullptr;
    const long long n = std::strtoll(s.c_str(), &end, 10);
    if (end != s.c_str() && *end == '\0') {
        return n != 0;
    }
    return true;
}

static inline const char * ggml_hexagon_cfg_resolve_libhtp_dir(
        const ggml_hexagon_env_lookup_fn & lookup = nullptr) {
    const char * raw = ggml_hexagon_cfg_lookup_raw("GGML_HEXAGON_LIBHTP_DIR", lookup);
    return (raw && *raw) ? raw : nullptr;
}

static inline bool ggml_hexagon_cfg_resolve_bool_flag(
        const char * name,
        bool fallback,
        const ggml_hexagon_env_lookup_fn & lookup = nullptr) {
    const char * raw = ggml_hexagon_cfg_lookup_raw(name, lookup);
    if (!raw || !*raw) {
        return fallback;
    }
    return raw[0] != '0';
}

// Valid one-shot fault-injection status codes for GGML_HEXAGON_TEST_INJECT_ERROR_ONCE:
// positive non-fatal HTP_STATUS_* error codes (2..15, excluding HTP_STATUS_OK=1 and HTP_STATUS_MOE_MISS=6).
static inline bool ggml_hexagon_is_valid_test_inject_status(uint32_t status) {
    return status > (uint32_t) HTP_STATUS_OK &&
           status <= 15u &&
           status != (uint32_t) HTP_STATUS_MOE_MISS;
}

#endif // GGML_HEXAGON_CONFIG_H
