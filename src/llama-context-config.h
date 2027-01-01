#pragma once

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <string>

namespace llama_ctx_env {

inline std::string trim_ascii(const char * val) {
    if (!val) {
        return {};
    }
    const char * b = val;
    while (*b && std::isspace(static_cast<unsigned char>(*b))) {
        ++b;
    }
    const char * e = b + std::strlen(b);
    while (e > b && std::isspace(static_cast<unsigned char>(*(e - 1)))) {
        --e;
    }
    return std::string(b, static_cast<size_t>(e - b));
}

inline std::string to_lower_ascii(std::string s) {
    for (char & c : s) {
        if (c >= 'A' && c <= 'Z') {
            c = static_cast<char>(c - 'A' + 'a');
        }
    }
    return s;
}

inline bool parse_bool(const char * val, bool default_val) {
    const std::string s = to_lower_ascii(trim_ascii(val));
    if (s.empty()) {
        return default_val;
    }
    if (s == "1" || s == "true" || s == "yes" || s == "on") {
        return true;
    }
    if (s == "0" || s == "false" || s == "no" || s == "off") {
        return false;
    }
    errno = 0;
    char * end = nullptr;
    const long long n = std::strtoll(s.c_str(), &end, 10);
    if (end != s.c_str() && *end == '\0') {
        return n != 0;
    }
    return default_val;
}

// Tri-state boolean: -1 = auto/unset/malformed, 0 = explicit off, 1 = explicit on.
inline int8_t parse_tribool(const char * val) {
    const std::string s = to_lower_ascii(trim_ascii(val));
    if (s.empty()) {
        return -1;
    }
    if (s == "0" || s == "false" || s == "off" || s == "no") {
        return 0;
    }
    if (s == "1" || s == "true" || s == "on" || s == "yes") {
        return 1;
    }
    return -1;
}

inline int64_t parse_int64_clamped(const char * val, int64_t default_val, int64_t lo, int64_t hi) {
    const std::string s = trim_ascii(val);
    if (s.empty()) {
        return default_val;
    }
    errno = 0;
    char * end = nullptr;
    const long long parsed = std::strtoll(s.c_str(), &end, 10);
    if (end == s.c_str() || *end != '\0') {
        return default_val;
    }
    if (errno == ERANGE) {
        return parsed == LLONG_MAX ? hi : lo;
    }
    const int64_t clamped = std::clamp<int64_t>(static_cast<int64_t>(parsed), lo, hi);
    return clamped;
}

// Strict integer parse that succeeds only on valid base-10 strings within [lo, hi];
// returns false without modifying `out` when unset, malformed, or out-of-range.
inline bool try_parse_int64_exact(const char * val, int64_t & out) {
    const std::string s = trim_ascii(val);
    if (s.empty()) {
        return false;
    }
    errno = 0;
    char * end = nullptr;
    const long long parsed = std::strtoll(s.c_str(), &end, 10);
    if (end == s.c_str() || *end != '\0' || errno == ERANGE) {
        return false;
    }
    out = static_cast<int64_t>(parsed);
    return true;
}

inline double parse_double_clamped(const char * val, double default_val, double lo, double hi) {
    const std::string s = trim_ascii(val);
    if (s.empty()) {
        return default_val;
    }
    errno = 0;
    char * end = nullptr;
    const double parsed = std::strtod(s.c_str(), &end);
    if (end == s.c_str() || *end != '\0' || !std::isfinite(parsed)) {
        return default_val;
    }
    return std::clamp(parsed, lo, hi);
}

} // namespace llama_ctx_env

// Unified layout epoch for llama_context's compiled/allocated graph cache.
// Any change across these dimensions makes previously allocated graph slots stale.
struct llama_graph_layout_epoch {
    uint64_t alloc_gen              = 0;
    uint64_t mem_storage_gen        = 0;
    uint64_t moe_window_gen         = 0;
    bool     kv_flash_active        = false;
    bool     elastic_compute_active = false;

    bool operator==(const llama_graph_layout_epoch & other) const noexcept {
        return alloc_gen              == other.alloc_gen &&
               mem_storage_gen        == other.mem_storage_gen &&
               moe_window_gen         == other.moe_window_gen &&
               kv_flash_active        == other.kv_flash_active &&
               elastic_compute_active == other.elastic_compute_active;
    }

    bool operator!=(const llama_graph_layout_epoch & other) const noexcept {
        return !(*this == other);
    }
};

enum class llama_kv_offload_force_mode : uint8_t {
    none      = 0,
    idle      = 1,
    streaming = 2,
};

// Consolidated runtime configuration parsed once in llama_context's constructor
// from process environment variables (replacing scattered getenv() calls).
struct llama_context_runtime_config {
    static constexpr int32_t  k_default_graph_cache_cap            = 8;
    static constexpr uint32_t k_graph_cache_multi_max_tokens       = 128u;
    static constexpr uint32_t k_default_kv_offload_qsa_min_tokens  = 16384u;
    static constexpr size_t   k_default_kv_offload_min_bytes       = 32ULL * 1024ULL * 1024ULL;
    static constexpr uint32_t k_default_kv_offload_min_tokens      = 2048u;

    static constexpr bool can_use_multi_graph_cache(
            bool reuse_disable, int32_t cache_cap, uint32_t n_tokens) {
        return !reuse_disable && cache_cap > 1 && n_tokens <= k_graph_cache_multi_max_tokens;
    }
#if defined(__ANDROID__)
    static constexpr bool     k_default_state_io_drop_cache        = true;
#else
    static constexpr bool     k_default_state_io_drop_cache        = false;
#endif

    // MoE / Qwen4 / DFlash runtime switches
    bool        moe_chunk_paging_requested = false;
    std::string moe_chunk_paging_raw;

    uint32_t    qwen4_rs                   = 0;
    bool        qwen4_rs_set               = false;
    std::string qwen4_rs_raw;

    std::string q4_dflash_sync_scope;
    bool        q4_dflash_sel_cpu          = false;

    int32_t     q4_target_sync_scope       = 0;     // 0, 1, 2, 3
    int32_t     qwen4_ple_hoist            = 1;     // 0, 1, 2
    std::string q4_target_sync_dir;

    // Graph cache & compute-buffer sizing
    bool        graph_reuse_disable        = false;
    int32_t     graph_cache_cap            = k_default_graph_cache_cap;
    int32_t     elastic_compute_ubatch     = 0;     // 0 = disabled
    bool        long_ctx_ubatch_cap        = true;

    // Diagnostic probes
    bool        fw_probe                   = false;
    bool        fw_probe_sync              = false;
    bool        dump_inp_embd              = false;

    // State serialization / restore IO
    int32_t     state_io_threads           = 0;     // 0 = auto, else [1, 16]
    bool        state_io_drop_cache        = k_default_state_io_drop_cache;

    // Flash KV offload & 3-tier pressure policy
    std::string kv_offload_dir;
    std::string tmpdir;
    int8_t      kv_streaming               = -1;    // -1 = auto (>128K), 0 = off, 1 = on
    bool        kv_offload_all_arch        = false;
    bool        kv_offload_idle_compact    = true;
    int64_t     unified_window_mib = 0;
    int64_t     unified_headroom_mib = 0;
    bool        physical_verify = false;
    bool        kv_first_pressure          = true;
    llama_kv_offload_force_mode kv_offload_force_mode = llama_kv_offload_force_mode::none;
    size_t      kv_offload_min_bytes       = k_default_kv_offload_min_bytes;
    uint32_t    kv_offload_min_tokens      = k_default_kv_offload_min_tokens;
    uint32_t    kv_offload_qsa_min_tokens  = k_default_kv_offload_qsa_min_tokens;

    using env_lookup_fn = std::function<const char *(const char *)>;

    static llama_context_runtime_config from_env(const env_lookup_fn & lookup = default_lookup) {
        llama_context_runtime_config cfg;
        auto get = [&](const char * name) -> const char * {
            return lookup ? lookup(name) : nullptr;
        };

        // LLAMA_MOE_CHUNK_PAGING (for diagnostic warning when !moe_slots)
        if (const char * v = get("LLAMA_MOE_CHUNK_PAGING"); v && *v) {
            cfg.moe_chunk_paging_raw       = v;
            cfg.moe_chunk_paging_requested = llama_ctx_env::parse_bool(v, false);
        }

        // LLAMA_QWEN4_RS
        if (const char * v = get("LLAMA_QWEN4_RS"); v != nullptr) {
            cfg.qwen4_rs_set = true;
            cfg.qwen4_rs_raw = v;
            cfg.qwen4_rs     = static_cast<uint32_t>(
                llama_ctx_env::parse_int64_clamped(v, 0, 0, 64));
        }

        // LLAMA_Q4_DFLASH_SYNC_SCOPE
        if (const char * v = get("LLAMA_Q4_DFLASH_SYNC_SCOPE"); v && *v) {
            cfg.q4_dflash_sync_scope = v;
        }

        // LLAMA_Q4_DFLASH_SEL_CPU
        cfg.q4_dflash_sel_cpu = llama_ctx_env::parse_bool(get("LLAMA_Q4_DFLASH_SEL_CPU"), false);

        // LLAMA_Q4_TARGET_SYNC_SCOPE (exact 0/1/2/3 match)
        if (const char * v = get("LLAMA_Q4_TARGET_SYNC_SCOPE"); v && *v) {
            if (std::strcmp(v, "3") == 0) {
                cfg.q4_target_sync_scope = 3;
            } else if (std::strcmp(v, "2") == 0) {
                cfg.q4_target_sync_scope = 2;
            } else if (std::strcmp(v, "1") == 0) {
                cfg.q4_target_sync_scope = 1;
            } else {
                cfg.q4_target_sync_scope = 0;
            }
        }

        // LLAMA_QWEN4_PLE_HOIST (exact 0/1/2 match)
        if (const char * v = get("LLAMA_QWEN4_PLE_HOIST"); v && *v) {
            cfg.qwen4_ple_hoist = (v[0] == '0') ? 0 : (v[0] == '2') ? 2 : 1;
        }

        // LLAMA_Q4_TARGET_SYNC_DIR
        if (const char * v = get("LLAMA_Q4_TARGET_SYNC_DIR"); v && *v) {
            cfg.q4_target_sync_dir = v;
        }

        // LLAMA_GRAPH_REUSE_DISABLE & LLAMA_GRAPH_CACHE_SIZE
        cfg.graph_reuse_disable = llama_ctx_env::parse_bool(get("LLAMA_GRAPH_REUSE_DISABLE"), false);
        cfg.graph_cache_cap     = static_cast<int32_t>(
            llama_ctx_env::parse_int64_clamped(
                get("LLAMA_GRAPH_CACHE_SIZE"), k_default_graph_cache_cap, 1, 16));
        if (cfg.graph_reuse_disable) {
            cfg.graph_cache_cap = 1;
        }

        // LLAMA_ELASTIC_COMPUTE_UBATCH & LLAMA_LONG_CTX_UBATCH_CAP
        cfg.elastic_compute_ubatch = static_cast<int32_t>(
            llama_ctx_env::parse_int64_clamped(
                get("LLAMA_ELASTIC_COMPUTE_UBATCH"), 0, 0, std::numeric_limits<int32_t>::max()));
        cfg.long_ctx_ubatch_cap = llama_ctx_env::parse_bool(get("LLAMA_LONG_CTX_UBATCH_CAP"), true);

        // Diagnostic probes
        cfg.fw_probe      = llama_ctx_env::parse_bool(get("LLAMA_FW_PROBE"), false);
        cfg.fw_probe_sync = llama_ctx_env::parse_bool(get("LLAMA_FW_PROBE_SYNC"), false);
        cfg.dump_inp_embd = llama_ctx_env::parse_bool(get("MB_DUMP_INP_EMBD"), false);

        // LLAMA_STATE_IO_THREADS & LLAMA_STATE_IO_DROP_CACHE
        if (const char * v = get("LLAMA_STATE_IO_THREADS"); v && *v) {
            const int64_t parsed = llama_ctx_env::parse_int64_clamped(v, 0, 0, 16);
            if (parsed >= 1) {
                cfg.state_io_threads = static_cast<int32_t>(parsed);
            }
        }
        cfg.state_io_drop_cache = llama_ctx_env::parse_bool(
            get("LLAMA_STATE_IO_DROP_CACHE"), k_default_state_io_drop_cache);

        // KV offload & pressure ladder
        if (const char * v = get("LLAMA_KV_OFFLOAD_DIR"); v && *v) {
            cfg.kv_offload_dir = v;
        }
        if (const char * v = get("TMPDIR"); v && *v) {
            cfg.tmpdir = v;
        }
        cfg.kv_streaming            = llama_ctx_env::parse_tribool(get("LLAMA_KV_STREAMING"));
        cfg.kv_offload_all_arch     = llama_ctx_env::parse_bool(get("LLAMA_KV_OFFLOAD_ALL_ARCH"), false);
        cfg.kv_offload_idle_compact = llama_ctx_env::parse_bool(get("LLAMA_KV_OFFLOAD_IDLE_COMPACT"), true);
        cfg.unified_window_mib = llama_ctx_env::parse_int64_clamped(get("LLAMA_UNIFIED_WINDOW_MIB"), 0, 0, 65536);
        cfg.unified_headroom_mib = llama_ctx_env::parse_int64_clamped(get("LLAMA_UNIFIED_HEADROOM_MIB"), 0, 0, 65536);
        cfg.physical_verify = llama_ctx_env::parse_bool(get("LLAMA_UNIFIED_VERIFY"), false);
        cfg.kv_first_pressure       = llama_ctx_env::parse_bool(get("LLAMA_KV_FIRST_PRESSURE"), true);

        if (const char * fm = get("LLAMA_KV_OFFLOAD_FORCE_MODE"); fm && *fm) {
            if (std::strcmp(fm, "idle") == 0) {
                cfg.kv_offload_force_mode = llama_kv_offload_force_mode::idle;
            } else if (std::strcmp(fm, "streaming") == 0) {
                cfg.kv_offload_force_mode = llama_kv_offload_force_mode::streaming;
            }
        }

        if (const char * eb = get("LLAMA_KV_OFFLOAD_MIN_BYTES"); eb && *eb) {
            int64_t v = -1;
            if (llama_ctx_env::try_parse_int64_exact(eb, v) && v >= 0) {
                cfg.kv_offload_min_bytes = static_cast<size_t>(v);
            }
        } else if (const char * em = get("LLAMA_KV_OFFLOAD_MIN_MB"); em && *em) {
            int64_t v = -1;
            if (llama_ctx_env::try_parse_int64_exact(em, v) && v >= 0) {
                constexpr uint64_t k_mib = 1024ULL * 1024ULL;
                const uint64_t uv = static_cast<uint64_t>(v);
                cfg.kv_offload_min_bytes = (uv > std::numeric_limits<size_t>::max() / k_mib)
                    ? std::numeric_limits<size_t>::max()
                    : static_cast<size_t>(uv * k_mib);
            }
        }

        if (const char * et = get("LLAMA_KV_OFFLOAD_MIN_TOKENS"); et && *et) {
            int64_t v = -1;
            if (llama_ctx_env::try_parse_int64_exact(et, v) && v >= 0) {
                cfg.kv_offload_min_tokens = static_cast<uint32_t>(
                    std::min<int64_t>(v, std::numeric_limits<uint32_t>::max()));
            }
        }

        if (const char * eq = get("LLAMA_KV_OFFLOAD_QSA_MIN_TOKENS"); eq && *eq) {
            int64_t v = 0;
            if (llama_ctx_env::try_parse_int64_exact(eq, v) && v > 0) {
                cfg.kv_offload_qsa_min_tokens = static_cast<uint32_t>(
                    std::min<int64_t>(v, std::numeric_limits<uint32_t>::max()));
            }
        }

        return cfg;
    }

    // Concise one-line summary of active non-default overrides (empty when all defaults).
    std::string format_overrides() const {
        std::string out;
        auto append = [&](const std::string & kv) {
            if (!out.empty()) {
                out += ", ";
            }
            out += kv;
        };

        if (unified_window_mib) {
            append("unified_window_mib=" + std::to_string(unified_window_mib));
        }
        if (unified_headroom_mib) {
            append("unified_headroom_mib=" + std::to_string(unified_headroom_mib));
        }
        if (physical_verify) {
            append("physical_verify=1");
        }
        if (qwen4_rs != 0) {
            append("qwen4_rs=" + std::to_string(qwen4_rs));
        }
        if (!q4_dflash_sync_scope.empty()) {
            append("dflash_sync_scope=" + q4_dflash_sync_scope);
        }
        if (q4_dflash_sel_cpu) {
            append("dflash_sel_cpu=1");
        }
        if (q4_target_sync_scope != 0) {
            append("q4_target_sync_scope=" + std::to_string(q4_target_sync_scope));
        }
        if (qwen4_ple_hoist != 1) {
            append("qwen4_ple_hoist=" + std::to_string(qwen4_ple_hoist));
        }
        if (!q4_target_sync_dir.empty()) {
            append("q4_target_sync_dir=" + q4_target_sync_dir);
        }
        if (graph_reuse_disable) {
            append("graph_reuse_disable=1");
        }
        if (graph_cache_cap != k_default_graph_cache_cap && !graph_reuse_disable) {
            append("graph_cache_cap=" + std::to_string(graph_cache_cap));
        }
        if (elastic_compute_ubatch > 0) {
            append("elastic_ubatch=" + std::to_string(elastic_compute_ubatch));
        }
        if (!long_ctx_ubatch_cap) {
            append("long_ctx_ubatch_cap=0");
        }
        if (fw_probe) {
            append("fw_probe=1");
        }
        if (fw_probe_sync) {
            append("fw_probe_sync=1");
        }
        if (dump_inp_embd) {
            append("dump_inp_embd=1");
        }
        if (state_io_threads > 0) {
            append("state_io_threads=" + std::to_string(state_io_threads));
        }
        if (state_io_drop_cache != k_default_state_io_drop_cache) {
            append(std::string("state_io_drop_cache=") + (state_io_drop_cache ? "1" : "0"));
        }
        if (!kv_offload_dir.empty()) {
            append("kv_offload_dir=" + kv_offload_dir);
        }
        if (kv_streaming >= 0) {
            append(std::string("kv_streaming=") + (kv_streaming ? "1" : "0"));
        }
        if (kv_offload_all_arch) {
            append("kv_offload_all_arch=1");
        }
        if (!kv_offload_idle_compact) {
            append("kv_offload_idle_compact=0");
        }
        if (!kv_first_pressure) {
            append("kv_first_pressure=0");
        }
        if (kv_offload_force_mode == llama_kv_offload_force_mode::idle) {
            append("kv_offload_force_mode=idle");
        } else if (kv_offload_force_mode == llama_kv_offload_force_mode::streaming) {
            append("kv_offload_force_mode=streaming");
        }
        if (kv_offload_min_bytes != k_default_kv_offload_min_bytes) {
            append("kv_offload_min_bytes=" + std::to_string(kv_offload_min_bytes));
        }
        if (kv_offload_min_tokens != k_default_kv_offload_min_tokens) {
            append("kv_offload_min_tokens=" + std::to_string(kv_offload_min_tokens));
        }
        if (kv_offload_qsa_min_tokens != k_default_kv_offload_qsa_min_tokens) {
            append("kv_offload_qsa_min_tokens=" + std::to_string(kv_offload_qsa_min_tokens));
        }
        return out;
    }

    // Dynamic per-step test hooks (intentionally read live on every call so
    // pressure-ladder tests can mutate simulated clock / MemAvailable mid-lifetime).
    static bool try_read_test_now_ms(int64_t & out_ms, const env_lookup_fn & lookup = default_lookup) {
        return llama_ctx_env::try_parse_int64_exact(
            lookup ? lookup("LLAMA_MOE_TEST_NOW_MS") : nullptr, out_ms);
    }

    static bool try_read_test_memavail_kb(int64_t & out_kb, const env_lookup_fn & lookup = default_lookup) {
        return llama_ctx_env::try_parse_int64_exact(
            lookup ? lookup("LLAMA_MOE_TEST_MEMAVAIL_KB") : nullptr, out_kb);
    }

private:
    static const char * default_lookup(const char * name) {
        return std::getenv(name);
    }
};
