#pragma once

#include "llama-context-config.h"
#include "llama-model-config.h"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <regex>
#include <string>

// Consolidated runtime configuration for KV cache, Flash KV streamer, and
// recurrent (GDN / SSM) memory modules, parsed once from environment variables.
struct llama_kv_runtime_config {
    static constexpr uint32_t k_default_paged_block_size   = 256u;
    static constexpr uint32_t k_default_paged_init_pages   = 1u;
    static constexpr uint32_t k_default_io_threads         = 6u;
    static constexpr uint32_t k_default_io_chunk_kb        = 1024u;
    static constexpr uint64_t k_max_qsa_cache_mib          = 1024ull;

    // Paged KV cache (src/llama-kv-cache.cpp)
    int8_t   kv_paged                  = -1; // -1 = unset (use caller default), 0 = off, 1 = on
    uint32_t kv_paged_block_size       = k_default_paged_block_size;
    uint32_t kv_paged_init_pages       = k_default_paged_init_pages;
    bool     attn_rot_disable          = false;
    int32_t  kv_cache_debug            = 0;
    bool     q4_pin_kv_width           = false;
    bool     q4_rs_rows_probe          = false;
    uint32_t kv_offload_block_tokens   = 0u; // 0 = auto (64 or 8 for QSA r<=8), else [4, 256]

    // Flash KV streamer (src/llama-qwen4-kv-streamer.cpp + src/llama-kv-cache.cpp)
    bool     qsa_cache_mb_set          = false;
    size_t   qsa_cache_bytes           = 0u; // valid when qsa_cache_mb_set (clamped <= 1024 MiB)
    uint32_t io_threads                = 0u; // 0 = auto (6), else [1, 32]
    uint32_t io_chunk_kb               = 0u; // 0 = auto (1024), else 4-KiB-aligned [64, 8192]
    int8_t   interleave_kv             = -1; // -1 = default (true), 0 = off, 1 = on
    int8_t   o_direct                  = -1; // -1 = default (true), 0 = off, 1 = on

    // Recurrent / GDN memory (src/llama-memory-recurrent.cpp)
    bool        a4_gdn_dbg             = false;
    bool        gdn_deferred_commit    = false;
    bool        q4_gdn_fp16_snap       = true;
    bool        q4_gdn_direct_slot     = true;
    int32_t     q4_fused_rs_verify     = 0;
    bool        q4_rs_host_buffer      = false;
    bool        htp_opfusion_gdn_cpy   = true;
    bool        htp_gdn_select         = true;
    std::string htp_opfilter;

    using env_lookup_fn = std::function<const char *(const char *)>;

    static bool parse_htp_opfusion_gdn_cpy(const char * val) {
        if (val == nullptr) {
            return true;
        }
        const std::string s = llama_ctx_env::trim_ascii(val);
        if (s.empty() || s[0] == '-') {
            return false;
        }
        errno = 0;
        char * end = nullptr;
        const unsigned long long mask = std::strtoull(s.c_str(), &end, 0);
        if (end == s.c_str() || *end != '\0') {
            return false;
        }
        if (mask == 0ull) {
            return false;
        }
        return mask == 1ull || (mask & (1ull << 6)) != 0ull;
    }

    static bool parse_htp_gdn_select(const char * val) {
        if (val == nullptr) {
            return true;
        }
        int64_t parsed = 0;
        if (!llama_ctx_env::try_parse_int64_exact(val, parsed)) {
            return false;
        }
        return parsed >= 1;
    }

    bool htp_opfilter_excludes_gdn() const {
        if (htp_opfilter.empty()) {
            return false;
        }
        try {
            std::regex re(htp_opfilter, std::regex_constants::icase);
            return std::regex_match("GATED_DELTA_NET", re) || std::regex_match("CPY", re);
        } catch (...) {
            return true;
        }
    }

    uint32_t resolve_io_threads(uint32_t caller_cfg) const {
        uint32_t n = caller_cfg;
        if (n == 0u) {
            n = io_threads;
        }
        if (n == 0u) {
            n = k_default_io_threads;
        }
        return std::clamp<uint32_t>(n, 1u, 32u);
    }

    uint32_t resolve_chunk_kb(uint32_t caller_cfg) const {
        uint32_t kb = caller_cfg;
        if (kb == 0u) {
            kb = io_chunk_kb;
        }
        if (kb == 0u) {
            kb = k_default_io_chunk_kb;
        }
        kb = std::clamp<uint32_t>(kb, 64u, 8192u);
        kb = (kb + 3u) & ~3u;
        return std::min<uint32_t>(kb, 8192u);
    }

    static bool resolve_tribool_option(int caller_cfg, int8_t env_tribool, bool default_val) {
        if (caller_cfg == 0) {
            return false;
        }
        if (caller_cfg > 0) {
            return true;
        }
        if (env_tribool == 0) {
            return false;
        }
        if (env_tribool > 0) {
            return true;
        }
        return default_val;
    }

    bool resolve_kv_paged(bool caller_default) const {
        if (kv_paged == 0) {
            return false;
        }
        if (kv_paged > 0) {
            return true;
        }
        return caller_default;
    }

    static llama_kv_runtime_config from_env(const env_lookup_fn & lookup = default_lookup) {
        llama_kv_runtime_config cfg;
        auto get = [&](const char * name) -> const char * {
            return lookup ? lookup(name) : nullptr;
        };

        // Paged KV cache
        if (const char * v = get("LLAMA_KV_PAGED"); v && *v) {
            const int8_t tri = llama_ctx_env::parse_tribool(v);
            if (tri >= 0) {
                cfg.kv_paged = tri;
            } else {
                int64_t n = 0;
                if (llama_ctx_env::try_parse_int64_exact(v, n)) {
                    cfg.kv_paged = (n != 0) ? 1 : 0;
                }
            }
        }
        if (const char * v = get("LLAMA_KV_PAGED_BLOCK_SIZE"); v && *v) {
            int64_t n = 0;
            if (llama_ctx_env::try_parse_int64_exact(v, n) && n > 0) {
                cfg.kv_paged_block_size = static_cast<uint32_t>(
                    std::min<int64_t>(n, std::numeric_limits<uint32_t>::max()));
            }
        }
        if (const char * v = get("LLAMA_KV_PAGED_INIT_PAGES"); v && *v) {
            int64_t n = 0;
            if (llama_ctx_env::try_parse_int64_exact(v, n) && n > 0) {
                cfg.kv_paged_init_pages = static_cast<uint32_t>(
                    std::min<int64_t>(n, std::numeric_limits<uint32_t>::max()));
            }
        }

        cfg.attn_rot_disable = llama_ctx_env::parse_bool(get("LLAMA_ATTN_ROT_DISABLE"), false);
        cfg.kv_cache_debug   = static_cast<int32_t>(
            llama_ctx_env::parse_int64_clamped(get("LLAMA_KV_CACHE_DEBUG"), 0, 0, 10));
        cfg.q4_pin_kv_width  = llama_ctx_env::parse_bool(get("LLAMA_Q4_PIN_KV_WIDTH"), false);
        cfg.q4_rs_rows_probe = llama_ctx_env::parse_bool(get("LLAMA_Q4_RS_ROWS"), false);

        if (const char * v = get("LLAMA_KV_OFFLOAD_BLOCK_TOKENS"); v && *v) {
            int64_t n = 0;
            if (llama_ctx_env::try_parse_int64_exact(v, n) && n >= 4 && n <= 256) {
                cfg.kv_offload_block_tokens = static_cast<uint32_t>(n);
            }
        }

        // Flash KV streamer
        if (const char * v = get("LLAMA_QWEN4_KV_QSA_CACHE_MB"); v && *v) {
            cfg.qsa_cache_mb_set = true;
            const int64_t mib = llama_ctx_env::parse_int64_clamped(
                v, 0, 0, static_cast<int64_t>(k_max_qsa_cache_mib));
            cfg.qsa_cache_bytes = (mib > 0)
                ? static_cast<size_t>(static_cast<uint64_t>(mib) * 1024ull * 1024ull)
                : 0u;
        }
        if (const char * v = get("LLAMA_KV_OFFLOAD_IO_THREADS"); v && *v) {
            const int64_t n = llama_ctx_env::parse_int64_clamped(v, 0, 0, 32);
            if (n > 0) {
                cfg.io_threads = static_cast<uint32_t>(n);
            }
        }
        if (const char * v = get("LLAMA_KV_OFFLOAD_CHUNK_KB"); v && *v) {
            const int64_t n = llama_ctx_env::parse_int64_clamped(v, 0, 0, 8192);
            if (n > 0) {
                uint32_t kb = static_cast<uint32_t>(std::max<int64_t>(64, n));
                kb = (kb + 3u) & ~3u;
                cfg.io_chunk_kb = std::min<uint32_t>(kb, 8192u);
            }
        }
        cfg.interleave_kv = llama_ctx_env::parse_tribool(get("LLAMA_KV_OFFLOAD_INTERLEAVE_KV"));
        cfg.o_direct      = llama_ctx_env::parse_tribool(get("LLAMA_KV_OFFLOAD_O_DIRECT"));

        // Recurrent / GDN memory
        cfg.a4_gdn_dbg           = llama_ctx_env::parse_bool(get("LLAMA_A4_GDN_DBG"), false);
        cfg.gdn_deferred_commit  = llama_ctx_env::parse_bool(get("LLAMA_GDN_DEFERRED_COMMIT"), false);
        cfg.q4_gdn_fp16_snap     = llama_ctx_env::parse_bool(get("LLAMA_Q4_GDN_FP16_SNAP"), true);
        cfg.q4_gdn_direct_slot   = llama_ctx_env::parse_bool(get("LLAMA_Q4_GDN_DIRECT_SLOT"), true);
        cfg.q4_fused_rs_verify   = llama_model_config::parse_q4_fused_rs_verify(get("LLAMA_Q4_FUSED_RS_VERIFY"));
        cfg.q4_rs_host_buffer    = llama_ctx_env::parse_bool(get("LLAMA_Q4_RS_HOST_BUFFER"), false);
        cfg.htp_opfusion_gdn_cpy = parse_htp_opfusion_gdn_cpy(get("GGML_HEXAGON_OPFUSION"));
        cfg.htp_gdn_select       = parse_htp_gdn_select(get("GGML_HEXAGON_GDN_SELECT"));
        if (const char * v = get("GGML_HEXAGON_OPFILTER"); v && *v) {
            cfg.htp_opfilter = v;
        }

        return cfg;
    }

    // Concise one-line summary of active non-default KV/streamer/recurrent overrides.
    std::string format_overrides() const {
        std::string out;
        auto append = [&](const std::string & kv) {
            if (!out.empty()) {
                out += ", ";
            }
            out += kv;
        };

        if (kv_paged >= 0) {
            append(std::string("kv_paged=") + (kv_paged ? "1" : "0"));
        }
        if (kv_paged_block_size != k_default_paged_block_size) {
            append("kv_paged_block_size=" + std::to_string(kv_paged_block_size));
        }
        if (kv_paged_init_pages != k_default_paged_init_pages) {
            append("kv_paged_init_pages=" + std::to_string(kv_paged_init_pages));
        }
        if (attn_rot_disable) {
            append("attn_rot_disable=1");
        }
        if (kv_cache_debug != 0) {
            append("kv_cache_debug=" + std::to_string(kv_cache_debug));
        }
        if (q4_pin_kv_width) {
            append("q4_pin_kv_width=1");
        }
        if (q4_rs_rows_probe) {
            append("q4_rs_rows_probe=1");
        }
        if (kv_offload_block_tokens != 0u) {
            append("kv_offload_block_tokens=" + std::to_string(kv_offload_block_tokens));
        }
        if (qsa_cache_mb_set) {
            append("qsa_cache_mb=" + std::to_string(qsa_cache_bytes / (1024ull * 1024ull)));
        }
        if (io_threads != 0u) {
            append("io_threads=" + std::to_string(io_threads));
        }
        if (io_chunk_kb != 0u) {
            append("io_chunk_kb=" + std::to_string(io_chunk_kb));
        }
        if (interleave_kv >= 0) {
            append(std::string("interleave_kv=") + (interleave_kv ? "1" : "0"));
        }
        if (o_direct >= 0) {
            append(std::string("o_direct=") + (o_direct ? "1" : "0"));
        }
        if (a4_gdn_dbg) {
            append("a4_gdn_dbg=1");
        }
        if (gdn_deferred_commit) {
            append("gdn_deferred_commit=1");
        }
        if (!q4_gdn_fp16_snap) {
            append("q4_gdn_fp16_snap=0");
        }
        if (!q4_gdn_direct_slot) {
            append("q4_gdn_direct_slot=0");
        }
        if (q4_fused_rs_verify != 0) {
            append("q4_fused_rs_verify=" + std::to_string(q4_fused_rs_verify));
        }
        if (q4_rs_host_buffer) {
            append("q4_rs_host_buffer=1");
        }
        if (!htp_opfusion_gdn_cpy) {
            append("htp_opfusion_gdn_cpy=0");
        }
        if (!htp_gdn_select) {
            append("htp_gdn_select=0");
        }
        if (!htp_opfilter.empty()) {
            append("htp_opfilter=" + htp_opfilter);
        }
        return out;
    }

private:
    static const char * default_lookup(const char * name) {
        return std::getenv(name);
    }
};
