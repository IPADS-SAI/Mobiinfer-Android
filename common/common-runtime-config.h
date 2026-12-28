#pragma once

// Single-point environment variable configuration for MobiInfer common/
// utilities, CLI argument lookup, speculative decoding, DFlash/DSpark/A4,
// and diagnostic runtime knobs.
//
// Design goals:
//   1. Single authoritative raw std::getenv() lookup point (`raw_env`) for
//      common/ runtime knobs, common.cpp/arg.cpp environment lookups, and
//      server-http.cpp GCP compatibility parameters.
//   2. Per-instance snapshot via `common_runtime_config::from_env()` using a
//      zero-overhead templated `from_lookup_impl<Lookup>()` (no std::function
//      overhead on the production path, and no process-wide static cache for
//      mutable speculative config).
//   3. Single-variable `*_from_env()` helpers for targeted lookups without
//      scanning unrelated env vars.
//   4. Concise deterministic `[spec-cfg]` summary (empty at defaults so normal
//      runs emit zero extra log noise).

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <set>
#include <string>

struct common_runtime_config {
    using lookup_fn = std::function<const char *(const char *)>;

    // ── Draft & Speculative Core ─────────────────────────────────────────────
    int32_t     draft_max_ctx           = 0;     // LLAMA_DRAFT_MAX_CTX (>0 caps safe draft ctx)
    bool        dflash_causal           = false; // LLAMA_DFLASH_CAUSAL (non-empty and != "0")
    bool        dflash_fused_inject     = true;  // LLAMA_DFLASH_FUSED_INJECT (false iff exact "0")
    bool        dflash_fused_inject_denoise = false; // LLAMA_DFLASH_FUSED_INJECT_DENOISE (exact "1" only)
    bool        dflash_defer_process    = true;  // LLAMA_DFLASH_DEFER_PROCESS (false iff exact "0")
    int         spec_adaptive           = -1;    // LLAMA_SPEC_ADAPTIVE (-1=unset, 0=off, 1=on)
    bool        dspark_media_features   = false; // LLAMA_DSPARK_MEDIA_FEATURES (non-empty and != '0')
    bool        dspark_target_positions = false; // LLAMA_DSPARK_TARGET_POSITIONS (non-empty and != '0')

    // ── G2-A4 Pool / Guard / Diagnostics ─────────────────────────────────────
    bool        a4_resync_after_reject  = false; // LLAMA_A4_RESYNC_AFTER_REJECT
    bool        a4_guard_log            = false; // LLAMA_A4_GUARD_LOG
    float       a4_guard_tau            = 0.0f;  // LLAMA_A4_GUARD_TAU
    bool        a4_allow_htp_pool       = false; // LLAMA_A4_ALLOW_HTP_POOL (exact "1" only)
    std::string a4_allow_htp_pool_raw;           // raw value for invalid-override warning
    bool        dspark_a4_dev_pool      = false; // LLAMA_DSPARK_A4_DEV_POOL
    bool        spec_a4_stats           = false; // LLAMA_SPEC_A4_STATS
    bool        spec_a4_timing          = false; // LLAMA_SPEC_A4_TIMING
    bool        a4_rs_seq_present       = false; // LLAMA_A4_RS_SEQ (present)
    std::string a4_rs_seq_raw;
    bool        aux_topk_dev            = false; // LLAMA_AUX_TOPK_DEV
    bool        aux_topk_host           = false; // LLAMA_AUX_TOPK_HOST
    bool        a4_pool_static          = false; // LLAMA_A4_POOL_STATIC
    bool        a4_state_hash           = false; // LLAMA_A4_STATE_HASH
    bool        spec_margin_dbg         = false; // LLAMA_SPEC_MARGIN_DBG
    std::set<int64_t> a4_force_pool_cycles;      // LLAMA_A4_FORCE_POOL_CYCLE (CSV >0)
    std::set<int64_t> a4_force_reject_cycles;    // LLAMA_A4_FORCE_REJECT_CYCLE (CSV >0)

    // ── Q4 Probes ────────────────────────────────────────────────────────────
    bool        q4_rs_rows              = false; // LLAMA_Q4_RS_ROWS (starts with '1')

    // ── Single raw lookup point for MobiInfer common/ headers & helpers ──────
    static const char * raw_env(const char * name) {
        return (name && *name) ? std::getenv(name) : nullptr;
    }

    // ── Common utility environment helpers (common.cpp / server-http.cpp) ───
    static bool is_no_color_env(const char * val) {
        return val != nullptr && val[0] != '\0';
    }

    static bool is_dumb_term_env(const char * val) {
        return val != nullptr && std::strcmp(val, "dumb") == 0;
    }

    static std::string resolve_model_endpoint(const char * model_endpoint_env, const char * hf_endpoint_env) {
        const char * endpoint_env = model_endpoint_env ? model_endpoint_env : hf_endpoint_env;
        std::string model_endpoint = "https://huggingface.co/";
        if (endpoint_env) {
            model_endpoint = endpoint_env;
            if (!model_endpoint.empty() && model_endpoint.back() != '/') {
                model_endpoint += '/';
            }
        }
        return model_endpoint;
    }

    static std::string parse_non_empty_env(
            const char * value,
            const std::string & default_value,
            bool ensure_leading_slash = false) {
        if (value == nullptr || value[0] == '\0') {
            return default_value;
        }
        std::string val = value;
        if (ensure_leading_slash && !val.empty() && val[0] != '/') {
            val.insert(val.begin(), '/');
        }
        return val;
    }

    static std::string read_non_empty_env(
            const char * name,
            const std::string & default_value,
            bool ensure_leading_slash = false) {
        return parse_non_empty_env(raw_env(name), default_value, ensure_leading_slash);
    }

    // ── Pure single-variable parsers ─────────────────────────────────────────
    static bool parse_bool_env(const char * val, bool fallback) {
        if (val == nullptr || *val == '\0') {
            return fallback;
        }
        if (std::strcmp(val, "0") == 0 || std::strcmp(val, "false") == 0 ||
            std::strcmp(val, "FALSE") == 0 || std::strcmp(val, "off") == 0 ||
            std::strcmp(val, "OFF") == 0) {
            return false;
        }
        if (std::strcmp(val, "1") == 0 || std::strcmp(val, "true") == 0 ||
            std::strcmp(val, "TRUE") == 0 || std::strcmp(val, "on") == 0 ||
            std::strcmp(val, "ON") == 0) {
            return true;
        }
        return fallback;
    }

    static bool parse_i32_env(const char * val, int32_t & out) {
        if (val == nullptr || *val == '\0') {
            return false;
        }
        errno = 0;
        char * end = nullptr;
        const long parsed = std::strtol(val, &end, 10);
        if (end == val || *end != '\0' || errno == ERANGE) {
            return false;
        }
        if (parsed < std::numeric_limits<int32_t>::min() || parsed > std::numeric_limits<int32_t>::max()) {
            return false;
        }
        out = static_cast<int32_t>(parsed);
        return true;
    }

    static bool parse_f32_env(const char * val, float & out) {
        if (val == nullptr || *val == '\0') {
            return false;
        }
        char * end = nullptr;
        const float parsed = std::strtof(val, &end);
        if (end == val || *end != '\0' || !std::isfinite(parsed)) {
            return false;
        }
        out = parsed;
        return true;
    }

    static bool parse_non_zero_char(const char * v) {
        return v != nullptr && *v != '\0' && *v != '0';
    }

    static bool parse_not_exact_zero(const char * v) {
        return !(v != nullptr && v[0] == '0' && v[1] == '\0');
    }

    static bool parse_q4_rs_rows(const char * v) {
        return v != nullptr && *v == '1';
    }

    static int32_t parse_draft_max_ctx(const char * v) {
        if (v == nullptr || *v == '\0') {
            return 0;
        }
        errno = 0;
        char * end = nullptr;
        const long parsed = std::strtol(v, &end, 10);
        if (end == v || errno == ERANGE || parsed <= 0 ||
            parsed > (long) std::numeric_limits<int32_t>::max()) {
            return 0;
        }
        return (int32_t) parsed;
    }

    static float parse_guard_tau(const char * v) {
        if (v == nullptr || *v == '\0') {
            return 0.0f;
        }
        char * end = nullptr;
        const double parsed = std::strtod(v, &end);
        if (end == v || !std::isfinite(parsed)) {
            return 0.0f;
        }
        return (float) parsed;
    }

    static int parse_spec_adaptive(const char * v) {
        if (v == nullptr || *v == '\0') {
            return -1;
        }
        const bool on = std::strcmp(v, "0") != 0 &&
                        std::strcmp(v, "false") != 0 &&
                        std::strcmp(v, "off") != 0;
        return on ? 1 : 0;
    }

    static std::set<int64_t> parse_positive_cycle_list(const char * v) {
        std::set<int64_t> out;
        if (v == nullptr || *v == '\0') {
            return out;
        }
        const char * p = v;
        while (*p != '\0') {
            char * end = nullptr;
            const long k = std::strtol(p, &end, 10);
            if (end == p) {
                break;
            }
            if (k > 0) {
                out.insert((int64_t) k);
            }
            p = (*end == ',') ? end + 1 : end;
        }
        return out;
    }

    // ── Zero-overhead single-variable env accessors ──────────────────────────
    static int32_t draft_max_ctx_from_env() {
        return parse_draft_max_ctx(raw_env("LLAMA_DRAFT_MAX_CTX"));
    }

    static bool q4_rs_rows_from_env() {
        return parse_q4_rs_rows(raw_env("LLAMA_Q4_RS_ROWS"));
    }

    // ── Loaders ──────────────────────────────────────────────────────────────
    static common_runtime_config from_env() {
        return from_lookup_impl(raw_env);
    }

    static common_runtime_config from_lookup(const lookup_fn & lookup) {
        if (!lookup) {
            return from_lookup_impl([](const char *) -> const char * { return nullptr; });
        }
        return from_lookup_impl(lookup);
    }

    // Concise deterministic summary of non-default overrides (empty at defaults).
    std::string format_summary() const {
        std::string out;
        auto append = [&](const std::string & kv) {
            if (!out.empty()) {
                out += ", ";
            }
            out += kv;
        };

        if (draft_max_ctx > 0) {
            append("draft_max_ctx=" + std::to_string(draft_max_ctx));
        }
        if (dflash_causal) {
            append("dflash_causal=1");
        }
        if (!dflash_fused_inject) {
            append("dflash_fused_inject=0");
        }
        if (dflash_fused_inject_denoise) {
            append("dflash_fused_inject_denoise=1");
        }
        if (!dflash_defer_process) {
            append("dflash_defer_process=0");
        }
        if (spec_adaptive >= 0) {
            append(std::string("spec_adaptive=") + (spec_adaptive ? "1" : "0"));
        }
        if (dspark_media_features) {
            append("dspark_media_features=1");
        }
        if (dspark_target_positions) {
            append("dspark_target_positions=1");
        }
        if (a4_resync_after_reject) {
            append("a4_resync_after_reject=1");
        }
        if (a4_guard_log) {
            append("a4_guard_log=1");
        }
        if (a4_guard_tau != 0.0f) {
            append("a4_guard_tau=" + std::to_string(a4_guard_tau));
        }
        if (a4_allow_htp_pool) {
            append("a4_allow_htp_pool=1");
        }
        if (dspark_a4_dev_pool) {
            append("dspark_a4_dev_pool=1");
        }
        if (spec_a4_stats) {
            append("spec_a4_stats=1");
        }
        if (spec_a4_timing) {
            append("spec_a4_timing=1");
        }
        if (a4_rs_seq_present && !a4_rs_seq_raw.empty()) {
            append("a4_rs_seq=" + a4_rs_seq_raw);
        }
        if (aux_topk_dev) {
            append("aux_topk_dev=1");
        }
        if (aux_topk_host) {
            append("aux_topk_host=1");
        }
        if (a4_pool_static) {
            append("a4_pool_static=1");
        }
        if (a4_state_hash) {
            append("a4_state_hash=1");
        }
        if (spec_margin_dbg) {
            append("spec_margin_dbg=1");
        }
        if (!a4_force_pool_cycles.empty()) {
            append("a4_force_pool_cycles=" + std::to_string(a4_force_pool_cycles.size()));
        }
        if (!a4_force_reject_cycles.empty()) {
            append("a4_force_reject_cycles=" + std::to_string(a4_force_reject_cycles.size()));
        }
        if (q4_rs_rows) {
            append("q4_rs_rows=1");
        }
        return out;
    }

private:
    template <typename Lookup>
    static common_runtime_config from_lookup_impl(const Lookup & lookup) {
        common_runtime_config cfg;
        auto get = [&](const char * name) -> const char * {
            return lookup(name);
        };

        cfg.draft_max_ctx = parse_draft_max_ctx(get("LLAMA_DRAFT_MAX_CTX"));
        if (const char * v = get("LLAMA_DFLASH_CAUSAL")) {
            cfg.dflash_causal = (*v != '\0' && std::strcmp(v, "0") != 0);
        }
        cfg.dflash_fused_inject     = parse_not_exact_zero(get("LLAMA_DFLASH_FUSED_INJECT"));
        if (const char * v = get("LLAMA_DFLASH_FUSED_INJECT_DENOISE")) {
            cfg.dflash_fused_inject_denoise = std::strcmp(v, "1") == 0;
        }
        cfg.dflash_defer_process    = parse_not_exact_zero(get("LLAMA_DFLASH_DEFER_PROCESS"));
        cfg.spec_adaptive           = parse_spec_adaptive(get("LLAMA_SPEC_ADAPTIVE"));
        cfg.dspark_media_features   = parse_non_zero_char(get("LLAMA_DSPARK_MEDIA_FEATURES"));
        cfg.dspark_target_positions = parse_non_zero_char(get("LLAMA_DSPARK_TARGET_POSITIONS"));

        cfg.a4_resync_after_reject = parse_non_zero_char(get("LLAMA_A4_RESYNC_AFTER_REJECT"));
        cfg.a4_guard_log           = parse_non_zero_char(get("LLAMA_A4_GUARD_LOG"));
        cfg.a4_guard_tau           = parse_guard_tau(get("LLAMA_A4_GUARD_TAU"));
        if (const char * v = get("LLAMA_A4_ALLOW_HTP_POOL")) {
            cfg.a4_allow_htp_pool_raw = v;
            cfg.a4_allow_htp_pool     = (std::strcmp(v, "1") == 0);
        }
        cfg.dspark_a4_dev_pool     = parse_non_zero_char(get("LLAMA_DSPARK_A4_DEV_POOL"));
        cfg.spec_a4_stats          = parse_non_zero_char(get("LLAMA_SPEC_A4_STATS"));
        cfg.spec_a4_timing         = parse_non_zero_char(get("LLAMA_SPEC_A4_TIMING"));
        if (const char * v = get("LLAMA_A4_RS_SEQ")) {
            cfg.a4_rs_seq_present = true;
            cfg.a4_rs_seq_raw     = v;
        }
        cfg.aux_topk_dev           = parse_non_zero_char(get("LLAMA_AUX_TOPK_DEV"));
        cfg.aux_topk_host          = parse_non_zero_char(get("LLAMA_AUX_TOPK_HOST"));
        cfg.a4_pool_static         = parse_non_zero_char(get("LLAMA_A4_POOL_STATIC"));
        cfg.a4_state_hash          = parse_non_zero_char(get("LLAMA_A4_STATE_HASH"));
        cfg.spec_margin_dbg        = parse_non_zero_char(get("LLAMA_SPEC_MARGIN_DBG"));
        cfg.a4_force_pool_cycles   = parse_positive_cycle_list(get("LLAMA_A4_FORCE_POOL_CYCLE"));
        cfg.a4_force_reject_cycles = parse_positive_cycle_list(get("LLAMA_A4_FORCE_REJECT_CYCLE"));

        cfg.q4_rs_rows = parse_q4_rs_rows(get("LLAMA_Q4_RS_ROWS"));
        return cfg;
    }
};
