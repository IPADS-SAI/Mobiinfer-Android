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
#include <sstream>
#include <string>

// Consolidated per-instance runtime configuration for MobiInfer server modules:
//   - tools/server/server-context.cpp (slot/speculative/auto-window/profiling/debug knobs)
//   - tools/server/server-thermal-guard.h (long-prefill thermal pacing guard)
//   - tools/server/q4-rs-probe.cpp (on-device Qwen4 RS rollback verification probe)
//
// Design invariants:
//   - Parsed fresh per load_model() / probe invocation (zero process-wide static cache),
//     so unit tests and multi-load sessions that change env vars remain 100% isolated.
//   - Injectable from_lookup(lookup_fn) enables hermetic testing without mutating process env.
//   - Preserves exact defaults, parsing semantics, and clamping bounds of every migrated knob.
//   - Emits a concise deterministic [server-cfg] summary line only when non-default overrides
//     are active.
struct server_runtime_config {
    using env_lookup_fn = std::function<const char *(const char *)>;

    // Defaults (matching prior scattered read sites 1:1)
    static constexpr int32_t  k_default_auto_low_mb           = 2000;
    static constexpr int32_t  k_default_auto_high_mb          = 3500;
    static constexpr int32_t  k_default_auto_need_mb          = 5400;
    static constexpr int32_t  k_default_auto_cooldown_ms      = 5000;
    static constexpr int32_t  k_default_auto_check_ms         = 500;
    static constexpr uint32_t k_default_draft_max_ctx         = 32768u;
    static constexpr int32_t  k_default_thermal_min_tokens    = 8192;
    static constexpr int64_t  k_default_thermal_poll_ms       = 2000;
#ifdef __ANDROID__
    static constexpr bool     k_default_thermal_guard_enabled = true;
#else
    static constexpr bool     k_default_thermal_guard_enabled = false;
#endif

    // ── server-context.cpp: diagnostics & tracing ────────────────────────────
    int32_t  trace                  = 0;     // LLAMA_TRACE
    int32_t  slots_debug            = 0;     // LLAMA_SERVER_SLOTS_DEBUG
    bool     spec_probe             = false; // LLAMA_SPEC_PROBE
    bool     profile_target         = false; // LLAMA_PROFILE_TARGET
    bool     q4_greedy_argmax       = false; // LLAMA_Q4_GREEDY_ARGMAX (exact "1" only)
    bool     q4_rs_rows_probe       = false; // LLAMA_Q4_RS_ROWS
    bool     q4_rs_replacement_step = false; // LLAMA_Q4_RS_REPLACEMENT_STEP

    // ── server-context.cpp: speculative / prefill / multimodal controls ──────
    uint32_t draft_max_ctx              = k_default_draft_max_ctx; // LLAMA_DRAFT_MAX_CTX
    bool     media_embd_batch           = false; // MB_MEDIA_EMBD_BATCH
    bool     mmproj_unload_after_encode = false; // MOBI_MMPROJ_UNLOAD_AFTER_ENCODE
    int32_t  moe_prefill_warm_rows  = 0;     // LLAMA_MOE_PREFILL_WARM_ROWS ([0, 1024])
    int32_t  decode_checkpoint_step = 0;     // LLAMA_SERVER_DECODE_CHECKPOINT_STEP (0 or [8, 256])
    float    moe_shrunk_draft_pmin  = 0.0f;  // LLAMA_MOE_SHRUNK_DRAFT_PMIN (0=unset, else (0, 1])
    int32_t  moe_shrunk_draft_nmax  = 0;     // LLAMA_MOE_SHRUNK_DRAFT_NMAX (0=unset, else >0)
    bool     dflash_swa_skip        = true;  // LLAMA_DFLASH_SWA_SKIP

    // ── server-context.cpp: MoE auto-window pressure loop ────────────────────
    bool     moe_auto_window        = false; // LLAMA_MOE_AUTO_WINDOW
    bool     moe_dynamic_window     = false; // LLAMA_MOE_DYNAMIC_WINDOW
    int32_t  moe_auto_low_mb        = k_default_auto_low_mb;      // LLAMA_MOE_AUTO_LOW_MB
    int32_t  moe_auto_high_mb       = k_default_auto_high_mb;     // LLAMA_MOE_AUTO_HIGH_MB
    int32_t  moe_auto_need_mb       = k_default_auto_need_mb;     // LLAMA_MOE_AUTO_NEED_MB
    int32_t  moe_auto_cooldown_ms   = k_default_auto_cooldown_ms; // LLAMA_MOE_AUTO_COOLDOWN_MS (>= 100)
    int32_t  moe_auto_check_ms      = k_default_auto_check_ms;    // LLAMA_MOE_AUTO_CHECK_MS (>= 50)
    int32_t  moe_auto_target        = 0;                          // LLAMA_MOE_AUTO_TARGET

    // ── server-thermal-guard.h: long-prefill thermal pacing ──────────────────
    bool     thermal_guard_enabled    = k_default_thermal_guard_enabled; // LLAMA_THERMAL_GUARD
    int32_t  thermal_guard_min_tokens = k_default_thermal_min_tokens;    // LLAMA_THERMAL_GUARD_MIN_TOKENS
    int64_t  thermal_guard_poll_ms    = k_default_thermal_poll_ms;       // LLAMA_THERMAL_GUARD_POLL_MS

    // ── q4-rs-probe.cpp: Qwen4 RS rollback verification probe ────────────────
    bool        q4_probe           = false; // LLAMA_Q4_PROBE
    std::string q4_probe_cases;             // LLAMA_Q4_PROBE_CASES
    std::string q4_probe_refs;              // LLAMA_Q4_PROBE_REFS
    int32_t     q4_probe_max_cases = 0;     // LLAMA_Q4_PROBE_MAX_CASES (0 = unlimited)
    bool        q4_probe_repeat    = true;  // LLAMA_Q4_PROBE_REPEAT
    std::string q4_apk_sha256;              // LLAMA_Q4_APK_SHA256
    std::string q4_model_sha256;            // LLAMA_Q4_MODEL_SHA256

    std::string q4_apk_sha256_or_na() const {
        return q4_apk_sha256.empty() ? std::string("n/a") : q4_apk_sha256;
    }

    std::string q4_model_sha256_or_na() const {
        return q4_model_sha256.empty() ? std::string("n/a") : q4_model_sha256;
    }

    static server_runtime_config from_env() {
        return from_lookup(default_lookup);
    }

    static server_runtime_config from_lookup(const env_lookup_fn & lookup) {
        server_runtime_config cfg;
        auto get = [&](const char * name) -> const char * {
            return lookup ? lookup(name) : nullptr;
        };

        // Diagnostics & tracing
        cfg.trace                  = parse_int32_exact(get("LLAMA_TRACE"), 0);
        cfg.slots_debug            = parse_int32_exact(get("LLAMA_SERVER_SLOTS_DEBUG"), 0);
        cfg.spec_probe             = parse_nonzero_flag(get("LLAMA_SPEC_PROBE"), false);
        cfg.profile_target         = parse_exact_one(get("LLAMA_PROFILE_TARGET"));
        cfg.q4_greedy_argmax       = parse_exact_one(get("LLAMA_Q4_GREEDY_ARGMAX"));
        cfg.q4_rs_rows_probe       = parse_leading_one(get("LLAMA_Q4_RS_ROWS"));
        cfg.q4_rs_replacement_step = parse_leading_one(get("LLAMA_Q4_RS_REPLACEMENT_STEP"));

        // Speculative / prefill / multimodal controls
        if (const int64_t v = parse_int64_exact(get("LLAMA_DRAFT_MAX_CTX"), 0); v > 0) {
            cfg.draft_max_ctx = static_cast<uint32_t>(
                std::min<int64_t>(v, std::numeric_limits<int32_t>::max()));
        }
        cfg.media_embd_batch = parse_nonzero_flag(get("MB_MEDIA_EMBD_BATCH"), false);
        cfg.mmproj_unload_after_encode = parse_nonzero_flag(get("MOBI_MMPROJ_UNLOAD_AFTER_ENCODE"), false);
        {
            const int32_t warm = parse_int32_exact(get("LLAMA_MOE_PREFILL_WARM_ROWS"), 0);
            cfg.moe_prefill_warm_rows = std::clamp<int32_t>(warm, 0, 1024);
        }
        {
            const int32_t step = parse_int32_exact(get("LLAMA_SERVER_DECODE_CHECKPOINT_STEP"), 0);
            cfg.decode_checkpoint_step = step > 0 ? std::clamp<int32_t>(step, 8, 256) : 0;
        }
        if (const char * v = get("LLAMA_MOE_SHRUNK_DRAFT_PMIN"); v && *v) {
            float pm = 0.0f;
            if (try_parse_float_exact(v, pm) && std::isfinite(pm) && pm > 0.0f && pm <= 1.0f) {
                cfg.moe_shrunk_draft_pmin = pm;
            }
        }
        if (const int32_t nm = parse_int32_exact(get("LLAMA_MOE_SHRUNK_DRAFT_NMAX"), 0); nm > 0) {
            cfg.moe_shrunk_draft_nmax = nm;
        }
        cfg.dflash_swa_skip = parse_nonzero_flag(get("LLAMA_DFLASH_SWA_SKIP"), true);

        // MoE auto-window pressure loop
        cfg.moe_auto_window    = parse_nonzero_flag(get("LLAMA_MOE_AUTO_WINDOW"), false);
        cfg.moe_dynamic_window = parse_nonzero_flag(get("LLAMA_MOE_DYNAMIC_WINDOW"), false);
        cfg.moe_auto_low_mb    = parse_int32_exact(get("LLAMA_MOE_AUTO_LOW_MB"), k_default_auto_low_mb);
        cfg.moe_auto_high_mb   = parse_int32_exact(get("LLAMA_MOE_AUTO_HIGH_MB"), k_default_auto_high_mb);
        cfg.moe_auto_need_mb   = parse_int32_exact(get("LLAMA_MOE_AUTO_NEED_MB"), k_default_auto_need_mb);
        cfg.moe_auto_cooldown_ms = std::max<int32_t>(
            100, parse_int32_exact(get("LLAMA_MOE_AUTO_COOLDOWN_MS"), k_default_auto_cooldown_ms));
        cfg.moe_auto_check_ms = std::max<int32_t>(
            50, parse_int32_exact(get("LLAMA_MOE_AUTO_CHECK_MS"), k_default_auto_check_ms));
        cfg.moe_auto_target = parse_int32_exact(get("LLAMA_MOE_AUTO_TARGET"), 0);

        // Thermal pacing guard
        cfg.thermal_guard_enabled = parse_thermal_bool(
            get("LLAMA_THERMAL_GUARD"), k_default_thermal_guard_enabled);
        if (const char * v = get("LLAMA_THERMAL_GUARD_MIN_TOKENS"); v && *v) {
            int64_t parsed = 0;
            if (try_parse_int64_clamped(v, parsed) && parsed >= 0) {
                cfg.thermal_guard_min_tokens = static_cast<int32_t>(
                    std::min<int64_t>(parsed, static_cast<int64_t>(1LL << 30)));
            }
        }
        if (const char * v = get("LLAMA_THERMAL_GUARD_POLL_MS"); v && *v) {
            int64_t parsed = 0;
            if (try_parse_int64_clamped(v, parsed) && parsed >= 0) {
                cfg.thermal_guard_poll_ms = std::min<int64_t>(parsed, 60000LL);
            }
        }

        // Q4 RS probe
        cfg.q4_probe = parse_nonzero_flag(get("LLAMA_Q4_PROBE"), false);
        if (const char * v = get("LLAMA_Q4_PROBE_CASES"); v && *v) {
            cfg.q4_probe_cases = v;
        }
        if (const char * v = get("LLAMA_Q4_PROBE_REFS"); v && *v) {
            cfg.q4_probe_refs = v;
        }
        if (const int32_t n = parse_int32_exact(get("LLAMA_Q4_PROBE_MAX_CASES"), 0); n > 0) {
            cfg.q4_probe_max_cases = n;
        }
        cfg.q4_probe_repeat = parse_nonzero_flag(get("LLAMA_Q4_PROBE_REPEAT"), true);
        if (const char * v = get("LLAMA_Q4_APK_SHA256"); v && *v) {
            cfg.q4_apk_sha256 = v;
        }
        if (const char * v = get("LLAMA_Q4_MODEL_SHA256"); v && *v) {
            cfg.q4_model_sha256 = v;
        }

        return cfg;
    }

    // Concise deterministic one-line summary of active non-default overrides.
    // Returns empty string when all settings match defaults.
    std::string format_summary() const {
        std::string out;
        auto append = [&](const std::string & kv) {
            if (!out.empty()) {
                out += ", ";
            }
            out += kv;
        };

        if (trace != 0) {
            append("trace=" + std::to_string(trace));
        }
        if (slots_debug != 0) {
            append("slots_debug=" + std::to_string(slots_debug));
        }
        if (spec_probe) {
            append("spec_probe=1");
        }
        if (profile_target) {
            append("profile_target=1");
        }
        if (q4_greedy_argmax) {
            append("q4_greedy_argmax=1");
        }
        if (q4_rs_rows_probe) {
            append("q4_rs_rows=1");
        }
        if (q4_rs_replacement_step) {
            append("q4_rs_replacement_step=1");
        }
        if (draft_max_ctx != k_default_draft_max_ctx) {
            append("draft_max_ctx=" + std::to_string(draft_max_ctx));
        }
        if (media_embd_batch) {
            append("media_embd_batch=1");
        }
        if (mmproj_unload_after_encode) {
            append("mmproj_unload_after_encode=1");
        }
        if (moe_prefill_warm_rows != 0) {
            append("moe_prefill_warm_rows=" + std::to_string(moe_prefill_warm_rows));
        }
        if (decode_checkpoint_step != 0) {
            append("decode_checkpoint_step=" + std::to_string(decode_checkpoint_step));
        }
        if (moe_shrunk_draft_pmin > 0.0f) {
            std::ostringstream oss;
            oss << "moe_shrunk_draft_pmin=" << moe_shrunk_draft_pmin;
            append(oss.str());
        }
        if (moe_shrunk_draft_nmax > 0) {
            append("moe_shrunk_draft_nmax=" + std::to_string(moe_shrunk_draft_nmax));
        }
        if (!dflash_swa_skip) {
            append("dflash_swa_skip=0");
        }
        if (moe_auto_window) {
            append("moe_auto_window=1");
            if (moe_dynamic_window) {
                append("moe_dynamic_window=1");
            }
        }
        if (moe_auto_low_mb != k_default_auto_low_mb) {
            append("moe_auto_low_mb=" + std::to_string(moe_auto_low_mb));
        }
        if (moe_auto_high_mb != k_default_auto_high_mb) {
            append("moe_auto_high_mb=" + std::to_string(moe_auto_high_mb));
        }
        if (moe_auto_need_mb != k_default_auto_need_mb) {
            append("moe_auto_need_mb=" + std::to_string(moe_auto_need_mb));
        }
        if (moe_auto_cooldown_ms != k_default_auto_cooldown_ms) {
            append("moe_auto_cooldown_ms=" + std::to_string(moe_auto_cooldown_ms));
        }
        if (moe_auto_check_ms != k_default_auto_check_ms) {
            append("moe_auto_check_ms=" + std::to_string(moe_auto_check_ms));
        }
        if (moe_auto_target != 0) {
            append("moe_auto_target=" + std::to_string(moe_auto_target));
        }
        if (thermal_guard_enabled != k_default_thermal_guard_enabled) {
            append(std::string("thermal_guard=") + (thermal_guard_enabled ? "1" : "0"));
        }
        if (thermal_guard_min_tokens != k_default_thermal_min_tokens) {
            append("thermal_min_tokens=" + std::to_string(thermal_guard_min_tokens));
        }
        if (thermal_guard_poll_ms != k_default_thermal_poll_ms) {
            append("thermal_poll_ms=" + std::to_string(thermal_guard_poll_ms));
        }
        if (q4_probe) {
            append("q4_probe=1");
            if (!q4_probe_cases.empty()) {
                append("q4_probe_cases=" + q4_probe_cases);
            }
            if (!q4_probe_refs.empty()) {
                append("q4_probe_refs=" + q4_probe_refs);
            }
            if (q4_probe_max_cases > 0) {
                append("q4_probe_max_cases=" + std::to_string(q4_probe_max_cases));
            }
            if (!q4_probe_repeat) {
                append("q4_probe_repeat=0");
            }
        }
        return out;
    }

private:
    static const char * default_lookup(const char * name) {
        return std::getenv(name);
    }

    static std::string trim_ascii(const char * val) {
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

    static std::string to_lower_ascii(std::string s) {
        for (char & c : s) {
            if (c >= 'A' && c <= 'Z') {
                c = static_cast<char>(c - 'A' + 'a');
            }
        }
        return s;
    }

    // Matches historical non-empty && != "0" flag semantics (plus standard false/off/no).
    static bool parse_nonzero_flag(const char * val, bool default_val) {
        const std::string s = to_lower_ascii(trim_ascii(val));
        if (s.empty()) {
            return default_val;
        }
        if (s == "0" || s == "false" || s == "off" || s == "no") {
            return false;
        }
        return true;
    }

    // Matches historical exact "1" check (e.g. LLAMA_PROFILE_TARGET).
    static bool parse_exact_one(const char * val) {
        return val != nullptr && std::strcmp(val, "1") == 0;
    }

    // Matches historical *val == '1' check (e.g. LLAMA_Q4_RS_ROWS / LLAMA_Q4_RS_REPLACEMENT_STEP).
    static bool parse_leading_one(const char * val) {
        return val != nullptr && val[0] == '1';
    }

    // Matches server-thermal-guard.h exact tri-state bool semantics (invalid keeps default).
    static bool parse_thermal_bool(const char * val, bool default_val) {
        const std::string s = to_lower_ascii(trim_ascii(val));
        if (s.empty()) {
            return default_val;
        }
        if (s == "0" || s == "false" || s == "off") {
            return false;
        }
        if (s == "1" || s == "true" || s == "on") {
            return true;
        }
        return default_val;
    }

    static bool try_parse_int64_clamped(const char * val, int64_t & out) {
        const std::string s = trim_ascii(val);
        if (s.empty()) {
            return false;
        }
        errno = 0;
        char * end = nullptr;
        const long long parsed = std::strtoll(s.c_str(), &end, 10);
        if (end == s.c_str() || *end != '\0') {
            return false;
        }
        if (errno == ERANGE) {
            out = (parsed == LLONG_MAX)
                ? std::numeric_limits<int64_t>::max()
                : std::numeric_limits<int64_t>::min();
            return true;
        }
        out = static_cast<int64_t>(parsed);
        return true;
    }

    static int64_t parse_int64_exact(const char * val, int64_t default_val) {
        int64_t parsed = 0;
        return try_parse_int64_clamped(val, parsed) ? parsed : default_val;
    }

    static int32_t parse_int32_exact(const char * val, int32_t default_val) {
        int64_t parsed = 0;
        if (!try_parse_int64_clamped(val, parsed)) {
            return default_val;
        }
        const int64_t clamped = std::clamp<int64_t>(
            parsed,
            static_cast<int64_t>(std::numeric_limits<int32_t>::min()),
            static_cast<int64_t>(std::numeric_limits<int32_t>::max()));
        return static_cast<int32_t>(clamped);
    }

    static bool try_parse_float_exact(const char * val, float & out) {
        const std::string s = trim_ascii(val);
        if (s.empty()) {
            return false;
        }
        errno = 0;
        char * end = nullptr;
        const float parsed = std::strtof(s.c_str(), &end);
        if (end == s.c_str() || *end != '\0' || errno == ERANGE) {
            return false;
        }
        out = parsed;
        return true;
    }
};
