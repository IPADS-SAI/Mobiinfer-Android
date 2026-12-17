#pragma once

// Qwen4 rollback diagnostic switches (default off).
//
// These parsers are shared by the Android JNI property bridge, the server
// checkpoint decision and the host unit test.  They are pure: callers read the
// Android property (or getenv) and pass the raw string in, so the host test
// exercises exactly the same decision logic that the device uses.
//
//   debug.mobiinfer.q4_gdn_select  -> GGML_HEXAGON_GDN_SELECT
//       0 = CPU (unsupported by the current kernel), 1 = HVX, 2 = HMX -> HVX.
//       Unset/invalid keeps the ggml-hexagon library default (2).  The value
//       must be written to the environment before the HTP backend registers,
//       because ggml_hexagon_init() caches it once.
//
//   debug.mobiinfer.q4_force_ckpt  -> LLAMA_Q4_FORCE_CKPT
//       "1" forces the server to use the target checkpoint even when the
//       context advertises RS (bounded per-token ring) rollback.  Used to
//       separate snapshot/ring state from kernel/graph effects; default 0.
//
//   debug.mobiinfer.q4_spec_margin -> LLAMA_SPEC_MARGIN_DBG
//   debug.mobiinfer.q4_a4_hash     -> LLAMA_A4_STATE_HASH
//       Debug-only speculative-decoder instruments.  common/speculative.cpp
//       consumes each env var once (function-local static), so the JNI init
//       must export it before the first draft()/accept().  Only the exact
//       string "1" enables a switch; unset/empty/"0"/invalid leave the env
//       var unset, keeping the default path identical to the parent APK.
//
//   debug.mobiinfer.q4_rs_sync     -> LLAMA_Q4_RS_SYNC
//       "1" inserts one llama_synchronize(ctx_tgt) after every target decode
//       when the target context advertises n_rs_seq > 0.  RS=0/checkpoint
//       cycles already synchronize inside update_tgt()/load_tgt(); the RS ring
//       path does not.  This switch adds only the synchronization, never a
//       rollback decision or a snapshot byte.  Default 0.
//
//   debug.mobiinfer.q4_a4_force    -> LLAMA_Q4_A4_FORCE
//       Diagnostic request to expose whether the App can arm the A4 pool.
//       The current App path has no block_rows/pool_size source and Qwen4
//       selects DFlash (A4 is DSpark/qwen35moe-only), so the App logs the
//       exact refusal instead of changing the model shape.  Default 0.

#include "common-runtime-config.h"

#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace q4diag {

constexpr int kGdnSelectDefault = 2;

struct gdn_select_decision {
    int  effective; // 0, 1 or 2
    bool set_env;   // true: set the env var; false: leave it unset (library default)
    bool valid;     // property was present and parsed as 0/1/2
};

// Accepts "0"/"1"/"2" with optional surrounding whitespace.  Anything else
// (unset, empty, "3", "-1", "abc", "2x") falls back to the library default.
inline gdn_select_decision resolve_gdn_select(const char * value) {
    if (value == nullptr || *value == '\0') {
        return { kGdnSelectDefault, false, false };
    }

    char * end = nullptr;
    const long parsed = std::strtol(value, &end, 10);
    if (end == value) {
        return { kGdnSelectDefault, false, false };
    }
    while (*end != '\0' && std::isspace(static_cast<unsigned char>(*end))) {
        ++end;
    }
    if (*end != '\0' || parsed < 0 || parsed > 2) {
        return { kGdnSelectDefault, false, false };
    }
    return { static_cast<int>(parsed), true, true };
}

inline bool parse_force_ckpt(const char * value) {
    return value != nullptr && std::strcmp(value, "1") == 0;
}

// Strict default-off debug flag: only the exact string "1" enables it.  A
// malformed value is treated like "0" rather than passed through, so a typo
// cannot silently turn on an instrument that changes decode behaviour.
inline bool parse_debug_flag(const char * value) {
    return value != nullptr && std::strcmp(value, "1") == 0;
}

// Export the parsed flag to its native env var.  Returns true when enabled.
// The host unit test calls this exact function, and the Android bridge only
// contributes the property read, so the parse/apply decision cannot drift
// between host and device.
inline bool apply_debug_flag(const char * value, const char * name) {
    const bool on = parse_debug_flag(value);
#if defined(_WIN32)
    _putenv_s(name, on ? "1" : "");
#else
    if (on) {
        setenv(name, "1", 1);
    } else {
        unsetenv(name);
    }
#endif
    return on;
}

inline bool env_force_ckpt() {
    return parse_force_ckpt(common_runtime_config::raw_env("LLAMA_Q4_FORCE_CKPT"));
}

inline bool env_rs_sync() {
    return parse_debug_flag(common_runtime_config::raw_env("LLAMA_Q4_RS_SYNC"));
}

inline bool env_a4_force() {
    return parse_debug_flag(common_runtime_config::raw_env("LLAMA_Q4_A4_FORCE"));
}

// The explicit synchronization is only meaningful for a bounded RS ring.  For
// n_rs_seq == 0 the checkpoint path already calls ctx->synchronize() through
// update_tgt()/load_tgt(), and the default path must stay byte-for-byte
// unchanged.  Kept as a pure predicate so the host test exercises the exact
// server decision.
inline bool should_sync_rs(uint32_t n_rs_seq, bool enabled) {
    return enabled && n_rs_seq > 0;
}

inline const char * gdn_select_mode(int value) {
    switch (value) {
        case 0:  return "cpu";
        case 1:  return "hvx";
        case 2:  return "hmx";
        default: return "invalid";
    }
}

} // namespace q4diag
