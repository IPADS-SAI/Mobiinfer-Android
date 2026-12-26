#pragma once

// Single-point environment variable configuration for model, graph, DFlash,
// Qwen4/QSA, hybrid-index, and Delta-Net runtime knobs.
//
// Design goals:
//   1. Single authoritative raw std::getenv() lookup point for MobiInfer model
//      and graph env vars (zero scattered getenv() calls across layer loops).
//   2. Per-instance snapshot via llama_model_config::from_env() — NO process-wide
//      static caching, so unit tests and multi-model reloads in a single process
//      always observe the active environment cleanly.
//   3. Injectable from_lookup() for hermetic host unit testing without touching
//      process environment state.
//   4. Concise deterministic [model-cfg] summary (empty when all fields are at
//      their defaults, so default runs emit zero extra log noise).

#include "ggml-backend.h"
#include "llama-context-config.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>

struct llama_model_config {
    using lookup_fn = std::function<const char *(const char *)>;

    // ── DFlash / DSpark / A4 ─────────────────────────────────────────────────
    bool    dflash_sel_cpu          = false; // LLAMA_Q4_DFLASH_SEL_CPU (parse_bool, default false)
    int     dflash_sync_scope       = 0;     // LLAMA_Q4_DFLASH_SYNC_SCOPE ('1'..'7', else 0; 7 = whole-graph un-fenced)
    bool    dflash_slice_opt        = true;  // LLAMA_Q4_DFLASH_SLICE_OPT (false iff exact "0")
    bool    a4_fake_gather          = false; // LLAMA_A4_FAKEGATHER (non-empty and != '0')
    bool    dflash_swa_present      = false; // true when LLAMA_DFLASH_SWA is set & non-empty
    int32_t dflash_swa              = -1;    // LLAMA_DFLASH_SWA (-1 = unset/invalid; >0 = override SWA window)
    bool    dflash_swa_sink_present = false; // true when LLAMA_DFLASH_SWA_SINK is set & non-empty
    int32_t dflash_swa_sink         = -1;    // LLAMA_DFLASH_SWA_SINK (-1 = unset/invalid; >=0 = override SWA sink)

    // ── Qwen4 / Hyper-Connections / PLE / QSA ────────────────────────────────
    bool q4_hc_fused          = true;  // LLAMA_Q4_HC_FUSED (false iff exact "0")
    bool q4_hc_fused_explicit = false; // true when LLAMA_Q4_HC_FUSED is explicitly set
    int  q4_hc_group_norm     = 2;     // LLAMA_Q4_HC_GROUP_NORM (explicit "1"->1, "2"->2, other->0; unset->q4_hc_fused?2:0)
    int  qwen4_ple_hoist    = 1;     // LLAMA_QWEN4_PLE_HOIST (0=off, 1=auto <=256 rows, 2=always)
    bool qwen4_ple_prefetch = true;  // LLAMA_QWEN4_PLE_PREFETCH (false iff starts with '0')
    bool qsa_block_topk     = true;  // LLAMA_QSA_BLOCK_TOPK (false iff starts with '0')
    bool qsa_blk_cache      = true;  // LLAMA_QSA_BLK_CACHE (false iff exact "0")
    bool qsa_blk_cache_f32  = false; // LLAMA_QSA_BLK_CACHE_TYPE ("f32"/"F32" -> F32, else F16)

    // ── Delta-Net / GDN Speculative Verify ───────────────────────────────────
    int  q4_fused_rs_verify = 0;     // LLAMA_Q4_FUSED_RS_VERIFY (trimmed "1"->1, "2"->2, else 0)

    // ── Model & Graph Diagnostics ────────────────────────────────────────────
    bool mb_token_embd_debug = false; // MB_TOKEN_EMBD_DEBUG (present, even if empty)
    bool mb_dump_inp_embd    = false; // MB_DUMP_INP_EMBD (parse_bool, default false)

    // ── Derived helpers ──────────────────────────────────────────────────────
    bool dflash_tag_enc() const {
        return dflash_sync_scope == 2 || (dflash_sync_scope >= 4 && dflash_sync_scope <= 6);
    }

    bool dflash_tag_nf() const {
        return dflash_sync_scope >= 3 && dflash_sync_scope <= 6;
    }

    bool dflash_tag_selector() const {
        return dflash_sync_scope >= 1 && dflash_sync_scope <= 6;
    }

    bool should_hoist_ple(int64_t ple_rows_total) const {
        return (qwen4_ple_hoist == 2) || (qwen4_ple_hoist == 1 && ple_rows_total <= 256);
    }

    // GGML_OP_DSV4_HC_PRE / GGML_OP_DSV4_HC_POST are implemented only on CPU and Hexagon HTP.
    // Note: ggml-hexagon reports GGML_BACKEND_DEVICE_TYPE_GPU with device name "HTP*".
    static bool device_supports_q4_hc_fused(enum ggml_backend_dev_type dev_type, const char * dev_name) {
        if (dev_type == GGML_BACKEND_DEVICE_TYPE_CPU) {
            return true;
        }
        return (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_ACCEL) &&
               dev_name != nullptr && std::strncmp(dev_name, "HTP", 3) == 0;
    }

    bool should_use_q4_hc_fused(enum ggml_backend_dev_type dev_type, const char * dev_name) const {
        if (!q4_hc_fused) {
            return false;
        }
        if (q4_hc_fused_explicit) {
            return true;
        }
        return device_supports_q4_hc_fused(dev_type, dev_name);
    }

    // ── Single-variable zero-overhead helpers (no std::function, 1 getenv) ───
    static bool parse_dflash_sel_cpu(const char * v) {
        return llama_ctx_env::parse_bool(v, false);
    }

    static bool parse_qsa_block_topk(const char * v) {
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }

    static int parse_q4_fused_rs_verify(const char * v) {
        const std::string s = llama_ctx_env::trim_ascii(v);
        if (s == "1") {
            return 1;
        }
        if (s == "2") {
            return 2;
        }
        return 0;
    }

    static bool dflash_sel_cpu_from_env() {
        return parse_dflash_sel_cpu(default_lookup("LLAMA_Q4_DFLASH_SEL_CPU"));
    }

    static bool qsa_block_topk_from_env() {
        return parse_qsa_block_topk(default_lookup("LLAMA_QSA_BLOCK_TOPK"));
    }

    static int q4_fused_rs_verify_from_env() {
        return parse_q4_fused_rs_verify(default_lookup("LLAMA_Q4_FUSED_RS_VERIFY"));
    }

    static bool mb_token_embd_debug_from_env() {
        return from_env().mb_token_embd_debug;
    }

    static bool mb_dump_inp_embd_from_env() {
        return from_env().mb_dump_inp_embd;
    }

    // ── Loaders ──────────────────────────────────────────────────────────────
    static llama_model_config from_env() {
        return from_lookup_impl(default_lookup);
    }

    static llama_model_config from_lookup(const lookup_fn & lookup) {
        if (!lookup) {
            return from_lookup_impl([](const char *) -> const char * { return nullptr; });
        }
        return from_lookup_impl(lookup);
    }

private:
    template <typename Lookup>
    static llama_model_config from_lookup_impl(const Lookup & lookup) {
        llama_model_config cfg;
        auto get = [&](const char * name) -> const char * {
            return lookup(name);
        };

        // DFlash / DSpark / A4
        cfg.dflash_sel_cpu = parse_dflash_sel_cpu(get("LLAMA_Q4_DFLASH_SEL_CPU"));
        if (const char * v = get("LLAMA_Q4_DFLASH_SYNC_SCOPE")) {
            if (v[0] >= '1' && v[0] <= '7' && v[1] == '\0') {
                cfg.dflash_sync_scope = v[0] - '0';
            }
        }
        if (const char * v = get("LLAMA_Q4_DFLASH_SLICE_OPT")) {
            cfg.dflash_slice_opt = !(v[0] == '0' && v[1] == '\0');
        }
        if (const char * v = get("LLAMA_A4_FAKEGATHER")) {
            cfg.a4_fake_gather = (*v != '\0' && *v != '0');
        }
        if (const char * v = get("LLAMA_DFLASH_SWA"); v && !llama_ctx_env::trim_ascii(v).empty()) {
            cfg.dflash_swa_present = true;
            int64_t parsed = 0;
            if (llama_ctx_env::try_parse_int64_exact(v, parsed) && parsed > 0 && parsed <= INT32_MAX) {
                cfg.dflash_swa = (int32_t) parsed;
            }
        }
        if (const char * v = get("LLAMA_DFLASH_SWA_SINK"); v && !llama_ctx_env::trim_ascii(v).empty()) {
            cfg.dflash_swa_sink_present = true;
            int64_t parsed = 0;
            if (llama_ctx_env::try_parse_int64_exact(v, parsed) && parsed >= 0 && parsed <= INT32_MAX) {
                cfg.dflash_swa_sink = (int32_t) parsed;
            }
        }

        // Qwen4 / Hyper-Connections / PLE / QSA
        if (const char * v = get("LLAMA_Q4_HC_FUSED"); v && *v) {
            cfg.q4_hc_fused_explicit = true;
            cfg.q4_hc_fused = (std::strcmp(v, "0") != 0);
        }
        if (const char * v = get("LLAMA_Q4_HC_GROUP_NORM")) {
            if (std::strcmp(v, "1") == 0) {
                cfg.q4_hc_group_norm = 1;
            } else if (std::strcmp(v, "2") == 0) {
                cfg.q4_hc_group_norm = 2;
            } else {
                cfg.q4_hc_group_norm = 0;
            }
        } else {
            cfg.q4_hc_group_norm = cfg.q4_hc_fused ? 2 : 0;
        }
        if (const char * v = get("LLAMA_QWEN4_PLE_HOIST"); v && *v) {
            if (v[0] == '0') {
                cfg.qwen4_ple_hoist = 0;
            } else if (v[0] == '2') {
                cfg.qwen4_ple_hoist = 2;
            } else {
                cfg.qwen4_ple_hoist = 1;
            }
        }
        if (const char * v = get("LLAMA_QWEN4_PLE_PREFETCH")) {
            cfg.qwen4_ple_prefetch = (*v != '0');
        }
        cfg.qsa_block_topk = parse_qsa_block_topk(get("LLAMA_QSA_BLOCK_TOPK"));
        if (const char * v = get("LLAMA_QSA_BLK_CACHE")) {
            cfg.qsa_blk_cache = (std::strcmp(v, "0") != 0);
        }
        if (const char * v = get("LLAMA_QSA_BLK_CACHE_TYPE"); v && *v) {
            cfg.qsa_blk_cache_f32 = (std::strcmp(v, "f32") == 0 || std::strcmp(v, "F32") == 0);
        }

        // Delta-Net / GDN Speculative Verify
        cfg.q4_fused_rs_verify = parse_q4_fused_rs_verify(get("LLAMA_Q4_FUSED_RS_VERIFY"));

        // Model & Graph Diagnostics
        cfg.mb_token_embd_debug = (get("MB_TOKEN_EMBD_DEBUG") != nullptr);
        cfg.mb_dump_inp_embd    = llama_ctx_env::parse_bool(get("MB_DUMP_INP_EMBD"), false);

        return cfg;
    }

public:

    // Concise deterministic summary of non-default overrides (empty at defaults).
    std::string format_summary() const {
        std::string out;
        auto append = [&](const std::string & kv) {
            if (!out.empty()) {
                out += ", ";
            }
            out += kv;
        };

        if (dflash_sel_cpu) {
            append("dflash_sel_cpu=1");
        }
        if (dflash_sync_scope != 0) {
            append("dflash_sync_scope=" + std::to_string(dflash_sync_scope));
        }
        if (!dflash_slice_opt) {
            append("dflash_slice_opt=0");
        }
        if (a4_fake_gather) {
            append("a4_fake_gather=1");
        }
        if (dflash_swa >= 0) {
            append("dflash_swa=" + std::to_string(dflash_swa));
        }
        if (dflash_swa_sink >= 0) {
            append("dflash_swa_sink=" + std::to_string(dflash_swa_sink));
        }
        if (!q4_hc_fused) {
            append("q4_hc_fused=0");
        } else if (q4_hc_fused_explicit) {
            append("q4_hc_fused=1");
        }
        if (q4_hc_group_norm != (q4_hc_fused ? 2 : 0)) {
            append("q4_hc_group_norm=" + std::to_string(q4_hc_group_norm));
        }
        if (qwen4_ple_hoist != 1) {
            append("qwen4_ple_hoist=" + std::to_string(qwen4_ple_hoist));
        }
        if (!qwen4_ple_prefetch) {
            append("qwen4_ple_prefetch=0");
        }
        if (!qsa_block_topk) {
            append("qsa_block_topk=0");
        }
        if (!qsa_blk_cache) {
            append("qsa_blk_cache=0");
        }
        if (qsa_blk_cache_f32) {
            append("qsa_blk_cache_type=f32");
        }
        if (q4_fused_rs_verify != 0) {
            append("q4_fused_rs_verify=" + std::to_string(q4_fused_rs_verify));
        }
        if (mb_token_embd_debug) {
            append("mb_token_embd_debug=1");
        }
        if (mb_dump_inp_embd) {
            append("mb_dump_inp_embd=1");
        }
        return out;
    }

private:
    static const char * default_lookup(const char * name) {
        return (name && *name) ? std::getenv(name) : nullptr;
    }
};
