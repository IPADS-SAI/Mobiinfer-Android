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

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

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

    // ── Single raw lookup point for MobiInfer model/graph/DSpine env vars ───
    static const char * raw_env(const char * name) {
        return (name && *name) ? std::getenv(name) : nullptr;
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
        return parse_dflash_sel_cpu(raw_env("LLAMA_Q4_DFLASH_SEL_CPU"));
    }

    static bool qsa_block_topk_from_env() {
        return parse_qsa_block_topk(raw_env("LLAMA_QSA_BLOCK_TOPK"));
    }

    static int q4_fused_rs_verify_from_env() {
        return parse_q4_fused_rs_verify(raw_env("LLAMA_Q4_FUSED_RS_VERIFY"));
    }

    static bool mb_token_embd_debug_from_env() {
        return from_env().mb_token_embd_debug;
    }

    static bool mb_dump_inp_embd_from_env() {
        return from_env().mb_dump_inp_embd;
    }

    // ── Loaders ──────────────────────────────────────────────────────────────
    static llama_model_config from_env() {
        return from_lookup_impl(raw_env);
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
};

// Typed per-draft-context environment configuration for DSpine2 (`src/models/dspine.cpp`).
// Routes all LLAMA_DSPINE_* lookups through `llama_model_config::raw_env` so `dspine.cpp`
// contains zero bare `std::getenv()` calls while preserving 100% of existing env names,
// defaults, and live-toggle semantics.
struct llama_dspine_env_config {
    using lookup_fn = llama_model_config::lookup_fn;

    bool      loaded           = false;
    int32_t   tail_steps_ovr   = -1;              // LLAMA_DSPINE_TAIL_STEPS (< 0 = unset)
    int32_t   topk_cand_ovr    = 0;               // LLAMA_DSPINE_TOPK_CAND (<= 0 = unset)
    bool      no_bridge_ovr    = false;           // LLAMA_DSPINE_NO_BRIDGE
    bool      no_selector_ovr  = false;           // LLAMA_DSPINE_NO_SELECTOR
    bool      no_minitail_ovr  = false;           // LLAMA_DSPINE_NO_MINITAIL
    int32_t   mt_threads_ovr   = 0;               // LLAMA_DSPINE_MT_THREADS (<= 0 = auto)
    bool      mt_lm_cache      = true;            // LLAMA_DSPINE_MT_LM_CACHE (0 = disable host lm_head row cache)
    int32_t   sel_topk_ovr     = 0;               // LLAMA_DSPINE_SEL_TOPK (<= 0 = unset)
    int32_t   qsa_fa_ovr       = -1;              // LLAMA_DSPINE_QSA_FA (< 0 = unset)
    bool      qsa_bucket       = true;            // LLAMA_DSPINE_QSA_BUCKET
    bool      core_cache_off   = false;           // LLAMA_DSPINE_CORE_TYPE=off|0
    ggml_type core_type_ovr    = GGML_TYPE_COUNT; // LLAMA_DSPINE_CORE_TYPE=f16|q8_0|q4_0
    bool      emb_on_dev       = true;            // LLAMA_DSPINE_EMB_ON_DEV
    bool      profile_sel      = false;           // LLAMA_DSPINE_PROFILE_SEL
    int32_t   k_sel_ovr        = 0;               // LLAMA_DSPINE_K_SEL (<= 0 = model default)
    int32_t   fallback_mode    = 0;               // LLAMA_DSPINE_FALLBACK_MODE (0=sink+local, 1=sink+stride+local, 2=block-mean ref layer, 3=block-mean per-layer, 4=quest min-max ref layer, 5=quest min-max per-layer)
    int32_t   fallback_wloc    = 0;               // LLAMA_DSPINE_FALLBACK_WLOC (<= 0 = default: half-k_sel without hybrid-idx, else model w_loc)

    // Default local-window size when explicit sparse QSA indices are absent:
    // - Explicit LLAMA_DSPINE_FALLBACK_WLOC (> 0) always wins.
    // - Targets with llama_memory_hybrid_idx (Qwen4Exp) preserve model.hparams.dspine_w_loc.
    // - Targets without llama_memory_hybrid_idx (e.g. Qwen3.5MoE hybrid attention + GDN)
    //   default to balanced sink+local (1024 sink + 1024 local at k_sel=2048).
    static int32_t resolve_fallback_w_loc(
            int32_t k_sel,
            int32_t model_w_loc,
            int32_t env_fallback_wloc,
            bool    has_hybrid_idx) {
        if (k_sel <= 0) {
            return 0;
        }
        int32_t w_loc_raw = 0;
        if (env_fallback_wloc > 0) {
            w_loc_raw = env_fallback_wloc;
        } else if (has_hybrid_idx) {
            w_loc_raw = model_w_loc;
        } else {
            w_loc_raw = (k_sel + 1) / 2;
        }
        return std::min<int32_t>(std::max<int32_t>(0, w_loc_raw), k_sel);
    }

    // Trim target KV cell indices when explicit sparse QSA indices are not supplied.
    // - k_sel <= 0 or cells.size() <= k_sel: no-op (retains all cells intact).
    // - fallback_mode == 1 and k_sel > w_loc + 64: sink(64) + uniformly strided middle + local(w_loc).
    // - otherwise (mode 0, default): sink/prefix(k_sel - w_loc) + local(w_loc).
    static void select_fallback_kv_cells(
            std::vector<int32_t> & cells,
            int32_t                k_sel,
            int32_t                w_loc_raw,
            int32_t                fallback_mode) {
        if (k_sel <= 0 || (int64_t) cells.size() <= (int64_t) k_sel) {
            return;
        }
        const int32_t w_loc = std::min<int32_t>(std::max<int32_t>(0, w_loc_raw), k_sel);
        std::vector<int32_t> trimmed;
        trimmed.reserve((size_t) k_sel);
        constexpr int32_t k_stride_sink = 64;
        if (fallback_mode == 1 && k_sel > w_loc + k_stride_sink) {
            const int32_t n_sink   = k_stride_sink;
            const int32_t n_stride = k_sel - n_sink - w_loc;
            const int64_t mid_lo   = n_sink;
            const int64_t mid_hi   = (int64_t) cells.size() - w_loc;
            const int64_t mid_len  = mid_hi - mid_lo;
            trimmed.insert(trimmed.end(), cells.begin(), cells.begin() + n_sink);
            for (int32_t i = 0; i < n_stride; ++i) {
                const size_t idx = (size_t) (mid_lo + ((int64_t) i * mid_len) / (int64_t) n_stride);
                trimmed.push_back(cells[idx]);
            }
            trimmed.insert(trimmed.end(), cells.end() - w_loc, cells.end());
        } else {
            const int32_t n_pre = k_sel - w_loc;
            trimmed.insert(trimmed.end(), cells.begin(), cells.begin() + n_pre);
            trimmed.insert(trimmed.end(), cells.end() - w_loc, cells.end());
        }
        cells.swap(trimmed);
    }

    // Tri-state override for batched multi-seq execution (read live so tests can toggle
    // serial vs batched execution on a single draft context):
    //   unset / empty -> !is_htp
    //   "0" | "off" | "false" -> false
    //   any other non-empty string -> true
    static bool parse_batch_multi_seq(const char * val, bool is_htp) {
        bool batch_enabled = !is_htp;
        if (val != nullptr && *val != '\0') {
            batch_enabled = (std::strcmp(val, "0") != 0 &&
                             std::strcmp(val, "off") != 0 &&
                             std::strcmp(val, "false") != 0);
        }
        return batch_enabled;
    }

    static bool batch_multi_seq_from_env(bool is_htp) {
        return parse_batch_multi_seq(llama_model_config::raw_env("LLAMA_DSPINE_BATCH_MULTI_SEQ"), is_htp);
    }

    static llama_dspine_env_config from_env() {
        return from_lookup_impl(llama_model_config::raw_env);
    }

    static llama_dspine_env_config from_lookup(const lookup_fn & lookup) {
        if (!lookup) {
            return from_lookup_impl([](const char *) -> const char * { return nullptr; });
        }
        return from_lookup_impl(lookup);
    }

private:
    template <typename Lookup>
    static llama_dspine_env_config from_lookup_impl(const Lookup & lookup) {
        llama_dspine_env_config cfg;
        cfg.loaded = true;

        auto parse_opt_int = [&](const char * name, int32_t fallback) -> int32_t {
            const char * s = lookup(name);
            if (!s || !*s) {
                return fallback;
            }
            char * end = nullptr;
            const long v = std::strtol(s, &end, 10);
            return (end != s && *end == '\0') ? static_cast<int32_t>(v) : fallback;
        };

        cfg.tail_steps_ovr  = parse_opt_int("LLAMA_DSPINE_TAIL_STEPS",  -1);
        cfg.topk_cand_ovr   = parse_opt_int("LLAMA_DSPINE_TOPK_CAND",    0);
        cfg.no_bridge_ovr   = parse_opt_int("LLAMA_DSPINE_NO_BRIDGE",    0) != 0;
        cfg.no_selector_ovr = parse_opt_int("LLAMA_DSPINE_NO_SELECTOR",  0) != 0;
        cfg.no_minitail_ovr = parse_opt_int("LLAMA_DSPINE_NO_MINITAIL",  0) != 0;
        cfg.mt_threads_ovr  = parse_opt_int("LLAMA_DSPINE_MT_THREADS",   0);
        cfg.mt_lm_cache     = parse_opt_int("LLAMA_DSPINE_MT_LM_CACHE",  1) != 0;
        cfg.sel_topk_ovr    = parse_opt_int("LLAMA_DSPINE_SEL_TOPK",     0);
        cfg.qsa_fa_ovr      = parse_opt_int("LLAMA_DSPINE_QSA_FA",      -1);
        cfg.qsa_bucket      = parse_opt_int("LLAMA_DSPINE_QSA_BUCKET",   1) != 0;
        cfg.profile_sel     = parse_opt_int("LLAMA_DSPINE_PROFILE_SEL",  0) != 0;
        cfg.k_sel_ovr       = parse_opt_int("LLAMA_DSPINE_K_SEL",        0);
        cfg.fallback_mode   = parse_opt_int("LLAMA_DSPINE_FALLBACK_MODE", 0);
        cfg.fallback_wloc   = parse_opt_int("LLAMA_DSPINE_FALLBACK_WLOC", 0);

        if (const char * env_e = lookup("LLAMA_DSPINE_EMB_ON_DEV")) {
            if (std::strcmp(env_e, "0") == 0 || std::strcmp(env_e, "off") == 0) {
                cfg.emb_on_dev = false;
            }
        }
        if (const char * env_ct = lookup("LLAMA_DSPINE_CORE_TYPE")) {
            if (std::strcmp(env_ct, "off") == 0 || std::strcmp(env_ct, "0") == 0) {
                cfg.core_cache_off = true;
            } else if (std::strcmp(env_ct, "f16") == 0 || std::strcmp(env_ct, "F16") == 0) {
                cfg.core_type_ovr = GGML_TYPE_F16;
            } else if (std::strcmp(env_ct, "q8_0") == 0 || std::strcmp(env_ct, "Q8_0") == 0) {
                cfg.core_type_ovr = GGML_TYPE_Q8_0;
            } else if (std::strcmp(env_ct, "q4_0") == 0 || std::strcmp(env_ct, "Q4_0") == 0) {
                cfg.core_type_ovr = GGML_TYPE_Q4_0;
            }
        }

        return cfg;
    }
};
