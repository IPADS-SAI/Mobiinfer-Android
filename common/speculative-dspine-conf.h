#pragma once

#include "speculative-io-adaptive.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

// -----------------------------------------------------------------------------
// Per-Step Draft Confidence Cutoff for CLSM-DFlash (draft-dspine)
// -----------------------------------------------------------------------------
//
// Given per-slot top-1 probabilities p_0..p_{K-1} (normalized over the selector's
// top-k candidates) and an IO-adaptive ceiling n_cap, truncates the draft chain at
// the first slot i >= min_keep where p_i < p_min_tok OR prod_{j<=i} p_j < p_min_cum.
//
// Hit-rate / residency-aware auto gate:
//   - At high MoE expert cache hit rates (e.g. W=192, hit >= 94-97%) or on
//     full-resident / non-MoE models (UFS miss penalty == 0), truncating proposals
//     wastes draft latency while saving negligible I/O, hurting decode t/s.
//   - At low MoE expert cache hit rates (e.g. W=96, hit <= 91%), pruning uncertain
//     tail rows avoids expensive UFS demand misses and improves decode t/s.
//   - In AUTO mode (default), a Schmitt-trigger hysteresis gate engages conf-cutoff
//     when hit_rate <= hit_gate_enable (0.91) and bypasses when hit_rate >=
//     hit_gate_disable (0.94), holding state across (0.91, 0.94) to prevent chatter.
//   - Explicit LLAMA_DSPINE_CONF_CUTOFF=on/1 or off/0 overrides always win.
//
// Key invariants:
//   - 100% mathematically lossless: only shortens the verify batch on uncertain steps.
//   - Always keeps at least min(lim, max(1, min_keep)) tokens so high-confidence runs
//     propose up to full n_cap while uncertain prose trims rejected tail rows.
//   - Non-finite or out-of-range probabilities fall back safely to full lim.
// Derive effective inner prune marginal row-cost ratio coupled cleanly to Outer io_adapt's
// prior_row_compute_frac() when in auto/utility mode (unless explicitly overridden via env).
inline float common_speculative_coupled_row_cost_ratio(
        float explicit_row_cost,
        bool  row_cost_explicit,
        const common_speculative_io_adaptive_config & io_cfg,
        const common_speculative_io_adaptive_state  & io_state,
        int32_t n_kv_hint = 0) {
    if (row_cost_explicit && std::isfinite(explicit_row_cost) && explicit_row_cost >= 0.0f) {
        return std::min(explicit_row_cost, 2.0f);
    }
    return std::clamp(io_state.prior_row_compute_frac(io_cfg, n_kv_hint), 0.0f, 2.0f);
}

enum common_speculative_dspine_conf_mode {
    COMMON_SPEC_DSPINE_CONF_MODE_AUTO      = 0, // Hit-rate / residency-gated automatic conf-cutoff (default)
    COMMON_SPEC_DSPINE_CONF_MODE_FORCE_ON  = 1, // Always apply conf-cutoff regardless of MoE hit rate
    COMMON_SPEC_DSPINE_CONF_MODE_FORCE_OFF = 2, // Always bypass conf-cutoff truncation
    COMMON_SPEC_DSPINE_CONF_MODE_UTILITY   = 3, // Utility-maximizing U(k)=EAL(k)/(1+alpha*k) coupled to outer row-cost
};

inline const char * common_speculative_dspine_conf_mode_name(common_speculative_dspine_conf_mode mode) {
    switch (mode) {
        case COMMON_SPEC_DSPINE_CONF_MODE_AUTO:      return "auto";
        case COMMON_SPEC_DSPINE_CONF_MODE_FORCE_ON:  return "on";
        case COMMON_SPEC_DSPINE_CONF_MODE_FORCE_OFF: return "off";
        case COMMON_SPEC_DSPINE_CONF_MODE_UTILITY:   return "utility";
        default:                                     return "auto";
    }
}

struct common_speculative_dspine_conf_config {
    common_speculative_dspine_conf_mode mode = COMMON_SPEC_DSPINE_CONF_MODE_AUTO; // LLAMA_SPEC_PRUNE_MODE / LLAMA_DSPINE_CONF_CUTOFF
    float    p_min_tok                    = 0.25f; // LLAMA_SPEC_PRUNE_MIN_P / LLAMA_DSPINE_CONF_MIN_P           (0 = disabled)
    float    p_min_cum                    = 0.15f; // LLAMA_SPEC_PRUNE_MIN_CUM / LLAMA_DSPINE_CONF_MIN_CUM       (0 = disabled)
    int32_t  min_keep                     = 2;     // LLAMA_SPEC_PRUNE_MIN_KEEP / LLAMA_DSPINE_CONF_MIN_KEEP     (>= 1)
    float    bypass_p_geo                 = 0.78f; // LLAMA_SPEC_PRUNE_BYPASS_P_GEO / LLAMA_DSPINE_CONF_BYPASS_P_GEO (0 = never bypass)
    float    row_cost_ratio               = -1.0f; // LLAMA_SPEC_PRUNE_ROW_COST (< 0 = auto-couple with outer prior_row_compute_frac)
    bool     row_cost_explicit            = false; // true iff LLAMA_SPEC_PRUNE_ROW_COST was explicitly configured
    float    hit_gate_disable             = 0.94f; // LLAMA_DSPINE_CONF_HIT_DISABLE         (auto: hit_rate >= this bypasses cutoff)
    float    hit_gate_enable              = 0.91f; // LLAMA_DSPINE_CONF_HIT_ENABLE          (auto: hit_rate <= this engages cutoff)
    uint32_t hit_gate_min_updates         = 6;     // LLAMA_DSPINE_CONF_HIT_MIN_UPDATES     (auto: warmup updates before enabling on high-residency)
    float    hit_gate_low_residency_ratio = 0.39f; // LLAMA_DSPINE_CONF_LOW_RESIDENCY_RATIO (auto: window_ratio < this [~W<100/256] skips warmup)

    void effective_hit_gate_thresholds(float & enable_out, float & disable_out) const {
        const float hi = std::isfinite(hit_gate_disable)
                ? std::min(1.0f, std::max(0.0f, hit_gate_disable))
                : 0.94f;
        const float lo_raw = std::isfinite(hit_gate_enable)
                ? std::min(1.0f, std::max(0.0f, hit_gate_enable))
                : 0.91f;
        disable_out = hi;
        enable_out  = std::min(hi, lo_raw);
    }

    uint32_t effective_hit_gate_min_updates() const {
        return std::min<uint32_t>(hit_gate_min_updates, 64u);
    }

    float effective_low_residency_ratio() const {
        return std::isfinite(hit_gate_low_residency_ratio)
                ? std::min(1.0f, std::max(0.0f, hit_gate_low_residency_ratio))
                : 0.39f;
    }
};

struct common_speculative_dspine_conf_gate_state {
    bool     active             = false; // Schmitt-trigger latch: true = engaged, false = bypassed
    bool     has_hit_sample     = false;
    float    last_hit_rate      = -1.0f;

    // Fallback delta-counter EWMA used when io_adapt is disabled or multi-seq (n_seq > 1)
    bool     has_telem_baseline = false;
    int64_t  prev_total_unique  = 0;
    int64_t  prev_total_miss    = 0;
    float    hit_rate_ema       = -1.0f;
    uint32_t telem_updates      = 0;

    void reset() {
        active             = false;
        has_hit_sample     = false;
        last_hit_rate      = -1.0f;
        has_telem_baseline = false;
        prev_total_unique  = 0;
        prev_total_miss    = 0;
        hit_rate_ema       = -1.0f;
        telem_updates      = 0;
    }

    // Called when llama_moe_get_io_telemetry() returns false (non-MoE or full-resident MoE).
    // Expert UFS miss penalty is zero, so AUTO mode bypasses conf-cutoff cleanly.
    void on_no_telemetry() {
        reset();
    }

    // Deterministic static residency decision (used for greedy/seeded requests where
    // mutable cross-request MoE hit-rate counters must not influence truncation):
    // engage AUTO conf-cutoff iff static window_ratio = window_width / n_expert is in
    // [0, effective_low_residency_ratio()), otherwise bypass cleanly.
    bool set_deterministic_residency(
            const common_speculative_dspine_conf_config & cfg,
            float window_ratio) {
        reset();
        const float low_res_thr = cfg.effective_low_residency_ratio();
        active = std::isfinite(window_ratio) &&
                window_ratio >= 0.0f &&
                window_ratio < low_res_thr;
        return active;
    }

    // Update hysteresis latch from an observed MoE expert cache hit rate in [0, 1].
    // On high-residency MoE windows (window_ratio >= low_residency_ratio) or when
    // residency is unknown (window_ratio < 0), require n_updates >= hit_gate_min_updates
    // before transitioning active false -> true so cold-start step-1..5 misses do not
    // prematurely latch conf-cutoff on DRAM-resident prompts. Low-residency UFS-bound
    // runs (0 <= window_ratio < low_residency_ratio) may engage immediately.
    // Disengaging active true -> false on hit_rate >= hi_thr is always allowed immediately.
    // Returns whether AUTO conf-cutoff is currently engaged (true) or bypassed (false).
    bool update_hit_rate(
            const common_speculative_dspine_conf_config & cfg,
            float    hit_rate,
            uint32_t n_updates    = std::numeric_limits<uint32_t>::max(),
            float    window_ratio = -1.0f) {
        if (!std::isfinite(hit_rate) || hit_rate < -1e-4f || hit_rate > 1.0f + 1e-4f) {
            return active;
        }
        const float hr = std::min(1.0f, std::max(0.0f, hit_rate));
        float lo_thr = 0.91f;
        float hi_thr = 0.94f;
        cfg.effective_hit_gate_thresholds(lo_thr, hi_thr);

        has_hit_sample = true;
        last_hit_rate  = hr;

        if (hr >= hi_thr) {
            active = false;
        } else if (hr <= lo_thr) {
            const float    low_res_thr      = cfg.effective_low_residency_ratio();
            const uint32_t min_upd          = cfg.effective_hit_gate_min_updates();
            const bool     is_low_residency = std::isfinite(window_ratio) &&
                    window_ratio >= 0.0f && window_ratio < low_res_thr;
            if (is_low_residency || n_updates >= min_upd) {
                active = true;
            }
        }
        return active;
    }

    // Standalone counter-based hit-rate tracker when io_adapt is disabled or n_seq > 1.
    // Applies the same cold step-0 burst skip (mr > 35%) and alpha=0.25 EWMA as io_adapt.
    bool observe_telemetry_counters(
            const common_speculative_dspine_conf_config & cfg,
            int64_t total_unique,
            int64_t total_miss,
            float   window_ratio = -1.0f) {
        if (total_unique < 0 || total_miss < 0) {
            return active;
        }
        if (!has_telem_baseline ||
            total_unique < prev_total_unique ||
            total_miss < prev_total_miss) {
            has_telem_baseline = true;
            prev_total_unique  = total_unique;
            prev_total_miss    = total_miss;
            return active;
        }
        const int64_t d_uniq = total_unique - prev_total_unique;
        const int64_t d_miss = total_miss - prev_total_miss;
        prev_total_unique = total_unique;
        prev_total_miss   = total_miss;

        if (d_uniq < 8 || d_miss < 0) {
            return active;
        }
        const float mr = std::min(1.0f, std::max(0.0f,
                static_cast<float>(d_miss) / static_cast<float>(d_uniq)));
        const float hr = 1.0f - mr;
        const bool skip_cold_step0 = (telem_updates == 0 && mr > 0.35f);
        ++telem_updates;
        if (skip_cold_step0) {
            return active;
        }
        constexpr float kAlpha = 0.25f;
        if (hit_rate_ema < 0.0f) {
            hit_rate_ema = hr;
        } else {
            hit_rate_ema = (1.0f - kAlpha) * hit_rate_ema + kAlpha * hr;
        }
        return update_hit_rate(cfg, hit_rate_ema, telem_updates, window_ratio);
    }

    // Final gate decision combining explicit mode overrides with the AUTO hit-rate latch.
    bool should_apply(const common_speculative_dspine_conf_config & cfg) const {
        if (cfg.mode == COMMON_SPEC_DSPINE_CONF_MODE_FORCE_ON ||
            cfg.mode == COMMON_SPEC_DSPINE_CONF_MODE_UTILITY) {
            return true;
        }
        if (cfg.mode == COMMON_SPEC_DSPINE_CONF_MODE_FORCE_OFF) {
            return false;
        }
        return active;
    }
};

struct common_speculative_dspine_conf_stats {
    uint64_t n_calls      = 0;
    uint64_t n_truncated  = 0;
    uint64_t n_hit_bypass = 0;
    uint64_t sum_k_in     = 0;
    uint64_t sum_k_out    = 0;

    void record(int32_t k_in, int32_t k_out, bool hit_bypassed = false) {
        if (k_in <= 0) {
            return;
        }
        ++n_calls;
        if (hit_bypassed) {
            ++n_hit_bypass;
        }
        if (k_out < k_in) {
            ++n_truncated;
        }
        sum_k_in  += static_cast<uint64_t>(k_in);
        sum_k_out += static_cast<uint64_t>(std::max<int32_t>(0, k_out));
    }

    double avg_k_in() const {
        return n_calls > 0 ? static_cast<double>(sum_k_in) / static_cast<double>(n_calls) : 0.0;
    }

    double avg_k_out() const {
        return n_calls > 0 ? static_cast<double>(sum_k_out) / static_cast<double>(n_calls) : 0.0;
    }

    double rows_saved_ratio() const {
        if (sum_k_in == 0) {
            return 0.0;
        }
        return static_cast<double>(sum_k_in - sum_k_out) / static_cast<double>(sum_k_in);
    }
};

inline bool common_speculative_dspine_conf_parse_mode_env(
        const char * val, common_speculative_dspine_conf_mode & mode_out) {
    if (val == nullptr || *val == '\0') {
        return false;
    }
    if (std::strcmp(val, "auto") == 0 || std::strcmp(val, "AUTO") == 0) {
        mode_out = COMMON_SPEC_DSPINE_CONF_MODE_AUTO;
        return true;
    }
    if (std::strcmp(val, "utility") == 0 || std::strcmp(val, "UTILITY") == 0 ||
        std::strcmp(val, "util") == 0 || std::strcmp(val, "UTIL") == 0) {
        mode_out = COMMON_SPEC_DSPINE_CONF_MODE_UTILITY;
        return true;
    }
    if (std::strcmp(val, "1") == 0 || std::strcmp(val, "on") == 0 || std::strcmp(val, "ON") == 0 ||
        std::strcmp(val, "true") == 0 || std::strcmp(val, "TRUE") == 0 ||
        std::strcmp(val, "force") == 0 || std::strcmp(val, "FORCE") == 0 ||
        std::strcmp(val, "always") == 0 || std::strcmp(val, "ALWAYS") == 0 ||
        std::strcmp(val, "threshold") == 0 || std::strcmp(val, "THRESHOLD") == 0) {
        mode_out = COMMON_SPEC_DSPINE_CONF_MODE_FORCE_ON;
        return true;
    }
    if (std::strcmp(val, "0") == 0 || std::strcmp(val, "off") == 0 || std::strcmp(val, "OFF") == 0 ||
        std::strcmp(val, "false") == 0 || std::strcmp(val, "FALSE") == 0 ||
        std::strcmp(val, "never") == 0 || std::strcmp(val, "NEVER") == 0) {
        mode_out = COMMON_SPEC_DSPINE_CONF_MODE_FORCE_OFF;
        return true;
    }
    return false;
}

// Overlay optional unified LLAMA_SPEC_PRUNE_* and legacy LLAMA_DSPINE_CONF_* environment
// variables onto a base config. Precedence: new unified > legacy alias > default.
template <typename Lookup>
inline common_speculative_dspine_conf_config common_speculative_dspine_conf_apply_lookup(
        common_speculative_dspine_conf_config cfg, const Lookup & lookup) {
    common_speculative_dspine_conf_mode parsed_mode = cfg.mode;
    if (common_speculative_dspine_conf_parse_mode_env(lookup("LLAMA_SPEC_PRUNE_MODE"), parsed_mode)) {
        cfg.mode = parsed_mode;
    } else if (common_speculative_dspine_conf_parse_mode_env(lookup("LLAMA_DSPINE_CONF_CUTOFF"), parsed_mode)) {
        cfg.mode = parsed_mode;
    }
    float fv = 0.0f;
    if (common_runtime_config::parse_f32_env(lookup("LLAMA_SPEC_PRUNE_MIN_P"), fv) &&
        fv >= 0.0f && fv <= 1.0f) {
        cfg.p_min_tok = fv;
    } else if (common_runtime_config::parse_f32_env(lookup("LLAMA_DSPINE_CONF_MIN_P"), fv) &&
        fv >= 0.0f && fv <= 1.0f) {
        cfg.p_min_tok = fv;
    }
    if (common_runtime_config::parse_f32_env(lookup("LLAMA_SPEC_PRUNE_MIN_CUM"), fv) &&
        fv >= 0.0f && fv <= 1.0f) {
        cfg.p_min_cum = fv;
    } else if (common_runtime_config::parse_f32_env(lookup("LLAMA_DSPINE_CONF_MIN_CUM"), fv) &&
        fv >= 0.0f && fv <= 1.0f) {
        cfg.p_min_cum = fv;
    }
    int32_t iv = 0;
    if (common_runtime_config::parse_i32_env(lookup("LLAMA_SPEC_PRUNE_MIN_KEEP"), iv) && iv >= 1) {
        cfg.min_keep = std::min<int32_t>(iv, COMMON_SPEC_ADAPTIVE_LEN_MAX_CAP);
    } else if (common_runtime_config::parse_i32_env(lookup("LLAMA_DSPINE_CONF_MIN_KEEP"), iv) && iv >= 1) {
        cfg.min_keep = std::min<int32_t>(iv, COMMON_SPEC_ADAPTIVE_LEN_MAX_CAP);
    }
    if (common_runtime_config::parse_f32_env(lookup("LLAMA_SPEC_PRUNE_ROW_COST"), fv) &&
        fv >= 0.0f && fv <= 2.0f) {
        cfg.row_cost_ratio    = fv;
        cfg.row_cost_explicit = true;
    }
    if (common_runtime_config::parse_f32_env(lookup("LLAMA_SPEC_PRUNE_BYPASS_P_GEO"), fv) &&
        fv >= 0.0f && fv <= 1.0f) {
        cfg.bypass_p_geo = fv;
    } else if (common_runtime_config::parse_f32_env(lookup("LLAMA_DSPINE_CONF_BYPASS_P_GEO"), fv) &&
        fv >= 0.0f && fv <= 1.0f) {
        cfg.bypass_p_geo = fv;
    }
    bool set_hi = false;
    bool set_lo = false;
    if (common_runtime_config::parse_f32_env(lookup("LLAMA_DSPINE_CONF_HIT_DISABLE"), fv) &&
        fv >= 0.0f && fv <= 1.0f) {
        cfg.hit_gate_disable = fv;
        set_hi = true;
    }
    if (common_runtime_config::parse_f32_env(lookup("LLAMA_DSPINE_CONF_HIT_ENABLE"), fv) &&
        fv >= 0.0f && fv <= 1.0f) {
        cfg.hit_gate_enable = fv;
        set_lo = true;
    }
    if (cfg.hit_gate_enable > cfg.hit_gate_disable) {
        if (set_lo && !set_hi) {
            cfg.hit_gate_disable = cfg.hit_gate_enable;
        } else {
            cfg.hit_gate_enable = cfg.hit_gate_disable;
        }
    }
    if (common_runtime_config::parse_i32_env(lookup("LLAMA_DSPINE_CONF_HIT_MIN_UPDATES"), iv) && iv >= 0) {
        cfg.hit_gate_min_updates = static_cast<uint32_t>(std::min<int32_t>(iv, 64));
    }
    if (common_runtime_config::parse_f32_env(lookup("LLAMA_DSPINE_CONF_LOW_RESIDENCY_RATIO"), fv) &&
        fv >= 0.0f && fv <= 1.0f) {
        cfg.hit_gate_low_residency_ratio = fv;
    }
    return cfg;
}

inline common_speculative_dspine_conf_config common_speculative_dspine_conf_apply_env(
        common_speculative_dspine_conf_config cfg) {
    return common_speculative_dspine_conf_apply_lookup(cfg, common_runtime_config::raw_env);
}

// Resolve effective draft-dspine n_max from CLI/server params, draft model proposal count,
// and target rolling-snapshot capacity (P0-6).
inline int32_t common_speculative_dspine_resolve_n_max(
        int32_t  params_n_max,
        bool     n_max_explicit,
        int32_t  num_proposals,
        uint32_t tgt_n_rs = 0) {
    int32_t n_max = params_n_max;
    if (!n_max_explicit || n_max <= 0) {
        n_max = std::min<int32_t>(num_proposals, 6);
    } else if (n_max > num_proposals) {
        n_max = num_proposals;
    }
    if (tgt_n_rs > 0 && n_max > static_cast<int32_t>(tgt_n_rs)) {
        n_max = static_cast<int32_t>(tgt_n_rs);
    }
    return std::max<int32_t>(0, n_max);
}

// True iff draft-dspine::process_rows() must reset per-sequence GDN boundary ring state
// (fresh prompt at pos 0 or non-monotonic jump from .kvsnap restore / prefix switch, P0-5).
inline bool common_speculative_dspine_should_reset_seq(
        int32_t batch_first_pos,
        int32_t last_pos) {
    return batch_first_pos == 0 || (last_pos >= 0 && batch_first_pos != last_pos + 1);
}

inline int32_t common_speculative_dspine_conf_truncate(
        const common_speculative_dspine_conf_config & cfg,
        const float * probs,
        int32_t n_out,
        int32_t n_cap,
        float   obs_p_geo = -1.0f,
        const common_speculative_dspine_conf_gate_state * hit_gate = nullptr,
        float   coupled_row_cost = -1.0f) {
    const int32_t lim = std::min<int32_t>(n_out, n_cap);
    if (lim <= 0) {
        return 0;
    }
    if (cfg.mode == COMMON_SPEC_DSPINE_CONF_MODE_FORCE_OFF) {
        return lim;
    }
    if (hit_gate != nullptr && !hit_gate->should_apply(cfg)) {
        return lim;
    }
    if (std::isfinite(cfg.bypass_p_geo) && cfg.bypass_p_geo > 0.0f &&
        std::isfinite(obs_p_geo) && obs_p_geo >= cfg.bypass_p_geo) {
        return lim;
    }
    const float p_tok_thr = (std::isfinite(cfg.p_min_tok) && cfg.p_min_tok > 0.0f) ? cfg.p_min_tok : 0.0f;
    const float p_cum_thr = (std::isfinite(cfg.p_min_cum) && cfg.p_min_cum > 0.0f) ? cfg.p_min_cum : 0.0f;
    const bool use_utility = (cfg.mode == COMMON_SPEC_DSPINE_CONF_MODE_UTILITY) ||
                             (cfg.row_cost_explicit && std::isfinite(cfg.row_cost_ratio) && cfg.row_cost_ratio > 0.0f) ||
                             (cfg.mode == COMMON_SPEC_DSPINE_CONF_MODE_AUTO &&
                              std::isfinite(coupled_row_cost) && coupled_row_cost > 0.0f);
    if (probs == nullptr || (!use_utility && p_tok_thr <= 0.0f && p_cum_thr <= 0.0f)) {
        return lim;
    }

    const int32_t keep_floor = std::min<int32_t>(lim, std::max<int32_t>(1, cfg.min_keep));
    const int32_t lim_clamped = std::min<int32_t>(lim, COMMON_SPEC_ADAPTIVE_LEN_MAX_CAP);
    float surv[COMMON_SPEC_ADAPTIVE_LEN_MAX_CAP];
    float cum_p = 1.0f;
    int32_t k_elig = lim;
    for (int32_t i = 0; i < lim; ++i) {
        const float raw = probs[i];
        if (!std::isfinite(raw) || raw < -1e-4f || raw > 1.0f + 1e-4f) {
            return lim;
        }
        const float p = std::min(1.0f, std::max(0.0f, raw));
        cum_p *= p;
        if (i < lim_clamped) {
            surv[i] = cum_p;
        }
        if (i >= keep_floor) {
            if ((p_tok_thr > 0.0f && p < p_tok_thr) ||
                (p_cum_thr > 0.0f && cum_p < p_cum_thr)) {
                k_elig = i;
                break;
            }
        }
    }

    if (!use_utility || k_elig <= keep_floor) {
        return k_elig;
    }

    float alpha = 0.0f;
    if (cfg.row_cost_explicit && std::isfinite(cfg.row_cost_ratio) && cfg.row_cost_ratio >= 0.0f) {
        alpha = std::min(cfg.row_cost_ratio, 2.0f);
    } else if (std::isfinite(coupled_row_cost) && coupled_row_cost >= 0.0f) {
        alpha = std::min(coupled_row_cost, 2.0f);
    } else if (cfg.mode == COMMON_SPEC_DSPINE_CONF_MODE_UTILITY) {
        alpha = 0.10f;
    }
    if (alpha <= 0.0f) {
        return k_elig;
    }

    const int32_t k_scan_max = std::min<int32_t>(k_elig, lim_clamped);
    int32_t best_k    = keep_floor;
    float   best_util = -1.0f;
    float   eal_run   = 1.0f;
    for (int32_t k = 1; k <= k_scan_max; ++k) {
        eal_run += surv[k - 1];
        if (k < keep_floor) {
            continue;
        }
        const float util = eal_run / (1.0f + alpha * static_cast<float>(k));
        if (best_util < 0.0f || util > best_util + 1e-6f) {
            best_util = util;
            best_k    = k;
        }
    }
    return best_k;
}
