#pragma once

#include "speculative-adaptive-core.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

// -----------------------------------------------------------------------------
// I/O-Aware Online Adaptive Speculative Depth (n_max) Controller for MoE Decode
// -----------------------------------------------------------------------------
//
// In low-RAM MoE decode regimes (e.g., W=32..64 slots/layer, 60%-88% hit rate),
// verifying k draft tokens (m = k + 1 rows) widens the per-layer union of unique
// experts as ~m^gamma (gamma ~ 0.85), multiplying Flash I/O misses by 2x-4x.
// Furthermore, whenever m = k + 1 exceeds the MoE decode window capacity bound
// `window_max_rows`, the entire verify batch falls back to cold bank mode (0%
// decode-window reuse, 2x+ step latency cliff).
//
// This controller maximizes predicted steady-state token throughput:
//     TPS(k) = E[AL(k)] / T_step(k)
// where:
//   - Hard window safety cap: when decode window is active (window_width > 0 &&
//     window_max_rows > 0), k <= max(0, window_max_rows - 1).
//   - E[AL(k)] = 1 + sum_{j=1..k} prod_{i=0..j-1} p_hat_i, estimated online from
//     per-position conditional survival EWMA + unbiased censored-geometric rate
//     (trials = min(n_acc + 1, k_ver)).
//   - T_step(k) = T_base * (1 + c_row * k + I[k>0] * c_draft)
//               + miss1_ema * (k + 1)^miss_exp * t_miss_ema
//   - High-hit-rate bypass: when hit_rate >= high_hit_bypass (default 0.94),
//     io_frac <= high_hit_max_io_frac (default 0.10), and p_geo >= high_hit_min_p_geo
//     (default 0.72), keeps full k = k_eff_max for zero regression in DRAM-resident
//     high-acceptance regimes.
//
// Key invariants:
//   - 100% mathematically lossless: only adjusts draft depth k; never prunes
//     experts or alters target verification / sampling.
//   - Zero heap allocations, < 1 us per step, no-op when MoE telemetry is absent.
//   - Controlled via unified LLAMA_SPEC_DEPTH_* (legacy alias LLAMA_SPEC_IO_ADAPTIVE*).

static constexpr int32_t COMMON_SPEC_IO_ADAPTIVE_MAX_K = 16;

enum common_speculative_depth_mode {
    COMMON_SPEC_DEPTH_MODE_AUTO   = 0, // Default: IO-adaptive when MoE telemetry available, legacy fallback otherwise
    COMMON_SPEC_DEPTH_MODE_IO     = 1, // Force IO-adaptive enabled
    COMMON_SPEC_DEPTH_MODE_LEGACY = 2, // Disable IO-adaptive; use legacy streak controller
    COMMON_SPEC_DEPTH_MODE_OFF    = 3, // Disable both IO-adaptive and legacy depth controllers
};

inline bool common_speculative_depth_parse_mode_env(
        const char * val, common_speculative_depth_mode & mode_out) {
    if (val == nullptr || *val == '\0') {
        return false;
    }
    if (std::strcmp(val, "auto") == 0 || std::strcmp(val, "AUTO") == 0) {
        mode_out = COMMON_SPEC_DEPTH_MODE_AUTO;
        return true;
    }
    if (std::strcmp(val, "io") == 0 || std::strcmp(val, "IO") == 0 ||
        std::strcmp(val, "1") == 0 || std::strcmp(val, "on") == 0 || std::strcmp(val, "ON") == 0 ||
        std::strcmp(val, "true") == 0 || std::strcmp(val, "TRUE") == 0) {
        mode_out = COMMON_SPEC_DEPTH_MODE_IO;
        return true;
    }
    if (std::strcmp(val, "legacy") == 0 || std::strcmp(val, "LEGACY") == 0) {
        mode_out = COMMON_SPEC_DEPTH_MODE_LEGACY;
        return true;
    }
    if (std::strcmp(val, "off") == 0 || std::strcmp(val, "OFF") == 0 ||
        std::strcmp(val, "0") == 0 || std::strcmp(val, "false") == 0 || std::strcmp(val, "FALSE") == 0) {
        mode_out = COMMON_SPEC_DEPTH_MODE_OFF;
        return true;
    }
    return false;
}

struct common_speculative_io_adaptive_config {
    common_speculative_depth_mode depth_mode = COMMON_SPEC_DEPTH_MODE_AUTO; // LLAMA_SPEC_DEPTH_MODE (auto|io|legacy|off)
    bool    depth_mode_explicit  = false;  // true iff LLAMA_SPEC_DEPTH_MODE was explicitly parsed
    bool    enabled              = true;   // LLAMA_SPEC_DEPTH_MODE / LLAMA_SPEC_IO_ADAPTIVE (default ON for MoE decode)
    bool    win_cap_enabled      = true;   // LLAMA_SPEC_DEPTH_WIN_CAP / LLAMA_SPEC_IO_ADAPTIVE_WIN_CAP (hard cap <= window_max_rows-1)
    int32_t min_draft            = 1;      // LLAMA_SPEC_DEPTH_MIN / LLAMA_SPEC_IO_ADAPTIVE_MIN (floor when window_max_rows >= 2)
    float   hysteresis           = 0.04f;  // LLAMA_SPEC_DEPTH_HYST / LLAMA_SPEC_IO_ADAPTIVE_HYST (min relative TPS gain to contract k)
    float   expand_hysteresis    = 0.02f;  // min relative TPS gain to expand k (asymmetric recovery)
    float   jump_gain_thresh     = 0.15f;  // relative TPS gain above which k jumps directly (skips 1-step ramp)
    int32_t cooldown_steps       = 2;      // LLAMA_SPEC_DEPTH_COOLDOWN / LLAMA_SPEC_IO_ADAPTIVE_COOLDOWN
    int32_t min_warmup_steps     = 4;      // minimum observations before adjusting k (avoids cold step-0/1 churn)
    int32_t min_urgent_contr_steps = 6;    // minimum observations before allowing multi-step urgent contraction
    float   high_hit_bypass      = 0.94f;  // LLAMA_SPEC_DEPTH_HIGH_HIT / LLAMA_SPEC_IO_ADAPTIVE_HIGH_HIT
    float   high_hit_max_io_frac = 0.10f;  // max I/O wait fraction allowed for high-hit shortcut
    float   high_hit_min_p_geo   = 0.72f;  // min acceptance p_geo() (~AL >= 3.5) required for high-hit shortcut
    float   p_min_low_p_geo      = 0.45f;  // engage adapt_cfg.p_min_low confidence pruning when p_geo() < this
    float   zero_bypass_max_p_geo = 0.25f; // auto-allow k=0 bypass when p_geo() drops below this
    int32_t zero_bypass_min_n_kv  = 4096;  // LLAMA_SPEC_DEPTH_LONG_CTX_KV (auto-allow k=0 bypass & long-ctx c_row scaling)
    float   miss_exp             = 0.85f;  // LLAMA_SPEC_DEPTH_MISS_EXP / LLAMA_SPEC_IO_ADAPTIVE_MISS_EXP (misses(m) ~ miss1 * m^gamma)
    float   row_compute_frac     = 0.05f;  // marginal HTP compute cost per extra verify row relative to T_base
    float   draft_overhead_frac  = 0.12f;  // fallback draft forward-pass cost relative to T_base when t_draft_ms absent
    float   ema_alpha            = 0.25f;  // EWMA smoothing for timing / I/O counters
    int32_t zero_probe_interval  = 16;     // probe k=1 after this many skipped k=0 steps (when k=0 allowed)
};

// Overlay optional unified LLAMA_SPEC_DEPTH_* and legacy LLAMA_SPEC_IO_ADAPTIVE* environment
// variables onto a base config. Precedence: new unified > legacy alias > default.
template <typename Lookup>
inline common_speculative_io_adaptive_config common_speculative_io_adaptive_apply_lookup(
        common_speculative_io_adaptive_config cfg, const Lookup & lookup) {
    common_speculative_depth_mode parsed_mode = cfg.depth_mode;
    if (common_speculative_depth_parse_mode_env(lookup("LLAMA_SPEC_DEPTH_MODE"), parsed_mode)) {
        cfg.depth_mode          = parsed_mode;
        cfg.depth_mode_explicit = true;
        cfg.enabled             = (parsed_mode == COMMON_SPEC_DEPTH_MODE_AUTO ||
                                   parsed_mode == COMMON_SPEC_DEPTH_MODE_IO);
    } else if (const char * v = lookup("LLAMA_SPEC_IO_ADAPTIVE"); v != nullptr && *v != '\0') {
        cfg.enabled    = common_runtime_config::parse_bool_env(v, cfg.enabled);
        cfg.depth_mode = cfg.enabled ? COMMON_SPEC_DEPTH_MODE_IO : COMMON_SPEC_DEPTH_MODE_OFF;
    }

    if (const char * v = lookup("LLAMA_SPEC_DEPTH_WIN_CAP"); v != nullptr && *v != '\0') {
        cfg.win_cap_enabled = common_runtime_config::parse_bool_env(v, cfg.win_cap_enabled);
    } else if (const char * lv = lookup("LLAMA_SPEC_IO_ADAPTIVE_WIN_CAP"); lv != nullptr && *lv != '\0') {
        cfg.win_cap_enabled = common_runtime_config::parse_bool_env(lv, cfg.win_cap_enabled);
    }

    int32_t iv = 0;
    if (common_runtime_config::parse_i32_env(lookup("LLAMA_SPEC_DEPTH_MIN"), iv) && iv >= 0) {
        cfg.min_draft = std::clamp<int32_t>(iv, 0, COMMON_SPEC_IO_ADAPTIVE_MAX_K);
    } else if (common_runtime_config::parse_i32_env(lookup("LLAMA_SPEC_IO_ADAPTIVE_MIN"), iv) && iv >= 0) {
        cfg.min_draft = std::clamp<int32_t>(iv, 0, COMMON_SPEC_IO_ADAPTIVE_MAX_K);
    }

    if (common_runtime_config::parse_i32_env(lookup("LLAMA_SPEC_DEPTH_LONG_CTX_KV"), iv) && iv >= 0) {
        cfg.zero_bypass_min_n_kv = std::min<int32_t>(iv, 1 << 24);
    }

    if (common_runtime_config::parse_i32_env(lookup("LLAMA_SPEC_DEPTH_COOLDOWN"), iv) && iv >= 0) {
        cfg.cooldown_steps = std::clamp<int32_t>(iv, 0, 32);
    } else if (common_runtime_config::parse_i32_env(lookup("LLAMA_SPEC_IO_ADAPTIVE_COOLDOWN"), iv) && iv >= 0) {
        cfg.cooldown_steps = std::clamp<int32_t>(iv, 0, 32);
    }

    float fv = 0.0f;
    if (common_runtime_config::parse_f32_env(lookup("LLAMA_SPEC_DEPTH_HYST"), fv) &&
        fv >= 0.0f && fv <= 0.50f) {
        cfg.hysteresis = fv;
    } else if (common_runtime_config::parse_f32_env(lookup("LLAMA_SPEC_IO_ADAPTIVE_HYST"), fv) &&
        fv >= 0.0f && fv <= 0.50f) {
        cfg.hysteresis = fv;
    }

    if (common_runtime_config::parse_f32_env(lookup("LLAMA_SPEC_DEPTH_HIGH_HIT"), fv) &&
        fv >= 0.50f && fv <= 1.0f) {
        cfg.high_hit_bypass = fv;
    } else if (common_runtime_config::parse_f32_env(lookup("LLAMA_SPEC_IO_ADAPTIVE_HIGH_HIT"), fv) &&
        fv >= 0.50f && fv <= 1.0f) {
        cfg.high_hit_bypass = fv;
    }

    if (common_runtime_config::parse_f32_env(lookup("LLAMA_SPEC_DEPTH_MISS_EXP"), fv) &&
        fv >= 0.20f && fv <= 1.50f) {
        cfg.miss_exp = fv;
    } else if (common_runtime_config::parse_f32_env(lookup("LLAMA_SPEC_IO_ADAPTIVE_MISS_EXP"), fv) &&
        fv >= 0.20f && fv <= 1.50f) {
        cfg.miss_exp = fv;
    }
    return cfg;
}

inline common_speculative_io_adaptive_config common_speculative_io_adaptive_apply_env(
        common_speculative_io_adaptive_config cfg) {
    return common_speculative_io_adaptive_apply_lookup(cfg, common_runtime_config::raw_env);
}

struct common_speculative_io_adaptive_observation {
    int32_t k_verified      = 0;     // draft tokens actually verified (m = k_verified + 1 rows)
    int32_t n_accepted      = 0;     // draft tokens accepted in [0, k_verified]
    float   step_ms         = 0.0f;  // wall latency of draft + verify step (ms)
    int64_t d_unique        = 0;     // delta MoE unique expert requests during step
    int64_t d_miss          = 0;     // delta MoE demand expert misses during step
    float   d_io_ms         = 0.0f;  // delta MoE wait/install wall latency (ms)
    int32_t window_width    = 0;     // current decode window slots/layer (0 if bank-only)
    int32_t window_max_rows = 0;     // decode window row capacity limit (0 if no window)
    float   draft_ms        = 0.0f;  // measured draft forward+sample latency (ms; 0 if unavailable / k==0)
    int32_t n_kv            = 0;     // current target KV context length in tokens (0 if unknown)
    int32_t k_planned       = -1;    // planned depth before inner confidence pruning (-1/<=0 => same as k_verified)
    float   pruned_pos_prob = -1.0f; // optional draft prob at first pruned slot j=k_verified in [0,1] (-1 => unknown)
    bool    deterministic   = false; // true for greedy/seeded requests: ignore wall-clock & mutable MoE cache counters
    int32_t n_expert        = 0;     // static target MoE experts per layer (0 if dense/unknown)
    float   window_ratio    = -1.0f; // static window_width / n_expert in [0, 1] (< 0 => derive from window_width/n_expert)
};

struct common_speculative_io_adaptive_stats {
    uint64_t n_plans          = 0;
    uint64_t n_updates        = 0;
    uint64_t n_win_clamps     = 0;
    uint64_t n_contractions   = 0;
    uint64_t n_expansions     = 0;
    uint64_t n_high_hit_keeps = 0;
    uint64_t sum_k_planned    = 0;

    void add_from(const common_speculative_io_adaptive_stats & o) {
        n_plans          += o.n_plans;
        n_updates        += o.n_updates;
        n_win_clamps     += o.n_win_clamps;
        n_contractions   += o.n_contractions;
        n_expansions     += o.n_expansions;
        n_high_hit_keeps += o.n_high_hit_keeps;
        sum_k_planned    += o.sum_k_planned;
    }

    double avg_k_planned() const {
        return n_plans > 0 ? static_cast<double>(sum_k_planned) / static_cast<double>(n_plans) : 0.0;
    }
};

struct common_speculative_io_adaptive_state {
    int32_t k_cur            = -1;     // -1 = uninitialized (follows caller cap on step 0)
    int32_t steps_since_chg  = 0;
    int32_t last_k_cap       = 0;
    int32_t zero_skip_streak = 0;      // consecutive skipped k=0 plans while k_eff_max >= 1
    int32_t zero_probe_fails = 0;      // consecutive 0-accept k=1 probes while k_cur == 0 (backoff to full zero_probe_interval)

    // Online acceptance probability estimators
    float    acc_succ_ema     = 0.65f;
    float    acc_trials_ema   = 1.00f;
    uint32_t acc_samples      = 0;     // count of k_verified > 0 acceptance updates (both single-seq and multi-seq)
    float    p_pos_num[COMMON_SPEC_IO_ADAPTIVE_MAX_K] = {};
    float    p_pos_den[COMMON_SPEC_IO_ADAPTIVE_MAX_K] = {};

    // Online MoE I/O & compute latency estimators
    bool    has_io_sample    = false;
    float   miss1_ema        = 0.0f;   // 1-row equivalent demand misses per step
    float   miss_rate_ema    = 0.0f;   // d_demand_miss / d_unique
    float   t_miss_ema       = 0.65f;  // wall ms per demand expert miss
    float   t_base_ema       = 65.0f;  // 1-row non-I/O compute+RPC latency (ms)
    float   io_frac_ema      = 0.0f;   // d_io_ms / step_ms
    float   t_draft_ms_ema   = 0.0f;   // measured draft forward+sample latency EWMA (ms)
    uint32_t t_draft_cnt     = 0;      // number of valid draft_ms observations
    int32_t last_n_kv        = 0;      // latest observed target KV length (tokens)

    // Direct per-k observed compute-only latency EWMA (step_ms - io_ms).
    // Isolating structural compute dispatch cliffs (e.g. HVX vs HMX row thresholds)
    // from transient cold-cache MoE I/O bursts prevents step-0 UFS spikes from
    // permanently inflating higher-k latency predictions after the window warms up.
    float    obs_comp_ms_ema[COMMON_SPEC_IO_ADAPTIVE_MAX_K + 1] = {};
    uint32_t obs_comp_cnt   [COMMON_SPEC_IO_ADAPTIVE_MAX_K + 1] = {};

    common_speculative_io_adaptive_stats stats;

    void reset() {
        k_cur            = -1;
        steps_since_chg  = 0;
        last_k_cap       = 0;
        zero_skip_streak = 0;
        zero_probe_fails = 0;
        acc_succ_ema    = 0.65f;
        acc_trials_ema  = 1.00f;
        acc_samples     = 0;
        for (int32_t i = 0; i < COMMON_SPEC_IO_ADAPTIVE_MAX_K; ++i) {
            p_pos_num[i] = 0.0f;
            p_pos_den[i] = 0.0f;
        }
        has_io_sample   = false;
        miss1_ema       = 0.0f;
        miss_rate_ema   = 0.0f;
        t_miss_ema      = 0.65f;
        t_base_ema      = 65.0f;
        io_frac_ema     = 0.0f;
        t_draft_ms_ema  = 0.0f;
        t_draft_cnt     = 0;
        last_n_kv       = 0;
        for (int32_t i = 0; i <= COMMON_SPEC_IO_ADAPTIVE_MAX_K; ++i) {
            obs_comp_ms_ema[i] = 0.0f;
            obs_comp_cnt[i]    = 0;
        }
        stats           = {};
    }

    static int32_t compute_win_cap(
            const common_speculative_io_adaptive_config & cfg,
            int32_t caller_n_max,
            int32_t window_width,
            int32_t window_max_rows) {
        const int32_t cap = std::clamp<int32_t>(caller_n_max, 0, COMMON_SPEC_IO_ADAPTIVE_MAX_K);
        if (!cfg.win_cap_enabled || window_width <= 0 || window_max_rows <= 0) {
            return cap;
        }
        // Hard physical invariant: exceeding window_max_rows drops the entire verify batch
        // to cold bank mode regardless of window_width.
        const int32_t k_win = std::max<int32_t>(0, window_max_rows - 1);
        return std::min<int32_t>(cap, k_win);
    }

    float p_geo() const {
        if (acc_trials_ema <= 1e-4f) {
            return 0.65f;
        }
        return std::clamp(acc_succ_ema / acc_trials_ema, 0.05f, 0.96f);
    }

    float predict_eal(int32_t k) const {
        if (k <= 0) {
            return 1.0f;
        }
        const int32_t klim = std::min<int32_t>(k, COMMON_SPEC_IO_ADAPTIVE_MAX_K);
        const float pg = p_geo();
        constexpr float kPriorWeight = 1.25f;
        constexpr float kTailDecay   = 0.92f;
        float eal  = 1.0f;
        float surv = 1.0f;
        int32_t untested_depth = 0;
        for (int32_t j = 0; j < klim; ++j) {
            float p_prior = pg;
            if (p_pos_den[j] < 0.5f) {
                ++untested_depth;
                if (untested_depth > 1) {
                    p_prior *= std::pow(kTailDecay, static_cast<float>(untested_depth - 1));
                }
            } else {
                untested_depth = 0;
            }
            const float pj = std::clamp(
                    (p_pos_num[j] + kPriorWeight * p_prior) / (p_pos_den[j] + kPriorWeight),
                    0.02f, 0.98f);
            surv *= pj;
            eal  += surv;
        }
        return eal;
    }

    float prior_row_compute_frac(
            const common_speculative_io_adaptive_config & cfg,
            int32_t n_kv_hint = 0) const {
        float c_row = cfg.row_compute_frac;
        const int32_t eff_n_kv = std::max(last_n_kv, n_kv_hint);
        if (cfg.zero_bypass_min_n_kv > 0 && eff_n_kv >= cfg.zero_bypass_min_n_kv) {
            // At long context (>= 4K), multi-row KV attention increases marginal per-row verify cost
            // before enough distinct k values have been measured to fit the exact empirical slope.
            const float ctx_scale = std::min(4.0f,
                    static_cast<float>(eff_n_kv) / static_cast<float>(cfg.zero_bypass_min_n_kv));
            c_row = std::max(c_row, cfg.row_compute_frac * (1.0f + 0.75f * ctx_scale));
        }
        return c_row;
    }

    // Fit linear verify-compute model t_verify(k) = t_v0 + slope_ms * k whenever we have
    // measured compute at >= 2 distinct k values (with draft_ms subtracted for k > 0).
    // Returns true if a well-conditioned positive-slope fit is available.
    bool fit_verify_linear_model(
            const common_speculative_io_adaptive_config & cfg,
            float & t_v0_out,
            float & slope_ms_out) const {
        const float tb = std::max(5.0f, t_base_ema);
        const float draft_est = (t_draft_cnt > 0 && t_draft_ms_ema > 0.0f)
                ? t_draft_ms_ema
                : (tb * cfg.draft_overhead_frac);

        float sum_w  = 0.0f;
        float sum_x  = 0.0f;
        float sum_y  = 0.0f;
        float sum_xx = 0.0f;
        float sum_xy = 0.0f;
        int32_t n_pts = 0;

        for (int32_t k = 0; k <= COMMON_SPEC_IO_ADAPTIVE_MAX_K; ++k) {
            if (obs_comp_cnt[k] == 0 || obs_comp_ms_ema[k] < 1.0f) {
                continue;
            }
            const float y = (k == 0)
                    ? obs_comp_ms_ema[0]
                    : std::max(1.0f, obs_comp_ms_ema[k] - draft_est);
            const float x = static_cast<float>(k);
            const float w = std::min(4.0f, static_cast<float>(obs_comp_cnt[k]));
            sum_w  += w;
            sum_x  += w * x;
            sum_y  += w * y;
            sum_xx += w * x * x;
            sum_xy += w * x * y;
            ++n_pts;
        }
        if (n_pts < 2 || sum_w <= 0.0f) {
            return false;
        }
        const float det = sum_w * sum_xx - sum_x * sum_x;
        if (det <= 1e-4f) {
            return false;
        }
        const float slope = (sum_w * sum_xy - sum_x * sum_y) / det;
        const float v0    = (sum_y - slope * sum_x) / sum_w;
        if (!std::isfinite(slope) || !std::isfinite(v0) || slope < 0.0f) {
            return false;
        }
        const float v0_clamped = std::clamp(v0, std::max(5.0f, 0.25f * tb), 2000.0f);
        const float slope_clamped = std::clamp(slope, 0.0f, 0.50f * v0_clamped);
        t_v0_out     = v0_clamped;
        slope_ms_out = slope_clamped;
        return true;
    }

    float estimate_verify_row_cost_frac(
            const common_speculative_io_adaptive_config & cfg,
            int32_t n_kv_hint = 0) const {
        float fit_v0 = 0.0f;
        float fit_slope = 0.0f;
        if (fit_verify_linear_model(cfg, fit_v0, fit_slope) && fit_v0 >= 5.0f) {
            return std::clamp(fit_slope / fit_v0, 0.0f, 0.50f);
        }
        return std::clamp(prior_row_compute_frac(cfg, n_kv_hint), 0.0f, 0.50f);
    }

    // Marginal verify cost per extra row INCLUDING MoE Flash I/O miss scaling:
    //   c_total_frac = (c_comp_ms + d/dk[miss1 * (k+1)^gamma * t_miss]) / (t_v0 + miss1 * t_miss)
    // Evaluated at the active verify depth so N-gram EV length selection matches io_adapt's
    // total-latency model when MoE Flash I/O misses contribute meaningfully to verify cost.
    float estimate_total_verify_row_cost_frac(
            const common_speculative_io_adaptive_config & cfg,
            int32_t n_kv_hint = 0) const {
        float fit_v0 = 0.0f;
        float fit_slope = 0.0f;
        const bool have_fit = fit_verify_linear_model(cfg, fit_v0, fit_slope) && fit_v0 >= 5.0f;
        const float v0_ms = have_fit ? fit_v0 : std::max(5.0f, t_base_ema);
        const float comp_slope_ms = have_fit
                ? fit_slope
                : (v0_ms * prior_row_compute_frac(cfg, n_kv_hint));
        if (!has_io_sample || miss1_ema <= 0.1f) {
            return std::clamp(comp_slope_ms / v0_ms, 0.0f, 0.50f);
        }
        const float tm = std::clamp(t_miss_ema, 0.05f, 8.0f);
        const float io_1_ms = miss1_ema * tm;
        const float ref_k = static_cast<float>(std::clamp<int32_t>(k_cur > 0 ? k_cur : 4, 1, COMMON_SPEC_IO_ADAPTIVE_MAX_K));
        const float io_slope_ms = cfg.miss_exp * miss1_ema * std::pow(ref_k + 1.0f, cfg.miss_exp - 1.0f) * tm;
        const float base_tot_ms = std::max(5.0f, v0_ms + io_1_ms);
        return std::clamp((comp_slope_ms + io_slope_ms) / base_tot_ms, 0.0f, 0.65f);
    }

    bool compute_inflation_detected(
            const common_speculative_io_adaptive_config & cfg,
            int32_t k_eff_max) const {
        if (t_draft_cnt > 0 && t_base_ema >= 5.0f &&
            t_draft_ms_ema > t_base_ema * std::max(0.20f, cfg.draft_overhead_frac * 1.5f)) {
            return true;
        }
        if (obs_comp_cnt[0] > 0 && obs_comp_ms_ema[0] >= 5.0f && k_eff_max > 0) {
            if (predict_tps(cfg, 0) >= predict_tps(cfg, k_eff_max)) {
                return true;
            }
        }
        float fit_v0 = 0.0f;
        float fit_slope = 0.0f;
        if (fit_verify_linear_model(cfg, fit_v0, fit_slope) && fit_v0 >= 5.0f) {
            // Once empirical multi-k compute measurements exist, trust the measured per-row
            // verify slope instead of assuming dense O(N) inflation (e.g. sparse QSA caps
            // attention at 2048 tokens so 8K-16K contexts have ~6%/row verify cost, whereas
            // dense 16K attention has >= 15-22%/row).
            return (fit_slope / fit_v0) >= 0.12f;
        }
        if (cfg.zero_bypass_min_n_kv > 0 && last_n_kv >= cfg.zero_bypass_min_n_kv) {
            return true;
        }
        if (k_eff_max > 0 && obs_comp_cnt[k_eff_max] > 0 && t_base_ema >= 5.0f) {
            const float eff_draft_frac = (t_draft_cnt > 0 && t_draft_ms_ema > 0.0f)
                    ? std::clamp(t_draft_ms_ema / t_base_ema, 0.0f, 1.0f)
                    : cfg.draft_overhead_frac;
            const float nom_comp = t_base_ema * (1.0f
                    + prior_row_compute_frac(cfg) * static_cast<float>(k_eff_max)
                    + std::max(cfg.draft_overhead_frac, eff_draft_frac));
            if (obs_comp_ms_ema[k_eff_max] > nom_comp * 1.25f) {
                return true;
            }
        }
        return false;
    }

    int32_t effective_min_draft(
            const common_speculative_io_adaptive_config & cfg,
            int32_t k_eff_max) const {
        if (k_eff_max <= 0) {
            return 0;
        }
        const int32_t base_lo = std::min<int32_t>(std::max<int32_t>(0, cfg.min_draft), k_eff_max);
        if (base_lo == 0) {
            return 0;
        }
        // Allow contracting to k=0 (nospec bypass with periodic zero_probe_interval recovery)
        // when at long context, when compute/draft inflation is detected, or when acceptance
        // collapses below breakeven. When draft is cheap (t_dft / t_base < 0.12) and compute
        // is not inflated, tighten the p_geo trigger toward true k=1 breakeven (c_row + d_frac)
        // so transient prose dips at short/mid context (< 4K) do not over-trigger k=0 lock-in.
        const float d_frac = (t_draft_cnt > 0 && t_base_ema >= 5.0f && t_draft_ms_ema > 0.0f)
                ? std::clamp(t_draft_ms_ema / t_base_ema, 0.0f, 1.0f)
                : cfg.draft_overhead_frac;
        const float eff_zero_p_geo = (d_frac < 0.12f)
                ? std::min(cfg.zero_bypass_max_p_geo, std::max(0.12f, prior_row_compute_frac(cfg) + d_frac))
                : cfg.zero_bypass_max_p_geo;
        const bool at_long_ctx = (cfg.zero_bypass_min_n_kv > 0 && last_n_kv >= cfg.zero_bypass_min_n_kv);
        if (at_long_ctx || compute_inflation_detected(cfg, k_eff_max) ||
            (stats.n_updates >= 2 && p_geo() < eff_zero_p_geo)) {
            return 0;
        }
        return base_lo;
    }

    float predict_step_ms(const common_speculative_io_adaptive_config & cfg, int32_t k) const {
        const int32_t kk = std::clamp<int32_t>(k, 0, COMMON_SPEC_IO_ADAPTIVE_MAX_K);
        const float m = static_cast<float>(kk + 1);
        const float tb = std::max(5.0f, t_base_ema);
        const bool have_draft = t_draft_cnt > 0 && t_draft_ms_ema > 0.0f;
        const float draft_ms  = have_draft ? t_draft_ms_ema : (tb * cfg.draft_overhead_frac);

        float t_comp = 0.0f;
        float fit_v0 = 0.0f;
        float fit_slope = 0.0f;
        if (fit_verify_linear_model(cfg, fit_v0, fit_slope)) {
            t_comp = fit_v0 + fit_slope * static_cast<float>(kk) + (kk > 0 ? draft_ms : 0.0f);
        } else {
            const float c_row = prior_row_compute_frac(cfg);
            t_comp = tb * (1.0f + c_row * static_cast<float>(kk)) + (kk > 0 ? draft_ms : 0.0f);
        }

        const uint32_t cnt = obs_comp_cnt[kk];
        if (cnt > 0 && obs_comp_ms_ema[kk] >= 1.0f) {
            const float w = std::min(0.85f, static_cast<float>(cnt) / static_cast<float>(cnt + 1u));
            t_comp = std::max(1.0f, (1.0f - w) * t_comp + w * obs_comp_ms_ema[kk]);
        }
        const float t_io = std::max(0.0f, miss1_ema)
                * std::pow(m, cfg.miss_exp)
                * std::clamp(t_miss_ema, 0.05f, 8.0f);
        return std::max(1.0f, t_comp + t_io);
    }

    float predict_tps(const common_speculative_io_adaptive_config & cfg, int32_t k) const {
        return predict_eal(k) / predict_step_ms(cfg, k);
    }

    int32_t plan_k(
            const common_speculative_io_adaptive_config & cfg,
            int32_t caller_n_max,
            int32_t window_width,
            int32_t window_max_rows) {
        const int32_t cap_raw = std::clamp<int32_t>(caller_n_max, 0, COMMON_SPEC_IO_ADAPTIVE_MAX_K);
        if (!cfg.enabled || cap_raw <= 0) {
            return cap_raw;
        }

        const int32_t k_eff_max = compute_win_cap(cfg, cap_raw, window_width, window_max_rows);
        if (k_eff_max < cap_raw) {
            ++stats.n_win_clamps;
        }
        last_k_cap = k_eff_max;

        int32_t k_out = k_eff_max;
        if (k_eff_max == 0) {
            k_out = 0;
            zero_skip_streak = 0;
        } else if (k_cur >= 0) {
            const int32_t k_lo = effective_min_draft(cfg, k_eff_max);
            k_out = std::clamp<int32_t>(k_cur, k_lo, k_eff_max);
            if (k_out == 0) {
                // Prevent permanent k=0 lock-in when k=0 is active by periodically probing k=1
                // so observe() can re-sample acceptance and recover upward on regime shifts.
                // When draft overhead and I/O fraction are modest, probe after half the interval
                // on the first blackout (8 steps) and back off to full zero_probe_interval (16)
                // after any 0-accept probe so transient prose dips do not stall for 40+ steps.
                const float d_frac_probe = (t_draft_cnt > 0 && t_base_ema >= 5.0f && t_draft_ms_ema > 0.0f)
                        ? std::clamp(t_draft_ms_ema / t_base_ema, 0.0f, 1.0f)
                        : cfg.draft_overhead_frac;
                const bool fast_first_probe = (zero_probe_fails == 0) &&
                        (d_frac_probe < 0.15f) && (io_frac_ema <= 0.30f);
                const int32_t base_iv  = std::max<int32_t>(1, cfg.zero_probe_interval);
                const int32_t probe_iv = fast_first_probe ? std::max<int32_t>(1, base_iv / 2) : base_iv;
                ++zero_skip_streak;
                if (zero_skip_streak >= probe_iv) {
                    zero_skip_streak = 0;
                    k_out = 1;
                }
            } else {
                zero_skip_streak = 0;
            }
        } else {
            // Cold start: start at window-safe ceiling so step 0 never hits the bank-mode cliff.
            k_cur = k_eff_max;
            k_out = k_eff_max;
            zero_skip_streak = 0;
        }

        ++stats.n_plans;
        stats.sum_k_planned += static_cast<uint64_t>(std::max<int32_t>(0, k_out));
        return k_out;
    }

    // Lightweight acceptance-only update (used both internally by observe() and directly
    // for multi-seq / non-MoE sequences so per-seq p_geo EMA remains live for bypass_p_geo).
    void observe_acceptance_only(
            int32_t k_verified,
            int32_t n_accepted,
            int32_t k_planned = -1,
            float   pruned_pos_prob = -1.0f) {
        const int32_t kv = std::clamp<int32_t>(k_verified, 0, COMMON_SPEC_IO_ADAPTIVE_MAX_K);
        if (kv <= 0) {
            return;
        }
        const int32_t na         = std::clamp<int32_t>(n_accepted, 0, kv);
        const int32_t kp         = (k_planned > 0) ? std::clamp<int32_t>(k_planned, 0, COMMON_SPEC_IO_ADAPTIVE_MAX_K) : kv;
        const bool    was_pruned = (kp > kv);
        const int32_t trials     = std::min<int32_t>(na + 1, kv);
        if (k_cur == 0) {
            if (na == 0) {
                ++zero_probe_fails;
            } else {
                zero_probe_fails = 0;
            }
        }
        // If inner confidence pruning truncated k_planned -> kv and all kv verified tokens were
        // accepted (na == kv), record a soft boundary observation at slot kv using the draft's
        // cutoff probability (or conservative 0.20 fallback). This prevents survivor bias where
        // p_pos[kv..] and p_geo() only see easy high-confidence steps that were not pruned.
        const bool add_pruned_boundary = was_pruned && (na == kv) && (kv < COMMON_SPEC_IO_ADAPTIVE_MAX_K);
        const float p_cut = (std::isfinite(pruned_pos_prob) &&
                             pruned_pos_prob >= 0.0f && pruned_pos_prob <= 1.0f)
                ? pruned_pos_prob
                : 0.20f;
        const float eff_trials = static_cast<float>(trials) + (add_pruned_boundary ? 1.0f : 0.0f);
        const float eff_succ   = static_cast<float>(na)     + (add_pruned_boundary ? p_cut : 0.0f);

        // When probing k=1 after a k=0 bypass streak, many tokens elapsed since the last
        // acceptance sample, so decay stale acceptance history faster for prompt recovery.
        // When actively drafting (k_cur != 0), use constant-ESS per-trial exponential decay
        // (0.92^trials -> ~12.5 effective trials regardless of k) so k=1 prose does not
        // suffer 5x higher p_geo variance than k=5 and oscillate into k=0 blackouts.
        const float acc_decay = (k_cur == 0)
                ? 0.65f
                : std::pow(0.92f, eff_trials);
        acc_succ_ema   = acc_decay * acc_succ_ema   + eff_succ;
        acc_trials_ema = acc_decay * acc_trials_ema + eff_trials;
        ++acc_samples;

        const float pg_now = p_geo();
        // Decay tested and pruned-tail positions quickly (~8 steps); decay unreached outer
        // positions slowly unless p_geo surged or we are probing from k=0.
        const float untested_decay = (k_cur == 0) ? 0.65f : ((pg_now >= 0.72f) ? 0.75f : 0.96f);
        const int32_t decay_limit = was_pruned ? kp : kv;
        for (int32_t j = 0; j < COMMON_SPEC_IO_ADAPTIVE_MAX_K; ++j) {
            const float d = (j < decay_limit) ? 0.88f : untested_decay;
            p_pos_num[j] *= d;
            p_pos_den[j] *= d;
        }
        const int32_t n_tested = std::min<int32_t>(na + 1, kv);
        for (int32_t j = 0; j < n_tested; ++j) {
            if (j < na) {
                p_pos_num[j] += 1.0f;
            }
            p_pos_den[j] += 1.0f;
        }
        if (add_pruned_boundary) {
            p_pos_num[kv] += p_cut;
            p_pos_den[kv] += 1.0f;
        }
    }

    static float resolve_window_ratio(const common_speculative_io_adaptive_observation & obs) {
        if (std::isfinite(obs.window_ratio) && obs.window_ratio >= 0.0f) {
            return std::clamp(obs.window_ratio, 0.0f, 1.0f);
        }
        if (obs.n_expert > 0 && obs.window_width >= 0) {
            return std::clamp(
                    static_cast<float>(obs.window_width) / static_cast<float>(obs.n_expert),
                    0.0f, 1.0f);
        }
        return -1.0f;
    }

    static float static_miss_rate_prior(float win_ratio) {
        if (!std::isfinite(win_ratio) || win_ratio < 0.0f || win_ratio >= 1.0f) {
            return 0.0f;
        }
        // Calibrated Zipf MoE residency miss-rate prior for deterministic mode:
        //   W=48/256 (0.188) -> 17.7% miss (82.3% hit, miss1=46.0 -> k bounded <=2)
        //   W=64/256 (0.250) -> 11.9% miss (88.1% hit, miss1=30.8 -> k bounded <=2)
        //   W=100/256 (0.391) -> 4.2% miss (95.8% hit, io_frac=9.8% -> high_hit_bypass)
        //   W=108/256 (0.422) -> 3.2% miss (96.8% hit, matches real 96.5-98.4%)
        //   W=128/256 (0.500) -> 1.6% miss (98.4% hit)
        const float rem = std::clamp(1.0f - win_ratio, 0.0f, 1.0f);
        return std::clamp(0.50f * std::pow(rem, 5.0f), 0.0f, 0.95f);
    }

    void observe(
            const common_speculative_io_adaptive_config & cfg,
            const common_speculative_io_adaptive_observation & obs,
            int32_t caller_n_max) {
        if (!cfg.enabled || caller_n_max <= 0) {
            return;
        }

        if (obs.n_kv > 0) {
            last_n_kv = obs.n_kv;
        }

        const int32_t k_eff_max = compute_win_cap(cfg, caller_n_max, obs.window_width, obs.window_max_rows);
        if (k_cur < 0) {
            k_cur = k_eff_max;
        }

        // 1. Update acceptance estimators (censored-geometric + per-position conditional survival).
        const int32_t kv = std::clamp<int32_t>(obs.k_verified, 0, COMMON_SPEC_IO_ADAPTIVE_MAX_K);
        const bool was_pruned = (obs.k_planned > 0 && kv > 0 && kv < obs.k_planned);
        if (kv > 0) {
            observe_acceptance_only(kv, obs.n_accepted, obs.k_planned, obs.pruned_pos_prob);
        }

        // 2. Update MoE I/O & compute latency EWMAs.
        // In deterministic mode (greedy/seeded requests unless LLAMA_SPEC_DEPTH_MODE=io was
        // explicitly requested), never feed wall-clock latency or mutable cross-request MoE
        // slot-cache miss counters into depth selection so repeated requests choose identical
        // verify batch sizes B = k + 1. Instead, derive a purely static Zipf-like residency
        // prior from window_ratio = window_width / n_expert so low-W MoE runs (e.g. W=32..64)
        // never falsely trigger high_hit_bypass and inflate UFS misses, while realistic warm
        // windows (W >= 100/256, ~96%+ hit rate) and dense runs retain full k_max.
        const bool det_mode = obs.deterministic &&
                !(cfg.depth_mode_explicit && cfg.depth_mode == COMMON_SPEC_DEPTH_MODE_IO);
        if (det_mode) {
            const float win_ratio = resolve_window_ratio(obs);
            if (win_ratio >= 0.0f && win_ratio < 1.0f) {
                const float static_mr    = static_miss_rate_prior(win_ratio);
                const float static_miss1 = 260.0f * static_mr;
                const float static_io1   = static_miss1 * 0.65f;
                miss_rate_ema = static_mr;
                miss1_ema     = static_miss1;
                t_miss_ema    = 0.65f;
                t_base_ema    = 65.0f;
                io_frac_ema   = std::clamp(static_io1 / (t_base_ema + static_io1), 0.0f, 0.95f);
            } else {
                miss_rate_ema = 0.0f;
                miss1_ema     = 0.0f;
                t_miss_ema    = 0.65f;
                t_base_ema    = 65.0f;
                io_frac_ema   = 0.0f;
            }
            t_draft_ms_ema = 0.0f;
            t_draft_cnt    = 0;
            for (int32_t i = 0; i <= COMMON_SPEC_IO_ADAPTIVE_MAX_K; ++i) {
                obs_comp_ms_ema[i] = 0.0f;
                obs_comp_cnt[i]    = 0;
            }
            has_io_sample = true;
        } else {
            const float m = static_cast<float>(kv + 1);
            const float alpha = std::clamp(cfg.ema_alpha, 0.05f, 0.80f);
            const bool valid_moe = obs.d_unique >= 8 && obs.d_miss >= 0;
            const bool valid_ms  = std::isfinite(obs.step_ms) && obs.step_ms >= 2.0f && obs.step_ms <= 10000.0f;
            const float io_ms    = (std::isfinite(obs.d_io_ms) && obs.d_io_ms >= 0.0f) ? obs.d_io_ms : 0.0f;
            const bool valid_draft_ms = kv > 0 && std::isfinite(obs.draft_ms) &&
                    obs.draft_ms >= 0.1f && obs.draft_ms <= 5000.0f;

            if (valid_moe) {
                const float mr = std::clamp(
                        static_cast<float>(obs.d_miss) / static_cast<float>(obs.d_unique), 0.0f, 1.0f);
                const float m1 = static_cast<float>(obs.d_miss) / std::pow(m, cfg.miss_exp);
                // Step 0 immediately after prefill often incurs a 3-7x cold-window miss burst
                // AND/OR one-time HTP decode/draft graph-compile latency spikes. Skip anchoring
                // the I/O and compute EWMAs on extreme step-0 outliers (mr > 35%, compute spike,
                // or draft spike); step 1 always initializes normally even on persistently slow
                // or cold low-RAM configurations.
                const float nom_step0_comp = t_base_ema * (1.0f
                        + prior_row_compute_frac(cfg) * static_cast<float>(kv)
                        + (kv > 0 ? cfg.draft_overhead_frac : 0.0f));
                const float cold_comp_thresh = std::max(140.0f, 1.75f * nom_step0_comp);
                const float cold_draft_thresh = std::max(
                        35.0f, 2.5f * t_base_ema * std::max(0.12f, cfg.draft_overhead_frac));
                const bool cold_comp_step0 = (stats.n_updates == 0) && (
                        (valid_ms && (obs.step_ms - io_ms) > cold_comp_thresh) ||
                        (valid_draft_ms && obs.draft_ms > cold_draft_thresh));
                const bool skip_cold_step0 = (stats.n_updates == 0 && mr > 0.35f) || cold_comp_step0;
                if (!skip_cold_step0) {
                    // Fast re-anchor during early warm-up if misses drop by >2x as the decode
                    // window populates, preventing stale cold-start miss1 from lingering.
                    const bool reanchor = !has_io_sample
                            || (stats.n_updates <= 2 && m1 < 0.5f * miss1_ema);
                    if (reanchor) {
                        miss_rate_ema = mr;
                        miss1_ema     = m1;
                    } else {
                        miss_rate_ema = (1.0f - alpha) * miss_rate_ema + alpha * mr;
                        miss1_ema     = (1.0f - alpha) * miss1_ema     + alpha * m1;
                    }
                    if (obs.d_miss >= 4 && io_ms > 0.1f) {
                        const float tm = std::clamp(io_ms / static_cast<float>(obs.d_miss), 0.05f, 8.0f);
                        t_miss_ema = reanchor ? tm : ((1.0f - alpha) * t_miss_ema + alpha * tm);
                    }
                    if (valid_draft_ms) {
                        const bool draft_reanchor = (t_draft_cnt <= 2u && obs.draft_ms < 0.5f * t_draft_ms_ema);
                        if (t_draft_cnt == 0 || reanchor || draft_reanchor) {
                            t_draft_ms_ema = obs.draft_ms;
                        } else {
                            t_draft_ms_ema = (1.0f - alpha) * t_draft_ms_ema + alpha * obs.draft_ms;
                        }
                        ++t_draft_cnt;
                    }
                    if (valid_ms) {
                        const float io_f = std::clamp(io_ms / obs.step_ms, 0.0f, 0.98f);
                        const float t_comp_raw = obs.step_ms - io_ms;
                        const float t_comp_obs = std::max(5.0f, t_comp_raw);
                        const float c_row = prior_row_compute_frac(cfg);
                        float tb = 0.0f;
                        if (kv == 0) {
                            tb = std::clamp(t_comp_obs, 5.0f, 2000.0f);
                        } else if (valid_draft_ms && obs.draft_ms < t_comp_obs) {
                            const float t_verify_obs = std::max(5.0f, t_comp_obs - obs.draft_ms);
                            const float verify_mult = 1.0f + c_row * static_cast<float>(kv);
                            tb = std::clamp(t_verify_obs / verify_mult, 5.0f, 2000.0f);
                        } else {
                            const float comp_mult = 1.0f
                                    + c_row * static_cast<float>(kv)
                                    + cfg.draft_overhead_frac;
                            tb = std::clamp(t_comp_obs / comp_mult, 5.0f, 2000.0f);
                        }
                        if (reanchor) {
                            io_frac_ema = io_f;
                            t_base_ema  = tb;
                        } else {
                            io_frac_ema = (1.0f - alpha) * io_frac_ema + alpha * io_f;
                            t_base_ema  = (1.0f - alpha) * t_base_ema  + alpha * tb;
                        }
                        // Do not poison obs_comp_ms_ema[kv] when inner pruning truncated k_planned -> kv,
                        // because step_ms paid full k_planned draft latency rather than kv draft latency.
                        if (!was_pruned && t_comp_raw >= 5.0f && kv >= 0 && kv <= COMMON_SPEC_IO_ADAPTIVE_MAX_K) {
                            const bool comp_reanchor = (obs_comp_cnt[kv] <= 2u && t_comp_obs < 0.6f * obs_comp_ms_ema[kv]);
                            if (obs_comp_cnt[kv] == 0 || comp_reanchor) {
                                obs_comp_ms_ema[kv] = t_comp_obs;
                            } else {
                                obs_comp_ms_ema[kv] = (1.0f - alpha) * obs_comp_ms_ema[kv] + alpha * t_comp_obs;
                            }
                            ++obs_comp_cnt[kv];
                        }
                    }
                    has_io_sample = true;
                }
            }
        }

        ++stats.n_updates;
        ++steps_since_chg;

        // Hard safety clamp takes immediate effect regardless of cooldown/warmup.
        if (k_cur > k_eff_max) {
            k_cur = k_eff_max;
            steps_since_chg = 0;
            ++stats.n_contractions;
            return;
        }
        const uint64_t min_warmup = static_cast<uint64_t>(std::max<int32_t>(2, cfg.min_warmup_steps));
        if (k_eff_max == 0 || !has_io_sample || stats.n_updates < min_warmup) {
            return;
        }

        const int32_t k_lo = effective_min_draft(cfg, k_eff_max);

        // 3. High-hit-rate bypass: when MoE cache is DRAM-resident with healthy acceptance
        //    (p_geo >= high_hit_min_p_geo) and no long-context / multi-row compute inflation,
        //    hold full k_eff_max for zero short-context regression.
        //    When acceptance drops (e.g. prose/3K) or compute inflates (e.g. 16K full-attn),
        //    always run the TPS(k) optimizer so k can contract (down to k=0 if nospec wins).
        const float hit_rate = 1.0f - miss_rate_ema;
        const bool healthy_acc   = p_geo() >= cfg.high_hit_min_p_geo;
        const bool comp_inflated = compute_inflation_detected(cfg, k_eff_max);
        int32_t k_best = k_cur;
        bool high_hit_bypass = false;
        if (healthy_acc && !comp_inflated &&
            hit_rate >= cfg.high_hit_bypass &&
            io_frac_ema <= cfg.high_hit_max_io_frac) {
            k_best = k_eff_max;
            high_hit_bypass = true;
            ++stats.n_high_hit_keeps;
        } else {
            float best_tps = -1.0f;
            for (int32_t k = k_lo; k <= k_eff_max; ++k) {
                const float tps = predict_tps(cfg, k);
                if (best_tps < 0.0f || tps > best_tps + 1e-7f) {
                    best_tps = tps;
                    k_best   = k;
                }
            }
        }

        if (k_best == k_cur) {
            return;
        }

        const float tps_cur  = predict_tps(cfg, k_cur);
        const float tps_best = predict_tps(cfg, k_best);
        const float rel_gain = (tps_cur > 1e-7f) ? ((tps_best - tps_cur) / tps_cur) : 0.0f;

        const float d_frac_obs = (t_draft_cnt > 0 && t_base_ema >= 5.0f && t_draft_ms_ema > 0.0f)
                ? std::clamp(t_draft_ms_ema / t_base_ema, 0.0f, 1.0f)
                : cfg.draft_overhead_frac;
        float req_hyst = (k_best > k_cur)
                ? std::min(cfg.hysteresis, std::max(0.0f, cfg.expand_hysteresis))
                : cfg.hysteresis;
        if (k_best == 0 && k_cur == 1 && d_frac_obs < 0.15f &&
            (!comp_inflated || estimate_verify_row_cost_frac(cfg) < 0.18f)) {
            req_hyst = std::max(req_hyst, 0.08f);
        }
        if (!high_hit_bypass && rel_gain < req_hyst) {
            return;
        }

        const uint64_t min_urgent_contr = static_cast<uint64_t>(std::max<int32_t>(0, cfg.min_urgent_contr_steps));
        bool urgent_jump = high_hit_bypass || (rel_gain >= cfg.jump_gain_thresh);
        if (k_best < k_cur && stats.n_updates < min_urgent_contr) {
            urgent_jump = false;
        }
        if (!urgent_jump && steps_since_chg < cfg.cooldown_steps) {
            return;
        }

        const int32_t prev_k = k_cur;
        if (urgent_jump) {
            k_cur = k_best;
        } else {
            k_cur = (k_best > k_cur) ? (k_cur + 1) : (k_cur - 1);
        }
        k_cur = std::clamp<int32_t>(k_cur, k_lo, k_eff_max);
        if (k_cur != prev_k) {
            steps_since_chg = 0;
            if (k_cur > 0) {
                zero_probe_fails = 0;
            }
            if (k_cur < prev_k) {
                ++stats.n_contractions;
            } else {
                ++stats.n_expansions;
            }
        }
    }
};

// Compose authoritative I/O-adaptive length control (io_state) with adapt_cfg's confidence
// pruning thresholds (p_min / p_min_ext / n_base_pos).
//
// When io_adapt is active, io_state is the sole owner of plan.n_max and always receives the
// caller's unshrunk n_max cap (never pre-shrunk by adapt_state.n_cur), avoiding controller
// fights that would otherwise trigger the hard k_cur > k_eff_max safety clamp in observe().
inline common_speculative_step_plan common_speculative_plan_step_io_adaptive(
        const common_speculative_adaptive_config    & adapt_cfg,
        const common_speculative_io_adaptive_config & io_cfg,
        common_speculative_io_adaptive_state        & io_state,
        int32_t caller_n_max,
        float   caller_p_min,
        int32_t window_width,
        int32_t window_max_rows,
        int32_t * out_caller_cap = nullptr) {
    const int32_t lo = std::max<int32_t>(1, adapt_cfg.n_min_adapt);
    const int32_t hi = std::max<int32_t>(lo, adapt_cfg.n_max_cap);
    const int32_t nb = std::clamp(adapt_cfg.n_base > 0 ? adapt_cfg.n_base : hi, lo, hi);
    const int32_t caller_cap = caller_n_max > 0 ? std::min(hi, caller_n_max) : hi;
    if (out_caller_cap != nullptr) {
        *out_caller_cap = caller_cap;
    }

    common_speculative_step_plan plan{};
    plan.n_max = io_state.plan_k(io_cfg, caller_cap, window_width, window_max_rows);
    float step_p = adapt_cfg.p_min_base;
    // Re-enable low-acceptance confidence pruning when smoothed acceptance p_geo() falls below
    // p_min_low_p_geo (default 0.45) so dead-tail drafts don't force extra HMX verify Q-blocks.
    if (io_cfg.enabled &&
        io_state.stats.n_updates >= 2 &&
        io_state.p_geo() < io_cfg.p_min_low_p_geo &&
        adapt_cfg.p_min_low > step_p) {
        step_p = adapt_cfg.p_min_low;
    }
    plan.p_min = caller_p_min >= 0.0f ? std::max(step_p, caller_p_min) : step_p;
    if (adapt_cfg.enabled) {
        plan.n_base_pos = nb;
        plan.p_min_ext  = (plan.n_max > nb && adapt_cfg.p_min_ext > 0.0f)
                ? std::max(plan.p_min, adapt_cfg.p_min_ext)
                : 0.0f;
    } else {
        plan.n_base_pos = plan.n_max;
        plan.p_min_ext  = 0.0f;
    }
    return plan;
}

