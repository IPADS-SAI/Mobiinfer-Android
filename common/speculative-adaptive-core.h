#pragma once

#include "common-runtime-config.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

// Dynamic adaptive speculative length & confidence controller for DFlash2 / DSpark.
// Pure policy logic with zero external dependencies so it can be host unit-tested directly.
//
// Invariant:
//   - Only controls draft length (n_max) and confidence pruning thresholds (p_min / p_min_ext).
//   - Never alters target verification or greedy sampling; output remains 100% mathematically lossless.
struct common_speculative_adaptive_config {
    bool    enabled     = false;
    int32_t n_base      = 5;      // nominal starting draft length
    int32_t n_min_adapt = 3;      // contraction floor on low-acceptance stretches (full budget)
    int32_t n_max_cap   = 6;      // expansion ceiling on high-confidence streaks
    float   p_min_base  = 0.0f;   // static baseline confidence cutoff
    float   p_min_low   = 0.20f;  // confidence cutoff when contracted on low-acceptance prose
    float   p_min_ext   = 0.45f;  // cumulative confidence cutoff for extension positions > n_base
};

struct common_speculative_step_plan {
    int32_t n_max      = 0;     // effective draft tokens to request this step
    float   p_min      = 0.0f;  // base confidence cutoff for positions <= n_base_pos
    float   p_min_ext  = 0.0f;  // stricter cumulative cutoff for extension positions > n_base_pos
    int32_t n_base_pos = 0;     // 1-based position boundary after which p_min_ext applies
};

struct common_speculative_adaptive_state {
    int32_t n_cur           = 0;
    float   acc_ema         = 0.55f;
    int32_t hi_streak       = 0;
    int32_t lo_streak       = 0;
    int32_t last_n_verified = 0;
    int32_t n_expansions    = 0;
    int32_t n_contractions  = 0;

    void reset(const common_speculative_adaptive_config & cfg) {
        const int32_t lo = std::max<int32_t>(1, cfg.n_min_adapt);
        const int32_t hi = std::max<int32_t>(lo, cfg.n_max_cap);
        n_cur           = std::clamp(cfg.n_base > 0 ? cfg.n_base : hi, lo, hi);
        acc_ema         = 0.55f;
        hi_streak       = 0;
        lo_streak       = 0;
        last_n_verified = 0;
        n_expansions    = 0;
        n_contractions  = 0;
    }

    void on_verified(int32_t n_verified) {
        last_n_verified = std::max<int32_t>(0, n_verified);
    }

    void on_accept(const common_speculative_adaptive_config & cfg, int32_t n_verified, int32_t n_accepted) {
        if (!cfg.enabled) {
            return;
        }
        const int32_t nv = n_verified > 0 ? n_verified : last_n_verified;
        last_n_verified = 0;
        if (nv <= 0) {
            return;
        }

        const int32_t lo = std::max<int32_t>(1, cfg.n_min_adapt);
        const int32_t hi = std::max<int32_t>(lo, cfg.n_max_cap);
        const int32_t nb = std::clamp(cfg.n_base > 0 ? cfg.n_base : hi, lo, hi);
        if (n_cur <= 0) {
            n_cur = nb;
        }

        const int32_t a = std::clamp(n_accepted, 0, nv);
        const float ratio = (float) a / (float) nv;
        acc_ema = 0.65f * acc_ema + 0.35f * ratio;

        const bool high_hit = (a == nv) || (nv >= 4 && a >= nv - 1);
        const bool low_hit  = (a == 0)  || (nv >= 3 && a <= 1);

        if (high_hit) {
            ++hi_streak;
            lo_streak = 0;
            // Full acceptance of >= 3 drafted tokens expands promptly; near-full expands after 2-step streak.
            if (hi_streak >= 2 || (a == nv && (nv >= 3 || acc_ema >= 0.72f))) {
                if (n_cur < hi) {
                    ++n_cur;
                    ++n_expansions;
                }
                hi_streak = 0;
            }
        } else if (low_hit) {
            ++lo_streak;
            hi_streak = 0;
            // Require smoothed acceptance EMA to genuinely dip before contracting so a single
            // isolated miss during a high-acceptance code/JSON streak does not thrash n_cur.
            if ((lo_streak >= 2 && acc_ema < 0.52f) || (a == 0 && acc_ema <= 0.38f)) {
                if (n_cur > lo) {
                    --n_cur;
                    ++n_contractions;
                }
                lo_streak = 0;
            }
        } else {
            hi_streak = 0;
            lo_streak = 0;
            // Smoothly recover back toward n_base once acceptance stabilizes above moderate.
            if (n_cur < nb && acc_ema >= 0.60f) {
                ++n_cur;
                ++n_expansions;
            }
        }

        n_cur = std::clamp(n_cur, lo, hi);
    }

    common_speculative_step_plan plan_step(
            const common_speculative_adaptive_config & cfg,
            int32_t caller_n_max,
            float   caller_p_min,
            int32_t eff_window_slots,
            bool    window_pressure_shrunk = false) const {
        common_speculative_step_plan plan{};
        const int32_t lo = std::max<int32_t>(1, cfg.n_min_adapt);
        const int32_t hi = std::max<int32_t>(lo, cfg.n_max_cap);
        const int32_t nb = std::clamp(cfg.n_base > 0 ? cfg.n_base : hi, lo, hi);

        if (!cfg.enabled) {
            plan.n_max      = caller_n_max > 0 ? std::min(hi, caller_n_max) : hi;
            plan.p_min      = caller_p_min >= 0.0f ? std::max(cfg.p_min_base, caller_p_min) : cfg.p_min_base;
            plan.p_min_ext  = 0.0f;
            plan.n_base_pos = plan.n_max;
            return plan;
        }

        int32_t win_cap = hi;
        float   win_p_min = 0.0f;
        bool    win_clamped = false;
        if (eff_window_slots > 0 && eff_window_slots <= 64) {
            win_cap     = std::min<int32_t>(hi, 2);
            win_p_min   = 0.35f;
            win_clamped = true;
        } else if (window_pressure_shrunk && eff_window_slots > 0 && eff_window_slots <= 96) {
            win_cap     = std::min<int32_t>(hi, 3);
            win_p_min   = 0.30f;
            win_clamped = true;
        }

        const int32_t cur = n_cur > 0 ? n_cur : nb;
        int32_t step_n = std::clamp(cur, lo, std::max(lo, win_cap));
        if (win_clamped) {
            step_n = std::min(step_n, win_cap);
        }
        if (caller_n_max > 0) {
            step_n = std::min(step_n, caller_n_max);
        }
        step_n = std::max<int32_t>(1, step_n);

        float step_p = cfg.p_min_base;
        // When contracted on low-acceptance prose, activate cumulative confidence pruning
        // so low-confidence tail drafts don't waste verify rows or cause cold MoE misses.
        if (cur <= lo + 1 && acc_ema < 0.42f && cfg.p_min_low > step_p) {
            step_p = cfg.p_min_low;
        }
        if (win_p_min > step_p) {
            step_p = win_p_min;
        }
        if (caller_p_min >= 0.0f && caller_p_min > step_p) {
            step_p = caller_p_min;
        }

        plan.n_max      = step_n;
        plan.p_min      = step_p;
        plan.n_base_pos = nb;
        plan.p_min_ext  = (step_n > nb && cfg.p_min_ext > 0.0f) ? std::max(step_p, cfg.p_min_ext) : 0.0f;
        return plan;
    }
};

// -----------------------------------------------------------------------------
// Intra-step Entropy / Confidence-Adaptive Verification Length Controller
// -----------------------------------------------------------------------------
//
// Given a candidate draft chain of length K <= n_max and per-position conditional
// (or pre-multiplied cumulative) survival probabilities p_1..p_K from DFlash2 / DSpark:
//   S_j      = prod_{i=1..j} p_i              (joint survival probability of prefix 1..j)
//   EAL(k)   = 1 + sum_{j=1..k} S_j           (expected committed tokens per step)
//   U(k)     = EAL(k) / (1 + alpha * k)       (expected net token throughput per verify cost)
//
// Because S_j is monotonically non-increasing, U(k) is discrete unimodal in k, so an
// O(K) stack-only scan (< 1 us, zero heap allocation) finds the exact global optimum
// k* in [min_draft, n_max] (optionally restricted to a discrete verify-row bucket mask,
// e.g. m in {2,3,4,6} <-> k in {1,2,3,5}).
//
// Key invariants:
//   - Strictly shrinks only: 0 <= k_selected <= min(n_probs, n_max). Never exceeds n_max,
//     preserving q4_fused_verify and FP16 GDN rolling-snapshot fast paths.
//   - Corrupted / non-finite / out-of-range probabilities fall back safely to full k_cap.
//   - Default OFF (enable via LLAMA_SPEC_ADAPTIVE_LEN=1).

static constexpr int32_t COMMON_SPEC_ADAPTIVE_LEN_MAX_CAP = 32;

struct common_speculative_adaptive_len_config {
    bool     enabled               = false; // default OFF (enable via LLAMA_SPEC_PRUNE_MODE or LLAMA_SPEC_ADAPTIVE_LEN=1)
    int32_t  min_draft             = 2;     // minimum draft tokens k when candidates exist (m = k+1 >= 3)
    int32_t  max_draft             = 0;     // optional ceiling <= caller n_max (0 = follow caller n_max)
    float    p_surv_min            = 0.08f; // hard cumulative survival probability floor for positions > min_draft
    float    row_cost_ratio        = 0.10f; // marginal per-row verify cost ratio alpha = c_row / T_0
    float    temp                  = 1.0f;  // optional calibration exponent (1.0 = identity)
    uint32_t allowed_k_mask        = 0;     // optional bitmask of allowed draft counts k (bit k => m=k+1); 0 = all
    float    bypass_p_geo          = 0.0f;  // LLAMA_SPEC_PRUNE_BYPASS_P_GEO (0 = disabled)
    bool     row_cost_explicit     = false; // true when row_cost_ratio was explicitly configured via env
    bool     couple_outer_row_cost = false; // true in unified auto/utility mode to couple row_cost with Outer io_adapt

    int32_t effective_max_draft(int32_t caller_n_max) const {
        if (caller_n_max <= 0) {
            return 0;
        }
        int32_t cap = std::min<int32_t>(caller_n_max, COMMON_SPEC_ADAPTIVE_LEN_MAX_CAP);
        if (max_draft > 0) {
            cap = std::min<int32_t>(cap, max_draft);
        }
        return std::max<int32_t>(1, cap);
    }

    int32_t effective_min_draft(int32_t k_cap) const {
        if (k_cap <= 0) {
            return 0;
        }
        return std::clamp<int32_t>(min_draft, 1, k_cap);
    }

    float effective_p_surv_min() const {
        if (!std::isfinite(p_surv_min)) {
            return 0.0f;
        }
        return std::clamp(p_surv_min, 0.0f, 1.0f);
    }

    float effective_row_cost_ratio() const {
        if (!std::isfinite(row_cost_ratio) || row_cost_ratio < 0.0f) {
            return 0.0f;
        }
        return std::min(row_cost_ratio, 2.0f);
    }

    // Equivalent cumulative survival cutoff for single-pass host selector fastpath
    // (llama_dflash_selector_decode_chain_ex), matching the marginal stop condition
    // S_k <= alpha * U(k-1) on high-entropy positions where U(k-1) ~ 1.5.
    float effective_selector_cutoff() const {
        const float p_floor = effective_p_surv_min();
        const float alpha   = effective_row_cost_ratio();
        return std::clamp(std::max(p_floor, 1.5f * alpha), 0.0f, 0.99f);
    }
};

// Parse comma-separated allowed draft counts k (e.g. "1,2,3,5" for verify rows m in {2,3,4,6}).
inline bool common_speculative_adaptive_parse_buckets_env(const char * val, uint32_t & mask_out) {
    if (val == nullptr || *val == '\0') {
        return false;
    }
    uint32_t mask = 0;
    const char * p = val;
    while (*p != '\0') {
        char * end = nullptr;
        const long k = std::strtol(p, &end, 10);
        if (end == p) {
            return false;
        }
        if (k < 1 || k >= COMMON_SPEC_ADAPTIVE_LEN_MAX_CAP) {
            return false;
        }
        mask |= (1u << static_cast<uint32_t>(k));
        if (*end == ',') {
            p = end + 1;
            if (*p == '\0') {
                return false;
            }
        } else if (*end == '\0') {
            break;
        } else {
            return false;
        }
    }
    if (mask == 0) {
        return false;
    }
    mask_out = mask;
    return true;
}

// Overlay optional unified LLAMA_SPEC_PRUNE_* and legacy LLAMA_SPEC_ADAPTIVE_LEN* environment
// variables onto a base config. Precedence: new unified > legacy alias > default.
template <typename Lookup>
inline common_speculative_adaptive_len_config common_speculative_adaptive_len_apply_lookup(
        common_speculative_adaptive_len_config cfg, const Lookup & lookup) {
    bool mode_applied = false;
    if (const char * pm = lookup("LLAMA_SPEC_PRUNE_MODE"); pm != nullptr && *pm != '\0') {
        if (std::strcmp(pm, "auto") == 0 || std::strcmp(pm, "AUTO") == 0 ||
            std::strcmp(pm, "utility") == 0 || std::strcmp(pm, "UTILITY") == 0 ||
            std::strcmp(pm, "util") == 0 || std::strcmp(pm, "UTIL") == 0) {
            cfg.enabled               = true;
            cfg.couple_outer_row_cost = true;
            mode_applied              = true;
        } else if (std::strcmp(pm, "1") == 0 || std::strcmp(pm, "on") == 0 || std::strcmp(pm, "ON") == 0 ||
                   std::strcmp(pm, "true") == 0 || std::strcmp(pm, "TRUE") == 0 ||
                   std::strcmp(pm, "force") == 0 || std::strcmp(pm, "FORCE") == 0 ||
                   std::strcmp(pm, "always") == 0 || std::strcmp(pm, "ALWAYS") == 0 ||
                   std::strcmp(pm, "threshold") == 0 || std::strcmp(pm, "THRESHOLD") == 0) {
            cfg.enabled               = true;
            cfg.couple_outer_row_cost = false;
            mode_applied              = true;
        } else if (std::strcmp(pm, "0") == 0 || std::strcmp(pm, "off") == 0 || std::strcmp(pm, "OFF") == 0 ||
                   std::strcmp(pm, "false") == 0 || std::strcmp(pm, "FALSE") == 0 ||
                   std::strcmp(pm, "never") == 0 || std::strcmp(pm, "NEVER") == 0) {
            cfg.enabled               = false;
            cfg.couple_outer_row_cost = false;
            mode_applied              = true;
        }
    }
    if (!mode_applied) {
        if (const char * v = lookup("LLAMA_SPEC_ADAPTIVE_LEN"); v != nullptr && *v != '\0') {
            cfg.enabled = common_runtime_config::parse_bool_env(v, cfg.enabled);
        }
    }
    int32_t iv = 0;
    if (common_runtime_config::parse_i32_env(lookup("LLAMA_SPEC_PRUNE_MIN_KEEP"), iv) && iv >= 1) {
        cfg.min_draft = std::clamp<int32_t>(iv, 1, COMMON_SPEC_ADAPTIVE_LEN_MAX_CAP);
    } else if (common_runtime_config::parse_i32_env(lookup("LLAMA_SPEC_ADAPTIVE_LEN_MIN"), iv) && iv >= 1) {
        cfg.min_draft = std::clamp<int32_t>(iv, 1, COMMON_SPEC_ADAPTIVE_LEN_MAX_CAP);
    }
    if (common_runtime_config::parse_i32_env(lookup("LLAMA_SPEC_ADAPTIVE_LEN_MAX"), iv) && iv >= 0) {
        cfg.max_draft = std::min<int32_t>(iv, COMMON_SPEC_ADAPTIVE_LEN_MAX_CAP);
    }
    float fv = 0.0f;
    if (common_runtime_config::parse_f32_env(lookup("LLAMA_SPEC_PRUNE_MIN_CUM"), fv) &&
        fv >= 0.0f && fv <= 1.0f) {
        cfg.p_surv_min = fv;
    } else if (common_runtime_config::parse_f32_env(lookup("LLAMA_SPEC_ADAPTIVE_LEN_P_MIN"), fv) &&
        fv >= 0.0f && fv <= 1.0f) {
        cfg.p_surv_min = fv;
    }
    if (common_runtime_config::parse_f32_env(lookup("LLAMA_SPEC_PRUNE_ROW_COST"), fv) &&
        fv >= 0.0f && fv <= 2.0f) {
        cfg.row_cost_ratio    = fv;
        cfg.row_cost_explicit = true;
    } else if (common_runtime_config::parse_f32_env(lookup("LLAMA_SPEC_ADAPTIVE_LEN_ROW_COST"), fv) &&
        fv >= 0.0f && fv <= 2.0f) {
        cfg.row_cost_ratio    = fv;
        cfg.row_cost_explicit = true;
    }
    if (common_runtime_config::parse_f32_env(lookup("LLAMA_SPEC_PRUNE_BYPASS_P_GEO"), fv) &&
        fv >= 0.0f && fv <= 1.0f) {
        cfg.bypass_p_geo = fv;
    }
    if (common_runtime_config::parse_f32_env(lookup("LLAMA_SPEC_ADAPTIVE_LEN_TEMP"), fv) &&
        fv > 1e-3f && fv <= 10.0f) {
        cfg.temp = fv;
    }
    uint32_t mask = 0;
    if (common_speculative_adaptive_parse_buckets_env(lookup("LLAMA_SPEC_ADAPTIVE_LEN_BUCKETS"), mask)) {
        cfg.allowed_k_mask = mask;
    }
    return cfg;
}

inline common_speculative_adaptive_len_config common_speculative_adaptive_len_apply_env(
        common_speculative_adaptive_len_config cfg) {
    return common_speculative_adaptive_len_apply_lookup(cfg, common_runtime_config::raw_env);
}

struct common_speculative_adaptive_len_decision {
    int32_t k_selected       = 0;
    int32_t k_input          = 0;
    float   eal_selected     = 1.0f;
    float   eal_full         = 1.0f;
    float   utility_selected = 1.0f;
    float   cum_surv_at_k    = 1.0f;
    float   pruned_pos_prob  = -1.0f;
    bool    truncated        = false;
    bool    fallback_invalid = false;
};

struct common_speculative_adaptive_len_stats {
    uint64_t n_calls            = 0;
    uint64_t n_truncated        = 0;
    uint64_t n_fallback_invalid = 0;
    uint64_t sum_k_input        = 0;
    uint64_t sum_k_selected     = 0;

    void record(const common_speculative_adaptive_len_decision & d) {
        record(d.k_input, d.k_selected, d.fallback_invalid);
    }

    void record(int32_t k_input, int32_t k_selected, bool fallback_invalid) {
        if (k_input <= 0) {
            return;
        }
        ++n_calls;
        if (k_selected < k_input) {
            ++n_truncated;
        }
        if (fallback_invalid) {
            ++n_fallback_invalid;
        }
        sum_k_input    += static_cast<uint64_t>(k_input);
        sum_k_selected += static_cast<uint64_t>(std::max<int32_t>(0, k_selected));
    }

    double draft_rows_saved_ratio() const {
        if (sum_k_input == 0) {
            return 0.0;
        }
        return static_cast<double>(sum_k_input - sum_k_selected) / static_cast<double>(sum_k_input);
    }

    double avg_k_selected() const {
        return n_calls > 0 ? static_cast<double>(sum_k_selected) / static_cast<double>(n_calls) : 0.0;
    }
};

inline int32_t common_speculative_adaptive_len_snap_down(
        const common_speculative_adaptive_len_config & cfg,
        int32_t k,
        int32_t caller_n_max) {
    if (k <= 0 || caller_n_max <= 0) {
        return 0;
    }
    const int32_t k_cap = std::min<int32_t>(k, cfg.effective_max_draft(caller_n_max));
    if (!cfg.enabled || cfg.allowed_k_mask == 0) {
        return k_cap;
    }
    for (int32_t b = k_cap; b >= 1; --b) {
        if (b < 32 && ((cfg.allowed_k_mask >> static_cast<uint32_t>(b)) & 1u) != 0u) {
            return b;
        }
    }
    return k_cap;
}

// Select optimal draft length k* in [min_draft, min(n_probs, n_max)] maximizing
// U(k) = (1 + sum_{j=1..k} S_j) / (1 + alpha * k) subject to S_j >= p_surv_min
// for positions j > min_draft and optional allowed_k_mask.
inline common_speculative_adaptive_len_decision common_speculative_adaptive_len_select(
        const common_speculative_adaptive_len_config & cfg,
        const float * probs,
        int32_t n_probs,
        int32_t caller_n_max,
        bool probs_are_cumulative = false,
        float obs_p_geo = -1.0f) {
    common_speculative_adaptive_len_decision dec{};
    if (n_probs <= 0 || caller_n_max <= 0) {
        return dec;
    }

    const int32_t k_cap = std::min<int32_t>(n_probs, cfg.effective_max_draft(caller_n_max));
    dec.k_input = k_cap;

    if (!cfg.enabled) {
        dec.k_selected = k_cap;
        return dec;
    }

    if (std::isfinite(cfg.bypass_p_geo) && cfg.bypass_p_geo > 0.0f &&
        std::isfinite(obs_p_geo) && obs_p_geo >= cfg.bypass_p_geo) {
        dec.k_selected = k_cap;
        return dec;
    }

    if (probs == nullptr) {
        dec.k_selected       = k_cap;
        dec.fallback_invalid = true;
        return dec;
    }

    float surv[COMMON_SPEC_ADAPTIVE_LEN_MAX_CAP];
    const bool apply_temp = !probs_are_cumulative &&
                            std::isfinite(cfg.temp) &&
                            cfg.temp > 1e-3f &&
                            std::fabs(cfg.temp - 1.0f) > 1e-5f;
    const float inv_temp = apply_temp ? (1.0f / cfg.temp) : 1.0f;

    float cum = 1.0f;
    for (int32_t i = 0; i < k_cap; ++i) {
        const float raw = probs[i];
        if (!std::isfinite(raw) || raw < -1e-4f || raw > 1.0f + 1e-4f) {
            dec.k_selected       = k_cap;
            dec.fallback_invalid = true;
            return dec;
        }
        float p = std::clamp(raw, 0.0f, 1.0f);
        if (probs_are_cumulative) {
            cum = std::min(cum, p);
        } else {
            if (apply_temp && p > 0.0f && p < 1.0f) {
                p = std::pow(p, inv_temp);
            }
            cum *= p;
        }
        surv[i] = cum;
    }

    const int32_t k_min      = cfg.effective_min_draft(k_cap);
    const float   p_surv_min = cfg.effective_p_surv_min();
    const float   alpha      = cfg.effective_row_cost_ratio();

    float eal_full = 1.0f;
    for (int32_t i = 0; i < k_cap; ++i) {
        eal_full += surv[i];
    }
    dec.eal_full = eal_full;

    int32_t k_elig_max = k_min;
    for (int32_t k = k_min + 1; k <= k_cap; ++k) {
        if (p_surv_min > 0.0f && surv[k - 1] < p_surv_min) {
            break;
        }
        k_elig_max = k;
    }

    auto is_allowed = [&](int32_t k) -> bool {
        if (cfg.allowed_k_mask == 0) {
            return true;
        }
        return k >= 1 && k < 32 && ((cfg.allowed_k_mask >> static_cast<uint32_t>(k)) & 1u) != 0u;
    };

    int32_t best_k    = -1;
    float   best_util = -1.0f;
    float   best_eal  = 1.0f;
    float   eal_run   = 1.0f;

    for (int32_t k = 1; k <= k_elig_max; ++k) {
        eal_run += surv[k - 1];
        if (k < k_min || !is_allowed(k)) {
            continue;
        }
        const float util = eal_run / (1.0f + alpha * static_cast<float>(k));
        if (best_k < 0 || util > best_util + 1e-6f) {
            best_k    = k;
            best_util = util;
            best_eal  = eal_run;
        }
    }

    // If allowed_k_mask excluded every k in [k_min, k_elig_max], pick the highest allowed k <= k_elig_max
    // (or k_elig_max itself if mask has no valid bit <= k_elig_max), guaranteeing 1 <= k_selected <= k_cap.
    if (best_k < 0) {
        best_k = k_elig_max;
        if (cfg.allowed_k_mask != 0) {
            for (int32_t k = k_elig_max; k >= 1; --k) {
                if (is_allowed(k)) {
                    best_k = k;
                    break;
                }
            }
        }
        best_eal = 1.0f;
        for (int32_t j = 0; j < best_k; ++j) {
            best_eal += surv[j];
        }
        best_util = best_eal / (1.0f + alpha * static_cast<float>(best_k));
    }

    dec.k_selected       = best_k;
    dec.eal_selected     = best_eal;
    dec.utility_selected = best_util;
    dec.cum_surv_at_k    = surv[best_k - 1];
    dec.truncated        = (best_k < k_cap);
    if (dec.truncated && best_k >= 0 && best_k < k_cap) {
        if (probs_are_cumulative) {
            const float prev_s = (best_k > 0) ? surv[best_k - 1] : 1.0f;
            dec.pruned_pos_prob = (prev_s > 1e-6f)
                ? std::clamp(surv[best_k] / prev_s, 0.0f, 1.0f)
                : 0.0f;
        } else {
            dec.pruned_pos_prob = std::clamp(probs[best_k], 0.0f, 1.0f);
        }
    }
    return dec;
}

