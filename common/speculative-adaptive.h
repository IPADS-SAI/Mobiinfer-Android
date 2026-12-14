#pragma once

#include <algorithm>
#include <cstdint>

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
