#pragma once

// Residency- and utility-aware adaptive lookahead prefetch depth controller.
//
// Motivation:
//   When MoE decode windows hold a large fraction of experts (e.g. W=208/256,
//   ~81% resident), a static high lookahead depth (e.g. 16) scans deep into
//   low-confidence ranks to fill its per-layer read quota, issuing thousands
//   of low-utility (~20-25% hit) UFS reads per turn that evict hot resident
//   experts, saturate flash queues, and dirty Stage-2 DSP slot tables.
//   Conversely, cold starts, post-long-prefill decode, and small-window
//   devices still rely on deep lookahead prefetch to hide critical-path UFS
//   latency.
//
// This dependency-free controller steps effective lookahead depth along a
// discrete monotonic ladder (e.g. 16 -> 4 -> 0) using sliding-window cache
// hit rate, exact prefetch hit utility, and partial-layer residency, with
// hysteresis deadbands and fast cold-shift / long-prefill recovery.

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace llama_moe {

struct adaptive_lookahead_config {
    bool    enabled            = true;
    int32_t window_steps       = 4;   // sliding window length [2..32]
    int32_t min_residency_pct  = 60;  // min partial-layer residency % to step to 0 (unless self_hit >= 97.5%)
    int32_t down_cooldown      = 4;   // min steps after a transition before stepping down again
    int32_t up_cooldown        = 2;   // min steps after a transition before stepping up
    int32_t up_min_samples     = 2;   // min recent steps needed to trigger recovery step-up
    int32_t prefill_reset_rows = 256; // long prefill token threshold for proactive recovery

    // Step-down thresholds (high -> mid)
    double   trim_hit_rate_pct       = 90.0;
    double   trim_pf_hit_pct         = 42.0;
    double   severe_waste_pf_hit_pct = 28.0;
    uint32_t severe_waste_min_pub    = 16;

    // Step-down thresholds (mid -> 0): gated on true self-sufficient hit rate
    // (excluding prefetch hits) AND low prefetch utility/contribution so we
    // never disable an active high-utility prefetcher or oscillate 4 <-> 0.
    double   zero_self_hit_pct       = 93.5;
    double   zero_pf_hit_cap_pct     = 35.0;
    double   zero_pf_share_cap_pct   = 1.5;
    double   zero_any_res_self_pct   = 97.5;

    // Step-up recovery thresholds (with clean hysteresis deadbands)
    double   up_from_zero_miss_pct   = 8.0;  // hit <= 92% (vs zero_self_hit >= 93.5% -> >= 1.5pp + 2-consec-step guard)
    double   up_to_high_miss_pct     = 16.0; // hit <= 84%
};

struct adaptive_lookahead_sample {
    uint32_t unique_experts  = 0; // total unique experts accessed across partial-resident decode layers
    uint32_t demand_misses   = 0; // total demand misses across those layers
    uint32_t pf_published    = 0; // lookahead prefetches published during this step
    uint32_t pf_used         = 0; // freshly prefetched experts actually consumed by demand
    uint32_t pf_wasted_evict = 0; // freshly prefetched experts evicted without ever being used
    uint32_t residency_num   = 0; // sum of backed decode-window slots across partial-resident layers
    uint32_t residency_den   = 0; // sum of n_expert across partial-resident layers
};

struct adaptive_lookahead_decision {
    bool         changed         = false;
    int32_t      prev_depth      = 0;
    int32_t      new_depth       = 0;
    double       win_hit_pct     = 0.0;
    double       win_self_hit_pct = 0.0;
    double       win_pf_hit_pct  = 0.0;
    double       residency_pct   = 0.0;
    const char * reason          = "steady";
};

class adaptive_lookahead_controller {
public:
    static constexpr size_t kMaxWindow = 32;
    static constexpr size_t kMaxTiers  = 3;

    struct stats {
        int32_t  configured_depth   = 0;
        int32_t  effective_depth    = 0;
        int32_t  n_tiers            = 1;
        std::array<int32_t, kMaxTiers> tier_depths{0, 0, 0};
        std::array<uint64_t, kMaxTiers> steps_at_tier{0, 0, 0};
        uint64_t total_steps        = 0;
        uint64_t transitions_down   = 0;
        uint64_t transitions_up     = 0;
        uint64_t prefill_resets     = 0;
        uint64_t total_pf_published = 0;
        uint64_t total_pf_used      = 0;
        uint64_t total_pf_wasted    = 0;
    };

    adaptive_lookahead_controller() = default;

    void configure(int32_t depth, const adaptive_lookahead_config & config) {
        cfg_ = config;
        cfg_.window_steps      = std::max<int32_t>(2, std::min<int32_t>(cfg_.window_steps, (int32_t) kMaxWindow));
        cfg_.min_residency_pct = std::max<int32_t>(0, std::min<int32_t>(cfg_.min_residency_pct, 100));
        cfg_.down_cooldown     = std::max<int32_t>(1, cfg_.down_cooldown);
        cfg_.up_cooldown       = std::max<int32_t>(1, cfg_.up_cooldown);
        cfg_.up_min_samples    = std::max<int32_t>(1, std::min<int32_t>(cfg_.up_min_samples, cfg_.window_steps));

        configured_depth_ = std::max<int32_t>(0, depth);
        build_tiers(configured_depth_);
        tier_idx_ = 0;
        clear_window();
        steps_since_change_ = 0;

        stats_ = {};
        stats_.configured_depth = configured_depth_;
        stats_.effective_depth  = effective_depth();
        stats_.n_tiers          = n_tiers_;
        stats_.tier_depths      = tiers_;
    }

    bool enabled() const {
        return cfg_.enabled && configured_depth_ > 0 && n_tiers_ > 1;
    }

    int32_t configured_depth() const { return configured_depth_; }

    int32_t effective_depth() const {
        return tiers_[(size_t) tier_idx_];
    }

    int32_t tier_index() const { return tier_idx_; }
    int32_t tier_count() const { return n_tiers_; }

    stats snapshot() const {
        stats out = stats_;
        out.effective_depth = effective_depth();
        return out;
    }

    // Called after a prefill phase completes. Long prefills or prefills that
    // cleared overlapping decode layers proactively restore lookahead so the
    // very first post-prefill decode step hides cold UFS misses; short warm
    // prompts with zero cleared layers preserve the current warm depth (0).
    adaptive_lookahead_decision on_prefill(int32_t prefill_rows, int32_t cleared_decode_layers) {
        adaptive_lookahead_decision dec{};
        dec.prev_depth = effective_depth();
        dec.new_depth  = dec.prev_depth;
        if (!enabled()) {
            return dec;
        }
        const bool severe_clear = cleared_decode_layers >= 4;
        const bool long_prefill = cfg_.prefill_reset_rows > 0 && prefill_rows >= cfg_.prefill_reset_rows;
        if (!severe_clear && !long_prefill) {
            return dec;
        }
        int32_t target_idx = tier_idx_;
        if (severe_clear) {
            target_idx = 0; // full configured depth
        } else if (long_prefill && effective_depth() == 0) {
            // Proactively step up to mid tier (or full if only 2 tiers)
            target_idx = std::max<int32_t>(0, n_tiers_ - 2);
        }
        if (target_idx < tier_idx_) {
            tier_idx_ = target_idx;
            clear_window();
            steps_since_change_ = 0;
            ++stats_.transitions_up;
            ++stats_.prefill_resets;
            stats_.effective_depth = effective_depth();
            dec.changed   = true;
            dec.new_depth = effective_depth();
            dec.reason    = severe_clear ? "prefill_cache_clear" : "long_prefill_rearm";
        }
        return dec;
    }

    adaptive_lookahead_decision observe_decode_step(const adaptive_lookahead_sample & sample) {
        adaptive_lookahead_decision dec{};
        dec.prev_depth = effective_depth();
        dec.new_depth  = dec.prev_depth;

        ++stats_.total_steps;
        ++stats_.steps_at_tier[(size_t) tier_idx_];
        stats_.total_pf_published += sample.pf_published;
        stats_.total_pf_used      += sample.pf_used;
        stats_.total_pf_wasted    += sample.pf_wasted_evict;

        if (!enabled() || sample.unique_experts == 0) {
            return dec;
        }

        push_sample(sample);
        ++steps_since_change_;

        const double residency_pct = sample.residency_den > 0
            ? (100.0 * (double) sample.residency_num / (double) sample.residency_den)
            : 0.0;
        dec.residency_pct = residency_pct;

        // 1. Check fast cold-shift / miss-spike recovery (step UP).
        // Require up_min_samples consecutive steps above the step-up miss
        // threshold so a single-step outlier never triggers a spurious flip.
        if (tier_idx_ > 0 &&
            win_count_ >= (size_t) cfg_.up_min_samples &&
            steps_since_change_ >= cfg_.up_cooldown) {
            const bool from_zero = (effective_depth() == 0);
            const double up_thresh = from_zero ? cfg_.up_from_zero_miss_pct : cfg_.up_to_high_miss_pct;
            uint64_t recent_unique = 0;
            uint64_t recent_misses = 0;
            bool all_above = true;
            const size_t n_recent = (size_t) cfg_.up_min_samples;
            for (size_t i = 0; i < n_recent; ++i) {
                const auto & s = recent_sample(i);
                const double step_miss_pct = s.unique_experts > 0
                    ? (100.0 * (double) s.demand_misses / (double) s.unique_experts)
                    : 0.0;
                if (step_miss_pct < up_thresh) {
                    all_above = false;
                    break;
                }
                recent_unique += s.unique_experts;
                recent_misses += s.demand_misses;
            }
            if (all_above && recent_unique > 0) {
                const double miss_pct = 100.0 * (double) recent_misses / (double) recent_unique;
                dec.win_hit_pct = 100.0 - miss_pct;
                --tier_idx_;
                clear_window();
                steps_since_change_ = 0;
                ++stats_.transitions_up;
                stats_.effective_depth = effective_depth();
                dec.changed   = true;
                dec.new_depth = effective_depth();
                dec.reason    = from_zero ? "miss_spike_from_zero" : "miss_spike_to_high";
                return dec;
            }
        }

        // 2. Check steady-state step-down over full sliding window
        if (tier_idx_ + 1 >= n_tiers_ ||
            win_count_ < (size_t) cfg_.window_steps ||
            steps_since_change_ < cfg_.down_cooldown) {
            return dec;
        }

        uint64_t sum_unique = 0;
        uint64_t sum_misses = 0;
        uint64_t sum_pf_pub = 0;
        uint64_t sum_pf_use = 0;
        for (size_t i = 0; i < win_count_; ++i) {
            const auto & s = recent_sample(i);
            sum_unique += s.unique_experts;
            sum_misses += s.demand_misses;
            sum_pf_pub += s.pf_published;
            sum_pf_use += s.pf_used;
        }
        if (sum_unique == 0) {
            return dec;
        }

        const double hit_pct    = 100.0 * (double) (sum_unique > sum_misses ? (sum_unique - sum_misses) : 0) / (double) sum_unique;
        const uint64_t non_self = sum_misses + sum_pf_use;
        const double self_hit_pct = 100.0 * (double) (sum_unique > non_self ? (sum_unique - non_self) : 0) / (double) sum_unique;
        const double pf_hit_pct = sum_pf_pub > 0 ? (100.0 * (double) std::min(sum_pf_use, sum_pf_pub) / (double) sum_pf_pub) : 0.0;
        const double pf_share_pct = 100.0 * (double) sum_pf_use / (double) sum_unique;
        dec.win_hit_pct      = hit_pct;
        dec.win_self_hit_pct = self_hit_pct;
        dec.win_pf_hit_pct   = pf_hit_pct;

        const int32_t next_depth = tiers_[(size_t) (tier_idx_ + 1)];
        bool step_down = false;
        const char * reason = "steady";

        if (next_depth > 0) {
            // High -> Mid (e.g. 16 -> 4): trim low-confidence tail ranks
            if (hit_pct >= cfg_.trim_hit_rate_pct &&
                (sum_pf_pub == 0 || pf_hit_pct < cfg_.trim_pf_hit_pct)) {
                step_down = true;
                reason = "high_hit_low_pf_util";
            } else if (sum_pf_pub >= cfg_.severe_waste_min_pub &&
                       pf_hit_pct < cfg_.severe_waste_pf_hit_pct) {
                step_down = true;
                reason = "severe_pf_waste";
            }
        } else {
            // Mid/Low -> 0: stop prefetch & omit lookahead graph ONLY when the
            // cache is genuinely self-sufficient WITHOUT prefetch hits AND
            // prefetch is either low-utility or contributing negligible hits.
            const bool residency_ok = residency_pct >= (double) cfg_.min_residency_pct ||
                                      self_hit_pct >= cfg_.zero_any_res_self_pct;
            const bool pf_dispensable = (sum_pf_pub == 0) ||
                                        (pf_hit_pct < cfg_.zero_pf_hit_cap_pct) ||
                                        (pf_share_pct < cfg_.zero_pf_share_cap_pct);
            if (residency_ok && self_hit_pct >= cfg_.zero_self_hit_pct && pf_dispensable) {
                step_down = true;
                reason = (pf_share_pct < cfg_.zero_pf_share_cap_pct)
                    ? "warm_self_sufficient"
                    : "warm_low_pf_util";
            }
        }

        if (step_down) {
            ++tier_idx_;
            clear_window();
            steps_since_change_ = 0;
            ++stats_.transitions_down;
            stats_.effective_depth = effective_depth();
            dec.changed   = true;
            dec.new_depth = effective_depth();
            dec.reason    = reason;
        }
        return dec;
    }

private:
    void build_tiers(int32_t depth) {
        tiers_ = {0, 0, 0};
        if (depth <= 0) {
            n_tiers_ = 1;
            tiers_[0] = 0;
        } else if (depth >= 6) {
            n_tiers_ = 3;
            tiers_[0] = depth;
            tiers_[1] = 4;
            tiers_[2] = 0;
        } else {
            n_tiers_ = 2;
            tiers_[0] = depth;
            tiers_[1] = 0;
        }
    }

    void clear_window() {
        win_head_  = 0;
        win_count_ = 0;
    }

    void push_sample(const adaptive_lookahead_sample & s) {
        const size_t cap = (size_t) cfg_.window_steps;
        win_[win_head_] = s;
        win_head_ = (win_head_ + 1) % cap;
        if (win_count_ < cap) {
            ++win_count_;
        }
    }

    // offset=0 is the most recent sample, offset=1 is one step prior, etc.
    const adaptive_lookahead_sample & recent_sample(size_t offset) const {
        const size_t cap = (size_t) cfg_.window_steps;
        const size_t idx = (win_head_ + cap - 1 - offset) % cap;
        return win_[idx];
    }

    adaptive_lookahead_config cfg_{};
    int32_t configured_depth_ = 0;
    int32_t n_tiers_          = 1;
    int32_t tier_idx_         = 0;
    std::array<int32_t, kMaxTiers> tiers_{0, 0, 0};
    std::array<adaptive_lookahead_sample, kMaxWindow> win_{};
    size_t  win_head_           = 0;
    size_t  win_count_          = 0;
    int32_t steps_since_change_ = 0;
    stats   stats_{};
};

// Clear a legacy (unmanaged) decode-window slot's freshly-prefetched flag.
// Returns true iff the slot held an unused freshly-prefetched expert that
// should be counted as a wasted eviction (count_wasted == true).
inline bool clear_legacy_pf_fresh_slot(
        std::vector<uint8_t> & slot_pf_fresh,
        int32_t slot,
        bool count_wasted) {
    if (slot < 0 || (size_t) slot >= slot_pf_fresh.size()) {
        return false;
    }
    const bool was_fresh = slot_pf_fresh[(size_t) slot] != 0;
    slot_pf_fresh[(size_t) slot] = 0;
    return was_fresh && count_wasted;
}

// Per-step telemetry accumulator shared between prefill/decode hooks and the
// step-end commit boundary. `reset(keep_cleared=true)` preserves prefill-side
// `cleared_decode_layers` recorded prior to first-layer decode/prefill entry.
struct adaptive_step_telemetry {
    uint32_t decode_layers         = 0;
    uint32_t unique                = 0;
    uint32_t misses                = 0;
    uint32_t pf_used               = 0;
    int32_t  prefill_rows          = 0;
    int32_t  cleared_decode_layers = 0;

    void reset(bool keep_cleared = false) {
        decode_layers = 0;
        unique        = 0;
        misses        = 0;
        pf_used       = 0;
        prefill_rows  = 0;
        if (!keep_cleared) {
            cleared_decode_layers = 0;
        }
    }
};

} // namespace llama_moe
