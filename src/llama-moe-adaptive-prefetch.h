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

#include "llama-moe-io-admission.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace llama_moe {

struct adaptive_lookahead_config {
    bool    enabled            = true;
    int32_t window_steps       = 4;   // sliding window length [2..32]
    int32_t min_residency_pct  = 60;  // min partial-layer residency % to step to 0 (unless self_hit >= 97.5%)
    int32_t down_cooldown          = 4;   // min steps after a transition before stepping down again
    int32_t up_cooldown            = 2;   // min steps after a transition before stepping up
    int32_t zero_exit_cooldown     = 8;   // min dwell steps at depth=0 before normal non-severe 0->4 wake (avoids HTP graph-flip chatter)
    int32_t zero_reenter_cooldown  = 24;  // min dwell steps after waking 0->4 before re-entering depth=0 (doubles per repeat up to zero_flip_max_cooldown)
    int32_t zero_flip_max_cooldown = 64;  // upper cap for exponential backoff on repeated 4<->0 HTP graph flips
    int32_t up_min_samples         = 2;   // min recent steps needed to trigger recovery step-up
    int32_t prefill_reset_rows     = 256; // long prefill token threshold for proactive recovery

    // Step-down thresholds (high -> mid)
    double   trim_hit_rate_pct       = 90.0;
    double   trim_pf_hit_pct         = 42.0;
    double   severe_waste_pf_hit_pct = 28.0;
    uint32_t severe_waste_min_pub    = 16;

    // Step-down thresholds (mid -> 0): gated on true self-sufficient hit rate
    // (excluding prefetch hits) AND low prefetch utility/contribution so we
    // never disable an active high-utility prefetcher or oscillate 4 <-> 0.
    // `zero_pf_saved_share_cap_pct` measures the rescued fraction of
    // non-resident demand experts: pf_used / (pf_used + demand_misses), NOT
    // pf_used / unique (which divides by all resident hits and falsely drops
    // to 0 whenever self_hit >= 95% even when prefetch rescues 25-50% of
    // synchronous UFS misses). `zero_pf_min_saved_per_step` handles the
    // ultra-warm corner (e.g. 99.8% self_hit, 1 miss + 1 pf_used -> 50% saved
    // share) where absolute rescued volume cannot amortize lookahead overhead.
    double   zero_self_hit_pct           = 95.0;
    double   zero_pf_hit_cap_pct         = 35.0;
    double   zero_pf_saved_share_cap_pct = 10.0;
    double   zero_pf_min_saved_per_step  = 2.0;
    double   zero_any_res_self_pct       = 97.5;

    // Step-up recovery thresholds (with wide 5.0 pp hysteresis deadband:
    // enter 0 at >= 95.0% self_hit vs exit 0 at <= 90.0% hit / >= 10.0% miss)
    double   up_from_zero_miss_pct        = 10.0; // hit <= 90% (vs zero_self_hit >= 95.0% -> 5.0pp deadband + dwell cooldown)
    double   fast_up_from_zero_miss_pct   = 22.0; // 1-step severe cold-shift wake (e.g. domain switch hit <= 78%; strictly above 18% outlier)
    double   up_to_high_miss_pct          = 16.0; // hit <= 84%

    // Per-expert packed byte size (0 = unset / legacy behavior) and initial
    // partial-layer residency % (0 = unset). High-byte packs (Q4_K ~1.79 MiB,
    // Q3_K ~1.30 MiB) or low-residency windows (W=32/64/80/96 out of 256)
    // tighten per-layer uncached prefetch caps to stay within UFS x DSP overlap
    // and prevent cache-thrashing demand_victims evictions.
    size_t   pack_bytes_per_expert   = 0;
    double   initial_residency_pct   = 0.0;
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
    bool         changed                = false;
    int32_t      prev_depth             = 0;
    int32_t      new_depth              = 0;
    double       win_hit_pct            = 0.0;
    double       win_self_hit_pct       = 0.0;
    double       win_pf_hit_pct         = 0.0;
    double       win_pf_saved_share_pct = 0.0;
    double       residency_pct          = 0.0;
    const char * reason                 = "steady";
};

class adaptive_lookahead_controller {
public:
    static constexpr size_t kMaxWindow = 32;
    static constexpr size_t kMaxTiers  = 3;
    static constexpr size_t kHighBytePackThreshold = 1536u * 1024u; // >= 1.50 MiB (Q4_K)
    static constexpr size_t kMidBytePackThreshold  = 1228u * 1024u; // >= 1.20 MiB (Q3_K)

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
        cfg_.down_cooldown          = std::max<int32_t>(1, cfg_.down_cooldown);
        cfg_.up_cooldown            = std::max<int32_t>(1, cfg_.up_cooldown);
        cfg_.zero_exit_cooldown     = std::max<int32_t>(cfg_.up_cooldown, cfg_.zero_exit_cooldown);
        cfg_.zero_reenter_cooldown  = std::max<int32_t>(cfg_.down_cooldown, cfg_.zero_reenter_cooldown);
        cfg_.zero_flip_max_cooldown = std::max<int32_t>(
                std::max<int32_t>(cfg_.zero_exit_cooldown, cfg_.zero_reenter_cooldown),
                cfg_.zero_flip_max_cooldown);
        cfg_.up_min_samples         = std::max<int32_t>(1, std::min<int32_t>(cfg_.up_min_samples, cfg_.window_steps));

        cfg_.initial_residency_pct = std::max(0.0, std::min(100.0, cfg_.initial_residency_pct));
        last_residency_pct_        = cfg_.initial_residency_pct;

        configured_depth_ = std::max<int32_t>(0, depth);
        build_tiers(configured_depth_);
        tier_idx_ = 0;
        clear_window();
        steps_since_change_ = 0;
        zero_flip_count_    = 0;

        stats_ = {};
        stats_.configured_depth = configured_depth_;
        stats_.effective_depth  = effective_depth();
        stats_.n_tiers          = n_tiers_;
        stats_.tier_depths      = tiers_;
        reset_uncached_caps(effective_depth());
    }

    void set_pack_bytes(size_t pack_bytes) {
        cfg_.pack_bytes_per_expert = pack_bytes;
        reset_uncached_caps(effective_depth());
    }

    void set_pack_profile(size_t pack_bytes, double residency_pct) {
        cfg_.pack_bytes_per_expert = pack_bytes;
        cfg_.initial_residency_pct = std::max(0.0, std::min(100.0, residency_pct));
        last_residency_pct_        = cfg_.initial_residency_pct;
        reset_uncached_caps(effective_depth());
    }

    size_t pack_bytes() const { return cfg_.pack_bytes_per_expert; }

    int32_t effective_uncached_cap(bool far_horizon, int32_t depth_override = -1) const {
        const int32_t d = depth_override >= 0 ? depth_override : effective_depth();
        if (d <= 0) {
            return 0;
        }
        const int32_t cap = far_horizon
            ? uncached_far_cap_.load(std::memory_order_relaxed)
            : uncached_total_cap_.load(std::memory_order_relaxed);
        if (cap <= 0) {
            return far_horizon ? std::max<int32_t>(1, d - std::min<int32_t>(2, d)) : d;
        }
        return std::min<int32_t>(d, cap);
    }

    demand_priority_gate & demand_gate() noexcept { return demand_gate_; }
    const demand_priority_gate & demand_gate() const noexcept { return demand_gate_; }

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
            zero_flip_count_    = 0;
            ++stats_.transitions_up;
            ++stats_.prefill_resets;
            stats_.effective_depth = effective_depth();
            reset_uncached_caps(effective_depth());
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
            : last_residency_pct_;
        dec.residency_pct = residency_pct;
        if (sample.residency_den > 0) {
            last_residency_pct_ = residency_pct;
        }

        // 1. Check fast cold-shift / miss-spike recovery (step UP).
        // Require up_min_samples consecutive steps above the step-up miss
        // threshold so a single-step outlier never triggers a spurious flip,
        // except when parked at depth=0 and a single step suffers a severe
        // cold-shift miss storm (>= fast_up_from_zero_miss_pct, e.g. >= 22%
        // miss on prompt/language switch).
        if (tier_idx_ > 0 && steps_since_change_ >= cfg_.up_cooldown) {
            const bool from_zero = (effective_depth() == 0);
            const auto & latest = recent_sample(0);
            const double latest_miss_pct = latest.unique_experts > 0
                ? (100.0 * (double) latest.demand_misses / (double) latest.unique_experts)
                : 0.0;
            const bool fast_cold_wake = from_zero &&
                cfg_.fast_up_from_zero_miss_pct > 0.0 &&
                latest_miss_pct >= cfg_.fast_up_from_zero_miss_pct;
            if (fast_cold_wake) {
                dec.win_hit_pct = 100.0 - latest_miss_pct;
                --tier_idx_;
                clear_window();
                steps_since_change_ = 0;
                ++zero_flip_count_;
                ++stats_.transitions_up;
                stats_.effective_depth = effective_depth();
                reset_uncached_caps(effective_depth());
                dec.changed   = true;
                dec.new_depth = effective_depth();
                dec.reason    = "severe_miss_spike_from_zero";
                return dec;
            }
            const int32_t req_up_cooldown = from_zero
                ? effective_zero_exit_cooldown()
                : cfg_.up_cooldown;
            if (steps_since_change_ >= req_up_cooldown &&
                win_count_ >= (size_t) cfg_.up_min_samples) {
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
                    if (from_zero) {
                        ++zero_flip_count_;
                    }
                    ++stats_.transitions_up;
                    stats_.effective_depth = effective_depth();
                    reset_uncached_caps(effective_depth());
                    dec.changed   = true;
                    dec.new_depth = effective_depth();
                    dec.reason    = from_zero ? "miss_spike_from_zero" : "miss_spike_to_high";
                    return dec;
                }
            }
        }

        // Update waste-aware per-layer uncached caps continuously once at least
        // 2 decode steps have been observed.
        if (win_count_ >= 2) {
            uint64_t r_pub = 0;
            uint64_t r_use = 0;
            for (size_t i = 0; i < win_count_; ++i) {
                const auto & s = recent_sample(i);
                r_pub += s.pf_published;
                r_use += s.pf_used;
            }
            if (r_pub > 0 && r_pub >= cfg_.severe_waste_min_pub) {
                const double r_pf_hit = 100.0 * (double) std::min(r_use, r_pub) / (double) r_pub;
                update_uncached_caps_for_utility(effective_depth(), r_pf_hit);
            }
        }

        // 2. Check steady-state step-down over full sliding window
        if (tier_idx_ + 1 >= n_tiers_ ||
            win_count_ < (size_t) cfg_.window_steps) {
            return dec;
        }
        const int32_t next_depth = tiers_[(size_t) (tier_idx_ + 1)];
        const int32_t req_down_cooldown = (next_depth == 0)
            ? effective_zero_enter_cooldown()
            : cfg_.down_cooldown;
        if (steps_since_change_ < req_down_cooldown) {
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
        const double pf_saved_share_pct = non_self > 0
            ? (100.0 * (double) sum_pf_use / (double) non_self)
            : 0.0;
        const double pf_used_per_step = (double) sum_pf_use / (double) win_count_;
        const bool pf_saved_negligible =
            (pf_saved_share_pct < cfg_.zero_pf_saved_share_cap_pct) ||
            (pf_used_per_step < cfg_.zero_pf_min_saved_per_step);
        dec.win_hit_pct            = hit_pct;
        dec.win_self_hit_pct       = self_hit_pct;
        dec.win_pf_hit_pct         = pf_hit_pct;
        dec.win_pf_saved_share_pct = pf_saved_share_pct;

        bool step_down = false;
        const char * reason = "steady";

        if (next_depth > 0) {
            // High -> Mid (e.g. 16 -> 4): trim low-confidence tail ranks.
            // Also step down when the cache is already self-sufficient and prefetch
            // rescues a negligible share/volume of misses, even if precision-gated
            // prefetches have high pf_hit%.
            const bool tight_regime =
                cfg_.pack_bytes_per_expert >= kHighBytePackThreshold ||
                (last_residency_pct_ > 0.0 && last_residency_pct_ <= 40.0);
            const double severe_waste_thresh = tight_regime
                ? std::max(cfg_.severe_waste_pf_hit_pct, 38.0)
                : cfg_.severe_waste_pf_hit_pct;
            // Guard against 16 <-> 4 oscillation when hit_pct is near or below the
            // step-up threshold (100 - up_to_high_miss_pct = 84%): apply this floor
            // across ALL regimes (including non-tight IQ2/Q2_K at W=128, residency
            // 41..75%) so effective_uncached_cap() throttles UFS smoothly without
            // bouncing 16 -> 4 (severe_pf_waste) and 4 -> 16 (miss_spike_to_high).
            const double severe_waste_min_hit = 100.0 - cfg_.up_to_high_miss_pct + 4.0;
            if (hit_pct >= cfg_.trim_hit_rate_pct &&
                (sum_pf_pub == 0 || pf_hit_pct < cfg_.trim_pf_hit_pct ||
                 (self_hit_pct >= cfg_.zero_self_hit_pct && pf_saved_negligible))) {
                step_down = true;
                reason = "high_hit_low_pf_util";
            } else if (sum_pf_pub >= cfg_.severe_waste_min_pub &&
                       pf_hit_pct < severe_waste_thresh &&
                       hit_pct >= severe_waste_min_hit) {
                step_down = true;
                reason = "severe_pf_waste";
            }
        } else {
            // Mid/Low -> 0: stop prefetch & omit lookahead graph ONLY when the
            // cache is genuinely self-sufficient WITHOUT prefetch hits AND
            // prefetch is either low-utility or rescues a negligible fraction /
            // volume of non-resident demand experts.
            const bool residency_ok = residency_pct >= (double) cfg_.min_residency_pct ||
                                      self_hit_pct >= cfg_.zero_any_res_self_pct;
            const bool pf_dispensable = (sum_pf_pub == 0) ||
                                        (pf_hit_pct < cfg_.zero_pf_hit_cap_pct) ||
                                        pf_saved_negligible;
            if (residency_ok && self_hit_pct >= cfg_.zero_self_hit_pct && pf_dispensable) {
                step_down = true;
                reason = (sum_pf_pub == 0 || pf_saved_negligible)
                    ? "warm_self_sufficient"
                    : "warm_low_pf_util";
            }
        }

        if (step_down) {
            const bool entering_zero = (next_depth == 0);
            ++tier_idx_;
            clear_window();
            steps_since_change_ = 0;
            if (entering_zero) {
                ++zero_flip_count_;
            }
            ++stats_.transitions_down;
            stats_.effective_depth = effective_depth();
            reset_uncached_caps(effective_depth());
            dec.changed   = true;
            dec.new_depth = effective_depth();
            dec.reason    = reason;
        }
        return dec;
    }

private:
    // Dwell cooldown before transitioning into depth=0 (HTP graph_flip=1).
    // First cold->warm convergence uses normal down_cooldown (snappy); after
    // any 0->4 wake, enforce zero_reenter_cooldown (24 -> 48 -> 64) to quench
    // 4<->0 HTP graph rebuild storms.
    int32_t effective_zero_enter_cooldown() const {
        if (zero_flip_count_ < 2) {
            return cfg_.down_cooldown;
        }
        const uint32_t repeat_idx = (zero_flip_count_ - 2) / 2;
        const uint32_t shift = std::min<uint32_t>(repeat_idx, 4u);
        const int64_t scaled = static_cast<int64_t>(cfg_.zero_reenter_cooldown) << shift;
        return static_cast<int32_t>(std::min<int64_t>(scaled, cfg_.zero_flip_max_cooldown));
    }

    // Dwell cooldown at depth=0 before normal non-severe 0->4 wake (HTP graph_flip=1).
    // Starts at zero_exit_cooldown (8 steps) and doubles on repeated flips (16 -> 32 -> 64).
    int32_t effective_zero_exit_cooldown() const {
        const uint32_t repeat_idx = zero_flip_count_ >= 3 ? ((zero_flip_count_ - 1) / 2) : 0u;
        const uint32_t shift = std::min<uint32_t>(repeat_idx, 4u);
        const int64_t scaled = static_cast<int64_t>(cfg_.zero_exit_cooldown) << shift;
        return static_cast<int32_t>(std::min<int64_t>(scaled, cfg_.zero_flip_max_cooldown));
    }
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

    void reset_uncached_caps(int32_t depth) {
        if (depth <= 0) {
            uncached_total_cap_.store(0, std::memory_order_relaxed);
            uncached_far_cap_.store(0, std::memory_order_relaxed);
            return;
        }
        const double res = last_residency_pct_;
        int32_t total = depth;
        int32_t far   = std::max<int32_t>(1, depth - std::min<int32_t>(2, depth));
        if (res > 0.0 && res <= 20.0) {
            // Extreme low-RAM (e.g. W=32/256 = 12.5%): protect tiny cache from eviction thrash
            total = std::min<int32_t>(depth, 3);
            far   = std::min<int32_t>(total, 1);
        } else if (cfg_.pack_bytes_per_expert >= kHighBytePackThreshold ||
                   (res > 0.0 && res <= 40.0)) {
            // High-byte pack (Q4_K) or low-residency window (W=64/80/96)
            total = std::min<int32_t>(depth, 4);
            far   = std::min<int32_t>(total, 2);
        } else if (cfg_.pack_bytes_per_expert >= kMidBytePackThreshold) {
            total = std::min<int32_t>(depth, 6);
            far   = std::min<int32_t>(total, 3);
        } else if (cfg_.pack_bytes_per_expert > 0) {
            total = std::min<int32_t>(depth, 8);
            far   = std::min<int32_t>(total, 4);
        }
        uncached_total_cap_.store(total, std::memory_order_relaxed);
        uncached_far_cap_.store(far, std::memory_order_relaxed);
    }

    void update_uncached_caps_for_utility(int32_t depth, double pf_hit_pct) {
        if (depth <= 0 || (cfg_.pack_bytes_per_expert == 0 && last_residency_pct_ <= 0.0)) {
            return;
        }
        const double res = last_residency_pct_;
        int32_t total = depth;
        int32_t far   = std::max<int32_t>(1, depth - std::min<int32_t>(2, depth));
        if (res > 0.0 && res <= 20.0) {
            if (pf_hit_pct < 42.0) {
                total = std::min<int32_t>(depth, 2);
                far   = std::min<int32_t>(total, 1);
            } else if (pf_hit_pct >= 62.0) {
                total = std::min<int32_t>(depth, 4);
                far   = std::min<int32_t>(total, 2);
            } else {
                total = std::min<int32_t>(depth, 3);
                far   = std::min<int32_t>(total, 1);
            }
        } else if (cfg_.pack_bytes_per_expert >= kHighBytePackThreshold ||
                   (res > 0.0 && res <= 40.0)) {
            if (pf_hit_pct < 38.0) {
                total = std::min<int32_t>(depth, 2);
                far   = std::min<int32_t>(total, 1);
            } else if (pf_hit_pct < 52.0) {
                total = std::min<int32_t>(depth, 3);
                far   = std::min<int32_t>(total, 1);
            } else {
                total = std::min<int32_t>(depth, 4);
                far   = std::min<int32_t>(total, 2);
            }
        } else if (cfg_.pack_bytes_per_expert >= kMidBytePackThreshold) {
            if (pf_hit_pct < 38.0) {
                total = std::min<int32_t>(depth, 3);
                far   = std::min<int32_t>(total, 1);
            } else if (pf_hit_pct < 50.0) {
                total = std::min<int32_t>(depth, 4);
                far   = std::min<int32_t>(total, 2);
            } else {
                total = std::min<int32_t>(depth, 6);
                far   = std::min<int32_t>(total, 3);
            }
        } else {
            if (pf_hit_pct < 35.0) {
                total = std::min<int32_t>(depth, 4);
                far   = std::min<int32_t>(total, 2);
            } else if (pf_hit_pct < 48.0) {
                total = std::min<int32_t>(depth, 6);
                far   = std::min<int32_t>(total, 3);
            } else {
                total = std::min<int32_t>(depth, 8);
                far   = std::min<int32_t>(total, 4);
            }
        }
        uncached_total_cap_.store(total, std::memory_order_relaxed);
        uncached_far_cap_.store(far, std::memory_order_relaxed);
    }

    adaptive_lookahead_config cfg_{};
    int32_t configured_depth_ = 0;
    int32_t n_tiers_          = 1;
    int32_t tier_idx_         = 0;
    std::array<int32_t, kMaxTiers> tiers_{0, 0, 0};
    std::array<adaptive_lookahead_sample, kMaxWindow> win_{};
    size_t   win_head_           = 0;
    size_t   win_count_          = 0;
    int32_t  steps_since_change_ = 0;
    uint32_t zero_flip_count_    = 0;
    double   last_residency_pct_ = 0.0;
    stats   stats_{};
    std::atomic<int32_t> uncached_total_cap_{0};
    std::atomic<int32_t> uncached_far_cap_{0};
    demand_priority_gate demand_gate_;
};

// Compute the median non-zero packed expert size across MoE layers (upper median
// on even counts so 50/50 mixed-quant models pick the tighter high-byte cap).
// Returns 0 when no positive entries are present.
inline size_t compute_median_pack_bytes(const std::vector<size_t> & pack_bytes_per_layer) {
    std::vector<size_t> positive;
    positive.reserve(pack_bytes_per_layer.size());
    for (size_t b : pack_bytes_per_layer) {
        if (b > 0) {
            positive.push_back(b);
        }
    }
    if (positive.empty()) {
        return 0;
    }
    const size_t mid = positive.size() / 2;
    std::nth_element(positive.begin(), positive.begin() + (std::ptrdiff_t) mid, positive.end());
    return positive[mid];
}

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
