#pragma once

// Modular helper header for intra-layer MoE decode Phase A/B overlap
// (Hit-DSP || Miss-UFS overlap on partial-resident decode windows).
//
// Pure policy, ID partitioning, slot refresh, and RAII unwind helpers live here
// so they can be exhaustively verified in fast host unit tests without needing
// a full model or Hexagon DSP.

#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace llama_moe {
namespace decode_split {

enum class mode : int {
    off       = 0,
    on        = 1,
    auto_mode = 2,
};

inline bool eq_icase(const char * a, const char * b) {
    while (*a && *b) {
        if (std::tolower((unsigned char) *a) != std::tolower((unsigned char) *b)) {
            return false;
        }
        ++a;
        ++b;
    }
    return *a == '\0' && *b == '\0';
}

inline mode parse_mode(const char * raw) {
    if (!raw || !*raw || eq_icase(raw, "auto")) {
        return mode::auto_mode;
    }
    if (std::strcmp(raw, "0") == 0 || eq_icase(raw, "off") ||
        eq_icase(raw, "false") || eq_icase(raw, "no")) {
        return mode::off;
    }
    if (std::strcmp(raw, "1") == 0 || eq_icase(raw, "on") ||
        eq_icase(raw, "true") || eq_icase(raw, "yes")) {
        return mode::on;
    }
    return mode::auto_mode;
}

inline const char * mode_name(mode m) {
    switch (m) {
        case mode::off:       return "off";
        case mode::on:        return "on";
        case mode::auto_mode: return "auto";
    }
    return "auto";
}

struct policy_input {
    mode    cfg_mode         = mode::auto_mode;
    int32_t n_expert         = 0;
    int32_t effective_window = 0; // active backed decode window slots (cache + prefetch) for this layer
    int32_t prefetch_slots   = 0; // lookahead prefetch reserve slots inside effective_window
    int32_t n_rows           = 1; // decode/verify batch width (tokens in ubatch)
    size_t  expert_bytes     = 0; // total bytes per expert (gate + up + down)
    bool    window_mode      = false;
    bool    slab_released    = false;
    bool    shared_decode    = false;
    bool    direct_buft      = false;
};

// Minimum batch widths for auto-enabling decode split overlap:
// With Compiled OpBatch Plan Cache + deferred lookahead overlap, Phase A/B host
// dispatch overhead is <0.05 ms/layer, so tight-window / medium-or-large expert
// regimes benefit from Hit-DSP || Miss-UFS overlap starting at n_rows == 1
// (e.g. +6.4% on standalone Q3_K W=56 1-token decode and +5.5% on speculative verify),
// while higher-residency Q4_K windows (50% < W/E <= 75%) activate at n_rows >= 2.
static constexpr int32_t kAutoMinRows           = 1;
static constexpr int32_t kAutoHighHitMinRows    = 2;
static constexpr int32_t kAutoSpecVerifyMinRows = 6;

// Auto-enable criteria:
//   - Always OFF when window is absent, all-resident (W >= E), released, shared-decode, or baseless-direct.
//   - Explicit ON (mode::on) enables for any n_rows >= 1.
//   - Auto (mode::auto_mode) requires n_rows >= kAutoMinRows (1) AND:
//       * Large expert tiers (>= 1.5 MiB/expert, e.g. Q4_K / Q4_0 / Q8_0):
//           ON at W/E <= 50% for n_rows >= 1, and up to W/E <= 75% for n_rows >= 2.
//       * Medium expert tiers (>= 1.15 MiB/expert, e.g. Q3_K): ON when W/E <= 50%.
//       * Wide speculative verify (n_rows >= 6, e.g. B=8 DFlash-2): ON when W/E <= 65%
//           (14-18 unique experts/layer makes >=1 miss probable even on Q2_K W=120..160).
//       * Tight windows on any quant (e.g. Q2_K W=32 / W=64 / W=96): ON when W/E <= 40%.
//   - Strictly OFF on high-hit Q2_K W=192 (75%) and on small batches (n_rows < 6) for W >= 128.
inline bool should_enable(const policy_input & in) {
    if (!in.window_mode || in.slab_released || in.shared_decode || in.direct_buft) {
        return false;
    }
    if (in.n_expert <= 0 || in.effective_window <= 0 || in.effective_window >= in.n_expert || in.n_rows <= 0) {
        return false;
    }
    if (in.cfg_mode == mode::off) {
        return false;
    }
    if (in.cfg_mode == mode::on) {
        return true;
    }
    if (in.n_rows < kAutoMinRows) {
        return false;
    }

    constexpr size_t kLargeExpertBytes  = 1536u * 1024u; // 1.5 MiB (Q4_K / Q4_0 / Q8_0)
    constexpr size_t kMediumExpertBytes = 1152u * 1024u; // 1.15 MiB (Q3_K)

    const int64_t pf = in.prefetch_slots > 0 ? (int64_t) in.prefetch_slots : 0;
    const int64_t w  = ((int64_t) in.effective_window > pf)
        ? ((int64_t) in.effective_window - pf)
        : (int64_t) in.effective_window;
    const int64_t e  = (int64_t) in.n_expert;

    if (in.expert_bytes >= kLargeExpertBytes && in.n_rows >= kAutoHighHitMinRows && w * 4 <= e * 3) {
        return true;
    }
    if (in.expert_bytes >= kMediumExpertBytes && w * 2 <= e) {
        return true;
    }
    if (in.n_rows >= kAutoSpecVerifyMinRows && w * 100 <= e * 65) {
        return true;
    }
    if (w * 100 <= e * 40) {
        return true;
    }
    return false;
}

enum class plan_kind {
    all_hit  = 0, // 0 misses: everything executes in Phase A; Phase B is all -1 fast-return
    all_miss = 1, // 0 hits: load synchronously in Phase A, execute everything in Phase A; Phase B is all -1
    split    = 2, // partial hits + misses: Phase A runs hits while UFS loads misses for Phase B
};

struct split_plan {
    plan_kind kind       = plan_kind::all_hit;
    size_t    n_hit_pos  = 0;
    size_t    n_miss_pos = 0;
};

// Partition `(k, t)` slot assignments into Phase A (`ids_a`) and Phase B (`ids_b`).
// When `kind != split`, `ids_a` receives all `slots` and `ids_b` is all `-1`.
// When `kind == split`, hit positions go to `ids_a` (with `-1` in `ids_b`) and
// miss positions go to `ids_b` (with `-1` in `ids_a`), preserving exact rank/row layout.
inline split_plan partition_ids(
        const int32_t * experts,
        const int32_t * slots,
        size_t count,
        const uint8_t * is_miss,
        size_t n_expert,
        std::vector<int32_t> & ids_a,
        std::vector<int32_t> & ids_b) {
    split_plan plan;
    ids_a.assign(count, -1);
    ids_b.assign(count, -1);

    for (size_t i = 0; i < count; ++i) {
        const int32_t e = experts[i];
        const bool miss = (e >= 0 && (size_t) e < n_expert && is_miss[(size_t) e] != 0);
        if (miss) {
            ++plan.n_miss_pos;
        } else {
            ++plan.n_hit_pos;
        }
    }

    if (plan.n_miss_pos == 0) {
        plan.kind = plan_kind::all_hit;
        for (size_t i = 0; i < count; ++i) {
            ids_a[i] = slots[i];
        }
        return plan;
    }
    if (plan.n_hit_pos == 0) {
        plan.kind = plan_kind::all_miss;
        for (size_t i = 0; i < count; ++i) {
            ids_a[i] = slots[i];
        }
        return plan;
    }

    plan.kind = plan_kind::split;
    for (size_t i = 0; i < count; ++i) {
        const int32_t e = experts[i];
        const bool miss = (e >= 0 && (size_t) e < n_expert && is_miss[(size_t) e] != 0);
        if (miss) {
            ids_b[i] = slots[i];
        } else {
            ids_a[i] = slots[i];
        }
    }
    return plan;
}

// Refresh Phase B slot IDs after managed `wait_managed()` completes (a failed joined
// prefetch retry may relocate an expert into a different resident slot).
template <typename LookupFn>
inline void refresh_phase_b_ids(
        const int32_t * experts,
        size_t count,
        const uint8_t * is_miss,
        size_t n_expert,
        LookupFn && lookup_slot,
        std::vector<int32_t> & ids_b) {
    ids_b.assign(count, -1);
    for (size_t i = 0; i < count; ++i) {
        const int32_t e = experts[i];
        if (e >= 0 && (size_t) e < n_expert && is_miss[(size_t) e] != 0) {
            ids_b[i] = lookup_slot(e);
        }
    }
}

// Generic RAII rollback guard: executes `rollback_fn()` on scope exit unless `commit()` was called.
template <typename Fn>
class unwind_guard {
    Fn   rollback_fn;
    bool armed = true;

public:
    explicit unwind_guard(Fn && fn) : rollback_fn(std::forward<Fn>(fn)) {}
    unwind_guard(const unwind_guard &) = delete;
    unwind_guard & operator=(const unwind_guard &) = delete;

    void commit() noexcept {
        armed = false;
    }

    ~unwind_guard() {
        if (armed) {
            rollback_fn();
        }
    }
};

template <typename Fn>
inline unwind_guard<Fn> make_unwind_guard(Fn && fn) {
    return unwind_guard<Fn>(std::forward<Fn>(fn));
}

} // namespace decode_split
} // namespace llama_moe
