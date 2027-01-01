// Backend-agnostic sorted coalescing + LPT load-balanced run planner for
// Shared Prefill/Decode MoE SSD reads (`install_pending_shared_pf`).
//
// Design goals:
//   1. Unify Bucket 2 (cold direct-to-Decode fills) and Bucket 3 (delta-pool
//      misses) into a single physical-position-sorted work queue so early-finishing
//      I/O threads transition smoothly with zero inter-bucket barrier bubble.
//   2. Coalesce physically contiguous experts (`pos[j] == pos[j-1] + 1`) into
//      multi-expert `readv_span()` calls, strictly respecting `O_DIRECT` 4096 B
//      alignment, `IOV_MAX` (1024), per-thread scratch byte caps, and
//      `sum(fam_bytes) == tiled.stride` layout invariants.
//   3. Eliminate straggler tails via adaptive concurrency capping (`<= ceil(N/T)`),
//      tail-splitting down to `tail_cap_experts`, and LPT (Longest Processing Time
//      first) dispatch with ascending physical-offset tie-breaking for UFS sequentiality.
#pragma once

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace llama_moe {
namespace prefill_io {

struct read_item {
    uint32_t job_index = 0;   // index into cold_jobs (if is_cold) or dm_jobs (if !is_cold)
    int32_t  expert    = -1;  // logical expert id
    int32_t  pos       = -1;  // physical file position (state.expert_to_pos[expert])
    bool     is_cold   = false;
};

struct read_run {
    uint32_t first = 0;       // start index into coalesce_plan::sorted_items
    uint32_t count = 0;       // number of experts in this run (>= 1)
    int32_t  pos0  = -1;      // physical position of sorted_items[first]
};

struct coalesce_config {
    int32_t max_run_experts  = 8;                 // max experts per coalesced readv_span
    size_t  max_run_bytes    = 8u * 1024u * 1024u;// keeps thread_local O_DIRECT scratch <= 8 MiB
    int32_t tail_cap_experts = 2;                 // tail run cap for LPT straggler elimination
    int32_t n_threads        = 4;                 // active I/O thread count
    size_t  stride           = 0;                 // state.tiled.stride (bytes per expert)
    size_t  fam_bytes_sum    = 0;                 // sum of family tiled_bytes (must == stride)
    size_t  n_fam            = 0;                 // families per expert (count * n_fam <= 1024)
    bool    o_direct         = false;             // require 4096 B offset & length alignment when coalescing
    bool    allow_coalesce   = true;              // false -> sorted single-expert runs
};

struct coalesce_plan {
    std::vector<read_item> sorted_items;
    std::vector<read_run>  runs;
    size_t coalesced_experts = 0; // total experts covered by runs with count > 1
    size_t max_run_len       = 0;
};

inline bool is_run_aligned_4k(bool o_direct, int32_t pos0, uint32_t count, size_t stride) {
    if (!o_direct) {
        return true;
    }
    if (pos0 < 0 || count == 0 || stride == 0) {
        return false;
    }
    const uint64_t off   = (uint64_t) pos0 * (uint64_t) stride;
    const uint64_t bytes = (uint64_t) count * (uint64_t) stride;
    return (off & 4095ull) == 0 && (bytes & 4095ull) == 0;
}

inline coalesce_plan plan_coalesced_runs(std::vector<read_item> items, const coalesce_config & cfg) {
    coalesce_plan plan;
    plan.sorted_items = std::move(items);
    const size_t n = plan.sorted_items.size();
    if (n == 0) {
        return plan;
    }

    // 1. Sort strictly by ascending physical file position (deterministic tie-break).
    std::sort(plan.sorted_items.begin(), plan.sorted_items.end(),
        [](const read_item & a, const read_item & b) {
            if (a.pos != b.pos) return a.pos < b.pos;
            if (a.expert != b.expert) return a.expert < b.expert;
            if (a.is_cold != b.is_cold) return a.is_cold > b.is_cold;
            return a.job_index < b.job_index;
        });

    const int32_t n_threads = std::max<int32_t>(1, cfg.n_threads);
    int32_t max_k = std::max<int32_t>(1, cfg.max_run_experts);
    if (cfg.stride > 0 && cfg.max_run_bytes > 0) {
        const size_t byte_cap = std::max<size_t>(1u, cfg.max_run_bytes / cfg.stride);
        max_k = (int32_t) std::min<size_t>((size_t) max_k, byte_cap);
    }
    if (cfg.n_fam > 0) {
        const size_t iov_cap = std::max<size_t>(1u, 1024u / cfg.n_fam);
        max_k = (int32_t) std::min<size_t>((size_t) max_k, iov_cap);
    }
    if (n_threads > 1 && n > 1) {
        // Never emit a single run larger than ceil(N / T), so all threads stay utilized on small batches.
        const size_t fair_cap = std::max<size_t>(
            1u, (n + (size_t) n_threads - 1u) / (size_t) n_threads);
        max_k = (int32_t) std::min<size_t>((size_t) max_k, fair_cap);
    }

    const bool can_coalesce = cfg.allow_coalesce &&
                              cfg.stride > 0 &&
                              cfg.fam_bytes_sum == cfg.stride &&
                              cfg.n_fam > 0 &&
                              max_k > 1;

    // 2. Partition into contiguous physical runs capped at max_k and 4096 B O_DIRECT alignment.
    plan.runs.reserve(can_coalesce ? (n / 2u + 1u) : n);
    size_t i = 0;
    while (i < n) {
        if (!can_coalesce || plan.sorted_items[i].pos < 0) {
            plan.runs.push_back({ (uint32_t) i, 1u, plan.sorted_items[i].pos });
            ++i;
            continue;
        }
        size_t j = i + 1;
        while (j < n &&
               plan.sorted_items[j - 1].pos < std::numeric_limits<int32_t>::max() &&
               plan.sorted_items[j].pos == plan.sorted_items[j - 1].pos + 1) {
            ++j;
        }
        size_t cur = i;
        while (cur < j) {
            uint32_t len = (uint32_t) std::min<size_t>((size_t) max_k, j - cur);
            if (len > 1u && cfg.o_direct) {
                while (len > 1u &&
                       !is_run_aligned_4k(true, plan.sorted_items[cur].pos, len, cfg.stride)) {
                    --len;
                }
            }
            plan.runs.push_back({ (uint32_t) cur, len, plan.sorted_items[cur].pos });
            cur += len;
        }
        i = j;
    }

    // 3. LPT (Longest Processing Time first) + tail-capping to eliminate straggler imbalance.
    //    Equal-sized runs stay ordered by ascending pos0 so UFS sees forward sequential LBAs.
    auto lpt_cmp = [](const read_run & a, const read_run & b) {
        if (a.count != b.count) return a.count > b.count;
        if (a.pos0 != b.pos0) return a.pos0 < b.pos0;
        return a.first < b.first;
    };

    if (can_coalesce && n_threads > 1 && plan.runs.size() > (size_t) n_threads) {
        std::sort(plan.runs.begin(), plan.runs.end(), lpt_cmp);

        const uint32_t tail_cap = (uint32_t) std::max<int32_t>(1, cfg.tail_cap_experts);
        const size_t target_small_experts = (size_t) n_threads * (size_t) tail_cap * 2u;
        size_t small_experts = 0;
        for (const auto & r : plan.runs) {
            if (r.count <= tail_cap) {
                small_experts += r.count;
            }
        }

        // Split tail runs down toward tail_cap until we have enough fine-grained tail work
        // to absorb thread-to-thread UFS latency variance without hurting syscall count.
        size_t max_splits = (size_t) n_threads * 4u;
        while (small_experts < target_small_experts && max_splits > 0) {
            size_t victim = plan.runs.size();
            for (size_t k = plan.runs.size(); k > 0; --k) {
                if (plan.runs[k - 1].count > tail_cap) {
                    victim = k - 1;
                    break;
                }
            }
            if (victim == plan.runs.size()) {
                break;
            }
            const read_run orig = plan.runs[victim];
            uint32_t left_len = orig.count / 2u;
            uint32_t right_len = orig.count - left_len;
            if (cfg.o_direct) {
                const bool left_ok = (left_len == 1u) ||
                    is_run_aligned_4k(true, orig.pos0, left_len, cfg.stride);
                const bool right_ok = (right_len == 1u) ||
                    is_run_aligned_4k(true, orig.pos0 + (int32_t) left_len, right_len, cfg.stride);
                if (!left_ok || !right_ok) {
                    break;
                }
            }
            const read_run left  = { orig.first, left_len, orig.pos0 };
            const read_run right = { orig.first + left_len, right_len, orig.pos0 + (int32_t) left_len };
            plan.runs[victim] = left;
            plan.runs.push_back(right);
            if (left_len <= tail_cap)  small_experts += left_len;
            if (right_len <= tail_cap) small_experts += right_len;
            --max_splits;
        }
        std::sort(plan.runs.begin(), plan.runs.end(), lpt_cmp);
    } else if (plan.runs.size() > 1) {
        std::sort(plan.runs.begin(), plan.runs.end(), lpt_cmp);
    }

    for (const auto & r : plan.runs) {
        if (r.count > 1u) {
            plan.coalesced_experts += r.count;
        }
        if (r.count > plan.max_run_len) {
            plan.max_run_len = r.count;
        }
    }
    return plan;
}

struct tail_pf_budget_params {
    int32_t n_rows         = 0;
    int32_t n_used_row     = 8;
    double  budget_mult    = 1.15;
    double  ema_htp_ns     = 0.0;
    int64_t ema_ns_per_exp = 0;
    size_t  pack_bytes     = 0;
};

// Computes the UFS prefetch candidate cap for tail/small prefill chunks (n_rows < 128)
// where router lookahead already uses tight top-K (pf_k <= n_expert_used).
// Removes the legacy hardcoded 32-expert ceiling that dropped 30-110 predicted UFS
// experts per layer on tok=10..34 tail chunks and forced synchronous Wave-2 `extra`
// barriers across all 39 layers.
inline int compute_tail_prefill_ufs_cap(
        const std::vector<int32_t> & ufs_cands,
        const std::vector<uint32_t> & pf_score,
        const tail_pf_budget_params & params) {
    const int n_cands = (int) ufs_cands.size();
    if (n_cands <= 0) {
        return 0;
    }
    if (params.budget_mult <= 0.0) {
        return n_cands;
    }
    // Realistic HTP layer latency fallback before pf_ema_htp_ns warms for this
    // chunk width (3.5 ms fixed attention/shared/dispatch floor + 65 us/token).
    const double htp_ns = (params.ema_htp_ns > 0.0)
        ? params.ema_htp_ns
        : (3.5e6 + (double) std::max<int32_t>(1, params.n_rows) * 65000.0);
    const double npe_ns = (params.ema_ns_per_exp > 0)
        ? (double) params.ema_ns_per_exp
        : std::max(50000.0, (double) (params.pack_bytes ? params.pack_bytes : 1048576u) / 3.5);
    const double raw_cap = (htp_ns / std::max(npe_ns, 10000.0)) * params.budget_mult;
    int pf_cap = (int) std::ceil(std::min((double) n_cands, std::max(16.0, raw_cap)));

    // High-confidence overflow floor:
    // Require score >= n_used_row (e.g. rank-0 of any token or multi-token
    // consensus) to overflow past the free HTP-shadow `raw_cap` onto the exposed
    // critical path, preventing low-confidence single-token rank-5..7 predictions
    // from stalling tail/duplex prefill with exposed false-positive UFS reads.
    // Lower-score candidates still prefetch whenever they fit inside `raw_cap`.
    const uint32_t min_score = (uint32_t) std::max<int32_t>(1, params.n_used_row);
    int high_conf = 0;
    for (int32_t e : ufs_cands) {
        if (e >= 0 && (size_t) e < pf_score.size() && pf_score[(size_t) e] >= min_score) {
            ++high_conf;
        }
    }
    pf_cap = std::max(pf_cap, high_conf);
    return std::min(pf_cap, n_cands);
}

// Minimum weighted lookahead score required for a UFS candidate to overflow
// past the HTP-shadow `raw_cap` budget on medium/large prefill chunks (>= 128 rows).
// Any UFS read beyond `raw_cap` executes exposed on the critical path (after HTP
// finishes), so false positives directly stall prefill wall time while true
// remaining misses are fetched cleanly with zero false positives in Wave 2.
// Because a single token contributes at most weight `n_used_row` (rank 0),
// requiring `2 * n_used_row` (e.g. 16 for top-8 MoE) demands genuine multi-token
// consensus to overflow `raw_cap`, slashing exposed false-positive UFS reads by
// 46-79% across 180-1544 token prompts while still prefetching lower-score
// candidates whenever they fit inside the free HTP-shadow `raw_cap` budget.
inline uint32_t compute_prefill_high_conf_min_score(
        int32_t n_rows, int pf_k, int n_used_row) {
    (void) pf_k;
    const uint32_t base = (uint32_t) std::max(1, n_used_row);
    if (n_rows >= 128) {
        return 2u * base;
    }
    return base;
}

// Per-layer-class (recurrent/GDN vs full-attention) + Layer-1 HTP compute shadow
// tracker for prefill lookahead UFS budgeting.
//
// Hybrid models (e.g. 3 GDN : 1 Full-Attention) exhibit 2x-3x longer HTP gaps on
// Full-Attention layers (growing with KV cache length) and on the first hidden
// transition (first_moe_layer + 1) than on GDN layers. A single scalar EMA
// under-budgets Full-Attention layers (leaving UFS idle during FLASH_ATTN_EXT
// and causing blocking Wave-2 `extra` stalls) while inflating the budget of the
// fast GDN layer immediately following Full-Attention (Wave-1 overshoot).
struct htp_shadow_ema {
    double class_ema[2]    = { 0.0, 0.0 }; // [0] = non-recurrent (Full-Attn), [1] = recurrent (GDN)
    double first_trans_ema = 0.0;          // dedicated EMA for first_moe_layer + 1 (L=1)
    double scalar_ema      = 0.0;          // combined scalar EMA for telemetry & fallback

    void reset() {
        class_ema[0]    = 0.0;
        class_ema[1]    = 0.0;
        first_trans_ema = 0.0;
        scalar_ema      = 0.0;
    }

    // Smoothly rescale calibrated shadow EMAs when chunk width changes across
    // prefill chunks >= 16 rows (including duplex 27-tok audio <-> 66-tok video
    // transitions and 512 -> 387 -> 256 prompt tails) instead of wiping
    // calibration to 0.0 on every turn. Transitions involving tiny chunks
    // (< 16 rows) still perform a full reset so decode-sized probes never
    // contaminate prefill shadow calibration.
    void rescale_for_rows(int32_t prev_rows, int32_t new_rows) {
        if (prev_rows < 16 || new_rows < 16) {
            reset();
            return;
        }
        if (prev_rows == new_rows) {
            return;
        }
        const double ratio = (double) new_rows / (double) prev_rows;
        const double scale = std::clamp(0.25 + 0.75 * ratio, 0.35, 2.0);
        class_ema[0]    *= scale;
        class_ema[1]    *= scale;
        first_trans_ema *= scale;
        scalar_ema      *= scale;
    }

    void observe(int layer, int first_moe_layer, bool is_recurrent, double htp_dt_ns) {
        if (htp_dt_ns < 0.0) {
            htp_dt_ns = 0.0;
        }
        if (first_moe_layer >= 0 && layer == first_moe_layer + 1) {
            // Keep L=1 isolated so its higher initial-layer HTP latency does not
            // inflate Chunk 1's GDN class EMA for L=2, while Chunk 2+ gives L=1
            // its true shadow budget.
            first_trans_ema = (first_trans_ema <= 0.0)
                ? htp_dt_ns
                : (0.55 * first_trans_ema + 0.45 * htp_dt_ns);
        } else {
            const int cls = is_recurrent ? 1 : 0;
            class_ema[cls] = (class_ema[cls] <= 0.0)
                ? htp_dt_ns
                : (0.60 * class_ema[cls] + 0.40 * htp_dt_ns);
        }
        scalar_ema = (scalar_ema <= 0.0)
            ? htp_dt_ns
            : (0.60 * scalar_ema + 0.40 * htp_dt_ns);
    }

    double query(int target, int first_moe_layer, bool is_recurrent, double fallback_ns) const {
        if (first_moe_layer >= 0 && target == first_moe_layer + 1 && first_trans_ema > 0.0) {
            return first_trans_ema;
        }
        const int cls = is_recurrent ? 1 : 0;
        if (class_ema[cls] > 0.0) {
            return class_ema[cls];
        }
        if (scalar_ema > 0.0) {
            return scalar_ema;
        }
        return fallback_ns;
    }
};

// Merge persistent heavy-hitter expert frequencies from the previous wide chunk
// of the same layer into lookahead `pf_score`. Layers with weaker 1-step router
// correlation (e.g. L=1, L=14) otherwise assign score=0 to recurring heavy-hitter
// experts and stall on synchronous Wave-2 `extra` reads even when HTP shadow
// headroom is available.
//
// Guardrails:
// - Active only on wide chunks (`n_rows >= 256`) with non-empty `prev_freq`.
// - Ignores cold experts (`prev_freq < min_prev_freq`, default 4).
// - Caps added bonus to `max_bonus` (default 12, strictly below the multi-token
//   high-confidence overflow floor `2 * n_used_row = 16`) so current-chunk
//   lookahead consensus always ranks first, and callers MUST count `high_conf`
//   from pure current-chunk scores before calling this helper so historical
//   experts never overflow the free HTP-shadow `raw_cap`.
inline void merge_prev_chunk_hot_scores(
        std::vector<uint32_t> & pf_score,
        const std::vector<uint16_t> & prev_freq,
        int32_t n_rows,
        uint32_t min_prev_freq = 4,
        uint32_t max_bonus     = 12) {
    if (n_rows < 256 || prev_freq.empty() || max_bonus == 0) {
        return;
    }
    const size_t n = std::min(pf_score.size(), prev_freq.size());
    for (size_t e = 0; e < n; ++e) {
        const uint32_t f = prev_freq[e];
        if (f >= min_prev_freq) {
            const uint32_t bonus = std::min<uint32_t>(std::max<uint32_t>(1u, f / 2u), max_bonus);
            pf_score[e] += bonus;
        }
    }
}

// Decide whether prefill Wave-1 prefetch planning should inspect Decode's
// resident slot map to separate zero-UFS-cost RAM hits from UFS-miss candidates
// before applying `pf_cap`.
//
// Previously this gated strictly on `dec_warmed_once`, which is only set by
// `warm_from_prefill()` or `commit_cold_jobs_once()` when empty Decode slots are
// filled during prefill. If a prior Decode turn (`tg128`) already filled 100%
// of Decode's backed cache slots, `cold_dec_fills` is empty (`filled == 0`) so
// `dec_warmed_once` remained `false` across every chunk of a subsequent long
// prefill — dumping ~92 zero-copy RAM hits/layer into `ufs_cands` and starving
// genuine UFS misses out of `pf_cap` (-13% to -14% pp4096/pp8192).
//
// Under `pf_shared_routes_active` or any disjoint managed Decode cache, probing
// `resolve_prefill_dec_ram_hit_slot()` over `n_expert` entries costs <0.5 us/layer
// (returning 0 hits cleanly on a cold cache) while immediately exempting live
// Decode residents from `pf_cap` starting on Chunk 1 Layer 1.
inline bool should_exempt_dec_ram_hits_from_pf_cap(
        bool dec_ram_hit_eligible,
        bool dec_warmed_once,
        bool pf_shared_routes_active,
        bool disjoint_managed) noexcept {
    return dec_ram_hit_eligible &&
           (dec_warmed_once || pf_shared_routes_active || disjoint_managed);
}

struct chunk_io_telemetry {
    uint64_t batches    = 0;
    uint64_t runs       = 0;
    uint64_t experts    = 0;
    uint64_t steals     = 0;
    int64_t  min_ns_sum = 0;
    int64_t  max_ns_sum = 0;
};

// Per-runtime-instance prefill I/O telemetry accumulator (replaces legacy process-global state
// so multiple llama_context instances never stomp on each other's counters).
struct chunk_io_telemetry_acc {
    std::atomic<uint64_t> batches{0};
    std::atomic<uint64_t> runs{0};
    std::atomic<uint64_t> experts{0};
    std::atomic<uint64_t> steals{0};
    std::atomic<int64_t>  min_ns_sum{0};
    std::atomic<int64_t>  max_ns_sum{0};

    void record_batch(size_t n_runs, size_t n_experts,
                      const int64_t * thread_ns, int n_threads) noexcept {
        if (n_runs == 0 || n_experts == 0) {
            return;
        }
        batches.fetch_add(1, std::memory_order_relaxed);
        runs.fetch_add((uint64_t) n_runs, std::memory_order_relaxed);
        experts.fetch_add((uint64_t) n_experts, std::memory_order_relaxed);
        const int lim = std::min(n_threads, 64);
        int64_t t_min = INT64_MAX;
        int64_t t_max = 0;
        int valid = 0;
        for (int i = 0; i < lim; ++i) {
            if (thread_ns[i] > 0) {
                t_min = std::min(t_min, thread_ns[i]);
                t_max = std::max(t_max, thread_ns[i]);
                ++valid;
            }
        }
        if (valid > 0 && t_min <= t_max) {
            min_ns_sum.fetch_add(t_min, std::memory_order_relaxed);
            max_ns_sum.fetch_add(t_max, std::memory_order_relaxed);
        }
    }

    void record_steal() noexcept {
        steals.fetch_add(1, std::memory_order_relaxed);
    }

    chunk_io_telemetry take() noexcept {
        chunk_io_telemetry out;
        out.batches    = batches.exchange(0, std::memory_order_relaxed);
        out.runs       = runs.exchange(0, std::memory_order_relaxed);
        out.experts    = experts.exchange(0, std::memory_order_relaxed);
        out.steals     = steals.exchange(0, std::memory_order_relaxed);
        out.min_ns_sum = min_ns_sum.exchange(0, std::memory_order_relaxed);
        out.max_ns_sum = max_ns_sum.exchange(0, std::memory_order_relaxed);
        return out;
    }
};

} // namespace prefill_io
} // namespace llama_moe
