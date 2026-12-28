#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace llama_moe {

// Caller holds the prefetch queue mutex. Plans outlive their worker jobs: an
// early job can finish before the adjacent layer supplies its refined routing.
class prefetch_schedule {
public:
    static constexpr int32_t max_reads = 16;
    struct plan {
        uint64_t epoch = 0;
        int32_t limit = 0;
        int32_t spent = 0;
        bool refined = false;
        std::array<int32_t, max_reads> experts{};
    };

private:
    std::vector<plan> plans;

public:
    void resize(size_t layers) { plans.resize(layers); }
    bool begin(int32_t layer, uint64_t epoch, int32_t limit) {
        if (!epoch || limit < 0 || limit > max_reads) throw std::invalid_argument("invalid prefetch plan");
        auto & p = plans.at((size_t) layer);
        if (p.epoch == epoch) return false;
        p = {}; p.epoch = epoch; p.limit = limit;
        return true;
    }
    const plan * find(int32_t layer, uint64_t epoch) const {
        const auto & p = plans.at((size_t) layer);
        return p.epoch == epoch ? &p : nullptr;
    }
    bool refine(int32_t layer, uint64_t epoch) {
        auto & p = plans.at((size_t) layer);
        if (p.epoch != epoch || p.refined) return false;
        p.refined = true; return true;
    }
    int32_t allowance(int32_t layer, uint64_t epoch, bool near) const {
        const auto * p = find(layer, epoch);
        if (!p) return 0;
        const int32_t limit = near ? p->limit : p->limit - std::min(2, p->limit);
        return std::max(0, limit - p->spent);
    }
    void created(int32_t layer, uint64_t epoch, int32_t expert) {
        auto & p = plans.at((size_t) layer);
        if (p.epoch != epoch || p.spent >= p.limit ||
            std::find(p.experts.begin(), p.experts.begin() + p.spent, expert) != p.experts.begin() + p.spent) {
            throw std::logic_error("prefetch plan exceeds its distinct-request budget");
        }
        p.experts[(size_t) p.spent++] = expert;
    }
    bool refund(int32_t layer, uint64_t epoch, int32_t expert) {
        auto & p = plans.at((size_t) layer);
        if (p.epoch != epoch) return false;
        auto end = p.experts.begin() + p.spent;
        const auto it = std::find(p.experts.begin(), end, expert);
        if (it == end) return false;
        std::move(it + 1, end, it); --p.spent; return true;
    }
    static bool earlier(uint64_t epoch_a, int32_t layer_a, uint64_t epoch_b, int32_t layer_b) {
        return epoch_a < epoch_b || (epoch_a == epoch_b && layer_a < layer_b);
    }
    static bool due(uint64_t epoch, int32_t layer, uint64_t consumer_epoch, int32_t consumer_layer) {
        return !earlier(consumer_epoch, consumer_layer, epoch, layer);
    }
    // Refresh-stage routing for lookahead block `kb` targeting `target = layer + kb + 1`.
    // Includes `target == last_moe_layer` (whose plan is created at `last_moe_layer - env_horizon`
    // and near-refined at `last_moe_layer - 1`, where the lookahead tensor only has `horizon == 1`
    // trailing block left).
    static bool should_refresh_far(
            bool refresh_enabled, int32_t horizon, int32_t kb,
            int32_t target, int32_t last_moe_layer) {
        return refresh_enabled && horizon > 1 && kb + 1 == horizon && target <= last_moe_layer;
    }
    static bool should_refresh_near(
            bool refresh_enabled, int32_t horizon, int32_t env_horizon, int32_t kb,
            int32_t target, int32_t first_moe_layer, int32_t last_moe_layer, bool extra_h1_front) {
        if (!refresh_enabled || kb != 0 || target > last_moe_layer || extra_h1_front) {
            return false;
        }
        return horizon > 1 || (env_horizon > 1 && target - env_horizon >= first_moe_layer);
    }
};

// Precision-gated multi-token lookahead candidate filter.
//
// Motivation:
//   During speculative verification (rows = M, e.g. 6), an unfiltered union of
//   top-depth experts across all M rows produces 40-60+ candidates per layer
//   and ranks noisy single-token tail guesses ahead of experts agreed upon by
//   multiple rows. On high-byte packs (Q4_K ~1.8 MiB/expert) this wastes
//   59%+ of UFS prefetch reads and evicts hot resident experts.
//
// Scoring:
//   Each valid expert within the scanned rank window accumulates rank weights
//   across distinct rows plus a cross-token consensus bonus:
//     score(e) = sum_{r in rows(e)} rank_weight(best_rank_in_row)
//                + (votes(e) > 1 ? (votes(e) - 1) * 8 : 0)
//   Confidence gate (rows > 1):
//     - far_horizon (k >= 2): scans top-6 ranks; admits only votes >= 2 OR best_rank <= 1.
//     - near (k == 1):        scans top-8 ranks; admits only votes >= 2 OR best_rank <= 3.
//   Single-row (rows == 1): preserves deduplicated rank order up to scan_width.
//   Zero heap allocations on steady-state decode for n_expert <= 512.
inline void precision_filter_predicted_experts(
        const int32_t * all_ids,
        int32_t rows,
        int32_t ranks_total,
        int32_t kb,
        int32_t block_stride,
        int32_t active_width,
        int32_t n_expert,
        bool far_horizon,
        std::vector<int32_t> & pred,
        int32_t max_candidates = 0,
        size_t all_ids_len = std::numeric_limits<size_t>::max()) {
    pred.clear();
    if (!all_ids || rows <= 0 || block_stride <= 0 || active_width <= 0 ||
        ranks_total <= 0 || kb < 0 || n_expert <= 0) {
        return;
    }
    if ((uint64_t) kb + 1 > (uint64_t) ranks_total / (uint64_t) block_stride) {
        return;
    }
    const int32_t width = std::min(block_stride, active_width);
    const size_t base = (size_t) kb * (size_t) block_stride;
    const int32_t scan_w = std::min<int32_t>(width, far_horizon ? (rows == 1 ? 4 : 6) : 8);
    if (all_ids_len != std::numeric_limits<size_t>::max()) {
        const size_t min_last_row = base + (size_t) scan_w;
        if (all_ids_len < min_last_row) {
            return;
        }
        const size_t rem = all_ids_len - min_last_row;
        if ((size_t) (rows - 1) > rem / (size_t) ranks_total) {
            return;
        }
    }

    static constexpr int32_t kRankWeights[8] = { 16, 12, 9, 7, 5, 4, 3, 2 };
    auto rank_weight = [](int32_t r) -> int32_t {
        return (r >= 0 && r < 8) ? kRankWeights[r] : 1;
    };

    if (rows == 1) {
        const int32_t out_cap = max_candidates > 0 ? std::min(scan_w, max_candidates) : scan_w;
        for (int32_t rank = 0; rank < scan_w && (int32_t) pred.size() < out_cap; ++rank) {
            const int32_t expert = all_ids[base + (size_t) rank];
            if (expert < 0 || expert >= n_expert) {
                continue;
            }
            if (std::find(pred.begin(), pred.end(), expert) == pred.end()) {
                pred.push_back(expert);
            }
        }
        return;
    }

    const int32_t max_single_rank = far_horizon ? 1 : 3;

    struct candidate {
        int32_t expert;
        int32_t score;
        int32_t votes;
        int32_t best_rank;
        int64_t first_pos;
    };

    // Fast zero-allocation stack storage for standard MoE expert counts (<= 512).
    // Leave stack arrays uninitialized and memset only the active n_expert index
    // slots (avoids redundant zero-init on every 80x/step invocation).
    static constexpr int32_t kStackMaxExperts = 512;
    int32_t   stack_idx[kStackMaxExperts];
    int32_t   stack_row_mark[kStackMaxExperts];
    candidate stack_cands[kStackMaxExperts];
    std::vector<int32_t> heap_idx;
    std::vector<int32_t> heap_row_mark;
    std::vector<candidate> heap_cands;

    int32_t * expert_to_cand = nullptr;
    int32_t * row_mark = nullptr;
    candidate * cands = nullptr;
    if (n_expert <= kStackMaxExperts) {
        std::memset(stack_idx, 0xFF, (size_t) n_expert * sizeof(int32_t));
        std::memset(stack_row_mark, 0xFF, (size_t) n_expert * sizeof(int32_t));
        expert_to_cand = stack_idx;
        row_mark       = stack_row_mark;
        cands          = stack_cands;
    } else {
        heap_idx.assign((size_t) n_expert, -1);
        heap_row_mark.assign((size_t) n_expert, -1);
        heap_cands.resize((size_t) n_expert);
        expert_to_cand = heap_idx.data();
        row_mark       = heap_row_mark.data();
        cands          = heap_cands.data();
    }

    int32_t n_cands = 0;
    for (int32_t row = 0; row < rows; ++row) {
        const size_t row_off = (size_t) row * (size_t) ranks_total + base;
        for (int32_t rank = 0; rank < scan_w; ++rank) {
            const int32_t expert = all_ids[row_off + (size_t) rank];
            if (expert < 0 || expert >= n_expert) {
                continue;
            }
            // Deduplicate repeated appearances within the same row (keep best rank).
            if (row_mark[expert] == row) {
                continue;
            }
            row_mark[expert] = row;
            int32_t ci = expert_to_cand[expert];
            const int64_t pos = (int64_t) rank * (int64_t) rows + (int64_t) row;
            if (ci < 0) {
                ci = n_cands++;
                expert_to_cand[expert] = ci;
                cands[ci].expert    = expert;
                cands[ci].score     = 0;
                cands[ci].votes     = 0;
                cands[ci].best_rank = rank;
                cands[ci].first_pos = pos;
            } else {
                if (rank < cands[ci].best_rank) {
                    cands[ci].best_rank = rank;
                }
                if (pos < cands[ci].first_pos) {
                    cands[ci].first_pos = pos;
                }
            }
            cands[ci].score += rank_weight(rank);
            ++cands[ci].votes;
        }
    }

    // Apply cross-token consensus bonus and precision confidence gate in-place.
    int32_t kept = 0;
    for (int32_t i = 0; i < n_cands; ++i) {
        auto & c = cands[i];
        if (c.votes < 2 && c.best_rank > max_single_rank) {
            continue;
        }
        if (c.votes > 1) {
            c.score += (c.votes - 1) * 8;
        }
        if (kept != i) {
            cands[kept] = c;
        }
        ++kept;
    }

    std::sort(cands, cands + kept, [](const candidate & a, const candidate & b) {
        if (a.score != b.score)         return a.score > b.score;
        if (a.votes != b.votes)         return a.votes > b.votes;
        if (a.best_rank != b.best_rank) return a.best_rank < b.best_rank;
        return a.first_pos < b.first_pos;
    });

    const int32_t emit_n = (max_candidates > 0 && kept > max_candidates) ? max_candidates : kept;
    if ((int32_t) pred.capacity() < emit_n) {
        pred.reserve((size_t) emit_n);
    }
    for (int32_t i = 0; i < emit_n; ++i) {
        pred.push_back(cands[i].expert);
    }
}

} // namespace llama_moe
