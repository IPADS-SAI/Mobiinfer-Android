#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <vector>

namespace llama_moe {

struct progressive_boot_config {
    bool    enabled           = false;
    int32_t boot_window_slots = 64;
    int32_t step_chunks       = 8;
    int32_t step_budget_ms    = 25;
};

struct progressive_boot_chunk_op {
    int32_t pl    = 0;
    int32_t chunk = 0;
};

struct progressive_boot_plan {
    int32_t boot_chunks_per_layer = 0;
    int32_t sync_cap_chunks       = 0;
    int32_t target_chunks         = 0;
    std::vector<progressive_boot_chunk_op> sync_ops;
    std::vector<progressive_boot_chunk_op> deferred_ops;
};

// Builds the exact chunk preallocation order (matching both uniform and
// non-uniform entropy-weighted init_chunk_paging layouts) and splits it into:
//   - `sync_ops`: fast-boot prefix up to `boot_window_slots` per layer
//   - `deferred_ops`: remaining growth chunks expanded smoothly after ready
//
// Invariant: applying `sync_ops` followed by `deferred_ops` yields the exact
// same per-layer chunk residency as synchronous full prealloc.
inline progressive_boot_plan plan_progressive_boot(
        int32_t n_pl,
        int32_t base_n,
        int32_t chunks_per_layer,
        int32_t chunk_slots,
        int32_t prealloc_cap_chunks,
        const std::vector<int32_t> & prealloc_order,
        const std::vector<int32_t> & target_wt,
        const std::vector<int32_t> & evict_prio,
        bool any_evict_weight,
        const progressive_boot_config & cfg) {
    progressive_boot_plan plan{};
    if (n_pl <= 0 || chunks_per_layer <= 0 || chunk_slots <= 0 || base_n < 0) {
        return plan;
    }
    const int32_t max_total_chunks = n_pl * chunks_per_layer;
    const int32_t base_total = n_pl * base_n;
    const int32_t cap = std::max(base_total, std::min(max_total_chunks, prealloc_cap_chunks));
    plan.target_chunks = cap;

    std::vector<int32_t> order = prealloc_order;
    if ((int32_t) order.size() != n_pl) {
        order.resize((size_t) n_pl);
        for (int32_t pl = 0; pl < n_pl; ++pl) order[(size_t) pl] = pl;
    }

    // Build full ordered growth sequence matching init_chunk_paging().
    std::vector<progressive_boot_chunk_op> all_ops;
    if (cap > base_total) {
        all_ops.reserve((size_t) (cap - base_total));
    }

    const bool non_uniform = any_evict_weight && cap < max_total_chunks &&
                             (int32_t) target_wt.size() == n_pl &&
                             (int32_t) evict_prio.size() == n_pl;
    if (non_uniform) {
        std::vector<int32_t> res_c((size_t) n_pl, base_n);
        int32_t resident = base_total;
        int32_t floor_c = base_n;
        if (chunks_per_layer >= 3 && cap >= n_pl * 3) {
            floor_c = std::max<int32_t>(floor_c, 3);
        } else if (chunks_per_layer >= 2 && cap >= n_pl * 2) {
            floor_c = std::max<int32_t>(floor_c, 2);
        }
        if (floor_c > base_n) {
            for (int32_t g = base_n; g < floor_c && resident < cap; ++g) {
                for (int32_t oi = 0; oi < n_pl && resident < cap; ++oi) {
                    const int32_t pl = order[(size_t) oi];
                    all_ops.push_back({pl, g});
                    res_c[(size_t) pl] = g + 1;
                    ++resident;
                }
            }
        }
        double sum_wt = 0.0;
        int32_t n_wt = 0;
        for (int32_t pl = 0; pl < n_pl; ++pl) {
            if (target_wt[(size_t) pl] > 0) {
                sum_wt += (double) target_wt[(size_t) pl];
                ++n_wt;
            }
        }
        const double mean_wt = n_wt > 0 ? sum_wt / (double) n_wt : 100.0;
        const double avg_slots = (double) cap * (double) chunk_slots / (double) std::max(1, n_pl);
        std::vector<double> desired_slots((size_t) n_pl, avg_slots);
        for (int32_t pl = 0; pl < n_pl; ++pl) {
            const double w = target_wt[(size_t) pl] > 0 ? (double) target_wt[(size_t) pl] : mean_wt;
            desired_slots[(size_t) pl] = w * (avg_slots / mean_wt);
        }
        while (resident < cap) {
            int32_t best_pl = -1;
            double best_def = -1e18;
            for (int32_t pl = 0; pl < n_pl; ++pl) {
                if (res_c[(size_t) pl] >= chunks_per_layer) continue;
                const double def = desired_slots[(size_t) pl] - (double) res_c[(size_t) pl] * (double) chunk_slots;
                if (best_pl < 0 || def > best_def + 1e-6 ||
                    (std::abs(def - best_def) <= 1e-6 && evict_prio[(size_t) pl] < evict_prio[(size_t) best_pl])) {
                    best_pl = pl;
                    best_def = def;
                }
            }
            if (best_pl < 0) break;
            all_ops.push_back({best_pl, res_c[(size_t) best_pl]});
            ++res_c[(size_t) best_pl];
            ++resident;
        }
    } else {
        int32_t resident = base_total;
        for (int32_t g = base_n; g < chunks_per_layer && resident < cap; ++g) {
            for (int32_t oi = 0; oi < n_pl && resident < cap; ++oi) {
                const int32_t pl = order[(size_t) oi];
                all_ops.push_back({pl, g});
                ++resident;
            }
        }
    }

    if (!cfg.enabled) {
        plan.boot_chunks_per_layer = chunks_per_layer;
        plan.sync_cap_chunks = cap;
        plan.sync_ops = std::move(all_ops);
        return plan;
    }

    const int32_t want_slots = std::max(1, cfg.boot_window_slots);
    const int32_t boot_c = std::clamp(
            (want_slots + chunk_slots - 1) / chunk_slots,
            base_n,
            chunks_per_layer);
    const int32_t sync_cap = std::max(base_total, std::min(cap, n_pl * boot_c));
    const size_t sync_growth = (size_t) std::max(0, sync_cap - base_total);
    const size_t split = std::min(sync_growth, all_ops.size());

    plan.boot_chunks_per_layer = boot_c;
    plan.sync_cap_chunks = sync_cap;
    plan.sync_ops.assign(all_ops.begin(), all_ops.begin() + (std::ptrdiff_t) split);
    plan.deferred_ops.assign(all_ops.begin() + (std::ptrdiff_t) split, all_ops.end());
    return plan;
}

struct progressive_boot_step_result {
    int32_t allocated_chunks = 0;
    size_t  allocated_bytes  = 0;
    bool    ram_stopped      = false;
    bool    completed_now    = false;
};

// Thread-safe state tracker for deferred progressive-boot expansion.
// Lock-free atomic `pending()` allows zero-overhead checks from pacer/observer
// threads while all mutations execute strictly on the sole context owner thread.
class progressive_boot_state {
public:
    void reset() {
        std::lock_guard<std::mutex> lock(mutex_);
        queue_.clear();
        cursor_ = 0;
        target_chunks_ = 0;
        total_allocated_chunks_ = 0;
        total_allocated_bytes_ = 0;
        start_ns_ = 0;
        pending_.store(false, std::memory_order_release);
    }

    void arm(std::vector<progressive_boot_chunk_op> deferred, int32_t target_chunks, int64_t now_ns_val) {
        std::lock_guard<std::mutex> lock(mutex_);
        queue_ = std::move(deferred);
        cursor_ = 0;
        target_chunks_ = target_chunks;
        total_allocated_chunks_ = 0;
        total_allocated_bytes_ = 0;
        start_ns_ = now_ns_val;
        pending_.store(!queue_.empty(), std::memory_order_release);
    }

    bool pending() const {
        return pending_.load(std::memory_order_acquire);
    }

    size_t remaining() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return cursor_ < queue_.size() ? (queue_.size() - cursor_) : 0;
    }

    int32_t target_chunks() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return target_chunks_;
    }

    int32_t total_allocated_chunks() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return total_allocated_chunks_;
    }

    size_t total_allocated_bytes() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return total_allocated_bytes_;
    }

    int64_t start_ns() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return start_ns_;
    }

    void cancel() {
        std::lock_guard<std::mutex> lock(mutex_);
        cursor_ = queue_.size();
        pending_.store(false, std::memory_order_release);
    }

    // Executes one bounded expansion slice.
    // - `is_already_resident(pl, chunk)` returns true if chunk is already mapped.
    // - `can_alloc_more()` returns false to pause/stop on RAM reserve or budget cap.
    // - `alloc_chunk(pl, chunk)` allocates & maps one chunk, returning bytes (>0) or 0 on failure.
    // - `now_ns_fn()` returns monotonic timestamp in ns.
    template <typename ResidentFn, typename CanAllocFn, typename AllocFn, typename NowNsFn>
    progressive_boot_step_result run_step(
            int32_t max_chunks,
            int32_t max_ms,
            ResidentFn && is_already_resident,
            CanAllocFn && can_alloc_more,
            AllocFn && alloc_chunk,
            NowNsFn && now_ns_fn) {
        progressive_boot_step_result res{};
        if (!pending_.load(std::memory_order_acquire)) {
            return res;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        if (cursor_ >= queue_.size()) {
            pending_.store(false, std::memory_order_release);
            return res;
        }

        const int32_t limit_chunks = std::max<int32_t>(1, max_chunks);
        const int64_t t_begin = now_ns_fn();
        const int64_t deadline = max_ms > 0 ? (t_begin + (int64_t) max_ms * 1000000LL) : 0;

        while (cursor_ < queue_.size() && res.allocated_chunks < limit_chunks) {
            if (deadline > 0 && res.allocated_chunks > 0 && now_ns_fn() >= deadline) {
                break;
            }
            const auto op = queue_[cursor_];
            if (is_already_resident(op.pl, op.chunk)) {
                ++cursor_;
                continue;
            }
            if (!can_alloc_more()) {
                res.ram_stopped = true;
                cursor_ = queue_.size();
                break;
            }
            const size_t bytes = alloc_chunk(op.pl, op.chunk);
            if (bytes == 0) {
                res.ram_stopped = true;
                cursor_ = queue_.size();
                break;
            }
            ++cursor_;
            ++res.allocated_chunks;
            res.allocated_bytes += bytes;
            ++total_allocated_chunks_;
            total_allocated_bytes_ += bytes;
        }

        if (cursor_ >= queue_.size()) {
            pending_.store(false, std::memory_order_release);
            res.completed_now = true;
        }
        return res;
    }

private:
    mutable std::mutex mutex_;
    std::vector<progressive_boot_chunk_op> queue_;
    size_t  cursor_ = 0;
    int32_t target_chunks_ = 0;
    int32_t total_allocated_chunks_ = 0;
    size_t  total_allocated_bytes_ = 0;
    int64_t start_ns_ = 0;
    std::atomic<bool> pending_{false};
};

} // namespace llama_moe
