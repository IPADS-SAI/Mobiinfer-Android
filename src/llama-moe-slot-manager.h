#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace llama_moe {

// Exact O(1) log2-space LRFU (Least Recently/Frequently Used) priority tracker.
//
// Maintains L(e) = log2(sum_i w_i * 2^(t_i / H)) where t_i is the decode token
// clock and H is the half-life in tokens. Because 2^(-t/H) is a positive common
// factor across all experts, L(a) < L(b) iff the decayed frequency score of `a`
// is strictly less than `b`. Consequently, unaccessed experts' keys are
// completely invariant as time advances — zero periodic decay sweeps or heap
// rebuilds are ever required, and double precision never overflows (~10^308).
struct lrfu_tracker {
    static constexpr uint32_t kDefaultHalfLife = 24;

    // Mild router-rank log2 weights: [1.25, 1.15, 1.07, 1.00, 0.95, 0.90, 0.85, 0.80].
    static double rank_log2_bias(int32_t rank) {
        static constexpr double kBias[8] = {
             0.32192809488736235,
             0.20163386116965044,
             0.09761079662642230,
             0.0,
            -0.07400058144377681,
            -0.15200309344504995,
            -0.23446525363702300,
            -0.32192809488736235,
        };
        if (rank < 0) return 0.0;
        return kBias[rank < 8 ? rank : 7];
    }

    static double log2_add_exp2(double a, double b) {
        const double neg_inf = -std::numeric_limits<double>::infinity();
        if (a == neg_inf) return b;
        if (b == neg_inf) return a;
        if (a < b) std::swap(a, b);
        const double diff = b - a;
        if (diff < -53.0) return a;
        return a + std::log2(1.0 + std::exp2(diff));
    }

    void init(int32_t experts, uint32_t half_life_tokens = kDefaultHalfLife) {
        half_life_ = half_life_tokens ? half_life_tokens : kDefaultHalfLife;
        inv_hl_    = 1.0 / (double) half_life_;
        clock_     = 0.0;
        step_id_   = 0;
        touches_   = 0;
        const size_t n = (size_t) std::max<int32_t>(0, experts);
        const double neg_inf = -std::numeric_limits<double>::infinity();
        scores_.assign(n, neg_inf);
        step_base_.assign(n, neg_inf);
        step_stamp_.assign(n, 0);
        step_best_rank_.assign(n, 255);
    }

    bool active() const { return !scores_.empty(); }
    uint32_t half_life() const { return half_life_; }
    uint64_t touches() const { return touches_; }
    double clock() const { return clock_; }

    // Advance the token clock once at the beginning of a decode step (n_rows = 1
    // for AR decode, M for M-row speculative verify). Deduplicates multi-row hits
    // within the same step while retaining each expert's best (lowest) router rank.
    void begin_step(int32_t n_rows = 1) {
        if (!active()) return;
        ++step_id_;
        clock_ += (double) std::max<int32_t>(1, n_rows);
    }

    void touch(int32_t expert, int32_t rank = -1) {
        if (!active() || expert < 0 || (size_t) expert >= scores_.size()) return;
        const size_t idx = (size_t) expert;
        if (step_id_ == 0) {
            // Standalone touch() without begin_step(): advance by 1/8 token (top-k=8).
            clock_ += 0.125;
            const double inc = clock_ * inv_hl_ + rank_log2_bias(rank);
            scores_[idx] = log2_add_exp2(scores_[idx], inc);
            ++touches_;
            return;
        }
        const uint8_t eff_rank = rank < 0 ? 254 : (uint8_t) std::min<int32_t>(rank, 7);
        if (step_stamp_[idx] != step_id_) {
            step_stamp_[idx]     = step_id_;
            step_base_[idx]      = scores_[idx];
            step_best_rank_[idx] = eff_rank;
            const double inc = clock_ * inv_hl_ + rank_log2_bias(rank);
            scores_[idx] = log2_add_exp2(step_base_[idx], inc);
            ++touches_;
        } else if (eff_rank < step_best_rank_[idx]) {
            step_best_rank_[idx] = eff_rank;
            const double inc = clock_ * inv_hl_ + rank_log2_bias(rank);
            scores_[idx] = log2_add_exp2(step_base_[idx], inc);
        }
    }

    double score(int32_t expert) const {
        if (expert >= 0 && (size_t) expert < scores_.size()) {
            return scores_[(size_t) expert];
        }
        return -std::numeric_limits<double>::infinity();
    }

private:
    uint32_t half_life_ = kDefaultHalfLife;
    double   inv_hl_    = 1.0 / (double) kDefaultHalfLife;
    double   clock_     = 0.0;
    uint64_t step_id_   = 0;
    uint64_t touches_   = 0;
    std::vector<double>   scores_;
    std::vector<double>   step_base_;
    std::vector<uint64_t> step_stamp_;
    std::vector<uint8_t>  step_best_rank_;
};

// The caller holds one layer mutex for every operation. No method takes a queue
// lock or performs IO. Queued requests own no slot; only Loading owns a writer.
class slot_manager {
public:
    enum class phase { absent, queued, loading, resident, failed, cancelled };
    enum class origin { prefetch, demand, prewarm };
    /// Window eviction policy:
    ///   - lru  = baseline recency (slot.age);
    ///   - lfu  = (expert access count, age) with optional halving every decay_period;
    ///   - lrfu = O(1) log2-space LRFU with smooth exponential decay (half-life = decay_period tokens).
    enum class evict_policy { lru, lfu, lrfu };
    static constexpr uint32_t kDefaultLrfuHalfLife = lrfu_tracker::kDefaultHalfLife;
    enum class outcome { created, coalesced, promoted, joined, reused, stale, capacity, selected, writer_limit };
    struct ticket {
        int32_t expert = -1;
        int32_t slot = -1;
        uint64_t binding = 0;
        uint64_t generation = 0;
        explicit operator bool() const { return expert >= 0 && generation != 0; }
    };
    struct provenance { uint64_t epoch = 0, job = 0; };
    struct observation {
        phase state = phase::absent;
        ticket request;
        origin owner = origin::prefetch;
        provenance producer;
    };
    struct result {
        ticket request;
        ticket previous; // queued ticket promoted, or resident victim evicted
        ticket victim;
        outcome action = outcome::stale;
        bool owner = false;
        bool probation_victim = false;
    };
    struct probation_counters { uint64_t promotions = 0, demand_victims = 0; };
    struct pf_utility_counters { uint64_t used = 0, wasted_evict = 0; };
    /// `LLAMA_MOE_LIVE_UNION` 的准入视图。只读，不改任何状态；调用方必须持层锁。
    /// 语义见 llama-moe-live-union.h：capacity 之外的三项对应 avail/evictable 的分母。
    struct occupancy {
        int32_t resident  = 0;   // 常驻（含受保护、含本批要用的）
        int32_t loading   = 0;   // 在途写者占住的槽（不可淘汰、不可复用）
        int32_t pinned    = 0;   // 常驻但受保护（pin/lease/persistent）且不属于本批
        int32_t evictable = 0;   // 常驻、不属于本批、可被 LRU 淘汰
    };

private:
    struct entry {
        observation value;
        std::exception_ptr error;
        uint32_t pins = 0;
        bool persistent = false;
        bool hint = false;
        uint64_t selected_stamp = 0;
    };
    struct slot {
        ticket owner;
        uint64_t age = 0;
        int32_t heap = -1, position = -1;
        int32_t region = 0;
        bool pf_unselected = false;
        bool pf_fresh = false;
        bool backed = true;
    };
    std::mutex & mutex;
    std::condition_variable changed;
    std::vector<entry> entries;
    std::vector<slot> slots;
    // 0/1: free cache/staging; 2/3: unhinted; 4/5: hinted.
    // Indexed, reserved heaps preserve exact age ordering when a hint/pin
    // changes. No heap node allocation and no expert/window victim scan.
    // 6/7: unselected PF residents, used only by demand-time probation.
    std::array<std::vector<int32_t>, 8> heaps;
    std::vector<int32_t> selected, hinted;
    size_t selected_count = 0, hinted_count = 0;
    uint64_t binding = 1, generation = 0, age = 0, selected_stamp = 0;
    uint32_t loading_count = 0, prefetch_loading = 0, pin_count = 0;
    // LFU / LRFU 状态：freq 只对 lfu 分配；lrfu 只对 lrfu 分配。
    evict_policy policy = evict_policy::lru;
    uint32_t decay_period = 0;
    uint64_t freq_touch = 0;
    std::vector<uint32_t> freq;
    lrfu_tracker lrfu;
    uint64_t n_lfu_touch = 0, n_lfu_decay = 0;
    int32_t prefetch_limit;
    int32_t cache_slots;
    std::atomic<int32_t> backed_count;
    bool unified;
    bool pf_probation;
    probation_counters probation;
    pf_utility_counters pf_utility;

    void check_expert(int32_t expert) const {
        if (expert < 0 || (size_t) expert >= entries.size()) throw std::out_of_range("MoE expert outside request table");
    }
    static bool same(ticket a, ticket b) {
        return a.expert == b.expert && a.binding == b.binding && a.generation == b.generation;
    }
    bool current(ticket t) const {
        return t && t.binding == binding && (size_t) t.expert < entries.size() && same(entries[t.expert].value.request, t);
    }
    bool before(int32_t a, int32_t b, int32_t heap) const {
        if (heap < 2) return a < b;
        // Probation heaps (6/7: unselected prefetches) keep pure age ordering so
        // stale unused prefetches are reclaimed first and newly-prefetched siblings
        // of the same job never cannibalize each other ahead of older residents.
        if (heap >= 6) {
            if (slots[a].age != slots[b].age) return slots[a].age < slots[b].age;
            return a < b;
        }
        // Explicitly demoted slots (age == 0 via demote()) always sort before active slots.
        const bool a_dem = (slots[a].age == 0);
        const bool b_dem = (slots[b].age == 0);
        if (a_dem != b_dem) return a_dem;
        if (policy == evict_policy::lfu) {
            // 常驻堆按 (访问次数, age) 排序：先淘汰最不常用的，同频再淘汰最久未用的。
            const uint32_t fa = freq_of(a), fb = freq_of(b);
            if (fa != fb) return fa < fb;
        } else if (policy == evict_policy::lrfu) {
            // Exact log2-space LRFU ordering (strict weak ordering; -inf == -inf).
            const double la = lrfu_of(a), lb = lrfu_of(b);
            if (la != lb) return la < lb;
        }
        if (slots[a].age != slots[b].age) return slots[a].age < slots[b].age;
        return a < b;
    }
    uint32_t freq_of(int32_t slot) const {
        const auto & o = slots[slot].owner;
        return o && (size_t) o.expert < freq.size() ? freq[(size_t) o.expert] : 0;
    }
    double lrfu_of(int32_t slot) const {
        const auto & o = slots[slot].owner;
        return o ? lrfu.score(o.expert) : -std::numeric_limits<double>::infinity();
    }
    /// 记一次访问；到衰减周期就把所有计数减半并重建常驻堆（键变了必须重排）。
    void account(int32_t expert) {
        if (policy != evict_policy::lfu) return;
        ++freq[(size_t) expert];
        ++n_lfu_touch;
        if (decay_period && ++freq_touch >= decay_period) { freq_touch = 0; decay(); }
    }
    void decay() {
        for (auto & f : freq) f >>= 1;
        for (size_t h = 2; h < heaps.size(); ++h) {
            auto & v = heaps[h];
            for (size_t i = v.size() / 2; i-- > 0;) sift_down((int32_t) h, i);
        }
        ++n_lfu_decay;
    }
    void exchange(int32_t heap, size_t a, size_t b) {
        auto & h = heaps[heap];
        const int32_t tmp = h[a]; h[a] = h[b]; h[b] = tmp;
        slots[h[a]].position = (int32_t) a; slots[h[b]].position = (int32_t) b;
    }
    void sift_up(int32_t heap, size_t i) {
        while (i && before(heaps[heap][i], heaps[heap][(i - 1) / 2], heap)) {
            exchange(heap, i, (i - 1) / 2); i = (i - 1) / 2;
        }
    }
    void sift_down(int32_t heap, size_t i) {
        auto & h = heaps[heap];
        for (;;) {
            size_t best = i, left = i * 2 + 1, right = left + 1;
            if (left < h.size() && before(h[left], h[best], heap)) best = left;
            if (right < h.size() && before(h[right], h[best], heap)) best = right;
            if (best == i) return;
            exchange(heap, i, best); i = best;
        }
    }
    void remove(int32_t s) {
        auto & node = slots[s];
        if (node.heap < 0) return;
        const int32_t heap = node.heap;
        auto & h = heaps[heap];
        const size_t i = (size_t) node.position;
        exchange(heap, i, h.size() - 1); h.pop_back();
        node.heap = node.position = -1;
        if (i < h.size()) {
            if (i && before(h[i], h[(i - 1) / 2], heap)) sift_up(heap, i);
            else sift_down(heap, i);
        }
    }
    void insert(int32_t s, int32_t heap) {
        auto & node = slots[s];
        if (node.heap >= 0) throw std::logic_error("MoE slot present in two allocator sets");
        node.heap = heap; node.position = (int32_t) heaps[heap].size();
        heaps[heap].push_back(s); sift_up(heap, heaps[heap].size() - 1);
    }
    void make_available(int32_t expert) {
        const auto & e = entries[expert];
        if (e.value.state == phase::resident && !e.pins && !e.persistent) {
            const auto & s = slots[e.value.request.slot];
            insert(e.value.request.slot, (pf_probation && s.pf_unselected ? 6 : e.hint ? 4 : 2) + s.region);
        }
    }
    int32_t pick_pair(int32_t first, int32_t regions) const {
        int32_t chosen = -1;
        for (int32_t r = 0; r < 2; ++r) {
            if (!(regions & (1 << r)) || heaps[first + r].empty()) continue;
            const int32_t s = heaps[first + r][0];
            if (chosen < 0 || before(s, chosen, first)) chosen = s;
        }
        return chosen;
    }
    int32_t choose(origin who, bool cache_only) const {
        const int regions = cache_only ? 1 : unified ? 3 : who == origin::prefetch ? 2 : 1;
        int32_t s = pick_pair(0, regions);
        if (s >= 0) return s;
        const int32_t unused_pf = pf_probation ? pick_pair(6, regions) : -1;
        if (who == origin::demand && unused_pf >= 0) return unused_pf;
        s = pick_pair(2, regions);
        const int32_t hinted = pick_pair(4, regions);
        // Match upstream: demand protects predictions in its first eviction
        // pass; background/prewarm allocation uses the oldest eligible slot.
        if (s < 0 || (who != origin::demand && hinted >= 0 && before(hinted, s, 2))) s = hinted;
        // PF/prewarm retain pure age comparison against probation slots: a new PF
        // must not immediately evict the earlier members of its own job merely
        // because they are unselected (or have -inf LRFU / 0 LFU score).
        if (who != origin::demand && unused_pf >= 0 && (s < 0 || slots[unused_pf].age < slots[s].age)) s = unused_pf;
        return s;
    }
    ticket evict(int32_t s) {
        remove(s);
        const ticket previous = slots[s].owner;
        if (previous) {
            auto & e = entries[previous.expert];
            if (e.value.state != phase::resident || e.pins || e.persistent) throw std::logic_error("MoE evicted a live slot");
            e.value.state = phase::absent;
        }
        slots[s].owner = {};
        slots[s].pf_unselected = false;
        if (slots[s].pf_fresh) {
            ++pf_utility.wasted_evict;
            slots[s].pf_fresh = false;
        }
        return previous;
    }
    result start(int32_t expert, origin who, provenance producer, bool preserve_request, bool cache_only) {
        auto & e = entries[expert];
        if (who == origin::prefetch && prefetch_loading >= (uint32_t) prefetch_limit) {
            return {{}, e.value.request, {}, outcome::writer_limit, false};
        }
        const int32_t s = choose(who, cache_only);
        if (s < 0) return {{}, e.value.request, {}, outcome::capacity, false};
        const ticket previous = e.value.state == phase::queued ? e.value.request : ticket{};
        const bool probation_victim = pf_probation && who == origin::demand && slots[s].pf_unselected;
        const ticket victim = evict(s);
        if (probation_victim) ++probation.demand_victims;
        const uint64_t g = preserve_request ? e.value.request.generation : ++generation;
        const ticket t = {expert, s, binding, g};
        e.value = {phase::loading, t, who, producer}; e.error = {};
        slots[s].owner = t; slots[s].pf_unselected = pf_probation && who == origin::prefetch;
        slots[s].pf_fresh = (who == origin::prefetch); ++loading_count;
        if (who == origin::prefetch) ++prefetch_loading;
        return {t, previous, victim, previous && !preserve_request ? outcome::promoted : outcome::created, true, probation_victim};
    }
    bool writing(ticket t) const {
        return current(t) && t.slot >= 0 && (size_t) t.slot < slots.size() &&
            entries[t.expert].value.state == phase::loading && entries[t.expert].value.request.slot == t.slot && same(slots[t.slot].owner, t);
    }

public:
    slot_manager(std::mutex & mutex, int32_t experts, int32_t count, int32_t cache, bool unified, int32_t pf_limit = -1,
                 bool pf_probation = false, evict_policy policy_ = evict_policy::lru, uint32_t decay_period_ = 0) :
        mutex(mutex), entries((size_t) experts), slots((size_t) count), selected((size_t) experts),
        hinted((size_t) experts), policy(policy_),
        decay_period(policy_ == evict_policy::lrfu && decay_period_ == 0 ? kDefaultLrfuHalfLife : decay_period_),
        prefetch_limit(pf_limit < 0 ? count : pf_limit), cache_slots(cache),
        backed_count(count), unified(unified), pf_probation(pf_probation) {
        if (policy == evict_policy::lfu) freq.assign((size_t) experts, 0);
        if (policy == evict_policy::lrfu) lrfu.init(experts, decay_period);
        if (experts <= 0 || count <= 0 || cache < 0 || cache > count) throw std::invalid_argument("invalid MoE slot-manager dimensions");
        for (size_t h = 0; h < (pf_probation ? heaps.size() : 6); ++h) heaps[h].reserve((size_t) count);
        for (int32_t s = 0; s < count; ++s) { slots[s].region = s >= cache; insert(s, slots[s].region); }
    }
    uint64_t binding_generation() const { return binding; }
    probation_counters probation_stats() const { return probation; }
    pf_utility_counters pf_utility_stats() const { return pf_utility; }
    const char * evict_policy_name() const {
        return policy == evict_policy::lrfu ? "lrfu"
             : policy == evict_policy::lfu  ? "lfu" : "lru";
    }
    uint32_t evict_decay_period() const { return decay_period; }
    uint64_t evict_touches() const { return policy == evict_policy::lrfu ? lrfu.touches() : n_lfu_touch; }
    uint64_t evict_decays() const { return n_lfu_decay; }
    double lrfu_score(int32_t expert) const { return lrfu.score(expert); }
    void begin_step(int32_t n_rows = 1) {
        if (policy == evict_policy::lrfu) lrfu.begin_step(n_rows);
    }
    uint32_t writers() const { return loading_count; }
    uint32_t prefetch_writers() const { return prefetch_loading; }
    void set_prefetch_limit(int32_t limit) {
        if (limit < 0 || (size_t) limit > slots.size() || prefetch_loading) {
            throw std::logic_error("cannot change a live MoE prefetch writer budget");
        }
        prefetch_limit = limit;
    }
    uint32_t pins() const { return pin_count; }
    bool is_backed(int32_t s) const {
        return s >= 0 && (size_t) s < slots.size() && slots[(size_t) s].backed;
    }
    int32_t backed_slots() const { return backed_count.load(std::memory_order_acquire); }
    int32_t expert_count() const { return (int32_t) entries.size(); }
    bool is_pinned(int32_t expert) const {
        return expert >= 0 && (size_t) expert < entries.size() &&
               (entries[(size_t) expert].pins > 0 || entries[(size_t) expert].persistent);
    }
    // Protected by the layer mutex. A loan loses each resident at most
    // once until its next successful installation (including cold fill).
    std::vector<uint8_t> loaned;
    uint64_t displaced = 0, reinstalled = 0, demand_reinstalled = 0;
    void mark_loan(int first, int last) {
        if (loaned.empty()) loaned.resize(entries.size());
        for (int i = first; i < last; ++i) {
            const auto o = slot_owner(i);
            if (o.state != phase::resident) continue;
            loaned[o.request.expert] = 1;
            ++displaced;
        }
    }
    uint64_t loan_cost(int first, int last) const {
        uint64_t cost = 0;
        for (int i = first; i < last; ++i) {
            if (slot_owner(i).state != phase::resident) continue;
            const auto stamp = slots[i].age;
            cost += 1 + (stamp ? slots.size() - std::min<uint64_t>(slots.size(), age - stamp) : 0);
        }
        return cost;
    }
    bool range_releasable(int32_t first, int32_t last) const {
        const int32_t lo = std::max<int32_t>(0, first);
        const int32_t hi = std::min<int32_t>((int32_t) slots.size(), last);
        for (int32_t s = lo; s < hi; ++s) {
            const auto & o = slots[(size_t) s].owner;
            if (!o) continue;
            const auto & e = entries[(size_t) o.expert];
            if (e.value.state == phase::loading || e.pins > 0 || e.persistent) return false;
        }
        return true;
    }
    // Cold / quiescent-boundary chunk backing transition. Unbacked slots are
    // removed from all allocator heaps so choose() never hands them out.
    void set_slot_backed_range(int32_t first, int32_t last, bool on) {
        const int32_t lo = std::max<int32_t>(0, first);
        const int32_t hi = std::min<int32_t>((int32_t) slots.size(), last);
        if (on) {
            for (int32_t s = lo; s < hi; ++s) {
                if (!slots[(size_t) s].backed) {
                    slots[(size_t) s].backed = true;
                    backed_count.fetch_add(1, std::memory_order_release);
                    insert(s, slots[(size_t) s].region);
                }
            }
        } else {
            if (!range_releasable(lo, hi)) {
                throw std::logic_error("cannot unback a live or pinned MoE slot range");
            }
            for (int32_t s = lo; s < hi; ++s) {
                if (slots[(size_t) s].backed) {
                    evict(s);
                    slots[(size_t) s].backed = false;
                    backed_count.fetch_sub(1, std::memory_order_release);
                }
            }
        }
    }
    /// 供 live-union 准入统计用：`requested` 是本批并集位图（可为 null）。
    /// 只数状态，不移动任何堆/槽 —— 判定的后果仍由 acquire() 的 LRU 淘汰执行。
    occupancy occupancy_of(const uint8_t * requested) const {
        occupancy o;
        o.loading = (int32_t) loading_count;
        for (size_t i = 0; i < slots.size(); ++i) {
            const auto & s = slots[i];
            // owner 必须真的指向这一格：陈旧 owner（若出现过）不能被重复计数。
            if (!s.owner || s.owner.slot != (int32_t) i) continue;
            const auto & e = entries[s.owner.expert];
            if (e.value.state != phase::resident) continue;   // loading/queued 不占"常驻"
            ++o.resident;
            const bool used  = requested && requested[(size_t) s.owner.expert] != 0;
            const bool fixed = e.pins != 0 || e.persistent;
            if (used) continue;                               // 本批要用 -> 既不算保护也不算可淘汰
            if (fixed) ++o.pinned;
            else       ++o.evictable;
        }
        return o;
    }
    // The allocator partitions backed slots into free heaps, evictable heaps,
    // writers, and protected residents. Remove this batch's distinct resident
    // experts from their respective occupancy totals.
    occupancy occupancy_of(const int32_t * distinct_ids, size_t count) const {
        occupancy o;
        o.loading = (int32_t) loading_count;
        const size_t free = heaps[0].size() + heaps[1].size();
        o.resident = backed_slots() - o.loading - (int32_t) free;
        for (size_t h = 2; h < heaps.size(); ++h) {
            o.evictable += (int32_t) heaps[h].size();
        }
        o.pinned = o.resident - o.evictable;
        for (size_t i = 0; i < count; ++i) {
            const auto & e = entries[distinct_ids[i]];
            if (e.value.state == phase::resident) {
                if (e.pins || e.persistent) {
                    --o.pinned;
                } else {
                    --o.evictable;
                }
            }
        }
        return o;
    }
    const int32_t * selected_ids() const { return selected.data(); }
    size_t selected_size() const { return selected_count; }
    observation lookup(int32_t expert) const { check_expert(expert); return entries[expert].value; }
    int32_t resident_slot(int32_t expert) const {
        const auto o = lookup(expert); return o.state == phase::resident ? o.request.slot : -1;
    }
    observation slot_owner(int32_t s) const {
        if (s < 0 || (size_t) s >= slots.size() || !slots[s].owner) return {};
        return entries[slots[s].owner.expert].value;
    }
    result enqueue(int32_t expert, provenance producer) {
        check_expert(expert); auto & e = entries[expert];
        if (e.value.state == phase::queued || e.value.state == phase::loading || e.value.state == phase::resident) {
            return {e.value.request, {}, {}, outcome::coalesced, false};
        }
        if (e.pins) return {{}, {}, {}, outcome::selected, false};
        const ticket t = {expert, -1, binding, ++generation};
        e.value = {phase::queued, t, origin::prefetch, producer}; e.error = {};
        return {t, {}, {}, outcome::created, false};
    }
    result acquire(int32_t expert, provenance producer, origin who = origin::demand, bool cache_only = false) {
        check_expert(expert); auto & e = entries[expert];
        if (e.value.state == phase::resident) return {e.value.request, {}, {}, outcome::reused, false};
        if (e.value.state == phase::loading) return {e.value.request, {}, {}, outcome::joined, false};
        return start(expert, who, producer, false, cache_only);
    }
    // Zero-evict acquire for shared prefill cold-fill: reuses resident experts
    // or claims ONLY a genuinely empty backed slot from heaps[0] (never evicts).
    result acquire_free_no_evict(int32_t expert, provenance producer, origin who = origin::prewarm, bool cache_only = true) {
        check_expert(expert); auto & e = entries[expert];
        if (e.value.state == phase::resident) return {e.value.request, {}, {}, outcome::reused, false};
        if (e.value.state == phase::loading) return {e.value.request, {}, {}, outcome::joined, false};
        if (who == origin::prefetch && prefetch_loading >= (uint32_t) prefetch_limit) {
            return {{}, e.value.request, {}, outcome::writer_limit, false};
        }
        const int regions = cache_only ? 1 : (unified ? 3 : 1);
        const int32_t s = pick_pair(0, regions);
        if (s < 0) return {{}, e.value.request, {}, outcome::capacity, false};
        const ticket previous = e.value.state == phase::queued ? e.value.request : ticket{};
        remove(s);
        slots[s].owner = {};
        slots[s].pf_unselected = pf_probation && who == origin::prefetch;
        slots[s].pf_fresh = (who == origin::prefetch);
        const uint64_t g = ++generation;
        const ticket t = {expert, s, binding, g};
        e.value = {phase::loading, t, who, producer}; e.error = {};
        slots[s].owner = t; ++loading_count;
        if (who == origin::prefetch) ++prefetch_loading;
        return {t, previous, {}, previous ? outcome::promoted : outcome::created, true, false};
    }
    result start_queued(ticket t) {
        if (!current(t) || entries[t.expert].value.state != phase::queued) return {{}, t, {}, outcome::stale, false};
        const auto producer = entries[t.expert].value.producer;
        auto result = start(t.expert, origin::prefetch, producer, true, false);
        if (!result.owner) cancel_queued(t);
        return result;
    }
    bool complete(ticket t) {
        if (!writing(t)) return false;
        if (entries[t.expert].value.owner == origin::prefetch) --prefetch_loading;
        if (!loaned.empty() && loaned[t.expert]) {
            loaned[t.expert] = 0;
            ++reinstalled;
            demand_reinstalled += entries[t.expert].value.owner == origin::demand;
        }
        entries[t.expert].value.state = phase::resident; --loading_count;
        slots[t.slot].age = ++age; account(t.expert); make_available(t.expert); changed.notify_all(); return true;
    }
    bool fail(ticket t, std::exception_ptr error) {
        if (!writing(t)) return false;
        if (entries[t.expert].value.owner == origin::prefetch) --prefetch_loading;
        auto & e = entries[t.expert]; e.value.state = phase::failed; e.error = error; --loading_count;
        slots[t.slot].owner = {}; slots[t.slot].pf_unselected = false; slots[t.slot].pf_fresh = false;
        insert(t.slot, slots[t.slot].region); changed.notify_all(); return true;
    }
    bool cancel_queued(ticket t) {
        if (!current(t) || entries[t.expert].value.state != phase::queued) return false;
        entries[t.expert].value.state = phase::cancelled; changed.notify_all(); return true;
    }
    void wait(ticket t, std::unique_lock<std::mutex> & lock) {
        if (!lock.owns_lock() || lock.mutex() != &mutex) throw std::logic_error("MoE wait requires its layer mutex");
        changed.wait(lock, [&]() { return !current(t) || entries[t.expert].value.state != phase::loading; });
        if (current(t) && entries[t.expert].value.state == phase::resident) return;
        if (current(t) && entries[t.expert].value.state == phase::failed && entries[t.expert].error) std::rethrow_exception(entries[t.expert].error);
        throw std::runtime_error("MoE request failed, cancelled or superseded");
    }
    void pin(int32_t expert) {
        check_expert(expert); auto & e = entries[expert];
        if (!e.pins++ && e.value.state == phase::resident) remove(e.value.request.slot);
        ++pin_count;
    }
    void unpin(int32_t expert) {
        check_expert(expert); auto & e = entries[expert];
        if (!e.pins) throw std::logic_error("unbalanced MoE expert lease");
        --pin_count; if (!--e.pins) make_available(expert);
    }
    void pin_selected(const int32_t * ids, size_t count) {
        if (selected_count) throw std::logic_error("MoE selected lease was not released");
        ++selected_stamp;
        for (size_t i = 0; i < count; ++i) {
            check_expert(ids[i]); auto & e = entries[ids[i]];
            if (e.selected_stamp == selected_stamp) continue;
            e.selected_stamp = selected_stamp; selected[selected_count++] = ids[i]; pin(ids[i]);
        }
    }
    void release_selected() {
        while (selected_count) unpin(selected[--selected_count]);
    }
    void set_persistent(int32_t expert, bool value) {
        check_expert(expert); auto & e = entries[expert];
        if (e.persistent == value) return;
        if (e.value.state == phase::resident) remove(e.value.request.slot);
        e.persistent = value; make_available(expert);
    }
    bool touch(int32_t expert, bool * out_pf_fresh_hit = nullptr, int32_t rank = -1) {
        check_expert(expert); auto & e = entries[expert];
        if (e.value.state != phase::resident) {
            if (out_pf_fresh_hit) *out_pf_fresh_hit = false;
            return false;
        }
        auto & s = slots[e.value.request.slot];
        const bool promoted = pf_probation && s.pf_unselected;
        const bool fresh_hit = s.pf_fresh;
        remove(e.value.request.slot); s.pf_unselected = false; s.pf_fresh = false; s.age = ++age;
        account(expert);                       // 真正用到一次：频率 +1（lfu 生效时）
        if (policy == evict_policy::lrfu) lrfu.touch(expert, rank);
        make_available(expert);
        if (promoted) ++probation.promotions;
        if (fresh_hit) ++pf_utility.used;
        if (out_pf_fresh_hit) *out_pf_fresh_hit = fresh_hit;
        return promoted;
    }
    // Demote a resident, unpinned expert so it is evicted before genuinely hot experts
    // (used after speculative verify for newly-missed experts pulled in solely by rejected rows).
    bool demote(int32_t expert) {
        if (expert < 0 || (size_t) expert >= entries.size()) return false;
        auto & e = entries[(size_t) expert];
        if (e.value.state != phase::resident || e.pins || e.persistent) return false;
        const int32_t slot_idx = e.value.request.slot;
        if (slot_idx < 0 || (size_t) slot_idx >= slots.size()) return false;
        auto & s = slots[(size_t) slot_idx];
        remove(slot_idx);
        s.age = 0;
        if (pf_probation) {
            s.pf_unselected = true;
        }
        make_available(expert);
        return true;
    }
    void set_hints(const std::vector<int32_t> & ids) {
        while (hinted_count) {
            const int32_t expert = hinted[--hinted_count]; auto & e = entries[expert];
            if (e.value.state == phase::resident) remove(e.value.request.slot);
            e.hint = false; make_available(expert);
        }
        for (int32_t expert : ids) {
            if (expert < 0 || (size_t) expert >= entries.size() || entries[expert].hint) continue;
            auto & e = entries[expert]; if (e.value.state == phase::resident) remove(e.value.request.slot);
            e.hint = true; hinted[hinted_count++] = expert; make_available(expert);
        }
    }
    // Cold operation only. Call after draining old queued/active producers and
    // the existing graph dependency has released all consumer leases.
    void reset_binding() {
        if (loading_count || pin_count) throw std::logic_error("cannot replace a live MoE binding");
        ++binding; hinted_count = selected_count = 0;
        for (auto & h : heaps) h.clear();
        for (auto & e : entries) { const bool persistent = e.persistent; e = {}; e.persistent = persistent; }
        for (size_t s = 0; s < slots.size(); ++s) {
            const bool was_backed = slots[s].backed;
            slots[s] = {};
            slots[s].region = (int32_t) s >= cache_slots;
            slots[s].backed = was_backed;
            if (was_backed) insert((int32_t) s, slots[s].region);
        }
        changed.notify_all();
    }
};

// Physical byte interval [lo, hi) inside an opaque backend buffer handle.
struct binding_buffer_range {
    const void * buffer = nullptr;
    uintptr_t    lo     = 0;
    uintptr_t    hi     = 0;

    bool valid() const { return buffer != nullptr && hi > lo; }
    bool overlaps(const binding_buffer_range & other) const {
        return valid() && other.valid() && buffer == other.buffer && lo < other.hi && hi > other.lo;
    }
};

// Per-layer classification of decode-window vs prefill-bank physical overlap:
//   - `dec_overlaps_prefill`: true iff any decode binding overlaps any layer's
//     prefill bank (Decode entry/exit MUST reset this layer's decode cache).
//   - `binding_dec_disjoint[i]`: true iff binding `i`'s decode window is disjoint
//     from all prefill banks (safe to warm & RAM-copy during prefill).
//   - `binding_pf_bank_exclusive[i]`: true iff no other enabled layer's prefill
//     bank overlaps binding `i`'s prefill bank (data stays valid across prefill
//     chunks until Decode enters window mode).
//   - `hybrid_prefill_reuse`: true when `dec_overlaps_prefill` is true AND
//     identity bank mapping (`identity_bank_slots`) holds AND every binding is
//     either `dec_disjoint` (with >=1 disjoint) or `pf_bank_exclusive` (with >=1
//     exclusive). Unlocks prefill warm + RAM-hit on mixed-quant early layers
//     (e.g., Q5_K down + Q3_K gate/up under phase_reuse=1 with 2 banks) with zero
//     extra RAM while preserving full Decode reset safety.
struct layer_prefill_reuse_plan {
    bool                 dec_overlaps_prefill = false;
    bool                 hybrid_prefill_reuse = false;
    std::vector<uint8_t> binding_dec_disjoint;
    std::vector<uint8_t> binding_pf_bank_exclusive;
};

inline layer_prefill_reuse_plan classify_layer_prefill_reuse(
        const std::vector<binding_buffer_range> & layer_pf_bindings,
        const std::vector<binding_buffer_range> & layer_dec_bindings,
        const std::vector<binding_buffer_range> & other_layers_pf_bindings,
        bool identity_bank_slots,
        const std::vector<binding_buffer_range> & mid_prefill_window_writes = {}) {
    layer_prefill_reuse_plan plan;
    const size_t n_pf  = layer_pf_bindings.size();
    const size_t n_dec = layer_dec_bindings.size();
    plan.binding_dec_disjoint.assign(n_pf, 0);
    plan.binding_pf_bank_exclusive.assign(n_pf, 0);

    // Check decode-vs-all-prefill overlap across all dec bindings.
    auto overlaps_any_pf = [&](const binding_buffer_range & r) -> bool {
        if (!r.valid()) {
            return false;
        }
        for (const auto & pf : layer_pf_bindings) {
            if (r.overlaps(pf)) {
                return true;
            }
        }
        for (const auto & pf : other_layers_pf_bindings) {
            if (r.overlaps(pf)) {
                return true;
            }
        }
        return false;
    };

    for (size_t i = 0; i < n_dec; ++i) {
        if (overlaps_any_pf(layer_dec_bindings[i])) {
            plan.dec_overlaps_prefill = true;
            break;
        }
    }

    if (n_pf == 0 || n_pf != n_dec) {
        return plan;
    }

    size_t n_disjoint = 0;
    size_t n_excl_only = 0;
    bool all_covered = true;
    for (size_t i = 0; i < n_pf; ++i) {
        const auto & pf  = layer_pf_bindings[i];
        const auto & dec = layer_dec_bindings[i];
        const bool dec_disjoint = dec.valid() && !overlaps_any_pf(dec);
        bool pf_exclusive = pf.valid();
        if (pf_exclusive) {
            for (const auto & opf : other_layers_pf_bindings) {
                if (pf.overlaps(opf)) {
                    pf_exclusive = false;
                    break;
                }
            }
        }
        if (pf_exclusive) {
            // A final-layer output slice running in 1-row window mode mid-prefill
            // writes into `last_moe_layer.dec_bindings`; reject exclusivity if
            // any such mid-prefill write overlaps this layer's prefill bank.
            for (const auto & w : mid_prefill_window_writes) {
                if (pf.overlaps(w)) {
                    pf_exclusive = false;
                    break;
                }
            }
        }
        plan.binding_dec_disjoint[i]      = dec_disjoint ? 1 : 0;
        plan.binding_pf_bank_exclusive[i] = pf_exclusive ? 1 : 0;
        if (dec_disjoint) {
            ++n_disjoint;
        } else if (pf_exclusive) {
            ++n_excl_only;
        } else {
            all_covered = false;
        }
    }

    plan.hybrid_prefill_reuse =
        plan.dec_overlaps_prefill &&
        identity_bank_slots &&
        all_covered &&
        n_disjoint > 0 &&
        n_excl_only > 0;
    return plan;
}

// Eligibility parameters for copying an expert from the decode window into the
// prefill bank (`dec_ram_hit`) during `!window_mode`.
struct prefill_dec_ram_hit_context {
    bool enabled              = false; // layer enabled
    bool window_mode          = false; // must be false (prefill bank path)
    bool dec_overlaps_prefill = false; // decode storage must be disjoint from prefill bank
    bool hybrid_prefill_reuse = false; // partial disjoint + exclusive pf-bank prefill reuse
    bool slab_released        = false; // decode window must still be live
    bool has_dec_bindings     = false; // !state.dec_bindings.empty()
    bool bindings_match       = false; // state.bindings.size() == state.dec_bindings.size()
    bool shared_binding_base  = false; // shared-slot chunk pool borrows slots across layers
    bool has_k8_split         = false; // k8 split views are incompatible
    bool feature_enabled      = false; // LLAMA_MOE_PREFILL_DEC_RAM_HIT != 0
    const slot_manager * manager = nullptr;
};

// Only a layer backed by an independent `slot_manager` (`LLAMA_MOE_EXPERT_READY=1`)
// maintains a decode-window residency table disjoint from the prefill bank's
// `expert_to_slot`. Unmanaged layers (`manager == nullptr`, including
// `LLAMA_MOE_EXPERT_READY=0`, `LLAMA_MOE_GLOBAL_POOL=1`, and shared-slot chunk
// pools) time-multiplex `expert_to_slot` with prefill bank slot indices:
// synchronous prefill writes bank slots into `expert_to_slot` before calling
// `install_pending()`, and `warm_from_prefill()` records placements only in
// `prewarm_placed`. Reading `expert_to_slot` during `!window_mode` would treat
// a prefill bank slot as a decode slot and `memcpy` uninitialized or
// wrong-expert weights into the prefill bank.
inline bool prefill_dec_ram_hit_eligible(const prefill_dec_ram_hit_context & ctx) {
    return ctx.enabled &&
           !ctx.window_mode &&
           ctx.manager != nullptr &&
           (!ctx.dec_overlaps_prefill || ctx.hybrid_prefill_reuse) &&
           !ctx.slab_released &&
           ctx.has_dec_bindings &&
           ctx.bindings_match &&
           !ctx.shared_binding_base &&
           !ctx.has_k8_split &&
           ctx.feature_enabled;
}

// Resolve the decode-window slot currently holding `expert` for prefill RAM->Bank
// copy, or -1 if `expert` is not an authoritative, backed resident in `ctx.manager`.
// `slot_backed` lets callers enforce layer-level chunk-paging backing masks
// (`layer_state::window_slot_backed`) alongside `slot_manager::is_backed`.
template <typename SlotBackedFn>
inline int32_t resolve_prefill_dec_ram_hit_slot(
        const prefill_dec_ram_hit_context & ctx,
        int32_t expert,
        SlotBackedFn && slot_backed) {
    if (!prefill_dec_ram_hit_eligible(ctx)) {
        return -1;
    }
    if (expert < 0 || expert >= ctx.manager->expert_count()) {
        return -1;
    }
    const auto o = ctx.manager->lookup(expert);
    if (o.state != slot_manager::phase::resident || o.request.slot < 0) {
        return -1;
    }
    if (!ctx.manager->is_backed(o.request.slot) || !slot_backed(o.request.slot)) {
        return -1;
    }
    return o.request.slot;
}

// Snapshot authoritative Decode-window resident slots and genuinely free backed
// cache slots for `install_pending_shared_pf()`.
//
// Shares the same PR #75 eligibility invariant as `resolve_prefill_dec_ram_hit_slot`:
// an independent, non-null `ctx.manager` (`LLAMA_MOE_EXPERT_READY=1`) is required.
// Unmanaged layers (`ctx.manager == nullptr`, e.g. `LLAMA_MOE_EXPERT_READY=0`,
// `LLAMA_MOE_GLOBAL_POOL=1`, or shared-slot chunk pools) time-multiplex
// `expert_to_slot` / `slot_to_expert` with prefill bank slot indices and MUST NOT
// be read or mutated during `!window_mode` prefill routing. When ineligible,
// `dec_resident` stays all -1 and `free_dec_slots` stays empty so every pending
// expert spills cleanly into the prefill delta pool / bank.
template <typename SlotBackedFn>
inline void snapshot_shared_pf_decode_state(
        const prefill_dec_ram_hit_context & ctx,
        int32_t n_expert,
        int32_t cache_cap,
        bool allow_cold_fill,
        SlotBackedFn && slot_backed,
        std::vector<int32_t> & dec_resident,
        std::vector<int32_t> & free_dec_slots) {
    dec_resident.assign((size_t) std::max<int32_t>(0, n_expert), -1);
    free_dec_slots.clear();
    if (!prefill_dec_ram_hit_eligible(ctx)) {
        return;
    }
    const int32_t limit = std::min<int32_t>(std::max<int32_t>(0, n_expert), ctx.manager->expert_count());
    for (int32_t e = 0; e < limit; ++e) {
        const int32_t slot = resolve_prefill_dec_ram_hit_slot(ctx, e, slot_backed);
        if (slot >= 0) {
            dec_resident[(size_t) e] = slot;
        }
    }
    if (allow_cold_fill && ctx.manager->writers() == 0 && ctx.manager->pins() == 0) {
        const int32_t cap = std::max<int32_t>(0, cache_cap);
        for (int32_t s = 0; s < cap; ++s) {
            if (ctx.manager->is_backed(s) && slot_backed(s) && !ctx.manager->slot_owner(s).request) {
                free_dec_slots.push_back(s);
            }
        }
    }
}

} // namespace llama_moe
