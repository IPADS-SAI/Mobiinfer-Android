#ifndef GGML_HEXAGON_GRAPH_CACHE_H
#define GGML_HEXAGON_GRAPH_CACHE_H

#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <utility>
#include <vector>

// Bounded, per-split-uid LRU cache for prepared HTP op nodes.
//
// The Hexagon backend receives one `ggml_cgraph` per scheduler split. Each
// split gets a unique, globally-monotonic `graph->uid` assigned by
// `ggml_backend_sched_split_graph()` via `ggml_graph_next_uid()`. When
// `llama_context::graph_compute()` reuses a graph (`res->can_reuse(gparams)`),
// the split UIDs, `ggml_tensor *` pointers, shapes, strides, buffer bindings,
// and op_params all remain unchanged; only input tensor data bytes are updated.
// When a graph is rebuilt or re-split, `ggml_backend_sched_split_graph()`
// assigns fresh globally-unique 64-bit UIDs, so stale entries from destroyed
// graphs can never match a subsequent lookup (and `~htp_opnode()` never
// dereferences external `ggml_tensor *` pointers). Temporary graph views created
// by `ggml_graph_view()` have `uid == 0` and always bypass the cache.
//
// The legacy backend kept only a single `cached_uid` slot, so alternating
// target/draft graphs during speculative decoding (or any graph with >= 2 HTP
// splits, e.g., ~41 target MoE-SSD splits + 4 draft splits = ~45 splits)
// suffered 100% cache misses and re-ran repack + fusion tagging + kparams
// solving on every step.
//
// This cache holds up to N (uid -> T) entries with LRU eviction AND a bounded
// total node budget (`max_total_nodes`, default 32768 nodes ~21.5 MiB inline
// ceiling for `htp_opnode`). It is header-only and dependency-free so it can be
// unit-tested on the host without the Hexagon SDK (see
// ggml/src/ggml-hexagon/tests/test-graph-cache.cpp). T must provide `.size()`
// (e.g., `std::vector<htp_opnode>`).
//
// Thread safety: NOT thread-safe. The backend invokes `graph_compute` serially
// per session (existing contract); no mutex is placed on the hot path.
//
// Pointer lifetime: `entries_` reserves `capacity_` slots once at construction
// and never reallocates, so returned pointers remain valid until the next
// `put()`, `clear()`, or cache destruction. Callers should consume the returned
// pointer immediately within the current `graph_compute` call and not retain it
// across calls.
//
// Capacity semantics (`GGML_HEXAGON_GRAPH_CACHE_ENTRIES`):
//   unset / empty              -> 512 (GGML_HEXAGON_GRAPH_CACHE_DEFAULT_ENTRIES)
//   1                          -> 1 entry (reproduces legacy 1-slot behavior)
//   2 .. 1024                  -> bounded LRU (fits all speculative decode-split
//                                 verify widths 1..7 + draft splits simultaneously
//                                 without LRU thrashing; compiled entries drop
//                                 redundant htp_opnode vectors after compilation)
//   > 1024                     -> clamped to 1024 (caller logs a warning)
//   non-integer / 0 / negative -> 512 fallback (caller logs a warning)

static constexpr size_t GGML_HEXAGON_GRAPH_CACHE_DEFAULT_ENTRIES   = 512;
static constexpr size_t GGML_HEXAGON_GRAPH_CACHE_MAX_ENTRIES       = 1024;
static constexpr size_t GGML_HEXAGON_GRAPH_CACHE_DEFAULT_MAX_NODES = 65536;

// Normalize the raw GGML_HEXAGON_GRAPH_CACHE_ENTRIES environment string.
//
// Returns the effective capacity in [1, GGML_HEXAGON_GRAPH_CACHE_MAX_ENTRIES].
// `invalid` is set for non-integer, zero, or negative inputs (falling back to
// GGML_HEXAGON_GRAPH_CACHE_DEFAULT_ENTRIES); `clamped` is set when a valid
// positive integer exceeds GGML_HEXAGON_GRAPH_CACHE_MAX_ENTRIES.
inline size_t ggml_hexagon_graph_cache_capacity(const char * raw, bool & invalid, bool & clamped) {
    invalid = false;
    clamped = false;
    if (raw == nullptr || raw[0] == '\0') {
        return GGML_HEXAGON_GRAPH_CACHE_DEFAULT_ENTRIES;
    }

    errno = 0;
    char * end = nullptr;
    const long value = std::strtol(raw, &end, 10);
    if (end == raw || *end != '\0') {
        invalid = true;
        return GGML_HEXAGON_GRAPH_CACHE_DEFAULT_ENTRIES;
    }
    if (errno == ERANGE) {
        if (value > 0) {
            clamped = true;
            return GGML_HEXAGON_GRAPH_CACHE_MAX_ENTRIES;
        }
        invalid = true;
        return GGML_HEXAGON_GRAPH_CACHE_DEFAULT_ENTRIES;
    }
    if (value <= 0) {
        invalid = true;
        return GGML_HEXAGON_GRAPH_CACHE_DEFAULT_ENTRIES;
    }
    if ((unsigned long) value > GGML_HEXAGON_GRAPH_CACHE_MAX_ENTRIES) {
        clamped = true;
        return GGML_HEXAGON_GRAPH_CACHE_MAX_ENTRIES;
    }
    return (size_t) value;
}

template <typename T>
class ggml_hexagon_graph_cache {
public:
    explicit ggml_hexagon_graph_cache(
        size_t capacity        = GGML_HEXAGON_GRAPH_CACHE_DEFAULT_ENTRIES,
        size_t max_total_nodes = GGML_HEXAGON_GRAPH_CACHE_DEFAULT_MAX_NODES)
        : capacity_(normalize_capacity(capacity)),
          max_total_nodes_(max_total_nodes) {
        // Reserve once at session construction so entries_ never reallocates
        // during graph execution.
        entries_.reserve(capacity_);
    }

    ggml_hexagon_graph_cache(const ggml_hexagon_graph_cache &) = delete;
    ggml_hexagon_graph_cache & operator=(const ggml_hexagon_graph_cache &) = delete;

    // Look up a prepared graph entry by split uid.
    // uid == 0 is never cached and always misses. On a hit, updates LRU
    // recency and returns a pointer to the stored value.
    const T * get(uint64_t uid) {
        return get_mut(uid);
    }

    // Mutable lookup used to refresh dynamic per-step op_params (such as
    // DDTree tree_parent[]) inside cached opnodes without invalidating the
    // split cache entry.
    //
    // Scheduler splits execute in strictly sequential order (0, 1, ..., N-1) on
    // every decode/verify step, so checking `(last_hit_idx_ + 1) % n` and
    // `last_hit_idx_` before falling back to a linear scan turns steady-state
    // lookups from O(N) into O(1) (1 comparison per split).
    T * get_mut(uint64_t uid) {
        if (uid == 0) {
            ++misses_;
            return nullptr;
        }
        const size_t n = entries_.size();
        if (n > 0) {
            const size_t next_idx = (last_hit_idx_ + 1 < n) ? (last_hit_idx_ + 1) : 0;
            if (entries_[next_idx].uid == uid) {
                entries_[next_idx].stamp = ++tick_;
                last_hit_idx_            = next_idx;
                ++hits_;
                return &entries_[next_idx].value;
            }
            if (last_hit_idx_ < n && last_hit_idx_ != next_idx && entries_[last_hit_idx_].uid == uid) {
                entries_[last_hit_idx_].stamp = ++tick_;
                ++hits_;
                return &entries_[last_hit_idx_].value;
            }
        }
        for (size_t idx = 0; idx < n; ++idx) {
            if (entries_[idx].uid == uid) {
                entries_[idx].stamp = ++tick_;
                last_hit_idx_       = idx;
                ++hits_;
                return &entries_[idx].value;
            }
        }
        ++misses_;
        return nullptr;
    }

    // Insert or replace the entry for `uid`, moving `value` into the cache.
    //
    // - uid == 0 is ignored and returns nullptr (does not move `value`).
    // - If `max_total_nodes_ > 0` and `value.size() > max_total_nodes_`, the
    //   oversized split is skipped cleanly (does not move `value`, removes any
    //   stale entry with the same `uid`, increments `oversized_skips_`, and
    //   returns nullptr so the caller uses its local container).
    // - Otherwise, evicts LRU entries as needed to satisfy both `capacity_`
    //   and `max_total_nodes_`, stores `value`, and returns a pointer to it.
    const T * put(uint64_t uid, T && value) {
        return put_mut(uid, std::move(value));
    }

    T * put_mut(uint64_t uid, T && value) {
        if (uid == 0) {
            ++ignored_puts_;
            return nullptr;
        }

        const size_t new_nodes = value.size();

        // Check if `uid` already exists in the cache.
        for (size_t idx = 0; idx < entries_.size(); ++idx) {
            if (entries_[idx].uid == uid) {
                if (max_total_nodes_ > 0 && new_nodes > max_total_nodes_) {
                    remove_at(idx);
                    ++oversized_skips_;
                    return nullptr;
                }

                const uint64_t stamp = ++tick_;
                total_nodes_ -= entries_[idx].value.size();
                entries_[idx].value = std::move(value);
                entries_[idx].stamp = stamp;
                total_nodes_ += new_nodes;

                // If the replacement grew beyond the node budget, evict LRU
                // peers (never the just-updated entry itself).
                while (max_total_nodes_ > 0 && total_nodes_ > max_total_nodes_ && entries_.size() > 1) {
                    const size_t victim = find_lru_victim_except(idx);
                    const size_t last   = entries_.size() - 1;
                    remove_at(victim);
                    if (idx == last) {
                        idx = victim;
                    }
                    ++evictions_;
                }

                if (idx < entries_.size()) {
                    last_hit_idx_ = idx;
                }
                ++puts_;
                return &entries_[idx].value;
            }
        }

        if (max_total_nodes_ > 0 && new_nodes > max_total_nodes_) {
            ++oversized_skips_;
            return nullptr;
        }

        const uint64_t stamp = ++tick_;
        while (!entries_.empty() &&
               (entries_.size() >= capacity_ ||
                (max_total_nodes_ > 0 && total_nodes_ + new_nodes > max_total_nodes_))) {
            remove_at(find_lru_victim());
            ++evictions_;
        }

        entries_.push_back(entry{ uid, std::move(value), stamp });
        total_nodes_ += new_nodes;
        last_hit_idx_ = entries_.size() - 1;
        ++puts_;
        return &entries_.back().value;
    }

    // Drop all cached entries and reset recency/statistics counters.
    // Called from ggml_hexagon_session::release() (and ~ggml_hexagon_session()).
    void clear() {
        entries_.clear();
        total_nodes_     = 0;
        tick_            = 0;
        last_hit_idx_    = 0;
        hits_            = 0;
        misses_          = 0;
        puts_            = 0;
        evictions_       = 0;
        ignored_puts_    = 0;
        oversized_skips_ = 0;
    }

    size_t size() const { return entries_.size(); }
    size_t capacity() const { return capacity_; }
    bool   empty() const { return entries_.empty(); }
    size_t total_nodes() const { return total_nodes_; }
    size_t max_total_nodes() const { return max_total_nodes_; }

    uint64_t hits() const { return hits_; }
    uint64_t misses() const { return misses_; }
    uint64_t puts() const { return puts_; }
    uint64_t evictions() const { return evictions_; }
    uint64_t ignored_puts() const { return ignored_puts_; }
    uint64_t oversized_skips() const { return oversized_skips_; }

private:
    struct entry {
        uint64_t uid   = 0;
        T        value {};
        uint64_t stamp = 0;
    };

    static size_t normalize_capacity(size_t capacity) {
        if (capacity == 0) {
            return 1;
        }
        if (capacity > GGML_HEXAGON_GRAPH_CACHE_MAX_ENTRIES) {
            return GGML_HEXAGON_GRAPH_CACHE_MAX_ENTRIES;
        }
        return capacity;
    }

    size_t find_lru_victim() const {
        size_t victim = 0;
        for (size_t i = 1; i < entries_.size(); ++i) {
            if (entries_[i].stamp < entries_[victim].stamp) {
                victim = i;
            }
        }
        return victim;
    }

    size_t find_lru_victim_except(size_t exclude_idx) const {
        size_t victim = (exclude_idx == 0) ? 1 : 0;
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (i == exclude_idx) {
                continue;
            }
            if (entries_[i].stamp < entries_[victim].stamp) {
                victim = i;
            }
        }
        return victim;
    }

    void remove_at(size_t idx) {
        total_nodes_ -= entries_[idx].value.size();
        const size_t last = entries_.size() - 1;
        if (idx != last) {
            entries_[idx] = std::move(entries_[last]);
            if (last_hit_idx_ == last) {
                last_hit_idx_ = idx;
            }
        }
        entries_.pop_back();
        if (last_hit_idx_ >= entries_.size()) {
            last_hit_idx_ = 0;
        }
    }

    size_t             capacity_        = GGML_HEXAGON_GRAPH_CACHE_DEFAULT_ENTRIES;
    size_t             max_total_nodes_ = GGML_HEXAGON_GRAPH_CACHE_DEFAULT_MAX_NODES;
    std::vector<entry> entries_;
    size_t             total_nodes_     = 0;
    uint64_t           tick_            = 0;
    size_t             last_hit_idx_    = 0;
    uint64_t           hits_            = 0;
    uint64_t           misses_          = 0;
    uint64_t           puts_            = 0;
    uint64_t           evictions_       = 0;
    uint64_t           ignored_puts_    = 0;
    uint64_t           oversized_skips_ = 0;
};

// Fixed-capacity, zero-allocation ring buffer mapping in-flight batch sequence
// numbers (`seq >= 1`) to single-byte flags (e.g. `batch_spin`, `batch_bw_decode`).
//
// Replaces per-batch `std::unordered_map<uint64_t, uint8_t>` insert/erase on
// the hot submission/completion path. Missing or overwritten sequence entries
// conservatively report `false`, matching the previous map lookup contract.
template <size_t CAPACITY = 256>
class ggml_hexagon_seq_flag_ring {
    static_assert((CAPACITY & (CAPACITY - 1)) == 0 && CAPACITY > 0, "CAPACITY must be a power of two");

public:
    void set(uint64_t seq, uint8_t value) {
        if (seq == 0) {
            return;
        }
        auto & s = slots_[seq & kMask];
        if (!s.valid) {
            ++live_count_;
        }
        s.seq   = seq;
        s.val   = value;
        s.valid = true;
    }

    bool get_nonzero(uint64_t seq) const {
        if (live_count_ == 0 || seq == 0) {
            return false;
        }
        const auto & s = slots_[seq & kMask];
        return s.valid && s.seq == seq && s.val != 0;
    }

    void erase(uint64_t seq) {
        if (live_count_ == 0 || seq == 0) {
            return;
        }
        auto & s = slots_[seq & kMask];
        if (s.valid && s.seq == seq) {
            s.valid = false;
            s.seq   = 0;
            s.val   = 0;
            --live_count_;
        }
    }

    void clear() {
        if (live_count_ == 0) {
            return;
        }
        for (auto & s : slots_) {
            s = {};
        }
        live_count_ = 0;
    }

    bool   empty() const { return live_count_ == 0; }
    size_t size()  const { return live_count_; }

private:
    static constexpr uint64_t kMask = (uint64_t) (CAPACITY - 1);

    struct slot {
        uint64_t seq   = 0;
        uint8_t  val   = 0;
        bool     valid = false;
    };

    std::array<slot, CAPACITY> slots_{};
    size_t                     live_count_ = 0;
};

#endif // GGML_HEXAGON_GRAPH_CACHE_H
