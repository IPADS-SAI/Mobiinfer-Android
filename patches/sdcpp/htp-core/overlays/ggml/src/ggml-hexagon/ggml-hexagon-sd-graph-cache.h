#pragma once

#include <cstddef>
#include <cstdint>
#include <list>
#include <unordered_map>
#include <utility>
#include <vector>

// Bounded per-session LRU cache for prepared Hexagon graph opnodes in sdcpp.
//
// Segmented diffusion and text-encoder runs execute 18-30 distinct subgraphs
// per step. A single-slot cache thrashes on every segment (0% hit rate); this
// LRU keeps all active segments hot in host RAM (~1.5-2.5 MiB total, 0 B VRAM)
// while verifying the full tensor/buffer/layout signature on every lookup so
// evicted or reallocated weight buffers can never replay stale pointers.
inline constexpr size_t GGML_HEXAGON_SD_GRAPH_CACHE_DEFAULT_ENTRIES = 64;
inline constexpr size_t GGML_HEXAGON_SD_GRAPH_CACHE_MIN_ENTRIES     = 1;
inline constexpr size_t GGML_HEXAGON_SD_GRAPH_CACHE_MAX_ENTRIES     = 128;
inline constexpr size_t GGML_HEXAGON_SD_GRAPH_CACHE_MAX_NODES       = 16384;
inline constexpr size_t GGML_HEXAGON_SD_GRAPH_CACHE_MAX_SIG_BYTES   = 16ULL * 1024 * 1024;

// Keep signature construction below the cache's hard byte cap. The serialized
// tensor record is currently below 512 bytes even at GGML_MAX_NAME, so this
// conservative bound rejects an ineligible graph before reserve() can grow the
// session scratch vector past 16 MiB.
inline constexpr size_t GGML_HEXAGON_SD_GRAPH_CACHE_MAX_SIG_ESTIMATE_BYTES_PER_ENTRY = 512;

inline bool ggml_hexagon_sd_graph_cache_signature_eligible(size_t n_nodes, size_t n_leafs) {
    if (n_nodes > GGML_HEXAGON_SD_GRAPH_CACHE_MAX_NODES) {
        return false;
    }
    if (n_leafs > SIZE_MAX - n_nodes) {
        return false;
    }
    const size_t entries = n_nodes + n_leafs;
    return entries <= GGML_HEXAGON_SD_GRAPH_CACHE_MAX_SIG_BYTES /
                         GGML_HEXAGON_SD_GRAPH_CACHE_MAX_SIG_ESTIMATE_BYTES_PER_ENTRY;
}

inline void ggml_hexagon_sd_graph_cache_trim_signature_scratch(std::vector<uint8_t> & scratch) {
    scratch.clear();
    if (scratch.capacity() > GGML_HEXAGON_SD_GRAPH_CACHE_MAX_SIG_BYTES) {
        std::vector<uint8_t>().swap(scratch);
    }
}

template <typename TNodes>
class ggml_hexagon_sd_graph_cache {
public:
    struct entry {
        uint64_t             uid = 0;
        std::vector<uint8_t> signature;
        TNodes               nodes;
    };

    explicit ggml_hexagon_sd_graph_cache(
            size_t max_entries   = GGML_HEXAGON_SD_GRAPH_CACHE_DEFAULT_ENTRIES,
            size_t max_nodes     = GGML_HEXAGON_SD_GRAPH_CACHE_MAX_NODES,
            size_t max_sig_bytes = GGML_HEXAGON_SD_GRAPH_CACHE_MAX_SIG_BYTES)
        : max_entries_(max_entries < GGML_HEXAGON_SD_GRAPH_CACHE_MIN_ENTRIES
                           ? GGML_HEXAGON_SD_GRAPH_CACHE_MIN_ENTRIES
                           : (max_entries > GGML_HEXAGON_SD_GRAPH_CACHE_MAX_ENTRIES
                                  ? GGML_HEXAGON_SD_GRAPH_CACHE_MAX_ENTRIES
                                  : max_entries)),
          max_nodes_(max_nodes),
          max_sig_bytes_(max_sig_bytes) {}

    const TNodes * lookup(uint64_t uid, const std::vector<uint8_t> & signature) {
        if (uid == 0) {
            ++misses_;
            return nullptr;
        }
        auto it = index_.find(uid);
        if (it == index_.end() || it->second->signature != signature) {
            ++misses_;
            return nullptr;
        }
        lru_.splice(lru_.begin(), lru_, it->second);
        ++hits_;
        return &it->second->nodes;
    }

    // Inserts (uid, signature, nodes) into the bounded LRU cache and returns a
    // pointer to the stored nodes. On rejection (uid == 0, nodes.size() > max_nodes_,
    // or signature.size() > max_sig_bytes_), returns nullptr WITHOUT moving from
    // `nodes` or mutating cache state, so the caller can safely fall back to
    // executing `nodes` directly.
    const TNodes * store(uint64_t uid, const std::vector<uint8_t> & signature, TNodes & nodes) {
        if (uid == 0) {
            return nullptr;
        }
        const size_t n_nodes   = nodes.size();
        const size_t sig_bytes = signature.size();
        if (n_nodes > max_nodes_ || sig_bytes > max_sig_bytes_) {
            return nullptr;
        }

        // Copy signature before mutating the LRU or moving `nodes` so even an
        // allocation failure leaves both the cache and caller's `nodes` intact.
        std::vector<uint8_t> sig_copy(signature);

        auto existing = index_.find(uid);
        if (existing != index_.end()) {
            total_nodes_     -= existing->second->nodes.size();
            total_sig_bytes_ -= existing->second->signature.size();
            lru_.erase(existing->second);
            index_.erase(existing);
        }

        while (!lru_.empty() &&
               (lru_.size() >= max_entries_ ||
                total_nodes_ + n_nodes > max_nodes_ ||
                total_sig_bytes_ + sig_bytes > max_sig_bytes_)) {
            const auto & victim = lru_.back();
            total_nodes_     -= victim.nodes.size();
            total_sig_bytes_ -= victim.signature.size();
            index_.erase(victim.uid);
            lru_.pop_back();
            ++evictions_;
        }

        lru_.push_front(entry{ uid, std::move(sig_copy), std::move(nodes) });
        index_[uid] = lru_.begin();
        total_nodes_     += n_nodes;
        total_sig_bytes_ += sig_bytes;
        return &lru_.front().nodes;
    }

    // Rvalue overload preserves the exact same non-destructive rejection
    // contract: binding TNodes && does not move-construct, and `nodes` is only
    // moved into the cache entry after all guards succeed.
    const TNodes * store(uint64_t uid, const std::vector<uint8_t> & signature, TNodes && nodes) {
        return store(uid, signature, nodes);
    }

    void clear() {
        lru_.clear();
        index_.clear();
        total_nodes_     = 0;
        total_sig_bytes_ = 0;
    }

    size_t   size() const { return lru_.size(); }
    size_t   capacity() const { return max_entries_; }
    size_t   total_nodes() const { return total_nodes_; }
    size_t   total_sig_bytes() const { return total_sig_bytes_; }
    uint64_t hits() const { return hits_; }
    uint64_t misses() const { return misses_; }
    uint64_t evictions() const { return evictions_; }

private:
    using list_t = std::list<entry>;

    size_t                                               max_entries_;
    size_t                                               max_nodes_;
    size_t                                               max_sig_bytes_;
    size_t                                               total_nodes_     = 0;
    size_t                                               total_sig_bytes_ = 0;
    uint64_t                                             hits_            = 0;
    uint64_t                                             misses_          = 0;
    uint64_t                                             evictions_       = 0;
    list_t                                               lru_;
    std::unordered_map<uint64_t, typename list_t::iterator> index_;
};
