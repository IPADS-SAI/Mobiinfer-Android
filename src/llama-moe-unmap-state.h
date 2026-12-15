#pragma once

// Per-leaf bookkeeping for a MoE arena part whose DSP mappings are torn down
// incrementally (multi-buffer parts split by the MBUF limit).
//
// Keys are non-owning buffer pointers stored as `const void *` so this header
// stays independent of ggml and can be covered by a host/device unit test.

#include <algorithm>
#include <cstddef>
#include <vector>

namespace llama_moe {

class unmap_leaf_state {
public:
    bool done(const void * leaf) const {
        return contains(done_, leaf);
    }

    bool failed(const void * leaf) const {
        return contains(failed_, leaf);
    }

    /// Mark a leaf as successfully unmapped (also clears a previous failure).
    void mark_done(const void * leaf) {
        if (!done(leaf)) {
            done_.push_back(leaf);
        }
        failed_.erase(std::remove(failed_.begin(), failed_.end(), leaf), failed_.end());
    }

    /// Remember the leaf so a later safe point can retry only this mapping.
    void mark_failed(const void * leaf) {
        if (!failed(leaf)) {
            failed_.push_back(leaf);
        }
    }

    size_t done_count() const {
        return done_.size();
    }

    size_t failed_count() const {
        return failed_.size();
    }

    /// True only when every leaf in the part has been unmapped and none failed.
    bool all_done(size_t n_leaves) const {
        return failed_.empty() && done_.size() == n_leaves;
    }

private:
    static bool contains(const std::vector<const void *> & v, const void * leaf) {
        return std::find(v.begin(), v.end(), leaf) != v.end();
    }

    std::vector<const void *> done_;
    std::vector<const void *> failed_;
};

} // namespace llama_moe
