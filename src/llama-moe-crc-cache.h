#pragma once

// Lock-free per-(layer, expert) verified-once CRC32 bitmap for read-only packed
// MoE expert files.
//
// Motivation:
//   When LLAMA_MOE_VERIFY_CRC=1 (production default), every demand miss and
//   lookahead prefetch read hashes the full 1-1.9 MiB expert payload on CPU.
//   At low decode windows (W=32..64), the same read-only experts are repeatedly
//   evicted and reloaded from the exact same open file descriptor.
//   Tracking verified (layer, expert) pairs in a tiny atomic bitset (~1.25 KiB
//   for 40 x 256 experts) verifies each expert's full CRC32 on its first read
//   (catching any file corruption immediately) and skips redundant re-hashing on
//   subsequent reloads from the same open pack file.
//
// Thread safety:
//   - init() / clear_all() / clear_layer() run at open/reopen/reload boundaries.
//   - is_verified() / mark_verified() are lock-free atomic bit ops safe under
//     concurrent demand and prefetch I/O worker threads.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace llama_moe {

class verified_crc_bitmap {
public:
    verified_crc_bitmap() = default;

    void init(int32_t n_layers, int32_t n_experts) {
        n_layers_        = n_layers > 0 ? n_layers : 0;
        n_experts_       = n_experts > 0 ? n_experts : 0;
        words_per_layer_ = n_experts_ > 0 ? (size_t) ((n_experts_ + 63) / 64) : 0;
        total_words_     = (size_t) n_layers_ * words_per_layer_;
        if (total_words_ > 0) {
            words_.reset(new std::atomic<uint64_t>[total_words_]);
            clear_all();
        } else {
            words_.reset();
        }
    }

    void clear_all() noexcept {
        for (size_t i = 0; i < total_words_; ++i) {
            words_[i].store(0u, std::memory_order_relaxed);
        }
    }

    void clear_layer(int32_t layer) noexcept {
        if (layer < 0 || layer >= n_layers_ || !words_) {
            return;
        }
        const size_t base = (size_t) layer * words_per_layer_;
        for (size_t w = 0; w < words_per_layer_; ++w) {
            words_[base + w].store(0u, std::memory_order_relaxed);
        }
    }

    bool is_verified(int32_t layer, int32_t expert) const noexcept {
        if (layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_experts_ || !words_) {
            return false;
        }
        const size_t   idx  = (size_t) layer * words_per_layer_ + (size_t) (expert >> 6);
        const uint64_t mask = uint64_t{1} << (expert & 63);
        return (words_[idx].load(std::memory_order_relaxed) & mask) != 0u;
    }

    void mark_verified(int32_t layer, int32_t expert) noexcept {
        if (layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_experts_ || !words_) {
            return;
        }
        const size_t   idx  = (size_t) layer * words_per_layer_ + (size_t) (expert >> 6);
        const uint64_t mask = uint64_t{1} << (expert & 63);
        words_[idx].fetch_or(mask, std::memory_order_relaxed);
    }

    size_t  byte_size() const noexcept { return total_words_ * sizeof(uint64_t); }
    int32_t n_layers()  const noexcept { return n_layers_; }
    int32_t n_experts() const noexcept { return n_experts_; }

private:
    int32_t n_layers_        = 0;
    int32_t n_experts_       = 0;
    size_t  words_per_layer_ = 0;
    size_t  total_words_     = 0;
    std::unique_ptr<std::atomic<uint64_t>[]> words_;
};

} // namespace llama_moe
