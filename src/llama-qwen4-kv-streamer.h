#pragma once

//
// Qwen4 Hybrid KV Cache + GDN State Footprint Math & Path-B 3:1 Pipelined KV Streamer
//
// Exploits Qwen4-35B-A3B's 3:1 GDN-to-FullAttn cadence (40 layers = 30 GDN + 10 Full-Attn at
// L = 3, 7, 11, ..., 39):
//   - Between every pair of Full-Attention layers, 3 full GDN + MoE layers execute on HTP
//     (~7.4 ms DSP floor / ~8.9 ms decode wall time on SM8850 Hexagon v81).
//   - A 2-slot double-buffered staging pool cuts resident Full-Attn KV RAM by 80% (10 -> 2 slots)
//     while a background I/O worker prefetches layer (fa_idx + 1) from a UFS backing file during
//     the 3 intervening GDN layers.
//   - For long contexts beyond Qwen4's QSA budget (n_kv > indexer_top_k), the QSA block-sparse
//     gather path reads only the selected <= 2048 tokens (4.0 MiB F16 / 2.125 MiB Q8_0 per layer),
//     achieving O(1) I/O per layer independent of context length (16K..128K+).
//

#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

struct qwen4_hybrid_spec {
    uint32_t n_layer             = 40;
    uint32_t full_attn_interval  = 4;     // 10 full-attn (L=3,7,...,39) + 30 GDN
    uint32_t n_embd              = 2048;
    uint32_t n_head_kv           = 2;
    uint32_t head_dim            = 256;
    uint32_t indexer_head_size   = 128;   // 1 MQA key head per full-attn layer
    uint32_t indexer_top_k       = 2048;
    uint32_t compress_ratio      = 64;
    uint32_t ssm_d_state         = 128;
    uint32_t ssm_dt_rank         = 32;    // n_v_heads = 32 -> ssm_d_inner = 4096
    uint32_t ssm_n_group         = 16;    // n_k_heads = 16
    uint32_t ssm_d_conv          = 4;
    uint32_t ple_conv_kernel     = 4;
    uint32_t ple_ngram_size      = 3;
    uint32_t hc_mult             = 4;
    uint32_t n_ple_layers        = 1;

    uint32_t n_fa_layers() const {
        return n_layer / full_attn_interval;
    }

    uint32_t n_gdn_layers() const {
        return n_layer - n_fa_layers();
    }

    uint32_t ssm_d_inner() const {
        return ssm_d_state * ssm_dt_rank;
    }

    uint32_t n_embd_r() const {
        return (ssm_d_conv > 0 ? ssm_d_conv - 1 : 0) * (ssm_d_inner() + 2 * ssm_n_group * ssm_d_state);
    }

    uint32_t n_embd_s() const {
        return ssm_d_state * ssm_d_inner();
    }

    uint32_t ple_conv_state() const {
        return (ple_conv_kernel > 0 ? ple_conv_kernel - 1 : 0) * ple_ngram_size * hc_mult * n_embd;
    }
};

struct qwen4_state_footprint {
    uint64_t attn_k_bytes      = 0;
    uint64_t attn_v_bytes      = 0;
    uint64_t idx_k_bytes       = 0;
    uint64_t idx_v_dead_bytes  = 0; // wasted pre-fix cache_idx_v_l*
    uint64_t gdn_s_slot0_bytes = 0; // 30 layers, plane 0 (FP32)
    uint64_t gdn_s_snaps_bytes = 0; // 30 layers, rollback planes 1..n_rs_seq (FP16 or FP32)
    uint64_t gdn_r_bytes       = 0; // 30 layers * (1 + n_rs_seq)
    uint64_t ple_p_bytes       = 0; // 1 layer * (1 + n_rs_seq)

    uint64_t attn_kv_bytes() const { return attn_k_bytes + attn_v_bytes; }
    uint64_t kv_and_idx_live_bytes() const { return attn_k_bytes + attn_v_bytes + idx_k_bytes + idx_v_dead_bytes; }
    uint64_t recurrent_live_bytes() const { return gdn_s_slot0_bytes + gdn_s_snaps_bytes + gdn_r_bytes + ple_p_bytes; }
    uint64_t total_live_bytes() const { return kv_and_idx_live_bytes() + recurrent_live_bytes(); }
};

static inline qwen4_state_footprint qwen4_compute_footprint(
        const qwen4_hybrid_spec & spec,
        uint32_t                  n_ctx,
        ggml_type                 type_k,
        ggml_type                 type_v,
        uint32_t                  n_rs_seq         = 5,
        bool                      fp16_rs_snap     = true,
        bool                      include_dead_v   = false) {
    qwen4_state_footprint fp{};
    const uint64_t n_fa  = spec.n_fa_layers();
    const uint64_t n_gdn = spec.n_gdn_layers();
    const uint64_t n_kv_elems = (uint64_t) spec.n_head_kv * spec.head_dim;

    fp.attn_k_bytes     = n_fa * (uint64_t) n_ctx * ggml_row_size(type_k, n_kv_elems);
    fp.attn_v_bytes     = n_fa * (uint64_t) n_ctx * ggml_row_size(type_v, n_kv_elems);
    fp.idx_k_bytes      = n_fa * (uint64_t) n_ctx * ggml_row_size(type_k, spec.indexer_head_size);
    fp.idx_v_dead_bytes = include_dead_v
        ? (n_fa * (uint64_t) n_ctx * ggml_row_size(type_v, spec.head_dim))
        : 0;

    const uint64_t n_planes = 1ull + n_rs_seq;
    fp.gdn_s_slot0_bytes = n_gdn * (uint64_t) spec.n_embd_s() * sizeof(float);
    fp.gdn_s_snaps_bytes = n_gdn * (uint64_t) n_rs_seq * (uint64_t) spec.n_embd_s() *
                           (fp16_rs_snap ? sizeof(ggml_fp16_t) : sizeof(float));
    fp.gdn_r_bytes       = n_gdn * n_planes * (uint64_t) spec.n_embd_r() * sizeof(float);
    fp.ple_p_bytes       = (uint64_t) spec.n_ple_layers * n_planes * (uint64_t) spec.ple_conv_state() * sizeof(float);

    return fp;
}

//
// Path-B Prototype: 3:1 Cadence Double-Buffered Full-Attention KV Layer Streamer
//
class llama_qwen4_kv_streamer {
public:
    struct config {
        uint32_t    n_fa_layers   = 10;
        uint32_t    n_ctx_max     = 16384;
        uint32_t    k_row_bytes   = 1024;   // e.g., 512 elems * 2B (F16) or 544B (Q8_0)
        uint32_t    v_row_bytes   = 1024;
        uint32_t    idx_row_bytes = 256;    // 0 if indexer_k stays resident in HTP RAM
        uint32_t    n_slots            = 2; // double-buffered staging slots (2 of 10 layers -> -80% KV RAM)
        uint32_t    staging_cap_tokens = 0; // 0 = n_ctx_max; >0 bounds initial host staging RAM for paged KV
        std::string backing_path;
    };

    struct layer_view {
        uint32_t  fa_idx   = 0;
        uint32_t  slot     = 0;
        uint32_t  n_tokens = 0;
        uint8_t * k_data   = nullptr;
        uint8_t * v_data   = nullptr;
        uint8_t * idx_data = nullptr;
    };

    struct stats {
        uint64_t prefetch_reqs       = 0;
        uint64_t prefetch_bytes      = 0;
        uint64_t prefetch_io_us      = 0; // total worker pread time
        uint64_t acquire_stall_us    = 0; // caller wait time after 3-layer GDN compute overlap
        uint64_t append_bytes        = 0;
        uint64_t qsa_gather_calls    = 0;
        uint64_t qsa_gather_bytes    = 0;
        uint64_t qsa_gather_us       = 0;
        uint64_t qsa_pread_syscalls  = 0;
    };

    explicit llama_qwen4_kv_streamer(const config & cfg) : cfg_(cfg) {
        if (cfg_.n_fa_layers == 0 || cfg_.n_ctx_max == 0 || cfg_.n_slots < 2 ||
            cfg_.k_row_bytes == 0 || cfg_.v_row_bytes == 0) {
            throw std::invalid_argument("llama_qwen4_kv_streamer: invalid config");
        }
        if (cfg_.backing_path.empty()) {
            throw std::invalid_argument("llama_qwen4_kv_streamer: backing_path is empty");
        }

        const uint64_t k_raw   = checked_mul_u64(cfg_.n_ctx_max, cfg_.k_row_bytes, "k_slab_bytes");
        const uint64_t v_raw   = checked_mul_u64(cfg_.n_ctx_max, cfg_.v_row_bytes, "v_slab_bytes");
        const uint64_t idx_raw = cfg_.idx_row_bytes > 0
            ? checked_mul_u64(cfg_.n_ctx_max, cfg_.idx_row_bytes, "idx_slab_bytes")
            : 0;

        const uint64_t k_slab_u64   = checked_align_up_u64(k_raw, 4096);
        const uint64_t v_slab_u64   = checked_align_up_u64(v_raw, 4096);
        const uint64_t idx_slab_u64 = idx_raw > 0 ? checked_align_up_u64(idx_raw, 4096) : 0;

        const uint64_t layer_stride_u64 = checked_add_u64(
            checked_add_u64(k_slab_u64, v_slab_u64, "layer_stride"),
            idx_slab_u64, "layer_stride");
        const uint64_t total_file_u64 = checked_mul_u64(layer_stride_u64, cfg_.n_fa_layers, "total_file_bytes");

        if (total_file_u64 > (uint64_t) std::numeric_limits<off_t>::max() ||
            layer_stride_u64 > std::numeric_limits<size_t>::max()) {
            throw std::overflow_error("llama_qwen4_kv_streamer: backing file size exceeds off_t/size_t");
        }

        k_slab_bytes_       = (size_t) k_slab_u64;
        v_slab_bytes_       = (size_t) v_slab_u64;
        idx_slab_bytes_     = (size_t) idx_slab_u64;
        layer_stride_bytes_ = (size_t) layer_stride_u64;
        total_file_bytes_   = (size_t) total_file_u64;

        const uint32_t init_cap = (cfg_.staging_cap_tokens > 0 && cfg_.staging_cap_tokens < cfg_.n_ctx_max)
            ? cfg_.staging_cap_tokens
            : cfg_.n_ctx_max;
        staging_cap_tokens_.store(init_cap, std::memory_order_release);
        compute_staging_slabs(init_cap, staging_k_slab_bytes_, staging_v_slab_bytes_, staging_idx_slab_bytes_);

        fd_.reset(::open(cfg_.backing_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644));
        if (!fd_.valid()) {
            throw std::runtime_error(std::string("llama_qwen4_kv_streamer: open failed: ") + std::strerror(errno));
        }
        if (::ftruncate(fd_.get(), (off_t) total_file_bytes_) != 0) {
            throw std::runtime_error(std::string("llama_qwen4_kv_streamer: ftruncate failed: ") + std::strerror(errno));
        }

        // Allocate only `n_slots` (default 2) staging buffers instead of `n_fa_layers` (10) -> -80% RAM!
        slots_.resize(cfg_.n_slots);
        for (auto & s : slots_) {
            s.k_buf.assign(staging_k_slab_bytes_, 0);
            s.v_buf.assign(staging_v_slab_bytes_, 0);
            if (staging_idx_slab_bytes_ > 0) {
                s.idx_buf.assign(staging_idx_slab_bytes_, 0);
            }
        }

        worker_ = std::thread([this] { worker_loop(); });
    }

    ~llama_qwen4_kv_streamer() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_req_.notify_all();
        if (worker_.joinable()) {
            worker_.join();
        }
        // fd_ closed automatically by scoped_fd destructor
    }

    llama_qwen4_kv_streamer(const llama_qwen4_kv_streamer &) = delete;
    llama_qwen4_kv_streamer & operator=(const llama_qwen4_kv_streamer &) = delete;

    // Exact RAM footprint of the 2-slot staging pool vs full 10-layer resident KV cache
    size_t staging_ram_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return (size_t) cfg_.n_slots * (staging_k_slab_bytes_ + staging_v_slab_bytes_ + staging_idx_slab_bytes_);
    }

    size_t full_resident_ram_bytes() const {
        return (size_t) cfg_.n_fa_layers * (k_slab_bytes_ + v_slab_bytes_ + idx_slab_bytes_);
    }

    size_t saved_ram_bytes() const {
        const size_t st = staging_ram_bytes();
        return full_resident_ram_bytes() > st
            ? full_resident_ram_bytes() - st
            : 0;
    }

    const std::string & backing_path() const { return cfg_.backing_path; }
    uint32_t            n_fa_layers()  const { return cfg_.n_fa_layers; }
    uint32_t            n_ctx_max()    const { return cfg_.n_ctx_max; }

    // Grow host staging slots on demand when paged KV capacity expands.
    void ensure_staging_capacity(uint32_t required_tokens) {
        if (required_tokens > cfg_.n_ctx_max) {
            throw std::out_of_range("llama_qwen4_kv_streamer::ensure_staging_capacity exceeds n_ctx_max");
        }
        std::unique_lock<std::mutex> lk(mu_);
        if (required_tokens <= staging_cap_tokens_.load(std::memory_order_acquire)) {
            return;
        }
        cv_done_.wait(lk, [&] {
            for (const auto & s : slots_) {
                if (s.in_flight) return false;
            }
            return true;
        });
        if (required_tokens <= staging_cap_tokens_.load(std::memory_order_acquire)) {
            return;
        }
        size_t new_k = 0, new_v = 0, new_idx = 0;
        compute_staging_slabs(required_tokens, new_k, new_v, new_idx);
        for (auto & s : slots_) {
            s.k_buf.resize(new_k, 0);
            s.v_buf.resize(new_v, 0);
            if (new_idx > 0) {
                s.idx_buf.resize(new_idx, 0);
            }
        }
        staging_k_slab_bytes_   = new_k;
        staging_v_slab_bytes_   = new_v;
        staging_idx_slab_bytes_ = new_idx;
        staging_cap_tokens_.store(required_tokens, std::memory_order_release);
    }

    // Write contiguous token range [pos_start, pos_start + n_new) for full-attn layer `fa_idx` to backing store
    // (and mirror into the staging slot only if dense-resident without creating an unloaded gap).
    void write_tokens(
            uint32_t     fa_idx,
            uint32_t     pos_start,
            uint32_t     n_new,
            const void * k_src,
            const void * v_src,
            const void * idx_src = nullptr) {
        if (fa_idx >= cfg_.n_fa_layers || (uint64_t) pos_start + n_new > cfg_.n_ctx_max) {
            throw std::out_of_range("llama_qwen4_kv_streamer::write_tokens out of range");
        }
        if (n_new == 0) {
            return;
        }
        if (k_src == nullptr || v_src == nullptr) {
            throw std::invalid_argument("llama_qwen4_kv_streamer::write_tokens null k_src or v_src");
        }
        if (idx_slab_bytes_ > 0 && idx_src == nullptr) {
            throw std::invalid_argument("llama_qwen4_kv_streamer::write_tokens null idx_src when idx enabled");
        }

        if (pos_start + n_new > staging_cap_tokens_.load(std::memory_order_acquire)) {
            ensure_staging_capacity(pos_start + n_new);
        }

        const uint32_t slot_id = fa_idx % cfg_.n_slots;

        // Serialize against any in-flight prefetch/gather on this layer's staging slot so a background
        // pread can never publish stale pre-write bytes after write_tokens() returns.
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [&] { return !slots_[slot_id].in_flight; });
            slots_[slot_id].in_flight = true;
        }

        auto & slot = slots_[slot_id];
        bool ok = false;
        size_t written = 0;

        struct slot_release_guard {
            std::mutex &              mu;
            std::condition_variable & cv;
            staging_slot &            s;
            uint32_t                  fa;
            uint32_t                  pos_start;
            uint32_t                  n_new;
            bool &                    ok;
            size_t &                  written;
            stats &                   st;
            const config &            cfg;
            size_t                    idx_slab;
            const void *              k_src;
            const void *              v_src;
            const void *              idx_src;

            ~slot_release_guard() {
                {
                    std::lock_guard<std::mutex> lk(mu);
                    if (ok) {
                        st.append_bytes += written;
                        if (s.fa_idx == fa) {
                            if (s.dense_ready) {
                                if (pos_start <= s.n_tokens) {
                                    // Contiguous extension or in-range overwrite: mirror into staging buffer.
                                    std::memcpy(s.k_buf.data() + (size_t) pos_start * cfg.k_row_bytes,
                                                k_src, (size_t) n_new * cfg.k_row_bytes);
                                    std::memcpy(s.v_buf.data() + (size_t) pos_start * cfg.v_row_bytes,
                                                v_src, (size_t) n_new * cfg.v_row_bytes);
                                    if (idx_slab > 0 && idx_src != nullptr) {
                                        std::memcpy(s.idx_buf.data() + (size_t) pos_start * cfg.idx_row_bytes,
                                                    idx_src, (size_t) n_new * cfg.idx_row_bytes);
                                    }
                                    s.n_tokens = std::max(s.n_tokens, pos_start + n_new);
                                } else {
                                    // Non-contiguous write leaves an unloaded gap [s.n_tokens, pos_start):
                                    // invalidate dense cache so the next acquire_layer reloads cleanly from disk.
                                    s.dense_ready = false;
                                    s.n_tokens    = 0;
                                }
                            }
                            if (s.sparse_ready) {
                                s.sparse_ready = false;
                            }
                        }
                    } else if (s.fa_idx == fa) {
                        s.dense_ready  = false;
                        s.sparse_ready = false;
                        s.n_tokens     = 0;
                    }
                    s.in_flight = false;
                }
                cv.notify_all();
            }
        } guard{ mu_, cv_done_, slot, fa_idx, pos_start, n_new, ok, written, stats_,
                 cfg_, idx_slab_bytes_, k_src, v_src, idx_src };

        const uint64_t k_off = layer_k_offset(fa_idx) + (uint64_t) pos_start * cfg_.k_row_bytes;
        const uint64_t v_off = layer_v_offset(fa_idx) + (uint64_t) pos_start * cfg_.v_row_bytes;
        const size_t   k_len = (size_t) n_new * cfg_.k_row_bytes;
        const size_t   v_len = (size_t) n_new * cfg_.v_row_bytes;

        pwrite_all(k_src, k_len, k_off);
        pwrite_all(v_src, v_len, v_off);
        written = k_len + v_len;

        if (idx_slab_bytes_ > 0 && idx_src != nullptr) {
            const uint64_t idx_off = layer_idx_offset(fa_idx) + (uint64_t) pos_start * cfg_.idx_row_bytes;
            const size_t   idx_len = (size_t) n_new * cfg_.idx_row_bytes;
            pwrite_all(idx_src, idx_len, idx_off);
            written += idx_len;
        }
        ok = true;
    }

    // Mode 1 (Dense 3:1 Async Prefetch): schedule background pread of `fa_idx` [0, n_tokens)
    // into `slot = fa_idx % n_slots` while the 3 preceding GDN+MoE layers execute on HTP.
    void prefetch_layer_async(uint32_t fa_idx, uint32_t n_tokens) {
        if (fa_idx >= cfg_.n_fa_layers || n_tokens > cfg_.n_ctx_max) {
            throw std::out_of_range("llama_qwen4_kv_streamer::prefetch_layer_async out of range");
        }
        if (n_tokens > staging_cap_tokens_.load(std::memory_order_acquire)) {
            ensure_staging_capacity(n_tokens);
        }
        const uint32_t slot_id = fa_idx % cfg_.n_slots;
        std::unique_lock<std::mutex> lk(mu_);
        // Wait if this staging slot is currently in-flight for a previous layer or write
        cv_done_.wait(lk, [&] { return !slots_[slot_id].in_flight; });
        if (slots_[slot_id].dense_ready && !slots_[slot_id].last_error &&
            slots_[slot_id].fa_idx == fa_idx && slots_[slot_id].n_tokens >= n_tokens) {
            return;
        }
        slots_[slot_id].in_flight    = true;
        slots_[slot_id].dense_ready  = false;
        slots_[slot_id].sparse_ready = false;
        slots_[slot_id].last_error   = nullptr;
        slots_[slot_id].fa_idx       = fa_idx;
        slots_[slot_id].n_tokens     = n_tokens;
        queue_.push_back({ fa_idx, slot_id, n_tokens });
        lk.unlock();
        cv_req_.notify_one();
    }

    // Wait for `fa_idx` [0, n_tokens) to become dense-resident in its staging slot and return pointers.
    // Records exact caller stall duration (zero if fully hidden behind the 3 GDN layers!).
    layer_view acquire_layer(uint32_t fa_idx, uint32_t n_tokens) {
        if (fa_idx >= cfg_.n_fa_layers || n_tokens > cfg_.n_ctx_max) {
            throw std::out_of_range("llama_qwen4_kv_streamer::acquire_layer out of range");
        }
        if (n_tokens > staging_cap_tokens_.load(std::memory_order_acquire)) {
            ensure_staging_capacity(n_tokens);
        }
        const uint32_t slot_id = fa_idx % cfg_.n_slots;
        const auto t0 = std::chrono::steady_clock::now();

        std::unique_lock<std::mutex> lk(mu_);
        auto & slot = slots_[slot_id];

        // If a different layer or a shorter prefetch is currently in-flight on this slot,
        // wait for it to finish before inspecting or enqueuing our request (prevents deadlock & short-reads).
        if (slot.in_flight && (slot.fa_idx != fa_idx || slot.n_tokens < n_tokens)) {
            cv_done_.wait(lk, [&] { return !slot.in_flight; });
        }

        if (!slot.in_flight) {
            const bool already_ready =
                slot.dense_ready && !slot.last_error &&
                slot.fa_idx == fa_idx && slot.n_tokens >= n_tokens;
            if (!already_ready) {
                slot.in_flight    = true;
                slot.dense_ready  = false;
                slot.sparse_ready = false;
                slot.last_error   = nullptr;
                slot.fa_idx       = fa_idx;
                slot.n_tokens     = n_tokens;
                queue_.push_back({ fa_idx, slot_id, n_tokens });
                cv_req_.notify_one();
            }
        }

        cv_done_.wait(lk, [&] { return !slot.in_flight; });

        const auto t1 = std::chrono::steady_clock::now();
        stats_.acquire_stall_us += (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();

        if (slot.last_error) {
            std::exception_ptr err = slot.last_error;
            slot.last_error = nullptr;
            std::rethrow_exception(err);
        }
        if (!slot.dense_ready || slot.fa_idx != fa_idx || slot.n_tokens < n_tokens) {
            throw std::runtime_error("llama_qwen4_kv_streamer::acquire_layer: slot state mismatch after wait");
        }

        return layer_view{
            fa_idx,
            slot_id,
            slot.n_tokens,
            slot.k_buf.data(),
            slot.v_buf.data(),
            idx_slab_bytes_ > 0 ? slot.idx_buf.data() : nullptr
        };
    }

    // Mode 2 (QSA Block-Sparse On-Demand Gather):
    // Given QSA-selected block IDs (sorted or unsorted) of size `compress_ratio` plus optional
    // incomplete tail [tail_start, tail_start + tail_tokens), gather ONLY those selected KV tokens
    // into `slot_id` in coalesced contiguous pread runs (O(1) <= 2048 tokens = 4 MiB F16 / 2.1 MiB Q8_0!).
    layer_view gather_qsa_blocks(
            uint32_t         fa_idx,
            const uint32_t * block_ids,
            uint32_t         n_blocks,
            uint32_t         compress_ratio,
            uint32_t         tail_start,
            uint32_t         tail_tokens,
            uint32_t         slot_id = 0) {
        if (fa_idx >= cfg_.n_fa_layers || slot_id >= cfg_.n_slots || compress_ratio == 0) {
            throw std::out_of_range("llama_qwen4_kv_streamer::gather_qsa_blocks out of range");
        }
        if (n_blocks > 0 && block_ids == nullptr) {
            throw std::invalid_argument("llama_qwen4_kv_streamer::gather_qsa_blocks null block_ids");
        }

        const auto t0 = std::chrono::steady_clock::now();

        // Sort & deduplicate block IDs, then merge adjacent blocks into contiguous I/O runs (overflow-safe uint64_t)
        std::vector<uint32_t> sorted_blocks(block_ids, block_ids + n_blocks);
        std::sort(sorted_blocks.begin(), sorted_blocks.end());
        sorted_blocks.erase(std::unique(sorted_blocks.begin(), sorted_blocks.end()), sorted_blocks.end());

        struct token_run {
            uint64_t pos;
            uint64_t len;
        };
        std::vector<token_run> runs;
        runs.reserve(sorted_blocks.size() + 1);
        for (uint32_t b : sorted_blocks) {
            const uint64_t p = (uint64_t) b * (uint64_t) compress_ratio;
            const uint64_t l = (uint64_t) compress_ratio;
            if (p > cfg_.n_ctx_max || l > cfg_.n_ctx_max - p) {
                throw std::out_of_range("llama_qwen4_kv_streamer::gather_qsa_blocks block out of bounds");
            }
            if (!runs.empty() && runs.back().pos + runs.back().len == p) {
                runs.back().len += l;
            } else {
                runs.push_back({ p, l });
            }
        }
        if (tail_tokens > 0) {
            const uint64_t tp = (uint64_t) tail_start;
            const uint64_t tl = (uint64_t) tail_tokens;
            if (tp > cfg_.n_ctx_max || tl > cfg_.n_ctx_max - tp) {
                throw std::out_of_range("llama_qwen4_kv_streamer::gather_qsa_blocks tail out of bounds");
            }
            if (!runs.empty() && runs.back().pos + runs.back().len == tp) {
                runs.back().len += tl;
            } else {
                runs.push_back({ tp, tl });
            }
        }

        uint64_t total_toks_u64 = 0;
        for (const auto & r : runs) {
            if (r.len > cfg_.n_ctx_max - total_toks_u64) {
                throw std::out_of_range("llama_qwen4_kv_streamer::gather_qsa_blocks total exceeds staging capacity");
            }
            total_toks_u64 += r.len;
        }
        const uint32_t total_toks = (uint32_t) total_toks_u64;
        if (total_toks > staging_cap_tokens_.load(std::memory_order_acquire)) {
            ensure_staging_capacity(total_toks);
        }

        // Claim slot_id exclusively via in_flight so no concurrent prefetch/write can overwrite slot.{k,v}_buf.
        // Always clears dense_ready so a subsequent acquire_layer() never mistakes sparse data for a dense prefix.
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [&] { return !slots_[slot_id].in_flight; });
            slots_[slot_id].in_flight    = true;
            slots_[slot_id].dense_ready  = false;
            slots_[slot_id].sparse_ready = false;
            slots_[slot_id].last_error   = nullptr;
            slots_[slot_id].fa_idx       = fa_idx;
            slots_[slot_id].n_tokens     = 0;
        }

        auto & slot = slots_[slot_id];
        bool ok = false;
        uint64_t bytes_read = 0;
        uint64_t syscalls   = 0;

        struct gather_guard {
            std::mutex &              mu;
            std::condition_variable & cv;
            staging_slot &            s;
            uint32_t                  fa;
            uint32_t                  total_toks;
            bool &                    ok;
            uint64_t &                bytes_read;
            uint64_t &                syscalls;
            stats &                   st;
            std::chrono::steady_clock::time_point t0;

            ~gather_guard() {
                const auto t1 = std::chrono::steady_clock::now();
                {
                    std::lock_guard<std::mutex> lk(mu);
                    s.fa_idx       = fa;
                    s.dense_ready  = false;
                    s.sparse_ready = ok;
                    s.n_tokens     = ok ? total_toks : 0;
                    s.in_flight    = false;
                    if (ok) {
                        st.qsa_gather_calls++;
                        st.qsa_gather_bytes   += bytes_read;
                        st.qsa_pread_syscalls += syscalls;
                        st.qsa_gather_us      += (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
                    }
                }
                cv.notify_all();
            }
        } guard{ mu_, cv_done_, slot, fa_idx, total_toks, ok, bytes_read, syscalls, stats_, t0 };

        uint64_t dst_tok = 0;
        for (const auto & r : runs) {
            const size_t k_len = (size_t) (r.len * cfg_.k_row_bytes);
            const size_t v_len = (size_t) (r.len * cfg_.v_row_bytes);
            pread_all(slot.k_buf.data() + (size_t) (dst_tok * cfg_.k_row_bytes),
                      k_len, layer_k_offset(fa_idx) + r.pos * cfg_.k_row_bytes);
            pread_all(slot.v_buf.data() + (size_t) (dst_tok * cfg_.v_row_bytes),
                      v_len, layer_v_offset(fa_idx) + r.pos * cfg_.v_row_bytes);
            bytes_read += k_len + v_len;
            syscalls += 2;
            dst_tok += r.len;
        }
        ok = true;

        return layer_view{
            fa_idx,
            slot_id,
            total_toks,
            slot.k_buf.data(),
            slot.v_buf.data(),
            nullptr
        };
    }

    stats get_stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        return stats_;
    }

    void reset_stats() {
        std::lock_guard<std::mutex> lk(mu_);
        stats_ = {};
    }

    void invalidate_slots() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&] {
            for (const auto & s : slots_) {
                if (s.in_flight) return false;
            }
            return true;
        });
        for (auto & s : slots_) {
            s.dense_ready  = false;
            s.sparse_ready = false;
            s.last_error   = nullptr;
            s.n_tokens     = 0;
        }
    }

private:
    struct scoped_fd {
        int fd = -1;
        scoped_fd() = default;
        ~scoped_fd() { reset(); }
        scoped_fd(const scoped_fd &) = delete;
        scoped_fd & operator=(const scoped_fd &) = delete;
        void reset(int new_fd = -1) {
            if (fd >= 0) {
                ::close(fd);
            }
            fd = new_fd;
        }
        bool valid() const { return fd >= 0; }
        int  get()   const { return fd; }
    };

    struct staging_slot {
        uint32_t             fa_idx       = 0;
        uint32_t             n_tokens     = 0;
        bool                 in_flight    = false;
        bool                 dense_ready  = false;
        bool                 sparse_ready = false;
        std::exception_ptr   last_error;
        std::vector<uint8_t> k_buf;
        std::vector<uint8_t> v_buf;
        std::vector<uint8_t> idx_buf;
    };

    struct prefetch_req {
        uint32_t fa_idx;
        uint32_t slot_id;
        uint32_t n_tokens;
    };

    static uint64_t checked_mul_u64(uint64_t a, uint64_t b, const char * what) {
        if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) {
            throw std::overflow_error(std::string("llama_qwen4_kv_streamer overflow in ") + what);
        }
        return a * b;
    }

    static uint64_t checked_add_u64(uint64_t a, uint64_t b, const char * what) {
        if (b > std::numeric_limits<uint64_t>::max() - a) {
            throw std::overflow_error(std::string("llama_qwen4_kv_streamer overflow in ") + what);
        }
        return a + b;
    }

    static uint64_t checked_align_up_u64(uint64_t n, uint64_t align) {
        const uint64_t rem = n % align;
        return rem == 0 ? n : checked_add_u64(n, align - rem, "align_up");
    }

    uint64_t layer_k_offset(uint32_t fa_idx) const {
        return (uint64_t) fa_idx * (uint64_t) layer_stride_bytes_;
    }

    uint64_t layer_v_offset(uint32_t fa_idx) const {
        return (uint64_t) fa_idx * (uint64_t) layer_stride_bytes_ + (uint64_t) k_slab_bytes_;
    }

    uint64_t layer_idx_offset(uint32_t fa_idx) const {
        return (uint64_t) fa_idx * (uint64_t) layer_stride_bytes_ + (uint64_t) k_slab_bytes_ + (uint64_t) v_slab_bytes_;
    }

    void pread_all(void * dst, size_t len, uint64_t off) const {
        uint8_t * p = static_cast<uint8_t *>(dst);
        size_t done = 0;
        while (done < len) {
            const ssize_t n = ::pread(fd_.get(), p + done, len - done, (off_t) (off + done));
            if (n < 0) {
                if (errno == EINTR) {
                    continue;
                }
                throw std::runtime_error(std::string("llama_qwen4_kv_streamer: pread failed: ") + std::strerror(errno));
            }
            if (n == 0) {
                throw std::runtime_error("llama_qwen4_kv_streamer: pread hit unexpected EOF");
            }
            done += (size_t) n;
        }
    }

    void pwrite_all(const void * src, size_t len, uint64_t off) const {
        const uint8_t * p = static_cast<const uint8_t *>(src);
        size_t done = 0;
        while (done < len) {
            const ssize_t n = ::pwrite(fd_.get(), p + done, len - done, (off_t) (off + done));
            if (n < 0) {
                if (errno == EINTR) {
                    continue;
                }
                throw std::runtime_error(std::string("llama_qwen4_kv_streamer: pwrite failed: ") + std::strerror(errno));
            }
            if (n == 0) {
                throw std::runtime_error("llama_qwen4_kv_streamer: pwrite made zero progress");
            }
            done += (size_t) n;
        }
    }

    void worker_loop() {
        while (true) {
            prefetch_req req{};
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_req_.wait(lk, [&] { return stop_ || !queue_.empty(); });
                if (stop_ && queue_.empty()) {
                    return;
                }
                req = queue_.front();
                queue_.erase(queue_.begin());
            }

            const auto t0 = std::chrono::steady_clock::now();
            auto & slot = slots_[req.slot_id];
            const size_t k_len   = (size_t) req.n_tokens * cfg_.k_row_bytes;
            const size_t v_len   = (size_t) req.n_tokens * cfg_.v_row_bytes;
            const size_t idx_len = idx_slab_bytes_ > 0 ? (size_t) req.n_tokens * cfg_.idx_row_bytes : 0;

            std::exception_ptr err;
            try {
                if (k_len > 0) {
                    pread_all(slot.k_buf.data(), k_len, layer_k_offset(req.fa_idx));
                }
                if (v_len > 0) {
                    pread_all(slot.v_buf.data(), v_len, layer_v_offset(req.fa_idx));
                }
                if (idx_len > 0) {
                    pread_all(slot.idx_buf.data(), idx_len, layer_idx_offset(req.fa_idx));
                }
            } catch (...) {
                err = std::current_exception();
            }

            const auto t1 = std::chrono::steady_clock::now();
            const uint64_t dt_us = (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();

            {
                std::lock_guard<std::mutex> lk(mu_);
                slot.in_flight    = false;
                slot.last_error   = err;
                slot.dense_ready  = (err == nullptr);
                slot.sparse_ready = false;
                if (err == nullptr) {
                    stats_.prefetch_reqs++;
                    stats_.prefetch_bytes += k_len + v_len + idx_len;
                    stats_.prefetch_io_us += dt_us;
                } else {
                    slot.n_tokens = 0;
                }
            }
            cv_done_.notify_all();
        }
    }

    void compute_staging_slabs(uint32_t cap_tokens, size_t & out_k, size_t & out_v, size_t & out_idx) const {
        const uint64_t k_raw   = checked_mul_u64(cap_tokens, cfg_.k_row_bytes, "staging_k_slab");
        const uint64_t v_raw   = checked_mul_u64(cap_tokens, cfg_.v_row_bytes, "staging_v_slab");
        const uint64_t idx_raw = cfg_.idx_row_bytes > 0
            ? checked_mul_u64(cap_tokens, cfg_.idx_row_bytes, "staging_idx_slab")
            : 0;
        out_k   = (size_t) checked_align_up_u64(k_raw, 4096);
        out_v   = (size_t) checked_align_up_u64(v_raw, 4096);
        out_idx = idx_raw > 0 ? (size_t) checked_align_up_u64(idx_raw, 4096) : 0;
    }

    config    cfg_;
    scoped_fd fd_;
    size_t    k_slab_bytes_           = 0;
    size_t    v_slab_bytes_           = 0;
    size_t    idx_slab_bytes_         = 0;
    size_t    layer_stride_bytes_     = 0;
    size_t    total_file_bytes_       = 0;
    std::atomic<uint32_t> staging_cap_tokens_{ 0 };
    size_t    staging_k_slab_bytes_   = 0;
    size_t    staging_v_slab_bytes_   = 0;
    size_t    staging_idx_slab_bytes_ = 0;

    std::vector<staging_slot> slots_;
    mutable std::mutex        mu_;
    std::condition_variable   cv_req_;
    std::condition_variable   cv_done_;
    std::vector<prefetch_req> queue_;
    bool                      stop_ = false;
    std::thread               worker_;
    stats                     stats_;
};
