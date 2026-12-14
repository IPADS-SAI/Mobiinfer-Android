#pragma once

//
// Qwen4 Hybrid KV Cache + GDN State Footprint Math & Path-B 3:1 Pipelined KV Streamer
//
// Exploits Qwen4-35B-A3B's 3:1 GDN-to-FullAttn cadence (40 layers = 30 GDN + 10 Full-Attn at
// L = 3, 7, 11, ..., 39):
//   - Between every pair of Full-Attention layers, 3 full GDN + MoE layers execute on HTP
//     (~7.4 ms DSP floor / ~8.9 ms decode wall time on flagship mobile Hexagon HTP).
//   - A 2-slot double-buffered staging pool cuts resident Full-Attn KV RAM by 80% (10 -> 2 slots)
//     while a multi-threaded background I/O pool prefetches layer (fa_idx + 1) from a UFS backing
//     file during the 3 intervening GDN layers.
//   - For long contexts beyond Qwen4's QSA budget (n_kv > indexer_top_k), the QSA block-sparse
//     gather path reads only the selected <= 2048 tokens (4.0 MiB F16 / 2.125 MiB Q8_0 per layer),
//     achieving O(1) I/O per layer independent of context length (16K..128K+).
//   - Parallel O_DIRECT + 64-token K/V block interleaving:
//     * For Qwen4-35B-A3B (n_head_kv=2, head_dim=256, compress_ratio=64):
//         Q8_0: 64 * (544 + 544)   =  69,632 B = exactly 17 * 4,096 B
//         F16:  64 * (1024 + 1024) = 131,072 B = exactly 32 * 4,096 B
//       Every 64-token QSA block is naturally 4 KiB page-aligned with zero padding, halving
//       random pread syscalls (K+V in a single I/O) and enabling zero-amplification O_DIRECT
//       reads without polluting the OS page cache.
//     * A lightweight work-stealing I/O thread pool drives high queue depth (QD=4..8) on UFS 4.x
//       for both dense B1 async prefetch and sparse B2 QSA block gather.
//     * Automatically probes O_DIRECT at open time and silently falls back to multi-threaded
//       buffered pread/pwrite on filesystems that reject O_DIRECT (e.g., tmpfs).
//

#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <fcntl.h>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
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
// Path-B: 3:1 Cadence Double-Buffered Full-Attention KV Layer Streamer
// with Parallel O_DIRECT I/O Thread Pool & 64-Token K/V Block Interleaving
//
class llama_qwen4_kv_streamer {
public:
    static constexpr size_t kDirectAlign = 4096;

    struct config {
        uint32_t    n_fa_layers        = 10;
        uint32_t    n_ctx_max          = 16384;
        uint32_t    k_row_bytes        = 1024;  // e.g., 512 elems * 2B (F16) or 544B (Q8_0)
        uint32_t    v_row_bytes        = 1024;
        uint32_t    idx_row_bytes      = 256;   // 0 if indexer_k stays resident in HTP RAM
        uint32_t    n_slots            = 2;     // double-buffered staging slots (2 of 10 layers -> -80% KV RAM)
        uint32_t    staging_cap_tokens = 0;     // 0 = n_ctx_max; >0 bounds initial host staging RAM for paged KV
        std::string backing_path;
        // Parallel O_DIRECT & block-interleaving options (backward compatible defaults):
        uint32_t    n_io_threads       = 0;     // 0 = auto (LLAMA_KV_OFFLOAD_IO_THREADS or default 6)
        int         o_direct           = -1;    // -1 = auto (LLAMA_KV_OFFLOAD_O_DIRECT or probe-on), 0 = off, 1 = on
        int         interleave_kv      = -1;    // -1 = auto (LLAMA_KV_OFFLOAD_INTERLEAVE_KV or default on), 0 = split, 1 = interleaved
        uint32_t    block_tokens       = 64;    // tokens per interleaved K+V block (64 -> exact 4 KiB aligned on Qwen4 Q8_0 & F16)
        uint32_t    io_chunk_kb        = 0;     // 0 = auto (LLAMA_KV_OFFLOAD_CHUNK_KB or default 1024 KiB)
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
        uint64_t prefetch_io_us      = 0; // total worker pread wall time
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

        // Resolve parallel I/O, O_DIRECT, block interleaving, and stripe size settings
        io_threads_ = resolve_io_threads(cfg_.n_io_threads);
        interleaved_ = resolve_bool_option(cfg_.interleave_kv, "LLAMA_KV_OFFLOAD_INTERLEAVE_KV", true);
        block_tokens_ = cfg_.block_tokens > 0 ? cfg_.block_tokens : 64u;
        io_chunk_bytes_ = (size_t) resolve_chunk_kb(cfg_.io_chunk_kb) * 1024u;
        const bool want_direct = resolve_bool_option(cfg_.o_direct, "LLAMA_KV_OFFLOAD_O_DIRECT", true);

        // Compute logical RAM slabs (unchanged regardless of on-disk block interleaving)
        const uint64_t k_raw   = checked_mul_u64(cfg_.n_ctx_max, cfg_.k_row_bytes, "k_slab_bytes");
        const uint64_t v_raw   = checked_mul_u64(cfg_.n_ctx_max, cfg_.v_row_bytes, "v_slab_bytes");
        const uint64_t idx_raw = cfg_.idx_row_bytes > 0
            ? checked_mul_u64(cfg_.n_ctx_max, cfg_.idx_row_bytes, "idx_slab_bytes")
            : 0;

        const uint64_t k_slab_u64   = checked_align_up_u64(k_raw, kDirectAlign);
        const uint64_t v_slab_u64   = checked_align_up_u64(v_raw, kDirectAlign);
        const uint64_t idx_slab_u64 = idx_raw > 0 ? checked_align_up_u64(idx_raw, kDirectAlign) : 0;

        uint64_t layer_stride_u64 = 0;
        if (interleaved_) {
            const uint64_t blk_k_u64    = checked_mul_u64(block_tokens_, cfg_.k_row_bytes, "block_k_bytes");
            const uint64_t blk_v_u64    = checked_mul_u64(block_tokens_, cfg_.v_row_bytes, "block_v_bytes");
            const uint64_t blk_raw_u64  = checked_add_u64(blk_k_u64, blk_v_u64, "block_raw_bytes");
            const uint64_t blk_str_u64  = checked_align_up_u64(blk_raw_u64, kDirectAlign);
            const uint64_t n_blks_u64   = ((uint64_t) cfg_.n_ctx_max + block_tokens_ - 1u) / block_tokens_;
            const uint64_t kv_file_u64  = checked_align_up_u64(
                checked_mul_u64(n_blks_u64, blk_str_u64, "kv_file_slab_bytes"), kDirectAlign);

            if (blk_str_u64 > std::numeric_limits<size_t>::max() ||
                kv_file_u64 > std::numeric_limits<size_t>::max()) {
                throw std::overflow_error("llama_qwen4_kv_streamer: interleaved block slab exceeds size_t");
            }
            block_k_bytes_      = (size_t) blk_k_u64;
            block_v_bytes_      = (size_t) blk_v_u64;
            block_stride_bytes_ = (size_t) blk_str_u64;
            n_blocks_max_       = n_blks_u64;
            kv_file_slab_bytes_ = (size_t) kv_file_u64;
            layer_stride_u64    = checked_add_u64(kv_file_u64, idx_slab_u64, "layer_stride");
        } else {
            layer_stride_u64 = checked_add_u64(
                checked_add_u64(k_slab_u64, v_slab_u64, "layer_stride"),
                idx_slab_u64, "layer_stride");
        }

        const uint64_t total_file_u64 = checked_mul_u64(layer_stride_u64, cfg_.n_fa_layers, "total_file_bytes");

        if (total_file_u64 > (uint64_t) std::numeric_limits<off_t>::max() ||
            layer_stride_u64 > std::numeric_limits<size_t>::max()) {
            throw std::overflow_error("llama_qwen4_kv_streamer: backing file size exceeds off_t/size_t");
        }

        k_slab_bytes_       = (size_t) k_slab_u64;
        v_slab_bytes_       = (size_t) v_slab_u64;
        idx_slab_bytes_     = (size_t) idx_slab_u64;
        layer_stride_bytes_ = (size_t) layer_stride_u64;
        total_file_bytes_   = total_file_u64;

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

        // Probe O_DIRECT safely; silently fall back to buffered I/O on tmpfs / unsupported FS
        if (want_direct) {
            probe_o_direct();
        }

        // Per-layer dirty generation tracking for buffered-write -> O_DIRECT-read coherence
        layer_dirty_gen_.reset(new std::atomic<uint64_t>[cfg_.n_fa_layers]);
        for (uint32_t i = 0; i < cfg_.n_fa_layers; ++i) {
            layer_dirty_gen_[i].store(0, std::memory_order_relaxed);
        }

        // Allocate only `n_slots` (default 2) 4 KiB-aligned staging buffers instead of `n_fa_layers` (10) -> -80% RAM!
        slots_.resize(cfg_.n_slots);
        for (auto & s : slots_) {
            s.k_buf.resize_zero(staging_k_slab_bytes_);
            s.v_buf.resize_zero(staging_v_slab_bytes_);
            if (staging_idx_slab_bytes_ > 0) {
                s.idx_buf.resize_zero(staging_idx_slab_bytes_);
            }
        }

        // Start helper I/O pool threads (io_threads_ - 1 helpers + participating caller = io_threads_ concurrency)
        // and the async prefetch worker thread. Exception-safe teardown if thread creation fails.
        try {
            const uint32_t n_helpers = io_threads_ > 1 ? io_threads_ - 1 : 0;
            pool_threads_.reserve(n_helpers);
            for (uint32_t i = 0; i < n_helpers; ++i) {
                pool_threads_.emplace_back([this] { pool_worker_loop(); });
            }
            worker_ = std::thread([this] { worker_loop(); });
        } catch (...) {
            shutdown_threads();
            throw;
        }
    }

    ~llama_qwen4_kv_streamer() {
        shutdown_threads();
        // direct_fd_ and fd_ closed automatically by scoped_fd destructors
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

    const std::string & backing_path()    const { return cfg_.backing_path; }
    uint32_t            n_fa_layers()     const { return cfg_.n_fa_layers; }
    uint32_t            n_ctx_max()       const { return cfg_.n_ctx_max; }
    bool                o_direct_active() const { return o_direct_active_; }
    bool                interleaved_kv()  const { return interleaved_; }
    uint32_t            io_threads()      const { return io_threads_; }
    uint32_t            block_tokens()    const { return block_tokens_; }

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
            s.k_buf.resize_zero(new_k);
            s.v_buf.resize_zero(new_v);
            if (new_idx > 0) {
                s.idx_buf.resize_zero(new_idx);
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

        const uint8_t * kp = static_cast<const uint8_t *>(k_src);
        const uint8_t * vp = static_cast<const uint8_t *>(v_src);
        const size_t k_len = (size_t) n_new * cfg_.k_row_bytes;
        const size_t v_len = (size_t) n_new * cfg_.v_row_bytes;

        if (interleaved_) {
            write_kv_interleaved(fa_idx, pos_start, n_new, kp, vp, slot.bounce);
        } else {
            write_kv_separate(fa_idx, pos_start, n_new, kp, vp, slot.bounce);
        }
        written = k_len + v_len;

        if (idx_slab_bytes_ > 0 && idx_src != nullptr) {
            const uint64_t idx_off = layer_idx_offset(fa_idx) + (uint64_t) pos_start * cfg_.idx_row_bytes;
            const size_t   idx_len = (size_t) n_new * cfg_.idx_row_bytes;
            write_slab_range(fa_idx, static_cast<const uint8_t *>(idx_src), idx_len, idx_off, slot.bounce);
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
    // into `slot_id` in parallel coalesced contiguous pread runs (O(1) <= 2048 tokens = 4 MiB F16 / 2.1 MiB Q8_0!).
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
            uint64_t dst_tok;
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
                runs.push_back({ p, l, 0 });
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
                runs.push_back({ tp, tl, 0 });
            }
        }

        uint64_t total_toks_u64 = 0;
        for (auto & r : runs) {
            if (r.len > cfg_.n_ctx_max - total_toks_u64) {
                throw std::out_of_range("llama_qwen4_kv_streamer::gather_qsa_blocks total exceeds staging capacity");
            }
            r.dst_tok = total_toks_u64;
            total_toks_u64 += r.len;
        }
        const uint32_t total_toks = (uint32_t) total_toks_u64;
        if (total_toks > staging_cap_tokens_.load(std::memory_order_acquire)) {
            ensure_staging_capacity(total_toks);
        }

        // Longest-Processing-Time-First dispatch order eliminates tail stragglers when coalesced
        // multi-block runs (e.g. recent window) appear at the end of ascending token order.
        // Output placement is unchanged because r.dst_tok was precomputed in ascending order.
        if (runs.size() > 1 && io_threads_ > 1) {
            std::stable_sort(runs.begin(), runs.end(), [](const token_run & a, const token_run & b) {
                return a.len > b.len;
            });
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

        if (!runs.empty()) {
            if (o_direct_active_) {
                ensure_flushed_for_direct(fa_idx);
            }

            std::atomic<uint64_t> syscalls_acc{ 0 };
            bytes_read = (uint64_t) total_toks * ((uint64_t) cfg_.k_row_bytes + (uint64_t) cfg_.v_row_bytes);

            if (interleaved_) {
                struct gather_interleaved_ctx {
                    const llama_qwen4_kv_streamer * self;
                    uint32_t                        fa_idx;
                    staging_slot *                  slot;
                    const std::vector<token_run> *  runs;
                    std::atomic<uint64_t> *         syscalls_acc;
                };
                gather_interleaved_ctx ctx{ this, fa_idx, &slot, &runs, &syscalls_acc };
                run_parallel(runs.size(), slot.bounce, &ctx,
                    [](void * raw, size_t idx, aligned_buffer & bounce) {
                        auto * c = static_cast<gather_interleaved_ctx *>(raw);
                        const auto & r = (*c->runs)[idx];
                        const uint64_t n_sc = c->self->read_interleaved_token_run(
                            c->fa_idx, r.pos, r.len, r.dst_tok, *c->slot, bounce);
                        c->syscalls_acc->fetch_add(n_sc, std::memory_order_relaxed);
                    });
            } else {
                // Separate slabs: schedule K and V reads as 2 * runs.size() independent parallel I/O tasks
                struct gather_separate_ctx {
                    const llama_qwen4_kv_streamer * self;
                    uint32_t                        fa_idx;
                    staging_slot *                  slot;
                    const std::vector<token_run> *  runs;
                    std::atomic<uint64_t> *         syscalls_acc;
                };
                gather_separate_ctx ctx{ this, fa_idx, &slot, &runs, &syscalls_acc };
                run_parallel(runs.size() * 2u, slot.bounce, &ctx,
                    [](void * raw, size_t idx, aligned_buffer & bounce) {
                        auto * c = static_cast<gather_separate_ctx *>(raw);
                        const auto & r = (*c->runs)[idx / 2u];
                        const bool is_v = (idx & 1u) != 0;
                        const size_t row_b = is_v ? c->self->cfg_.v_row_bytes : c->self->cfg_.k_row_bytes;
                        const uint64_t base_off = is_v ? c->self->layer_v_offset(c->fa_idx) : c->self->layer_k_offset(c->fa_idx);
                        uint8_t * dst = (is_v ? c->slot->v_buf.data() : c->slot->k_buf.data()) + (size_t) (r.dst_tok * row_b);
                        const uint64_t n_sc = c->self->read_slab_range(
                            dst, (size_t) (r.len * row_b), base_off + r.pos * row_b, bounce);
                        c->syscalls_acc->fetch_add(n_sc, std::memory_order_relaxed);
                    });
            }
            syscalls = syscalls_acc.load(std::memory_order_relaxed);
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

    // 4 KiB-aligned RAII memory buffer for O_DIRECT staging slots and per-thread bounce buffers
    struct aligned_buffer {
        uint8_t * ptr = nullptr;
        size_t    len = 0;
        size_t    cap = 0;

        aligned_buffer() = default;
        ~aligned_buffer() { free_mem(); }
        aligned_buffer(const aligned_buffer &) = delete;
        aligned_buffer & operator=(const aligned_buffer &) = delete;
        aligned_buffer(aligned_buffer && o) noexcept : ptr(o.ptr), len(o.len), cap(o.cap) {
            o.ptr = nullptr;
            o.len = 0;
            o.cap = 0;
        }
        aligned_buffer & operator=(aligned_buffer && o) noexcept {
            if (this != &o) {
                free_mem();
                ptr = o.ptr;
                len = o.len;
                cap = o.cap;
                o.ptr = nullptr;
                o.len = 0;
                o.cap = 0;
            }
            return *this;
        }

        void free_mem() noexcept {
            if (ptr != nullptr) {
                std::free(ptr);
                ptr = nullptr;
            }
            len = 0;
            cap = 0;
        }

        void resize_zero(size_t new_len) {
            if (new_len == 0) {
                len = 0;
                return;
            }
            if (new_len <= cap) {
                if (new_len > len) {
                    std::memset(ptr + len, 0, new_len - len);
                }
                len = new_len;
                return;
            }
            const size_t alloc_bytes = (new_len + kDirectAlign - 1u) & ~(kDirectAlign - 1u);
            if (alloc_bytes < new_len) {
                throw std::bad_alloc();
            }
            void * p = nullptr;
            if (::posix_memalign(&p, kDirectAlign, alloc_bytes) != 0 || p == nullptr) {
                throw std::bad_alloc();
            }
            if (ptr != nullptr && len > 0) {
                std::memcpy(p, ptr, len);
            }
            if (alloc_bytes > len) {
                std::memset(static_cast<uint8_t *>(p) + len, 0, alloc_bytes - len);
            }
            std::free(ptr);
            ptr = static_cast<uint8_t *>(p);
            len = new_len;
            cap = alloc_bytes;
        }

        void ensure_capacity(size_t need) {
            if (need <= cap) {
                return;
            }
            const size_t alloc_bytes = (need + kDirectAlign - 1u) & ~(kDirectAlign - 1u);
            if (alloc_bytes < need) {
                throw std::bad_alloc();
            }
            void * p = nullptr;
            if (::posix_memalign(&p, kDirectAlign, alloc_bytes) != 0 || p == nullptr) {
                throw std::bad_alloc();
            }
            std::free(ptr);
            ptr = static_cast<uint8_t *>(p);
            cap = alloc_bytes;
            len = alloc_bytes;
        }

        uint8_t *       data()       { return ptr; }
        const uint8_t * data() const { return ptr; }
        size_t          size() const { return len; }
        bool            empty() const { return len == 0; }
    };

    struct staging_slot {
        uint32_t           fa_idx       = 0;
        uint32_t           n_tokens     = 0;
        bool               in_flight    = false;
        bool               dense_ready  = false;
        bool               sparse_ready = false;
        std::exception_ptr last_error;
        aligned_buffer     k_buf;
        aligned_buffer     v_buf;
        aligned_buffer     idx_buf;
        aligned_buffer     bounce; // exclusively owned by the thread holding slot.in_flight
    };

    struct prefetch_req {
        uint32_t fa_idx;
        uint32_t slot_id;
        uint32_t n_tokens;
    };

    struct io_batch {
        size_t              total          = 0;
        std::atomic<size_t> next_idx{ 0 };
        std::atomic<bool>   has_err{ false };
        size_t              completed      = 0;
        size_t              active_workers = 0;
        std::exception_ptr  first_err;
        void *              ctx            = nullptr;
        void (*fn)(void *, size_t, aligned_buffer &) = nullptr;
    };

    static uint32_t resolve_io_threads(uint32_t cfg_val) {
        uint32_t n = cfg_val;
        if (n == 0) {
            if (const char * env = std::getenv("LLAMA_KV_OFFLOAD_IO_THREADS"); env && *env) {
                char * end = nullptr;
                errno = 0;
                const long v = std::strtol(env, &end, 10);
                if (end != env && v > 0) {
                    const long clamped = std::max<long>(1l, std::min<long>(v, 32l));
                    n = (uint32_t) clamped;
                }
            }
        }
        if (n == 0) {
            n = 6u; // saturates mobile UFS 4.x command queue (QD=4..8) without oversubscribing CPU
        }
        return std::max<uint32_t>(1u, std::min<uint32_t>(n, 32u));
    }

    static uint32_t resolve_chunk_kb(uint32_t cfg_val) {
        uint32_t kb = cfg_val;
        if (kb == 0) {
            if (const char * env = std::getenv("LLAMA_KV_OFFLOAD_CHUNK_KB"); env && *env) {
                char * end = nullptr;
                errno = 0;
                const long v = std::strtol(env, &end, 10);
                if (end != env && v > 0) {
                    const long clamped = std::max<long>(64l, std::min<long>(v, 8192l));
                    kb = (uint32_t) clamped;
                }
            }
        }
        if (kb == 0) {
            kb = 1024u; // ~1 MiB per UFS I/O saturates flash channel striping while keeping per-thread bounce <= 1 MiB
        }
        kb = std::max<uint32_t>(64u, std::min<uint32_t>(kb, 8192u));
        // Align up to a multiple of 4 KiB so io_chunk_bytes_ is always O_DIRECT page-aligned
        kb = (kb + 3u) & ~3u;
        return std::min<uint32_t>(kb, 8192u);
    }

    static bool resolve_bool_option(int cfg_val, const char * env_name, bool default_val) {
        if (cfg_val == 0) return false;
        if (cfg_val > 0)  return true;
        if (const char * env = std::getenv(env_name); env && *env) {
            std::string s(env);
            std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return (char) std::tolower(c); });
            if (s == "0" || s == "false" || s == "off" || s == "no") {
                return false;
            }
            if (s == "1" || s == "true" || s == "on" || s == "yes") {
                return true;
            }
        }
        return default_val;
    }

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

    static bool is_aligned_ptr(const void * p) {
        return (reinterpret_cast<uintptr_t>(p) & (kDirectAlign - 1u)) == 0;
    }

    uint64_t layer_base_offset(uint32_t fa_idx) const {
        return (uint64_t) fa_idx * (uint64_t) layer_stride_bytes_;
    }

    uint64_t layer_k_offset(uint32_t fa_idx) const {
        return layer_base_offset(fa_idx);
    }

    uint64_t layer_v_offset(uint32_t fa_idx) const {
        return layer_base_offset(fa_idx) + (uint64_t) k_slab_bytes_;
    }

    uint64_t layer_idx_offset(uint32_t fa_idx) const {
        if (interleaved_) {
            return layer_base_offset(fa_idx) + (uint64_t) kv_file_slab_bytes_;
        }
        return layer_base_offset(fa_idx) + (uint64_t) k_slab_bytes_ + (uint64_t) v_slab_bytes_;
    }

    uint64_t block_offset(uint32_t fa_idx, uint64_t blk_idx) const {
        return layer_base_offset(fa_idx) + blk_idx * (uint64_t) block_stride_bytes_;
    }

    void probe_o_direct() {
#if defined(O_DIRECT)
        const int dfd = ::open(cfg_.backing_path.c_str(), O_RDWR | O_DIRECT);
        if (dfd < 0) {
            return;
        }
        // Verify with a real 4 KiB aligned zero pwrite + pread because some virtual FS allow
        // open(O_DIRECT) but reject actual direct I/O with EINVAL.
        aligned_buffer probe;
        try {
            probe.resize_zero(kDirectAlign);
        } catch (...) {
            ::close(dfd);
            return;
        }
        ssize_t wn = -1;
        do {
            wn = ::pwrite(dfd, probe.data(), kDirectAlign, 0);
        } while (wn < 0 && errno == EINTR);
        if (wn != (ssize_t) kDirectAlign) {
            ::close(dfd);
            return;
        }
        ssize_t rn = -1;
        do {
            rn = ::pread(dfd, probe.data(), kDirectAlign, 0);
        } while (rn < 0 && errno == EINTR);
        if (rn == (ssize_t) kDirectAlign) {
            direct_fd_.reset(dfd);
            o_direct_active_ = true;
        } else {
            ::close(dfd);
        }
#endif
    }

    void shutdown_threads() noexcept {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_req_.notify_all();
        if (worker_.joinable()) {
            worker_.join();
        }
        {
            std::lock_guard<std::mutex> plk(pool_mu_);
            stop_pool_ = true;
        }
        pool_cv_.notify_all();
        for (auto & th : pool_threads_) {
            if (th.joinable()) {
                th.join();
            }
        }
        pool_threads_.clear();
    }

    // Track buffered writes so any subsequent O_DIRECT read or write flushes dirty page-cache
    // pages at most once per batch and never observes stale bytes.
    void mark_buffered_dirty(uint32_t fa_idx) const {
        const uint64_t gen = buffered_write_gen_.fetch_add(1, std::memory_order_acq_rel) + 1;
        uint64_t cur = layer_dirty_gen_[fa_idx].load(std::memory_order_relaxed);
        while (cur < gen &&
               !layer_dirty_gen_[fa_idx].compare_exchange_weak(
                   cur, gen, std::memory_order_release, std::memory_order_relaxed)) {
        }
    }

    void ensure_flushed_for_direct(uint32_t fa_idx) const {
        if (!o_direct_active_) {
            return;
        }
        if (layer_dirty_gen_[fa_idx].load(std::memory_order_acquire) <=
            flushed_gen_.load(std::memory_order_acquire)) {
            return;
        }
        std::lock_guard<std::mutex> flk(flush_mu_);
        if (layer_dirty_gen_[fa_idx].load(std::memory_order_acquire) <=
            flushed_gen_.load(std::memory_order_acquire)) {
            return;
        }
        const uint64_t target = buffered_write_gen_.load(std::memory_order_acquire);
#if defined(__linux__) || defined(__ANDROID__) || (defined(_POSIX_SYNCHRONIZED_IO) && _POSIX_SYNCHRONIZED_IO > 0)
        if (::fdatasync(fd_.get()) != 0) {
            throw std::runtime_error(std::string("llama_qwen4_kv_streamer: fdatasync failed: ") + std::strerror(errno));
        }
#else
        if (::fsync(fd_.get()) != 0) {
            throw std::runtime_error(std::string("llama_qwen4_kv_streamer: fsync failed: ") + std::strerror(errno));
        }
#endif
#if defined(POSIX_FADV_DONTNEED) && (!defined(__ANDROID__) || __ANDROID_API__ >= 21)
        // Drop clean pages left behind by small buffered appends so KV stays out of page cache.
        (void) ::posix_fadvise(fd_.get(), 0, 0, POSIX_FADV_DONTNEED);
#endif
        flushed_gen_.store(target, std::memory_order_release);
    }

    static uint64_t pread_all_fd(int fd, void * dst, size_t len, uint64_t off) {
        uint8_t * p = static_cast<uint8_t *>(dst);
        size_t done = 0;
        uint64_t calls = 0;
        while (done < len) {
            const ssize_t n = ::pread(fd, p + done, len - done, (off_t) (off + done));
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
            ++calls;
        }
        return calls;
    }

    static void pwrite_all_fd(int fd, const void * src, size_t len, uint64_t off) {
        const uint8_t * p = static_cast<const uint8_t *>(src);
        size_t done = 0;
        while (done < len) {
            const ssize_t n = ::pwrite(fd, p + done, len - done, (off_t) (off + done));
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

    // Read a 4 KiB-aligned extent (aligned offset, aligned length, aligned dst pointer) using
    // O_DIRECT when active, otherwise buffered fd_.
    uint64_t pread_aligned(void * aligned_dst, size_t aligned_len, uint64_t aligned_off) const {
        const int fd = o_direct_active_ ? direct_fd_.get() : fd_.get();
        return pread_all_fd(fd, aligned_dst, aligned_len, aligned_off);
    }

    // Read an arbitrary [off, off + len) range into dst (supports both aligned zero-copy O_DIRECT
    // and unaligned bounce-buffer O_DIRECT, plus buffered fallback).
    uint64_t read_slab_range(uint8_t * dst, size_t len, uint64_t off, aligned_buffer & bounce) const {
        if (len == 0) {
            return 0;
        }
        if (!o_direct_active_) {
            return pread_all_fd(fd_.get(), dst, len, off);
        }
        // Fast path: fully 4 KiB-aligned offset, length, and destination pointer -> zero-copy O_DIRECT
        if ((off & (kDirectAlign - 1u)) == 0 &&
            (len & (kDirectAlign - 1u)) == 0 &&
            is_aligned_ptr(dst)) {
            return pread_all_fd(direct_fd_.get(), dst, len, off);
        }

        // General O_DIRECT bounce path: round outward to 4 KiB boundaries and copy requested slice
        const uint64_t aligned_start = off & ~(uint64_t) (kDirectAlign - 1u);
        const uint64_t aligned_end   = checked_align_up_u64(off + len, kDirectAlign);
        const size_t   max_chunk     = std::max<size_t>(io_chunk_bytes_, kDirectAlign);
        uint64_t calls = 0;
        uint64_t cur   = aligned_start;
        size_t   copied = 0;

        while (cur < aligned_end) {
            const size_t chunk = (size_t) std::min<uint64_t>(max_chunk, aligned_end - cur);
            bounce.ensure_capacity(chunk);
            calls += pread_all_fd(direct_fd_.get(), bounce.data(), chunk, cur);

            const uint64_t seg_lo = std::max<uint64_t>(cur, off);
            const uint64_t seg_hi = std::min<uint64_t>(cur + chunk, off + len);
            if (seg_hi > seg_lo) {
                const size_t seg_len = (size_t) (seg_hi - seg_lo);
                std::memcpy(dst + copied, bounce.data() + (size_t) (seg_lo - cur), seg_len);
                copied += seg_len;
            }
            cur += chunk;
        }
        return calls;
    }

    // Write an arbitrary [off, off + len) range to a flat slab (K, V, or Idx).
    // Uses O_DIRECT for 4 KiB-aligned extents (zero page-cache pollution), buffered fd_ otherwise.
    void write_slab_range(uint32_t fa_idx, const uint8_t * src, size_t len, uint64_t off, aligned_buffer & bounce) const {
        if (len == 0) {
            return;
        }
        if (o_direct_active_ &&
            (off & (kDirectAlign - 1u)) == 0 &&
            (len & (kDirectAlign - 1u)) == 0) {
            ensure_flushed_for_direct(fa_idx);
            if (is_aligned_ptr(src)) {
                pwrite_all_fd(direct_fd_.get(), src, len, off);
                return;
            }
            const size_t max_chunk = std::max<size_t>(io_chunk_bytes_, kDirectAlign);
            size_t done = 0;
            while (done < len) {
                const size_t chunk = std::min<size_t>(max_chunk, len - done);
                bounce.ensure_capacity(chunk);
                std::memcpy(bounce.data(), src + done, chunk);
                pwrite_all_fd(direct_fd_.get(), bounce.data(), chunk, off + done);
                done += chunk;
            }
            return;
        }

        pwrite_all_fd(fd_.get(), src, len, off);
        if (o_direct_active_) {
            mark_buffered_dirty(fa_idx);
        }
    }

    void write_kv_separate(
            uint32_t        fa_idx,
            uint32_t        pos_start,
            uint32_t        n_new,
            const uint8_t * kp,
            const uint8_t * vp,
            aligned_buffer & bounce) const {
        const uint64_t k_off = layer_k_offset(fa_idx) + (uint64_t) pos_start * cfg_.k_row_bytes;
        const uint64_t v_off = layer_v_offset(fa_idx) + (uint64_t) pos_start * cfg_.v_row_bytes;
        const size_t   k_len = (size_t) n_new * cfg_.k_row_bytes;
        const size_t   v_len = (size_t) n_new * cfg_.v_row_bytes;
        write_slab_range(fa_idx, kp, k_len, k_off, bounce);
        write_slab_range(fa_idx, vp, v_len, v_off, bounce);
    }

    void write_kv_interleaved(
            uint32_t        fa_idx,
            uint32_t        pos_start,
            uint32_t        n_new,
            const uint8_t * kp,
            const uint8_t * vp,
            aligned_buffer & bounce) const {
        const uint64_t B = block_tokens_;
        const size_t k_row = cfg_.k_row_bytes;
        const size_t v_row = cfg_.v_row_bytes;
        const size_t raw_blk_bytes = block_k_bytes_ + block_v_bytes_;
        const size_t pad_bytes = block_stride_bytes_ - raw_blk_bytes;

        uint64_t cur_pos = pos_start;
        const uint64_t end_pos = (uint64_t) pos_start + n_new;
        size_t src_tok = 0;

        // 1. Optional unaligned leading partial block
        if (cur_pos % B != 0 || end_pos - cur_pos < B) {
            const uint64_t blk = cur_pos / B;
            const uint64_t sub = cur_pos % B;
            const uint64_t cnt = std::min<uint64_t>(B - sub, end_pos - cur_pos);
            const uint64_t boff = block_offset(fa_idx, blk);

            pwrite_all_fd(fd_.get(), kp + src_tok * k_row, (size_t) (cnt * k_row), boff + sub * k_row);
            if (o_direct_active_) {
                mark_buffered_dirty(fa_idx);
            }
            pwrite_all_fd(fd_.get(), vp + src_tok * v_row, (size_t) (cnt * v_row), boff + block_k_bytes_ + sub * v_row);
            if (o_direct_active_) {
                mark_buffered_dirty(fa_idx);
            }
            cur_pos += cnt;
            src_tok += (size_t) cnt;
        }

        // 2. Contiguous full blocks: pack into 4 KiB-aligned chunks -> single sequential write (O_DIRECT when active!)
        const uint64_t full_blocks = (end_pos - cur_pos) / B;
        if (full_blocks > 0) {
            if (o_direct_active_) {
                ensure_flushed_for_direct(fa_idx);
            }
            const uint64_t max_chunk_blks = std::max<uint64_t>(1u, (uint64_t) io_chunk_bytes_ / block_stride_bytes_);
            const int wfd = o_direct_active_ ? direct_fd_.get() : fd_.get();

            uint64_t b_done = 0;
            while (b_done < full_blocks) {
                const uint64_t nb = std::min<uint64_t>(max_chunk_blks, full_blocks - b_done);
                const size_t chunk_bytes = (size_t) (nb * block_stride_bytes_);
                bounce.ensure_capacity(chunk_bytes);
                uint8_t * dst = bounce.data();

                for (uint64_t j = 0; j < nb; ++j) {
                    const size_t tok_base = src_tok + (size_t) ((b_done + j) * B);
                    uint8_t * bd = dst + (size_t) (j * block_stride_bytes_);
                    std::memcpy(bd, kp + tok_base * k_row, block_k_bytes_);
                    std::memcpy(bd + block_k_bytes_, vp + tok_base * v_row, block_v_bytes_);
                    if (pad_bytes > 0) {
                        std::memset(bd + raw_blk_bytes, 0, pad_bytes);
                    }
                }

                const uint64_t blk_start = (cur_pos / B) + b_done;
                pwrite_all_fd(wfd, dst, chunk_bytes, block_offset(fa_idx, blk_start));
                b_done += nb;
            }
            cur_pos += full_blocks * B;
            src_tok += (size_t) (full_blocks * B);
        }

        // 3. Optional trailing partial block
        if (cur_pos < end_pos) {
            const uint64_t blk = cur_pos / B;
            const uint64_t cnt = end_pos - cur_pos;
            const uint64_t boff = block_offset(fa_idx, blk);

            pwrite_all_fd(fd_.get(), kp + src_tok * k_row, (size_t) (cnt * k_row), boff);
            if (o_direct_active_) {
                mark_buffered_dirty(fa_idx);
            }
            pwrite_all_fd(fd_.get(), vp + src_tok * v_row, (size_t) (cnt * v_row), boff + block_k_bytes_);
            if (o_direct_active_) {
                mark_buffered_dirty(fa_idx);
            }
        }
    }

    // Read contiguous interleaved blocks [b0, b1) covering up to `max_tokens` into dense slot.{k,v}_buf
    uint64_t read_interleaved_dense_blocks(
            uint32_t        fa_idx,
            uint64_t        b0,
            uint64_t        b1,
            uint32_t        n_tokens,
            staging_slot &  slot,
            aligned_buffer & bounce) const {
        const uint64_t B = block_tokens_;
        const size_t k_row = cfg_.k_row_bytes;
        const size_t v_row = cfg_.v_row_bytes;
        const uint64_t nb = b1 - b0;
        const size_t bytes = (size_t) (nb * block_stride_bytes_);

        bounce.ensure_capacity(bytes);
        const uint64_t calls = pread_aligned(bounce.data(), bytes, block_offset(fa_idx, b0));

        const uint8_t * src = bounce.data();
        for (uint64_t j = 0; j < nb; ++j) {
            const uint64_t tok0 = (b0 + j) * B;
            if (tok0 >= n_tokens) {
                break;
            }
            const uint64_t cnt = std::min<uint64_t>(B, (uint64_t) n_tokens - tok0);
            const uint8_t * bs = src + (size_t) (j * block_stride_bytes_);
            std::memcpy(slot.k_buf.data() + (size_t) (tok0 * k_row), bs, (size_t) (cnt * k_row));
            std::memcpy(slot.v_buf.data() + (size_t) (tok0 * v_row), bs + block_k_bytes_, (size_t) (cnt * v_row));
        }
        return calls;
    }

    // Read an arbitrary token run [pos, pos + len) from interleaved blocks into slot.{k,v}_buf at dst_tok.
    // When aligned to block_tokens_ (the 99.9% QSA case), reads all contiguous blocks in 1 aligned pread!
    uint64_t read_interleaved_token_run(
            uint32_t        fa_idx,
            uint64_t        pos,
            uint64_t        len,
            uint64_t        dst_tok,
            staging_slot &  slot,
            aligned_buffer & bounce) const {
        if (len == 0) {
            return 0;
        }
        const uint64_t B = block_tokens_;
        const size_t k_row = cfg_.k_row_bytes;
        const size_t v_row = cfg_.v_row_bytes;
        const uint64_t b_first = pos / B;
        const uint64_t b_last  = (pos + len - 1u) / B;
        const uint64_t max_chunk_blks = std::max<uint64_t>(
            1u, std::max<uint64_t>(io_chunk_bytes_, block_stride_bytes_) / block_stride_bytes_);

        uint64_t calls = 0;
        uint64_t b_cur = b_first;
        uint64_t out_tok = dst_tok;

        while (b_cur <= b_last) {
            const uint64_t nb = std::min<uint64_t>(max_chunk_blks, (b_last - b_cur) + 1u);
            const size_t bytes = (size_t) (nb * block_stride_bytes_);
            bounce.ensure_capacity(bytes);
            calls += pread_aligned(bounce.data(), bytes, block_offset(fa_idx, b_cur));

            const uint8_t * src = bounce.data();
            for (uint64_t j = 0; j < nb; ++j) {
                const uint64_t b = b_cur + j;
                const uint64_t blk_tok0 = b * B;
                const uint64_t blk_tok1 = blk_tok0 + B;
                const uint64_t seg_lo = std::max<uint64_t>(pos, blk_tok0);
                const uint64_t seg_hi = std::min<uint64_t>(pos + len, blk_tok1);
                if (seg_hi > seg_lo) {
                    const uint64_t sub = seg_lo - blk_tok0;
                    const uint64_t cnt = seg_hi - seg_lo;
                    const uint8_t * bs = src + (size_t) (j * block_stride_bytes_);
                    std::memcpy(slot.k_buf.data() + (size_t) (out_tok * k_row),
                                bs + (size_t) (sub * k_row), (size_t) (cnt * k_row));
                    std::memcpy(slot.v_buf.data() + (size_t) (out_tok * v_row),
                                bs + block_k_bytes_ + (size_t) (sub * v_row), (size_t) (cnt * v_row));
                    out_tok += cnt;
                }
            }
            b_cur += nb;
        }
        return calls;
    }

    // Lightweight zero-allocation work-stealing parallel dispatcher.
    // The calling thread participates immediately alongside pool_threads_ so single-task
    // or low-latency batches never stall on thread wakeup and nested/concurrent batches
    // cannot deadlock.
    void run_parallel(
            size_t           total_tasks,
            aligned_buffer & caller_bounce,
            void *           ctx,
            void (*fn)(void *, size_t, aligned_buffer &)) const {
        if (total_tasks == 0) {
            return;
        }
        if (total_tasks == 1 || pool_threads_.empty()) {
            for (size_t i = 0; i < total_tasks; ++i) {
                fn(ctx, i, caller_bounce);
            }
            return;
        }

        io_batch batch{};
        batch.total = total_tasks;
        batch.ctx   = ctx;
        batch.fn    = fn;

        {
            std::lock_guard<std::mutex> plk(pool_mu_);
            pool_batches_.push_back(&batch);
        }
        pool_cv_.notify_all();

        // Caller steals work directly alongside helper pool threads
        size_t caller_done = 0;
        while (true) {
            const size_t i = batch.next_idx.fetch_add(1, std::memory_order_relaxed);
            if (i >= total_tasks) {
                break;
            }
            if (!batch.has_err.load(std::memory_order_relaxed)) {
                try {
                    fn(ctx, i, caller_bounce);
                } catch (...) {
                    std::lock_guard<std::mutex> elk(pool_mu_);
                    if (!batch.first_err) {
                        batch.first_err = std::current_exception();
                    }
                    batch.has_err.store(true, std::memory_order_relaxed);
                }
            }
            ++caller_done;
        }

        std::exception_ptr err;
        {
            std::unique_lock<std::mutex> plk(pool_mu_);
            batch.completed += caller_done;
            auto it = std::find(pool_batches_.begin(), pool_batches_.end(), &batch);
            if (it != pool_batches_.end()) {
                pool_batches_.erase(it);
            }
            pool_done_cv_.wait(plk, [&] {
                return batch.completed == batch.total && batch.active_workers == 0;
            });
            err = batch.first_err;
        }

        if (err) {
            std::rethrow_exception(err);
        }
    }

    void pool_worker_loop() {
        aligned_buffer bounce;
        while (true) {
            io_batch * b = nullptr;
            {
                std::unique_lock<std::mutex> plk(pool_mu_);
                pool_cv_.wait(plk, [&] {
                    if (stop_pool_) return true;
                    for (auto * cand : pool_batches_) {
                        if (cand->next_idx.load(std::memory_order_relaxed) < cand->total) {
                            return true;
                        }
                    }
                    return false;
                });
                if (stop_pool_) {
                    return;
                }
                for (auto * cand : pool_batches_) {
                    if (cand->next_idx.load(std::memory_order_relaxed) < cand->total) {
                        b = cand;
                        b->active_workers++;
                        break;
                    }
                }
            }

            if (b == nullptr) {
                continue;
            }

            size_t local_done = 0;
            while (true) {
                const size_t i = b->next_idx.fetch_add(1, std::memory_order_relaxed);
                if (i >= b->total) {
                    break;
                }
                if (!b->has_err.load(std::memory_order_relaxed)) {
                    try {
                        b->fn(b->ctx, i, bounce);
                    } catch (...) {
                        std::lock_guard<std::mutex> elk(pool_mu_);
                        if (!b->first_err) {
                            b->first_err = std::current_exception();
                        }
                        b->has_err.store(true, std::memory_order_relaxed);
                    }
                }
                ++local_done;
            }

            {
                std::lock_guard<std::mutex> plk(pool_mu_);
                b->completed += local_done;
                b->active_workers--;
                if (b->completed == b->total && b->active_workers == 0) {
                    pool_done_cv_.notify_all();
                }
            }
        }
    }

    void execute_dense_prefetch(const prefetch_req & req, staging_slot & slot, aligned_buffer & worker_bounce) const {
        if (req.n_tokens == 0) {
            return;
        }
        if (o_direct_active_) {
            ensure_flushed_for_direct(req.fa_idx);
        }

        const size_t idx_len = idx_slab_bytes_ > 0 ? (size_t) req.n_tokens * cfg_.idx_row_bytes : 0;

        if (interleaved_) {
            const uint64_t B = block_tokens_;
            const uint64_t n_blks = ((uint64_t) req.n_tokens + B - 1u) / B;
            const uint64_t max_blks_per_task = std::max<uint64_t>(1u, (uint64_t) io_chunk_bytes_ / block_stride_bytes_);
            uint64_t n_tasks = (n_blks + max_blks_per_task - 1u) / max_blks_per_task;
            // Ensure enough tasks to keep all I/O threads saturated even on smaller contexts
            if (io_threads_ > 1) {
                n_tasks = std::max<uint64_t>(n_tasks, std::min<uint64_t>(n_blks, io_threads_));
            }
            n_tasks = std::max<uint64_t>(1u, std::min<uint64_t>(n_tasks, n_blks));

            struct dense_interleaved_ctx {
                const llama_qwen4_kv_streamer * self;
                uint32_t                        fa_idx;
                uint32_t                        n_tokens;
                uint64_t                        n_blks;
                uint64_t                        n_tasks;
                staging_slot *                  slot;
            };
            dense_interleaved_ctx ctx{ this, req.fa_idx, req.n_tokens, n_blks, n_tasks, &slot };
            run_parallel((size_t) n_tasks, worker_bounce, &ctx,
                [](void * raw, size_t idx, aligned_buffer & bounce) {
                    auto * c = static_cast<dense_interleaved_ctx *>(raw);
                    const uint64_t b0 = ((uint64_t) idx * c->n_blks) / c->n_tasks;
                    const uint64_t b1 = (((uint64_t) idx + 1u) * c->n_blks) / c->n_tasks;
                    if (b1 > b0) {
                        c->self->read_interleaved_dense_blocks(c->fa_idx, b0, b1, c->n_tokens, *c->slot, bounce);
                    }
                });

            if (idx_len > 0) {
                read_slab_range(slot.idx_buf.data(), idx_len, layer_idx_offset(req.fa_idx), worker_bounce);
            }
            return;
        }

        // Separate K/V/Idx slabs: split into 4 KiB-aligned zero-copy stripes for parallel O_DIRECT pread
        struct stripe_task {
            uint8_t * dst;
            size_t    len;
            uint64_t  off;
        };
        std::vector<stripe_task> stripes;

        const size_t k_len = (size_t) req.n_tokens * cfg_.k_row_bytes;
        const size_t v_len = (size_t) req.n_tokens * cfg_.v_row_bytes;
        const size_t total_bytes = k_len + v_len + idx_len;

        size_t stripe_bytes = (io_chunk_bytes_ + kDirectAlign - 1u) & ~(kDirectAlign - 1u);
        if (io_threads_ > 1 && total_bytes > kDirectAlign * io_threads_) {
            const size_t balanced = (((total_bytes / io_threads_) + kDirectAlign - 1u) & ~(kDirectAlign - 1u));
            stripe_bytes = std::min<size_t>(stripe_bytes, std::max<size_t>(kDirectAlign, balanced));
        }

        auto append_stripes = [&](uint8_t * base_dst, size_t total_len, uint64_t base_off) {
            size_t pos = 0;
            while (pos < total_len) {
                const size_t chunk = std::min<size_t>(stripe_bytes, total_len - pos);
                stripes.push_back({ base_dst + pos, chunk, base_off + pos });
                pos += chunk;
            }
        };
        if (k_len > 0)   append_stripes(slot.k_buf.data(), k_len, layer_k_offset(req.fa_idx));
        if (v_len > 0)   append_stripes(slot.v_buf.data(), v_len, layer_v_offset(req.fa_idx));
        if (idx_len > 0) append_stripes(slot.idx_buf.data(), idx_len, layer_idx_offset(req.fa_idx));

        struct dense_separate_ctx {
            const llama_qwen4_kv_streamer *  self;
            const std::vector<stripe_task> * stripes;
        };
        dense_separate_ctx ctx{ this, &stripes };
        run_parallel(stripes.size(), worker_bounce, &ctx,
            [](void * raw, size_t idx, aligned_buffer & bounce) {
                auto * c = static_cast<dense_separate_ctx *>(raw);
                const auto & s = (*c->stripes)[idx];
                c->self->read_slab_range(s.dst, s.len, s.off, bounce);
            });
    }

    void worker_loop() {
        aligned_buffer worker_bounce;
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
                execute_dense_prefetch(req, slot, worker_bounce);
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
        out_k   = (size_t) checked_align_up_u64(k_raw, kDirectAlign);
        out_v   = (size_t) checked_align_up_u64(v_raw, kDirectAlign);
        out_idx = idx_raw > 0 ? (size_t) checked_align_up_u64(idx_raw, kDirectAlign) : 0;
    }

    config    cfg_;
    scoped_fd fd_;
    scoped_fd direct_fd_;
    bool      o_direct_active_        = false;
    bool      interleaved_            = true;
    uint32_t  io_threads_             = 6;
    uint32_t  block_tokens_           = 64;
    size_t    io_chunk_bytes_         = 1024u * 1024u;

    size_t    k_slab_bytes_           = 0;
    size_t    v_slab_bytes_           = 0;
    size_t    idx_slab_bytes_         = 0;
    size_t    block_k_bytes_          = 0;
    size_t    block_v_bytes_          = 0;
    size_t    block_stride_bytes_     = 0;
    uint64_t  n_blocks_max_           = 0;
    size_t    kv_file_slab_bytes_     = 0;
    size_t    layer_stride_bytes_     = 0;
    uint64_t  total_file_bytes_       = 0;

    std::atomic<uint32_t> staging_cap_tokens_{ 0 };
    size_t    staging_k_slab_bytes_   = 0;
    size_t    staging_v_slab_bytes_   = 0;
    size_t    staging_idx_slab_bytes_ = 0;

    mutable std::atomic<uint64_t>                buffered_write_gen_{ 0 };
    mutable std::atomic<uint64_t>                flushed_gen_{ 0 };
    mutable std::unique_ptr<std::atomic<uint64_t>[]> layer_dirty_gen_;
    mutable std::mutex                           flush_mu_;

    std::vector<staging_slot> slots_;
    mutable std::mutex        mu_;
    std::condition_variable   cv_req_;
    std::condition_variable   cv_done_;
    std::vector<prefetch_req> queue_;
    bool                      stop_ = false;
    std::thread               worker_;

    mutable std::mutex              pool_mu_;
    mutable std::condition_variable pool_cv_;
    mutable std::condition_variable pool_done_cv_;
    mutable std::deque<io_batch *>  pool_batches_;
    bool                            stop_pool_ = false;
    std::vector<std::thread>        pool_threads_;

    stats stats_;
};
