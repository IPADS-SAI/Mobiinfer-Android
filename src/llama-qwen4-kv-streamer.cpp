#include "llama-qwen4-kv-streamer.h"

#include "llama-kv-config.h"
#include "llama-thread-affinity.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <limits>
#include <list>
#include <mutex>
#include <new>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#endif

#if defined(_WIN32)

struct llama_qwen4_kv_streamer::impl {
    config cfg_;
};

llama_qwen4_kv_streamer::llama_qwen4_kv_streamer(const config & cfg) {
    (void) cfg;
    throw std::runtime_error("llama_qwen4_kv_streamer is not supported on Windows");
}

llama_qwen4_kv_streamer::~llama_qwen4_kv_streamer() = default;

size_t              llama_qwen4_kv_streamer::staging_ram_bytes()       const { return 0; }
size_t              llama_qwen4_kv_streamer::staging_growth_peak_bytes(uint32_t) const { return 0; }
size_t              llama_qwen4_kv_streamer::full_resident_ram_bytes() const { return 0; }
size_t              llama_qwen4_kv_streamer::saved_ram_bytes()         const { return 0; }
const std::string & llama_qwen4_kv_streamer::backing_path()            const { static const std::string empty; return empty; }
uint32_t            llama_qwen4_kv_streamer::n_fa_layers()             const { return 0; }
uint32_t            llama_qwen4_kv_streamer::n_ctx_max()               const { return 0; }
bool                llama_qwen4_kv_streamer::o_direct_active()         const { return false; }
bool                llama_qwen4_kv_streamer::interleaved_kv()          const { return false; }
uint32_t            llama_qwen4_kv_streamer::io_threads()              const { return 0; }
uint32_t            llama_qwen4_kv_streamer::block_tokens()            const { return 0; }
size_t              llama_qwen4_kv_streamer::block_stride_bytes()      const { return 0; }
uint32_t            llama_qwen4_kv_streamer::k_row_bytes()             const { return 0; }
uint32_t            llama_qwen4_kv_streamer::v_row_bytes()             const { return 0; }
size_t              llama_qwen4_kv_streamer::qsa_cache_bytes()         const { return 0; }
size_t              llama_qwen4_kv_streamer::qsa_cache_capacity_bytes() const { return 0; }
uint32_t            llama_qwen4_kv_streamer::staging_capacity_tokens() const { return 0; }

void llama_qwen4_kv_streamer::set_qsa_cache_bytes(size_t) {}
void llama_qwen4_kv_streamer::clear_qsa_cache() {}
void llama_qwen4_kv_streamer::invalidate_tokens(uint32_t, uint32_t, uint32_t) {}
void llama_qwen4_kv_streamer::invalidate_tokens_all_layers(uint32_t, uint32_t) {}
void llama_qwen4_kv_streamer::invalidate_layer(uint32_t) {}

void llama_qwen4_kv_streamer::ensure_staging_capacity(uint32_t) {}
void llama_qwen4_kv_streamer::write_tokens(uint32_t, uint32_t, uint32_t, const void *, const void *, const void *) {}
void llama_qwen4_kv_streamer::prefetch_layer_async(uint32_t, uint32_t) {}

llama_qwen4_kv_streamer::layer_view llama_qwen4_kv_streamer::acquire_layer(uint32_t, uint32_t) {
    return layer_view{};
}

llama_qwen4_kv_streamer::layer_view llama_qwen4_kv_streamer::gather_qsa_blocks(
        uint32_t, const uint32_t *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, bool) {
    return layer_view{};
}

uint32_t llama_qwen4_kv_streamer::gather_qsa_blocks_direct(
        uint32_t, const uint32_t *, uint32_t, uint32_t, uint32_t, uint32_t,
        void *, size_t, void *, size_t, uint32_t, bool) {
    return 0;
}

void llama_qwen4_kv_streamer::flush_dirty_tail_blocks() {}
llama_qwen4_kv_streamer::stats llama_qwen4_kv_streamer::get_stats() const { return stats{}; }
void llama_qwen4_kv_streamer::reset_stats() {}
void llama_qwen4_kv_streamer::invalidate_slots() {}
void llama_qwen4_kv_streamer::reset_backing_storage() {}

#else // POSIX (Linux / Android / macOS)

struct llama_qwen4_kv_streamer::impl {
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

        void shrink_to(size_t new_len) {
            if (new_len == 0) {
                free_mem();
                return;
            }
            const size_t alloc_bytes = (new_len + kDirectAlign - 1u) & ~(kDirectAlign - 1u);
            if (alloc_bytes < new_len) {
                throw std::bad_alloc();
            }
            if (alloc_bytes >= cap) {
                resize_zero(new_len);
                return;
            }
            void * p = nullptr;
            if (::posix_memalign(&p, kDirectAlign, alloc_bytes) != 0 || p == nullptr) {
                // Keep existing buffer on allocation failure rather than losing validity
                if (ptr != nullptr) {
                    std::memset(ptr, 0, new_len);
                }
                len = new_len;
                return;
            }
            std::memset(p, 0, alloc_bytes);
            std::free(ptr);
            ptr = static_cast<uint8_t *>(p);
            len = new_len;
            cap = alloc_bytes;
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

    struct qsa_cache_entry {
        uint64_t                   key = 0; // (uint64_t(fa_idx) << 32) | block_idx
        std::shared_ptr<uint8_t[]> buf;     // contiguous [K block (cache_block_k_bytes_), V block (cache_block_v_bytes_)]
    };

    struct block_slice {
        uint64_t blk     = 0;
        uint64_t sub     = 0; // [0, block_tokens_)
        uint64_t cnt     = 0; // [1, block_tokens_ - sub]
        uint64_t dst_tok = 0; // destination token index in slot.{k,v}_buf
    };

    struct blk_group {
        uint64_t blk         = 0;
        size_t   slice_begin = 0;
        size_t   slice_end   = 0;
    };

    struct miss_run {
        uint64_t blk_start  = 0;
        size_t   miss_begin = 0;
        size_t   nb         = 0;
    };

    // Per-layer aligned active partial-block dirty write-back cache (1 block = ~12–68 KiB/layer).
    // Absorbs decode partial appends in RAM (dirty = true) with zero synchronous pwrite per token,
    // flushing only on block advance, block completion (coalesced with Step-2 full blocks when
    // contiguous), or explicit flush_dirty_tail_blocks(), while serving immediate reads straight
    // from RAM with zero disk readback and zero fdatasync().
    struct tail_block_cache {
        mutable std::mutex mu;
        uint64_t           blk_idx        = UINT64_MAX;
        bool               dirty          = false;
        uint64_t           high_water_blk = 0;
        aligned_buffer     buf;
    };

    explicit impl(const config & cfg) : cfg_(cfg) {
        if (cfg_.n_fa_layers == 0 || cfg_.n_ctx_max == 0 || cfg_.n_slots < 2 ||
            cfg_.k_row_bytes == 0 || cfg_.v_row_bytes == 0) {
            throw std::invalid_argument("llama_qwen4_kv_streamer: invalid config");
        }
        if (cfg_.backing_path.empty()) {
            throw std::invalid_argument("llama_qwen4_kv_streamer: backing_path is empty");
        }

        // Resolve parallel I/O, O_DIRECT, block interleaving, stripe size, and QSA hot-block LRU cache settings
        const llama_kv_runtime_config kv_cfg = llama_kv_runtime_config::from_env();
        io_threads_ = kv_cfg.resolve_io_threads(cfg_.n_io_threads);
        interleaved_ = llama_kv_runtime_config::resolve_tribool_option(cfg_.interleave_kv, kv_cfg.interleave_kv, true);
        block_tokens_ = cfg_.block_tokens > 0 ? cfg_.block_tokens : 64u;
        io_chunk_bytes_ = (size_t) kv_cfg.resolve_chunk_kb(cfg_.io_chunk_kb) * 1024u;
        const bool want_direct = llama_kv_runtime_config::resolve_tribool_option(cfg_.o_direct, kv_cfg.o_direct, true);

        const uint64_t cblk_k_u64 = checked_mul_u64(block_tokens_, cfg_.k_row_bytes, "cache_block_k_bytes");
        const uint64_t cblk_v_u64 = checked_mul_u64(block_tokens_, cfg_.v_row_bytes, "cache_block_v_bytes");
        const uint64_t cblk_u64   = checked_add_u64(cblk_k_u64, cblk_v_u64, "cache_block_bytes");
        if (cblk_u64 > std::numeric_limits<size_t>::max()) {
            throw std::overflow_error("llama_qwen4_kv_streamer: cache block exceeds size_t");
        }
        cache_block_k_bytes_  = (size_t) cblk_k_u64;
        cache_block_v_bytes_  = (size_t) cblk_v_u64;
        cache_block_bytes_    = (size_t) cblk_u64;
        qsa_cache_cap_bytes_  = (cfg_.qsa_block_cache_bytes != kQsaCacheBytesAuto)
            ? cfg_.qsa_block_cache_bytes
            : (kv_cfg.qsa_cache_mb_set ? kv_cfg.qsa_cache_bytes : 0u);
        qsa_cache_max_blocks_ = (cache_block_bytes_ > 0) ? (qsa_cache_cap_bytes_ / cache_block_bytes_) : 0;
        layer_cache_gen_.assign(cfg_.n_fa_layers, 0);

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
        init_staging_cap_tokens_ = init_cap;
        staging_cap_tokens_.store(init_cap, std::memory_order_release);
        compute_staging_slabs(init_cap, staging_k_slab_bytes_, staging_v_slab_bytes_, staging_idx_slab_bytes_);

        fd_.reset(::open(cfg_.backing_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644));
        if (!fd_.valid()) {
            throw std::runtime_error(std::string("llama_qwen4_kv_streamer: open failed: ") + std::strerror(errno));
        }

        auto cleanup_path_on_throw = [this]() noexcept {
            direct_fd_.reset();
            fd_.reset();
            if (!unlinked_ && (cfg_.unlink_on_open || cfg_.unlink_on_close) && !cfg_.backing_path.empty()) {
                ::unlink(cfg_.backing_path.c_str());
                unlinked_ = true;
            }
        };

        try {
            if (::ftruncate(fd_.get(), (off_t) total_file_bytes_) != 0) {
                throw std::runtime_error(std::string("llama_qwen4_kv_streamer: ftruncate failed: ") + std::strerror(errno));
            }

            // Probe O_DIRECT safely; silently fall back to buffered I/O on tmpfs / unsupported FS
            if (want_direct) {
                probe_o_direct();
            }

            // On POSIX, unlinking right after fd_ + direct_fd_ are opened guarantees the kernel
            // automatically reclaims all flash blocks on close or even SIGKILL/LMKD termination.
            if (cfg_.unlink_on_open && !cfg_.backing_path.empty()) {
                if (::unlink(cfg_.backing_path.c_str()) == 0 || errno == ENOENT) {
                    unlinked_ = true;
                }
            }

            // Per-layer dirty generation tracking for buffered-write -> O_DIRECT-read coherence
            layer_dirty_gen_.reset(new std::atomic<uint64_t>[cfg_.n_fa_layers]);
            for (uint32_t i = 0; i < cfg_.n_fa_layers; ++i) {
                layer_dirty_gen_[i].store(0, std::memory_order_relaxed);
            }
            tail_blocks_.resize(cfg_.n_fa_layers);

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
            const uint32_t n_helpers = io_threads_ > 1 ? io_threads_ - 1 : 0;
            pool_threads_.reserve(n_helpers);
            for (uint32_t i = 0; i < n_helpers; ++i) {
                pool_threads_.emplace_back([this, i] { pool_worker_loop(i); });
            }
            worker_ = std::thread([this] { worker_loop(); });
        } catch (...) {
            shutdown_threads();
            cleanup_path_on_throw();
            throw;
        }
    }

    ~impl() {
        shutdown_threads();
        direct_fd_.reset();
        fd_.reset();
        if (!unlinked_ && (cfg_.unlink_on_close || cfg_.unlink_on_open) && !cfg_.backing_path.empty()) {
            ::unlink(cfg_.backing_path.c_str());
            unlinked_ = true;
        }
    }

    size_t staging_ram_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        // Failed shrink_to() keeps the old allocation. A failed growth can
        // also leave only some of the slots resized.
        size_t bytes = 0;
        for (const auto & s : slots_) {
            bytes += s.k_buf.cap + s.v_buf.cap + s.idx_buf.cap;
        }
        return bytes;
    }

    size_t staging_growth_peak_bytes(uint32_t required_tokens) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (required_tokens <= staging_cap_tokens_.load(std::memory_order_acquire)) {
            return 0;
        }
        size_t new_k = 0, new_v = 0, new_idx = 0;
        compute_staging_slabs(required_tokens, new_k, new_v, new_idx);
        // Mirror ensure_staging_capacity(). Each resize_zero() allocates
        // the new buffer before releasing its predecessor.
        size_t growth = 0, peak = 0;
        const auto account = [&](size_t old_cap, size_t new_size) {
            if (new_size > old_cap) {
                peak = std::max(peak, growth + new_size);
                growth += new_size - old_cap;
            }
        };
        for (const auto & s : slots_) {
            account(s.k_buf.cap, new_k);
            account(s.v_buf.cap, new_v);
            account(s.idx_buf.cap, new_idx);
        }
        return peak;
    }

    size_t full_resident_ram_bytes() const {
        return (size_t) cfg_.n_fa_layers * (k_slab_bytes_ + v_slab_bytes_ + idx_slab_bytes_);
    }

    size_t saved_ram_bytes() const {
        const size_t st = staging_ram_bytes() + qsa_cache_bytes();
        return full_resident_ram_bytes() > st
            ? full_resident_ram_bytes() - st
            : 0;
    }

    size_t qsa_cache_bytes() const {
        std::lock_guard<std::mutex> clk(cache_mu_);
        return qsa_cache_bytes_;
    }

    size_t qsa_cache_capacity_bytes() const {
        std::lock_guard<std::mutex> clk(cache_mu_);
        return qsa_cache_cap_bytes_;
    }

    void set_qsa_cache_bytes(size_t max_bytes) {
        uint64_t evicted = 0;
        {
            std::lock_guard<std::mutex> clk(cache_mu_);
            qsa_cache_cap_bytes_  = max_bytes;
            qsa_cache_max_blocks_ = (cache_block_bytes_ > 0) ? (max_bytes / cache_block_bytes_) : 0;
            if (qsa_cache_max_blocks_ == 0) {
                evicted = (uint64_t) lru_list_.size();
                clear_qsa_cache_locked();
            } else {
                while (lru_list_.size() > qsa_cache_max_blocks_) {
                    lru_map_.erase(lru_list_.back().key);
                    lru_list_.pop_back();
                    qsa_cache_bytes_ -= cache_block_bytes_;
                    ++evicted;
                }
            }
        }
        if (evicted > 0) {
            std::lock_guard<std::mutex> lk(mu_);
            stats_.qsa_cache_evictions += evicted;
        }
    }

    void clear_qsa_cache() {
        std::lock_guard<std::mutex> clk(cache_mu_);
        clear_qsa_cache_locked();
    }

    void invalidate_tail_range_for_layer(uint32_t fa_idx, uint64_t pos_start, uint64_t end_pos) {
        if (!interleaved_ || fa_idx >= tail_blocks_.size()) {
            return;
        }
        const uint64_t B       = block_tokens_;
        const uint64_t b_first = pos_start / B;
        const uint64_t b_last  = (end_pos - 1u) / B;
        auto & tb = tail_blocks_[fa_idx];
        std::lock_guard<std::mutex> tlk(tb.mu);
        if (tb.blk_idx == UINT64_MAX || tb.blk_idx < b_first || tb.blk_idx > b_last) {
            return;
        }
        if (!tb.dirty) {
            // Clean cached tail block is already backed on disk -> safe to drop from RAM cache.
            tb.blk_idx = UINT64_MAX;
        }
        // When tb.dirty == true, tb.buf is the sole authoritative copy of unflushed tokens in this
        // block. Callers like seq_rm_cells / seq_keep pass a coarse [rm_min_cell, rm_max_cell]
        // bounding box that may enclose live cells of another sequence or non-monotonic hole-reused
        // cells of the same sequence, so we must NOT drop dirty tb unflushed or memset slices to 0
        // (dead cells are masked by attention and overwritten on reuse; reset_backing_storage()
        // still clears tb unconditionally).
    }

    void invalidate_tokens(uint32_t fa_idx, uint32_t pos_start, uint32_t n_tokens) {
        if (fa_idx >= cfg_.n_fa_layers || n_tokens == 0 || pos_start >= cfg_.n_ctx_max) {
            return;
        }
        const uint64_t end_pos = std::min<uint64_t>((uint64_t) pos_start + n_tokens, (uint64_t) cfg_.n_ctx_max);
        if (end_pos <= pos_start) {
            return;
        }
        const uint64_t b_first = (uint64_t) pos_start / block_tokens_;
        const uint64_t b_last  = (end_pos - 1u) / block_tokens_;
        invalidate_tail_range_for_layer(fa_idx, (uint64_t) pos_start, end_pos);
        std::lock_guard<std::mutex> clk(cache_mu_);
        invalidate_block_range_locked(fa_idx, b_first, b_last);
    }

    void invalidate_tokens_all_layers(uint32_t pos_start, uint32_t n_tokens) {
        if (n_tokens == 0 || pos_start >= cfg_.n_ctx_max) {
            return;
        }
        const uint64_t end_pos = std::min<uint64_t>((uint64_t) pos_start + n_tokens, (uint64_t) cfg_.n_ctx_max);
        if (end_pos <= pos_start) {
            return;
        }
        const uint64_t b_first = (uint64_t) pos_start / block_tokens_;
        const uint64_t b_last  = (end_pos - 1u) / block_tokens_;
        for (uint32_t fa = 0; fa < cfg_.n_fa_layers; ++fa) {
            invalidate_tail_range_for_layer(fa, (uint64_t) pos_start, end_pos);
        }
        std::lock_guard<std::mutex> clk(cache_mu_);
        for (uint32_t fa = 0; fa < cfg_.n_fa_layers; ++fa) {
            invalidate_block_range_locked(fa, b_first, b_last);
        }
    }

    void invalidate_layer(uint32_t fa_idx) {
        if (fa_idx >= cfg_.n_fa_layers) {
            return;
        }
        if (interleaved_ && fa_idx < tail_blocks_.size()) {
            auto & tb = tail_blocks_[fa_idx];
            std::lock_guard<std::mutex> tlk(tb.mu);
            flush_tail_block_locked(fa_idx, tb);
            tb.blk_idx = UINT64_MAX;
        }
        std::lock_guard<std::mutex> clk(cache_mu_);
        layer_cache_gen_[fa_idx]++;
        for (auto it = lru_list_.begin(); it != lru_list_.end(); ) {
            if ((uint32_t) (it->key >> 32) == fa_idx) {
                lru_map_.erase(it->key);
                it = lru_list_.erase(it);
                qsa_cache_bytes_ -= cache_block_bytes_;
            } else {
                ++it;
            }
        }
    }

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

    void write_tokens(
            uint32_t     fa_idx,
            uint32_t     pos_start,
            uint32_t     n_new,
            const void * k_src,
            const void * v_src,
            const void * idx_src) {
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

        // write_tokens writes straight to the backing file via slot.bounce (<= 1 MiB) and does NOT
        // require host staging slots to grow to pos_start + n_new (critical for 1M QSA Mode B2 so
        // 2 host staging slots stay <= 34 MiB instead of bloating to 2.13 GiB).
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

        // Invalidate affected QSA cache blocks BEFORE writing to disk so no concurrent reader can
        // observe stale cached bytes, and invalidate again in the guard destructor AFTER writing
        // so any concurrent cold miss that started mid-write refuses to insert stale data.
        const uint64_t wb_first = (uint64_t) pos_start / block_tokens_;
        const uint64_t wb_last  = ((uint64_t) pos_start + n_new - 1u) / block_tokens_;
        {
            std::lock_guard<std::mutex> clk(cache_mu_);
            invalidate_block_range_locked(fa_idx, wb_first, wb_last);
        }

        struct slot_release_guard {
            impl *                    self;
            std::mutex &              mu;
            std::condition_variable & cv;
            staging_slot &            s;
            uint32_t                  fa;
            uint32_t                  pos_start;
            uint32_t                  n_new;
            uint64_t                  wb_first;
            uint64_t                  wb_last;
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
                    std::lock_guard<std::mutex> clk(self->cache_mu_);
                    self->invalidate_block_range_locked(fa, wb_first, wb_last);
                }
                {
                    std::lock_guard<std::mutex> lk(mu);
                    if (ok) {
                        st.append_bytes += written;
                        if (s.fa_idx == fa) {
                            if (s.dense_ready) {
                                const uint32_t cur_cap = self->staging_cap_tokens_.load(std::memory_order_acquire);
                                if (pos_start <= s.n_tokens && (uint64_t) pos_start + n_new <= cur_cap) {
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
                                    // Non-contiguous write or exceeds current host staging cap:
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
        } guard{ this, mu_, cv_done_, slot, fa_idx, pos_start, n_new, wb_first, wb_last, ok, written, stats_,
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

    layer_view gather_qsa_blocks(
            uint32_t         fa_idx,
            const uint32_t * block_ids,
            uint32_t         n_blocks,
            uint32_t         compress_ratio,
            uint32_t         tail_start,
            uint32_t         tail_tokens,
            uint32_t         slot_id,
            bool             allow_lru_insert) {
        return gather_qsa_blocks_impl(
            fa_idx, block_ids, n_blocks, compress_ratio, tail_start, tail_tokens,
            nullptr, 0, nullptr, 0, slot_id, allow_lru_insert);
    }

    uint32_t gather_qsa_blocks_direct(
            uint32_t         fa_idx,
            const uint32_t * block_ids,
            uint32_t         n_blocks,
            uint32_t         compress_ratio,
            uint32_t         tail_start,
            uint32_t         tail_tokens,
            uint8_t *        dst_k,
            size_t           dst_k_bytes,
            uint8_t *        dst_v,
            size_t           dst_v_bytes,
            uint32_t         slot_id,
            bool             allow_lru_insert) {
        if (dst_k == nullptr || dst_v == nullptr) {
            throw std::invalid_argument("llama_qwen4_kv_streamer::gather_qsa_blocks_direct null dst buffer");
        }
        return gather_qsa_blocks_impl(
            fa_idx, block_ids, n_blocks, compress_ratio, tail_start, tail_tokens,
            dst_k, dst_k_bytes, dst_v, dst_v_bytes, slot_id, allow_lru_insert).n_tokens;
    }

    layer_view gather_qsa_blocks_impl(
            uint32_t         fa_idx,
            const uint32_t * block_ids,
            uint32_t         n_blocks,
            uint32_t         compress_ratio,
            uint32_t         tail_start,
            uint32_t         tail_tokens,
            uint8_t *        dst_k,
            size_t           dst_k_bytes,
            uint8_t *        dst_v,
            size_t           dst_v_bytes,
            uint32_t         slot_id,
            bool             allow_lru_insert) {
        const bool direct = (dst_k != nullptr || dst_v != nullptr);
        if (direct && (dst_k == nullptr || dst_v == nullptr)) {
            throw std::invalid_argument("llama_qwen4_kv_streamer::gather_qsa_blocks_direct null dst buffer");
        }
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

        const uint64_t max_dst_k_toks = direct ? (dst_k_bytes / cfg_.k_row_bytes) : 0;
        const uint64_t max_dst_v_toks = direct ? (dst_v_bytes / cfg_.v_row_bytes) : 0;
        uint64_t total_toks_u64 = 0;
        for (auto & r : runs) {
            if (r.len > cfg_.n_ctx_max - total_toks_u64) {
                throw std::out_of_range("llama_qwen4_kv_streamer::gather_qsa_blocks total exceeds staging capacity");
            }
            if (direct) {
                if (r.pos > max_dst_k_toks || r.len > max_dst_k_toks - r.pos ||
                    r.pos > max_dst_v_toks || r.len > max_dst_v_toks - r.pos) {
                    throw std::out_of_range("llama_qwen4_kv_streamer::gather_qsa_blocks_direct destination out of bounds");
                }
                r.dst_tok = r.pos;
            } else {
                r.dst_tok = total_toks_u64;
            }
            total_toks_u64 += r.len;
        }
        const uint32_t total_toks = (uint32_t) total_toks_u64;
        if (!direct && total_toks > staging_cap_tokens_.load(std::memory_order_acquire)) {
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

        // Claim slot_id exclusively via in_flight (protects slot.bounce in direct mode, and
        // slot.{k,v}_buf + bounce in staging mode). Only clear staging readiness flags when
        // staging slabs are actually overwritten.
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [&] { return !slots_[slot_id].in_flight; });
            slots_[slot_id].in_flight = true;
            if (!direct) {
                slots_[slot_id].dense_ready  = false;
                slots_[slot_id].sparse_ready = false;
                slots_[slot_id].last_error   = nullptr;
                slots_[slot_id].fa_idx       = fa_idx;
                slots_[slot_id].n_tokens     = 0;
            }
        }

        auto & slot = slots_[slot_id];
        uint8_t * const k_out = direct ? dst_k : slot.k_buf.data();
        uint8_t * const v_out = direct ? dst_v : slot.v_buf.data();
        bool ok = false;
        uint64_t bytes_read       = 0;
        uint64_t syscalls         = 0;
        uint64_t cache_hits_loc   = 0;
        uint64_t cache_misses_loc = 0;
        uint64_t cache_evict_loc  = 0;

        struct gather_guard {
            std::mutex &              mu;
            std::condition_variable & cv;
            staging_slot &            s;
            uint32_t                  fa;
            uint32_t                  total_toks;
            bool                      direct;
            bool &                    ok;
            uint64_t &                bytes_read;
            uint64_t &                syscalls;
            uint64_t &                cache_hits_loc;
            uint64_t &                cache_misses_loc;
            uint64_t &                cache_evict_loc;
            stats &                   st;
            std::chrono::steady_clock::time_point t0;

            ~gather_guard() {
                const auto t1 = std::chrono::steady_clock::now();
                {
                    std::lock_guard<std::mutex> lk(mu);
                    if (!direct) {
                        s.fa_idx       = fa;
                        s.dense_ready  = false;
                        s.sparse_ready = ok;
                        s.n_tokens     = ok ? total_toks : 0;
                    }
                    s.in_flight = false;
                    if (ok) {
                        st.qsa_gather_calls++;
                        st.qsa_gather_bytes    += bytes_read;
                        st.qsa_pread_syscalls  += syscalls;
                        st.qsa_gather_us       += (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
                        st.qsa_cache_hits      += cache_hits_loc;
                        st.qsa_cache_misses    += cache_misses_loc;
                        st.qsa_cache_evictions += cache_evict_loc;
                    }
                }
                cv.notify_all();
            }
        } guard{ mu_, cv_done_, slot, fa_idx, total_toks, direct, ok, bytes_read, syscalls,
                 cache_hits_loc, cache_misses_loc, cache_evict_loc, stats_, t0 };

        if (!runs.empty()) {
            // Unified block-deduplicated & coalesced gather path (used for BOTH cache=0 and cache>0!):
            //   1. Decompose runs into 64-token block slices & deduplicate by unique block_idx so
            //      scattered QSA r=4 runs inside the same 64-token block never re-read the same 68 KiB block.
            //   2. Probe RAM LRU cache O(1) (when enabled) and per-layer active tail block buffer (0 disk I/O).
            //   3. Coalesce consecutive cold missed blocks into multi-block runs and dispatch to parallel I/O pool.
            //   4. Insert fetched cold blocks into LRU cache (when enabled, generation-checked against writes).
            const uint64_t B = block_tokens_;
            const size_t k_row = cfg_.k_row_bytes;
            const size_t v_row = cfg_.v_row_bytes;

            std::vector<block_slice> slices;
            slices.reserve(runs.size() * 2u);
            for (const auto & r : runs) {
                uint64_t cur = r.pos;
                uint64_t rem = r.len;
                uint64_t dst = r.dst_tok;
                while (rem > 0) {
                    const uint64_t blk = cur / B;
                    const uint64_t sub = cur % B;
                    const uint64_t cnt = std::min<uint64_t>(B - sub, rem);
                    slices.push_back({ blk, sub, cnt, dst });
                    cur += cnt;
                    dst += cnt;
                    rem -= cnt;
                }
            }
            std::stable_sort(slices.begin(), slices.end(), [](const block_slice & a, const block_slice & b) {
                return a.blk < b.blk;
            });

            std::vector<blk_group> groups;
            groups.reserve(slices.size());
            for (size_t i = 0; i < slices.size(); ) {
                size_t j = i + 1;
                while (j < slices.size() && slices[j].blk == slices[i].blk) {
                    ++j;
                }
                groups.push_back({ slices[i].blk, i, j });
                i = j;
            }

            struct hit_item {
                size_t                     group_idx;
                std::shared_ptr<uint8_t[]> buf;
            };
            std::vector<hit_item> hits;
            std::vector<size_t>   miss_groups;
            std::vector<hit_item> tail_lru_fills;
            hits.reserve(groups.size());
            miss_groups.reserve(groups.size());

            size_t   snap_max_blocks = 0;
            uint64_t snap_layer_gen  = 0;
            uint64_t snap_global_gen = 0;
            {
                std::lock_guard<std::mutex> clk(cache_mu_);
                snap_max_blocks = qsa_cache_max_blocks_;
                snap_layer_gen  = layer_cache_gen_[fa_idx];
                snap_global_gen = global_cache_gen_;
                for (size_t g = 0; g < groups.size(); ++g) {
                    if (snap_max_blocks > 0) {
                        const uint64_t key = make_block_key(fa_idx, groups[g].blk);
                        auto it = lru_map_.find(key);
                        if (it != lru_map_.end()) {
                            lru_list_.splice(lru_list_.begin(), lru_list_, it->second);
                            hits.push_back({ g, it->second->buf });
                            continue;
                        }
                    }
                    miss_groups.push_back(g);
                }
            }

            cache_hits_loc = (uint64_t) hits.size();
            if (snap_max_blocks > 0) {
                cache_misses_loc = (uint64_t) miss_groups.size();
            }

            // Serve all RAM LRU cache hits directly into staging (zero disk I/O, zero locks held)
            for (const auto & h : hits) {
                const auto & grp = groups[h.group_idx];
                const uint8_t * blk_data = h.buf.get();
                for (size_t si = grp.slice_begin; si < grp.slice_end; ++si) {
                    const auto & sl = slices[si];
                    std::memcpy(k_out + (size_t) (sl.dst_tok * k_row),
                                blk_data + (size_t) (sl.sub * k_row), (size_t) (sl.cnt * k_row));
                    std::memcpy(v_out + (size_t) (sl.dst_tok * v_row),
                                blk_data + cache_block_k_bytes_ + (size_t) (sl.sub * v_row), (size_t) (sl.cnt * v_row));
                }
            }
            hits.clear();

            // Check per-layer active tail block buffer in RAM so newly appended (including dirty
            // write-back) decode tail tokens are served with ZERO UFS readback even after LRU
            // invalidation on write_tokens().
            if (!miss_groups.empty() && interleaved_) {
                auto & tb = tail_blocks_[fa_idx];
                std::lock_guard<std::mutex> tlk(tb.mu);
                if (tb.blk_idx != UINT64_MAX && tb.buf.cap >= cache_block_bytes_) {
                    const uint8_t * tb_data = tb.buf.data();
                    std::vector<size_t> remaining;
                    remaining.reserve(miss_groups.size());
                    for (size_t g : miss_groups) {
                        const auto & grp = groups[g];
                        if (grp.blk == tb.blk_idx) {
                            for (size_t si = grp.slice_begin; si < grp.slice_end; ++si) {
                                const auto & sl = slices[si];
                                std::memcpy(k_out + (size_t) (sl.dst_tok * k_row),
                                            tb_data + (size_t) (sl.sub * k_row), (size_t) (sl.cnt * k_row));
                                std::memcpy(v_out + (size_t) (sl.dst_tok * v_row),
                                            tb_data + block_k_bytes_ + (size_t) (sl.sub * v_row), (size_t) (sl.cnt * v_row));
                            }
                            if (snap_max_blocks > 0 && allow_lru_insert) {
                                std::shared_ptr<uint8_t[]> buf(new uint8_t[cache_block_bytes_]);
                                std::memcpy(buf.get(), tb_data, cache_block_bytes_);
                                tail_lru_fills.push_back({ g, std::move(buf) });
                            }
                        } else {
                            remaining.push_back(g);
                        }
                    }
                    miss_groups.swap(remaining);
                }
            }

            // Dispatch ONLY missed cold blocks to the parallel O_DIRECT I/O pool
            if (!miss_groups.empty()) {
                if (o_direct_active_) {
                    ensure_flushed_for_direct(fa_idx);
                }

                const size_t n_misses = miss_groups.size();
                // Explicit caller-controlled LRU insertion gate: bulk prefill (u >= 32) passes
                // allow_lru_insert=false to avoid heap churn / thrashing, while decode & speculative
                // verify (B=1..16) pass allow_lru_insert=true so cold verify warms LRU immediately
                // even when n_misses > 1024 blocks.
                const size_t cache_from = (snap_max_blocks == 0 || !allow_lru_insert)
                    ? n_misses
                    : (n_misses > snap_max_blocks ? (n_misses - snap_max_blocks) : 0);
                std::vector<std::shared_ptr<uint8_t[]>> fetched_bufs(n_misses);

                std::vector<miss_run> miss_runs;
                miss_runs.reserve(n_misses);
                for (size_t m = 0; m < n_misses; ) {
                    const uint64_t b0 = groups[miss_groups[m]].blk;
                    size_t nb = 1;
                    while (m + nb < n_misses && groups[miss_groups[m + nb]].blk == b0 + nb) {
                        ++nb;
                    }
                    miss_runs.push_back({ b0, m, nb });
                    m += nb;
                }

                if (miss_runs.size() > 1 && io_threads_ > 1) {
                    std::stable_sort(miss_runs.begin(), miss_runs.end(), [](const miss_run & a, const miss_run & b) {
                        return a.nb > b.nb;
                    });
                }

                std::atomic<uint64_t> syscalls_acc{ 0 };
                std::atomic<uint64_t> bytes_acc{ 0 };

                struct gather_cached_ctx {
                    const impl *                              self;
                    uint32_t                                  fa_idx;
                    uint8_t *                                 k_out;
                    uint8_t *                                 v_out;
                    const std::vector<block_slice> *          slices;
                    const std::vector<blk_group> *            groups;
                    const std::vector<size_t> *               miss_groups;
                    const std::vector<miss_run> *             miss_runs;
                    size_t                                    cache_from;
                    std::vector<std::shared_ptr<uint8_t[]>> * fetched_bufs;
                    std::atomic<uint64_t> *                   syscalls_acc;
                    std::atomic<uint64_t> *                   bytes_acc;
                };
                gather_cached_ctx ctx{
                    this, fa_idx, k_out, v_out, &slices, &groups, &miss_groups, &miss_runs,
                    cache_from, &fetched_bufs, &syscalls_acc, &bytes_acc
                };

                if (interleaved_) {
                    run_parallel(miss_runs.size(), slot.bounce, &ctx,
                        [](void * raw, size_t idx, aligned_buffer & bounce) {
                            auto * c = static_cast<gather_cached_ctx *>(raw);
                            const auto * self = c->self;
                            const auto & mr = (*c->miss_runs)[idx];
                            const size_t k_row = self->cfg_.k_row_bytes;
                            const size_t v_row = self->cfg_.v_row_bytes;
                            const size_t max_chunk_blks = (size_t) std::max<uint64_t>(
                                1u, std::max<uint64_t>(self->io_chunk_bytes_, self->block_stride_bytes_) / self->block_stride_bytes_);

                            uint64_t local_calls = 0;
                            uint64_t local_bytes = 0;
                            size_t off = 0;
                            while (off < mr.nb) {
                                const size_t chunk_blks = std::min<size_t>(max_chunk_blks, mr.nb - off);
                                const size_t io_bytes = chunk_blks * self->block_stride_bytes_;
                                bounce.ensure_capacity(io_bytes);
                                local_calls += self->pread_aligned(
                                    bounce.data(), io_bytes, self->block_offset(c->fa_idx, mr.blk_start + off));

                                const uint8_t * src = bounce.data();
                                for (size_t j = 0; j < chunk_blks; ++j) {
                                    const size_t m = mr.miss_begin + off + j;
                                    const auto & grp = (*c->groups)[(*c->miss_groups)[m]];
                                    const uint8_t * bs = src + j * self->block_stride_bytes_;

                                    uint64_t miss_toks = 0;
                                    for (size_t si = grp.slice_begin; si < grp.slice_end; ++si) {
                                        const auto & sl = (*c->slices)[si];
                                        std::memcpy(c->k_out + (size_t) (sl.dst_tok * k_row),
                                                    bs + (size_t) (sl.sub * k_row), (size_t) (sl.cnt * k_row));
                                        std::memcpy(c->v_out + (size_t) (sl.dst_tok * v_row),
                                                    bs + self->block_k_bytes_ + (size_t) (sl.sub * v_row), (size_t) (sl.cnt * v_row));
                                        miss_toks += sl.cnt;
                                    }
                                    local_bytes += miss_toks * ((uint64_t) k_row + (uint64_t) v_row);

                                    if (m >= c->cache_from) {
                                        std::shared_ptr<uint8_t[]> buf(new uint8_t[self->cache_block_bytes_]);
                                        std::memcpy(buf.get(), bs, self->cache_block_bytes_);
                                        (*c->fetched_bufs)[m] = std::move(buf);
                                    }
                                }
                                off += chunk_blks;
                            }
                            c->syscalls_acc->fetch_add(local_calls, std::memory_order_relaxed);
                            c->bytes_acc->fetch_add(local_bytes, std::memory_order_relaxed);
                        });
                } else {
                    run_parallel(miss_runs.size(), slot.bounce, &ctx,
                        [](void * raw, size_t idx, aligned_buffer & bounce) {
                            auto * c = static_cast<gather_cached_ctx *>(raw);
                            const auto * self = c->self;
                            const auto & mr = (*c->miss_runs)[idx];
                            const uint64_t B = self->block_tokens_;
                            const size_t k_row = self->cfg_.k_row_bytes;
                            const size_t v_row = self->cfg_.v_row_bytes;
                            const size_t max_blk_side = std::max<size_t>(self->cache_block_k_bytes_, self->cache_block_v_bytes_);
                            const size_t max_chunk_blks = std::max<size_t>(1u, self->io_chunk_bytes_ / std::max<size_t>(1u, max_blk_side));

                            std::vector<uint8_t> k_tmp;
                            std::vector<uint8_t> v_tmp;
                            uint64_t local_calls = 0;
                            uint64_t local_bytes = 0;
                            size_t off = 0;
                            while (off < mr.nb) {
                                const size_t chunk_blks = std::min<size_t>(max_chunk_blks, mr.nb - off);
                                const uint64_t b0 = mr.blk_start + off;
                                const uint64_t tok0 = b0 * B;
                                const uint64_t tok_end = std::min<uint64_t>((b0 + chunk_blks) * B, (uint64_t) self->cfg_.n_ctx_max);
                                const uint64_t n_tok = tok_end - tok0;

                                const size_t k_bytes = (size_t) (n_tok * k_row);
                                const size_t v_bytes = (size_t) (n_tok * v_row);
                                k_tmp.resize(k_bytes);
                                v_tmp.resize(v_bytes);

                                local_calls += self->read_slab_range(
                                    k_tmp.data(), k_bytes, self->layer_k_offset(c->fa_idx) + tok0 * k_row, bounce);
                                local_calls += self->read_slab_range(
                                    v_tmp.data(), v_bytes, self->layer_v_offset(c->fa_idx) + tok0 * v_row, bounce);

                                for (size_t j = 0; j < chunk_blks; ++j) {
                                    const size_t m = mr.miss_begin + off + j;
                                    const auto & grp = (*c->groups)[(*c->miss_groups)[m]];
                                    const uint64_t rel_tok = j * B;
                                    const uint64_t b_valid = std::min<uint64_t>(B, n_tok - rel_tok);

                                    uint64_t miss_toks = 0;
                                    for (size_t si = grp.slice_begin; si < grp.slice_end; ++si) {
                                        const auto & sl = (*c->slices)[si];
                                        std::memcpy(c->k_out + (size_t) (sl.dst_tok * k_row),
                                                    k_tmp.data() + (size_t) ((rel_tok + sl.sub) * k_row),
                                                    (size_t) (sl.cnt * k_row));
                                        std::memcpy(c->v_out + (size_t) (sl.dst_tok * v_row),
                                                    v_tmp.data() + (size_t) ((rel_tok + sl.sub) * v_row),
                                                    (size_t) (sl.cnt * v_row));
                                        miss_toks += sl.cnt;
                                    }
                                    local_bytes += miss_toks * ((uint64_t) k_row + (uint64_t) v_row);

                                    if (m >= c->cache_from) {
                                        std::shared_ptr<uint8_t[]> buf(new uint8_t[self->cache_block_bytes_]);
                                        std::memcpy(buf.get(), k_tmp.data() + (size_t) (rel_tok * k_row), (size_t) (b_valid * k_row));
                                        if (b_valid < B) {
                                            std::memset(buf.get() + (size_t) (b_valid * k_row), 0, (size_t) ((B - b_valid) * k_row));
                                        }
                                        std::memcpy(buf.get() + self->cache_block_k_bytes_,
                                                    v_tmp.data() + (size_t) (rel_tok * v_row), (size_t) (b_valid * v_row));
                                        if (b_valid < B) {
                                            std::memset(buf.get() + self->cache_block_k_bytes_ + (size_t) (b_valid * v_row),
                                                        0, (size_t) ((B - b_valid) * v_row));
                                        }
                                        (*c->fetched_bufs)[m] = std::move(buf);
                                    }
                                }
                                off += chunk_blks;
                            }
                            c->syscalls_acc->fetch_add(local_calls, std::memory_order_relaxed);
                            c->bytes_acc->fetch_add(local_bytes, std::memory_order_relaxed);
                        });
                }

                syscalls   = syscalls_acc.load(std::memory_order_relaxed);
                bytes_read = bytes_acc.load(std::memory_order_relaxed);

                // Insert fetched cold blocks into LRU cache only if no write/invalidation raced with our I/O
                if (cache_from < n_misses || !tail_lru_fills.empty()) {
                    std::lock_guard<std::mutex> clk(cache_mu_);
                    if (qsa_cache_max_blocks_ > 0 &&
                        layer_cache_gen_[fa_idx] == snap_layer_gen &&
                        global_cache_gen_ == snap_global_gen) {
                        auto insert_lru = [&](uint64_t blk, std::shared_ptr<uint8_t[]> && bptr) {
                            const uint64_t key = make_block_key(fa_idx, blk);
                            auto it = lru_map_.find(key);
                            if (it != lru_map_.end()) {
                                lru_list_.splice(lru_list_.begin(), lru_list_, it->second);
                            } else {
                                while (lru_list_.size() >= qsa_cache_max_blocks_) {
                                    lru_map_.erase(lru_list_.back().key);
                                    lru_list_.pop_back();
                                    qsa_cache_bytes_ -= cache_block_bytes_;
                                    cache_evict_loc++;
                                }
                                lru_list_.push_front({ key, std::move(bptr) });
                                lru_map_.emplace(key, lru_list_.begin());
                                qsa_cache_bytes_ += cache_block_bytes_;
                            }
                        };
                        for (size_t m = cache_from; m < n_misses; ++m) {
                            if (fetched_bufs[m]) {
                                insert_lru(groups[miss_groups[m]].blk, std::move(fetched_bufs[m]));
                            }
                        }
                        for (auto & tf : tail_lru_fills) {
                            if (tf.buf) {
                                insert_lru(groups[tf.group_idx].blk, std::move(tf.buf));
                            }
                        }
                    }
                }
            } else if (!tail_lru_fills.empty()) {
                std::lock_guard<std::mutex> clk(cache_mu_);
                if (qsa_cache_max_blocks_ > 0 &&
                    layer_cache_gen_[fa_idx] == snap_layer_gen &&
                    global_cache_gen_ == snap_global_gen) {
                    for (auto & tf : tail_lru_fills) {
                        if (!tf.buf) {
                            continue;
                        }
                        const uint64_t key = make_block_key(fa_idx, groups[tf.group_idx].blk);
                        auto it = lru_map_.find(key);
                        if (it != lru_map_.end()) {
                            lru_list_.splice(lru_list_.begin(), lru_list_, it->second);
                        } else {
                            while (lru_list_.size() >= qsa_cache_max_blocks_) {
                                lru_map_.erase(lru_list_.back().key);
                                lru_list_.pop_back();
                                qsa_cache_bytes_ -= cache_block_bytes_;
                                cache_evict_loc++;
                            }
                            lru_list_.push_front({ key, std::move(tf.buf) });
                            lru_map_.emplace(key, lru_list_.begin());
                            qsa_cache_bytes_ += cache_block_bytes_;
                        }
                    }
                }
            }
        }

        ok = true;

        return layer_view{
            fa_idx,
            slot_id,
            total_toks,
            k_out,
            v_out,
            nullptr
        };
    }

    stats get_stats() const {
        stats out{};
        {
            std::lock_guard<std::mutex> lk(mu_);
            out = stats_;
        }
        {
            std::lock_guard<std::mutex> clk(cache_mu_);
            out.qsa_cache_bytes = qsa_cache_bytes_;
        }
        out.fdatasync_calls = fdatasync_calls_.load(std::memory_order_relaxed);
        out.pwrite_syscalls = pwrite_syscalls_.load(std::memory_order_relaxed);
        return out;
    }

    void reset_stats() {
        std::lock_guard<std::mutex> lk(mu_);
        stats_ = {};
        fdatasync_calls_.store(0, std::memory_order_relaxed);
        pwrite_syscalls_.store(0, std::memory_order_relaxed);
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
        {
            std::lock_guard<std::mutex> clk(cache_mu_);
            clear_qsa_cache_locked();
        }
    }

    void reset_backing_storage() {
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
        {
            std::lock_guard<std::mutex> clk(cache_mu_);
            clear_qsa_cache_locked();
        }
        for (auto & tb : tail_blocks_) {
            std::lock_guard<std::mutex> tlk(tb.mu);
            tb.blk_idx        = UINT64_MAX;
            tb.dirty          = false;
            tb.high_water_blk = 0;
        }
        // Shrink host staging slots back to initial capacity if they grew during dense streaming.
        const uint32_t cur_cap = staging_cap_tokens_.load(std::memory_order_acquire);
        if (init_staging_cap_tokens_ > 0 && cur_cap > init_staging_cap_tokens_) {
            size_t new_k = 0, new_v = 0, new_idx = 0;
            compute_staging_slabs(init_staging_cap_tokens_, new_k, new_v, new_idx);
            for (auto & s : slots_) {
                s.k_buf.shrink_to(new_k);
                s.v_buf.shrink_to(new_v);
                if (new_idx > 0) {
                    s.idx_buf.shrink_to(new_idx);
                } else {
                    s.idx_buf.free_mem();
                }
            }
            staging_k_slab_bytes_   = new_k;
            staging_v_slab_bytes_   = new_v;
            staging_idx_slab_bytes_ = new_idx;
            staging_cap_tokens_.store(init_staging_cap_tokens_, std::memory_order_release);
        }
        // Punch all physical flash blocks of the sparse backing file back to 0 while keeping
        // open fds valid for subsequent conversations (O(1) extent release on ext4/f2fs).
        {
            std::lock_guard<std::mutex> flk(flush_mu_);
            if (fd_.valid()) {
                if (::ftruncate(fd_.get(), 0) == 0) {
                    if (::ftruncate(fd_.get(), (off_t) total_file_bytes_) != 0) {
                        throw std::runtime_error(std::string("llama_qwen4_kv_streamer: reset ftruncate failed: ") + std::strerror(errno));
                    }
                }
            }
            buffered_write_gen_.store(0, std::memory_order_release);
            flushed_gen_.store(0, std::memory_order_release);
            if (layer_dirty_gen_) {
                for (uint32_t i = 0; i < cfg_.n_fa_layers; ++i) {
                    layer_dirty_gen_[i].store(0, std::memory_order_relaxed);
                }
            }
        }
    }

    static uint64_t make_block_key(uint32_t fa_idx, uint64_t blk_idx) {
        return ((uint64_t) fa_idx << 32) | (blk_idx & 0xFFFFFFFFull);
    }

    void clear_qsa_cache_locked() {
        global_cache_gen_++;
        lru_map_.clear();
        lru_list_.clear();
        qsa_cache_bytes_ = 0;
    }

    void invalidate_block_range_locked(uint32_t fa_idx, uint64_t b_first, uint64_t b_last) {
        layer_cache_gen_[fa_idx]++;
        if (lru_map_.empty() || b_first > b_last) {
            return;
        }
        const uint64_t span = b_last - b_first + 1u;
        if (span <= lru_map_.size()) {
            for (uint64_t b = b_first; b <= b_last; ++b) {
                const uint64_t key = make_block_key(fa_idx, b);
                auto it = lru_map_.find(key);
                if (it != lru_map_.end()) {
                    lru_list_.erase(it->second);
                    lru_map_.erase(it);
                    qsa_cache_bytes_ -= cache_block_bytes_;
                }
            }
        } else {
            for (auto it = lru_list_.begin(); it != lru_list_.end(); ) {
                const uint32_t k_fa  = (uint32_t) (it->key >> 32);
                const uint32_t k_blk = (uint32_t) (it->key & 0xFFFFFFFFull);
                if (k_fa == fa_idx && k_blk >= b_first && k_blk <= b_last) {
                    lru_map_.erase(it->key);
                    it = lru_list_.erase(it);
                    qsa_cache_bytes_ -= cache_block_bytes_;
                } else {
                    ++it;
                }
            }
        }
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
        fdatasync_calls_.fetch_add(1, std::memory_order_relaxed);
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

    static uint64_t pwrite_all_fd(int fd, const void * src, size_t len, uint64_t off) {
        const uint8_t * p = static_cast<const uint8_t *>(src);
        size_t done = 0;
        uint64_t calls = 0;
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
            ++calls;
        }
        return calls;
    }

    void pwrite_counted(int fd, const void * src, size_t len, uint64_t off) const {
        const uint64_t calls = pwrite_all_fd(fd, src, len, off);
        pwrite_syscalls_.fetch_add(calls, std::memory_order_relaxed);
    }

    static uint64_t gcd_u64(uint64_t a, uint64_t b) {
        while (b != 0) {
            const uint64_t t = a % b;
            a = b;
            b = t;
        }
        return a;
    }

    static uint64_t compute_aligned_max_chunk_blks(size_t io_chunk_bytes, size_t block_stride_bytes) {
        const uint64_t raw_blks = std::max<uint64_t>(
            1u, (uint64_t) io_chunk_bytes / std::max<size_t>(1u, block_stride_bytes));
        // Align multi-block write chunks to clean 128 KiB (or 64 KiB) UFS WriteBooster stripes
        // whenever at least one full aligned stripe fits inside io_chunk_bytes (e.g. 12 KiB blocks:
        // 64 * 12 KiB = 768 KiB = 6 * 128 KiB instead of ragged 85 * 12 KiB = 1020 KiB).
        for (uint64_t target_align : { 128ull * 1024ull, 64ull * 1024ull }) {
            const uint64_t g = gcd_u64((uint64_t) block_stride_bytes, target_align);
            const uint64_t blks_per_unit = target_align / g;
            if (blks_per_unit <= raw_blks) {
                return (raw_blks / blks_per_unit) * blks_per_unit;
            }
        }
        return raw_blks;
    }

    uint64_t pread_aligned(void * aligned_dst, size_t aligned_len, uint64_t aligned_off) const {
        const int fd = o_direct_active_ ? direct_fd_.get() : fd_.get();
        return pread_all_fd(fd, aligned_dst, aligned_len, aligned_off);
    }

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

    void write_slab_range(uint32_t fa_idx, const uint8_t * src, size_t len, uint64_t off, aligned_buffer & bounce) const {
        if (len == 0) {
            return;
        }
        if (o_direct_active_ &&
            (off & (kDirectAlign - 1u)) == 0 &&
            (len & (kDirectAlign - 1u)) == 0) {
            ensure_flushed_for_direct(fa_idx);
            if (is_aligned_ptr(src)) {
                pwrite_counted(direct_fd_.get(), src, len, off);
                return;
            }
            const size_t max_chunk = std::max<size_t>(io_chunk_bytes_, kDirectAlign);
            size_t done = 0;
            while (done < len) {
                const size_t chunk = std::min<size_t>(max_chunk, len - done);
                bounce.ensure_capacity(chunk);
                std::memcpy(bounce.data(), src + done, chunk);
                pwrite_counted(direct_fd_.get(), bounce.data(), chunk, off + done);
                done += chunk;
            }
            return;
        }

        pwrite_counted(fd_.get(), src, len, off);
        if (o_direct_active_) {
            mark_buffered_dirty(fa_idx);
        }
    }

    void write_kv_separate(
            uint32_t         fa_idx,
            uint32_t         pos_start,
            uint32_t         n_new,
            const uint8_t *  kp,
            const uint8_t *  vp,
            aligned_buffer & bounce) const {
        const uint64_t k_off = layer_k_offset(fa_idx) + (uint64_t) pos_start * cfg_.k_row_bytes;
        const uint64_t v_off = layer_v_offset(fa_idx) + (uint64_t) pos_start * cfg_.v_row_bytes;
        const size_t   k_len = (size_t) n_new * cfg_.k_row_bytes;
        const size_t   v_len = (size_t) n_new * cfg_.v_row_bytes;
        write_slab_range(fa_idx, kp, k_len, k_off, bounce);
        write_slab_range(fa_idx, vp, v_len, v_off, bounce);
    }

    void flush_tail_block_locked(uint32_t fa_idx, tail_block_cache & tb) const {
        if (!tb.dirty || tb.blk_idx == UINT64_MAX) {
            tb.dirty = false;
            return;
        }
        if (o_direct_active_) {
            ensure_flushed_for_direct(fa_idx);
        }
        const int wfd = o_direct_active_ ? direct_fd_.get() : fd_.get();
        pwrite_counted(wfd, tb.buf.data(), block_stride_bytes_, block_offset(fa_idx, tb.blk_idx));
        tb.dirty = false;
    }

    void flush_dirty_tail_blocks() const {
        if (!interleaved_) {
            return;
        }
        for (uint32_t fa = 0; fa < tail_blocks_.size(); ++fa) {
            auto & tb = tail_blocks_[fa];
            std::lock_guard<std::mutex> tlk(tb.mu);
            flush_tail_block_locked(fa, tb);
        }
    }

    // Dirty write-back per-layer partial-block cache:
    //   - Absorbs consecutive decode partial appends in RAM (tb.dirty = true) with ZERO pwrite/token.
    //   - Flushes ONLY on (a) advancing to a different block, (b) completing a full block
    //     (unless defer_flush_if_full=true so Step 2 coalesces it into the contiguous bulk pwrite),
    //     or (c) explicit flush_dirty_tail_blocks().
    void write_partial_interleaved_direct(
            uint32_t        fa_idx,
            uint64_t        blk,
            uint64_t        sub,
            uint64_t        cnt,
            const uint8_t * kp,
            const uint8_t * vp,
            bool            defer_flush_if_full) const {
        const size_t k_row = cfg_.k_row_bytes;
        const size_t v_row = cfg_.v_row_bytes;
        const uint64_t B   = block_tokens_;
        const size_t raw_blk_bytes = block_k_bytes_ + block_v_bytes_;
        const size_t pad_bytes     = block_stride_bytes_ - raw_blk_bytes;

        auto & tb = tail_blocks_[fa_idx];
        std::lock_guard<std::mutex> tlk(tb.mu);

        if (tb.blk_idx != blk || tb.buf.cap < block_stride_bytes_) {
            if (tb.dirty && tb.blk_idx != UINT64_MAX && tb.blk_idx != blk) {
                flush_tail_block_locked(fa_idx, tb);
            }
            tb.blk_idx = UINT64_MAX;
            tb.buf.ensure_capacity(block_stride_bytes_);
            const bool need_rmw = (blk < tb.high_water_blk) && (sub > 0 || cnt < B);
            if (need_rmw) {
                if (o_direct_active_) {
                    ensure_flushed_for_direct(fa_idx);
                }
                pread_aligned(tb.buf.data(), block_stride_bytes_, block_offset(fa_idx, blk));
            } else {
                std::memset(tb.buf.data(), 0, block_stride_bytes_);
            }
            tb.blk_idx = blk;
        }

        std::memcpy(tb.buf.data() + (size_t) (sub * k_row), kp, (size_t) (cnt * k_row));
        std::memcpy(tb.buf.data() + block_k_bytes_ + (size_t) (sub * v_row), vp, (size_t) (cnt * v_row));
        if (pad_bytes > 0) {
            std::memset(tb.buf.data() + raw_blk_bytes, 0, pad_bytes);
        }
        tb.dirty = true;
        if (blk + 1u > tb.high_water_blk) {
            tb.high_water_blk = blk + 1u;
        }

        if (sub + cnt == B && !defer_flush_if_full) {
            flush_tail_block_locked(fa_idx, tb);
        }
    }

    void write_kv_interleaved(
            uint32_t         fa_idx,
            uint32_t         pos_start,
            uint32_t         n_new,
            const uint8_t *  kp,
            const uint8_t *  vp,
            aligned_buffer & bounce) const {
        const uint64_t B = block_tokens_;
        const size_t k_row = cfg_.k_row_bytes;
        const size_t v_row = cfg_.v_row_bytes;
        const size_t raw_blk_bytes = block_k_bytes_ + block_v_bytes_;
        const size_t pad_bytes = block_stride_bytes_ - raw_blk_bytes;

        uint64_t cur_pos = pos_start;
        const uint64_t end_pos = (uint64_t) pos_start + n_new;
        size_t src_tok = 0;

        bool     has_coalesced_leading = false;
        uint64_t coalesced_leading_blk = UINT64_MAX;

        // 1. Optional unaligned leading partial block
        if (cur_pos % B != 0 || end_pos - cur_pos < B) {
            const uint64_t blk = cur_pos / B;
            const uint64_t sub = cur_pos % B;
            const uint64_t cnt = std::min<uint64_t>(B - sub, end_pos - cur_pos);
            const uint64_t rem_after = (end_pos - cur_pos) - cnt;
            const bool can_coalesce_with_step2 = (sub + cnt == B) && (rem_after >= B);

            write_partial_interleaved_direct(
                fa_idx, blk, sub, cnt, kp + src_tok * k_row, vp + src_tok * v_row,
                /*defer_flush_if_full=*/can_coalesce_with_step2);

            if (can_coalesce_with_step2) {
                has_coalesced_leading = true;
                coalesced_leading_blk = blk;
            }
            cur_pos += cnt;
            src_tok += (size_t) cnt;
        }

        // 2. Contiguous full blocks (+ optional coalesced completed leading block):
        //    pack into WriteBooster-aligned 64/128 KiB chunks -> sequential O_DIRECT pwrite!
        const uint64_t full_blocks = (end_pos - cur_pos) / B;
        if (full_blocks > 0) {
            const uint64_t blk_first       = cur_pos / B;
            const uint64_t total_blks      = full_blocks + (has_coalesced_leading ? 1u : 0u);
            const uint64_t write_blk_first = has_coalesced_leading ? coalesced_leading_blk : blk_first;
            if (o_direct_active_) {
                ensure_flushed_for_direct(fa_idx);
            }
            const uint64_t max_chunk_blks = compute_aligned_max_chunk_blks(io_chunk_bytes_, block_stride_bytes_);
            const int wfd = o_direct_active_ ? direct_fd_.get() : fd_.get();

            if (!has_coalesced_leading) {
                auto & tb = tail_blocks_[fa_idx];
                std::lock_guard<std::mutex> tlk(tb.mu);
                if (tb.blk_idx != UINT64_MAX &&
                    tb.blk_idx >= blk_first &&
                    tb.blk_idx < blk_first + full_blocks) {
                    tb.blk_idx = UINT64_MAX;
                    tb.dirty   = false;
                }
            }

            uint64_t b_done = 0;
            while (b_done < total_blks) {
                const uint64_t nb = std::min<uint64_t>(max_chunk_blks, total_blks - b_done);
                const size_t chunk_bytes = (size_t) (nb * block_stride_bytes_);
                bounce.ensure_capacity(chunk_bytes);
                uint8_t * dst = bounce.data();

                uint64_t j_start = 0;
                if (has_coalesced_leading && b_done == 0) {
                    auto & tb = tail_blocks_[fa_idx];
                    std::lock_guard<std::mutex> tlk(tb.mu);
                    if (tb.buf.data() != nullptr && tb.buf.cap >= block_stride_bytes_) {
                        std::memcpy(dst, tb.buf.data(), block_stride_bytes_);
                    } else {
                        std::memset(dst, 0, block_stride_bytes_);
                    }
                    j_start = 1;
                }

                for (uint64_t j = j_start; j < nb; ++j) {
                    const uint64_t full_idx = (b_done + j) - (has_coalesced_leading ? 1u : 0u);
                    const size_t tok_base = src_tok + (size_t) (full_idx * B);
                    uint8_t * bd = dst + (size_t) (j * block_stride_bytes_);
                    std::memcpy(bd, kp + tok_base * k_row, block_k_bytes_);
                    std::memcpy(bd + block_k_bytes_, vp + tok_base * v_row, block_v_bytes_);
                    if (pad_bytes > 0) {
                        std::memset(bd + raw_blk_bytes, 0, pad_bytes);
                    }
                }

                const uint64_t blk_start = write_blk_first + b_done;
                pwrite_counted(wfd, dst, chunk_bytes, block_offset(fa_idx, blk_start));

                if (has_coalesced_leading && b_done == 0) {
                    auto & tb = tail_blocks_[fa_idx];
                    std::lock_guard<std::mutex> tlk(tb.mu);
                    if (tb.blk_idx == coalesced_leading_blk) {
                        tb.dirty = false;
                    }
                }
                b_done += nb;
            }

            {
                auto & tb = tail_blocks_[fa_idx];
                std::lock_guard<std::mutex> tlk(tb.mu);
                if (tb.blk_idx != UINT64_MAX &&
                    tb.blk_idx >= blk_first &&
                    tb.blk_idx < blk_first + full_blocks) {
                    tb.blk_idx = UINT64_MAX;
                    tb.dirty   = false;
                }
                if (blk_first + full_blocks > tb.high_water_blk) {
                    tb.high_water_blk = blk_first + full_blocks;
                }
            }
            cur_pos += full_blocks * B;
            src_tok += (size_t) (full_blocks * B);
        }

        // 3. Optional trailing partial block (buffered dirty in RAM — zero pwrite until full/evicted!)
        if (cur_pos < end_pos) {
            const uint64_t blk = cur_pos / B;
            const uint64_t cnt = end_pos - cur_pos;
            write_partial_interleaved_direct(
                fa_idx, blk, 0, cnt, kp + src_tok * k_row, vp + src_tok * v_row,
                /*defer_flush_if_full=*/false);
        }
    }

    uint64_t read_interleaved_dense_blocks(
            uint32_t         fa_idx,
            uint64_t         b0,
            uint64_t         b1,
            uint32_t         n_tokens,
            staging_slot &   slot,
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

    void pool_worker_loop(uint32_t worker_id) {
        llama_configure_worker_thread("kv-stream-io", (int) worker_id, llama_worker_class::background_io);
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

    void execute_dense_prefetch(
            const prefetch_req & req,
            staging_slot &       slot,
            aligned_buffer &     worker_bounce,
            uint64_t &           out_bytes_read,
            uint64_t &           out_cache_hits) {
        out_bytes_read = 0;
        out_cache_hits = 0;
        if (req.n_tokens == 0) {
            return;
        }

        const size_t k_len   = (size_t) req.n_tokens * cfg_.k_row_bytes;
        const size_t v_len   = (size_t) req.n_tokens * cfg_.v_row_bytes;
        const size_t idx_len = idx_slab_bytes_ > 0 ? (size_t) req.n_tokens * cfg_.idx_row_bytes : 0;

        // If the QSA hot-block RAM LRU cache has warm blocks for this layer, serve them directly
        // from RAM and dispatch ONLY cold missed ranges to the 6-thread O_DIRECT I/O pool
        // (without inserting full-layer dense scan blocks into the hot QSA cache).
        struct dense_hit {
            uint64_t                   blk;
            std::shared_ptr<uint8_t[]> buf;
        };
        struct blk_range {
            uint64_t b0;
            uint64_t b1;
        };
        std::vector<dense_hit> dense_hits;
        std::vector<blk_range> miss_ranges;
        bool used_cache_probe = false;
        const uint64_t B = block_tokens_;
        const uint64_t n_blks_total = ((uint64_t) req.n_tokens + B - 1u) / B;

        // Snapshot active tail block (may be dirty in RAM!) so dense prefetch NEVER reads stale
        // disk bytes for an unflushed write-back tail block and saves disk I/O on the active tail.
        uint64_t             tb_hit_blk = UINT64_MAX;
        std::vector<uint8_t> tb_hit_buf;
        if (interleaved_ && req.fa_idx < tail_blocks_.size()) {
            auto & tb = tail_blocks_[req.fa_idx];
            std::lock_guard<std::mutex> tlk(tb.mu);
            if (tb.blk_idx != UINT64_MAX && tb.blk_idx < n_blks_total && tb.buf.cap >= cache_block_bytes_) {
                tb_hit_blk = tb.blk_idx;
                tb_hit_buf.assign(tb.buf.data(), tb.buf.data() + cache_block_bytes_);
            }
        }

        auto copy_tb_hit_into_slot = [&]() {
            if (tb_hit_blk == UINT64_MAX) {
                return;
            }
            const size_t   k_row = cfg_.k_row_bytes;
            const size_t   v_row = cfg_.v_row_bytes;
            const uint64_t tok0  = tb_hit_blk * B;
            const uint64_t cnt   = std::min<uint64_t>(B, (uint64_t) req.n_tokens - tok0);
            std::memcpy(slot.k_buf.data() + (size_t) (tok0 * k_row),
                        tb_hit_buf.data(), (size_t) (cnt * k_row));
            std::memcpy(slot.v_buf.data() + (size_t) (tok0 * v_row),
                        tb_hit_buf.data() + block_k_bytes_, (size_t) (cnt * v_row));
        };

        {
            std::lock_guard<std::mutex> clk(cache_mu_);
            if (qsa_cache_max_blocks_ > 0 && !lru_map_.empty()) {
                used_cache_probe = true;
                for (uint64_t b = 0; b < n_blks_total; ++b) {
                    if (b == tb_hit_blk) {
                        // Authoritative active tail block will be copied directly from tb_hit_buf.
                        continue;
                    }
                    const uint64_t key = make_block_key(req.fa_idx, b);
                    auto it = lru_map_.find(key);
                    if (it != lru_map_.end()) {
                        lru_list_.splice(lru_list_.begin(), lru_list_, it->second);
                        dense_hits.push_back({ b, it->second->buf });
                    } else {
                        if (!miss_ranges.empty() && miss_ranges.back().b1 == b) {
                            miss_ranges.back().b1 = b + 1u;
                        } else {
                            miss_ranges.push_back({ b, b + 1u });
                        }
                    }
                }
            }
        }

        if (used_cache_probe && !dense_hits.empty()) {
            const size_t k_row = cfg_.k_row_bytes;
            const size_t v_row = cfg_.v_row_bytes;
            for (const auto & h : dense_hits) {
                const uint64_t tok0 = h.blk * B;
                const uint64_t cnt  = std::min<uint64_t>(B, (uint64_t) req.n_tokens - tok0);
                std::memcpy(slot.k_buf.data() + (size_t) (tok0 * k_row),
                            h.buf.get(), (size_t) (cnt * k_row));
                std::memcpy(slot.v_buf.data() + (size_t) (tok0 * v_row),
                            h.buf.get() + cache_block_k_bytes_, (size_t) (cnt * v_row));
            }
            out_cache_hits = (uint64_t) dense_hits.size();
            dense_hits.clear();
            copy_tb_hit_into_slot();

            if (!miss_ranges.empty() || idx_len > 0) {
                if (o_direct_active_) {
                    ensure_flushed_for_direct(req.fa_idx);
                }
            }

            uint64_t cold_kv_bytes = 0;
            if (!miss_ranges.empty()) {
                if (interleaved_) {
                    const uint64_t max_blks_per_task = std::max<uint64_t>(1u, (uint64_t) io_chunk_bytes_ / block_stride_bytes_);
                    std::vector<blk_range> tasks;
                    for (const auto & r : miss_ranges) {
                        for (uint64_t b = r.b0; b < r.b1; ) {
                            const uint64_t nb = std::min<uint64_t>(max_blks_per_task, r.b1 - b);
                            tasks.push_back({ b, b + nb });
                            const uint64_t t0 = b * B;
                            const uint64_t t1 = std::min<uint64_t>((b + nb) * B, (uint64_t) req.n_tokens);
                            cold_kv_bytes += (t1 - t0) * ((uint64_t) k_row + (uint64_t) v_row);
                            b += nb;
                        }
                    }
                    struct dense_miss_interleaved_ctx {
                        const impl *                   self;
                        uint32_t                       fa_idx;
                        uint32_t                       n_tokens;
                        const std::vector<blk_range> * tasks;
                        staging_slot *                 slot;
                    };
                    dense_miss_interleaved_ctx ctx{ this, req.fa_idx, req.n_tokens, &tasks, &slot };
                    run_parallel(tasks.size(), worker_bounce, &ctx,
                        [](void * raw, size_t idx, aligned_buffer & bounce) {
                            auto * c = static_cast<dense_miss_interleaved_ctx *>(raw);
                            const auto & t = (*c->tasks)[idx];
                            c->self->read_interleaved_dense_blocks(c->fa_idx, t.b0, t.b1, c->n_tokens, *c->slot, bounce);
                        });
                } else {
                    struct stripe_task {
                        uint8_t * dst;
                        size_t    len;
                        uint64_t  off;
                    };
                    std::vector<stripe_task> stripes;
                    const size_t stripe_bytes = (io_chunk_bytes_ + kDirectAlign - 1u) & ~(kDirectAlign - 1u);
                    auto append_stripes = [&](uint8_t * base_dst, size_t total_len, uint64_t base_off) {
                        size_t pos = 0;
                        while (pos < total_len) {
                            const size_t chunk = std::min<size_t>(stripe_bytes, total_len - pos);
                            stripes.push_back({ base_dst + pos, chunk, base_off + pos });
                            pos += chunk;
                        }
                    };
                    for (const auto & r : miss_ranges) {
                        const uint64_t t0 = r.b0 * B;
                        const uint64_t t1 = std::min<uint64_t>(r.b1 * B, (uint64_t) req.n_tokens);
                        const size_t kl = (size_t) ((t1 - t0) * k_row);
                        const size_t vl = (size_t) ((t1 - t0) * v_row);
                        cold_kv_bytes += kl + vl;
                        if (kl > 0) append_stripes(slot.k_buf.data() + (size_t) (t0 * k_row), kl, layer_k_offset(req.fa_idx) + t0 * k_row);
                        if (vl > 0) append_stripes(slot.v_buf.data() + (size_t) (t0 * v_row), vl, layer_v_offset(req.fa_idx) + t0 * v_row);
                    }
                    struct dense_miss_separate_ctx {
                        const impl *                     self;
                        const std::vector<stripe_task> * stripes;
                    };
                    dense_miss_separate_ctx ctx{ this, &stripes };
                    run_parallel(stripes.size(), worker_bounce, &ctx,
                        [](void * raw, size_t idx, aligned_buffer & bounce) {
                            auto * c = static_cast<dense_miss_separate_ctx *>(raw);
                            const auto & s = (*c->stripes)[idx];
                            c->self->read_slab_range(s.dst, s.len, s.off, bounce);
                        });
                }
            }
            if (idx_len > 0) {
                read_slab_range(slot.idx_buf.data(), idx_len, layer_idx_offset(req.fa_idx), worker_bounce);
            }
            out_bytes_read = cold_kv_bytes + idx_len;
            return;
        }

        if (o_direct_active_) {
            ensure_flushed_for_direct(req.fa_idx);
        }

        out_bytes_read = k_len + v_len + idx_len;

        if (interleaved_) {
            // If the active tail block is the trailing block, skip reading it from disk completely!
            const uint64_t n_blks_disk = (tb_hit_blk != UINT64_MAX && tb_hit_blk + 1u == n_blks_total)
                ? (n_blks_total - 1u)
                : n_blks_total;
            if (n_blks_disk > 0) {
                const uint64_t max_blks_per_task = std::max<uint64_t>(1u, (uint64_t) io_chunk_bytes_ / block_stride_bytes_);
                uint64_t n_tasks = (n_blks_disk + max_blks_per_task - 1u) / max_blks_per_task;
                // Ensure enough tasks to keep all I/O threads saturated even on smaller contexts
                if (io_threads_ > 1) {
                    n_tasks = std::max<uint64_t>(n_tasks, std::min<uint64_t>(n_blks_disk, io_threads_));
                }
                n_tasks = std::max<uint64_t>(1u, std::min<uint64_t>(n_tasks, n_blks_disk));

                struct dense_interleaved_ctx {
                    const impl *   self;
                    uint32_t       fa_idx;
                    uint32_t       n_tokens;
                    uint64_t       n_blks;
                    uint64_t       n_tasks;
                    staging_slot * slot;
                };
                dense_interleaved_ctx ctx{ this, req.fa_idx, req.n_tokens, n_blks_disk, n_tasks, &slot };
                run_parallel((size_t) n_tasks, worker_bounce, &ctx,
                    [](void * raw, size_t idx, aligned_buffer & bounce) {
                        auto * c = static_cast<dense_interleaved_ctx *>(raw);
                        const uint64_t b0 = ((uint64_t) idx * c->n_blks) / c->n_tasks;
                        const uint64_t b1 = (((uint64_t) idx + 1u) * c->n_blks) / c->n_tasks;
                        if (b1 > b0) {
                            c->self->read_interleaved_dense_blocks(c->fa_idx, b0, b1, c->n_tokens, *c->slot, bounce);
                        }
                    });
            }
            // Overlay authoritative RAM tail block (handles both trailing skip and mid-history dirty block).
            copy_tb_hit_into_slot();
            if (tb_hit_blk != UINT64_MAX && tb_hit_blk + 1u == n_blks_total) {
                const uint64_t tail_toks = (uint64_t) req.n_tokens - tb_hit_blk * B;
                const uint64_t tail_bytes = tail_toks * ((uint64_t) cfg_.k_row_bytes + (uint64_t) cfg_.v_row_bytes);
                out_bytes_read = (out_bytes_read > tail_bytes) ? (out_bytes_read - tail_bytes) : 0;
            }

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
            const impl *                     self;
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
        llama_configure_worker_thread("kv-pref", llama_worker_class::background_io);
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
            uint64_t bytes_read = 0;
            uint64_t cache_hits = 0;

            std::exception_ptr err;
            try {
                execute_dense_prefetch(req, slot, worker_bounce, bytes_read, cache_hits);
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
                    stats_.prefetch_bytes += bytes_read;
                    stats_.prefetch_io_us += dt_us;
                    stats_.qsa_cache_hits += cache_hits;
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
    bool      unlinked_               = false;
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
    size_t    kv_file_slab_bytes_     = 0;
    size_t    layer_stride_bytes_     = 0;
    uint64_t  total_file_bytes_       = 0;

    size_t    cache_block_k_bytes_    = 0;
    size_t    cache_block_v_bytes_    = 0;
    size_t    cache_block_bytes_      = 0;

    mutable std::mutex                                                             cache_mu_;
    size_t                                                                         qsa_cache_cap_bytes_  = 0;
    size_t                                                                         qsa_cache_max_blocks_ = 0;
    size_t                                                                         qsa_cache_bytes_      = 0;
    uint64_t                                                                       global_cache_gen_     = 0;
    std::vector<uint64_t>                                                          layer_cache_gen_;
    std::list<qsa_cache_entry>                                                     lru_list_;
    std::unordered_map<uint64_t, std::list<qsa_cache_entry>::iterator>             lru_map_;

    uint32_t              init_staging_cap_tokens_{ 0 };
    std::atomic<uint32_t> staging_cap_tokens_{ 0 };
    size_t    staging_k_slab_bytes_   = 0;
    size_t    staging_v_slab_bytes_   = 0;
    size_t    staging_idx_slab_bytes_ = 0;

    mutable std::atomic<uint64_t>                    buffered_write_gen_{ 0 };
    mutable std::atomic<uint64_t>                    flushed_gen_{ 0 };
    mutable std::atomic<uint64_t>                    fdatasync_calls_{ 0 };
    mutable std::atomic<uint64_t>                    pwrite_syscalls_{ 0 };
    mutable std::unique_ptr<std::atomic<uint64_t>[]> layer_dirty_gen_;
    mutable std::mutex                               flush_mu_;

    mutable std::deque<tail_block_cache>  tail_blocks_;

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

llama_qwen4_kv_streamer::llama_qwen4_kv_streamer(const config & cfg)
    : impl_(std::make_unique<impl>(cfg)) {}

llama_qwen4_kv_streamer::~llama_qwen4_kv_streamer() = default;

size_t              llama_qwen4_kv_streamer::staging_ram_bytes()       const { return impl_->staging_ram_bytes(); }
size_t              llama_qwen4_kv_streamer::staging_growth_peak_bytes(uint32_t tokens) const {
    return impl_->staging_growth_peak_bytes(tokens);
}
size_t              llama_qwen4_kv_streamer::full_resident_ram_bytes() const { return impl_->full_resident_ram_bytes(); }
size_t              llama_qwen4_kv_streamer::saved_ram_bytes()         const { return impl_->saved_ram_bytes(); }
const std::string & llama_qwen4_kv_streamer::backing_path()            const { return impl_->cfg_.backing_path; }
uint32_t            llama_qwen4_kv_streamer::n_fa_layers()             const { return impl_->cfg_.n_fa_layers; }
uint32_t            llama_qwen4_kv_streamer::n_ctx_max()               const { return impl_->cfg_.n_ctx_max; }
bool                llama_qwen4_kv_streamer::o_direct_active()         const { return impl_->o_direct_active_; }
bool                llama_qwen4_kv_streamer::interleaved_kv()          const { return impl_->interleaved_; }
uint32_t            llama_qwen4_kv_streamer::io_threads()              const { return impl_->io_threads_; }
uint32_t            llama_qwen4_kv_streamer::block_tokens()            const { return impl_->block_tokens_; }
size_t              llama_qwen4_kv_streamer::block_stride_bytes()      const { return impl_->block_stride_bytes_; }
uint32_t            llama_qwen4_kv_streamer::k_row_bytes()             const { return impl_->cfg_.k_row_bytes; }
uint32_t            llama_qwen4_kv_streamer::v_row_bytes()             const { return impl_->cfg_.v_row_bytes; }
size_t              llama_qwen4_kv_streamer::qsa_cache_bytes()         const { return impl_->qsa_cache_bytes(); }
size_t              llama_qwen4_kv_streamer::qsa_cache_capacity_bytes() const { return impl_->qsa_cache_capacity_bytes(); }
uint32_t            llama_qwen4_kv_streamer::staging_capacity_tokens() const { return impl_->staging_cap_tokens_.load(std::memory_order_acquire); }

void llama_qwen4_kv_streamer::set_qsa_cache_bytes(size_t max_bytes) {
    impl_->set_qsa_cache_bytes(max_bytes);
}

void llama_qwen4_kv_streamer::clear_qsa_cache() {
    impl_->clear_qsa_cache();
}

void llama_qwen4_kv_streamer::invalidate_tokens(uint32_t fa_idx, uint32_t pos_start, uint32_t n_tokens) {
    impl_->invalidate_tokens(fa_idx, pos_start, n_tokens);
}

void llama_qwen4_kv_streamer::invalidate_tokens_all_layers(uint32_t pos_start, uint32_t n_tokens) {
    impl_->invalidate_tokens_all_layers(pos_start, n_tokens);
}

void llama_qwen4_kv_streamer::invalidate_layer(uint32_t fa_idx) {
    impl_->invalidate_layer(fa_idx);
}

void llama_qwen4_kv_streamer::ensure_staging_capacity(uint32_t required_tokens) {
    impl_->ensure_staging_capacity(required_tokens);
}

void llama_qwen4_kv_streamer::write_tokens(
        uint32_t     fa_idx,
        uint32_t     pos_start,
        uint32_t     n_new,
        const void * k_src,
        const void * v_src,
        const void * idx_src) {
    impl_->write_tokens(fa_idx, pos_start, n_new, k_src, v_src, idx_src);
}

void llama_qwen4_kv_streamer::prefetch_layer_async(uint32_t fa_idx, uint32_t n_tokens) {
    impl_->prefetch_layer_async(fa_idx, n_tokens);
}

llama_qwen4_kv_streamer::layer_view llama_qwen4_kv_streamer::acquire_layer(uint32_t fa_idx, uint32_t n_tokens) {
    return impl_->acquire_layer(fa_idx, n_tokens);
}

llama_qwen4_kv_streamer::layer_view llama_qwen4_kv_streamer::gather_qsa_blocks(
        uint32_t         fa_idx,
        const uint32_t * block_ids,
        uint32_t         n_blocks,
        uint32_t         compress_ratio,
        uint32_t         tail_start,
        uint32_t         tail_tokens,
        uint32_t         slot_id,
        bool             allow_lru_insert) {
    return impl_->gather_qsa_blocks(
        fa_idx, block_ids, n_blocks, compress_ratio, tail_start, tail_tokens, slot_id, allow_lru_insert);
}

uint32_t llama_qwen4_kv_streamer::gather_qsa_blocks_direct(
        uint32_t         fa_idx,
        const uint32_t * block_ids,
        uint32_t         n_blocks,
        uint32_t         compress_ratio,
        uint32_t         tail_start,
        uint32_t         tail_tokens,
        void *           dst_k,
        size_t           dst_k_bytes,
        void *           dst_v,
        size_t           dst_v_bytes,
        uint32_t         slot_id,
        bool             allow_lru_insert) {
    return impl_->gather_qsa_blocks_direct(
        fa_idx, block_ids, n_blocks, compress_ratio, tail_start, tail_tokens,
        static_cast<uint8_t *>(dst_k), dst_k_bytes,
        static_cast<uint8_t *>(dst_v), dst_v_bytes,
        slot_id, allow_lru_insert);
}

void llama_qwen4_kv_streamer::flush_dirty_tail_blocks() {
    impl_->flush_dirty_tail_blocks();
}

llama_qwen4_kv_streamer::stats llama_qwen4_kv_streamer::get_stats() const {
    return impl_->get_stats();
}

void llama_qwen4_kv_streamer::reset_stats() {
    impl_->reset_stats();
}

void llama_qwen4_kv_streamer::invalidate_slots() {
    impl_->invalidate_slots();
}

void llama_qwen4_kv_streamer::reset_backing_storage() {
    impl_->reset_backing_storage();
}

#endif // defined(_WIN32)
