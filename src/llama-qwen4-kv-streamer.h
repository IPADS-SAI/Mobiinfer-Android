#pragma once

//
// Qwen4 Hybrid KV Cache + GDN State Footprint Math & Path-B 3:1 Pipelined KV Streamer
//
// Exploits Qwen4-35B-A3B's 3:1 GDN-to-FullAttn cadence (40 layers = 30 GDN + 10 Full-Attn at
// L = 3, 7, 11, ..., 39):
//   - A 2-slot double-buffered staging pool cuts resident Full-Attn KV RAM by 80% (10 -> 2 slots)
//     while a non-prime-pinned background I/O pool prefetches layer (fa_idx + 1) from a UFS
//     backing file during the 3 intervening GDN layers.
//   - For long contexts beyond Qwen4's QSA budget (n_kv > indexer_top_k), the QSA block-sparse
//     gather path reads only the selected <= 2048 tokens (O(1) I/O per layer at 16K..128K+).
//   - Parallel O_DIRECT + 64-token K/V block interleaving aligns every block to 4 KiB pages
//     with automatic buffered fallback on filesystems without O_DIRECT (e.g., tmpfs).
//

#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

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
    static constexpr size_t kDirectAlign       = 4096;
    static constexpr size_t kQsaCacheBytesAuto = ~size_t(0);

    struct config {
        uint32_t    n_fa_layers        = 10;
        uint32_t    n_ctx_max          = 16384;
        uint32_t    k_row_bytes        = 1024;  // e.g., 512 elems: 1024B (F16), 544B (Q8_0), 288B (Q4_0), 264B (TQ4_0), 200B (TQ3_0)
        uint32_t    v_row_bytes        = 1024;  // supports asymmetric K/V (e.g. K8V4, TQ4+TQ3, Q8+TQ4, Q8+TQ3)
        uint32_t    idx_row_bytes      = 256;   // 0 if indexer_k stays resident in HTP RAM
        uint32_t    n_slots            = 2;     // double-buffered staging slots (2 of 10 layers -> -80% KV RAM)
        uint32_t    staging_cap_tokens = 0;     // 0 = n_ctx_max; >0 bounds initial host staging RAM for paged KV
        std::string backing_path;
        // Parallel O_DIRECT & block-interleaving options (backward compatible defaults):
        uint32_t    n_io_threads       = 0;     // 0 = auto (LLAMA_KV_OFFLOAD_IO_THREADS or default 6)
        int         o_direct           = -1;    // -1 = auto (LLAMA_KV_OFFLOAD_O_DIRECT or probe-on), 0 = off, 1 = on
        int         interleave_kv      = -1;    // -1 = auto (LLAMA_KV_OFFLOAD_INTERLEAVE_KV or default on), 0 = split, 1 = interleaved
        uint32_t    block_tokens       = 64;    // tokens per interleaved K+V block (4 KiB-aligned on disk across F16/Q8_0/Q4_0/TQ4_0/TQ3_0)
        uint32_t    io_chunk_kb        = 0;     // 0 = auto (LLAMA_KV_OFFLOAD_CHUNK_KB or default 1024 KiB)
        // Bounded RAM LRU cache for hot 64-token QSA blocks (kQsaCacheBytesAuto = consult LLAMA_QWEN4_KV_QSA_CACHE_MB, default 0; 0 = disabled):
        size_t      qsa_block_cache_bytes = kQsaCacheBytesAuto;
        // Backing file lifecycle hygiene:
        //   unlink_on_open:  on POSIX, unlink backing_path immediately after opening fd + direct_fd
        //                    so even SIGKILL/LMKD leaves zero orphan multi-GB .bin files on flash.
        //   unlink_on_close: unlink backing_path on destructor / constructor unwind if not already unlinked.
        bool        unlink_on_open        = false;
        bool        unlink_on_close       = false;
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
        uint64_t qsa_cache_hits      = 0;
        uint64_t qsa_cache_misses    = 0;
        uint64_t qsa_cache_bytes     = 0; // live RAM bytes currently occupied by QSA hot-block LRU cache
        uint64_t qsa_cache_evictions = 0;
        uint64_t fdatasync_calls     = 0; // buffered->O_DIRECT flush barriers (0 on pure aligned O_DIRECT path)
        uint64_t pwrite_syscalls     = 0; // total pwrite() syscalls issued to backing file
    };

    explicit llama_qwen4_kv_streamer(const config & cfg);
    ~llama_qwen4_kv_streamer();

    llama_qwen4_kv_streamer(const llama_qwen4_kv_streamer &) = delete;
    llama_qwen4_kv_streamer & operator=(const llama_qwen4_kv_streamer &) = delete;

    // Exact RAM footprint of the staging pool vs full resident KV cache
    size_t staging_ram_bytes() const;
    size_t full_resident_ram_bytes() const;
    size_t saved_ram_bytes() const;

    const std::string & backing_path()    const;
    uint32_t            n_fa_layers()     const;
    uint32_t            n_ctx_max()       const;
    bool                o_direct_active() const;
    bool                interleaved_kv()  const;
    uint32_t            io_threads()      const;
    uint32_t            block_tokens()    const;
    size_t              block_stride_bytes() const;
    uint32_t            k_row_bytes()     const;
    uint32_t            v_row_bytes()     const;
    size_t              qsa_cache_bytes() const;
    size_t              qsa_cache_capacity_bytes() const;
    uint32_t            staging_capacity_tokens() const;

    // Dynamically adjust QSA hot-block cache RAM ceiling (0 = immediately evict & disable).
    void set_qsa_cache_bytes(size_t max_bytes);

    // Immediately drop and free all cached QSA blocks (live bytes -> 0) while retaining configured budget.
    void clear_qsa_cache();

    // Invalidate cached blocks overlapping [pos_start, pos_start + n_tokens) (e.g. truncation / seq_rm / rollback).
    void invalidate_tokens(uint32_t fa_idx, uint32_t pos_start, uint32_t n_tokens);
    void invalidate_tokens_all_layers(uint32_t pos_start, uint32_t n_tokens);
    void invalidate_layer(uint32_t fa_idx);

    // Grow host staging slots on demand when paged KV capacity expands.
    // Includes the temporary overlap of new and old slabs during resize.
    size_t staging_growth_peak_bytes(uint32_t required_tokens) const;
    void ensure_staging_capacity(uint32_t required_tokens);

    // Write contiguous token range [pos_start, pos_start + n_new) for full-attn layer `fa_idx`.
    void write_tokens(
            uint32_t     fa_idx,
            uint32_t     pos_start,
            uint32_t     n_new,
            const void * k_src,
            const void * v_src,
            const void * idx_src = nullptr);

    // Mode 1 (Dense 3:1 Async Prefetch): schedule background pread of `fa_idx` [0, n_tokens).
    void prefetch_layer_async(uint32_t fa_idx, uint32_t n_tokens);

    // Wait for `fa_idx` [0, n_tokens) to become dense-resident in its staging slot.
    layer_view acquire_layer(uint32_t fa_idx, uint32_t n_tokens);

    // Mode 2 (QSA Block-Sparse On-Demand Gather): gather selected blocks + optional tail.
    // allow_lru_insert: pass false for bulk prefill sweeps (u >= 32) so prefill does not thrash
    // the hot-block LRU while still serving hits; pass true for decode / speculative verify (B <= 16).
    layer_view gather_qsa_blocks(
            uint32_t         fa_idx,
            const uint32_t * block_ids,
            uint32_t         n_blocks,
            uint32_t         compress_ratio,
            uint32_t         tail_start,
            uint32_t         tail_tokens,
            uint32_t         slot_id = 0,
            bool             allow_lru_insert = true);

    // Mode 2b (QSA Direct Scatter): gather selected blocks + optional tail directly into
    // caller-owned row-major destination buffers indexed by token position [0, n_ctx_max),
    // bypassing host staging slabs and eliminating the second host-to-host memcpy.
    // Returns the total number of tokens scattered.
    uint32_t gather_qsa_blocks_direct(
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
            uint32_t         slot_id = 0,
            bool             allow_lru_insert = true);

    // Flush any dirty per-layer write-back tail blocks to backing storage.
    void  flush_dirty_tail_blocks();

    stats get_stats() const;
    void  reset_stats();
    void  invalidate_slots();
    // Invalidate slots + QSA cache, shrink host staging back to initial cap, and punch the
    // sparse backing file back to 0 allocated flash blocks while keeping fds open for reuse.
    void  reset_backing_storage();

private:
    struct impl;
    std::unique_ptr<impl> impl_;
};
