#pragma once

//
// Model-Agnostic KV Block Metadata Index (64-token blocks)
//
// Maintains incremental per-block (K_min, K_max, K_mean) envelopes per KV head
// for both Draft-side (DFlashSpine) and Target-side block-sparse decoding
// (e.g. Qwen3.5-MoE, MiniCPM5-MoE):
//
//   - Compact FP16 (outward-rounded so the Quest upper-bound theorem holds with
//     zero rounding violations!) or exact F32 closed-block metadata, plus an
//     F32 open tail block for exact O(1) per-token incremental updates.
//   - Exact rollback/truncation: O(1) rollback within the open tail block or on
//     block boundaries, plus partial-prefix retention & invalidation via
//     llama_kv_cache's edit_gen ring.
//   - Quest Upper-Bound Scoring:
//         score(q, B) = sum_i max(q_i * K_min_i, q_i * K_max_i)
//     provably never under-estimating max_{t in B} <q, K_t>, eliminating
//     Block-Mean needle cancellation inside 64-token blocks.
//   - Hybrid Envelope Scoring: alpha * Quest + (1 - alpha) * Mean.
//   - Rotated-Domain FWHT Query Alignment: in-place orthonormal Walsh-Hadamard
//     transform matching llama_kv_cache's ggml_gen_hadamard so rotated KV caches
//     (attn_rot_k_n > 0) preserve exact inner products and Quest upper bounds.
//

#include "ggml.h"
#include "llama.h"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

struct ggml_tensor;
class llama_kv_cache;

// Shared bounded, gap-coalescing KV row span fetcher for llama_kv_block_index and dspine-bm-sparse.
struct llama_kv_cell_span {
    int32_t             i0        = 0;
    int32_t             lo        = 0;
    bool                packed    = false;
    size_t              dma_calls = 0;
    size_t              dma_bytes = 0;
    std::vector<size_t> row_idx;

    const uint8_t * row_ptr(
            const std::vector<uint8_t> & raw_buf,
            const std::vector<int32_t> & cells_in,
            int32_t                      i,
            size_t                       row_nb) const {
        const size_t row_off = packed ? row_idx[(size_t) (i - i0)] : (size_t) (cells_in[(size_t) i] - lo);
        return raw_buf.data() + row_off * row_nb;
    }
};

// Cost-based gap coalescing threshold (128 KiB) and scratch buffer cap (512 KiB total =
// 384 KiB payload chunk + up to 128 KiB coalesced dead gaps) shared across KV block syncers.
static constexpr size_t LLAMA_KV_SPAN_SPLIT_GAP_BYTES = 128u * 1024u;
static constexpr size_t LLAMA_KV_SPAN_MAX_BUF_BYTES   = 512u * 1024u;
static constexpr size_t LLAMA_KV_SPAN_CHUNK_BYTES     = LLAMA_KV_SPAN_MAX_BUF_BYTES - LLAMA_KV_SPAN_SPLIT_GAP_BYTES;

llama_kv_cell_span llama_kv_fetch_cell_span(
        const ggml_tensor          * k_raw,
        int32_t                      kv_stream_off,
        const std::vector<int32_t> & cells_in,
        int32_t                      i0,
        int32_t                      i1,
        size_t                       row_nb,
        std::vector<uint8_t>       & raw_buf);

enum llama_kv_block_score_mode {
    LLAMA_KV_BLOCK_SCORE_MEAN   = 0, // Pure Block-Mean dot product: sum_i q_i * K_mean_i
    LLAMA_KV_BLOCK_SCORE_QUEST  = 1, // Quest upper-bound: sum_i max(q_i * K_min_i, q_i * K_max_i)
    LLAMA_KV_BLOCK_SCORE_HYBRID = 2, // Hybrid envelope: alpha * Quest + (1 - alpha) * Mean
};

enum llama_kv_block_agg_mode {
    LLAMA_KV_BLOCK_AGG_SOFTMAX = 0, // Per-Q-head softmax over blocks (+ optional sink/local anchors), summed across Q heads
    LLAMA_KV_BLOCK_AGG_SUM     = 1, // Sum of scaled scores across Q heads
    LLAMA_KV_BLOCK_AGG_MAX     = 2, // Max of scaled scores across Q heads
};

enum llama_kv_block_storage_dtype {
    LLAMA_KV_BLOCK_DTYPE_F16 = 0, // Compact outward-rounded FP16 closed blocks (half RAM/BW, exact upper bound)
    LLAMA_KV_BLOCK_DTYPE_F32 = 1, // Exact F32 closed blocks
};

struct llama_kv_block_index_config {
    int32_t                      block_size   = 64;    // tokens per block (64 aligns with 4 KiB UFS / QSA)
    int32_t                      n_head_kv    = 0;     // number of KV heads
    int32_t                      n_hd         = 0;     // head dimension per KV head (n_k_dim = n_head_kv * n_hd)
    int32_t                      attn_rot_k_n = 0;     // Hadamard block size (0 = unrotated, else power-of-2 dividing n_hd)
    llama_kv_block_storage_dtype dtype        = LLAMA_KV_BLOCK_DTYPE_F16;
    llama_kv_block_score_mode    score_mode   = LLAMA_KV_BLOCK_SCORE_QUEST;
    llama_kv_block_agg_mode      agg_mode     = LLAMA_KV_BLOCK_AGG_SOFTMAX;
    float                        hybrid_alpha = 0.85f; // Quest weight in HYBRID mode (clamped to [0, 1])
};

class llama_kv_block_index {
public:
    llama_kv_block_index() = default;
    explicit llama_kv_block_index(const llama_kv_block_index_config & cfg);

    // Configure (or reconfigure) index geometry and scoring options.
    // Clears existing blocks if geometry/dtype changed.
    void configure(const llama_kv_block_index_config & cfg);

    // Clear all indexed tokens and cached KV sync metadata (preserves config).
    void reset();

    const llama_kv_block_index_config & config() const { return cfg_; }
    int32_t n_k_dim()       const { return n_k_dim_; }
    int32_t block_size()    const { return cfg_.block_size; }
    int32_t n_full_blocks() const { return n_full_blocks_; }
    int32_t open_tokens()   const { return open_count_; }
    int32_t n_blocks()      const { return n_full_blocks_ + (open_count_ > 0 ? 1 : 0); }
    int32_t n_tokens()      const {
        return synced_mode_ ? cached_n_cells_ : (int32_t) token_cells_.size();
    }
    bool    is_synced_mode() const { return synced_mode_; }

    // Estimated RAM footprint of closed + open block metadata in bytes.
    size_t memory_bytes() const;

    // ── Static Math & Rotated-Domain Helpers ─────────────────────────────────

    // True iff rot_n is a valid power-of-2 Hadamard rotation block size dividing n_hd.
    static bool is_valid_rot_n(int32_t n_hd, int32_t rot_n);

    // Orthonormal in-place Sylvester Walsh-Hadamard transform (H_n, H_n^2 = I) applied
    // to each contiguous rot_n-element slice of data[0 .. n_dim).
    // Matches llama_kv_cache's ggml_gen_hadamard() and llama_mul_mat_hadamard() exactly.
    // Safe no-op when rot_n <= 1, not a power of 2, or n_dim is not divisible by rot_n.
    static void apply_fwht_inplace(float * data, int32_t n_dim, int32_t rot_n);

    // Outward-rounded FP32 -> FP16 conversions preserving the Quest envelope invariant:
    //   fp16(floor(k_min)) <= k_min <= k_t <= k_max <= fp16(ceil(k_max))
    static ggml_fp16_t fp32_to_fp16_floor(float x);
    static ggml_fp16_t fp32_to_fp16_ceil(float x);

    // Per-head unscaled scoring kernels (length n_hd).
    static float score_quest_f32 (const float * q, const float * k_min, const float * k_max, int32_t n_hd);
    static float score_quest_f16 (const float * q, const ggml_fp16_t * k_min, const ggml_fp16_t * k_max, int32_t n_hd);
    static float score_mean_f32  (const float * q, const float * k_mean, int32_t n_hd);
    static float score_mean_f16  (const float * q, const ggml_fp16_t * k_mean, int32_t n_hd);
    static float score_hybrid_f32(const float * q, const float * k_min, const float * k_max, const float * k_mean, int32_t n_hd, float alpha);
    static float score_hybrid_f16(const float * q, const ggml_fp16_t * k_min, const ggml_fp16_t * k_max, const ggml_fp16_t * k_mean, int32_t n_hd, float alpha);

    static float score_envelope_f32(
            const float             * q,
            const float             * k_min,
            const float             * k_max,
            const float             * k_mean,
            int32_t                   n_hd,
            llama_kv_block_score_mode mode,
            float                     hybrid_alpha = 0.85f);

    // ── Standalone Incremental Token API (O(1) append & exact rollback) ─────

    // Append one token's K vector [n_head_kv * n_hd] (in F32) at physical KV cell `cell_id`.
    // When the current open block reaches block_size, it is finalized and committed.
    bool append_token(int32_t cell_id, const float * k_f32, llama_pos pos = -1);

    // Batch append `n_tokens` contiguous K vectors [n_tokens, n_head_kv * n_hd].
    // Returns number of tokens successfully appended.
    int32_t append_tokens(
            const int32_t   * cell_ids,
            const float     * k_f32,
            int32_t           n_tokens,
            const llama_pos * positions = nullptr);

    // Truncate / roll back the index to at most `new_n_tokens` tokens.
    // - If `new_n_tokens` lies inside the open tail block or on a block boundary,
    //   rollback is 100% exact and returns `new_n_tokens`.
    // - If `new_n_tokens` falls strictly inside an earlier already-closed block `b`,
    //   retains all intact closed blocks [0 .. b) and returns `b * block_size` so the
    //   caller can re-append only the remaining `< block_size` tail tokens.
    int32_t truncate(int32_t new_n_tokens);

    // Truncate all tokens with recorded pos >= `pos_cut` (requires non-negative positions).
    // Returns the retained token count (same exact/block-boundary semantics as truncate()).
    int32_t truncate_to_pos(llama_pos pos_cut);

    // ── KV-Cache Synchronized API (edit_gen ring + partial prefix retention) ─

    // Synchronize middle blocks [k_sink .. N - w_loc), sink [0 .. k_sink), and local-64
    // window [max(0, N - block_size) .. N) directly from `tgt_kv->get_k_raw(tgt_lid)`.
    // Uses llama_kv_cache::has_edit_since() + storage_gen + clear_gen to achieve:
    //   - O(1) warm hit on decode & tail-only speculative verify rollbacks,
    //   - Partial prefix retention when mid-sequence suffix is truncated,
    //   - Conservative full rebuild on clear, context shift, or edit-ring overflow.
    bool sync_from_kv_cache(
            const llama_kv_cache       * tgt_kv,
            int32_t                      tgt_lid,
            llama_seq_id                 seq_id,
            int32_t                      kv_stream_off,
            const std::vector<int32_t> & cells_in,
            int32_t                      k_sink,
            int32_t                      w_loc,
            int32_t                      anc_pos = -1);

    // Diagnostics for KV-synced mode (useful for telemetry & unit tests).
    bool      last_sync_was_warm_hit()     const { return last_warm_hit_; }
    int32_t   last_sync_rebuilt_blocks()   const { return last_rebuilt_blks_; }
    size_t    last_sync_dma_calls()        const { return last_dma_calls_; }
    size_t    last_sync_dma_bytes()        const { return last_dma_bytes_; }
    uint64_t  cached_edit_gen()            const { return edit_gen_; }
    llama_pos cached_mid_hi_pos()          const { return cached_mid_hi_pos_; }
    const std::vector<float> & sink_min()  const { return sink_min_; }
    const std::vector<float> & sink_max()  const { return sink_max_; }
    const std::vector<float> & sink_mean() const { return sink_mean_; }
    const std::vector<float> & loc_min()   const { return loc_min_; }
    const std::vector<float> & loc_max()   const { return loc_max_; }
    const std::vector<float> & loc_mean()  const { return loc_mean_; }

    // ── Block Scoring & Top-K Selection API ──────────────────────────────────

    // Score a single block `b` (0 <= b < n_blocks()) for KV head `kh` against query head `qh`
    // (length n_hd, already rotated if attn_rot_k_n > 0). Returns unscaled score.
    float score_block_head(
            int32_t                   b,
            int32_t                   kh,
            const float             * qh,
            llama_kv_block_score_mode mode,
            float                     hybrid_alpha = 0.85f) const;

    // Score blocks [0 .. n_eval) for multi-head GQA query `q` ([n_q_heads * n_hd]).
    // When `q_already_rotated == false` and `cfg_.attn_rot_k_n > 0`, applies FWHT to a
    // temporary copy of `q` before scoring.
    bool score_blocks(
            const float             * q,
            int32_t                   n_q_heads,
            std::vector<float>      & out_scores,
            bool                      q_already_rotated = false,
            int32_t                   n_blocks_limit    = -1,
            const float             * sink_min_opt      = nullptr,
            const float             * sink_max_opt      = nullptr,
            const float             * sink_mean_opt     = nullptr,
            const float             * loc_min_opt       = nullptr,
            const float             * loc_max_opt       = nullptr,
            const float             * loc_mean_opt      = nullptr) const;

    // Model-agnostic Top-K block selection usable by both Draft and Target decoding.
    // Selects: first `k_sink` tokens + top middle blocks (filling up to `k_mid` tokens)
    //        + last `k_local` tokens, emitting physical KV cell slots in strictly
    //        ascending sequence order into `out_slots`.
    //
    // In KV-synced mode, middle blocks partition [cached_n_sink_, N - cached_w_loc_),
    // the cached sink envelope covers [0, cached_n_sink_), and the cached local envelope
    // covers [max(0, N - block_size), N). Narrowing `k_sink < cached_n_sink_` is always
    // supported via the cached sink envelope; narrowing `k_local < cached_w_loc_` is
    // supported when all uncovered local tokens lie within [N - block_size, N) (e.g.,
    // cached_w_loc_ <= block_size), and returns false if an unindexed gap
    // [N - cached_w_loc_, N - block_size) would be exposed (re-sync with w_loc <= k_local).
    //
    // Parameters:
    //   q                  : query tensor [n_q_heads * n_hd] (in F32)
    //   n_q_heads          : number of query heads (supports GQA: n_q_heads >= n_head_kv)
    //   n_blocks           : max candidate middle blocks to consider (<= 0 uses all)
    //   k_sink             : number of sink prefix tokens to keep unconditionally
    //   k_local            : number of recent local window tokens to keep unconditionally
    //   k_mid              : middle token budget filled by highest-scoring blocks
    //   out_slots          : output selected KV cell indices (ascending sequence order)
    //   q_already_rotated  : set true if caller already applied FWHT to `q`
    //   out_selected_blocks: optional output list of chosen block indices (ascending)
    bool select_top_blocks(
            const float          * q,
            int32_t                n_q_heads,
            int32_t                n_blocks,
            int32_t                k_sink,
            int32_t                k_local,
            int32_t                k_mid,
            std::vector<int32_t> & out_slots,
            bool                   q_already_rotated   = false,
            std::vector<int32_t> * out_selected_blocks = nullptr) const;

    // Convenience overload matching single-query / single-head or n_head_kv-head callers.
    bool select_top_blocks(
            const float          * q,
            int32_t                n_blocks,
            int32_t                k_sink,
            int32_t                k_local,
            int32_t                k_mid,
            std::vector<int32_t> & out_slots,
            bool                   q_already_rotated   = false,
            std::vector<int32_t> * out_selected_blocks = nullptr) const {
        return select_top_blocks(
                q, cfg_.n_head_kv, n_blocks, k_sink, k_local, k_mid,
                out_slots, q_already_rotated, out_selected_blocks);
    }

    // Export block envelope to F32 (for inspection / debugging / testing).
    bool get_block_envelope_f32(
            int32_t              b,
            std::vector<float> & out_min,
            std::vector<float> & out_max,
            std::vector<float> & out_mean) const;

private:
    bool score_blocks_impl(
            const float             * q,
            int32_t                   n_q_heads,
            std::vector<float>      & out_scores,
            bool                      q_already_rotated,
            int32_t                   n_blocks_limit,
            const float             * sink_min_opt,
            const float             * sink_max_opt,
            const float             * sink_mean_opt,
            const float             * loc_min_opt,
            const float             * loc_max_opt,
            const float             * loc_mean_opt,
            float                   * out_sink_score,
            float                   * out_loc_score) const;
    void commit_open_block(int32_t first_cell, llama_pos max_pos);
    void shrink_full_blocks(int32_t new_n_full);
    void recompute_open_envelope_from_buffer();

    llama_kv_block_index_config cfg_;
    int32_t                     n_k_dim_       = 0;
    int32_t                     n_full_blocks_ = 0;

    // Closed full-block metadata (SoA for cache-friendly scoring & O(1) truncation).
    std::vector<ggml_fp16_t> blk_min_f16_;
    std::vector<ggml_fp16_t> blk_max_f16_;
    std::vector<ggml_fp16_t> blk_mean_f16_;

    std::vector<float>       blk_min_f32_;
    std::vector<float>       blk_max_f32_;
    std::vector<float>       blk_mean_f32_;

    std::vector<int32_t>     blk_cell0_;
    std::vector<uint64_t>    blk_cells_hash_;
    std::vector<llama_pos>   blk_max_pos_;

    // Open/tail partial block (< block_size tokens), always F32 for exact O(1) append.
    int32_t                  open_count_   = 0;
    int32_t                  open_cell0_   = -1;
    llama_pos                open_max_pos_ = -1;
    std::vector<float>       open_min_;
    std::vector<float>       open_max_;
    std::vector<float>       open_sum_;
    std::vector<float>       open_mean_;
    std::vector<float>       open_tokens_k_; // [open_count_ * n_k_dim_] for exact rollback inside open block

    // Standalone per-token cell/pos table (populated by append_token / append_tokens).
    std::vector<int32_t>     token_cells_;
    std::vector<llama_pos>   token_pos_;

    // KV-cache synchronized state (populated by sync_from_kv_cache).
    bool                     synced_mode_        = false;
    const llama_kv_cache   * tgt_kv_             = nullptr;
    ggml_type                k_type_             = GGML_TYPE_COUNT;
    llama_seq_id             seq_id_             = -1;
    uint64_t                 kv_gen_             = 0;
    uint64_t                 clear_gen_          = 0;
    uint64_t                 edit_gen_           = 0;
    llama_pos                cached_sink_hi_pos_ = -1;
    llama_pos                cached_mid_hi_pos_  = -1;
    int32_t                  tgt_lid_            = -1;
    int32_t                  stream_off_         = 0;
    int32_t                  cached_n_cells_     = 0;
    int32_t                  cached_n_sink_      = 0;
    int32_t                  cached_w_loc_       = 0;
    int32_t                  sink_cell0_         = -1;
    int32_t                  sink_cell_last_     = -1;
    uint64_t                 sink_cells_hash_    = 0;
    bool                     cached_has_shift_   = false;
    std::vector<int32_t>     synced_cells_;      // snapshot of cells_in for select_top_blocks()
    std::vector<float>       sink_min_;
    std::vector<float>       sink_max_;
    std::vector<float>       sink_mean_;
    std::vector<float>       loc_min_;
    std::vector<float>       loc_max_;
    std::vector<float>       loc_mean_;
    std::vector<uint8_t>     raw_k_buf_;
    std::vector<float>       deq_k_buf_;

    bool                     last_warm_hit_     = false;
    int32_t                  last_rebuilt_blks_ = 0;
    size_t                   last_dma_calls_    = 0;
    size_t                   last_dma_bytes_    = 0;
};
