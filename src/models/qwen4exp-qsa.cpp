#include "models.h"
#include "llama-memory-hybrid-idx.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

// Check whether single-sequence causal QSA can use compact delta-scattered masks
// (O(n_kv + n_tps^2) inputs instead of monolithic O(n_kv * n_tps) F16 kq_mask and F32 bias)
// so dynamic compute scratch stays <= 320 MiB through 1M context without shrinking MoE ubatch.
static bool qsa_can_use_compact_mask(
        const llama_memory_hybrid_idx_context * mctx_hyb,
        const llama_ubatch &                    ubatch,
        int64_t                                 n_kv,
        int64_t                                 r,
        int64_t                                 n_stream,
        bool                                    blk_bias,
        bool                                    tree_dirty,
        bool                                    has_swa) {
    if (!blk_bias || tree_dirty || has_swa || n_stream != 1 || r <= 0 || n_kv <= 0) {
        return false;
    }
    const int64_t n_tps = (int64_t) ubatch.n_tokens / n_stream;
    // Keep <= 32K @ u1024 and <= 1M @ u1..u16 on the zero-overhead standard path,
    // while switching > 32M pairs (or >= 32M pairs above 256K, e.g. 1M @ u32) to
    // compact delta-scattered masks so monolithic kq_mask + bias never blow scratch.
    const int64_t compact_pair_threshold = 32LL * 1024LL * 1024LL;
    if (n_tps <= 16 ||
        (n_kv * n_tps < compact_pair_threshold) ||
        (n_kv * n_tps == compact_pair_threshold && n_kv <= 262144)) {
        return false;
    }
    if (ubatch.n_seqs_unq != 1 || ubatch.pos == nullptr || ubatch.seq_id == nullptr || ubatch.n_seq_id == nullptr) {
        return false;
    }
    if (ubatch.n_seq_id[0] != 1 || ubatch.seq_id[0] == nullptr) {
        return false;
    }
    const llama_seq_id seq0 = ubatch.seq_id[0][0];
    if (ubatch.equal_seqs()) {
        if (ubatch.n_seqs != 1) {
            return false;
        }
    } else {
        for (int64_t i = 0; i < n_tps; ++i) {
            if (ubatch.n_seq_id[i] != 1 || ubatch.seq_id[i] == nullptr || ubatch.seq_id[i][0] != seq0) {
                return false;
            }
        }
    }

    llama_pos p_min = ubatch.pos[0];
    llama_pos p_max = ubatch.pos[0];
    for (int64_t i = 1; i < n_tps; ++i) {
        if (ubatch.pos[i] < p_min) p_min = ubatch.pos[i];
        if (ubatch.pos[i] > p_max) p_max = ubatch.pos[i];
    }
    if (p_min < 0 || (int64_t) p_max - (int64_t) p_min >= n_tps) {
        return false;
    }

    const auto * attn_ctx = mctx_hyb ? mctx_hyb->get_attn() : nullptr;
    const auto * idx_ctx  = mctx_hyb ? mctx_hyb->get_idx()  : nullptr;
    if (!attn_ctx || !idx_ctx || !attn_ctx->get_kv() || !idx_ctx->get_kv()) {
        return false;
    }

    const auto & attn_cells = attn_ctx->get_kv()->get_cells(seq0);
    const int64_t n_check = std::min<int64_t>(n_kv, (int64_t) attn_cells.size());
    int64_t u_cnt = 0;
    for (int64_t j = 0; j < n_check; ++j) {
        if (!attn_cells.is_empty(j) && attn_cells.seq_has(j, seq0)) {
            const llama_pos p = attn_cells.pos_get(j);
            if (p >= p_min && p <= p_max) {
                ++u_cnt;
                if (u_cnt > n_tps) {
                    return false;
                }
            }
        }
    }

    const int64_t b_min = ((int64_t) p_min + 1) / r;
    const int64_t b_max = ((int64_t) p_max + 1) / r;
    const int64_t m_blk = (n_tps + r - 1) / r + 1;
    if (b_max - b_min > m_blk) {
        return false;
    }

    return true;
}

// Block-level QSA top-k selects k_blk = ceil(width / r) + 1 blocks directly on [n_blocks, s_len]
// (4x smaller than [n_kv, s_len]), sorts those k_blk block IDs descending, expands them through
// blk_cells [r, n_blocks], and picks exact `width` cells via pick_idx — 100% lossless across all
// t_rem in [0, r-1] whenever all cells in [0, n_kv) belong to seq0 with unique synced attn/idx
// positions, at least k_blk complete blocks precede b_min, and each query's partial tail block
// has no missing slots.
static bool qsa_can_use_block_topk(
        const llama_memory_hybrid_idx_context * mctx_hyb,
        const llama_ubatch &                    ubatch,
        int64_t                                 n_kv,
        int64_t                                 r,
        int64_t                                 width,
        int64_t                                 n_stream,
        bool                                    blk_bias,
        bool                                    tree_dirty,
        bool                                    has_swa,
        bool                                    block_topk_enabled) {
    if (!block_topk_enabled) {
        return false;
    }
    if (!blk_bias || tree_dirty || has_swa || n_stream != 1 || r <= 1 || r > 8 || n_kv <= 0 || width <= 0) {
        return false;
    }
    const int64_t n_blocks = (n_kv + r - 1) / r;
    const int64_t k_blk    = (width + r - 1) / r + 1;
    if (n_blocks < k_blk) {
        return false;
    }

    const int64_t n_tps = (int64_t) ubatch.n_tokens / n_stream;
    if (n_tps <= 0 || ubatch.n_seqs_unq != 1 ||
        ubatch.pos == nullptr || ubatch.seq_id == nullptr || ubatch.n_seq_id == nullptr ||
        ubatch.n_seq_id[0] != 1 || ubatch.seq_id[0] == nullptr) {
        return false;
    }
    const llama_seq_id seq0 = ubatch.seq_id[0][0];
    if (ubatch.equal_seqs()) {
        if (ubatch.n_seqs != 1) {
            return false;
        }
    } else {
        for (int64_t i = 0; i < n_tps; ++i) {
            if (ubatch.n_seq_id[i] != 1 || ubatch.seq_id[i] == nullptr || ubatch.seq_id[i][0] != seq0) {
                return false;
            }
        }
    }

    const bool is_pos_2d = ubatch.is_pos_2d();
    llama_pos p_min = ubatch.pos[0];
    for (int64_t i = 0; i < n_tps; ++i) {
        const llama_pos p1 = ubatch.pos[i];
        if (p1 < 0) {
            return false;
        }
        if (is_pos_2d) {
            // Pure-text M-RoPE (n_pos == 4) broadcasts pos[i] across (t, y, x) sections.
            // True 2D image/video tokens have divergent y/x coordinates and require the full 2D kq_mask.
            const llama_pos p1_y = ubatch.pos[i + n_tps];
            const llama_pos p1_x = ubatch.pos[i + 2 * n_tps];
            if (p1_y != p1 || p1_x != p1) {
                return false;
            }
        }
        if (p1 < p_min) {
            p_min = p1;
        }
    }
    const int64_t b_min = ((int64_t) p_min + 1) / r;
    if (b_min < k_blk) {
        return false;
    }

    const auto * attn_ctx = mctx_hyb ? mctx_hyb->get_attn() : nullptr;
    const auto * idx_ctx  = mctx_hyb ? mctx_hyb->get_idx()  : nullptr;
    if (!attn_ctx || !idx_ctx || !attn_ctx->get_kv() || !idx_ctx->get_kv()) {
        return false;
    }

    const auto & attn_cells = attn_ctx->get_kv()->get_cells(seq0);
    const auto & idx_cells  = idx_ctx->get_kv()->get_cells(seq0);
    if ((int64_t) attn_cells.size() < n_kv || (int64_t) idx_cells.size() < n_kv) {
        return false;
    }

    const uint8_t full_mask = (uint8_t) ((1u << r) - 1u);
    // Fast-path: blocks [0, prefix_blks) are already verified dense-identity across both
    // attn_cells and idx_cells for seq0 (pos_attn(j) == pos_idx(j) == j, !empty, sole seq0),
    // so steady-state decode only scans the trailing O(ubatch) cells in [prefix_cells, used_p1).
    const int64_t prefix_blks  = std::min<int64_t>(
            n_blocks, mctx_hyb->get_qsa_identity_prefix_blks(seq0, (uint32_t) r, n_kv));
    const int64_t prefix_cells = prefix_blks * r;
    const int64_t tail_blocks  = n_blocks - prefix_blks;
    const int64_t used_p1      = std::min<int64_t>(
            n_kv, (int64_t) std::max(attn_cells.used_max_p1(), idx_cells.used_max_p1()));

    auto & tail_slot_mask = mctx_hyb->scratch_qsa_topk_slot_mask();
    tail_slot_mask.assign((size_t) tail_blocks, 0u);
    for (int64_t j = prefix_cells; j < used_p1; ++j) {
        const bool a_empty = attn_cells.is_empty(j);
        const bool i_empty = idx_cells.is_empty(j);
        if (a_empty != i_empty) {
            return false;
        }
        if (a_empty) {
            continue;
        }
        if (!attn_cells.seq_has(j, seq0)) {
            return false;
        }
        const llama_pos pa = attn_cells.pos_get(j);
        const llama_pos pi = idx_cells.pos_get(j);
        if (pa != pi || pa < 0) {
            return false;
        }
        const int64_t b = (int64_t) pa / r;
        if (b < prefix_blks || b >= n_blocks) {
            // b < prefix_blks collides with an already-full identity prefix block.
            return false;
        }
        const size_t  tb  = (size_t) (b - prefix_blks);
        const uint8_t bit = (uint8_t) (1u << ((int64_t) pa % r));
        if (tail_slot_mask[tb] & bit) {
            return false;
        }
        if (is_pos_2d && pa >= p_min && attn_cells.ext_get((uint32_t) j).is_2d_gt(pa, pa)) {
            return false;
        }
        tail_slot_mask[tb] |= bit;
    }

    const int64_t b_min_clamped = std::min<int64_t>(b_min, n_blocks);
    int64_t n_complete_before_bmin = std::min<int64_t>(b_min_clamped, prefix_blks);
    for (int64_t b = prefix_blks; b < b_min_clamped; ++b) {
        if (tail_slot_mask[(size_t) (b - prefix_blks)] == full_mask) {
            ++n_complete_before_bmin;
        }
    }
    if (n_complete_before_bmin < k_blk) {
        return false;
    }

    for (int64_t i = 0; i < n_tps; ++i) {
        const int64_t p1     = (int64_t) ubatch.pos[i];
        if (is_pos_2d && p1 < prefix_cells &&
            !attn_cells.is_empty((uint32_t) p1) &&
            attn_cells.ext_get((uint32_t) p1).is_2d_gt((llama_pos) p1, (llama_pos) p1)) {
            return false;
        }
        const int64_t b_tail = (p1 + 1) / r;
        const int64_t t_rem  = (p1 + 1) % r;
        if (t_rem > 0) {
            if (b_tail >= n_blocks) {
                return false;
            }
            if (b_tail >= prefix_blks) {
                const uint8_t need_mask = (uint8_t) ((1u << t_rem) - 1u);
                if ((tail_slot_mask[(size_t) (b_tail - prefix_blks)] & need_mask) != need_mask) {
                    return false;
                }
            }
        }
    }

    return true;
}

// QSA attends to a budget of whole blocks of compress_ratio tokens, plus the incomplete tail
// one mean-pooled indexer key scores each block; set_input resolves the cache layout
class llama_model_qwen4exp::llm_graph_input_qsa : public llm_graph_input_i {
public:
    llm_graph_input_qsa(
            const llama_memory_hybrid_idx_context * mctx,
            uint32_t ratio,
            bool     blk_bias,
            int64_t  dense_limit   = 0,
            bool     compact_mask  = false,
            bool     has_swa       = false,
            bool     use_blk_cache = false,
            int64_t  upd_n_blocks  = 0,
            bool     block_topk    = false,
            int64_t  n_kv_in       = 0,
            int64_t  width_in      = 0) :
        mctx(mctx), ratio(ratio), blk_bias(blk_bias), dense_limit(dense_limit),
        compact_mask(compact_mask), has_swa(has_swa),
        use_blk_cache(use_blk_cache), upd_n_blocks(upd_n_blocks),
        block_topk(block_topk), n_kv_val(n_kv_in), width_val(width_in) {}
    virtual ~llm_graph_input_qsa() = default;

    void set_input(const llama_ubatch * ubatch) override {
        mctx->get_idx()->set_input_k_idxs(k_idxs, ubatch);
        if (dense_limit > 0) {
            return;
        }
        if (block_topk) {
            GGML_ASSERT(blk_cells != nullptr && ggml_backend_buffer_is_host(blk_cells->buffer));
            GGML_ASSERT(pick_idx  != nullptr && ggml_backend_buffer_is_host(pick_idx->buffer));
            if (zero_f32 != nullptr && zero_f32->buffer != nullptr) {
                GGML_ASSERT(ggml_backend_buffer_is_host(zero_f32->buffer));
                *(float *) zero_f32->data = 0.0f;
            }

            const int64_t n_kv     = n_kv_val;
            const int64_t r        = (int64_t) ratio;
            const int64_t n_blocks = (n_kv + r - 1) / r;
            const int64_t n_tps    = (int64_t) ubatch->n_tokens;
            const int64_t width    = width_val;
            const llama_seq_id seq0 = ubatch->seq_id[0][0];

            int32_t * dst_blk_cells = (int32_t *) blk_cells->data;
            int32_t * dst_blk_pos   = blk_pos != nullptr ? (int32_t *) blk_pos->data : nullptr;
            int32_t * dst_pick_idx  = (int32_t *) pick_idx->data;

            if (dst_blk_pos != nullptr) {
                for (int64_t sec = 0; sec < 4; ++sec) {
                    for (int64_t b = 0; b < n_blocks; ++b) {
                        dst_blk_pos[sec * n_blocks + b] = (int32_t) (b * r);
                    }
                }
            }

            const auto & idx_cells = mctx->get_idx()->get_kv()->get_cells(seq0);
            const int64_t idx_used_p1 = std::min<int64_t>(n_kv, (int64_t) idx_cells.used_max_p1());
            int64_t prefix_blks = std::min<int64_t>(
                    n_blocks, mctx->get_qsa_identity_prefix_blks(seq0, ratio, n_kv));
            auto & tail_filled = mctx->scratch_qsa_input_filled();

            bool oor = false;
            bool need_full_scan = (prefix_blks == 0);
            if (!need_full_scan) {
                const int64_t prefix_cells = prefix_blks * r;
                std::memcpy(dst_blk_cells, mctx->get_qsa_identity_iota((uint32_t) prefix_cells),
                        (size_t) prefix_cells * sizeof(int32_t));
                if (r * n_blocks > prefix_cells) {
                    std::memset(dst_blk_cells + prefix_cells, 0,
                            (size_t) (r * n_blocks - prefix_cells) * sizeof(int32_t));
                }
                tail_filled.assign((size_t) (n_blocks - prefix_blks), 0);
                for (int64_t j = prefix_cells; j < idx_used_p1; ++j) {
                    if (idx_cells.is_empty(j)) {
                        continue;
                    }
                    const llama_pos p = idx_cells.pos_get(j);
                    const int64_t   b = (int64_t) p / r;
                    if (b >= n_blocks) {
                        oor = true;
                        continue;
                    }
                    if (b < prefix_blks) {
                        need_full_scan = true;
                        break;
                    }
                    dst_blk_cells[b * r + ((int64_t) p % r)] = (int32_t) j;
                    tail_filled[(size_t) (b - prefix_blks)]++;
                }
            }
            if (need_full_scan) {
                prefix_blks = 0;
                oor = false;
                tail_filled.assign((size_t) n_blocks, 0);
                std::memset(dst_blk_cells, 0, (size_t) (r * n_blocks) * sizeof(int32_t));
                for (int64_t j = 0; j < idx_used_p1; ++j) {
                    if (idx_cells.is_empty(j)) {
                        continue;
                    }
                    const llama_pos p = idx_cells.pos_get(j);
                    const int64_t   b = (int64_t) p / r;
                    if (b >= n_blocks) {
                        oor = true;
                        continue;
                    }
                    dst_blk_cells[b * r + ((int64_t) p % r)] = (int32_t) j;
                    tail_filled[(size_t) b]++;
                }
            }
            GGML_ASSERT(!oor && "qsa: cell position runs past the cell window");

            auto blk_is_complete = [&](int64_t b) -> bool {
                return b < prefix_blks || tail_filled[(size_t) (b - prefix_blks)] == r;
            };

            if (use_blk_cache && upd_n_blocks > 0) {
                mctx->set_input_qsa_upd(upd_blk_cells, upd_blk_pos, upd_blk_idxs, ratio);
            }

            // Per-query exact pick indices into cand_cells [k_blk * r] (ordered: b_tail first if t_rem > 0).
            for (int64_t i = 0; i < n_tps; ++i) {
                const int64_t t_rem = ((int64_t) ubatch->pos[i] + 1) % r;
                int32_t * prow = dst_pick_idx + i * width;
                if (t_rem == 0) {
                    for (int64_t k = 0; k < width; ++k) {
                        prow[k] = (int32_t) k;
                    }
                } else {
                    const int64_t skip = r - t_rem;
                    for (int64_t k = 0; k < t_rem; ++k) {
                        prow[k] = (int32_t) k;
                    }
                    for (int64_t k = t_rem; k < width; ++k) {
                        prow[k] = (int32_t) (k + skip);
                    }
                }
            }

            if (!compact_mask) {
                GGML_ASSERT(bias != nullptr && ggml_backend_buffer_is_host(bias->buffer));
                float * dst_bias = (float *) bias->data;
                for (int64_t i = 0; i < n_tps; ++i) {
                    const int64_t b_tail = ((int64_t) ubatch->pos[i] + 1) / r;
                    const int64_t t_rem  = ((int64_t) ubatch->pos[i] + 1) % r;
                    float * brow = dst_bias + i * n_blocks;
                    const int64_t b_lim  = std::min<int64_t>(b_tail, n_blocks);
                    const int64_t b_zero = std::min<int64_t>(b_lim, prefix_blks);
                    if (b_zero > 0) {
                        std::memset(brow, 0, (size_t) b_zero * sizeof(float));
                    }
                    for (int64_t b = b_zero; b < b_lim; ++b) {
                        brow[b] = blk_is_complete(b) ? 0.0f : -INFINITY;
                    }
                    if (b_tail < n_blocks) {
                        brow[b_tail] = t_rem > 0 ? 1e9f : -INFINITY;
                        for (int64_t b = b_tail + 1; b < n_blocks; ++b) {
                            brow[b] = -INFINITY;
                        }
                    }
                }
                return;
            }

            // Compact block-level causal bias + resident all-zero mask row for Pass 2.
            GGML_ASSERT(zero_mask_row != nullptr && ggml_backend_buffer_is_host(zero_mask_row->buffer));
            std::memset(zero_mask_row->data, 0, ggml_nbytes(zero_mask_row));

            const int64_t m_blk = u_blk_idxs->ne[0];
            float   * dst_base_blk_bias = (float   *) base_blk_bias->data;
            int32_t * dst_u_blk_idxs    = (int32_t *) u_blk_idxs->data;
            float   * dst_u_blk_vals    = (float   *) u_blk_vals->data;

            llama_pos p_min = ubatch->pos[0];
            llama_pos p_max = ubatch->pos[0];
            for (int64_t i = 1; i < n_tps; ++i) {
                if (ubatch->pos[i] < p_min) p_min = ubatch->pos[i];
                if (ubatch->pos[i] > p_max) p_max = ubatch->pos[i];
            }

            const int64_t b_min      = ((int64_t) p_min + 1) / r;
            const int64_t b_end_excl = std::min<int64_t>(((int64_t) p_max + 1) / r + 1, n_blocks);
            const int64_t b_zero     = std::min<int64_t>({ b_min, prefix_blks, n_blocks });
            if (b_zero > 0) {
                std::memset(dst_base_blk_bias, 0, (size_t) b_zero * sizeof(float));
            }
            for (int64_t b = b_zero; b < n_blocks; ++b) {
                dst_base_blk_bias[b] = (b < b_min && blk_is_complete(b)) ? 0.0f : -INFINITY;
            }

            const int64_t n_delta_blk = std::max<int64_t>(0, b_end_excl - b_min);
            if (n_delta_blk == 0) {
                for (int64_t d = 0; d < m_blk; ++d) {
                    dst_u_blk_idxs[d] = 0;
                }
                const float b0_val = dst_base_blk_bias[0];
                for (int64_t i = 0; i < n_tps; ++i) {
                    float * row = dst_u_blk_vals + i * m_blk;
                    for (int64_t d = 0; d < m_blk; ++d) {
                        row[d] = b0_val;
                    }
                }
            } else {
                GGML_ASSERT(n_delta_blk <= m_blk);
                for (int64_t d = 0; d < m_blk; ++d) {
                    dst_u_blk_idxs[d] = (int32_t) (b_min + std::min<int64_t>(d, n_delta_blk - 1));
                }
                for (int64_t i = 0; i < n_tps; ++i) {
                    const int64_t b_tail = ((int64_t) ubatch->pos[i] + 1) / r;
                    const int64_t t_rem  = ((int64_t) ubatch->pos[i] + 1) % r;
                    float * row = dst_u_blk_vals + i * m_blk;
                    for (int64_t d = 0; d < m_blk; ++d) {
                        const int64_t b = dst_u_blk_idxs[d];
                        if (b < b_tail) {
                            row[d] = blk_is_complete(b) ? 0.0f : -INFINITY;
                        } else if (b == b_tail && t_rem > 0) {
                            row[d] = 1e9f;
                        } else {
                            row[d] = -INFINITY;
                        }
                    }
                }
            }
            return;
        }
        if (!compact_mask) {
            if (zero_f32 != nullptr && zero_f32->buffer != nullptr) {
                GGML_ASSERT(ggml_backend_buffer_is_host(zero_f32->buffer));
                *(float *) zero_f32->data = 0.0f;
            }
            mctx->set_input_qsa(cell_blk, blk_cells, blk_pos, bias, ubatch, ratio, blk_bias,
                    dirty_blk_cells, dirty_blk_pos, dirty_bias);
            if (use_blk_cache && upd_n_blocks > 0) {
                mctx->set_input_qsa_upd(upd_blk_cells, upd_blk_pos, upd_blk_idxs, ratio);
            }
            return;
        }

        // Compact delta-scattered inputs: 100% bit-identical to set_input_qsa + set_input_kq_mask
        // while shrinking persistent mask/bias memory from O(n_kv * n_tps) to O(n_kv + n_tps^2).
        GGML_ASSERT(ggml_backend_buffer_is_host(cell_blk->buffer));
        GGML_ASSERT(ggml_backend_buffer_is_host(base_mask->buffer));
        if (zero_f32 != nullptr && zero_f32->buffer != nullptr) {
            GGML_ASSERT(ggml_backend_buffer_is_host(zero_f32->buffer));
            *(float *) zero_f32->data = 0.0f;
        }

        const int64_t n_kv     = cell_blk->ne[0];
        const int64_t r        = (int64_t) ratio;
        const int64_t n_blocks = (n_kv + r - 1) / r;
        const int64_t n_tps    = (int64_t) ubatch->n_tokens;
        const int64_t m_blk    = u_blk_idxs->ne[0];
        const llama_seq_id seq0 = ubatch->seq_id[0][0];

        int32_t * dst_cell_blk      = (int32_t *) cell_blk->data;
        int32_t * dst_blk_cells     = blk_cells != nullptr ? (int32_t *) blk_cells->data : nullptr;
        int32_t * dst_blk_pos       = blk_pos   != nullptr ? (int32_t *) blk_pos->data   : nullptr;
        float   * dst_base_blk_bias = (float   *) base_blk_bias->data;
        int32_t * dst_u_blk_idxs    = (int32_t *) u_blk_idxs->data;
        float   * dst_u_blk_vals    = (float   *) u_blk_vals->data;
        int32_t * dst_u_mask_idxs   = (int32_t *) u_mask_idxs->data;

        if (dst_blk_pos != nullptr) {
            for (int64_t sec = 0; sec < 4; ++sec) {
                for (int64_t b = 0; b < n_blocks; ++b) {
                    dst_blk_pos[sec * n_blocks + b] = (int32_t) (b * r);
                }
            }
        }

        llama_pos p_min = ubatch->pos[0];
        llama_pos p_max = ubatch->pos[0];
        for (int64_t i = 1; i < n_tps; ++i) {
            if (ubatch->pos[i] < p_min) p_min = ubatch->pos[i];
            if (ubatch->pos[i] > p_max) p_max = ubatch->pos[i];
        }

        // 1. Indexer block mapping + compact block bias (mirrors llama-memory-hybrid-idx.cpp:502-620).
        const auto & idx_cells = mctx->get_idx()->get_kv()->get_cells(seq0);
        std::vector<int32_t> blk_of((size_t) n_kv, -1);
        std::vector<int32_t> filled((size_t) n_blocks, 0);
        if (dst_blk_cells != nullptr) {
            std::fill(dst_blk_cells, dst_blk_cells + r * n_blocks, 0);
        }

        bool oor = false;
        for (int64_t j = 0; j < n_kv; ++j) {
            if (idx_cells.is_empty(j)) {
                continue;
            }
            const llama_pos p = idx_cells.pos_get(j);
            const int64_t   b = (int64_t) p / r;
            if (b >= n_blocks) {
                oor = true;
                continue;
            }
            blk_of[(size_t) j] = (int32_t) b;
            if (dst_blk_cells != nullptr) {
                dst_blk_cells[b * r + ((int64_t) p % r)] = (int32_t) j;
            }
            filled[(size_t) b]++;
        }
        GGML_ASSERT(!oor && "qsa: cell position runs past the cell window");

        for (int64_t j = 0; j < n_kv; ++j) {
            dst_cell_blk[j] = blk_of[(size_t) j] < 0 ? 0 : blk_of[(size_t) j];
        }

        if (use_blk_cache && upd_n_blocks > 0) {
            mctx->set_input_qsa_upd(upd_blk_cells, upd_blk_pos, upd_blk_idxs, ratio);
        }

        const int64_t b_min       = ((int64_t) p_min + 1) / r;
        const int64_t b_max_clamp = std::min<int64_t>(((int64_t) p_max + 1) / r, n_blocks);
        for (int64_t b = 0; b < n_blocks; ++b) {
            dst_base_blk_bias[b] = (b >= b_min) ? 1e9f : (filled[(size_t) b] < r ? -INFINITY : 0.0f);
        }

        const int64_t n_delta_blk = std::max<int64_t>(0, b_max_clamp - b_min);
        if (n_delta_blk == 0) {
            for (int64_t d = 0; d < m_blk; ++d) {
                dst_u_blk_idxs[d] = 0;
            }
            const float b0_val = dst_base_blk_bias[0];
            for (int64_t i = 0; i < n_tps; ++i) {
                float * row = dst_u_blk_vals + i * m_blk;
                for (int64_t d = 0; d < m_blk; ++d) {
                    row[d] = b0_val;
                }
            }
        } else {
            for (int64_t d = 0; d < m_blk; ++d) {
                dst_u_blk_idxs[d] = (int32_t) (b_min + std::min<int64_t>(d, n_delta_blk - 1));
            }
            for (int64_t i = 0; i < n_tps; ++i) {
                const int64_t tail_start = (((int64_t) ubatch->pos[i] + 1) / r) * r;
                float * row = dst_u_blk_vals + i * m_blk;
                for (int64_t d = 0; d < m_blk; ++d) {
                    const int64_t b = dst_u_blk_idxs[d];
                    row[d] = (b * r >= tail_start) ? 1e9f : (filled[(size_t) b] < r ? -INFINITY : 0.0f);
                }
            }
        }

        // 2. Causal attention mask base + per-query unmasked ubatch cells (mirrors set_input_kq_mask_impl).
        const auto & attn_cells = mctx->get_attn()->get_kv()->get_cells(seq0);
        std::vector<int32_t> u_cells;
        u_cells.reserve((size_t) n_tps);
        int32_t first_past_cell = -1;

        if (base_mask->type == GGML_TYPE_F16) {
            ggml_fp16_t * dst_bm = (ggml_fp16_t *) base_mask->data;
            const ggml_fp16_t keep_h = ggml_fp32_to_fp16(0.0f);
            const ggml_fp16_t drop_h = ggml_fp32_to_fp16(-INFINITY);
            for (int64_t j = 0; j < n_kv; ++j) {
                if (!attn_cells.is_empty(j) && attn_cells.seq_has(j, seq0)) {
                    const llama_pos p0 = attn_cells.pos_get(j);
                    if (p0 < p_min) {
                        dst_bm[j] = keep_h;
                        if (first_past_cell < 0) {
                            first_past_cell = (int32_t) j;
                        }
                        continue;
                    }
                    if (p0 <= p_max) {
                        u_cells.push_back((int32_t) j);
                    }
                }
                dst_bm[j] = drop_h;
            }
        } else {
            float * dst_bm = (float *) base_mask->data;
            for (int64_t j = 0; j < n_kv; ++j) {
                if (!attn_cells.is_empty(j) && attn_cells.seq_has(j, seq0)) {
                    const llama_pos p0 = attn_cells.pos_get(j);
                    if (p0 < p_min) {
                        dst_bm[j] = 0.0f;
                        if (first_past_cell < 0) {
                            first_past_cell = (int32_t) j;
                        }
                        continue;
                    }
                    if (p0 <= p_max) {
                        u_cells.push_back((int32_t) j);
                    }
                }
                dst_bm[j] = -INFINITY;
            }
        }

        GGML_ASSERT((int64_t) u_cells.size() <= n_tps);
        const bool is_2d = ubatch->is_pos_2d();
        for (int64_t i = 0; i < n_tps; ++i) {
            const llama_pos p1   = ubatch->pos[i];
            const llama_pos p1_x = is_2d ? ubatch->pos[i + n_tps * 2] : 0;
            const llama_pos p1_y = is_2d ? ubatch->pos[i + n_tps]     : 0;
            int32_t * row = dst_u_mask_idxs + i * n_tps;
            int64_t cnt = 0;
            for (int32_t j : u_cells) {
                const llama_pos p0 = attn_cells.pos_get(j);
                if (p0 > p1) {
                    continue;
                }
                if (is_2d && p0 == p1 && attn_cells.ext_get(j).is_2d_gt(p1_x, p1_y)) {
                    continue;
                }
                row[cnt++] = j;
            }
            const int32_t pad = (cnt > 0) ? row[cnt - 1] : (first_past_cell >= 0 ? first_past_cell : 0);
            for (int64_t c = cnt; c < n_tps; ++c) {
                row[c] = pad;
            }
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx);

        const auto * idx = mctx->get_idx();
        if (idx == nullptr) {
            return false;
        }

        const int64_t n_kv = idx->get_n_kv();
        if (dense_limit > 0) {
            return k_idxs->ne[0] == params.ubatch.n_tokens && n_kv <= dense_limit;
        }
        const int64_t n_stream = mctx->get_n_stream();
        const int64_t n_blocks = (n_kv + ratio - 1)/ratio;

        bool res = true;

        res &= params.ubatch.n_tokens % n_stream == 0;
        const int64_t n_tps = (int64_t) params.ubatch.n_tokens / n_stream;

        res &= k_idxs->ne[0] == params.ubatch.n_tokens;
        res &= n_kv == n_kv_val;

        const bool want_tree_dirty = blk_bias && params.ubatch.n_tree_nodes > 0 && n_stream == 1 &&
            (int64_t) params.ubatch.n_tree_nodes == n_tps;
        const bool want_blk_cache = mctx->can_use_blk_cache_for_ratio(ratio, n_kv, n_stream, want_tree_dirty);
        res &= (use_blk_cache == want_blk_cache);

        const bool want_block_topk = qsa_can_use_block_topk(
                mctx, params.ubatch, n_kv, (int64_t) ratio, width_val, n_stream, blk_bias, want_tree_dirty, has_swa,
                llama_model_config::qsa_block_topk_from_env());
        res &= (block_topk == want_block_topk);

        if (block_topk) {
            res &= cell_blk == nullptr;
            res &= blk_cells != nullptr && blk_cells->ne[0] == (int64_t) ratio * n_blocks && blk_cells->ne[1] == 1;
            res &= pick_idx  != nullptr && pick_idx->ne[0]  == width_val && pick_idx->ne[1] == n_tps;
        } else {
            res &= cell_blk != nullptr && cell_blk->ne[0] == n_kv && cell_blk->ne[1] == n_stream;
            res &= pick_idx == nullptr;
        }

        if (use_blk_cache) {
            if (want_blk_cache) {
                const int64_t want_upd = mctx->get_qsa_upd_bucket(ratio, n_tps, n_blocks);
                res &= (upd_n_blocks == want_upd);
                if (upd_n_blocks > 0) {
                    res &= upd_blk_cells != nullptr && upd_blk_cells->ne[0] == (int64_t) ratio * upd_n_blocks;
                    res &= upd_blk_pos   != nullptr && upd_blk_pos->ne[0]   == 4 * upd_n_blocks;
                    res &= upd_blk_idxs  != nullptr && upd_blk_idxs->ne[0]  == upd_n_blocks;
                } else {
                    res &= upd_blk_cells == nullptr && upd_blk_pos == nullptr && upd_blk_idxs == nullptr;
                }
            }
        } else {
            res &= blk_cells != nullptr && blk_cells->ne[0] == (int64_t) ratio * n_blocks;
            res &= blk_pos   != nullptr && blk_pos->ne[0]   == 4 * n_blocks * n_stream;
        }

        const bool want_compact = qsa_can_use_compact_mask(
                mctx, params.ubatch, n_kv, (int64_t) ratio, n_stream, blk_bias, want_tree_dirty, has_swa);
        res &= (compact_mask == want_compact);

        if (compact_mask) {
            const int64_t m_blk = (n_tps + (int64_t) ratio - 1) / (int64_t) ratio + 1;
            if (block_topk) {
                res &= zero_mask_row != nullptr && zero_mask_row->ne[0] == n_kv;
            } else {
                res &= base_mask != nullptr     && base_mask->ne[0] == n_kv;
                res &= u_mask_idxs != nullptr   && u_mask_idxs->ne[0] == n_tps && u_mask_idxs->ne[1] == n_tps;
            }
            res &= base_blk_bias != nullptr && base_blk_bias->ne[0] == n_blocks;
            res &= u_blk_idxs != nullptr    && u_blk_idxs->ne[0] == m_blk;
            res &= u_blk_vals != nullptr    && u_blk_vals->ne[1] == m_blk && u_blk_vals->ne[2] == n_tps;
            return res;
        }

        res &= bias != nullptr;
        if (bias != nullptr) {
            res &= bias->ne[0] == (blk_bias ? n_blocks : n_kv);
            res &= bias->ne[1] == n_tps;
        }

        res &= (dirty_blk_cells != nullptr) == want_tree_dirty;
        if (dirty_blk_cells != nullptr && want_tree_dirty) {
            const int64_t n_dirty = (n_tps + (int64_t) ratio - 2) / (int64_t) ratio + 1;
            res &= dirty_bias->ne[0] == n_dirty && dirty_bias->ne[1] == n_tps;
        }

        return res;
    }

    // per stream: a cell index names a different token in each stream
    ggml_tensor * k_idxs          = nullptr;   // I32/I64 [n_tokens]
    ggml_tensor * cell_blk        = nullptr;   // I32 [n_kv, n_stream]
    ggml_tensor * blk_cells       = nullptr;   // I32 [ratio*n_blocks, n_stream] (uncached fallback only)
    ggml_tensor * blk_pos         = nullptr;   // I32 [4*n_blocks*n_stream]      (uncached fallback only)
    // cached pooled block-key update inputs (only allocated when use_blk_cache && upd_n_blocks > 0)
    ggml_tensor * upd_blk_cells   = nullptr;   // I32 [ratio*upd_n_blocks, 1]
    ggml_tensor * upd_blk_pos     = nullptr;   // I32 [4*upd_n_blocks]
    ggml_tensor * upd_blk_idxs    = nullptr;   // I64 [upd_n_blocks]
    ggml_tensor * bias            = nullptr;   // F32 [n_blocks or n_kv, n_tokens/n_stream, n_stream]
    // optional per-query dirty block inputs for single-sequence tree verification
    ggml_tensor * dirty_blk_cells = nullptr;   // I32 [ratio*n_dirty*n_tps, 1]
    ggml_tensor * dirty_blk_pos   = nullptr;   // I32 [4*n_dirty*n_tps]
    ggml_tensor * dirty_bias      = nullptr;   // F32 [n_dirty, n_tps, 1]
    // compact delta-scattered mask/bias inputs for long-context single-sequence prefill (>32M pairs)
    ggml_tensor * base_mask       = nullptr;   // F16/F32 [n_kv, 1, 1, 1]
    ggml_tensor * u_mask_idxs     = nullptr;   // I32 [n_tps, n_tps, 1, 1]
    ggml_tensor * base_blk_bias   = nullptr;   // F32 [n_blocks, 1, 1]
    ggml_tensor * u_blk_idxs      = nullptr;   // I32 [m_blk, 1, 1, 1]
    ggml_tensor * u_blk_vals      = nullptr;   // F32 [1, m_blk, n_tps, 1]
    ggml_tensor * zero_f32        = nullptr;   // F32 [1, 1, 1, 1] = 0.0f (shared 4B scalar)
    // block-level QSA top-k inputs (4x smaller TOP_K on n_blocks + resident zero mask row for Pass 2)
    ggml_tensor * pick_idx        = nullptr;   // I32 [width, n_tps]
    ggml_tensor * zero_mask_row   = nullptr;   // F16/F32 [n_kv, 1, 1, 1] = 0.0f

    const llama_memory_hybrid_idx_context * mctx;
    const uint32_t ratio;

    // the per-cell half of the bias is the attention mask, so only the per-block half is uploaded
    const bool blk_bias;
    // >0 when n_kv <= indexer_top_k + ratio - 1: top-k selects every KV cell so QSA masking is a no-op
    const int64_t dense_limit;
    const bool    compact_mask;
    const bool    has_swa;
    const bool    use_blk_cache;
    const int64_t upd_n_blocks;
    const bool    block_topk;
    const int64_t n_kv_val;
    const int64_t width_val;
};

static ggml_tensor * qsa_build_slice_causal_mask(
        ggml_context * ctx0,
        ggml_tensor *  base_mask,
        ggml_tensor *  u_mask_idxs,
        ggml_tensor *  zero_f32,
        int64_t        n_kv,
        int64_t        n_tps,
        int64_t        t0,
        int64_t        s_len) {
    ggml_tensor * m_s = ggml_repeat_4d(ctx0, base_mask, n_kv, s_len, 1, 1);
    ggml_tensor * m_s_4d = ggml_view_4d(ctx0, m_s, 1, n_kv, s_len, 1,
            m_s->nb[0], m_s->nb[1], m_s->nb[2], 0);
    ggml_tensor * u_mi_s = ggml_view_4d(ctx0, u_mask_idxs, n_tps, s_len, 1, 1,
            u_mask_idxs->nb[1], u_mask_idxs->nb[2], u_mask_idxs->nb[3],
            (size_t) t0 * u_mask_idxs->nb[1]);
    ggml_tensor * u_z_s = ggml_repeat_4d(ctx0, zero_f32, 1, n_tps, s_len, 1);
    m_s_4d = ggml_set_rows(ctx0, m_s_4d, u_z_s, u_mi_s);
    return ggml_view_4d(ctx0, m_s_4d, n_kv, s_len, 1, 1,
            m_s_4d->nb[2], m_s_4d->nb[3], m_s_4d->nb[3], 0);
}

static int64_t qsa_compact_slice_step(int64_t n_kv, int64_t n_tps, int64_t pair_cap, int64_t max_slices) {
    int64_t s_step = pair_cap / std::max<int64_t>(1, n_kv);
    if (s_step >= 32) {
        s_step &= ~31LL;
    } else if (s_step >= 8) {
        s_step &= ~7LL;
    } else {
        s_step = std::max<int64_t>(1, s_step);
    }
    const int64_t min_for_nodes = (n_tps + max_slices - 1) / max_slices;
    s_step = std::max<int64_t>(s_step, min_for_nodes);
    return std::min<int64_t>(s_step, n_tps);
}

static ggml_tensor * qsa_build_block_topk(
        ggml_context * ctx0,
        ggml_tensor *  sc_in,
        ggml_tensor *  blk_cells,
        ggml_tensor *  pick_idx,
        int64_t        n_blocks,
        int64_t        r,
        int64_t        width,
        int64_t        k_blk,
        int64_t        n_tps,
        int64_t        t0,
        int64_t        s_len) {
    // sc_in: contiguous F32 [n_blocks, s_len, 1, 1] already carrying causal block bias.
    // Step 1: 4x smaller block-level TOP_K directly on n_blocks (k_blk = ceil(width/r) + 1).
    ggml_tensor * top_blk = ggml_top_k(ctx0, sc_in, (int) k_blk);
    // Preserve lower block IDs through both selection and reordering on CPU.
    top_blk->op_params[0] = GGML_TOP_K_CPU_PREFER_LOW_INDEX | GGML_TOP_K_CPU_SORT_SELECTED;

    // Step 2: Sort the k_blk selected block IDs descending by their causal score so
    // b_tail (+1e9f when t_rem > 0) is guaranteed at index 0 and the boundary block is
    // guaranteed last, independent of backend TOP_K output ordering.
    ggml_tensor * sc_3d      = ggml_reshape_3d(ctx0, sc_in, 1, n_blocks, s_len);
    ggml_tensor * top_blk_2d = ggml_reshape_2d(ctx0, top_blk, k_blk, s_len);
    ggml_tensor * top_scores = ggml_get_rows(ctx0, sc_3d, top_blk_2d);
    top_scores = ggml_reshape_2d(ctx0, top_scores, k_blk, s_len);

    ggml_tensor * order          = ggml_argsort(ctx0, top_scores, GGML_SORT_ORDER_DESC);
    order->op_params[1] = GGML_ARGSORT_CPU_STABLE;
    ggml_tensor * top_blk_3d     = ggml_reshape_3d(ctx0, top_blk, 1, k_blk, s_len);
    ggml_tensor * top_blk_sorted = ggml_get_rows(ctx0, top_blk_3d, order);
    top_blk_sorted = ggml_reshape_1d(ctx0, top_blk_sorted, k_blk * s_len);

    // Step 3: Expand k_blk blocks -> k_blk*r candidate cell IDs and pick exact `width` cells.
    ggml_tensor * blk_cells_2d = ggml_reshape_2d(ctx0, blk_cells, r, n_blocks);
    ggml_tensor * cand_cells   = ggml_get_rows(ctx0, blk_cells_2d, top_blk_sorted);
    cand_cells = ggml_reshape_3d(ctx0, cand_cells, 1, k_blk * r, s_len);

    ggml_tensor * pick_s = (t0 == 0 && s_len == n_tps)
        ? pick_idx
        : ggml_view_2d(ctx0, pick_idx, width, s_len,
                pick_idx->nb[1], (size_t) t0 * pick_idx->nb[1]);
    ggml_tensor * tk = ggml_get_rows(ctx0, cand_cells, pick_s);
    return ggml_reshape_3d(ctx0, tk, width, s_len, 1);
}

ggml_tensor * llama_model_qwen4exp::graph::build_qsa_top_k(
        const llama_memory_hybrid_idx_context * mctx_hyb,
        ggml_tensor *                           cur,
        ggml_tensor *                           inp_pos,
        ggml_tensor *                           kq_mask,
        int *                                   sections,
        int                                     il,
        qsa_compact_block_plan *                compact_bp) {
    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();

    const int64_t idx_dim  = hparams.indexer_head_size;
    const int64_t n_idx_h  = hparams.indexer_n_head;
    const int64_t r        = hparams.dsv4_compress_ratios[il];
    const int64_t n_kv     = mctx_idx->get_n_kv();

    GGML_ASSERT(r > 0);

    const int64_t dense_limit = (int64_t) hparams.indexer_top_k + r - 1;
    const bool dense_skip = (n_kv <= dense_limit);
    const int64_t width = std::min<int64_t>(n_kv, dense_limit);

    const int64_t n_blocks = (n_kv + r - 1)/r;

    // build_attn_qsa and the KQ mask need the tokens to divide evenly across the streams
    const int64_t n_stream = mctx_hyb->get_n_stream();
    GGML_ASSERT(n_tokens % n_stream == 0);
    const int64_t n_tps = n_tokens/n_stream;

    // only the "which block is visible" half of the bias varies per block
    // the rest is the visible/not test the attention mask already carries, so upload the per-block half only: 1/ratio of the cells
    // alibi writes distances instead of a mask and non-causal keeps future cells, so both opt out
    // the mask also holds an mrope rule for the query's own position, but only 2d image positions can differ there
    const bool blk_bias = kq_mask != nullptr &&
        kq_mask->ne[0] == n_kv && kq_mask->ne[1] == n_tps && kq_mask->ne[3] == n_stream &&
        cparams.causal_attn && !hparams.use_alibi;

    const bool tree_dirty = !dense_skip && blk_bias &&
        ubatch.n_tree_nodes > 0 && n_stream == 1 && (int64_t) ubatch.n_tree_nodes == n_tps;
    const int64_t n_dirty = tree_dirty ? ((n_tps + r - 2) / r + 1) : 0;

    const bool has_swa = (hparams.swa_type != LLAMA_SWA_TYPE_NONE);
    const bool compact_mask = !dense_skip && qsa_can_use_compact_mask(
            mctx_hyb, ubatch, n_kv, r, n_stream, blk_bias, tree_dirty, has_swa);
    const int64_t m_blk = compact_mask ? ((n_tps + r - 1) / r + 1) : 0;

    const bool block_topk = !dense_skip && qsa_can_use_block_topk(
            mctx_hyb, ubatch, n_kv, r, width, n_stream, blk_bias, tree_dirty, has_swa, mcfg.qsa_block_topk);

    const bool use_blk_cache = !dense_skip &&
        mctx_hyb->can_use_blk_cache(il, (uint32_t) r, n_kv, n_stream, tree_dirty);
    const int64_t n_upd = use_blk_cache ? mctx_hyb->get_qsa_upd_bucket((uint32_t) r, n_tps, n_blocks) : 0;

    // nothing above depends on the layer, so the layers sharing a ratio share one input set
    llm_graph_input_qsa * inp = nullptr;

    const auto it = qsa_inps.find((uint32_t) r);
    if (it != qsa_inps.end()) {
        inp = it->second;
    } else {
        auto qsa = std::make_unique<llm_graph_input_qsa>(
                mctx_hyb, (uint32_t) r, blk_bias, dense_skip ? dense_limit : 0, compact_mask, has_swa,
                use_blk_cache, n_upd, block_topk, n_kv, width);

        qsa->k_idxs    = mctx_idx->build_input_k_idxs(ctx0, ubatch);
        if (!dense_skip) {
            if (!block_topk) {
                qsa->cell_blk = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_kv, n_stream);
                ggml_set_input(qsa->cell_blk);
            } else {
                qsa->pick_idx = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, width, n_tps);
                ggml_set_name(qsa->pick_idx, "qsa_block_pick_idx");
                ggml_set_input(qsa->pick_idx);
            }

            if (use_blk_cache) {
                if (n_upd > 0) {
                    qsa->upd_blk_cells = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, r * n_upd, 1);
                    qsa->upd_blk_pos   = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4 * n_upd);
                    qsa->upd_blk_idxs  = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_upd);

                    ggml_set_input(qsa->upd_blk_cells);
                    ggml_set_input(qsa->upd_blk_pos);
                    ggml_set_input(qsa->upd_blk_idxs);
                }
                if (block_topk) {
                    qsa->blk_cells = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, r * n_blocks, 1);
                    ggml_set_input(qsa->blk_cells);
                }
            } else {
                qsa->blk_cells = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, r*n_blocks, n_stream);
                qsa->blk_pos   = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4*n_blocks*n_stream);

                ggml_set_input(qsa->blk_cells);
                ggml_set_input(qsa->blk_pos);
            }

            qsa->zero_f32 = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 1, 1, 1, 1);
            ggml_set_input(qsa->zero_f32);

            if (compact_mask) {
                if (block_topk) {
                    qsa->zero_mask_row = ggml_new_tensor_4d(ctx0, kq_mask->type, n_kv, 1, 1, 1);
                    ggml_set_input(qsa->zero_mask_row);
                } else {
                    qsa->base_mask   = ggml_new_tensor_4d(ctx0, kq_mask->type, n_kv, 1, 1, 1);
                    qsa->u_mask_idxs = ggml_new_tensor_4d(ctx0, GGML_TYPE_I32, n_tps, n_tps, 1, 1);
                    ggml_set_input(qsa->base_mask);
                    ggml_set_input(qsa->u_mask_idxs);
                }
                qsa->base_blk_bias = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_blocks, 1, 1);
                qsa->u_blk_idxs    = ggml_new_tensor_4d(ctx0, GGML_TYPE_I32, m_blk, 1, 1, 1);
                qsa->u_blk_vals    = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 1, m_blk, n_tps, 1);

                ggml_set_input(qsa->base_blk_bias);
                ggml_set_input(qsa->u_blk_idxs);
                ggml_set_input(qsa->u_blk_vals);
            } else {
                qsa->bias = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, blk_bias ? n_blocks : n_kv, n_tps, n_stream);
                ggml_set_input(qsa->bias);

                if (tree_dirty) {
                    qsa->dirty_blk_cells = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, r*n_dirty*n_tps, 1);
                    qsa->dirty_blk_pos   = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4*n_dirty*n_tps);
                    qsa->dirty_bias      = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_dirty, n_tps, 1);

                    ggml_set_input(qsa->dirty_blk_cells);
                    ggml_set_input(qsa->dirty_blk_pos);
                    ggml_set_input(qsa->dirty_bias);
                }
            }
        }

        inp = qsa.get();
        res->add_input(std::move(qsa));
        qsa_inps.emplace((uint32_t) r, inp);
    }

    // cached indexer keys are raw: pooling precedes norm and rotation, so apply neither
    ggml_tensor * k_raw = build_lora_mm(model.layers[il].index_k_proj, cur);
    ggml_tensor * q_raw = !dense_skip ? build_lora_mm(model.layers[il].index_q_proj, cur) : nullptr;
    if (q_raw) {
        // Keep index_k_proj and index_q_proj strictly adjacent on the same `cur` input so
        // HTP MUL_MAT_NX fuses them into a single activation-stationary matmul (1x cur load).
        ggml_build_forward_expand(gf, k_raw);
        ggml_build_forward_expand(gf, q_raw);
    }
    k_raw = ggml_reshape_3d(ctx0, k_raw, idx_dim, 1, n_tokens);
    cb(k_raw, "indexer_k_raw", il);

    ggml_build_forward_expand(gf, mctx_idx->cpy_k(ctx0, k_raw, inp->k_idxs, il));

    if (dense_skip) {
        return nullptr;
    }

    // Compute indexer queries first so chunked K-pooling (>128K) can immediately score each
    // K chunk without ever materializing a monolithic 128 MiB pooled tensor or 256 MiB concat.
    ggml_tensor * q = ggml_reshape_3d(ctx0, q_raw, idx_dim, n_idx_h, n_tokens);
    q = build_norm(q, model.layers[il].index_q_norm, nullptr, LLM_NORM_RMS, il);
    q = ggml_rope_multi(ctx0, q, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);
    cb(q, "indexer_q", il);

    auto score_slice_chunk = [&](ggml_tensor * k_chunk, ggml_tensor * q_flat, int64_t b_len, int64_t s_len) -> ggml_tensor * {
        ggml_tensor * sc = ggml_mul_mat(ctx0, k_chunk, q_flat);
        sc = ggml_reshape_4d(ctx0, sc, b_len, n_idx_h, s_len, 1);
        sc = ggml_relu_inplace(ctx0, sc);
        sc = ggml_cont(ctx0, ggml_permute(ctx0, sc, 1, 0, 2, 3));
        sc = ggml_sum_rows(ctx0, sc);
        return ggml_reshape_3d(ctx0, sc, b_len, s_len, 1);
    };

    ggml_tensor * k_all = nullptr;
    auto get_k_all = [&]() -> ggml_tensor * {
        if (!k_all) {
            // one key head, so rows are contiguous. get_k gives [idx_dim, n_head_kv, n_kv, n_stream].
            k_all = mctx_idx->get_k(ctx0, il);
            k_all = ggml_view_3d(ctx0, k_all, idx_dim, n_kv, n_stream, k_all->nb[2], k_all->nb[3], 0);
        }
        return k_all;
    };

    // Block-chunk K mean-pooling + RMSNorm + M-RoPE + immediate block scoring when members
    // [idx_dim, r*n_blocks] exceeds 26M floats (104 MiB, i.e., n_kv > 208K at idx_dim=128).
    // When use_blk_cache is active, completed block keys already live in persistent blk_k_cache,
    // so only newly-completed dirty blocks (typically 0..2 on decode, u/4 on prefill) are pooled.
    const int64_t k_pool_elems_cap = 26LL * 1024LL * 1024LL;
    const int64_t k_pool_elems     = idx_dim * r * n_blocks;
    const bool    chunk_k_pool     = !use_blk_cache &&
        (n_stream == 1 && !tree_dirty && n_blocks > 1 && k_pool_elems > k_pool_elems_cap);

    ggml_tensor * pooled = nullptr;
    std::vector<ggml_tensor *> sc_chunks;
    if (use_blk_cache) {
        if (n_upd > 0) {
            ggml_tensor * k_src = get_k_all();
            // Chunk rare large rebuilds (e.g., dense->sparse transition or post-shift/state_read at 1M)
            // at <= 16384 blocks (<= 32 MiB members + 8 MiB pooled) so compute scratch stays bounded.
            constexpr int64_t k_max_upd_chunk = 16384;
            for (int64_t u0 = 0; u0 < n_upd; u0 += k_max_upd_chunk) {
                const int64_t u_len = std::min<int64_t>(k_max_upd_chunk, n_upd - u0);
                ggml_tensor * bc_u = (u0 == 0 && u_len == n_upd)
                    ? inp->upd_blk_cells
                    : ggml_view_2d(ctx0, inp->upd_blk_cells, r * u_len, 1,
                            inp->upd_blk_cells->nb[1], (size_t) (r * u0) * inp->upd_blk_cells->nb[0]);
                ggml_tensor * mem_u = ggml_get_rows(ctx0, k_src, bc_u);
                mem_u = ggml_reshape_4d(ctx0, mem_u, idx_dim, r, u_len, 1);

                ggml_tensor * p_u = nullptr;
                for (int64_t i = 0; i < r; ++i) {
                    ggml_tensor * sl = ggml_cont(ctx0,
                            ggml_view_3d(ctx0, mem_u, idx_dim, u_len, 1,
                                    mem_u->nb[2], mem_u->nb[3], (size_t) i * mem_u->nb[1]));
                    p_u = p_u ? ggml_add(ctx0, p_u, sl) : sl;
                }
                p_u = ggml_scale(ctx0, p_u, 1.0f / (float) r);
                p_u = ggml_reshape_3d(ctx0, p_u, idx_dim, 1, u_len);

                ggml_tensor * bp_u = (u0 == 0 && u_len == n_upd)
                    ? inp->upd_blk_pos
                    : ggml_reshape_1d(ctx0, ggml_cont(ctx0,
                            ggml_view_2d(ctx0, inp->upd_blk_pos, u_len, 4,
                                    (size_t) n_upd * inp->upd_blk_pos->nb[0],
                                    (size_t) u0 * inp->upd_blk_pos->nb[0])), 4 * u_len);

                p_u = build_norm(p_u, model.layers[il].index_k_norm, nullptr, LLM_NORM_RMS, il);
                p_u = ggml_rope_multi(ctx0, p_u, bp_u, nullptr,
                        n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
                        ext_factor, attn_factor, beta_fast, beta_slow);

                ggml_tensor * idx_u = (u0 == 0 && u_len == n_upd)
                    ? inp->upd_blk_idxs
                    : ggml_view_1d(ctx0, inp->upd_blk_idxs, u_len, (size_t) u0 * inp->upd_blk_idxs->nb[0]);

                ggml_build_forward_expand(gf, mctx_hyb->cpy_blk_k(ctx0, p_u, idx_u, il));
            }
        }
        pooled = mctx_hyb->get_blk_k(ctx0, il, (uint32_t) n_blocks);
        cb(pooled, "indexer_k", il);
    } else if (!chunk_k_pool) {
        // gathers per stream: blk_cells row s indexes stream s's own cells
        ggml_tensor * members = ggml_get_rows(ctx0, get_k_all(), inp->blk_cells);
        members = ggml_reshape_4d(ctx0, members, idx_dim, r, n_blocks, n_stream);

        // mean over the block members; r is small, so summing slices beats a transpose plus sum_rows
        for (int64_t i = 0; i < r; ++i) {
            ggml_tensor * slice = ggml_cont(ctx0,
                    ggml_view_3d(ctx0, members, idx_dim, n_blocks, n_stream,
                            members->nb[2], members->nb[3], (size_t) i * members->nb[1]));
            pooled = pooled ? ggml_add(ctx0, pooled, slice) : slice;
        }
        pooled = ggml_scale(ctx0, pooled, 1.0f/(float) r);
        cb(pooled, "indexer_k_pooled", il);

        // rope wants [n_dims, n_head, n_tokens]: lay every stream's blocks flat, split after.
        pooled = ggml_reshape_3d(ctx0, pooled, idx_dim, 1, n_blocks*n_stream);
        pooled = build_norm(pooled, model.layers[il].index_k_norm, nullptr, LLM_NORM_RMS, il);
        pooled = ggml_rope_multi(ctx0, pooled, inp->blk_pos, nullptr,
                n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
                ext_factor, attn_factor, beta_fast, beta_slow);
        pooled = ggml_reshape_3d(ctx0, pooled, idx_dim, n_blocks, n_stream);
        cb(pooled, "indexer_k", il);
    } else {
        ggml_tensor * k_src = get_k_all();
        const int64_t n_k_chunks = std::min<int64_t>(5, (k_pool_elems + k_pool_elems_cap - 1) / k_pool_elems_cap);
        const int64_t blk_chunk  = (n_blocks + n_k_chunks - 1) / n_k_chunks;
        const int64_t mm_cap     = 12LL * 1024LL * 1024LL; // <= 48 MiB mul_mat + 48 MiB permute
        sc_chunks.reserve((size_t) n_k_chunks);

        for (int64_t b0 = 0; b0 < n_blocks; b0 += blk_chunk) {
            const int64_t b_len = std::min<int64_t>(blk_chunk, n_blocks - b0);
            ggml_tensor * bc_s = ggml_view_2d(
                    ctx0, inp->blk_cells, r * b_len, 1,
                    inp->blk_cells->nb[1], (size_t) (r * b0) * inp->blk_cells->nb[0]);
            ggml_tensor * mem_s = ggml_get_rows(ctx0, k_src, bc_s);
            mem_s = ggml_reshape_4d(ctx0, mem_s, idx_dim, r, b_len, 1);

            ggml_tensor * p_s = nullptr;
            for (int64_t i = 0; i < r; ++i) {
                ggml_tensor * sl = ggml_cont(ctx0,
                        ggml_view_3d(ctx0, mem_s, idx_dim, b_len, 1,
                                mem_s->nb[2], mem_s->nb[3], (size_t) i * mem_s->nb[1]));
                p_s = p_s ? ggml_add(ctx0, p_s, sl) : sl;
            }
            p_s = ggml_scale(ctx0, p_s, 1.0f / (float) r);
            p_s = ggml_reshape_3d(ctx0, p_s, idx_dim, 1, b_len);

            // blk_pos stores 4 mrope sections of n_blocks contiguous I32s each.
            ggml_tensor * bp_s = ggml_cont(ctx0,
                    ggml_view_2d(ctx0, inp->blk_pos, b_len, 4,
                            (size_t) n_blocks * inp->blk_pos->nb[0],
                            (size_t) b0 * inp->blk_pos->nb[0]));
            bp_s = ggml_reshape_1d(ctx0, bp_s, 4 * b_len);

            p_s = build_norm(p_s, model.layers[il].index_k_norm, nullptr, LLM_NORM_RMS, il);
            p_s = ggml_rope_multi(ctx0, p_s, bp_s, nullptr,
                    n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow);
            p_s = ggml_reshape_3d(ctx0, p_s, idx_dim, b_len, 1);

            // Immediately score p_s against all queries (splitting queries if b_len*n_idx_h*n_tps > 8M)
            // so mem_s and p_s are freed before the next K chunk.
            const int64_t q_step_raw = mm_cap / std::max<int64_t>(1, b_len * n_idx_h);
            const int64_t q_step = std::min<int64_t>(n_tps, std::max<int64_t>(1, q_step_raw));
            ggml_tensor * sc_c = nullptr;
            for (int64_t qt0 = 0; qt0 < n_tps; qt0 += q_step) {
                const int64_t q_len = std::min<int64_t>(q_step, n_tps - qt0);
                ggml_tensor * q_s = ggml_view_3d(ctx0, q, idx_dim, n_idx_h, q_len,
                        q->nb[1], q->nb[2], (size_t) qt0 * q->nb[2]);
                ggml_tensor * q_flat = ggml_reshape_3d(ctx0, ggml_cont(ctx0, q_s), idx_dim, n_idx_h * q_len, 1);
                ggml_tensor * sc_part = score_slice_chunk(p_s, q_flat, b_len, q_len);
                ggml_build_forward_expand(gf, sc_part);
                sc_c = sc_c ? ggml_concat(ctx0, sc_c, sc_part, 1) : sc_part;
            }
            ggml_build_forward_expand(gf, sc_c);
            sc_chunks.push_back(sc_c);
        }
    }

    const int64_t k_blk = (width + r - 1) / r + 1;

    if (compact_bp != nullptr && compact_mask && block_topk && inp->zero_mask_row != nullptr) {
        // Defer compact_mask scoring + block_topk into build_attn_qsa() so each slice emits
        // block_topk -> REPEAT -> TOP_K_MASK -> FLASH_ATTN_EXT in one pass with no intervening
        // CONCAT or Q/K/V nodes, enabling HTP_TOP_K_MASK_BLOCK_PICK fusion at 32K tail..1M.
        compact_bp->inp          = inp;
        compact_bp->q            = q;
        compact_bp->pooled       = pooled;
        compact_bp->sc_chunks    = std::move(sc_chunks);
        compact_bp->n_kv         = n_kv;
        compact_bp->n_blocks     = n_blocks;
        compact_bp->n_idx_h      = n_idx_h;
        compact_bp->n_tps        = n_tps;
        compact_bp->width        = width;
        compact_bp->r            = r;
        compact_bp->m_blk        = m_blk;
        compact_bp->k_blk        = k_blk;
        compact_bp->chunk_k_pool = chunk_k_pool;
        return nullptr;
    }

    auto run_block_topk = [&](ggml_tensor * sc_in, int64_t t0, int64_t s_len) -> ggml_tensor * {
        return qsa_build_block_topk(
                ctx0, sc_in, inp->blk_cells, inp->pick_idx,
                n_blocks, r, width, k_blk, n_tps, t0, s_len);
    };

    auto run_expand_and_topk = [&](ggml_tensor * sc_in, ggml_tensor * mask_in, int64_t s_tps, bool emit_cb) -> ggml_tensor * {
        ggml_tensor * exp = ggml_get_rows(ctx0,
                ggml_cont(ctx0, ggml_permute(ctx0, sc_in, 1, 0, 2, 3)), inp->cell_blk);
        exp = ggml_cont(ctx0, ggml_permute(ctx0, exp, 1, 0, 2, 3));

        if (blk_bias) {
            // flash attention keeps the mask in f16; the scores are f32
            // exp is freshly materialized by ggml_cont(permute), so in-place add
            // avoids a second concurrent [n_kv, s_tps] F32 allocation.
            ggml_tensor * mask = mask_in->type == GGML_TYPE_F32 ? mask_in : ggml_cast(ctx0, mask_in, GGML_TYPE_F32);
            exp = ggml_add_inplace(ctx0, exp, ggml_reshape_3d(ctx0, mask, n_kv, s_tps, n_stream));
        } else {
            exp = ggml_add_inplace(ctx0, exp, mask_in);
        }
        if (emit_cb) {
            cb(exp, "indexer_score_tokens", il);
        }
        ggml_tensor * picks = ggml_top_k(ctx0, exp, width);
        if (r > 1) {
            // Match the leading cells picked by the block fast path when the
            // last selected block only partly fits (e.g. DDTree verification).
            picks->op_params[0] = GGML_TOP_K_CPU_PREFER_LOW_INDEX;
        }
        return ggml_cont(ctx0, picks);
    };

    // CONCAT and the Flash KV gather callback both prevent TOP_K_MASK fusion.
    // Bound standalone [2051, 512] I32 picks so GET_ROWS can use the VTCM bulk path.
    constexpr int64_t k_blk_topk_slice_rows = 512;
    if (compact_mask) {
        // Pass 1 (delta-scattered sliced QSA): compute lightning indexer score + block bias +
        // top-k in <= 16 token slices so peak dynamic scratch stays bounded even at 1M context
        // while keeping global MoE/GDN ubatch wide. When block_topk is active, skip Pass-1
        // causal mask materialization & EXPAND_ADD and run 4x smaller TOP_K on n_blocks directly.
        const int64_t mm_elems_cap = 8LL * 1024LL * 1024LL;
        const int64_t slice_denom  = block_topk ? std::max<int64_t>(n_blocks * n_idx_h, n_blocks) : n_kv;
        const int64_t score_step   = qsa_compact_slice_step(slice_denom, n_tps, mm_elems_cap, 16);
        const int64_t s_step       = block_topk && cparams.qsa_stream_topk
                ? std::min(score_step, k_blk_topk_slice_rows) : score_step;

        ggml_tensor * top_k = nullptr;
        for (int64_t t0 = 0; t0 < n_tps; t0 += s_step) {
            const int64_t s_len = std::min<int64_t>(s_step, n_tps - t0);

            // Build & expand bias_s BEFORE score_slice_chunk so trailing ADD_INPLACE(sc_s, bias_s)
            // stays immediately adjacent to HTP_OP_LIGHTNING_INDEXER for stage-2 mask fusion.
            ggml_tensor * bias_s = ggml_repeat_4d(ctx0, inp->base_blk_bias, n_blocks, s_len, 1, 1);
            ggml_tensor * bias_s_4d = ggml_view_4d(ctx0, bias_s, 1, n_blocks, s_len, 1,
                    bias_s->nb[0], bias_s->nb[1], bias_s->nb[2], 0);
            ggml_tensor * u_bv_s = ggml_view_4d(ctx0, inp->u_blk_vals, 1, m_blk, s_len, 1,
                    inp->u_blk_vals->nb[1], inp->u_blk_vals->nb[2], inp->u_blk_vals->nb[3],
                    (size_t) t0 * inp->u_blk_vals->nb[2]);
            bias_s_4d = ggml_set_rows(ctx0, bias_s_4d, u_bv_s, inp->u_blk_idxs);
            bias_s = ggml_view_3d(ctx0, bias_s_4d, n_blocks, s_len, 1, bias_s_4d->nb[2], bias_s_4d->nb[3], 0);
            ggml_build_forward_expand(gf, bias_s);

            ggml_tensor * sc_s = nullptr;
            if (chunk_k_pool) {
                // Zero-copy slice [t0, t0+s_len) out of each K-chunk score and concat only the small slice.
                for (ggml_tensor * sc_c : sc_chunks) {
                    ggml_tensor * sc_cv = ggml_view_3d(ctx0, sc_c, sc_c->ne[0], s_len, 1,
                            sc_c->nb[1], (size_t) s_len * sc_c->nb[1],
                            (size_t) t0 * sc_c->nb[1]);
                    sc_s = sc_s ? ggml_concat(ctx0, sc_s, sc_cv, 0) : sc_cv;
                }
                if (sc_chunks.size() == 1) {
                    sc_s = ggml_cont(ctx0, sc_s);
                }
            } else {
                ggml_tensor * q_s = ggml_view_3d(ctx0, q, idx_dim, n_idx_h, s_len,
                        q->nb[1], q->nb[2], (size_t) t0 * q->nb[2]);
                ggml_tensor * q_flat = ggml_reshape_3d(ctx0, ggml_cont(ctx0, q_s), idx_dim, n_idx_h * s_len, 1);
                if (n_blocks * n_idx_h * s_len <= mm_elems_cap || n_blocks <= 1) {
                    sc_s = score_slice_chunk(pooled, q_flat, n_blocks, s_len);
                } else {
                    const int64_t b_step_raw = std::max<int64_t>(1, mm_elems_cap / std::max<int64_t>(1, n_idx_h * s_len));
                    const int64_t b_step = b_step_raw >= 64 ? (b_step_raw & ~63LL) : b_step_raw;
                    for (int64_t b0 = 0; b0 < n_blocks; b0 += b_step) {
                        const int64_t b_len = std::min<int64_t>(b_step, n_blocks - b0);
                        ggml_tensor * kb = ggml_view_3d(ctx0, pooled, idx_dim, b_len, 1,
                                pooled->nb[1], pooled->nb[2], (size_t) b0 * pooled->nb[1]);
                        ggml_tensor * sc_b = score_slice_chunk(kb, q_flat, b_len, s_len);
                        ggml_build_forward_expand(gf, sc_b);
                        sc_s = sc_s ? ggml_concat(ctx0, sc_s, sc_b, 0) : sc_b;
                    }
                }
            }

            sc_s = ggml_add_inplace(ctx0, sc_s, bias_s);

            ggml_tensor * tk_s = nullptr;
            if (block_topk) {
                tk_s = run_block_topk(sc_s, t0, s_len);
            } else {
                ggml_tensor * m_s = qsa_build_slice_causal_mask(
                        ctx0, inp->base_mask, inp->u_mask_idxs, inp->zero_f32, n_kv, n_tps, t0, s_len);
                tk_s = run_expand_and_topk(sc_s, m_s, s_len, /*emit_cb=*/false);
            }
            // Force sequential evaluation so ggml-alloc reuses slice scratch across slices.
            ggml_build_forward_expand(gf, tk_s);
            top_k = top_k ? ggml_concat(ctx0, top_k, tk_s, 1) : tk_s;
        }

        top_k = ggml_reshape_4d(ctx0, top_k, width, n_tps, 1, 1);
        cb(top_k, "indexer_top_k", il);
        return top_k;
    }

    // rectify each head dot product before the sum, as in the DeepSeek lightning indexer
    // mul_mat matches ne[2], so the queries of stream s only meet the blocks of stream s
    ggml_tensor * score = nullptr;
    if (chunk_k_pool) {
        for (ggml_tensor * sc_c : sc_chunks) {
            score = score ? ggml_concat(ctx0, score, sc_c, 0) : sc_c;
        }
    } else {
        const int64_t mm_noncompact_cap = 12LL * 1024LL * 1024LL; // <= 48 MiB mul_mat + 48 MiB permute
        ggml_tensor * q_flat = ggml_reshape_3d(ctx0, ggml_cont(ctx0, q), idx_dim, n_idx_h*n_tps, n_stream);
        if (n_stream == 1 && n_blocks > 1 && n_blocks * n_idx_h * n_tps > mm_noncompact_cap) {
            const int64_t b_step_raw = std::max<int64_t>(1, mm_noncompact_cap / std::max<int64_t>(1, n_idx_h * n_tps));
            const int64_t b_step = b_step_raw >= 64 ? (b_step_raw & ~63LL) : b_step_raw;
            for (int64_t b0 = 0; b0 < n_blocks; b0 += b_step) {
                const int64_t b_len = std::min<int64_t>(b_step, n_blocks - b0);
                ggml_tensor * kb = ggml_view_3d(ctx0, pooled, idx_dim, b_len, 1,
                        pooled->nb[1], pooled->nb[2], (size_t) b0 * pooled->nb[1]);
                ggml_tensor * sc_b = score_slice_chunk(kb, q_flat, b_len, n_tps);
                ggml_build_forward_expand(gf, sc_b);
                score = score ? ggml_concat(ctx0, score, sc_b, 0) : sc_b;
            }
        } else {
            score = ggml_mul_mat(ctx0, pooled, q_flat);
            score = ggml_reshape_4d(ctx0, score, n_blocks, n_idx_h, n_tps, n_stream);
            score = ggml_relu_inplace(ctx0, score);
            score = ggml_cont(ctx0, ggml_permute(ctx0, score, 1, 0, 2, 3));
            score = ggml_sum_rows(ctx0, score);
            score = ggml_reshape_3d(ctx0, score, n_blocks, n_tps, n_stream);
        }
    }
    cb(score, "indexer_score", il);

    // one value per block, so it is cheaper to bias here than after the cells are expanded
    if (blk_bias) {
        score = ggml_add(ctx0, score, inp->bias);
    }

    if (tree_dirty) {
        // Blocks overlapping speculative tree branches have per-query ancestor members:
        // pool and score just those n_dirty <= ceil(m/r)+1 blocks per tree node and append
        // them to `score` so cell_blk routes dirty cells to their exact branch block score.
        ggml_tensor * members_d = ggml_get_rows(ctx0, get_k_all(), inp->dirty_blk_cells);
        members_d = ggml_reshape_4d(ctx0, members_d, idx_dim, r, n_dirty, n_tps);

        ggml_tensor * pooled_d = nullptr;
        for (int64_t i = 0; i < r; ++i) {
            ggml_tensor * slice = ggml_cont(ctx0,
                    ggml_view_3d(ctx0, members_d, idx_dim, n_dirty, n_tps,
                            members_d->nb[2], members_d->nb[3], (size_t) i * members_d->nb[1]));
            pooled_d = pooled_d ? ggml_add(ctx0, pooled_d, slice) : slice;
        }
        pooled_d = ggml_scale(ctx0, pooled_d, 1.0f/(float) r);
        pooled_d = ggml_reshape_3d(ctx0, pooled_d, idx_dim, 1, n_dirty*n_tps);
        pooled_d = build_norm(pooled_d, model.layers[il].index_k_norm, nullptr, LLM_NORM_RMS, il);
        pooled_d = ggml_rope_multi(ctx0, pooled_d, inp->dirty_blk_pos, nullptr,
                n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
                ext_factor, attn_factor, beta_fast, beta_slow);
        pooled_d = ggml_reshape_3d(ctx0, pooled_d, idx_dim, n_dirty, n_tps);

        ggml_tensor * score_d = ggml_mul_mat(ctx0, pooled_d, q);
        score_d = ggml_relu_inplace(ctx0, score_d);
        score_d = ggml_cont(ctx0, ggml_permute(ctx0, score_d, 1, 0, 2, 3));
        score_d = ggml_sum_rows(ctx0, score_d);
        score_d = ggml_reshape_3d(ctx0, score_d, n_dirty, n_tps, 1);
        score_d = ggml_add(ctx0, score_d, inp->dirty_bias);

        score = ggml_concat(ctx0, score, score_d, 0);
    }

    // Compute QSA token expansion + top-k. When n_kv * n_tps exceeds 8M pairs on a single
    // non-tree stream (e.g. 32K @ u1024, 64K @ u512, 128K @ u256, 1M @ u32), slice along n_tps
    // into contiguous sub-batches of <= 8M pairs so the F32 expanded + mask_cast working set stays
    // capped at <= 64 MiB (100% bit-exact, preserves HTP_GET_ROWS_KERNEL_EXPAND_ADD fusion).
    const int64_t qsa_slice_pair_cap = 8LL * 1024LL * 1024LL;
    const int64_t raw_slice = qsa_slice_pair_cap / std::max<int64_t>(1, n_kv);
    const int64_t slice_tok = raw_slice >= 32
        ? (raw_slice & ~31LL)
        : (raw_slice >= 8 ? (raw_slice & ~7LL) : std::max<int64_t>(1, raw_slice));
    const bool slice_qsa = (n_stream == 1 && !tree_dirty && n_tps > slice_tok &&
                            n_kv * n_tps > qsa_slice_pair_cap);

    ggml_tensor * top_k = nullptr;
    if (block_topk) {
        // An unsliced block_topk can fuse with TOP_K_MASK and stream only r indices per row.
        constexpr int64_t k_blk_topk_fused_rows = 1024;
        const int64_t max_rows = cparams.qsa_stream_topk ? k_blk_topk_slice_rows : k_blk_topk_fused_rows;
        if (n_tps <= max_rows) {
            top_k = run_block_topk(score, 0, n_tps);
        } else {
            for (int64_t t0 = 0; t0 < n_tps; t0 += k_blk_topk_slice_rows) {
                const int64_t s_len = std::min<int64_t>(k_blk_topk_slice_rows, n_tps - t0);
                ggml_tensor * sc_s = ggml_view_3d(
                        ctx0, score, n_blocks, s_len, 1,
                        score->nb[1], (size_t) s_len * score->nb[1],
                        (size_t) t0 * score->nb[1]);
                ggml_tensor * tk_s = run_block_topk(sc_s, t0, s_len);
                ggml_build_forward_expand(gf, tk_s);
                top_k = top_k ? ggml_concat(ctx0, top_k, tk_s, 1) : tk_s;
            }
        }
    } else if (!slice_qsa) {
        top_k = run_expand_and_topk(score, blk_bias ? kq_mask : inp->bias, n_tps, /*emit_cb=*/true);
    } else {
        ggml_tensor * mask_src = blk_bias ? kq_mask : inp->bias;
        for (int64_t t0 = 0; t0 < n_tps; t0 += slice_tok) {
            const int64_t s_len = std::min<int64_t>(slice_tok, n_tps - t0);
            ggml_tensor * sc_s = ggml_view_3d(
                    ctx0, score, score->ne[0], s_len, 1,
                    score->nb[1], (size_t) s_len * score->nb[1],
                    (size_t) t0 * score->nb[1]);
            ggml_tensor * m_s = blk_bias
                ? ggml_view_4d(
                        ctx0, mask_src, n_kv, s_len, 1, 1,
                        mask_src->nb[1], (size_t) s_len * mask_src->nb[1],
                        (size_t) s_len * mask_src->nb[1],
                        (size_t) t0 * mask_src->nb[1])
                : ggml_view_3d(
                        ctx0, mask_src, n_kv, s_len, 1,
                        mask_src->nb[1], (size_t) s_len * mask_src->nb[1],
                        (size_t) t0 * mask_src->nb[1]);
            ggml_tensor * tk_s = run_expand_and_topk(sc_s, m_s, s_len, /*emit_cb=*/false);
            // Force sequential evaluation so ggml-alloc reuses the slice scratch across slices.
            ggml_build_forward_expand(gf, tk_s);
            top_k = top_k ? ggml_concat(ctx0, top_k, tk_s, 1) : tk_s;
        }
    }

    // build_attn_qsa reads [n_top_k, n_batch, 1, n_stream], matching the KQ mask.
    top_k = ggml_reshape_4d(ctx0, top_k, width, n_tps, 1, n_stream);
    cb(top_k, "indexer_top_k", il);

    return top_k;
}

// Dense GQA self-attention restricted to the cells that top_k names.
// The mask build below copies the MLA sparse path in llm_graph_context::build_attn.
ggml_tensor * llama_model_qwen4exp::graph::build_attn_qsa(
        llm_graph_input_attn_kv *      inp,
        ggml_tensor *                  q_cur,
        ggml_tensor *                  k_cur,
        ggml_tensor *                  v_cur,
        ggml_tensor *                  top_k,
        float                          kq_scale,
        int                            il,
        const qsa_compact_block_plan * compact_bp) {
    // rotate q/k/v before they reach a quantized cache, as the dense path does. the indexer
    // has already scored with its own query in build_qsa_top_k, so top_k is unaffected.
    if (inp->self_k_rot) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, inp->self_k_rot);
        k_cur = llama_mul_mat_hadamard(ctx0, k_cur, inp->self_k_rot);
    }

    if (inp->self_v_rot) {
        v_cur = llama_mul_mat_hadamard(ctx0, v_cur, inp->self_v_rot);
    }

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    const auto * mctx_cur = inp->mctx;

    // store to KV cache
    {
        const auto & k_idxs = inp->get_k_idxs();
        const auto & v_idxs = inp->get_v_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
    }

    // Expand top_k before building the sparse KQ mask so the 4 mask ops
    // (FILL(0), FILL(-inf), SET_ROWS, ADD) are emitted adjacently for
    // HTP_OP_TOP_K_MASK fusion instead of interleaving the indexer subgraph
    // between FILL(0) and FILL(-inf). Also triggers B2 streaming KV gather once per layer.
    if (top_k != nullptr) {
        ggml_build_forward_expand(gf, top_k);
    }

    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = mctx_cur->get_v(ctx0, il);

    const uint32_t r = hparams.dsv4_compress_ratios[il];
    const auto qsa_it = qsa_inps.find(r);
    llm_graph_input_qsa * qsa_inp = (qsa_it != qsa_inps.end()) ? qsa_it->second : nullptr;

    ggml_tensor * cur = nullptr;
    if (compact_bp != nullptr && compact_bp->inp != nullptr) {
        // Single-pass fused compact_mask + block_topk: score each slice, run block_topk,
        // expand tk_s + dead REPEAT templates strictly ahead of FILL/SET_ROWS/ADD_INPLACE so
        // HTP_TOP_K_MASK_BLOCK_PICK fires on every slice with zero top_k CONCAT and <=96 MiB
        // concurrent mask + score scratch through 512K context.
        llm_graph_input_qsa * bp_inp   = compact_bp->inp;
        const int64_t         idx_dim  = hparams.indexer_head_size;
        const int64_t         n_kv     = compact_bp->n_kv;
        const int64_t         n_blocks = compact_bp->n_blocks;
        const int64_t         n_idx_h  = compact_bp->n_idx_h;
        const int64_t         n_tps    = compact_bp->n_tps;
        const int64_t         width    = compact_bp->width;
        const int64_t         m_blk    = compact_bp->m_blk;
        const int64_t         k_blk    = compact_bp->k_blk;
        const int64_t         mm_elems_cap = 8LL * 1024LL * 1024LL;

        auto score_slice_chunk = [&](ggml_tensor * k_chunk, ggml_tensor * q_flat, int64_t b_len, int64_t s_len) -> ggml_tensor * {
            ggml_tensor * sc = ggml_mul_mat(ctx0, k_chunk, q_flat);
            sc = ggml_reshape_4d(ctx0, sc, b_len, n_idx_h, s_len, 1);
            sc = ggml_relu_inplace(ctx0, sc);
            sc = ggml_cont(ctx0, ggml_permute(ctx0, sc, 1, 0, 2, 3));
            sc = ggml_sum_rows(ctx0, sc);
            return ggml_reshape_3d(ctx0, sc, b_len, s_len, 1);
        };

        const int64_t s_step_raw = qsa_compact_slice_step(n_kv, n_tps, 32LL * 1024LL * 1024LL, 16);
        const int64_t s_step     = (n_tps > 512 && s_step_raw > 512) ? 512 : s_step_raw;

        for (int64_t t0 = 0; t0 < n_tps; t0 += s_step) {
            const int64_t s_len = std::min<int64_t>(s_step, n_tps - t0);

            // Build & expand bias_s BEFORE score_slice_chunk so trailing ADD_INPLACE(sc_s, bias_s)
            // stays immediately adjacent to HTP_OP_LIGHTNING_INDEXER for stage-2 mask fusion.
            ggml_tensor * bias_s = ggml_repeat_4d(ctx0, bp_inp->base_blk_bias, n_blocks, s_len, 1, 1);
            ggml_tensor * bias_s_4d = ggml_view_4d(ctx0, bias_s, 1, n_blocks, s_len, 1,
                    bias_s->nb[0], bias_s->nb[1], bias_s->nb[2], 0);
            ggml_tensor * u_bv_s = ggml_view_4d(ctx0, bp_inp->u_blk_vals, 1, m_blk, s_len, 1,
                    bp_inp->u_blk_vals->nb[1], bp_inp->u_blk_vals->nb[2], bp_inp->u_blk_vals->nb[3],
                    (size_t) t0 * bp_inp->u_blk_vals->nb[2]);
            bias_s_4d = ggml_set_rows(ctx0, bias_s_4d, u_bv_s, bp_inp->u_blk_idxs);
            bias_s = ggml_view_3d(ctx0, bias_s_4d, n_blocks, s_len, 1, bias_s_4d->nb[2], bias_s_4d->nb[3], 0);
            ggml_build_forward_expand(gf, bias_s);

            ggml_tensor * sc_s = nullptr;
            if (compact_bp->chunk_k_pool) {
                for (ggml_tensor * sc_c : compact_bp->sc_chunks) {
                    ggml_tensor * sc_cv = ggml_view_3d(ctx0, sc_c, sc_c->ne[0], s_len, 1,
                            sc_c->nb[1], (size_t) s_len * sc_c->nb[1],
                            (size_t) t0 * sc_c->nb[1]);
                    sc_s = sc_s ? ggml_concat(ctx0, sc_s, sc_cv, 0) : sc_cv;
                }
                if (compact_bp->sc_chunks.size() == 1) {
                    sc_s = ggml_cont(ctx0, sc_s);
                }
            } else {
                ggml_tensor * q_s_idx = ggml_view_3d(ctx0, compact_bp->q, idx_dim, n_idx_h, s_len,
                        compact_bp->q->nb[1], compact_bp->q->nb[2], (size_t) t0 * compact_bp->q->nb[2]);
                ggml_tensor * q_flat = ggml_reshape_3d(ctx0, ggml_cont(ctx0, q_s_idx), idx_dim, n_idx_h * s_len, 1);
                if (n_blocks * n_idx_h * s_len <= mm_elems_cap || n_blocks <= 1) {
                    sc_s = score_slice_chunk(compact_bp->pooled, q_flat, n_blocks, s_len);
                } else {
                    const int64_t b_step_raw = std::max<int64_t>(1, mm_elems_cap / std::max<int64_t>(1, n_idx_h * s_len));
                    const int64_t b_step = b_step_raw >= 64 ? (b_step_raw & ~63LL) : b_step_raw;
                    for (int64_t b0 = 0; b0 < n_blocks; b0 += b_step) {
                        const int64_t b_len = std::min<int64_t>(b_step, n_blocks - b0);
                        ggml_tensor * kb = ggml_view_3d(ctx0, compact_bp->pooled, idx_dim, b_len, 1,
                                compact_bp->pooled->nb[1], compact_bp->pooled->nb[2], (size_t) b0 * compact_bp->pooled->nb[1]);
                        ggml_tensor * sc_b = score_slice_chunk(kb, q_flat, b_len, s_len);
                        ggml_build_forward_expand(gf, sc_b);
                        sc_s = sc_s ? ggml_concat(ctx0, sc_s, sc_b, 0) : sc_b;
                    }
                }
            }

            sc_s = ggml_add_inplace(ctx0, sc_s, bias_s);

            ggml_tensor * tk_s = qsa_build_block_topk(
                    ctx0, sc_s, bp_inp->blk_cells, bp_inp->pick_idx,
                    n_blocks, compact_bp->r, width, k_blk, n_tps, t0, s_len);

            ggml_tensor * tmpl_s     = ggml_repeat_4d(ctx0, bp_inp->zero_mask_row, n_kv, s_len, 1, 1);
            ggml_tensor * zeros_base = ggml_repeat_4d(ctx0, bp_inp->zero_f32, 1, width, s_len, 1);
            // Expand tk_s BEFORE the two dead REPEAT templates so FILL(-inf), FILL(0), SET_ROWS,
            // and ADD_INPLACE remain strictly adjacent immediately after block_topk's 5 ops for
            // HTP_TOP_K_MASK_BLOCK_PICK fusion (absorbing all 10 ops into 1).
            ggml_build_forward_expand(gf, tk_s);
            ggml_build_forward_expand(gf, tmpl_s);
            ggml_build_forward_expand(gf, zeros_base);

            ggml_tensor * kq_mask_all = ggml_fill(ctx0, tmpl_s, -INFINITY);
            kq_mask_all = ggml_view_4d(ctx0, kq_mask_all, 1, kq_mask_all->ne[0], kq_mask_all->ne[1], 1,
                    kq_mask_all->nb[0], kq_mask_all->nb[1], kq_mask_all->nb[2], 0);

            ggml_tensor * top_k_3d = ggml_view_4d(ctx0, tk_s, width, s_len, 1, 1,
                    tk_s->nb[1], (size_t) s_len * tk_s->nb[1], (size_t) s_len * tk_s->nb[1], 0);

            ggml_tensor * zeros = ggml_fill(ctx0, zeros_base, 0.0f);

            ggml_tensor * kq_mask_top_k = ggml_set_rows(ctx0, kq_mask_all, zeros, top_k_3d);
            kq_mask_top_k = ggml_view_4d(ctx0, kq_mask_top_k, kq_mask_top_k->ne[1], kq_mask_top_k->ne[2], 1, 1,
                    kq_mask_top_k->nb[2], kq_mask_top_k->nb[3], kq_mask_top_k->nb[3], 0);
            kq_mask_top_k = ggml_add_inplace(ctx0, kq_mask_top_k, bp_inp->zero_mask_row);

            ggml_tensor * q_s = ggml_view_3d(ctx0, q, q->ne[0], q->ne[1], s_len,
                    q->nb[1], q->nb[2], (size_t) t0 * q->nb[2]);

            ggml_tensor * attn_s = build_attn_mha(q_s, k, v, nullptr, kq_mask_top_k, nullptr, nullptr, kq_scale, il);
            ggml_build_forward_expand(gf, attn_s);
            cur = cur ? ggml_concat(ctx0, cur, attn_s, 1) : attn_s;
        }
    } else if (qsa_inp != nullptr && qsa_inp->compact_mask) {
        // Pass 2 (sliced FlashAttention): run TOP_K_MASK + FLASH_ATTN_EXT in <= 4 slices
        // (<= 32M pairs = <= 64 MiB per mask) so monolithic [n_kv, n_tokens] kq_mask is never
        // allocated in the compute buffer. When block_topk is active, every top_k cell is
        // guaranteed valid and causally visible, so skip per-slice causal mask reconstruction
        // and pass the 1-row resident zero_mask_row directly into HTP_OP_TOP_K_MASK.
        const bool    use_zero_row = qsa_inp->block_topk && qsa_inp->zero_mask_row != nullptr;
        const int64_t n_kv         = use_zero_row ? qsa_inp->zero_mask_row->ne[0] : qsa_inp->base_mask->ne[0];
        const int64_t n_tps        = top_k->ne[1];
        const int64_t width        = top_k->ne[0];
        const int64_t s_step_fa    = qsa_compact_slice_step(n_kv, n_tps, 32LL * 1024LL * 1024LL, 4);

        for (int64_t t0 = 0; t0 < n_tps; t0 += s_step_fa) {
            const int64_t s_len = std::min<int64_t>(s_step_fa, n_tps - t0);

            ggml_tensor * tmpl_s     = use_zero_row
                ? ggml_repeat_4d(ctx0, qsa_inp->zero_mask_row, n_kv, s_len, 1, 1)
                : qsa_build_slice_causal_mask(
                        ctx0, qsa_inp->base_mask, qsa_inp->u_mask_idxs, qsa_inp->zero_f32, n_kv, n_tps, t0, s_len);
            ggml_tensor * mask_add   = use_zero_row ? qsa_inp->zero_mask_row : tmpl_s;
            ggml_tensor * zeros_base = ggml_repeat_4d(ctx0, qsa_inp->zero_f32, 1, width, s_len, 1);
            // Expand tmpl_s and zeros_base before the 4-op TOP_K_MASK pattern so FILL(-inf),
            // FILL(0), SET_ROWS, ADD remain strictly adjacent for HTP_OP_TOP_K_MASK fusion
            // (which also absorbs the dead REPEAT templates when use_zero_row is active).
            ggml_build_forward_expand(gf, tmpl_s);
            ggml_build_forward_expand(gf, zeros_base);

            ggml_tensor * kq_mask_all = ggml_fill(ctx0, tmpl_s, -INFINITY);
            kq_mask_all = ggml_view_4d(ctx0, kq_mask_all, 1, kq_mask_all->ne[0], kq_mask_all->ne[1], 1,
                    kq_mask_all->nb[0], kq_mask_all->nb[1], kq_mask_all->nb[2], 0);

            ggml_tensor * top_k_3d = ggml_view_4d(ctx0, top_k, width, s_len, 1, 1,
                    top_k->nb[1], (size_t) s_len * top_k->nb[1], (size_t) s_len * top_k->nb[1],
                    (size_t) t0 * top_k->nb[1]);

            ggml_tensor * zeros = ggml_fill(ctx0, zeros_base, 0.0f);

            ggml_tensor * kq_mask_top_k = ggml_set_rows(ctx0, kq_mask_all, zeros, top_k_3d);
            kq_mask_top_k = ggml_view_4d(ctx0, kq_mask_top_k, kq_mask_top_k->ne[1], kq_mask_top_k->ne[2], 1, 1,
                    kq_mask_top_k->nb[2], kq_mask_top_k->nb[3], kq_mask_top_k->nb[3], 0);
            kq_mask_top_k = ggml_add_inplace(ctx0, kq_mask_top_k, mask_add);

            ggml_tensor * q_s = ggml_view_3d(ctx0, q, q->ne[0], q->ne[1], s_len,
                    q->nb[1], q->nb[2], (size_t) t0 * q->nb[2]);

            ggml_tensor * attn_s = build_attn_mha(q_s, k, v, nullptr, kq_mask_top_k, nullptr, nullptr, kq_scale, il);
            // Force sequential evaluation so ggml-alloc frees tmpl_s & kq_mask_all before next slice.
            ggml_build_forward_expand(gf, attn_s);
            cur = cur ? ggml_concat(ctx0, cur, attn_s, 1) : attn_s;
        }
    } else {
        ggml_tensor * kq_mask = inp->get_kq_mask();

        // prepare new kq mask - starts filled with -INFINITY
        ggml_tensor * kq_mask_all = ggml_fill(ctx0, kq_mask, -INFINITY);

        // reshape KQ mask into tensor with rows of size 1:
        // [n_kv, n_batch, 1, n_stream] -> [1, n_kv, n_batch, n_stream]
        kq_mask_all = ggml_view_4d(ctx0, kq_mask_all, 1, kq_mask_all->ne[0], kq_mask_all->ne[1], kq_mask_all->ne[3], kq_mask_all->nb[0], kq_mask_all->nb[1], kq_mask_all->nb[2], 0);

        // reshape top_k indices: [n_top_k, n_batch, 1, n_stream] -> [n_top_k, n_batch, n_stream, 1]
        ggml_tensor * top_k_3d = ggml_view_4d(ctx0, top_k, top_k->ne[0], top_k->ne[1], top_k->ne[3], 1, top_k->nb[1], top_k->nb[2], top_k->ne[3]*top_k->nb[3], 0);

        // prepare zero-filled tensor with rows of size 1: [1, n_top_k, n_batch, n_stream]
        // build from shared 4B zero_f32 via repeat so ggml-alloc frees it after each layer
        // instead of pinning 10x permanent leaf buffers across full-attention layers.
        ggml_tensor * zeros_base = (qsa_inp != nullptr && qsa_inp->zero_f32 != nullptr)
            ? ggml_repeat_4d(ctx0, qsa_inp->zero_f32, 1, top_k_3d->ne[0], top_k_3d->ne[1], top_k_3d->ne[2])
            : ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 1, top_k_3d->ne[0], top_k_3d->ne[1], top_k_3d->ne[2]);
        if (qsa_inp != nullptr && qsa_inp->zero_f32 != nullptr) {
            ggml_build_forward_expand(gf, zeros_base);
        }
        ggml_tensor * zeros = ggml_fill(ctx0, zeros_base, 0.0f);

        // modify KQ mask by unmasking elements that are in top_k indices
        // ggml_set_rows([1, n_kv, n_batch, n_stream], [1, n_top_k, n_batch, n_stream], [n_top_k, n_batch, n_stream, 1])
        ggml_tensor * kq_mask_top_k = ggml_set_rows(ctx0, kq_mask_all, zeros, top_k_3d);

        // reshape to restore the original shape of KQ mask:
        // [1, n_kv, n_batch, n_stream] -> [n_kv, n_batch, 1, n_stream]
        kq_mask_top_k = ggml_view_4d(ctx0, kq_mask_top_k, kq_mask_top_k->ne[1], kq_mask_top_k->ne[2], 1, kq_mask_top_k->ne[3], kq_mask_top_k->nb[2], kq_mask_top_k->nb[3], kq_mask_top_k->nb[3], 0);

        // combine with the original kq mask in-place on kq_mask_all (avoids a second concurrent
        // [n_kv, n_batch] F16 buffer = saves 64 MiB at 32K@u1024 / 64K@u512 / 128K@u256,
        // while keeping HTP_OP_TOP_K_MASK fusion intact).
        kq_mask_top_k = ggml_add_inplace(ctx0, kq_mask_top_k, kq_mask);

        cur = build_attn_mha(q, k, v, nullptr, kq_mask_top_k, nullptr, nullptr, kq_scale, il);
    }
    cb(cur, "kqv_out", il);

    // the rotation is its own inverse, so undo it on the value side of the output
    if (inp->self_v_rot) {
        cur = llama_mul_mat_hadamard(ctx0, cur, inp->self_v_rot);
    }

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn(
        llm_graph_input_attn_kv * inp,
        const llama_memory_hybrid_idx_context * mctx_hyb,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int *                     sections,
        int                       il) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // indexer reads the same block input as q/k/v; no cache or no ratio means dense
    const bool qsa = mctx_hyb->get_idx() != nullptr && hparams.dsv4_compress_ratios[il] > 0;
    const bool capture_this_layer = capture_qsa_topk &&
        (size_t) il < cparams.qsa_topk_capture.size() && cparams.qsa_topk_capture[il];

    // Flash KV gathers the union of historical cells for the entire ubatch from
    // indexer_top_k-<il>. Per-slice picks would make the streamer prefetch the
    // full history. A Flash KV mode change invalidates the graph layout epoch.
    const auto * attn_ctx = qsa ? mctx_hyb->get_attn() : nullptr;
    const auto * attn_kv  = attn_ctx ? attn_ctx->get_kv() : nullptr;
    const bool can_defer_top_k = attn_kv && !attn_kv->is_flash_streaming() && !capture_this_layer;
    qsa_compact_block_plan compact_bp;
    qsa_compact_block_plan * compact_bp_req = can_defer_top_k ? &compact_bp : nullptr;
    ggml_tensor * top_k = qsa ? build_qsa_top_k(mctx_hyb, cur, inp_pos, inp->get_kq_mask(), sections, il, compact_bp_req) : nullptr;
    const bool use_compact_bp = (compact_bp_req != nullptr && compact_bp.inp != nullptr);
    ggml_tensor * tk_cap_tail = nullptr;
    if (top_k != nullptr && capture_this_layer) {
        ggml_tensor * tk_cap = top_k;
        const uint32_t tail_cap = layer_inp_tail_rows;
        if (tail_cap > 0 && top_k->ne[2] == 1 && top_k->ne[3] == 1 &&
            top_k->ne[1] == n_tokens && top_k->ne[1] > (int64_t) tail_cap) {
            const size_t row0 = (size_t) (top_k->ne[1] - (int64_t) tail_cap);
            tk_cap = ggml_cont(ctx0, ggml_view_2d(ctx0, top_k, top_k->ne[0], (int64_t) tail_cap, top_k->nb[1], row0 * top_k->nb[1]));
            tk_cap_tail = tk_cap;
        }
        // Do not expand top_k eagerly before Q/K/V: build_attn_qsa() expands top_k
        // right before TOP_K_MASK so the block-pick subgraph stays strictly adjacent
        // for fused HTP_TOP_K_MASK_EMIT_TOPK on captured QSA layers.
        res->t_qsa_topk[il] = tk_cap;
    }

    // Qwen3Next uses a single Q projection that outputs query + gate
    ggml_tensor * Qcur_full = build_lora_mm(model.layers[il].wq, cur, model.layers[il].wq_s); // [ (n_embd_head * 2) * n_head, n_tokens ]
    cb(Qcur_full, "Qcur_full", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    cb(Qcur, "Qcur_reshaped", il);

    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    ggml_tensor * Kcur = build_lora_mm(model.layers[il].wk, cur, model.layers[il].wk_s);
    cb(Kcur, "Kcur", il);

    ggml_tensor * Vcur = build_lora_mm(model.layers[il].wv, cur, model.layers[il].wv_s);
    cb(Vcur, "Vcur", il);

    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
        ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cb(gate, "gate_reshaped", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    // Apply IMRoPE
    Qcur = ggml_rope_multi(
            ctx0, Qcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow
            );

    Kcur = ggml_rope_multi(
            ctx0, Kcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow
            );

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    if (top_k || use_compact_bp) {
        cur = build_attn_qsa(inp, Qcur, Kcur, Vcur, top_k, kq_scale, il, use_compact_bp ? &compact_bp : nullptr);
        if (tk_cap_tail != nullptr) {
            ggml_build_forward_expand(gf, tk_cap_tail);
        }
    } else {
        cur = build_attn(inp,
                    nullptr, nullptr, nullptr,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    }
    cb(cur, "attn_pregate", il);

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);

    cur = ggml_mul(ctx0, cur, gate_sigmoid);
    cb(cur, "attn_gated", il);

    cur = build_lora_mm(model.layers[il].wo, cur, model.layers[il].wo_s);
    cb(cur, "attn_output", il);

    return cur;
}
