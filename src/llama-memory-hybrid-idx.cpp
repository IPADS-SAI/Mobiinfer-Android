#include "llama-memory-hybrid-idx.h"

#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-model.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <iterator>
#include <stdexcept>

//
// llama_memory_hybrid_idx
//

llama_memory_hybrid_idx::llama_memory_hybrid_idx(
        const llama_model & model,
                            /* attn */
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                 uint32_t   kv_size,
                 uint32_t   n_pad,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
                            /* recurrent */
                ggml_type   type_r,
                ggml_type   type_s,
                 uint32_t   rs_size,
                            /* common */
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   offload,
                     bool   unified,
                            /* layer filters */
    const layer_filter_cb & filter_attn,
    const layer_filter_cb & filter_recr,
    const layer_filter_cb & filter_idx,
    llama_kv_paged_params   paged) :
    llama_memory_hybrid(
        model,
        type_k, type_v, v_trans, kv_size, n_pad, n_swa, swa_type,
        type_r, type_s, rs_size,
        n_seq_max, n_rs_seq, offload, unified,
        filter_attn, filter_recr, paged),
    hparams_idx(model.hparams),
    mem_idx(filter_idx == nullptr ? nullptr : [&] {
        // MQA with a single key head of indexer_head_size, as llama_kv_cache_dsa shapes its own.
        // The QSA indexer never allocates or reads V tensors; zero head_v so llama_kv_cache skips
        // dead cache_idx_v_l* allocations and state serialization (-20% Qwen4 KV+idx RAM & I/O).
        std::fill(hparams_idx.n_head_kv_arr.begin(), hparams_idx.n_head_kv_arr.end(), 1);
        hparams_idx.n_embd_head_k_full = model.hparams.indexer_head_size;
        hparams_idx.n_embd_head_v_full = 0;
        hparams_idx.n_embd_head_v_swa  = 0;

        LLAMA_LOG_INFO("%s: creating indexer KV cache, size = %u cells\n", __func__, kv_size);

        return new llama_kv_cache(
            model, hparams_idx, type_k, type_v, v_trans, offload, unified,
            kv_size, n_seq_max, n_pad, n_swa, swa_type,
            filter_idx, nullptr, "idx_", paged, /*allow_attn_rot=*/ false);
    }()) {}

llama_memory_context_ptr llama_memory_hybrid_idx::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    // note: repeats llama_memory_hybrid::init_batch, as the indexer needs the attention slot infos that the base context hides
    do {
        balloc.split_reset();

        // follow the recurrent pattern for creating the ubatch splits
        std::vector<llama_ubatch> ubatches;

        while (true) {
            llama_ubatch ubatch;

            if (embd_all) {
                // if all tokens are output, split by sequence
                ubatch = balloc.split_seq(n_ubatch);
            } else {
                if (get_mem_recr()->n_rs_seq > 0) {
                    // [TAG_RECURRENT_ROLLBACK_SPLITS]
                    // TODO: recurrent state rollback does not support equal splits
                    ubatch = balloc.split_seq(n_ubatch);
                } else {
                    // Use non-sequential split when KV cache is unified (needed for hellaswag/winogrande/multiple-choice)
                    const bool unified = (get_mem_attn()->get_n_stream() == 1);
                    ubatch = balloc.split_equal(n_ubatch, !unified);
                }
            }

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        // prepare the recurrent batches first
        if (!get_mem_recr()->prepare(ubatches)) {
            // TODO: will the recurrent cache be in an undefined context at this point?
            LLAMA_LOG_ERROR("%s: failed to prepare recurrent ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // prepare the attention cache
        auto heads_attn = get_mem_attn()->prepare(ubatches);
        if (heads_attn.empty()) {
            LLAMA_LOG_ERROR("%s: failed to prepare attention ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // the indexer uses the attention cache's slot layout; a separate one can drift from it
        llama_kv_cache::slot_info_vec_t heads_idx;
        if (mem_idx) {
            heads_idx = heads_attn;
        }

        return std::make_unique<llama_memory_hybrid_idx_context>(
                this, std::move(heads_attn), std::move(heads_idx), std::move(ubatches));
    } while(false);

    return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_full() {
    return std::make_unique<llama_memory_hybrid_idx_context>(this);
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_update(llama_context * lctx, bool optimize) {
    return std::make_unique<llama_memory_hybrid_idx_context>(this, lctx, optimize);
}

void llama_memory_hybrid_idx::clear(bool data) {
    llama_memory_hybrid::clear(data);

    if (mem_idx) {
        mem_idx->clear(data);
    }
}

size_t llama_memory_hybrid_idx::trim() {
    if (!mem_idx) {
        return llama_memory_hybrid::trim();
    }

    // Qwen4exp QSA requires every live cell position `p` in each stream to satisfy `p < n_kv` (set_input_qsa).
    // Only allow interior page compaction when every stream's post-compaction padded n_kv still covers its max_pos + 1;
    // otherwise reclaim only trailing empty pages (preserving all live cell indices and n_kv).
    if (mem_idx->can_compact_preserving_pos()) {
        return llama_memory_hybrid::trim() + mem_idx->trim();
    }

    return get_mem_attn()->reclaim_trailing_pages(/*min_free_pages_to_shrink=*/ 1) +
           mem_idx->reclaim_trailing_pages(/*min_free_pages_to_shrink=*/ 1);
}

uint32_t llama_memory_hybrid_idx::get_used_cells_max_p1() const {
    const uint32_t attn_used = llama_memory_hybrid::get_used_cells_max_p1();
    return mem_idx ? std::max(attn_used, mem_idx->get_used_cells_max_p1()) : attn_used;
}

uint32_t llama_memory_hybrid_idx::get_n_kv_alloc() const {
    const uint32_t attn_alloc = llama_memory_hybrid::get_n_kv_alloc();
    return mem_idx ? std::max(attn_alloc, mem_idx->get_n_kv_alloc()) : attn_alloc;
}

void llama_memory_hybrid_idx::set_sync_cb(sync_cb_t cb) {
    llama_memory_hybrid::set_sync_cb(cb);
    if (mem_idx) {
        mem_idx->set_sync_cb(std::move(cb));
    }
}

bool llama_memory_hybrid_idx::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    // same order as llama_memory_hybrid::seq_rm: the recurrent cache can refuse, so try it first
    if (!get_mem_recr()->seq_rm(seq_id, p0, p1)) {
        return false;
    }

    if (mem_idx) {
        mem_idx->seq_rm(seq_id, p0, p1);
    }

    return get_mem_attn()->seq_rm(seq_id, p0, p1);
}

bool llama_memory_hybrid_idx::seq_commit_tree(
        llama_seq_id seq_id,
        llama_pos    anchor_pos,
        const int32_t * path_nodes,
        int32_t      path_len) {
    auto * attn = get_mem_attn();
    auto * recr = get_mem_recr();
    if (!recr->can_commit_tree(seq_id, path_nodes, path_len) ||
        !attn->can_commit_tree(seq_id, anchor_pos, path_nodes, path_len) ||
        (mem_idx && !mem_idx->can_commit_tree(seq_id, anchor_pos, path_nodes, path_len))) {
        return false;
    }
    // Keep mem_attn and mem_idx in strict 1:1 physical cell lockstep: when mem_attn uses
    // KV flash streaming while mem_idx stays resident in RAM (or either cache cannot compact),
    // both caches must either compact together or fall back to hole-preserving removal together.
    const bool allow_compact =
        attn->can_compact_tree(seq_id, path_nodes, path_len) &&
        (!mem_idx || mem_idx->can_compact_tree(seq_id, path_nodes, path_len));
    const bool ok_attn = attn->seq_commit_tree_ex(seq_id, anchor_pos, path_nodes, path_len, allow_compact);
    const bool ok_recr = recr->seq_commit_tree(seq_id, anchor_pos, path_nodes, path_len);
    const bool ok_idx  = !mem_idx || mem_idx->seq_commit_tree_ex(seq_id, anchor_pos, path_nodes, path_len, allow_compact);
    return ok_attn && ok_recr && ok_idx;
}

void llama_memory_hybrid_idx::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    llama_memory_hybrid::seq_cp(seq_id_src, seq_id_dst, p0, p1);

    if (mem_idx) {
        mem_idx->seq_cp(seq_id_src, seq_id_dst, p0, p1);
    }
}

void llama_memory_hybrid_idx::seq_keep(llama_seq_id seq_id) {
    llama_memory_hybrid::seq_keep(seq_id);

    if (mem_idx) {
        mem_idx->seq_keep(seq_id);
    }
}

void llama_memory_hybrid_idx::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    llama_memory_hybrid::seq_add(seq_id, p0, p1, shift);

    if (mem_idx) {
        mem_idx->seq_add(seq_id, p0, p1, shift);
    }
}

void llama_memory_hybrid_idx::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    llama_memory_hybrid::seq_div(seq_id, p0, p1, d);

    if (mem_idx) {
        mem_idx->seq_div(seq_id, p0, p1, d);
    }
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_hybrid_idx::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = llama_memory_hybrid::memory_breakdown();

    if (mem_idx) {
        for (const auto & buft_size : mem_idx->memory_breakdown()) {
            mb[buft_size.first] += buft_size.second;
        }
    }

    return mb;
}

size_t llama_memory_hybrid_idx::release_buffers() {
    size_t freed = llama_memory_hybrid::release_buffers();
    if (mem_idx) {
        freed += mem_idx->release_buffers();
    }
    return freed;
}

bool llama_memory_hybrid_idx::ensure_buffers() {
    const bool base_was_evicted = llama_memory_hybrid::is_evicted();
    if (!llama_memory_hybrid::ensure_buffers()) {
        return false;
    }
    if (mem_idx && !mem_idx->ensure_buffers()) {
        if (base_was_evicted) {
            llama_memory_hybrid::release_buffers();
        }
        return false;
    }
    return true;
}

bool llama_memory_hybrid_idx::is_evicted() const {
    return llama_memory_hybrid::is_evicted() || (mem_idx && mem_idx->is_evicted());
}

uint64_t llama_memory_hybrid_idx::buffer_generation() const {
    return llama_memory_hybrid::buffer_generation() + (mem_idx ? mem_idx->buffer_generation() : 0);
}

uint64_t llama_memory_hybrid_idx::clear_generation() const {
    return llama_memory_hybrid::clear_generation() + (mem_idx ? mem_idx->clear_generation() : 0);
}

void llama_memory_hybrid_idx::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    llama_memory_hybrid::state_write(io, seq_id, flags);

    // [TAG_HYBRID_IDX_STATE] the indexer section goes last, so it is a pure suffix: an old reader stops early instead of misparsing it
    // The indexer mirrors the attention cache, so it uses the same PARTIAL_ONLY gate.
    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0) {
        if (mem_idx) {
            mem_idx->state_write(io, seq_id, flags);
        }
    }

}

void llama_memory_hybrid_idx::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    // note: repeats llama_memory_hybrid::state_read
    // the indexer needs the attention cache's cells, and a half-failed restore must leave all three caches alike

    // [TAG_HYBRID_IDX_SINFO]
    // the indexer restore adopts the attention cache's layout instead of searching for cells of its own
    // two find_slot calls agree only while both caches see the same occupancy, which a restore cannot promise
    llama_kv_cache::slot_info_vec_t sinfos_attn;

    try {
        if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0) {
            get_mem_attn()->state_read_sinfo(io, seq_id, flags, mem_idx ? &sinfos_attn : nullptr, nullptr);
        }

        get_mem_recr()->state_read(io, seq_id, flags);

        // [TAG_HYBRID_IDX_STATE] must mirror the write order in state_write
        if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0) {
            if (mem_idx) {
                mem_idx->state_read_sinfo(io, seq_id, flags, nullptr, &sinfos_attn);
            }
        }

    } catch (...) {
        // a half-restored context is the one state the indexer cannot fix by itself: attention holds new cells, the indexer old ones
        // drop what was being restored from all of them, which is a state they do agree on.
        state_drop(seq_id);

        throw;
    }
}

void llama_memory_hybrid_idx::state_drop(llama_seq_id seq_id) {
    // dropped directly, not via seq_rm: the recurrent cache may refuse it and then only the other two get cleared
    if (seq_id < 0) {
        clear(true);

        return;
    }

    get_mem_attn()->seq_rm(seq_id, -1, -1);
    get_mem_recr()->seq_rm(seq_id, -1, -1);

    if (mem_idx) {
        mem_idx->seq_rm(seq_id, -1, -1);
    }
}

llama_kv_cache * llama_memory_hybrid_idx::get_mem_idx() const {
    return mem_idx.get();
}

//
// llama_memory_hybrid_idx_context
//

// streams in each ubatch's slot info, matching get_k/get_v's `ns`
static std::vector<uint32_t> llama_memory_hybrid_idx_ns(const llama_kv_cache::slot_info_vec_t & sinfos) {
    std::vector<uint32_t> res;
    res.reserve(sinfos.size());

    for (const auto & sinfo : sinfos) {
        res.push_back(sinfo.s1 - sinfo.s0 + 1);
    }

    return res;
}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_status status) :
    llama_memory_hybrid_context(status) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_hybrid_idx * mem) :
    llama_memory_hybrid_context(mem),
    mem(mem),
    // graph reservation walks a full context, and qwen4exp builds the sparse attention only when this is set
    // without it the reserved worst case is the dense graph, so ggml-alloc must grow the buffer on the first decode
    ns_ubatch(mem->get_mem_idx() == nullptr ?
        std::vector<uint32_t>() : std::vector<uint32_t>{ mem->get_mem_idx()->get_n_stream() }),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new llama_kv_cache_context(mem->get_mem_idx())) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem,
                  llama_context * lctx,
                           bool   optimize) :
    llama_memory_hybrid_context(mem, lctx, optimize),
    mem(mem) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem,
                slot_info_vec_t   sinfos_attn,
                slot_info_vec_t   sinfos_idx,
      std::vector<llama_ubatch>   ubatches) :
    // note: the base copies the ubatches; ctx_idx gets a copy of its own
    llama_memory_hybrid_context(mem, std::move(sinfos_attn), ubatches),
    mem(mem),
    ns_ubatch(llama_memory_hybrid_idx_ns(sinfos_idx)),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new llama_kv_cache_context(mem->get_mem_idx(), std::move(sinfos_idx), ubatches)) {}

bool llama_memory_hybrid_idx_context::next() {
    if (ctx_idx) {
        ctx_idx->next();
    }

    ++i_cur;

    return llama_memory_hybrid_context::next();
}

bool llama_memory_hybrid_idx_context::apply() {
    bool res = llama_memory_hybrid_context::apply();

    if (res && ctx_idx) {
        res = res && ctx_idx->apply();
    }

    return res;
}

uint64_t llama_memory_hybrid_idx_context::get_storage_gen() const {
    const uint64_t g0 = llama_memory_hybrid_context::get_storage_gen();
    const uint64_t g1 = ctx_idx ? ctx_idx->get_storage_gen() : 0;
    return g0 ^ (g1 * 0x9e3779b97f4a7c15ULL + (g0 << 6) + (g0 >> 2));
}

const llama_kv_cache_context * llama_memory_hybrid_idx_context::get_idx() const {
    return static_cast<const llama_kv_cache_context *>(ctx_idx.get());
}

uint32_t llama_memory_hybrid_idx_context::get_n_stream() const {
    GGML_ASSERT(i_cur < ns_ubatch.size());

    return ns_ubatch[i_cur];
}

void llama_memory_hybrid_idx_context::set_input_qsa(
        ggml_tensor * cell_blk,
        ggml_tensor * blk_cells,
        ggml_tensor * blk_pos,
        ggml_tensor * bias,
        const llama_ubatch * ubatch,
        uint32_t ratio,
        bool blk_bias,
        ggml_tensor * dirty_blk_cells,
        ggml_tensor * dirty_blk_pos,
        ggml_tensor * dirty_bias) const {
    GGML_ASSERT(ratio > 0);
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr);

    GGML_ASSERT(ggml_backend_buffer_is_host(cell_blk->buffer));

    const int64_t n_kv     = cell_blk->ne[0];
    const int64_t n_ns     = cell_blk->ne[1];        // streams in this ubatch
    const int64_t n_blocks = blk_pos->ne[0]/(4*n_ns);
    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t r        = ratio;

    GGML_ASSERT(n_tokens % n_ns == 0);
    const int64_t n_tps = n_tokens/n_ns;             // tokens per stream

    const bool tree_dirty =
        dirty_blk_cells != nullptr && dirty_blk_pos != nullptr && dirty_bias != nullptr &&
        ubatch->n_tree_nodes > 0 && n_ns == 1 && (int64_t) ubatch->n_tree_nodes == n_tps && blk_bias;
    const int64_t n_dirty = tree_dirty ? dirty_bias->ne[0] : 0;
    const int64_t b_min   = tree_dirty ? (ubatch->pos[0] / r) : 0;
    const auto & tree_cells = mem->get_mem_idx()->get_last_tree_cells();
    if (tree_dirty) {
        GGML_ASSERT((int64_t) tree_cells.size() == n_tps);
    }

    int32_t * dst_cell_blk  = (int32_t *) cell_blk->data;
    int32_t * dst_blk_cells = (int32_t *) blk_cells->data;
    int32_t * dst_blk_pos   = (int32_t *) blk_pos->data;
    float   * dst_bias      = (float   *) bias->data;

    // block b covers [b*ratio, (b+1)*ratio), so its first token is at b*ratio
    // all mrope sections carry it: exact for text, approximate for images
    for (int64_t sec = 0; sec < 4; ++sec) {
        for (int64_t s = 0; s < n_ns; ++s) {
            for (int64_t b = 0; b < n_blocks; ++b) {
                dst_blk_pos[sec*(n_blocks*n_ns) + s*n_blocks + b] = (int32_t) (b*r);
            }
        }
    }

    // one pass per stream: cell j is a different token in each, so no mapping is shared
    std::vector<int32_t> blk_of(n_kv);
    std::vector<int32_t> filled(n_blocks);
    std::vector<int32_t> prefix_cell_at;
    if (tree_dirty) {
        prefix_cell_at.assign((size_t) (n_dirty * r), -1);
    }

    for (int64_t s = 0; s < n_ns; ++s) {
        // ubatch index s*n_tps belongs to this stream; ask which cells array it uses
        const llama_seq_id seq_of_stream = ubatch->seq_id[s*n_tps][0];
        const auto & cells = mem->get_mem_idx()->get_cells(seq_of_stream);

        int32_t * cur_cell_blk  = dst_cell_blk  + s*n_kv;
        int32_t * cur_blk_cells = dst_blk_cells + s*(r*n_blocks);

        // an incomplete block cannot be pooled; the bias below forces those tail cells in
        // -1 means no usable block, and block 0 only keeps the gather in range
        std::fill(blk_of.begin(),  blk_of.end(),  -1);
        std::fill(filled.begin(),  filled.end(),   0);
        std::fill(cur_blk_cells, cur_blk_cells + r*n_blocks, 0);

        // a cell no block covers needs its own -inf, which a per-block bias cannot carry
        // every cache path keeps the position below the cell window, so this stays false
        bool oor = false;

        for (int64_t j = 0; j < n_kv; ++j) {
            if (cells.is_empty(j)) {
                continue;
            }

            const llama_pos p = cells.pos_get(j);
            const int64_t   b = p/r;

            if (tree_dirty) {
                bool is_tree_cell = false;
                for (int64_t tk = 0; tk < n_tps; ++tk) {
                    if ((int64_t) tree_cells[tk] == j) {
                        is_tree_cell = true;
                        break;
                    }
                }
                if (b >= b_min && b < b_min + n_dirty) {
                    const int64_t d = b - b_min;
                    blk_of[j] = (int32_t) (n_blocks + d);
                    if (!is_tree_cell && cells.seq_has(j, seq_of_stream)) {
                        prefix_cell_at[(size_t) (d * r + (p % r))] = (int32_t) j;
                    }
                    continue;
                }
                if (is_tree_cell) {
                    continue;
                }
            }

            if (b >= n_blocks) {
                oor = true;
                continue;
            }

            blk_of[j] = (int32_t) b;
            cur_blk_cells[b*r + (p%r)] = (int32_t) j;
            filled[b]++;
        }

        GGML_ASSERT((!blk_bias || !oor) && "qsa: cell position runs past the cell window");

        // per-block mode keeps an unpooled cell's real block, so the block's own -inf reaches it
        // per-cell mode carries that -inf itself and only needs the gather in range
        for (int64_t j = 0; j < n_kv; ++j) {
            if (blk_of[j] >= 0 && blk_of[j] < n_blocks && filled[blk_of[j]] < r && !blk_bias) {
                blk_of[j] = -1;
            }
            cur_cell_blk[j] = blk_of[j] < 0 ? 0 : blk_of[j];
        }

        int32_t * dst_dirty_cells = tree_dirty ? (int32_t *) dirty_blk_cells->data : nullptr;
        int32_t * dst_dirty_pos   = tree_dirty ? (int32_t *) dirty_blk_pos->data   : nullptr;
        float   * dst_dirty_bias  = tree_dirty ? (float   *) dirty_bias->data      : nullptr;
        std::vector<int32_t> anc_cell_at;

        for (int64_t ii = 0; ii < n_tps; ++ii) {
            const int64_t      i      = s*n_tps + ii;
            const llama_seq_id seq_id = ubatch->seq_id[i][0];
            const llama_pos    q      = ubatch->pos[i];

            // the tail is an incomplete block and is always visible, as in the reference
            const llama_pos tail_start = (q + 1)/r*r;

            if (tree_dirty) {
                anc_cell_at = prefix_cell_at;
                for (int32_t cur = (int32_t) ii; cur >= 0; cur = ubatch->tree_parent[cur]) {
                    const llama_pos p = ubatch->pos[cur];
                    const int64_t   b = p / r;
                    if (b >= b_min && b < b_min + n_dirty) {
                        anc_cell_at[(size_t) ((b - b_min) * r + (p % r))] = (int32_t) tree_cells[cur];
                    }
                }
                for (int64_t d = 0; d < n_dirty; ++d) {
                    const int64_t b = b_min + d;
                    int32_t cnt = 0;
                    for (int64_t off = 0; off < r; ++off) {
                        const int32_t c = anc_cell_at[(size_t) (d * r + off)];
                        dst_dirty_cells[(ii * n_dirty + d) * r + off] = (c >= 0) ? c : 0;
                        if (c >= 0) {
                            ++cnt;
                        }
                    }
                    for (int64_t sec = 0; sec < 4; ++sec) {
                        dst_dirty_pos[sec * (n_dirty * n_tps) + ii * n_dirty + d] = (int32_t) (b * r);
                    }
                    dst_dirty_bias[ii * n_dirty + d] =
                        (b * r >= tail_start) ? 1e9f : ((b >= n_blocks || cnt < r) ? -INFINITY : 0.0f);
                }
            }

            if (blk_bias) {
                // a block sits wholly inside or outside the tail, so one value covers it
                // the caller adds the attention mask, which drops empty, foreign and future cells
                float * cur_blk_bias = dst_bias + i*n_blocks;

                for (int64_t b = 0; b < n_blocks; ++b) {
                    // finite, so it can never meet a -inf and produce a nan
                    cur_blk_bias[b] = b*r >= tail_start ? 1e9f : (filled[b] < r ? -INFINITY : 0.0f);
                }

                continue;
            }

            float * cur_bias = dst_bias + i*n_kv;

            for (int64_t j = 0; j < n_kv; ++j) {
                float v = -INFINITY;

                if (!cells.is_empty(j) && cells.seq_has(j, seq_id) && cells.pos_get(j) <= q) {
                    // finite, so it can never meet a -inf and produce a nan
                    v = cells.pos_get(j) >= tail_start ? 1e9f : (blk_of[j] < 0 ? -INFINITY : 0.0f);
                }

                cur_bias[j] = v;
            }
        }
    }
}
