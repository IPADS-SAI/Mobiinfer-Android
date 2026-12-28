#include "llama-memory-hybrid-idx.h"

#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-model.h"
#include "llama-moe-slot.h"
#include "llama-unified-reclaim.h"
#include "llama-model-config.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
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
    }()) {
    init_blk_cache(model);
}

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
        blk_invalidate_all();
        qsa_id_prefix_reset();
        sync_blk_cache_capacity();
    }
}

size_t llama_memory_hybrid_idx::trim() {
    if (!mem_idx) {
        return llama_memory_hybrid::trim();
    }

    size_t freed = 0;
    auto * pool = unified_window ? get_mem_attn()->physical_pool : nullptr;
    const size_t before = pool ? pool->window_backing_bytes() : 0;
    const size_t blocks = pool ? get_blk_cache_bytes() : 0;

    // Qwen4exp QSA requires every live cell position `p` in each stream to satisfy `p < n_kv` (set_input_qsa).
    // Only allow interior page compaction when every stream's post-compaction padded n_kv still covers its max_pos + 1;
    // otherwise reclaim only trailing empty pages (preserving all live cell indices and n_kv).
    if (mem_idx->can_compact_preserving_pos()) {
        freed = llama_memory_hybrid::trim() + mem_idx->trim();
        blk_reset_contiguous_prefix();
        qsa_id_prefix_reset();
    } else {
        freed = get_mem_attn()->reclaim_trailing_pages(/*min_free_pages_to_shrink=*/ 1) +
                mem_idx->reclaim_trailing_pages(/*min_free_pages_to_shrink=*/ 1);
        const uint32_t max_live = std::min(get_mem_attn()->get_alloc_size(), mem_idx->get_alloc_size());
        if (qsa_id_prefix.n_cells > max_live) {
            qsa_id_prefix.n_cells = max_live;
            if (qsa_id_prefix.n_cells == 0) {
                qsa_id_prefix.seq_id = -1;
            }
        }
    }

    const size_t blk_before = pool ? blocks : get_blk_cache_bytes();
    sync_blk_cache_capacity();
    const size_t blk_after = get_blk_cache_bytes();
    if (pool) {
        // A replacement page may coexist with a still-live or quarantined
        // parent. Include the block cache before clamping the net release.
        return llama_unified::trim_credit(before, blk_before, pool->window_backing_bytes(), blk_after);
    }
    if (blk_before > blk_after) {
        freed += (blk_before - blk_after);
    }

    return freed;
}

bool llama_memory_hybrid_idx::reserve(uint32_t min_cells) {
    if (!llama_memory_hybrid::reserve(min_cells)) {
        return false;
    }
    if (!mem_idx) {
        return true;
    }
    if (!mem_idx->reserve(min_cells)) {
        // Partial OOM / failure rollback: release trailing empty pages on both sub-caches
        // without interior compaction so mem_attn and mem_idx stay in 1:1 alloc-size lockstep.
        get_mem_attn()->reclaim_trailing_pages(/*min_free_pages_to_shrink=*/ 1);
        mem_idx->reclaim_trailing_pages(/*min_free_pages_to_shrink=*/ 1);
        sync_blk_cache_capacity();
        return false;
    }
    sync_blk_cache_capacity();
    return true;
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
    blk_sync_cb = cb;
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
        blk_invalidate_range(seq_id, p0, p1);
        qsa_id_prefix_invalidate_range(seq_id, p0, p1);
        sync_blk_cache_capacity();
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
    if (mem_idx) {
        const llama_pos cut = anchor_pos > 0 ? anchor_pos : 0;
        blk_invalidate_range(seq_id, cut, -1);
        qsa_id_prefix_invalidate_range(seq_id, cut, -1);
        sync_blk_cache_capacity();
    }
    return ok_attn && ok_recr && ok_idx;
}

void llama_memory_hybrid_idx::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    llama_memory_hybrid::seq_cp(seq_id_src, seq_id_dst, p0, p1);

    if (mem_idx) {
        mem_idx->seq_cp(seq_id_src, seq_id_dst, p0, p1);
        blk_reset_contiguous_prefix();
        qsa_id_prefix_reset();
    }
}

void llama_memory_hybrid_idx::seq_keep(llama_seq_id seq_id) {
    llama_memory_hybrid::seq_keep(seq_id);

    if (mem_idx) {
        mem_idx->seq_keep(seq_id);
        blk_invalidate_all();
        qsa_id_prefix_reset();
        sync_blk_cache_capacity();
    }
}

void llama_memory_hybrid_idx::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    llama_memory_hybrid::seq_add(seq_id, p0, p1, shift);

    if (mem_idx) {
        mem_idx->seq_add(seq_id, p0, p1, shift);
        if (shift != 0) {
            blk_invalidate_all();
            qsa_id_prefix_reset();
        }
    }
}

void llama_memory_hybrid_idx::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    llama_memory_hybrid::seq_div(seq_id, p0, p1, d);

    if (mem_idx) {
        mem_idx->seq_div(seq_id, p0, p1, d);
        if (d != 1) {
            blk_invalidate_all();
            qsa_id_prefix_reset();
        }
    }
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_hybrid_idx::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = llama_memory_hybrid::memory_breakdown();

    if (mem_idx) {
        for (const auto & buft_size : mem_idx->memory_breakdown()) {
            mb[buft_size.first] += buft_size.second;
        }
    }

    if (blk_cache_enabled && !blk_evicted) {
        for (const auto & grp : blk_groups) {
            if (grp.buf) {
                mb[grp.buft] += ggml_backend_buffer_get_size(grp.buf.get());
            }
        }
    }

    return mb;
}

size_t llama_memory_hybrid_idx::release_buffers() {
    size_t freed = llama_memory_hybrid::release_buffers();
    if (mem_idx) {
        freed += mem_idx->release_buffers();
        qsa_id_prefix_reset();
    }
    if (blk_cache_enabled && !blk_evicted) {
        if (blk_sync_cb) {
            blk_sync_cb();
        }
        for (auto & layer : blk_layers) {
            layer.k = nullptr;
        }
        for (auto & grp : blk_groups) {
            if (grp.buf) {
                freed += ggml_backend_buffer_get_size(grp.buf.get());
                grp.buf.reset();
            }
            grp.ctx.reset();
        }
        blk_kv_alloc = 0;
        blk_evicted  = true;
        blk_invalidate_all();
        ++blk_storage_gen;
        ++blk_buf_gen;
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
    if (blk_cache_enabled && blk_evicted && mem_idx) {
        blk_evicted = false;
        blk_invalidate_all();
        qsa_id_prefix_reset();
        sync_blk_cache_capacity();
    }
    return true;
}

bool llama_memory_hybrid_idx::is_evicted() const {
    return llama_memory_hybrid::is_evicted() || (mem_idx && mem_idx->is_evicted()) ||
           (blk_cache_enabled && blk_evicted);
}

uint64_t llama_memory_hybrid_idx::buffer_generation() const {
    return llama_memory_hybrid::buffer_generation() + (mem_idx ? mem_idx->buffer_generation() : 0) + blk_buf_gen;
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
                blk_invalidate_all();
                qsa_id_prefix_reset();
                sync_blk_cache_capacity();
            }
        }

    } catch (...) {
        // a half-restored context is the one state the indexer cannot fix by itself: attention holds new cells, the indexer old ones
        // drop what was being restored from all of them, which is a state they do agree on.
        const bool rejected_before_mutation =
                (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != 0 &&
                get_mem_recr()->state_read_rejected_without_mutation();
        if (!rejected_before_mutation) {
            state_drop(seq_id);
        }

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
        blk_invalidate_all();
        qsa_id_prefix_reset();
        sync_blk_cache_capacity();
    }
}

llama_kv_cache * llama_memory_hybrid_idx::get_mem_idx() const {
    return mem_idx.get();
}

void llama_memory_hybrid_idx::init_blk_cache(const llama_model & model) {
    if (!mem_idx || model.hparams.indexer_head_size == 0 || mem_idx->get_n_stream() != 1) {
        return;
    }

    const llama_model_config mcfg = llama_model_config::from_env();
    if (!mcfg.qsa_blk_cache) {
        LLAMA_LOG_INFO("%s: QSA pooled block-key cache disabled via LLAMA_QSA_BLK_CACHE=0\n", __func__);
        return;
    }

    blk_type = mcfg.qsa_blk_cache_f32 ? GGML_TYPE_F32 : GGML_TYPE_F16;

    const uint32_t idx_dim = model.hparams.indexer_head_size;
    std::map<ggml_backend_buffer_type_t, std::vector<uint32_t>> buft_layers;

    for (uint32_t il : mem_idx->get_layer_ids()) {
        if (il >= model.hparams.dsv4_compress_ratios.size()) {
            continue;
        }
        const uint32_t ratio = model.hparams.dsv4_compress_ratios[il];
        if (ratio == 0) {
            continue;
        }

        ggml_tensor * tk = mem_idx->get_k_storage((int32_t) il);
        ggml_backend_buffer_type_t buft = (tk && tk->buffer)
            ? ggml_backend_buffer_get_type(tk->buffer)
            : ggml_backend_cpu_buffer_type();

        const uint32_t idx = (uint32_t) blk_layers.size();
        blk_layer bl;
        bl.il       = il;
        bl.ratio    = ratio;
        bl.n_embd_k = idx_dim;
        bl.buft     = buft;
        bl.k        = nullptr;
        blk_layers.push_back(bl);
        blk_map_layer_ids[(int32_t) il] = idx;
        buft_layers[buft].push_back(idx);
    }

    if (blk_layers.empty()) {
        return;
    }

    blk_kv_max        = mem_idx->get_size();
    blk_kv_alloc      = 0;
    blk_indexer_top_k = model.hparams.indexer_top_k;
    blk_no_alloc      = model.hparams.no_alloc;

    for (const auto & bl : blk_layers) {
        if (blk_states.find(bl.ratio) == blk_states.end()) {
            blk_ratio_state st;
            st.ratio        = bl.ratio;
            st.n_blocks_max = (blk_kv_max + bl.ratio - 1) / bl.ratio;
            st.valid.assign(st.n_blocks_max, 0);
            blk_states.emplace(bl.ratio, std::move(st));
            blk_ratios.push_back(bl.ratio);
        }
    }

    // Group layers per backend buffer type to match llama_kv_cache's static mbuf budget
    // (<= 160 MiB per group at full 1M context, well below Hexagon's 1 GiB opt_mbuf_static).
    constexpr size_t k_min_group_full_bytes    = 40u * 1024u * 1024u;
    constexpr size_t k_base_groups_per_buft    = 8;
    constexpr size_t k_abs_max_groups_per_buft = 32;
    constexpr size_t k_target_max_group_bytes  = 160u * 1024u * 1024u;

    for (auto & [buft, idx_list] : buft_layers) {
        size_t total_full_bytes = 0;
        for (uint32_t idx : idx_list) {
            const auto & bl = blk_layers[idx];
            const uint32_t nb_max = (blk_kv_max + bl.ratio - 1) / bl.ratio;
            total_full_bytes += ggml_row_size(blk_type, bl.n_embd_k) * (size_t) nb_max;
        }
        size_t target_group_bytes = k_target_max_group_bytes;
        const size_t buft_max = ggml_backend_buft_get_max_size(buft);
        if (buft_max >= 64u * 1024u * 1024u) {
            target_group_bytes = std::min(target_group_bytes, buft_max / 2);
        }
        size_t desired_groups = 1;
        if (total_full_bytes > k_min_group_full_bytes) {
            const size_t floor_groups = (total_full_bytes + k_min_group_full_bytes - 1) / k_min_group_full_bytes;
            desired_groups = std::min(floor_groups, k_base_groups_per_buft);
        }
        if (total_full_bytes > target_group_bytes) {
            const size_t size_groups = (total_full_bytes + target_group_bytes - 1) / target_group_bytes;
            desired_groups = std::max(desired_groups, size_groups);
        }
        const size_t n_groups = std::min(idx_list.size(), std::min(desired_groups, k_abs_max_groups_per_buft));
        for (size_t g = 0; g < n_groups; ++g) {
            const size_t b = (g * idx_list.size()) / n_groups;
            const size_t e = ((g + 1) * idx_list.size()) / n_groups;
            blk_storage_group grp;
            grp.buft = buft;
            grp.layer_indices.assign(idx_list.begin() + b, idx_list.begin() + e);
            blk_groups.push_back(std::move(grp));
        }
    }

    blk_cache_enabled = true;
    blk_evicted       = false;

    const uint32_t init_alloc = mem_idx->get_alloc_size();
    if (!blk_resize_storage(init_alloc)) {
        return;
    }

    const size_t cur_bytes = get_blk_cache_bytes();
    const double scale_full = init_alloc > 0 ? (double) blk_kv_max / (double) init_alloc : 1.0;
    LLAMA_LOG_INFO("%s: QSA pooled block-key cache enabled (%s, %zu layers, %zu groups, %u/%u cells): "
                   "initial = %.2f MiB (full %.2f MiB)\n",
                   __func__, ggml_type_name(blk_type), blk_layers.size(), blk_groups.size(),
                   init_alloc, blk_kv_max,
                   (double) cur_bytes / (1024.0 * 1024.0),
                   ((double) cur_bytes * scale_full) / (1024.0 * 1024.0));
}

void llama_memory_hybrid_idx::disable_blk_cache_on_oom() {
    if (blk_sync_cb) {
        blk_sync_cb();
    }
    for (auto & layer : blk_layers) {
        layer.k = nullptr;
    }
    for (auto & grp : blk_groups) {
        grp.buf.reset();
        grp.ctx.reset();
    }
    blk_cache_enabled = false;
    blk_evicted       = false;
    blk_kv_alloc      = 0;
    blk_invalidate_all();
    ++blk_storage_gen;
    ++blk_buf_gen;
}

bool llama_memory_hybrid_idx::blk_resize_storage(uint32_t new_kv_alloc) {
    if (!blk_cache_enabled || blk_evicted) {
        return true;
    }
    if (new_kv_alloc == blk_kv_alloc && (new_kv_alloc == 0 || (!blk_layers.empty() && blk_layers[0].k != nullptr))) {
        return true;
    }

    if (blk_kv_alloc > 0 && blk_sync_cb) {
        blk_sync_cb();
    }

    if (new_kv_alloc == 0) {
        for (auto & layer : blk_layers) {
            layer.k = nullptr;
        }
        for (auto & grp : blk_groups) {
            grp.buf.reset();
            grp.ctx.reset();
        }
        blk_kv_alloc = 0;
        blk_invalidate_all();
        ++blk_storage_gen;
        ++blk_buf_gen;
        return true;
    }

    // Determine highest valid block index per ratio so we only copy live valid rows.
    std::map<uint32_t, uint32_t> max_valid_p1;
    for (const auto & [ratio, st] : blk_states) {
        uint32_t hi = 0;
        const uint32_t start = std::min(st.valid_max_p1, st.n_blocks_max);
        for (uint32_t b = start; b > 0; --b) {
            if (st.valid[b - 1]) {
                hi = b;
                break;
            }
        }
        max_valid_p1[ratio] = hi;
    }

    std::vector<uint8_t> staging;
    constexpr size_t k_max_staging_bytes = 4u * 1024u * 1024u;

    for (auto & grp : blk_groups) {
        const size_t n_tensors = grp.layer_indices.size();
        ggml_init_params params = {
            /*.mem_size   =*/ ggml_tensor_overhead() * (n_tensors + 1),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr new_ctx(ggml_init(params));
        if (!new_ctx) {
            LLAMA_LOG_WARN("%s: failed to create ggml context for QSA block-key cache (%u cells); falling back to uncached QSA\n",
                           __func__, new_kv_alloc);
            disable_blk_cache_on_oom();
            return false;
        }

        std::vector<ggml_tensor *> new_tensors;
        new_tensors.reserve(n_tensors);
        for (uint32_t idx : grp.layer_indices) {
            const auto & bl = blk_layers[idx];
            // +1 trailing scratch row at index new_nb absorbs no-op padding writes when
            // n_dirty < m_blk (including n_dirty == 0) so graph topology stays 100% constant.
            const uint32_t new_nb = (new_kv_alloc + bl.ratio - 1) / bl.ratio;
            ggml_tensor * t = ggml_new_tensor_2d(new_ctx.get(), blk_type, bl.n_embd_k, new_nb + 1);
            ggml_format_name(t, "cache_idx_blk_k_l%u", bl.il);
            new_tensors.push_back(t);
        }

        ggml_backend_buffer_t raw_buf = nullptr;
        if (blk_no_alloc) {
            raw_buf = ggml_backend_buft_alloc_buffer(grp.buft, 0);
            if (raw_buf) {
                for (ggml_tensor * t : new_tensors) {
                    t->buffer = raw_buf;
                }
            }
        } else {
            raw_buf = ggml_backend_alloc_ctx_tensors_from_buft(new_ctx.get(), grp.buft);
        }

        if (!raw_buf) {
            LLAMA_LOG_WARN("%s: OOM allocating QSA block-key cache group (%u cells); disabling cache and falling back to uncached QSA\n",
                           __func__, new_kv_alloc);
            disable_blk_cache_on_oom();
            return false;
        }

        ggml_backend_buffer_ptr new_buf(raw_buf);
        if (!blk_no_alloc) {
            ggml_backend_buffer_clear(new_buf.get(), 0);

            for (size_t i = 0; i < n_tensors; ++i) {
                const uint32_t idx = grp.layer_indices[i];
                const auto & bl = blk_layers[idx];
                ggml_tensor * old_t = bl.k;
                ggml_tensor * new_t = new_tensors[i];
                if (!old_t || blk_kv_alloc == 0) {
                    continue;
                }
                const uint32_t old_nb = (blk_kv_alloc + bl.ratio - 1) / bl.ratio;
                const uint32_t new_nb = (new_kv_alloc + bl.ratio - 1) / bl.ratio;
                const uint32_t copy_nb = std::min({ old_nb, new_nb, max_valid_p1[bl.ratio] });
                if (copy_nb == 0) {
                    continue;
                }
                const size_t row_bytes  = ggml_row_size(blk_type, bl.n_embd_k);
                const uint32_t chunk_nb = (uint32_t) std::max<size_t>(1, k_max_staging_bytes / std::max<size_t>(1, row_bytes));
                staging.resize(std::min<size_t>(copy_nb, chunk_nb) * row_bytes);
                for (uint32_t b0 = 0; b0 < copy_nb; b0 += chunk_nb) {
                    const uint32_t bn   = std::min<uint32_t>(chunk_nb, copy_nb - b0);
                    const size_t   offs = (size_t) b0 * row_bytes;
                    const size_t   len  = (size_t) bn * row_bytes;
                    ggml_backend_tensor_get(old_t, staging.data(), offs, len);
                    ggml_backend_tensor_set(new_t, staging.data(), offs, len);
                }
            }
        }

        for (size_t i = 0; i < n_tensors; ++i) {
            blk_layers[grp.layer_indices[i]].k = new_tensors[i];
        }
        grp.ctx = std::move(new_ctx);
        grp.buf = std::move(new_buf);
    }

    if (new_kv_alloc < blk_kv_alloc) {
        for (auto & [ratio, st] : blk_states) {
            const uint32_t new_nb = (new_kv_alloc + ratio - 1) / ratio;
            const uint32_t end    = std::min(st.valid_max_p1, st.n_blocks_max);
            if (new_nb < end) {
                std::fill(st.valid.begin() + new_nb, st.valid.begin() + end, 0);
                st.valid_max_p1 = new_nb;
            }
            if (new_nb < st.valid_prefix_blks) {
                st.valid_prefix_blks = new_nb;
            }
        }
    }

    blk_kv_alloc = new_kv_alloc;
    ++blk_storage_gen;
    ++blk_buf_gen;
    return true;
}

void llama_memory_hybrid_idx::sync_blk_cache_capacity() {
    if (!blk_cache_enabled || blk_evicted || !mem_idx) {
        return;
    }
    const uint32_t idx_alloc = mem_idx->get_alloc_size();
    if (idx_alloc != blk_kv_alloc) {
        blk_resize_storage(idx_alloc);
    }
}

void llama_memory_hybrid_idx::qsa_id_prefix_reset() {
    qsa_id_prefix.seq_id  = -1;
    qsa_id_prefix.n_cells = 0;
}

void llama_memory_hybrid_idx::qsa_id_prefix_invalidate_range(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    if (qsa_id_prefix.n_cells == 0) {
        return;
    }
    if (seq_id >= 0 && qsa_id_prefix.seq_id >= 0 && seq_id != qsa_id_prefix.seq_id) {
        return;
    }
    if (p0 < 0) {
        qsa_id_prefix_reset();
        return;
    }
    if (p1 >= 0 && p0 >= p1) {
        return;
    }
    const uint32_t cut = (uint32_t) p0;
    if (cut < qsa_id_prefix.n_cells) {
        qsa_id_prefix.n_cells = cut;
        if (qsa_id_prefix.n_cells == 0) {
            qsa_id_prefix.seq_id = -1;
        }
    }
}

void llama_memory_hybrid_idx::update_qsa_identity_prefix(
        const llama_ubatch & ubatch,
        const llama_kv_cache::slot_info & sinfo_attn,
        const llama_kv_cache::slot_info & sinfo_idx,
        uint32_t n_stream) {
    if (!mem_idx || n_stream != 1) {
        qsa_id_prefix_reset();
        return;
    }
    if (ubatch.n_tokens == 0 || !ubatch.pos || !ubatch.seq_id || !ubatch.n_seq_id) {
        return;
    }
    const bool have_cells =
        sinfo_attn.n_stream() == 1 && sinfo_idx.n_stream() == 1 &&
        sinfo_attn.idxs[0].size() == ubatch.n_tokens &&
        sinfo_idx.idxs[0].size()  == ubatch.n_tokens;
    if (!have_cells) {
        qsa_id_prefix_reset();
        return;
    }

    // Clamp prefix below any cell or position written by this ubatch before re-advancing.
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        const uint32_t ca = sinfo_attn.idxs[0][i];
        const uint32_t ci = sinfo_idx.idxs[0][i];
        if (ca < qsa_id_prefix.n_cells) {
            qsa_id_prefix.n_cells = ca;
        }
        if (ci < qsa_id_prefix.n_cells) {
            qsa_id_prefix.n_cells = ci;
        }
        if (ubatch.pos[i] < 0) {
            qsa_id_prefix.n_cells = 0;
        } else if ((uint32_t) ubatch.pos[i] < qsa_id_prefix.n_cells) {
            qsa_id_prefix.n_cells = (uint32_t) ubatch.pos[i];
        }
    }
    if (qsa_id_prefix.n_cells == 0) {
        qsa_id_prefix.seq_id = -1;
    }

    if (ubatch.n_tree_nodes > 0 || ubatch.n_seqs_unq != 1 ||
        ubatch.n_seq_id[0] != 1 || ubatch.seq_id[0] == nullptr) {
        return;
    }
    const llama_seq_id seq0 = ubatch.seq_id[0][0];
    if (!ubatch.equal_seqs()) {
        for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
            if (ubatch.n_seq_id[i] != 1 || ubatch.seq_id[i] == nullptr || ubatch.seq_id[i][0] != seq0) {
                return;
            }
        }
    } else if (ubatch.n_seqs != 1) {
        return;
    }

    if (qsa_id_prefix.n_cells == 0) {
        qsa_id_prefix.seq_id = seq0;
    } else if (qsa_id_prefix.seq_id != seq0) {
        return;
    }

    const auto & attn_cells = get_mem_attn()->get_cells(seq0);
    const auto & idx_cells  = mem_idx->get_cells(seq0);
    const uint32_t lim = std::min({
        attn_cells.size(),
        idx_cells.size(),
        attn_cells.used_max_p1(),
        idx_cells.used_max_p1(),
    });
    uint32_t j = qsa_id_prefix.n_cells;
    while (j < lim) {
        if (attn_cells.is_empty(j) || idx_cells.is_empty(j)) {
            break;
        }
        if (!attn_cells.seq_has(j, seq0) || attn_cells.seq_count(j) != 1) {
            break;
        }
        if (attn_cells.pos_get(j) != (llama_pos) j || idx_cells.pos_get(j) != (llama_pos) j) {
            break;
        }
        ++j;
    }
    qsa_id_prefix.n_cells = j;
    if (j == 0) {
        qsa_id_prefix.seq_id = -1;
    }
}

uint32_t llama_memory_hybrid_idx::get_qsa_identity_prefix_cells(llama_seq_id seq_id) const {
    if (qsa_id_prefix.n_cells == 0 || qsa_id_prefix.seq_id != seq_id) {
        return 0;
    }
    return qsa_id_prefix.n_cells;
}

const int32_t * llama_memory_hybrid_idx::get_qsa_identity_iota(uint32_t n_cells) const {
    if (qsa_identity_iota.size() < n_cells) {
        const uint32_t old_sz = (uint32_t) qsa_identity_iota.size();
        qsa_identity_iota.resize(n_cells);
        for (uint32_t i = old_sz; i < n_cells; ++i) {
            qsa_identity_iota[i] = (int32_t) i;
        }
    }
    return qsa_identity_iota.data();
}

void llama_memory_hybrid_idx::blk_invalidate_all() {
    for (auto & [ratio, st] : blk_states) {
        const uint32_t end = std::min(st.valid_max_p1, st.n_blocks_max);
        if (end > 0) {
            std::fill(st.valid.begin(), st.valid.begin() + end, 0);
        }
        st.valid_max_p1      = 0;
        st.valid_prefix_blks = 0;
    }
}

void llama_memory_hybrid_idx::blk_reset_contiguous_prefix() {
    for (auto & [ratio, st] : blk_states) {
        st.valid_prefix_blks = 0;
    }
}

void llama_memory_hybrid_idx::blk_invalidate_range(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    GGML_UNUSED(seq_id); // blk_cache is only enabled for n_stream == 1
    if (blk_states.empty()) {
        return;
    }
    const llama_pos lo = (p0 < 0) ? 0 : p0;
    if (p1 >= 0 && lo >= p1) {
        return;
    }
    for (auto & [ratio, st] : blk_states) {
        if (st.n_blocks_max == 0) {
            continue;
        }
        const uint32_t b0 = (uint32_t) std::min<int64_t>((int64_t) st.n_blocks_max, (int64_t) lo / (int64_t) ratio);
        if (b0 < st.valid_prefix_blks) {
            st.valid_prefix_blks = b0;
        }
        const uint32_t hi = std::min(st.valid_max_p1, st.n_blocks_max);
        if (hi == 0 || b0 >= hi) {
            continue;
        }
        const uint32_t b1 = (p1 < 0)
            ? (hi - 1u)
            : (uint32_t) std::min<int64_t>((int64_t) hi - 1, (int64_t) (p1 - 1) / (int64_t) ratio);
        if (b0 <= b1) {
            std::fill(st.valid.begin() + b0, st.valid.begin() + b1 + 1, 0);
            if (b1 + 1u == hi) {
                st.valid_max_p1 = b0;
            }
        }
    }
}

void llama_memory_hybrid_idx::blk_invalidate_ubatch(
        const llama_ubatch & ubatch,
        const llama_kv_cache::slot_info * sinfo) {
    if (blk_states.empty() || !ubatch.pos) {
        return;
    }
    const bool have_cells =
        sinfo != nullptr &&
        sinfo->n_stream() == 1 &&
        sinfo->idxs[0].size() == ubatch.n_tokens;

    for (auto & [ratio, st] : blk_states) {
        if (!have_cells) {
            st.valid_prefix_blks = 0;
        }
        for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
            const llama_pos p = ubatch.pos[i];
            if (p < 0) {
                st.valid_prefix_blks = 0;
                continue;
            }
            const uint32_t pb = (uint32_t) ((int64_t) p / (int64_t) ratio);
            if (pb < st.n_blocks_max) {
                st.valid[pb] = 0;
            }
            if (pb < st.valid_prefix_blks) {
                st.valid_prefix_blks = pb;
            }
            if (have_cells) {
                const uint32_t cb = sinfo->idxs[0][i] / ratio;
                if (cb < st.valid_prefix_blks) {
                    st.valid_prefix_blks = cb;
                    if (cb < st.n_blocks_max) {
                        st.valid[cb] = 0;
                    }
                }
            }
        }
    }
}

void llama_memory_hybrid_idx::blk_mark_valid(
        uint32_t ratio,
        const std::vector<int32_t> & blocks,
        uint32_t contiguous_verified_blks) {
    auto it = blk_states.find(ratio);
    if (it == blk_states.end()) {
        return;
    }
    auto & st = it->second;
    for (int32_t b : blocks) {
        if (b >= 0 && (uint32_t) b < st.n_blocks_max) {
            st.valid[(size_t) b] = 1;
            if ((uint32_t) b + 1u > st.valid_max_p1) {
                st.valid_max_p1 = (uint32_t) b + 1u;
            }
        }
    }
    if (contiguous_verified_blks > st.valid_prefix_blks) {
        const uint32_t lim = std::min(contiguous_verified_blks, st.n_blocks_max);
        while (st.valid_prefix_blks < lim && st.valid[st.valid_prefix_blks] != 0) {
            ++st.valid_prefix_blks;
        }
    }
    blk_updates_total += (uint64_t) blocks.size();
}

void llama_memory_hybrid_idx::blk_advance_contiguous_prefix(
        uint32_t ratio,
        uint32_t contiguous_verified_blks) {
    auto it = blk_states.find(ratio);
    if (it == blk_states.end()) {
        return;
    }
    auto & st = it->second;
    if (contiguous_verified_blks > st.valid_prefix_blks) {
        const uint32_t lim = std::min(contiguous_verified_blks, st.n_blocks_max);
        while (st.valid_prefix_blks < lim && st.valid[st.valid_prefix_blks] != 0) {
            ++st.valid_prefix_blks;
        }
    }
}

bool llama_memory_hybrid_idx::blk_is_valid(uint32_t ratio, uint32_t b) const {
    const auto it = blk_states.find(ratio);
    if (it == blk_states.end() || b >= it->second.n_blocks_max) {
        return false;
    }
    return it->second.valid[b] != 0;
}

llama_memory_hybrid_idx::blk_valid_view llama_memory_hybrid_idx::get_blk_valid_view(uint32_t ratio) const {
    const auto it = blk_states.find(ratio);
    if (it == blk_states.end()) {
        return {};
    }
    return { it->second.valid.data(), it->second.n_blocks_max, it->second.valid_prefix_blks };
}

const std::vector<uint32_t> & llama_memory_hybrid_idx::get_blk_ratios() const {
    return blk_ratios;
}

bool llama_memory_hybrid_idx::has_blk_cache() const {
    return blk_cache_enabled && !blk_evicted && blk_kv_alloc > 0;
}

bool llama_memory_hybrid_idx::has_blk_cache_layer(int32_t il) const {
    if (!has_blk_cache()) {
        return false;
    }
    const auto it = blk_map_layer_ids.find(il);
    return it != blk_map_layer_ids.end() && blk_layers[it->second].k != nullptr;
}

ggml_type llama_memory_hybrid_idx::get_blk_cache_type() const {
    return blk_type;
}

uint32_t llama_memory_hybrid_idx::get_blk_kv_alloc() const {
    return blk_kv_alloc;
}

uint32_t llama_memory_hybrid_idx::get_blk_n_blocks_alloc(uint32_t ratio) const {
    if (!has_blk_cache() || ratio == 0) {
        return 0;
    }
    return (blk_kv_alloc + ratio - 1) / ratio;
}

uint32_t llama_memory_hybrid_idx::get_indexer_top_k() const {
    return blk_indexer_top_k;
}

uint64_t llama_memory_hybrid_idx::get_blk_storage_gen() const {
    return blk_storage_gen;
}

size_t llama_memory_hybrid_idx::get_blk_cache_bytes() const {
    if (!blk_cache_enabled || blk_evicted) {
        return 0;
    }
    size_t total = 0;
    for (const auto & grp : blk_groups) {
        if (grp.buf) {
            total += ggml_backend_buffer_get_size(grp.buf.get());
        }
    }
    return total;
}

uint64_t llama_memory_hybrid_idx::get_blk_cache_valid_count(uint32_t ratio) const {
    const auto it = blk_states.find(ratio);
    if (it == blk_states.end()) {
        return 0;
    }
    uint64_t cnt = 0;
    for (uint8_t v : it->second.valid) {
        cnt += (v != 0) ? 1u : 0u;
    }
    return cnt;
}

uint64_t llama_memory_hybrid_idx::get_blk_cache_updates_total() const {
    return blk_updates_total;
}

ggml_tensor * llama_memory_hybrid_idx::cpy_blk_k(
        ggml_context * ctx,
        ggml_tensor *  k_blk_cur,
        ggml_tensor *  blk_idxs,
        int32_t        il) const {
    const uint32_t idx = blk_map_layer_ids.at(il);
    ggml_tensor * k_dst = blk_layers[idx].k;
    GGML_ASSERT(k_dst != nullptr);
    GGML_ASSERT(k_blk_cur->ne[0] == k_dst->ne[0] && k_blk_cur->ne[1] == 1);

    ggml_tensor * src_2d = ggml_view_2d(ctx, k_blk_cur, k_blk_cur->ne[0], k_blk_cur->ne[2], k_blk_cur->nb[2], 0);
    return ggml_set_rows(ctx, k_dst, src_2d, blk_idxs);
}

ggml_tensor * llama_memory_hybrid_idx::get_blk_k(
        ggml_context * ctx,
        int32_t        il,
        uint32_t       n_blocks) const {
    const uint32_t idx = blk_map_layer_ids.at(il);
    ggml_tensor * k_dst = blk_layers[idx].k;
    GGML_ASSERT(k_dst != nullptr);
    GGML_ASSERT((int64_t) n_blocks < k_dst->ne[1]);

    return ggml_view_3d(ctx, k_dst, k_dst->ne[0], n_blocks, 1, k_dst->nb[1], k_dst->nb[2], 0);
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
    is_full_ctx(true),
    // graph reservation walks a full context, and qwen4exp builds the sparse attention only when this is set
    // without it the reserved worst case is the dense graph, so ggml-alloc must grow the buffer on the first decode
    ns_ubatch(mem->get_mem_idx() == nullptr ?
        std::vector<uint32_t>() : std::vector<uint32_t>{ mem->get_mem_idx()->get_n_stream() }),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new llama_kv_cache_context(mem->get_mem_idx())) {
    if (ctx_idx && mem->unified_window) {
        align_kv_width();
    }
}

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
    is_full_ctx(false),
    ns_ubatch(llama_memory_hybrid_idx_ns(sinfos_idx)),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new llama_kv_cache_context(mem->get_mem_idx(), std::move(sinfos_idx), ubatches)) {}

bool llama_memory_hybrid_idx_context::next() {
    step_plans.clear();

    if (ctx_idx) {
        ctx_idx->next();
    }

    ++i_cur;

    return llama_memory_hybrid_context::next();
}

// A pinned minimum (or a full graph reservation) can round the two widths
// differently if one paged cache retained capacity after a failed allocation.
// Only narrow padding; never hide a live slot.
bool llama_memory_hybrid_idx_context::align_kv_width() {
    auto * attn = get_attn();
    auto * idx  = static_cast<llama_kv_cache_context *>(ctx_idx.get());
    if (attn->get_n_kv() == idx->get_n_kv()) {
        return true;
    }
    const uint32_t common = std::min(attn->get_n_kv(), idx->get_n_kv());
    if (!is_full_ctx && common < mem->get_used_cells_max_p1()) {
        return false;
    }
    attn->limit_n_kv(common);
    idx->limit_n_kv(common);
    return true;
}

bool llama_memory_hybrid_idx_context::apply() {
    step_plans.clear();

    if (!is_full_ctx && mem && mem->unified_window && ctx_idx &&
        mem->get_mem_attn()->can_revert_append() && mem->get_mem_idx()->can_revert_append()) {
        // Mark the attempt before copying metadata. If one of the copies
        // runs out of memory, no slot has changed and there is nothing to undo.
        auto & before = before_apply.emplace();
        before.attn      = mem->get_mem_attn()->save_append_state();
        before.idx       = mem->get_mem_idx()->save_append_state();
        before.recurrent = mem->get_mem_recr()->save_slot_state();
        before.prefix    = mem->qsa_id_prefix;
        before.captured  = true;
    }

    bool res = llama_memory_hybrid_context::apply();

    if (res && ctx_idx) {
        res = res && ctx_idx->apply();
    }

    if (res && mem && ctx_idx) {
        if (mem->unified_window && !align_kv_width()) {
            return false;
        }
        mem->sync_blk_cache_capacity();
        if (!is_full_ctx) {
            const auto & sinfo_idx  = get_idx()->get_current_sinfo();
            const auto & sinfo_attn = get_attn()->get_current_sinfo();
            mem->update_qsa_identity_prefix(get_ubatch(), sinfo_attn, sinfo_idx, get_n_stream());
            if (mem->has_blk_cache()) {
                mem->blk_invalidate_ubatch(get_ubatch(), &sinfo_idx);
                prepare_qsa_step_plans();
            }
        }
    }

    return res;
}

void llama_memory_hybrid_idx_context::commit_apply() {
    before_apply.reset();
}

bool llama_memory_hybrid_idx_context::revert_apply() {
    if (!before_apply) {
        return false;
    }
    if (!before_apply->captured) {
        before_apply.reset();
        return true;
    }
    // No graph ran. Removing the range via seq_rm would ask for an RS
    // snapshot from a graph that never produced one. Rewind just the slots.
    auto & before = *before_apply;
    const auto attn_pages = before.attn.allocated;
    const auto idx_pages  = before.idx.allocated;
    mem->get_mem_attn()->revert_append(get_attn()->get_current_sinfo(), std::move(before.attn));
    mem->get_mem_idx()->revert_append(get_idx()->get_current_sinfo(), std::move(before.idx));
    mem->get_mem_recr()->restore_slot_state(std::move(before.recurrent));
    mem->qsa_id_prefix = before.prefix;
    // Keep invalidated pooled blocks invalid. The retry will rebuild them.
    step_plans.clear();
    before_apply.reset();

    // Shrink only after restoring both logical views. A failed resize can
    // keep extra pages in one cache, so the graph must use their common width.
    if (mem->get_mem_attn()->get_n_pages_alloc() > attn_pages ||
        mem->get_mem_idx()->get_n_pages_alloc() > idx_pages) {
        mem->get_mem_attn()->release_append_growth(attn_pages);
        mem->get_mem_idx()->release_append_growth(idx_pages);
        mem->sync_blk_cache_capacity();
    }
    return true;
}

uint64_t llama_memory_hybrid_idx_context::get_storage_gen() const {
    const uint64_t g0 = llama_memory_hybrid_context::get_storage_gen();
    const uint64_t g1 = ctx_idx ? ctx_idx->get_storage_gen() : 0;
    const uint64_t g2 = mem ? mem->get_blk_storage_gen() : 0;
    uint64_t h = g0 ^ (g1 * 0x9e3779b97f4a7c15ULL + (g0 << 6) + (g0 >> 2));
    h ^= (g2 * 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2));
    return h;
}

void llama_memory_hybrid_idx_context::on_compute_success() {
    if (!mem || is_full_ctx) {
        return;
    }
    for (auto & [ratio, plan] : step_plans) {
        if (!plan.can_use_cache) {
            continue;
        }
        if (plan.submitted && !plan.dirty_blks.empty()) {
            mem->blk_mark_valid(ratio, plan.dirty_blks, plan.contiguous_verified_blks);
            plan.submitted = false;
        } else if (plan.contiguous_verified_blks > 0) {
            mem->blk_advance_contiguous_prefix(ratio, plan.contiguous_verified_blks);
        }
    }
}

void llama_memory_hybrid_idx_context::prepare_qsa_step_plans() {
    step_plans.clear();

    if (!mem || !mem->has_blk_cache() || !ctx_idx || is_full_ctx) {
        return;
    }
    if (i_cur >= ns_ubatch.size() || ns_ubatch[i_cur] != 1) {
        return;
    }

    const llama_ubatch & ubatch = get_ubatch();
    const int64_t n_tps = (int64_t) ubatch.n_tokens;
    const int64_t n_kv  = get_idx()->get_n_kv();
    if (n_tps <= 0 || n_kv <= 0 || !ubatch.pos || !ubatch.seq_id || !ubatch.seq_id[0]) {
        return;
    }

    const llama_seq_id seq0 = ubatch.seq_id[0][0];
    const auto & cells = mem->get_mem_idx()->get_cells(seq0);
    const uint32_t used_p1 = std::min<uint32_t>((uint32_t) n_kv, cells.used_max_p1());

    const bool tree_active = (ubatch.n_tree_nodes > 0 && (int64_t) ubatch.n_tree_nodes == n_tps);
    const auto & tree_cells = mem->get_mem_idx()->get_last_tree_cells();
    if (tree_active && (int64_t) tree_cells.size() != n_tps) {
        return;
    }

    struct dirty_cell_entry {
        int32_t blk;
        int32_t off;
        int32_t cell;
    };

    for (uint32_t ratio : mem->get_blk_ratios()) {
        const int64_t r = (int64_t) ratio;
        const int64_t dense_limit = (int64_t) mem->get_indexer_top_k() + r - 1;
        if (n_kv <= dense_limit) {
            continue;
        }

        const int64_t n_blocks = (n_kv + r - 1) / r;
        qsa_step_plan plan;
        plan.n_kv        = n_kv;
        plan.n_blocks    = n_blocks;
        plan.tree_active = tree_active;

        if ((uint32_t) n_blocks > mem->get_blk_n_blocks_alloc(ratio)) {
            plan.can_use_cache = false;
            step_plans.emplace(ratio, std::move(plan));
            continue;
        }

        const int64_t tree_b_min   = tree_active ? (ubatch.pos[0] / r) : 0;
        const int64_t tree_n_dirty = tree_active ? ((n_tps + r - 2) / r + 1) : 0;

        // Hoist the validity bitmap pointer & verified dense-contiguous prefix outside the loop.
        // Every block b in [0, prefix_blks) is already valid==1 and covers cells [0, prefix_cells)
        // with !empty && pos[j] == j, so normal decode/spec steps scan only the trailing O(ubatch) cells.
        const auto vview = mem->get_blk_valid_view(ratio);
        uint32_t prefix_blks = vview.valid ? std::min<uint32_t>(vview.valid_prefix_blks, (uint32_t) n_blocks) : 0u;
        if (prefix_blks > 0) {
            const uint32_t max_from_used = used_p1 / (uint32_t) r;
            if (prefix_blks > max_from_used || cells.used_min() != 0 || cells.get_used() < prefix_blks * (uint32_t) r) {
                prefix_blks = 0;
            }
        }
        if (tree_active && prefix_blks > 0) {
            if (tree_b_min <= 0) {
                prefix_blks = 0;
            } else {
                prefix_blks = std::min<uint32_t>(prefix_blks, (uint32_t) tree_b_min);
                for (int64_t tk = 0; tk < n_tps; ++tk) {
                    const uint32_t tc_blk = tree_cells[(size_t) tk] / (uint32_t) r;
                    if (tc_blk < prefix_blks) {
                        prefix_blks = tc_blk;
                    }
                }
            }
        }

        const uint32_t prefix_cells = prefix_blks * (uint32_t) r;
        const size_t   tail_blocks  = (size_t) (n_blocks - (int64_t) prefix_blks);

        auto & filled    = mem->scratch_qsa_plan_filled();
        auto & slot_mask = mem->scratch_qsa_plan_slot_mask();
        filled.assign(tail_blocks, 0);
        if (r <= 8) {
            slot_mask.assign(tail_blocks, 0);
        }
        std::vector<dirty_cell_entry> dirty_entries;

        uint32_t dense_contig_end = prefix_cells;
        bool fallback = false;
        for (uint32_t j = prefix_cells; j < used_p1; ++j) {
            if (cells.is_empty(j)) {
                continue;
            }
            const llama_pos p = cells.pos_get(j);
            if (p < 0) {
                fallback = true;
                break;
            }
            const int64_t b = (int64_t) p / r;

            if (tree_active) {
                bool is_tree_cell = false;
                for (int64_t tk = 0; tk < n_tps; ++tk) {
                    if (tree_cells[(size_t) tk] == j) {
                        is_tree_cell = true;
                        break;
                    }
                }
                if (is_tree_cell || (b >= tree_b_min && b < tree_b_min + tree_n_dirty)) {
                    continue;
                }
            }

            if (b < (int64_t) prefix_blks || b >= n_blocks) {
                // b < prefix_blks means block b already has r cells in [0, prefix_cells), so cnt > r.
                fallback = true;
                break;
            }

            if (!tree_active && j == dense_contig_end && p == (llama_pos) j) {
                ++dense_contig_end;
            }

            const size_t  tb  = (size_t) (b - (int64_t) prefix_blks);
            const int64_t off = (int64_t) p % r;
            if (r <= 8) {
                const uint8_t bit = (uint8_t) (1u << off);
                if (slot_mask[tb] & bit) {
                    fallback = true;
                    break;
                }
                slot_mask[tb] |= bit;
            }

            const uint32_t cnt = ++filled[tb];
            if (cnt > (uint32_t) r) {
                fallback = true;
                break;
            }

            const bool is_valid = vview.valid != nullptr && (uint32_t) b < vview.n_blocks_max && vview.valid[(size_t) b] != 0;
            if (!is_valid) {
                dirty_entries.push_back({ (int32_t) b, (int32_t) off, (int32_t) j });
            }
        }

        if (fallback) {
            plan.can_use_cache = false;
            step_plans.emplace(ratio, std::move(plan));
            continue;
        }

        // Keep only entries belonging to completed (filled == r) dirty blocks.
        if (!dirty_entries.empty()) {
            size_t w = 0;
            for (size_t i = 0; i < dirty_entries.size(); ++i) {
                const size_t tb = (size_t) (dirty_entries[i].blk - (int32_t) prefix_blks);
                if (filled[tb] == (uint32_t) r) {
                    dirty_entries[w++] = dirty_entries[i];
                }
            }
            dirty_entries.resize(w);

            std::sort(dirty_entries.begin(), dirty_entries.end(),
                    [](const dirty_cell_entry & a, const dirty_cell_entry & b) {
                        return a.blk != b.blk ? (a.blk < b.blk) : (a.off < b.off);
                    });

            if ((int64_t) dirty_entries.size() % r != 0) {
                plan.can_use_cache = false;
                step_plans.emplace(ratio, std::move(plan));
                continue;
            }

            const size_t n_dirty = dirty_entries.size() / (size_t) r;
            plan.dirty_blks.reserve(n_dirty);
            plan.dirty_cells.reserve(dirty_entries.size());

            bool bad_group = false;
            for (size_t d = 0; d < n_dirty; ++d) {
                const int32_t b = dirty_entries[d * (size_t) r].blk;
                for (int64_t off = 0; off < r; ++off) {
                    const auto & e = dirty_entries[d * (size_t) r + (size_t) off];
                    if (e.blk != b || e.off != (int32_t) off) {
                        bad_group = true;
                        break;
                    }
                    plan.dirty_cells.push_back(e.cell);
                }
                if (bad_group) {
                    break;
                }
                plan.dirty_blks.push_back(b);
            }
            if (bad_group) {
                plan.can_use_cache = false;
                plan.dirty_blks.clear();
                plan.dirty_cells.clear();
                step_plans.emplace(ratio, std::move(plan));
                continue;
            }
        }

        // Use constant m_blk = ceil(n_tps / r) + 1 whenever n_dirty <= m_blk (including n_dirty == 0,
        // routing unused slots to the trailing scratch row n_blocks_alloc) so compute graph topology
        // stays 100% invariant across decode, speculative tree verify, and prefill steps.
        const int64_t m_blk   = std::min<int64_t>(n_blocks, (n_tps + r - 1) / r + 1);
        const int64_t n_dirty = (int64_t) plan.dirty_blks.size();
        plan.n_upd_bucket             = std::max<int64_t>(m_blk, n_dirty);
        plan.contiguous_verified_blks = tree_active ? prefix_blks : (dense_contig_end / (uint32_t) r);
        plan.can_use_cache            = true;
        step_plans.emplace(ratio, std::move(plan));
    }
}

bool llama_memory_hybrid_idx_context::can_use_blk_cache_for_ratio(
        uint32_t ratio,
        int64_t  n_kv,
        int64_t  n_stream,
        bool     tree_dirty) const {
    if (!mem || !mem->has_blk_cache() || n_stream != 1 || ratio == 0 || n_kv <= 0) {
        return false;
    }
    const int64_t n_blocks = (n_kv + (int64_t) ratio - 1) / (int64_t) ratio;
    if ((uint32_t) n_blocks > mem->get_blk_n_blocks_alloc(ratio)) {
        return false;
    }
    if (is_full_ctx) {
        return true;
    }
    const auto it = step_plans.find(ratio);
    if (it == step_plans.end()) {
        return false;
    }
    const auto & plan = it->second;
    return plan.can_use_cache && plan.n_kv == n_kv && plan.tree_active == tree_dirty;
}

bool llama_memory_hybrid_idx_context::can_use_blk_cache(
        int32_t  il,
        uint32_t ratio,
        int64_t  n_kv,
        int64_t  n_stream,
        bool     tree_dirty) const {
    return mem && mem->has_blk_cache_layer(il) &&
           can_use_blk_cache_for_ratio(ratio, n_kv, n_stream, tree_dirty);
}

int64_t llama_memory_hybrid_idx_context::get_qsa_upd_bucket(
        uint32_t ratio,
        int64_t  n_tps,
        int64_t  n_blocks) const {
    if (is_full_ctx) {
        const int64_t r = (int64_t) ratio;
        return std::min<int64_t>(n_blocks, (n_tps + r - 1) / r + 1);
    }
    const auto it = step_plans.find(ratio);
    GGML_ASSERT(it != step_plans.end() && it->second.can_use_cache);
    return it->second.n_upd_bucket;
}

int64_t llama_memory_hybrid_idx_context::get_qsa_identity_prefix_blks(
        llama_seq_id seq_id,
        uint32_t     ratio,
        int64_t      n_kv) const {
    if (is_full_ctx || !mem || !ctx_idx || ratio == 0 || n_kv <= 0) {
        return 0;
    }
    const uint32_t raw_cells = mem->get_qsa_identity_prefix_cells(seq_id);
    if (raw_cells == 0) {
        return 0;
    }
    const uint32_t p_cells = std::min<uint32_t>(raw_cells, (uint32_t) n_kv);
    const uint32_t p_blks  = p_cells / ratio;
    if (p_blks == 0) {
        return 0;
    }
    const uint32_t req_cells = p_blks * ratio;
    const auto * attn_ctx = get_attn();
    const auto * idx_ctx  = get_idx();
    if (!attn_ctx || !idx_ctx || !attn_ctx->get_kv() || !idx_ctx->get_kv()) {
        return 0;
    }
    const auto & attn_cells = attn_ctx->get_kv()->get_cells(seq_id);
    const auto & idx_cells  = idx_ctx->get_kv()->get_cells(seq_id);
    if (attn_cells.used_min() != 0 || idx_cells.used_min() != 0 ||
        attn_cells.get_used() < req_cells || idx_cells.get_used() < req_cells ||
        attn_cells.used_max_p1() < req_cells || idx_cells.used_max_p1() < req_cells) {
        return 0;
    }
    return (int64_t) p_blks;
}

const int32_t * llama_memory_hybrid_idx_context::get_qsa_identity_iota(uint32_t n_cells) const {
    GGML_ASSERT(mem != nullptr);
    return mem->get_qsa_identity_iota(n_cells);
}

std::vector<uint8_t> & llama_memory_hybrid_idx_context::scratch_qsa_topk_slot_mask() const {
    GGML_ASSERT(mem != nullptr);
    return mem->scratch_qsa_topk_slot_mask();
}

std::vector<int32_t> & llama_memory_hybrid_idx_context::scratch_qsa_input_filled() const {
    GGML_ASSERT(mem != nullptr);
    return mem->scratch_qsa_input_filled();
}

ggml_tensor * llama_memory_hybrid_idx_context::cpy_blk_k(
        ggml_context * ctx,
        ggml_tensor *  k_blk_cur,
        ggml_tensor *  blk_idxs,
        int32_t        il) const {
    GGML_ASSERT(mem != nullptr);
    return mem->cpy_blk_k(ctx, k_blk_cur, blk_idxs, il);
}

ggml_tensor * llama_memory_hybrid_idx_context::get_blk_k(
        ggml_context * ctx,
        int32_t        il,
        uint32_t       n_blocks) const {
    GGML_ASSERT(mem != nullptr);
    return mem->get_blk_k(ctx, il, n_blocks);
}

void llama_memory_hybrid_idx_context::set_input_qsa_upd(
        ggml_tensor * upd_blk_cells,
        ggml_tensor * upd_blk_pos,
        ggml_tensor * upd_blk_idxs,
        uint32_t      ratio) const {
    if (is_full_ctx || upd_blk_cells == nullptr || upd_blk_pos == nullptr || upd_blk_idxs == nullptr) {
        return;
    }

    GGML_ASSERT(ggml_backend_buffer_is_host(upd_blk_cells->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(upd_blk_pos->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(upd_blk_idxs->buffer));

    auto it = step_plans.find(ratio);
    GGML_ASSERT(it != step_plans.end() && it->second.can_use_cache);
    auto & plan = it->second;

    const int64_t r           = (int64_t) ratio;
    const int64_t n_upd       = upd_blk_idxs->ne[0];
    const int64_t n_dirty     = (int64_t) plan.dirty_blks.size();
    const int64_t scratch_row = (int64_t) mem->get_blk_n_blocks_alloc(ratio);
    GGML_ASSERT(n_dirty <= n_upd);
    GGML_ASSERT(upd_blk_cells->ne[0] == r * n_upd);
    GGML_ASSERT(upd_blk_pos->ne[0]   == 4 * n_upd);

    int32_t * dst_cells = (int32_t *) upd_blk_cells->data;
    int32_t * dst_pos   = (int32_t *) upd_blk_pos->data;
    int64_t * dst_idxs  = (int64_t *) upd_blk_idxs->data;

    for (int64_t k = 0; k < n_upd; ++k) {
        if (k < n_dirty) {
            const int32_t b = plan.dirty_blks[(size_t) k];
            dst_idxs[k] = (int64_t) b;
            for (int64_t off = 0; off < r; ++off) {
                dst_cells[k * r + off] = plan.dirty_cells[(size_t) (k * r + off)];
            }
            const int32_t pos = (int32_t) (b * r);
            for (int64_t sec = 0; sec < 4; ++sec) {
                dst_pos[sec * n_upd + k] = pos;
            }
        } else {
            // Harmless no-op scatter into the trailing scratch row (never read by get_blk_k).
            dst_idxs[k] = scratch_row;
            for (int64_t off = 0; off < r; ++off) {
                dst_cells[k * r + off] = 0;
            }
            for (int64_t sec = 0; sec < 4; ++sec) {
                dst_pos[sec * n_upd + k] = 0;
            }
        }
    }

    plan.submitted = (n_dirty > 0);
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
    const int64_t r        = ratio;
    const int64_t n_blocks = (n_kv + r - 1) / r;
    const int64_t n_tokens = ubatch->n_tokens;
    if (blk_pos != nullptr) {
        GGML_ASSERT(blk_pos->ne[0] == 4 * n_blocks * n_ns);
    }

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
    int32_t * dst_blk_cells = blk_cells != nullptr ? (int32_t *) blk_cells->data : nullptr;
    int32_t * dst_blk_pos   = blk_pos   != nullptr ? (int32_t *) blk_pos->data   : nullptr;
    float   * dst_bias      = (float   *) bias->data;

    // block b covers [b*ratio, (b+1)*ratio), so its first token is at b*ratio
    // all mrope sections carry it: exact for text, approximate for images
    if (dst_blk_pos != nullptr) {
        for (int64_t sec = 0; sec < 4; ++sec) {
            for (int64_t s = 0; s < n_ns; ++s) {
                for (int64_t b = 0; b < n_blocks; ++b) {
                    dst_blk_pos[sec*(n_blocks*n_ns) + s*n_blocks + b] = (int32_t) (b*r);
                }
            }
        }
    }

    // one pass per stream: cell j is a different token in each, so no mapping is shared
    auto & blk_of = mem->scratch_qsa_input_blk_of();
    auto & filled = mem->scratch_qsa_input_filled();
    blk_of.resize((size_t) n_kv);
    filled.resize((size_t) n_blocks);
    std::vector<int32_t> prefix_cell_at;
    if (tree_dirty) {
        prefix_cell_at.assign((size_t) (n_dirty * r), -1);
    }

    for (int64_t s = 0; s < n_ns; ++s) {
        // ubatch index s*n_tps belongs to this stream; ask which cells array it uses
        const llama_seq_id seq_of_stream = ubatch->seq_id[s*n_tps][0];
        const auto & cells = mem->get_mem_idx()->get_cells(seq_of_stream);

        int32_t * cur_cell_blk  = dst_cell_blk + s*n_kv;
        int32_t * cur_blk_cells = dst_blk_cells != nullptr ? (dst_blk_cells + s*(r*n_blocks)) : nullptr;

        // an incomplete block cannot be pooled; the bias below forces those tail cells in
        // -1 means no usable block, and block 0 only keeps the gather in range
        std::fill(blk_of.begin(),  blk_of.end(),  -1);
        std::fill(filled.begin(),  filled.end(),   0);
        if (cur_blk_cells != nullptr) {
            std::fill(cur_blk_cells, cur_blk_cells + r*n_blocks, 0);
        }

        // a cell no block covers needs its own -inf, which a per-block bias cannot carry
        // every cache path keeps the position below the cell window, so this stays false
        bool oor = false;

        const int64_t used_p1 = std::min<int64_t>(n_kv, (int64_t) cells.used_max_p1());
        const int64_t used_lo = cells.get_used() > 0 ? std::min<int64_t>(used_p1, (int64_t) cells.used_min()) : 0;
        for (int64_t j = used_lo; j < used_p1; ++j) {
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
            if (cur_blk_cells != nullptr) {
                cur_blk_cells[b*r + (p%r)] = (int32_t) j;
            }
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
