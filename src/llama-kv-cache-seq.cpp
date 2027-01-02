#include "llama-kv-cache.h"
#include "llama-moe-slot.h"
#include "llama-kv-cache-internal.h"

#include "llama-impl.h"

#include <algorithm>
#include <cassert>
#include <limits>
#include <string>
#include <utility>
#include <vector>

bool llama_kv_cache::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    return seq_rm_cells(seq_id, p0, p1, /*allow_reclaim=*/ true);
}

bool llama_kv_cache::can_commit_tree(
        llama_seq_id seq_id,
        llama_pos    anchor_pos,
        const int32_t * path_nodes,
        int32_t      path_len) const {
    if (seq_id < 0 || (size_t) seq_id >= seq_to_stream.size() || path_nodes == nullptr || path_len <= 0) {
        return false;
    }
    if (evicted || last_tree_cells.empty() || last_tree_seq_id != seq_id || last_tree_anchor != anchor_pos) {
        return false;
    }
    const int32_t m = (int32_t) last_tree_cells.size();
    if (m > 8 || path_len > m) {
        return false;
    }
    for (int32_t k = 0; k < path_len; ++k) {
        const int32_t nid = path_nodes[k];
        if (nid < 0 || nid >= m) {
            return false;
        }
        if (k > 0 && nid <= path_nodes[k - 1]) {
            return false;
        }
    }
    return true;
}

bool llama_kv_cache::can_compact_tree() const {
    const bool do_flash_inval = flash_streaming.load(std::memory_order_acquire) && flash_streamer != nullptr;
    return !do_flash_inval && !get_has_shift() && get_alloc_size() > 0;
}

bool llama_kv_cache::can_compact_tree(
        llama_seq_id seq_id,
        const int32_t * path_nodes,
        int32_t      path_len) const {
    if (!can_compact_tree() || seq_id < 0 || (size_t) seq_id >= seq_to_stream.size() || path_nodes == nullptr || path_len <= 0) {
        return false;
    }
    const int32_t m = (int32_t) last_tree_cells.size();
    if (m <= 0 || path_len > m) {
        return false;
    }
    const uint32_t strm        = seq_to_stream[seq_id];
    const auto &   cells       = v_cells[strm];
    const uint32_t alloc_cells = get_alloc_size();
    for (int32_t k = 0; k < path_len; ++k) {
        const int32_t src_node = path_nodes[k];
        if (src_node < 0 || src_node >= m) {
            return false;
        }
        if (src_node == k) {
            continue;
        }
        const uint32_t src_c = last_tree_cells[src_node];
        const uint32_t dst_c = last_tree_cells[k];
        if (src_c >= cells.size() || dst_c >= cells.size() ||
            src_c >= alloc_cells  || dst_c >= alloc_cells  ||
            !cells.seq_has(src_c, seq_id) || cells.seq_count(src_c) != 1 ||
            (!cells.is_empty(dst_c) && (!cells.seq_has(dst_c, seq_id) || cells.seq_count(dst_c) != 1))) {
            return false;
        }
    }
    return true;
}

bool llama_kv_cache::seq_commit_tree(
        llama_seq_id seq_id,
        llama_pos    anchor_pos,
        const int32_t * path_nodes,
        int32_t      path_len) {
    return seq_commit_tree_ex(seq_id, anchor_pos, path_nodes, path_len, /*allow_compact=*/ true);
}

bool llama_kv_cache::seq_commit_tree_ex(
        llama_seq_id seq_id,
        llama_pos    anchor_pos,
        const int32_t * path_nodes,
        int32_t      path_len,
        bool         allow_compact) {
    if (!can_commit_tree(seq_id, anchor_pos, path_nodes, path_len)) {
        return false;
    }

    const int32_t m = (int32_t) last_tree_cells.size();
    const uint32_t strm = seq_to_stream[seq_id];
    auto & cells = v_cells[strm];
    auto & head  = v_heads[strm];

    const bool do_flash_inval = flash_streaming.load(std::memory_order_acquire) && flash_streamer != nullptr;
    const uint32_t alloc_cells = get_alloc_size();
    uint32_t new_head = cells.size();

    // When KV rows are resident (not flash-streamed and no pending RoPE shift) and callers
    // allow compaction (e.g. hybrid-idx keeps mem_attn and mem_idx in lockstep), compact
    // non-contiguous winning-path cells in-place into last_tree_cells[0..path_len-1] via
    // ascending-order kv_moves. Because path_nodes is strictly increasing (path_nodes[k] >= k),
    // every move satisfies src_idx > dst_idx and never clobbers an unread winning cell.
    // This eliminates interior holes and preserves exact linear-order VKQ16 softmax accumulation.
    const bool can_compact = allow_compact && can_compact_tree(seq_id, path_nodes, path_len);
    std::vector<std::pair<uint32_t, uint32_t>> kv_moves; // (src_cell, dst_cell)
    if (can_compact) {
        kv_moves.reserve((size_t) path_len);
        for (int32_t k = 0; k < path_len; ++k) {
            const int32_t src_node = path_nodes[k];
            if (src_node == k) {
                continue;
            }
            kv_moves.emplace_back(last_tree_cells[src_node], last_tree_cells[k]);
        }
    }

    if (can_compact) {
        if (!kv_moves.empty()) {
            // Synchronize any async backend work (e.g. Hexagon DSP) before mutating physical KV buffers.
            if (sync_cb) {
                sync_cb();
            }

            std::vector<uint8_t> staging;
            for (const auto & [src_c, dst_c] : kv_moves) {
                if (!hparams.no_alloc) {
                    for (const auto & layer : layers) {
                        if (layer.k) {
                            const size_t row_bytes = ggml_row_size(layer.k->type, layer.n_embd_k_gqa);
                            const size_t base_off  = (size_t) strm * alloc_cells * row_bytes;
                            llama_kv_copy_tensor_bytes(layer.k, base_off + (size_t) dst_c * row_bytes,
                                                 layer.k, base_off + (size_t) src_c * row_bytes,
                                                 row_bytes, row_bytes, staging);
                        }
                        if (layer.v) {
                            if (!v_trans) {
                                const size_t row_bytes = ggml_row_size(layer.v->type, layer.n_embd_v_gqa);
                                const size_t base_off  = (size_t) strm * alloc_cells * row_bytes;
                                llama_kv_copy_tensor_bytes(layer.v, base_off + (size_t) dst_c * row_bytes,
                                                     layer.v, base_off + (size_t) src_c * row_bytes,
                                                     row_bytes, row_bytes, staging);
                            } else {
                                const size_t el_size = ggml_type_size(layer.v->type);
                                for (uint32_t j = 0; j < layer.n_embd_v_gqa; ++j) {
                                    const size_t row_base = ((size_t) strm * layer.n_embd_v_gqa + j) * alloc_cells * el_size;
                                    llama_kv_copy_tensor_bytes(layer.v, row_base + (size_t) dst_c * el_size,
                                                         layer.v, row_base + (size_t) src_c * el_size,
                                                         el_size, el_size, staging);
                                }
                            }
                        }
                    }
                }

                // Move cell metadata src_c -> dst_c and free src_c.
                auto tmp = cells.cp(src_c, 1);
                cells.set(dst_c, tmp);
                cells.rm(src_c);
            }
        }

        // Winning nodes now occupy last_tree_cells[0..path_len-1]; free all trailing tree slots [path_len..m-1].
        for (int32_t u = path_len; u < m; ++u) {
            const uint32_t c = last_tree_cells[u];
            if (c < cells.size()) {
                if (cells.seq_has(c, seq_id)) {
                    cells.seq_rm(c, seq_id);
                }
                if (cells.is_empty(c) && (new_head == cells.size() || c < new_head)) {
                    new_head = c;
                }
            }
        }
    } else {
        bool keep_node[8] = {};
        for (int32_t k = 0; k < path_len; ++k) {
            keep_node[path_nodes[k]] = true;
        }

        for (int32_t u = 0; u < m; ++u) {
            if (keep_node[u]) {
                continue;
            }
            const uint32_t c = last_tree_cells[u];
            if (c < cells.size() && cells.seq_has(c, seq_id) && cells.seq_rm(c, seq_id)) {
                if (new_head == cells.size() || c < new_head) {
                    new_head = c;
                }
                if (do_flash_inval) {
                    flash_streamer->invalidate_tokens_all_layers(c, 1u);
                }
            }
        }
    }

    if (new_head != cells.size() && new_head < head) {
        head = new_head;
    }

    record_edit(seq_id, anchor_pos + 1);

    last_tree_cells.clear();
    last_tree_seq_id = -1;
    last_tree_anchor = -1;

    if (paged_enabled && !in_prepare) {
        reclaim_trailing_pages(/*min_free_pages_to_shrink=*/ 2);
    }

    return true;
}

bool llama_kv_cache::seq_rm_cells(llama_seq_id seq_id, llama_pos p0, llama_pos p1, bool allow_reclaim) {
    GGML_ASSERT(seq_id == -1 || (seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()));

    if (seq_id < 0 || seq_id == last_tree_seq_id) {
        last_tree_cells.clear();
        last_tree_seq_id = -1;
        last_tree_anchor = -1;
    }

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    const bool rm_all = (p0 == 0 && p1 == std::numeric_limits<llama_pos>::max());
    if (evicted) {
        if (!rm_all) {
            // Cannot partially truncate evicted KV buffers; force caller to
            // restore first or perform a full clear so stale tail cannot resurrect.
            return false;
        }
        ++clear_gen;
    }

    uint32_t rm_min_cell = std::numeric_limits<uint32_t>::max();
    uint32_t rm_max_cell = 0;
    bool     rm_any_cell = false;

    if (seq_id >= 0) {
        auto & cells = v_cells[seq_to_stream[seq_id]];
        auto & head  = v_heads[seq_to_stream[seq_id]];

        uint32_t new_head = cells.size();

        cells.for_each_seq_cell_in_pos_range(seq_id, p0, p1, [&](uint32_t i) {
            if (cells.seq_rm(i, seq_id)) {
                if (new_head == cells.size()) {
                    new_head = i;
                }
                rm_min_cell = std::min(rm_min_cell, i);
                rm_max_cell = std::max(rm_max_cell, i);
                rm_any_cell = true;
            }
        });

        // If we freed up a slot, set head to it so searching can start there.
        if (new_head != cells.size() && new_head < head) {
            head = new_head;
        }
    } else {
        // match any sequence
        if (rm_all && !evicted) {
            ++clear_gen;
        }
        for (uint32_t s = 0; s < n_stream; ++s) {
            auto & cells = v_cells[s];
            auto & head  = v_heads[s];

            if (cells.get_used() == 0) {
                continue;
            }

            uint32_t new_head = cells.size();
            const uint32_t i_beg = cells.used_min();
            const uint32_t i_end = cells.used_max_p1();

            for (uint32_t i = i_beg; i < i_end; ++i) {
                if (!cells.pos_in(i, p0, p1)) {
                    continue;
                }

                cells.rm(i);

                if (new_head == cells.size()) {
                    new_head = i;
                }
                rm_min_cell = std::min(rm_min_cell, i);
                rm_max_cell = std::max(rm_max_cell, i);
                rm_any_cell = true;
            }

            // If we freed up a slot, set head to it so searching can start there.
            if (new_head != cells.size() && new_head < head) {
                head = new_head;
            }
        }
    }

    if (flash_streaming.load(std::memory_order_acquire) && flash_streamer) {
        if (rm_all) {
            flash_streamer->clear_qsa_cache();
        } else if (rm_any_cell) {
            flash_streamer->invalidate_tokens_all_layers(rm_min_cell, rm_max_cell - rm_min_cell + 1u);
        }
    }

    if (!in_prepare && (rm_any_cell || rm_all)) {
        n_pages_reserved = 0;
    }

    if (rm_any_cell || rm_all) {
        record_edit(seq_id, p0);
    }

    if (paged_enabled && allow_reclaim && !in_prepare && (rm_any_cell || rm_all)) {
        reclaim_trailing_pages(/*min_free_pages_to_shrink=*/ 2);
    }

    return true;
}

void llama_kv_cache::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    GGML_ASSERT(seq_id_src >= 0 && (size_t) seq_id_src < seq_to_stream.size());
    GGML_ASSERT(seq_id_dst >= 0 && (size_t) seq_id_dst < seq_to_stream.size());

    const auto s0 = seq_to_stream[seq_id_src];
    const auto s1 = seq_to_stream[seq_id_dst];

    if (s0 == s1) {
        // since both sequences are in the same stream, no data copy is necessary
        // we just have to update the cells meta data

        auto & cells = v_cells[s0];

        if (seq_id_src == seq_id_dst) {
            return;
        }

        if (p0 < 0) {
            p0 = 0;
        }

        if (p1 < 0) {
            p1 = std::numeric_limits<llama_pos>::max();
        }

        cells.for_each_seq_cell_in_pos_range(seq_id_src, p0, p1, [&](uint32_t i) {
            if (!cells.seq_has(i, seq_id_dst)) {
                cells.seq_add(i, seq_id_dst);
            }
        });

        record_edit(seq_id_dst, p0);

        return;
    }

    // cross-stream sequence copies require to copy the actual buffer data

    bool is_full = true;

    if (p0 > 0 && p0 + 1 < (int) get_size()) {
        is_full = false;
    }

    if (p1 > 0 && p1 + 1 < (int) get_size()) {
        is_full = false;
    }

    GGML_ASSERT(is_full && "seq_cp() is only supported for full KV buffers");

    // enqueue the copy operation - the buffer copy will be performed during the next update
    sc_info.ssrc.push_back(s0);
    sc_info.sdst.push_back(s1);

    v_cells[s1].reset();
    if (v_cells[s0].get_used() > 0) {
        const uint32_t i_beg = v_cells[s0].used_min();
        const uint32_t i_end = v_cells[s0].used_max_p1();
        for (uint32_t i = i_beg; i < i_end; ++i) {
            if (v_cells[s0].seq_has(i, seq_id_src)) {
                llama_pos pos   = v_cells[s0].pos_get(i);
                llama_pos shift = v_cells[s0].get_shift(i);

                llama_kv_cell_ext ext = v_cells[s0].ext_get(i);

                if (shift != 0) {
                    pos -= shift;
                    assert(pos >= 0);
                }

                v_cells[s1].pos_set(i, pos);
                v_cells[s1].seq_add(i, seq_id_dst);

                if (shift != 0) {
                    v_cells[s1].pos_add(i, shift);
                }

                v_cells[s1].ext_set(i, ext);
            }
        }
    }

    v_heads[s1] = v_heads[s0];
    record_edit(seq_id_dst, 0);
}

void llama_kv_cache::seq_keep(llama_seq_id seq_id) {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    last_tree_cells.clear();
    last_tree_seq_id = -1;
    last_tree_anchor = -1;

    auto & cells = v_cells[seq_to_stream[seq_id]];
    auto & head  = v_heads[seq_to_stream[seq_id]];

    uint32_t new_head = cells.size();
    uint32_t rm_min_cell = std::numeric_limits<uint32_t>::max();
    uint32_t rm_max_cell = 0;
    bool     rm_any_cell = false;

    if (cells.get_used() > 0) {
        const uint32_t i_beg = cells.used_min();
        const uint32_t i_end = cells.used_max_p1();
        for (uint32_t i = i_beg; i < i_end; ++i) {
            if (cells.seq_keep(i, seq_id)) {
                if (new_head == cells.size()) {
                    new_head = i;
                }
                rm_min_cell = std::min(rm_min_cell, i);
                rm_max_cell = std::max(rm_max_cell, i);
                rm_any_cell = true;
            }
        }
    }

    if (flash_streaming.load(std::memory_order_acquire) && flash_streamer && rm_any_cell) {
        flash_streamer->invalidate_tokens_all_layers(rm_min_cell, rm_max_cell - rm_min_cell + 1u);
    }

    // If we freed up a slot, set head to it so searching can start there.
    if (new_head != cells.size() && new_head < head) {
        head = new_head;
    }

    if (rm_any_cell) {
        record_edit(-1, 0);
        n_pages_reserved = 0;
        if (paged_enabled) {
            reclaim_trailing_pages(/*min_free_pages_to_shrink=*/ 2);
        }
    }
}

void llama_kv_cache::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());
    GGML_ASSERT(hparams.n_pos_per_embd() == 1 && "seq_add() is only supported for n_pos_per_embd() == 1");

    auto & cells = v_cells[seq_to_stream[seq_id]];
    auto & head  = v_heads[seq_to_stream[seq_id]];

    if (shift == 0) {
        return;
    }

    uint32_t new_head = cells.size();

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over all cells.
    if (p0 == p1) {
        return;
    }

    if (cells.get_used() > 0) {
        const uint32_t i_beg = cells.used_min();
        const uint32_t i_end = cells.used_max_p1();
        for (uint32_t i = i_beg; i < i_end; ++i) {
            if (!cells.pos_in(i, p0, p1)) {
                continue;
            }

            if (cells.seq_has(i, seq_id)) {
                if (cells.pos_add(i, shift)) {
                    if (new_head == cells.size()) {
                        new_head = i;
                    }
                }
            }
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    // Otherwise we just start the next search from the beginning.
    head = new_head != cells.size() ? new_head : 0;
    record_edit(seq_id, shift < 0 ? std::max<llama_pos>(0, p0 + shift) : p0);
}

void llama_kv_cache::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());
    GGML_ASSERT(hparams.n_pos_per_embd() == 1 && "seq_div() is only supported for n_pos_per_embd() == 1");

    auto & cells = v_cells[seq_to_stream[seq_id]];

    if (d == 1) {
        return;
    }

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over the cache.
    if (p0 == p1) {
        return;
    }

    if (cells.get_used() > 0) {
        const uint32_t i_beg = cells.used_min();
        const uint32_t i_end = cells.used_max_p1();
        for (uint32_t i = i_beg; i < i_end; ++i) {
            if (!cells.pos_in(i, p0, p1)) {
                continue;
            }

            if (cells.seq_has(i, seq_id)) {
                cells.pos_div(i, d);
            }
        }
    }

    record_edit(seq_id, d > 0 ? p0 / d : 0);
}

llama_pos llama_kv_cache::seq_pos_min(llama_seq_id seq_id) const {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const auto & cells = v_cells[seq_to_stream[seq_id]];

    return cells.seq_pos_min(seq_id);
}

llama_pos llama_kv_cache::seq_pos_max(llama_seq_id seq_id) const {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const auto & cells = v_cells[seq_to_stream[seq_id]];

    return cells.seq_pos_max(seq_id);
}

llama_kv_cache::slot_info_vec_t llama_kv_cache::prepare(const std::vector<llama_ubatch> & ubatches) {
    struct prepare_guard {
        bool & flag;
        explicit prepare_guard(bool & f) : flag(f) { flag = true; }
        ~prepare_guard() { flag = false; }
    } guard(in_prepare);

    llama_kv_cache::slot_info_vec_t res;

    struct state_t {
        slot_info sinfo; // slot info for the ubatch

        std::vector<uint32_t> v_heads_old; // old positions of the heads, before placing the ubatch

        std::vector<llama_kv_cells> v_cells; // copy of the old cells, before placing the ubatch
    };

    // remember the old state of the cells so we can restore it in the end
    std::vector<state_t> states;

    bool success = true;

    for (const auto & ubatch : ubatches) {
        // only find a suitable slot for the ubatch. don't modify the cells yet
        const auto sinfo_new = find_slot(ubatch, false);
        if (sinfo_new.empty()) {
            success = false;
            break;
        }

        // remember the position that we found
        res.push_back(sinfo_new);

        // store the old state of the cells in the recovery stack
        {
            state_t state = { sinfo_new, v_heads, {} };

            for (uint32_t s = 0; s < sinfo_new.n_stream(); ++s) {
                auto & cells = v_cells[sinfo_new.strm[s]];

                state.v_cells.push_back(cells.cp(sinfo_new.idxs[s]));
            }

            states.push_back(std::move(state));
        }

        // now emplace the ubatch
        apply_ubatch(sinfo_new, ubatch);
    }

    GGML_ASSERT(!states.empty() || !success);

    // iterate backwards and restore the cells to their original state
    for (auto it = states.rbegin(); it != states.rend(); ++it) {
        const auto & sinfo = it->sinfo;

        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            auto & cells = v_cells[sinfo.strm[s]];
            auto & head  = v_heads[sinfo.strm[s]];

            cells.set(sinfo.idxs[s], it->v_cells[s]);
            head = it->v_heads_old[s];
        }
    }

    if (!success) {
        return {};
    }

    return res;
}

llama_kv_cache::slot_info llama_kv_cache::find_slot(const llama_ubatch & ubatch, bool cont) const {

    if (debug > 0) {
        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
            const auto seq_id = ubatch.seq_id_unq[s];
            const auto stream_id = seq_to_stream[seq_id];
            const auto & cells = v_cells[stream_id];
            const uint32_t head_cur = v_heads[stream_id];

            LLAMA_LOG_DEBUG("%s: stream[%d], n = %5d, used = %5d, head = %5d, size = %5d, n_swa = %5d\n",
                    __func__, stream_id, cells.used_max_p1(), cells.get_used(), head_cur, get_size(), n_swa);

            if ((debug == 2 && n_swa > 0) || debug > 2) {
                std::string ss;
                for (uint32_t i = 0; i < cells.size(); ++i) {
                    if (cells.is_empty(i)) {
                        ss += '.';
                    } else {
                        assert(cells.seq_count(i) >= 1);

                        if (cells.seq_count(i) == 1) {
                            ss += std::to_string(cells.seq_get(i));
                        } else {
                            ss += 'M';
                        }
                    }
                    if (i%256 == 255) {
                        ss += " *";
                        ss += '\n';
                    }
                }
                LLAMA_LOG_DEBUG("\n%s\n", ss.c_str());
            }

            if ((debug == 2 && n_swa > 0) || debug > 2) {
                std::string ss;
                for (uint32_t i = 0; i < cells.size(); ++i) {
                    std::string cur;
                    if (cells.is_empty(i)) {
                        cur = '.';
                    } else {
                        cur = std::to_string(cells.pos_get(i));
                    }
                    const int n = (int) cur.size();
                    for (int j = 0; j < 5 - n; ++j) {
                        cur += ' ';
                    }
                    ss += cur;
                    if (i%256 == 255) {
                        ss += " *";
                    }
                    if (i%64 == 63) {
                        ss += '\n';
                    }
                }
                LLAMA_LOG_DEBUG("\n%s\n", ss.c_str());
            }

            for (int seq = 0; seq < LLAMA_MAX_SEQ; ++seq) {
                if (cells.seq_pos_min(seq) < 0) {
                    continue;
                }

                LLAMA_LOG_DEBUG("%s: stream[%d] min[%d] = %5d, max[%d] = %5d\n", __func__, stream_id, seq, cells.seq_pos_min(seq), seq, cells.seq_pos_max(seq));
            }
        }
    }

    uint32_t n_tokens = ubatch.n_tokens;
    uint32_t n_seqs   = 1;

    if (n_stream > 1) {
        GGML_ASSERT(n_tokens % ubatch.n_seqs_unq == 0);

        n_seqs   = ubatch.n_seqs_unq;
        n_tokens = n_tokens / n_seqs;
    }

    slot_info res = {
        /*.s0   =*/ LLAMA_MAX_SEQ,
        /*.s1   =*/ 0,
        /*.strm =*/ { },
        /*.idxs =*/ { },
    };

    res.resize(n_seqs);

    for (uint32_t s = 0; s < n_seqs; ++s) {
        const auto seq_id = ubatch.seq_id_unq[s];

        if (n_stream > 1) {
            GGML_ASSERT(ubatch.n_seq_id[s*n_tokens]    == 1);
            GGML_ASSERT(ubatch.seq_id  [s*n_tokens][0] == seq_id);
        }

        res.s0 = std::min<uint32_t>(res.s0, seq_to_stream[seq_id]);
        res.s1 = std::max<uint32_t>(res.s1, seq_to_stream[seq_id]);

        res.strm[s] = seq_to_stream[seq_id];
        res.idxs[s].reserve(n_tokens);

        const auto & cells = v_cells[seq_to_stream[seq_id]];

        uint32_t head_cur = v_heads[seq_to_stream[seq_id]];

        // if we have enough unused cells before the current head ->
        //   better to start searching from the beginning of the cache, hoping to fill it
        if (head_cur > cells.get_used() + 2*n_tokens) {
            head_cur = 0;
        }

        // in paged mode, prefer filling free cells inside already-allocated physical pages
        // before advancing past kv_size_alloc and triggering a new page allocation
        if (paged_enabled && head_cur + n_tokens > kv_size_alloc && cells.get_used() + n_tokens <= kv_size_alloc) {
            head_cur = 0;
        }

        if (n_tokens > cells.size()) {
            LLAMA_LOG_ERROR("%s: n_tokens = %d > size = %u\n", __func__, n_tokens, cells.size());
            return { };
        }

        uint32_t n_tested = 0;

        // for continuous slots, we test that all tokens in the ubatch fit, starting from the current head
        // for non-continuous slots, we test the tokens one by one
        const uint32_t n_test = cont ? n_tokens : 1;

        while (true) {
            if (head_cur + n_test > cells.size()) {
                n_tested += cells.size() - head_cur;
                head_cur = 0;
                continue;
            }

            for (uint32_t i = 0; i < n_test; i++) {
                const auto idx = head_cur;

                head_cur++;
                n_tested++;

                //const llama_pos    pos    = ubatch.pos[i];
                //const llama_seq_id seq_id = ubatch.seq_id[i][0];

                // can we use this cell? either:
                //  - the cell is empty
                //  - the cell is occupied only by one sequence:
                //    - (disabled) mask causally, if the sequence is the same as the one we are inserting
                //    - mask SWA, using current max pos for that sequence in the cache
                //                always insert in the cell with minimum pos
                bool can_use = cells.is_empty(idx);

                if (!can_use && cells.seq_count(idx) == 1) {
                    const llama_pos pos_cell = cells.pos_get(idx);

                    // (disabled) causal mask
                    // note: it's better to purge any "future" tokens beforehand
                    //if (cells.seq_has(idx, seq_id)) {
                    //    can_use = pos_cell >= pos;
                    //}

                    if (!can_use) {
                        const llama_seq_id seq_id_cell = cells.seq_get(idx);

                        // SWA mask
                        if (llama_hparams::is_masked_swa(n_swa, swa_type, pos_cell, cells.seq_pos_max(seq_id_cell) + 1, n_swa_sink)) {
                            can_use = true;
                        }
                    }
                }

                if (can_use) {
                    res.idxs[s].push_back(idx);
                } else {
                    if (cont) {
                        break;
                    }
                }
            }

            if (res.idxs[s].size() == n_tokens) {
                break;
            }

            if (cont) {
                res.idxs[s].clear();
            }

            if (n_tested >= cells.size()) {
                return { };
            }
        }

        // we didn't find a suitable slot - return empty result
        if (res.idxs[s].size() < n_tokens) {
            return { };
        }
    }

    assert(res.s1 >= res.s0);

    return res;
}

llama_kv_cache::append_state llama_kv_cache::save_append_state() const {
    assert(can_revert_append());
    return {v_heads, last_tree_cells, last_tree_seq_id, last_tree_anchor, n_pages_reserved, n_pages_alloc};
}

void llama_kv_cache::revert_append(const slot_info & sinfo, append_state && before) {
    assert(can_revert_append());
    // A failed paged allocation can leave one (or both) caches untouched.
    // A position range is not precise enough for media with repeated positions.
    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        auto & cells = v_cells[sinfo.strm[s]];
        for (const auto i : sinfo.idxs[s]) {
            if (!cells.is_empty(i)) {
                cells.rm(i);
            }
        }
    }
    v_heads          = std::move(before.heads);
    last_tree_cells  = std::move(before.tree_cells);
    last_tree_seq_id = before.tree_seq_id;
    last_tree_anchor = before.tree_anchor;
    n_pages_reserved = before.reserved;
}

// The first ubatch can grow storage for the whole batch. Only return that
// growth, preserving explicit reservations and all pre-existing spare pages.
void llama_kv_cache::release_append_growth(uint32_t old_pages) {
    if (!paged_enabled || n_pages_alloc <= old_pages || old_pages < n_pages_min) {
        return;
    }
    if (!resize_storage(old_pages)) {
        LLAMA_LOG_WARN("%s: retaining %u KV pages after rejected growth to avoid losing live cells\n",
                __func__, n_pages_alloc);
    } else if (physical_pool) {
        physical_pool->release_unused_frames();
    }
}

void llama_kv_cache::apply_ubatch(const slot_info & sinfo, const llama_ubatch & ubatch) {
    // keep track of the max sequence position that we would overwrite with this ubatch
    // for non-SWA cache, this would be always empty
    llama_seq_id seq_pos_max_rm[LLAMA_MAX_SEQ];
    for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
        seq_pos_max_rm[s] = -1;
    }

    assert(ubatch.n_tokens == sinfo.n_stream()*sinfo.size());

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        for (uint32_t ii = 0; ii < sinfo.size(); ++ii) {
            const uint32_t i = s*sinfo.size() + ii;

            auto & cells = v_cells[sinfo.strm[s]];

            const auto idx = sinfo.idxs[s][ii];

            if (!cells.is_empty(idx)) {
                assert(cells.seq_count(idx) == 1);

                const llama_seq_id seq_id = cells.seq_get(idx);
                const llama_pos    pos    = cells.pos_get(idx);

                seq_pos_max_rm[seq_id] = std::max(seq_pos_max_rm[seq_id], pos);

                cells.rm(idx);
            }

            cells.pos_set(idx, ubatch.pos[i]);

            if (ubatch.is_pos_2d() || hparams.ple_n_heads > 0) {
                llama_kv_cell_ext ext;

                if (ubatch.is_pos_2d()) {
                    ext.x = ubatch.pos[i + ubatch.n_tokens*2];
                    ext.y = ubatch.pos[i + ubatch.n_tokens];
                }

                if (ubatch.token) {
                    ext.tok = ubatch.token[i];
                } else if (hparams.ple_n_heads > 0) {
                    // embd batch (multimodal input) has no token ids, need to pad it with the correct ID for PLE layers
                    // TODO @ngxson : check if we can do the same as gemma 3n / gemma 4
                    ext.tok = hparams.ple_image_token_id != 0
                        ? (llama_token) hparams.ple_image_token_id
                        : (llama_token) hparams.ple_eos_token_id;
                }

                cells.ext_set(idx, ext);
            }

            for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
                cells.seq_add(idx, ubatch.seq_id[i][j]);
            }
        }
    }

    // note: we want to preserve the invariant that all positions between [pos_min, pos_max] for each sequence
    //       will be present in the cache. so we have to purge any position which is less than those we would overwrite
    //       ref: https://github.com/ggml-org/llama.cpp/pull/13746#issuecomment-2916057092
    for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
        if (seq_pos_max_rm[s] == -1) {
            continue;
        }

        GGML_ASSERT(s < seq_to_stream.size());

        auto & cells = v_cells[seq_to_stream[s]];

        const llama_pos purge_p0 = std::max<llama_pos>(cells.seq_pos_min(s), (llama_pos) n_swa_sink);
        if (purge_p0 <= seq_pos_max_rm[s]) {
            LLAMA_LOG_DEBUG("%s: purging positions [%d, %d] of sequence %d from KV cache\n",
                    __func__, purge_p0, seq_pos_max_rm[s], s);

            // Never shrink physical KV buffers from apply_ubatch (called during both prepare() dry-run
            // and multi-ubatch execution after ensure_capacity_for_sinfos lookahead).
            seq_rm_cells(s, purge_p0, seq_pos_max_rm[s] + 1, /*allow_reclaim=*/ false);
        }
    }

    // move the head at the end of the slot
    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        auto & head = v_heads[sinfo.strm[s]];

        head = sinfo.idxs[s].back() + 1;
    }

    if (!in_prepare) {
        if (paged_enabled && n_pages_reserved > 0 && page_size > 0) {
            uint32_t max_used_p1 = 0;
            for (uint32_t s = 0; s < n_stream; ++s) {
                max_used_p1 = std::max(max_used_p1, v_cells[s].used_max_p1());
            }
            const uint32_t used_pages = max_used_p1 > 0 ? ((max_used_p1 - 1u) / page_size + 1u) : 0u;
            if (used_pages >= n_pages_reserved) {
                n_pages_reserved = 0;
            }
        }
        if (ubatch.n_tree_nodes > 0 && sinfo.n_stream() == 1 &&
            sinfo.size() == (uint32_t) ubatch.n_tree_nodes && ubatch.n_tokens == (uint32_t) ubatch.n_tree_nodes) {
            last_tree_cells  = sinfo.idxs[0];
            last_tree_seq_id = ubatch.seq_id[0][0];
            last_tree_anchor = ubatch.pos[0];
        } else {
            last_tree_cells.clear();
            last_tree_seq_id = -1;
            last_tree_anchor = -1;
        }
    }
}
