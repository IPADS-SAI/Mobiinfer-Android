#include "llama-kv-cache.h"

#include "llama-impl.h"
#include "llama-io.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

bool llama_kv_cache::state_needs_shift(llama_seq_id seq_id, llama_state_seq_flags /*flags*/) const {
    for (const auto & cells : v_cells) {
        if (!cells.get_has_shift() || cells.get_used() == 0) {
            continue;
        }

        // The per-stream flag can outlive a removed or cancelled shift. A
        // different sequence can also have a pending shift in the same stream.
        const uint32_t end = cells.used_max_p1();
        for (uint32_t i = cells.used_min(); i < end; ++i) {
            if (!cells.is_empty(i) && (seq_id == -1 || cells.seq_has(i, seq_id)) && cells.get_shift(i) != 0) {
                return true;
            }
        }
    }
    return false;
}

void llama_kv_cache::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    const bool count_after_shift = io.is_counting() && flash_streaming && state_needs_shift(seq_id, flags);

    io.write(&n_stream, sizeof(n_stream));

    for (uint32_t s = 0; s < n_stream; ++s) {
        cell_ranges_t cr { s, {} };

        uint32_t cell_count = 0;

        const auto & cells = v_cells[s];

        // Count the number of cells with the specified seq_id
        // Find all the ranges of cells with this seq id (or all, when -1)
        uint32_t cell_range_begin = cells.size();

        for (uint32_t i = 0; i < cells.size(); ++i) {
            if (!cells.is_empty(i) && (seq_id == -1 || cells.seq_has(i, seq_id))) {
                ++cell_count;
                if (cell_range_begin == cells.size()) {
                    cell_range_begin = i;
                }
            } else {
                if (cell_range_begin != cells.size()) {
                    cr.data.emplace_back(cell_range_begin, i);
                    cell_range_begin = cells.size();
                }
            }
        }

        if (cell_range_begin != cells.size()) {
            cr.data.emplace_back(cell_range_begin, cells.size());
        }

        // DEBUG CHECK: Sum of cell counts in ranges should equal the total cell count
        uint32_t cell_count_check = 0;
        for (const auto & range : cr.data) {
            cell_count_check += range.second - range.first;
        }
        GGML_ASSERT(cell_count == cell_count_check);

        io.write(&cell_count, sizeof(cell_count));

        // skip empty streams
        if (cell_count == 0) {
            continue;
        }

        state_write_meta(io, cr, seq_id);

        // seq_cp already updated the destination cells. Trace the queued copies
        // backwards to find the physical data without mutating the cache on save.
        for (size_t i = sc_info.sdst.size(); i > 0; --i) {
            if (cr.strm == sc_info.sdst[i - 1]) {
                cr.strm = sc_info.ssrc[i - 1];
            }
        }
        state_write_data(io, cr, count_after_shift);
    }
}

void llama_kv_cache::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    state_read_sinfo(io, seq_id, flags, nullptr, nullptr);
}

void llama_kv_cache::state_read_sinfo(
        llama_io_read_i & io,
           llama_seq_id   seq_id,
  llama_state_seq_flags   flags,
      slot_info_vec_t *   sinfos_out,
const slot_info_vec_t *   sinfos_in) {
    GGML_UNUSED(flags);

    GGML_ASSERT(seq_id == -1 || (seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()));

    if (sinfos_out) {
        sinfos_out->assign(n_stream, slot_info{});
    }

    if (sinfos_in && sinfos_in->size() != n_stream) {
        throw std::runtime_error("failed to restore kv cache: mirrored slot layout has the wrong stream count");
    }

    uint32_t n_stream_cur;
    io.read(&n_stream_cur, sizeof(n_stream_cur));
    if (n_stream_cur != n_stream) {
        throw std::runtime_error("n_stream mismatch");
    }

    // a whole-context restore replaces every stream, so the cache is emptied once here
    // clear() resets all streams at once, so doing it per stream below would keep only the last one
    if (seq_id == -1) {
        clear(true);
    } else if (!sc_info.empty()) {
        // State APIs synchronize before restore. Finish copies in order before
        // even a partial restore can overwrite their source or destination.
        apply_stream_copies();
    }

    for (uint32_t s = 0; s < n_stream; ++s) {
        uint32_t cell_count;
        io.read(&cell_count, sizeof(cell_count));

        if (cell_count == 0) {
            // a mirrored cache must be empty here as well, or the two no longer agree cell for cell
            if (sinfos_in && !(*sinfos_in)[s].empty()) {
                throw std::runtime_error("failed to restore kv cache: mirrored cache holds cells this one does not");
            }
            continue;
        }

        const uint32_t strm = seq_id == -1 ? s : seq_to_stream[seq_id];

        slot_info sinfo;

        bool res = true;
        res = res && state_read_meta(io, strm, cell_count, sinfo, seq_id, sinfos_in ? &(*sinfos_in)[s] : nullptr);

        try {
            res = res && state_read_data(io, strm, cell_count, sinfo);
        } catch (...) {
            res = false;
        }

        if (!res) {
            if (seq_id == -1) {
                clear(true);
            } else {
                seq_rm(seq_id, -1, -1);
                if (n_stream == 1 && v_cells[0].get_used() == 0) {
                    clear(true);
                }
            }
            throw std::runtime_error("failed to restore kv cache");
        }

        if (sinfos_out) {
            (*sinfos_out)[s] = sinfo;
        }
        if (seq_id >= 0) {
            record_edit(seq_id, 0);
        }
    }
}

void llama_kv_cache::state_write_meta(llama_io_write_i & io, const cell_ranges_t & cr, llama_seq_id seq_id) const {
    const auto & cells = v_cells[cr.strm];
    const bool has_mrope = hparams.n_pos_per_embd() > 1;
    const bool has_ple   = hparams.ple_n_heads > 0;

    constexpr size_t k_flush_bytes = 64u * 1024u;
    const size_t max_rec_bytes =
        sizeof(llama_pos) + sizeof(uint32_t) +
        (has_mrope ? 2u * sizeof(llama_pos) : 0u) +
        (has_ple   ? sizeof(llama_token)    : 0u) +
        (size_t) std::max<uint32_t>(1u, n_seq_max) * sizeof(llama_seq_id);
    std::vector<uint8_t> buf(k_flush_bytes + max_rec_bytes);
    size_t buf_used = 0;

    auto append_raw = [&buf, &buf_used](const void * src, size_t n) {
        std::memcpy(buf.data() + buf_used, src, n);
        buf_used += n;
    };

    std::vector<llama_seq_id> seq_ids;
    if (seq_id == -1) {
        seq_ids.reserve(n_seq_max);
    }

    for (const auto & range : cr.data) {
        for (uint32_t i = range.first; i < range.second; ++i) {
            const llama_pos pos = cells.pos_get(i);

            if (seq_id != -1) {
                const bool has_seq = cells.seq_has(i, seq_id);
                const uint32_t n_seq_id = has_seq ? 1u : 0u;
                append_raw(&pos, sizeof(pos));
                append_raw(&n_seq_id, sizeof(n_seq_id));
                if (has_mrope || has_ple) {
                    const auto & ext = cells.ext_get(i);
                    if (has_mrope) {
                        append_raw(&ext.x, sizeof(ext.x));
                        append_raw(&ext.y, sizeof(ext.y));
                    }
                    if (has_ple) {
                        append_raw(&ext.tok, sizeof(ext.tok));
                    }
                }
                if (has_seq) {
                    append_raw(&seq_id, sizeof(seq_id));
                }
            } else {
                seq_ids.clear();
                for (llama_seq_id cur = 0; cur < (int) n_seq_max; ++cur) {
                    if (cells.seq_has(i, cur)) {
                        seq_ids.push_back(cur);
                    }
                }
                const uint32_t n_seq_id = (uint32_t) seq_ids.size();
                append_raw(&pos, sizeof(pos));
                append_raw(&n_seq_id, sizeof(n_seq_id));
                if (has_mrope || has_ple) {
                    const auto & ext = cells.ext_get(i);
                    if (has_mrope) {
                        append_raw(&ext.x, sizeof(ext.x));
                        append_raw(&ext.y, sizeof(ext.y));
                    }
                    if (has_ple) {
                        append_raw(&ext.tok, sizeof(ext.tok));
                    }
                }
                if (!seq_ids.empty()) {
                    append_raw(seq_ids.data(), seq_ids.size() * sizeof(llama_seq_id));
                }
            }

            if (buf_used >= k_flush_bytes) {
                io.write(buf.data(), buf_used);
                buf_used = 0;
            }
        }
    }

    if (buf_used > 0) {
        io.write(buf.data(), buf_used);
    }
}

void llama_kv_cache::state_write_data(llama_io_write_i & io, const cell_ranges_t & cr, bool count_after_shift) const {
    const uint32_t v_trans_u32 = v_trans ? 1u : 0u;
    const uint32_t n_layer     = (uint32_t) layers.size();

    io.write(&v_trans_u32, sizeof(v_trans_u32));
    io.write(&n_layer, sizeof(n_layer));

    // A pending shift migrates streamed KV back to RAM before the real write.
    // Count the resulting tensor layout too: ON_DEVICE keeps those bytes off the wire.
    if (flash_streaming && flash_streamer && !v_trans && !count_after_shift) {
        uint32_t max_cell_end = 0;
        for (const auto & range : cr.data) {
            max_cell_end = std::max(max_cell_end, range.second);
        }
        for (uint32_t ikv = 0; ikv < n_layer; ++ikv) {
            const uint32_t il = layers[ikv].il;
            const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);
            auto * k = layers[ikv].k_stream[cr.strm];
            const int32_t k_type_i = (int32_t) k->type;
            io.write(&k_type_i, sizeof(k_type_i));
            const uint64_t k_size_row = ggml_row_size(k->type, n_embd_k_gqa);
            io.write(&k_size_row, sizeof(k_size_row));
            if (max_cell_end > 0) {
                const auto view = flash_streamer->acquire_layer(ikv, max_cell_end);
                for (const auto & range : cr.data) {
                    const size_t range_size = range.second - range.first;
                    io.write(view.k_data + (size_t) range.first * k_size_row, range_size * k_size_row);
                }
            }
        }
        for (uint32_t ikv = 0; ikv < n_layer; ++ikv) {
            const uint32_t il = layers[ikv].il;
            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);
            auto * v = layers[ikv].v_stream[cr.strm];
            if (!v) {
                continue;
            }
            const int32_t v_type_i = (int32_t) v->type;
            io.write(&v_type_i, sizeof(v_type_i));
            const uint64_t v_size_row = ggml_row_size(v->type, n_embd_v_gqa);
            io.write(&v_size_row, sizeof(v_size_row));
            if (max_cell_end > 0) {
                const auto view = flash_streamer->acquire_layer(ikv, max_cell_end);
                for (const auto & range : cr.data) {
                    const size_t range_size = range.second - range.first;
                    io.write(view.v_data + (size_t) range.first * v_size_row, range_size * v_size_row);
                }
            }
        }
        return;
    }

    // Iterate and write all the keys first, each row is a cell
    // Get whole range at a time
    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);

        auto * k = layer.k_stream[cr.strm];

        // Write key type
        const int32_t k_type_i = (int32_t) k->type;
        io.write(&k_type_i, sizeof(k_type_i));

        // Write row size of key
        const uint64_t k_size_row = ggml_row_size(k->type, n_embd_k_gqa);
        io.write(&k_size_row, sizeof(k_size_row));

        // Read each range of cells of k_size length and write out
        for (const auto & range : cr.data) {
            const size_t range_size = range.second - range.first;
            const size_t buf_size = range_size * k_size_row;
            io.write_tensor(k, range.first * k_size_row, buf_size);
        }
    }

    if (!v_trans) {
        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[cr.strm];
            if (!v) {
                continue;
            }

            // Write value type
            const int32_t v_type_i = (int32_t) v->type;
            io.write(&v_type_i, sizeof(v_type_i));

            // Write row size of value
            const uint64_t v_size_row = ggml_row_size(v->type, n_embd_v_gqa);
            io.write(&v_size_row, sizeof(v_size_row));

            // Read each range of cells of v_size length and write out
            for (const auto & range : cr.data) {
                const size_t range_size = range.second - range.first;
                const size_t buf_size = range_size * v_size_row;
                io.write_tensor(v, range.first * v_size_row, buf_size);
            }
        }
    } else {
        // When v is transposed, we also need the element size and get the element ranges from each row
        const uint32_t kv_size = get_alloc_size();

        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[cr.strm];
            if (!v) {
                continue;
            }

            // Write value type
            const int32_t v_type_i = (int32_t) v->type;
            io.write(&v_type_i, sizeof(v_type_i));

            // Write element size
            const uint32_t v_size_el = ggml_type_size(v->type);
            io.write(&v_size_el, sizeof(v_size_el));

            // Write GQA embedding size
            io.write(&n_embd_v_gqa, sizeof(n_embd_v_gqa));

            // For each row, we get the element values of each cell
            for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                // Read each range of cells of v_size_el length and write out
                for (const auto & range : cr.data) {
                    const size_t range_size = range.second - range.first;
                    const size_t src_offset = (range.first + j * kv_size) * v_size_el;
                    const size_t buf_size = range_size * v_size_el;
                    io.write_tensor(v, src_offset, buf_size);
                }
            }
        }
    }
}

bool llama_kv_cache::state_read_meta(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, slot_info & sinfo, llama_seq_id dest_seq_id, const slot_info * sinfo_in) {
    auto & cells = v_cells[strm];
    auto & head  = v_heads[strm];

    if (dest_seq_id != -1) {
        // single sequence: avoid shrinking paged buffers right before restoring cell_count cells
        seq_rm_cells(dest_seq_id, -1, -1, /*allow_reclaim=*/ false);
        if (cells.get_used() == 0) {
            head = 0;
        }

        llama_batch_allocr balloc(hparams.n_pos_per_embd());

        llama_ubatch ubatch = balloc.ubatch_reserve(cell_count, 1);

        ubatch.seq_id_unq[0] = dest_seq_id;

        const bool has_mrope = hparams.n_pos_per_embd() > 1;
        const bool has_ple   = hparams.ple_n_heads > 0;
        const size_t rec_bytes =
            sizeof(llama_pos) +
            sizeof(uint32_t) +
            (has_mrope ? 2u * sizeof(llama_pos) : 0u) +
            (has_ple   ? sizeof(llama_token)    : 0u) +
            sizeof(llama_seq_id);

        constexpr uint32_t k_chunk_cells = 4096u;
        std::vector<uint8_t> chunk_buf(std::min(cell_count, k_chunk_cells) * rec_bytes);

        for (uint32_t i0 = 0; i0 < cell_count; i0 += k_chunk_cells) {
            const uint32_t n_cur = std::min(k_chunk_cells, cell_count - i0);
            io.read(chunk_buf.data(), (size_t) n_cur * rec_bytes);

            const uint8_t * p = chunk_buf.data();
            for (uint32_t k = 0; k < n_cur; ++k) {
                const uint32_t i = i0 + k;
                llama_pos pos = 0;
                uint32_t  n_seq_id = 0;

                std::memcpy(&pos, p, sizeof(pos));
                p += sizeof(pos);
                std::memcpy(&n_seq_id, p, sizeof(n_seq_id));
                p += sizeof(n_seq_id);

                if (n_seq_id != 1) {
                    LLAMA_LOG_ERROR("%s: invalid seq_id-agnostic kv cell\n", __func__);
                    return false;
                }

                if (has_mrope) {
                    std::memcpy(&ubatch.pos[i + ubatch.n_tokens*2], p, sizeof(llama_pos));
                    p += sizeof(llama_pos);
                    std::memcpy(&ubatch.pos[i + ubatch.n_tokens], p, sizeof(llama_pos));
                    p += sizeof(llama_pos);
                }
                if (has_ple) {
                    std::memcpy(&ubatch.token[i], p, sizeof(llama_token));
                    p += sizeof(llama_token);
                }

                // discard saved seq_id - we use dest_seq_id instead
                p += sizeof(llama_seq_id);

                ubatch.pos[i]      = pos;
                ubatch.n_seq_id[i] = n_seq_id;
                ubatch.seq_id[i]   = &dest_seq_id;
            }
        }

        if (sinfo_in) {
            // this cache mirrors another one, so it takes that cache's layout instead of searching for its own cells
            if (sinfo_in->empty() || sinfo_in->n_stream() != 1 || sinfo_in->idxs[0].size() != cell_count) {
                LLAMA_LOG_ERROR("%s: mirrored slot layout holds %d cells, this cache restores %d\n", __func__,
                        sinfo_in->empty() ? 0 : (int) sinfo_in->idxs[0].size(), cell_count);
                return false;
            }

            sinfo = *sinfo_in;

            // the layout is cell indices, so it means the same in both caches only while their streams line up
            sinfo.s0 = strm;
            sinfo.s1 = strm;
            sinfo.strm[0] = strm;

            // seq_rm above freed exactly the cells this sequence held
            // anything else in the way is a cache that had already drifted, which this restore must not hide
            for (uint32_t i = 0; i < cell_count; ++i) {
                const uint32_t idx = sinfo.idxs[0][i];

                if (idx >= cells.size() || !cells.is_empty(idx)) {
                    LLAMA_LOG_ERROR("%s: cell %u of the mirrored slot layout is not free\n", __func__, idx);
                    return false;
                }
            }
        } else {
            sinfo = find_slot(ubatch, false);
            if (sinfo.empty()) {
                LLAMA_LOG_ERROR("%s: failed to find %d available cells in kv cache\n", __func__,  cell_count);
                return false;
            }
        }

        apply_ubatch(sinfo, ubatch);

        LLAMA_LOG_DEBUG("%s: cell_count = %d, dest_seq_id = %d\n", __func__, cell_count, dest_seq_id);

        // DEBUG CHECK: verify that all cells were allocated and have correct seq_id and pos values
        GGML_ASSERT(sinfo.n_stream() == 1);
        GGML_ASSERT(sinfo.idxs[0].size() == cell_count);
        for (uint32_t i = 0; i < cell_count; ++i) {
            const uint32_t idx = sinfo.idxs[0][i];
            GGML_ASSERT(cells.pos_get(idx) == ubatch.pos[i]);
            GGML_ASSERT(cells.seq_has(idx, dest_seq_id));
        }
    } else {
        // whole KV cache restore

        if (cell_count > cells.size()) {
            LLAMA_LOG_ERROR("%s: not enough cells in kv cache\n", __func__);
            return false;
        }

        // the cells go in from 0, so a mirrored cache lands on the same ones as long as it restores the same count. the layout itself carries no more information here
        if (sinfo_in && (sinfo_in->empty() || sinfo_in->n_stream() != 1 || sinfo_in->idxs[0].size() != cell_count)) {
            LLAMA_LOG_ERROR("%s: mirrored slot layout holds %d cells, this cache restores %d\n", __func__,
                    sinfo_in->empty() ? 0 : (int) sinfo_in->idxs[0].size(), cell_count);
            return false;
        }

        for (uint32_t i = 0; i < cell_count; ++i) {
            llama_pos pos;
            uint32_t  n_seq_id;

            io.read(&pos,      sizeof(pos));
            io.read(&n_seq_id, sizeof(n_seq_id));

            cells.pos_set(i, pos);

            if (has_cell_ext()) {
                llama_kv_cell_ext ext;
                if (hparams.n_pos_per_embd() > 1) {
                    io.read(&ext.x, sizeof(ext.x));
                    io.read(&ext.y, sizeof(ext.y));
                }
                if (hparams.ple_n_heads > 0) {
                    io.read(&ext.tok, sizeof(ext.tok));
                }
                cells.ext_set(i, ext);
            }

            for (uint32_t j = 0; j < n_seq_id; ++j) {
                llama_seq_id seq_id;
                io.read(&seq_id, sizeof(seq_id));

                if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
                    LLAMA_LOG_ERROR("%s: invalid seq_id, %d is out of range [0, %u)\n", __func__, seq_id, n_seq_max);
                    return false;
                }

                cells.seq_add(i, seq_id);
            }
        }

        // Create contiguous slot_info for whole cache restore
        sinfo.s0 = strm;
        sinfo.s1 = strm;
        sinfo.resize(1);
        sinfo.strm[0] = strm;
        sinfo.idxs[0].resize(cell_count);
        for (uint32_t i = 0; i < cell_count; ++i) {
            sinfo.idxs[0][i] = i;
        }

        head = 0;
    }

    return true;
}

bool llama_kv_cache::state_read_data(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, const slot_info & sinfo) {
    auto & cells = v_cells[strm];

    uint32_t v_trans_u32;
    uint32_t n_layer;

    io.read(&v_trans_u32, sizeof(v_trans_u32));
    io.read(&n_layer, sizeof(n_layer));

    if (n_layer != layers.size()) {
        LLAMA_LOG_ERROR("%s: mismatched layer count (%u instead of %u)\n", __func__, n_layer, (uint32_t) layers.size());
        return false;
    }

    if (cell_count > cells.size()) {
        LLAMA_LOG_ERROR("%s: not enough cells in kv cache to restore state (%u > %u)\n", __func__, cell_count, cells.size());
        return false;
    }

    if (v_trans != (bool) v_trans_u32) {
        LLAMA_LOG_ERROR("%s: incompatible V transposition\n", __func__);
        return false;
    }

    if (cell_count > 0) {
        if (sync_cb) {
            sync_cb();
        }
        if (paged_enabled) {
            // In multi-stream restores, flush any deferred reads from earlier streams
            // before resize_storage() can reallocate or copy backing buffers.
            if (n_stream > 1) {
                io.flush();
            }
            const bool can_skip_zero =
                !flash_streaming && !v_trans && n_stream == 1 &&
                sinfo.is_contiguous() && sinfo.head() == 0 &&
                v_cells[0].get_used() == cell_count;
            const bool cap_ok = can_skip_zero
                ? ensure_capacity_for_restore(cell_count)
                : ensure_capacity_for_sinfo(sinfo);
            if (!cap_ok) {
                LLAMA_LOG_ERROR("%s: failed to grow paged kv cache to restore %u cells\n", __func__, cell_count);
                return false;
            }
        }
    }

    if (flash_streaming && flash_streamer && !v_trans) {
        std::vector<std::vector<uint8_t>> k_bufs(layers.size());
        for (uint32_t ikv = 0; ikv < layers.size(); ++ikv) {
            const uint32_t il = layers[ikv].il;
            const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);
            auto * k = layers[ikv].k_stream[strm];
            int32_t k_type_i_ref;
            io.read(&k_type_i_ref, sizeof(k_type_i_ref));
            if ((int32_t) k->type != k_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched key type (%d != %d, layer %d)\n", __func__, (int32_t) k->type, k_type_i_ref, il);
                return false;
            }
            uint64_t k_size_row_ref;
            io.read(&k_size_row_ref, sizeof(k_size_row_ref));
            const size_t k_size_row = ggml_row_size(k->type, n_embd_k_gqa);
            if (k_size_row != k_size_row_ref) {
                LLAMA_LOG_ERROR("%s: mismatched key row size (%zu != %zu, layer %d)\n", __func__, k_size_row, (size_t) k_size_row_ref, il);
                return false;
            }
            if (cell_count > 0) {
                k_bufs[ikv].resize((size_t) cell_count * k_size_row);
                io.read(k_bufs[ikv].data(), k_bufs[ikv].size());
            }
        }
        std::vector<uint8_t> v_tmp;
        for (uint32_t ikv = 0; ikv < layers.size(); ++ikv) {
            const uint32_t il = layers[ikv].il;
            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);
            auto * v = layers[ikv].v_stream[strm];
            if (!v) {
                continue;
            }
            int32_t v_type_i_ref;
            io.read(&v_type_i_ref, sizeof(v_type_i_ref));
            if ((int32_t) v->type != v_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value type (%d != %d, layer %d)\n", __func__, (int32_t) v->type, v_type_i_ref, il);
                return false;
            }
            uint64_t v_size_row_ref;
            io.read(&v_size_row_ref, sizeof(v_size_row_ref));
            const size_t v_size_row = ggml_row_size(v->type, n_embd_v_gqa);
            if (v_size_row != v_size_row_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value row size (%zu != %zu, layer %d)\n", __func__, v_size_row, (size_t) v_size_row_ref, il);
                return false;
            }
            if (cell_count > 0) {
                v_tmp.resize((size_t) cell_count * v_size_row);
                io.read(v_tmp.data(), v_tmp.size());
                try {
                    if (sinfo.is_contiguous()) {
                        flash_streamer->write_tokens(ikv, sinfo.head(), cell_count, k_bufs[ikv].data(), v_tmp.data());
                    } else {
                        uint32_t i = 0;
                        while (i < cell_count) {
                            const uint32_t run_pos = sinfo.idxs[0][i];
                            uint32_t run_len = 1;
                            while (i + run_len < cell_count &&
                                   sinfo.idxs[0][i + run_len] == run_pos + run_len) {
                                ++run_len;
                            }
                            flash_streamer->write_tokens(ikv, run_pos, run_len,
                                    k_bufs[ikv].data() + (size_t) i * stream_k_row_bytes,
                                    v_tmp.data() + (size_t) i * v_size_row);
                            i += run_len;
                        }
                    }
                } catch (const std::exception & e) {
                    LLAMA_LOG_ERROR("%s: flash streamer write failed during state_read: %s\n", __func__, e.what());
                    return false;
                }
            }
        }
        return true;
    }

    // For each layer, read the keys for each cell, one row is one cell, read as one contiguous block
    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);

        auto * k = layer.k_stream[strm];

        // Read type of key
        int32_t k_type_i_ref;
        io.read(&k_type_i_ref, sizeof(k_type_i_ref));
        const int32_t k_type_i = (int32_t) k->type;
        if (k_type_i != k_type_i_ref) {
            LLAMA_LOG_ERROR("%s: mismatched key type (%d != %d, layer %d)\n", __func__, k_type_i, k_type_i_ref, il);
            return false;
        }

        // Read row size of key
        uint64_t k_size_row_ref;
        io.read(&k_size_row_ref, sizeof(k_size_row_ref));
        const size_t k_size_row = ggml_row_size(k->type, n_embd_k_gqa);
        if (k_size_row != k_size_row_ref) {
            LLAMA_LOG_ERROR("%s: mismatched key row size (%zu != %zu, layer %d)\n", __func__, k_size_row, (size_t) k_size_row_ref, il);
            return false;
        }

        if (cell_count) {
            if (sinfo.is_contiguous()) {
                // Fast path: contiguous cells, single memcpy
                io.read_tensor(k, sinfo.head() * k_size_row, cell_count * k_size_row);
            } else {
                // Slow path: scatter to non-contiguous positions
                for (uint32_t i = 0; i < cell_count; ++i) {
                    const size_t dst_offset = sinfo.idxs[0][i] * k_size_row;
                    io.read_tensor(k, dst_offset, k_size_row);
                }
            }
        }
    }

    if (!v_trans) {
        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[strm];
            if (!v) {
                continue;
            }

            // Read type of value
            int32_t v_type_i_ref;
            io.read(&v_type_i_ref, sizeof(v_type_i_ref));
            const int32_t v_type_i = (int32_t) v->type;
            if (v_type_i != v_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value type (%d != %d, layer %d)\n", __func__, v_type_i, v_type_i_ref, il);
                return false;
            }

            // Read row size of value
            uint64_t v_size_row_ref;
            io.read(&v_size_row_ref, sizeof(v_size_row_ref));
            const size_t v_size_row = ggml_row_size(v->type, n_embd_v_gqa);
            if (v_size_row != v_size_row_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value row size (%zu != %zu, layer %d)\n", __func__, v_size_row, (size_t) v_size_row_ref, il);
                return false;
            }

            if (cell_count) {
                if (sinfo.is_contiguous()) {
                    // Fast path: contiguous cells, single memcpy
                    io.read_tensor(v, sinfo.head() * v_size_row, cell_count * v_size_row);
                } else {
                    // Slow path: scatter to non-contiguous positions
                    for (uint32_t i = 0; i < cell_count; ++i) {
                        const size_t dst_offset = sinfo.idxs[0][i] * v_size_row;
                        io.read_tensor(v, dst_offset, v_size_row);
                    }
                }
            }
        }
    } else {
        // For each layer, read the values for each cell (transposed)
        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[strm];
            if (!v) {
                continue;
            }

            // Read type of value
            int32_t v_type_i_ref;
            io.read(&v_type_i_ref, sizeof(v_type_i_ref));
            const int32_t v_type_i = (int32_t) v->type;
            if (v_type_i != v_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value type (%d != %d, layer %d)\n", __func__, v_type_i, v_type_i_ref, il);
                return false;
            }

            // Read element size of value
            uint32_t v_size_el_ref;
            io.read(&v_size_el_ref, sizeof(v_size_el_ref));
            const size_t v_size_el = ggml_type_size(v->type);
            if (v_size_el != v_size_el_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value element size (%zu != %zu, layer %d)\n", __func__, v_size_el, (size_t) v_size_el_ref, il);
                return false;
            }

            // Read GQA embedding size
            uint32_t n_embd_v_gqa_ref;
            io.read(&n_embd_v_gqa_ref, sizeof(n_embd_v_gqa_ref));
            if (n_embd_v_gqa != n_embd_v_gqa_ref) {
                LLAMA_LOG_ERROR("%s: mismatched GQA embedding size (%u != %u, layer %d)\n", __func__, n_embd_v_gqa, n_embd_v_gqa_ref, il);
                return false;
            }

            if (cell_count) {
                const uint32_t alloc_size = get_alloc_size();
                if (sinfo.is_contiguous()) {
                    // Fast path: contiguous cells
                    const uint32_t h = sinfo.head();
                    for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                        const size_t dst_offset = (h + j * alloc_size) * v_size_el;
                        io.read_tensor(v, dst_offset, cell_count * v_size_el);
                    }
                } else {
                    // Slow path: scatter to non-contiguous positions
                    for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                        for (uint32_t i = 0; i < cell_count; ++i) {
                            const size_t dst_offset = (sinfo.idxs[0][i] + j * alloc_size) * v_size_el;
                            io.read_tensor(v, dst_offset, v_size_el);
                        }
                    }
                }
            }
        }
    }

    return true;
}
