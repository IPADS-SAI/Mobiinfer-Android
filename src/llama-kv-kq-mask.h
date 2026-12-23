#pragma once

#include "llama-batch.h"
#include "llama-hparams.h"
#include "llama-impl.h"
#include "llama-kv-cells.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <unordered_map>
#include <vector>

struct llama_kv_kq_mask_args {
    const llama_hparams & hparams;
    const llama_ubatch  * ubatch;

    const std::vector<llama_kv_cells> & v_cells;
    const std::vector<uint32_t>       & seq_to_stream;

    uint32_t       n_swa;
    uint32_t       n_swa_sink;
    llama_swa_type swa_type;

    int64_t n_kv;
    int64_t n_stream;
    int64_t n_tps;

    const uint32_t * tree_cells;
    uint8_t          n_tree_nodes;
};

template<typename T>
static inline void llama_kv_fill_mask_keep(T * dst, uint32_t count, T mask_keep) {
    if (count == 0) {
        return;
    }
    if constexpr (std::is_same_v<T, float> || std::is_same_v<T, ggml_fp16_t>) {
        // IEEE 754 +0.0f (0x00000000) and +0.0h (0x0000) are both all-zero bits.
        std::memset(dst, 0, (size_t) count * sizeof(T));
    } else {
        std::fill_n(dst, count, mask_keep);
    }
}

template<typename T>
static inline void llama_kv_fill_mask_drop(T * dst, uint32_t count, T mask_drop) {
    if (count == 0) {
        return;
    }
    if constexpr (std::is_same_v<T, ggml_fp16_t>) {
        uint16_t bits = 0;
        std::memcpy(&bits, &mask_drop, sizeof(bits));
        const uint64_t pat =
            (uint64_t) bits |
            ((uint64_t) bits << 16) |
            ((uint64_t) bits << 32) |
            ((uint64_t) bits << 48);
        uint32_t i = 0;
        for (; i + 4u <= count; i += 4u) {
            std::memcpy(dst + i, &pat, sizeof(pat));
        }
        for (; i < count; ++i) {
            dst[i] = mask_drop;
        }
    } else if constexpr (std::is_same_v<T, float>) {
        uint32_t bits = 0;
        std::memcpy(&bits, &mask_drop, sizeof(bits));
        const uint64_t pat = (uint64_t) bits | ((uint64_t) bits << 32);
        uint32_t i = 0;
        for (; i + 2u <= count; i += 2u) {
            std::memcpy(dst + i, &pat, sizeof(pat));
        }
        for (; i < count; ++i) {
            dst[i] = mask_drop;
        }
    } else {
        std::fill_n(dst, count, mask_drop);
    }
}

template<typename T, bool causal, bool swa, bool is_2d, bool alibi, bool use_fast_path = true>
static void llama_kv_set_input_kq_mask_impl(const llama_kv_kq_mask_args & args, T * data) {
    const auto & ubatch = args.ubatch;

    const auto & v_cells       = args.v_cells;
    const auto & seq_to_stream = args.seq_to_stream;

    const uint32_t       n_swa      = args.n_swa;
    const uint32_t       n_swa_sink = args.n_swa_sink;
    const llama_swa_type swa_type   = args.swa_type;

    const int64_t n_kv     = args.n_kv;
    const int64_t n_stream = args.n_stream;
    const int64_t n_tps    = args.n_tps;

    const uint8_t    n_tree_nodes = args.n_tree_nodes;
    const uint32_t * tree_cells   = args.tree_cells;
    const bool tree_verify = (n_tree_nodes > 0 && tree_cells != nullptr && n_stream == 1 && n_tps == (int64_t) n_tree_nodes);
    uint8_t tree_anc[8][8] = {};
    uint32_t min_tree_cell = std::numeric_limits<uint32_t>::max();
    if (tree_verify) {
        for (uint8_t qi = 0; qi < n_tree_nodes; ++qi) {
            if (tree_cells[qi] < min_tree_cell) {
                min_tree_cell = tree_cells[qi];
            }
            int8_t cur = (int8_t) qi;
            while (cur >= 0) {
                tree_anc[qi][cur] = 1;
                cur = ubatch->tree_parent[cur];
            }
        }
    }

    const T mask_keep = llama_cast<T>(0.0f);
    const T mask_drop = llama_cast<T>(-INFINITY);

    const bool reuse_seq_mask  = !alibi && n_tps > 1;
    const bool single_seq_mask = reuse_seq_mask && ubatch->n_seqs_unq == 1;

    // the min position in the batch for each sequence (only read when reuse_seq_mask is active)
    llama_pos seq_pos_min[LLAMA_MAX_SEQ];
    if (reuse_seq_mask) {
        std::fill(seq_pos_min, seq_pos_min + LLAMA_MAX_SEQ, INT32_MAX);

        for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
            const llama_seq_id seq_id = ubatch->seq_id[i][0];

            seq_pos_min[seq_id] = std::min(seq_pos_min[seq_id], ubatch->pos[i]);
        }
    }

    for (uint32_t s = 0; s < n_stream; ++s) {
        // bookkeeping of the KQ mask cells that could change for other tokens of the same sequence
        bool                                                    single_has_srct = false;
        uint32_t                                                single_srct     = 0;
        std::vector<uint32_t>                                   single_idxs;
        std::unordered_map<llama_seq_id, uint32_t>              seq_srct;
        std::unordered_map<llama_seq_id, std::vector<uint32_t>> seq_idxs;

        for (uint32_t ii = 0; ii < n_tps; ++ii) {
            const uint32_t i = s*n_tps + ii;

            const llama_seq_id seq_id = ubatch->seq_id[i][0];

            const auto & cells = v_cells.at(seq_to_stream[seq_id]);

                  llama_pos p0 = -1;
            const llama_pos p1 = ubatch->pos[i];

            // for M-RoPE
            const llama_pos p1_x = is_2d ? ubatch->pos[i + ubatch->n_tokens*2] : 0;
            const llama_pos p1_y = is_2d ? ubatch->pos[i + ubatch->n_tokens]   : 0;

            const uint64_t idst = (uint64_t) n_kv*i;
            T * const row = data + idst;

            // Fast direct-prefix check: when the live cells are almost entirely covered by the
            // contiguous single-sequence identity prefix [0, id_prefix) (leaving <= 64 tail cells),
            // emit every row directly via vectorized memset/fill + tiny tail scan without heap
            // allocations or O(n_swa) reuse_seq_mask scans.
            bool     direct_prefix = false;
            uint32_t used_p1       = (uint32_t) n_kv;
            uint32_t pfx           = 0;

            if constexpr (use_fast_path && !alibi && !is_2d) {
                used_p1 = std::min<uint32_t>((uint32_t) n_kv, cells.used_max_p1());
                if (p1 >= 0 && cells.id_prefix_size() > 0 && cells.id_prefix_seq_get() == seq_id &&
                    !(swa && swa_type == LLAMA_SWA_TYPE_CHUNKED && n_swa == 0)) {
                    pfx = std::min<uint32_t>(cells.id_prefix_size(), used_p1);
                    if (tree_verify && pfx > min_tree_cell) {
                        pfx = min_tree_cell;
                    }
                    if (pfx > 0 && (used_p1 - pfx) <= 64u) {
                        direct_prefix = true;
                    }
                }
            }

            // for tokens of the same sequence, the mask is mostly the same, so we can reuse it
            // the only cells that could change are the ones that are with similar positions as the
            //   ones in the batch (i.e. due to causal masking, SWA, etc.)
            // keep track of those cells and shortcut the loop to save time
            // note: this optimization is not compatible with Alibi position encoding
            // ref:  https://github.com/ggml-org/llama.cpp/pull/18842
            bool prev = false;

            std::vector<uint32_t> * idxs_ptr = nullptr;

            if (reuse_seq_mask && !direct_prefix) {
                if (single_seq_mask) {
                    idxs_ptr = &single_idxs;
                    if (single_has_srct) {
                        const uint64_t idst_prev = (uint64_t) n_kv*single_srct;
                        std::copy(data + idst_prev, data + idst_prev + n_kv, row);
                        prev = true;
                    } else {
                        single_idxs.clear();
                        single_idxs.reserve(ubatch->n_tokens + n_swa + 32);
                        single_srct     = i;
                        single_has_srct = true;
                    }
                } else {
                    auto & idxs = seq_idxs[seq_id];
                    idxs_ptr = &idxs;
                    if (seq_srct.find(seq_id) != seq_srct.end()) {
                        const uint32_t srct = seq_srct[seq_id];

                        const uint64_t idst_prev = (uint64_t) n_kv*srct;

                        std::copy(data + idst_prev, data + idst_prev + n_kv, row);

                        prev = true;
                    } else {
                        idxs.clear();
                        idxs.reserve(ubatch->n_tokens + n_swa + 32);

                        seq_srct[seq_id] = i;
                    }
                }
            }

            uint32_t jj_beg = 0;
            uint32_t jj_end = (uint32_t) n_kv;

            if constexpr (use_fast_path) {
                if (prev) {
                    jj_end = (uint32_t) idxs_ptr->size();
                } else {
                    if constexpr (alibi || is_2d) {
                        used_p1 = std::min<uint32_t>((uint32_t) n_kv, cells.used_max_p1());
                    }

                    // Cells in [used_p1, n_kv) are guaranteed empty -> mask_drop without per-cell checks.
                    llama_kv_fill_mask_drop(row + used_p1, (uint32_t) n_kv - used_p1, mask_drop);
                    jj_end = used_p1;

                    if constexpr (!alibi && !is_2d) {
                        uint32_t fast_pfx = pfx;

                        // When recording reuse_seq_mask indices (non-direct path with >64 tail cells),
                        // only skip cells guaranteed NOT to satisfy `p0 + (n_swa + 32) >= seq_pos_min[seq_id]`.
                        if (!direct_prefix && reuse_seq_mask && fast_pfx > 0) {
                            if (n_swa > (uint32_t) (INT32_MAX - 32)) {
                                fast_pfx = 0;
                            } else {
                                const int64_t cutoff = (int64_t) seq_pos_min[seq_id] - (int64_t) n_swa - 32;
                                if (cutoff <= 0) {
                                    fast_pfx = 0;
                                } else if (cutoff < (int64_t) fast_pfx) {
                                    fast_pfx = (uint32_t) cutoff;
                                }
                            }
                        }

                        if (fast_pfx > 0) {
                            const uint32_t causal_end = causal
                                ? (uint32_t) std::min<int64_t>((int64_t) fast_pfx, (int64_t) p1 + 1)
                                : fast_pfx;

                            if constexpr (!swa) {
                                llama_kv_fill_mask_keep(row,              causal_end,            mask_keep);
                                llama_kv_fill_mask_drop(row + causal_end, fast_pfx - causal_end, mask_drop);
                            } else {
                                switch (swa_type) {
                                    case LLAMA_SWA_TYPE_NONE: {
                                        llama_kv_fill_mask_keep(row,              causal_end,            mask_keep);
                                        llama_kv_fill_mask_drop(row + causal_end, fast_pfx - causal_end, mask_drop);
                                    } break;
                                    case LLAMA_SWA_TYPE_STANDARD: {
                                        if (n_swa_sink > 0 && n_swa > n_swa_sink) {
                                            const uint32_t sink_end    = std::min<uint32_t>(n_swa_sink, causal_end);
                                            const int64_t  local_win   = (int64_t) (n_swa - n_swa_sink);
                                            const int64_t  drop_end_64 = (int64_t) p1 - local_win + 1;
                                            const uint32_t local_beg   = (drop_end_64 <= (int64_t) sink_end)
                                                ? sink_end
                                                : (uint32_t) std::min<int64_t>(drop_end_64, (int64_t) causal_end);

                                            if (local_beg == sink_end) {
                                                llama_kv_fill_mask_keep(row, causal_end, mask_keep);
                                            } else {
                                                llama_kv_fill_mask_keep(row,             sink_end,              mask_keep);
                                                llama_kv_fill_mask_drop(row + sink_end,  local_beg - sink_end,  mask_drop);
                                                llama_kv_fill_mask_keep(row + local_beg, causal_end - local_beg, mask_keep);
                                            }
                                            llama_kv_fill_mask_drop(row + causal_end, fast_pfx - causal_end, mask_drop);
                                        } else {
                                            const int64_t  drop_end_64 = (int64_t) p1 - (int64_t) n_swa + 1;
                                            const uint32_t local_beg   = (drop_end_64 <= 0)
                                                ? 0u
                                                : (uint32_t) std::min<int64_t>(drop_end_64, (int64_t) causal_end);

                                            llama_kv_fill_mask_drop(row,              local_beg,              mask_drop);
                                            llama_kv_fill_mask_keep(row + local_beg,  causal_end - local_beg, mask_keep);
                                            llama_kv_fill_mask_drop(row + causal_end, fast_pfx - causal_end,  mask_drop);
                                        }
                                    } break;
                                    case LLAMA_SWA_TYPE_CHUNKED: {
                                        const int64_t  chunk_start = ((int64_t) p1 / (int64_t) n_swa) * (int64_t) n_swa;
                                        const uint32_t local_beg   = (chunk_start <= 0)
                                            ? 0u
                                            : (uint32_t) std::min<int64_t>(chunk_start, (int64_t) causal_end);

                                        llama_kv_fill_mask_drop(row,              local_beg,              mask_drop);
                                        llama_kv_fill_mask_keep(row + local_beg,  causal_end - local_beg, mask_keep);
                                        llama_kv_fill_mask_drop(row + causal_end, fast_pfx - causal_end,  mask_drop);
                                    } break;
                                    case LLAMA_SWA_TYPE_SYMMETRIC: {
                                        const int64_t  half_n_swa = (int64_t) ((int32_t) n_swa / 2);
                                        const int64_t  sym_beg_64 = std::max<int64_t>(0, std::min<int64_t>((int64_t) p1 - half_n_swa, (int64_t) causal_end));
                                        const int64_t  sym_end_64 = std::max<int64_t>(sym_beg_64, std::min<int64_t>((int64_t) p1 + half_n_swa + 1, (int64_t) causal_end));
                                        const uint32_t sym_beg    = (uint32_t) sym_beg_64;
                                        const uint32_t sym_end    = (uint32_t) sym_end_64;

                                        llama_kv_fill_mask_drop(row,           sym_beg,            mask_drop);
                                        llama_kv_fill_mask_keep(row + sym_beg, sym_end - sym_beg,  mask_keep);
                                        llama_kv_fill_mask_drop(row + sym_end, fast_pfx - sym_end, mask_drop);
                                    } break;
                                }
                            }

                            jj_beg = fast_pfx;
                        }
                    }
                }
            }

            const bool record_reuse = reuse_seq_mask && !direct_prefix && !prev;

            for (uint32_t jj = jj_beg; jj < jj_end; ++jj) {
                uint32_t j = jj;
                bool is_tree_cell = false;

                // we have an existing mask for this sequence -> update just seq_idxs
                if (prev) {
                    if constexpr (!use_fast_path) {
                        if (jj >= idxs_ptr->size()) {
                            break;
                        }
                    }

                    j = (*idxs_ptr)[jj];
                }

                if (cells.is_empty(j)) {
                    goto skip;
                }

                // mask the token if not the same sequence
                if (!cells.seq_has(j, seq_id)) {
                    goto skip;
                }

                p0 = cells.pos_get(j);

                if (record_reuse) {
                    // record all cells for which: p0 >= seq_pos_min[seq_id] - n_swa - 32
                    if (p0 + (int32_t) (n_swa + 32) >= seq_pos_min[seq_id]) {
                        idxs_ptr->push_back(j);
                    }
                }

                if (tree_verify) {
                    for (uint8_t tk = 0; tk < n_tree_nodes; ++tk) {
                        if (tree_cells[tk] == j) {
                            is_tree_cell = true;
                            if (!tree_anc[ii][tk]) {
                                goto skip;
                            }
                            break;
                        }
                    }
                }

                if (causal && !is_tree_cell) {
                    // mask future tokens
                    if (p0 > p1) {
                        goto skip;
                    }

                    // M-RoPE causal mask
                    if (is_2d) {
                        if (p0 == p1) {
                            const auto & p0_ext = cells.ext_get(j);

                            if (p0_ext.is_2d_gt(p1_x, p1_y)) {
                                goto skip;
                            }
                        }
                    }
                }

                // apply SWA if any
                if (swa) {
                    if (llama_hparams::is_masked_swa(n_swa, swa_type, p0, p1, n_swa_sink)) {
                        goto skip;
                    }
                }

                if (alibi) {
                    row[j] = llama_cast<T>(static_cast<float>(-std::abs(p0 - p1)));
                } else {
                    row[j] = mask_keep;
                }

                continue;
skip:
                row[j] = mask_drop;
            }
        }
    }
}

template<typename T, bool causal, bool swa, bool is_2d, bool use_fast_path = true>
static void llama_kv_set_input_kq_mask_dispatch_alibi(const llama_kv_kq_mask_args & args, T * data) {
    if (args.hparams.use_alibi) {
        llama_kv_set_input_kq_mask_impl<T, causal, swa, is_2d, true,  use_fast_path>(args, data);
    } else {
        llama_kv_set_input_kq_mask_impl<T, causal, swa, is_2d, false, use_fast_path>(args, data);
    }
}

template<typename T, bool causal, bool swa, bool use_fast_path = true>
static void llama_kv_set_input_kq_mask_dispatch_2d(const llama_kv_kq_mask_args & args, T * data) {
    if (args.ubatch->is_pos_2d()) {
        llama_kv_set_input_kq_mask_dispatch_alibi<T, causal, swa, true,  use_fast_path>(args, data);
    } else {
        llama_kv_set_input_kq_mask_dispatch_alibi<T, causal, swa, false, use_fast_path>(args, data);
    }
}

template<typename T, bool causal, bool use_fast_path = true>
static void llama_kv_set_input_kq_mask_dispatch_swa(const llama_kv_kq_mask_args & args, T * data) {
    if (args.swa_type != LLAMA_SWA_TYPE_NONE) {
        llama_kv_set_input_kq_mask_dispatch_2d<T, causal, true,  use_fast_path>(args, data);
    } else {
        llama_kv_set_input_kq_mask_dispatch_2d<T, causal, false, use_fast_path>(args, data);
    }
}

template<typename T, bool use_fast_path = true>
static void llama_kv_set_input_kq_mask(const llama_kv_kq_mask_args & args, T * data, bool causal_attn) {
    if (causal_attn) {
        llama_kv_set_input_kq_mask_dispatch_swa<T, true,  use_fast_path>(args, data);
    } else {
        llama_kv_set_input_kq_mask_dispatch_swa<T, false, use_fast_path>(args, data);
    }
}
