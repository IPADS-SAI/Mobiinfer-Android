#pragma once

// Host-only Stage-2 MoE compiled-batch slice-resume replay engine.
//
// Keeps at most one compiled opbatch in flight on the DSP so an early-break
// HTP_STATUS_MOE_MISS at layer `il` never races with a subsequent batch. On
// miss, validates the packed `(rel_op, host_node_idx)` payload against the
// compiled batch's `h_ops` and sorted `moe_slot_map_nodes` table, runs the
// host miss handler (loading only layer `il`'s missing experts into pre-bound
// slots and updating `stage2_slot_table`/`slot_ids` in-place), verifies that
// neither slab bindings nor Hexagon buffer mappings changed mid-graph, and
// resumes the same compiled batch from `miss_abs_op + 1` with zero repacking.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

template<typename TensorPtr>
struct ggml_hexagon_moe_slot_map_ref {
    uint32_t  node_idx = 0;
    TensorPtr tensor   = nullptr;
};

template<typename TensorPtr>
static inline TensorPtr ggml_hexagon_find_moe_slot_map_ref(
        const std::vector<ggml_hexagon_moe_slot_map_ref<TensorPtr>> & refs,
        uint32_t node_idx) {
    const auto it = std::lower_bound(
            refs.begin(), refs.end(), node_idx,
            [](const ggml_hexagon_moe_slot_map_ref<TensorPtr> & ref, uint32_t key) {
                return ref.node_idx < key;
            });
    if (it != refs.end() && it->node_idx == node_idx) {
        return it->tensor;
    }
    return nullptr;
}

enum class ggml_hexagon_stage2_replay_status {
    OK = 0,
    BACKEND_ERROR,
    INVALID_MISS_PAYLOAD,
    MISSING_SLOT_MAP_REF,
    ON_MISS_FAILED,
    GEN_CHANGED_MID_GRAPH,
};

struct ggml_hexagon_stage2_replay_diag {
    size_t   batch_idx     = 0;
    uint32_t batch_n_ops   = 0;
    uint32_t slice_start   = 0;
    uint32_t miss_rel_op   = 0;
    uint32_t miss_abs_op   = 0;
    uint32_t miss_node_idx = 0;
};

template<typename BatchVec, typename TensorPtr, typename FlushPeersFn, typename ExecSliceFn, typename OnMissFn>
static ggml_hexagon_stage2_replay_status ggml_hexagon_stage2_replay_batches(
        const BatchVec &                                              batches,
        size_t                                                        node_count,
        const std::vector<ggml_hexagon_moe_slot_map_ref<TensorPtr>> & moe_refs,
        uint32_t                                                      moe_map_opcode,
        FlushPeersFn &&                                               flush_peers_fn,
        ExecSliceFn &&                                                exec_slice_fn,
        OnMissFn &&                                                   on_miss_fn,
        ggml_hexagon_stage2_replay_diag *                             out_diag = nullptr) {
    for (size_t bi = 0; bi < batches.size(); ++bi) {
        const auto & cb = batches[bi];
        const uint32_t n_ops = (uint32_t) cb.h_ops.size();
        if (n_ops == 0) {
            continue;
        }

        flush_peers_fn();

        uint32_t slice_start = 0;
        while (slice_start < n_ops) {
            bool     miss_pending  = false;
            uint32_t miss_packed   = 0;
            bool     backend_error = false;

            exec_slice_fn(cb, slice_start, miss_pending, miss_packed, backend_error);

            if (miss_pending) {
                const uint32_t miss_rel_op   = (miss_packed >> 16) & 0xFFFFu;
                const uint32_t miss_node_idx = miss_packed & 0xFFFFu;
                const uint32_t miss_abs_op   = slice_start + miss_rel_op;

                if (out_diag) {
                    out_diag->batch_idx     = bi;
                    out_diag->batch_n_ops   = n_ops;
                    out_diag->slice_start   = slice_start;
                    out_diag->miss_rel_op   = miss_rel_op;
                    out_diag->miss_abs_op   = miss_abs_op;
                    out_diag->miss_node_idx = miss_node_idx;
                }

                if (miss_abs_op >= n_ops ||
                    miss_node_idx >= node_count ||
                    (uint32_t) cb.h_ops[miss_abs_op].opcode != moe_map_opcode ||
                    (uint32_t) cb.h_ops[miss_abs_op].params[1] != miss_node_idx) {
                    return ggml_hexagon_stage2_replay_status::INVALID_MISS_PAYLOAD;
                }

                TensorPtr miss_tensor = ggml_hexagon_find_moe_slot_map_ref(moe_refs, miss_node_idx);
                if (!miss_tensor) {
                    return ggml_hexagon_stage2_replay_status::MISSING_SLOT_MAP_REF;
                }

                bool gen_changed = false;
                if (!on_miss_fn(miss_tensor, miss_node_idx, gen_changed)) {
                    return ggml_hexagon_stage2_replay_status::ON_MISS_FAILED;
                }
                if (gen_changed) {
                    return ggml_hexagon_stage2_replay_status::GEN_CHANGED_MID_GRAPH;
                }

                slice_start = miss_abs_op + 1;
                continue;
            }

            if (backend_error) {
                if (out_diag) {
                    out_diag->batch_idx   = bi;
                    out_diag->batch_n_ops = n_ops;
                    out_diag->slice_start = slice_start;
                }
                return ggml_hexagon_stage2_replay_status::BACKEND_ERROR;
            }

            break;
        }
    }

    return ggml_hexagon_stage2_replay_status::OK;
}

// Validate a mid-graph Stage-2 rebuild after `on_miss` mutated slab/buffer
// mappings (e.g. paged DMA64 chunk alloc/evict). Ensures the rebuilt compute
// node vector preserves the exact `HTP_OP_MOE_MAP_SLOTS` node at
// `miss_node_idx` and computes the strictly advancing suffix resume cursor
// `miss_node_idx + 1`. Fails closed (`false`) on any mismatch.
template<typename TensorPtr, typename OpcodeAtFn, typename TensorAtFn>
static inline bool ggml_hexagon_stage2_validate_rebuild_resume(
        uint32_t     miss_node_idx,
        TensorPtr    expected_miss_tensor,
        size_t       rebuilt_node_count,
        OpcodeAtFn && opcode_at,
        TensorAtFn && tensor_at,
        uint32_t     moe_map_opcode,
        size_t &     out_resume_cursor) {
    if (!expected_miss_tensor || miss_node_idx >= rebuilt_node_count) {
        return false;
    }
    if ((uint32_t) opcode_at(miss_node_idx) != moe_map_opcode) {
        return false;
    }
    if (tensor_at(miss_node_idx) != expected_miss_tensor) {
        return false;
    }
    out_resume_cursor = (size_t) miss_node_idx + 1u;
    return true;
}

// Compact a compiled opbatch suffix `[start_op, n_ops)` into a self-contained
// wire slice containing ONLY the `h_bufs` and `h_tens` referenced by remaining
// ops, preserving ascending buffer/tensor order and remapping `src[]`/`dst[]`/
// `t.ti`/`t.bi`. Leaves all `op.params[]` (including Stage-2 `host_node_idx`
// and colocated SwiGLU byte deltas) intact. Fails closed (`false`) on any
// out-of-range index so the caller can fall back to the full compiled batch.
template<typename Batch, typename Slice>
static bool ggml_hexagon_compact_compiled_slice(
        const Batch & cb,
        uint32_t      start_op,
        Slice &       out_slice) {
    out_slice.start_op = start_op;
    out_slice.h_bufs.clear();
    out_slice.h_tens.clear();
    out_slice.h_ops.clear();

    const size_t n_ops  = cb.h_ops.size();
    const size_t n_tens = cb.h_tens.size();
    const size_t n_bufs = cb.h_bufs.size();
    if (start_op == 0 || start_op >= n_ops || n_tens > 0xFFFFu || n_bufs > 0xFFFFu) {
        return false;
    }

    std::vector<uint8_t> tens_used(n_tens, 0u);
    for (size_t oi = start_op; oi < n_ops; ++oi) {
        const auto & op = cb.h_ops[oi];
        for (uint16_t si : op.src) {
            if (si == 0xFFFFu) {
                continue;
            }
            if (si >= n_tens) {
                return false;
            }
            tens_used[si] = 1u;
        }
        for (uint16_t di : op.dst) {
            if (di == 0xFFFFu) {
                continue;
            }
            if (di >= n_tens) {
                return false;
            }
            tens_used[di] = 1u;
        }
    }

    std::vector<uint16_t> old_to_new_ti(n_tens, 0xFFFFu);
    std::vector<uint8_t>  bufs_used(n_bufs, 0u);
    size_t active_tens = 0;
    for (size_t ti = 0; ti < n_tens; ++ti) {
        active_tens += tens_used[ti];
    }
    out_slice.h_tens.reserve(active_tens);
    for (size_t ti = 0; ti < n_tens; ++ti) {
        if (!tens_used[ti]) {
            continue;
        }
        auto t = cb.h_tens[ti];
        if (t.bi >= n_bufs) {
            return false;
        }
        bufs_used[t.bi] = 1u;
        const uint16_t new_ti = (uint16_t) out_slice.h_tens.size();
        old_to_new_ti[ti] = new_ti;
        t.ti = new_ti;
        out_slice.h_tens.push_back(t);
    }

    std::vector<uint16_t> old_to_new_bi(n_bufs, 0xFFFFu);
    size_t active_bufs = 0;
    for (size_t bi = 0; bi < n_bufs; ++bi) {
        active_bufs += bufs_used[bi];
    }
    out_slice.h_bufs.reserve(active_bufs);
    for (size_t bi = 0; bi < n_bufs; ++bi) {
        if (!bufs_used[bi]) {
            continue;
        }
        old_to_new_bi[bi] = (uint16_t) out_slice.h_bufs.size();
        out_slice.h_bufs.push_back(cb.h_bufs[bi]);
    }

    for (auto & t : out_slice.h_tens) {
        t.bi = old_to_new_bi[t.bi];
    }

    out_slice.h_ops.reserve(n_ops - start_op);
    for (size_t oi = start_op; oi < n_ops; ++oi) {
        auto op = cb.h_ops[oi];
        for (uint16_t & si : op.src) {
            if (si != 0xFFFFu) {
                si = old_to_new_ti[si];
            }
        }
        for (uint16_t & di : op.dst) {
            if (di != 0xFFFFu) {
                di = old_to_new_ti[di];
            }
        }
        out_slice.h_ops.push_back(op);
    }

    return true;
}
