#pragma once

#include <cstdint>

// Shared bookkeeping for the recurrent rollback ring (Qwen4 / delta-net).
//
// A graph with T new tokens produces at most T snapshots.  Snapshot slot s is
// the state after the first (T - s) new tokens, i.e. rollback by s tokens:
//
//   slot 0   = state after all T tokens (newest)
//   slot s   = state after T - s tokens
//   slot T-1 = state after 1 token (oldest produced by this graph)
//
// Slots >= T are caller-owned: the graph must not write them, because they
// still hold older states from previous ubatches.  This matches the GDN op,
// which writes target_slot = T - 1 - t for t in [0, T):
//   ggml/src/ggml-cpu/ops.cpp                      (target_slot >= 0)
//   ggml/src/ggml-hexagon/htp/gated-delta-net-ops.c (target_slot > 0 plus the
//   final write-back to slot 0)
//
// The conv history is stored as conv_input = [old history | T new tokens].
// The window for slot s starts at column T - s (not at T - s - 1): a conv
// state is the last state_cols columns *ending* at the token it follows.
namespace q4_rs_ring {

static inline int64_t slot_count(uint32_t n_rs_seq) {
    return (int64_t) n_rs_seq + 1;
}

static inline bool slot_is_written(int64_t n_tokens, int64_t slot) {
    return slot >= 0 && slot < n_tokens;
}

static inline int64_t conv_src_col(int64_t n_tokens, int64_t slot) {
    return n_tokens - slot;
}

} // namespace q4_rs_ring
