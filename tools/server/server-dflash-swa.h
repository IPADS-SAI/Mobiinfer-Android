#pragma once

#include "llama.h"

#include <algorithm>
#include <cstdint>
#include <vector>

// Pure, testable chunk-selection planner for lossless all-SWA DFlash2 prompt-prefix skip
// with optional Attention-Sink SWA (`n_swa_sink`).
//
// For a standard-SWA draft model with total window `n_swa` and attention-sink size `n_swa_sink`
// (`0 <= n_swa_sink < n_swa`), the local sliding window is `local_win = n_swa - n_swa_sink`.
// Every prompt token at position `p` in the middle gap `[n_swa_sink, keep_from)` is strictly
// masked (`-inf`) and evicted before any draft query at `p1 >= earliest_query_pos`
// (or `earliest_query_pos - 1` when `extra_margin == 1` for checkpoint rollback safety).
//
// Both the sink prefix `[0, n_swa_sink)` AND the local tail `[keep_from, n_prompt)` are kept;
// chunks that straddle either boundary (or both boundaries on split chunk 0!) are filtered to
// exact kept row indices in strictly increasing order.

struct server_dflash_swa_plan {
    llama_pos n_swa_sink = 0; // [0, n_swa_sink) are always kept (attention sinks)
    llama_pos keep_from  = 0; // [keep_from, ...) are kept (local sliding-window tail)

    // True iff the plan skips a non-empty middle gap [n_swa_sink, keep_from).
    bool has_skip_gap() const {
        return keep_from > n_swa_sink;
    }

    // True iff token at position `p` must be fed to the DFlash2 draft model.
    bool should_keep(llama_pos p) const {
        if (!has_skip_gap()) {
            return true;
        }
        return p < n_swa_sink || p >= keep_from;
    }
};

inline server_dflash_swa_plan server_dflash_swa_make_plan(
        llama_pos earliest_query_pos,
        int32_t   n_swa,
        int32_t   n_swa_sink,
        llama_pos extra_margin = 0) {
    server_dflash_swa_plan plan;
    if (n_swa <= 0) {
        return plan;
    }
    const int32_t   sink      = (n_swa_sink > 0 && n_swa_sink < n_swa) ? n_swa_sink : 0;
    const int32_t   local_win = n_swa - sink;
    const llama_pos margin    = std::max<llama_pos>(0, extra_margin);
    plan.n_swa_sink = (llama_pos) sink;
    plan.keep_from  = std::max<llama_pos>((llama_pos) sink, earliest_query_pos - (llama_pos) local_win - margin);
    return plan;
}

enum server_dflash_swa_chunk_action {
    SERVER_DFLASH_SWA_CHUNK_KEEP_ALL = 0, // feed entire chunk to draft
    SERVER_DFLASH_SWA_CHUNK_SKIP_ALL = 1, // skip target htap extraction + draft injection completely
    SERVER_DFLASH_SWA_CHUNK_PARTIAL  = 2, // keep subset of rows (sink prefix, tail, or both!)
};

inline server_dflash_swa_chunk_action server_dflash_swa_classify_chunk(
        const server_dflash_swa_plan & plan,
        const llama_pos * pos,
        int32_t n_tokens) {
    if (!plan.has_skip_gap() || pos == nullptr || n_tokens <= 0) {
        return SERVER_DFLASH_SWA_CHUNK_KEEP_ALL;
    }
    bool any_kept    = false;
    bool any_skipped = false;
    for (int32_t r = 0; r < n_tokens; ++r) {
        if (plan.should_keep(pos[r])) {
            any_kept = true;
        } else {
            any_skipped = true;
        }
    }
    if (!any_kept) {
        return SERVER_DFLASH_SWA_CHUNK_SKIP_ALL;
    }
    if (any_skipped) {
        return SERVER_DFLASH_SWA_CHUNK_PARTIAL;
    }
    return SERVER_DFLASH_SWA_CHUNK_KEEP_ALL;
}

inline void server_dflash_swa_filter_rows(
        const server_dflash_swa_plan & plan,
        const llama_pos * pos,
        int32_t n_tokens,
        std::vector<int32_t> & src_rows_out) {
    src_rows_out.clear();
    if (pos == nullptr || n_tokens <= 0) {
        return;
    }
    src_rows_out.reserve((size_t) n_tokens);
    for (int32_t r = 0; r < n_tokens; ++r) {
        if (plan.should_keep(pos[r])) {
            src_rows_out.push_back(r);
        }
    }
}
