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

// True iff draft SWA-sink KV must be cleared after `common_context_seq_rm(ctx_dft, slot, p0, -1)`.
//
// When a gap `[dft_max_after + 1, p0)` exists (`0 <= dft_max_after < p0 - 1`), it is valid ONLY
// during forward multi-chunk `dflash_swa_skip` prefill where:
//   1. No backward rollback occurred (`dft_max_before < p0`, so `seq_rm(p0, -1)` removed nothing);
//   2. `active_plan` has an active skip gap `[n_swa_sink, keep_from)` matching `dft_swa_sink`;
//   3. The full sink prefix `[0, n_swa_sink)` is already populated (`dft_max_after >= n_swa_sink - 1`);
//   4. `p0 <= active_plan.keep_from`, so every missing position in `[dft_max_after + 1, p0)` lies
//      strictly inside the planned skipped gap `[n_swa_sink, keep_from)` and is never attended.
//
// Otherwise (true backward rollback into an evicted gap, aborted mid-prefill followed by a short
// or shorter-gap prompt, partial/corrupt sink, or `dflash_swa_skip` inactive), clear draft KV.
inline bool server_dflash_swa_should_clear_after_seq_rm(
        int32_t                        dft_swa_sink,
        llama_pos                      p0,
        llama_pos                      dft_max_before,
        llama_pos                      dft_max_after,
        const server_dflash_swa_plan & active_plan) {
    if (dft_swa_sink <= 0 || p0 <= 0) {
        return false;
    }
    if (dft_max_after < 0 || dft_max_after >= p0 - 1) {
        return false;
    }
    const bool intentional_forward_skip_gap =
        dft_max_before < p0 &&
        active_plan.has_skip_gap() &&
        active_plan.n_swa_sink == (llama_pos) dft_swa_sink &&
        dft_max_after >= active_plan.n_swa_sink - 1 &&
        p0 <= active_plan.keep_from;
    return !intentional_forward_skip_gap;
}

// Compute effective local-window minimum position for an SWA-sink KV cache.
// Because sink tokens [0, n_swa_sink) are never evicted, raw seq_pos_min() stays 0 even after
// middle tokens [n_swa_sink, pos_max - local_win + 1) have been evicted.
inline llama_pos server_swa_sink_eff_pos_min(
        llama_pos pos_min,
        llama_pos pos_max,
        int32_t   n_swa,
        int32_t   n_swa_sink) {
    if (n_swa > 0 && n_swa_sink > 0 && n_swa_sink < n_swa && pos_min >= 0 && pos_max >= (llama_pos) n_swa) {
        const llama_pos local_win = (llama_pos) (n_swa - n_swa_sink);
        return std::max<llama_pos>(pos_min, pos_max - local_win + 1);
    }
    return pos_min;
}

// True iff live KV state is missing local tokens needed to resume at `pos_next`, so a checkpoint
// restore or full prompt reset is required. For SWA-sink models, exact append-only continuation
// (`pos_next == pos_max + 1`) satisfies `eff_pos_min == pos_next - local_win` and returns false.
inline bool server_swa_sink_needs_ckpt_or_reset(
        llama_pos pos_min,
        llama_pos pos_max,
        llama_pos pos_next,
        int32_t   n_swa,
        int32_t   n_swa_sink) {
    if (n_swa > 0 && n_swa_sink > 0 && n_swa_sink < n_swa) {
        const llama_pos local_win   = (llama_pos) (n_swa - n_swa_sink);
        const llama_pos eff_pos_min = server_swa_sink_eff_pos_min(pos_min, pos_max, n_swa, n_swa_sink);
        return eff_pos_min > std::max<llama_pos>(0, pos_next - local_win);
    }
    const llama_pos pos_min_thold = std::max<llama_pos>(0, pos_next - (llama_pos) n_swa - 1);
    return pos_min >= pos_min_thold;
}

// True iff a saved context checkpoint `[cur_pos_min, cur_pos_max]` can be restored to resume at
// `pos_next` on an SWA-sink model without missing evicted middle tokens.
inline bool server_swa_sink_checkpoint_usable(
        llama_pos cur_pos_min,
        llama_pos cur_pos_max,
        llama_pos pos_next,
        int32_t   n_swa,
        int32_t   n_swa_sink) {
    if (cur_pos_max >= pos_next) {
        return false;
    }
    if (cur_pos_max < (llama_pos) n_swa) {
        return cur_pos_min == 0;
    }
    const llama_pos local_win       = (llama_pos) (n_swa - n_swa_sink);
    const llama_pos cur_eff_pos_min = server_swa_sink_eff_pos_min(cur_pos_min, cur_pos_max, n_swa, n_swa_sink);
    return cur_eff_pos_min <= std::max<llama_pos>(0, pos_next - local_win);
}

// Minimum effective SWA window (and per-slot context) to auto-enable Hadamard-rotated Q8_0
// draft KV cache on DFlash/DSpark drafts in server-context. Narrow SWA drafts (<= 4096) stay F16.
inline constexpr int32_t SERVER_DFLASH_WIDE_SWA_Q8_MIN_N_SWA = 8192;

// Pure policy predicate for automatic Hadamard-rotated Q8_0 draft KV on wide-SWA DFlash drafts.
// Returns true iff:
//   - Draft architecture is DFlash (`is_dflash_arch == true`)
//   - Neither -ctkd nor -ctvd was explicitly overridden and both are currently F16
//   - Target KV cache uses Q8_0 for both K and V
//   - Effective draft SWA span is >= 8192 (`dft_n_swa >= 8192 && dft_slot_ctx >= 8192`)
//   - Draft K/V head dimensions are Hadamard-compatible (positive multiples of 64)
inline bool server_dflash_should_auto_q8_draft_kv(
        bool      is_dflash_arch,
        int32_t   dft_n_swa,
        uint32_t  dft_slot_ctx,
        ggml_type target_type_k,
        ggml_type target_type_v,
        bool      draft_type_k_explicit,
        bool      draft_type_v_explicit,
        ggml_type current_draft_type_k,
        ggml_type current_draft_type_v,
        uint32_t  dft_n_embd_head_k,
        uint32_t  dft_n_embd_head_v) {
    if (!is_dflash_arch || draft_type_k_explicit || draft_type_v_explicit) {
        return false;
    }
    if (current_draft_type_k != GGML_TYPE_F16 || current_draft_type_v != GGML_TYPE_F16) {
        return false;
    }
    if (target_type_k != GGML_TYPE_Q8_0 || target_type_v != GGML_TYPE_Q8_0) {
        return false;
    }
    if (dft_n_swa < SERVER_DFLASH_WIDE_SWA_Q8_MIN_N_SWA ||
        dft_slot_ctx < static_cast<uint32_t>(SERVER_DFLASH_WIDE_SWA_Q8_MIN_N_SWA)) {
        return false;
    }
    if (dft_n_embd_head_k == 0 || dft_n_embd_head_v == 0 ||
        (dft_n_embd_head_k % 64u) != 0 || (dft_n_embd_head_v % 64u) != 0) {
        return false;
    }
    return true;
}
