#pragma once

#include <cstdint>

namespace llama_dflash {

// Decides whether process_rows() may safely defer a target-feature injection chunk
// to fuse with the upcoming noise-block denoise graph.
// Critically requires seq_begun == true so short prompts or final prefill chunks
// (1..16 rows) before begin() are injected immediately and never dropped on begin().
inline bool can_defer_fused_inject(
        bool    fused_inject_denoise_cfg,
        bool    seq_begun,
        int32_t n_seq,
        bool    a4_armed,
        bool    media_features,
        int32_t n_chunk,
        int32_t offset,
        int32_t n_rows,
        int32_t pending_n_inj) {
    return fused_inject_denoise_cfg &&
           seq_begun &&
           n_seq == 1 &&
           !a4_armed &&
           !media_features &&
           n_chunk > 0 &&
           n_chunk <= 16 &&
           offset == 0 &&
           n_chunk == n_rows &&
           pending_n_inj == 0;
}

struct pre_norm_slice {
    int64_t n_rows = 0;
    int64_t offset = 0;
};

// Computes the destination row count and row offset in embd_pre_norm for
// decode_extract_pre_norm(). When fused injection prefix rows (fused_inj_n > 0)
// precede the noise block in ubatch, t_h_pre_norm contains ONLY the n_noise
// suffix rows, so we copy n_noise rows at offset (n_tokens_prev + fused_inj_n),
// preventing OOB read from t_h_pre_norm while keeping lattice[beg + pos] aligned.
inline pre_norm_slice compute_pre_norm_slice(
        bool    masked,
        int32_t ubatch_n_tokens,
        int32_t fused_inj_n,
        int64_t n_tokens_prev,
        int64_t n_outputs_prev,
        int64_t n_outputs) {
    if (masked) {
        return { n_outputs, n_outputs_prev };
    }
    if (fused_inj_n > 0 && fused_inj_n < ubatch_n_tokens) {
        return {
            (int64_t) ubatch_n_tokens - (int64_t) fused_inj_n,
            n_tokens_prev + (int64_t) fused_inj_n,
        };
    }
    return { (int64_t) ubatch_n_tokens, n_tokens_prev };
}

struct selector_layout {
    int32_t n_eff_tokens        = 0;
    int32_t tokens_per_block    = 0;
    int32_t sel_per_block       = 0;
    int32_t n_sel_tokens        = 0;
    int32_t anchor_token_offset = 0;
    bool    valid               = false;
};

// Computes effective selector dimensions & anchor token offset for both the
// host-chain selector (extract_dflash_sel) and device selector (build_dflash2_selector)
// when an injection prefix of fused_inj_n dummy rows precedes the noise block.
inline selector_layout compute_selector_layout(
        int32_t ubatch_n_tokens,
        int32_t fused_inj_n,
        int32_t n_blocks,
        int32_t pos_offset,
        int32_t block_size) {
    selector_layout out{};
    if (ubatch_n_tokens <= 0 || n_blocks <= 0) {
        return out;
    }
    const bool has_prefix = (fused_inj_n > 0 && fused_inj_n < ubatch_n_tokens);
    out.n_eff_tokens        = has_prefix ? (ubatch_n_tokens - fused_inj_n) : ubatch_n_tokens;
    out.anchor_token_offset = has_prefix ? fused_inj_n : 0;
    if ((out.n_eff_tokens % n_blocks) != 0) {
        return out;
    }
    out.tokens_per_block = out.n_eff_tokens / n_blocks;
    out.sel_per_block    = pos_offset > 0 ? (block_size - pos_offset) : out.tokens_per_block;
    out.n_sel_tokens     = out.sel_per_block * n_blocks;
    out.valid            = (out.sel_per_block > 0 && out.n_sel_tokens > 0);
    return out;
}

} // namespace llama_dflash
