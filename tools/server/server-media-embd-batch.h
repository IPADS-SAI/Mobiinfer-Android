#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

enum class server_media_embd_batch_reject_reason {
    NONE = 0,
    DISABLED,
    BATCH_NOT_EMPTY,
    NO_MEDIA_CONTEXT,
    INVALID_EMBD_BUFFER,
    EMBD_INP_MISMATCH,
    NON_CAUSAL_ATTENTION,
    POS_CAPACITY_TOO_SMALL,
    ACTIVE_LORA,
    TOKEN_DRAFT_MODEL,
};

inline const char * server_media_embd_batch_reason_str(server_media_embd_batch_reject_reason reason) {
    switch (reason) {
        case server_media_embd_batch_reject_reason::NONE:                   return "ok";
        case server_media_embd_batch_reject_reason::DISABLED:               return "disabled";
        case server_media_embd_batch_reject_reason::BATCH_NOT_EMPTY:        return "batch_not_empty";
        case server_media_embd_batch_reject_reason::NO_MEDIA_CONTEXT:       return "no_media_context";
        case server_media_embd_batch_reject_reason::INVALID_EMBD_BUFFER:    return "invalid_embd_buffer";
        case server_media_embd_batch_reject_reason::EMBD_INP_MISMATCH:      return "n_embd_inp_mismatch";
        case server_media_embd_batch_reject_reason::NON_CAUSAL_ATTENTION:   return "non_causal_attention";
        case server_media_embd_batch_reject_reason::POS_CAPACITY_TOO_SMALL: return "pos_capacity_too_small";
        case server_media_embd_batch_reject_reason::ACTIVE_LORA:            return "active_lora";
        case server_media_embd_batch_reject_reason::TOKEN_DRAFT_MODEL:      return "token_draft_model";
    }
    return "unknown";
}

struct server_media_embd_batch_eligibility {
    bool    enabled            = false;
    int32_t batch_n_tokens     = 0;
    bool    has_mtmd_tokens    = false;
    bool    has_mctx           = false;
    bool    has_batch_embd     = false;
    int32_t n_embd             = 0;
    int32_t n_embd_inp         = 0;
    bool    use_mrope          = false;
    bool    use_non_causal     = false;
    int32_t batch_pos_cap_mult = 1;
    bool    has_active_lora    = false;
    bool    has_token_draft    = false;
};

// Upfront eligibility guard for fused media+text embedding prefill batches.
// Any model whose input embedding width differs from n_embd (e.g. Qwen3-VL DeepStack),
// whose media chunks require non-causal attention (e.g. Gemma 3 / Gemma 4V), or whose
// batch.pos buffer lacks 4x capacity for M-RoPE must bypass this path before touching
// vision encode or slot prompt state.
inline server_media_embd_batch_reject_reason server_media_embd_batch_check(
        const server_media_embd_batch_eligibility & e) {
    if (!e.enabled) {
        return server_media_embd_batch_reject_reason::DISABLED;
    }
    if (e.batch_n_tokens != 0) {
        return server_media_embd_batch_reject_reason::BATCH_NOT_EMPTY;
    }
    if (!e.has_mtmd_tokens || !e.has_mctx) {
        return server_media_embd_batch_reject_reason::NO_MEDIA_CONTEXT;
    }
    if (e.n_embd <= 0 || !e.has_batch_embd) {
        return server_media_embd_batch_reject_reason::INVALID_EMBD_BUFFER;
    }
    if (e.n_embd_inp != e.n_embd) {
        return server_media_embd_batch_reject_reason::EMBD_INP_MISMATCH;
    }
    if (e.use_non_causal) {
        return server_media_embd_batch_reject_reason::NON_CAUSAL_ATTENTION;
    }
    const int32_t required_pos_mult = e.use_mrope ? 4 : 1;
    if (e.batch_pos_cap_mult < required_pos_mult) {
        return server_media_embd_batch_reject_reason::POS_CAPACITY_TOO_SMALL;
    }
    if (e.has_active_lora) {
        return server_media_embd_batch_reject_reason::ACTIVE_LORA;
    }
    if (e.has_token_draft) {
        return server_media_embd_batch_reject_reason::TOKEN_DRAFT_MODEL;
    }
    return server_media_embd_batch_reject_reason::NONE;
}

// Write 1D or section-major 4D M-RoPE positions into batch.pos without writing past
// n_added * n_pos elements.
inline bool server_media_embd_batch_write_positions(
        int32_t *       dst_pos,
        size_t          dst_cap_elems,
        const int32_t * pos_t,
        const int32_t * pos_y,
        const int32_t * pos_x,
        const int32_t * pos_z,
        size_t          n_added,
        int32_t         n_pos) {
    if (dst_pos == nullptr || pos_t == nullptr || n_added == 0) {
        return false;
    }
    if (n_pos != 1 && n_pos != 4) {
        return false;
    }
    if (n_pos == 4 && (pos_y == nullptr || pos_x == nullptr || pos_z == nullptr)) {
        return false;
    }
    if (n_added > dst_cap_elems / (size_t) n_pos) {
        return false;
    }
    for (size_t i = 0; i < n_added; ++i) {
        dst_pos[i] = pos_t[i];
    }
    if (n_pos == 4) {
        for (size_t i = 0; i < n_added; ++i) {
            dst_pos[i + n_added]     = pos_y[i];
            dst_pos[i + 2 * n_added] = pos_x[i];
            dst_pos[i + 3 * n_added] = pos_z[i];
        }
    }
    return true;
}

struct server_media_embd_batch_segment {
    bool         is_image  = false;
    size_t       start_idx = 0;
    size_t       n_tokens  = 0;
    const void * chunk_ptr = nullptr;
};

// Execute a planned media+text batch atomically: encode/embed all segments first and
// invoke commit() ONLY if every segment succeeds and at least one image segment is present.
// On any failure, commit() is never called and 0 is returned so caller state stays untouched.
template <typename EncodeImageFn, typename EmbedTextFn, typename CommitFn>
inline size_t server_media_embd_batch_execute_atomic(
        const std::vector<server_media_embd_batch_segment> & plan,
        EncodeImageFn && encode_image,
        EmbedTextFn   && embed_text,
        CommitFn      && commit) {
    bool has_image = false;
    size_t total_tokens = 0;
    for (const auto & seg : plan) {
        if (seg.n_tokens == 0) {
            return 0;
        }
        if (seg.is_image) {
            has_image = true;
        }
        total_tokens += seg.n_tokens;
    }
    if (!has_image || total_tokens == 0) {
        return 0;
    }
    for (const auto & seg : plan) {
        const bool ok = seg.is_image ? encode_image(seg) : embed_text(seg);
        if (!ok) {
            return 0;
        }
    }
    if (!commit()) {
        return 0;
    }
    return total_tokens;
}

// Once a batch is populated in embedding mode (batch_is_embd == true), the
// prompt-batching loop in update_slots() MUST break immediately instead of
// continuing to subsequent slots (which would bypass prefill_media_embd_batch()
// because batch_n_tokens > 0 and append token-mode entries into an embd batch,
// overwriting M-RoPE positions and leaving batch.embd uninitialized).
inline bool server_media_embd_batch_should_stop_batching(
        int32_t batch_n_tokens,
        int32_t n_batch,
        bool    batch_is_embd) {
    return batch_n_tokens >= n_batch || batch_is_embd;
}
