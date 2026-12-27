#pragma once

#include <cstddef>
#include <limits>
#include <string>

// Sequentially encode a batch of variable-sized vision slices into a contiguous
// pre-allocated float buffer with strict cumulative offset tracking, overflow
// checks, buffer bounds validation, and fail-fast error propagation.
template <typename GetTokensFn, typename EncodeFn>
inline bool mtmd_encode_slices_sequential(
        size_t n_entries,
        int n_mmproj_embd,
        float * out_buf,
        size_t out_buf_floats,
        GetTokensFn && get_n_tokens,
        EncodeFn && encode_one,
        std::string * err_out = nullptr) {
    auto fail = [&](std::string msg) -> bool {
        if (err_out) {
            *err_out = std::move(msg);
        }
        return false;
    };

    if (n_entries == 0u) {
        return fail("empty vision slice batch");
    }
    if (n_mmproj_embd <= 0) {
        return fail("invalid mmproj embedding dimension");
    }
    if (out_buf == nullptr) {
        return fail("null output embedding buffer");
    }

    const size_t embd = static_cast<size_t>(n_mmproj_embd);
    size_t offset = 0u;

    for (size_t i = 0u; i < n_entries; ++i) {
        const int n_tokens_i = get_n_tokens(i);
        if (n_tokens_i <= 0) {
            return fail("non-positive output token count for slice " + std::to_string(i));
        }

        const size_t tok = static_cast<size_t>(n_tokens_i);
        if (tok > std::numeric_limits<size_t>::max() / embd) {
            return fail("embedding size overflow for slice " + std::to_string(i));
        }
        const size_t slice_floats = tok * embd;
        if (slice_floats > out_buf_floats - offset) {
            return fail("slice " + std::to_string(i) + " exceeds allocated embedding buffer (offset=" +
                        std::to_string(offset) + ", slice_floats=" + std::to_string(slice_floats) +
                        ", capacity=" + std::to_string(out_buf_floats) + ")");
        }

        if (!encode_one(i, out_buf + offset)) {
            return fail("clip_image_encode failed for slice " + std::to_string(i));
        }

        offset += slice_floats;
    }

    if (err_out) {
        err_out->clear();
    }
    return true;
}
