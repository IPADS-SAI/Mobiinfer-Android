#ifndef SD_MODEL_DIFFUSION_MOSS_QKV_PROBE_HPP
#define SD_MODEL_DIFFUSION_MOSS_QKV_PROBE_HPP

#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

#include "ggml-backend.h"

namespace MOSSImage {
    inline bool can_sample_qkv_probe_rows(const ggml_tensor* weight) {
        const bool plain_rows = weight->type == GGML_TYPE_F16 || weight->type == GGML_TYPE_F32;
        return (weight->type == GGML_TYPE_Q4_K || plain_rows) && weight->ne[2] == 1 && weight->ne[3] == 1 &&
               ggml_is_contiguous(weight);
    }

    inline std::array<std::vector<float>, 3> read_qkv_probe_rows(
        const ggml_tensor* weight, const ggml_type_traits& traits, bool sample_only) {
        GGML_ASSERT(!sample_only || can_sample_qkv_probe_rows(weight));

        const int64_t in_dim = weight->ne[0];
        const int64_t n_rows = weight->ne[1];
        const std::array<int64_t, 3> indices = {0, 1, n_rows - 1};
        const bool host = ggml_backend_buffer_is_host(weight->buffer) && weight->data != nullptr;
        const bool read_host_rows = sample_only && host;
        const size_t row_bytes = sample_only ? ggml_row_size(weight->type, in_dim) : 0;
        // The tiled Q4_K and pre-tiled F16 layouts group rows into 32-row
        // column strips: rows 0/1 live in the first strip and the last row in
        // the trailing strip. When the row count is a whole number of strips,
        // only those two strips are unpacked instead of the whole matrix; other
        // shapes keep full readback.
        constexpr int64_t strip_rows = 32;
        const bool read_strips = sample_only && !host &&
                                 (weight->type == GGML_TYPE_Q4_K || weight->type == GGML_TYPE_F16) &&
                                 n_rows >= strip_rows && (n_rows % strip_rows) == 0;
        // F16 weights that cannot be pre-tiled (not 32-row aligned) and F32
        // weights keep plain contiguous rows, so the three probe rows can be
        // fetched directly even from a device buffer.
        const bool read_rows = sample_only && !host && !read_strips &&
                               (weight->type == GGML_TYPE_F16 || weight->type == GGML_TYPE_F32);
        const size_t strip_bytes = read_strips ? static_cast<size_t>(strip_rows) * row_bytes : 0;
        const bool two_strips = read_strips && n_rows > strip_rows;
        std::vector<uint8_t> raw(read_host_rows ? row_bytes
                                  : read_strips ? (two_strips ? 2 * strip_bytes : strip_bytes)
                                  : read_rows  ? indices.size() * row_bytes
                                               : ggml_nbytes(weight));

        if (read_strips) {
            ggml_backend_tensor_get(weight, raw.data(), 0, strip_bytes);
            if (two_strips) {
                const size_t last_strip_offset = static_cast<size_t>(n_rows - strip_rows) * row_bytes;
                ggml_backend_tensor_get(weight, raw.data() + strip_bytes, last_strip_offset, strip_bytes);
            }
        } else if (read_rows) {
            for (size_t i = 0; i < indices.size(); ++i) {
                ggml_backend_tensor_get(weight, raw.data() + i * row_bytes,
                                        static_cast<size_t>(indices[i]) * row_bytes, row_bytes);
            }
        } else if (!host) {
            // Repacked weights without a strip-aligned layout require a complete readback.
            ggml_backend_tensor_get(weight, raw.data(), 0, raw.size());
        } else if (!read_host_rows) {
            std::memcpy(raw.data(), weight->data, raw.size());
        }

        std::array<std::vector<float>, 3> rows;
        if (sample_only) {
            for (size_t i = 0; i < indices.size(); ++i) {
                const int64_t row = indices[i];
                const uint8_t* packed = raw.data();
                if (read_strips) {
                    if (row < strip_rows) {
                        packed += static_cast<size_t>(row) * row_bytes;
                    } else {
                        GGML_ASSERT(two_strips && row >= n_rows - strip_rows);
                        packed += strip_bytes + static_cast<size_t>(row - (n_rows - strip_rows)) * row_bytes;
                    }
                } else if (read_host_rows) {
                    const auto* data = static_cast<const uint8_t*>(weight->data);
                    std::memcpy(raw.data(), data + static_cast<size_t>(row) * row_bytes, row_bytes);
                } else if (read_rows) {
                    packed += i * row_bytes;
                } else {
                    packed += static_cast<size_t>(row) * row_bytes;
                }
                rows[i].resize(in_dim);
                traits.to_float(packed, rows[i].data(), in_dim);
            }
        } else {
            std::vector<float> dense(static_cast<size_t>(in_dim) * n_rows);
            traits.to_float(raw.data(), dense.data(), static_cast<int64_t>(dense.size()));
            for (size_t i = 0; i < indices.size(); ++i) {
                const auto begin = dense.begin() + indices[i] * in_dim;
                rows[i].assign(begin, begin + in_dim);
            }
        }
        return rows;
    }
}

#endif
