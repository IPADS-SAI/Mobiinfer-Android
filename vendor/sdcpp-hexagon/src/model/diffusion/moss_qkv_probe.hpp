#ifndef SD_MODEL_DIFFUSION_MOSS_QKV_PROBE_HPP
#define SD_MODEL_DIFFUSION_MOSS_QKV_PROBE_HPP

#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

#include "ggml-backend.h"

namespace MOSSImage {
    inline bool can_sample_qkv_probe_rows(const ggml_tensor* weight) {
        return weight->type == GGML_TYPE_Q4_K && weight->ne[2] == 1 && weight->ne[3] == 1 &&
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
        std::vector<uint8_t> raw(read_host_rows ? row_bytes : ggml_nbytes(weight));

        if (!host) {
            // Repacked Hexagon Q4_K weights require a complete readback.
            ggml_backend_tensor_get(weight, raw.data(), 0, raw.size());
        } else if (!read_host_rows) {
            std::memcpy(raw.data(), weight->data, raw.size());
        }

        std::array<std::vector<float>, 3> rows;
        if (sample_only) {
            for (size_t i = 0; i < indices.size(); ++i) {
                const size_t offset = static_cast<size_t>(indices[i]) * row_bytes;
                const uint8_t* packed = raw.data();
                if (read_host_rows) {
                    const auto* data = static_cast<const uint8_t*>(weight->data);
                    std::memcpy(raw.data(), data + offset, row_bytes);
                } else {
                    packed += offset;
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
