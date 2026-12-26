#pragma once

#include "ggml-backend.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

static inline void llama_kv_copy_tensor_bytes(
              ggml_tensor * dst,
                   size_t   dst_off,
        const ggml_tensor * src,
                   size_t   src_off,
                   size_t   nbytes,
                   size_t   unit_bytes,
     std::vector<uint8_t> & staging) {
    if (nbytes == 0) {
        return;
    }
    if (dst->buffer && src->buffer &&
        ggml_backend_buffer_is_host(dst->buffer) &&
        ggml_backend_buffer_is_host(src->buffer)) {
        std::memmove((uint8_t *) dst->data + dst_off, (const uint8_t *) src->data + src_off, nbytes);
        return;
    }
    constexpr size_t k_max_chunk = 4u * 1024u * 1024u;
    const size_t align      = unit_bytes > 0 ? unit_bytes : 1u;
    const size_t chunk_step = std::max(align, (k_max_chunk / align) * align);
    size_t done = 0;
    while (done < nbytes) {
        const size_t chunk = std::min(nbytes - done, chunk_step);
        if (staging.size() < chunk) {
            staging.resize(chunk);
        }
        ggml_backend_tensor_get(src, staging.data(), src_off + done, chunk);
        ggml_backend_tensor_set(dst, staging.data(), dst_off + done, chunk);
        done += chunk;
    }
}
