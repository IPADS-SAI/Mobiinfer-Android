#ifndef HTP_REPACK_H
#define HTP_REPACK_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "ggml.h"
#include "htp/htp-tensor.h"
#include "htp/q3k-compact.h"

static inline bool htp_is_tiled_weight_type(enum ggml_type type) {
    return type == GGML_TYPE_Q1_0   || type == GGML_TYPE_Q2_0   ||
           type == GGML_TYPE_IQ2_NL || type == GGML_TYPE_IQ3_NL ||
           type == GGML_TYPE_IQ2_NL_G16 || type == GGML_TYPE_IQ3_NL_G16 || type == GGML_TYPE_IQ5_NL_G16 ||
           type == GGML_TYPE_Q4_0   || type == GGML_TYPE_Q4_1   ||
           type == GGML_TYPE_Q5_0   || type == GGML_TYPE_Q5_1   ||
           type == GGML_TYPE_MXFP4  || type == GGML_TYPE_IQ4_NL ||
           type == GGML_TYPE_IQ3_XXS ||
           type == GGML_TYPE_Q8_0   || type == GGML_TYPE_Q6_K   ||
           type == GGML_TYPE_Q2_K   || type == GGML_TYPE_Q3_K   ||
           type == GGML_TYPE_Q4_K   || type == GGML_TYPE_Q5_K   ||
           type == GGML_TYPE_F16    || type == GGML_TYPE_F32    ||
           type == GGML_TYPE_BF16;
}

static inline bool htp_is_tiled_weight_tensor(const struct ggml_tensor * t) {
    if (!t || strncmp(t->name, "cache_", 6) == 0 || strncmp(t->name, "rproj.", 6) == 0) {
        return false;
    }
    if (!htp_is_tiled_weight_type(t->type)) {
        return false;
    }
    if (!ggml_is_contiguous(t) || ggml_is_view(t)) {
        return false;
    }
    const int64_t tile_k = ggml_is_quantized(t->type) ? (int64_t) htp_tensor_get_tile_k((int) t->type) : 32;
    if (t->ne[0] < tile_k || (ggml_is_quantized(t->type) && (t->ne[0] % tile_k != 0)) || t->ne[3] != 1) {
        return false;
    }
    if (!ggml_is_quantized(t->type)) {
        return t->ne[1] > 1;
    }
    return true;
}

// Size of one tiled row in the DSP tiled layout. The Q3_K..Q6_K tiles store uncompressed scales/mins,
// so they are larger than the ggml blocks. For the other tiled types (Q2_K included) the tile has the same size.
static inline size_t htp_tiled_row_size(enum ggml_type type, int64_t ne0) {
    if (type == GGML_TYPE_F16 || type == GGML_TYPE_F32 || type == GGML_TYPE_BF16) {
        return (size_t) ne0 * sizeof(ggml_fp16_t);
    }
    if (type == GGML_TYPE_Q6_K) {
        return (size_t) (ne0 / 32) * (HTP_TENSOR_TILE_SIZE_Q6_K / 32);
    }
    if (type == GGML_TYPE_Q2_0) {
        return (size_t) (ne0 / 64) * 18;
    }
    if (type == GGML_TYPE_Q4_K) {
        return (size_t) (ne0 / 32) * (HTP_TENSOR_TILE_SIZE_Q4_K / 32);
    }
    if (type == GGML_TYPE_Q5_K) {
        return (size_t) (ne0 / 32) * (HTP_TENSOR_TILE_SIZE_Q5_K / 32);
    }
    if (type == GGML_TYPE_Q3_K) {
        return (size_t) (ne0 / 32) * (HTP_TENSOR_TILE_SIZE_Q3_K / 32);
    }
    return ggml_row_size(type, ne0);
}

// Pack one expert from contiguous GGUF Q3_K blocks into the compact layout.
void htp_repack_q3k_compact(void * dst, const void * raw, int64_t ne0, int64_t ne1);
void htp_unpack_q3k_compact(void * raw, const struct ggml_tensor * tensor, size_t offset, size_t size);

void htp_repack_tensor_tiled(struct ggml_tensor * t, const void * data, size_t size);
void htp_repack_tensor_tiled_st(struct ggml_tensor * t, const void * data, size_t size);
void htp_unpack_tensor_tiled(void * data, const struct ggml_tensor * t, size_t offset, size_t size);

#endif // HTP_REPACK_H
