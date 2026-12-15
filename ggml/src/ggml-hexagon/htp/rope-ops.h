#ifndef HTP_ROPE_OPS_H
#define HTP_ROPE_OPS_H

#include "hex-common.h"
#include "hex-fastdiv.h"
#include "htp-tensor.h"
#include "htp-vtcm.h"

#define HTP_ROPE_SPAD_BLOCK  8
#define HTP_ROPE_SPAD_NSLOTS 4
#define HTP_ROPE_SPAD_NROWS  (HTP_ROPE_SPAD_BLOCK * HTP_ROPE_SPAD_NSLOTS)

// Opt-in fused prologue/epilogue flags stored in htp_rope_kernel_params::fuse_flags
// (zero-initialized for unfused ROPE, zero wire ABI v7 changes).
#define HTP_ROPE_FUSE_RMS_NORM_MUL (1U << 0)  // prologue: x = rms_norm(x, rms_eps, rms_scale) * rms_weight
#define HTP_ROPE_FUSE_SET_ROWS     (1U << 1)  // epilogue: scatter rotated heads into 2D KV cache via row_idx
#define HTP_ROPE_FUSE_HAS_FF       (1U << 2)  // octx->src[2] is freq_factors when fuse_flags != 0

struct htp_rope_kernel_params {
    uint32_t n_hvx;
    uint32_t vtcm_size;

    struct fastdiv_values div_ne2_ne1;
    struct fastdiv_values div_ne1;

    uint32_t fuse_flags;      // bitmask of HTP_ROPE_FUSE_*
    uint8_t  rms_weight_slot; // octx->src[] index for RMS_NORM_MUL gamma weight
    uint8_t  row_idx_slot;    // octx->src[] index for SET_ROWS row indices
    uint8_t  reserved0;
    uint8_t  reserved1;
    float    rms_eps;
    float    rms_scale;
};

#if defined(__cplusplus)
static_assert(sizeof(struct htp_rope_kernel_params) <= 128, "htp_rope_kernel_params is too large for kernel_params blob");
#else
_Static_assert(sizeof(struct htp_rope_kernel_params) <= 128, "htp_rope_kernel_params is too large for kernel_params blob");
#endif

struct htp_rope_vtcm_layout {
    size_t total_bytes;
    size_t off_spad;
    size_t off_freq_factors;
    size_t off_rms_weight;
    size_t bytes_per_hvx;
    size_t theta_cache_size_aligned;
    size_t src0_row_size_aligned;
    size_t freq_factors_size_aligned;
    size_t rms_weight_size_aligned;
};

static inline void htp_rope_vtcm_layout_build_ex(
    struct htp_rope_vtcm_layout * L,
    uint32_t ne00,
    uint32_t n_hvx,
    uint32_t n_freq_factors,
    bool     has_rms_norm
) {
    const size_t src0_row_size             = (size_t) ne00 * sizeof(float);
    const size_t src0_row_size_aligned     = hex_round_up(src0_row_size, 128);
    const size_t theta_cache_size_aligned  = hex_round_up(src0_row_size, 256);
    const size_t freq_factors_size_aligned = hex_round_up((size_t) n_freq_factors * sizeof(float), 256);
    const size_t rms_weight_size_aligned   = has_rms_norm ? hex_round_up(src0_row_size, 256) : 0u;

    L->src0_row_size_aligned     = src0_row_size_aligned;
    L->theta_cache_size_aligned  = theta_cache_size_aligned;
    L->freq_factors_size_aligned = freq_factors_size_aligned;
    L->rms_weight_size_aligned   = rms_weight_size_aligned;
    L->bytes_per_hvx             = theta_cache_size_aligned + HTP_ROPE_SPAD_NROWS * src0_row_size_aligned;

    size_t off = 0;
    VTCM_LAYOUT_ALLOC(off, off_spad, L->bytes_per_hvx * n_hvx);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_freq_factors, freq_factors_size_aligned, n_freq_factors > 0);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_rms_weight,   rms_weight_size_aligned,   has_rms_norm);
    L->total_bytes = off;
}

static inline void htp_rope_vtcm_layout_build(
    struct htp_rope_vtcm_layout * L,
    uint32_t ne00,
    uint32_t n_hvx,
    uint32_t n_freq_factors
) {
    htp_rope_vtcm_layout_build_ex(L, ne00, n_hvx, n_freq_factors, false);
}

struct htp_rope_set_rows_vtcm_layout {
    size_t total_bytes;
    size_t off_spad;
    size_t off_freq_factors;
    size_t off_rms_weight;

    size_t bytes_per_hvx;
    size_t theta_cache_size_aligned;
    size_t src0_row_size_aligned;
    size_t src0_slot_bytes;
    size_t head_dst_bytes;
    size_t dst_row_bytes;
    size_t dst_slot_bytes;
    size_t freq_factors_size_aligned;
    size_t rms_weight_size_aligned;
};

static inline void htp_rope_set_rows_vtcm_layout_build(
    struct htp_rope_set_rows_vtcm_layout * L,
    uint32_t ne00,
    uint32_t ne01,
    int      dst_type,
    uint32_t n_hvx,
    uint32_t n_freq_factors,
    bool     has_rms_norm
) {
    const size_t src0_row_size             = (size_t) ne00 * sizeof(float);
    const size_t src0_row_size_aligned     = hex_round_up(src0_row_size, 128);
    const size_t theta_cache_size_aligned  = hex_round_up(src0_row_size, 256);
    const size_t src0_slot_bytes           = hex_round_up((size_t) ne01 * src0_row_size_aligned, 256);
    const size_t head_dst_bytes            = htp_tensor_get_row_size(dst_type, ne00);
    const size_t dst_row_bytes             = (size_t) ne01 * head_dst_bytes;
    const size_t dst_slot_bytes            = hex_round_up(dst_row_bytes, 256);
    const size_t freq_factors_size_aligned = hex_round_up((size_t) n_freq_factors * sizeof(float), 256);
    const size_t rms_weight_size_aligned   = has_rms_norm ? hex_round_up(src0_row_size, 256) : 0u;

    L->src0_row_size_aligned     = src0_row_size_aligned;
    L->theta_cache_size_aligned  = theta_cache_size_aligned;
    L->src0_slot_bytes           = src0_slot_bytes;
    L->head_dst_bytes            = head_dst_bytes;
    L->dst_row_bytes             = dst_row_bytes;
    L->dst_slot_bytes            = dst_slot_bytes;
    L->freq_factors_size_aligned = freq_factors_size_aligned;
    L->rms_weight_size_aligned   = rms_weight_size_aligned;
    L->bytes_per_hvx             = theta_cache_size_aligned + 2u * src0_slot_bytes + 2u * dst_slot_bytes;

    size_t off = 0;
    VTCM_LAYOUT_ALLOC(off, off_spad, L->bytes_per_hvx * n_hvx);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_freq_factors, freq_factors_size_aligned, n_freq_factors > 0);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_rms_weight,   rms_weight_size_aligned,   has_rms_norm);
    L->total_bytes = off;
}

static inline uint8_t * rope_spad_slot(uint8_t * base, uint32_t slot, size_t row_size_aligned) {
    return base + (slot * HTP_ROPE_SPAD_BLOCK) * row_size_aligned;
}

#endif // HTP_ROPE_OPS_H
