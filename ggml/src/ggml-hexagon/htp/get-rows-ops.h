#ifndef HTP_GET_ROWS_OPS_H
#define HTP_GET_ROWS_OPS_H

#include <stdbool.h>
#include <string.h>

#include "hex-fastdiv.h"
#include "htp-tensor.h"
#include "htp-vtcm.h"

enum htp_get_rows_kernel_type {
    HTP_GET_ROWS_KERNEL_SAMETYPE = 0,
    HTP_GET_ROWS_KERNEL_TILED,
    HTP_GET_ROWS_KERNEL_FLAT,
    HTP_GET_ROWS_KERNEL_MEAN_POOL,
    HTP_GET_ROWS_KERNEL_EXPAND_ADD,
    HTP_GET_ROWS_KERNEL_TRANSPOSE,
    HTP_GET_ROWS_KERNEL_HEAD_SPLIT_F16,
    HTP_GET_ROWS_KERNEL_HEAD_SPLIT_Q8_0,
    HTP_GET_ROWS_KERNEL_HEAD_SPLIT_Q4_0,
    HTP_GET_ROWS_KERNEL_HEAD_SPLIT_TQ4_0,
    HTP_GET_ROWS_KERNEL_HEAD_SPLIT_TQ3_0,
};

#define HTP_QSA_POOL_MAX_R          16u
#define HTP_QSA_POOL_IDX_CHUNK      64u
#define HTP_QSA_EXPAND_CHUNK        1024u
#define HTP_QSA_EXPAND_CHUNK_SMALL  256u
#define HTP_QSA_EXPAND_CHUNK_MED    512u
#define HTP_QSA_EXPAND_TBATCH_MAX   8u
#define HTP_QSA_EXPAND_CBLK_TILE    32768u
#define HTP_QSA_EXPAND_GATH_VECS    4u

struct htp_get_rows_kernel_params {
    uint8_t  kernel_type;
    uint8_t  flags;             // kernel-specific flags below
    uint32_t n_hvx;
    uint32_t total_tasks;
    uint32_t vtcm_size;

    // Fastdiv helpers
    struct fastdiv_values div_ne10;
    struct fastdiv_values div_ne10_ne11;
    struct fastdiv_values div_ne02;
    struct fastdiv_values div_ne03;

    // QSA fused variants (MEAN_POOL: pool_ratio=r, pool_scale=1/r; EXPAND_ADD: pool_ratio=chunk_elems)
    uint32_t pool_ratio;
    float    pool_scale;
};

#define HTP_GET_ROWS_FLAG_SAMETYPE_DDR_SRC1  (1u << 0)
#define HTP_GET_ROWS_FLAG_EXPAND_PAR_ROWS    (1u << 0)
#define HTP_GET_ROWS_FLAG_TRANSPOSE_TILED    (1u << 0)
#define HTP_GET_ROWS_FLAG_HEAD_SPLIT_CONCAT  (1u << 0)
#define HTP_GET_ROWS_TRANSPOSE_MAX_MTILE     128u
#define HTP_GET_ROWS_TRANSPOSE_DCHUNK        256u
#define HTP_GET_ROWS_HEAD_SPLIT_MAX_CHUNK    64u
#define HTP_GET_ROWS_HEAD_SPLIT_MAX_HEADS    32u

struct htp_get_rows_vtcm_layout {
    size_t total_bytes;
    size_t off_src1;
    size_t src1_bytes;
    size_t off_src0;
    size_t off_dst;

    size_t src0_bytes_per_hvx;
    size_t dst_bytes_per_hvx;

    size_t src0_spad_half_size;
    size_t dst_spad_half_size;
};

static inline void htp_get_rows_vtcm_layout_build(
    struct htp_get_rows_vtcm_layout * L,
    int kernel_type,
    int type,
    uint32_t ne00,
    uint32_t total_tasks,
    int idx_type,
    uint32_t n_hvx) {

    memset(L, 0, sizeof(*L));

    const size_t elem_size = (idx_type == HTP_TYPE_I64) ? sizeof(int64_t) : sizeof(int32_t);
    const size_t src1_raw_bytes = total_tasks * elem_size;
    const size_t src1_bytes = ((src1_raw_bytes + 127) & ~127) + 128;

    const size_t src1_alloc_bytes = (src1_bytes + 255) & ~255;

    if (kernel_type != HTP_GET_ROWS_KERNEL_SAMETYPE) {
        size_t src0_row_size = 0;
        size_t dst_row_elems = ne00;
        if (kernel_type == HTP_GET_ROWS_KERNEL_TILED) {
            const size_t tile_stride = htp_tensor_get_tile_padded_size(type);
            const uint32_t tile_k    = htp_tensor_get_tile_k(type);
            const uint32_t n_k_tiles = (ne00 + tile_k - 1) / tile_k;
            src0_row_size = n_k_tiles > 0 ? (n_k_tiles * tile_stride) : tile_stride;
            dst_row_elems = (size_t) n_k_tiles * tile_k;
        } else {
            src0_row_size = htp_tensor_get_row_size(type, ne00);
            if (src0_row_size == 0u) {
                return;
            }
        }

        L->src0_spad_half_size   = (src0_row_size + 255) & ~255;
        L->dst_spad_half_size    = (dst_row_elems * sizeof(float) + 255) & ~255;
        L->src0_bytes_per_hvx    = 2 * L->src0_spad_half_size;
        L->dst_bytes_per_hvx     = 2 * L->dst_spad_half_size;
    }

    L->src1_bytes = src1_bytes;

    size_t off = 0;
    VTCM_LAYOUT_ALLOC(off, off_src1, src1_alloc_bytes);
    VTCM_LAYOUT_ALLOC(off, off_src0, L->src0_bytes_per_hvx * n_hvx);
    VTCM_LAYOUT_ALLOC(off, off_dst,  L->dst_bytes_per_hvx  * n_hvx);
    L->total_bytes = off;
}

struct htp_get_rows_mean_pool_vtcm_layout {
    size_t total_bytes;
    size_t off_idx;
    size_t off_src0;
    size_t off_tmp;
    size_t off_dst;

    size_t idx_bytes_per_hvx;
    size_t src0_row_padded;
    size_t dst_row_padded;
    size_t src0_bytes_per_hvx;
    size_t tmp_bytes_per_hvx;
    size_t dst_bytes_per_hvx;
};

static inline void htp_get_rows_mean_pool_vtcm_layout_build(
    struct htp_get_rows_mean_pool_vtcm_layout * L,
    int src0_type,
    uint32_t ne00,
    uint32_t pool_ratio,
    int idx_type,
    uint32_t n_hvx) {
    memset(L, 0, sizeof(*L));

    const size_t idx_elem     = (idx_type == HTP_TYPE_I64) ? sizeof(int64_t) : sizeof(int32_t);
    const size_t src0_row     = htp_tensor_get_row_size(src0_type, ne00);
    if (src0_row == 0u) {
        return;
    }
    const size_t dst_row      = (size_t) ne00 * sizeof(float);
    const bool   need_dequant = (src0_type != HTP_TYPE_F32);

    L->idx_bytes_per_hvx  = ((size_t) HTP_QSA_POOL_IDX_CHUNK * pool_ratio * idx_elem + 255u) & ~255u;
    L->src0_row_padded    = (src0_row + 255u) & ~255u;
    L->dst_row_padded     = (dst_row  + 255u) & ~255u;
    L->src0_bytes_per_hvx = 2u * L->src0_row_padded;
    L->tmp_bytes_per_hvx  = need_dequant ? L->dst_row_padded : 0u;
    L->dst_bytes_per_hvx  = 2u * L->dst_row_padded;

    size_t off = 0;
    VTCM_LAYOUT_ALLOC(off, off_idx,  L->idx_bytes_per_hvx  * n_hvx);
    VTCM_LAYOUT_ALLOC(off, off_src0, L->src0_bytes_per_hvx * n_hvx);
    VTCM_LAYOUT_ALLOC(off, off_tmp,  L->tmp_bytes_per_hvx  * n_hvx);
    VTCM_LAYOUT_ALLOC(off, off_dst,  L->dst_bytes_per_hvx  * n_hvx);
    L->total_bytes = off;
}

struct htp_get_rows_expand_add_vtcm_layout {
    size_t total_bytes;
    size_t off_score;
    size_t off_cblk;
    size_t off_idx;
    size_t off_mask;
    size_t off_gath;
    size_t off_dst;

    size_t score_row_padded;
    size_t cblk_tile_bytes;
    size_t idx_slot_bytes;
    size_t mask_slot_bytes;
    size_t gath_bytes_per_hvx;
    size_t dst_slot_bytes;
    size_t idx_bytes_per_hvx;
    size_t mask_bytes_per_hvx;
    size_t dst_bytes_per_hvx;
    uint32_t chunk_elems;
    uint32_t cblk_tile_elems;
    uint32_t score_batch;
    uint32_t parallel_rows;
};

static inline void htp_get_rows_expand_add_vtcm_layout_build(
    struct htp_get_rows_expand_add_vtcm_layout * L,
    uint32_t n_blk,
    uint32_t n_tps,
    uint32_t n_kv,
    int mask_type,
    uint32_t chunk_elems,
    uint32_t parallel_rows,
    uint32_t n_hvx) {
    memset(L, 0, sizeof(*L));

    const size_t mask_elem = (mask_type == HTP_TYPE_F16) ? sizeof(uint16_t) : sizeof(float);
    L->chunk_elems        = chunk_elems;
    L->parallel_rows      = parallel_rows;
    L->score_row_padded   = ((size_t) n_blk * sizeof(float) + 255u) & ~255u;
    L->mask_slot_bytes    = ((size_t) chunk_elems * mask_elem       + 255u) & ~255u;
    L->gath_bytes_per_hvx = (size_t) HTP_QSA_EXPAND_GATH_VECS * 128u;
    L->dst_slot_bytes     = ((size_t) chunk_elems * sizeof(float)   + 255u) & ~255u;
    L->mask_bytes_per_hvx = 2u * L->mask_slot_bytes;
    L->dst_bytes_per_hvx  = 2u * L->dst_slot_bytes;

    size_t score_slots = 1u;
    if (parallel_rows) {
        const uint32_t n_kv_pad64 = (n_kv + 63u) & ~63u;
        const uint32_t tile_el    = n_kv_pad64 < HTP_QSA_EXPAND_CBLK_TILE ? n_kv_pad64 : HTP_QSA_EXPAND_CBLK_TILE;
        L->cblk_tile_elems    = tile_el ? tile_el : 64u;
        L->cblk_tile_bytes    = ((size_t) L->cblk_tile_elems * sizeof(int32_t) + 255u) & ~255u;
        L->score_batch        = 1u;
        score_slots           = (size_t) n_hvx;
    } else {
        uint32_t sb = n_tps < HTP_QSA_EXPAND_TBATCH_MAX ? n_tps : HTP_QSA_EXPAND_TBATCH_MAX;
        if (sb == 0u) {
            sb = 1u;
        }
        while (sb > 1u && (size_t) sb * L->score_row_padded > 512u * 1024u) {
            sb--;
        }
        L->score_batch        = sb;
        score_slots           = (size_t) sb;
        L->idx_slot_bytes     = ((size_t) chunk_elems * sizeof(int32_t) + 255u) & ~255u;
        L->idx_bytes_per_hvx  = 2u * L->idx_slot_bytes;
    }

    size_t off = 0;
    VTCM_LAYOUT_ALLOC(off, off_score, score_slots * L->score_row_padded);
    VTCM_LAYOUT_ALLOC(off, off_cblk,  L->cblk_tile_bytes);
    VTCM_LAYOUT_ALLOC(off, off_idx,   L->idx_bytes_per_hvx  * n_hvx);
    VTCM_LAYOUT_ALLOC(off, off_mask,  L->mask_bytes_per_hvx * n_hvx);
    VTCM_LAYOUT_ALLOC(off, off_gath,  L->gath_bytes_per_hvx * n_hvx);
    VTCM_LAYOUT_ALLOC(off, off_dst,   L->dst_bytes_per_hvx  * n_hvx);
    L->total_bytes = off;
}

struct htp_get_rows_transpose_vtcm_layout {
    size_t   total_bytes;
    size_t   off_src1;
    size_t   off_src0;
    size_t   off_tmp;
    size_t   off_out;

    size_t   src1_bytes;
    size_t   src0_slot_bytes;
    size_t   src0_bytes_per_hvx;
    size_t   tmp_row_stride;
    size_t   tmp_bytes_per_hvx;
    size_t   out_slot_bytes;
    size_t   out_bytes_per_hvx;
    uint32_t m_tile;
    uint32_t d_chunk;
};

static inline void htp_get_rows_transpose_vtcm_layout_build(
    struct htp_get_rows_transpose_vtcm_layout * L,
    int src0_type,
    bool tiled,
    uint32_t D,
    uint32_t total_tasks,
    int idx_type,
    uint32_t m_tile,
    uint32_t n_hvx) {
    memset(L, 0, sizeof(*L));

    const size_t   elem_size      = (idx_type == HTP_TYPE_I64) ? sizeof(int64_t) : sizeof(int32_t);
    const size_t   src1_raw_bytes = (size_t) total_tasks * elem_size;
    const size_t   src1_bytes     = ((src1_raw_bytes + 127u) & ~127u) + 128u;
    const size_t   src1_alloc     = (src1_bytes + 255u) & ~255u;

    size_t src0_row_bytes = 0;
    size_t tmp_row_elems  = D;
    if (tiled) {
        const size_t   tile_stride = htp_tensor_get_tile_padded_size(src0_type);
        const uint32_t tile_k      = htp_tensor_get_tile_k(src0_type);
        const uint32_t n_k_tiles   = (D + tile_k - 1u) / tile_k;
        src0_row_bytes = n_k_tiles > 0u ? ((size_t) n_k_tiles * tile_stride) : tile_stride;
        tmp_row_elems  = (size_t) n_k_tiles * tile_k;
    } else {
        src0_row_bytes = htp_tensor_get_row_size(src0_type, D);
        if (src0_row_bytes == 0u) {
            return;
        }
    }

    const uint32_t d_chunk = D < HTP_GET_ROWS_TRANSPOSE_DCHUNK ? D : HTP_GET_ROWS_TRANSPOSE_DCHUNK;

    L->m_tile             = m_tile;
    L->d_chunk            = d_chunk;
    L->src1_bytes         = src1_bytes;
    L->src0_slot_bytes    = (src0_row_bytes + 255u) & ~255u;
    L->src0_bytes_per_hvx = 2u * L->src0_slot_bytes;
    L->tmp_row_stride     = (tmp_row_elems * sizeof(float) + 127u) & ~127u;
    L->tmp_bytes_per_hvx  = (size_t) m_tile * L->tmp_row_stride;
    L->out_slot_bytes     = ((size_t) d_chunk * m_tile * sizeof(float) + 255u) & ~255u;
    L->out_bytes_per_hvx  = 2u * L->out_slot_bytes;

    size_t off = 0;
    VTCM_LAYOUT_ALLOC(off, off_src1, src1_alloc);
    VTCM_LAYOUT_ALLOC(off, off_src0, L->src0_bytes_per_hvx * n_hvx);
    VTCM_LAYOUT_ALLOC(off, off_tmp,  L->tmp_bytes_per_hvx  * n_hvx);
    VTCM_LAYOUT_ALLOC(off, off_out,  L->out_bytes_per_hvx  * n_hvx);
    L->total_bytes = off;
}

struct htp_get_rows_head_split_vtcm_layout {
    size_t   total_bytes;
    size_t   off_src1;
    size_t   off_src0;
    size_t   off_out;
    size_t   off_tmp;

    size_t   src1_bytes;
    size_t   src0_row_padded;
    size_t   src0_slot_bytes;
    size_t   src0_bytes_per_hvx;
    size_t   out_head_stride;
    size_t   out_slot_bytes;
    size_t   out_bytes_per_hvx;
    size_t   tmp_bytes_per_hvx;
    uint32_t m_chunk;
};

static inline void htp_get_rows_head_split_vtcm_layout_build_ex(
    struct htp_get_rows_head_split_vtcm_layout * L,
    int src0_type,
    int dst_type,
    uint32_t D,
    uint32_t H,
    uint32_t total_tasks,
    int idx_type,
    uint32_t m_chunk,
    uint32_t n_hvx) {
    memset(L, 0, sizeof(*L));

    const size_t elem_size      = (idx_type == HTP_TYPE_I64) ? sizeof(int64_t) : sizeof(int32_t);
    const size_t src1_raw_bytes = (size_t) total_tasks * elem_size;
    const size_t src1_bytes     = ((src1_raw_bytes + 127u) & ~127u) + 128u;
    const size_t src1_alloc     = (src1_bytes + 255u) & ~255u;

    const size_t src0_row_bytes = htp_tensor_get_row_size(src0_type, D * H);
    const size_t head_bytes     = htp_tensor_get_row_size(dst_type, D);
    if (src0_row_bytes == 0u || head_bytes == 0u) {
        return;
    }
    const bool   need_dequant   = ((src0_type == HTP_TYPE_Q8_0 || src0_type == HTP_TYPE_Q4_0 ||
                                    src0_type == HTP_TYPE_TQ4_0 || src0_type == HTP_TYPE_TQ3_0) && dst_type != src0_type);
    const bool   raw_quant_out  = (dst_type == HTP_TYPE_Q8_0 || dst_type == HTP_TYPE_Q4_0 ||
                                   dst_type == HTP_TYPE_TQ4_0 || dst_type == HTP_TYPE_TQ3_0);
    const bool   unaligned_head = (head_bytes & 127u) != 0u;

    L->m_chunk            = m_chunk;
    L->src1_bytes         = src1_bytes;
    // Keep packed Q8_0/Q4_0 rows contiguous in VTCM so sorted runs coalesce into 1D burst DMAs;
    // +128B tail pad guarantees unaligned HVX tail loads stay strictly within the VTCM slot.
    L->src0_row_padded    = raw_quant_out ? src0_row_bytes : ((src0_row_bytes + 127u) & ~127u);
    L->src0_slot_bytes    = (((size_t) m_chunk * L->src0_row_padded + 255u) & ~255u)
                          + ((need_dequant || raw_quant_out) ? 128u : 0u);
    L->src0_bytes_per_hvx = 2u * L->src0_slot_bytes;
    L->out_head_stride    = (((size_t) m_chunk * head_bytes + 127u) & ~127u)
                          + (unaligned_head ? 128u : 0u);
    L->out_slot_bytes     = ((size_t) H * L->out_head_stride + 255u) & ~255u;
    L->out_bytes_per_hvx  = 2u * L->out_slot_bytes;
    L->tmp_bytes_per_hvx  = need_dequant
                            ? (((size_t) D * H * sizeof(float) + 255u) & ~255u)
                            : 0u;

    size_t off = 0;
    VTCM_LAYOUT_ALLOC(off, off_src1, src1_alloc);
    VTCM_LAYOUT_ALLOC(off, off_src0, L->src0_bytes_per_hvx * n_hvx);
    VTCM_LAYOUT_ALLOC(off, off_out,  L->out_bytes_per_hvx  * n_hvx);
    VTCM_LAYOUT_ALLOC(off, off_tmp,  L->tmp_bytes_per_hvx  * n_hvx);
    L->total_bytes = off;
}

static inline void htp_get_rows_head_split_vtcm_layout_build(
    struct htp_get_rows_head_split_vtcm_layout * L,
    int src0_type,
    uint32_t D,
    uint32_t H,
    uint32_t total_tasks,
    int idx_type,
    uint32_t m_chunk,
    uint32_t n_hvx) {
    htp_get_rows_head_split_vtcm_layout_build_ex(L, src0_type, HTP_TYPE_F16, D, H, total_tasks, idx_type, m_chunk, n_hvx);
}

#if defined(__cplusplus)
static_assert(sizeof(struct htp_get_rows_kernel_params) <= 128, "htp_get_rows_kernel_params is too large for kernel_params blob");
#else
_Static_assert(sizeof(struct htp_get_rows_kernel_params) <= 128, "htp_get_rows_kernel_params is too large for kernel_params blob");
#endif

#endif // HTP_GET_ROWS_OPS_H
