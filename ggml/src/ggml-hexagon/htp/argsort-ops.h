#ifndef HTP_ARGSORT_OPS_H
#define HTP_ARGSORT_OPS_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <string.h>

#include "hex-fastdiv.h"
#include "htp-vtcm.h"

// Op variants on HTP_OP_TOP_K selected via op_params[15] (0 = plain TOP_K/ARGSORT).
// Zero wire-ABI changes: reuses HTP_OP_TOP_K, htp_op_desc::dst[0..1], and htp_sort_kernel_params.
#define HTP_SORT_VARIANT_NONE          0
// Fused MoE Router 4->1 (+ optional SIGMOID / BIAS / SCALE):
//   [SIGMOID/SOFTMAX](logits [E, M]) [+ ADD(bias [E])] -> TOP_K/ARGSORT(scores, k) -> GET_ROWS(probs, idx) -> ROWNORM(cmin, cmax) [* w_scale]
//   src[0]  = logits or probs [E, M] F32
//   src[1]  = optional exp_probs_b [E] F32 (when HTP_ROUTER_FLAG_BIAS is set)
//   dsts[0] = topk_idx [k, M] I32 (contiguous or 2D strided nb[1] >= k*4)
//   dsts[1] = weights  [k, M] (or [1, k, M]) F32
//   params[0] = cmin (f32 bits), params[1] = cmax (f32 bits), params[2] = w_scale (f32 bits)
//   params[3] = HTP_ROUTER_FLAG_* bitmask
#define HTP_SORT_VARIANT_MOE_ROUTER    1
// Fused Lookahead Multi-Source TOP_K + CONCAT(dim=0) (+ CONT):
//   src[0..n_srcs-1] = logits_s [E, M] F32
//   dsts[0]          = concat_idx [n_srcs * k, M] I32
//   params[0] = n_srcs (2..HTP_TOP_K_MULTI_MAX_SRCS), params[1] = k_per_src (1..32)
#define HTP_SORT_VARIANT_MULTI_CONCAT  2
// Fused TOP_K + GET_ROWS(src0_reshaped, topk_idx):
//   src[0]  = logits [V, M] F32
//   dsts[0] = topk_idx [k, M] I32
//   dsts[1] = topk_vals [1, k, M] (or [k, M]) F32
#define HTP_SORT_VARIANT_TOP_K_VALUES  3

#define HTP_ROUTER_FLAG_NORM           (1u << 0)
#define HTP_ROUTER_FLAG_SCALE          (1u << 1)
#define HTP_ROUTER_FLAG_SIGMOID        (1u << 2)
#define HTP_ROUTER_FLAG_BIAS           (1u << 3)
#define HTP_ROUTER_FLAG_NO_SOFTMAX     (1u << 4)

#define HTP_ROUTER_MAX_E               512u
#define HTP_ROUTER_MAX_K               32u
#define HTP_ROUTER_CHUNK_MAX_ROWS      128u

#define HTP_TOP_K_MULTI_MAX_SRCS       8u
#define HTP_TOP_K_MULTI_MAX_ROW_SRCS   128u // caps chunk_rows * n_srcs <= 128 (~256 KiB VTCM max)

struct htp_router_vtcm_layout {
    size_t   total_bytes;
    size_t   off_vals;
    size_t   off_idxs;
    size_t   off_weights;
    size_t   off_keys;
    size_t   off_bias;
    size_t   off_sel;
    uint32_t row_stride_elems;
    uint32_t row_stride_bytes;
    uint32_t chunk_rows;
    uint32_t n_hvx;
};

static inline void htp_router_vtcm_layout_build_ex(
    struct htp_router_vtcm_layout * L,
    uint32_t ne00,
    uint32_t nrows,
    uint32_t n_hvx,
    bool has_bias) {

    memset(L, 0, sizeof(*L));
    const uint32_t row_stride_elems = (ne00 + 31u) & ~31u;
    const uint32_t row_stride_bytes = row_stride_elems * (uint32_t) sizeof(float);
    const uint32_t chunk_rows       = nrows < HTP_ROUTER_CHUNK_MAX_ROWS ? nrows : HTP_ROUTER_CHUNK_MAX_ROWS;
    const uint32_t workers          = n_hvx > 0u ? n_hvx : 1u;

    L->row_stride_elems = row_stride_elems;
    L->row_stride_bytes = row_stride_bytes;
    L->chunk_rows       = chunk_rows;
    L->n_hvx            = workers;

    size_t off = 0;
    VTCM_LAYOUT_ALLOC(off, off_vals,    (size_t) chunk_rows * row_stride_bytes);
    VTCM_LAYOUT_ALLOC(off, off_idxs,    (size_t) chunk_rows * 128u);
    VTCM_LAYOUT_ALLOC(off, off_weights, (size_t) chunk_rows * 128u);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_keys, (size_t) workers * row_stride_bytes, ne00 != 256u);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_bias, (size_t) row_stride_bytes, has_bias);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_sel,  (size_t) workers * row_stride_bytes, has_bias);
    L->total_bytes = off;
}

static inline void htp_router_vtcm_layout_build(
    struct htp_router_vtcm_layout * L,
    uint32_t ne00,
    uint32_t nrows,
    uint32_t n_hvx) {
    htp_router_vtcm_layout_build_ex(L, ne00, nrows, n_hvx, false);
}

struct htp_topk_multi_vtcm_layout {
    size_t   total_bytes;
    size_t   off_vals;
    size_t   off_out;
    size_t   off_keys;
    size_t   vals_per_src_bytes;
    uint32_t row_stride_elems;
    uint32_t row_stride_bytes;
    uint32_t out_slot_bytes;
    uint32_t chunk_rows;
    uint32_t n_srcs;
    uint32_t n_hvx;
};

static inline void htp_topk_multi_vtcm_layout_build(
    struct htp_topk_multi_vtcm_layout * L,
    uint32_t ne00,
    uint32_t k_per_src,
    uint32_t n_srcs,
    uint32_t nrows,
    uint32_t n_hvx) {

    memset(L, 0, sizeof(*L));
    const uint32_t row_stride_elems = (ne00 + 31u) & ~31u;
    const uint32_t row_stride_bytes = row_stride_elems * (uint32_t) sizeof(float);
    const uint32_t max_rows_cap     = (n_srcs > 0u && HTP_TOP_K_MULTI_MAX_ROW_SRCS >= n_srcs)
                                      ? (HTP_TOP_K_MULTI_MAX_ROW_SRCS / n_srcs) : 1u;
    const uint32_t chunk_rows       = nrows < max_rows_cap ? nrows : max_rows_cap;
    const uint32_t out_slot_bytes   = (((n_srcs * k_per_src * (uint32_t) sizeof(int32_t)) + 127u) & ~127u);
    const uint32_t workers          = n_hvx > 0u ? n_hvx : 1u;

    L->row_stride_elems   = row_stride_elems;
    L->row_stride_bytes   = row_stride_bytes;
    L->out_slot_bytes     = out_slot_bytes;
    L->chunk_rows         = chunk_rows;
    L->n_srcs             = n_srcs;
    L->n_hvx              = workers;
    L->vals_per_src_bytes = (size_t) chunk_rows * row_stride_bytes;

    size_t off = 0;
    VTCM_LAYOUT_ALLOC(off, off_vals, (size_t) n_srcs * L->vals_per_src_bytes);
    VTCM_LAYOUT_ALLOC(off, off_out,  (size_t) chunk_rows * out_slot_bytes);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_keys, (size_t) workers * row_stride_bytes, ne00 != 256u);
    L->total_bytes = off;
}

struct htp_sort_kernel_params {
    uint32_t n_hvx;
    uint32_t order;             // GGML_SORT_ORDER_ASC (0) or GGML_SORT_ORDER_DESC (1)
    uint32_t is_top_k;          // 1 if TOP_K, 0 if ARGSORT
    uint32_t chunk_elems;
    uint32_t n_chunks;
    uint32_t vtcm_size;
    uint32_t merge_elems;
    uint32_t n_slots;
    struct fastdiv_values div_ne01;
    struct fastdiv_values div_ne01_ne02;
    uint32_t tiled_mode;        // 1 if 2-stage tiled exact TOP_K (for large ne00 > VTCM)
};

struct htp_sort_vtcm_layout {
    size_t   total_bytes;
    size_t   phase1_slot_size;
    size_t   off_phase1;
    size_t   off_merge_values;
    size_t   off_merge_indices;
    uint32_t chunk_elems;
    uint32_t n_chunks;
    uint32_t merge_elems;
    uint32_t n_hvx;
    uint32_t n_slots;
    uint32_t tiled_mode;
};

static inline bool htp_sort_is_small_top_k_scan(bool is_top_k, uint32_t ne00, uint32_t k) {
    return is_top_k && k > 1 && k <= 64 && ne00 > 1024;
}

static inline void htp_sort_vtcm_layout_build(
    struct htp_sort_vtcm_layout * L,
    uint32_t total_rows,
    uint32_t chunk_elems,
    uint32_t n_chunks,
    uint32_t merge_elems,
    uint32_t n_hvx,
    uint32_t n_slots,
    bool compact_indices) {

    memset(L, 0, sizeof(*L));
    L->chunk_elems = chunk_elems;
    L->n_chunks    = n_chunks;
    L->merge_elems = merge_elems;
    L->n_hvx       = n_hvx;
    L->n_slots     = n_slots;

    const size_t values_size  = ((chunk_elems * sizeof(float)) + 127) & ~127;
    const size_t indices_size = compact_indices ? 256u : (((chunk_elems * sizeof(int32_t)) + 127) & ~127);
    L->phase1_slot_size       = ((values_size + indices_size) + 255) & ~255;

    size_t off = 0;
    if (total_rows > 1) {
        VTCM_LAYOUT_ALLOC(off, off_phase1, L->phase1_slot_size * n_slots * n_hvx);
    } else {
        VTCM_LAYOUT_ALLOC(off, off_phase1, L->phase1_slot_size * n_chunks * n_slots);
        const size_t merge_values_size  = ((merge_elems * sizeof(float)) + 127) & ~127;
        const size_t merge_indices_size = ((merge_elems * sizeof(int32_t)) + 127) & ~127;
        VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_merge_values,  merge_values_size,  n_chunks > 1);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_merge_indices, merge_indices_size, n_chunks > 1);
    }
    L->total_bytes = off;
}

static inline void htp_sort_tiled_vtcm_layout_build(
    struct htp_sort_vtcm_layout * L,
    uint32_t total_rows,
    uint32_t tile_elems,
    uint32_t n_tiles,
    uint32_t k,
    uint32_t merge_elems,
    uint32_t n_hvx) {

    memset(L, 0, sizeof(*L));
    L->chunk_elems = tile_elems;
    L->n_chunks    = n_tiles;
    L->merge_elems = merge_elems;
    L->n_hvx       = n_hvx;
    L->n_slots     = 1u;
    L->tiled_mode  = 1u;

    const size_t tile_vals_bytes = (((size_t) tile_elems * sizeof(float)) + 127u) & ~(size_t) 127u;
    const size_t tile_idxs_bytes = (((size_t) k * sizeof(int32_t)) + 127u) & ~(size_t) 127u;
    const size_t merge_bytes     = (((size_t) merge_elems * sizeof(uint32_t)) + 127u) & ~(size_t) 127u;

    size_t off = 0;
    if (total_rows > 1u) {
        L->phase1_slot_size = (tile_vals_bytes + tile_idxs_bytes + 2u * merge_bytes + 255u) & ~(size_t) 255u;
        VTCM_LAYOUT_ALLOC(off, off_phase1, L->phase1_slot_size * (size_t) n_hvx);
    } else {
        L->phase1_slot_size = (tile_vals_bytes + tile_idxs_bytes + 255u) & ~(size_t) 255u;
        VTCM_LAYOUT_ALLOC(off, off_phase1, L->phase1_slot_size * (size_t) n_hvx);
        VTCM_LAYOUT_ALLOC(off, off_merge_values,  merge_bytes);
        VTCM_LAYOUT_ALLOC(off, off_merge_indices, merge_bytes);
    }
    L->total_bytes = off;
}

static inline bool htp_sort_solve_tiled_top_k(
    struct htp_sort_vtcm_layout * layout,
    uint32_t ne00,
    uint32_t total_rows,
    uint32_t k,
    uint32_t n_hvx_max,
    size_t vtcm_budget) {

    if (k == 0u || k >= ne00 || n_hvx_max == 0u || vtcm_budget == 0u) {
        return false;
    }

    static const uint32_t k_tile_sizes[5] = { 131072u, 65536u, 32768u, 16384u, 8192u };
    const uint32_t max_workers = (total_rows > 1u && total_rows < n_hvx_max) ? total_rows : n_hvx_max;

    struct htp_sort_vtcm_layout best;
    memset(&best, 0, sizeof(best));
    uint32_t best_workers = 0u;

    for (uint32_t ti = 0u; ti < 5u; ++ti) {
        uint32_t tile_elems = k_tile_sizes[ti];
        if (tile_elems >= ne00) {
            tile_elems = ((ne00 + 31u) / 32u) * 32u;
        }
        const uint32_t n_tiles = (ne00 + tile_elems - 1u) / tile_elems;
        if (n_tiles == 0u) {
            continue;
        }
        const uint32_t local_k = k < tile_elems ? k : tile_elems;
        if ((uint64_t) n_tiles * (uint64_t) local_k > (uint64_t) (vtcm_budget / 8u)) {
            continue;
        }
        const uint32_t total_cands = n_tiles * local_k;
        const uint32_t merge_elems = ((total_cands + 31u) / 32u) * 32u;
        const uint32_t w_cap       = (total_rows == 1u && n_tiles < max_workers) ? n_tiles : max_workers;

        for (uint32_t nh = w_cap; nh >= 1u; --nh) {
            struct htp_sort_vtcm_layout cand;
            htp_sort_tiled_vtcm_layout_build(&cand, total_rows, tile_elems, n_tiles, k, merge_elems, nh);
            if (cand.total_bytes <= vtcm_budget) {
                if (nh > best_workers) {
                    best = cand;
                    best_workers = nh;
                }
                break;
            }
        }
        if (best_workers == max_workers) {
            break;
        }
    }

    if (best_workers == 0u) {
        return false;
    }
    *layout = best;
    return true;
}

static inline bool htp_sort_solve_layout(
    struct htp_sort_vtcm_layout * layout,
    uint32_t ne00,
    uint32_t total_rows,
    uint32_t k,
    uint32_t n_hvx_max,
    size_t vtcm_budget,
    bool is_top_k) {

    memset(layout, 0, sizeof(*layout));

    if (total_rows > 1) {
        const uint32_t target_hvx = total_rows < n_hvx_max ? total_rows : n_hvx_max;
        uint32_t n_hvx = target_hvx;
        const bool compact_indices = htp_sort_is_small_top_k_scan(is_top_k, ne00, k);

        uint32_t ne00_padded;
        if (compact_indices) {
            // top_k_scan scans ne00 floats in 32-float HVX chunks and writes only k <= 64 indices.
            ne00_padded = ((ne00 + 31u) / 32u) * 32u;
        } else {
            uint32_t n_vec = (ne00 + 31u) / 32u;
            uint32_t n_vec_pow2 = 1;
            while (n_vec_pow2 < n_vec) n_vec_pow2 <<= 1;
            ne00_padded = n_vec_pow2 * 32u;
        }

        size_t values_size  = ((ne00_padded * sizeof(float)) + 127) & ~127;
        size_t indices_size = compact_indices ? 256u : (((ne00_padded * sizeof(int32_t)) + 127) & ~127);
        size_t spad_per_slot = ((values_size + indices_size) + 255) & ~255;

        // When total_rows <= n_hvx each HVX thread processes at most 1 row, so a second
        // double-buffer slot is unused and would only waste VTCM / cap thread count.
        uint32_t n_slots = (total_rows > n_hvx && spad_per_slot * 2 <= vtcm_budget) ? 2 : 1;
        if (n_slots == 2 && spad_per_slot * 2 * n_hvx > vtcm_budget) {
            const uint32_t nhvx_2slot = (uint32_t) (vtcm_budget / (spad_per_slot * 2));
            const uint32_t nhvx_1slot = (uint32_t) (vtcm_budget / spad_per_slot);
            const uint32_t cap_2slot = nhvx_2slot < n_hvx ? nhvx_2slot : n_hvx;
            const uint32_t cap_1slot = nhvx_1slot < n_hvx ? nhvx_1slot : n_hvx;
            if (cap_1slot > cap_2slot) {
                n_slots = 1;
            }
        }

        size_t spad_per_hvx = spad_per_slot * n_slots;

        while (n_hvx > 1 && (spad_per_hvx * n_hvx) > vtcm_budget) {
            n_hvx--;
        }

        htp_sort_vtcm_layout_build(layout, total_rows, ne00_padded, 1, 0, n_hvx, n_slots, compact_indices);
        const bool direct_fits = (layout->total_bytes <= vtcm_budget);
        if (!direct_fits || (is_top_k && k > 64u && k < ne00 && ne00 >= 262144u && layout->n_hvx < target_hvx)) {
            struct htp_sort_vtcm_layout tiled;
            if (htp_sort_solve_tiled_top_k(&tiled, ne00, total_rows, k, n_hvx_max, vtcm_budget)) {
                if (!direct_fits || tiled.n_hvx > layout->n_hvx) {
                    *layout = tiled;
                    return true;
                }
            }
        }
        return direct_fits;
    }

    uint32_t n_vec = (ne00 + 31) / 32;
    uint32_t n_vec_pow2 = 1;
    while (n_vec_pow2 < n_vec) n_vec_pow2 <<= 1;

    uint32_t n_chunks = 1;
    // Single-row large-k TOP_K (e.g. QSA k=514 on n_blocks=1024..16384):
    // top_k_hvx_threshold_desc runs in 1 pass without O(N log^2 N) Stage-1/Stage-2 bitonic merge,
    // and never chunk-split when chunk_elems < 2*k (zero candidate reduction).
    const bool single_row_threshold_topk =
        is_top_k && k > 64u && k < ne00 && ne00 <= 16384u;
    if (ne00 > 1024 && !single_row_threshold_topk) {
        while (n_chunks * 2 <= n_hvx_max && n_chunks * 2 <= n_vec_pow2) {
            if (is_top_k && k > 64u && ((n_vec_pow2 * 32u) / (n_chunks * 2)) < 2u * k) {
                break;
            }
            n_chunks *= 2;
        }
    }

    uint32_t chunk_n_vec = n_vec_pow2 / n_chunks;
    uint32_t chunk_elems = chunk_n_vec * 32;
    uint32_t merge_elems = 0;

    if (n_chunks > 1) {
        if (is_top_k) {
            uint32_t local_k = k < chunk_elems ? k : chunk_elems;
            uint32_t total_candidates = n_chunks * local_k;
            uint32_t merge_n_vec = (total_candidates + 31) / 32;
            uint32_t merge_n_vec_pow2 = 1;
            while (merge_n_vec_pow2 < merge_n_vec) merge_n_vec_pow2 <<= 1;
            merge_elems = merge_n_vec_pow2 * 32;
        } else {
            merge_elems = n_vec_pow2 * 32;
        }
    }

    htp_sort_vtcm_layout_build(layout, 1, chunk_elems, n_chunks, merge_elems, n_chunks, 1, false);

    if (layout->total_bytes > vtcm_budget && n_chunks > 1) {
        n_chunks    = 1;
        chunk_elems = n_vec_pow2 * 32;
        merge_elems = 0;
        htp_sort_vtcm_layout_build(layout, 1, chunk_elems, n_chunks, merge_elems, 1, 1, false);
    }

    const bool direct_fits = (layout->total_bytes <= vtcm_budget);
    if (!direct_fits || (is_top_k && n_chunks == 1u && n_hvx_max > 1u && ne00 >= 262144u && k > 0u && k < ne00)) {
        if (is_top_k && k > 0u && k < ne00) {
            struct htp_sort_vtcm_layout tiled;
            if (htp_sort_solve_tiled_top_k(&tiled, ne00, 1u, k, n_hvx_max, vtcm_budget)) {
                if (!direct_fits || tiled.n_hvx > layout->n_hvx) {
                    *layout = tiled;
                    return true;
                }
            }
        }
        if (!direct_fits) {
            return false;
        }
    }

    if (n_chunks == 1 && layout->phase1_slot_size * 2 <= vtcm_budget) {
        htp_sort_vtcm_layout_build(layout, 1, chunk_elems, 1, 0, 1, 2, false);
    }

    return true;
}

#if defined(__cplusplus)
static_assert(sizeof(struct htp_sort_kernel_params) <= 128, "htp_sort_kernel_params is too large for kernel_params blob");
#else
_Static_assert(sizeof(struct htp_sort_kernel_params) <= 128, "htp_sort_kernel_params is too large for kernel_params blob");
#endif

#endif // HTP_ARGSORT_OPS_H
