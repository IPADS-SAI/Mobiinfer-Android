#ifndef HTP_CONV1D_OPS_H
#define HTP_CONV1D_OPS_H

#include <stddef.h>
#include <stdint.h>

#include "hex-common.h"

// Fused ordinary 1D convolution on HTP.
//
// Replaces the graph chain emitted by ggml_conv_1d (N == 1, ordinary
// multi-channel conv):
//
//   im2col(weight, x, s0, p0, d0=1..)            -> F16 [IC*KW, OW]  (DDR)
//   mul_mat(reshape(im2col), reshape(weight))    -> F32 [OW, OC]
//
// with one kernel that reads the FP32 input x and the FP32 weight directly,
// gathers the FP16 im2col rows inside VTCM, and computes the FP32 output with
// the production HTP HVX FP16 matvec primitives.  It reproduces the baseline
// bits exactly:
//
//   * every input element is rounded to FP16 with the production conversion
//     (hvx_copy_f16_f32_au -> hvx_vec_f32_to_f16, RNE), padded positions
//     become +0, and the im2col row layout (q = ic*KW + kw) is gathered with
//     the same 16-bit vgather offset tables as the production 1D conv im2col;
//   * every weight row (K contiguous F32 values) is converted with the same
//     hvx_copy_f16_f32_au call the baseline matmul activation quantizer uses;
//   * each output element is computed with vec_dot_f16_f16_aa_{2x2,2x1,1x1}
//     over the same K-vectors, with the baseline row pairing (even-aligned
//     pairs, trailing odd row through 1x1) and column pairing (2x2 pairs,
//     trailing odd column through 2x1);
//   * output layout is the baseline MUL_MAT destination layout: element
//     (t, oc) at dst + oc*dst_oc_stride + t*4.
//
// The host planner only selects this op when the baseline graph would run
// the IM2COL 1D-conv fast path (HTP_IM2COL_KERNEL_1D_CONV_DMA) and the
// MUL_MAT generic HTP HVX F16 kernel (HTP_MM_KERNEL_HVX_F16_F16_VTCM).
// Any mismatch falls back to the unchanged baseline graph.  Env bisect
// toggle: SD_HEXAGON_CONV1D_FUSED=0 (fallback SD_H3_CONV1D_FUSED=0).

#define HTP_CONV1D_MAX_TILE     256u
#define HTP_CONV1D_TILE_STEP    32u
#define HTP_CONV1D_MAX_TABLE_OFF_BYTES 30000u

struct htp_conv1d_kernel_params {
    uint32_t n_threads;
    uint32_t iw;
    uint32_t ow;
    uint32_t ic;
    uint32_t oc;
    uint32_t kw;
    uint32_t stride;
    uint32_t pad;
    uint32_t dilation;
    uint32_t x_ch_stride;      // bytes between x channel rows (x->nb[1])
    uint32_t w_oc_stride;      // bytes between weight rows (reshape view nb[1])
    uint32_t dst_oc_stride;    // bytes between dst output columns (mm->nb[1])
    uint32_t tile_out;         // output times per tile (multiple of 32)
    uint32_t x_win;            // staged input window elements per channel
    uint32_t vtcm_total;       // total VTCM bytes (shared act + all threads)
    uint32_t vtcm_per_thread;  // per-thread VTCM bytes
    uint32_t gather_mode;      // diagnostic: 1 if K % 64 == 0, else 2
    uint32_t gather_period;    // number of per-row gather table vectors (ceil(K/64))
};

#if defined(__cplusplus)
static_assert(sizeof(struct htp_conv1d_kernel_params) <= 128, "htp_conv1d_kernel_params is too large");
#else
_Static_assert(sizeof(struct htp_conv1d_kernel_params) <= 128, "htp_conv1d_kernel_params is too large");
#endif

// Per-op VTCM layout, shared by host and DSP so offsets cannot drift.
//   shared  : converted weight rows (F16, act_row_stride bytes per row)
//   thread i: wraw (weight F32 staging, conversion call reads 64-elem chunks)
//             xraw (staged F32 input window, IC rows of x_win)
//             c16  (converted/zeroed F16 window, gather source)
//             tables (vgather offset tables + mode-2 step table)
//             rows (gathered F16 im2col rows, row_stride bytes per row)
struct htp_conv1d_vtcm_layout {
    size_t act_row_stride;
    size_t act_bytes;          // shared region at offset 0
    size_t row_stride;
    size_t wraw_bytes;
    size_t off_xraw;
    size_t x_raw_bytes;
    size_t off_c16;
    size_t x_c16_bytes;
    size_t off_tables;
    size_t table_bytes;
    size_t off_rows;
    size_t rows_bytes;
    size_t per_thread;
};

static inline size_t htp_conv1d_align_up_sz(size_t v, size_t a) {
    return ((v + a - 1u) / a) * a;
}

static inline uint32_t htp_conv1d_row_stride(uint32_t kdim) {
    return hex_round_up(kdim * 2u, 128u);
}

static inline void htp_conv1d_vtcm_layout_build(const struct htp_conv1d_kernel_params * kp,
                                                struct htp_conv1d_vtcm_layout * L) {
    const uint64_t kdim64 = (uint64_t) kp->ic * (uint64_t) kp->kw;
    const uint32_t kdim   = (uint32_t) kdim64;
    const uint32_t row_bytes = htp_conv1d_row_stride(kdim);
    const uint64_t x_elems = (uint64_t) kp->ic * (uint64_t) kp->x_win;
    const uint64_t x_round = ((x_elems + 63u) / 64u) * 64u;

    L->act_row_stride = row_bytes;
    L->row_stride     = row_bytes;
    L->act_bytes      = (size_t) htp_conv1d_align_up_sz((size_t) kp->oc * row_bytes, 256u);

    L->wraw_bytes = (size_t) htp_conv1d_align_up_sz(htp_conv1d_align_up_sz((size_t) kdim, 64u) * 4u, 256u);
    L->x_raw_bytes = (size_t) htp_conv1d_align_up_sz((size_t) x_round * 4u, 256u);
    L->x_c16_bytes = (size_t) htp_conv1d_align_up_sz((size_t) x_round * 2u, 128u);
    L->table_bytes = (size_t) kp->gather_period * 128u;
    L->rows_bytes = (size_t) kp->tile_out * row_bytes;

    size_t off = 0;
    L->off_xraw   = off; off += L->x_raw_bytes;
    L->off_c16    = off; off += L->x_c16_bytes;
    L->off_tables = off; off += L->table_bytes;
    L->off_rows   = off; off += L->rows_bytes;
    // wraw precedes xraw (kept as an explicit offset-0 region in the caller's
    // per-thread base; the layout helper only needs the remaining offsets).
    L->per_thread = htp_conv1d_align_up_sz(L->wraw_bytes + off, 256u);
    L->off_xraw  += L->wraw_bytes;
    L->off_c16   += L->wraw_bytes;
    L->off_tables+= L->wraw_bytes;
    L->off_rows  += L->wraw_bytes;
}

// Returns true and fills kp when the shape is representable and fits in
// vtcm_budget; otherwise returns false (caller keeps the baseline graph).
static inline bool htp_conv1d_plan_build(uint32_t iw, uint32_t ow, uint32_t ic, uint32_t oc, uint32_t kw,
                                         uint32_t stride, uint32_t pad, uint32_t dilation,
                                         uint32_t x_ch_stride, uint32_t w_oc_stride, uint32_t dst_oc_stride,
                                         uint32_t n_threads, uint64_t vtcm_budget,
                                         struct htp_conv1d_kernel_params * kp) {
    if (!kp) return false;
    if (iw == 0 || ow == 0 || ic < 2 || ic > 0xFFFFu || oc == 0 || kw == 0 || kw > 32) return false;
    if (stride == 0 || dilation == 0) return false;
    if (n_threads == 0 || n_threads > 10) return false;
    if (vtcm_budget == 0) return false;
    if ((x_ch_stride & 3u) != 0 || (w_oc_stride & 3u) != 0 || (dst_oc_stride & 3u) != 0) return false;

    const uint64_t kdim64 = (uint64_t) ic * (uint64_t) kw;
    if (kdim64 == 0 || kdim64 > 0x0FFFFFFFu) return false;
    const uint32_t kdim = (uint32_t) kdim64;
    if ((uint64_t) x_ch_stride < (uint64_t) iw * 4u || x_ch_stride > 0x00FFFFFFu) return false;
    if ((uint64_t) w_oc_stride < (uint64_t) kdim * 4u) return false;
    if ((uint64_t) dst_oc_stride < (uint64_t) ow * 4u) return false;

    // Output length must match the ggml conv formula.
    const int64_t num = (int64_t) iw + 2 * (int64_t) pad - (int64_t) dilation * (int64_t) (kw - 1) - 1;
    if (num < 0) return false;
    if ((uint64_t) (num / (int64_t) stride + 1) != (uint64_t) ow) return false;

    // Per-row gather: vector v covers q = 64*v + l; one table vector per v.
    const uint32_t mode = (kdim % 64u == 0u) ? 1u : 2u;
    const uint32_t period = (kdim + 63u) >> 6;
    if (period == 0 || period > 64u) return false;

    uint32_t tile_max = hex_round_up(ow, HTP_CONV1D_TILE_STEP);
    if (tile_max > HTP_CONV1D_MAX_TILE) tile_max = HTP_CONV1D_MAX_TILE;
    if (tile_max < HTP_CONV1D_TILE_STEP) tile_max = HTP_CONV1D_TILE_STEP;

    // Prefer enough tiles to occupy every worker, then shrink for VTCM.
    uint32_t tile = tile_max;
    while (tile > HTP_CONV1D_TILE_STEP && ((ow + tile - 1u) / tile) < n_threads) {
        tile -= HTP_CONV1D_TILE_STEP;
    }

    for (;;) {
        const uint32_t eff_tile = (tile < ow) ? tile : ow;
        const uint64_t win64 = (uint64_t) (eff_tile - 1u) * (uint64_t) stride +
                               (uint64_t) (kw - 1u) * (uint64_t) dilation + 1u;
        if (win64 == 0 || win64 > 0x0FFFFFFFu) {
            if (tile <= HTP_CONV1D_TILE_STEP) return false;
            tile -= HTP_CONV1D_TILE_STEP;
            continue;
        }
        const uint32_t win = (uint32_t) win64;
        if ((uint64_t) ic * (uint64_t) win > (UINT64_C(1) << 28)) {
            if (tile <= HTP_CONV1D_TILE_STEP) return false;
            tile -= HTP_CONV1D_TILE_STEP;
            continue;
        }

        const uint64_t max_off = (uint64_t) (ic - 1u) * (uint64_t) win +
                                 (uint64_t) (kw - 1u) * (uint64_t) dilation;
        if (max_off * 2u > HTP_CONV1D_MAX_TABLE_OFF_BYTES) {
            if (tile <= HTP_CONV1D_TILE_STEP) return false;
            tile -= HTP_CONV1D_TILE_STEP;
            continue;
        }
        if ((uint64_t) win * 4u > 0x00FFFFFFu) { // DMA 2D row_size limit
            if (tile <= HTP_CONV1D_TILE_STEP) return false;
            tile -= HTP_CONV1D_TILE_STEP;
            continue;
        }

        struct htp_conv1d_kernel_params t;
        t.n_threads      = n_threads;
        t.iw             = iw;
        t.ow             = ow;
        t.ic             = ic;
        t.oc             = oc;
        t.kw             = kw;
        t.stride         = stride;
        t.pad            = pad;
        t.dilation       = dilation;
        t.x_ch_stride    = x_ch_stride;
        t.w_oc_stride    = w_oc_stride;
        t.dst_oc_stride  = dst_oc_stride;
        t.tile_out       = tile;
        t.x_win          = win;
        t.gather_mode    = mode;
        t.gather_period  = period;

        struct htp_conv1d_vtcm_layout L;
        htp_conv1d_vtcm_layout_build(&t, &L);
        const uint64_t total64 = (uint64_t) L.act_bytes + (uint64_t) L.per_thread * (uint64_t) n_threads;
        if (L.per_thread > UINT32_MAX || L.act_bytes > UINT32_MAX ||
            total64 > UINT32_MAX || total64 > vtcm_budget ||
            (uint64_t) L.x_c16_bytes > UINT16_MAX) {
            if (tile <= HTP_CONV1D_TILE_STEP) return false;
            tile -= HTP_CONV1D_TILE_STEP;
            continue;
        }
        t.vtcm_per_thread = (uint32_t) L.per_thread;
        t.vtcm_total      = (uint32_t) total64;
        *kp = t;
        return true;
    }
}

struct htp_ops_context;

int op_conv1d(struct htp_ops_context * octx);

#endif /* HTP_CONV1D_OPS_H */
