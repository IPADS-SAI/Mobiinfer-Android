#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-but-set-variable"

#include <HAP_farf.h>
#include <HAP_perf.h>

#include <string.h>

#include "dma-queue.h"
#include "hvx-utils.h"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "htp-ctx.h"
#include "hex-common.h"
#include "htp-trace.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "repeat-ops.h"

struct htp_repeat_context {
    struct htp_ops_context *               octx;
    const struct htp_repeat_kernel_params * kparams;

    uint32_t nrows_per_hvx;
    uint32_t total_dst_rows;  // ne1 * ne2 * ne3
    uint32_t row_start;

    size_t   type_size;

    // Fast-path DMA broadcast state
    dma_addr_t dst_slice_base;
    size_t     slice_bytes;
    size_t     slab_bytes;
    uint32_t   scalar_bits;

    // Fast-path dim-1 row broadcast state ([D, 1, N2, N3] -> [D, nr1, N2, N3])
    uint32_t   total_toks;
    uint32_t   toks_per_hvx;
    size_t     row_bytes;
    size_t     vtcm_slot_bytes;

    // Fast-path single-token dim-1 broadcast state ([D, 1, 1, 1] -> [D, nr1, 1, 1], arbitrary nr1 > 1)
    uint32_t   nr1;
    uint32_t   slab_rows;
    uint8_t *  vtcm_row;
};

// Shared-VTCM multi-thread DMA broadcast for [D, 1, 1, 1] -> [D, nr1, 1, 1] (arbitrary nr1 > 1).
// Avoids both the nr1 <= 8 gate and the MIN(n_hvx, ne2*ne3) == 1 single-thread collapse of
// repeat_row_dim1_dma_per_hvx, replacing unbuffered DDR memcpy (e.g. QSA 16384:1 -> 16384:128
// at ~9 GB/s) with a single VTCM load and parallel throttled 1D DMA writes across HTP threads.
// Small contiguous rows batch up to slab_rows copies inside VTCM to bound descriptor overhead.
static void repeat_row_dim1_1tok_dma_per_hvx(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const struct htp_repeat_context * rctx = (const struct htp_repeat_context *) data;
    struct htp_ops_context * octx = rctx->octx;
    const struct htp_tensor * dst = octx->dst;

    const uint32_t nr1       = rctx->nr1;
    const uint32_t slab_rows = rctx->slab_rows;
    const uint32_t n_chunks  = (nr1 + slab_rows - 1u) / slab_rows;
    const uint32_t c_per_hvx = (n_chunks + nth - 1u) / nth;
    const uint32_t r_start   = c_per_hvx * slab_rows * ith;
    if (r_start >= nr1) {
        return;
    }
    const uint32_t r_end     = MIN(r_start + c_per_hvx * slab_rows, nr1);
    const size_t   row_bytes = rctx->row_bytes;
    const uint32_t nb1       = dst->nb[1];
    const uint8_t * vtcm_row = rctx->vtcm_row;
    const dma_addr_t dst_base = dst->data;

    dma_queue * dma_q = th->dma_q;
    const uint32_t max_inflight = dma_queue_capacity(dma_q) > 2u ? (dma_queue_capacity(dma_q) - 1u) : 1u;

    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) r_start);

    for (uint32_t r = r_start; r < r_end; ) {
        const uint32_t chunk_rows  = MIN(slab_rows, r_end - r);
        const size_t   chunk_bytes = (size_t) chunk_rows * row_bytes;
        if (dma_queue_depth(dma_q) >= max_inflight) {
            dma_queue_pop(dma_q);
        }
        dma_queue_push(dma_q, dma_make_data(dst_base + (uint64_t) r * nb1, vtcm_row),
                       chunk_bytes, chunk_bytes, chunk_bytes, 1u);
        r += chunk_rows;
    }

    dma_queue_flush(dma_q);
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) r_start);
}

static void repeat_scalar_dma_per_hvx(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const struct htp_repeat_context * rctx = (const struct htp_repeat_context *) data;
    struct htp_ops_context * octx = rctx->octx;

    const size_t total = rctx->slice_bytes;
    const size_t chunk = hex_align_up((total + nth - 1u) / nth, VLEN);
    const size_t start = MIN(total, (size_t) ith * chunk);
    const size_t end   = MIN(total, start + chunk);
    if (start >= end) {
        return;
    }

    const size_t my_bytes   = end - start;
    const size_t slab_bytes = rctx->slab_bytes;
    const size_t fill_bytes = hex_align_up(MIN(my_bytes, slab_bytes), VLEN);

    uint8_t * const vtcm_slab = (uint8_t *) octx->ctx->vtcm_base + (size_t) ith * slab_bytes;

    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) ith);

    const HVX_Vector vfill = Q6_V_vsplat_R((int32_t) rctx->scalar_bits);
    HVX_Vector * restrict vdst = (HVX_Vector *) vtcm_slab;
    const size_t n_vecs = fill_bytes / VLEN;
    for (size_t v = 0; v < n_vecs; ++v) {
        vdst[v] = vfill;
    }

    dma_queue * dma_q = th->dma_q;
    const uint32_t max_inflight = dma_queue_capacity(dma_q) > 2u ? (dma_queue_capacity(dma_q) - 1u) : 1u;

    dma_addr_t cur_dst = rctx->dst_slice_base + start;
    size_t rem = my_bytes;

    while (rem > 0u) {
        if (dma_queue_depth(dma_q) >= max_inflight) {
            dma_queue_pop(dma_q);
        }
        const size_t step = MIN(rem, slab_bytes);
        dma_queue_push(dma_q, dma_make_data(cur_dst, vtcm_slab), step, step, step, 1u);
        cur_dst += step;
        rem     -= step;
    }

    dma_queue_flush(dma_q);
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) ith);
}

static void repeat_row_dim1_dma_per_hvx(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    const struct htp_repeat_context * rctx = (const struct htp_repeat_context *) data;
    struct htp_ops_context * octx = rctx->octx;
    const struct htp_tensor * src = octx->src[0];
    const struct htp_tensor * dst = octx->dst;
    const struct htp_repeat_kernel_params * kparams = rctx->kparams;

    const uint32_t t_start = rctx->toks_per_hvx * ith;
    const uint32_t t_end   = MIN(t_start + rctx->toks_per_hvx, rctx->total_toks);
    if (t_start >= t_end) {
        return;
    }

    const uint32_t ne2  = dst->ne[2];
    const uint32_t nr1  = kparams->nr1;
    const uint32_t nb02 = src->nb[2];
    const uint32_t nb03 = src->nb[3];
    const uint32_t nb1  = dst->nb[1];
    const uint32_t nb2  = dst->nb[2];
    const uint32_t nb3  = dst->nb[3];
    const size_t   row_bytes = rctx->row_bytes;

    uint8_t * const vtcm_base = (uint8_t *) octx->ctx->vtcm_base + (size_t) ith * 2u * rctx->vtcm_slot_bytes;
    uint8_t * const buf[2]    = { vtcm_base, vtcm_base + rctx->vtcm_slot_bytes };
    dma_queue * dma_q         = th->dma_q;

    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) t_start);

    const uint32_t i3_0 = (dst->ne[3] == 1u) ? 0u : (t_start / ne2);
    const uint32_t i2_0 = (dst->ne[3] == 1u) ? t_start : (t_start - i3_0 * ne2);
    const dma_addr_t src_addr0 = src->data + (uint64_t) i2_0 * nb02 + (uint64_t) i3_0 * nb03;
    const dma_addr_t dst_addr0 = dst->data + (uint64_t) i2_0 * nb2  + (uint64_t) i3_0 * nb3;

    dma_queue_push(dma_q, dma_make_data(buf[0], src_addr0), row_bytes, row_bytes, row_bytes, 1u);
    dma_queue_pop(dma_q);
    for (uint32_t r = 0u; r < nr1; ++r) {
        dma_queue_push(dma_q, dma_make_data(dst_addr0 + (uint64_t) r * nb1, buf[0]), row_bytes, row_bytes, row_bytes, 1u);
    }

    if (t_start + 1u < t_end) {
        const uint32_t t1   = t_start + 1u;
        const uint32_t i3_1 = (dst->ne[3] == 1u) ? 0u : (t1 / ne2);
        const uint32_t i2_1 = (dst->ne[3] == 1u) ? t1 : (t1 - i3_1 * ne2);
        const dma_addr_t src_addr1 = src->data + (uint64_t) i2_1 * nb02 + (uint64_t) i3_1 * nb03;
        dma_queue_push(dma_q, dma_make_data(buf[1], src_addr1), row_bytes, row_bytes, row_bytes, 1u);
    }

    for (uint32_t t = t_start + 1u; t < t_end; ++t) {
        const uint32_t slot = (t - t_start) & 1u;
        for (uint32_t r = 0u; r < nr1; ++r) {
            dma_queue_pop(dma_q); // previous writes from buf[slot ^ 1] finished
        }
        dma_queue_pop(dma_q); // read of token t into buf[slot] finished

        const uint32_t i3 = (dst->ne[3] == 1u) ? 0u : (t / ne2);
        const uint32_t i2 = (dst->ne[3] == 1u) ? t : (t - i3 * ne2);
        const dma_addr_t dst_addr = dst->data + (uint64_t) i2 * nb2 + (uint64_t) i3 * nb3;
        for (uint32_t r = 0u; r < nr1; ++r) {
            dma_queue_push(dma_q, dma_make_data(dst_addr + (uint64_t) r * nb1, buf[slot]), row_bytes, row_bytes, row_bytes, 1u);
        }

        if (t + 1u < t_end) {
            const uint32_t tn   = t + 1u;
            const uint32_t i3_n = (dst->ne[3] == 1u) ? 0u : (tn / ne2);
            const uint32_t i2_n = (dst->ne[3] == 1u) ? tn : (tn - i3_n * ne2);
            const dma_addr_t src_addr_n = src->data + (uint64_t) i2_n * nb02 + (uint64_t) i3_n * nb03;
            dma_queue_push(dma_q, dma_make_data(buf[slot ^ 1u], src_addr_n), row_bytes, row_bytes, row_bytes, 1u);
        }
    }

    dma_queue_flush(dma_q);
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) t_start);
}

static void repeat_job_per_hvx(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const struct htp_repeat_context * rctx = (const struct htp_repeat_context *) data;
    struct htp_ops_context * octx = rctx->octx;
    const struct htp_repeat_kernel_params * kparams = rctx->kparams;
    const struct htp_tensor * src = octx->src[0];
    const struct htp_tensor * dst = octx->dst;

    const uint32_t ne00 = src->ne[0];
    const uint32_t ne01 = src->ne[1];
    const uint32_t ne02 = src->ne[2];
    const uint32_t ne03 = src->ne[3];

    const uint32_t nb00 = src->nb[0];
    const uint32_t nb01 = src->nb[1];
    const uint32_t nb02 = src->nb[2];
    const uint32_t nb03 = src->nb[3];

    const uint32_t ne0 = dst->ne[0];
    const uint32_t ne1 = dst->ne[1];
    const uint32_t ne2 = dst->ne[2];
    const uint32_t ne3 = dst->ne[3];

    const uint32_t nb0 = dst->nb[0];
    const uint32_t nb1 = dst->nb[1];
    const uint32_t nb2 = dst->nb[2];
    const uint32_t nb3 = dst->nb[3];

    const uint32_t nr0 = kparams->nr0;

    const size_t row_bytes = ne00 * rctx->type_size;

    const uint32_t row_start = rctx->row_start + rctx->nrows_per_hvx * ith;
    const uint32_t row_end   = MIN(row_start + rctx->nrows_per_hvx, rctx->row_start + rctx->total_dst_rows);
    if (row_start >= row_end) {
        return;
    }

    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, row_start);

    for (uint32_t dst_row = row_start; dst_row < row_end; dst_row++) {
        // Decompose flat dst row index into (i1, i2, i3)
        const uint32_t dst_row_div_ne1 = fastdiv(dst_row, &kparams->div_ne1);
        const uint32_t i1              = dst_row - dst_row_div_ne1 * ne1;
        const uint32_t i3              = fastdiv(dst_row, &kparams->div_ne12);
        const uint32_t i2              = dst_row_div_ne1 - i3 * ne2;

        // Map to source indices (tiling)
        const uint32_t k1 = fastmodulo(i1, ne01, &kparams->div_ne01);
        const uint32_t k2 = fastmodulo(i2, ne02, &kparams->div_ne02);
        const uint32_t k3 = fastmodulo(i3, ne03, &kparams->div_ne03);

        const uint8_t * src_row = (const uint8_t *) src->data + k1 * nb01 + k2 * nb02 + k3 * nb03;
        uint8_t * dst_base      = (uint8_t *) dst->data + i1 * nb1 + i2 * nb2 + i3 * nb3;

        // Tile along dimension 0
        for (uint32_t i0 = 0; i0 < nr0; i0++) {
            uint8_t * dst_ptr = dst_base + i0 * ne00 * nb0;
            memcpy(dst_ptr, src_row, row_bytes);
        }
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, row_start);

    FARF(HIGH, "repeat %d/%d: (%ux%ux%ux%u) -> (%ux%ux%ux%u) rows %u:%u\n",
         ith, nth, src->ne[0], src->ne[1], src->ne[2], src->ne[3],
         dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3],
         row_start, row_end);
}

int op_repeat(struct htp_ops_context * octx) {
    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * dst  = octx->dst;

    size_t type_size;
    switch (src0->type) {
        case HTP_TYPE_F32: type_size = 4; break;
        case HTP_TYPE_F16: type_size = 2; break;
        default:
            FARF(ERROR, "repeat: unsupported type %u\n", src0->type);
            return HTP_STATUS_NO_SUPPORT;
    }

    if (htp_tensor_is_extended(src0) || htp_tensor_is_extended(dst)) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const struct htp_repeat_kernel_params * kparams =
        (const struct htp_repeat_kernel_params *) octx->kernel_params;

    if (!htp_ops_context_set_n_hvx(octx, kparams->n_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const uint32_t total_dst_rows  = dst->ne[1] * dst->ne[2] * dst->ne[3];
    const size_t dst_row_size = dst->ne[0] * type_size;

    uint32_t row_start = 0;
    uint32_t nrows     = total_dst_rows;

    if (octx->ctx->mdev.count > 1) {
        uint32_t rows_per_chunk = 0;
        htp_tensor_mdev_rows_per_chunk(dst, type_size, (uint32_t) dst_row_size, &rows_per_chunk);
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(total_dst_rows, rows_per_chunk, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        row_start = range.start;
        nrows     = range.count;
    }

    if (nrows == 0) {
        return HTP_STATUS_OK;
    }

    const uint32_t n_hvx = octx->n_hvx;

    struct htp_repeat_context rctx = {
        .octx             = octx,
        .kparams          = kparams,
        .nrows_per_hvx    = fastdiv(nrows + n_hvx - 1, &octx->n_hvx_div),
        .total_dst_rows   = nrows,
        .row_start        = row_start,
        .type_size        = type_size,
    };

    FARF(HIGH, "repeat: (%ux%ux%ux%u) -> (%ux%ux%ux%u) nr=(%u,%u,%u,%u)\n",
         src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3],
         dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3],
         kparams->nr0, kparams->nr1, kparams->nr2, kparams->nr3);

    const bool dst_contig =
        dst->nb[0] == type_size &&
        dst->nb[1] == dst->ne[0] * dst->nb[0] &&
        dst->nb[2] == dst->ne[1] * dst->nb[1] &&
        dst->nb[3] == dst->ne[2] * dst->nb[2];

    const bool src_is_scalar =
        src0->ne[0] == 1u && src0->ne[1] == 1u && src0->ne[2] == 1u && src0->ne[3] == 1u;

    const size_t slice_bytes = (size_t) nrows * dst_row_size;
    if (src_is_scalar && dst_contig && slice_bytes >= 1024u &&
        octx->ctx->vtcm_base != NULL && octx->ctx->vtcm_size >= (size_t) n_hvx * 4096u) {
        uint32_t scalar_bits = 0;
        if (type_size == 4u) {
            memcpy(&scalar_bits, (const void *) (uintptr_t) src0->data, 4u);
        } else {
            uint16_t hbits = 0;
            memcpy(&hbits, (const void *) (uintptr_t) src0->data, 2u);
            scalar_bits = ((uint32_t) hbits << 16) | (uint32_t) hbits;
        }

        size_t slab_bytes = hex_align_down(octx->ctx->vtcm_size / (4u * (size_t) n_hvx), VLEN);
        if (slab_bytes > 131072u) {
            slab_bytes = 131072u;
        }
        if (slab_bytes > DMA_MAX_2D_ROW_SIZE) {
            slab_bytes = hex_align_down(DMA_MAX_2D_ROW_SIZE, VLEN);
        }

        if (slab_bytes >= VLEN) {
            rctx.dst_slice_base = dst->data + (uint64_t) row_start * dst_row_size;
            rctx.slice_bytes    = slice_bytes;
            rctx.slab_bytes     = slab_bytes;
            rctx.scalar_bits    = scalar_bits;
            work_queue_run(octx->ctx->hvx_queue, repeat_scalar_dma_per_hvx, &rctx, n_hvx);
            return HTP_STATUS_OK;
        }
    }

    const bool ne0_fits_1d = (src0->ne[0] <= DMA_MAX_SIZE_24B / type_size);
    const bool ne0_fits_2d = (src0->ne[0] <= DMA_MAX_2D_ROW_SIZE / type_size);
    const size_t row_bytes = ne0_fits_1d ? ((size_t) src0->ne[0] * type_size) : 0u;
    const bool not_vtcm_pinned = (((src0->flags | dst->flags) & HTP_TENSOR_VTCM_PINNED) == 0u);
    const bool src_dst_disjoint =
        src0->data != 0u && dst->data != 0u &&
        src0->data <= UINT64_MAX - src0->size && dst->data <= UINT64_MAX - dst->size &&
        ((src0->data + src0->size <= dst->data) || (dst->data + dst->size <= src0->data));

    const bool dim1_1tok_broadcast =
        octx->ctx->mdev.count <= 1 &&
        not_vtcm_pinned &&
        kparams->nr0 == 1u && kparams->nr1 > 1u &&
        src0->ne[0] == dst->ne[0] &&
        src0->ne[1] == 1u && src0->ne[2] == 1u && src0->ne[3] == 1u &&
        dst->ne[1] == kparams->nr1 && dst->ne[2] == 1u && dst->ne[3] == 1u &&
        src0->nb[0] == type_size && dst->nb[0] == type_size &&
        ne0_fits_1d && row_bytes >= VLEN && dst->nb[1] >= row_bytes &&
        octx->ctx->dma[0] != NULL &&
        octx->ctx->vtcm_base != NULL && hex_align_up(row_bytes, VLEN) <= octx->ctx->vtcm_size &&
        src0->size >= row_bytes && row_bytes <= dst->size &&
        (uint64_t) (kparams->nr1 - 1u) <= (dst->size - row_bytes) / dst->nb[1] &&
        src_dst_disjoint;

    if (dim1_1tok_broadcast) {
        dma_queue * dma0 = octx->ctx->dma[0];
        uint8_t * vtcm_row = (uint8_t *) octx->ctx->vtcm_base;
        if (dma_queue_push(dma0, dma_make_data(vtcm_row, src0->data), row_bytes, row_bytes, row_bytes, 1u)) {
            dma_queue_pop(dma0);

            uint32_t slab_rows = 1u;
            if (row_bytes < 4096u && dst->nb[1] == row_bytes && kparams->nr1 >= 16u) {
                const size_t slab_cap = MIN(octx->ctx->vtcm_size, (size_t) 32768u);
                if (slab_cap >= row_bytes * 2u) {
                    slab_rows = MIN(kparams->nr1, (uint32_t) (slab_cap / row_bytes));
                    for (uint32_t c = 1u; c < slab_rows; ++c) {
                        memcpy(vtcm_row + (size_t) c * row_bytes, vtcm_row, row_bytes);
                    }
                }
            }

            const uint32_t n_chunks  = (kparams->nr1 + slab_rows - 1u) / slab_rows;
            const uint32_t n_workers = MIN(n_hvx, n_chunks);
            rctx.nr1       = kparams->nr1;
            rctx.slab_rows = slab_rows;
            rctx.row_bytes = row_bytes;
            rctx.vtcm_row  = vtcm_row;
            work_queue_run(octx->ctx->hvx_queue, repeat_row_dim1_1tok_dma_per_hvx, &rctx, n_workers);
            return HTP_STATUS_OK;
        }
    }

    const bool dim1_bounds_ok =
        ne0_fits_2d && row_bytes >= VLEN &&
        kparams->nr1 > 1u &&
        src0->ne[0] == dst->ne[0] &&
        dst->nb[1] >= row_bytes &&
        src0->size >= row_bytes && row_bytes <= dst->size &&
        (uint64_t) (kparams->nr1 - 1u) <= (dst->size - row_bytes) / dst->nb[1] &&
        (dst->ne[2] <= 1u ||
         (dst->nb[2] > 0u &&
          (uint64_t) (dst->ne[2] - 1u) <=
              (dst->size - row_bytes - (uint64_t) (kparams->nr1 - 1u) * dst->nb[1]) / dst->nb[2])) &&
        (dst->ne[3] <= 1u ||
         (dst->nb[3] > 0u &&
          (uint64_t) (dst->ne[3] - 1u) <=
              (dst->size - row_bytes - (uint64_t) (kparams->nr1 - 1u) * dst->nb[1] -
               (uint64_t) (dst->ne[2] - 1u) * dst->nb[2]) / dst->nb[3])) &&
        (src0->ne[2] <= 1u ||
         (src0->nb[2] > 0u && (uint64_t) (src0->ne[2] - 1u) <= (src0->size - row_bytes) / src0->nb[2])) &&
        (src0->ne[3] <= 1u ||
         (src0->nb[3] > 0u &&
          (uint64_t) (src0->ne[3] - 1u) <=
              (src0->size - row_bytes - (uint64_t) (src0->ne[2] - 1u) * src0->nb[2]) / src0->nb[3]));

    const bool dim1_broadcast =
        octx->ctx->mdev.count <= 1 &&
        not_vtcm_pinned &&
        kparams->nr0 == 1u && kparams->nr1 > 1u &&
        src0->ne[1] == 1u && src0->ne[2] == dst->ne[2] && src0->ne[3] == dst->ne[3] &&
        src0->nb[0] == type_size && dst->nb[0] == type_size &&
        kparams->nr1 <= 8u &&
        dim1_bounds_ok &&
        octx->ctx->dma[0] != NULL && dma_queue_capacity(octx->ctx->dma[0]) >= kparams->nr1 + 2u &&
        src_dst_disjoint;

    if (dim1_broadcast && octx->ctx->vtcm_base != NULL) {
        const uint32_t total_toks      = dst->ne[2] * dst->ne[3];
        const uint32_t n_hvx_toks      = MIN(n_hvx, total_toks);
        const size_t   vtcm_slot_bytes = hex_align_up(row_bytes, VLEN);
        if (total_toks > 0u && (size_t) n_hvx_toks * 2u * vtcm_slot_bytes <= octx->ctx->vtcm_size) {
            rctx.total_toks      = total_toks;
            rctx.toks_per_hvx    = (total_toks + n_hvx_toks - 1u) / n_hvx_toks;
            rctx.row_bytes       = row_bytes;
            rctx.vtcm_slot_bytes = vtcm_slot_bytes;
            work_queue_run(octx->ctx->hvx_queue, repeat_row_dim1_dma_per_hvx, &rctx, n_hvx_toks);
            return HTP_STATUS_OK;
        }
    }

    work_queue_run(octx->ctx->hvx_queue, repeat_job_per_hvx, &rctx, n_hvx);

    return HTP_STATUS_OK;
}
