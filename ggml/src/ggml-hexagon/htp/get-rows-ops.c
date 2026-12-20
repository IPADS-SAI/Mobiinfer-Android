#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-but-set-variable"

#include <HAP_farf.h>
#include <HAP_perf.h>

#include <math.h>
#include <stdatomic.h>
#include <string.h>

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "hex-common.h"
#include "dma-queue.h"
#include "htp-ctx.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "hvx-utils.h"
#include "hvx-quant.h"
#include "get-rows-ops.h"
#include "work-queue.h"

struct get_rows_context;

typedef uint32_t (*get_rows_read_index_fn_t)(const void * src1, uint32_t idx, int idx_type);
typedef void (*get_rows_flat_compute_fn_t)(float * dst_spad, const void * src_spad, uint32_t cur_elems);
typedef void (*get_rows_tiled_compute_fn_t)(float * dst_spad, const uint8_t * src_spad, uint32_t n_k_tiles, uint32_t tile_stride, uint32_t row);

struct get_rows_context {
    struct htp_ops_context * octx;
    const struct htp_get_rows_kernel_params * kparams;
    struct htp_get_rows_vtcm_layout vtcm_layout;
    uint8_t    * vtcm_base;
    const void * src1_data;
    get_rows_read_index_fn_t    read_index;
    get_rows_flat_compute_fn_t  compute_flat;
    get_rows_tiled_compute_fn_t compute_tiled;
    uint32_t task_start;
    uint32_t tasks;
    uint32_t tasks_per_hvx;
    uint32_t tile_size;
    uint32_t tile_stride;
    uint32_t src0_row_size;
    uint32_t dst_row_size;
    int idx_type;
    atomic_uint oob_flag;
};

#define get_rows_preamble                      \
    const uint32_t ne00 = octx->src[0]->ne[0]; \
    const uint32_t ne01 = octx->src[0]->ne[1]; \
    const uint32_t ne02 = octx->src[0]->ne[2]; \
    const uint32_t ne03 = octx->src[0]->ne[3]; \
                                               \
    const uint32_t ne10 = octx->src[1]->ne[0]; \
    const uint32_t ne11 = octx->src[1]->ne[1]; \
    const uint32_t ne12 = octx->src[1]->ne[2]; \
    const uint32_t ne13 = octx->src[1]->ne[3]; \
                                               \
    const uint32_t ne0 = octx->dst->ne[0];     \
    const uint32_t ne1 = octx->dst->ne[1];     \
    const uint32_t ne2 = octx->dst->ne[2];     \
    const uint32_t ne3 = octx->dst->ne[3];     \
                                               \
    const uint32_t nb01 = octx->src[0]->nb[1]; \
    const uint32_t nb02 = octx->src[0]->nb[2]; \
    const uint32_t nb03 = octx->src[0]->nb[3]; \
                                               \
    const uint32_t nb10 = octx->src[1]->nb[0]; \
    const uint32_t nb11 = octx->src[1]->nb[1]; \
    const uint32_t nb12 = octx->src[1]->nb[2]; \
                                               \
    const uint32_t nb1 = octx->dst->nb[1];     \
    const uint32_t nb2 = octx->dst->nb[2];     \
    const uint32_t nb3 = octx->dst->nb[3];     \
                                               \
    const uint32_t nr = ne10 * ne11 * ne12;

static uint32_t get_rows_read_index_ddr(
    const void * src1,
    uint32_t idx,
    int idx_type
) {
    const uint32_t off = idx * ((idx_type == HTP_TYPE_I64) ? sizeof(int64_t) : sizeof(int32_t));
    return *(const uint32_t *) ((const uint8_t *) src1 + off);
}

static __attribute__((noinline)) uint32_t get_rows_read_index_vtcm(
    const void * src1,
    uint32_t idx,
    int idx_type
) {
    const uint32_t off = idx * ((idx_type == HTP_TYPE_I64) ? sizeof(int64_t) : sizeof(int32_t));
    const HVX_Vector v = hvx_vmem((const uint8_t *) src1 + off); // off & ~127u in HW
    // vextract is normally slow, but here it avoids an HVX->L2 store and L1D miss
    return (uint32_t) Q6_R_vextract_VR(v, off);
}

static void get_rows_thread_sametype(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct get_rows_context * grctx = (struct get_rows_context *) data;
    struct htp_ops_context * octx = grctx->octx;
    const struct htp_get_rows_kernel_params * kparams = grctx->kparams;
    get_rows_preamble;

    const uint32_t dr  = grctx->tasks_per_hvx;
    const uint32_t ir0 = grctx->task_start + dr * ith;
    if (ir0 >= grctx->task_start + grctx->tasks) {
        return;
    }
    const uint32_t ir1 = MIN(ir0 + dr, grctx->task_start + grctx->tasks);
    const uint32_t row_size_bytes = grctx->src0_row_size;
    dma_queue * dma_q = th->dma_q;

    for (uint32_t i = ir0; i < ir1; ++i) {
        const uint32_t i12 = fastdiv(i, &kparams->div_ne10_ne11);
        const uint32_t rem = i - i12 * ne11 * ne10;
        const uint32_t i11 = fastdiv(rem, &kparams->div_ne10);
        const uint32_t i10 = rem - i11 * ne10;

        const uint32_t i01 = grctx->read_index(grctx->src1_data, i, grctx->idx_type);
        if (__builtin_expect(i01 >= ne01, 0)) {
            atomic_store_explicit(&grctx->oob_flag, 1u, memory_order_relaxed);
            break;
        }
        assert(i01 < ne01);

        const uint32_t q02 = fastdiv(i11, &kparams->div_ne02);
        const uint32_t i02 = i11 - q02 * ne02;
        const uint32_t q03 = fastdiv(i12, &kparams->div_ne03);
        const uint32_t i03 = i12 - q03 * ne03;

        const dma_addr_t src0_data = octx->src[0]->data + i01*nb01 + i02*nb02 + i03*nb03;
        const dma_addr_t dst_data  = octx->dst->data    + i10*nb1  + i11*nb2  + i12*nb3;

        while (!dma_queue_push(dma_q, dma_make_data(dst_data, src0_data), nb1, nb01, row_size_bytes, 1)) {
            dma_queue_pop(dma_q);
        }
    }
    dma_queue_flush(dma_q);
}

#ifndef DMA_MAX_2D_ROW_SIZE
#define DMA_MAX_2D_ROW_SIZE DMA_MAX_2D_STRIDE
#endif

struct get_rows_bulk4_context {
    struct htp_ops_context * octx;
    uint8_t * vtcm_table;    // non-NULL iff shared table (ne02 == 1)
    uint8_t * vtcm_threads;
    uint32_t  ne00;
    uint32_t  ne01;
    uint32_t  ne10;
    uint32_t  ne11;
    uint32_t  s0_row_bytes;
    uint32_t  s1_row_bytes;
    uint32_t  dst_row_bytes;
    size_t    s0_slot_bytes;
    size_t    s1_slot_bytes;
    size_t    dst_slot_bytes;
    size_t    hvx_stride_bytes;
    bool      is_i64;
    atomic_uint oob_flag;
};

static void get_rows_thread_bulk4(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct get_rows_bulk4_context * bctx = (struct get_rows_bulk4_context *) data;
    struct htp_ops_context        * octx = bctx->octx;

    const uint32_t ne00 = bctx->ne00;
    const uint32_t ne01 = bctx->ne01;
    const uint32_t ne10 = bctx->ne10;
    const uint32_t ne11 = bctx->ne11;

    const uint32_t r_per_hvx = (ne11 + nth - 1u) / nth;
    const uint32_t r0 = r_per_hvx * ith;
    if (r0 >= ne11) {
        return;
    }
    const uint32_t r1 = MIN(r0 + r_per_hvx, ne11);
    const uint32_t nrows = r1 - r0;

    dma_queue * dma_q = th->dma_q;
    const bool shared = (bctx->vtcm_table != NULL);
    const bool is_i64 = bctx->is_i64;

    uint8_t * hbase = bctx->vtcm_threads + (size_t) ith * bctx->hvx_stride_bytes;
    uint8_t * v_s1[2]  = { hbase, hbase + bctx->s1_slot_bytes };
    uint8_t * v_dst[2] = {
        hbase + 2 * bctx->s1_slot_bytes,
        hbase + 2 * bctx->s1_slot_bytes + bctx->dst_slot_bytes
    };
    uint8_t * v_s0[2] = {
        shared ? NULL : (hbase + 2 * bctx->s1_slot_bytes + 2 * bctx->dst_slot_bytes),
        shared ? NULL : (hbase + 2 * bctx->s1_slot_bytes + 2 * bctx->dst_slot_bytes + bctx->s0_slot_bytes)
    };

    const dma_addr_t src0_base = octx->src[0]->data;
    const dma_addr_t src1_base = octx->src[1]->data;
    const dma_addr_t dst_base  = octx->dst->data;

    // Prologue: prefetch up to 2 rows (FIFO order: [s0,] s1 per row)
    for (uint32_t p = 0; p < nrows && p < 2u; ++p) {
        const uint32_t r = r0 + p;
        if (!shared) {
            dma_queue_push(dma_q, dma_make_data(v_s0[p], src0_base + (uint64_t) r * bctx->s0_row_bytes),
                           bctx->s0_slot_bytes, bctx->s0_row_bytes, bctx->s0_row_bytes, 1);
        }
        dma_queue_push(dma_q, dma_make_data(v_s1[p], src1_base + (uint64_t) r * bctx->s1_row_bytes),
                       bctx->s1_slot_bytes, bctx->s1_row_bytes, bctx->s1_row_bytes, 1);
    }

    for (uint32_t k = 0; k < nrows; ++k) {
        const uint32_t s = k & 1u;
        const uint32_t r = r0 + k;

        if (k >= 2u) {
            dma_queue_pop(dma_q); // drain W_{k-2}, freeing v_dst[s]
        }
        if (!shared) {
            dma_queue_pop(dma_q); // v_s0[s]
        }
        dma_queue_pop(dma_q);     // v_s1[s]

        const uint32_t * restrict src_u = (const uint32_t *) (shared ? bctx->vtcm_table : v_s0[s]);
        uint32_t * restrict       dst_u = (uint32_t *) v_dst[s];
        const uint8_t * restrict  idx_b = v_s1[s];
        bool oob = false;

        if (!is_i64) {
            const uint32_t * restrict idx_u = (const uint32_t *) idx_b;
            if (ne00 == 1u) {
                for (uint32_t i = 0; i < ne10; ++i) {
                    const uint32_t row = idx_u[i];
                    if (__builtin_expect(row >= ne01, 0)) { oob = true; break; }
                    dst_u[i] = src_u[row];
                }
            } else if (ne00 == 4u) {
                for (uint32_t i = 0; i < ne10; ++i) {
                    const uint32_t row = idx_u[i];
                    if (__builtin_expect(row >= ne01, 0)) { oob = true; break; }
                    const uint32_t * restrict sp = src_u + (size_t) row * 4u;
                    uint32_t * restrict       dp = dst_u + (size_t) i * 4u;
                    dp[0] = sp[0];
                    dp[1] = sp[1];
                    dp[2] = sp[2];
                    dp[3] = sp[3];
                }
            } else {
                for (uint32_t i = 0; i < ne10; ++i) {
                    const uint32_t row = idx_u[i];
                    if (__builtin_expect(row >= ne01, 0)) { oob = true; break; }
                    const uint32_t * restrict sp = src_u + (size_t) row * ne00;
                    uint32_t * restrict       dp = dst_u + (size_t) i * ne00;
                    for (uint32_t e = 0; e < ne00; ++e) {
                        dp[e] = sp[e];
                    }
                }
            }
        } else {
            const uint64_t * restrict idx_u = (const uint64_t *) idx_b;
            for (uint32_t i = 0; i < ne10; ++i) {
                const uint64_t row = idx_u[i];
                if (__builtin_expect(row >= (uint64_t) ne01, 0)) { oob = true; break; }
                const uint32_t * restrict sp = src_u + (size_t) row * ne00;
                uint32_t * restrict       dp = dst_u + (size_t) i * ne00;
                for (uint32_t e = 0; e < ne00; ++e) {
                    dp[e] = sp[e];
                }
            }
        }

        if (__builtin_expect(oob, 0)) {
            atomic_store_explicit(&bctx->oob_flag, 1u, memory_order_relaxed);
            break;
        }

        dma_queue_push(dma_q, dma_make_data(dst_base + (uint64_t) r * bctx->dst_row_bytes, v_dst[s]),
                       bctx->dst_row_bytes, bctx->dst_slot_bytes, bctx->dst_row_bytes, 1);

        if (k + 2u < nrows) {
            const uint32_t pr = r0 + k + 2u;
            if (!shared) {
                dma_queue_push(dma_q, dma_make_data(v_s0[s], src0_base + (uint64_t) pr * bctx->s0_row_bytes),
                               bctx->s0_slot_bytes, bctx->s0_row_bytes, bctx->s0_row_bytes, 1);
            }
            dma_queue_push(dma_q, dma_make_data(v_s1[s], src1_base + (uint64_t) pr * bctx->s1_row_bytes),
                           bctx->s1_slot_bytes, bctx->s1_row_bytes, bctx->s1_row_bytes, 1);
        }
    }

    dma_queue_flush(dma_q);
}



struct get_rows_flat_task {
    dma_addr_t src0_data;
    dma_addr_t dst_data;
};

static inline struct get_rows_flat_task get_rows_flat_calc_task(
    const struct htp_ops_context * octx,
    struct get_rows_context * grctx,
    uint32_t i,
    bool need_src0
) {
    const struct htp_get_rows_kernel_params * kparams = grctx->kparams;
    get_rows_preamble;

    const uint32_t i12 = fastdiv(i, &kparams->div_ne10_ne11);
    const uint32_t rem = i - i12 * ne11 * ne10;
    const uint32_t i11 = fastdiv(rem, &kparams->div_ne10);
    const uint32_t i10 = rem - i11 * ne10;

    struct get_rows_flat_task task;
    task.src0_data = 0;
    task.dst_data  = octx->dst->data + i10*nb1 + i11*nb2 + i12*nb3;

    if (need_src0) {
        uint32_t i01 = grctx->read_index(grctx->src1_data, i, grctx->idx_type);
        if (__builtin_expect(i01 >= ne01, 0)) {
            atomic_store_explicit(&grctx->oob_flag, 1u, memory_order_relaxed);
            i01 = 0;
        }
        assert(i01 < ne01);

        const uint32_t q02 = fastdiv(i11, &kparams->div_ne02);
        const uint32_t i02 = i11 - q02 * ne02;
        const uint32_t q03 = fastdiv(i12, &kparams->div_ne03);
        const uint32_t i03 = i12 - q03 * ne03;

        task.src0_data = octx->src[0]->data + i01*nb01 + i02*nb02 + i03*nb03;
    }

    return task;
}

static void get_rows_thread_flat(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct get_rows_context * grctx = (struct get_rows_context *) data;
    struct htp_ops_context * octx = grctx->octx;
    get_rows_preamble;

    const uint32_t dr  = grctx->tasks_per_hvx;
    const uint32_t ir0 = grctx->task_start + dr * ith;
    if (ir0 >= grctx->task_start + grctx->tasks) {
        return;
    }
    const uint32_t ir1 = MIN(ir0 + dr, grctx->task_start + grctx->tasks);

    dma_queue * dma_q = th->dma_q;
    struct htp_thread_trace * tr = th->trace;
    const struct htp_get_rows_vtcm_layout * vtcm_layout = &grctx->vtcm_layout;
    uint8_t * vtcm_src0 = VTCM_LAYOUT_PTR(uint8_t, grctx->vtcm_base, vtcm_layout->off_src0) + ith * vtcm_layout->src0_bytes_per_hvx;
    uint8_t * vtcm_dst  = VTCM_LAYOUT_PTR(uint8_t, grctx->vtcm_base, vtcm_layout->off_dst)  + ith * vtcm_layout->dst_bytes_per_hvx;
    const uint32_t src0_bytes = grctx->src0_row_size;
    const uint32_t dst_bytes  = grctx->dst_row_size;
    get_rows_flat_compute_fn_t compute = grctx->compute_flat;

    for (uint32_t step = 0, spad_idx = 0; step < ir1 - ir0 && spad_idx < 2; ++step, spad_idx++) {
        const uint32_t i = ir0 + step;
        struct get_rows_flat_task task = get_rows_flat_calc_task(octx, grctx, i, true);

        dma_queue_push(dma_q,
                       dma_make_data(octx->dst->data,
                                     vtcm_dst + spad_idx * vtcm_layout->dst_spad_half_size),
                       dst_bytes, vtcm_layout->dst_spad_half_size, dst_bytes, 0);
        dma_queue_push(dma_q,
                       dma_make_data(vtcm_src0 + spad_idx * vtcm_layout->src0_spad_half_size, task.src0_data),
                       vtcm_layout->src0_spad_half_size, src0_bytes, src0_bytes, 1);
    }

    for (uint32_t step = 0; step < ir1 - ir0; ++step) {
        const uint32_t i = ir0 + step;
        void * dst_spad = (void *) dma_queue_pop(dma_q).src;
        void * src_spad = (void *) dma_queue_pop(dma_q).dst;

        struct get_rows_flat_task task = get_rows_flat_calc_task(octx, grctx, i, false);

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) i);
        compute((float *) dst_spad, src_spad, ne00);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) i);

        dma_queue_push(dma_q,
                       dma_make_data(task.dst_data, dst_spad),
                       dst_bytes, vtcm_layout->dst_spad_half_size, dst_bytes, 1);

        const uint32_t next_step = step + 2;
        if (next_step < ir1 - ir0) {
            const uint32_t pi = ir0 + next_step;
            struct get_rows_flat_task next_task = get_rows_flat_calc_task(octx, grctx, pi, true);
            dma_queue_push(dma_q,
                           dma_make_data(src_spad, next_task.src0_data),
                           vtcm_layout->src0_spad_half_size, src0_bytes, src0_bytes, 1);
        }
    }

    dma_queue_flush(dma_q);
}



struct get_rows_tiled_task {
    dma_addr_t tile_src_base;
    dma_addr_t dst_data;
    uint32_t   row;
};

static inline struct get_rows_tiled_task get_rows_tiled_calc_task(
    const struct htp_ops_context * octx,
    struct get_rows_context * grctx,
    uint32_t i,
    uint32_t n_k_tiles,
    uint32_t tile_size
) {
    const struct htp_get_rows_kernel_params * kparams = grctx->kparams;
    get_rows_preamble;

    const uint32_t i12 = fastdiv(i, &kparams->div_ne10_ne11);
    const uint32_t rem = i - i12 * ne11 * ne10;
    const uint32_t i11 = fastdiv(rem, &kparams->div_ne10);
    const uint32_t i10 = rem - i11 * ne10;
    uint32_t i01 = grctx->read_index(grctx->src1_data, i, grctx->idx_type);
    if (__builtin_expect(i01 >= ne01, 0)) {
        atomic_store_explicit(&grctx->oob_flag, 1u, memory_order_relaxed);
        i01 = 0;
    }
    assert(i01 < ne01);

    const uint32_t q02 = fastdiv(i11, &kparams->div_ne02);
    const uint32_t i02 = i11 - q02 * ne02;
    const uint32_t q03 = fastdiv(i12, &kparams->div_ne03);
    const uint32_t i03 = i12 - q03 * ne03;
    const uint32_t column_tile = i01 / HTP_TENSOR_TILE_N_ROWS;
    const uint32_t row = i01 % HTP_TENSOR_TILE_N_ROWS;
    const dma_addr_t matrix = octx->src[0]->data + i02*nb02 + i03*nb03;

    struct get_rows_tiled_task task;
    task.tile_src_base = matrix + (column_tile * n_k_tiles) * tile_size;
    task.dst_data      = octx->dst->data + i10*nb1 + i11*nb2 + i12*nb3;
    task.row           = row;
    return task;
}

static void get_rows_thread_tiled(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct get_rows_context * grctx = (struct get_rows_context *) data;
    struct htp_ops_context * octx = grctx->octx;
    get_rows_preamble;

    const uint32_t dr  = grctx->tasks_per_hvx;
    const uint32_t ir0 = grctx->task_start + dr * ith;
    if (ir0 >= grctx->task_start + grctx->tasks) {
        return;
    }

    const uint32_t ir1 = MIN(ir0 + dr, grctx->task_start + grctx->tasks);
    const uint32_t tile_k    = htp_tensor_get_tile_k(octx->src[0]->type);
    const uint32_t n_k_tiles = (ne00 + tile_k - 1) / tile_k;
    const struct htp_get_rows_vtcm_layout * vtcm_layout = &grctx->vtcm_layout;
    uint8_t * src_spad_base = VTCM_LAYOUT_PTR(uint8_t, grctx->vtcm_base, vtcm_layout->off_src0) + ith * vtcm_layout->src0_bytes_per_hvx;
    uint8_t * dst_spad_base = VTCM_LAYOUT_PTR(uint8_t, grctx->vtcm_base, vtcm_layout->off_dst)  + ith * vtcm_layout->dst_bytes_per_hvx;
    dma_queue * dma_q = th->dma_q;
    struct htp_thread_trace * tr = th->trace;

    const uint32_t tile_size   = grctx->tile_size;
    const uint32_t tile_stride = grctx->tile_stride;
    const uint32_t dst_bytes   = grctx->dst_row_size;
    get_rows_tiled_compute_fn_t compute_tiled = grctx->compute_tiled;

    for (uint32_t step = 0, spad_idx = 0; step < ir1 - ir0 && spad_idx < 2; ++step, ++spad_idx) {
        const uint32_t i = ir0 + step;
        struct get_rows_tiled_task task = get_rows_tiled_calc_task(octx, grctx, i, n_k_tiles, tile_size);

        // Dummy writeback to prime the queue with dst descriptor
        dma_queue_push(dma_q,
                       dma_make_data(task.dst_data, dst_spad_base + spad_idx * vtcm_layout->dst_spad_half_size),
                       dst_bytes, vtcm_layout->dst_spad_half_size, dst_bytes, 0);

        // Prefetch row tiles
        dma_queue_push(dma_q,
                       dma_make_data(src_spad_base + spad_idx * vtcm_layout->src0_spad_half_size, task.tile_src_base),
                       tile_stride, tile_size, tile_size, n_k_tiles);
    }

    for (uint32_t step = 0; step < ir1 - ir0; ++step) {
        const uint32_t i = ir0 + step;
        float * dst_spad   = (float *) dma_queue_pop(dma_q).src;
        uint8_t * src_spad = (uint8_t *) dma_queue_pop(dma_q).dst;

        struct get_rows_tiled_task task = get_rows_tiled_calc_task(octx, grctx, i, n_k_tiles, tile_size);

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) i);
        compute_tiled(dst_spad, src_spad, n_k_tiles, tile_stride, task.row);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) i);

        // Real writeback of dst_spad
        dma_queue_push(dma_q,
                       dma_make_data(task.dst_data, dst_spad),
                       dst_bytes, vtcm_layout->dst_spad_half_size, dst_bytes, 1);

        const uint32_t next_step = step + 2;
        if (next_step < ir1 - ir0) {
            const uint32_t ni = ir0 + next_step;
            struct get_rows_tiled_task next_task = get_rows_tiled_calc_task(octx, grctx, ni, n_k_tiles, tile_size);
            dma_queue_push(dma_q,
                           dma_make_data(src_spad, next_task.tile_src_base),
                           tile_stride, tile_size, tile_size, n_k_tiles);
        }
    }

    dma_queue_flush(dma_q);
}

static __attribute__((noinline)) void get_rows_dma_src1(
    struct htp_ops_context * octx,
    uint8_t * vtcm_src1,
    uint32_t elem_size
) {
    const uint32_t ne10 = octx->src[1]->ne[0];
    const uint32_t ne11 = octx->src[1]->ne[1];
    const uint32_t ne12 = octx->src[1]->ne[2];
    const uint32_t ne13 = octx->src[1]->ne[3];
    const uint32_t nb11 = octx->src[1]->nb[1];
    const uint32_t nb12 = octx->src[1]->nb[2];
    const uint32_t nb13 = octx->src[1]->nb[3];

    dma_queue * dma_q = octx->ctx->dma[0];
    uint8_t * cur_dst = vtcm_src1;
    for (uint32_t i13 = 0; i13 < ne13; ++i13) {
        for (uint32_t i12 = 0; i12 < ne12; ++i12) {
            const dma_addr_t src_plane = octx->src[1]->data + i12 * nb12 + i13 * nb13;
            while (!dma_queue_push(dma_q, dma_make_data(cur_dst, src_plane),
                                   ne10 * elem_size, nb11, ne10 * elem_size, ne11)) {
                dma_queue_pop(dma_q);
            }
            cur_dst += ne10 * ne11 * elem_size;
        }
    }
    dma_queue_flush(dma_q);
}

#if __HVX_ARCH__ < 79
#define GET_ROWS_ADD_F32(a, b) Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a, b))
#define GET_ROWS_MUL_F32(a, b) Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a, b))
#else
#define GET_ROWS_ADD_F32(a, b) Q6_Vsf_vadd_VsfVsf(a, b)
#define GET_ROWS_MUL_F32(a, b) Q6_Vsf_vmpy_VsfVsf(a, b)
#endif

static inline HVX_Vector get_rows_add_f32_inf_safe(HVX_Vector a, HVX_Vector b) {
#if __HVX_ARCH__ >= 79
    return Q6_Vsf_vadd_VsfVsf(a, b);
#else
    const HVX_Vector     zero  = Q6_V_vzero();
    const HVX_Vector     ninf  = Q6_V_vsplat_R(0xFF800000);
    const HVX_Vector     pinf  = Q6_V_vsplat_R(0x7F800000);
    const HVX_Vector     qnan  = Q6_V_vsplat_R(0x7FC00000);
    const HVX_VectorPred a_ni  = Q6_Q_vcmp_eq_VwVw(a, ninf);
    const HVX_VectorPred b_ni  = Q6_Q_vcmp_eq_VwVw(b, ninf);
    const HVX_VectorPred a_pi  = Q6_Q_vcmp_eq_VwVw(a, pinf);
    const HVX_VectorPred b_pi  = Q6_Q_vcmp_eq_VwVw(b, pinf);
    const HVX_Vector     a_fin = Q6_V_vmux_QVV(Q6_Q_or_QQ(a_ni, a_pi), zero, a);
    const HVX_Vector     b_fin = Q6_V_vmux_QVV(Q6_Q_or_QQ(b_ni, b_pi), zero, b);
    HVX_Vector           sum   = GET_ROWS_ADD_F32(a_fin, b_fin);
    const HVX_VectorPred has_n = Q6_Q_or_QQ(a_ni, b_ni);
    const HVX_VectorPred has_p = Q6_Q_or_QQ(a_pi, b_pi);
    sum = Q6_V_vmux_QVV(has_p, pinf, sum);
    sum = Q6_V_vmux_QVV(has_n, ninf, sum);
    sum = Q6_V_vmux_QVV(Q6_Q_and_QQ(has_n, has_p), qnan, sum);
    return sum;
#endif
}

static __attribute__((noinline)) void hvx_mean_pool_copy_f32(float * restrict dst, const float * restrict src, uint32_t n) {
    HVX_Vector * restrict       vd   = (HVX_Vector *) dst;
    const HVX_Vector * restrict vs   = (const HVX_Vector *) src;
    const uint32_t              nvec = n / VLEN_FP32;
    for (uint32_t i = 0; i < nvec; ++i) {
        vd[i] = vs[i];
    }
    for (uint32_t i = nvec * VLEN_FP32; i < n; ++i) {
        dst[i] = src[i];
    }
}

static __attribute__((noinline)) void hvx_mean_pool_acc_f32(float * restrict dst, const float * restrict src, uint32_t n) {
    HVX_Vector * restrict       vd   = (HVX_Vector *) dst;
    const HVX_Vector * restrict vs   = (const HVX_Vector *) src;
    const uint32_t              nvec = n / VLEN_FP32;
    for (uint32_t i = 0; i < nvec; ++i) {
        vd[i] = GET_ROWS_ADD_F32(vd[i], vs[i]);
    }
    for (uint32_t i = nvec * VLEN_FP32; i < n; ++i) {
        dst[i] += src[i];
    }
}

static __attribute__((noinline)) void hvx_mean_pool_scale_f32(float * restrict dst, float scale, uint32_t n) {
    HVX_Vector * restrict vd     = (HVX_Vector *) dst;
    const HVX_Vector      vscale = hvx_vec_splat_f32(scale);
    const uint32_t        nvec   = n / VLEN_FP32;
    for (uint32_t i = 0; i < nvec; ++i) {
        vd[i] = GET_ROWS_MUL_F32(vd[i], vscale);
    }
    for (uint32_t i = nvec * VLEN_FP32; i < n; ++i) {
        dst[i] *= scale;
    }
}

static const int32_t g_expand_lane_iota[32] __attribute__((aligned(128))) = {
     0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15,
    16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
};

// Pure-HVX unsigned OOB check + in-place byte-offset conversion (idx << 2) in VTCM.
// Zeroes tail lanes up to a 64-element multiple so subsequent Q6_vgather_ARMVw
// never touches out-of-bounds memory even on partial chunks. Returns non-zero on OOB.
static __attribute__((noinline)) uint32_t hvx_expand_prepare_idx_offsets(
    uint32_t * restrict idx_vtcm,
    uint32_t n,
    uint32_t n_blk) {
    HVX_Vector * restrict vidx   = (HVX_Vector *) idx_vtcm;
    const HVX_Vector      v_nblk = Q6_V_vsplat_R(n_blk);
    const HVX_Vector      v_zero = Q6_V_vzero();
    const HVX_Vector      v_one  = Q6_V_vsplat_R(1);
    HVX_Vector            v_oob  = Q6_V_vzero();

    const uint32_t nvec = n / VLEN_FP32;
    const uint32_t rem  = n - nvec * VLEN_FP32;

    for (uint32_t i = 0; i < nvec; ++i) {
        const HVX_Vector     v         = vidx[i];
        const HVX_VectorPred in_bounds = Q6_Q_vcmp_gt_VuwVuw(v_nblk, v);
        v_oob   = Q6_V_vor_VV(v_oob, Q6_V_vmux_QVV(in_bounds, v_zero, v_one));
        vidx[i] = Q6_Vw_vasl_VwR(Q6_V_vmux_QVV(in_bounds, v, v_zero), 2);
    }

    uint32_t written_vecs = nvec;
    if (rem > 0u) {
        const HVX_Vector     v_lane    = *(const HVX_Vector *) g_expand_lane_iota;
        const HVX_VectorPred active    = Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R((int32_t) rem), v_lane);
        const HVX_Vector     v         = Q6_V_vmux_QVV(active, vidx[nvec], v_zero);
        const HVX_VectorPred in_bounds = Q6_Q_vcmp_gt_VuwVuw(v_nblk, v);
        v_oob      = Q6_V_vor_VV(v_oob, Q6_V_vmux_QVV(in_bounds, v_zero, v_one));
        vidx[nvec] = Q6_Vw_vasl_VwR(Q6_V_vmux_QVV(in_bounds, v, v_zero), 2);
        written_vecs++;
    }
    if (written_vecs & 1u) {
        vidx[written_vecs] = v_zero;
    }

    // Horizontal OR across 32 lanes without scalar VTCM reads
    v_oob = Q6_V_vor_VV(v_oob, Q6_V_vror_VR(v_oob, 64));
    v_oob = Q6_V_vor_VV(v_oob, Q6_V_vror_VR(v_oob, 32));
    v_oob = Q6_V_vor_VV(v_oob, Q6_V_vror_VR(v_oob, 16));
    v_oob = Q6_V_vor_VV(v_oob, Q6_V_vror_VR(v_oob,  8));
    v_oob = Q6_V_vor_VV(v_oob, Q6_V_vror_VR(v_oob,  4));
    return (uint32_t) Q6_R_vextract_VR(v_oob, 0);
}

static __attribute__((noinline)) void hvx_expand_gather_add_f32(
    float * restrict dst,
    const float * restrict score_vtcm,
    uint32_t score_mu,
    const uint32_t * restrict off_vtcm,
    const float * restrict mask,
    HVX_Vector * restrict gath_tmp,
    uint32_t n) {
    HVX_Vector * restrict       vd   = (HVX_Vector *) dst;
    const HVX_Vector * restrict voff = (const HVX_Vector *) off_vtcm;
    const HVX_Vector * restrict vm   = (const HVX_Vector *) mask;
    const uint32_t              nvec = (n + VLEN_FP32 - 1u) / VLEN_FP32;
    if (nvec == 0u) {
        return;
    }

    Q6_vgather_ARMVw(gath_tmp + 0, (size_t) score_vtcm, score_mu, voff[0]);
    if (nvec > 1u) {
        Q6_vgather_ARMVw(gath_tmp + 1, (size_t) score_vtcm, score_mu, voff[1]);
    }

    for (uint32_t i = 0; i < nvec; i += 2u) {
        const uint32_t cur      = (i & 2u);
        const uint32_t nxt      = cur ^ 2u;
        const bool     has_cur1 = (i + 1u < nvec);
        if (i + 2u < nvec) {
            Q6_vgather_ARMVw(gath_tmp + nxt + 0, (size_t) score_vtcm, score_mu, voff[i + 2u]);
            if (i + 3u < nvec) {
                Q6_vgather_ARMVw(gath_tmp + nxt + 1, (size_t) score_vtcm, score_mu, voff[i + 3u]);
            }
        }
        hvx_gather_sync(gath_tmp + cur + (has_cur1 ? 1u : 0u));
        vd[i] = get_rows_add_f32_inf_safe(gath_tmp[cur + 0], vm[i]);
        if (has_cur1) {
            vd[i + 1u] = get_rows_add_f32_inf_safe(gath_tmp[cur + 1], vm[i + 1u]);
        }
    }
}

static __attribute__((noinline)) void hvx_expand_gather_add_f16(
    float * restrict dst,
    const float * restrict score_vtcm,
    uint32_t score_mu,
    const uint32_t * restrict off_vtcm,
    const __fp16 * restrict mask,
    HVX_Vector * restrict gath_tmp,
    uint32_t n) {
    HVX_Vector * restrict       vd     = (HVX_Vector *) dst;
    const HVX_Vector * restrict voff   = (const HVX_Vector *) off_vtcm;
    const HVX_Vector * restrict vm     = (const HVX_Vector *) mask;
    const uint32_t              nvec64 = (n + VLEN_FP16 - 1u) / VLEN_FP16;
    if (nvec64 == 0u) {
        return;
    }

#if __HVX_ARCH__ < 79
    const HVX_Vector zero   = Q6_V_vzero();
    const HVX_Vector ninf   = Q6_V_vsplat_R(0xFF800000);
    const HVX_Vector pinf   = Q6_V_vsplat_R(0x7F800000);
    const HVX_Vector h_ninf = Q6_Vh_vsplat_R(0xFC00);
    const HVX_Vector h_pinf = Q6_Vh_vsplat_R(0x7C00);
    const HVX_Vector h_one  = Q6_Vh_vsplat_R(0x3C00);
#endif

    Q6_vgather_ARMVw(gath_tmp + 0, (size_t) score_vtcm, score_mu, voff[0]);
    Q6_vgather_ARMVw(gath_tmp + 1, (size_t) score_vtcm, score_mu, voff[1]);

    for (uint32_t i = 0; i < nvec64; ++i) {
        const uint32_t cur = (i & 1u) * 2u;
        const uint32_t nxt = cur ^ 2u;
        if (i + 1u < nvec64) {
            Q6_vgather_ARMVw(gath_tmp + nxt + 0, (size_t) score_vtcm, score_mu, voff[2u * (i + 1u) + 0u]);
            Q6_vgather_ARMVw(gath_tmp + nxt + 1, (size_t) score_vtcm, score_mu, voff[2u * (i + 1u) + 1u]);
        }

        const HVX_Vector m_f16 = vm[i];
#if __HVX_ARCH__ >= 79
        const HVX_VectorPair mp = hvx_vec_f16_to_f32(m_f16);
        const HVX_Vector     m0 = Q6_V_lo_W(mp);
        const HVX_Vector     m1 = Q6_V_hi_W(mp);
#else
        const HVX_VectorPred is_n16 = Q6_Q_vcmp_eq_VhVh(m_f16, h_ninf);
        const HVX_VectorPred is_p16 = Q6_Q_vcmp_eq_VhVh(m_f16, h_pinf);
        const HVX_Vector     m_fin  = Q6_V_vmux_QVV(Q6_Q_or_QQ(is_n16, is_p16), zero, m_f16);
        const HVX_VectorPair mp     = hvx_vec_f16_to_f32(m_fin);
        const HVX_VectorPair fn_p   = hvx_vec_f16_to_f32(Q6_V_vmux_QVV(is_n16, h_one, zero));
        const HVX_VectorPair fp_p   = hvx_vec_f16_to_f32(Q6_V_vmux_QVV(is_p16, h_one, zero));
        const HVX_Vector     m0     = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(Q6_V_lo_W(fn_p), zero), ninf,
                                      Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(Q6_V_lo_W(fp_p), zero), pinf, Q6_V_lo_W(mp)));
        const HVX_Vector     m1     = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(Q6_V_hi_W(fn_p), zero), ninf,
                                      Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(Q6_V_hi_W(fp_p), zero), pinf, Q6_V_hi_W(mp)));
#endif
        hvx_gather_sync(gath_tmp + cur + 1);
        vd[2u * i + 0u] = get_rows_add_f32_inf_safe(gath_tmp[cur + 0], m0);
        vd[2u * i + 1u] = get_rows_add_f32_inf_safe(gath_tmp[cur + 1], m1);
    }
}

struct get_rows_mean_pool_context {
    struct htp_ops_context *                     octx;
    const struct htp_get_rows_kernel_params *    kparams;
    struct htp_get_rows_mean_pool_vtcm_layout    vtcm_layout;
    uint8_t *                                    vtcm_base;
    get_rows_flat_compute_fn_t                   dequant_fn;
    uint32_t                                     total_blocks;
    uint32_t                                     blocks_per_hvx;
    uint32_t                                     blocks_per_stream;
    uint32_t                                     src0_row_size;
    uint32_t                                     dst_row_size;
    int                                          idx_type;
    atomic_uint                                  oob_flag;
};

static void get_rows_thread_mean_pool(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct get_rows_mean_pool_context *       mpctx   = (struct get_rows_mean_pool_context *) data;
    struct htp_ops_context *                  octx    = mpctx->octx;
    const struct htp_get_rows_kernel_params * kparams = mpctx->kparams;
    const struct htp_tensor *                 src0    = octx->src[0];
    const struct htp_tensor *                 src1    = octx->src[1];
    const struct htp_tensor *                 dst     = octx->dst;

    const uint32_t b0 = mpctx->blocks_per_hvx * ith;
    if (b0 >= mpctx->total_blocks) {
        return;
    }
    const uint32_t b1 = MIN(b0 + mpctx->blocks_per_hvx, mpctx->total_blocks);

    const uint32_t ne00 = src0->ne[0];
    const uint32_t ne01 = src0->ne[1];
    const uint32_t ne02 = src0->ne[2];
    const uint32_t nb01 = src0->nb[1];
    const uint32_t nb02 = src0->nb[2];
    const uint32_t nb11 = src1->nb[1];
    const uint32_t nb1  = dst->nb[1];

    const uint32_t r              = kparams->pool_ratio;
    const float    scale          = kparams->pool_scale;
    const uint32_t n_blk_stream   = mpctx->blocks_per_stream;
    const uint32_t src0_row_size  = mpctx->src0_row_size;
    const uint32_t dst_row_size   = mpctx->dst_row_size;
    const bool     is_f32         = (src0->type == HTP_TYPE_F32);
    const bool     is_i64         = (mpctx->idx_type == HTP_TYPE_I64);
    const uint32_t idx_elem       = is_i64 ? sizeof(int64_t) : sizeof(int32_t);

    const struct htp_get_rows_mean_pool_vtcm_layout * L = &mpctx->vtcm_layout;
    uint8_t * const vtcm_idx  = VTCM_LAYOUT_PTR(uint8_t, mpctx->vtcm_base, L->off_idx)  + ith * L->idx_bytes_per_hvx;
    uint8_t * const vtcm_src0 = VTCM_LAYOUT_PTR(uint8_t, mpctx->vtcm_base, L->off_src0) + ith * L->src0_bytes_per_hvx;
    uint8_t * const vtcm_tmp  = VTCM_LAYOUT_PTR(uint8_t, mpctx->vtcm_base, L->off_tmp)  + ith * L->tmp_bytes_per_hvx;
    uint8_t * const vtcm_dst  = VTCM_LAYOUT_PTR(uint8_t, mpctx->vtcm_base, L->off_dst)  + ith * L->dst_bytes_per_hvx;

    dma_queue * dma_q = th->dma_q;
    struct htp_thread_trace * tr = th->trace;

    for (uint32_t cb0 = b0; cb0 < b1;) {
        const uint32_t i11      = fastdiv(cb0, &kparams->div_ne10);
        const uint32_t b_stream = cb0 - i11 * n_blk_stream;
        const uint32_t stream_end = (i11 + 1u) * n_blk_stream;
        const uint32_t cb1      = MIN(b1, MIN(cb0 + HTP_QSA_POOL_IDX_CHUNK, stream_end));
        const uint32_t n_chunk  = cb1 - cb0;

        const uint32_t q02 = fastdiv(i11, &kparams->div_ne02);
        const uint32_t i02 = i11 - q02 * ne02;
        const dma_addr_t src0_plane = src0->data + (size_t) i02 * nb02;
        const dma_addr_t idx_src    = src1->data + (size_t) i11 * nb11 + (size_t) b_stream * r * idx_elem;
        const uint32_t   idx_bytes  = n_chunk * r * idx_elem;

        dma_queue_push(dma_q, dma_make_data(vtcm_idx, idx_src), idx_bytes, idx_bytes, idx_bytes, 1);
        dma_queue_pop(dma_q);

        uint32_t out_inflight = 0;

        for (uint32_t bi = 0; bi < n_chunk; ++bi) {
            const uint32_t b = cb0 + bi;
            uint32_t rows[HTP_QSA_POOL_MAX_R];
            const uint8_t * idx_ptr = vtcm_idx + (size_t) bi * r * idx_elem;
            for (uint32_t m = 0; m < r; ++m) {
                const uint64_t raw = is_i64
                    ? *(const uint64_t *) (idx_ptr + (size_t) m * 8u)
                    : (uint64_t) *(const uint32_t *) (idx_ptr + (size_t) m * 4u);
                if (__builtin_expect(raw >= (uint64_t) ne01, 0)) {
                    atomic_store_explicit(&mpctx->oob_flag, 1u, memory_order_relaxed);
                    dma_queue_flush(dma_q);
                    return;
                }
                rows[m] = (uint32_t) raw;
            }

            const uint32_t dst_slot = bi & 1u;
            float * const  dst_spad = (float *) (vtcm_dst + dst_slot * L->dst_row_padded);

            // Push member 0 first so it overlaps with previous block's output DMA (strict FIFO order)
            dma_queue_push(dma_q,
                           dma_make_data(vtcm_src0, src0_plane + (size_t) rows[0] * nb01),
                           L->src0_row_padded, src0_row_size, src0_row_size, 1);
            if (out_inflight > 0) {
                dma_queue_pop(dma_q);
                out_inflight--;
            }

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) b);
            for (uint32_t m = 0; m < r; ++m) {
                const uint32_t cur_slot = m & 1u;
                if (m + 1u < r) {
                    const uint32_t nxt_slot = (m + 1u) & 1u;
                    dma_queue_push(dma_q,
                                   dma_make_data(vtcm_src0 + nxt_slot * L->src0_row_padded,
                                                 src0_plane + (size_t) rows[m + 1u] * nb01),
                                   L->src0_row_padded, src0_row_size, src0_row_size, 1);
                }
                dma_queue_pop(dma_q);
                uint8_t * const src_spad = vtcm_src0 + cur_slot * L->src0_row_padded;

                if (is_f32) {
                    if (m == 0) {
                        hvx_mean_pool_copy_f32(dst_spad, (const float *) src_spad, ne00);
                    } else {
                        hvx_mean_pool_acc_f32(dst_spad, (const float *) src_spad, ne00);
                    }
                } else {
                    if (m == 0) {
                        mpctx->dequant_fn(dst_spad, src_spad, ne00);
                    } else {
                        mpctx->dequant_fn((float *) vtcm_tmp, src_spad, ne00);
                        hvx_mean_pool_acc_f32(dst_spad, (const float *) vtcm_tmp, ne00);
                    }
                }
            }
            if (scale != 1.0f) {
                hvx_mean_pool_scale_f32(dst_spad, scale, ne00);
            }
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) b);

            const dma_addr_t dst_addr = dst->data + (size_t) b * nb1;
            dma_queue_push(dma_q, dma_make_data(dst_addr, dst_spad),
                           dst_row_size, L->dst_row_padded, dst_row_size, 1);
            out_inflight++;
        }

        while (out_inflight > 0) {
            dma_queue_pop(dma_q);
            out_inflight--;
        }

        cb0 = cb1;
    }
    (void) nth;
}

static int op_get_rows_mean_pool(struct htp_ops_context * octx, const struct htp_get_rows_kernel_params * kparams) {
    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * src1 = octx->src[1];
    const struct htp_tensor * dst  = octx->dst;

    if (!src0 || !src1 || !dst || dst->type != HTP_TYPE_F32) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (htp_tensor_is_tiled(src0)) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (src1->type != HTP_TYPE_I32 && src1->type != HTP_TYPE_I64) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (octx->ctx->mdev.count > 1) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const uint32_t ne00 = src0->ne[0];
    const uint32_t r    = kparams->pool_ratio;
    if (ne00 == 0 || src0->ne[1] == 0 || r == 0 || r > HTP_QSA_POOL_MAX_R ||
        (src1->ne[0] % r) != 0) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const uint32_t src0_row_size = htp_tensor_get_row_size(src0->type, ne00);
    if (src0_row_size == 0) {
        return HTP_STATUS_NO_SUPPORT;
    }

    get_rows_flat_compute_fn_t dequant_fn = NULL;
    if (src0->type != HTP_TYPE_F32) {
        switch (src0->type) {
            case HTP_TYPE_F16:  dequant_fn = hvx_dequantize_row_flat_f16_f32;  break;
            case HTP_TYPE_BF16: dequant_fn = hvx_dequantize_row_flat_bf16_f32; break;
            case HTP_TYPE_Q1_0: dequant_fn = hvx_dequantize_row_flat_q1_0_f32; break;
            case HTP_TYPE_Q2_0: dequant_fn = hvx_dequantize_row_flat_q2_0_f32; break;
            case HTP_TYPE_Q8_0: dequant_fn = hvx_dequantize_row_flat_q8_0_f32; break;
            case HTP_TYPE_Q4_0: dequant_fn = hvx_dequantize_row_flat_q4_0_f32; break;
            case HTP_TYPE_Q4_K: dequant_fn = hvx_dequantize_row_flat_q4_k_f32; break;
            case HTP_TYPE_Q5_K: dequant_fn = hvx_dequantize_row_flat_q5_k_f32; break;
            case HTP_TYPE_Q6_K: dequant_fn = hvx_dequantize_row_flat_q6_k_f32; break;
            default:            return HTP_STATUS_NO_SUPPORT;
        }
    }

    const uint32_t blocks_per_stream = src1->ne[0] / r;
    const uint32_t total_blocks      = blocks_per_stream * src1->ne[1];
    if (total_blocks == 0) {
        return HTP_STATUS_OK;
    }

    if (!htp_ops_context_set_n_hvx(octx, kparams->n_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    const uint32_t n_hvx = octx->n_hvx;

    struct get_rows_mean_pool_context mpctx;
    memset(&mpctx, 0, sizeof(mpctx));
    mpctx.octx              = octx;
    mpctx.kparams           = kparams;
    mpctx.vtcm_base         = (uint8_t *) octx->ctx->vtcm_base;
    mpctx.dequant_fn        = dequant_fn;
    mpctx.total_blocks      = total_blocks;
    mpctx.blocks_per_hvx    = fastdiv(total_blocks + n_hvx - 1u, &octx->n_hvx_div);
    mpctx.blocks_per_stream = blocks_per_stream;
    mpctx.src0_row_size     = src0_row_size;
    mpctx.dst_row_size      = ne00 * sizeof(float);
    mpctx.idx_type          = src1->type;
    atomic_init(&mpctx.oob_flag, 0u);

    htp_get_rows_mean_pool_vtcm_layout_build(&mpctx.vtcm_layout, src0->type, ne00, r, src1->type, n_hvx);
    if (mpctx.vtcm_layout.total_bytes > octx->ctx->vtcm_size) {
        FARF(ERROR, "get-rows-mean-pool: VTCM %zu too small, needed %zu\n",
             octx->ctx->vtcm_size, mpctx.vtcm_layout.total_bytes);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    work_queue_run(octx->ctx->hvx_queue, get_rows_thread_mean_pool, &mpctx, n_hvx);
    if (__builtin_expect(atomic_load_explicit(&mpctx.oob_flag, memory_order_relaxed) != 0u, 0)) {
        FARF(ERROR, "get-rows-mean-pool: out-of-bounds row index (ne01=%u)\n", src0->ne[1]);
        return HTP_STATUS_INVAL_PARAMS;
    }
    return HTP_STATUS_OK;
}

struct get_rows_expand_add_context {
    struct htp_ops_context *                     octx;
    const struct htp_get_rows_kernel_params *    kparams;
    struct htp_get_rows_expand_add_vtcm_layout   vtcm_layout;
    uint8_t *                                    vtcm_base;
    uint32_t                                     cur_s;
    uint32_t                                     cur_t0;
    uint32_t                                     cur_t_cnt;
    uint32_t                                     cur_j_tile;
    uint32_t                                     cur_tile_len;
    uint32_t                                     score_mu;
    uint32_t                                     t_per_hvx;
    uint32_t                                     chunks_total;
    uint32_t                                     chunks_per_hvx;
    atomic_uint                                  oob_flag;
};

// Mode 0 (chunk-parallel across all n_hvx threads, score_batch rows share one cblk DMA per chunk).
// Unifies n_tps == 1 (decode) and small n_tps (e.g. 2..6 speculative verify) with 3-way DMA/HVX overlap.
static void get_rows_thread_expand_add_shared_batch(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct get_rows_expand_add_context *             ectx  = (struct get_rows_expand_add_context *) data;
    const uint32_t c0 = ectx->chunks_per_hvx * ith;
    const uint32_t c1 = MIN(c0 + ectx->chunks_per_hvx, ectx->chunks_total);
    if (c0 >= c1) {
        return;
    }

    const struct htp_ops_context *                   octx  = ectx->octx;
    const struct htp_tensor *                        score = octx->src[0];
    const struct htp_tensor *                        cblk  = octx->src[1];
    const struct htp_tensor *                        mask  = octx->src[2];
    const struct htp_tensor *                        dst   = octx->dst;
    const struct htp_get_rows_expand_add_vtcm_layout * L   = &ectx->vtcm_layout;

    const uint32_t n_blk     = score->ne[0];
    const uint32_t n_kv      = dst->ne[0];
    const uint32_t chunk_el  = L->chunk_elems;
    const uint32_t score_mu  = ectx->score_mu;
    const uint32_t s         = ectx->cur_s;
    const uint32_t t0        = ectx->cur_t0;
    const uint32_t t_cnt     = ectx->cur_t_cnt;
    const bool     mask_f16  = (mask->type == HTP_TYPE_F16);
    const uint32_t mask_elem = mask_f16 ? sizeof(__fp16) : sizeof(float);

    const dma_addr_t idx_base    = cblk->data + (size_t) s * cblk->nb[1];
    const dma_addr_t mask_s_base = mask->data + (size_t) s * mask->nb[2];
    const dma_addr_t dst_s_base  = dst->data  + (size_t) s * dst->nb[2];

    const uint8_t * const score_base_vtcm = VTCM_LAYOUT_PTR(uint8_t, ectx->vtcm_base, L->off_score);
    uint8_t *       const idx_buf  = VTCM_LAYOUT_PTR(uint8_t, ectx->vtcm_base, L->off_idx)  + ith * L->idx_bytes_per_hvx;
    uint8_t *       const mask_buf = VTCM_LAYOUT_PTR(uint8_t, ectx->vtcm_base, L->off_mask) + ith * L->mask_bytes_per_hvx;
    HVX_Vector *    const gath_tmp = (HVX_Vector *) (VTCM_LAYOUT_PTR(uint8_t, ectx->vtcm_base, L->off_gath) + ith * L->gath_bytes_per_hvx);
    uint8_t *       const dst_buf  = VTCM_LAYOUT_PTR(uint8_t, ectx->vtcm_base, L->off_dst)  + ith * L->dst_bytes_per_hvx;

    dma_queue * dma_q = th->dma_q;
    struct htp_thread_trace * tr = th->trace;

    const uint32_t n_steps = c1 - c0;
    // Prime IDX(0) and MASK(0, tb=0)
    {
        const uint32_t j0  = c0 * chunk_el;
        const uint32_t cnt = MIN(chunk_el, n_kv - j0);
        const dma_addr_t m0 = mask_s_base + (size_t) t0 * mask->nb[1] + (size_t) j0 * mask_elem;
        dma_queue_push(dma_q, dma_make_data(idx_buf,  idx_base + (size_t) j0 * sizeof(int32_t)),
                       cnt * sizeof(int32_t), cnt * sizeof(int32_t), cnt * sizeof(int32_t), 1);
        dma_queue_push(dma_q, dma_make_data(mask_buf, m0),
                       cnt * mask_elem, cnt * mask_elem, cnt * mask_elem, 1);
    }

    uint32_t out_inflight = 0u;
    uint32_t sub = 0u;

    for (uint32_t step = 0; step < n_steps; ++step) {
        const uint32_t idx_slot = step & 1u;
        const uint32_t j0       = (c0 + step) * chunk_el;
        const uint32_t cnt      = MIN(chunk_el, n_kv - j0);

        // Pop IDX(step) — strict FIFO front of queue
        dma_queue_pop(dma_q);
        uint32_t * const idx_ptr = (uint32_t *) (idx_buf + idx_slot * L->idx_slot_bytes);
        if (__builtin_expect(hvx_expand_prepare_idx_offsets(idx_ptr, cnt, n_blk) != 0u, 0)) {
            atomic_store_explicit(&ectx->oob_flag, 1u, memory_order_relaxed);
            dma_queue_flush(dma_q);
            return;
        }

        for (uint32_t tb = 0; tb < t_cnt; ++tb, ++sub) {
            const uint32_t cur_slot = sub & 1u;
            const uint32_t nxt_slot = cur_slot ^ 1u;
            const uint32_t t        = t0 + tb;

            // Pop MASK(step, tb)
            dma_queue_pop(dma_q);

            // Push next input(s) before compute to overlap with HVX + previous writeback
            if (tb + 1u < t_cnt) {
                const dma_addr_t nm = mask_s_base + (size_t) (t + 1u) * mask->nb[1] + (size_t) j0 * mask_elem;
                dma_queue_push(dma_q, dma_make_data(mask_buf + nxt_slot * L->mask_slot_bytes, nm),
                               cnt * mask_elem, cnt * mask_elem, cnt * mask_elem, 1);
            } else if (step + 1u < n_steps) {
                const uint32_t nxt_idx_slot = (step + 1u) & 1u;
                const uint32_t nj0          = (c0 + step + 1u) * chunk_el;
                const uint32_t ncnt         = MIN(chunk_el, n_kv - nj0);
                const dma_addr_t nm         = mask_s_base + (size_t) t0 * mask->nb[1] + (size_t) nj0 * mask_elem;
                dma_queue_push(dma_q, dma_make_data(idx_buf  + nxt_idx_slot * L->idx_slot_bytes, idx_base + (size_t) nj0 * sizeof(int32_t)),
                               ncnt * sizeof(int32_t), ncnt * sizeof(int32_t), ncnt * sizeof(int32_t), 1);
                dma_queue_push(dma_q, dma_make_data(mask_buf + nxt_slot * L->mask_slot_bytes, nm),
                               ncnt * mask_elem, ncnt * mask_elem, ncnt * mask_elem, 1);
            }

            const float *   const score_vtcm = (const float *) (score_base_vtcm + (size_t) tb * L->score_row_padded);
            const uint8_t * const mptr       = mask_buf + cur_slot * L->mask_slot_bytes;
            float *         const dptr       = (float *) (dst_buf + cur_slot * L->dst_slot_bytes);

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) (c0 + step));
            if (mask_f16) {
                hvx_expand_gather_add_f16(dptr, score_vtcm, score_mu, idx_ptr, (const __fp16 *) mptr, gath_tmp, cnt);
            } else {
                hvx_expand_gather_add_f32(dptr, score_vtcm, score_mu, idx_ptr, (const float *) mptr, gath_tmp, cnt);
            }
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) (c0 + step));

            // Drain previous DST writeback (used nxt_slot) after compute so writeback overlapped with HVX
            if (out_inflight > 0u) {
                dma_queue_pop(dma_q);
                out_inflight--;
            }

            const dma_addr_t dst_addr = dst_s_base + (size_t) t * dst->nb[1] + (size_t) j0 * sizeof(float);
            dma_queue_push(dma_q, dma_make_data(dst_addr, dptr),
                           cnt * sizeof(float), cnt * sizeof(float), cnt * sizeof(float), 1);
            out_inflight++;
        }
    }

    while (out_inflight > 0u) {
        dma_queue_pop(dma_q);
        out_inflight--;
    }
    (void) nth;
}

// Mode 1 Pass 1: Parallel DMA + HVX OOB validation + byte-offset conversion of shared cblk tile.
static void get_rows_thread_expand_add_prep_cblk(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct get_rows_expand_add_context *             ectx  = (struct get_rows_expand_add_context *) data;
    const struct htp_ops_context *                   octx  = ectx->octx;
    const struct htp_tensor *                        score = octx->src[0];
    const struct htp_tensor *                        cblk  = octx->src[1];
    const struct htp_get_rows_expand_add_vtcm_layout * L   = &ectx->vtcm_layout;

    const uint32_t tile_len = ectx->cur_tile_len;
    const uint32_t blocks64 = (tile_len + 63u) >> 6;
    const uint32_t b_per_th = fastdiv(blocks64 + nth - 1u, &octx->n_hvx_div);
    const uint32_t b0       = b_per_th * ith;
    if (b0 >= blocks64) {
        return;
    }
    const uint32_t b1  = MIN(b0 + b_per_th, blocks64);
    const uint32_t e0  = b0 << 6;
    const uint32_t e1  = MIN(b1 << 6, tile_len);
    const uint32_t cnt = e1 - e0;

    uint32_t * const vtcm_cblk = (uint32_t *) VTCM_LAYOUT_PTR(uint8_t, ectx->vtcm_base, L->off_cblk) + e0;
    const dma_addr_t src_addr  = cblk->data + (size_t) ectx->cur_s * cblk->nb[1] + (size_t) (ectx->cur_j_tile + e0) * sizeof(int32_t);
    const uint32_t   nbytes    = cnt * sizeof(int32_t);

    dma_queue * dma_q = th->dma_q;
    dma_queue_push(dma_q, dma_make_data(vtcm_cblk, src_addr), nbytes, nbytes, nbytes, 1);
    dma_queue_pop(dma_q);

    if (__builtin_expect(hvx_expand_prepare_idx_offsets(vtcm_cblk, cnt, score->ne[0]) != 0u, 0)) {
        atomic_store_explicit(&ectx->oob_flag, 1u, memory_order_relaxed);
    }
}

// Mode 1 Pass 2: Row-parallel across n_hvx threads reading pre-validated cblk byte offsets from VTCM
// (zero per-row cblk DDR DMA!) with 3-way overlapped mask DMA / HVX vgather+add / dst DMA.
static void get_rows_thread_expand_add_rows_cblk(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct get_rows_expand_add_context *             ectx  = (struct get_rows_expand_add_context *) data;
    const struct htp_ops_context *                   octx  = ectx->octx;
    const struct htp_tensor *                        score = octx->src[0];
    const struct htp_tensor *                        mask  = octx->src[2];
    const struct htp_tensor *                        dst   = octx->dst;
    const struct htp_get_rows_expand_add_vtcm_layout * L   = &ectx->vtcm_layout;

    const uint32_t n_tps = score->ne[1];
    const uint32_t t0    = ectx->t_per_hvx * ith;
    if (t0 >= n_tps) {
        return;
    }
    const uint32_t t1 = MIN(t0 + ectx->t_per_hvx, n_tps);

    const uint32_t n_blk       = score->ne[0];
    const uint32_t score_bytes = n_blk * sizeof(float);
    const uint32_t score_mu    = ectx->score_mu;
    const uint32_t s           = ectx->cur_s;
    const uint32_t j_tile      = ectx->cur_j_tile;
    const uint32_t tile_len    = ectx->cur_tile_len;
    const uint32_t chunk_el    = L->chunk_elems;
    const uint32_t n_steps     = (tile_len + chunk_el - 1u) / chunk_el;
    const bool     mask_f16    = (mask->type == HTP_TYPE_F16);
    const uint32_t mask_elem   = mask_f16 ? sizeof(__fp16) : sizeof(float);

    const uint32_t * const vtcm_cblk  = (const uint32_t *) VTCM_LAYOUT_PTR(uint8_t, ectx->vtcm_base, L->off_cblk);
    float *          const score_vtcm = (float *) (VTCM_LAYOUT_PTR(uint8_t, ectx->vtcm_base, L->off_score) + ith * L->score_row_padded);
    uint8_t *        const mask_buf   = VTCM_LAYOUT_PTR(uint8_t, ectx->vtcm_base, L->off_mask) + ith * L->mask_bytes_per_hvx;
    HVX_Vector *     const gath_tmp   = (HVX_Vector *) (VTCM_LAYOUT_PTR(uint8_t, ectx->vtcm_base, L->off_gath) + ith * L->gath_bytes_per_hvx);
    uint8_t *        const dst_buf    = VTCM_LAYOUT_PTR(uint8_t, ectx->vtcm_base, L->off_dst)  + ith * L->dst_bytes_per_hvx;

    const dma_addr_t score_s_base = score->data + (size_t) s * score->nb[2];
    const dma_addr_t mask_s_base  = mask->data  + (size_t) s * mask->nb[2];
    const dma_addr_t dst_s_base   = dst->data   + (size_t) s * dst->nb[2];

    dma_queue * dma_q = th->dma_q;
    struct htp_thread_trace * tr = th->trace;

    for (uint32_t t = t0; t < t1; ++t) {
        const dma_addr_t score_src = score_s_base + (size_t) t * score->nb[1];
        const dma_addr_t mask_base = mask_s_base  + (size_t) t * mask->nb[1];
        const dma_addr_t dst_base  = dst_s_base   + (size_t) t * dst->nb[1];

        // Load score[s, t] + prime MASK(0) back-to-back
        const uint32_t cnt0 = MIN(chunk_el, tile_len);
        dma_queue_push(dma_q, dma_make_data(score_vtcm, score_src), score_bytes, score_bytes, score_bytes, 1);
        dma_queue_push(dma_q, dma_make_data(mask_buf, mask_base + (size_t) j_tile * mask_elem),
                       cnt0 * mask_elem, cnt0 * mask_elem, cnt0 * mask_elem, 1);
        dma_queue_pop(dma_q); // score[s, t] ready

        uint32_t out_inflight = 0u;
        for (uint32_t step = 0; step < n_steps; ++step) {
            const uint32_t cur_slot = step & 1u;
            const uint32_t nxt_slot = cur_slot ^ 1u;
            const uint32_t off_in_t = step * chunk_el;
            const uint32_t j0       = j_tile + off_in_t;
            const uint32_t cnt      = MIN(chunk_el, tile_len - off_in_t);

            dma_queue_pop(dma_q); // MASK(step) ready

            if (step + 1u < n_steps) {
                const uint32_t noff = (step + 1u) * chunk_el;
                const uint32_t nj0  = j_tile + noff;
                const uint32_t ncnt = MIN(chunk_el, tile_len - noff);
                dma_queue_push(dma_q, dma_make_data(mask_buf + nxt_slot * L->mask_slot_bytes, mask_base + (size_t) nj0 * mask_elem),
                               ncnt * mask_elem, ncnt * mask_elem, ncnt * mask_elem, 1);
            }

            const uint32_t * const off_ptr = vtcm_cblk + off_in_t;
            const uint8_t *  const mptr    = mask_buf + cur_slot * L->mask_slot_bytes;
            float *          const dptr    = (float *) (dst_buf + cur_slot * L->dst_slot_bytes);

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) step);
            if (mask_f16) {
                hvx_expand_gather_add_f16(dptr, score_vtcm, score_mu, off_ptr, (const __fp16 *) mptr, gath_tmp, cnt);
            } else {
                hvx_expand_gather_add_f32(dptr, score_vtcm, score_mu, off_ptr, (const float *) mptr, gath_tmp, cnt);
            }
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) step);

            if (out_inflight > 0u) {
                dma_queue_pop(dma_q);
                out_inflight--;
            }

            dma_queue_push(dma_q, dma_make_data(dst_base + (size_t) j0 * sizeof(float), dptr),
                           cnt * sizeof(float), cnt * sizeof(float), cnt * sizeof(float), 1);
            out_inflight++;
        }

        while (out_inflight > 0u) {
            dma_queue_pop(dma_q);
            out_inflight--;
        }
    }
    (void) nth;
}

static int op_get_rows_expand_add(struct htp_ops_context * octx, const struct htp_get_rows_kernel_params * kparams) {
    const struct htp_tensor * score = octx->src[0];
    const struct htp_tensor * cblk  = octx->src[1];
    const struct htp_tensor * mask  = octx->src[2];
    const struct htp_tensor * dst   = octx->dst;

    if (!score || !cblk || !mask || !dst) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    if (score->type != HTP_TYPE_F32 || cblk->type != HTP_TYPE_I32 || dst->type != HTP_TYPE_F32 ||
        (mask->type != HTP_TYPE_F32 && mask->type != HTP_TYPE_F16)) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (octx->ctx->mdev.count > 1) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const uint32_t n_blk    = score->ne[0];
    const uint32_t n_tps    = score->ne[1];
    const uint32_t n_stream = score->ne[2];
    const uint32_t n_kv     = dst->ne[0];
    const uint32_t chunk_el = kparams->pool_ratio ? kparams->pool_ratio : HTP_QSA_EXPAND_CHUNK;

    if (n_blk == 0 || n_tps == 0 || n_stream == 0 || n_kv == 0 || (chunk_el & 63u) != 0u ||
        cblk->ne[0] != n_kv || cblk->ne[1] != n_stream ||
        mask->ne[0] != n_kv || mask->ne[1] != n_tps || mask->ne[2] != n_stream ||
        dst->ne[1]  != n_tps || dst->ne[2]  != n_stream) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    if (!htp_ops_context_set_n_hvx(octx, kparams->n_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    const uint32_t n_hvx         = octx->n_hvx;
    const uint32_t parallel_rows = (kparams->flags & HTP_GET_ROWS_FLAG_EXPAND_PAR_ROWS) ? 1u : 0u;

    struct get_rows_expand_add_context ectx;
    memset(&ectx, 0, sizeof(ectx));
    ectx.octx           = octx;
    ectx.kparams        = kparams;
    ectx.vtcm_base      = (uint8_t *) octx->ctx->vtcm_base;
    ectx.score_mu       = n_blk * (uint32_t) sizeof(float) - 1u;
    ectx.t_per_hvx      = fastdiv(n_tps + n_hvx - 1u, &octx->n_hvx_div);
    ectx.chunks_total   = (n_kv + chunk_el - 1u) / chunk_el;
    ectx.chunks_per_hvx = fastdiv(ectx.chunks_total + n_hvx - 1u, &octx->n_hvx_div);
    atomic_init(&ectx.oob_flag, 0u);

    htp_get_rows_expand_add_vtcm_layout_build(&ectx.vtcm_layout, n_blk, n_tps, n_kv, mask->type, chunk_el, parallel_rows, n_hvx);
    if (ectx.vtcm_layout.total_bytes > octx->ctx->vtcm_size) {
        FARF(ERROR, "get-rows-expand-add: VTCM %zu too small, needed %zu\n",
             octx->ctx->vtcm_size, ectx.vtcm_layout.total_bytes);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    if (parallel_rows) {
        const uint32_t tile_cap = ectx.vtcm_layout.cblk_tile_elems;
        for (uint32_t s = 0; s < n_stream; ++s) {
            ectx.cur_s = s;
            for (uint32_t j_tile = 0; j_tile < n_kv; j_tile += tile_cap) {
                ectx.cur_j_tile   = j_tile;
                ectx.cur_tile_len = MIN(tile_cap, n_kv - j_tile);

                work_queue_run(octx->ctx->hvx_queue, get_rows_thread_expand_add_prep_cblk, &ectx, n_hvx);
                if (__builtin_expect(atomic_load_explicit(&ectx.oob_flag, memory_order_relaxed) != 0u, 0)) {
                    FARF(ERROR, "get-rows-expand-add: out-of-bounds block index (n_blk=%u)\n", n_blk);
                    return HTP_STATUS_INVAL_PARAMS;
                }

                work_queue_run(octx->ctx->hvx_queue, get_rows_thread_expand_add_rows_cblk, &ectx, n_hvx);
            }
        }
    } else {
        uint8_t * const vtcm_score  = VTCM_LAYOUT_PTR(uint8_t, ectx.vtcm_base, ectx.vtcm_layout.off_score);
        dma_queue *     dma0        = octx->ctx->dma[0];
        const uint32_t  score_bytes = n_blk * sizeof(float);
        const uint32_t  score_batch = ectx.vtcm_layout.score_batch;

        for (uint32_t s = 0; s < n_stream; ++s) {
            ectx.cur_s = s;
            for (uint32_t t0 = 0; t0 < n_tps; t0 += score_batch) {
                const uint32_t t_cnt = MIN(score_batch, n_tps - t0);
                for (uint32_t tb = 0; tb < t_cnt; ++tb) {
                    const dma_addr_t score_src = score->data + (size_t) (t0 + tb) * score->nb[1] + (size_t) s * score->nb[2];
                    dma_queue_push(dma0, dma_make_data(vtcm_score + (size_t) tb * ectx.vtcm_layout.score_row_padded, score_src),
                                   score_bytes, score_bytes, score_bytes, 1);
                }
                for (uint32_t tb = 0; tb < t_cnt; ++tb) {
                    dma_queue_pop(dma0);
                }

                ectx.cur_t0    = t0;
                ectx.cur_t_cnt = t_cnt;
                work_queue_run(octx->ctx->hvx_queue, get_rows_thread_expand_add_shared_batch, &ectx, n_hvx);
                if (__builtin_expect(atomic_load_explicit(&ectx.oob_flag, memory_order_relaxed) != 0u, 0)) {
                    FARF(ERROR, "get-rows-expand-add: out-of-bounds block index (n_blk=%u)\n", n_blk);
                    return HTP_STATUS_INVAL_PARAMS;
                }
            }
        }
    }

    if (__builtin_expect(atomic_load_explicit(&ectx.oob_flag, memory_order_relaxed) != 0u, 0)) {
        FARF(ERROR, "get-rows-expand-add: out-of-bounds block index (n_blk=%u)\n", n_blk);
        return HTP_STATUS_INVAL_PARAMS;
    }
    return HTP_STATUS_OK;
}

int op_get_rows(struct htp_ops_context * octx) {
    const struct htp_get_rows_kernel_params * kparams = (const struct htp_get_rows_kernel_params *) octx->kernel_params;

    if (kparams->kernel_type == HTP_GET_ROWS_KERNEL_MEAN_POOL) {
        return op_get_rows_mean_pool(octx, kparams);
    }
    if (kparams->kernel_type == HTP_GET_ROWS_KERNEL_EXPAND_ADD) {
        return op_get_rows_expand_add(octx, kparams);
    }

    const uint32_t ne00          = octx->src[0]->ne[0];
    const uint32_t src0_row_size = htp_tensor_get_row_size(octx->src[0]->type, ne00);
    if (src0_row_size == 0) {
        return HTP_STATUS_NO_SUPPORT;
    }

    if (kparams->kernel_type == HTP_GET_ROWS_KERNEL_SAMETYPE) {
        if (octx->src[0]->type != octx->dst->type) {
            return HTP_STATUS_NO_SUPPORT;
        }
    } else {
        if (octx->dst->type != HTP_TYPE_F32) {
            return HTP_STATUS_NO_SUPPORT;
        }
    }

    if (octx->src[1]->type != HTP_TYPE_I32 && octx->src[1]->type != HTP_TYPE_I64) {
        return HTP_STATUS_NO_SUPPORT;
    }

    if (octx->src[0]->ne[1] == 0) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const struct htp_tensor * dst = octx->dst;
    const uint32_t total_tasks    = kparams->total_tasks;
    const uint32_t dst_row_size   = (kparams->kernel_type == HTP_GET_ROWS_KERNEL_SAMETYPE) ? src0_row_size : ne00 * sizeof(float);

    uint32_t task_start = 0;
    uint32_t tasks      = total_tasks;

    if (octx->ctx->mdev.count > 1) {
        uint32_t tasks_per_chunk = 1;
        htp_tensor_mdev_rows_per_chunk(dst, (uint32_t) dst->nb[0], dst_row_size, &tasks_per_chunk);
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(total_tasks, tasks_per_chunk, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        task_start = range.start;
        tasks      = range.count;
    }

    if (tasks == 0) {
        return HTP_STATUS_OK;
    }

    // Fast scalar L1/L2 lookup for small 1-element I32 tables (e.g. MoE DSP
    // expert_to_slot[n_expert] mapping top-k expert IDs -> resident slot IDs
    // without a CPU split): skips HVX work-queue dispatch and per-element 4B DMAs.
    // Cache coherency is preserved by proc_op_req() dirty-range tracking on dst.
    if (kparams->kernel_type == HTP_GET_ROWS_KERNEL_SAMETYPE &&
        octx->src[0]->type == HTP_TYPE_I32 &&
        octx->src[1]->type == HTP_TYPE_I32 &&
        ne00 == 1 && octx->src[0]->ne[2] == 1 && octx->src[0]->ne[3] == 1 &&
        octx->ctx->mdev.count <= 1 &&
        tasks <= 256 &&
        !htp_tensor_is_extended(octx->src[0]) &&
        !htp_tensor_is_extended(octx->src[1]) &&
        !htp_tensor_is_extended(dst) &&
        htp_tensor_is_contiguous(octx->src[0], sizeof(int32_t)) &&
        htp_tensor_is_contiguous(octx->src[1], sizeof(int32_t)) &&
        htp_tensor_is_contiguous(dst, sizeof(int32_t))) {
        const int32_t * table = (const int32_t *) (uintptr_t) octx->src[0]->data;
        const int32_t * idx   = (const int32_t *) (uintptr_t) octx->src[1]->data;
        int32_t       * out   = (int32_t *)       (uintptr_t) dst->data;
        const uint32_t  ne01  = octx->src[0]->ne[1];
        for (uint32_t i = 0; i < tasks; ++i) {
            const uint32_t row = (uint32_t) idx[i];
            if (__builtin_expect(row >= ne01, 0)) {
                FARF(ERROR, "get-rows: out-of-bounds row index %u (ne01=%u, total_tasks=%u)\n",
                     row, ne01, total_tasks);
                return HTP_STATUS_INVAL_PARAMS;
            }
            out[i] = table[row];
        }
        return HTP_STATUS_OK;
    }

    if (!htp_ops_context_set_n_hvx(octx, kparams->n_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const uint32_t n_hvx = octx->n_hvx;

    struct get_rows_context grctx;
    grctx.octx = octx;
    grctx.kparams = kparams;
    grctx.vtcm_base = (uint8_t *)octx->ctx->vtcm_base;
    grctx.compute_flat = NULL;
    grctx.compute_tiled = NULL;
    grctx.task_start = task_start;
    grctx.tasks = tasks;
    grctx.tasks_per_hvx = fastdiv(tasks + n_hvx - 1, &octx->n_hvx_div);
    grctx.tile_size   = 0;
    grctx.tile_stride = 0;
    grctx.src0_row_size = src0_row_size;
    grctx.dst_row_size  = dst_row_size;
    grctx.idx_type      = octx->src[1]->type;
    atomic_init(&grctx.oob_flag, 0u);

    htp_get_rows_vtcm_layout_build(&grctx.vtcm_layout, kparams->kernel_type, octx->src[0]->type, ne00, total_tasks, grctx.idx_type, n_hvx);

    if (grctx.vtcm_layout.total_bytes > octx->ctx->vtcm_size) {
        FARF(ERROR, "get-rows: VTCM reservation %zu is too small, needed %zu\n",
             octx->ctx->vtcm_size, grctx.vtcm_layout.total_bytes);
        return HTP_STATUS_INVAL_PARAMS;
    }

    work_queue_func_t q_func = NULL;
    switch (kparams->kernel_type) {
        case HTP_GET_ROWS_KERNEL_SAMETYPE:
            q_func = get_rows_thread_sametype;
            break;
        case HTP_GET_ROWS_KERNEL_TILED:
            switch (octx->src[0]->type) {
                case HTP_TYPE_F16:  grctx.compute_tiled = hvx_dequantize_row_tiled_f16_f32;  break;
                case HTP_TYPE_Q1_0: grctx.compute_tiled = hvx_dequantize_row_tiled_q1_0_f32; break;
                case HTP_TYPE_Q2_0: grctx.compute_tiled = hvx_dequantize_row_tiled_q2_0_f32; break;
                case HTP_TYPE_Q8_0: grctx.compute_tiled = hvx_dequantize_row_tiled_q8_0_f32; break;
                case HTP_TYPE_Q4_0: grctx.compute_tiled = hvx_dequantize_row_tiled_q4_0_f32; break;
                case HTP_TYPE_Q4_K: grctx.compute_tiled = hvx_dequantize_row_tiled_q4_k_f32; break;
                case HTP_TYPE_Q5_K: grctx.compute_tiled = hvx_dequantize_row_tiled_q5_k_f32; break;
                case HTP_TYPE_Q6_K: grctx.compute_tiled = hvx_dequantize_row_tiled_q6_k_f32; break;
                default:            return HTP_STATUS_NO_SUPPORT;
            }
            grctx.tile_size   = htp_tensor_get_tile_size(octx->src[0]->type);
            grctx.tile_stride = htp_tensor_get_tile_padded_size(octx->src[0]->type);
            q_func = get_rows_thread_tiled;
            break;
        case HTP_GET_ROWS_KERNEL_FLAT:
            switch (octx->src[0]->type) {
                case HTP_TYPE_F16:  grctx.compute_flat = hvx_dequantize_row_flat_f16_f32;  break;
                case HTP_TYPE_BF16: grctx.compute_flat = hvx_dequantize_row_flat_bf16_f32; break;
                case HTP_TYPE_Q1_0: grctx.compute_flat = hvx_dequantize_row_flat_q1_0_f32; break;
                case HTP_TYPE_Q2_0: grctx.compute_flat = hvx_dequantize_row_flat_q2_0_f32; break;
                case HTP_TYPE_Q8_0: grctx.compute_flat = hvx_dequantize_row_flat_q8_0_f32; break;
                case HTP_TYPE_Q4_0: grctx.compute_flat = hvx_dequantize_row_flat_q4_0_f32; break;
                case HTP_TYPE_Q4_K: grctx.compute_flat = hvx_dequantize_row_flat_q4_k_f32; break;
                case HTP_TYPE_Q5_K: grctx.compute_flat = hvx_dequantize_row_flat_q5_k_f32; break;
                case HTP_TYPE_Q6_K: grctx.compute_flat = hvx_dequantize_row_flat_q6_k_f32; break;
                default:            return HTP_STATUS_NO_SUPPORT;
            }
            q_func = get_rows_thread_flat;
            break;
        default:
            return HTP_STATUS_NO_SUPPORT;
    }

    const uint32_t elem_size = (grctx.idx_type == HTP_TYPE_I64) ? sizeof(int64_t) : sizeof(int32_t);
    const size_t src1_bytes  = (size_t) total_tasks * elem_size;

    // Single-thread flat-DMA VTCM gather fast path for small contiguous 1-element F32 SAMETYPE GET_ROWS
    // (e.g. MoE router top-k probs gather: 1:256:6 x 8:6 -> 1:8:6, 40x/step):
    // collapses 49 tiny 4-byte DMAs + work_queue_run wakeup into 3 flat DMAs + VTCM scalar gather (0-ULP bit-exact).
    {
        const uint32_t ne01 = octx->src[0]->ne[1];
        const uint32_t ne02 = octx->src[0]->ne[2];
        const uint32_t ne03 = octx->src[0]->ne[3];
        const uint32_t ne10 = octx->src[1]->ne[0];
        const uint32_t ne11 = octx->src[1]->ne[1];
        const uint32_t ne12 = octx->src[1]->ne[2];
        const uint32_t ne13 = octx->src[1]->ne[3];
        if (kparams->kernel_type == HTP_GET_ROWS_KERNEL_SAMETYPE &&
            octx->ctx->mdev.count <= 1 &&
            !htp_tensor_is_extended(octx->src[0]) &&
            !htp_tensor_is_extended(octx->src[1]) &&
            !htp_tensor_is_extended(octx->dst) &&
            octx->src[0]->type == HTP_TYPE_F32 &&
            octx->dst->type == HTP_TYPE_F32 &&
            ne00 == 1u &&
            ne02 > 0u &&
            ne03 == 1u &&
            ne12 == 1u &&
            ne13 == 1u &&
            total_tasks == ne10 * ne11 &&
            octx->src[0]->nb[0] == sizeof(float) &&
            octx->src[0]->nb[1] == sizeof(float) &&
            octx->src[0]->nb[2] == (uint32_t) ne01 * sizeof(float) &&
            octx->dst->nb[0] == sizeof(float) &&
            octx->dst->nb[1] == sizeof(float) &&
            octx->dst->nb[2] == (uint32_t) ne10 * sizeof(float) &&
            htp_tensor_is_contiguous(octx->src[1], elem_size)) {
            const size_t s0_bytes  = (size_t) ne01 * ne02 * sizeof(float);
            const size_t dst_bytes = (size_t) total_tasks * sizeof(float);
            const size_t s0_al     = hex_round_up(s0_bytes, 128u);
            const size_t s1_al     = hex_round_up(src1_bytes, 128u);
            const size_t dst_al    = hex_round_up(dst_bytes, 128u);
            if (s0_bytes <= 16384u && dst_bytes <= 4096u &&
                s0_al + s1_al + dst_al <= octx->ctx->vtcm_size) {
                uint8_t * const vtcm_s0  = grctx.vtcm_base;
                uint8_t * const vtcm_s1  = vtcm_s0 + s0_al;
                uint8_t * const vtcm_dst = vtcm_s1 + s1_al;
                dma_queue * dma0 = octx->ctx->dma[0];
                dma_queue_push(dma0, dma_make_data(vtcm_s0, octx->src[0]->data), s0_bytes, s0_bytes, s0_bytes, 1);
                dma_queue_push(dma0, dma_make_data(vtcm_s1, octx->src[1]->data), src1_bytes, src1_bytes, src1_bytes, 1);
                dma_queue_pop(dma0);
                dma_queue_pop(dma0);

                const float * restrict s0_f = (const float *) vtcm_s0;
                float * restrict dst_f      = (float *) vtcm_dst;
                const bool is_i64           = (grctx.idx_type == HTP_TYPE_I64);
                const uint8_t * restrict s1_b = vtcm_s1;
                const uint32_t idx_stride   = is_i64 ? 8u : 4u;

                for (uint32_t i11 = 0; i11 < ne11; ++i11) {
                    const uint32_t i02 = (ne02 == ne11) ? i11 : (i11 % ne02);
                    const float * restrict src_row = s0_f + (size_t) i02 * ne01;
                    float * restrict dst_row       = dst_f + (size_t) i11 * ne10;
                    const uint8_t * restrict idx_row = s1_b + (size_t) i11 * ne10 * idx_stride;
                    for (uint32_t i10 = 0; i10 < ne10; ++i10) {
                        const uint64_t raw_i01 = is_i64
                            ? *(const uint64_t *) (idx_row + (size_t) i10 * 8u)
                            : (uint64_t) *(const uint32_t *) (idx_row + (size_t) i10 * 4u);
                        if (__builtin_expect(raw_i01 >= (uint64_t) ne01, 0)) {
                            FARF(ERROR, "get-rows: out-of-bounds row index (ne01=%u, total_tasks=%u)\n",
                                 octx->src[0]->ne[1], total_tasks);
                            return HTP_STATUS_INVAL_PARAMS;
                        }
                        dst_row[i10] = src_row[(uint32_t) raw_i01];
                    }
                }

                dma_queue_push(dma0, dma_make_data(octx->dst->data, vtcm_dst), dst_bytes, dst_bytes, dst_bytes, 1);
                dma_queue_flush(dma0);
                return HTP_STATUS_OK;
            }
        }

        // Multi-threaded VTCM-bulk 4-byte gather fast path for SAMETYPE I32/F32 with 1 <= ne00 <= 8
        // (e.g. block-level QSA top-k cell expansion & pick_idx gather: ne02 == 1 shared table or
        // ne02 == ne11 per-row table). Replaces up to millions of 4B/16B per-element DMA descriptors
        // with bulk 1D VTCM DMAs (DMA64-safe, 0-ULP bit-exact).
        if (kparams->kernel_type == HTP_GET_ROWS_KERNEL_SAMETYPE &&
            octx->ctx->mdev.count <= 1 &&
            (octx->src[0]->type == HTP_TYPE_I32 || octx->src[0]->type == HTP_TYPE_F32) &&
            octx->dst->type == octx->src[0]->type &&
            ne00 >= 1u && ne00 <= 8u &&
            ne01 > 0u && (ne02 == 1u || ne02 == ne11) && ne03 == 1u &&
            ne10 > 0u && ne11 > 0u && ne12 == 1u && ne13 == 1u &&
            total_tasks == ne10 * ne11 &&
            octx->src[0]->nb[0] == 4u &&
            octx->src[0]->nb[1] == ne00 * 4u &&
            (ne02 == 1u || octx->src[0]->nb[2] == (uint64_t) ne01 * ne00 * 4u) &&
            octx->dst->nb[0] == 4u &&
            octx->dst->nb[1] == ne00 * 4u &&
            (ne11 == 1u || octx->dst->nb[2] == (uint64_t) ne10 * ne00 * 4u) &&
            htp_tensor_is_contiguous(octx->src[1], elem_size)) {
            const uint64_t s0_row_bytes64  = (uint64_t) ne01 * ne00 * 4u;
            const uint64_t s1_row_bytes64  = (uint64_t) ne10 * elem_size;
            const uint64_t dst_row_bytes64 = (uint64_t) ne10 * ne00 * 4u;
            if (s0_row_bytes64 <= DMA_MAX_2D_ROW_SIZE &&
                s1_row_bytes64 <= DMA_MAX_2D_ROW_SIZE &&
                dst_row_bytes64 <= DMA_MAX_2D_ROW_SIZE) {
                const bool   shared         = (ne02 == 1u);
                const size_t table_al       = shared ? hex_round_up((size_t) s0_row_bytes64, 256u) : 0u;
                const size_t s0_slot_bytes  = shared ? 0u : hex_round_up((size_t) s0_row_bytes64, 256u);
                const size_t s1_slot_bytes  = hex_round_up((size_t) s1_row_bytes64, 256u);
                const size_t dst_slot_bytes = hex_round_up((size_t) dst_row_bytes64, 256u);
                const size_t hvx_stride     = 2u * s1_slot_bytes + 2u * dst_slot_bytes + 2u * s0_slot_bytes;

                uint32_t bulk_n_hvx = (ne11 < n_hvx) ? ne11 : n_hvx;
                while (bulk_n_hvx > 1u &&
                       table_al + (size_t) bulk_n_hvx * hvx_stride > octx->ctx->vtcm_size) {
                    bulk_n_hvx--;
                }

                if (bulk_n_hvx >= 1u &&
                    table_al + (size_t) bulk_n_hvx * hvx_stride <= octx->ctx->vtcm_size) {
                    struct get_rows_bulk4_context bctx;
                    bctx.octx             = octx;
                    bctx.vtcm_table       = shared ? grctx.vtcm_base : NULL;
                    bctx.vtcm_threads     = grctx.vtcm_base + table_al;
                    bctx.ne00             = ne00;
                    bctx.ne01             = ne01;
                    bctx.ne10             = ne10;
                    bctx.ne11             = ne11;
                    bctx.s0_row_bytes     = (uint32_t) s0_row_bytes64;
                    bctx.s1_row_bytes     = (uint32_t) s1_row_bytes64;
                    bctx.dst_row_bytes    = (uint32_t) dst_row_bytes64;
                    bctx.s0_slot_bytes    = s0_slot_bytes;
                    bctx.s1_slot_bytes    = s1_slot_bytes;
                    bctx.dst_slot_bytes   = dst_slot_bytes;
                    bctx.hvx_stride_bytes = hvx_stride;
                    bctx.is_i64           = (grctx.idx_type == HTP_TYPE_I64);
                    atomic_init(&bctx.oob_flag, 0u);

                    if (shared) {
                        dma_queue * dma0 = octx->ctx->dma[0];
                        dma_queue_push(dma0, dma_make_data(bctx.vtcm_table, octx->src[0]->data),
                                       bctx.s0_row_bytes, bctx.s0_row_bytes, bctx.s0_row_bytes, 1);
                        dma_queue_pop(dma0);
                    }

                    work_queue_run(octx->ctx->hvx_queue, get_rows_thread_bulk4, &bctx, bulk_n_hvx);
                    if (__builtin_expect(atomic_load_explicit(&bctx.oob_flag, memory_order_relaxed) != 0u, 0)) {
                        FARF(ERROR, "get-rows: out-of-bounds row index (ne01=%u, total_tasks=%u)\n",
                             octx->src[0]->ne[1], total_tasks);
                        return HTP_STATUS_INVAL_PARAMS;
                    }
                    return HTP_STATUS_OK;
                }
            }
        }
    }

    if (!htp_tensor_is_extended(octx->src[1]) && src1_bytes <= 128 &&
        htp_tensor_is_contiguous(octx->src[1], elem_size)) {
        grctx.src1_data  = (const void *) (uintptr_t) octx->src[1]->data;
        grctx.read_index = get_rows_read_index_ddr;
    } else {
        uint8_t * vtcm_src1 = VTCM_LAYOUT_PTR(uint8_t, grctx.vtcm_base, grctx.vtcm_layout.off_src1);
        get_rows_dma_src1(octx, vtcm_src1, elem_size);
        grctx.src1_data  = vtcm_src1;
        grctx.read_index = get_rows_read_index_vtcm;
    }

    FARF(HIGH, "get-rows: (%ux%ux%ux%u) x (%ux%ux%ux%u) -> (%ux%ux%ux%u) : src0-vtcm-size %zu dst-vtcm-size %zu kernel-type %d n-hvx %d\n",
         octx->src[0]->ne[0], octx->src[0]->ne[1], octx->src[0]->ne[2], octx->src[0]->ne[3],
         octx->src[1]->ne[0], octx->src[1]->ne[1], octx->src[1]->ne[2], octx->src[1]->ne[3],
         octx->dst->ne[0], octx->dst->ne[1], octx->dst->ne[2], octx->dst->ne[3],
         grctx.vtcm_layout.src0_bytes_per_hvx * n_hvx,
         grctx.vtcm_layout.dst_bytes_per_hvx  * n_hvx,
         kparams->kernel_type, n_hvx);

    work_queue_run(octx->ctx->hvx_queue, q_func, &grctx, n_hvx);
    if (__builtin_expect(atomic_load_explicit(&grctx.oob_flag, memory_order_relaxed) != 0u, 0)) {
        FARF(ERROR, "get-rows: out-of-bounds row index (ne01=%u, total_tasks=%u)\n",
             octx->src[0]->ne[1], total_tasks);
        return HTP_STATUS_INVAL_PARAMS;
    }
    return HTP_STATUS_OK;
}
