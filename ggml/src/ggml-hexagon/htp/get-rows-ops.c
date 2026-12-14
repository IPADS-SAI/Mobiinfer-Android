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

static __attribute__((noinline)) void hvx_expand_add_f32_f32(
    float * restrict dst,
    const float * restrict gath,
    const float * restrict mask,
    uint32_t n) {
    HVX_Vector * restrict       vd   = (HVX_Vector *) dst;
    const HVX_Vector * restrict vg   = (const HVX_Vector *) gath;
    const HVX_Vector * restrict vm   = (const HVX_Vector *) mask;
    const uint32_t              nvec = n / VLEN_FP32;
    for (uint32_t i = 0; i < nvec; ++i) {
        vd[i] = get_rows_add_f32_inf_safe(vg[i], vm[i]);
    }
    for (uint32_t i = nvec * VLEN_FP32; i < n; ++i) {
        dst[i] = gath[i] + mask[i];
    }
}

static __attribute__((noinline)) void hvx_expand_add_f32_f16(
    float * restrict dst,
    const float * restrict gath,
    const __fp16 * restrict mask,
    uint32_t n) {
    HVX_Vector * restrict       vd     = (HVX_Vector *) dst;
    const HVX_Vector * restrict vg     = (const HVX_Vector *) gath;
    const HVX_Vector * restrict vm     = (const HVX_Vector *) mask;
    const HVX_Vector            zero   = Q6_V_vzero();
    const HVX_Vector            ninf   = Q6_V_vsplat_R(0xFF800000);
    const HVX_Vector            pinf   = Q6_V_vsplat_R(0x7F800000);
    const HVX_Vector            h_ninf = Q6_Vh_vsplat_R(0xFC00);
    const HVX_Vector            h_pinf = Q6_Vh_vsplat_R(0x7C00);
    const HVX_Vector            h_one  = Q6_Vh_vsplat_R(0x3C00);
    const uint32_t              nvec   = n / VLEN_FP16;

    for (uint32_t i = 0; i < nvec; ++i) {
        const HVX_Vector     m_f16  = vm[i];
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
        vd[2 * i + 0] = get_rows_add_f32_inf_safe(vg[2 * i + 0], m0);
        vd[2 * i + 1] = get_rows_add_f32_inf_safe(vg[2 * i + 1], m1);
    }
    for (uint32_t i = nvec * VLEN_FP16; i < n; ++i) {
        dst[i] = gath[i] + (float) mask[i];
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
    uint32_t                                     cur_t;
    uint32_t                                     n_rows;
    uint32_t                                     rows_per_hvx;
    uint32_t                                     chunks_total;
    uint32_t                                     chunks_per_hvx;
    atomic_uint                                  oob_flag;
};

static inline void get_rows_expand_add_range(
    struct get_rows_expand_add_context * ectx,
    const htp_thread_t * th,
    uint32_t ith,
    const float * score_vtcm,
    uint32_t s,
    uint32_t t,
    uint32_t c0,
    uint32_t c1) {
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
    const bool     mask_f16  = (mask->type == HTP_TYPE_F16);
    const uint32_t mask_elem = mask_f16 ? sizeof(__fp16) : sizeof(float);

    const dma_addr_t idx_base  = cblk->data + (size_t) s * cblk->nb[1];
    const dma_addr_t mask_base = mask->data + (size_t) t * mask->nb[1] + (size_t) s * mask->nb[2];
    const dma_addr_t dst_base  = dst->data  + (size_t) t * dst->nb[1]  + (size_t) s * dst->nb[2];

    uint8_t * const idx_buf  = VTCM_LAYOUT_PTR(uint8_t, ectx->vtcm_base, L->off_idx)  + ith * L->idx_bytes_per_hvx;
    uint8_t * const mask_buf = VTCM_LAYOUT_PTR(uint8_t, ectx->vtcm_base, L->off_mask) + ith * L->mask_bytes_per_hvx;
    float *   const gath_buf = (float *) (VTCM_LAYOUT_PTR(uint8_t, ectx->vtcm_base, L->off_gath) + ith * L->gath_bytes_per_hvx);
    uint8_t * const dst_buf  = VTCM_LAYOUT_PTR(uint8_t, ectx->vtcm_base, L->off_dst)  + ith * L->dst_bytes_per_hvx;

    dma_queue * dma_q = th->dma_q;
    struct htp_thread_trace * tr = th->trace;

    const uint32_t n_steps = c1 - c0;
    // Prime chunk 0 (IN_idx, IN_mask)
    {
        const uint32_t j0  = c0 * chunk_el;
        const uint32_t cnt = MIN(chunk_el, n_kv - j0);
        dma_queue_push(dma_q, dma_make_data(idx_buf,  idx_base  + (size_t) j0 * sizeof(int32_t)),
                       cnt * sizeof(int32_t), cnt * sizeof(int32_t), cnt * sizeof(int32_t), 1);
        dma_queue_push(dma_q, dma_make_data(mask_buf, mask_base + (size_t) j0 * mask_elem),
                       cnt * mask_elem, cnt * mask_elem, cnt * mask_elem, 1);
    }

    uint32_t out_inflight = 0;

    for (uint32_t step = 0; step < n_steps; ++step) {
        const uint32_t slot = step & 1u;
        const uint32_t j0   = (c0 + step) * chunk_el;
        const uint32_t cnt  = MIN(chunk_el, n_kv - j0);

        // Pop IN_idx(step) and IN_mask(step) (strict FIFO: any OUT(step-1) was pushed after IN(step)!)
        dma_queue_pop(dma_q);
        dma_queue_pop(dma_q);

        // Push IN(step+1) before popping OUT(step-1) to overlap DMA
        if (step + 1u < n_steps) {
            const uint32_t nxt_slot = (step + 1u) & 1u;
            const uint32_t nj0      = (c0 + step + 1u) * chunk_el;
            const uint32_t ncnt     = MIN(chunk_el, n_kv - nj0);
            dma_queue_push(dma_q, dma_make_data(idx_buf  + nxt_slot * L->idx_slot_bytes,  idx_base  + (size_t) nj0 * sizeof(int32_t)),
                           ncnt * sizeof(int32_t), ncnt * sizeof(int32_t), ncnt * sizeof(int32_t), 1);
            dma_queue_push(dma_q, dma_make_data(mask_buf + nxt_slot * L->mask_slot_bytes, mask_base + (size_t) nj0 * mask_elem),
                           ncnt * mask_elem, ncnt * mask_elem, ncnt * mask_elem, 1);
        }

        const uint32_t * restrict idxs = (const uint32_t *) (idx_buf + slot * L->idx_slot_bytes);
        const uint8_t *  restrict mptr = mask_buf + slot * L->mask_slot_bytes;
        float *          restrict dptr = (float *) (dst_buf + slot * L->dst_slot_bytes);

        // Wait for previous writeback using this dst_slot? No — wait: out_inflight holds OUT(step-1)
        // which used (step-1)&1 != slot! Only OUT(step-2) used slot, and since we pop OUT(step-1) right here
        // if step >= 1, wait: FIFO has [OUT(step-1), IN(step+1)] if we pushed OUT(step-1) before IN(step+1)!
        // Let's keep strict FIFO: at loop top queue has [IN(step), OUT(step-1)]? No:
        // At end of step k: queue had [IN(k+1), OUT(k)].
        // So at start of step k+1: pop IN(k+1) (2 pops) FIRST, then pop OUT(k) (1 pop)!
        if (out_inflight > 0) {
            dma_queue_pop(dma_q);
            out_inflight--;
        }

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) (c0 + step));
        for (uint32_t k = 0; k < cnt; ++k) {
            const uint32_t blk = idxs[k];
            if (__builtin_expect(blk >= n_blk, 0)) {
                atomic_store_explicit(&ectx->oob_flag, 1u, memory_order_relaxed);
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) (c0 + step));
                dma_queue_flush(dma_q);
                return;
            }
            gath_buf[k] = score_vtcm[blk];
        }
        if (mask_f16) {
            hvx_expand_add_f32_f16(dptr, gath_buf, (const __fp16 *) mptr, cnt);
        } else {
            hvx_expand_add_f32_f32(dptr, gath_buf, (const float *) mptr, cnt);
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) (c0 + step));

        dma_queue_push(dma_q, dma_make_data(dst_base + (size_t) j0 * sizeof(float), dptr),
                       cnt * sizeof(float), cnt * sizeof(float), cnt * sizeof(float), 1);
        out_inflight++;
    }

    while (out_inflight > 0) {
        dma_queue_pop(dma_q);
        out_inflight--;
    }
}

static void get_rows_thread_expand_add_shared(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct get_rows_expand_add_context * ectx = (struct get_rows_expand_add_context *) data;
    const uint32_t c0 = ectx->chunks_per_hvx * ith;
    const uint32_t c1 = MIN(c0 + ectx->chunks_per_hvx, ectx->chunks_total);
    const float * const score_vtcm = (const float *) VTCM_LAYOUT_PTR(uint8_t, ectx->vtcm_base, ectx->vtcm_layout.off_score);
    get_rows_expand_add_range(ectx, th, ith, score_vtcm, ectx->cur_s, ectx->cur_t, c0, c1);
    (void) nth;
}

static void get_rows_thread_expand_add_rows(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct get_rows_expand_add_context *             ectx  = (struct get_rows_expand_add_context *) data;
    const struct htp_tensor *                        score = ectx->octx->src[0];
    const struct htp_get_rows_expand_add_vtcm_layout * L   = &ectx->vtcm_layout;

    const uint32_t r0 = ectx->rows_per_hvx * ith;
    if (r0 >= ectx->n_rows) {
        return;
    }
    const uint32_t r1    = MIN(r0 + ectx->rows_per_hvx, ectx->n_rows);
    const uint32_t n_tps = score->ne[1];
    const uint32_t n_blk = score->ne[0];
    const uint32_t score_bytes = n_blk * sizeof(float);

    float * const score_vtcm = (float *) (VTCM_LAYOUT_PTR(uint8_t, ectx->vtcm_base, L->off_score) + ith * L->score_row_padded);
    dma_queue *   dma_q      = th->dma_q;

    for (uint32_t r = r0; r < r1; ++r) {
        const uint32_t s = fastdiv(r, &ectx->kparams->div_ne10);
        const uint32_t t = r - s * n_tps;
        const dma_addr_t score_src = score->data + (size_t) t * score->nb[1] + (size_t) s * score->nb[2];
        dma_queue_push(dma_q, dma_make_data(score_vtcm, score_src), score_bytes, score_bytes, score_bytes, 1);
        dma_queue_pop(dma_q);

        get_rows_expand_add_range(ectx, th, ith, score_vtcm, s, t, 0, ectx->chunks_total);
        if (__builtin_expect(atomic_load_explicit(&ectx->oob_flag, memory_order_relaxed) != 0u, 0)) {
            return;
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

    if (n_blk == 0 || n_tps == 0 || n_stream == 0 || n_kv == 0 ||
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
    ectx.n_rows         = n_tps * n_stream;
    ectx.rows_per_hvx   = fastdiv(ectx.n_rows + n_hvx - 1u, &octx->n_hvx_div);
    ectx.chunks_total   = (n_kv + chunk_el - 1u) / chunk_el;
    ectx.chunks_per_hvx = fastdiv(ectx.chunks_total + n_hvx - 1u, &octx->n_hvx_div);
    atomic_init(&ectx.oob_flag, 0u);

    htp_get_rows_expand_add_vtcm_layout_build(&ectx.vtcm_layout, n_blk, mask->type, chunk_el, parallel_rows, n_hvx);
    if (ectx.vtcm_layout.total_bytes > octx->ctx->vtcm_size) {
        FARF(ERROR, "get-rows-expand-add: VTCM %zu too small, needed %zu\n",
             octx->ctx->vtcm_size, ectx.vtcm_layout.total_bytes);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    if (parallel_rows) {
        work_queue_run(octx->ctx->hvx_queue, get_rows_thread_expand_add_rows, &ectx, n_hvx);
    } else {
        uint8_t * const vtcm_score = VTCM_LAYOUT_PTR(uint8_t, ectx.vtcm_base, ectx.vtcm_layout.off_score);
        dma_queue *     dma0       = octx->ctx->dma[0];
        const uint32_t  score_bytes = n_blk * sizeof(float);

        for (uint32_t s = 0; s < n_stream; ++s) {
            for (uint32_t t = 0; t < n_tps; ++t) {
                const dma_addr_t score_src = score->data + (size_t) t * score->nb[1] + (size_t) s * score->nb[2];
                dma_queue_push(dma0, dma_make_data(vtcm_score, score_src), score_bytes, score_bytes, score_bytes, 1);
                dma_queue_pop(dma0);

                ectx.cur_s = s;
                ectx.cur_t = t;
                work_queue_run(octx->ctx->hvx_queue, get_rows_thread_expand_add_shared, &ectx, n_hvx);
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
