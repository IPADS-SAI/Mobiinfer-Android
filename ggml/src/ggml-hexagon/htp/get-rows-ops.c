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
#include "hvx-copy.h"
#include "hvx-quant.h"
#include "hvx-turboquant.h"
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
    bool src1_is_1d;
    bool dst_is_flat;
    // Tile-grouped + duplicate-deduped read-only tables in L1D/L2-cached ddr_spad
    const uint32_t * grp_unique_tiles;
    const uint16_t * grp_tile_off;
    const uint16_t * grp_tile_tasks;
    const uint8_t  * grp_tile_rows;
    uint32_t         grp_n_unique;
    atomic_uint      grp_next_tile;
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
    if (idx_type == HTP_TYPE_I64) {
        const uint64_t v = ((const uint64_t *) src1)[idx];
        return (v <= (uint64_t) UINT32_MAX) ? (uint32_t) v : UINT32_MAX;
    }
    return ((const uint32_t *) src1)[idx];
}

static __attribute__((noinline)) uint32_t get_rows_read_index_vtcm(
    const void * src1,
    uint32_t idx,
    int idx_type
) {
    const uint32_t off  = idx * ((idx_type == HTP_TYPE_I64) ? sizeof(int64_t) : sizeof(int32_t));
    const uint32_t lane = off & (VLEN - 1u);
    const HVX_Vector v  = hvx_vmem((const uint8_t *) src1 + (off & ~(VLEN - 1u)));
    // Use Q6_V_vror_VR(v, 4) for the I64 high word so Hexagon Clang-21 does not trigger
    // its multi-vextract stack-spill pass (which omits mod-128 masking on unmasked offsets
    // and hoists deallocframe before the I64 hi-word stack load).
    const uint32_t lo = (uint32_t) Q6_R_vextract_VR(v, lane);
    if (idx_type == HTP_TYPE_I64) {
        const HVX_Vector v_hi = Q6_V_vror_VR(v, 4);
        const uint32_t hi = (uint32_t) Q6_R_vextract_VR(v_hi, lane);
        return (hi == 0u) ? lo : UINT32_MAX;
    }
    return lo;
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

#ifndef DMA_MAX_2D_STRIDE
#if __HVX_ARCH__ < 75
#define DMA_MAX_2D_STRIDE 0xFFFFu
#else
#define DMA_MAX_2D_STRIDE 0x00FFFFFFu
#endif
#endif

#ifndef DMA_MAX_2D_ROW_SIZE
#define DMA_MAX_2D_ROW_SIZE DMA_MAX_2D_STRIDE
#endif

#ifndef DMA_SAFE_CHUNK_SIZE
#define DMA_SAFE_CHUNK_SIZE 0x00F00000u
#endif

static inline uint32_t get_rows_vec_any_nz(HVX_Vector v) {
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 64));
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 32));
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 16));
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v,  8));
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v,  4));
    return (uint32_t) Q6_R_vextract_VR(v, 0) != 0u;
}

// HVX VTCM gather for 32-bit SAMETYPE I32/F32 rows (I32 indices, ne00 in {1, 4}).
// Caller guarantees src_u/dst_u/idx_u are 128 B aligned, tmp_v holds 4 HVX vectors (512 B)
// in VTCM, ne01 >= 1, and s0_row_bytes = ne01 * ne00 * 4 <= 2 MiB.
static inline bool get_rows_bulk4_gather_hvx_i32(
    HVX_Vector * restrict     tmp_v,
    uint32_t * restrict       dst_u,
    const uint32_t * restrict src_u,
    const uint32_t * restrict idx_u,
    uint32_t ne00,
    uint32_t ne01,
    uint32_t len,
    uint32_t mu
) {
    const HVX_Vector v_lim  = Q6_V_vsplat_R((int32_t) (ne01 - 1u));
    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v_one  = Q6_V_vsplat_R(1);
    HVX_Vector v_oob = v_zero;
    uint32_t i = 0u;

    if (ne00 == 4u) {
        const HVX_Vector v_4  = Q6_V_vsplat_R(4);
        const HVX_Vector v_8  = Q6_V_vsplat_R(8);
        const HVX_Vector v_12 = Q6_V_vsplat_R(12);
        for (; i + 32u <= len; i += 32u) {
            const HVX_Vector     vr     = *(const HVX_Vector *) (idx_u + i);
            const HVX_VectorPred q_oob  = Q6_Q_vcmp_gt_VuwVuw(vr, v_lim);
            const HVX_Vector     v_safe = Q6_V_vmux_QVV(q_oob, v_zero, vr);
            v_oob = Q6_V_vor_VV(v_oob, Q6_V_vmux_QVV(q_oob, v_one, v_zero));
            const HVX_Vector v_off = Q6_Vw_vasl_VwR(v_safe, 4);
            // vgather-bounds-ok: v_safe <= ne01-1 and s0_row_bytes <= 2 MiB (ne00*4=16 B/row)
            Q6_vgather_ARMVw(tmp_v + 0, (size_t) src_u, mu, v_off);
            Q6_vgather_ARMVw(tmp_v + 1, (size_t) src_u, mu, Q6_Vw_vadd_VwVw(v_off, v_4));
            Q6_vgather_ARMVw(tmp_v + 2, (size_t) src_u, mu, Q6_Vw_vadd_VwVw(v_off, v_8));
            Q6_vgather_ARMVw(tmp_v + 3, (size_t) src_u, mu, Q6_Vw_vadd_VwVw(v_off, v_12));
            hvx_gather_sync(tmp_v + 3);
            const HVX_Vector w0 = tmp_v[0];
            const HVX_Vector w1 = tmp_v[1];
            const HVX_Vector w2 = tmp_v[2];
            const HVX_Vector w3 = tmp_v[3];
            const HVX_VectorPair vp01 = Q6_W_vshuff_VVR(w1, w0, -4);
            const HVX_VectorPair vp23 = Q6_W_vshuff_VVR(w3, w2, -4);
            const HVX_VectorPair q01  = Q6_W_vshuff_VVR(Q6_V_lo_W(vp23), Q6_V_lo_W(vp01), -8);
            const HVX_VectorPair q23  = Q6_W_vshuff_VVR(Q6_V_hi_W(vp23), Q6_V_hi_W(vp01), -8);
            HVX_Vector * vd = (HVX_Vector *) (dst_u + (size_t) i * 4u);
            vd[0] = Q6_V_lo_W(q01);
            vd[1] = Q6_V_hi_W(q01);
            vd[2] = Q6_V_lo_W(q23);
            vd[3] = Q6_V_hi_W(q23);
        }
    } else {
        // ne00 == 1u: batch up to 4 gathers in flight to hide VTCM gather latency
        for (; i + 128u <= len; i += 128u) {
            const HVX_Vector * vi = (const HVX_Vector *) (idx_u + i);
            const HVX_Vector vr0 = vi[0], vr1 = vi[1], vr2 = vi[2], vr3 = vi[3];
            const HVX_VectorPred q0 = Q6_Q_vcmp_gt_VuwVuw(vr0, v_lim);
            const HVX_VectorPred q1 = Q6_Q_vcmp_gt_VuwVuw(vr1, v_lim);
            const HVX_VectorPred q2 = Q6_Q_vcmp_gt_VuwVuw(vr2, v_lim);
            const HVX_VectorPred q3 = Q6_Q_vcmp_gt_VuwVuw(vr3, v_lim);
            const HVX_Vector s0 = Q6_V_vmux_QVV(q0, v_zero, vr0);
            const HVX_Vector s1 = Q6_V_vmux_QVV(q1, v_zero, vr1);
            const HVX_Vector s2 = Q6_V_vmux_QVV(q2, v_zero, vr2);
            const HVX_Vector s3 = Q6_V_vmux_QVV(q3, v_zero, vr3);
            v_oob = Q6_V_vor_VV(v_oob, Q6_V_vmux_QVV(q0, v_one, v_zero));
            v_oob = Q6_V_vor_VV(v_oob, Q6_V_vmux_QVV(q1, v_one, v_zero));
            v_oob = Q6_V_vor_VV(v_oob, Q6_V_vmux_QVV(q2, v_one, v_zero));
            v_oob = Q6_V_vor_VV(v_oob, Q6_V_vmux_QVV(q3, v_one, v_zero));
            // vgather-bounds-ok: s0..s3 <= ne01-1 and s0_row_bytes <= 2 MiB (ne00*4=4 B/row)
            Q6_vgather_ARMVw(tmp_v + 0, (size_t) src_u, mu, Q6_Vw_vasl_VwR(s0, 2));
            Q6_vgather_ARMVw(tmp_v + 1, (size_t) src_u, mu, Q6_Vw_vasl_VwR(s1, 2));
            Q6_vgather_ARMVw(tmp_v + 2, (size_t) src_u, mu, Q6_Vw_vasl_VwR(s2, 2));
            Q6_vgather_ARMVw(tmp_v + 3, (size_t) src_u, mu, Q6_Vw_vasl_VwR(s3, 2));
            hvx_gather_sync(tmp_v + 3);
            HVX_Vector * vd = (HVX_Vector *) (dst_u + i);
            vd[0] = tmp_v[0];
            vd[1] = tmp_v[1];
            vd[2] = tmp_v[2];
            vd[3] = tmp_v[3];
        }
        for (; i + 32u <= len; i += 32u) {
            const HVX_Vector     vr     = *(const HVX_Vector *) (idx_u + i);
            const HVX_VectorPred q_oob  = Q6_Q_vcmp_gt_VuwVuw(vr, v_lim);
            const HVX_Vector     v_safe = Q6_V_vmux_QVV(q_oob, v_zero, vr);
            v_oob = Q6_V_vor_VV(v_oob, Q6_V_vmux_QVV(q_oob, v_one, v_zero));
            // vgather-bounds-ok: v_safe <= ne01-1 and s0_row_bytes <= 2 MiB (ne00*4=4 B/row)
            Q6_vgather_ARMVw(tmp_v + 0, (size_t) src_u, mu, Q6_Vw_vasl_VwR(v_safe, 2));
            hvx_gather_sync(tmp_v + 0);
            *(HVX_Vector *) (dst_u + i) = tmp_v[0];
        }
    }

    if (__builtin_expect(get_rows_vec_any_nz(v_oob) != 0u, 0)) {
        return true;
    }
    for (; i < len; ++i) {
        const uint32_t row = idx_u[i];
        if (__builtin_expect(row >= ne01, 0)) {
            return true;
        }
        const uint32_t * restrict sp = src_u + (size_t) row * ne00;
        uint32_t * restrict       dp = dst_u + (size_t) i * ne00;
        for (uint32_t e = 0; e < ne00; ++e) {
            dp[e] = sp[e];
        }
    }
    return false;
}

struct get_rows_bulk4_context {
    struct htp_ops_context * octx;
    uint8_t * vtcm_tmp;      // n_hvx * 512 B at VTCM offset 0 (NULL when scalar)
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
    bool      use_hvx_vgather;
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

        const bool use_hvx_vgather = bctx->use_hvx_vgather;
        HVX_Vector * tmp_v = use_hvx_vgather ? (HVX_Vector *) (bctx->vtcm_tmp + (size_t) ith * 512u) : NULL;

        if (use_hvx_vgather) {
            oob = get_rows_bulk4_gather_hvx_i32(tmp_v, dst_u, src_u, (const uint32_t *) idx_b,
                                                ne00, ne01, ne10, bctx->s0_row_bytes - 1u);
        } else if (!is_i64) {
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

struct get_rows_bulk4_1d_context {
    struct htp_ops_context * octx;
    uint8_t * vtcm_tmp;     // n_hvx * 512 B at VTCM offset 0 (NULL when scalar)
    uint8_t * vtcm_table;   // shared table (ne02 == 1)
    uint8_t * vtcm_threads;
    uint32_t  ne00;
    uint32_t  ne01;
    uint32_t  ne10;
    uint32_t  tile_n;       // chunk length in indices, multiple of 32
    uint32_t  elem_size;    // 4 (I32) or 8 (I64)
    uint32_t  s0_row_bytes;
    size_t    s1_slot_bytes;
    size_t    dst_slot_bytes;
    size_t    hvx_stride_bytes;
    bool      is_i64;
    bool      use_hvx_vgather;
    atomic_uint oob_flag;
};

// Multi-threaded ne10-chunked fast path for shared-table (ne02==1, ne11==1) SAMETYPE I32/F32 GET_ROWS.
// Fixes two defects in bulk4: (1) bulk_n_hvx=min(ne11,n_hvx) dropped ne11==1 to 1/8 threads with
// uncached scalar VTCM loads (~8x slower than 8T fallback on SM8850), and (2) unchunked double-buffered
// s1/dst exceeded 7.5 MiB VTCM for ne10>=200K. Uses HVX Q6_vgather_ARMVw for I32 ne00 in {1,4} when
// s0_row_bytes <= 2 MiB (vgather-bounds-ok), and chunked multi-thread scalar gather otherwise.
static void get_rows_thread_bulk4_1d(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct get_rows_bulk4_1d_context * bctx = (struct get_rows_bulk4_1d_context *) data;
    struct htp_ops_context           * octx = bctx->octx;

    const uint32_t ne00      = bctx->ne00;
    const uint32_t ne01      = bctx->ne01;
    const uint32_t ne10      = bctx->ne10;
    const uint32_t tile_n    = bctx->tile_n;
    const uint32_t elem_size = bctx->elem_size;
    const uint32_t row_bytes = ne00 * 4u;

    const uint32_t n_vec32     = (ne10 + 31u) >> 5;
    const uint32_t v32_per_hvx = (n_vec32 + nth - 1u) / nth;
    const uint32_t i0          = (v32_per_hvx * ith) << 5;
    if (i0 >= ne10) {
        return;
    }
    const uint32_t i1       = MIN(i0 + (v32_per_hvx << 5), ne10);
    const uint32_t n_rows   = i1 - i0;
    const uint32_t n_chunks = (n_rows + tile_n - 1u) / tile_n;

    dma_queue * dma_q = th->dma_q;
    uint8_t * hbase    = bctx->vtcm_threads + (size_t) ith * bctx->hvx_stride_bytes;
    uint8_t * v_s1[2]  = { hbase, hbase + bctx->s1_slot_bytes };
    uint8_t * v_dst[2] = {
        hbase + 2u * bctx->s1_slot_bytes,
        hbase + 2u * bctx->s1_slot_bytes + bctx->dst_slot_bytes
    };

    const dma_addr_t src1_base = octx->src[1]->data + (uint64_t) i0 * elem_size;
    const dma_addr_t dst_base  = octx->dst->data    + (uint64_t) i0 * row_bytes;
    const uint32_t * restrict src_u = (const uint32_t *) bctx->vtcm_table;
    const bool is_i64          = bctx->is_i64;
    const bool use_hvx_vgather = bctx->use_hvx_vgather;

    HVX_Vector * tmp_v = use_hvx_vgather ? (HVX_Vector *) (bctx->vtcm_tmp + (size_t) ith * 512u) : NULL;
    const uint32_t mu  = bctx->s0_row_bytes - 1u;

    // Prologue: prefetch up to 2 index chunks
    for (uint32_t p = 0; p < n_chunks && p < 2u; ++p) {
        const uint32_t off   = p * tile_n;
        const uint32_t c_len = MIN(tile_n, n_rows - off);
        const uint32_t s1_b  = c_len * elem_size;
        dma_queue_push(dma_q, dma_make_data(v_s1[p], src1_base + (uint64_t) off * elem_size),
                       bctx->s1_slot_bytes, s1_b, s1_b, 1);
    }

    for (uint32_t k = 0; k < n_chunks; ++k) {
        const uint32_t s     = k & 1u;
        const uint32_t off   = k * tile_n;
        const uint32_t c_len = MIN(tile_n, n_rows - off);

        if (k >= 2u) {
            dma_queue_pop(dma_q); // wait for W_{k-2}, freeing v_dst[s]
        }
        dma_queue_pop(dma_q);     // wait for R_k, filling v_s1[s]

        uint32_t * restrict dst_u = (uint32_t *) v_dst[s];
        bool oob = false;

        if (use_hvx_vgather) {
            oob = get_rows_bulk4_gather_hvx_i32(tmp_v, dst_u, src_u, (const uint32_t *) v_s1[s],
                                                ne00, ne01, c_len, mu);
        } else if (!is_i64) {
            const uint32_t * restrict idx_u = (const uint32_t *) v_s1[s];
            for (uint32_t i = 0; i < c_len; ++i) {
                const uint32_t row = idx_u[i];
                if (__builtin_expect(row >= ne01, 0)) { oob = true; break; }
                const uint32_t * restrict sp = src_u + (size_t) row * ne00;
                uint32_t * restrict       dp = dst_u + (size_t) i * ne00;
                for (uint32_t e = 0; e < ne00; ++e) {
                    dp[e] = sp[e];
                }
            }
        } else {
            const uint64_t * restrict idx_u = (const uint64_t *) v_s1[s];
            for (uint32_t i = 0; i < c_len; ++i) {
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

        const uint32_t dst_b = c_len * row_bytes;
        dma_queue_push(dma_q, dma_make_data(dst_base + (uint64_t) off * row_bytes, v_dst[s]),
                       dst_b, bctx->dst_slot_bytes, dst_b, 1);

        if (k + 2u < n_chunks) {
            const uint32_t p_off = (k + 2u) * tile_n;
            const uint32_t p_len = MIN(tile_n, n_rows - p_off);
            const uint32_t p_b   = p_len * elem_size;
            dma_queue_push(dma_q, dma_make_data(v_s1[s], src1_base + (uint64_t) p_off * elem_size),
                           bctx->s1_slot_bytes, p_b, p_b, 1);
        }
    }

    dma_queue_flush(dma_q);
}

struct get_rows_flat_task {
    dma_addr_t src0_data;
    dma_addr_t dst_data;
};

static inline dma_addr_t get_rows_calc_dst_addr(
    const struct htp_ops_context * octx,
    const struct get_rows_context * grctx,
    uint32_t i
) {
    if (__builtin_expect(grctx->dst_is_flat, 1)) {
        return octx->dst->data + (uint64_t) i * octx->dst->nb[1];
    }
    const struct htp_get_rows_kernel_params * kparams = grctx->kparams;
    const uint32_t ne10 = octx->src[1]->ne[0];
    const uint32_t ne11 = octx->src[1]->ne[1];
    const uint32_t i12  = fastdiv(i, &kparams->div_ne10_ne11);
    const uint32_t rem  = i - i12 * ne11 * ne10;
    const uint32_t i11  = fastdiv(rem, &kparams->div_ne10);
    const uint32_t i10  = rem - i11 * ne10;
    return octx->dst->data + (uint64_t) i10 * octx->dst->nb[1] + (uint64_t) i11 * octx->dst->nb[2] + (uint64_t) i12 * octx->dst->nb[3];
}

static inline struct get_rows_flat_task get_rows_flat_calc_task(
    const struct htp_ops_context * octx,
    struct get_rows_context * grctx,
    uint32_t i,
    bool need_src0
) {
    struct get_rows_flat_task task;
    task.src0_data = 0;

    if (__builtin_expect(grctx->src1_is_1d && grctx->dst_is_flat, 1)) {
        task.dst_data = octx->dst->data + (uint64_t) i * octx->dst->nb[1];
        if (need_src0) {
            const uint32_t ne01 = octx->src[0]->ne[1];
            uint32_t i01 = grctx->read_index(grctx->src1_data, i, grctx->idx_type);
            if (__builtin_expect(i01 >= ne01, 0)) {
                atomic_store_explicit(&grctx->oob_flag, 1u, memory_order_relaxed);
                i01 = 0;
            }
            task.src0_data = octx->src[0]->data + (uint64_t) i01 * octx->src[0]->nb[1];
        }
        return task;
    }

    const struct htp_get_rows_kernel_params * kparams = grctx->kparams;
    get_rows_preamble;

    const uint32_t i12 = fastdiv(i, &kparams->div_ne10_ne11);
    const uint32_t rem = i - i12 * ne11 * ne10;
    const uint32_t i11 = fastdiv(rem, &kparams->div_ne10);
    const uint32_t i10 = rem - i11 * ne10;

    task.dst_data = octx->dst->data + (uint64_t) i10 * nb1 + (uint64_t) i11 * nb2 + (uint64_t) i12 * nb3;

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

        task.src0_data = octx->src[0]->data + (uint64_t) i01 * nb01 + (uint64_t) i02 * nb02 + (uint64_t) i03 * nb03;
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

// Tile-grouped + duplicate-deduped worker for HTP_GET_ROWS_KERNEL_TILED (ne02==1 && ne03==1).
// Each unique 32-row column tile is DMA'd from DDR ONCE and shared across all requested rows
// falling inside that tile; exact duplicate row indices are dequantized ONCE and DMA-written
// to every matching destination row. Dynamic atomic work-stealing balances skewed tiles.
static void get_rows_thread_tiled_grouped(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct get_rows_context * grctx = (struct get_rows_context *) data;
    struct htp_ops_context * octx   = grctx->octx;

    const uint32_t n_unique = grctx->grp_n_unique;
    uint32_t cur_u = atomic_fetch_add_explicit(&grctx->grp_next_tile, 1u, memory_order_relaxed);
    if (cur_u >= n_unique) {
        return;
    }

    const uint32_t ne00      = octx->src[0]->ne[0];
    const uint32_t tile_k    = htp_tensor_get_tile_k(octx->src[0]->type);
    const uint32_t n_k_tiles = (ne00 + tile_k - 1u) / tile_k;
    const uint32_t tile_size   = grctx->tile_size;
    const uint32_t tile_stride = grctx->tile_stride;
    const uint32_t dst_bytes   = grctx->dst_row_size;
    const uint64_t col_tile_bytes = (uint64_t) n_k_tiles * tile_size;
    const dma_addr_t src0_base = octx->src[0]->data;
    get_rows_tiled_compute_fn_t compute_tiled = grctx->compute_tiled;

    const struct htp_get_rows_vtcm_layout * vtcm_layout = &grctx->vtcm_layout;
    uint8_t * src_spad[2];
    float   * dst_spad[2];
    src_spad[0] = VTCM_LAYOUT_PTR(uint8_t, grctx->vtcm_base, vtcm_layout->off_src0) + ith * vtcm_layout->src0_bytes_per_hvx;
    src_spad[1] = src_spad[0] + vtcm_layout->src0_spad_half_size;
    dst_spad[0] = (float *) (VTCM_LAYOUT_PTR(uint8_t, grctx->vtcm_base, vtcm_layout->off_dst) + ith * vtcm_layout->dst_bytes_per_hvx);
    dst_spad[1] = (float *) ((uint8_t *) dst_spad[0] + vtcm_layout->dst_spad_half_size);

    const uint32_t * restrict unique_tiles = grctx->grp_unique_tiles;
    const uint16_t * restrict tile_off     = grctx->grp_tile_off;
    const uint16_t * restrict tile_tasks   = grctx->grp_tile_tasks;
    const uint8_t  * restrict tile_rows    = grctx->grp_tile_rows;

    dma_queue * dma_q = th->dma_q;
    struct htp_thread_trace * tr = th->trace;

    // Strict FIFO queue state tracking: [d_before_nxt DSTs] [optional 1 SRC(nxt)] [d_after_nxt DSTs]
    uint8_t  dst_slot_fifo[256];
    uint8_t  fifo_head = 0u;
    uint8_t  fifo_tail = 0u;
    uint32_t slot_inflight[2] = { 0u, 0u };
    uint32_t d_before_nxt = 0u;
    uint32_t d_after_nxt  = 0u;
    bool     nxt_in_q     = false;

    #define GRP_POP_ONE()                                              \
        do {                                                           \
            dma_queue_pop(dma_q);                                      \
            if (d_before_nxt > 0u) {                                   \
                d_before_nxt--;                                        \
                slot_inflight[dst_slot_fifo[fifo_head++]]--;           \
            } else if (nxt_in_q) {                                     \
                nxt_in_q = false;                                      \
                d_before_nxt += d_after_nxt;                           \
                d_after_nxt = 0u;                                      \
            } else {                                                   \
                d_after_nxt--;                                         \
                slot_inflight[dst_slot_fifo[fifo_head++]]--;           \
            }                                                          \
        } while (0)

    uint32_t cur_slot = 0u;
    uint32_t d_slot   = 0u;

    // Prime first unique column tile
    dma_queue_push(dma_q,
                   dma_make_data(src_spad[0], src0_base + (uint64_t) unique_tiles[cur_u] * col_tile_bytes),
                   tile_stride, tile_size, tile_size, n_k_tiles);
    nxt_in_q = true;

    while (1) {
        // Wait for SRC(cur_u) to arrive (draining any DSTs queued ahead of it)
        while (nxt_in_q) {
            GRP_POP_ONE();
        }
        // Any remaining DSTs are now ahead of the next SRC we are about to push
        d_before_nxt += d_after_nxt;
        d_after_nxt   = 0u;

        // Immediately claim & prefetch next unique column tile into src_spad[cur_slot ^ 1]
        const uint32_t nxt_u = atomic_fetch_add_explicit(&grctx->grp_next_tile, 1u, memory_order_relaxed);
        const bool has_nxt   = (nxt_u < n_unique);
        if (has_nxt) {
            while (d_before_nxt >= 128u ||
                   !dma_queue_push(dma_q,
                                   dma_make_data(src_spad[cur_slot ^ 1u], src0_base + (uint64_t) unique_tiles[nxt_u] * col_tile_bytes),
                                   tile_stride, tile_size, tile_size, n_k_tiles)) {
                GRP_POP_ONE();
            }
            nxt_in_q = true;
        }

        const uint8_t * cur_src = src_spad[cur_slot];
        uint32_t p     = tile_off[cur_u];
        uint32_t p_end = tile_off[cur_u + 1u];

        while (p < p_end) {
            const uint32_t row = tile_rows[p];
            // Wait until previous DST DMAs reading dst_spad[d_slot] complete
            while (slot_inflight[d_slot] > 0u) {
                GRP_POP_ONE();
            }

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) tile_tasks[p]);
            compute_tiled(dst_spad[d_slot], cur_src, n_k_tiles, tile_stride, row);
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) tile_tasks[p]);

            // Emit writeback DMA for every task sharing (cur_u, row) without re-dequantizing
            while (p < p_end && tile_rows[p] == row) {
                const dma_addr_t dst_addr = get_rows_calc_dst_addr(octx, grctx, tile_tasks[p]);
                while ((uint8_t) (fifo_tail - fifo_head) >= 128u ||
                       !dma_queue_push(dma_q,
                                       dma_make_data(dst_addr, dst_spad[d_slot]),
                                       dst_bytes, vtcm_layout->dst_spad_half_size, dst_bytes, 1)) {
                    GRP_POP_ONE();
                }
                dst_slot_fifo[fifo_tail++] = (uint8_t) d_slot;
                slot_inflight[d_slot]++;
                if (nxt_in_q) {
                    d_after_nxt++;
                } else {
                    d_before_nxt++;
                }
                p++;
            }
            d_slot ^= 1u;
        }

        if (!has_nxt) {
            break;
        }
        cur_u = nxt_u;
        cur_slot ^= 1u;
    }

    #undef GRP_POP_ONE
    dma_queue_flush(dma_q);
}

// Mirror DMA-packed src1 from uncached VTCM into L1D/L2-cached ddr_spad so workers can read
// scalar indices at 1 cycle instead of ~35-cycle uncached VTCM loads.
// Uses a pure scalar loop (no HVX instructions on the main dispatcher thread, no libc memcpy
// HVX surprises) so writes stay 100% scalar L1D-coherent across all Hexagon SMT threads.
static inline void get_rows_mirror_src1_to_ddr_spad(
        uint8_t * restrict ddr_src1, const uint8_t * restrict vtcm_src1, size_t src1_bytes) {
    uint32_t * restrict dst32       = (uint32_t *) ddr_src1;
    const uint32_t * restrict src32 = (const uint32_t *) vtcm_src1;
    const size_t n32                = src1_bytes >> 2;
    #pragma clang loop vectorize(disable)
    for (size_t i = 0; i < n32; ++i) {
        uint32_t v = src32[i];
        __asm__ volatile("" : "+r"(v)); // prevent LoopIdiomRecognize lowering to libc memcpy
        dst32[i] = v;
    }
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
            case HTP_TYPE_Q2_0:   dequant_fn = hvx_dequantize_row_flat_q2_0_f32;   break;
            case HTP_TYPE_IQ2_NL:     dequant_fn = hvx_dequantize_row_flat_iq2_nl_f32;     break;
            case HTP_TYPE_IQ3_NL:     dequant_fn = hvx_dequantize_row_flat_iq3_nl_f32;     break;
            case HTP_TYPE_IQ2_NL_G16: dequant_fn = hvx_dequantize_row_flat_iq2_nl_g16_f32; break;
            case HTP_TYPE_IQ3_NL_G16: dequant_fn = hvx_dequantize_row_flat_iq3_nl_g16_f32; break;
            case HTP_TYPE_IQ5_NL_G16: dequant_fn = hvx_dequantize_row_flat_iq5_nl_g16_f32; break;
            case HTP_TYPE_Q8_0: dequant_fn = hvx_dequantize_row_flat_q8_0_f32; break;
            case HTP_TYPE_Q4_0:   dequant_fn = hvx_dequantize_row_flat_q4_0_f32;   break;
            case HTP_TYPE_TQ4_0:  dequant_fn = hvx_dequantize_row_flat_tq4_0_f32;  break;
            case HTP_TYPE_TQ3_0:  dequant_fn = hvx_dequantize_row_flat_tq3_0_f32;  break;
            case HTP_TYPE_IQ4_NL: dequant_fn = hvx_dequantize_row_flat_iq4_nl_f32; break;
            case HTP_TYPE_Q5_0:   dequant_fn = hvx_dequantize_row_flat_q5_0_f32;   break;
            case HTP_TYPE_Q5_1:   dequant_fn = hvx_dequantize_row_flat_q5_1_f32;   break;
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

struct get_rows_transpose_context {
    struct htp_ops_context *                     octx;
    const struct htp_get_rows_kernel_params *    kparams;
    struct htp_get_rows_transpose_vtcm_layout    vtcm_layout;
    uint8_t *                                    vtcm_base;
    const void *                                 src1_data;
    get_rows_read_index_fn_t                     read_index;
    get_rows_flat_compute_fn_t                   compute_flat;
    get_rows_tiled_compute_fn_t                  compute_tiled;
    uint32_t                                     n_m_tiles_per_b;
    uint32_t                                     total_tiles;
    uint32_t                                     tile_size;
    uint32_t                                     tile_stride;
    uint32_t                                     n_k_tiles;
    uint32_t                                     src0_row_size;
    int                                          idx_type;
    bool                                         tiled;
    bool                                         is_f32;
    bool                                         src1_in_ddr;
    atomic_uint                                  next_tile;
    atomic_uint                                  oob_flag;
};

static __attribute__((noinline)) void get_rows_transpose_sort_ord(
        uint8_t * ord, const uint32_t * rows, uint32_t m_tile) {
    for (uint32_t i = 0; i < m_tile; ++i) {
        ord[i] = (uint8_t) i;
    }
    for (uint32_t i = 1; i < m_tile; ++i) {
        const uint8_t  key_o = ord[i];
        const uint32_t key_r = rows[key_o];
        int32_t j = (int32_t) i - 1;
        while (j >= 0 && rows[ord[j]] > key_r) {
            ord[j + 1] = ord[j];
            j--;
        }
        ord[j + 1] = key_o;
    }
}

static void get_rows_thread_transpose(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct get_rows_transpose_context * tctx = (struct get_rows_transpose_context *) data;
    struct htp_ops_context *            octx = tctx->octx;
    const struct htp_tensor *           src0 = octx->src[0];
    const struct htp_tensor *           dst  = octx->dst;
    const struct htp_get_rows_transpose_vtcm_layout * L = &tctx->vtcm_layout;

    const uint32_t D         = src0->ne[0];
    const uint32_t ne01      = src0->ne[1];
    const uint32_t N0        = dst->ne[0];
    const uint32_t m_tile    = L->m_tile;
    const uint32_t d_chunk   = L->d_chunk;
    const uint32_t out_stride = m_tile * (uint32_t) sizeof(float);
    const uint32_t tmp_stride = (uint32_t) L->tmp_row_stride;
    const uint32_t n_m_per_b  = tctx->n_m_tiles_per_b;
    const uint32_t total_tiles = tctx->total_tiles;
    const bool     tiled      = tctx->tiled;
    const bool     is_f32     = tctx->is_f32;
    const bool     is_i64     = (tctx->idx_type == HTP_TYPE_I64);
    const bool     src1_ddr   = tctx->src1_in_ddr;

    uint8_t * src_spad[2];
    src_spad[0] = VTCM_LAYOUT_PTR(uint8_t, tctx->vtcm_base, L->off_src0) + ith * L->src0_bytes_per_hvx;
    src_spad[1] = src_spad[0] + L->src0_slot_bytes;
    uint8_t * tmp_buf = VTCM_LAYOUT_PTR(uint8_t, tctx->vtcm_base, L->off_tmp) + ith * L->tmp_bytes_per_hvx;
    uint8_t * out_buf[2];
    out_buf[0] = VTCM_LAYOUT_PTR(uint8_t, tctx->vtcm_base, L->off_out) + ith * L->out_bytes_per_hvx;
    out_buf[1] = out_buf[0] + L->out_slot_bytes;

    const dma_addr_t src0_base      = src0->data;
    const uint32_t   nb01           = src0->nb[1];
    const uint32_t   src0_row_size  = tctx->src0_row_size;
    const uint32_t   tile_size      = tctx->tile_size;
    const uint32_t   tile_stride    = tctx->tile_stride;
    const uint32_t   n_k_tiles      = tctx->n_k_tiles;
    const uint64_t   col_tile_bytes = (uint64_t) n_k_tiles * tile_size;

    dma_queue * dma_q = th->dma_q;
    struct htp_thread_trace * tr = th->trace;

    uint32_t rows[HTP_GET_ROWS_TRANSPOSE_MAX_MTILE];
    uint8_t  ord[HTP_GET_ROWS_TRANSPOSE_MAX_MTILE];
    uint32_t run_key[HTP_GET_ROWS_TRANSPOSE_MAX_MTILE];
    uint8_t  run_end[HTP_GET_ROWS_TRANSPOSE_MAX_MTILE];

    while (1) {
        const uint32_t t = atomic_fetch_add_explicit(&tctx->next_tile, 1u, memory_order_relaxed);
        if (t >= total_tiles) {
            break;
        }
        if (__builtin_expect(atomic_load_explicit(&tctx->oob_flag, memory_order_relaxed) != 0u, 0)) {
            break;
        }

        const uint32_t b      = fastdiv(t, &tctx->kparams->div_ne10);
        const uint32_t mt     = t - b * n_m_per_b;
        const uint32_t m_base = mt * m_tile;
        const uint32_t idx0   = b * N0 + m_base;

        // Read and OOB-validate all m_tile indices
        bool oob = false;
        if (src1_ddr) {
            if (is_i64) {
                const uint64_t * p = (const uint64_t *) tctx->src1_data + idx0;
                for (uint32_t r = 0; r < m_tile; ++r) {
                    const uint64_t raw = p[r];
                    if (__builtin_expect(raw >= (uint64_t) ne01, 0)) { oob = true; break; }
                    rows[r] = (uint32_t) raw;
                }
            } else {
                const uint32_t * p = (const uint32_t *) tctx->src1_data + idx0;
                for (uint32_t r = 0; r < m_tile; ++r) {
                    const uint32_t raw = p[r];
                    if (__builtin_expect(raw >= ne01, 0)) { oob = true; break; }
                    rows[r] = raw;
                }
            }
        } else {
            for (uint32_t r = 0; r < m_tile; ++r) {
                const uint32_t raw = tctx->read_index(tctx->src1_data, idx0 + r, tctx->idx_type);
                if (__builtin_expect(raw >= ne01, 0)) { oob = true; break; }
                rows[r] = raw;
            }
        }
        if (__builtin_expect(oob, 0)) {
            atomic_store_explicit(&tctx->oob_flag, 1u, memory_order_relaxed);
            break;
        }

        // Sort local indices to coalesce shared 32-row column tiles (tiled) and exact duplicates (both)
        get_rows_transpose_sort_ord(ord, rows, m_tile);

        uint32_t n_runs = 0u;
        {
            uint32_t k = 0u;
            while (k < m_tile) {
                const uint32_t key = tiled ? (rows[ord[k]] >> 5) : rows[ord[k]];
                uint32_t ke = k + 1u;
                while (ke < m_tile && (tiled ? (rows[ord[ke]] >> 5) : rows[ord[ke]]) == key) {
                    ke++;
                }
                run_key[n_runs] = key;
                run_end[n_runs] = (uint8_t) ke;
                n_runs++;
                k = ke;
            }
        }

        // Phase 1: Double-buffered DMA + HVX dequant into tmp_buf[m_tile][D]
        if (tiled) {
            dma_queue_push(dma_q,
                           dma_make_data(src_spad[0], src0_base + (uint64_t) run_key[0] * col_tile_bytes),
                           tile_stride, tile_size, tile_size, n_k_tiles);
        } else {
            dma_queue_push(dma_q,
                           dma_make_data(src_spad[0], src0_base + (uint64_t) run_key[0] * nb01),
                           L->src0_slot_bytes, src0_row_size, src0_row_size, 1);
        }

        uint32_t rs = 0u;
        for (uint32_t u = 0; u < n_runs; ++u) {
            const uint32_t cur_slot = u & 1u;
            dma_queue_pop(dma_q);
            if (u + 1u < n_runs) {
                const uint32_t nxt_slot = cur_slot ^ 1u;
                if (tiled) {
                    dma_queue_push(dma_q,
                                   dma_make_data(src_spad[nxt_slot], src0_base + (uint64_t) run_key[u + 1u] * col_tile_bytes),
                                   tile_stride, tile_size, tile_size, n_k_tiles);
                } else {
                    dma_queue_push(dma_q,
                                   dma_make_data(src_spad[nxt_slot], src0_base + (uint64_t) run_key[u + 1u] * nb01),
                                   L->src0_slot_bytes, src0_row_size, src0_row_size, 1);
                }
            }

            const uint32_t re = run_end[u];
            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) t);
            if (tiled) {
                for (uint32_t k = rs; k < re; ++k) {
                    const uint32_t r = ord[k];
                    float * dst_row = (float *) (tmp_buf + (size_t) r * tmp_stride);
                    if (k > rs && rows[r] == rows[ord[k - 1u]]) {
                        const float * prev_row = (const float *) (tmp_buf + (size_t) ord[k - 1u] * tmp_stride);
                        hvx_mean_pool_copy_f32(dst_row, prev_row, D);
                    } else {
                        tctx->compute_tiled(dst_row, src_spad[cur_slot], n_k_tiles, tile_stride, rows[r] & 31u);
                    }
                }
            } else {
                const uint32_t r0 = ord[rs];
                float * dst_row0 = (float *) (tmp_buf + (size_t) r0 * tmp_stride);
                if (is_f32) {
                    hvx_mean_pool_copy_f32(dst_row0, (const float *) src_spad[cur_slot], D);
                } else {
                    tctx->compute_flat(dst_row0, src_spad[cur_slot], D);
                }
                for (uint32_t k = rs + 1u; k < re; ++k) {
                    float * dst_row = (float *) (tmp_buf + (size_t) ord[k] * tmp_stride);
                    hvx_mean_pool_copy_f32(dst_row, dst_row0, D);
                }
            }
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) t);
            rs = re;
        }

        // Phase 2: 32x32 HVX vshuff transpose + double-buffered 2D burst DMA writeback to [N0, D, B]
        uint32_t out_inflight[2] = { 0u, 0u };
        const dma_addr_t dst_b_base = dst->data + (uint64_t) b * dst->nb[2] + (uint64_t) m_base * sizeof(float);
        for (uint32_t d0 = 0u, step = 0u; d0 < D; d0 += d_chunk, ++step) {
            const uint32_t buf   = step & 1u;
            const uint32_t cur_d = MIN(d_chunk, D - d0);
            if (out_inflight[buf]) {
                dma_queue_pop(dma_q);
                out_inflight[buf] = 0u;
            }

            uint8_t * cur_out = out_buf[buf];
            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) (t + step));
            for (uint32_t m_sub = 0u; m_sub < m_tile; m_sub += 32u) {
                const uint8_t * s_m = tmp_buf + (size_t) m_sub * tmp_stride + (size_t) d0 * sizeof(float);
                uint8_t *       d_m = cur_out + (size_t) m_sub * sizeof(float);
                for (uint32_t d_sub = 0u; d_sub < cur_d; d_sub += 32u) {
                    hvx_transpose_32x32_f32_aa(d_m + (size_t) d_sub * out_stride, out_stride,
                                               s_m + (size_t) d_sub * sizeof(float), tmp_stride);
                }
            }
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) (t + step));

            const dma_addr_t dst_addr = dst_b_base + (uint64_t) d0 * dst->nb[1];
            dma_queue_push(dma_q, dma_make_data(dst_addr, cur_out),
                           dst->nb[1], out_stride, out_stride, cur_d);
            out_inflight[buf] = 1u;
        }
        dma_queue_flush(dma_q);
    }
}

static int op_get_rows_transpose(struct htp_ops_context * octx, const struct htp_get_rows_kernel_params * kparams) {
    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * src1 = octx->src[1];
    const struct htp_tensor * dst  = octx->dst;

    if (!src0 || !src1 || !dst || dst->type != HTP_TYPE_F32) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (src1->type != HTP_TYPE_I32 && src1->type != HTP_TYPE_I64) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (octx->ctx->mdev.count > 1) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const uint32_t D      = src0->ne[0];
    const uint32_t N0     = dst->ne[0];
    const uint32_t B      = dst->ne[2];
    const uint32_t m_tile = kparams->pool_ratio;
    const bool     tiled  = (kparams->flags & HTP_GET_ROWS_FLAG_TRANSPOSE_TILED) != 0u;

    const uint64_t expected_tasks = (uint64_t) N0 * (uint64_t) B;
    const uint64_t src1_elems     = (uint64_t) src1->ne[0] * (uint64_t) src1->ne[1] *
                                    (uint64_t) src1->ne[2] * (uint64_t) src1->ne[3];
    if (D == 0u || (D & 31u) != 0u || src0->ne[1] == 0u || src0->ne[2] != 1u || src0->ne[3] != 1u ||
        N0 == 0u || (N0 & 31u) != 0u || dst->ne[1] != D || B == 0u || dst->ne[3] != 1u ||
        dst->nb[0] != sizeof(float) || tiled != htp_tensor_is_tiled(src0) ||
        (uint64_t) kparams->total_tasks != expected_tasks || src1_elems != expected_tasks ||
        m_tile == 0u || (m_tile & 31u) != 0u || m_tile > HTP_GET_ROWS_TRANSPOSE_MAX_MTILE ||
        (N0 % m_tile) != 0u || dst->nb[1] > DMA_MAX_2D_STRIDE) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const uint32_t src0_row_size = htp_tensor_get_row_size(src0->type, D);
    if (src0_row_size == 0u) {
        return HTP_STATUS_NO_SUPPORT;
    }

    get_rows_flat_compute_fn_t  compute_flat  = NULL;
    get_rows_tiled_compute_fn_t compute_tiled = NULL;
    uint32_t tile_size   = 0u;
    uint32_t tile_stride = 0u;
    uint32_t n_k_tiles   = 0u;
    const bool is_f32    = (!tiled && src0->type == HTP_TYPE_F32);

    if (tiled) {
        switch (src0->type) {
            case HTP_TYPE_F16:  compute_tiled = hvx_dequantize_row_tiled_f16_f32;  break;
            case HTP_TYPE_Q1_0: compute_tiled = hvx_dequantize_row_tiled_q1_0_f32; break;
            case HTP_TYPE_Q2_0:   compute_tiled = hvx_dequantize_row_tiled_q2_0_f32;   break;
            case HTP_TYPE_IQ2_NL:     compute_tiled = hvx_dequantize_row_tiled_iq2_nl_f32;     break;
            case HTP_TYPE_IQ3_NL:     compute_tiled = hvx_dequantize_row_tiled_iq3_nl_f32;     break;
            case HTP_TYPE_IQ2_NL_G16: compute_tiled = hvx_dequantize_row_tiled_iq2_nl_g16_f32; break;
            case HTP_TYPE_IQ3_NL_G16: compute_tiled = hvx_dequantize_row_tiled_iq3_nl_g16_f32; break;
            case HTP_TYPE_IQ5_NL_G16: compute_tiled = hvx_dequantize_row_tiled_iq5_nl_g16_f32; break;
            case HTP_TYPE_Q8_0: compute_tiled = hvx_dequantize_row_tiled_q8_0_f32; break;
            case HTP_TYPE_Q4_0:   compute_tiled = hvx_dequantize_row_tiled_q4_0_f32;   break;
            case HTP_TYPE_IQ4_NL: compute_tiled = hvx_dequantize_row_tiled_iq4_nl_f32; break;
            case HTP_TYPE_Q5_0:   compute_tiled = hvx_dequantize_row_tiled_q5_0_f32;   break;
            case HTP_TYPE_Q4_K: compute_tiled = hvx_dequantize_row_tiled_q4_k_f32; break;
            case HTP_TYPE_Q5_1:
            case HTP_TYPE_Q5_K: compute_tiled = hvx_dequantize_row_tiled_q5_k_f32; break;
            case HTP_TYPE_Q6_K: compute_tiled = hvx_dequantize_row_tiled_q6_k_f32; break;
            default:            return HTP_STATUS_NO_SUPPORT;
        }
        const uint32_t tile_k = htp_tensor_get_tile_k(src0->type);
        n_k_tiles   = (D + tile_k - 1u) / tile_k;
        tile_size   = htp_tensor_get_tile_size(src0->type);
        tile_stride = htp_tensor_get_tile_padded_size(src0->type);
    } else if (!is_f32) {
        switch (src0->type) {
            case HTP_TYPE_F16:  compute_flat = hvx_dequantize_row_flat_f16_f32;  break;
            case HTP_TYPE_BF16: compute_flat = hvx_dequantize_row_flat_bf16_f32; break;
            case HTP_TYPE_Q1_0: compute_flat = hvx_dequantize_row_flat_q1_0_f32; break;
            case HTP_TYPE_Q2_0:   compute_flat = hvx_dequantize_row_flat_q2_0_f32;   break;
            case HTP_TYPE_IQ2_NL:     compute_flat = hvx_dequantize_row_flat_iq2_nl_f32;     break;
            case HTP_TYPE_IQ3_NL:     compute_flat = hvx_dequantize_row_flat_iq3_nl_f32;     break;
            case HTP_TYPE_IQ2_NL_G16: compute_flat = hvx_dequantize_row_flat_iq2_nl_g16_f32; break;
            case HTP_TYPE_IQ3_NL_G16: compute_flat = hvx_dequantize_row_flat_iq3_nl_g16_f32; break;
            case HTP_TYPE_IQ5_NL_G16: compute_flat = hvx_dequantize_row_flat_iq5_nl_g16_f32; break;
            case HTP_TYPE_Q8_0: compute_flat = hvx_dequantize_row_flat_q8_0_f32; break;
            case HTP_TYPE_Q4_0:   compute_flat = hvx_dequantize_row_flat_q4_0_f32;   break;
            case HTP_TYPE_TQ4_0:  compute_flat = hvx_dequantize_row_flat_tq4_0_f32;  break;
            case HTP_TYPE_TQ3_0:  compute_flat = hvx_dequantize_row_flat_tq3_0_f32;  break;
            case HTP_TYPE_IQ4_NL: compute_flat = hvx_dequantize_row_flat_iq4_nl_f32; break;
            case HTP_TYPE_Q5_0:   compute_flat = hvx_dequantize_row_flat_q5_0_f32;   break;
            case HTP_TYPE_Q5_1:   compute_flat = hvx_dequantize_row_flat_q5_1_f32;   break;
            case HTP_TYPE_Q4_K: compute_flat = hvx_dequantize_row_flat_q4_k_f32; break;
            case HTP_TYPE_Q5_K: compute_flat = hvx_dequantize_row_flat_q5_k_f32; break;
            case HTP_TYPE_Q6_K: compute_flat = hvx_dequantize_row_flat_q6_k_f32; break;
            default:            return HTP_STATUS_NO_SUPPORT;
        }
    }

    if (!htp_ops_context_set_n_hvx(octx, kparams->n_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    const uint32_t n_hvx        = octx->n_hvx;
    const uint32_t total_tasks  = kparams->total_tasks;
    const uint32_t n_m_per_b    = N0 / m_tile;
    const uint32_t total_tiles  = n_m_per_b * B;
    if (total_tasks == 0u || total_tiles == 0u) {
        return HTP_STATUS_OK;
    }

    struct get_rows_transpose_context tctx;
    memset(&tctx, 0, sizeof(tctx));
    tctx.octx            = octx;
    tctx.kparams         = kparams;
    tctx.vtcm_base       = (uint8_t *) octx->ctx->vtcm_base;
    tctx.compute_flat    = compute_flat;
    tctx.compute_tiled   = compute_tiled;
    tctx.n_m_tiles_per_b = n_m_per_b;
    tctx.total_tiles     = total_tiles;
    tctx.tile_size       = tile_size;
    tctx.tile_stride     = tile_stride;
    tctx.n_k_tiles       = n_k_tiles;
    tctx.src0_row_size   = src0_row_size;
    tctx.idx_type        = src1->type;
    tctx.tiled           = tiled;
    tctx.is_f32          = is_f32;
    atomic_init(&tctx.next_tile, 0u);
    atomic_init(&tctx.oob_flag, 0u);

    htp_get_rows_transpose_vtcm_layout_build(&tctx.vtcm_layout, src0->type, tiled, D, total_tasks, src1->type, m_tile, n_hvx);
    if (tctx.vtcm_layout.total_bytes > octx->ctx->vtcm_size) {
        FARF(ERROR, "get-rows-transpose: VTCM %zu too small, needed %zu\n",
             octx->ctx->vtcm_size, tctx.vtcm_layout.total_bytes);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    const uint32_t elem_size = (src1->type == HTP_TYPE_I64) ? sizeof(int64_t) : sizeof(int32_t);
    const size_t   src1_bytes = (size_t) total_tasks * elem_size;
    uint8_t * vtcm_src1 = VTCM_LAYOUT_PTR(uint8_t, tctx.vtcm_base, tctx.vtcm_layout.off_src1);
    get_rows_dma_src1(octx, vtcm_src1, elem_size);
    tctx.src1_data   = vtcm_src1;
    tctx.read_index  = get_rows_read_index_vtcm;
    tctx.src1_in_ddr = false;

    const size_t src1_al = hex_round_up(src1_bytes, 128u);
    if (octx->ctx->ddr_spad_base != NULL && src1_al <= octx->ctx->ddr_spad_size) {
        uint8_t * ddr_src1 = (uint8_t *) octx->ctx->ddr_spad_base;
        get_rows_mirror_src1_to_ddr_spad(ddr_src1, vtcm_src1, src1_bytes);
        tctx.src1_data   = ddr_src1;
        tctx.read_index  = get_rows_read_index_ddr;
        tctx.src1_in_ddr = true;
    }

    work_queue_run(octx->ctx->hvx_queue, get_rows_thread_transpose, &tctx, n_hvx);
    if (__builtin_expect(atomic_load_explicit(&tctx.oob_flag, memory_order_relaxed) != 0u, 0)) {
        FARF(ERROR, "get-rows-transpose: out-of-bounds row index (ne01=%u)\n", src0->ne[1]);
        return HTP_STATUS_INVAL_PARAMS;
    }
    return HTP_STATUS_OK;
}

struct get_rows_head_split_context {
    struct htp_ops_context * octx;
    const struct htp_get_rows_kernel_params * kparams;
    struct htp_get_rows_head_split_vtcm_layout vtcm_layout;
    uint8_t    * vtcm_base;
    const void * src1_data;
    get_rows_read_index_fn_t read_index;
    uint32_t     D;
    uint32_t     H;
    uint32_t     N;
    uint32_t     B;
    uint32_t     src0_row_size;
    uint32_t     head_bytes;
    uint32_t     rows_per_hvx;
    int          src0_type;
    int          dst_type;
    int          idx_type;
    bool         src1_in_ddr;
    bool         src0_contig_1d;
    bool         can_2d_src;
    bool         has_tail;
    atomic_uint  oob_flag;
};

static __attribute__((noinline)) void get_rows_head_split_copy_prev_row(
    uint8_t * dst_base,
    uint32_t r,
    uint32_t H,
    uint32_t head_bytes,
    uint32_t out_head_stride
) {
    if ((head_bytes & 127u) == 0u) {
        const uint32_t nvec = head_bytes >> 7;
        for (uint32_t h = 0u; h < H; ++h) {
            uint8_t * dh = dst_base + (size_t) h * out_head_stride;
            const HVX_Vector * restrict vs = (const HVX_Vector *) (dh + (size_t) (r - 1u) * head_bytes);
            HVX_Vector * restrict       vd = (HVX_Vector *)       (dh + (size_t) r * head_bytes);
            for (uint32_t v = 0u; v < nvec; ++v) {
                vd[v] = vs[v];
            }
        }
    } else {
        const uint32_t nvec = head_bytes >> 7;
        const uint32_t rem  = head_bytes & 127u;
        const size_t   off  = (size_t) nvec * VLEN;
        for (uint32_t h = 0u; h < H; ++h) {
            uint8_t *       dh = dst_base + (size_t) h * out_head_stride;
            const uint8_t * sp = dh + (size_t) (r - 1u) * head_bytes;
            uint8_t *       dp = dh + (size_t) r * head_bytes;
            for (uint32_t v = 0u; v < nvec; ++v) {
                *(HVX_UVector *) (dp + (size_t) v * VLEN) = *(const HVX_UVector *) (sp + (size_t) v * VLEN);
            }
            const HVX_Vector vtail = *(const HVX_UVector *) (sp + off);
            hvx_vec_store_u(dp + off, rem, vtail);
        }
    }
}

static __attribute__((noinline)) void get_rows_head_split_raw_chunk(
    uint8_t * restrict dst_base,
    const uint8_t * restrict src_base,
    const uint8_t * restrict is_dup,
    uint32_t m_cnt,
    uint32_t H,
    uint32_t head_bytes,
    uint32_t src_row_stride,
    uint32_t out_head_stride
) {
    const uint32_t nvec = head_bytes >> 7;
    const uint32_t rem  = head_bytes & 127u;
    const size_t   off  = (size_t) nvec * VLEN;
    for (uint32_t r = 0u; r < m_cnt; ++r) {
        if (is_dup[r]) {
            get_rows_head_split_copy_prev_row(dst_base, r, H, head_bytes, out_head_stride);
            continue;
        }
        const uint8_t * srow = src_base + (size_t) r * src_row_stride;
        for (uint32_t h = 0u; h < H; ++h) {
            const uint8_t * restrict sp = srow + (size_t) h * head_bytes;
            uint8_t * restrict       dp = dst_base + (size_t) h * out_head_stride + (size_t) r * head_bytes;
            for (uint32_t v = 0u; v < nvec; ++v) {
                *(HVX_UVector *) (dp + (size_t) v * VLEN) = *(const HVX_UVector *) (sp + (size_t) v * VLEN);
            }
            if (rem > 0u) {
                const HVX_Vector vtail = *(const HVX_UVector *) (sp + off);
                hvx_vec_store_u(dp + off, rem, vtail);
            }
        }
    }
}

static __attribute__((noinline)) void get_rows_head_split_f16_chunk(
    uint8_t * restrict dst_base,
    const uint8_t * restrict src_base,
    const uint8_t * restrict is_dup,
    uint32_t m_cnt,
    uint32_t H,
    uint32_t head_bytes,
    uint32_t src_row_stride,
    uint32_t out_head_stride
) {
    if ((head_bytes & 127u) == 0u) {
        const uint32_t nvec = head_bytes >> 7;
        for (uint32_t r = 0u; r < m_cnt; ++r) {
            if (is_dup[r]) {
                get_rows_head_split_copy_prev_row(dst_base, r, H, head_bytes, out_head_stride);
                continue;
            }
            const uint8_t * srow = src_base + (size_t) r * src_row_stride;
            for (uint32_t h = 0u; h < H; ++h) {
                const HVX_Vector * restrict vs = (const HVX_Vector *) (srow + (size_t) h * head_bytes);
                HVX_Vector * restrict       vd = (HVX_Vector *) (dst_base + (size_t) h * out_head_stride + (size_t) r * head_bytes);
                for (uint32_t v = 0u; v < nvec; ++v) {
                    vd[v] = vs[v];
                }
            }
        }
    } else {
        const uint32_t nq = head_bytes >> 3;
        for (uint32_t r = 0u; r < m_cnt; ++r) {
            if (is_dup[r]) {
                get_rows_head_split_copy_prev_row(dst_base, r, H, head_bytes, out_head_stride);
                continue;
            }
            const uint8_t * srow = src_base + (size_t) r * src_row_stride;
            for (uint32_t h = 0u; h < H; ++h) {
                const uint64_t * restrict vs = (const uint64_t *) (srow + (size_t) h * head_bytes);
                uint64_t * restrict       vd = (uint64_t *) (dst_base + (size_t) h * out_head_stride + (size_t) r * head_bytes);
                #pragma clang loop vectorize(disable)
                for (uint32_t q = 0u; q < nq; ++q) {
                    vd[q] = vs[q];
                }
            }
        }
    }
}

static __attribute__((noinline)) void get_rows_head_split_f32_to_f16_row(
    uint8_t * restrict dst_f16,
    const uint8_t * restrict src_f32,
    uint32_t D
) {
    const HVX_Vector * restrict vs = (const HVX_Vector *) src_f32;
    const uint32_t nvec = D >> 6;
    if ((D & 63u) == 0u) {
        HVX_Vector * restrict vd = (HVX_Vector *) dst_f16;
        for (uint32_t i = 0u; i < nvec; ++i) {
            vd[i] = hvx_vec_f32_to_f16(vs[i * 2u + 0u], vs[i * 2u + 1u]);
        }
    } else {
        HVX_UVector * restrict vd = (HVX_UVector *) dst_f16;
        for (uint32_t i = 0u; i < nvec; ++i) {
            vd[i] = hvx_vec_f32_to_f16(vs[i * 2u + 0u], vs[i * 2u + 1u]);
        }
        const HVX_Vector vtail = hvx_vec_f32_to_f16(vs[nvec * 2u], Q6_V_vzero());
        hvx_vec_store_u((void *) (dst_f16 + (size_t) nvec * 128u), 64u, vtail);
    }
}

static __attribute__((noinline)) void get_rows_head_split_f32_chunk(
    uint8_t * restrict dst_base,
    const uint8_t * restrict src_base,
    const uint8_t * restrict is_dup,
    uint32_t m_cnt,
    uint32_t D,
    uint32_t H,
    uint32_t head_bytes,
    uint32_t src_row_stride,
    uint32_t out_head_stride
) {
    const uint32_t head_f32_bytes = D * (uint32_t) sizeof(float);
    for (uint32_t r = 0u; r < m_cnt; ++r) {
        if (is_dup[r]) {
            get_rows_head_split_copy_prev_row(dst_base, r, H, head_bytes, out_head_stride);
            continue;
        }
        const uint8_t * srow = src_base + (size_t) r * src_row_stride;
        for (uint32_t h = 0u; h < H; ++h) {
            get_rows_head_split_f32_to_f16_row(
                dst_base + (size_t) h * out_head_stride + (size_t) r * head_bytes,
                srow + (size_t) h * head_f32_bytes,
                D);
        }
    }
}

static __attribute__((noinline)) void get_rows_head_split_dequant_q8_0_row(
    float * restrict f32_tmp,
    const uint8_t * restrict srow,
    uint32_t row_elems
) {
    hvx_dequantize_row_flat_q8_0_f32(f32_tmp, srow, row_elems);
}

static __attribute__((noinline)) void get_rows_head_split_dequant_q4_0_row(
    float * restrict f32_tmp,
    const uint8_t * restrict srow,
    uint32_t row_elems
) {
    hvx_dequantize_row_flat_q4_0_f32(f32_tmp, srow, row_elems);
}

static __attribute__((noinline)) void get_rows_head_split_dequant_tq4_0_row(
    float * restrict f32_tmp,
    const uint8_t * restrict srow,
    uint32_t row_elems
) {
    hvx_dequantize_row_flat_tq4_0_f32(f32_tmp, srow, row_elems);
}

static __attribute__((noinline)) void get_rows_head_split_dequant_tq3_0_row(
    float * restrict f32_tmp,
    const uint8_t * restrict srow,
    uint32_t row_elems
) {
    hvx_dequantize_row_flat_tq3_0_f32(f32_tmp, srow, row_elems);
}

static __attribute__((noinline)) void get_rows_head_split_q8_0_chunk(
    uint8_t * restrict dst_base,
    const uint8_t * restrict src_base,
    const uint8_t * restrict is_dup,
    float * restrict f32_tmp,
    uint32_t m_cnt,
    uint32_t D,
    uint32_t H,
    uint32_t head_bytes,
    uint32_t src_row_stride,
    uint32_t out_head_stride
) {
    const uint32_t row_elems      = D * H;
    const uint32_t head_f32_bytes = D * (uint32_t) sizeof(float);
    for (uint32_t r = 0u; r < m_cnt; ++r) {
        if (is_dup[r]) {
            get_rows_head_split_copy_prev_row(dst_base, r, H, head_bytes, out_head_stride);
            continue;
        }
        const uint8_t * srow = src_base + (size_t) r * src_row_stride;
        get_rows_head_split_dequant_q8_0_row(f32_tmp, srow, row_elems);
        for (uint32_t h = 0u; h < H; ++h) {
            get_rows_head_split_f32_to_f16_row(
                dst_base + (size_t) h * out_head_stride + (size_t) r * head_bytes,
                (const uint8_t *) f32_tmp + (size_t) h * head_f32_bytes,
                D);
        }
    }
}

static __attribute__((noinline)) void get_rows_head_split_q4_0_chunk(
    uint8_t * restrict dst_base,
    const uint8_t * restrict src_base,
    const uint8_t * restrict is_dup,
    float * restrict f32_tmp,
    uint32_t m_cnt,
    uint32_t D,
    uint32_t H,
    uint32_t head_bytes,
    uint32_t src_row_stride,
    uint32_t out_head_stride
) {
    const uint32_t row_elems      = D * H;
    const uint32_t head_f32_bytes = D * (uint32_t) sizeof(float);
    for (uint32_t r = 0u; r < m_cnt; ++r) {
        if (is_dup[r]) {
            get_rows_head_split_copy_prev_row(dst_base, r, H, head_bytes, out_head_stride);
            continue;
        }
        const uint8_t * srow = src_base + (size_t) r * src_row_stride;
        get_rows_head_split_dequant_q4_0_row(f32_tmp, srow, row_elems);
        for (uint32_t h = 0u; h < H; ++h) {
            get_rows_head_split_f32_to_f16_row(
                dst_base + (size_t) h * out_head_stride + (size_t) r * head_bytes,
                (const uint8_t *) f32_tmp + (size_t) h * head_f32_bytes,
                D);
        }
    }
}

static __attribute__((noinline)) void get_rows_head_split_tq_chunk(
    uint8_t * restrict dst_base,
    const uint8_t * restrict src_base,
    const uint8_t * restrict is_dup,
    float * restrict f32_tmp,
    uint32_t m_cnt,
    uint32_t D,
    uint32_t H,
    uint32_t head_bytes,
    uint32_t src_row_stride,
    uint32_t out_head_stride,
    bool is_tq4
) {
    const uint32_t row_elems      = D * H;
    const uint32_t head_f32_bytes = D * (uint32_t) sizeof(float);
    for (uint32_t r = 0u; r < m_cnt; ++r) {
        if (is_dup[r]) {
            get_rows_head_split_copy_prev_row(dst_base, r, H, head_bytes, out_head_stride);
            continue;
        }
        const uint8_t * srow = src_base + (size_t) r * src_row_stride;
        if (is_tq4) {
            get_rows_head_split_dequant_tq4_0_row(f32_tmp, srow, row_elems);
        } else {
            get_rows_head_split_dequant_tq3_0_row(f32_tmp, srow, row_elems);
        }
        for (uint32_t h = 0u; h < H; ++h) {
            get_rows_head_split_f32_to_f16_row(
                dst_base + (size_t) h * out_head_stride + (size_t) r * head_bytes,
                (const uint8_t *) f32_tmp + (size_t) h * head_f32_bytes,
                D);
        }
    }
}

static int get_rows_head_split_push_src_chunk(
    dma_queue * dma_q,
    struct get_rows_head_split_context * hctx,
    uint8_t * v_src_slot,
    uint8_t * is_dup_out,
    uint32_t m0,
    uint32_t m_cnt
) {
    const struct htp_tensor * src0 = hctx->octx->src[0];
    const uint32_t ne01            = src0->ne[1];
    const uint32_t nb01            = src0->nb[1];
    const dma_addr_t src0_base     = src0->data;
    const uint32_t src0_row_size   = hctx->src0_row_size;
    const uint32_t src0_row_padded = (uint32_t) hctx->vtcm_layout.src0_row_padded;
    const bool is_i64              = (hctx->idx_type == HTP_TYPE_I64);

    uint32_t rows[HTP_GET_ROWS_HEAD_SPLIT_MAX_CHUNK];
    if (hctx->src1_in_ddr) {
        if (is_i64) {
            const uint64_t * p = (const uint64_t *) hctx->src1_data + m0;
            for (uint32_t k = 0u; k < m_cnt; ++k) {
                const uint64_t raw = p[k];
                if (__builtin_expect(raw >= (uint64_t) ne01, 0)) {
                    atomic_store_explicit(&hctx->oob_flag, 1u, memory_order_relaxed);
                    return -1;
                }
                rows[k] = (uint32_t) raw;
            }
        } else {
            const uint32_t * p = (const uint32_t *) hctx->src1_data + m0;
            for (uint32_t k = 0u; k < m_cnt; ++k) {
                const uint32_t raw = p[k];
                if (__builtin_expect(raw >= ne01, 0)) {
                    atomic_store_explicit(&hctx->oob_flag, 1u, memory_order_relaxed);
                    return -1;
                }
                rows[k] = raw;
            }
        }
    } else {
        for (uint32_t k = 0u; k < m_cnt; ++k) {
            const uint32_t raw = hctx->read_index(hctx->src1_data, m0 + k, hctx->idx_type);
            if (__builtin_expect(raw >= ne01, 0)) {
                atomic_store_explicit(&hctx->oob_flag, 1u, memory_order_relaxed);
                return -1;
            }
            rows[k] = raw;
        }
    }

    for (uint32_t k = 0u; k < m_cnt; ++k) {
        is_dup_out[k] = (k > 0u && rows[k] == rows[k - 1u]) ? 1u : 0u;
    }

    int n_pushed = 0;
    uint32_t k = 0u;
    while (k < m_cnt) {
        if (is_dup_out[k]) {
            k++;
            continue;
        }
        uint32_t ke = k + 1u;
        while (ke < m_cnt && !is_dup_out[ke] && rows[ke] == rows[ke - 1u] + 1u) {
            ke++;
        }
        const uint32_t run_len   = ke - k;
        uint8_t * dst_p          = v_src_slot + (size_t) k * src0_row_padded;
        const dma_addr_t src_a   = src0_base + (uint64_t) rows[k] * nb01;
        const uint64_t run_bytes = (uint64_t) run_len * src0_row_size;

        if (run_len > 1u && hctx->src0_contig_1d && run_bytes <= DMA_SAFE_CHUNK_SIZE) {
            dma_queue_push(dma_q, dma_make_data(dst_p, src_a),
                           (uint32_t) run_bytes, (uint32_t) run_bytes, (uint32_t) run_bytes, 1u);
            n_pushed++;
        } else if (run_len > 1u && hctx->can_2d_src) {
            dma_queue_push(dma_q, dma_make_data(dst_p, src_a),
                           src0_row_padded, nb01, src0_row_size, run_len);
            n_pushed++;
        } else {
            for (uint32_t r = k; r < ke; ++r) {
                dma_queue_push(dma_q,
                               dma_make_data(v_src_slot + (size_t) r * src0_row_padded,
                                             src0_base + (uint64_t) rows[r] * nb01),
                               src0_row_padded, src0_row_size, src0_row_size, 1u);
                n_pushed++;
            }
        }
        k = ke;
    }
    return n_pushed;
}

static void get_rows_thread_head_split_f16(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct get_rows_head_split_context * hctx = (struct get_rows_head_split_context *) data;
    struct htp_ops_context             * octx = hctx->octx;
    const struct htp_get_rows_head_split_vtcm_layout * L = &hctx->vtcm_layout;

    const uint32_t D          = hctx->D;
    const uint32_t H          = hctx->H;
    const uint32_t N          = hctx->N;
    const uint32_t m_chunk    = L->m_chunk;
    const uint32_t head_bytes = hctx->head_bytes;

    uint8_t * v_src[2];
    uint8_t * v_out[2];
    v_src[0] = VTCM_LAYOUT_PTR(uint8_t, hctx->vtcm_base, L->off_src0) + (size_t) ith * L->src0_bytes_per_hvx;
    v_src[1] = v_src[0] + L->src0_slot_bytes;
    v_out[0] = VTCM_LAYOUT_PTR(uint8_t, hctx->vtcm_base, L->off_out)  + (size_t) ith * L->out_bytes_per_hvx;
    v_out[1] = v_out[0] + L->out_slot_bytes;
    float * f32_tmp = (L->tmp_bytes_per_hvx > 0u)
        ? (float *) (VTCM_LAYOUT_PTR(uint8_t, hctx->vtcm_base, L->off_tmp) + (size_t) ith * L->tmp_bytes_per_hvx)
        : NULL;

    dma_queue * dma_q = th->dma_q;
    struct htp_thread_trace * tr = th->trace;

    const struct htp_tensor * dst = octx->dst;
    const dma_addr_t dst_base     = dst->data;
    const uint32_t   dst_nb1      = dst->nb[1];
    const uint32_t   dst_nb2      = dst->nb[2];

    const uint32_t m_start = hctx->rows_per_hvx * ith;
    if (m_start < N) {
        const uint32_t m_end    = MIN(m_start + hctx->rows_per_hvx, N);
        const uint32_t n_rows   = m_end - m_start;
        const uint32_t n_chunks = (n_rows + m_chunk - 1u) / m_chunk;

        uint32_t src_dmas[2] = { 0u, 0u };
        uint32_t dst_dmas[2] = { 0u, 0u };
        uint8_t  is_dup[2][HTP_GET_ROWS_HEAD_SPLIT_MAX_CHUNK];

        // Prologue: prefetch chunk 0 into v_src[0]
        {
            const uint32_t c0_cnt = MIN(m_chunk, n_rows);
            const int np = get_rows_head_split_push_src_chunk(dma_q, hctx, v_src[0], is_dup[0], m_start, c0_cnt);
            if (__builtin_expect(np < 0, 0)) {
                dma_queue_flush(dma_q);
                return;
            }
            src_dmas[0] = (uint32_t) np;
        }

        for (uint32_t c = 0u; c < n_chunks; ++c) {
            const uint32_t s     = c & 1u;
            const uint32_t nxt   = s ^ 1u;
            const uint32_t m0    = m_start + c * m_chunk;
            const uint32_t m_cnt = MIN(m_chunk, m_end - m0);

            // Drain DST(c-2) before reusing v_out[s]
            if (c >= 2u) {
                for (uint32_t p = 0u; p < dst_dmas[s]; ++p) {
                    dma_queue_pop(dma_q);
                }
                dst_dmas[s] = 0u;
            }
            // Wait for SRC(c) into v_src[s]
            for (uint32_t p = 0u; p < src_dmas[s]; ++p) {
                dma_queue_pop(dma_q);
            }
            src_dmas[s] = 0u;

            // Immediately prefetch SRC(c+1) into v_src[nxt] while computing chunk c
            if (c + 1u < n_chunks) {
                const uint32_t nxt_m0  = m_start + (c + 1u) * m_chunk;
                const uint32_t nxt_cnt = MIN(m_chunk, m_end - nxt_m0);
                const int np = get_rows_head_split_push_src_chunk(dma_q, hctx, v_src[nxt], is_dup[nxt], nxt_m0, nxt_cnt);
                if (__builtin_expect(np < 0, 0)) {
                    dma_queue_flush(dma_q);
                    return;
                }
                src_dmas[nxt] = (uint32_t) np;
            }

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) c);
            if (hctx->dst_type == HTP_TYPE_Q8_0 || hctx->dst_type == HTP_TYPE_Q4_0 ||
                hctx->dst_type == HTP_TYPE_TQ4_0 || hctx->dst_type == HTP_TYPE_TQ3_0) {
                get_rows_head_split_raw_chunk(
                    v_out[s], v_src[s], is_dup[s], m_cnt, H, head_bytes,
                    (uint32_t) L->src0_row_padded, (uint32_t) L->out_head_stride);
            } else if (hctx->src0_type == HTP_TYPE_F16) {
                get_rows_head_split_f16_chunk(
                    v_out[s], v_src[s], is_dup[s], m_cnt, H, head_bytes,
                    (uint32_t) L->src0_row_padded, (uint32_t) L->out_head_stride);
            } else if (hctx->src0_type == HTP_TYPE_F32) {
                get_rows_head_split_f32_chunk(
                    v_out[s], v_src[s], is_dup[s], m_cnt, D, H, head_bytes,
                    (uint32_t) L->src0_row_padded, (uint32_t) L->out_head_stride);
            } else if (hctx->src0_type == HTP_TYPE_Q4_0) {
                get_rows_head_split_q4_0_chunk(
                    v_out[s], v_src[s], is_dup[s], f32_tmp, m_cnt, D, H, head_bytes,
                    (uint32_t) L->src0_row_padded, (uint32_t) L->out_head_stride);
            } else if (hctx->src0_type == HTP_TYPE_TQ4_0 || hctx->src0_type == HTP_TYPE_TQ3_0) {
                get_rows_head_split_tq_chunk(
                    v_out[s], v_src[s], is_dup[s], f32_tmp, m_cnt, D, H, head_bytes,
                    (uint32_t) L->src0_row_padded, (uint32_t) L->out_head_stride,
                    hctx->src0_type == HTP_TYPE_TQ4_0);
            } else {
                get_rows_head_split_q8_0_chunk(
                    v_out[s], v_src[s], is_dup[s], f32_tmp, m_cnt, D, H, head_bytes,
                    (uint32_t) L->src0_row_padded, (uint32_t) L->out_head_stride);
            }
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) c);

            // Emit H contiguous 1D burst DMAs from v_out[s] -> dst[h, m0..m0+m_cnt-1]
            const uint32_t wr_bytes = m_cnt * head_bytes;
            for (uint32_t h = 0u; h < H; ++h) {
                const dma_addr_t d_addr = dst_base + (uint64_t) h * dst_nb2 + (uint64_t) m0 * dst_nb1;
                dma_queue_push(dma_q,
                               dma_make_data(d_addr, v_out[s] + (size_t) h * L->out_head_stride),
                               wr_bytes, wr_bytes, wr_bytes, 1u);
            }
            dst_dmas[s] = H;
        }
        dma_queue_flush(dma_q);
    }

    // Optional absorbed CONCAT(dim=1) tail copy: copy src2 [D, B, H] -> dst[0..D-1, N..N+B-1, 0..H-1]
    if (hctx->has_tail && hctx->B > 0u &&
        atomic_load_explicit(&hctx->oob_flag, memory_order_relaxed) == 0u) {
        const struct htp_tensor * src2 = octx->src[2];
        const dma_addr_t src2_base     = src2->data;
        const uint32_t   src2_nb1      = src2->nb[1];
        const uint32_t   src2_nb2      = src2->nb[2];
        const uint32_t   B             = hctx->B;

        for (uint32_t h = ith; h < H; h += nth) {
            uint32_t b0 = 0u;
            while (b0 < B) {
                const uint32_t cb    = MIN(B - b0, m_chunk);
                const uint32_t bytes = cb * head_bytes;
                const dma_addr_t sa  = src2_base + (uint64_t) h * src2_nb2 + (uint64_t) b0 * src2_nb1;
                const dma_addr_t da  = dst_base  + (uint64_t) h * dst_nb2  + (uint64_t) (N + b0) * dst_nb1;
                dma_queue_push(dma_q, dma_make_data(v_out[0], sa), bytes, bytes, bytes, 1u);
                dma_queue_pop(dma_q);
                dma_queue_push(dma_q, dma_make_data(da, v_out[0]), bytes, bytes, bytes, 1u);
                dma_queue_pop(dma_q);
                b0 += cb;
            }
        }
        dma_queue_flush(dma_q);
    }
}

static int op_get_rows_head_split_f16(struct htp_ops_context * octx, const struct htp_get_rows_kernel_params * kparams) {
    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * src1 = octx->src[1];
    const struct htp_tensor * src2 = octx->src[2];
    const struct htp_tensor * dst  = octx->dst;

    const bool is_q8_out  = (kparams->kernel_type == HTP_GET_ROWS_KERNEL_HEAD_SPLIT_Q8_0);
    const bool is_q4_out  = (kparams->kernel_type == HTP_GET_ROWS_KERNEL_HEAD_SPLIT_Q4_0);
    const bool is_tq4_out = (kparams->kernel_type == HTP_GET_ROWS_KERNEL_HEAD_SPLIT_TQ4_0);
    const bool is_tq3_out = (kparams->kernel_type == HTP_GET_ROWS_KERNEL_HEAD_SPLIT_TQ3_0);
    if (!src0 || !src1 || !dst) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (is_q8_out) {
        if (dst->type != HTP_TYPE_Q8_0 || src0->type != HTP_TYPE_Q8_0) {
            return HTP_STATUS_NO_SUPPORT;
        }
    } else if (is_q4_out) {
        if (dst->type != HTP_TYPE_Q4_0 || src0->type != HTP_TYPE_Q4_0) {
            return HTP_STATUS_NO_SUPPORT;
        }
    } else if (is_tq4_out) {
        if (dst->type != HTP_TYPE_TQ4_0 || src0->type != HTP_TYPE_TQ4_0) {
            return HTP_STATUS_NO_SUPPORT;
        }
    } else if (is_tq3_out) {
        if (dst->type != HTP_TYPE_TQ3_0 || src0->type != HTP_TYPE_TQ3_0) {
            return HTP_STATUS_NO_SUPPORT;
        }
    } else {
        if (dst->type != HTP_TYPE_F16) {
            return HTP_STATUS_NO_SUPPORT;
        }
        if (src0->type != HTP_TYPE_F16 && src0->type != HTP_TYPE_F32 &&
            src0->type != HTP_TYPE_Q8_0 && src0->type != HTP_TYPE_Q4_0 &&
            src0->type != HTP_TYPE_TQ4_0 && src0->type != HTP_TYPE_TQ3_0) {
            return HTP_STATUS_NO_SUPPORT;
        }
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

    const bool has_tail = (kparams->flags & HTP_GET_ROWS_FLAG_HEAD_SPLIT_CONCAT) != 0u;
    if (has_tail != (src2 != NULL)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const uint32_t D       = dst->ne[0];
    const uint32_t N_tot   = dst->ne[1];
    const uint32_t H       = dst->ne[2];
    const uint32_t N       = kparams->total_tasks;
    const uint32_t B       = has_tail ? src2->ne[1] : 0u;
    const uint32_t m_chunk = kparams->pool_ratio;

    const uint32_t elem_size = (src1->type == HTP_TYPE_I64) ? sizeof(int64_t) : sizeof(int32_t);
    if (D == 0u || (D & 31u) != 0u || H == 0u || H > HTP_GET_ROWS_HEAD_SPLIT_MAX_HEADS ||
        dst->ne[3] != 1u || N == 0u || src1->ne[0] != N || src1->ne[1] != 1u ||
        src1->ne[2] != 1u || src1->ne[3] != 1u || src1->nb[0] != elem_size ||
        src0->ne[0] != D * H || src0->ne[1] == 0u || src0->ne[2] != 1u || src0->ne[3] != 1u ||
        m_chunk == 0u || m_chunk > HTP_GET_ROWS_HEAD_SPLIT_MAX_CHUNK ||
        (uint64_t) N + (uint64_t) B != (uint64_t) N_tot) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    if ((src0->type == HTP_TYPE_TQ4_0 || src0->type == HTP_TYPE_TQ3_0) && (D < 128u || (D & 127u) != 0u)) {
        return HTP_STATUS_NO_SUPPORT;
    }
    const uint32_t dst_nb0_exp   = is_q8_out  ? 34u :
                                   is_q4_out  ? 18u :
                                   is_tq4_out ? 66u :
                                   is_tq3_out ? 50u : (uint32_t) sizeof(uint16_t);
    const uint32_t head_bytes    = htp_tensor_get_row_size(dst->type, D);
    const uint32_t src0_row_size = htp_tensor_get_row_size(src0->type, D * H);
    if (head_bytes == 0u || src0_row_size == 0u || src0->nb[1] < src0_row_size) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    if (dst->nb[0] != dst_nb0_exp || dst->nb[1] != head_bytes ||
        (H > 1u && (uint64_t) dst->nb[2] != (uint64_t) N_tot * head_bytes)) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    if (has_tail) {
        if (src2->type != dst->type || src2->ne[0] != D || B == 0u || src2->ne[2] != H || src2->ne[3] != 1u ||
            src2->nb[0] != dst_nb0_exp || src2->nb[1] != head_bytes ||
            (H > 1u && (uint64_t) src2->nb[2] != (uint64_t) B * head_bytes)) {
            return HTP_STATUS_INVAL_PARAMS;
        }
    }

    if (!htp_ops_context_set_n_hvx(octx, kparams->n_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    const uint32_t n_hvx = octx->n_hvx;

    struct get_rows_head_split_context hctx;
    memset(&hctx, 0, sizeof(hctx));
    hctx.octx          = octx;
    hctx.kparams       = kparams;
    hctx.vtcm_base     = (uint8_t *) octx->ctx->vtcm_base;
    hctx.D             = D;
    hctx.H             = H;
    hctx.N             = N;
    hctx.B             = B;
    hctx.src0_row_size = src0_row_size;
    hctx.head_bytes    = head_bytes;
    hctx.rows_per_hvx  = (N + n_hvx - 1u) / n_hvx;
    hctx.src0_type     = src0->type;
    hctx.dst_type      = dst->type;
    hctx.idx_type      = src1->type;
    hctx.has_tail      = has_tail;
    atomic_init(&hctx.oob_flag, 0u);

    htp_get_rows_head_split_vtcm_layout_build_ex(&hctx.vtcm_layout, src0->type, dst->type, D, H, N, src1->type, m_chunk, n_hvx);
    if (hctx.vtcm_layout.total_bytes > octx->ctx->vtcm_size) {
        FARF(ERROR, "get-rows-head-split-f16: VTCM %zu too small, needed %zu\n",
             octx->ctx->vtcm_size, hctx.vtcm_layout.total_bytes);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    hctx.src0_contig_1d = (src0->nb[1] == src0_row_size) && (hctx.vtcm_layout.src0_row_padded == src0_row_size);
    hctx.can_2d_src     = (src0->nb[1] >= src0_row_size) &&
                          (hctx.vtcm_layout.src0_row_padded >= src0_row_size) &&
                          (src0->nb[1] <= DMA_MAX_2D_STRIDE) &&
                          (hctx.vtcm_layout.src0_row_padded <= DMA_MAX_2D_STRIDE) &&
                          (src0_row_size <= DMA_MAX_2D_ROW_SIZE);

    const size_t   src1_bytes = (size_t) N * elem_size;
    uint8_t * vtcm_src1 = VTCM_LAYOUT_PTR(uint8_t, hctx.vtcm_base, hctx.vtcm_layout.off_src1);
    get_rows_dma_src1(octx, vtcm_src1, elem_size);
    hctx.src1_data   = vtcm_src1;
    hctx.read_index  = get_rows_read_index_vtcm;
    hctx.src1_in_ddr = false;

    const size_t src1_al = hex_round_up(src1_bytes, 128u);
    if (octx->ctx->ddr_spad_base != NULL && src1_al <= octx->ctx->ddr_spad_size) {
        uint8_t * ddr_src1 = (uint8_t *) octx->ctx->ddr_spad_base;
        get_rows_mirror_src1_to_ddr_spad(ddr_src1, vtcm_src1, src1_bytes);
        hctx.src1_data   = ddr_src1;
        hctx.read_index  = get_rows_read_index_ddr;
        hctx.src1_in_ddr = true;
    }

    work_queue_run(octx->ctx->hvx_queue, get_rows_thread_head_split_f16, &hctx, n_hvx);
    if (__builtin_expect(atomic_load_explicit(&hctx.oob_flag, memory_order_relaxed) != 0u, 0)) {
        FARF(ERROR, "get-rows-head-split-f16: out-of-bounds row index (ne01=%u)\n", src0->ne[1]);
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
    if (kparams->kernel_type == HTP_GET_ROWS_KERNEL_TRANSPOSE) {
        return op_get_rows_transpose(octx, kparams);
    }
    if (kparams->kernel_type == HTP_GET_ROWS_KERNEL_HEAD_SPLIT_F16 ||
        kparams->kernel_type == HTP_GET_ROWS_KERNEL_HEAD_SPLIT_Q8_0 ||
        kparams->kernel_type == HTP_GET_ROWS_KERNEL_HEAD_SPLIT_Q4_0 ||
        kparams->kernel_type == HTP_GET_ROWS_KERNEL_HEAD_SPLIT_TQ4_0 ||
        kparams->kernel_type == HTP_GET_ROWS_KERNEL_HEAD_SPLIT_TQ3_0) {
        return op_get_rows_head_split_f16(octx, kparams);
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
    memset(&grctx, 0, sizeof(grctx));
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
    grctx.src1_is_1d    = (octx->src[1]->ne[1] == 1u && octx->src[1]->ne[2] == 1u && octx->src[1]->ne[3] == 1u);
    grctx.dst_is_flat   = (octx->src[1]->ne[1] == 1u && octx->src[1]->ne[2] == 1u) ||
                          ((uint64_t) dst->nb[2] == (uint64_t) octx->src[1]->ne[0] * dst->nb[1] &&
                           (octx->src[1]->ne[2] == 1u || (uint64_t) dst->nb[3] == (uint64_t) octx->src[1]->ne[1] * dst->nb[2]));
    atomic_init(&grctx.grp_next_tile, 0u);
    atomic_init(&grctx.oob_flag, 0u);

    const uint32_t elem_size = (grctx.idx_type == HTP_TYPE_I64) ? sizeof(int64_t) : sizeof(int32_t);
    // Only the solver's explicit opt-in can bypass staging. A zero-initialized
    // reservation must still run the regular VTCM path and its bounds check.
    const bool sametype_ddr_src1 = kparams->kernel_type == HTP_GET_ROWS_KERNEL_SAMETYPE &&
            (kparams->flags & HTP_GET_ROWS_FLAG_SAMETYPE_DDR_SRC1) != 0;
    if (sametype_ddr_src1) {
        if (htp_tensor_is_extended(octx->src[1]) || !htp_tensor_is_contiguous(octx->src[1], elem_size)) {
            return HTP_STATUS_NO_SUPPORT;
        }
    } else {
        htp_get_rows_vtcm_layout_build(&grctx.vtcm_layout, kparams->kernel_type, octx->src[0]->type, ne00, total_tasks, grctx.idx_type, n_hvx);

        if (grctx.vtcm_layout.total_bytes > octx->ctx->vtcm_size) {
            FARF(ERROR, "get-rows: VTCM reservation %zu is too small, needed %zu\n",
                 octx->ctx->vtcm_size, grctx.vtcm_layout.total_bytes);
            return HTP_STATUS_INVAL_PARAMS;
        }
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
                case HTP_TYPE_Q2_0:   grctx.compute_tiled = hvx_dequantize_row_tiled_q2_0_f32;   break;
                case HTP_TYPE_IQ2_NL:     grctx.compute_tiled = hvx_dequantize_row_tiled_iq2_nl_f32;     break;
                case HTP_TYPE_IQ3_NL:     grctx.compute_tiled = hvx_dequantize_row_tiled_iq3_nl_f32;     break;
                case HTP_TYPE_IQ2_NL_G16: grctx.compute_tiled = hvx_dequantize_row_tiled_iq2_nl_g16_f32; break;
                case HTP_TYPE_IQ3_NL_G16: grctx.compute_tiled = hvx_dequantize_row_tiled_iq3_nl_g16_f32; break;
                case HTP_TYPE_IQ5_NL_G16: grctx.compute_tiled = hvx_dequantize_row_tiled_iq5_nl_g16_f32; break;
                case HTP_TYPE_Q8_0: grctx.compute_tiled = hvx_dequantize_row_tiled_q8_0_f32; break;
                case HTP_TYPE_Q4_0:   grctx.compute_tiled = hvx_dequantize_row_tiled_q4_0_f32;   break;
                case HTP_TYPE_IQ4_NL: grctx.compute_tiled = hvx_dequantize_row_tiled_iq4_nl_f32; break;
                case HTP_TYPE_Q5_0:   grctx.compute_tiled = hvx_dequantize_row_tiled_q5_0_f32;   break;
                case HTP_TYPE_Q4_K: grctx.compute_tiled = hvx_dequantize_row_tiled_q4_k_f32; break;
                case HTP_TYPE_Q5_1:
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
                case HTP_TYPE_Q2_0:   grctx.compute_flat = hvx_dequantize_row_flat_q2_0_f32;   break;
                case HTP_TYPE_IQ2_NL:     grctx.compute_flat = hvx_dequantize_row_flat_iq2_nl_f32;     break;
                case HTP_TYPE_IQ3_NL:     grctx.compute_flat = hvx_dequantize_row_flat_iq3_nl_f32;     break;
                case HTP_TYPE_IQ2_NL_G16: grctx.compute_flat = hvx_dequantize_row_flat_iq2_nl_g16_f32; break;
                case HTP_TYPE_IQ3_NL_G16: grctx.compute_flat = hvx_dequantize_row_flat_iq3_nl_g16_f32; break;
                case HTP_TYPE_IQ5_NL_G16: grctx.compute_flat = hvx_dequantize_row_flat_iq5_nl_g16_f32; break;
                case HTP_TYPE_Q8_0: grctx.compute_flat = hvx_dequantize_row_flat_q8_0_f32; break;
                case HTP_TYPE_Q4_0:   grctx.compute_flat = hvx_dequantize_row_flat_q4_0_f32;   break;
                case HTP_TYPE_TQ4_0:  grctx.compute_flat = hvx_dequantize_row_flat_tq4_0_f32;  break;
                case HTP_TYPE_TQ3_0:  grctx.compute_flat = hvx_dequantize_row_flat_tq3_0_f32;  break;
                case HTP_TYPE_IQ4_NL: grctx.compute_flat = hvx_dequantize_row_flat_iq4_nl_f32; break;
                case HTP_TYPE_Q5_0:   grctx.compute_flat = hvx_dequantize_row_flat_q5_0_f32;   break;
                case HTP_TYPE_Q5_1:   grctx.compute_flat = hvx_dequantize_row_flat_q5_1_f32;   break;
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
            !sametype_ddr_src1 &&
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
            !sametype_ddr_src1 &&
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
            const bool     shared          = (ne02 == 1u);

            // Multi-threaded ne10-chunked path for shared-table ne11==1 (fixes bulk4 1T slowdown
            // and VTCM overflow when ne10>=200K, using HVX Q6_vgather_ARMVw for I32 ne00 in {1,4}).
            if (shared && ne11 == 1u && ne10 >= 128u && s0_row_bytes64 <= DMA_MAX_2D_ROW_SIZE) {
                const size_t   table_al        = hex_round_up((size_t) s0_row_bytes64, 256u);
                const bool     hvx_ok_base     = (grctx.idx_type == HTP_TYPE_I32) &&
                                                 (ne00 == 1u || ne00 == 4u) &&
                                                 (s0_row_bytes64 <= (2u << 20));
                const uint32_t max_hvx_1d      = MIN(n_hvx, (ne10 + 127u) / 128u);
                uint32_t       bulk_n_hvx      = max_hvx_1d;
                uint32_t       tile_n          = 4096u;
                size_t         tmp_all         = 0u;
                size_t         s1_slot_bytes   = 0u;
                size_t         dst_slot_bytes  = 0u;
                size_t         hvx_stride      = 0u;
                bool           use_hvx_vgather = false;
                bool           fit_1d          = false;

                while (bulk_n_hvx >= 1u && !fit_1d) {
                    tile_n = 4096u;
                    while (tile_n >= 256u) {
                        const uint64_t c_s1_b  = (uint64_t) tile_n * elem_size;
                        const uint64_t c_dst_b = (uint64_t) tile_n * ne00 * 4u;
                        if (c_s1_b <= DMA_MAX_2D_ROW_SIZE && c_dst_b <= DMA_MAX_2D_ROW_SIZE) {
                            s1_slot_bytes   = hex_round_up((size_t) c_s1_b, 256u);
                            dst_slot_bytes  = hex_round_up((size_t) c_dst_b, 256u);
                            hvx_stride      = 2u * s1_slot_bytes + 2u * dst_slot_bytes;
                            tmp_all         = hvx_ok_base ? (size_t) bulk_n_hvx * 512u : 0u;
                            use_hvx_vgather = hvx_ok_base && (tmp_all + table_al <= (2u << 20));
                            if (!use_hvx_vgather) {
                                tmp_all = 0u;
                            }
                            if (tmp_all + table_al + (size_t) bulk_n_hvx * hvx_stride <= octx->ctx->vtcm_size) {
                                fit_1d = true;
                                break;
                            }
                        }
                        tile_n >>= 1;
                    }
                    if (!fit_1d) {
                        bulk_n_hvx--;
                    }
                }

                if (fit_1d) {
                    struct get_rows_bulk4_1d_context b1ctx;
                    b1ctx.octx             = octx;
                    b1ctx.vtcm_tmp         = use_hvx_vgather ? grctx.vtcm_base : NULL;
                    b1ctx.vtcm_table       = grctx.vtcm_base + tmp_all;
                    b1ctx.vtcm_threads     = b1ctx.vtcm_table + table_al;
                    b1ctx.ne00             = ne00;
                    b1ctx.ne01             = ne01;
                    b1ctx.ne10             = ne10;
                    b1ctx.tile_n           = tile_n;
                    b1ctx.elem_size        = elem_size;
                    b1ctx.s0_row_bytes     = (uint32_t) s0_row_bytes64;
                    b1ctx.s1_slot_bytes    = s1_slot_bytes;
                    b1ctx.dst_slot_bytes   = dst_slot_bytes;
                    b1ctx.hvx_stride_bytes = hvx_stride;
                    b1ctx.is_i64           = (grctx.idx_type == HTP_TYPE_I64);
                    b1ctx.use_hvx_vgather  = use_hvx_vgather;
                    atomic_init(&b1ctx.oob_flag, 0u);

                    dma_queue * dma0 = octx->ctx->dma[0];
                    dma_queue_push(dma0, dma_make_data(b1ctx.vtcm_table, octx->src[0]->data),
                                   b1ctx.s0_row_bytes, b1ctx.s0_row_bytes, b1ctx.s0_row_bytes, 1);
                    dma_queue_pop(dma0);

                    work_queue_run(octx->ctx->hvx_queue, get_rows_thread_bulk4_1d, &b1ctx, bulk_n_hvx);
                    if (__builtin_expect(atomic_load_explicit(&b1ctx.oob_flag, memory_order_relaxed) != 0u, 0)) {
                        FARF(ERROR, "get-rows: out-of-bounds row index (ne01=%u, total_tasks=%u)\n",
                             octx->src[0]->ne[1], total_tasks);
                        return HTP_STATUS_INVAL_PARAMS;
                    }
                    return HTP_STATUS_OK;
                }
            }

            if (s0_row_bytes64 <= DMA_MAX_2D_ROW_SIZE &&
                s1_row_bytes64 <= DMA_MAX_2D_ROW_SIZE &&
                dst_row_bytes64 <= DMA_MAX_2D_ROW_SIZE) {
                const size_t table_al       = shared ? hex_round_up((size_t) s0_row_bytes64, 256u) : 0u;
                const size_t s0_slot_bytes  = shared ? 0u : hex_round_up((size_t) s0_row_bytes64, 256u);
                const size_t s1_slot_bytes  = hex_round_up((size_t) s1_row_bytes64, 256u);
                const size_t dst_slot_bytes = hex_round_up((size_t) dst_row_bytes64, 256u);
                const size_t hvx_stride     = 2u * s1_slot_bytes + 2u * dst_slot_bytes + 2u * s0_slot_bytes;
                const bool   hvx_ok_base    = (grctx.idx_type == HTP_TYPE_I32) &&
                                              (ne00 == 1u || ne00 == 4u) &&
                                              (s0_row_bytes64 <= (2u << 20)) &&
                                              (!shared || table_al <= (2u << 20));

                uint32_t bulk_n_hvx      = (ne11 < n_hvx) ? ne11 : n_hvx;
                bool     use_hvx_vgather = false;
                size_t   tmp_all         = 0u;
                while (bulk_n_hvx >= 1u) {
                    tmp_all = hvx_ok_base ? (size_t) bulk_n_hvx * 512u : 0u;
                    // VGATHER addresses a single 2 MiB window. Per-row tables live at
                    // the end of each worker's double buffer, past the shared scratch.
                    const size_t gather_end = tmp_all + (shared ? table_al : (size_t) bulk_n_hvx * hvx_stride);
                    use_hvx_vgather = hvx_ok_base && gather_end <= (2u << 20);
                    if (!use_hvx_vgather) {
                        tmp_all = 0u;
                    }
                    if (tmp_all + table_al + (size_t) bulk_n_hvx * hvx_stride <= octx->ctx->vtcm_size) {
                        break;
                    }
                    if (use_hvx_vgather && table_al + (size_t) bulk_n_hvx * hvx_stride <= octx->ctx->vtcm_size) {
                        use_hvx_vgather = false;
                        tmp_all         = 0u;
                        break;
                    }
                    bulk_n_hvx--;
                }

                if (bulk_n_hvx >= 1u &&
                    tmp_all + table_al + (size_t) bulk_n_hvx * hvx_stride <= octx->ctx->vtcm_size) {
                    struct get_rows_bulk4_context bctx;
                    bctx.octx             = octx;
                    bctx.vtcm_tmp         = use_hvx_vgather ? grctx.vtcm_base : NULL;
                    bctx.vtcm_table       = shared ? (grctx.vtcm_base + tmp_all) : NULL;
                    bctx.vtcm_threads     = grctx.vtcm_base + tmp_all + table_al;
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
                    bctx.use_hvx_vgather  = use_hvx_vgather;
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

    if (!htp_tensor_is_extended(octx->src[1]) && (src1_bytes <= 128 || sametype_ddr_src1) &&
        htp_tensor_is_contiguous(octx->src[1], elem_size)) {
        grctx.src1_data  = (const void *) (uintptr_t) octx->src[1]->data;
        grctx.read_index = get_rows_read_index_ddr;
    } else {
        uint8_t * vtcm_src1 = VTCM_LAYOUT_PTR(uint8_t, grctx.vtcm_base, grctx.vtcm_layout.off_src1);
        get_rows_dma_src1(octx, vtcm_src1, elem_size);
        grctx.src1_data  = vtcm_src1;
        grctx.read_index = get_rows_read_index_vtcm;

        // Mirror src1 into L1D/L2-cached ddr_spad for fast scalar index reads (1 cyc vs 35 cyc VTCM)
        // on flat/tiled workloads when ddr_spad is available.
        const size_t src1_al = hex_round_up(src1_bytes, 128u);
        if (octx->ctx->ddr_spad_base != NULL && src1_al <= octx->ctx->ddr_spad_size &&
            (kparams->kernel_type == HTP_GET_ROWS_KERNEL_FLAT || kparams->kernel_type == HTP_GET_ROWS_KERNEL_TILED)) {
            uint8_t * ddr_src1 = (uint8_t *) octx->ctx->ddr_spad_base;
            get_rows_mirror_src1_to_ddr_spad(ddr_src1, vtcm_src1, src1_bytes);
            grctx.src1_data  = ddr_src1;
            grctx.read_index = get_rows_read_index_ddr;
        }
    }

    // Tile-grouped + duplicate-deduped fast path for HTP_GET_ROWS_KERNEL_TILED:
    // Eliminates redundant 32-row column-tile DMAs when multiple requested rows share a tile
    // and skips redundant HVX dequants on duplicate token indices.
    if (kparams->kernel_type == HTP_GET_ROWS_KERNEL_TILED &&
        octx->ctx->mdev.count <= 1 &&
        octx->src[0]->ne[2] == 1u && octx->src[0]->ne[3] == 1u &&
        tasks >= 32u && tasks <= 65534u &&
        octx->ctx->ddr_spad_base != NULL &&
        grctx.read_index == get_rows_read_index_ddr) {
        const uint32_t ne01        = octx->src[0]->ne[1];
        const uint32_t n_col_tiles = (ne01 + HTP_TENSOR_TILE_N_ROWS - 1u) / HTP_TENSOR_TILE_N_ROWS;
        const uint32_t max_uniq    = MIN(tasks, n_col_tiles);
        const size_t   src1_al     = (grctx.src1_data == octx->ctx->ddr_spad_base) ? hex_round_up(src1_bytes, 128u) : 0u;
        const size_t   sz_head     = hex_round_up((size_t) n_col_tiles * sizeof(uint16_t), 128u);
        const size_t   sz_next     = hex_round_up((size_t) tasks * sizeof(uint16_t), 128u);
        const size_t   sz_uniq     = hex_round_up((size_t) max_uniq * sizeof(uint32_t), 128u);
        const size_t   sz_toff     = hex_round_up((size_t) (max_uniq + 1u) * sizeof(uint16_t), 128u);
        const size_t   sz_ttasks   = hex_round_up((size_t) tasks * sizeof(uint16_t), 128u);
        const size_t   sz_trows    = hex_round_up((size_t) tasks * sizeof(uint8_t), 128u);
        const size_t   sz_raw_r    = hex_round_up((size_t) tasks * sizeof(uint8_t), 128u);
        const size_t   total_spad  = src1_al + sz_uniq + sz_toff + sz_ttasks + sz_trows + sz_head + sz_next + sz_raw_r;

        if (total_spad <= octx->ctx->ddr_spad_size) {
            uint8_t *  sp            = (uint8_t *) octx->ctx->ddr_spad_base + src1_al;
            uint32_t * unique_tiles  = (uint32_t *) sp; sp += sz_uniq;
            uint16_t * tile_off      = (uint16_t *) sp; sp += sz_toff;
            uint16_t * tile_tasks    = (uint16_t *) sp; sp += sz_ttasks;
            uint8_t  * tile_rows     = (uint8_t  *) sp; sp += sz_trows;
            uint16_t * head          = (uint16_t *) sp; sp += sz_head;
            uint16_t * next          = (uint16_t *) sp; sp += sz_next;
            uint8_t  * raw_row       = (uint8_t  *) sp;

            memset(head, 0xFF, (size_t) n_col_tiles * sizeof(uint16_t));
            const bool is_i64 = (grctx.idx_type == HTP_TYPE_I64);
            uint32_t n_unique = 0u;
            for (uint32_t i = 0; i < tasks; ++i) {
                const uint64_t raw = is_i64
                    ? ((const uint64_t *) grctx.src1_data)[i]
                    : (uint64_t) ((const uint32_t *) grctx.src1_data)[i];
                if (__builtin_expect(raw >= (uint64_t) ne01, 0)) {
                    FARF(ERROR, "get-rows: out-of-bounds row index (ne01=%u, total_tasks=%u)\n",
                         ne01, total_tasks);
                    return HTP_STATUS_INVAL_PARAMS;
                }
                const uint32_t i01 = (uint32_t) raw;
                const uint32_t ct  = i01 >> 5;
                if (head[ct] == 0xFFFFu) {
                    unique_tiles[n_unique++] = ct;
                }
                next[i]    = head[ct];
                head[ct]   = (uint16_t) i;
                raw_row[i] = (uint8_t) (i01 & 31u);
            }

            // Flatten each unique column tile into contiguous row-sorted slices (read-only for workers)
            uint16_t out_pos = 0u;
            uint16_t r_head[32];
            for (uint32_t u = 0; u < n_unique; ++u) {
                tile_off[u] = out_pos;
                const uint32_t ct = unique_tiles[u];
                uint32_t r_mask = 0u;
                uint16_t t = head[ct];
                while (t != 0xFFFFu) {
                    const uint16_t nxt_t = next[t];
                    const uint8_t  r     = raw_row[t];
                    const uint32_t bit   = 1u << r;
                    if ((r_mask & bit) == 0u) {
                        r_mask |= bit;
                        r_head[r] = 0xFFFFu;
                    }
                    next[t]   = r_head[r];
                    r_head[r] = t;
                    t = nxt_t;
                }
                while (r_mask != 0u) {
                    const uint32_t r = (uint32_t) __builtin_ctz(r_mask);
                    r_mask &= r_mask - 1u;
                    uint16_t rt = r_head[r];
                    while (rt != 0xFFFFu) {
                        tile_tasks[out_pos] = rt;
                        tile_rows[out_pos]  = (uint8_t) r;
                        out_pos++;
                        rt = next[rt];
                    }
                }
            }
            tile_off[n_unique] = out_pos;

            grctx.grp_unique_tiles = unique_tiles;
            grctx.grp_tile_off     = tile_off;
            grctx.grp_tile_tasks   = tile_tasks;
            grctx.grp_tile_rows    = tile_rows;
            grctx.grp_n_unique     = n_unique;
            atomic_store_explicit(&grctx.grp_next_tile, 0u, memory_order_relaxed);
            q_func = get_rows_thread_tiled_grouped;
        }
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
