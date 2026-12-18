// Hexagon simulator (v73 / v79 / v81 --timing) numerical parity & cycle benchmark for:
//   Part A: Fused MoE Router 4->1 (+ optional SCALE) via HTP_OP_TOP_K (HTP_SORT_VARIANT_MOE_ROUTER)
//           vs standalone 4-op chain (SOFT_MAX -> TOP_K -> GET_ROWS -> ROWNORM [+ SCALE]) and FP64 ref.
//   Part B: Fused Lookahead Multi-Source TOP_K + CONCAT(dim=0) via HTP_OP_TOP_K (HTP_SORT_VARIANT_MULTI_CONCAT)
//           vs standalone 3-op chain (2x TOP_K + CONCAT).

#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hex-common.h"
#include "hex-fastdiv.h"
#include "htp-ops.h"
#include "htp-vtcm.h"
#include "argsort-ops.h"
#include "sim-stubs.h"

#include "argsort-ops.c"

void work_queue_run(struct work_queue * q, work_queue_func_t fn, void * data, unsigned int n_workers) {
    (void) q;
    struct dma_queue_s dq = {0};
    struct htp_thread_trace tr = {0};
    htp_thread_t th = { .dma_q = &dq, .trace = &tr };
    for (unsigned int ith = 0; ith < n_workers; ++ith) {
        fn(&th, n_workers, ith, data);
    }
}

static uint32_t g_rng = 0x51a7c9e3u;
static uint32_t xorshift32(void) {
    uint32_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng = x;
    return x;
}

static float rand_uniform(float lo, float hi) {
    const float u = (float) (xorshift32() >> 8) * (1.0f / 16777216.0f);
    return lo + u * (hi - lo);
}

static uint64_t read_pcycles(void) {
    return (uint64_t) hexagon_sim_read_pcycles();
}

static uint8_t * g_vtcm = NULL;
#define SIM_VTCM_SIZE (2u * 1024u * 1024u)

// Standalone 4-op chain running the exact HVX kernels + per-op VTCM DMA round-trips:
//   1. SOFT_MAX (exact hvx_router_softmax_f32 with VTCM DMA read+write)
//   2. TOP_K    (real op_top_k() with VTCM DMA read+write)
//   3. GET_ROWS (probs[idx] with DDR read+write)
//   4. ROWNORM  (hvx_reduce_sum_f32 + clamp + hvx_mul_scalar_f32(1/sum)) [+ optional SCALE]
static void run_standalone_router_4op(
        struct htp_context * ctx,
        const float * logits,
        float * probs_tmp,
        int32_t * out_idx,
        float * w_raw_tmp,
        float * out_w,
        uint32_t E,
        uint32_t M,
        uint32_t k,
        float cmin,
        float cmax,
        float w_scale,
        uint32_t router_flags) {
    dma_queue * dma0 = ctx->dma[0];
    const uint32_t row_stride = (E + 31u) & ~31u;
    const uint32_t row_bytes  = E * (uint32_t) sizeof(float);
    const uint32_t str_bytes  = row_stride * (uint32_t) sizeof(float);

    // Op 1: SOFT_MAX (DDR -> VTCM -> out-of-place htp_hvx_fast_softmax_f32 -> DDR,
    // exact match to op_softmax() in softmax-ops.c)
    {
        float * v_src = (float *) ctx->vtcm_base;
        float * v_dst = (float *) (ctx->vtcm_base + str_bytes);
        for (uint32_t r = 0; r < M; ++r) {
            dma_sync_read(dma0, v_src, (dma_addr_t) (uintptr_t) (logits + (size_t) r * E), row_bytes);
            htp_hvx_fast_softmax_f32((const uint8_t *) v_src, (uint8_t *) v_dst, (int) E);
            dma_sync_write(dma0, (dma_addr_t) (uintptr_t) (probs_tmp + (size_t) r * E), v_dst, row_bytes);
        }
    }

    // Op 2: TOP_K (real op_top_k for E == 256, or exact top_k_small_e_hvx with VTCM DMA)
    if (E == 256u) {
        struct htp_tensor t_src = {0}, t_dst = {0};
        t_src.data = (uint64_t) (uintptr_t) probs_tmp;
        t_src.type = HTP_TYPE_F32;
        t_src.ne[0] = E; t_src.ne[1] = M; t_src.ne[2] = 1; t_src.ne[3] = 1;
        t_src.nb[0] = 4; t_src.nb[1] = E * 4; t_src.nb[2] = M * E * 4; t_src.nb[3] = M * E * 4;
        t_src.size = M * E * 4;

        t_dst.data = (uint64_t) (uintptr_t) out_idx;
        t_dst.type = HTP_TYPE_I32;
        t_dst.ne[0] = k; t_dst.ne[1] = M; t_dst.ne[2] = 1; t_dst.ne[3] = 1;
        t_dst.nb[0] = 4; t_dst.nb[1] = k * 4; t_dst.nb[2] = M * k * 4; t_dst.nb[3] = M * k * 4;
        t_dst.size = M * k * 4;

        struct htp_sort_vtcm_layout sl;
        htp_sort_solve_layout(&sl, E, M, k, ctx->n_hvx, ctx->vtcm_size, true);
        struct htp_sort_kernel_params kp = {0};
        kp.n_hvx         = sl.n_hvx;
        kp.order         = GGML_SORT_ORDER_DESC;
        kp.is_top_k      = 1;
        kp.chunk_elems   = sl.chunk_elems;
        kp.n_chunks      = sl.n_chunks;
        kp.vtcm_size     = (uint32_t) sl.total_bytes;
        kp.merge_elems   = sl.merge_elems;
        kp.n_slots       = sl.n_slots;
        kp.div_ne01      = init_fastdiv_values(M);
        kp.div_ne01_ne02 = init_fastdiv_values(M);

        struct htp_ops_context octx = {0};
        octx.ctx     = ctx;
        octx.src[0]  = &t_src;
        octx.dsts[0] = &t_dst;
        memcpy(octx.kernel_params, &kp, sizeof(kp));
        (void) op_top_k(&octx);
    } else {
        float *    v_buf  = (float *) ctx->vtcm_base;
        uint32_t * v_keys = (uint32_t *) (ctx->vtcm_base + str_bytes);
        int32_t *  v_idx  = (int32_t *)  (ctx->vtcm_base + 2u * str_bytes);
        for (uint32_t r = 0; r < M; ++r) {
            dma_sync_read(dma0, v_buf, (dma_addr_t) (uintptr_t) (probs_tmp + (size_t) r * E), row_bytes);
            top_k_small_e_hvx(v_buf, v_idx, v_keys, E, k);
            dma_sync_write(dma0, (dma_addr_t) (uintptr_t) (out_idx + (size_t) r * k), v_idx, k * sizeof(int32_t));
        }
    }

    // Op 3: GET_ROWS (DDR gather into w_raw_tmp)
    for (uint32_t r = 0; r < M; ++r) {
        const float * pr   = probs_tmp + (size_t) r * E;
        const int32_t * ix = out_idx   + (size_t) r * k;
        float * wr         = w_raw_tmp + (size_t) r * k;
        for (uint32_t j = 0; j < k; ++j) {
            wr[j] = pr[(uint32_t) ix[j]];
        }
    }

    // Op 4: ROWNORM (+ optional SCALE)
    for (uint32_t r = 0; r < M; ++r) {
        const float * s = w_raw_tmp + (size_t) r * k;
        float *       d = out_w     + (size_t) r * k;
        if (router_flags & HTP_ROUTER_FLAG_NORM) {
            float sum = hvx_reduce_sum_f32((const uint8_t *) s, (int) k);
            if (sum < cmin) {
                sum = cmin;
            } else if (sum > cmax) {
                sum = cmax;
            }
            hvx_mul_scalar_f32((uint8_t *) d, (const uint8_t *) s, 1.0f / sum, k);
        } else {
            memcpy(d, s, k * sizeof(float));
        }
        if (router_flags & HTP_ROUTER_FLAG_SCALE) {
            hvx_mul_scalar_f32((uint8_t *) d, (const uint8_t *) d, w_scale, k);
        }
    }
}

// FP64 scalar mathematical reference for MoE Router (exact smallest-index tie-breaking)
static void run_fp64_router_ref(
        const float * logits,
        int32_t * out_idx,
        float * out_w,
        uint32_t E,
        uint32_t M,
        uint32_t k,
        float cmin,
        float cmax,
        float w_scale,
        uint32_t router_flags) {
    double probs[HTP_ROUTER_MAX_E];
    bool   used[HTP_ROUTER_MAX_E];
    for (uint32_t r = 0; r < M; ++r) {
        const float * row = logits + (size_t) r * E;
        double mx = -INFINITY;
        for (uint32_t i = 0; i < E; ++i) {
            double v = (double) row[i];
            if (v > mx) mx = v;
        }
        double sum_exp = 0.0;
        for (uint32_t i = 0; i < E; ++i) {
            double d = (double) row[i] - mx;
            if (d < -88.0) d = -88.0;
            if (d >  88.7228) d = 88.7228;
            double e = exp(d);
            probs[i] = e;
            sum_exp += e;
        }
        double inv = (sum_exp > 0.0) ? (1.0 / sum_exp) : 1.0;
        for (uint32_t i = 0; i < E; ++i) {
            probs[i] *= inv;
            used[i] = false;
        }
        double w_raw[HTP_ROUTER_MAX_K];
        for (uint32_t t = 0; t < k; ++t) {
            int32_t best_i = -1;
            double  best_v = -INFINITY;
            for (uint32_t i = 0; i < E; ++i) {
                if (used[i]) continue;
                if (best_i < 0 || probs[i] > best_v) {
                    best_v = probs[i];
                    best_i = (int32_t) i;
                }
            }
            used[best_i] = true;
            out_idx[(size_t) r * k + t] = best_i;
            w_raw[t] = probs[best_i];
        }
        double s = 0.0;
        for (uint32_t t = 0; t < k; ++t) s += w_raw[t];
        if (router_flags & HTP_ROUTER_FLAG_NORM) {
            if (s < (double) cmin) s = (double) cmin;
            else if (s > (double) cmax) s = (double) cmax;
            for (uint32_t t = 0; t < k; ++t) w_raw[t] /= s;
        }
        if (router_flags & HTP_ROUTER_FLAG_SCALE) {
            for (uint32_t t = 0; t < k; ++t) w_raw[t] *= (double) w_scale;
        }
        for (uint32_t t = 0; t < k; ++t) {
            out_w[(size_t) r * k + t] = (float) w_raw[t];
        }
    }
}

static int run_fused_router(
        struct htp_context * ctx,
        const float * logits,
        int32_t * out_idx,
        float * out_w,
        uint32_t E,
        uint32_t M,
        uint32_t k,
        float cmin,
        float cmax,
        float w_scale,
        uint32_t router_flags,
        uint32_t n_hvx) {
    struct htp_tensor t_src = {0}, t_idx = {0}, t_w = {0};
    t_src.data = (uint64_t) (uintptr_t) logits;
    t_src.type = HTP_TYPE_F32;
    t_src.ne[0] = E; t_src.ne[1] = M; t_src.ne[2] = 1; t_src.ne[3] = 1;
    t_src.nb[0] = 4; t_src.nb[1] = E * 4; t_src.nb[2] = M * E * 4; t_src.nb[3] = M * E * 4;
    t_src.size = M * E * 4;

    t_idx.data = (uint64_t) (uintptr_t) out_idx;
    t_idx.type = HTP_TYPE_I32;
    t_idx.ne[0] = k; t_idx.ne[1] = M; t_idx.ne[2] = 1; t_idx.ne[3] = 1;
    t_idx.nb[0] = 4; t_idx.nb[1] = k * 4; t_idx.nb[2] = M * k * 4; t_idx.nb[3] = M * k * 4;
    t_idx.size = M * k * 4;

    t_w.data = (uint64_t) (uintptr_t) out_w;
    t_w.type = HTP_TYPE_F32;
    t_w.ne[0] = k; t_w.ne[1] = M; t_w.ne[2] = 1; t_w.ne[3] = 1;
    t_w.nb[0] = 4; t_w.nb[1] = k * 4; t_w.nb[2] = M * k * 4; t_w.nb[3] = M * k * 4;
    t_w.size = M * k * 4;

    struct htp_router_vtcm_layout layout;
    htp_router_vtcm_layout_build(&layout, E, M, n_hvx);

    struct htp_sort_kernel_params kp = {0};
    kp.n_hvx       = n_hvx;
    kp.order       = GGML_SORT_ORDER_DESC;
    kp.is_top_k    = 1;
    kp.chunk_elems = layout.row_stride_elems;
    kp.n_chunks    = 1;
    kp.vtcm_size   = (uint32_t) layout.total_bytes;
    kp.n_slots     = layout.chunk_rows;

    struct htp_ops_context octx = {0};
    octx.ctx     = ctx;
    octx.src[0]  = &t_src;
    octx.dsts[0] = &t_idx;
    octx.dsts[1] = &t_w;
    memcpy(&octx.op_params[0], &cmin,    sizeof(float));
    memcpy(&octx.op_params[1], &cmax,    sizeof(float));
    memcpy(&octx.op_params[2], &w_scale, sizeof(float));
    octx.op_params[3]  = (int32_t) router_flags;
    octx.op_params[15] = HTP_SORT_VARIANT_MOE_ROUTER;
    memcpy(octx.kernel_params, &kp, sizeof(kp));

    return op_top_k(&octx);
}

static int run_fused_lookahead(
        struct htp_context * ctx,
        const float * const * srcs,
        uint32_t n_srcs,
        int32_t * out_cat,
        uint32_t E,
        uint32_t M,
        uint32_t k,
        uint32_t n_hvx) {
    struct htp_tensor t_srcs[HTP_TOP_K_MULTI_MAX_SRCS];
    struct htp_tensor t_dst = {0};
    memset(t_srcs, 0, sizeof(t_srcs));

    struct htp_ops_context octx = {0};
    octx.ctx = ctx;

    for (uint32_t s = 0; s < n_srcs; ++s) {
        t_srcs[s].data = (uint64_t) (uintptr_t) srcs[s];
        t_srcs[s].type = HTP_TYPE_F32;
        t_srcs[s].ne[0] = E; t_srcs[s].ne[1] = M; t_srcs[s].ne[2] = 1; t_srcs[s].ne[3] = 1;
        t_srcs[s].nb[0] = 4; t_srcs[s].nb[1] = E * 4; t_srcs[s].nb[2] = M * E * 4; t_srcs[s].nb[3] = M * E * 4;
        t_srcs[s].size = M * E * 4;
        octx.src[s] = &t_srcs[s];
    }

    t_dst.data = (uint64_t) (uintptr_t) out_cat;
    t_dst.type = HTP_TYPE_I32;
    t_dst.ne[0] = n_srcs * k; t_dst.ne[1] = M; t_dst.ne[2] = 1; t_dst.ne[3] = 1;
    t_dst.nb[0] = 4; t_dst.nb[1] = n_srcs * k * 4;
    t_dst.nb[2] = M * n_srcs * k * 4; t_dst.nb[3] = M * n_srcs * k * 4;
    t_dst.size = M * n_srcs * k * 4;
    octx.dsts[0] = &t_dst;

    struct htp_topk_multi_vtcm_layout layout;
    htp_topk_multi_vtcm_layout_build(&layout, E, k, n_srcs, M, n_hvx);

    struct htp_sort_kernel_params kp = {0};
    kp.n_hvx       = n_hvx;
    kp.order       = GGML_SORT_ORDER_DESC;
    kp.is_top_k    = 1;
    kp.chunk_elems = layout.row_stride_elems;
    kp.n_chunks    = 1;
    kp.vtcm_size   = (uint32_t) layout.total_bytes;
    kp.n_slots     = layout.chunk_rows;

    octx.op_params[0]  = (int32_t) n_srcs;
    octx.op_params[1]  = (int32_t) k;
    octx.op_params[15] = HTP_SORT_VARIANT_MULTI_CONCAT;
    memcpy(octx.kernel_params, &kp, sizeof(kp));

    return op_top_k(&octx);
}

static void run_standalone_lookahead_3op(
        struct htp_context * ctx,
        const float * const * srcs,
        uint32_t n_srcs,
        int32_t * tmp_preds,
        int32_t * out_cat,
        uint32_t E,
        uint32_t M,
        uint32_t k) {
    dma_queue * dma0 = ctx->dma[0];
    const uint32_t row_stride = (E + 31u) & ~31u;
    const uint32_t row_bytes  = E * (uint32_t) sizeof(float);
    const uint32_t str_bytes  = row_stride * (uint32_t) sizeof(float);

    for (uint32_t s = 0; s < n_srcs; ++s) {
        int32_t * pred_s = tmp_preds + (size_t) s * M * k;
        if (E == 256u) {
            struct htp_tensor t_src = {0}, t_dst = {0};
            t_src.data = (uint64_t) (uintptr_t) srcs[s];
            t_src.type = HTP_TYPE_F32;
            t_src.ne[0] = E; t_src.ne[1] = M; t_src.ne[2] = 1; t_src.ne[3] = 1;
            t_src.nb[0] = 4; t_src.nb[1] = E * 4; t_src.nb[2] = M * E * 4; t_src.nb[3] = M * E * 4;
            t_src.size = M * E * 4;

            t_dst.data = (uint64_t) (uintptr_t) pred_s;
            t_dst.type = HTP_TYPE_I32;
            t_dst.ne[0] = k; t_dst.ne[1] = M; t_dst.ne[2] = 1; t_dst.ne[3] = 1;
            t_dst.nb[0] = 4; t_dst.nb[1] = k * 4; t_dst.nb[2] = M * k * 4; t_dst.nb[3] = M * k * 4;
            t_dst.size = M * k * 4;

            struct htp_sort_vtcm_layout sl;
            htp_sort_solve_layout(&sl, E, M, k, ctx->n_hvx, ctx->vtcm_size, true);
            struct htp_sort_kernel_params kp = {0};
            kp.n_hvx         = sl.n_hvx;
            kp.order         = GGML_SORT_ORDER_DESC;
            kp.is_top_k      = 1;
            kp.chunk_elems   = sl.chunk_elems;
            kp.n_chunks      = sl.n_chunks;
            kp.vtcm_size     = (uint32_t) sl.total_bytes;
            kp.merge_elems   = sl.merge_elems;
            kp.n_slots       = sl.n_slots;
            kp.div_ne01      = init_fastdiv_values(M);
            kp.div_ne01_ne02 = init_fastdiv_values(M);

            struct htp_ops_context octx = {0};
            octx.ctx     = ctx;
            octx.src[0]  = &t_src;
            octx.dsts[0] = &t_dst;
            memcpy(octx.kernel_params, &kp, sizeof(kp));
            (void) op_top_k(&octx);
        } else {
            float *    v_buf  = (float *) ctx->vtcm_base;
            uint32_t * v_keys = (uint32_t *) (ctx->vtcm_base + str_bytes);
            int32_t *  v_idx  = (int32_t *)  (ctx->vtcm_base + 2u * str_bytes);
            for (uint32_t r = 0; r < M; ++r) {
                dma_sync_read(dma0, v_buf, (dma_addr_t) (uintptr_t) (srcs[s] + (size_t) r * E), row_bytes);
                top_k_small_e_hvx(v_buf, v_idx, v_keys, E, k);
                dma_sync_write(dma0, (dma_addr_t) (uintptr_t) (pred_s + (size_t) r * k), v_idx, k * sizeof(int32_t));
            }
        }
    }

    // CONCAT(dim=0): out_cat[r, s*k .. (s+1)*k-1] = tmp_preds[s][r, 0..k-1]
    for (uint32_t r = 0; r < M; ++r) {
        int32_t * dst_r = out_cat + (size_t) r * n_srcs * k;
        for (uint32_t s = 0; s < n_srcs; ++s) {
            memcpy(dst_r + s * k, tmp_preds + ((size_t) s * M + r) * k, k * sizeof(int32_t));
        }
    }
}

enum dist_mode {
    DIST_RANDOM = 0,
    DIST_TIED,
    DIST_NEGATIVE,
    DIST_NEAR_ZERO,
    DIST_EXTREME,
    DIST_CLAMP_FLOOR,
    DIST_NAN_NINF,
};

static void fill_logits(float * buf, uint32_t E, uint32_t M, enum dist_mode mode) {
    for (uint32_t r = 0; r < M; ++r) {
        float * row = buf + (size_t) r * E;
        switch (mode) {
            case DIST_RANDOM:
                for (uint32_t i = 0; i < E; ++i) row[i] = rand_uniform(-5.0f, 5.0f);
                break;
            case DIST_TIED:
                if (r == 0) {
                    // All identical values: must select 0, 1, ..., k-1 strictly in ascending order!
                    for (uint32_t i = 0; i < E; ++i) row[i] = 1.25f;
                } else {
                    // Cross-vector & cross-lane ties (e.g. idx 128 == idx 1 == idx 239)
                    for (uint32_t i = 0; i < E; ++i) row[i] = -3.0f;
                    uint32_t picks[12] = { 0, 1, 31, 32, 33, 64, 95, 128, 129, 192, 224, 255 };
                    for (uint32_t p = 0; p < 12; ++p) {
                        uint32_t idx = picks[p] % E;
                        row[idx] = (p < 6) ? 2.5f : 1.0f;
                    }
                    if (E >= 4) {
                        row[2] = -0.0f;
                        row[3] = +0.0f;
                    }
                }
                break;
            case DIST_NEGATIVE:
                for (uint32_t i = 0; i < E; ++i) row[i] = rand_uniform(-120.0f, -50.0f);
                break;
            case DIST_NEAR_ZERO:
                for (uint32_t i = 0; i < E; ++i) {
                    if ((i & 7u) == 0u) row[i] = -0.0f;
                    else if ((i & 7u) == 1u) row[i] = +0.0f;
                    else row[i] = rand_uniform(-1e-6f, 1e-6f);
                }
                break;
            case DIST_EXTREME:
                if ((r & 1u) == 0u) {
                    for (uint32_t i = 0; i < E; ++i) row[i] = 10000.0f + rand_uniform(-2.0f, 2.0f);
                } else {
                    for (uint32_t i = 0; i < E; ++i) row[i] = rand_uniform(-1000.0f, -500.0f);
                    row[(r * 17u + 5u) % E] = 1000.0f; // single extreme peak, rest underflow to tied exp(-88)
                }
                break;
            case DIST_CLAMP_FLOOR:
                // Equal logits so top-k softmax sum = k / E (e.g. 8/256 = 0.03125), tested with cmin = 0.5f
                for (uint32_t i = 0; i < E; ++i) row[i] = 0.0f;
                break;
            case DIST_NAN_NINF:
                if (r == 0) {
                    for (uint32_t i = 0; i < E; ++i) row[i] = -INFINITY;
                } else {
                    for (uint32_t i = 0; i < E; ++i) row[i] = rand_uniform(-4.0f, 4.0f);
                    row[0] = NAN;
                    if (E > 33) row[33] = -INFINITY;
                    if (E > 128) row[128] = NAN;
                }
                break;
        }
    }
}

static int check_router_case(
        struct htp_context * ctx,
        const char * name,
        uint32_t E,
        uint32_t M,
        uint32_t k,
        enum dist_mode mode,
        float cmin,
        float cmax,
        float w_scale,
        uint32_t router_flags,
        uint32_t n_hvx,
        bool check_fp64) {
    float *   logits    = (float *)   aligned_alloc(128, hex_round_up((size_t) M * E * sizeof(float), 128));
    float *   probs_tmp = (float *)   aligned_alloc(128, hex_round_up((size_t) M * E * sizeof(float), 128));
    float *   w_raw_tmp = (float *)   aligned_alloc(128, hex_round_up((size_t) M * k * sizeof(float), 128));
    int32_t * ref_idx   = (int32_t *) aligned_alloc(128, hex_round_up((size_t) M * k * sizeof(int32_t), 128));
    float *   ref_w     = (float *)   aligned_alloc(128, hex_round_up((size_t) M * k * sizeof(float), 128));
    int32_t * fused_idx = (int32_t *) aligned_alloc(128, hex_round_up((size_t) M * k * sizeof(int32_t), 128));
    float *   fused_w   = (float *)   aligned_alloc(128, hex_round_up((size_t) M * k * sizeof(float), 128));
    int32_t * fp64_idx  = (int32_t *) aligned_alloc(128, hex_round_up((size_t) M * k * sizeof(int32_t), 128));
    float *   fp64_w    = (float *)   aligned_alloc(128, hex_round_up((size_t) M * k * sizeof(float), 128));

    fill_logits(logits, E, M, mode);

    run_standalone_router_4op(ctx, logits, probs_tmp, ref_idx, w_raw_tmp, ref_w,
                              E, M, k, cmin, cmax, w_scale, router_flags);
    int st = run_fused_router(ctx, logits, fused_idx, fused_w,
                              E, M, k, cmin, cmax, w_scale, router_flags, n_hvx);
    if (st != HTP_STATUS_OK) {
        printf("FAIL %s: fused status=%d\n", name, st);
        return 1;
    }

    int idx_mismatches = 0;
    int dup_errs = 0;
    float max_abs_vs_4op = 0.0f;
    uint32_t max_ulp_vs_4op = 0;

    for (uint32_t r = 0; r < M; ++r) {
        for (uint32_t j = 0; j < k; ++j) {
            const size_t pos = (size_t) r * k + j;
            const int32_t a = fused_idx[pos];
            const int32_t b = ref_idx[pos];
            if (a != b) idx_mismatches++;
            if (a < 0 || (uint32_t) a >= E) dup_errs++;
            for (uint32_t j2 = j + 1u; j2 < k; ++j2) {
                if (fused_idx[(size_t) r * k + j2] == a) dup_errs++;
            }
            const float fa = fused_w[pos];
            const float fb = ref_w[pos];
            if (!(isnan(fa) && isnan(fb))) {
                float diff = fabsf(fa - fb);
                if (diff > max_abs_vs_4op) max_abs_vs_4op = diff;
                uint32_t ulp = 0;
                if (!(fa == 0.0f && fb == 0.0f)) {
                    uint32_t ua, ub;
                    memcpy(&ua, &fa, 4); memcpy(&ub, &fb, 4);
                    ulp = ua > ub ? (ua - ub) : (ub - ua);
                }
                if (ulp > max_ulp_vs_4op) max_ulp_vs_4op = ulp;
            }
        }
    }

    float max_abs_vs_fp64 = 0.0f;
    int fp64_idx_mismatches = 0;
    if (check_fp64) {
        run_fp64_router_ref(logits, fp64_idx, fp64_w, E, M, k, cmin, cmax, w_scale, router_flags);
        for (uint32_t i = 0; i < M * k; ++i) {
            if (fused_idx[i] != fp64_idx[i]) fp64_idx_mismatches++;
            float diff = fabsf(fused_w[i] - fp64_w[i]);
            if (diff > max_abs_vs_fp64) max_abs_vs_fp64 = diff;
        }
    }

    int fail = 0;
    if (idx_mismatches > 0 || dup_errs > 0 || max_abs_vs_4op > 1e-6f) fail = 1;
    if (check_fp64 && (max_abs_vs_fp64 > 1e-6f || (mode == DIST_TIED && fp64_idx_mismatches > 0))) fail = 1;

    printf("%s %-30s E=%-3u M=%-3u k=%-2u nhvx=%u | idx_diff=%d dup=%d | vs4op max_abs=%.2e ulp=%u | vsFP64 max_abs=%.2e idx_diff=%d\n",
           fail ? "FAIL" : "OK  ", name, (unsigned) E, (unsigned) M, (unsigned) k, (unsigned) n_hvx,
           idx_mismatches, dup_errs, max_abs_vs_4op, (unsigned) max_ulp_vs_4op,
           max_abs_vs_fp64, fp64_idx_mismatches);

    if (fail) {
        printf("  DETAIL %s row1 fused:", name);
        for (uint32_t j = 0; j < k && M > 1; ++j) printf(" %d", (int) fused_idx[k + j]);
        if (check_fp64 && M > 1) {
            printf(" | fp64:");
            for (uint32_t j = 0; j < k; ++j) printf(" %d", (int) fp64_idx[k + j]);
        }
        printf("\n");
    }

    free(logits); free(probs_tmp); free(w_raw_tmp);
    free(ref_idx); free(ref_w); free(fused_idx); free(fused_w);
    free(fp64_idx); free(fp64_w);
    return fail;
}

static int check_lookahead_case(
        struct htp_context * ctx,
        const char * name,
        uint32_t E,
        uint32_t M,
        uint32_t k,
        uint32_t n_srcs,
        enum dist_mode mode,
        uint32_t n_hvx) {
    float * srcs[HTP_TOP_K_MULTI_MAX_SRCS];
    for (uint32_t s = 0; s < n_srcs; ++s) {
        srcs[s] = (float *) aligned_alloc(128, hex_round_up((size_t) M * E * sizeof(float), 128));
        fill_logits(srcs[s], E, M, mode);
    }
    int32_t * tmp_preds = (int32_t *) aligned_alloc(128, hex_round_up((size_t) n_srcs * M * k * sizeof(int32_t), 128));
    int32_t * ref_cat   = (int32_t *) aligned_alloc(128, hex_round_up((size_t) n_srcs * M * k * sizeof(int32_t), 128));
    int32_t * fused_cat = (int32_t *) aligned_alloc(128, hex_round_up((size_t) n_srcs * M * k * sizeof(int32_t), 128));

    run_standalone_lookahead_3op(ctx, (const float * const *) srcs, n_srcs, tmp_preds, ref_cat, E, M, k);
    int st = run_fused_lookahead(ctx, (const float * const *) srcs, n_srcs, fused_cat, E, M, k, n_hvx);
    if (st != HTP_STATUS_OK) {
        printf("FAIL %s: fused status=%d\n", name, st);
        return 1;
    }

    int mismatches = 0;
    int dup_errs = 0;
    for (uint32_t r = 0; r < M; ++r) {
        for (uint32_t s = 0; s < n_srcs; ++s) {
            const int32_t * fa = fused_cat + ((size_t) r * n_srcs + s) * k;
            const int32_t * rb = ref_cat   + ((size_t) r * n_srcs + s) * k;
            for (uint32_t j = 0; j < k; ++j) {
                if (fa[j] != rb[j]) mismatches++;
                if (fa[j] < 0 || (uint32_t) fa[j] >= E) dup_errs++;
                for (uint32_t j2 = j + 1u; j2 < k; ++j2) {
                    if (fa[j2] == fa[j]) dup_errs++;
                }
            }
        }
    }

    int fail = (mismatches > 0 || dup_errs > 0) ? 1 : 0;
    printf("%s %-30s E=%-3u M=%-3u k=%-2u srcs=%u nhvx=%u | idx_diff=%d dup=%d\n",
           fail ? "FAIL" : "OK  ", name, (unsigned) E, (unsigned) M, (unsigned) k,
           (unsigned) n_srcs, (unsigned) n_hvx, mismatches, dup_errs);

    for (uint32_t s = 0; s < n_srcs; ++s) free(srcs[s]);
    free(tmp_preds); free(ref_cat); free(fused_cat);
    return fail;
}

static void bench_router(struct htp_context * ctx, uint32_t E, uint32_t M, uint32_t k, uint32_t iters) {
    float *   logits    = (float *)   aligned_alloc(128, hex_round_up((size_t) M * E * sizeof(float), 128));
    float *   probs_tmp = (float *)   aligned_alloc(128, hex_round_up((size_t) M * E * sizeof(float), 128));
    float *   w_raw_tmp = (float *)   aligned_alloc(128, hex_round_up((size_t) M * k * sizeof(float), 128));
    int32_t * out_idx   = (int32_t *) aligned_alloc(128, hex_round_up((size_t) M * k * sizeof(int32_t), 128));
    float *   out_w     = (float *)   aligned_alloc(128, hex_round_up((size_t) M * k * sizeof(float), 128));
    fill_logits(logits, E, M, DIST_RANDOM);

    // Warmup
    run_standalone_router_4op(ctx, logits, probs_tmp, out_idx, w_raw_tmp, out_w,
                              E, M, k, 6.103515625e-5f, INFINITY, 1.0f, HTP_ROUTER_FLAG_NORM);
    run_fused_router(ctx, logits, out_idx, out_w, E, M, k, 6.103515625e-5f, INFINITY, 1.0f, HTP_ROUTER_FLAG_NORM, 1u);

    uint64_t t0 = read_pcycles();
    for (uint32_t it = 0; it < iters; ++it) {
        run_standalone_router_4op(ctx, logits, probs_tmp, out_idx, w_raw_tmp, out_w,
                                  E, M, k, 6.103515625e-5f, INFINITY, 1.0f, HTP_ROUTER_FLAG_NORM);
    }
    uint64_t cyc_4op = (read_pcycles() - t0) / iters;

    t0 = read_pcycles();
    for (uint32_t it = 0; it < iters; ++it) {
        run_fused_router(ctx, logits, out_idx, out_w, E, M, k, 6.103515625e-5f, INFINITY, 1.0f, HTP_ROUTER_FLAG_NORM, 1u);
    }
    uint64_t cyc_fused_1t = (read_pcycles() - t0) / iters;

    const uint32_t mt = MIN(M, ctx->n_hvx);
    t0 = read_pcycles();
    for (uint32_t it = 0; it < iters; ++it) {
        run_fused_router(ctx, logits, out_idx, out_w, E, M, k, 6.103515625e-5f, INFINITY, 1.0f, HTP_ROUTER_FLAG_NORM, mt);
    }
    uint64_t cyc_fused_mt = (read_pcycles() - t0) / iters;

    printf("BENCH_ROUTER    E=%-3u M=%-3u k=%-2u | 4op=%8llu cyc | fused_1t=%8llu cyc (%.2fx) | fused_%ut_tot=%8llu cyc (par~%llu)\n",
           (unsigned) E, (unsigned) M, (unsigned) k,
           (unsigned long long) cyc_4op,
           (unsigned long long) cyc_fused_1t,
           (double) cyc_4op / (double) (cyc_fused_1t ? cyc_fused_1t : 1),
           (unsigned) mt,
           (unsigned long long) cyc_fused_mt,
           (unsigned long long) (cyc_fused_mt / (mt ? mt : 1)));

    free(logits); free(probs_tmp); free(w_raw_tmp); free(out_idx); free(out_w);
}

static void bench_lookahead(struct htp_context * ctx, uint32_t E, uint32_t M, uint32_t k, uint32_t iters) {
    float * srcs[2];
    srcs[0] = (float *) aligned_alloc(128, hex_round_up((size_t) M * E * sizeof(float), 128));
    srcs[1] = (float *) aligned_alloc(128, hex_round_up((size_t) M * E * sizeof(float), 128));
    fill_logits(srcs[0], E, M, DIST_RANDOM);
    fill_logits(srcs[1], E, M, DIST_RANDOM);

    int32_t * tmp_preds = (int32_t *) aligned_alloc(128, hex_round_up((size_t) 2u * M * k * sizeof(int32_t), 128));
    int32_t * out_cat   = (int32_t *) aligned_alloc(128, hex_round_up((size_t) 2u * M * k * sizeof(int32_t), 128));

    run_standalone_lookahead_3op(ctx, (const float * const *) srcs, 2u, tmp_preds, out_cat, E, M, k);
    run_fused_lookahead(ctx, (const float * const *) srcs, 2u, out_cat, E, M, k, 1u);

    uint64_t t0 = read_pcycles();
    for (uint32_t it = 0; it < iters; ++it) {
        run_standalone_lookahead_3op(ctx, (const float * const *) srcs, 2u, tmp_preds, out_cat, E, M, k);
    }
    uint64_t cyc_3op = (read_pcycles() - t0) / iters;

    t0 = read_pcycles();
    for (uint32_t it = 0; it < iters; ++it) {
        run_fused_lookahead(ctx, (const float * const *) srcs, 2u, out_cat, E, M, k, 1u);
    }
    uint64_t cyc_fused_1t = (read_pcycles() - t0) / iters;

    const uint32_t mt = MIN(M, ctx->n_hvx);
    t0 = read_pcycles();
    for (uint32_t it = 0; it < iters; ++it) {
        run_fused_lookahead(ctx, (const float * const *) srcs, 2u, out_cat, E, M, k, mt);
    }
    uint64_t cyc_fused_mt = (read_pcycles() - t0) / iters;

    printf("BENCH_LOOKAHEAD E=%-3u M=%-3u k=%-2u | 3op=%8llu cyc | fused_1t=%8llu cyc (%.2fx) | fused_%ut_tot=%8llu cyc (par~%llu)\n",
           (unsigned) E, (unsigned) M, (unsigned) k,
           (unsigned long long) cyc_3op,
           (unsigned long long) cyc_fused_1t,
           (double) cyc_3op / (double) (cyc_fused_1t ? cyc_fused_1t : 1),
           (unsigned) mt,
           (unsigned long long) cyc_fused_mt,
           (unsigned long long) (cyc_fused_mt / (mt ? mt : 1)));

    free(srcs[0]); free(srcs[1]); free(tmp_preds); free(out_cat);
}

int main(void) {
    SIM_ACQUIRE_HVX;
    SIM_SET_HVX_DOUBLE_MODE;

    g_vtcm = (uint8_t *) aligned_alloc(4096, SIM_VTCM_SIZE);
    if (!g_vtcm) {
        printf("FAIL: VTCM alloc\n");
        return 1;
    }

    struct dma_queue_s dma0 = {0};
    struct htp_context ctx = {0};
    ctx.vtcm_base = g_vtcm;
    ctx.vtcm_size = SIM_VTCM_SIZE;
    ctx.n_hvx     = 4u;
    ctx.n_hvx_div = init_fastdiv_values(ctx.n_hvx);
    ctx.mdev.count = 0;
    for (uint32_t i = 0; i < HTP_OP_MAX_NHVX; ++i) {
        ctx.dma[i] = &dma0;
    }

    int failures = 0;
    const float cmin_std = 6.103515625e-5f;

    // Part A: MoE Router 4->1 parity across shapes, k, flags, and edge-case distributions
    failures += check_router_case(&ctx, "router_256_m1_k8_rand",    256,   1,  8, DIST_RANDOM,      cmin_std, INFINITY, 1.0f, HTP_ROUTER_FLAG_NORM, 1, true);
    failures += check_router_case(&ctx, "router_256_m6_k8_rand",    256,   6,  8, DIST_RANDOM,      cmin_std, INFINITY, 1.0f, HTP_ROUTER_FLAG_NORM, 4, true);
    failures += check_router_case(&ctx, "router_256_m64_k8_mt",     256,  64,  8, DIST_RANDOM,      cmin_std, INFINITY, 1.0f, HTP_ROUTER_FLAG_NORM, 4, false);
    failures += check_router_case(&ctx, "router_256_m160_chunked",  256, 160,  8, DIST_RANDOM,      cmin_std, INFINITY, 1.0f, HTP_ROUTER_FLAG_NORM, 4, false);
    failures += check_router_case(&ctx, "router_256_k8_scaled",     256,   2,  8, DIST_RANDOM,      cmin_std, INFINITY, 2.5f, HTP_ROUTER_FLAG_NORM | HTP_ROUTER_FLAG_SCALE, 1, true);
    failures += check_router_case(&ctx, "router_256_k8_tied",       256,   3,  8, DIST_TIED,        cmin_std, INFINITY, 1.0f, HTP_ROUTER_FLAG_NORM, 1, true);
    failures += check_router_case(&ctx, "router_256_k8_neg",        256,   2,  8, DIST_NEGATIVE,    cmin_std, INFINITY, 1.0f, HTP_ROUTER_FLAG_NORM, 1, true);
    failures += check_router_case(&ctx, "router_256_k8_near0",      256,   4,  8, DIST_NEAR_ZERO,   cmin_std, INFINITY, 1.0f, HTP_ROUTER_FLAG_NORM, 1, false);
    failures += check_router_case(&ctx, "router_256_k8_extreme",    256,   4,  8, DIST_EXTREME,     cmin_std, INFINITY, 1.0f, HTP_ROUTER_FLAG_NORM, 1, false);
    failures += check_router_case(&ctx, "router_256_k8_clamp_hi",   256,   2,  8, DIST_CLAMP_FLOOR, 0.5f,     INFINITY, 1.0f, HTP_ROUTER_FLAG_NORM, 1, true);
    failures += check_router_case(&ctx, "router_256_k8_nan_ninf",   256,   4,  8, DIST_NAN_NINF,    cmin_std, INFINITY, 1.0f, HTP_ROUTER_FLAG_NORM, 1, false);

    // Arbitrary E <= 512 & k in {2, 4, 6, 8, 16}
    failures += check_router_case(&ctx, "router_64_m6_k2",           64,   2,  2, DIST_RANDOM,      cmin_std, INFINITY, 1.0f, HTP_ROUTER_FLAG_NORM, 1, true);
    failures += check_router_case(&ctx, "router_128_m6_k4_tied",    128,   3,  4, DIST_TIED,        cmin_std, INFINITY, 1.0f, HTP_ROUTER_FLAG_NORM, 1, true);
    failures += check_router_case(&ctx, "router_512_m6_k16",        512,   2, 16, DIST_RANDOM,      cmin_std, INFINITY, 1.0f, HTP_ROUTER_FLAG_NORM, 1, true);
    failures += check_router_case(&ctx, "router_512_m16_k8_mt",     512,  16,  8, DIST_RANDOM,      cmin_std, INFINITY, 1.0f, HTP_ROUTER_FLAG_NORM, 4, false);
    failures += check_router_case(&ctx, "router_100_m6_k6_unalign", 100,   2,  6, DIST_RANDOM,      cmin_std, INFINITY, 1.0f, HTP_ROUTER_FLAG_NORM, 1, true);

    // Part B: Lookahead Multi-Source TOP_K + CONCAT parity
    failures += check_lookahead_case(&ctx, "la_256_m1_k16_2src",    256,   1, 16, 2, DIST_RANDOM,   1);
    failures += check_lookahead_case(&ctx, "la_256_m6_k16_2src",    256,   6, 16, 2, DIST_RANDOM,   4);
    failures += check_lookahead_case(&ctx, "la_256_m64_k16_2src_mt",256,  64, 16, 2, DIST_RANDOM,   4);
    failures += check_lookahead_case(&ctx, "la_256_m80_chunked",    256,  80, 16, 2, DIST_RANDOM,   4);
    failures += check_lookahead_case(&ctx, "la_256_m6_k16_3src",    256,   6, 16, 3, DIST_RANDOM,   4);
    failures += check_lookahead_case(&ctx, "la_256_m6_k16_tied",    256,   4, 16, 2, DIST_TIED,     1);
    failures += check_lookahead_case(&ctx, "la_256_m4_k16_nan",     256,   4, 16, 2, DIST_NAN_NINF, 1);
    failures += check_lookahead_case(&ctx, "la_128_m6_k8_2src",     128,   6,  8, 2, DIST_RANDOM,   1);
    failures += check_lookahead_case(&ctx, "la_512_m6_k16_2src",    512,   6, 16, 2, DIST_RANDOM,   1);
    failures += check_lookahead_case(&ctx, "la_100_m6_k6_unalign",  100,   6,  6, 2, DIST_RANDOM,   1);

    // Regression: cross-vector equal-logit symmetry (vec 0 idx 11 == vec 1 idx 55) under Full-LTO
    // and single-chunk in-place dst_w aliasing logits (warm-decode ov_wl=1 layout).
    {
        const uint32_t E = 256u, M = 6u, k = 8u;
        float   * logits_orig = (float *)   aligned_alloc(128, (size_t) M * E * sizeof(float));
        float   * logits_work = (float *)   aligned_alloc(128, (size_t) M * E * sizeof(float));
        float   * probs_tmp   = (float *)   aligned_alloc(128, (size_t) M * E * sizeof(float));
        float   * w_raw_tmp   = (float *)   aligned_alloc(128, (size_t) M * k * sizeof(float));
        int32_t * ref_idx     = (int32_t *) aligned_alloc(128, (size_t) M * k * sizeof(int32_t));
        float   * ref_w       = (float *)   aligned_alloc(128, (size_t) M * k * sizeof(float));
        int32_t * f_idx       = (int32_t *) aligned_alloc(128, (size_t) M * k * sizeof(int32_t));
        for (uint32_t r = 0; r < M; ++r) {
            for (uint32_t i = 0; i < E; ++i) {
                logits_orig[(size_t) r * E + i] = rand_uniform(-8.0f, 1.5f);
            }
            // Place a cross-vector tie right in the top-k boundary (idx 11 in vec 0 == idx 55 in vec 1)
            logits_orig[(size_t) r * E + 11] = 2.25f;
            logits_orig[(size_t) r * E + 55] = 2.25f;
        }
        run_standalone_router_4op(&ctx, logits_orig, probs_tmp, ref_idx, w_raw_tmp, ref_w,
                                  E, M, k, cmin_std, INFINITY, 1.0f, HTP_ROUTER_FLAG_NORM);

        // Execute fused MOE_ROUTER with dst_w aliasing logits_work + 32 floats (+128B offset)
        memcpy(logits_work, logits_orig, (size_t) M * E * sizeof(float));
        float * aliased_w = logits_work + 32u;

        struct htp_tensor t_src = {0}, t_di = {0}, t_dw = {0};
        t_src.data = (uint64_t) (uintptr_t) logits_work;
        t_src.type = HTP_TYPE_F32;
        t_src.ne[0] = E; t_src.ne[1] = M; t_src.ne[2] = 1; t_src.ne[3] = 1;
        t_src.nb[0] = 4; t_src.nb[1] = E * 4; t_src.nb[2] = M * E * 4; t_src.nb[3] = M * E * 4;
        t_src.size = M * E * 4;

        t_di.data = (uint64_t) (uintptr_t) f_idx;
        t_di.type = HTP_TYPE_I32;
        t_di.ne[0] = k; t_di.ne[1] = M; t_di.ne[2] = 1; t_di.ne[3] = 1;
        t_di.nb[0] = 4; t_di.nb[1] = k * 4; t_di.nb[2] = M * k * 4; t_di.nb[3] = M * k * 4;
        t_di.size = M * k * 4;

        t_dw.data = (uint64_t) (uintptr_t) aliased_w;
        t_dw.type = HTP_TYPE_F32;
        t_dw.ne[0] = k; t_dw.ne[1] = M; t_dw.ne[2] = 1; t_dw.ne[3] = 1;
        t_dw.nb[0] = 4; t_dw.nb[1] = k * 4; t_dw.nb[2] = M * k * 4; t_dw.nb[3] = M * k * 4;
        t_dw.size = M * k * 4;

        struct htp_router_vtcm_layout rl;
        htp_router_vtcm_layout_build(&rl, E, M, 4u);
        struct htp_sort_kernel_params kp = {0};
        kp.n_hvx       = 4u;
        kp.order       = GGML_SORT_ORDER_DESC;
        kp.is_top_k    = 1u;
        kp.chunk_elems = rl.row_stride_elems;
        kp.n_chunks    = 1u;
        kp.vtcm_size   = (uint32_t) rl.total_bytes;
        kp.n_slots     = rl.chunk_rows;

        struct htp_ops_context octx = {0};
        octx.ctx     = &ctx;
        octx.src[0]  = &t_src;
        octx.dsts[0] = &t_di;
        octx.dsts[1] = &t_dw;
        const float cmax_inf = INFINITY, one = 1.0f;
        memcpy(&octx.op_params[0], &cmin_std, sizeof(float));
        memcpy(&octx.op_params[1], &cmax_inf, sizeof(float));
        memcpy(&octx.op_params[2], &one,      sizeof(float));
        octx.op_params[3]  = (int32_t) HTP_ROUTER_FLAG_NORM;
        octx.op_params[15] = HTP_SORT_VARIANT_MOE_ROUTER;
        memcpy(octx.kernel_params, &kp, sizeof(kp));

        const int rc = op_top_k(&octx);
        int bad = (rc != HTP_STATUS_OK);
        for (uint32_t r = 0; r < M; ++r) {
            if (f_idx[r * k + 0] != 11 || f_idx[r * k + 1] != 55) bad++;
            for (uint32_t j = 0; j < k; ++j) {
                uint32_t u_f, u_r;
                memcpy(&u_f, &aliased_w[r * k + j], 4);
                memcpy(&u_r, &ref_w[r * k + j], 4);
                if (f_idx[r * k + j] != ref_idx[r * k + j] || u_f != u_r) bad++;
            }
        }
        if (bad != 0) {
            printf("FAIL: router_256_m6_crossvec_tie_aliased_w bad=%d rc=%d\n", bad, rc);
            failures++;
        } else {
            printf("PASS: router_256_m6_crossvec_tie_aliased_w (0-ULP exact, idx[0]=11 idx[1]=55)\n");
        }
        free(logits_orig); free(logits_work); free(probs_tmp); free(w_raw_tmp);
        free(ref_idx); free(ref_w); free(f_idx);
    }

    // MiniCPM5 Sigmoid + Bias + Strided-View (ARGSORT->VIEW) + Norm + Scale parity across E={160,100}, M={1,6,160}
    {
        struct {
            uint32_t E;
            uint32_t M;
        } em_cases[] = {
            { 160u,   1u },
            { 160u,   6u },
            { 160u, 160u },
            { 100u,   1u },
            { 100u,   6u },
        };
        const uint32_t k = 16u;
        const uint32_t mode_flags[] = {
            HTP_ROUTER_FLAG_SIGMOID    | HTP_ROUTER_FLAG_BIAS | HTP_ROUTER_FLAG_NORM | HTP_ROUTER_FLAG_SCALE,
            HTP_ROUTER_FLAG_NO_SOFTMAX | HTP_ROUTER_FLAG_BIAS | HTP_ROUTER_FLAG_NORM | HTP_ROUTER_FLAG_SCALE,
        };
        for (size_t mi = 0; mi < sizeof(em_cases) / sizeof(em_cases[0]); ++mi) {
            const uint32_t E = em_cases[mi].E;
            const uint32_t M = em_cases[mi].M;
            for (size_t fi = 0; fi < sizeof(mode_flags) / sizeof(mode_flags[0]); ++fi) {
                const uint32_t rflags = mode_flags[fi];
                const bool is_sigmoid = (rflags & HTP_ROUTER_FLAG_SIGMOID) != 0u;
                const float w_scale = 2.5f;

                float   * src_in = (float *)   aligned_alloc(128, hex_round_up((size_t) M * E * sizeof(float), 128));
                float   * bias   = (float *)   aligned_alloc(128, hex_round_up((size_t) E * sizeof(float), 128));
                int32_t * f_idx  = (int32_t *) aligned_alloc(128, hex_round_up((size_t) M * E * sizeof(int32_t), 128)); // strided nb1 = E*4
                float   * f_w    = (float *)   aligned_alloc(128, hex_round_up((size_t) M * k * sizeof(float), 128));
                memset(f_idx, 0x7f, hex_round_up((size_t) M * E * sizeof(int32_t), 128));

                for (uint32_t i = 0; i < E; ++i) {
                    bias[i] = rand_uniform(-0.25f, 0.25f);
                }
                for (uint32_t r = 0; r < M; ++r) {
                    for (uint32_t i = 0; i < E; ++i) {
                        float v = rand_uniform(-4.0f, 4.0f);
                        src_in[(size_t) r * E + i] = is_sigmoid ? v : (1.0f / (1.0f + expf(-v)));
                    }
                }

                struct htp_tensor t_src = {0}, t_bias = {0}, t_di = {0}, t_dw = {0};
                t_src.data = (uint64_t) (uintptr_t) src_in;
                t_src.type = HTP_TYPE_F32;
                t_src.ne[0] = E; t_src.ne[1] = M; t_src.ne[2] = 1; t_src.ne[3] = 1;
                t_src.nb[0] = 4; t_src.nb[1] = E * 4; t_src.nb[2] = M * E * 4; t_src.nb[3] = M * E * 4;
                t_src.size = M * E * 4;

                t_bias.data = (uint64_t) (uintptr_t) bias;
                t_bias.type = HTP_TYPE_F32;
                t_bias.ne[0] = E; t_bias.ne[1] = 1; t_bias.ne[2] = 1; t_bias.ne[3] = 1;
                t_bias.nb[0] = 4; t_bias.nb[1] = E * 4; t_bias.nb[2] = E * 4; t_bias.nb[3] = E * 4;
                t_bias.size = E * 4;

                t_di.data = (uint64_t) (uintptr_t) f_idx;
                t_di.type = HTP_TYPE_I32;
                t_di.ne[0] = k; t_di.ne[1] = M; t_di.ne[2] = 1; t_di.ne[3] = 1;
                t_di.nb[0] = 4; t_di.nb[1] = E * 4; t_di.nb[2] = M * E * 4; t_di.nb[3] = M * E * 4;
                t_di.size = M * E * 4;

                t_dw.data = (uint64_t) (uintptr_t) f_w;
                t_dw.type = HTP_TYPE_F32;
                t_dw.ne[0] = k; t_dw.ne[1] = M; t_dw.ne[2] = 1; t_dw.ne[3] = 1;
                t_dw.nb[0] = 4; t_dw.nb[1] = k * 4; t_dw.nb[2] = M * k * 4; t_dw.nb[3] = M * k * 4;
                t_dw.size = M * k * 4;

                const uint32_t n_hvx = (M <= 1u) ? 1u : MIN(M, 4u);
                struct htp_router_vtcm_layout rl;
                htp_router_vtcm_layout_build_ex(&rl, E, M, n_hvx, true);
                struct htp_sort_kernel_params kp = {0};
                kp.n_hvx       = n_hvx;
                kp.order       = GGML_SORT_ORDER_DESC;
                kp.is_top_k    = 1u;
                kp.chunk_elems = rl.row_stride_elems;
                kp.n_chunks    = 1u;
                kp.vtcm_size   = (uint32_t) rl.total_bytes;
                kp.n_slots     = rl.chunk_rows;

                struct htp_ops_context octx = {0};
                octx.ctx     = &ctx;
                octx.src[0]  = &t_src;
                octx.src[1]  = &t_bias;
                octx.dsts[0] = &t_di;
                octx.dsts[1] = &t_dw;
                const float cmax_inf = INFINITY;
                memcpy(&octx.op_params[0], &cmin_std, sizeof(float));
                memcpy(&octx.op_params[1], &cmax_inf, sizeof(float));
                memcpy(&octx.op_params[2], &w_scale,  sizeof(float));
                octx.op_params[3]  = (int32_t) rflags;
                octx.op_params[15] = HTP_SORT_VARIANT_MOE_ROUTER;
                memcpy(octx.kernel_params, &kp, sizeof(kp));

                const int rc = op_top_k(&octx);
                int idx_diff = 0;
                int pad_diff = 0;
                double max_abs = 0.0;
                int nan_cnt = 0;

                for (uint32_t r = 0; r < M; ++r) {
                    double probs_ref[HTP_ROUTER_MAX_E];
                    double sel_ref[HTP_ROUTER_MAX_E];
                    bool   used_ref[HTP_ROUTER_MAX_E];
                    for (uint32_t i = 0; i < E; ++i) {
                        double x = (double) src_in[(size_t) r * E + i];
                        double p = is_sigmoid ? (1.0 / (1.0 + exp(-x))) : x;
                        probs_ref[i] = p;
                        sel_ref[i]   = p + (double) bias[i];
                        used_ref[i]  = false;
                    }
                    double w_ref[HTP_ROUTER_MAX_K];
                    double sum_w = 0.0;
                    for (uint32_t t = 0; t < k; ++t) {
                        int32_t best_i = -1;
                        double  best_v = -INFINITY;
                        for (uint32_t i = 0; i < E; ++i) {
                            if (used_ref[i]) continue;
                            if (best_i < 0 || sel_ref[i] > best_v) {
                                best_v = sel_ref[i];
                                best_i = (int32_t) i;
                            }
                        }
                        used_ref[best_i] = true;
                        if (f_idx[(size_t) r * E + t] != best_i) idx_diff++;
                        w_ref[t] = probs_ref[best_i];
                        sum_w += w_ref[t];
                    }
                    for (uint32_t t = k; t < E; ++t) {
                        if (f_idx[(size_t) r * E + t] != (int32_t) 0x7f7f7f7f) pad_diff++;
                    }
                    if (sum_w < (double) cmin_std) sum_w = (double) cmin_std;
                    for (uint32_t t = 0; t < k; ++t) {
                        double wr = (w_ref[t] / sum_w) * (double) w_scale;
                        float  wf = f_w[(size_t) r * k + t];
                        if (isnan(wf) || isinf(wf)) nan_cnt++;
                        double err = fabs((double) wf - wr);
                        if (err > max_abs) max_abs = err;
                    }
                }
                if (rc != HTP_STATUS_OK || idx_diff > 0 || pad_diff > 0 || nan_cnt > 0 || max_abs > 1e-4) {
                    printf("FAIL: minicpm5_%s_E%u_M%u rc=%d idx_diff=%d pad_diff=%d nan=%d max_abs=%.3e\n",
                           is_sigmoid ? "sig_bias" : "nosm_bias", (unsigned) E, (unsigned) M,
                           rc, idx_diff, pad_diff, nan_cnt, max_abs);
                    failures++;
                } else {
                    printf("OK   minicpm5_%s_E%-3u_M%-3u k=16 | idx_diff=0 pad_diff=0 nan=0 max_abs=%.2e\n",
                           is_sigmoid ? "sig_bias" : "nosm_bias", (unsigned) E, (unsigned) M, max_abs);
                }
                free(src_in); free(bias); free(f_idx); free(f_w);
            }
        }
    }

    // Parity + timing for top_k_hvx_threshold_desc (QSA long-context TOP_K 3-bit search + bitmask emission)
    {
        struct {
            const char * name;
            uint32_t     n;
            uint32_t     k;
            uint32_t     tie_run; // repeat value every tie_run elems (4 = QSA r=4 block scores, 200 = heavy ties >64)
            int          special; // 1 = inject NaN/-inf/+inf, 2 = all equal
        } cases[] = {
            { "topk_qsa_9472_k2051_r4",     9472, 2051,   4, 0 },
            { "topk_exact_4096_k2048_r1",   4096, 2048,   1, 0 },
            { "topk_tail_1057_k133_r3",     1057,  133,   3, 1 },
            { "topk_heavy_ties_2048_k512",  2048,  512, 200, 0 },
            { "topk_all_equal_2048_k512",   2048,  512,   1, 2 },
        };
        for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
            const uint32_t n = cases[ci].n;
            const uint32_t k = cases[ci].k;
            const uint32_t n_pad = (n + 31u) & ~31u;
            float   * v_hvx = (float *)   aligned_alloc(128, (size_t) n_pad * sizeof(float));
            int32_t * i_hvx = (int32_t *) aligned_alloc(128, (size_t) n_pad * sizeof(int32_t));
            uint32_t * k_ref = (uint32_t *) malloc((size_t) n * sizeof(uint32_t));
            int32_t  * i_ref = (int32_t *)  malloc((size_t) k * sizeof(int32_t));

            uint32_t rng = 0x13579bdfu ^ (uint32_t) (ci * 0x9e3779b9u);
            float cur_val = 0.0f;
            for (uint32_t j = 0; j < n; ++j) {
                if (cases[ci].special == 2) {
                    cur_val = -3.25f;
                } else if (j % cases[ci].tie_run == 0u) {
                    rng = rng * 1664525u + 1013904223u;
                    cur_val = ((int32_t) (rng >> 8) - 8388608) * 1e-4f;
                }
                v_hvx[j] = cur_val;
            }
            if (cases[ci].special == 1) {
                v_hvx[0]     = NAN;
                v_hvx[7]     = -INFINITY;
                v_hvx[31]    = INFINITY;
                v_hvx[n - 1] = -INFINITY;
                v_hvx[n - 2] = NAN;
            }
            for (uint32_t j = 0; j < n; ++j) {
                uint32_t u;
                memcpy(&u, &v_hvx[j], 4);
                if ((u & 0x7fffffffu) > 0x7f800000u) u = 0xff800000u;
                uint32_t mask = (uint32_t) ((int32_t) u >> 31) | 0x80000000u;
                k_ref[j] = u ^ mask;
            }
            // Scalar exact reference matching threshold semantics (> thr in index order, then == thr in index order)
            uint32_t lo = 0u, hi = 0xffffffffu;
            uint32_t ref_thr = 0u;
            for (int bit = 31; bit >= 0; --bit) {
                uint32_t cand = ref_thr | (1u << bit);
                uint32_t cnt = 0;
                for (uint32_t j = 0; j < n; ++j) if (k_ref[j] >= cand) cnt++;
                if (cnt >= k) ref_thr = cand;
            }
            (void) lo; (void) hi;
            uint32_t out = 0;
            uint32_t cnt_ge = 0;
            for (uint32_t j = 0; j < n; ++j) if (k_ref[j] >= ref_thr) cnt_ge++;
            if (cnt_ge == k) {
                for (uint32_t j = 0; j < n; ++j) if (k_ref[j] >= ref_thr) i_ref[out++] = (int32_t) j;
            } else {
                for (uint32_t j = 0; j < n; ++j) if (k_ref[j] > ref_thr) i_ref[out++] = (int32_t) j;
                for (uint32_t j = 0; j < n && out < k; ++j) if (k_ref[j] == ref_thr) i_ref[out++] = (int32_t) j;
            }

            uint64_t t0 = read_pcycles();
            top_k_hvx_threshold_desc(v_hvx, i_hvx, n, k);
            uint64_t cyc = read_pcycles() - t0;

            int bad = 0;
            // O(n) exact set + tie-break verification (GGML_OP_TOP_K produces an unordered set of k indices).
            uint8_t * seen_ref = (uint8_t *) calloc((size_t) n, 1);
            uint8_t * seen_hvx = (uint8_t *) calloc((size_t) n, 1);
            for (uint32_t j = 0; j < k; ++j) {
                seen_ref[i_ref[j]] = 1;
            }
            for (uint32_t j = 0; j < k; ++j) {
                const int32_t idx = i_hvx[j];
                if (idx < 0 || (uint32_t) idx >= n || seen_hvx[idx] || !seen_ref[idx]) {
                    if (bad < 5) {
                        printf("  MISMATCH %s[%u]: got=%d (oob/dup/not-in-ref)\n", cases[ci].name, (unsigned) j, (int) idx);
                    }
                    bad++;
                } else {
                    seen_hvx[idx] = 1;
                }
            }
            free(seen_ref);
            free(seen_hvx);
            if (bad != 0) {
                printf("FAIL: %s bad=%d\n", cases[ci].name, bad);
                failures++;
            } else {
                printf("PASS: %s (bit-exact %u/%u, pcycles=%llu)\n",
                       cases[ci].name, (unsigned) k, (unsigned) n, (unsigned long long) cyc);
            }
            free(v_hvx); free(i_hvx); free(k_ref); free(i_ref);
        }
    }

    // Timing benchmarks (--timing pcycles)
    bench_router(&ctx, 256,  1,  8, 3);
    bench_router(&ctx, 256,  6,  8, 2);
    bench_router(&ctx, 256, 64,  8, 1);

    bench_lookahead(&ctx, 256,  1, 16, 3);
    bench_lookahead(&ctx, 256,  6, 16, 2);
    bench_lookahead(&ctx, 256, 64, 16, 1);

    free(g_vtcm);
    if (failures == 0) {
        printf("PASS: test-moe-router-sim\n");
        return 0;
    }
    printf("FAIL: test-moe-router-sim (%d failures)\n", failures);
    return 1;
}
