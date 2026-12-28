// VTCM planning and execution for W8A8 dense and routed prefill.
#pragma once

#include "hmx-w8a8-pack.h"

struct w8_job {
    const struct w8_cache *         cache;
    const struct htp_tensor *       act, *dst, *up;
    const struct mmid_row_mapping * map;
    uint8_t *                       a, *w, *raw, *bias, *out;
    float *                         da, *dw, *scratch;
    int                             k, type, group, ng, mr, rows, nc, cols;
    size_t                          slot_bytes, result_bytes;
    bool                            fwht;
};

static void w8_transform_quad(float * tmp, int k, int valid) {
    const HVX_Vector signs = Q6_V_vand_VV(hvx_vmem(hmx_w8a8_fwht32_rs_f32), Q6_V_vsplat_R(0x80000000));
    for (int u = 0; u < valid; u += 2) {
        float *a = tmp + u * k, *b = u + 1 < valid ? a + k : a;
        for (int c = 0; c < k; c += 32) {
            HVX_VectorPair z    = hvx_w8a8_fwht32_pair_f32(Q6_V_vxor_VV(hvx_vmem(a + c), signs),
                                                          Q6_V_vxor_VV(hvx_vmem(b + c), signs));
            hvx_vmem(a + c) = Q6_V_lo_W(z);
            if (b != a) {
                hvx_vmem(b + c) = Q6_V_hi_W(z);
            }
        }
    }
}

static void w8_activation(const htp_thread_t * th, unsigned nth, unsigned ith, void * data) {
    htp_trace_event_start(th->trace, HTP_TRACE_EVT_HVX_A_QUANT, 0);
    struct w8_job *           j   = data;
    const struct htp_tensor * x   = j->act;
    const int                 k   = j->k;
    float *                   tmp = j->scratch + ith * 4 * k;
    for (int r = ith * 4; r < j->rows; r += 4 * nth) {
        const int     valid = MIN(4, j->rows - r);
        const float * p[4];
        for (int u = 0; u < 4; ++u) {
            if (u >= valid) {
                p[u] = p[0];
                continue;
            }
            const int    row = j->mr + r + u;
            const size_t offset =
                j->map ? (j->map[row].i1 % x->ne[1]) * x->nb[1] + j->map[row].i2 * x->nb[2] : row * x->nb[1];
            const HVX_Vector * src = (const HVX_Vector *) (uintptr_t) (x->data + offset);
            if (!(x->flags & HTP_TENSOR_VTCM_PINNED)) {
                hex_l2fetch_block(src, k * (x->type == HTP_TYPE_F16 ? 2 : 4));
            }
            float * buf = tmp + u * k;
            p[u]        = buf;
            if (j->up) {
                const size_t up_off = j->map ?
                                          (j->map[row].i1 % x->ne[1]) * j->up->nb[1] + j->map[row].i2 * j->up->nb[2] :
                                          row * j->up->nb[1];
                hvx_swiglu_f32_row_direct((uint8_t *) buf, (const uint8_t *) src,
                                          (const uint8_t *) (uintptr_t) (j->up->data + up_off), k, k * sizeof(float));
            } else if (x->type == HTP_TYPE_F16) {
                for (int c = 0; c < k; c += 64) {
                    HVX_VectorPair f       = hvx_vec_f16_to_f32(src[c / 64]);
                    hvx_vmem(buf + c)      = Q6_V_lo_W(f);
                    hvx_vmem(buf + c + 32) = Q6_V_hi_W(f);
                }
            } else if (j->fwht) {
                for (int c = 0; c < k; c += 32) {
                    hvx_vmem(buf + c) = src[c / 32];
                }
            } else {
                p[u] = (const float *) src;
            }
        }
        if (j->fwht) {
            w8_transform_quad(tmp, k, valid);
        }
        for (int g = 0; g < j->ng; ++g) {
            const int start = g * j->group;
            w8_quantize_quad(j->a + (r / 64) * 64 * k, j->da + r * j->ng + g * 4, p[0], p[1], p[2], p[3], (r % 64) / 4,
                             start, MIN(k - start, j->group) / 32, valid);
        }
    }
    htp_trace_event_stop(th->trace, HTP_TRACE_EVT_HVX_A_QUANT, 0);
}

// Routed gate and up projections see the same activation for each token.
// Keep scales in VTCM. If the token batch crowds out the paired weights,
// use a temporary row-major A8 buffer in DSP memory for the duration of the op.
struct w8_cache {
    uint8_t * a;
    uint8_t * ddr;
    float *   da;
    size_t    budget;
};

static inline const uint8_t * w8_cache_row(const uint8_t * base, int k, int row) {
    return base + (row / 64) * 64 * k + (row % 4) * 2048 + (row % 64 / 4) * 128;
}

// Before the first weight transfer the expanded slot is free. Double-buffer
// one quad per worker there to avoid two activation reads from DDR. Cache
// creation has the entire lower VTCM arena available for the same purpose.
static inline bool w8_stage_activation(const struct w8_job * j, unsigned nth, size_t available) {
    return !j->map && !j->up && j->act->type == HTP_TYPE_F32 &&
           !(j->act->flags & HTP_TENSOR_VTCM_PINNED) && j->act->nb[1] == j->k * sizeof(float) &&
           available >= (size_t) nth * 32 * j->k;
}

static void w8_activation_dma(const htp_thread_t * th, unsigned nth, unsigned ith, void * data) {
    struct w8_job * j = data;
    dma_queue * dma = th->dma_q;
    if (!dma || !dma_queue_empty(dma) || dma_queue_capacity(dma) < 3) {
        w8_activation(th, nth, ith, data);
        return;
    }
    htp_trace_event_start(th->trace, HTP_TRACE_EVT_HVX_A_QUANT, 0);
    const int k = j->k;
    const dma_addr_t base = j->act->data + j->mr * j->act->nb[1];
    float * scratch = j->cache ? j->scratch : (float *) j->w;
    float * buf[2] = { scratch + ith * 4 * k, scratch + (ith + nth) * 4 * k };
    int slot = 0;
    for (int r = ith * 4; r < j->rows; r += 4 * nth, slot ^= 1) {
        const int valid = MIN(4, j->rows - r);
        const dma_addr_t src = base + r * j->act->nb[1];
        if (r == ith * 4) {
            dma_queue_push(dma, dma_make_data(buf[slot], src), k * 4, j->act->nb[1], k * 4, valid);
        }
        const int next = r + 4 * nth;
        if (next < j->rows) {
            dma_queue_push(dma, dma_make_data(buf[slot ^ 1], base + next * j->act->nb[1]),
                           k * 4, j->act->nb[1], k * 4, MIN(4, j->rows - next));
        }
        dma_queue_pop(dma);
        float * p = buf[slot];
        if (j->fwht) {
            w8_transform_quad(p, k, valid);
        }
        for (int g = 0; g < j->ng; ++g) {
            const int start = g * j->group;
            w8_quantize_quad(j->a + (r / 64) * 64 * k, j->da + r * j->ng + g * 4, p,
                             p + (valid > 1 ? k : 0), p + (valid > 2 ? 2 * k : 0), p + (valid > 3 ? 3 * k : 0),
                             (r % 64) / 4, start, MIN(k - start, j->group) / 32, valid);
        }
    }
    htp_trace_event_stop(th->trace, HTP_TRACE_EVT_HVX_A_QUANT, 0);
}

// Transpose four 32-byte row fragments into one vector per token. The VTCM
// layout can be transposed in place. In DDR, keep each token contiguous.
static void w8_make_cache(const htp_thread_t * th, unsigned nth, unsigned ith, void * data) {
    struct w8_job * j = data;
    if (w8_stage_activation(j, nth, j->cache->budget)) {
        w8_activation_dma(th, nth, ith, j);
    } else {
        w8_activation(th, nth, ith, j);
    }
    for (int r = ith * 4; r < j->rows; r += 4 * nth) {
        uint8_t * p = j->a + (r / 64) * 64 * j->k + (r % 64 / 4) * 128;
        for (int i = 0; i < j->k; i += 128, p += 8192) {
            HVX_VectorPair x   = Q6_W_vdeal_VVR(hvx_vmem(p + 2048), hvx_vmem(p), -32);
            HVX_VectorPair y   = Q6_W_vdeal_VVR(hvx_vmem(p + 6144), hvx_vmem(p + 4096), -32);
            HVX_VectorPair ac  = Q6_W_vdeal_VVR(Q6_V_lo_W(y), Q6_V_lo_W(x), -32);
            HVX_VectorPair bd  = Q6_W_vdeal_VVR(Q6_V_hi_W(y), Q6_V_hi_W(x), -32);
            uint8_t * dst = j->cache->ddr ? j->cache->ddr + (j->mr + r) * j->k + i : p;
            const int stride = j->cache->ddr ? j->k : 2048;
            hvx_vmem(dst)              = Q6_V_lo_W(ac);
            hvx_vmem(dst + stride)     = Q6_V_lo_W(bd);
            hvx_vmem(dst + 2 * stride) = Q6_V_hi_W(ac);
            hvx_vmem(dst + 3 * stride) = Q6_V_hi_W(bd);
        }
        if (j->cache->ddr) {
            // Each worker owns a full quad (including tail padding). The
            // gather DMA bypasses L2, so publish these HVX stores first.
            hex_l2flush(j->cache->ddr + (j->mr + r) * j->k, 4 * j->k);
        }
    }
}

static inline bool w8_prefetch_quad(const struct w8_job * j, int r, dma_queue * dma, uint8_t * dst) {
    for (int u = 0; u < 4; ++u) {
        const int       row = j->map[j->mr + MIN(r + u, j->rows - 1)].i2;
        const uint8_t * src = j->cache->ddr + row * j->k;
        if (!dma_queue_push(dma, dma_make_data(dst + u * j->k, src), j->k, j->k, j->k, 1)) {
            dma_queue_flush(dma);
            return false;
        }
    }
    return true;
}

static void w8_gather(const htp_thread_t * th, unsigned nth, unsigned ith, void * data) {
    htp_trace_event_start(th->trace, HTP_TRACE_EVT_HVX_A_PREP, 0);
    struct w8_job * j = data;
    // Leave the weight transfer on worker 0 alone. Other workers use
    // two 4*K byte quads in their 4*K float FWHT scratch.
    dma_queue * dma   = j->cache->ddr && th->dma_q && dma_queue_empty(th->dma_q) && dma_queue_capacity(th->dma_q) > 8 ?
                            th->dma_q :
                            NULL;
    uint8_t *   first = (uint8_t *) (j->scratch + ith * 4 * j->k);
    uint8_t *   block[2] = { first, first + 4 * j->k };
    int         slot     = 0;
    if (dma && ith * 4 < j->rows && !w8_prefetch_quad(j, ith * 4, dma, block[0])) {
        dma = NULL;
    }
    for (int r = ith * 4; r < j->rows; r += 4 * nth, slot ^= 1) {
        const int next = r + 4 * nth;
        if (dma && next < j->rows && !w8_prefetch_quad(j, next, dma, block[slot ^ 1])) {
            dma = NULL;
        }
        const uint8_t * src[4];
        for (int u = 0; u < 4; ++u) {
            const int row = j->map[j->mr + MIN(r + u, j->rows - 1)].i2;
            if (dma) {
                dma_queue_pop(dma);
                src[u] = block[slot] + u * j->k;
            } else if (j->cache->ddr) {
                src[u] = j->cache->ddr + row * j->k;
                hex_l2fetch_block(src[u], j->k);
            } else {
                src[u] = w8_cache_row(j->cache->a, j->k, row);
            }
            for (int g = 0; g < j->ng; ++g) {
                j->da[r * j->ng + 4 * g + u] = j->cache->da[(row & ~3) * j->ng + 4 * g + row % 4];
            }
        }
        uint8_t * p = j->a + (r / 64) * 64 * j->k + (r % 64 / 4) * 128;
        for (int i = 0; i < j->k; i += 128, p += 8192) {
            const int      off = j->cache->ddr ? i : i * 64;
            HVX_VectorPair ac  = Q6_W_vshuff_VVR(hvx_vmem(src[2] + off), hvx_vmem(src[0] + off), -32);
            HVX_VectorPair bd  = Q6_W_vshuff_VVR(hvx_vmem(src[3] + off), hvx_vmem(src[1] + off), -32);
            HVX_VectorPair x   = Q6_W_vshuff_VVR(Q6_V_lo_W(bd), Q6_V_lo_W(ac), -32);
            HVX_VectorPair y   = Q6_W_vshuff_VVR(Q6_V_hi_W(bd), Q6_V_hi_W(ac), -32);
            hvx_vmem(p)        = Q6_V_lo_W(x);
            hvx_vmem(p + 2048) = Q6_V_hi_W(x);
            hvx_vmem(p + 4096) = Q6_V_lo_W(y);
            hvx_vmem(p + 6144) = Q6_V_hi_W(y);
        }
    }
    htp_trace_event_stop(th->trace, HTP_TRACE_EVT_HVX_A_PREP, 0);
}

static void w8_weight(const htp_thread_t * th, unsigned nth, unsigned ith, void * data) {
    htp_trace_event_start(th->trace, HTP_TRACE_EVT_HVX_W_DEQUANT, 0);
    struct w8_job * j      = data;
    const int       tk     = htp_tensor_get_tile_k(j->type);
    const int       stride = htp_tensor_get_tile_padded_size(j->type);
    for (int i = ith; i < (j->cols / 32) * j->ng; i += nth) {
        const int       ct = i / j->ng, start = (i % j->ng) * j->group;
        const uint8_t * raw    = j->raw + ((ct * j->k + start) / tk) * stride;
        uint8_t *       w      = j->w + (ct / 2) * 64 * j->k + start * 64 + (ct % 2) * 1024;
        // Specialize the hot loops so format branches and variable shifts
        // stay outside the tile loop. FWHT shares the generic implementation.
        const int       tiles  = MIN(j->k - start, j->group) / 32;
        float *         scales = j->dw + i * 32;
        HVX_Vector *    bias   = (HVX_Vector *) (j->bias + i * 512);
        if (j->fwht) {
            w8_pack_group(raw, j->type, tiles, w, scales, bias, true);
        } else {
#define W8_CASE(t)                                            \
    case t:                                                   \
        w8_pack_group(raw, t, tiles, w, scales, bias, false); \
        break
            switch (j->type) {
                W8_CASE(HTP_TYPE_IQ3_NL_G16);
                W8_CASE(HTP_TYPE_IQ2_NL_G16);
                W8_CASE(HTP_TYPE_IQ5_NL_G16);
                W8_CASE(HTP_TYPE_IQ4_NL);
                W8_CASE(HTP_TYPE_Q4_0);
                W8_CASE(HTP_TYPE_Q8_0);
            }
#undef W8_CASE
        }
    }
    htp_trace_event_stop(th->trace, HTP_TRACE_EVT_HVX_W_DEQUANT, 0);
}

static void w8_dot(const htp_thread_t * th, void * data) {
    struct w8_job * j = data;
    core_dot_chunk_w8a8_sm(j->group / 32, j->out, j->a, j->w, j->bias, (j->rows + 63) / 64, j->cols / 32, j->k / 32,
                           j->ng);
}

static inline HVX_Vector w8_scale_row(HVX_Vector v, HVX_Vector da, HVX_Vector dw) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v), da), dw));
}

static void w8_store(const htp_thread_t * th, unsigned nth, unsigned ith, void * data) {
    htp_trace_event_start(th->trace, HTP_TRACE_EVT_HVX_O_PROC, 0);
    const struct w8_job * j  = data;
    const int             mt = (j->rows + 63) / 64, nt = j->cols / 32;
    dma_queue * dma = __HVX_ARCH__ >= 81 && j->map && j->ng == 1 && j->cols >= 512 && j->cols * 2 <= j->k &&
                       !(j->dst->flags & HTP_TENSOR_VTCM_PINNED) && th->dma_q && dma_queue_empty(th->dma_q) &&
                       dma_queue_capacity(th->dma_q) > 4 ? th->dma_q : NULL;
    unsigned slot = 0;
    // Four rows per vector of high/low bytes. Convert each group before accumulating.
    for (int r = ith * 4; r < j->rows; r += 4 * nth) {
        float *   dst[4];
        const int valid = MIN(4, j->rows - r);
        for (int u = 0; u < valid; u++) {
            const int    row = j->mr + r + u;
            const size_t off =
                j->map ? j->map[row].i1 * j->dst->nb[1] + j->map[row].i2 * j->dst->nb[2] : row * j->dst->nb[1];
            dst[u] = (float *) (uintptr_t) (j->dst->data + off) + j->nc;
        }
        if (j->ng == 1 && valid == 4) {
            float * block = j->scratch + ith * 4 * j->k + slot * 4 * j->cols;
            float * d0 = dma ? block : dst[0];
            float * d1 = dma ? block + j->cols : dst[1];
            float * d2 = dma ? block + 2 * j->cols : dst[2];
            float * d3 = dma ? block + 3 * j->cols : dst[3];
            // Hoist scalar VTCM reads and avoid loop-carried vector spills.
            const HVX_Vector da0 = hvx_vec_splat_f32(j->da[r]);
            const HVX_Vector da1 = hvx_vec_splat_f32(j->da[r + 1]);
            const HVX_Vector da2 = hvx_vec_splat_f32(j->da[r + 2]);
            const HVX_Vector da3 = hvx_vec_splat_f32(j->da[r + 3]);
            const uint8_t *  t   = j->out + (r / 64) * nt * 4096 + (r % 64) / 4 * 128;
            for (int c = 0; c < nt; c++, t += 4096) {
                HVX_VectorPair h =
                    Q6_W_vshuff_VVR(Q6_V_vxor_VV(hvx_vmem(t), Q6_Vb_vsplat_R(128)), hvx_vmem(t + 2048), -1);
                HVX_VectorPair x = Q6_Ww_vunpack_Vh(Q6_V_lo_W(h)), y = Q6_Ww_vunpack_Vh(Q6_V_hi_W(h));
                HVX_Vector     dw         = hvx_vec_f32_to_qf32(hvx_vmem(j->dw + c * 32));
                hvx_vmem(d0 + 32 * c) = w8_scale_row(Q6_V_lo_W(x), da0, dw);
                hvx_vmem(d1 + 32 * c) = w8_scale_row(Q6_V_hi_W(x), da1, dw);
                hvx_vmem(d2 + 32 * c) = w8_scale_row(Q6_V_lo_W(y), da2, dw);
                hvx_vmem(d3 + 32 * c) = w8_scale_row(Q6_V_hi_W(y), da3, dw);
            }
            if (dma) {
                dma_queue_flush(dma);
                for (int u = 0; u < 4; ++u) {
                    const size_t bytes = j->cols * sizeof(float);
                    dma_queue_push(dma, dma_make_data(dst[u], block + u * j->cols), bytes, bytes, bytes, 1);
                }
                slot ^= 1;
            }
            continue;
        }
        for (int c = 0; c < nt; c++) {
            // Keep loop-carried values in IEEE format. With implicit qf32
            // temporaries clang can convert the first vector element twice at -O3.
            HVX_Vector acc[4] = { 0 };
            for (int g = 0; g < j->ng; g++) {
                const uint8_t * t = j->out + ((g * mt + r / 64) * nt + c) * 4096 + (r % 64) / 4 * 128;
                HVX_VectorPair  h =
                    Q6_W_vshuff_VVR(Q6_V_vxor_VV(hvx_vmem(t), Q6_Vb_vsplat_R(128)), hvx_vmem(t + 2048), -1);
                HVX_VectorPair x = Q6_Ww_vunpack_Vh(Q6_V_lo_W(h)), y = Q6_Ww_vunpack_Vh(Q6_V_hi_W(h));
                HVX_Vector     v[] = { Q6_V_lo_W(x), Q6_V_hi_W(x), Q6_V_lo_W(y), Q6_V_hi_W(y) };
                HVX_Vector     dw  = hvx_vmem(j->dw + (c * j->ng + g) * 32);
#pragma unroll
                for (int u = 0; u < 4; u++) {
                    HVX_Vector da  = hvx_vec_splat_f32(j->da[r * j->ng + g * 4 + u]);
                    HVX_Vector val = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v[u]), da);
                    val            = Q6_Vqf32_vmpy_Vqf32Vqf32(val, hvx_vec_f32_to_qf32(dw));
                    acc[u]         = hvx_vec_add_f32_f32(acc[u], Q6_Vsf_equals_Vqf32(val));
                }
            }
            for (int u = 0; u < valid; ++u) {
                hvx_vmem(dst[u] + 32 * c) = acc[u];
            }
        }
    }
    if (dma) {
        dma_queue_flush(dma);
    }
    htp_trace_event_stop(th->trace, HTP_TRACE_EVT_HVX_O_PROC, 0);
}

enum w8_plan_mode { W8_SINGLE, W8_EXPERT_PAIR, W8_SWIGLU };

// Compute offsets before touching VTCM. A rejected shape leaves the FP16 pipeline intact.
static bool w8_plan(struct htp_context *                ctx,
                    const struct w8_cache *             cache,
                    const struct htp_mm_kernel_params * kp,
                    const struct htp_tensor *           w,
                    const struct htp_tensor *           x,
                    const struct htp_tensor *           dst,
                    const struct htp_tensor *           up,
                    int                                 rows,
                    enum w8_plan_mode                   mode,
                    struct w8_job *                     j,
                    int *                               mc,
                    int *                               nc) {
    const bool pair = mode == W8_EXPERT_PAIR;
    const bool glu = mode == W8_SWIGLU;
    // These fields occupy former wire padding. Reject unknown encodings.
    if (kp->w8a8_group_tiles != 8 && kp->w8a8_group_tiles != 16 && kp->w8a8_group_tiles != 32 &&
        kp->w8a8_group_tiles != 64 && kp->w8a8_group_tiles != 128) {
        return false;
    }
    if (kp->w8a8_fwht > 1 || rows < 64 || !ctx->hmx_queue || !kp->n_hvx || !w || !dst || x->data > UINTPTR_MAX ||
        dst->data > UINTPTR_MAX || !htp_tensor_is_tiled(w) || !x->ne[1] || w->ne[0] != x->ne[0] ||
        !htp_mm_supports_int_hmx(w->type, w->ne[0], w->ne[1]) || dst->ne[0] != w->ne[1] ||
        dst->type != HTP_TYPE_F32 || (x->type != HTP_TYPE_F32 && x->type != HTP_TYPE_F16) ||
        (x->data | x->nb[1] | x->nb[2] | dst->data | dst->nb[1] | dst->nb[2]) % 128 ||
        !hex_is_aligned(ctx->vtcm_base, 2048)) {
        return false;
    }
    if (up && (x->type != HTP_TYPE_F32 || up->type != HTP_TYPE_F32 || up->data > UINTPTR_MAX || up->ne[0] != x->ne[0] ||
               up->ne[1] != x->ne[1] || up->ne[2] != x->ne[2] || (up->data | up->nb[1] | up->nb[2]) % 128)) {
        return false;
    }
    const int k = w->ne[0], tk = htp_tensor_get_tile_k(w->type);
    if (w->nb[1] != k / tk * htp_tensor_get_tile_size(w->type) / 32) {
        return false;
    }
    const int group = kp->w8a8_group_tiles * 32, ng = (k + group - 1) / group;
    const int raw_stride = k / tk * htp_tensor_get_tile_padded_size(w->type);
    *mc                  = MIN(1024, hex_align_up(rows, 64));
    *nc                  = MIN(k <= 1024 ? 1024 : 512, w->ne[1]);
    for (;;) {
        const int m = *mc, n = *nc;
        size_t    used = 0;
// Use offsets until we know the entire allocation fits.
#define W8_REGION(name, bytes) \
    const size_t name = used;  \
    used += hex_align_up((bytes), 2048)
        W8_REGION(a, m * k);
        W8_REGION(da, m * ng * 4);
        W8_REGION(wt, n * k);
        W8_REGION(bias, n * ng * 16);
        W8_REGION(out, m * n * ng * 2);
        W8_REGION(dw, n * ng * 4);
        const size_t result_bytes = used - out;
        if (glu) {
            used += result_bytes;
        }
        const size_t slot_bytes = used - wt;
        if (pair || glu || n < w->ne[1]) {
            used += slot_bytes;
        }
        W8_REGION(raw, n / 32 * raw_stride * ((pair || glu) ? 2 : 1));
        W8_REGION(scratch, kp->n_hvx * 16 * k);
#undef W8_REGION
        if (used <= (cache ? cache->budget : ctx->vtcm_size)) {
            uint8_t * b = ctx->vtcm_base;
            *j          = (struct w8_job) { .cache      = cache,
                                            .act        = x,
                                            .up         = up,
                                            .dst        = dst,
                                            .a          = b + a,
                                            .w          = b + wt,
                                            .out        = b + out,
                                            .bias       = b + bias,
                                            .da         = (float *) (b + da),
                                            .dw         = (float *) (b + dw),
                                            .raw        = b + raw,
                                            .scratch    = (float *) (b + scratch),
                                            .slot_bytes = slot_bytes,
                                            .result_bytes = result_bytes,
                                            .k          = k,
                                            .group      = group,
                                            .ng         = ng,
                                            .type       = w->type,
                                            .fwht       = kp->w8a8_fwht };
            return true;
        }
        if ((pair || n == 64) && m == 64) {
            return false;
        }
        if (!pair && (n >= m || (glu && n > 64))) {
            *nc -= 64;
        } else {
            *mc -= 64;
        }
    }
}

static inline struct w8_job w8_second_slot(const struct w8_job * j) {
    struct w8_job other = *j;
    other.w += j->slot_bytes;
    other.out += j->slot_bytes;
    other.bias += j->slot_bytes;
    other.dw += j->slot_bytes / sizeof(float);
    return other;
}

static bool w8_run(struct htp_context *            ctx,
                   struct w8_job *                 j,
                   int                             mc,
                   int                             nc,
                   int                             start,
                   int                             rows,
                   const struct mmid_row_mapping * map,
                   dma_addr_t                      weight,
                   int                             threads,
                   bool                            reuse_act) {
    const int   tk   = htp_tensor_get_tile_k(j->type);
    const int   size = htp_tensor_get_tile_size(j->type), stride = htp_tensor_get_tile_padded_size(j->type);
    const int   n   = j->dst->ne[0];
    dma_queue * dma = ctx->dma[0];
    if (!weight || !dma_queue_empty(dma)) {
        return false;
    }
    j->map = map;
    for (int r = 0; r < rows; r += mc) {
        j->mr                 = start + r;
        j->rows               = MIN(mc, rows - r);
        // A single N chunk stays resident across M chunks.
        const bool resident_w = r > 0 && nc == n;
        const bool stage = !reuse_act && !resident_w && !j->cache && w8_stage_activation(j, threads, j->slot_bytes);
        if (stage) {
            work_queue_run(ctx->hvx_queue, w8_activation_dma, j, threads);
        }
        if (!resident_w &&
            !dma_queue_push(dma, dma_make_data(j->raw, weight), stride, size, size, (nc / 32) * (j->k / tk))) {
            return false;
        }
        if (!reuse_act && !stage) {
            work_queue_run(ctx->hvx_queue, j->cache ? w8_gather : w8_activation, j, threads);
        }
        // The single compressed buffer can be refilled immediately after
        // unpack. Alternate expanded slots so unpack and scatter can overlap
        // the preceding and following HMX jobs respectively.
        struct w8_job slots[2] = { *j, *j };
        if (nc < n) {
            slots[1] = w8_second_slot(j);
        }
        struct w8_job * pending = NULL;
        unsigned        slot    = 0;
        for (int c = 0; c < n; c += nc, slot ^= 1) {
            struct w8_job * cur = &slots[slot];
            cur->nc             = c;
            cur->cols           = MIN(nc, n - c);
            if (!resident_w) {
                dma_queue_pop(dma);
                work_queue_run(ctx->hvx_queue, w8_weight, cur, threads);
            }
            if (pending) {
                hmx_queue_pop(ctx->hmx_queue);
            }
            if (!hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(w8_dot, cur))) {
                return false;
            }
            int next = c + nc;
            if (next < n &&
                !dma_queue_push(dma, dma_make_data(j->raw, weight + (size_t) (next / 32) * (j->k / tk) * size), stride,
                                size, size, (MIN(nc, n - next) / 32) * (j->k / tk))) {
                hmx_queue_pop(ctx->hmx_queue);
                return false;
            }
            if (pending) {
                work_queue_run(ctx->hvx_queue, w8_store, pending, threads);
            }
            pending = cur;
        }
        hmx_queue_pop(ctx->hmx_queue);
        work_queue_run(ctx->hvx_queue, w8_store, pending, threads);
    }
    ++ctx->octx.int_hmx_count;
    return true;
}

// All projections share K and the same leading activation and scale regions.
// Validate every projection before submitting any work to avoid partial fallback.
static bool w8_projection_set(const struct htp_ops_context *      octx,
                              const struct htp_mm_context *       mm,
                              const struct htp_mm_kernel_params * kp,
                              const struct htp_tensor *           x,
                              unsigned                            count,
                              int                                 start,
                              int                                 rows,
                              int                                 expert,
                              bool                                dry_run,
                              const struct w8_cache *             cache) {
    bool resident = false;
    for (unsigned p = 0; p < count; ++p) {
        const struct htp_tensor * w = htp_mm_nx_weight_tensor(octx, mm, p);
        struct w8_job             j;
        int                       mc, nc;
        const struct htp_tensor * dst       = octx->dsts[mm && mm->w8_swiglu ? 0 : p];
        const int                 plan_rows = mm ? MAX(64, rows) : rows;
        if (!w8_plan(octx->ctx, cache, kp, w, x, dst, mm ? mm->act_up : NULL, plan_rows, W8_SINGLE, &j, &mc, &nc)) {
            return false;
        }
        if (dry_run) {
            continue;
        }
        const struct mmid_row_mapping * map  = mm ? mm->matrix_rows + expert * mm->mapping_stride : NULL;
        dma_addr_t                      addr = mm ? htp_mm_expert_base(mm, p, w, expert, w->nb[2]) : w->data;
        if (!w8_run(octx->ctx, &j, mc, nc, start, rows, map, addr, kp->n_hvx, resident && rows <= mc)) {
            return false;
        }
        resident = rows <= mc;
    }
    return true;
}

static bool w8_plan_pair(const struct htp_ops_context * octx, const struct htp_mm_context * mm,
                         const struct htp_mm_kernel_params * kp, const struct w8_cache * cache,
                         struct w8_job * job, int * mc) {
    const struct htp_tensor * gate = htp_mm_nx_weight_tensor(octx, mm, 0);
    const struct htp_tensor * up   = htp_mm_nx_weight_tensor(octx, mm, 1);
    int nc;
    // Both tensors have already passed the per-projection preflight.
    if (mm->act_up || gate->type != up->type || gate->ne[1] != up->ne[1] ||
        !w8_plan(octx->ctx, cache, kp, gate, mm->act, octx->dsts[0], NULL, MAX(64, mm->mapping_stride), W8_EXPERT_PAIR,
                 job, mc, &nc) ||
        nc != gate->ne[1]) {
        return false;
    }
    job->cols = nc;
    return true;
}

// Separate projections can pack rows per expert if cache planning fails.
// The fused path reserves scratch in the graph and requires full input staging.
static bool w8_cache_experts(const struct htp_ops_context *      octx,
                             const struct htp_mm_context *       mm,
                             const struct htp_mm_kernel_params * kp,
                             const struct htp_tensor *           x,
                             unsigned                            count,
                             struct w8_cache *                   cache) {
    struct htp_context * ctx = octx->ctx;
    const int            k = x->ne[0], tokens = x->ne[2];
    if (x->ne[1] != 1 || mm->act_up || k % 128 || tokens <= 0 || tokens > 4096) {
        return false;
    }
    unsigned routed_rows = 0;
    for (unsigned e = 0; e < mm->n_as; ++e) {
        routed_rows += mm->matrix_row_counts[e];
    }
    // One contiguous DMA pass can be cheaper than even a single full
    // scattered pass. Do not pack a whole batch for a few routed rows.
    if (!mm->w8_swiglu && routed_rows < (unsigned) tokens) {
        return false;
    }
    const int    group = kp->w8a8_group_tiles * 32, ng = (k + group - 1) / group;
    const size_t m     = hex_align_up(tokens, 64);
    const size_t scales = hex_align_up(m * ng * sizeof(float), 2048);
    const size_t arena  = ctx->vtcm_size & ~(size_t) 2047;
    const bool   large  = mm->w8_swiglu || (count == 2 && k == 2048 && tokens > 2048 && routed_rows >= 2u * tokens);
    int chunk = tokens;
    cache->budget = arena > scales + m * k ? arena - scales - m * k : 0;
    bool resident = cache->budget && w8_projection_set(octx, mm, kp, x, count, 0, mm->mapping_stride, 0, true, cache);
    if (resident && large) {
        struct w8_job pair;
        int mc;
        resident = w8_plan_pair(octx, mm, kp, cache, &pair, &mc);
    }
    if (resident) {
        cache->a = (uint8_t *) ctx->vtcm_base + cache->budget;
    } else {
        // Bound temporary storage to 8 MiB. Stage 1024 rows above the
        // double-buffered DMA scratch, below the full batch of scales.
        chunk = 1024;
        const size_t scratch = hex_align_up((size_t) kp->n_hvx * 32 * k, 2048);
        if (!large || arena < scales + scratch + (size_t) chunk * k) {
            return false;
        }
        cache->budget = arena - scales;
        if (!w8_projection_set(octx, mm, kp, x, count, 0, mm->mapping_stride, 0, true, cache)) {
            return false;
        }
        if (mm->w8_swiglu) {
            const struct htp_tensor * scratch = octx->dsts[1];
            if (!scratch || !scratch->data || scratch->size < m * k || (scratch->data & 127) ||
                htp_tensor_is_extended(scratch) || (scratch->flags & HTP_TENSOR_VTCM_PINNED)) {
                return false;
            }
            cache->ddr = (uint8_t *) (uintptr_t) scratch->data;
        } else {
            cache->ddr = memalign(128, m * k);
            if (!cache->ddr) {
                return false;
            }
        }
        cache->a = (uint8_t *) ctx->vtcm_base + scratch;
        ctx->octx.int_hmx_flags |= HTP_PROF_INT_HMX_DDR;
    }
    cache->da = (float *) ((uint8_t *) ctx->vtcm_base + arena - scales);
    struct htp_tensor flat = *x;
    flat.nb[1]             = x->nb[2];
    struct w8_job j        = { .cache   = cache,
                               .act     = &flat,
                               .a       = cache->a,
                               .scratch = (float *) ctx->vtcm_base,
                               .k       = k,
                               .group   = group,
                               .ng      = ng,
                               .fwht    = kp->w8a8_fwht };
    for (int start = 0; start < tokens; start += chunk) {
        j.mr   = start;
        j.rows = MIN(tokens - start, chunk);
        j.da   = cache->da + start * ng;
        work_queue_run(ctx->hvx_queue, w8_make_cache, &j, kp->n_hvx);
    }
    ctx->octx.int_hmx_flags |= HTP_PROF_INT_HMX_CACHE;
    return true;
}

// Gate and up share the gathered A8 rows. Stream whole projections whenever
// both fit, with a compressed and expanded buffer per projection. The
// unpaired path handles larger experts with the same W8A8 group size.
static inline unsigned w8_next_expert(const struct htp_mm_context * mm, unsigned e, unsigned limit) {
    for (; e < mm->n_as; ++e) {
        const unsigned rows = mm->matrix_row_counts[e];
        if (rows && rows <= limit) {
            break;
        }
    }
    return e;
}

static inline bool w8_expert_dma(dma_queue * dma, const struct htp_mm_context * mm, const struct htp_tensor * w,
                                 struct w8_job * j, unsigned e, unsigned p) {
    const dma_addr_t addr   = htp_mm_expert_base(mm, p, w, e, w->nb[2]);
    const int        size   = htp_tensor_get_tile_size(w->type);
    const int        stride = htp_tensor_get_tile_padded_size(w->type);
    const int        tiles  = (w->ne[1] / 32) * (w->ne[0] / htp_tensor_get_tile_k(w->type));
    return addr && dma_queue_push(dma, dma_make_data(j->raw, addr), stride, size, size, tiles);
}

static void w8_scatter_swiglu(const htp_thread_t * th, unsigned nth, unsigned ith, void * data);

// Return the largest row count handled by the paired pipeline, zero for
// an unsupported layout, or a negative value on a submission failure.
static int w8_expert_pairs(const struct htp_ops_context * octx, const struct htp_mm_context * mm,
                           const struct htp_mm_kernel_params * kp, const struct w8_cache * cache) {
    struct htp_context * ctx = octx->ctx;
    dma_queue * dma = ctx->dma[0];
    const struct htp_tensor * gate = htp_mm_nx_weight_tensor(octx, mm, 0);
    const struct htp_tensor * up   = htp_mm_nx_weight_tensor(octx, mm, 1);
    int mc;
    struct w8_job g;
    if (!dma_queue_empty(dma) || !w8_plan_pair(octx, mm, kp, cache, &g, &mc)) {
        return 0;
    }
    const unsigned limit = mm->w8_swiglu ? mm->mapping_stride : (unsigned) mc;
    unsigned       e     = w8_next_expert(mm, 0, limit);
    if (e == mm->n_as) {
        return 0;
    }
    struct w8_job u = w8_second_slot(&g);
    u.dst           = mm->w8_swiglu ? g.dst : octx->dsts[1];
    u.raw += (g.cols / 32) * (g.k / htp_tensor_get_tile_k(g.type)) * htp_tensor_get_tile_padded_size(g.type);
    if (!w8_expert_dma(dma, mm, gate, &g, e, 0)) {
        return -1;
    }
    for (; e < mm->n_as;) {
        const unsigned next = w8_next_expert(mm, e + 1, limit);
        const int      rows = mm->matrix_row_counts[e];
        g.map = u.map = mm->matrix_rows + e * mm->mapping_stride;
        g.mr = u.mr = 0;
        g.rows = u.rows = MIN(rows, mc);
        work_queue_run(ctx->hvx_queue, cache ? w8_gather : w8_activation, &g, kp->n_hvx);
        dma_queue_pop(dma);
        if (!w8_expert_dma(dma, mm, up, &u, e, 1)) {
            return -1;
        }
        work_queue_run(ctx->hvx_queue, w8_weight, &g, kp->n_hvx);
        if (!hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(w8_dot, &g))) {
            dma_queue_pop(dma);
            return -1;
        }
        dma_queue_pop(dma);
        if (next < mm->n_as && !w8_expert_dma(dma, mm, gate, &g, next, 0)) {
            hmx_queue_pop(ctx->hmx_queue);
            return -1;
        }
        work_queue_run(ctx->hvx_queue, w8_weight, &u, kp->n_hvx);
        // Fused experts keep the two expanded weights resident for all
        // row chunks. The next gate transfer only touches the raw buffer.
        for (int mr = 0; mr < rows; mr += mc) {
            if (mr) {
                g.mr = u.mr = mr;
                g.rows = u.rows = MIN(mc, rows - mr);
                work_queue_run(ctx->hvx_queue, cache ? w8_gather : w8_activation, &g, kp->n_hvx);
                if (!hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(w8_dot, &g))) {
                    if (next < mm->n_as) {
                        dma_queue_pop(dma);
                    }
                    return -1;
                }
            }
            hmx_queue_pop(ctx->hmx_queue);
            if (!hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(w8_dot, &u))) {
                if (next < mm->n_as) {
                    dma_queue_pop(dma);
                }
                return -1;
            }
            if (mm->w8_swiglu) {
                hmx_queue_pop(ctx->hmx_queue);
                struct w8_job pair[] = { g, u };
                work_queue_run(ctx->hvx_queue, w8_scatter_swiglu, pair, kp->n_hvx);
                ctx->octx.int_hmx_flags |= HTP_PROF_INT_HMX_GLU;
            } else {
                work_queue_run(ctx->hvx_queue, w8_store, &g, kp->n_hvx);
                hmx_queue_pop(ctx->hmx_queue);
                work_queue_run(ctx->hvx_queue, w8_store, &u, kp->n_hvx);
            }
        }
        ctx->octx.int_hmx_count += 2;
        ctx->octx.int_hmx_flags |= HTP_PROF_INT_HMX_PAIR;
        e = next;
    }
    return limit;
}

static bool w8_run_experts(const struct htp_ops_context *      octx,
                           const struct htp_mm_context *       mm,
                           const struct htp_mm_kernel_params * kp,
                           unsigned                            count,
                           const struct w8_cache *             cache) {
    const int paired = count == 2 ? w8_expert_pairs(octx, mm, kp, cache) : 0;
    if (mm->w8_swiglu) {
        // A fused output may already cover the original activation.
        // Never retry it through the uncached or two-output path.
        return paired > 0;
    }
    if (paired < 0) {
        return false;
    }
    for (unsigned e = 0; e < mm->n_as; ++e) {
        const int rows = mm->matrix_row_counts[e];
        if (rows > paired && !w8_projection_set(octx, mm, kp, mm->act, count, 0, rows, e, false, cache)) {
            return false;
        }
    }
    return true;
}

// Evaluation of the common one-group epilogue. Move scalar VTCM reads
// outside the column loop, and unpack only the needed pair of rows.
static inline HVX_VectorPair w8_glu_unpack(const uint8_t * t, int odd_pair) {
    HVX_VectorPair h = Q6_W_vshuff_VVR(Q6_V_vxor_VV(hvx_vmem(t), Q6_Vb_vsplat_R(128)), hvx_vmem(t + 2048), -1);
    return Q6_Ww_vunpack_Vh(odd_pair ? Q6_V_hi_W(h) : Q6_V_lo_W(h));
}

static inline __attribute__((always_inline)) void w8_swiglu_span(const struct w8_job * j,
                                                                 int                   r,
                                                                 float *               dst,
                                                                 bool                  routed) {
    const int nt = j->cols / 32;
    const int off = (r / 64) * nt * 4096 + (r % 64) / 4 * 128;
    const uint8_t *restrict gt = j[0].out + off;
    const uint8_t *restrict ut = j[1].out + off;
    const float *restrict dg = j[0].dw;
    const float *restrict du = j[1].dw;
    const HVX_Vector da0 = hvx_vec_splat_f32(j->da[r]);
    const HVX_Vector da1 = hvx_vec_splat_f32(j->da[r + 1]);
    const int stride = j->dst->nb[1] / sizeof(float);
#pragma clang loop unroll(disable)
    for (int c = 0; c < nt; ++c) {
        HVX_VectorPair g = w8_glu_unpack(gt + c * 4096, r & 2);
        HVX_VectorPair u = w8_glu_unpack(ut + c * 4096, r & 2);
        HVX_Vector dgw = hvx_vec_f32_to_qf32(hvx_vmem(dg + c * 32));
        HVX_Vector duw = hvx_vec_f32_to_qf32(hvx_vmem(du + c * 32));
        HVX_Vector g0 = w8_scale_row(Q6_V_lo_W(g), da0, dgw);
        HVX_Vector g1 = w8_scale_row(Q6_V_hi_W(g), da1, dgw);
        HVX_Vector u0 = w8_scale_row(Q6_V_lo_W(u), da0, duw);
        HVX_Vector u1 = w8_scale_row(Q6_V_hi_W(u), da1, duw);
        HVX_Vector o0, o1;
        hvx_vec_swiglu_f32_x2_impl(g0, u0, g1, u1, &o0, &o1, routed);
        hvx_vmem(dst + c * 32) = o0;
        hvx_vmem(dst + stride + c * 32) = o1;
    }
}

// Keep the F32 rounding boundary identical to the two independent
// projections, including the last partial pair of a routed tile.
static __attribute__((noinline)) void w8_dense_span(const struct w8_job * j, int r, float * dst) {
    w8_swiglu_span(j, r, dst, false);
}

static __attribute__((noinline)) void w8_routed_span(const struct w8_job * j, int r, float * dst) {
    w8_swiglu_span(j, r, dst, true);
}

// The routed epilogue consumes two F32 rows at a time. VTCM scratch holds
// two ping-pong slots, each containing two 512-column rows.
static void w8_scatter_swiglu(const htp_thread_t * th, unsigned nth, unsigned ith, void * data) {
    htp_trace_event_start(th->trace, HTP_TRACE_EVT_HVX_O_PROC, 0);
    const struct w8_job * j    = data;
    dma_queue *           dma  = th->dma_q && dma_queue_empty(th->dma_q) && dma_queue_capacity(th->dma_q) > 2 &&
                              !(j->dst->flags & HTP_TENSOR_VTCM_PINNED) ?
                                     th->dma_q :
                                     NULL;
    int                   slot = 0;
    for (int r = 2 * ith; r < j->rows; r += 2 * nth, slot ^= 1) {
        float * tmp = j->scratch + ith * 4 * j->k + slot * 2 * j->cols;
        w8_routed_span(j, r, tmp);
        if (dma) {
            dma_queue_flush(dma);
        }
        for (int i = 0; i < 2 && r + i < j->rows; ++i) {
            const struct mmid_row_mapping row = j->map[j->mr + r + i];
            float *       dst = (float *) (uintptr_t) (j->dst->data + row.i1 * j->dst->nb[1] + row.i2 * j->dst->nb[2]);
            const float * src = tmp + i * j->cols;
            const int     bytes = j->cols * sizeof(float);
            if (!dma || !dma_queue_push(dma, dma_make_data(dst, src), bytes, bytes, bytes, 1)) {
                for (int c = 0; c < j->cols; c += 32) {
                    hvx_vmem(dst + c) = hvx_vmem(src + c);
                }
            }
        }
    }
    if (dma) {
        dma_queue_flush(dma);
    }
    htp_trace_event_stop(th->trace, HTP_TRACE_EVT_HVX_O_PROC, 0);
}

// Read two logical output rows, applying each K group's post-scale before
// the nonlinearity. The two byte planes occupy the halves of a 4 KiB tile.
static inline void w8_glu_rows(const struct w8_job * j, int r, int c, HVX_Vector * x, HVX_Vector * y) {
    const int mt = (j->rows + 63) / 64, nt = j->cols / 32;
    HVX_Vector a = Q6_V_vzero(), b = Q6_V_vzero();
    for (int g = 0; g < j->ng; ++g) {
        const uint8_t * t = j->out + ((g * mt + r / 64) * nt + c) * 4096 + (r % 64) / 4 * 128;
        HVX_VectorPair v = w8_glu_unpack(t, r & 2);
        const float * da = j->da + (r & ~3) * j->ng + 4 * g + r % 4;
        HVX_Vector dw = hvx_vec_f32_to_qf32(hvx_vmem(j->dw + (c * j->ng + g) * 32));
        HVX_Vector va = w8_scale_row(Q6_V_lo_W(v), hvx_vec_splat_f32(da[0]), dw);
        HVX_Vector vb = w8_scale_row(Q6_V_hi_W(v), hvx_vec_splat_f32(da[1]), dw);
        a = g ? hvx_vec_add_f32_f32(a, va) : va;
        b = g ? hvx_vec_add_f32_f32(b, vb) : vb;
    }
    *x = a;
    *y = b;
}

static void w8_store_swiglu(const htp_thread_t * th, unsigned nth, unsigned ith, void * data) {
    htp_trace_event_start(th->trace, HTP_TRACE_EVT_HVX_O_PROC, 0);
    const struct w8_job * j = data; // [gate, up]
    for (int r = ith * 2; r < j->rows; r += nth * 2) {
        float *dst = (float *) (uintptr_t) (j->dst->data + (j->mr + r) * j->dst->nb[1]) + j->nc;
        if (j->ng == 1 && r + 1 < j->rows) {
            w8_dense_span(j, r, dst);
            continue;
        }
        for (int c = 0; c < j->cols / 32; ++c) {
            HVX_Vector g0, g1, u0, u1, o0, o1;
            w8_glu_rows(j, r, c, &g0, &g1);
            w8_glu_rows(j + 1, r, c, &u0, &u1);
            hvx_vec_swiglu_f32_x2_exact(g0, u0, g1, u1, &o0, &o1);
            hvx_vmem(dst + c * 32) = o0;
            if (r + 1 < j->rows) {
                hvx_vmem(dst + j->dst->nb[1] / sizeof(float) + c * 32) = o1;
            }
        }
    }
    htp_trace_event_stop(th->trace, HTP_TRACE_EVT_HVX_O_PROC, 0);
}

static bool w8_glu_dma(dma_queue *dma, const struct htp_tensor *w, struct w8_job *j, int c, int nc) {
    const int size = htp_tensor_get_tile_size(w->type);
    const int stride = htp_tensor_get_tile_padded_size(w->type);
    const int tiles = w->ne[0] / htp_tensor_get_tile_k(w->type);
    return dma_queue_push(dma, dma_make_data(j->raw, w->data + (size_t) (c / 32) * tiles * size),
                          stride, size, size, (MIN(nc, w->ne[1] - c) / 32) * tiles);
}

// Alternate two pairs of outputs, reusing the gate and up weight slots once
// HMX has consumed them. Each scale must stay live until SwiGLU has read it.
static int w8_dense_swiglu(struct htp_context *ctx, const struct htp_mm_kernel_params *kp,
                           const struct htp_tensor *gate, const struct htp_tensor *up,
                           const struct htp_tensor *x, const struct htp_tensor *dst, int start, int rows) {
    dma_queue *dma = ctx->dma[0];
    int mc, nc;
    struct w8_job jobs[2][2];
    if (!gate->data || !up->data || !htp_tensor_is_tiled(up) || up->type != gate->type ||
        up->ne[0] != gate->ne[0] || up->ne[1] != gate->ne[1] || up->nb[1] != gate->nb[1] ||
        !dma_queue_empty(dma) || dma_queue_capacity(dma) < 3 ||
        !w8_plan(ctx, NULL, kp, gate, x, dst, NULL, rows, W8_SWIGLU, &jobs[0][0], &mc, &nc) ||
        hmx_queue_capacity(ctx->hmx_queue) < 4) {
        return HTP_STATUS_NO_SUPPORT;
    }
    jobs[0][1] = w8_second_slot(&jobs[0][0]);
    jobs[0][1].raw += (nc / 32) * (gate->ne[0] / htp_tensor_get_tile_k(gate->type)) *
                       htp_tensor_get_tile_padded_size(gate->type);
    for (int p = 0; p < 2; ++p) {
        jobs[1][p] = jobs[0][p];
        jobs[1][p].out += jobs[0][p].result_bytes;
        jobs[1][p].dw += jobs[0][p].result_bytes / sizeof(float);
    }

    const int n = gate->ne[1];
    const struct htp_tensor *weight[2] = {gate, up};
    for (int r = 0; r < rows; r += mc) {
        struct w8_job *first = jobs[0];
        first->mr = start + r;
        first->rows = MIN(mc, rows - r);
        const bool stage = w8_stage_activation(first, kp->n_hvx, first->slot_bytes);
        if (stage) {
            work_queue_run(ctx->hvx_queue, w8_activation_dma, first, kp->n_hvx);
        }
        for (int p = 0; p < 2; ++p) {
            if (!w8_glu_dma(dma, weight[p], &first[p], 0, nc)) {
                goto error;
            }
        }
        if (!stage) {
            work_queue_run(ctx->hvx_queue, w8_activation, first, kp->n_hvx);
        }
        struct w8_job *prev = NULL;
        unsigned slot = 0;
        for (int c = 0; c < n; c += nc, slot ^= 1) {
            struct w8_job *cur = jobs[slot];
            for (int p = 0; p < 2; ++p) {
                cur[p].mr = start + r;
                cur[p].rows = MIN(mc, rows - r);
                cur[p].nc = c;
                cur[p].cols = MIN(nc, n - c);
                dma_queue_pop(dma);
                if (prev) {
                    hmx_queue_pop(ctx->hmx_queue);
                }
                work_queue_run(ctx->hvx_queue, w8_weight, &cur[p], kp->n_hvx);
                if (!hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(w8_dot, &cur[p])) ||
                    (c + nc < n && !w8_glu_dma(dma, weight[p], &cur[p], c + nc, nc))) {
                    goto error;
                }
            }
            if (prev) {
                work_queue_run(ctx->hvx_queue, w8_store_swiglu, prev, kp->n_hvx);
            }
            prev = cur;
        }
        hmx_queue_pop(ctx->hmx_queue);
        hmx_queue_pop(ctx->hmx_queue);
        work_queue_run(ctx->hvx_queue, w8_store_swiglu, prev, kp->n_hvx);
    }
    ctx->octx.int_hmx_count += 2;
    ctx->octx.int_hmx_flags |= HTP_PROF_INT_HMX_GLU;
    return HTP_STATUS_OK;
error:
    dma_queue_flush(dma);
    hmx_queue_flush(ctx->hmx_queue);
    return HTP_STATUS_INTERNAL_ERR;
}
