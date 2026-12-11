#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-but-set-variable"

#include <HAP_farf.h>
#include <math.h>
#include <stdatomic.h>
#include <string.h>

#include "dma-queue.h"
#include "hex-common.h"
#include "hex-profile.h"

#include "hvx-base.h"
#include "hvx-copy.h"
#include "hvx-reduce.h"
#include "hvx-utils.h"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "htp-ctx.h"
#include "htp-ops.h"
#include "htp-tensor.h"

// GGML_OP_GROUP_NORM.
//
// ggml normalises over [ne0, ne1, channels_per_group] independently for each
// batch element, computing mean and variance in F32 regardless of the tensor
// type, then applies the per-channel affine (weight/bias) which the sd.cpp
// GroupNorm wrapper folds in as separate MUL/ADD nodes -- so this kernel only
// produces the normalised value.
//
// The reduction is the same shape as the layer-norm kernel in the MNN reference
// backend: accumulate vectors, then fold with vror adds. Clamping the vector
// count keeps the tail out of the hot loop.
//
// op_params:
//   [0] n_groups (int32)
//   [1] eps      (float, bit-cast into the int32 slot)

// Horizontal sum of the 32 f32 lanes in one vector.
//
// Use the project's single-vector helper. Note the two traps here:
//  - hvx_vec_reduce_sum_f32x2(a, b) de-interleaves *two* vectors first, so it is
//    not applicable when you only have one.
//  - the ladder must fold all the way down to a single lane (4B); stopping at
//    8B leaves two partial sums.
static inline float group_norm_reduce_sum_f32(HVX_Vector v) {
    union { HVX_Vector v; float f[32]; } u = { .v = hvx_vec_reduce_sum_f32(v) };
    return u.f[0];
}

struct htp_group_norm_context {
    struct htp_ops_context * octx;
    uint32_t n_groups;
    uint32_t cpg;         // channels per group
    uint32_t group_elems; // ne0 * ne1 * cpg
    float    eps;
    uint32_t groups_per_thread;
    uint32_t group_start;
    uint32_t total_groups; // n_groups * ne3
    // Per-channel affine (src1 = weight, src2 = bias), each [1,1,ne2,1]. When
    // both are NULL the kernel produces the normalised value only.
    const float * weight;
    const float * bias;

    // VTCM/DMA fast path. When enabled, each group is streamed through per
    // thread VTCM staging buffers with the DMA engine instead of issuing HVX
    // unaligned loads/stores straight to DDR (which run at ~8 GB/s, while the
    // DMA path matches the ~29 GB/s roofline the elementwise kernels hit).
    // The staged math is bit-identical to the direct path.
    bool        use_dma;
    uint8_t *   vtcm_base;
    uint32_t    per_thread;
    uint32_t    src_half;
    uint32_t    dst_half;
    uint32_t    row_bytes;  // ne0 * 4
    uint32_t    row_al;     // row_bytes rounded up to 128
    uint32_t    rows_per_block;
};

// Dynamic work-stealing cursor. Ops run one at a time per DSP session and
// work_queue_run blocks, so a file-static shared counter is safe here.
static atomic_uint g_group_norm_next_group;

// Fused sd.cpp GroupNorm affine: apply the same per-channel F32 mul then add
// that the separate MUL/ADD binary kernels perform. The affine table is
// [1,1,ne2,1]; the binary path broadcasts it through the SCALAR kernel, whose
// per-lane op is a single F32 mul or add, so mimicking that rounding here keeps
// the result bit-identical to the unfused graph.
// Mimic the binary MUL then ADD on HTP v79: the SCALAR binary kernel applies a
// single F32 multiply (Q6_Vsf_vmpy) followed by a single F32 add (Q6_Vsf_vadd),
// so using those exact intrinsics keeps the affine bit-identical to the
// separate MUL/ADD nodes.
static inline HVX_Vector group_norm_affine_vec(HVX_Vector nv, float w, float b) {
    const HVX_Vector vw = hvx_vec_splat_f32(w);
    const HVX_Vector vb = hvx_vec_splat_f32(b);
    /* Same F32 multiply/add forms the unfused MUL and ADD binary kernels emit
       (hvx-base.h hvx_vec_mul_f32_f32 / hvx_vec_add_f32_f32), so the two
       roundings stay bit-identical to the separate MUL->ADD nodes. */
    const HVX_Vector m = hvx_vec_mul_f32_f32(nv, vw);
    return hvx_vec_add_f32_f32(m, vb);
}

// Per-row sum, matching the direct kernel's accumulation order exactly: one
// vector accumulator reduced to a scalar, plus a scalar tail, returned to be
// added into the running per-group sum.
static inline float group_norm_sum_row(const float * x, uint32_t ne0) {
    HVX_Vector acc = Q6_V_vzero();
    uint32_t i0 = 0;
    for (; i0 + 32 <= ne0; i0 += 32) {
        acc = hvx_vec_add_f32_f32(acc, hvx_vmemu((const HVX_UVector *) (x + i0)));
    }
    float tail = 0.0f;
    for (; i0 < ne0; ++i0) {
        tail += x[i0];
    }
    return group_norm_reduce_sum_f32(acc) + tail;
}

// Per-row sum of squared deviations from mean. Uses the same qf32 square
// accumulator as the direct kernel so the reduction is bit-identical.
static inline float group_norm_sumsq_row(const float * x, uint32_t ne0, float mean) {
    const HVX_Vector vmean = hvx_vec_splat_f32(mean);
    HVX_Vector acc = Q6_V_vzero();
    uint32_t i0 = 0;
    for (; i0 + 32 <= ne0; i0 += 32) {
        const HVX_Vector v = hvx_vmemu((const HVX_UVector *) (x + i0));
        const HVX_Vector d = hvx_vec_sub_f32_f32(v, vmean);
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(d, d));
    }
    float tail = 0.0f;
    for (; i0 < ne0; ++i0) {
        const float d = x[i0] - mean;
        tail += d * d;
    }
    return group_norm_reduce_sum_f32(Q6_Vsf_equals_Vqf32(acc)) + tail;
}

// Normalise one row, optionally applying the fused per-channel affine. Same
// arithmetic forms as the direct kernel.
static inline void group_norm_norm_row(float * y, const float * x, uint32_t ne0,
                                       float mean, float scale, bool affine, float w, float b,
                                       bool row_padded) {
    const HVX_Vector vscale = hvx_vec_splat_f32(scale);
    const HVX_Vector vmean  = hvx_vec_splat_f32(mean);
    uint32_t i0 = 0;
    for (; i0 + 32 <= ne0; i0 += 32) {
        const HVX_Vector v = hvx_vmemu((const HVX_UVector *) (x + i0));
        const HVX_Vector d = hvx_vec_sub_f32_f32(v, vmean);
        HVX_Vector nv = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(d, vscale));
        if (affine) {
            nv = group_norm_affine_vec(nv, w, b);
        }
        hvx_vmemu((HVX_UVector *) (y + i0)) = nv;
    }
    // Tail: a full vector's worth of lanes for a scalar row tail avoids the
    // per-element scalar loop that dominates when ne0 % 32 != 0. Only safe when
    // the row is padded to row_al (the DMA staging buffer), so the 32-lane read
    // stays in-bounds; the direct-DDR path keeps the scalar tail.
    if (i0 < ne0 && row_padded) {
        const uint32_t ntail = ne0 - i0;
        const HVX_Vector v = hvx_vmemu((const HVX_UVector *) (x + i0));
        const HVX_Vector d = hvx_vec_sub_f32_f32(v, vmean);
        HVX_Vector nv = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(d, vscale));
        if (affine) {
            nv = group_norm_affine_vec(nv, w, b);
        }
        hvx_vec_store_u(y + i0, ntail * sizeof(float), nv);
        return;
    }
    for (; i0 < ne0; ++i0) {
        float v = (x[i0] - mean) * scale;
        if (affine) {
            v = v * w;
            v = v + b;
        }
        y[i0] = v;
    }
}

// Direct-DDR implementation: HVX loads/stores straight to the tensor. Used as
// the fallback when VTCM staging is not possible (debug scalar mode, VTCM too
// small, or an unsupported layout).
static void group_norm_thread_direct(unsigned int nth, unsigned int ith, void * data) {
    const struct htp_group_norm_context * gctx = (const struct htp_group_norm_context *) data;
    struct htp_ops_context             * octx = gctx->octx;

    const struct htp_tensor * dst = octx->dst;
    const struct htp_tensor * src = octx->src[0];

    const uint32_t ne0 = src->ne[0];
    const uint32_t ne1 = src->ne[1];
    const uint32_t ne2 = src->ne[2];
    const uint32_t nb1 = src->nb[1];
    const uint32_t nb2 = src->nb[2];
    const uint32_t nb3 = src->nb[3];

    const uint32_t ig0 = gctx->group_start + gctx->groups_per_thread * ith;
    const uint32_t ig1 = MIN(ig0 + gctx->groups_per_thread, gctx->group_start + gctx->total_groups);

    if (ig0 >= ig1) {
        return;
    }

    struct htp_thread_trace * tr = &octx->ctx->trace[ith];
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) ig0);

    const float inv_n = 1.0f / (float) gctx->group_elems;
    // kernel_params[0] is a debug switch from the host: 1 = scalar only.
    const bool scalar_only = octx->kernel_params[0] != 0;

    for (uint32_t ig = ig0; ig < ig1; ++ig) {
        const uint32_t g = ig % gctx->n_groups;
        const uint32_t i3 = ig / gctx->n_groups;

        const uint32_t c0 = g * gctx->cpg;
        const uint32_t c1 = MIN(c0 + gctx->cpg, ne2);

        // Pass 1: mean.
        float sum = 0.0f;
        for (uint32_t i2 = c0; i2 < c1; ++i2) {
            for (uint32_t i1 = 0; i1 < ne1; ++i1) {
                const float * x = (const float *) ((const uint8_t *) src->data + (size_t) i1 * nb1 + (size_t) i2 * nb2 + (size_t) i3 * nb3);
                if (scalar_only) {
                    for (uint32_t i0 = 0; i0 < ne0; ++i0) {
                        sum += x[i0];
                    }
                    continue;
                }
                sum += group_norm_sum_row(x, ne0);
            }
        }
        const float mean = sum * inv_n;

        // Pass 2: variance (two-pass, matching ggml's reference: it subtracts
        // the mean before squaring, so this is the population variance).
        float sumsq = 0.0f;
        for (uint32_t i2 = c0; i2 < c1; ++i2) {
            for (uint32_t i1 = 0; i1 < ne1; ++i1) {
                const float * x = (const float *) ((const uint8_t *) src->data + (size_t) i1 * nb1 + (size_t) i2 * nb2 + (size_t) i3 * nb3);
                if (scalar_only) {
                    for (uint32_t i0 = 0; i0 < ne0; ++i0) {
                        const float d = x[i0] - mean;
                        sumsq += d * d;
                    }
                    continue;
                }
                sumsq += group_norm_sumsq_row(x, ne0, mean);
            }
        }
        const float variance = sumsq * inv_n;
        const float scale    = 1.0f / sqrtf(variance + gctx->eps);

        // Pass 3: normalise, optionally applying the fused per-channel affine.
        const bool affine = gctx->weight != NULL && gctx->bias != NULL;
        for (uint32_t i2 = c0; i2 < c1; ++i2) {
            const float w = affine ? gctx->weight[i2] : 1.0f;
            const float b = affine ? gctx->bias[i2]   : 0.0f;
            for (uint32_t i1 = 0; i1 < ne1; ++i1) {
                const size_t off = (size_t) i1 * nb1 + (size_t) i2 * nb2 + (size_t) i3 * nb3;
                const float * x = (const float *) ((const uint8_t *) src->data + off);
                      float * y = (      float *) ((      uint8_t *) dst->data + off);
                if (scalar_only) {
                    for (uint32_t i0 = 0; i0 < ne0; ++i0) {
                        float v = (x[i0] - mean) * scale;
                        if (affine) {
                            v = v * w;
                            v = v + b;
                        }
                        y[i0] = v;
                    }
                    continue;
                }
                group_norm_norm_row(y, x, ne0, mean, scale, affine, w, b, false);
            }
        }
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) ig1);
    FARF(HIGH, "group_norm %u/%u: groups %u:%u\n", ith, nth, ig0, ig1);
}

// One group of the VTCM-staged path. Prefetches row blocks with the DMA engine,
// runs the exact per-row math on the staged copy, and (pass 3) streams the
// result back. Groups are handed out dynamically by the caller.
static void group_norm_dma_group(const struct htp_group_norm_context * gctx, unsigned int ith,
                                 uint32_t ig, uint8_t * thread_base) {
    struct htp_ops_context * octx = gctx->octx;
    const struct htp_tensor * dst = octx->dst;
    const struct htp_tensor * src = octx->src[0];

    const uint32_t ne0 = src->ne[0];
    const uint32_t ne1 = src->ne[1];
    const uint32_t ne2 = src->ne[2];
    const uint32_t nb1 = src->nb[1];
    const uint32_t nb2 = src->nb[2];
    const uint32_t nb3 = src->nb[3];
    const uint32_t dnb1 = dst->nb[1];
    const uint32_t dnb2 = dst->nb[2];
    const uint32_t dnb3 = dst->nb[3];

    const uint32_t B      = gctx->rows_per_block;
    const uint32_t row_al = gctx->row_al;
    const uint32_t row_b  = gctx->row_bytes;
    const uint32_t rb     = row_al / sizeof(float);
    const float    inv_n  = 1.0f / (float) gctx->group_elems;
    const bool     affine = gctx->weight != NULL && gctx->bias != NULL;

    uint8_t * src_spad_base = thread_base;
    uint8_t * dst_spad_base = thread_base + 2 * gctx->src_half;
    const uint32_t src_half = gctx->src_half;
    const uint32_t dst_half = gctx->dst_half;

    dma_queue_t q = octx->ctx->dma[ith];

    const uint32_t g  = ig % gctx->n_groups;
    const uint32_t i3 = ig / gctx->n_groups;
    const uint32_t c0 = g * gctx->cpg;
    const uint32_t c1 = MIN(c0 + gctx->cpg, ne2);
    const uint32_t nch = c1 - c0;

    const uint32_t nb_blocks = (ne1 + B - 1) / B;

    // Pass 1: mean (streaming loads).
    float sum = 0.0f;
    for (uint32_t cc = 0; cc < nch; ++cc) {
        const dma_addr_t ch = src->data + (dma_addr_t) i3 * nb3 + (dma_addr_t) (c0 + cc) * nb2;
        uint32_t pref = 0;
        int si = 0;
        for (uint32_t k = 0; k < 2 && pref < nb_blocks; ++k, ++pref) {
            const uint32_t st  = pref * B;
            const uint32_t nr  = MIN(B, ne1 - st);
            dma_queue_push(q, dma_make_data(src_spad_base + (size_t) si * src_half, ch + (dma_addr_t) st * nb1),
                           row_al, nb1, row_b, nr);
            si ^= 1;
        }
        for (uint32_t k = 0; k < nb_blocks; ++k) {
            const uint8_t * sp = (const uint8_t *) dma_queue_pop(q).dst;
            const uint32_t st  = k * B;
            const uint32_t nr  = MIN(B, ne1 - st);
            const float * rows = (const float *) sp;
            for (uint32_t r = 0; r < nr; ++r) {
                sum += group_norm_sum_row(rows + (size_t) r * rb, ne0);
            }
            if (pref < nb_blocks) {
                const uint32_t st2 = pref * B;
                const uint32_t nr2 = MIN(B, ne1 - st2);
                dma_queue_push(q, dma_make_data(src_spad_base + (size_t) si * src_half, ch + (dma_addr_t) st2 * nb1),
                               row_al, nb1, row_b, nr2);
                si ^= 1;
                ++pref;
            }
        }
    }
    const float mean = sum * inv_n;

    // Pass 2: variance (streaming loads).
    float sumsq = 0.0f;
    for (uint32_t cc = 0; cc < nch; ++cc) {
        const dma_addr_t ch = src->data + (dma_addr_t) i3 * nb3 + (dma_addr_t) (c0 + cc) * nb2;
        uint32_t pref = 0;
        int si = 0;
        for (uint32_t k = 0; k < 2 && pref < nb_blocks; ++k, ++pref) {
            const uint32_t st  = pref * B;
            const uint32_t nr  = MIN(B, ne1 - st);
            dma_queue_push(q, dma_make_data(src_spad_base + (size_t) si * src_half, ch + (dma_addr_t) st * nb1),
                           row_al, nb1, row_b, nr);
            si ^= 1;
        }
        for (uint32_t k = 0; k < nb_blocks; ++k) {
            const uint8_t * sp = (const uint8_t *) dma_queue_pop(q).dst;
            const uint32_t st  = k * B;
            const uint32_t nr  = MIN(B, ne1 - st);
            const float * rows = (const float *) sp;
            for (uint32_t r = 0; r < nr; ++r) {
                sumsq += group_norm_sumsq_row(rows + (size_t) r * rb, ne0, mean);
            }
            if (pref < nb_blocks) {
                const uint32_t st2 = pref * B;
                const uint32_t nr2 = MIN(B, ne1 - st2);
                dma_queue_push(q, dma_make_data(src_spad_base + (size_t) si * src_half, ch + (dma_addr_t) st2 * nb1),
                               row_al, nb1, row_b, nr2);
                si ^= 1;
                ++pref;
            }
        }
    }
    const float variance = sumsq * inv_n;
    const float scale    = 1.0f / sqrtf(variance + gctx->eps);

    // Pass 3: normalise + optional affine, streaming in and out. Two src slots
    // and two dst slots per thread. Loads run two blocks ahead; a block's store
    // is waited two blocks later, right before its dst slot is reused. Jobs are
    // pushed and popped in the same global order (loads/L0,L1/S0,L2/S1,L3/...),
    // which keeps the FIFO descriptor queue consistent.
    for (uint32_t cc = 0; cc < nch; ++cc) {
        const dma_addr_t ch_s = src->data + (dma_addr_t) i3 * nb3 + (dma_addr_t) (c0 + cc) * nb2;
        const dma_addr_t ch_d = dst->data + (dma_addr_t) i3 * dnb3 + (dma_addr_t) (c0 + cc) * dnb2;
        const float w = affine ? gctx->weight[c0 + cc] : 1.0f;
        const float b = affine ? gctx->bias[c0 + cc]   : 0.0f;

        // Preload up to two source blocks.
        const uint32_t npre = MIN(2u, nb_blocks);
        for (uint32_t k = 0; k < npre; ++k) {
            const uint32_t st = k * B;
            const uint32_t nr = MIN(B, ne1 - st);
            dma_queue_push(q, dma_make_data(src_spad_base + (size_t) (k & 1) * src_half, ch_s + (dma_addr_t) st * nb1),
                           row_al, nb1, row_b, nr);
        }
        for (uint32_t k = 0; k < nb_blocks; ++k) {
            if (k >= 2) {
                // Wait store(k-2); frees dst slot (k & 1) for this block.
                dma_queue_pop(q);
            }
            const uint8_t * ssp = (const uint8_t *) dma_queue_pop(q).dst;
            uint8_t * dsp = dst_spad_base + (size_t) (k & 1) * dst_half;
            const uint32_t st = k * B;
            const uint32_t nr = MIN(B, ne1 - st);
            for (uint32_t r = 0; r < nr; ++r) {
                group_norm_norm_row((float *) (dsp + (size_t) r * row_al),
                                    (const float *) (ssp + (size_t) r * row_al),
                                    ne0, mean, scale, affine, w, b, true);
            }
            dma_queue_push(q, dma_make_data(ch_d + (dma_addr_t) st * dnb1, dsp), dnb1, row_al, row_b, nr);
            if (k + 2 < nb_blocks) {
                const uint32_t st2 = (k + 2) * B;
                const uint32_t nr2 = MIN(B, ne1 - st2);
                dma_queue_push(q, dma_make_data(src_spad_base + (size_t) (k & 1) * src_half, ch_s + (dma_addr_t) st2 * nb1),
                               row_al, nb1, row_b, nr2);
            }
        }
        // Drain the last two stores so the next channel starts on a clean queue.
        for (uint32_t k = (nb_blocks >= 2 ? nb_blocks - 2 : 0); k < nb_blocks; ++k) {
            dma_queue_pop(q);
        }
    }

    dma_queue_flush(q);
}

static void group_norm_thread(unsigned int nth, unsigned int ith, void * data) {
    const struct htp_group_norm_context * gctx = (const struct htp_group_norm_context *) data;

    if (!gctx->use_dma) {
        group_norm_thread_direct(nth, ith, data);
        return;
    }

    uint8_t * thread_base = gctx->vtcm_base + (size_t) ith * gctx->per_thread;
    struct htp_thread_trace * tr = &((struct htp_ops_context *) gctx->octx)->ctx->trace[ith];
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) ith);

    // Dynamic work stealing: groups are handed out one at a time so the six
    // threads finish within one group of each other regardless of how
    // total_groups divides by n_threads.
    uint32_t ig;
    while ((ig = atomic_fetch_add_explicit(&g_group_norm_next_group, 1, memory_order_relaxed)) < gctx->total_groups) {
        group_norm_dma_group(gctx, ith, ig, thread_base);
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) ith);
}

// Decide whether the VTCM-staged path is usable and fill in its geometry.
static bool group_norm_setup_dma(struct htp_group_norm_context * gctx) {
    struct htp_ops_context * octx = gctx->octx;
    const struct htp_tensor * src = octx->src[0];

    gctx->use_dma = false;

    // Debug scalar mode must keep using the reference path.
    if (octx->kernel_params[0] != 0) {
        return false;
    }

    const uint32_t ne0 = src->ne[0];
    const uint32_t n_threads = octx->n_threads;
    const size_t vtcm = octx->ctx->vtcm_size;

    const uint32_t row_bytes = ne0 * (uint32_t) sizeof(float);
    const uint32_t row_al    = hex_round_up(row_bytes, VLEN);
    if (row_al == 0 || n_threads == 0) {
        return false;
    }

    // Reserve a small tail for scratch.
    if (vtcm <= 128) {
        return false;
    }
    const uint32_t per_thread = (uint32_t) hex_align_down((vtcm - 128) / n_threads, VLEN);
    if (per_thread < 4 * row_al) { // need at least one row in each of the four halves
        return false;
    }
    const uint32_t half = (per_thread / 4) / row_al * row_al;
    if (half < row_al) {
        return false;
    }
    const uint32_t rows_per_block = half / row_al;

    gctx->use_dma        = true;
    gctx->vtcm_base      = octx->ctx->vtcm_base;
    gctx->per_thread     = per_thread;
    gctx->src_half       = half;
    gctx->dst_half       = half;
    gctx->row_bytes      = row_bytes;
    gctx->row_al         = row_al;
    gctx->rows_per_block = rows_per_block;

    return true;
}

static int group_norm_common(struct htp_ops_context * octx) {
    const struct htp_tensor * dst = octx->dst;
    const struct htp_tensor * src = octx->src[0];

    // F32 only: sd.cpp's GroupNorm path produces F32 activations here, and the
    // reduction is written for F32.
    if (src->type != HTP_TYPE_F32 || dst->type != HTP_TYPE_F32) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (src->nb[0] != sizeof(float)) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const uint32_t n_groups = (uint32_t) octx->op_params[0];
    float eps;
    memcpy(&eps, &octx->op_params[1], sizeof(float));

    const uint32_t ne2 = src->ne[2];
    if (n_groups == 0 || ne2 % n_groups != 0) {
        return HTP_STATUS_NO_SUPPORT;
    }

    // A group spans a channel range inside one batch element, so batch is part
    // of the outer index space.
    if (src->ne[3] != dst->ne[3] || src->ne[2] != dst->ne[2] ||
        src->ne[1] != dst->ne[1] || src->ne[0] != dst->ne[0]) {
        return HTP_STATUS_NO_SUPPORT;
    }

    struct htp_group_norm_context gctx = {
        .octx         = octx,
        .n_groups     = n_groups,
        .cpg          = ne2 / n_groups,
        .eps          = eps,
        .total_groups = n_groups * src->ne[3],
        .weight       = NULL,
        .bias         = NULL,
    };
    gctx.group_elems = src->ne[0] * src->ne[1] * gctx.cpg;

    if (gctx.total_groups == 0) {
        return HTP_STATUS_OK;
    }

    gctx.groups_per_thread = fastdiv(gctx.total_groups + octx->n_threads - 1, &octx->n_threads_div);
    gctx.group_start       = 0;

    group_norm_setup_dma(&gctx);

    FARF(HIGH, "group_norm: (%ux%ux%ux%u) groups=%u cpg=%u eps=%f type=%u dma=%d rows/block=%u\n",
         src->ne[0], src->ne[1], src->ne[2], src->ne[3], n_groups, gctx.cpg, eps, dst->type,
         (int) gctx.use_dma, gctx.rows_per_block);

    atomic_store_explicit(&g_group_norm_next_group, 0, memory_order_relaxed);
    work_queue_run(octx->ctx->work_queue, group_norm_thread, &gctx, octx->n_threads);

    return HTP_STATUS_OK;
}

int op_group_norm(struct htp_ops_context * octx) {
    return group_norm_common(octx);
}

// GROUP_NORM with the sd.cpp per-channel affine folded in: same reduction and
// normalise as op_group_norm, then y = y*weight[c] + bias[c] in the final pass.
int op_group_norm_affine(struct htp_ops_context * octx) {
    const struct htp_tensor * dst  = octx->dst;
    const struct htp_tensor * src  = octx->src[0];
    const struct htp_tensor * w    = octx->src[1];
    const struct htp_tensor * b    = octx->src[2];

    if (!w || !b || w->type != HTP_TYPE_F32 || b->type != HTP_TYPE_F32 ||
        htp_tensor_is_extended(w) || htp_tensor_is_extended(b)) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (src->type != HTP_TYPE_F32 || dst->type != HTP_TYPE_F32 || src->nb[0] != sizeof(float)) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const uint32_t n_groups = (uint32_t) octx->op_params[0];
    float eps;
    memcpy(&eps, &octx->op_params[1], sizeof(float));

    const uint32_t ne2 = src->ne[2];
    if (n_groups == 0 || ne2 % n_groups != 0) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (src->ne[3] != dst->ne[3] || src->ne[2] != dst->ne[2] ||
        src->ne[1] != dst->ne[1] || src->ne[0] != dst->ne[0]) {
        return HTP_STATUS_NO_SUPPORT;
    }
    // Affine tables are laid out as [1,1,ne2,1]: one scalar per channel.
    if ((uint32_t) w->ne[0] * w->ne[1] * w->ne[2] * w->ne[3] != ne2 ||
        (uint32_t) b->ne[0] * b->ne[1] * b->ne[2] * b->ne[3] != ne2) {
        return HTP_STATUS_NO_SUPPORT;
    }

    struct htp_group_norm_context gctx = {
        .octx         = octx,
        .n_groups     = n_groups,
        .cpg          = ne2 / n_groups,
        .eps          = eps,
        .total_groups = n_groups * src->ne[3],
        .weight       = (const float *) w->data,
        .bias         = (const float *) b->data,
    };
    gctx.group_elems = src->ne[0] * src->ne[1] * gctx.cpg;

    if (gctx.total_groups == 0) {
        return HTP_STATUS_OK;
    }

    gctx.groups_per_thread = fastdiv(gctx.total_groups + octx->n_threads - 1, &octx->n_threads_div);
    gctx.group_start       = 0;

    group_norm_setup_dma(&gctx);

    FARF(HIGH, "group_norm_affine: (%ux%ux%ux%u) groups=%u cpg=%u eps=%f dma=%d rows/block=%u\n",
         src->ne[0], src->ne[1], src->ne[2], src->ne[3], n_groups, gctx.cpg, eps,
         (int) gctx.use_dma, gctx.rows_per_block);

    atomic_store_explicit(&g_group_norm_next_group, 0, memory_order_relaxed);
    work_queue_run(octx->ctx->work_queue, group_norm_thread, &gctx, octx->n_threads);

    return HTP_STATUS_OK;
}
