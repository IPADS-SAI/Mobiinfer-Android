#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-but-set-variable"

#include <HAP_farf.h>
#include <HAP_mem.h>
#include <HAP_ps.h>
#include <hexagon_protos.h>
#include <hexagon_types.h>
#include <math.h>
#include <qurt_thread.h>
#include <string.h>

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "htp-ctx.h"
#include "dma-queue.h"
#include "htp-trace.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "hvx-utils.h"
#include "ssm-conv.h"

struct htp_ssm_conv_context {
    struct htp_ops_context *                  octx;
    const struct htp_ssm_conv_kernel_params * kparams;
    uint32_t                                  nrows_per_hvx;
    uint32_t                                  d_inner_tile;
    uint32_t                                  row_start;
    uint32_t                                  nrows;
};

// In-register 32x32 fp32 transpose using std 5-stage HVX vshuff butterfly.
static inline void hvx_transpose_32x32_f32(HVX_Vector m[32]) {
    HVX_Vector tmp[32];

    // Stage 0 (R = -4): pair (2i, 2i+1) for i = 0..15. m -> tmp.
    for (int i = 0; i < 16; ++i) {
        HVX_VectorPair p = Q6_W_vshuff_VVR(m[2*i + 1], m[2*i], -4);
        tmp[2*i + 0] = Q6_V_lo_W(p);
        tmp[2*i + 1] = Q6_V_hi_W(p);
    }

    // Stage 1 (R = -8): per block of 4, pair (b+0, b+2) and (b+1, b+3). tmp -> m.
    for (int b = 0; b < 32; b += 4) {
        HVX_VectorPair p0 = Q6_W_vshuff_VVR(tmp[b + 2], tmp[b + 0], -8);
        HVX_VectorPair p1 = Q6_W_vshuff_VVR(tmp[b + 3], tmp[b + 1], -8);
        m[b + 0] = Q6_V_lo_W(p0); m[b + 1] = Q6_V_hi_W(p0);
        m[b + 2] = Q6_V_lo_W(p1); m[b + 3] = Q6_V_hi_W(p1);
    }

    // Stage 2 (R = -16): per block of 8, pair (b+i, b+i+4) for i = 0..3. m -> tmp.
    for (int b = 0; b < 32; b += 8) {
        for (int i = 0; i < 4; ++i) {
            HVX_VectorPair p = Q6_W_vshuff_VVR(m[b + i + 4], m[b + i], -16);
            tmp[b + 2*i + 0] = Q6_V_lo_W(p);
            tmp[b + 2*i + 1] = Q6_V_hi_W(p);
        }
    }

    // Stage 3 (R = -32): per block of 16, pair (b+i, b+i+8) for i = 0..7. tmp -> m.
    for (int b = 0; b < 32; b += 16) {
        for (int i = 0; i < 8; ++i) {
            HVX_VectorPair p = Q6_W_vshuff_VVR(tmp[b + i + 8], tmp[b + i], -32);
            m[b + 2*i + 0] = Q6_V_lo_W(p);
            m[b + 2*i + 1] = Q6_V_hi_W(p);
        }
    }

    // Stage 4 (R = -64): pair (i, i+16) for i = 0..15. m -> tmp -> m.
    for (int i = 0; i < 16; ++i) {
        HVX_VectorPair p = Q6_W_vshuff_VVR(m[i + 16], m[i], -64);
        tmp[2 * i + 0]   = Q6_V_lo_W(p);
        tmp[2 * i + 1]   = Q6_V_hi_W(p);
    }

    for (int i = 0; i < 32; ++i) {
        m[i] = tmp[i];
    }
}

// HVX deinterleave for d_conv == 4: channel-major raw VTCM -> tap-major T VTCM
static inline void hvx_ssm_conv_unpack_to_T_4(const float * raw, float * T, uint32_t d_inner_per_hvx, uint32_t d_inner_stride) {
    for (uint32_t cb = 0; cb < d_inner_per_hvx; cb += VLEN_FP32) {
        HVX_Vector v0 = *(const HVX_Vector *)(raw + (cb + 0) * 4);
        HVX_Vector v1 = *(const HVX_Vector *)(raw + (cb + 8) * 4);
        HVX_Vector v2 = *(const HVX_Vector *)(raw + (cb + 16) * 4);
        HVX_Vector v3 = *(const HVX_Vector *)(raw + (cb + 24) * 4);

        HVX_VectorPair p01 = Q6_W_vdeal_VVR(v1, v0, -4);
        HVX_VectorPair p23 = Q6_W_vdeal_VVR(v3, v2, -4);

        HVX_VectorPair p_w02 = Q6_W_vdeal_VVR(Q6_V_lo_W(p23), Q6_V_lo_W(p01), -4);
        HVX_VectorPair p_w13 = Q6_W_vdeal_VVR(Q6_V_hi_W(p23), Q6_V_hi_W(p01), -4);

        *(HVX_Vector *)(T + 0 * d_inner_stride + cb) = Q6_V_lo_W(p_w02);
        *(HVX_Vector *)(T + 1 * d_inner_stride + cb) = Q6_V_lo_W(p_w13);
        *(HVX_Vector *)(T + 2 * d_inner_stride + cb) = Q6_V_hi_W(p_w02);
        *(HVX_Vector *)(T + 3 * d_inner_stride + cb) = Q6_V_hi_W(p_w13);
    }
}

// HVX transpose for general d_conv <= 32: channel-major raw VTCM -> tap-major T VTCM
static inline void hvx_ssm_conv_unpack_to_T_gen(const float * raw, float * T, uint32_t d_inner_per_hvx, uint32_t d_inner_stride, uint32_t d_conv) {
    uint32_t __attribute__((aligned(VLEN))) mask_buf[VLEN_FP32] = { 0 };
    for (uint32_t j = 0; j < d_conv; ++j) {
        mask_buf[j] = 0xFFFFFFFF;
    }
    const HVX_Vector mask = *(const HVX_Vector *) mask_buf;

    for (uint32_t cb = 0; cb < d_inner_per_hvx; cb += VLEN_FP32) {
        const uint32_t cb_n = MIN(VLEN_FP32, d_inner_per_hvx - cb);
        HVX_Vector sub[32];
        for (uint32_t r = 0; r < cb_n; ++r) {
            const float * ch_ptr = raw + (cb + r) * d_conv;
            sub[r] = Q6_V_vand_VV(*(const HVX_UVector *) ch_ptr, mask);
        }
        for (uint32_t r = cb_n; r < 32; ++r) {
            sub[r] = hvx_vec_splat_f32(0.0f);
        }

        hvx_transpose_32x32_f32(sub);

        for (uint32_t j = 0; j < d_conv; ++j) {
            *(HVX_Vector *)(T + j * d_inner_stride + cb) = sub[j];
        }
    }
}

static inline void hvx_ssm_conv_unpack_to_T(const float * raw, float * T, uint32_t d_inner_per_hvx, uint32_t d_inner_stride, uint32_t d_conv) {
    if (d_conv == 4 && (d_inner_per_hvx % VLEN_FP32 == 0)) {
        hvx_ssm_conv_unpack_to_T_4(raw, T, d_inner_per_hvx, d_inner_stride);
    } else {
        hvx_ssm_conv_unpack_to_T_gen(raw, T, d_inner_per_hvx, d_inner_stride, d_conv);
    }
}

static __attribute__((noinline)) void hvx_ssm_conv_silu_vtcm(float * restrict buf, uint32_t n_vecs) {
    HVX_Vector * restrict vbuf = (HVX_Vector *) buf;
    for (uint32_t i = 0; i < n_vecs; ++i) {
        vbuf[i] = hvx_vec_silu_f32(vbuf[i]);
    }
}

// Decode dot product specialization for d_conv == 4: multiply in the raw channel-major layout,
// then deinterleave the products so each vector holds one tap of 32 channels, and sum.
// Keeps both operands in DMA layout - no transpose, no scratch.
static inline void hvx_ssm_conv_decode_4(const float * x, const float * w, float * out, uint32_t n_ch) {
    for (uint32_t cb = 0; cb < n_ch; cb += VLEN_FP32) {
        const float * xp = x + cb * 4;
        const float * wp = w + cb * 4;

        HVX_Vector p0 = Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(xp +  0), *(const HVX_Vector *)(wp +  0));
        HVX_Vector p1 = Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(xp + 32), *(const HVX_Vector *)(wp + 32));
        HVX_Vector p2 = Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(xp + 64), *(const HVX_Vector *)(wp + 64));
        HVX_Vector p3 = Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(xp + 96), *(const HVX_Vector *)(wp + 96));

        HVX_VectorPair p01 = Q6_W_vdeal_VVR(p1, p0, -4);
        HVX_VectorPair p23 = Q6_W_vdeal_VVR(p3, p2, -4);

        HVX_VectorPair q02 = Q6_W_vdeal_VVR(Q6_V_lo_W(p23), Q6_V_lo_W(p01), -4);
        HVX_VectorPair q13 = Q6_W_vdeal_VVR(Q6_V_hi_W(p23), Q6_V_hi_W(p01), -4);

        HVX_Vector a = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(q02), Q6_V_lo_W(q13));
        HVX_Vector b = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(q02), Q6_V_hi_W(q13));

        *(HVX_Vector *)(out + cb) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(a, b));
    }
}

// Transpose src0 for prefill: one 32-channel block {32, ncs} (VTCM) -> T {ncs, 32} (VTCM).
// One VTCM gather per output row: lane r picks channel cb+r, the region bound drops
// the lanes past the channel tail.
static inline void hvx_ssm_conv_transpose_block(const float * raw_block,
                                                float *       T,
                                                uint32_t      raw_stride_bytes,
                                                uint32_t      ncs,
                                                uint32_t      cb_n,
                                                HVX_Vector    vv) {
    const size_t   base = (size_t) raw_block;
    const uint32_t mu   = cb_n * raw_stride_bytes - 1;

    for (uint32_t t = 0; t < ncs; ++t) {
        Q6_vgather_ARMVw((HVX_Vector *) (T + (size_t) t * VLEN_FP32), base + t * sizeof(float), mu, vv);
    }
}

// Single-token decode worker (n_t == 1)
static void ssm_conv_thread_f32_decode(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct htp_ssm_conv_context *             scctx   = (struct htp_ssm_conv_context *) data;
    struct htp_ops_context *                  octx    = scctx->octx;
    const struct htp_ssm_conv_kernel_params * kparams = scctx->kparams;

    const struct htp_tensor * restrict src0 = octx->src[0];
    const struct htp_tensor * restrict src1 = octx->src[1];
    const struct htp_tensor * restrict dst  = octx->dst;

    dma_queue * dma_q = th->dma_q;

    const uint32_t d_conv     = kparams->d_conv;
    const uint32_t d_inner    = kparams->d_inner;
    const uint32_t n_s        = kparams->n_s;
    const bool     apply_silu = kparams->silu != 0;

    const uint32_t dr  = scctx->nrows_per_hvx;
    const uint32_t ir0 = scctx->row_start + dr * ith;
    const uint32_t ir1 = MIN(ir0 + dr, scctx->row_start + scctx->nrows);

    if (ir0 >= ir1) {
        return;
    }

    const uint32_t d_inner_per_hvx    = ir1 - ir0;
    const uint32_t d_inner_stride     = hex_round_up(d_inner_per_hvx, VLEN_FP32);
    const uint32_t d_inner_tile       = scctx->d_inner_tile;

    const size_t src0_stride_inner_bytes = src0->nb[1];
    const size_t src0_stride_seq_bytes   = src0->nb[2];
    const size_t dst_stride_seq_bytes    = dst->nb[2];

    uint8_t * src1_spad_base = octx->src1_spad.data + ith * octx->src1_spad.size_per_hvx;
    uint8_t * src0_spad_base = octx->src0_spad.data + ith * octx->src0_spad.size_per_hvx;
    uint8_t * dst_spad_base  = octx->dst_spad.data  + ith * octx->dst_spad.size_per_hvx;

    const size_t weight_bytes    = (size_t) d_inner_per_hvx * d_conv * sizeof(float);
    const size_t weight_raw_size = hex_round_up(weight_bytes, 128);

    float * src1_raw = (float *) src1_spad_base;
    float * src1_T   = (float *) (src1_spad_base + weight_raw_size);

    const size_t src0_tile_raw_bytes = hex_round_up(d_inner_tile * d_conv * sizeof(float), 128);
    const size_t dst_tile_bytes      = hex_round_up(d_inner_tile * sizeof(float), 128);

    float * src0_tile_raw[2] = { (float *) src0_spad_base, (float *) (src0_spad_base + src0_tile_raw_bytes) };
    float * src0_T           = (float *) (src0_spad_base + 2 * src0_tile_raw_bytes);

    float * dst_tile[2] = { (float *) dst_spad_base, (float *) (dst_spad_base + dst_tile_bytes) };

    struct htp_thread_trace * tr = th->trace;

    // raw_dot keeps both operands in the DMA layout, so src1 needs no prep pass
    const bool raw_dot = (d_conv == 4) && (d_inner_per_hvx % VLEN_FP32 == 0);

    const uint32_t n_tiles   = fastdiv(d_inner_per_hvx + d_inner_tile - 1, &kparams->div_d_inner_tile);
    const uint32_t n_chunks  = n_s * n_tiles;
    const size_t   row_bytes = d_conv * sizeof(float);

    uint32_t s_fetch        = 0;
    uint32_t tile_off_fetch = 0;

    #define SSM_CONV_DECODE_PUSH_FETCH(c)                                                         \
        do {                                                                                      \
            const uint32_t   cur_tile_n = MIN(d_inner_tile, d_inner_per_hvx - tile_off_fetch);    \
            const dma_addr_t fetch_ddr  = src0->data + s_fetch * src0_stride_seq_bytes +          \
                                          (ir0 + tile_off_fetch) * src0_stride_inner_bytes;       \
            dma_queue_push(dma_q,                                                                 \
                           dma_make_data((uint8_t *) src0_tile_raw[(c) & 1], fetch_ddr),          \
                           row_bytes, src0_stride_inner_bytes, row_bytes, cur_tile_n);            \
            tile_off_fetch += d_inner_tile;                                                       \
            if (tile_off_fetch >= d_inner_per_hvx) {                                              \
                tile_off_fetch = 0;                                                               \
                s_fetch++;                                                                        \
            }                                                                                     \
        } while (0)

    // Queue weights and initial input tiles together so DDR reads overlap
    const dma_addr_t src1_ddr = src1->data + ir0 * d_conv * sizeof(float);
    dma_queue_push(dma_q, dma_make_data((uint8_t *) src1_raw, src1_ddr), weight_bytes, weight_bytes, weight_bytes, 1);

    SSM_CONV_DECODE_PUSH_FETCH(0);
    if (n_chunks > 1) {
        SSM_CONV_DECODE_PUSH_FETCH(1);
    }

    dma_queue_pop(dma_q);  // weights

    if (!raw_dot) {
        // Unpack/transpose src1_raw into src1_T {d_conv, d_inner_stride}
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_W_PREP, (uint16_t) ir0);
        hvx_ssm_conv_unpack_to_T(src1_raw, src1_T, d_inner_per_hvx, d_inner_stride, d_conv);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_W_PREP, (uint16_t) ir0);
    }

    uint32_t i3       = 0;
    uint32_t tile_off = 0;

    for (uint32_t c = 0; c < n_chunks; ++c) {
        const uint32_t tile_n = MIN(d_inner_tile, d_inner_per_hvx - tile_off);

        if (c >= 2) {
            dma_queue_pop(dma_q);  // writeback of chunk c-2, frees dst_tile[c & 1]
        }
        dma_queue_pop(dma_q);      // fetch chunk c

        float * restrict out = dst_tile[c & 1];

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) i3);
        if (raw_dot) {
            const float * xp = src0_tile_raw[c & 1];
            const float * wp = src1_raw + tile_off * 4;
            hvx_ssm_conv_decode_4(xp, wp, out, tile_n);
        } else {
            const uint32_t tile_stride = hex_round_up(tile_n, VLEN_FP32);
            hvx_ssm_conv_unpack_to_T(src0_tile_raw[c & 1], src0_T, tile_n, tile_stride, d_conv);

            for (uint32_t cb = 0; cb < tile_n; cb += VLEN_FP32) {
                HVX_Vector acc = hvx_vec_splat_f32(0.0f);
                for (uint32_t j = 0; j < d_conv; ++j) {
                    HVX_Vector x = *(const HVX_Vector *)(src0_T + j * tile_stride + cb);
                    HVX_Vector w = *(const HVX_Vector *)(src1_T + j * d_inner_stride + tile_off + cb);
                    acc          = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(x, w));
                }
                *(HVX_Vector *)(out + cb) = Q6_Vsf_equals_Vqf32(acc);
            }
        }
        if (apply_silu) {
            hvx_ssm_conv_silu_vtcm(out, hex_round_up(tile_n, VLEN_FP32) / VLEN_FP32);
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) i3);

        const dma_addr_t dst_ddr        = dst->data + i3 * dst_stride_seq_bytes + (ir0 + tile_off) * sizeof(float);
        const size_t     tile_out_bytes = (size_t) tile_n * sizeof(float);
        dma_queue_push(dma_q, dma_make_data(dst_ddr, (uint8_t *) out),
                       tile_out_bytes, tile_out_bytes, tile_out_bytes, 1);

        if (c + 2 < n_chunks) {
            SSM_CONV_DECODE_PUSH_FETCH(c + 2);
        }

        tile_off += d_inner_tile;
        if (tile_off >= d_inner_per_hvx) {
            tile_off = 0;
            i3++;
        }
    }

    for (uint32_t k = MIN(n_chunks, 2); k > 0; --k) {
        dma_queue_pop(dma_q);  // drain the last writebacks
    }

    #undef SSM_CONV_DECODE_PUSH_FETCH

    FARF(HIGH, "ssm-conv-f32-decode %d/%d: %ux%ux%ux%u (%u:%u) * %ux%ux%ux%u -> %ux%ux%ux%u\n",
         ith, nth, src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3], ir0, ir1,
         src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3], dst->ne[0], dst->ne[1],
         dst->ne[2], dst->ne[3]);
}

// Multi-token prefill worker (n_t > 1)
static void ssm_conv_thread_f32_prefill(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct htp_ssm_conv_context *             scctx   = (struct htp_ssm_conv_context *) data;
    struct htp_ops_context *                  octx    = scctx->octx;
    const struct htp_ssm_conv_kernel_params * kparams = scctx->kparams;

    const struct htp_tensor * restrict src0 = octx->src[0];
    const struct htp_tensor * restrict src1 = octx->src[1];
    const struct htp_tensor * restrict dst  = octx->dst;

    dma_queue * dma_q = th->dma_q;

    const uint32_t d_conv     = kparams->d_conv;
    const uint32_t d_inner    = kparams->d_inner;
    const uint32_t n_t        = kparams->n_t;
    const uint32_t n_s        = kparams->n_s;
    const uint32_t ncs        = src0->ne[0];
    const bool     apply_silu = kparams->silu != 0;

    const uint32_t dr  = scctx->nrows_per_hvx;
    const uint32_t ir0 = scctx->row_start + dr * ith;
    const uint32_t ir1 = MIN(ir0 + dr, scctx->row_start + scctx->nrows);

    if (ir0 >= ir1) {
        return;
    }

    const uint32_t d_inner_per_hvx    = ir1 - ir0;
    const uint32_t d_inner_stride     = hex_round_up(d_inner_per_hvx, VLEN_FP32);
    const uint32_t d_inner_tile       = scctx->d_inner_tile;

    const size_t src0_stride_inner_bytes = src0->nb[1];
    const size_t src0_stride_seq_bytes   = src0->nb[2];
    const size_t dst_stride_token_bytes  = dst->nb[1];
    const size_t dst_stride_seq_bytes    = dst->nb[2];

    uint8_t * src1_spad_base = octx->src1_spad.data + ith * octx->src1_spad.size_per_hvx;
    uint8_t * src0_spad_base = octx->src0_spad.data + ith * octx->src0_spad.size_per_hvx;
    uint8_t * dst_spad_base  = octx->dst_spad.data  + ith * octx->dst_spad.size_per_hvx;

    const size_t weight_bytes    = (size_t) d_inner_per_hvx * d_conv * sizeof(float);
    const size_t weight_raw_size = hex_round_up(weight_bytes, 128);

    float * src1_raw = (float *) src1_spad_base;
    float * src1_T   = (float *) (src1_spad_base + weight_raw_size);

    // src0 spad holds two raw tiles (fetch of tile n+1 overlaps compute of tile n) plus
    // the transposed block. dst spad holds two tiles so a writeback can stay in flight.
    const size_t raw_stride_bytes    = ncs * sizeof(float) + sizeof(float);
    const size_t src0_tile_raw_bytes = hex_round_up(d_inner_tile * raw_stride_bytes, 128);
    const size_t dst_tile_bytes      = hex_round_up(d_inner_tile * n_t * sizeof(float), 128);

    float * src0_tile_raw[2] = { (float *) src0_spad_base, (float *) (src0_spad_base + src0_tile_raw_bytes) };
    float * src0_T           = (float *) (src0_spad_base + 2 * src0_tile_raw_bytes);

    float * dst_tile[2] = { (float *) dst_spad_base, (float *) (dst_spad_base + dst_tile_bytes) };

    struct htp_thread_trace * tr = th->trace;

    const uint32_t n_tiles   = fastdiv(d_inner_per_hvx + d_inner_tile - 1, &kparams->div_d_inner_tile);
    const uint32_t n_chunks  = n_s * n_tiles;
    const size_t   row_bytes = ncs * sizeof(float);

    uint32_t s_fetch        = 0;
    uint32_t tile_off_fetch = 0;

    // Chunk c fetches into src0_tile_raw[c & 1] and writes back from dst_tile[c & 1].
    // Two fetches run ahead, so the queue order is F0 F1 W0 F2 W1 ... and pops follow it.
    #define SSM_CONV_PUSH_FETCH(c)                                                                \
        do {                                                                                      \
            const uint32_t   cur_tile_n = MIN(d_inner_tile, d_inner_per_hvx - tile_off_fetch);    \
            const dma_addr_t fetch_ddr  = src0->data + s_fetch * src0_stride_seq_bytes +          \
                                          (ir0 + tile_off_fetch) * src0_stride_inner_bytes;       \
            dma_queue_push(dma_q,                                                                 \
                           dma_make_data((uint8_t *) src0_tile_raw[(c) & 1], fetch_ddr),          \
                           raw_stride_bytes, src0_stride_inner_bytes, row_bytes, cur_tile_n);     \
            tile_off_fetch += d_inner_tile;                                                       \
            if (tile_off_fetch >= d_inner_per_hvx) {                                              \
                tile_off_fetch = 0;                                                               \
                s_fetch++;                                                                        \
            }                                                                                     \
        } while (0)

    // Queue weights and initial input tiles together so DDR reads overlap
    const dma_addr_t src1_ddr = src1->data + ir0 * d_conv * sizeof(float);
    dma_queue_push(dma_q, dma_make_data((uint8_t *) src1_raw, src1_ddr), weight_bytes, weight_bytes, weight_bytes, 1);

    SSM_CONV_PUSH_FETCH(0);
    if (n_chunks > 1) {
        SSM_CONV_PUSH_FETCH(1);
    }

    dma_queue_pop(dma_q);  // weights

    // Unpack/transpose src1_raw into src1_T {d_conv, d_inner_stride}
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_W_PREP, (uint16_t) ir0);
    hvx_ssm_conv_unpack_to_T(src1_raw, src1_T, d_inner_per_hvx, d_inner_stride, d_conv);
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_W_PREP, (uint16_t) ir0);

    const uint32_t C_TILE = VLEN_FP32;

    // gather offsets: lane r reads channel r of the raw tile block
    const HVX_Vector vv = hvx_vec_gather_offsets_w(raw_stride_bytes);

    uint32_t i3       = 0;
    uint32_t tile_off = 0;

    for (uint32_t c = 0; c < n_chunks; ++c) {
        const uint32_t tile_n = MIN(d_inner_tile, d_inner_per_hvx - tile_off);

        const float * restrict raw = src0_tile_raw[c & 1];
        float * restrict       out = dst_tile[c & 1];

        if (c >= 2) {
            dma_queue_pop(dma_q);  // writeback of chunk c-2, frees dst_tile[c & 1]
        }
        dma_queue_pop(dma_q);      // fetch chunk c

        // Channel block outer, token inner: the taps and the sliding window stay in
        // registers, so a new output row costs one src0_T load.
        const uint32_t dst_tile_stride = hex_round_up(tile_n, C_TILE);

        for (uint32_t cb = 0; cb < tile_n; cb += C_TILE) {
            const uint32_t cb_n = MIN(C_TILE, tile_n - cb);

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_PREP, (uint16_t) tile_off);
            const float * raw_ch = (const float *) ((const uint8_t *) raw + (size_t) cb * raw_stride_bytes);
            hvx_ssm_conv_transpose_block(raw_ch, src0_T, raw_stride_bytes, ncs, cb_n, vv);
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_PREP, (uint16_t) tile_off);

            const float * restrict wp = src1_T + tile_off + cb;
            float * restrict       op = out + cb;

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) tile_off);
            if (d_conv == 4) {
                const HVX_Vector w0 = *(const HVX_Vector *) (wp);
                const HVX_Vector w1 = *(const HVX_Vector *) (wp + d_inner_stride);
                const HVX_Vector w2 = *(const HVX_Vector *) (wp + 2 * d_inner_stride);
                const HVX_Vector w3 = *(const HVX_Vector *) (wp + 3 * d_inner_stride);

                HVX_Vector x0 = *(const HVX_Vector *) (src0_T);
                HVX_Vector x1 = *(const HVX_Vector *) (src0_T + C_TILE);
                HVX_Vector x2 = *(const HVX_Vector *) (src0_T + 2 * C_TILE);

                for (uint32_t t = 0; t < n_t; ++t) {
                    const HVX_Vector x3 = *(const HVX_Vector *) (src0_T + (t + 3) * C_TILE);

                    HVX_Vector a = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x0, w0),
                                                            Q6_Vqf32_vmpy_VsfVsf(x1, w1));
                    HVX_Vector b = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x2, w2),
                                                            Q6_Vqf32_vmpy_VsfVsf(x3, w3));

                    *(HVX_Vector *) (op + t * dst_tile_stride) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(a, b));

                    x0 = x1;
                    x1 = x2;
                    x2 = x3;
                }
            } else {
                for (uint32_t t = 0; t < n_t; ++t) {
                    HVX_Vector acc = hvx_vec_splat_f32(0.0f);
                    for (uint32_t j = 0; j < d_conv; ++j) {
                        HVX_Vector x = *(const HVX_Vector *) (src0_T + (t + j) * C_TILE);
                        HVX_Vector w = *(const HVX_Vector *) (wp + j * d_inner_stride);
                        acc          = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(x, w));
                    }
                    *(HVX_Vector *) (op + t * dst_tile_stride) = Q6_Vsf_equals_Vqf32(acc);
                }
            }
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) tile_off);
        }

        if (apply_silu) {
            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) tile_off);
            hvx_ssm_conv_silu_vtcm(out, n_t * (dst_tile_stride / C_TILE));
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) tile_off);
        }

        // Writeback dst_tile VTCM -> DDR via 2D DMA
        dma_queue_push(dma_q, dma_make_data(dst->data + i3 * dst_stride_seq_bytes + (ir0 + tile_off) * sizeof(float), (uint8_t *) out),
                       dst_stride_token_bytes, dst_tile_stride * sizeof(float), tile_n * sizeof(float), n_t);

        if (c + 2 < n_chunks) {
            SSM_CONV_PUSH_FETCH(c + 2);
        }

        tile_off += d_inner_tile;
        if (tile_off >= d_inner_per_hvx) {
            tile_off = 0;
            i3++;
        }
    }

    for (uint32_t k = MIN(n_chunks, 2); k > 0; --k) {
        dma_queue_pop(dma_q);  // drain the last writebacks
    }

    #undef SSM_CONV_PUSH_FETCH

    FARF(HIGH, "ssm-conv-f32-prefill %d/%d: %ux%ux%ux%u (%u:%u) * %ux%ux%ux%u -> %ux%ux%ux%u\n",
         ith, nth, src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3], ir0, ir1,
         src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3], dst->ne[0], dst->ne[1],
         dst->ne[2], dst->ne[3]);
}

struct htp_ssm_conv_direct_ctx {
    struct htp_ops_context * octx;
    const float * w_T;      // [4][C] in VTCM
    const float * st_T;     // [3][C] in VTCM
    const uint8_t * bnd_vtcm; // (n_hvx - 1) * 3 * row_stride saved boundary rows in VTCM
    uint8_t *     th_vtcm;  // n_hvx * 7 * row_stride
    uint32_t      C;
    uint32_t      n_t;
    uint32_t      silu;
    size_t        row_stride;
};

static void ssm_conv_thread_f32_direct(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const struct htp_ssm_conv_direct_ctx * dctx = (const struct htp_ssm_conv_direct_ctx *) data;
    const struct htp_tensor * src0 = dctx->octx->src[0]; // x_trans: nb[0] = token stride, nb[1] = 4
    const struct htp_tensor * dst  = dctx->octx->dst;    // [C, T]

    const uint32_t C    = dctx->C;
    const uint32_t n_t  = dctx->n_t;
    const bool     silu = dctx->silu != 0;
    const uint32_t n_vecs = C / VLEN_FP32;
    const size_t   row_bytes  = (size_t) C * sizeof(float);
    const size_t   row_stride = dctx->row_stride;
    const size_t   x_tok_stride   = src0->nb[0];
    const size_t   dst_tok_stride = dst->nb[1];

    const uint32_t per = (n_t + nth - 1) / nth;
    const uint32_t t0  = ith * per;
    const uint32_t t1  = MIN(t0 + per, n_t);
    if (t0 >= t1) {
        return;
    }
    const uint32_t nt = t1 - t0;

    uint8_t * base = dctx->th_vtcm + (size_t) ith * 7u * row_stride;
    float * r_buf[5] = {
        (float *) (base + 0 * row_stride),
        (float *) (base + 1 * row_stride),
        (float *) (base + 2 * row_stride),
        (float *) (base + 3 * row_stride),
        (float *) (base + 4 * row_stride),
    };
    float * o_buf[2] = {
        (float *) (base + 5 * row_stride),
        (float *) (base + 6 * row_stride),
    };

    dma_queue * dma_q = th->dma_q;
    struct htp_thread_trace * tr = th->trace;

    // Prime the 3 history rows [t0 - 3, t0 - 2, t0 - 1] from VTCM (state or saved boundary rows)
    for (uint32_t h = 0; h < 3; ++h) {
        if (t0 + h < 3u) {
            const HVX_Vector * src_v = (const HVX_Vector *) (dctx->st_T + (size_t) (t0 + h) * C);
            HVX_Vector * dst_v = (HVX_Vector *) r_buf[h];
            for (uint32_t v = 0; v < n_vecs; ++v) {
                dst_v[v] = src_v[v];
            }
        } else {
            const HVX_Vector * src_v = (const HVX_Vector *) (dctx->bnd_vtcm + (size_t) ((ith - 1u) * 3u + h) * row_stride);
            HVX_Vector * dst_v = (HVX_Vector *) r_buf[h];
            for (uint32_t v = 0; v < n_vecs; ++v) {
                dst_v[v] = src_v[v];
            }
        }
    }

    // Prologue: push dummy writebacks + first 2 input token reads
    if (nt >= 1u) {
        dma_queue_push(dma_q, dma_make_data(dst->data, o_buf[0]), row_bytes, row_stride, row_bytes, 0);
        dma_queue_push(dma_q, dma_make_data(r_buf[3], src0->data + (size_t) t0 * x_tok_stride),
                       row_stride, row_bytes, row_bytes, 1);
    }
    if (nt >= 2u) {
        dma_queue_push(dma_q, dma_make_data(dst->data, o_buf[1]), row_bytes, row_stride, row_bytes, 0);
        dma_queue_push(dma_q, dma_make_data(r_buf[4], src0->data + (size_t) (t0 + 1u) * x_tok_stride),
                       row_stride, row_bytes, row_bytes, 1);
    }

    const HVX_Vector * restrict w0 = (const HVX_Vector *) (dctx->w_T + 0 * (size_t) C);
    const HVX_Vector * restrict w1 = (const HVX_Vector *) (dctx->w_T + 1 * (size_t) C);
    const HVX_Vector * restrict w2 = (const HVX_Vector *) (dctx->w_T + 2 * (size_t) C);
    const HVX_Vector * restrict w3 = (const HVX_Vector *) (dctx->w_T + 3 * (size_t) C);

    uint32_t s0 = 0, s1 = 1, s2 = 2, s3 = 3;
    for (uint32_t s = 0; s < nt; ++s) {
        const uint32_t t = t0 + s;
        const uint32_t ob = s & 1u;

        dma_queue_pop(dma_q); // prev writeback of o_buf[ob]
        dma_queue_pop(dma_q); // input read into r_buf[s3]

        const HVX_Vector * restrict x0 = (const HVX_Vector *) r_buf[s0];
        const HVX_Vector * restrict x1 = (const HVX_Vector *) r_buf[s1];
        const HVX_Vector * restrict x2 = (const HVX_Vector *) r_buf[s2];
        const HVX_Vector * restrict x3 = (const HVX_Vector *) r_buf[s3];
        HVX_Vector * restrict ov = (HVX_Vector *) o_buf[ob];

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) t);
        #pragma unroll(2)
        for (uint32_t v = 0; v < n_vecs; ++v) {
            HVX_Vector a = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x0[v], w0[v]),
                                                    Q6_Vqf32_vmpy_VsfVsf(x1[v], w1[v]));
            HVX_Vector b = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x2[v], w2[v]),
                                                    Q6_Vqf32_vmpy_VsfVsf(x3[v], w3[v]));
            ov[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(a, b));
        }
        if (silu) {
            const HVX_Vector one     = hvx_vec_splat_f32(1.0f);
            const HVX_Vector max_exp = hvx_vec_splat_f32(87.0f);
            const HVX_Vector min_exp = hvx_vec_splat_f32(-87.0f);
            #pragma unroll(4)
            for (uint32_t v = 0; v < n_vecs; ++v) {
                const HVX_Vector xv  = ov[v];
                const HVX_Vector sig = hvx_vec_fast_sigmoid_f32_guard(xv, one, max_exp, min_exp);
                ov[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xv, sig));
            }
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) t);

        dma_queue_push(dma_q, dma_make_data(dst->data + (size_t) t * dst_tok_stride, o_buf[ob]),
                       row_bytes, row_stride, row_bytes, 1);

        if (s + 2u < nt) {
            // r_buf[s0] is now dead and becomes the prefetch target for s + 2
            dma_queue_push(dma_q, dma_make_data(r_buf[s0], src0->data + (size_t) (t + 2u) * x_tok_stride),
                           row_stride, row_bytes, row_bytes, 1);
        }

        s0 = s1;
        s1 = s2;
        s2 = s3;
        s3 = (s3 == 4u) ? 0u : (s3 + 1u);
    }

    dma_queue_flush(dma_q);
}

static int op_ssm_conv_f32_direct(struct htp_ops_context * octx, const struct htp_ssm_conv_kernel_params * kparams) {
    const struct htp_tensor * src0 = octx->src[0]; // x_trans: nb[0] = token stride, nb[1] = 4
    const struct htp_tensor * src1 = octx->src[1]; // conv_kernel [4, C]
    const struct htp_tensor * src2 = octx->src[2]; // state [3, C]

    if (!htp_ops_context_set_n_hvx(octx, kparams->n_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const uint32_t C     = kparams->d_inner;
    const uint32_t n_t   = kparams->n_t;
    const uint32_t n_hvx = octx->n_hvx;

    const size_t w_raw_b    = hex_round_up((size_t) C * 4 * sizeof(float), 128) + 128;
    const size_t w_T_b      = hex_round_up((size_t) 4 * C * sizeof(float), 128);
    const size_t st_raw_b   = hex_round_up((size_t) 3 * C * sizeof(float), 128) + 128;
    const size_t st_T_b     = hex_round_up((size_t) 3 * C * sizeof(float), 128);
    const size_t row_stride = hex_round_up((size_t) C * sizeof(float), 128);
    const size_t bnd_b      = (n_hvx > 1) ? (size_t) (n_hvx - 1) * 3u * row_stride : 0;
    const size_t total_vtcm = w_raw_b + w_T_b + st_raw_b + st_T_b + bnd_b + (size_t) n_hvx * 7u * row_stride;

    if (total_vtcm > octx->ctx->vtcm_size) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    uint8_t * base    = (uint8_t *) octx->ctx->vtcm_base;
    float * w_raw     = (float *) base;
    float * w_T       = (float *) (base + w_raw_b);
    float * st_raw    = (float *) (base + w_raw_b + w_T_b);
    float * st_T      = (float *) (base + w_raw_b + w_T_b + st_raw_b);
    uint8_t * bnd_vtcm = base + w_raw_b + w_T_b + st_raw_b + st_T_b;
    uint8_t * th_vtcm  = bnd_vtcm + bnd_b;

    dma_queue * dma0 = octx->ctx->dma[0];
    const size_t w_bytes  = (size_t) C * 4 * sizeof(float);
    const size_t st_bytes = (size_t) C * 3 * sizeof(float);
    const size_t row_bytes = (size_t) C * sizeof(float);
    const size_t x_tok_stride = src0->nb[0];
    dma_queue_push(dma0, dma_make_data((uint8_t *) w_raw,  src1->data), w_bytes,  w_bytes,  w_bytes,  1);
    dma_queue_push(dma0, dma_make_data((uint8_t *) st_raw, src2->data), st_bytes, st_bytes, st_bytes, 1);

    // Pre-fetch cross-thread boundary rows into VTCM before any thread starts writing dst (safe for in-place dst==src0)
    const uint32_t per = (n_t + n_hvx - 1) / n_hvx;
    for (uint32_t ith = 1; ith < n_hvx; ++ith) {
        const uint32_t t0 = ith * per;
        if (t0 >= n_t) {
            break;
        }
        for (uint32_t h = 0; h < 3u; ++h) {
            if (t0 + h >= 3u) {
                const uint32_t hist_t = t0 + h - 3u;
                uint8_t * bdst = bnd_vtcm + (size_t) ((ith - 1u) * 3u + h) * row_stride;
                dma_queue_push(dma0, dma_make_data(bdst, src0->data + (size_t) hist_t * x_tok_stride),
                               row_stride, row_bytes, row_bytes, 1);
            }
        }
    }
    dma_queue_flush(dma0);

    hvx_ssm_conv_unpack_to_T_4(w_raw, w_T, C, C);
    hvx_ssm_conv_unpack_to_T_gen(st_raw, st_T, C, C, 3);

    struct htp_ssm_conv_direct_ctx dctx = {
        .octx       = octx,
        .w_T        = w_T,
        .st_T       = st_T,
        .bnd_vtcm   = bnd_vtcm,
        .th_vtcm    = th_vtcm,
        .C          = C,
        .n_t        = n_t,
        .silu       = kparams->silu,
        .row_stride = row_stride,
    };

    work_queue_run(octx->ctx->hvx_queue, ssm_conv_thread_f32_direct, &dctx, n_hvx);
    return HTP_STATUS_OK;
}

struct htp_ssm_conv_direct_snap_ctx {
    struct htp_ops_context * octx;
    uint8_t * vtcm_base;
    size_t    th_stride;
    size_t    w_raw_b;
    size_t    w_T_b;
    size_t    st_raw_b;
    size_t    seq_row_b;
    size_t    dst_b;
    size_t    snap_b;
    uint32_t  C;
    uint32_t  c_per_hvx;
    uint32_t  n_t;
    uint32_t  silu;
    uint32_t  snap_slots;
    uint32_t  snap_stride;
};

// Channel-parallel fused CONCAT + SSM_CONV (+ SiLU) + rollback snapshots for decode (2 <= n_t <= 15, d_conv == 4).
static void ssm_conv_thread_f32_direct_snap(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    const struct htp_ssm_conv_direct_snap_ctx * dctx = (const struct htp_ssm_conv_direct_snap_ctx *) data;
    const struct htp_tensor * src0     = dctx->octx->src[0]; // x_trans: [n_t, C], nb[0]=x_tok_stride, nb[1]=4
    const struct htp_tensor * src1     = dctx->octx->src[1]; // conv_kernel: [4, C]
    const struct htp_tensor * src2     = dctx->octx->src[2]; // state: [3, C]
    const struct htp_tensor * dst      = dctx->octx->dst;    // conv_output(_silu): [C, n_t]
    const struct htp_tensor * dst_snap = dctx->octx->dsts[1];

    const uint32_t C     = dctx->C;
    const uint32_t c0    = ith * dctx->c_per_hvx;
    const uint32_t c1    = MIN(c0 + dctx->c_per_hvx, C);
    if (c0 >= c1) {
        return;
    }
    const uint32_t cn     = c1 - c0; // multiple of VLEN_FP32 (32)
    const uint32_t n_vecs = cn / VLEN_FP32;
    const uint32_t n_t    = dctx->n_t;
    const bool     silu   = dctx->silu != 0;

    uint8_t * base    = dctx->vtcm_base + (size_t) ith * dctx->th_stride;
    float *   w_raw   = (float *) base;
    float *   w_T     = (float *) (base + dctx->w_raw_b);
    float *   st_raw  = (float *) (base + dctx->w_raw_b + dctx->w_T_b);
    uint8_t * seq_T   = base + dctx->w_raw_b + dctx->w_T_b + dctx->st_raw_b;
    uint8_t * dst_buf = seq_T + (size_t) (3u + n_t) * dctx->seq_row_b;
    uint8_t * snap_buf[2] = {
        dst_buf + dctx->dst_b,
        dst_buf + dctx->dst_b + dctx->snap_b,
    };

    const size_t seq_row_b  = dctx->seq_row_b;
    const size_t w_bytes    = (size_t) cn * 4u * sizeof(float);
    const size_t st_bytes   = (size_t) cn * 3u * sizeof(float);
    const size_t row_bytes  = (size_t) cn * sizeof(float);

    dma_queue * dma_q = th->dma_q;
    struct htp_thread_trace * tr = th->trace;

    // 1. Queue all 3 input DMAs together so DDR reads pipeline in parallel
    dma_queue_push(dma_q, dma_make_data((uint8_t *) w_raw, src1->data + (size_t) c0 * 4u * sizeof(float)),
                   w_bytes, w_bytes, w_bytes, 1);
    dma_queue_push(dma_q, dma_make_data((uint8_t *) st_raw, src2->data + (size_t) c0 * 3u * sizeof(float)),
                   st_bytes, st_bytes, st_bytes, 1);
    dma_queue_push(dma_q, dma_make_data(seq_T + 3u * seq_row_b, src0->data + (size_t) c0 * sizeof(float)),
                   seq_row_b, src0->nb[0], row_bytes, n_t);

    // 2. Pop kernel weights and unpack [4, cn] -> w_T[4][cn]
    dma_queue_pop(dma_q);
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_W_PREP, (uint16_t) c0);
    hvx_ssm_conv_unpack_to_T_4(w_raw, w_T, cn, cn);
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_W_PREP, (uint16_t) c0);

    // 3. Pop conv state [3, cn] and gather-unpack into seq_T[0..2]
    dma_queue_pop(dma_q);
    const HVX_Vector v_off0 = hvx_vec_gather_offsets_w(3u * sizeof(float));
    const HVX_Vector v_off1 = Q6_Vw_vadd_VwVw(v_off0, Q6_V_vsplat_R(4));
    const HVX_Vector v_off2 = Q6_Vw_vadd_VwVw(v_off0, Q6_V_vsplat_R(8));
    const uint32_t   mu3    = 32u * 3u * sizeof(float) - 1u;

    HVX_Vector * seq0 = (HVX_Vector *) (seq_T + 0u * seq_row_b);
    HVX_Vector * seq1 = (HVX_Vector *) (seq_T + 1u * seq_row_b);
    HVX_Vector * seq2 = (HVX_Vector *) (seq_T + 2u * seq_row_b);
    for (uint32_t v = 0; v < n_vecs; ++v) {
        const size_t bsrc = (size_t) ((const uint8_t *) st_raw + (size_t) v * 32u * 3u * sizeof(float));
        Q6_vgather_ARMVw(&seq0[v], bsrc, mu3, v_off0);
        Q6_vgather_ARMVw(&seq1[v], bsrc, mu3, v_off1);
        Q6_vgather_ARMVw(&seq2[v], bsrc, mu3, v_off2);
    }
    hvx_gather_sync(seq2);

    // 4. Pop x rows [n_t, cn] already landed in seq_T[3 .. 3+n_t-1]
    dma_queue_pop(dma_q);

    // 5. Compute all n_t conv (+ SiLU) output rows in VTCM
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) c0);
    const HVX_Vector * restrict w0 = (const HVX_Vector *) (w_T + 0u * (size_t) cn);
    const HVX_Vector * restrict w1 = (const HVX_Vector *) (w_T + 1u * (size_t) cn);
    const HVX_Vector * restrict w2 = (const HVX_Vector *) (w_T + 2u * (size_t) cn);
    const HVX_Vector * restrict w3 = (const HVX_Vector *) (w_T + 3u * (size_t) cn);

    for (uint32_t t = 0; t < n_t; ++t) {
        const HVX_Vector * restrict x0 = (const HVX_Vector *) (seq_T + (size_t) (t + 0u) * seq_row_b);
        const HVX_Vector * restrict x1 = (const HVX_Vector *) (seq_T + (size_t) (t + 1u) * seq_row_b);
        const HVX_Vector * restrict x2 = (const HVX_Vector *) (seq_T + (size_t) (t + 2u) * seq_row_b);
        const HVX_Vector * restrict x3 = (const HVX_Vector *) (seq_T + (size_t) (t + 3u) * seq_row_b);
        HVX_Vector * restrict       ov = (HVX_Vector *) (dst_buf + (size_t) t * seq_row_b);

        #pragma unroll(2)
        for (uint32_t v = 0; v < n_vecs; ++v) {
            HVX_Vector a = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x0[v], w0[v]),
                                                    Q6_Vqf32_vmpy_VsfVsf(x1[v], w1[v]));
            HVX_Vector b = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x2[v], w2[v]),
                                                    Q6_Vqf32_vmpy_VsfVsf(x3[v], w3[v]));
            ov[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(a, b));
        }
        if (silu) {
            const HVX_Vector one     = hvx_vec_splat_f32(1.0f);
            const HVX_Vector max_exp = hvx_vec_splat_f32(87.0f);
            const HVX_Vector min_exp = hvx_vec_splat_f32(-87.0f);
            #pragma unroll(4)
            for (uint32_t v = 0; v < n_vecs; ++v) {
                const HVX_Vector xv  = ov[v];
                const HVX_Vector sig = hvx_vec_fast_sigmoid_f32_guard(xv, one, max_exp, min_exp);
                ov[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xv, sig));
            }
        }
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) c0);

    // 6. Push 2D DMA for dst output [cn, n_t]
    dma_queue_push(dma_q, dma_make_data(dst->data + (size_t) c0 * sizeof(float), dst_buf),
                   dst->nb[1], seq_row_b, row_bytes, n_t);

    // 7. Pack & async-DMA all rollback snapshots into dst_snap (double-buffered)
    const uint32_t snap_slots  = dctx->snap_slots;
    const size_t   snap_stride = dctx->snap_stride;
    for (uint32_t s_slot = 0; s_slot < snap_slots; ++s_slot) {
        if (s_slot >= 2u) {
            dma_queue_pop(dma_q); // frees snap_buf[s_slot & 1]
        }
        uint8_t * sbuf = snap_buf[s_slot & 1u];
        const uint32_t s_idx = n_t - s_slot;
        const HVX_Vector * r0 = (const HVX_Vector *) (seq_T + (size_t) (s_idx + 0u) * seq_row_b);
        const HVX_Vector * r1 = (const HVX_Vector *) (seq_T + (size_t) (s_idx + 1u) * seq_row_b);
        const HVX_Vector * r2 = (const HVX_Vector *) (seq_T + (size_t) (s_idx + 2u) * seq_row_b);

        for (uint32_t v = 0; v < n_vecs; ++v) {
            const size_t bdst = (size_t) (sbuf + (size_t) v * 32u * 3u * sizeof(float));
            Q6_vscatter_RMVwV(bdst, mu3, v_off0, r0[v]);
            Q6_vscatter_RMVwV(bdst, mu3, v_off1, r1[v]);
            Q6_vscatter_RMVwV(bdst, mu3, v_off2, r2[v]);
        }
        hvx_gather_sync(sbuf);

        const dma_addr_t snap_ddr = dst_snap->data + (size_t) s_slot * snap_stride + (size_t) c0 * 3u * sizeof(float);
        dma_queue_push(dma_q, dma_make_data(snap_ddr, sbuf), st_bytes, st_bytes, st_bytes, 1);

        if (s_slot == 1u) {
            dma_queue_pop(dma_q); // drain dst writeback so subsequent pops correspond to snap_buf[s_slot & 1]
        }
    }

    dma_queue_flush(dma_q);
}

static int op_ssm_conv_f32_direct_snap(struct htp_ops_context * octx, const struct htp_ssm_conv_kernel_params * kparams) {
    if (!octx->src[2] || !octx->dsts[1]) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    if (!htp_ops_context_set_n_hvx(octx, kparams->n_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const uint32_t C         = kparams->d_inner;
    const uint32_t n_t       = kparams->n_t;
    const uint32_t n_hvx     = octx->n_hvx;
    const uint32_t c_per_hvx = hex_round_up((C + n_hvx - 1u) / n_hvx, VLEN_FP32);

    const size_t w_raw_b    = hex_round_up((size_t) c_per_hvx * 4u * sizeof(float), 128) + 128;
    const size_t w_T_b      = hex_round_up((size_t) 4u * c_per_hvx * sizeof(float), 128);
    const size_t st_raw_b   = hex_round_up((size_t) c_per_hvx * 3u * sizeof(float), 128) + 128;
    const size_t seq_row_b  = hex_round_up((size_t) c_per_hvx * sizeof(float), 128);
    const size_t seq_T_b    = (size_t) (3u + n_t) * seq_row_b;
    const size_t dst_b      = (size_t) n_t * seq_row_b;
    const size_t snap_b     = hex_round_up((size_t) c_per_hvx * 3u * sizeof(float), 128);
    const size_t th_stride  = w_raw_b + w_T_b + st_raw_b + seq_T_b + dst_b + 2u * snap_b;
    const size_t total_vtcm = (size_t) n_hvx * th_stride;

    if (total_vtcm > octx->ctx->vtcm_size) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    struct htp_ssm_conv_direct_snap_ctx dctx = {
        .octx        = octx,
        .vtcm_base   = (uint8_t *) octx->ctx->vtcm_base,
        .th_stride   = th_stride,
        .w_raw_b     = w_raw_b,
        .w_T_b       = w_T_b,
        .st_raw_b    = st_raw_b,
        .seq_row_b   = seq_row_b,
        .dst_b       = dst_b,
        .snap_b      = snap_b,
        .C           = C,
        .c_per_hvx   = c_per_hvx,
        .n_t         = n_t,
        .silu        = kparams->silu,
        .snap_slots  = kparams->snap_slots,
        .snap_stride = kparams->snap_stride,
    };

    work_queue_run(octx->ctx->hvx_queue, ssm_conv_thread_f32_direct_snap, &dctx, n_hvx);
    return HTP_STATUS_OK;
}

int op_ssm_conv_f32(struct htp_ops_context * octx) {
    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * src1 = octx->src[1];
    const struct htp_tensor * dst  = octx->dst;

    const struct htp_ssm_conv_kernel_params * kparams = (const struct htp_ssm_conv_kernel_params *) octx->kernel_params;

    if (kparams->direct == 2u) {
        return op_ssm_conv_f32_direct_snap(octx, kparams);
    }
    if (kparams->direct) {
        return op_ssm_conv_f32_direct(octx, kparams);
    }

    if (!htp_ops_context_set_n_hvx(octx, kparams->n_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    uint32_t row_start = 0;
    uint32_t nrows     = kparams->d_inner;

    if (octx->ctx->mdev.count > 1) {
        const uint32_t elems_per_chunk = VLEN_FP32;
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(
            kparams->d_inner,
            htp_tensor_mdev_data_aligned(dst) ? elems_per_chunk : 0,
            octx->ctx->mdev.idx,
            octx->ctx->mdev.count,
            &octx->ctx->mdev.count_div
        );
        row_start = range.start;
        nrows     = range.count;
    }

    if (nrows == 0) {
        return HTP_STATUS_OK;
    }

    if (kparams->vtcm_size > octx->ctx->vtcm_size) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    const uint32_t n_hvx           = octx->n_hvx;
    const uint32_t raw_rpt         = fastdiv(nrows + n_hvx - 1, &octx->n_hvx_div);
    const uint32_t d_inner_per_hvx = hex_round_up(raw_rpt, VLEN_FP32);

    struct htp_ssm_conv_vtcm_layout L;
    htp_ssm_conv_vtcm_layout_build(&L, d_inner_per_hvx, kparams->d_conv, kparams->n_t, kparams->d_inner_tile, n_hvx);

    uint8_t * const base = (uint8_t *) octx->ctx->vtcm_base;

    octx->src0_spad.size_per_hvx = L.src0_bytes_per_hvx;
    octx->src1_spad.size_per_hvx = L.src1_bytes_per_hvx;
    octx->dst_spad.size_per_hvx  = L.dst_bytes_per_hvx;

    octx->src0_spad.size = L.src0_bytes;
    octx->src1_spad.size = L.src1_bytes;
    octx->dst_spad.size  = L.dst_bytes;

    octx->src0_spad.data = VTCM_LAYOUT_PTR(uint8_t, base, L.off_src0);
    octx->src1_spad.data = VTCM_LAYOUT_PTR(uint8_t, base, L.off_src1);
    octx->dst_spad.data  = VTCM_LAYOUT_PTR(uint8_t, base, L.off_dst);
    octx->src0_spad.src  = NULL;
    octx->src1_spad.src  = NULL;
    octx->dst_spad.src   = NULL;

    struct htp_ssm_conv_context scctx = {
        .octx             = octx,
        .kparams          = kparams,
        .nrows_per_hvx    = d_inner_per_hvx,
        .d_inner_tile     = kparams->d_inner_tile,
        .row_start        = row_start,
        .nrows            = nrows,
    };

    FARF(HIGH, "ssm-conv-f32: (%ux%ux%ux%u) x (%ux%ux%ux%u) -> (%ux%ux%ux%u) : mode %s\n",
         src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3],
         src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3],
         dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3],
         kparams->n_t == 1 ? "decode" : "prefill");

    if (kparams->n_t == 1) {
        work_queue_run(octx->ctx->hvx_queue, ssm_conv_thread_f32_decode, &scctx, n_hvx);
    } else {
        work_queue_run(octx->ctx->hvx_queue, ssm_conv_thread_f32_prefill, &scctx, n_hvx);
    }

    return HTP_STATUS_OK;
}

int op_ssm_conv(struct htp_ops_context * octx) {
    const struct htp_tensor * dst = octx->dst;

    switch (dst->type) {
        case HTP_TYPE_F32:
            return op_ssm_conv_f32(octx);
        default:
            return HTP_STATUS_NO_SUPPORT;
    }
}
