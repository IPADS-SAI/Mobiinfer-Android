#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-but-set-variable"

#include <HAP_farf.h>
#include <string.h>

#include "dma-queue.h"
#include "hex-profile.h"
#include "hvx-utils.h"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "htp-ctx.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "causal-conv1d-ops.h"
#include "work-queue.h"

struct htp_causal_conv1d_context {
    struct htp_ops_context * octx;
    const struct htp_causal_conv1d_kernel_params * kparams;
    dma_addr_t data_src0;
    dma_addr_t data_src1;
    dma_addr_t data_dst;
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

// HVX deinterleave for kernel == 4: channel-major raw VTCM -> tap-major T VTCM
static inline void hvx_causal_conv1d_unpack_to_T_4(const float * raw, float * T, uint32_t channels, uint32_t row_stride_floats) {
    for (uint32_t cb = 0; cb < channels; cb += VLEN_FP32) {
        HVX_Vector v0 = *(const HVX_Vector *)(raw + (cb + 0) * 4);
        HVX_Vector v1 = *(const HVX_Vector *)(raw + (cb + 8) * 4);
        HVX_Vector v2 = *(const HVX_Vector *)(raw + (cb + 16) * 4);
        HVX_Vector v3 = *(const HVX_Vector *)(raw + (cb + 24) * 4);

        HVX_VectorPair p01 = Q6_W_vdeal_VVR(v1, v0, -4);
        HVX_VectorPair p23 = Q6_W_vdeal_VVR(v3, v2, -4);

        HVX_VectorPair p_w02 = Q6_W_vdeal_VVR(Q6_V_lo_W(p23), Q6_V_lo_W(p01), -4);
        HVX_VectorPair p_w13 = Q6_W_vdeal_VVR(Q6_V_hi_W(p23), Q6_V_hi_W(p01), -4);

        *(HVX_Vector *)(T + 0 * row_stride_floats + cb) = Q6_V_lo_W(p_w02);
        *(HVX_Vector *)(T + 1 * row_stride_floats + cb) = Q6_V_lo_W(p_w13);
        *(HVX_Vector *)(T + 2 * row_stride_floats + cb) = Q6_V_hi_W(p_w02);
        *(HVX_Vector *)(T + 3 * row_stride_floats + cb) = Q6_V_hi_W(p_w13);
    }
}

// HVX transpose for general kernel <= 32: channel-major raw VTCM -> tap-major T VTCM
static inline void hvx_causal_conv1d_unpack_to_T_gen(const float * raw, float * T,
                                                     uint32_t channels, uint32_t row_stride_floats,
                                                     uint32_t kernel) {
    uint32_t __attribute__((aligned(VLEN))) mask_buf[VLEN_FP32] = { 0 };
    for (uint32_t j = 0; j < kernel; ++j) {
        mask_buf[j] = 0xFFFFFFFF;
    }
    const HVX_Vector mask = *(const HVX_Vector *) mask_buf;

    for (uint32_t cb = 0; cb < channels; cb += VLEN_FP32) {
        const uint32_t cb_n = MIN(VLEN_FP32, channels - cb);
        HVX_Vector sub[32];
        for (uint32_t r = 0; r < cb_n; ++r) {
            const float * ch_ptr = raw + (cb + r) * kernel;
            sub[r] = Q6_V_vand_VV(*(const HVX_UVector *) ch_ptr, mask);
        }
        for (uint32_t r = cb_n; r < 32; ++r) {
            sub[r] = hvx_vec_splat_f32(0.0f);
        }

        hvx_transpose_32x32_f32(sub);

        for (uint32_t j = 0; j < kernel; ++j) {
            *(HVX_Vector *)(T + j * row_stride_floats + cb) = sub[j];
        }
    }
}

static inline void hvx_causal_conv1d_unpack_to_T(const float * raw, float * T,
                                                 uint32_t channels, uint32_t row_stride_floats,
                                                 uint32_t kernel) {
    if (kernel == 4 && (channels % VLEN_FP32 == 0)) {
        hvx_causal_conv1d_unpack_to_T_4(raw, T, channels, row_stride_floats);
    } else {
        hvx_causal_conv1d_unpack_to_T_gen(raw, T, channels, row_stride_floats, kernel);
    }
}

static void causal_conv1d_thread(unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    const struct htp_causal_conv1d_context * rctx = (const struct htp_causal_conv1d_context *) data;
    struct htp_ops_context * octx = rctx->octx;
    const struct htp_causal_conv1d_kernel_params * kp = rctx->kparams;

    uint32_t chunk_start = 0;
    uint32_t chunk_count = 0;
    htp_causal_conv1d_chunk_range(kp->n_chunks, kp->n_threads, ith, &chunk_start, &chunk_count);
    if (chunk_count == 0) {
        return;
    }

    dma_queue * dma_q = octx->ctx->dma[ith];

    const uint32_t conv_dim   = kp->conv_dim;
    const uint32_t n_tokens   = kp->n_tokens;
    const uint32_t kernel     = kp->kernel;
    const uint32_t row_spad   = kp->row_spad;
    const uint32_t tile       = kp->tok_tile ? kp->tok_tile : 1;
    const uint32_t c0         = chunk_start * HTP_CAUSAL_CONV1D_VECTOR_FLOATS;
    const uint32_t alloc_ch   = chunk_count * HTP_CAUSAL_CONV1D_VECTOR_FLOATS;
    const uint32_t chan_count = MIN(conv_dim - c0, alloc_ch);
    const bool     silu       = kp->silu != 0;

    struct htp_causal_conv1d_vtcm_layout layout;
    htp_causal_conv1d_vtcm_layout_build(kp, &layout);

    uint8_t * const tbase     = (uint8_t *) octx->ctx->vtcm_base + (size_t) ith * kp->vtcm_per_thread;
    uint8_t * const w_raw     = tbase + layout.w_raw;
    uint8_t * const w_taps    = tbase + layout.w_taps;
    uint8_t * const src_stage = tbase + layout.src_stage;
    uint8_t * const out_stage = tbase + layout.out_stage;
    uint8_t * const scratch   = tbase + layout.scratch;

    // Weights are contiguous [kernel, conv_dim] channel-major in DDR. The
    // thread's channel slice starts at channel c0; one 1D DMA brings in
    // ceildiv(chan_count, ...) bytes, then taps are deinterleaved in VTCM.
    const size_t weight_bytes = (size_t) chan_count * kernel * sizeof(float);
    dma_queue_push(dma_q,
                   dma_make_data(w_raw, rctx->data_src1 + (dma_addr_t) c0 * kernel * sizeof(float)),
                   weight_bytes, weight_bytes, weight_bytes, 1);
    dma_queue_pop(dma_q);

    hvx_causal_conv1d_unpack_to_T((const float *) w_raw, (float *) w_taps,
                                  alloc_ch, row_spad / sizeof(float), kernel);

    for (uint32_t t0 = 0; t0 < n_tokens; t0 += tile) {
        const uint32_t cur_tile   = MIN(tile, n_tokens - t0);
        const uint32_t row_start  = (t0 >= kernel - 1) ? t0 - (kernel - 1) : 0;
        const uint32_t nrows_read = (t0 + cur_tile) - row_start;

        // Stage this thread's channel slice for the source tokens needed by
        // the tile. Rows are padded to row_spad in VTCM so every vector load
        // and epilogue call is 128B aligned.
        dma_queue_push(dma_q,
                       dma_make_data(src_stage,
                                     rctx->data_src0 + (dma_addr_t) row_start * kp->src_tok_stride +
                                         (dma_addr_t) c0 * sizeof(float)),
                       (size_t) row_spad, (size_t) kp->src_tok_stride,
                       (size_t) chan_count * sizeof(float), nrows_read);
        dma_queue_pop(dma_q);

        for (uint32_t tt = 0; tt < cur_tile; ++tt) {
            const uint32_t t = t0 + tt;
            uint8_t * const out_row = out_stage + (size_t) tt * row_spad;
            uint8_t * const conv_row = silu ? scratch : out_row;

            for (uint32_t j = 0; j < chunk_count; ++j) {
                const uint8_t * const w_chunk = w_taps + (size_t) j * HTP_CAUSAL_CONV1D_VECTOR_BYTES;
                const uint8_t * const x_chunk = src_stage + (size_t) j * HTP_CAUSAL_CONV1D_VECTOR_BYTES;
                HVX_Vector acc;

                for (uint32_t k = 0; k < kernel; ++k) {
                    const HVX_Vector wv =
                        *(const HVX_Vector *) (w_chunk + (size_t) k * row_spad);
                    const int64_t ts = (int64_t) t - (int64_t) (kernel - 1) + (int64_t) k;
                    const HVX_Vector xv = (ts < 0)
                        ? hvx_vec_splat_f32(0.0f)
                        : *(const HVX_Vector *) (x_chunk + (size_t) ((uint32_t) ts - row_start) * row_spad);
                    const HVX_Vector prod = hvx_vec_mul_f32_f32(xv, wv);
                    acc = (k == 0) ? prod : hvx_vec_add_f32_f32(acc, prod);
                }

                *(HVX_Vector *) (conv_row + (size_t) j * HTP_CAUSAL_CONV1D_VECTOR_BYTES) = acc;
            }

            if (silu) {
                hvx_sigmoid_f32_aa(out_row, conv_row, chan_count);
                hvx_mul_f32_aaa(out_row, conv_row, out_row, chan_count);
            }
        }

        // Write the tile's output rows (valid channels only) back to DDR.
        dma_queue_push(dma_q,
                       dma_make_data(rctx->data_dst + (dma_addr_t) t0 * conv_dim * sizeof(float) +
                                         (dma_addr_t) c0 * sizeof(float),
                                     out_stage),
                       (size_t) conv_dim * sizeof(float), (size_t) row_spad,
                       (size_t) chan_count * sizeof(float), cur_tile);
        dma_queue_pop(dma_q);
    }
}

int op_causal_conv1d(struct htp_ops_context * octx) {
    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * src1 = octx->src[1];
    const struct htp_tensor * dst  = octx->dst;

    if (src0->type != HTP_TYPE_F32 || src1->type != HTP_TYPE_F32 || dst->type != HTP_TYPE_F32) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const struct htp_causal_conv1d_kernel_params * kparams =
        (const struct htp_causal_conv1d_kernel_params *) octx->kernel_params;

    if (kparams->conv_dim == 0 || kparams->n_tokens == 0 ||
        kparams->kernel == 0 || kparams->kernel > HTP_CAUSAL_CONV1D_MAX_KERNEL ||
        kparams->n_threads == 0 || kparams->tok_tile == 0 ||
        kparams->tok_tile > HTP_CAUSAL_CONV1D_MAX_TOK_TILE) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    if (!htp_ops_context_set_n_threads(octx, kparams->n_threads)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    if (octx->ctx->vtcm_size < (size_t) kparams->vtcm_bytes ||
        (size_t) kparams->vtcm_per_thread * kparams->n_threads > octx->ctx->vtcm_size) {
        FARF(ERROR, "causal-conv1d : VTCM %zu < needed %u\n", octx->ctx->vtcm_size, kparams->vtcm_bytes);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    struct htp_causal_conv1d_context rctx = {
        .octx       = octx,
        .kparams    = kparams,
        .data_src0  = (dma_addr_t) src0->data,
        .data_src1  = (dma_addr_t) src1->data,
        .data_dst   = (dma_addr_t) dst->data,
    };

    work_queue_run(octx->ctx->work_queue, causal_conv1d_thread, &rctx, octx->n_threads);

    octx->status = HTP_STATUS_OK;
    return HTP_STATUS_OK;
}
