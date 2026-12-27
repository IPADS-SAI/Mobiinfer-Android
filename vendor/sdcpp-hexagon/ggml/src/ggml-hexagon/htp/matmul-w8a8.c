// nightmare (dit/115): the W8A8 INT8 HMX 2D matmul driver for this fork.
//
// Derived from llama.cpp ggml/src/ggml-hexagon/htp/matmul-hmx-w8a8.c at commit 6790357d4f
// (https://github.com/ggml-org/llama.cpp), MIT License, Copyright (c) 2023-2026 The ggml authors.
// The kernels (activation quantizer, weight requantizer, HMX core, output epilogue) are upstream's, unchanged, in
// hmx-mm-w8a8-kernels.h. What is ours: the loop below runs them on this fork's older infrastructure (work queue,
// HMX queue, per-thread DMA queues, DDR pointers instead of upstream's dma pipelines), and our repacked weight tiles
// are converted in VTCM to the byte order upstream's tiles have before they are requantized.
//
// Why: Snapdragon 8s Gen 3 / 8s Gen 4 (Hexagon v73 builds) compute fp16 HMX wrong (zeros), so the DiT runs with HMX
// off on HVX, 25x slower. Their 8-bit HMX is the way back to the matrix unit (docs/ENGINE-PERF.md section 5).

#pragma clang diagnostic ignored "-Wunused-function"

#include <HAP_farf.h>
#include <HAP_perf.h>

#include <math.h>
#include <string.h>

#include "hvx-utils.h"
#include "hvx-arith.h"
#include "hmx-utils.h"
#include "hmx-queue.h"
#include "htp-ctx.h"
#include "htp-ops.h"
#include "matmul-ops.h"

#if __HVX_ARCH__ >= 73

#include "hmx-w8a8-compat.h"
#include "hmx-mm-w8a8-kernels.h"

// --- our tiles -> upstream's weight.b byte order, in place, per tile ---
//
// Q4_0 (ours): byte cp*32 + row = q[row][2cp] | q[row][2cp+1] << 4, 16 column pairs, scales (f16 per row) at +512.
// Upstream: vector b (128 B), byte row*4 + j = q[row][8b+j] | q[row][8b+4+j] << 4, scales at +512. Our vector v holds
// k 8v..8v+7, so it maps to upstream's vector v.
static inline void nm_w8a8_fix_q4_0_tile(uint8_t * restrict tile) {
    const HVX_Vector m0f = Q6_Vb_vsplat_R(0x0F);
    #pragma unroll
    for (int v = 0; v < 4; ++v) {
        HVX_Vector     V = ((HVX_Vector *) tile)[v];
        HVX_Vector     L = Q6_V_vand_VV(V, m0f);          // k = 2cp
        HVX_Vector     H = Q6_Vub_vlsr_VubR(V, 4);        // k = 2cp + 1
        HVX_VectorPair W = Q6_W_vshuff_VVR(H, L, -1);     // per row: (k 2cp, 2cp+1); lo = cp 4v, 4v+1, hi = 4v+2, 4v+3
        HVX_Vector     A = Q6_Vh_vshuff_Vh(Q6_V_lo_W(W)); // per row: k 8v .. 8v+3
        HVX_Vector     B = Q6_Vh_vshuff_Vh(Q6_V_hi_W(W)); // per row: k 8v+4 .. 8v+7
        ((HVX_Vector *) tile)[v] = Q6_V_vor_VV(A, Q6_Vh_vasl_VhR(B, 4));
    }
}

// Q8_0 (ours): byte cp*64 + 2*row + {0,1} = q[row][2cp + {0,1}], scales at +1024.
// Upstream: vector b, byte row*4 + j = q[row][4b+j]. Our vector v = column pairs 2v, 2v+1: one halfword shuffle.
static inline void nm_w8a8_fix_q8_0_tile(uint8_t * restrict tile) {
    #pragma unroll
    for (int v = 0; v < 8; ++v) {
        ((HVX_Vector *) tile)[v] = Q6_Vh_vshuff_Vh(((HVX_Vector *) tile)[v]);
    }
}

// F8_E4M3 (ours, the fp8 HMX layout): byte g*128 + row*4 + b holds k 4g + {0,2,1,3}[b]. Upstream: k 4g + b.
static inline void nm_w8a8_fix_f8_tile(uint8_t * restrict tile) {
    const HVX_Vector keep = Q6_V_vsplat_R(0xff0000ff);
    const HVX_Vector b1   = Q6_V_vsplat_R(0x0000ff00);
    const HVX_Vector b2   = Q6_V_vsplat_R(0x00ff0000);
    #pragma unroll
    for (int v = 0; v < 8; ++v) {
        HVX_Vector V = ((HVX_Vector *) tile)[v];
        HVX_Vector r = Q6_V_vand_VV(V, keep);
        r = Q6_V_vor_VV(r, Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(V, 8), b1));
        r = Q6_V_vor_VV(r, Q6_V_vand_VV(Q6_Vw_vasl_VwR(V, 8), b2));
        ((HVX_Vector *) tile)[v] = r;
    }
}

static inline void nm_w8a8_fix_tiles(int wtype, uint8_t * base, uint32_t n_tiles, uint32_t stride) {
    switch (wtype) {
        case HTP_TYPE_Q4_0:
            for (uint32_t t = 0; t < n_tiles; ++t) { nm_w8a8_fix_q4_0_tile(base + (size_t) t * stride); }
            break;
        case HTP_TYPE_Q8_0:
            for (uint32_t t = 0; t < n_tiles; ++t) { nm_w8a8_fix_q8_0_tile(base + (size_t) t * stride); }
            break;
        case HTP_TYPE_F8_E4M3:
            for (uint32_t t = 0; t < n_tiles; ++t) { nm_w8a8_fix_f8_tile(base + (size_t) t * stride); }
            break;
        default:
            break;
    }
}

// --- weight requantization (upstream's hmx_w8a8_rescale_weight_chunk, even split, plus the layout fix) ---

typedef struct {
    int_weight_rescale_state_t st;
    int32_t                    weight_type;
    uint32_t                   n_tasks;
    uint32_t                   n_units;
    struct htp_thread_trace *  traces;
} nm_w8a8_rescale_job_t;

static void nm_w8a8_rescale_worker(unsigned int n, unsigned int i, void * data) {
    nm_w8a8_rescale_job_t *            job = (nm_w8a8_rescale_job_t *) data;
    const int_weight_rescale_state_t * st  = &job->st;
    struct htp_thread_trace *          tr  = &job->traces[i];
    (void) n;

    const uint32_t base  = job->n_units / job->n_tasks;
    const uint32_t rem   = job->n_units % job->n_tasks;
    const uint32_t start = i * base + (i < rem ? i : rem);
    const uint32_t end   = start + base + (i < rem ? 1 : 0);

    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_W_DEQUANT, i);
    for (uint32_t u = start; u < end; ++u) {
        const uint32_t ct       = u / st->n_groups;
        const uint32_t g        = u - ct * st->n_groups;
        const uint32_t n_tiles  = (g + 1u < st->n_groups) ? HTP_MM_HMX_W8A8_KGROUP_TILES : st->tail_tiles;
        uint8_t *      src_base = (uint8_t *) st->src_raw +
                             ((size_t) ct * st->n_k_tiles + (size_t) g * HTP_MM_HMX_W8A8_KGROUP_TILES) * st->aligned_tile_size;
        nm_w8a8_fix_tiles(job->weight_type, src_base, n_tiles, st->aligned_tile_size);
        rescale_int_weight_unit(st, ct, g, u);
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_W_DEQUANT, i);
}

static void nm_w8a8_rescale(struct htp_context * ctx, uint32_t nth, int weight_type, bool use_fwht, void * raw, uint8_t * wt,
                            size_t bias_offset, size_t scales_offset, uint32_t n_cols, uint32_t k,
                            uint32_t aligned_tile_size, const float * w_scale, uint32_t w_scale_ct_stride) {
    nm_w8a8_rescale_job_t job;
    memset(&job, 0, sizeof(job));
    int_weight_rescale_state_t * st = &job.st;

    resolve_int_weight_rescale_fns(weight_type, use_fwht, &st->rescale_2k_fn, &st->rescale_tail_fn);
    st->dst_wt_base       = wt;
    st->dst_bias_base     = wt + bias_offset;
    st->dst_scales_base   = (float *) (wt + scales_offset);
    st->w_scale           = w_scale;
    st->w_scale_ct_stride = w_scale_ct_stride;
    st->src_raw           = (const uint8_t *) raw;
    st->n_col_tiles       = n_cols / 32;
    st->n_k_tiles         = k / 32;
    st->n_groups          = (k + HTP_MM_W8A8_KGROUP - 1) / HTP_MM_W8A8_KGROUP;
    st->tail_tiles        = st->n_k_tiles - (st->n_groups - 1u) * HTP_MM_HMX_W8A8_KGROUP_TILES;
    st->aligned_tile_size = aligned_tile_size;
    st->raw_shift         = 0;
    st->n_groups_div      = init_fastdiv_values(st->n_groups);
    st->n_groups_m1_div   = init_fastdiv_values(st->n_groups > 1 ? st->n_groups - 1 : 1);

    job.weight_type = weight_type;
    job.n_units     = st->n_col_tiles * st->n_groups;
    job.n_tasks     = hex_smin(job.n_units, nth);
    job.traces      = ctx->trace;
    st->n_tot_units = job.n_units;
    st->n_tasks     = job.n_tasks;
    if (job.n_units == 0) {
        return;
    }
    worker_pool_run_func(ctx->worker_pool, nm_w8a8_rescale_worker, &job, job.n_tasks);
}

// --- activation quantization: 4 rows per step, DMA'd into this thread's VTCM rows, then upstream's quantizer ---

typedef struct {
    struct htp_context *      ctx;
    const float *             src;          // first row of this M chunk (DDR)
    uint8_t *                 vtcm_act;
    float *                   vtcm_act_scales;
    uint8_t *                 vtcm_f32;     // per-thread scratch base
    size_t                    f32_per_thread;
    uint32_t                  n_rows;
    uint32_t                  mc_pad;
    uint32_t                  k;
    uint32_t                  act_stride;   // floats
    uint32_t                  n_groups;
    bool                      use_fwht;
} nm_w8a8_act_job_t;

static void nm_w8a8_act_worker(unsigned int n, unsigned int i, void * data) {
    const nm_w8a8_act_job_t * job = (const nm_w8a8_act_job_t *) data;
    struct htp_thread_trace * tr  = &job->ctx->trace[i];
    dma_queue *               q   = job->ctx->dma[i];
    uint8_t *                 buf = job->vtcm_f32 + (size_t) i * job->f32_per_thread;
    const size_t              row_bytes = (size_t) job->k * sizeof(float);

    for (uint32_t r = i * HTP_MM_W8A8_ACT_ROWS; r < job->mc_pad; r += n * HTP_MM_W8A8_ACT_ROWS) {
        const uint32_t valid = (r < job->n_rows) ? hex_smin(job->n_rows - r, HTP_MM_W8A8_ACT_ROWS) : 0;
        if (valid > 0) {
            dma_queue_push(q, dma_make_ptr(buf, job->src + (size_t) r * job->act_stride),
                           row_bytes, (size_t) job->act_stride * sizeof(float), row_bytes, valid);
            dma_queue_pop(q);
        }
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_QUANT, r);
        quantize_act_step_rows_f32_w8a8(job->vtcm_act, job->vtcm_act_scales, buf, row_bytes, r, valid, job->mc_pad,
                                        job->k / 32, job->n_groups, job->k, job->use_fwht);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_QUANT, r);
    }
}

// --- output epilogue (upstream's hmx_w8a8_transfer_output and its two workers, on our work queue) ---

typedef struct {
    w8a8_output_col_chunk_fn_t col_chunk_fn;
    void *                     dst;
    const void *               bias;
    const uint8_t *            vtcm_src;
    const float *              vtcm_act_scales;
    const float *              vtcm_weight_scales;
    uint32_t                   n_rows;
    uint32_t                   mc_pad;
    uint32_t                   n_cols;
    uint32_t                   n_groups;
    uint32_t                   dst_stride;
    uint32_t                   bias_stride;
    uint32_t                   dst_cols;
    size_t                     dst_elem_size;
    size_t                     bias_elem_size;
    struct fastdiv_values      n_hvx_div;
    struct htp_thread_trace *  traces;
} nm_w8a8_output_state_t;

static void nm_w8a8_output_col_worker(unsigned int n, unsigned int i, void * data) {
    (void) n;
    nm_w8a8_output_state_t *  st = (nm_w8a8_output_state_t *) data;
    struct htp_thread_trace * tr = &st->traces[i];

    const uint32_t n_blocks = hmx_ceil_div(st->n_cols, 32);
    const uint32_t b_first  = fastdiv(n_blocks * i, &st->n_hvx_div);
    const uint32_t b_last   = fastdiv(n_blocks * (i + 1), &st->n_hvx_div);
    if (b_first >= b_last) {
        return;
    }
    const uint32_t c_first = b_first * 32;
    const uint32_t c_len   = (b_last - b_first) * 32;

    const int chunk_dst_cols = (int) st->dst_cols - (int) c_first;
    if (chunk_dst_cols <= 0) {
        return;
    }

    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, c_first);
    const void * bias = st->bias ? ((const uint8_t *) st->bias + (size_t) c_first * st->bias_elem_size) : NULL;
    void *       dst  = (uint8_t *) st->dst + (size_t) c_first * st->dst_elem_size;
    st->col_chunk_fn(dst, bias, st->vtcm_src, st->vtcm_act_scales, st->vtcm_weight_scales,
                     0, st->n_rows, st->mc_pad, c_first, c_len, st->n_cols, st->n_groups,
                     st->dst_stride, st->bias_stride, (uint32_t) chunk_dst_cols, st->bias_elem_size);
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, c_first);
}

static void nm_w8a8_output_row_worker(unsigned int n, unsigned int i, void * data) {
    nm_w8a8_output_state_t *  st = (nm_w8a8_output_state_t *) data;
    struct htp_thread_trace * tr = &st->traces[i];

    const uint32_t n_quads   = (st->n_rows + 3u) >> 2;
    const uint32_t q_first   = (n_quads <= n) ? i : fastdiv(n_quads * i, &st->n_hvx_div);
    const uint32_t q_last    = (n_quads <= n) ? (i + 1u) : fastdiv(n_quads * (i + 1u), &st->n_hvx_div);
    const uint32_t row_start = q_first << 2;
    const uint32_t row_end   = hex_smin(st->n_rows, q_last << 2);
    if (row_start >= row_end) {
        return;
    }

    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, row_start);
    const uint32_t chunk_size = row_end - row_start;
    void *         dst        = (uint8_t *) st->dst + (size_t) row_start * st->dst_stride * st->dst_elem_size;
    const void *   bias       = st->bias ? ((const uint8_t *) st->bias + (size_t) row_start * st->bias_stride * st->bias_elem_size) : NULL;
    st->col_chunk_fn(dst, bias, st->vtcm_src, st->vtcm_act_scales, st->vtcm_weight_scales,
                     row_start, chunk_size, st->mc_pad, 0, st->n_cols, st->n_cols, st->n_groups,
                     st->dst_stride, st->bias_stride, st->dst_cols, st->bias_elem_size);
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, row_start);
}

static void nm_w8a8_output(struct htp_context * ctx, uint32_t nth, float * dst, const float * bias, uint32_t bias_stride,
                           const uint8_t * vtcm_out, const float * act_scales, const float * w_scales,
                           uint32_t n_rows, uint32_t n_cols, uint32_t n_groups, uint32_t dst_stride, int dst_cols) {
    if (n_rows == 0 || dst_cols <= 0) {
        return;
    }
    const uint32_t n_hvx   = nth;
    const bool     dst_nt  = ((((uintptr_t) dst | ((size_t) dst_stride * sizeof(float))) & 127u) == 0);

    nm_w8a8_output_state_t st;
    st.col_chunk_fn       = resolve_w8a8_output_col_chunk_fn(n_groups, sizeof(float), bias, sizeof(float), dst_nt);
    st.dst                = dst;
    st.bias               = bias;
    st.vtcm_src           = vtcm_out;
    st.vtcm_act_scales    = act_scales;
    st.vtcm_weight_scales = w_scales;
    st.n_rows             = n_rows;
    st.mc_pad             = hex_align_up(n_rows, 64);
    st.n_cols             = n_cols;
    st.n_groups           = n_groups;
    st.dst_stride         = dst_stride;
    st.bias_stride        = bias_stride;
    st.dst_cols           = (uint32_t) dst_cols;
    st.dst_elem_size      = sizeof(float);
    st.bias_elem_size     = sizeof(float);
    st.n_hvx_div          = (nth == ctx->n_threads) ? ctx->n_threads_div : init_fastdiv_values(nth);
    st.traces             = ctx->trace;

    const uint32_t n_blocks         = hmx_ceil_div(n_cols, 32);
    const bool     prefer_row_chunk = (n_rows >= n_hvx * 64u);
    if (n_hvx > 1 && !prefer_row_chunk && n_blocks >= n_hvx) {
        worker_pool_run_func(ctx->worker_pool, nm_w8a8_output_col_worker, &st, n_hvx);
        return;
    }
    const uint32_t actual = hex_smin(n_hvx, (n_rows + 3) >> 2);
    if (actual != n_hvx) {
        st.n_hvx_div = init_fastdiv_values(actual);
    }
    worker_pool_run_func(ctx->worker_pool, nm_w8a8_output_row_worker, &st, actual);
}

// --- HMX job ---

typedef struct {
    uint8_t *       output;
    const uint8_t * activation;
    const uint8_t * weight;
    const uint8_t * weight_bias;
    uint32_t        n_row_tiles;
    uint32_t        n_col_tiles;
    uint32_t        n_k_tiles;
    uint32_t        n_groups;
} nm_w8a8_hmx_job_t;

static void nm_w8a8_hmx_worker(void * data) {
    nm_w8a8_hmx_job_t * job = (nm_w8a8_hmx_job_t *) data;
    core_dot_chunk_w8a8_sm(job->output, job->activation, job->weight, job->weight_bias,
                           job->n_row_tiles, job->n_col_tiles, job->n_k_tiles, job->n_groups);
}

// --- the 2D matmul: dst[m, n] = act[m, k] x weight[n, k]^T (+ bias[m or 1, n]), f32 in and out ---

int hmx_w8a8_mm_2d_f32(struct htp_context * ctx, float * dst, const float * bias, uint32_t bias_stride,
                       const float * act, const uint8_t * weight, int m, int k, int n, int act_stride,
                       int weight_stride, int weight_type, int dst_stride, int dst_cols,
                       const struct htp_mm_kernel_params * kparams, float output_scale, const float * channel_scales) {
    struct htp_thread_trace * tr = &ctx->trace[0];
    htp_trace_event_start(tr, HTP_TRACE_EVT_INIT, 0);

    if (!htp_mm_w8a8_weight_type(weight_type) || k <= 0 || n <= 0 || m <= 0 || (k % 64) != 0 || (n % 32) != 0) {
        return -1;
    }

    const uint32_t mc_max   = (uint32_t) kparams->m_chunk;
    const uint32_t nc_max   = (uint32_t) kparams->n_chunk;
    const bool     pipeline = kparams->pipeline != 0;
    const bool     use_fwht = (kparams->n_prefetch & HTP_MM_W8A8_FLAG_FWHT) != 0;
    const uint32_t ats      = (uint32_t) htp_mm_get_weight_aligned_tile_size(weight_type);
    const uint32_t ts       = (uint32_t) htp_mm_get_weight_tile_size(weight_type);
    const uint32_t n_k_tiles = (uint32_t) k / 32;
    const uint32_t n_groups  = ((uint32_t) k + HTP_MM_W8A8_KGROUP - 1) / HTP_MM_W8A8_KGROUP;
    if (mc_max == 0 || nc_max == 0 || (nc_max % 32) != 0 || ats == 0) {
        return -1;
    }

    struct htp_mm_w8a8_layout L;
    // the host sized VTCM for kparams->n_threads workers: use exactly that many
    const uint32_t nth = (kparams->n_threads > 0 && (uint32_t) kparams->n_threads <= ctx->n_threads) ? (uint32_t) kparams->n_threads : ctx->n_threads;
    htp_mm_w8a8_layout_build(&L, (uint32_t) k, mc_max, nc_max, (uint32_t) n, ats, pipeline, nth);
    if (L.total > ctx->vtcm_size) {
        FARF(ERROR, "hmx-w8a8-2d: VTCM overflow: %zu > %zu, m %d k %d n %d mc %u nc %u", L.total, ctx->vtcm_size, m, k, n,
             mc_max, nc_max);
        return -1;
    }

    uint8_t * const base       = (uint8_t *) ctx->vtcm_base;
    uint8_t *       vtcm_act   = base + L.off_act;
    float *         act_scales = (float *) (base + L.off_act_scales);
    float *         wscale     = (float *) (base + L.off_wscale);
    void *          raw[2]     = { base + L.off_raw[0], pipeline ? base + L.off_raw[1] : NULL };
    uint8_t *       wt[2]      = { base + L.off_wt[0], pipeline ? base + L.off_wt[1] : NULL };
    uint8_t *       out[2]     = { base + L.off_out[0], pipeline ? base + L.off_out[1] : NULL };

    // The per-column scale the requantizer folds into the weight's column scales: a per-channel scale tensor times the
    // per-tensor factor, or the per-tensor factor alone (then one 32-wide vector, stride 0).
    const float * w_scale        = NULL;
    uint32_t      w_scale_stride = 0;
    if (channel_scales) {
        for (int c = 0; c < n; ++c) {
            wscale[c] = channel_scales[c] * output_scale;
        }
        w_scale        = wscale;
        w_scale_stride = 32;
    } else if (output_scale != 1.0f) {
        for (int c = 0; c < 32; ++c) {
            wscale[c] = output_scale;
        }
        w_scale        = wscale;
        w_scale_stride = 0;
    }

    FARF(HIGH, "hmx-w8a8-2d: m %d k %d n %d wtype %d mc %u nc %u pipe %d fwht %d vtcm %zu/%zu", m, k, n, weight_type,
         mc_max, nc_max, (int) pipeline, (int) use_fwht, L.total, ctx->vtcm_size);

    const uint32_t     n_chunks = ((uint32_t) n + nc_max - 1) / nc_max;
    const uint32_t     slots    = pipeline ? 2 : 1;
    dma_queue * const  wq       = ctx->dma[0];
    nm_w8a8_hmx_job_t  jobs[2];

    htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);

    for (uint32_t mr = 0; mr < (uint32_t) m; mr += mc_max) {
        const uint32_t n_rows      = hex_smin((uint32_t) m - mr, mc_max);
        const uint32_t mc_pad      = hex_align_up(n_rows, 64);
        const uint32_t n_row_tiles = mc_pad / 64;

        // 1. activations -> u8 tiles + row scales (uses the weight area as f32 scratch, so nothing is in flight)
        {
            nm_w8a8_act_job_t aj = {
                .ctx             = ctx,
                .src             = act + (size_t) mr * act_stride,
                .vtcm_act        = vtcm_act,
                .vtcm_act_scales = act_scales,
                .vtcm_f32        = base + L.off_act_f32,
                .f32_per_thread  = L.act_f32_per_thread,
                .n_rows          = n_rows,
                .mc_pad          = mc_pad,
                .k               = (uint32_t) k,
                .act_stride      = (uint32_t) act_stride,
                .n_groups        = n_groups,
                .use_fwht        = use_fwht,
            };
            const uint32_t n_tasks = hex_smin(nth, mc_pad / HTP_MM_W8A8_ACT_ROWS);
            worker_pool_run_func(ctx->worker_pool, nm_w8a8_act_worker, &aj, n_tasks);
        }

        // 2. prime the weight DMA: chunk 0 (and 1 when double-buffered)
        for (uint32_t s = 0; s < slots && s < n_chunks; ++s) {
            const uint32_t nc     = s * nc_max;
            const uint32_t n_cols = hex_smin((uint32_t) n - nc, nc_max);
            dma_queue_push(wq, dma_make_ptr(raw[s], weight + (size_t) nc * weight_stride), ats, ts, ts,
                           (n_cols / 32) * n_k_tiles);
        }

        for (uint32_t i = 0; i < n_chunks; ++i) {
            const uint32_t s      = i % slots;
            const uint32_t nc     = i * nc_max;
            const uint32_t n_cols = hex_smin((uint32_t) n - nc, nc_max);

            // 3. this chunk's raw tiles -> s8 weight.b tiles, bias banks and column scales
            void * curr_raw = (void *) (uintptr_t) dma_queue_pop(wq).dst;
            nm_w8a8_rescale(ctx, nth, weight_type, use_fwht, curr_raw, wt[s], L.wt_bias_offset, L.wt_scales_offset, n_cols,
                            (uint32_t) k, ats, w_scale ? (w_scale_stride ? w_scale + nc : w_scale) : NULL, w_scale_stride);

            // 4. the buffer is free again: fetch chunk i + slots into it
            if (i + slots < n_chunks) {
                const uint32_t nn     = (i + slots) * nc_max;
                const uint32_t nn_cols = hex_smin((uint32_t) n - nn, nc_max);
                dma_queue_push(wq, dma_make_ptr(curr_raw, weight + (size_t) nn * weight_stride), ats, ts, ts,
                               (nn_cols / 32) * n_k_tiles);
            }

            // 5. HMX on this chunk
            jobs[s] = (nm_w8a8_hmx_job_t) {
                .output      = out[s],
                .activation  = vtcm_act,
                .weight      = wt[s],
                .weight_bias = wt[s] + L.wt_bias_offset,
                .n_row_tiles = n_row_tiles,
                .n_col_tiles = n_cols / 32,
                .n_k_tiles   = n_k_tiles,
                .n_groups    = n_groups,
            };
            hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(nm_w8a8_hmx_worker, &jobs[s]));

            // 6. the previous chunk's output (this chunk's, when single-buffered) while the HMX works
            if (slots == 1 || i > 0) {
                const uint32_t pi      = (slots == 1) ? i : i - 1;
                const uint32_t ps      = pi % slots;
                const uint32_t pnc     = pi * nc_max;
                const uint32_t pn_cols = hex_smin((uint32_t) n - pnc, nc_max);
                hmx_queue_pop(ctx->hmx_queue);
                nm_w8a8_output(ctx, nth, dst + (size_t) mr * dst_stride + pnc,
                               bias ? bias + (size_t) mr * bias_stride + pnc : NULL, bias_stride,
                               out[ps], act_scales, (const float *) (wt[ps] + L.wt_scales_offset),
                               n_rows, pn_cols, n_groups, (uint32_t) dst_stride, dst_cols - (int) pnc);
            }
        }

        if (slots == 2) {
            const uint32_t pi      = n_chunks - 1;
            const uint32_t ps      = pi % slots;
            const uint32_t pnc     = pi * nc_max;
            const uint32_t pn_cols = hex_smin((uint32_t) n - pnc, nc_max);
            hmx_queue_pop(ctx->hmx_queue);
            nm_w8a8_output(ctx, nth, dst + (size_t) mr * dst_stride + pnc,
                           bias ? bias + (size_t) mr * bias_stride + pnc : NULL, bias_stride,
                           out[ps], act_scales, (const float *) (wt[ps] + L.wt_scales_offset),
                           n_rows, pn_cols, n_groups, (uint32_t) dst_stride, dst_cols - (int) pnc);
        }
    }

    return 0;
}

#else  // __HVX_ARCH__ < 73: no INT8 HMX instructions to build on

int hmx_w8a8_mm_2d_f32(struct htp_context * ctx, float * dst, const float * bias, uint32_t bias_stride,
                       const float * act, const uint8_t * weight, int m, int k, int n, int act_stride,
                       int weight_stride, int weight_type, int dst_stride, int dst_cols,
                       const struct htp_mm_kernel_params * kparams, float output_scale, const float * channel_scales) {
    (void) ctx; (void) dst; (void) bias; (void) bias_stride; (void) act; (void) weight; (void) m; (void) k; (void) n;
    (void) act_stride; (void) weight_stride; (void) weight_type; (void) dst_stride; (void) dst_cols; (void) kparams;
    (void) output_scale; (void) channel_scales;
    return -1;
}

#endif
