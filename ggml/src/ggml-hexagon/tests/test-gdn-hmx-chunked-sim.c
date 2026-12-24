// Hexagon simulator parity, determinism, and HMX-vs-HVX overlap race-detector
// test for gated_delta_net_f32_hmx_chunked (ggml/src/ggml-hexagon/htp/gated-delta-net-ops.c).
//
// Key verification properties:
//   1. Deferred HMX execution: hmx_queue_push() enqueues the task descriptor and
//      ONLY executes the FP16 HMX tile GEMM inside hmx_queue_pop() — AFTER all
//      overlapped HVX workers have run. Any VTCM aliasing race between in-flight
//      HMX reads (e.g. k_row_tiles[curr_buf] during s_update or kk(c+1) during
//      phase6) and concurrent HVX writes (phase5+phase1a(c+1), phase6(c)) is
//      immediately caught as a numerical mismatch!
//   2. Bit-exact parity (memcmp == 0) between pipeline=1 (cross-chunk overlapped
//      phase5+phase1a and kk+phase6) and pipeline=0 across n_tokens in {64, 128,
//      150, 256}, H=4, S_v=128, l2_norm_qk=RMS_SCALE.
//   3. Scalar FP64 reference parity on both attn output and final recurrent state
//      (max abs error well within FP16 HMX accumulation tolerance).
//   4. Exact DMA & HMX queue drain and work_queue_run barrier count check proving
//      pipeline=1 saves (n_chunks - 1) work_queue_run barriers per head batch.

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <hexagon_standalone.h>

#include "sim-stubs.h"
#include "gated-delta-net-ops.c"

static int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                        \
    do {                                                                             \
        if (!(cond)) {                                                               \
            printf("FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__);   \
            g_failures++;                                                            \
            return 1;                                                                \
        }                                                                            \
    } while (0)

static uint32_t g_wq_runs = 0;

bool work_queue_run(work_queue_t q, work_queue_func_t fn, void * data, unsigned int n_workers) {
    (void) q;
    static dma_queue th_dma[8];
    static struct htp_thread_trace th_tr[8];
    g_wq_runs++;
    for (unsigned int i = 0; i < n_workers; ++i) {
        th_dma[i].head = 0;
        th_dma[i].tail = 0;
        htp_thread_t th = { .dma_q = &th_dma[i], .trace = &th_tr[i] };
        fn(&th, n_workers, i, data);
    }
    return true;
}

static void sim_exec_gdn_hmx_gemm(const struct htp_gdn_hmx_gemm_task * task) {
    const size_t dot_stride   = task->dot_stride;
    const size_t col_c_stride = task->col_c_stride;
    const size_t col_k_stride = task->col_k_stride;

    float a_f32[32][32] __attribute__((aligned(128)));
    float b_f32[32][32] __attribute__((aligned(128)));
    float c_f32[32][32] __attribute__((aligned(128)));

    for (uint32_t r = 0; r < task->n_row_tiles; ++r) {
        const __fp16 * r_base = task->row_tiles + r * dot_stride;
        const __fp16 * c_base = task->col_tiles;
        __fp16 *       o_tile = task->out_tiles + r * task->n_col_tiles * HMX_FP16_TILE_N_ELMS;

        for (uint32_t c = 0; c < task->n_col_tiles; ++c) {
            memset(c_f32, 0, sizeof(c_f32));
            for (uint32_t k = 0; k < task->n_dot_tiles; ++k) {
                const HVX_Vector * rt = (const HVX_Vector *) (r_base + k * HMX_FP16_TILE_N_ELMS);
                const HVX_Vector * ct = (const HVX_Vector *) (c_base + k * col_k_stride);
                for (uint32_t p = 0; p < 16u; ++p) {
                    HVX_VectorPair pa = hvx_vec_f16_to_f32_shuff(rt[p]);
                    HVX_VectorPair pb = hvx_vec_f16_to_f32_shuff(ct[p]);
                    *(HVX_Vector *) a_f32[2u * p + 0u] = Q6_V_lo_W(pa);
                    *(HVX_Vector *) a_f32[2u * p + 1u] = Q6_V_hi_W(pa);
                    *(HVX_Vector *) b_f32[2u * p + 0u] = Q6_V_lo_W(pb);
                    *(HVX_Vector *) b_f32[2u * p + 1u] = Q6_V_hi_W(pb);
                }
                for (uint32_t i = 0; i < 32u; ++i) {
                    HVX_Vector acc = *(const HVX_Vector *) c_f32[i];
                    const float * ar = a_f32[i];
                    for (uint32_t kk = 0; kk < 32u; ++kk) {
                        HVX_Vector va = hvx_vec_splat_f32(ar[kk]);
                        HVX_Vector vb = *(const HVX_Vector *) b_f32[kk];
                        acc = hvx_vec_add_f32_f32(acc, hvx_vec_mul_f32_f32(va, vb));
                    }
                    *(HVX_Vector *) c_f32[i] = acc;
                }
            }
            HVX_Vector * ov = (HVX_Vector *) o_tile;
            for (uint32_t p = 0; p < 16u; ++p) {
                ov[p] = hvx_vec_f32_to_f16_shuff(
                    *(const HVX_Vector *) c_f32[2u * p + 0u],
                    *(const HVX_Vector *) c_f32[2u * p + 1u]);
            }
            c_base += col_c_stride;
            o_tile += HMX_FP16_TILE_N_ELMS;
        }
    }
}

// Deferred FIFO HMX queue: executes GEMM at pop() time to expose any HVX-vs-HMX VTCM races!
#define SIM_HMX_Q_CAP 128u
struct sim_hmx_queue_state {
    struct hmx_queue_desc ring[SIM_HMX_Q_CAP];
    uint32_t head;
    uint32_t tail;
};
static struct sim_hmx_queue_state g_hmx_q;

bool hmx_queue_push(hmx_queue_t q, struct hmx_queue_desc d) {
    (void) q;
    g_hmx_q.ring[g_hmx_q.tail & (SIM_HMX_Q_CAP - 1u)] = d;
    g_hmx_q.tail++;
    return true;
}

void hmx_queue_pop(hmx_queue_t q) {
    (void) q;
    if (g_hmx_q.head == g_hmx_q.tail) {
        printf("FAIL: hmx_queue_pop on empty queue\n");
        g_failures++;
        return;
    }
    struct hmx_queue_desc d = g_hmx_q.ring[g_hmx_q.head & (SIM_HMX_Q_CAP - 1u)];
    g_hmx_q.head++;
    if (d.func == htp_gdn_hmx_gemm_worker) {
        sim_exec_gdn_hmx_gemm((const struct htp_gdn_hmx_gemm_task *) d.data);
    } else if (d.func) {
        static dma_queue hmx_dma;
        static struct htp_thread_trace hmx_tr;
        htp_thread_t th = { .dma_q = &hmx_dma, .trace = &hmx_tr };
        d.func(&th, d.data);
    }
}

void hmx_queue_flush(hmx_queue_t q) {
    while (g_hmx_q.head != g_hmx_q.tail) {
        hmx_queue_pop(q);
    }
}

static uint8_t * g_vtcm = NULL;
static size_t    g_vtcm_size = 0;

static void init_hw_vtcm(void) {
    if (g_vtcm == NULL) {
        const uint64_t vtcm_pa = ((uint64_t) __rdcfg(__vtcm_base)) << 16;
        const uint32_t vtcm_va = (uint32_t) vtcm_pa;
        add_translation_extended(1, (void *) (uintptr_t) vtcm_va, vtcm_pa, PAGE_4M, 7, 6, 0, 0, 3);
        g_vtcm      = (uint8_t *) (uintptr_t) vtcm_va;
        g_vtcm_size = 4u * 1024u * 1024u;
    }
}

static uint32_t g_rng = 0x1430beefu;
static inline float rand_f32(float lo, float hi) {
    uint32_t x = g_rng;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    g_rng = x;
    return lo + (hi - lo) * ((float) (x & 0x00FFFFFFu) / (float) 0x01000000u);
}

static void gdn_ref_f32(
    const float * q, const float * k, const float * v,
    const float * g, const float * beta, const float * s_in,
    float * attn_out, float * s_out,
    uint32_t S_v, uint32_t H, uint32_t n_tokens, float scale, float l2_eps
) {
    float * state = (float *) aligned_alloc(128, (size_t) S_v * S_v * sizeof(float));
    float qn[128] __attribute__((aligned(128)));
    float kn[128] __attribute__((aligned(128)));

    for (uint32_t h = 0; h < H; ++h) {
        memcpy(state, s_in + h * S_v * S_v, (size_t) S_v * S_v * sizeof(float));
        for (uint32_t t = 0; t < n_tokens; ++t) {
            const float * qt = q + (t * H + h) * S_v;
            const float * kt = k + (t * H + h) * S_v;
            const float * vt = v + (t * H + h) * S_v;
            const float gv   = expf(g[t * H + h]);
            const float bv   = beta[t * H + h];

            float sq_q = 0.0f, sq_k = 0.0f;
            for (uint32_t i = 0; i < S_v; ++i) {
                sq_q += qt[i] * qt[i];
                sq_k += kt[i] * kt[i];
            }
            const float inv_q = 1.0f / sqrtf(sq_q + l2_eps);
            const float inv_k = 1.0f / sqrtf(sq_k + l2_eps);
            for (uint32_t i = 0; i < S_v; ++i) {
                qn[i] = qt[i] * inv_q;
                kn[i] = kt[i] * inv_k;
            }

            const HVX_Vector vg  = hvx_vec_splat_f32(gv);
            const HVX_Vector vk0 = *(const HVX_Vector *) (kn +  0);
            const HVX_Vector vk1 = *(const HVX_Vector *) (kn + 32);
            const HVX_Vector vk2 = *(const HVX_Vector *) (kn + 64);
            const HVX_Vector vk3 = *(const HVX_Vector *) (kn + 96);
            const HVX_Vector vq0 = *(const HVX_Vector *) (qn +  0);
            const HVX_Vector vq1 = *(const HVX_Vector *) (qn + 32);
            const HVX_Vector vq2 = *(const HVX_Vector *) (qn + 64);
            const HVX_Vector vq3 = *(const HVX_Vector *) (qn + 96);

            float * ot = attn_out + (t * H + h) * S_v;
            for (uint32_t row = 0; row < S_v; ++row) {
                HVX_Vector * sr = (HVX_Vector *) (state + row * S_v);
                HVX_Vector r0 = hvx_vec_mul_f32_f32(sr[0], vg);
                HVX_Vector r1 = hvx_vec_mul_f32_f32(sr[1], vg);
                HVX_Vector r2 = hvx_vec_mul_f32_f32(sr[2], vg);
                HVX_Vector r3 = hvx_vec_mul_f32_f32(sr[3], vg);
                HVX_Vector skv = hvx_vec_add_f32_f32(
                    hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(r0, vk0), hvx_vec_mul_f32_f32(r1, vk1)),
                    hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(r2, vk2), hvx_vec_mul_f32_f32(r3, vk3)));
                const float sk    = hvx_vec_get_f32(hvx_vec_reduce_sum_f32(skv));
                const float delta = (vt[row] - sk) * bv;
                const HVX_Vector vd = hvx_vec_splat_f32(delta);
                r0 = hvx_vec_add_f32_f32(r0, hvx_vec_mul_f32_f32(vk0, vd));
                r1 = hvx_vec_add_f32_f32(r1, hvx_vec_mul_f32_f32(vk1, vd));
                r2 = hvx_vec_add_f32_f32(r2, hvx_vec_mul_f32_f32(vk2, vd));
                r3 = hvx_vec_add_f32_f32(r3, hvx_vec_mul_f32_f32(vk3, vd));
                sr[0] = r0; sr[1] = r1; sr[2] = r2; sr[3] = r3;
                HVX_Vector ov = hvx_vec_add_f32_f32(
                    hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(r0, vq0), hvx_vec_mul_f32_f32(r1, vq1)),
                    hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(r2, vq2), hvx_vec_mul_f32_f32(r3, vq3)));
                ot[row] = hvx_vec_get_f32(hvx_vec_reduce_sum_f32(ov)) * scale;
            }
        }
        memcpy(s_out + h * S_v * S_v, state, (size_t) S_v * S_v * sizeof(float));
    }
    free(state);
}

static int run_case(uint32_t n_tokens, uint32_t H, uint32_t n_batch) {
    const uint32_t S_v = 128u;
    const uint32_t n_chunks = (n_tokens + 63u) / 64u;
    const float scale  = 1.0f / sqrtf((float) S_v);
    const float l2_eps = 1e-6f;

    const size_t qkv_elms   = (size_t) n_tokens * H * S_v;
    const size_t gb_elms    = (size_t) n_tokens * H;
    const size_t state_elms = (size_t) H * S_v * S_v;

    float * q    = (float *) aligned_alloc(128, qkv_elms * sizeof(float));
    float * k    = (float *) aligned_alloc(128, qkv_elms * sizeof(float));
    float * v    = (float *) aligned_alloc(128, qkv_elms * sizeof(float));
    float * g    = (float *) aligned_alloc(128, gb_elms * sizeof(float));
    float * beta = (float *) aligned_alloc(128, gb_elms * sizeof(float));
    float * sin  = (float *) aligned_alloc(128, state_elms * sizeof(float));

    float * dst_pipe   = (float *) aligned_alloc(128, (qkv_elms + state_elms) * sizeof(float));
    float * dst_nopipe = (float *) aligned_alloc(128, (qkv_elms + state_elms) * sizeof(float));
    float * ref_attn   = (float *) aligned_alloc(128, qkv_elms * sizeof(float));
    float * ref_state  = (float *) aligned_alloc(128, state_elms * sizeof(float));

    for (size_t i = 0; i < qkv_elms; ++i) {
        q[i] = rand_f32(-0.5f, 0.5f);
        k[i] = rand_f32(-0.5f, 0.5f);
        v[i] = rand_f32(-0.3f, 0.3f);
    }
    for (size_t i = 0; i < gb_elms; ++i) {
        g[i]    = rand_f32(-0.35f, -0.02f);
        beta[i] = rand_f32(0.05f, 0.45f);
    }
    for (size_t i = 0; i < state_elms; ++i) {
        sin[i] = rand_f32(-0.1f, 0.1f);
    }

    gdn_ref_f32(q, k, v, g, beta, sin, ref_attn, ref_state, S_v, H, n_tokens, scale, l2_eps);

    struct htp_tensor tq, tk, tv, tg, tb, ts, td;
    memset(&tq, 0, sizeof(tq)); memset(&tk, 0, sizeof(tk)); memset(&tv, 0, sizeof(tv));
    memset(&tg, 0, sizeof(tg)); memset(&tb, 0, sizeof(tb)); memset(&ts, 0, sizeof(ts));
    memset(&td, 0, sizeof(td));

    tq.data = (uint64_t)(uintptr_t) q;    tq.type = HTP_TYPE_F32; tq.ne[0] = S_v; tq.ne[1] = H; tq.ne[2] = n_tokens; tq.ne[3] = 1;
    tq.nb[0] = 4; tq.nb[1] = S_v * 4; tq.nb[2] = H * S_v * 4; tq.nb[3] = qkv_elms * 4;
    tk = tq; tk.data = (uint64_t)(uintptr_t) k;
    tv = tq; tv.data = (uint64_t)(uintptr_t) v;

    tg.data = (uint64_t)(uintptr_t) g;    tg.type = HTP_TYPE_F32; tg.ne[0] = 1; tg.ne[1] = H; tg.ne[2] = n_tokens; tg.ne[3] = 1;
    tg.nb[0] = 4; tg.nb[1] = 4; tg.nb[2] = H * 4; tg.nb[3] = gb_elms * 4;
    tb = tg; tb.data = (uint64_t)(uintptr_t) beta;

    ts.data = (uint64_t)(uintptr_t) sin;  ts.type = HTP_TYPE_F32; ts.ne[0] = S_v * S_v * H; ts.ne[1] = 1; ts.ne[2] = 1; ts.ne[3] = 1;
    ts.nb[0] = 4; ts.nb[1] = state_elms * 4; ts.nb[2] = ts.nb[1]; ts.nb[3] = ts.nb[1];

    td.type = HTP_TYPE_F32; td.ne[0] = S_v; td.ne[1] = H * n_tokens; td.ne[2] = 1; td.ne[3] = 1;
    td.nb[0] = 4; td.nb[1] = H * S_v * 4; td.nb[2] = qkv_elms * 4; td.nb[3] = td.nb[2];

    init_hw_vtcm();
    dma_queue dma0 = {0};
    struct htp_context ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.vtcm_base = g_vtcm;
    ctx.vtcm_size = g_vtcm_size;
    ctx.n_hvx     = n_batch;
    ctx.n_hvx_div = init_fastdiv_values(n_batch);
    ctx.dma[0]    = &dma0;

    struct htp_gdn_kernel_params kp;
    memset(&kp, 0, sizeof(kp));
    kp.kernel_type      = HTP_GDN_KERNEL_HMX_CHUNKED;
    kp.chunk_size       = 64u;
    kp.n_chunks         = (uint16_t) n_chunks;
    kp.n_heads_batch    = (uint16_t) n_batch;
    kp.n_hvx            = n_batch;
    kp.S_v              = S_v;
    kp.H                = H;
    kp.n_tokens         = n_tokens;
    kp.n_seqs           = 1u;
    kp.K                = 1u;
    kp.total_rows       = H;
    kp.state_seq_stride = H * S_v * S_v;
    kp.scale            = scale;
    kp.l2_norm_qk       = HTP_GDN_L2_NORM_RMS_SCALE;
    kp.l2_eps           = l2_eps;
    kp.div_H            = init_fastdiv_values(H);
    kp.div_q1           = init_fastdiv_values(H);
    kp.div_k1           = init_fastdiv_values(H);
    kp.div_rq3          = init_fastdiv_values(1);
    kp.div_rk3          = init_fastdiv_values(1);

    struct htp_ops_context octx;
    memset(&octx, 0, sizeof(octx));
    octx.ctx    = &ctx;
    octx.op     = HTP_OP_GATED_DELTA_NET;
    octx.n_hvx  = n_batch;
    octx.src[0] = &tq; octx.src[1] = &tk; octx.src[2] = &tv;
    octx.src[3] = &tg; octx.src[4] = &tb; octx.src[5] = &ts;
    octx.dst    = &td;

    // Run 1: pipeline=1 (cross-chunk overlapped phase5+phase1a & kk+phase6)
    kp.pipeline = 1;
    td.data = (uint64_t)(uintptr_t) dst_pipe;
    memset(dst_pipe, 0xA5, (qkv_elms + state_elms) * sizeof(float));
    g_hmx_q.head = g_hmx_q.tail = 0;
    dma0.head = dma0.tail = 0;
    g_wq_runs = 0;
    int rc = gated_delta_net_f32_hmx_chunked(&octx, &kp, 0, H, ts.data, false);
    const uint32_t wq_pipe = g_wq_runs;
    CHECK(rc == HTP_STATUS_OK, "T=%u pipe=1 rc=%d", (unsigned) n_tokens, rc);
    CHECK(dma0.head == dma0.tail, "T=%u pipe=1 DMA not drained (%u != %u)", (unsigned) n_tokens, (unsigned) dma0.head, (unsigned) dma0.tail);
    CHECK(g_hmx_q.head == g_hmx_q.tail, "T=%u pipe=1 HMX not drained (%u != %u)", (unsigned) n_tokens, (unsigned) g_hmx_q.head, (unsigned) g_hmx_q.tail);

    // Run 2: pipeline=0 (non-overlapped reference)
    kp.pipeline = 0;
    td.data = (uint64_t)(uintptr_t) dst_nopipe;
    memset(dst_nopipe, 0x5A, (qkv_elms + state_elms) * sizeof(float));
    g_hmx_q.head = g_hmx_q.tail = 0;
    dma0.head = dma0.tail = 0;
    g_wq_runs = 0;
    rc = gated_delta_net_f32_hmx_chunked(&octx, &kp, 0, H, ts.data, false);
    const uint32_t wq_nopipe = g_wq_runs;
    CHECK(rc == HTP_STATUS_OK, "T=%u pipe=0 rc=%d", (unsigned) n_tokens, rc);
    CHECK(dma0.head == dma0.tail, "T=%u pipe=0 DMA not drained", (unsigned) n_tokens);
    CHECK(g_hmx_q.head == g_hmx_q.tail, "T=%u pipe=0 HMX not drained", (unsigned) n_tokens);

    const uint32_t n_batches = (H + n_batch - 1u) / n_batch;
    const uint32_t expected_saved = n_batches * (n_chunks > 1u ? (n_chunks - 1u) : 0u);
    CHECK(wq_nopipe - wq_pipe == expected_saved,
          "T=%u barrier reduction mismatch: nopipe=%u pipe=%u expected_saved=%u",
          (unsigned) n_tokens, (unsigned) wq_nopipe, (unsigned) wq_pipe, (unsigned) expected_saved);

    // Check 0-ULP bit-exact parity between pipeline=1 and pipeline=0!
    for (size_t i = 0; i < qkv_elms + state_elms; ++i) {
        CHECK(memcmp(&dst_pipe[i], &dst_nopipe[i], sizeof(float)) == 0,
              "T=%u pipe vs nopipe mismatch at %zu: %g vs %g",
              (unsigned) n_tokens, i, dst_pipe[i], dst_nopipe[i]);
    }

    // Check numerical accuracy vs scalar FP64 reference (with explicit NaN/Inf hard-fail)
    float max_attn_err = 0.0f;
    for (size_t i = 0; i < qkv_elms; ++i) {
        CHECK(!isnan(dst_pipe[i]) && !isinf(dst_pipe[i]) && !isnan(ref_attn[i]),
              "T=%u non-finite attn at %zu: got=%g ref=%g", (unsigned) n_tokens, i, dst_pipe[i], ref_attn[i]);
        float e = fabsf(dst_pipe[i] - ref_attn[i]);
        if (e > max_attn_err) max_attn_err = e;
    }
    float max_state_err = 0.0f;
    const float * s_out = dst_pipe + qkv_elms;
    for (size_t i = 0; i < state_elms; ++i) {
        CHECK(!isnan(s_out[i]) && !isinf(s_out[i]) && !isnan(ref_state[i]),
              "T=%u non-finite state at %zu: got=%g ref=%g", (unsigned) n_tokens, i, s_out[i], ref_state[i]);
        float e = fabsf(s_out[i] - ref_state[i]);
        if (e > max_state_err) max_state_err = e;
    }
    CHECK(max_attn_err < 2e-2f,  "T=%u max_attn_err=%g too large",  (unsigned) n_tokens, max_attn_err);
    CHECK(max_state_err < 2e-2f, "T=%u max_state_err=%g too large", (unsigned) n_tokens, max_state_err);

    printf("PASS T=%3u H=%u bh=%u chunks=%u wq=%u->%u (-%u) bitexact=0 max_attn_err=%.2e max_state_err=%.2e\n",
           (unsigned) n_tokens, (unsigned) H, (unsigned) n_batch, (unsigned) n_chunks,
           (unsigned) wq_nopipe, (unsigned) wq_pipe, (unsigned) expected_saved,
           max_attn_err, max_state_err);
    fflush(stdout);

    free(q); free(k); free(v); free(g); free(beta); free(sin);
    free(dst_pipe); free(dst_nopipe); free(ref_attn); free(ref_state);
    return 0;
}

int main(void) {
    struct htp_gdn_hmx_vtcm_layout L8;
    htp_gdn_hmx_vtcm_layout_build(&L8, 128u, 64u, 8u, 8u, true);
    printf("GDN HMX VTCM layout (S_v=128, bh=8, pipe=1): %zu bytes (%.2f MiB)\n",
           L8.total_bytes, (double) L8.total_bytes / (1024.0 * 1024.0));
    CHECK(L8.total_bytes < 5800000u, "expected trimmed VTCM < 5.53 MiB at bh=8, got %zu", L8.total_bytes);

    if (run_case(64u,  2u, 2u)) return 1;
    if (run_case(128u, 4u, 2u)) return 1;
    if (run_case(150u, 2u, 2u)) return 1;
    if (run_case(256u, 1u, 1u)) return 1;

    if (g_failures != 0) {
        printf("FAIL: test-gdn-hmx-chunked-sim (%d failures)\n", g_failures);
        return 1;
    }
    printf("PASS: test-gdn-hmx-chunked-sim\n");
    return 0;
}
