// Hexagon simulator (v73 / v79 / v81) numerical parity & cycle benchmark for
// Qwen4 6-row HTP optimizations:
//   1. op_ssm_conv (direct=2 snap + direct=1 tail): C=8192, n_t=6, d_conv=4, silu=1
//   2. op_dsv4_hc_post (IDENTITY_RMS_MUL + post_sigmoid, IDENTITY, COMB): n_embd=2048, n_tokens=1..12
//   3. op_unary (SCALE+SILU, SILU, SCALE+SIGMOID+SCALE): [256,6] and edge shapes

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef __hexagon__
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#endif

#include "ggml-common.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "ssm-conv.h"
#include "dsv4-hc-ops.h"
#include "unary-ops.h"

int op_ssm_conv(struct htp_ops_context * octx);
int op_dsv4_hc_post(struct htp_ops_context * octx);
int op_unary(struct htp_ops_context * octx);

static uint64_t read_pcycles(void) {
#ifdef __hexagon__
    return hexagon_sim_read_pcycles();
#else
    return 0;
#endif
}

static uint32_t g_wq_calls      = 0;
static uint32_t g_wq_mt_calls   = 0;
static uint64_t g_wq_max_th_cyc = 0;
static uint64_t g_wq_sum_th_cyc = 0;
static uint64_t g_dma_cyc       = 0;
static uint32_t g_dma_pushes    = 0;
static uint32_t g_dma_max_th    = 0;

uint64_t sim_dma_begin(dma_queue * q) {
    g_dma_pushes++;
    if (q) {
        q->push_count++;
    }
    return read_pcycles();
}

void sim_dma_end(uint64_t t0) {
    g_dma_cyc += read_pcycles() - t0;
}

void work_queue_run(struct work_queue * q, work_queue_func_t fn, void * data, unsigned int n_workers) {
    (void) q;
    g_wq_calls++;
    if (n_workers > 1) {
        g_wq_mt_calls++;
    }
    uint64_t max_cyc = 0;
    uint32_t max_dma = 0;
    for (unsigned int ith = 0; ith < n_workers; ++ith) {
        dma_queue dq;
        memset(&dq, 0, sizeof(dq));
        struct htp_thread_trace tr;
        memset(&tr, 0, sizeof(tr));
        htp_thread_t th = { &dq, &tr };
        uint64_t dma0_c = g_dma_cyc;
        uint64_t t0 = read_pcycles();
        fn(&th, n_workers, ith, data);
        uint64_t dt = (read_pcycles() - t0) - (g_dma_cyc - dma0_c);
        g_wq_sum_th_cyc += dt;
        if (dt > max_cyc) max_cyc = dt;
        if (dq.push_count > max_dma) max_dma = dq.push_count;
    }
    g_wq_max_th_cyc += max_cyc;
    if (max_dma > g_dma_max_th) g_dma_max_th = max_dma;
}

static void reset_counters(dma_queue * dma0) {
    g_wq_calls      = 0;
    g_wq_mt_calls   = 0;
    g_wq_max_th_cyc = 0;
    g_wq_sum_th_cyc = 0;
    g_dma_cyc       = 0;
    g_dma_pushes    = 0;
    g_dma_max_th    = 0;
    if (dma0) {
        memset(dma0, 0, sizeof(*dma0));
    }
}

static int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                              \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            g_failures++;                                                                  \
        }                                                                                  \
    } while (0)

static uint32_t g_rng = 0x13579BDFu;
static inline uint32_t rng_u32(void) {
    uint32_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng = x;
    return x;
}
static inline float rng_f32(float lo, float hi) {
    float u = (float) (rng_u32() & 0x00FFFFFFu) / (float) 0x01000000u;
    return lo + (hi - lo) * u;
}

static inline double ref_sigmoid(double x) {
    if (x >= 85.0)  return 1.0;
    if (x <= -85.0) return 0.0;
    return 1.0 / (1.0 + exp(-x));
}

static inline double ref_silu(double x) {
    return x * ref_sigmoid(x);
}

static uint32_t f32_bits(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}

// Shared static buffers (keep stack small on hexagon-sim)
// VTCM is mapped from real simulator VTCM via hexagon_standalone.h when available.
static uint8_t g_vtcm_fallback[4 * 1024 * 1024] __attribute__((aligned(128)));

// SSM_CONV buffers (max C=8192, n_t=16)
static float g_ssm_x[16 * 8192]      __attribute__((aligned(128)));
static float g_ssm_x_bak[16 * 8192]  __attribute__((aligned(128)));
static float g_ssm_w[8192 * 4]       __attribute__((aligned(128)));
static float g_ssm_st[8192 * 3]      __attribute__((aligned(128)));
static float g_ssm_dst[16 * 8192]    __attribute__((aligned(128)));
static float g_ssm_snap[8 * 8192 * 3] __attribute__((aligned(128)));

// DSV4_HC_POST buffers (max n_embd=2048, n_tokens=12)
static float g_hc_x[12 * 2048]       __attribute__((aligned(128)));
static float g_hc_res[12 * 4 * 2048] __attribute__((aligned(128)));
static float g_hc_post[12 * 4]       __attribute__((aligned(128)));
static float g_hc_gamma[4 * 2048]    __attribute__((aligned(128)));
static float g_hc_dst0[12 * 4 * 2048] __attribute__((aligned(128)));
static float g_hc_dst1[12 * 4 * 2048] __attribute__((aligned(128)));

// UNARY buffers (max 2048 * 8)
static float g_un_src[8 * 2048] __attribute__((aligned(128)));
static float g_un_dst[8 * 2048] __attribute__((aligned(128)));

static void init_f32_tensor(struct htp_tensor * t, void * ptr,
                            uint32_t ne0, uint32_t ne1, uint32_t ne2, uint32_t ne3,
                            uint32_t nb0, uint32_t nb1, uint32_t nb2, uint32_t nb3) {
    memset(t, 0, sizeof(*t));
    t->data  = (uint64_t) (uintptr_t) ptr;
    t->type  = HTP_TYPE_F32;
    t->ne[0] = ne0; t->ne[1] = ne1; t->ne[2] = ne2; t->ne[3] = ne3;
    t->nb[0] = nb0; t->nb[1] = nb1; t->nb[2] = nb2; t->nb[3] = nb3;
    t->size  = nb3 * ne3;
}

// ---------------------------------------------------------------------------
// 1. SSM_CONV direct=2 (snap) + direct=1 tests & benchmark
// ---------------------------------------------------------------------------
static void run_ssm_conv_direct_snap_case(
        struct htp_context * ctx,
        dma_queue * dma0,
        uint32_t C,
        uint32_t n_t,
        uint32_t n_hvx,
        uint32_t silu,
        uint32_t snap_slots,
        bool inplace_x,
        bool alias_state0,
        bool print_bench) {
    const size_t st_bytes = (size_t) C * 3u * sizeof(float);
    const size_t snap_stride = st_bytes;

    for (uint32_t t = 0; t < n_t; ++t) {
        for (uint32_t c = 0; c < C; ++c) {
            float v = rng_f32(-2.0f, 2.0f);
            g_ssm_x[(size_t) t * C + c]     = v;
            g_ssm_x_bak[(size_t) t * C + c] = v;
        }
    }
    for (uint32_t i = 0; i < C * 4u; ++i) g_ssm_w[i]  = rng_f32(-1.0f, 1.0f);
    for (uint32_t i = 0; i < C * 3u; ++i) g_ssm_st[i] = rng_f32(-2.0f, 2.0f);

    float * state_ptr = alias_state0 ? g_ssm_snap : g_ssm_st;
    if (alias_state0) {
        memcpy(g_ssm_snap, g_ssm_st, st_bytes);
    }
    float * dst_ptr = inplace_x ? g_ssm_x : g_ssm_dst;
    memset(g_ssm_dst, 0xA5, (size_t) n_t * C * sizeof(float));
    if (!alias_state0) {
        memset(g_ssm_snap, 0xA5, (size_t) n_t * st_bytes);
    } else {
        memset((uint8_t *) g_ssm_snap + st_bytes, 0xA5, (size_t) (n_t - 1u) * st_bytes);
    }

    struct htp_tensor t_x, t_w, t_st, t_dst, t_snap;
    // x_trans: [n_t, C], nb[0] = C*4 (token stride), nb[1] = 4 (channel stride)
    init_f32_tensor(&t_x, g_ssm_x, n_t, C, 1, 1,
                    C * 4u, 4u, n_t * C * 4u, n_t * C * 4u);
    init_f32_tensor(&t_w, g_ssm_w, 4u, C, 1, 1,
                    4u, 16u, C * 16u, C * 16u);
    init_f32_tensor(&t_st, state_ptr, 3u, C, 1, 1,
                    4u, 12u, C * 12u, C * 12u);
    init_f32_tensor(&t_dst, dst_ptr, C, n_t, 1, 1,
                    4u, C * 4u, n_t * C * 4u, n_t * C * 4u);
    init_f32_tensor(&t_snap, g_ssm_snap, 3u * C, 1, 1, 1,
                    4u, 12u * C, 12u * C, 12u * C);

    struct htp_ops_context octx;
    memset(&octx, 0, sizeof(octx));
    octx.ctx     = ctx;
    octx.op      = HTP_OP_SSM_CONV;
    octx.src[0]  = &t_x;
    octx.src[1]  = &t_w;
    octx.src[2]  = &t_st;
    octx.dsts[0] = &t_dst;
    octx.dsts[1] = &t_snap;
    octx.n_hvx     = ctx->n_hvx;
    octx.n_hvx_div = ctx->n_hvx_div;

    struct htp_ssm_conv_kernel_params kp;
    memset(&kp, 0, sizeof(kp));
    kp.n_hvx       = n_hvx;
    kp.d_conv      = 4u;
    kp.d_inner     = C;
    kp.n_t         = n_t;
    kp.n_s         = 1u;
    kp.silu        = silu;
    kp.direct      = 2u;
    kp.snap_slots  = snap_slots;
    kp.snap_stride = (uint32_t) snap_stride;
    memcpy(octx.kernel_params, &kp, sizeof(kp));

    reset_counters(dma0);
    uint64_t t0 = read_pcycles();
    int st = op_ssm_conv(&octx);
    uint64_t tot_cyc = (read_pcycles() - t0) - g_dma_cyc;

    CHECK(st == HTP_STATUS_OK, "ssm_conv direct=2 failed st=%d (C=%u n_t=%u silu=%u)", st, (unsigned) C, (unsigned) n_t, (unsigned) silu);

    // Check numerical accuracy vs fp64 reference (full for small C, dense stride + edges for large C)
    const uint32_t c_step = (C > 512u) ? 31u : 1u;
    double max_err = 0.0;
    for (uint32_t t = 0; t < n_t; ++t) {
        for (uint32_t c = 0; c < C; c += c_step) {
            double acc = 0.0;
            for (uint32_t k = 0; k < 4u; ++k) {
                uint32_t idx = t + k;
                double xv = (idx < 3u)
                    ? (double) g_ssm_st[(size_t) c * 3u + idx]
                    : (double) g_ssm_x_bak[(size_t) (idx - 3u) * C + c];
                acc += xv * (double) g_ssm_w[(size_t) c * 4u + k];
            }
            double ref = silu ? ref_silu(acc) : acc;
            double got = (double) dst_ptr[(size_t) t * C + c];
            double err = fabs(got - ref);
            if (err > max_err) max_err = err;
        }
    }
    const double tol = silu ? 2e-5 : 1e-5;
    CHECK(max_err < tol, "ssm_conv direct=2 C=%u n_t=%u silu=%u ip=%d alias=%d max_err=%.3e >= %.1e",
          (unsigned) C, (unsigned) n_t, (unsigned) silu, (int) inplace_x, (int) alias_state0, max_err, tol);

    // Check every requested snapshot slot is 0-ULP bit-exact!
    uint32_t snap_mismatches = 0;
    for (uint32_t s = 0; s < snap_slots; ++s) {
        const uint32_t s_idx = n_t - s;
        const float * got_s = g_ssm_snap + (size_t) s * (C * 3u);
        for (uint32_t c = 0; c < C; ++c) {
            for (uint32_t k = 0; k < 3u; ++k) {
                uint32_t idx = s_idx + k;
                float ref = (idx < 3u)
                    ? g_ssm_st[(size_t) c * 3u + idx]
                    : g_ssm_x_bak[(size_t) (idx - 3u) * C + c];
                if (f32_bits(got_s[(size_t) c * 3u + k]) != f32_bits(ref)) {
                    snap_mismatches++;
                }
            }
        }
    }
    CHECK(snap_mismatches == 0, "ssm_conv direct=2 snap_mismatches=%u (C=%u n_t=%u)", (unsigned) snap_mismatches, (unsigned) C, (unsigned) n_t);

    if (print_bench) {
        printf("[BENCH] ssm_conv_direct_snap C=%u n_t=%u silu=%u ip=%d: max_th_cyc=%llu sum_cyc=%llu tot_cyc=%llu wq=%u dma_pushes=%u max_th_dma=%u max_err=%.3e\n",
               (unsigned) C, (unsigned) n_t, (unsigned) silu, (int) inplace_x,
               (unsigned long long) g_wq_max_th_cyc,
               (unsigned long long) g_wq_sum_th_cyc,
               (unsigned long long) tot_cyc,
               (unsigned) g_wq_calls, (unsigned) g_dma_pushes, (unsigned) g_dma_max_th, max_err);
        fflush(stdout);
    }
}

static void run_ssm_conv_direct1_case(struct htp_context * ctx, dma_queue * dma0) {
    const uint32_t C = 2048, n_t = 16, n_hvx = 4;
    for (uint32_t t = 0; t < n_t; ++t) {
        for (uint32_t c = 0; c < C; ++c) {
            float v = rng_f32(-2.0f, 2.0f);
            g_ssm_x[(size_t) t * C + c]     = v;
            g_ssm_x_bak[(size_t) t * C + c] = v;
        }
    }
    for (uint32_t i = 0; i < C * 4u; ++i) g_ssm_w[i]  = rng_f32(-1.0f, 1.0f);
    for (uint32_t i = 0; i < C * 3u; ++i) g_ssm_st[i] = rng_f32(-2.0f, 2.0f);
    memset(g_ssm_dst, 0xA5, (size_t) n_t * C * sizeof(float));
    memset(g_ssm_snap, 0xA5, (size_t) C * 3u * sizeof(float));

    struct htp_tensor t_x, t_w, t_st, t_dst, t_tail;
    init_f32_tensor(&t_x, g_ssm_x, n_t, C, 1, 1, C * 4u, 4u, n_t * C * 4u, n_t * C * 4u);
    init_f32_tensor(&t_w, g_ssm_w, 4u, C, 1, 1, 4u, 16u, C * 16u, C * 16u);
    init_f32_tensor(&t_st, g_ssm_st, 3u, C, 1, 1, 4u, 12u, C * 12u, C * 12u);
    init_f32_tensor(&t_dst, g_ssm_dst, C, n_t, 1, 1, 4u, C * 4u, n_t * C * 4u, n_t * C * 4u);
    init_f32_tensor(&t_tail, g_ssm_snap, 3u, C, 1, 1, 4u, 12u, C * 12u, C * 12u);

    struct htp_ops_context octx;
    memset(&octx, 0, sizeof(octx));
    octx.ctx = ctx; octx.op = HTP_OP_SSM_CONV;
    octx.src[0] = &t_x; octx.src[1] = &t_w; octx.src[2] = &t_st;
    octx.dsts[0] = &t_dst; octx.dsts[1] = &t_tail;
    octx.n_hvx = ctx->n_hvx; octx.n_hvx_div = ctx->n_hvx_div;

    struct htp_ssm_conv_kernel_params kp;
    memset(&kp, 0, sizeof(kp));
    kp.n_hvx = n_hvx; kp.d_conv = 4u; kp.d_inner = C; kp.n_t = n_t; kp.n_s = 1u;
    kp.silu = 1u; kp.direct = 1u;
    memcpy(octx.kernel_params, &kp, sizeof(kp));

    reset_counters(dma0);
    int st = op_ssm_conv(&octx);
    CHECK(st == HTP_STATUS_OK, "ssm_conv direct=1 failed st=%d", st);

    double max_err = 0.0;
    for (uint32_t t = 0; t < n_t; ++t) {
        for (uint32_t c = 0; c < C; c += 31u) {
            double acc = 0.0;
            for (uint32_t k = 0; k < 4u; ++k) {
                uint32_t idx = t + k;
                double xv = (idx < 3u) ? (double) g_ssm_st[(size_t) c * 3u + idx]
                                       : (double) g_ssm_x_bak[(size_t) (idx - 3u) * C + c];
                acc += xv * (double) g_ssm_w[(size_t) c * 4u + k];
            }
            double err = fabs((double) g_ssm_dst[(size_t) t * C + c] - ref_silu(acc));
            if (err > max_err) max_err = err;
        }
    }
    CHECK(max_err < 2e-5, "ssm_conv direct=1 max_err=%.3e", max_err);

    uint32_t tail_mm = 0;
    for (uint32_t c = 0; c < C; ++c) {
        for (uint32_t k = 0; k < 3u; ++k) {
            float ref = g_ssm_x_bak[(size_t) (n_t - 3u + k) * C + c];
            if (f32_bits(g_ssm_snap[(size_t) c * 3u + k]) != f32_bits(ref)) tail_mm++;
        }
    }
    CHECK(tail_mm == 0, "ssm_conv direct=1 tail_mm=%u", (unsigned) tail_mm);
}

// ---------------------------------------------------------------------------
// 2. DSV4_HC_POST tests & benchmark
// ---------------------------------------------------------------------------
static void run_hc_post_rms_case(
        struct htp_context * ctx,
        dma_queue * dma0,
        uint32_t n_embd,
        uint32_t n_tokens,
        bool has_gamma,
        bool post_sigmoid,
        bool overlap_x,
        bool print_bench) {
    const uint32_t n_chunks = n_embd / 32u;
    const uint32_t row_size = n_embd * sizeof(float);
    const uint32_t n_hvx    = (n_tokens < ctx->n_hvx) ? n_tokens : ctx->n_hvx;
    const float eps = 1e-6f;
    const float pre_scale  = 0.25f;
    const float post_scale = 2.0f;

    float * x_ptr = overlap_x ? (g_hc_dst1 + 2u * 4u * n_embd) : g_hc_x;
    for (uint32_t i = 0; i < n_tokens * n_embd; ++i) {
        float v = rng_f32(-2.0f, 2.0f);
        g_hc_x[i] = v;
        if (overlap_x) x_ptr[i] = v;
    }
    for (uint32_t i = 0; i < n_tokens * 4u * n_embd; ++i) g_hc_res[i]   = rng_f32(-2.0f, 2.0f);
    for (uint32_t i = 0; i < n_tokens * 4u; ++i)          g_hc_post[i]  = rng_f32(-3.0f, 3.0f);
    for (uint32_t i = 0; i < 4u * n_embd; ++i)            g_hc_gamma[i] = rng_f32(0.5f, 1.5f);
    memset(g_hc_dst0, 0xA5, (size_t) n_tokens * 4u * row_size);
    if (!overlap_x) {
        memset(g_hc_dst1, 0xA5, (size_t) n_tokens * 4u * row_size);
    }

    struct htp_tensor t_x, t_res, t_post, t_gamma, t_d0, t_d1;
    init_f32_tensor(&t_x,     x_ptr,      n_embd, n_tokens, 1, 1, 4u, row_size, n_tokens * row_size, n_tokens * row_size);
    init_f32_tensor(&t_res,   g_hc_res,   n_embd, 4u, n_tokens, 1, 4u, row_size, 4u * row_size, n_tokens * 4u * row_size);
    init_f32_tensor(&t_post,  g_hc_post,  4u, n_tokens, 1, 1, 4u, 16u, n_tokens * 16u, n_tokens * 16u);
    init_f32_tensor(&t_gamma, g_hc_gamma, n_embd, 4u, 1, 1, 4u, row_size, 4u * row_size, 4u * row_size);
    init_f32_tensor(&t_d0,    g_hc_dst0,  n_embd, 4u, n_tokens, 1, 4u, row_size, 4u * row_size, n_tokens * 4u * row_size);
    init_f32_tensor(&t_d1,    g_hc_dst1,  n_embd, 4u, n_tokens, 1, 4u, row_size, 4u * row_size, n_tokens * 4u * row_size);

    struct htp_ops_context octx;
    memset(&octx, 0, sizeof(octx));
    octx.ctx = ctx; octx.op = HTP_OP_DSV4_HC_POST;
    octx.src[0] = &t_x; octx.src[1] = &t_res; octx.src[2] = &t_post;
    octx.src[3] = has_gamma ? &t_gamma : NULL;
    octx.dsts[0] = &t_d0; octx.dsts[1] = &t_d1;
    octx.n_hvx = ctx->n_hvx; octx.n_hvx_div = ctx->n_hvx_div;

    const uint32_t post_vtcm = (n_tokens * 16u + 127u) & ~127u;
    const uint32_t buf_size  = HTP_DSV4_HC_POST_RMS_ROWS * row_size;
    struct htp_dsv4_hc_post_kernel_params kp;
    memset(&kp, 0, sizeof(kp));
    kp.kernel_type      = has_gamma ? HTP_DSV4_HC_POST_KERNEL_IDENTITY_RMS_MUL : HTP_DSV4_HC_POST_KERNEL_IDENTITY_RMS;
    kp.n_hvx            = n_hvx;
    kp.n_chunks         = n_chunks;
    kp.total_jobs       = n_tokens;
    kp.jobs_per_hvx     = (n_tokens + n_hvx - 1u) / n_hvx;
    kp.dma_block_chunks = n_chunks;
    kp.dma_row_stride   = row_size;
    kp.dma_buffer_size  = buf_size;
    kp.vtcm_size        = post_vtcm + 4u * row_size + 2u * buf_size * n_hvx;
    kp.rms_eps          = eps;
    kp.post_sigmoid     = post_sigmoid ? 1u : 0u;
    kp.post_pre_scale   = post_sigmoid ? pre_scale  : 1.0f;
    kp.post_post_scale  = post_sigmoid ? post_scale : 1.0f;
    kp.div_n_chunks     = init_fastdiv_values(n_chunks);
    kp.div_n_hvx        = init_fastdiv_values(n_hvx);
    memcpy(octx.kernel_params, &kp, sizeof(kp));

    reset_counters(dma0);
    uint64_t t0 = read_pcycles();
    int st = op_dsv4_hc_post(&octx);
    uint64_t tot_cyc = (read_pcycles() - t0) - g_dma_cyc;
    CHECK(st == HTP_STATUS_OK, "hc_post rms failed st=%d (nt=%u gamma=%d ov=%d)", st, (unsigned) n_tokens, (int) has_gamma, (int) overlap_x);

    double max_err0 = 0.0, max_err1 = 0.0;
    for (uint32_t t = 0; t < n_tokens; ++t) {
        for (uint32_t s = 0; s < 4u; ++s) {
            float p = g_hc_post[t * 4u + s];
            if (post_sigmoid) p = (float) (ref_sigmoid((double) p * pre_scale) * post_scale);
            float sum_sq = 0.0f;
            for (uint32_t c = 0; c < n_embd; ++c) {
                float ref0 = g_hc_x[(size_t) t * n_embd + c] * p
                           + g_hc_res[((size_t) t * 4u + s) * n_embd + c];
                float got0 = g_hc_dst0[((size_t) t * 4u + s) * n_embd + c];
                float e0 = fabsf(got0 - ref0);
                if (e0 > max_err0) max_err0 = e0;
                sum_sq += ref0 * ref0;
            }
            float scale = 1.0f / sqrtf(sum_sq / (float) n_embd + eps);
            for (uint32_t c = 0; c < n_embd; ++c) {
                float ref0 = g_hc_x[(size_t) t * n_embd + c] * p
                           + g_hc_res[((size_t) t * 4u + s) * n_embd + c];
                float ref1 = ref0 * scale * (has_gamma ? g_hc_gamma[(size_t) s * n_embd + c] : 1.0f);
                float got1 = g_hc_dst1[((size_t) t * 4u + s) * n_embd + c];
                float e1 = fabsf(got1 - ref1);
                if (e1 > max_err1) max_err1 = e1;
            }
        }
    }
    CHECK(max_err0 < 2e-5 && max_err1 < 1e-4,
          "hc_post rms nt=%u gamma=%d ps=%d ov=%d err0=%.3e err1=%.3e",
          (unsigned) n_tokens, (int) has_gamma, (int) post_sigmoid, (int) overlap_x, max_err0, max_err1);

    if (print_bench) {
        printf("[BENCH] dsv4_hc_post_rms nt=%u gamma=%d ov=%d: max_th_cyc=%llu sum_cyc=%llu tot_cyc=%llu wq=%u(mt=%u) dma=%u(max_th=%u) err=(%.2e,%.2e)\n",
               (unsigned) n_tokens, (int) has_gamma, (int) overlap_x,
               (unsigned long long) g_wq_max_th_cyc,
               (unsigned long long) g_wq_sum_th_cyc,
               (unsigned long long) tot_cyc,
               (unsigned) g_wq_calls, (unsigned) g_wq_mt_calls, (unsigned) g_dma_pushes, (unsigned) g_dma_max_th, max_err0, max_err1);
        fflush(stdout);
    }
}

static void run_hc_post_identity_case(struct htp_context * ctx, dma_queue * dma0, uint32_t n_embd, uint32_t n_tokens, bool post_sigmoid, bool print_bench) {
    const uint32_t n_chunks = n_embd / 32u;
    const uint32_t row_size = n_embd * sizeof(float);
    const uint32_t n_hvx    = 4u;
    const float pre_scale = 0.25f, post_scale = 2.0f;

    for (uint32_t i = 0; i < n_tokens * n_embd; ++i) g_hc_x[i] = rng_f32(-2.0f, 2.0f);
    for (uint32_t i = 0; i < n_tokens * 4u * n_embd; ++i) g_hc_res[i] = rng_f32(-2.0f, 2.0f);
    for (uint32_t i = 0; i < n_tokens * 4u; ++i) g_hc_post[i] = rng_f32(-3.0f, 3.0f);
    memset(g_hc_dst0, 0xA5, (size_t) n_tokens * 4u * row_size);

    struct htp_tensor t_x, t_res, t_post, t_d0;
    init_f32_tensor(&t_x,    g_hc_x,    n_embd, n_tokens, 1, 1, 4u, row_size, n_tokens * row_size, n_tokens * row_size);
    init_f32_tensor(&t_res,  g_hc_res,  n_embd, 4u, n_tokens, 1, 4u, row_size, 4u * row_size, n_tokens * 4u * row_size);
    init_f32_tensor(&t_post, g_hc_post, 4u, n_tokens, 1, 1, 4u, 16u, n_tokens * 16u, n_tokens * 16u);
    init_f32_tensor(&t_d0,   g_hc_dst0, n_embd, 4u, n_tokens, 1, 4u, row_size, 4u * row_size, n_tokens * 4u * row_size);

    struct htp_ops_context octx;
    memset(&octx, 0, sizeof(octx));
    octx.ctx = ctx; octx.op = HTP_OP_DSV4_HC_POST;
    octx.src[0] = &t_x; octx.src[1] = &t_res; octx.src[2] = &t_post;
    octx.dsts[0] = &t_d0;
    octx.n_hvx = ctx->n_hvx; octx.n_hvx_div = ctx->n_hvx_div;

    const uint32_t total_jobs = n_tokens * n_chunks;
    const uint32_t block_chunks = n_chunks;
    const uint32_t buf_size = HTP_DSV4_HC_POST_ROWS * row_size;
    struct htp_dsv4_hc_post_kernel_params kp;
    memset(&kp, 0, sizeof(kp));
    kp.kernel_type      = HTP_DSV4_HC_POST_KERNEL_IDENTITY;
    kp.n_hvx            = n_hvx;
    kp.n_chunks         = n_chunks;
    kp.total_jobs       = total_jobs;
    kp.jobs_per_hvx     = (total_jobs + n_hvx - 1u) / n_hvx;
    kp.dma_block_chunks = block_chunks;
    kp.dma_row_stride   = row_size;
    kp.dma_buffer_size  = buf_size;
    kp.vtcm_size        = ((n_tokens * 16u + 127u) & ~127u) + 2u * buf_size * n_hvx;
    kp.post_sigmoid     = post_sigmoid ? 1u : 0u;
    kp.post_pre_scale   = post_sigmoid ? pre_scale  : 1.0f;
    kp.post_post_scale  = post_sigmoid ? post_scale : 1.0f;
    kp.div_n_chunks     = init_fastdiv_values(n_chunks);
    kp.div_n_hvx        = init_fastdiv_values(n_hvx);
    memcpy(octx.kernel_params, &kp, sizeof(kp));

    reset_counters(dma0);
    uint64_t t0 = read_pcycles();
    int st = op_dsv4_hc_post(&octx);
    uint64_t tot_cyc = (read_pcycles() - t0) - g_dma_cyc;
    CHECK(st == HTP_STATUS_OK, "hc_post identity failed st=%d", st);

    double max_err = 0.0;
    for (uint32_t t = 0; t < n_tokens; ++t) {
        for (uint32_t s = 0; s < 4u; ++s) {
            double p = (double) g_hc_post[t * 4u + s];
            if (post_sigmoid) p = ref_sigmoid(p * pre_scale) * post_scale;
            for (uint32_t c = 0; c < n_embd; ++c) {
                double ref = (double) g_hc_x[(size_t) t * n_embd + c] * p
                           + (double) g_hc_res[((size_t) t * 4u + s) * n_embd + c];
                double err = fabs((double) g_hc_dst0[((size_t) t * 4u + s) * n_embd + c] - ref);
                if (err > max_err) max_err = err;
            }
        }
    }
    CHECK(max_err < 2e-5, "hc_post identity nt=%u ps=%d max_err=%.3e", (unsigned) n_tokens, (int) post_sigmoid, max_err);
    if (print_bench) {
        printf("[BENCH] dsv4_hc_post_id nt=%u ps=%d: max_th_cyc=%llu sum_cyc=%llu tot_cyc=%llu wq=%u dma=%u max_err=%.2e\n",
               (unsigned) n_tokens, (int) post_sigmoid,
               (unsigned long long) g_wq_max_th_cyc,
               (unsigned long long) g_wq_sum_th_cyc,
               (unsigned long long) tot_cyc,
               (unsigned) g_wq_calls, (unsigned) g_dma_pushes, max_err);
    }
}

// ---------------------------------------------------------------------------
// 3. UNARY SCALE+SILU / SILU / SCALE+SIGMOID+SCALE tests & benchmark
// ---------------------------------------------------------------------------
static void run_unary_case(
        struct htp_context * ctx,
        dma_queue * dma0,
        uint32_t op,
        uint32_t ne0,
        uint32_t nrows,
        uint32_t flags,
        float pre_scale,
        float post_scale,
        bool inplace,
        bool print_bench) {
    const uint32_t row_bytes = ne0 * sizeof(float);
    const uint32_t n_hvx = (nrows < 4u) ? nrows : 4u;
    for (uint32_t i = 0; i < ne0 * nrows; ++i) {
        g_un_src[i] = rng_f32(-6.0f, 6.0f);
    }
    if (ne0 * nrows >= 8u) {
        // Inject boundary values to test clamping & saturation
        g_un_src[0] = -100.0f;
        g_un_src[1] = -87.0f;
        g_un_src[2] = -85.0f;
        g_un_src[3] = 0.0f;
        g_un_src[4] = 85.0f;
        g_un_src[5] = 87.0f;
        g_un_src[6] = 100.0f;
        g_un_src[7] = -0.0f;
    }
    static float src_bak[8 * 2048];
    memcpy(src_bak, g_un_src, (size_t) ne0 * nrows * sizeof(float));

    float * dst_ptr = inplace ? g_un_src : g_un_dst;
    if (!inplace) memset(g_un_dst, 0xA5, (size_t) ne0 * nrows * sizeof(float));

    struct htp_tensor t_src, t_dst;
    init_f32_tensor(&t_src, g_un_src, ne0, nrows, 1, 1, 4u, row_bytes, nrows * row_bytes, nrows * row_bytes);
    init_f32_tensor(&t_dst, dst_ptr,  ne0, nrows, 1, 1, 4u, row_bytes, nrows * row_bytes, nrows * row_bytes);

    struct htp_ops_context octx;
    memset(&octx, 0, sizeof(octx));
    octx.ctx = ctx; octx.op = op;
    octx.src[0] = &t_src; octx.dsts[0] = &t_dst;
    octx.n_hvx = ctx->n_hvx; octx.n_hvx_div = ctx->n_hvx_div;
    octx.op_params[15] = (int32_t) flags;
    if (op == HTP_OP_SCALE) {
        memcpy(&octx.op_params[0], &pre_scale, sizeof(float));
        memcpy(&octx.op_params[1], &post_scale, sizeof(float));
    } else {
        memcpy(&octx.op_params[1], &pre_scale, sizeof(float));
        memcpy(&octx.op_params[2], &post_scale, sizeof(float));
    }

    const uint32_t block = (nrows + n_hvx - 1u) / n_hvx;
    struct htp_unary_vtcm_layout L;
    htp_unary_vtcm_layout_build(&L, op, row_bytes, row_bytes, 0, sizeof(float), 0, block, false, n_hvx);

    struct htp_unary_kernel_params kp;
    memset(&kp, 0, sizeof(kp));
    kp.n_hvx         = n_hvx;
    kp.src0_contig   = 1u;
    kp.src1_contig   = 1u;
    kp.col_tile      = 0u;
    kp.block         = block;
    kp.vtcm_size     = (uint32_t) L.total_bytes;
    kp.tiles_per_row = 1u;
    kp.div_ne01      = init_fastdiv_values(nrows);
    kp.div_ne02      = init_fastdiv_values(1u);
    kp.div_ne012     = init_fastdiv_values(nrows);
    kp.div_tpr       = init_fastdiv_values(1u);
    memcpy(octx.kernel_params, &kp, sizeof(kp));

    reset_counters(dma0);
    uint64_t t0 = read_pcycles();
    int st = op_unary(&octx);
    uint64_t tot_cyc = (read_pcycles() - t0) - g_dma_cyc;
    CHECK(st == HTP_STATUS_OK, "unary op=%u [%u,%u] failed st=%d", (unsigned) op, (unsigned) ne0, (unsigned) nrows, st);

    const uint32_t total_el = ne0 * nrows;
    const uint32_t step = (total_el > 2048u) ? 17u : 1u;
    double max_err = 0.0;
    for (uint32_t i = 0; i < total_el; i += (i < 64u ? 1u : step)) {
        double x = (double) src_bak[i];
        double ref;
        if (op == HTP_OP_SCALE) {
            ref = x * (double) pre_scale + (double) post_scale;
        } else {
            if (flags & HTP_UNARY_FLAG_PRE_SCALE) x *= (double) pre_scale;
            ref = (op == HTP_OP_UNARY_SILU) ? ref_silu(x) : ref_sigmoid(x);
            if (op == HTP_OP_UNARY_SIGMOID && (flags & HTP_UNARY_FLAG_POST_SCALE)) ref *= (double) post_scale;
        }
        double err = fabs((double) dst_ptr[i] - ref);
        if (err > max_err) max_err = err;
    }
    const double tol = (op == HTP_OP_UNARY_SILU) ? 2e-4 : ((op == HTP_OP_SCALE) ? 1e-4 : 2e-5);
    CHECK(max_err < tol, "unary op=%u [%u,%u] flags=0x%x ip=%d max_err=%.3e >= %.1e",
          (unsigned) op, (unsigned) ne0, (unsigned) nrows, (unsigned) flags, (int) inplace, max_err, tol);

    if (print_bench) {
        const char * nm = (op == HTP_OP_UNARY_SILU) ? "SILU" : ((op == HTP_OP_SCALE) ? "SCALE" : "SIGMOID");
        printf("[BENCH] unary op=%s [%u,%u] flags=0x%x ip=%d: max_th_cyc=%llu tot_cyc=%llu wq=%u(mt=%u) dma=%u max_err=%.2e\n",
               nm, (unsigned) ne0, (unsigned) nrows, (unsigned) flags, (int) inplace,
               (unsigned long long) g_wq_max_th_cyc,
               (unsigned long long) tot_cyc,
               (unsigned) g_wq_calls, (unsigned) g_wq_mt_calls, (unsigned) g_dma_pushes, max_err);
    }
}

int main(void) {
    uint8_t * vtcm_ptr = g_vtcm_fallback;
    size_t    vtcm_sz  = sizeof(g_vtcm_fallback);
#ifdef __hexagon__
    hexagon_sim_init_timer();
    hexagon_sim_start_timer();
    SIM_ACQUIRE_HVX;
    SIM_SET_HVX_DOUBLE_MODE;
    uint64_t vtcm_pa = ((uint64_t) __rdcfg(__vtcm_base)) << 16;
    if (vtcm_pa != 0) {
        uint32_t vtcm_va = (uint32_t) vtcm_pa;
        add_translation_extended(50, (void *) (uintptr_t) vtcm_va, vtcm_pa, PAGE_1M, 0xFu, 0x4u, 0u, 0u, 3u);
        vtcm_ptr = (uint8_t *) (uintptr_t) vtcm_va;
        vtcm_sz  = 1024u * 1024u;
    }
#endif

    dma_queue dma0;
    memset(&dma0, 0, sizeof(dma0));

    struct htp_context ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.vtcm_base  = vtcm_ptr;
    ctx.vtcm_size  = vtcm_sz;
    ctx.n_hvx      = 4u;
    ctx.n_hvx_div  = init_fastdiv_values(4u);
    ctx.mdev.count = 0u; // real single-HTP default
    ctx.mdev.idx   = 0u;
    ctx.dma[0]     = &dma0;

    printf("=== 1. SSM_CONV ===\n");
    // C=2048, n_hvx=1 matches exact per-thread Qwen4 slice (C=8192 / 4 HVX = 2048 ch/thread)
    run_ssm_conv_direct_snap_case(&ctx, &dma0, 2048, 6, 1, 1, 6, false, true,  true);
    run_ssm_conv_direct_snap_case(&ctx, &dma0, 6144, 6, 4, 1, 6, false, true,  true);
    run_ssm_conv_direct_snap_case(&ctx, &dma0, 6144, 6, 4, 1, 6, true,  true,  true);
    run_ssm_conv_direct_snap_case(&ctx, &dma0, 4096, 6, 4, 0, 6, false, false, false);
    run_ssm_conv_direct_snap_case(&ctx, &dma0, 2048, 2, 4, 1, 2, false, true,  false);
    run_ssm_conv_direct_snap_case(&ctx, &dma0, 2048, 3, 4, 1, 3, true,  true,  false);
    run_ssm_conv_direct_snap_case(&ctx, &dma0, 2048, 5, 4, 1, 5, false, true,  false);
    run_ssm_conv_direct_snap_case(&ctx, &dma0, 2048, 8, 4, 1, 8, false, true,  false);
    // Tail-channel regression: C % (32 * n_hvx) != 0 (C=224, n_hvx=4 => tail thread n_vecs=1 < row_vecs=2)
    run_ssm_conv_direct_snap_case(&ctx, &dma0,  224, 6, 4, 1, 3, false, false, false);
    run_ssm_conv_direct_snap_case(&ctx, &dma0,  224, 6, 4, 1, 0, false, false, false);
    run_ssm_conv_direct_snap_case(&ctx, &dma0,  224, 6, 4, 1, 6, false, true,  false);
    run_ssm_conv_direct1_case(&ctx, &dma0);

    printf("=== 2. DSV4_HC_POST ===\n");
    run_hc_post_rms_case(&ctx, &dma0, 2048, 6, true,  true,  false, true);
    run_hc_post_rms_case(&ctx, &dma0, 2048, 6, true,  true,  true,  true);
    run_hc_post_rms_case(&ctx, &dma0, 2048, 1, true,  true,  false, true);
    run_hc_post_rms_case(&ctx, &dma0, 2048, 2, true,  true,  false, false);
    run_hc_post_rms_case(&ctx, &dma0, 2048, 3, true,  true,  false, false);
    run_hc_post_rms_case(&ctx, &dma0, 2048, 4, true,  true,  false, false);
    run_hc_post_rms_case(&ctx, &dma0, 2048, 5, true,  true,  false, false);
    run_hc_post_rms_case(&ctx, &dma0, 2048, 8, true,  true,  false, false);
    run_hc_post_rms_case(&ctx, &dma0, 2048, 12, true, true,  false, false);
    run_hc_post_rms_case(&ctx, &dma0, 2048, 6, false, false, false, false);
    // Test stream-sharded 2-HVX mode (streams_per_th == 2)
    ctx.n_hvx = 2u; ctx.n_hvx_div = init_fastdiv_values(2u);
    run_hc_post_rms_case(&ctx, &dma0, 2048, 6, true,  true,  true,  false);
    run_hc_post_rms_case(&ctx, &dma0, 2048, 1, true,  true,  false, false);
    ctx.n_hvx = 4u; ctx.n_hvx_div = init_fastdiv_values(4u);
    run_hc_post_identity_case(&ctx, &dma0, 2048, 6, true,  true);
    run_hc_post_identity_case(&ctx, &dma0, 2048, 6, false, false);

    printf("=== 3. UNARY SCALE+SILU / SILU / SIGMOID / SCALE ===\n");
    run_unary_case(&ctx, &dma0, HTP_OP_UNARY_SILU,    256,  6, HTP_UNARY_FLAG_PRE_SCALE, 0.25f, 1.0f, false, true);
    run_unary_case(&ctx, &dma0, HTP_OP_UNARY_SILU,    256,  6, HTP_UNARY_FLAG_PRE_SCALE, 0.25f, 1.0f, true,  true);
    run_unary_case(&ctx, &dma0, HTP_OP_UNARY_SILU,    256,  1, HTP_UNARY_FLAG_PRE_SCALE, 0.25f, 1.0f, false, false);
    run_unary_case(&ctx, &dma0, HTP_OP_UNARY_SILU,    192,  6, HTP_UNARY_FLAG_PRE_SCALE, 0.25f, 1.0f, false, false);
    run_unary_case(&ctx, &dma0, HTP_OP_UNARY_SILU,     50,  6, HTP_UNARY_FLAG_PRE_SCALE, 0.25f, 1.0f, false, false);
    run_unary_case(&ctx, &dma0, HTP_OP_UNARY_SILU,    256,  6, 0u,                       1.0f,  1.0f, false, true);
    run_unary_case(&ctx, &dma0, HTP_OP_UNARY_SILU,   2048,  6, 0u,                       1.0f,  1.0f, false, true);
    run_unary_case(&ctx, &dma0, HTP_OP_UNARY_SIGMOID, 256,  6, HTP_UNARY_FLAG_PRE_SCALE | HTP_UNARY_FLAG_POST_SCALE, 0.25f, 2.0f, false, true);
    run_unary_case(&ctx, &dma0, HTP_OP_UNARY_SIGMOID,   4,  6, HTP_UNARY_FLAG_PRE_SCALE | HTP_UNARY_FLAG_POST_SCALE, 0.25f, 2.0f, false, false);
    run_unary_case(&ctx, &dma0, HTP_OP_SCALE,         256,  6, 0u,                       0.5f,  0.0f, false, true);
    run_unary_case(&ctx, &dma0, HTP_OP_SCALE,         256,  6, 0u,                       0.5f,  1.25f, true, false);
    run_unary_case(&ctx, &dma0, HTP_OP_SCALE,          50,  6, 0u,                       0.5f, -0.75f, false, false);

    if (g_failures > 0) {
        fprintf(stderr, "FAILED: %d check(s)\n", g_failures);
        return 1;
    }
    printf("PASS: test-htp-6row-opt-sim\n");
    return 0;
}
