// Multi-arch Hexagon simulator regression test for vendored sdcpp Audio VAE / 1D-conv
// HTP kernels:
//   1. HTP_IM2COL_KERNEL_1D_SINGLE_DMA & HTP_IM2COL_KERNEL_1D_CONV_DMA vs BLOCKED_DMA
//   2. HTP_MM_KERNEL_HVX_F16_SMALLK vs HVX_F16_F16_VTCM + DSP entry validation checks
//   3. HTP_OP_CONV1D (Mode 1/2, non-64B dst_oc_stride, odd OC/OW, dilation) vs
//      im2col(1D_CONV) + matmul(HVX_F16_F16_VTCM) + extended/bounds/VTCM rejections
//   4. HTP_OP_DWCONV1D (pad_mode 0/1, stride 1/2, odd ow, x1_mode 0..2,
//      filter_preload 0/1, shared/per-channel filter, non-64B nb[1]) vs exact
//      im2col(1D_SINGLE) + matmul(HVX_F16_F16_VTCM) + layout/preload/overflow rejections

#include <hexagon_standalone.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "sim-stubs.h"
#include "hex-common.h"
#include "hex-fastdiv.h"
#include "htp-ctx.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "im2col-ops.h"
#include "matmul-ops.h"
#include "conv1d-ops.h"
#include "dwconv1d-ops.h"

// Stubs for unrelated symbols referenced only from unused matmul paths in matmul-ops.c.
struct htp_gather_rows_params;
int htp_gather_rows(struct htp_ops_context * octx, const struct htp_tensor * a,
                    const struct htp_tensor * b, const struct htp_gather_rows_params * kp, uint32_t n_threads) {
    (void) octx; (void) a; (void) b; (void) kp; (void) n_threads;
    return HTP_STATUS_NO_SUPPORT;
}

static uint8_t * g_vtcm = NULL;
static const size_t g_vtcm_size = 2 * 1024 * 1024;
static dma_queue g_dma[HTP_MAX_NTHREADS];
static int       g_failures = 0;

static void init_hw_vtcm(void) {
    if (g_vtcm != NULL) return;
    const uint64_t vtcm_pa = ((uint64_t) __rdcfg(__vtcm_base)) << 16;
    const uint32_t vtcm_va = (uint32_t) vtcm_pa;
    if (vtcm_va == 0) {
        fputs("Hexagon simulator did not configure VTCM\n", stderr);
        exit(EXIT_FAILURE);
    }
    add_translation_extended(1, (void *) (uintptr_t) vtcm_va, vtcm_pa, PAGE_4M, 7, 6, 0, 0, 3);
    g_vtcm = (uint8_t *) (uintptr_t) vtcm_va;
    memset(g_vtcm, 0, g_vtcm_size);
}

#define CHECK(cond, fmt, ...)                                                        \
    do {                                                                             \
        if (!(cond)) {                                                               \
            printf("FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__);    \
            g_failures++;                                                            \
            return;                                                                  \
        }                                                                            \
    } while (0)

static float det_val(uint32_t seed, uint32_t idx, float scale) {
    uint32_t x = (idx + 1u) * 2654435761u ^ seed;
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    float u = (float) (x & 0xFFFFu) / 32768.0f - 1.0f;
    return u * scale;
}

static uint32_t f32_bits(float v) {
    uint32_t b = 0;
    memcpy(&b, &v, sizeof(b));
    return b;
}

static void init_ctx(struct htp_context * ctx, uint32_t n_threads, size_t vtcm_size) {
    memset(ctx, 0, sizeof(*ctx));
    memset(g_dma, 0, sizeof(g_dma));
    ctx->vtcm_base     = g_vtcm;
    ctx->vtcm_size     = vtcm_size;
    ctx->n_threads     = n_threads;
    ctx->n_threads_div = init_fastdiv_values(n_threads);
    ctx->mdev.idx      = 0;
    ctx->mdev.count    = 1;
    ctx->mdev.count_div = init_fastdiv_values(1);
    for (uint32_t i = 0; i < HTP_MAX_NTHREADS; ++i) {
        ctx->dma[i] = &g_dma[i];
    }
}

static void make_tensor(struct htp_tensor * t, void * ptr, uint32_t type,
                        uint32_t ne0, uint32_t ne1, uint32_t ne2, uint32_t ne3,
                        uint32_t nb0, uint32_t nb1, uint32_t nb2, uint32_t nb3,
                        uint32_t size_bytes) {
    memset(t, 0, sizeof(*t));
    t->data  = (uint64_t) (uintptr_t) ptr;
    t->type  = type;
    t->ne[0] = ne0; t->ne[1] = ne1; t->ne[2] = ne2; t->ne[3] = ne3;
    t->nb[0] = nb0; t->nb[1] = nb1; t->nb[2] = nb2; t->nb[3] = nb3;
    t->size  = size_bytes;
}

static uint32_t gcd_u32(uint32_t a, uint32_t b) {
    while (b != 0u) {
        uint32_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

// Shared test buffers (aligned to 128B; sized conservatively for fast sim execution).
static float    g_x[16 * 128]           __attribute__((aligned(128)));
static float    g_xpad[16 * 160]        __attribute__((aligned(128)));
static float    g_w[16 * 16 * 12]       __attribute__((aligned(128)));
static uint16_t g_im_ref[16 * 128 * 64] __attribute__((aligned(128)));
static uint16_t g_im_tst[16 * 128 * 64] __attribute__((aligned(128)));
static float    g_mm_ref[16 * 128 + 64] __attribute__((aligned(128)));
static float    g_mm_tst[16 * 128 + 64] __attribute__((aligned(128)));

// Build htp_im2col_kernel_params for BLOCKED_DMA, 1D_SINGLE_DMA, or 1D_CONV_DMA.
static bool build_im2col_kp(struct htp_im2col_kernel_params * kp, uint32_t ktype,
                            uint32_t N, uint32_t IC, uint32_t IW, uint32_t KW,
                            uint32_t s0, uint32_t p0, uint32_t d0, uint32_t OW,
                            uint32_t n_threads) {
    memset(kp, 0, sizeof(*kp));
    const uint32_t P = IC * KW;
    const uint32_t owb = OW < 64u ? OW : 64u;
    const uint32_t wb = (owb - 1u) * s0 + (KW - 1u) * d0 + 1u;
    const uint32_t nbpr = (OW + owb - 1u) / owb;
    const uint32_t src_row_bytes = hex_round_up(IC * wb * sizeof(float), 256u);
    const uint32_t dst_row_bytes = hex_round_up(owb * P * 2u, 256u);

    uint32_t src_per_thread = 0;
    uint32_t dst_per_thread = hex_round_up(2u * dst_row_bytes, 256u);

    if (ktype == HTP_IM2COL_KERNEL_BLOCKED_DMA) {
        src_per_thread = 2u * src_row_bytes + hex_round_up(64u * sizeof(float), 256u);
    } else if (ktype == HTP_IM2COL_KERNEL_1D_SINGLE_DMA) {
        const uint32_t w_round = hex_round_up(wb, 64u);
        const uint32_t c16_bytes = hex_round_up(w_round * 2u + 128u, 128u);
        const uint32_t period = 64u / gcd_u32(KW, 64u);
        const uint32_t scratch = hex_round_up(c16_bytes + period * 128u, 128u);
        src_per_thread = hex_round_up(2u * src_row_bytes + scratch, 256u);
        kp->single_c16_bytes    = c16_bytes;
        kp->single_table_period = period;
    } else if (ktype == HTP_IM2COL_KERNEL_1D_CONV_DMA) {
        const uint32_t mode = (P % 64u == 0u) ? 1u : 2u;
        const uint32_t phases = (mode == 1u) ? ((P + 63u) >> 6) : (64u / gcd_u32(P, 64u));
        const uint32_t x_round = hex_round_up(IC * wb, 64u);
        const uint32_t c16_bytes = x_round * 2u;
        const uint32_t extra_tbl = mode == 2u ? hex_round_up(phases * sizeof(uint32_t), 128u) : 0u;
        const uint32_t scratch = hex_round_up(c16_bytes + phases * 128u + extra_tbl, 256u);
        src_per_thread = 2u * src_row_bytes + scratch;
        kp->conv_c16_bytes    = c16_bytes;
        kp->conv_table_phases = phases;
        kp->conv_mode         = mode;
    } else {
        return false;
    }

    kp->kernel_type          = ktype;
    kp->is_2d                = 0;
    kp->is_3d                = 0;
    kp->n_threads            = (uint8_t) n_threads;
    kp->off_src              = 0;
    kp->off_dst              = src_per_thread * n_threads;
    kp->src_bytes_per_thread = src_per_thread;
    kp->dst_bytes_per_thread = dst_per_thread;
    kp->vtcm_size            = (src_per_thread + dst_per_thread) * n_threads;
    kp->src_row_bytes        = src_row_bytes;
    kp->dst_row_bytes        = dst_row_bytes;
    kp->owb                  = owb;
    kp->wb                   = wb;
    kp->nbpr                 = nbpr;
    kp->N                    = N;
    kp->IC                   = IC;
    kp->ID = 1; kp->IH = 1; kp->IW = IW;
    kp->KD = 1; kp->KH = 1; kp->KW = KW;
    kp->OD = 1; kp->OH = 1; kp->OW = OW;
    kp->patch_stride         = P;
    kp->total_rows           = N;
    return kp->vtcm_size <= g_vtcm_size;
}

static int run_im2col_once(struct htp_context * ctx, uint32_t ktype,
                           float * x, uint32_t x_ch_stride, float * w, uint16_t * dst,
                           uint32_t N, uint32_t IC, uint32_t IW, uint32_t KW,
                           uint32_t s0, uint32_t p0, uint32_t d0, uint32_t OW,
                           uint32_t n_threads) {
    struct htp_tensor tw, tx, td;
    const uint32_t P = IC * KW;
    make_tensor(&tw, w, HTP_TYPE_F32, KW, IC, 1, 1, 4, KW * 4, P * 4, P * 4, P * 4);
    if (N > 1u && IC == 1u) {
        make_tensor(&tx, x, HTP_TYPE_F32, IW, 1, N, 1, 4, x_ch_stride, x_ch_stride, N * x_ch_stride, N * x_ch_stride);
        make_tensor(&td, dst, HTP_TYPE_F16, P, OW, N, 1, 2, P * 2, OW * P * 2, N * OW * P * 2, N * OW * P * 2);
    } else {
        make_tensor(&tx, x, HTP_TYPE_F32, IW, IC, 1, 1, 4, x_ch_stride, IC * x_ch_stride, IC * x_ch_stride, IC * x_ch_stride);
        make_tensor(&td, dst, HTP_TYPE_F16, P, OW, 1, 1, 2, P * 2, OW * P * 2, OW * P * 2, OW * P * 2);
    }
    struct htp_im2col_kernel_params kp;
    if (!build_im2col_kp(&kp, ktype, N, IC, IW, KW, s0, p0, d0, OW, n_threads)) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }
    struct htp_ops_context octx;
    memset(&octx, 0, sizeof(octx));
    octx.ctx          = ctx;
    octx.op           = HTP_OP_IM2COL;
    octx.src[0]       = &tw;
    octx.src[1]       = &tx;
    octx.dst          = &td;
    octx.op_params[0] = (int32_t) s0;
    octx.op_params[1] = 0;
    octx.op_params[2] = (int32_t) p0;
    octx.op_params[3] = 0;
    octx.op_params[4] = (int32_t) d0;
    octx.op_params[5] = 0;
    octx.op_params[6] = 0; // is_2D = false
    memcpy(octx.kernel_params, &kp, sizeof(kp));
    return op_im2col(&octx);
}

static int run_mm_f16_generic(struct htp_context * ctx,
                              uint16_t * a_f16, float * b_f32, float * dst_f32,
                              uint32_t K, uint32_t M, uint32_t N_cols, uint32_t C,
                              uint32_t dst_col_stride, uint32_t dst_batch_stride,
                              uint32_t n_threads) {
    struct htp_tensor ta, tb, td;
    make_tensor(&ta, a_f16, HTP_TYPE_F16, K, M, C, 1,
                2, K * 2, M * K * 2, C * M * K * 2, C * M * K * 2);
    make_tensor(&tb, b_f32, HTP_TYPE_F32, K, N_cols, C, 1,
                4, K * 4, N_cols * K * 4, C * N_cols * K * 4, C * N_cols * K * 4);
    make_tensor(&td, dst_f32, HTP_TYPE_F32, M, N_cols, C, 1,
                4, dst_col_stride, dst_batch_stride, C * dst_batch_stride, C * dst_batch_stride);

    struct htp_mm_kernel_params kp;
    memset(&kp, 0, sizeof(kp));
    const uint32_t row_size = hex_round_up(K * 2u, 128u);
    const uint32_t src0_spad = hex_round_up(row_size * 4u, 256u);
    const uint32_t src1_spad = hex_round_up(row_size * N_cols * C + 512u, 256u);
    const uint32_t dst_spad  = hex_round_up(M * N_cols * 4u + 256u, 256u);
    kp.kernel_type    = HTP_MM_KERNEL_HVX_F16_F16_VTCM;
    kp.n_hmx          = 0;
    kp.n_threads      = (uint8_t) n_threads;
    kp.n_prefetch     = 2;
    kp.div_ne1        = init_fastdiv_values(N_cols);
    kp.div_ne12       = init_fastdiv_values(C);
    kp.div_ne12_ne1   = init_fastdiv_values(C * N_cols);
    kp.div_r2         = init_fastdiv_values(1);
    kp.div_r3         = init_fastdiv_values(1);
    kp.act_row_size   = (int32_t) row_size;
    kp.vtcm_src0_size = (int32_t) (src0_spad * n_threads);
    kp.vtcm_act_size  = (int32_t) src1_spad;
    kp.vtcm_dst_size  = (int32_t) (dst_spad * n_threads);
    kp.vtcm_size      = kp.vtcm_src0_size + kp.vtcm_act_size + kp.vtcm_dst_size;

    struct htp_ops_context octx;
    memset(&octx, 0, sizeof(octx));
    octx.ctx    = ctx;
    octx.op     = HTP_OP_MUL_MAT;
    octx.src[0] = &ta;
    octx.src[1] = &tb;
    octx.dst    = &td;
    memcpy(octx.kernel_params, &kp, sizeof(kp));
    return op_matmul(&octx);
}

static int run_mm_smallk(struct htp_context * ctx,
                         uint16_t * a_f16, float * b_f32, float * dst_f32,
                         uint32_t K, uint32_t M, uint32_t C,
                         uint32_t dst_batch_stride, uint32_t n_threads) {
    struct htp_tensor ta, tb, td;
    make_tensor(&ta, a_f16, HTP_TYPE_F16, K, M, C, 1,
                2, K * 2, M * K * 2, C * M * K * 2, C * M * K * 2);
    make_tensor(&tb, b_f32, HTP_TYPE_F32, K, 1, C, 1,
                4, K * 4, K * 4, C * K * 4, C * K * 4);
    make_tensor(&td, dst_f32, HTP_TYPE_F32, M, 1, C, 1,
                4, dst_batch_stride, dst_batch_stride, C * dst_batch_stride, C * dst_batch_stride);

    struct htp_mm_kernel_params kp;
    memset(&kp, 0, sizeof(kp));
    const uint32_t chunk_rows = 32u;
    const uint32_t in_bytes   = hex_round_up(chunk_rows * K * 2u + 128u, 256u);
    const uint32_t out_bytes  = hex_round_up(chunk_rows * 4u + 128u, 256u);
    const uint32_t act_bytes  = 512u;
    kp.kernel_type    = HTP_MM_KERNEL_HVX_F16_SMALLK;
    kp.n_hmx          = 0;
    kp.n_threads      = (uint8_t) n_threads;
    kp.m_chunk        = (int32_t) chunk_rows;
    kp.act_row_size   = (int32_t) (K * 2u);
    kp.vtcm_src0_size = (int32_t) in_bytes;
    kp.vtcm_dst_size  = (int32_t) out_bytes;
    kp.vtcm_act_size  = (int32_t) act_bytes;
    kp.vtcm_size      = (int32_t) ((2u * in_bytes + 2u * out_bytes + act_bytes) * n_threads);

    struct htp_ops_context octx;
    memset(&octx, 0, sizeof(octx));
    octx.ctx    = ctx;
    octx.op     = HTP_OP_MUL_MAT;
    octx.src[0] = &ta;
    octx.src[1] = &tb;
    octx.dst    = &td;
    memcpy(octx.kernel_params, &kp, sizeof(kp));
    return op_matmul(&octx);
}

// ---------------------------------------------------------------------------
// 1. 1D im2col fast paths vs BLOCKED_DMA
// ---------------------------------------------------------------------------
static void test_im2col_1d(void) {
    struct htp_context ctx;
    init_ctx(&ctx, 4, g_vtcm_size);

    // 1a. 1D_SINGLE_DMA (N=3, IC=1, KW=12, s0=1 & s0=2, p0=5)
    for (uint32_t s0 = 1u; s0 <= 2u; ++s0) {
        const uint32_t N = 3u, IW = 65u, KW = 12u, p0 = 5u;
        const uint32_t OW = (IW + 2u * p0 - (KW - 1u) - 1u) / s0 + 1u;
        for (uint32_t i = 0; i < N * IW; ++i) g_x[i] = det_val(0x101u + s0, i, 3.0f);
        for (uint32_t i = 0; i < KW; ++i) g_w[i] = det_val(0x201u, i, 1.0f);
        memset(g_im_ref, 0x5A, sizeof(g_im_ref));
        memset(g_im_tst, 0xA5, sizeof(g_im_tst));

        CHECK(run_im2col_once(&ctx, HTP_IM2COL_KERNEL_BLOCKED_DMA,
                              g_x, IW * 4u, g_w, g_im_ref, N, 1u, IW, KW, s0, p0, 1u, OW, 4u) == HTP_STATUS_OK,
              "im2col BLOCKED_DMA failed s0=%u", (unsigned) s0);
        CHECK(run_im2col_once(&ctx, HTP_IM2COL_KERNEL_1D_SINGLE_DMA,
                              g_x, IW * 4u, g_w, g_im_tst, N, 1u, IW, KW, s0, p0, 1u, OW, 4u) == HTP_STATUS_OK,
              "im2col 1D_SINGLE_DMA failed s0=%u", (unsigned) s0);
        const uint32_t tot = N * OW * KW;
        for (uint32_t i = 0; i < tot; ++i) {
            CHECK(g_im_ref[i] == g_im_tst[i],
                  "im2col 1D_SINGLE mismatch s0=%u idx=%u ref=0x%04x tst=0x%04x",
                  (unsigned) s0, (unsigned) i, g_im_ref[i], g_im_tst[i]);
        }
    }

    // 1b. 1D_CONV_DMA Mode 1 (IC=16, KW=4 => P=64) & Mode 2 (IC=6, KW=7 => P=42)
    struct { uint32_t ic, kw, iw, s0, p0, d0; } cases[2] = {
        { 16u, 4u, 70u, 1u, 1u, 1u },
        {  6u, 7u, 65u, 2u, 3u, 1u },
    };
    for (int ci = 0; ci < 2; ++ci) {
        const uint32_t IC = cases[ci].ic, KW = cases[ci].kw, IW = cases[ci].iw;
        const uint32_t s0 = cases[ci].s0, p0 = cases[ci].p0, d0 = cases[ci].d0;
        const uint32_t OW = (IW + 2u * p0 - d0 * (KW - 1u) - 1u) / s0 + 1u;
        for (uint32_t i = 0; i < IC * IW; ++i) g_x[i] = det_val(0x301u + (uint32_t) ci, i, 2.5f);
        for (uint32_t i = 0; i < IC * KW; ++i) g_w[i] = det_val(0x401u + (uint32_t) ci, i, 1.0f);
        memset(g_im_ref, 0x5A, sizeof(g_im_ref));
        memset(g_im_tst, 0xA5, sizeof(g_im_tst));

        CHECK(run_im2col_once(&ctx, HTP_IM2COL_KERNEL_BLOCKED_DMA,
                              g_x, IW * 4u, g_w, g_im_ref, 1u, IC, IW, KW, s0, p0, d0, OW, 4u) == HTP_STATUS_OK,
              "im2col conv BLOCKED failed ci=%d", ci);
        CHECK(run_im2col_once(&ctx, HTP_IM2COL_KERNEL_1D_CONV_DMA,
                              g_x, IW * 4u, g_w, g_im_tst, 1u, IC, IW, KW, s0, p0, d0, OW, 4u) == HTP_STATUS_OK,
              "im2col 1D_CONV_DMA failed ci=%d", ci);
        const uint32_t tot = OW * IC * KW;
        for (uint32_t i = 0; i < tot; ++i) {
            CHECK(g_im_ref[i] == g_im_tst[i],
                  "im2col 1D_CONV mismatch ci=%d idx=%u ref=0x%04x tst=0x%04x",
                  ci, (unsigned) i, g_im_ref[i], g_im_tst[i]);
        }
    }
    static float oversized_x[512 * 64] __attribute__((aligned(128)));
    CHECK(run_im2col_once(&ctx, HTP_IM2COL_KERNEL_1D_CONV_DMA,
                          oversized_x, 64u * 4u, g_w, g_im_tst, 1u, 512u, 64u, 3u, 1u, 1u, 1u, 64u, 1u)
              == HTP_STATUS_INVAL_PARAMS,
          "im2col must reject an oversized gather region before writing output");
    printf("  test_im2col_1d: PASS\n");
}

// ---------------------------------------------------------------------------
// 2. HTP_MM_KERNEL_HVX_F16_SMALLK parity + entry rejections
// ---------------------------------------------------------------------------
static void test_smallk_matmul(void) {
    struct htp_context ctx;
    init_ctx(&ctx, 4, g_vtcm_size);

    const uint32_t ks[] = { 1u, 7u, 12u, 31u, 63u };
    const uint32_t ms[] = { 1u, 7u, 33u, 65u };
    for (uint32_t ki = 0; ki < 5u; ++ki) {
        for (uint32_t mi = 0; mi < 4u; ++mi) {
            const uint32_t K = ks[ki], M = ms[mi], C = 3u;
            const uint32_t dst_bstride = (M + 1u) * 4u; // non-64B batch stride
            for (uint32_t i = 0; i < C * M * K; ++i) {
                __fp16 h = (__fp16) det_val(0x501u + ki * 17u + mi, i, 2.0f);
                memcpy(&g_im_ref[i], &h, 2);
            }
            for (uint32_t i = 0; i < C * K; ++i) {
                g_w[i] = det_val(0x601u + ki * 13u + mi, i, 2.0f);
            }
            for (uint32_t i = 0; i < C * (M + 1u) + 8u; ++i) {
                g_mm_ref[i] = -333.5f;
                g_mm_tst[i] = -333.5f;
            }
            CHECK(run_mm_f16_generic(&ctx, g_im_ref, g_w, g_mm_ref, K, M, 1u, C,
                                     dst_bstride, dst_bstride, 4u) == HTP_STATUS_OK,
                  "generic mm failed K=%u M=%u", (unsigned) K, (unsigned) M);
            const int status = run_mm_smallk(&ctx, g_im_ref, g_w, g_mm_tst, K, M, C,
                                              dst_bstride, 4u);
            if (__HVX_ARCH__ < 79) {
                CHECK(status == HTP_STATUS_NO_SUPPORT, "smallk must use the generic kernel on this architecture");
                return;
            }
            CHECK(status == HTP_STATUS_OK,
                  "smallk mm failed K=%u M=%u", (unsigned) K, (unsigned) M);
            for (uint32_t c = 0; c < C; ++c) {
                for (uint32_t r = 0; r < M; ++r) {
                    const uint32_t idx = c * (M + 1u) + r;
                    CHECK(f32_bits(g_mm_ref[idx]) == f32_bits(g_mm_tst[idx]),
                          "smallk mismatch K=%u M=%u c=%u r=%u ref=%g tst=%g",
                          (unsigned) K, (unsigned) M, (unsigned) c, (unsigned) r,
                          g_mm_ref[idx], g_mm_tst[idx]);
                }
                CHECK(f32_bits(g_mm_tst[c * (M + 1u) + M]) == f32_bits(-333.5f),
                      "smallk sentinel clobbered K=%u M=%u c=%u", (unsigned) K, (unsigned) M, (unsigned) c);
            }
        }
    }

    // Rejection checks for hvx_mm_smallk_batched
    struct htp_tensor ta, tb, td;
    make_tensor(&ta, g_im_ref, HTP_TYPE_F16, 12, 16, 2, 1, 2, 24, 384, 768, 768);
    make_tensor(&tb, g_w,      HTP_TYPE_F32, 12,  1, 2, 1, 4, 48,  48,  96,  96);
    make_tensor(&td, g_mm_tst, HTP_TYPE_F32, 16,  1, 2, 1, 4, 64,  64, 128, 128);
    struct htp_mm_kernel_params kp;
    memset(&kp, 0, sizeof(kp));
    kp.kernel_type    = HTP_MM_KERNEL_HVX_F16_SMALLK;
    kp.n_threads      = 4;
    kp.m_chunk        = 16;
    kp.vtcm_src0_size = 1024;
    kp.vtcm_dst_size  = 1024;
    kp.vtcm_act_size  = 512;
    kp.vtcm_size      = 4 * (2 * 1024 + 2 * 1024 + 512);

    struct htp_ops_context octx;
    memset(&octx, 0, sizeof(octx));
    octx.ctx = &ctx; octx.op = HTP_OP_MUL_MAT;
    octx.src[0] = &ta; octx.src[1] = &tb; octx.dst = &td;

    // 1) n_threads == 0 & > ctx.n_threads
    struct htp_mm_kernel_params bad = kp;
    bad.n_threads = 0; memcpy(octx.kernel_params, &bad, sizeof(bad));
    CHECK(op_matmul(&octx) == HTP_STATUS_INVAL_PARAMS, "smallk accepted n_threads=0");
    bad.n_threads = 8; memcpy(octx.kernel_params, &bad, sizeof(bad));
    CHECK(op_matmul(&octx) == HTP_STATUS_INVAL_PARAMS, "smallk accepted n_threads>ctx");

    // 2) vtcm_act_size < 512
    bad = kp; bad.vtcm_act_size = 256; memcpy(octx.kernel_params, &bad, sizeof(bad));
    CHECK(op_matmul(&octx) == HTP_STATUS_INVAL_PARAMS, "smallk accepted vtcm_act_size<512");

    // 3) VTCM budget too small
    struct htp_context small_ctx;
    init_ctx(&small_ctx, 4, 4096);
    octx.ctx = &small_ctx;
    memcpy(octx.kernel_params, &kp, sizeof(kp));
    CHECK(op_matmul(&octx) == HTP_STATUS_VTCM_TOO_SMALL, "smallk accepted undersized VTCM");
    octx.ctx = &ctx;

    // 4) shape/stride mismatches (act->ne[0], dst->ne[0], dst->ne[1], act->nb[0]) & null data
    struct htp_tensor tb_bad = tb; tb_bad.ne[0] = 10; octx.src[1] = &tb_bad;
    CHECK(op_matmul(&octx) == HTP_STATUS_NO_SUPPORT, "smallk accepted act->ne[0] mismatch");
    tb_bad = tb; tb_bad.nb[0] = 8; octx.src[1] = &tb_bad;
    CHECK(op_matmul(&octx) == HTP_STATUS_NO_SUPPORT, "smallk accepted act->nb[0]!=4");
    octx.src[1] = &tb;
    struct htp_tensor td_bad = td; td_bad.ne[0] = 15; octx.dst = &td_bad;
    CHECK(op_matmul(&octx) == HTP_STATUS_NO_SUPPORT, "smallk accepted dst->ne[0] mismatch");
    td_bad = td; td_bad.ne[1] = 2; octx.dst = &td_bad;
    CHECK(op_matmul(&octx) == HTP_STATUS_NO_SUPPORT, "smallk accepted dst->ne[1]!=1");
    octx.dst = &td;
    struct htp_tensor ta_null = ta; ta_null.data = 0; octx.src[0] = &ta_null;
    CHECK(op_matmul(&octx) == HTP_STATUS_INVAL_PARAMS, "smallk accepted null src0->data");

    printf("  test_smallk_matmul: PASS\n");
}

// ---------------------------------------------------------------------------
// 3. HTP_OP_CONV1D parity (Mode 1/2, non-64B dst_oc_stride, dilation) + rejections
// ---------------------------------------------------------------------------
static void test_op_conv1d(void) {
    struct htp_context ctx;
    init_ctx(&ctx, 4, g_vtcm_size);

    struct { uint32_t ic, oc, kw, iw, s0, p0, d0; } cases[3] = {
        { 16u, 9u, 4u, 70u, 1u, 1u, 1u }, // Mode 1 (K=64), OW=69 -> dst_oc_stride=276B (non-64B), odd OC
        {  6u, 7u, 7u, 65u, 2u, 3u, 1u }, // Mode 2 (K=42), OW=33 -> dst_oc_stride=132B (non-64B), odd OC/OW
        {  4u, 5u, 5u, 40u, 1u, 4u, 2u }, // Mode 2 with dilation=2, OW=40 -> 160B (non-64B)
    };
    for (int ci = 0; ci < 3; ++ci) {
        const uint32_t IC = cases[ci].ic, OC = cases[ci].oc, KW = cases[ci].kw;
        const uint32_t IW = cases[ci].iw, s0 = cases[ci].s0, p0 = cases[ci].p0, d0 = cases[ci].d0;
        const uint32_t OW = (IW + 2u * p0 - d0 * (KW - 1u) - 1u) / s0 + 1u;
        const uint32_t K  = IC * KW;
        for (uint32_t i = 0; i < IC * IW; ++i) g_x[i] = det_val(0x701u + (uint32_t) ci, i, 2.0f);
        for (uint32_t i = 0; i < OC * K; ++i)  g_w[i] = det_val(0x801u + (uint32_t) ci, i, 0.75f);
        for (uint32_t i = 0; i < OC * OW + 16u; ++i) {
            g_mm_ref[i] = -777.5f;
            g_mm_tst[i] = -777.5f;
        }

        // Baseline: im2col(1D_CONV_DMA) -> matmul(HVX_F16_F16_VTCM)
        CHECK(run_im2col_once(&ctx, HTP_IM2COL_KERNEL_1D_CONV_DMA,
                              g_x, IW * 4u, g_w, g_im_ref, 1u, IC, IW, KW, s0, p0, d0, OW, 4u) == HTP_STATUS_OK,
              "conv1d ref im2col failed ci=%d", ci);
        CHECK(run_mm_f16_generic(&ctx, g_im_ref, g_w, g_mm_ref, K, OW, OC, 1u,
                                 OW * 4u, OC * OW * 4u, 4u) == HTP_STATUS_OK,
              "conv1d ref mm failed ci=%d", ci);

        // Fused op_conv1d
        struct htp_conv1d_kernel_params kp;
        CHECK(htp_conv1d_plan_build(IW, OW, IC, OC, KW, s0, p0, d0,
                                    IW * 4u, K * 4u, OW * 4u, 4u, g_vtcm_size, &kp),
              "htp_conv1d_plan_build failed ci=%d", ci);
        struct htp_tensor tx, tw, td;
        make_tensor(&tx, g_x,      HTP_TYPE_F32, IW, IC, 1, 1, 4, IW * 4u, IC * IW * 4u, IC * IW * 4u, IC * IW * 4u);
        make_tensor(&tw, g_w,      HTP_TYPE_F32, KW, IC, OC, 1, 4, KW * 4u, K * 4u, OC * K * 4u, OC * K * 4u);
        make_tensor(&td, g_mm_tst, HTP_TYPE_F32, OW, OC, 1, 1, 4, OW * 4u, OC * OW * 4u, OC * OW * 4u, OC * OW * 4u);

        struct htp_ops_context octx;
        memset(&octx, 0, sizeof(octx));
        octx.ctx = &ctx; octx.op = HTP_OP_CONV1D;
        octx.src[0] = &tx; octx.src[1] = &tw; octx.dst = &td;
        memcpy(octx.kernel_params, &kp, sizeof(kp));
        CHECK(op_conv1d(&octx) == HTP_STATUS_OK, "op_conv1d failed ci=%d", ci);

        for (uint32_t i = 0; i < OC * OW; ++i) {
            CHECK(f32_bits(g_mm_ref[i]) == f32_bits(g_mm_tst[i]),
                  "op_conv1d mismatch ci=%d idx=%u ref=%g tst=%g", ci, (unsigned) i, g_mm_ref[i], g_mm_tst[i]);
        }
        CHECK(f32_bits(g_mm_tst[OC * OW]) == f32_bits(-777.5f),
              "op_conv1d sentinel clobbered ci=%d", ci);
    }

    // Rejection checks for op_conv1d
    struct htp_conv1d_kernel_params kp;
    CHECK(htp_conv1d_plan_build(70u, 69u, 16u, 9u, 4u, 1u, 1u, 1u,
                                70u * 4u, 64u * 4u, 69u * 4u, 4u, g_vtcm_size, &kp),
          "plan_build failed for rejection setup");
    struct htp_tensor tx, tw, td;
    make_tensor(&tx, g_x,      HTP_TYPE_F32, 70, 16, 1, 1, 4, 70 * 4, 16 * 70 * 4, 16 * 70 * 4, 16 * 70 * 4);
    make_tensor(&tw, g_w,      HTP_TYPE_F32,  4, 16, 9, 1, 4,  4 * 4, 64 * 4, 9 * 64 * 4, 9 * 64 * 4);
    make_tensor(&td, g_mm_tst, HTP_TYPE_F32, 69,  9, 1, 1, 4, 69 * 4, 9 * 69 * 4, 9 * 69 * 4, 9 * 69 * 4);
    struct htp_ops_context octx;
    memset(&octx, 0, sizeof(octx));
    octx.ctx = &ctx; octx.op = HTP_OP_CONV1D;
    octx.src[0] = &tx; octx.src[1] = &tw; octx.dst = &td;
    memcpy(octx.kernel_params, &kp, sizeof(kp));

    // Extended (DMA64) dst address must be rejected!
    struct htp_tensor td_ext = td;
    td_ext.data = (1ULL << 36) | 0x1000ULL;
    octx.dst = &td_ext;
    CHECK(op_conv1d(&octx) == HTP_STATUS_NO_SUPPORT, "op_conv1d accepted extended dst");

    // Null dst data, misaligned dst data, undersized dst->size
    struct htp_tensor td_bad = td;
    td_bad.data = 0; octx.dst = &td_bad;
    CHECK(op_conv1d(&octx) == HTP_STATUS_INVAL_PARAMS, "op_conv1d accepted null dst->data");
    td_bad = td; td_bad.data += 2u; octx.dst = &td_bad;
    CHECK(op_conv1d(&octx) == HTP_STATUS_INVAL_PARAMS, "op_conv1d accepted unaligned dst->data");
    td_bad = td; td_bad.size = 64u; octx.dst = &td_bad;
    CHECK(op_conv1d(&octx) == HTP_STATUS_INVAL_PARAMS, "op_conv1d accepted undersized dst->size");
    octx.dst = &td;

    // Bad gather_period & undersized VTCM
    struct htp_conv1d_kernel_params kp_bad = kp;
    kp_bad.gather_period = kp.gather_period + 1u;
    memcpy(octx.kernel_params, &kp_bad, sizeof(kp_bad));
    CHECK(op_conv1d(&octx) == HTP_STATUS_INVAL_PARAMS, "op_conv1d accepted bad gather_period");
    memcpy(octx.kernel_params, &kp, sizeof(kp));

    struct htp_context tiny_ctx;
    init_ctx(&tiny_ctx, 4, 2048);
    octx.ctx = &tiny_ctx;
    CHECK(op_conv1d(&octx) == HTP_STATUS_VTCM_TOO_SMALL, "op_conv1d accepted tiny VTCM");

    printf("  test_op_conv1d: PASS\n");
}

// ---------------------------------------------------------------------------
// 4. HTP_OP_DWCONV1D parity (pad_mode 0/1, stride 1/2, odd ow, x1_mode 0..2,
//    filter_preload 0/1, shared/per-ch filter, non-64B nb[1]) + rejections
// ---------------------------------------------------------------------------
static void test_op_dwconv1d(void) {
    struct htp_context ctx;
    init_ctx(&ctx, 4, g_vtcm_size);

    struct {
        uint32_t C, IW, K, stride, pad, pad_mode, x1_mode, preload, shared_flt;
    } cases[6] = {
        { 3u, 66u, 12u, 1u, 5u, 0u, 1u, 1u, 0u }, // zero pad, s1, odd ow=65 (non-64B nb[1]=260B), x1_mode=1, preload=1
        { 3u, 66u, 12u, 1u, 5u, 0u, 1u, 0u, 1u }, // zero pad, s1, odd ow=65, x1_mode=1, preload=0, shared filter
        { 3u, 71u, 12u, 2u, 5u, 0u, 1u, 1u, 0u }, // zero pad, s2, odd ow=35 (non-64B nb[1]=140B), x1_mode=1, preload=1
        { 3u, 33u, 12u, 1u, 5u, 1u, 1u, 1u, 1u }, // replicate pad, s1, odd ow=33, x1_mode=1, preload=1, shared filter
        { 3u, 65u, 12u, 2u, 5u, 1u, 2u, 0u, 1u }, // replicate pad, s2, odd ow=33 (C*OW=99), x1_mode=2 (global last), preload=0
        { 4u, 64u,  7u, 1u, 3u, 0u, 0u, 1u, 0u }, // zero pad, s1, even ow=64, x1_mode=0, preload=1, per-ch filter
    };

    for (int ci = 0; ci < 6; ++ci) {
        const uint32_t C        = cases[ci].C;
        const uint32_t IW       = cases[ci].IW;
        const uint32_t K        = cases[ci].K;
        const uint32_t stride   = cases[ci].stride;
        const uint32_t pad      = cases[ci].pad;
        const uint32_t pad_mode = cases[ci].pad_mode;
        const uint32_t x1_mode  = cases[ci].x1_mode;
        const uint32_t preload  = cases[ci].preload;
        const uint32_t shared   = cases[ci].shared_flt;
        // For pad_mode=1 (replicate): left=pad, right=(stride==1 ? K-1-pad : K-1-pad)
        const uint32_t pad_r    = (pad_mode == 1u) ? (K - 1u - pad) : pad;
        const uint32_t OW       = (IW + pad + pad_r - (K - 1u) - 1u) / stride + 1u;
        const uint32_t x_stride = (IW + 1u) * 4u; // deliberately non-64B & > IW*4
        const uint32_t o_stride = OW * 4u;        // non-64B for odd OW

        for (uint32_t c = 0; c < C; ++c) {
            for (uint32_t t = 0; t < IW; ++t) {
                g_x[c * (IW + 1u) + t] = det_val(0x901u + (uint32_t) ci * 11u + c, t, 2.0f);
            }
            g_x[c * (IW + 1u) + IW] = 999.25f; // padding canary
        }
        for (uint32_t c = 0; c < C; ++c) {
            for (uint32_t k = 0; k < K; ++k) {
                g_w[c * K + k] = det_val(0xA01u + (uint32_t) ci * 7u + (shared ? 0u : c), k, 0.5f);
            }
        }

        // Reference via im2col(1D_SINGLE_DMA) + matmul(HVX_F16_F16_VTCM)
        if (pad_mode == 0u) {
            CHECK(run_im2col_once(&ctx, HTP_IM2COL_KERNEL_1D_SINGLE_DMA,
                                  g_x, x_stride, g_w, g_im_ref, C, 1u, IW, K, stride, pad, 1u, OW, 4u) == HTP_STATUS_OK,
                  "dw ref im2col zero failed ci=%d", ci);
        } else {
            const uint32_t iw_p = IW + pad + pad_r;
            for (uint32_t c = 0; c < C; ++c) {
                const float * xc = g_x + c * (IW + 1u);
                float * dstc = g_xpad + c * iw_p;
                for (uint32_t t = 0; t < iw_p; ++t) {
                    int32_t idx = (int32_t) t - (int32_t) pad;
                    if (idx < 0) idx = 0;
                    if (idx >= (int32_t) IW) idx = (int32_t) IW - 1;
                    dstc[t] = xc[idx];
                }
            }
            CHECK(run_im2col_once(&ctx, HTP_IM2COL_KERNEL_1D_SINGLE_DMA,
                                  g_xpad, iw_p * 4u, g_w, g_im_ref, C, 1u, iw_p, K, stride, 0u, 1u, OW, 4u) == HTP_STATUS_OK,
                  "dw ref im2col rep failed ci=%d", ci);
        }

        for (uint32_t i = 0; i < C * OW + 16u; ++i) {
            g_mm_ref[i] = -555.5f;
            g_mm_tst[i] = -555.5f;
        }
        if (x1_mode == 2u) {
            // Flattened single-batch matmul: only the very last global output (C*OW - 1) is unpaired.
            CHECK(run_mm_f16_generic(&ctx, g_im_ref, g_w, g_mm_ref, K, C * OW, 1u, 1u,
                                     C * OW * 4u, C * OW * 4u, 4u) == HTP_STATUS_OK,
                  "dw ref mm flat failed ci=%d", ci);
        } else {
            CHECK(run_mm_f16_generic(&ctx, g_im_ref, g_w, g_mm_ref, K, OW, 1u, C,
                                     o_stride, o_stride, 4u) == HTP_STATUS_OK,
                  "dw ref mm batched failed ci=%d", ci);
        }

        // Run op_dwconv1d
        struct htp_dwconv1d_kernel_params kp;
        memset(&kp, 0, sizeof(kp));
        kp.n_threads        = 4u;
        kp.kernel           = K;
        kp.iw               = IW;
        kp.ow               = OW;
        kp.channels         = C;
        kp.stride           = stride;
        kp.pad              = pad;
        kp.pad_mode         = pad_mode;
        kp.filter_ch_stride = shared ? 0u : (K * 4u);
        kp.x_ch_stride      = x_stride;
        kp.out_ch_stride    = o_stride;
        kp.tile_out         = 32u;
        kp.x1_mode          = x1_mode;
        kp.filter_preload   = preload;
        kp.filter_bytes     = preload ? ((shared ? K : C * K) * 4u) : 0u;
        struct htp_dwconv1d_vtcm_layout L;
        htp_dwconv1d_vtcm_layout_build(&kp, &L);
        kp.vtcm_per_thread  = (uint32_t) L.total;
        kp.vtcm_bytes       = (uint32_t) (L.total * kp.n_threads);

        struct htp_tensor tx, tf, td;
        make_tensor(&tx, g_x,      HTP_TYPE_F32, IW, C, 1, 1, 4, x_stride, C * x_stride, C * x_stride, C * x_stride);
        make_tensor(&tf, g_w,      HTP_TYPE_F32, K, shared ? 1u : C, 1, 1, 4, K * 4u, C * K * 4u, C * K * 4u, C * K * 4u);
        make_tensor(&td, g_mm_tst, HTP_TYPE_F32, OW, C, 1, 1, 4, o_stride, C * o_stride, C * o_stride, C * o_stride);

        struct htp_ops_context octx;
        memset(&octx, 0, sizeof(octx));
        octx.ctx = &ctx; octx.op = HTP_OP_DWCONV1D;
        octx.src[0] = &tx; octx.src[1] = &tf; octx.dst = &td;
        memcpy(octx.kernel_params, &kp, sizeof(kp));
        const int status = op_dwconv1d(&octx);
        if (__HVX_ARCH__ < 79) {
            CHECK(status == HTP_STATUS_NO_SUPPORT, "depthwise convolution must use unfused kernels on this architecture");
            return;
        }
        CHECK(status == HTP_STATUS_OK, "op_dwconv1d failed ci=%d", ci);

        for (uint32_t i = 0; i < C * OW; ++i) {
            CHECK(f32_bits(g_mm_ref[i]) == f32_bits(g_mm_tst[i]),
                  "op_dwconv1d mismatch ci=%d idx=%u ref=%g tst=%g", ci, (unsigned) i, g_mm_ref[i], g_mm_tst[i]);
        }
        CHECK(f32_bits(g_mm_tst[C * OW]) == f32_bits(-555.5f),
              "op_dwconv1d sentinel clobbered ci=%d", ci);
    }

    // Rejection checks for op_dwconv1d
    struct htp_dwconv1d_kernel_params kp;
    memset(&kp, 0, sizeof(kp));
    kp.n_threads = 4; kp.kernel = 12; kp.iw = 64; kp.ow = 64; kp.channels = 4;
    kp.stride = 1; kp.pad = 5; kp.pad_mode = 0; kp.filter_ch_stride = 48;
    kp.x_ch_stride = 256; kp.out_ch_stride = 256; kp.tile_out = 32;
    kp.x1_mode = 0; kp.filter_preload = 1; kp.filter_bytes = 4 * 12 * 4;
    struct htp_dwconv1d_vtcm_layout L;
    htp_dwconv1d_vtcm_layout_build(&kp, &L);
    kp.vtcm_per_thread = (uint32_t) L.total;
    kp.vtcm_bytes      = (uint32_t) (L.total * 4u);

    struct htp_tensor tx, tf, td;
    make_tensor(&tx, g_x,      HTP_TYPE_F32, 64, 4, 1, 1, 4, 256, 1024, 1024, 1024);
    make_tensor(&tf, g_w,      HTP_TYPE_F32, 12, 4, 1, 1, 4,  48,  192,  192,  192);
    make_tensor(&td, g_mm_tst, HTP_TYPE_F32, 64, 4, 1, 1, 4, 256, 1024, 1024, 1024);
    struct htp_ops_context octx;
    memset(&octx, 0, sizeof(octx));
    octx.ctx = &ctx; octx.op = HTP_OP_DWCONV1D;
    octx.src[0] = &tx; octx.src[1] = &tf; octx.dst = &td;

    // 1) filter_preload > 1
    struct htp_dwconv1d_kernel_params bad = kp;
    bad.filter_preload = 2; memcpy(octx.kernel_params, &bad, sizeof(bad));
    CHECK(op_dwconv1d(&octx) == HTP_STATUS_INVAL_PARAMS, "dwconv1d accepted filter_preload=2");

    // 2) filter_bytes too small / misaligned when preload==1
    bad = kp; bad.filter_bytes = 16; memcpy(octx.kernel_params, &bad, sizeof(bad));
    CHECK(op_dwconv1d(&octx) == HTP_STATUS_INVAL_PARAMS, "dwconv1d accepted undersized filter_bytes");
    bad = kp; bad.filter_bytes = kp.filter_bytes + 2u; memcpy(octx.kernel_params, &bad, sizeof(bad));
    CHECK(op_dwconv1d(&octx) == HTP_STATUS_INVAL_PARAMS, "dwconv1d accepted unaligned filter_bytes");

    // 3) vtcm_per_thread < L.total
    bad = kp; bad.vtcm_per_thread = (uint32_t) L.total - 256u; memcpy(octx.kernel_params, &bad, sizeof(bad));
    CHECK(op_dwconv1d(&octx) == HTP_STATUS_INVAL_PARAMS || op_dwconv1d(&octx) == HTP_STATUS_VTCM_TOO_SMALL,
          "dwconv1d accepted vtcm_per_thread < L.total");

    // 4) total_tasks64 > UINT32_MAX
    bad = kp; bad.channels = 0x80000000u; bad.filter_preload = 0; bad.filter_bytes = 0; bad.filter_ch_stride = 0;
    memcpy(octx.kernel_params, &bad, sizeof(bad));
    CHECK(op_dwconv1d(&octx) == HTP_STATUS_INVAL_PARAMS, "dwconv1d accepted total_tasks64 > UINT32_MAX");

    // 5) null tensor data
    struct htp_tensor tx_null = tx; tx_null.data = 0; octx.src[0] = &tx_null;
    memcpy(octx.kernel_params, &kp, sizeof(kp));
    CHECK(op_dwconv1d(&octx) == HTP_STATUS_INVAL_PARAMS, "dwconv1d accepted null src0->data");

    printf("  test_op_dwconv1d: PASS\n");
}

int main(void) {
    init_hw_vtcm();
    test_im2col_1d();
    test_smallk_matmul();
    test_op_conv1d();
    test_op_dwconv1d();
    if (g_failures != 0) {
        printf("test-sdcpp-audio-vae-sim: FAIL (%d failures)\n", g_failures);
        return 1;
    }
    printf("test-sdcpp-audio-vae-sim (arch=v%d): PASS\n", __HVX_ARCH__);
    return 0;
}
