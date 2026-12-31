// Differential Hexagon simulator test: fused VAE QKV epilogue (production
// op_matmul_qk_norm -> hmx_mm_op_matmul_vae_qk_rope, epi mode 5) versus the
// real unfused production op chain
//   op_matmul (MUL_MAT+ADD: widen_f16 + bias)
//   -> contiguous per-head q|k|v chunk copies (graph CONT)
//   -> op_unary (weightless RMS_NORM)
//   -> op_rope_apply (sliced-view partial RoPE, half_dim=24)
//   -> tail layout copy + concat
//   -> op_cpy (nn f32->f16 k concat cast; permuted-view v cast)
// Both paths consume identical deterministic HMX tiles (stubbed core dot).
// Compiled with the production DSP flags (-fvectorize -flto -O2
// -mllvm -enable-xqf-gen=true) so codegen hazards surface as well.

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "sim-stubs.h"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "htp-ctx.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "matmul-ops.h"
#include "rope-apply-ops.h"
#include "cpy-ops.h"
#include "unary-ops.h"

int op_matmul(struct htp_ops_context * octx);
int op_matmul_qk_norm(struct htp_ops_context * octx);
int op_rope_apply(struct htp_ops_context * octx);
int op_cpy(struct htp_ops_context * octx);
int op_unary(struct htp_ops_context * octx);

#define VK   64u
#define VHD  64u
#define VHALF 24u
#define VROT (2u * VHALF)
#define VNH  8u
#define VDIM (VNH * VHD)
#define VN   (3u * VDIM)
#define VMMAX 144u
#define VEPS 1e-5f
#define VNTH 4u

static uint8_t g_vtcm[8u * 1024u * 1024u] __attribute__((aligned(4096)));
static __fp16 g_wgt[VN * VK] __attribute__((aligned(128)));
static float  g_act[VMMAX * VK] __attribute__((aligned(128)));
static float  g_bias[VN] __attribute__((aligned(128)));
static float  g_pe[VMMAX * 16u * VHALF] __attribute__((aligned(128)));

static float  g_qkv_base[VN * VMMAX] __attribute__((aligned(128)));
static float  g_qkv_f[VN * VMMAX] __attribute__((aligned(128)));

static float  g_qcont[VDIM * VMMAX] __attribute__((aligned(128)));
static float  g_kcont[VDIM * VMMAX] __attribute__((aligned(128)));
static float  g_vcont[VDIM * VMMAX] __attribute__((aligned(128)));
static float  g_qrms[VDIM * VMMAX] __attribute__((aligned(128)));
static float  g_krms[VDIM * VMMAX] __attribute__((aligned(128)));
static float  g_rope48[VROT * VMMAX * VNH] __attribute__((aligned(128)));
static float  g_qout_b[VHD * VMMAX * VNH] __attribute__((aligned(128)));
static float  g_kconcat[VHD * VMMAX * VNH] __attribute__((aligned(128)));
static __fp16 g_kf16_b[VHD * VMMAX * VNH] __attribute__((aligned(128)));
static __fp16 g_vf16_b[VHD * VMMAX * VNH] __attribute__((aligned(128)));
static float  g_qout_f[VHD * VMMAX * VNH] __attribute__((aligned(128)));
static float  g_kout_f[VHD * VMMAX * VNH] __attribute__((aligned(128)));
static __fp16 g_kf16_f[VHD * VMMAX * VNH] __attribute__((aligned(128)));

static uint32_t g_rng = 0x9e3779b9u;
static uint32_t xorshift32(void) {
    uint32_t x = g_rng;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    g_rng = x;
    return x;
}
static float rand_f32(float scale) {
    // full-mantissa value in [-scale, scale]
    union { uint32_t u; float f; } v;
    v.u = (xorshift32() & 0x807FFFFFu) | (((xorshift32() % 11u) + 121u) << 23);
    float f = v.f;
    if (f > 1.0f) f = 1.0f;
    if (f < -1.0f) f = -1.0f;
    return f * scale;
}

static void init_inputs(int m) {
    for (int i = 0; i < (int) (VN * VK); ++i) g_wgt[i] = (__fp16) rand_f32(0.25f);
    for (int i = 0; i < m * (int) VK; ++i) g_act[i] = rand_f32(1.25f);
    for (int i = 0; i < (int) VN; ++i) g_bias[i] = rand_f32(0.75f);
    memset(g_pe, 0, sizeof(g_pe));
    for (int t = 0; t < m; ++t) {
        uint8_t * row = (uint8_t *) g_pe + (size_t) t * 16u * VHALF;
        for (uint32_t j = 0; j < VHALF; ++j) {
            float theta = (float) (t + 1) * 0.013f * (float) (j + 1) + 0.25f;
            *(float *) (row + (size_t) j * 16u)      = cosf(theta);
            *(float *) (row + (size_t) j * 16u + 8u) = sinf(theta);
        }
    }
}

static void init_ctx(struct htp_context * ctx, dma_queue * dmas) {
    memset(ctx, 0, sizeof(*ctx));
    ctx->vtcm_base     = g_vtcm;
    ctx->vtcm_size     = sizeof(g_vtcm);
    ctx->n_threads     = VNTH;
    ctx->n_threads_div = init_fastdiv_values(VNTH);
    for (uint32_t i = 0; i < VNTH; ++i) {
        dmas[i].head = 0;
        dmas[i].tail = 0;
        ctx->dma[i]  = &dmas[i];
    }
    ctx->hmx_enabled = true;
    ctx->hmx_queue   = (hmx_queue_t) (uintptr_t) 1;
    ctx->mdev.count  = 1;
}

static void reset_dma(struct htp_context * ctx, dma_queue * dmas) {
    for (uint32_t i = 0; i < VNTH; ++i) { dmas[i].head = 0; dmas[i].tail = 0; }
    for (int i = 0; i <= HTP_MAX_NTHREADS; ++i) {
        ctx->trace[i].count = 0;
        ctx->trace[i].max_events = 0;
        ctx->trace[i].events = NULL;
    }
}

static void set_tensor(struct htp_tensor * t, uint32_t type, void * data,
                       uint32_t ne0, uint32_t ne1, uint32_t ne2, uint32_t ne3,
                       uint32_t nb0, uint32_t nb1, uint32_t nb2, uint32_t nb3,
                       uint32_t size, uint32_t flags) {
    memset(t, 0, sizeof(*t));
    t->type = type;
    t->data = (uint64_t) (uintptr_t) data;
    t->ne[0] = ne0; t->ne[1] = ne1; t->ne[2] = ne2; t->ne[3] = ne3;
    t->nb[0] = nb0; t->nb[1] = nb1; t->nb[2] = nb2; t->nb[3] = nb3;
    t->size = size;
    t->flags = flags;
}

static bool build_mm_kp(struct htp_mm_kernel_params * kp, uint32_t m, int force_mc, int force_nc,
                        bool fused, bool tiled) {
    memset(kp, 0, sizeof(*kp));
    const bool pipeline = htp_mm_hmx_pipeline(m);
    const uint32_t aligned_tile = htp_mm_get_weight_aligned_tile_size(HTP_TYPE_F16);
    const size_t bias_size = (size_t) VN * sizeof(float);
    const size_t vtcm_budget = sizeof(g_vtcm);
    size_t mc = 0, nc = 0, vtcm = 0;
    int at = 0;
    if (!htp_mm_hmx_solve_2d_params(HTP_TYPE_F16, VK, 0, VN, hex_round_up(m, 32), m,
                                    VNTH, pipeline, false, aligned_tile, bias_size, tiled,
                                    vtcm_budget, HTP_MM_HMX_WREFILL_BYTES, 1, 0,
                                    &mc, &nc, &at, &vtcm,
                                    fused ? VHD : 0u, fused ? (uint32_t) (3u * VDIM) : 0u, 2u)) {
        return false;
    }
    if (force_mc > 0) mc = (size_t) force_mc;
    if (force_nc > 0) nc = (size_t) force_nc;
    if (mc == 0 || nc == 0 || (nc % VHD) != 0 || (VN % nc) != 0) return false;
    const size_t exact = htp_mm_hmx_get_2d_vtcm_size_n(HTP_TYPE_F16, VK, mc, nc, pipeline,
                                                       (uint32_t) at, aligned_tile, bias_size,
                                                       tiled, pipeline ? 2u : 1u);
    if (exact == 0 || exact > vtcm_budget) return false;
    uint32_t eps_bits = 0;
    memcpy(&eps_bits, &(float){ VEPS }, sizeof(eps_bits));
    kp->kernel_type       = HTP_MM_KERNEL_HMX_2D;
    kp->pipeline          = pipeline ? 1 : 0;
    kp->collapse          = 0;
    kp->n_hmx             = 1;
    kp->n_threads         = VNTH;
    kp->n_act_threads     = (uint8_t) at;
    kp->m_chunk           = (int32_t) mc;
    kp->n_chunk           = (int32_t) nc;
    kp->tile_size         = htp_mm_get_weight_tile_size(HTP_TYPE_F16);
    kp->aligned_tile_size = (int32_t) aligned_tile;
    kp->act_row_size      = htp_mm_q8_0_tiled_row_size(VK);
    kp->vtcm_size         = (int32_t) exact;
    kp->vtcm_bias_size    = (int32_t) bias_size;
    kp->div_n_act_threads = init_fastdiv_values(at);
    kp->div_ne00_padded   = init_fastdiv_values(VK);
    kp->div_ne12_ne1      = init_fastdiv_values(m);
    kp->div_ne1           = init_fastdiv_values(m);
    kp->div_r2            = init_fastdiv_values(1);
    kp->div_r3            = init_fastdiv_values(1);
    kp->div_ne12          = init_fastdiv_values(1);
    if (fused) {
        kp->epi_mode = HTP_MM_EPI_QKV_INTERLEAVED_QK_ROPE_V_F16;
        kp->epi_reserved[0] = HTP_MM_EPI_FLAG_INTERLEAVED_QKV | HTP_MM_EPI_FLAG_WEIGHTLESS_RMS |
                              HTP_MM_EPI_FLAG_BIAS | HTP_MM_EPI_FLAG_PARTIAL_ROPE;
        kp->epi_reserved[1] = (uint8_t) VHALF;
        kp->epi_dim         = VDIM;
        kp->epi_head_dim    = VHD;
        kp->epi_eps_bits    = eps_bits;
    }
    return true;
}

static void build_rms_kp(struct htp_unary_kernel_params * kp, uint32_t nrows) {
    memset(kp, 0, sizeof(*kp));
    const uint32_t nei = VHD;
    uint32_t nt = nrows < VNTH ? nrows : VNTH;
    kp->n_threads = nt;
    const size_t elem = sizeof(float);
    const size_t s_al = hex_round_up(nei * elem, 128);
    kp->src0_row_size_aligned = (uint32_t) s_al;
    kp->dst_row_size_aligned  = (uint32_t) s_al;
    struct htp_unary_vtcm_layout L;
    uint32_t col_tile = 0, vpt = 0;
    htp_unary_vtcm_layout_build(&L, HTP_OP_RMS_NORM, nei, nei, 0, false, nt, sizeof(g_vtcm), elem, &col_tile, &vpt);
    kp->col_tile = col_tile;
    kp->vtcm_row_per_thread = vpt;
    kp->vtcm_size = (uint32_t) L.total_bytes;
    kp->vtcm_src0_size_per_thread = (uint32_t) L.src0_bytes;
    kp->vtcm_src1_size_per_thread = 0;
    kp->vtcm_src2_size_per_thread = 0;
    kp->vtcm_dst_size_per_thread  = (uint32_t) L.dst_bytes;
    kp->vtcm_src0_size = (uint32_t) (L.src0_bytes * nt);
    kp->vtcm_src1_size = 0;
    kp->vtcm_src2_size = 0;
    kp->vtcm_dst_size  = (uint32_t) (L.dst_bytes * nt);
    kp->block = col_tile ? 0 : (uint32_t) ((L.src0_bytes / 2) / s_al);
    kp->div_ne01  = init_fastdiv_values(VNH);
    kp->div_ne02  = init_fastdiv_values(nrows / VNH);
    kp->div_ne012 = init_fastdiv_values(VNH * (nrows / VNH));
    kp->div_tpr   = init_fastdiv_values(1);
}

static void build_rope_kp(struct htp_rope_apply_kernel_params * kp, uint32_t m) {
    const uint32_t ne0 = VROT, ne1 = VNH, ne2 = m;
    const size_t row_bytes = (size_t) ne0 * sizeof(float);
    const size_t spad_bytes = (row_bytes + 127) & ~(size_t) 127;
    const size_t dst_row_bytes = row_bytes;
    const size_t spad_dst_bytes = spad_bytes;
    const uint32_t n_rows = ne1 * ne2;
    const uint32_t tok_per = (ne2 + VNTH - 1) / VNTH;
    memset(kp, 0, sizeof(*kp));
    kp->n_threads = VNTH;
    kp->n_rows = n_rows;
    kp->n_rows_per_thread = tok_per * ne1;
    kp->ne0 = ne0;
    kp->half_dim = ne0 / 2u;
    kp->ne2 = ne2;
    kp->ne1 = ne1;
    kp->interleaved = 0;
    kp->src0_row_stride = VHD * (uint32_t) sizeof(float);
    kp->src0_tok_stride = VNH * VHD * (uint32_t) sizeof(float);
    kp->src0_bat_stride = ne2 * VNH * VHD * (uint32_t) sizeof(float);
    kp->pe_row_stride = kp->half_dim * 16u;
    kp->pe_mat_stride = 16u;
    kp->pe_nb0 = 4u;
    kp->pe_nb1 = 8u;
    kp->spad_row_bytes = (uint32_t) spad_bytes;
    kp->spad_dst_row_bytes = (uint32_t) spad_dst_bytes;
    kp->dst_row_bytes = (uint32_t) dst_row_bytes;
    kp->dst_is_f16 = 0;
    kp->tok_tile = 1;  // spad_bytes != row_bytes (256 vs 192) -> cannot tile
    kp->vtcm_bytes = htp_rope_apply_vtcm_half_bytes(kp) * kp->n_threads * 2;
}

static void build_cpy_kp(struct htp_copy_kernel_params * kp, uint32_t ne0, uint32_t ne1, uint32_t ne2) {
    memset(kp, 0, sizeof(*kp));
    struct htp_copy_convert_vtcm_layout layout;
    htp_copy_convert_vtcm_layout_build(&layout, ne0, ne1, sizeof(float), sizeof(__fp16), VNTH);
    kp->kernel_type = HTP_COPY_KERNEL_SAMESHAPE_CONVERT;
    kp->src0_type_size = (uint8_t) sizeof(float);
    kp->dst_type_size  = (uint8_t) sizeof(__fp16);
    kp->total_elems = ne0 * ne1 * ne2;
    kp->total_rows  = ne1 * ne2;
    kp->n_threads   = (uint8_t) VNTH;
    kp->vtcm_size   = (uint32_t) layout.total_bytes;
    kp->u.convert.src0_buf_size = layout.src0_buf_size;
    kp->u.convert.dst_buf_size  = layout.dst_buf_size;
    kp->u.convert.spad0_size_per_thread = layout.spad0_size_per_thread;
    kp->u.convert.spad1_size_per_thread = layout.spad1_size_per_thread;
    kp->u.convert.src0_row_stride = layout.src0_row_stride;
    kp->u.convert.dst_row_stride  = layout.dst_row_stride;
    kp->u.convert.blk_rows  = layout.blk_rows;
    kp->u.convert.div_ne01  = init_fastdiv_values(ne1);
    kp->u.convert.div_ne02_ne01 = init_fastdiv_values(ne2 * ne1);
}

static int run_case(uint32_t m, int force_mc, int force_nc, bool tiled) {
    const size_t qkv_n = (size_t) VN * m;
    const size_t cont_n = (size_t) VDIM * m;
    struct htp_mm_kernel_params kp_base, kp_f;
    if (!build_mm_kp(&kp_base, m, force_mc, force_nc, false, tiled)) {
        printf("FAIL: build kp_base m=%u\n", m); return 1;
    }
    if (!build_mm_kp(&kp_f, m, force_mc, force_nc, true, tiled)) {
        printf("FAIL: build kp_f m=%u\n", m); return 1;
    }
    if (force_mc > 0 || force_nc > 0) {
        // rebuild to reflect forced chunks (already applied inside build_mm_kp)
    }
    printf("RUN m=%u mc=%d nc=%d pipe=%d at=%d vtcm=%d tiled=%d\n", m,
           (int) kp_f.m_chunk, (int) kp_f.n_chunk, (int) kp_f.pipeline,
           (int) kp_f.n_act_threads, (int) kp_f.vtcm_size, (int) tiled);
    if (kp_base.m_chunk != kp_f.m_chunk || kp_base.n_chunk != kp_f.n_chunk) {
        printf("NOTE: chunk config differs base (%d,%d) vs fused (%d,%d)\n",
               (int) kp_base.m_chunk, (int) kp_base.n_chunk, (int) kp_f.m_chunk, (int) kp_f.n_chunk);
    }

    dma_queue dmas[VNTH];
    memset(dmas, 0, sizeof(dmas));
    struct htp_context ctx;
    init_ctx(&ctx, dmas);

    init_inputs((int) m);
    memset(g_qkv_base, 0, qkv_n * sizeof(float));
    memset(g_qkv_f, 0, qkv_n * sizeof(float));
    memset(g_qout_b, 0xA5, sizeof(g_qout_b));
    memset(g_qout_f, 0xA5, sizeof(g_qout_f));
    memset(g_kf16_b, 0x3C, sizeof(g_kf16_b));
    memset(g_kf16_f, 0x3C, sizeof(g_kf16_f));
    memset(g_vf16_b, 0xC3, sizeof(g_vf16_b));

    // ---------------- fused op ----------------
    struct htp_tensor w_t, act_t, bias_t, pe_t, dst_f_t, dq_f_t, dk_f_t;
    set_tensor(&w_t, HTP_TYPE_F16, g_wgt, VK, VN, 1, 1,
               sizeof(__fp16), VK * sizeof(__fp16), 0, 0, (uint32_t) (VN * VK * sizeof(__fp16)),
               tiled ? HTP_TENSOR_REPACK : 0);
    set_tensor(&act_t, HTP_TYPE_F32, g_act, VK, m, 1, 1,
               sizeof(float), VK * sizeof(float), 0, 0, (uint32_t) (m * VK * sizeof(float)), 0);
    set_tensor(&bias_t, HTP_TYPE_F32, g_bias, VN, 1, 1, 1,
               sizeof(float), VN * sizeof(float), 0, 0, VN * sizeof(float), 0);
    set_tensor(&pe_t, HTP_TYPE_F32, g_pe, 2, 2, VHALF, m,
               sizeof(float), 2 * sizeof(float), 4 * sizeof(float), 16u * VHALF,
               (uint32_t) (m * 16u * VHALF), 0);
    set_tensor(&dst_f_t, HTP_TYPE_F32, g_qkv_f, VN, m, 1, 1,
               sizeof(float), VN * sizeof(float), 0, 0, (uint32_t) (qkv_n * sizeof(float)), 0);
    set_tensor(&dq_f_t, HTP_TYPE_F32, g_qout_f, VHD, m, VNH, 1,
               sizeof(float), VHD * sizeof(float), VHD * m * sizeof(float), 0,
               (uint32_t) (VHD * m * VNH * sizeof(float)), 0);
    set_tensor(&dk_f_t, HTP_TYPE_F32, g_kout_f, VHD, m, VNH, 1,
               sizeof(float), VHD * sizeof(float), VHD * m * sizeof(float), 0,
               (uint32_t) (VHD * m * VNH * sizeof(float)), 0);
    {
        struct htp_ops_context octx;
        memset(&octx, 0, sizeof(octx));
        octx.status = HTP_STATUS_OK;
        octx.ctx = &ctx;
        octx.op = HTP_OP_MUL_MAT_QK_NORM;
        octx.src[0] = &w_t;
        octx.src[1] = &act_t;
        octx.src[2] = &bias_t;
        octx.src[3] = &pe_t;
        octx.dsts[0] = &dst_f_t;
        octx.dsts[1] = &dq_f_t;
        octx.dsts[2] = &dk_f_t;
        memcpy(octx.kernel_params, &kp_f, sizeof(kp_f));
        reset_dma(&ctx, dmas);
        memset(g_vtcm, 0xCD, sizeof(g_vtcm));
        const int st = op_matmul_qk_norm(&octx);
        if (st != HTP_STATUS_OK) {
            printf("FAIL: fused status=%d m=%u\n", st, m); return 1;
        }
    }

    // ---------------- unfused production chain ----------------
    struct htp_tensor dst_b_t;
    set_tensor(&dst_b_t, HTP_TYPE_F32, g_qkv_base, VN, m, 1, 1,
               sizeof(float), VN * sizeof(float), 0, 0, (uint32_t) (qkv_n * sizeof(float)), 0);
    {
        struct htp_ops_context octx;
        memset(&octx, 0, sizeof(octx));
        octx.status = HTP_STATUS_OK;
        octx.ctx = &ctx;
        octx.op = HTP_OP_MUL_MAT;
        octx.src[0] = &w_t;
        octx.src[1] = &act_t;
        octx.src[2] = &bias_t;
        octx.dst = &dst_b_t;
        memcpy(octx.kernel_params, &kp_base, sizeof(kp_base));
        reset_dma(&ctx, dmas);
        memset(g_vtcm, 0xCD, sizeof(g_vtcm));
        const int st = op_matmul(&octx);
        if (st != HTP_STATUS_OK) {
            printf("FAIL: op_matmul status=%d m=%u\n", st, m); return 1;
        }
    }
    (void) cont_n;

    // Graph CONT chunk copies: [head_dim, n_heads, m] contiguous (token-major).
    for (uint32_t t = 0; t < m; ++t) {
        for (uint32_t h = 0; h < VNH; ++h) {
            for (uint32_t d = 0; d < VHD; ++d) {
                const size_t src_col_q = (size_t) 3u * VHD * h + d;
                const size_t src_col_k = src_col_q + VHD;
                const size_t src_col_v = src_col_q + 2u * VHD;
                const size_t dst_off = ((size_t) t * VNH + h) * VHD + d;
                g_qcont[dst_off] = g_qkv_base[src_col_q + (size_t) VN * t];
                g_kcont[dst_off] = g_qkv_base[src_col_k + (size_t) VN * t];
                g_vcont[dst_off] = g_qkv_base[src_col_v + (size_t) VN * t];
            }
        }
    }

    // Weightless RMS norm on q and k.
    struct htp_unary_kernel_params kp_rms;
    build_rms_kp(&kp_rms, VNH * m);
    {
        uint32_t eps_bits = 0;
        memcpy(&eps_bits, &(float){ VEPS }, sizeof(eps_bits));
        for (int pass = 0; pass < 2; ++pass) {
            struct htp_tensor src_t, dst_t;
            float * src_buf = pass == 0 ? g_qcont : g_kcont;
            float * dst_buf = pass == 0 ? g_qrms : g_krms;
            set_tensor(&src_t, HTP_TYPE_F32, src_buf, VHD, VNH, m, 1,
                       sizeof(float), VHD * sizeof(float), VHD * VNH * sizeof(float), 0,
                       (uint32_t) (VDIM * m * sizeof(float)), 0);
            set_tensor(&dst_t, HTP_TYPE_F32, dst_buf, VHD, VNH, m, 1,
                       sizeof(float), VHD * sizeof(float), VHD * VNH * sizeof(float), 0,
                       (uint32_t) (VDIM * m * sizeof(float)), 0);
            struct htp_ops_context octx;
            memset(&octx, 0, sizeof(octx));
            octx.ctx = &ctx;
            octx.op = HTP_OP_RMS_NORM;
            octx.op_params[0] = (int32_t) eps_bits;
            octx.src[0] = &src_t;
            octx.dst = &dst_t;
            memcpy(octx.kernel_params, &kp_rms, sizeof(kp_rms));
            reset_dma(&ctx, dmas);
            memset(g_vtcm, 0xCD, sizeof(g_vtcm));
            const int st = op_unary(&octx);
            if (st != HTP_STATUS_OK) {
                printf("FAIL: op_unary rms pass=%d status=%d m=%u\n", pass, st, m); return 1;
            }
        }
    }

    // Partial RoPE on q and k (sliced-view src0, half_dim 24, tail 16).
    struct htp_rope_apply_kernel_params kp_rope;
    build_rope_kp(&kp_rope, m);
    for (int pass = 0; pass < 2; ++pass) {
        float * rms_buf = pass == 0 ? g_qrms : g_krms;
        float * out_concat = pass == 0 ? g_qout_b : g_kconcat;
        struct htp_tensor src_t, pe_r, dst_r;
        set_tensor(&src_t, HTP_TYPE_F32, rms_buf, VROT, VNH, m, 1,
                   sizeof(float), VHD * sizeof(float), VHD * VNH * sizeof(float), 0,
                   (uint32_t) (VDIM * m * sizeof(float)), 0);
        set_tensor(&pe_r, HTP_TYPE_F32, g_pe, 2, 2, VHALF, m,
                   sizeof(float), 2 * sizeof(float), 4 * sizeof(float), 16u * VHALF,
                   (uint32_t) (m * 16u * VHALF), 0);
        set_tensor(&dst_r, HTP_TYPE_F32, g_rope48, VROT, m, VNH, 1,
                   sizeof(float), VROT * sizeof(float), VROT * m * sizeof(float), 0,
                   (uint32_t) (VROT * m * VNH * sizeof(float)), 0);
        struct htp_ops_context octx;
        memset(&octx, 0, sizeof(octx));
        octx.status = HTP_STATUS_OK;
        octx.ctx = &ctx;
        octx.op = HTP_OP_ROPE_APPLY;
        octx.src[0] = &src_t;
        octx.src[1] = &pe_r;
        octx.dst = &dst_r;
        memcpy(octx.kernel_params, &kp_rope, sizeof(kp_rope));
        reset_dma(&ctx, dmas);
        memset(g_vtcm, 0xCD, sizeof(g_vtcm));
        const int st = op_rope_apply(&octx);
        if (st != HTP_STATUS_OK) {
            printf("FAIL: op_rope_apply pass=%d status=%d m=%u\n", pass, st, m); return 1;
        }
        // CONCAT(rotated [48,m,32], permute(CONT(tail)) [16,m,32], dim 0).
        for (uint32_t h = 0; h < VNH; ++h) {
            for (uint32_t t = 0; t < m; ++t) {
                float * out_row = out_concat + ((size_t) h * m + t) * VHD;
                const float * rot_row = g_rope48 + ((size_t) h * m + t) * VROT;
                for (uint32_t d = 0; d < VROT; ++d) out_row[d] = rot_row[d];
                const float * rms_row = rms_buf + ((size_t) t * VNH + h) * VHD;
                for (uint32_t d = VROT; d < VHD; ++d) out_row[d] = rms_row[d];
            }
        }
    }

    // k CAST F32 [64,m,32] contiguous -> F16.
    struct htp_copy_kernel_params kp_cpy_k, kp_cpy_v;
    build_cpy_kp(&kp_cpy_k, VHD, m, VNH);
    {
        struct htp_tensor src_t, dst_t;
        set_tensor(&src_t, HTP_TYPE_F32, g_kconcat, VHD, m, VNH, 1,
                   sizeof(float), VHD * sizeof(float), VHD * m * sizeof(float), 0,
                   (uint32_t) (VHD * m * VNH * sizeof(float)), 0);
        set_tensor(&dst_t, HTP_TYPE_F16, g_kf16_b, VHD, m, VNH, 1,
                   sizeof(__fp16), VHD * sizeof(__fp16), VHD * m * sizeof(__fp16), 0,
                   (uint32_t) (VHD * m * VNH * sizeof(__fp16)), 0);
        struct htp_ops_context octx;
        memset(&octx, 0, sizeof(octx));
        octx.status = HTP_STATUS_OK;
        octx.ctx = &ctx;
        octx.op = HTP_OP_CPY;
        octx.src[0] = &src_t;
        octx.dst = &dst_t;
        memcpy(octx.kernel_params, &kp_cpy_k, sizeof(kp_cpy_k));
        reset_dma(&ctx, dmas);
        memset(g_vtcm, 0xCD, sizeof(g_vtcm));
        const int st = op_cpy(&octx);
        if (st != HTP_STATUS_OK) {
            printf("FAIL: op_cpy k status=%d m=%u\n", st, m); return 1;
        }
    }
    // Standalone k CAST runs on the fused F32 concat output too (same op).
    {
        struct htp_tensor src_t, dst_t;
        set_tensor(&src_t, HTP_TYPE_F32, g_kout_f, VHD, m, VNH, 1,
                   sizeof(float), VHD * sizeof(float), VHD * m * sizeof(float), 0,
                   (uint32_t) (VHD * m * VNH * sizeof(float)), 0);
        set_tensor(&dst_t, HTP_TYPE_F16, g_kf16_f, VHD, m, VNH, 1,
                   sizeof(__fp16), VHD * sizeof(__fp16), VHD * m * sizeof(__fp16), 0,
                   (uint32_t) (VHD * m * VNH * sizeof(__fp16)), 0);
        struct htp_ops_context octx;
        memset(&octx, 0, sizeof(octx));
        octx.status = HTP_STATUS_OK;
        octx.ctx = &ctx;
        octx.op = HTP_OP_CPY;
        octx.src[0] = &src_t;
        octx.dst = &dst_t;
        memcpy(octx.kernel_params, &kp_cpy_k, sizeof(kp_cpy_k));
        reset_dma(&ctx, dmas);
        memset(g_vtcm, 0xCD, sizeof(g_vtcm));
        const int st = op_cpy(&octx);
        if (st != HTP_STATUS_OK) {
            printf("FAIL: op_cpy k(fused) status=%d m=%u\n", st, m); return 1;
        }
    }

    // v CAST from permuted view of the [64,32,m] v chunk copy (ne=[64,m,32],
    // nb=[4, 8192, 256]) -> F16 contiguous [64,m,32].
    build_cpy_kp(&kp_cpy_v, VHD, m, VNH);
    {
        struct htp_tensor src_t, dst_t;
        set_tensor(&src_t, HTP_TYPE_F32, g_vcont, VHD, m, VNH, 1,
                   sizeof(float), VHD * VNH * sizeof(float), VHD * sizeof(float), 0,
                   (uint32_t) (VDIM * m * sizeof(float)), 0);
        set_tensor(&dst_t, HTP_TYPE_F16, g_vf16_b, VHD, m, VNH, 1,
                   sizeof(__fp16), VHD * sizeof(__fp16), VHD * m * sizeof(__fp16), 0,
                   (uint32_t) (VHD * m * VNH * sizeof(__fp16)), 0);
        struct htp_ops_context octx;
        memset(&octx, 0, sizeof(octx));
        octx.status = HTP_STATUS_OK;
        octx.ctx = &ctx;
        octx.op = HTP_OP_CPY;
        octx.src[0] = &src_t;
        octx.dst = &dst_t;
        memcpy(octx.kernel_params, &kp_cpy_v, sizeof(kp_cpy_v));
        reset_dma(&ctx, dmas);
        memset(g_vtcm, 0xCD, sizeof(g_vtcm));
        const int st = op_cpy(&octx);
        if (st != HTP_STATUS_OK) {
            printf("FAIL: op_cpy v status=%d m=%u\n", st, m); return 1;
        }
    }

    // ---------------- compare ----------------
    int failures = 0;
    const size_t q_elems = (size_t) VHD * m * VNH;
    for (size_t i = 0; i < q_elems; ++i) {
        if (memcmp(&g_qout_f[i], &g_qout_b[i], sizeof(float)) != 0) {
            const size_t row = i / VHD;   // h*m + t
            const uint32_t h = (uint32_t) (row / m);
            const uint32_t t = (uint32_t) (row % m);
            const uint32_t d = (uint32_t) (i % VHD);
            printf("FAIL: q mismatch m=%u h=%u t=%u d=%u fused=%a base=%a\n",
                   m, h, t, d, g_qout_f[i], g_qout_b[i]);
            failures++;
            break;
        }
    }
    for (size_t i = 0; i < q_elems; ++i) {
        if (memcmp(&g_kout_f[i], &g_kconcat[i], sizeof(float)) != 0) {
            const size_t row = i / VHD;
            printf("FAIL: k F32 mismatch m=%u h=%u t=%u d=%u fused=%a base=%a\n",
                   m, (unsigned) (row / m), (unsigned) (row % m), (unsigned) (i % VHD),
                   g_kout_f[i], g_kconcat[i]);
            failures++;
            break;
        }
    }
    for (size_t i = 0; i < q_elems; ++i) {
        if (memcmp(&g_kf16_f[i], &g_kf16_b[i], sizeof(__fp16)) != 0) {
            const size_t row = i / VHD;
            printf("FAIL: k F16 mismatch m=%u h=%u t=%u d=%u fused=%a base=%a\n",
                   m, (unsigned) (row / m), (unsigned) (row % m), (unsigned) (i % VHD),
                   (float) g_kf16_f[i], (float) g_kf16_b[i]);
            failures++;
            break;
        }
    }
    // v section raw+bias written into the interleaved dst buffer is bit-exact
    // with the unfused MUL_MAT+ADD dst the v chunk/CONT/cast chain reads.
    for (uint32_t t = 0; t < m && !failures; ++t) {
        for (uint32_t h = 0; h < VNH && !failures; ++h) {
            for (uint32_t d = 0; d < VHD; ++d) {
                const size_t off = (size_t) t * VN + (size_t) 3u * VHD * h + 2u * VHD + d;
                if (memcmp(&g_qkv_f[off], &g_qkv_base[off], sizeof(float)) != 0) {
                    printf("FAIL: v dst mismatch m=%u h=%u t=%u d=%u fused=%a base=%a\n",
                           (unsigned) m, (unsigned) h, (unsigned) t, (unsigned) d,
                           g_qkv_f[off], g_qkv_base[off]);
                    failures++;
                    break;
                }
            }
        }
    }
    // The packed RoPE table must fit in columns [0,64) of each dst row and not
    // collide with the v section (first v column = 2*VHD >= 128) so it is
    // checked indirectly: pe table region [0,64) must not equal original zeros
    // when pe is non-zero, and v section above is still exact.
    if (!failures) {
        int pe_nonzero = 0;
        for (uint32_t t = 0; t < m; ++t) {
            const float * lo = g_qkv_f + (size_t) t * VN;
            for (uint32_t d = 0; d < 64u; ++d) {
                if (lo[d] != 0.0f) pe_nonzero = 1;
            }
        }
        if (!pe_nonzero) {
            printf("FAIL: pe table scratch not written in dst rows m=%u\n", (unsigned) m);
            failures++;
        }
    }
    if (!failures) {
        printf("PASS [v%d] m=%u mc=%d nc=%d tiled=%d diff fused==unfused q/k/v bit-exact\n",
               __HVX_ARCH__, (unsigned) m, (int) kp_f.m_chunk, (int) kp_f.n_chunk, (int) tiled);
    }
    return failures;
}

int main(void) {
    int failures = 0;
    failures += run_case(137, 64, 384, true);
    failures += run_case(65,  32, 384, true);
    if (failures == 0) {
        printf("PASS: test_v2b_vae_qk_diff_sim\n");
        return 0;
    }
    printf("FAIL: %d failures\n", failures);
    return 1;
}
