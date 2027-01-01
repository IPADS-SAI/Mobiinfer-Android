// Multi-arch Hexagon simulator (v73 / v79 / v81 --timing) numerical parity & pcycle
// benchmark for:
//   Part A: Full-Attention Output Gate CONT(strided view) + SIGMOID + MUL -> 1 HTP_OP_GLU_SIGMOID
//           (uniform-stride 2D Qcur_full M=1 flat-DMA & M=6 multi-HVX + general 3D strided view)
//   Part B: RMS_NORM_MUL + ROPE (standard, NeoX, IMRoPE; strided Qcur_view & contiguous Kcur;
//           partial RoPE n_dims=64 head_dim=256 and full RoPE n_dims=128 head_dim=128)
//   Part C: [RMS_NORM_MUL +] ROPE(K) + SET_ROWS(K -> cache_k) for F32, F16, Q8_0 (I32 & I64 idx)
//           plus negative / out-of-bounds row_idx safety test (zero DDR corruption)
//   Part D: geglu_f16 precision parity & cycle check across v73 / v79 / v81

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <hexagon_sim_timer.h>

#include "sim-stubs.h"
#include "hex-common.h"
#include "hex-fastdiv.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "glu-ops.h"
#include "rope-ops.h"
#include "set-rows-ops.h"
#include "unary-ops.h"
#include "hvx-utils.h"

int op_glu(struct htp_ops_context * octx);
int op_rope(struct htp_ops_context * octx);
int op_set_rows(struct htp_ops_context * octx);
int op_unary(struct htp_ops_context * octx);

uint32_t sim_wq_calls = 0;

static uint8_t g_vtcm[1024 * 1024] __attribute__((aligned(256)));
static dma_queue g_dma0;

static int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                        \
    do {                                                                             \
        if (!(cond)) {                                                               \
            printf("FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__);   \
            g_failures++;                                                            \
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

static uint32_t f32_ulp_diff(float a, float b) {
    if (isnan(a) || isnan(b)) return 0xFFFFFFFFu;
    int32_t ia, ib;
    memcpy(&ia, &a, sizeof(ia));
    memcpy(&ib, &b, sizeof(ib));
    if (ia < 0) ia = (int32_t) (0x80000000u - (uint32_t) ia);
    if (ib < 0) ib = (int32_t) (0x80000000u - (uint32_t) ib);
    int64_t d = (int64_t) ia - (int64_t) ib;
    return (uint32_t) (d < 0 ? -d : d);
}

static void init_htp_ctx(struct htp_context * ctx, uint32_t n_hvx) {
    memset(ctx, 0, sizeof(*ctx));
    memset(&g_dma0, 0, sizeof(g_dma0));
    ctx->vtcm_base = g_vtcm;
    ctx->vtcm_size = sizeof(g_vtcm);
    ctx->n_hvx     = n_hvx;
    ctx->n_hvx_div = init_fastdiv_values(n_hvx);
    ctx->dma[0]    = &g_dma0;
}

static void make_tensor(struct htp_tensor * t, void * ptr, uint32_t type,
                        uint32_t ne0, uint32_t ne1, uint32_t ne2, uint32_t ne3,
                        uint32_t nb0, uint32_t nb1, uint32_t nb2, uint32_t nb3) {
    memset(t, 0, sizeof(*t));
    t->data  = (uint64_t) (uintptr_t) ptr;
    t->type  = type;
    t->ne[0] = ne0; t->ne[1] = ne1; t->ne[2] = ne2; t->ne[3] = ne3;
    t->nb[0] = nb0; t->nb[1] = nb1; t->nb[2] = nb2; t->nb[3] = nb3;
    t->size  = nb3 * ne3;
}

static float ref_sigmoid(float x) {
    return (float) (1.0 / (1.0 + exp(-(double) x)));
}

static void init_rms_norm_mul_octx(struct htp_ops_context * octx, struct htp_context * ctx,
                                   const struct htp_tensor * src0, const struct htp_tensor * weight,
                                   struct htp_tensor * dst, uint32_t n_hvx, float eps) {
    memset(octx, 0, sizeof(*octx));
    octx->ctx    = ctx;
    octx->op     = HTP_OP_RMS_NORM_MUL;
    octx->src[0] = src0;
    octx->src[1] = weight;
    octx->dst    = dst;
    memcpy(&octx->op_params[0], &eps, sizeof(float));

    struct htp_unary_kernel_params ukp;
    memset(&ukp, 0, sizeof(ukp));
    ukp.n_hvx            = n_hvx;
    ukp.broadcast_weight = 1;
    ukp.src0_contig      = (src0->nb[1] == src0->ne[0] * sizeof(float)) ? 1u : 0u;
    ukp.src1_contig      = 1;
    ukp.div_ne01         = init_fastdiv_values(src0->ne[1]);
    ukp.div_ne02         = init_fastdiv_values(src0->ne[2]);
    ukp.div_ne012        = init_fastdiv_values(src0->ne[1] * src0->ne[2]);
    struct htp_unary_vtcm_layout ul;
    uint32_t col_tile = 0, block = 0;
    htp_unary_solve_layout(&ul, HTP_OP_RMS_NORM_MUL,
                           src0->ne[0], dst->ne[0], weight->ne[0],
                           4, true, n_hvx, ctx->vtcm_size, sizeof(float),
                           &col_tile, &block);
    ukp.col_tile  = col_tile;
    ukp.block     = block;
    ukp.vtcm_size = (uint32_t) ul.total_bytes;
    memcpy(octx->kernel_params, &ukp, sizeof(ukp));
}

// ---------- Part A: Strided Full-Attention Output Gate (3->1) ----------
static float g_qcur_full[6 * 16 * 512] __attribute__((aligned(128)));
static float g_attn_pre[6 * 16 * 256]  __attribute__((aligned(128)));
static float g_gate_tmp[6 * 16 * 256]  __attribute__((aligned(128)));
static float g_out_ref[6 * 16 * 256]   __attribute__((aligned(128)));
static float g_out_fused[6 * 16 * 256] __attribute__((aligned(128)));

static void test_part_a_strided_attn_gate(void) {
    const uint32_t D = 256, H = 16;
    const uint32_t T_cases[2] = { 1, 6 };

    for (int ci = 0; ci < 2; ++ci) {
        const uint32_t T = T_cases[ci];
        const uint32_t N = H * T;
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t h = 0; h < H; ++h) {
                float * qg = g_qcur_full + ((size_t) t * H + h) * (2u * D);
                float * ap = g_attn_pre  + ((size_t) t * H + h) * D;
                for (uint32_t d = 0; d < D; ++d) {
                    qg[d]     = det_val(0x1001u, t * H * D + h * D + d, 3.0f);
                    qg[D + d] = det_val(0x2002u, t * H * D + h * D + d, 4.0f);
                    ap[d]     = det_val(0x3003u, t * H * D + h * D + d, 2.0f);
                }
            }
        }

        struct htp_context ctx;
        init_htp_ctx(&ctx, 6);

        struct htp_tensor t_gate_contig, t_attn, t_dst_ref;
        make_tensor(&t_gate_contig, g_gate_tmp, HTP_TYPE_F32, D, N, 1, 1, 4, D * 4, N * D * 4, N * D * 4);
        make_tensor(&t_attn,        g_attn_pre, HTP_TYPE_F32, D, N, 1, 1, 4, D * 4, N * D * 4, N * D * 4);
        make_tensor(&t_dst_ref,     g_out_ref,  HTP_TYPE_F32, D, N, 1, 1, 4, D * 4, N * D * 4, N * D * 4);

        struct htp_glu_kernel_params gkp = { 6, 8, 0 };
        struct htp_glu_vtcm_layout gl;
        htp_glu_vtcm_layout_build(&gl, D * 4, gkp.n_hvx, gkp.vtcm_row_per_hvx);
        gkp.vtcm_size = (uint32_t) gl.total_bytes;

        struct htp_ops_context octx_ref;
        memset(&octx_ref, 0, sizeof(octx_ref));
        octx_ref.ctx    = &ctx;
        octx_ref.op     = HTP_OP_GLU_SIGMOID;
        octx_ref.src[0] = &t_gate_contig;
        octx_ref.src[1] = &t_attn;
        octx_ref.dst    = &t_dst_ref;
        memcpy(octx_ref.kernel_params, &gkp, sizeof(gkp));

        // Fused: single HTP_OP_GLU_SIGMOID reading strided gate_view directly from Qcur_full + D
        struct htp_tensor t_gate_strided, t_dst_fused;
        make_tensor(&t_gate_strided, g_qcur_full + D, HTP_TYPE_F32, D, N, 1, 1, 4, 2 * D * 4, N * 2 * D * 4, N * 2 * D * 4);
        make_tensor(&t_dst_fused,    g_out_fused,     HTP_TYPE_F32, D, N, 1, 1, 4, D * 4,     N * D * 4,     N * D * 4);

        struct htp_ops_context octx_fused = octx_ref;
        octx_fused.src[0] = &t_gate_strided;
        octx_fused.dst    = &t_dst_fused;

        // Warmup
        for (uint32_t r = 0; r < N; ++r) {
            memcpy(g_gate_tmp + (size_t) r * D, g_qcur_full + D + (size_t) r * 2u * D, D * sizeof(float));
        }
        CHECK(op_glu(&octx_ref) == HTP_STATUS_OK, "PartA unfused op_glu failed T=%u", (unsigned) T);
        CHECK(op_glu(&octx_fused) == HTP_STATUS_OK, "PartA fused op_glu failed T=%u", (unsigned) T);

        // Timed unfused (CONT copy + GLU_SIGMOID) vs fused (direct strided GLU_SIGMOID)
        uint64_t t0 = hexagon_sim_read_pcycles();
        for (uint32_t r = 0; r < N; ++r) {
            memcpy(g_gate_tmp + (size_t) r * D, g_qcur_full + D + (size_t) r * 2u * D, D * sizeof(float));
        }
        op_glu(&octx_ref);
        uint64_t cyc_unfused = hexagon_sim_read_pcycles() - t0;

        sim_reset_counters();
        uint64_t t1 = hexagon_sim_read_pcycles();
        op_glu(&octx_fused);
        uint64_t cyc_fused = hexagon_sim_read_pcycles() - t1;

        // 100% bit-exact parity vs unfused + sampled fp64 accuracy check
        uint32_t max_ulp = 0;
        float max_abs_fp64 = 0.0f;
        const uint32_t fp64_step = (N * D > 512u) ? (N * D / 256u) : 1u;
        for (uint32_t i = 0; i < N * D; ++i) {
            uint32_t u = f32_ulp_diff(g_out_fused[i], g_out_ref[i]);
            if (u > max_ulp) max_ulp = u;
            if ((i % fp64_step) == 0u) {
                uint32_t r = i / D, d = i % D;
                float expected = ref_sigmoid(g_qcur_full[D + (size_t) r * 2u * D + d]) * g_attn_pre[i];
                float ae = fabsf(g_out_fused[i] - expected);
                if (ae > max_abs_fp64) max_abs_fp64 = ae;
            }
        }
        CHECK(max_ulp == 0, "PartA T=%u fused vs unfused max_ulp=%u != 0", (unsigned) T, (unsigned) max_ulp);
        CHECK(max_abs_fp64 < 2e-6f, "PartA T=%u vs fp64 max_abs=%g", (unsigned) T, max_abs_fp64);
        if (T == 1) {
            CHECK(sim_wq_calls == 0, "PartA T=1 expected flat-DMA fast path (wq_calls=%u)", (unsigned) sim_wq_calls);
        }
        printf("PartA [2D strided D=%u H=%u T=%u]: unfused=%llu fused=%llu speedup=%.2fx max_ulp=%u max_abs_fp64=%.2e wq=%u\n",
               (unsigned) D, (unsigned) H, (unsigned) T,
               (unsigned long long) cyc_unfused, (unsigned long long) cyc_fused,
               (double) cyc_unfused / (double) (cyc_fused ? cyc_fused : 1),
               (unsigned) max_ulp, max_abs_fp64, (unsigned) sim_wq_calls);
    }

    // General 3D strided test (nb[2] > ne[1] * nb[1])
    {
        const uint32_t D3 = 128, H3 = 4, T3 = 3;
        const uint32_t row_stride = 2 * D3 * 4;
        const uint32_t plane_stride = (H3 + 2) * row_stride;
        static float s3_buf[3 * 6 * 256] __attribute__((aligned(128)));
        static float a3_buf[3 * 4 * 128] __attribute__((aligned(128)));
        static float d3_buf[3 * 4 * 128] __attribute__((aligned(128)));
        memset(s3_buf, 0, sizeof(s3_buf));
        for (uint32_t t = 0; t < T3; ++t) {
            for (uint32_t h = 0; h < H3; ++h) {
                float * p = (float *) ((uint8_t *) s3_buf + t * plane_stride + h * row_stride);
                float * a = a3_buf + (t * H3 + h) * D3;
                for (uint32_t d = 0; d < D3; ++d) {
                    p[d] = det_val(0x4004u, (t * H3 + h) * D3 + d, 3.0f);
                    a[d] = det_val(0x5005u, (t * H3 + h) * D3 + d, 2.0f);
                }
            }
        }
        struct htp_context ctx;
        init_htp_ctx(&ctx, 4);
        struct htp_tensor ts0, ts1, td;
        make_tensor(&ts0, s3_buf, HTP_TYPE_F32, D3, H3, T3, 1, 4, row_stride, plane_stride, T3 * plane_stride);
        make_tensor(&ts1, a3_buf, HTP_TYPE_F32, D3, H3, T3, 1, 4, D3 * 4, H3 * D3 * 4, T3 * H3 * D3 * 4);
        make_tensor(&td,  d3_buf, HTP_TYPE_F32, D3, H3, T3, 1, 4, D3 * 4, H3 * D3 * 4, T3 * H3 * D3 * 4);

        struct htp_glu_kernel_params gkp = { 4, 4, 0 };
        struct htp_glu_vtcm_layout gl;
        htp_glu_vtcm_layout_build(&gl, D3 * 4, gkp.n_hvx, gkp.vtcm_row_per_hvx);
        gkp.vtcm_size = (uint32_t) gl.total_bytes;

        struct htp_ops_context octx;
        memset(&octx, 0, sizeof(octx));
        octx.ctx           = &ctx;
        octx.op            = HTP_OP_GLU_SIGMOID;
        octx.op_params[15] = HTP_GLU_VARIANT_STRIDED_3D;
        octx.src[0]        = &ts0;
        octx.src[1]        = &ts1;
        octx.dst           = &td;
        memcpy(octx.kernel_params, &gkp, sizeof(gkp));
        CHECK(op_glu(&octx) == HTP_STATUS_OK, "PartA 3D strided op_glu failed");

        float max_abs = 0.0f;
        for (uint32_t t = 0; t < T3; ++t) {
            for (uint32_t h = 0; h < H3; ++h) {
                const float * p = (const float *) ((const uint8_t *) s3_buf + t * plane_stride + h * row_stride);
                const float * a = a3_buf + (t * H3 + h) * D3;
                const float * o = d3_buf + (t * H3 + h) * D3;
                for (uint32_t d = 0; d < D3; d += 4) {
                    float ae = fabsf(o[d] - ref_sigmoid(p[d]) * a[d]);
                    if (ae > max_abs) max_abs = ae;
                }
            }
        }
        CHECK(max_abs < 2e-6f, "PartA 3D strided max_abs=%g", max_abs);
        printf("PartA [3D strided D=%u H=%u T=%u]: PASS max_abs_fp64=%.2e\n",
               (unsigned) D3, (unsigned) H3, (unsigned) T3, max_abs);
    }
}

// ---------- Part B & Part C: RMS_NORM_MUL + ROPE & ROPE + SET_ROWS ----------
static void fill_rope_params(int32_t op_params[16], int32_t n_dims, int32_t mode,
                             float freq_base, const int32_t sections[4]) {
    memset(op_params, 0, sizeof(int32_t) * 16);
    op_params[1] = n_dims;
    op_params[2] = mode;
    op_params[4] = 32768;
    float freq_scale = 1.0f, ext_factor = 0.0f, attn_factor = 1.0f, beta_fast = 32.0f, beta_slow = 1.0f;
    memcpy(op_params + 5,  &freq_base,   4);
    memcpy(op_params + 6,  &freq_scale,  4);
    memcpy(op_params + 7,  &ext_factor,  4);
    memcpy(op_params + 8,  &attn_factor, 4);
    memcpy(op_params + 9,  &beta_fast,   4);
    memcpy(op_params + 10, &beta_slow,   4);
    if (sections) {
        memcpy(op_params + 11, sections, sizeof(int32_t) * 4);
    }
}

static void test_part_b_rms_norm_mul_rope(void) {
    struct cfg_t {
        const char * name;
        uint32_t D, H, T, n_dims;
        int32_t  mode;
        bool     strided_src0;
    };
    const struct cfg_t cfgs[3] = {
        { "Qwen4-Q-IMRoPE-strided", 256, 16, 6,  64, 40 /*IMROPE*/, true  },
        { "DFlash2-Q-NeoX-contig",  128, 16, 6, 128,  2 /*NEOX*/,   false },
        { "Standard-RoPE-contig",   128,  8, 4, 128,  0 /*NORMAL*/, false },
    };
    const int32_t sections[4] = { 11, 11, 10, 0 };
    static float s_gamma[256] __attribute__((aligned(128)));
    static float s_norm_tmp[6 * 16 * 256] __attribute__((aligned(128)));
    static int32_t s_pos[6 * 4] __attribute__((aligned(128)));

    for (int ci = 0; ci < 3; ++ci) {
        const uint32_t D = cfgs[ci].D, H = cfgs[ci].H, T = cfgs[ci].T;
        const uint32_t src_row_elms = cfgs[ci].strided_src0 ? (2u * D) : D;
        const float eps = 1e-6f;

        for (uint32_t d = 0; d < D; ++d) s_gamma[d] = 0.5f + det_val(0x6006u + (uint32_t) ci, d, 0.4f);
        for (uint32_t t = 0; t < T; ++t) {
            s_pos[t]         = 100 + (int32_t) t;
            s_pos[t + T]     = 100 + (int32_t) t;
            s_pos[t + 2 * T] = 100 + (int32_t) t;
            s_pos[t + 3 * T] = 0;
            for (uint32_t h = 0; h < H; ++h) {
                float * row = g_qcur_full + ((size_t) t * H + h) * src_row_elms;
                for (uint32_t d = 0; d < D; ++d) {
                    row[d] = det_val(0x7007u + (uint32_t) ci, (t * H + h) * D + d, 2.5f);
                }
            }
        }

        struct htp_context ctx;
        init_htp_ctx(&ctx, 6);

        struct htp_tensor t_src_raw, t_norm_tmp, t_pos, t_gamma, t_dst_ref, t_dst_fused;
        const uint32_t nb01 = src_row_elms * 4u;
        const uint32_t nb02 = H * nb01;
        make_tensor(&t_src_raw,   g_qcur_full, HTP_TYPE_F32, D, H, T, 1, 4, nb01,  nb02,      T * nb02);
        make_tensor(&t_norm_tmp,  s_norm_tmp,  HTP_TYPE_F32, D, H, T, 1, 4, D * 4, H * D * 4, T * H * D * 4);
        make_tensor(&t_pos,       s_pos,       HTP_TYPE_I32, T * 4, 1, 1, 1, 4, T * 16, T * 16, T * 16);
        make_tensor(&t_gamma,     s_gamma,     HTP_TYPE_F32, D, 1, 1, 1, 4, D * 4, D * 4, D * 4);
        make_tensor(&t_dst_ref,   g_out_ref,   HTP_TYPE_F32, D, H, T, 1, 4, D * 4, H * D * 4, T * H * D * 4);
        make_tensor(&t_dst_fused, g_out_fused, HTP_TYPE_F32, D, H, T, 1, 4, D * 4, H * D * 4, T * H * D * 4);

        // Unfused: real op_unary(HTP_OP_RMS_NORM_MUL) -> real op_rope
        struct htp_ops_context octx_rms_ref;
        init_rms_norm_mul_octx(&octx_rms_ref, &ctx, &t_src_raw, &t_gamma, &t_norm_tmp, 6, eps);

        struct htp_rope_kernel_params rkp_ref;
        memset(&rkp_ref, 0, sizeof(rkp_ref));
        rkp_ref.n_hvx       = 6;
        rkp_ref.div_ne2_ne1 = init_fastdiv_values(H * T);
        rkp_ref.div_ne1     = init_fastdiv_values(H);
        struct htp_rope_vtcm_layout rl_ref;
        htp_rope_vtcm_layout_build(&rl_ref, D, rkp_ref.n_hvx, 0);
        rkp_ref.vtcm_size = (uint32_t) rl_ref.total_bytes;

        struct htp_ops_context octx_ref;
        memset(&octx_ref, 0, sizeof(octx_ref));
        octx_ref.ctx    = &ctx;
        octx_ref.op     = HTP_OP_ROPE;
        octx_ref.src[0] = &t_norm_tmp;
        octx_ref.src[1] = &t_pos;
        octx_ref.dst    = &t_dst_ref;
        fill_rope_params(octx_ref.op_params, (int32_t) cfgs[ci].n_dims, cfgs[ci].mode, 1000000.0f, sections);
        memcpy(octx_ref.kernel_params, &rkp_ref, sizeof(rkp_ref));

        // Fused: single op_rope with HTP_ROPE_FUSE_RMS_NORM_MUL
        struct htp_rope_kernel_params rkp_fused = rkp_ref;
        struct htp_rope_vtcm_layout rl_fused;
        htp_rope_vtcm_layout_build_ex(&rl_fused, D, rkp_fused.n_hvx, 0, true);
        rkp_fused.vtcm_size       = (uint32_t) rl_fused.total_bytes;
        rkp_fused.fuse_flags      = HTP_ROPE_FUSE_RMS_NORM_MUL;
        rkp_fused.rms_weight_slot = 2;
        rkp_fused.rms_eps         = eps;
        rkp_fused.rms_scale       = 0.0f;

        struct htp_ops_context octx_fused = octx_ref;
        octx_fused.src[0] = &t_src_raw;
        octx_fused.src[2] = &t_gamma;
        octx_fused.dst    = &t_dst_fused;
        memcpy(octx_fused.kernel_params, &rkp_fused, sizeof(rkp_fused));

        CHECK(op_unary(&octx_rms_ref) == HTP_STATUS_OK, "PartB unfused op_unary(RMS_NORM_MUL) failed");
        CHECK(op_rope(&octx_ref) == HTP_STATUS_OK, "PartB unfused op_rope failed (%s)", cfgs[ci].name);
        CHECK(op_rope(&octx_fused) == HTP_STATUS_OK, "PartB fused op_rope failed (%s)", cfgs[ci].name);

        uint64_t t0 = hexagon_sim_read_pcycles();
        op_unary(&octx_rms_ref);
        op_rope(&octx_ref);
        uint64_t cyc_unfused = hexagon_sim_read_pcycles() - t0;

        uint64_t t1 = hexagon_sim_read_pcycles();
        op_rope(&octx_fused);
        uint64_t cyc_fused = hexagon_sim_read_pcycles() - t1;

        uint32_t max_ulp = 0;
        float max_abs = 0.0f;
        for (uint32_t i = 0; i < H * T * D; ++i) {
            uint32_t u = f32_ulp_diff(g_out_fused[i], g_out_ref[i]);
            if (u > max_ulp) max_ulp = u;
            float ae = fabsf(g_out_fused[i] - g_out_ref[i]);
            if (ae > max_abs) max_abs = ae;
        }
        CHECK(max_ulp == 0, "PartB (%s) fused vs unfused max_ulp=%u != 0 (max_abs=%g)",
              cfgs[ci].name, (unsigned) max_ulp, max_abs);
        printf("PartB [%s D=%u H=%u T=%u]: unfused=%llu fused=%llu speedup=%.2fx max_ulp=%u max_abs=%.2e\n",
               cfgs[ci].name, (unsigned) D, (unsigned) H, (unsigned) T,
               (unsigned long long) cyc_unfused, (unsigned long long) cyc_fused,
               (double) cyc_unfused / (double) (cyc_fused ? cyc_fused : 1),
               (unsigned) max_ulp, max_abs);
    }
}

static void test_part_c_rope_set_rows(uint32_t T) {
    const uint32_t D = 256, H_kv = 2, KV_ROWS = 32;
    const uint32_t K_COLS = D * H_kv;
    const int32_t sections[4] = { 11, 11, 10, 0 };
    const float eps = 1e-6f;

    static float s_k_raw[6 * 2 * 256]   __attribute__((aligned(128)));
    static float s_k_norm[6 * 2 * 256]  __attribute__((aligned(128)));
    static float s_k_rope[6 * 2 * 256]  __attribute__((aligned(128)));
    static float s_gamma[256]           __attribute__((aligned(128)));
    static int32_t s_pos[6 * 4]         __attribute__((aligned(128)));
    static int64_t s_idx64[6]           __attribute__((aligned(128)));
    static int32_t s_idx32[6]           __attribute__((aligned(128)));
    static uint8_t s_cache_ref[32 * 2048]   __attribute__((aligned(128)));
    static uint8_t s_cache_fused[32 * 2048] __attribute__((aligned(128)));

    for (uint32_t d = 0; d < D; ++d) s_gamma[d] = 0.6f + det_val(0x8008u, d, 0.35f);
    for (uint32_t t = 0; t < T; ++t) {
        s_pos[t] = 42 + (int32_t) t;
        s_pos[t + T] = 42 + (int32_t) t;
        s_pos[t + 2 * T] = 42 + (int32_t) t;
        s_pos[t + 3 * T] = 0;
        s_idx64[t] = (int64_t) (5 + t * 3);
        s_idx32[t] = (int32_t) (5 + t * 3);
        for (uint32_t h = 0; h < H_kv; ++h) {
            for (uint32_t d = 0; d < D; ++d) {
                s_k_raw[(t * H_kv + h) * D + d] = det_val(0x9009u, (t * H_kv + h) * D + d, 2.5f);
            }
        }
    }

    const uint32_t dst_types[3] = { HTP_TYPE_F32, HTP_TYPE_F16, HTP_TYPE_Q8_0 };
    const char *   dst_names[3] = { "F32",        "F16",        "Q8_0" };

    for (int ti = 0; ti < 3; ++ti) {
        const uint32_t dtype = dst_types[ti];
        const uint32_t row_bytes = (uint32_t) htp_tensor_get_row_size((int) dtype, K_COLS);
        const uint32_t row_stride = (row_bytes + 63u) & ~63u;

        for (int use_i64 = 0; use_i64 < 2; ++use_i64) {
            memset(s_cache_ref,   0xA5, sizeof(s_cache_ref));
            memset(s_cache_fused, 0xA5, sizeof(s_cache_fused));

            struct htp_context ctx;
            init_htp_ctx(&ctx, 6);

            struct htp_tensor t_kraw, t_knorm, t_krope3d, t_krope2d, t_pos, t_gamma, t_idx, t_c_ref, t_c_fused;
            make_tensor(&t_kraw,    s_k_raw,  HTP_TYPE_F32, D, H_kv, T, 1, 4, D * 4, H_kv * D * 4, T * H_kv * D * 4);
            make_tensor(&t_knorm,   s_k_norm, HTP_TYPE_F32, D, H_kv, T, 1, 4, D * 4, H_kv * D * 4, T * H_kv * D * 4);
            make_tensor(&t_krope3d, s_k_rope, HTP_TYPE_F32, D, H_kv, T, 1, 4, D * 4, H_kv * D * 4, T * H_kv * D * 4);
            make_tensor(&t_krope2d, s_k_rope, HTP_TYPE_F32, K_COLS, T, 1, 1, 4, K_COLS * 4, T * K_COLS * 4, T * K_COLS * 4);
            make_tensor(&t_pos,     s_pos,    HTP_TYPE_I32, T * 4, 1, 1, 1, 4, T * 16, T * 16, T * 16);
            make_tensor(&t_gamma,   s_gamma,  HTP_TYPE_F32, D, 1, 1, 1, 4, D * 4, D * 4, D * 4);
            if (use_i64) {
                make_tensor(&t_idx, s_idx64, HTP_TYPE_I64, T, 1, 1, 1, 8, T * 8, T * 8, T * 8);
            } else {
                make_tensor(&t_idx, s_idx32, HTP_TYPE_I32, T, 1, 1, 1, 4, T * 4, T * 4, T * 4);
            }
            make_tensor(&t_c_ref,   s_cache_ref,   dtype, K_COLS, KV_ROWS, 1, 1, 1, row_stride, KV_ROWS * row_stride, KV_ROWS * row_stride);
            make_tensor(&t_c_fused, s_cache_fused, dtype, K_COLS, KV_ROWS, 1, 1, 1, row_stride, KV_ROWS * row_stride, KV_ROWS * row_stride);

            // Real unfused 3-op chain: op_unary(RMS_NORM_MUL) -> op_rope -> op_set_rows
            struct htp_ops_context octx_rms_ref;
            init_rms_norm_mul_octx(&octx_rms_ref, &ctx, &t_kraw, &t_gamma, &t_knorm, 6, eps);

            struct htp_rope_kernel_params rkp_ref;
            memset(&rkp_ref, 0, sizeof(rkp_ref));
            rkp_ref.n_hvx       = 6;
            rkp_ref.div_ne2_ne1 = init_fastdiv_values(H_kv * T);
            rkp_ref.div_ne1     = init_fastdiv_values(H_kv);
            struct htp_rope_vtcm_layout rl_ref;
            htp_rope_vtcm_layout_build(&rl_ref, D, rkp_ref.n_hvx, 0);
            rkp_ref.vtcm_size = (uint32_t) rl_ref.total_bytes;

            struct htp_ops_context octx_rope_ref;
            memset(&octx_rope_ref, 0, sizeof(octx_rope_ref));
            octx_rope_ref.ctx    = &ctx;
            octx_rope_ref.op     = HTP_OP_ROPE;
            octx_rope_ref.src[0] = &t_knorm;
            octx_rope_ref.src[1] = &t_pos;
            octx_rope_ref.dst    = &t_krope3d;
            fill_rope_params(octx_rope_ref.op_params, 64, 40 /*IMROPE*/, 1000000.0f, sections);
            memcpy(octx_rope_ref.kernel_params, &rkp_ref, sizeof(rkp_ref));

            struct htp_set_rows_kernel_params skp_ref;
            memset(&skp_ref, 0, sizeof(skp_ref));
            skp_ref.n_hvx       = 6;
            skp_ref.total_tasks = T;
            struct htp_set_rows_vtcm_layout sl_ref;
            htp_set_rows_vtcm_layout_build(&sl_ref, (int) dtype, K_COLS, skp_ref.n_hvx);
            skp_ref.vtcm_size = (uint32_t) sl_ref.total_bytes;

            struct htp_ops_context octx_sr_ref;
            memset(&octx_sr_ref, 0, sizeof(octx_sr_ref));
            octx_sr_ref.ctx    = &ctx;
            octx_sr_ref.op     = HTP_OP_SET_ROWS;
            octx_sr_ref.src[0] = &t_krope2d;
            octx_sr_ref.src[1] = &t_idx;
            octx_sr_ref.dst    = &t_c_ref;
            memcpy(octx_sr_ref.kernel_params, &skp_ref, sizeof(skp_ref));

            // Fused 1-op: RMS_NORM_MUL + ROPE + SET_ROWS
            // Exercise both writeback-slot reuse and one token per worker.
            const uint32_t fused_hvx = use_i64 ? T : 1u;
            struct htp_rope_kernel_params rkp_fused = rkp_ref;
            struct htp_rope_set_rows_vtcm_layout srl;
            htp_rope_set_rows_vtcm_layout_build(&srl, D, H_kv, (int) dtype, fused_hvx, 0, true);
            rkp_fused.n_hvx           = fused_hvx;
            rkp_fused.vtcm_size       = (uint32_t) srl.total_bytes;
            rkp_fused.fuse_flags      = HTP_ROPE_FUSE_RMS_NORM_MUL | HTP_ROPE_FUSE_SET_ROWS;
            rkp_fused.rms_weight_slot = 2;
            rkp_fused.row_idx_slot    = 3;
            rkp_fused.rms_eps         = eps;
            rkp_fused.rms_scale       = 0.0f;

            struct htp_ops_context octx_fused = octx_rope_ref;
            octx_fused.src[0] = &t_kraw;
            octx_fused.src[1] = &t_pos;
            octx_fused.src[2] = &t_gamma;
            octx_fused.src[3] = &t_idx;
            octx_fused.dst    = &t_c_fused;
            memcpy(octx_fused.kernel_params, &rkp_fused, sizeof(rkp_fused));

            CHECK(op_unary(&octx_rms_ref) == HTP_STATUS_OK, "PartC unfused op_unary failed");
            CHECK(op_rope(&octx_rope_ref) == HTP_STATUS_OK, "PartC unfused op_rope failed");
            CHECK(op_set_rows(&octx_sr_ref) == HTP_STATUS_OK, "PartC unfused op_set_rows failed");
            CHECK(op_rope(&octx_fused) == HTP_STATUS_OK, "PartC fused op_rope+set_rows failed");

            uint64_t t0 = hexagon_sim_read_pcycles();
            op_unary(&octx_rms_ref);
            op_rope(&octx_rope_ref);
            op_set_rows(&octx_sr_ref);
            uint64_t cyc_unfused = hexagon_sim_read_pcycles() - t0;

            uint64_t t1 = hexagon_sim_read_pcycles();
            op_rope(&octx_fused);
            uint64_t cyc_fused = hexagon_sim_read_pcycles() - t1;

            int cmp = memcmp(s_cache_ref, s_cache_fused, KV_ROWS * row_stride);
            CHECK(cmp == 0, "PartC [%s %s] fused vs unfused byte mismatch!", dst_names[ti], use_i64 ? "I64" : "I32");
            if (use_i64) {
                printf("PartC [RMS+ROPE+SET_ROWS %s I64 D=%u Hkv=%u T=%u]: unfused=%llu fused=%llu speedup=%.2fx bit_exact=%d\n",
                       dst_names[ti], (unsigned) D, (unsigned) H_kv, (unsigned) T,
                       (unsigned long long) cyc_unfused, (unsigned long long) cyc_fused,
                       (double) cyc_unfused / (double) (cyc_fused ? cyc_fused : 1),
                       cmp == 0 ? 1 : 0);
            }
        }
    }

    if (T != 6u) {
        return;
    }

    // Negative OOB row_idx bounds test (negative, == KV_ROWS, INT32_MIN, INT64_MAX)
    {
        const uint32_t row_bytes = (uint32_t) htp_tensor_get_row_size(HTP_TYPE_Q8_0, K_COLS);
        const uint32_t row_stride = (row_bytes + 63u) & ~63u;
        static uint8_t oob_buf[36 * 2048] __attribute__((aligned(128)));
        uint8_t * cache_base = oob_buf + 2 * row_stride;

        static int64_t bad_idx64[6] __attribute__((aligned(128))) = { -1, 32, 999999, 2, INT64_MIN, INT64_MAX };
        static int32_t bad_idx32[6] __attribute__((aligned(128))) = { -1, 32, INT32_MIN, 3, INT32_MAX, -42 };

        for (int use_i64 = 0; use_i64 < 2; ++use_i64) {
            memset(oob_buf, 0x5A, sizeof(oob_buf));
            struct htp_context ctx;
            init_htp_ctx(&ctx, 6);

            struct htp_tensor t_kraw, t_pos, t_gamma, t_idx, t_dst;
            make_tensor(&t_kraw,  s_k_raw, HTP_TYPE_F32, D, H_kv, T, 1, 4, D * 4, H_kv * D * 4, T * H_kv * D * 4);
            make_tensor(&t_pos,   s_pos,   HTP_TYPE_I32, T * 4, 1, 1, 1, 4, T * 16, T * 16, T * 16);
            make_tensor(&t_gamma, s_gamma, HTP_TYPE_F32, D, 1, 1, 1, 4, D * 4, D * 4, D * 4);
            if (use_i64) {
                make_tensor(&t_idx, bad_idx64, HTP_TYPE_I64, T, 1, 1, 1, 8, T * 8, T * 8, T * 8);
            } else {
                make_tensor(&t_idx, bad_idx32, HTP_TYPE_I32, T, 1, 1, 1, 4, T * 4, T * 4, T * 4);
            }
            make_tensor(&t_dst, cache_base, HTP_TYPE_Q8_0, K_COLS, KV_ROWS, 1, 1, 1, row_stride, KV_ROWS * row_stride, KV_ROWS * row_stride);

            struct htp_rope_kernel_params rkp;
            memset(&rkp, 0, sizeof(rkp));
            struct htp_rope_set_rows_vtcm_layout srl;
            htp_rope_set_rows_vtcm_layout_build(&srl, D, H_kv, HTP_TYPE_Q8_0, 2, 0, true);
            rkp.n_hvx           = 2;
            rkp.vtcm_size       = (uint32_t) srl.total_bytes;
            rkp.fuse_flags      = HTP_ROPE_FUSE_RMS_NORM_MUL | HTP_ROPE_FUSE_SET_ROWS;
            rkp.rms_weight_slot = 2;
            rkp.row_idx_slot    = 3;
            rkp.rms_eps         = eps;

            struct htp_ops_context octx;
            memset(&octx, 0, sizeof(octx));
            octx.ctx    = &ctx;
            octx.op     = HTP_OP_ROPE;
            octx.src[0] = &t_kraw;
            octx.src[1] = &t_pos;
            octx.src[2] = &t_gamma;
            octx.src[3] = &t_idx;
            octx.dst    = &t_dst;
            fill_rope_params(octx.op_params, 64, 40, 1000000.0f, sections);
            memcpy(octx.kernel_params, &rkp, sizeof(rkp));

            CHECK(op_rope(&octx) == HTP_STATUS_OK, "PartC OOB test failed to return OK");

            const uint32_t valid_row = use_i64 ? 2u : 3u;
            int guard_ok = 1;
            for (uint32_t r = 0; r < 36u; ++r) {
                if (r == 2u + valid_row) continue;
                for (uint32_t b = 0; b < row_stride; ++b) {
                    if (oob_buf[r * row_stride + b] != 0x5A) {
                        guard_ok = 0;
                        break;
                    }
                }
            }
            int valid_written = 0;
            for (uint32_t b = 0; b < row_bytes; ++b) {
                if (cache_base[valid_row * row_stride + b] != 0x5A) {
                    valid_written = 1;
                    break;
                }
            }
            CHECK(guard_ok == 1, "PartC OOB (%s) guard memory corrupted!", use_i64 ? "I64" : "I32");
            CHECK(valid_written == 1, "PartC OOB (%s) valid row was not written!", use_i64 ? "I64" : "I32");
        }
        printf("PartC [OOB row_idx negative & >=ne1 guard I32/I64]: PASS (0 bytes corrupted)\n");
    }
}

// ---------- Part D: geglu_f16 Precision Fix Verification ----------
static void test_part_d_geglu_f16(void) {
    const uint32_t N = 512, R = 1; // 8 full HVX FP16 vectors = 2x unroll(4) span
    static _Float16 s0[512] __attribute__((aligned(128)));
    static _Float16 s1[512] __attribute__((aligned(128)));
    static _Float16 dst[512] __attribute__((aligned(128)));

    for (uint32_t i = 0; i < N; ++i) {
        float x = -5.0f + 10.0f * (float) i / (float) (N - 1);
        float g = -1.5f + 3.0f * (float) (((i * 37u) + 13u) % N) / (float) (N - 1);
        s0[i] = (_Float16) x;
        s1[i] = (_Float16) g;
    }

    struct htp_context ctx;
    init_htp_ctx(&ctx, 1);
    struct htp_tensor t0, t1, td;
    make_tensor(&t0, s0,  HTP_TYPE_F16, N, R, 1, 1, 2, N * 2, R * N * 2, R * N * 2);
    make_tensor(&t1, s1,  HTP_TYPE_F16, N, R, 1, 1, 2, N * 2, R * N * 2, R * N * 2);
    make_tensor(&td, dst, HTP_TYPE_F16, N, R, 1, 1, 2, N * 2, R * N * 2, R * N * 2);

    struct htp_glu_kernel_params gkp = { 1, 2, 0 };
    struct htp_glu_vtcm_layout gl;
    htp_glu_vtcm_layout_build(&gl, N * 2, gkp.n_hvx, gkp.vtcm_row_per_hvx);
    gkp.vtcm_size = (uint32_t) gl.total_bytes;

    struct htp_ops_context octx;
    memset(&octx, 0, sizeof(octx));
    octx.ctx    = &ctx;
    octx.op     = HTP_OP_GLU_GEGLU;
    octx.src[0] = &t0;
    octx.src[1] = &t1;
    octx.dst    = &td;
    memcpy(octx.kernel_params, &gkp, sizeof(gkp));

    CHECK(op_glu(&octx) == HTP_STATUS_OK, "PartD op_glu(GEGLU F16) failed");

    uint64_t t0c = hexagon_sim_read_pcycles();
    op_glu(&octx);
    uint64_t cyc = hexagon_sim_read_pcycles() - t0c;

    float max_abs = 0.0f;
    float max_rel = 0.0f;
    uint32_t max_ulp16 = 0;
    for (uint32_t i = 0; i < N; ++i) {
        double x = (double) (float) s0[i];
        double g = (double) (float) s1[i];
        double ref = 0.5 * x * (1.0 + tanh(0.79788456080286535588 * x * (1.0 + 0.044715 * x * x))) * g;
        _Float16 ref16 = (_Float16) ref;
        uint16_t a16, b16;
        memcpy(&a16, &dst[i], 2);
        memcpy(&b16, &ref16,  2);
        int32_t ia = (a16 & 0x8000u) ? -(int32_t) (a16 & 0x7FFFu) : (int32_t) a16;
        int32_t ib = (b16 & 0x8000u) ? -(int32_t) (b16 & 0x7FFFu) : (int32_t) b16;
        uint32_t u16 = (uint32_t) (ia > ib ? (ia - ib) : (ib - ia));
        if (u16 > max_ulp16) max_ulp16 = u16;
        float ae = fabsf((float) dst[i] - (float) ref);
        float re = ae / (fabsf((float) ref) + 1.0f);
        if (ae > max_abs) max_abs = ae;
        if (re > max_rel) max_rel = re;
    }
    // Before fix, v81 had 0.10-0.35 abs error from corrupted HVX predicate spill reload.
    // With unroll(disable), FP16 accuracy stays within ~1-2 FP16 ULPs (<0.01 abs across [-5,5], <0.005 rel).
    CHECK(max_abs < 0.01f, "PartD geglu_f16 max_abs=%g >= 0.01 (predicate spill regression!)", max_abs);
    CHECK(max_rel < 0.005f, "PartD geglu_f16 max_rel=%g >= 0.005", max_rel);
    printf("PartD [geglu_f16 %ux%u]: pcycles=%llu max_abs=%.6f max_rel=%.6f max_ulp_f16=%u\n",
           (unsigned) N, (unsigned) R, (unsigned long long) cyc, max_abs, max_rel, (unsigned) max_ulp16);
}

int main(int argc, char ** argv) {
    const bool set_rows_only = argc == 2 && strcmp(argv[1], "--set-rows") == 0;
    printf("=== Hexagon Attn-Gate / Norm+RoPE / RoPE+SetRows / geglu_f16 Sim Suite (HVX v%d) ===\n", __HVX_ARCH__);
    if (!set_rows_only) {
        test_part_a_strided_attn_gate();
        test_part_b_rms_norm_mul_rope();
    }
    test_part_c_rope_set_rows(4);
    test_part_c_rope_set_rows(6);
    if (!set_rows_only) {
        test_part_d_geglu_f16();
    }
    if (g_failures == 0) {
        printf("ALL SIM TESTS PASSED (HVX v%d)\n", __HVX_ARCH__);
        return 0;
    }
    printf("SIM SUITE FAILED (%d failures)\n", g_failures);
    return 1;
}
