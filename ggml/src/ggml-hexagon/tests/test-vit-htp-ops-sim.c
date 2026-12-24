// Multi-arch Hexagon simulator parity & cycle benchmark for ViT HTP lossless ops:
//   1. Fast HVX GELU (hvx_gelu_f32_aa & hvx_gelu_f32_4vec_inplace) vs FP64 ref & legacy GELU
//   2. Dual-output residual ADD + NORM [+ MUL + ADD] (HTP_NORM_VARIANT_ADD_NORM*)
//   3. Cross-token pipelined Vision M-RoPE (rope_token_block_job_f32) and
//      fused ROPE + PERMUTE(0,2,1,3) + CPY(F32->F16) (HTP_ROPE_FUSE_PERMUTE_F16)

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
#include "unary-ops.h"
#include "rope-ops.h"
#include "cpy-ops.h"
#include "hvx-sigmoid.h"
#include "hvx-utils.h"

int op_unary(struct htp_ops_context * octx);
int op_rope(struct htp_ops_context * octx);
int op_cpy(struct htp_ops_context * octx);

int htp_gather_rows(struct htp_ops_context * octx, const struct htp_tensor * a,
                    const struct htp_tensor * b, const struct htp_gather_rows_params * kp, uint32_t n_hvx) {
    (void) octx; (void) a; (void) b; (void) kp; (void) n_hvx;
    return HTP_STATUS_NO_SUPPORT;
}

uint32_t sim_wq_calls = 0;

static uint8_t   g_vtcm[4 * 1024 * 1024] __attribute__((aligned(256)));
static dma_queue g_dma0;
static int       g_failures = 0;

#define CHECK(cond, fmt, ...)                                                        \
    do {                                                                             \
        if (!(cond)) {                                                               \
            printf("FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__);    \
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

static double ref_gelu_tanh(double x) {
    const double inner = 0.79788456080286535588 * (x + 0.044715 * x * x * x);
    return 0.5 * x * (1.0 + tanh(inner));
}

// ---------- Test 1: Fast HVX GELU (standalone op_unary + 4-vec HMX epilogue helper) ----------
static float g_gelu_in[4320 + 64]  __attribute__((aligned(128)));
static float g_gelu_out[4320 + 64] __attribute__((aligned(128)));
static float g_gelu_ep[128]        __attribute__((aligned(128)));

static __attribute__((noinline)) void legacy_gelu_tanh_f32(float * dst, const float * src, uint32_t n) {
    const HVX_Vector * vs = (const HVX_Vector *) src;
    HVX_Vector *       vd = (HVX_Vector *) dst;
    const HVX_Vector c_s  = hvx_vec_splat_f32(0.79788456080286535588f);
    const HVX_Vector c_k  = hvx_vec_splat_f32(0.044715f);
    const HVX_Vector c_h  = hvx_vec_splat_f32(0.5f);
    const HVX_Vector c_1  = hvx_vec_splat_f32(1.0f);
    for (uint32_t i = 0; i < n / 32u; ++i) {
        HVX_Vector x = vs[i];
        HVX_Vector inner = hvx_vec_mul_f32_f32(c_s, hvx_vec_add_f32_f32(x, hvx_vec_mul_f32_f32(c_k, hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(x, x), x))));
        vd[i] = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(c_h, x), hvx_vec_add_f32_f32(c_1, hvx_vec_tanh_f32(inner)));
    }
}

static void test_gelu_f32(void) {
    const uint32_t sizes[] = { 72u, 135u, 1024u, 4320u };
    for (uint32_t si = 0; si < 4u; ++si) {
        const uint32_t n = sizes[si];
        for (uint32_t i = 0; i < n; ++i) {
            if (i == 0)      g_gelu_in[i] = -100.0f;
            else if (i == 1) g_gelu_in[i] = -10.5f;
            else if (i == 2) g_gelu_in[i] = -10.0f;
            else if (i == 3) g_gelu_in[i] = 0.0f;
            else if (i == 4) g_gelu_in[i] = 6.0f;
            else if (i == 5) g_gelu_in[i] = 100.0f;
            else             g_gelu_in[i] = det_val(0x1111u + si, i, 12.0f);
        }
        for (uint32_t i = 0; i < n + 32u; ++i) g_gelu_out[i] = -777.5f;

        struct htp_context ctx;
        init_htp_ctx(&ctx, 4);
        struct htp_tensor t_src, t_dst;
        make_tensor(&t_src, g_gelu_in,  HTP_TYPE_F32, n, 1, 1, 1, 4, n * 4, n * 4, n * 4);
        make_tensor(&t_dst, g_gelu_out, HTP_TYPE_F32, n, 1, 1, 1, 4, n * 4, n * 4, n * 4);

        struct htp_unary_kernel_params kp;
        memset(&kp, 0, sizeof(kp));
        kp.n_hvx        = 1;
        kp.src0_contig  = 1;
        kp.div_ne01     = init_fastdiv_values(1);
        kp.div_ne02     = init_fastdiv_values(1);
        kp.div_ne012    = init_fastdiv_values(1);
        struct htp_unary_vtcm_layout ul;
        uint32_t col_tile = 0, block = 0;
        htp_unary_solve_layout(&ul, HTP_OP_UNARY_GELU, n, n, 0, 1, false, 1, ctx.vtcm_size, sizeof(float), &col_tile, &block);
        kp.col_tile  = col_tile;
        kp.block     = block;
        kp.vtcm_size = (uint32_t) ul.total_bytes;

        struct htp_ops_context octx;
        memset(&octx, 0, sizeof(octx));
        octx.ctx    = &ctx;
        octx.op     = HTP_OP_UNARY_GELU;
        octx.src[0] = &t_src;
        octx.dst    = &t_dst;
        memcpy(octx.kernel_params, &kp, sizeof(kp));

        CHECK(op_unary(&octx) == HTP_STATUS_OK, "GELU op_unary failed n=%u", (unsigned) n);

        double max_abs = 0.0, max_rel = 0.0;
        for (uint32_t i = 0; i < n; ++i) {
            CHECK(!isnan(g_gelu_out[i]) && !isinf(g_gelu_out[i]), "GELU NaN/Inf at n=%u i=%u", (unsigned) n, (unsigned) i);
            double r  = ref_gelu_tanh((double) g_gelu_in[i]);
            double ae = fabs((double) g_gelu_out[i] - r);
            double re = ae / (fabs(r) > 1.0 ? fabs(r) : 1.0);
            if (ae > max_abs) max_abs = ae;
            if (re > max_rel) max_rel = re;
        }
        CHECK(g_gelu_out[n] == -777.5f, "GELU tail sentinel overwritten n=%u", (unsigned) n);
        CHECK(max_rel < 2e-5, "GELU n=%u max_rel=%.3e >= 2e-5 (max_abs=%.3e)", (unsigned) n, max_rel, max_abs);

        if (n == 4320u) {
            uint64_t t0 = hexagon_sim_read_pcycles();
            legacy_gelu_tanh_f32(g_gelu_out, g_gelu_in, n);
            uint64_t cyc_leg = hexagon_sim_read_pcycles() - t0;

            uint64_t t1 = hexagon_sim_read_pcycles();
            op_unary(&octx);
            uint64_t cyc_opt = hexagon_sim_read_pcycles() - t1;
            printf("Test1 [GELU F32 n=%u]: leg=%llu opt=%llu speedup=%.2fx max_abs=%.2e max_rel=%.2e\n",
                   (unsigned) n, (unsigned long long) cyc_leg, (unsigned long long) cyc_opt,
                   (double) cyc_leg / (double) (cyc_opt ? cyc_opt : 1), max_abs, max_rel);
        }
    }

    // Verify 4-vec HMX epilogue helper hvx_gelu_f32_4vec_inplace
    for (uint32_t i = 0; i < 128u; ++i) {
        g_gelu_ep[i] = (i == 0) ? -50.0f : (i == 1) ? 50.0f : det_val(0x2222u, i, 10.0f);
    }
    float orig[128];
    memcpy(orig, g_gelu_ep, sizeof(orig));
    hvx_gelu_f32_4vec_inplace((HVX_Vector *) g_gelu_ep);
    double ep_max_rel = 0.0;
    for (uint32_t i = 0; i < 128u; ++i) {
        CHECK(!isnan(g_gelu_ep[i]) && !isinf(g_gelu_ep[i]), "GELU 4vec NaN/Inf at i=%u", (unsigned) i);
        double r  = ref_gelu_tanh((double) orig[i]);
        double re = fabs((double) g_gelu_ep[i] - r) / (fabs(r) > 1.0 ? fabs(r) : 1.0);
        if (re > ep_max_rel) ep_max_rel = re;
    }
    CHECK(ep_max_rel < 2e-5, "GELU 4vec epilogue max_rel=%.3e >= 2e-5", ep_max_rel);
    printf("Test1 [GELU 4-vec HMX epilogue]: PASS max_rel=%.2e\n", ep_max_rel);
}

// ---------- Test 2: Dual-output residual ADD + NORM [+ MUL + ADD] ----------
static float g_na[16 * 1152]   __attribute__((aligned(128)));
static float g_nb[16 * 1152]   __attribute__((aligned(128)));
static float g_nw[1152]        __attribute__((aligned(128)));
static float g_nbi[1152]       __attribute__((aligned(128)));
static float g_nsum[16 * 1152] __attribute__((aligned(128)));
static float g_nout[16 * 1152] __attribute__((aligned(128)));

static void test_add_norm_affine(void) {
    const uint32_t dims[2]  = { 1152u, 135u };
    const uint32_t nrows[2] = { 8u,    7u   };
    const float eps = 1e-6f;

    for (int ci = 0; ci < 2; ++ci) {
        const uint32_t D = dims[ci], R = nrows[ci];
        for (uint32_t d = 0; d < D; ++d) {
            g_nw[d]  = 0.8f + det_val(0x3333u + (uint32_t) ci, d, 0.5f);
            g_nbi[d] = det_val(0x4444u + (uint32_t) ci, d, 0.3f);
        }
        for (uint32_t r = 0; r < R; ++r) {
            for (uint32_t d = 0; d < D; ++d) {
                if (r == 0u) {
                    // Constant row (exact zero variance) exercises eps guard without NaN/Inf.
                    g_na[r * D + d] = 1.25f;
                    g_nb[r * D + d] = -0.5f;
                } else {
                    g_na[r * D + d] = det_val(0x5555u + (uint32_t) ci, r * D + d, 2.5f);
                    g_nb[r * D + d] = det_val(0x6666u + (uint32_t) ci, r * D + d, 2.5f);
                }
            }
        }

        const int variants[3] = {
            HTP_NORM_VARIANT_ADD_NORM,
            HTP_NORM_VARIANT_ADD_NORM_MUL,
            HTP_NORM_VARIANT_ADD_NORM_MUL_ADD
        };
        for (int vi = 0; vi < 3; ++vi) {
            const int var = variants[vi];
            memset(g_nsum, 0, sizeof(g_nsum));
            memset(g_nout, 0, sizeof(g_nout));

            struct htp_context ctx;
            init_htp_ctx(&ctx, 4);
            struct htp_tensor ta, tb, tw, tbi, tsum, tout;
            make_tensor(&ta,   g_na,   HTP_TYPE_F32, D, R, 1, 1, 4, D * 4, R * D * 4, R * D * 4);
            make_tensor(&tb,   g_nb,   HTP_TYPE_F32, D, R, 1, 1, 4, D * 4, R * D * 4, R * D * 4);
            make_tensor(&tw,   g_nw,   HTP_TYPE_F32, D, 1, 1, 1, 4, D * 4, D * 4, D * 4);
            make_tensor(&tbi,  g_nbi,  HTP_TYPE_F32, D, 1, 1, 1, 4, D * 4, D * 4, D * 4);
            make_tensor(&tsum, g_nsum, HTP_TYPE_F32, D, R, 1, 1, 4, D * 4, R * D * 4, R * D * 4);
            make_tensor(&tout, g_nout, HTP_TYPE_F32, D, R, 1, 1, 4, D * 4, R * D * 4, R * D * 4);

            struct htp_unary_gdn_layout L;
            CHECK(htp_unary_gdn_solve_layout(&L, D, R, var == HTP_NORM_VARIANT_ADD_NORM_MUL_ADD, true, 4, ctx.vtcm_size),
                  "ADD_NORM layout solve failed");
            struct htp_unary_kernel_params kp;
            memset(&kp, 0, sizeof(kp));
            kp.n_hvx     = L.n_hvx;
            kp.block     = L.block_rows;
            kp.vtcm_size = (uint32_t) L.total_bytes;

            struct htp_ops_context octx;
            memset(&octx, 0, sizeof(octx));
            octx.ctx      = &ctx;
            octx.op       = HTP_OP_NORM;
            octx.src[0]   = &ta;
            octx.src[1]   = &tb;
            if (var >= HTP_NORM_VARIANT_ADD_NORM_MUL)     octx.src[2] = &tw;
            if (var == HTP_NORM_VARIANT_ADD_NORM_MUL_ADD) octx.src[3] = &tbi;
            octx.dsts[0]  = &tsum;
            octx.dsts[1]  = &tout;
            memcpy(&octx.op_params[0], &eps, sizeof(float));
            octx.op_params[15] = var;
            memcpy(octx.kernel_params, &kp, sizeof(kp));

            CHECK(op_unary(&octx) == HTP_STATUS_OK, "ADD_NORM op_unary failed var=%d D=%u", var, (unsigned) D);

            uint64_t t0 = hexagon_sim_read_pcycles();
            op_unary(&octx);
            uint64_t cyc = hexagon_sim_read_pcycles() - t0;

            double max_sum_err = 0.0, max_norm_rel = 0.0;
            for (uint32_t r = 0; r < R; ++r) {
                double mean = 0.0, sq = 0.0;
                for (uint32_t d = 0; d < D; ++d) {
                    float s_ref = g_na[r * D + d] + g_nb[r * D + d];
                    double se = fabs((double) g_nsum[r * D + d] - (double) s_ref);
                    if (se > max_sum_err) max_sum_err = se;
                    mean += (double) s_ref;
                    sq   += (double) s_ref * (double) s_ref;
                }
                mean /= (double) D;
                double var_d = sq / (double) D - mean * mean;
                if (var_d < 0.0) var_d = 0.0;
                double inv = 1.0 / sqrt(var_d + (double) eps);
                for (uint32_t d = 0; d < D; ++d) {
                    double y = ((double) (g_na[r * D + d] + g_nb[r * D + d]) - mean) * inv;
                    if (var >= HTP_NORM_VARIANT_ADD_NORM_MUL)     y *= (double) g_nw[d];
                    if (var == HTP_NORM_VARIANT_ADD_NORM_MUL_ADD) y += (double) g_nbi[d];
                    CHECK(!isnan(g_nout[r * D + d]) && !isinf(g_nout[r * D + d]), "ADD_NORM NaN/Inf");
                    double re = fabs((double) g_nout[r * D + d] - y) / (fabs(y) > 1.0 ? fabs(y) : 1.0);
                    if (re > max_norm_rel) max_norm_rel = re;
                }
            }
            CHECK(max_sum_err < 1e-6,  "ADD_NORM var=%d D=%u max_sum_err=%.2e",  var, (unsigned) D, max_sum_err);
            CHECK(max_norm_rel < 2e-4, "ADD_NORM var=%d D=%u max_norm_rel=%.2e", var, (unsigned) D, max_norm_rel);
            printf("Test2 [ADD_NORM var=%d D=%u R=%u]: pcycles=%llu max_sum_err=%.2e max_norm_rel=%.2e\n",
                   var, (unsigned) D, (unsigned) R, (unsigned long long) cyc, max_sum_err, max_norm_rel);
        }
    }
}

// ---------- Test 3: Vision M-RoPE token-block + fused ROPE+PERMUTE(0,2,1,3)+CPY(F16) ----------
static float    g_qkv_buf[48 * 3 * 16 * 72] __attribute__((aligned(128)));
static float    g_rope_f32[48 * 16 * 72]    __attribute__((aligned(128)));
static _Float16 g_rope_f16[16 * 48 * 72]    __attribute__((aligned(128)));
static int32_t  g_vpos[48 * 4]              __attribute__((aligned(128)));

static void fill_vision_rope_params(int32_t op_params[16]) {
    memset(op_params, 0, sizeof(int32_t) * 16);
    op_params[1] = 36; // d_head / 2
    op_params[2] = 24; // HTP_ROPE_TYPE_VISION
    op_params[4] = 32768;
    float fb = 10000.0f, fs = 1.0f, ef = 0.0f, af = 1.0f, bf = 32.0f, bs = 1.0f;
    int32_t sec[4] = { 18, 18, 18, 18 };
    memcpy(op_params + 5,  &fb, 4);
    memcpy(op_params + 6,  &fs, 4);
    memcpy(op_params + 7,  &ef, 4);
    memcpy(op_params + 8,  &af, 4);
    memcpy(op_params + 9,  &bf, 4);
    memcpy(op_params + 10, &bs, 4);
    memcpy(op_params + 11, sec, sizeof(sec));
}

static void test_vision_rope_and_permute_f16(void) {
    const uint32_t D = 72, H = 16, T = 48;
    const uint32_t nb01 = D * 4u;
    const uint32_t nb02 = 3u * H * D * 4u; // strided QKV view (13824 B)

    for (uint32_t t = 0; t < T; ++t) {
        g_vpos[t]         = (int32_t) (t / 8u);
        g_vpos[t + T]     = (int32_t) (t % 8u);
        g_vpos[t + 2 * T] = (int32_t) (t / 4u);
        g_vpos[t + 3 * T] = (int32_t) (t % 4u);
        for (uint32_t h = 0; h < H; ++h) {
            float * krow = g_qkv_buf + t * (3u * H * D) + H * D + h * D;
            for (uint32_t d = 0; d < D; ++d) {
                krow[d] = det_val(0x7777u, (t * H + h) * D + d, 2.0f);
            }
        }
    }

    struct htp_context ctx;
    init_htp_ctx(&ctx, 8);
    // 448 KiB budget forces tok_block=2 (n_blks=3 per HVX thread for T=48, n_hvx=8),
    // exercising the b+2 < n_blks prefetch & 4-slot wrap-around in both workers.
    ctx.vtcm_size = 448u * 1024u;
    struct htp_tensor t_ksrc, t_pos, t_f32_dst, t_f16_dst;
    make_tensor(&t_ksrc,    g_qkv_buf + H * D, HTP_TYPE_F32, D, H, T, 1, 4, nb01, nb02, T * nb02);
    make_tensor(&t_pos,     g_vpos,            HTP_TYPE_I32, T * 4, 1, 1, 1, 4, T * 16, T * 16, T * 16);
    make_tensor(&t_f32_dst, g_rope_f32,        HTP_TYPE_F32, D, H, T, 1, 4, D * 4, H * D * 4, T * H * D * 4);
    make_tensor(&t_f16_dst, g_rope_f16,        HTP_TYPE_F16, D, T, H, 1, 2, D * 2, T * D * 2, H * T * D * 2);

    // 3A. Unfused F32 Vision M-RoPE (n_blks=3 -> exercises b+2 < n_blks 4-slot wrap-around)
    struct htp_rope_token_blk_vtcm_layout tbl;
    CHECK(htp_rope_token_blk_vtcm_layout_build(&tbl, D, H, T, 8, 0, false, false, ctx.vtcm_size) &&
          tbl.tok_block == 2u,
          "tokblk_f32 layout expected tok_block=2 (got %u)", (unsigned) tbl.tok_block);
    struct htp_rope_kernel_params kp_f32;
    memset(&kp_f32, 0, sizeof(kp_f32));
    kp_f32.n_hvx       = 8;
    kp_f32.div_ne2_ne1 = init_fastdiv_values(H * T);
    kp_f32.div_ne1     = init_fastdiv_values(H);
    struct htp_rope_vtcm_layout rl;
    htp_rope_vtcm_layout_build(&rl, D, kp_f32.n_hvx, 0);
    kp_f32.vtcm_size = (uint32_t) rl.total_bytes;

    struct htp_ops_context octx_f32;
    memset(&octx_f32, 0, sizeof(octx_f32));
    octx_f32.ctx    = &ctx;
    octx_f32.op     = HTP_OP_ROPE;
    octx_f32.src[0] = &t_ksrc;
    octx_f32.src[1] = &t_pos;
    octx_f32.dst    = &t_f32_dst;
    fill_vision_rope_params(octx_f32.op_params);
    memcpy(octx_f32.kernel_params, &kp_f32, sizeof(kp_f32));

    CHECK(op_rope(&octx_f32) == HTP_STATUS_OK, "Vision ROPE F32 token-block failed");
    uint64_t t0 = hexagon_sim_read_pcycles();
    op_rope(&octx_f32);
    uint64_t cyc_f32 = hexagon_sim_read_pcycles() - t0;

    // 3B. Fused Vision M-RoPE + PERMUTE(0,2,1,3) + CPY(F32->F16) (n_blks=3 -> exercises b+2 < n_blks)
    struct htp_rope_token_blk_vtcm_layout pfl;
    CHECK(htp_rope_token_blk_vtcm_layout_build(&pfl, D, H, T, 8, 0, false, true, ctx.vtcm_size) &&
          pfl.tok_block == 2u,
          "PERMUTE_F16 layout expected tok_block=2 (got %u)", (unsigned) pfl.tok_block);
    struct htp_rope_kernel_params kp_pf16 = kp_f32;
    kp_pf16.vtcm_size  = (uint32_t) pfl.total_bytes;
    kp_pf16.fuse_flags = HTP_ROPE_FUSE_PERMUTE_F16;

    struct htp_ops_context octx_pf16 = octx_f32;
    octx_pf16.dst = &t_f16_dst;
    memcpy(octx_pf16.kernel_params, &kp_pf16, sizeof(kp_pf16));

    CHECK(op_rope(&octx_pf16) == HTP_STATUS_OK, "Vision ROPE PERMUTE_F16 failed");
    uint64_t t1 = hexagon_sim_read_pcycles();
    op_rope(&octx_pf16);
    uint64_t cyc_pf16 = hexagon_sim_read_pcycles() - t1;

    // Compare F32 to the FP64 reference. Allow 1 ULP for permuted F16 vs F32 rounded to F16.
    const double theta_scale = pow(10000.0, -2.0 / 36.0);
    double inv_freq[36];
    for (uint32_t k = 0; k < 36u; ++k) {
        const uint32_t local_k = (k < 18u) ? k : (k - 18u);
        inv_freq[k] = pow(theta_scale, (double) local_k);
    }
    double max_f32_abs = 0.0;
    uint32_t max_f16_ulp = 0;
    for (uint32_t t = 0; t < T; ++t) {
        double cos_t[36], sin_t[36];
        for (uint32_t k = 0; k < D / 2u; ++k) {
            const uint32_t sec_idx = (k < 18u) ? 0u : 1u;
            const double   theta   = (double) g_vpos[t + sec_idx * T] * inv_freq[k];
            cos_t[k] = cos(theta);
            sin_t[k] = sin(theta);
        }
        for (uint32_t h = 0; h < H; ++h) {
            const float * src_row = g_qkv_buf + t * (3u * H * D) + H * D + h * D;
            const float * got_f32 = g_rope_f32 + (t * H + h) * D;
            const _Float16 * got_f16 = g_rope_f16 + (h * T + t) * D;
            for (uint32_t k = 0; k < D / 2u; ++k) {
                const double c = cos_t[k], s = sin_t[k];
                const double x0 = (double) src_row[k], x1 = (double) src_row[k + D / 2u];
                const double r0 = x0 * c - x1 * s;
                const double r1 = x0 * s + x1 * c;
                double e0 = fabs((double) got_f32[k] - r0);
                double e1 = fabs((double) got_f32[k + D / 2u] - r1);
                if (e0 > max_f32_abs) max_f32_abs = e0;
                if (e1 > max_f32_abs) max_f32_abs = e1;
            }
            for (uint32_t d = 0; d < D; ++d) {
                _Float16 exp16 = (_Float16) got_f32[d];
                uint16_t a16, b16;
                memcpy(&a16, &got_f16[d], 2);
                memcpy(&b16, &exp16, 2);
                uint32_t u = (a16 > b16) ? (uint32_t) (a16 - b16) : (uint32_t) (b16 - a16);
                if (u > max_f16_ulp) max_f16_ulp = u;
            }
        }
    }
    CHECK(max_f32_abs < 1e-4, "Vision ROPE F32 max_abs=%.3e >= 1e-4", max_f32_abs);
    CHECK(max_f16_ulp <= 1u,  "Vision ROPE PERMUTE_F16 max_f16_ulp=%u > 1", (unsigned) max_f16_ulp);
    printf("Test3 [Vision ROPE D=%u H=%u T=%u]: tokblk_f32=%llu permute_f16=%llu max_f32_abs=%.2e max_f16_ulp=%u\n",
           (unsigned) D, (unsigned) H, (unsigned) T,
           (unsigned long long) cyc_f32, (unsigned long long) cyc_pf16, max_f32_abs, (unsigned) max_f16_ulp);
}

// ---------- Test 4: Token-blocked Vcur PERMUTE(0,2,1,3) F32->F16 in op_cpy ----------
static _Float16 g_vcur_f16[16 * 32 * 72] __attribute__((aligned(128)));

static void test_cpy_permute0213_f16(void) {
    const uint32_t D = 72, T = 16, H = 16;
    const uint32_t nb01 = 3u * H * D * 4u; // token stride inside QKV (13824 B)
    const uint32_t nb02 = D * 4u;          // head stride (contiguous per token!)

    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t h = 0; h < H; ++h) {
            float * vrow = g_qkv_buf + t * (3u * H * D) + 2u * H * D + h * D;
            for (uint32_t d = 0; d < D; ++d) {
                vrow[d] = det_val(0x8888u, (t * H + h) * D + d, 4.0f);
            }
        }
    }
    memset(g_vcur_f16, 0, sizeof(g_vcur_f16));

    struct htp_context ctx;
    init_htp_ctx(&ctx, 8);
    struct htp_tensor t_vsrc, t_vdst;
    // Permuted view: ne=[D, T, H, 1], nb=[4, 3*H*D*4, D*4, T*3*H*D*4]
    make_tensor(&t_vsrc, g_qkv_buf + 2u * H * D, HTP_TYPE_F32, D, T, H, 1, 4, nb01, nb02, T * nb01);
    make_tensor(&t_vdst, g_vcur_f16,             HTP_TYPE_F16, D, T, H, 1, 2, D * 2, T * D * 2, H * T * D * 2);

    struct htp_copy_kernel_params kp;
    memset(&kp, 0, sizeof(kp));
    kp.kernel_type    = HTP_COPY_KERNEL_SAMESHAPE_CONVERT;
    kp.n_hvx          = 8;
    kp.src0_type_size = sizeof(float);
    kp.dst_type_size  = sizeof(uint16_t);
    kp.total_rows     = T * H;
    kp.u.convert.blk_rows      = 16;
    kp.u.convert.div_ne01      = init_fastdiv_values(T);
    kp.u.convert.div_ne02_ne01 = init_fastdiv_values(T * H);

    struct htp_ops_context octx;
    memset(&octx, 0, sizeof(octx));
    octx.ctx    = &ctx;
    octx.op     = HTP_OP_CPY;
    octx.src[0] = &t_vsrc;
    octx.dst    = &t_vdst;
    memcpy(octx.kernel_params, &kp, sizeof(kp));

    CHECK(op_cpy(&octx) == HTP_STATUS_OK, "CPY permute0213 F32->F16 failed");
    uint64_t t0 = hexagon_sim_read_pcycles();
    op_cpy(&octx);
    uint64_t cyc = hexagon_sim_read_pcycles() - t0;

    uint32_t max_ulp = 0;
    for (uint32_t h = 0; h < H; ++h) {
        for (uint32_t t = 0; t < T; ++t) {
            const float *    src_row = g_qkv_buf + t * (3u * H * D) + 2u * H * D + h * D;
            const _Float16 * got_row = g_vcur_f16 + (h * T + t) * D;
            for (uint32_t d = 0; d < D; ++d) {
                _Float16 exp16 = (_Float16) src_row[d];
                uint16_t a16, b16;
                memcpy(&a16, &got_row[d], 2);
                memcpy(&b16, &exp16, 2);
                uint32_t u = (a16 > b16) ? (uint32_t) (a16 - b16) : (uint32_t) (b16 - a16);
                if (u > max_ulp) max_ulp = u;
            }
        }
    }
    CHECK(max_ulp <= 1u, "CPY permute0213 F32->F16 max_ulp=%u > 1", (unsigned) max_ulp);
    printf("Test4 [CPY Vcur permute0213 D=%u T=%u H=%u]: pcycles=%llu max_f16_ulp=%u\n",
           (unsigned) D, (unsigned) T, (unsigned) H, (unsigned long long) cyc, (unsigned) max_ulp);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    printf("=== ViT HTP Lossless Ops Sim Suite (HVX v%d) ===\n", __HVX_ARCH__);
    test_gelu_f32();
    test_add_norm_affine();
    test_vision_rope_and_permute_f16();
    test_cpy_permute0213_f16();
    if (g_failures == 0) {
        printf("ALL VIT SIM TESTS PASSED (HVX v%d)\n", __HVX_ARCH__);
        return 0;
    }
    printf("VIT SIM SUITE FAILED (%d failures)\n", g_failures);
    return 1;
}
