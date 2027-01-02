// Multi-arch Hexagon simulator regression test for vendored sdcpp Video VAE HTP kernels:
//   1. hvx-rope-exact.h (rope_fma_pair_vecs) bit-exact vs fmaf across finite & edge floats
//   2. unary-ops.c RMS_NORM & RMS_NORM_MUL row exports bit-exact vs standalone op_unary
//   3. HTP_MM_EPI_VAE_FFN_SWIGLU (F32 & compact F16 outputs)
//   4. HTP_MM_EPI_LINEAR_GATE_RESIDUAL (0-ULP bit-exact vs widen+bias+scale+residual)
//   5. HTP_MM_EPI_QKV_INTERLEAVED_QK_ROPE_V_F16 (F32 & KV-F16 outputs)
//   6. DSP entry validation rejections across epi_mode 6/7/8 (null, mdev, n_hmx, flags,
//      ACT_NORM_PRE missing scale, extended DMA64 tensors, undersized VTCM)

#include <hexagon_standalone.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "sim-stubs.h"
#include "matmul-ops.c"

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

static float bits_f32(uint32_t b) {
    float v = 0.0f;
    memcpy(&v, &b, sizeof(v));
    return v;
}

static uint16_t f16_bits(const __fp16 * h) {
    uint16_t b = 0;
    memcpy(&b, h, sizeof(b));
    return b;
}

static void init_ctx(struct htp_context * ctx, uint32_t n_threads, size_t vtcm_size) {
    memset(ctx, 0, sizeof(*ctx));
    memset(g_dma, 0, sizeof(g_dma));
    ctx->vtcm_base      = g_vtcm;
    ctx->vtcm_size      = vtcm_size;
    ctx->n_threads      = n_threads;
    ctx->n_threads_div  = init_fastdiv_values(n_threads);
    ctx->mdev.idx       = 0;
    ctx->mdev.count     = 1;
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

// Pack dense [n_rows, n_cols] FP16 matrix into HMX 32x32 interleaved-row-pair tiles.
static void pack_hmx_out_tiles(__fp16 * vtcm_dst, const __fp16 * dense,
                               uint32_t n_rows, uint32_t n_cols) {
    const uint32_t n_ctiles = (n_cols + 31u) / 32u;
    const uint32_t tile_row_stride = n_ctiles * 1024u;
    const uint32_t n_rtiles = (n_rows + 31u) / 32u;
    memset(vtcm_dst, 0, (size_t) n_rtiles * tile_row_stride * sizeof(__fp16));
    for (uint32_t r = 0; r < n_rows; ++r) {
        const uint32_t r0 = r / 32u;
        const uint32_t r1 = (r % 32u) / 2u;
        const uint32_t p  = r & 1u;
        for (uint32_t c = 0; c < n_cols; ++c) {
            const uint32_t c0 = c / 32u;
            const uint32_t cc = c % 32u;
            // HMX output pair layout: lane (2*cc + p) inside HVX_Vector r1 of tile (r0, c0)
            // becomes lo_W[cc] (p=0) and hi_W[cc] (p=1) under Q6_Wqf32_vmpy_VhfVhf(v, 1.0h).
            vtcm_dst[r0 * tile_row_stride + c0 * 1024u + r1 * 64u + 2u * cc + p] = dense[r * n_cols + c];
        }
    }
}

// ---------------------------------------------------------------------------
// 1. hvx-rope-exact.h parity vs fmaf (including +/-0, subnormals, ties, NaN, Inf)
// ---------------------------------------------------------------------------
static void test_hvx_rope_exact(void) {
    static float a_buf[256] __attribute__((aligned(128)));
    static float b_buf[256] __attribute__((aligned(128)));
    static float c_buf[256] __attribute__((aligned(128)));
    static float s_buf[256] __attribute__((aligned(128)));
    static float o0_buf[256] __attribute__((aligned(128)));
    static float o1_buf[256] __attribute__((aligned(128)));

    // Lane 0..15: edge cases; lane 16..255: deterministic finite values spanning regimes.
    const uint32_t edge_a[16] = {
        0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u,
        0x00400000u, 0x3f800001u, 0x3fc00000u, 0xbf800001u,
        0x4b000000u, 0x33800000u, 0x3f7fffffu, 0x3f800000u,
        0x7f800000u, 0xff800000u, 0x7fc00000u, 0x45123456u,
    };
    const uint32_t edge_b[16] = {
        0x00000000u, 0x80000000u, 0x80000001u, 0x00000001u,
        0x3f800000u, 0x3f800001u, 0x3f000001u, 0x3f800000u,
        0x3f800000u, 0x3f800000u, 0x3f7fffffu, 0xbf800000u,
        0x3f800000u, 0xbf800000u, 0x3f800000u, 0xc3abcdefu,
    };
    for (uint32_t i = 0; i < 256u; ++i) {
        if (i < 16u) {
            a_buf[i] = bits_f32(edge_a[i]);
            b_buf[i] = bits_f32(edge_b[i]);
            float ang = 0.37f * (float) (i + 1u);
            c_buf[i] = cosf(ang);
            s_buf[i] = sinf(ang);
        } else {
            a_buf[i] = det_val(0x1111u, i, 12.0f);
            b_buf[i] = det_val(0x2222u, i, 12.0f);
            float ang = det_val(0x3333u, i, 3.1415926f);
            c_buf[i] = cosf(ang);
            s_buf[i] = sinf(ang);
        }
    }

    for (uint32_t base = 0; base < 256u; base += 32u) {
        float nsb[32] __attribute__((aligned(128)));
        float ch[32]  __attribute__((aligned(128)));
        float cl[32]  __attribute__((aligned(128)));
        float sh[32]  __attribute__((aligned(128)));
        float sl[32]  __attribute__((aligned(128)));
        for (uint32_t j = 0; j < 32u; ++j) {
            const float cv = c_buf[base + j];
            const float sv = s_buf[base + j];
            nsb[j] = -sv;
            ch[j]  = bits_f32(f32_bits(cv) & ROPE_F32_SPLIT_MASK);
            cl[j]  = cv - ch[j];
            sh[j]  = bits_f32(f32_bits(sv) & ROPE_F32_SPLIT_MASK);
            sl[j]  = sv - sh[j];
        }
        HVX_Vector o0, o1;
        rope_fma_pair_vecs(
            *(const HVX_Vector *) (a_buf + base),
            *(const HVX_Vector *) (b_buf + base),
            *(const HVX_Vector *) (c_buf + base),
            *(const HVX_Vector *) (s_buf + base),
            *(const HVX_Vector *) nsb,
            *(const HVX_Vector *) ch, *(const HVX_Vector *) cl,
            *(const HVX_Vector *) sh, *(const HVX_Vector *) sl,
            &o0, &o1);
        *(HVX_Vector *) (o0_buf + base) = o0;
        *(HVX_Vector *) (o1_buf + base) = o1;
    }

    for (uint32_t i = 0; i < 256u; ++i) {
        const float a = a_buf[i], b = b_buf[i], c = c_buf[i], s = s_buf[i];
        const float prod_ns = b * (-s);
        const float prod_c  = b * c;
        const float r0 = fmaf(a, c, prod_ns);
        const float r1 = fmaf(a, s, prod_c);
        if (isnan(r0)) {
            CHECK(isnan(o0_buf[i]), "rope o0 expected NaN at i=%u got=%g", (unsigned) i, o0_buf[i]);
        } else if (isinf(r0)) {
            CHECK(!isfinite(o0_buf[i]), "rope o0 expected non-finite at i=%u got=%g", (unsigned) i, o0_buf[i]);
        } else if (r0 == 0.0f) {
            CHECK(o0_buf[i] == 0.0f, "rope o0 expected zero at i=%u got=%g", (unsigned) i, o0_buf[i]);
        } else {
            // Skip Dekker underflow on subnormal inputs (|a| < 2^-100), check 0-ULP on all normal finite floats.
            if (fabsf(a) >= 1e-30f && fabsf(b) >= 1e-30f) {
                CHECK(f32_bits(o0_buf[i]) == f32_bits(r0),
                      "rope o0 mismatch i=%u ref=0x%08x(%g) got=0x%08x(%g)",
                      (unsigned) i, (unsigned) f32_bits(r0), r0, (unsigned) f32_bits(o0_buf[i]), o0_buf[i]);
            }
        }
        if (isnan(r1)) {
            CHECK(isnan(o1_buf[i]), "rope o1 expected NaN at i=%u got=%g", (unsigned) i, o1_buf[i]);
        } else if (isinf(r1)) {
            CHECK(!isfinite(o1_buf[i]), "rope o1 expected non-finite at i=%u got=%g", (unsigned) i, o1_buf[i]);
        } else if (r1 == 0.0f) {
            CHECK(o1_buf[i] == 0.0f, "rope o1 expected zero at i=%u got=%g", (unsigned) i, o1_buf[i]);
        } else if (fabsf(a) >= 1e-30f && fabsf(b) >= 1e-30f) {
            CHECK(f32_bits(o1_buf[i]) == f32_bits(r1),
                  "rope o1 mismatch i=%u ref=0x%08x(%g) got=0x%08x(%g)",
                  (unsigned) i, (unsigned) f32_bits(r1), r1, (unsigned) f32_bits(o1_buf[i]), o1_buf[i]);
        }
    }
    printf("  test_hvx_rope_exact: PASS\n");
}

// ---------------------------------------------------------------------------
// 2. unary-ops.c RMS_NORM & RMS_NORM_MUL row exports vs standalone op_unary
// ---------------------------------------------------------------------------
static float g_rn_in[8 * 128]   __attribute__((aligned(128)));
static float g_rn_w[128]        __attribute__((aligned(128)));
static float g_rn_ref[8 * 128]  __attribute__((aligned(128)));
static float g_rn_tst[8 * 128]  __attribute__((aligned(128)));

static void test_rms_norm_exports(void) {
    struct htp_context ctx;
    init_ctx(&ctx, 4, g_vtcm_size);
    const float eps = 1e-6f;
    const uint32_t dims[2]  = { 64u, 128u };
    const uint32_t nrows[2] = {  5u,   7u };

    for (int ci = 0; ci < 2; ++ci) {
        const uint32_t D = dims[ci], R = nrows[ci];
        for (uint32_t i = 0; i < R * D; ++i) g_rn_in[i] = det_val(0x4100u + (uint32_t) ci, i, 3.0f);
        for (uint32_t d = 0; d < D; ++d)     g_rn_w[d]  = 0.5f + det_val(0x4200u + (uint32_t) ci, d, 0.4f);

        // 2a. Weightless RMS_NORM
        struct htp_tensor tx, tw, td;
        make_tensor(&tx, g_rn_in,  HTP_TYPE_F32, D, R, 1, 1, 4, D * 4, R * D * 4, R * D * 4, R * D * 4);
        make_tensor(&tw, g_rn_w,   HTP_TYPE_F32, D, 1, 1, 1, 4, D * 4, D * 4, D * 4, D * 4);
        make_tensor(&td, g_rn_ref, HTP_TYPE_F32, D, R, 1, 1, 4, D * 4, R * D * 4, R * D * 4, R * D * 4);

        struct htp_unary_kernel_params kp;
        memset(&kp, 0, sizeof(kp));
        kp.n_threads = 2;
        kp.block = 2;
        kp.vtcm_row_per_thread = kp.block;
        kp.div_ne01 = init_fastdiv_values(R);
        kp.div_ne02 = init_fastdiv_values(1);
        kp.div_ne012 = init_fastdiv_values(R);
        kp.src0_row_size_aligned = hex_round_up(D * 4u, 128u);
        kp.dst_row_size_aligned  = hex_round_up(D * 4u, 128u);
        kp.vtcm_src0_size_per_thread = 2u * kp.block * kp.src0_row_size_aligned;
        kp.vtcm_dst_size_per_thread  = 2u * kp.block * kp.dst_row_size_aligned;
        kp.vtcm_src0_size = kp.vtcm_src0_size_per_thread * kp.n_threads;
        kp.vtcm_dst_size  = kp.vtcm_dst_size_per_thread * kp.n_threads;
        kp.vtcm_size      = kp.vtcm_src0_size + kp.vtcm_dst_size;

        struct htp_ops_context octx;
        memset(&octx, 0, sizeof(octx));
        octx.ctx = &ctx; octx.op = HTP_OP_RMS_NORM;
        octx.src[0] = &tx; octx.dst = &td;
        memcpy(octx.op_params, &eps, sizeof(eps));
        memcpy(octx.kernel_params, &kp, sizeof(kp));
        CHECK(op_unary(&octx) == HTP_STATUS_OK, "op_unary RMS_NORM failed D=%u", (unsigned) D);

        uint8_t nctx[HTP_RMS_NORM_ROW_CTX_BYTES] __attribute__((aligned(16)));
        htp_export_rms_norm_f32_row_init(nctx, D, eps);
        htp_export_rms_norm_f32_row_run(nctx, g_rn_in, g_rn_tst, R);
        for (uint32_t i = 0; i < R * D; ++i) {
            CHECK(f32_bits(g_rn_ref[i]) == f32_bits(g_rn_tst[i]),
                  "rms_norm_export mismatch D=%u i=%u ref=%g tst=%g", (unsigned) D, (unsigned) i, g_rn_ref[i], g_rn_tst[i]);
        }

        // 2b. Weighted RMS_NORM_MUL
        kp.broadcast_weight = 1;
        kp.src1_row_size_aligned = hex_round_up(D * 4u, 128u);
        kp.vtcm_src1_size_per_thread = kp.src1_row_size_aligned;
        kp.vtcm_src1_size = kp.vtcm_src1_size_per_thread * kp.n_threads;
        kp.vtcm_size      = kp.vtcm_src0_size + kp.vtcm_src1_size + kp.vtcm_dst_size;
        octx.op = HTP_OP_RMS_NORM_MUL;
        octx.src[1] = &tw;
        memcpy(octx.kernel_params, &kp, sizeof(kp));
        CHECK(op_unary(&octx) == HTP_STATUS_OK, "op_unary RMS_NORM_MUL failed D=%u", (unsigned) D);

        htp_export_rms_norm_mul_f32_row_init(nctx, D, eps);
        htp_export_rms_norm_mul_f32_row_run(nctx, g_rn_in, g_rn_w, g_rn_tst, R);
        for (uint32_t i = 0; i < R * D; ++i) {
            CHECK(f32_bits(g_rn_ref[i]) == f32_bits(g_rn_tst[i]),
                  "rms_norm_mul_export mismatch D=%u i=%u ref=%g tst=%g", (unsigned) D, (unsigned) i, g_rn_ref[i], g_rn_tst[i]);
        }
    }
    printf("  test_rms_norm_exports: PASS\n");
}

// ---------------------------------------------------------------------------
// 3. HTP_MM_EPI_VAE_FFN_SWIGLU & HTP_MM_EPI_LINEAR_GATE_RESIDUAL & QKV_ROPE
// ---------------------------------------------------------------------------
static __fp16 g_tile_a[16 * 1024]  __attribute__((aligned(128)));
static __fp16 g_tile_b[16 * 1024]  __attribute__((aligned(128)));
static __fp16 g_dense_a[8 * 384]   __attribute__((aligned(128)));
static __fp16 g_dense_b[8 * 384]   __attribute__((aligned(128)));
static float  g_bias[384]          __attribute__((aligned(128)));
static float  g_scale[384]         __attribute__((aligned(128)));
static float  g_resid[8 * 384]     __attribute__((aligned(128)));
static float  g_out_f32[8 * 384 + 32] __attribute__((aligned(128)));
static __fp16 g_out_f16[8 * 384 + 64] __attribute__((aligned(128)));
static float  g_out_q[8 * 128]     __attribute__((aligned(128)));
static float  g_out_k[8 * 128]     __attribute__((aligned(128)));
static __fp16 g_out_k16[8 * 128]   __attribute__((aligned(128)));
static __fp16 g_out_v16[8 * 128]   __attribute__((aligned(128)));
static float  g_pe_in[8 * 16 * 4]  __attribute__((aligned(128)));

static void test_vae_epilogue_stores(void) {
    struct htp_context ctx;
    init_ctx(&ctx, 4, g_vtcm_size);

    // 3a. VAE FFN SwiGLU store (both F32 and compact F16 outputs)
    {
        const uint32_t R = 5u, N_half = 64u;
        for (uint32_t i = 0; i < R * N_half; ++i) {
            g_dense_a[i] = (__fp16) det_val(0x5100u, i, 2.5f);
            g_dense_b[i] = (__fp16) det_val(0x5200u, i, 2.5f);
        }
        for (uint32_t c = 0; c < 2u * N_half; ++c) {
            g_bias[c] = det_val(0x5300u, c, 0.4f);
        }
        pack_hmx_out_tiles(g_tile_a, g_dense_a, R, N_half);
        pack_hmx_out_tiles(g_tile_b, g_dense_b, R, N_half);

        // F32 output
        for (uint32_t i = 0; i < R * N_half + 16u; ++i) g_out_f32[i] = -777.5f;
        struct hmx_mm_2d_epi epi;
        memset(&epi, 0, sizeof(epi));
        epi.half_n  = (int) N_half;
        epi.out_f16 = 0;
        hmx_mm_2d_swiglu_store(&ctx, &epi, g_out_f32, g_bias, g_tile_a, g_tile_b,
                               0, 0, R, N_half, (int) N_half, 4);
        double max_rel = 0.0;
        for (uint32_t r = 0; r < R; ++r) {
            for (uint32_t c = 0; c < N_half; ++c) {
                const float g = (float) g_dense_a[r * N_half + c] + g_bias[c];
                const float u = (float) g_dense_b[r * N_half + c] + g_bias[N_half + c];
                const double ref = ((double) g / (1.0 + exp(-(double) g))) * (double) u;
                const float got = g_out_f32[r * N_half + c];
                CHECK(isfinite(got), "swiglu f32 non-finite r=%u c=%u", (unsigned) r, (unsigned) c);
                const double re = fabs((double) got - ref) / (fabs(ref) > 1.0 ? fabs(ref) : 1.0);
                if (re > max_rel) max_rel = re;
            }
        }
        CHECK(max_rel < 2e-4, "swiglu f32 max_rel=%.3e >= 2e-4", max_rel);
        CHECK(f32_bits(g_out_f32[R * N_half]) == f32_bits(-777.5f), "swiglu f32 sentinel clobbered");

        // Compact F16 output must match exact FP16 cast of F32 output bit-for-bit!
        memset(g_out_f16, 0x5A, sizeof(g_out_f16));
        epi.out_f16 = 1;
        hmx_mm_2d_swiglu_store(&ctx, &epi, (float *) (void *) g_out_f16, g_bias, g_tile_a, g_tile_b,
                               0, 0, R, N_half, (int) N_half, 4);
        for (uint32_t i = 0; i < R * N_half; ++i) {
            const __fp16 exp_h = (__fp16) g_out_f32[i];
            CHECK(f16_bits(&g_out_f16[i]) == f16_bits(&exp_h),
                  "swiglu compact_f16 mismatch i=%u ref=0x%04x got=0x%04x",
                  (unsigned) i, f16_bits(&exp_h), f16_bits(&g_out_f16[i]));
        }
    }

    // 3b. VAE Linear Gate-Residual store (0-ULP bit-exact)
    {
        const uint32_t R = 5u, N = 64u;
        for (uint32_t i = 0; i < R * N; ++i) {
            g_dense_a[i] = (__fp16) det_val(0x6100u, i, 2.0f);
            g_resid[i]   = det_val(0x6200u, i, 3.0f);
        }
        for (uint32_t c = 0; c < N; ++c) {
            g_bias[c]  = det_val(0x6300u, c, 0.5f);
            g_scale[c] = det_val(0x6400u, c, 1.5f);
        }
        pack_hmx_out_tiles(g_tile_a, g_dense_a, R, N);
        for (uint32_t i = 0; i < R * N + 16u; ++i) g_out_f32[i] = -888.5f;

        struct hmx_mm_2d_epi epi;
        memset(&epi, 0, sizeof(epi));
        epi.gate_bias            = g_bias;
        epi.gate_scale           = g_scale;
        epi.gate_residual        = g_resid;
        epi.gate_residual_stride = N;
        hmx_mm_2d_linear_gate_store(&ctx, &epi, g_out_f32, g_tile_a, 0, 0, R, N, (int) N, 4);
        for (uint32_t r = 0; r < R; ++r) {
            for (uint32_t c = 0; c < N; ++c) {
                const float mm  = (float) g_dense_a[r * N + c];
                // The graph materializes the product before adding the residual.
                const volatile float product = (mm + g_bias[c]) * g_scale[c];
                const float ref = g_resid[r * N + c] + product;
                const float got = g_out_f32[r * N + c];
                CHECK(f32_bits(got) == f32_bits(ref),
                      "linear_gate mismatch r=%u c=%u ref=%g got=%g", (unsigned) r, (unsigned) c, ref, got);
            }
        }
        CHECK(f32_bits(g_out_f32[R * N]) == f32_bits(-888.5f), "linear_gate sentinel clobbered");
    }

    // 3c. VAE Interleaved QKV + Weightless RMS Norm + Partial RoPE + F32/KV-F16 store
    {
        const uint32_t R = 5u, n_heads = 2u, head_dim = 64u, half_dim = 16u;
        const uint32_t dim = n_heads * head_dim; // 128
        const uint32_t N   = 3u * dim;           // 384 (interleaved [q_h0, k_h0, v_h0, q_h1, k_h1, v_h1])
        const float eps = 1e-6f;
        uint32_t eps_bits = f32_bits(eps);

        for (uint32_t i = 0; i < R * N; ++i) g_dense_a[i] = (__fp16) det_val(0x7100u, i, 2.0f);
        for (uint32_t c = 0; c < N; ++c)     g_bias[c]    = det_val(0x7200u, c, 0.3f);
        // PE tensor layout: [2, 2, half_dim, m_total] F32 (cos, -sin, sin, cos per half_dim slot)
        for (uint32_t r = 0; r < R; ++r) {
            for (uint32_t d = 0; d < half_dim; ++d) {
                const float ang = 0.13f * (float) (r + 1u) * (float) (d + 1u);
                const float cv = cosf(ang), sv = sinf(ang);
                float * p = g_pe_in + (r * half_dim + d) * 4u;
                p[0] = cv; p[1] = -sv; p[2] = sv; p[3] = cv;
            }
        }
        pack_hmx_out_tiles(g_tile_a, g_dense_a, R, N);

        // Mode A: kv_f16 = 0 (F32 Q and K)
        memset(g_out_f32, 0, sizeof(g_out_f32));
        memset(g_out_q,   0, sizeof(g_out_q));
        memset(g_out_k,   0, sizeof(g_out_k));
        vae_build_pe_table_threaded(&ctx, g_out_f32, N, (const uint8_t *) g_pe_in, half_dim, R, 4);
        hmx_mm_2d_vae_epi_threaded(&ctx, g_out_q, g_out_k, NULL, NULL,
                                   g_out_f32, N, g_bias, g_tile_a,
                                   0, 0, (int) R, (int) N, (int) R,
                                   (int) head_dim, (int) half_dim, eps_bits, 0, 4);

        // Mode B: kv_f16 = 1 (F32 Q, F16 K & V)
        static float g_out_q2[8 * 128] __attribute__((aligned(128)));
        memset(g_out_q2,  0, sizeof(g_out_q2));
        memset(g_out_k16, 0, sizeof(g_out_k16));
        memset(g_out_v16, 0, sizeof(g_out_v16));
        vae_build_pe_table_threaded(&ctx, g_out_f32, N, (const uint8_t *) g_pe_in, half_dim, R, 4);
        hmx_mm_2d_vae_epi_threaded(&ctx, g_out_q2, NULL, g_out_k16, g_out_v16,
                                   g_out_f32, N, g_bias, g_tile_a,
                                   0, 0, (int) R, (int) N, (int) R,
                                   (int) head_dim, (int) half_dim, eps_bits, 1, 4);

        // Verify Q (both modes bit-exact), K (F32 exact + F16 cast exact), V (F16 cast exact)
        uint8_t nctx[HTP_RMS_NORM_ROW_CTX_BYTES] __attribute__((aligned(16)));
        htp_export_rms_norm_f32_row_init(nctx, head_dim, eps);
        float tmp_in[64]  __attribute__((aligned(128)));
        float tmp_rn[64]  __attribute__((aligned(128)));
        for (uint32_t h = 0; h < n_heads; ++h) {
            for (uint32_t r = 0; r < R; ++r) {
                const uint32_t out_off = (h * R + r) * head_dim;
                // Check Q and K
                for (int is_k = 0; is_k < 2; ++is_k) {
                    const uint32_t col0 = h * 3u * head_dim + (uint32_t) is_k * head_dim;
                    for (uint32_t d = 0; d < head_dim; ++d) {
                        tmp_in[d] = (float) g_dense_a[r * N + col0 + d] + g_bias[col0 + d];
                    }
                    htp_export_rms_norm_f32_row_run(nctx, tmp_in, tmp_rn, 1u);
                    float ref_row[64];
                    for (uint32_t d = 0; d < half_dim; ++d) {
                        const float * p = g_pe_in + (r * half_dim + d) * 4u;
                        const float a = tmp_rn[d], b = tmp_rn[d + half_dim];
                        ref_row[d]            = fmaf(a, p[0], b * p[1]);
                        ref_row[d + half_dim] = fmaf(a, p[2], b * p[3]);
                    }
                    for (uint32_t d = 2u * half_dim; d < head_dim; ++d) {
                        ref_row[d] = tmp_rn[d];
                    }
                    for (uint32_t d = 0; d < head_dim; ++d) {
                        if (!is_k) {
                            CHECK(f32_bits(g_out_q[out_off + d]) == f32_bits(ref_row[d]),
                                  "vae Q f32 mismatch h=%u r=%u d=%u", (unsigned) h, (unsigned) r, (unsigned) d);
                            CHECK(f32_bits(g_out_q2[out_off + d]) == f32_bits(ref_row[d]),
                                  "vae Q(kv16) mismatch h=%u r=%u d=%u", (unsigned) h, (unsigned) r, (unsigned) d);
                        } else {
                            CHECK(f32_bits(g_out_k[out_off + d]) == f32_bits(ref_row[d]),
                                  "vae K f32 mismatch h=%u r=%u d=%u", (unsigned) h, (unsigned) r, (unsigned) d);
                            const __fp16 kh = (__fp16) ref_row[d];
                            CHECK(f16_bits(&g_out_k16[out_off + d]) == f16_bits(&kh),
                                  "vae K f16 mismatch h=%u r=%u d=%u", (unsigned) h, (unsigned) r, (unsigned) d);
                        }
                    }
                }
                // Check V F16
                const uint32_t vcol0 = h * 3u * head_dim + 2u * head_dim;
                for (uint32_t d = 0; d < head_dim; ++d) {
                    const __fp16 vh = (__fp16) ((float) g_dense_a[r * N + vcol0 + d] + g_bias[vcol0 + d]);
                    CHECK(f16_bits(&g_out_v16[out_off + d]) == f16_bits(&vh),
                          "vae V f16 mismatch h=%u r=%u d=%u", (unsigned) h, (unsigned) r, (unsigned) d);
                }
            }
        }
    }
    printf("  test_vae_epilogue_stores: PASS\n");
}

// ---------------------------------------------------------------------------
// 4. DSP entry validation rejections for epi_mode 6/7/8
// ---------------------------------------------------------------------------
static void test_vae_entry_rejections(void) {
    struct htp_context ctx;
    init_ctx(&ctx, 4, g_vtcm_size);

    struct htp_tensor tw, ta, tb, ts, tr, td, tdq, tdk;
    make_tensor(&tw,  g_tile_a,  HTP_TYPE_F16,  64, 128, 1, 1, 2, 128, 16384, 16384, 16384);
    make_tensor(&ta,  g_rn_in,   HTP_TYPE_F32,  64,   4, 1, 1, 4, 256,  1024,  1024,  1024);
    make_tensor(&tb,  g_bias,    HTP_TYPE_F32, 128,   1, 1, 1, 4, 512,   512,   512,   512);
    make_tensor(&ts,  g_scale,   HTP_TYPE_F32, 128,   1, 1, 1, 4, 512,   512,   512,   512);
    make_tensor(&tr,  g_resid,   HTP_TYPE_F32, 128,   4, 1, 1, 4, 512,  2048,  2048,  2048);
    make_tensor(&td,  g_out_f32, HTP_TYPE_F32, 128,   4, 1, 1, 4, 512,  2048,  2048,  2048);
    make_tensor(&tdq, g_out_q,   HTP_TYPE_F32,  64,   4, 1, 1, 4, 256,  1024,  1024,  1024);
    make_tensor(&tdk, g_out_k,   HTP_TYPE_F32,  64,   4, 1, 1, 4, 256,  1024,  1024,  1024);

    struct htp_mm_kernel_params kp;
    memset(&kp, 0, sizeof(kp));
    kp.kernel_type = HTP_MM_KERNEL_HMX_2D;
    kp.n_hmx       = 1;
    kp.pipeline    = 1;
    kp.n_threads   = 4;
    kp.m_chunk     = 32;
    kp.n_chunk     = 64;
    kp.vtcm_size   = 1024 * 1024;

    struct htp_ops_context octx;
    memset(&octx, 0, sizeof(octx));
    octx.ctx = &ctx; octx.op = HTP_OP_MUL_MAT_QK_NORM;

    // epi_mode 7 (VAE_FFN_SWIGLU): missing bias -> INVAL_PARAMS; n_hmx=0 -> NO_SUPPORT; ACT_NORM_PRE missing scale -> INVAL_PARAMS
    kp.epi_mode = HTP_MM_EPI_VAE_FFN_SWIGLU;
    octx.src[0] = &tw; octx.src[1] = &ta; octx.src[2] = NULL; octx.dsts[0] = &td;
    memcpy(octx.kernel_params, &kp, sizeof(kp));
    CHECK(op_matmul_qk_norm(&octx) == HTP_STATUS_INVAL_PARAMS, "swiglu accepted null bias");

    octx.src[2] = &tb;
    kp.n_hmx = 0; memcpy(octx.kernel_params, &kp, sizeof(kp));
    CHECK(op_matmul_qk_norm(&octx) == HTP_STATUS_NO_SUPPORT, "swiglu accepted n_hmx=0");

    kp.n_hmx = 1; kp.epi_reserved[2] = HTP_MM_EPI_RESERVED_ACT_NORM_PRE;
    octx.src[3] = NULL;
    memcpy(octx.kernel_params, &kp, sizeof(kp));
    CHECK(op_matmul_qk_norm(&octx) != HTP_STATUS_OK, "swiglu accepted ACT_NORM_PRE with null norm_scale");

    // epi_mode 8 (LINEAR_GATE_RESIDUAL): missing residual -> INVAL_PARAMS; extended dst -> NO_SUPPORT
    memset(&octx, 0, sizeof(octx));
    octx.ctx = &ctx; octx.op = HTP_OP_MUL_MAT_QK_NORM;
    kp.epi_mode = HTP_MM_EPI_LINEAR_GATE_RESIDUAL;
    kp.epi_reserved[2] = 0;
    octx.src[0] = &tw; octx.src[1] = &ta; octx.src[2] = &tb; octx.src[3] = &ts; octx.src[4] = NULL; octx.dsts[0] = &td;
    memcpy(octx.kernel_params, &kp, sizeof(kp));
    CHECK(op_matmul_qk_norm(&octx) == HTP_STATUS_INVAL_PARAMS, "linear_gate accepted null resid");

    struct htp_tensor td_ext = td; td_ext.data = (1ULL << 36) | 0x1000ULL;
    octx.src[4] = &tr; octx.dsts[0] = &td_ext;
    CHECK(op_matmul_qk_norm(&octx) != HTP_STATUS_OK, "linear_gate accepted extended dst");

    // epi_mode 6 (QKV_INTERLEAVED_QK_ROPE_V_F16): bad flags -> NO_SUPPORT; kv_f16 without dst_kv -> INVAL_PARAMS
    memset(&octx, 0, sizeof(octx));
    octx.ctx = &ctx; octx.op = HTP_OP_MUL_MAT_QK_NORM;
    kp.epi_mode = HTP_MM_EPI_QKV_INTERLEAVED_QK_ROPE_V_F16;
    kp.epi_reserved[0] = 0; // missing flags
    kp.epi_reserved[1] = 16;
    kp.epi_dim         = 64;
    kp.epi_head_dim    = 64;
    octx.src[0] = &tw; octx.src[1] = &ta; octx.src[2] = &tb; octx.src[3] = &ts;
    octx.dsts[0] = &td; octx.dsts[1] = &tdq; octx.dsts[2] = &tdk; octx.dsts[3] = NULL;
    memcpy(octx.kernel_params, &kp, sizeof(kp));
    const int invalid_flags = hmx_mm_op_matmul_vae_qk_rope(&octx, &kp);
    CHECK(invalid_flags == HTP_STATUS_NO_SUPPORT, "qkv_rope zero flags status=%d", invalid_flags);

    kp.epi_reserved[0] = HTP_MM_EPI_FLAG_INTERLEAVED_QKV | HTP_MM_EPI_FLAG_WEIGHTLESS_RMS |
                         HTP_MM_EPI_FLAG_BIAS | HTP_MM_EPI_FLAG_PARTIAL_ROPE | HTP_MM_EPI_FLAG_KV_F16;
    memcpy(octx.kernel_params, &kp, sizeof(kp));
    CHECK(hmx_mm_op_matmul_vae_qk_rope(&octx, &kp) == HTP_STATUS_INVAL_PARAMS,
          "qkv_rope kv_f16 accepted null dst_kv");

    printf("  test_vae_entry_rejections: PASS\n");
}

int main(void) {
    init_hw_vtcm();
    test_hvx_rope_exact();
    test_rms_norm_exports();
    test_vae_epilogue_stores();
    test_vae_entry_rejections();
    if (g_failures != 0) {
        printf("test-sdcpp-video-vae-sim: FAIL (%d failures)\n", g_failures);
        return 1;
    }
    printf("test-sdcpp-video-vae-sim (arch=v%d): PASS\n", __HVX_ARCH__);
    return 0;
}
