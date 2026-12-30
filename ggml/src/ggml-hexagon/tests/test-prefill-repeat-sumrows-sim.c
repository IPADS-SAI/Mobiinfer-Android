// Multi-arch Hexagon simulator (v73 / v79 / v81 / v85 --timing) bit-exact parity
// and cycle benchmark for HTP prefill kernel optimizations:
//   1. op_repeat: HVX+DMA scalar broadcast (F32/F16, aligned/unaligned, mdev slice)
//   2. op_repeat: HVX+DMA contiguous dim-1 row broadcast ([D, 1, N2, N3] -> [D, nr1, N2, N3])
//   3. op_sum_rows: HVX vdeal(-4) + double-buffered VTCM DMA for ne00 == 4 (plain & clamp)
//   4. dequantize_tiled_weight_to_fp16_task_q2_k: 8-way software-pipelined parity & cycles

#include "sim-stubs.h"

#include <hexagon_sim_timer.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "hex-common.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "repeat-ops.h"
#include "sum-rows-ops.h"

// Include real HTP implementations directly so parity tests exercise production code.
#include "repeat-ops.c"
#include "sum-rows-ops.c"

static dma_queue               g_dma_q[8];
static struct htp_thread_trace g_trace[8];

void work_queue_run(struct work_queue * q, work_queue_func_t fn, void * data, unsigned int n_workers) {
    (void) q;
    for (unsigned int i = 0; i < n_workers; ++i) {
        htp_thread_t th = { &g_dma_q[i & 7u], &g_trace[i & 7u] };
        fn(&th, n_workers, i, data);
    }
}

void hmx_queue_push(hmx_queue_t q, hmx_queue_desc_t d) { (void) q; (void) d; }
void hmx_queue_pop(hmx_queue_t q) { (void) q; }

static uint8_t g_vtcm[1024 * 1024] __attribute__((aligned(128)));
static int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                        \
    do {                                                                             \
        if (!(cond)) {                                                               \
            printf("FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__);   \
            g_failures++;                                                            \
        }                                                                            \
    } while (0)

static void init_ctx(struct htp_context * ctx, struct htp_ops_context * octx,
                     uint32_t n_hvx, uint32_t mdev_idx, uint32_t mdev_count) {
    memset(ctx, 0, sizeof(*ctx));
    memset(octx, 0, sizeof(*octx));
    for (int i = 0; i < 8; ++i) {
        memset(&g_dma_q[i], 0, sizeof(g_dma_q[i]));
        ctx->dma[i] = &g_dma_q[i];
    }
    ctx->vtcm_base       = g_vtcm;
    ctx->vtcm_size       = sizeof(g_vtcm);
    ctx->n_hvx           = n_hvx;
    ctx->n_hvx_div       = init_fastdiv_values(n_hvx);
    ctx->mdev.idx        = mdev_idx;
    ctx->mdev.count      = mdev_count;
    ctx->mdev.count_div  = init_fastdiv_values(mdev_count > 0 ? mdev_count : 1u);
    octx->ctx            = ctx;
    octx->n_hvx          = n_hvx;
    octx->n_hvx_div      = init_fastdiv_values(n_hvx);
}

static void init_repeat_kparams(struct htp_repeat_kernel_params * kp, uint32_t n_hvx,
                                const struct htp_tensor * src, const struct htp_tensor * dst) {
    memset(kp, 0, sizeof(*kp));
    kp->n_hvx    = n_hvx;
    kp->nr0      = dst->ne[0] / src->ne[0];
    kp->nr1      = dst->ne[1] / src->ne[1];
    kp->nr2      = dst->ne[2] / src->ne[2];
    kp->nr3      = dst->ne[3] / src->ne[3];
    kp->div_ne1  = init_fastdiv_values(dst->ne[1]);
    kp->div_ne12 = init_fastdiv_values(dst->ne[1] * dst->ne[2]);
    kp->div_ne01 = init_fastdiv_values(src->ne[1]);
    kp->div_ne02 = init_fastdiv_values(src->ne[2]);
    kp->div_ne03 = init_fastdiv_values(src->ne[3]);
}

static void test_repeat_scalar(void) {
    struct htp_context ctx;
    struct htp_ops_context octx;

    // 1a: F32 1:1 -> 1:2051:4:1 (QSA mask pattern, odd ne1=2051)
    {
        const uint32_t ne1 = 2051, ne2 = 4;
        const size_t n_elms = (size_t) ne1 * ne2;
        float scalar = -INFINITY;
        float * dst = (float *) memalign(128, n_elms * sizeof(float));
        memset(dst, 0x5A, n_elms * sizeof(float));

        struct htp_tensor t_src = {
            .data = (dma_addr_t) (uintptr_t) &scalar,
            .type = HTP_TYPE_F32,
            .ne = { 1, 1, 1, 1 },
            .nb = { 4, 4, 4, 4 },
            .size = 4,
        };
        struct htp_tensor t_dst = {
            .data = (dma_addr_t) (uintptr_t) dst,
            .type = HTP_TYPE_F32,
            .ne = { 1, ne1, ne2, 1 },
            .nb = { 4, 4, ne1 * 4u, ne1 * ne2 * 4u },
            .size = (uint32_t) (n_elms * sizeof(float)),
        };

        init_ctx(&ctx, &octx, 8, 0, 1);
        struct htp_repeat_kernel_params kp;
        init_repeat_kparams(&kp, 8, &t_src, &t_dst);
        octx.op = HTP_OP_REPEAT;
        octx.src[0] = &t_src;
        octx.dst = &t_dst;
        memcpy(octx.kernel_params, &kp, sizeof(kp));

        // Compare cycle counts vs scalar reference
        struct htp_repeat_context ref_ctx = {
            .octx = &octx, .kparams = &kp,
            .nrows_per_hvx = (uint32_t) ((n_elms + 7u) / 8u),
            .total_dst_rows = (uint32_t) n_elms, .row_start = 0, .type_size = 4,
        };
        uint64_t t0 = hexagon_sim_read_pcycles();
        work_queue_run(NULL, repeat_job_per_hvx, &ref_ctx, 8);
        uint64_t cyc_base = hexagon_sim_read_pcycles() - t0;

        memset(dst, 0xA5, n_elms * sizeof(float));
        uint64_t t1 = hexagon_sim_read_pcycles();
        int rc = op_repeat(&octx);
        uint64_t cyc_opt = hexagon_sim_read_pcycles() - t1;

        CHECK(rc == HTP_STATUS_OK, "repeat scalar f32 rc=%d", rc);
        uint32_t exp_bits;
        memcpy(&exp_bits, &scalar, 4);
        size_t diffs = 0;
        for (size_t i = 0; i < n_elms; ++i) {
            uint32_t got_bits;
            memcpy(&got_bits, &dst[i], 4);
            if (got_bits != exp_bits) {
                diffs++;
            }
        }
        CHECK(diffs == 0, "repeat scalar f32 diffs=%zu", diffs);
        printf("[1a] REPEAT scalar F32 (1:1->1:%u:%u:1): BASE=%llu cyc -> OPT=%llu cyc (%.2fx) | diffs=%zu\n",
               (unsigned) ne1, (unsigned) ne2, (unsigned long long) cyc_base, (unsigned long long) cyc_opt,
               cyc_opt ? (double) cyc_base / (double) cyc_opt : 0.0, diffs);
        free(dst);
    }

    // 1b: F16 scalar broadcast with odd byte count (1:1 -> 1:1027:1:1 = 2054 bytes)
    {
        const uint32_t ne1 = 1027;
        uint16_t scalar = 0x3C00u; // 1.0h
        uint16_t * dst = (uint16_t *) memalign(128, (ne1 + 64u) * sizeof(uint16_t));
        memset(dst, 0xCD, (ne1 + 64u) * sizeof(uint16_t));

        struct htp_tensor t_src = {
            .data = (dma_addr_t) (uintptr_t) &scalar,
            .type = HTP_TYPE_F16,
            .ne = { 1, 1, 1, 1 },
            .nb = { 2, 2, 2, 2 },
            .size = 2,
        };
        struct htp_tensor t_dst = {
            .data = (dma_addr_t) (uintptr_t) dst,
            .type = HTP_TYPE_F16,
            .ne = { 1, ne1, 1, 1 },
            .nb = { 2, 2, ne1 * 2u, ne1 * 2u },
            .size = ne1 * 2u,
        };

        init_ctx(&ctx, &octx, 8, 0, 1);
        struct htp_repeat_kernel_params kp;
        init_repeat_kparams(&kp, 8, &t_src, &t_dst);
        octx.op = HTP_OP_REPEAT;
        octx.src[0] = &t_src;
        octx.dst = &t_dst;
        memcpy(octx.kernel_params, &kp, sizeof(kp));

        int rc = op_repeat(&octx);
        CHECK(rc == HTP_STATUS_OK, "repeat scalar f16 rc=%d", rc);
        size_t diffs = 0;
        for (uint32_t i = 0; i < ne1; ++i) {
            if (dst[i] != scalar) diffs++;
        }
        // Canary check beyond end
        for (uint32_t i = ne1; i < ne1 + 64u; ++i) {
            if (dst[i] != 0xCDCDu) diffs++;
        }
        CHECK(diffs == 0, "repeat scalar f16 diffs/oob=%zu", diffs);
        free(dst);
    }

    // 1c: mdev 2-device slice test for scalar broadcast
    {
        const uint32_t ne1 = 513, ne2 = 4;
        const size_t n_elms = (size_t) ne1 * ne2;
        uint32_t scalar = 0x3F800000u;
        uint32_t * dst = (uint32_t *) memalign(128, n_elms * sizeof(uint32_t));
        memset(dst, 0, n_elms * sizeof(uint32_t));

        struct htp_tensor t_src = {
            .data = (dma_addr_t) (uintptr_t) &scalar,
            .type = HTP_TYPE_F32,
            .ne = { 1, 1, 1, 1 }, .nb = { 4, 4, 4, 4 }, .size = 4,
        };
        struct htp_tensor t_dst = {
            .data = (dma_addr_t) (uintptr_t) dst,
            .type = HTP_TYPE_F32,
            .ne = { 1, ne1, ne2, 1 },
            .nb = { 4, 4, ne1 * 4u, ne1 * ne2 * 4u },
            .size = (uint32_t) (n_elms * sizeof(uint32_t)),
        };
        for (uint32_t dev = 0; dev < 2; ++dev) {
            init_ctx(&ctx, &octx, 4, dev, 2);
            struct htp_repeat_kernel_params kp;
            init_repeat_kparams(&kp, 4, &t_src, &t_dst);
            octx.op = HTP_OP_REPEAT;
            octx.src[0] = &t_src;
            octx.dst = &t_dst;
            memcpy(octx.kernel_params, &kp, sizeof(kp));
            CHECK(op_repeat(&octx) == HTP_STATUS_OK, "mdev repeat dev=%u failed", (unsigned) dev);
        }
        size_t diffs = 0;
        for (size_t i = 0; i < n_elms; ++i) {
            if (dst[i] != scalar) diffs++;
        }
        CHECK(diffs == 0, "mdev repeat scalar diffs=%zu", diffs);
        free(dst);
    }
}

static void test_repeat_dim1_row(void) {
    struct htp_context ctx;
    struct htp_ops_context octx;

    // 2a: F32 2048:1:16:1 -> 2048:4:16:1 (exact hc_init pattern)
    const uint32_t ne0 = 2048, nr1 = 4, ne2 = 16;
    const size_t src_elms = (size_t) ne0 * ne2;
    const size_t dst_elms = (size_t) ne0 * nr1 * ne2;
    float * src = (float *) memalign(128, src_elms * sizeof(float));
    float * dst = (float *) memalign(128, dst_elms * sizeof(float));
    for (size_t i = 0; i < src_elms; ++i) {
        src[i] = (float) ((int) (i % 997u) - 498) * 0.125f;
    }
    memset(dst, 0x55, dst_elms * sizeof(float));

    struct htp_tensor t_src = {
        .data = (dma_addr_t) (uintptr_t) src,
        .type = HTP_TYPE_F32,
        .ne = { ne0, 1, ne2, 1 },
        .nb = { 4, ne0 * 4u, ne0 * 4u, ne0 * ne2 * 4u },
        .size = (uint32_t) (src_elms * sizeof(float)),
    };
    struct htp_tensor t_dst = {
        .data = (dma_addr_t) (uintptr_t) dst,
        .type = HTP_TYPE_F32,
        .ne = { ne0, nr1, ne2, 1 },
        .nb = { 4, ne0 * 4u, ne0 * nr1 * 4u, ne0 * nr1 * ne2 * 4u },
        .size = (uint32_t) (dst_elms * sizeof(float)),
    };

    init_ctx(&ctx, &octx, 8, 0, 1);
    struct htp_repeat_kernel_params kp;
    init_repeat_kparams(&kp, 8, &t_src, &t_dst);
    octx.op = HTP_OP_REPEAT;
    octx.src[0] = &t_src;
    octx.dst = &t_dst;
    memcpy(octx.kernel_params, &kp, sizeof(kp));

    int rc = op_repeat(&octx);
    CHECK(rc == HTP_STATUS_OK, "repeat dim1 f32 rc=%d", rc);
    size_t diffs = 0;
    for (uint32_t t = 0; t < ne2; ++t) {
        for (uint32_t r = 0; r < nr1; ++r) {
            const float * s_row = src + (size_t) t * ne0;
            const float * d_row = dst + ((size_t) t * nr1 + r) * ne0;
            if (memcmp(s_row, d_row, ne0 * sizeof(float)) != 0) {
                diffs++;
            }
        }
    }
    CHECK(diffs == 0, "repeat dim1 f32 row diffs=%zu", diffs);
    printf("[2a] REPEAT dim-1 row F32 (%u:1:%u:1 -> %u:%u:%u:1): row diffs=%zu\n",
           (unsigned) ne0, (unsigned) ne2, (unsigned) ne0, (unsigned) nr1, (unsigned) ne2, diffs);
    free(src);
    free(dst);
}

static void run_sum_rows_case(uint32_t nrows, bool do_clamp, float cmin, float cmax, bool bench) {
    struct htp_context ctx;
    struct htp_ops_context octx;

    float * src = (float *) memalign(128, (size_t) nrows * 4u * sizeof(float));
    float * dst = (float *) memalign(128, ((size_t) nrows + 32u) * sizeof(float));
    float * ref = (float *) memalign(128, (size_t) nrows * sizeof(float));

    uint32_t rng = 0x12345678u ^ nrows ^ (do_clamp ? 0xA5A5u : 0u);
    for (size_t i = 0; i < (size_t) nrows * 4u; ++i) {
        rng = rng * 1664525u + 1013904223u;
        int32_t sv = (int32_t) (rng >> 16) - 32768;
        src[i] = (float) sv * 0.001f;
    }
    // Edge values in first few rows
    if (nrows >= 4u) {
        src[0] = -0.0f; src[1] = -0.0f; src[2] = -0.0f; src[3] = -0.0f;
        src[4] =  1e6f; src[5] = -1e6f; src[6] =  0.25f; src[7] =  0.75f;
        src[8] = -50.0f; src[9] = -50.0f; src[10] = -50.0f; src[11] = -50.0f;
        src[12] = 50.0f; src[13] = 50.0f; src[14] = 50.0f; src[15] = 50.0f;
    }
    for (uint32_t i = 0; i < nrows; ++i) {
        const float * r = src + (size_t) i * 4u;
        float s = (r[0] + r[1]) + (r[2] + r[3]);
        if (do_clamp) {
            s = s < cmin ? cmin : (s > cmax ? cmax : s);
        }
        ref[i] = s;
    }
    memset(dst, 0xEE, ((size_t) nrows + 32u) * sizeof(float));

    struct htp_tensor t_src = {
        .data = (dma_addr_t) (uintptr_t) src,
        .type = HTP_TYPE_F32,
        .ne = { 4, nrows, 1, 1 },
        .nb = { 4, 16, nrows * 16u, nrows * 16u },
        .size = nrows * 16u,
    };
    struct htp_tensor t_dst = {
        .data = (dma_addr_t) (uintptr_t) dst,
        .type = HTP_TYPE_F32,
        .ne = { 1, nrows, 1, 1 },
        .nb = { 4, 4, nrows * 4u, nrows * 4u },
        .size = nrows * 4u,
    };

    init_ctx(&ctx, &octx, 8, 0, 1);
    struct htp_sum_rows_kernel_params kp = { .n_hvx = 8, .elems_per_hvx = 0 };
    octx.op = HTP_OP_SUM_ROWS;
    octx.src[0] = &t_src;
    octx.dst = &t_dst;
    memcpy(octx.kernel_params, &kp, sizeof(kp));
    if (do_clamp) {
        octx.op_params[15] = HTP_SUM_ROWS_FLAG_CLAMP;
        memcpy(&octx.op_params[0], &cmin, sizeof(float));
        memcpy(&octx.op_params[1], &cmax, sizeof(float));
    }

    uint64_t cyc_base = 0;
    if (bench) {
        struct sum_rows_context sc = {
            .octx = &octx,
            .src_data = (const uint8_t *) src,
            .dst_data = (uint8_t *) dst,
            .ne00 = 4, .src_stride = 16, .dst_stride = 4,
            .rows_per_hvx = (nrows + 7u) / 8u, .total_rows = nrows,
            .clamp = do_clamp ? 1u : 0u, .cmin = cmin, .cmax = cmax,
        };
        uint64_t t0 = hexagon_sim_read_pcycles();
        work_queue_run(NULL, sum_rows_thread_f32, &sc, 8);
        cyc_base = hexagon_sim_read_pcycles() - t0;
        memset(dst, 0xEE, ((size_t) nrows + 32u) * sizeof(float));
    }

    uint64_t t1 = hexagon_sim_read_pcycles();
    int rc = op_sum_rows(&octx);
    uint64_t cyc_opt = hexagon_sim_read_pcycles() - t1;

    CHECK(rc == HTP_STATUS_OK, "sum_rows ne00=4 nrows=%u rc=%d", (unsigned) nrows, rc);
    size_t diffs = 0;
    float max_abs = 0.0f;
    for (uint32_t i = 0; i < nrows; ++i) {
        uint32_t gb, rb;
        memcpy(&gb, &dst[i], 4);
        memcpy(&rb, &ref[i], 4);
        const float err = fabsf(dst[i] - ref[i]);
        if (err > max_abs) max_abs = err;
#if __HVX_ARCH__ >= 79
        if (gb != rb) {
            if (diffs < 4) {
                printf("  MISMATCH row=%u got=0x%08x (%.6g) ref=0x%08x (%.6g)\n",
                       (unsigned) i, (unsigned) gb, dst[i], (unsigned) rb, ref[i]);
            }
            diffs++;
        }
#else
        const float * sr = src + (size_t) i * 4u;
        const float mag = fabsf(sr[0]) + fabsf(sr[1]) + fabsf(sr[2]) + fabsf(sr[3]);
        const float tol = 1e-5f * (1.0f + mag);
        if (!(err <= tol)) {
            if (diffs < 4) {
                printf("  MISMATCH row=%u got=0x%08x (%.6g) ref=0x%08x (%.6g) err=%.6g\n",
                       (unsigned) i, (unsigned) gb, dst[i], (unsigned) rb, ref[i], err);
            }
            diffs++;
        }
#endif
    }
    // Check canary after nrows
    uint32_t canary = 0xEEEEEEEEu;
    for (uint32_t i = nrows; i < nrows + 32u; ++i) {
        uint32_t gb;
        memcpy(&gb, &dst[i], 4);
        if (gb != canary) diffs++;
    }
    CHECK(diffs == 0, "sum_rows ne00=4 nrows=%u clamp=%d diffs=%zu max_abs=%.3e",
          (unsigned) nrows, (int) do_clamp, diffs, max_abs);
    if (bench) {
        printf("[3] SUM_ROWS ne00=4 nrows=%u clamp=%d: BASE=%llu cyc -> OPT=%llu cyc (%.2fx) | diffs=%zu max_abs=%.3e\n",
               (unsigned) nrows, (int) do_clamp, (unsigned long long) cyc_base, (unsigned long long) cyc_opt,
               cyc_opt ? (double) cyc_base / (double) cyc_opt : 0.0, diffs, max_abs);
    }
    free(src);
    free(dst);
    free(ref);
}

// Compare production ARGMAX and the exact ADD primitive used by the HTP
// binary kernel, followed by a bitwise gather of its output.
static void test_dspark_winner(void) {
    enum { WIDTH = 1056, STRIDE = WIDTH * 3, MAX_ROWS = 3, CASES = 9 };
    static float base[MAX_ROWS][STRIDE] __attribute__((aligned(128)));
    static float bias[MAX_ROWS][WIDTH] __attribute__((aligned(128)));
    static float sum[MAX_ROWS][WIDTH] __attribute__((aligned(128)));
    int32_t reference[MAX_ROWS], winner[MAX_ROWS];
    float logit[MAX_ROWS];

    for (uint32_t nrows = 1; nrows <= MAX_ROWS; nrows += 2) {
        struct htp_context ctx;
        struct htp_ops_context octx;
        init_ctx(&ctx, &octx, HTP_MAX_NHVX, 0, 1);
        struct htp_sum_rows_kernel_params kp = {
            .n_hvx = nrows == 1 ? HTP_MAX_NHVX : nrows,
            .elems_per_hvx = nrows == 1 ? hex_round_up((WIDTH + HTP_MAX_NHVX - 1) / HTP_MAX_NHVX, 32) : 0,
        };
        struct htp_tensor t_base = {
            .data = (dma_addr_t) (uintptr_t) base, .type = HTP_TYPE_F32,
            .ne = { WIDTH, nrows, 1, 1 },
            .nb = { 4, STRIDE * 4, nrows * STRIDE * 4, nrows * STRIDE * 4 },
        };
        struct htp_tensor t_bias = t_base;
        t_bias.data = (dma_addr_t) (uintptr_t) bias;
        t_bias.nb[1] = WIDTH * 4;
        t_bias.nb[2] = t_bias.nb[3] = nrows * WIDTH * 4;
        struct htp_tensor t_sum = t_bias;
        t_sum.data = (dma_addr_t) (uintptr_t) sum;
        struct htp_tensor t_index = {
            .data = (dma_addr_t) (uintptr_t) reference, .type = HTP_TYPE_I32,
            .ne = { nrows, 1, 1, 1 }, .nb = { 4, nrows * 4, nrows * 4, nrows * 4 },
        };
        struct htp_tensor t_logit = {
            .data = (dma_addr_t) (uintptr_t) logit, .type = HTP_TYPE_F32,
            .ne = { 1, 1, nrows, 1 }, .nb = { 4, 4, 4, nrows * 4 },
        };
        octx.op = HTP_OP_ARGMAX;
        memcpy(octx.kernel_params, &kp, sizeof(kp));

        for (int c = 0; c < CASES; ++c) {
            for (uint32_t r = 0; r < nrows; ++r) {
                for (int i = 0; i < WIDTH; ++i) {
                    base[r][i] = -30.0f;
                    bias[r][i] = -1.0f;
                }
                const int first = 31 + 32 * r; // Wins ties against a lower-numbered HVX lane.
                switch (c) {
                    case 0: base[r][first] = -2.0f; bias[r][WIDTH - 1] = 27.0f; break;
                    case 1: base[r][first] = base[r][first + 1] = base[r][WIDTH - 1] = -2.0f; break;
                    case 2:
                        base[r][first] = bias[r][first] = -0.0f;
                        base[r][first + 1] = bias[r][first + 1] = 0.0f;
                        break;
                    case 3: base[r][0] = NAN; base[r][first] = -2.0f; break;
                    case 4: base[r][first] = base[r][WIDTH - 1] = INFINITY; break;
                    case 5:
                        for (int i = 0; i < WIDTH; ++i) base[r][i] = -INFINITY;
                        break;
                    case 6:
                        for (int i = 0; i < WIDTH; ++i) base[r][i] = nanf("0x123");
                        break;
                    case 7: base[r][0] = INFINITY; bias[r][0] = -INFINITY; break;
                    case 8:
                        for (int i = 0; i < WIDTH; ++i) base[r][i] = -INFINITY;
                        base[r][0] = nanf("0x321");
                        break;
                }
                hvx_add_f32_aaa((uint8_t *) sum[r], (const uint8_t *) base[r], (const uint8_t *) bias[r], WIDTH);
            }
            octx.src[0] = &t_sum;
            octx.src[1] = NULL;
            octx.dst = &t_index;
            octx.dsts[1] = NULL;
            octx.op_params[15] = 0;
            t_index.data = (dma_addr_t) (uintptr_t) reference;
            int rc = op_argmax(&octx);
            CHECK(rc == HTP_STATUS_OK, "unfused ARGMAX rows=%u case=%d rc=%d", (unsigned) nrows, c, rc);
            if (rc != HTP_STATUS_OK) continue;

            octx.src[0] = &t_base;
            octx.src[1] = &t_bias;
            octx.dsts[1] = &t_logit;
            octx.op_params[15] = HTP_ARGMAX_FLAG_ADD_LOGIT;
            t_index.data = (dma_addr_t) (uintptr_t) winner;
            rc = op_argmax(&octx);
            CHECK(rc == HTP_STATUS_OK, "fused ARGMAX rows=%u case=%d rc=%d", (unsigned) nrows, c, rc);
            if (rc != HTP_STATUS_OK) continue;

            for (uint32_t r = 0; r < nrows; ++r) {
                CHECK(winner[r] == reference[r] &&
                      memcmp(&logit[r], &sum[r][reference[r]], sizeof(float)) == 0,
                      "winner parity rows=%u row=%u case=%d idx=%d expected=%d",
                      (unsigned) nrows, (unsigned) r, c, (int) winner[r], (int) reference[r]);
                if (c == 1) {
                    CHECK(winner[r] == (int32_t) (31 + r * 32), "tie must select earliest index");
                }
            }
        }
    }
    printf("DSpark winner parity: %d comparisons\n", CASES * (1 + MAX_ROWS));
}

int main(void) {
    test_dspark_winner();
#ifndef DSPARK_WINNER_ONLY
    test_repeat_scalar();
    test_repeat_dim1_row();
    run_sum_rows_case(64,    false, 0.0f,  0.0f, false);
    run_sum_rows_case(65,    false, 0.0f,  0.0f, false);
    run_sum_rows_case(1027,  true, -10.0f, 10.0f, false);
    run_sum_rows_case(2048,  false, 0.0f,  0.0f, true);
    run_sum_rows_case(2048,  true,  -5.0f, 5.0f, true);
#endif

    if (g_failures > 0) {
        printf("FAILED (%d checks)\n", g_failures);
        return 1;
    }
    printf("ALL PASS (0 failures)\n");
    return 0;
}
