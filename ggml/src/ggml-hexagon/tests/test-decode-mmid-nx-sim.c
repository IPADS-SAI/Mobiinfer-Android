// Hexagon simulator (v73 / v79 / v81 / v85) bit-exact parity, load-balance &
// continuous-DMA-streaming test compiling and running real production matmul-ops.c
// kernels for Wave 2.14 decode/spec-verify optimizations:
//   1. hvx_mv_id_nx_tiled (M=1 MUL_MAT_ID_NX / SLAB_NX): unified cross-weight (p, ct)
//      sharding + cyclic per-active-expert remainder rotation + continuous cross-expert
//      & cross-weight DMA streaming (Q3_K, Q4_0, Q2_K 1D, Q4_K; nth=6 & 8; skipped -1 IDs).
//   2. hvx_mv_id_tiled (M=1 MUL_MAT_ID / SLAB): continuous cross-expert DMA streaming
//      with batch_cap small-K coalescing + cyclic remainder rotation (Q4_K & Q3_K).
//   3. hvx_mm_nx_2d_tiled (M=1 & M=6 dense MUL_MAT_NX): unified cross-weight (widx, ct)
//      sharding + continuous cross-weight DMA streaming across hc_down+hc_inject (256+4),
//      ssm_beta+ssm_alpha+attn_gate (32+32+512), and shexp_gate+shexp_up (512+512, Q2_K 1D).

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "sim-stubs.h"

#include "matmul-ops.c"

static uint32_t g_wq_calls        = 0;
static uint32_t g_mid_drains      = 0;
static uint32_t g_th_pushes[8]    = {0};
static uint32_t g_th_max_pushes   = 0;
static uint32_t g_th_min_pushes   = 0;
static uint64_t g_dma_bytes_total = 0;

void sim_dma_record(size_t bytes) {
    g_dma_bytes_total += (uint64_t) bytes;
}

int htp_registry_begin_op(struct htp_context * ctx, uint32_t id, uint32_t * out_epoch) {
    (void) ctx; (void) id; if (out_epoch) *out_epoch = 0; return 0;
}
int htp_registry_end_op(struct htp_context * ctx, uint32_t id) {
    (void) ctx; (void) id; return 0;
}
int htp_registry_fill_table(struct htp_context * ctx, uint32_t id, int32_t family, uint32_t n_slots,
                            struct htp_slab_addr_entry * table) {
    (void) ctx; (void) id; (void) family; (void) n_slots; (void) table; return 0;
}
int htp_fill_chunk_routes(struct htp_context * ctx, uint32_t family, const struct htp_tensor * bank,
                          const struct htp_tensor * ids, const struct htp_tensor * routes, uint32_t n) {
    (void) ctx; (void) family; (void) bank; (void) ids; (void) routes; (void) n; return HTP_STATUS_OK;
}

bool work_queue_run(work_queue_t q, work_queue_func_t fn, void * data, unsigned int n_workers) {
    (void) q;
    g_wq_calls++;
    static dma_queue th_dma[8];
    static struct htp_thread_trace th_tr[8];
    g_mid_drains    = 0;
    g_th_max_pushes = 0;
    g_th_min_pushes = 0xFFFFFFFFu;
    for (unsigned int i = 0; i < n_workers; ++i) {
        th_dma[i].head       = 0;
        th_dma[i].tail       = 0;
        th_dma[i].mid_drains = 0;
        th_dma[i].push_cnt   = 0;
        htp_thread_t th = { .dma_q = &th_dma[i], .trace = &th_tr[i] };
        fn(&th, n_workers, i, data);
        if (th_dma[i].head != th_dma[i].tail) {
            printf("FAIL: worker %u left %u unflushed DMA entries!\n",
                   i, (unsigned) (th_dma[i].tail - th_dma[i].head));
            exit(1);
        }
        g_th_pushes[i] = th_dma[i].push_cnt;
        g_mid_drains  += th_dma[i].mid_drains;
        if (th_dma[i].push_cnt > g_th_max_pushes) g_th_max_pushes = th_dma[i].push_cnt;
        if (th_dma[i].push_cnt < g_th_min_pushes) g_th_min_pushes = th_dma[i].push_cnt;
    }
    return true;
}

bool hmx_queue_push(hmx_queue_t q, struct hmx_queue_desc d) { (void) q; (void) d; return false; }
void hmx_queue_pop(hmx_queue_t q) { (void) q; }
void hmx_queue_flush(hmx_queue_t q) { (void) q; }

static int g_failures = 0;
#define CHECK(cond, fmt, ...) do { \
    if (!(cond)) { \
        printf("FAIL: " fmt "\n", ##__VA_ARGS__); \
        g_failures++; \
    } \
} while (0)

static uint32_t xorshift32(uint32_t * s) {
    uint32_t x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *s = x;
    return x;
}

static void fill_tiled_weights(uint8_t * dst, enum htp_data_type wtype, size_t n_tiles, uint32_t seed) {
    const size_t tsz = htp_tensor_get_tile_size(wtype);
    uint32_t s = seed;
    for (size_t t = 0; t < n_tiles; ++t) {
        uint8_t  * p = dst + t * tsz;
        uint32_t * w = (uint32_t *) p;
        for (size_t i = 0; i < tsz / 4u; ++i) {
            w[i] = xorshift32(&s);
        }
        // Sanitize all 16-bit half-float scale lanes so no tile ever produces NaN/Inf.
        uint16_t * h = (uint16_t *) p;
        for (size_t i = 0; i < tsz / 2u; ++i) {
            if ((h[i] & 0x7C00u) == 0x7C00u) {
                h[i] = (uint16_t) (0x2400u | (xorshift32(&s) & 0x03FFu));
            }
        }
        if (wtype == HTP_TYPE_Q4_0) {
            for (size_t i = 0; i < 32u && i * 2u < tsz; ++i) {
                h[i] = (uint16_t) (0x2800u | (xorshift32(&s) & 0x03FFu));
            }
        } else if (wtype == HTP_TYPE_Q4_K) {
            for (size_t i = 0; i < 64u && i * 2u < tsz; ++i) {
                h[i] = (uint16_t) (0x2400u | (xorshift32(&s) & 0x03FFu));
            }
        }
    }
}

static int count_bad_f32(const float * buf, size_t n) {
    int bad = 0;
    for (size_t i = 0; i < n; ++i) {
        if (isnan(buf[i]) || isinf(buf[i])) bad++;
    }
    return bad;
}

static uint8_t g_vtcm[8u * 1024u * 1024u] __attribute__((aligned(4096)));
static uint8_t g_ddr_spad[64u * 1024u]    __attribute__((aligned(128)));
static uint8_t g_q2k_cache[32u * 1024u]   __attribute__((aligned(128)));

static void init_sim_ctx(struct htp_context * ctx, dma_queue * main_dma, uint32_t n_hvx) {
    memset(ctx, 0, sizeof(*ctx));
    main_dma->head = 0; main_dma->tail = 0;
    main_dma->mid_drains = 0; main_dma->push_cnt = 0;
    ctx->vtcm_base          = g_vtcm;
    ctx->vtcm_size          = sizeof(g_vtcm);
    ctx->n_hvx              = (int) n_hvx;
    ctx->n_hvx_div          = init_fastdiv_values(n_hvx);
    ctx->dma[0]             = main_dma;
    ctx->ddr_spad_base      = g_ddr_spad;
    ctx->ddr_spad_size      = sizeof(g_ddr_spad);
    ctx->q2k_act_cache      = g_q2k_cache;
    ctx->q2k_act_cache_size = sizeof(g_q2k_cache);
}

// ============================================================================
// Test 1: hvx_mv_id_nx_tiled (M=1 MUL_MAT_ID_NX: Q3_K, Q4_0, Q2_K 1D, Q4_K)
// ============================================================================
static void test_mv_id_nx_tiled(void) {
    printf("\n=== [1] op_matmul_id_nx -> hvx_mv_id_nx_tiled (M=1 Continuous Streaming & Balance) ===\n");
    struct {
        const char        * name;
        enum htp_data_type  wtype;
        uint32_t            K;
        uint32_t            N;
        uint32_t            n_hvx;
        uint32_t            n_prefetch;
        bool                with_skip;
    } cases[] = {
        { "Q3_K  512+512 nhvx=6",     HTP_TYPE_Q3_K, 512u, 512u, 6u, 8u, false },
        { "Q3_K  512+512 nhvx=8",     HTP_TYPE_Q3_K, 512u, 512u, 8u, 8u, false },
        { "Q3_K  512+512 nhvx=6 skip",HTP_TYPE_Q3_K, 512u, 512u, 6u, 8u, true  },
        { "Q4_0  512+512 nhvx=6",     HTP_TYPE_Q4_0, 512u, 512u, 6u, 8u, false },
        { "Q2_K  512+512 nhvx=6 1D",  HTP_TYPE_Q2_K, 512u, 512u, 6u, 8u, false },
        { "Q4_K  512+512 nhvx=8",     HTP_TYPE_Q4_K, 512u, 512u, 8u, 8u, false },
    };

    const uint32_t n_exp  = 8u;
    const uint32_t n_aids = 8u;
    static dma_queue main_dma;
    static struct htp_context ctx;

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const enum htp_data_type wt = cases[ci].wtype;
        const uint32_t K = cases[ci].K;
        const uint32_t N = cases[ci].N;
        const size_t tsz = htp_tensor_get_tile_size(wt);
        const size_t tk  = htp_tensor_get_tile_k(wt);
        const size_t exp_tiles = ((size_t) N / 32u) * ((size_t) K / tk);
        const size_t exp_bytes = exp_tiles * tsz;
        const size_t wstride   = exp_bytes / (size_t) N;

        uint8_t * w0  = (uint8_t *) aligned_alloc(128, (size_t) n_exp * exp_bytes);
        uint8_t * w1  = (uint8_t *) aligned_alloc(128, (size_t) n_exp * exp_bytes);
        float   * act = (float *)   aligned_alloc(128, hex_round_up((size_t) K * sizeof(float), 128));
        int32_t * ids = (int32_t *) aligned_alloc(128, 128);
        float   * r0  = (float *)   aligned_alloc(128, (size_t) n_aids * N * sizeof(float));
        float   * r1  = (float *)   aligned_alloc(128, (size_t) n_aids * N * sizeof(float));
        float   * o0  = (float *)   aligned_alloc(128, (size_t) n_aids * N * sizeof(float));
        float   * o1  = (float *)   aligned_alloc(128, (size_t) n_aids * N * sizeof(float));
        CHECK(w0 && w1 && act && ids && r0 && r1 && o0 && o1, "alloc test 1.%u", (unsigned) ci);

        fill_tiled_weights(w0, wt, (size_t) n_exp * exp_tiles, 0x10101u + (uint32_t) ci * 31u);
        fill_tiled_weights(w1, wt, (size_t) n_exp * exp_tiles, 0x20202u + (uint32_t) ci * 37u);
        for (uint32_t k = 0; k < K; ++k) {
            act[k] = ((int32_t) ((k * 17u + (uint32_t) ci * 5u) % 41u) - 20) * 0.03125f;
        }
        const int32_t base_ids[8] = { 1, 3, 5, 7, 2, 4, 6, 0 };
        for (uint32_t j = 0; j < n_aids; ++j) {
            ids[j] = (cases[ci].with_skip && (j == 2u || j == 5u)) ? -1 : base_ids[j];
        }

        struct htp_tensor tw0 = { .data = (dma_addr_t) (uintptr_t) w0, .type = wt, .flags = HTP_TENSOR_TILED,
                                  .ne = { K, N, n_exp, 1u }, .nb = { 1u, (uint32_t) wstride, (uint32_t) exp_bytes, (uint32_t) (n_exp * exp_bytes) } };
        struct htp_tensor tw1 = tw0; tw1.data = (dma_addr_t) (uintptr_t) w1;
        struct htp_tensor ta  = { .data = (dma_addr_t) (uintptr_t) act, .type = HTP_TYPE_F32,
                                  .ne = { K, 1u, 1u, 1u }, .nb = { 4u, K * 4u, K * 4u, K * 4u } };
        struct htp_tensor ti  = { .data = (dma_addr_t) (uintptr_t) ids, .type = HTP_TYPE_I32,
                                  .ne = { n_aids, 1u, 1u, 1u }, .nb = { 4u, n_aids * 4u, n_aids * 4u, n_aids * 4u } };
        struct htp_tensor td0 = { .data = (dma_addr_t) (uintptr_t) r0, .type = HTP_TYPE_F32,
                                  .ne = { N, n_aids, 1u, 1u }, .nb = { 4u, N * 4u, n_aids * N * 4u, 0u } };
        struct htp_tensor td1 = td0; td1.data = (dma_addr_t) (uintptr_t) r1;

        struct htp_mm_kernel_params kp;
        memset(&kp, 0, sizeof(kp));
        kp.kernel_type       = HTP_MM_KERNEL_HVX_QUANT_BLOCK;
        kp.n_hmx             = 0;
        kp.n_hvx             = 1;
        kp.n_weights         = 2;
        kp.n_prefetch        = cases[ci].n_prefetch;
        kp.tile_size         = (int32_t) tsz;
        kp.aligned_tile_size = (int32_t) htp_tensor_get_tile_padded_size(wt);
        kp.act_row_size      = (uint32_t) htp_mm_tiled_act_row_size(wt, K);
        kp.div_ne1           = init_fastdiv_values(1u);

        // Reference: single-threaded (n_hvx = 1)
        init_sim_ctx(&ctx, &main_dma, 1u);
        struct htp_ops_context octx;
        memset(&octx, 0, sizeof(octx));
        octx.ctx     = &ctx;
        octx.op      = HTP_OP_MUL_MAT_ID_NX;
        octx.n_hvx   = 1u;
        octx.src[0]  = &tw0; octx.src[1] = &tw1; octx.src[2] = &ta; octx.src[3] = &ti;
        octx.dsts[0] = &td0; octx.dsts[1] = &td1;
        memcpy(octx.kernel_params, &kp, sizeof(kp));
        memset(r0, 0xA5, (size_t) n_aids * N * sizeof(float));
        memset(r1, 0xA5, (size_t) n_aids * N * sizeof(float));
        const int rc_ref = op_matmul_id_nx(&octx);

        // Candidate: multi-threaded (n_hvx = 6 or 8)
        kp.n_hvx   = (int32_t) cases[ci].n_hvx;
        octx.n_hvx = cases[ci].n_hvx;
        td0.data   = (dma_addr_t) (uintptr_t) o0;
        td1.data   = (dma_addr_t) (uintptr_t) o1;
        init_sim_ctx(&ctx, &main_dma, cases[ci].n_hvx);
        memcpy(octx.kernel_params, &kp, sizeof(kp));
        memset(o0, 0xA5, (size_t) n_aids * N * sizeof(float));
        memset(o1, 0xA5, (size_t) n_aids * N * sizeof(float));
        const int rc_opt = op_matmul_id_nx(&octx);

        const int d0   = memcmp(r0, o0, (size_t) n_aids * N * sizeof(float)) != 0;
        const int d1   = memcmp(r1, o1, (size_t) n_aids * N * sizeof(float)) != 0;
        const int bad  = count_bad_f32(o0, (size_t) n_aids * N) + count_bad_f32(o1, (size_t) n_aids * N);
        printf("  [1.%u] %-24s: rc=(%d,%d) diff=(%d,%d) bad=%d pushes=[%u..%u] mid_drains=%u\n",
               (unsigned) ci, cases[ci].name, rc_ref, rc_opt, d0, d1, bad,
               (unsigned) g_th_min_pushes, (unsigned) g_th_max_pushes, (unsigned) g_mid_drains);
        CHECK(rc_ref == HTP_STATUS_OK && rc_opt == HTP_STATUS_OK && d0 == 0 && d1 == 0 && bad == 0,
              "mv_id_nx case %u parity failed", (unsigned) ci);
        CHECK(g_mid_drains == 0u, "mv_id_nx case %u had %u mid-stream DMA drains!", (unsigned) ci, (unsigned) g_mid_drains);
        CHECK(g_th_max_pushes - g_th_min_pushes <= 1u,
              "mv_id_nx case %u imbalanced pushes [%u..%u]", (unsigned) ci, (unsigned) g_th_min_pushes, (unsigned) g_th_max_pushes);
        if (!cases[ci].with_skip && cases[ci].n_hvx == 6u) {
            CHECK(g_th_max_pushes == 43u && g_th_min_pushes == 42u,
                  "expected 42..43 tiles/thread on 6-HVX (got %u..%u)", (unsigned) g_th_min_pushes, (unsigned) g_th_max_pushes);
        }

        free(w0); free(w1); free(act); free(ids); free(r0); free(r1); free(o0); free(o1);
    }
}

// ============================================================================
// Test 2: hvx_mv_id_tiled (M=1 single-weight MUL_MAT_ID with batch_cap coalescing)
// ============================================================================
static void test_mv_id_tiled(void) {
    printf("\n=== [2] op_matmul_id -> hvx_mv_id_tiled (M=1 Coalesced Continuous Streaming) ===\n");
    struct {
        const char        * name;
        enum htp_data_type  wtype;
        uint32_t            K;
        uint32_t            N;
        uint32_t            n_hvx;
        uint32_t            n_prefetch;
        bool                with_skip;
    } cases[] = {
        { "Q4_K K=512 N=1024 nhvx=6",      HTP_TYPE_Q4_K, 512u, 1024u, 6u, 8u, false },
        { "Q4_K K=512 N=1024 nhvx=8 skip", HTP_TYPE_Q4_K, 512u, 1024u, 8u, 8u, true  },
        { "Q3_K K=512 N=1024 nhvx=6",      HTP_TYPE_Q3_K, 512u, 1024u, 6u, 8u, false },
    };

    const uint32_t n_exp  = 8u;
    const uint32_t n_aids = 8u;
    static dma_queue main_dma;
    static struct htp_context ctx;

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const enum htp_data_type wt = cases[ci].wtype;
        const uint32_t K = cases[ci].K;
        const uint32_t N = cases[ci].N;
        const size_t tsz = htp_tensor_get_tile_size(wt);
        const size_t tk  = htp_tensor_get_tile_k(wt);
        const size_t exp_tiles = ((size_t) N / 32u) * ((size_t) K / tk);
        const size_t exp_bytes = exp_tiles * tsz;
        const size_t wstride   = exp_bytes / (size_t) N;

        uint8_t * w0  = (uint8_t *) aligned_alloc(128, (size_t) n_exp * exp_bytes);
        float   * act = (float *)   aligned_alloc(128, hex_round_up((size_t) K * sizeof(float), 128));
        int32_t * ids = (int32_t *) aligned_alloc(128, 128);
        float   * r0  = (float *)   aligned_alloc(128, (size_t) n_aids * N * sizeof(float));
        float   * o0  = (float *)   aligned_alloc(128, (size_t) n_aids * N * sizeof(float));
        CHECK(w0 && act && ids && r0 && o0, "alloc test 2.%u", (unsigned) ci);

        fill_tiled_weights(w0, wt, (size_t) n_exp * exp_tiles, 0x30303u + (uint32_t) ci * 41u);
        for (uint32_t k = 0; k < K; ++k) {
            act[k] = ((int32_t) ((k * 13u + (uint32_t) ci * 7u) % 39u) - 19) * 0.03125f;
        }
        const int32_t base_ids[8] = { 0, 2, 4, 6, 7, 1, 3, 5 };
        for (uint32_t j = 0; j < n_aids; ++j) {
            ids[j] = (cases[ci].with_skip && (j == 1u || j == 6u)) ? -1 : base_ids[j];
        }

        struct htp_tensor tw0 = { .data = (dma_addr_t) (uintptr_t) w0, .type = wt, .flags = HTP_TENSOR_TILED,
                                  .ne = { K, N, n_exp, 1u }, .nb = { 1u, (uint32_t) wstride, (uint32_t) exp_bytes, (uint32_t) (n_exp * exp_bytes) } };
        struct htp_tensor ta  = { .data = (dma_addr_t) (uintptr_t) act, .type = HTP_TYPE_F32,
                                  .ne = { K, 1u, 1u, 1u }, .nb = { 4u, K * 4u, K * 4u, K * 4u } };
        struct htp_tensor ti  = { .data = (dma_addr_t) (uintptr_t) ids, .type = HTP_TYPE_I32,
                                  .ne = { n_aids, 1u, 1u, 1u }, .nb = { 4u, n_aids * 4u, n_aids * 4u, n_aids * 4u } };
        struct htp_tensor td0 = { .data = (dma_addr_t) (uintptr_t) r0, .type = HTP_TYPE_F32,
                                  .ne = { N, n_aids, 1u, 1u }, .nb = { 4u, N * 4u, n_aids * N * 4u, 0u } };

        struct htp_mm_kernel_params kp;
        memset(&kp, 0, sizeof(kp));
        kp.kernel_type       = HTP_MM_KERNEL_HVX_QUANT_BLOCK;
        kp.n_hmx             = 0;
        kp.n_hvx             = 1;
        kp.n_prefetch        = cases[ci].n_prefetch;
        kp.tile_size         = (int32_t) tsz;
        kp.aligned_tile_size = (int32_t) htp_tensor_get_tile_padded_size(wt);
        kp.act_row_size      = (uint32_t) htp_mm_tiled_act_row_size(wt, K);
        kp.div_ne1           = init_fastdiv_values(1u);

        init_sim_ctx(&ctx, &main_dma, 1u);
        struct htp_ops_context octx;
        memset(&octx, 0, sizeof(octx));
        octx.ctx     = &ctx;
        octx.op      = HTP_OP_MUL_MAT_ID;
        octx.n_hvx   = 1u;
        octx.src[0]  = &tw0; octx.src[1] = &ta; octx.src[2] = &ti;
        octx.dsts[0] = &td0;
        memcpy(octx.kernel_params, &kp, sizeof(kp));
        memset(r0, 0xA5, (size_t) n_aids * N * sizeof(float));
        const int rc_ref = op_matmul_id(&octx);

        kp.n_hvx   = (int32_t) cases[ci].n_hvx;
        octx.n_hvx = cases[ci].n_hvx;
        td0.data   = (dma_addr_t) (uintptr_t) o0;
        init_sim_ctx(&ctx, &main_dma, cases[ci].n_hvx);
        memcpy(octx.kernel_params, &kp, sizeof(kp));
        memset(o0, 0xA5, (size_t) n_aids * N * sizeof(float));
        const int rc_opt = op_matmul_id(&octx);

        const int d0  = memcmp(r0, o0, (size_t) n_aids * N * sizeof(float)) != 0;
        const int bad = count_bad_f32(o0, (size_t) n_aids * N);
        printf("  [2.%u] %-28s: rc=(%d,%d) diff=%d bad=%d pushes=[%u..%u] mid_drains=%u\n",
               (unsigned) ci, cases[ci].name, rc_ref, rc_opt, d0, bad,
               (unsigned) g_th_min_pushes, (unsigned) g_th_max_pushes, (unsigned) g_mid_drains);
        CHECK(rc_ref == HTP_STATUS_OK && rc_opt == HTP_STATUS_OK && d0 == 0 && bad == 0,
              "mv_id_tiled case %u parity failed", (unsigned) ci);
        CHECK(g_mid_drains == 0u, "mv_id_tiled case %u had %u mid-stream DMA drains!", (unsigned) ci, (unsigned) g_mid_drains);

        free(w0); free(act); free(ids); free(r0); free(o0);
    }
}

// ============================================================================
// Test 3: hvx_mm_nx_2d_tiled (M=1 & M=6 dense MUL_MAT_NX: 2-weight & 3-weight)
// ============================================================================
static void test_mm_nx_2d_tiled(void) {
    printf("\n=== [3] op_matmul_nx -> hvx_mm_nx_2d_tiled (M=1 & M=6 Unified Cross-Weight Sharding) ===\n");
    struct {
        const char        * name;
        enum htp_data_type  wtype;
        uint32_t            K;
        uint32_t            M;
        uint32_t            n_w;
        uint32_t            N[3];
        uint32_t            n_hvx;
        uint32_t            expect_max_pushes;
    } cases[] = {
        { "hc_down+inj  256+4   Q3_K M=1 nhvx=6", HTP_TYPE_Q3_K, 512u, 1u, 2u, {256u,   4u,   0u}, 6u, 2u },
        { "hc_down+inj  256+4   Q3_K M=6 nhvx=6", HTP_TYPE_Q3_K, 512u, 6u, 2u, {256u,   4u,   0u}, 6u, 2u },
        { "hc_down+inj  256+4   Q3_K M=1 nhvx=8", HTP_TYPE_Q3_K, 512u, 1u, 2u, {256u,   4u,   0u}, 8u, 2u },
        { "ssm_ba+gate  32+32+512 Q3_K M=1 nhvx=6",HTP_TYPE_Q3_K,512u, 1u, 3u, { 32u,  32u, 512u}, 6u, 3u },
        { "ssm_ba+gate  32+32+512 Q3_K M=6 nhvx=8",HTP_TYPE_Q3_K,512u, 6u, 3u, { 32u,  32u, 512u}, 8u, 3u },
        { "shexp_gu     512+512 Q2_K M=1 nhvx=6", HTP_TYPE_Q2_K, 512u, 1u, 2u, {512u, 512u,   0u}, 6u, 6u },
        { "shexp_gu     512+512 Q2_K M=6 nhvx=8", HTP_TYPE_Q2_K, 512u, 6u, 2u, {512u, 512u,   0u}, 8u, 4u },
    };

    static dma_queue main_dma;
    static struct htp_context ctx;

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const enum htp_data_type wt = cases[ci].wtype;
        const uint32_t K   = cases[ci].K;
        const uint32_t M   = cases[ci].M;
        const uint32_t n_w = cases[ci].n_w;
        const size_t   tsz = htp_tensor_get_tile_size(wt);
        const size_t   tk  = htp_tensor_get_tile_k(wt);
        const size_t   kt  = K / tk;

        uint8_t * w[3]   = {0};
        float   * ref[3] = {0};
        float   * opt[3] = {0};
        struct htp_tensor tw[3], td[3];
        memset(tw, 0, sizeof(tw));
        memset(td, 0, sizeof(td));

        for (uint32_t p = 0; p < n_w; ++p) {
            const uint32_t Np     = cases[ci].N[p];
            const size_t   ntiles = ((size_t) (Np + 31u) / 32u) * kt;
            const size_t   wbytes = ntiles * tsz;
            const size_t   wstr   = (kt * tsz) / 32u;
            w[p]   = (uint8_t *) aligned_alloc(128, hex_round_up(wbytes, 128));
            ref[p] = (float *)   aligned_alloc(128, hex_round_up((size_t) M * Np * sizeof(float), 128));
            opt[p] = (float *)   aligned_alloc(128, hex_round_up((size_t) M * Np * sizeof(float), 128));
            CHECK(w[p] && ref[p] && opt[p], "alloc test 3.%u.%u", (unsigned) ci, (unsigned) p);
            fill_tiled_weights(w[p], wt, ntiles, 0x40404u + (uint32_t) ci * 53u + p * 19u);
            tw[p] = (struct htp_tensor) { .data = (dma_addr_t) (uintptr_t) w[p], .type = wt, .flags = HTP_TENSOR_TILED,
                                          .ne = { K, Np, 1u, 1u }, .nb = { 1u, (uint32_t) wstr, 0u, 0u } };
            td[p] = (struct htp_tensor) { .data = (dma_addr_t) (uintptr_t) ref[p], .type = HTP_TYPE_F32,
                                          .ne = { Np, M, 1u, 1u }, .nb = { 4u, Np * 4u, 0u, 0u } };
        }
        float * act = (float *) aligned_alloc(128, hex_round_up((size_t) M * K * sizeof(float), 128));
        CHECK(act != NULL, "alloc act test 3.%u", (unsigned) ci);
        for (uint32_t i = 0; i < M * K; ++i) {
            act[i] = ((int32_t) ((i * 23u + (uint32_t) ci * 11u) % 43u) - 21) * 0.03125f;
        }
        struct htp_tensor ta = { .data = (dma_addr_t) (uintptr_t) act, .type = HTP_TYPE_F32,
                                 .ne = { K, M, 1u, 1u }, .nb = { 4u, K * 4u, 0u, 0u } };

        struct htp_mm_kernel_params kp;
        memset(&kp, 0, sizeof(kp));
        kp.kernel_type       = (M < 6u) ? HTP_MM_KERNEL_HVX_QUANT_BLOCK : HTP_MM_KERNEL_HVX_QUANT_ROW;
        kp.n_hmx             = 0;
        kp.n_hvx             = 1;
        kp.n_weights         = n_w;
        kp.n_prefetch        = 8;
        kp.tile_size         = (int32_t) tsz;
        kp.aligned_tile_size = (int32_t) htp_tensor_get_tile_padded_size(wt);
        kp.act_row_size      = (uint32_t) htp_mm_tiled_act_row_size(wt, K);

        // Reference: n_hvx = 1
        init_sim_ctx(&ctx, &main_dma, 1u);
        struct htp_ops_context octx;
        memset(&octx, 0, sizeof(octx));
        octx.ctx   = &ctx;
        octx.op    = HTP_OP_MUL_MAT_NX;
        octx.n_hvx = 1u;
        for (uint32_t p = 0; p < n_w; ++p) {
            octx.src[p]  = &tw[p];
            octx.dsts[p] = &td[p];
            memset(ref[p], 0xA5, (size_t) M * cases[ci].N[p] * sizeof(float));
        }
        octx.src[n_w] = &ta;
        memcpy(octx.kernel_params, &kp, sizeof(kp));
        const int rc_ref = op_matmul_nx(&octx);

        // Candidate: n_hvx = 6 or 8
        kp.n_hvx   = (int32_t) cases[ci].n_hvx;
        octx.n_hvx = cases[ci].n_hvx;
        for (uint32_t p = 0; p < n_w; ++p) {
            td[p].data = (dma_addr_t) (uintptr_t) opt[p];
            memset(opt[p], 0xA5, (size_t) M * cases[ci].N[p] * sizeof(float));
        }
        init_sim_ctx(&ctx, &main_dma, cases[ci].n_hvx);
        memcpy(octx.kernel_params, &kp, sizeof(kp));
        const int rc_opt = op_matmul_nx(&octx);

        int diffs = 0, bad = 0;
        for (uint32_t p = 0; p < n_w; ++p) {
            if (memcmp(ref[p], opt[p], (size_t) M * cases[ci].N[p] * sizeof(float)) != 0) diffs++;
            bad += count_bad_f32(opt[p], (size_t) M * cases[ci].N[p]);
        }
        printf("  [3.%u] %-38s: rc=(%d,%d) diffs=%d bad=%d pushes=[%u..%u] mid_drains=%u\n",
               (unsigned) ci, cases[ci].name, rc_ref, rc_opt, diffs, bad,
               (unsigned) g_th_min_pushes, (unsigned) g_th_max_pushes, (unsigned) g_mid_drains);
        CHECK(rc_ref == HTP_STATUS_OK && rc_opt == HTP_STATUS_OK && diffs == 0 && bad == 0,
              "mm_nx_2d_tiled case %u parity failed", (unsigned) ci);
        CHECK(g_mid_drains == 0u, "mm_nx_2d_tiled case %u had %u mid-stream DMA drains!", (unsigned) ci, (unsigned) g_mid_drains);
        CHECK(g_th_max_pushes == cases[ci].expect_max_pushes && g_th_min_pushes >= 1u,
              "mm_nx_2d_tiled case %u unexpected pushes [%u..%u] (exp max=%u)",
              (unsigned) ci, (unsigned) g_th_min_pushes, (unsigned) g_th_max_pushes, (unsigned) cases[ci].expect_max_pushes);

        for (uint32_t p = 0; p < n_w; ++p) { free(w[p]); free(ref[p]); free(opt[p]); }
        free(act);
    }
}

static void test_routed_occupancy(void) {
    enum { K = 64, N = 64, EXPERTS = 256, TOP = 8, TOKENS = 160 };
    static dma_queue main_dma;
    static struct htp_context ctx;
    static float act[TOKENS][K] __attribute__((aligned(128)));
    static int32_t ids[TOKENS][TOP] __attribute__((aligned(128)));
    static float ref[2][TOKENS][TOP][N] __attribute__((aligned(128)));
    static float out[2][TOKENS][TOP][N] __attribute__((aligned(128)));

    const uint32_t boundary[] = { 0, 6, 8 }; // 14 rows / 2 tiles
    const uint32_t padded[] = { 33, 1, 1, 1 }; // 36 rows / 5 tiles
    for (uint32_t t = 0; t < TOKENS; ++t) {
        for (uint32_t k = 0; k < K; ++k) {
            act[t][k] = ((int32_t) ((t * 11 + k * 17) % 41) - 20) * 0.03125f;
        }
        for (uint32_t j = 0; j < TOP; ++j) {
            ids[t][j] = (t * TOP + j) % EXPERTS;
        }
    }
    ids[1][2] = -1;

    const enum htp_data_type types[] = { HTP_TYPE_IQ3_NL, HTP_TYPE_IQ4_NL };
    for (size_t i = 0; i < sizeof(types) / sizeof(types[0]); ++i) {
        const enum htp_data_type type = types[i];
        const uint32_t min_rows = htp_mm_moe_hmx_min_live_rows(type);
        CHECK(htp_mm_moe_prefer_hvx(boundary, 3, min_rows) == (type == HTP_TYPE_IQ3_NL), "quant crossover");
        CHECK(htp_mm_moe_prefer_hvx(padded, 4, min_rows) == (type == HTP_TYPE_IQ3_NL), "multi-tile rounding");

        const uint32_t tile_size = htp_tensor_get_tile_size(type);
        const uint32_t exp_tiles = N / 32 * (K / htp_tensor_get_tile_k(type));
        const uint32_t exp_size = exp_tiles * tile_size;
        uint8_t * weights = aligned_alloc(128, 2 * EXPERTS * exp_size);
        CHECK(weights != NULL, "occupancy test weight allocation");
        if (!weights) return;
        fill_tiled_weights(weights, type, 2 * EXPERTS * exp_tiles, 0x42);

        struct htp_tensor w = { .data = (uintptr_t) weights, .type = type, .flags = HTP_TENSOR_TILED,
                                .ne = { K, N, EXPERTS, 1 }, .nb = { 1, exp_size / N, exp_size, EXPERTS * exp_size } };
        struct htp_tensor w1 = w;
        w1.data += EXPERTS * exp_size;
        struct htp_tensor a = { .data = (uintptr_t) act, .type = HTP_TYPE_F32,
                                .ne = { K, 1, TOKENS, 1 }, .nb = { 4, sizeof(act[0]), sizeof(act[0]), sizeof(act) } };
        struct htp_tensor routes = { .data = (uintptr_t) ids, .type = HTP_TYPE_I32,
                                     .ne = { TOP, TOKENS, 1, 1 }, .nb = { 4, sizeof(ids[0]), sizeof(ids), sizeof(ids) } };
        struct htp_tensor dst[2];
        dst[0] = (struct htp_tensor) { .type = HTP_TYPE_F32, .ne = { N, TOP, TOKENS, 1 },
                                      .nb = { 4, sizeof(out[0][0][0]), sizeof(out[0][0]), sizeof(out[0]) } };
        dst[1] = dst[0];
        struct htp_ops_context octx = { .ctx = &ctx, .n_hvx = 6, .dsts = { &dst[0], &dst[1] } };
        for (uint32_t nx = 0; nx <= 1; ++nx) {
            struct htp_mm_kernel_params kp = {
                .kernel_type = HTP_MM_KERNEL_HVX_QUANT_ROW, .n_hvx = 6, .n_act_hvx = 6,
                .n_prefetch = 8, .n_weights = nx + 1, .tile_size = tile_size,
                .aligned_tile_size = htp_tensor_get_tile_padded_size(type),
                .div_ne1 = init_fastdiv_values(1),
            };
            octx.op = nx ? HTP_OP_MUL_MAT_ID_NX : HTP_OP_MUL_MAT_ID;
            octx.src[0] = &w;
            octx.src[1] = nx ? &w1 : &a;
            octx.src[2] = nx ? &a : &routes;
            octx.src[3] = nx ? &routes : NULL;
            init_sim_ctx(&ctx, &main_dma, kp.n_hvx);
            dst[0].data = (uintptr_t) ref[0];
            dst[1].data = (uintptr_t) ref[1];
            memcpy(octx.kernel_params, &kp, sizeof(kp));
            int rc_ref = nx ? op_matmul_id_nx(&octx) : op_matmul_id(&octx);

            kp.kernel_type = HTP_MM_KERNEL_HMX_2D;
            kp.n_hmx = 1;
            dst[0].data = (uintptr_t) out[0];
            dst[1].data = (uintptr_t) out[1];
            memset(out, 0xA5, sizeof(out));
            memcpy(octx.kernel_params, &kp, sizeof(kp));
            int rc = nx ? op_matmul_id_nx(&octx) : op_matmul_id(&octx);
            size_t bytes = (nx + 1) * sizeof(out[0]);
            const bool matches = memcmp(ref, out, bytes) == 0;
            CHECK(rc_ref == HTP_STATUS_OK && rc == HTP_STATUS_OK && matches &&
                  count_bad_f32(&out[0][0][0][0], bytes / sizeof(float)) == 0 && out[0][1][2][0] == 0.0f,
                  "occupancy dispatch differs from forced HVX (type=%d nx=%u rc=%d/%d match=%d)",
                  type, (unsigned) nx, rc_ref, rc, matches);
        }
        struct htp_mm_context mmctx = { .act = &a, .n_as = 3 };
        const uint32_t sparse[] = { 2, 0, 3 };
        ctx.vtcm_size = 128;
        CHECK(htp_mmid_use_hmx(&octx, &mmctx, sparse, TOKENS), "HVX must fit the runtime VTCM budget");
        free(weights);
    }
    printf("  [4] IQ3_NL/IQ4_NL routed occupancy, VTCM guard and MUL_MAT_ID(_NX) HVX parity checked\n");
}

int main(void) {
    test_mv_id_nx_tiled();
    test_mv_id_tiled();
    test_mm_nx_2d_tiled();
    test_routed_occupancy();
    if (g_failures != 0) {
        printf("\nFAIL: test-decode-mmid-nx-sim (%d failures)\n", g_failures);
        return 1;
    }
    printf("\nPASS: test-decode-mmid-nx-sim\n");
    return 0;
}
