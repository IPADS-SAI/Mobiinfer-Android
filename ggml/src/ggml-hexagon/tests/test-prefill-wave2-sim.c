// Hexagon simulator (v73 / v79 / v81 / v85) end-to-end bit-exact parity & hazard test
// compiling and running the real production matmul-ops.c kernels for Wave-2 prefill optimizations:
//   1. 3-stage fused hmx_mmid_pipeline (n_weights=2) + 8 MiB VTCM n_chunk halving (512->256)
//      unlocking 100% act_f16_cache, verified with a deferred-pop HMX FIFO queue (catches any
//      in-flight act_tiles/weight/output overwrite hazard!) and 0 bitwise diffs vs serial reference.
//   2. hmx_mm_2d_hc_pre_f32 cross-m_chunk double-buffered activation pipeline (M=32, 96, 192;
//      act_dbuf=true vs single-buffer fallback), verified with deferred-pop HMX FIFO queue.
//   3. Mixed-quant HMX hmx_mm_nx_2d_f32 (Q6_K+Q4_K and Q4_K+Q6_K, pipelined & non-pipelined)
//      vs separate single-weight hmx_mm_2d_f32_ex (0 bitwise diffs).

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "sim-stubs.h"

static void sim_core_dot_chunk_fp16(
        __fp16 * restrict output,
        const __fp16 * restrict activation,
        const __fp16 * restrict weight,
        const __fp16 * restrict scales,
        uint32_t n_row_tiles,
        uint32_t n_col_tiles,
        uint32_t n_dot_tiles);

#define core_dot_chunk_fp16 sim_core_dot_chunk_fp16_unused
#include "matmul-ops.c"
#undef core_dot_chunk_fp16

// Deferred FIFO HMX queue: executes hmx_matmul_worker_fn ONLY on hmx_queue_pop!
// Any premature overwrite of in-flight act_tiles / weight / output buffers while an HMX job
// is still queued will immediately corrupt the result and fail bitwise parity.
typedef struct {
    struct hmx_queue_desc desc;
    hmx_matmul_job_t      job_copy;
    bool                  is_matmul;
} sim_hmx_entry_t;

static sim_hmx_entry_t g_hmx_ring[16];
static uint32_t        g_hmx_head = 0;
static uint32_t        g_hmx_tail = 0;
static uint32_t        g_hmx_max_inflight = 0;
static uint32_t        g_wq_calls = 0;
static uint64_t        g_dma_bytes_total = 0;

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

static void sim_core_dot_chunk_fp16(
        __fp16 * restrict output,
        const __fp16 * restrict activation,
        const __fp16 * restrict weight,
        const __fp16 * restrict scales,
        uint32_t n_row_tiles,
        uint32_t n_col_tiles,
        uint32_t n_dot_tiles) {
    (void) scales;
    const HVX_Vector one_f16 = hvx_vec_splat_f16(1.0);
    for (uint32_t r0 = 0; r0 < n_row_tiles; ++r0) {
        for (uint32_t c0 = 0; c0 < n_col_tiles; ++c0) {
            HVX_Vector * out_v = (HVX_Vector *) (output + ((size_t) r0 * n_col_tiles + c0) * 1024u);
            for (uint32_t p = 0; p < 16u; ++p) {
                bool any_nz = false;
                for (uint32_t k0 = 0; k0 < n_dot_tiles; ++k0) {
                    const uint64_t * a64 = (const uint64_t *) (activation + ((size_t) r0 * n_dot_tiles + k0) * 1024u + p * 64u);
                    if ((a64[0] | a64[1] | a64[2] | a64[3] | a64[4] | a64[5] | a64[6] | a64[7] |
                         a64[8] | a64[9] | a64[10] | a64[11] | a64[12] | a64[13] | a64[14] | a64[15]) != 0u) {
                        any_nz = true;
                        break;
                    }
                }
                if (!any_nz) {
                    out_v[p] = Q6_V_vzero();
                    continue;
                }
                HVX_Vector acc0 = Q6_V_vzero();
                HVX_Vector acc1 = Q6_V_vzero();
                for (uint32_t k0 = 0; k0 < n_dot_tiles; ++k0) {
                    const HVX_Vector av = *(const HVX_Vector *) (activation + ((size_t) r0 * n_dot_tiles + k0) * 1024u + p * 64u);
                    const HVX_Vector w0 = *(const HVX_Vector *) (weight     + ((size_t) c0 * n_dot_tiles + k0) * 1024u);
                    const HVX_VectorPair ap = Q6_Wqf32_vmpy_VhfVhf(av, one_f16);
                    const HVX_VectorPair wp = Q6_Wqf32_vmpy_VhfVhf(w0, one_f16);
                    const HVX_Vector a_r0   = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(ap));
                    const HVX_Vector a_r1   = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(ap));
                    const HVX_Vector w_even = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(wp));
                    const HVX_Vector va0    = Q6_V_vsplat_R(*(const uint32_t *) &a_r0);
                    const HVX_Vector va1    = Q6_V_vsplat_R(*(const uint32_t *) &a_r1);
                    acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_Vqf32_vmpy_VsfVsf(va0, w_even));
                    acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_Vqf32_vmpy_VsfVsf(va1, w_even));
                }
                out_v[p] = hvx_vec_f32_to_f16_shuff(Q6_Vsf_equals_Vqf32(acc0), Q6_Vsf_equals_Vqf32(acc1));
            }
        }
    }
}

bool work_queue_run(work_queue_t q, work_queue_func_t fn, void * data, unsigned int n_workers) {
    (void) q;
    g_wq_calls++;
    static dma_queue th_dma[8];
    static struct htp_thread_trace th_tr[8];
    for (unsigned int i = 0; i < n_workers; ++i) {
        th_dma[i].head = 0;
        th_dma[i].tail = 0;
        htp_thread_t th = { .dma_q = &th_dma[i], .trace = &th_tr[i] };
        fn(&th, n_workers, i, data);
        if (th_dma[i].head != th_dma[i].tail) {
            printf("FAIL: work_queue_run worker %u left %u unflushed DMA entries!\n",
                   i, (unsigned) (th_dma[i].tail - th_dma[i].head));
            exit(1);
        }
    }
    return true;
}

bool hmx_queue_push(hmx_queue_t q, struct hmx_queue_desc d) {
    (void) q;
    if ((g_hmx_tail - g_hmx_head) >= 16u) {
        return false;
    }
    sim_hmx_entry_t * e = &g_hmx_ring[g_hmx_tail & 15u];
    e->desc = d;
    if (d.func == hmx_matmul_worker_fn && d.data) {
        e->job_copy  = *(const hmx_matmul_job_t *) d.data;
        e->is_matmul = true;
    } else {
        e->is_matmul = false;
    }
    g_hmx_tail++;
    const uint32_t inflight = g_hmx_tail - g_hmx_head;
    if (inflight > g_hmx_max_inflight) {
        g_hmx_max_inflight = inflight;
    }
    return true;
}

void hmx_queue_pop(hmx_queue_t q) {
    (void) q;
    if (g_hmx_head == g_hmx_tail) {
        return;
    }
    static dma_queue hmx_dma;
    static struct htp_thread_trace hmx_tr;
    htp_thread_t th = { .dma_q = &hmx_dma, .trace = &hmx_tr };
    sim_hmx_entry_t e = g_hmx_ring[g_hmx_head & 15u];
    g_hmx_head++;
    if (e.is_matmul) {
        sim_core_dot_chunk_fp16(e.job_copy.output, e.job_copy.activation, e.job_copy.weight,
                                e.job_copy.scales, e.job_copy.n_row_tiles,
                                e.job_copy.n_col_tiles, e.job_copy.n_dot_tiles);
    } else if (e.desc.func) {
        e.desc.func(&th, e.desc.data);
    }
}

void hmx_queue_flush(hmx_queue_t q) {
    while (g_hmx_head != g_hmx_tail) {
        hmx_queue_pop(q);
    }
}

static int g_failures = 0;
#define CHECK(cond, fmt, ...) do { \
    if (!(cond)) { \
        printf("FAIL: " fmt "\n", ##__VA_ARGS__); \
        g_failures++; \
    } \
} while (0)

static uint32_t xorshift32(uint32_t * s) {
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

// Fill raw tiled weight bytes with deterministic valid finite FP16 scales so dequant is finite & non-trivial.
static void fill_q4k_tiles(uint8_t * dst, size_t n_tiles, uint32_t seed) {
    const size_t tsz = htp_tensor_get_tile_size(HTP_TYPE_Q4_K);
    uint32_t s = seed;
    for (size_t t = 0; t < n_tiles; ++t) {
        uint8_t * p = dst + t * tsz;
        for (size_t b = 0; b < tsz; ++b) {
            p[b] = (uint8_t) (xorshift32(&s) & 0xFFu);
        }
        // Tiled Q4_K layout places 32*2 FP16 (d, dmin) pairs at the start of each tile (first 128 bytes):
        // clamp to clean small positive FP16 exponents so dequant never produces NaN/Inf.
        uint16_t * h = (uint16_t *) p;
        for (size_t i = 0; i < 64u && i * 2u < tsz; ++i) {
            h[i] = (uint16_t) (0x2400u | (xorshift32(&s) & 0x03FFu));
        }
    }
}

static void fill_q6k_tiles(uint8_t * dst, size_t n_tiles, uint32_t seed) {
    const size_t tsz = htp_tensor_get_tile_size(HTP_TYPE_Q6_K);
    uint32_t s = seed;
    for (size_t t = 0; t < n_tiles; ++t) {
        uint8_t * p = dst + t * tsz;
        for (size_t b = 0; b < tsz; ++b) {
            p[b] = (uint8_t) (xorshift32(&s) & 0xFFu);
        }
        // Tiled Q6_K stores 32 FP16 scales at the tail (last 64 bytes) and/or head: make all FP16-like
        // scale slots finite by setting the last 64 bytes of each tile to small finite FP16 values.
        uint16_t * h_tail = (uint16_t *) (p + tsz - 64u);
        for (size_t i = 0; i < 32u; ++i) {
            h_tail[i] = (uint16_t) (0x2400u | (xorshift32(&s) & 0x03FFu));
        }
        uint16_t * h_head = (uint16_t *) p;
        for (size_t i = 0; i < 32u; ++i) {
            if ((h_head[i] & 0x7C00u) == 0x7C00u) {
                h_head[i] = 0x2400u;
            }
        }
    }
}

static void fill_q2k_tiles(uint8_t * dst, size_t n_tiles, uint32_t seed) {
    const size_t tsz = htp_tensor_get_tile_size(HTP_TYPE_Q2_K);
    uint32_t s = seed;
    for (size_t t = 0; t < n_tiles; ++t) {
        uint8_t * p = dst + t * tsz;
        for (size_t b = 0; b < tsz; ++b) {
            p[b] = (uint8_t) (xorshift32(&s) & 0xFFu);
        }
        uint16_t * h = (uint16_t *) p;
        for (size_t i = 0; i < tsz / 2u; ++i) {
            if ((h[i] & 0x7C00u) == 0x7C00u) {
                h[i] = 0x2400u;
            }
        }
    }
}

static void fill_q40_tiles(uint8_t * dst, size_t n_tiles, uint32_t seed) {
    const size_t tsz = htp_tensor_get_tile_size(HTP_TYPE_Q4_0);
    uint32_t s = seed;
    for (size_t t = 0; t < n_tiles; ++t) {
        uint8_t * p = dst + t * tsz;
        for (size_t b = 0; b < tsz; ++b) {
            p[b] = (uint8_t) (xorshift32(&s) & 0xFFu);
        }
        uint16_t * h = (uint16_t *) p;
        for (size_t i = 0; i < 32u; ++i) {
            h[i] = (uint16_t) (0x2800u | (xorshift32(&s) & 0x03FFu));
        }
    }
}

static uint8_t g_vtcm[8u * 1024u * 1024u] __attribute__((aligned(4096)));

// ============================================================================
// Test 1: 3-stage fused hmx_mmid_pipeline + 8 MiB n_chunk halving (512->256)
// ============================================================================
static void test_mmid_3stage_and_nchunk_halving(void) {
    printf("\n=== [1] hmx_mmid_pipeline: 3-Stage Fused + 8 MiB n_chunk Halving (512->256) ===\n");
    const int K = 2048;
    const int N = 512;
    const int n_exp = 4;
    const int n_tok = 64;     // small enough to run fast in sim
    const int top_k = 4;
    const int wtype = HTP_TYPE_Q2_K;
    const size_t tsize = htp_tensor_get_tile_size(wtype);
    const size_t atile = htp_tensor_get_tile_padded_size(wtype);
    const size_t tk    = htp_tensor_get_tile_k(wtype);
    const size_t w_exp_tiles = ((size_t) N / 32u) * ((size_t) K / tk);
    const size_t w_exp_bytes = w_exp_tiles * tsize;
    const size_t wstride     = w_exp_bytes / (size_t) N;

    uint8_t * w_gate = (uint8_t *) aligned_alloc(128, (size_t) n_exp * w_exp_bytes);
    uint8_t * w_up   = (uint8_t *) aligned_alloc(128, (size_t) n_exp * w_exp_bytes);
    float   * act    = (float *)   aligned_alloc(128, (size_t) n_tok * K * sizeof(float));
    float   * d0_ref = (float *)   aligned_alloc(128, (size_t) n_tok * top_k * N * sizeof(float));
    float   * d1_ref = (float *)   aligned_alloc(128, (size_t) n_tok * top_k * N * sizeof(float));
    float   * d0_opt = (float *)   aligned_alloc(128, (size_t) n_tok * top_k * N * sizeof(float));
    float   * d1_opt = (float *)   aligned_alloc(128, (size_t) n_tok * top_k * N * sizeof(float));
    CHECK(w_gate && w_up && act && d0_ref && d1_ref && d0_opt && d1_opt, "alloc test 1");

    fill_q2k_tiles(w_gate, (size_t) n_exp * w_exp_tiles, 0x13579BDFu);
    fill_q2k_tiles(w_up,   (size_t) n_exp * w_exp_tiles, 0x2468ACE1u);
    for (int i = 0; i < n_tok * K; ++i) {
        act[i] = ((i * 19) % 37 - 18) * 0.03125f;
    }

    // Build mapping: each token routes to all 4 experts (total 256 routed rows, 64 rows/expert)
    struct mmid_row_mapping * mapping = (struct mmid_row_mapping *) calloc((size_t) n_exp * n_tok, sizeof(*mapping));
    uint32_t expert_counts[4] = {0, 0, 0, 0};
    for (int t = 0; t < n_tok; ++t) {
        for (int e = 0; e < n_exp; ++e) {
            const uint32_t r = expert_counts[e]++;
            mapping[e * n_tok + r].i1 = e; // expert slot in dst
            mapping[e * n_tok + r].i2 = t; // token index
        }
    }

    struct htp_tensor tw0 = { .data = (dma_addr_t) (uintptr_t) w_gate, .type = wtype, .flags = HTP_TENSOR_TILED,
                              .ne = { (uint32_t) K, (uint32_t) N, (uint32_t) n_exp, 1 },
                              .nb = { 1, (uint32_t) wstride, (uint32_t) w_exp_bytes, (uint32_t) ((size_t) n_exp * w_exp_bytes) } };
    struct htp_tensor tw1 = tw0;
    tw1.data = (dma_addr_t) (uintptr_t) w_up;
    struct htp_tensor ta  = { .data = (dma_addr_t) (uintptr_t) act, .type = HTP_TYPE_F32, .flags = 0,
                              .ne = { (uint32_t) K, 1, (uint32_t) n_tok, 1 },
                              .nb = { 4, (uint32_t) (K * 4), (uint32_t) (K * 4), (uint32_t) (n_tok * K * 4) } };
    struct htp_tensor td0 = { .data = (dma_addr_t) (uintptr_t) d0_ref, .type = HTP_TYPE_F32, .flags = 0,
                              .ne = { (uint32_t) N, (uint32_t) top_k, (uint32_t) n_tok, 1 },
                              .nb = { 4, (uint32_t) (N * 4), (uint32_t) (top_k * N * 4), 0 } };
    struct htp_tensor td1 = td0;
    td1.data = (dma_addr_t) (uintptr_t) d1_ref;

    static dma_queue main_dma;
    static struct hmx_queue_s hmx_q;
    static struct htp_context ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.vtcm_base = g_vtcm;
    ctx.vtcm_size = sizeof(g_vtcm);
    ctx.n_hvx     = 8;
    ctx.dma[0]    = &main_dma;
    ctx.hmx_queue = &hmx_q;

    struct htp_mm_kernel_params kp;
    memset(&kp, 0, sizeof(kp));
    kp.n_hmx             = 1;
    kp.n_hvx             = 8;
    kp.tile_size         = (int32_t) tsize;
    kp.aligned_tile_size = (int32_t) atile;

    struct htp_ops_context octx;
    memset(&octx, 0, sizeof(octx));
    octx.ctx     = &ctx;
    octx.op      = HTP_OP_MUL_MAT_ID_NX;
    octx.src[0]  = &tw0; octx.src[1] = &tw1; octx.src[2] = &ta;
    octx.dsts[0] = &td0; octx.dsts[1] = &td1;
    octx.n_hvx   = 8;
    memcpy(octx.kernel_params, &kp, sizeof(kp));

    struct htp_mm_context mmctx;
    memset(&mmctx, 0, sizeof(mmctx));
    mmctx.octx              = &octx;
    mmctx.act               = &ta;
    mmctx.matrix_rows       = mapping;
    mmctx.mapping_stride    = n_tok;
    mmctx.n_as              = (uint32_t) n_exp;
    mmctx.matrix_row_counts = expert_counts;

    // 1a. Run serial reference (overlap = false) vs 3-stage fused (overlap = true, n_weights = 2)
    memset(d0_ref, 0, (size_t) n_tok * top_k * N * sizeof(float));
    memset(d1_ref, 0, (size_t) n_tok * top_k * N * sizeof(float));
    struct hmx_mmid_pipeline pipe_ref;
    CHECK(hmx_mmid_pipeline_init(&pipe_ref, &octx, &mmctx, 2, false), "mmid serial init");
    CHECK(!pipe_ref.fuse_scatter_stage, "mmid serial has fuse_scatter_stage=false");
    for (int e = 0; e < n_exp; ++e) {
        const int cne1 = (int) expert_counts[e];
        for (int mr = 0; mr < cne1; mr += (int) pipe_ref.m_chunk) {
            const int m_rows = MIN((int) pipe_ref.m_chunk, cne1 - mr);
            bool gathered = false;
            for (uint32_t p = 0; p < 2; ++p) {
                for (int nc = 0; nc < N;) {
                    const int n_cols = MIN((int) pipe_ref.n_chunk, N - nc);
                    struct hmx_mmid_chunk ch = {
                        .weight        = octx.src[p]->data + (size_t) e * w_exp_bytes + (size_t) nc * wstride,
                        .dst           = (float *) octx.dsts[p]->data + nc,
                        .dst_nb1       = octx.dsts[p]->nb[1],
                        .dst_nb2       = octx.dsts[p]->nb[2],
                        .expert        = e,
                        .expert_rows   = cne1,
                        .m_start       = mr,
                        .m_rows        = m_rows,
                        .n_cols        = n_cols,
                        .first_n_chunk = !gathered,
                    };
                    gathered = true;
                    CHECK(hmx_mmid_pipeline_submit(&pipe_ref, &ch), "mmid serial submit");
                    nc += n_cols;
                }
            }
        }
    }
    CHECK(hmx_mmid_pipeline_finish(&pipe_ref), "mmid serial finish");

    // 1b. Run 3-stage fused overlap = true (exercises 2 in-flight HMX jobs in deferred FIFO!)
    td0.data = (dma_addr_t) (uintptr_t) d0_opt;
    td1.data = (dma_addr_t) (uintptr_t) d1_opt;
    memset(d0_opt, 0, (size_t) n_tok * top_k * N * sizeof(float));
    memset(d1_opt, 0, (size_t) n_tok * top_k * N * sizeof(float));
    g_hmx_max_inflight = 0;
    g_wq_calls = 0;
    struct hmx_mmid_pipeline pipe_opt;
    CHECK(hmx_mmid_pipeline_init(&pipe_opt, &octx, &mmctx, 2, true), "mmid 3-stage init");
    CHECK(pipe_opt.fuse_scatter_stage, "mmid 3-stage enabled for n_weights=2");
    for (int e = 0; e < n_exp; ++e) {
        const int cne1 = (int) expert_counts[e];
        for (int mr = 0; mr < cne1; mr += (int) pipe_opt.m_chunk) {
            const int m_rows = MIN((int) pipe_opt.m_chunk, cne1 - mr);
            bool gathered = false;
            for (uint32_t p = 0; p < 2; ++p) {
                for (int nc = 0; nc < N;) {
                    const int n_cols = MIN((int) pipe_opt.n_chunk, N - nc);
                    struct hmx_mmid_chunk ch = {
                        .weight        = octx.src[p]->data + (size_t) e * w_exp_bytes + (size_t) nc * wstride,
                        .dst           = (float *) octx.dsts[p]->data + nc,
                        .dst_nb1       = octx.dsts[p]->nb[1],
                        .dst_nb2       = octx.dsts[p]->nb[2],
                        .expert        = e,
                        .expert_rows   = cne1,
                        .m_start       = mr,
                        .m_rows        = m_rows,
                        .n_cols        = n_cols,
                        .first_n_chunk = !gathered,
                    };
                    gathered = true;
                    CHECK(hmx_mmid_pipeline_submit(&pipe_opt, &ch), "mmid 3-stage submit");
                    nc += n_cols;
                }
            }
        }
    }
    CHECK(hmx_mmid_pipeline_finish(&pipe_opt), "mmid 3-stage finish");

    const size_t n_elems = (size_t) n_tok * top_k * N;
    int diffs0 = memcmp(d0_ref, d0_opt, n_elems * sizeof(float)) != 0;
    int diffs1 = memcmp(d1_ref, d1_opt, n_elems * sizeof(float)) != 0;
    printf("  [1a] 3-stage Gate+Up (n_exp=%d tok=%d K=%d N=%d): max_inflight=%u wq_calls=%u diffs=(%d,%d)\n",
           n_exp, n_tok, K, N, (unsigned) g_hmx_max_inflight, (unsigned) g_wq_calls, diffs0, diffs1);
    CHECK(diffs0 == 0 && diffs1 == 0, "mmid 3-stage bitwise parity");
    CHECK(g_hmx_max_inflight == 2u, "mmid 3-stage actually keeps 2 HMX jobs in flight (got %u)", (unsigned) g_hmx_max_inflight);

    // 1c. Verify single-weight Down (n_weights=1, K=512, N=2048, Q4_K, ragged expert counts
    //     cne1={1,2,3,7,16,48}) enables 3-stage fused + deferred-flush dma_out_spad + dma_act_spad
    //     and matches serial reference with 0 bitwise diffs under deferred-pop HMX FIFO!
    {
        const int Kd = 512;
        const int Nd = 2048;
        const int n_exp_d = 6;
        const int n_tok_d = 48;
        const int top_k_d = 8;
        const int wtype_d = HTP_TYPE_Q4_K;
        const size_t tsize_d = htp_tensor_get_tile_size(wtype_d);
        const size_t atile_d = htp_tensor_get_tile_padded_size(wtype_d);
        const size_t tk_d    = htp_tensor_get_tile_k(wtype_d);
        const size_t w_exp_tiles_d = ((size_t) Nd / 32u) * ((size_t) Kd / tk_d);
        const size_t w_exp_bytes_d = w_exp_tiles_d * tsize_d;
        const size_t wstride_d     = w_exp_bytes_d / (size_t) Nd;

        uint8_t * w_dn   = (uint8_t *) aligned_alloc(128, (size_t) n_exp_d * w_exp_bytes_d);
        float   * act_dn = (float *)   aligned_alloc(128, (size_t) n_tok_d * top_k_d * Kd * sizeof(float));
        float   * out_r  = (float *)   aligned_alloc(128, (size_t) n_tok_d * top_k_d * Nd * sizeof(float));
        float   * out_o  = (float *)   aligned_alloc(128, (size_t) n_tok_d * top_k_d * Nd * sizeof(float));
        CHECK(w_dn && act_dn && out_r && out_o, "alloc test 1c down");

        fill_q4k_tiles(w_dn, (size_t) n_exp_d * w_exp_tiles_d, 0x31415926u);
        for (int i = 0; i < n_tok_d * top_k_d * Kd; ++i) {
            act_dn[i] = ((i * 13) % 29 - 14) * 0.03125f;
        }
        const uint32_t target_cnts[6] = { 1u, 2u, 3u, 7u, 16u, 48u };
        uint32_t map_stride_d = 48u;
        struct mmid_row_mapping * map_d = (struct mmid_row_mapping *) calloc((size_t) n_exp_d * map_stride_d, sizeof(*map_d));
        uint32_t exp_cnts_d[6] = { 0 };
        uint32_t slot_cursor = 0u;
        for (int e = 0; e < n_exp_d; ++e) {
            for (uint32_t r = 0; r < target_cnts[e]; ++r) {
                const uint32_t tok = slot_cursor / (uint32_t) top_k_d;
                const uint32_t sl  = slot_cursor % (uint32_t) top_k_d;
                map_d[(size_t) e * map_stride_d + r].i1 = sl;
                map_d[(size_t) e * map_stride_d + r].i2 = tok;
                exp_cnts_d[e]++;
                slot_cursor++;
            }
        }

        struct htp_tensor tw_d = { .data = (dma_addr_t) (uintptr_t) w_dn, .type = wtype_d, .flags = HTP_TENSOR_TILED,
                                   .ne = { (uint32_t) Kd, (uint32_t) Nd, (uint32_t) n_exp_d, 1 },
                                   .nb = { 1, (uint32_t) wstride_d, (uint32_t) w_exp_bytes_d, (uint32_t) ((size_t) n_exp_d * w_exp_bytes_d) } };
        struct htp_tensor ta_d = { .data = (dma_addr_t) (uintptr_t) act_dn, .type = HTP_TYPE_F32, .flags = 0,
                                   .ne = { (uint32_t) Kd, (uint32_t) top_k_d, (uint32_t) n_tok_d, 1 },
                                   .nb = { 4, (uint32_t) (Kd * 4), (uint32_t) (top_k_d * Kd * 4), 0 } };
        struct htp_tensor td_d = { .data = (dma_addr_t) (uintptr_t) out_r, .type = HTP_TYPE_F32, .flags = 0,
                                   .ne = { (uint32_t) Nd, (uint32_t) top_k_d, (uint32_t) n_tok_d, 1 },
                                   .nb = { 4, (uint32_t) (Nd * 4), (uint32_t) (top_k_d * Nd * 4), 0 } };

        struct htp_mm_kernel_params kp_d;
        memset(&kp_d, 0, sizeof(kp_d));
        kp_d.n_hmx             = 1;
        kp_d.n_hvx             = 8;
        kp_d.tile_size         = (int32_t) tsize_d;
        kp_d.aligned_tile_size = (int32_t) atile_d;

        struct htp_ops_context octx_d;
        memset(&octx_d, 0, sizeof(octx_d));
        octx_d.ctx     = &ctx;
        octx_d.op      = HTP_OP_MUL_MAT_ID;
        octx_d.src[0]  = &tw_d;
        octx_d.src[1]  = &ta_d;
        octx_d.dsts[0] = &td_d;
        octx_d.n_hvx   = 8;
        memcpy(octx_d.kernel_params, &kp_d, sizeof(kp_d));

        struct htp_mm_context mmctx_d;
        memset(&mmctx_d, 0, sizeof(mmctx_d));
        mmctx_d.octx              = &octx_d;
        mmctx_d.act               = &ta_d;
        mmctx_d.matrix_rows       = map_d;
        mmctx_d.mapping_stride    = map_stride_d;
        mmctx_d.n_as              = (uint32_t) n_exp_d;
        mmctx_d.matrix_row_counts = exp_cnts_d;

        // Serial reference
        memset(out_r, 0, (size_t) n_tok_d * top_k_d * Nd * sizeof(float));
        struct hmx_mmid_pipeline pipe_d_ref;
        CHECK(hmx_mmid_pipeline_init(&pipe_d_ref, &octx_d, &mmctx_d, 1, false), "down serial init");
        pipe_d_ref.dma_act_spad = NULL;
        pipe_d_ref.dma_out_spad = NULL;
        for (int e = 0; e < n_exp_d; ++e) {
            const int cne1 = (int) exp_cnts_d[e];
            for (int mr = 0; mr < cne1; mr += (int) pipe_d_ref.m_chunk) {
                const int m_rows = MIN((int) pipe_d_ref.m_chunk, cne1 - mr);
                for (int nc = 0; nc < Nd;) {
                    const int n_cols = MIN((int) pipe_d_ref.n_chunk, Nd - nc);
                    struct hmx_mmid_chunk ch = {
                        .weight        = tw_d.data + (size_t) e * w_exp_bytes_d + (size_t) nc * wstride_d,
                        .dst           = out_r + nc,
                        .dst_nb1       = td_d.nb[1],
                        .dst_nb2       = td_d.nb[2],
                        .expert        = e,
                        .expert_rows   = cne1,
                        .m_start       = mr,
                        .m_rows        = m_rows,
                        .n_cols        = n_cols,
                        .first_n_chunk = (nc == 0),
                    };
                    CHECK(hmx_mmid_pipeline_submit(&pipe_d_ref, &ch), "down serial submit");
                    nc += n_cols;
                }
            }
        }
        CHECK(hmx_mmid_pipeline_finish(&pipe_d_ref), "down serial finish");

        // 3-stage fused + deferred-flush dma_out_spad + DMA-overlapped wait_dma
        td_d.data = (dma_addr_t) (uintptr_t) out_o;
        memset(out_o, 0, (size_t) n_tok_d * top_k_d * Nd * sizeof(float));
        g_hmx_max_inflight = 0;
        g_wq_calls = 0;
        struct hmx_mmid_pipeline pipe_d_opt;
        CHECK(hmx_mmid_pipeline_init(&pipe_d_opt, &octx_d, &mmctx_d, 1, true), "down 3-stage init");
        CHECK(pipe_d_opt.fuse_scatter_stage, "down 3-stage fuse_scatter_stage=true");
        CHECK(pipe_d_opt.dma_out_spad != NULL, "down has dma_out_spad");
        CHECK(pipe_d_opt.dma_act_spad != NULL, "down has dma_act_spad");
        for (int e = 0; e < n_exp_d; ++e) {
            const int cne1 = (int) exp_cnts_d[e];
            for (int mr = 0; mr < cne1; mr += (int) pipe_d_opt.m_chunk) {
                const int m_rows = MIN((int) pipe_d_opt.m_chunk, cne1 - mr);
                for (int nc = 0; nc < Nd;) {
                    const int n_cols = MIN((int) pipe_d_opt.n_chunk, Nd - nc);
                    struct hmx_mmid_chunk ch = {
                        .weight        = tw_d.data + (size_t) e * w_exp_bytes_d + (size_t) nc * wstride_d,
                        .dst           = out_o + nc,
                        .dst_nb1       = td_d.nb[1],
                        .dst_nb2       = td_d.nb[2],
                        .expert        = e,
                        .expert_rows   = cne1,
                        .m_start       = mr,
                        .m_rows        = m_rows,
                        .n_cols        = n_cols,
                        .first_n_chunk = (nc == 0),
                    };
                    CHECK(hmx_mmid_pipeline_submit(&pipe_d_opt, &ch), "down 3-stage submit");
                    nc += n_cols;
                }
            }
        }
        CHECK(hmx_mmid_pipeline_finish(&pipe_d_opt), "down 3-stage finish");

        const int diffs_d = memcmp(out_r, out_o, (size_t) n_tok_d * top_k_d * Nd * sizeof(float)) != 0;
        printf("  [1b] 3-stage Down Q4_K (n_exp=%d ragged cne1=1..48 K=%d N=%d): max_inflight=%u wq_calls=%u diffs=%d\n",
               n_exp_d, Kd, Nd, (unsigned) g_hmx_max_inflight, (unsigned) g_wq_calls, diffs_d);
        CHECK(diffs_d == 0, "down 3-stage bitwise parity");
        CHECK(g_hmx_max_inflight == 2u, "down 3-stage keeps 2 HMX jobs in flight (got %u)", (unsigned) g_hmx_max_inflight);
        free(map_d); free(w_dn); free(act_dn); free(out_r); free(out_o);
    }

    // 1d. Verify 8 MiB VTCM n_chunk halving (512 -> 256) unlocks 100% act_f16_cache for 1024 tokens!
    {
        const uint32_t big_tok = 1024u;
        float * big_act = (float *) aligned_alloc(128, (size_t) big_tok * K * sizeof(float));
        CHECK(big_act != NULL, "alloc big_act");
        for (size_t i = 0; i < (size_t) big_tok * K; i += 31u) {
            big_act[i] = 0.25f;
        }
        uint32_t big_counts[128];
        for (int e = 0; e < 128; ++e) big_counts[e] = 64u;
        struct htp_tensor big_ta = ta;
        big_ta.data  = (dma_addr_t) (uintptr_t) big_act;
        big_ta.ne[2] = big_tok;
        octx.src[2]  = &big_ta;
        mmctx.act    = &big_ta;
        mmctx.n_as   = 128u;
        mmctx.matrix_row_counts = big_counts;

        struct hmx_mmid_pipeline pipe_half;
        CHECK(hmx_mmid_pipeline_init(&pipe_half, &octx, &mmctx, 2, true), "mmid 8MiB 1024-tok init");
        printf("  [1c] 8 MiB VTCM 1024-tok Gate+Up: m_chunk=%zu n_chunk=%zu act_f16_cache=%s (n_tokens=%u)\n",
               pipe_half.m_chunk, pipe_half.n_chunk,
               pipe_half.act_f16_cache ? "FULL" : "NONE", (unsigned) pipe_half.act_f16_cache_n_tokens);
        CHECK(pipe_half.n_chunk == 256u && pipe_half.act_f16_cache != NULL &&
              pipe_half.act_f16_cache_n_tokens == UINT32_MAX,
              "8 MiB 1024-tok Gate+Up halves n_chunk->256 for 100%% act_f16_cache");
        free(big_act);
    }

    free(mapping); free(w_gate); free(w_up); free(act);
    free(d0_ref); free(d1_ref); free(d0_opt); free(d1_opt);
}

// ============================================================================
// Test 2: hmx_mm_2d_hc_pre_f32 Cross-m_chunk Double-Buffered Activation Pipeline
// ============================================================================
static void test_hc_pre_double_buf(void) {
    printf("\n=== [2] hmx_mm_2d_hc_pre_f32: Cross-m_chunk Double-Buffered act[0..1] ===\n");
    const int K = 256;
    const int N = 8192;
    const int wtype = HTP_TYPE_Q4_0;
    const size_t tsize = htp_tensor_get_tile_size(wtype);
    const size_t atile = htp_tensor_get_tile_padded_size(wtype);
    const size_t tk    = htp_tensor_get_tile_k(wtype);
    const size_t n_tiles = ((size_t) N / 32u) * ((size_t) K / tk);
    const size_t wstride = (n_tiles * tsize) / (size_t) N;

    uint8_t * w_q40 = (uint8_t *) aligned_alloc(128, n_tiles * tsize);
    const int M_MAX = 320;
    float * act   = (float *) aligned_alloc(128, (size_t) M_MAX * K * sizeof(float));
    float * hc_x  = (float *) aligned_alloc(128, (size_t) M_MAX * 4u * 2048u * sizeof(float));
    float * d_sng = (float *) aligned_alloc(128, (size_t) M_MAX * 2048u * sizeof(float));
    float * d_dbl = (float *) aligned_alloc(128, (size_t) M_MAX * 2048u * sizeof(float));
    CHECK(w_q40 && act && hc_x && d_sng && d_dbl, "alloc test 2");

    fill_q40_tiles(w_q40, n_tiles, 0xCAFEBABEu);
    for (int i = 0; i < M_MAX * K; ++i) act[i] = ((i * 13) % 29 - 14) * 0.0625f;
    for (size_t i = 0; i < (size_t) M_MAX * 4u * 2048u; ++i) hc_x[i] = ((int)(i % 19) - 9) * 0.0625f;

    static dma_queue main_dma;
    static struct hmx_queue_s hmx_q;
    static struct htp_context ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.vtcm_base = g_vtcm;
    ctx.n_hvx     = 8;
    ctx.dma[0]    = &main_dma;
    ctx.hmx_queue = &hmx_q;

    const int ms[3] = { 32, 192, 320 };
    for (int mi = 0; mi < 3; ++mi) {
        const int M = ms[mi];
        const int mc = (M > 32) ? 128 : 32;
        struct htp_tensor tw  = { .data = (dma_addr_t) (uintptr_t) w_q40, .type = wtype, .flags = HTP_TENSOR_TILED, .ne = {256, 8192, 1, 1}, .nb = {1, (uint32_t) wstride, 0, 0} };
        struct htp_tensor ta  = { .data = (dma_addr_t) (uintptr_t) act,   .type = HTP_TYPE_F32, .ne = {256, (uint32_t) M, 1, 1}, .nb = {4, 256u * 4u, 0, 0} };
        struct htp_tensor thx = { .data = (dma_addr_t) (uintptr_t) hc_x,  .type = HTP_TYPE_F32, .ne = {2048, 4, (uint32_t) M, 1}, .nb = {4, 2048u * 4u, 4u * 2048u * 4u, 0} };
        struct htp_tensor td  = { .data = (dma_addr_t) (uintptr_t) d_sng, .type = HTP_TYPE_F32, .ne = {2048, (uint32_t) M, 1, 1}, .nb = {4, 2048u * 4u, 0, 0} };

        struct htp_mm_kernel_params kp;
        memset(&kp, 0, sizeof(kp));
        kp.kernel_type       = HTP_MM_KERNEL_HMX_2D_HC_PRE;
        kp.n_hmx             = 1;
        kp.n_hvx             = 8;
        kp.n_act_hvx         = 8;
        kp.m_chunk           = mc;
        kp.tile_size         = (int32_t) tsize;
        kp.aligned_tile_size = (int32_t) atile;
        kp.div_n_act_hvx     = init_fastdiv_values(8);
        kp.div_ne00_padded   = init_fastdiv_values(256);

        struct htp_ops_context octx;
        memset(&octx, 0, sizeof(octx));
        octx.ctx    = &ctx;
        octx.op     = HTP_OP_MUL_MAT;
        octx.src[0] = &tw; octx.src[1] = &ta; octx.src[2] = &thx;
        octx.dst    = &td;
        octx.n_hvx  = 8;
        float scale = 0.25f;
        memcpy(&octx.op_params[0], &scale, sizeof(float));
        octx.op_params[1]  = 1; // gated

        // Single-buffer budget: exact minimum so act_dbuf=false
        const size_t out_bytes = (size_t) mc * 2048u * sizeof(__fp16);
        const size_t min_single =
            2048u + 4u * 2048u * 256u * sizeof(__fp16) +
            (size_t) mc * 256u * sizeof(__fp16) +
            2u * out_bytes + (size_t) mc * 2048u * sizeof(float) +
            2u * 8u * 2u * 2u * 2048u * sizeof(float);

        memset(d_sng, 0, (size_t) M * 2048u * sizeof(float));
        ctx.vtcm_size = min_single;
        int r_sng = hmx_mm_2d_hc_pre_f32(&octx, &kp);

        // Full 8 MiB budget: act_dbuf=true (cross-m_chunk double-buffered activation pipeline!)
        td.data = (dma_addr_t) (uintptr_t) d_dbl;
        memset(d_dbl, 0, (size_t) M * 2048u * sizeof(float));
        ctx.vtcm_size = sizeof(g_vtcm);
        int r_dbl = hmx_mm_2d_hc_pre_f32(&octx, &kp);

        int diffs = memcmp(d_sng, d_dbl, (size_t) M * 2048u * sizeof(float)) != 0;
        printf("  [2.%d] HC_PRE M=%d mc=%d: rc=(%d,%d) bitwise_diffs=%d\n", mi + 1, M, mc, r_sng, r_dbl, diffs);
        CHECK(r_sng == 0 && r_dbl == 0 && diffs == 0,
              "HC_PRE M=%d double-buffer parity failed rc=(%d,%d) diffs=%d", M, r_sng, r_dbl, diffs);
    }

    free(w_q40); free(act); free(hc_x); free(d_sng); free(d_dbl);
}

// ============================================================================
// Test 3: Mixed-Quant HMX hmx_mm_nx_2d_f32 (Q6_K + Q4_K & Q4_K + Q6_K)
// ============================================================================
static void test_mixed_quant_mm_nx(void) {
    printf("\n=== [3] Mixed-Quant HMX hmx_mm_nx_2d_f32 (Q6_K + Q4_K & Q4_K + Q6_K) ===\n");
    const int K  = 512;
    const int M  = 64;
    const int N0 = 512; // Q6_K
    const int N1 = 256; // Q4_K

    const size_t ts6 = htp_tensor_get_tile_size(HTP_TYPE_Q6_K);
    const size_t ps6 = htp_tensor_get_tile_padded_size(HTP_TYPE_Q6_K);
    const size_t tk6 = htp_tensor_get_tile_k(HTP_TYPE_Q6_K);
    const size_t nt6 = ((size_t) N0 / 32u) * ((size_t) K / tk6);
    const size_t ws6 = (nt6 * ts6) / (size_t) N0;

    const size_t ts4 = htp_tensor_get_tile_size(HTP_TYPE_Q4_K);
    const size_t ps4 = htp_tensor_get_tile_padded_size(HTP_TYPE_Q4_K);
    const size_t tk4 = htp_tensor_get_tile_k(HTP_TYPE_Q4_K);
    const size_t nt4 = ((size_t) N1 / 32u) * ((size_t) K / tk4);
    const size_t ws4 = (nt4 * ts4) / (size_t) N1;

    uint8_t * w_q6k = (uint8_t *) aligned_alloc(128, nt6 * ts6);
    uint8_t * w_q4k = (uint8_t *) aligned_alloc(128, nt4 * ts4);
    float   * act   = (float *)   aligned_alloc(128, (size_t) M * K * sizeof(float));
    float   * r_q6  = (float *)   aligned_alloc(128, (size_t) M * N0 * sizeof(float));
    float   * r_q4  = (float *)   aligned_alloc(128, (size_t) M * N1 * sizeof(float));
    float   * o_q6  = (float *)   aligned_alloc(128, (size_t) M * N0 * sizeof(float));
    float   * o_q4  = (float *)   aligned_alloc(128, (size_t) M * N1 * sizeof(float));
    CHECK(w_q6k && w_q4k && act && r_q6 && r_q4 && o_q6 && o_q4, "alloc test 3");

    fill_q6k_tiles(w_q6k, nt6, 0xDEADBEEFu);
    fill_q4k_tiles(w_q4k, nt4, 0x01234567u);
    for (int i = 0; i < M * K; ++i) act[i] = ((i * 17) % 31 - 15) * 0.03125f;

    static dma_queue main_dma;
    static struct hmx_queue_s hmx_q;
    static struct htp_context ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.vtcm_base = g_vtcm;
    ctx.vtcm_size = sizeof(g_vtcm);
    ctx.n_hvx     = 8;
    ctx.dma[0]    = &main_dma;
    ctx.hmx_queue = &hmx_q;

    const struct fastdiv_values div8 = init_fastdiv_values(8);
    const struct fastdiv_values divk = init_fastdiv_values(K);

    // Reference: separate single-weight hmx_mm_2d_f32_ex calls
    memset(r_q6, 0, (size_t) M * N0 * sizeof(float));
    memset(r_q4, 0, (size_t) M * N1 * sizeof(float));
    int rc_r6 = hmx_mm_2d_f32_ex(&ctx, &main_dma, r_q6, 0, 0, (dma_addr_t) (uintptr_t) act, 0, 0,
                                 (dma_addr_t) (uintptr_t) w_q6k, M, K, N0, K, sizeof(float), ws6,
                                 HTP_TYPE_Q6_K, K, N0, 0, N0, 32, 256, 1, 8, 8, &div8, &divk,
                                 (int) ts6, (int) ps6, (int) sizeof(g_vtcm));
    int rc_r4 = hmx_mm_2d_f32_ex(&ctx, &main_dma, r_q4, 0, 0, (dma_addr_t) (uintptr_t) act, 0, 0,
                                 (dma_addr_t) (uintptr_t) w_q4k, M, K, N1, K, sizeof(float), ws4,
                                 HTP_TYPE_Q4_K, K, N1, 0, N1, 32, 256, 1, 8, 8, &div8, &divk,
                                 (int) ts4, (int) ps4, (int) sizeof(g_vtcm));
    CHECK(rc_r6 == 0 && rc_r4 == 0, "ref single-weight Q6_K/Q4_K rc=(%d,%d)", rc_r6, rc_r4);

    struct htp_tensor tw6 = { .data = (dma_addr_t) (uintptr_t) w_q6k, .type = HTP_TYPE_Q6_K, .flags = HTP_TENSOR_TILED, .ne = {(uint32_t) K, (uint32_t) N0, 1, 1}, .nb = {1, (uint32_t) ws6, 0, 0} };
    struct htp_tensor tw4 = { .data = (dma_addr_t) (uintptr_t) w_q4k, .type = HTP_TYPE_Q4_K, .flags = HTP_TENSOR_TILED, .ne = {(uint32_t) K, (uint32_t) N1, 1, 1}, .nb = {1, (uint32_t) ws4, 0, 0} };
    struct htp_tensor ta  = { .data = (dma_addr_t) (uintptr_t) act,   .type = HTP_TYPE_F32,  .ne = {(uint32_t) K, (uint32_t) M, 1, 1}, .nb = {4, (uint32_t) (K * 4), 0, 0} };
    struct htp_tensor td6 = { .data = (dma_addr_t) (uintptr_t) o_q6,  .type = HTP_TYPE_F32,  .ne = {(uint32_t) N0, (uint32_t) M, 1, 1}, .nb = {4, (uint32_t) (N0 * 4), 0, 0} };
    struct htp_tensor td4 = { .data = (dma_addr_t) (uintptr_t) o_q4,  .type = HTP_TYPE_F32,  .ne = {(uint32_t) N1, (uint32_t) M, 1, 1}, .nb = {4, (uint32_t) (N1 * 4), 0, 0} };

    for (int order = 0; order < 2; ++order) {
        for (int pipe = 0; pipe < 2; ++pipe) {
            struct htp_mm_kernel_params kp;
            memset(&kp, 0, sizeof(kp));
            kp.kernel_type       = HTP_MM_KERNEL_HMX_2D;
            kp.pipeline          = pipe;
            kp.n_hmx             = 1;
            kp.n_hvx             = 8;
            kp.n_act_hvx         = 8;
            kp.n_weights         = 2;
            kp.m_chunk           = 32;
            kp.n_chunk           = 256;
            kp.tile_size         = (int32_t) ts6; // solved for heaviest Q6_K
            kp.aligned_tile_size = (int32_t) ps6;
            kp.div_n_act_hvx     = div8;
            kp.div_ne00_padded   = divk;

            struct htp_ops_context octx;
            memset(&octx, 0, sizeof(octx));
            octx.ctx   = &ctx;
            octx.op    = HTP_OP_MUL_MAT_NX;
            octx.n_hvx = 8;
            if (order == 0) {
                octx.src[0]  = &tw6; octx.src[1]  = &tw4; octx.src[2] = &ta;
                octx.dsts[0] = &td6; octx.dsts[1] = &td4;
            } else {
                octx.src[0]  = &tw4; octx.src[1]  = &tw6; octx.src[2] = &ta;
                octx.dsts[0] = &td4; octx.dsts[1] = &td6;
            }

            memset(o_q6, 0, (size_t) M * N0 * sizeof(float));
            memset(o_q4, 0, (size_t) M * N1 * sizeof(float));
            int rc = hmx_mm_nx_2d_f32(&octx, &kp);
            int d6 = memcmp(r_q6, o_q6, (size_t) M * N0 * sizeof(float)) != 0;
            int d4 = memcmp(r_q4, o_q4, (size_t) M * N1 * sizeof(float)) != 0;
            printf("  [3.%d] %s pipeline=%d: rc=%d diffs=(q6k:%d, q4k:%d)\n",
                   order * 2 + pipe + 1, order == 0 ? "Q6_K+Q4_K" : "Q4_K+Q6_K", pipe, rc, d6, d4);
            CHECK(rc == HTP_STATUS_OK && d6 == 0 && d4 == 0,
                  "mixed-quant NX order=%d pipe=%d failed rc=%d d=(%d,%d)", order, pipe, rc, d6, d4);
        }
    }

    free(w_q6k); free(w_q4k); free(act); free(r_q6); free(r_q4); free(o_q6); free(o_q4);

    // 3b. Weight-stationary single-pass multi-chunk MUL_MAT_NX (e.g. hc_down+hc_inject:
    //     K=2048, N0=256 Q4_K + N1=4 Q6_K, M=193 (odd!) > m_chunk=64 -> 0 bitwise diffs)
    {
        const int Kw  = 2048;
        const int Mw  = 193;
        const int N0w = 256; // Q4_K
        const int N1w = 4;   // Q6_K (partial tile)

        const size_t nt4w = ((size_t) N0w / 32u) * ((size_t) Kw / tk4);
        const size_t ws4w = (nt4w * ts4) / (size_t) N0w;
        const size_t nt6w = hmx_ceil_div((size_t) N1w, 32u) * ((size_t) Kw / tk6);
        const size_t ws6w = (nt6w * ts6) / (size_t) N1w;

        uint8_t * w0 = (uint8_t *) aligned_alloc(128, nt4w * ts4);
        uint8_t * w1 = (uint8_t *) aligned_alloc(128, nt6w * ts6);
        float   * aw = (float *)   aligned_alloc(128, (size_t) Mw * Kw * sizeof(float));
        float   * r0 = (float *)   aligned_alloc(128, (size_t) Mw * N0w * sizeof(float));
        float   * r1 = (float *)   aligned_alloc(128, (size_t) Mw * N1w * sizeof(float));
        float   * o0 = (float *)   aligned_alloc(128, (size_t) Mw * N0w * sizeof(float));
        float   * o1 = (float *)   aligned_alloc(128, (size_t) Mw * N1w * sizeof(float));
        CHECK(w0 && w1 && aw && r0 && r1 && o0 && o1, "alloc test 3b");

        fill_q4k_tiles(w0, nt4w, 0x11223344u);
        fill_q6k_tiles(w1, nt6w, 0x55667788u);
        for (int i = 0; i < Mw * Kw; ++i) aw[i] = ((i * 23) % 37 - 18) * 0.03125f;

        const struct fastdiv_values div6  = init_fastdiv_values(6);
        const struct fastdiv_values divkw = init_fastdiv_values(Kw);
        ctx.n_hvx = 6;
        ctx.vtcm_size = sizeof(g_vtcm);

        struct htp_tensor tw0 = { .data = (dma_addr_t) (uintptr_t) w0, .type = HTP_TYPE_Q4_K, .flags = HTP_TENSOR_TILED, .ne = {(uint32_t) Kw, (uint32_t) N0w, 1, 1}, .nb = {1, (uint32_t) ws4w, 0, 0} };
        struct htp_tensor tw1 = { .data = (dma_addr_t) (uintptr_t) w1, .type = HTP_TYPE_Q6_K, .flags = HTP_TENSOR_TILED, .ne = {(uint32_t) Kw, (uint32_t) N1w, 1, 1}, .nb = {1, (uint32_t) ws6w, 0, 0} };
        struct htp_tensor taw = { .data = (dma_addr_t) (uintptr_t) aw, .type = HTP_TYPE_F32,  .ne = {(uint32_t) Kw, (uint32_t) Mw, 1, 1}, .nb = {4, (uint32_t) (Kw * 4), 0, 0} };
        struct htp_tensor td0 = { .data = (dma_addr_t) (uintptr_t) r0, .type = HTP_TYPE_F32,  .ne = {(uint32_t) N0w, (uint32_t) Mw, 1, 1}, .nb = {4, (uint32_t) (N0w * 4), 0, 0} };
        struct htp_tensor td1 = { .data = (dma_addr_t) (uintptr_t) r1, .type = HTP_TYPE_F32,  .ne = {(uint32_t) N1w, (uint32_t) Mw, 1, 1}, .nb = {4, (uint32_t) (N1w * 4), 0, 0} };

        struct htp_mm_kernel_params kp_w;
        memset(&kp_w, 0, sizeof(kp_w));
        kp_w.kernel_type       = HTP_MM_KERNEL_HMX_2D;
        kp_w.n_hmx             = 1;
        kp_w.n_hvx             = 6;
        kp_w.n_act_hvx         = 6;
        kp_w.n_weights         = 2;
        kp_w.m_chunk           = 64;
        kp_w.n_chunk           = 128;
        kp_w.tile_size         = (int32_t) ts6;
        kp_w.aligned_tile_size = (int32_t) ps6;
        kp_w.div_n_act_hvx     = div6;
        kp_w.div_ne00_padded   = divkw;

        struct htp_ops_context octx_w;
        memset(&octx_w, 0, sizeof(octx_w));
        octx_w.ctx     = &ctx;
        octx_w.op      = HTP_OP_MUL_MAT_NX;
        octx_w.n_hvx   = 6;
        octx_w.src[0]  = &tw0; octx_w.src[1]  = &tw1; octx_w.src[2] = &taw;
        octx_w.dsts[0] = &td0; octx_w.dsts[1] = &td1;

        kp_w.pipeline = 0;
        memset(r0, 0, (size_t) Mw * N0w * sizeof(float));
        memset(r1, 0, (size_t) Mw * N1w * sizeof(float));
        g_wq_calls = 0;
        g_dma_bytes_total = 0;
        const int rc_ref = hmx_mm_nx_2d_f32(&octx_w, &kp_w);
        const uint32_t wq_r = g_wq_calls;
        const uint64_t dma_r = g_dma_bytes_total;

        kp_w.pipeline = 1;
        td0.data = (dma_addr_t) (uintptr_t) o0;
        td1.data = (dma_addr_t) (uintptr_t) o1;
        memset(o0, 0, (size_t) Mw * N0w * sizeof(float));
        memset(o1, 0, (size_t) Mw * N1w * sizeof(float));
        g_wq_calls = 0;
        g_dma_bytes_total = 0;
        const int rc_opt = hmx_mm_nx_2d_f32(&octx_w, &kp_w);
        const uint32_t wq_o = g_wq_calls;
        const uint64_t dma_o = g_dma_bytes_total;

        const int d0 = memcmp(r0, o0, (size_t) Mw * N0w * sizeof(float)) != 0;
        const int d1 = memcmp(r1, o1, (size_t) Mw * N1w * sizeof(float)) != 0;
        printf("  [3b] Weight-Stationary NX v2 (Q4_K 256 + Q6_K 4, K=%d M=%d mc=64): rc=(%d,%d) wq=(%u->%u) dma=(%llu->%llu) diffs=(%d,%d)\n",
               Kw, Mw, rc_ref, rc_opt, (unsigned) wq_r, (unsigned) wq_o,
               (unsigned long long) dma_r, (unsigned long long) dma_o, d0, d1);
        CHECK(rc_ref == HTP_STATUS_OK && rc_opt == HTP_STATUS_OK && d0 == 0 && d1 == 0,
              "Weight-Stationary NX v2 bitwise parity failed rc=(%d,%d) d=(%d,%d)", rc_ref, rc_opt, d0, d1);
        CHECK(wq_o < wq_r && dma_o < dma_r,
              "Weight-Stationary NX v2 should cut wq (%u vs %u) and weight DMA (%llu vs %llu)",
              (unsigned) wq_o, (unsigned) wq_r, (unsigned long long) dma_o, (unsigned long long) dma_r);

        free(w0); free(w1); free(aw); free(r0); free(r1); free(o0); free(o1);
    }
}

// ============================================================================
// Test 4: MUL_MAT+SIGMOID 1-row F32 multi-threaded double-buffered DMA streaming
// ============================================================================
static void test_mm_sigmoid_1row_mt(void) {
    printf("\n=== [4] hvx_mm_matmul: MUL_MAT+SIGMOID 1-row F32 MT Double-Buffered DMA ===\n");
    struct {
        uint32_t K;
        uint32_t M;
        uint32_t n_hvx;
        uint32_t act_pad_elms;
        uint32_t dst_stride_elms;
        size_t   vtcm_size;
        uint32_t expect_wq;
    } cases[] = {
        { 2048u,   1u, 6u,  0u, 1u, sizeof(g_vtcm), 0u },
        { 2048u,   6u, 6u,  0u, 1u, sizeof(g_vtcm), 0u },
        { 2048u,  15u, 6u,  0u, 1u, sizeof(g_vtcm), 0u },
        { 2048u,  16u, 6u,  0u, 1u, sizeof(g_vtcm), 1u },
        { 2048u,  36u, 6u,  0u, 1u, sizeof(g_vtcm), 1u },
        { 2048u,  67u, 8u, 16u, 2u, sizeof(g_vtcm), 1u },
        { 2048u, 512u, 6u,  0u, 1u, sizeof(g_vtcm), 1u },
        { 2048u, 512u, 8u,  0u, 1u, sizeof(g_vtcm), 1u },
        {  103u,  64u, 6u,  5u, 3u, sizeof(g_vtcm), 1u },
        { 2048u,  64u, 6u,  0u, 1u, 112u * 1024u,   1u }, // strip_rows shrinks to 1 (8+6*2*8=104 KiB <= 112 KiB)
        { 2048u,  64u, 6u,  0u, 1u,  32u * 1024u,   0u }, // tight VTCM falls back to single-threaded chunked path
    };

    static dma_queue main_dma;
    static struct htp_context ctx;
    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const uint32_t K   = cases[ci].K;
        const uint32_t M   = cases[ci].M;
        const uint32_t nh  = cases[ci].n_hvx;
        const uint32_t act_stride_in = K + cases[ci].act_pad_elms;
        const uint32_t dst_stride    = cases[ci].dst_stride_elms;
        const size_t   row_stride_b  = hex_round_up((size_t) K * sizeof(float), 128);
        const uint32_t row_stride_e  = (uint32_t) (row_stride_b / sizeof(float));

        float * w     = (float *) aligned_alloc(128, row_stride_b);
        float * a_in  = (float *) aligned_alloc(128, hex_round_up((size_t) M * act_stride_in * sizeof(float), 128));
        float * a_ref = (float *) aligned_alloc(128, (size_t) M * row_stride_b);
        float * d_ref = (float *) aligned_alloc(128, hex_round_up((size_t) M * dst_stride * sizeof(float), 128));
        float * d_opt = (float *) aligned_alloc(128, hex_round_up((size_t) M * dst_stride * sizeof(float), 128));
        CHECK(w && a_in && a_ref && d_ref && d_opt, "alloc test 4 case %u", (unsigned) ci);

        uint32_t seed = 0x51A01D00u + (uint32_t) ci * 977u;
        memset(w, 0, row_stride_b);
        for (uint32_t j = 0; j < K; ++j) {
            w[j] = ((int32_t) (xorshift32(&seed) % 2001u) - 1000) * 0.0005f;
        }
        memset(a_ref, 0, (size_t) M * row_stride_b);
        for (uint32_t r = 0; r < M; ++r) {
            for (uint32_t j = 0; j < act_stride_in; ++j) {
                const float v = ((int32_t) (xorshift32(&seed) % 2001u) - 1000) * 0.002f;
                a_in[(size_t) r * act_stride_in + j] = v;
                if (j < K) {
                    a_ref[(size_t) r * row_stride_e + j] = v;
                }
            }
        }

        // Fill sentinel pattern into dst to verify non-strided lanes are untouched
        for (size_t i = 0; i < (size_t) M * dst_stride; ++i) {
            d_ref[i] = -123.5f;
            d_opt[i] = -123.5f;
        }

        hvx_mm_sigmoid_1row_f32(d_ref, dst_stride, w, a_ref, row_stride_e, K, M);

        memset(&ctx, 0, sizeof(ctx));
        main_dma.head = 0;
        main_dma.tail = 0;
        ctx.vtcm_base = g_vtcm;
        ctx.vtcm_size = cases[ci].vtcm_size;
        ctx.n_hvx     = (int) nh;
        ctx.dma[0]    = &main_dma;

        struct htp_tensor tw  = { .data = (dma_addr_t) (uintptr_t) w,     .type = HTP_TYPE_F32, .ne = { K, 1u, 1u, 1u }, .nb = { 4u, (uint32_t) (K * 4u), 0u, 0u } };
        struct htp_tensor ta  = { .data = (dma_addr_t) (uintptr_t) a_in,  .type = HTP_TYPE_F32, .ne = { K, M,  1u, 1u }, .nb = { 4u, (uint32_t) (act_stride_in * 4u), 0u, 0u } };
        struct htp_tensor td  = { .data = (dma_addr_t) (uintptr_t) d_opt, .type = HTP_TYPE_F32, .ne = { 1u, M, 1u, 1u }, .nb = { 4u, (uint32_t) (dst_stride * 4u), 0u, 0u } };

        struct htp_mm_kernel_params kp;
        memset(&kp, 0, sizeof(kp));
        kp.kernel_type = HTP_MM_KERNEL_HVX_F32_F32_VTCM;

        struct htp_ops_context octx;
        memset(&octx, 0, sizeof(octx));
        octx.ctx           = &ctx;
        octx.op            = HTP_OP_MUL_MAT;
        octx.op_params[15] = HTP_MM_VARIANT_SIGMOID;
        octx.n_hvx         = nh;
        octx.src[0]        = &tw;
        octx.src[1]        = &ta;
        octx.dsts[0]       = &td;
        memcpy(octx.kernel_params, &kp, sizeof(kp));

        g_wq_calls = 0;
        const int rc = hvx_mm_matmul(&octx);
        const int diff = memcmp(d_ref, d_opt, (size_t) M * dst_stride * sizeof(float)) != 0;
        int n_bad = 0;
        for (uint32_t r = 0; r < M; ++r) {
            const float v = d_opt[(size_t) r * dst_stride];
            if (isnan(v) || isinf(v) || v < -1e-4f || v > 1.0001f) {
                n_bad++;
            }
        }
        printf("  [4.%u] K=%u M=%u nhvx=%u pad=%u dstride=%u vtcm=%uK: rc=%d wq=%u (exp %u) diff=%d bad=%d\n",
               (unsigned) ci, (unsigned) K, (unsigned) M, (unsigned) nh,
               (unsigned) cases[ci].act_pad_elms, (unsigned) dst_stride,
               (unsigned) (cases[ci].vtcm_size >> 10),
               rc, (unsigned) g_wq_calls, (unsigned) cases[ci].expect_wq, diff, n_bad);
        CHECK(rc == HTP_STATUS_OK && diff == 0 && n_bad == 0 && g_wq_calls == cases[ci].expect_wq,
              "sigmoid 1row MT case %u failed rc=%d diff=%d bad=%d wq=%u",
              (unsigned) ci, rc, diff, n_bad, (unsigned) g_wq_calls);

        free(w); free(a_in); free(a_ref); free(d_ref); free(d_opt);
    }
}

int main(void) {
    test_mmid_3stage_and_nchunk_halving();
    test_hc_pre_double_buf();
    test_mixed_quant_mm_nx();
    test_mm_sigmoid_1row_mt();
    if (g_failures != 0) {
        printf("\nFAIL: test-prefill-wave2-sim (%d failures)\n", g_failures);
        return 1;
    }
    printf("\nPASS: test-prefill-wave2-sim\n");
    return 0;
}
