// Hexagon simulator (-O3) parity + parallel critical-path cycle benchmark for
// colocated K=8 SLAB_NX (HTP_OP_MUL_MAT_ID_SLAB_NX + HTP_MM_VARIANT_SLAB_NX_COLOCATED)
// vs 2x separate HTP_OP_MUL_MAT_ID_SLAB_N across:
//   - Qwen4 (Q2_K, Q3_K, Q3_K_COMPACT, Q4_0, Q4_K; K=2048, N=512; B=1 & B=6; nhvx=6 & 8)
//   - MiniCPM5 (Q3_K; K=2560, N=768; B=1 & B=6; nhvx=8)
//   - HMX (Q2_K & Q4_0; B=64; K_chunks=8)
//   - Sparse inactive chunks, negative & positive chunk offsets, skipped -1 IDs,
//     and DSP fail-closed validation guards.

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <hexagon_sim_timer.h>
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

static inline uint64_t read_pcycles(void) {
    return hexagon_sim_read_pcycles();
}

static uint32_t g_wq_calls        = 0;
static uint32_t g_mid_drains      = 0;
static uint32_t g_th_max_pushes   = 0;
static uint32_t g_th_min_pushes   = 0;
static uint64_t g_dma_bytes_total = 0;
static uint64_t g_hmx_jobs        = 0;
// Track sum of per-dispatch max worker pcycles (true parallel critical-path model
// for 6/8-HVX hardware, since sim runs workers sequentially inside work_queue_run).
static uint64_t g_wq_max_worker_cyc = 0;
static uint64_t g_wq_sum_worker_cyc = 0;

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
    uint64_t max_w  = 0;
    uint64_t sum_w  = 0;
    for (unsigned int i = 0; i < n_workers; ++i) {
        th_dma[i].head       = 0;
        th_dma[i].tail       = 0;
        th_dma[i].mid_drains = 0;
        th_dma[i].push_cnt   = 0;
        htp_thread_t th = { .dma_q = &th_dma[i], .trace = &th_tr[i] };
        const uint64_t wt0 = read_pcycles();
        fn(&th, n_workers, i, data);
        const uint64_t wdt = read_pcycles() - wt0;
        if (wdt > max_w) max_w = wdt;
        sum_w += wdt;
        if (th_dma[i].head != th_dma[i].tail) {
            printf("FAIL: worker %u left %u unflushed DMA entries!\n",
                   i, (unsigned) (th_dma[i].tail - th_dma[i].head));
            exit(1);
        }
        g_mid_drains += th_dma[i].mid_drains;
        if (th_dma[i].push_cnt > g_th_max_pushes) g_th_max_pushes = th_dma[i].push_cnt;
        if (th_dma[i].push_cnt < g_th_min_pushes) g_th_min_pushes = th_dma[i].push_cnt;
    }
    g_wq_max_worker_cyc += max_w;
    g_wq_sum_worker_cyc += sum_w;
    return true;
}

typedef struct {
    struct hmx_queue_desc desc;
    hmx_matmul_job_t      job_copy;
    bool                  is_matmul;
} sim_hmx_entry_t;

static sim_hmx_entry_t g_hmx_ring[16];
static uint32_t        g_hmx_head = 0;
static uint32_t        g_hmx_tail = 0;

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

bool hmx_queue_push(hmx_queue_t q, struct hmx_queue_desc d) {
    (void) q;
    if ((g_hmx_tail - g_hmx_head) >= 16u) {
        return false;
    }
    g_hmx_jobs++;
    sim_hmx_entry_t * e = &g_hmx_ring[g_hmx_tail & 15u];
    e->desc = d;
    if (d.func == hmx_matmul_worker_fn && d.data) {
        e->job_copy  = *(const hmx_matmul_job_t *) d.data;
        e->is_matmul = true;
    } else {
        e->is_matmul = false;
    }
    g_hmx_tail++;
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
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *s = x;
    return x;
}

static void fill_tiled_weights(uint8_t * dst, enum htp_data_type wtype, bool compact,
                               uint32_t K, uint32_t N, uint32_t n_exp, uint32_t seed) {
    uint32_t s = seed;
    const size_t exp_bytes = compact
        ? ((size_t) (N / 32u) * htp_q3k_compact_slab_size(K))
        : (((size_t) N / 32u) * ((size_t) K / htp_tensor_get_tile_k(wtype)) * htp_tensor_get_tile_size(wtype));
    const size_t total = (size_t) n_exp * exp_bytes;
    uint32_t * w = (uint32_t *) dst;
    for (size_t i = 0; i < total / 4u; ++i) {
        w[i] = xorshift32(&s);
    }
    uint16_t * h = (uint16_t *) dst;
    for (size_t i = 0; i < total / 2u; ++i) {
        // Clamp any large FP16 exponent (>= 0.25 or NaN/Inf) so both HVX F32 and HMX FP16
        // accumulation stay strictly finite (0 NaN/Inf) while keeping rich random bit patterns.
        if ((h[i] & 0x7C00u) >= 0x3400u) {
            h[i] = (uint16_t) ((h[i] & 0x83FFu) | 0x2400u);
        }
    }
    if (!compact && (wtype == HTP_TYPE_Q4_0 || wtype == HTP_TYPE_Q4_K)) {
        const size_t tsz = htp_tensor_get_tile_size(wtype);
        const size_t n_tiles = total / tsz;
        const size_t n_sc = (wtype == HTP_TYPE_Q4_0) ? 32u : 64u;
        const uint16_t exp_bits = (wtype == HTP_TYPE_Q4_0) ? 0x2800u : 0x2400u;
        for (size_t t = 0; t < n_tiles; ++t) {
            uint16_t * th = (uint16_t *) (dst + t * tsz);
            for (size_t i = 0; i < n_sc && i * 2u < tsz; ++i) {
                th[i] = (uint16_t) (exp_bits | (xorshift32(&s) & 0x03FFu));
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

static uint32_t xor_checksum(const void * ptr, size_t nbytes) {
    const uint32_t * p = (const uint32_t *) ptr;
    uint32_t acc = 0;
    for (size_t i = 0; i < nbytes / 4u; ++i) acc ^= p[i];
    return acc;
}

static uint8_t g_vtcm[8u * 1024u * 1024u] __attribute__((aligned(4096)));
static uint8_t g_ddr_spad[64u * 1024u]    __attribute__((aligned(128)));
static uint8_t g_q2k_cache[32u * 1024u]   __attribute__((aligned(128)));
static struct hmx_queue_s g_hmx_q;

static void init_sim_ctx(struct htp_context * ctx, dma_queue * main_dma, uint32_t n_hvx) {
    memset(ctx, 0, sizeof(*ctx));
    main_dma->head = 0; main_dma->tail = 0;
    main_dma->mid_drains = 0; main_dma->push_cnt = 0;
    ctx->vtcm_base          = g_vtcm;
    ctx->vtcm_size          = sizeof(g_vtcm);
    ctx->n_hvx              = (int) n_hvx;
    ctx->n_hvx_div          = init_fastdiv_values(n_hvx);
    ctx->dma[0]             = main_dma;
    ctx->hmx_queue          = &g_hmx_q;
    ctx->ddr_spad_base      = g_ddr_spad;
    ctx->ddr_spad_size      = sizeof(g_ddr_spad);
    ctx->q2k_act_cache      = g_q2k_cache;
    ctx->q2k_act_cache_size = sizeof(g_q2k_cache);
}

typedef int (*op_fn_t)(struct htp_ops_context *);
static volatile op_fn_t g_run_slab_n = op_matmul_id_slab_n;
static volatile op_fn_t g_run_nx     = op_matmul_id_nx;

// ============================================================================
// [1] HVX K=8 SLAB_N x2 vs Colocated SLAB_NX (B=1 & B=6, Qwen4 & MiniCPM5)
// ============================================================================
static void test_hvx_colocated_slab_nx(void) {
    printf("\n=== [1] HVX 2x MUL_MAT_ID_SLAB_N(K=8) vs 1x Colocated SLAB_NX(K=8, N=2) ===\n");
    printf("  (crit_cyc = serial_init_dma_mapping + sum(max_worker_cyc) across work_queue_run dispatches)\n");
    struct {
        const char        * name;
        enum htp_data_type  wtype;
        bool                compact;
        uint32_t            K;
        uint32_t            N;
        uint32_t            B;
        uint32_t            n_hvx;
        uint32_t            n_prefetch;
        uint32_t            inactive_mask;
        bool                neg_offset;
        bool                with_skip;
    } cases[] = {
        // Real Qwen4 shapes (K=2048, N=512, n_used=8, K_chunks=8)
        { "Qwen4 Q2_K         B=1 nhvx=6",      HTP_TYPE_Q2_K, false, 2048u, 512u, 1u, 6u, 8u, 0x00u, false, false },
        { "Qwen4 Q2_K         B=6 nhvx=6 skip", HTP_TYPE_Q2_K, false, 2048u, 512u, 6u, 6u, 8u, 0xC0u, false, true  },
        { "Qwen4 Q2_K         B=6 nhvx=8 neg",  HTP_TYPE_Q2_K, false, 2048u, 512u, 6u, 8u, 8u, 0x00u, true,  false },
        { "Qwen4 Q3_K         B=1 nhvx=6",      HTP_TYPE_Q3_K, false, 2048u, 512u, 1u, 6u, 8u, 0xC0u, false, false },
        { "Qwen4 Q3_K         B=6 nhvx=6 skip", HTP_TYPE_Q3_K, false, 2048u, 512u, 6u, 6u, 8u, 0xC0u, true,  true  },
        { "Qwen4 Q3_K_COMPACT B=6 nhvx=6 skip", HTP_TYPE_Q3_K, true,  2048u, 512u, 6u, 6u, 8u, 0xC0u, false, true  },
        { "Qwen4 Q4_0         B=1 nhvx=8",      HTP_TYPE_Q4_0, false, 2048u, 512u, 1u, 8u, 8u, 0xC0u, false, false },
        { "Qwen4 Q4_0         B=6 nhvx=6 skip", HTP_TYPE_Q4_0, false, 2048u, 512u, 6u, 6u, 8u, 0x80u, false, true  },
        { "Qwen4 Q4_K         B=6 nhvx=8 1D",   HTP_TYPE_Q4_K, false,  512u, 512u, 6u, 8u, 8u, 0xC0u, false, false },
        // Real MiniCPM5 shapes (K=2560, N=768, n_used=8, K_chunks=8)
        { "MiniCPM5 Q3_K      B=1 nhvx=8",      HTP_TYPE_Q3_K, false, 2560u, 768u, 1u, 8u, 4u, 0xC0u, false, false },
        { "MiniCPM5 Q3_K      B=6 nhvx=8 skip", HTP_TYPE_Q3_K, false, 2560u, 768u, 6u, 8u, 4u, 0xC0u, true,  true  },
    };

    const uint32_t K_chunks = 8u;
    const uint32_t per      = 1u; // 1 slot/chunk x 8 chunks = 8 logical slots (keeps heap < 5.5 MiB)
    const uint32_t n_slots  = K_chunks * per;
    const uint32_t n_used   = 8u;
    static dma_queue main_dma;
    static struct htp_context ctx;

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const enum htp_data_type wt = cases[ci].wtype;
        const bool compact  = cases[ci].compact;
        const uint32_t K    = cases[ci].K;
        const uint32_t N    = cases[ci].N;
        const uint32_t B    = cases[ci].B;
        const uint32_t nhvx = (cases[ci].n_hvx > (uint32_t) HTP_MAX_NHVX) ? (uint32_t) HTP_MAX_NHVX : cases[ci].n_hvx;
        const uint32_t inact = cases[ci].inactive_mask;

        const size_t slab_bytes = compact
            ? htp_q3k_compact_slab_size(K)
            : ((size_t) K / htp_tensor_get_tile_k(wt)) * htp_tensor_get_tile_size(wt);
        const size_t exp_bytes  = ((size_t) N / 32u) * slab_bytes;
        const size_t wstride    = slab_bytes / 32u;
        const size_t fam_chunk_bytes = hex_round_up((size_t) per * exp_bytes, 128u);

        uint8_t * chunk_bufs[8] = {0};
        struct htp_tensor ta_w[8];
        struct htp_tensor tb_w[8];
        int32_t deltas[8] = {0};
        uint32_t w_crc[8] = {0};

        for (uint32_t c = 0; c < K_chunks; ++c) {
            if (inact & (1u << c)) {
                ta_w[c] = ta_w[0];
                tb_w[c] = tb_w[0];
                deltas[c] = 0;
                continue;
            }
            const size_t gap = 128u * (size_t) (c + 1u);
            chunk_bufs[c] = (uint8_t *) aligned_alloc(128, 2u * fam_chunk_bytes + gap);
            CHECK(chunk_bufs[c] != NULL, "alloc chunk %u case %u", (unsigned) c, (unsigned) ci);
            uint8_t * ptr_a = cases[ci].neg_offset ? (chunk_bufs[c] + fam_chunk_bytes + gap) : chunk_bufs[c];
            uint8_t * ptr_b = cases[ci].neg_offset ? chunk_bufs[c] : (chunk_bufs[c] + fam_chunk_bytes + gap);
            fill_tiled_weights(ptr_a, wt, compact, K, N, per, 0x11001u + (uint32_t) ci * 97u + c * 13u);
            fill_tiled_weights(ptr_b, wt, compact, K, N, per, 0x22002u + (uint32_t) ci * 89u + c * 17u);
            deltas[c] = (int32_t) ((intptr_t) ptr_b - (intptr_t) ptr_a);
            w_crc[c] = xor_checksum(ptr_a, exp_bytes) ^ xor_checksum(ptr_b, exp_bytes);

            const uint32_t tflags = HTP_TENSOR_TILED | (compact ? HTP_TENSOR_Q3K_COMPACT : 0u);
            ta_w[c] = (struct htp_tensor) {
                .data = (dma_addr_t) (uintptr_t) ptr_a,
                .size = (uint32_t) ((size_t) per * exp_bytes),
                .flags = tflags, .type = wt,
                .ne = { K, N, per, 1u },
                .nb = { 1u, (uint32_t) wstride, (uint32_t) exp_bytes, (uint32_t) ((size_t) per * exp_bytes) }
            };
            tb_w[c] = ta_w[c];
            tb_w[c].data = (dma_addr_t) (uintptr_t) ptr_b;
        }

        const size_t act_bytes = hex_round_up((size_t) B * K * sizeof(float), 128u);
        const size_t dst_elems = (size_t) B * n_used * N;
        const size_t dst_bytes = hex_round_up(dst_elems * sizeof(float), 128u);
        float   * act   = (float *)   aligned_alloc(128, act_bytes);
        int32_t * ids   = (int32_t *) aligned_alloc(128, hex_round_up((size_t) B * n_used * sizeof(int32_t), 128u));
        float   * ref_a = (float *)   aligned_alloc(128, dst_bytes);
        float   * ref_b = (float *)   aligned_alloc(128, dst_bytes);
        float   * opt_a = (float *)   aligned_alloc(128, dst_bytes);
        float   * opt_b = (float *)   aligned_alloc(128, dst_bytes);
        CHECK(act && ids && ref_a && ref_b && opt_a && opt_b, "alloc io case %u", (unsigned) ci);

        for (uint32_t t = 0; t < B; ++t) {
            for (uint32_t k = 0; k < K; ++k) {
                act[(size_t) t * K + k] = ((int32_t) ((k * 13u + t * 7u + (uint32_t) ci * 3u) % 41u) - 20) * 0.03125f;
            }
        }
        int32_t active_slots[8];
        uint32_t n_act_slots = 0;
        for (uint32_t c = 0; c < K_chunks; ++c) {
            if (!(inact & (1u << c))) active_slots[n_act_slots++] = (int32_t) c;
        }
        for (uint32_t t = 0; t < B; ++t) {
            for (uint32_t j = 0; j < n_used; ++j) {
                if (cases[ci].with_skip && ((t + j) % 3u == 0u)) {
                    ids[t * n_used + j] = -1;
                } else {
                    ids[t * n_used + j] = active_slots[(t * 3u + j) % n_act_slots];
                }
            }
        }

        struct htp_tensor t_act = {
            .data = (dma_addr_t) (uintptr_t) act, .size = (uint32_t) (B * K * sizeof(float)),
            .type = HTP_TYPE_F32, .ne = { K, 1u, B, 1u },
            .nb = { 4u, K * 4u, K * 4u, B * K * 4u }
        };
        struct htp_tensor t_ids = {
            .data = (dma_addr_t) (uintptr_t) ids, .size = (uint32_t) (B * n_used * sizeof(int32_t)),
            .type = HTP_TYPE_I32, .ne = { n_used, B, 1u, 1u },
            .nb = { 4u, n_used * 4u, B * n_used * 4u, 0u }
        };
        struct htp_tensor t_ref_a = {
            .data = (dma_addr_t) (uintptr_t) ref_a, .size = (uint32_t) (dst_elems * sizeof(float)),
            .type = HTP_TYPE_F32, .ne = { N, n_used, B, 1u },
            .nb = { 4u, N * 4u, n_used * N * 4u, 0u }
        };
        struct htp_tensor t_ref_b = t_ref_a; t_ref_b.data = (dma_addr_t) (uintptr_t) ref_b;
        struct htp_tensor t_opt_a = t_ref_a; t_opt_a.data = (dma_addr_t) (uintptr_t) opt_a;
        struct htp_tensor t_opt_b = t_ref_a; t_opt_b.data = (dma_addr_t) (uintptr_t) opt_b;

        struct htp_mm_kernel_params kp_sep;
        memset(&kp_sep, 0, sizeof(kp_sep));
        kp_sep.kernel_type       = (B < nhvx) ? HTP_MM_KERNEL_HVX_QUANT_BLOCK : HTP_MM_KERNEL_HVX_QUANT_ROW;
        kp_sep.n_hmx             = 0;
        kp_sep.n_hvx             = (uint8_t) nhvx;
        kp_sep.n_weights         = 1;
        kp_sep.n_prefetch        = (uint8_t) cases[ci].n_prefetch;
        kp_sep.tile_size         = (int32_t) htp_tensor_get_tile_size(wt);
        kp_sep.aligned_tile_size = (int32_t) htp_tensor_get_tile_padded_size(wt);
        kp_sep.act_row_size      = (int32_t) htp_mm_tiled_act_row_size(wt, K);
        kp_sep.div_ne1           = init_fastdiv_values(1u);
        kp_sep.slab_n_slots      = n_slots;
        kp_sep.slab_n_local0     = per;
        kp_sep.slab_n_local0_1   = inact;
        kp_sep.slab_n_weights    = K_chunks;

        memset(ref_a, 0x3C, dst_bytes);
        memset(ref_b, 0x3C, dst_bytes);
        memset(opt_a, 0x3C, dst_bytes);
        memset(opt_b, 0x3C, dst_bytes);

        // --- BEFORE: 2x separate HTP_OP_MUL_MAT_ID_SLAB_N ---
        init_sim_ctx(&ctx, &main_dma, nhvx);
        struct htp_ops_context octx_a;
        htp_ops_context_reset(&octx_a, &ctx);
        octx_a.op = HTP_OP_MUL_MAT_ID_SLAB_N;
        octx_a.op_params[0] = cases[ci].with_skip ? 1 : 0;
        octx_a.src[0] = &ta_w[0]; octx_a.src[1] = &t_act; octx_a.src[2] = &t_ids;
        for (uint32_t c = 1; c < K_chunks; ++c) octx_a.src[2u + c] = &ta_w[c];
        octx_a.dsts[0] = &t_ref_a;
        memcpy(octx_a.kernel_params, &kp_sep, sizeof(kp_sep));

        struct htp_ops_context octx_b = octx_a;
        octx_b.src[0] = &tb_w[0];
        for (uint32_t c = 1; c < K_chunks; ++c) octx_b.src[2u + c] = &tb_w[c];
        octx_b.dsts[0] = &t_ref_b;

        g_wq_calls = 0; g_wq_max_worker_cyc = 0; g_wq_sum_worker_cyc = 0;
        const uint64_t t0_sep = read_pcycles();
        const int rc_a = g_run_slab_n(&octx_a);
        const int rc_b = g_run_slab_n(&octx_b);
        const uint64_t tot_sep  = read_pcycles() - t0_sep;
        const uint64_t crit_sep = (tot_sep - g_wq_sum_worker_cyc) + g_wq_max_worker_cyc;
        const uint32_t wq_sep   = g_wq_calls;

        // --- AFTER: 1x fused colocated HTP_OP_MUL_MAT_ID_SLAB_NX ---
        struct htp_mm_kernel_params kp_nx = kp_sep;
        kp_nx.n_weights       = 2;
        kp_nx.slab_n_local0   = inact;
        kp_nx.slab_n_local0_1 = inact;

        init_sim_ctx(&ctx, &main_dma, nhvx);
        struct htp_ops_context octx_nx;
        htp_ops_context_reset(&octx_nx, &ctx);
        octx_nx.op = HTP_OP_MUL_MAT_ID_SLAB_NX;
        octx_nx.op_params[0] = cases[ci].with_skip ? 1 : 0;
        for (uint32_t c = 0; c < K_chunks; ++c) octx_nx.op_params[4u + c] = deltas[c];
        octx_nx.op_params[15] = HTP_MM_VARIANT_SLAB_NX_COLOCATED;
        octx_nx.src[0] = &ta_w[0]; octx_nx.src[1] = &t_act; octx_nx.src[2] = &t_ids;
        for (uint32_t c = 1; c < K_chunks; ++c) octx_nx.src[2u + c] = &ta_w[c];
        octx_nx.dsts[0] = &t_opt_a; octx_nx.dsts[1] = &t_opt_b;
        memcpy(octx_nx.kernel_params, &kp_nx, sizeof(kp_nx));

        g_wq_calls = 0; g_wq_max_worker_cyc = 0; g_wq_sum_worker_cyc = 0;
        const uint64_t t0_nx = read_pcycles();
        const int rc_nx = g_run_nx(&octx_nx);
        const uint64_t tot_nx  = read_pcycles() - t0_nx;
        const uint64_t crit_nx = (tot_nx - g_wq_sum_worker_cyc) + g_wq_max_worker_cyc;
        const uint32_t wq_nx   = g_wq_calls;

        // Verify read-only weights were never corrupted (guards against VTCM/heap overlap).
        for (uint32_t c = 0; c < K_chunks; ++c) {
            if (!(inact & (1u << c))) {
                const uint32_t crc_now = xor_checksum((const void *) (uintptr_t) ta_w[c].data, exp_bytes) ^
                                         xor_checksum((const void *) (uintptr_t) tb_w[c].data, exp_bytes);
                CHECK(crc_now == w_crc[c], "case 1.%u chunk %u weight integrity", (unsigned) ci, (unsigned) c);
            }
        }

        const int d0  = memcmp(ref_a, opt_a, dst_elems * sizeof(float)) != 0;
        const int d1  = memcmp(ref_b, opt_b, dst_elems * sizeof(float)) != 0;
        const int bad = count_bad_f32(opt_a, dst_elems) + count_bad_f32(opt_b, dst_elems);
        const double sp_crit = (crit_nx > 0) ? ((double) crit_sep / (double) crit_nx) : 0.0;
        const double sp_tot  = (tot_nx  > 0) ? ((double) tot_sep  / (double) tot_nx)  : 0.0;

        printf("  [1.%02u] %-34s: rc=(%d,%d->%d) diff=(%d,%d) bad=%d wq=%u->%u crit=%llu->%llu (%.3fx) tot=%.3fx\n",
               (unsigned) ci, cases[ci].name, rc_a, rc_b, rc_nx, d0, d1, bad,
               (unsigned) wq_sep, (unsigned) wq_nx,
               (unsigned long long) crit_sep, (unsigned long long) crit_nx, sp_crit, sp_tot);

        CHECK(rc_a == HTP_STATUS_OK && rc_b == HTP_STATUS_OK && rc_nx == HTP_STATUS_OK,
              "case 1.%u status", (unsigned) ci);
        CHECK(d0 == 0 && d1 == 0, "case 1.%u bit-exact 0-ULP parity", (unsigned) ci);
        CHECK(bad == 0, "case 1.%u no NaN/Inf", (unsigned) ci);
        CHECK(wq_nx * 2u == wq_sep, "case 1.%u halved work_queue_run calls (%u vs %u)",
              (unsigned) ci, (unsigned) wq_nx, (unsigned) wq_sep);

        free(act); free(ids); free(ref_a); free(ref_b); free(opt_a); free(opt_b);
        for (uint32_t c = 0; c < K_chunks; ++c) free(chunk_bufs[c]);
    }
}

// ============================================================================
// [2] HMX K=8 SLAB_N x2 vs Colocated SLAB_NX (B=64, Q2_K & Q4_0)
// ============================================================================
static void test_hmx_colocated_slab_nx(void) {
    printf("\n=== [2] HMX 2x MUL_MAT_ID_SLAB_N(K=8) vs 1x Colocated SLAB_NX(K=8, N=2) ===\n");
    struct {
        const char        * name;
        enum htp_data_type  wtype;
        uint32_t            K;
        uint32_t            N;
        uint32_t            B;
        uint32_t            inactive_mask;
    } cases[] = {
        { "HMX Q2_K B=64 K=8", HTP_TYPE_Q2_K, 512u, 256u, 64u, 0xC0u },
        { "HMX Q4_0 B=64 K=8", HTP_TYPE_Q4_0, 512u, 256u, 64u, 0x80u },
    };

    const uint32_t K_chunks = 8u;
    const uint32_t per      = 1u;
    const uint32_t n_slots  = K_chunks * per;
    const uint32_t n_used   = 4u;
    const uint32_t n_hvx    = (uint32_t) HTP_MAX_NHVX;
    static dma_queue main_dma;
    static struct htp_context ctx;

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const enum htp_data_type wt = cases[ci].wtype;
        const uint32_t K = cases[ci].K;
        const uint32_t N = cases[ci].N;
        const uint32_t B = cases[ci].B;
        const uint32_t inact = cases[ci].inactive_mask;

        const size_t slab_bytes = ((size_t) K / htp_tensor_get_tile_k(wt)) * htp_tensor_get_tile_size(wt);
        const size_t exp_bytes  = ((size_t) N / 32u) * slab_bytes;
        const size_t wstride    = slab_bytes / 32u;
        const size_t fam_chunk_bytes = hex_round_up((size_t) per * exp_bytes, 128u);

        uint8_t * chunk_bufs[8] = {0};
        struct htp_tensor ta_w[8];
        struct htp_tensor tb_w[8];
        int32_t deltas[8] = {0};

        for (uint32_t c = 0; c < K_chunks; ++c) {
            if (inact & (1u << c)) {
                ta_w[c] = ta_w[0];
                tb_w[c] = tb_w[0];
                deltas[c] = 0;
                continue;
            }
            chunk_bufs[c] = (uint8_t *) aligned_alloc(128, 2u * fam_chunk_bytes + 256u);
            CHECK(chunk_bufs[c] != NULL, "alloc HMX chunk %u", (unsigned) c);
            uint8_t * ptr_a = chunk_bufs[c];
            uint8_t * ptr_b = chunk_bufs[c] + fam_chunk_bytes + 256u;
            fill_tiled_weights(ptr_a, wt, false, K, N, per, 0x33001u + (uint32_t) ci * 41u + c * 7u);
            fill_tiled_weights(ptr_b, wt, false, K, N, per, 0x44002u + (uint32_t) ci * 43u + c * 11u);
            deltas[c] = (int32_t) ((intptr_t) ptr_b - (intptr_t) ptr_a);

            ta_w[c] = (struct htp_tensor) {
                .data = (dma_addr_t) (uintptr_t) ptr_a,
                .size = (uint32_t) ((size_t) per * exp_bytes),
                .flags = HTP_TENSOR_TILED, .type = wt,
                .ne = { K, N, per, 1u },
                .nb = { 1u, (uint32_t) wstride, (uint32_t) exp_bytes, (uint32_t) ((size_t) per * exp_bytes) }
            };
            tb_w[c] = ta_w[c];
            tb_w[c].data = (dma_addr_t) (uintptr_t) ptr_b;
        }

        const size_t dst_elems = (size_t) B * n_used * N;
        const size_t dst_bytes = hex_round_up(dst_elems * sizeof(float), 128u);
        float   * act   = (float *)   aligned_alloc(128, hex_round_up((size_t) B * K * sizeof(float), 128u));
        int32_t * ids   = (int32_t *) aligned_alloc(128, hex_round_up((size_t) B * n_used * sizeof(int32_t), 128u));
        float   * ref_a = (float *)   aligned_alloc(128, dst_bytes);
        float   * ref_b = (float *)   aligned_alloc(128, dst_bytes);
        float   * opt_a = (float *)   aligned_alloc(128, dst_bytes);
        float   * opt_b = (float *)   aligned_alloc(128, dst_bytes);
        CHECK(act && ids && ref_a && ref_b && opt_a && opt_b, "alloc HMX io");

        for (uint32_t t = 0; t < B; ++t) {
            for (uint32_t k = 0; k < K; ++k) {
                act[(size_t) t * K + k] = ((int32_t) ((k * 11u + t * 5u) % 37u) - 18) * 0.03125f;
            }
            uint32_t active_cnt = 0;
            for (uint32_t c = 0; c < K_chunks && active_cnt < n_used; ++c) {
                if (!(inact & (1u << c))) {
                    ids[t * n_used + active_cnt++] = (int32_t) c;
                }
            }
        }

        struct htp_tensor t_act = {
            .data = (dma_addr_t) (uintptr_t) act, .size = (uint32_t) (B * K * sizeof(float)),
            .type = HTP_TYPE_F32, .ne = { K, 1u, B, 1u },
            .nb = { 4u, K * 4u, K * 4u, B * K * 4u }
        };
        struct htp_tensor t_ids = {
            .data = (dma_addr_t) (uintptr_t) ids, .size = (uint32_t) (B * n_used * sizeof(int32_t)),
            .type = HTP_TYPE_I32, .ne = { n_used, B, 1u, 1u },
            .nb = { 4u, n_used * 4u, B * n_used * 4u, 0u }
        };
        struct htp_tensor t_ref_a = {
            .data = (dma_addr_t) (uintptr_t) ref_a, .size = (uint32_t) (dst_elems * sizeof(float)),
            .type = HTP_TYPE_F32, .ne = { N, n_used, B, 1u },
            .nb = { 4u, N * 4u, n_used * N * 4u, 0u }
        };
        struct htp_tensor t_ref_b = t_ref_a; t_ref_b.data = (dma_addr_t) (uintptr_t) ref_b;
        struct htp_tensor t_opt_a = t_ref_a; t_opt_a.data = (dma_addr_t) (uintptr_t) opt_a;
        struct htp_tensor t_opt_b = t_ref_a; t_opt_b.data = (dma_addr_t) (uintptr_t) opt_b;

        struct htp_mm_kernel_params kp;
        memset(&kp, 0, sizeof(kp));
        kp.kernel_type       = HTP_MM_KERNEL_HMX_2D;
        kp.pipeline          = 1;
        kp.n_hmx             = 1;
        kp.n_hvx             = n_hvx;
        kp.n_act_hvx         = 1;
        kp.n_weights         = 1;
        kp.tile_size         = (int32_t) htp_tensor_get_tile_size(wt);
        kp.aligned_tile_size = (int32_t) htp_tensor_get_tile_padded_size(wt);
        kp.div_ne1           = init_fastdiv_values(1u);
        kp.slab_n_slots      = n_slots;
        kp.slab_n_local0     = per;
        kp.slab_n_local0_1   = inact;
        kp.slab_n_weights    = K_chunks;

        memset(ref_a, 0, dst_bytes);
        memset(ref_b, 0, dst_bytes);
        memset(opt_a, 0, dst_bytes);
        memset(opt_b, 0, dst_bytes);

        init_sim_ctx(&ctx, &main_dma, n_hvx);
        struct htp_ops_context octx_a;
        htp_ops_context_reset(&octx_a, &ctx);
        octx_a.op = HTP_OP_MUL_MAT_ID_SLAB_N;
        octx_a.src[0] = &ta_w[0]; octx_a.src[1] = &t_act; octx_a.src[2] = &t_ids;
        for (uint32_t c = 1; c < K_chunks; ++c) octx_a.src[2u + c] = &ta_w[c];
        octx_a.dsts[0] = &t_ref_a;
        memcpy(octx_a.kernel_params, &kp, sizeof(kp));

        struct htp_ops_context octx_b = octx_a;
        octx_b.src[0] = &tb_w[0];
        for (uint32_t c = 1; c < K_chunks; ++c) octx_b.src[2u + c] = &tb_w[c];
        octx_b.dsts[0] = &t_ref_b;

        g_wq_calls = 0; g_wq_max_worker_cyc = 0; g_wq_sum_worker_cyc = 0;
        const uint64_t t0_sep = read_pcycles();
        const int rc_a = g_run_slab_n(&octx_a);
        const int rc_b = g_run_slab_n(&octx_b);
        const uint64_t tot_sep  = read_pcycles() - t0_sep;
        const uint64_t crit_sep = (tot_sep - g_wq_sum_worker_cyc) + g_wq_max_worker_cyc;
        const uint32_t wq_sep   = g_wq_calls;

        struct htp_mm_kernel_params kp_nx = kp;
        kp_nx.n_weights       = 2;
        kp_nx.slab_n_local0   = inact;
        kp_nx.slab_n_local0_1 = inact;

        init_sim_ctx(&ctx, &main_dma, n_hvx);
        struct htp_ops_context octx_nx;
        htp_ops_context_reset(&octx_nx, &ctx);
        octx_nx.op = HTP_OP_MUL_MAT_ID_SLAB_NX;
        for (uint32_t c = 0; c < K_chunks; ++c) octx_nx.op_params[4u + c] = deltas[c];
        octx_nx.op_params[15] = HTP_MM_VARIANT_SLAB_NX_COLOCATED;
        octx_nx.src[0] = &ta_w[0]; octx_nx.src[1] = &t_act; octx_nx.src[2] = &t_ids;
        for (uint32_t c = 1; c < K_chunks; ++c) octx_nx.src[2u + c] = &ta_w[c];
        octx_nx.dsts[0] = &t_opt_a; octx_nx.dsts[1] = &t_opt_b;
        memcpy(octx_nx.kernel_params, &kp_nx, sizeof(kp_nx));

        g_wq_calls = 0; g_wq_max_worker_cyc = 0; g_wq_sum_worker_cyc = 0;
        const uint64_t t0_nx = read_pcycles();
        const int rc_nx = g_run_nx(&octx_nx);
        const uint64_t tot_nx  = read_pcycles() - t0_nx;
        const uint64_t crit_nx = (tot_nx - g_wq_sum_worker_cyc) + g_wq_max_worker_cyc;
        const uint32_t wq_nx   = g_wq_calls;

        const int d0  = memcmp(ref_a, opt_a, dst_elems * sizeof(float)) != 0;
        const int d1  = memcmp(ref_b, opt_b, dst_elems * sizeof(float)) != 0;
        const int bad = count_bad_f32(opt_a, dst_elems) + count_bad_f32(opt_b, dst_elems);
        const double sp_crit = (crit_nx > 0) ? ((double) crit_sep / (double) crit_nx) : 0.0;

        printf("  [2.%u] %-24s: rc=(%d,%d->%d) diff=(%d,%d) bad=%d wq=%u->%u crit=%llu->%llu (%.3fx)\n",
               (unsigned) ci, cases[ci].name, rc_a, rc_b, rc_nx, d0, d1, bad,
               (unsigned) wq_sep, (unsigned) wq_nx,
               (unsigned long long) crit_sep, (unsigned long long) crit_nx, sp_crit);

        CHECK(rc_a == HTP_STATUS_OK && rc_b == HTP_STATUS_OK && rc_nx == HTP_STATUS_OK,
              "HMX case 2.%u status", (unsigned) ci);
        CHECK(d0 == 0 && d1 == 0, "HMX case 2.%u bit-exact parity", (unsigned) ci);
        CHECK(bad == 0, "HMX case 2.%u no NaN/Inf", (unsigned) ci);
        CHECK(wq_nx < wq_sep, "HMX case 2.%u reduced work_queue_run calls (%u vs %u)",
              (unsigned) ci, (unsigned) wq_nx, (unsigned) wq_sep);

        free(act); free(ids); free(ref_a); free(ref_b); free(opt_a); free(opt_b);
        for (uint32_t c = 0; c < K_chunks; ++c) free(chunk_bufs[c]);
    }
}

// ============================================================================
// [3] DSP Fail-Closed Validation Tests
// ============================================================================
static void test_dsp_validation_guards(void) {
    printf("\n=== [3] DSP Fail-Closed Validation Guards ===\n");
    static dma_queue main_dma;
    static struct htp_context ctx;
    init_sim_ctx(&ctx, &main_dma, 6u);

    uint8_t dummy_w[4096] __attribute__((aligned(128))) = {0};
    float   dummy_a[512]  __attribute__((aligned(128))) = {0};
    int32_t dummy_i[8]    __attribute__((aligned(128))) = {0, 1, 2, 3, 4, 5, 6, 7};
    float   dummy_d[512]  __attribute__((aligned(128))) = {0};

    struct htp_tensor tw = { .data = (dma_addr_t) (uintptr_t) dummy_w, .size = sizeof(dummy_w),
                             .flags = HTP_TENSOR_TILED, .type = HTP_TYPE_Q4_0,
                             .ne = { 256u, 32u, 1u, 1u }, .nb = { 1u, 144u, 4608u, 4608u } };
    struct htp_tensor ta = { .data = (dma_addr_t) (uintptr_t) dummy_a, .size = 256u * 4u,
                             .type = HTP_TYPE_F32, .ne = { 256u, 1u, 1u, 1u }, .nb = { 4u, 1024u, 1024u, 1024u } };
    struct htp_tensor ti = { .data = (dma_addr_t) (uintptr_t) dummy_i, .size = 32u,
                             .type = HTP_TYPE_I32, .ne = { 8u, 1u, 1u, 1u }, .nb = { 4u, 32u, 32u, 32u } };
    struct htp_tensor td = { .data = (dma_addr_t) (uintptr_t) dummy_d, .size = 32u * 8u * 4u,
                             .type = HTP_TYPE_F32, .ne = { 32u, 8u, 1u, 1u }, .nb = { 4u, 128u, 1024u, 0u } };

    struct htp_mm_kernel_params kp;
    memset(&kp, 0, sizeof(kp));
    kp.kernel_type    = HTP_MM_KERNEL_HVX_QUANT_BLOCK;
    kp.n_hvx          = 6;
    kp.n_weights      = 2;
    kp.n_prefetch     = 2;
    kp.slab_n_slots   = 8;
    kp.slab_n_weights = 8;

    struct htp_ops_context octx;
    htp_ops_context_reset(&octx, &ctx);
    octx.op = HTP_OP_MUL_MAT_ID_SLAB_NX;
    octx.op_params[15] = HTP_MM_VARIANT_SLAB_NX_COLOCATED;
    octx.src[0] = &tw; octx.src[1] = &ta; octx.src[2] = &ti;
    for (uint32_t c = 1; c < 8u; ++c) octx.src[2u + c] = &tw;
    octx.dsts[0] = &td; octx.dsts[1] = &td;

    kp.slab_n_local0 = 0x80u; kp.slab_n_local0_1 = 0x40u;
    memcpy(octx.kernel_params, &kp, sizeof(kp));
    CHECK(g_run_nx(&octx) == HTP_STATUS_INVAL_PARAMS, "3a mismatched inactive mask rejected");

    kp.slab_n_local0 = 0x80u; kp.slab_n_local0_1 = 0x80u;
    memcpy(octx.kernel_params, &kp, sizeof(kp));
    CHECK(g_run_nx(&octx) == HTP_STATUS_INVAL_PARAMS, "3b active id hitting inactive chunk rejected");

    kp.slab_n_local0 = 0u; kp.slab_n_local0_1 = 0u;
    struct htp_tensor tw_low = tw;
    tw_low.data = 1024u;
    octx.src[0] = &tw_low;
    octx.op_params[4] = -1024;
    memcpy(octx.kernel_params, &kp, sizeof(kp));
    CHECK(g_run_nx(&octx) == HTP_STATUS_INVAL_PARAMS, "3c delta underflow to zero rejected");

    octx.src[0] = &tw;
    octx.op_params[4] = 0;
    octx.op_params[15] = 99;
    CHECK(g_run_nx(&octx) == HTP_STATUS_NO_SUPPORT, "3d unknown variant rejected");

    octx.op = HTP_OP_MUL_MAT_ID_NX;
    octx.op_params[15] = HTP_MM_VARIANT_SLAB_NX_COLOCATED;
    CHECK(g_run_nx(&octx) == HTP_STATUS_NO_SUPPORT, "3e colocated on plain MUL_MAT_ID_NX rejected");
    printf("  5/5 fail-closed DSP guards verified.\n");
}

int main(void) {
    test_hvx_colocated_slab_nx();
    test_hmx_colocated_slab_nx();
    test_dsp_validation_guards();
    if (g_failures != 0) {
        printf("\nFAIL: test-slab-nx-colocated-sim (%d failures)\n", g_failures);
        return 1;
    }
    printf("\nPASS: test-slab-nx-colocated-sim\n");
    return 0;
}
