// Hexagon simulator (-O3) end-to-end parity + parallel critical-path cycle benchmark for:
//   BEFORE (origin/dev K=8):
//     op0: MUL_MAT_ID_SLAB_NX(K=8, colocated) -> up, gate (DDR)
//     op1: GLU_SWIGLU(gate, up)               -> swiglu_out (DDR)
//     op2: MUL_MAT_ID_SLAB_N(K=8, down)       -> down (DDR)
//   AFTER (K=8 SWIGLU+SLAB_N colocated + inter-op VTCM pin):
//     op0: MUL_MAT_ID_SLAB_NX(K=8, colocated) -> up, gate (pinned top-of-VTCM via htp-vtcm-pin.h)
//     op1: MUL_MAT_ID_SLAB_N(K=8, HTP_MM_VARIANT_SWIGLU_MMID_COLOCATED)
//          -> reads up+gate directly from VTCM (zero-DMA fast path when both pinned) -> down (DDR)
//
// Also verifies:
//   - Fused DDR (unpinned) & partial 1-slot VTCM pin (MiniCPM5 B=6 on 4 MiB VTCM) parity
//   - gallocr down-over-gate/up DDR aliasing safe VTCM pinning
//   - DSP fail-closed validation guards (colocated SWIGLU+SLAB_N + PR #399 P2 VA-cap guard)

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
#include "htp-vtcm-pin.h"

extern int op_glu(struct htp_ops_context * octx);

static inline uint64_t read_pcycles(void) {
    return hexagon_sim_read_pcycles();
}

static uint32_t g_wq_calls          = 0;
static uint64_t g_dma_bytes_total   = 0;
static uint32_t g_dma_pushes_total  = 0;
static uint64_t g_wq_max_worker_cyc = 0;
static uint64_t g_wq_sum_worker_cyc = 0;

void sim_dma_record(size_t bytes) {
    g_dma_bytes_total += (uint64_t) bytes;
    g_dma_pushes_total++;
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
    uint64_t max_w = 0;
    uint64_t sum_w = 0;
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
    }
    g_wq_max_worker_cyc += max_w;
    g_wq_sum_worker_cyc += sum_w;
    return true;
}

static void sim_core_dot_chunk_fp16(
        __fp16 * restrict output, const __fp16 * restrict activation,
        const __fp16 * restrict weight, const __fp16 * restrict scales,
        uint32_t n_row_tiles, uint32_t n_col_tiles, uint32_t n_dot_tiles) {
    (void) output; (void) activation; (void) weight; (void) scales;
    (void) n_row_tiles; (void) n_col_tiles; (void) n_dot_tiles;
}
bool hmx_queue_push(hmx_queue_t q, struct hmx_queue_desc d) { (void) q; (void) d; return true; }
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
        if ((h[i] & 0x7C00u) >= 0x3400u) {
            h[i] = (uint16_t) ((h[i] & 0x83FFu) | 0x2400u);
        }
    }
    if (!compact && wtype == HTP_TYPE_Q4_0) {
        const size_t tsz = htp_tensor_get_tile_size(wtype);
        const size_t n_tiles = total / tsz;
        for (size_t t = 0; t < n_tiles; ++t) {
            uint16_t * th = (uint16_t *) (dst + t * tsz);
            for (size_t i = 0; i < 32u && i * 2u < tsz; ++i) {
                th[i] = (uint16_t) (0x2800u | (xorshift32(&s) & 0x03FFu));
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

static uint32_t max_ulp_diff_f32(const float * a, const float * b, size_t n, float * max_abs_out, float * max_nrel_out) {
    uint32_t max_ulp = 0u;
    float max_abs = 0.0f;
    float max_mag = 1.0f;
    for (size_t i = 0; i < n; ++i) {
        float mag = fabsf(a[i]);
        if (mag > max_mag) max_mag = mag;
        uint32_t ua = 0, ub = 0;
        memcpy(&ua, &a[i], 4);
        memcpy(&ub, &b[i], 4);
        if (ua == ub) continue;
        float diff = fabsf(a[i] - b[i]);
        if (diff > max_abs) max_abs = diff;
        if ((ua & 0x7fffffffu) == 0u && (ub & 0x7fffffffu) == 0u) continue;
        int32_t ia = (ua & 0x80000000u) ? (int32_t) (0x80000000u - ua) : (int32_t) ua;
        int32_t ib = (ub & 0x80000000u) ? (int32_t) (0x80000000u - ub) : (int32_t) ub;
        uint32_t ulp = (ia >= ib) ? (uint32_t) (ia - ib) : (uint32_t) (ib - ia);
        if (ulp > max_ulp) max_ulp = ulp;
    }
    if (max_abs_out)  *max_abs_out  = max_abs;
    if (max_nrel_out) *max_nrel_out = max_abs / max_mag;
    return max_ulp;
}

static uint8_t g_vtcm[8u * 1024u * 1024u] __attribute__((aligned(4096)));
static uint8_t g_ddr_spad[64u * 1024u]    __attribute__((aligned(128)));
static uint8_t g_q2k_cache[32u * 1024u]   __attribute__((aligned(128)));

static void init_sim_ctx(struct htp_context * ctx, dma_queue * main_dma, uint32_t n_hvx, size_t vtcm_bytes) {
    memset(ctx, 0, sizeof(*ctx));
    main_dma->head = 0; main_dma->tail = 0;
    main_dma->mid_drains = 0; main_dma->push_cnt = 0;
    ctx->vtcm_base          = g_vtcm;
    ctx->vtcm_size          = vtcm_bytes;
    ctx->vtcm_total_size    = vtcm_bytes;
    ctx->n_hvx              = (int) n_hvx;
    ctx->n_hvx_div          = init_fastdiv_values(n_hvx);
    ctx->dma[0]             = main_dma;
    ctx->ddr_spad_base      = g_ddr_spad;
    ctx->ddr_spad_size      = sizeof(g_ddr_spad);
    ctx->q2k_act_cache      = g_q2k_cache;
    ctx->q2k_act_cache_size = sizeof(g_q2k_cache);
}

typedef int (*op_fn_t)(struct htp_ops_context *);
static volatile op_fn_t g_run_nx     = op_matmul_id_nx;
static volatile op_fn_t g_run_glu    = op_glu;
static volatile op_fn_t g_run_slab_n = op_matmul_id_slab_n;

static void test_k8_swiglu_chain_and_vtcm_pin(void) {
    const size_t sim_vtcm = (__HVX_ARCH__ <= 79) ? (4u * 1024u * 1024u) : (8u * 1024u * 1024u);
    const uint32_t arch_nhvx = (__HVX_ARCH__ <= 79) ? 6u : 8u;

    printf("\n=== [1] K=8 Chain: (SLAB_NX -> GLU_SWIGLU -> SLAB_N) vs (SLAB_NX -> SWIGLU+SLAB_N_COLOC + VTCM Pin) ===\n");
    printf("  arch=v%d nhvx=%u vtcm=%zu MiB\n", __HVX_ARCH__, (unsigned) arch_nhvx, sim_vtcm / (1024u * 1024u));

    struct {
        const char        * name;
        enum htp_data_type  wtype;
        bool                compact;
        uint32_t            K_embd;
        uint32_t            N_ff;
        uint32_t            B;
        uint32_t            n_prefetch;
        uint32_t            inactive_mask;
        bool                with_skip;
    } cases[] = {
        // Qwen4-35B-A3B (K=2048, N=512, top_k=8, K_chunks=8)
        { "Qwen4 Q2_K         B=1", HTP_TYPE_Q2_K, false, 2048u, 512u, 1u, 8u, 0x00u, false },
        { "Qwen4 Q2_K         B=6", HTP_TYPE_Q2_K, false, 2048u, 512u, 6u, 8u, 0xC0u, true  },
        { "Qwen4 Q3_K         B=1", HTP_TYPE_Q3_K, false, 2048u, 512u, 1u, 8u, 0xC0u, false },
        { "Qwen4 Q3_K         B=6", HTP_TYPE_Q3_K, false, 2048u, 512u, 6u, 8u, 0xC0u, true  },
        { "Qwen4 Q4_0         B=1", HTP_TYPE_Q4_0, false, 2048u, 512u, 1u, 8u, 0x00u, false },
        { "Qwen4 Q4_0         B=6", HTP_TYPE_Q4_0, false, 2048u, 512u, 6u, 8u, 0x80u, true  },
        // MiniCPM5-15B-A2.5B (K=2560, N=768, top_k=8, K_chunks=8)
        { "MiniCPM5 Q3_K      B=1", HTP_TYPE_Q3_K, false, 2560u, 768u, 1u, 4u, 0xC0u, false },
        { "MiniCPM5 Q3_K      B=6", HTP_TYPE_Q3_K, false, 2560u, 768u, 6u, 4u, 0xC0u, true  },
        { "MiniCPM5 Q3_K_CMP  B=1", HTP_TYPE_Q3_K, true,  2560u, 768u, 1u, 4u, 0xC0u, false },
        { "MiniCPM5 Q3_K_CMP  B=6", HTP_TYPE_Q3_K, true,  2560u, 768u, 6u, 4u, 0xC0u, true  },
    };

    const uint32_t K_chunks = 8u;
    const uint32_t per      = 1u;
    const uint32_t n_slots  = K_chunks * per;
    const uint32_t n_used   = 8u;
    static dma_queue main_dma;
    static struct htp_context ctx;

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const enum htp_data_type wt = cases[ci].wtype;
        const bool compact   = cases[ci].compact;
        const uint32_t K_emb = cases[ci].K_embd;
        const uint32_t N_ff  = cases[ci].N_ff;
        const uint32_t B     = cases[ci].B;
        const uint32_t inact = cases[ci].inactive_mask;
        const uint32_t nhvx  = arch_nhvx;
        const uint32_t tflags = HTP_TENSOR_TILED | (compact ? HTP_TENSOR_Q3K_COMPACT : 0u);

        // Allocate up+gate colocated chunks (K=K_emb, N=N_ff) and down chunks (K=N_ff, N=K_emb)
        const size_t gu_slab_bytes = compact
            ? htp_q3k_compact_slab_size(K_emb)
            : ((size_t) K_emb / htp_tensor_get_tile_k(wt)) * htp_tensor_get_tile_size(wt);
        const size_t gu_exp_bytes  = ((size_t) N_ff / 32u) * gu_slab_bytes;
        const size_t gu_wstride    = gu_slab_bytes / 32u;
        const size_t gu_chunk_sz   = hex_round_up((size_t) per * gu_exp_bytes, 128u);

        const size_t dn_slab_bytes = compact
            ? htp_q3k_compact_slab_size(N_ff)
            : ((size_t) N_ff / htp_tensor_get_tile_k(wt)) * htp_tensor_get_tile_size(wt);
        const size_t dn_exp_bytes  = ((size_t) K_emb / 32u) * dn_slab_bytes;
        const size_t dn_wstride    = dn_slab_bytes / 32u;
        const size_t dn_chunk_sz   = hex_round_up((size_t) per * dn_exp_bytes, 128u);

        uint8_t * gu_bufs[8] = {0};
        uint8_t * dn_bufs[8] = {0};
        struct htp_tensor t_up_w[8], t_dn_w[8];
        int32_t gu_deltas[8] = {0};

        for (uint32_t c = 0; c < K_chunks; ++c) {
            if (inact & (1u << c)) {
                t_up_w[c] = t_up_w[0];
                t_dn_w[c] = t_dn_w[0];
                gu_deltas[c] = 0;
                continue;
            }
            gu_bufs[c] = (uint8_t *) aligned_alloc(128, 2u * gu_chunk_sz + 256u);
            dn_bufs[c] = (uint8_t *) aligned_alloc(128, dn_chunk_sz);
            CHECK(gu_bufs[c] && dn_bufs[c], "alloc weights case %u chunk %u", (unsigned) ci, (unsigned) c);
            uint8_t * p_up_w   = gu_bufs[c];
            uint8_t * p_gate_w = gu_bufs[c] + gu_chunk_sz + 128u;
            fill_tiled_weights(p_up_w,   wt, compact, K_emb, N_ff, per, 0x101u + (uint32_t) ci * 31u + c * 7u);
            fill_tiled_weights(p_gate_w, wt, compact, K_emb, N_ff, per, 0x202u + (uint32_t) ci * 37u + c * 11u);
            fill_tiled_weights(dn_bufs[c], wt, compact, N_ff, K_emb, per, 0x303u + (uint32_t) ci * 41u + c * 13u);
            gu_deltas[c] = (int32_t) ((intptr_t) p_gate_w - (intptr_t) p_up_w);

            t_up_w[c] = (struct htp_tensor) {
                .data = (dma_addr_t) (uintptr_t) p_up_w, .size = (uint32_t) (per * gu_exp_bytes),
                .flags = tflags | HTP_TENSOR_WEIGHT, .type = wt,
                .ne = { K_emb, N_ff, per, 1u },
                .nb = { 1u, (uint32_t) gu_wstride, (uint32_t) gu_exp_bytes, (uint32_t) (per * gu_exp_bytes) }
            };
            t_dn_w[c] = (struct htp_tensor) {
                .data = (dma_addr_t) (uintptr_t) dn_bufs[c], .size = (uint32_t) (per * dn_exp_bytes),
                .flags = tflags | HTP_TENSOR_WEIGHT, .type = wt,
                .ne = { N_ff, K_emb, per, 1u },
                .nb = { 1u, (uint32_t) dn_wstride, (uint32_t) dn_exp_bytes, (uint32_t) (per * dn_exp_bytes) }
            };
        }

        const size_t x_bytes    = hex_round_up((size_t) B * K_emb * sizeof(float), 256u);
        const size_t mid_elems  = (size_t) B * n_used * N_ff;
        const size_t mid_bytes  = hex_round_up(mid_elems * sizeof(float), 256u);
        const size_t out_elems  = (size_t) B * n_used * K_emb;
        const size_t out_bytes  = hex_round_up(out_elems * sizeof(float), 256u);
        const size_t ids_bytes  = hex_round_up((size_t) B * n_used * sizeof(int32_t), 128u);

        // Allocate up & gate inside one shared scratch buffer (exactly like ggml_gallocr!)
        uint8_t * scratch = (uint8_t *) aligned_alloc(256, 3u * mid_bytes + 4096u);
        float   * x_in    = (float *)   aligned_alloc(256, x_bytes);
        int32_t * ids     = (int32_t *) aligned_alloc(128, ids_bytes);
        float   * ref_dn  = (float *)   aligned_alloc(256, out_bytes);
        float   * ddr_dn  = (float *)   aligned_alloc(256, out_bytes);
        float   * pin_dn  = (float *)   aligned_alloc(256, out_bytes);
        CHECK(scratch && x_in && ids && ref_dn && ddr_dn && pin_dn, "alloc io case %u", (unsigned) ci);

        float * up_buf   = (float *) scratch;
        float * gate_buf = (float *) (scratch + mid_bytes + 256u);
        float * glu_buf  = (float *) (scratch + 2u * mid_bytes + 512u);

        for (uint32_t t = 0; t < B; ++t) {
            for (uint32_t k = 0; k < K_emb; ++k) {
                x_in[(size_t) t * K_emb + k] = ((int32_t) ((k * 17u + t * 11u + (uint32_t) ci * 5u) % 41u) - 20) * 0.03125f;
            }
        }
        int32_t active_slots[8];
        uint32_t n_act = 0;
        for (uint32_t c = 0; c < K_chunks; ++c) {
            if (!(inact & (1u << c))) active_slots[n_act++] = (int32_t) c;
        }
        for (uint32_t t = 0; t < B; ++t) {
            for (uint32_t j = 0; j < n_used; ++j) {
                if (cases[ci].with_skip && ((t + j) % 3u == 0u)) {
                    ids[t * n_used + j] = -1;
                } else {
                    ids[t * n_used + j] = active_slots[(t * 3u + j) % n_act];
                }
            }
        }

        // Batch tensor table for htp_vtcm_pin_plan_pair:
        //  0: x_in, 1: ids, 2: up (FUSEABLE), 3: gate (FUSEABLE), 4: down,
        //  5..12: up_w[0..7], 13..20: dn_w[0..7]
        struct htp_tensor tens[21];
        memset(tens, 0, sizeof(tens));
        tens[0] = (struct htp_tensor) {
            .data = (dma_addr_t) (uintptr_t) x_in, .size = (uint32_t) (B * K_emb * sizeof(float)),
            .type = HTP_TYPE_F32, .ne = { K_emb, 1u, B, 1u },
            .nb = { 4u, K_emb * 4u, K_emb * 4u, B * K_emb * 4u }
        };
        tens[1] = (struct htp_tensor) {
            .data = (dma_addr_t) (uintptr_t) ids, .size = (uint32_t) (B * n_used * sizeof(int32_t)),
            .type = HTP_TYPE_I32, .ne = { n_used, B, 1u, 1u },
            .nb = { 4u, n_used * 4u, B * n_used * 4u, 0u }
        };
        tens[2] = (struct htp_tensor) {
            .data = (dma_addr_t) (uintptr_t) up_buf, .size = (uint32_t) (mid_elems * sizeof(float)),
            .flags = HTP_TENSOR_FUSEABLE, .type = HTP_TYPE_F32, .ne = { N_ff, n_used, B, 1u },
            .nb = { 4u, N_ff * 4u, n_used * N_ff * 4u, B * n_used * N_ff * 4u }
        };
        tens[3] = tens[2]; tens[3].data = (dma_addr_t) (uintptr_t) gate_buf;
        tens[4] = (struct htp_tensor) {
            .data = (dma_addr_t) (uintptr_t) pin_dn, .size = (uint32_t) (out_elems * sizeof(float)),
            .type = HTP_TYPE_F32, .ne = { K_emb, n_used, B, 1u },
            .nb = { 4u, K_emb * 4u, n_used * K_emb * 4u, B * n_used * K_emb * 4u }
        };
        for (uint32_t c = 0; c < K_chunks; ++c) {
            tens[5u + c]  = t_up_w[c];
            tens[13u + c] = t_dn_w[c];
        }
        struct htp_tensor t_glu = tens[2]; t_glu.data = (dma_addr_t) (uintptr_t) glu_buf; t_glu.flags = 0;
        struct htp_tensor t_ref_dn = tens[4]; t_ref_dn.data = (dma_addr_t) (uintptr_t) ref_dn;
        struct htp_tensor t_ddr_dn = tens[4]; t_ddr_dn.data = (dma_addr_t) (uintptr_t) ddr_dn;

        // Build kparams for SLAB_NX (up+gate)
        struct htp_mm_kernel_params kp_nx;
        memset(&kp_nx, 0, sizeof(kp_nx));
        kp_nx.kernel_type       = (B < nhvx) ? HTP_MM_KERNEL_HVX_QUANT_BLOCK : HTP_MM_KERNEL_HVX_QUANT_ROW;
        kp_nx.n_hmx             = 0;
        kp_nx.n_hvx             = (uint8_t) nhvx;
        kp_nx.n_weights         = 2;
        kp_nx.n_prefetch        = (uint8_t) cases[ci].n_prefetch;
        kp_nx.tile_size         = (int32_t) htp_tensor_get_tile_size(wt);
        kp_nx.aligned_tile_size = (int32_t) htp_tensor_get_tile_padded_size(wt);
        kp_nx.act_row_size      = (int32_t) htp_mm_tiled_act_row_size(wt, K_emb);
        kp_nx.div_ne1           = init_fastdiv_values(1u);
        kp_nx.slab_n_slots      = n_slots;
        kp_nx.slab_n_local0     = inact;
        kp_nx.slab_n_local0_1   = inact;
        kp_nx.slab_n_weights    = K_chunks;
        {
            struct htp_mm_hvx_vtcm_layout L;
            htp_mm_hvx_vtcm_layout_build(&L, kp_nx.kernel_type, wt, K_emb, B, nhvx,
                                         0, (size_t) gu_wstride, (size_t) kp_nx.act_row_size,
                                         0, kp_nx.n_prefetch, true, false);
            kp_nx.vtcm_size = (int32_t) L.total_bytes;
        }

        // Build kparams for GLU_SWIGLU (unfused before)
        struct htp_glu_kernel_params kp_glu;
        memset(&kp_glu, 0, sizeof(kp_glu));
        kp_glu.n_hvx            = nhvx;
        kp_glu.vtcm_row_per_hvx = 2u;
        {
            struct htp_glu_vtcm_layout GL;
            htp_glu_vtcm_layout_build(&GL, (size_t) N_ff * sizeof(float), nhvx, kp_glu.vtcm_row_per_hvx);
            kp_glu.vtcm_size = (uint32_t) GL.total_bytes;
        }

        // Build kparams for down SLAB_N (unfused & fused)
        const uint32_t down_act_nrows = B * n_used;
        struct htp_mm_kernel_params kp_dn;
        memset(&kp_dn, 0, sizeof(kp_dn));
        kp_dn.kernel_type       = (down_act_nrows < nhvx) ? HTP_MM_KERNEL_HVX_QUANT_BLOCK : HTP_MM_KERNEL_HVX_QUANT_ROW;
        kp_dn.n_hmx             = 0;
        kp_dn.n_hvx             = (uint8_t) nhvx;
        kp_dn.n_weights         = 1;
        kp_dn.n_prefetch        = (uint8_t) cases[ci].n_prefetch;
        kp_dn.tile_size         = (int32_t) htp_tensor_get_tile_size(wt);
        kp_dn.aligned_tile_size = (int32_t) htp_tensor_get_tile_padded_size(wt);
        kp_dn.act_row_size      = (int32_t) htp_mm_tiled_act_row_size(wt, N_ff);
        kp_dn.div_ne1           = init_fastdiv_values(n_used);
        kp_dn.slab_n_slots      = n_slots;
        kp_dn.slab_n_local0     = per;
        kp_dn.slab_n_local0_1   = inact;
        kp_dn.slab_n_weights    = K_chunks;
        {
            struct htp_mm_hvx_vtcm_layout L;
            htp_mm_hvx_vtcm_layout_build(&L, kp_dn.kernel_type, wt, N_ff, down_act_nrows, nhvx,
                                         0, (size_t) dn_wstride, (size_t) kp_dn.act_row_size,
                                         0, kp_dn.n_prefetch, true, false);
            const size_t stg = htp_mm_hvx_swiglu_stage_bytes(N_ff, down_act_nrows, nhvx);
            kp_dn.vtcm_size = (int32_t) (L.off_act + L.act_bytes + hex_smax(L.src0_bytes, stg));
        }

        const int64_t up_minus_gate = (int64_t) tens[2].data - (int64_t) tens[3].data;

        // ====================================================================
        // BEFORE: 3 ops — SLAB_NX(DDR) -> GLU_SWIGLU(DDR) -> SLAB_N(down, DDR)
        // ====================================================================
        memset(up_buf, 0x3C, mid_bytes);
        memset(gate_buf, 0x3C, mid_bytes);
        memset(glu_buf, 0x3C, mid_bytes);
        memset(ref_dn, 0x3C, out_bytes);

        init_sim_ctx(&ctx, &main_dma, nhvx, sim_vtcm);
        struct htp_ops_context octx_nx, octx_glu, octx_dn;
        htp_ops_context_reset(&octx_nx, &ctx);
        octx_nx.op = HTP_OP_MUL_MAT_ID_SLAB_NX;
        octx_nx.op_params[0] = cases[ci].with_skip ? 1 : 0;
        for (uint32_t c = 0; c < K_chunks; ++c) octx_nx.op_params[4u + c] = gu_deltas[c];
        octx_nx.op_params[15] = HTP_MM_VARIANT_SLAB_NX_COLOCATED;
        octx_nx.src[0] = &tens[5]; octx_nx.src[1] = &tens[0]; octx_nx.src[2] = &tens[1];
        for (uint32_t c = 1; c < K_chunks; ++c) octx_nx.src[2u + c] = &tens[5u + c];
        octx_nx.dsts[0] = &tens[2]; octx_nx.dsts[1] = &tens[3];
        memcpy(octx_nx.kernel_params, &kp_nx, sizeof(kp_nx));

        htp_ops_context_reset(&octx_glu, &ctx);
        octx_glu.op = HTP_OP_GLU_SWIGLU;
        octx_glu.src[0] = &tens[3]; // gate
        octx_glu.src[1] = &tens[2]; // up
        octx_glu.dsts[0] = &t_glu;
        memcpy(octx_glu.kernel_params, &kp_glu, sizeof(kp_glu));

        htp_ops_context_reset(&octx_dn, &ctx);
        octx_dn.op = HTP_OP_MUL_MAT_ID_SLAB_N;
        octx_dn.op_params[0] = cases[ci].with_skip ? 1 : 0;
        octx_dn.src[0] = &tens[13]; octx_dn.src[1] = &t_glu; octx_dn.src[2] = &tens[1];
        for (uint32_t c = 1; c < K_chunks; ++c) octx_dn.src[2u + c] = &tens[13u + c];
        octx_dn.dsts[0] = &t_ref_dn;
        memcpy(octx_dn.kernel_params, &kp_dn, sizeof(kp_dn));

        g_wq_calls = 0; g_wq_max_worker_cyc = 0; g_wq_sum_worker_cyc = 0;
        g_dma_bytes_total = 0; g_dma_pushes_total = 0;
        const uint64_t t0_bef = read_pcycles();
        const int rc_b0 = g_run_nx(&octx_nx);
        const uint64_t t1_bef_tail = read_pcycles();
        const uint64_t wq_sum_nx = g_wq_sum_worker_cyc, wq_max_nx = g_wq_max_worker_cyc;
        const uint64_t dma_nx = g_dma_bytes_total;
        const int rc_b1 = g_run_glu(&octx_glu);
        const int rc_b2 = g_run_slab_n(&octx_dn);
        const uint64_t t2_bef = read_pcycles();
        const uint64_t crit_bef      = ((t2_bef - t0_bef) - g_wq_sum_worker_cyc) + g_wq_max_worker_cyc;
        const uint64_t crit_bef_tail = ((t2_bef - t1_bef_tail) - (g_wq_sum_worker_cyc - wq_sum_nx)) + (g_wq_max_worker_cyc - wq_max_nx);
        const uint32_t wq_bef        = g_wq_calls;
        const uint64_t dma_bef_tail  = g_dma_bytes_total - dma_nx;

        // ====================================================================
        // AFTER (DDR unpinned) / Legacy SWIGLU_MMID oracle (when chunk 7 inactive -> K=7 fits src[3]=up):
        // Proves 0-ULP bit-exact parity between legacy HTP_MM_VARIANT_SWIGLU_MMID,
        // HTP_MM_VARIANT_SWIGLU_MMID_COLOCATED (DDR), and VTCM-pinned + direct zero-DMA!
        // ====================================================================
        memset(ddr_dn, 0x3C, out_bytes);
        init_sim_ctx(&ctx, &main_dma, nhvx, sim_vtcm);
        struct htp_ops_context octx_f_ddr;
        htp_ops_context_reset(&octx_f_ddr, &ctx);
        octx_f_ddr.op = HTP_OP_MUL_MAT_ID_SLAB_N;
        octx_f_ddr.op_params[0] = cases[ci].with_skip ? 1 : 0;
        const bool use_legacy_k7_oracle = ((inact & (1u << 7)) != 0u);
        if (use_legacy_k7_oracle) {
            octx_f_ddr.op_params[15] = HTP_MM_VARIANT_SWIGLU_MMID;
            octx_f_ddr.src[0] = &tens[13]; octx_f_ddr.src[1] = &tens[3];
            octx_f_ddr.src[2] = &tens[1];  octx_f_ddr.src[3] = &tens[2];
            for (uint32_t c = 1; c < 7u; ++c) octx_f_ddr.src[3u + c] = &tens[13u + c];
            struct htp_mm_kernel_params kp_k7 = kp_dn;
            kp_k7.slab_n_weights  = 7u;
            kp_k7.slab_n_slots    = 7u * per;
            kp_k7.slab_n_local0_1 = inact & 0x7Fu;
            memcpy(octx_f_ddr.kernel_params, &kp_k7, sizeof(kp_k7));
        } else {
            htp_mm_pack_i64_params(octx_f_ddr.op_params, 4u, up_minus_gate);
            octx_f_ddr.op_params[6]  = 0;
            octx_f_ddr.op_params[15] = HTP_MM_VARIANT_SWIGLU_MMID_COLOCATED;
            octx_f_ddr.src[0] = &tens[13]; octx_f_ddr.src[1] = &tens[3]; octx_f_ddr.src[2] = &tens[1];
            for (uint32_t c = 1; c < K_chunks; ++c) octx_f_ddr.src[2u + c] = &tens[13u + c];
            memcpy(octx_f_ddr.kernel_params, &kp_dn, sizeof(kp_dn));
        }
        octx_f_ddr.dsts[0] = &t_ddr_dn;
        const int rc_f_ddr = g_run_slab_n(&octx_f_ddr);

        // ====================================================================
        // AFTER (VTCM-pinned): 2 ops — SLAB_NX(VTCM) -> SWIGLU+SLAB_N_COLOC(VTCM)
        // ====================================================================
        struct htp_op_desc desc[2];
        memset(desc, 0, sizeof(desc));
        for (int o = 0; o < 2; ++o) {
            for (int i = 0; i < HTP_OP_MAX_INPUTS; ++i) desc[o].src[i] = 0xffffu;
            for (int i = 0; i < HTP_OP_MAX_OUTPUTS; ++i) desc[o].dst[i] = 0xffffu;
        }
        desc[0].opcode = HTP_OP_MUL_MAT_ID_SLAB_NX;
        desc[0].src[0] = 5; desc[0].src[1] = 0; desc[0].src[2] = 1;
        for (uint32_t c = 1; c < K_chunks; ++c) desc[0].src[2u + c] = (uint16_t) (5u + c);
        desc[0].dst[0] = 2; desc[0].dst[1] = 3;
        desc[0].params[0] = cases[ci].with_skip ? 1 : 0;
        for (uint32_t c = 0; c < K_chunks; ++c) desc[0].params[4u + c] = gu_deltas[c];
        desc[0].params[15] = HTP_MM_VARIANT_SLAB_NX_COLOCATED;
        memcpy(desc[0].kernel_params, &kp_nx, sizeof(kp_nx));

        desc[1].opcode = HTP_OP_MUL_MAT_ID_SLAB_N;
        desc[1].src[0] = 13; desc[1].src[1] = 3; desc[1].src[2] = 1;
        for (uint32_t c = 1; c < K_chunks; ++c) desc[1].src[2u + c] = (uint16_t) (13u + c);
        desc[1].dst[0] = 4;
        desc[1].params[0] = cases[ci].with_skip ? 1 : 0;
        htp_mm_pack_i64_params(desc[1].params, 4u, up_minus_gate);
        desc[1].params[6]  = 0;
        desc[1].params[15] = HTP_MM_VARIANT_SWIGLU_MMID_COLOCATED;
        memcpy(desc[1].kernel_params, &kp_dn, sizeof(kp_dn));

        struct htp_vtcm_pin_bank pin_empty, pin_out;
        memset(&pin_empty, 0, sizeof(pin_empty));
        pin_empty.low_offset = pin_empty.high_offset = sim_vtcm;
        htp_vtcm_pin_plan_pair(desc, 2u, 0u, tens, 21u, (uintptr_t) g_vtcm, sim_vtcm, &pin_empty, &pin_out);

        const uint32_t exp_pins = (2u * mid_bytes <= ((sim_vtcm >= 8u * 1024u * 1024u) ? HTP_VTCM_PIN_MAX_BYTES_8M : HTP_VTCM_PIN_MAX_BYTES_4M)) ? 2u : 1u;
        CHECK(pin_out.count == exp_pins, "case %u vtcm pin count %u == %u",
              (unsigned) ci, (unsigned) pin_out.count, (unsigned) exp_pins);

        // Poison DDR up/gate buffers before VTCM-pinned run to PROVE zero DDR reads when both pinned!
        if (pin_out.count == 2u) {
            memset(up_buf, 0x7F, mid_bytes);
            memset(gate_buf, 0x7F, mid_bytes);
        }
        memset(pin_dn, 0x3C, out_bytes);

        init_sim_ctx(&ctx, &main_dma, nhvx, pin_out.low_offset);
        ctx.vtcm_total_size = sim_vtcm;
        struct htp_ops_context octx_p0, octx_p1;
        htp_ops_context_reset(&octx_p0, &ctx);
        octx_p0.op = desc[0].opcode;
        memcpy(octx_p0.op_params, desc[0].params, sizeof(octx_p0.op_params));
        memcpy(octx_p0.kernel_params, desc[0].kernel_params, sizeof(octx_p0.kernel_params));
        for (uint32_t i = 0; i < HTP_OP_MAX_INPUTS; ++i) octx_p0.src[i] = &tens[desc[0].src[i]];
        for (uint32_t d = 0; d < 2u; ++d) {
            const struct htp_tensor * dt = &tens[desc[0].dst[d]];
            for (uint32_t k = 0; k < pin_out.count; ++k) {
                if (pin_out.slots[k].dst_slot == d) dt = &pin_out.slots[k].tens;
            }
            octx_p0.dsts[d] = dt;
        }

        htp_ops_context_reset(&octx_p1, &ctx);
        octx_p1.op = desc[1].opcode;
        memcpy(octx_p1.op_params, desc[1].params, sizeof(octx_p1.op_params));
        memcpy(octx_p1.kernel_params, desc[1].kernel_params, sizeof(octx_p1.kernel_params));
        for (uint32_t i = 0; i < HTP_OP_MAX_INPUTS; ++i) {
            const struct htp_tensor * st = &tens[desc[1].src[i]];
            for (uint32_t k = 0; k < pin_out.count; ++k) {
                if (pin_out.slots[k].src_slot == i) st = &pin_out.slots[k].tens;
            }
            octx_p1.src[i] = st;
        }
        octx_p1.dsts[0] = &tens[4];
        struct htp_tensor unpinned_up_ddr;
        const enum htp_coloc_up_status up_status = htp_vtcm_pin_apply_coloc_up(
            &desc[1], tens, 21u, octx_p1.src[1], &pin_out, octx_p1.op_params, &unpinned_up_ddr);
        CHECK(up_status == HTP_COLOC_UP_SKIP, "case %u up is VTCM-pinned -> zero coloc_up flush", (unsigned) ci);

        g_wq_calls = 0; g_wq_max_worker_cyc = 0; g_wq_sum_worker_cyc = 0;
        g_dma_bytes_total = 0; g_dma_pushes_total = 0;
        const uint64_t t0_aft = read_pcycles();
        const int rc_a0 = g_run_nx(&octx_p0);
        const uint64_t t1_aft_tail = read_pcycles();
        const uint64_t wq_sum_a0 = g_wq_sum_worker_cyc, wq_max_a0 = g_wq_max_worker_cyc;
        const uint64_t dma_a0 = g_dma_bytes_total;
        const int rc_a1 = g_run_slab_n(&octx_p1);
        const uint64_t t2_aft = read_pcycles();
        const uint64_t crit_aft      = ((t2_aft - t0_aft) - g_wq_sum_worker_cyc) + g_wq_max_worker_cyc;
        const uint64_t crit_aft_tail = ((t2_aft - t1_aft_tail) - (g_wq_sum_worker_cyc - wq_sum_a0)) + (g_wq_max_worker_cyc - wq_max_a0);
        const uint32_t wq_aft        = g_wq_calls;
        const uint64_t dma_aft_tail  = g_dma_bytes_total - dma_a0;

        // Verify parity:
        //  1) Fused DDR / Legacy SWIGLU_MMID vs Fused VTCM-pinned MUST be 0-ULP bit-exact!
        //  2) Unfused (GLU_SWIGLU -> SLAB_N) vs Fused VTCM-pinned: check exact ULP & relative error!
        const int diff_ddr_pin = memcmp(ddr_dn, pin_dn, out_elems * sizeof(float)) != 0;
        float max_abs_ref = 0.0f, max_rel_ref = 0.0f;
        const uint32_t max_ulp_ref = max_ulp_diff_f32(ref_dn, pin_dn, out_elems, &max_abs_ref, &max_rel_ref);
        const int bad = count_bad_f32(pin_dn, out_elems) + count_bad_f32(ddr_dn, out_elems);

        const double sp_chain = (crit_aft > 0) ? ((double) crit_bef / (double) crit_aft) : 0.0;
        const double sp_tail  = (crit_aft_tail > 0) ? ((double) crit_bef_tail / (double) crit_aft_tail) : 0.0;

        printf("  [1.%02u] %-22s: pins=%u rc=(%d,%d,%d->%d,%d,%s=%d) 0ulp_fused=%d ref_ulp=%u(rel=%.2e) bad=%d wq=%u->%u tail_dma=%llu->%lluB tail=%.3fx chain=%.3fx\n",
               (unsigned) ci, cases[ci].name, (unsigned) pin_out.count, rc_b0, rc_b1, rc_b2, rc_a0, rc_a1,
               use_legacy_k7_oracle ? "leg" : "ddr", rc_f_ddr,
               diff_ddr_pin == 0 ? 1 : 0, (unsigned) max_ulp_ref, (double) max_rel_ref, bad,
               (unsigned) wq_bef, (unsigned) wq_aft, (unsigned long long) dma_bef_tail, (unsigned long long) dma_aft_tail,
               sp_tail, sp_chain);

        CHECK(rc_b0 == HTP_STATUS_OK && rc_b1 == HTP_STATUS_OK && rc_b2 == HTP_STATUS_OK, "before rc OK case %u", (unsigned) ci);
        CHECK(rc_a0 == HTP_STATUS_OK && rc_a1 == HTP_STATUS_OK && rc_f_ddr == HTP_STATUS_OK, "after rc OK case %u", (unsigned) ci);
        CHECK(diff_ddr_pin == 0, "case %u fused oracle vs fused VTCM-pinned 0-ULP bit-exact", (unsigned) ci);
        // Unfused GLU_SWIGLU uses polynomial sigmoid while fused SWIGLU_MMID uses NR sigmoid (<1e-6 FP32),
        // which can occasionally cross a 1-bin int8 quant tie boundary on a large-magnitude row (<1e-2 rel).
        CHECK(max_rel_ref <= 1e-2f, "case %u unfused vs fused+VTCM-pinned within nrel tol (ulp=%u abs=%.3e nrel=%.3e)",
              (unsigned) ci, (unsigned) max_ulp_ref, (double) max_abs_ref, (double) max_rel_ref);
        CHECK(bad == 0, "case %u 0 NaN/Inf", (unsigned) ci);
        const uint32_t exp_wq_bef = ((size_t) B * n_used * N_ff * sizeof(float) <= 16u * 1024u) ? 4u : 5u;
        CHECK(wq_bef == exp_wq_bef && wq_aft == 4u, "case %u wq barriers %u->4 (got %u->%u)",
              (unsigned) ci, (unsigned) exp_wq_bef, (unsigned) wq_bef, (unsigned) wq_aft);
        CHECK(dma_aft_tail < dma_bef_tail, "case %u tail DMA reduced (%llu < %llu)",
              (unsigned) ci, (unsigned long long) dma_aft_tail, (unsigned long long) dma_bef_tail);

        for (uint32_t c = 0; c < K_chunks; ++c) { free(gu_bufs[c]); free(dn_bufs[c]); }
        free(scratch); free(x_in); free(ids); free(ref_dn); free(ddr_dn); free(pin_dn);
    }
}

// ============================================================================
// [2] DSP Fail-Closed Validation Guards (SWIGLU_MMID_COLOCATED + PR #399 P2)
// ============================================================================
static void test_dsp_fail_closed_guards(void) {
    printf("\n=== [2] DSP Fail-Closed Guards ===\n");
    static dma_queue main_dma;
    static struct htp_context ctx;
    init_sim_ctx(&ctx, &main_dma, 6u, 4u * 1024u * 1024u);

    uint8_t dummy_w[4096] __attribute__((aligned(128)));
    float   dummy_a[512]  __attribute__((aligned(128)));
    float   dummy_d[512]  __attribute__((aligned(128)));
    int32_t dummy_ids[8]  __attribute__((aligned(128)));
    memset(dummy_w, 0, sizeof(dummy_w));
    memset(dummy_a, 0, sizeof(dummy_a));
    memset(dummy_d, 0, sizeof(dummy_d));
    for (int i = 0; i < 8; ++i) dummy_ids[i] = 0;

    struct htp_tensor tw = {
        .data = (dma_addr_t) (uintptr_t) dummy_w, .size = sizeof(dummy_w),
        .flags = HTP_TENSOR_TILED, .type = HTP_TYPE_Q2_K,
        .ne = { 512u, 32u, 1u, 1u }, .nb = { 1u, 21u, 672u, 672u }
    };
    struct htp_tensor ta = {
        .data = (dma_addr_t) (uintptr_t) dummy_a, .size = sizeof(dummy_a),
        .type = HTP_TYPE_F32, .ne = { 512u, 1u, 1u, 1u }, .nb = { 4u, 2048u, 2048u, 2048u }
    };
    struct htp_tensor td = ta; td.data = (dma_addr_t) (uintptr_t) dummy_d;
    struct htp_tensor ti = {
        .data = (dma_addr_t) (uintptr_t) dummy_ids, .size = sizeof(dummy_ids),
        .type = HTP_TYPE_I32, .ne = { 8u, 1u, 1u, 1u }, .nb = { 4u, 32u, 32u, 32u }
    };

    struct htp_mm_kernel_params kp;
    memset(&kp, 0, sizeof(kp));
    kp.kernel_type    = HTP_MM_KERNEL_HVX_QUANT_BLOCK;
    kp.n_hvx          = 6;
    kp.n_weights      = 1;
    kp.n_prefetch     = 4;
    kp.slab_n_slots   = 8;
    kp.slab_n_weights = 8;

    struct htp_ops_context octx;
    htp_ops_context_reset(&octx, &ctx);
    octx.op = HTP_OP_MUL_MAT_ID_SLAB_N;
    octx.src[0] = &tw; octx.src[1] = &ta; octx.src[2] = &ti;
    for (uint32_t c = 1; c < 8u; ++c) octx.src[2u + c] = &tw;
    octx.dsts[0] = &td;
    octx.op_params[15] = HTP_MM_VARIANT_SWIGLU_MMID_COLOCATED;
    memcpy(octx.kernel_params, &kp, sizeof(kp));

    // Guard 1: invalid op_params[6] == 2
    htp_mm_pack_i64_params(octx.op_params, 4u, 0);
    octx.op_params[6] = 2;
    CHECK(g_run_slab_n(&octx) == HTP_STATUS_INVAL_PARAMS, "guard 1: invalid op_params[6]=2 rejected");

    // Guard 2: VA32 positive overflow
    octx.op_params[6] = 0;
    htp_mm_pack_i64_params(octx.op_params, 4u, (int64_t) 0xFFFFFFFFLL);
    CHECK(g_run_slab_n(&octx) == HTP_STATUS_INVAL_PARAMS, "guard 2: VA32 positive overflow rejected");

    // Guard 3: VA32 negative underflow
    htp_mm_pack_i64_params(octx.op_params, 4u, -(int64_t) ta.data - 16LL);
    CHECK(g_run_slab_n(&octx) == HTP_STATUS_INVAL_PARAMS, "guard 3: VA32 negative underflow rejected");

    // Guard 4: op_params[6]=1 pointing inside scratch VTCM (below vtcm_base + vtcm_size)
    octx.op_params[6] = 1;
    htp_mm_pack_i64_params(octx.op_params, 4u, (int64_t) (uintptr_t) g_vtcm - (int64_t) ta.data);
    CHECK(g_run_slab_n(&octx) == HTP_STATUS_INVAL_PARAMS, "guard 4: forged VTCM pin below vtcm_lo rejected");

    ctx.vtcm_size -= 4096u;
    const int64_t vtcm_end = (int64_t) (uintptr_t) g_vtcm + ctx.vtcm_total_size;
    htp_mm_pack_i64_params(octx.op_params, 4u, vtcm_end - (int64_t) ta.data);
    CHECK(g_run_slab_n(&octx) == HTP_STATUS_INVAL_PARAMS, "pin starts at allocation end");
    htp_mm_pack_i64_params(octx.op_params, 4u, vtcm_end - 128 - (int64_t) ta.data);
    CHECK(g_run_slab_n(&octx) == HTP_STATUS_INVAL_PARAMS, "pin crosses allocation end");
    ctx.vtcm_size = ctx.vtcm_total_size;

    // Guard 5: slab_n_weights = 1 rejected
    octx.op_params[6] = 0;
    htp_mm_pack_i64_params(octx.op_params, 4u, 0);
    kp.slab_n_weights = 1;
    memcpy(octx.kernel_params, &kp, sizeof(kp));
    CHECK(g_run_slab_n(&octx) == HTP_STATUS_INVAL_PARAMS, "guard 5: slab_n_weights=1 rejected");

    // Guard 6 (PR #399 P2): SLAB_NX_COLOCATED positive delta VA ceiling (32-bit on <=v79, 40-bit on v81+)
    struct htp_tensor tw_hi = tw;
#if __HVX_ARCH__ > 79
    tw_hi.data = ((uint64_t) 1ULL << 40) - 64ULL;
#else
    tw_hi.data = (dma_addr_t) 0xFFFFFFC0u;
#endif
    struct htp_mm_kernel_params kp_nx = kp;
    kp_nx.n_weights      = 2;
    kp_nx.slab_n_weights = 8;
    htp_ops_context_reset(&octx, &ctx);
    octx.op = HTP_OP_MUL_MAT_ID_SLAB_NX;
    octx.src[0] = &tw_hi; octx.src[1] = &ta; octx.src[2] = &ti;
    for (uint32_t c = 1; c < 8u; ++c) octx.src[2u + c] = &tw;
    octx.dsts[0] = &td; octx.dsts[1] = &td;
    octx.op_params[4]  = 128; // pushes past 32-bit / 40-bit VA cap!
    octx.op_params[15] = HTP_MM_VARIANT_SLAB_NX_COLOCATED;
    memcpy(octx.kernel_params, &kp_nx, sizeof(kp_nx));
    CHECK(g_run_nx(&octx) == HTP_STATUS_INVAL_PARAMS, "guard 6: PR #399 P2 positive VA cap rejected");

    printf("  All 6 DSP fail-closed guards verified.\n");
}

int main(void) {
    printf("test-k8-swiglu-mmid-sim: arch=v%d\n", __HVX_ARCH__);
    test_k8_swiglu_chain_and_vtcm_pin();
    test_dsp_fail_closed_guards();
    if (g_failures > 0) {
        printf("FAIL: test-k8-swiglu-mmid-sim (%d failures)\n", g_failures);
        return 1;
    }
    printf("PASS: test-k8-swiglu-mmid-sim (0 failures)\n");
    return 0;
}
