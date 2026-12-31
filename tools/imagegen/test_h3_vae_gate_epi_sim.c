// Hexagon simulator bit-exactness and guard test for the fused MiniMax-H3
// Video VAE linear gate-residual matmul epilogue
// (HTP_MM_EPI_LINEAR_GATE_RESIDUAL, dispatched through HTP_OP_MUL_MAT_QK_NORM).
//
// Exercises the production op_matmul_qk_norm() ->
// hmx_mm_op_matmul_vae_linear_gate() -> hmx_mm_2d_f32() tiled / row-major
// loop -> hmx_mm_2d_linear_gate_store() path from matmul-ops.c on v79/v81.
//
// The HMX dot is stubbed with a deterministic function of the actual global
// token row and output column, decoded from the production activation
// conversion tiles and the F16 weight strips. The expected result is computed
// independently with the production unfused arithmetic:
//   transfer_output_chunk_fp16_to_fp32 (widen + bias) + hvx_mul_f32_aaa
//   (row-broadcast scale) + hvx_add_f32_aaa (same-shape residual add)
// and compared bitwise (memcmp) against the fused output, including odd tail
// rows, multiple m-blocks, multiple N chunks and tail N chunks, plus canaries
// and residual/bias/scale immutability checks.

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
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

bool work_queue_run_async(work_queue_t q, work_queue_func_t fn, void * data, unsigned int n_workers) {
    (void) q;
    for (unsigned int i = 0; i < n_workers; ++i) {
        fn(n_workers, i, data);
    }
    return true;
}

bool hmx_queue_push(hmx_queue_t q, struct hmx_queue_desc d) {
    (void) q;
    if (d.func == hmx_matmul_worker_fn) {
        hmx_matmul_job_t * job = (hmx_matmul_job_t *) d.data;
        sim_core_dot_chunk_fp16(job->output, job->activation, job->weight, job->scales,
                                job->n_row_tiles, job->n_col_tiles, job->n_dot_tiles);
    } else if (d.func) {
        d.func(d.data);
    }
    return true;
}
void hmx_queue_pop(hmx_queue_t q) { (void) q; }
void hmx_queue_flush(hmx_queue_t q) { (void) q; }
void sim_dma_record(size_t bytes) { (void) bytes; }
void sim_dma_record_src(dma_addr_t src) { (void) src; }

#define T_MAX_K    1024
#define T_MAX_N    2048
#define T_MAX_M    80
#define T_MAX_WGT  (2u * 1024u * 1024u)
#define GUARD_FLOATS 64

static uint8_t g_vtcm[8u * 1024u * 1024u] __attribute__((aligned(4096)));

static __fp16  g_weight[T_MAX_WGT] __attribute__((aligned(128)));
static float   g_act[(size_t) T_MAX_M * T_MAX_K] __attribute__((aligned(128)));
static float   g_bias[T_MAX_N + GUARD_FLOATS] __attribute__((aligned(128)));
static float   g_scale[T_MAX_N + GUARD_FLOATS] __attribute__((aligned(128)));
static float   g_dst_store[GUARD_FLOATS + (size_t) T_MAX_M * T_MAX_N + GUARD_FLOATS] __attribute__((aligned(128)));
static float   g_res_store[(size_t) T_MAX_M * T_MAX_N + GUARD_FLOATS] __attribute__((aligned(128)));
static float   g_ref_out[(size_t) T_MAX_M * T_MAX_N + GUARD_FLOATS] __attribute__((aligned(128)));
static float   g_ref_tmp[(size_t) 32 * T_MAX_N + GUARD_FLOATS] __attribute__((aligned(128)));
static float   g_row_mul[T_MAX_N + GUARD_FLOATS] __attribute__((aligned(128)));
static __fp16  g_tilebuf[2 * 1024] __attribute__((aligned(128)));

static uint32_t g_rng = 0x9e3779b9u;
static inline uint32_t xorshift32(void) {
    uint32_t x = g_rng;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    g_rng = x;
    return x;
}

static inline float enc_row_val(int r) {
    return (float) (__fp16) ((float) ((r % 251) - 125) * 0.25f);
}
static inline float enc_col_val(int c) {
    return (float) (__fp16) ((float) ((c % 509) - 254) * 0.125f);
}
static inline float fake_dot_val(int r, int c) {
    return (float) (__fp16) (enc_row_val(r) + enc_col_val(c));
}
static inline uint16_t fp16_bits(float f) {
    __fp16 h = (__fp16) f;
    uint16_t b = 0;
    memcpy(&b, &h, sizeof(b));
    return b;
}

static uint64_t fnv1a(const void * data, size_t n) {
    const uint8_t * p = (const uint8_t *) data;
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

// Deterministic HMX dot stand-in keyed on the real global (row, col) carried
// by the activation/weight tiles (same convention as the production tile
// layouts exercised by the unfused output transfer).
static void sim_core_dot_chunk_fp16(
        __fp16 * restrict output,
        const __fp16 * restrict activation,
        const __fp16 * restrict weight,
        const __fp16 * restrict scales,
        uint32_t n_row_tiles,
        uint32_t n_col_tiles,
        uint32_t n_dot_tiles) {
    (void) scales;
    const uint32_t n_k_tiles = n_dot_tiles;
    for (uint32_t rt = 0; rt < n_row_tiles; ++rt) {
        const __fp16 * act_tile = activation + (size_t) rt * n_k_tiles * HTP_MM_HMX_TILE_N_ELMS;
        for (uint32_t ct = 0; ct < n_col_tiles; ++ct) {
            const __fp16 * wgt_tile = weight + (size_t) ct * n_k_tiles * HTP_MM_HMX_TILE_N_ELMS;
            __fp16 * ot = output + ((size_t) rt * n_col_tiles + ct) * HTP_MM_HMX_TILE_N_ELMS;
            for (uint32_t p = 0; p < 16; ++p) {
                const __fp16 * av = act_tile + p * 64;
                const float r0 = (float) av[0];
                const float r1 = (float) av[1];
                for (uint32_t c = 0; c < 32; ++c) {
                    const float wc = (float) wgt_tile[2 * c + 0];
                    ot[p * 64 + 2 * c + 0] = (__fp16) (r0 + wc);
                    ot[p * 64 + 2 * c + 1] = (__fp16) (r1 + wc);
                }
            }
        }
    }
}

typedef struct {
    struct htp_tensor src0;
    struct htp_tensor act;
    struct htp_tensor bias;
    struct htp_tensor scale;
    struct htp_tensor resid;
    struct htp_tensor dst;
    struct htp_mm_kernel_params kp;
    int k;
    int n;
    int m;
} gate_case_t;

static bool build_kparams(struct htp_mm_kernel_params * kp, int k, int n, int m,
                          int force_mc, int force_nc, bool tiled) {
    memset(kp, 0, sizeof(*kp));
    const int n_threads = 4;
    const int wtype = HTP_TYPE_F16;
    const bool pipeline = htp_mm_hmx_pipeline((uint32_t) m);
    if (!pipeline) return false;
    const int aligned_tile = htp_mm_get_weight_aligned_tile_size(wtype);
    const size_t bias_size = 0;
    const size_t vtcm_budget = sizeof(g_vtcm);
    const int m_padded = hex_round_up(m, 32);

    size_t m_chunk = 0, n_chunk = 0, vtcm_size = 0;
    int act_threads = 0;
    if (!htp_mm_hmx_solve_2d_params(wtype, (uint32_t) k, 0, (uint32_t) n,
                                    (uint32_t) m_padded, (uint32_t) m,
                                    n_threads, pipeline, false, (uint32_t) aligned_tile, bias_size,
                                    tiled, vtcm_budget, HTP_MM_HMX_WREFILL_BYTES, 1, 0,
                                    &m_chunk, &n_chunk, &act_threads, &vtcm_size,
                                    0u, 0u, 2u)) {
        return false;
    }
    if (force_mc > 0) m_chunk = (size_t) force_mc;
    if (force_nc > 0) n_chunk = (size_t) force_nc;
    if (m_chunk == 0 || n_chunk == 0 ||
        (m_chunk % 32) != 0 || (n_chunk % 32) != 0 || n_chunk > (size_t) n) {
        return false;
    }
    if (act_threads <= 0 || act_threads > n_threads) act_threads = n_threads;
    const size_t exact = htp_mm_hmx_get_2d_vtcm_size(wtype, (uint32_t) k, m_chunk, n_chunk,
                                                     pipeline, (uint32_t) act_threads, (uint32_t) aligned_tile,
                                                     bias_size, tiled);
    if (exact == 0 || exact > vtcm_budget) return false;

    kp->kernel_type       = HTP_MM_KERNEL_HMX_2D;
    kp->pipeline          = 1;
    kp->collapse          = 0;
    kp->n_hmx             = 1;
    kp->n_threads         = (uint8_t) n_threads;
    kp->n_act_threads     = (uint8_t) act_threads;
    kp->m_chunk           = (int32_t) m_chunk;
    kp->n_chunk           = (int32_t) n_chunk;
    kp->tile_size         = htp_mm_get_weight_tile_size(wtype);
    kp->aligned_tile_size = aligned_tile;
    kp->act_row_size      = htp_mm_q8_0_tiled_row_size(k);
    kp->vtcm_size         = (int32_t) exact;
    kp->vtcm_bias_size    = 0;
    kp->div_n_act_threads = init_fastdiv_values(act_threads);
    kp->div_ne00_padded   = init_fastdiv_values(k);
    kp->div_ne12_ne1      = init_fastdiv_values(m);
    kp->div_ne1           = init_fastdiv_values(m);
    kp->div_r2            = init_fastdiv_values(1);
    kp->div_r3            = init_fastdiv_values(1);
    kp->div_ne12          = init_fastdiv_values(1);
    kp->epi_mode          = HTP_MM_EPI_LINEAR_GATE_RESIDUAL;
    return true;
}

static void init_inputs(int k, int n, int m, bool tiled) {
    const int nkt = k / 32;
    memset(g_weight, 0, (size_t) n * (size_t) k * sizeof(__fp16));
    for (int col = 0; col < n; ++col) {
        const uint16_t vb = fp16_bits(enc_col_val(col));
        if (tiled) {
            const int ct = col / 32;
            const int r  = col % 32;
            const size_t tile = (size_t) ct * (size_t) nkt;
            uint8_t * base = (uint8_t *) g_weight + tile * 2048u + (size_t) r * 4u;
            memcpy(base + 0, &vb, sizeof(vb));
            memcpy(base + 2, &vb, sizeof(vb));
        } else {
            __fp16 * row = g_weight + (size_t) col * (size_t) k;
            for (int kk = 0; kk < k; ++kk) {
                memcpy(&row[kk], &vb, sizeof(vb));
            }
        }
    }
    for (int r = 0; r < m; ++r) {
        const float rv = enc_row_val(r);
        float * row = g_act + (size_t) r * (size_t) k;
        for (int kk = 0; kk < k; ++kk) {
            row[kk] = rv;
        }
    }
    for (int c = 0; c < n + GUARD_FLOATS; ++c) {
        g_bias[c] = 0.0f;
        g_scale[c] = 0.0f;
    }
    for (int c = 0; c < n; ++c) {
        g_bias[c]  = ((float) (xorshift32() & 0xFFFFu) / 32768.0f - 1.0f) * 1.5f;
        g_scale[c] = ((float) (xorshift32() & 0xFFFFu) / 32768.0f - 1.0f) * 2.0f;
    }
    for (size_t i = 0; i < (size_t) m * (size_t) n + GUARD_FLOATS; ++i) {
        g_res_store[i] = ((float) (xorshift32() & 0xFFFFu) / 32768.0f - 1.0f) * 4.0f;
    }
    memset(g_res_store + (size_t) m * (size_t) n, 0, GUARD_FLOATS * sizeof(float));
    for (size_t i = 0; i < sizeof(g_dst_store) / sizeof(float); ++i) {
        g_dst_store[i] = -1234.5f;
    }
}

static void init_case(gate_case_t * tc, int k, int n, int m, bool tiled) {
    memset(tc, 0, sizeof(*tc));
    tc->k = k; tc->n = n; tc->m = m;

    tc->src0.type  = HTP_TYPE_F16;
    tc->src0.data  = (uint64_t) (uintptr_t) g_weight;
    tc->src0.flags = tiled ? HTP_TENSOR_REPACK : 0u;
    tc->src0.ne[0] = (uint32_t) k; tc->src0.ne[1] = (uint32_t) n;
    tc->src0.ne[2] = 1; tc->src0.ne[3] = 1;
    tc->src0.nb[0] = sizeof(__fp16);
    tc->src0.nb[1] = (uint32_t) (k * (int) sizeof(__fp16));
    tc->src0.nb[2] = tc->src0.nb[1] * (uint32_t) n;
    tc->src0.nb[3] = tc->src0.nb[2];
    tc->src0.size  = (uint32_t) ((size_t) n * (size_t) k * sizeof(__fp16));

    tc->act.type  = HTP_TYPE_F32;
    tc->act.data  = (uint64_t) (uintptr_t) g_act;
    tc->act.ne[0] = (uint32_t) k; tc->act.ne[1] = (uint32_t) m;
    tc->act.ne[2] = 1; tc->act.ne[3] = 1;
    tc->act.nb[0] = sizeof(float);
    tc->act.nb[1] = (uint32_t) (k * (int) sizeof(float));
    tc->act.nb[2] = tc->act.nb[1] * (uint32_t) m;
    tc->act.nb[3] = tc->act.nb[2];
    tc->act.size  = (uint32_t) ((size_t) m * (size_t) k * sizeof(float));

    tc->bias.type  = HTP_TYPE_F32;
    tc->bias.data  = (uint64_t) (uintptr_t) g_bias;
    tc->bias.ne[0] = (uint32_t) n; tc->bias.ne[1] = 1; tc->bias.ne[2] = 1; tc->bias.ne[3] = 1;
    tc->bias.nb[0] = sizeof(float);
    tc->bias.nb[1] = (uint32_t) (n * (int) sizeof(float));
    tc->bias.nb[2] = tc->bias.nb[1];
    tc->bias.nb[3] = tc->bias.nb[2];
    tc->bias.size  = (uint32_t) (n * (int) sizeof(float));

    tc->scale.type  = HTP_TYPE_F32;
    tc->scale.data  = (uint64_t) (uintptr_t) g_scale;
    tc->scale.ne[0] = (uint32_t) n; tc->scale.ne[1] = 1; tc->scale.ne[2] = 1; tc->scale.ne[3] = 1;
    tc->scale.nb[0] = sizeof(float);
    tc->scale.nb[1] = (uint32_t) (n * (int) sizeof(float));
    tc->scale.nb[2] = tc->scale.nb[1];
    tc->scale.nb[3] = tc->scale.nb[2];
    tc->scale.size  = (uint32_t) (n * (int) sizeof(float));

    tc->resid.type  = HTP_TYPE_F32;
    tc->resid.data  = (uint64_t) (uintptr_t) g_res_store;
    tc->resid.ne[0] = (uint32_t) n; tc->resid.ne[1] = (uint32_t) m;
    tc->resid.ne[2] = 1; tc->resid.ne[3] = 1;
    tc->resid.nb[0] = sizeof(float);
    tc->resid.nb[1] = (uint32_t) (n * (int) sizeof(float));
    tc->resid.nb[2] = tc->resid.nb[1] * (uint32_t) m;
    tc->resid.nb[3] = tc->resid.nb[2];
    tc->resid.size  = (uint32_t) ((size_t) m * (size_t) n * sizeof(float));

    tc->dst.type  = HTP_TYPE_F32;
    tc->dst.data  = (uint64_t) (uintptr_t) (g_dst_store + GUARD_FLOATS);
    tc->dst.ne[0] = (uint32_t) n; tc->dst.ne[1] = (uint32_t) m;
    tc->dst.ne[2] = 1; tc->dst.ne[3] = 1;
    tc->dst.nb[0] = sizeof(float);
    tc->dst.nb[1] = (uint32_t) (n * (int) sizeof(float));
    tc->dst.nb[2] = tc->dst.nb[1] * (uint32_t) m;
    tc->dst.nb[3] = tc->dst.nb[2];
    tc->dst.size  = (uint32_t) ((size_t) m * (size_t) n * sizeof(float));
}

static int run_case(struct htp_context * ctx, gate_case_t * tc) {
    struct htp_ops_context octx;
    memset(&octx, 0, sizeof(octx));
    octx.ctx           = ctx;
    octx.op            = HTP_OP_MUL_MAT_QK_NORM;
    octx.n_threads     = 4;
    octx.n_threads_div = init_fastdiv_values(4);
    octx.src[0]        = &tc->src0;
    octx.src[1]        = &tc->act;
    octx.src[2]        = &tc->bias;
    octx.src[3]        = &tc->scale;
    octx.src[4]        = &tc->resid;
    octx.dsts[0]       = &tc->dst;
    memcpy(octx.kernel_params, &tc->kp, sizeof(tc->kp));
    return op_matmul_qk_norm(&octx);
}

// Unfused reference: production output store (widen + bias) per 32-row block
// and <=64-column chunk, then production F32 row-broadcast multiply and
// same-shape residual add helpers.
static void build_reference(int n, int m) {
    const int ref_cols = ((n % 64) == 0) ? 64 : 32;
    for (int rt = 0; rt < m; rt += 32) {
        const int n_rows = (m - rt < 32) ? (m - rt) : 32;
        for (int nc = 0; nc < n; nc += ref_cols) {
            const int n_cols = (n - nc < ref_cols) ? (n - nc) : ref_cols;
            const int n_ct = n_cols / 32;
            memset(g_tilebuf, 0, sizeof(__fp16) * (size_t) n_ct * 1024u);
            for (int ct = 0; ct < n_ct; ++ct) {
                __fp16 * ot = g_tilebuf + (size_t) ct * 1024u;
                for (int p = 0; p < 16; ++p) {
                    const int gr0 = rt + 2 * p;
                    const int gr1 = gr0 + 1;
                    for (int c = 0; c < 32; ++c) {
                        const int gc = nc + ct * 32 + c;
                        ot[p * 64 + 2 * c + 0] = (gr0 < m) ? (__fp16) fake_dot_val(gr0, gc) : (__fp16) 0.0f;
                        ot[p * 64 + 2 * c + 1] = (gr1 < m) ? (__fp16) fake_dot_val(gr1, gc) : (__fp16) 0.0f;
                    }
                }
            }
            transfer_output_chunk_fp16_to_fp32(
                g_ref_tmp + nc, g_bias + nc, g_tilebuf,
                0, (uint32_t) n_rows, (uint32_t) n_cols,
                (uint32_t) n, 0, (uint32_t) n_cols,
                (uint8_t) 0, 1.0f, 1.0f);
        }
        for (int r = 0; r < n_rows; ++r) {
            const float * yrow = g_ref_tmp + (size_t) r * (size_t) n;
            const float * resrow = g_res_store + (size_t) (rt + r) * (size_t) n;
            float * outrow = g_ref_out + (size_t) (rt + r) * (size_t) n;
            hvx_mul_f32_aaa((uint8_t *) g_row_mul, (const uint8_t *) yrow,
                            (const uint8_t *) g_scale, (uint32_t) n);
            hvx_add_f32_aaa((uint8_t *) outrow, (const uint8_t *) resrow,
                            (const uint8_t *) g_row_mul, (uint32_t) n);
        }
    }
}

static int run_and_check(struct htp_context * ctx, int k, int n, int m,
                         int force_mc, int force_nc, bool tiled, bool alias_resid) {
    init_inputs(k, n, m, tiled);
    gate_case_t tc;
    init_case(&tc, k, n, m, tiled);
    if (!build_kparams(&tc.kp, k, n, m, force_mc, force_nc, tiled)) {
        printf("FAIL: build_kparams k=%d n=%d m=%d mc=%d nc=%d tiled=%d\n",
               k, n, m, force_mc, force_nc, (int) tiled);
        return 1;
    }
    if (alias_resid) {
        // Exact dst==residual alias: the store must read each residual element
        // before overwriting it (same element-wise semantics as the unfused
        // out-of-place ADD placed in-place by the allocator).
        tc.dst.data = tc.resid.data;
    }
    memset(g_ref_out, 0x5A, sizeof(g_ref_out));
    build_reference(n, m);

    const uint64_t bias_hash  = fnv1a(g_bias, (size_t) n * sizeof(float));
    const uint64_t scale_hash = fnv1a(g_scale, (size_t) n * sizeof(float));
    const size_t   res_bytes  = (size_t) m * (size_t) n * sizeof(float);
    const uint64_t res_hash   = fnv1a(g_res_store, res_bytes);

    const int st = run_case(ctx, &tc);
    if (st != HTP_STATUS_OK) {
        printf("FAIL: op status %d k=%d n=%d m=%d mc=%d nc=%d tiled=%d\n",
               st, k, n, m, (int) tc.kp.m_chunk, (int) tc.kp.n_chunk, (int) tiled);
        return 1;
    }
    const size_t used_floats = (size_t) m * (size_t) n;
    const float * dst = alias_resid ? g_res_store : (g_dst_store + GUARD_FLOATS);
    if (memcmp(dst, g_ref_out, used_floats * sizeof(float)) != 0) {
        for (size_t i = 0; i < used_floats; ++i) {
            if (memcmp(&dst[i], &g_ref_out[i], sizeof(float)) != 0) {
                const int r = (int) (i / (size_t) n);
                const int c = (int) (i % (size_t) n);
                printf("FAIL: mismatch k=%d n=%d m=%d mc=%d nc=%d tiled=%d alias=%d r=%d c=%d got=%a exp=%a\n",
                       k, n, m, (int) tc.kp.m_chunk, (int) tc.kp.n_chunk, (int) tiled, (int) alias_resid,
                       r, c, dst[i], g_ref_out[i]);
                break;
            }
        }
        return 1;
    }
    if (alias_resid) {
        for (size_t i = 0; i < GUARD_FLOATS; ++i) {
            if (g_res_store[used_floats + i] != 0.0f) {
                printf("FAIL: alias tail canary k=%d n=%d m=%d idx=%zu\n", k, n, m, i);
                return 1;
            }
        }
    } else {
        for (size_t i = 0; i < GUARD_FLOATS; ++i) {
            if (g_dst_store[i] != -1234.5f || dst[used_floats + i] != -1234.5f) {
                printf("FAIL: dst canary k=%d n=%d m=%d idx=%zu\n", k, n, m, i);
                return 1;
            }
        }
    }
    if (fnv1a(g_bias, (size_t) n * sizeof(float)) != bias_hash ||
        fnv1a(g_scale, (size_t) n * sizeof(float)) != scale_hash ||
        (!alias_resid && fnv1a(g_res_store, res_bytes) != res_hash)) {
        printf("FAIL: input mutated k=%d n=%d m=%d\n", k, n, m);
        return 1;
    }
    printf("PASS [v%d] k=%d N=%d m=%d mc=%d nc=%d tiled=%d alias=%d (bit-exact, canaries clean)\n",
           __HVX_ARCH__, k, n, m, (int) tc.kp.m_chunk, (int) tc.kp.n_chunk, (int) tiled, (int) alias_resid);
    return 0;
}

// Confirm the real Video VAE linear chunk plans (computed by the 64-bit host
// solver; the simulator runs 32-bit size_t where the cost products wrap) fit
// the 8 MiB VTCM budget and are accepted by the kernel layout helper with the
// gate epilogue (no VTCM bias region).
static int check_real_plans(void) {
    const struct {
        const char * name;
        int k;
        int n;
        int m;
        int mc;
        int nc;
        bool tiled;
    } shapes[] = {
        { "to_out", 2048, 2048, 2525, 1344, 128, false },
        { "to_out", 2048, 2048, 2525, 1280, 224, true  },
        { "w2",     8192, 2048, 2525,  352,  32, false },
        { "w2",     8192, 2048, 2525,  416,  32, true  },
    };
    int failures = 0;
    for (unsigned s = 0; s < sizeof(shapes) / sizeof(shapes[0]); ++s) {
        struct htp_mm_kernel_params kp;
        if (!build_kparams(&kp, shapes[s].k, shapes[s].n, shapes[s].m,
                           shapes[s].mc, shapes[s].nc, shapes[s].tiled)) {
            printf("FAIL: real-shape plan %s tiled=%d mc=%d nc=%d\n",
                   shapes[s].name, (int) shapes[s].tiled, shapes[s].mc, shapes[s].nc);
            failures++;
            continue;
        }
        printf("PLAN [v%d] %s tiled=%d k=%d N=%d m=%d mc=%d nc=%d act_thr=%d vtcm=%d/%zu\n",
               __HVX_ARCH__, shapes[s].name, (int) shapes[s].tiled, shapes[s].k, shapes[s].n, shapes[s].m,
               (int) kp.m_chunk, (int) kp.n_chunk, (int) kp.n_act_threads, (int) kp.vtcm_size, sizeof(g_vtcm));
    }
    if (!failures) {
        printf("PASS [v%d] real-shape chunk plans\n", __HVX_ARCH__);
    }
    return failures;
}

static int run_negative_guards(struct htp_context * ctx) {
    int failures = 0;
    init_inputs(64, 128, 37, true);
    gate_case_t base;
    init_case(&base, 64, 128, 37, true);
    if (!build_kparams(&base.kp, 64, 128, 37, 32, 64, true)) {
        printf("FAIL: guard base kparams\n");
        return 1;
    }
    memset(g_dst_store, 0xA5, sizeof(g_dst_store));

    // Missing auxiliary operands.
    {
        gate_case_t tc = base; tc.bias.data = 0;
        if (run_case(ctx, &tc) == HTP_STATUS_OK) { printf("FAIL: guard missing bias\n"); failures++; }
    }
    {
        gate_case_t tc = base; tc.scale.data = 0;
        if (run_case(ctx, &tc) == HTP_STATUS_OK) { printf("FAIL: guard missing scale\n"); failures++; }
    }
    {
        gate_case_t tc = base; tc.resid.data = 0;
        if (run_case(ctx, &tc) == HTP_STATUS_OK) { printf("FAIL: guard missing residual\n"); failures++; }
    }
    // Width/shape mismatches.
    {
        gate_case_t tc = base; tc.bias.ne[0] = 64;
        if (run_case(ctx, &tc) == HTP_STATUS_OK) { printf("FAIL: guard bias width\n"); failures++; }
    }
    {
        gate_case_t tc = base; tc.scale.ne[0] = 64;
        if (run_case(ctx, &tc) == HTP_STATUS_OK) { printf("FAIL: guard scale width\n"); failures++; }
    }
    {
        gate_case_t tc = base; tc.resid.ne[1] = 36;
        if (run_case(ctx, &tc) == HTP_STATUS_OK) { printf("FAIL: guard residual rows\n"); failures++; }
    }
    // Unaligned auxiliary/output pointers.
    {
        gate_case_t tc = base; tc.resid.data += 4;
        if (run_case(ctx, &tc) == HTP_STATUS_OK) { printf("FAIL: guard residual align\n"); failures++; }
    }
    {
        gate_case_t tc = base; tc.scale.data += 4;
        if (run_case(ctx, &tc) == HTP_STATUS_OK) { printf("FAIL: guard scale align\n"); failures++; }
    }
    {
        gate_case_t tc = base; tc.bias.data += 4;
        if (run_case(ctx, &tc) == HTP_STATUS_OK) { printf("FAIL: guard bias align\n"); failures++; }
    }
    {
        gate_case_t tc = base; tc.dst.data += 4;
        if (run_case(ctx, &tc) == HTP_STATUS_OK) { printf("FAIL: guard dst align\n"); failures++; }
    }
    // Wrong epilogue mode / params.
    {
        gate_case_t tc = base; tc.kp.epi_mode = HTP_MM_EPI_QK_RMS_NORM;
        if (run_case(ctx, &tc) == HTP_STATUS_OK) { printf("FAIL: guard epi mode\n"); failures++; }
    }
    {
        gate_case_t tc = base; tc.kp.pipeline = 0;
        if (run_case(ctx, &tc) == HTP_STATUS_OK) { printf("FAIL: guard pipeline\n"); failures++; }
    }
    {
        gate_case_t tc = base; tc.kp.n_chunk = 48;
        if (run_case(ctx, &tc) == HTP_STATUS_OK) { printf("FAIL: guard n_chunk align\n"); failures++; }
    }
    // N not multiple of 32.
    {
        gate_case_t tc = base;
        tc.src0.ne[1] = 40; tc.bias.ne[0] = 40; tc.scale.ne[0] = 40;
        tc.resid.ne[0] = 40; tc.resid.nb[1] = 40 * sizeof(float);
        tc.dst.ne[0] = 40; tc.dst.nb[1] = 40 * sizeof(float);
        if (run_case(ctx, &tc) == HTP_STATUS_OK) { printf("FAIL: guard N align\n"); failures++; }
    }
    // Residual / dst stride mismatch.
    {
        gate_case_t tc = base;
        tc.resid.nb[1] = (uint32_t) ((128 + 32) * sizeof(float));
        if (run_case(ctx, &tc) == HTP_STATUS_OK) { printf("FAIL: guard residual stride\n"); failures++; }
    }
    // Wrong weight type.
    {
        gate_case_t tc = base; tc.src0.type = HTP_TYPE_F32;
        if (run_case(ctx, &tc) == HTP_STATUS_OK) { printf("FAIL: guard weight type\n"); failures++; }
    }
    // K not multiple of 32.
    {
        gate_case_t tc = base; tc.src0.ne[0] = 48; tc.act.ne[0] = 48;
        if (run_case(ctx, &tc) == HTP_STATUS_OK) { printf("FAIL: guard K align\n"); failures++; }
    }
    // Extended pointers (>= 4 GiB) rejected before dereference.
    {
        gate_case_t tc = base; tc.resid.data |= (1ULL << 32);
        if (run_case(ctx, &tc) == HTP_STATUS_OK) { printf("FAIL: guard extended resid\n"); failures++; }
    }
    {
        gate_case_t tc = base; tc.scale.data |= (1ULL << 32);
        if (run_case(ctx, &tc) == HTP_STATUS_OK) { printf("FAIL: guard extended scale\n"); failures++; }
    }
    {
        gate_case_t tc = base; tc.dst.data |= (1ULL << 32);
        if (run_case(ctx, &tc) == HTP_STATUS_OK) { printf("FAIL: guard extended dst\n"); failures++; }
    }
    // Multi-device rejected.
    {
        uint32_t saved = ctx->mdev.count;
        ctx->mdev.count = 2;
        if (run_case(ctx, &base) == HTP_STATUS_OK) { printf("FAIL: guard mdev\n"); failures++; }
        ctx->mdev.count = saved;
    }
    if (!failures) {
        printf("PASS [v%d] negative guards\n", __HVX_ARCH__);
    }
    return failures;
}

static inline uint32_t sim_rdcfg(uint32_t offset) {
    uint32_t cfgbase;
    __asm__ volatile ("%0=cfgbase;" : "=r" (cfgbase));
    __asm__ volatile ("%[cfgbase]=asl(%[cfgbase], #5)\n\t"
                      "%[offset]=memw_phys(%[offset], %[cfgbase])"
                      : [cfgbase] "+r" (cfgbase), [offset] "+r" (offset) : :);
    return offset;
}

int main(void) {
    dma_queue dmas[4];
    memset(dmas, 0, sizeof(dmas));
    struct htp_context ctx;
    memset(&ctx, 0, sizeof(ctx));
    const uint32_t vtcm_base_cfg = sim_rdcfg(0x038);
    uint8_t * vtcm_base = (uint8_t *) (uintptr_t) ((uint64_t) vtcm_base_cfg << 16);
    printf("VTCM base=0x%p size_cfg=0x%x\n", (void *) vtcm_base, (unsigned) sim_rdcfg(0x03c));
    fflush(stdout);
    ctx.vtcm_base     = vtcm_base;
    ctx.vtcm_size     = sizeof(g_vtcm);
    ctx.n_threads     = 4;
    ctx.n_threads_div = init_fastdiv_values(4);
    for (int i = 0; i < 4; ++i) {
        dmas[i].head = 0;
        dmas[i].tail = 0;
        ctx.dma[i]   = &dmas[i];
    }
    ctx.hmx_enabled = true;
    ctx.hmx_queue   = (hmx_queue_t) (uintptr_t) 1;
    ctx.mdev.count  = 1;

    int failures = check_real_plans();

    const struct {
        int k;
        int n;
        int m;
        int force_mc;
        int force_nc;
        bool tiled;
    } cases[] = {
        { 64,   128,  37, 32, 32,  true  },
        { 64,   128,  37, 32, 64,  true  },
        { 64,   160,  33, 64, 64,  true  },
        { 96,   128,  65, 32, 64,  true  },
        { 128,  256,  70, 32, 128, true  },
        { 64,   416,  33, 64, 224, true  },
        { 64,   2048, 37, 32, 128, true  },
        { 64,   128,  37, 32, 64,  false },
        { 64,   160,  33, 64, 64,  false },
        { 96,   128,  65, 32, 64,  false },
        { 128,  256,  70, 32, 128, false },
        { 64,   416,  33, 64, 224, false },
        { 512,  128,  37, 32, 64,  false },
        { 1024, 128,  37, 32, 64,  false },
    };
    for (unsigned i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        failures += run_and_check(&ctx, cases[i].k, cases[i].n, cases[i].m,
                                  cases[i].force_mc, cases[i].force_nc, cases[i].tiled, false);
    }
    // Exact dst == residual alias parity (safe private in-place epilogue store).
    failures += run_and_check(&ctx, 64, 128, 37, 32, 64, true, true);
    failures += run_and_check(&ctx, 64, 128, 37, 32, 64, false, true);
    failures += run_and_check(&ctx, 64, 416, 33, 64, 224, false, true);
    failures += run_negative_guards(&ctx);
    if (failures) {
        printf("FAIL: test_h3_vae_gate_epi_sim failures=%d\n", failures);
        return 1;
    }
    printf("PASS: test_h3_vae_gate_epi_sim all cases bit-exact\n");
    return 0;
}
