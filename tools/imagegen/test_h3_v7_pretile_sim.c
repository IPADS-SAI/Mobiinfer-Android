// Hexagon simulator raw-vs-host-pre-tiled F16 parity test for the H3-V7
// pre-load weight tiling change (production swiglu kernel + generic plans).
//
// Exercises the production op_matmul_qk_norm() ->
// hmx_mm_op_matmul_vae_ffn_swiglu() -> hmx_mm_2d_f32() paired tiled loop ->
// hmx_mm_2d_swiglu_store() path from matmul-ops.c on v79/v81.
//
// The HMX dot is stubbed with a deterministic function of the actual global
// token row and output column, decoded from the production activation
// conversion tiles and the pre-tiled F16 weight strips. The expected result is
// computed independently with the production unfused arithmetic:
//   transfer_output_chunk_fp16_to_fp32 (widen + bias) + hvx_sigmoid_f32_aa +
//   hvx_mul_f32_aaa (SILU) + hvx_mul_f32_aaa (gate*up)
// and compared bitwise (memcmp) against the fused output, including odd tail
// rows, multiple m-blocks, single/mixed strip-width chunks and tail canaries.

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

#define T_MAX_K    256
#define T_MAX_N    16384
#define T_MAX_M    72
#define T_MAX_HALF (T_MAX_N / 2)

static uint8_t g_vtcm[8u * 1024u * 1024u] __attribute__((aligned(4096)));

static __fp16  g_weight[(size_t) T_MAX_N * 64] __attribute__((aligned(128)));
static float   g_act[(size_t) T_MAX_M * T_MAX_K] __attribute__((aligned(128)));
static float   g_bias[T_MAX_N + 8] __attribute__((aligned(128)));
static float   g_dst[(size_t) T_MAX_M * T_MAX_HALF + 64] __attribute__((aligned(128)));
static float   g_ref_out[(size_t) T_MAX_M * T_MAX_HALF + 64] __attribute__((aligned(128)));
static float   g_ref_tmp[(size_t) 32 * T_MAX_N + 64] __attribute__((aligned(128)));
static __fp16  g_tilebuf[2 * 1024] __attribute__((aligned(128)));
static float   g_row_gate[T_MAX_HALF + 64] __attribute__((aligned(128)));
static float   g_row_up[T_MAX_HALF + 64] __attribute__((aligned(128)));
static float   g_row_silu[T_MAX_HALF + 64] __attribute__((aligned(128)));
static float   g_row_out[T_MAX_HALF + 64] __attribute__((aligned(128)));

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

// Deterministic HMX dot stand-in keyed on the real global (row, col) carried
// by the activation/weight tiles:
//  * activation tile (row tile rt, k tile 0) vector p (row pair 2p/2p+1) holds
//    the padded row values in its pair lanes (all k equal per row);
//  * pre-tiled weight strip ct (k tile 0) word c holds the row-c column value;
//  * output tile vector p holds the row-pair values interleaved by column.
static int g_dot_mode = 0; // 0: production fake dot (k-tile 0 only); 1: all-tile hash dot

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
    if (g_dot_mode == 1) {
        for (uint32_t rt = 0; rt < n_row_tiles; ++rt) {
            const __fp16 * at_base = activation + (size_t) rt * n_k_tiles * 1024u;
            for (uint32_t ct = 0; ct < n_col_tiles; ++ct) {
                const __fp16 * wt_base = weight + (size_t) ct * n_k_tiles * 1024u;
                __fp16 * ot = output + ((size_t) rt * n_col_tiles + ct) * 1024u;
                for (uint32_t p = 0; p < 16; ++p) {
                    for (uint32_t e = 0; e < 64; ++e) {
                        float acc = 0.0f;
                        for (uint32_t kt = 0; kt < n_k_tiles; ++kt) {
                            const __fp16 * at = at_base + (size_t) kt * 1024u + (size_t) p * 64u;
                            const __fp16 * wt = wt_base + (size_t) kt * 1024u + (size_t) p * 64u;
                            acc += (float) at[(e + kt * 7u) & 63u] * (float) wt[(e * 3u + kt * 5u) & 63u];
                        }
                        ot[p * 64 + e] = (__fp16) acc;
                    }
                }
            }
        }
        return;
    }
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
    struct htp_tensor dst;
    struct htp_mm_kernel_params kp;
    int k;
    int half_n;
    int m;
} ffn_case_t;

static bool build_kparams(struct htp_mm_kernel_params * kp, int k, int half_n, int m,
                          int force_mc, int force_nc, bool tiled) {
    memset(kp, 0, sizeof(*kp));
    const int n = 2 * half_n;
    const int n_threads = 4;
    const int wtype = HTP_TYPE_F16;
    const bool pipeline = htp_mm_hmx_pipeline((uint32_t) m);
    if (!pipeline) return false;
    const int aligned_tile = htp_mm_get_weight_aligned_tile_size(wtype);
    const size_t bias_size = hex_round_up((size_t) n * sizeof(float), 128);
    const size_t vtcm_budget = sizeof(g_vtcm);
    const int m_padded = hex_round_up(m, 32);

    size_t m_chunk = 0, n_chunk = 0, vtcm_size = 0;
    int act_threads = 0;
    if (!htp_mm_hmx_solve_2d_params(wtype, (uint32_t) k, 0, (uint32_t) n,
                                    (uint32_t) m_padded, (uint32_t) m,
                                    n_threads, pipeline, false, (uint32_t) aligned_tile, bias_size,
                                    tiled, vtcm_budget, HTP_MM_HMX_WREFILL_BYTES, HTP_MM_HMX_WREFILL_NS_PER_BYTE, HTP_MM_HMX_WREFILL_MAX_N,
                                    &m_chunk, &n_chunk, &act_threads, &vtcm_size,
                                    32u, (uint32_t) half_n, 4u)) {
        return false;
    }
    if (force_mc > 0) m_chunk = (size_t) force_mc;
    if (force_nc > 0) n_chunk = (size_t) force_nc;
    if (m_chunk == 0 || n_chunk == 0 ||
        (m_chunk % 32) != 0 || (n_chunk % 32) != 0 ||
        (size_t) half_n % n_chunk != 0 || n_chunk > (size_t) half_n) {
        return false;
    }
    if (act_threads <= 0 || act_threads > n_threads) act_threads = n_threads;
    const size_t exact = htp_mm_hmx_get_2d_vtcm_size_n(wtype, (uint32_t) k, m_chunk, n_chunk,
                                                       pipeline, (uint32_t) act_threads, (uint32_t) aligned_tile,
                                                       bias_size, tiled, 4u);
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
    kp->vtcm_bias_size    = (int32_t) bias_size;
    kp->div_n_act_threads = init_fastdiv_values(act_threads);
    kp->div_ne00_padded   = init_fastdiv_values(k);
    kp->div_ne12_ne1      = init_fastdiv_values(m);
    kp->div_ne1           = init_fastdiv_values(m);
    kp->div_r2            = init_fastdiv_values(1);
    kp->div_r3            = init_fastdiv_values(1);
    kp->div_ne12          = init_fastdiv_values(1);
    kp->epi_mode          = HTP_MM_EPI_VAE_FFN_SWIGLU;
    kp->epi_dim           = half_n;
    return true;
}

static void init_inputs(int k, int half_n, int m, bool tiled) {
    const int n = 2 * half_n;
    const int nkt = k / 32;
    memset(g_weight, 0, (size_t) n * (size_t) k * sizeof(__fp16));
    for (int col = 0; col < n; ++col) {
        const uint16_t vb = fp16_bits(enc_col_val(col));
        if (tiled) {
            const int ct = col / 32;
            const int r  = col % 32;
            // Tile (ct, kt=0) of the pre-tiled F16 layout: word r holds the
            // k-pair for output row r.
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
    for (int c = 0; c < n; ++c) {
        g_bias[c] = ((float) (xorshift32() & 0xFFFFu) / 32768.0f - 1.0f) * 1.5f;
    }
}

static void init_case(ffn_case_t * tc, int k, int half_n, int m, bool tiled) {
    memset(tc, 0, sizeof(*tc));
    const int n = 2 * half_n;
    tc->k = k; tc->half_n = half_n; tc->m = m;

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

    tc->dst.type  = HTP_TYPE_F32;
    tc->dst.data  = (uint64_t) (uintptr_t) g_dst;
    tc->dst.ne[0] = (uint32_t) half_n; tc->dst.ne[1] = (uint32_t) m;
    tc->dst.ne[2] = 1; tc->dst.ne[3] = 1;
    tc->dst.nb[0] = sizeof(float);
    tc->dst.nb[1] = (uint32_t) (half_n * (int) sizeof(float));
    tc->dst.nb[2] = tc->dst.nb[1] * (uint32_t) m;
    tc->dst.nb[3] = tc->dst.nb[2];
    tc->dst.size  = (uint32_t) ((size_t) m * (size_t) half_n * sizeof(float));
}

static int run_case(struct htp_context * ctx, ffn_case_t * tc) {
    struct htp_ops_context octx;
    memset(&octx, 0, sizeof(octx));
    octx.ctx           = ctx;
    octx.op            = HTP_OP_MUL_MAT_QK_NORM;
    octx.n_threads     = 4;
    octx.n_threads_div = init_fastdiv_values(4);
    octx.src[0]        = &tc->src0;
    octx.src[1]        = &tc->act;
    octx.src[2]        = &tc->bias;
    octx.dsts[0]       = &tc->dst;
    memcpy(octx.kernel_params, &tc->kp, sizeof(tc->kp));
    return op_matmul_qk_norm(&octx);
}

// Unfused reference: production output store (widen + bias) per 32-row block
// and 64-column chunk, then production fast-sigmoid SILU and multiply.
static void build_reference(int k, int half_n, int m) {
    const int n = 2 * half_n;
    const int ref_cols = 64;
    for (int rt = 0; rt < m; rt += 32) {
        const int n_rows = (m - rt < 32) ? (m - rt) : 32;
        for (int nc = 0; nc < n; nc += ref_cols) {
            const int n_cols = ref_cols;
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
                (uint32_t) n, 0, (uint32_t) n_cols, 0, 1.0f, 1.0f);
        }
        for (int r = 0; r < n_rows; ++r) {
            const float * w1row = g_ref_tmp + (size_t) r * (size_t) n;
            for (int c = 0; c < half_n; ++c) {
                g_row_gate[c] = w1row[c];
                g_row_up[c]   = w1row[half_n + c];
            }
            hvx_sigmoid_f32_aa((uint8_t *) g_row_silu, (const uint8_t *) g_row_gate, (uint32_t) half_n);
            hvx_mul_f32_aaa((uint8_t *) g_row_silu, (const uint8_t *) g_row_gate,
                            (const uint8_t *) g_row_silu, (uint32_t) half_n);
            hvx_mul_f32_aaa((uint8_t *) g_row_out, (const uint8_t *) g_row_silu,
                            (const uint8_t *) g_row_up, (uint32_t) half_n);
            memcpy(g_ref_out + (size_t) (rt + r) * (size_t) half_n,
                   g_row_out, (size_t) half_n * sizeof(float));
        }
    }
}

static int run_and_check(struct htp_context * ctx, int k, int half_n, int m,
                         int force_mc, int force_nc, bool tiled) {
    const int n = 2 * half_n;
    init_inputs(k, half_n, m, tiled);
    ffn_case_t tc;
    init_case(&tc, k, half_n, m, tiled);
    if (!build_kparams(&tc.kp, k, half_n, m, force_mc, force_nc, tiled)) {
        printf("FAIL: build_kparams k=%d half=%d m=%d mc=%d nc=%d tiled=%d\n",
               k, half_n, m, force_mc, force_nc, (int) tiled);
        return 1;
    }
    memset(g_dst, 0xA5, sizeof(g_dst));
    memset(g_ref_out, 0x5A, sizeof(g_ref_out));
    build_reference(k, half_n, m);

    const int st = run_case(ctx, &tc);
    if (st != HTP_STATUS_OK) {
        printf("FAIL: op status %d k=%d half=%d m=%d mc=%d nc=%d tiled=%d\n",
               st, k, half_n, m, (int) tc.kp.m_chunk, (int) tc.kp.n_chunk, (int) tiled);
        return 1;
    }
    const size_t used_floats = (size_t) m * (size_t) half_n;
    if (memcmp(g_dst, g_ref_out, used_floats * sizeof(float)) != 0) {
        for (size_t i = 0; i < used_floats; ++i) {
            if (memcmp(&g_dst[i], &g_ref_out[i], sizeof(float)) != 0) {
                const int r = (int) (i / (size_t) half_n);
                const int c = (int) (i % (size_t) half_n);
                printf("FAIL: mismatch k=%d half=%d m=%d mc=%d nc=%d tiled=%d r=%d c=%d got=%a exp=%a\n",
                       k, half_n, m, (int) tc.kp.m_chunk, (int) tc.kp.n_chunk, (int) tiled, r, c,
                       g_dst[i], g_ref_out[i]);
                break;
            }
        }
        return 1;
    }
    // Canary past the valid dst region.
    for (size_t b = used_floats * sizeof(float); b < sizeof(g_dst); ++b) {
        if (((const uint8_t *) g_dst)[b] != 0xA5) {
            printf("FAIL: dst canary k=%d half=%d m=%d byte=%zu\n", k, half_n, m, b);
            return 1;
        }
    }
    (void) n;
    printf("PASS [v%d] k=%d N=%d m=%d mc=%d nc=%d tiled=%d (bit-exact, canaries clean)\n",
           __HVX_ARCH__, k, 2 * half_n, m, (int) tc.kp.m_chunk, (int) tc.kp.n_chunk, (int) tiled);
    return 0;
}


// Scalar reference of ggml_hexagon_repack_f16_tiled_range: a pure permutation
// of fp16 pairs; byte-identical to the device raw-weight tile conversion
// (convert_f16_weight_to_fp16_tiles_task) exercised below through the raw op
// path. Rows are output columns (nrows multiple of 32), k in fp16 pairs.
static void ref_repack_f16_tiled(uint8_t * dst, const uint8_t * src, int k, int nrows) {
    const size_t row_bytes = (size_t) k * sizeof(__fp16);
    const size_t row_words = row_bytes / 4;
    const int n_k_tiles    = k / 32;
    const int n_pairs      = n_k_tiles / 2;
    const bool has_tail    = (n_k_tiles & 1) != 0;
    const uint32_t * src32 = (const uint32_t *) src;
    uint32_t *       dst32 = (uint32_t *) dst;
    for (int s = 0; s < nrows / 32; ++s) {
        const uint32_t * s_strip = src32 + (size_t) s * 32 * row_words;
        uint32_t *       d_strip = dst32 + (size_t) s * 32 * row_words;
        for (int p = 0; p < n_pairs; ++p) {
            for (int r = 0; r < 32; ++r) {
                for (int c = 0; c < 32; ++c) {
                    d_strip[(size_t) p * 1024 + (size_t) c * 32 + r] = s_strip[(size_t) r * row_words + (size_t) p * 32 + c];
                }
            }
        }
        if (has_tail) {
            for (int r = 0; r < 32; ++r) {
                for (int c = 0; c < 16; ++c) {
                    d_strip[(size_t) n_pairs * 1024 + (size_t) c * 32 + r] = s_strip[(size_t) r * row_words + (size_t) n_pairs * 32 + c];
                }
            }
        }
    }
}

static uint8_t g_wraw[512 * 256 * 2] __attribute__((aligned(128)));
static uint8_t g_wtiled[512 * 256 * 2] __attribute__((aligned(128)));

static int run_raw_tiled_parity(struct htp_context * ctx, int k, int half_n, int m) {
    const int n = 2 * half_n;
    if ((size_t) n * k * 2 > sizeof(g_wraw)) {
        printf("FAIL: parity buffers too small k=%d n=%d\n", k, n);
        return 1;
    }
    __fp16 * wraw16 = (__fp16 *) g_wraw;
    for (int col = 0; col < n; ++col) {
        for (int kk = 0; kk < k; ++kk) {
            const __fp16 v = (__fp16) ((((col * 13 + kk * 7) % 29) - 14) * 0.01f);
            wraw16[(size_t) col * k + kk] = v;
        }
    }
    ref_repack_f16_tiled(g_wtiled, g_wraw, k, n);
    for (int r = 0; r < m; ++r) {
        for (int kk = 0; kk < k; ++kk) {
            g_act[(size_t) r * k + kk] = (float) ((((r * 11 + kk * 5) % 23) - 11) * 0.02f);
        }
    }
    g_rng = 0x1234567u;
    for (int c = 0; c < n; ++c) {
        g_bias[c] = ((float) (xorshift32() & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f;
    }

    g_dot_mode = 1;
    ffn_case_t raw_tc, tiled_tc;
    init_case(&raw_tc, k, half_n, m, false);
    raw_tc.src0.data = (uint64_t) (uintptr_t) g_wraw;
    if (!build_kparams(&raw_tc.kp, k, half_n, m, 0, 0, false)) {
        printf("FAIL: parity raw kparams k=%d half=%d m=%d\n", k, half_n, m);
        g_dot_mode = 0;
        return 1;
    }
    memset(g_dst, 0xA5, sizeof(g_dst));
    int st = run_case(ctx, &raw_tc);
    if (st != HTP_STATUS_OK) {
        printf("FAIL: parity raw op status %d k=%d half=%d m=%d\n", st, k, half_n, m);
        g_dot_mode = 0;
        return 1;
    }
    static float raw_out[(size_t) T_MAX_M * T_MAX_HALF + 64];
    memcpy(raw_out, g_dst, sizeof(raw_out));

    init_case(&tiled_tc, k, half_n, m, true);
    tiled_tc.src0.data = (uint64_t) (uintptr_t) g_wtiled;
    if (!build_kparams(&tiled_tc.kp, k, half_n, m, 0, 0, true)) {
        printf("FAIL: parity tiled kparams k=%d half=%d m=%d\n", k, half_n, m);
        g_dot_mode = 0;
        return 1;
    }
    memset(g_dst, 0xA5, sizeof(g_dst));
    st = run_case(ctx, &tiled_tc);
    g_dot_mode = 0;
    if (st != HTP_STATUS_OK) {
        printf("FAIL: parity tiled op status %d k=%d half=%d m=%d\n", st, k, half_n, m);
        return 1;
    }
    const size_t used = (size_t) m * half_n;
    if (memcmp(raw_out, g_dst, used * sizeof(float)) != 0) {
        for (size_t i = 0; i < used; ++i) {
            if (memcmp(&raw_out[i], &g_dst[i], sizeof(float)) != 0) {
                printf("FAIL: raw/tiled parity mismatch k=%d half=%d m=%d r=%zu c=%zu raw=%a tiled=%a\n",
                       k, half_n, m, i / half_n, i % half_n, raw_out[i], g_dst[i]);
                break;
            }
        }
        return 1;
    }
    printf("PASS [v%d] raw/tiled parity k=%d N=%d m=%d raw(mc=%d,nc=%d) tiled(mc=%d,nc=%d) bit-exact\n",
           __HVX_ARCH__, k, n, m, (int) raw_tc.kp.m_chunk, (int) raw_tc.kp.n_chunk,
           (int) tiled_tc.kp.m_chunk, (int) tiled_tc.kp.n_chunk);
    return 0;
}

static int run_negative_guards(struct htp_context * ctx) {
    int failures = 0;
    init_inputs(64, 128, 37, true);
    ffn_case_t base;
    init_case(&base, 64, 128, 37, true);
    if (!build_kparams(&base.kp, 64, 128, 37, 32, 64, true)) {
        printf("FAIL: guard base kparams\n");
        return 1;
    }
    memset(g_dst, 0xA5, sizeof(g_dst));

    // Missing bias pointer.
    {
        ffn_case_t tc = base;
        tc.bias.data = 0;
        if (run_case(ctx, &tc) == HTP_STATUS_OK) { printf("FAIL: guard missing bias\n"); failures++; }
    }
    // Bias width mismatch.
    {
        ffn_case_t tc = base;
        tc.bias.ne[0] = 128;
        if (run_case(ctx, &tc) == HTP_STATUS_OK) { printf("FAIL: guard bias width\n"); failures++; }
    }
    // Wrong weight type.
    {
        ffn_case_t tc = base;
        tc.src0.type = HTP_TYPE_F32;
        if (run_case(ctx, &tc) == HTP_STATUS_OK) { printf("FAIL: guard weight type\n"); failures++; }
    }
    // Unaligned destination.
    {
        ffn_case_t tc = base;
        tc.dst.data += 4;
        if (run_case(ctx, &tc) == HTP_STATUS_OK) { printf("FAIL: guard dst align\n"); failures++; }
    }
    // Wrong epilogue mode.
    {
        ffn_case_t tc = base;
        tc.kp.epi_mode = HTP_MM_EPI_QK_RMS_NORM;
        if (run_case(ctx, &tc) == HTP_STATUS_OK) { printf("FAIL: guard epi mode\n"); failures++; }
    }
    // Non-pipelined params.
    {
        ffn_case_t tc = base;
        tc.kp.pipeline = 0;
        if (run_case(ctx, &tc) == HTP_STATUS_OK) { printf("FAIL: guard pipeline\n"); failures++; }
    }
    // n_chunk not dividing N/2.
    {
        ffn_case_t tc = base;
        tc.kp.n_chunk = 96;
        if (run_case(ctx, &tc) == HTP_STATUS_OK) { printf("FAIL: guard n_chunk divisor\n"); failures++; }
    }
    // Extended pointer (>= 4 GiB) rejected before dereference.
    {
        ffn_case_t tc = base;
        tc.act.data |= (1ULL << 32);
        if (run_case(ctx, &tc) == HTP_STATUS_OK) { printf("FAIL: guard extended act\n"); failures++; }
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
    // The simulator maps VTCM at the strap address (register bits [31:16]);
    // VMEM (vscatter/vgather) weight conversion instructions require it.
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

    int failures = 0;

    // Production chunk plans for the Video VAE FFN linears under the 8 MiB
    // VTCM budget (64-bit host solver; matches the device trace vtcm values
    // for the row-major plans and the observed pre-tiled plans). The tiled
    // w1 swiglu plan (mc=1408,nc=128, 4 dst buffers) must fit the budget.
    {
        struct prod_plan { int k; int n; int ndst; size_t mc; size_t nc; const char * name; };
        const struct prod_plan plans[] = {
            { 2048, 16384, 4, 1408, 128, "w1_swiglu_tiled" },
            { 8192, 2048,  2,  416,  32, "w2_tiled" },
            { 2048, 6144,  2, 1280, 224, "to_qkv_tiled" },
            { 2048, 2048,  2, 1280, 224, "to_out_tiled" },
        };
        for (size_t i = 0; i < sizeof(plans) / sizeof(plans[0]); ++i) {
            const size_t bias_size = hex_round_up((size_t) plans[i].n * sizeof(float), 128);
            const int vb = (int) htp_mm_hmx_get_2d_vtcm_size_n(HTP_TYPE_F16, (uint32_t) plans[i].k,
                plans[i].mc, plans[i].nc, true, 4, 0, bias_size, true, (uint32_t) plans[i].ndst);
            printf("TILED PLAN %-16s mc=%zu nc=%zu vtcm=%d budget=%zu\n",
                   plans[i].name, plans[i].mc, plans[i].nc, vb, sizeof(g_vtcm));
            if (vb <= 0 || vb > (int) sizeof(g_vtcm)) {
                printf("FAIL: tiled plan exceeds VTCM budget: %s\n", plans[i].name);
                failures++;
            }
        }
    }

    const struct {
        int k;
        int half_n;
        int m;
        int force_mc;
        int force_nc;
        bool tiled;
    } cases[] = {
        { 64,  128,  37,  32, 32,  true  },
        { 96,  128,  65,  32, 64,  true  },
        { 128, 256,  70,  32, 128, true  },
        { 64,  128,  37,  32, 64,  false },
        { 96,  128,  65,  32, 64,  false },
        { 128, 256,  70,  32, 128, false },
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        failures += run_and_check(&ctx, cases[i].k, cases[i].half_n, cases[i].m,
                                  cases[i].force_mc, cases[i].force_nc, cases[i].tiled);
    }
    failures += run_raw_tiled_parity(&ctx, 96, 256, 70);
    failures += run_raw_tiled_parity(&ctx, 160, 256, 65);
    failures += run_raw_tiled_parity(&ctx, 64, 128, 33);
    failures += run_raw_tiled_parity(&ctx, 128, 512, 70);
    if (failures == 0) printf("PASS [v%d] raw/tiled F16 layout parity\n", __HVX_ARCH__);
    failures += run_negative_guards(&ctx);

    if (failures == 0) {
        printf("PASS: test_h3_v7_pretile_sim\n");
        return 0;
    }
    printf("FAIL: %d failures\n", failures);
    return 1;
}
