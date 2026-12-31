// Hexagon simulator bit-exactness test for HTP ROPE_APPLY (rope-apply-ops.c).
//
// Exercises the production op_rope_apply() path on the exact MiniMax-H3 shapes
// (partial RoPE: rot_dim=96 in head_dim=128, rot_dim=48 in head_dim=64) plus
// generic non-aligned / full-width / f16-dst cases, and reports per-lane bit
// agreement against scalar FP32 reference formulas.
//
// Two reference semantics are tracked:
//   SEP   : round(round(x*c) +/- round(y*s))        (HVX separate-rounded ops)
//   FMA_Y : round((x*c) +/- round(y*s)) exact sum   (scalar Hexagon `sfmpy` +
//           `+= sfmpy` contiguous contraction, i.e. fmaf(x, c, +/- round(y*s)))

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "sim-stubs.h"

static uint64_t g_dma_bytes = 0;
void sim_dma_record(size_t bytes) { g_dma_bytes += (uint64_t) bytes; }
void sim_dma_record_src(dma_addr_t src) { (void) src; }
bool hmx_queue_push(hmx_queue_t q, struct hmx_queue_desc d) { (void) q; (void) d; return true; }
void hmx_queue_pop(hmx_queue_t q) { (void) q; }
void hmx_queue_flush(hmx_queue_t q) { (void) q; }

#define sim_dma_record_src sim_dma_record_src
#include "rope-apply-ops.c"

bool work_queue_run_async(work_queue_t q, work_queue_func_t fn, void * data, unsigned int n_workers) {
    (void) q;
    for (unsigned int i = 0; i < n_workers; ++i) {
        fn(n_workers, i, data);
    }
    return true;
}

// ---------------------------------------------------------------- test buffers
#define MAX_VTCM_BYTES (1u << 20)
#define MAX_X_BYTES    (1u << 20)
#define MAX_DST_BYTES  (1u << 20)
#define MAX_PE_BYTES   (64u << 10)

static uint8_t g_vtcm[MAX_VTCM_BYTES] __attribute__((aligned(128)));
static float   g_xbuf[MAX_X_BYTES / 4] __attribute__((aligned(128)));
static uint8_t g_dstbuf[MAX_DST_BYTES] __attribute__((aligned(128)));
static float   g_pebuf[MAX_PE_BYTES / 4] __attribute__((aligned(128)));

static uint32_t g_rng = 0x12345678u;
static uint32_t rng32(void) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return g_rng;
}
// Finite normal floats spread over a wide exponent range, with full mantissas.
static float rndf(void) {
    union { uint32_t u; float f; } v;
    v.u = (rng32() & 0x807fffffu) | (((rng32() % 26u) + 113u) << 23);
    return v.f;
}
// Values in [-1, 1) with full mantissas and a wide range of small magnitudes.
static float rnd_unit(void) {
    union { uint32_t u; float f; } v;
    v.u = (rng32() & 0x807fffffu) | (((rng32() % 9u) + 119u) << 23);
    float f = v.f;
    if (f > 1.0f) f = 1.0f;
    if (f < -1.0f) f = -1.0f;
    return f;
}

static int same_f(float a, float b) {
    uint32_t ua, ub;
    memcpy(&ua, &a, 4);
    memcpy(&ub, &b, 4);
    return ua == ub;
}
static float mulf(float a, float b) { return (float) ((double) a * (double) b); }
static float addf(float a, float b) { return (float) ((double) a + (double) b); }
static float subf(float a, float b) { return (float) ((double) a - (double) b); }

// o0 = x*c - y*s, o1 = x*s + y*c
static float ref_o0_sep(float x, float c, float y, float s) {
    return subf(mulf(x, c), mulf(y, s));
}
static float ref_o0_fma_y(float x, float c, float y, float s) {
    const float q = mulf(y, s);
    return (float) ((double) x * (double) c - (double) q);
}
static float ref_o0_fused(float x, float c, float y, float s) {
    return (float) ((double) x * (double) c - (double) y * (double) s);
}
static float ref_o1_sep(float x, float c, float y, float s) {
    return addf(mulf(x, s), mulf(y, c));
}
static float ref_o1_fma_y(float x, float c, float y, float s) {
    const float q = mulf(y, c);
    return (float) ((double) x * (double) s + (double) q);
}
static float ref_o1_fused(float x, float c, float y, float s) {
    return (float) ((double) x * (double) s + (double) y * (double) c);
}

struct rope_case {
    const char * name;
    uint32_t rot_dim;   // sliced rope width (ne0 of src0 / dst)
    uint32_t head_dim;  // full head width of the parent tensor
    uint32_t heads;
    uint32_t seq;
    uint32_t batch;
    uint32_t n_threads;
    uint32_t dst_f16;
};

static void init_ctx(struct htp_context * ctx, dma_queue * dmas) {
    memset(ctx, 0, sizeof(*ctx));
    ctx->vtcm_base     = g_vtcm;
    ctx->vtcm_size     = sizeof(g_vtcm);
    ctx->n_threads     = 4;
    ctx->n_threads_div = init_fastdiv_values(4);
    for (int i = 0; i < 4; ++i) {
        dmas[i].head = 0;
        dmas[i].tail = 0;
        ctx->dma[i]  = &dmas[i];
    }
    ctx->mdev.count = 1;
}

static bool build_kparams(const struct rope_case * tc, struct htp_rope_apply_kernel_params * kp,
                          size_t vtcm_size) {
    const uint32_t ne0    = tc->rot_dim;
    const uint32_t ne1    = tc->heads;
    const uint32_t ne2    = tc->seq;
    const size_t   row_bytes      = (size_t) ne0 * sizeof(float);
    const size_t   spad_bytes     = (row_bytes + 127) & ~(size_t) 127;
    const bool     dst_f16        = tc->dst_f16 != 0;
    const size_t   dst_row_bytes  = dst_f16 ? (size_t) ne0 * sizeof(uint16_t) : row_bytes;
    const size_t   spad_dst_bytes = (dst_row_bytes + 127) & ~(size_t) 127;
    const uint32_t n_rows         = ne1 * ne2 * tc->batch;
    const uint32_t n_tok          = ne2 * tc->batch;
    const uint32_t tok_per        = (n_tok + tc->n_threads - 1) / tc->n_threads;

    memset(kp, 0, sizeof(*kp));
    kp->n_threads          = tc->n_threads;
    kp->n_rows             = n_rows;
    kp->n_rows_per_thread  = tok_per * ne1;
    kp->ne0                = ne0;
    kp->half_dim           = ne0 / 2;
    kp->ne2                = ne2;
    kp->ne1                = ne1;
    kp->interleaved        = 0;
    kp->src0_row_stride    = tc->head_dim * (uint32_t) sizeof(float);
    kp->src0_tok_stride    = tc->heads * tc->head_dim * (uint32_t) sizeof(float);
    kp->src0_bat_stride    = tc->seq * tc->heads * tc->head_dim * (uint32_t) sizeof(float);
    kp->pe_row_stride      = kp->half_dim * 16u;
    kp->pe_mat_stride      = 16u;
    kp->pe_nb0             = 4u;
    kp->pe_nb1             = 8u;
    kp->spad_row_bytes     = (uint32_t) spad_bytes;
    kp->spad_dst_row_bytes = (uint32_t) spad_dst_bytes;
    kp->dst_row_bytes      = (uint32_t) dst_row_bytes;
    kp->dst_is_f16         = dst_f16 ? 1u : 0u;
    kp->tok_tile           = 1;
    kp->vtcm_bytes         = htp_rope_apply_vtcm_half_bytes(kp) * kp->n_threads * 2;
    const bool can_tile    = kp->n_threads > 0 && ne2 >= 2 &&
                             kp->src0_row_stride == row_bytes && spad_bytes == row_bytes &&
                             spad_dst_bytes == dst_row_bytes &&
                             kp->src0_tok_stride >= (size_t) ne1 * row_bytes;
    if (can_tile) {
        for (uint32_t t = HTP_ROPE_APPLY_MAX_TOK_TILE; t > 1; t--) {
            kp->tok_tile = t;
            const size_t bytes = (size_t) htp_rope_apply_vtcm_half_bytes(kp) * kp->n_threads * 2;
            if (bytes <= vtcm_size) {
                kp->vtcm_bytes = (uint32_t) bytes;
                return true;
            }
        }
        kp->tok_tile   = 1;
        kp->vtcm_bytes = (uint32_t) htp_rope_apply_vtcm_half_bytes(kp) * kp->n_threads * 2;
    }
    return true;
}

struct stats {
    uint64_t o0_sep, o0_fma, o0_fused;
    uint64_t o1_sep, o1_fma, o1_fused;
    uint64_t total;   // total output elements (both halves)
    float max_err_sep;
    float max_err_fma;
    uint64_t nan_inf;
    uint64_t bad_mix;
};

static int run_case(struct htp_context * ctx, dma_queue * dmas, const struct rope_case * tc,
                    struct stats * st) {
    const uint32_t hd = tc->head_dim;
    const uint32_t h  = tc->heads;
    const uint32_t seq = tc->seq;
    const uint32_t bat = tc->batch;
    const uint32_t rot = tc->rot_dim;
    const uint32_t half = rot / 2;
    const size_t x_elems = (size_t) hd * h * seq * bat;
    const size_t dst_esize = tc->dst_f16 ? 2 : 4;
    const size_t dst_elems = (size_t) rot * seq * h * bat;

    memset(g_vtcm, 0xCD, sizeof(g_vtcm));
    memset(g_dstbuf, 0xA5, sizeof(g_dstbuf));
    memset(g_pebuf, 0, sizeof(g_pebuf));

    for (size_t i = 0; i < x_elems; ++i) {
        g_xbuf[i] = rndf();
    }
    for (uint32_t t = 0; t < seq; ++t) {
        for (uint32_t j = 0; j < half; ++j) {
            float c = rnd_unit();
            float s = rnd_unit();
            float * m = &g_pebuf[(size_t) t * half * 4 + j * 4];
            m[0] = c;
            m[1] = -s;
            m[2] = s;
            m[3] = c;
        }
    }

    struct htp_tensor src0, pe, dst;
    memset(&src0, 0, sizeof(src0));
    memset(&pe, 0, sizeof(pe));
    memset(&dst, 0, sizeof(dst));
    src0.type = HTP_TYPE_F32;
    src0.data = (uint64_t) (uintptr_t) g_xbuf;
    src0.ne[0] = rot; src0.ne[1] = h; src0.ne[2] = seq; src0.ne[3] = bat;
    src0.nb[0] = 4;
    src0.nb[1] = hd * 4u;
    src0.nb[2] = h * hd * 4u;
    src0.nb[3] = seq * h * hd * 4u;
    pe.type = HTP_TYPE_F32;
    pe.data = (uint64_t) (uintptr_t) g_pebuf;
    pe.ne[0] = 2; pe.ne[1] = 2; pe.ne[2] = half; pe.ne[3] = seq;
    pe.nb[0] = 4; pe.nb[1] = 8; pe.nb[2] = 16; pe.nb[3] = half * 16u;
    dst.type = tc->dst_f16 ? HTP_TYPE_F16 : HTP_TYPE_F32;
    dst.data = (uint64_t) (uintptr_t) g_dstbuf;
    dst.ne[0] = rot; dst.ne[1] = seq; dst.ne[2] = h * bat; dst.ne[3] = 1;
    dst.nb[0] = dst_esize;
    dst.nb[1] = (uint64_t) rot * dst_esize;
    dst.nb[2] = (uint64_t) rot * seq * dst_esize;
    dst.nb[3] = (uint64_t) rot * seq * h * bat * dst_esize;

    struct htp_rope_apply_kernel_params kp;
    build_kparams(tc, &kp, ctx->vtcm_size);

    for (int i = 0; i < 4; ++i) {
        dmas[i].head = 0;
        dmas[i].tail = 0;
    }
    for (int i = 0; i <= HTP_MAX_NTHREADS; ++i) {
        ctx->trace[i].count = 0;
        ctx->trace[i].max_events = 0;
        ctx->trace[i].events = NULL;
    }
    struct htp_ops_context octx;
    memset(&octx, 0, sizeof(octx));
    octx.ctx      = ctx;
    octx.op       = HTP_OP_ROPE_APPLY;
    octx.src[0]   = &src0;
    octx.src[1]   = &pe;
    octx.dst      = &dst;
    memcpy(octx.kernel_params, &kp, sizeof(kp));
    const int status = op_rope_apply(&octx);
    if (status != HTP_STATUS_OK) {
        printf("FAIL [%s] status=%d\n", tc->name, status);
        return 1;
    }

    // Reference check per output element.
    for (uint32_t b = 0; b < bat; ++b) {
        for (uint32_t head = 0; head < h; ++head) {
            for (uint32_t t = 0; t < seq; ++t) {
                const float * xrow = &g_xbuf[((size_t) b * seq * h + t * h + head) * hd];
                const float * pe_row = &g_pebuf[(size_t) t * half * 4];
                for (uint32_t j = 0; j < half; ++j) {
                    const float x0 = xrow[j];
                    const float y0 = xrow[j + half];
                    const float c  = pe_row[j * 4 + 0];
                    const float s  = pe_row[j * 4 + 2];
                    const float e0_sep = ref_o0_sep(x0, c, y0, s);
                    const float e0_fma = ref_o0_fma_y(x0, c, y0, s);
                    const float e0_fus = ref_o0_fused(x0, c, y0, s);
                    const float e1_sep = ref_o1_sep(x0, c, y0, s);
                    const float e1_fma = ref_o1_fma_y(x0, c, y0, s);
                    const float e1_fus = ref_o1_fused(x0, c, y0, s);
                    // Golden baseline: full 32-lane chunks are separate-rounded
                    // HVX; the sub-32 remainder was the contracted scalar FMA.
                    const int fma_lane = (j >= (half & ~31u));
                    float got0, got1;
                    const size_t off0 = ((size_t) (b * h + head) * seq + t) * rot + j;
                    const size_t off1 = ((size_t) (b * h + head) * seq + t) * rot + half + j;
                    if (tc->dst_f16) {
                        const uint16_t * d16 = (const uint16_t *) g_dstbuf;
                        uint16_t v0 = d16[off0], v1 = d16[off1];
                        __fp16 h0, h1;
                        memcpy(&h0, &v0, 2);
                        memcpy(&h1, &v1, 2);
                        got0 = (float) h0;
                        got1 = (float) h1;
                        // Compare via the same fp32->fp16 rounding as ggml_cast.
                        const __fp16 r0s = (__fp16) e0_sep, r0f = (__fp16) e0_fma, r0u = (__fp16) e0_fus;
                        const __fp16 r1s = (__fp16) e1_sep, r1f = (__fp16) e1_fma, r1u = (__fp16) e1_fus;
                        uint16_t rs0, rf0, ru0, rs1, rf1, ru1;
                        memcpy(&rs0, &r0s, 2); memcpy(&rf0, &r0f, 2); memcpy(&ru0, &r0u, 2);
                        memcpy(&rs1, &r1s, 2); memcpy(&rf1, &r1f, 2); memcpy(&ru1, &r1u, 2);
                        st->o0_sep += (v0 == rs0);
                        st->o0_fma += (v0 == rf0);
                        st->o0_fused += (v0 == ru0);
                        st->o1_sep += (v1 == rs1);
                        st->o1_fma += (v1 == rf1);
                        st->o1_fused += (v1 == ru1);
                        const __fp16 x0m = fma_lane ? (__fp16) e0_fma : r0s;
                        const __fp16 x1m = fma_lane ? (__fp16) e1_fma : r1s;
                        uint16_t m0, m1;
                        memcpy(&m0, &x0m, 2); memcpy(&m1, &x1m, 2);
                        st->bad_mix += (v0 != m0) + (v1 != m1);
                        st->total += 2;
                        if (isnan(got0) || isinf(got0) || isnan(got1) || isinf(got1)) st->nan_inf++;
                    } else {
                        const float * d32 = (const float *) g_dstbuf;
                        got0 = d32[off0];
                        got1 = d32[off1];
                        st->o0_sep += same_f(got0, e0_sep);
                        st->o0_fma += same_f(got0, e0_fma);
                        st->o0_fused += same_f(got0, e0_fus);
                        st->o1_sep += same_f(got1, e1_sep);
                        st->o1_fma += same_f(got1, e1_fma);
                        st->o1_fused += same_f(got1, e1_fus);
                        st->bad_mix += !same_f(got0, fma_lane ? e0_fma : e0_sep);
                        st->bad_mix += !same_f(got1, fma_lane ? e1_fma : e1_sep);
                        st->total += 2;
                        float e = fabsf(got0 - e0_sep);
                        if (e > st->max_err_sep) st->max_err_sep = e;
                        e = fabsf(got0 - e0_fma);
                        if (e > st->max_err_fma) st->max_err_fma = e;
                        if (isnan(got0) || isinf(got0) || isnan(got1) || isinf(got1)) st->nan_inf++;
                    }
                }
            }
        }
    }

    // Canary: bytes past dst must remain untouched.
    const size_t used = dst_elems * dst_esize;
    for (size_t i = used; i < used + 64 && i < sizeof(g_dstbuf); ++i) {
        if (g_dstbuf[i] != 0xA5) {
            printf("FAIL [%s] canary at +%zu = 0x%02x\n", tc->name, i - used, g_dstbuf[i]);
            return 1;
        }
    }
    printf("CASE [%s] rot=%u hd=%u h=%u seq=%u bat=%u nth=%u f16=%u tile=%u | O0 sep=%llu fma=%llu fus=%llu | O1 sep=%llu fma=%llu fus=%llu | N=%llu bad_mix=%llu maxerr(sep)=%g fma=%g nan=%llu\n",
           tc->name, rot, hd, h, seq, bat, tc->n_threads, tc->dst_f16, kp.tok_tile,
           (unsigned long long) st->o0_sep, (unsigned long long) st->o0_fma, (unsigned long long) st->o0_fused,
           (unsigned long long) st->o1_sep, (unsigned long long) st->o1_fma, (unsigned long long) st->o1_fused,
           (unsigned long long) st->total, (unsigned long long) st->bad_mix,
           (double) st->max_err_sep, (double) st->max_err_fma, (unsigned long long) st->nan_inf);
    return 0;
}

int main(int argc, char ** argv) {
    (void) argv;
    const int all_refs = (argc > 1 && argv[1] && strcmp(argv[1], "--refs") == 0);

    dma_queue dmas[4];
    memset(dmas, 0, sizeof(dmas));
    struct htp_context ctx;
    init_ctx(&ctx, dmas);

    const struct rope_case cases[] = {
        // H3 production shapes: partial RoPE reading sliced views of the full head.
        { "dit_96of128",   96, 128, 32,  7, 1, 4, 0 },
        { "dit_96of128_b2",96, 128, 32, 16, 2, 4, 0 },
        { "vae_48of64",    48,  64, 32,  9, 1, 4, 0 },
        { "vae_48of64_b2", 48,  64, 32, 16, 2, 4, 0 },
        // Contiguous control shapes (identical data to strided ones).
        { "contig_96",     96,  96, 32,  7, 1, 4, 0 },
        { "contig_48",     48,  48, 32,  9, 1, 4, 0 },
        // Generic shapes: non-aligned tails, full width, packed tiling, f16 dst.
        { "full_128_tile", 128, 128,  8,  5, 1, 4, 0 },
        { "full_128_f16",  128, 128,  8,  5, 1, 4, 1 },
        { "part_96of128_f16", 96, 128, 8, 5, 1, 4, 1 },
        { "part_64of96",    64,  96,  4,  3, 1, 1, 0 },
        { "part_16of32",    16,  32,  4,  7, 2, 3, 0 },
        { "part_32of64",    32,  64,  4,  4, 1, 2, 0 },
        { "part_24of48",    24,  48,  6, 11, 1, 4, 0 },
        { "part_48of64_nth1", 48, 64, 4, 5, 1, 1, 0 },
        { "part_120of128", 120, 128,  4,  6, 1, 4, 0 },
    };

    int failures = 0;
    const int n_seeds = 3;
    for (int seed = 0; seed < n_seeds; ++seed) {
        g_rng = 0x12345678u ^ ((uint32_t) seed * 0x9E3779B9u);
        for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
            struct stats st;
            memset(&st, 0, sizeof(st));
            if (run_case(&ctx, dmas, &cases[ci], &st) != 0) {
                failures++;
                continue;
            }
            if (st.nan_inf != 0) {
                printf("FAIL [%s s%d] nan/inf=%llu\n", cases[ci].name, seed,
                       (unsigned long long) st.nan_inf);
                failures++;
            }
            (void) all_refs;
            if (st.bad_mix != 0) {
                printf("FAIL [%s s%d] bad_mix=%llu lanes differ from golden hybrid semantics\n",
                       cases[ci].name, seed, (unsigned long long) st.bad_mix);
                failures++;
            }
        }
    }

    if (failures == 0) printf("PASS: test_rope_apply_sim\n");
    else printf("FAILED: %d case(s) had failures\n", failures);
    return failures ? 1 : 0;
}
