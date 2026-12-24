// Hexagon simulator parity, edge-case, and cycle-timing test for
// op_ssm_conv_f32_direct() (prefill CONCAT+SSM_CONV+SiLU) and
// op_ssm_conv_f32_direct_snap() (speculative decode snapshots).

#include <hexagon_sim_timer.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sim-stubs.h"

// Include the production HTP kernel directly so the simulator exercises the
// exact compiled code path and disassembly.
#include "ssm-conv.c"

uint64_t g_sim_hvx_comp_cycles = 0;
int      g_sim_measure_comp    = 0;

__attribute__((noinline))
void work_queue_run(work_queue_t q, work_queue_func_t fn, void * data, unsigned int n_workers) {
    (void) q;
    static dma_queue               s_dma[4];
    static struct htp_thread_trace s_tr[4];
    work_queue_func_t volatile vfn = fn;
    for (unsigned int ith = 0; ith < n_workers; ++ith) {
        htp_thread_t th = { &s_dma[ith & 3u], &s_tr[ith & 3u] };
        vfn(&th, n_workers, ith, data);
    }
}

static uint8_t g_vtcm[4u * 1024u * 1024u] __attribute__((aligned(128)));

// Max benchmark buffers: C=8192, n_t=16 -> 8192*16*4 = 512 KiB (+ guard sentinels)
#define MAX_C  8192u
#define MAX_NT 24u
#define SENTINEL_WORDS 64u
#define SENTINEL_BITS  0x7fc0deadU

static float g_x_buf[MAX_NT * MAX_C + SENTINEL_WORDS]     __attribute__((aligned(128)));
static float g_w_buf[4u * MAX_C + SENTINEL_WORDS]         __attribute__((aligned(128)));
static float g_st_buf[3u * MAX_C + SENTINEL_WORDS]        __attribute__((aligned(128)));
static float g_dst_buf[MAX_NT * MAX_C + SENTINEL_WORDS]   __attribute__((aligned(128)));
static float g_snap_buf[8u * 3u * MAX_C + SENTINEL_WORDS] __attribute__((aligned(128)));
static float g_ref_buf[MAX_NT * 256u]                     __attribute__((aligned(128)));
static float g_ref_tail[3u * 256u]                        __attribute__((aligned(128)));

static int (*volatile g_op_fn)(struct htp_ops_context *) = op_ssm_conv;

static uint32_t g_rng = 0x12345678u;
static float next_f32(float scale) {
    uint32_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng = x;
    return ((float) (int32_t) (x >> 8) / (float) (1 << 23)) * scale;
}

static void fill_sentinels(float * buf, size_t n_floats) {
    uint32_t * u = (uint32_t *) (buf + n_floats);
    for (size_t i = 0; i < SENTINEL_WORDS; ++i) {
        u[i] = SENTINEL_BITS;
    }
}

static bool check_sentinels(const float * buf, size_t n_floats, const char * label) {
    const uint32_t * u = (const uint32_t *) (buf + n_floats);
    for (size_t i = 0; i < SENTINEL_WORDS; ++i) {
        if (u[i] != SENTINEL_BITS) {
            printf("FAIL [%s]: sentinel corrupted at +%zu (got 0x%08lx)\n",
                   label, i, (unsigned long) u[i]);
            return false;
        }
    }
    return true;
}

static double ref_silu_fp64(double x) {
    if (x <= -85.0) {
        return 0.0;
    }
    return x / (1.0 + exp(-x));
}

// Compute FP64 reference for direct mode:
//   x_trans: [n_t, C] (x[t * C + c])
//   w:       [4, C] channel-major (w[c * 4 + k])
//   st:      [3, C] channel-major (st[c * 3 + h])
//   out:     [C, n_t] (out[t * C + c])
static void ref_direct_fp64(
        const float * x, const float * w, const float * st,
        float * out, float * tail_state,
        uint32_t C, uint32_t n_t, bool silu, bool emit_tail) {
    for (uint32_t t = 0; t < n_t; ++t) {
        for (uint32_t c = 0; c < C; ++c) {
            double acc = 0.0;
            for (uint32_t k = 0; k < 4u; ++k) {
                int32_t src_t = (int32_t) t - 3 + (int32_t) k;
                double xv = (src_t < 0)
                    ? (double) st[(size_t) c * 3u + (size_t) (src_t + 3)]
                    : (double) x[(size_t) src_t * C + c];
                acc += xv * (double) w[(size_t) c * 4u + k];
            }
            out[(size_t) t * C + c] = (float) (silu ? ref_silu_fp64(acc) : acc);
        }
    }
    if (emit_tail && n_t >= 3u) {
        for (uint32_t c = 0; c < C; ++c) {
            for (uint32_t h = 0; h < 3u; ++h) {
                tail_state[(size_t) c * 3u + h] = x[(size_t) (n_t - 3u + h) * C + c];
            }
        }
    }
}

static bool run_direct_case(
        const char * label,
        uint32_t C, uint32_t n_t, uint32_t n_hvx,
        bool silu, bool in_place, bool emit_tail,
        bool extreme_range, size_t vtcm_limit) {
    volatile uint32_t v_C     = C;
    volatile uint32_t v_nt    = n_t;
    volatile uint32_t v_nhvx  = n_hvx;
    volatile uint32_t v_silu  = silu ? 1u : 0u;

    C     = v_C;
    n_t   = v_nt;
    n_hvx = v_nhvx;
    silu  = v_silu != 0u;

    // Populate inputs
    for (uint32_t t = 0; t < n_t; ++t) {
        for (uint32_t c = 0; c < C; ++c) {
            if (extreme_range && t == 0u) {
                // Sweep [-95, +95] + half-integers + exact boundary values
                if (c < 16u) {
                    static const float edge[16] = {
                        -95.0f, -85.5f, -85.0f, -84.5f, -20.0f, -3.5f, -1.5f, -0.5f,
                          0.0f,   0.5f,   1.5f,   3.5f,  17.5f, 18.0f, 50.0f, 95.0f
                    };
                    g_x_buf[(size_t) t * C + c] = edge[c];
                } else {
                    g_x_buf[(size_t) t * C + c] = -95.0f + 190.0f * (float) c / (float) (C - 1u);
                }
            } else {
                g_x_buf[(size_t) t * C + c] = next_f32(3.0f);
            }
        }
    }
    for (uint32_t c = 0; c < C; ++c) {
        for (uint32_t k = 0; k < 4u; ++k) {
            if (extreme_range) {
                g_w_buf[(size_t) c * 4u + k] = (k == 3u) ? 1.0f : 0.0f;
            } else {
                g_w_buf[(size_t) c * 4u + k] = next_f32(0.5f);
            }
        }
        for (uint32_t h = 0; h < 3u; ++h) {
            g_st_buf[(size_t) c * 3u + h] = extreme_range ? 0.0f : next_f32(2.0f);
        }
    }

    // Compute reference BEFORE potential in-place overwrite
    ref_direct_fp64(g_x_buf, g_w_buf, g_st_buf, g_ref_buf, g_ref_tail, C, n_t, silu, emit_tail);

    float * dst_ptr = in_place ? g_x_buf : g_dst_buf;
    if (!in_place) {
        memset(g_dst_buf, 0xA5, (size_t) n_t * C * sizeof(float));
    }
    fill_sentinels(dst_ptr, (size_t) n_t * C);
    if (emit_tail) {
        memset(g_snap_buf, 0x5A, (size_t) 3u * C * sizeof(float));
        fill_sentinels(g_snap_buf, (size_t) 3u * C);
    }

    struct htp_tensor t_src0 = { 0 };
    t_src0.data  = (uint64_t) (uintptr_t) g_x_buf;
    t_src0.type  = HTP_TYPE_F32;
    t_src0.ne[0] = n_t;
    t_src0.ne[1] = C;
    t_src0.ne[2] = 1;
    t_src0.ne[3] = 1;
    t_src0.nb[0] = (uint32_t) ((size_t) C * sizeof(float));
    t_src0.nb[1] = sizeof(float);

    struct htp_tensor t_src1 = { 0 };
    t_src1.data  = (uint64_t) (uintptr_t) g_w_buf;
    t_src1.type  = HTP_TYPE_F32;
    t_src1.ne[0] = 4;
    t_src1.ne[1] = C;
    t_src1.ne[2] = 1;
    t_src1.ne[3] = 1;
    t_src1.nb[0] = sizeof(float);
    t_src1.nb[1] = 4u * sizeof(float);

    struct htp_tensor t_src2 = { 0 };
    t_src2.data  = (uint64_t) (uintptr_t) g_st_buf;
    t_src2.type  = HTP_TYPE_F32;
    t_src2.ne[0] = 3;
    t_src2.ne[1] = C;
    t_src2.ne[2] = 1;
    t_src2.ne[3] = 1;
    t_src2.nb[0] = sizeof(float);
    t_src2.nb[1] = 3u * sizeof(float);

    struct htp_tensor t_dst = { 0 };
    t_dst.data  = (uint64_t) (uintptr_t) dst_ptr;
    t_dst.type  = HTP_TYPE_F32;
    t_dst.ne[0] = C;
    t_dst.ne[1] = n_t;
    t_dst.ne[2] = 1;
    t_dst.ne[3] = 1;
    t_dst.nb[0] = sizeof(float);
    t_dst.nb[1] = (uint32_t) ((size_t) C * sizeof(float));

    struct htp_tensor t_tail = { 0 };
    t_tail.data  = (uint64_t) (uintptr_t) g_snap_buf;
    t_tail.type  = HTP_TYPE_F32;
    t_tail.ne[0] = 3;
    t_tail.ne[1] = C;
    t_tail.ne[2] = 1;
    t_tail.ne[3] = 1;
    t_tail.nb[0] = sizeof(float);
    t_tail.nb[1] = 3u * sizeof(float);

    static dma_queue s_dma0;
    struct htp_context hctx = { 0 };
    hctx.vtcm_base   = g_vtcm;
    hctx.vtcm_size   = vtcm_limit;
    hctx.n_hvx       = n_hvx;
    hctx.n_hvx_div   = init_fastdiv_values(n_hvx);
    hctx.mdev.count  = 1;
    hctx.mdev.idx    = 0;
    hctx.dma[0]      = &s_dma0;

    struct htp_ops_context octx = { 0 };
    octx.ctx     = &hctx;
    octx.src[0]  = &t_src0;
    octx.src[1]  = &t_src1;
    octx.src[2]  = &t_src2;
    octx.dst     = &t_dst;
    octx.dsts[1] = emit_tail ? &t_tail : NULL;

    struct htp_ssm_conv_kernel_params kp = { 0 };
    kp.n_hvx   = n_hvx;
    kp.d_conv  = 4u;
    kp.d_inner = C;
    kp.n_t     = n_t;
    kp.n_s     = 1u;
    kp.silu    = silu ? 1u : 0u;
    kp.direct  = 1u;
    memcpy(octx.kernel_params, &kp, sizeof(kp));

    const int rc = g_op_fn(&octx);
    if (rc != HTP_STATUS_OK) {
        printf("FAIL [%s]: op_ssm_conv returned %d\n", label, rc);
        return false;
    }

    if (!check_sentinels(dst_ptr, (size_t) n_t * C, label)) {
        return false;
    }
    if (emit_tail && !check_sentinels(g_snap_buf, (size_t) 3u * C, label)) {
        return false;
    }

    double max_abs = 0.0, max_rel = 0.0;
    for (size_t i = 0; i < (size_t) n_t * C; ++i) {
        const float got = dst_ptr[i];
        const float ref = g_ref_buf[i];
        if (isnan(got) || isinf(got) || isnan(ref) || isinf(ref)) {
            printf("FAIL [%s]: NaN/Inf at idx %zu (got=%g ref=%g)\n", label, i, (double) got, (double) ref);
            return false;
        }
        const double ae = fabs((double) got - (double) ref);
        const double re = ae / (fabs((double) ref) + 1e-5);
        if (ae > max_abs) max_abs = ae;
        if (re > max_rel) max_rel = re;
    }

    const double abs_tol = silu ? 2.5e-5 : 2.0e-5;
    const double rel_tol = silu ? 1.5e-5 : 1.0e-5;
    if (max_abs > abs_tol && max_rel > rel_tol) {
        printf("FAIL [%s]: max_abs=%.3e max_rel=%.3e exceeds tol (%.1e / %.1e)\n",
               label, max_abs, max_rel, abs_tol, rel_tol);
        return false;
    }

    if (emit_tail && n_t >= 3u) {
        for (size_t i = 0; i < (size_t) 3u * C; ++i) {
            if (g_snap_buf[i] != g_ref_tail[i]) {
                printf("FAIL [%s]: tail state mismatch at %zu (got=%g ref=%g)\n",
                       label, i, (double) g_snap_buf[i], (double) g_ref_tail[i]);
                return false;
            }
        }
    }

    printf("  PASS %-28s C=%4lu n_t=%2lu nhvx=%lu silu=%d ip=%d tail=%d | max_abs=%.2e max_rel=%.2e\n",
           label, (unsigned long) C, (unsigned long) n_t, (unsigned long) n_hvx,
           (int) silu, (int) in_place, (int) emit_tail, max_abs, max_rel);
    return true;
}

static bool run_direct_snap_case(const char * label, uint32_t C, uint32_t n_t, uint32_t n_hvx, bool silu) {
    volatile uint32_t v_C = C, v_nt = n_t, v_nhvx = n_hvx;
    C = v_C; n_t = v_nt; n_hvx = v_nhvx;

    for (size_t i = 0; i < (size_t) n_t * C; ++i) g_x_buf[i]  = next_f32(3.0f);
    for (size_t i = 0; i < (size_t) 4u * C; ++i)  g_w_buf[i]  = next_f32(0.5f);
    for (size_t i = 0; i < (size_t) 3u * C; ++i)  g_st_buf[i] = next_f32(2.0f);

    ref_direct_fp64(g_x_buf, g_w_buf, g_st_buf, g_ref_buf, g_ref_tail, C, n_t, silu, true);

    memset(g_dst_buf, 0xA5, (size_t) n_t * C * sizeof(float));
    fill_sentinels(g_dst_buf, (size_t) n_t * C);
    const size_t snap_stride = (size_t) 3u * C * sizeof(float);
    memset(g_snap_buf, 0x5A, (size_t) n_t * snap_stride);
    fill_sentinels(g_snap_buf, (size_t) n_t * 3u * C);

    struct htp_tensor t_src0 = { 0 };
    t_src0.data = (uint64_t) (uintptr_t) g_x_buf;
    t_src0.type = HTP_TYPE_F32;
    t_src0.ne[0] = n_t; t_src0.ne[1] = C; t_src0.ne[2] = 1; t_src0.ne[3] = 1;
    t_src0.nb[0] = (uint32_t) ((size_t) C * sizeof(float));
    t_src0.nb[1] = sizeof(float);

    struct htp_tensor t_src1 = { 0 };
    t_src1.data = (uint64_t) (uintptr_t) g_w_buf;
    t_src1.type = HTP_TYPE_F32;
    t_src1.ne[0] = 4; t_src1.ne[1] = C; t_src1.ne[2] = 1; t_src1.ne[3] = 1;
    t_src1.nb[0] = sizeof(float); t_src1.nb[1] = 4u * sizeof(float);

    struct htp_tensor t_src2 = { 0 };
    t_src2.data = (uint64_t) (uintptr_t) g_st_buf;
    t_src2.type = HTP_TYPE_F32;
    t_src2.ne[0] = 3; t_src2.ne[1] = C; t_src2.ne[2] = 1; t_src2.ne[3] = 1;
    t_src2.nb[0] = sizeof(float); t_src2.nb[1] = 3u * sizeof(float);

    struct htp_tensor t_dst = { 0 };
    t_dst.data = (uint64_t) (uintptr_t) g_dst_buf;
    t_dst.type = HTP_TYPE_F32;
    t_dst.ne[0] = C; t_dst.ne[1] = n_t; t_dst.ne[2] = 1; t_dst.ne[3] = 1;
    t_dst.nb[0] = sizeof(float); t_dst.nb[1] = (uint32_t) ((size_t) C * sizeof(float));

    struct htp_tensor t_snap = { 0 };
    t_snap.data = (uint64_t) (uintptr_t) g_snap_buf;
    t_snap.type = HTP_TYPE_F32;
    t_snap.ne[0] = 3; t_snap.ne[1] = C; t_snap.ne[2] = n_t; t_snap.ne[3] = 1;
    t_snap.nb[0] = sizeof(float); t_snap.nb[1] = 3u * sizeof(float); t_snap.nb[2] = (uint32_t) snap_stride;

    static dma_queue s_dma0;
    struct htp_context hctx = { 0 };
    hctx.vtcm_base = g_vtcm; hctx.vtcm_size = sizeof(g_vtcm);
    hctx.n_hvx = n_hvx; hctx.n_hvx_div = init_fastdiv_values(n_hvx);
    hctx.mdev.count = 1; hctx.dma[0] = &s_dma0;

    struct htp_ops_context octx = { 0 };
    octx.ctx = &hctx;
    octx.src[0] = &t_src0; octx.src[1] = &t_src1; octx.src[2] = &t_src2;
    octx.dst = &t_dst; octx.dsts[1] = &t_snap;

    struct htp_ssm_conv_kernel_params kp = { 0 };
    kp.n_hvx = n_hvx; kp.d_conv = 4u; kp.d_inner = C; kp.n_t = n_t; kp.n_s = 1u;
    kp.silu = silu ? 1u : 0u; kp.direct = 2u; kp.snap_slots = n_t; kp.snap_stride = (uint32_t) snap_stride;
    memcpy(octx.kernel_params, &kp, sizeof(kp));

    const int rc = g_op_fn(&octx);
    if (rc != HTP_STATUS_OK) {
        printf("FAIL [%s]: direct_snap returned %d\n", label, rc);
        return false;
    }
    if (!check_sentinels(g_dst_buf, (size_t) n_t * C, label) ||
        !check_sentinels(g_snap_buf, (size_t) n_t * 3u * C, label)) {
        return false;
    }

    double max_abs = 0.0, max_rel = 0.0;
    for (size_t i = 0; i < (size_t) n_t * C; ++i) {
        const float got = g_dst_buf[i];
        const float ref = g_ref_buf[i];
        if (isnan(got) || isinf(got)) {
            printf("FAIL [%s]: NaN/Inf at %zu\n", label, i);
            return false;
        }
        const double ae = fabs((double) got - (double) ref);
        const double re = ae / (fabs((double) ref) + 1e-5);
        if (ae > max_abs) max_abs = ae;
        if (re > max_rel) max_rel = re;
    }
    if (max_abs > 2.5e-5 && max_rel > 1.5e-5) {
        printf("FAIL [%s]: max_abs=%.3e max_rel=%.3e\n", label, max_abs, max_rel);
        return false;
    }
    // Check slot 0 snapshot equals tail state [n_t-3, n_t-2, n_t-1]
    for (size_t i = 0; i < (size_t) 3u * C; ++i) {
        if (g_snap_buf[i] != g_ref_tail[i]) {
            printf("FAIL [%s]: snap[0] mismatch at %zu\n", label, i);
            return false;
        }
    }
    printf("  PASS %-28s C=%4lu n_t=%2lu nhvx=%lu silu=%d | max_abs=%.2e max_rel=%.2e\n",
           label, (unsigned long) C, (unsigned long) n_t, (unsigned long) n_hvx, (int) silu, max_abs, max_rel);
    return true;
}

static void bench_direct(const char * label, uint32_t C, uint32_t n_t, uint32_t n_hvx, bool silu, uint32_t direct_mode) {
    volatile uint32_t v_C = C, v_nt = n_t, v_nhvx = n_hvx;
    C = v_C; n_t = v_nt; n_hvx = v_nhvx;

    for (size_t i = 0; i < (size_t) n_t * C; ++i) g_x_buf[i] = (float) ((int) (i % 19u) - 9) * 0.25f;
    for (size_t i = 0; i < (size_t) 4u * C; ++i)  g_w_buf[i] = (float) ((int) (i % 7u) - 3) * 0.1f;
    for (size_t i = 0; i < (size_t) 3u * C; ++i)  g_st_buf[i] = 0.125f;

    struct htp_tensor t_src0 = { 0 };
    t_src0.data = (uint64_t) (uintptr_t) g_x_buf;
    t_src0.type = HTP_TYPE_F32;
    t_src0.ne[0] = n_t; t_src0.ne[1] = C; t_src0.ne[2] = 1; t_src0.ne[3] = 1;
    t_src0.nb[0] = (uint32_t) ((size_t) C * sizeof(float)); t_src0.nb[1] = sizeof(float);

    struct htp_tensor t_src1 = { 0 };
    t_src1.data = (uint64_t) (uintptr_t) g_w_buf;
    t_src1.type = HTP_TYPE_F32;
    t_src1.ne[0] = 4; t_src1.ne[1] = C; t_src1.ne[2] = 1; t_src1.ne[3] = 1;
    t_src1.nb[0] = sizeof(float); t_src1.nb[1] = 4u * sizeof(float);

    struct htp_tensor t_src2 = { 0 };
    t_src2.data = (uint64_t) (uintptr_t) g_st_buf;
    t_src2.type = HTP_TYPE_F32;
    t_src2.ne[0] = 3; t_src2.ne[1] = C; t_src2.ne[2] = 1; t_src2.ne[3] = 1;
    t_src2.nb[0] = sizeof(float); t_src2.nb[1] = 3u * sizeof(float);

    struct htp_tensor t_dst = { 0 };
    t_dst.data = (uint64_t) (uintptr_t) g_dst_buf;
    t_dst.type = HTP_TYPE_F32;
    t_dst.ne[0] = C; t_dst.ne[1] = n_t; t_dst.ne[2] = 1; t_dst.ne[3] = 1;
    t_dst.nb[0] = sizeof(float); t_dst.nb[1] = (uint32_t) ((size_t) C * sizeof(float));

    const size_t snap_stride = (size_t) 3u * C * sizeof(float);
    struct htp_tensor t_snap = { 0 };
    t_snap.data = (uint64_t) (uintptr_t) g_snap_buf;
    t_snap.type = HTP_TYPE_F32;
    t_snap.ne[0] = 3; t_snap.ne[1] = C; t_snap.ne[2] = (direct_mode == 2u) ? n_t : 1u; t_snap.ne[3] = 1;
    t_snap.nb[0] = sizeof(float); t_snap.nb[1] = 3u * sizeof(float); t_snap.nb[2] = (uint32_t) snap_stride;

    static dma_queue s_dma0;
    struct htp_context hctx = { 0 };
    hctx.vtcm_base = g_vtcm; hctx.vtcm_size = sizeof(g_vtcm);
    hctx.n_hvx = n_hvx; hctx.n_hvx_div = init_fastdiv_values(n_hvx);
    hctx.mdev.count = 1; hctx.dma[0] = &s_dma0;

    struct htp_ops_context octx = { 0 };
    octx.ctx = &hctx;
    octx.src[0] = &t_src0; octx.src[1] = &t_src1; octx.src[2] = &t_src2;
    octx.dst = &t_dst; octx.dsts[1] = &t_snap;

    struct htp_ssm_conv_kernel_params kp = { 0 };
    kp.n_hvx = n_hvx; kp.d_conv = 4u; kp.d_inner = C; kp.n_t = n_t; kp.n_s = 1u;
    kp.silu = silu ? 1u : 0u; kp.direct = direct_mode;
    kp.snap_slots = (direct_mode == 2u) ? n_t : 0u;
    kp.snap_stride = (uint32_t) snap_stride;
    memcpy(octx.kernel_params, &kp, sizeof(kp));

    // Warmup
    g_sim_measure_comp = 0;
    g_op_fn(&octx);
    g_sim_hvx_comp_cycles = 0;
    g_sim_measure_comp = 1;
    const uint64_t t0 = hexagon_sim_read_pcycles();
    const int rc = g_op_fn(&octx);
    const uint64_t tot_cyc = hexagon_sim_read_pcycles() - t0;
    g_sim_measure_comp = 0;
    if (rc != HTP_STATUS_OK) {
        printf("FAIL [bench %s]: rc=%d\n", label, rc);
        exit(1);
    }
    const double n_vecs_tot = (double) n_t * (double) (C / 32u);
    printf("  BENCH %-26s C=%4lu n_t=%2lu nhvx=%lu silu=%d | hvx_comp=%8llu (%.2f cyc/vec) | total=%8llu\n",
           label, (unsigned long) C, (unsigned long) n_t, (unsigned long) n_hvx,
           (int) silu, (unsigned long long) g_sim_hvx_comp_cycles,
           (double) g_sim_hvx_comp_cycles / n_vecs_tot,
           (unsigned long long) tot_cyc);
}

int main(int argc, char ** argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    bool bench_only = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--bench-only") == 0) {
            bench_only = true;
        }
    }

    if (bench_only) {
        // VTCM-resident (L2-resident in sim) single-thread timing matching real HTP SRAM latency
        bench_direct("direct_c2048_nt16_silu1", 2048, 16, 1, true,  1u);
        bench_direct("direct_c2048_nt16_silu0", 2048, 16, 1, false, 1u);
        bench_direct("snap_c2048_nt6_silu1",    2048,  6, 1, true,  2u);
        printf("test-ssm-conv-direct-sim: PASS\n");
        return 0;
    }

    bool ok = true;
    const size_t full_vtcm = sizeof(g_vtcm);

    // 1. Channel tail sizes (n_vecs % 4 in {1, 2, 3, 0}) and token-count edges
    ok &= run_direct_case("c32_nt1_silu1",          32,  1, 1, true,  false, false, false, full_vtcm);
    ok &= run_direct_case("c64_nt2_silu1",          64,  2, 1, true,  false, false, false, full_vtcm);
    ok &= run_direct_case("c96_nt3_silu1_tail",     96,  3, 1, true,  false, true,  false, full_vtcm);
    ok &= run_direct_case("c128_nt4_silu1",        128,  4, 1, true,  false, true,  false, full_vtcm);
    ok &= run_direct_case("c160_nt5_silu1",        160,  5, 1, true,  false, true,  false, full_vtcm);
    ok &= run_direct_case("c256_nt7_silu0",        256,  7, 1, false, false, true,  false, full_vtcm);
    ok &= run_direct_case("c256_nt8_silu0_nhvx4",  256,  8, 4, false, false, true,  false, full_vtcm);
    ok &= run_direct_case("c256_nt16_silu1_nhvx4", 256, 16, 4, true,  false, true,  false, full_vtcm);
    ok &= run_direct_case("c256_nt17_silu1_nhvx4", 256, 17, 4, true,  false, true,  false, full_vtcm);
    ok &= run_direct_case("c256_nt23_silu1_nhvx4", 256, 23, 4, true,  false, true,  false, full_vtcm);
    ok &= run_direct_case("c128_nt19_inplace",     128, 19, 4, true,  true,  true,  false, full_vtcm);
    ok &= run_direct_case("c256_nt20_inplace_ns",  256, 20, 4, false, true,  true,  false, full_vtcm);
    ok &= run_direct_case("c256_extreme_range",    256,  8, 1, true,  false, false, true,  full_vtcm);

    // Tight VTCM forcing 1-token fallback path (7 rows/thread fits, 20 rows/thread does not)
    // C=256 -> row_stride=1024 B. Overhead = 4*1024+128 + 4*1024 + 3*1024+128 + 3*1024 + 9*1024 = 23808 B.
    // 7-row th = 4*7*1024 = 28672 B -> total ~52480 B; 20-row th = 81920 B -> total ~105728 B.
    ok &= run_direct_case("c256_nt17_vtcm_1tok",   256, 17, 4, true,  false, true,  false, 64u * 1024u);
    ok &= run_direct_case("c256_nt17_vtcm_1tok_ns",256, 17, 4, false, true,  true,  false, 64u * 1024u);

    // direct_snap (speculative verify with SiLU + rollback snapshots)
    ok &= run_direct_snap_case("snap_c256_nt6_silu1", 256, 6, 4, true);
    ok &= run_direct_snap_case("snap_c256_nt6_silu0", 256, 6, 4, false);

    if (!ok) {
        printf("test-ssm-conv-direct-sim: FAIL\n");
        return 1;
    }

    // Production Qwen4-35B-A3B shape benchmarks (C=8192, n_hvx=4)
    bench_direct("direct_c8192_nt16_silu1", 8192, 16, 4, true,  1u);
    bench_direct("direct_c8192_nt16_silu0", 8192, 16, 4, false, 1u);
    bench_direct("snap_c8192_nt6_silu1",    8192,  6, 4, true,  2u);

    printf("test-ssm-conv-direct-sim: PASS\n");
    return 0;
}
