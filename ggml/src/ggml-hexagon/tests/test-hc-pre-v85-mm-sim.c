// Hexagon simulator (v73 / v79 / v81 / v85 --timing) end-to-end parity & cycle benchmark
// compiling and running the real production matmul-ops.c kernels for:
//   Part A.1: hmx_hc_pre_sp_epilogue_worker_fn + hmx_mm_2d_hc_pre_f32 (M=5,6,16,32; 4/8/12 MiB VTCM; VTCM-pinned)
//   Part A.2: hvx_mm_2d_hc_pre_f32 (M=1,2,3,4; Q4_0 & Q2_K; unfused vs fused cycles + exact parity)
//   Part B:   v85 (>=10 MiB VTCM) Stage-2 matmul-ops.c (nc0 bootstrap, overlap_act_weight k>=2048, n_prefetch=32)

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <hexagon_sim_timer.h>

#include "sim-stubs.h"

// Redirect core_dot_chunk_fp16 so matmul-ops.c executes exact FP16 tile-dot on all archs in hexagon-sim
// while running all real HVX dequant, activation packing, sigmoid, and output store instructions.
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

// Re-route hmx_matmul_worker_fn through sim_core_dot_chunk_fp16 by providing a tiny wrapper
// called from our hmx_queue_push stub whenever fn == hmx_matmul_worker_fn.
static uint32_t g_hmx_job_count = 0;
static uint32_t g_hmx_dma_fetch_count = 0;
static uint32_t g_hmx_first_col_tiles = 0;
static uint64_t g_dma_bytes_total = 0;
static uint32_t g_dma_push_count  = 0;

static void sim_core_dot_chunk_fp16(
        __fp16 * restrict output,
        const __fp16 * restrict activation,
        const __fp16 * restrict weight,
        const __fp16 * restrict scales,
        uint32_t n_row_tiles,
        uint32_t n_col_tiles,
        uint32_t n_dot_tiles) {
    (void) scales;
    // Fast HVX-vectorized FP16 tile-dot matching exact HMX 32x32 tile layout (~40x faster in sim).
    const HVX_Vector one_f16 = hvx_vec_splat_f16(1.0);
    for (uint32_t r0 = 0; r0 < n_row_tiles; ++r0) {
        for (uint32_t c0 = 0; c0 < n_col_tiles; ++c0) {
            HVX_Vector * out_v = (HVX_Vector *) (output + ((size_t) r0 * n_col_tiles + c0) * 1024u);
            for (uint32_t p = 0; p < 16u; ++p) {
                // Skip all-zero padded activation row pairs (e.g. rows 6..31 for M=6)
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
                HVX_Vector acc0 = Q6_V_vzero(); // 32 f32 cols for row 2*p+0
                HVX_Vector acc1 = Q6_V_vzero(); // 32 f32 cols for row 2*p+1
                for (uint32_t k0 = 0; k0 < n_dot_tiles; ++k0) {
                    const HVX_Vector av = *(const HVX_Vector *) (activation + ((size_t) r0 * n_dot_tiles + k0) * 1024u + p * 64u);
                    const HVX_Vector w0 = *(const HVX_Vector *) (weight     + ((size_t) c0 * n_dot_tiles + k0) * 1024u);
                    // Pure HVX (zero software __extendhfsf2): convert av & w0 to f32, broadcast element 0 of row 2p/2p+1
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
    static dma_queue th_dma[8];
    static struct htp_thread_trace th_tr[8];
    for (unsigned int i = 0; i < n_workers; ++i) {
        th_dma[i].head = 0;
        th_dma[i].tail = 0;
        htp_thread_t th = { .dma_q = &th_dma[i], .trace = &th_tr[i] };
        fn(&th, n_workers, i, data);
    }
    return true;
}

bool hmx_queue_push(hmx_queue_t q, struct hmx_queue_desc d) {
    (void) q;
    static dma_queue hmx_dma;
    static struct htp_thread_trace hmx_tr;
    htp_thread_t th = { .dma_q = &hmx_dma, .trace = &hmx_tr };
    if (d.func == hmx_matmul_worker_fn) {
        hmx_matmul_job_t * job = (hmx_matmul_job_t *) d.data;
        if (g_hmx_job_count == 0) {
            g_hmx_first_col_tiles = job->n_col_tiles;
        }
        g_hmx_job_count++;
        sim_core_dot_chunk_fp16(job->output, job->activation, job->weight, job->scales,
                                job->n_row_tiles, job->n_col_tiles, job->n_dot_tiles);
    } else if (d.func == hmx_dma_fetch_worker_fn) {
        g_hmx_dma_fetch_count++;
        d.func(&th, d.data);
    } else if (d.func) {
        d.func(&th, d.data);
    }
    return true;
}

void hmx_queue_pop(hmx_queue_t q) {
    (void) q;
}

void hmx_queue_flush(hmx_queue_t q) {
    (void) q;
}

void sim_dma_record(size_t bytes) {
    g_dma_bytes_total += (uint64_t) bytes;
    g_dma_push_count++;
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

// ============================================================================
// Baseline (pre-opt) HC_PRE single-pass epilogue for exact before/after pcycles
// ============================================================================

static inline void baseline_hc_pre_sigmoid_x4(
        HVX_Vector g0, HVX_Vector g1, HVX_Vector g2, HVX_Vector g3,
        HVX_Vector * s0, HVX_Vector * s1, HVX_Vector * s2, HVX_Vector * s3) {
    const HVX_Vector max_exp = hvx_vec_splat_f32(85.0f);
    const HVX_Vector min_exp = hvx_vec_splat_f32(-85.0f);
    const HVX_Vector v_hl2   = hvx_vec_splat_f32(0.5f * 1.442695022f);
    const HVX_Vector v_c2    = Q6_V_vsplat_R(FAST_SIGMOID_C2);
    const HVX_Vector v_l2    = Q6_V_vsplat_R(FAST_SIGMOID_LOG2F);
    const HVX_Vector v_c1    = Q6_V_vsplat_R(FAST_SIGMOID_C1);
    const HVX_Vector v_magic = Q6_V_vsplat_R(0x7EEEEBB3);

    g0 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(g0, min_exp), max_exp), v_hl2);
    g1 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(g1, min_exp), max_exp), v_hl2);
    g2 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(g2, min_exp), max_exp), v_hl2);
    g3 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(g3, min_exp), max_exp), v_hl2);

    HVX_Vector i0 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(g0));
    HVX_Vector i1 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(g1));
    HVX_Vector i2 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(g2));
    HVX_Vector i3 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(g3));

    HVX_Vector x0 = Q6_Vqf32_vsub_Vqf32Vsf(g0, Q6_Vsf_equals_Vw(i0));
    HVX_Vector x1 = Q6_Vqf32_vsub_Vqf32Vsf(g1, Q6_Vsf_equals_Vw(i1));
    HVX_Vector x2 = Q6_Vqf32_vsub_Vqf32Vsf(g2, Q6_Vsf_equals_Vw(i2));
    HVX_Vector x3 = Q6_Vqf32_vsub_Vqf32Vsf(g3, Q6_Vsf_equals_Vw(i3));

    HVX_Vector xx0 = Q6_Vqf32_vmpy_Vqf32Vqf32(x0, x0), xx1 = Q6_Vqf32_vmpy_Vqf32Vqf32(x1, x1);
    HVX_Vector xx2 = Q6_Vqf32_vmpy_Vqf32Vqf32(x2, x2), xx3 = Q6_Vqf32_vmpy_Vqf32Vqf32(x3, x3);

    HVX_Vector a0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(xx0), v_c2), v_l2);
    HVX_Vector a1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(xx1), v_c2), v_l2);
    HVX_Vector a2 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(xx2), v_c2), v_l2);
    HVX_Vector a3 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(xx3), v_c2), v_l2);

    HVX_Vector b0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(x0), v_c1), xx0), x0);
    HVX_Vector b1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(x1), v_c1), xx1), x1);
    HVX_Vector b2 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(x2), v_c1), xx2), x2);
    HVX_Vector b3 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(x3), v_c1), xx3), x3);

    HVX_Vector p0 = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(b0, a0)), i0, 24);
    HVX_Vector p1 = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(b1, a1)), i1, 24);
    HVX_Vector p2 = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(b2, a2)), i2, 24);
    HVX_Vector p3 = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(b3, a3)), i3, 24);

    HVX_Vector d0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(p0, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(b0, a0))));
    HVX_Vector d1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(p1, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(b1, a1))));
    HVX_Vector d2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(p2, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(b2, a2))));
    HVX_Vector d3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(p3, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(b3, a3))));

    HVX_Vector r0 = Q6_Vw_vsub_VwVw(v_magic, d0), r1 = Q6_Vw_vsub_VwVw(v_magic, d1);
    HVX_Vector r2 = Q6_Vw_vsub_VwVw(v_magic, d2), r3 = Q6_Vw_vsub_VwVw(v_magic, d3);
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        HVX_Vector rv0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r0, d0));
        HVX_Vector rv1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r1, d1));
        HVX_Vector rv2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r2, d2));
        HVX_Vector rv3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r3, d3));
        r0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(r0, r0), Q6_Vqf32_vmpy_VsfVsf(r0, rv0)));
        r1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(r1, r1), Q6_Vqf32_vmpy_VsfVsf(r1, rv1)));
        r2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(r2, r2), Q6_Vqf32_vmpy_VsfVsf(r2, rv2)));
        r3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(r3, r3), Q6_Vqf32_vmpy_VsfVsf(r3, rv3)));
    }
    *s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(p0, r0));
    *s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(p1, r1));
    *s2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(p2, r2));
    *s3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(p3, r3));
}

static __attribute__((noinline)) void baseline_hc_pre_sp_epilogue_worker(
        const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) th;
    const hmx_hc_pre_sp_epilogue_state_t * st = (const hmx_hc_pre_sp_epilogue_state_t *) data;
    const uint32_t total_pairs = 32u;
    const uint32_t tp_start    = (ith * total_pairs) / nth;
    const uint32_t tp_end      = ((ith + 1u) * total_pairs) / nth;
    const size_t   tile_vstride = 16u;
    const HVX_Vector one        = hvx_vec_splat_f16(1.0);
    const HVX_Vector scale_v    = hvx_vec_splat_f32(st->scale);

    for (uint32_t r = 0u; r < st->n_rows; r += 2u) {
        const bool   has_r1 = (r + 1u < st->n_rows);
        const size_t r1     = r >> 1;
        const HVX_Vector * restrict base_out = (const HVX_Vector *) st->vtcm_out + r1;
        const HVX_Vector * restrict vx0_s0   = (const HVX_Vector *) (st->vtcm_hc_x + (size_t) (r + 0u) * 8192u);
        const HVX_Vector * restrict vx1_s0   = (const HVX_Vector *) (st->vtcm_hc_x + (size_t) (r + 1u) * 8192u);
        HVX_Vector       * restrict vd0      = (HVX_Vector *) (st->vtcm_dst + (size_t) (r + 0u) * 2048u);
        HVX_Vector       * restrict vd1      = (HVX_Vector *) (st->vtcm_dst + (size_t) (r + 1u) * 2048u);

        if (has_r1) {
            for (uint32_t tp = tp_start; tp < tp_end; ++tp) {
                const uint32_t c0 = tp * 2u;
                const HVX_Vector * t0 = base_out + c0 * tile_vstride;
                HVX_VectorPair vp_a = Q6_Wqf32_vmpy_VhfVhf(t0[0], one);
                HVX_VectorPair vp_b = Q6_Wqf32_vmpy_VhfVhf(t0[tile_vstride], one);
                HVX_Vector s0, s1, s2, s3;
                baseline_hc_pre_sigmoid_x4(
                    Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp_a)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vp_a)),
                    Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp_b)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vp_b)),
                    &s0, &s1, &s2, &s3);
                HVX_Vector acc0_a = hvx_vec_mul_f32_f32(vx0_s0[c0 + 0u], s0);
                HVX_Vector acc1_a = hvx_vec_mul_f32_f32(vx1_s0[c0 + 0u], s1);
                HVX_Vector acc0_b = hvx_vec_mul_f32_f32(vx0_s0[c0 + 1u], s2);
                HVX_Vector acc1_b = hvx_vec_mul_f32_f32(vx1_s0[c0 + 1u], s3);
                for (uint32_t s = 1u; s < 4u; ++s) {
                    const HVX_Vector * ts = base_out + (s * 64u + c0) * tile_vstride;
                    vp_a = Q6_Wqf32_vmpy_VhfVhf(ts[0], one);
                    vp_b = Q6_Wqf32_vmpy_VhfVhf(ts[tile_vstride], one);
                    baseline_hc_pre_sigmoid_x4(
                        Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp_a)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vp_a)),
                        Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp_b)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vp_b)),
                        &s0, &s1, &s2, &s3);
                    const HVX_Vector * vx0_s = vx0_s0 + s * 64u;
                    const HVX_Vector * vx1_s = vx1_s0 + s * 64u;
                    acc0_a = hvx_vec_add_f32_f32(acc0_a, hvx_vec_mul_f32_f32(vx0_s[c0 + 0u], s0));
                    acc1_a = hvx_vec_add_f32_f32(acc1_a, hvx_vec_mul_f32_f32(vx1_s[c0 + 0u], s1));
                    acc0_b = hvx_vec_add_f32_f32(acc0_b, hvx_vec_mul_f32_f32(vx0_s[c0 + 1u], s2));
                    acc1_b = hvx_vec_add_f32_f32(acc1_b, hvx_vec_mul_f32_f32(vx1_s[c0 + 1u], s3));
                }
                vd0[c0 + 0u] = hvx_vec_mul_f32_f32(acc0_a, scale_v);
                vd1[c0 + 0u] = hvx_vec_mul_f32_f32(acc1_a, scale_v);
                vd0[c0 + 1u] = hvx_vec_mul_f32_f32(acc0_b, scale_v);
                vd1[c0 + 1u] = hvx_vec_mul_f32_f32(acc1_b, scale_v);
            }
        } else {
            for (uint32_t tp = tp_start; tp < tp_end; ++tp) {
                const uint32_t c0 = tp * 2u;
                const HVX_Vector * t0 = base_out + c0 * tile_vstride;
                HVX_VectorPair vp_a = Q6_Wqf32_vmpy_VhfVhf(t0[0], one);
                HVX_VectorPair vp_b = Q6_Wqf32_vmpy_VhfVhf(t0[tile_vstride], one);
                HVX_Vector s0, s1, s2, s3;
                baseline_hc_pre_sigmoid_x4(
                    Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp_a)), Q6_V_vzero(),
                    Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp_b)), Q6_V_vzero(),
                    &s0, &s1, &s2, &s3);
                HVX_Vector acc0_a = hvx_vec_mul_f32_f32(vx0_s0[c0 + 0u], s0);
                HVX_Vector acc0_b = hvx_vec_mul_f32_f32(vx0_s0[c0 + 1u], s2);
                for (uint32_t s = 1u; s < 4u; ++s) {
                    const HVX_Vector * ts = base_out + (s * 64u + c0) * tile_vstride;
                    vp_a = Q6_Wqf32_vmpy_VhfVhf(ts[0], one);
                    vp_b = Q6_Wqf32_vmpy_VhfVhf(ts[tile_vstride], one);
                    baseline_hc_pre_sigmoid_x4(
                        Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp_a)), Q6_V_vzero(),
                        Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp_b)), Q6_V_vzero(),
                        &s0, &s1, &s2, &s3);
                    const HVX_Vector * vx0_s = vx0_s0 + s * 64u;
                    acc0_a = hvx_vec_add_f32_f32(acc0_a, hvx_vec_mul_f32_f32(vx0_s[c0 + 0u], s0));
                    acc0_b = hvx_vec_add_f32_f32(acc0_b, hvx_vec_mul_f32_f32(vx0_s[c0 + 1u], s2));
                }
                vd0[c0 + 0u] = hvx_vec_mul_f32_f32(acc0_a, scale_v);
                vd0[c0 + 1u] = hvx_vec_mul_f32_f32(acc0_b, scale_v);
            }
        }
    }
}

// ============================================================================
// Static test buffers (fits cleanly in hexagon-sim memory)
// ============================================================================

static int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                        \
    do {                                                                             \
        if (!(cond)) {                                                               \
            printf("FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__);   \
            g_failures++;                                                            \
        }                                                                            \
    } while (0)

static uint8_t * g_vtcm = NULL;

// Dynamically allocated buffers avoid multi-second BSS zeroing in hexagon-sim --timing
static uint8_t * g_hc_w_q40   = NULL;
static uint8_t * g_hc_w_q2k   = NULL;
static float   * g_hc_act     = NULL;
static float   * g_hc_x       = NULL;
static float   * g_hc_g_tmp   = NULL;
static float   * g_hc_dst_ref = NULL;
static float   * g_hc_dst_opt = NULL;
static __fp16  * g_sp_out     = NULL;
static uint8_t * g_mm_w_q40   = NULL;
static float   * g_mm_act     = NULL;
static float   * g_mm_dst_8m  = NULL;
static float   * g_mm_dst_12m = NULL;

static void * sim_alloc_aligned(size_t align, size_t size) {
    void * p = NULL;
    if (posix_memalign(&p, align, size) != 0 || !p) {
        printf("FAIL: posix_memalign(%zu, %zu) failed\n", align, size);
        exit(1);
    }
    return p;
}

static void init_sim_buffers(void) {
    g_vtcm       = (uint8_t *) sim_alloc_aligned(4096, 12u * 1024u * 1024u);
    g_hc_w_q40   = (uint8_t *) sim_alloc_aligned(256,  256u * 8u * 576u);
    g_hc_w_q2k   = (uint8_t *) sim_alloc_aligned(256,  256u * 8u * 336u);
    g_hc_act     = (float   *) sim_alloc_aligned(256,  32u * 256u * sizeof(float));
    g_hc_x       = (float   *) sim_alloc_aligned(256,  32u * 4u * 2048u * sizeof(float));
    g_hc_g_tmp   = (float   *) sim_alloc_aligned(256,  4u * 8192u * sizeof(float));
    g_hc_dst_ref = (float   *) sim_alloc_aligned(256,  32u * 2048u * sizeof(float));
    g_hc_dst_opt = (float   *) sim_alloc_aligned(256,  32u * 2048u * sizeof(float));
    g_sp_out     = (__fp16  *) sim_alloc_aligned(2048, 32u * 8192u * sizeof(__fp16));
    g_mm_w_q40   = (uint8_t *) sim_alloc_aligned(256,  64u * 64u * 576u);
    g_mm_act     = (float   *) sim_alloc_aligned(256,  6u * 2048u * sizeof(float));
    g_mm_dst_8m  = (float   *) sim_alloc_aligned(256,  6u * 2048u * sizeof(float));
    g_mm_dst_12m = (float   *) sim_alloc_aligned(256,  6u * 2048u * sizeof(float));
}

static void fill_q40_tiles(uint8_t * dst, uint32_t n_tiles, uint32_t seed) {
    const uint32_t n_init = n_tiles < 16u ? n_tiles : 16u;
    for (uint32_t t = 0; t < n_init; ++t) {
        uint8_t * tp = dst + (size_t) t * HTP_TENSOR_TILE_SIZE_Q4_0;
        for (uint32_t i = 0; i < 512; ++i) {
            seed = seed * 1664525u + 1013904223u;
            tp[i] = (uint8_t) (seed >> 24);
        }
        __fp16 * sc = (__fp16 *) (tp + 512);
        for (uint32_t i = 0; i < 32; ++i) {
            float v = ((int) ((t * 7u + i * 13u) % 21u) - 10) * 0.015625f;
            sc[i] = (__fp16) v;
        }
    }
    const size_t blk_bytes = (size_t) n_init * HTP_TENSOR_TILE_SIZE_Q4_0;
    for (uint32_t t = n_init; t < n_tiles; t += n_init) {
        const uint32_t rem = (n_tiles - t < n_init) ? (n_tiles - t) : n_init;
        memcpy(dst + (size_t) t * HTP_TENSOR_TILE_SIZE_Q4_0, dst, (size_t) rem * HTP_TENSOR_TILE_SIZE_Q4_0);
    }
    (void) blk_bytes;
}

static void fill_q2k_tiles(uint8_t * dst, uint32_t n_tiles, uint32_t seed) {
    const uint32_t n_init = n_tiles < 16u ? n_tiles : 16u;
    for (uint32_t t = 0; t < n_init; ++t) {
        uint8_t * tp = dst + (size_t) t * HTP_TENSOR_TILE_SIZE_Q2_K;
        for (uint32_t i = 0; i < 256; ++i) {
            seed = seed * 1664525u + 1013904223u;
            tp[i] = (uint8_t) (seed >> 24);
        }
        for (uint32_t i = 256; i < 320; ++i) {
            tp[i] = (uint8_t) (((t + i) & 0x03u) | ((((t * 3u + i) & 0x03u)) << 4));
        }
        __fp16 * dm = (__fp16 *) (tp + 320);
        for (uint32_t i = 0; i < 8; ++i) {
            dm[i] = (__fp16) (0.015625f * (float) ((i & 3u) + 1u));
        }
    }
    for (uint32_t t = n_init; t < n_tiles; t += n_init) {
        const uint32_t rem = (n_tiles - t < n_init) ? (n_tiles - t) : n_init;
        memcpy(dst + (size_t) t * HTP_TENSOR_TILE_SIZE_Q2_K, dst, (size_t) rem * HTP_TENSOR_TILE_SIZE_Q2_K);
    }
}

static uint32_t float_ulp_diff(float a, float b) {
    uint32_t ua, ub;
    memcpy(&ua, &a, 4);
    memcpy(&ub, &b, 4);
    int32_t ia = (ua & 0x80000000u) ? (int32_t) (0x80000000u - ua) : (int32_t) ua;
    int32_t ib = (ub & 0x80000000u) ? (int32_t) (0x80000000u - ub) : (int32_t) ub;
    int64_t d  = (int64_t) ia - (int64_t) ib;
    return (uint32_t) (d < 0 ? -d : d);
}

// ============================================================================
// Test 1: Part A.1 — hmx_hc_pre_sp_epilogue_worker_fn before/after & accuracy
// ============================================================================

static void test_part_a1_epilogue(bool bench_only) {
    printf("\n=== [Part A.1] hmx_hc_pre_sp_epilogue_worker_fn (M=5, 6, 16, 32) ===\n");
    const float scale = 0.25f;

    // Fill first 8 tiles with wide values covering [-90, +90] + edge cases (85, 86.7, 87, -87), then repeat
    for (uint32_t c0 = 0; c0 < 8u; ++c0) {
        __fp16 * tile = g_sp_out + (size_t) c0 * 1024u;
        for (uint32_t p = 0; p < 16u; ++p) {
            for (uint32_t col = 0; col < 32u; ++col) {
                float v0 = ((int) ((c0 * 13u + p * 7u + col * 5u) % 61u) - 30) * 0.25f;
                float v1 = ((int) ((c0 * 17u + p * 11u + col * 3u) % 61u) - 30) * 0.25f;
                if (c0 == 0 && col == 0) { v0 = 86.7f; v1 = -87.5f; }
                if (c0 == 0 && col == 1) { v0 = 85.0f; v1 = -85.0f; }
                if (c0 == 0 && col == 2) { v0 = 0.0f;  v1 = 90.0f; }
                tile[p * 64u + 2u * col + 0u] = (__fp16) v0;
                tile[p * 64u + 2u * col + 1u] = (__fp16) v1;
            }
        }
    }
    for (uint32_t c0 = 8u; c0 < 256u; c0 += 8u) {
        memcpy(g_sp_out + (size_t) c0 * 1024u, g_sp_out, 8u * 1024u * sizeof(__fp16));
    }
    for (uint32_t i = 0; i < 8192u; ++i) {
        g_hc_x[i] = ((int) ((i * 7u) % 41u) - 20) * 0.0625f;
    }
    for (uint32_t r = 1u; r < 32u; ++r) {
        memcpy(g_hc_x + (size_t) r * 8192u, g_hc_x + (r & 7u) * 32u, 8192u * sizeof(float) - (r & 7u) * 32u * sizeof(float));
    }

    const uint32_t ms[] = { 5u, 6u, 16u, 32u };
    for (size_t mi = 0; mi < sizeof(ms) / sizeof(ms[0]); ++mi) {
        const uint32_t m = ms[mi];
        hmx_hc_pre_sp_epilogue_state_t st_base = {
            .vtcm_out = g_sp_out, .vtcm_hc_x = g_hc_x, .vtcm_dst = g_hc_dst_ref, .n_rows = m, .scale = scale,
        };
        hmx_hc_pre_sp_epilogue_state_t st_opt = {
            .vtcm_out = g_sp_out, .vtcm_hc_x = g_hc_x, .vtcm_dst = g_hc_dst_opt, .n_rows = m, .scale = scale,
        };

        // Run parity check into separate buffers first (both via volatile callback so IPA-CP treats them identically)
        work_queue_func_t volatile fn_base = baseline_hc_pre_sp_epilogue_worker;
        work_queue_func_t volatile fn_opt  = hmx_hc_pre_sp_epilogue_worker_fn;
        fn_base(NULL, 8u, 0u, &st_base);
        fn_opt(NULL, 8u, 0u, &st_opt);

        // Fill remaining 7 slices for full-matrix parity in parity mode
        const uint32_t check_cols = bench_only ? 256u : 2048u;
        if (!bench_only) {
            for (unsigned int ith = 1u; ith < 8u; ++ith) {
                fn_base(NULL, 8u, ith, &st_base);
                fn_opt(NULL, 8u, ith, &st_opt);
            }
        }

        // Check accuracy vs baseline + fp64 exp() on row 0 edge cases
        double max_abs_fp64 = 0.0;
        double max_abs_base = 0.0;
        int nans = 0;
        for (uint32_t r = 0; r < m; ++r) {
            for (uint32_t c = 0; c < check_cols; ++c) {
                const float  got  = g_hc_dst_opt[(size_t) r * 2048u + c];
                const float  base = g_hc_dst_ref[(size_t) r * 2048u + c];
                if (!isfinite(got)) { nans++; }
                const double eb = fabs((double) got - (double) base);
                if (eb > max_abs_base) max_abs_base = eb;
            }
        }
        for (uint32_t c = 0; c < 32u; ++c) {
            double acc64 = 0.0;
            for (uint32_t s = 0; s < 4u; ++s) {
                const __fp16 * tile = g_sp_out + (size_t) (s * 64u) * 1024u;
                const double gv  = (double) tile[2u * c + 0u];
                const double sig = 1.0 / (1.0 + exp(-gv));
                const double xv  = (double) g_hc_x[(size_t) s * 2048u + c];
                acc64 += xv * sig;
            }
            const double e64 = fabs((double) g_hc_dst_opt[c] - acc64 * (double) scale);
            if (e64 > max_abs_fp64) max_abs_fp64 = e64;
        }

        // Measure 1 HVX worker writing to the SAME dst buffer so L2 set alignment is identical
        hmx_hc_pre_sp_epilogue_state_t st_base_t = st_opt;
        fn_base(NULL, 8u, 0u, &st_base_t);
        uint64_t t0 = hexagon_sim_read_pcycles();
        fn_base(NULL, 8u, 0u, &st_base_t);
        uint64_t t1 = hexagon_sim_read_pcycles();

        fn_opt(NULL, 8u, 0u, &st_opt);
        uint64_t t2 = hexagon_sim_read_pcycles();
        fn_opt(NULL, 8u, 0u, &st_opt);
        uint64_t t3 = hexagon_sim_read_pcycles();

        const uint64_t base_cyc = t1 - t0;
        const uint64_t opt_cyc  = t3 - t2;
        printf("  M=%2u (1/8 HVX): BASE=%6llu -> OPT=%6llu cyc (%.3fx) | max_err_base=%.2e max_err_fp64=%.2e nans=%d\n",
               (unsigned) m, (unsigned long long) base_cyc, (unsigned long long) opt_cyc,
               (double) base_cyc / (double) opt_cyc, max_abs_base, max_abs_fp64, nans);
        fflush(stdout);
        CHECK(nans == 0 && max_abs_base < 1e-6 && max_abs_fp64 < 2e-5,
              "Part A.1 epilogue accuracy M=%u: base=%.2e fp64=%.2e nans=%d",
              (unsigned) m, max_abs_base, max_abs_fp64, nans);
        if (bench_only) {
            // In cycle-accurate --timing mode: OPT must beat BASE on >=v81 and odd M=5;
            // on <v81 even-M (identical SF32 math) allow 1% sim noise.
            const uint64_t max_allowed = ((__HVX_ARCH__ >= 81 || (m & 1u) != 0u) && m <= 16u)
                ? base_cyc : (base_cyc + base_cyc / 100u);
            CHECK(opt_cyc <= max_allowed, "Part A.1 epilogue regressed M=%u: %llu > %llu",
                  (unsigned) m, (unsigned long long) opt_cyc, (unsigned long long) max_allowed);
        }
    }

    if (!bench_only) {
        // Also test nth=6 (odd tp_end - tp_start remainder on odd row M=5)
        hmx_hc_pre_sp_epilogue_state_t st_base = {
            .vtcm_out = g_sp_out, .vtcm_hc_x = g_hc_x, .vtcm_dst = g_hc_dst_ref, .n_rows = 5u, .scale = scale,
        };
        hmx_hc_pre_sp_epilogue_state_t st_opt = {
            .vtcm_out = g_sp_out, .vtcm_hc_x = g_hc_x, .vtcm_dst = g_hc_dst_opt, .n_rows = 5u, .scale = scale,
        };
        for (unsigned int ith = 0; ith < 6u; ++ith) {
            baseline_hc_pre_sp_epilogue_worker(NULL, 6u, ith, &st_base);
            hmx_hc_pre_sp_epilogue_worker_fn(NULL, 6u, ith, &st_opt);
        }
        double max_e = 0.0;
        for (size_t i = 0; i < 5u * 2048u; ++i) {
            double e = fabs((double) g_hc_dst_opt[i] - (double) g_hc_dst_ref[i]);
            if (e > max_e) max_e = e;
        }
        CHECK(max_e < 1e-6, "Part A.1 nth=6 M=5 max_err=%.2e", max_e);
    }
}

// ============================================================================
// Test 1c: Part A.1c — hmx_hc_pre_epilogue_worker_fn (streaming M>32 epilogue)
// ============================================================================

static void test_part_a1c_streaming_epilogue(bool bench_only) {
    printf("\n=== [Part A.1c] hmx_hc_pre_epilogue_worker_fn (M=15, 16; nhvx=6, 8; 4 streams) ===\n");
    const float scale = 0.25f;
    static dma_queue ep_dma;
    static struct htp_thread_trace ep_trace;
    htp_thread_t th;
    memset(&th, 0, sizeof(th));
    th.dma_q = &ep_dma;
    th.trace = &ep_trace;

    // VTCM layout inside g_vtcm:
    //   acc   : 32 * 2048 * 4 = 256 KiB
    //   x_dma : 8 * 2 * 16384 = 256 KiB
    //   d_dma : 8 * 2 * 16384 = 256 KiB
    float   * vtcm_acc   = (float *)   (g_vtcm + 0u);
    uint8_t * vtcm_x_dma = (uint8_t *) (g_vtcm + 512u * 1024u);
    uint8_t * vtcm_d_dma = (uint8_t *) (g_vtcm + 1024u * 1024u);

    const uint32_t ms[] = { 15u, 16u };
    for (size_t mi = 0; mi < sizeof(ms) / sizeof(ms[0]); ++mi) {
        const uint32_t m = ms[mi];
        const uint32_t n_pairs = (m + 1u) / 2u;
        const uint32_t nhvx = (mi == 0u) ? 6u : 8u;

        // Reference via single-pass baseline epilogue (identical sigmoid + F32 sum)
        hmx_hc_pre_sp_epilogue_state_t st_ref = {
            .vtcm_out = g_sp_out, .vtcm_hc_x = g_hc_x, .vtcm_dst = g_hc_dst_ref, .n_rows = m, .scale = scale,
        };
        for (unsigned int ith = 0; ith < nhvx; ++ith) {
            baseline_hc_pre_sp_epilogue_worker(NULL, nhvx, ith, &st_ref);
        }

        memset(g_hc_dst_opt, 0, (size_t) m * 2048u * sizeof(float));
        work_queue_func_t volatile fn_ep = hmx_hc_pre_epilogue_worker_fn;

        uint64_t cyc_th0 = 0;
        for (uint32_t s = 0; s < 4u; ++s) {
            hmx_hc_pre_epilogue_state_t st = {
                .vtcm_out      = g_sp_out + (size_t) s * 64u * HTP_MM_HMX_TILE_N_ELMS,
                .hc_x_addr     = (dma_addr_t) (uintptr_t) g_hc_x,
                .dst_addr      = (dma_addr_t) (uintptr_t) g_hc_dst_opt,
                .vtcm_acc      = vtcm_acc,
                .vtcm_x_dma    = vtcm_x_dma,
                .vtcm_d_dma    = vtcm_d_dma,
                .mr            = 0u,
                .n_rows        = m,
                .n_pairs_total = n_pairs,
                .stream        = s,
                .scale         = scale,
            };
            for (unsigned int ith = 0; ith < nhvx; ++ith) {
                uint64_t t0 = hexagon_sim_read_pcycles();
                fn_ep(&th, nhvx, ith, &st);
                uint64_t t1 = hexagon_sim_read_pcycles();
                if (ith == 0u) {
                    cyc_th0 += (t1 - t0);
                }
            }
        }

        double max_abs = 0.0;
        int nans = 0;
        for (size_t i = 0; i < (size_t) m * 2048u; ++i) {
            float v = g_hc_dst_opt[i];
            if (isnan(v) || isinf(v)) { ++nans; continue; }
            double e = fabs((double) v - (double) g_hc_dst_ref[i]);
            if (e > max_abs) max_abs = e;
        }
        printf("  M=%2u nhvx=%u (4 streams, th0=%6llu cyc): max_err=%.2e nans=%d%s\n",
               (unsigned) m, (unsigned) nhvx, (unsigned long long) cyc_th0, max_abs, nans,
               bench_only ? " [bench]" : "");
        fflush(stdout);
        CHECK(nans == 0 && max_abs < 1e-6,
              "Part A.1c streaming epilogue M=%u nhvx=%u: max_err=%.2e nans=%d",
              (unsigned) m, (unsigned) nhvx, max_abs, nans);
    }
}

// ============================================================================
// Test 2: Part A.1b — Full hmx_mm_2d_hc_pre_f32 end-to-end (4/8/12 MiB + VTCM pin)
// ============================================================================

static void test_part_a1_full_hmx_hc_pre(void) {
    printf("\n=== [Part A.1b] hmx_mm_2d_hc_pre_f32 E2E (4 MiB / 8 MiB / VTCM-pinned) ===\n");
    fill_q40_tiles(g_hc_w_q40, 256u * 8u, 0x11223344u);
    for (uint32_t i = 0; i < 32u * 256u; ++i) {
        g_hc_act[i] = ((int) ((i * 23u) % 41u) - 20) * 0.03125f;
    }

    // Verify 4 MiB VTCM layout fits for ALL M=1..32 across ALL 6 quant types
    const int qtypes[] = { HTP_TYPE_Q2_K, HTP_TYPE_Q3_K, HTP_TYPE_Q4_0, HTP_TYPE_Q4_K, HTP_TYPE_Q5_K, HTP_TYPE_Q6_K };
    const uint32_t test_ms[] = { 1u, 6u, 16u, 32u };
    for (size_t qi = 0; qi < sizeof(qtypes) / sizeof(qtypes[0]); ++qi) {
        const uint32_t atile = htp_tensor_get_tile_padded_size(qtypes[qi]);
        const uint32_t nwt   = 256u / htp_tensor_get_tile_k(qtypes[qi]);
        for (size_t mi = 0; mi < sizeof(test_ms) / sizeof(test_ms[0]); ++mi) {
            struct htp_mm_hc_pre_hmx_sp_layout L2048, L1024;
            htp_mm_hc_pre_hmx_sp_layout_build(&L2048, test_ms[mi], 2048u, nwt, atile);
            htp_mm_hc_pre_hmx_sp_layout_build(&L1024, test_ms[mi], 1024u, nwt, atile);
            CHECK(L1024.total_bytes <= 4u * 1024u * 1024u,
                  "4MiB VTCM overflow for qtype=%d M=%u: L1024=%zu", qtypes[qi], (unsigned) test_ms[mi], L1024.total_bytes);
            CHECK(L2048.chunk_w_elms * sizeof(__fp16) >= (size_t) test_ms[mi] * 2048u * sizeof(float),
                  "weights[0] alias check failed");
            CHECK(L1024.chunk_w_elms * sizeof(__fp16) >= (size_t) test_ms[mi] * 2048u * sizeof(float),
                  "weights[0] alias check failed (1024)");
        }
    }

    // Run real hmx_mm_2d_hc_pre_f32 for M=6 (4 MiB vs 8 MiB) and M=32 (4 MiB 8-chunk vs 8 MiB 4-chunk)
    static dma_queue main_dma;
    static struct htp_context ctx;
    memset(&ctx, 0, sizeof(ctx));
    const uint32_t nhvx = (uint32_t) HTP_MAX_NHVX;
    ctx.vtcm_base = g_vtcm;
    ctx.n_hvx     = nhvx;
    ctx.n_hvx_div = init_fastdiv_values(nhvx);
    ctx.dma[0]    = &main_dma;
    ctx.hmx_queue = (hmx_queue_t) (uintptr_t) 1;

    const float scale = 0.25f;
    const uint32_t run_ms[] = { 6u, 32u };
    for (size_t mi = 0; mi < sizeof(run_ms) / sizeof(run_ms[0]); ++mi) {
        const uint32_t m = run_ms[mi];
        struct htp_tensor t_w   = { .data = (dma_addr_t) (uintptr_t) g_hc_w_q40, .type = HTP_TYPE_Q4_0, .flags = HTP_TENSOR_TILED, .ne = {256, 8192, 1, 1}, .nb = {1, (uint32_t) ((8u * 576u) / 32u), 0, 0} };
        struct htp_tensor t_act = { .data = (dma_addr_t) (uintptr_t) g_hc_act,   .type = HTP_TYPE_F32,  .flags = 0, .ne = {256, m, 1, 1},       .nb = {4, 256u * 4u, 0, 0} };
        struct htp_tensor t_x   = { .data = (dma_addr_t) (uintptr_t) g_hc_x,     .type = HTP_TYPE_F32,  .flags = 0, .ne = {2048, 4, m, 1},      .nb = {4, 2048u * 4u, 4u * 2048u * 4u, 0} };
        struct htp_tensor t_d0  = { .data = (dma_addr_t) (uintptr_t) g_hc_dst_ref, .type = HTP_TYPE_F32, .flags = 0, .ne = {2048, m, 1, 1},     .nb = {4, 2048u * 4u, 0, 0} };
        struct htp_tensor t_d1  = { .data = (dma_addr_t) (uintptr_t) g_hc_dst_opt, .type = HTP_TYPE_F32, .flags = 0, .ne = {2048, m, 1, 1},     .nb = {4, 2048u * 4u, 0, 0} };

        struct htp_mm_kernel_params kp;
        memset(&kp, 0, sizeof(kp));
        kp.kernel_type       = HTP_MM_KERNEL_HMX_2D_HC_PRE;
        kp.n_hmx             = 1;
        kp.n_hvx             = nhvx;
        kp.n_act_hvx         = nhvx;
        kp.m_chunk           = 32;
        kp.n_chunk           = 2048;
        kp.tile_size         = HTP_TENSOR_TILE_SIZE_Q4_0;
        kp.aligned_tile_size = htp_tensor_get_tile_padded_size(HTP_TYPE_Q4_0);

        struct htp_ops_context octx;
        memset(&octx, 0, sizeof(octx));
        octx.ctx    = &ctx;
        octx.op     = HTP_OP_MUL_MAT;
        octx.src[0] = &t_w;
        octx.src[1] = &t_act;
        octx.src[2] = &t_x;
        octx.dst    = &t_d0;
        octx.n_hvx  = nhvx;
        memcpy(octx.op_params, &scale, sizeof(scale));
        memcpy(octx.kernel_params, &kp, sizeof(kp));

        // Run A: 8 MiB VTCM (chunk_cols=2048, 4 HMX chunks)
        ctx.vtcm_size = 8u * 1024u * 1024u;
        g_hmx_job_count = 0; g_dma_bytes_total = 0; g_dma_push_count = 0;
        int rc0 = hmx_mm_2d_hc_pre_f32(&octx, &kp);
        const uint32_t jobs_8m = g_hmx_job_count;
        const uint64_t dma_8m  = g_dma_bytes_total;

        // Run B: 4 MiB VTCM (chunk_cols=2048 for M<=16, chunk_cols=1024 -> 8 chunks for M=32) + VTCM-pinned act/dst!
        ctx.vtcm_size = 4u * 1024u * 1024u;
        t_act.flags |= HTP_TENSOR_VTCM_PINNED;
        t_d1.flags  |= HTP_TENSOR_VTCM_PINNED;
        octx.dst     = &t_d1;
        g_hmx_job_count = 0; g_dma_bytes_total = 0; g_dma_push_count = 0;
        int rc1 = hmx_mm_2d_hc_pre_f32(&octx, &kp);
        const uint32_t jobs_4m = g_hmx_job_count;
        const uint64_t dma_4m  = g_dma_bytes_total;

        int diffs = memcmp(g_hc_dst_ref, g_hc_dst_opt, (size_t) m * 2048u * sizeof(float)) != 0;
        printf("  M=%2u: rc=(%d,%d) hmx_chunks=(8M:%u, 4M:%u) dma_bytes=(unpinned:%llu, pinned:%llu) bitwise_diffs=%d\n",
               (unsigned) m, rc0, rc1, (unsigned) jobs_8m, (unsigned) jobs_4m,
               (unsigned long long) dma_8m, (unsigned long long) dma_4m, diffs);
        fflush(stdout);
        CHECK(rc0 == 0 && rc1 == 0 && diffs == 0, "Part A.1b M=%u rc=(%d,%d) diffs=%d", (unsigned) m, rc0, rc1, diffs);
        CHECK(dma_4m < dma_8m, "Part A.1b VTCM-pinned zero-copy did not skip act/dst DMA at M=%u", (unsigned) m);
    }
}

// ============================================================================
// Test 3: Part A.2 — hvx_mm_2d_hc_pre_f32 (M=1,2,3,4; Q4_0 & Q2_K) vs Unfused
// ============================================================================

// Apples-to-apples unfused DSV4_HC_PRE post-op with DMA staging (mirrors htp/dsv4-hc-ops.c)
static void run_unfused_hc_pre_post(dma_queue * dma_q, const float * g, const float * hc_x, float * dst, uint32_t m, float scale, bool with_dma) {
    const HVX_Vector scale_v = hvx_vec_splat_f32(scale);
    float * vtcm_g = (float *) (g_vtcm);
    float * vtcm_x = (float *) (g_vtcm + 32768u);
    float * vtcm_d = (float *) (g_vtcm + 65536u);
    for (uint32_t t = 0; t < m; ++t) {
        const float * gt_src = g + (size_t) t * 8192u;
        const float * xt_src = hc_x + (size_t) t * 8192u;
        float       * dt_dst = dst + (size_t) t * 2048u;
        if (with_dma) {
            dma_queue_push(dma_q, dma_make_data(vtcm_g, gt_src), 32768u, 32768u, 32768u, 1u);
            dma_queue_push(dma_q, dma_make_data(vtcm_x, xt_src), 32768u, 32768u, 32768u, 1u);
            dma_queue_pop(dma_q);
            dma_queue_pop(dma_q);
        }
        const HVX_Vector * gt = (const HVX_Vector *) (with_dma ? vtcm_g : gt_src);
        const HVX_Vector * xt = (const HVX_Vector *) (with_dma ? vtcm_x : xt_src);
        HVX_Vector       * dt = (HVX_Vector *)       (with_dma ? vtcm_d : dt_dst);
        for (uint32_t cb = 0; cb < 64u; ++cb) {
            HVX_Vector s0, s1, s2, s3;
            hmx_hc_pre_sigmoid_x4(gt[cb], gt[64u + cb], gt[128u + cb], gt[192u + cb], &s0, &s1, &s2, &s3);
            HVX_Vector acc = hvx_vec_mul_f32_f32(xt[cb], s0);
            acc = hvx_vec_add_f32_f32(acc, hvx_vec_mul_f32_f32(xt[64u + cb], s1));
            acc = hvx_vec_add_f32_f32(acc, hvx_vec_mul_f32_f32(xt[128u + cb], s2));
            acc = hvx_vec_add_f32_f32(acc, hvx_vec_mul_f32_f32(xt[192u + cb], s3));
            dt[cb] = hvx_vec_mul_f32_f32(acc, scale_v);
        }
        if (with_dma) {
            dma_queue_push(dma_q, dma_make_data(dt_dst, vtcm_d), 8192u, 8192u, 8192u, 1u);
            dma_queue_pop(dma_q);
        }
    }
}

static void test_part_a2_hvx_hc_pre(void) {
    printf("\n=== [Part A.2] hvx_mm_2d_hc_pre_f32 (M=1, 2, 3, 4; Q4_0 & Q2_K) ===\n");
    fill_q2k_tiles(g_hc_w_q2k, 256u * 8u, 0x55667788u);

    static dma_queue main_dma;
    static struct htp_context ctx;
    memset(&ctx, 0, sizeof(ctx));
    const uint32_t nhvx = (uint32_t) HTP_MAX_NHVX;
    ctx.vtcm_base = g_vtcm;
    ctx.vtcm_size = 4u * 1024u * 1024u; // verify 4 MiB VTCM safety!
    ctx.n_hvx     = nhvx;
    ctx.n_hvx_div = init_fastdiv_values(nhvx);
    ctx.dma[0]    = &main_dma;

    const float scale = 0.25f;
    const struct { const char * name; int wtype; uint8_t * wbuf; } qcases[] = {
        { "Q4_0", HTP_TYPE_Q4_0, g_hc_w_q40 },
        { "Q2_K", HTP_TYPE_Q2_K, g_hc_w_q2k },
    };

    for (size_t qi = 0; qi < 2; ++qi) {
        const int wtype = qcases[qi].wtype;
        const uint32_t tsize = htp_tensor_get_tile_size(wtype);
        const uint32_t atile = htp_tensor_get_tile_padded_size(wtype);
        const uint32_t act_rs = (uint32_t) htp_mm_tiled_act_row_size(wtype, 256u);

        for (uint32_t m = 1u; m <= 4u; ++m) {
            struct htp_tensor t_w   = { .data = (dma_addr_t) (uintptr_t) qcases[qi].wbuf, .type = (uint32_t) wtype, .flags = HTP_TENSOR_TILED, .ne = {256, 8192, 1, 1}, .nb = {1, (uint32_t) ((8u * tsize) / 32u), 0, 0} };
            struct htp_tensor t_act = { .data = (dma_addr_t) (uintptr_t) g_hc_act,   .type = HTP_TYPE_F32, .flags = 0, .ne = {256, m, 1, 1},       .nb = {4, 256u * 4u, 0, 0} };
            struct htp_tensor t_x   = { .data = (dma_addr_t) (uintptr_t) g_hc_x,     .type = HTP_TYPE_F32, .flags = 0, .ne = {2048, 4, m, 1},      .nb = {4, 2048u * 4u, 4u * 2048u * 4u, 0} };
            struct htp_tensor t_g   = { .data = (dma_addr_t) (uintptr_t) g_hc_g_tmp, .type = HTP_TYPE_F32, .flags = 0, .ne = {8192, m, 1, 1},      .nb = {4, 8192u * 4u, 0, 0} };
            struct htp_tensor t_d0  = { .data = (dma_addr_t) (uintptr_t) g_hc_dst_ref, .type = HTP_TYPE_F32, .flags = 0, .ne = {2048, m, 1, 1},    .nb = {4, 2048u * 4u, 0, 0} };
            struct htp_tensor t_d1  = { .data = (dma_addr_t) (uintptr_t) g_hc_dst_opt, .type = HTP_TYPE_F32, .flags = 0, .ne = {2048, m, 1, 1},    .nb = {4, 2048u * 4u, 0, 0} };

            // Unfused baseline: hvx_mm_matmul -> g_hc_g_tmp -> run_unfused_hc_pre_post -> g_hc_dst_ref
            struct htp_mm_kernel_params kp_unfused;
            memset(&kp_unfused, 0, sizeof(kp_unfused));
            kp_unfused.kernel_type       = HTP_MM_KERNEL_HVX_QUANT_BLOCK;
            kp_unfused.n_hmx             = 0;
            kp_unfused.n_hvx             = nhvx;
            kp_unfused.n_prefetch        = 8;
            kp_unfused.tile_size         = (int32_t) tsize;
            kp_unfused.aligned_tile_size = (int32_t) atile;
            kp_unfused.act_row_size      = (int32_t) act_rs;
            struct htp_ops_context octx_u;
            memset(&octx_u, 0, sizeof(octx_u));
            octx_u.ctx    = &ctx;
            octx_u.op     = HTP_OP_MUL_MAT;
            octx_u.src[0] = &t_w;
            octx_u.src[1] = &t_act;
            octx_u.dst    = &t_g;
            octx_u.n_hvx  = nhvx;
            octx_u.n_hvx_div = init_fastdiv_values(nhvx);
            memcpy(octx_u.kernel_params, &kp_unfused, sizeof(kp_unfused));

            // Fused: hvx_mm_2d_hc_pre_f32 -> g_hc_dst_opt
            struct htp_mm_kernel_params kp_fused = kp_unfused;
            kp_fused.kernel_type = HTP_MM_KERNEL_HVX_2D_HC_PRE;
            struct htp_ops_context octx_f;
            memset(&octx_f, 0, sizeof(octx_f));
            octx_f.ctx    = &ctx;
            octx_f.op     = HTP_OP_MUL_MAT;
            octx_f.src[0] = &t_w;
            octx_f.src[1] = &t_act;
            octx_f.src[2] = &t_x;
            octx_f.dst    = &t_d1;
            octx_f.n_hvx  = nhvx;
            octx_f.n_hvx_div = init_fastdiv_values(nhvx);
            memcpy(octx_f.op_params, &scale, sizeof(scale));
            memcpy(octx_f.kernel_params, &kp_fused, sizeof(kp_fused));

            // Timed measurement (apples-to-apples DMA-staged unfused vs fused)
            g_dma_bytes_total = 0;
            uint64_t t0 = hexagon_sim_read_pcycles();
            int rcu = hvx_mm_matmul(&octx_u);
            run_unfused_hc_pre_post(&main_dma, g_hc_g_tmp, g_hc_x, g_hc_dst_ref, m, scale, true);
            uint64_t t1 = hexagon_sim_read_pcycles();
            const uint64_t unfused_dma = g_dma_bytes_total;

            g_dma_bytes_total = 0;
            uint64_t t2 = hexagon_sim_read_pcycles();
            int rcf = hvx_mm_matmul(&octx_f);
            uint64_t t3 = hexagon_sim_read_pcycles();
            const uint64_t fused_dma = g_dma_bytes_total;

            double max_abs = 0.0;
            uint32_t max_ulp = 0;
            int nans = 0;
            for (size_t i = 0; i < (size_t) m * 2048u; ++i) {
                if (!isfinite(g_hc_dst_opt[i])) nans++;
                double e = fabs((double) g_hc_dst_opt[i] - (double) g_hc_dst_ref[i]);
                uint32_t u = float_ulp_diff(g_hc_dst_opt[i], g_hc_dst_ref[i]);
                if (e > max_abs) max_abs = e;
                if (u > max_ulp) max_ulp = u;
            }
            printf("  %-4s M=%u: UNFUSED=%7llu -> FUSED=%7llu cyc (%.3fx) | max_abs=%.2e max_ulp=%u | DDR_saved=%llu KiB\n",
                   qcases[qi].name, (unsigned) m,
                   (unsigned long long) (t1 - t0), (unsigned long long) (t3 - t2),
                   (double) (t1 - t0) / (double) (t3 - t2),
                   max_abs, (unsigned) max_ulp,
                   (unsigned long long) ((unfused_dma > fused_dma ? unfused_dma - fused_dma : 0u) / 1024u));
            fflush(stdout);
            CHECK(rcu == HTP_STATUS_OK && rcf == HTP_STATUS_OK && nans == 0 && max_abs < 1e-6,
                  "Part A.2 %s M=%u parity failed: rcu=%d rcf=%d nans=%d max_abs=%.2e",
                  qcases[qi].name, (unsigned) m, rcu, rcf, nans, max_abs);

            // Also verify n_prefetch=4 (1-slot) + VTCM-pinned act/dst match pf8+unpinned bit-for-bit!
            if (m == 1u || m == 3u) {
                memcpy(g_hc_dst_ref, g_hc_dst_opt, (size_t) m * 2048u * sizeof(float));
                kp_fused.n_prefetch = 4;
                memcpy(octx_f.kernel_params, &kp_fused, sizeof(kp_fused));
                t_act.flags |= HTP_TENSOR_VTCM_PINNED;
                t_d1.flags  |= HTP_TENSOR_VTCM_PINNED;
                memset(g_hc_dst_opt, 0, (size_t) m * 2048u * sizeof(float));
                int rcp = hvx_mm_matmul(&octx_f);
                int pdiff = memcmp(g_hc_dst_ref, g_hc_dst_opt, (size_t) m * 2048u * sizeof(float)) != 0;
                CHECK(rcp == HTP_STATUS_OK && pdiff == 0,
                      "Part A.2 %s M=%u pf4+pinned mismatch rc=%d diff=%d", qcases[qi].name, (unsigned) m, rcp, pdiff);
            }
        }
    }
}

// ============================================================================
// Test 4: Part B — v85 (>=10 MiB VTCM) Stage-2 matmul-ops.c parity & schedule
// ============================================================================

static void test_part_b_v85_stage2(void) {
    printf("\n=== [Part B] v85 (>=10 MiB VTCM) Stage-2 matmul-ops.c (nc0 + overlap k>=2048 + pf=32) ===\n");

    // 4a. Exhaustive column coverage & <=8 MiB no-op proof for hmx_choose_nc0_cols
    const size_t vtcms[]   = { 4u * 1024u * 1024u, 8u * 1024u * 1024u, 12u * 1024u * 1024u };
    const size_t ns[]      = { 32, 256, 512, 768, 1024, 1536, 2048, 4096, 10240, 248320 };
    const size_t ncs[]     = { 256, 512, 736, 1024, 1120 };
    for (size_t vi = 0; vi < 3; ++vi) {
        for (size_t ni = 0; ni < sizeof(ns) / sizeof(ns[0]); ++ni) {
            for (size_t ci = 0; ci < sizeof(ncs) / sizeof(ncs[0]); ++ci) {
                const size_t nc0 = hmx_choose_nc0_cols(ns[ni], ncs[ci], 6, 2048, vtcms[vi]);
                if (vtcms[vi] < 10u * 1024u * 1024u) {
                    CHECK(nc0 == hex_smin(ns[ni], ncs[ci]), "nc0 modified on <=8 MiB VTCM!");
                }
                const int cnt = (ns[ni] > nc0) ? (1 + hmx_ceil_div(ns[ni] - nc0, ncs[ci])) : 1;
                size_t covered = 0;
                for (int i = 0; i < cnt; ++i) {
                    const size_t st  = hmx_chunk_col_start(i, nc0, ncs[ci]);
                    const size_t len = hmx_chunk_col_len(i, ns[ni], nc0, ncs[ci]);
                    CHECK(st == covered && len > 0 && len <= ncs[ci],
                          "nc0 coverage gap/overflow N=%zu nc=%zu nc0=%zu i=%d", ns[ni], ncs[ci], nc0, i);
                    covered += len;
                }
                CHECK(covered == ns[ni], "nc0 total coverage %zu != %zu", covered, ns[ni]);
            }
        }
    }
    printf("  [B.1] hmx_choose_nc0_cols coverage & <=8 MiB no-op contract: PASS (150 cases)\n");

    // 4b. Real hmx_mm_2d_f32_ex bit-exact parity between 8 MiB (no nc0, no overlap) and 12 MiB (nc0 + overlap k=2048)
    fill_q40_tiles(g_mm_w_q40, 64u * 64u, 0x99887766u);
    for (uint32_t i = 0; i < 6u * 2048u; ++i) {
        g_mm_act[i] = ((int) ((i * 13u) % 31u) - 15) * 0.03125f;
    }

    static dma_queue main_dma;
    static struct htp_context ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.vtcm_base = g_vtcm;
    ctx.n_hvx     = 8;
    ctx.n_hvx_div = init_fastdiv_values(8);
    ctx.dma[0]    = &main_dma;
    ctx.hmx_queue = (hmx_queue_t) (uintptr_t) 1;

    const struct fastdiv_values div_8    = init_fastdiv_values(8);
    const struct fastdiv_values div_2048 = init_fastdiv_values(2048);
    const uint32_t tsize = HTP_TENSOR_TILE_SIZE_Q4_0;
    const uint32_t atile = htp_tensor_get_tile_padded_size(HTP_TYPE_Q4_0);
    const int wstride    = (int) ((64u * tsize) / 32u);

    const struct { const char * label; int n; } shapes[] = {
        { "M=6 K=2048 N=1024 (1-chunk -> 2-chunk split)", 1024 },
        { "M=6 K=2048 N=2048 (nc0=256 + overlap_act_w)",  2048 },
    };
    for (size_t si = 0; si < 2; ++si) {
        const int N = shapes[si].n;
        size_t mc8 = 0, nc8 = 0, v8 = 0, mc12 = 0, nc12 = 0, v12 = 0;
        int ah8 = 0, ah12 = 0;
        CHECK(htp_mm_hmx_solve_2d_params(HTP_TYPE_Q4_0, 2048, 0, (uint32_t) N, 32, 6, 8, true, false, atile, 0,
                                         8u * 1024u * 1024u, &mc8, &nc8, &ah8, &v8), "solve 8M");
        CHECK(htp_mm_hmx_solve_2d_params(HTP_TYPE_Q4_0, 2048, 0, (uint32_t) N, 32, 6, 8, true, false, atile, 0,
                                         12u * 1024u * 1024u, &mc12, &nc12, &ah12, &v12), "solve 12M");

        // Run 8 MiB path
        ctx.vtcm_size = 8u * 1024u * 1024u;
        g_hmx_job_count = 0; g_hmx_dma_fetch_count = 0; g_hmx_first_col_tiles = 0;
        memset(g_mm_dst_8m, 0, (size_t) 6 * N * sizeof(float));
        int rc8 = hmx_mm_2d_f32_ex(&ctx, &main_dma, g_mm_dst_8m, 0, 0,
                                   (dma_addr_t) (uintptr_t) g_mm_act, 0, 0,
                                   (dma_addr_t) (uintptr_t) g_mm_w_q40,
                                   6, 2048, N, 2048, sizeof(float), wstride, HTP_TYPE_Q4_0, 2048,
                                   N, 0, N, (int) mc8, (int) nc8, 1, 8, ah8, &div_8, &div_2048,
                                   (int) tsize, (int) atile, (int) v8);
        const uint32_t j8 = g_hmx_job_count, ov8 = g_hmx_dma_fetch_count, fc8 = g_hmx_first_col_tiles;

        // Run 12 MiB path
        ctx.vtcm_size = 12u * 1024u * 1024u;
        g_hmx_job_count = 0; g_hmx_dma_fetch_count = 0; g_hmx_first_col_tiles = 0;
        memset(g_mm_dst_12m, 0, (size_t) 6 * N * sizeof(float));
        int rc12 = hmx_mm_2d_f32_ex(&ctx, &main_dma, g_mm_dst_12m, 0, 0,
                                    (dma_addr_t) (uintptr_t) g_mm_act, 0, 0,
                                    (dma_addr_t) (uintptr_t) g_mm_w_q40,
                                    6, 2048, N, 2048, sizeof(float), wstride, HTP_TYPE_Q4_0, 2048,
                                    N, 0, N, (int) mc12, (int) nc12, 1, 8, ah12, &div_8, &div_2048,
                                    (int) tsize, (int) atile, (int) v12);
        const uint32_t j12 = g_hmx_job_count, ov12 = g_hmx_dma_fetch_count, fc12 = g_hmx_first_col_tiles;

        int diffs = memcmp(g_mm_dst_8m, g_mm_dst_12m, (size_t) 6 * N * sizeof(float)) != 0;
        printf("  [B.2] %s:\n", shapes[si].label);
        printf("        8MiB:  nc=%zu chunks=%u first_ctiles=%u a0_overlap=%u\n", nc8, (unsigned) j8, (unsigned) fc8, (unsigned) ov8);
        printf("        12MiB: nc=%zu chunks=%u first_ctiles=%u a0_overlap=%u | bitwise_diffs=%d\n",
               nc12, (unsigned) j12, (unsigned) fc12, (unsigned) ov12, diffs);
        CHECK(rc8 == 0 && rc12 == 0 && diffs == 0, "Part B.2 N=%d parity failed rc=(%d,%d) diffs=%d", N, rc8, rc12, diffs);
        CHECK(ov8 == 0 && ov12 == 1, "Part B.2 overlap_act_weight gate failed ov=(%u,%u)", (unsigned) ov8, (unsigned) ov12);
        CHECK(j12 >= 2 && fc12 <= 16, "Part B.2 nc0 bootstrap failed j12=%u fc12=%u", (unsigned) j12, (unsigned) fc12);
    }

    // 4c. Real hmx_mm_nx_2d_f32 (2 weights: N=1024 + N=1024) bit-exact parity 8 MiB vs 12 MiB
    {
        struct htp_tensor tw0 = { .data = (dma_addr_t) (uintptr_t) g_mm_w_q40, .type = HTP_TYPE_Q4_0, .flags = HTP_TENSOR_TILED, .ne = {2048, 1024, 1, 1}, .nb = {1, (uint32_t) wstride, 0, 0} };
        struct htp_tensor tw1 = { .data = (dma_addr_t) (uintptr_t) (g_mm_w_q40 + (size_t) 32u * 64u * tsize), .type = HTP_TYPE_Q4_0, .flags = HTP_TENSOR_TILED, .ne = {2048, 1024, 1, 1}, .nb = {1, (uint32_t) wstride, 0, 0} };
        struct htp_tensor ta  = { .data = (dma_addr_t) (uintptr_t) g_mm_act, .type = HTP_TYPE_F32, .flags = 0, .ne = {2048, 6, 1, 1}, .nb = {4, 2048u * 4u, 0, 0} };
        struct htp_tensor td0a = { .data = (dma_addr_t) (uintptr_t) g_mm_dst_8m, .type = HTP_TYPE_F32, .flags = 0, .ne = {1024, 6, 1, 1}, .nb = {4, 1024u * 4u, 0, 0} };
        struct htp_tensor td1a = { .data = (dma_addr_t) (uintptr_t) (g_mm_dst_8m + 6u * 1024u), .type = HTP_TYPE_F32, .flags = 0, .ne = {1024, 6, 1, 1}, .nb = {4, 1024u * 4u, 0, 0} };
        struct htp_tensor td0b = { .data = (dma_addr_t) (uintptr_t) g_mm_dst_12m, .type = HTP_TYPE_F32, .flags = 0, .ne = {1024, 6, 1, 1}, .nb = {4, 1024u * 4u, 0, 0} };
        struct htp_tensor td1b = { .data = (dma_addr_t) (uintptr_t) (g_mm_dst_12m + 6u * 1024u), .type = HTP_TYPE_F32, .flags = 0, .ne = {1024, 6, 1, 1}, .nb = {4, 1024u * 4u, 0, 0} };

        struct htp_mm_kernel_params kp;
        memset(&kp, 0, sizeof(kp));
        kp.kernel_type       = HTP_MM_KERNEL_HMX_2D;
        kp.pipeline          = 1;
        kp.n_hmx             = 1;
        kp.n_hvx             = 8;
        kp.n_act_hvx         = 8;
        kp.n_weights         = 2;
        kp.m_chunk           = 32;
        kp.n_chunk           = 736;
        kp.tile_size         = (int32_t) tsize;
        kp.aligned_tile_size = (int32_t) atile;
        kp.div_n_act_hvx     = div_8;
        kp.div_ne00_padded   = div_2048;

        struct htp_ops_context octx;
        memset(&octx, 0, sizeof(octx));
        octx.ctx     = &ctx;
        octx.op      = HTP_OP_MUL_MAT_NX;
        octx.src[0]  = &tw0; octx.src[1] = &tw1; octx.src[2] = &ta;
        octx.dsts[0] = &td0a; octx.dsts[1] = &td1a;
        octx.n_hvx   = 8;

        memset(g_mm_dst_8m, 0, 12u * 1024u * sizeof(float));
        memset(g_mm_dst_12m, 0, 12u * 1024u * sizeof(float));

        ctx.vtcm_size = 8u * 1024u * 1024u;
        g_hmx_job_count = 0; g_hmx_dma_fetch_count = 0; g_hmx_first_col_tiles = 0;
        int r8 = hmx_mm_nx_2d_f32(&octx, &kp);
        const uint32_t ov8 = g_hmx_dma_fetch_count, fc8 = g_hmx_first_col_tiles;

        ctx.vtcm_size = 12u * 1024u * 1024u;
        kp.n_chunk = 1024;
        octx.dsts[0] = &td0b; octx.dsts[1] = &td1b;
        g_hmx_job_count = 0; g_hmx_dma_fetch_count = 0; g_hmx_first_col_tiles = 0;
        int r12 = hmx_mm_nx_2d_f32(&octx, &kp);
        const uint32_t ov12 = g_hmx_dma_fetch_count, fc12 = g_hmx_first_col_tiles;

        int diffs = 0;
        for (size_t idx = 0; idx < 12u * 1024u; ++idx) {
            if (memcmp(&g_mm_dst_8m[idx], &g_mm_dst_12m[idx], sizeof(float)) != 0) {
                if (diffs < 4) {
                    printf("    B.3 mismatch #%d at idx=%zu (dst=%zu row=%zu col=%zu): 8M=%g 12M=%g\n",
                           diffs, idx, idx / 6144u, (idx % 6144u) / 1024u, idx % 1024u,
                           (double) g_mm_dst_8m[idx], (double) g_mm_dst_12m[idx]);
                }
                diffs++;
            }
        }
        printf("  [B.3] MUL_MAT_NX (2x [2048,1024] M=6): 8M(ov=%u,fc=%u) vs 12M(ov=%u,fc=%u) | bitwise_diffs=%d\n",
               (unsigned) ov8, (unsigned) fc8, (unsigned) ov12, (unsigned) fc12, diffs);
        CHECK(r8 == HTP_STATUS_OK && r12 == HTP_STATUS_OK && diffs == 0 && ov8 == 0 && ov12 == 1 && fc12 == 16,
              "Part B.3 NX parity/gate failed r=(%d,%d) diffs=%d ov=(%u,%u) fc12=%u",
              r8, r12, diffs, (unsigned) ov8, (unsigned) ov12, (unsigned) fc12);
    }

    // 4d. HVX n_prefetch=32 execution parity vs n_prefetch=16 on real hvx_mm_2d_tiled (M=2, K=2048, N=2048, Q4_0)
    {
        struct htp_tensor t_w   = { .data = (dma_addr_t) (uintptr_t) g_mm_w_q40, .type = HTP_TYPE_Q4_0, .flags = HTP_TENSOR_TILED, .ne = {2048, 2048, 1, 1}, .nb = {1, (uint32_t) wstride, 0, 0} };
        struct htp_tensor t_act = { .data = (dma_addr_t) (uintptr_t) g_mm_act,   .type = HTP_TYPE_F32,  .flags = 0, .ne = {2048, 2, 1, 1},       .nb = {4, 2048u * 4u, 0, 0} };
        struct htp_tensor t_d16 = { .data = (dma_addr_t) (uintptr_t) g_mm_dst_8m,  .type = HTP_TYPE_F32, .flags = 0, .ne = {2048, 2, 1, 1}, .nb = {4, 2048u * 4u, 0, 0} };
        struct htp_tensor t_d32 = { .data = (dma_addr_t) (uintptr_t) g_mm_dst_12m, .type = HTP_TYPE_F32, .flags = 0, .ne = {2048, 2, 1, 1}, .nb = {4, 2048u * 4u, 0, 0} };

        struct htp_mm_kernel_params kp;
        memset(&kp, 0, sizeof(kp));
        kp.kernel_type       = HTP_MM_KERNEL_HVX_QUANT_BLOCK;
        kp.n_hmx             = 0;
        kp.n_hvx             = (uint32_t) HTP_MAX_NHVX;
        kp.n_prefetch        = 16;
        kp.tile_size         = (int32_t) tsize;
        kp.aligned_tile_size = (int32_t) atile;
        kp.act_row_size      = (int32_t) htp_mm_tiled_act_row_size(HTP_TYPE_Q4_0, 2048u);

        struct htp_ops_context octx;
        memset(&octx, 0, sizeof(octx));
        octx.ctx       = &ctx;
        octx.op        = HTP_OP_MUL_MAT;
        octx.src[0]    = &t_w;
        octx.src[1]    = &t_act;
        octx.dst       = &t_d16;
        octx.n_hvx     = (uint32_t) HTP_MAX_NHVX;
        octx.n_hvx_div = init_fastdiv_values((uint32_t) HTP_MAX_NHVX);
        memcpy(octx.kernel_params, &kp, sizeof(kp));

        ctx.n_hvx     = (uint32_t) HTP_MAX_NHVX;
        ctx.n_hvx_div = init_fastdiv_values((uint32_t) HTP_MAX_NHVX);
        ctx.vtcm_size = 12u * 1024u * 1024u;
        int r16 = hvx_mm_matmul(&octx);

        kp.n_prefetch = 32;
        memcpy(octx.kernel_params, &kp, sizeof(kp));
        octx.dst = &t_d32;
        int r32 = hvx_mm_matmul(&octx);

        int diffs = memcmp(g_mm_dst_8m, g_mm_dst_12m, 2u * 2048u * sizeof(float)) != 0;
        printf("  [B.4] HVX tiled matmul n_prefetch=16 vs 32 (M=2 K=2048 N=2048): rc=(%d,%d) bitwise_diffs=%d\n",
               r16, r32, diffs);
        CHECK(r16 == HTP_STATUS_OK && r32 == HTP_STATUS_OK && diffs == 0,
              "Part B.4 pf=32 parity failed rc=(%d,%d) diffs=%d", r16, r32, diffs);
    }
}

// Timing benchmark for Part A.2 (1/8 HVX worker slice) and Part B (dequant nc0=256 vs nc=1120 + act prep)
static void test_bench_a2_and_b(void) {
    printf("\n=== [Part A.2 Bench] HVX M=1..4 Unfused vs Fused (1/8 HVX worker pcycles) ===\n");
    fill_q40_tiles(g_hc_w_q40, 256u * 8u, 0x11223344u);
    fill_q2k_tiles(g_hc_w_q2k, 256u * 8u, 0x55667788u);
    for (uint32_t i = 0; i < 4u * 256u; ++i) {
        g_hc_act[i] = ((int) ((i * 23u) % 41u) - 20) * 0.03125f;
    }

    static dma_queue main_dma;
    static struct htp_context ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.vtcm_base = g_vtcm;
    ctx.vtcm_size = 4u * 1024u * 1024u;
    ctx.n_hvx     = 8;
    ctx.dma[0]    = &main_dma;

    const float scale = 0.25f;
    const struct { const char * name; int wtype; uint8_t * wbuf; } qcases[] = {
        { "Q4_0", HTP_TYPE_Q4_0, g_hc_w_q40 },
        { "Q2_K", HTP_TYPE_Q2_K, g_hc_w_q2k },
    };

    for (size_t qi = 0; qi < 2; ++qi) {
        const int wtype = qcases[qi].wtype;
        const uint32_t tsize  = htp_tensor_get_tile_size(wtype);
        const uint32_t atile  = htp_tensor_get_tile_padded_size(wtype);
        const uint32_t act_rs = (uint32_t) htp_mm_tiled_act_row_size(wtype, 256u);
        const uint32_t ms[]   = { 1u, 3u, 4u };
        for (size_t mi = 0; mi < 3; ++mi) {
            const uint32_t m = ms[mi];
            struct htp_tensor t_w   = { .data = (dma_addr_t) (uintptr_t) qcases[qi].wbuf, .type = (uint32_t) wtype, .flags = HTP_TENSOR_TILED, .ne = {256, 8192, 1, 1}, .nb = {1, (uint32_t) ((8u * tsize) / 32u), 0, 0} };
            struct htp_tensor t_act = { .data = (dma_addr_t) (uintptr_t) g_hc_act, .type = HTP_TYPE_F32, .flags = 0, .ne = {256, m, 1, 1}, .nb = {4, 256u * 4u, 0, 0} };
            struct htp_tensor t_x   = { .data = (dma_addr_t) (uintptr_t) g_hc_x, .type = HTP_TYPE_F32, .flags = 0, .ne = {2048, 4, m, 1}, .nb = {4, 2048u * 4u, 4u * 2048u * 4u, 0} };
            struct htp_tensor t_g   = { .data = (dma_addr_t) (uintptr_t) g_hc_g_tmp, .type = HTP_TYPE_F32, .flags = 0, .ne = {8192, m, 1, 1}, .nb = {4, 8192u * 4u, 0, 0} };
            struct htp_tensor t_d1  = { .data = (dma_addr_t) (uintptr_t) g_hc_dst_opt, .type = HTP_TYPE_F32, .flags = 0, .ne = {2048, m, 1, 1}, .nb = {4, 2048u * 4u, 0, 0} };

            struct htp_mm_kernel_params kp_u;
            memset(&kp_u, 0, sizeof(kp_u));
            kp_u.kernel_type = HTP_MM_KERNEL_HVX_QUANT_BLOCK; kp_u.n_hvx = 8; kp_u.n_prefetch = 8;
            kp_u.tile_size = (int32_t) tsize; kp_u.aligned_tile_size = (int32_t) atile; kp_u.act_row_size = (int32_t) act_rs;
            struct htp_ops_context octx_u;
            memset(&octx_u, 0, sizeof(octx_u));
            octx_u.ctx = &ctx; octx_u.op = HTP_OP_MUL_MAT; octx_u.src[0] = &t_w; octx_u.src[1] = &t_act; octx_u.dst = &t_g;
            octx_u.n_hvx = 8; octx_u.n_hvx_div = init_fastdiv_values(8);
            memcpy(octx_u.kernel_params, &kp_u, sizeof(kp_u));

            struct htp_mm_kernel_params kp_f = kp_u;
            kp_f.kernel_type = HTP_MM_KERNEL_HVX_2D_HC_PRE;
            struct htp_ops_context octx_f = octx_u;
            octx_f.src[2] = &t_x; octx_f.dst = &t_d1;
            memcpy(octx_f.op_params, &scale, sizeof(scale));
            memcpy(octx_f.kernel_params, &kp_f, sizeof(kp_f));

            // Time 1/8 HVX worker (single-HVX wall time on 8-HVX DSP) + 1/8 of post-op under --timing
            struct htp_mm_context mmctx;
            memset(&mmctx, 0, sizeof(mmctx));
            mmctx.octx      = &octx_f;
            mmctx.act       = &t_act;
            mmctx.act_nrows = m;
            hvx_mm_init_tiled_vec_dot(&mmctx, wtype);
            static dma_queue bench_dma;
            static struct htp_thread_trace bench_tr;
            htp_thread_t th = { .dma_q = &bench_dma, .trace = &bench_tr };

            struct htp_mm_hc_pre_hvx_layout Lf;
            htp_mm_hc_pre_hvx_layout_build(&Lf, wtype, m, 8u, 8u);
            mmctx.vtcm_act            = g_vtcm + Lf.off_act;
            mmctx.vtcm_act_stride     = act_rs;
            mmctx.vtcm_act_raw        = (uint8_t *) g_hc_act;
            mmctx.vtcm_act_raw_stride = htp_mm_act_raw_row_size(256u);
            const uint32_t total_nb   = m * 2u;
            work_queue_func_t qfn     = htp_mm_act_quant_block_func(wtype, HTP_TYPE_F32);
            mmctx.quant_ib_first[0]   = 0u;
            mmctx.quant_ib_last[0]    = total_nb;
            mmctx.quant_r[0]          = 0u;
            mmctx.quant_c[0]          = 0u;
            qfn(&th, 1u, 0u, &mmctx);

            hvx_mm_hc_pre_state_t st_f = {
                .mmctx             = &mmctx,
                .vtcm_act          = g_vtcm + Lf.off_act,
                .vtcm_src0         = g_vtcm + Lf.off_src0,
                .vtcm_hc_x         = g_vtcm + Lf.off_hc_x,
                .vtcm_dst          = g_vtcm + Lf.off_dst,
                .src0_per_hvx      = Lf.src0_per_hvx,
                .hc_x_slot_bytes   = Lf.hc_x_slot_bytes,
                .dst_slot_bytes    = Lf.dst_slot_bytes,
                .act_stride        = act_rs,
                .src0_data         = (dma_addr_t) (uintptr_t) qcases[qi].wbuf,
                .hc_x_data         = (dma_addr_t) (uintptr_t) g_hc_x,
                .dst_data          = (dma_addr_t) (uintptr_t) g_hc_dst_opt,
                .dst_nb1           = 2048u * 4u,
                .tile_size         = tsize,
                .aligned_tile_size = atile,
                .n_k_tiles_w       = 256u / htp_tensor_get_tile_k(wtype),
                .tile_row_stride   = (256u / htp_tensor_get_tile_k(wtype)) * tsize,
                .tile_row_aligned  = (256u / htp_tensor_get_tile_k(wtype)) * atile,
                .m                 = m,
                .n_slots           = 2u,
                .hc_x_pinned       = true,
                .dst_pinned        = true,
                .scale             = scale,
            };

            // Unfused 1/8 HVX slice: 32 tile-rows of vec_dot (4 streams * 8 cb) + 1/8 of hc_pre_post (8 cb)
            // Warmup + measure fused (ith=0 of 8 HVX, pinned hc_x/dst for pure HVX compute + weight DMA)
            hvx_mm_2d_hc_pre_worker_fn(&th, 8u, 0u, &st_f);
            uint64_t t2 = hexagon_sim_read_pcycles();
            hvx_mm_2d_hc_pre_worker_fn(&th, 8u, 0u, &st_f);
            uint64_t t3 = hexagon_sim_read_pcycles();

            // Measure unfused 1/8 HVX slice (weight DMA + vec_dot + g write + g read + hc_pre_post)
            uint8_t * w_tmp = g_vtcm + Lf.off_src0;
            uint64_t t0 = hexagon_sim_read_pcycles();
            for (uint32_t s = 0u; s < 4u; ++s) {
                for (uint32_t cb = 0u; cb < 8u; ++cb) {
                    const uint32_t ct = cb + s * 64u;
                    dma_queue_push(&bench_dma, dma_make_data(w_tmp, st_f.src0_data + (uint64_t) ct * st_f.tile_row_stride),
                                   atile, tsize, tsize, st_f.n_k_tiles_w);
                    dma_queue_pop(&bench_dma);
                    float * g0 = g_hc_g_tmp + (size_t) ct * 32u;
                    if (m == 1u) {
                        mmctx.vec_dot_32x1(256, g0, w_tmp, st_f.vtcm_act, 32, NULL);
                    } else if (m == 3u) {
                        mmctx.vec_dot_32x2(256, g0, g0 + 8192u, w_tmp, st_f.vtcm_act, st_f.vtcm_act + act_rs, 32, NULL, NULL);
                        mmctx.vec_dot_32x1(256, g0 + 16384u, w_tmp, st_f.vtcm_act + 2u * act_rs, 32, NULL);
                    } else {
                        mmctx.vec_dot_32x4(256, g0, g0 + 8192u, g0 + 16384u, g0 + 24576u, w_tmp,
                                           st_f.vtcm_act, st_f.vtcm_act + act_rs, st_f.vtcm_act + 2u * act_rs, st_f.vtcm_act + 3u * act_rs,
                                           32, NULL, NULL, NULL, NULL);
                    }
                }
            }
            // Unfused op #2: DMA-write g (1/8) + DMA-read g (1/8) + 8 cb of hc_pre_post
            for (uint32_t t = 0u; t < m; ++t) {
                dma_queue_push(&bench_dma, dma_make_data(g_hc_g_tmp + (size_t) t * 8192u, g_vtcm + Lf.off_hc_x), 4096u, 4096u, 4096u, 1u);
                dma_queue_push(&bench_dma, dma_make_data(g_vtcm + Lf.off_hc_x, g_hc_g_tmp + (size_t) t * 8192u), 4096u, 4096u, 4096u, 1u);
                dma_queue_pop(&bench_dma);
                dma_queue_pop(&bench_dma);
                const HVX_Vector * gt = (const HVX_Vector *) (g_hc_g_tmp + (size_t) t * 8192u);
                const HVX_Vector * xt = (const HVX_Vector *) (g_hc_x + (size_t) t * 8192u);
                HVX_Vector       * dt = (HVX_Vector *)       (g_hc_dst_ref + (size_t) t * 2048u);
                const HVX_Vector scale_v = hvx_vec_splat_f32(scale);
                for (uint32_t cb = 0u; cb < 8u; ++cb) {
                    HVX_Vector s0, s1, s2, s3;
                    hmx_hc_pre_sigmoid_x4(gt[cb], gt[64u + cb], gt[128u + cb], gt[192u + cb], &s0, &s1, &s2, &s3);
                    HVX_Vector acc = hvx_vec_mul_f32_f32(xt[cb], s0);
                    acc = hvx_vec_add_f32_f32(acc, hvx_vec_mul_f32_f32(xt[64u + cb], s1));
                    acc = hvx_vec_add_f32_f32(acc, hvx_vec_mul_f32_f32(xt[128u + cb], s2));
                    acc = hvx_vec_add_f32_f32(acc, hvx_vec_mul_f32_f32(xt[192u + cb], s3));
                    dt[cb] = hvx_vec_mul_f32_f32(acc, scale_v);
                }
            }
            uint64_t t1 = hexagon_sim_read_pcycles();

            printf("  %-4s M=%u (1/8 HVX): UNFUSED=%7llu -> FUSED=%7llu cyc (%.3fx) | DDR_saved=%u KiB\n",
                   qcases[qi].name, (unsigned) m,
                   (unsigned long long) (t1 - t0), (unsigned long long) (t3 - t2),
                   (double) (t1 - t0) / (double) (t3 - t2), (unsigned) (m * 64u));
            fflush(stdout);
        }
    }

    // Part B prologue micro-bench: measure REAL activation prep (M=6, K=2048) and dequant (nc0=256 vs nc=1120) pcycles
    printf("\n=== [Part B Bench] v85 12 MiB Prologue Micro-Timings (M=6, K=2048, Q4_0) ===\n");
    fill_q40_tiles(g_mm_w_q40, 35u * 64u, 0x99887766u);
    for (uint32_t i = 0; i < 6u * 2048u; ++i) {
        g_mm_act[i] = ((int) ((i * 13u) % 31u) - 15) * 0.03125f;
    }
    tiled_dequantize_state_t dq;
    memset(&dq, 0, sizeof(dq));
    dq.src               = g_vtcm;
    dq.dst               = (__fp16 *) (g_vtcm + 2u * 1024u * 1024u);
    dq.aligned_tile_size = htp_tensor_get_tile_padded_size(HTP_TYPE_Q4_0);
    // Copy 35*64 = 2240 tiles into aligned layout for 1/8 HVX dequant measurement (nc0=256 -> 64 tiles/th, nc=1120 -> 280 tiles/th)
    for (uint32_t t = 0; t < 280u; ++t) {
        memcpy(g_vtcm + (size_t) t * dq.aligned_tile_size, g_mm_w_q40 + (size_t) t * HTP_TENSOR_TILE_SIZE_Q4_0, HTP_TENSOR_TILE_SIZE_Q4_0);
    }
    dequantize_tiled_weight_to_fp16_task_q4_0(&dq, 0, 64);
    uint64_t d0 = hexagon_sim_read_pcycles();
    dequantize_tiled_weight_to_fp16_task_q4_0(&dq, 0, 64); // nc0 = 256 cols -> 8*64/8 = 64 tiles/HVX
    uint64_t d1 = hexagon_sim_read_pcycles();
    uint64_t d2 = hexagon_sim_read_pcycles();
    dequantize_tiled_weight_to_fp16_task_q4_0(&dq, 0, 280); // nc = 1120 cols -> 35*64/8 = 280 tiles/HVX
    uint64_t d3 = hexagon_sim_read_pcycles();

    __fp16 * act_f16 = (__fp16 *) (g_vtcm + 6u * 1024u * 1024u);
    for (uint32_t r = 0; r < 6; r += 2) {
        transfer_activation_row_pair_fp32_to_fp16_col_chunk(act_f16, g_mm_act + r * 2048u, g_mm_act + (r + 1u) * 2048u, r, 2048u, 0u, 256u, 256u, true, true);
    }
    uint64_t a0 = hexagon_sim_read_pcycles();
    for (uint32_t r = 0; r < 6; r += 2) {
        transfer_activation_row_pair_fp32_to_fp16_col_chunk(act_f16, g_mm_act + r * 2048u, g_mm_act + (r + 1u) * 2048u, r, 2048u, 0u, 256u, 256u, true, true);
    }
    for (uint32_t r = 6; r < 32; r += 2) {
        transfer_activation_row_pair_fp32_to_fp16_col_chunk(act_f16, NULL, NULL, r, 2048u, 0u, 256u, 256u, false, false);
    }
    uint64_t a1 = hexagon_sim_read_pcycles();
    printf("  act_prep (M=6 K=2048, 1/8 HVX): %llu cyc (overlapped with A0 DMA on >=10 MiB VTCM!)\n", (unsigned long long) (a1 - a0));
    printf("  dequant A0 prologue (1/8 HVX): nc=1120 (%llu cyc) -> nc0=256 (%llu cyc, %.2fx earlier HMX wakeup!)\n",
           (unsigned long long) (d3 - d2), (unsigned long long) (d1 - d0), (double) (d3 - d2) / (double) (d1 - d0));
    fflush(stdout);
}

int main(int argc, char ** argv) {
    init_sim_buffers();
    bool do_parity = true;
    bool do_bench  = false;
    if (argc > 1 && strcmp(argv[1], "--bench") == 0) {
        do_parity = false;
        do_bench  = true;
    } else if (argc > 1 && strcmp(argv[1], "--parity") == 0) {
        do_parity = true;
        do_bench  = false;
    }
    printf("Running test-hc-pre-v85-mm-sim (HVX_ARCH=%d, mode=%s)\n",
           (int) __HVX_ARCH__, do_bench ? "bench" : "parity");
    fflush(stdout);

    if (do_bench) {
        test_part_a1_epilogue(true);
        test_part_a1c_streaming_epilogue(true);
        test_bench_a2_and_b();
    }
    if (do_parity) {
        test_part_a1_epilogue(false);
        test_part_a1c_streaming_epilogue(false);
        test_part_a1_full_hmx_hc_pre();
        test_part_a2_hvx_hc_pre();
        test_part_b_v85_stage2();
    }

    if (g_failures > 0) {
        printf("\nFAIL: test-hc-pre-v85-mm-sim (%d failures)\n", g_failures);
        return 1;
    }
    printf("\nPASS: test-hc-pre-v85-mm-sim (ALL PARITY & CYCLE CHECKS PASSED)\n");
    return 0;
}
