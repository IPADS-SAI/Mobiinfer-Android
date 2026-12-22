// Hexagon simulator parity & cycle benchmark for HMX FlashAttention softmax optimizations
// (mask-row classification, all-masked skip, zero-mask fast path, sparse -inf skip,
// fused S-load+rowmax, hoisted m_prev, and zero-convert Vqf32 rowsum).

#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "sim-stubs.h"
#include "flash-attn-ops.c"

// Reference softmax matching the pre-optimization 3-pass fa_softmax_impl algorithm.
static __attribute__((noinline)) void fa_softmax_ref(
        const htp_thread_t * th, unsigned int n, unsigned int i, void * data,
        bool has_mask, bool mask_broadcast, bool is_g1) {
    (void) th;
    fa_softmax_args_t *     args  = (fa_softmax_args_t *) data;
    struct hmx_fa_context * factx = args->factx;

    const size_t n_rows_g      = args->n_rows_g;
    const size_t kv_rows       = args->kv_rows;
    const size_t Bc            = args->Bc;
    const size_t n_row_vec_cnt = hmx_ceil_div(n_rows_g, 64);

    size_t vec_start = 0;
    size_t vec_end   = n_row_vec_cnt;
    if (n > 1) {
        const size_t vecs_per_t = fastdiv(n_row_vec_cnt + n - 1, &args->thread_div);
        vec_start = i * vecs_per_t;
        vec_end   = hex_smin(vec_start + vecs_per_t, n_row_vec_cnt);
    }
    if (vec_start >= n_row_vec_cnt) {
        return;
    }

    const size_t row_buf_stride = factx->row_buf_stride;
    HVX_Vector * my_row_buf0    = factx->vtcm_row_bufs + i * 2 * row_buf_stride;
    HVX_Vector * my_row_buf1    = my_row_buf0 + row_buf_stride;
    const HVX_Vector v_neg_inf  = Q6_Vh_vsplat_R(0xfbff);
    const HVX_Vector v_thresh   = Q6_Vh_vsplat_R(0xcc00);
    const HVX_Vector v_log2e    = hvx_vec_splat_f16(EXP_LOG2E_F);
    const HVX_Vector v_zero     = Q6_V_vzero();

    for (size_t r_vec_idx = vec_start; r_vec_idx < vec_end; ++r_vec_idx) {
        HVX_Vector rowmax_acc_v = v_neg_inf;
        HVX_Vector rowsum_acc_v = v_zero;
        HVX_Vector m_prev_v0    = factx->vtcm_m_vec[r_vec_idx * 2 + 0];
        HVX_Vector m_prev_v1    = factx->vtcm_m_vec[r_vec_idx * 2 + 1];

        for (uint32_t r_vec_off = 0; r_vec_off < 64; r_vec_off += 2) {
            uint32_t r = (uint32_t) (r_vec_idx * 64 + r_vec_off);
            if (r >= hex_align_up(n_rows_g, 2)) {
                break;
            }
            uint32_t       r0        = r / HMX_FP16_TILE_N_ROWS;
            uint32_t       r1        = r % HMX_FP16_TILE_N_ROWS;
            const __fp16 * s_ld_base = factx->vtcm_s_tiles[args->buf_idx] + r0 * HMX_FP16_TILE_N_ROWS * Bc;
            __fp16 *       p_st_base = factx->vtcm_p_tiles[args->buf_idx] + r0 * HMX_FP16_TILE_N_ROWS * Bc;

            for (size_t c = 0; c < kv_rows; c += 64) {
                size_t             ci       = c / 64;
                const HVX_Vector * pv_s_in0 = ((const HVX_Vector *) (s_ld_base + ci * HMX_FP16_TILE_N_ELMS * 2)) + r1 / 2;
                HVX_VectorPair     vp       = Q6_W_vdeal_VVR(pv_s_in0[16], pv_s_in0[0], -2);
                my_row_buf0[ci]             = Q6_V_lo_W(vp);
                my_row_buf1[ci]             = Q6_V_hi_W(vp);
            }

            HVX_Vector v_s_rowmax0 = v_neg_inf;
            HVX_Vector v_s_rowmax1 = v_neg_inf;
            if (has_mask) {
                for (size_t c = 0; c < kv_rows; c += 64) {
                    size_t         ci          = c / 64;
                    const size_t   ne          = hex_smin(kv_rows - c, 64);
                    HVX_VectorPred q_tail_keep = Q6_Q_vsetq2_R(ne * sizeof(__fp16));
                    HVX_Vector     v_mask0;
                    HVX_Vector     v_mask1     = v_neg_inf;
                    if (mask_broadcast && !is_g1) {
                        const size_t qi0 = fastdiv(r + 0, &factx->div_G);
                        v_mask0          = *(const HVX_Vector *) (args->mask_vtcm + qi0 * args->mask_vtcm_row_stride + c);
                        if (r + 1 < n_rows_g) {
                            const size_t qi1 = fastdiv(r + 1, &factx->div_G);
                            v_mask1          = (qi1 == qi0)
                                ? v_mask0
                                : *(const HVX_Vector *) (args->mask_vtcm + qi1 * args->mask_vtcm_row_stride + c);
                        }
                    } else {
                        v_mask0 = *(const HVX_Vector *) (args->mask_vtcm + (r + 0) * args->mask_vtcm_row_stride + c);
                        if (r + 1 < n_rows_g) {
                            v_mask1 = *(const HVX_Vector *) (args->mask_vtcm + (r + 1) * args->mask_vtcm_row_stride + c);
                        }
                    }
                    HVX_VectorPred q_keep0 = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VhfVhf(v_mask0, v_thresh), q_tail_keep);
                    HVX_VectorPred q_keep1 = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VhfVhf(v_mask1, v_thresh), q_tail_keep);
                    HVX_Vector     vms0    = hvx_vec_mul_f16_f16(v_mask0, v_log2e);
                    HVX_Vector     vms1    = hvx_vec_mul_f16_f16(v_mask1, v_log2e);
                    my_row_buf0[ci]        = Q6_V_vmux_QVV(q_keep0, hvx_vec_add_f16_f16(my_row_buf0[ci], vms0), v_neg_inf);
                    my_row_buf1[ci]        = Q6_V_vmux_QVV(q_keep1, hvx_vec_add_f16_f16(my_row_buf1[ci], vms1), v_neg_inf);
                    v_s_rowmax0            = Q6_Vhf_vmax_VhfVhf(v_s_rowmax0, my_row_buf0[ci]);
                    v_s_rowmax1            = Q6_Vhf_vmax_VhfVhf(v_s_rowmax1, my_row_buf1[ci]);
                }
            } else {
                for (size_t c = 0; c < kv_rows; c += 64) {
                    size_t       ci = c / 64;
                    const size_t ne = hex_smin(kv_rows - c, 64);
                    if (ne < 64) {
                        HVX_VectorPred q_tail_keep = Q6_Q_vsetq2_R(ne * sizeof(__fp16));
                        my_row_buf0[ci]            = Q6_V_vmux_QVV(q_tail_keep, my_row_buf0[ci], v_neg_inf);
                        my_row_buf1[ci]            = Q6_V_vmux_QVV(q_tail_keep, my_row_buf1[ci], v_neg_inf);
                    }
                    v_s_rowmax0 = Q6_Vhf_vmax_VhfVhf(v_s_rowmax0, my_row_buf0[ci]);
                    v_s_rowmax1 = Q6_Vhf_vmax_VhfVhf(v_s_rowmax1, my_row_buf1[ci]);
                }
            }

            v_s_rowmax0 = hvx_vec_reduce_max_f16(v_s_rowmax0);
            v_s_rowmax1 = hvx_vec_reduce_max_f16(v_s_rowmax1);

            HVX_Vector v_m_prev0;
            HVX_Vector v_m_prev1;
            if (r_vec_off < 32) {
                HVX_Vector v0 = hvx_vec_repl_f32(Q6_V_vror_VR(m_prev_v0, r_vec_off * 4));
                v_m_prev0     = hvx_vec_f32_to_f16(v0, v0);
                if (r + 1 < n_rows_g) {
                    HVX_Vector v1 = hvx_vec_repl_f32(Q6_V_vror_VR(m_prev_v0, (r_vec_off + 1) * 4));
                    v_m_prev1     = hvx_vec_f32_to_f16(v1, v1);
                } else {
                    v_m_prev1 = v_zero;
                }
            } else {
                HVX_Vector v0 = hvx_vec_repl_f32(Q6_V_vror_VR(m_prev_v1, (r_vec_off - 32) * 4));
                v_m_prev0     = hvx_vec_f32_to_f16(v0, v0);
                if (r + 1 < n_rows_g) {
                    HVX_Vector v1 = hvx_vec_repl_f32(Q6_V_vror_VR(m_prev_v1, (r_vec_off + 1 - 32) * 4));
                    v_m_prev1     = hvx_vec_f32_to_f16(v1, v1);
                } else {
                    v_m_prev1 = v_zero;
                }
            }

            HVX_Vector v_dup_m0 = Q6_Vhf_vmax_VhfVhf(v_m_prev0, v_s_rowmax0);
            HVX_Vector v_dup_m1 = Q6_Vhf_vmax_VhfVhf(v_m_prev1, v_s_rowmax1);
            {
                HVX_VectorPred p_start = Q6_Q_vsetq_R(r_vec_off * 2);
                HVX_VectorPred p_mid   = Q6_Q_vsetq_R((r_vec_off + 1) * 2);
                HVX_VectorPred p_end   = Q6_Q_vsetq2_R((r_vec_off + 2) * 2);
                rowmax_acc_v           = Q6_V_vmux_QVV(Q6_Q_and_QQn(p_mid, p_start), v_dup_m0, rowmax_acc_v);
                rowmax_acc_v           = Q6_V_vmux_QVV(Q6_Q_and_QQn(p_end, p_mid),   v_dup_m1, rowmax_acc_v);
            }

            HVX_Vector v_p_rowsum0 = v_zero;
            HVX_Vector v_p_rowsum1 = v_zero;
            #pragma clang loop unroll(disable)
            for (size_t c = 0; c < kv_rows; c += 64) {
                size_t         ci = c / 64;
                // Compare the schedule with the same exp2 approximation. Its independent
                // accuracy check against exp2f is in test-hvx-exp2-f16-sim.c.
                HVX_Vector     p0 = hvx_vec_exp2_f16_le0(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(my_row_buf0[ci], v_dup_m0)));
                HVX_Vector     p1 = hvx_vec_exp2_f16_le0(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(my_row_buf1[ci], v_dup_m1)));
                HVX_Vector *   o0 = ((HVX_Vector *) (p_st_base + ci * HMX_FP16_TILE_N_ELMS * 2)) + r1 / 2;
                HVX_VectorPair d0 = Q6_W_vshuff_VVR(p1, p0, -2);
                o0[0]             = Q6_V_lo_W(d0);
                o0[16]            = Q6_V_hi_W(d0);
                HVX_VectorPair q0 = hvx_vec_f16_to_f32_shuff(p0);
                HVX_VectorPair q1 = hvx_vec_f16_to_f32_shuff(p1);
                v_p_rowsum0       = Q6_Vqf32_vadd_Vqf32Vqf32(v_p_rowsum0, Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(q0), Q6_V_hi_W(q0)));
                v_p_rowsum1       = Q6_Vqf32_vadd_Vqf32Vqf32(v_p_rowsum1, Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(q1), Q6_V_hi_W(q1)));
            }
            HVX_Vector r0_sf = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(v_p_rowsum0));
            HVX_Vector r1_sf = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(v_p_rowsum1));
            {
                HVX_Vector     rv0     = hvx_vec_f32_to_f16(r0_sf, r0_sf);
                HVX_Vector     rv1     = hvx_vec_f32_to_f16(r1_sf, r1_sf);
                HVX_VectorPred p_start = Q6_Q_vsetq_R(r_vec_off * 2);
                HVX_VectorPred p_mid   = Q6_Q_vsetq_R((r_vec_off + 1) * 2);
                HVX_VectorPred p_end   = Q6_Q_vsetq2_R((r_vec_off + 2) * 2);
                rowsum_acc_v           = Q6_V_vmux_QVV(Q6_Q_and_QQn(p_mid, p_start), rv0, rowsum_acc_v);
                rowsum_acc_v           = Q6_V_vmux_QVV(Q6_Q_and_QQn(p_end, p_mid),   rv1, rowsum_acc_v);
            }
        }
        fa_sfm_update_ml_and_d(factx, args, r_vec_idx, rowmax_acc_v, rowsum_acc_v);
    }
    if (vec_start < vec_end && args->n_row_tiles > 0) {
        hvx_gather_sync(factx->vtcm_d_tiles[args->buf_idx]);
    }
}

static uint16_t ddr_s[2 * 26 * 1024]   __attribute__((aligned(128)));
static uint16_t ddr_mask[64 * 896]     __attribute__((aligned(128)));
static uint16_t ddr_pref[2 * 26 * 1024] __attribute__((aligned(128)));
static uint16_t ddr_popt[2 * 26 * 1024] __attribute__((aligned(128)));
static uint16_t ddr_dref[2 * 1024]     __attribute__((aligned(128)));
static uint16_t ddr_dopt[2 * 1024]     __attribute__((aligned(128)));

static void hvx_copy_128(void * dst, const void * src, size_t bytes) {
    HVX_Vector *       d = (HVX_Vector *) dst;
    const HVX_Vector * s = (const HVX_Vector *) src;
    for (size_t i = 0; i < bytes / 128u; ++i) {
        d[i] = s[i];
    }
}

typedef struct {
    __fp16 *     s_tiles;
    __fp16 *     p_ref;
    __fp16 *     p_opt;
    __fp16 *     d_ref;
    __fp16 *     d_opt;
    __fp16 *     mask_vtcm;
    HVX_Vector * m_vec;
    HVX_Vector * l_vec;
    HVX_Vector * rbufs;
} vtcm_arena_t;

static int run_case(
        const char * name, const vtcm_arena_t * a,
        uint32_t G, uint32_t n_rows_g, uint32_t kv_rows, uint32_t Bc,
        bool has_mask, bool mask_broadcast, bool init_ml, bool measure_cycles) {
    struct hmx_fa_context factx;
    memset(&factx, 0, sizeof(factx));
    factx.n_hvx          = 1;
    factx.G              = G;
    factx.div_G          = init_fastdiv_values(G);
    factx.Br             = 64;
    factx.Bc             = Bc;
    factx.g_br           = hex_align_up(n_rows_g, 32);
    factx.mask_broadcast = mask_broadcast;
    factx.vtcm_s_tiles[0] = a->s_tiles;
    factx.vtcm_m_vec      = a->m_vec;
    factx.vtcm_l_vec      = a->l_vec;
    factx.vtcm_row_bufs   = a->rbufs;
    factx.row_buf_stride  = 32;

    struct htp_tensor mask_t;
    memset(&mask_t, 0, sizeof(mask_t));
    mask_t.ne[0] = 16384;
    mask_t.ne[1] = 1024;
    mask_t.ne[2] = 1;
    mask_t.ne[3] = 1;

    const size_t n_col_tiles = hmx_ceil_div(kv_rows, 32);
    const size_t n_row_tiles = hmx_ceil_div(n_rows_g, 32);
    const size_t p_elems     = n_row_tiles * (Bc / 32) * 1024;
    const size_t d_elems     = n_row_tiles * 1024;

    fa_softmax_args_t sargs;
    memset(&sargs, 0, sizeof(sargs));
    sargs.factx                = &factx;
    sargs.buf_idx              = 0;
    sargs.kv_rows              = kv_rows;
    sargs.n_rows_g             = n_rows_g;
    sargs.n_col_tiles          = n_col_tiles;
    sargs.n_tiles_per_bc       = Bc / 32;
    sargs.n_row_tiles          = n_row_tiles;
    sargs.n_row_tiles_g_br     = n_row_tiles;
    sargs.Bc                   = Bc;
    sargs.G                    = G;
    sargs.mask                 = has_mask ? &mask_t : NULL;
    sargs.mask_vtcm            = has_mask ? a->mask_vtcm : NULL;
    sargs.mask_vtcm_row_stride = 896;
    sargs.thread_div           = init_fastdiv_values(1);

    struct htp_thread_trace tr = { 0 };
    htp_thread_t            th = { NULL, &tr };

    static float saved_m_in[64];
    static float saved_l_in[64];
    if (init_ml) {
        hvx_splat_f32_a((char *) a->m_vec, HTP_FA_M_INITIAL_VAL, 64);
        hvx_splat_u8_a((char *) a->l_vec, 0, 64 * 4);
    }
    memcpy(saved_m_in, a->m_vec, 64 * 4);
    memcpy(saved_l_in, a->l_vec, 64 * 4);

    // Zero P and D regions before ref and opt
    hvx_splat_u8_a((char *) a->p_ref, 0x55, p_elems * 2);
    hvx_splat_u8_a((char *) a->p_opt, 0x55, p_elems * 2);
    hvx_splat_u8_a((char *) a->d_ref, 0x00, d_elems * 2);
    hvx_splat_u8_a((char *) a->d_opt, 0x00, d_elems * 2);

    // Reference
    factx.vtcm_p_tiles[0] = a->p_ref;
    factx.vtcm_d_tiles[0] = a->d_ref;
    uint64_t t0           = hexagon_sim_read_pcycles();
    fa_softmax_ref(&th, 1, 0, &sargs, has_mask, mask_broadcast, G == 1);
    uint64_t t1 = hexagon_sim_read_pcycles();

    float m_ref[64], l_ref[64];
    memcpy(m_ref, a->m_vec, 64 * 4);
    memcpy(l_ref, a->l_vec, 64 * 4);

    // Optimized (call actual production dispatch entrypoints!)
    memcpy(a->m_vec, saved_m_in, 64 * 4);
    memcpy(a->l_vec, saved_l_in, 64 * 4);
    factx.vtcm_p_tiles[0] = a->p_opt;
    factx.vtcm_d_tiles[0] = a->d_opt;
    uint64_t t2           = hexagon_sim_read_pcycles();
    if (!has_mask) {
        fa_softmax_thread_nomask(&th, 1, 0, &sargs);
    } else if (mask_broadcast && G == 1) {
        fa_softmax_thread_mask_broadcast_g1(&th, 1, 0, &sargs);
    } else if (mask_broadcast) {
        fa_softmax_thread_mask_broadcast_gn(&th, 1, 0, &sargs);
    } else {
        fa_softmax_thread(&th, 1, 0, &sargs);
    }
    uint64_t t3 = hexagon_sim_read_pcycles();

    float m_opt[64], l_opt[64];
    memcpy(m_opt, a->m_vec, 64 * 4);
    memcpy(l_opt, a->l_vec, 64 * 4);

    hvx_copy_128(ddr_pref, a->p_ref, p_elems * 2);
    hvx_copy_128(ddr_popt, a->p_opt, p_elems * 2);
    hvx_copy_128(ddr_dref, a->d_ref, d_elems * 2);
    hvx_copy_128(ddr_dopt, a->d_opt, d_elems * 2);

    // Compare P only on valid active col-chunks [0, ceil(kv_rows/64)*2 tiles) & valid rows [0, n_rows_g)
    // (For full-aligned rows, check every single element in the written tiles!)
    int p_diffs = 0;
    const size_t n_dtiles = (kv_rows + 63u) >> 6;
    for (size_t rt = 0; rt < n_row_tiles; ++rt) {
        for (size_t dt = 0; dt < n_dtiles; ++dt) {
            const size_t base = (rt * (Bc / 32) + dt * 2) * 1024;
            for (size_t r1 = 0; r1 < 32; r1 += 2) {
                const size_t r = rt * 32 + r1;
                if (r >= hex_align_up(n_rows_g, 2)) {
                    break;
                }
                for (size_t k = 0; k < 64; ++k) {
                    const size_t i0 = base + (r1 / 2) * 64 + k;
                    const size_t i1 = base + (16 + r1 / 2) * 64 + k;
                    if (ddr_pref[i0] != ddr_popt[i0]) {
                        p_diffs++;
                    }
                    if (ddr_pref[i1] != ddr_popt[i1]) {
                        p_diffs++;
                    }
                }
            }
        }
    }

    int   m_diffs = 0;
    int   d_diffs = 0;
    int   l_bad   = 0;
    float max_l   = 0.0f;
    for (uint32_t j = 0; j < n_rows_g; ++j) {
        uint32_t ma, mb;
        memcpy(&ma, &m_ref[j], 4);
        memcpy(&mb, &m_opt[j], 4);
        if (ma != mb) {
            m_diffs++;
        }
        if (isnan(l_opt[j]) || isinf(l_opt[j]) || isnan(l_ref[j]) || isinf(l_ref[j])) {
            l_bad++;
            continue;
        }
        float ld = fabsf(l_ref[j] - l_opt[j]);
        if (ld > max_l) {
            max_l = ld;
        }
    }
    for (size_t idx = 0; idx < d_elems; ++idx) {
        if (ddr_dref[idx] != ddr_dopt[idx]) {
            d_diffs++;
        }
    }

    if (measure_cycles) {
        printf("  %-20s | ref=%6llu opt=%6llu (%.2fx) | p=%d m=%d d=%d l_bad=%d max_l=%.2e\n",
               name, (unsigned long long) (t1 - t0), (unsigned long long) (t3 - t2),
               (double) (t1 - t0) / (double) (t3 - t2), p_diffs, m_diffs, d_diffs, l_bad, max_l);
    } else {
        printf("  %-20s | parity | p=%d m=%d d=%d l_bad=%d max_l=%.2e\n",
               name, p_diffs, m_diffs, d_diffs, l_bad, max_l);
    }

    return (p_diffs == 0 && m_diffs == 0 && d_diffs == 0 && l_bad == 0 && max_l == 0.0f) ? 0 : 1;
}

int main(void) {
    const uint64_t vtcm_pa = ((uint64_t) __rdcfg(__vtcm_base)) << 16;
    const uint32_t vtcm_va = (uint32_t) vtcm_pa;
    add_translation_extended(1, (void *) (uintptr_t) vtcm_va, vtcm_pa, PAGE_1M, 7, 6, 0, 0, 3);
    uint8_t * V = (uint8_t *) (uintptr_t) vtcm_va;

    vtcm_arena_t a;
    a.s_tiles   = (__fp16 *) (V + 0x000000);  // 104 KiB
    a.p_ref     = (__fp16 *) (V + 0x020000);  // 104 KiB
    a.p_opt     = (__fp16 *) (V + 0x040000);  // 104 KiB
    a.d_ref     = (__fp16 *) (V + 0x060000);  //  4 KiB
    a.d_opt     = (__fp16 *) (V + 0x062000);  //  4 KiB
    a.mask_vtcm = (__fp16 *) (V + 0x068000);  // 112 KiB (64 * 896 * 2)
    a.m_vec     = (HVX_Vector *) (V + 0x088000);
    a.l_vec     = (HVX_Vector *) (V + 0x089000);
    a.rbufs     = (HVX_Vector *) (V + 0x08A000);

    // Include -0.0h (0x8000) and diverse finite scores in S tiles.
    static const uint16_t s_lut[16] = {
        0xbe00, 0xbc00, 0xba00, 0xb800, 0xb400, 0xb000, 0x8000, 0x0000,
        0x2800, 0x3000, 0x3400, 0x3800, 0x3a00, 0x3c00, 0x3e00, 0x4000,
    };
    for (size_t i = 0; i < 2 * 26 * 1024; ++i) {
        ddr_s[i] = s_lut[(i * 7 + (i >> 5)) & 15];
    }
    hvx_copy_128(a.s_tiles, ddr_s, sizeof(ddr_s));

    int fails = 0;

    // 1. Dense all-zero mask (G=8, kv_rows=832)
    memset(ddr_mask, 0, sizeof(ddr_mask));
    hvx_copy_128(a.mask_vtcm, ddr_mask, sizeof(ddr_mask));
    fails += run_case("dense_g8_832", &a, 8, 64, 832, 832, true, true, true, true);

    // 2. QSA ~85% sparse mask (G=8, kv_rows=832)
    for (int q = 0; q < 64; ++q) {
        for (int c = 0; c < 896; ++c) {
            int blk = c >> 6;
            ddr_mask[q * 896 + c] = (((q + blk) % 7) == 0 && c < 832) ? 0x0000 : 0xfc00;
        }
    }
    hvx_copy_128(a.mask_vtcm, ddr_mask, sizeof(ddr_mask));
    fails += run_case("qsa85_g8_832", &a, 8, 64, 832, 832, true, true, true, true);

    // 2b. Realistic QSA block-4 12.5% density (most 64-tok chunks are mixed active/ninf)
    {
        uint32_t rng = 0xdeadbeefu;
        for (int q = 0; q < 64; ++q) {
            for (int c = 0; c < 896; c += 4) {
                rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                uint16_t mv = ((rng & 7u) == 0u && c < 832) ? 0x0000 : 0xfc00;
                ddr_mask[q * 896 + c + 0] = mv;
                ddr_mask[q * 896 + c + 1] = mv;
                ddr_mask[q * 896 + c + 2] = mv;
                ddr_mask[q * 896 + c + 3] = mv;
            }
        }
        hvx_copy_128(a.mask_vtcm, ddr_mask, sizeof(ddr_mask));
        fails += run_case("qsa_blk4_12p", &a, 8, 64, 832, 832, true, true, true, true);
    }

    // 3. Causal mixed + finite bias + threshold boundary (-15.5, -16.0, -16.5) + -0.0h mask
    for (int q = 0; q < 64; ++q) {
        for (int c = 0; c < 896; ++c) {
            if (q == 3 && c < 400) {
                static const uint16_t b_lut[8] = {
                    0xb400, 0xb800, 0x8000, 0x0000, 0xcbc0, 0xcc00, 0xcc20, 0xfc00
                };
                ddr_mask[q * 896 + c] = b_lut[c & 7];
            } else {
                ddr_mask[q * 896 + c] = (c <= 400 + q * 4) ? 0x0000 : 0xfc00;
            }
        }
    }
    hvx_copy_128(a.mask_vtcm, ddr_mask, sizeof(ddr_mask));
    fails += run_case("causal_bias_mix", &a, 8, 64, 832, 832, true, true, true, true);

    // 4. All -INF KV block (active_bits == 0 for every Q token!)
    for (size_t i = 0; i < 64 * 896; ++i) {
        ddr_mask[i] = 0xfc00;
    }
    hvx_copy_128(a.mask_vtcm, ddr_mask, sizeof(ddr_mask));
    fails += run_case("all_ninf_g8_832", &a, 8, 64, 832, 832, true, true, true, true);

    // 5. Multi-block online softmax chain: active -> all-INF -> active
    for (int q = 0; q < 64; ++q) {
        for (int c = 0; c < 896; ++c) {
            ddr_mask[q * 896 + c] = (c < 256) ? 0x0000 : 0xfc00;
        }
    }
    hvx_copy_128(a.mask_vtcm, ddr_mask, sizeof(ddr_mask));
    fails += run_case("chain_blk0_act", &a, 8, 64, 832, 832, true, true, true, false);
    for (size_t i = 0; i < 64 * 896; ++i) {
        ddr_mask[i] = 0xfc00;
    }
    hvx_copy_128(a.mask_vtcm, ddr_mask, sizeof(ddr_mask));
    fails += run_case("chain_blk1_ninf", &a, 8, 64, 832, 832, true, true, false, false);
    // Shift S higher in block 2 so m_curr increases and D = exp2(m_prev - m_curr) < 1!
    for (size_t i = 0; i < 2 * 26 * 1024; ++i) {
        ddr_s[i] = (i & 3) == 0 ? 0x4200 : s_lut[(i * 5) & 15]; // +3.0h peak
    }
    hvx_copy_128(a.s_tiles, ddr_s, sizeof(ddr_s));
    for (int q = 0; q < 64; ++q) {
        for (int c = 0; c < 896; ++c) {
            ddr_mask[q * 896 + c] = (c >= 128 && c < 384) ? 0x0000 : 0xfc00;
        }
    }
    hvx_copy_128(a.mask_vtcm, ddr_mask, sizeof(ddr_mask));
    fails += run_case("chain_blk2_act", &a, 8, 64, 832, 832, true, true, false, false);

    // 6. Ragged kv_rows = 300 (non-multiple of 64) & kv_rows = 1
    for (int q = 0; q < 64; ++q) {
        for (int c = 0; c < 896; ++c) {
            ddr_mask[q * 896 + c] = (c < 180 || (c >= 256 && c < 290)) ? 0x0000 : 0xfc00;
        }
    }
    hvx_copy_128(a.mask_vtcm, ddr_mask, sizeof(ddr_mask));
    fails += run_case("ragged_kv300", &a, 8, 64, 300, 320, true, true, true, false);
    fails += run_case("ragged_kv1", &a, 8, 64, 1, 64, true, true, true, false);

    // 7. Odd G=3 & odd n_rows_g=35 (qi0 != qi1 pairs + odd padding row r+1 == n_rows_g!)
    for (int q = 0; q < 64; ++q) {
        for (int c = 0; c < 896; ++c) {
            if (q == 5) {
                ddr_mask[q * 896 + c] = 0xfc00; // all masked odd Q token
            } else {
                ddr_mask[q * 896 + c] = (((q + (c >> 6)) % 3) == 0) ? 0x0000 : 0xfc00;
            }
        }
    }
    hvx_copy_128(a.mask_vtcm, ddr_mask, sizeof(ddr_mask));
    fails += run_case("odd_g3_rows35", &a, 3, 35, 300, 320, true, true, true, false);

    // 8. G=1 broadcast (fa_softmax_thread_mask_broadcast_g1)
    fails += run_case("broadcast_g1", &a, 1, 64, 300, 320, true, true, true, false);

    // 9. Non-broadcast per-head mask (fa_softmax_thread)
    fails += run_case("non_bcast_mask", &a, 4, 63, 300, 320, true, false, true, false);

    // 10. Unmasked ragged (fa_softmax_thread_nomask)
    fails += run_case("nomask_ragged", &a, 8, 63, 300, 320, false, false, true, false);

    // 11. Multi-thread (n_hvx=4) + multi-r_vec_idx (n_rows_g=256, r_vec_idx=0..3, G=8, Bc=192)
    // Exercises r_vec_idx > 0, qi_lo > 0, per-thread vtcm_row_bufs offset, and all-ninf rows.
    {
        struct hmx_fa_context f4;
        memset(&f4, 0, sizeof(f4));
        f4.n_hvx           = 4;
        f4.G               = 8;
        f4.div_G           = init_fastdiv_values(8);
        f4.Br              = 32;
        f4.Bc              = 192;
        f4.g_br            = 256;
        f4.mask_broadcast  = true;
        f4.vtcm_s_tiles[0] = a.s_tiles;
        f4.vtcm_m_vec      = a.m_vec;
        f4.vtcm_l_vec      = a.l_vec;
        f4.vtcm_row_bufs   = a.rbufs;
        f4.row_buf_stride  = 16;

        // 32 Q rows * 256 stride fits inside mask_vtcm (112 KiB)
        for (int q = 0; q < 32; ++q) {
            for (int c = 0; c < 256; ++c) {
                if (q == 9 || q == 23) {
                    ddr_mask[q * 256 + c] = 0xfc00; // all masked Q tokens in r_vec_idx=1 & 2
                } else if (q == 12) {
                    ddr_mask[q * 256 + c] = (c < 192) ? 0x0000 : 0xfc00; // dense zero mask
                } else {
                    ddr_mask[q * 256 + c] = (((q + (c >> 6)) % 3) == 0 && c < 192) ? 0x0000 : 0xfc00;
                }
            }
        }
        hvx_copy_128(a.mask_vtcm, ddr_mask, 32u * 256u * 2u);

        struct htp_tensor mt4;
        memset(&mt4, 0, sizeof(mt4));
        mt4.ne[0] = 16384; mt4.ne[1] = 1024; mt4.ne[2] = 1; mt4.ne[3] = 1;

        fa_softmax_args_t sa4;
        memset(&sa4, 0, sizeof(sa4));
        sa4.factx                = &f4;
        sa4.buf_idx              = 0;
        sa4.kv_rows              = 192;
        sa4.n_rows_g             = 256;
        sa4.n_col_tiles          = 6;
        sa4.n_tiles_per_bc       = 6;
        sa4.n_row_tiles          = 8;
        sa4.n_row_tiles_g_br     = 8;
        sa4.Bc                   = 192;
        sa4.G                    = 8;
        sa4.mask                 = &mt4;
        sa4.mask_vtcm            = a.mask_vtcm;
        sa4.mask_vtcm_row_stride = 256;
        sa4.thread_div           = init_fastdiv_values(4);

        struct htp_thread_trace tr4 = { 0 };
        htp_thread_t            th4 = { NULL, &tr4 };
        const size_t p4_elems = 8u * 6u * 1024u; // 48 tiles = 96 KiB < 104 KiB
        const size_t d4_elems = 8u * 1024u;      //  8 tiles = 16 KiB
        // Place d_ref/d_opt safely in high VTCM scratch (>0x0A0000)
        __fp16 * d4_ref = (__fp16 *) (V + 0x0A0000);
        __fp16 * d4_opt = (__fp16 *) (V + 0x0A8000);

        static float m4_ref[256], l4_ref[256], m4_opt[256], l4_opt[256];
        static uint16_t ddr_d4ref[8 * 1024] __attribute__((aligned(128)));
        static uint16_t ddr_d4opt[8 * 1024] __attribute__((aligned(128)));

        hvx_splat_u8_a((char *) a.p_ref, 0x55, p4_elems * 2);
        hvx_splat_u8_a((char *) a.p_opt, 0x55, p4_elems * 2);
        hvx_splat_u8_a((char *) d4_ref,  0x00, d4_elems * 2);
        hvx_splat_u8_a((char *) d4_opt,  0x00, d4_elems * 2);

        hvx_splat_f32_a((char *) a.m_vec, HTP_FA_M_INITIAL_VAL, 256);
        hvx_splat_u8_a((char *) a.l_vec, 0, 256 * 4);
        f4.vtcm_p_tiles[0] = a.p_ref;
        f4.vtcm_d_tiles[0] = d4_ref;
        for (unsigned int tid = 0; tid < 4; ++tid) {
            fa_softmax_ref(&th4, 4, tid, &sa4, true, true, false);
        }
        memcpy(m4_ref, a.m_vec, sizeof(m4_ref));
        memcpy(l4_ref, a.l_vec, sizeof(l4_ref));

        hvx_splat_f32_a((char *) a.m_vec, HTP_FA_M_INITIAL_VAL, 256);
        hvx_splat_u8_a((char *) a.l_vec, 0, 256 * 4);
        f4.vtcm_p_tiles[0] = a.p_opt;
        f4.vtcm_d_tiles[0] = d4_opt;
        for (unsigned int tid = 0; tid < 4; ++tid) {
            fa_softmax_thread_mask_broadcast_gn(&th4, 4, tid, &sa4);
        }
        memcpy(m4_opt, a.m_vec, sizeof(m4_opt));
        memcpy(l4_opt, a.l_vec, sizeof(l4_opt));

        hvx_copy_128(ddr_pref,  a.p_ref, p4_elems * 2);
        hvx_copy_128(ddr_popt,  a.p_opt, p4_elems * 2);
        hvx_copy_128(ddr_d4ref, d4_ref,  d4_elems * 2);
        hvx_copy_128(ddr_d4opt, d4_opt,  d4_elems * 2);

        int p4_diffs = 0, m4_diffs = 0, d4_diffs = 0, l4_bad = 0;
        float max_l4 = 0.0f;
        for (size_t idx = 0; idx < p4_elems; ++idx) {
            if (ddr_pref[idx] != ddr_popt[idx]) p4_diffs++;
        }
        for (int j = 0; j < 256; ++j) {
            uint32_t ma, mb;
            memcpy(&ma, &m4_ref[j], 4); memcpy(&mb, &m4_opt[j], 4);
            if (ma != mb) m4_diffs++;
            if (isnan(l4_opt[j]) || isinf(l4_opt[j]) || isnan(l4_ref[j]) || isinf(l4_ref[j])) {
                l4_bad++;
                continue;
            }
            float ld = fabsf(l4_ref[j] - l4_opt[j]);
            if (ld > max_l4) max_l4 = ld;
        }
        for (size_t idx = 0; idx < d4_elems; ++idx) {
            if (ddr_d4ref[idx] != ddr_d4opt[idx]) d4_diffs++;
        }
        printf("  %-20s | parity | p=%d m=%d d=%d l_bad=%d max_l=%.2e\n",
               "mt4_r256_g8_192", p4_diffs, m4_diffs, d4_diffs, l4_bad, max_l4);
        if (p4_diffs != 0 || m4_diffs != 0 || d4_diffs != 0 || l4_bad != 0 || max_l4 != 0.0f) {
            fails++;
        }
    }

    // 12. Diverse non-power-of-2 FP16 mantissas (regression test for non-associative
    //     hvx_vec_reduce_sum_f32 lane selection: r_vec_off % 32 vs r_vec_off / 2)
    {
        uint32_t rng = 0x13579bdfu;
        for (size_t i = 0; i < 2 * 26 * 1024; ++i) {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            // Construct finite FP16 scores in [-4.0, +4.0) with full 10-bit mantissa entropy
            uint16_t sign = (uint16_t) ((rng & 1u) << 15);
            uint16_t exp  = (uint16_t) ((10u + ((rng >> 1) % 7u)) << 10);  // 2^-5 .. 2^1
            uint16_t mant = (uint16_t) ((rng >> 8) & 0x03ffu);
            ddr_s[i] = (uint16_t) (sign | exp | mant);
        }
        hvx_copy_128(a.s_tiles, ddr_s, sizeof(ddr_s));
        memset(ddr_mask, 0, sizeof(ddr_mask));
        hvx_copy_128(a.mask_vtcm, ddr_mask, sizeof(ddr_mask));
        fails += run_case("nonassoc_f16_rnd", &a, 8, 64, 832, 832, true, true, true, false);
    }

    // 13. Pair-parallel multi-thread masked softmax (0-ULP parity across n_rows_g=128/192/70/67)
    {
        static HVX_Vector pair_rowmax[HTP_MAX_NHVX][FA_SFM_PAIR_MAX_VECS] __attribute__((aligned(128)));
        static HVX_Vector pair_rowsum[HTP_MAX_NHVX][FA_SFM_PAIR_MAX_VECS] __attribute__((aligned(128)));
        static uint16_t   ddr_pmask[192 * 256]         __attribute__((aligned(128)));
        static uint16_t   ddr_pdref[6 * 1024]          __attribute__((aligned(128)));
        static uint16_t   ddr_pdopt[6 * 1024]          __attribute__((aligned(128)));
        static float      pm_ref[192], pl_ref[192], pm_opt[192], pl_opt[192];

        const struct {
            const char * name;
            uint32_t     G;
            uint32_t     n_rows_g;
            uint32_t     kv_rows;
            uint32_t     n_use;
        } pcases[] = {
            { "pair_r128_g8_192", 8, 128, 192, HTP_MAX_NHVX },
            { "pair_r192_g8_192", 8, 192, 192, HTP_MAX_NHVX },
            { "pair_r70_g1_170",  1,  70, 170, HTP_MAX_NHVX },
            { "pair_r67_g1_170",  1,  67, 170, HTP_MAX_NHVX },
        };

        for (size_t ci = 0; ci < sizeof(pcases) / sizeof(pcases[0]); ++ci) {
            const uint32_t G_c         = pcases[ci].G;
            const uint32_t n_rows_g_c  = pcases[ci].n_rows_g;
            const uint32_t kv_rows_c   = pcases[ci].kv_rows;
            const uint32_t n_use_c     = pcases[ci].n_use;
            const uint32_t Bc_c        = 192;
            const uint32_t n_row_tiles = (uint32_t) (hex_align_up(n_rows_g_c, 32) / 32);
            const size_t   n_rvec      = hmx_ceil_div(n_rows_g_c, 64);

            // Mix all-(-inf), block-4 QSA sparse, and all-zero rows across queries
            for (uint32_t q = 0; q < 192; ++q) {
                for (uint32_t c = 0; c < 256; ++c) {
                    if (c >= kv_rows_c) {
                        ddr_pmask[q * 256 + c] = 0xfc00u;
                    } else if ((q % 5u) == 0u) {
                        ddr_pmask[q * 256 + c] = 0xfc00u; // all -inf row
                    } else if ((q % 5u) == 1u) {
                        ddr_pmask[q * 256 + c] = 0x0000u; // all zero row
                    } else {
                        const uint32_t blk4 = c >> 2;
                        ddr_pmask[q * 256 + c] = (((q + blk4) % 7u) == 0u) ? 0x0000u : 0xfc00u;
                    }
                }
            }
            hvx_copy_128(a.mask_vtcm, ddr_pmask, sizeof(ddr_pmask));

            struct hmx_fa_context fp;
            memset(&fp, 0, sizeof(fp));
            fp.G               = G_c;
            fp.div_G           = init_fastdiv_values(G_c);
            fp.n_hvx           = n_use_c;
            fp.mask_broadcast  = true;
            fp.row_buf_stride  = 4;
            fp.vtcm_s_tiles[0] = a.s_tiles;
            fp.vtcm_m_vec      = a.m_vec;
            fp.vtcm_l_vec      = a.l_vec;
            fp.vtcm_row_bufs   = (HVX_Vector *) (V + 0x0B0000); // enough for up to 8 threads * 2 * 4 = 8 KiB
            fp.ddr_sfm_rowmax  = pair_rowmax;
            fp.ddr_sfm_rowsum  = pair_rowsum;

            struct htp_tensor mtp;
            memset(&mtp, 0, sizeof(mtp));

            fa_softmax_args_t sp;
            memset(&sp, 0, sizeof(sp));
            sp.factx                = &fp;
            sp.buf_idx              = 0;
            sp.kv_rows              = kv_rows_c;
            sp.n_rows_g             = n_rows_g_c;
            sp.n_col_tiles          = hmx_ceil_div(kv_rows_c, 32);
            sp.n_tiles_per_bc       = Bc_c / 32;
            sp.n_row_tiles          = n_row_tiles;
            sp.n_row_tiles_g_br     = n_row_tiles;
            sp.Bc                   = Bc_c;
            sp.G                    = G_c;
            sp.mask                 = &mtp;
            sp.mask_vtcm            = a.mask_vtcm;
            sp.mask_vtcm_row_stride = 256;
            const uint32_t n_pairs  = (uint32_t) (hex_align_up(n_rows_g_c, 2) >> 1);
            sp.pairs_per_t          = (n_pairs + n_use_c - 1u) / n_use_c;

            struct htp_thread_trace trp = { 0 };
            htp_thread_t            thp = { NULL, &trp };
            const size_t p_elems = (size_t) n_row_tiles * (Bc_c / 32) * 1024u;
            const size_t d_elems = (size_t) n_row_tiles * 1024u;
            __fp16 * dp_ref = (__fp16 *) (V + 0x0A0000);
            __fp16 * dp_opt = (__fp16 *) (V + 0x0A6000);

            hvx_splat_u8_a((char *) a.p_ref, 0x55, p_elems * 2);
            hvx_splat_u8_a((char *) a.p_opt, 0x55, p_elems * 2);
            hvx_splat_u8_a((char *) dp_ref,  0x00, d_elems * 2);
            hvx_splat_u8_a((char *) dp_opt,  0x00, d_elems * 2);

            // Reference: single-threaded fa_softmax_ref
            hvx_splat_f32_a((char *) a.m_vec, HTP_FA_M_INITIAL_VAL, 192);
            hvx_splat_u8_a((char *) a.l_vec, 0, 192 * 4);
            fp.vtcm_p_tiles[0] = a.p_ref;
            fp.vtcm_d_tiles[0] = dp_ref;
            fa_softmax_ref(&thp, 1, 0, &sp, true, true, G_c == 1);
            memcpy(pm_ref, a.m_vec, n_rows_g_c * sizeof(float));
            memcpy(pl_ref, a.l_vec, n_rows_g_c * sizeof(float));

            // Pair-parallel multi-thread + OR-merge + fa_sfm_update_ml_and_d
            hvx_splat_f32_a((char *) a.m_vec, HTP_FA_M_INITIAL_VAL, 192);
            hvx_splat_u8_a((char *) a.l_vec, 0, 192 * 4);
            fp.vtcm_p_tiles[0] = a.p_opt;
            fp.vtcm_d_tiles[0] = dp_opt;
            for (unsigned int tid = 0; tid < n_use_c; ++tid) {
                if (G_c == 1) {
                    fa_softmax_thread_mask_broadcast_pair_g1(&thp, n_use_c, tid, &sp);
                } else {
                    fa_softmax_thread_mask_broadcast_pair_gn(&thp, n_use_c, tid, &sp);
                }
            }
            const size_t     total_even = hex_align_up(n_rows_g_c, 2);
            const HVX_Vector v_neg_inf  = Q6_Vh_vsplat_R(0xfbff);
            for (size_t v = 0; v < n_rvec; ++v) {
                HVX_Vector merged_max = pair_rowmax[0][v];
                HVX_Vector merged_sum = pair_rowsum[0][v];
                for (uint32_t t = 1u; t < n_use_c; ++t) {
                    merged_max = Q6_V_vor_VV(merged_max, pair_rowmax[t][v]);
                    merged_sum = Q6_V_vor_VV(merged_sum, pair_rowsum[t][v]);
                }
                const size_t v_base  = v * 64u;
                const size_t v_owned = (total_even > v_base) ? hex_smin(total_even - v_base, (size_t) 64u) : 0u;
                if (v_owned < 64u) {
                    const HVX_VectorPred q_owned = Q6_Q_vsetq2_R(v_owned * sizeof(__fp16));
                    merged_max = Q6_V_vmux_QVV(q_owned, merged_max, v_neg_inf);
                }
                fa_sfm_update_ml_and_d(&fp, &sp, v, merged_max, merged_sum);
            }
            hvx_gather_sync(dp_opt);
            memcpy(pm_opt, a.m_vec, n_rows_g_c * sizeof(float));
            memcpy(pl_opt, a.l_vec, n_rows_g_c * sizeof(float));

            hvx_copy_128(ddr_pref,  a.p_ref, p_elems * 2);
            hvx_copy_128(ddr_popt,  a.p_opt, p_elems * 2);
            hvx_copy_128(ddr_pdref, dp_ref,  d_elems * 2);
            hvx_copy_128(ddr_pdopt, dp_opt,  d_elems * 2);

            int p_d = 0, m_d = 0, d_d = 0, l_b = 0;
            float ml = 0.0f;
            const size_t n_dt = (kv_rows_c + 63u) >> 6;
            for (size_t rt = 0; rt < n_row_tiles; ++rt) {
                for (size_t dt = 0; dt < n_dt; ++dt) {
                    const size_t base = (rt * (Bc_c / 32) + dt * 2) * 1024;
                    for (size_t r1 = 0; r1 < 32; r1 += 2) {
                        if (rt * 32 + r1 >= hex_align_up(n_rows_g_c, 2)) break;
                        for (size_t k = 0; k < 64; ++k) {
                            if (ddr_pref[base + (r1 / 2) * 64 + k] != ddr_popt[base + (r1 / 2) * 64 + k]) p_d++;
                            if (ddr_pref[base + (16 + r1 / 2) * 64 + k] != ddr_popt[base + (16 + r1 / 2) * 64 + k]) p_d++;
                        }
                    }
                }
            }
            for (uint32_t j = 0; j < n_rows_g_c; ++j) {
                uint32_t ma, mb;
                memcpy(&ma, &pm_ref[j], 4); memcpy(&mb, &pm_opt[j], 4);
                if (ma != mb) m_d++;
                if (isnan(pl_opt[j]) || isinf(pl_opt[j]) || isnan(pl_ref[j]) || isinf(pl_ref[j])) {
                    l_b++;
                    continue;
                }
                float ld = fabsf(pl_ref[j] - pl_opt[j]);
                if (ld > ml) ml = ld;
            }
            for (size_t idx = 0; idx < d_elems; ++idx) {
                if (ddr_pdref[idx] != ddr_pdopt[idx]) d_d++;
            }
            printf("  %-20s | parity | p=%d m=%d d=%d l_bad=%d max_l=%.2e\n",
                   pcases[ci].name, p_d, m_d, d_d, l_b, ml);
            if (p_d != 0 || m_d != 0 || d_d != 0 || l_b != 0 || ml != 0.0f) {
                fails++;
            }
        }

        // 13b. Unmasked pair-parallel softmax (ViT full & tail Q-blocks across 6 & 8 HVX, incl. odd rows)
        const struct {
            const char * name;
            uint32_t     n_rows;
            uint32_t     kv_rows;
            uint32_t     Bc;
            uint32_t     n_use;
        } nmp_cases[] = {
            { "nomask_pair_176", 176u, 192u, 256u, 8u },
            { "nomask_pair_177", 177u, 192u, 256u, 8u },
            { "nomask_pair_304", 304u, 224u, 256u, 8u },
            { "nomask_pair_528", 528u, 192u, 256u, 6u },
            { "nomask_pair_672", 672u, 128u, 128u, 6u },
        };
        static uint16_t ddr_nm_s[21 * 8 * 1024] __attribute__((aligned(128)));
        static float nm_m_ref[704], nm_l_ref[704], nm_m_opt[704], nm_l_opt[704];
        for (size_t ci = 0; ci < sizeof(nmp_cases) / sizeof(nmp_cases[0]); ++ci) {
            const uint32_t n_rows_c    = nmp_cases[ci].n_rows;
            const uint32_t kv_rows_c   = nmp_cases[ci].kv_rows;
            const uint32_t Bc_c        = nmp_cases[ci].Bc;
            // Pair scratch is sized for four workers on v73 and six on v75.
            const uint32_t n_use_c     = MIN(nmp_cases[ci].n_use, (uint32_t) HTP_MAX_NHVX);
            const size_t   n_row_tiles = hmx_ceil_div(n_rows_c, 32);
            const size_t   n_rvec      = (hex_align_up(n_rows_c, 2) + 63u) >> 6;
            const size_t   p_elems     = (size_t) n_row_tiles * (Bc_c / 32) * 1024u;
            const size_t   d_elems     = (size_t) n_row_tiles * 1024u;

            // Reuse VTCM regions with non-overlapping offsets (fits inside 1 MiB mapped VTCM)
            // Max p_elems = 17*8*1024 = 139264 fp16 = 272 KiB (at 528x256); 21*4*1024 = 168 KiB (at 672x128)
            __fp16 *     nm_s     = (__fp16 *)     (V + 0x000000); // 288 KiB
            __fp16 *     nm_p_ref = (__fp16 *)     (V + 0x048000); // 288 KiB
            __fp16 *     nm_p_opt = (__fp16 *)     (V + 0x090000); // 288 KiB
            __fp16 *     nm_d_ref = (__fp16 *)     (V + 0x0D8000); // 48 KiB
            __fp16 *     nm_d_opt = (__fp16 *)     (V + 0x0E4000); // 48 KiB
            HVX_Vector * nm_m     = (HVX_Vector *) (V + 0x0F0000); // 4 KiB
            HVX_Vector * nm_l     = (HVX_Vector *) (V + 0x0F2000); // 4 KiB
            HVX_Vector * nm_rb    = (HVX_Vector *) (V + 0x0F4000); // 8 KiB

            for (size_t i = 0; i < p_elems; ++i) {
                ddr_nm_s[i] = s_lut[(i * 7 + (i >> 5) + ci * 3) & 15];
            }
            hvx_copy_128(nm_s, ddr_nm_s, p_elems * sizeof(__fp16));

            struct hmx_fa_context fp;
            memset(&fp, 0, sizeof(fp));
            fp.G               = 1u;
            fp.div_G           = init_fastdiv_values(1u);
            fp.n_hvx           = n_use_c;
            fp.mask_broadcast  = false;
            fp.row_buf_stride  = 4;
            fp.vtcm_s_tiles[0] = nm_s;
            fp.vtcm_m_vec      = nm_m;
            fp.vtcm_l_vec      = nm_l;
            fp.vtcm_row_bufs   = nm_rb;
            fp.ddr_sfm_rowmax  = pair_rowmax;
            fp.ddr_sfm_rowsum  = pair_rowsum;

            fa_softmax_args_t sp;
            memset(&sp, 0, sizeof(sp));
            sp.factx            = &fp;
            sp.buf_idx          = 0;
            sp.kv_rows          = kv_rows_c;
            sp.n_rows_g         = n_rows_c;
            sp.n_col_tiles      = hmx_ceil_div(kv_rows_c, 32);
            sp.n_tiles_per_bc   = Bc_c / 32;
            sp.n_row_tiles      = n_row_tiles;
            sp.n_row_tiles_g_br = n_row_tiles;
            sp.Bc               = Bc_c;
            sp.G                = 1u;
            sp.mask             = NULL;
            const uint32_t n_pairs = (uint32_t) (hex_align_up(n_rows_c, 2) >> 1);
            sp.pairs_per_t      = (n_pairs + n_use_c - 1u) / n_use_c;

            struct htp_thread_trace trp = { 0 };
            htp_thread_t            thp = { NULL, &trp };

            hvx_splat_u8_a((char *) nm_p_ref, 0x55, p_elems * 2);
            hvx_splat_u8_a((char *) nm_p_opt, 0x55, p_elems * 2);
            hvx_splat_u8_a((char *) nm_d_ref, 0x00, d_elems * 2);
            hvx_splat_u8_a((char *) nm_d_opt, 0x00, d_elems * 2);

            // Reference: single-threaded fa_softmax_ref (has_mask=false)
            hvx_splat_f32_a((char *) nm_m, HTP_FA_M_INITIAL_VAL, 704);
            hvx_splat_u8_a((char *) nm_l, 0, 704 * 4);
            fp.vtcm_p_tiles[0] = nm_p_ref;
            fp.vtcm_d_tiles[0] = nm_d_ref;
            fa_softmax_ref(&thp, 1, 0, &sp, false, false, true);
            memcpy(nm_m_ref, nm_m, n_rows_c * sizeof(float));
            memcpy(nm_l_ref, nm_l, n_rows_c * sizeof(float));

            // Pair-parallel unmasked + OR-merge + fa_sfm_update_ml_and_d
            hvx_splat_f32_a((char *) nm_m, HTP_FA_M_INITIAL_VAL, 704);
            hvx_splat_u8_a((char *) nm_l, 0, 704 * 4);
            fp.vtcm_p_tiles[0] = nm_p_opt;
            fp.vtcm_d_tiles[0] = nm_d_opt;
            for (unsigned int tid = 0; tid < n_use_c; ++tid) {
                fa_softmax_thread_nomask_pair(&thp, n_use_c, tid, &sp);
            }
            const size_t     total_even = hex_align_up(n_rows_c, 2);
            const HVX_Vector v_neg_inf  = Q6_Vh_vsplat_R(0xfbff);
            for (size_t v = 0; v < n_rvec; ++v) {
                HVX_Vector merged_max = pair_rowmax[0][v];
                HVX_Vector merged_sum = pair_rowsum[0][v];
                for (uint32_t t = 1u; t < n_use_c; ++t) {
                    merged_max = Q6_V_vor_VV(merged_max, pair_rowmax[t][v]);
                    merged_sum = Q6_V_vor_VV(merged_sum, pair_rowsum[t][v]);
                }
                const size_t v_base  = v * 64u;
                const size_t v_owned = (total_even > v_base) ? hex_smin(total_even - v_base, (size_t) 64u) : 0u;
                if (v_owned < 64u) {
                    const HVX_VectorPred q_owned = Q6_Q_vsetq2_R(v_owned * sizeof(__fp16));
                    merged_max = Q6_V_vmux_QVV(q_owned, merged_max, v_neg_inf);
                }
                fa_sfm_update_ml_and_d(&fp, &sp, v, merged_max, merged_sum);
            }
            hvx_gather_sync(nm_d_opt);
            memcpy(nm_m_opt, nm_m, n_rows_c * sizeof(float));
            memcpy(nm_l_opt, nm_l, n_rows_c * sizeof(float));

            int p_d = 0, m_d = 0, d_d = 0, l_b = 0;
            float ml = 0.0f;
            const size_t n_dt = (kv_rows_c + 63u) >> 6;
            const uint16_t * pref16 = (const uint16_t *) nm_p_ref;
            const uint16_t * popt16 = (const uint16_t *) nm_p_opt;
            const uint16_t * dref16 = (const uint16_t *) nm_d_ref;
            const uint16_t * dopt16 = (const uint16_t *) nm_d_opt;
            for (size_t rt = 0; rt < n_row_tiles; ++rt) {
                for (size_t dt = 0; dt < n_dt; ++dt) {
                    const size_t base = (rt * (Bc_c / 32) + dt * 2) * 1024;
                    for (size_t r1 = 0; r1 < 32; r1 += 2) {
                        if (rt * 32 + r1 >= hex_align_up(n_rows_c, 2)) break;
                        for (size_t k = 0; k < 64; ++k) {
                            if (pref16[base + (r1 / 2) * 64 + k] != popt16[base + (r1 / 2) * 64 + k]) p_d++;
                            if (pref16[base + (16 + r1 / 2) * 64 + k] != popt16[base + (16 + r1 / 2) * 64 + k]) p_d++;
                        }
                    }
                }
            }
            for (uint32_t j = 0; j < n_rows_c; ++j) {
                uint32_t ma, mb;
                memcpy(&ma, &nm_m_ref[j], 4); memcpy(&mb, &nm_m_opt[j], 4);
                if (ma != mb) m_d++;
                if (isnan(nm_l_opt[j]) || isinf(nm_l_opt[j]) || isnan(nm_l_ref[j]) || isinf(nm_l_ref[j])) {
                    l_b++;
                    continue;
                }
                float ld = fabsf(nm_l_ref[j] - nm_l_opt[j]);
                if (ld > ml) ml = ld;
            }
            for (size_t idx = 0; idx < d_elems; ++idx) {
                if (dref16[idx] != dopt16[idx]) d_d++;
            }
            printf("  %-20s | parity | p=%d m=%d d=%d l_bad=%d max_l=%.2e\n",
                   nmp_cases[ci].name, p_d, m_d, d_d, l_b, ml);
            if (p_d != 0 || m_d != 0 || d_d != 0 || l_b != 0 || ml != 0.0f) {
                fails++;
            }
        }
    }

    // 14. Block-4 sparse scan + run coalescing + VTCM mask compaction (fa_scan_compact_sparse_runs)
    {
        static uint16_t    ddr_qsa_mask[16 * 1024] __attribute__((aligned(128)));
        static fa_kv_run_t runs[FA_SPARSE_MAX_RUNS];
        static uint16_t    c_rb[FA_SPARSE_MAX_CHUNKS + 1];
        static uint16_t    c_rows[FA_SPARSE_MAX_CHUNKS];
        dma_queue          dq;
        memset(&dq, 0, sizeof(dq));

        // 14a. Realistic block-4 QSA sparse mask across multiple stripes + ragged nek1=1022
        const uint32_t n_q = 16, nek1 = 1022, Bc_s = 192;
        for (uint32_t r = 0; r < n_q; ++r) {
            for (uint32_t c = 0; c < nek1; ++c) {
                const uint32_t blk4 = c >> 2;
                // Keep ~25% of block-4s globally, with varying per-query subsets + non-zero mask bias (-0.5h = 0xb800)
                const bool global_act = ((blk4 % 9u) == 0u) || ((blk4 % 11u) == 1u) || (blk4 == 255u);
                const bool row_act    = global_act && (((r + blk4) & 3u) != 0u);
                ddr_qsa_mask[r * 1024 + c] = row_act ? (((r + c) & 1u) ? 0x0000u : 0xb800u) : 0xfc00u;
            }
        }
        struct htp_tensor mt_s;
        memset(&mt_s, 0, sizeof(mt_s));
        mt_s.data  = (dma_addr_t) (uintptr_t) ddr_qsa_mask;
        mt_s.nb[1] = 1024 * sizeof(__fp16);

        void *   stripe_scratch = (void *) (V + 0x000000);
        __fp16 * vtcm_m_dst     = (__fp16 *) (V + 0x020000);
        size_t   chk_elems      = 0;
        __fp16 * out_m_base     = NULL;
        // Force multi-stripe by giving 8 KiB scratch (16 rows * 256 cols = 8 KiB per stripe -> 4 stripes!)
        const uint32_t n_chk = fa_scan_compact_sparse_runs(
            NULL, 1u, &dq, &mt_s, 0, n_q, 0, nek1, Bc_s, 12u, 640u, FA_SPARSE_GAP_BRIDGE_BLK4,
            stripe_scratch, 8192u, vtcm_m_dst, 65536u, NULL, 0u, 256u,
            runs, c_rb, c_rows, &chk_elems, &out_m_base,
            0u, NULL, NULL, NULL, NULL);

        int scan_errs = 0;
        if (n_chk == 0u || chk_elems != (size_t) n_q * 256u || out_m_base != vtcm_m_dst) {
            scan_errs++;
        } else {
            // Reconstruct coverage bitmap and verify:
            // (1) Every active column in ddr_qsa_mask is covered EXACTLY once by compacted runs.
            // (2) Every compacted mask cell in vtcm_m_dst matches ddr_qsa_mask bit-for-bit.
            static uint8_t covered[1024];
            memset(covered, 0, sizeof(covered));
            for (uint32_t ch = 0; ch < n_chk; ++ch) {
                uint32_t col_off = 0;
                const uint32_t rb = c_rb[ch], re = c_rb[ch + 1u];
                if (re <= rb || (re - rb) > 12u || c_rows[ch] > Bc_s) {
                    scan_errs++;
                }
                __fp16 * ch_m = out_m_base + (size_t) ch * chk_elems;
                for (uint32_t ri = rb; ri < re; ++ri) {
                    for (uint32_t k = 0; k < runs[ri].len; ++k) {
                        const uint32_t gc = runs[ri].start + k;
                        if (gc >= nek1 || covered[gc]) {
                            scan_errs++;
                            continue;
                        }
                        covered[gc] = 1;
                        for (uint32_t r = 0; r < n_q; ++r) {
                            uint16_t got;
                            memcpy(&got, ch_m + (size_t) r * 256u + col_off + k, 2);
                            if (got != ddr_qsa_mask[r * 1024 + gc]) {
                                scan_errs++;
                            }
                        }
                    }
                    col_off += runs[ri].len;
                }
                if (col_off != c_rows[ch]) {
                    scan_errs++;
                }
            }
            // Verify NO active cell was dropped!
            for (uint32_t c = 0; c < nek1; ++c) {
                if (!covered[c]) {
                    for (uint32_t r = 0; r < n_q; ++r) {
                        if (ddr_qsa_mask[r * 1024 + c] != 0xfc00u) {
                            scan_errs++;
                        }
                    }
                }
            }
        }
        printf("  %-20s | chunks=%u runs=%u errs=%d\n",
               "sparse_scan_qsa", (unsigned) n_chk, n_chk ? (unsigned) c_rb[n_chk] : 0u, scan_errs);
        if (scan_errs != 0) fails++;

        // 14b. DDR-spad overflow when n_chunks > vtcm_max_chunks (e.g. vtcm fits only 2 chunks, mask needs 6+)
        static __fp16 ddr_m_overflow[64 * 16 * 256] __attribute__((aligned(128)));
        __fp16 * out_ov_base = NULL;
        const size_t two_chunk_bytes = 2u * (size_t) n_q * 256u * sizeof(__fp16);
        const uint32_t n_chk_ov = fa_scan_compact_sparse_runs(
            NULL, 1u, &dq, &mt_s, 0, n_q, 0, nek1, Bc_s, 6u, 640u, 0u,
            stripe_scratch, 8192u, vtcm_m_dst, two_chunk_bytes,
            ddr_m_overflow, sizeof(ddr_m_overflow), 256u,
            runs, c_rb, c_rows, &chk_elems, &out_ov_base,
            0u, NULL, NULL, NULL, NULL);
        int ov_errs = (n_chk_ov <= 2u || out_ov_base != ddr_m_overflow) ? 1 : 0;
        if (!ov_errs) {
            for (uint32_t ch = 0; ch < n_chk_ov; ++ch) {
                uint32_t col_off = 0;
                const uint32_t rb = c_rb[ch], re = c_rb[ch + 1u];
                __fp16 * ch_m = out_ov_base + (size_t) ch * chk_elems;
                for (uint32_t ri = rb; ri < re; ++ri) {
                    for (uint32_t k = 0; k < runs[ri].len; ++k) {
                        const uint32_t gc = runs[ri].start + k;
                        for (uint32_t r = 0; r < n_q; ++r) {
                            uint16_t got;
                            memcpy(&got, ch_m + (size_t) r * 256u + col_off + k, 2);
                            if (got != ddr_qsa_mask[r * 1024 + gc]) ov_errs++;
                        }
                    }
                    col_off += runs[ri].len;
                }
            }
        }
        printf("  %-20s | chunks=%u runs=%u errs=%d\n",
               "sparse_scan_ddr_ov", (unsigned) n_chk_ov, n_chk_ov ? (unsigned) c_rb[n_chk_ov] : 0u, ov_errs);
        if (ov_errs != 0) fails++;

        // 14c. All-(-inf) mask -> emits 1 dummy run [0, 4) with -inf mask
        for (uint32_t r = 0; r < n_q; ++r) {
            for (uint32_t c = 0; c < nek1; ++c) {
                ddr_qsa_mask[r * 1024 + c] = 0xfc00u;
            }
        }
        out_m_base = NULL;
        const uint32_t n_chk_inf = fa_scan_compact_sparse_runs(
            NULL, 1u, &dq, &mt_s, 0, n_q, 0, nek1, Bc_s, 12u, 640u, FA_SPARSE_GAP_BRIDGE_BLK4,
            stripe_scratch, 8192u, vtcm_m_dst, 65536u, NULL, 0u, 256u,
            runs, c_rb, c_rows, &chk_elems, &out_m_base,
            0u, NULL, NULL, NULL, NULL);
        int inf_errs = (n_chk_inf != 1u || out_m_base != vtcm_m_dst || c_rows[0] != 4u || runs[0].start != 0u || runs[0].len != 4u) ? 1 : 0;
        for (uint32_t r = 0; r < n_q && !inf_errs; ++r) {
            for (uint32_t c = 0; c < 4u; ++c) {
                uint16_t got;
                memcpy(&got, vtcm_m_dst + (size_t) r * 256u + c, 2);
                if (got != 0xfc00u) inf_errs++;
            }
        }
        printf("  %-20s | chunks=%u errs=%d\n", "sparse_scan_all_ninf", (unsigned) n_chk_inf, inf_errs);
        if (inf_errs != 0) fails++;

        // 14d. Dense mask exceeding max_active_budget -> returns 0 cleanly (dense fallback)
        memset(ddr_qsa_mask, 0, sizeof(ddr_qsa_mask));
        const uint32_t n_chk_dense = fa_scan_compact_sparse_runs(
            NULL, 1u, &dq, &mt_s, 0, n_q, 0, nek1, Bc_s, 12u, 640u, FA_SPARSE_GAP_BRIDGE_BLK4,
            stripe_scratch, 8192u, vtcm_m_dst, 65536u, NULL, 0u, 256u,
            runs, c_rb, c_rows, &chk_elems, &out_m_base,
            0u, NULL, NULL, NULL, NULL);
        int dense_errs = (n_chk_dense != 0u) ? 1 : 0;
        printf("  %-20s | chunks=%u errs=%d\n", "sparse_scan_dense_fb", (unsigned) n_chk_dense, dense_errs);
        if (dense_errs != 0) fails++;
    }

    if (fails == 0) {
        printf("test-fa-hmx-softmax-sim (arch=v%d): PASS (all 29 checks 0-ULP bit-exact!)\n", __HVX_ARCH__);
        return 0;
    }
    printf("test-fa-hmx-softmax-sim (arch=v%d): FAIL (%d checks failed)\n", __HVX_ARCH__, fails);
    return 1;
}
