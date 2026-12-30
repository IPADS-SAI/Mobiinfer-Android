#include <string.h>
#include <stdlib.h>
#include <math.h>
#include <HAP_farf.h>
#include <HAP_perf.h>

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "ggml.h"

#include "hvx-utils.h"
#include "hvx-copy.h"
#include "hvx-reduce.h"
#include "hvx-sigmoid.h"
#include "dma-queue.h"

#include "hex-common.h"
#include "htp-ctx.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "argsort-ops.h"

#ifndef MIN
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#endif


static void quicksort_values_indices_asc(float * values, int32_t * indices, int left, int right) {
    while (left < right) {
        float pivot = values[left + (right - left) / 2];
        int i = left;
        int j = right;

        while (i <= j) {
            while (values[i] < pivot) i++;
            while (values[j] > pivot) j--;

            if (i <= j) {
                float tmp_val = values[i];
                values[i] = values[j];
                values[j] = tmp_val;

                int32_t tmp_idx = indices[i];
                indices[i] = indices[j];
                indices[j] = tmp_idx;
                i++;
                j--;
            }
        }

        // Tail-recursion elimination to bound stack depth
        if (j - left < right - i) {
            if (left < j) quicksort_values_indices_asc(values, indices, left, j);
            left = i;
        } else {
            if (i < right) quicksort_values_indices_asc(values, indices, i, right);
            right = j;
        }
    }
}

static void quicksort_values_indices_desc(float * values, int32_t * indices, int left, int right) {
    while (left < right) {
        float pivot = values[left + (right - left) / 2];
        int i = left;
        int j = right;

        while (i <= j) {
            while (values[i] > pivot) i++;
            while (values[j] < pivot) j--;

            if (i <= j) {
                float tmp_val = values[i];
                values[i] = values[j];
                values[j] = tmp_val;

                int32_t tmp_idx = indices[i];
                indices[i] = indices[j];
                indices[j] = tmp_idx;
                i++;
                j--;
            }
        }

        // Tail-recursion elimination to bound stack depth
        if (j - left < right - i) {
            if (left < j) quicksort_values_indices_desc(values, indices, left, j);
            left = i;
        } else {
            if (i < right) quicksort_values_indices_desc(values, indices, i, right);
            right = j;
        }
    }
}

static inline uint32_t top_k_max_value_index(const float * values, uint32_t n, float * value) {
    int32_t max_idx = 0;
    hvx_argmax_f32(values, n, 0, value, &max_idx);
    return (uint32_t) max_idx;
}

static const int32_t argsort_ramp_lut[32] __attribute__((aligned(VLEN))) = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
};

static inline void init_indices_ramp(int32_t * indices_buf, uint32_t count, uint32_t base) {
    const HVX_Vector ind_init_vec = Q6_Vw_vadd_VwVw(*(const HVX_Vector *) argsort_ramp_lut, Q6_V_vsplat_R(base));
    const HVX_Vector ind_diff_vec = Q6_V_vsplat_R(32);
    HVX_Vector * indices_buf_vec = (HVX_Vector *) indices_buf;
    uint32_t num_vecs = count / 32;
    HVX_Vector curr_ind_vec = ind_init_vec;
    for (uint32_t j = 0; j < num_vecs; j++) {
        indices_buf_vec[j] = curr_ind_vec;
        curr_ind_vec = Q6_Vw_vadd_VwVw(curr_ind_vec, ind_diff_vec);
    }
    uint32_t rem = count % 32;
    if (rem > 0) {
        hvx_vec_store_a((void *) &indices_buf_vec[num_vecs], rem * sizeof(int32_t), curr_ind_vec);
    }
}

__attribute__((always_inline))
static inline void vec_cas(HVX_Vector * X_val, HVX_Vector * X_idx, HVX_Vector * Y_val, HVX_Vector * Y_idx, bool asc) {
    HVX_VectorPred pred = asc ? Q6_Q_vcmp_gt_VsfVsf(*X_val, *Y_val)
                              : Q6_Q_vcmp_gt_VsfVsf(*Y_val, *X_val);
    HVX_Vector next_X_val = Q6_V_vmux_QVV(pred, *Y_val, *X_val);
    HVX_Vector next_Y_val = Q6_V_vmux_QVV(pred, *X_val, *Y_val);
    HVX_Vector next_X_idx = Q6_V_vmux_QVV(pred, *Y_idx, *X_idx);
    HVX_Vector Y_tmp_idx  = Q6_V_vmux_QVV(pred, *X_idx, *Y_idx);
    *X_val = next_X_val;
    *Y_val = next_Y_val;
    *X_idx = next_X_idx;
    *Y_idx = Y_tmp_idx;
}

__attribute__((always_inline))
static inline void bitonic_cas_32_hoisted_stage(
        HVX_Vector * V, HVX_Vector * I, int rot_l, HVX_VectorPred ml, HVX_VectorPred dir_mask) {
    const int rot_r = 128 - rot_l;
    HVX_Vector vp = (rot_l == 64) ? Q6_V_vror_VR(*V, 64)
                                  : Q6_V_vmux_QVV(ml, Q6_V_vror_VR(*V, rot_l), Q6_V_vror_VR(*V, rot_r));
    HVX_Vector ip = (rot_l == 64) ? Q6_V_vror_VR(*I, 64)
                                  : Q6_V_vmux_QVV(ml, Q6_V_vror_VR(*I, rot_l), Q6_V_vror_VR(*I, rot_r));
    HVX_VectorPred gt1  = Q6_Q_vcmp_gt_VsfVsf(*V, vp);
    HVX_VectorPred gt2  = Q6_Q_vcmp_gt_VsfVsf(vp, *V);
    HVX_VectorPred qasc = Q6_Q_or_QQ(Q6_Q_and_QQ(ml, gt1), Q6_Q_and_QQn(gt2, ml));
    HVX_VectorPred qsw  = Q6_Q_not_Q(Q6_Q_xor_QQ(dir_mask, qasc));
    *V = Q6_V_vmux_QVV(qsw, vp, *V);
    *I = Q6_V_vmux_QVV(qsw, ip, *I);
}

__attribute__((always_inline))
static inline void bitonic_cas_32_hoisted_uniform(
        HVX_Vector * V, HVX_Vector * I, int rot_l, HVX_VectorPred ml, bool asc) {
    const int rot_r = 128 - rot_l;
    HVX_Vector vp = (rot_l == 64) ? Q6_V_vror_VR(*V, 64)
                                  : Q6_V_vmux_QVV(ml, Q6_V_vror_VR(*V, rot_l), Q6_V_vror_VR(*V, rot_r));
    HVX_Vector ip = (rot_l == 64) ? Q6_V_vror_VR(*I, 64)
                                  : Q6_V_vmux_QVV(ml, Q6_V_vror_VR(*I, rot_l), Q6_V_vror_VR(*I, rot_r));
    HVX_VectorPred gt1  = Q6_Q_vcmp_gt_VsfVsf(*V, vp);
    HVX_VectorPred gt2  = Q6_Q_vcmp_gt_VsfVsf(vp, *V);
    HVX_VectorPred qasc = Q6_Q_or_QQ(Q6_Q_and_QQ(ml, gt1), Q6_Q_and_QQn(gt2, ml));
    HVX_VectorPred qsw  = asc ? qasc : Q6_Q_not_Q(qasc);
    *V = Q6_V_vmux_QVV(qsw, vp, *V);
    *I = Q6_V_vmux_QVV(qsw, ip, *I);
}

// Operate in-place directly on 128-byte aligned VTCM values/indices (eliminates 8 KiB
// V[32]+I[32] stack arrays and 106 stack spills in compute_row_sort) with stage_d mask
// and rotation amount hoisted outside the inner vector loop.
static __attribute__((noinline)) void bitonic_sort_generic_hvx(uint8_t * values, uint8_t * indices, int K, bool asc_order) {
    HVX_Vector * restrict V = (HVX_Vector *) values;
    HVX_Vector * restrict I = (HVX_Vector *) indices;

    const HVX_Vector zero_vec = Q6_V_vzero();
    const HVX_Vector idx_vec  = *(const HVX_Vector *) argsort_ramp_lut;

    for (int v = 0; v < K; v++) {
        I[v] = Q6_Vw_vadd_VwVw(idx_vec, Q6_V_vsplat_R(v * 32));
    }

    int M = 5;
    while ((1 << (M - 5)) < K) M++;

    for (int s = 1; s <= M; s++) {
        for (int stage_d = s - 1; stage_d >= 0; stage_d--) {
            if (stage_d >= 5) {
                const int v_dist = 1 << (stage_d - 5);
                for (int v1 = 0; v1 < K; v1++) {
                    if ((v1 & v_dist) == 0) {
                        const int v2 = v1 + v_dist;
                        const bool asc = (s < M) ? ((((v1 * 32) >> s) & 1) == 0) : asc_order;
                        HVX_Vector va = V[v1], ia = I[v1];
                        HVX_Vector vb = V[v2], ib = I[v2];
                        vec_cas(&va, &ia, &vb, &ib, asc);
                        V[v1] = va; I[v1] = ia;
                        V[v2] = vb; I[v2] = ib;
                    }
                }
            } else {
                const int rot_l = 4 << stage_d;
                const HVX_VectorPred ml = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(idx_vec, Q6_V_vsplat_R(1 << stage_d)), zero_vec);
                if (s < 5) {
                    const HVX_VectorPred dir_mask = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(idx_vec, Q6_V_vsplat_R(1 << s)), zero_vec);
                    for (int v = 0; v < K; v++) {
                        HVX_Vector va = V[v], ia = I[v];
                        bitonic_cas_32_hoisted_stage(&va, &ia, rot_l, ml, dir_mask);
                        V[v] = va; I[v] = ia;
                    }
                } else {
                    for (int v = 0; v < K; v++) {
                        const bool asc = (s < M) ? ((((v * 32) >> s) & 1) == 0) : asc_order;
                        HVX_Vector va = V[v], ia = I[v];
                        bitonic_cas_32_hoisted_uniform(&va, &ia, rot_l, ml, asc);
                        V[v] = va; I[v] = ia;
                    }
                }
            }
        }
    }
}

static __attribute__((noinline)) void bitonic_sort_vtcm_desc(uint8_t * values, uint8_t * indices, uint32_t n_vec, bool init_indices) {
    HVX_Vector * restrict V = (HVX_Vector *) values;
    HVX_Vector * restrict I = (HVX_Vector *) indices;
    const HVX_Vector zero_vec = Q6_V_vzero();
    const HVX_Vector idx_vec  = *(const HVX_Vector *) argsort_ramp_lut;

    if (init_indices) {
        for (uint32_t v = 0; v < n_vec; v++) {
            I[v] = Q6_Vw_vadd_VwVw(idx_vec, Q6_V_vsplat_R((int32_t) (v * 32u)));
        }
    }

    int M = 5;
    while ((1u << (M - 5)) < n_vec) M++;

    for (int s = 1; s <= M; s++) {
        for (int stage_d = s - 1; stage_d >= 0; stage_d--) {
            if (stage_d >= 5) {
                const uint32_t v_dist = 1u << (stage_d - 5);
                for (uint32_t v1 = 0; v1 < n_vec; v1++) {
                    if ((v1 & v_dist) == 0) {
                        const uint32_t v2 = v1 + v_dist;
                        const bool asc = (s < M) ? ((((v1 * 32u) >> s) & 1u) == 0u) : false;

                        HVX_Vector Vv1 = V[v1], Iv1 = I[v1];
                        HVX_Vector Vv2 = V[v2], Iv2 = I[v2];
                        vec_cas(&Vv1, &Iv1, &Vv2, &Iv2, asc);
                        V[v1] = Vv1; I[v1] = Iv1;
                        V[v2] = Vv2; I[v2] = Iv2;
                    }
                }
            } else {
                const int rot_l = 4 << stage_d;
                const HVX_VectorPred ml = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(idx_vec, Q6_V_vsplat_R(1 << stage_d)), zero_vec);
                if (s < 5) {
                    const HVX_VectorPred dir_mask = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(idx_vec, Q6_V_vsplat_R(1 << s)), zero_vec);
                    for (uint32_t v = 0; v < n_vec; v++) {
                        HVX_Vector Vv = V[v], Iv = I[v];
                        bitonic_cas_32_hoisted_stage(&Vv, &Iv, rot_l, ml, dir_mask);
                        V[v] = Vv; I[v] = Iv;
                    }
                } else {
                    for (uint32_t v = 0; v < n_vec; v++) {
                        const bool asc = (s < M) ? ((((v * 32u) >> s) & 1u) == 0u) : false;
                        HVX_Vector Vv = V[v], Iv = I[v];
                        bitonic_cas_32_hoisted_uniform(&Vv, &Iv, rot_l, ml, asc);
                        V[v] = Vv; I[v] = Iv;
                    }
                }
            }
        }
    }
}

// Insert one candidate into descending top-k list (ties: first seen wins).
static inline void top_k_scan_insert(
        float v, int32_t idx, uint32_t k,
        float * best_v, int32_t * best_i, uint32_t * cnt_p, float * thr_p) {
    uint32_t cnt = *cnt_p;
    uint32_t pos = cnt < k ? (*cnt_p)++ : k - 1;
    while (pos > 0 && best_v[pos - 1] < v) {
        best_v[pos] = best_v[pos - 1];
        best_i[pos] = best_i[pos - 1];
        pos--;
    }
    best_v[pos] = v;
    best_i[pos] = idx;
    if (*cnt_p == k) {
        *thr_p = best_v[k - 1];
    }
}

static inline void top_k_scan_quarter(
        const HVX_Vector * restrict vp, uint32_t qbase, HVX_Vector qmax, uint32_t base_off, uint32_t k,
        float * best_v, int32_t * best_i, uint32_t * cnt_p, float * thr_p) {
    if (!(hvx_vec_get_f32(hvx_vec_reduce_max_f32(qmax)) > *thr_p)) {
        return;
    }
    for (uint32_t j = 0; j < 8u; ++j) {
        HVX_Vector vx = vp[qbase + j];
        if (!(hvx_vec_get_f32(hvx_vec_reduce_max_f32(vx)) > *thr_p)) {
            continue;
        }
        HVX_VectorAlias v_local;
        v_local.v = vx;
        const uint32_t off = base_off + ((qbase + j) << 5);
        for (uint32_t l = 0; l < 32u; ++l) {
            const float fv = v_local.fp32[l];
            if (fv > *thr_p) {
                top_k_scan_insert(fv, (int32_t) (off + l), k, best_v, best_i, cnt_p, thr_p);
            }
        }
    }
}

// Scan one 128B-aligned VTCM chunk [base_off, base_off + n) into running top-k state.
// Uses 4-way unrolled HVX vmax over 1024-float (32-vector) super-blocks partitioned into
// four contiguous 8-vector quarters (m0..m3) so cold super-blocks run at ~1 pkt/vec and
// hot super-blocks skip 3/4 of their quarters before per-vector filtering.
static void top_k_scan_chunk(
        const float * restrict vals, uint32_t n, uint32_t base_off, uint32_t k,
        float * best_v, int32_t * best_i, uint32_t * cnt_p, float * thr_p,
        int32_t * nan_i, uint32_t * nan_cnt_p) {
    const HVX_Vector * restrict vp = (const HVX_Vector *) vals;
    const uint32_t n_vecs = n >> 5;
    uint32_t v_idx = 0;

    for (; v_idx + 32u <= n_vecs; v_idx += 32u) {
        if (*cnt_p == k) {
            const HVX_Vector * restrict qp = vp + v_idx;
            HVX_Vector m0 = qp[0], m1 = qp[8], m2 = qp[16], m3 = qp[24];
            for (uint32_t j = 1u; j < 8u; ++j) {
                m0 = Q6_Vsf_vmax_VsfVsf(m0, qp[j + 0]);
                m1 = Q6_Vsf_vmax_VsfVsf(m1, qp[j + 8]);
                m2 = Q6_Vsf_vmax_VsfVsf(m2, qp[j + 16]);
                m3 = Q6_Vsf_vmax_VsfVsf(m3, qp[j + 24]);
            }
            HVX_Vector m01 = Q6_Vsf_vmax_VsfVsf(m0, m1);
            HVX_Vector m23 = Q6_Vsf_vmax_VsfVsf(m2, m3);
            HVX_Vector m   = Q6_Vsf_vmax_VsfVsf(m01, m23);
            if (!(hvx_vec_get_f32(hvx_vec_reduce_max_f32(m)) > *thr_p)) {
                continue;
            }
            top_k_scan_quarter(vp, v_idx +  0u, m0, base_off, k, best_v, best_i, cnt_p, thr_p);
            top_k_scan_quarter(vp, v_idx +  8u, m1, base_off, k, best_v, best_i, cnt_p, thr_p);
            top_k_scan_quarter(vp, v_idx + 16u, m2, base_off, k, best_v, best_i, cnt_p, thr_p);
            top_k_scan_quarter(vp, v_idx + 24u, m3, base_off, k, best_v, best_i, cnt_p, thr_p);
            continue;
        }
        for (uint32_t j = 0; j < 32u; ++j) {
            HVX_Vector vx = vp[v_idx + j];
            if (*cnt_p == k && !(hvx_vec_get_f32(hvx_vec_reduce_max_f32(vx)) > *thr_p)) {
                continue;
            }
            HVX_VectorAlias v_local;
            v_local.v = vx;
            const uint32_t off = base_off + ((v_idx + j) << 5);
            for (uint32_t l = 0; l < 32u; ++l) {
                const float fv = v_local.fp32[l];
                if (fv > *thr_p) {
                    top_k_scan_insert(fv, (int32_t) (off + l), k, best_v, best_i, cnt_p, thr_p);
                } else if (*cnt_p < k && !(fv > -INFINITY) && *nan_cnt_p < k) {
                    nan_i[(*nan_cnt_p)++] = (int32_t) (off + l);
                }
            }
        }
    }

    for (; v_idx < n_vecs; ++v_idx) {
        HVX_Vector vx = vp[v_idx];
        if (*cnt_p == k && !(hvx_vec_get_f32(hvx_vec_reduce_max_f32(vx)) > *thr_p)) {
            continue;
        }
        HVX_VectorAlias v_local;
        v_local.v = vx;
        const uint32_t off = base_off + (v_idx << 5);
        for (uint32_t l = 0; l < 32u; ++l) {
            const float fv = v_local.fp32[l];
            if (fv > *thr_p) {
                top_k_scan_insert(fv, (int32_t) (off + l), k, best_v, best_i, cnt_p, thr_p);
            } else if (*cnt_p < k && !(fv > -INFINITY) && *nan_cnt_p < k) {
                nan_i[(*nan_cnt_p)++] = (int32_t) (off + l);
            }
        }
    }

    const uint32_t rem_start = n_vecs << 5;
    if (rem_start < n) {
        HVX_VectorAlias v_local;
        v_local.v = hvx_vmem(vals + rem_start);
        const uint32_t vn = n - rem_start;
        for (uint32_t l = 0; l < vn; ++l) {
            const float fv = v_local.fp32[l];
            if (fv > *thr_p) {
                top_k_scan_insert(fv, (int32_t) (base_off + rem_start + l), k, best_v, best_i, cnt_p, thr_p);
            } else if (*cnt_p < k && !(fv > -INFINITY) && *nan_cnt_p < k) {
                nan_i[(*nan_cnt_p)++] = (int32_t) (base_off + rem_start + l);
            }
        }
    }
}

static inline void top_k_scan_finalize(
        uint32_t k, float * best_v, int32_t * best_i, uint32_t cnt,
        const int32_t * nan_i, uint32_t nan_cnt, float * out_v, int32_t * out_i) {
    for (uint32_t j = 0; j < nan_cnt && cnt < k; ++j) {
        best_v[cnt] = -INFINITY;
        best_i[cnt] = nan_i[j];
        cnt++;
    }
    for (; cnt < k; ++cnt) {
        best_v[cnt] = -INFINITY;
        best_i[cnt] = 0;
    }
    for (uint32_t j = 0; j < k; ++j) {
        if (out_v) {
            out_v[j] = best_v[j];
        }
        out_i[j] = best_i[j];
    }
}

// top-k of one row held in VTCM, k <= 64. Keeps a sorted list of the k best, rejects 1024-float blocks with 4-way vmax.
// Writes k values and k indices (ties: first seen wins). Slots with no finite value get -INF and index 0.
static __attribute__((noinline)) void top_k_scan(const float * vals, uint32_t n, uint32_t k, float * out_v, int32_t * out_i) {
    float   best_v[64];
    int32_t best_i[64];
    int32_t nan_i[64];
    uint32_t cnt = 0;
    uint32_t nan_cnt = 0;
    float    thr = -INFINITY;

    top_k_scan_chunk(vals, n, 0, k, best_v, best_i, &cnt, &thr, nan_i, &nan_cnt);
    top_k_scan_finalize(k, best_v, best_i, cnt, nan_i, nan_cnt, out_v, out_i);
}

// Double-buffered streaming top-k scan for large rows (e.g. vocab 248320):
// overlaps DDR DMA of chunk c+1 with HVX scan of chunk c inside the caller's VTCM row buffer.
static void top_k_scan_stream_row(
        dma_queue * dma_q, dma_addr_t src_addr, float * vtcm_buf, uint32_t n, uint32_t k, float * out_v, int32_t * out_i) {
    const uint32_t chunk_floats = (n >= 32768u) ? 16384u : 8192u; // 64 KB or 32 KB per buffer
    float * bufs[2] = { vtcm_buf, vtcm_buf + chunk_floats };

    float   best_v[64];
    int32_t best_i[64];
    int32_t nan_i[64];
    uint32_t cnt = 0;
    uint32_t nan_cnt = 0;
    float    thr = -INFINITY;

    const uint32_t first_n = MIN(chunk_floats, n);
    const uint32_t first_b = first_n * (uint32_t) sizeof(float);
    dma_queue_push(dma_q, dma_make_data(bufs[0], src_addr), first_b, first_b, first_b, 1);

    uint32_t c = 0;
    for (uint32_t off = 0; off < n; off += chunk_floats, ++c) {
        const uint32_t cur_n = MIN(chunk_floats, n - off);
        dma_queue_pop(dma_q);

        const uint32_t next_off = off + chunk_floats;
        if (next_off < n) {
            const uint32_t next_n = MIN(chunk_floats, n - next_off);
            const uint32_t next_b = next_n * (uint32_t) sizeof(float);
            dma_queue_push(dma_q,
                           dma_make_data(bufs[(c + 1u) & 1u], src_addr + (size_t) next_off * sizeof(float)),
                           next_b, next_b, next_b, 1);
        }

        top_k_scan_chunk(bufs[c & 1u], cur_n, off, k, best_v, best_i, &cnt, &thr, nan_i, &nan_cnt);
    }

    top_k_scan_finalize(k, best_v, best_i, cnt, nan_i, nan_cnt, out_v, out_i);
}

static inline void sort32_f32_hvx(uint8_t * values, uint8_t * indices, enum ggml_sort_order order) {
    bitonic_sort_generic_hvx(values, indices, 1, order == GGML_SORT_ORDER_ASC);
}

static inline void sort64_f32_hvx(uint8_t * values, uint8_t * indices, enum ggml_sort_order order) {
    bitonic_sort_generic_hvx(values, indices, 2, order == GGML_SORT_ORDER_ASC);
}

static inline void sort128_f32_hvx(uint8_t * values, uint8_t * indices, enum ggml_sort_order order) {
    bitonic_sort_generic_hvx(values, indices, 4, order == GGML_SORT_ORDER_ASC);
}

// Operate in-place on 128-byte aligned VTCM values/indices with on-demand stage_d masks
// (<= 3 live HVX_VectorPreds, fitting in q0..q3; eliminates 2 KiB stack arrays, allocframe 0xf80,
// and all HVX/predicate spills).
static __attribute__((noinline)) void bitonic_sort_256_hvx(uint8_t * values, uint8_t * indices, bool asc_order) {
    HVX_Vector * restrict V = (HVX_Vector *) values;
    HVX_Vector * restrict I = (HVX_Vector *) indices;

    const HVX_Vector zero_vec = Q6_V_vzero();
    const HVX_Vector idx_vec  = *(const HVX_Vector *) argsort_ramp_lut;

    for (int v = 0; v < 8; v++) {
        I[v] = Q6_Vw_vadd_VwVw(idx_vec, Q6_V_vsplat_R(v * 32));
    }

    #define BITONIC_CAS_32_STAGE(Vv, Iv, rot_l, ml, dir_mask) do { \
        const int _rot_r = 128 - (rot_l); \
        HVX_Vector _vp = ((rot_l) == 64) ? Q6_V_vror_VR((Vv), 64) : Q6_V_vmux_QVV((ml), Q6_V_vror_VR((Vv), (rot_l)), Q6_V_vror_VR((Vv), _rot_r)); \
        HVX_Vector _ip = ((rot_l) == 64) ? Q6_V_vror_VR((Iv), 64) : Q6_V_vmux_QVV((ml), Q6_V_vror_VR((Iv), (rot_l)), Q6_V_vror_VR((Iv), _rot_r)); \
        HVX_VectorPred _gt1  = Q6_Q_vcmp_gt_VsfVsf((Vv), _vp); \
        HVX_VectorPred _gt2  = Q6_Q_vcmp_gt_VsfVsf(_vp, (Vv)); \
        HVX_VectorPred _qasc = Q6_Q_or_QQ(Q6_Q_and_QQ((ml), _gt1), Q6_Q_and_QQn(_gt2, (ml))); \
        HVX_VectorPred _qsw  = Q6_Q_not_Q(Q6_Q_xor_QQ((dir_mask), _qasc)); \
        (Vv) = Q6_V_vmux_QVV(_qsw, _vp, (Vv)); \
        (Iv) = Q6_V_vmux_QVV(_qsw, _ip, (Iv)); \
    } while (0)

    #define BITONIC_CAS_32_UNIFORM(Vv, Iv, rot_l, ml, is_asc) do { \
        const int _rot_r = 128 - (rot_l); \
        HVX_Vector _vp = ((rot_l) == 64) ? Q6_V_vror_VR((Vv), 64) : Q6_V_vmux_QVV((ml), Q6_V_vror_VR((Vv), (rot_l)), Q6_V_vror_VR((Vv), _rot_r)); \
        HVX_Vector _ip = ((rot_l) == 64) ? Q6_V_vror_VR((Iv), 64) : Q6_V_vmux_QVV((ml), Q6_V_vror_VR((Iv), (rot_l)), Q6_V_vror_VR((Iv), _rot_r)); \
        HVX_VectorPred _gt1  = Q6_Q_vcmp_gt_VsfVsf((Vv), _vp); \
        HVX_VectorPred _gt2  = Q6_Q_vcmp_gt_VsfVsf(_vp, (Vv)); \
        HVX_VectorPred _qasc = Q6_Q_or_QQ(Q6_Q_and_QQ((ml), _gt1), Q6_Q_and_QQn(_gt2, (ml))); \
        HVX_VectorPred _qsw  = (is_asc) ? _qasc : Q6_Q_not_Q(_qasc); \
        (Vv) = Q6_V_vmux_QVV(_qsw, _vp, (Vv)); \
        (Iv) = Q6_V_vmux_QVV(_qsw, _ip, (Iv)); \
    } while (0)

    for (int s = 1; s <= 8; s++) {
        for (int stage_d = s - 1; stage_d >= 0; stage_d--) {
            if (stage_d >= 5) {
                const int v_dist = 1 << (stage_d - 5);
                for (int v1 = 0; v1 < 8; v1++) {
                    if ((v1 & v_dist) == 0) {
                        const int v2 = v1 + v_dist;
                        const bool asc = (s < 8) ? ((((v1 * 32) >> s) & 1) == 0) : asc_order;
                        HVX_Vector va = V[v1], ia = I[v1];
                        HVX_Vector vb = V[v2], ib = I[v2];
                        vec_cas(&va, &ia, &vb, &ib, asc);
                        V[v1] = va; I[v1] = ia;
                        V[v2] = vb; I[v2] = ib;
                    }
                }
            } else {
                const int rot_l = 4 << stage_d;
                const HVX_VectorPred ml = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(idx_vec, Q6_V_vsplat_R(1 << stage_d)), zero_vec);
                if (s < 5) {
                    const HVX_VectorPred dir_mask = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(idx_vec, Q6_V_vsplat_R(1 << s)), zero_vec);
                    for (int v = 0; v < 8; v++) {
                        HVX_Vector va = V[v], ia = I[v];
                        BITONIC_CAS_32_STAGE(va, ia, rot_l, ml, dir_mask);
                        V[v] = va; I[v] = ia;
                    }
                } else {
                    for (int v = 0; v < 8; v++) {
                        const bool asc = (s < 8) ? ((((v * 32) >> s) & 1) == 0) : asc_order;
                        HVX_Vector va = V[v], ia = I[v];
                        BITONIC_CAS_32_UNIFORM(va, ia, rot_l, ml, asc);
                        V[v] = va; I[v] = ia;
                    }
                }
            }
        }
    }

    #undef BITONIC_CAS_32_STAGE
    #undef BITONIC_CAS_32_UNIFORM
}

static inline HVX_Vector hvx_vmax_uw(HVX_Vector a, HVX_Vector b) {
    return Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VuwVuw(a, b), a, b);
}

static inline HVX_Vector hvx_vmin_uw(HVX_Vector a, HVX_Vector b) {
    return Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VuwVuw(a, b), b, a);
}

// Pure HVX O(N) 32-bit monotonic radix-threshold select (descending) in VTCM for large TOP_K
// (e.g. 3072 -> 2051). GGML_OP_TOP_K does not require output indices to be sorted.
// Zero data-dependent branches in the search loop; immune to causal-mask (-INF) / tied-score worst cases.
static const uint32_t argsort_bit_lut[32] __attribute__((aligned(VLEN))) = {
    1u <<  0, 1u <<  1, 1u <<  2, 1u <<  3, 1u <<  4, 1u <<  5, 1u <<  6, 1u <<  7,
    1u <<  8, 1u <<  9, 1u << 10, 1u << 11, 1u << 12, 1u << 13, 1u << 14, 1u << 15,
    1u << 16, 1u << 17, 1u << 18, 1u << 19, 1u << 20, 1u << 21, 1u << 22, 1u << 23,
    1u << 24, 1u << 25, 1u << 26, 1u << 27, 1u << 28, 1u << 29, 1u << 30, 1u << 31,
};

static inline uint32_t hvx_hsum_u32(HVX_Vector v) {
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v,  8));
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v,  4));
    return (uint32_t) Q6_R_vextract_VR(v, 0);
}

static inline uint32_t hvx_hsum_u16(HVX_Vector v) {
    HVX_VectorPair vp = Q6_Wuw_vunpack_Vuh(v);
    return hvx_hsum_u32(Q6_Vw_vadd_VwVw(Q6_V_lo_W(vp), Q6_V_hi_W(vp)));
}

static const uint16_t argsort_bit16_lut[64] __attribute__((aligned(VLEN))) = {
    1u<<0, 1u<<1, 1u<<2,  1u<<3,  1u<<4,  1u<<5,  1u<<6,  1u<<7,
    1u<<8, 1u<<9, 1u<<10, 1u<<11, 1u<<12, 1u<<13, 1u<<14, 1u<<15,
    1u<<0, 1u<<1, 1u<<2,  1u<<3,  1u<<4,  1u<<5,  1u<<6,  1u<<7,
    1u<<8, 1u<<9, 1u<<10, 1u<<11, 1u<<12, 1u<<13, 1u<<14, 1u<<15,
    1u<<0, 1u<<1, 1u<<2,  1u<<3,  1u<<4,  1u<<5,  1u<<6,  1u<<7,
    1u<<8, 1u<<9, 1u<<10, 1u<<11, 1u<<12, 1u<<13, 1u<<14, 1u<<15,
    1u<<0, 1u<<1, 1u<<2,  1u<<3,  1u<<4,  1u<<5,  1u<<6,  1u<<7,
    1u<<8, 1u<<9, 1u<<10, 1u<<11, 1u<<12, 1u<<13, 1u<<14, 1u<<15,
};

static inline HVX_Vector hvx_fold_or_h(HVX_Vector a, HVX_Vector b) {
    HVX_VectorPair p = Q6_W_vdeal_VVR(b, a, -2);
    return Q6_V_vor_VV(Q6_V_lo_W(p), Q6_V_hi_W(p));
}

static inline void hvx_gt_masks16_pair_4(
        const HVX_Vector * restrict kp, HVX_Vector v_lo_m1, HVX_Vector v_hi, HVX_Vector v_bit16,
        HVX_Vector * out_ge, HVX_Vector * out_ab) {
    HVX_Vector kv0 = kp[0], kv1 = kp[1];
    HVX_Vector g0 = hvx_fold_or_h(Q6_V_vand_QV(Q6_Q_vcmp_gt_VuhVuh(kv0, v_lo_m1), v_bit16),
                                  Q6_V_vand_QV(Q6_Q_vcmp_gt_VuhVuh(kv1, v_lo_m1), v_bit16));
    HVX_Vector a0 = hvx_fold_or_h(Q6_V_vand_QV(Q6_Q_vcmp_gt_VuhVuh(kv0, v_hi), v_bit16),
                                  Q6_V_vand_QV(Q6_Q_vcmp_gt_VuhVuh(kv1, v_hi), v_bit16));
    HVX_Vector kv2 = kp[2], kv3 = kp[3];
    HVX_Vector g1 = hvx_fold_or_h(Q6_V_vand_QV(Q6_Q_vcmp_gt_VuhVuh(kv2, v_lo_m1), v_bit16),
                                  Q6_V_vand_QV(Q6_Q_vcmp_gt_VuhVuh(kv3, v_lo_m1), v_bit16));
    HVX_Vector a1 = hvx_fold_or_h(Q6_V_vand_QV(Q6_Q_vcmp_gt_VuhVuh(kv2, v_hi), v_bit16),
                                  Q6_V_vand_QV(Q6_Q_vcmp_gt_VuhVuh(kv3, v_hi), v_bit16));
    *out_ge = hvx_fold_or_h(g0, g1);
    *out_ab = hvx_fold_or_h(a0, a1);
}

// 2x-wider 64-lane uint16 dual-threshold mask packer (16 k16vecs = 1024 elems -> 32 uint32 masks).
// Pairwise folded and kept noinline to maintain 0 HVX spills in both helper and caller.
static __attribute__((noinline)) void hvx_gt_masks16_pair_full_ni(
        const HVX_Vector * restrict k16vecs, uint32_t lo16_m1, uint32_t hi16,
        HVX_Vector * out_ge, HVX_Vector * out_ab) {
    const HVX_Vector v_lo_m1 = Q6_Vh_vsplat_R((int16_t) lo16_m1);
    const HVX_Vector v_hi    = Q6_Vh_vsplat_R((int16_t) hi16);
    const HVX_Vector v_bit16 = *(const HVX_Vector *) argsort_bit16_lut;
    HVX_Vector g0, a0, g1, a1, g2, a2, g3, a3;
    hvx_gt_masks16_pair_4(k16vecs +  0, v_lo_m1, v_hi, v_bit16, &g0, &a0);
    hvx_gt_masks16_pair_4(k16vecs +  4, v_lo_m1, v_hi, v_bit16, &g1, &a1);
    HVX_Vector gl = hvx_fold_or_h(g0, g1);
    HVX_Vector al = hvx_fold_or_h(a0, a1);
    hvx_gt_masks16_pair_4(k16vecs +  8, v_lo_m1, v_hi, v_bit16, &g2, &a2);
    hvx_gt_masks16_pair_4(k16vecs + 12, v_lo_m1, v_hi, v_bit16, &g3, &a3);
    HVX_Vector gh = hvx_fold_or_h(g2, g3);
    HVX_Vector ah = hvx_fold_or_h(a2, a3);
    *out_ge = hvx_fold_or_h(gl, gh);
    *out_ab = hvx_fold_or_h(al, ah);
}

static inline HVX_Vector hvx_fold_or(HVX_Vector a, HVX_Vector b) {
    HVX_VectorPair p = Q6_W_vdeal_VVR(b, a, -4);
    return Q6_V_vor_VV(Q6_V_lo_W(p), Q6_V_hi_W(p));
}

// Pack 32 unsigned-gt predicate masks (32 x 32 = 1024 elements) into one HVX vector of 32 uint32
// bitmasks via a 5-level vdeal(-4)/vor binary tree — zero vextract / scalar-crossing stalls.
static inline HVX_Vector hvx_gt_masks8_full(
        const HVX_Vector * restrict kvecs, HVX_Vector v_thr, HVX_Vector v_bit) {
    HVX_Vector a0 = hvx_fold_or(
        Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kvecs[0], v_thr), v_bit),
        Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kvecs[1], v_thr), v_bit));
    HVX_Vector a1 = hvx_fold_or(
        Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kvecs[2], v_thr), v_bit),
        Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kvecs[3], v_thr), v_bit));
    HVX_Vector b0 = hvx_fold_or(a0, a1);
    HVX_Vector a2 = hvx_fold_or(
        Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kvecs[4], v_thr), v_bit),
        Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kvecs[5], v_thr), v_bit));
    HVX_Vector a3 = hvx_fold_or(
        Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kvecs[6], v_thr), v_bit),
        Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kvecs[7], v_thr), v_bit));
    HVX_Vector b1 = hvx_fold_or(a2, a3);
    return hvx_fold_or(b0, b1);
}

static inline HVX_Vector hvx_gt_masks32_full(
        const HVX_Vector * restrict kvecs, HVX_Vector v_thr, HVX_Vector v_bit) {
    HVX_Vector c0 = hvx_gt_masks8_full(kvecs +  0, v_thr, v_bit);
    HVX_Vector c1 = hvx_gt_masks8_full(kvecs +  8, v_thr, v_bit);
    HVX_Vector d0 = hvx_fold_or(c0, c1);
    HVX_Vector c2 = hvx_gt_masks8_full(kvecs + 16, v_thr, v_bit);
    HVX_Vector c3 = hvx_gt_masks8_full(kvecs + 24, v_thr, v_bit);
    HVX_Vector d1 = hvx_fold_or(c2, c3);
    return hvx_fold_or(d0, d1);
}

static inline HVX_Vector hvx_gt_masks32_tail(
        const HVX_Vector * restrict kvecs, uint32_t nv, HVX_Vector v_thr, HVX_Vector v_bit) {
    const HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector c[4];
    for (uint32_t q = 0; q < 4u; ++q) {
        const uint32_t base = q << 3;
        if (base >= nv) {
            c[q] = v_zero;
            continue;
        }
        HVX_Vector a0 = hvx_fold_or(
            (base + 0u < nv) ? Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kvecs[base + 0u], v_thr), v_bit) : v_zero,
            (base + 1u < nv) ? Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kvecs[base + 1u], v_thr), v_bit) : v_zero);
        HVX_Vector a1 = hvx_fold_or(
            (base + 2u < nv) ? Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kvecs[base + 2u], v_thr), v_bit) : v_zero,
            (base + 3u < nv) ? Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kvecs[base + 3u], v_thr), v_bit) : v_zero);
        HVX_Vector b0 = hvx_fold_or(a0, a1);
        HVX_Vector a2 = hvx_fold_or(
            (base + 4u < nv) ? Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kvecs[base + 4u], v_thr), v_bit) : v_zero,
            (base + 5u < nv) ? Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kvecs[base + 5u], v_thr), v_bit) : v_zero);
        HVX_Vector a3 = hvx_fold_or(
            (base + 6u < nv) ? Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kvecs[base + 6u], v_thr), v_bit) : v_zero,
            (base + 7u < nv) ? Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kvecs[base + 7u], v_thr), v_bit) : v_zero);
        HVX_Vector b1 = hvx_fold_or(a2, a3);
        c[q] = hvx_fold_or(b0, b1);
    }
    return hvx_fold_or(hvx_fold_or(c[0], c[1]), hvx_fold_or(c[2], c[3]));
}

// Single-pass dual-threshold (gt v_lo_m1 AND gt v_hi) 32-vector mask packer.
static inline void hvx_gt_masks8_pair_full(
        const HVX_Vector * restrict kvecs, HVX_Vector v_lo_m1, HVX_Vector v_hi, HVX_Vector v_bit,
        HVX_Vector * out_ge, HVX_Vector * out_ab) {
    HVX_Vector kv0 = kvecs[0], kv1 = kvecs[1];
    HVX_Vector ge_a0 = hvx_fold_or(Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kv0, v_lo_m1), v_bit),
                                   Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kv1, v_lo_m1), v_bit));
    HVX_Vector ab_a0 = hvx_fold_or(Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kv0, v_hi), v_bit),
                                   Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kv1, v_hi), v_bit));
    HVX_Vector kv2 = kvecs[2], kv3 = kvecs[3];
    HVX_Vector ge_a1 = hvx_fold_or(Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kv2, v_lo_m1), v_bit),
                                   Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kv3, v_lo_m1), v_bit));
    HVX_Vector ab_a1 = hvx_fold_or(Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kv2, v_hi), v_bit),
                                   Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kv3, v_hi), v_bit));
    HVX_Vector ge_b0 = hvx_fold_or(ge_a0, ge_a1);
    HVX_Vector ab_b0 = hvx_fold_or(ab_a0, ab_a1);

    HVX_Vector kv4 = kvecs[4], kv5 = kvecs[5];
    HVX_Vector ge_a2 = hvx_fold_or(Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kv4, v_lo_m1), v_bit),
                                   Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kv5, v_lo_m1), v_bit));
    HVX_Vector ab_a2 = hvx_fold_or(Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kv4, v_hi), v_bit),
                                   Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kv5, v_hi), v_bit));
    HVX_Vector kv6 = kvecs[6], kv7 = kvecs[7];
    HVX_Vector ge_a3 = hvx_fold_or(Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kv6, v_lo_m1), v_bit),
                                   Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kv7, v_lo_m1), v_bit));
    HVX_Vector ab_a3 = hvx_fold_or(Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kv6, v_hi), v_bit),
                                   Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kv7, v_hi), v_bit));
    HVX_Vector ge_b1 = hvx_fold_or(ge_a2, ge_a3);
    HVX_Vector ab_b1 = hvx_fold_or(ab_a2, ab_a3);

    *out_ge = hvx_fold_or(ge_b0, ge_b1);
    *out_ab = hvx_fold_or(ab_b0, ab_b1);
}

static inline void hvx_gt_masks32_pair_full(
        const HVX_Vector * restrict kvecs, HVX_Vector v_lo_m1, HVX_Vector v_hi, HVX_Vector v_bit,
        HVX_Vector * out_ge, HVX_Vector * out_ab) {
    HVX_Vector ge0, ab0, ge1, ab1, ge2, ab2, ge3, ab3;
    hvx_gt_masks8_pair_full(kvecs +  0, v_lo_m1, v_hi, v_bit, &ge0, &ab0);
    hvx_gt_masks8_pair_full(kvecs +  8, v_lo_m1, v_hi, v_bit, &ge1, &ab1);
    HVX_Vector d_ge0 = hvx_fold_or(ge0, ge1);
    HVX_Vector d_ab0 = hvx_fold_or(ab0, ab1);
    hvx_gt_masks8_pair_full(kvecs + 16, v_lo_m1, v_hi, v_bit, &ge2, &ab2);
    hvx_gt_masks8_pair_full(kvecs + 24, v_lo_m1, v_hi, v_bit, &ge3, &ab3);
    HVX_Vector d_ge1 = hvx_fold_or(ge2, ge3);
    HVX_Vector d_ab1 = hvx_fold_or(ab2, ab3);
    *out_ge = hvx_fold_or(d_ge0, d_ge1);
    *out_ab = hvx_fold_or(d_ab0, d_ab1);
}

// Single-pass (gt v_thr AND eq v_thr) 32-vector mask packer for the tie-breaking general path.
static inline void hvx_gt_eq_masks8_pair_full(
        const HVX_Vector * restrict kvecs, HVX_Vector v_thr, HVX_Vector v_bit,
        HVX_Vector * out_gt, HVX_Vector * out_eq) {
    HVX_Vector kv0 = kvecs[0], kv1 = kvecs[1];
    HVX_Vector gt_a0 = hvx_fold_or(Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kv0, v_thr), v_bit),
                                   Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kv1, v_thr), v_bit));
    HVX_Vector eq_a0 = hvx_fold_or(Q6_V_vand_QV(Q6_Q_vcmp_eq_VwVw(kv0, v_thr), v_bit),
                                   Q6_V_vand_QV(Q6_Q_vcmp_eq_VwVw(kv1, v_thr), v_bit));
    HVX_Vector kv2 = kvecs[2], kv3 = kvecs[3];
    HVX_Vector gt_a1 = hvx_fold_or(Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kv2, v_thr), v_bit),
                                   Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kv3, v_thr), v_bit));
    HVX_Vector eq_a1 = hvx_fold_or(Q6_V_vand_QV(Q6_Q_vcmp_eq_VwVw(kv2, v_thr), v_bit),
                                   Q6_V_vand_QV(Q6_Q_vcmp_eq_VwVw(kv3, v_thr), v_bit));
    HVX_Vector gt_b0 = hvx_fold_or(gt_a0, gt_a1);
    HVX_Vector eq_b0 = hvx_fold_or(eq_a0, eq_a1);

    HVX_Vector kv4 = kvecs[4], kv5 = kvecs[5];
    HVX_Vector gt_a2 = hvx_fold_or(Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kv4, v_thr), v_bit),
                                   Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kv5, v_thr), v_bit));
    HVX_Vector eq_a2 = hvx_fold_or(Q6_V_vand_QV(Q6_Q_vcmp_eq_VwVw(kv4, v_thr), v_bit),
                                   Q6_V_vand_QV(Q6_Q_vcmp_eq_VwVw(kv5, v_thr), v_bit));
    HVX_Vector kv6 = kvecs[6], kv7 = kvecs[7];
    HVX_Vector gt_a3 = hvx_fold_or(Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kv6, v_thr), v_bit),
                                   Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kv7, v_thr), v_bit));
    HVX_Vector eq_a3 = hvx_fold_or(Q6_V_vand_QV(Q6_Q_vcmp_eq_VwVw(kv6, v_thr), v_bit),
                                   Q6_V_vand_QV(Q6_Q_vcmp_eq_VwVw(kv7, v_thr), v_bit));
    HVX_Vector gt_b1 = hvx_fold_or(gt_a2, gt_a3);
    HVX_Vector eq_b1 = hvx_fold_or(eq_a2, eq_a3);

    *out_gt = hvx_fold_or(gt_b0, gt_b1);
    *out_eq = hvx_fold_or(eq_b0, eq_b1);
}

static inline void hvx_gt_eq_masks32_pair_full(
        const HVX_Vector * restrict kvecs, HVX_Vector v_thr, HVX_Vector v_bit,
        HVX_Vector * out_gt, HVX_Vector * out_eq) {
    HVX_Vector gt0, eq0, gt1, eq1, gt2, eq2, gt3, eq3;
    hvx_gt_eq_masks8_pair_full(kvecs +  0, v_thr, v_bit, &gt0, &eq0);
    hvx_gt_eq_masks8_pair_full(kvecs +  8, v_thr, v_bit, &gt1, &eq1);
    HVX_Vector d_gt0 = hvx_fold_or(gt0, gt1);
    HVX_Vector d_eq0 = hvx_fold_or(eq0, eq1);
    hvx_gt_eq_masks8_pair_full(kvecs + 16, v_thr, v_bit, &gt2, &eq2);
    hvx_gt_eq_masks8_pair_full(kvecs + 24, v_thr, v_bit, &gt3, &eq3);
    HVX_Vector d_gt1 = hvx_fold_or(gt2, gt3);
    HVX_Vector d_eq1 = hvx_fold_or(eq2, eq3);
    *out_gt = hvx_fold_or(d_gt0, d_gt1);
    *out_eq = hvx_fold_or(d_eq0, d_eq1);
}

static inline HVX_Vector hvx_eq_masks32_tail(
        const HVX_Vector * restrict kvecs, uint32_t nv, HVX_Vector v_thr, HVX_Vector v_bit) {
    const HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector c[4];
    for (uint32_t q = 0; q < 4u; ++q) {
        const uint32_t base = q << 3;
        if (base >= nv) {
            c[q] = v_zero;
            continue;
        }
        HVX_Vector a0 = hvx_fold_or(
            (base + 0u < nv) ? Q6_V_vand_QV(Q6_Q_vcmp_eq_VwVw(kvecs[base + 0u], v_thr), v_bit) : v_zero,
            (base + 1u < nv) ? Q6_V_vand_QV(Q6_Q_vcmp_eq_VwVw(kvecs[base + 1u], v_thr), v_bit) : v_zero);
        HVX_Vector a1 = hvx_fold_or(
            (base + 2u < nv) ? Q6_V_vand_QV(Q6_Q_vcmp_eq_VwVw(kvecs[base + 2u], v_thr), v_bit) : v_zero,
            (base + 3u < nv) ? Q6_V_vand_QV(Q6_Q_vcmp_eq_VwVw(kvecs[base + 3u], v_thr), v_bit) : v_zero);
        HVX_Vector b0 = hvx_fold_or(a0, a1);
        HVX_Vector a2 = hvx_fold_or(
            (base + 4u < nv) ? Q6_V_vand_QV(Q6_Q_vcmp_eq_VwVw(kvecs[base + 4u], v_thr), v_bit) : v_zero,
            (base + 5u < nv) ? Q6_V_vand_QV(Q6_Q_vcmp_eq_VwVw(kvecs[base + 5u], v_thr), v_bit) : v_zero);
        HVX_Vector a3 = hvx_fold_or(
            (base + 6u < nv) ? Q6_V_vand_QV(Q6_Q_vcmp_eq_VwVw(kvecs[base + 6u], v_thr), v_bit) : v_zero,
            (base + 7u < nv) ? Q6_V_vand_QV(Q6_Q_vcmp_eq_VwVw(kvecs[base + 7u], v_thr), v_bit) : v_zero);
        HVX_Vector b1 = hvx_fold_or(a2, a3);
        c[q] = hvx_fold_or(b0, b1);
    }
    return hvx_fold_or(hvx_fold_or(c[0], c[1]), hvx_fold_or(c[2], c[3]));
}

// L1D-staged 128-byte HVX emitter for top_k_hvx_threshold_keys_desc:
// eliminates per-index scalar stores to uncached HW VTCM (~15-20x faster emission).
typedef struct {
    int32_t * dst_base;
    uint32_t  emitted;
    uint32_t  buf_cnt;
    bool      aligned;
    union {
        HVX_Vector v;
        int32_t    i32[32];
    } buf __attribute__((aligned(VLEN)));
} top_k_vtcm_emit_t;

static inline void top_k_emit_init(top_k_vtcm_emit_t * em, int32_t * dst) {
    em->dst_base = dst;
    em->emitted  = 0u;
    em->buf_cnt  = 0u;
    em->aligned  = (((uintptr_t) dst & 127u) == 0u);
}

static inline void top_k_emit_flush_full(top_k_vtcm_emit_t * em) {
    int32_t *        out = em->dst_base + em->emitted;
    const HVX_Vector v   = em->buf.v;
    if (em->aligned) {
        *(HVX_Vector *) out = v;
    } else {
        *(HVX_UVector *) out = v;
    }
    em->emitted += 32u;
    em->buf_cnt  = 0u;
}

static inline void top_k_emit_push(top_k_vtcm_emit_t * em, int32_t val) {
    em->buf.i32[em->buf_cnt++] = val;
    if (em->buf_cnt == 32u) {
        top_k_emit_flush_full(em);
    }
}

static inline void top_k_emit_flush_tail(top_k_vtcm_emit_t * em) {
    if (em->buf_cnt > 0u) {
        int32_t *        out = em->dst_base + em->emitted;
        const HVX_Vector v   = em->buf.v;
        const uint32_t   nb  = em->buf_cnt * (uint32_t) sizeof(int32_t);
        if (em->aligned) {
            hvx_vec_store_a((void *) out, nb, v);
        } else {
            hvx_vec_store_u((void *) out, nb, v);
        }
        em->emitted += em->buf_cnt;
        em->buf_cnt  = 0u;
    }
}

static inline uint32_t top_k_emit_count(const top_k_vtcm_emit_t * em) {
    return em->emitted + em->buf_cnt;
}

// Decoupled 64-bit hardware loop0 emitter into L1D staging buffer: skips zero masks in O(1),
// fast-paths dense all-1 64-element blocks and no-flush sub-32 masks, and flushes 128-byte HVX vectors to VTCM.
static inline void top_k_emit_mask64(top_k_vtcm_emit_t * em, uint64_t m64, uint32_t base) {
    if (m64 == 0ull) {
        return;
    }
    if (m64 == ~0ull) {
        for (uint32_t i = 0u; i < 64u; ++i) {
            top_k_emit_push(em, (int32_t) (base + i));
        }
        return;
    }
    const uint32_t pc  = (uint32_t) __builtin_popcountll(m64);
    const uint32_t cnt = em->buf_cnt;
    if (cnt + pc < 32u) {
        int32_t * restrict dst = em->buf.i32 + cnt;
        for (uint32_t t = 0u; t < pc; ++t) {
            const uint32_t l = (uint32_t) __builtin_ctzll(m64);
            m64 &= m64 - 1ull;
            dst[t] = (int32_t) (base + l);
        }
        em->buf_cnt = cnt + pc;
        return;
    }
    for (uint32_t t = 0u; t < pc; ++t) {
        const uint32_t l = (uint32_t) __builtin_ctzll(m64);
        m64 &= m64 - 1ull;
        top_k_emit_push(em, (int32_t) (base + l));
    }
}

static __attribute__((noinline)) void top_k_f32_to_key_u32_buf(
        float * restrict values, uint16_t * restrict keys16_opt, uint32_t n,
        uint32_t * out_min_key, uint32_t * out_max_key) {
    uint32_t * restrict keys = (uint32_t *) values;
    const uint32_t n_full = n >> 5;
    const uint32_t n_rem  = n & 31u;

    const HVX_Vector v_abs_mask = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector v_inf_bits = Q6_V_vsplat_R(0x7f800000);
    const HVX_Vector v_signbit  = Q6_V_vsplat_R((int32_t) 0x80000000u);
    const HVX_Vector v_zero     = Q6_V_vzero();
    const HVX_Vector v_one      = Q6_V_vsplat_R(1);

    HVX_Vector v_max = Q6_V_vzero();
    HVX_Vector v_min = Q6_V_vsplat_R((int32_t) 0xffffffffu);

    HVX_Vector * restrict kvecs   = (HVX_Vector *) keys;
    HVX_Vector * restrict k16vecs = (HVX_Vector *) keys16_opt;

    if (k16vecs != NULL) {
        const uint32_t n_pairs = n_full >> 1;
        for (uint32_t p = 0; p < n_pairs; ++p) {
            const uint32_t j = p << 1;
            HVX_Vector v0 = kvecs[j];
            v0 = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(v0, v_signbit), v_zero, v0);
            HVX_VectorPred q_nan0 = Q6_Q_vcmp_gt_VuwVuw(Q6_V_vand_VV(v0, v_abs_mask), v_inf_bits);
            HVX_Vector kvec0 = Q6_V_vmux_QVV(q_nan0, v_one, Q6_V_vxor_VV(v0, Q6_V_vor_VV(Q6_Vw_vasr_VwR(v0, 31), v_signbit)));
            kvecs[j] = kvec0;

            HVX_Vector v1 = kvecs[j + 1u];
            v1 = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(v1, v_signbit), v_zero, v1);
            HVX_VectorPred q_nan1 = Q6_Q_vcmp_gt_VuwVuw(Q6_V_vand_VV(v1, v_abs_mask), v_inf_bits);
            HVX_Vector kvec1 = Q6_V_vmux_QVV(q_nan1, v_one, Q6_V_vxor_VV(v1, Q6_V_vor_VV(Q6_Vw_vasr_VwR(v1, 31), v_signbit)));
            kvecs[j + 1u] = kvec1;

            // Pack upper 16 bits of (kvec0, kvec1) into one 64-lane uint16 vector for 2x-wider binary search.
            k16vecs[p] = Q6_Vh_vpacko_VwVw(kvec1, kvec0);

            v_max = hvx_vmax_uw(v_max, hvx_vmax_uw(kvec0, kvec1));
            v_min = hvx_vmin_uw(v_min, hvx_vmin_uw(kvec0, kvec1));
        }
        if (n_full & 1u) {
            const uint32_t j = n_full - 1u;
            HVX_Vector v = kvecs[j];
            v = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(v, v_signbit), v_zero, v);
            HVX_VectorPred q_nan = Q6_Q_vcmp_gt_VuwVuw(Q6_V_vand_VV(v, v_abs_mask), v_inf_bits);
            HVX_Vector kvec = Q6_V_vmux_QVV(q_nan, v_one, Q6_V_vxor_VV(v, Q6_V_vor_VV(Q6_Vw_vasr_VwR(v, 31), v_signbit)));
            kvecs[j] = kvec;
            v_max = hvx_vmax_uw(v_max, kvec);
            v_min = hvx_vmin_uw(v_min, kvec);
        }
    } else {
        for (uint32_t j = 0; j < n_full; ++j) {
            HVX_Vector v = kvecs[j];
            // Canonicalize -0.0f -> +0.0f so -0.0f and +0.0f tie strictly by smallest index.
            v = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(v, v_signbit), v_zero, v);
            // Map NaN -> key 1u (strictly below key(-INF) = 0x007fffff, strictly above pad sentinel 0u).
            HVX_Vector v_abs = Q6_V_vand_VV(v, v_abs_mask);
            HVX_VectorPred q_nan = Q6_Q_vcmp_gt_VuwVuw(v_abs, v_inf_bits);
            HVX_Vector v_mask = Q6_V_vor_VV(Q6_Vw_vasr_VwR(v, 31), v_signbit);
            HVX_Vector kvec = Q6_V_vmux_QVV(q_nan, v_one, Q6_V_vxor_VV(v, v_mask));
            kvecs[j] = kvec;
            v_max = hvx_vmax_uw(v_max, kvec);
            v_min = hvx_vmin_uw(v_min, kvec);
        }
    }

    v_max = hvx_vmax_uw(v_max, Q6_V_vror_VR(v_max, 64));
    v_max = hvx_vmax_uw(v_max, Q6_V_vror_VR(v_max, 32));
    v_max = hvx_vmax_uw(v_max, Q6_V_vror_VR(v_max, 16));
    v_max = hvx_vmax_uw(v_max, Q6_V_vror_VR(v_max, 8));
    v_max = hvx_vmax_uw(v_max, Q6_V_vror_VR(v_max, 4));
    uint32_t max_key = (uint32_t) Q6_R_vextract_VR(v_max, 0);

    v_min = hvx_vmin_uw(v_min, Q6_V_vror_VR(v_min, 64));
    v_min = hvx_vmin_uw(v_min, Q6_V_vror_VR(v_min, 32));
    v_min = hvx_vmin_uw(v_min, Q6_V_vror_VR(v_min, 16));
    v_min = hvx_vmin_uw(v_min, Q6_V_vror_VR(v_min, 8));
    v_min = hvx_vmin_uw(v_min, Q6_V_vror_VR(v_min, 4));
    uint32_t min_key = (uint32_t) Q6_R_vextract_VR(v_min, 0);

    if (n_rem > 0) {
        const uint32_t base = n_full << 5;
        for (uint32_t i = 0; i < n_rem; ++i) {
            uint32_t u = keys[base + i];
            uint32_t ku;
            if ((u & 0x7fffffffu) > 0x7f800000u) {
                ku = 1u;
            } else {
                if (u == 0x80000000u) {
                    u = 0u;
                }
                uint32_t mask = (uint32_t) ((int32_t) u >> 31) | 0x80000000u;
                ku = u ^ mask;
            }
            keys[base + i] = ku;
            if (ku > max_key) max_key = ku;
            if (ku < min_key) min_key = ku;
        }
        // Zero-pad tail lanes up to 32-element boundary (0 < 1u = key(NaN) < 0x007fffff = key(-INF))
        for (uint32_t i = n_rem; i < 32u; ++i) {
            keys[base + i] = 0u;
        }
    }

    if (k16vecs != NULL) {
        if (n_full & 1u) {
            k16vecs[n_full >> 1] = Q6_Vh_vpacko_VwVw((n_rem > 0u) ? kvecs[n_full] : v_zero, kvecs[n_full - 1u]);
        } else if (n_rem > 0u) {
            k16vecs[n_full >> 1] = Q6_Vh_vpacko_VwVw(v_zero, kvecs[n_full]);
        }
    }

    *out_min_key = min_key;
    *out_max_key = max_key;
}

// Single noinline 2-bit (4-way, 3-threshold) pure-HVX search helper:
// keeps v_one/v_one16/v_zero live in registers across all iterations with 0 caller spills
// and 0 per-iteration call overhead.
static __attribute__((noinline)) void top_k_search_2bit_ni(
        const HVX_Vector * restrict kvecs,
        const HVX_Vector * restrict k16vecs,
        uint32_t n, uint32_t n_vecs, uint32_t n_vecs16,
        uint32_t k, uint32_t min_key, uint32_t max_key,
        uint32_t bracket_max,
        uint32_t * out_thr, uint32_t * out_hi, int * out_stop_bit, bool * out_exact) {
    const uint32_t diff = max_key ^ min_key;
    const int top_bit = 31 - __builtin_clz(diff);
    uint32_t thr = (top_bit == 31) ? 0u : (min_key & ~((1u << (top_bit + 1)) - 1u));
    uint32_t hi  = (top_bit == 31) ? 0xffffffffu : (thr | ((1u << (top_bit + 1)) - 1u));
    uint32_t cnt_ge_lo = n;
    uint32_t cnt_gt_hi = 0u;
    int      stop_bit  = -1;
    bool     exact_match = false;

    const HVX_Vector v_one   = Q6_V_vsplat_R(1);
    const HVX_Vector v_one16 = Q6_Vh_vsplat_R(1);
    const HVX_Vector v_zero  = Q6_V_vzero();

    for (int bit = top_bit; bit >= 0; ) {
        const int width = (bit >= 17 || (bit >= 1 && bit < 16)) ? 2 : 1;
        const int lo_bit = bit - (width - 1);
        const uint32_t thr_base = thr;

        if (width == 1) {
            const uint32_t cand = thr_base | (1u << lo_bit);
            if (cand > max_key) {
                hi        = cand - 1u;
                cnt_gt_hi = 0u;
                bit -= 1;
                continue;
            }
            if (cand <= min_key) {
                thr       = cand;
                cnt_ge_lo = n;
                if (lo_bit > 0 && thr > 0u && cnt_gt_hi > 0u && (cnt_ge_lo - cnt_gt_hi) <= bracket_max) {
                    stop_bit = lo_bit;
                    break;
                }
                bit -= 1;
                continue;
            }
            uint32_t cnt;
            if (lo_bit >= 16 && k16vecs != NULL) {
                const HVX_Vector v_cm1 = Q6_Vh_vsplat_R((int16_t) ((cand >> 16) - 1u));
                HVX_Vector v_cnt0 = v_zero, v_cnt1 = v_zero, v_cnt2 = v_zero, v_cnt3 = v_zero;
                uint32_t j = 0u;
                for (; j + 3u < n_vecs16; j += 4u) {
                    v_cnt0 = Q6_Vh_vadd_VhVh(v_cnt0, Q6_V_vand_QV(Q6_Q_vcmp_gt_VuhVuh(k16vecs[j],      v_cm1), v_one16));
                    v_cnt1 = Q6_Vh_vadd_VhVh(v_cnt1, Q6_V_vand_QV(Q6_Q_vcmp_gt_VuhVuh(k16vecs[j + 1u], v_cm1), v_one16));
                    v_cnt2 = Q6_Vh_vadd_VhVh(v_cnt2, Q6_V_vand_QV(Q6_Q_vcmp_gt_VuhVuh(k16vecs[j + 2u], v_cm1), v_one16));
                    v_cnt3 = Q6_Vh_vadd_VhVh(v_cnt3, Q6_V_vand_QV(Q6_Q_vcmp_gt_VuhVuh(k16vecs[j + 3u], v_cm1), v_one16));
                }
                for (; j < n_vecs16; ++j) {
                    v_cnt0 = Q6_Vh_vadd_VhVh(v_cnt0, Q6_V_vand_QV(Q6_Q_vcmp_gt_VuhVuh(k16vecs[j], v_cm1), v_one16));
                }
                cnt = hvx_hsum_u16(Q6_Vh_vadd_VhVh(Q6_Vh_vadd_VhVh(v_cnt0, v_cnt1), Q6_Vh_vadd_VhVh(v_cnt2, v_cnt3)));
            } else {
                const HVX_Vector v_cm1 = Q6_V_vsplat_R((int32_t) (cand - 1u));
                HVX_Vector v_cnt0 = v_zero, v_cnt1 = v_zero, v_cnt2 = v_zero, v_cnt3 = v_zero;
                uint32_t j = 0u;
                for (; j + 3u < n_vecs; j += 4u) {
                    v_cnt0 = Q6_Vw_vadd_VwVw(v_cnt0, Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kvecs[j],      v_cm1), v_one));
                    v_cnt1 = Q6_Vw_vadd_VwVw(v_cnt1, Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kvecs[j + 1u], v_cm1), v_one));
                    v_cnt2 = Q6_Vw_vadd_VwVw(v_cnt2, Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kvecs[j + 2u], v_cm1), v_one));
                    v_cnt3 = Q6_Vw_vadd_VwVw(v_cnt3, Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kvecs[j + 3u], v_cm1), v_one));
                }
                for (; j < n_vecs; ++j) {
                    v_cnt0 = Q6_Vw_vadd_VwVw(v_cnt0, Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kvecs[j], v_cm1), v_one));
                }
                cnt = hvx_hsum_u32(Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(v_cnt0, v_cnt1), Q6_Vw_vadd_VwVw(v_cnt2, v_cnt3)));
            }
            if (cnt >= k) {
                thr       = cand;
                cnt_ge_lo = cnt;
                if (cnt == k) {
                    exact_match = true;
                    break;
                }
            } else {
                hi        = cand - 1u;
                cnt_gt_hi = cnt;
            }
        } else {
            const uint32_t t1 = thr_base | (1u << lo_bit);
            const uint32_t t2 = thr_base | (2u << lo_bit);
            const uint32_t t3 = thr_base | (3u << lo_bit);
            const bool r1 = (t1 > min_key && t1 <= max_key);
            const bool r2 = (t2 > min_key && t2 <= max_key);
            const bool r3 = (t3 > min_key && t3 <= max_key);
            const int  nr = (int) r1 + (int) r2 + (int) r3;
            uint32_t c1, c2, c3;
            if (nr == 0) {
                c1 = (t1 <= min_key) ? n : 0u;
                c2 = (t2 <= min_key) ? n : 0u;
                c3 = (t3 <= min_key) ? n : 0u;
            } else if (nr == 1) {
                const uint32_t cand = r1 ? t1 : (r2 ? t2 : t3);
                uint32_t cv;
                if (lo_bit >= 16 && k16vecs != NULL) {
                    const HVX_Vector v_cm1 = Q6_Vh_vsplat_R((int16_t) ((cand >> 16) - 1u));
                    HVX_Vector v_cnt0 = v_zero, v_cnt1 = v_zero;
                    uint32_t j = 0u;
                    for (; j + 1u < n_vecs16; j += 2u) {
                        v_cnt0 = Q6_Vh_vadd_VhVh(v_cnt0, Q6_V_vand_QV(Q6_Q_vcmp_gt_VuhVuh(k16vecs[j],      v_cm1), v_one16));
                        v_cnt1 = Q6_Vh_vadd_VhVh(v_cnt1, Q6_V_vand_QV(Q6_Q_vcmp_gt_VuhVuh(k16vecs[j + 1u], v_cm1), v_one16));
                    }
                    if (j < n_vecs16) {
                        v_cnt0 = Q6_Vh_vadd_VhVh(v_cnt0, Q6_V_vand_QV(Q6_Q_vcmp_gt_VuhVuh(k16vecs[j], v_cm1), v_one16));
                    }
                    cv = hvx_hsum_u16(Q6_Vh_vadd_VhVh(v_cnt0, v_cnt1));
                } else {
                    const HVX_Vector v_cm1 = Q6_V_vsplat_R((int32_t) (cand - 1u));
                    HVX_Vector v_cnt0 = v_zero, v_cnt1 = v_zero;
                    uint32_t j = 0u;
                    for (; j + 1u < n_vecs; j += 2u) {
                        v_cnt0 = Q6_Vw_vadd_VwVw(v_cnt0, Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kvecs[j],      v_cm1), v_one));
                        v_cnt1 = Q6_Vw_vadd_VwVw(v_cnt1, Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kvecs[j + 1u], v_cm1), v_one));
                    }
                    if (j < n_vecs) {
                        v_cnt0 = Q6_Vw_vadd_VwVw(v_cnt0, Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kvecs[j], v_cm1), v_one));
                    }
                    cv = hvx_hsum_u32(Q6_Vw_vadd_VwVw(v_cnt0, v_cnt1));
                }
                c1 = r1 ? cv : ((t1 <= min_key) ? n : 0u);
                c2 = r2 ? cv : ((t2 <= min_key) ? n : 0u);
                c3 = r3 ? cv : ((t3 <= min_key) ? n : 0u);
            } else if (lo_bit >= 16 && k16vecs != NULL) {
                const HVX_Vector vt1 = Q6_Vh_vsplat_R((int16_t) ((t1 >> 16) - 1u));
                const HVX_Vector vt2 = Q6_Vh_vsplat_R((int16_t) ((t2 >> 16) - 1u));
                const HVX_Vector vt3 = Q6_Vh_vsplat_R((int16_t) ((t3 >> 16) - 1u));
                HVX_Vector vc1 = v_zero, vc2 = v_zero, vc3 = v_zero;
                for (uint32_t j = 0u; j < n_vecs16; ++j) {
                    const HVX_Vector x = k16vecs[j];
                    vc1 = Q6_Vh_vadd_VhVh(vc1, Q6_V_vand_QV(Q6_Q_vcmp_gt_VuhVuh(x, vt1), v_one16));
                    vc2 = Q6_Vh_vadd_VhVh(vc2, Q6_V_vand_QV(Q6_Q_vcmp_gt_VuhVuh(x, vt2), v_one16));
                    vc3 = Q6_Vh_vadd_VhVh(vc3, Q6_V_vand_QV(Q6_Q_vcmp_gt_VuhVuh(x, vt3), v_one16));
                }
                c1 = (t1 <= min_key) ? n : ((t1 > max_key) ? 0u : hvx_hsum_u16(vc1));
                c2 = (t2 <= min_key) ? n : ((t2 > max_key) ? 0u : hvx_hsum_u16(vc2));
                c3 = (t3 <= min_key) ? n : ((t3 > max_key) ? 0u : hvx_hsum_u16(vc3));
            } else {
                const HVX_Vector vt1 = Q6_V_vsplat_R((int32_t) (t1 - 1u));
                const HVX_Vector vt2 = Q6_V_vsplat_R((int32_t) (t2 - 1u));
                const HVX_Vector vt3 = Q6_V_vsplat_R((int32_t) (t3 - 1u));
                HVX_Vector vc1 = v_zero, vc2 = v_zero, vc3 = v_zero;
                for (uint32_t j = 0u; j < n_vecs; ++j) {
                    const HVX_Vector x = kvecs[j];
                    vc1 = Q6_Vw_vadd_VwVw(vc1, Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(x, vt1), v_one));
                    vc2 = Q6_Vw_vadd_VwVw(vc2, Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(x, vt2), v_one));
                    vc3 = Q6_Vw_vadd_VwVw(vc3, Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(x, vt3), v_one));
                }
                c1 = (t1 <= min_key) ? n : ((t1 > max_key) ? 0u : hvx_hsum_u32(vc1));
                c2 = (t2 <= min_key) ? n : ((t2 > max_key) ? 0u : hvx_hsum_u32(vc2));
                c3 = (t3 <= min_key) ? n : ((t3 > max_key) ? 0u : hvx_hsum_u32(vc3));
            }

            if (c3 >= k) {
                thr = t3; cnt_ge_lo = c3;
                if (c3 == k) { exact_match = true; break; }
            } else if (c2 >= k) {
                thr = t2; cnt_ge_lo = c2; hi = t3 - 1u; cnt_gt_hi = c3;
                if (c2 == k) { exact_match = true; break; }
            } else if (c1 >= k) {
                thr = t1; cnt_ge_lo = c1; hi = t2 - 1u; cnt_gt_hi = c2;
                if (c1 == k) { exact_match = true; break; }
            } else {
                hi = t1 - 1u; cnt_gt_hi = c1;
            }
        }
        if (lo_bit > 0 && thr > 0u && cnt_gt_hi > 0u && (cnt_ge_lo - cnt_gt_hi) <= bracket_max) {
            stop_bit = lo_bit;
            break;
        }
        bit -= width;
    }

    *out_thr      = thr;
    *out_hi       = hi;
    *out_stop_bit = stop_bit;
    *out_exact    = exact_match;
}

static __attribute__((noinline)) void top_k_hvx_threshold_keys_desc(
        uint32_t * restrict keys, int32_t * restrict indices,
        const uint16_t * restrict keys16_opt,
        uint32_t n, uint32_t k,
        uint32_t min_key, uint32_t max_key) {
    if (k == 0u) {
        return;
    }
    if (k >= n) {
        init_indices_ramp(indices, n, 0);
        return;
    }

    const uint32_t n_rem    = n & 31u;
    const uint32_t n_vecs   = (n + 31u) >> 5;
    const uint32_t n_vecs16 = (n_vecs + 1u) >> 1;
    const HVX_Vector * restrict kvecs   = (const HVX_Vector *) keys;
    // Guard uint16 accumulator overflow (max n_vecs16 / 4 < 65535 -> n <= 4M safely).
    const HVX_Vector * restrict k16vecs = (keys16_opt != NULL && n <= 4000000u) ? (const HVX_Vector *) keys16_opt : NULL;

    const uint32_t diff = max_key ^ min_key;
    if (diff == 0u) {
        init_indices_ramp(indices, k, 0);
        return;
    }

    // 2-bit (4-way, 3-threshold) HVX search with:
    //  1) O(1) out-of-range skip when cand > max_key (cnt == 0) or cand <= min_key (cnt == n),
    //  2) 2x-wider 64-lane uint16 search for bit >= 16 when keys16_opt is provided,
    //  3) exact bracket early-exit once (cnt_ge_lo - cnt_gt_hi) <= 32 elements.
    enum { TOP_K_BRACKET_MAX = 32, TOP_K_CHUNK_VECS = 64 };
    uint32_t thr = 0u;
    uint32_t hi  = 0xffffffffu;
    int      stop_bit  = -1;
    const uint32_t   tail_mask = (n_rem > 0u) ? ((1u << n_rem) - 1u) : 0xffffffffu;
    bool exact_match = false;
    top_k_search_2bit_ni(kvecs, k16vecs, n, n_vecs, n_vecs16, k, min_key, max_key,
                         TOP_K_BRACKET_MAX, &thr, &hi, &stop_bit, &exact_match);

    // Decoupled chunked (64-vector = 2048-elem) mask-tree + 64-bit hardware loop0 emission
    // via 128B L1D staging buffer (zero scalar VTCM stores; stack strictly < 0xf80 for any N).
    uint32_t __attribute__((aligned(VLEN))) m0_buf[TOP_K_CHUNK_VECS];
    uint32_t __attribute__((aligned(VLEN))) m1_buf[TOP_K_CHUNK_VECS];
    top_k_vtcm_emit_t em;
    top_k_emit_init(&em, indices);

    if (stop_bit >= 0) {
        const uintptr_t k16_lo = (uintptr_t) k16vecs;
        const uintptr_t k16_hi = k16_lo + (size_t) n_vecs16 * sizeof(HVX_Vector);
        const uintptr_t idx_lo = (uintptr_t) indices;
        const uintptr_t idx_hi = idx_lo + (size_t) k * sizeof(int32_t);
        const bool k16_same_base = (k16vecs != NULL) && (k16_lo == idx_lo);
        const bool k16_partial_overlap = (k16vecs != NULL) && !k16_same_base && (k16_lo < idx_hi) && (idx_lo < k16_hi);
        const bool use_k16_stop = k16vecs != NULL && !k16_partial_overlap && stop_bit >= 16 &&
                                  (thr & 0xffffu) == 0u && (hi & 0xffffu) == 0xffffu && (n_vecs & 1u) == 0u;
        const uint32_t lo16_m1 = (thr >> 16) - 1u;
        const uint32_t hi16    = (hi >> 16);
        uint32_t br_keys[TOP_K_BRACKET_MAX];
        int32_t  br_idxs[TOP_K_BRACKET_MAX];
        union {
            HVX_Vector v[2];
            uint32_t   u32[64];
        } k64_buf __attribute__((aligned(VLEN)));
        uint32_t n_br = 0u;

        for (uint32_t j0 = 0; j0 < n_vecs; j0 += TOP_K_CHUNK_VECS) {
            const uint32_t nv = MIN((uint32_t) TOP_K_CHUNK_VECS, n_vecs - j0);
            // When k16vecs aliases indices in-place, each emitted int32 writes 4 B while k16vecs
            // reads 2 B/elem, so chunk j0 is safe iff emitted_count <= j0 * 16 (4*emitted <= 64*j0).
            const bool chunk_use_k16 = use_k16_stop && (!k16_same_base || top_k_emit_count(&em) <= (j0 * 16u));
            uint32_t b = 0u;
            if (chunk_use_k16) {
#ifdef TOPK_TEST_TRACK_K16_STOP
                g_topk_k16_stop_chunks++;
#endif
                for (; b + 32u <= nv; b += 32u) {
                    HVX_Vector vge, vab;
                    hvx_gt_masks16_pair_full_ni(k16vecs + ((j0 + b) >> 1), lo16_m1, hi16, &vge, &vab);
                    *(HVX_Vector *) (m0_buf + b) = vge;
                    *(HVX_Vector *) (m1_buf + b) = vab;
                }
            } else {
                const HVX_Vector v_lo_m1 = Q6_V_vsplat_R((int32_t) (thr - 1u));
                const HVX_Vector v_hi    = Q6_V_vsplat_R((int32_t) hi);
                const HVX_Vector v_bit   = *(const HVX_Vector *) argsort_bit_lut;
                for (; b + 32u <= nv; b += 32u) {
                    HVX_Vector vge, vab;
                    hvx_gt_masks32_pair_full(kvecs + j0 + b, v_lo_m1, v_hi, v_bit, &vge, &vab);
                    *(HVX_Vector *) (m0_buf + b) = vge;
                    *(HVX_Vector *) (m1_buf + b) = vab;
                }
            }
            if (b < nv) {
                const HVX_Vector v_lo_m1 = Q6_V_vsplat_R((int32_t) (thr - 1u));
                const HVX_Vector v_hi    = Q6_V_vsplat_R((int32_t) hi);
                const HVX_Vector v_bit   = *(const HVX_Vector *) argsort_bit_lut;
                const uint32_t rem = nv - b;
                *(HVX_Vector *) (m0_buf + b) = hvx_gt_masks32_tail(kvecs + j0 + b, rem, v_lo_m1, v_bit);
                *(HVX_Vector *) (m1_buf + b) = hvx_gt_masks32_tail(kvecs + j0 + b, rem, v_hi,    v_bit);
            }
            if (j0 + nv == n_vecs) {
                m0_buf[nv - 1u] &= tail_mask;
                m1_buf[nv - 1u] &= tail_mask;
            }
            if (nv & 1u) {
                m0_buf[nv] = 0u;
                m1_buf[nv] = 0u;
            }
            for (uint32_t v = 0u; v < nv; v += 2u) {
                const uint64_t m_ge64 = ((uint64_t) m0_buf[v + 1u] << 32) | (uint64_t) m0_buf[v];
                if (m_ge64 == 0ull) {
                    continue;
                }
                const uint32_t base   = (j0 + v) << 5;
                const uint64_t m_ab64 = ((uint64_t) m1_buf[v + 1u] << 32) | (uint64_t) m1_buf[v];
                uint64_t       m_br64 = m_ge64 ^ m_ab64;
                top_k_emit_mask64(&em, m_ab64, base);
                if (__builtin_expect(m_br64 != 0ull, 0)) {
                    if (m_br64 & 0xffffffffull) {
                        k64_buf.v[0] = kvecs[j0 + v];
                    }
                    if ((m_br64 >> 32) != 0ull) {
                        k64_buf.v[1] = kvecs[j0 + v + 1u];
                    }
                    while (m_br64 != 0ull) {
                        const uint32_t l = (uint32_t) __builtin_ctzll(m_br64);
                        m_br64 &= m_br64 - 1ull;
                        if (__builtin_expect(n_br < TOP_K_BRACKET_MAX, 1)) {
                            br_keys[n_br] = k64_buf.u32[l];
                            br_idxs[n_br] = (int32_t) (base + l);
                            n_br++;
                        }
                    }
                }
            }
        }

        uint32_t out = top_k_emit_count(&em);
        const uint32_t rem_k = k - out;
        for (int b2 = stop_bit - 1; b2 >= 0; --b2) {
            const uint32_t cand = thr | (1u << b2);
            uint32_t c = 0u;
            for (uint32_t i = 0; i < n_br; ++i) {
                c += (br_keys[i] >= cand) ? 1u : 0u;
            }
            if (c >= rem_k) {
                thr = cand;
                if (c == rem_k) {
                    break;
                }
            }
        }
        for (uint32_t i = 0; i < n_br; ++i) {
            if (br_keys[i] > thr) {
                top_k_emit_push(&em, br_idxs[i]);
                out++;
            }
        }
        for (uint32_t i = 0; i < n_br && out < k; ++i) {
            if (br_keys[i] == thr) {
                top_k_emit_push(&em, br_idxs[i]);
                out++;
            }
        }
        top_k_emit_flush_tail(&em);
        return;
    }

    const HVX_Vector v_bit = *(const HVX_Vector *) argsort_bit_lut;
    if (exact_match) {
        if (thr == 0u) {
            init_indices_ramp(indices, k, 0);
            return;
        }
        const HVX_Vector v_tm1 = Q6_V_vsplat_R((int32_t) (thr - 1u));
        for (uint32_t j0 = 0; j0 < n_vecs; j0 += TOP_K_CHUNK_VECS) {
            const uint32_t nv = MIN((uint32_t) TOP_K_CHUNK_VECS, n_vecs - j0);
            uint32_t b = 0u;
            for (; b + 32u <= nv; b += 32u) {
                *(HVX_Vector *) (m0_buf + b) = hvx_gt_masks32_full(kvecs + j0 + b, v_tm1, v_bit);
            }
            if (b < nv) {
                *(HVX_Vector *) (m0_buf + b) = hvx_gt_masks32_tail(kvecs + j0 + b, nv - b, v_tm1, v_bit);
            }
            if (j0 + nv == n_vecs) {
                m0_buf[nv - 1u] &= tail_mask;
            }
            if (nv & 1u) {
                m0_buf[nv] = 0u;
            }
            for (uint32_t v = 0u; v < nv; v += 2u) {
                const uint64_t m64 = ((uint64_t) m0_buf[v + 1u] << 32) | (uint64_t) m0_buf[v];
                top_k_emit_mask64(&em, m64, (j0 + v) << 5);
            }
        }
        top_k_emit_flush_tail(&em);
        return;
    }

    const HVX_Vector v_thr = Q6_V_vsplat_R((int32_t) thr);
    int32_t  eq_buf[64];
    uint32_t eq_cnt = 0u;

    for (uint32_t j0 = 0; j0 < n_vecs; j0 += TOP_K_CHUNK_VECS) {
        const uint32_t nv = MIN((uint32_t) TOP_K_CHUNK_VECS, n_vecs - j0);
        uint32_t b = 0u;
        if (eq_cnt < 64u) {
            for (; b + 32u <= nv; b += 32u) {
                HVX_Vector vgt, veq;
                hvx_gt_eq_masks32_pair_full(kvecs + j0 + b, v_thr, v_bit, &vgt, &veq);
                *(HVX_Vector *) (m0_buf + b) = vgt;
                *(HVX_Vector *) (m1_buf + b) = veq;
            }
            if (b < nv) {
                const uint32_t rem = nv - b;
                *(HVX_Vector *) (m0_buf + b) = hvx_gt_masks32_tail(kvecs + j0 + b, rem, v_thr, v_bit);
                *(HVX_Vector *) (m1_buf + b) = hvx_eq_masks32_tail(kvecs + j0 + b, rem, v_thr, v_bit);
            }
            if (j0 + nv == n_vecs) {
                m0_buf[nv - 1u] &= tail_mask;
                m1_buf[nv - 1u] &= tail_mask;
            }
            if (nv & 1u) {
                m0_buf[nv] = 0u;
                m1_buf[nv] = 0u;
            }
            for (uint32_t v = 0u; v < nv; v += 2u) {
                const uint32_t base   = (j0 + v) << 5;
                const uint64_t m_gt64 = ((uint64_t) m0_buf[v + 1u] << 32) | (uint64_t) m0_buf[v];
                top_k_emit_mask64(&em, m_gt64, base);
                if (eq_cnt < 64u) {
                    uint64_t m_eq64 = ((uint64_t) m1_buf[v + 1u] << 32) | (uint64_t) m1_buf[v];
                    while (m_eq64 != 0ull && eq_cnt < 64u) {
                        const uint32_t l = (uint32_t) __builtin_ctzll(m_eq64);
                        m_eq64 &= m_eq64 - 1ull;
                        eq_buf[eq_cnt++] = (int32_t) (base + l);
                    }
                }
            }
        } else {
            for (; b + 32u <= nv; b += 32u) {
                *(HVX_Vector *) (m0_buf + b) = hvx_gt_masks32_full(kvecs + j0 + b, v_thr, v_bit);
            }
            if (b < nv) {
                *(HVX_Vector *) (m0_buf + b) = hvx_gt_masks32_tail(kvecs + j0 + b, nv - b, v_thr, v_bit);
            }
            if (j0 + nv == n_vecs) {
                m0_buf[nv - 1u] &= tail_mask;
            }
            if (nv & 1u) {
                m0_buf[nv] = 0u;
            }
            for (uint32_t v = 0u; v < nv; v += 2u) {
                const uint64_t m_gt64 = ((uint64_t) m0_buf[v + 1u] << 32) | (uint64_t) m0_buf[v];
                top_k_emit_mask64(&em, m_gt64, (j0 + v) << 5);
            }
        }
    }

    uint32_t out = top_k_emit_count(&em);
    if (out < k) {
        const uint32_t take = MIN(k - out, eq_cnt);
        for (uint32_t i = 0; i < take; ++i) {
            top_k_emit_push(&em, eq_buf[i]);
        }
        out += take;
    }

    if (out < k && eq_cnt == 64u) {
        const uint32_t resume_idx = (uint32_t) eq_buf[63] + 1u;
        const uint32_t j_start    = resume_idx >> 5;
        const uint32_t lane_start = resume_idx & 31u;
        for (uint32_t j0 = j_start; j0 < n_vecs && out < k; j0 += TOP_K_CHUNK_VECS) {
            const uint32_t nv = MIN((uint32_t) TOP_K_CHUNK_VECS, n_vecs - j0);
            for (uint32_t b = 0u; b < nv; b += 32u) {
                const uint32_t rem = MIN(32u, nv - b);
                *(HVX_Vector *) (m1_buf + b) = hvx_eq_masks32_tail(kvecs + j0 + b, rem, v_thr, v_bit);
            }
            if (j0 == j_start && lane_start > 0u) {
                m1_buf[0] &= (~0u << lane_start);
            }
            if (j0 + nv == n_vecs) {
                m1_buf[nv - 1u] &= tail_mask;
            }
            if (nv & 1u) {
                m1_buf[nv] = 0u;
            }
            for (uint32_t v = 0u; v < nv && out < k; v += 2u) {
                uint64_t m_eq64 = ((uint64_t) m1_buf[v + 1u] << 32) | (uint64_t) m1_buf[v];
                if (m_eq64 == 0ull) {
                    continue;
                }
                const uint32_t base = (j0 + v) << 5;
                const uint32_t pc   = (uint32_t) __builtin_popcountll(m_eq64);
                const uint32_t take = MIN(k - out, pc);
                for (uint32_t t = 0u; t < take; ++t) {
                    const uint32_t l = (uint32_t) __builtin_ctzll(m_eq64);
                    m_eq64 &= m_eq64 - 1ull;
                    top_k_emit_push(&em, (int32_t) (base + l));
                }
                out += take;
            }
        }
    }
    top_k_emit_flush_tail(&em);
}

static __attribute__((noinline)) void top_k_hvx_threshold_desc(
        float * restrict values, int32_t * restrict indices, uint32_t n, uint32_t k) {
    if (k == 0u) {
        return;
    }
    if (k >= n) {
        init_indices_ramp(indices, n, 0);
        return;
    }
    uint32_t min_key = 0u;
    uint32_t max_key = 0u;
    // Caller (compute_row_sort) allocates indices with >= chunk_elems * sizeof(int32_t) >= n_vecs16 * 128 B
    // (128-byte aligned), so we pack 16-bit upper keys into indices in-flight before emission overwrites it.
    // Self-guard on n >= 64 and 128-byte alignment so any future caller with a smaller/unaligned buffer
    // safely falls back to the 32-bit key scan path.
    uint16_t * keys16_scratch = (n >= 64u && ((uintptr_t) indices & 127u) == 0u) ? (uint16_t *) indices : NULL;
    top_k_f32_to_key_u32_buf(values, keys16_scratch, n, &min_key, &max_key);
    top_k_hvx_threshold_keys_desc((uint32_t *) values, indices, keys16_scratch, n, k, min_key, max_key);
}

static __attribute__((noinline)) void top_k_tiled_stage2_merge(
        uint32_t * restrict cand_keys,
        const int32_t * restrict cand_idxs,
        int32_t * restrict out_idxs,
        uint32_t total_cands,
        uint32_t k) {
    if (total_cands <= k) {
        for (uint32_t j = 0u; j < total_cands; ++j) {
            out_idxs[j] = cand_idxs[j];
        }
        return;
    }
    const uint32_t n_rem = total_cands & 31u;
    if (n_rem > 0u) {
        const uint32_t pad_end = total_cands + (32u - n_rem);
        for (uint32_t j = total_cands; j < pad_end; ++j) {
            cand_keys[j] = 0u;
        }
    }
    uint32_t min_key = cand_keys[0];
    uint32_t max_key = cand_keys[0];
    for (uint32_t j = 1u; j < total_cands; ++j) {
        const uint32_t ku = cand_keys[j];
        if (ku < min_key) min_key = ku;
        if (ku > max_key) max_key = ku;
    }
    top_k_hvx_threshold_keys_desc(cand_keys, out_idxs, NULL, total_cands, k, min_key, max_key);
    for (uint32_t j = 0u; j < k; ++j) {
        out_idxs[j] = cand_idxs[(uint32_t) out_idxs[j]];
    }
}

static inline HVX_Vector hvx_f32_to_sort_key_u32(
        HVX_Vector v,
        HVX_Vector v_abs_mask,
        HVX_Vector v_inf_bits,
        HVX_Vector v_signbit,
        HVX_Vector v_zero,
        HVX_Vector v_one) {
    // Canonicalize -0.0f -> +0.0f so -0.0f and +0.0f tie strictly by smallest index.
    v = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(v, v_signbit), v_zero, v);
    // Map NaN -> key 1u (strictly below key(-INF) = 0x007fffff, strictly above popped/pad sentinel 0u).
    const HVX_Vector v_abs = Q6_V_vand_VV(v, v_abs_mask);
    const HVX_VectorPred q_nan = Q6_Q_vcmp_gt_VuwVuw(v_abs, v_inf_bits);
    const HVX_Vector v_mask = Q6_V_vor_VV(Q6_Vw_vasr_VwR(v, 31), v_signbit);
    const HVX_Vector kvec   = Q6_V_vxor_VV(v, v_mask);
    return Q6_V_vmux_QVV(q_nan, v_one, kvec);
}

static inline HVX_Vector hvx_f32_to_sort_key_i32(
        HVX_Vector v,
        HVX_Vector v_abs_mask,
        HVX_Vector v_inf_bits,
        HVX_Vector v_signbit,
        HVX_Vector v_zero,
        HVX_Vector v_nan_key) {
    // Canonicalize -0.0f -> +0.0f so -0.0f and +0.0f tie strictly by smallest index.
    v = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(v, v_signbit), v_zero, v);
    // Order-preserving signed int32 key:
    // popped = INT32_MIN (0x80000000) < NaN (0x80000001) < -INF (0x807fffff) < ... < +0.0 (0) < ... < +INF (0x7f800000).
    // Signed int32 keys enable native 1-cycle Q6_Vw_vmax_VwVw on all HVX architectures.
    const HVX_Vector v_abs     = Q6_V_vand_VV(v, v_abs_mask);
    const HVX_VectorPred q_nan = Q6_Q_vcmp_gt_VuwVuw(v_abs, v_inf_bits);
    const HVX_Vector v_mask    = Q6_V_vand_VV(Q6_Vw_vasr_VwR(v, 31), v_abs_mask);
    const HVX_Vector kvec      = Q6_V_vxor_VV(v, v_mask);
    return Q6_V_vmux_QVV(q_nan, v_nan_key, kvec);
}

__attribute__((always_inline))
static inline void vec_cas_i32(HVX_Vector * X_val, HVX_Vector * X_idx, HVX_Vector * Y_val, HVX_Vector * Y_idx, bool asc) {
    HVX_VectorPred pred = asc ? Q6_Q_vcmp_gt_VwVw(*X_val, *Y_val)
                              : Q6_Q_vcmp_gt_VwVw(*Y_val, *X_val);
    HVX_Vector next_X_val = Q6_V_vmux_QVV(pred, *Y_val, *X_val);
    HVX_Vector next_Y_val = Q6_V_vmux_QVV(pred, *X_val, *Y_val);
    HVX_Vector next_X_idx = Q6_V_vmux_QVV(pred, *Y_idx, *X_idx);
    HVX_Vector next_Y_idx = Q6_V_vmux_QVV(pred, *X_idx, *Y_idx);
    *X_val = next_X_val;
    *Y_val = next_Y_val;
    *X_idx = next_X_idx;
    *Y_idx = next_Y_idx;
}

__attribute__((always_inline))
static inline void bitonic_cas_32_hoisted_stage_i32(
        HVX_Vector * V, HVX_Vector * I, int rot_l, HVX_VectorPred ml, HVX_VectorPred dir_mask) {
    const int rot_r = 128 - rot_l;
    HVX_Vector vp = (rot_l == 64) ? Q6_V_vror_VR(*V, 64)
                                  : Q6_V_vmux_QVV(ml, Q6_V_vror_VR(*V, rot_l), Q6_V_vror_VR(*V, rot_r));
    HVX_Vector ip = (rot_l == 64) ? Q6_V_vror_VR(*I, 64)
                                  : Q6_V_vmux_QVV(ml, Q6_V_vror_VR(*I, rot_l), Q6_V_vror_VR(*I, rot_r));
    HVX_VectorPred gt1  = Q6_Q_vcmp_gt_VwVw(*V, vp);
    HVX_VectorPred gt2  = Q6_Q_vcmp_gt_VwVw(vp, *V);
    HVX_VectorPred qasc = Q6_Q_or_QQ(Q6_Q_and_QQ(ml, gt1), Q6_Q_and_QQn(gt2, ml));
    HVX_VectorPred qsw  = Q6_Q_not_Q(Q6_Q_xor_QQ(dir_mask, qasc));
    *V = Q6_V_vmux_QVV(qsw, vp, *V);
    *I = Q6_V_vmux_QVV(qsw, ip, *I);
}

__attribute__((always_inline))
static inline void bitonic_cas_32_hoisted_uniform_i32(
        HVX_Vector * V, HVX_Vector * I, int rot_l, HVX_VectorPred ml, bool asc) {
    const int rot_r = 128 - rot_l;
    HVX_Vector vp = (rot_l == 64) ? Q6_V_vror_VR(*V, 64)
                                  : Q6_V_vmux_QVV(ml, Q6_V_vror_VR(*V, rot_l), Q6_V_vror_VR(*V, rot_r));
    HVX_Vector ip = (rot_l == 64) ? Q6_V_vror_VR(*I, 64)
                                  : Q6_V_vmux_QVV(ml, Q6_V_vror_VR(*I, rot_l), Q6_V_vror_VR(*I, rot_r));
    HVX_VectorPred gt1  = Q6_Q_vcmp_gt_VwVw(*V, vp);
    HVX_VectorPred gt2  = Q6_Q_vcmp_gt_VwVw(vp, *V);
    HVX_VectorPred qsw  = asc ? Q6_Q_or_QQ(Q6_Q_and_QQ(ml, gt1), Q6_Q_and_QQn(gt2, ml))
                              : Q6_Q_or_QQ(Q6_Q_and_QQ(ml, gt2), Q6_Q_and_QQn(gt1, ml));
    *V = Q6_V_vmux_QVV(qsw, vp, *V);
    *I = Q6_V_vmux_QVV(qsw, ip, *I);
}

// Register-fused intra-vector bitonic stages s=1..5 (15 passes inside 2 HVX registers).
// Kept noinline and unrolled for constant vror immediates (~1.6x faster on v85 than looped 0-spill form).
__attribute__((always_inline))
static inline HVX_VectorPred bitonic_mask_i32(HVX_Vector idx_vec, HVX_Vector zero_vec, int bit) {
    return Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(idx_vec, Q6_V_vsplat_R(1 << bit)), zero_vec);
}

static __attribute__((noinline)) void bitonic_sort_1vec_i32_fused(
        HVX_Vector * V_slot, HVX_Vector * I_slot, int v_base, bool asc) {
    const HVX_Vector zero_vec = Q6_V_vzero();
    const HVX_Vector idx_vec  = *(const HVX_Vector *) argsort_ramp_lut;
    HVX_Vector vv = *V_slot;
    HVX_Vector iv = Q6_Vw_vadd_VwVw(idx_vec, Q6_V_vsplat_R(v_base));
    // s = 1
    {
        const HVX_VectorPred dm = bitonic_mask_i32(idx_vec, zero_vec, 1);
        bitonic_cas_32_hoisted_stage_i32(&vv, &iv, 4, bitonic_mask_i32(idx_vec, zero_vec, 0), dm);
    }
    // s = 2
    {
        const HVX_VectorPred dm = bitonic_mask_i32(idx_vec, zero_vec, 2);
        bitonic_cas_32_hoisted_stage_i32(&vv, &iv, 8, bitonic_mask_i32(idx_vec, zero_vec, 1), dm);
        bitonic_cas_32_hoisted_stage_i32(&vv, &iv, 4, bitonic_mask_i32(idx_vec, zero_vec, 0), dm);
    }
    // s = 3
    {
        const HVX_VectorPred dm = bitonic_mask_i32(idx_vec, zero_vec, 3);
        bitonic_cas_32_hoisted_stage_i32(&vv, &iv, 16, bitonic_mask_i32(idx_vec, zero_vec, 2), dm);
        bitonic_cas_32_hoisted_stage_i32(&vv, &iv,  8, bitonic_mask_i32(idx_vec, zero_vec, 1), dm);
        bitonic_cas_32_hoisted_stage_i32(&vv, &iv,  4, bitonic_mask_i32(idx_vec, zero_vec, 0), dm);
    }
    // s = 4
    {
        const HVX_VectorPred dm = bitonic_mask_i32(idx_vec, zero_vec, 4);
        bitonic_cas_32_hoisted_stage_i32(&vv, &iv, 32, bitonic_mask_i32(idx_vec, zero_vec, 3), dm);
        bitonic_cas_32_hoisted_stage_i32(&vv, &iv, 16, bitonic_mask_i32(idx_vec, zero_vec, 2), dm);
        bitonic_cas_32_hoisted_stage_i32(&vv, &iv,  8, bitonic_mask_i32(idx_vec, zero_vec, 1), dm);
        bitonic_cas_32_hoisted_stage_i32(&vv, &iv,  4, bitonic_mask_i32(idx_vec, zero_vec, 0), dm);
    }
    // s = 5 (uniform direction across all 32 lanes of this vector)
    bitonic_cas_32_hoisted_uniform_i32(&vv, &iv, 64, bitonic_mask_i32(idx_vec, zero_vec, 4), asc);
    bitonic_cas_32_hoisted_uniform_i32(&vv, &iv, 32, bitonic_mask_i32(idx_vec, zero_vec, 3), asc);
    bitonic_cas_32_hoisted_uniform_i32(&vv, &iv, 16, bitonic_mask_i32(idx_vec, zero_vec, 2), asc);
    bitonic_cas_32_hoisted_uniform_i32(&vv, &iv,  8, bitonic_mask_i32(idx_vec, zero_vec, 1), asc);
    bitonic_cas_32_hoisted_uniform_i32(&vv, &iv,  4, bitonic_mask_i32(idx_vec, zero_vec, 0), asc);
    *V_slot = vv;
    *I_slot = iv;
}

static __attribute__((noinline)) void bitonic_merge_2vec_i32_fused(
        HVX_Vector * va_slot, HVX_Vector * ia_slot,
        HVX_Vector * vb_slot, HVX_Vector * ib_slot,
        bool asc) {
    const HVX_Vector zero_vec = Q6_V_vzero();
    const HVX_Vector idx_vec  = *(const HVX_Vector *) argsort_ramp_lut;
    HVX_Vector va = *va_slot, ia = *ia_slot;
    HVX_Vector vb = *vb_slot, ib = *ib_slot;
    vec_cas_i32(&va, &ia, &vb, &ib, asc);
    bitonic_cas_32_hoisted_uniform_i32(&va, &ia, 64, bitonic_mask_i32(idx_vec, zero_vec, 4), asc);
    bitonic_cas_32_hoisted_uniform_i32(&va, &ia, 32, bitonic_mask_i32(idx_vec, zero_vec, 3), asc);
    bitonic_cas_32_hoisted_uniform_i32(&va, &ia, 16, bitonic_mask_i32(idx_vec, zero_vec, 2), asc);
    bitonic_cas_32_hoisted_uniform_i32(&va, &ia,  8, bitonic_mask_i32(idx_vec, zero_vec, 1), asc);
    bitonic_cas_32_hoisted_uniform_i32(&va, &ia,  4, bitonic_mask_i32(idx_vec, zero_vec, 0), asc);
    *va_slot = va; *ia_slot = ia;
    bitonic_cas_32_hoisted_uniform_i32(&vb, &ib, 64, bitonic_mask_i32(idx_vec, zero_vec, 4), asc);
    bitonic_cas_32_hoisted_uniform_i32(&vb, &ib, 32, bitonic_mask_i32(idx_vec, zero_vec, 3), asc);
    bitonic_cas_32_hoisted_uniform_i32(&vb, &ib, 16, bitonic_mask_i32(idx_vec, zero_vec, 2), asc);
    bitonic_cas_32_hoisted_uniform_i32(&vb, &ib,  8, bitonic_mask_i32(idx_vec, zero_vec, 1), asc);
    bitonic_cas_32_hoisted_uniform_i32(&vb, &ib,  4, bitonic_mask_i32(idx_vec, zero_vec, 0), asc);
    *vb_slot = vb; *ib_slot = ib;
}

// In-place VTCM HVX bitonic sort over signed int32 monotonic keys (K in {1, 2, 4, 8, 16, 32}).
// Fuses all intra-vector stages (s=1..5 and stage_d=5..0) in HVX registers to cut VTCM round-trips ~2.6x.
// Keeping real keys strictly in [INT32_MIN + 1, INT32_MAX - 1] and padding with INT32_MIN (DESC)
// or INT32_MAX (ASC) guarantees padding indices never tie with or displace real -INF/+INF/NaN elements.
static __attribute__((noinline)) void bitonic_sort_i32_generic_hvx(
        uint8_t * values, uint8_t * indices, int K, bool asc_order) {
    HVX_Vector * restrict V = (HVX_Vector *) values;
    HVX_Vector * restrict I = (HVX_Vector *) indices;

    int M = 5;
    while ((1 << (M - 5)) < K) M++;

    // Fuse index init + all 15 intra-vector passes (s=1..5) in registers per vector.
    for (int v = 0; v < K; v++) {
        const bool asc = (M == 5) ? asc_order : ((v & 1) == 0);
        bitonic_sort_1vec_i32_fused(V + v, I + v, v * 32, asc);
    }

    for (int s = 6; s <= M; s++) {
        for (int stage_d = s - 1; stage_d >= 6; stage_d--) {
            const int v_dist = 1 << (stage_d - 5);
            for (int v1 = 0; v1 < K; v1++) {
                if ((v1 & v_dist) == 0) {
                    const int v2 = v1 + v_dist;
                    const bool asc = (s < M) ? ((((v1 * 32) >> s) & 1) == 0) : asc_order;
                    HVX_Vector va = V[v1], ia = I[v1];
                    HVX_Vector vb = V[v2], ib = I[v2];
                    vec_cas_i32(&va, &ia, &vb, &ib, asc);
                    V[v1] = va; I[v1] = ia;
                    V[v2] = vb; I[v2] = ib;
                }
            }
        }
        // Fuse stage_d = 5 with stage_d = 4..0 in registers on both vectors of each pair.
        for (int v1 = 0; v1 < K; v1 += 2) {
            const bool asc = (s < M) ? ((((v1 * 32) >> s) & 1) == 0) : asc_order;
            bitonic_merge_2vec_i32_fused(V + v1, I + v1, V + v1 + 1, I + v1 + 1, asc);
        }
    }
}

// Insert one (key, idx) into sorted int32 VTCM vectors V[0..n_vecs-1] (length = n_vecs * 32),
// returning the displaced element from the final lane in (*out_k, *out_i).
// Zero scalar VTCM loads; purely vectorized across lanes via vlalign(..., 4).
static __attribute__((noinline)) void hvx_sorted_insert_i32_vec(
        HVX_Vector * restrict V, HVX_Vector * restrict I, uint32_t n_vecs,
        int32_t ins_k, int32_t ins_i, bool asc_order,
        int32_t * out_k, int32_t * out_i) {
    const HVX_Vector v_tk   = Q6_V_vsplat_R(ins_k);
    const HVX_Vector v_ti   = Q6_V_vsplat_R(ins_i);
    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v_one  = Q6_V_vsplat_R(1);
    HVX_Vector prev_k = v_zero;
    HVX_Vector prev_i = v_zero;
    bool inserted = false;

    for (uint32_t v = 0; v < n_vecs; ++v) {
        const HVX_Vector vk = V[v];
        const HVX_Vector vi = I[v];
        if (!inserted) {
            const HVX_VectorPred q_after = asc_order
                ? Q6_Q_vcmp_gt_VwVw(vk, v_tk)
                : Q6_Q_vcmp_gt_VwVw(v_tk, vk);
            const HVX_Vector v_any = Q6_V_vmux_QVV(q_after, v_one, v_zero);
            HVX_Vector vr = Q6_V_vor_VV(v_any, Q6_V_vror_VR(v_any, 64));
            vr = Q6_V_vor_VV(vr, Q6_V_vror_VR(vr, 32));
            vr = Q6_V_vor_VV(vr, Q6_V_vror_VR(vr, 16));
            vr = Q6_V_vor_VV(vr, Q6_V_vror_VR(vr,  8));
            vr = Q6_V_vor_VV(vr, Q6_V_vror_VR(vr,  4));
            if ((uint32_t) Q6_R_vextract_VR(vr, 0) != 0u) {
                // q_after is monotone 0..0 1..1 across lanes 0..31 because vk is sorted.
                // Shift q_after right by one element, inserting zero at the start to isolate the first set bit.
                const HVX_Vector v_after_prev = Q6_V_vlalign_VVR(v_any, v_zero, 4);
                const HVX_VectorPred q_first  = Q6_Q_vcmp_gt_VwVw(v_any, v_after_prev);
                const HVX_Vector sh_k = Q6_V_vlalign_VVR(vk, prev_k, 4);
                const HVX_Vector sh_i = Q6_V_vlalign_VVR(vi, prev_i, 4);
                V[v] = Q6_V_vmux_QVV(q_first, v_tk, Q6_V_vmux_QVV(q_after, sh_k, vk));
                I[v] = Q6_V_vmux_QVV(q_first, v_ti, Q6_V_vmux_QVV(q_after, sh_i, vi));
                prev_k = vk;
                prev_i = vi;
                inserted = true;
            } else {
                prev_k = vk;
                prev_i = vi;
            }
        } else {
            V[v] = Q6_V_vlalign_VVR(vk, prev_k, 4);
            I[v] = Q6_V_vlalign_VVR(vi, prev_i, 4);
            prev_k = vk;
            prev_i = vi;
        }
    }
    if (inserted) {
        *out_k = Q6_R_vextract_VR(prev_k, 124);
        *out_i = Q6_R_vextract_VR(prev_i, 124);
    } else {
        *out_k = ins_k;
        *out_i = ins_i;
    }
}

static __attribute__((noinline)) void argsort_convert_16_plus_tail_i32(
        HVX_Vector * restrict V, int32_t * restrict tail_k, bool asc_order) {
    const HVX_Vector v_abs_mask = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector v_inf_bits = Q6_V_vsplat_R(0x7f800000);
    const HVX_Vector v_signbit  = Q6_V_vsplat_R((int32_t) 0x80000000u);
    const HVX_Vector v_zero     = Q6_V_vzero();
    const HVX_Vector v_nan_key  = Q6_V_vsplat_R(asc_order ? 0x7ffffffe : (int32_t) 0x80000001u);
    for (uint32_t v = 0; v < 16u; ++v) {
        V[v] = hvx_f32_to_sort_key_i32(V[v], v_abs_mask, v_inf_bits, v_signbit, v_zero, v_nan_key);
    }
    *(HVX_Vector *) tail_k = hvx_f32_to_sort_key_i32(V[16], v_abs_mask, v_inf_bits, v_signbit, v_zero, v_nan_key);
}

static __attribute__((noinline)) void argsort_513_to_544_hvx(
        float * values, int32_t * indices, uint32_t ne00, bool asc_order) {
    HVX_Vector * restrict V = (HVX_Vector *) values;
    HVX_Vector * restrict I = (HVX_Vector *) indices;
    const uint32_t tail_n = ne00 - 512u;
    int32_t tail_k[32] __attribute__((aligned(VLEN)));
    argsort_convert_16_plus_tail_i32(V, tail_k, asc_order);

    // Sort 16 full vectors (512 elems); zero HVX vectors are live across this call.
    bitonic_sort_i32_generic_hvx((uint8_t *) values, (uint8_t *) indices, 16, asc_order);

    int32_t ext_k[32] __attribute__((aligned(VLEN)));
    int32_t ext_i[32] __attribute__((aligned(VLEN)));
    *(HVX_Vector *) ext_k = Q6_V_vsplat_R(asc_order ? INT32_MAX : INT32_MIN);
    *(HVX_Vector *) ext_i = Q6_V_vzero();
    uint32_t ext_n = 0u;
    for (uint32_t t = 0; t < tail_n; ++t) {
        int32_t sp_k = 0, sp_i = 0;
        hvx_sorted_insert_i32_vec(V, I, 16u, tail_k[t], (int32_t) (512u + t), asc_order, &sp_k, &sp_i);
        uint32_t p = ext_n;
        while (p > 0u && (asc_order ? (ext_k[p - 1u] > sp_k) : (ext_k[p - 1u] < sp_k))) {
            ext_k[p] = ext_k[p - 1u];
            ext_i[p] = ext_i[p - 1u];
            p--;
        }
        ext_k[p] = sp_k;
        ext_i[p] = sp_i;
        ext_n++;
    }
    V[16] = *(const HVX_Vector *) ext_k;
    I[16] = *(const HVX_Vector *) ext_i;
}

static __attribute__((noinline)) void argsort_padded_hvx(
        float * values, int32_t * indices, uint32_t ne00, uint32_t K, bool asc_order) {
    HVX_Vector * restrict V = (HVX_Vector *) values;
    const HVX_Vector v_abs_mask = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector v_inf_bits = Q6_V_vsplat_R(0x7f800000);
    const HVX_Vector v_signbit  = Q6_V_vsplat_R((int32_t) 0x80000000u);
    const HVX_Vector v_zero     = Q6_V_vzero();
    const HVX_Vector v_nan_key  = Q6_V_vsplat_R(asc_order ? 0x7ffffffe : (int32_t) 0x80000001u);
    const HVX_Vector v_pad_key  = Q6_V_vsplat_R(asc_order ? 0x7fffffff : (int32_t) 0x80000000u);
    const HVX_Vector ramp       = *(const HVX_Vector *) argsort_ramp_lut;

    const uint32_t full_vecs = ne00 >> 5;
    const uint32_t rem       = ne00 & 31u;

    if (K == 32u && ne00 > 512u && ne00 <= 544u) {
        argsort_513_to_544_hvx(values, indices, ne00, asc_order);
        return;
    }

    for (uint32_t v = 0; v < full_vecs; ++v) {
        V[v] = hvx_f32_to_sort_key_i32(V[v], v_abs_mask, v_inf_bits, v_signbit, v_zero, v_nan_key);
    }
    uint32_t pad_start = full_vecs;
    if (rem > 0u) {
        const HVX_Vector key_v       = hvx_f32_to_sort_key_i32(V[full_vecs], v_abs_mask, v_inf_bits, v_signbit, v_zero, v_nan_key);
        const HVX_VectorPred q_valid = Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R((int32_t) rem), ramp);
        V[full_vecs] = Q6_V_vmux_QVV(q_valid, key_v, v_pad_key);
        pad_start = full_vecs + 1u;
    }
    for (uint32_t v = pad_start; v < K; ++v) {
        V[v] = v_pad_key;
    }

    bitonic_sort_i32_generic_hvx((uint8_t *) values, (uint8_t *) indices, (int) K, asc_order);
}

// Register-resident incremental-tree HVX Top-K (descending, exact smallest-index tie-breaking,
// zero duplicate indices even on all -INF/NaN rows) for 256-element rows, k <= 32.
// Converts floats to order-preserving int32 keys (popped = INT32_MIN < NaN = INT32_MIN+1 < -INF),
// builds the 8->4->2->1 column-max tree once, and updates only the winning vector and 3 ancestors.
static __attribute__((noinline)) void top_k_small_256_hvx(
        const float * restrict values, int32_t * restrict indices, uint32_t k) {
    const HVX_Vector * restrict vsrc = (const HVX_Vector *) values;
    const HVX_Vector v_abs_mask = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector v_inf_bits = Q6_V_vsplat_R(0x7f800000);
    const HVX_Vector v_pop      = Q6_V_vsplat_R((int32_t) 0x80000000u);
    const HVX_Vector v_zero     = Q6_V_vzero();
    const HVX_Vector v_nan_key  = Q6_V_vsplat_R((int32_t) 0x80000001u);
    const HVX_Vector ramp       = *(const HVX_Vector *) argsort_ramp_lut;

    HVX_Vector V0 = hvx_f32_to_sort_key_i32(vsrc[0], v_abs_mask, v_inf_bits, v_pop, v_zero, v_nan_key);
    HVX_Vector V1 = hvx_f32_to_sort_key_i32(vsrc[1], v_abs_mask, v_inf_bits, v_pop, v_zero, v_nan_key);
    HVX_Vector V2 = hvx_f32_to_sort_key_i32(vsrc[2], v_abs_mask, v_inf_bits, v_pop, v_zero, v_nan_key);
    HVX_Vector V3 = hvx_f32_to_sort_key_i32(vsrc[3], v_abs_mask, v_inf_bits, v_pop, v_zero, v_nan_key);
    HVX_Vector V4 = hvx_f32_to_sort_key_i32(vsrc[4], v_abs_mask, v_inf_bits, v_pop, v_zero, v_nan_key);
    HVX_Vector V5 = hvx_f32_to_sort_key_i32(vsrc[5], v_abs_mask, v_inf_bits, v_pop, v_zero, v_nan_key);
    HVX_Vector V6 = hvx_f32_to_sort_key_i32(vsrc[6], v_abs_mask, v_inf_bits, v_pop, v_zero, v_nan_key);
    HVX_Vector V7 = hvx_f32_to_sort_key_i32(vsrc[7], v_abs_mask, v_inf_bits, v_pop, v_zero, v_nan_key);

    int32_t __attribute__((aligned(VLEN))) out_buf[32];

    // In the 8->4->2->1 column tree, ia < ib always holds at every lane, so strict gt suffices.
    #define HVX_MAX_PAIR_I32(vo, io, va, ia, vb, ib) do { \
        HVX_VectorPred _gt = Q6_Q_vcmp_gt_VwVw((vb), (va)); \
        (vo) = Q6_Vw_vmax_VwVw((va), (vb)); \
        (io) = Q6_V_vmux_QVV(_gt, (ib), (ia)); \
    } while (0)

    HVX_Vector v01, i01, v23, i23, v45, i45, v67, i67;
    HVX_MAX_PAIR_I32(v01, i01, V0, ramp,                                          V1, Q6_Vw_vadd_VwVw(ramp, Q6_V_vsplat_R(32)));
    HVX_MAX_PAIR_I32(v23, i23, V2, Q6_Vw_vadd_VwVw(ramp, Q6_V_vsplat_R(64)),      V3, Q6_Vw_vadd_VwVw(ramp, Q6_V_vsplat_R(96)));
    HVX_MAX_PAIR_I32(v45, i45, V4, Q6_Vw_vadd_VwVw(ramp, Q6_V_vsplat_R(128)),     V5, Q6_Vw_vadd_VwVw(ramp, Q6_V_vsplat_R(160)));
    HVX_MAX_PAIR_I32(v67, i67, V6, Q6_Vw_vadd_VwVw(ramp, Q6_V_vsplat_R(192)),     V7, Q6_Vw_vadd_VwVw(ramp, Q6_V_vsplat_R(224)));

    HVX_Vector v03, i03, v47, i47, vm_col, im_col;
    HVX_MAX_PAIR_I32(v03, i03, v01, i01, v23, i23);
    HVX_MAX_PAIR_I32(v47, i47, v45, i45, v67, i67);
    HVX_MAX_PAIR_I32(vm_col, im_col, v03, i03, v47, i47);

    const HVX_Vector v_sentinel_idx = Q6_V_vsplat_R(256);

    for (uint32_t t = 0; t < k; ++t) {
        // 2-phase predicate-free cross-lane reduction:
        // 1) Broadcast global max key via 5x (vror + vmax.w) (10 ops).
        // 2) Mask winning lanes and take smallest index via 5x (vror + vmin.w) (12 ops),
        //    preserving exact smallest-index tie-breaking (all valid indices are in [0, 255]).
        HVX_Vector vm = vm_col;
        vm = Q6_Vw_vmax_VwVw(vm, Q6_V_vror_VR(vm, 64));
        vm = Q6_Vw_vmax_VwVw(vm, Q6_V_vror_VR(vm, 32));
        vm = Q6_Vw_vmax_VwVw(vm, Q6_V_vror_VR(vm, 16));
        vm = Q6_Vw_vmax_VwVw(vm, Q6_V_vror_VR(vm,  8));
        vm = Q6_Vw_vmax_VwVw(vm, Q6_V_vror_VR(vm,  4));

        HVX_Vector im = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(vm_col, vm), im_col, v_sentinel_idx);
        im = Q6_Vw_vmin_VwVw(im, Q6_V_vror_VR(im, 64));
        im = Q6_Vw_vmin_VwVw(im, Q6_V_vror_VR(im, 32));
        im = Q6_Vw_vmin_VwVw(im, Q6_V_vror_VR(im, 16));
        im = Q6_Vw_vmin_VwVw(im, Q6_V_vror_VR(im,  8));
        im = Q6_Vw_vmin_VwVw(im, Q6_V_vror_VR(im,  4));

        const int32_t win_idx = Q6_R_vextract_VR(im, 0);
        out_buf[t] = win_idx;

        if (t + 1 < k) {
            const uint32_t b = ((uint32_t) win_idx) >> 5;
            const int32_t lo_off = (int32_t) ((b & 6u) << 5);
            const HVX_VectorPred ql = Q6_Q_vcmp_eq_VwVw(ramp, Q6_V_vsplat_R(win_idx & 31));
            // Compute the winning pair's index vectors in parallel with ql to avoid LICM
            // hoisting 7 constant ramp+32*m vectors out of the loop and spilling to stack.
            const HVX_Vector idx_lo = Q6_Vw_vadd_VwVw(ramp, Q6_V_vsplat_R(lo_off));
            const HVX_Vector idx_hi = Q6_Vw_vadd_VwVw(ramp, Q6_V_vsplat_R(lo_off + 32));
            switch (b) {
                case 0:
                    V0 = Q6_V_vmux_QVV(ql, v_pop, V0);
                    HVX_MAX_PAIR_I32(v01, i01, V0, idx_lo, V1, idx_hi);
                    HVX_MAX_PAIR_I32(v03, i03, v01, i01, v23, i23);
                    break;
                case 1:
                    V1 = Q6_V_vmux_QVV(ql, v_pop, V1);
                    HVX_MAX_PAIR_I32(v01, i01, V0, idx_lo, V1, idx_hi);
                    HVX_MAX_PAIR_I32(v03, i03, v01, i01, v23, i23);
                    break;
                case 2:
                    V2 = Q6_V_vmux_QVV(ql, v_pop, V2);
                    HVX_MAX_PAIR_I32(v23, i23, V2, idx_lo, V3, idx_hi);
                    HVX_MAX_PAIR_I32(v03, i03, v01, i01, v23, i23);
                    break;
                case 3:
                    V3 = Q6_V_vmux_QVV(ql, v_pop, V3);
                    HVX_MAX_PAIR_I32(v23, i23, V2, idx_lo, V3, idx_hi);
                    HVX_MAX_PAIR_I32(v03, i03, v01, i01, v23, i23);
                    break;
                case 4:
                    V4 = Q6_V_vmux_QVV(ql, v_pop, V4);
                    HVX_MAX_PAIR_I32(v45, i45, V4, idx_lo, V5, idx_hi);
                    HVX_MAX_PAIR_I32(v47, i47, v45, i45, v67, i67);
                    break;
                case 5:
                    V5 = Q6_V_vmux_QVV(ql, v_pop, V5);
                    HVX_MAX_PAIR_I32(v45, i45, V4, idx_lo, V5, idx_hi);
                    HVX_MAX_PAIR_I32(v47, i47, v45, i45, v67, i67);
                    break;
                case 6:
                    V6 = Q6_V_vmux_QVV(ql, v_pop, V6);
                    HVX_MAX_PAIR_I32(v67, i67, V6, idx_lo, V7, idx_hi);
                    HVX_MAX_PAIR_I32(v47, i47, v45, i45, v67, i67);
                    break;
                default:
                    V7 = Q6_V_vmux_QVV(ql, v_pop, V7);
                    HVX_MAX_PAIR_I32(v67, i67, V6, idx_lo, V7, idx_hi);
                    HVX_MAX_PAIR_I32(v47, i47, v45, i45, v67, i67);
                    break;
            }
            HVX_MAX_PAIR_I32(vm_col, im_col, v03, i03, v47, i47);
        }
    }

    #undef HVX_MAX_PAIR_I32

    if (((uintptr_t) indices & 127u) == 0u) {
        if (k == 32u) {
            *(HVX_Vector *) indices = *(const HVX_Vector *) out_buf;
        } else {
            hvx_vec_store_a((void *) indices, k * sizeof(int32_t), *(const HVX_Vector *) out_buf);
        }
    } else {
        hvx_vec_store_u((void *) indices, k * sizeof(int32_t), *(const HVX_Vector *) out_buf);
    }
}

// General HVX Top-K (descending, exact smallest-index tie-breaking) for arbitrary 1 <= ne00 <= 512,
// 1 <= k <= 32, k <= ne00. Uses a 4-quarter column-max cache over 1..16 key vectors in VTCM so each
// extraction only updates <= 4 vectors and <= 3 quarter merges.
static __attribute__((noinline)) void top_k_small_e_hvx(
        const float * restrict values,
        int32_t * restrict indices,
        uint32_t * restrict keys_scratch,
        uint32_t ne00,
        uint32_t k) {
    const HVX_Vector * restrict vsrc = (const HVX_Vector *) values;
    HVX_Vector * restrict kvecs      = (HVX_Vector *) keys_scratch;

    const HVX_Vector v_abs_mask = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector v_inf_bits = Q6_V_vsplat_R(0x7f800000);
    const HVX_Vector v_signbit  = Q6_V_vsplat_R((int32_t) 0x80000000u);
    const HVX_Vector v_zero     = Q6_V_vzero();
    const HVX_Vector v_one      = Q6_V_vsplat_R(1);
    const HVX_Vector ramp       = *(const HVX_Vector *) argsort_ramp_lut;

    const uint32_t n_full = ne00 >> 5;
    const uint32_t n_rem  = ne00 & 31u;
    const uint32_t n_vecs = (ne00 + 31u) >> 5;

    for (uint32_t v = 0; v < n_full; ++v) {
        kvecs[v] = hvx_f32_to_sort_key_u32(vsrc[v], v_abs_mask, v_inf_bits, v_signbit, v_zero, v_one);
    }
    if (n_rem > 0u) {
        const HVX_VectorPred q_mask = Q6_Q_vsetq_R(n_rem * sizeof(float));
        HVX_Vector kv = hvx_f32_to_sort_key_u32(vsrc[n_full], v_abs_mask, v_inf_bits, v_signbit, v_zero, v_one);
        kvecs[n_full] = Q6_V_vmux_QVV(q_mask, kv, v_zero);
    }

    #define HVX_MAX_PAIR_U32(vo, io, va, ia, vb, ib) do { \
        HVX_VectorPred _gt = Q6_Q_vcmp_gt_VuwVuw((vb), (va)); \
        (vo) = Q6_V_vmux_QVV(_gt, (vb), (va)); \
        (io) = Q6_V_vmux_QVV(_gt, (ib), (ia)); \
    } while (0)

    #define HVX_MAX_PAIR_U32_TIE(vo, io, va, ia, vb, ib) do { \
        HVX_VectorPred _gt = Q6_Q_vcmp_gt_VuwVuw((vb), (va)); \
        HVX_VectorPred _eq = Q6_Q_vcmp_eq_VwVw((vb), (va)); \
        HVX_VectorPred _lt = Q6_Q_vcmp_gt_VwVw((ia), (ib)); \
        HVX_VectorPred _pk = Q6_Q_or_QQ(_gt, Q6_Q_and_QQ(_eq, _lt)); \
        (vo) = Q6_V_vmux_QVV(_pk, (vb), (va)); \
        (io) = Q6_V_vmux_QVV(_pk, (ib), (ia)); \
    } while (0)

    const uint32_t n_q = (n_vecs + 3u) >> 2;
    HVX_Vector qv[4], qi[4];
    for (uint32_t q = 0; q < n_q; ++q) {
        const uint32_t v0 = q << 2;
        const uint32_t v1 = MIN(v0 + 4u, n_vecs);
        HVX_Vector mv = kvecs[v0];
        HVX_Vector mi = Q6_Vw_vadd_VwVw(ramp, Q6_V_vsplat_R((int32_t) (v0 << 5)));
        for (uint32_t v = v0 + 1u; v < v1; ++v) {
            HVX_Vector iv = Q6_Vw_vadd_VwVw(ramp, Q6_V_vsplat_R((int32_t) (v << 5)));
            HVX_MAX_PAIR_U32(mv, mi, mv, mi, kvecs[v], iv);
        }
        qv[q] = mv;
        qi[q] = mi;
    }

    HVX_Vector vm_col = qv[0];
    HVX_Vector im_col = qi[0];
    for (uint32_t q = 1u; q < n_q; ++q) {
        HVX_MAX_PAIR_U32(vm_col, im_col, vm_col, im_col, qv[q], qi[q]);
    }

    int32_t __attribute__((aligned(VLEN))) out_buf[32];

    for (uint32_t t = 0; t < k; ++t) {
        HVX_Vector vm = vm_col;
        HVX_Vector im = im_col;
        HVX_Vector vr, ir;
        vr = Q6_V_vror_VR(vm, 64); ir = Q6_V_vror_VR(im, 64); HVX_MAX_PAIR_U32_TIE(vm, im, vm, im, vr, ir);
        vr = Q6_V_vror_VR(vm, 32); ir = Q6_V_vror_VR(im, 32); HVX_MAX_PAIR_U32_TIE(vm, im, vm, im, vr, ir);
        vr = Q6_V_vror_VR(vm, 16); ir = Q6_V_vror_VR(im, 16); HVX_MAX_PAIR_U32_TIE(vm, im, vm, im, vr, ir);
        vr = Q6_V_vror_VR(vm,  8); ir = Q6_V_vror_VR(im,  8); HVX_MAX_PAIR_U32_TIE(vm, im, vm, im, vr, ir);
        vr = Q6_V_vror_VR(vm,  4); ir = Q6_V_vror_VR(im,  4); HVX_MAX_PAIR_U32_TIE(vm, im, vm, im, vr, ir);

        const int32_t win_idx = Q6_R_vextract_VR(im, 0);
        out_buf[t] = win_idx;

        if (t + 1u < k) {
            const uint32_t b = ((uint32_t) win_idx) >> 5;
            const HVX_VectorPred ql = Q6_Q_vcmp_eq_VwVw(ramp, Q6_V_vsplat_R(win_idx & 31));
            kvecs[b] = Q6_V_vmux_QVV(ql, v_zero, kvecs[b]);

            const uint32_t q  = b >> 2;
            const uint32_t v0 = q << 2;
            const uint32_t v1 = MIN(v0 + 4u, n_vecs);
            HVX_Vector mv = kvecs[v0];
            HVX_Vector mi = Q6_Vw_vadd_VwVw(ramp, Q6_V_vsplat_R((int32_t) (v0 << 5)));
            for (uint32_t v = v0 + 1u; v < v1; ++v) {
                HVX_Vector iv = Q6_Vw_vadd_VwVw(ramp, Q6_V_vsplat_R((int32_t) (v << 5)));
                HVX_MAX_PAIR_U32(mv, mi, mv, mi, kvecs[v], iv);
            }
            qv[q] = mv;
            qi[q] = mi;

            vm_col = qv[0];
            im_col = qi[0];
            for (uint32_t qq = 1u; qq < n_q; ++qq) {
                HVX_MAX_PAIR_U32(vm_col, im_col, vm_col, im_col, qv[qq], qi[qq]);
            }
        }
    }

    #undef HVX_MAX_PAIR_U32
    #undef HVX_MAX_PAIR_U32_TIE

    if (((uintptr_t) indices & 127u) == 0u) {
        if (k == 32u) {
            *(HVX_Vector *) indices = *(const HVX_Vector *) out_buf;
        } else {
            hvx_vec_store_a((void *) indices, k * sizeof(int32_t), *(const HVX_Vector *) out_buf);
        }
    } else {
        hvx_vec_store_u((void *) indices, k * sizeof(int32_t), *(const HVX_Vector *) out_buf);
    }
}

static __attribute__((noinline)) void htp_router_sigmoid_f32_inplace(uint8_t * buf, uint32_t n) {
    hvx_sigmoid_f32_aa(buf, buf, n);
}

static __attribute__((noinline)) void htp_router_add_bias_f32(
        float * restrict dst,
        const float * restrict src,
        const float * restrict bias,
        uint32_t n) {
    const HVX_Vector * restrict vs = (const HVX_Vector *) src;
    const HVX_Vector * restrict vb = (const HVX_Vector *) bias;
    HVX_Vector * restrict vd       = (HVX_Vector *) dst;
    const uint32_t n_vecs = (n + 31u) >> 5;
    for (uint32_t v = 0; v < n_vecs; ++v) {
#if __HVX_ARCH__ < 79
        vd[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vs[v], vb[v]));
#else
        vd[v] = Q6_Vsf_vadd_VsfVsf(vs[v], vb[v]);
#endif
    }
}

static __attribute__((noinline)) void htp_router_row_compute(
        float * restrict row_buf,
        int32_t * restrict out_idx,
        float * restrict out_w,
        uint32_t * restrict keys_scratch,
        const float * restrict bias_buf,
        float * restrict sel_buf,
        uint32_t ne00,
        uint32_t k,
        float cmin,
        float cmax,
        float w_scale,
        uint32_t router_flags) {
    if (router_flags & HTP_ROUTER_FLAG_SIGMOID) {
        htp_router_sigmoid_f32_inplace((uint8_t *) row_buf, ne00);
    } else if ((router_flags & HTP_ROUTER_FLAG_NO_SOFTMAX) == 0u) {
        htp_hvx_fast_softmax_f32((const uint8_t *) row_buf, (uint8_t *) row_buf, (int) ne00);
    }

    const float * topk_src = row_buf;
    if (router_flags & HTP_ROUTER_FLAG_BIAS) {
        htp_router_add_bias_f32(sel_buf, row_buf, bias_buf, ne00);
        topk_src = sel_buf;
    }

    if (ne00 == 256u) {
        top_k_small_256_hvx(topk_src, out_idx, k);
    } else {
        top_k_small_e_hvx(topk_src, out_idx, keys_scratch, ne00, k);
    }

    int32_t __attribute__((aligned(VLEN))) idx_local[32];
    float   __attribute__((aligned(VLEN))) w_buf[32];
    *(HVX_Vector *) idx_local = *(const HVX_Vector *) out_idx;
    *(HVX_Vector *) w_buf     = Q6_V_vzero();
    for (uint32_t j = 0; j < k; ++j) {
        w_buf[j] = row_buf[(uint32_t) idx_local[j]];
    }

    HVX_Vector vw = *(const HVX_Vector *) w_buf;

    if (router_flags & HTP_ROUTER_FLAG_NORM) {
        float sum = hvx_reduce_sum_f32_a((const uint8_t *) w_buf, (int) k);
        if (sum < cmin) {
            sum = cmin;
        } else if (sum > cmax) {
            sum = cmax;
        }
        const HVX_Vector v_inv = hvx_vec_splat_f32(1.0f / sum);
#if __HVX_ARCH__ < 79
        vw = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vw, v_inv));
#else
        vw = Q6_Vsf_vmpy_VsfVsf(vw, v_inv);
#endif
    }

    if (router_flags & HTP_ROUTER_FLAG_SCALE) {
        const HVX_Vector v_sc = hvx_vec_splat_f32(w_scale);
#if __HVX_ARCH__ < 79
        vw = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vw, v_sc));
#else
        vw = Q6_Vsf_vmpy_VsfVsf(vw, v_sc);
#endif
    }

    *(HVX_Vector *) out_w = vw;
}

struct htp_router_batch_ctx {
    float *       vtcm_vals;
    int32_t *     vtcm_idxs;
    float *       vtcm_w;
    uint32_t *    vtcm_keys;
    const float * vtcm_bias;
    float *       vtcm_sel;
    uint32_t      row_stride_elems;
    uint32_t      ne00;
    uint32_t      k;
    uint32_t      nrows;
    float         cmin;
    float         cmax;
    float         w_scale;
    uint32_t      router_flags;
};

static void htp_router_batch_job(const htp_thread_t * th, unsigned int n, unsigned int ith, void * data) {
    struct htp_router_batch_ctx * rctx = (struct htp_router_batch_ctx *) data;
    struct htp_thread_trace * tr = th->trace;
    const uint32_t nrows = rctx->nrows;
    const uint32_t per   = (nrows + n - 1u) / n;
    const uint32_t r0    = ith * per;
    const uint32_t r1    = MIN(r0 + per, nrows);
    if (r0 >= r1) {
        return;
    }
    uint32_t * keys = rctx->vtcm_keys ? (rctx->vtcm_keys + (size_t) ith * rctx->row_stride_elems) : NULL;
    float *    sel  = rctx->vtcm_sel  ? (rctx->vtcm_sel  + (size_t) ith * rctx->row_stride_elems) : NULL;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) r0);
    for (uint32_t r = r0; r < r1; ++r) {
        htp_router_row_compute(
            rctx->vtcm_vals + (size_t) r * rctx->row_stride_elems,
            rctx->vtcm_idxs + (size_t) r * 32u,
            rctx->vtcm_w    + (size_t) r * 32u,
            keys,
            rctx->vtcm_bias,
            sel,
            rctx->ne00,
            rctx->k,
            rctx->cmin,
            rctx->cmax,
            rctx->w_scale,
            rctx->router_flags);
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) r1);
}

static int execute_op_moe_router(struct htp_ops_context * octx) {
    if (octx->ctx->mdev.count > 1) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const struct htp_tensor * src0    = octx->src[0];
    const struct htp_tensor * dst_idx = octx->dsts[0];
    const struct htp_tensor * dst_w   = octx->dsts[1];

    if (!src0 || !dst_idx || !dst_w) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    if (src0->type != HTP_TYPE_F32 || dst_idx->type != HTP_TYPE_I32 || dst_w->type != HTP_TYPE_F32) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (htp_tensor_is_extended(src0) || htp_tensor_is_extended(dst_idx) || htp_tensor_is_extended(dst_w)) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (!htp_tensor_is_contiguous(src0, sizeof(float)) ||
        !htp_tensor_is_contiguous(dst_w, sizeof(float))) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const uint32_t ne00     = src0->ne[0];
    const uint32_t nrows    = src0->ne[1] * src0->ne[2] * src0->ne[3];
    const uint32_t k        = dst_idx->ne[0];
    const uint32_t idx_rows = dst_idx->ne[1] * dst_idx->ne[2] * dst_idx->ne[3];
    const uint32_t w_elems  = dst_w->ne[0] * dst_w->ne[1] * dst_w->ne[2] * dst_w->ne[3];

    if (ne00 == 0u || ne00 > HTP_ROUTER_MAX_E || k == 0u || k > HTP_ROUTER_MAX_K || k > ne00) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (nrows == 0u) {
        return HTP_STATUS_OK;
    }
    if (idx_rows != nrows || w_elems != k * nrows) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const bool idx_contig = htp_tensor_is_contiguous(dst_idx, sizeof(int32_t));
    const bool idx_strided_2d = !idx_contig &&
        dst_idx->nb[0] == sizeof(int32_t) &&
        dst_idx->nb[1] >= (size_t) k * sizeof(int32_t) &&
        dst_idx->ne[2] == 1u && dst_idx->ne[3] == 1u;
    if (!idx_contig && !idx_strided_2d) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const uint32_t router_flags = (uint32_t) octx->op_params[3];
    const uint32_t known_flags = HTP_ROUTER_FLAG_NORM | HTP_ROUTER_FLAG_SCALE |
                                 HTP_ROUTER_FLAG_SIGMOID | HTP_ROUTER_FLAG_BIAS |
                                 HTP_ROUTER_FLAG_NO_SOFTMAX;
    if ((router_flags & ~known_flags) != 0u) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if ((router_flags & (HTP_ROUTER_FLAG_SIGMOID | HTP_ROUTER_FLAG_NO_SOFTMAX)) ==
        (HTP_ROUTER_FLAG_SIGMOID | HTP_ROUTER_FLAG_NO_SOFTMAX)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const bool has_bias = (router_flags & HTP_ROUTER_FLAG_BIAS) != 0u;
    const struct htp_tensor * src_bias = has_bias ? octx->src[1] : NULL;
    if (has_bias) {
        if (!src_bias) {
            return HTP_STATUS_INVAL_PARAMS;
        }
        if (src_bias->type != HTP_TYPE_F32 || htp_tensor_is_extended(src_bias) ||
            !htp_tensor_is_contiguous(src_bias, sizeof(float)) ||
            src_bias->ne[0] != ne00 || src_bias->ne[1] != 1u ||
            src_bias->ne[2] != 1u || src_bias->ne[3] != 1u) {
            return HTP_STATUS_NO_SUPPORT;
        }
    }

    const struct htp_sort_kernel_params * kparams = (const struct htp_sort_kernel_params *) octx->kernel_params;
    const uint32_t req_hvx = kparams->n_hvx > 0u ? kparams->n_hvx : 1u;
    if (!htp_ops_context_set_n_hvx(octx, req_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    struct htp_router_vtcm_layout layout;
    htp_router_vtcm_layout_build_ex(&layout, ne00, nrows, octx->n_hvx, has_bias);
    if (octx->ctx->vtcm_size < layout.total_bytes) {
        FARF(ERROR, "moe_router: VTCM too small. Needed %zu, have %zu", layout.total_bytes, octx->ctx->vtcm_size);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    float cmin = 0.0f, cmax = INFINITY, w_scale = 1.0f;
    memcpy(&cmin,    &octx->op_params[0], sizeof(float));
    memcpy(&cmax,    &octx->op_params[1], sizeof(float));
    memcpy(&w_scale, &octx->op_params[2], sizeof(float));

    uint8_t *  vtcm_base = (uint8_t *) octx->ctx->vtcm_base;
    float *    vtcm_vals = VTCM_LAYOUT_PTR(float,    vtcm_base, layout.off_vals);
    int32_t *  vtcm_idxs = VTCM_LAYOUT_PTR(int32_t,  vtcm_base, layout.off_idxs);
    float *    vtcm_w    = VTCM_LAYOUT_PTR(float,    vtcm_base, layout.off_weights);
    uint32_t * vtcm_keys = VTCM_LAYOUT_PTR_OPTIONAL(uint32_t, vtcm_base, layout.off_keys, ne00 != 256u);
    float *    vtcm_bias = VTCM_LAYOUT_PTR_OPTIONAL(float,    vtcm_base, layout.off_bias, has_bias);
    float *    vtcm_sel  = VTCM_LAYOUT_PTR_OPTIONAL(float,    vtcm_base, layout.off_sel,  has_bias);

    const uint32_t src_row_bytes  = ne00 * (uint32_t) sizeof(float);
    const uint32_t out_row_bytes  = k * (uint32_t) sizeof(int32_t);
    const uint32_t idx_row_stride = (uint32_t) dst_idx->nb[1];
    const bool     src_aligned    = (ne00 & 31u) == 0u;
    dma_queue *    dma0           = octx->ctx->dma[0];

    if (has_bias) {
        dma_sync_read(dma0, vtcm_bias, src_bias->data, src_row_bytes);
    }

    for (uint32_t r_base = 0; r_base < nrows; r_base += layout.chunk_rows) {
        const uint32_t cur_rows = MIN(layout.chunk_rows, nrows - r_base);
        const dma_addr_t src_addr = src0->data + (size_t) r_base * src_row_bytes;

        if (src_aligned) {
            dma_sync_read(dma0, vtcm_vals, src_addr, (size_t) cur_rows * src_row_bytes);
        } else {
            dma_queue_push(dma0, dma_make_data(vtcm_vals, src_addr),
                           layout.row_stride_bytes, src_row_bytes, src_row_bytes, cur_rows);
            dma_queue_pop(dma0);
        }

        const uint32_t n_workers = MIN(cur_rows, octx->n_hvx);
        if (n_workers <= 1u) {
            struct htp_thread_trace * tr = &octx->ctx->trace[0];
            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) r_base);
            for (uint32_t r = 0; r < cur_rows; ++r) {
                htp_router_row_compute(
                    vtcm_vals + (size_t) r * layout.row_stride_elems,
                    vtcm_idxs + (size_t) r * 32u,
                    vtcm_w    + (size_t) r * 32u,
                    vtcm_keys,
                    vtcm_bias,
                    vtcm_sel,
                    ne00,
                    k,
                    cmin,
                    cmax,
                    w_scale,
                    router_flags);
            }
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) (r_base + cur_rows));
        } else {
            struct htp_router_batch_ctx rctx = {
                .vtcm_vals        = vtcm_vals,
                .vtcm_idxs        = vtcm_idxs,
                .vtcm_w           = vtcm_w,
                .vtcm_keys        = vtcm_keys,
                .vtcm_bias        = vtcm_bias,
                .vtcm_sel         = vtcm_sel,
                .row_stride_elems = layout.row_stride_elems,
                .ne00             = ne00,
                .k                = k,
                .nrows            = cur_rows,
                .cmin             = cmin,
                .cmax             = cmax,
                .w_scale          = w_scale,
                .router_flags     = router_flags,
            };
            work_queue_run(octx->ctx->hvx_queue, htp_router_batch_job, &rctx, n_workers);
        }

        const uint32_t   idx_dma_stride = idx_contig ? out_row_bytes : idx_row_stride;
        const dma_addr_t dst_idx_addr   = dst_idx->data + (size_t) r_base * idx_dma_stride;
        const dma_addr_t dst_w_addr     = dst_w->data   + (size_t) r_base * out_row_bytes;
        dma_queue_push(dma0, dma_make_data(dst_idx_addr, vtcm_idxs),
                       idx_dma_stride, 128u, out_row_bytes, cur_rows);
        dma_queue_push(dma0, dma_make_data(dst_w_addr, vtcm_w),
                       out_row_bytes, 128u, out_row_bytes, cur_rows);
        dma_queue_flush(dma0);
    }

    return HTP_STATUS_OK;
}

struct htp_topk_multi_batch_ctx {
    const uint8_t * vtcm_vals;
    uint8_t *       vtcm_out;
    uint32_t *      vtcm_keys;
    size_t          vals_per_src_bytes;
    uint32_t        row_stride_elems;
    uint32_t        out_slot_bytes;
    uint32_t        ne00;
    uint32_t        k;
    uint32_t        n_srcs;
    uint32_t        nrows;
};

static void htp_topk_multi_batch_job(const htp_thread_t * th, unsigned int n, unsigned int ith, void * data) {
    struct htp_topk_multi_batch_ctx * mctx = (struct htp_topk_multi_batch_ctx *) data;
    struct htp_thread_trace * tr = th->trace;
    const uint32_t nrows = mctx->nrows;
    const uint32_t per   = (nrows + n - 1u) / n;
    const uint32_t r0    = ith * per;
    const uint32_t r1    = MIN(r0 + per, nrows);
    if (r0 >= r1) {
        return;
    }
    uint32_t * keys = mctx->vtcm_keys ? (mctx->vtcm_keys + (size_t) ith * mctx->row_stride_elems) : NULL;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) r0);
    for (uint32_t r = r0; r < r1; ++r) {
        int32_t * out_row = (int32_t *) (mctx->vtcm_out + (size_t) r * mctx->out_slot_bytes);
        for (uint32_t s = 0; s < mctx->n_srcs; ++s) {
            const float * src_v = (const float *) (mctx->vtcm_vals + (size_t) s * mctx->vals_per_src_bytes)
                                  + (size_t) r * mctx->row_stride_elems;
            int32_t * out_p = out_row + s * mctx->k;
            if (mctx->ne00 == 256u) {
                top_k_small_256_hvx(src_v, out_p, mctx->k);
            } else {
                top_k_small_e_hvx(src_v, out_p, keys, mctx->ne00, mctx->k);
            }
        }
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) r1);
}

static int execute_op_topk_multi_concat(struct htp_ops_context * octx) {
    if (octx->ctx->mdev.count > 1) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const uint32_t n_srcs = (uint32_t) octx->op_params[0];
    const uint32_t k      = (uint32_t) octx->op_params[1];
    const struct htp_tensor * dst = octx->dsts[0];

    if (n_srcs < 2u || n_srcs > HTP_TOP_K_MULTI_MAX_SRCS || k == 0u || k > HTP_ROUTER_MAX_K || !dst) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    if (dst->type != HTP_TYPE_I32 || htp_tensor_is_extended(dst) ||
        !htp_tensor_is_contiguous(dst, sizeof(int32_t))) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const struct htp_tensor * src0 = octx->src[0];
    if (!src0 || src0->type != HTP_TYPE_F32 || htp_tensor_is_extended(src0) ||
        !htp_tensor_is_contiguous(src0, sizeof(float))) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const uint32_t ne00  = src0->ne[0];
    const uint32_t nrows = src0->ne[1] * src0->ne[2] * src0->ne[3];
    if (ne00 == 0u || ne00 > HTP_ROUTER_MAX_E || k > ne00) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (dst->ne[0] != n_srcs * k || (dst->ne[1] * dst->ne[2] * dst->ne[3]) != nrows) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    for (uint32_t s = 1u; s < n_srcs; ++s) {
        const struct htp_tensor * src = octx->src[s];
        if (!src || src->type != HTP_TYPE_F32 || htp_tensor_is_extended(src) ||
            !htp_tensor_is_contiguous(src, sizeof(float)) ||
            src->ne[0] != ne00 || (src->ne[1] * src->ne[2] * src->ne[3]) != nrows) {
            return HTP_STATUS_NO_SUPPORT;
        }
    }
    if (nrows == 0u) {
        return HTP_STATUS_OK;
    }

    const struct htp_sort_kernel_params * kparams = (const struct htp_sort_kernel_params *) octx->kernel_params;
    const uint32_t req_hvx = kparams->n_hvx > 0u ? kparams->n_hvx : 1u;
    if (!htp_ops_context_set_n_hvx(octx, req_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    struct htp_topk_multi_vtcm_layout layout;
    htp_topk_multi_vtcm_layout_build(&layout, ne00, k, n_srcs, nrows, octx->n_hvx);
    if (octx->ctx->vtcm_size < layout.total_bytes) {
        FARF(ERROR, "topk_multi_concat: VTCM too small. Needed %zu, have %zu", layout.total_bytes, octx->ctx->vtcm_size);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    uint8_t *  vtcm_base = (uint8_t *) octx->ctx->vtcm_base;
    uint8_t *  vtcm_vals = VTCM_LAYOUT_PTR(uint8_t,  vtcm_base, layout.off_vals);
    uint8_t *  vtcm_out  = VTCM_LAYOUT_PTR(uint8_t,  vtcm_base, layout.off_out);
    uint32_t * vtcm_keys = VTCM_LAYOUT_PTR_OPTIONAL(uint32_t, vtcm_base, layout.off_keys, ne00 != 256u);

    const uint32_t src_row_bytes = ne00 * (uint32_t) sizeof(float);
    const uint32_t out_row_bytes = n_srcs * k * (uint32_t) sizeof(int32_t);
    const bool     src_aligned   = (ne00 & 31u) == 0u;
    dma_queue *    dma0          = octx->ctx->dma[0];

    for (uint32_t r_base = 0; r_base < nrows; r_base += layout.chunk_rows) {
        const uint32_t cur_rows = MIN(layout.chunk_rows, nrows - r_base);

        // Enqueue all n_srcs DMA reads upfront so DDR fetches overlap with compute.
        for (uint32_t s = 0; s < n_srcs; ++s) {
            uint8_t * dst_v = vtcm_vals + (size_t) s * layout.vals_per_src_bytes;
            const dma_addr_t src_addr = octx->src[s]->data + (size_t) r_base * src_row_bytes;
            if (src_aligned) {
                const uint32_t bytes = cur_rows * src_row_bytes;
                dma_queue_push(dma0, dma_make_data(dst_v, src_addr), bytes, bytes, bytes, 1u);
            } else {
                dma_queue_push(dma0, dma_make_data(dst_v, src_addr),
                               layout.row_stride_bytes, src_row_bytes, src_row_bytes, cur_rows);
            }
        }

        const uint32_t n_workers = MIN(cur_rows, octx->n_hvx);
        if (n_workers <= 1u) {
            struct htp_thread_trace * tr = &octx->ctx->trace[0];
            for (uint32_t s = 0; s < n_srcs; ++s) {
                dma_queue_pop(dma0);
                const float * src_v = (const float *) (vtcm_vals + (size_t) s * layout.vals_per_src_bytes);
                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) s);
                for (uint32_t r = 0; r < cur_rows; ++r) {
                    int32_t * out_p = (int32_t *) (vtcm_out + (size_t) r * layout.out_slot_bytes) + s * k;
                    if (ne00 == 256u) {
                        top_k_small_256_hvx(src_v + (size_t) r * layout.row_stride_elems, out_p, k);
                    } else {
                        top_k_small_e_hvx(src_v + (size_t) r * layout.row_stride_elems, out_p, vtcm_keys, ne00, k);
                    }
                }
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) s);
            }
        } else {
            dma_queue_flush(dma0);
            struct htp_topk_multi_batch_ctx mctx = {
                .vtcm_vals          = vtcm_vals,
                .vtcm_out           = vtcm_out,
                .vtcm_keys          = vtcm_keys,
                .vals_per_src_bytes = layout.vals_per_src_bytes,
                .row_stride_elems   = layout.row_stride_elems,
                .out_slot_bytes     = layout.out_slot_bytes,
                .ne00               = ne00,
                .k                  = k,
                .n_srcs             = n_srcs,
                .nrows              = cur_rows,
            };
            work_queue_run(octx->ctx->hvx_queue, htp_topk_multi_batch_job, &mctx, n_workers);
        }

        const dma_addr_t dst_addr = dst->data + (size_t) r_base * out_row_bytes;
        if (out_row_bytes == layout.out_slot_bytes) {
            const uint32_t bytes = cur_rows * out_row_bytes;
            dma_queue_push(dma0, dma_make_data(dst_addr, vtcm_out), bytes, bytes, bytes, 1u);
        } else {
            dma_queue_push(dma0, dma_make_data(dst_addr, vtcm_out),
                           out_row_bytes, layout.out_slot_bytes, out_row_bytes, cur_rows);
        }
        dma_queue_flush(dma0);
    }

    return HTP_STATUS_OK;
}

struct htp_topk_256_batch_ctx {
    const float * vtcm_vals;
    int32_t *     vtcm_idxs;
    uint32_t      nrows;
    uint32_t      k;
};

static void htp_topk_256_batch_job(const htp_thread_t * th, unsigned int n, unsigned int ith, void * data) {
    struct htp_topk_256_batch_ctx * bctx = (struct htp_topk_256_batch_ctx *) data;
    struct htp_thread_trace * tr = th->trace;
    const uint32_t nrows = bctx->nrows;
    const uint32_t k     = bctx->k;
    const uint32_t per   = (nrows + n - 1u) / n;
    const uint32_t r0    = ith * per;
    const uint32_t r1    = MIN(r0 + per, nrows);
    if (r0 >= r1) {
        return;
    }
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) r0);
    for (uint32_t r = r0; r < r1; ++r) {
        top_k_small_256_hvx(bctx->vtcm_vals + (size_t) r * 256u,
                            bctx->vtcm_idxs + (size_t) r * 32u,
                            k);
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) r1);
}

static inline void sort256_f32_hvx(uint8_t * values, uint8_t * indices, enum ggml_sort_order order) {
    bitonic_sort_256_hvx(values, indices, order == GGML_SORT_ORDER_ASC);
}

static inline void sort512_f32_hvx(uint8_t * values, uint8_t * indices, enum ggml_sort_order order) {
    bitonic_sort_generic_hvx(values, indices, 16, order == GGML_SORT_ORDER_ASC);
}

static inline void sort1024_f32_hvx(uint8_t * values, uint8_t * indices, enum ggml_sort_order order) {
    bitonic_sort_generic_hvx(values, indices, 32, order == GGML_SORT_ORDER_ASC);
}

static void merge_runs(
    const float * restrict in_val0, const int32_t * restrict in_idx0, uint32_t n0,
    const float * restrict in_val1, const int32_t * restrict in_idx1, uint32_t n1,
    float * restrict out_val, int32_t * restrict out_idx,
    bool asc
) {
    uint32_t i0 = 0;
    uint32_t i1 = 0;
    uint32_t out = 0;

    if (asc) {
        while (i0 < n0 && i1 < n1) {
            if (in_val0[i0] <= in_val1[i1]) {
                if (out_val) out_val[out] = in_val0[i0];
                out_idx[out] = in_idx0[i0];
                i0++;
            } else {
                if (out_val) out_val[out] = in_val1[i1];
                out_idx[out] = in_idx1[i1];
                i1++;
            }
            out++;
        }
    } else {
        while (i0 < n0 && i1 < n1) {
            if (in_val0[i0] >= in_val1[i1]) {
                if (out_val) out_val[out] = in_val0[i0];
                out_idx[out] = in_idx0[i0];
                i0++;
            } else {
                if (out_val) out_val[out] = in_val1[i1];
                out_idx[out] = in_idx1[i1];
                i1++;
            }
            out++;
        }
    }

    while (i0 < n0) {
        if (out_val) out_val[out] = in_val0[i0];
        out_idx[out] = in_idx0[i0];
        i0++;
        out++;
    }

    while (i1 < n1) {
        if (out_val) out_val[out] = in_val1[i1];
        out_idx[out] = in_idx1[i1];
        i1++;
        out++;
    }
}

struct htp_sort_chunk_ctx {
    struct htp_ops_context *              octx;
    const struct htp_sort_kernel_params * kparams;
    uint8_t *                             phase1_base;
    size_t                                phase1_slot_size;
    float *                               merge_values;
    int32_t *                             merge_indices;
    uint32_t                              real_count[HTP_OP_MAX_NHVX];
};

static void htp_sort_chunk_job(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    struct htp_sort_chunk_ctx * cctx = (struct htp_sort_chunk_ctx *) data;
    struct htp_ops_context * octx = cctx->octx;
    const struct htp_sort_kernel_params * kparams = cctx->kparams;
    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * dst  = octx->dst;

    uint32_t chunk_elems = (uint32_t) kparams->chunk_elems;
    uint32_t ne00        = src0->ne[0];
    uint32_t chunk_base  = i * chunk_elems;

    uint32_t real_count = (chunk_base < ne00) ? MIN(chunk_elems, ne00 - chunk_base) : 0;
    cctx->real_count[i] = real_count;

    uint8_t * spad = cctx->phase1_base + cctx->phase1_slot_size * i;
    float *   values_buf  = (float *) spad;
    int32_t * indices_buf = (int32_t *) (spad + chunk_elems * sizeof(float));

    float *   merge_values  = cctx->merge_values;
    int32_t * merge_indices = cctx->merge_indices;

    struct htp_thread_trace * tr = th->trace;
    const dma_addr_t src_addr = src0->data + (size_t) chunk_base * sizeof(float);

    if (kparams->is_top_k) {
        uint32_t k = dst->ne[0];
        uint32_t local_k = MIN(k, chunk_elems);

        if (real_count == 0) {
            for (uint32_t j = 0; j < local_k; j++) {
                merge_values[i * local_k + j]  = -INFINITY;
                merge_indices[i * local_k + j] = 0;
            }
            return;
        }

        if (local_k == 1 && ne00 >= 128*1024) {
            dma_sync_read(th->dma_q, values_buf, src_addr, real_count * sizeof(float));

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) i);
            float max_value;
            uint32_t max_index = top_k_max_value_index(values_buf, real_count, &max_value);
            merge_values[i] = max_value;
            merge_indices[i] = (int32_t) (max_index + chunk_base);
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) i);
            return;
        }

        if (local_k > 1 && local_k <= 64 && chunk_elems > 1024) {
            dma_sync_read(th->dma_q, values_buf, src_addr, real_count * sizeof(float));

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) i);
            top_k_scan(values_buf, real_count, local_k, &merge_values[i * local_k], &merge_indices[i * local_k]);
            for (uint32_t j = 0; j < local_k; j++) {
                merge_indices[i * local_k + j] += (int32_t) chunk_base;
            }
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) i);
            return;
        }

        dma_sync_read(th->dma_q, values_buf, src_addr, real_count * sizeof(float));

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) i);
        if (chunk_elems > real_count) {
            hvx_splat_f32_u((uint8_t *)(values_buf + real_count), -INFINITY, chunk_elems - real_count);
        }

        bitonic_sort_vtcm_desc((uint8_t *) values_buf, (uint8_t *) indices_buf, chunk_elems / 32, true);

        for (uint32_t j = 0; j < local_k; j++) {
            merge_values[i * local_k + j]  = values_buf[j];
            merge_indices[i * local_k + j] = indices_buf[j] + (int32_t) chunk_base;
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) i);
    } else {
        if (real_count > 0) {
            dma_sync_read(th->dma_q, values_buf, src_addr, real_count * sizeof(float));

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) i);
            init_indices_ramp(indices_buf, real_count, chunk_base);

            if (kparams->order == GGML_SORT_ORDER_ASC) {
                quicksort_values_indices_asc(values_buf, indices_buf, 0, real_count - 1);
            } else {
                quicksort_values_indices_desc(values_buf, indices_buf, 0, real_count - 1);
            }
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) i);
        }
    }
}

struct htp_argsort_merge_l1_ctx {
    struct htp_sort_chunk_ctx * cctx;
    bool                        asc;
};

static void htp_argsort_merge_l1_job(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    struct htp_argsort_merge_l1_ctx * mctx = (struct htp_argsort_merge_l1_ctx *) data;
    struct htp_sort_chunk_ctx * cctx = mctx->cctx;
    const struct htp_sort_kernel_params * kparams = cctx->kparams;

    uint32_t c0 = i * 2;
    uint32_t c1 = c0 + 1;

    uint32_t count0 = cctx->real_count[c0];
    uint32_t count1 = cctx->real_count[c1];

    size_t slot_size = cctx->phase1_slot_size;
    uint32_t chunk_elems = (uint32_t) kparams->chunk_elems;

    const float *   val0 = (const float *)   (cctx->phase1_base + slot_size * c0);
    const int32_t * idx0 = (const int32_t *) (cctx->phase1_base + slot_size * c0 + chunk_elems * sizeof(float));
    const float *   val1 = (const float *)   (cctx->phase1_base + slot_size * c1);
    const int32_t * idx1 = (const int32_t *) (cctx->phase1_base + slot_size * c1 + chunk_elems * sizeof(float));

    uint32_t out_offset = (2 * i) * chunk_elems;
    float *   out_val = cctx->merge_values  + out_offset;
    int32_t * out_idx = cctx->merge_indices + out_offset;

    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) i);
    merge_runs(val0, idx0, count0, val1, idx1, count1, out_val, out_idx, mctx->asc);
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) i);
}

struct htp_argsort_merge_l2_ctx {
    struct htp_sort_chunk_ctx * cctx;
    bool                        asc;
};

static void htp_argsort_merge_l2_job(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    struct htp_argsort_merge_l2_ctx * mctx = (struct htp_argsort_merge_l2_ctx *) data;
    struct htp_sort_chunk_ctx * cctx = mctx->cctx;
    const struct htp_sort_kernel_params * kparams = cctx->kparams;

    size_t slot_size = cctx->phase1_slot_size;
    uint32_t chunk_elems = (uint32_t) kparams->chunk_elems;

    uint32_t off0 = (4 * i) * chunk_elems;
    uint32_t off1 = (4 * i + 2) * chunk_elems;

    const float *   val0 = cctx->merge_values  + off0;
    const int32_t * idx0 = cctx->merge_indices + off0;
    const float *   val1 = cctx->merge_values  + off1;
    const int32_t * idx1 = cctx->merge_indices + off1;

    uint32_t count0 = cctx->real_count[4*i + 0] + cctx->real_count[4*i + 1];
    uint32_t count1 = cctx->real_count[4*i + 2] + cctx->real_count[4*i + 3];

    uint8_t * slot_base = cctx->phase1_base + (4 * i) * slot_size;
    float *   out_val   = (float *) slot_base;
    int32_t * out_idx   = (int32_t *) (slot_base + 4 * chunk_elems * sizeof(float));

    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) i);
    merge_runs(val0, idx0, count0, val1, idx1, count1, out_val, out_idx, mctx->asc);
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) i);
}

struct htp_sort_multi_row_ctx {
    struct htp_ops_context *              octx;
    const struct htp_sort_kernel_params * kparams;
    uint8_t *                             phase1_base;
    size_t                                phase1_slot_size;
    uint32_t                              row_start;
    uint32_t                              row_end;
    uint32_t                              nrows_per_hvx;
};

struct htp_tensor_row_coord {
    uint32_t i01;
    uint32_t i02;
    uint32_t i03;
};

static inline struct htp_tensor_row_coord init_row_coord(
    uint32_t r,
    uint32_t ne01,
    uint32_t ne02,
    const struct fastdiv_values * div_ne01,
    const struct fastdiv_values * div_ne01_ne02
) {
    uint32_t ne01_ne02 = ne01 * ne02;
    uint32_t i03 = (ne01_ne02 > 0) ? fastdiv(r, div_ne01_ne02) : 0;
    uint32_t rem = (ne01_ne02 > 0) ? (r - i03 * ne01_ne02) : 0;
    uint32_t i02 = (ne01 > 0) ? fastdiv(rem, div_ne01) : 0;
    uint32_t i01 = (ne01 > 0) ? (rem - i02 * ne01) : 0;
    return (struct htp_tensor_row_coord){ i01, i02, i03 };
}

static inline void step_row_coord(struct htp_tensor_row_coord * c, uint32_t ne01, uint32_t ne02) {
    c->i01++;
    if (c->i01 == ne01) {
        c->i01 = 0;
        c->i02++;
        if (c->i02 == ne02) {
            c->i02 = 0;
            c->i03++;
        }
    }
}

static inline size_t coord_offset(struct htp_tensor_row_coord c, size_t nb1, size_t nb2, size_t nb3) {
    return (size_t) c.i01 * nb1 + (size_t) c.i02 * nb2 + (size_t) c.i03 * nb3;
}

static inline void compute_row_sort(
    float * cur_values,
    int32_t * cur_indices,
    uint32_t ne00,
    uint32_t chunk_elems,
    bool is_top_k,
    enum ggml_sort_order order,
    uint32_t k
) {
    if (is_top_k) {
        if (htp_sort_is_small_top_k_scan(is_top_k, ne00, k)) {
            float out_v[64];
            top_k_scan(cur_values, ne00, k, out_v, cur_indices);
        } else if (k > 64 && ne00 >= 256 && k < ne00) {
            top_k_hvx_threshold_desc(cur_values, cur_indices, ne00, k);
        } else if (ne00 == 256 && k > 0 && k <= 32) {
            top_k_small_256_hvx(cur_values, cur_indices, k);
        } else if (ne00 == 32 || ne00 == 64 || ne00 == 128 || ne00 == 256 || ne00 == 512 || ne00 == 1024) {
            switch (ne00) {
                case 32:   sort32_f32_hvx((uint8_t *) cur_values, (uint8_t *) cur_indices, GGML_SORT_ORDER_DESC); break;
                case 64:   sort64_f32_hvx((uint8_t *) cur_values, (uint8_t *) cur_indices, GGML_SORT_ORDER_DESC); break;
                case 128:  sort128_f32_hvx((uint8_t *) cur_values, (uint8_t *) cur_indices, GGML_SORT_ORDER_DESC); break;
                case 256:  sort256_f32_hvx((uint8_t *) cur_values, (uint8_t *) cur_indices, GGML_SORT_ORDER_DESC); break;
                case 512:  sort512_f32_hvx((uint8_t *) cur_values, (uint8_t *) cur_indices, GGML_SORT_ORDER_DESC); break;
                case 1024: sort1024_f32_hvx((uint8_t *) cur_values, (uint8_t *) cur_indices, GGML_SORT_ORDER_DESC); break;
            }
        } else if (ne00 > 0u && ne00 <= 1024u && chunk_elems >= ne00 && chunk_elems <= 1024u &&
                   chunk_elems >= 32u && (chunk_elems & (chunk_elems - 1u)) == 0u) {
            argsort_padded_hvx(cur_values, cur_indices, ne00, chunk_elems / 32u, false);
        } else {
            if (chunk_elems > ne00) {
                hvx_splat_f32_u((uint8_t *)(cur_values + ne00), -INFINITY, chunk_elems - ne00);
            }
            bitonic_sort_vtcm_desc((uint8_t *) cur_values, (uint8_t *) cur_indices, chunk_elems / 32, true);
        }
    } else {
        if (ne00 == 32 || ne00 == 64 || ne00 == 128 || ne00 == 256 || ne00 == 512 || ne00 == 1024) {
            switch (ne00) {
                case 32:   sort32_f32_hvx((uint8_t *) cur_values, (uint8_t *) cur_indices, order); break;
                case 64:   sort64_f32_hvx((uint8_t *) cur_values, (uint8_t *) cur_indices, order); break;
                case 128:  sort128_f32_hvx((uint8_t *) cur_values, (uint8_t *) cur_indices, order); break;
                case 256:  sort256_f32_hvx((uint8_t *) cur_values, (uint8_t *) cur_indices, order); break;
                case 512:  sort512_f32_hvx((uint8_t *) cur_values, (uint8_t *) cur_indices, order); break;
                case 1024: sort1024_f32_hvx((uint8_t *) cur_values, (uint8_t *) cur_indices, order); break;
            }
        } else if (ne00 > 0u && ne00 <= 1024u && chunk_elems >= ne00 && chunk_elems <= 1024u &&
                   chunk_elems >= 32u && (chunk_elems & (chunk_elems - 1u)) == 0u) {
            argsort_padded_hvx(cur_values, cur_indices, ne00, chunk_elems / 32u, order == GGML_SORT_ORDER_ASC);
        } else {
            init_indices_ramp(cur_indices, ne00, 0);
            if (order == GGML_SORT_ORDER_ASC) {
                quicksort_values_indices_asc(cur_values, cur_indices, 0, ne00 - 1);
            } else {
                quicksort_values_indices_desc(cur_values, cur_indices, 0, ne00 - 1);
            }
        }
    }
}

static void htp_sort_multi_row_job(const htp_thread_t * th, unsigned int n, unsigned int ith, void * data) {
    struct htp_sort_multi_row_ctx * mctx = (struct htp_sort_multi_row_ctx *) data;
    struct htp_ops_context * octx = mctx->octx;
    const struct htp_sort_kernel_params * kparams = mctx->kparams;
    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * dst  = octx->dst;

    uint32_t ne00 = src0->ne[0];
    uint32_t ne01 = src0->ne[1];
    uint32_t ne02 = src0->ne[2];

    uint32_t nb01 = src0->nb[1];
    uint32_t nb02 = src0->nb[2];
    uint32_t nb03 = src0->nb[3];

    uint32_t nb1 = dst->nb[1];
    uint32_t nb2 = dst->nb[2];
    uint32_t nb3 = dst->nb[3];

    uint32_t row_start = mctx->row_start;
    uint32_t row_end   = mctx->row_end;
    uint32_t r_start   = row_start + ith * mctx->nrows_per_hvx;
    uint32_t r_end     = MIN(r_start + mctx->nrows_per_hvx, row_end);

    if (r_start >= r_end) return;

    size_t slot_size = mctx->phase1_slot_size;
    size_t spad_offset = ith * slot_size * (size_t) kparams->n_slots;
    uint8_t * hvx_spad = mctx->phase1_base + spad_offset;

    uint32_t chunk_elems = (uint32_t) kparams->chunk_elems;
    float *   values_buf  = (float *) hvx_spad;
    int32_t * indices_buf = (int32_t *) (hvx_spad + chunk_elems * sizeof(float));

    dma_queue * dma_q = th->dma_q;
    struct htp_thread_trace * tr = th->trace;

    bool is_top_k = kparams->is_top_k != 0;
    uint32_t k = dst->ne[0];
    enum ggml_sort_order order = (enum ggml_sort_order) kparams->order;

    const uint32_t src_bytes = ne00 * sizeof(float);
    const uint32_t dst_bytes = (is_top_k ? k : ne00) * sizeof(int32_t);
    const bool stream_scan = is_top_k && htp_sort_is_small_top_k_scan(is_top_k, ne00, k) &&
                             ne00 >= 16384u && chunk_elems >= 16384u && src0->nb[0] == sizeof(float);
    const bool emit_vals = is_top_k && (octx->op_params[15] == HTP_SORT_VARIANT_TOP_K_VALUES) &&
                           (octx->dsts[1] != NULL);

    if (stream_scan) {
        const struct htp_tensor * dst_vals = emit_vals ? octx->dsts[1] : NULL;
        // Reuse the leading k floats of values_buf (in VTCM, 128B aligned) after scan completes
        // to stage top-k values for DMA writeback to dsts[1].
        float * vals_out_vtcm = emit_vals ? values_buf : NULL;
        const uint32_t vals_row_stride = emit_vals ? (k * (uint32_t) sizeof(float)) : 0u;
        struct htp_tensor_row_coord coord = init_row_coord(r_start, ne01, ne02, &kparams->div_ne01, &kparams->div_ne01_ne02);
        for (uint32_t r = r_start; r < r_end; r++) {
            dma_addr_t src_addr = src0->data + coord_offset(coord, nb01, nb02, nb03);
            dma_addr_t dst_addr = dst->data + coord_offset(coord, nb1, nb2, nb3);

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) r);
            top_k_scan_stream_row(dma_q, src_addr, values_buf, ne00, k, vals_out_vtcm, indices_buf);
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) r);

            dma_queue_push(dma_q, dma_make_data(dst_addr, indices_buf), dst_bytes, dst_bytes, dst_bytes, 1);
            if (emit_vals) {
                const dma_addr_t vdst_addr = dst_vals->data + (dma_addr_t) r * vals_row_stride;
                dma_queue_push(dma_q, dma_make_data(vdst_addr, vals_out_vtcm), vals_row_stride, vals_row_stride, vals_row_stride, 1);
            }
            dma_queue_flush(dma_q);
            step_row_coord(&coord, ne01, ne02);
        }
    } else if (kparams->n_slots == 2) {
        struct htp_tensor_row_coord prime_coord = init_row_coord(r_start, ne01, ne02, &kparams->div_ne01, &kparams->div_ne01_ne02);
        for (uint32_t r = r_start, spad_idx = 0; r < r_end && spad_idx < 2; r++, spad_idx++) {
            uint8_t * cur_spad = hvx_spad + spad_idx * slot_size;
            float *   cur_values  = (float *) cur_spad;
            int32_t * cur_indices = (int32_t *) (cur_spad + chunk_elems * sizeof(float));

            dma_addr_t dst_addr = dst->data + coord_offset(prime_coord, nb1, nb2, nb3);
            dma_addr_t src_addr = src0->data + coord_offset(prime_coord, nb01, nb02, nb03);

            // Dummy dst writeback to establish queue ordering
            dma_queue_push(dma_q, dma_make_data(dst_addr, cur_indices),
                           dst_bytes, dst_bytes, dst_bytes, 0);

            // Prefetch input row
            dma_queue_push(dma_q, dma_make_data(cur_values, src_addr),
                           src_bytes, src_bytes, src_bytes, 1);

            step_row_coord(&prime_coord, ne01, ne02);
        }

        struct htp_tensor_row_coord dst_coord = init_row_coord(r_start, ne01, ne02, &kparams->div_ne01, &kparams->div_ne01_ne02);
        struct htp_tensor_row_coord next_src_coord = init_row_coord(r_start + 2, ne01, ne02, &kparams->div_ne01, &kparams->div_ne01_ne02);

        for (uint32_t r = r_start; r < r_end; r++) {
            uint32_t cur_slot = (r - r_start) & 1;
            uint8_t * cur_spad = hvx_spad + cur_slot * slot_size;
            float *   cur_values  = (float *) cur_spad;
            int32_t * cur_indices = (int32_t *) (cur_spad + chunk_elems * sizeof(float));

            // Wait for previous writeback of this slot to complete
            dma_queue_pop(dma_q);

            // Wait for input row DMA read into this slot to complete
            dma_queue_pop(dma_q);

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) r);
            compute_row_sort(cur_values, cur_indices, ne00, chunk_elems, is_top_k, order, k);
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) r);

            // Push writeback of current slot
            dma_addr_t dst_addr = dst->data + coord_offset(dst_coord, nb1, nb2, nb3);
            dma_queue_push(dma_q, dma_make_data(dst_addr, cur_indices),
                           dst_bytes, dst_bytes, dst_bytes, 1);
            step_row_coord(&dst_coord, ne01, ne02);

            // Prefetch next row into this slot
            const uint32_t next_row = r + 2;
            if (next_row < r_end) {
                dma_addr_t next_src_addr = src0->data + coord_offset(next_src_coord, nb01, nb02, nb03);
                dma_queue_push(dma_q, dma_make_data(cur_values, next_src_addr),
                               src_bytes, src_bytes, src_bytes, 1);
                step_row_coord(&next_src_coord, ne01, ne02);
            }
        }

        dma_queue_flush(dma_q);
    } else {
        struct htp_tensor_row_coord coord = init_row_coord(r_start, ne01, ne02, &kparams->div_ne01, &kparams->div_ne01_ne02);
        for (uint32_t r = r_start; r < r_end; r++) {
            dma_addr_t src_addr = src0->data + coord_offset(coord, nb01, nb02, nb03);
            dma_addr_t dst_addr = dst->data + coord_offset(coord, nb1, nb2, nb3);

            dma_sync_read(dma_q, values_buf, src_addr, src_bytes);

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) r);
            compute_row_sort(values_buf, indices_buf, ne00, chunk_elems, is_top_k, order, k);
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) r);

            dma_sync_write(dma_q, dst_addr, indices_buf, dst_bytes);
            step_row_coord(&coord, ne01, ne02);
        }
    }
}

struct htp_sort_tiled_ctx {
    struct htp_ops_context *              octx;
    const struct htp_sort_kernel_params * kparams;
    uint8_t *                             phase1_base;
    size_t                                phase1_slot_size;
    size_t                                tile_vals_bytes;
    size_t                                tile_idxs_bytes;
    size_t                                merge_bytes;
    uint32_t *                            merge_keys;
    int32_t *                             merge_idxs;
    uint32_t                              row_start;
    uint32_t                              row_end;
    uint32_t                              nrows_per_hvx;
};

static void htp_sort_tiled_single_row_job(const htp_thread_t * th, unsigned int n, unsigned int ith, void * data) {
    struct htp_sort_tiled_ctx * tctx = (struct htp_sort_tiled_ctx *) data;
    const struct htp_ops_context * octx = tctx->octx;
    const struct htp_sort_kernel_params * kparams = tctx->kparams;
    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * dst  = octx->dst;

    const uint32_t ne00       = src0->ne[0];
    const uint32_t k          = dst->ne[0];
    const uint32_t tile_elems = kparams->chunk_elems;
    const uint32_t n_tiles    = kparams->n_chunks;
    const uint32_t local_k    = MIN(k, tile_elems);

    const uint32_t per = (n_tiles + n - 1u) / n;
    const uint32_t t0  = ith * per;
    const uint32_t t1  = MIN(t0 + per, n_tiles);
    if (t0 >= t1) {
        return;
    }

    uint8_t * spad      = tctx->phase1_base + (size_t) ith * tctx->phase1_slot_size;
    float *   tile_vals = (float *) spad;
    int32_t * tile_idxs = (int32_t *) (spad + tctx->tile_vals_bytes);
    struct htp_thread_trace * tr = th->trace;

    for (uint32_t t = t0; t < t1; ++t) {
        const uint32_t tile_base = t * tile_elems;
        const uint32_t tile_n    = (tile_base < ne00) ? MIN(tile_elems, ne00 - tile_base) : 0u;
        const uint32_t cnt       = MIN(local_k, tile_n);
        uint32_t * dst_k         = tctx->merge_keys + (size_t) t * local_k;
        int32_t *  dst_i         = tctx->merge_idxs + (size_t) t * local_k;

        if (tile_n > 0u) {
            const dma_addr_t src_addr = src0->data + (dma_addr_t) tile_base * sizeof(float);
            dma_sync_read(th->dma_q, tile_vals, src_addr, tile_n * sizeof(float));

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) t);
            uint32_t min_k = 0u, max_k = 0u;
            top_k_f32_to_key_u32_buf(tile_vals, NULL, tile_n, &min_k, &max_k);
            const uint32_t * keys = (const uint32_t *) tile_vals;
            if (cnt < tile_n) {
                top_k_hvx_threshold_keys_desc((uint32_t *) tile_vals, tile_idxs, NULL, tile_n, cnt, min_k, max_k);
                for (uint32_t j = 0u; j < cnt; ++j) {
                    const uint32_t loc = (uint32_t) tile_idxs[j];
                    dst_k[j] = keys[loc];
                    dst_i[j] = (int32_t) (tile_base + loc);
                }
            } else {
                for (uint32_t j = 0u; j < cnt; ++j) {
                    dst_k[j] = keys[j];
                    dst_i[j] = (int32_t) (tile_base + j);
                }
            }
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) t);
        }
        for (uint32_t j = cnt; j < local_k; ++j) {
            dst_k[j] = 0u;
            dst_i[j] = 0;
        }
    }
}

static void htp_sort_tiled_multi_row_job(const htp_thread_t * th, unsigned int n, unsigned int ith, void * data) {
    (void) n;
    struct htp_sort_tiled_ctx * tctx = (struct htp_sort_tiled_ctx *) data;
    const struct htp_ops_context * octx = tctx->octx;
    const struct htp_sort_kernel_params * kparams = tctx->kparams;
    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * dst  = octx->dst;

    const uint32_t r_start = tctx->row_start + ith * tctx->nrows_per_hvx;
    const uint32_t r_end   = MIN(r_start + tctx->nrows_per_hvx, tctx->row_end);
    if (r_start >= r_end) {
        return;
    }

    const uint32_t ne00       = src0->ne[0];
    const uint32_t ne01       = src0->ne[1];
    const uint32_t ne02       = src0->ne[2];
    const uint32_t k          = dst->ne[0];
    const uint32_t tile_elems = kparams->chunk_elems;
    const uint32_t n_tiles    = kparams->n_chunks;
    const uint32_t local_k    = MIN(k, tile_elems);

    uint8_t *  spad      = tctx->phase1_base + (size_t) ith * tctx->phase1_slot_size;
    float *    tile_vals = (float *) spad;
    int32_t *  tile_idxs = (int32_t *) (spad + tctx->tile_vals_bytes);
    uint32_t * cand_keys = (uint32_t *) (spad + tctx->tile_vals_bytes + tctx->tile_idxs_bytes);
    int32_t *  cand_idxs = (int32_t *) (spad + tctx->tile_vals_bytes + tctx->tile_idxs_bytes + tctx->merge_bytes);

    dma_queue * dma_q = th->dma_q;
    struct htp_thread_trace * tr = th->trace;

    struct htp_tensor_row_coord coord = init_row_coord(
        r_start, ne01, ne02, &kparams->div_ne01, &kparams->div_ne01_ne02);

    for (uint32_t r = r_start; r < r_end; ++r) {
        const dma_addr_t row_src = src0->data + coord_offset(coord, src0->nb[1], src0->nb[2], src0->nb[3]);
        const dma_addr_t row_dst = dst->data  + coord_offset(coord, dst->nb[1],  dst->nb[2],  dst->nb[3]);

        uint32_t cand_cnt = 0u;
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) r);
        for (uint32_t t = 0u; t < n_tiles; ++t) {
            const uint32_t tile_base = t * tile_elems;
            if (tile_base >= ne00) {
                break;
            }
            const uint32_t tile_n = MIN(tile_elems, ne00 - tile_base);
            const uint32_t cnt    = MIN(local_k, tile_n);

            dma_sync_read(dma_q, tile_vals, row_src + (dma_addr_t) tile_base * sizeof(float), tile_n * sizeof(float));

            uint32_t min_k = 0u, max_k = 0u;
            top_k_f32_to_key_u32_buf(tile_vals, NULL, tile_n, &min_k, &max_k);
            const uint32_t * keys = (const uint32_t *) tile_vals;
            if (cnt < tile_n) {
                top_k_hvx_threshold_keys_desc((uint32_t *) tile_vals, tile_idxs, NULL, tile_n, cnt, min_k, max_k);
                for (uint32_t j = 0u; j < cnt; ++j) {
                    const uint32_t loc = (uint32_t) tile_idxs[j];
                    cand_keys[cand_cnt] = keys[loc];
                    cand_idxs[cand_cnt] = (int32_t) (tile_base + loc);
                    cand_cnt++;
                }
            } else {
                for (uint32_t j = 0u; j < cnt; ++j) {
                    cand_keys[cand_cnt] = keys[j];
                    cand_idxs[cand_cnt] = (int32_t) (tile_base + j);
                    cand_cnt++;
                }
            }
        }
        top_k_tiled_stage2_merge(cand_keys, cand_idxs, tile_idxs, cand_cnt, k);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) r);

        dma_sync_write(dma_q, row_dst, tile_idxs, k * sizeof(int32_t));
        step_row_coord(&coord, ne01, ne02);
    }
}

static int op_sort_tiled_top_k(
        struct htp_ops_context * octx,
        const struct htp_sort_kernel_params * kparams,
        uint32_t total_rows,
        uint32_t row_start,
        uint32_t row_end) {
    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * dst  = octx->dst;
    const uint32_t k               = dst->ne[0];
    const uint32_t tile_elems      = kparams->chunk_elems;
    const uint32_t n_tiles         = kparams->n_chunks;
    const uint32_t merge_elems     = kparams->merge_elems;
    const uint32_t n_hvx           = kparams->n_hvx;

    if (src0->nb[0] != sizeof(float) || dst->nb[0] != sizeof(int32_t) ||
        tile_elems == 0u || n_tiles == 0u || k == 0u || k >= src0->ne[0]) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    struct htp_sort_vtcm_layout layout;
    htp_sort_tiled_vtcm_layout_build(&layout, total_rows, tile_elems, n_tiles, k, merge_elems, n_hvx);
    if (octx->ctx->vtcm_size < layout.total_bytes) {
        FARF(ERROR, "sort_tiled: VTCM size too small. Needed %zu, have %zu", layout.total_bytes, octx->ctx->vtcm_size);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    uint8_t * vtcm_base = (uint8_t *) octx->ctx->vtcm_base;
    struct htp_sort_tiled_ctx tctx;
    memset(&tctx, 0, sizeof(tctx));
    tctx.octx             = octx;
    tctx.kparams          = kparams;
    tctx.phase1_base      = VTCM_LAYOUT_PTR(uint8_t,  vtcm_base, layout.off_phase1);
    tctx.phase1_slot_size = layout.phase1_slot_size;
    tctx.tile_vals_bytes  = (((size_t) tile_elems * sizeof(float)) + 127u) & ~(size_t) 127u;
    tctx.tile_idxs_bytes  = (((size_t) k * sizeof(int32_t)) + 127u) & ~(size_t) 127u;
    tctx.merge_bytes      = (((size_t) merge_elems * sizeof(uint32_t)) + 127u) & ~(size_t) 127u;

    if (total_rows == 1u) {
        tctx.merge_keys = VTCM_LAYOUT_PTR(uint32_t, vtcm_base, layout.off_merge_values);
        tctx.merge_idxs = VTCM_LAYOUT_PTR(int32_t,  vtcm_base, layout.off_merge_indices);
        const uint32_t n_workers = MIN(n_hvx, n_tiles);
        work_queue_run(octx->ctx->hvx_queue, htp_sort_tiled_single_row_job, &tctx, n_workers);

        const uint32_t local_k     = MIN(k, tile_elems);
        const uint32_t total_cands = n_tiles * local_k;
        int32_t * out_idxs         = (int32_t *) tctx.phase1_base;

        struct htp_thread_trace * tr = &octx->ctx->trace[0];
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, 0);
        top_k_tiled_stage2_merge(tctx.merge_keys, tctx.merge_idxs, out_idxs, total_cands, k);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, 0);

        dma_sync_write(octx->ctx->dma[0], dst->data, out_idxs, k * sizeof(int32_t));
        return HTP_STATUS_OK;
    }

    const uint32_t nrows     = row_end - row_start;
    const uint32_t n_workers = MIN(n_hvx, nrows);
    tctx.row_start           = row_start;
    tctx.row_end             = row_end;
    tctx.nrows_per_hvx       = (nrows + n_workers - 1u) / n_workers;
    work_queue_run(octx->ctx->hvx_queue, htp_sort_tiled_multi_row_job, &tctx, n_workers);
    return HTP_STATUS_OK;
}

static int op_sort_common(struct htp_ops_context * octx, bool is_top_k) {
    if (is_top_k) {
        if (octx->op_params[15] == HTP_SORT_VARIANT_MOE_ROUTER) {
            return execute_op_moe_router(octx);
        }
        if (octx->op_params[15] == HTP_SORT_VARIANT_MULTI_CONCAT) {
            return execute_op_topk_multi_concat(octx);
        }
    }

    if (octx->src[0]->type != HTP_TYPE_F32) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * dst  = octx->dst;

    if (htp_tensor_is_extended(src0) || htp_tensor_is_extended(dst)) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const uint32_t total_rows = src0->ne[1] * src0->ne[2] * src0->ne[3];
    const size_t dst_row_size = dst->ne[0] * sizeof(int32_t);

    uint32_t row_start = 0;
    uint32_t row_end   = total_rows;
    if (octx->ctx->mdev.count > 1) {
        uint32_t rows_per_chunk = 0;
        htp_tensor_mdev_rows_per_chunk(dst, sizeof(int32_t), (uint32_t) dst_row_size, &rows_per_chunk);
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(
            total_rows, rows_per_chunk, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        row_start = range.start;
        row_end   = range.start + range.count;
    }

    const uint32_t nrows = row_end - row_start;
    if (nrows == 0) {
        return HTP_STATUS_OK;
    }

    uint32_t ne00 = src0->ne[0];
    uint32_t k    = dst->ne[0];

    const struct htp_sort_kernel_params * kparams = (const struct htp_sort_kernel_params *) octx->kernel_params;

    if (!htp_ops_context_set_n_hvx(octx, kparams->n_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    if (is_top_k && kparams->tiled_mode) {
        return op_sort_tiled_top_k(octx, kparams, total_rows, row_start, row_end);
    }

    struct htp_sort_vtcm_layout layout;
    const bool compact_indices = total_rows > 1 && htp_sort_is_small_top_k_scan(is_top_k, ne00, k);
    htp_sort_vtcm_layout_build(&layout,
                               total_rows,
                               (uint32_t) kparams->chunk_elems,
                               (uint32_t) kparams->n_chunks,
                               (uint32_t) kparams->merge_elems,
                               (uint32_t) kparams->n_hvx,
                               (uint32_t) kparams->n_slots,
                               compact_indices);

    if (octx->ctx->vtcm_size < layout.total_bytes) {
        FARF(ERROR, "sort: VTCM size too small. Needed %zu, have %zu", layout.total_bytes, octx->ctx->vtcm_size);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    uint8_t * vtcm_base     = (uint8_t *) octx->ctx->vtcm_base;
    uint8_t * phase1_base   = VTCM_LAYOUT_PTR(uint8_t, vtcm_base, layout.off_phase1);
    float *   merge_values  = VTCM_LAYOUT_PTR(float,   vtcm_base, layout.off_merge_values);
    int32_t * merge_indices = VTCM_LAYOUT_PTR(int32_t, vtcm_base, layout.off_merge_indices);

    if (total_rows == 1 && kparams->n_chunks > 1) {
        struct htp_sort_chunk_ctx cctx;
        cctx.octx             = octx;
        cctx.kparams          = kparams;
        cctx.phase1_base      = phase1_base;
        cctx.phase1_slot_size = layout.phase1_slot_size;
        cctx.merge_values     = merge_values;
        cctx.merge_indices    = merge_indices;
        memset(cctx.real_count, 0, sizeof(cctx.real_count));

        work_queue_run(octx->ctx->hvx_queue, htp_sort_chunk_job, &cctx, (uint32_t) kparams->n_chunks);

        if (is_top_k) {
            uint32_t chunk_elems = (uint32_t) kparams->chunk_elems;
            uint32_t local_k     = MIN(k, chunk_elems);

            if (k == 1 && ne00 >= 128*1024) {
                float *   cand_vals = merge_values;
                int32_t * cand_idxs = merge_indices;
                float best_val = cand_vals[0];
                int32_t best_idx = cand_idxs[0];
                for (int32_t c = 1; c < kparams->n_chunks; c++) {
                    if (cand_vals[c] > best_val) {
                        best_val = cand_vals[c];
                        best_idx = cand_idxs[c];
                    }
                }
                int32_t * dst_ptr = (int32_t *) dst->data;
                dst_ptr[0] = best_idx;
                return HTP_STATUS_OK;
            }

            uint32_t total_candidates = (uint32_t) kparams->n_chunks * local_k;
            float *   cand_vals = merge_values;
            int32_t * cand_idxs = merge_indices;
            uint32_t merge_elems = (uint32_t) kparams->merge_elems;

            if (merge_elems > total_candidates) {
                hvx_splat_f32_u((uint8_t *) (cand_vals + total_candidates), -INFINITY, merge_elems - total_candidates);
                for (uint32_t j = total_candidates; j < merge_elems; j++) {
                    cand_idxs[j] = 0;
                }
            }

            struct htp_thread_trace * tr = &octx->ctx->trace[0];
            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, 0);
            bitonic_sort_vtcm_desc((uint8_t *) cand_vals, (uint8_t *) cand_idxs, merge_elems / 32, false);
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, 0);
            dma_sync_write(octx->ctx->dma[0], dst->data, cand_idxs, k * sizeof(int32_t));
        } else {
            bool asc = kparams->order == GGML_SORT_ORDER_ASC;
            if (kparams->n_chunks == 8) {
                struct htp_argsort_merge_l1_ctx l1ctx = { &cctx, asc };
                work_queue_run(octx->ctx->hvx_queue, htp_argsort_merge_l1_job, &l1ctx, 4);

                struct htp_argsort_merge_l2_ctx l2ctx = { &cctx, asc };
                work_queue_run(octx->ctx->hvx_queue, htp_argsort_merge_l2_job, &l2ctx, 2);

                size_t slot_size = layout.phase1_slot_size;
                uint32_t chunk_elems = (uint32_t) kparams->chunk_elems;

                const float *   val0 = (const float *) phase1_base;
                const int32_t * idx0 = (const int32_t *) (phase1_base + 4 * chunk_elems * sizeof(float));
                const float *   val1 = (const float *) (phase1_base + 4 * slot_size);
                const int32_t * idx1 = (const int32_t *) (phase1_base + 4 * slot_size + 4 * chunk_elems * sizeof(float));

                uint32_t n01 = cctx.real_count[0] + cctx.real_count[1] + cctx.real_count[2] + cctx.real_count[3];
                uint32_t n23 = cctx.real_count[4] + cctx.real_count[5] + cctx.real_count[6] + cctx.real_count[7];

                int32_t * final_idx = merge_indices;
                struct htp_thread_trace * tr = &octx->ctx->trace[0];
                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, 0);
                merge_runs(val0, idx0, n01, val1, idx1, n23, NULL, final_idx, asc);
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, 0);
                dma_sync_write(octx->ctx->dma[0], dst->data, final_idx, ne00 * sizeof(int32_t));
            } else if (kparams->n_chunks == 4) {
                struct htp_argsort_merge_l1_ctx l1ctx = { &cctx, asc };
                work_queue_run(octx->ctx->hvx_queue, htp_argsort_merge_l1_job, &l1ctx, 2);

                uint32_t chunk_elems = (uint32_t) kparams->chunk_elems;
                uint32_t n01 = cctx.real_count[0] + cctx.real_count[1];
                uint32_t n23 = cctx.real_count[2] + cctx.real_count[3];

                const float *   val01 = merge_values;
                const int32_t * idx01 = merge_indices;
                const float *   val23 = merge_values  + 2 * chunk_elems;
                const int32_t * idx23 = merge_indices + 2 * chunk_elems;

                int32_t * final_idx = (int32_t *) phase1_base;
                struct htp_thread_trace * tr = &octx->ctx->trace[0];
                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, 0);
                merge_runs(val01, idx01, n01, val23, idx23, n23, NULL, final_idx, asc);
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, 0);
                dma_sync_write(octx->ctx->dma[0], dst->data, final_idx, ne00 * sizeof(int32_t));
            } else if (kparams->n_chunks == 2) {
                size_t slot_size = layout.phase1_slot_size;
                uint32_t chunk_elems = (uint32_t) kparams->chunk_elems;

                const float *   val0 = (const float *)   (phase1_base);
                const int32_t * idx0 = (const int32_t *) (phase1_base + chunk_elems * sizeof(float));
                const float *   val1 = (const float *)   (phase1_base + slot_size);
                const int32_t * idx1 = (const int32_t *) (phase1_base + slot_size + chunk_elems * sizeof(float));

                int32_t * final_idx = merge_indices;
                struct htp_thread_trace * tr = &octx->ctx->trace[0];
                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, 0);
                merge_runs(val0, idx0, cctx.real_count[0], val1, idx1, cctx.real_count[1], NULL, final_idx, asc);
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, 0);
                dma_sync_write(octx->ctx->dma[0], dst->data, final_idx, ne00 * sizeof(int32_t));
            } else {
                uint32_t chunk_elems = (uint32_t) kparams->chunk_elems;
                int32_t * final_idx = (int32_t *) (phase1_base + chunk_elems * sizeof(float));
                dma_sync_write(octx->ctx->dma[0], dst->data, final_idx, ne00 * sizeof(int32_t));
            }
        }
        return HTP_STATUS_OK;
    }

    // Fast batched-DMA path for small contiguous 256-element multi-row TOP_K (e.g. MoE router
    // and lookahead TOP_K 256:6, k <= 32). One 1D DMA read pulls all rows into VTCM, rows write
    // to disjoint 128B-aligned VTCM output slots (eliminating L2-line rows_per_chunk serialization
    // and false sharing), and one 2D DMA write emits all rows to DDR.
    if (is_top_k && octx->ctx->mdev.count <= 1 && ne00 == 256u && k > 0u && k <= 32u &&
        nrows >= 1u && nrows <= 16u &&
        src0->nb[0] == sizeof(float) && src0->nb[1] == 256u * sizeof(float) &&
        (src0->ne[2] <= 1u || src0->nb[2] == src0->ne[1] * src0->nb[1]) &&
        (src0->ne[3] <= 1u || src0->nb[3] == src0->ne[2] * src0->nb[2]) &&
        dst->nb[0] == sizeof(int32_t) && dst->nb[1] == k * sizeof(int32_t) &&
        (dst->ne[2] <= 1u || dst->nb[2] == dst->ne[1] * dst->nb[1]) &&
        (dst->ne[3] <= 1u || dst->nb[3] == dst->ne[2] * dst->nb[2])) {
        const size_t vals_bytes = (size_t) nrows * 256u * sizeof(float);
        const size_t idxs_off   = (vals_bytes + 127u) & ~(size_t) 127u;
        const size_t need_vtcm  = idxs_off + (size_t) nrows * 128u;
        if (need_vtcm <= octx->ctx->vtcm_size) {
            float *   vtcm_vals = (float *) vtcm_base;
            int32_t * vtcm_idxs = (int32_t *) (vtcm_base + idxs_off);
            dma_queue * dma0 = octx->ctx->dma[0];

            dma_sync_read(dma0, vtcm_vals, src0->data, vals_bytes);

            if (nrows == 1u) {
                struct htp_thread_trace * tr = &octx->ctx->trace[0];
                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, 0);
                top_k_small_256_hvx(vtcm_vals, vtcm_idxs, k);
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, 1);
            } else {
                const uint32_t n_workers = MIN(nrows, octx->n_hvx);
                struct htp_topk_256_batch_ctx bctx = { vtcm_vals, vtcm_idxs, nrows, k };
                work_queue_run(octx->ctx->hvx_queue, htp_topk_256_batch_job, &bctx, n_workers);
            }

            const uint32_t row_out_bytes = k * (uint32_t) sizeof(int32_t);
            dma_queue_push(dma0, dma_make_data(dst->data, vtcm_idxs),
                           row_out_bytes, 128u, row_out_bytes, nrows);
            dma_queue_pop(dma0);
            return HTP_STATUS_OK;
        }
    }

    struct htp_sort_multi_row_ctx mctx;
    mctx.octx             = octx;
    mctx.kparams          = kparams;
    mctx.phase1_base      = phase1_base;
    mctx.phase1_slot_size = layout.phase1_slot_size;
    mctx.row_start        = row_start;
    mctx.row_end          = row_end;

    uint32_t dr = fastdiv(nrows + octx->n_hvx - 1, &octx->n_hvx_div);
    if (octx->ctx->mdev.count > 1) {
        // Multi-device row partitions keep dst_row_bytes 128B-aligned; single-device workers
        // write dst strictly via HW DMA (exempt from CPU L2 128B cache-line sharing), so
        // non-128B-aligned k (e.g. QSA k=514 = 2056 B) stays fully parallel across M rows.
        uint32_t dst_row_bytes = (uint32_t) dst_row_size;
        uint32_t rows_per_chunk = 0;
        htp_tensor_mdev_rows_per_chunk(dst, sizeof(int32_t), dst_row_bytes, &rows_per_chunk);
        if (rows_per_chunk > 1) {
            dr = hex_round_up(dr, rows_per_chunk);
        }
    }
    mctx.nrows_per_hvx = dr;

    work_queue_run(octx->ctx->hvx_queue, htp_sort_multi_row_job, &mctx, octx->n_hvx);

    return HTP_STATUS_OK;
}

int op_argsort(struct htp_ops_context * octx) {
    return op_sort_common(octx, false);
}

int op_top_k(struct htp_ops_context * octx) {
    return op_sort_common(octx, true);
}
