#include "htp-kparams-internal.h"
#include "ggml-hexagon-config.h"
#include "ggml-hexagon-elastic.h"
#include "htp-mm-dispatch.h"
#include "htp/moe-down.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cstring>

ggml_hexagon_int_hmx_config opt_int_hmx;

bool htp_matmul_can_collapse(const struct ggml_tensor * src0, const struct ggml_tensor * src1, const struct ggml_tensor * dst) {
    size_t s1, sd;
    return (dst->op == GGML_OP_MUL_MAT || dst->op == GGML_OP_ADD) &&
           src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] * src1->ne[3] > 1 &&
           src1->nb[0] == ggml_type_size(src1->type) && htp_rows_stride(src1->ne, src1->nb, &s1) &&
           dst->nb[0] == ggml_type_size(dst->type) && htp_rows_stride(dst->ne, dst->nb, &sd);
}

ggml_tensor htp_tensor_collapse_rows(const struct ggml_tensor * t) {
    size_t stride = 0;
    htp_rows_stride(t->ne, t->nb, &stride);
    ggml_tensor c = *t;
    c.ne[1] = t->ne[1] * t->ne[2] * t->ne[3];
    c.ne[2] = 1;
    c.ne[3] = 1;
    c.nb[1] = stride;
    c.nb[2] = c.nb[1] * c.ne[1];
    c.nb[3] = c.nb[2];
    return c;
}

static int htp_matmul_dense_hvx_override() {
    return ggml_hexagon_cfg_resolve_mm_dense_hvx_max_rows(opt_mm_dense_hvx_max_rows);
}

static bool htp_matmul_is_hmx_eligible(
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst,
    bool is_matmul_id,
    bool is_batched,
    int dense_hmx_min_rows = HTP_MM_HMX_MIN_NROWS
) {
    if (src1->type != GGML_TYPE_F32 && (src1->type != GGML_TYPE_F16 || is_matmul_id)) {
        return false;
    }

    const int ne00  = src0->ne[0];
    const int ne01  = src0->ne[1];
    const int ne11  = src1->ne[1];
    const int ne12  = src1->ne[2];
    const int wtype = src0->type;

    if (ggml_hexagon_tensor_is_q3k_compact(src0) &&
            (!is_matmul_id || ne00 > (int) HTP_MM_HMX_ROUTED_MAX_K ||
             src1->view_offs % 128 != 0 || src1->nb[0] != sizeof(float) ||
             (ne11 > 1 && src1->nb[1] % 128 != 0) || src1->nb[2] % 128 != 0 ||
             (dst && dst->view_offs % 128 != 0))) {
        return false;
    }

    if (ne01 % HTP_TENSOR_TILE_N_ROWS != 0 && is_matmul_id) {
        return false;
    }

    if (!htp_is_tiled_weight_type((ggml_type) wtype)) {
        return false;
    }

    const bool is_tiled = ggml_hexagon_tensor_will_tile(src0);
    if (ne00 % HTP_TENSOR_TILE_N_COLS != 0 &&
            (!is_tiled || ggml_is_quantized((ggml_type) wtype) || is_matmul_id)) {
        return false;
    }

    // Default-off numerical probe: only the first attention layer's T4
    // indexer score shape. Wide prefill and warmup T2 retain their dispatch.
    if (opt_q4_indexer_numerics == 2 && !is_matmul_id && std::strcmp(src0->name, "indexer_k-3") == 0 &&
            std::strncmp(src1->name, "indexer_q-3", 11) == 0 && ne00 == 128 && ne11 == 16) {
        return false;
    }

    if (ggml_is_quantized((ggml_type) wtype) && !is_tiled) {
        return false;
    }
    if (!is_matmul_id && is_batched && is_tiled) {
        return false;
    }

    if (src0->nb[0] > src0->nb[1] || src1->nb[0] > src1->nb[1]) {
        return false;
    }

    // Single-row untiled weights (e.g. shared-expert gate [K, 1] F32) suffer severe
    // 32x32 HMX tile padding waste and prevent HVX MUL_MAT+SIGMOID / FFN_SWIGLU_SGATE fusion.
    if (!is_matmul_id && !is_tiled && ne01 == 1) {
        return false;
    }

    const int m = is_matmul_id ? ne12 : ne11;
    // Quantized HVX matmul kernels only implement F32->Q8 activation packing, so
    // dense tiled quantized matmuls with F16 activations must be eligible for HMX
    // down to m == 1 (or declined when HMX is unavailable).
    const bool force_hmx_quant_f16 = !is_matmul_id && is_tiled &&
                                     src1->type == GGML_TYPE_F16 &&
                                     ggml_is_quantized((ggml_type) wtype);
    const int min_rows = is_matmul_id ? HTP_MM_HMX_MIN_NROWS : dense_hmx_min_rows;
    if (!force_hmx_quant_f16 && m <= min_rows) {
        return false;
    }

    return true;
}

static bool htp_kparams_solve_hmx_mm(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * act,
    const struct ggml_tensor * dst,
    int wtype,
    int ne00_padded,
    int ne01_padded,
    int ne02,
    int ne11,
    int ne12,
    int ne11_padded,
    bool is_matmul_id,
    bool is_batched,
    size_t src2_size,
    size_t vtcm_budget,
    struct htp_mm_kernel_params * kparams,
    uint32_t registry_slots = 0
) {
    const bool     is_tiled          = ggml_hexagon_tensor_will_tile(src0);
    const int      aligned_tile_size = is_tiled ? htp_tensor_get_tile_padded_size(wtype) : 0;
    const int      n_hvx             = (int) htp_session_n_hvx(sess);
    const uint32_t mdev_count        = htp_session_mdev_count(sess);
    const int      ne10              = act->ne[0];

    int m_for_solver        = ne11;
    int m_for_solver_padded = ne11_padded;
    if (!is_matmul_id && mdev_count > 1 && ((uint32_t) ne11 >= mdev_count)) {
        const bool dst_row_split = dst ? htp_can_row_partition(dst) : true;
        const bool act_row_split = htp_can_row_partition(act);
        if (dst_row_split && act_row_split) {
            m_for_solver        = (ne11 + (int) mdev_count - 1) / (int) mdev_count;
            m_for_solver_padded = hex_round_up(std::max(m_for_solver, 32), 32);
        }
    }
    bool pipeline             = is_matmul_id ? false : htp_mm_hmx_pipeline(m_for_solver);
    const bool is_batched_val = is_matmul_id ? false : is_batched;
    const int  group_size     = (ne02 > 0 ? ne12 / ne02 : 1);

    size_t m_chunk = 0;
    size_t n_chunk = 0;
    size_t vtcm_size = 0;
    bool use_grouped = false;
    int act_hvx_selected = 0;

    if (is_batched_val && wtype == GGML_TYPE_F16 && !is_tiled && group_size > 1) {
        if (htp_mm_hmx_solve_batched_params(wtype, ne00_padded, ne01_padded, m_for_solver, group_size, n_hvx, pipeline, src2_size, vtcm_budget, &m_chunk, &n_chunk, &act_hvx_selected, &vtcm_size)) {
            use_grouped = true;
        }
    }

    if (is_matmul_id && ggml_hexagon_tensor_is_q3k_compact(src0)) {
        // Routed chunks are selected from the actual expert counts on the DSP.
        // Admission and the DSP fallback share the same minimum serial layout.
        m_chunk = HTP_MM_HMX_TILE_N_ROWS;
        n_chunk = HTP_MM_HMX_TILE_N_COLS;
        act_hvx_selected = n_hvx;
        vtcm_size = htp_mm_hmx_get_2d_vtcm_size(wtype, ne00_padded, m_chunk, n_chunk,
                                               false, 0, aligned_tile_size, 0);
        if (act_hvx_selected <= 0 || vtcm_size > vtcm_budget) {
            return false;
        }
    } else if (!use_grouped) {
        // Enable double-buffered DMA/dequant/HMX/store pipelining for small-M dense HMX (T=5..32)
        // when it fits VTCM, with automatic fallback to serial HMX if VTCM is insufficient.
        if (!is_matmul_id && !pipeline) {
            if (opt_hmx_smallm_pipeline) {
                pipeline = true;
            }
        }
        int m_id_rows = 0;
        if (dst && is_matmul_id) {
            const int n_experts = ne02 > 0 ? ne02 : 1;
            const size_t total_expert_rows = (size_t) dst->ne[1] * dst->ne[2];
            int m_per_expert = (int) ((total_expert_rows + n_experts - 1) / n_experts);
            if (mdev_count > 1 && htp_can_row_partition(dst)) {
                m_per_expert = (m_per_expert + (int) mdev_count - 1) / (int) mdev_count;
            }
            m_id_rows = hex_round_up(std::max(m_per_expert, 32), 32);
        }
        size_t solve_vtcm_budget = vtcm_budget;
        // On >8 MiB VTCM devices (e.g. 12 MiB v85), narrow-M (<= 32) pipelined
        // dense HMX ops with K >= 2048 suffer oversized A0 prologue chunks and
        // starve VTCM pinning headroom when n_chunk expands to fill all 12 MiB
        // (e.g. ffn_down K=6144 gets n_chunk=352..384 < 512 so nc0 shrink never
        // triggers, and N=256 K=8192 Q2_K collapses to 1 serial chunk). Capping
        // to 3.5 MiB for narrow-N (<= 512) at K >= 8192 keeps 4 chunks in flight
        // (n_chunk=64), while 6 MiB caps K >= 2048 wider-N up to 16384 (leaving
        // wide lm_head N > 16384 uncapped at full 12 MiB steady-state throughput).
        if (!is_matmul_id && pipeline && m_for_solver <= 32 &&
                ne00_padded >= 2048 && ne01_padded <= 16384 &&
                vtcm_budget > 8u * 1024u * 1024u) {
            solve_vtcm_budget = (ne00_padded >= 8192 && ne01_padded <= 512)
                ? (3u * 1024u * 1024u + 512u * 1024u)
                : (6u * 1024u * 1024u);
        }
        const uint32_t cost_m = is_matmul_id ? (uint32_t) m_id_rows : (uint32_t) m_for_solver;
        if (!htp_mm_hmx_solve_2d_params(wtype, ne00_padded, m_id_rows, ne01_padded, m_for_solver_padded, cost_m, n_hvx, pipeline, is_matmul_id, aligned_tile_size, src2_size, solve_vtcm_budget, &m_chunk, &n_chunk, &act_hvx_selected, &vtcm_size)) {
            if (solve_vtcm_budget < vtcm_budget &&
                    htp_mm_hmx_solve_2d_params(wtype, ne00_padded, m_id_rows, ne01_padded, m_for_solver_padded, cost_m, n_hvx, pipeline, is_matmul_id, aligned_tile_size, src2_size, vtcm_budget, &m_chunk, &n_chunk, &act_hvx_selected, &vtcm_size)) {
                // fallback to full vtcm_budget succeeded
            } else if (!pipeline || is_matmul_id || m_for_solver > 32) {
                return false;
            } else {
                pipeline = false;
                if (!htp_mm_hmx_solve_2d_params(wtype, ne00_padded, m_id_rows, ne01_padded, m_for_solver_padded, cost_m, n_hvx, false, is_matmul_id, aligned_tile_size, src2_size, vtcm_budget, &m_chunk, &n_chunk, &act_hvx_selected, &vtcm_size)) {
                    return false;
                }
            }
        }
    }

    kparams->n_hmx              = 1;
    const bool moe_hmx_pipe     = ggml_hexagon_cfg_resolve_moe_hmx_pipeline(opt_moe_hmx_pipeline);
    kparams->pipeline           = pipeline || (is_matmul_id && moe_hmx_pipe);
    // The group reduction is expensive for long K, and activation packing
    // dominates short projections. Keep the explicit group sizes as overrides.
    // For a slab the anchor may expose only a fraction of the routing space.
    // Use the logical capacity for selection without resizing the FP16 plan.
    const int64_t experts = std::max<int64_t>(ne02, registry_slots);
    const bool auto_shape = ne10 >= 1536 && ne10 <= (is_matmul_id ? 2048 : 4096) && src0->ne[1] <= 32768 &&
                            (is_matmul_id ? act->ne[1] == 1 && dst &&
                                                opt_int_hmx.auto_experts(act->ne[2], dst->ne[1], experts)
                                          : m_for_solver >= 768 && src0->ne[1] >= 1024);
    // MUL_MAT_ID uses parameter 0 to preserve skipped rows during split prefill.
    if (opt_int_hmx.enabled(is_matmul_id) && (!opt_int_hmx.automatic || auto_shape) &&
            is_tiled && dst && !is_batched_val && htp_mm_supports_int_hmx(wtype, ne10, src0->ne[1]) &&
            ggml_get_op_params_i32(dst, is_matmul_id ? 3 : 0) == GGML_PREC_DEFAULT) {
        kparams->w8a8_group_tiles = opt_int_hmx.automatic && ne10 > 2048 ? 128 : opt_int_hmx.group_tiles;
        kparams->w8a8_fwht        = opt_int_hmx.fwht;
    }
    // The short-K down projection stays on FP16 HMX. Request a smaller
    // transfer only when the DSP can also see its sole weighted-sum user.
    kparams->moe_f16_down =
        is_matmul_id && is_tiled && dst && !kparams->w8a8_group_tiles && moe_hmx_pipe &&
        opt_int_hmx.enabled(true) && opt_int_hmx.automatic &&
        (wtype == GGML_TYPE_IQ2_NL_G16 || wtype == GGML_TYPE_IQ3_NL_G16) &&
        ne10 == HTP_MOE_DOWN_K && htp_moe_down_shape(src0->ne[1], act->ne[1], act->ne[2]) &&
        dst->ne[1] == act->ne[1] && act->ne[3] == 1 && act->type == GGML_TYPE_F32 &&
        dst->type == GGML_TYPE_F32 && ggml_get_op_params_i32(dst, 0) == 0 &&
        ggml_get_op_params_i32(dst, 3) == GGML_PREC_DEFAULT;
    // Opt-in only, default off: lets the DSP fall back to the legacy serial HMX
    // skeleton for compact Q3_K experts (GGML_HEXAGON_MOE_HMX_SERIAL=1).
    kparams->moe_hmx_serial     = (is_matmul_id && opt_moe_hmx_serial) ? 1 : 0;
    kparams->m_chunk            = m_chunk;
    kparams->n_chunk            = n_chunk;
    kparams->n_hvx              = n_hvx;
    kparams->n_act_hvx          = act_hvx_selected;
    kparams->tile_size          = is_tiled ? htp_tensor_get_tile_size(wtype) : 0;
    kparams->aligned_tile_size  = aligned_tile_size;
    kparams->act_row_size       = htp_mm_tiled_act_row_size(wtype, ne10);
    kparams->vtcm_size          = vtcm_size;
    kparams->div_n_act_hvx      = init_fastdiv_values(act_hvx_selected);
    kparams->div_ne00_padded    = init_fastdiv_values(ne00_padded);
    kparams->vtcm_bias_size     = (int32_t) src2_size;
    kparams->kernel_type        = (is_batched && !is_matmul_id) ? HTP_MM_KERNEL_HMX_BATCHED : HTP_MM_KERNEL_HMX_2D;
    return true;
}

// On >=10 MiB VTCM devices (e.g. 12 MiB v85), allow deeper HVX weight prefetch rings
// up to HTP_MM_MAX_PREFETCH (32) while reserving >=1 MiB headroom for VTCM pinning.
// Strictly preserves 16-deep ring on <=8 MiB VTCM (v73/v75/v79/v81).
static inline uint32_t htp_hvx_max_prefetch_for_vtcm(size_t vtcm_budget) {
    return (vtcm_budget >= 10u * 1024u * 1024u) ? (uint32_t) HTP_MM_MAX_PREFETCH : 16u;
}

static inline size_t htp_hvx_prefetch_vtcm_cap(size_t vtcm_budget, uint32_t d) {
    if (d > 16u && vtcm_budget > 1024u * 1024u) {
        return vtcm_budget - 1024u * 1024u;
    }
    return vtcm_budget;
}

static void htp_kparams_solve_hvx_mm(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst,
    int wtype,
    bool is_tiled,
    int ne02,
    int ne03,
    int ne10,
    int ne11,
    int ne12,
    int ne13,
    bool is_matmul_id,
    const size_t src2_row_size,
    size_t vtcm_budget,
    struct htp_mm_kernel_params * kparams
) {
    if (opt_mm_select < 1) {
        kparams->kernel_type = HTP_MM_KERNEL_UNSUPPORTED;
        return;
    }

    const uint32_t n_hvx = htp_session_n_hvx(sess);
    kparams->n_hmx     = 0;
    kparams->n_hvx     = n_hvx;

    const int src1_nrows     = ne11 * ne12 * ne13;
    // Per-weight-slice activation rows: for 1:1 batched 3D/4D matmuls (ne02 == ne12,
    // e.g. slot_init_up [512, 2048, 6] x [512, 1, 6]), each weight slice is only
    // multiplied against ne11 rows (1-row matvec), so use rows_per_slice rather than
    // flattened src1_nrows to decide whether deep weight prefetch is needed.
    const int rows_per_slice = (ne02 > 0 && ne03 > 0 && ne12 >= ne02 && ne13 >= ne03 &&
                                (ne12 % ne02) == 0 && (ne13 % ne03) == 0)
                             ? (ne11 * (ne12 / ne02) * (ne13 / ne03))
                             : src1_nrows;

    if (is_tiled) {
        if (src1->type == GGML_TYPE_F16 && wtype != GGML_TYPE_F16) {
            // Quantized tiled HVX kernels only support F32 activations (F32->Q8 packing).
            kparams->kernel_type = HTP_MM_KERNEL_UNSUPPORTED;
            return;
        }
        kparams->tile_size         = htp_tensor_get_tile_size(wtype);
        kparams->aligned_tile_size = htp_tensor_get_tile_padded_size(wtype);

        const bool k_align = (ne10 % htp_tensor_get_tile_k(wtype) == 0) || (wtype == GGML_TYPE_F16);

        if (is_matmul_id) {
            kparams->kernel_type  = (src1_nrows < (int) n_hvx)
                                  ? HTP_MM_KERNEL_HVX_QUANT_BLOCK : HTP_MM_KERNEL_HVX_QUANT_ROW;
            kparams->act_row_size = htp_mm_tiled_act_row_size(wtype, ne10);

            struct htp_mm_hvx_vtcm_layout L;
            uint32_t max_prefetch    = (src1_nrows > 1024) ? 2 : htp_hvx_max_prefetch_for_vtcm(vtcm_budget);
            uint32_t best_n_prefetch = 2;
            for (uint32_t d = max_prefetch; d >= 2; d /= 2) {
                htp_mm_hvx_vtcm_layout_build(
                    &L, kparams->kernel_type, wtype, ne10, src1_nrows, n_hvx,
                    0, src0->nb[1], kparams->act_row_size, 0, d, true, false
                );
                if (L.total_bytes <= htp_hvx_prefetch_vtcm_cap(vtcm_budget, d)) {
                    best_n_prefetch = d;
                    break;
                }
            }
            if (L.total_bytes > vtcm_budget) {
                kparams->kernel_type = HTP_MM_KERNEL_UNSUPPORTED;
                return;
            }
            kparams->n_prefetch     = best_n_prefetch;
            kparams->vtcm_size      = L.total_bytes;
            kparams->vtcm_bias_size = 0;
            return;
        } else {
            if (k_align && opt_mm_select >= 1) {
                kparams->act_row_size = htp_mm_tiled_act_row_size(wtype, ne10);
                kparams->kernel_type  = (src1_nrows < (int) n_hvx)
                                      ? HTP_MM_KERNEL_HVX_QUANT_BLOCK : HTP_MM_KERNEL_HVX_QUANT_ROW;

                struct htp_mm_hvx_vtcm_layout L;
                uint32_t max_prefetch    = (rows_per_slice > HTP_MM_HMX_MIN_NROWS) ? 2 : htp_hvx_max_prefetch_for_vtcm(vtcm_budget);
                uint32_t best_n_prefetch = 2;
                for (uint32_t d = max_prefetch; d >= 2; d /= 2) {
                    htp_mm_hvx_vtcm_layout_build(
                        &L, kparams->kernel_type, wtype, ne10, src1_nrows, n_hvx,
                        dst->nb[1], src0->nb[1], src1->nb[1], src2_row_size, d, false, false
                    );
                    if (L.total_bytes <= htp_hvx_prefetch_vtcm_cap(vtcm_budget, d)) {
                        best_n_prefetch = d;
                        break;
                    }
                }

                uint32_t m_chunk = 0;
                if (htp_mm_hvx_solve_vtcm_params(
                        kparams->kernel_type, wtype, ne10, src1_nrows, n_hvx,
                        dst->nb[1], src0->nb[1], src1->nb[1], src2_row_size, best_n_prefetch, vtcm_budget,
                        &L, &m_chunk)) {
                    kparams->n_prefetch     = best_n_prefetch;
                    kparams->m_chunk        = (m_chunk < (uint32_t) src1_nrows) ? m_chunk : 0;
                    kparams->vtcm_size      = L.total_bytes;
                    kparams->vtcm_bias_size = L.bias_bytes;
                    return;
                }
            }

            kparams->kernel_type = HTP_MM_KERNEL_UNSUPPORTED;
            return;
        }
    } else if (is_matmul_id) {
        kparams->kernel_type = HTP_MM_KERNEL_UNSUPPORTED;
        return;
    } else if (wtype == GGML_TYPE_F16 || wtype == GGML_TYPE_F32 || wtype == GGML_TYPE_BF16) {
        if (src1->type == GGML_TYPE_F16 && wtype != GGML_TYPE_F16) {
            kparams->kernel_type = HTP_MM_KERNEL_UNSUPPORTED;
            return;
        }
        int32_t ktype = HTP_MM_KERNEL_HVX_F16_F16_VTCM;
        int32_t act_elem = 2;
        if (wtype == GGML_TYPE_F32) {
            ktype    = HTP_MM_KERNEL_HVX_F32_F32_VTCM;
            act_elem = 4;
        } else if (wtype == GGML_TYPE_BF16) {
            ktype    = HTP_MM_KERNEL_HVX_BF16_F32_VTCM;
            act_elem = 4;
        }
        struct htp_mm_hvx_vtcm_layout L;
        uint32_t m_chunk = 0;
        const uint32_t flat_prefetch = (src0->ne[1] <= 2) ? 2u : 16u;
        if (htp_mm_hvx_solve_vtcm_params(
                ktype, wtype, ne10, src1_nrows, n_hvx,
                dst->nb[1], src0->nb[1], src1->nb[1], src2_row_size, flat_prefetch, vtcm_budget,
                &L, &m_chunk)) {
            kparams->kernel_type    = ktype;
            kparams->m_chunk        = (m_chunk < (uint32_t) src1_nrows) ? m_chunk : 0;
            kparams->act_row_size   = hex_round_up(ne10 * act_elem, 128);
            kparams->vtcm_size      = L.total_bytes;
            kparams->vtcm_bias_size = L.bias_bytes;
            kparams->n_prefetch     = flat_prefetch;
            return;
        }
    }

    kparams->kernel_type = HTP_MM_KERNEL_UNSUPPORTED;
}

// MoE (MUL_MAT_ID) HVX-first window policy - the single place that maps a session's HVX
// context count to the largest token count we still try HVX first on. Callers: the kparams
// solver below and the session-open log in ggml-hexagon.cpp, so a device log always shows
// the window the solver actually uses.
int htp_moe_hvx_first_window(uint32_t n_hvx) {
    const int override_nrows = ggml_hexagon_cfg_resolve_moe_hvx_first_max_nrows(opt_mm_moe_hvx_first_max_nrows);
    if (override_nrows > 0) {
        return override_nrows;
    }
    return n_hvx >= HTP_MOE_HVX_WINDOW_NHVX_PLATEAU ? HTP_MOE_HVX_WINDOW_PLATEAU : HTP_MM_MOE_HMX_MIN_NROWS;
}

static inline uint8_t htp_mm_disable_vec_dot_32x4() {
    return opt_disable_vec_dot_32x4 ? 1 : 0;
}

bool htp_kparams_solve_matmul_impl(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst,
    const size_t src2_row_size,
    const size_t src2_size,
    struct htp_mm_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const int ne00 = src0->ne[0];
    const int ne01 = src0->ne[1];
    const int ne02 = src0->ne[2];
    const int ne03 = src0->ne[3];

    const int ne10 = src1->ne[0];
    const int ne11 = src1->ne[1];
    const int ne12 = src1->ne[2];
    const int ne13 = src1->ne[3];

    const bool is_tiled    = ggml_hexagon_tensor_will_tile(src0);
    const int  wtype       = (is_tiled && (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16)) ? GGML_TYPE_F16 : src0->type;
    const int  ne00_padded = is_tiled ? hex_round_up(ne00, htp_tensor_get_tile_k(wtype)) : ne00;
    const int  ne11_padded = hex_round_up(ne11, 32);
    const int  ne01_tiled  = hex_round_up(ne01, 32);

    const bool   is_matmul_id = (dst->op == GGML_OP_MUL_MAT_ID);
    const bool   is_batched   = (ne02 * ne03 > 1 || ne12 * ne13 > 1);
    const size_t vtcm_budget  = htp_session_vtcm_size(sess);

    const int dense_hvx_override = htp_matmul_dense_hvx_override();
    const int dense_hmx_min_rows = htp_mm_dispatch_dense_hmx_min_rows_for_arch(
            opt_arch, (int) htp_session_n_hvx(sess), dense_hvx_override);
    const bool hmx_enabled  = (htp_session_n_hmx(sess) > 0) && (opt_mm_select >= 2);
    const bool hmx_eligible = hmx_enabled && htp_matmul_is_hmx_eligible(
            src0, src1, dst, is_matmul_id, is_batched, dense_hmx_min_rows);

    // MoE (MUL_MAT_ID) small-batch preference.
    //
    // For MUL_MAT_ID, `ne12` is the number of tokens (src1 is [K, n_expert_used, n_tokens, 1]).
    // HMX pads every expert's M to the hard 32-row tile (HTP_MM_HMX_TILE_N_ROWS), while a
    // decode/verify batch gives each expert only ~1-2 rows, so the padded work dominates.
    // Single-op measurements on vivo SM8850 (see exps/hmx-threshold-20261106/README.md):
    // HVX is 3.9x faster at n=5 and 4.4x at n=12.
    //
    // The window is the largest n_tokens for which HVX is *tried first*; whether a concrete
    // shape actually fits the session VTCM budget is decided by the HVX layout solve below
    // (an UNSUPPORTED verdict falls back to HMX), and shapes above the window keep the
    // previous HMX-first order. The cap scales with the number of HVX contexts, so it is
    // derived from the session (v79/SM8750: 6 HVX -> 32, n=18/32 -76.1%/-67.4% vs HMX-first
    // in the same-binary A/B; v81/SM8850: 8 HVX -> 32) and can be forced with
    // GGML_HEXAGON_MOE_HVX_FIRST_MAX_NROWS for one-binary sweeps.
    //
    // When both kernels are possible, try HVX first and keep HMX as the fallback for shapes
    // HVX cannot serve (wide batch with large K). n > window keeps the previous HMX-first order.
    // The window only widens where HMX is otherwise eligible (n > 4), and an HVX "unsupported"
    // verdict still falls through to the HMX solve below, so that fallback stays intact.
    const int moe_hvx_max = htp_moe_hvx_first_window(htp_session_n_hvx(sess));
    // Dense (MUL_MAT / MUL_MAT+ADD) narrow-batch preference: for 5 <= m <= max_rows,
    // try HVX before HMX. max_rows is derived from arch/n_hvx by htp-mm-dispatch.h
    // (v81/v85 / 8 HVX -> 3, i.e. HMX from m >= 4; v79 / 6 HVX -> 4), and the
    // same binary can sweep it with GGML_HEXAGON_MM_DENSE_HVX_MAX_ROWS
    // (-1 = auto, 0 = legacy m>=5 HMX, 1..8 = explicit m limit). MUL_MAT_ID never takes this branch:
    // it has the MoE window above.
    const bool moe_hvx_first = is_matmul_id && ne12 <= moe_hvx_max;
    const bool dense_hvx_first = !is_matmul_id && htp_mm_dispatch_dense_prefer_hvx_for_arch(
            opt_arch, (int) htp_session_n_hvx(sess), dense_hvx_override, ne11,
            (ne01 + HTP_TENSOR_TILE_N_ROWS - 1) / HTP_TENSOR_TILE_N_ROWS);
    if (hmx_eligible && (moe_hvx_first || dense_hvx_first)) {
        htp_kparams_solve_hvx_mm(sess, src0, src1, dst, wtype, is_tiled, ne02, ne03, ne10, ne11, ne12, ne13,
                                 is_matmul_id, src2_row_size, vtcm_budget, kparams);
        if (kparams->kernel_type != HTP_MM_KERNEL_UNSUPPORTED) {
            goto finalize;
        }
        // HVX cannot serve this shape - retry with HMX below.
        memset(kparams, 0, sizeof(*kparams));
    }

    if (hmx_eligible) {
        int hmx_ne02 = ne02;
        uint32_t registry_slots = 0;
        if (is_matmul_id) {
            ggml_hexagon_slab_meta slab_meta;
            if (ggml_hexagon_slab_meta_get(src0, &slab_meta)) {
                hmx_ne02 = std::max(hmx_ne02, (int) slab_meta.n_slots);
                registry_slots = slab_meta.registry_slots;
            }
        }
        if (htp_kparams_solve_hmx_mm(sess, src0, src1, dst, wtype, ne00_padded, ne01_tiled, hmx_ne02, ne11, ne12,
                                    ne11_padded, is_matmul_id, is_batched, src2_size, vtcm_budget, kparams, registry_slots)) {
            goto finalize;
        }
    }

    htp_kparams_solve_hvx_mm(sess, src0, src1, dst, wtype, is_tiled, ne02, ne03, ne10, ne11, ne12, ne13, is_matmul_id, src2_row_size, vtcm_budget, kparams);

finalize:
    kparams->div_ne12_ne1         = init_fastdiv_values(ne12 * ne11);
    kparams->div_ne1              = init_fastdiv_values(ne11);
    kparams->div_r2               = init_fastdiv_values((ne02 > 0 && ne12 >= ne02) ? (ne12 / ne02) : 1);
    kparams->div_r3               = init_fastdiv_values((ne03 > 0 && ne13 >= ne03) ? (ne13 / ne03) : 1);
    kparams->div_ne12             = init_fastdiv_values(ne12);
    kparams->disable_vec_dot_32x4 = htp_mm_disable_vec_dot_32x4();

    if (kparams->kernel_type == HTP_MM_KERNEL_UNSUPPORTED || (size_t) kparams->vtcm_size > vtcm_budget) {
        HEX_VERBOSE("ggml-hex: %s supported %s VTCM size needed (%d) > budget (%zu)\n",
                    htp_session_name(sess), is_matmul_id ? "MUL_MAT_ID" : "MUL_MAT", kparams->vtcm_size, vtcm_budget);
        return false;
    }
    return true;
}

bool htp_matmul_check_types(
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst
) {
    const bool is_matmul_id = (dst->op == GGML_OP_MUL_MAT_ID);

    if (dst->type != GGML_TYPE_F32) {
        return false;
    }

    if (is_matmul_id) {
        const struct ggml_tensor * src2 = dst->src[2];
        if (src1->type != GGML_TYPE_F32 || !src2 || src2->type != GGML_TYPE_I32) {
            return false;
        }
        if (ggml_get_op_params_i32(dst, 3) == GGML_PREC_BF16 || ggml_get_op_params_i32(dst, 3) == GGML_PREC_F32) {
            return false;
        }
        switch (src0->type) {
            case GGML_TYPE_Q1_0:
            case GGML_TYPE_Q2_0:
            case GGML_TYPE_IQ2_NL:
            case GGML_TYPE_IQ3_NL:
            case GGML_TYPE_IQ2_NL_G16:
            case GGML_TYPE_IQ3_NL_G16:
            case GGML_TYPE_IQ5_NL_G16:
            case GGML_TYPE_Q4_0:
            case GGML_TYPE_Q4_1:
            case GGML_TYPE_Q5_0:
            case GGML_TYPE_Q5_1:
            case GGML_TYPE_Q8_0:
            case GGML_TYPE_IQ3_XXS:
            case GGML_TYPE_IQ4_NL:
            case GGML_TYPE_MXFP4:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q2_K:
                if (!ggml_is_contiguous(src0) || ggml_is_permuted(src0)) {
                    return false;
                }
                if (ggml_is_view(src0) && !ggml_hexagon_tensor_is_tiled(src0)) {
                    // Runtime MoE slot banks expose each layer as a view over the
                    // shared slot bank. Those views are flagged as tiled when they
                    // are allocated (see the alloc-only buft); a plain raw view
                    // must not be silently consumed as tiled.
                    return false;
                }
                if (src0->ne[0] % ggml_blck_size(src0->type) != 0) {
                    return false;
                }
                if (src0->ne[0] % (int64_t) htp_tensor_get_tile_k(src0->type) != 0) {
                    return false;
                }
                return true;

            case GGML_TYPE_F16:
            case GGML_TYPE_F32:
            case GGML_TYPE_BF16:
                if (!ggml_is_contiguous(src0) || ggml_is_permuted(src0)) {
                    return false;
                }
                return src0->ne[0] % 32 == 0;

            default:
                return false;
        }
    }

    if (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16) {
        return false;
    }
    if (src1->ne[2] < src0->ne[2] || src1->ne[3] < src0->ne[3] ||
        src1->ne[2] % src0->ne[2] != 0 || src1->ne[3] % src0->ne[3] != 0) {
        return false;
    }

    switch (src0->type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_IQ2_NL:
        case GGML_TYPE_IQ3_NL:
        case GGML_TYPE_IQ2_NL_G16:
        case GGML_TYPE_IQ3_NL_G16:
        case GGML_TYPE_IQ5_NL_G16:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q2_K:
            if (!ggml_is_contiguous(src0) || ggml_is_permuted(src0) || ggml_is_view(src0)) {
                return false;
            }
            return src0->ne[0] % ggml_blck_size(src0->type) == 0 &&
                   src0->ne[0] % (int64_t) htp_tensor_get_tile_k(src0->type) == 0;

        case GGML_TYPE_F32:
            if (src1->type != GGML_TYPE_F32) {
                return false;
            }
            return src0->nb[1] >= src0->nb[0];

        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
            return src0->nb[1] >= src0->nb[0];

        default:
            return false;
    }
}

bool htp_kparams_solve_matmul(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_mm_kernel_params * kparams
) {
    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    const struct ggml_tensor * dst  = op;

    if (!htp_matmul_check_types(src0, src1, dst)) {
        return false;
    }
    if (htp_matmul_can_collapse(src0, src1, dst)) {
        const ggml_tensor src1_collapsed = htp_tensor_collapse_rows(src1);
        const ggml_tensor dst_collapsed  = htp_tensor_collapse_rows(dst);
        return htp_kparams_solve_matmul_impl(sess, src0, &src1_collapsed, &dst_collapsed, 0, 0, kparams);
    }
    return htp_kparams_solve_matmul_impl(sess, src0, src1, dst, 0, 0, kparams);
}

bool htp_matmul_add_can_collapse(
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * src2,
    const struct ggml_tensor * dst
) {
    if (!htp_matmul_can_collapse(src0, src1, dst)) {
        return false;
    }
    if (!src2) {
        return true;
    }
    const int64_t src2_nrows = src2->ne[1] * src2->ne[2] * src2->ne[3];
    if (src2_nrows == 1) {
        return true;
    }
    size_t s2;
    return src2->nb[0] == ggml_type_size(src2->type) &&
           ggml_are_same_shape(src2, dst) &&
           htp_rows_stride(src2->ne, src2->nb, &s2);
}

bool htp_kparams_solve_matmul_add(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * src2,
    const struct ggml_tensor * dst,
    struct htp_mm_kernel_params * kparams
) {
    if (htp_matmul_add_can_collapse(src0, src1, src2, dst)) {
        const ggml_tensor src1_collapsed = htp_tensor_collapse_rows(src1);
        const ggml_tensor dst_collapsed  = htp_tensor_collapse_rows(dst);
        const ggml_tensor src2_collapsed = (src2 && (src2->ne[1] * src2->ne[2] * src2->ne[3] > 1))
                                           ? htp_tensor_collapse_rows(src2)
                                           : (src2 ? *src2 : ggml_tensor{});
        const struct ggml_tensor * p_src2 = src2 ? &src2_collapsed : nullptr;
        const size_t src2_size = p_src2 ? hex_round_up(ggml_nbytes(p_src2), 128) : 0;
        return htp_kparams_solve_matmul_impl(sess, src0, &src1_collapsed, &dst_collapsed, p_src2 ? p_src2->nb[1] : 0, src2_size, kparams);
    }
    const size_t src2_size = src2 ? hex_round_up(ggml_nbytes(src2), 128) : 0;
    return htp_kparams_solve_matmul_impl(sess, src0, src1, dst, src2 ? src2->nb[1] : 0, src2_size, kparams);
}

bool htp_kparams_solve_mmnx(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * act,
    int32_t n_weights,
    struct htp_mm_kernel_params * kparams
) {
    const uint32_t n_hvx       = htp_session_n_hvx(sess);
    const uint32_t n_hmx       = htp_session_n_hmx(sess);
    const size_t   vtcm_budget = htp_session_vtcm_size(sess);

    memset(kparams, 0, sizeof(*kparams));
    kparams->n_hvx = n_hvx;

    const int ne00 = src0->ne[0];
    const int ne01 = src0->ne[1];
    const int ne02 = src0->ne[2];
    const int ne03 = src0->ne[3];

    const int ne10 = act->ne[0];
    const int ne11 = act->ne[1];
    const int ne12 = act->ne[2];
    const int ne13 = act->ne[3];

    const bool is_tiled    = ggml_hexagon_tensor_will_tile(src0);
    const int  wtype       = (is_tiled && (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16)) ? GGML_TYPE_F16 : src0->type;
    const int  ne00_padded = is_tiled ? hex_round_up(ne00, 32) : ne00;
    const int  ne11_padded = hex_round_up(ne11, 32);
    const int  ne01_tiled  = hex_round_up(ne01, 32);
    const bool is_batched  = (ne02 * ne03 > 1 || ne12 * ne13 > 1);

    const int dense_hvx_override = htp_matmul_dense_hvx_override();
    const int dense_hmx_min_rows = htp_mm_dispatch_dense_hmx_min_rows_for_arch(
            opt_arch, n_hvx, dense_hvx_override);
    const bool dense_hvx_first = htp_mm_dispatch_dense_prefer_hvx_for_arch(
            opt_arch, n_hvx, dense_hvx_override, ne11,
            (ne01 + HTP_TENSOR_TILE_N_ROWS - 1) / HTP_TENSOR_TILE_N_ROWS);
    const bool hmx_enabled = (n_hmx > 0) && (opt_mm_select >= 2);
    const bool force_hmx_quant_f16 = is_tiled && act->type == GGML_TYPE_F16 &&
                                     ggml_is_quantized((ggml_type) wtype);
    if (hmx_enabled && (!dense_hvx_first || force_hmx_quant_f16) &&
            htp_matmul_is_hmx_eligible(src0, act, nullptr, false, is_batched, dense_hmx_min_rows)) {
        if (htp_kparams_solve_hmx_mm(sess, src0, act, nullptr, wtype, ne00_padded, ne01_tiled, ne02, ne11, ne12, ne11_padded, false, is_batched, 0, vtcm_budget, kparams)) {
            kparams->n_weights = n_weights;
            goto finalize;
        }
    }

    if (!is_tiled || act->type != GGML_TYPE_F32 || ne10 % 32 != 0) {
        kparams->kernel_type = HTP_MM_KERNEL_UNSUPPORTED;
        return false;
    }

    {
        const int    act_nrows      = ne11 * ne12 * ne13;
        const int    rows_per_slice = (ne02 > 0 && ne03 > 0 && ne12 >= ne02 && ne13 >= ne03 &&
                                       (ne12 % ne02) == 0 && (ne13 % ne03) == 0)
                                    ? (ne11 * (ne12 / ne02) * (ne13 / ne03))
                                    : act_nrows;
        const size_t act_row_size   = htp_mm_tiled_act_row_size(wtype, ne10);
        const size_t src0_row_size  = src0->nb[1];

        const uint32_t max_prefetch = (rows_per_slice > HTP_MM_HMX_MIN_NROWS) ? 2 : htp_hvx_max_prefetch_for_vtcm(vtcm_budget);
        uint32_t best_n_prefetch = 2;
        for (uint32_t d = max_prefetch; d >= 2; d /= 2) {
            struct htp_mm_hvx_vtcm_layout L;
            htp_mm_hvx_vtcm_layout_build(
                &L, HTP_MM_KERNEL_HVX_QUANT_ROW, wtype, ne10, act_nrows, n_hvx,
                0, src0_row_size, act_row_size, 0, d, false, true
            );
            if (L.total_bytes <= htp_hvx_prefetch_vtcm_cap(vtcm_budget, d)) {
                best_n_prefetch = d;
                break;
            }
        }

        struct htp_mm_hvx_vtcm_layout L;
        htp_mm_hvx_vtcm_layout_build(
            &L, HTP_MM_KERNEL_HVX_QUANT_ROW, wtype, ne10, act_nrows, n_hvx,
            0, src0_row_size, act_row_size, 0, best_n_prefetch, false, true
        );

        if (opt_mm_select >= 1 && L.total_bytes <= vtcm_budget) {
            kparams->kernel_type       = HTP_MM_KERNEL_HVX_QUANT_ROW;
            kparams->tile_size         = htp_tensor_get_tile_size(wtype);
            kparams->aligned_tile_size = htp_tensor_get_tile_padded_size(wtype);
            kparams->act_row_size      = act_row_size;
            kparams->vtcm_bias_size    = 0;
            kparams->vtcm_size         = L.total_bytes;
            kparams->n_prefetch        = best_n_prefetch;
            kparams->n_weights         = n_weights;
        } else {
            kparams->kernel_type = HTP_MM_KERNEL_UNSUPPORTED;
            return false;
        }
    }

finalize:
    kparams->div_ne12_ne1         = init_fastdiv_values(ne12 * ne11);
    kparams->div_ne1              = init_fastdiv_values(ne11);
    kparams->div_r2               = init_fastdiv_values((ne02 > 0 && ne12 >= ne02) ? (ne12 / ne02) : 1);
    kparams->div_r3               = init_fastdiv_values((ne03 > 0 && ne13 >= ne03) ? (ne13 / ne03) : 1);
    kparams->div_ne12             = init_fastdiv_values(ne12);
    kparams->disable_vec_dot_32x4 = htp_mm_disable_vec_dot_32x4();
    return (size_t) kparams->vtcm_size <= vtcm_budget;
}

bool htp_kparams_solve_mmidnx(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * act,
    const struct ggml_tensor * dst,
    int32_t n_weights,
    struct htp_mm_kernel_params * kparams
) {
    const bool ok = htp_kparams_solve_matmul_impl(sess, src0, act, dst, 0, 0, kparams);
    kparams->n_weights = n_weights;
    return ok;
}
