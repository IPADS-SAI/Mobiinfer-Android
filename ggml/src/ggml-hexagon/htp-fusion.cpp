#include "htp-fusion.h"
#include "ggml-hexagon-config.h"
#include "htp-kparams.h"
#include "htp/argsort-ops.h"
#include "htp/binary-ops.h"
#include "htp/dsv4-hc-ops.h"
#include "htp/sum-rows-ops.h"
#include "htp/top-k-mask-ops.h"
#include "htp/unary-ops.h"
#include "htp-caps.h"
#include "ggml-hexagon-elastic.h"
#include "ggml-impl.h"

int opt_fuse_router = 1;

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_set>

int opt_fuse_attn_rope = 1;
int opt_fuse_qsa_expand_add = 1;

static inline bool htp_fuse_attn_rope_enabled() {
    return opt_opfusion == 1 && opt_fuse_attn_rope != 0;
}

static inline bool htp_same_tensor_data(const ggml_tensor * a, const ggml_tensor * b) {
    return a && b && (a == b || a->data == b->data);
}

static inline bool htp_same_shape_and_contiguity(const ggml_tensor * a, const ggml_tensor * b) {
    return ggml_are_same_shape(a, b) && (ggml_is_contiguous(a) == ggml_is_contiguous(b));
}

static inline bool htp_inplace_overlap_unsafe(const ggml_tensor * dst, const ggml_tensor * in) {
    return htp_tensors_overlap(dst, in) && (dst->data != in->data || !ggml_are_same_stride(dst, in));
}

static inline bool htp_inputs_overlap_unsafe(const htp_opnode & prev, const ggml_tensor * dst, const ggml_tensor * extra = nullptr) {
    if (extra && htp_inplace_overlap_unsafe(dst, extra)) return true;
    for (const auto * in : prev.inputs) {
        if (htp_inplace_overlap_unsafe(dst, in)) return true;
    }
    return false;
}

static inline bool htp_match_consumer(
    const htp_opnode & prev,
    const htp_opnode & cur,
    bool commutative,
    const ggml_tensor ** other_src = nullptr
) {
    if (prev.outputs.size() != 1) {
        return false;
    }
    const ggml_tensor * prev_out = prev.dst();
    if (!ggml_hexagon_tensor_is_fuseable(prev_out)) {
        return false;
    }
    if (htp_same_tensor_data(cur.src0(), prev_out)) {
        if (other_src) *other_src = cur.src1();
        return true;
    }
    if (commutative && htp_same_tensor_data(cur.src1(), prev_out)) {
        if (other_src) *other_src = cur.src0();
        return true;
    }
    return false;
}

static bool is_supported_mul_mat_nx_kernel(const ggml_tensor * src0, const struct htp_mm_kernel_params * kparams) {
    if (kparams->n_hmx) {
        return kparams->kernel_type == HTP_MM_KERNEL_HMX_2D;
    }
    return ggml_hexagon_tensor_is_tiled(src0) && (kparams->kernel_type == HTP_MM_KERNEL_HVX_QUANT_ROW);
}

static bool is_supported_mul_mat_id_nx_kernel(const ggml_tensor * src0, const struct htp_mm_kernel_params * kparams) {
    if (kparams->n_hmx) {
        return kparams->kernel_type == HTP_MM_KERNEL_HMX_2D;
    }
    return ggml_hexagon_tensor_is_tiled(src0) &&
           (kparams->kernel_type == HTP_MM_KERNEL_HVX_QUANT_ROW || kparams->kernel_type == HTP_MM_KERNEL_HVX_QUANT_BLOCK);
}

// --- Fusion rules ---

static bool fuse_allreduce_add(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (opt_ar_select != 2 || prev.opcode != HTP_OP_ALLREDUCE) return false;

    const auto * ar_kparams = prev.kparams<htp_allreduce_kernel_params>();
    const uint32_t rank    = (uint32_t) ar_kparams->rank;
    const uint32_t n_ranks = (uint32_t) ar_kparams->n_ranks;

    const ggml_tensor * ar_local = prev.inputs[rank];
    if (!ggml_hexagon_tensor_is_fuseable(ar_local)) return false;

    const ggml_tensor * add_dst    = cur.dst();
    const ggml_tensor * res_tensor = nullptr;
    if (htp_same_tensor_data(cur.src0(), ar_local)) {
        res_tensor = cur.src1();
    } else if (htp_same_tensor_data(cur.src1(), ar_local)) {
        res_tensor = cur.src0();
    } else {
        return false;
    }

    if (ar_local->type != res_tensor->type) return false;

    const bool is_same_shape = ggml_are_same_shape(ar_local, res_tensor);
    const bool is_row_bcast  = !is_same_shape && (ar_local->ne[0] == res_tensor->ne[0] &&
                                                  res_tensor->ne[1] == 1 && res_tensor->ne[2] == 1 && res_tensor->ne[3] == 1);
    if (!is_same_shape && !is_row_bcast) return false;

    if (is_same_shape && !ggml_are_same_stride(ar_local, res_tensor)) {
        return false;
    }
    if (ggml_is_contiguous(ar_local) != ggml_is_contiguous(add_dst)) return false;

    const bool is_shard_ok = n_ranks <= HTP_OP_MAX_OUTPUTS && add_dst->data == ar_local->data;

    struct htp_allreduce_kernel_params kparams;
    if (!htp_kparams_solve_allreduce(sess, add_dst, rank, n_ranks, true, is_row_bcast, is_shard_ok, &kparams)) {
        HEX_VERBOSE("ggml-hex: %s skip ALLREDUCE_ADD fusion: solver failed\n", htp_session_name(sess));
        return false;
    }

    const bool scatter_ok = kparams.n_dsts > 1;
    kparams.mode = scatter_ok ? HTP_ALLREDUCE_SHARDED_FANOUT : HTP_ALLREDUCE_FULL;

    for (uint32_t r = 0; r < n_ranks; r++) {
        const ggml_tensor * ar_src = prev.inputs[r];
        if (!htp_tensors_overlap(add_dst, ar_src)) continue;
        if (scatter_ok && r == rank) continue;
        HEX_VERBOSE("ggml-hex: %s skip ALLREDUCE_ADD fusion: dst overlaps allreduce src %u\n", htp_session_name(sess), r);
        return false;
    }

    prev.opcode = HTP_OP_ALLREDUCE_ADD;
    prev.inputs.push_back(res_tensor);
    if (kparams.mode != HTP_ALLREDUCE_SHARDED_FANOUT) {
        prev.outputs = { add_dst };
    }
    prev.fused.push_back(cur.node);
    prev.set_kparams(kparams);
    return true;
}

static bool fuse_rms_norm_mul(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (prev.opcode != HTP_OP_RMS_NORM) return false;

    const ggml_tensor * weight = nullptr;
    if (!htp_match_consumer(prev, cur, /*commutative=*/ true, &weight)) return false;

    const ggml_tensor * prev_out = prev.dst();
    if (!prev_out || (cur.src0() != prev_out && cur.src1() != prev_out)) return false;
    if (weight == prev_out) return false;

    const ggml_tensor * src0 = prev.src0();
    const ggml_tensor * dst  = cur.dst();
    if (src0->type != GGML_TYPE_F32 || src0->ne[0] != weight->ne[0] || !htp_same_shape_and_contiguity(prev.dst(), dst)) return false;
    if (htp_inputs_overlap_unsafe(prev, dst, weight)) return false;

    const bool is_row_bcast  = (weight->ne[1] == 1 && weight->ne[2] == 1 && weight->ne[3] == 1);
    const bool is_same_shape = ggml_are_same_shape(src0, weight);
    const bool is_periodic_weight =
        !is_row_bcast && weight->type == GGML_TYPE_F32 &&
        src0->ne[0] == weight->ne[0] && src0->ne[1] == weight->ne[1] &&
        src0->ne[3] == 1 && weight->ne[2] == 1 && weight->ne[3] == 1 &&
        ggml_is_contiguous(weight);
    if (!is_row_bcast && !is_same_shape && !is_periodic_weight) return false;

    // Broadcast [D, H, 1] gamma over [D, H, T] via zero token stride in the wire
    // descriptor (used by HC group norm and PLE grouped norms) without materializing
    // a [D, H, T] copy of the weight.
    ggml_tensor periodic_weight;
    const ggml_tensor * kernel_weight = weight;
    if (is_periodic_weight && !is_same_shape) {
        periodic_weight = *weight;
        periodic_weight.ne[2] = src0->ne[2];
        periodic_weight.nb[2] = 0;
        periodic_weight.nb[3] = 0;
        kernel_weight = &periodic_weight;
    }
    struct htp_unary_kernel_params kparams;
    if (!htp_kparams_solve_rms_norm_mul(sess, src0, kernel_weight, dst, &kparams)) {
        HEX_VERBOSE("ggml-hex: %s skip RMS_NORM_MUL fusion: VTCM needed (%d) > budget (%zu)\n",
                    htp_session_name(sess), kparams.vtcm_size, htp_session_vtcm_size(sess));
        return false;
    }

    if (kernel_weight == &periodic_weight) kernel_weight = prev.add_dummy(periodic_weight);
    prev.opcode  = HTP_OP_RMS_NORM_MUL;
    prev.inputs  = { src0, kernel_weight };
    prev.outputs = { dst };
    prev.fused.push_back(cur.node);
    prev.set_kparams(kparams);
    return true;
}

// post-norm residual: dst = rms_norm(x) * w + r
static bool fuse_rms_norm_mul_add(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (prev.opcode != HTP_OP_RMS_NORM_MUL) return false;

    const ggml_tensor * r = nullptr;
    if (!htp_match_consumer(prev, cur, /*commutative=*/ true, &r)) return false;

    const ggml_tensor * src0   = prev.src0();
    const ggml_tensor * weight = prev.inputs[1];
    const ggml_tensor * dst    = cur.dst();
    if (!ggml_are_same_layout(src0, r)) return false;
    if (htp_inputs_overlap_unsafe(prev, dst, r)) return false;

    struct htp_unary_kernel_params kparams;
    if (!htp_kparams_solve_rms_norm_mul_add(sess, src0, weight, dst, &kparams)) return false;

    prev.opcode = HTP_OP_RMS_NORM_MUL_ADD;
    prev.inputs.push_back(r);
    prev.outputs[0] = dst;
    prev.fused.push_back(cur.node);
    prev.set_kparams(kparams);
    return true;
}

static bool fuse_rms_norm_scale(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    GGML_UNUSED(sess);
    if (prev.opcode != HTP_OP_RMS_NORM && prev.opcode != HTP_OP_RMS_NORM_MUL) return false;
    if (!htp_match_consumer(prev, cur, /*commutative=*/ false)) return false;

    const ggml_tensor * src0 = prev.src0();
    const ggml_tensor * dst  = cur.dst();
    if (src0->type != GGML_TYPE_F32 || !htp_same_shape_and_contiguity(prev.dst(), dst)) return false;
    if (htp_inputs_overlap_unsafe(prev, dst)) return false;

    float scale = 0.0f;
    float bias  = 0.0f;
    memcpy(&scale, (const float *) cur.params + 0, sizeof(float));
    memcpy(&bias,  (const float *) cur.params + 1, sizeof(float));
    if (bias != 0.0f || scale == 0.0f) return false;

    float prev_scale = 0.0f;
    memcpy(&prev_scale, &prev.params[1], sizeof(float));
    if (prev_scale != 0.0f) {
        scale *= prev_scale;
    }
    memcpy(&prev.params[1], &scale, sizeof(float));

    prev.outputs[0] = dst;
    prev.fused.push_back(cur.node);
    return true;
}

static bool fuse_mul_mat_add(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (prev.opcode != HTP_OP_MUL_MAT || prev.params[15] != HTP_MM_VARIANT_NONE) return false;

    const ggml_tensor * src2 = nullptr;
    if (!htp_match_consumer(prev, cur, /*commutative=*/ true, &src2)) return false;
    if (src2->type != GGML_TYPE_F32) return false;

    const ggml_tensor * src0 = prev.node->src[0];
    const ggml_tensor * src1 = prev.node->src[1];
    const ggml_tensor * dst  = cur.node;
    if (!ggml_are_same_shape(prev.node, dst)) return false;
    if (src2->ne[0] != dst->ne[0] || src2->nb[0] != sizeof(float)) return false;

    const bool prev_collapsed = htp_matmul_can_collapse(src0, src1, prev.node);
    const bool cur_collapsed  = htp_matmul_add_can_collapse(src0, src1, src2, dst);
    if (prev_collapsed != cur_collapsed) {
        return false;
    }

    const auto * orig_kparams = prev.kparams<htp_mm_kernel_params>();
    struct htp_mm_kernel_params kparams;
    if (!htp_kparams_solve_matmul_add(sess, src0, src1, src2, dst, &kparams)) {
        return false;
    }

    const int src1_nrows = src1->ne[1] * src1->ne[2] * src1->ne[3];
    if (kparams.n_hmx == 0 && src1_nrows != 1) return false;

    const bool is_row_bcast = (src2->ne[1] == 1 && src2->ne[2] == 1 && src2->ne[3] == 1 && ggml_is_contiguous(src2));
    if (kparams.n_hmx > 0 && orig_kparams->n_hmx > 0) {
        if (is_row_bcast) {
            // A 1D broadcast bias adds only N*4 bytes to VTCM (e.g. 17 KiB for N=4320).
            // Tolerate a 1-2 tile shrink in m_chunk/n_chunk so we eliminate the full
            // [N, M] F32 DRAM read+write standalone ADD pass (~1.7 ms at 4320x3888).
            const int orig_mblocks = (src1_nrows + orig_kparams->m_chunk - 1) / orig_kparams->m_chunk;
            const int new_mblocks  = (src1_nrows + kparams.m_chunk - 1) / kparams.m_chunk;
            if (kparams.n_act_hvx < orig_kparams->n_act_hvx ||
                kparams.n_chunk < std::max(64, orig_kparams->n_chunk / 2) ||
                new_mblocks > orig_mblocks + 1) {
                HEX_VERBOSE("ggml-hex: %s skip MUL_MAT_ADD fusion (bcast): HMX efficiency reduced (m %d->%d, n %d->%d, hvx %d->%d)\n",
                            htp_session_name(sess), orig_kparams->m_chunk, kparams.m_chunk,
                            orig_kparams->n_chunk, kparams.n_chunk,
                            orig_kparams->n_act_hvx, kparams.n_act_hvx);
                return false;
            }
        } else if (kparams.m_chunk < orig_kparams->m_chunk ||
                   kparams.n_chunk < orig_kparams->n_chunk ||
                   kparams.n_act_hvx < orig_kparams->n_act_hvx) {
            HEX_VERBOSE("ggml-hex: %s skip MUL_MAT_ADD fusion: HMX efficiency reduced (m %d->%d, n %d->%d, hvx %d->%d)\n",
                        htp_session_name(sess), orig_kparams->m_chunk, kparams.m_chunk,
                        orig_kparams->n_chunk, kparams.n_chunk,
                        orig_kparams->n_act_hvx, kparams.n_act_hvx);
            return false;
        }
    }

    prev.opcode  = HTP_OP_MUL_MAT_ADD;
    prev.inputs  = { src0, src1, src2 };
    prev.outputs = { dst };
    htp_opnode_collapse(sess, prev);
    prev.fused.push_back(cur.node);
    prev.set_kparams(kparams);
    return true;
}

// Fused HMX 2D MUL_MAT[+ADD] + GELU epilogue (HTP_MM_VARIANT_GELU): eliminates full [N, M] F32
// DDR roundtrip and overlaps 4-way ILP HVX GELU with HMX compute on the next weight chunk.
static bool fuse_mul_mat_gelu(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (prev.opcode != HTP_OP_MUL_MAT && prev.opcode != HTP_OP_MUL_MAT_ADD) return false;
    if (prev.params[15] != HTP_MM_VARIANT_NONE) return false;
    if (cur.opcode != HTP_OP_UNARY_GELU || cur.params[15] != HTP_UNARY_VARIANT_NONE || !cur.fused.empty()) return false;
    if (prev.outputs.size() != 1 || cur.outputs.size() != 1) return false;

    const auto * orig_kparams = prev.kparams<htp_mm_kernel_params>();
    if (!orig_kparams || orig_kparams->n_hmx == 0 || orig_kparams->kernel_type != HTP_MM_KERNEL_HMX_2D) {
        return false;
    }

    // Use uncollapsed graph tensor for prev's output: htp_opnode_collapse() may have replaced
    // prev.outputs[0] with a collapsed dummy tensor whose flags do not carry HTP_TENSOR_FUSEABLE.
    const ggml_tensor * prev_real = prev.fused.empty() ? prev.node : prev.fused.back();
    const ggml_tensor * gelu_in   = cur.node ? cur.node->src[0] : cur.src0();
    const ggml_tensor * dst       = cur.node ? cur.node : cur.dst();
    if (!prev_real || !gelu_in || !dst) return false;
    if (!ggml_hexagon_tensor_is_fuseable(prev_real)) return false;
    if (gelu_in != prev_real) return false;
    if (prev_real->type != GGML_TYPE_F32 || gelu_in->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    if (!ggml_are_same_shape(prev_real, gelu_in) || !ggml_are_same_stride(prev_real, gelu_in)) return false;
    if (!ggml_are_same_shape(prev_real, dst)     || !ggml_are_same_stride(prev_real, dst))     return false;
    if (!ggml_is_contiguous(dst) || htp_session_tensor_is_extended(sess, dst)) return false;
    for (const auto * in : prev.inputs) {
        if (in && htp_tensors_overlap(dst, in)) return false;
    }

    const ggml_tensor * src1 = prev.node ? prev.node->src[1] : prev.inputs[1];
    const bool collapsed = (prev.outputs[0] != prev_real) ||
                           (prev.inputs.size() >= 2 && prev.inputs[1] != src1);

    prev.outputs    = { collapsed ? prev.add_dummy(htp_tensor_collapse_rows(dst)) : dst };
    prev.params[15] = HTP_MM_VARIANT_GELU;
    prev.fused.push_back(cur.node);
    return true;
}

static bool fuse_mul_mat_nx(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (prev.opcode != HTP_OP_MUL_MAT && prev.opcode != HTP_OP_MUL_MAT_NX) return false;
    if (prev.params[15] != HTP_MM_VARIANT_NONE || cur.params[15] != HTP_MM_VARIANT_NONE) return false;

    const uint32_t curr_n = (uint32_t) prev.outputs.size();
    if (curr_n >= HTP_OP_MAX_OUTPUTS || curr_n + 1 >= HTP_OP_MAX_INPUTS) return false;

    const ggml_tensor * w0     = prev.inputs[0];
    const ggml_tensor * x_orig = prev.node->src[1];
    const ggml_tensor * w_in   = cur.node->src[0];
    const ggml_tensor * x_in   = cur.node->src[1];
    const ggml_tensor * d_in   = cur.node;

    auto * orig_kparams = prev.kparams<htp_mm_kernel_params>();
    const auto * cur_kparams = cur.kparams<htp_mm_kernel_params>();

    const bool tiled0  = ggml_hexagon_tensor_is_tiled(w0);
    const bool tiled_i = ggml_hexagon_tensor_is_tiled(w_in);
    auto is_hmx_mixed_quant = [](const ggml_tensor * t) -> bool {
        if (!t || !ggml_hexagon_tensor_is_tiled(t) || ggml_hexagon_tensor_is_q3k_compact(t)) return false;
        const int wt = (int) t->type;
        if (wt == GGML_TYPE_F16 || wt == GGML_TYPE_F32 || wt == GGML_TYPE_BF16) return false;
        const uint32_t tk = htp_tensor_get_tile_k(wt);
        return tk > 0u && (t->ne[0] % tk) == 0 && htp_tensor_get_tile_padded_size(wt) > 0u;
    };
    const bool types_ok = (w_in->type == w0->type) ||
                          (orig_kparams->n_hmx > 0 && cur_kparams->n_hmx > 0 &&
                           is_hmx_mixed_quant(w0) && is_hmx_mixed_quant(w_in));

    if (x_in != x_orig || !types_ok || w_in->ne[0] != w0->ne[0] ||
        w0->ne[2] != 1 || w0->ne[3] != 1 || w_in->ne[2] != 1 || w_in->ne[3] != 1 ||
        tiled_i != tiled0 ||
        orig_kparams->n_hmx != cur_kparams->n_hmx) {
        return false;
    }

    const bool collapse = htp_matmul_can_collapse(w0, x_orig, prev.node) && htp_matmul_can_collapse(w_in, x_in, d_in);
    if ((x_orig->ne[2] > 1 || x_orig->ne[3] > 1) && !collapse) return false;

    auto slab_bytes_for = [](const ggml_tensor * t) -> size_t {
        const int wt = (int) t->type;
        const uint32_t tk = htp_tensor_get_tile_k(wt);
        const uint32_t ps = htp_tensor_get_tile_padded_size(wt);
        return (tk > 0u && ps > 0u) ? (size_t) (t->ne[0] / tk) * (size_t) ps : 0u;
    };

    const ggml_tensor * w_max = w0;
    const ggml_tensor * w_heaviest = w0;
    size_t max_slab = slab_bytes_for(w0);
    bool mixed_types = (w_in->type != w0->type);
    for (uint32_t i = 1; i < curr_n; ++i) {
        const ggml_tensor * wi = prev.inputs[i];
        if (wi->ne[1] > w_max->ne[1]) {
            w_max = wi;
        }
        const size_t sb = slab_bytes_for(wi);
        if (sb > max_slab) {
            max_slab = sb;
            w_heaviest = wi;
        }
        if (wi->type != w0->type) {
            mixed_types = true;
        }
    }
    const size_t in_slab = slab_bytes_for(w_in);
    const bool need_resolve = (prev.opcode != HTP_OP_MUL_MAT_NX) ||
                              (w_in->ne[1] > w_max->ne[1]) ||
                              (mixed_types && in_slab > max_slab);
    if (w_in->ne[1] > w_max->ne[1]) {
        w_max = w_in;
    }
    if (in_slab > max_slab) {
        w_heaviest = w_in;
    }

    if (need_resolve) {
        struct htp_mm_kernel_params kparams;
        const ggml_tensor x_collapsed = collapse ? htp_tensor_collapse_rows(x_orig) : *x_orig;
        ggml_tensor w_solve = *w_max;
        if (mixed_types && w_heaviest->type != w_solve.type) {
            w_solve.type  = w_heaviest->type;
            w_solve.nb[0] = w_heaviest->nb[0];
            w_solve.nb[1] = w_heaviest->nb[1];
            w_solve.nb[2] = w_solve.nb[1] * (size_t) w_solve.ne[1];
            w_solve.nb[3] = w_solve.nb[2] * (size_t) w_solve.ne[2];
            w_solve.extra = w_heaviest->extra;
        }
        if (!htp_kparams_solve_mmnx(sess, &w_solve, &x_collapsed, curr_n + 1, &kparams)) return false;
        if (!is_supported_mul_mat_nx_kernel(&w_solve, &kparams)) return false;
        if (kparams.n_hmx != orig_kparams->n_hmx) return false;

        prev.set_kparams(kparams);
        prev.opcode = HTP_OP_MUL_MAT_NX;
    } else {
        orig_kparams->n_weights = curr_n + 1;
    }

    prev.inputs.insert(prev.inputs.begin() + curr_n, w_in);
    prev.outputs.push_back(collapse ? prev.add_dummy(htp_tensor_collapse_rows(d_in)) : d_in);
    prev.fused.push_back(cur.node);
    return true;
}

static bool fuse_mul_mat_id_nx(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (prev.opcode != HTP_OP_MUL_MAT_ID && prev.opcode != HTP_OP_MUL_MAT_ID_NX) return false;
    if (prev.params[15] != HTP_MM_VARIANT_NONE || cur.params[15] != HTP_MM_VARIANT_NONE) return false;

    const uint32_t curr_n = (uint32_t) prev.outputs.size();
    if (curr_n >= HTP_OP_MAX_OUTPUTS || curr_n + 2 >= HTP_OP_MAX_INPUTS) return false;

    const ggml_tensor * w0     = prev.inputs[0];
    const ggml_tensor * x      = prev.inputs[curr_n];
    const ggml_tensor * ids    = prev.inputs[curr_n + 1];
    const ggml_tensor * w_in   = cur.src0();
    const ggml_tensor * x_in   = cur.src1();
    const ggml_tensor * ids_in = cur.node->src[2];
    const ggml_tensor * d_in   = cur.dst();

    auto * orig_kparams = prev.kparams<htp_mm_kernel_params>();
    const auto * cur_kparams = cur.kparams<htp_mm_kernel_params>();

    if (x_in != x || ids_in != ids || w_in->type != w0->type ||
        prev.params[0] != cur.params[0] ||
        w_in->ne[0] != w0->ne[0] || w_in->ne[2] != w0->ne[2] ||
        ggml_hexagon_tensor_is_tiled(w_in) != ggml_hexagon_tensor_is_tiled(w0) ||
        ggml_hexagon_tensor_is_q3k_compact(w_in) != ggml_hexagon_tensor_is_q3k_compact(w0) ||
        orig_kparams->n_hmx != cur_kparams->n_hmx) {
        return false;
    }

    struct htp_mm_kernel_params kparams;
    if (d_in->nb[1] == prev.node->nb[1]) {
        kparams = *orig_kparams;
        kparams.n_weights = curr_n + 1;
    } else if (!htp_kparams_solve_mmidnx(sess, w0, x, d_in, curr_n + 1, &kparams)) {
        return false;
    }
    if (!is_supported_mul_mat_id_nx_kernel(w0, &kparams)) return false;

    prev.opcode = HTP_OP_MUL_MAT_ID_NX;
    prev.inputs.insert(prev.inputs.begin() + curr_n, w_in);
    prev.outputs.push_back(d_in);
    prev.fused.push_back(cur.node);
    prev.set_kparams(kparams);
    return true;
}

// M2 slab-NX: fuse two slab/chunk/slab-N MUL_MAT_ID ops (gate/up sharing act/ids) into
// one HTP_OP_MUL_MAT_ID_SLAB_NX or HTP_OP_MUL_MAT_ID_CHUNKS_NX op (N=2).
static bool fuse_mul_mat_id_slab_nx(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    const bool chunks = cur.opcode == HTP_OP_MUL_MAT_ID_CHUNKS;
    const bool slab_n = cur.opcode == HTP_OP_MUL_MAT_ID_SLAB_N;
    if (prev.opcode != cur.opcode ||
        (!chunks && !slab_n && cur.opcode != HTP_OP_MUL_MAT_ID_SLAB)) return false;
    if (prev.params[0] != cur.params[0]) return false;
    if (!ggml_hexagon_slab_nx_fuse_enabled()) return false;
    if (slab_n) {
        // Multi-peer slab-N NX:
        //   - K = 2..4 (2*K + 2 <= HTP_OP_MAX_INPUTS): explicit weight inputs for both families.
        //   - K = 5..8 (K + 2 <= HTP_OP_MAX_INPUTS): colocated chunk-buffer encoding
        //     (HTP_MM_VARIANT_SLAB_NX_COLOCATED) when every active chunk c of family A and B
        //     shares the same ggml_backend_buffer_t with signed 32-bit byte offset delta[c]
        //     carried in op_params[4..4+K-1] (zero wire-ABI impact, unlocks K=8 chunk_paging).
        if (prev.inputs.size() != cur.inputs.size() || prev.inputs.size() < 4) return false;
        const size_t K = prev.inputs.size() - 2;
        if (K < 2 || K > 8 || K + 2 > HTP_OP_MAX_INPUTS) return false;
        const bool use_colocated = (2 * K + 2 > HTP_OP_MAX_INPUTS);
        if (prev.params[15] != HTP_MM_VARIANT_NONE || cur.params[15] != HTP_MM_VARIANT_NONE) return false;

        const ggml_tensor * w0_a = prev.inputs[0];
        const ggml_tensor * x    = prev.inputs[1];
        const ggml_tensor * ids  = prev.inputs[2];
        const ggml_tensor * w0_b = cur.inputs[0];
        if (!w0_a || !w0_b || !x || !ids) return false;
        const ggml_tensor * n_a = prev.node;
        const ggml_tensor * n_b = cur.node;
        if (!n_a || !n_b) return false;
        if (n_a->src[1] != n_b->src[1] || n_a->src[2] != n_b->src[2]) return false;
        if (w0_a->ne[0] != w0_b->ne[0] || w0_a->ne[1] != w0_b->ne[1] ||
            w0_a->ne[2] != w0_b->ne[2] || w0_a->type != w0_b->type ||
            ggml_hexagon_tensor_is_tiled(w0_a) != ggml_hexagon_tensor_is_tiled(w0_b) ||
            ggml_hexagon_tensor_is_q3k_compact(w0_a) != ggml_hexagon_tensor_is_q3k_compact(w0_b)) return false;

        ggml_hexagon_slab_meta ma;
        ggml_hexagon_slab_meta mb;
        if (!ggml_hexagon_slab_meta_get(w0_a, &ma) || !ggml_hexagon_slab_meta_get(w0_b, &mb)) return false;
        if (ma.group.size() != K || mb.group.size() != K || ma.n_slots != mb.n_slots) return false;

        uint32_t inactive_a = 0;
        uint32_t inactive_b = 0;
        for (size_t i = 1; i < K; ++i) {
            if (!prev.inputs[2 + i] || !cur.inputs[2 + i]) return false;
            if (!ma.group[i]) inactive_a |= 1u << i;
            if (!mb.group[i]) inactive_b |= 1u << i;
        }

        const ggml_tensor * dst_0 = prev.dst();
        const ggml_tensor * dst_1 = n_b;
        if (!dst_0 || !dst_1) return false;

        int32_t coloc_deltas[8] = {0};
        if (use_colocated) {
            if (inactive_a != inactive_b) return false;
            if (ma.group[0] != w0_a || mb.group[0] != w0_b) return false;
            if (htp_tensors_overlap(dst_0, dst_1) ||
                htp_tensors_overlap(dst_0, x) || htp_tensors_overlap(dst_0, ids) ||
                htp_tensors_overlap(dst_1, x) || htp_tensors_overlap(dst_1, ids)) return false;
            const bool is_tiled   = ggml_hexagon_tensor_is_tiled(w0_a);
            const bool is_compact = ggml_hexagon_tensor_is_q3k_compact(w0_a);
            size_t tiled_slot_bytes = 0u;
            if (is_tiled) {
                const int wt = (w0_a->type == GGML_TYPE_F32 || w0_a->type == GGML_TYPE_BF16)
                               ? (int) GGML_TYPE_F16 : (int) w0_a->type;
                size_t slab_bytes = 0u;
                if (is_compact) {
                    slab_bytes = htp_q3k_compact_slab_size((uint32_t) w0_a->ne[0]);
                } else {
                    const uint32_t tk = htp_tensor_get_tile_k(wt);
                    const uint32_t ts = htp_tensor_get_tile_size(wt);
                    if (tk > 0u && ts > 0u) {
                        const size_t k_tiles = ((size_t) hex_round_up(w0_a->ne[0], 32) + tk - 1u) / tk;
                        slab_bytes = k_tiles * (size_t) ts;
                    }
                }
                const size_t n_row_tiles = (size_t) hex_round_up(w0_a->ne[1], 32) / 32u;
                tiled_slot_bytes = slab_bytes * n_row_tiles;
                if (slab_bytes == 0u || tiled_slot_bytes == 0u) return false;
            }

            for (size_t i = 0; i < K; ++i) {
                const ggml_tensor * ta = ma.group[i];
                const ggml_tensor * tb = mb.group[i];
                if (!ta && !tb) {
                    if (i == 0) return false;
                    coloc_deltas[i] = 0;
                    continue;
                }
                if (!ta || !tb) return false;
                if (i > 0 && (prev.inputs[2 + i] != ta || cur.inputs[2 + i] != tb)) return false;
                if (!ta->buffer || ta->buffer != tb->buffer) return false;
                if (!ta->buffer->iface.get_base || ta->buffer->size == 0) return false;
                if (!ta->data || !tb->data) return false;
                if (ta->type != w0_a->type || tb->type != w0_b->type ||
                    ta->ne[0] != w0_a->ne[0] || ta->ne[1] != w0_a->ne[1] ||
                    ta->ne[2] <= 0 || ta->ne[2] != tb->ne[2] ||
                    ta->ne[3] != 1 || tb->ne[3] != 1 ||
                    ggml_hexagon_tensor_is_tiled(ta) != is_tiled ||
                    ggml_hexagon_tensor_is_tiled(tb) != is_tiled ||
                    ggml_hexagon_tensor_is_q3k_compact(ta) != is_compact ||
                    ggml_hexagon_tensor_is_q3k_compact(tb) != is_compact) {
                    return false;
                }
                if (!is_tiled && (ta->nb[0] != w0_a->nb[0] || ta->nb[1] != w0_a->nb[1] || ta->nb[2] != w0_a->nb[2] ||
                                  tb->nb[0] != ta->nb[0]   || tb->nb[1] != ta->nb[1]   || tb->nb[2] != ta->nb[2])) {
                    return false;
                }
                if (htp_tensors_overlap(dst_0, ta) || htp_tensors_overlap(dst_0, tb) ||
                    htp_tensors_overlap(dst_1, ta) || htp_tensors_overlap(dst_1, tb)) {
                    return false;
                }
                const size_t span_bytes = is_tiled
                    ? tiled_slot_bytes * (size_t) ta->ne[2]
                    : (size_t) ta->nb[2] * (size_t) ta->ne[2];
                if (span_bytes == 0) return false;
                const uintptr_t buf_base = (uintptr_t) ta->buffer->iface.get_base(ta->buffer);
                const size_t    buf_size = ta->buffer->size;
                const uintptr_t pa       = (uintptr_t) ta->data;
                const uintptr_t pb       = (uintptr_t) tb->data;
                if (buf_base == 0 || pa < buf_base || pb < buf_base) return false;
                const size_t off_a = (size_t) (pa - buf_base);
                const size_t off_b = (size_t) (pb - buf_base);
                if (off_a > buf_size || span_bytes > buf_size - off_a) return false;
                if (off_b > buf_size || span_bytes > buf_size - off_b) return false;
                const int64_t diff = (int64_t) off_b - (int64_t) off_a;
                if (diff < (int64_t) INT32_MIN || diff > (int64_t) INT32_MAX) return false;
                coloc_deltas[i] = (int32_t) diff;
            }
        }

        struct htp_mm_kernel_params kparams {};
        if (!htp_kparams_solve_mmidnx(sess, w0_a, x, n_b, 2, &kparams)) return false;
        kparams.slab_n_slots    = ma.n_slots;
        kparams.slab_n_weights  = (uint32_t) K;
        kparams.slab_n_local0   = inactive_a;
        kparams.slab_n_local0_1 = inactive_b;
        if (!is_supported_mul_mat_id_nx_kernel(w0_a, &kparams)) return false;
        if ((size_t) kparams.vtcm_size > htp_session_vtcm_size(sess)) {
            HEX_VERBOSE("ggml-hex: %s skip slab-N ID NX fusion: VTCM needed (%d) > budget (%zu)\n",
                        htp_session_name(sess), kparams.vtcm_size, htp_session_vtcm_size(sess));
            return false;
        }

        const ggml_tensor * extra_a[8] = {};
        for (size_t i = 1; i < K; ++i) extra_a[i] = prev.inputs[2 + i];
        prev.inputs.clear();
        if (use_colocated) {
            prev.inputs.push_back(w0_a);
            prev.inputs.push_back(x);
            prev.inputs.push_back(ids);
            for (size_t i = 1; i < K; ++i) prev.inputs.push_back(extra_a[i]);
            for (size_t i = 0; i < 8; ++i) prev.params[4 + i] = (i < K) ? coloc_deltas[i] : 0;
            prev.params[15] = HTP_MM_VARIANT_SLAB_NX_COLOCATED;
        } else {
            prev.inputs.push_back(w0_a);
            prev.inputs.push_back(w0_b);
            prev.inputs.push_back(x);
            prev.inputs.push_back(ids);
            for (size_t i = 1; i < K; ++i) prev.inputs.push_back(extra_a[i]);
            for (size_t i = 1; i < K; ++i) prev.inputs.push_back(cur.inputs[2 + i]);
        }
        prev.outputs.clear();
        prev.outputs.push_back(dst_0);
        prev.outputs.push_back(dst_1);
        prev.fused.push_back(n_b);
        prev.opcode = HTP_OP_MUL_MAT_ID_SLAB_NX;
        prev.set_kparams(kparams);

        ggml_hexagon_slab_note_nx_fusion(true);
        HEX_VERBOSE("ggml-hex: %s fused MUL_MAT_ID_SLAB_NX (N=2, K=%zu%s) : n_slots %u inact 0x%x/0x%x\n",
                    htp_session_name(sess), K, use_colocated ? ", colocated" : "",
                    ma.n_slots, inactive_a, inactive_b);
        return true;
    }
    if (prev.inputs.size() != 4 || cur.inputs.size() != 4) return false;

    const ggml_tensor * w0_a = prev.inputs[0];
    const ggml_tensor * x    = prev.inputs[1];
    const ggml_tensor * ids  = prev.inputs[2];
    const ggml_tensor * w1_a = prev.inputs[3];
    const ggml_tensor * w0_b = cur.inputs[0];
    const ggml_tensor * w1_b = cur.inputs[3];
    if (!w0_a || !w0_b || !x || !ids || !w1_a || !w1_b) return false;

    const ggml_tensor * n_a = prev.node;
    const ggml_tensor * n_b = cur.node;
    if (!n_a || !n_b) return false;
    if (n_a->src[1] != n_b->src[1] || n_a->src[2] != n_b->src[2]) return false;
    if (w0_a->ne[0] != w0_b->ne[0] || w0_a->ne[2] != w0_b->ne[2] || w0_a->type != w0_b->type ||
        ggml_hexagon_tensor_is_q3k_compact(w0_a) != ggml_hexagon_tensor_is_q3k_compact(w0_b)) return false;
    if (w1_a->type != w1_b->type || w1_a->ne[0] != w1_b->ne[0] ||
        w1_a->ne[1] != w1_b->ne[1] || w1_a->ne[2] != w1_b->ne[2]) return false;

    ggml_hexagon_slab_meta ma;
    ggml_hexagon_slab_meta mb;
    if (!ggml_hexagon_slab_meta_get(w0_a, &ma) || !ggml_hexagon_slab_meta_get(w0_b, &mb)) return false;
    if (chunks ? (!ma.chunk_routes || !mb.chunk_routes || ma.n_local0 != mb.n_local0) : (!ma.peer || !mb.peer)) return false;
    if (ma.n_slots != mb.n_slots) return false;

    struct htp_mm_kernel_params kparams {};
    if (!htp_kparams_solve_mmidnx(sess, w0_a, x, n_b, 2, &kparams)) return false;
    kparams.slab_n_slots    = ma.n_slots;
    kparams.slab_n_local0   = ma.n_local0;
    kparams.slab_n_local0_1 = mb.n_local0;
    if (!is_supported_mul_mat_id_nx_kernel(w0_a, &kparams)) return false;
    if ((size_t) kparams.vtcm_size > htp_session_vtcm_size(sess)) {
        HEX_VERBOSE("ggml-hex: %s skip slab ID NX fusion: VTCM needed (%d) > budget (%zu)\n",
                    htp_session_name(sess), kparams.vtcm_size, htp_session_vtcm_size(sess));
        return false;
    }

    const ggml_tensor * dst_0 = prev.dst();
    const ggml_tensor * dst_1 = n_b;

    prev.inputs.clear();
    prev.inputs.push_back(w0_a);   // weight0 (gate) slab0
    prev.inputs.push_back(w0_b);   // weight1 (up) slab0
    prev.inputs.push_back(x);
    prev.inputs.push_back(ids);
    prev.inputs.push_back(w1_a);   // weight0 (gate) slab1 / routes
    prev.inputs.push_back(w1_b);   // weight1 (up) slab1 / routes
    prev.outputs.clear();
    prev.outputs.push_back(dst_0);
    prev.outputs.push_back(dst_1);
    prev.fused.push_back(n_b);
    prev.opcode = chunks ? HTP_OP_MUL_MAT_ID_CHUNKS_NX : HTP_OP_MUL_MAT_ID_SLAB_NX;
    prev.set_kparams(kparams);

    ggml_hexagon_slab_note_nx_fusion(true);
    HEX_VERBOSE("ggml-hex: %s fused MUL_MAT_ID_%s_NX (N=2) : n_slots %u l0 %u/%u\n",
                htp_session_name(sess), chunks ? "CHUNKS" : "SLAB", ma.n_slots, ma.n_local0, mb.n_local0);
    return true;
}

static bool fuse_gdn_cpy(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    GGML_UNUSED(sess);
    if (prev.opcode != HTP_OP_GATED_DELTA_NET || prev.outputs.empty() || prev.outputs.size() > 2) return false;

    const ggml_tensor * gdn_out  = prev.outputs[0];
    const ggml_tensor * cpy_node = cur.node;
    const ggml_tensor * cpy_src  = cur.src0();
    const ggml_tensor * cpy_dst  = cur.dst();

    if (gdn_out->type != GGML_TYPE_F32 || cpy_src->type != GGML_TYPE_F32) return false;
    if ((gdn_out->flags & GGML_TENSOR_FLAG_OUTPUT) || (cpy_node->flags & GGML_TENSOR_FLAG_OUTPUT)) return false;

    const ggml_tensor * v = prev.node->src[2];
    if (!v) return false;

    const int64_t S_v       = v->ne[0];
    const int64_t H         = v->ne[1];
    const int64_t n_tokens  = v->ne[2];
    const int64_t n_seqs    = v->ne[3];
    const int64_t K         = ggml_get_op_params_i32(prev.node, 0);
    const size_t  tail_off  = (size_t) S_v * H * n_tokens * n_seqs * sizeof(float);
    const int64_t D         = S_v * S_v * H;
    const int64_t n_written = std::min<int64_t>(n_tokens, K);

    if (prev.outputs.size() == 1) {
        if (cpy_dst->type != GGML_TYPE_F32) return false;
        if (cpy_src->op != GGML_OP_VIEW || !htp_same_tensor_data(cpy_src->view_src, gdn_out) ||
            cpy_src->view_offs != tail_off || !ggml_is_contiguous(cpy_src)) {
            return false;
        }
        const bool match_all   = (cpy_dst->ne[2] == n_written);
        const bool match_slot0 = (cpy_dst->ne[2] == 1 && n_written > 1);
        if (cpy_dst->ne[0] != D || cpy_dst->ne[1] != n_seqs || (!match_all && !match_slot0) ||
            !ggml_is_contiguous(cpy_dst)) {
            return false;
        }
        prev.outputs.push_back(cpy_dst);
        prev.fused.push_back(cur.node);
        return true;
    }

    // Second CPY fusion: FP16 rollback snapshot planes 1..n_written-1 -> dsts[2]
    if (prev.outputs[1]->type != GGML_TYPE_F32 || prev.outputs[1]->ne[2] != 1 || n_written <= 1) {
        return false;
    }
    if (cpy_dst->type != GGML_TYPE_F16) return false;

    const size_t snap_src_off = tail_off + (size_t) D * (size_t) n_seqs * sizeof(float);
    if (cpy_src->op != GGML_OP_VIEW || !htp_same_tensor_data(cpy_src->view_src, gdn_out) ||
        cpy_src->view_offs != snap_src_off || !ggml_is_contiguous(cpy_src)) {
        return false;
    }
    const bool shape_flat = (cpy_dst->ne[0] == D && cpy_dst->ne[1] == n_seqs &&
                             cpy_dst->ne[2] == n_written - 1 && cpy_dst->ne[3] == 1);
    const bool shape_sv   = (n_seqs == 1 && cpy_dst->ne[0] == S_v && cpy_dst->ne[1] == S_v * H &&
                             cpy_dst->ne[2] == n_written - 1 && cpy_dst->ne[3] == 1);
    if ((!shape_flat && !shape_sv) || !ggml_are_same_shape(cpy_src, cpy_dst) ||
        !ggml_is_contiguous(cpy_dst)) {
        return false;
    }

    prev.outputs.push_back(cpy_dst);
    prev.fused.push_back(cur.node);
    auto * kp = prev.kparams<htp_gdn_kernel_params>();
    kp->flags |= HTP_GDN_FLAG_FP16_SNAP_OUT;
    return true;
}

static bool fuse_ssm_conv_silu(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    GGML_UNUSED(sess);
    if (prev.opcode != HTP_OP_SSM_CONV) return false;

    auto * kparams = prev.kparams<htp_ssm_conv_kernel_params>();
    if (kparams->silu) return false;
    if (!htp_match_consumer(prev, cur, /*commutative=*/ false)) return false;

    const ggml_tensor * conv_dst = prev.dst();
    const ggml_tensor * dst      = (cur.node && cur.node->data == cur.dst()->data &&
                                    ggml_nelements(cur.node) == ggml_nelements(cur.dst()) &&
                                    ggml_is_contiguous(cur.node) && ggml_is_contiguous(cur.dst()))
                                   ? cur.node : cur.dst();
    if (!ggml_are_same_layout(conv_dst, dst)) return false;
    const ggml_tensor * in0 = prev.inputs[0];
    const ggml_tensor * in1 = prev.inputs[1];
    const bool direct_overlap_ok =
        (kparams->direct == HTP_SSM_CONV_DIRECT_UNTRANSPOSED) ||
        ((kparams->direct != 0) && (dst->data == in0->data) && (dst->nb[1] == in0->nb[0]));
    if ((!direct_overlap_ok && htp_tensors_overlap(dst, in0)) || htp_tensors_overlap(dst, in1)) return false;
    // In direct==1 mode, op_ssm_conv_f32_direct copies all of src2 (state) into VTCM and flushes
    // dma0 before any HVX worker writes dst, so dst overlapping prev.inputs[2] is safe.
    if (kparams->direct == 0 && prev.inputs.size() > 2 && htp_tensors_overlap(dst, prev.inputs[2])) return false;

    kparams->silu   = 1;
    prev.outputs[0] = dst;
    prev.fused.push_back(cur.node);
    return true;
}

static bool fuse_cont_transpose_ssm_conv(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (prev.opcode != HTP_OP_CPY || cur.opcode != HTP_OP_SSM_CONV) return false;
    if (htp_session_mdev_count(sess) > 1) return false;
    if (!prev.fused.empty() || !cur.fused.empty()) return false;
    if (!prev.node || prev.node->op != GGML_OP_CONT) return false;
    if (prev.inputs.size() != 1 || prev.outputs.size() != 1 || cur.inputs.size() != 2 || cur.outputs.size() != 1) {
        return false;
    }

    const ggml_tensor * cont_dst = prev.outputs[0];
    if (!cont_dst || !ggml_hexagon_tensor_is_fuseable(cont_dst)) return false;
    if (!htp_same_tensor_data(cur.inputs[0], cont_dst)) return false;

    const ggml_tensor * tr = prev.inputs[0];
    if (!tr || tr->op != GGML_OP_TRANSPOSE || tr->type != GGML_TYPE_F32 || tr->view_offs != 0) return false;
    const ggml_tensor * raw_in = tr->src[0];
    if (!raw_in || raw_in->type != GGML_TYPE_F32 || !ggml_is_contiguous(raw_in)) return false;

    const auto * sk = cur.kparams<htp_ssm_conv_kernel_params>();
    if (sk->direct != 0 || (sk->flags & HTP_SSM_CONV_FLAG_TREE_VERIFY) != 0 ||
        sk->d_conv != 4u || sk->n_s != 1u || sk->n_t == 0u || sk->n_t > 16u ||
        (sk->d_inner & 31u) != 0u) {
        return false;
    }

    const uint32_t C   = sk->d_inner;
    const uint32_t n_t = sk->n_t;
    if (raw_in->ne[0] != (int64_t) C || raw_in->ne[1] != (int64_t) (3u + n_t) ||
        raw_in->ne[2] != 1 || raw_in->ne[3] != 1) {
        return false;
    }

    const ggml_tensor * kernel = cur.inputs[1];
    const ggml_tensor * dst    = cur.outputs[0];
    if (!kernel || !dst || kernel->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    if (!ggml_is_contiguous(kernel) || !ggml_is_contiguous(dst)) return false;
    // op_ssm_conv_f32_direct_untransposed synchronizes all threads after src0 DMA completes
    // when dst overlaps raw_in, so only dst/kernel overlap is disallowed.
    if (htp_tensors_overlap(dst, kernel)) return false;

    const uint32_t max_hvx   = htp_session_n_hvx(sess);
    const uint32_t c_blocks  = C / 32u;
    const uint32_t n_hvx     = (std::min)(max_hvx, c_blocks > 0u ? c_blocks : 1u);
    const uint32_t c_per_hvx = hex_round_up((C + n_hvx - 1u) / n_hvx, 32u);
    const size_t   w_raw_b   = hex_round_up((size_t) c_per_hvx * 4u * sizeof(float), 128) + 128;
    const size_t   w_T_b     = hex_round_up((size_t) 4u * c_per_hvx * sizeof(float), 128);
    const size_t   seq_row_b = hex_round_up((size_t) c_per_hvx * sizeof(float), 128);
    const size_t   seq_T_b   = (size_t) (3u + n_t) * seq_row_b;
    const size_t   dst_b     = (size_t) n_t * seq_row_b;
    const size_t   tot_vtcm  = (size_t) n_hvx * (w_raw_b + w_T_b + seq_T_b + dst_b);
    if (tot_vtcm > htp_session_vtcm_size(sess)) return false;

    htp_ssm_conv_kernel_params new_kp = *sk;
    new_kp.n_hvx     = n_hvx;
    new_kp.direct    = HTP_SSM_CONV_DIRECT_UNTRANSPOSED;
    new_kp.vtcm_size = (uint32_t) tot_vtcm;

    const ggml_tensor * cont_node = prev.node;
    prev.opcode = HTP_OP_SSM_CONV;
    prev.node   = cur.node;
    memcpy(prev.params, cur.params, sizeof(prev.params));
    prev.inputs  = { raw_in, kernel };
    prev.outputs = { dst };
    prev.set_kparams(new_kp);
    if (cont_node) prev.fused.push_back(cont_node);
    return true;
}

static bool fuse_concat_ssm_conv(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (prev.opcode != HTP_OP_CONCAT || cur.opcode != HTP_OP_SSM_CONV) return false;
    if (htp_session_mdev_count(sess) > 1) return false;
    if (!htp_match_consumer(prev, cur, /*commutative=*/ false)) return false;
    if (prev.inputs.size() != 2 || cur.inputs.size() != 2 || cur.outputs.size() != 1) return false;

    const auto * ck = prev.kparams<htp_concat_kernel_params>();
    const auto * sk = cur.kparams<htp_ssm_conv_kernel_params>();
    if (ck->dim != 0 || sk->direct != 0 || (sk->flags & HTP_SSM_CONV_FLAG_TREE_VERIFY) != 0) return false;
    if (sk->d_conv != 4 || sk->n_s != 1 || sk->n_t < 16 || (sk->d_inner & 31u) != 0) return false;

    const ggml_tensor * state   = prev.inputs[0];
    const ggml_tensor * x_trans = prev.inputs[1];
    const ggml_tensor * kernel  = cur.inputs[1];
    const ggml_tensor * dst     = cur.dst();
    if (!state || !x_trans || !kernel || !dst) return false;

    if (state->type != GGML_TYPE_F32 || x_trans->type != GGML_TYPE_F32 ||
        kernel->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }

    const int64_t C = sk->d_inner;
    const int64_t T = sk->n_t;
    if (state->ne[0] != 3 || state->ne[1] != C || state->ne[2] != 1 || state->ne[3] != 1 ||
        !ggml_is_contiguous(state)) {
        return false;
    }
    if (x_trans->ne[0] != T || x_trans->ne[1] != C || x_trans->ne[2] != 1 || x_trans->ne[3] != 1) {
        return false;
    }
    // x_trans must be transposed [T, C] backed by contiguous token rows [C, T]
    if (x_trans->nb[1] != sizeof(float) || x_trans->nb[0] < (size_t) C * sizeof(float)) {
        return false;
    }
    if (!ggml_is_contiguous(kernel) || !ggml_is_contiguous(dst)) {
        return false;
    }
    const bool inplace_x = (dst->data == x_trans->data) && (dst->nb[1] == x_trans->nb[0]);
    if ((!inplace_x && htp_tensors_overlap(dst, x_trans)) ||
        htp_tensors_overlap(dst, kernel) || htp_tensors_overlap(dst, state)) {
        return false;
    }

    const uint32_t max_hvx = htp_session_n_hvx(sess);
    const uint32_t n_hvx   = (uint32_t) std::min<int64_t>(max_hvx > 0 ? max_hvx : 1, T);
    const size_t w_raw_b   = ((size_t) C * 4 * sizeof(float) + 127u) & ~127u;
    const size_t w_T_b     = ((size_t) 4 * C * sizeof(float) + 127u) & ~127u;
    const size_t st_raw_b  = ((size_t) 3 * C * sizeof(float) + 127u) & ~127u;
    const size_t st_T_b    = ((size_t) 3 * C * sizeof(float) + 127u) & ~127u;
    const size_t row_b     = ((size_t) C * sizeof(float) + 127u) & ~127u;
    const size_t bnd_b     = (n_hvx > 1) ? (size_t) (n_hvx - 1) * 3u * row_b : 0;
    const size_t total_vtcm = (w_raw_b + 128u) + w_T_b + (st_raw_b + 128u) + st_T_b + bnd_b + (size_t) n_hvx * 7u * row_b;
    if (total_vtcm > htp_session_vtcm_size(sess)) {
        return false;
    }

    htp_ssm_conv_kernel_params new_kp = *sk;
    new_kp.n_hvx     = n_hvx;
    new_kp.direct    = 1;
    new_kp.vtcm_size = (uint32_t) total_vtcm;

    prev.opcode  = HTP_OP_SSM_CONV;
    prev.inputs  = { x_trans, kernel, state };
    prev.outputs = { dst };
    memset(prev.params, 0, sizeof(prev.params));
    prev.set_kparams(new_kp);
    if (cur.node) {
        prev.fused.push_back(cur.node);
    }
    for (const auto * f : cur.fused) {
        prev.fused.push_back(f);
    }
    return true;
}

static bool fuse_repeat_get_rows(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (prev.opcode != HTP_OP_REPEAT) return false;
    if (!htp_match_consumer(prev, cur, /*commutative=*/ false)) return false;

    const ggml_tensor * repeat_out  = prev.dst();
    const ggml_tensor * repeat_src0 = prev.src0();
    const ggml_tensor * gr_src1     = cur.src1();
    const ggml_tensor * gr_dst      = cur.dst();

    if (repeat_src0->ne[0] != repeat_out->ne[0] || repeat_src0->ne[1] != repeat_out->ne[1]) return false;
    if (repeat_src0->type != repeat_out->type) return false;

    struct htp_get_rows_kernel_params kparams;
    if (!htp_kparams_solve_repeat_get_rows(sess, repeat_src0, gr_src1, gr_dst, &kparams) || kparams.vtcm_size == 0) return false;

    prev.opcode  = HTP_OP_GET_ROWS;
    prev.inputs  = { repeat_src0, gr_src1 };
    prev.outputs = { gr_dst };
    prev.fused.push_back(cur.node);
    prev.set_kparams(kparams);
    return true;
}

// Fuse GET_ROWS(src0 [D, V], idx [N]) -> [optional RESHAPE([D, N0, B])] -> TRANSPOSE([N0, D, B]) -> CONT([N0, D, B])
// into a single HTP_OP_GET_ROWS (HTP_GET_ROWS_KERNEL_TRANSPOSE), eliminating the intermediate [D, N] F32 DDR round-trip.
static bool fuse_get_rows_transpose(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (prev.opcode != HTP_OP_GET_ROWS || prev.params[15] != 0 ||
        prev.inputs.size() != 2 || prev.outputs.size() != 1 || !prev.fused.empty()) {
        return false;
    }
    if (cur.opcode != HTP_OP_CPY || !cur.node || cur.node->op != GGML_OP_CONT ||
        cur.inputs.size() != 1 || cur.outputs.size() != 1 || !cur.fused.empty()) {
        return false;
    }

    const ggml_tensor * gr_dst = prev.dst();
    if (!gr_dst || gr_dst->op != GGML_OP_GET_ROWS ||
        gr_dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(gr_dst) ||
        (gr_dst->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        !ggml_hexagon_tensor_is_fuseable(gr_dst)) {
        return false;
    }
    const auto * prev_kp = prev.kparams<htp_get_rows_kernel_params>();
    if (prev_kp->kernel_type != HTP_GET_ROWS_KERNEL_FLAT &&
        prev_kp->kernel_type != HTP_GET_ROWS_KERNEL_TILED &&
        prev_kp->kernel_type != HTP_GET_ROWS_KERNEL_SAMETYPE) {
        return false;
    }

    const ggml_tensor * tr = cur.src0();
    if (!tr || tr->op != GGML_OP_TRANSPOSE || tr->type != GGML_TYPE_F32 || tr->view_offs != 0 ||
        (tr->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        !ggml_hexagon_tensor_is_fuseable(tr)) {
        return false;
    }

    const ggml_tensor * base = tr->src[0];
    if (!base || base->type != GGML_TYPE_F32 || tr->view_src != gr_dst) {
        return false;
    }
    if (base->op == GGML_OP_RESHAPE) {
        if (base->view_offs != 0 || (base->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            !ggml_hexagon_tensor_is_fuseable(base) ||
            base->src[0] != gr_dst || base->view_src != gr_dst) {
            return false;
        }
        if (base->ne[0] != gr_dst->ne[0] || base->ne[3] != 1 ||
            base->ne[1] * base->ne[2] != gr_dst->ne[1] * gr_dst->ne[2] * gr_dst->ne[3] ||
            !ggml_is_contiguous(base)) {
            return false;
        }
    } else if (base != gr_dst || gr_dst->ne[3] != 1) {
        return false;
    }

    // Verify tr is an exact dim-0 <-> dim-1 transpose of base
    if (tr->ne[0] != base->ne[1] || tr->ne[1] != base->ne[0] ||
        tr->ne[2] != base->ne[2] || tr->ne[3] != 1 ||
        tr->nb[0] != base->nb[1] || tr->nb[1] != base->nb[0] ||
        tr->nb[2] != base->nb[2]) {
        return false;
    }

    const ggml_tensor * cont_dst = cur.dst();
    if (!cont_dst || cont_dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(cont_dst) ||
        cont_dst->ne[0] != tr->ne[0] || cont_dst->ne[1] != tr->ne[1] ||
        cont_dst->ne[2] != tr->ne[2] || cont_dst->ne[3] != 1) {
        return false;
    }
    // Reject any buffer aliasing with src0 or src1 (concurrent gather+transpose writes would
    // overwrite unread input rows under gallocr buffer reuse, even for same-pointer in-place).
    if (htp_tensors_overlap(cont_dst, prev.src0()) || htp_tensors_overlap(cont_dst, prev.src1())) {
        return false;
    }

    struct htp_get_rows_kernel_params kp;
    if (!htp_kparams_solve_get_rows_transpose(sess, prev.src0(), prev.src1(), cont_dst, &kp)) {
        return false;
    }

    prev.outputs = { cont_dst };
    prev.fused.push_back(cur.node);
    prev.set_kparams(kp);
    return true;
}

// Fuse GET_ROWS(src0 [D*H, V], idx [N]) -> RESHAPE([D, H, N]) -> PERMUTE(0,2,1,3)([D, N, H]) -> CPY(F16)
// into a single HTP_OP_GET_ROWS (HTP_GET_ROWS_KERNEL_HEAD_SPLIT_F16), eliminating the intermediate
// [D*H, N] F32 DDR round-trip and F16->F32->F16 conversion pass on QSA KV prefix gathering.
static bool fuse_get_rows_head_split_f16(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (prev.opcode != HTP_OP_GET_ROWS || prev.params[15] != 0 ||
        prev.inputs.size() != 2 || prev.outputs.size() != 1 || !prev.fused.empty()) {
        return false;
    }
    if (cur.opcode != HTP_OP_CPY || !cur.node || cur.node->op != GGML_OP_CPY ||
        cur.inputs.size() < 1 || cur.outputs.size() != 1 || !cur.fused.empty()) {
        return false;
    }

    const ggml_tensor * gr_dst = prev.dst();
    if (!gr_dst || gr_dst->op != GGML_OP_GET_ROWS ||
        gr_dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(gr_dst) ||
        gr_dst->ne[2] != 1 || gr_dst->ne[3] != 1 ||
        (gr_dst->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        !ggml_hexagon_tensor_is_fuseable(gr_dst)) {
        return false;
    }
    const auto * prev_kp = prev.kparams<htp_get_rows_kernel_params>();
    if (prev_kp->kernel_type != HTP_GET_ROWS_KERNEL_FLAT &&
        prev_kp->kernel_type != HTP_GET_ROWS_KERNEL_SAMETYPE) {
        return false;
    }

    const ggml_tensor * perm = cur.src0();
    if (!perm || perm->op != GGML_OP_PERMUTE || perm->type != GGML_TYPE_F32 || perm->view_offs != 0 ||
        (perm->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        !ggml_hexagon_tensor_is_fuseable(perm) ||
        perm->view_src != gr_dst) {
        return false;
    }

    const ggml_tensor * base = perm->src[0];
    if (!base || base->op != GGML_OP_RESHAPE || base->type != GGML_TYPE_F32 || base->view_offs != 0 ||
        (base->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        !ggml_hexagon_tensor_is_fuseable(base) ||
        base->src[0] != gr_dst || base->view_src != gr_dst || !ggml_is_contiguous(base)) {
        return false;
    }

    const int64_t D = base->ne[0];
    const int64_t H = base->ne[1];
    const int64_t N = base->ne[2];
    if (D <= 0 || H <= 0 || N <= 0 || base->ne[3] != 1 ||
        D * H != gr_dst->ne[0] || N != gr_dst->ne[1]) {
        return false;
    }

    // Verify perm is an exact (0, 2, 1, 3) permute of base [D, H, N, 1] -> [D, N, H, 1]
    if (perm->ne[0] != D || perm->ne[1] != N || perm->ne[2] != H || perm->ne[3] != 1 ||
        perm->nb[0] != base->nb[0] || perm->nb[1] != base->nb[2] || perm->nb[2] != base->nb[1]) {
        return false;
    }

    const ggml_tensor * cpy_dst = cur.dst();
    const bool valid_dst_type = cpy_dst &&
        (cpy_dst->type == GGML_TYPE_F16 ||
         (cpy_dst->type == GGML_TYPE_Q8_0 && prev.src0() && prev.src0()->type == GGML_TYPE_Q8_0));
    if (!valid_dst_type || !ggml_is_contiguous(cpy_dst) ||
        cpy_dst->ne[0] != D || cpy_dst->ne[1] != N || cpy_dst->ne[2] != H || cpy_dst->ne[3] != 1) {
        return false;
    }
    if (htp_tensors_overlap(cpy_dst, prev.src0()) || htp_tensors_overlap(cpy_dst, prev.src1())) {
        return false;
    }

    struct htp_get_rows_kernel_params kp;
    if (!htp_kparams_solve_get_rows_head_split_f16(sess, prev.src0(), prev.src1(), nullptr, cpy_dst, &kp)) {
        return false;
    }

    prev.outputs = { cpy_dst };
    prev.fused.push_back(cur.node);
    prev.set_kparams(kp);
    return true;
}

// Absorb trailing CONCAT(K_pre_f16 [D, N, H], K_blk_f16 [D, B, H], dim=1) into
// HTP_GET_ROWS_KERNEL_HEAD_SPLIT_F16 so gathered KV prefix + current block are written
// directly to the final Flash-Attention KV buffer in a single pass.
static bool fuse_get_rows_head_split_concat(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (prev.opcode != HTP_OP_GET_ROWS || prev.params[15] != 0 ||
        prev.inputs.size() != 2 || prev.outputs.size() != 1) {
        return false;
    }
    const auto * prev_kp = prev.kparams<htp_get_rows_kernel_params>();
    if ((prev_kp->kernel_type != HTP_GET_ROWS_KERNEL_HEAD_SPLIT_F16 &&
         prev_kp->kernel_type != HTP_GET_ROWS_KERNEL_HEAD_SPLIT_Q8_0) ||
        (prev_kp->flags & HTP_GET_ROWS_FLAG_HEAD_SPLIT_CONCAT) != 0u) {
        return false;
    }
    if (cur.opcode != HTP_OP_CONCAT || !cur.node || cur.node->op != GGML_OP_CONCAT ||
        cur.inputs.size() != 2 || cur.outputs.size() != 1 || !cur.fused.empty()) {
        return false;
    }
    if (ggml_get_op_params_i32(cur.node, 0) != 1) {
        return false;
    }

    const ggml_tensor * prev_dst = prev.dst();
    const ggml_tensor * src_tail = cur.src1();
    const ggml_tensor * cat_dst  = cur.dst();
    if (!prev_dst || !src_tail || !cat_dst ||
        !ggml_hexagon_tensor_is_fuseable(prev_dst) ||
        cur.src0() != prev_dst) {
        return false;
    }
    if (htp_tensors_overlap(cat_dst, prev.src0()) ||
        htp_tensors_overlap(cat_dst, prev.src1()) ||
        htp_tensors_overlap(cat_dst, src_tail)) {
        return false;
    }

    struct htp_get_rows_kernel_params kp;
    if (!htp_kparams_solve_get_rows_head_split_f16(sess, prev.src0(), prev.src1(), src_tail, cat_dst, &kp)) {
        return false;
    }

    prev.inputs.push_back(src_tail);
    prev.outputs = { cat_dst };
    prev.fused.push_back(cur.node);
    prev.set_kparams(kp);
    return true;
}

static bool fuse_unary_mul_glu(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (prev.params[15] != 0) return false;
    htp_op_code glu_op = HTP_OP_INVALID;
    switch (prev.opcode) {
        case HTP_OP_UNARY_SILU:       glu_op = HTP_OP_GLU_SWIGLU;      break;
        case HTP_OP_UNARY_GELU:       glu_op = HTP_OP_GLU_GEGLU;       break;
        case HTP_OP_UNARY_GELU_QUICK: glu_op = HTP_OP_GLU_GEGLU_QUICK; break;
        case HTP_OP_UNARY_GELU_ERF:   glu_op = HTP_OP_GLU_GEGLU_ERF;   break;
        case HTP_OP_UNARY_RELU:       glu_op = HTP_OP_GLU_REGLU;       break;
        case HTP_OP_UNARY_SIGMOID:    glu_op = HTP_OP_GLU_SIGMOID;     break;
        default: return false;
    }

    const ggml_tensor * up = nullptr;
    if (!htp_match_consumer(prev, cur, /*commutative=*/ true, &up)) return false;

    const ggml_tensor * matched       = (cur.src1() == up) ? cur.src0() : cur.src1();
    const ggml_tensor * prev_out_orig = (prev.node && prev.fused.empty()) ? prev.node : prev.dst();
    if (!matched || !prev_out_orig ||
        !ggml_are_same_shape(prev_out_orig, matched) ||
        !ggml_are_same_stride(prev_out_orig, matched)) {
        return false;
    }

    // Use uncollapsed graph tensor for gate: htp_opnode_collapse() may have split
    // prev.inputs[0]/prev.outputs[0] when nrows < n_hvx (e.g. B=7 on 8-HVX v85),
    // which otherwise causes shape/stride mismatch against uncollapsed MUL inputs.
    const ggml_tensor * gate = (prev.node && prev.node->op == GGML_OP_UNARY && prev.fused.empty() && prev.node->src[0])
                               ? prev.node->src[0]
                               : prev.src0();
    const ggml_tensor * dst  = cur.dst();
    if (!gate || !up || !dst) return false;
    if (htp_inplace_overlap_unsafe(dst, gate) || htp_inplace_overlap_unsafe(dst, up)) return false;

    htp_opnode cand = prev;
    cand.dummy.clear();
    cand.opcode  = glu_op;
    cand.inputs  = { gate, up };
    cand.outputs = { dst };
    if (!htp_kparams_solve(sess, cand)) return false;

    cand.fused.push_back(cur.node);
    memset(cand.params, 0, sizeof(cand.params));
    prev = std::move(cand);
    return true;
}

static bool fuse_mul_mul_scalar(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (prev.opcode != HTP_OP_MUL || prev.inputs.size() != 2) return false;

    const auto * k0 = prev.kparams<htp_binary_kernel_params>();
    const auto * k1 = cur.kparams<htp_binary_kernel_params>();
    if (k0->kernel_type != HTP_BINARY_KERNEL_SCALAR || k1->kernel_type != HTP_BINARY_KERNEL_SCALAR) return false;
    if (k0->src1_strided || k1->src1_strided) return false;

    const ggml_tensor * src2 = nullptr;
    if (!htp_match_consumer(prev, cur, /*commutative=*/ false, &src2)) return false;

    const ggml_tensor * src1 = prev.src1();
    const ggml_tensor * dst  = cur.dst();
    if (!ggml_are_same_shape(src1, src2) || !htp_same_shape_and_contiguity(prev.dst(), dst)) return false;
    if (htp_inputs_overlap_unsafe(prev, dst, src2)) return false;

    const size_t vtcm_size = htp_session_vtcm_size(sess);
    struct htp_binary_kernel_params kparams = *k0;
    kparams.src2_size       = kparams.src1_size;
    kparams.rows_per_buffer = 0;
    if (kparams.src1_size > 65536 || kparams.src1_size + kparams.src2_size > vtcm_size) return false;

    struct htp_binary_vtcm_layout L;
    htp_binary_vtcm_layout_build(&L, &kparams, vtcm_size);
    if (L.rows_per_buffer == 0 || L.total_bytes > vtcm_size) return false;

    kparams.rows_per_buffer = L.rows_per_buffer;
    kparams.vtcm_size       = L.total_bytes;

    prev.inputs.push_back(src2);
    prev.outputs[0] = dst;
    prev.fused.push_back(cur.node);
    prev.set_kparams(kparams);
    return true;
}

static bool fuse_binary_nx(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (prev.opcode != cur.opcode) return false;
    if (prev.params[15] != HTP_BINARY_VARIANT_NONE || cur.params[15] != HTP_BINARY_VARIANT_NONE) return false;

    const uint32_t curr_n = (uint32_t) prev.inputs.size();
    if (curr_n < 2 || curr_n >= HTP_OP_MAX_INPUTS) return false;

    const auto * k0 = prev.kparams<htp_binary_kernel_params>();
    const auto * k1 = cur.kparams<htp_binary_kernel_params>();
    const bool k0_ok = (k0->kernel_type == HTP_BINARY_KERNEL_SAME_SHAPE) ||
                       (k0->kernel_type == HTP_BINARY_KERNEL_CHUNKED && !k0->is_scalar);
    const bool k1_ok = (k1->kernel_type == HTP_BINARY_KERNEL_SAME_SHAPE) ||
                       (k1->kernel_type == HTP_BINARY_KERNEL_CHUNKED && !k1->is_scalar);
    if (!k0_ok || !k1_ok) return false;

    const bool is_comm = (cur.opcode == HTP_OP_ADD || cur.opcode == HTP_OP_MUL);
    const ggml_tensor * new_src = nullptr;
    if (!htp_match_consumer(prev, cur, is_comm, &new_src)) return false;

    const ggml_tensor * src0 = prev.inputs[0];
    const ggml_tensor * dst  = cur.dst();
    if (!ggml_are_same_shape(src0, prev.inputs[1]) ||
        !ggml_are_same_shape(src0, new_src) ||
        !htp_same_shape_and_contiguity(prev.dst(), dst)) {
        return false;
    }
    if (htp_inputs_overlap_unsafe(prev, dst, new_src)) return false;

    const size_t vtcm_size = htp_session_vtcm_size(sess);
    struct htp_binary_kernel_params kparams = *k0;
    struct htp_binary_vtcm_layout L;
    memset(&L, 0, sizeof(L));

    const uint32_t n_srcs = curr_n + 1;
    if (k0->kernel_type == HTP_BINARY_KERNEL_SAME_SHAPE || k1->kernel_type == HTP_BINARY_KERNEL_SAME_SHAPE) {
        if (k0->kernel_type != HTP_BINARY_KERNEL_SAME_SHAPE) {
            kparams = *k1;
        }
        kparams.n_srcs          = (uint8_t) n_srcs;
        kparams.rows_per_buffer = 0;

        auto check_split = [&](const ggml_tensor * t) {
            if (src0->ne[2] > 1 && t->nb[2] != t->ne[1] * t->nb[1]) kparams.split_at_ne01 = 1;
            if (src0->ne[3] > 1 && t->nb[3] != t->ne[2] * t->nb[2]) kparams.split_at_ne02 = 1;
        };
        for (const auto * in : prev.inputs) check_split(in);
        check_split(new_src);
        check_split(dst);

        htp_binary_vtcm_layout_build(&L, &kparams, vtcm_size);
    }

    if (L.rows_per_buffer == 0 || L.total_bytes == 0 || L.total_bytes > vtcm_size) {
        bool all_contig = ggml_is_contiguous(new_src) && ggml_is_contiguous(dst);
        for (const auto * in : prev.inputs) {
            all_contig = all_contig && ggml_is_contiguous(in);
        }
        if (!all_contig) return false;

        const uint32_t total_elems = (uint32_t) ggml_nelements(src0);
        const uint32_t elem_size   = (uint32_t) ggml_type_size(src0->type);
        const uint32_t max_hvx     = htp_session_n_hvx(sess);
        if (!htp_binary_solve_chunked(&L, &kparams, total_elems, elem_size, max_hvx, n_srcs, false, vtcm_size)) {
            return false;
        }
    }

    kparams.rows_per_buffer = L.rows_per_buffer;
    kparams.vtcm_size       = (uint32_t) L.total_bytes;

    prev.inputs.push_back(new_src);
    prev.outputs[0] = dst;
    prev.fused.push_back(cur.node);
    prev.set_kparams(kparams);
    return true;
}

// The sort kernel picks a different algorithm for is_top_k vs full sort unless ne0 is one of the
// dedicated bitonic sizes; only there are the two guaranteed to produce identical order (tie
// handling included). Keep the rewrite inside that set so the fused op is bit-exact.
static inline bool htp_sort_same_kernel(uint32_t ne0) {
    switch (ne0) {
        case 32: case 64: case 128: case 256: case 512: case 1024:
            return true;
        default:
            return false;
    }
}

// NOTE: an "ARGSORT followed by a CONT of its leading k columns -> single TOP_K" rule was
// implemented and measured here, and then rejected: the HTP TOP_K kernel is 2.4x-4.6x slower
// than a plain ARGSORT on the shapes where this pattern appears (measured on OnePlus 13 v79,
// 256-wide router logits, k=1..16: TOP_K 24-92 us vs ARGSORT 10-18 us). The production graph
// runs this pattern 4x per layer for the lookahead prefetch, so the rewrite would have cost
// milliseconds per step. Keeping the two ops (ARGSORT + an identity CONT) is cheaper.
// fuse_concat_copy below does the same "identity CONT" elimination for CONCAT, where the
// consumer really is free.

// CONCAT followed by a CONT/DUP of its own result: the concat destination is already contiguous,
// so the copy is an identity move. Retarget the concat to write the copy destination directly.
static bool fuse_concat_copy(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    GGML_UNUSED(sess);
    if (prev.opcode != HTP_OP_CONCAT) return false;
    if (prev.outputs.size() != 1) return false;
    if (cur.opcode != HTP_OP_CPY || !cur.node) return false;
    if (cur.node->op != GGML_OP_CONT && cur.node->op != GGML_OP_DUP) return false;

    const ggml_tensor * cat      = prev.dst();
    const ggml_tensor * copy_src = cur.src0();
    const ggml_tensor * copy_dst = cur.dst();
    if (!cat || !copy_src || !copy_dst) return false;
    if (copy_src != cat) return false;
    if (!ggml_hexagon_tensor_is_fuseable(cat)) return false;
    if (!ggml_are_same_layout(cat, copy_dst)) return false;
    if (!ggml_is_contiguous(cat) || !ggml_is_contiguous(copy_dst)) return false;
    // A plain elementwise op may alias an input with the same data pointer and stride (in-place),
    // but CONCAT cannot: writing the left input into the copy destination may overwrite the right
    // input before CONCAT has read it. A concat along the outer dimension can have the same stride
    // for both inputs and the destination even when the shapes differ, so check every input for
    // any overlap and allow no exception.
    for (const auto * in : prev.inputs) {
        if (htp_tensors_overlap(copy_dst, in)) return false;
    }

    prev.outputs[0] = copy_dst;
    prev.fused.push_back(cur.node);
    return true;
}

// Fused Lookahead TOP_K_MULTI_CONCAT followed by identity CONT/DUP: retarget dst directly.
static bool fuse_topk_multi_copy(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (!opt_fuse_router) return false;
    if (prev.opcode != HTP_OP_TOP_K || prev.params[15] != HTP_SORT_VARIANT_MULTI_CONCAT) return false;
    if (prev.outputs.size() != 1) return false;
    if (cur.opcode != HTP_OP_CPY || !cur.node) return false;
    if (cur.node->op != GGML_OP_CONT && cur.node->op != GGML_OP_DUP) return false;

    const ggml_tensor * cat      = prev.dst();
    const ggml_tensor * copy_src = cur.src0();
    const ggml_tensor * copy_dst = cur.dst();
    if (!cat || !copy_src || !copy_dst) return false;
    if (copy_src != cat) return false;
    if (!ggml_hexagon_tensor_is_fuseable(cat)) return false;
    if (!ggml_are_same_layout(cat, copy_dst)) return false;
    if (!ggml_is_contiguous(cat) || !ggml_is_contiguous(copy_dst)) return false;
    if (htp_session_tensor_is_extended(sess, copy_dst)) return false;
    for (const auto * in : prev.inputs) {
        if (htp_tensors_overlap(copy_dst, in)) return false;
    }

    prev.outputs[0] = copy_dst;
    prev.fused.push_back(cur.node);
    return true;
}

// Plain HTP_OP_TOP_K followed by identity CONT/DUP (e.g. Qwen4 QSA ggml_cont(ggml_top_k(...))):
// retarget dst directly when the intermediate TOP_K output is single-use non-output and contiguous.
static bool fuse_topk_copy(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (prev.opcode != HTP_OP_TOP_K || prev.params[15] != HTP_SORT_VARIANT_NONE) return false;
    if (prev.outputs.size() != 1) return false;
    if (cur.opcode != HTP_OP_CPY || !cur.node) return false;
    if (cur.node->op != GGML_OP_CONT && cur.node->op != GGML_OP_DUP) return false;

    const ggml_tensor * tk_dst   = prev.dst();
    const ggml_tensor * copy_src = cur.src0();
    const ggml_tensor * copy_dst = cur.dst();
    if (!tk_dst || !copy_src || !copy_dst) return false;
    if (copy_src != tk_dst) return false;
    if (!ggml_hexagon_tensor_is_fuseable(tk_dst)) return false;
    if (!ggml_are_same_layout(tk_dst, copy_dst)) return false;
    if (!ggml_is_contiguous(tk_dst) || !ggml_is_contiguous(copy_dst)) return false;
    if (htp_session_tensor_is_extended(sess, copy_dst)) return false;
    for (const auto * in : prev.inputs) {
        if (htp_tensors_overlap(copy_dst, in)) return false;
    }

    prev.outputs[0] = copy_dst;
    prev.fused.push_back(cur.node);
    return true;
}

// Stage 2 of QSA Lightning Indexer fusion: absorb trailing ADD(reshape_3d(sum_out), bias)
// into a unit-weight no-mask HTP_OP_LIGHTNING_INDEXER -> HTP_LID_FLAG_UNIT_WEIGHTS | HTP_LID_FLAG_MASK_F32.
static bool fuse_lightning_indexer_add(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (prev.opcode != HTP_OP_LIGHTNING_INDEXER) return false;
    if (prev.inputs.size() != 2 || prev.outputs.size() != 1 || !prev.node) return false;
    if (cur.opcode != HTP_OP_ADD || cur.params[15] != HTP_BINARY_VARIANT_NONE) return false;
    if (cur.inputs.size() != 2 || cur.outputs.size() != 1 || !cur.node) return false;

    const auto * prev_kp = prev.kparams<htp_lid_kernel_params>();
    if (prev_kp->flags != (uint8_t) (HTP_LID_FLAG_UNIT_WEIGHTS | HTP_LID_FLAG_NO_MASK)) {
        return false;
    }

    const ggml_tensor * sum_orig = prev.node; // original GGML_OP_SUM_ROWS tensor
    const ggml_tensor * prev_dst = prev.outputs[0]; // 4D view [n_kv, n_tps_eff, 1, n_stream_eff]
    const ggml_tensor * q_4d     = prev.inputs[0];
    const ggml_tensor * k_4d     = prev.inputs[1];
    if (!sum_orig || !prev_dst || !q_4d || !k_4d) return false;
    if (!ggml_hexagon_tensor_is_fuseable(sum_orig)) return false;

    const ggml_tensor * a0      = cur.node->src[0];
    const ggml_tensor * a1      = cur.node->src[1];
    const ggml_tensor * add_dst = cur.node;
    if (!a0 || !a1 || !add_dst) return false;

    auto matches_sum = [&](const ggml_tensor * t) -> bool {
        if (t == sum_orig) {
            return true;
        }
        return t->op == GGML_OP_RESHAPE && t->src[0] == sum_orig && t->view_src == sum_orig &&
               t->view_offs == 0 && ggml_hexagon_tensor_is_fuseable(t);
    };

    const ggml_tensor * bias = nullptr;
    if (matches_sum(a0)) {
        bias = a1;
    } else if (matches_sum(a1)) {
        bias = a0;
    } else {
        return false;
    }

    if (bias->type != GGML_TYPE_F32 || add_dst->type != GGML_TYPE_F32) return false;
    if (!ggml_is_contiguous(bias) || !ggml_is_contiguous(add_dst)) return false;
    if (!ggml_are_same_shape(bias, add_dst)) return false;

    const int64_t n_kv         = prev_dst->ne[0];
    const int64_t n_tps_eff    = prev_dst->ne[1];
    const int64_t n_stream_eff = prev_dst->ne[3];
    if (bias->ne[0] != n_kv || bias->ne[3] != 1 ||
        bias->ne[1] * bias->ne[2] != n_tps_eff * n_stream_eff) {
        return false;
    }

    // Re-view bias and add_dst as 4D [n_kv, n_tps_eff, 1, n_stream_eff] (both contiguous F32).
    ggml_tensor bias_4d = *bias;
    bias_4d.ne[0] = n_kv;
    bias_4d.ne[1] = n_tps_eff;
    bias_4d.ne[2] = 1;
    bias_4d.ne[3] = n_stream_eff;
    bias_4d.nb[0] = sizeof(float);
    bias_4d.nb[1] = (size_t) n_kv * sizeof(float);
    bias_4d.nb[2] = (size_t) n_kv * (size_t) n_tps_eff * sizeof(float);
    bias_4d.nb[3] = bias_4d.nb[2];
    bias_4d.extra = (void *) (uintptr_t) (ggml_hexagon_tensor_get_flags(bias) & ~HTP_TENSOR_FUSEABLE);

    ggml_tensor dst_4d = *add_dst;
    dst_4d.ne[0] = n_kv;
    dst_4d.ne[1] = n_tps_eff;
    dst_4d.ne[2] = 1;
    dst_4d.ne[3] = n_stream_eff;
    dst_4d.nb[0] = sizeof(float);
    dst_4d.nb[1] = (size_t) n_kv * sizeof(float);
    dst_4d.nb[2] = (size_t) n_kv * (size_t) n_tps_eff * sizeof(float);
    dst_4d.nb[3] = dst_4d.nb[2];
    dst_4d.extra = (void *) (uintptr_t) (ggml_hexagon_tensor_get_flags(add_dst) & ~HTP_TENSOR_FUSEABLE);

    if (htp_tensors_overlap(&dst_4d, q_4d) || htp_tensors_overlap(&dst_4d, k_4d) ||
        htp_tensors_overlap(&dst_4d, &bias_4d)) {
        return false;
    }

    const uint8_t new_flags = HTP_LID_FLAG_UNIT_WEIGHTS | HTP_LID_FLAG_MASK_F32;
    struct htp_lid_kernel_params new_kp;
    if (!htp_kparams_solve_lightning_indexer_ex(sess, q_4d, k_4d, nullptr, &bias_4d, &dst_4d, new_flags, &new_kp)) {
        return false;
    }

    const ggml_tensor * bias_ptr = prev.add_dummy(bias_4d);
    const ggml_tensor * dst_ptr  = prev.add_dummy(dst_4d);

    prev.inputs.push_back(bias_ptr);
    prev.outputs[0] = dst_ptr;
    prev.node       = cur.node;
    prev.set_kparams(new_kp);
    if (prev.fused.size() < HTP_OP_MAX_FUSED) {
        prev.fused.push_back(cur.node);
    }
    return true;
}

// Fused MoE Router followed by optional expert_weights_scale (SCALE with bias == 0).
static bool fuse_moe_router_scale(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (!opt_fuse_router) return false;
    if (prev.opcode != HTP_OP_TOP_K || prev.params[15] != HTP_SORT_VARIANT_MOE_ROUTER) return false;
    const bool has_bias = (prev.params[3] & (int32_t) HTP_ROUTER_FLAG_BIAS) != 0;
    if (prev.outputs.size() != 2 || prev.inputs.size() != (has_bias ? 2u : 1u)) return false;
    if ((prev.params[3] & (int32_t) HTP_ROUTER_FLAG_SCALE) != 0) return false;
    if (cur.opcode != HTP_OP_SCALE || !cur.node) return false;

    const ggml_tensor * prev_w    = prev.outputs[1];
    const ggml_tensor * scale_src = cur.node->src[0];
    const ggml_tensor * scale_dst = cur.node;
    if (!prev_w || !scale_src || !scale_dst) return false;
    if (!ggml_hexagon_tensor_is_fuseable(prev_w)) return false;
    if (scale_src != prev_w &&
        !(scale_src->view_src == prev_w && scale_src->view_offs == 0 &&
          ggml_hexagon_tensor_is_fuseable(scale_src))) {
        return false;
    }
    if (scale_src->type != GGML_TYPE_F32 || scale_dst->type != GGML_TYPE_F32) return false;
    if (!ggml_is_contiguous(scale_src) || !ggml_is_contiguous(scale_dst)) return false;
    if (scale_src->data != prev_w->data || scale_src->buffer != prev_w->buffer) return false;
    if (ggml_nelements(scale_src) != ggml_nelements(prev_w) ||
        ggml_nelements(scale_dst) != ggml_nelements(prev_w)) {
        return false;
    }
    if (htp_session_tensor_is_extended(sess, scale_dst)) return false;
    if (htp_tensors_overlap(scale_dst, prev.outputs[0])) {
        return false;
    }
    if (has_bias && htp_tensors_overlap(scale_dst, prev.inputs[1])) {
        return false;
    }
    const int64_t router_m = prev.inputs[0]->ne[1];
    if (router_m > (int64_t) HTP_ROUTER_CHUNK_MAX_ROWS &&
        htp_tensors_overlap(scale_dst, prev.inputs[0])) {
        return false;
    }

    float scale = 0.0f;
    float bias  = 0.0f;
    memcpy(&scale, (const float *) cur.params + 0, sizeof(float));
    memcpy(&bias,  (const float *) cur.params + 1, sizeof(float));
    if (bias != 0.0f || std::isnan(scale) || std::isinf(scale)) return false;

    memcpy(&prev.params[2], &scale, sizeof(float));
    prev.params[3] |= (int32_t) HTP_ROUTER_FLAG_SCALE;
    prev.outputs[1] = scale_dst;
    prev.fused.push_back(cur.node);
    return true;
}


// MoE weight normalisation, step 1: SUM_ROWS followed by CLAMP of that sum.
// ggml_clamp() returns a *view* of its input, so the two ops write the same memory: fusing them means
// letting SUM_ROWS write the clamped value directly. The clamp bounds come from the CLAMP node's own
// op_params (never hardcoded) and are carried to the device in this op's op_params[0]/[1].
static bool fuse_sum_rows_clamp(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (!htp_session_has_capability(sess, HTP_CAP_ROWNORM)) return false;
    if (prev.opcode != HTP_OP_SUM_ROWS || prev.outputs.size() != 1) return false;
    if (cur.opcode != HTP_OP_CLAMP) return false;
    // A second CLAMP would overwrite the first clamp's bounds in params[0]/[1].
    if (prev.params[15] & HTP_SUM_ROWS_FLAG_CLAMP) return false;

    const ggml_tensor * sums    = prev.dst();
    // NOTE: use the original graph tensor. htp_opnode_collapse() may have replaced the opnode's
    // output with a shape-collapsed dummy (e.g. (1,n) -> (n,1)) for elementwise unary ops, and the
    // fusion has to keep the graph-visible tensor, not that internal view.
    const ggml_tensor * clamped = cur.node;
    if (!sums || !clamped) return false;
    if (!ggml_hexagon_tensor_is_fuseable(sums) || !ggml_hexagon_tensor_is_fuseable(clamped)) return false;
    if (sums->type != GGML_TYPE_F32 || clamped->type != GGML_TYPE_F32) return false;
    if (!ggml_are_same_shape(sums, clamped)) return false;
    if (sums->ne[2] != 1 || sums->ne[3] != 1) return false;
    if (sums->nb[1] != clamped->nb[1] || sums->nb[2] != clamped->nb[2] || sums->nb[3] != clamped->nb[3]) return false;
    if (cur.node->src[0] != sums) return false;

    float cmin = 0.0f;
    float cmax = 0.0f;
    memcpy(&cmin, (const float *) cur.params + 0, sizeof(float));
    memcpy(&cmax, (const float *) cur.params + 1, sizeof(float));
    if (std::isnan(cmin) || std::isnan(cmax)) return false;

    memcpy(&prev.params[0], &cmin, sizeof(float));
    memcpy(&prev.params[1], &cmax, sizeof(float));
    prev.params[15] = HTP_SUM_ROWS_FLAG_CLAMP;

    prev.outputs[0] = clamped;
    prev.fused.push_back(cur.node);
    return true;
}

// MoE weight normalisation, step 2: (clamped) SUM_ROWS followed by DIV of the row values by that sum.
// Collapses SUM_ROWS+CLAMP+DIV into a single op that recomputes the column sum itself, so the
// intermediate (1, n_tokens) tensor disappears. Numerically identical: same reduce, same IEEE divide.
static bool fuse_rows_norm_div(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (!htp_session_has_capability(sess, HTP_CAP_ROWNORM)) return false;
    if (prev.opcode != HTP_OP_SUM_ROWS || prev.params[15] != HTP_SUM_ROWS_FLAG_CLAMP) return false;
    if (prev.outputs.size() != 1 || prev.inputs.empty()) return false;
    if (cur.opcode != HTP_OP_DIV || !cur.node) return false;

    const ggml_tensor * divisor = prev.dst();          // clamped (1, n_tokens) sum, original graph tensor
    const ggml_tensor * numer   = cur.node->src[0];    // (k, n_tokens) weights
    const ggml_tensor * dst     = cur.node;
    if (!divisor || !numer || !dst) return false;
    if (cur.node->src[1] != divisor) return false;
    if (!ggml_hexagon_tensor_is_fuseable(divisor)) return false;
    // SUM_ROWS must have summed exactly the tensor that DIV divides. Equal data pointers are not
    // enough: a shorter view at the same address would pass that check but denormalise a different
    // number of columns.
    if (!prev.node || prev.node->op != GGML_OP_SUM_ROWS || prev.node->src[0] != numer) return false;

    if (numer->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    if (numer->ne[2] != 1 || numer->ne[3] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1) return false;
    if (numer->ne[0] <= 0 || numer->ne[0] > 64 || numer->ne[0] != dst->ne[0]) return false;
    if (numer->ne[1] != dst->ne[1] || divisor->ne[0] != 1 || divisor->ne[1] != numer->ne[1]) return false;
    if (!ggml_is_contiguous(numer) || !ggml_is_contiguous(dst)) return false;
    if (htp_tensors_overlap(dst, numer) || htp_tensors_overlap(dst, divisor)) return false;
    // The fused kernel walks both tensors directly (no DMA staging) and rejects extended (DMA64)
    // buffers. If this op is the last one in the batch, the host only notices that at sync time as
    // a DSP error. Keep the ordinary DIV/SUM_ROWS chain instead; the chain's own kernels stage
    // extended buffers through DMA and are supported.
    if (htp_session_tensor_is_extended(sess, numer) || htp_session_tensor_is_extended(sess, dst)) return false;

    prev.opcode = HTP_OP_DIV;
    prev.inputs = { numer };
    prev.outputs[0] = dst;
    prev.params[15] = HTP_BINARY_VARIANT_ROWNORM;
    prev.fused.push_back(cur.node);
    return true;
}

bool htp_fusion_can_stack(const struct ggml_tensor * a) {
    if (a && strstr(a->name, "/q4_nf") != nullptr) return false;
    if (!a || !a->src[0] || !a->src[1]) return false;
    switch (a->op) {
        case GGML_OP_MUL_MAT:
            if (!htp_fusion_enabled(HTP_FUSE_MUL_MAT_NX)) return false;
            if (htp_is_hadamard(a)) return false;
            if (a->src[0]->ne[2] != 1 || a->src[0]->ne[3] != 1) return false;
            return ggml_is_quantized(a->src[0]->type);
        case GGML_OP_MUL_MAT_ID:
            if (!htp_fusion_enabled(HTP_FUSE_MUL_MAT_ID_NX)) return false;
            return a->src[2] != nullptr && ggml_is_quantized(a->src[0]->type);
        default:
            return false;
    }
}

bool htp_fusion_can_stack(const struct ggml_tensor * a, const struct ggml_tensor * b) {
    if (!htp_fusion_can_stack(b) || a->op != b->op || a->src[1] != b->src[1]) {
        return false;
    }
    if (a->op == GGML_OP_MUL_MAT_ID && a->src[2] != b->src[2]) {
        return false;
    }
    const ggml_tensor * w0 = a->src[0];
    const ggml_tensor * w1 = b->src[0];
    return w0->type == w1->type && w0->ne[0] == w1->ne[0] && w0->ne[2] == w1->ne[2];
}

int htp_fusion_max(const struct ggml_cgraph * graph, int idx) {
    if (strstr(graph->nodes[idx]->name, "/q4_nf") != nullptr) return 1;
    const int n = graph->n_nodes;
    const ggml_op op0 = graph->nodes[idx]->op;
    if (op0 != GGML_OP_ADD && op0 != GGML_OP_NORM && op0 != GGML_OP_RMS_NORM) {
        return 1;
    }

    enum ggml_op ops[HTP_OP_MAX_FUSED];
    ops[0] = op0;

    int f = idx + 1;
    while (f < n && f < idx + HTP_OP_MAX_FUSED) {
        const ggml_op op = graph->nodes[f]->op;
        if (op == GGML_OP_ROPE && op0 == GGML_OP_RMS_NORM && f == idx + 2 &&
            ops[1] == GGML_OP_MUL && htp_fuse_attn_rope_enabled()) {
            ops[f - idx] = op;
            f++;
            break;
        }
        if (op != GGML_OP_ADD && op != GGML_OP_MUL && op != GGML_OP_SCALE &&
            op != GGML_OP_NORM && op != GGML_OP_RMS_NORM) {
            break;
        }
        ops[f - idx] = op;
        f++;
    }

    f -= idx;
    for (; f > 1; f--) {
        if (ggml_can_fuse(graph, idx, ops, f)) {
            break;
        }
    }
    return f;
}

static void htp_fusion_elide_gdn_get_rows(struct ggml_cgraph * graph) {
    if (!opt_opfusion || !htp_fusion_enabled(HTP_FUSE_GDN_CPY)) {
        return;
    }
    if (!ggml_hexagon_cfg_resolve_q4_gdn_direct_slot()) {
        return;
    }

    for (int i_gdn = 0; i_gdn < graph->n_nodes; ++i_gdn) {
        ggml_tensor * gdn = graph->nodes[i_gdn];
        if (!gdn || gdn->op != GGML_OP_GATED_DELTA_NET ||
            (gdn->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            gdn->src[6] != nullptr ||
            strstr(gdn->name, "/q4_nf") != nullptr) {
            continue;
        }
        const ggml_tensor * v = gdn->src[2];
        if (!v || v->ne[3] != 1) {
            continue;
        }
        const int64_t S_v = v->ne[0];
        const int64_t H   = v->ne[1];
        if (S_v <= 0 || S_v > 128 || H <= 0) {
            continue;
        }
        const int64_t D = S_v * S_v * H;

        ggml_tensor * state_in = gdn->src[5];
        if (!state_in) {
            continue;
        }

        ggml_tensor * res_node = nullptr;
        ggml_tensor * gr       = nullptr;
        if (state_in->op == GGML_OP_GET_ROWS) {
            gr = state_in;
        } else if (state_in->op == GGML_OP_RESHAPE &&
                   state_in->view_src != nullptr &&
                   state_in->view_offs == 0 &&
                   state_in->view_src->op == GGML_OP_GET_ROWS) {
            res_node = state_in;
            gr       = state_in->view_src;
        } else {
            continue;
        }

        if (res_node != nullptr) {
            if ((res_node->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
                continue;
            }
            int i_res = -1;
            for (int j = i_gdn - 1; j >= 0; --j) {
                if (graph->nodes[j] == res_node) {
                    i_res = j;
                    break;
                }
            }
            if (i_res < 0 || ggml_node_get_use_count(graph, i_res) != 1) {
                continue;
            }
        }

        int i_gr = -1;
        for (int j = i_gdn - 1; j >= 0; --j) {
            if (graph->nodes[j] == gr) {
                i_gr = j;
                break;
            }
        }
        if (i_gr < 0 ||
            (gr->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            (gr->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            ggml_node_get_use_count(graph, i_gr) != 1) {
            continue;
        }
        if (gr->type != GGML_TYPE_F32 || gr->ne[0] != D ||
            gr->ne[1] != 1 || gr->ne[2] != 1 || gr->ne[3] != 1 ||
            !ggml_is_contiguous(gr)) {
            continue;
        }

        ggml_tensor * cache_table = gr->src[0];
        ggml_tensor * slot_idx    = gr->src[1];
        if (!cache_table || !slot_idx ||
            cache_table->type != GGML_TYPE_F32 || !ggml_is_contiguous(cache_table) ||
            cache_table->ne[0] != D || cache_table->ne[1] < 1 ||
            cache_table->ne[2] != 1 || cache_table->ne[3] != 1 ||
            cache_table->data == nullptr) {
            continue;
        }
        if (slot_idx->type != GGML_TYPE_I32 || !ggml_is_contiguous(slot_idx) ||
            ggml_nelements(slot_idx) != 1 || slot_idx->data == nullptr) {
            continue;
        }

        ggml_tensor * snap_in = gdn->src[7];
        if (snap_in != nullptr) {
            if (snap_in->type != GGML_TYPE_F16 || !ggml_is_contiguous(snap_in) ||
                snap_in->ne[0] != D || snap_in->ne[1] < 1 ||
                snap_in->ne[2] != 1 || snap_in->ne[3] != 1 ||
                snap_in->data == nullptr) {
                continue;
            }
        }

        bool hazard = false;
        for (int m = i_gr + 1; m < i_gdn; ++m) {
            const ggml_tensor * u = graph->nodes[m];
            if (!u || u == res_node) {
                continue;
            }
            if (ggml_op_is_empty(u->op) || ggml_is_empty(u) || (u->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                continue;
            }
            if (htp_tensors_overlap(u, cache_table) ||
                htp_tensors_overlap(u, slot_idx) ||
                (snap_in && htp_tensors_overlap(u, snap_in)) ||
                htp_tensors_overlap(u, gr)) {
                hazard = true;
                break;
            }
            if (u->op == GGML_OP_CPY && u->src[1] &&
                (htp_tensors_overlap(u->src[1], cache_table) ||
                 htp_tensors_overlap(u->src[1], slot_idx) ||
                 (snap_in && htp_tensors_overlap(u->src[1], snap_in)) ||
                 htp_tensors_overlap(u->src[1], gr))) {
                hazard = true;
                break;
            }
            for (int si = 0; si < GGML_MAX_SRC; ++si) {
                if (u->src[si] && htp_tensors_overlap(u->src[si], gr)) {
                    hazard = true;
                    break;
                }
            }
            if (hazard) {
                break;
            }
        }
        if (hazard) {
            continue;
        }

        for (int si = 0; si < 5; ++si) {
            const ggml_tensor * in = gdn->src[si];
            if (in && (htp_tensors_overlap(in, cache_table) ||
                       htp_tensors_overlap(in, slot_idx) ||
                       (snap_in && htp_tensors_overlap(in, snap_in)))) {
                hazard = true;
                break;
            }
        }
        if (hazard ||
            htp_tensors_overlap(gdn, cache_table) ||
            htp_tensors_overlap(gdn, slot_idx) ||
            (snap_in && htp_tensors_overlap(gdn, snap_in))) {
            continue;
        }

        gr->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
        gdn->src[5] = cache_table;
        gdn->src[6] = slot_idx;
    }
}

void htp_fusion_tag_graph(struct ggml_cgraph * graph) {
    // O(N) pre-scan: record any tensor referenced as a zero-copy view_src (walking nested
    // view chains to their base). A tensor consumed through a view (RESHAPE/VIEW/PERMUTE)
    // must never receive HTP_TENSOR_HOST_PINNABLE, because the view may have use_count >= 2,
    // GGML_TENSOR_FLAG_OUTPUT, or nested sub-views read across opbatch boundaries.
    std::unordered_set<const ggml_tensor *> has_view_consumer;
    has_view_consumer.reserve(256);
    auto mark_view_chain = [&](const ggml_tensor * u) {
        if (!u || u->view_src == nullptr) {
            return;
        }
        const ggml_tensor * base = u->view_src;
        for (int depth = 0; base != nullptr && depth < 16; ++depth) {
            has_view_consumer.insert(base);
            base = base->view_src;
        }
    };
    for (int i = 0; i < graph->n_nodes; ++i) {
        mark_view_chain(graph->nodes[i]);
    }
    for (int i = 0; i < graph->n_leafs; ++i) {
        mark_view_chain(graph->leafs[i]);
    }

    for (int i = 0; i < graph->n_nodes; i++) {
        ggml_hexagon_tensor_clear_flags(graph->nodes[i],
            HTP_TENSOR_FUSEABLE | HTP_TENSOR_HOST_PINNABLE | HTP_TENSOR_HOST_DUAL_FA_ONLY);
    }

    for (int i = 0; i < graph->n_nodes; i++) {
        ggml_tensor * node = graph->nodes[i];

        const ggml_op op = node->op;
        if ((op == GGML_OP_NORM     || op == GGML_OP_RMS_NORM || op == GGML_OP_SCALE || op == GGML_OP_REPEAT ||
             op == GGML_OP_UNARY    || op == GGML_OP_ADD   || op == GGML_OP_SUB    ||
             op == GGML_OP_MUL      || op == GGML_OP_DIV   || op == GGML_OP_MUL_MAT_ID ||
             op == GGML_OP_GLU      ||
             op == GGML_OP_SSM_CONV || op == GGML_OP_L2_NORM ||
             op == GGML_OP_ARGSORT                              ||
             op == GGML_OP_FILL                                 ||
             op == GGML_OP_SUM_ROWS                             ||
             (op == GGML_OP_MUL_MAT && !htp_is_hadamard(node))) &&
            ggml_node_has_n_uses(graph, i, 1)) {
            ggml_hexagon_tensor_set_flags(node, HTP_TENSOR_FUSEABLE);
            if ((node->flags & (GGML_TENSOR_FLAG_OUTPUT | GGML_TENSOR_FLAG_INPUT | GGML_TENSOR_FLAG_PARAM)) == 0 &&
                node->view_src == nullptr && ggml_is_contiguous(node) &&
                has_view_consumer.count(node) == 0) {
                ggml_hexagon_tensor_set_flags(node, HTP_TENSOR_HOST_PINNABLE);
            }
        } else if ((op == GGML_OP_GATED_DELTA_NET || op == GGML_OP_DSV4_HC_PRE || op == GGML_OP_DSV4_HC_POST) &&
                   ggml_node_has_n_uses(graph, i, 1) &&
                   (node->flags & (GGML_TENSOR_FLAG_OUTPUT | GGML_TENSOR_FLAG_INPUT | GGML_TENSOR_FLAG_PARAM)) == 0 &&
                   node->view_src == nullptr && ggml_is_contiguous(node) &&
                   has_view_consumer.count(node) == 0) {
            ggml_hexagon_tensor_set_flags(node, HTP_TENSOR_HOST_PINNABLE);
        }

        // Single-use non-output RESHAPE over a fuseable ADD (e.g. build_dflash2_conv() ->
        // ggml_reshape_2d -> residual ggml_add): tag the reshape fuseable so DFLASH2_CONV+ADD
        // can verify view safety. (ggml_node_has_n_uses rejects views by design, so check
        // OUTPUT flag and use_count directly.)
        if (op == GGML_OP_RESHAPE && node->view_src != nullptr && node->view_offs == 0 &&
            node->view_src->op == GGML_OP_ADD &&
            ggml_hexagon_tensor_is_fuseable(node->view_src) &&
            (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
            ggml_node_get_use_count(graph, i) == 1) {
            ggml_hexagon_tensor_set_flags(node, HTP_TENSOR_FUSEABLE);
        }

        // GGML_OP_CONCAT single-use tagging: if the sole consumer is a view/reshape,
        // inspect the view's own use count/consumers so multi-use or OUTPUT views
        // cannot leak an elided CONCAT buffer.
        if (op == GGML_OP_CONCAT && ggml_node_has_n_uses(graph, i, 1)) {
            bool is_view_consumer = false;
            bool view_fuseable    = false;
            for (int j = i + 1; j < graph->n_nodes; ++j) {
                const ggml_tensor * u = graph->nodes[j];
                if (u->view_src == node) {
                    is_view_consumer = true;
                    if ((u->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                        const int u_uses = ggml_node_get_use_count(graph, j);
                        if (u_uses == 1) {
                            view_fuseable = true;
                        } else if (u_uses == 2 && u->op == GGML_OP_RESHAPE &&
                                   ggml_get_op_params_i32(node, 0) == 1 &&
                                   node->type == GGML_TYPE_F32 && node->ne[3] == 1 && (node->ne[0] & 31) == 0) {
                            int mul_uses = 0;
                            const int mul_end = std::min(graph->n_nodes, j + 16);
                            for (int k = j + 1; k < mul_end && mul_uses < 2; ++k) {
                                const ggml_tensor * v = graph->nodes[k];
                                if (v->op == GGML_OP_MUL && (v->src[0] == u || v->src[1] == u)) {
                                    mul_uses++;
                                }
                            }
                            view_fuseable = (mul_uses == 2);
                        }
                    }
                    break;
                }
                if (u->src[0] == node || u->src[1] == node || u->src[2] == node) {
                    break;
                }
            }
            if (!is_view_consumer || view_fuseable) {
                ggml_hexagon_tensor_set_flags(node, HTP_TENSOR_FUSEABLE);
            }
        }

        // Dual-FA CLSM QSA stats chain: tag every intermediate in
        //   O_sk_fa -> SQR -> SUM_ROWS -> O_kv_fa -> SQR -> SUM_ROWS -> CLAMP -> DIV -> SQRT ->
        //   CLAMP -> RESHAPE(w_kv_t) -> SCALE(p_sink_t) -> LOG(w_kv_t) -> LOG(p_sink_t) -> SUB ->
        //   ADD(sinks) -> SCALE(0.1) -> TANH -> CONCAT(p_sink_t, tanh_lse_t, dim=0)
        // fuseable ONLY when every intermediate is non-output and has exact internal use_count.
        if (op == GGML_OP_CONCAT && ggml_get_op_params_i32(node, 0) == 0 &&
            node->type == GGML_TYPE_F32 && node->src[0] != nullptr && node->src[1] != nullptr) {
            auto node_uses_eq = [&](const ggml_tensor * t, int expected) -> bool {
                if (!t || (t->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) return false;
                const size_t h = ggml_hash_find(&graph->visited_hash_set, t);
                return ggml_bitset_get(graph->visited_hash_set.used, h) && graph->use_counts[h] == expected;
            };
            const ggml_tensor * p_sink_t = node->src[0];
            const ggml_tensor * tanh_t   = node->src[1];
            const ggml_tensor * sc01_t   = (tanh_t->op == GGML_OP_UNARY && ggml_get_unary_op(tanh_t) == GGML_UNARY_OP_TANH) ? tanh_t->src[0] : nullptr;
            const ggml_tensor * add_t    = (sc01_t && sc01_t->op == GGML_OP_SCALE) ? sc01_t->src[0] : nullptr;
            const ggml_tensor * sub_t    = (add_t && add_t->op == GGML_OP_ADD) ? add_t->src[0] : nullptr;
            const ggml_tensor * log_w_t  = (sub_t && sub_t->op == GGML_OP_SUB) ? sub_t->src[0] : nullptr;
            const ggml_tensor * log_p_t  = (sub_t && sub_t->op == GGML_OP_SUB) ? sub_t->src[1] : nullptr;
            const ggml_tensor * w_kv_t   = (p_sink_t->op == GGML_OP_SCALE) ? p_sink_t->src[0] : nullptr;
            if (p_sink_t && tanh_t && sc01_t && add_t && sub_t && log_w_t && log_p_t && w_kv_t &&
                log_w_t->op == GGML_OP_LOG && log_w_t->src[0] == w_kv_t &&
                log_p_t->op == GGML_OP_LOG && log_p_t->src[0] == p_sink_t &&
                w_kv_t->op == GGML_OP_RESHAPE && w_kv_t->src[0] != nullptr) {
                const ggml_tensor * cl_w_t   = w_kv_t->src[0];
                const ggml_tensor * sqrt_t   = (cl_w_t->op == GGML_OP_CLAMP) ? cl_w_t->src[0] : nullptr;
                const ggml_tensor * div_t    = (sqrt_t && sqrt_t->op == GGML_OP_SQRT) ? sqrt_t->src[0] : nullptr;
                const ggml_tensor * sum_sk_t = (div_t && div_t->op == GGML_OP_DIV) ? div_t->src[0] : nullptr;
                const ggml_tensor * cl_kv_t  = (div_t && div_t->op == GGML_OP_DIV) ? div_t->src[1] : nullptr;
                const ggml_tensor * sqr_sk_t = (sum_sk_t && sum_sk_t->op == GGML_OP_SUM_ROWS) ? sum_sk_t->src[0] : nullptr;
                const ggml_tensor * sum_kv_t = (cl_kv_t && cl_kv_t->op == GGML_OP_CLAMP) ? cl_kv_t->src[0] : nullptr;
                const ggml_tensor * sqr_kv_t = (sum_kv_t && sum_kv_t->op == GGML_OP_SUM_ROWS) ? sum_kv_t->src[0] : nullptr;
                const ggml_tensor * o_kv_fa  = (sqr_kv_t && sqr_kv_t->op == GGML_OP_SQR) ? sqr_kv_t->src[0] : nullptr;
                if (o_kv_fa && o_kv_fa->op == GGML_OP_FLASH_ATTN_EXT &&
                    sqr_sk_t && sqr_sk_t->op == GGML_OP_SQR &&
                    node_uses_eq(o_kv_fa,  1) && node_uses_eq(sqr_kv_t, 1) && node_uses_eq(sum_kv_t, 1) &&
                    node_uses_eq(cl_kv_t,  1) && node_uses_eq(sqr_sk_t, 1) && node_uses_eq(sum_sk_t, 1) &&
                    node_uses_eq(div_t,    1) && node_uses_eq(sqrt_t,   1) && node_uses_eq(cl_w_t,   1) &&
                    node_uses_eq(w_kv_t,   2) && node_uses_eq(p_sink_t, 2) && node_uses_eq(log_w_t,  1) &&
                    node_uses_eq(log_p_t,  1) && node_uses_eq(sub_t,    1) && node_uses_eq(add_t,    1) &&
                    node_uses_eq(sc01_t,   1) && node_uses_eq(tanh_t,   1)) {
                    ggml_hexagon_tensor_set_flags(const_cast<ggml_tensor *>(o_kv_fa),  HTP_TENSOR_FUSEABLE);
                    ggml_hexagon_tensor_set_flags(const_cast<ggml_tensor *>(sqr_kv_t), HTP_TENSOR_FUSEABLE);
                    ggml_hexagon_tensor_set_flags(const_cast<ggml_tensor *>(sum_kv_t), HTP_TENSOR_FUSEABLE);
                    ggml_hexagon_tensor_set_flags(const_cast<ggml_tensor *>(cl_kv_t),  HTP_TENSOR_FUSEABLE);
                    ggml_hexagon_tensor_set_flags(const_cast<ggml_tensor *>(sqr_sk_t), HTP_TENSOR_FUSEABLE);
                    ggml_hexagon_tensor_set_flags(const_cast<ggml_tensor *>(sum_sk_t), HTP_TENSOR_FUSEABLE);
                    ggml_hexagon_tensor_set_flags(const_cast<ggml_tensor *>(div_t),    HTP_TENSOR_FUSEABLE);
                    ggml_hexagon_tensor_set_flags(const_cast<ggml_tensor *>(sqrt_t),   HTP_TENSOR_FUSEABLE);
                    ggml_hexagon_tensor_set_flags(const_cast<ggml_tensor *>(cl_w_t),   HTP_TENSOR_FUSEABLE);
                    ggml_hexagon_tensor_set_flags(const_cast<ggml_tensor *>(w_kv_t),   HTP_TENSOR_FUSEABLE);
                    ggml_hexagon_tensor_set_flags(const_cast<ggml_tensor *>(p_sink_t), HTP_TENSOR_FUSEABLE);
                    ggml_hexagon_tensor_set_flags(const_cast<ggml_tensor *>(log_w_t),  HTP_TENSOR_FUSEABLE);
                    ggml_hexagon_tensor_set_flags(const_cast<ggml_tensor *>(log_p_t),  HTP_TENSOR_FUSEABLE);
                    ggml_hexagon_tensor_set_flags(const_cast<ggml_tensor *>(sub_t),    HTP_TENSOR_FUSEABLE);
                    ggml_hexagon_tensor_set_flags(const_cast<ggml_tensor *>(add_t),    HTP_TENSOR_FUSEABLE);
                    ggml_hexagon_tensor_set_flags(const_cast<ggml_tensor *>(sc01_t),   HTP_TENSOR_FUSEABLE);
                    ggml_hexagon_tensor_set_flags(const_cast<ggml_tensor *>(tanh_t),   HTP_TENSOR_FUSEABLE);

                    // Tag K/V head-split outputs consumed exclusively by this Dual-FA pair
                    // (o_sk_fa + o_kv_fa, use_count == 2) with a host-only marker so
                    // htp_fusion_try_fuse_fa_qsa_gather can fold them ONLY after FA_QSA_STATS succeeds.
                    const ggml_tensor * o_sk_fa = sqr_sk_t->src[0];
                    if (o_sk_fa && o_sk_fa->op == GGML_OP_FLASH_ATTN_EXT) {
                        const ggml_tensor * kv_k = o_kv_fa->src[1];
                        const ggml_tensor * kv_v = o_kv_fa->src[2];
                        auto tag_dual_fa_kv = [&](const ggml_tensor * kv, const ggml_tensor * sk_kv) {
                            if (!kv || kv != sk_kv || kv->view_src != nullptr ||
                                (kv->op != GGML_OP_CONCAT && kv->op != GGML_OP_CPY) ||
                                has_view_consumer.count(kv) != 0) {
                                return;
                            }
                            const int exp_uses = (kv->op == GGML_OP_CPY && kv->src[1] == kv) ? 3 : 2;
                            if (node_uses_eq(kv, exp_uses)) {
                                ggml_hexagon_tensor_set_flags(const_cast<ggml_tensor *>(kv), HTP_TENSOR_HOST_DUAL_FA_ONLY);
                            }
                        };
                        tag_dual_fa_kv(kv_k, o_sk_fa->src[1]);
                        tag_dual_fa_kv(kv_v, o_sk_fa->src[2]);
                    }
                }
            }
        }

        // CLSM dynamic gate 5-op chain:
        //   TANH(dyn_g) -> SCALE(0.5) -> ADD(base_scale) -> MUL(go) -> ADD(ao)
        // Tag all 4 intermediate tensors as HTP_TENSOR_FUSEABLE so htp_fusion_try_fuse_clsm_gate
        // collapses all 5 ops into a single HVX op (HTP_TANH_VARIANT_CLSM_GATE).
        if (op == GGML_OP_ADD && node->type == GGML_TYPE_F32 && i >= 4 &&
            node->src[0] && node->src[1]) {
            const ggml_tensor * mul_t = nullptr;
            if (node->src[0]->op == GGML_OP_MUL)      mul_t = node->src[0];
            else if (node->src[1]->op == GGML_OP_MUL) mul_t = node->src[1];
            if (mul_t && (mul_t->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                mul_t->src[0] && mul_t->src[1] &&
                ggml_node_get_use_count(graph, i - 1) == 1 && graph->nodes[i - 1] == mul_t) {
                const ggml_tensor * add1_t = nullptr;
                if (mul_t->src[0] == graph->nodes[i - 2])      add1_t = mul_t->src[0];
                else if (mul_t->src[1] == graph->nodes[i - 2]) add1_t = mul_t->src[1];
                const ggml_tensor * scale_t = graph->nodes[i - 3];
                const ggml_tensor * tanh_t  = graph->nodes[i - 4];
                if (add1_t && add1_t->op == GGML_OP_ADD && (add1_t->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                    ggml_node_get_use_count(graph, i - 2) == 1 &&
                    scale_t->op == GGML_OP_SCALE && (scale_t->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                    ggml_node_get_use_count(graph, i - 3) == 1 &&
                    (add1_t->src[0] == scale_t || add1_t->src[1] == scale_t) &&
                    tanh_t->op == GGML_OP_UNARY && ggml_get_unary_op(tanh_t) == GGML_UNARY_OP_TANH &&
                    (tanh_t->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                    ggml_node_get_use_count(graph, i - 4) == 1 &&
                    scale_t->src[0] == tanh_t) {
                    ggml_hexagon_tensor_set_flags(const_cast<ggml_tensor *>(tanh_t),  HTP_TENSOR_FUSEABLE);
                    ggml_hexagon_tensor_set_flags(const_cast<ggml_tensor *>(scale_t), HTP_TENSOR_FUSEABLE);
                    ggml_hexagon_tensor_set_flags(const_cast<ggml_tensor *>(add1_t),  HTP_TENSOR_FUSEABLE);
                    ggml_hexagon_tensor_set_flags(const_cast<ggml_tensor *>(mul_t),   HTP_TENSOR_FUSEABLE);
                }
            }
        }

        // Single-use non-output CONT(TRANSPOSE([C, 3+n_t])) consumed directly or via a single-use
        // non-output RESHAPE by SSM_CONV: tag CONT fuseable so fuse_cont_transpose_ssm_conv
        // eliminates the transpose copy cleanly.
        if (op == GGML_OP_CONT && (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
            node->src[0] != nullptr && node->src[0]->op == GGML_OP_TRANSPOSE &&
            ggml_node_get_use_count(graph, i) == 1) {
            const int scan_end = std::min(graph->n_nodes, i + 4);
            for (int j = i + 1; j < scan_end; ++j) {
                const ggml_tensor * u = graph->nodes[j];
                if (u->op == GGML_OP_SSM_CONV && u->src[0] == node) {
                    ggml_hexagon_tensor_set_flags(node, HTP_TENSOR_FUSEABLE);
                    break;
                }
                if (u->op == GGML_OP_RESHAPE && u->view_src == node && u->view_offs == 0 &&
                    (u->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                    ggml_node_get_use_count(graph, j) == 1) {
                    const int s2 = std::min(graph->n_nodes, j + 4);
                    for (int k = j + 1; k < s2; ++k) {
                        const ggml_tensor * v = graph->nodes[k];
                        if (v->op == GGML_OP_SSM_CONV && v->src[0] == u) {
                            ggml_hexagon_tensor_set_flags(node, HTP_TENSOR_FUSEABLE);
                            break;
                        }
                    }
                    break;
                }
            }
        }

        // ggml_clamp() returns a view of its input, so ggml_node_has_n_uses() rejects it by design
        // ("some other node might be using the intermediate result via the view source"). It is still
        // safe to fuse into its producer when it has exactly one consumer and is not a graph output.
        if (op == GGML_OP_CLAMP && ggml_node_get_use_count(graph, i) == 1 &&
            (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
            ggml_hexagon_tensor_set_flags(node, HTP_TENSOR_FUSEABLE);
        }

        // ggml_silu_inplace() sets view_src = conv_output_raw, so ggml_node_has_n_uses() rejects
        // conv_output_raw even when the immediately following SiLU is its sole consumer.
        if (op == GGML_OP_SSM_CONV && ggml_node_get_use_count(graph, i) == 1 &&
            (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && i + 1 < graph->n_nodes &&
            graph->nodes[i + 1]->op == GGML_OP_UNARY &&
            ggml_get_unary_op(graph->nodes[i + 1]) == GGML_UNARY_OP_SILU &&
            graph->nodes[i + 1]->src[0] == node) {
            ggml_hexagon_tensor_set_flags(node, HTP_TENSOR_FUSEABLE);
        }

        // MoE weighted sum pattern: scaled = MUL(experts[D,K,T], weights[1,K,T]), followed immediately
        // by K single-use views slicing dim 1 into the ADD_NX chain. Tag scaled as fuseable when all K
        // consumers are those exact views so fuse_mul_add_weighted_sum can elide the intermediate buffer.
        if (op == GGML_OP_MUL && (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
            node->type == GGML_TYPE_F32 && node->ne[3] == 1 &&
            node->ne[1] >= 2 && node->ne[1] <= 16 && (node->ne[0] & 31) == 0 &&
            node->src[0] && node->src[1]) {
            const int K = (int) node->ne[1];
            if (ggml_node_get_use_count(graph, i) == K && i + K < graph->n_nodes) {
                bool all_views_ok = true;
                for (int e = 0; e < K; ++e) {
                    const ggml_tensor * v = graph->nodes[i + 1 + e];
                    if (v->op != GGML_OP_VIEW || v->view_src != node ||
                        ggml_node_get_use_count(graph, i + 1 + e) != 1 ||
                        (v->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
                        all_views_ok = false;
                        break;
                    }
                }
                if (all_views_ok) {
                    ggml_hexagon_tensor_set_flags(node, HTP_TENSOR_FUSEABLE);
                }
            }
        }

        // GET_ROWS -> [optional single-use RESHAPE] -> single-use TRANSPOSE -> CONT pattern:
        // Tag gr (and intermediate views) as HTP_TENSOR_FUSEABLE so fuse_get_rows_transpose()
        // can elide the intermediate [D, N] F32 DDR buffer.
        if (op == GGML_OP_GET_ROWS && (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
            node->type == GGML_TYPE_F32 && (node->ne[0] & 31) == 0 &&
            ggml_node_get_use_count(graph, i) == 1) {
            const int scan_end = std::min(graph->n_nodes, i + 8);
            for (int j = i + 1; j < scan_end; ++j) {
                ggml_tensor * v1 = graph->nodes[j];
                if (v1->src[0] != node || v1->view_src != node) {
                    continue;
                }
                if ((v1->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || ggml_node_get_use_count(graph, j) != 1) {
                    break;
                }
                if (v1->op == GGML_OP_TRANSPOSE) {
                    for (int k = j + 1; k < scan_end; ++k) {
                        const ggml_tensor * c = graph->nodes[k];
                        if (c->op == GGML_OP_CONT && c->src[0] == v1 && c->type == GGML_TYPE_F32) {
                            ggml_hexagon_tensor_set_flags(node, HTP_TENSOR_FUSEABLE);
                            ggml_hexagon_tensor_set_flags(v1,   HTP_TENSOR_FUSEABLE);
                            break;
                        }
                    }
                } else if (v1->op == GGML_OP_RESHAPE) {
                    for (int k = j + 1; k < scan_end; ++k) {
                        ggml_tensor * v2 = graph->nodes[k];
                        if (v2->op == GGML_OP_TRANSPOSE && v2->src[0] == v1 && v2->view_src == node &&
                            (v2->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                            ggml_node_get_use_count(graph, k) == 1) {
                            for (int m = k + 1; m < scan_end; ++m) {
                                const ggml_tensor * c = graph->nodes[m];
                                if (c->op == GGML_OP_CONT && c->src[0] == v2 && c->type == GGML_TYPE_F32) {
                                    ggml_hexagon_tensor_set_flags(node, HTP_TENSOR_FUSEABLE);
                                    ggml_hexagon_tensor_set_flags(v1,   HTP_TENSOR_FUSEABLE);
                                    ggml_hexagon_tensor_set_flags(v2,   HTP_TENSOR_FUSEABLE);
                                    break;
                                }
                            }
                            break;
                        }
                    }
                }
                break;
            }
        }

        // GET_ROWS -> single-use RESHAPE([D, H, N]) -> single-use PERMUTE(0,2,1,3) -> CPY(F16) [-> CONCAT(dim=1)]:
        // Tag gr, intermediate views, and (when single-use cast into CONCAT(dim=1)) cpy as HTP_TENSOR_FUSEABLE
        // so fuse_get_rows_head_split_f16 / fuse_get_rows_head_split_concat can elide the F32 & pre-concat F16 buffers.
        if (op == GGML_OP_GET_ROWS && (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
            node->type == GGML_TYPE_F32 && node->ne[2] == 1 && node->ne[3] == 1 &&
            (node->ne[0] & 31) == 0 && ggml_node_get_use_count(graph, i) == 1) {
            const int scan_end = std::min(graph->n_nodes, i + 32);
            for (int j = i + 1; j < scan_end; ++j) {
                ggml_tensor * v1 = graph->nodes[j];
                if (v1->src[0] != node || v1->view_src != node) {
                    continue;
                }
                if (v1->op == GGML_OP_RESHAPE && v1->view_offs == 0 &&
                    (v1->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                    ggml_node_get_use_count(graph, j) == 1) {
                    for (int k = j + 1; k < scan_end; ++k) {
                        ggml_tensor * v2 = graph->nodes[k];
                        if (v2->op == GGML_OP_PERMUTE && v2->src[0] == v1 && v2->view_src == node &&
                            v2->view_offs == 0 && (v2->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                            ggml_node_get_use_count(graph, k) == 1) {
                            for (int m = k + 1; m < scan_end; ++m) {
                                ggml_tensor * c = graph->nodes[m];
                                const bool cpy_type_ok = (c->type == GGML_TYPE_F16) ||
                                    (c->type == GGML_TYPE_Q8_0 && node->src[0] && node->src[0]->type == GGML_TYPE_Q8_0);
                                if (c->op == GGML_OP_CPY && c->src[0] == v2 && cpy_type_ok) {
                                    ggml_hexagon_tensor_set_flags(node, HTP_TENSOR_FUSEABLE);
                                    ggml_hexagon_tensor_set_flags(v1,   HTP_TENSOR_FUSEABLE);
                                    ggml_hexagon_tensor_set_flags(v2,   HTP_TENSOR_FUSEABLE);
                                    const int c_exp_uses = (c->src[1] == c) ? 2 : 1;
                                    if (c->view_src == nullptr &&
                                        (c->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                                        ggml_node_get_use_count(graph, m) == c_exp_uses &&
                                        !has_view_consumer.count(c)) {
                                        const int cat_end = std::min(graph->n_nodes, m + 32);
                                        for (int p = m + 1; p < cat_end; ++p) {
                                            const ggml_tensor * cons = graph->nodes[p];
                                            if ((cons->op == GGML_OP_CONCAT && cons->src[0] == c &&
                                                 cons->type == c->type &&
                                                 ggml_get_op_params_i32(cons, 0) == 1) ||
                                                (cons->op == GGML_OP_FLASH_ATTN_EXT &&
                                                 (cons->src[1] == c || cons->src[2] == c))) {
                                                ggml_hexagon_tensor_set_flags(c, HTP_TENSOR_FUSEABLE);
                                                break;
                                            }
                                        }
                                    }
                                    break;
                                }
                            }
                            break;
                        }
                    }
                }
                break;
            }
        }

        // Decode SSM conv + rollback snapshots pattern:
        // CONCAT(state[3,C], transpose(x)[T,C]) -> conv_input[3+T,C] (2 <= T <= 15),
        // consumed by 1 SSM_CONV + T single-use VIEW -> single-use CONT -> CPY snapshot pairs.
        if (op == GGML_OP_CONCAT && (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
            node->type == GGML_TYPE_F32 && node->ne[2] == 1 && node->ne[3] == 1 &&
            node->ne[0] >= 5 && node->ne[0] <= 18 && (node->ne[1] & 31) == 0) {
            const int T = (int) (node->ne[0] - 3);
            if (ggml_node_get_use_count(graph, i) == 1 + T) {
                int ssm_uses = 0;
                int view_uses = 0;
                const int scan_end = std::min(graph->n_nodes, i + 8 + 6 * T);
                for (int j = i + 1; j < scan_end; ++j) {
                    const ggml_tensor * u = graph->nodes[j];
                    if (u->op == GGML_OP_SSM_CONV && u->src[0] == node) {
                        ssm_uses++;
                    } else if (u->op == GGML_OP_VIEW && u->view_src == node &&
                               (u->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                               ggml_node_get_use_count(graph, j) == 1 &&
                               j + 1 < graph->n_nodes &&
                               graph->nodes[j + 1]->op == GGML_OP_CONT &&
                               graph->nodes[j + 1]->src[0] == u &&
                               (graph->nodes[j + 1]->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                               ggml_node_has_n_uses(graph, j + 1, 1)) {
                        view_uses++;
                    }
                }
                if (ssm_uses == 1 && view_uses == T) {
                    ggml_hexagon_tensor_set_flags(node, HTP_TENSOR_FUSEABLE);
                }
            }
        }

        // Tree-verify SSM conv + rollback snapshots pattern:
        // CONCAT(state[3,C], transpose(x)[T,C]) -> conv_input[3+T,C] (2 <= T <= 8),
        // consumed by 1 tree SSM_CONV (op_params[0] == T) + 1 single-use TRANSPOSE -> CONT (tokens_all),
        // where tokens_all is consumed by T GET_ROWS -> TRANSPOSE -> CONT -> RESHAPE -> CPY snapshot chains.
        if (op == GGML_OP_CONCAT && (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
            node->type == GGML_TYPE_F32 && node->ne[2] == 1 && node->ne[3] == 1 &&
            node->ne[0] >= 5 && node->ne[0] <= 11 && (node->ne[1] & 31) == 0 &&
            ggml_node_get_use_count(graph, i) == 2) {
            const int T = (int) (node->ne[0] - 3);
            int ssm_uses = 0;
            int tokens_all_idx = -1;
            const int scan_end = std::min(graph->n_nodes, i + 16);
            for (int j = i + 1; j < scan_end; ++j) {
                const ggml_tensor * u = graph->nodes[j];
                if (u->op == GGML_OP_SSM_CONV && u->src[0] == node && ggml_get_op_params_i32(u, 0) == T) {
                    ssm_uses++;
                } else if (u->op == GGML_OP_TRANSPOSE && u->view_src == node &&
                           (u->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                           ggml_node_get_use_count(graph, j) == 1 &&
                           j + 1 < graph->n_nodes &&
                           graph->nodes[j + 1]->op == GGML_OP_CONT &&
                           graph->nodes[j + 1]->src[0] == u &&
                           (graph->nodes[j + 1]->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                           ggml_node_get_use_count(graph, j + 1) == T) {
                    tokens_all_idx = j + 1;
                }
            }
            if (ssm_uses == 1 && tokens_all_idx > i) {
                ggml_tensor * tokens_all = graph->nodes[tokens_all_idx];
                int snap_chains = 0;
                ggml_tensor * snap_rows_nodes[8] = {};
                ggml_tensor * snap_t_nodes[8]    = {};
                const int gr_end = std::min(graph->n_nodes, tokens_all_idx + 12 + 8 * T);
                for (int j = tokens_all_idx + 1; j < gr_end; ++j) {
                    ggml_tensor * gr = graph->nodes[j];
                    if (gr->op == GGML_OP_GET_ROWS && gr->src[0] == tokens_all &&
                        (gr->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                        ggml_node_get_use_count(graph, j) == 1 &&
                        j + 3 < graph->n_nodes) {
                        const ggml_tensor * tr = graph->nodes[j + 1];
                        ggml_tensor * ct       = graph->nodes[j + 2];
                        const ggml_tensor * rs = graph->nodes[j + 3];
                        if (tr->op == GGML_OP_TRANSPOSE && tr->view_src == gr &&
                            (tr->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                            ggml_node_get_use_count(graph, j + 1) == 1 &&
                            ct->op == GGML_OP_CONT && ct->src[0] == tr &&
                            (ct->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                            ggml_node_get_use_count(graph, j + 2) == 1 &&
                            rs->op == GGML_OP_RESHAPE && rs->view_src == ct &&
                            (rs->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                            ggml_node_get_use_count(graph, j + 3) == 1) {
                            if (snap_chains < 8) {
                                snap_rows_nodes[snap_chains] = gr;
                                snap_t_nodes[snap_chains]    = ct;
                            }
                            snap_chains++;
                        }
                    }
                }
                if (snap_chains == T) {
                    ggml_hexagon_tensor_set_flags(node, HTP_TENSOR_FUSEABLE);
                    ggml_hexagon_tensor_set_flags(tokens_all, HTP_TENSOR_FUSEABLE);
                    for (int s = 0; s < T; ++s) {
                        ggml_hexagon_tensor_set_flags(snap_rows_nodes[s], HTP_TENSOR_FUSEABLE);
                        ggml_hexagon_tensor_set_flags(snap_t_nodes[s], HTP_TENSOR_FUSEABLE);
                    }
                }
            }
        }

        // Prefill SSM conv + tail-state CPY pattern (Qwen3.5 / Sage-A1.5):
        // CONCAT(state[3,C], transpose(x)[T,C]) -> conv_input[3+T,C] (T >= 16),
        // consumed by exactly 1 single-use non-output VIEW[3,C] -> CPY strictly BEFORE 1 SSM_CONV
        // (cpy_idx < ssm_idx guarantees CONCAT and SSM_CONV are non-adjacent, so only the
        // 3-op htp_fusion_try_fuse_concat_cpy_ssm_conv rule can elide CONCAT together with CPY).
        if (op == GGML_OP_CONCAT && (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
            node->type == GGML_TYPE_F32 && node->ne[2] == 1 && node->ne[3] == 1 &&
            node->ne[0] >= 19 && (node->ne[1] & 31) == 0 &&
            ggml_node_get_use_count(graph, i) == 2) {
            int ssm_uses = 0;
            int cpy_view_uses = 0;
            int ssm_idx = -1;
            int cpy_idx = -1;
            const int scan_end = std::min(graph->n_nodes, i + 24);
            for (int j = i + 1; j < scan_end; ++j) {
                const ggml_tensor * u = graph->nodes[j];
                if (u->op == GGML_OP_SSM_CONV && u->src[0] == node) {
                    ssm_uses++;
                    ssm_idx = j;
                } else if (u->op == GGML_OP_VIEW && u->view_src == node &&
                           (u->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                           u->ne[0] == 3 && u->ne[1] == node->ne[1] &&
                           ggml_node_get_use_count(graph, j) == 1) {
                    const int cpy_end = std::min(graph->n_nodes, j + 8);
                    for (int k = j + 1; k < cpy_end; ++k) {
                        const ggml_tensor * v = graph->nodes[k];
                        if (v->op == GGML_OP_CPY && v->src[0] == u) {
                            cpy_view_uses++;
                            cpy_idx = k;
                            break;
                        }
                    }
                }
            }
            if (ssm_uses == 1 && cpy_view_uses == 1 && cpy_idx > i && ssm_idx > cpy_idx) {
                ggml_hexagon_tensor_set_flags(node, HTP_TENSOR_FUSEABLE);
            }
        }

        // DFlash2 dynamic-conv intermediate CONT:
        //   CONT(view_2d(coeffs)) -> single-use non-output RESHAPE -> MUL (coeff_tap)
        if (op == GGML_OP_CONT && (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
            node->type == GGML_TYPE_F32 && node->ne[2] == 1 && node->ne[3] == 1 &&
            ggml_node_get_use_count(graph, i) == 1) {
            const int scan_end = std::min(graph->n_nodes, i + 4);
            for (int j = i + 1; j < scan_end; ++j) {
                const ggml_tensor * u = graph->nodes[j];
                if (u->op == GGML_OP_RESHAPE && u->view_src == node &&
                    (u->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                    ggml_node_get_use_count(graph, j) == 1) {
                    const int mul_end = std::min(graph->n_nodes, j + 8);
                    for (int k = j + 1; k < mul_end; ++k) {
                        const ggml_tensor * v = graph->nodes[k];
                        if (v->op == GGML_OP_MUL && (v->src[0] == u || v->src[1] == u)) {
                            ggml_hexagon_tensor_set_flags(node, HTP_TENSOR_FUSEABLE);
                            break;
                        }
                    }
                    break;
                }
            }
        }

        // Single-use non-output TOP_K (e.g. MoE lookahead prefetch preds[i] -> CONCAT):
        // tag HTP_TENSOR_FUSEABLE (not HOST_PINNABLE) so htp_fusion_try_fuse_topk_concat can elide it.
        if (op == GGML_OP_TOP_K && ggml_node_has_n_uses(graph, i, 1)) {
            ggml_hexagon_tensor_set_flags(node, HTP_TENSOR_FUSEABLE);
        }
        // Single-use non-output I32 CONT over CONCAT (e.g. horizon >= 3 lookahead chain):
        // tag HTP_TENSOR_FUSEABLE so inductive MULTI_CONCAT can elide the intermediate concat+cont.
        if (op == GGML_OP_CONT && node->type == GGML_TYPE_I32 &&
            node->src[0] && node->src[0]->op == GGML_OP_CONCAT &&
            ggml_node_has_n_uses(graph, i, 1)) {
            ggml_hexagon_tensor_set_flags(node, HTP_TENSOR_FUSEABLE);
        }

        // MoE Router SOFT_MAX or SIGMOID intermediate probs [E, M]:
        // consumed by exactly 2 nodes:
        //   (1) TOP_K(probs, k) or ARGSORT(probs)->single VIEW(k, M)
        //       [or for SIGMOID: single-use non-output ADD(probs, bias) -> TOP_K / ARGSORT->VIEW]
        //   (2) single-use non-output RESHAPE(probs) -> GET_ROWS(view, idx)
        const bool is_router_softmax = (op == GGML_OP_SOFT_MAX && node->src[1] == nullptr && node->src[2] == nullptr);
        const bool is_router_sigmoid = (op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID);
        if ((is_router_softmax || is_router_sigmoid) &&
            (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
            node->view_src == nullptr &&
            node->type == GGML_TYPE_F32 && node->ne[2] == 1 && node->ne[3] == 1 &&
            node->ne[0] > 0 && node->ne[0] <= HTP_ROUTER_MAX_E &&
            ggml_node_get_use_count(graph, i) == 2) {
            const ggml_tensor * idx_node  = nullptr;
            const ggml_tensor * view_node = nullptr;
            int sel_cnt  = 0;
            int view_cnt = 0;
            const int scan_end = std::min(graph->n_nodes, i + 16);
            auto resolve_argsort_view = [&](int as_idx, const ggml_tensor * as_t) -> const ggml_tensor * {
                if (!ggml_node_has_n_uses(graph, as_idx, 1) || !ggml_is_contiguous(as_t)) {
                    return nullptr;
                }
                for (int k = as_idx + 1; k < scan_end; ++k) {
                    const ggml_tensor * w = graph->nodes[k];
                    if (w->op == GGML_OP_VIEW && w->view_src == as_t && w->view_offs == 0 &&
                        w->type == GGML_TYPE_I32 && w->nb[0] == sizeof(int32_t) &&
                        w->ne[0] > 0 && w->ne[0] <= HTP_ROUTER_MAX_K &&
                        w->ne[1] == as_t->ne[1] && w->ne[2] == 1 && w->ne[3] == 1 &&
                        (as_t->ne[1] == 1 || w->nb[1] == as_t->nb[1])) {
                        return w;
                    }
                }
                return nullptr;
            };
            for (int j = i + 1; j < scan_end; ++j) {
                const ggml_tensor * u = graph->nodes[j];
                if (u->op == GGML_OP_TOP_K && u->src[0] == node) {
                    idx_node = u;
                    sel_cnt++;
                } else if (u->op == GGML_OP_ARGSORT && u->src[0] == node) {
                    idx_node = resolve_argsort_view(j, u);
                    if (idx_node) {
                        sel_cnt++;
                    }
                } else if (is_router_sigmoid && u->op == GGML_OP_ADD &&
                           (u->src[0] == node || u->src[1] == node) &&
                           (u->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                           ggml_node_get_use_count(graph, j) == 1) {
                    for (int k = j + 1; k < scan_end; ++k) {
                        const ggml_tensor * v = graph->nodes[k];
                        if (v->op == GGML_OP_TOP_K && v->src[0] == u) {
                            idx_node = v;
                            sel_cnt++;
                            break;
                        }
                        if (v->op == GGML_OP_ARGSORT && v->src[0] == u) {
                            idx_node = resolve_argsort_view(k, v);
                            if (idx_node) {
                                sel_cnt++;
                            }
                            break;
                        }
                    }
                } else if (u->op == GGML_OP_RESHAPE && u->view_src == node && u->view_offs == 0 &&
                           (u->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                           ggml_node_get_use_count(graph, j) == 1) {
                    view_node = u;
                    view_cnt++;
                }
            }
            if (sel_cnt == 1 && view_cnt == 1 && idx_node && view_node) {
                for (int k = i + 1; k < scan_end; ++k) {
                    const ggml_tensor * v = graph->nodes[k];
                    if (v->op == GGML_OP_GET_ROWS && v->src[0] == view_node && v->src[1] == idx_node) {
                        ggml_hexagon_tensor_set_flags(node, HTP_TENSOR_FUSEABLE);
                        break;
                    }
                }
            }
        }

        // MoE Router GET_ROWS intermediate weights_raw [1, k, M]:
        // sole consumer is non-output RESHAPE [k, M] whose 2 consumers are SUM_ROWS and DIV.
        if (op == GGML_OP_GET_ROWS && (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
            node->type == GGML_TYPE_F32 && node->ne[0] == 1 &&
            node->ne[1] > 0 && node->ne[1] <= HTP_ROUTER_MAX_K && node->ne[3] == 1 &&
            ggml_node_get_use_count(graph, i) == 1) {
            const int scan_end = std::min(graph->n_nodes, i + 16);
            for (int j = i + 1; j < scan_end; ++j) {
                const ggml_tensor * u = graph->nodes[j];
                if (u->op == GGML_OP_RESHAPE && u->view_src == node && u->view_offs == 0 &&
                    (u->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                    ggml_node_get_use_count(graph, j) == 2) {
                    int sum_cnt = 0;
                    int div_cnt = 0;
                    for (int k = j + 1; k < scan_end; ++k) {
                        const ggml_tensor * v = graph->nodes[k];
                        if (v->op == GGML_OP_SUM_ROWS && v->src[0] == u) {
                            sum_cnt++;
                        } else if (v->op == GGML_OP_DIV && v->src[0] == u) {
                            div_cnt++;
                        }
                    }
                    if (sum_cnt == 1 && div_cnt == 1) {
                        ggml_hexagon_tensor_set_flags(node, HTP_TENSOR_FUSEABLE);
                    }
                    break;
                }
            }
        }

        // Full-attention output gate CONT:
        //   CONT(strided gate_view) -> single-use non-output -> SIGMOID -> MUL
        // Tag CONT fuseable (never HOST_PINNABLE) so htp_fusion_try_fuse_cont_glu_sigmoid
        // can elide the DDR materialization copy safely.
        if (op == GGML_OP_CONT && (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
            node->type == GGML_TYPE_F32 && node->view_src == nullptr &&
            ggml_node_has_n_uses(graph, i, 1)) {
            for (int j = i + 1; j < graph->n_nodes; ++j) {
                const ggml_tensor * u = graph->nodes[j];
                if (u->src[0] == node || u->src[1] == node || u->src[2] == node || u->view_src == node) {
                    if (u->op == GGML_OP_UNARY && ggml_get_unary_op(u) == GGML_UNARY_OP_SIGMOID &&
                        u->src[0] == node && (u->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                        ggml_hexagon_tensor_set_flags(node, HTP_TENSOR_FUSEABLE);
                    }
                    break;
                }
            }
        }

        // Single-use non-output RESHAPE over a fuseable DIV (e.g. MoE Router weights_norm
        // -> ggml_reshape_3d -> SCALE): tag the reshape itself fuseable so fuse_moe_router_scale
        // verifies view safety and rejects multi-use or OUTPUT reshapes.
        if (op == GGML_OP_RESHAPE && node->view_src != nullptr && node->view_offs == 0 &&
            node->view_src->op == GGML_OP_DIV &&
            ggml_hexagon_tensor_is_fuseable(node->view_src) &&
            (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
            ggml_node_get_use_count(graph, i) == 1) {
            ggml_hexagon_tensor_set_flags(node, HTP_TENSOR_FUSEABLE);
        }

        // ROPE(K/Q) -> [single-use VIEW/RESHAPE/PERMUTE(offs=0)] -> SET_ROWS / CPY(F16) / MUL(post_scale) / HADAMARD:
        // Tag ROPE output fuseable (never HOST_PINNABLE) only when its sole consumer
        // is a supported epilogue chain.
        if (op == GGML_OP_ROPE && (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
            node->type == GGML_TYPE_F32 && node->view_src == nullptr &&
            ggml_node_get_use_count(graph, i) == 1) {
            for (int j = i + 1; j < graph->n_nodes; ++j) {
                const ggml_tensor * u = graph->nodes[j];
                if (u->view_src == node) {
                    if ((u->op == GGML_OP_VIEW || u->op == GGML_OP_RESHAPE || u->op == GGML_OP_PERMUTE) &&
                        u->view_offs == 0 && (u->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                        ggml_node_get_use_count(graph, j) == 1) {
                        for (int k = j + 1; k < graph->n_nodes; ++k) {
                            const ggml_tensor * v = graph->nodes[k];
                            if (v->src[0] == u || v->src[1] == u || v->src[2] == u || v->view_src == u) {
                                if ((u->op != GGML_OP_PERMUTE && v->op == GGML_OP_SET_ROWS && v->src[0] == u) ||
                                    (u->op == GGML_OP_PERMUTE && v->op == GGML_OP_CPY && v->src[0] == u &&
                                     v->type == GGML_TYPE_F16) ||
                                    (u->op == GGML_OP_RESHAPE && htp_is_hadamard(v) && v->src[1] == u)) {
                                    ggml_hexagon_tensor_set_flags(node, HTP_TENSOR_FUSEABLE);
                                    if (u->op == GGML_OP_RESHAPE && htp_is_hadamard(v)) {
                                        ggml_hexagon_tensor_set_flags(graph->nodes[j], HTP_TENSOR_FUSEABLE);
                                    }
                                }
                                break;
                            }
                        }
                    }
                    break;
                }
                if (u->src[0] == node || u->src[1] == node || u->src[2] == node) {
                    if ((u->op == GGML_OP_SET_ROWS && u->src[0] == node) ||
                        (u->op == GGML_OP_MUL && (u->src[0] == node || u->src[1] == node)) ||
                        (htp_is_hadamard(u) && u->src[1] == node)) {
                        ggml_hexagon_tensor_set_flags(node, HTP_TENSOR_FUSEABLE);
                    }
                    break;
                }
            }
        }

        // Single-use non-output RESHAPE over a fuseable MUL feeding HADAMARD
        // (e.g. ROPE -> MUL(qsa_q_scale) -> RESHAPE -> HADAMARD).
        if (op == GGML_OP_RESHAPE && node->view_src != nullptr && node->view_offs == 0 &&
            node->view_src->op == GGML_OP_MUL &&
            ggml_hexagon_tensor_is_fuseable(node->view_src) &&
            (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
            ggml_node_get_use_count(graph, i) == 1) {
            for (int j = i + 1; j < graph->n_nodes; ++j) {
                const ggml_tensor * u = graph->nodes[j];
                if (u->src[0] == node || u->src[1] == node || u->src[2] == node || u->view_src == node) {
                    if (htp_is_hadamard(u) && u->src[1] == node) {
                        ggml_hexagon_tensor_set_flags(node, HTP_TENSOR_FUSEABLE);
                    }
                    break;
                }
            }
        }

        // Single-use non-output HADAMARD feeding SET_ROWS / CPY(F16) / MUL(GLU_SIGMOID)
        // through up to 3 single-use non-output zero-offset view hops (never HOST_PINNABLE).
        if (htp_is_hadamard(node) && (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
            node->type == GGML_TYPE_F32 && node->view_src == nullptr &&
            ggml_node_get_use_count(graph, i) == 1) {
            const ggml_tensor * cur_t = node;
            int cur_idx = i;
            for (int hop = 0; hop < 4; ++hop) {
                const ggml_tensor * next_t = nullptr;
                int next_idx = -1;
                for (int j = cur_idx + 1; j < graph->n_nodes; ++j) {
                    const ggml_tensor * u = graph->nodes[j];
                    if (u->src[0] == cur_t || u->src[1] == cur_t || u->src[2] == cur_t || u->view_src == cur_t) {
                        next_t   = u;
                        next_idx = j;
                        break;
                    }
                }
                if (!next_t) break;
                if ((next_t->op == GGML_OP_VIEW || next_t->op == GGML_OP_RESHAPE || next_t->op == GGML_OP_PERMUTE) &&
                    next_t->src[0] == cur_t && next_t->view_offs == 0 &&
                    (next_t->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                    ggml_node_get_use_count(graph, next_idx) == 1) {
                    cur_t   = next_t;
                    cur_idx = next_idx;
                    continue;
                }
                if ((next_t->op == GGML_OP_SET_ROWS && next_t->src[0] == cur_t) ||
                    (next_t->op == GGML_OP_CPY && next_t->src[0] == cur_t &&
                     (next_t->type == GGML_TYPE_F16 || (next_t->type == GGML_TYPE_Q8_0 && (next_t->ne[0] & 31) == 0))) ||
                    (next_t->op == GGML_OP_MUL && (next_t->src[0] == cur_t || next_t->src[1] == cur_t))) {
                    ggml_hexagon_tensor_set_flags(node, HTP_TENSOR_FUSEABLE);
                }
                break;
            }
        }

        // Single-use non-output RESHAPE over a fuseable MUL_MAT (e.g. hc_up MUL_MAT
        // -> ggml_reshape_3d -> DSV4_HC_PRE): tag the reshape itself fuseable so
        // fuse_mul_mat_dsv4_hc_pre verifies view safety and rejects multi-use or OUTPUT views.
        if (op == GGML_OP_RESHAPE && node->view_src != nullptr && node->view_offs == 0 &&
            node->view_src->op == GGML_OP_MUL_MAT &&
            ggml_hexagon_tensor_is_fuseable(node->view_src) &&
            (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
            ggml_node_get_use_count(graph, i) == 1) {
            ggml_hexagon_tensor_set_flags(node, HTP_TENSOR_FUSEABLE);
        }

        // QSA / MLA sparse attention top-k mask pattern:
        //   FILL(-inf) -> single-use VIEW([1, n_kv, n_batch, n_stream]) ->
        //   SET_ROWS(zeros, top_k_3d, view1) -> single-use VIEW([n_kv, n_batch, 1, n_stream]) -> ADD(..., kq_mask)
        // SET_ROWS returns a view of view1, so ggml_node_has_n_uses() rejects it.
        // Tag SET_ROWS fuseable only when view1, FILL(-inf), SET_ROWS, and view3 are all
        // single-use non-output nodes in this chain so HTP_OP_TOP_K_MASK elision is airtight.
        if (op == GGML_OP_SET_ROWS && (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
            ggml_node_get_use_count(graph, i) == 1 &&
            node->src[2] != nullptr && node->view_src != nullptr) {
            const ggml_tensor * view1 = node->src[2];
            const ggml_tensor * ninf  = node->view_src;
            if (view1->op == GGML_OP_VIEW && (view1->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                view1->src[0] == ninf && view1->view_src == ninf &&
                ninf->op == GGML_OP_FILL && (ninf->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                const size_t h_v1 = ggml_hash_find(&graph->visited_hash_set, view1);
                const size_t h_fn = ggml_hash_find(&graph->visited_hash_set, ninf);
                const bool v1_ok = ggml_bitset_get(graph->visited_hash_set.used, h_v1) && graph->use_counts[h_v1] == 1;
                const bool fn_ok = ggml_bitset_get(graph->visited_hash_set.used, h_fn) && graph->use_counts[h_fn] == 1;
                if (v1_ok && fn_ok) {
                    const int scan_end = std::min(graph->n_nodes, i + 4);
                    for (int j = i + 1; j < scan_end; ++j) {
                        const ggml_tensor * v3 = graph->nodes[j];
                        if (v3->op == GGML_OP_VIEW && v3->src[0] == node && v3->view_src == ninf &&
                            (v3->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                            ggml_node_get_use_count(graph, j) == 1) {
                            const int add_end = std::min(graph->n_nodes, j + 4);
                            for (int k = j + 1; k < add_end; ++k) {
                                const ggml_tensor * u = graph->nodes[k];
                                if (u->op == GGML_OP_ADD && (u->src[0] == v3 || u->src[1] == v3)) {
                                    ggml_hexagon_tensor_set_flags(node, HTP_TENSOR_FUSEABLE);

                                    // Qwen4 QSA block_topk 5-op chain feeding SET_ROWS(top_k_3d):
                                    //   GET_ROWS(sc_3d, top_blk_2d) -> ARGSORT(DESC) -> GET_ROWS(top_blk_3d, order)
                                    //   -> GET_ROWS(blk_cells_2d, top_blk_sorted) -> GET_ROWS(cand_cells, pick_s)
                                    // Tag all 5 compute ops and top_k_3d fuseable ONLY when every compute op and
                                    // every intermediate zero-offset RESHAPE/VIEW is single-use and non-OUTPUT.
                                    auto node_uses_local = [&](const ggml_tensor * t) -> int {
                                        if (!t) return -1;
                                        const size_t h = ggml_hash_find(&graph->visited_hash_set, t);
                                        if (!ggml_bitset_get(graph->visited_hash_set.used, h)) return -1;
                                        return graph->use_counts[h];
                                    };
                                    auto unwrap_single_use_views = [&](const ggml_tensor * t, bool allow_output) -> ggml_tensor * {
                                        for (int hop = 0; hop < 4 && t != nullptr; ++hop) {
                                            if (t->op != GGML_OP_RESHAPE && t->op != GGML_OP_VIEW) {
                                                break;
                                            }
                                            if ((!allow_output && (t->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) ||
                                                t->view_offs != 0 || !ggml_is_contiguous(t) || node_uses_local(t) != 1) {
                                                return nullptr;
                                            }
                                            t = t->src[0];
                                        }
                                        if (!t || t->view_src != nullptr ||
                                            (!allow_output && (t->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) ||
                                            node_uses_local(t) != 1) {
                                            return nullptr;
                                        }
                                        return const_cast<ggml_tensor *>(t);
                                    };

                                    // Allow GGML_TENSOR_FLAG_OUTPUT on top_k_3d..tk_op (e.g. DSpine QSA top-k capture):
                                    // HTP_TOP_K_MASK_EMIT_TOPK writes resolved cell IDs to dsts[1] while keeping
                                    // the 5-op block_topk chain fused into HTP_OP_TOP_K_MASK.
                                    ggml_tensor * tk_op = unwrap_single_use_views(node->src[1], /*allow_output=*/true);
                                    if (tk_op && tk_op->op == GGML_OP_GET_ROWS && tk_op->type == GGML_TYPE_I32 &&
                                        tk_op->src[0] && tk_op->src[1]) {
                                        const ggml_tensor * pick_s    = tk_op->src[1];
                                        const ggml_tensor * pick_root = pick_s->view_src ? pick_s->view_src : pick_s;
                                        if (pick_root && std::strcmp(pick_root->name, "qsa_block_pick_idx") == 0) {
                                            ggml_tensor * cand_op   = unwrap_single_use_views(tk_op->src[0], /*allow_output=*/false);
                                            ggml_tensor * sorted_op = (cand_op && cand_op->op == GGML_OP_GET_ROWS && cand_op->type == GGML_TYPE_I32)
                                                                      ? unwrap_single_use_views(cand_op->src[1], /*allow_output=*/false) : nullptr;
                                            ggml_tensor * order_op  = (sorted_op && sorted_op->op == GGML_OP_GET_ROWS && sorted_op->type == GGML_TYPE_I32)
                                                                      ? unwrap_single_use_views(sorted_op->src[1], /*allow_output=*/false) : nullptr;
                                            ggml_tensor * scores_op = (order_op && order_op->op == GGML_OP_ARGSORT && order_op->type == GGML_TYPE_I32 &&
                                                                       ((const int32_t *) order_op->op_params)[0] == GGML_SORT_ORDER_DESC)
                                                                      ? unwrap_single_use_views(order_op->src[0], /*allow_output=*/false) : nullptr;
                                            if (scores_op && scores_op->op == GGML_OP_GET_ROWS && scores_op->type == GGML_TYPE_F32 &&
                                                scores_op->src[0] && scores_op->src[1] && sorted_op->src[0]) {
                                                const ggml_tensor * tb_a = scores_op->src[1];
                                                const ggml_tensor * tb_b = sorted_op->src[0];
                                                const ggml_tensor * r_a  = tb_a->view_src ? tb_a->view_src : tb_a;
                                                const ggml_tensor * r_b  = tb_b->view_src ? tb_b->view_src : tb_b;
                                                if (r_a == r_b && tb_a->view_offs == tb_b->view_offs) {
                                                    ggml_hexagon_tensor_set_flags(scores_op, HTP_TENSOR_FUSEABLE);
                                                    ggml_hexagon_tensor_set_flags(order_op,  HTP_TENSOR_FUSEABLE);
                                                    ggml_hexagon_tensor_set_flags(sorted_op, HTP_TENSOR_FUSEABLE);
                                                    ggml_hexagon_tensor_set_flags(cand_op,   HTP_TENSOR_FUSEABLE);
                                                    ggml_hexagon_tensor_set_flags(tk_op,     HTP_TENSOR_FUSEABLE);
                                                    if (node->src[1]) {
                                                        ggml_hexagon_tensor_set_flags(const_cast<ggml_tensor *>(node->src[1]), HTP_TENSOR_FUSEABLE);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    break;
                                }
                            }
                            break;
                        }
                    }
                }
            }
        }

        auto node_uses = [&](const ggml_tensor * t) -> int {
            if (!t) return -1;
            const size_t h = ggml_hash_find(&graph->visited_hash_set, t);
            if (!ggml_bitset_get(graph->visited_hash_set.used, h)) return -1;
            return graph->use_counts[h];
        };

        // QSA Part B: GET_ROWS(k_all, blk_cells) -> RESHAPE_4D([D, r, n_blk, n_s]) ->
        // r * (VIEW_3D -> CONT) -> (r-1) * ADD -> SCALE(1/r).
        // Tag members_raw, members_4d, every view_m, and every slice_m fuseable (never HOST_PINNABLE)
        // only when every single link has exact use_count and !OUTPUT.
        if (op == GGML_OP_GET_ROWS && (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
            node->view_src == nullptr && node->type == GGML_TYPE_F32 && node_uses(node) == 1) {
            const int scan_end = std::min(graph->n_nodes, i + 4);
            for (int j = i + 1; j < scan_end; ++j) {
                ggml_tensor * m4d = graph->nodes[j];
                if (m4d->op == GGML_OP_RESHAPE && m4d->src[0] == node && m4d->view_src == node &&
                    m4d->view_offs == 0 && (m4d->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                    m4d->ne[1] >= 2 && m4d->ne[1] <= (int64_t) HTP_QSA_POOL_MAX_R) {
                    const int r = (int) m4d->ne[1];
                    if (node_uses(m4d) == r) {
                        ggml_tensor * views[HTP_QSA_POOL_MAX_R]  = {};
                        ggml_tensor * slices[HTP_QSA_POOL_MAX_R] = {};
                        int n_found = 0;
                        const int v_end = std::min(graph->n_nodes, j + 4 * r + 8);
                        for (int k = j + 1; k < v_end && n_found < r; ++k) {
                            ggml_tensor * v = graph->nodes[k];
                            if (v->op == GGML_OP_VIEW && v->src[0] == m4d && v->view_src == node &&
                                (v->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && node_uses(v) == 1 &&
                                k + 1 < graph->n_nodes) {
                                ggml_tensor * sl = graph->nodes[k + 1];
                                if (sl->op == GGML_OP_CONT && sl->src[0] == v && sl->view_src == nullptr &&
                                    (sl->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && node_uses(sl) == 1) {
                                    views[n_found]  = v;
                                    slices[n_found] = sl;
                                    n_found++;
                                }
                            }
                        }
                        if (n_found == r) {
                            ggml_hexagon_tensor_set_flags(node, HTP_TENSOR_FUSEABLE);
                            ggml_hexagon_tensor_set_flags(m4d,  HTP_TENSOR_FUSEABLE);
                            for (int m = 0; m < r; ++m) {
                                ggml_hexagon_tensor_set_flags(views[m],  HTP_TENSOR_FUSEABLE);
                                ggml_hexagon_tensor_set_flags(slices[m], HTP_TENSOR_FUSEABLE);
                            }
                        }
                    }
                    break;
                }
            }
        }

        // QSA Part A: optional CONT(q) -> RESHAPE_3D feeding MUL_MAT(pooled, q_resh).
        if (op == GGML_OP_CONT && (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
            node->view_src == nullptr && node->type == GGML_TYPE_F32 && node_uses(node) == 1) {
            const int scan_end = std::min(graph->n_nodes, i + 4);
            for (int j = i + 1; j < scan_end; ++j) {
                ggml_tensor * qr = graph->nodes[j];
                if (qr->op == GGML_OP_RESHAPE && qr->src[0] == node && qr->view_src == node &&
                    qr->view_offs == 0 && (qr->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                    node_uses(qr) == 1) {
                    const int mm_end = std::min(graph->n_nodes, j + 4);
                    for (int k = j + 1; k < mm_end; ++k) {
                        const ggml_tensor * mm = graph->nodes[k];
                        if (mm->op == GGML_OP_MUL_MAT && !htp_is_hadamard(mm) && mm->src[1] == qr) {
                            ggml_hexagon_tensor_set_flags(node, HTP_TENSOR_FUSEABLE);
                            ggml_hexagon_tensor_set_flags(qr,   HTP_TENSOR_FUSEABLE);
                            break;
                        }
                    }
                    break;
                }
            }
        }

        // QSA Part A: MUL_MAT -> [optional RESHAPE_4D] -> RELU_INPLACE -> PERMUTE(1,0,2,3) -> CONT -> SUM_ROWS.
        if (op == GGML_OP_SUM_ROWS && node->type == GGML_TYPE_F32 && node->src[0] != nullptr) {
            ggml_tensor * perm_cont = node->src[0];
            if (perm_cont->op == GGML_OP_CONT && perm_cont->view_src == nullptr &&
                (perm_cont->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && node_uses(perm_cont) == 1 &&
                perm_cont->src[0] != nullptr) {
                ggml_tensor * perm = perm_cont->src[0];
                if (perm->op == GGML_OP_PERMUTE && (perm->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                    node_uses(perm) == 1 && perm->src[0] != nullptr) {
                    ggml_tensor * relu = perm->src[0];
                    if (relu->op == GGML_OP_UNARY && ggml_get_unary_op(relu) == GGML_UNARY_OP_RELU &&
                        (relu->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && node_uses(relu) == 1 &&
                        relu->src[0] != nullptr) {
                        ggml_tensor * r_in  = relu->src[0];
                        ggml_tensor * mm_4d = nullptr;
                        ggml_tensor * mm    = nullptr;
                        if (r_in->op == GGML_OP_MUL_MAT) {
                            mm = r_in;
                        } else if (r_in->op == GGML_OP_RESHAPE && r_in->view_offs == 0 &&
                                   (r_in->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && node_uses(r_in) == 1 &&
                                   r_in->src[0] && r_in->src[0]->op == GGML_OP_MUL_MAT &&
                                   r_in->view_src == r_in->src[0]) {
                            mm_4d = r_in;
                            mm    = r_in->src[0];
                        }
                        if (mm && !htp_is_hadamard(mm) && mm->view_src == nullptr &&
                            (mm->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && node_uses(mm) == 1 &&
                            (relu->view_src == nullptr || relu->view_src == mm) &&
                            (perm->view_src == relu || perm->view_src == mm)) {
                            ggml_hexagon_tensor_set_flags(mm,        HTP_TENSOR_FUSEABLE);
                            if (mm_4d) {
                                ggml_hexagon_tensor_set_flags(mm_4d, HTP_TENSOR_FUSEABLE);
                            }
                            ggml_hexagon_tensor_set_flags(relu,      HTP_TENSOR_FUSEABLE);
                            ggml_hexagon_tensor_set_flags(perm,      HTP_TENSOR_FUSEABLE);
                            ggml_hexagon_tensor_set_flags(perm_cont, HTP_TENSOR_FUSEABLE);
                        }
                    }
                }
            }
        }

        // QSA Part A stage 2: single-use non-output RESHAPE over a single-use non-output SUM_ROWS
        // feeding ADD(bias). Tag both SUM_ROWS and RESHAPE fuseable (never HOST_PINNABLE).
        if (op == GGML_OP_RESHAPE && node->view_src != nullptr && node->view_offs == 0 &&
            node->src[0] == node->view_src && node->view_src->op == GGML_OP_SUM_ROWS &&
            (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && node_uses(node) == 1 &&
            (node->view_src->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && node_uses(node->view_src) == 1) {
            ggml_hexagon_tensor_set_flags(node->view_src, HTP_TENSOR_FUSEABLE);
            ggml_hexagon_tensor_set_flags(node,           HTP_TENSOR_FUSEABLE);
        }

        // QSA Part C: CONT(PERMUTE(score, 1,0,2,3)) -> GET_ROWS(..., cell_blk) ->
        // CONT(PERMUTE(..., 1,0,2,3)) -> [CAST(kq_mask->F32) + RESHAPE] -> ADD_INPLACE.
        if (opt_fuse_qsa_expand_add != 0 &&
            op == GGML_OP_ADD && node->type == GGML_TYPE_F32 &&
            node->src[0] != nullptr && node->src[1] != nullptr) {
            ggml_tensor * exp0 = node->src[0];
            if (exp0->op == GGML_OP_CONT && exp0->view_src == nullptr &&
                (exp0->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && node_uses(exp0) == 1 &&
                (node->view_src == nullptr || node->view_src == exp0) &&
                exp0->src[0] != nullptr) {
                ggml_tensor * perm1 = exp0->src[0];
                if (perm1->op == GGML_OP_PERMUTE && (perm1->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                    node_uses(perm1) == 1 && perm1->src[0] != nullptr) {
                    ggml_tensor * gr = perm1->src[0];
                    if (gr->op == GGML_OP_GET_ROWS && gr->view_src == nullptr &&
                        (gr->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && node_uses(gr) == 1 &&
                        gr->src[0] != nullptr) {
                        ggml_tensor * score_t = gr->src[0];
                        if (score_t->op == GGML_OP_CONT && score_t->view_src == nullptr &&
                            (score_t->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && node_uses(score_t) == 1 &&
                            score_t->src[0] != nullptr) {
                            ggml_tensor * perm0 = score_t->src[0];
                            if (perm0->op == GGML_OP_PERMUTE && (perm0->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                                node_uses(perm0) == 1 && perm0->src[0] != nullptr) {
                                ggml_hexagon_tensor_set_flags(perm0,   HTP_TENSOR_FUSEABLE);
                                ggml_hexagon_tensor_set_flags(score_t, HTP_TENSOR_FUSEABLE);
                                ggml_hexagon_tensor_set_flags(gr,      HTP_TENSOR_FUSEABLE);
                                ggml_hexagon_tensor_set_flags(perm1,   HTP_TENSOR_FUSEABLE);
                                ggml_hexagon_tensor_set_flags(exp0,    HTP_TENSOR_FUSEABLE);

                                ggml_tensor * m_in = node->src[1];
                                if (m_in->op == GGML_OP_RESHAPE && m_in->view_offs == 0 &&
                                    (m_in->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && node_uses(m_in) == 1 &&
                                    m_in->src[0] != nullptr && m_in->src[0]->op == GGML_OP_CPY &&
                                    m_in->view_src == m_in->src[0]) {
                                    ggml_tensor * mcast = m_in->src[0];
                                    const int exp_uses  = (mcast->src[1] == mcast) ? 2 : 1;
                                    if (mcast->view_src == nullptr &&
                                        (mcast->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                                        node_uses(mcast) == exp_uses) {
                                        ggml_hexagon_tensor_set_flags(mcast, HTP_TENSOR_FUSEABLE);
                                        ggml_hexagon_tensor_set_flags(m_in,  HTP_TENSOR_FUSEABLE);
                                    }
                                } else if (m_in->op == GGML_OP_CPY && m_in->view_src == nullptr &&
                                           (m_in->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                                    const int exp_uses = (m_in->src[1] == m_in) ? 2 : 1;
                                    if (node_uses(m_in) == exp_uses) {
                                        ggml_hexagon_tensor_set_flags(m_in, HTP_TENSOR_FUSEABLE);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    htp_fusion_elide_gdn_get_rows(graph);
}

bool htp_fusion_try_fuse_weighted_sum(const struct ggml_hexagon_session * sess, struct htp_opnode & mul_op, const struct htp_opnode & add_op) {
    if (!opt_opfusion || !htp_fusion_enabled(HTP_FUSE_MOE_WEIGHTED_SUM)) return false;
    if ((mul_op.node && strstr(mul_op.node->name, "/q4_nf") != nullptr) ||
        (add_op.node && strstr(add_op.node->name, "/q4_nf") != nullptr)) return false;

    if (mul_op.opcode != HTP_OP_MUL || add_op.opcode != HTP_OP_ADD) return false;
    if (mul_op.params[15] != HTP_BINARY_VARIANT_NONE || add_op.params[15] != HTP_BINARY_VARIANT_NONE) return false;
    if (mul_op.inputs.size() != 2 || mul_op.outputs.size() != 1 || add_op.outputs.size() != 1) return false;

    const ggml_tensor * scaled  = mul_op.dst();
    const ggml_tensor * moe_out = add_op.dst();
    if (!scaled || !moe_out || !ggml_hexagon_tensor_is_fuseable(scaled)) return false;

    const ggml_tensor * experts = mul_op.inputs[0];
    const ggml_tensor * weights = mul_op.inputs[1];
    if (!experts || !weights) return false;
    if (experts->ne[0] == 1 && weights->ne[0] > 1) {
        std::swap(experts, weights);
    }

    if (experts->type != GGML_TYPE_F32 || weights->type != GGML_TYPE_F32 ||
        scaled->type != GGML_TYPE_F32 || moe_out->type != GGML_TYPE_F32) {
        return false;
    }

    const int64_t D = experts->ne[0];
    const int64_t K = experts->ne[1];
    const int64_t T = experts->ne[2];
    if (D <= 0 || (D & 31) != 0 || K < 2 || K > 16 || T <= 0 || experts->ne[3] != 1) return false;
    if (weights->ne[0] != 1 || weights->ne[1] != K || weights->ne[2] != T || weights->ne[3] != 1) return false;
    if (scaled->ne[0] != D || scaled->ne[1] != K || scaled->ne[2] != T || scaled->ne[3] != 1) return false;
    if (moe_out->ne[0] != D || moe_out->ne[1] != T || moe_out->ne[2] != 1 || moe_out->ne[3] != 1) return false;

    if (!ggml_is_contiguous(experts) || !ggml_is_contiguous(weights) ||
        !ggml_is_contiguous(scaled)  || !ggml_is_contiguous(moe_out)) {
        return false;
    }

    if (add_op.inputs.size() != (size_t) K) return false;

    uint32_t seen_mask = 0;
    const uint8_t * scaled_base = (const uint8_t *) scaled->data;
    const size_t exp_stride = scaled->nb[1];
    const size_t tok_stride = scaled->nb[2];
    for (int64_t idx = 0; idx < K; ++idx) {
        const ggml_tensor * in = add_op.inputs[idx];
        if (!in || in->type != GGML_TYPE_F32) return false;
        if (in->ne[0] != D || in->ne[1] != T || in->ne[2] != 1 || in->ne[3] != 1) return false;
        if (in->nb[0] != sizeof(float) || (T > 1 && in->nb[1] != tok_stride)) return false;
        const uint8_t * in_ptr = (const uint8_t *) in->data;
        if (in_ptr < scaled_base) return false;
        const size_t off = (size_t) (in_ptr - scaled_base);
        if (exp_stride == 0 || (off % exp_stride) != 0) return false;
        const size_t e = off / exp_stride;
        if (e >= (size_t) K || (seen_mask & (1u << e)) != 0) return false;
        seen_mask |= (1u << e);
    }
    if (seen_mask != ((1u << K) - 1u)) return false;

    const bool ov_weights = htp_tensors_overlap(moe_out, weights);
    const bool ov_experts = htp_tensors_overlap(moe_out, experts);
    if ((ov_weights || ov_experts) && htp_session_mdev_count(sess) > 1) return false;

    const uint32_t max_hvx = htp_session_n_hvx(sess);
    const uint32_t n_hvx   = (uint32_t) std::min<int64_t>(max_hvx > 0 ? max_hvx : 1, T);
    const size_t w_vtcm    = ((size_t) K * (size_t) T * sizeof(float) + 255u) & ~255u;
    const size_t in_slot   = ((size_t) K * (size_t) D * sizeof(float) + 255u) & ~255u;
    const size_t out_slot  = ((size_t) D * sizeof(float) + 255u) & ~255u;
    size_t saved_vtcm = 0;
    if (ov_experts) {
        const size_t n_ov_max = (size_t) ((T + K - 1) / K) + 2u;
        saved_vtcm = (n_ov_max * (size_t) D * sizeof(float) + 255u) & ~255u;
    }
    const size_t min_vtcm  = w_vtcm + saved_vtcm + (size_t) n_hvx * 2 * (in_slot + out_slot);
    if (min_vtcm > htp_session_vtcm_size(sess)) return false;

    mul_op.opcode  = HTP_OP_ADD;
    mul_op.inputs  = { experts, weights };
    mul_op.outputs = { moe_out };
    memset(mul_op.params, 0, sizeof(mul_op.params));
    mul_op.params[15] = HTP_BINARY_VARIANT_WEIGHTED_SUM;
    if (add_op.node) {
        mul_op.fused.push_back(add_op.node);
    }
    for (const auto * f : add_op.fused) {
        mul_op.fused.push_back(f);
    }
    return true;
}

bool htp_fusion_try_fuse_rms_norm_sigmoid(const struct ggml_hexagon_session * sess, struct htp_opnode & rms_op, const struct htp_opnode & glu_op) {
    if (!opt_opfusion || !htp_fusion_enabled(HTP_FUSE_RMS_NORM_MUL_SIGMOID)) return false;
    if ((rms_op.node && strstr(rms_op.node->name, "/q4_nf") != nullptr) ||
        (glu_op.node && strstr(glu_op.node->name, "/q4_nf") != nullptr)) return false;

    if (rms_op.opcode != HTP_OP_RMS_NORM_MUL ||
        (glu_op.opcode != HTP_OP_GLU_SIGMOID && glu_op.opcode != HTP_OP_GLU_SWIGLU)) return false;
    if (glu_op.params[15] != HTP_GLU_VARIANT_NONE) return false;
    if (rms_op.inputs.size() != 2 || rms_op.outputs.size() != 1) return false;
    if (glu_op.inputs.size() != 2 || glu_op.outputs.size() != 1) return false;

    const ggml_tensor * src     = rms_op.inputs[0];
    const ggml_tensor * weight  = rms_op.inputs[1];
    const ggml_tensor * rms_out = rms_op.outputs[0];
    const ggml_tensor * z       = glu_op.inputs[0];
    const ggml_tensor * up      = glu_op.inputs[1];
    const ggml_tensor * dst     = glu_op.outputs[0];

    if (!src || !weight || !rms_out || !z || !up || !dst) return false;
    if (!ggml_hexagon_tensor_is_fuseable(rms_out)) return false;
    if (!htp_same_tensor_data(up, rms_out)) return false;
    if (!ggml_are_same_shape(up, rms_out) || !ggml_are_same_stride(up, rms_out)) return false;

    if (src->type != GGML_TYPE_F32 || weight->type != GGML_TYPE_F32 ||
        z->type != GGML_TYPE_F32   || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src->ne[0] != 128 || weight->ne[0] != 128 ||
        weight->ne[1] != 1 || weight->ne[2] != 1 || weight->ne[3] != 1) {
        return false;
    }
    if (!ggml_are_same_shape(src, z) || !ggml_are_same_shape(src, dst)) return false;
    if (!ggml_is_contiguous(src) || !ggml_is_contiguous(weight) ||
        !ggml_is_contiguous(z)   || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (htp_inplace_overlap_unsafe(dst, z) || htp_inplace_overlap_unsafe(dst, src) ||
        htp_tensors_overlap(dst, weight)) {
        return false;
    }

    auto glu_kp = *glu_op.kparams<htp_glu_kernel_params>();
    const size_t w_vtcm   = 128u * sizeof(float);
    const size_t vtcm_cap = htp_session_vtcm_size(sess);
    if (glu_kp.n_hvx == 0 || glu_kp.vtcm_row_per_hvx == 0) return false;

    htp_glu_vtcm_layout L;
    htp_glu_vtcm_layout_build(&L, 128u * sizeof(float), glu_kp.n_hvx, glu_kp.vtcm_row_per_hvx);
    while (L.total_bytes + w_vtcm > vtcm_cap && glu_kp.vtcm_row_per_hvx >= 4u) {
        glu_kp.vtcm_row_per_hvx -= 2u;
        htp_glu_vtcm_layout_build(&L, 128u * sizeof(float), glu_kp.n_hvx, glu_kp.vtcm_row_per_hvx);
    }
    if (L.total_bytes + w_vtcm > vtcm_cap) return false;
    glu_kp.vtcm_size = (uint32_t) (L.total_bytes + w_vtcm);

    const int32_t eps_p   = rms_op.params[0];
    const int32_t scale_p = rms_op.params[1];

    rms_op.opcode  = glu_op.opcode;
    rms_op.inputs  = { z, src, weight };
    rms_op.outputs = { dst };
    memset(rms_op.params, 0, sizeof(rms_op.params));
    rms_op.params[0]  = eps_p;
    rms_op.params[1]  = scale_p;
    rms_op.params[15] = HTP_GLU_VARIANT_RMS_SIGMOID;
    rms_op.set_kparams(glu_kp);
    if (glu_op.node) {
        rms_op.fused.push_back(glu_op.node);
    }
    for (const auto * f : glu_op.fused) {
        rms_op.fused.push_back(f);
    }
    return true;
}

// Part A: Fuse CONT(strided 2D/3D gate view) + GLU_SIGMOID(gate, attn_pregate) into
// a single HTP_OP_GLU_SIGMOID reading the strided gate view directly (3->1 total with SIGMOID+MUL).
bool htp_fusion_try_fuse_cont_glu_sigmoid(
        const struct ggml_hexagon_session * sess,
        struct htp_opnode * ops,
        unsigned int n_ops,
        const uint32_t * op_flags,
        unsigned int & rm_idx) {
    if (!htp_fuse_attn_rope_enabled() || !htp_fusion_enabled(HTP_FUSE_UNARY_MUL_GLU)) return false;
    if (htp_session_mdev_count(sess) > 1) return false;
    if (n_ops < 2) return false;

    htp_opnode & glu = ops[n_ops - 1];
    if (glu.opcode != HTP_OP_GLU_SIGMOID || op_flags[n_ops - 1] != 0) return false;
    if (glu.params[15] != HTP_GLU_VARIANT_NONE) return false;
    if (glu.inputs.size() != 2 || glu.outputs.size() != 1) return false;
    if (glu.node && strstr(glu.node->name, "/q4_nf") != nullptr) return false;

    const ggml_tensor * glu_src0 = glu.inputs[0];
    const ggml_tensor * attn_out = glu.inputs[1];
    const ggml_tensor * dst      = glu.outputs[0];
    if (!glu_src0 || !attn_out || !dst) return false;
    if (glu_src0->type != GGML_TYPE_F32 || attn_out->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(glu_src0) || !ggml_is_contiguous(attn_out) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (!ggml_are_same_shape(glu_src0, attn_out) || !ggml_are_same_shape(glu_src0, dst)) {
        return false;
    }

    int idx_cont = -1;
    const unsigned int min_scan = n_ops > 16u ? (n_ops - 16u) : 0u;
    for (int j = (int) n_ops - 2; j >= (int) min_scan; --j) {
        const htp_opnode & cand = ops[j];
        if (cand.opcode != HTP_OP_CPY || op_flags[j] != 0 || !cand.fused.empty()) continue;
        if (!cand.node || cand.node->op != GGML_OP_CONT) continue;
        if (cand.inputs.size() != 1 || cand.outputs.size() != 1) continue;
        if (strstr(cand.node->name, "/q4_nf") != nullptr) continue;
        const ggml_tensor * cont_dst = cand.outputs[0];
        if (!cont_dst || !ggml_hexagon_tensor_is_fuseable(cont_dst)) continue;
        if (htp_same_tensor_data(cont_dst, glu_src0)) {
            idx_cont = j;
            break;
        }
    }
    if (idx_cont < 0) return false;

    const htp_opnode  & cont_op   = ops[idx_cont];
    const ggml_tensor * gate_view = cont_op.inputs[0];
    const ggml_tensor * cont_dst  = cont_op.outputs[0];
    if (!gate_view || !cont_dst) return false;
    if (gate_view->type != GGML_TYPE_F32 || cont_dst->type != GGML_TYPE_F32) return false;
    if (!ggml_is_contiguous(cont_dst) || ggml_nelements(cont_dst) != ggml_nelements(glu_src0)) return false;

    if (gate_view->ne[0] <= 0 || gate_view->ne[1] <= 0 || gate_view->ne[2] <= 0 || gate_view->ne[3] != 1) {
        return false;
    }
    if (ggml_nelements(gate_view) != ggml_nelements(cont_dst)) return false;
    if (gate_view->nb[0] != sizeof(float)) return false;
    if (gate_view->nb[1] < (size_t) gate_view->ne[0] * sizeof(float)) return false;
    if (gate_view->ne[2] > 1 && gate_view->nb[2] < (size_t) gate_view->ne[1] * gate_view->nb[1]) {
        return false;
    }

    // Verify no intervening op reads cont_dst or overwrites gate_view / cont_dst.
    for (unsigned int m = (unsigned int) idx_cont + 1u; m < n_ops - 1u; ++m) {
        for (const auto * in : ops[m].inputs) {
            if (in && htp_tensors_overlap(in, cont_dst)) return false;
        }
        for (const auto * out : ops[m].outputs) {
            if (out && (htp_tensors_overlap(out, cont_dst) || htp_tensors_overlap(out, gate_view))) {
                return false;
            }
        }
    }
    if (htp_tensors_overlap(dst, gate_view) || htp_inplace_overlap_unsafe(dst, attn_out)) {
        return false;
    }

    const int64_t D = gate_view->ne[0];
    const int64_t H = gate_view->ne[1];
    const int64_t T = gate_view->ne[2];
    const bool uniform_2d = (T == 1) || (gate_view->nb[2] == (size_t) H * gate_view->nb[1]);

    ggml_tensor src0_v = *gate_view;
    ggml_tensor src1_v = *attn_out;
    ggml_tensor dst_v  = *dst;
    src0_v.extra = (void *) (uintptr_t) (ggml_hexagon_tensor_get_flags(gate_view) & ~(HTP_TENSOR_FUSEABLE | HTP_TENSOR_HOST_PINNABLE));
    src1_v.extra = (void *) (uintptr_t) (ggml_hexagon_tensor_get_flags(attn_out)  & ~(HTP_TENSOR_FUSEABLE | HTP_TENSOR_HOST_PINNABLE));
    dst_v.extra  = (void *) (uintptr_t) (ggml_hexagon_tensor_get_flags(dst)       & ~(HTP_TENSOR_FUSEABLE | HTP_TENSOR_HOST_PINNABLE));

    const size_t   dst_row_size     = (size_t) D * sizeof(float);
    const uint32_t src0_nrows       = (uint32_t) (H * T);
    const uint32_t min_rows_per_hvx = (uint32_t) (std::max<size_t>(1u, (128u + dst_row_size - 1u) / dst_row_size));
    const uint32_t max_hvx          = (std::max)(1u, src0_nrows / min_rows_per_hvx);
    const uint32_t n_hvx            = (std::min)(htp_session_n_hvx(sess), max_hvx);
    const size_t   vtcm_size        = htp_session_vtcm_size(sess);
    if (n_hvx == 0u || src0_nrows == 0u) return false;

    const size_t row_size_aligned = hex_round_up(dst_row_size, 128u);
    uint32_t     vtcm_row_per_hvx = (uint32_t) (vtcm_size / ((size_t) n_hvx * 3u * row_size_aligned));
    if (vtcm_row_per_hvx < 2u) {
        return false;
    }
    const uint32_t nrows_per_hvx = (src0_nrows + n_hvx - 1u) / n_hvx;
    if (nrows_per_hvx >= 2u && vtcm_row_per_hvx > nrows_per_hvx) {
        uint32_t target_rpt = (nrows_per_hvx >= 4u) ? ((nrows_per_hvx / 2u) & ~1u) : 2u;
        vtcm_row_per_hvx    = (std::max)(2u, (std::min)(vtcm_row_per_hvx, target_rpt));
    }

    struct htp_glu_vtcm_layout L;
    htp_glu_vtcm_layout_build(&L, dst_row_size, n_hvx, vtcm_row_per_hvx);
    if (L.total_bytes > vtcm_size) {
        return false;
    }

    struct htp_glu_kernel_params kparams{};
    kparams.n_hvx            = n_hvx;
    kparams.vtcm_row_per_hvx = L.vtcm_row_per_hvx;
    kparams.vtcm_size        = (uint32_t) L.total_bytes;
    kparams.src1_hadamard_n  = glu.kparams<htp_glu_kernel_params>()->src1_hadamard_n;
    if (kparams.src1_hadamard_n != 0u &&
        ((D & 31) != 0 || (D % (int64_t) kparams.src1_hadamard_n) != 0)) {
        return false;
    }

    int32_t variant = HTP_GLU_VARIANT_NONE;

    if (uniform_2d) {
        const int64_t N = H * T;
        src0_v.ne[0] = D;
        src0_v.ne[1] = N;
        src0_v.ne[2] = 1;
        src0_v.ne[3] = 1;
        src0_v.nb[0] = sizeof(float);
        src0_v.nb[1] = gate_view->nb[1];
        src0_v.nb[2] = (size_t) N * gate_view->nb[1];
        src0_v.nb[3] = src0_v.nb[2];

        src1_v.ne[0] = D;
        src1_v.ne[1] = N;
        src1_v.ne[2] = 1;
        src1_v.ne[3] = 1;
        src1_v.nb[0] = sizeof(float);
        src1_v.nb[1] = (size_t) D * sizeof(float);
        src1_v.nb[2] = (size_t) N * src1_v.nb[1];
        src1_v.nb[3] = src1_v.nb[2];

        dst_v.ne[0] = D;
        dst_v.ne[1] = N;
        dst_v.ne[2] = 1;
        dst_v.ne[3] = 1;
        dst_v.nb[0] = sizeof(float);
        dst_v.nb[1] = (size_t) D * sizeof(float);
        dst_v.nb[2] = (size_t) N * dst_v.nb[1];
        dst_v.nb[3] = dst_v.nb[2];
    } else {
        // General 3D strided gate_view (nb[2] > ne[1] * nb[1]): keep 3D shape on src0/src1/dst.
        src1_v.ne[0] = D;
        src1_v.ne[1] = H;
        src1_v.ne[2] = T;
        src1_v.ne[3] = 1;
        src1_v.nb[0] = sizeof(float);
        src1_v.nb[1] = (size_t) D * sizeof(float);
        src1_v.nb[2] = (size_t) H * src1_v.nb[1];
        src1_v.nb[3] = (size_t) T * src1_v.nb[2];

        dst_v.ne[0] = D;
        dst_v.ne[1] = H;
        dst_v.ne[2] = T;
        dst_v.ne[3] = 1;
        dst_v.nb[0] = sizeof(float);
        dst_v.nb[1] = (size_t) D * sizeof(float);
        dst_v.nb[2] = (size_t) H * dst_v.nb[1];
        dst_v.nb[3] = (size_t) T * dst_v.nb[2];

        variant = HTP_GLU_VARIANT_STRIDED_3D;
    }

    const ggml_tensor * p0 = glu.add_dummy(src0_v);
    const ggml_tensor * p1 = glu.add_dummy(src1_v);
    const ggml_tensor * pd = glu.add_dummy(dst_v);

    glu.inputs  = { p0, p1 };
    glu.outputs = { pd };
    glu.params[15] = variant;
    glu.set_kparams(kparams);
    if (cont_op.node) {
        glu.fused.push_back(cont_op.node);
    }
    rm_idx = (unsigned int) idx_cont;
    return true;
}

// Fuse HADAMARD(src1) + GLU_SIGMOID(gate, hadamard_out) into a single HTP_OP_GLU_SIGMOID
// applying the in-VTCM block FWHT on src1 before sigmoid(gate) * src1.
bool htp_fusion_try_fuse_hadamard_glu_sigmoid(
        const struct ggml_hexagon_session * sess,
        struct htp_opnode * ops,
        unsigned int n_ops,
        const uint32_t * op_flags,
        unsigned int & rm_idx) {
    if (!htp_fuse_attn_rope_enabled() ||
        !htp_fusion_enabled(HTP_FUSE_ROPE_HADAMARD) ||
        !htp_fusion_enabled(HTP_FUSE_UNARY_MUL_GLU)) return false;
    if (htp_session_mdev_count(sess) > 1) return false;
    if (n_ops < 2) return false;

    htp_opnode & glu = ops[n_ops - 1];
    if (glu.opcode != HTP_OP_GLU_SIGMOID || op_flags[n_ops - 1] != 0) return false;
    if (glu.params[15] != HTP_GLU_VARIANT_NONE && glu.params[15] != HTP_GLU_VARIANT_STRIDED_3D) return false;
    if (glu.inputs.size() != 2 || glu.outputs.size() != 1) return false;
    if (glu.node && strstr(glu.node->name, "/q4_nf") != nullptr) return false;

    const auto * glu_kp = glu.kparams<htp_glu_kernel_params>();
    if (glu_kp->src1_hadamard_n != 0u) return false;

    const ggml_tensor * glu_src0 = glu.inputs[0];
    const ggml_tensor * glu_src1 = glu.inputs[1];
    const ggml_tensor * dst      = glu.outputs[0];
    if (!glu_src0 || !glu_src1 || !dst) return false;
    if (glu_src0->type != GGML_TYPE_F32 || glu_src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(glu_src1) || !ggml_is_contiguous(dst)) return false;
    if (!ggml_are_same_shape(glu_src1, dst) || glu_src1->view_offs != 0) return false;

    int idx_had = -1;
    const unsigned int min_scan = n_ops > 16u ? (n_ops - 16u) : 0u;
    for (int j = (int) n_ops - 2; j >= (int) min_scan; --j) {
        const htp_opnode & cand = ops[j];
        if (cand.opcode != HTP_OP_HADAMARD || op_flags[j] != 0 || !cand.fused.empty()) continue;
        if (!cand.node || !htp_is_hadamard(cand.node)) continue;
        if (cand.inputs.size() != 1 || cand.outputs.size() != 1) continue;
        if (strstr(cand.node->name, "/q4_nf") != nullptr) continue;
        const ggml_tensor * had_out = cand.outputs[0];
        if (!had_out || !ggml_hexagon_tensor_is_fuseable(had_out)) continue;
        if (htp_same_tensor_data(had_out, glu_src1)) {
            idx_had = j;
            break;
        }
    }
    if (idx_had < 0) return false;

    const htp_opnode  & had_op  = ops[idx_had];
    const ggml_tensor * had_in  = had_op.inputs[0];
    const ggml_tensor * had_out = had_op.outputs[0];
    if (!had_in || !had_out || !had_op.node->src[0]) return false;
    if (had_in->type != GGML_TYPE_F32 || had_out->type != GGML_TYPE_F32) return false;
    if (!ggml_is_contiguous(had_in) || !ggml_is_contiguous(had_out)) return false;
    if (ggml_nelements(had_in) != ggml_nelements(glu_src1)) return false;

    const uint32_t had_n = (uint32_t) had_op.node->src[0]->ne[0];
    if (had_n < 32u || (had_n & (had_n - 1u)) != 0u) return false;
    if ((uint32_t) had_in->ne[0] != had_n) return false;
    if ((glu_src1->ne[0] & 31) != 0 || (glu_src1->ne[0] % (int64_t) had_n) != 0) return false;

    for (unsigned int m = (unsigned int) idx_had + 1u; m < n_ops - 1u; ++m) {
        for (const auto * in : ops[m].inputs) {
            if (in && htp_tensors_overlap(in, had_out)) return false;
        }
        for (const auto * out : ops[m].outputs) {
            if (out && (htp_tensors_overlap(out, had_out) || htp_tensors_overlap(out, had_in))) {
                return false;
            }
        }
    }
    ggml_tensor src1_v = *glu_src1;
    src1_v.data      = had_in->data;
    src1_v.buffer    = had_in->buffer;
    src1_v.view_src  = had_in->view_src;
    src1_v.view_offs = had_in->view_offs;
    src1_v.extra     = (void *) (uintptr_t) (ggml_hexagon_tensor_get_flags(had_in) & ~(HTP_TENSOR_FUSEABLE | HTP_TENSOR_HOST_PINNABLE));

    if (htp_tensors_overlap(glu_src0, had_out) || htp_inplace_overlap_unsafe(dst, &src1_v)) {
        return false;
    }

    struct htp_glu_kernel_params new_kp = *glu_kp;
    new_kp.src1_hadamard_n = had_n;

    glu.inputs[1] = glu.add_dummy(src1_v);
    glu.set_kparams(new_kp);
    glu.fused.push_back(had_op.node);
    rm_idx = (unsigned int) idx_had;
    return true;
}

// Part B: Fuse per-head RMS_NORM_MUL + ROPE into a single HTP_OP_ROPE with
// in-VTCM RMS_NORM_MUL prologue (supports standard, NeoX, MRoPE, IMRoPE, Vision,
// partial RoPE, and strided src0 such as Qcur_view inside Qcur_full).
static bool fuse_rms_norm_mul_rope(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (prev.opcode != HTP_OP_RMS_NORM_MUL || cur.opcode != HTP_OP_ROPE) return false;
    if (prev.inputs.size() != 2 || prev.outputs.size() != 1) return false;
    if (cur.inputs.size() < 2 || cur.inputs.size() > 3 || cur.outputs.size() != 1) return false;

    const auto * cur_kp = cur.kparams<htp_rope_kernel_params>();
    if (cur_kp->fuse_flags != 0u || cur_kp->n_hvx == 0u) return false;

    const ggml_tensor * x       = prev.inputs[0];
    const ggml_tensor * gamma   = prev.inputs[1];
    const ggml_tensor * rms_out = prev.outputs[0];
    const ggml_tensor * r_src0  = cur.inputs[0];
    const ggml_tensor * pos     = cur.inputs[1];
    const ggml_tensor * ff      = (cur.inputs.size() == 3) ? cur.inputs[2] : nullptr;
    const ggml_tensor * dst     = cur.outputs[0];

    if (!x || !gamma || !rms_out || !r_src0 || !pos || !dst) return false;
    if (!ggml_hexagon_tensor_is_fuseable(rms_out)) return false;
    // Require exact tensor identity (not just matching data pointer) so an unverified
    // multi-use or GGML_TENSOR_FLAG_OUTPUT VIEW/RESHAPE over rms_out can never be elided.
    if (r_src0 != rms_out) return false;

    if (x->type != GGML_TYPE_F32 || gamma->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_are_same_shape(x, dst)) return false;
    if (gamma->ne[0] != x->ne[0] || gamma->ne[1] != 1 || gamma->ne[2] != 1 || gamma->ne[3] != 1 ||
        !ggml_is_contiguous(gamma)) {
        return false;
    }
    if (x->nb[0] != sizeof(float) || x->nb[1] < (size_t) x->ne[0] * sizeof(float) ||
        dst->nb[0] != sizeof(float) || dst->nb[1] < (size_t) dst->ne[0] * sizeof(float)) {
        return false;
    }
    if (htp_inplace_overlap_unsafe(dst, x) || htp_tensors_overlap(dst, gamma) ||
        htp_tensors_overlap(dst, pos) || (ff && htp_tensors_overlap(dst, ff))) {
        return false;
    }

    const uint32_t n_ff = ff ? (uint32_t) ff->ne[0] : 0u;
    struct htp_rope_vtcm_layout layout;
    htp_rope_vtcm_layout_build_ex(&layout, (uint32_t) x->ne[0], cur_kp->n_hvx, n_ff, /*has_rms_norm=*/true);
    if (layout.total_bytes > htp_session_vtcm_size(sess)) {
        return false;
    }

    htp_rope_kernel_params new_kp = *cur_kp;
    new_kp.vtcm_size  = (uint32_t) layout.total_bytes;
    new_kp.fuse_flags = HTP_ROPE_FUSE_RMS_NORM_MUL | (ff ? HTP_ROPE_FUSE_HAS_FF : 0u);
    memcpy(&new_kp.rms_eps,   &prev.params[0], sizeof(float));
    memcpy(&new_kp.rms_scale, &prev.params[1], sizeof(float));

    prev.opcode = HTP_OP_ROPE;
    memcpy(prev.params, cur.params, sizeof(prev.params));
    prev.inputs.clear();
    prev.inputs.push_back(x);
    prev.inputs.push_back(pos);
    if (ff) {
        prev.inputs.push_back(ff);
    }
    new_kp.rms_weight_slot = (uint8_t) prev.inputs.size();
    prev.inputs.push_back(gamma);
    prev.outputs = { dst };
    if (cur.node) {
        prev.fused.push_back(cur.node);
    }
    prev.set_kparams(new_kp);
    return true;
}

// Part C: Fuse [RMS_NORM_MUL +] ROPE(K) + SET_ROWS(K -> cache_k) into a single
// HTP_OP_ROPE with in-VTCM F32/F16/Q8_0 scatter writeback epilogue.
static bool fuse_rope_set_rows(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (htp_session_mdev_count(sess) > 1) return false;
    if (prev.opcode != HTP_OP_ROPE || cur.opcode != HTP_OP_SET_ROWS) return false;
    if (prev.outputs.size() != 1 || cur.inputs.size() < 2 || cur.outputs.size() != 1) return false;
    if (prev.inputs.size() + 1u > HTP_OP_MAX_INPUTS) return false;

    const auto * prev_kp = prev.kparams<htp_rope_kernel_params>();
    if ((prev_kp->fuse_flags & (HTP_ROPE_FUSE_SET_ROWS | HTP_ROPE_FUSE_PERMUTE_F16 | HTP_ROPE_FUSE_POST_SCALE)) != 0u) return false;

    const ggml_tensor * rope_out = prev.outputs[0];
    const ggml_tensor * sr_src0  = cur.inputs[0];
    const ggml_tensor * sr_idx   = cur.inputs[1];
    const ggml_tensor * sr_dst   = cur.outputs[0];
    if (!rope_out || !sr_src0 || !sr_idx || !sr_dst) return false;

    if (!ggml_hexagon_tensor_is_fuseable(rope_out)) return false;
    if (!htp_same_tensor_data(sr_src0, rope_out)) return false;
    if (rope_out->type != GGML_TYPE_F32 || sr_src0->type != GGML_TYPE_F32) return false;
    if (!ggml_is_contiguous(rope_out) || !ggml_is_contiguous(sr_src0)) return false;
    if (rope_out->ne[3] != 1 || sr_src0->ne[2] != 1 || sr_src0->ne[3] != 1) return false;
    if (rope_out->ne[0] <= 0 || rope_out->ne[1] <= 0 || rope_out->ne[2] <= 0) return false;
    if (rope_out->ne[0] > 4096 || rope_out->ne[1] > 1024) return false;
    if (sr_src0->ne[0] != rope_out->ne[0] * rope_out->ne[1] || sr_src0->ne[1] != rope_out->ne[2]) {
        return false;
    }

    if (sr_idx->type != GGML_TYPE_I32 && sr_idx->type != GGML_TYPE_I64) return false;
    if (sr_idx->ne[0] < rope_out->ne[2] || sr_idx->ne[1] != 1 || sr_idx->ne[2] != 1 || sr_idx->ne[3] != 1) {
        return false;
    }
    if (sr_idx->nb[0] < ggml_type_size(sr_idx->type)) return false;
    if (htp_session_tensor_is_extended(sess, sr_idx)) return false;

    if (sr_dst->type != GGML_TYPE_F32 && sr_dst->type != GGML_TYPE_F16 && sr_dst->type != GGML_TYPE_Q8_0) {
        return false;
    }
    if (sr_dst->ne[0] != sr_src0->ne[0] || sr_dst->ne[1] <= 0 || sr_dst->ne[2] != 1 || sr_dst->ne[3] != 1) {
        return false;
    }
    if (sr_dst->type == GGML_TYPE_Q8_0 && (rope_out->ne[0] < 32 || (rope_out->ne[0] % 32) != 0)) {
        return false;
    }
    const size_t dst_row_bytes = htp_tensor_get_row_size((int) sr_dst->type, (uint32_t) sr_dst->ne[0]);
    if (sr_dst->nb[1] < dst_row_bytes) return false;

    for (const auto * in : prev.inputs) {
        if (in && htp_tensors_overlap(sr_dst, in)) return false;
    }
    if (htp_tensors_overlap(sr_dst, sr_idx)) return false;

    const bool has_rms = (prev_kp->fuse_flags & HTP_ROPE_FUSE_RMS_NORM_MUL) != 0u;
    const bool has_ff  = (prev_kp->fuse_flags == 0u)
                             ? (prev.inputs.size() >= 3 && prev.inputs[2] != nullptr)
                             : ((prev_kp->fuse_flags & HTP_ROPE_FUSE_HAS_FF) != 0u);
    const uint32_t n_ff = (has_ff && prev.inputs.size() >= 3 && prev.inputs[2])
                              ? (uint32_t) prev.inputs[2]->ne[0] : 0u;

    const uint32_t n_hvx = (std::min)(htp_session_n_hvx(sess), (uint32_t) rope_out->ne[2]);
    if (n_hvx == 0u) return false;

    struct htp_rope_set_rows_vtcm_layout sr_layout;
    htp_rope_set_rows_vtcm_layout_build(
        &sr_layout, (uint32_t) rope_out->ne[0], (uint32_t) rope_out->ne[1],
        (int) sr_dst->type, n_hvx, n_ff, has_rms);
    if (sr_layout.total_bytes > htp_session_vtcm_size(sess)) {
        return false;
    }

    htp_rope_kernel_params new_kp = *prev_kp;
    new_kp.n_hvx        = n_hvx;
    new_kp.vtcm_size    = (uint32_t) sr_layout.total_bytes;
    new_kp.fuse_flags  |= HTP_ROPE_FUSE_SET_ROWS | (has_ff ? HTP_ROPE_FUSE_HAS_FF : 0u);
    new_kp.row_idx_slot = (uint8_t) prev.inputs.size();

    prev.inputs.push_back(sr_idx);
    prev.outputs = { sr_dst };
    if (cur.node) {
        prev.fused.push_back(cur.node);
    }
    prev.set_kparams(new_kp);
    return true;
}

// Fuse [RMS_NORM_MUL +] ROPE(K) + PERMUTE(0,2,1,3) + CPY(F32->F16) into a single
// HTP_OP_ROPE with in-VTCM head-major F16 transpose writeback (eliminates ViT K F32 DDR roundtrip).
static bool fuse_rope_permute_f16(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (htp_session_mdev_count(sess) > 1) return false;
    if (prev.opcode != HTP_OP_ROPE || cur.opcode != HTP_OP_CPY || !cur.node || cur.node->op != GGML_OP_CPY) return false;
    if (prev.outputs.size() != 1 || cur.inputs.size() < 1 || cur.outputs.size() != 1) return false;
    if (!cur.fused.empty()) return false;

    const auto * prev_kp = prev.kparams<htp_rope_kernel_params>();
    if ((prev_kp->fuse_flags & (HTP_ROPE_FUSE_SET_ROWS | HTP_ROPE_FUSE_PERMUTE_F16 | HTP_ROPE_FUSE_POST_SCALE)) != 0u) return false;

    const ggml_tensor * src0     = prev.inputs[0];
    const ggml_tensor * rope_out = prev.outputs[0];
    const ggml_tensor * cpy_src  = cur.node ? cur.node->src[0] : cur.inputs[0];
    const ggml_tensor * cpy_dst  = cur.node ? cur.node : cur.outputs[0];
    if (!src0 || !rope_out || !cpy_src || !cpy_dst) return false;

    if (!ggml_hexagon_tensor_is_fuseable(rope_out)) return false;
    if (src0->type != GGML_TYPE_F32 || rope_out->type != GGML_TYPE_F32 || !ggml_is_contiguous(rope_out) || rope_out->ne[3] != 1) return false;
    if (cpy_src->op != GGML_OP_PERMUTE || cpy_src->view_src == nullptr ||
        !htp_same_tensor_data(cpy_src->view_src, rope_out) || cpy_src->view_offs != 0) return false;
    if (cpy_src->type != GGML_TYPE_F32 || cpy_dst->type != GGML_TYPE_F16) return false;

    const int64_t D = rope_out->ne[0];
    const int64_t H = rope_out->ne[1];
    const int64_t T = rope_out->ne[2];
    if (D <= 0 || H <= 0 || T <= 0 || D > 4096 || H > 1024) return false;

    // Verify exact (0, 2, 1, 3) permutation [D, H, T, 1] -> [D, T, H, 1].
    if (cpy_src->ne[0] != D || cpy_src->ne[1] != T || cpy_src->ne[2] != H || cpy_src->ne[3] != 1) return false;
    if (cpy_src->nb[0] != rope_out->nb[0] || cpy_src->nb[1] != rope_out->nb[2] || cpy_src->nb[2] != rope_out->nb[1]) {
        return false;
    }
    if (!ggml_are_same_shape(cpy_src, cpy_dst) || !ggml_is_contiguous(cpy_dst)) return false;
    if (htp_session_tensor_is_extended(sess, cpy_dst)) return false;

    const size_t src_row_bytes  = (size_t) D * sizeof(float);
    const size_t head_f16_bytes = (size_t) D * sizeof(uint16_t);
    if (src0->nb[0] != sizeof(float) || src0->nb[1] != src_row_bytes || src0->nb[2] < (size_t) H * src_row_bytes) {
        return false;
    }
    if (cpy_dst->nb[0] != sizeof(uint16_t) || cpy_dst->nb[1] != head_f16_bytes ||
        cpy_dst->nb[2] < (size_t) T * head_f16_bytes) {
        return false;
    }

    for (const auto * in : prev.inputs) {
        if (in && htp_tensors_overlap(cpy_dst, in)) return false;
    }

    const bool has_rms = (prev_kp->fuse_flags & HTP_ROPE_FUSE_RMS_NORM_MUL) != 0u;
    const bool has_had = (prev_kp->fuse_flags & HTP_ROPE_FUSE_HADAMARD) != 0u;
    if ((has_rms || has_had) && (D & 31) != 0) return false;

    const bool has_ff = (prev_kp->fuse_flags == 0u)
                            ? (prev.inputs.size() >= 3 && prev.inputs[2] != nullptr)
                            : ((prev_kp->fuse_flags & HTP_ROPE_FUSE_HAS_FF) != 0u);
    const uint32_t n_ff = (has_ff && prev.inputs.size() >= 3 && prev.inputs[2])
                              ? (uint32_t) prev.inputs[2]->ne[0] : 0u;

    const uint32_t n_hvx = (std::min)(htp_session_n_hvx(sess), (uint32_t) T);
    if (n_hvx == 0u) return false;

    struct htp_rope_token_blk_vtcm_layout pf_layout;
    if (!htp_rope_token_blk_vtcm_layout_build(
            &pf_layout, (uint32_t) D, (uint32_t) H, (uint32_t) T,
            n_hvx, n_ff, has_rms, /*has_permute_f16=*/true,
            htp_session_vtcm_size(sess))) {
        return false;
    }

    htp_rope_kernel_params new_kp = *prev_kp;
    new_kp.n_hvx       = n_hvx;
    new_kp.vtcm_size   = (uint32_t) pf_layout.total_bytes;
    new_kp.fuse_flags |= HTP_ROPE_FUSE_PERMUTE_F16 | (has_ff ? HTP_ROPE_FUSE_HAS_FF : 0u);

    prev.outputs = { cpy_dst };
    if (cur.node) {
        prev.fused.push_back(cur.node);
    }
    prev.set_kparams(new_kp);
    return true;
}

// Fuse [RMS_NORM_MUL +] ROPE + MUL(post_scale [D, H, 1, 1]) into HTP_OP_ROPE (e.g. DSpine QSA q_scale).
static bool fuse_rope_post_scale(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (prev.opcode != HTP_OP_ROPE || cur.opcode != HTP_OP_MUL || !cur.fused.empty()) return false;
    if (prev.inputs.empty() || !prev.inputs[0] || prev.inputs[0]->type != GGML_TYPE_F32) return false;
    if (prev.outputs.size() != 1 || cur.inputs.size() != 2 || cur.outputs.size() != 1) return false;
    if (prev.inputs.size() + 1u > HTP_OP_MAX_INPUTS) return false;

    const auto * prev_kp = prev.kparams<htp_rope_kernel_params>();
    if ((prev_kp->fuse_flags & (HTP_ROPE_FUSE_SET_ROWS | HTP_ROPE_FUSE_PERMUTE_F16 |
                                HTP_ROPE_FUSE_POST_SCALE | HTP_ROPE_FUSE_HADAMARD)) != 0u) return false;

    const ggml_tensor * rope_out = prev.outputs[0];
    const ggml_tensor * dst      = cur.outputs[0];
    if (!rope_out || !dst || !ggml_hexagon_tensor_is_fuseable(rope_out)) return false;

    const ggml_tensor * weight = nullptr;
    if (cur.inputs[0] == rope_out) {
        weight = cur.inputs[1];
    } else if (cur.inputs[1] == rope_out) {
        weight = cur.inputs[0];
    } else {
        return false;
    }
    if (!weight || rope_out->type != GGML_TYPE_F32 || weight->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_are_same_shape(rope_out, dst) || (rope_out->ne[0] & 31) != 0) return false;
    if (dst->nb[0] != sizeof(float) || dst->nb[1] < (size_t) dst->ne[0] * sizeof(float)) return false;
    if (weight->ne[0] != rope_out->ne[0] || weight->ne[1] != rope_out->ne[1] ||
        weight->ne[2] != 1 || weight->ne[3] != 1 || !ggml_is_contiguous(weight)) {
        return false;
    }

    if (htp_inplace_overlap_unsafe(dst, prev.inputs[0]) || htp_tensors_overlap(dst, weight)) return false;
    for (size_t i = 1; i < prev.inputs.size(); ++i) {
        if (prev.inputs[i] && htp_tensors_overlap(dst, prev.inputs[i])) return false;
    }

    const bool     has_rms = (prev_kp->fuse_flags & HTP_ROPE_FUSE_RMS_NORM_MUL) != 0u;
    const bool     has_ff  = (prev_kp->fuse_flags == 0u)
                                 ? (prev.inputs.size() >= 3 && prev.inputs[2] != nullptr)
                                 : ((prev_kp->fuse_flags & HTP_ROPE_FUSE_HAS_FF) != 0u);
    const uint32_t n_ff    = (has_ff && prev.inputs.size() >= 3 && prev.inputs[2])
                                 ? (uint32_t) prev.inputs[2]->ne[0] : 0u;
    const size_t   ps_bytes = (size_t) rope_out->ne[0] * (size_t) rope_out->ne[1] * sizeof(float);

    struct htp_rope_vtcm_layout layout;
    htp_rope_vtcm_layout_build_ex2(&layout, (uint32_t) rope_out->ne[0], prev_kp->n_hvx, n_ff, has_rms, ps_bytes);
    if (layout.total_bytes > htp_session_vtcm_size(sess)) {
        return false;
    }

    htp_rope_kernel_params new_kp = *prev_kp;
    new_kp.vtcm_size       = (uint32_t) layout.total_bytes;
    new_kp.fuse_flags     |= HTP_ROPE_FUSE_POST_SCALE | (has_ff ? HTP_ROPE_FUSE_HAS_FF : 0u);
    new_kp.post_scale_slot = (uint8_t) prev.inputs.size();

    prev.inputs.push_back(weight);
    prev.outputs = { dst };
    if (cur.node) {
        prev.fused.push_back(cur.node);
    }
    prev.set_kparams(new_kp);
    return true;
}

// Fuse [RMS_NORM_MUL +] ROPE [+ POST_SCALE] + HADAMARD into HTP_OP_ROPE (in-VTCM block FWHT epilogue).
static bool fuse_rope_hadamard(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    GGML_UNUSED(sess);
    if (prev.opcode != HTP_OP_ROPE || cur.opcode != HTP_OP_HADAMARD || !cur.fused.empty()) return false;
    if (prev.outputs.size() != 1 || cur.inputs.size() != 1 || cur.outputs.size() != 1 || !cur.node || !cur.node->src[0]) {
        return false;
    }

    const auto * prev_kp = prev.kparams<htp_rope_kernel_params>();
    if ((prev_kp->fuse_flags & (HTP_ROPE_FUSE_SET_ROWS | HTP_ROPE_FUSE_PERMUTE_F16 | HTP_ROPE_FUSE_HADAMARD)) != 0u) {
        return false;
    }

    const ggml_tensor * rope_out = prev.outputs[0];
    const ggml_tensor * had_in   = cur.inputs[0];
    const ggml_tensor * had_out  = cur.outputs[0];
    if (!rope_out || !had_in || !had_out || !ggml_hexagon_tensor_is_fuseable(rope_out)) return false;

    if (had_in != rope_out) {
        if (had_in->op != GGML_OP_RESHAPE || had_in->view_src != rope_out || had_in->view_offs != 0 ||
            !ggml_hexagon_tensor_is_fuseable(had_in)) {
            return false;
        }
    }
    if (rope_out->type != GGML_TYPE_F32 || had_in->type != GGML_TYPE_F32 || had_out->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(rope_out) || !ggml_is_contiguous(had_in) || !ggml_is_contiguous(had_out)) return false;
    if (ggml_nelements(rope_out) != ggml_nelements(had_out)) return false;

    const uint32_t had_n = (uint32_t) cur.node->src[0]->ne[0];
    if (had_n < 32u || (had_n & (had_n - 1u)) != 0u || (uint32_t) had_in->ne[0] != had_n) return false;
    if ((rope_out->ne[0] & 31) != 0 || (rope_out->ne[0] % (int64_t) had_n) != 0) return false;

    ggml_tensor dst_v = *rope_out;
    dst_v.data      = had_out->data;
    dst_v.buffer    = had_out->buffer;
    dst_v.view_src  = had_out->view_src;
    dst_v.view_offs = had_out->view_offs;
    dst_v.extra     = had_out->extra;

    if (htp_inplace_overlap_unsafe(&dst_v, prev.inputs[0])) return false;
    for (size_t i = 1; i < prev.inputs.size(); ++i) {
        if (prev.inputs[i] && htp_tensors_overlap(&dst_v, prev.inputs[i])) return false;
    }

    const bool has_ff = (prev_kp->fuse_flags == 0u)
                            ? (prev.inputs.size() >= 3 && prev.inputs[2] != nullptr)
                            : ((prev_kp->fuse_flags & HTP_ROPE_FUSE_HAS_FF) != 0u);

    htp_rope_kernel_params new_kp = *prev_kp;
    new_kp.fuse_flags |= HTP_ROPE_FUSE_HADAMARD | (has_ff ? HTP_ROPE_FUSE_HAS_FF : 0u);
    new_kp.hadamard_n  = had_n;

    prev.outputs = { prev.add_dummy(dst_v) };
    prev.fused.push_back(cur.node);
    prev.set_kparams(new_kp);
    return true;
}

// Fuse HADAMARD + [RESHAPE/PERMUTE] + CPY(F32->F16|Q8_0) into a single HTP_OP_CPY with in-VTCM block FWHT.
static bool fuse_hadamard_cpy_f16(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    GGML_UNUSED(sess);
    if (prev.opcode != HTP_OP_HADAMARD || cur.opcode != HTP_OP_CPY) return false;
    if (!prev.node || !htp_is_hadamard(prev.node) || !prev.node->src[0] || !cur.fused.empty()) return false;
    if (prev.inputs.size() != 1 || prev.outputs.size() != 1 || cur.inputs.size() < 1 || cur.outputs.size() != 1) {
        return false;
    }

    const auto * cur_kp = cur.kparams<htp_copy_kernel_params>();
    if (cur_kp->kernel_type != HTP_COPY_KERNEL_SAMESHAPE_CONVERT || cur_kp->u.convert.hadamard_n != 0u) return false;

    const ggml_tensor * had_in  = prev.inputs[0];
    const ggml_tensor * had_out = prev.outputs[0];
    const ggml_tensor * cpy_src = cur.inputs[0];
    const ggml_tensor * cpy_dst = cur.outputs[0];
    if (!had_in || !had_out || !cpy_src || !cpy_dst) return false;
    if (!ggml_hexagon_tensor_is_fuseable(had_out)) return false;
    if (had_in->type != GGML_TYPE_F32 || had_out->type != GGML_TYPE_F32 ||
        cpy_src->type != GGML_TYPE_F32 ||
        (cpy_dst->type != GGML_TYPE_F16 && cpy_dst->type != GGML_TYPE_Q8_0)) {
        return false;
    }
    if (!ggml_is_contiguous(had_in) || !ggml_is_contiguous(had_out)) return false;
    if (ggml_nelements(had_in) != ggml_nelements(cpy_src)) return false;
    if (cpy_src->view_offs != 0 || !htp_same_tensor_data(cpy_src, had_out)) return false;

    const uint32_t had_n = (uint32_t) prev.node->src[0]->ne[0];
    if (had_n < 32u || (had_n & (had_n - 1u)) != 0u || (uint32_t) had_in->ne[0] != had_n) return false;
    if (cpy_src->nb[0] != sizeof(float) || (cpy_src->ne[0] & 31) != 0 || (cpy_src->ne[0] % (int64_t) had_n) != 0) {
        return false;
    }

    const size_t had_bytes = (size_t) had_n * sizeof(float);
    const size_t row_bytes = (size_t) cpy_src->ne[0] * sizeof(float);
    const size_t max_bytes = ggml_nbytes(had_in);
    if (row_bytes > max_bytes) return false;
    size_t footprint = row_bytes;
    for (int d = 1; d < GGML_MAX_DIMS; ++d) {
        if (cpy_src->ne[d] > 1) {
            if (cpy_src->nb[d] % had_bytes != 0) return false;
            const size_t rem = max_bytes - footprint;
            const size_t cnt = (size_t) (cpy_src->ne[d] - 1);
            if (cpy_src->nb[d] > 0 && cnt > rem / cpy_src->nb[d]) return false;
            footprint += cnt * cpy_src->nb[d];
        }
    }

    if (htp_tensors_overlap(cpy_dst, had_in)) return false;

    const ggml_tensor * new_src = had_in;
    if (!ggml_are_same_shape(cpy_src, had_in) || !ggml_are_same_stride(cpy_src, had_in)) {
        ggml_tensor src_v = *cpy_src;
        src_v.data      = had_in->data;
        src_v.buffer    = had_in->buffer;
        src_v.view_src  = had_in->view_src;
        src_v.view_offs = had_in->view_offs;
        src_v.extra     = (void *) (uintptr_t) (ggml_hexagon_tensor_get_flags(had_in) & ~(HTP_TENSOR_FUSEABLE | HTP_TENSOR_HOST_PINNABLE));
        new_src         = prev.add_dummy(src_v);
    }

    htp_copy_kernel_params new_kp = *cur_kp;
    new_kp.u.convert.hadamard_n = had_n;

    const ggml_tensor * had_node = prev.node;
    prev.opcode = HTP_OP_CPY;
    prev.node   = cur.node;
    memcpy(prev.params, cur.params, sizeof(prev.params));
    prev.inputs  = { new_src };
    prev.outputs = { cpy_dst };
    prev.fused.push_back(had_node);
    prev.set_kparams(new_kp);
    return true;
}

bool htp_fusion_try_fuse_wsum_shexp(const struct ggml_hexagon_session * sess, struct htp_opnode & wsum_op, const struct htp_opnode & shexp_op) {
    if (!opt_opfusion || !htp_fusion_enabled(HTP_FUSE_WSUM_SHEXP)) return false;
    if ((wsum_op.node && strstr(wsum_op.node->name, "/q4_nf") != nullptr) ||
        (shexp_op.node && strstr(shexp_op.node->name, "/q4_nf") != nullptr)) return false;

    if (wsum_op.opcode != HTP_OP_ADD || wsum_op.params[15] != HTP_BINARY_VARIANT_WEIGHTED_SUM) return false;
    if (shexp_op.opcode != HTP_OP_ADD || shexp_op.params[15] != HTP_BINARY_VARIANT_MUL_SCALAR_ADD) return false;
    if (wsum_op.inputs.size() != 2 || wsum_op.outputs.size() != 1) return false;
    if (shexp_op.inputs.size() != 3 || shexp_op.outputs.size() != 1) return false;

    const ggml_tensor * experts = wsum_op.inputs[0];
    const ggml_tensor * weights = wsum_op.inputs[1];
    const ggml_tensor * moe_out = wsum_op.outputs[0];

    const ggml_tensor * add_src = shexp_op.inputs[0];
    const ggml_tensor * shexp   = shexp_op.inputs[1];
    const ggml_tensor * s_gate  = shexp_op.inputs[2];
    const ggml_tensor * dst     = shexp_op.outputs[0];

    if (!experts || !weights || !moe_out || !add_src || !shexp || !s_gate || !dst) return false;
    if (!ggml_hexagon_tensor_is_fuseable(moe_out)) return false;
    if (!htp_same_tensor_data(add_src, moe_out)) return false;

    const int64_t D = experts->ne[0];
    const int64_t K = experts->ne[1];
    const int64_t T = experts->ne[2];
    if (D <= 0 || (D & 31) != 0 || K < 2 || K > 16 || T <= 0 || experts->ne[3] != 1) return false;
    if (shexp->ne[0] != D || shexp->ne[1] != T || shexp->ne[2] != 1 || shexp->ne[3] != 1) return false;
    if (s_gate->ne[0] != 1 || s_gate->ne[1] != T || s_gate->ne[2] != 1 || s_gate->ne[3] != 1) return false;
    if (dst->ne[0] != D || dst->ne[1] != T || dst->ne[2] != 1 || dst->ne[3] != 1) return false;

    // Exact in-place dst==shexp is safe (row-by-row); partial overlap with shexp is rejected.
    if (htp_inplace_overlap_unsafe(dst, shexp)) return false;

    const bool ov_experts = htp_tensors_overlap(dst, experts);
    const bool ov_weights = htp_tensors_overlap(dst, weights);
    const bool ov_sgate   = htp_tensors_overlap(dst, s_gate);
    if ((ov_experts || ov_weights || ov_sgate) && htp_session_mdev_count(sess) > 1) return false;

    const uint32_t max_hvx = htp_session_n_hvx(sess);
    const uint32_t n_hvx   = (uint32_t) std::min<int64_t>(max_hvx > 0 ? max_hvx : 1, T);
    const size_t w_vtcm    = ((size_t) K * (size_t) T * sizeof(float) + 255u) & ~255u;
    const size_t sg_vtcm   = ((size_t) T * sizeof(float) + 255u) & ~255u;
    const size_t in_slot   = ((size_t) K * (size_t) D * sizeof(float) + 255u) & ~255u;
    const size_t sh_slot   = ((size_t) D * sizeof(float) + 255u) & ~255u;
    const size_t out_slot  = ((size_t) D * sizeof(float) + 255u) & ~255u;
    size_t saved_vtcm = 0;
    if (ov_experts) {
        const size_t n_ov_max = (size_t) ((T + K - 1) / K) + 2u;
        saved_vtcm = (n_ov_max * (size_t) D * sizeof(float) + 255u) & ~255u;
    }
    const size_t min_vtcm = w_vtcm + sg_vtcm + saved_vtcm + (size_t) n_hvx * 2u * (in_slot + sh_slot + out_slot);
    if (min_vtcm > htp_session_vtcm_size(sess) || min_vtcm > UINT32_MAX) return false;

    htp_binary_kernel_params kp {};
    kp.n_hvx     = n_hvx;
    kp.vtcm_size = (uint32_t) min_vtcm;

    wsum_op.opcode  = HTP_OP_ADD;
    wsum_op.inputs  = { experts, weights, shexp, s_gate };
    wsum_op.outputs = { dst };
    memset(wsum_op.params, 0, sizeof(wsum_op.params));
    wsum_op.params[15] = HTP_BINARY_VARIANT_WEIGHTED_SUM_SHEXP;
    wsum_op.set_kparams(kp);
    if (shexp_op.node) {
        wsum_op.fused.push_back(shexp_op.node);
    }
    for (const auto * f : shexp_op.fused) {
        wsum_op.fused.push_back(f);
    }
    return true;
}

// Fold trailing residual ADD(ffn_out, res_in) into WEIGHTED_SUM_SHEXP as optional src[4]:
//   dst[D, T] = sum_k(experts[D, k, t] * weights[k, t]) + shexp[D, t] * s_gate[t] + res_in[D, t]
// Eliminates 40 residual ADD ops/step on Qwen3.5-MoE with 0 wire ABI change and 0 ULP drift.
static bool fuse_wsum_shexp_add(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (prev.opcode != HTP_OP_ADD || prev.params[15] != HTP_BINARY_VARIANT_WEIGHTED_SUM_SHEXP) return false;
    if (cur.opcode  != HTP_OP_ADD || cur.params[15]  != HTP_BINARY_VARIANT_NONE) return false;
    if (!cur.fused.empty()) return false;
    if (prev.inputs.size() != 4 || prev.outputs.size() != 1) return false;
    if (cur.inputs.size()  != 2 || cur.outputs.size()  != 1) return false;

    const ggml_tensor * res_in = nullptr;
    if (!htp_match_consumer(prev, cur, /*commutative=*/ true, &res_in)) return false;

    const ggml_tensor * wsum_dst = prev.outputs[0];
    const ggml_tensor * prev_in  = (res_in == cur.src1()) ? cur.src0() : cur.src1();
    const ggml_tensor * dst      = cur.outputs[0];
    if (!wsum_dst || !prev_in || !res_in || !dst) return false;

    const ggml_tensor * experts = prev.inputs[0];
    const ggml_tensor * weights = prev.inputs[1];
    const ggml_tensor * shexp   = prev.inputs[2];
    const ggml_tensor * s_gate  = prev.inputs[3];
    if (!experts || !weights || !shexp || !s_gate) return false;

    const int64_t D = experts->ne[0];
    const int64_t K = experts->ne[1];
    const int64_t T = experts->ne[2];
    if (D <= 0 || (D & 31) != 0 || K < 2 || K > 16 || T <= 0 || experts->ne[3] != 1) return false;

    if (res_in->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    if (!ggml_are_same_shape(prev_in, wsum_dst) || !ggml_are_same_stride(prev_in, wsum_dst)) return false;
    if (res_in->ne[0] != D || res_in->ne[1] != T || res_in->ne[2] != 1 || res_in->ne[3] != 1) return false;
    if (dst->ne[0]    != D || dst->ne[1]    != T || dst->ne[2]    != 1 || dst->ne[3]    != 1) return false;
    if (!ggml_is_contiguous(res_in) || !ggml_is_contiguous(dst)) return false;
    if (htp_session_tensor_is_extended(sess, res_in) || htp_session_tensor_is_extended(sess, dst)) return false;

    // Exact in-place dst==shexp or dst==res_in is safe token-by-token; partial overlap is rejected.
    if (htp_inplace_overlap_unsafe(dst, shexp) || htp_inplace_overlap_unsafe(dst, res_in)) return false;

    const bool ov_experts = htp_tensors_overlap(dst, experts);
    const bool ov_weights = htp_tensors_overlap(dst, weights);
    const bool ov_sgate   = htp_tensors_overlap(dst, s_gate);
    if ((ov_experts || ov_weights || ov_sgate) && htp_session_mdev_count(sess) > 1) return false;

    const uint32_t max_hvx = htp_session_n_hvx(sess);
    const uint32_t n_hvx   = (uint32_t) std::min<int64_t>(max_hvx > 0 ? max_hvx : 1, T);
    const size_t w_vtcm    = ((size_t) K * (size_t) T * sizeof(float) + 255u) & ~255u;
    const size_t sg_vtcm   = ((size_t) T * sizeof(float) + 255u) & ~255u;
    const size_t in_slot   = ((size_t) K * (size_t) D * sizeof(float) + 255u) & ~255u;
    const size_t sh_slot   = ((size_t) D * sizeof(float) + 255u) & ~255u;
    const size_t res_slot  = sh_slot;
    const size_t out_slot  = ((size_t) D * sizeof(float) + 255u) & ~255u;
    size_t saved_vtcm = 0;
    if (ov_experts) {
        const size_t n_ov_max = (size_t) ((T + K - 1) / K) + 2u;
        saved_vtcm = (n_ov_max * (size_t) D * sizeof(float) + 255u) & ~255u;
    }
    const size_t min_vtcm = w_vtcm + sg_vtcm + saved_vtcm + (size_t) n_hvx * 2u * (in_slot + sh_slot + res_slot + out_slot);
    if (min_vtcm > htp_session_vtcm_size(sess) || min_vtcm > UINT32_MAX) return false;

    htp_binary_kernel_params kp {};
    kp.n_hvx     = n_hvx;
    kp.vtcm_size = (uint32_t) min_vtcm;

    prev.inputs.push_back(res_in);
    prev.outputs = { dst };
    prev.set_kparams(kp);
    if (cur.node) {
        prev.fused.push_back(cur.node);
    }
    return true;
}

bool htp_fusion_try_fuse_l2_gdn(
        const struct ggml_hexagon_session * sess,
        struct htp_opnode * ops,
        unsigned int n_ops,
        const uint32_t * op_flags,
        unsigned int & rm_idx0,
        unsigned int & rm_idx1) {
    if (!opt_opfusion || !htp_fusion_enabled(HTP_FUSE_L2_NORM_GDN)) return false;
    if (htp_session_mdev_count(sess) > 1) return false;
    if (n_ops < 2) return false;

    htp_opnode & gdn = ops[n_ops - 1];
    if (gdn.opcode != HTP_OP_GATED_DELTA_NET || op_flags[n_ops - 1] != 0) return false;
    if (gdn.node && strstr(gdn.node->name, "/q4_nf") != nullptr) return false;
    if (gdn.inputs.size() < 6 || gdn.inputs.size() > 8 || gdn.outputs.empty()) return false;

    const auto * kp = gdn.kparams<htp_gdn_kernel_params>();
    const bool readonly_query = (kp->flags & HTP_GDN_FLAG_READONLY_QUERY) != 0;
    if (!readonly_query && n_ops < 3) return false;
    const bool supported_kernel = (kp->kernel_type == HTP_GDN_KERNEL_HMX_CHUNKED) ||
                                  (kp->kernel_type == HTP_GDN_KERNEL_HVX_RECURRENT && !kp->kda);
    if (!supported_kernel || kp->S_v != 128 || kp->l2_norm_qk != 0) return false;

    const ggml_tensor * gdn_q = gdn.inputs[0];
    const ggml_tensor * gdn_k = gdn.inputs[1];
    if (!gdn_q || !gdn_k) return false;

    int idx_q = -1;
    int idx_k = -1;
    uint32_t mode_q = HTP_GDN_L2_NORM_NONE;
    uint32_t mode_k = HTP_GDN_L2_NORM_NONE;
    const float inv_sqrt_128 = 1.0f / std::sqrt(128.0f);
    auto match_l2_cand = [&](const htp_opnode & cand, uint32_t & mode_out) -> bool {
        if (cand.params[15] != 0 || cand.inputs.size() != 1 || cand.outputs.size() != 1) return false;
        if (cand.node && strstr(cand.node->name, "/q4_nf") != nullptr) return false;
        if (cand.opcode == HTP_OP_L2_NORM && cand.fused.empty()) {
            mode_out = HTP_GDN_L2_NORM_CLAMP;
            return true;
        }
        // Match Qwen3.5 build_gdn_l2_norm(): RMS_NORM(eps/128) + SCALE(1/sqrt(128))
        // previously fused by fuse_rms_norm_scale into HTP_OP_RMS_NORM with params[1] == 1/sqrt(128).
        if (cand.opcode == HTP_OP_RMS_NORM && cand.fused.size() == 1 &&
            cand.fused[0] != nullptr && cand.fused[0]->op == GGML_OP_SCALE) {
            float eps_rms = 0.0f;
            float scale   = 0.0f;
            memcpy(&eps_rms, &cand.params[0], sizeof(float));
            memcpy(&scale,   &cand.params[1], sizeof(float));
            if (std::isfinite(eps_rms) && eps_rms > 0.0f &&
                std::isfinite(eps_rms * 128.0f) && eps_rms * 128.0f > 0.0f &&
                std::isfinite(scale) && std::fabs(scale - inv_sqrt_128) <= 1e-6f) {
                mode_out = HTP_GDN_L2_NORM_RMS_SCALE;
                return true;
            }
        }
        return false;
    };

    const unsigned int min_scan = n_ops > 12u ? (n_ops - 12u) : 0u;
    for (int j = (int) n_ops - 2; j >= (int) min_scan; --j) {
        if (op_flags[j] != 0) continue;
        const htp_opnode & cand = ops[j];
        uint32_t cand_mode = HTP_GDN_L2_NORM_NONE;
        if (!match_l2_cand(cand, cand_mode)) continue;
        const ggml_tensor * dst = cand.outputs[0];
        if (!dst || !ggml_hexagon_tensor_is_fuseable(dst)) continue;
        if (idx_q < 0 && htp_same_tensor_data(dst, gdn_q)) {
            idx_q  = j;
            mode_q = cand_mode;
            if (readonly_query) {
                idx_k  = j;
                mode_k = cand_mode;
                break;
            }
        } else if (idx_k < 0 && htp_same_tensor_data(dst, gdn_k)) {
            idx_k  = j;
            mode_k = cand_mode;
        }
        if (idx_q >= 0 && idx_k >= 0) break;
    }
    if (idx_q < 0 || idx_k < 0 || (!readonly_query && idx_q == idx_k) || mode_q != mode_k) return false;
    if (ops[idx_q].params[0] != ops[idx_k].params[0]) return false;
    if (mode_q == HTP_GDN_L2_NORM_RMS_SCALE && ops[idx_q].params[1] != ops[idx_k].params[1]) return false;

    const ggml_tensor * q_raw = ops[idx_q].inputs[0];
    const ggml_tensor * k_raw = readonly_query ? gdn_k : ops[idx_k].inputs[0];
    const ggml_tensor * q_dst = ops[idx_q].outputs[0];
    const ggml_tensor * k_dst = readonly_query ? q_dst : ops[idx_k].outputs[0];
    if (!q_raw || !k_raw || !q_dst || !k_dst) return false;

    if (q_raw->type != GGML_TYPE_F32 || (!readonly_query && k_raw->type != GGML_TYPE_F32)) return false;
    if (!ggml_are_same_shape(q_raw, gdn_q) || (!readonly_query && !ggml_are_same_shape(k_raw, gdn_k))) return false;
    if (!ggml_are_same_stride(q_dst, gdn_q) || (!readonly_query && !ggml_are_same_stride(k_dst, gdn_k))) return false;
    if (q_raw->nb[0] != sizeof(float) || (!readonly_query && k_raw->nb[0] != sizeof(float))) return false;
    if (q_raw->nb[1] != 128u * sizeof(float) || (!readonly_query && k_raw->nb[1] != 128u * sizeof(float))) return false;
    if (q_raw->nb[2] >= (1u << 24) || (!readonly_query && k_raw->nb[2] >= (1u << 24))) return false;

    const unsigned int first_rm = (unsigned int) std::min(idx_q, idx_k);
    const unsigned int second_rm = (unsigned int) std::max(idx_q, idx_k);

    for (unsigned int m = first_rm + 1; m < n_ops - 1; ++m) {
        if (m == second_rm) continue;
        for (const auto * in : ops[m].inputs) {
            if (!in) continue;
            if (htp_tensors_overlap(in, q_dst) || (!readonly_query && htp_tensors_overlap(in, k_dst))) return false;
        }
        for (const auto * out : ops[m].outputs) {
            if (!out) continue;
            if (htp_tensors_overlap(out, q_raw) || (!readonly_query && htp_tensors_overlap(out, k_raw)) ||
                htp_tensors_overlap(out, q_dst) || (!readonly_query && htp_tensors_overlap(out, k_dst))) {
                return false;
            }
        }
    }

    for (const auto * out : gdn.outputs) {
        if (!out) continue;
        if (htp_tensors_overlap(out, q_raw) || (!readonly_query && htp_tensors_overlap(out, k_raw))) return false;
    }

    htp_gdn_kernel_params new_kp = *kp;
    new_kp.l2_norm_qk = mode_q;
    float eps_param = 0.0f;
    memcpy(&eps_param, &ops[idx_q].params[0], sizeof(float));
    new_kp.l2_eps = (mode_q == HTP_GDN_L2_NORM_RMS_SCALE) ? (eps_param * 128.0f) : eps_param;

    gdn.inputs[0] = q_raw;
    if (!readonly_query) {
        gdn.inputs[1] = k_raw;
    }
    gdn.set_kparams(new_kp);
    if (ops[idx_q].node) gdn.fused.push_back(ops[idx_q].node);
    for (const auto * f : ops[idx_q].fused) gdn.fused.push_back(f);
    if (!readonly_query) {
        if (ops[idx_k].node) gdn.fused.push_back(ops[idx_k].node);
        for (const auto * f : ops[idx_k].fused) gdn.fused.push_back(f);
    }

    rm_idx0 = first_rm;
    rm_idx1 = second_rm;
    return true;
}

// Fuse non-adjacent CONCAT + CPY(last 3 cols -> conv_state_update) + ... + SSM_CONV(+SILU)
// into a single direct SSM_CONV(+SILU) op with dsts[1] = conv_state_update.
// Matches Qwen3.5 / Sage-A1.5 prefill where CPY(conv_state_last) and SCALE(cache_s) sit
// between CONCAT and SSM_CONV.
bool htp_fusion_try_fuse_concat_cpy_ssm_conv(
        const struct ggml_hexagon_session * sess,
        struct htp_opnode * ops,
        unsigned int n_ops,
        const uint32_t * op_flags,
        unsigned int & rm_idx0,
        unsigned int & rm_idx1) {
    if (!opt_opfusion || !htp_fusion_enabled(HTP_FUSE_CONCAT_SSM_CONV)) return false;
    if (htp_session_mdev_count(sess) > 1) return false;
    if (n_ops < 3) return false;

    htp_opnode & conv = ops[n_ops - 1];
    if (conv.opcode != HTP_OP_SSM_CONV || op_flags[n_ops - 1] != 0) return false;
    if (conv.node && strstr(conv.node->name, "/q4_nf") != nullptr) return false;
    if (conv.inputs.size() != 2 || conv.outputs.size() != 1) return false;

    const auto * sk = conv.kparams<htp_ssm_conv_kernel_params>();
    if (sk->direct != 0 || (sk->flags & HTP_SSM_CONV_FLAG_TREE_VERIFY) != 0 ||
        sk->d_conv != 4 || sk->n_s != 1 || sk->n_t < 16 || (sk->d_inner & 31u) != 0) {
        return false;
    }

    const ggml_tensor * conv_in = conv.inputs[0];
    const ggml_tensor * kernel  = conv.inputs[1];
    const ggml_tensor * dst     = conv.outputs[0];
    if (!conv_in || !kernel || !dst) return false;
    if (kernel->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    if (!ggml_is_contiguous(kernel) || !ggml_is_contiguous(dst)) return false;

    const int64_t C = sk->d_inner;
    const int64_t T = sk->n_t;

    int idx_cat = -1;
    const unsigned int min_scan = n_ops > 8u ? (n_ops - 8u) : 0u;
    for (int j = (int) n_ops - 2; j >= (int) min_scan; --j) {
        const htp_opnode & cand = ops[j];
        if (cand.opcode != HTP_OP_CONCAT || op_flags[j] != 0 || !cand.fused.empty()) continue;
        if (cand.inputs.size() != 2 || cand.outputs.size() != 1) continue;
        if (cand.node && strstr(cand.node->name, "/q4_nf") != nullptr) continue;
        const auto * ck = cand.kparams<htp_concat_kernel_params>();
        if (ck->dim != 0) continue;
        const ggml_tensor * cat_dst = cand.outputs[0];
        if (!cat_dst || !ggml_hexagon_tensor_is_fuseable(cat_dst)) continue;
        if (htp_same_tensor_data(cat_dst, conv_in)) {
            idx_cat = j;
            break;
        }
    }
    if (idx_cat < 0) return false;

    const ggml_tensor * state   = ops[idx_cat].inputs[0];
    const ggml_tensor * x_trans = ops[idx_cat].inputs[1];
    const ggml_tensor * cat_dst = ops[idx_cat].outputs[0];
    if (!state || !x_trans || !cat_dst) return false;
    if (state->type != GGML_TYPE_F32 || x_trans->type != GGML_TYPE_F32) return false;
    if (state->ne[0] != 3 || state->ne[1] != C || state->ne[2] != 1 || state->ne[3] != 1 || !ggml_is_contiguous(state)) {
        return false;
    }
    if (x_trans->ne[0] != T || x_trans->ne[1] != C || x_trans->ne[2] != 1 || x_trans->ne[3] != 1) {
        return false;
    }
    if (x_trans->nb[1] != sizeof(float) || x_trans->nb[0] < (size_t) C * sizeof(float)) {
        return false;
    }

    int idx_cpy = -1;
    for (unsigned int j = (unsigned int) idx_cat + 1; j < n_ops - 1; ++j) {
        const htp_opnode & cand = ops[j];
        if (cand.opcode != HTP_OP_CPY || op_flags[j] != 0 || !cand.fused.empty() || !cand.node || cand.node->op != GGML_OP_CPY) continue;
        if (cand.inputs.size() != 2 || cand.outputs.size() != 1) continue;
        if (strstr(cand.node->name, "/q4_nf") != nullptr) continue;
        const ggml_tensor * cpy_src = cand.inputs[0];
        const ggml_tensor * cpy_dst = cand.outputs[0];
        if (!cpy_src || !cpy_dst) continue;
        if (cpy_src->type != GGML_TYPE_F32 || cpy_dst->type != GGML_TYPE_F32) continue;
        if (cpy_src->ne[0] != 3 || cpy_src->ne[1] != C || cpy_src->ne[2] != 1 || cpy_src->ne[3] != 1) continue;
        if (cpy_src->nb[0] != sizeof(float) || cpy_src->nb[1] != cat_dst->nb[1]) continue;
        if ((uintptr_t) cpy_src->data != (uintptr_t) cat_dst->data + (size_t) T * sizeof(float)) continue;
        if (ggml_nelements(cpy_dst) != 3 * C || !ggml_is_contiguous(cpy_dst)) continue;
        idx_cpy = (int) j;
        break;
    }
    if (idx_cpy < 0) return false;

    const ggml_tensor * cpy_dst = ops[idx_cpy].outputs[0];
    const bool inplace_x = (dst->data == x_trans->data) && (dst->nb[1] == x_trans->nb[0]);
    // In direct==1 mode, op_ssm_conv_f32_direct copies all of src2 (state) into VTCM and flushes
    // dma0 before any HVX worker writes dst or dsts[1], so dst overlapping state is safe.
    if ((!inplace_x && htp_tensors_overlap(dst, x_trans)) ||
        htp_tensors_overlap(dst, kernel) ||
        htp_tensors_overlap(cpy_dst, dst) || htp_tensors_overlap(cpy_dst, x_trans) ||
        htp_tensors_overlap(cpy_dst, kernel)) {
        return false;
    }

    // Verify no intervening op reads/writes cat_dst or cpy_dst, or overwrites our inputs.
    for (unsigned int m = (unsigned int) idx_cat + 1; m < n_ops - 1; ++m) {
        if ((int) m == idx_cpy) continue;
        for (const auto * in : ops[m].inputs) {
            if (!in) continue;
            if (htp_tensors_overlap(in, cat_dst) || htp_tensors_overlap(in, cpy_dst)) return false;
        }
        for (const auto * out : ops[m].outputs) {
            if (!out) continue;
            if (htp_tensors_overlap(out, cat_dst) || htp_tensors_overlap(out, cpy_dst) ||
                htp_tensors_overlap(out, x_trans) || htp_tensors_overlap(out, state) ||
                htp_tensors_overlap(out, kernel)) {
                return false;
            }
        }
    }

    const uint32_t max_hvx = htp_session_n_hvx(sess);
    const uint32_t n_hvx   = (uint32_t) std::min<int64_t>(max_hvx > 0 ? max_hvx : 1, T);
    const size_t w_raw_b   = ((size_t) C * 4 * sizeof(float) + 127u) & ~127u;
    const size_t w_T_b     = ((size_t) 4 * C * sizeof(float) + 127u) & ~127u;
    const size_t st_raw_b  = ((size_t) 3 * C * sizeof(float) + 127u) & ~127u;
    const size_t st_T_b    = ((size_t) 3 * C * sizeof(float) + 127u) & ~127u;
    const size_t row_b     = ((size_t) C * sizeof(float) + 127u) & ~127u;
    const size_t bnd_b     = (n_hvx > 1) ? (size_t) (n_hvx - 1) * 3u * row_b : 0;
    const size_t total_vtcm = (w_raw_b + 128u) + w_T_b + (st_raw_b + 128u) + st_T_b + bnd_b + (size_t) n_hvx * 7u * row_b;
    if (total_vtcm > htp_session_vtcm_size(sess)) {
        return false;
    }

    htp_ssm_conv_kernel_params new_kp = *sk;
    new_kp.n_hvx     = n_hvx;
    new_kp.direct    = 1;
    new_kp.vtcm_size = (uint32_t) total_vtcm;

    conv.inputs  = { x_trans, kernel, state };
    conv.outputs = { dst, cpy_dst };
    conv.set_kparams(new_kp);
    if (ops[idx_cat].node) conv.fused.push_back(ops[idx_cat].node);
    if (ops[idx_cpy].node) conv.fused.push_back(ops[idx_cpy].node);

    rm_idx0 = (unsigned int) idx_cat;
    rm_idx1 = (unsigned int) idx_cpy;
    return true;
}

static bool htp_fusion_try_fuse_conv_snap_tree(
        const struct ggml_hexagon_session * sess,
        struct htp_opnode * ops,
        unsigned int & n_ops,
        const uint32_t * op_flags) {
    if (n_ops < 9) return false;

    const unsigned int max_back = std::min<unsigned int>(n_ops, 27u);
    for (unsigned int back = 9; back <= max_back; back += 3) {
        const unsigned int base = n_ops - back;
        if (ops[base].opcode != HTP_OP_CONCAT || ops[base + 1].opcode != HTP_OP_SSM_CONV) {
            continue;
        }
        const auto * ck = ops[base].kparams<htp_concat_kernel_params>();
        const auto * sk = ops[base + 1].kparams<htp_ssm_conv_kernel_params>();
        if ((sk->flags & HTP_SSM_CONV_FLAG_TREE_VERIFY) == 0) {
            continue;
        }
        if (ck->dim != 0 || sk->direct != 0 || sk->d_conv != 4 || sk->n_s != 1 || (sk->d_inner & 31u) != 0) {
            return false;
        }
        const uint32_t T = sk->n_t;
        if (T < 2 || T > 8 || back != 3u + 3u * T) {
            return false;
        }

        for (unsigned int k = base; k < n_ops; ++k) {
            if (op_flags[k] != 0) return false;
            if (ops[k].node && strstr(ops[k].node->name, "/q4_nf") != nullptr) return false;
        }

        if (ops[base].inputs.size() != 2 || ops[base].outputs.size() != 1 ||
            ops[base + 1].inputs.size() != 2 || ops[base + 1].outputs.size() != 1) {
            return false;
        }

        const ggml_tensor * state      = ops[base].inputs[0];
        const ggml_tensor * x_trans    = ops[base].inputs[1];
        const ggml_tensor * conv_input = ops[base].dst();
        const ggml_tensor * kernel     = ops[base + 1].inputs[1];
        const ggml_tensor * conv_dst   = ops[base + 1].dst();
        if (!state || !x_trans || !conv_input || !kernel || !conv_dst) return false;
        if (ops[base + 1].inputs[0] != conv_input) return false;
        if (!ggml_hexagon_tensor_is_fuseable(conv_input)) return false;

        const int64_t C = sk->d_inner;
        if (state->type != GGML_TYPE_F32 || x_trans->type != GGML_TYPE_F32 ||
            conv_input->type != GGML_TYPE_F32 || kernel->type != GGML_TYPE_F32 ||
            conv_dst->type != GGML_TYPE_F32) {
            return false;
        }
        if (state->ne[0] != 3 || state->ne[1] != C || state->ne[2] != 1 || state->ne[3] != 1 ||
            !ggml_is_contiguous(state)) {
            return false;
        }
        if (x_trans->ne[0] != (int64_t) T || x_trans->ne[1] != C || x_trans->ne[2] != 1 || x_trans->ne[3] != 1 ||
            x_trans->nb[1] != sizeof(float) || x_trans->nb[0] < (size_t) C * sizeof(float)) {
            return false;
        }
        if (!ggml_is_contiguous(kernel) || !ggml_is_contiguous(conv_dst)) {
            return false;
        }
        if (conv_dst->ne[0] != C || conv_dst->ne[1] != (int64_t) T || conv_dst->ne[2] != 1 || conv_dst->ne[3] != 1) {
            return false;
        }

        // ops[base + 2]: tokens_all = CONT(TRANSPOSE(conv_input)) -> [C, 3 + T, 1, 1]
        const htp_opnode & tr_cont_op = ops[base + 2u];
        if (tr_cont_op.opcode != HTP_OP_CPY || !tr_cont_op.node || tr_cont_op.node->op != GGML_OP_CONT ||
            tr_cont_op.inputs.size() != 1 || tr_cont_op.outputs.size() != 1) {
            return false;
        }
        const ggml_tensor * tr_in      = tr_cont_op.src0();
        const ggml_tensor * tokens_all = tr_cont_op.dst();
        if (!tr_in || !tokens_all || tr_in->op != GGML_OP_TRANSPOSE || tr_in->view_src != conv_input ||
            tr_in->view_offs != 0 || tokens_all->type != GGML_TYPE_F32 || !ggml_is_contiguous(tokens_all) ||
            !ggml_hexagon_tensor_is_fuseable(tokens_all) ||
            tokens_all->ne[0] != C || tokens_all->ne[1] != (int64_t) (3u + T) ||
            tokens_all->ne[2] != 1 || tokens_all->ne[3] != 1) {
            return false;
        }

        const ggml_tensor * snap_dst0 = nullptr;
        const ggml_tensor * idx_base  = nullptr;
        size_t snap_stride = 0;
        const size_t st_bytes = (size_t) 3 * (size_t) C * sizeof(float);
        for (uint32_t t = 0; t < T; ++t) {
            const htp_opnode & gr_op   = ops[base + 3u + 3u * t + 0u];
            const htp_opnode & cont_op = ops[base + 3u + 3u * t + 1u];
            const htp_opnode & cpy_op  = ops[base + 3u + 3u * t + 2u];
            if (gr_op.opcode   != HTP_OP_GET_ROWS || !gr_op.node   || gr_op.node->op   != GGML_OP_GET_ROWS) return false;
            if (cont_op.opcode != HTP_OP_CPY      || !cont_op.node || cont_op.node->op != GGML_OP_CONT)     return false;
            if (cpy_op.opcode  != HTP_OP_CPY      || !cpy_op.node  || cpy_op.node->op  != GGML_OP_CPY)      return false;
            if (gr_op.inputs.size() != 2 || gr_op.outputs.size() != 1 ||
                cont_op.inputs.size() != 1 || cont_op.outputs.size() != 1 ||
                cpy_op.inputs.size() != 2 || cpy_op.outputs.size() != 1) {
                return false;
            }

            if (gr_op.inputs[0] != tokens_all) return false;
            const ggml_tensor * sidx      = gr_op.inputs[1];
            const ggml_tensor * snap_rows = gr_op.dst();
            if (!sidx || !snap_rows || sidx->type != GGML_TYPE_I32 || !ggml_is_contiguous(sidx) ||
                sidx->ne[0] != 3 || sidx->ne[1] != 1 || sidx->ne[2] != 1 || sidx->ne[3] != 1) {
                return false;
            }
            if (sidx->op != GGML_OP_VIEW || !sidx->view_src ||
                strncmp(sidx->view_src->name, "conv_tree_snap_idx", 18) != 0 ||
                sidx->view_src->type != GGML_TYPE_I32 || sidx->view_src->ne[0] != (int64_t) (3u * T) ||
                sidx->view_offs != (size_t) (t * 3u) * sizeof(int32_t)) {
                return false;
            }
            if (t == 0) {
                idx_base = sidx->view_src;
            } else if (sidx->view_src != idx_base) {
                return false;
            }
            if (snap_rows->type != GGML_TYPE_F32 || !ggml_is_contiguous(snap_rows) ||
                !ggml_hexagon_tensor_is_fuseable(snap_rows) ||
                snap_rows->ne[0] != C || snap_rows->ne[1] != 3 || snap_rows->ne[2] != 1 || snap_rows->ne[3] != 1) {
                return false;
            }

            const ggml_tensor * tr_snap = cont_op.src0();
            const ggml_tensor * snap_t  = cont_op.dst();
            if (!tr_snap || !snap_t || tr_snap->op != GGML_OP_TRANSPOSE || tr_snap->view_src != snap_rows ||
                tr_snap->view_offs != 0 || snap_t->type != GGML_TYPE_F32 || !ggml_is_contiguous(snap_t) ||
                !ggml_hexagon_tensor_is_fuseable(snap_t) ||
                snap_t->ne[0] != 3 || snap_t->ne[1] != C || snap_t->ne[2] != 1 || snap_t->ne[3] != 1) {
                return false;
            }

            const ggml_tensor * cpy_src = cpy_op.src0();
            const ggml_tensor * cpy_dst = cpy_op.dst();
            if (!cpy_src || !cpy_dst || !htp_same_tensor_data(cpy_src, snap_t) ||
                cpy_src->type != GGML_TYPE_F32 || cpy_dst->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(cpy_dst) || (size_t) ggml_nelements(cpy_dst) != (size_t) 3u * (size_t) C) {
                return false;
            }

            if (t == 0) {
                snap_dst0 = cpy_dst;
            } else {
                const uint8_t * base_ptr = (const uint8_t *) snap_dst0->data;
                const uint8_t * cur_ptr  = (const uint8_t *) cpy_dst->data;
                if (cur_ptr <= base_ptr) return false;
                if (t == 1) {
                    snap_stride = (size_t) (cur_ptr - base_ptr);
                    if (snap_stride < st_bytes || snap_stride > 0xffffffffu) return false;
                } else {
                    if ((size_t) (cur_ptr - base_ptr) != (size_t) t * snap_stride) return false;
                }
            }
        }

        const bool snap_inplace_x = (conv_dst->data == x_trans->data) && (conv_dst->nb[1] == x_trans->nb[0]);
        if ((!snap_inplace_x && htp_tensors_overlap(conv_dst, x_trans)) || htp_tensors_overlap(conv_dst, kernel) ||
            htp_tensors_overlap(conv_dst, state)) {
            return false;
        }
        const uintptr_t snap_lo = (uintptr_t) snap_dst0->data;
        const uintptr_t snap_hi = snap_lo + (size_t) (T - 1u) * snap_stride + st_bytes;
        auto range_overlaps = [&](const ggml_tensor * t_chk) {
            const uintptr_t t_lo = (uintptr_t) t_chk->data;
            const uintptr_t t_hi = t_lo + ggml_nbytes(t_chk);
            return snap_lo < t_hi && t_lo < snap_hi;
        };
        if (range_overlaps(conv_dst) || range_overlaps(x_trans) || range_overlaps(kernel)) {
            return false;
        }

        const uint32_t max_hvx   = htp_session_n_hvx(sess);
        const uint32_t n_hvx     = (uint32_t) std::min<int64_t>(max_hvx > 0 ? max_hvx : 1, C / 32);
        const uint32_t c_per_hvx = (uint32_t) ((((size_t) C + n_hvx - 1u) / n_hvx + 31u) & ~31u);
        const size_t w_raw_b    = (((size_t) c_per_hvx * 4u * sizeof(float) + 127u) & ~127u) + 128u;
        const size_t w_T_b      = ((size_t) 4u * c_per_hvx * sizeof(float) + 127u) & ~127u;
        const size_t st_raw_b   = (((size_t) c_per_hvx * 3u * sizeof(float) + 127u) & ~127u) + 128u;
        const size_t seq_row_b  = ((size_t) c_per_hvx * sizeof(float) + 127u) & ~127u;
        const size_t seq_T_b    = (size_t) (3u + T) * seq_row_b;
        const size_t dst_b      = (size_t) T * seq_row_b;
        const size_t snap_b     = ((size_t) c_per_hvx * 3u * sizeof(float) + 127u) & ~127u;
        const size_t total_vtcm = (size_t) n_hvx * (w_raw_b + w_T_b + st_raw_b + seq_T_b + dst_b + 2u * snap_b);
        if (total_vtcm > htp_session_vtcm_size(sess)) {
            return false;
        }

        htp_ssm_conv_kernel_params new_kp = *sk;
        new_kp.n_hvx       = n_hvx;
        new_kp.direct      = 2u;
        new_kp.snap_slots  = T;
        new_kp.snap_stride = (uint32_t) snap_stride;
        new_kp.vtcm_size   = (uint32_t) total_vtcm;

        ops[base].opcode  = HTP_OP_SSM_CONV;
        ops[base].inputs  = { x_trans, kernel, state };
        ops[base].outputs = { conv_dst, snap_dst0 };
        memset(ops[base].params, 0, sizeof(ops[base].params));
        ops[base].set_kparams(new_kp);
        for (unsigned int k = base + 1; k < n_ops; ++k) {
            if (ops[k].node && ops[base].fused.size() < HTP_OP_MAX_FUSED) {
                ops[base].fused.push_back(ops[k].node);
            }
            for (const auto * f : ops[k].fused) {
                if (ops[base].fused.size() < HTP_OP_MAX_FUSED) {
                    ops[base].fused.push_back(f);
                }
            }
        }
        n_ops = base + 1;
        return true;
    }

    return false;
}

bool htp_fusion_try_fuse_conv_snap(const struct ggml_hexagon_session * sess, struct htp_opnode * ops, unsigned int & n_ops, const uint32_t * op_flags) {
    if (!opt_opfusion || !htp_fusion_enabled(HTP_FUSE_CONCAT_SSM_CONV)) return false;
    if (htp_session_mdev_count(sess) > 1) return false;
    if (n_ops < 6) return false;

    if (htp_fusion_try_fuse_conv_snap_tree(sess, ops, n_ops, op_flags)) {
        return true;
    }

    const unsigned int max_back = std::min<unsigned int>(n_ops, 34u);
    for (unsigned int back = 6; back <= max_back; back += 2) {
        const unsigned int base = n_ops - back;
        if (ops[base].opcode != HTP_OP_CONCAT || ops[base + 1].opcode != HTP_OP_SSM_CONV) {
            continue;
        }
        const auto * ck = ops[base].kparams<htp_concat_kernel_params>();
        const auto * sk = ops[base + 1].kparams<htp_ssm_conv_kernel_params>();
        if (ck->dim != 0 || sk->direct != 0 || (sk->flags & HTP_SSM_CONV_FLAG_TREE_VERIFY) != 0 ||
            sk->d_conv != 4 || sk->n_s != 1 || (sk->d_inner & 31u) != 0) {
            return false;
        }
        const uint32_t T = sk->n_t;
        if (T < 2 || T > 15 || back != 2u + 2u * T) {
            return false;
        }

        for (unsigned int k = base; k < n_ops; ++k) {
            if (op_flags[k] != 0) return false;
            if (ops[k].node && strstr(ops[k].node->name, "/q4_nf") != nullptr) return false;
        }

        if (ops[base].inputs.size() != 2 || ops[base].outputs.size() != 1 ||
            ops[base + 1].inputs.size() != 2 || ops[base + 1].outputs.size() != 1) {
            return false;
        }

        const ggml_tensor * state      = ops[base].inputs[0];
        const ggml_tensor * x_trans    = ops[base].inputs[1];
        const ggml_tensor * conv_input = ops[base].dst();
        const ggml_tensor * kernel     = ops[base + 1].inputs[1];
        const ggml_tensor * conv_dst   = ops[base + 1].dst();
        if (!state || !x_trans || !conv_input || !kernel || !conv_dst) return false;
        if (ops[base + 1].inputs[0] != conv_input) return false;
        if (!ggml_hexagon_tensor_is_fuseable(conv_input)) return false;

        const int64_t C = sk->d_inner;
        if (state->type != GGML_TYPE_F32 || x_trans->type != GGML_TYPE_F32 ||
            conv_input->type != GGML_TYPE_F32 || kernel->type != GGML_TYPE_F32 ||
            conv_dst->type != GGML_TYPE_F32) {
            return false;
        }
        if (state->ne[0] != 3 || state->ne[1] != C || state->ne[2] != 1 || state->ne[3] != 1 ||
            !ggml_is_contiguous(state)) {
            return false;
        }
        if (x_trans->ne[0] != (int64_t) T || x_trans->ne[1] != C || x_trans->ne[2] != 1 || x_trans->ne[3] != 1 ||
            x_trans->nb[1] != sizeof(float) || x_trans->nb[0] < (size_t) C * sizeof(float)) {
            return false;
        }
        if (!ggml_is_contiguous(kernel) || !ggml_is_contiguous(conv_dst)) {
            return false;
        }
        if (conv_dst->ne[0] != C || conv_dst->ne[1] != (int64_t) T || conv_dst->ne[2] != 1 || conv_dst->ne[3] != 1) {
            return false;
        }

        const ggml_tensor * snap_dst0 = nullptr;
        size_t snap_stride = 0;
        const size_t st_bytes = (size_t) 3 * (size_t) C * sizeof(float);
        for (uint32_t s = 0; s < T; ++s) {
            const htp_opnode & cont_op = ops[base + 2u + 2u * s];
            const htp_opnode & cpy_op  = ops[base + 3u + 2u * s];
            if (cont_op.opcode != HTP_OP_CPY || !cont_op.node || cont_op.node->op != GGML_OP_CONT) return false;
            if (cpy_op.opcode  != HTP_OP_CPY || !cpy_op.node  || cpy_op.node->op  != GGML_OP_CPY)  return false;
            if (cont_op.inputs.size() != 1 || cont_op.outputs.size() != 1 ||
                cpy_op.inputs.size()  != 2 || cpy_op.outputs.size()  != 1) return false;

            const ggml_tensor * cont_src = cont_op.src0();
            const ggml_tensor * tmp      = cont_op.dst();
            const ggml_tensor * cpy_dst  = cpy_op.dst();
            if (!cont_src || !tmp || !cpy_dst || cpy_op.src0() != tmp) return false;
            if (cont_src->type != GGML_TYPE_F32 || cpy_dst->type != GGML_TYPE_F32) return false;
            if (cont_src->ne[0] != 3 || cont_src->ne[1] != C || cont_src->ne[2] != 1 || cont_src->ne[3] != 1) return false;
            if (cont_src->nb[0] != sizeof(float) || cont_src->nb[1] != conv_input->nb[1]) return false;
            const uint8_t * expected_src = (const uint8_t *) conv_input->data + (size_t) (T - s) * sizeof(float);
            if ((const uint8_t *) cont_src->data != expected_src) return false;
            if (!ggml_is_contiguous(cpy_dst) || (size_t) ggml_nelements(cpy_dst) != (size_t) 3 * (size_t) C) return false;

            if (s == 0) {
                snap_dst0 = cpy_dst;
            } else {
                const uint8_t * base_ptr = (const uint8_t *) snap_dst0->data;
                const uint8_t * cur_ptr  = (const uint8_t *) cpy_dst->data;
                if (cur_ptr <= base_ptr) return false;
                if (s == 1) {
                    snap_stride = (size_t) (cur_ptr - base_ptr);
                    if (snap_stride < st_bytes || snap_stride > 0xffffffffu) return false;
                } else {
                    if ((size_t) (cur_ptr - base_ptr) != (size_t) s * snap_stride) return false;
                }
            }
        }

        const bool snap_inplace_x = (conv_dst->data == x_trans->data) && (conv_dst->nb[1] == x_trans->nb[0]);
        if ((!snap_inplace_x && htp_tensors_overlap(conv_dst, x_trans)) || htp_tensors_overlap(conv_dst, kernel) ||
            htp_tensors_overlap(conv_dst, state)) {
            return false;
        }
        // Check snap_dst range does not overlap conv_dst, x_trans, or kernel
        const uintptr_t snap_lo = (uintptr_t) snap_dst0->data;
        const uintptr_t snap_hi = snap_lo + (size_t) (T - 1u) * snap_stride + st_bytes;
        auto range_overlaps = [&](const ggml_tensor * t) {
            const uintptr_t t_lo = (uintptr_t) t->data;
            const uintptr_t t_hi = t_lo + ggml_nbytes(t);
            return snap_lo < t_hi && t_lo < snap_hi;
        };
        if (range_overlaps(conv_dst) || range_overlaps(x_trans) || range_overlaps(kernel)) {
            return false;
        }

        const uint32_t max_hvx   = htp_session_n_hvx(sess);
        const uint32_t n_hvx     = (uint32_t) std::min<int64_t>(max_hvx > 0 ? max_hvx : 1, C / 32);
        const uint32_t c_per_hvx = (uint32_t) ((((size_t) C + n_hvx - 1u) / n_hvx + 31u) & ~31u);
        const size_t w_raw_b    = (((size_t) c_per_hvx * 4u * sizeof(float) + 127u) & ~127u) + 128u;
        const size_t w_T_b      = ((size_t) 4u * c_per_hvx * sizeof(float) + 127u) & ~127u;
        const size_t st_raw_b   = (((size_t) c_per_hvx * 3u * sizeof(float) + 127u) & ~127u) + 128u;
        const size_t seq_row_b  = ((size_t) c_per_hvx * sizeof(float) + 127u) & ~127u;
        const size_t seq_T_b    = (size_t) (3u + T) * seq_row_b;
        const size_t dst_b      = (size_t) T * seq_row_b;
        const size_t snap_b     = ((size_t) c_per_hvx * 3u * sizeof(float) + 127u) & ~127u;
        const size_t total_vtcm = (size_t) n_hvx * (w_raw_b + w_T_b + st_raw_b + seq_T_b + dst_b + 2u * snap_b);
        if (total_vtcm > htp_session_vtcm_size(sess)) {
            return false;
        }

        htp_ssm_conv_kernel_params new_kp = *sk;
        new_kp.n_hvx       = n_hvx;
        new_kp.direct      = 2u;
        new_kp.snap_slots  = T;
        new_kp.snap_stride = (uint32_t) snap_stride;
        new_kp.vtcm_size   = (uint32_t) total_vtcm;

        ops[base].opcode  = HTP_OP_SSM_CONV;
        ops[base].inputs  = { x_trans, kernel, state };
        ops[base].outputs = { conv_dst, snap_dst0 };
        memset(ops[base].params, 0, sizeof(ops[base].params));
        ops[base].set_kparams(new_kp);
        for (unsigned int k = base + 1; k < n_ops; ++k) {
            if (ops[k].node) {
                ops[base].fused.push_back(ops[k].node);
            }
            for (const auto * f : ops[k].fused) {
                ops[base].fused.push_back(f);
            }
        }
        n_ops = base + 1;
        return true;
    }

    return false;
}

bool htp_fusion_try_fuse_dflash2_conv(const struct ggml_hexagon_session * sess, struct htp_opnode * ops, unsigned int & n_ops, const uint32_t * op_flags) {
    if (!opt_opfusion || !htp_fusion_enabled(HTP_FUSE_DFLASH2_CONV)) return false;
    if (htp_session_mdev_count(sess) > 1) return false;
    if (n_ops < 7) return false;

    const htp_opnode & last_op = ops[n_ops - 1];
    if (last_op.opcode != HTP_OP_ADD || last_op.params[15] != HTP_BINARY_VARIANT_NONE ||
        last_op.outputs.size() != 1) {
        return false;
    }

    bool fused_add_nx = false;
    unsigned int tap_base = 0;
    if (last_op.inputs.size() == 3) {
        fused_add_nx = true;
        tap_base = n_ops - 6;
    } else if (last_op.inputs.size() == 2) {
        if (n_ops < 8) return false;
        tap_base = n_ops - 7;
    } else {
        return false;
    }

    const htp_opnode & op_fill   = ops[tap_base + 0];
    const htp_opnode & op_concat = ops[tap_base + 1];
    const htp_opnode & op_m_base = ops[tap_base + 2];
    const htp_opnode & op_cont   = ops[tap_base + 3];
    const htp_opnode & op_m_dyn  = ops[tap_base + 4];

    if (op_fill.opcode != HTP_OP_FILL || !op_fill.node || op_fill.node->op != GGML_OP_FILL ||
        op_fill.outputs.size() != 1) {
        return false;
    }
    float fill_val = 1.0f;
    memcpy(&fill_val, &op_fill.params[0], sizeof(float));
    if (fill_val != 0.0f) {
        return false;
    }

    const ggml_tensor * zeros = op_fill.dst();
    if (!zeros || zeros->type != GGML_TYPE_F32 || !ggml_is_contiguous(zeros) ||
        zeros->ne[3] != 1 || !ggml_hexagon_tensor_is_fuseable(zeros)) {
        return false;
    }

    const int64_t H        = zeros->ne[0];
    const int64_t tap      = zeros->ne[1];
    const int64_t n_blocks = zeros->ne[2];
    if (H <= 0 || (H & 31) != 0 || tap < 1 || tap >= HTP_DFLASH2_CONV_MAX_KERNEL || n_blocks < 1) {
        return false;
    }

    if (op_concat.opcode != HTP_OP_CONCAT || !op_concat.node || op_concat.node->op != GGML_OP_CONCAT ||
        op_concat.params[0] != 1 || op_concat.inputs.size() != 2 || op_concat.outputs.size() != 1) {
        return false;
    }
    if (!htp_same_tensor_data(op_concat.inputs[0], zeros)) {
        return false;
    }
    const ggml_tensor * prev_view = op_concat.inputs[1];
    const ggml_tensor * val_t     = op_concat.dst();
    if (!prev_view || !val_t || prev_view->type != GGML_TYPE_F32 || val_t->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(val_t) || !ggml_hexagon_tensor_is_fuseable(val_t)) {
        return false;
    }
    const int64_t block_size = val_t->ne[1];
    if (val_t->ne[0] != H || block_size <= tap || val_t->ne[2] != n_blocks || val_t->ne[3] != 1) {
        return false;
    }
    if (prev_view->ne[0] != H || prev_view->ne[1] != block_size - tap ||
        prev_view->ne[2] != n_blocks || prev_view->ne[3] != 1 ||
        prev_view->nb[0] != sizeof(float) || prev_view->nb[1] != (size_t) H * sizeof(float) ||
        (n_blocks > 1 && prev_view->nb[2] != (size_t) block_size * (size_t) H * sizeof(float))) {
        return false;
    }
    const int64_t T = block_size * n_blocks;

    if (op_m_base.opcode != HTP_OP_MUL || op_m_base.params[15] != HTP_BINARY_VARIANT_NONE ||
        op_m_base.inputs.size() != 2 || op_m_base.outputs.size() != 1) {
        return false;
    }
    const ggml_tensor * v3d_a    = op_m_base.inputs[0];
    const ggml_tensor * base_tap = op_m_base.inputs[1];
    const ggml_tensor * m_base   = op_m_base.dst();
    if (!v3d_a || !base_tap || !m_base ||
        v3d_a->type != GGML_TYPE_F32 || base_tap->type != GGML_TYPE_F32 || m_base->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(v3d_a) || !ggml_is_contiguous(base_tap) || !ggml_is_contiguous(m_base) ||
        !ggml_hexagon_tensor_is_fuseable(m_base) ||
        (ggml_hexagon_tensor_get_flags(base_tap) & HTP_TENSOR_TILED) != 0) {
        return false;
    }
    const int64_t group_size = v3d_a->ne[0];
    const int64_t n_groups   = v3d_a->ne[1];
    if (group_size <= 0 || n_groups <= 0 || group_size * n_groups != H ||
        v3d_a->ne[2] != T || v3d_a->ne[3] != 1 || v3d_a->data != val_t->data ||
        base_tap->ne[0] != group_size || base_tap->ne[1] != n_groups ||
        base_tap->ne[2] != 1 || base_tap->ne[3] != 1 ||
        m_base->ne[0] != group_size || m_base->ne[1] != n_groups ||
        m_base->ne[2] != T || m_base->ne[3] != 1) {
        return false;
    }

    if (op_cont.opcode != HTP_OP_CPY || !op_cont.node || op_cont.node->op != GGML_OP_CONT ||
        op_cont.inputs.size() != 1 || op_cont.outputs.size() != 1) {
        return false;
    }
    const ggml_tensor * c_src = op_cont.inputs[0];
    const ggml_tensor * c_dst = op_cont.dst();
    if (!c_src || !c_dst || c_src->type != GGML_TYPE_F32 || c_dst->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(c_dst) || !ggml_hexagon_tensor_is_fuseable(c_dst) ||
        c_src->ne[0] != n_groups || c_src->ne[1] != T || c_src->ne[2] != 1 || c_src->ne[3] != 1 ||
        c_src->nb[0] != sizeof(float) ||
        c_dst->ne[0] != n_groups || c_dst->ne[1] != T || c_dst->ne[2] != 1 || c_dst->ne[3] != 1) {
        return false;
    }
    const size_t dyn_tok_stride = c_src->nb[1];
    if (dyn_tok_stride < (size_t) (tap + 1) * (size_t) n_groups * sizeof(float)) {
        return false;
    }

    if (op_m_dyn.opcode != HTP_OP_MUL || op_m_dyn.params[15] != HTP_BINARY_VARIANT_NONE ||
        op_m_dyn.inputs.size() != 2 || op_m_dyn.outputs.size() != 1) {
        return false;
    }
    const ggml_tensor * v3d_b     = op_m_dyn.inputs[0];
    const ggml_tensor * coeff_tap = op_m_dyn.inputs[1];
    const ggml_tensor * m_dyn     = op_m_dyn.dst();
    if (!v3d_b || !coeff_tap || !m_dyn ||
        v3d_b->type != GGML_TYPE_F32 || coeff_tap->type != GGML_TYPE_F32 || m_dyn->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(v3d_b) || !ggml_is_contiguous(coeff_tap) || !ggml_is_contiguous(m_dyn) ||
        !ggml_hexagon_tensor_is_fuseable(m_dyn) ||
        v3d_b->ne[0] != group_size || v3d_b->ne[1] != n_groups || v3d_b->ne[2] != T || v3d_b->ne[3] != 1 ||
        v3d_b->data != val_t->data ||
        coeff_tap->ne[0] != 1 || coeff_tap->ne[1] != n_groups || coeff_tap->ne[2] != T || coeff_tap->ne[3] != 1 ||
        coeff_tap->data != c_dst->data ||
        m_dyn->ne[0] != group_size || m_dyn->ne[1] != n_groups || m_dyn->ne[2] != T || m_dyn->ne[3] != 1) {
        return false;
    }

    const ggml_tensor * prev_acc = nullptr;
    const ggml_tensor * out_t    = last_op.dst();
    if (!out_t || out_t->type != GGML_TYPE_F32 || !ggml_is_contiguous(out_t) ||
        out_t->ne[0] != group_size || out_t->ne[1] != n_groups || out_t->ne[2] != T || out_t->ne[3] != 1) {
        return false;
    }

    if (fused_add_nx) {
        const ggml_tensor * i0 = last_op.inputs[0];
        const ggml_tensor * i1 = last_op.inputs[1];
        const ggml_tensor * i2 = last_op.inputs[2];
        if ((htp_same_tensor_data(i0, m_base) && htp_same_tensor_data(i1, m_dyn)) ||
            (htp_same_tensor_data(i0, m_dyn)  && htp_same_tensor_data(i1, m_base))) {
            prev_acc = i2;
        } else if ((htp_same_tensor_data(i0, m_base) && htp_same_tensor_data(i2, m_dyn)) ||
                   (htp_same_tensor_data(i0, m_dyn)  && htp_same_tensor_data(i2, m_base))) {
            prev_acc = i1;
        } else if ((htp_same_tensor_data(i1, m_base) && htp_same_tensor_data(i2, m_dyn)) ||
                   (htp_same_tensor_data(i1, m_dyn)  && htp_same_tensor_data(i2, m_base))) {
            prev_acc = i0;
        } else {
            return false;
        }
    } else {
        const htp_opnode & op_add1 = ops[tap_base + 5];
        if (op_add1.opcode != HTP_OP_ADD || op_add1.params[15] != HTP_BINARY_VARIANT_NONE ||
            op_add1.inputs.size() != 2 || op_add1.outputs.size() != 1) {
            return false;
        }
        const bool add1_ok =
            (htp_same_tensor_data(op_add1.inputs[0], m_base) && htp_same_tensor_data(op_add1.inputs[1], m_dyn)) ||
            (htp_same_tensor_data(op_add1.inputs[0], m_dyn)  && htp_same_tensor_data(op_add1.inputs[1], m_base));
        if (!add1_ok) {
            return false;
        }
        const ggml_tensor * term_t = op_add1.dst();
        if (!term_t || !ggml_hexagon_tensor_is_fuseable(term_t)) {
            return false;
        }
        if (htp_same_tensor_data(last_op.inputs[0], term_t)) {
            prev_acc = last_op.inputs[1];
        } else if (htp_same_tensor_data(last_op.inputs[1], term_t)) {
            prev_acc = last_op.inputs[0];
        } else {
            return false;
        }
    }
    if (!prev_acc || !ggml_hexagon_tensor_is_fuseable(prev_acc)) {
        return false;
    }

    const uint32_t new_K = (uint32_t) (tap + 1);
    const uint32_t max_hvx = htp_session_n_hvx(sess);
    const uint32_t n_hvx   = (uint32_t) std::min<int64_t>(max_hvx > 0 ? max_hvx : 1, T);

    struct htp_dflash2_conv_vtcm_layout L;
    htp_dflash2_conv_vtcm_layout_build(&L, (uint32_t) H, (uint32_t) n_groups, new_K, (uint32_t) T);
    if (L.total_bytes == 0 || L.total_bytes > htp_session_vtcm_size(sess)) {
        return false;
    }

    auto make_base_dummy = [&](const ggml_tensor * base0) {
        ggml_tensor t = *base0;
        t.ne[0] = H;
        t.ne[1] = new_K;
        t.ne[2] = 1;
        t.ne[3] = 1;
        t.nb[0] = sizeof(float);
        t.nb[1] = (size_t) H * sizeof(float);
        t.nb[2] = t.nb[1] * (size_t) new_K;
        t.nb[3] = t.nb[2];
        t.extra = (void *) (uintptr_t) (ggml_hexagon_tensor_get_flags(base0) & ~HTP_TENSOR_FUSEABLE);
        return t;
    };

    auto make_dyn_dummy = [&](const ggml_tensor * dyn0) {
        ggml_tensor t = *dyn0;
        t.ne[0] = n_groups;
        t.ne[1] = new_K;
        t.ne[2] = T;
        t.ne[3] = 1;
        t.nb[0] = sizeof(float);
        t.nb[1] = (size_t) n_groups * sizeof(float);
        t.nb[2] = dyn_tok_stride;
        t.nb[3] = dyn_tok_stride * (size_t) T;
        t.extra = (void *) (uintptr_t) (ggml_hexagon_tensor_get_flags(dyn0) & ~HTP_TENSOR_FUSEABLE);
        return t;
    };

    if (tap == 1) {
        if (tap_base < 4) return false;
        const unsigned int base = tap_base - 4;
        for (unsigned int k = base; k < n_ops; ++k) {
            if (op_flags[k] != 0) return false;
            if (ops[k].node && strstr(ops[k].node->name, "/q4_nf") != nullptr) return false;
        }

        const htp_opnode & op0_m_base = ops[base + 0];
        const htp_opnode & op0_cont   = ops[base + 1];
        const htp_opnode & op0_m_dyn  = ops[base + 2];
        const htp_opnode & op0_add    = ops[base + 3];

        if (op0_m_base.opcode != HTP_OP_MUL || op0_m_base.params[15] != HTP_BINARY_VARIANT_NONE ||
            op0_m_base.inputs.size() != 2 || op0_m_base.outputs.size() != 1) {
            return false;
        }
        const ggml_tensor * h3d_a     = op0_m_base.inputs[0];
        const ggml_tensor * base_tap0 = op0_m_base.inputs[1];
        const ggml_tensor * m0_base   = op0_m_base.dst();
        if (!h3d_a || !base_tap0 || !m0_base ||
            h3d_a->type != GGML_TYPE_F32 || base_tap0->type != GGML_TYPE_F32 || m0_base->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(h3d_a) || !ggml_is_contiguous(base_tap0) || !ggml_is_contiguous(m0_base) ||
            !ggml_hexagon_tensor_is_fuseable(m0_base) ||
            (ggml_hexagon_tensor_get_flags(base_tap0) & HTP_TENSOR_TILED) != 0 ||
            h3d_a->ne[0] != group_size || h3d_a->ne[1] != n_groups || h3d_a->ne[2] != T || h3d_a->ne[3] != 1 ||
            h3d_a->data != prev_view->data || h3d_a->buffer != prev_view->buffer ||
            base_tap0->ne[0] != group_size || base_tap0->ne[1] != n_groups ||
            base_tap0->ne[2] != 1 || base_tap0->ne[3] != 1 ||
            base_tap0->buffer != base_tap->buffer ||
            (const uint8_t *) base_tap->data != (const uint8_t *) base_tap0->data + (size_t) H * sizeof(float)) {
            return false;
        }

        if (op0_cont.opcode != HTP_OP_CPY || !op0_cont.node || op0_cont.node->op != GGML_OP_CONT ||
            op0_cont.inputs.size() != 1 || op0_cont.outputs.size() != 1) {
            return false;
        }
        const ggml_tensor * c0_src = op0_cont.inputs[0];
        const ggml_tensor * c0_dst = op0_cont.dst();
        if (!c0_src || !c0_dst || c0_src->type != GGML_TYPE_F32 || c0_dst->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(c0_dst) || !ggml_hexagon_tensor_is_fuseable(c0_dst) ||
            c0_src->ne[0] != n_groups || c0_src->ne[1] != T || c0_src->ne[2] != 1 || c0_src->ne[3] != 1 ||
            c0_src->nb[0] != sizeof(float) || c0_src->nb[1] != dyn_tok_stride ||
            c0_src->buffer != c_src->buffer ||
            (const uint8_t *) c_src->data != (const uint8_t *) c0_src->data + (size_t) n_groups * sizeof(float)) {
            return false;
        }

        if (op0_m_dyn.opcode != HTP_OP_MUL || op0_m_dyn.params[15] != HTP_BINARY_VARIANT_NONE ||
            op0_m_dyn.inputs.size() != 2 || op0_m_dyn.outputs.size() != 1) {
            return false;
        }
        const ggml_tensor * h3d_b      = op0_m_dyn.inputs[0];
        const ggml_tensor * coeff_tap0 = op0_m_dyn.inputs[1];
        const ggml_tensor * m0_dyn     = op0_m_dyn.dst();
        if (!h3d_b || !coeff_tap0 || !m0_dyn ||
            h3d_b->type != GGML_TYPE_F32 || coeff_tap0->type != GGML_TYPE_F32 || m0_dyn->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(h3d_b) || !ggml_is_contiguous(coeff_tap0) || !ggml_is_contiguous(m0_dyn) ||
            !ggml_hexagon_tensor_is_fuseable(m0_dyn) ||
            h3d_b->ne[0] != group_size || h3d_b->ne[1] != n_groups || h3d_b->ne[2] != T || h3d_b->ne[3] != 1 ||
            h3d_b->data != h3d_a->data ||
            coeff_tap0->ne[0] != 1 || coeff_tap0->ne[1] != n_groups || coeff_tap0->ne[2] != T || coeff_tap0->ne[3] != 1 ||
            coeff_tap0->data != c0_dst->data) {
            return false;
        }

        if (op0_add.opcode != HTP_OP_ADD || op0_add.params[15] != HTP_BINARY_VARIANT_NONE ||
            op0_add.inputs.size() != 2 || op0_add.outputs.size() != 1 ||
            !htp_same_tensor_data(op0_add.dst(), prev_acc)) {
            return false;
        }
        const bool add0_ok =
            (htp_same_tensor_data(op0_add.inputs[0], m0_base) && htp_same_tensor_data(op0_add.inputs[1], m0_dyn)) ||
            (htp_same_tensor_data(op0_add.inputs[0], m0_dyn)  && htp_same_tensor_data(op0_add.inputs[1], m0_base));
        if (!add0_ok) {
            return false;
        }

        ggml_tensor hidden_dummy = *h3d_a;
        hidden_dummy.ne[0] = H;
        hidden_dummy.ne[1] = T;
        hidden_dummy.ne[2] = 1;
        hidden_dummy.ne[3] = 1;
        hidden_dummy.nb[0] = sizeof(float);
        hidden_dummy.nb[1] = (size_t) H * sizeof(float);
        hidden_dummy.nb[2] = hidden_dummy.nb[1] * (size_t) T;
        hidden_dummy.nb[3] = hidden_dummy.nb[2];
        hidden_dummy.extra = (void *) (uintptr_t) (ggml_hexagon_tensor_get_flags(h3d_a) & ~HTP_TENSOR_FUSEABLE);

        ggml_tensor base_dummy = make_base_dummy(base_tap0);
        ggml_tensor dyn_dummy  = make_dyn_dummy(c0_src);

        if (htp_tensors_overlap(out_t, &base_dummy) || htp_tensors_overlap(out_t, &dyn_dummy) ||
            (htp_tensors_overlap(out_t, &hidden_dummy) && out_t->data != hidden_dummy.data)) {
            return false;
        }

        const ggml_tensor * hidden_ptr = ops[base].add_dummy(hidden_dummy);
        const ggml_tensor * base_ptr   = ops[base].add_dummy(base_dummy);
        const ggml_tensor * dyn_ptr    = ops[base].add_dummy(dyn_dummy);

        struct htp_binary_kernel_params kp;
        memset(&kp, 0, sizeof(kp));
        kp.n_hvx     = n_hvx;
        kp.vtcm_size = (uint32_t) L.total_bytes;

        ops[base].opcode  = HTP_OP_ADD;
        ops[base].inputs  = { hidden_ptr, base_ptr, dyn_ptr };
        ops[base].outputs = { out_t };
        memset(ops[base].params, 0, sizeof(ops[base].params));
        ops[base].params[0]  = (int32_t) group_size;
        ops[base].params[1]  = (int32_t) n_groups;
        ops[base].params[2]  = (int32_t) new_K;
        ops[base].params[3]  = (int32_t) block_size;
        ops[base].params[4]  = (int32_t) n_blocks;
        ops[base].params[15] = HTP_BINARY_VARIANT_DFLASH2_CONV;
        ops[base].set_kparams(kp);

        for (unsigned int k = base + 1; k < n_ops; ++k) {
            if (ops[k].node && ops[base].fused.size() < HTP_OP_MAX_FUSED) {
                ops[base].fused.push_back(ops[k].node);
            }
            for (const auto * f : ops[k].fused) {
                if (ops[base].fused.size() < HTP_OP_MAX_FUSED) {
                    ops[base].fused.push_back(f);
                }
            }
        }
        n_ops = base + 1;
        return true;
    }

    // Inductive step: extend an existing DFLASH2_CONV(K = tap) to K = tap + 1.
    if (tap_base < 1) return false;
    const unsigned int base = tap_base - 1;
    for (unsigned int k = base; k < n_ops; ++k) {
        if (op_flags[k] != 0) return false;
        if (ops[k].node && strstr(ops[k].node->name, "/q4_nf") != nullptr) return false;
    }

    if (ops[base].opcode != HTP_OP_ADD || ops[base].params[15] != HTP_BINARY_VARIANT_DFLASH2_CONV ||
        ops[base].inputs.size() != 3 || ops[base].outputs.size() != 1 ||
        !htp_same_tensor_data(ops[base].outputs[0], prev_acc)) {
        return false;
    }
    if (ops[base].params[0] != (int32_t) group_size ||
        ops[base].params[1] != (int32_t) n_groups ||
        ops[base].params[2] != (int32_t) tap ||
        ops[base].params[3] != (int32_t) block_size ||
        ops[base].params[4] != (int32_t) n_blocks) {
        return false;
    }

    const ggml_tensor * prev_hidden = ops[base].inputs[0];
    const ggml_tensor * prev_base   = ops[base].inputs[1];
    const ggml_tensor * prev_dyn    = ops[base].inputs[2];
    if (!prev_hidden || !prev_base || !prev_dyn ||
        prev_hidden->data != prev_view->data || prev_hidden->buffer != prev_view->buffer ||
        prev_base->buffer != base_tap->buffer ||
        (const uint8_t *) base_tap->data != (const uint8_t *) prev_base->data + (size_t) tap * (size_t) H * sizeof(float) ||
        prev_dyn->buffer != c_src->buffer || prev_dyn->nb[2] != dyn_tok_stride ||
        (const uint8_t *) c_src->data != (const uint8_t *) prev_dyn->data + (size_t) tap * (size_t) n_groups * sizeof(float)) {
        return false;
    }

    ggml_tensor base_dummy = make_base_dummy(prev_base);
    ggml_tensor dyn_dummy  = make_dyn_dummy(prev_dyn);
    if (htp_tensors_overlap(out_t, &base_dummy) || htp_tensors_overlap(out_t, &dyn_dummy) ||
        (htp_tensors_overlap(out_t, prev_hidden) && out_t->data != prev_hidden->data)) {
        return false;
    }

    const ggml_tensor * base_ptr = ops[base].add_dummy(base_dummy);
    const ggml_tensor * dyn_ptr  = ops[base].add_dummy(dyn_dummy);

    struct htp_binary_kernel_params kp;
    memset(&kp, 0, sizeof(kp));
    kp.n_hvx     = n_hvx;
    kp.vtcm_size = (uint32_t) L.total_bytes;

    ops[base].inputs[1]  = base_ptr;
    ops[base].inputs[2]  = dyn_ptr;
    ops[base].outputs[0] = out_t;
    ops[base].params[2]  = (int32_t) new_K;
    ops[base].set_kparams(kp);

    for (unsigned int k = base + 1; k < n_ops; ++k) {
        if (ops[k].node && ops[base].fused.size() < HTP_OP_MAX_FUSED) {
            ops[base].fused.push_back(ops[k].node);
        }
        for (const auto * f : ops[k].fused) {
            if (ops[base].fused.size() < HTP_OP_MAX_FUSED) {
                ops[base].fused.push_back(f);
            }
        }
    }
    n_ops = base + 1;
    return true;
}

static bool fuse_dflash2_conv_add(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (htp_session_mdev_count(sess) > 1) return false;
    if (prev.opcode != HTP_OP_ADD || prev.params[15] != HTP_BINARY_VARIANT_DFLASH2_CONV ||
        prev.inputs.size() != 3 || prev.outputs.size() != 1) {
        return false;
    }
    if (cur.opcode != HTP_OP_ADD || cur.params[15] != HTP_BINARY_VARIANT_NONE ||
        cur.inputs.size() != 2 || cur.outputs.size() != 1) {
        return false;
    }

    const ggml_tensor * conv_out = prev.dst();
    const ggml_tensor * cur_dst  = cur.dst();
    if (!conv_out || !cur_dst || !ggml_hexagon_tensor_is_fuseable(conv_out)) {
        return false;
    }

    const ggml_tensor * in0 = cur.inputs[0];
    const ggml_tensor * in1 = cur.inputs[1];
    if (!in0 || !in1) return false;

    const ggml_tensor * conv_in = nullptr;
    const ggml_tensor * res_t   = nullptr;
    if (htp_same_tensor_data(in0, conv_out) && !htp_same_tensor_data(in1, conv_out)) {
        conv_in = in0;
        res_t   = in1;
    } else if (htp_same_tensor_data(in1, conv_out) && !htp_same_tensor_data(in0, conv_out)) {
        conv_in = in1;
        res_t   = in0;
    } else {
        return false;
    }

    // If ADD consumes a view/reshape of conv_out, verify the view itself is single-use and non-output.
    if (conv_in != conv_out && !ggml_hexagon_tensor_is_fuseable(conv_in)) {
        return false;
    }

    const ggml_tensor * x_t    = prev.inputs[0];
    const ggml_tensor * base_t = prev.inputs[1];
    const ggml_tensor * dyn_t  = prev.inputs[2];
    if (!x_t || !base_t || !dyn_t) return false;

    const uint32_t H        = (uint32_t) x_t->ne[0];
    const uint32_t T        = (uint32_t) x_t->ne[1];
    const uint32_t n_groups = (uint32_t) prev.params[1];
    const uint32_t K        = (uint32_t) prev.params[2];
    const int64_t  n_elems  = (int64_t) H * (int64_t) T;

    if (res_t->type != GGML_TYPE_F32 || cur_dst->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(res_t) || !ggml_is_contiguous(cur_dst) ||
        (ggml_hexagon_tensor_get_flags(res_t) & HTP_TENSOR_TILED) != 0 ||
        ggml_nelements(res_t) != n_elems || ggml_nelements(cur_dst) != n_elems) {
        return false;
    }
    if (htp_tensors_overlap(cur_dst, base_t) || htp_tensors_overlap(cur_dst, dyn_t) ||
        (htp_tensors_overlap(cur_dst, x_t) && cur_dst->data != x_t->data) ||
        (htp_tensors_overlap(cur_dst, res_t) && cur_dst->data != res_t->data)) {
        return false;
    }

    struct htp_dflash2_conv_vtcm_layout L;
    htp_dflash2_conv_add_vtcm_layout_build(&L, H, n_groups, K, T);
    if (L.total_bytes == 0 || L.total_bytes > htp_session_vtcm_size(sess)) {
        return false;
    }

    const uint32_t max_hvx = htp_session_n_hvx(sess);
    const uint32_t n_hvx   = (uint32_t) std::min<int64_t>(max_hvx > 0 ? max_hvx : 1, (int64_t) T);
    struct htp_binary_kernel_params kp;
    memset(&kp, 0, sizeof(kp));
    kp.n_hvx     = n_hvx;
    kp.vtcm_size = (uint32_t) L.total_bytes;

    prev.inputs.push_back(res_t);
    prev.outputs    = cur.outputs;
    prev.params[15] = HTP_BINARY_VARIANT_DFLASH2_CONV_ADD;
    prev.set_kparams(kp);
    if (cur.node && prev.fused.size() < HTP_OP_MAX_FUSED) {
        prev.fused.push_back(cur.node);
    }
    for (const auto * f : cur.fused) {
        if (prev.fused.size() < HTP_OP_MAX_FUSED) {
            prev.fused.push_back(f);
        }
    }
    return true;
}

static bool fuse_dsv4_hc_post_rms_norm(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (prev.opcode != HTP_OP_DSV4_HC_POST || cur.opcode != HTP_OP_RMS_NORM) return false;
    if (htp_session_mdev_count(sess) > 1) return false;
    if (prev.inputs.size() != 3 || prev.outputs.size() != 1) return false;

    const auto * pk = prev.kparams<htp_dsv4_hc_post_kernel_params>();
    if (pk->kernel_type != HTP_DSV4_HC_POST_KERNEL_IDENTITY || pk->has_comb) return false;
    if (pk->n_chunks == 0 || pk->n_chunks > 64) return false;

    const ggml_tensor * hc_out   = prev.dst();
    const ggml_tensor * rms_src  = cur.node ? cur.node->src[0] : cur.src0();
    const ggml_tensor * rms_dst  = cur.node ? cur.node : cur.dst();
    if (!hc_out || !rms_src || !rms_dst) return false;
    if (!htp_same_tensor_data(rms_src, hc_out)) return false;
    if (hc_out->type != GGML_TYPE_F32 || rms_dst->type != GGML_TYPE_F32) return false;
    if (!ggml_are_same_shape(hc_out, rms_src) || !ggml_are_same_shape(hc_out, rms_dst)) return false;
    if (!ggml_is_contiguous(hc_out) || !ggml_is_contiguous(rms_dst)) return false;

    if (htp_tensors_overlap(rms_dst, hc_out) ||
        htp_inplace_overlap_unsafe(rms_dst, prev.inputs[1])) {
        return false;
    }

    const uint32_t n_tokens   = (uint32_t) prev.inputs[0]->ne[1];
    if (n_tokens == 0) return false;
    const uint32_t max_hvx    = htp_session_n_hvx(sess);
    const uint32_t n_hvx      = std::min<uint32_t>(max_hvx > 0 ? max_hvx : 1, n_tokens);
    const uint32_t row_stride = pk->n_chunks * 128u;
    const uint32_t post_vtcm  = (n_tokens * 16u + 127u) & ~127u;
    const uint32_t buf_size   = HTP_DSV4_HC_POST_RMS_ROWS * row_stride;
    const uint32_t x_ov_vtcm  = htp_tensors_overlap(rms_dst, prev.inputs[0])
                                ? (((n_tokens + 3u) / 4u + 2u) * row_stride) : 0u;
    const uint32_t vtcm_need  = post_vtcm + 4u * row_stride + 2u * buf_size * n_hvx + x_ov_vtcm;
    if (vtcm_need > htp_session_vtcm_size(sess)) return false;

    float eps = 0.0f;
    memcpy(&eps, &cur.params[0], sizeof(float));

    htp_dsv4_hc_post_kernel_params new_kp = *pk;
    new_kp.kernel_type      = HTP_DSV4_HC_POST_KERNEL_IDENTITY_RMS;
    new_kp.n_hvx            = n_hvx;
    new_kp.total_jobs       = n_tokens;
    new_kp.jobs_per_hvx     = (n_tokens + n_hvx - 1u) / n_hvx;
    new_kp.dma_block_chunks = pk->n_chunks;
    new_kp.dma_row_stride   = row_stride;
    new_kp.dma_buffer_size  = buf_size;
    new_kp.vtcm_size        = vtcm_need;
    new_kp.rms_eps          = eps;
    new_kp.div_n_hvx        = init_fastdiv_values(n_hvx);

    prev.outputs.push_back(rms_dst);
    prev.fused.push_back(cur.node);
    prev.set_kparams(new_kp);
    return true;
}

static bool fuse_dsv4_hc_post_rms_norm_mul(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    GGML_UNUSED(sess);
    if (prev.opcode != HTP_OP_DSV4_HC_POST || cur.opcode != HTP_OP_MUL) return false;
    if (prev.inputs.size() != 3 || prev.outputs.size() != 2) return false;

    auto * pk = prev.kparams<htp_dsv4_hc_post_kernel_params>();
    if (pk->kernel_type != HTP_DSV4_HC_POST_KERNEL_IDENTITY_RMS) return false;

    const ggml_tensor * hc_out  = prev.outputs[0];
    const ggml_tensor * rms_out = prev.outputs[1];
    if (!hc_out || !rms_out || !ggml_hexagon_tensor_is_fuseable(rms_out)) return false;

    const ggml_tensor * m_src0 = cur.node ? cur.node->src[0] : cur.src0();
    const ggml_tensor * m_src1 = cur.node ? cur.node->src[1] : cur.src1();
    const ggml_tensor * m_dst  = cur.node ? cur.node : cur.dst();
    if (!m_src0 || !m_src1 || !m_dst) return false;

    const ggml_tensor * gamma = nullptr;
    if (htp_same_tensor_data(m_src0, rms_out)) {
        gamma = m_src1;
    } else if (htp_same_tensor_data(m_src1, rms_out)) {
        gamma = m_src0;
    } else {
        return false;
    }

    if (gamma->type != GGML_TYPE_F32 || m_dst->type != GGML_TYPE_F32) return false;
    if (!ggml_are_same_shape(rms_out, m_dst) || !ggml_is_contiguous(m_dst)) return false;
    if (gamma->ne[0] != hc_out->ne[0] || gamma->ne[1] != 4 ||
        (gamma->ne[2] != 1 && gamma->nb[2] != 0) ||
        (gamma->ne[3] != 1 && gamma->nb[3] != 0) ||
        gamma->nb[0] != sizeof(float) || gamma->nb[1] != (size_t) hc_out->ne[0] * sizeof(float)) {
        return false;
    }

    if (htp_tensors_overlap(m_dst, hc_out) ||
        htp_inplace_overlap_unsafe(m_dst, prev.inputs[1]) ||
        htp_tensors_overlap(m_dst, gamma)) {
        return false;
    }
    if (htp_tensors_overlap(m_dst, prev.inputs[0])) {
        const uint32_t n_tokens   = (uint32_t) prev.inputs[0]->ne[1];
        const uint32_t row_stride = pk->dma_row_stride;
        const uint32_t post_vtcm  = (n_tokens * 16u + 127u) & ~127u;
        const uint32_t x_ov_vtcm  = ((n_tokens + 3u) / 4u + 2u) * row_stride;
        const uint32_t vtcm_need  = post_vtcm + 4u * row_stride + 2u * pk->dma_buffer_size * pk->n_hvx + x_ov_vtcm;
        if (vtcm_need > htp_session_vtcm_size(sess)) return false;
        pk->vtcm_size = vtcm_need;
    }

    pk->kernel_type = HTP_DSV4_HC_POST_KERNEL_IDENTITY_RMS_MUL;
    prev.inputs.push_back(gamma);
    prev.outputs[1] = m_dst;
    prev.fused.push_back(cur.node);
    return true;
}

static bool fuse_mul_mat_dsv4_hc_pre(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (prev.opcode != HTP_OP_MUL_MAT || cur.opcode != HTP_OP_DSV4_HC_PRE) return false;
    if (prev.params[15] != HTP_MM_VARIANT_NONE || !prev.fused.empty()) return false;
    if (htp_session_mdev_count(sess) > 1) return false;
    if (prev.inputs.size() != 2 || prev.outputs.size() != 1) return false;
    if (cur.inputs.size() != 2 || cur.outputs.size() != 1) return false;

    const auto * pk = prev.kparams<htp_mm_kernel_params>();
    const auto * ck = cur.kparams<htp_dsv4_hc_pre_kernel_params>();
    const bool is_hmx = (pk->kernel_type == HTP_MM_KERNEL_HMX_2D && pk->n_hmx && pk->tile_size > 0);
    const bool is_hvx = (!pk->n_hmx &&
                         (pk->kernel_type == HTP_MM_KERNEL_HVX_QUANT_BLOCK ||
                          pk->kernel_type == HTP_MM_KERNEL_HVX_QUANT_ROW) &&
                         pk->tile_size > 0);
    if (!is_hmx && !is_hvx) return false;
    if (ck->kernel_type != HTP_DSV4_HC_PRE_KERNEL_GATED) return false;

    const ggml_tensor * weight = prev.inputs[0];
    const ggml_tensor * act    = prev.inputs[1];
    const ggml_tensor * g_mm   = prev.outputs[0];
    const ggml_tensor * hc_x   = cur.inputs[0];
    const ggml_tensor * hc_g   = cur.inputs[1];
    const ggml_tensor * hc_dst = cur.outputs[0];

    if (!weight || !act || !g_mm || !hc_x || !hc_g || !hc_dst) return false;
    if (!ggml_hexagon_tensor_is_fuseable(g_mm)) return false;
    if (!ggml_is_contiguous(hc_g)) return false;
    if (hc_g != g_mm &&
        !(hc_g->view_src == g_mm && hc_g->view_offs == 0 && ggml_hexagon_tensor_is_fuseable(hc_g))) {
        return false;
    }

    // Exact hc_{attn,ffn}_up + DSV4_HC_PRE gated shape: W=[256, 8192] tiled quant, act=[256, M] f32, x=[2048, 4, M] f32 -> dst=[2048, M] f32
    if (weight->ne[0] != 256 || weight->ne[1] != 8192 || weight->ne[2] != 1 || weight->ne[3] != 1) return false;
    if (ggml_hexagon_tensor_is_q3k_compact(weight)) return false;
    switch (weight->type) {
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ2_NL:
        case GGML_TYPE_IQ3_NL:
        case GGML_TYPE_IQ2_NL_G16:
        case GGML_TYPE_IQ3_NL_G16:
        case GGML_TYPE_IQ5_NL_G16:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
            break;
        default:
            return false;
    }
    if (pk->aligned_tile_size <= 0) return false;
    if (act->type != GGML_TYPE_F32 || act->ne[0] != 256 || act->ne[2] != 1 || act->ne[3] != 1) return false;
    const int64_t nt = act->ne[1];
    if (nt < 1) return false;
    if (is_hvx && nt > 4) return false;
    if (hc_x->type != GGML_TYPE_F32 || hc_x->ne[0] != 2048 || hc_x->ne[1] != 4 || hc_x->ne[2] != nt || hc_x->ne[3] != 1) return false;
    if (hc_dst->type != GGML_TYPE_F32 || hc_dst->ne[0] != 2048 || hc_dst->ne[1] != nt || hc_dst->ne[2] != 1 || hc_dst->ne[3] != 1) return false;
    if (!ggml_is_contiguous(act) || !ggml_is_contiguous(hc_x) || !ggml_is_contiguous(hc_dst) || !ggml_is_contiguous(g_mm)) return false;

    if (htp_tensors_overlap(hc_dst, hc_x) || htp_tensors_overlap(hc_dst, act) || htp_tensors_overlap(hc_dst, weight)) {
        return false;
    }

    const uint32_t max_hvx = htp_session_n_hvx(sess);
    const uint32_t n_hvx   = std::min<uint32_t>(max_hvx > 0 ? max_hvx : 1u, 8u);
    const size_t vtcm_cap  = htp_session_vtcm_size(sess);

    htp_mm_kernel_params new_kp = *pk;

    if (is_hvx) {
        // HVX fused M=1..4 decode path: double-buffer 4 stream tiles per column block (8 tiles)
        // with fallback to 4 tiles if VTCM is tight. Eliminates intermediate g DDR round-trip.
        uint32_t chosen_prefetch = 0;
        size_t   chosen_vtcm     = 0;
        const uint32_t pf_order[2] = { 8u, 4u };
        for (uint32_t pf : pf_order) {
            struct htp_mm_hc_pre_hvx_layout L;
            htp_mm_hc_pre_hvx_layout_build(&L, (int) weight->type, (uint32_t) nt, n_hvx, pf);
            if (L.total_bytes <= vtcm_cap) {
                chosen_prefetch = pf;
                chosen_vtcm     = L.total_bytes;
                break;
            }
        }
        if (chosen_prefetch == 0) return false;

        new_kp.kernel_type = HTP_MM_KERNEL_HVX_2D_HC_PRE;
        new_kp.n_hmx       = 0;
        new_kp.n_hvx       = (uint8_t) n_hvx;
        new_kp.n_prefetch  = (uint8_t) chosen_prefetch;
        new_kp.m_chunk     = 0;
        new_kp.n_chunk     = 2048;
        new_kp.vtcm_size   = (int32_t) chosen_vtcm;
    } else if (nt <= 32) {
        // Streaming single-pass HMX path for M <= 32: double-buffers 1-stream (2048 cols) or
        // half-stream (1024 cols) FP16 weights so peak VTCM fits 4 MiB v73/v75/v79 devices
        // while preserving full VTCM pinning headroom on 8/12 MiB v81/v85.
        const uint32_t tile_k         = htp_tensor_get_tile_k((int) weight->type);
        const uint32_t n_weight_tiles = 256u / tile_k;
        const uint32_t cc_order[2]    = { 2048u, 1024u };
        uint32_t chosen_cc   = 0;
        size_t   chosen_vtcm = 0;
        for (uint32_t cc : cc_order) {
            struct htp_mm_hc_pre_hmx_sp_layout L;
            htp_mm_hc_pre_hmx_sp_layout_build(&L, (uint32_t) nt, cc, n_weight_tiles, (uint32_t) pk->aligned_tile_size);
            if (L.total_bytes <= vtcm_cap) {
                chosen_cc   = cc;
                chosen_vtcm = L.total_bytes;
                break;
            }
        }
        if (chosen_cc == 0) return false;

        new_kp.kernel_type     = HTP_MM_KERNEL_HMX_2D_HC_PRE;
        new_kp.n_hvx           = (uint8_t) n_hvx;
        new_kp.n_act_hvx       = (uint8_t) n_hvx;
        new_kp.m_chunk         = HTP_MM_HMX_TILE_N_ROWS;
        new_kp.n_chunk         = (int32_t) chosen_cc;
        new_kp.vtcm_size       = (int32_t) chosen_vtcm;
        new_kp.div_n_act_hvx   = init_fastdiv_values(n_hvx);
        new_kp.div_ne00_padded = init_fastdiv_values(256);
    } else {
        // Prefill (M > 32): choose m_chunk in {64, 128} that fits in VTCM and covers raw 1-stream weight DMA in out_bytes.
        const size_t raw_stream_bytes = 64u * 8u * (size_t) pk->aligned_tile_size;
        const int32_t mc_order[2] = { nt <= 64 ? 64 : 128, nt <= 64 ? 128 : 64 };
        int32_t chosen_mc = 0;
        size_t  chosen_vtcm = 0;
        for (int32_t mc : mc_order) {
            const size_t out_bytes = (size_t) mc * 2048u * sizeof(uint16_t);
            if (out_bytes < raw_stream_bytes) continue;
            const size_t vtcm_need =
                2048u +                                                // scales
                4u * 2048u * 256u * sizeof(uint16_t) +                 // 4 MB FP16 weights
                2u * (size_t) mc * 256u * sizeof(uint16_t) +           // double-buffered act[0..1] FP16
                2u * out_bytes +                                       // out[0..1] FP16
                (size_t) mc * 2048u * sizeof(float) +                  // acc FP32
                2u * (size_t) n_hvx * 2u * 2u * 2048u * sizeof(float); // x_dma + d_dma
            if (vtcm_need <= vtcm_cap) {
                chosen_mc   = mc;
                chosen_vtcm = vtcm_need;
                break;
            }
        }
        if (chosen_mc == 0) return false;

        new_kp.kernel_type     = HTP_MM_KERNEL_HMX_2D_HC_PRE;
        new_kp.n_hvx           = (uint8_t) n_hvx;
        new_kp.n_act_hvx       = (uint8_t) n_hvx;
        new_kp.m_chunk         = chosen_mc;
        new_kp.n_chunk         = 2048;
        new_kp.vtcm_size       = (int32_t) chosen_vtcm;
        new_kp.div_n_act_hvx   = init_fastdiv_values(n_hvx);
        new_kp.div_ne00_padded = init_fastdiv_values(256);
    }

    prev.inputs.push_back(hc_x);
    prev.outputs[0] = hc_dst;
    prev.params[0]  = cur.params[0]; // scale
    prev.fused.push_back(cur.node);
    prev.set_kparams(new_kp);
    return true;
}

static bool fuse_mul_scalar_add(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (prev.opcode != HTP_OP_MUL || cur.opcode != HTP_OP_ADD) return false;
    if (prev.params[15] != HTP_BINARY_VARIANT_NONE || cur.params[15] != HTP_BINARY_VARIANT_NONE) return false;
    if (prev.inputs.size() != 2 || prev.outputs.size() != 1 || cur.inputs.size() != 2 || cur.outputs.size() != 1) return false;

    const ggml_tensor * add_src = nullptr;
    if (!htp_match_consumer(prev, cur, /*commutative=*/ true, &add_src)) return false;
    if (!add_src) return false;

    const ggml_tensor * vec_in    = prev.inputs[0];
    const ggml_tensor * scalar_in = prev.inputs[1];
    const ggml_tensor * dst       = cur.outputs[0];
    if (!vec_in || !scalar_in || !dst) return false;

    if (vec_in->ne[0] == 1 && scalar_in->ne[0] > 1) {
        std::swap(vec_in, scalar_in);
    }
    if (add_src->type != GGML_TYPE_F32 || vec_in->type != GGML_TYPE_F32 ||
        scalar_in->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }

    const int64_t D = vec_in->ne[0];
    const int64_t T = vec_in->ne[1];
    if (D <= 0 || (D & 31) != 0 || T <= 0 || vec_in->ne[2] != 1 || vec_in->ne[3] != 1) return false;
    if (scalar_in->ne[0] != 1 || scalar_in->ne[1] != T || scalar_in->ne[2] != 1 || scalar_in->ne[3] != 1) return false;
    if (add_src->ne[0] != D || add_src->ne[1] != T || add_src->ne[2] != 1 || add_src->ne[3] != 1) return false;
    if (dst->ne[0] != D || dst->ne[1] != T || dst->ne[2] != 1 || dst->ne[3] != 1) return false;

    if (!ggml_is_contiguous(add_src) || !ggml_is_contiguous(vec_in) ||
        !ggml_is_contiguous(scalar_in) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (htp_inplace_overlap_unsafe(dst, add_src) || htp_inplace_overlap_unsafe(dst, vec_in) ||
        htp_tensors_overlap(dst, scalar_in)) {
        return false;
    }

    const uint32_t max_hvx  = htp_session_n_hvx(sess);
    const uint32_t n_hvx    = (uint32_t) std::min<int64_t>(max_hvx > 0 ? max_hvx : 1, T);
    const size_t s_vtcm     = ((size_t) T * sizeof(float) + 255u) & ~255u;
    const size_t row_bytes  = (size_t) D * sizeof(float);
    const size_t slot_bytes = (row_bytes + 255u) & ~255u;
    if (s_vtcm + (size_t) n_hvx * 6u * slot_bytes > htp_session_vtcm_size(sess)) {
        return false;
    }

    prev.opcode  = HTP_OP_ADD;
    prev.inputs  = { add_src, vec_in, scalar_in };
    prev.outputs = { dst };
    memset(prev.params, 0, sizeof(prev.params));
    prev.params[15] = HTP_BINARY_VARIANT_MUL_SCALAR_ADD;
    prev.fused.push_back(cur.node);
    return true;
}

static bool fuse_scale_unary(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (prev.opcode != HTP_OP_SCALE) return false;
    if (cur.opcode != HTP_OP_UNARY_SILU && cur.opcode != HTP_OP_UNARY_SIGMOID) return false;
    if (prev.inputs.size() != 1 || prev.outputs.size() != 1) return false;
    if (cur.inputs.size() != 1 || cur.outputs.size() != 1) return false;
    if (!prev.fused.empty() || cur.params[15] != 0) return false;

    const ggml_tensor * prev_in_orig  = prev.node ? prev.node->src[0] : prev.inputs[0];
    const ggml_tensor * prev_out_orig = prev.node ? prev.node : prev.outputs[0];
    const ggml_tensor * cur_in_orig   = cur.node ? cur.node->src[0] : cur.inputs[0];
    const ggml_tensor * cur_out_orig  = cur.node ? cur.node : cur.outputs[0];
    if (!prev_in_orig || !prev_out_orig || !cur_in_orig || !cur_out_orig) return false;
    if (!ggml_hexagon_tensor_is_fuseable(prev_out_orig)) return false;
    if (!htp_same_tensor_data(cur_in_orig, prev_out_orig)) return false;
    if (!ggml_are_same_shape(prev_in_orig, cur_out_orig) ||
        !ggml_are_same_shape(prev_out_orig, cur_in_orig) ||
        !ggml_are_same_stride(prev_out_orig, cur_in_orig)) {
        return false;
    }
    if (prev_in_orig->type != GGML_TYPE_F32 || prev_out_orig->type != GGML_TYPE_F32 ||
        cur_out_orig->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous_rows(prev_in_orig) || !ggml_is_contiguous(cur_out_orig)) return false;
    if (htp_inplace_overlap_unsafe(cur_out_orig, prev_in_orig)) return false;

    float pre_scale = 0.0f;
    float pre_bias  = 0.0f;
    memcpy(&pre_scale, &prev.params[0], sizeof(float));
    memcpy(&pre_bias,  &prev.params[1], sizeof(float));
    if (pre_bias != 0.0f || !std::isfinite(pre_scale)) return false;

    htp_opnode fused_node;
    fused_node.opcode  = cur.opcode;
    fused_node.inputs  = { prev_in_orig };
    fused_node.outputs = { cur_out_orig };
    if (!htp_kparams_solve(sess, fused_node)) return false;

    prev.opcode  = cur.opcode;
    prev.inputs  = fused_node.inputs;
    prev.outputs = fused_node.outputs;
    prev.dummy   = std::move(fused_node.dummy);
    memcpy(prev.params, cur.params, sizeof(prev.params));
    memcpy(&prev.params[1], &pre_scale, sizeof(float));
    prev.params[15] |= HTP_UNARY_FLAG_PRE_SCALE;
    prev.set_kparams(*fused_node.kparams<htp_unary_kernel_params>());
    if (cur.node) {
        prev.fused.push_back(cur.node);
    }
    for (const auto * f : cur.fused) {
        prev.fused.push_back(f);
    }
    return true;
}

static bool fuse_sigmoid_scale(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (prev.opcode != HTP_OP_UNARY_SIGMOID || cur.opcode != HTP_OP_SCALE) return false;
    if (prev.inputs.size() != 1 || prev.outputs.size() != 1) return false;
    if (cur.inputs.size() != 1 || cur.outputs.size() != 1) return false;

    const ggml_tensor * prev_in_orig  = prev.node ? prev.node->src[0] : prev.inputs[0];
    const ggml_tensor * prev_out_orig = !prev.fused.empty() ? prev.fused.back() : (prev.node ? prev.node : prev.outputs[0]);
    const ggml_tensor * cur_in_orig   = cur.node ? cur.node->src[0] : cur.inputs[0];
    const ggml_tensor * cur_out_orig  = cur.node ? cur.node : cur.outputs[0];
    if (!prev_in_orig || !prev_out_orig || !cur_in_orig || !cur_out_orig) return false;
    if (!ggml_hexagon_tensor_is_fuseable(prev_out_orig)) return false;
    if (!htp_same_tensor_data(cur_in_orig, prev_out_orig)) return false;
    if (!ggml_are_same_shape(prev_in_orig, cur_out_orig) ||
        !ggml_are_same_shape(prev_out_orig, cur_in_orig) ||
        !ggml_are_same_stride(prev_out_orig, cur_in_orig)) {
        return false;
    }
    if (prev_in_orig->type != GGML_TYPE_F32 || prev_out_orig->type != GGML_TYPE_F32 ||
        cur_out_orig->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous_rows(prev_in_orig) || !ggml_is_contiguous(cur_out_orig)) return false;
    if (htp_inplace_overlap_unsafe(cur_out_orig, prev_in_orig)) return false;

    float post_scale = 0.0f;
    float post_bias  = 0.0f;
    memcpy(&post_scale, &cur.params[0], sizeof(float));
    memcpy(&post_bias,  &cur.params[1], sizeof(float));
    if (post_bias != 0.0f || !std::isfinite(post_scale)) return false;

    if (prev.params[15] & HTP_UNARY_FLAG_POST_SCALE) {
        float prev_post = 1.0f;
        memcpy(&prev_post, &prev.params[2], sizeof(float));
        post_scale *= prev_post;
        if (!std::isfinite(post_scale)) return false;
    }

    htp_opnode fused_node;
    fused_node.opcode  = HTP_OP_UNARY_SIGMOID;
    fused_node.inputs  = { prev_in_orig };
    fused_node.outputs = { cur_out_orig };
    if (!htp_kparams_solve(sess, fused_node)) return false;

    prev.inputs  = fused_node.inputs;
    prev.outputs = fused_node.outputs;
    prev.dummy   = std::move(fused_node.dummy);
    memcpy(&prev.params[2], &post_scale, sizeof(float));
    prev.params[15] |= HTP_UNARY_FLAG_POST_SCALE;
    prev.set_kparams(*fused_node.kparams<htp_unary_kernel_params>());
    if (cur.node) {
        prev.fused.push_back(cur.node);
    }
    for (const auto * f : cur.fused) {
        prev.fused.push_back(f);
    }
    return true;
}

static bool fuse_sigmoid_dsv4_hc_post(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (prev.opcode != HTP_OP_UNARY_SIGMOID || cur.opcode != HTP_OP_DSV4_HC_POST) return false;
    if (prev.inputs.size() != 1 || prev.outputs.size() != 1) return false;
    if (cur.inputs.size() != 3 || cur.outputs.size() != 1) return false;

    const auto * ck = cur.kparams<htp_dsv4_hc_post_kernel_params>();
    if (ck->kernel_type != HTP_DSV4_HC_POST_KERNEL_IDENTITY || ck->has_comb || ck->post_sigmoid) return false;

    const ggml_tensor * inject        = prev.node ? prev.node->src[0] : prev.inputs[0];
    const ggml_tensor * prev_out_orig = !prev.fused.empty() ? prev.fused.back() : (prev.node ? prev.node : prev.outputs[0]);
    const ggml_tensor * hc_x          = cur.inputs[0];
    const ggml_tensor * hc_res        = cur.inputs[1];
    const ggml_tensor * hc_post       = cur.inputs[2];
    const ggml_tensor * hc_dst        = cur.outputs[0];
    if (!inject || !prev_out_orig || !hc_x || !hc_res || !hc_post || !hc_dst) return false;
    if (!ggml_hexagon_tensor_is_fuseable(prev_out_orig)) return false;
    if (!htp_same_tensor_data(hc_post, prev_out_orig)) return false;
    if (cur.node && cur.node->src[2] != prev_out_orig) return false;

    if (inject->type != GGML_TYPE_F32 || prev_out_orig->type != GGML_TYPE_F32) return false;
    if (inject->ne[0] != 4 || inject->ne[1] != hc_x->ne[1] || inject->ne[2] != 1 || inject->ne[3] != 1) return false;
    if (inject->nb[0] != sizeof(float) || inject->nb[1] < 4u * sizeof(float) ||
        ggml_is_permuted(inject) || !ggml_is_contiguous_rows(inject)) {
        return false;
    }
    if (!ggml_are_same_shape(inject, hc_post)) return false;

    // Single-device preloads all of inject into post_vtcm before any worker writes hc_dst;
    // multi-device could have concurrent cross-rank overlap, so reject overlap when mdev > 1.
    if (htp_tensors_overlap(hc_dst, inject) && htp_session_mdev_count(sess) > 1) {
        return false;
    }

    float pre_scale  = 1.0f;
    float post_scale = 1.0f;
    if (prev.params[15] & HTP_UNARY_FLAG_PRE_SCALE) {
        memcpy(&pre_scale, &prev.params[1], sizeof(float));
    }
    if (prev.params[15] & HTP_UNARY_FLAG_POST_SCALE) {
        memcpy(&post_scale, &prev.params[2], sizeof(float));
    }
    if (!std::isfinite(pre_scale) || !std::isfinite(post_scale)) return false;

    const uint32_t n_tokens = (uint32_t) hc_x->ne[1];
    if (n_tokens == 0) return false;
    const uint32_t post_vtcm = (n_tokens * 16u + 127u) & ~127u;
    const size_t vtcm_budget = htp_session_vtcm_size(sess);

    htp_dsv4_hc_post_kernel_params new_kp = *ck;
    uint32_t block_chunks = new_kp.dma_block_chunks;
    while (block_chunks > 16u &&
           post_vtcm + 2u * (HTP_DSV4_HC_POST_ROWS * (block_chunks * 128u)) * new_kp.n_hvx > vtcm_budget) {
        block_chunks /= 2u;
    }
    const uint32_t row_stride = block_chunks * 128u;
    const uint32_t buf_size   = HTP_DSV4_HC_POST_ROWS * row_stride;
    const uint32_t vtcm_need  = post_vtcm + 2u * buf_size * new_kp.n_hvx;
    if (vtcm_need > vtcm_budget) return false;

    new_kp.dma_block_chunks = block_chunks;
    new_kp.dma_row_stride   = row_stride;
    new_kp.dma_buffer_size  = buf_size;
    new_kp.vtcm_size        = vtcm_need;
    new_kp.post_sigmoid     = 1u;
    new_kp.post_pre_scale   = pre_scale;
    new_kp.post_post_scale  = post_scale;

    prev.opcode  = HTP_OP_DSV4_HC_POST;
    prev.inputs  = { hc_x, hc_res, inject };
    prev.outputs = { hc_dst };
    prev.dummy   = cur.dummy;
    memset(prev.params, 0, sizeof(prev.params));
    prev.set_kparams(new_kp);
    if (cur.node) {
        prev.fused.push_back(cur.node);
    }
    for (const auto * f : cur.fused) {
        prev.fused.push_back(f);
    }
    return true;
}

static bool htp_is_1d_f32_row_bcast(const ggml_tensor * t, int64_t H) {
    return t && t->type == GGML_TYPE_F32 &&
           t->ne[0] == H && t->ne[1] == 1 && t->ne[2] == 1 && t->ne[3] == 1 &&
           ggml_is_contiguous(t);
}

static bool fuse_add_softplus(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (htp_session_mdev_count(sess) > 1) return false;
    if (prev.opcode != HTP_OP_ADD || cur.opcode != HTP_OP_UNARY_SOFTPLUS) return false;
    if (prev.params[15] != HTP_BINARY_VARIANT_NONE || cur.params[15] != HTP_UNARY_VARIANT_NONE) return false;
    if (!prev.fused.empty() || !cur.fused.empty()) return false;
    if (prev.inputs.size() != 2 || prev.outputs.size() != 1 || cur.inputs.size() != 1 || cur.outputs.size() != 1) return false;

    if (!htp_match_consumer(prev, cur, /*commutative=*/ false)) return false;

    const ggml_tensor * add_dst = prev.dst();
    const ggml_tensor * sp_in   = cur.node ? cur.node->src[0] : cur.inputs[0];
    const ggml_tensor * sp_dst  = cur.node ? cur.node : cur.outputs[0];
    if (!add_dst || !sp_in || !sp_dst) return false;
    if (!ggml_are_same_shape(add_dst, sp_in) || !ggml_is_contiguous(sp_in)) return false;

    const ggml_tensor * in0 = prev.inputs[0];
    const ggml_tensor * in1 = prev.inputs[1];
    if (!in0 || !in1 || in0->type != GGML_TYPE_F32 || in1->type != GGML_TYPE_F32 || sp_dst->type != GGML_TYPE_F32) {
        return false;
    }

    const int64_t H = sp_dst->ne[0];
    if (H <= 0 || H > 0xFFFF) return false;

    const ggml_tensor * alpha = nullptr;
    const ggml_tensor * bias  = nullptr;
    if (htp_is_1d_f32_row_bcast(in1, H) && ggml_are_same_shape(in0, sp_dst)) {
        alpha = in0;
        bias  = in1;
    } else if (htp_is_1d_f32_row_bcast(in0, H) && ggml_are_same_shape(in1, sp_dst)) {
        alpha = in1;
        bias  = in0;
    } else {
        return false;
    }

    if (!ggml_is_contiguous(sp_dst)) return false;
    if (htp_inplace_overlap_unsafe(sp_dst, alpha) || htp_tensors_overlap(sp_dst, bias)) return false;

    uint32_t nrows = 0;
    size_t alpha_stride = 0;
    if (!htp_unary_gdn_extract_row_stride_f32(
            (uint32_t) alpha->ne[0], (uint32_t) alpha->ne[1], (uint32_t) alpha->ne[2], (uint32_t) alpha->ne[3],
            alpha->nb[0], alpha->nb[1], alpha->nb[2], alpha->nb[3],
            &nrows, &alpha_stride)) {
        return false;
    }

    const uint32_t max_hvx = htp_session_n_hvx(sess) > 0 ? htp_session_n_hvx(sess) : 1u;
    htp_unary_gdn_layout L;
    if (!htp_unary_gdn_solve_layout(&L, (uint32_t) H, nrows, /*has_scale=*/ false, /*has_beta=*/ false,
                                    max_hvx, htp_session_vtcm_size(sess))) {
        return false;
    }

    htp_unary_kernel_params kp {};
    kp.n_hvx     = L.n_hvx;
    kp.block     = L.block_rows;
    kp.vtcm_size = (uint32_t) L.total_bytes;

    prev.opcode  = HTP_OP_UNARY_SOFTPLUS;
    prev.inputs  = { alpha, bias };
    prev.outputs = { sp_dst };
    memset(prev.params, 0, sizeof(prev.params));
    prev.params[15] = HTP_UNARY_VARIANT_ADD_SOFTPLUS;
    prev.set_kparams(kp);
    prev.fused.push_back(cur.node);
    return true;
}

// Fused dual-output residual ADD + LayerNorm:
//   dst0 = a + b (preserved for residual skip), dst1 = norm(a + b) -> HTP_OP_NORM (HTP_NORM_VARIANT_ADD_NORM)
static bool fuse_add_norm(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (htp_session_mdev_count(sess) > 1) return false;
    if (prev.opcode != HTP_OP_ADD || prev.params[15] != HTP_BINARY_VARIANT_NONE || !prev.fused.empty()) return false;
    if (cur.opcode != HTP_OP_NORM || cur.params[15] != HTP_NORM_VARIANT_NONE || !cur.fused.empty()) return false;
    if (prev.inputs.size() != 2 || prev.outputs.size() != 1 || cur.inputs.size() != 1 || cur.outputs.size() != 1) return false;

    // Use uncollapsed graph tensors: htp_opnode_collapse() may have reshaped ADD's inputs/outputs.
    const ggml_tensor * a        = prev.node ? prev.node->src[0] : prev.inputs[0];
    const ggml_tensor * b        = prev.node ? prev.node->src[1] : prev.inputs[1];
    const ggml_tensor * sum_out  = prev.node ? prev.node : prev.outputs[0];
    const ggml_tensor * norm_in  = cur.node ? cur.node->src[0] : cur.inputs[0];
    const ggml_tensor * norm_out = cur.node ? cur.node : cur.outputs[0];
    if (!a || !b || !sum_out || !norm_in || !norm_out) return false;
    if (norm_in != sum_out) return false;
    if (a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 ||
        sum_out->type != GGML_TYPE_F32 || norm_out->type != GGML_TYPE_F32) return false;
    if (!ggml_are_same_shape(a, b) || !ggml_are_same_shape(a, sum_out) ||
        !ggml_are_same_shape(a, norm_in) || !ggml_are_same_shape(a, norm_out)) return false;
    if (!ggml_is_contiguous(sum_out) || !ggml_is_contiguous(norm_in) || !ggml_is_contiguous(norm_out)) return false;
    if (htp_tensors_overlap(norm_out, sum_out) ||
        htp_inplace_overlap_unsafe(sum_out, a) || htp_inplace_overlap_unsafe(sum_out, b) ||
        htp_inplace_overlap_unsafe(norm_out, a) || htp_inplace_overlap_unsafe(norm_out, b)) {
        return false;
    }

    uint32_t nrows_a = 0, nrows_b = 0;
    size_t   stride_a = 0, stride_b = 0;
    if (!htp_unary_gdn_extract_row_stride_f32(
            (uint32_t) a->ne[0], (uint32_t) a->ne[1], (uint32_t) a->ne[2], (uint32_t) a->ne[3],
            a->nb[0], a->nb[1], a->nb[2], a->nb[3], &nrows_a, &stride_a) ||
        !htp_unary_gdn_extract_row_stride_f32(
            (uint32_t) b->ne[0], (uint32_t) b->ne[1], (uint32_t) b->ne[2], (uint32_t) b->ne[3],
            b->nb[0], b->nb[1], b->nb[2], b->nb[3], &nrows_b, &stride_b) ||
        nrows_a != nrows_b) {
        return false;
    }

    const uint32_t max_hvx = htp_session_n_hvx(sess) > 0 ? htp_session_n_hvx(sess) : 1u;
    htp_unary_gdn_layout L;
    if (!htp_unary_gdn_solve_layout(&L, (uint32_t) a->ne[0], nrows_a, /*has_scale=*/ false, /*has_beta=*/ true,
                                    max_hvx, htp_session_vtcm_size(sess))) {
        return false;
    }

    htp_unary_kernel_params kp {};
    kp.n_hvx     = L.n_hvx;
    kp.block     = L.block_rows;
    kp.vtcm_size = (uint32_t) L.total_bytes;

    prev.opcode     = HTP_OP_NORM;
    prev.inputs     = { a, b };
    prev.outputs    = { sum_out, norm_out };
    memset(prev.params, 0, sizeof(prev.params));
    prev.params[0]  = cur.params[0]; // epsilon
    prev.params[15] = HTP_NORM_VARIANT_ADD_NORM;
    prev.set_kparams(kp);
    prev.fused.push_back(cur.node);
    return true;
}

// Fused affine LayerNorm:
//   NORM + MUL(weight_1d)          -> HTP_OP_NORM (HTP_NORM_VARIANT_MUL)
//   ADD_NORM + MUL(weight_1d)      -> HTP_OP_NORM (HTP_NORM_VARIANT_ADD_NORM_MUL)
static bool fuse_norm_mul(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (htp_session_mdev_count(sess) > 1) return false;
    if (prev.opcode != HTP_OP_NORM) return false;
    const bool is_add_norm = (prev.params[15] == HTP_NORM_VARIANT_ADD_NORM);
    if (!is_add_norm && prev.params[15] != HTP_NORM_VARIANT_NONE) return false;
    if (cur.opcode != HTP_OP_MUL || cur.params[15] != HTP_BINARY_VARIANT_NONE) return false;
    if (!cur.fused.empty()) return false;
    if (!is_add_norm && (!prev.fused.empty() || prev.inputs.size() != 1 || prev.outputs.size() != 1)) return false;
    if (is_add_norm  && (prev.inputs.size() != 2 || prev.outputs.size() != 2)) return false;
    if (cur.inputs.size() != 2 || cur.outputs.size() != 1) return false;

    const ggml_tensor * prev_out = is_add_norm ? prev.outputs[1] : prev.outputs[0];
    if (!prev_out || !ggml_hexagon_tensor_is_fuseable(prev_out)) return false;

    const ggml_tensor * weight = nullptr;
    if (cur.src0() == prev_out) {
        weight = cur.src1();
    } else if (cur.src1() == prev_out) {
        weight = cur.src0();
    } else {
        return false;
    }
    if (!weight || weight == prev_out) return false;

    const ggml_tensor * src0 = prev.inputs[0];
    const ggml_tensor * dst  = cur.dst();
    if (!src0 || !dst) return false;
    if (src0->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    if (!ggml_are_same_shape(src0, dst) || !ggml_is_contiguous(dst)) return false;
    if (!htp_is_1d_f32_row_bcast(weight, src0->ne[0])) return false;
    if (htp_inplace_overlap_unsafe(dst, src0) || htp_tensors_overlap(dst, weight)) return false;
    if (is_add_norm) {
        const ggml_tensor * src_b   = prev.inputs[1];
        const ggml_tensor * sum_out = prev.outputs[0];
        if (htp_inplace_overlap_unsafe(dst, src_b) || htp_tensors_overlap(dst, sum_out) ||
            htp_tensors_overlap(sum_out, weight)) {
            return false;
        }
    }

    uint32_t nrows = 0;
    size_t   src_stride = 0;
    if (!htp_unary_gdn_extract_row_stride_f32(
            (uint32_t) src0->ne[0], (uint32_t) src0->ne[1], (uint32_t) src0->ne[2], (uint32_t) src0->ne[3],
            src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
            &nrows, &src_stride)) {
        return false;
    }

    const uint32_t max_hvx = htp_session_n_hvx(sess) > 0 ? htp_session_n_hvx(sess) : 1u;
    htp_unary_gdn_layout L;
    if (!htp_unary_gdn_solve_layout(&L, (uint32_t) src0->ne[0], nrows, /*has_scale=*/ false, /*has_beta=*/ is_add_norm,
                                    max_hvx, htp_session_vtcm_size(sess))) {
        return false;
    }

    htp_unary_kernel_params kp {};
    kp.n_hvx     = L.n_hvx;
    kp.block     = L.block_rows;
    kp.vtcm_size = (uint32_t) L.total_bytes;

    if (is_add_norm) {
        prev.inputs.push_back(weight);
        prev.outputs[1] = dst;
        prev.params[15] = HTP_NORM_VARIANT_ADD_NORM_MUL;
    } else {
        prev.inputs     = { src0, weight };
        prev.outputs    = { dst };
        prev.params[15] = HTP_NORM_VARIANT_MUL;
    }
    prev.set_kparams(kp);
    prev.fused.push_back(cur.node);
    return true;
}

// Fused affine LayerNorm:
//   NORM_MUL + ADD(bias_1d)     -> HTP_OP_NORM (HTP_NORM_VARIANT_MUL_ADD)
//   ADD_NORM_MUL + ADD(bias_1d) -> HTP_OP_NORM (HTP_NORM_VARIANT_ADD_NORM_MUL_ADD)
static bool fuse_norm_mul_add(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (htp_session_mdev_count(sess) > 1) return false;
    if (prev.opcode != HTP_OP_NORM) return false;
    const bool is_add_norm = (prev.params[15] == HTP_NORM_VARIANT_ADD_NORM_MUL);
    if (!is_add_norm && prev.params[15] != HTP_NORM_VARIANT_MUL) return false;
    if (cur.opcode != HTP_OP_ADD || cur.params[15] != HTP_BINARY_VARIANT_NONE) return false;
    if (!cur.fused.empty()) return false;
    if (!is_add_norm && (prev.inputs.size() != 2 || prev.outputs.size() != 1)) return false;
    if (is_add_norm  && (prev.inputs.size() != 3 || prev.outputs.size() != 2)) return false;
    if (cur.inputs.size() != 2 || cur.outputs.size() != 1) return false;

    const ggml_tensor * prev_out = is_add_norm ? prev.outputs[1] : prev.outputs[0];
    if (!prev_out || !ggml_hexagon_tensor_is_fuseable(prev_out)) return false;

    const ggml_tensor * bias = nullptr;
    if (cur.src0() == prev_out) {
        bias = cur.src1();
    } else if (cur.src1() == prev_out) {
        bias = cur.src0();
    } else {
        return false;
    }
    if (!bias || bias == prev_out) return false;

    const ggml_tensor * src0   = prev.inputs[0];
    const ggml_tensor * weight = prev.inputs[is_add_norm ? 2 : 1];
    const ggml_tensor * dst    = cur.dst();
    if (!src0 || !weight || !dst) return false;
    if (dst->type != GGML_TYPE_F32 || !ggml_are_same_shape(src0, dst) || !ggml_is_contiguous(dst)) return false;
    if (!htp_is_1d_f32_row_bcast(bias, src0->ne[0])) return false;
    if (htp_inplace_overlap_unsafe(dst, src0) || htp_tensors_overlap(dst, weight) || htp_tensors_overlap(dst, bias)) return false;
    if (is_add_norm) {
        const ggml_tensor * src_b   = prev.inputs[1];
        const ggml_tensor * sum_out = prev.outputs[0];
        if (htp_inplace_overlap_unsafe(dst, src_b) || htp_tensors_overlap(dst, sum_out) ||
            htp_tensors_overlap(sum_out, bias)) {
            return false;
        }
    }

    uint32_t nrows = 0;
    size_t   src_stride = 0;
    if (!htp_unary_gdn_extract_row_stride_f32(
            (uint32_t) src0->ne[0], (uint32_t) src0->ne[1], (uint32_t) src0->ne[2], (uint32_t) src0->ne[3],
            src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
            &nrows, &src_stride)) {
        return false;
    }

    const uint32_t max_hvx = htp_session_n_hvx(sess) > 0 ? htp_session_n_hvx(sess) : 1u;
    htp_unary_gdn_layout L;
    if (!htp_unary_gdn_solve_layout(&L, (uint32_t) src0->ne[0], nrows, /*has_scale=*/ true, /*has_beta=*/ is_add_norm,
                                    max_hvx, htp_session_vtcm_size(sess))) {
        return false;
    }

    htp_unary_kernel_params kp {};
    kp.n_hvx     = L.n_hvx;
    kp.block     = L.block_rows;
    kp.vtcm_size = (uint32_t) L.total_bytes;

    prev.inputs.push_back(bias);
    if (is_add_norm) {
        prev.outputs[1] = dst;
        prev.params[15] = HTP_NORM_VARIANT_ADD_NORM_MUL_ADD;
    } else {
        prev.outputs    = { dst };
        prev.params[15] = HTP_NORM_VARIANT_MUL_ADD;
    }
    prev.set_kparams(kp);
    prev.fused.push_back(cur.node);
    return true;
}

static bool fuse_gdn_gate_prep(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (htp_session_mdev_count(sess) > 1) return false;
    if (prev.opcode != HTP_OP_UNARY_SOFTPLUS || prev.params[15] != HTP_UNARY_VARIANT_ADD_SOFTPLUS) return false;
    if (cur.opcode != HTP_OP_MUL || cur.params[15] != HTP_BINARY_VARIANT_NONE) return false;
    if (!cur.fused.empty()) return false;
    if (prev.inputs.size() != 2 || prev.outputs.size() != 1 || cur.inputs.size() != 2 || cur.outputs.size() != 1) return false;

    const ggml_tensor * scale = nullptr;
    if (!htp_match_consumer(prev, cur, /*commutative=*/ true, &scale)) return false;

    const ggml_tensor * sp_out = prev.dst();
    const ggml_tensor * sp_in  = (scale == cur.src1()) ? cur.src0() : cur.src1();
    const ggml_tensor * alpha  = prev.inputs[0];
    const ggml_tensor * bias   = prev.inputs[1];
    const ggml_tensor * dst    = cur.outputs[0];
    if (!sp_out || !sp_in || !alpha || !bias || !scale || !dst) return false;
    if (!ggml_are_same_shape(sp_out, sp_in) || !ggml_is_contiguous(sp_in)) return false;

    const int64_t H = alpha->ne[0];
    if (!htp_is_1d_f32_row_bcast(scale, H)) return false;
    if (dst->type != GGML_TYPE_F32 || !ggml_are_same_shape(alpha, dst) || !ggml_is_contiguous(dst)) return false;
    if (htp_inplace_overlap_unsafe(dst, alpha) || htp_tensors_overlap(dst, bias) || htp_tensors_overlap(dst, scale)) {
        return false;
    }

    uint32_t nrows = 0;
    size_t alpha_stride = 0;
    if (!htp_unary_gdn_extract_row_stride_f32(
            (uint32_t) alpha->ne[0], (uint32_t) alpha->ne[1], (uint32_t) alpha->ne[2], (uint32_t) alpha->ne[3],
            alpha->nb[0], alpha->nb[1], alpha->nb[2], alpha->nb[3],
            &nrows, &alpha_stride)) {
        return false;
    }

    const uint32_t max_hvx = htp_session_n_hvx(sess) > 0 ? htp_session_n_hvx(sess) : 1u;
    htp_unary_gdn_layout L;
    if (!htp_unary_gdn_solve_layout(&L, (uint32_t) H, nrows, /*has_scale=*/ true, /*has_beta=*/ false,
                                    max_hvx, htp_session_vtcm_size(sess))) {
        return false;
    }

    htp_unary_kernel_params kp {};
    kp.n_hvx     = L.n_hvx;
    kp.block     = L.block_rows;
    kp.vtcm_size = (uint32_t) L.total_bytes;

    prev.opcode  = HTP_OP_UNARY_SOFTPLUS;
    prev.inputs  = { alpha, bias, scale };
    prev.outputs = { dst };
    memset(prev.params, 0, sizeof(prev.params));
    prev.params[15] = HTP_UNARY_VARIANT_GDN_GATE_PREP;
    prev.set_kparams(kp);
    prev.fused.push_back(cur.node);
    return true;
}

static bool fuse_gdn_gate_beta_prep(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (htp_session_mdev_count(sess) > 1) return false;
    if (prev.opcode != HTP_OP_UNARY_SOFTPLUS || prev.params[15] != HTP_UNARY_VARIANT_GDN_GATE_PREP) return false;
    if (cur.opcode != HTP_OP_UNARY_SIGMOID || cur.params[15] != HTP_UNARY_VARIANT_NONE) return false;
    if (!cur.fused.empty()) return false;
    if (prev.inputs.size() != 3 || prev.outputs.size() != 1 || cur.inputs.size() != 1 || cur.outputs.size() != 1) return false;

    const ggml_tensor * alpha    = prev.inputs[0];
    const ggml_tensor * bias     = prev.inputs[1];
    const ggml_tensor * scale    = prev.inputs[2];
    const ggml_tensor * gate_dst = prev.outputs[0];
    // Use uncollapsed graph tensors so we never retain pointers into cur.dummy
    // and so small-H contiguous beta ([1, H<32, T, 1]) is not over-collapsed.
    const ggml_tensor * beta_src = cur.node ? cur.node->src[0] : cur.inputs[0];
    const ggml_tensor * beta_dst = cur.node ? cur.node : cur.outputs[0];
    if (!alpha || !bias || !scale || !gate_dst || !beta_src || !beta_dst) return false;
    if (beta_src->type != GGML_TYPE_F32 || beta_dst->type != GGML_TYPE_F32) return false;
    if (!ggml_is_contiguous(beta_dst)) return false;

    const int64_t H = alpha->ne[0];
    uint32_t nrows = 0;
    size_t alpha_stride = 0;
    if (!htp_unary_gdn_extract_row_stride_f32(
            (uint32_t) alpha->ne[0], (uint32_t) alpha->ne[1], (uint32_t) alpha->ne[2], (uint32_t) alpha->ne[3],
            alpha->nb[0], alpha->nb[1], alpha->nb[2], alpha->nb[3],
            &nrows, &alpha_stride)) {
        return false;
    }

    uint32_t beta_nrows = 0;
    size_t beta_stride = 0;
    const bool beta_4d = (alpha->ne[3] == 1 &&
                          beta_src->ne[0] == 1 && beta_src->ne[1] == H &&
                          beta_src->ne[2] == alpha->ne[1] && beta_src->ne[3] == alpha->ne[2] &&
                          ggml_are_same_shape(beta_src, beta_dst));
    const bool beta_3d = (ggml_are_same_shape(beta_src, alpha) && ggml_are_same_shape(beta_src, beta_dst));
    if (beta_4d) {
        if (!htp_unary_gdn_extract_row_stride_f32(
                (uint32_t) beta_src->ne[1], (uint32_t) beta_src->ne[2], (uint32_t) beta_src->ne[3], 1,
                beta_src->nb[1], beta_src->nb[2], beta_src->nb[3], 0,
                &beta_nrows, &beta_stride)) {
            return false;
        }
    } else if (beta_3d) {
        if (!htp_unary_gdn_extract_row_stride_f32(
                (uint32_t) beta_src->ne[0], (uint32_t) beta_src->ne[1], (uint32_t) beta_src->ne[2], (uint32_t) beta_src->ne[3],
                beta_src->nb[0], beta_src->nb[1], beta_src->nb[2], beta_src->nb[3],
                &beta_nrows, &beta_stride)) {
            return false;
        }
    } else {
        return false;
    }
    if (beta_nrows != nrows) return false;

    // Preserve exact sequential semantics when merging independent gate and beta ops:
    // gate_dst must not overlap beta_src (would alter beta_src before sigmoid), and
    // beta_dst must not overlap gate_dst or any gate inputs, nor unsafely alias beta_src.
    if (htp_tensors_overlap(gate_dst, beta_src) ||
        htp_tensors_overlap(beta_dst, gate_dst) ||
        htp_tensors_overlap(beta_dst, alpha) ||
        htp_tensors_overlap(beta_dst, bias) ||
        htp_tensors_overlap(beta_dst, scale) ||
        htp_inplace_overlap_unsafe(beta_dst, beta_src)) {
        return false;
    }

    const uint32_t max_hvx = htp_session_n_hvx(sess) > 0 ? htp_session_n_hvx(sess) : 1u;
    htp_unary_gdn_layout L;
    if (!htp_unary_gdn_solve_layout(&L, (uint32_t) H, nrows, /*has_scale=*/ true, /*has_beta=*/ true,
                                    max_hvx, htp_session_vtcm_size(sess))) {
        return false;
    }

    htp_unary_kernel_params kp {};
    kp.n_hvx     = L.n_hvx;
    kp.block     = L.block_rows;
    kp.vtcm_size = (uint32_t) L.total_bytes;

    prev.opcode  = HTP_OP_UNARY_SOFTPLUS;
    prev.inputs  = { alpha, bias, scale, beta_src };
    prev.outputs = { gate_dst, beta_dst };
    memset(prev.params, 0, sizeof(prev.params));
    prev.params[15] = HTP_UNARY_VARIANT_GDN_GATE_BETA;
    prev.set_kparams(kp);
    prev.fused.push_back(cur.node);
    return true;
}

static bool fuse_swiglu_mul_mat_id(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (prev.opcode != HTP_OP_GLU_SWIGLU || prev.params[15] != HTP_GLU_VARIANT_NONE || prev.outputs.size() != 1) {
        return false;
    }
    const bool slab   = cur.opcode == HTP_OP_MUL_MAT_ID_SLAB;
    const bool slab_n = cur.opcode == HTP_OP_MUL_MAT_ID_SLAB_N;
    const bool chunks = cur.opcode == HTP_OP_MUL_MAT_ID_CHUNKS;
    if ((!slab && !slab_n && !chunks && (cur.opcode != HTP_OP_MUL_MAT_ID || cur.inputs.size() != 3)) ||
        (slab   && (cur.inputs.size() != 4 || cur.inputs.size() + 1 > HTP_OP_MAX_INPUTS)) ||
        (slab_n && (cur.inputs.size() < 4  || cur.inputs.size() > HTP_OP_MAX_INPUTS)) ||
        (chunks && (cur.inputs.size() != 4 || cur.inputs.size() + 1 > HTP_OP_MAX_INPUTS)) ||
        cur.params[15] != HTP_MM_VARIANT_NONE || cur.outputs.size() != 1) {
        return false;
    }
    const bool use_colocated_up = slab_n && (cur.inputs.size() + 1 > HTP_OP_MAX_INPUTS);

    // Recover the uncollapsed graph tensors for gate, up, and swiglu_out:
    // htp_opnode_collapse() may have 2D-collapsed prev.inputs/prev.outputs.
    const ggml_tensor * swiglu_out = nullptr;
    const ggml_tensor * gate       = nullptr;
    const ggml_tensor * up         = nullptr;
    const ggml_tensor * paired_src = nullptr;
    ggml_tensor gate_dummy {};
    ggml_tensor up_dummy {};

    if (prev.node && prev.node->op == GGML_OP_GLU) {
        swiglu_out = prev.node;
        if (prev.node->src[1] != nullptr) {
            gate = prev.node->src[0];
            up   = prev.node->src[1];
        } else if (prev.node->src[0] != nullptr) {
            paired_src = prev.node->src[0];
            if (paired_src->type != GGML_TYPE_F32 ||
                paired_src->ne[0] != 2 * swiglu_out->ne[0] ||
                paired_src->nb[0] != sizeof(float)) {
                return false;
            }
            const bool   swapped    = (prev.params[1] != 0);
            const size_t half_bytes = (size_t) swiglu_out->ne[0] * sizeof(float);
            gate_dummy = *paired_src;
            up_dummy   = *paired_src;
            gate_dummy.ne[0] = swiglu_out->ne[0];
            up_dummy.ne[0]   = swiglu_out->ne[0];
            if (swapped) {
                gate_dummy.data = (uint8_t *) paired_src->data + half_bytes;
            } else {
                up_dummy.data = (uint8_t *) paired_src->data + half_bytes;
            }
            gate = &gate_dummy;
            up   = &up_dummy;
        } else {
            return false;
        }
    } else if (prev.node && prev.node->op == GGML_OP_UNARY &&
               prev.fused.size() == 1 && prev.fused[0] && prev.fused[0]->op == GGML_OP_MUL) {
        swiglu_out = prev.fused[0];
        gate       = prev.node->src[0];
        if (swiglu_out->src[0] == prev.node) {
            up = swiglu_out->src[1];
        } else if (swiglu_out->src[1] == prev.node) {
            up = swiglu_out->src[0];
        } else {
            return false;
        }
    } else {
        return false;
    }

    const ggml_tensor * down_exps = cur.src0();
    const ggml_tensor * act       = cur.src1();
    const ggml_tensor * ids       = cur.inputs[2];
    const ggml_tensor * dst       = cur.dst();
    if (!down_exps || !act || !ids || !dst || !gate || !up || !swiglu_out) {
        return false;
    }

    if (!ggml_hexagon_tensor_is_fuseable(swiglu_out)) {
        return false;
    }
    if ((cur.node && cur.node->src[1] != swiglu_out) ||
        !htp_same_tensor_data(act, swiglu_out) ||
        !ggml_are_same_shape(act, swiglu_out) ||
        !ggml_are_same_stride(act, swiglu_out)) {
        return false;
    }

    if (gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 ||
        act->type != GGML_TYPE_F32  || dst->type != GGML_TYPE_F32 ||
        ids->type != GGML_TYPE_I32) {
        return false;
    }
    if (!ggml_are_same_shape(gate, act) || !ggml_are_same_shape(up, act)) {
        return false;
    }
    if (gate->nb[0] != sizeof(float) || up->nb[0] != sizeof(float) || gate->ne[3] != 1) {
        return false;
    }

    const bool gate_ext = paired_src ? htp_session_tensor_is_extended(sess, paired_src)
                                     : (htp_session_tensor_is_extended(sess, gate) ||
                                        htp_session_tensor_is_extended(sess, up));
    if (gate_ext) {
        return false;
    }

    if (htp_tensors_overlap(dst, ids) || htp_tensors_overlap(dst, down_exps)) {
        return false;
    }
    if (slab_n) {
        for (size_t i = 3; i < cur.inputs.size(); ++i) {
            if (!cur.inputs[i] || htp_tensors_overlap(dst, cur.inputs[i])) {
                return false;
            }
        }
    }
    int64_t coloc_up_delta = 0;
    if (use_colocated_up) {
        // K=8 MUL_MAT_ID_SLAB_N already fills all HTP_OP_MAX_INPUTS (10) input slots
        // ({w0, gate, ids, w1..w7}). Encode `up` as a signed 64-bit byte offset from `gate`
        // in op_params[4..5] when both tensors live inside the same ggml_backend_buffer_t
        // with identical shape/type/strides and verified bounds (zero wire-ABI change).
        if (!ggml_are_same_stride(gate, up)) {
            return false;
        }
        const ggml_backend_buffer_t buf = gate->buffer;
        if (!buf || buf != up->buffer || !buf->iface.get_base || buf->size == 0) {
            return false;
        }
        if (!gate->data || !up->data) {
            return false;
        }
        const size_t span_bytes = ggml_nbytes(gate);
        if (span_bytes == 0 || span_bytes != ggml_nbytes(up)) {
            return false;
        }
        const uintptr_t buf_base = (uintptr_t) buf->iface.get_base(buf);
        const size_t    buf_size = buf->size;
        const uintptr_t pg       = (uintptr_t) gate->data;
        const uintptr_t pu       = (uintptr_t) up->data;
        if (buf_base == 0 || pg < buf_base || pu < buf_base) {
            return false;
        }
        const size_t off_g = (size_t) (pg - buf_base);
        const size_t off_u = (size_t) (pu - buf_base);
        if (off_g > buf_size || span_bytes > buf_size - off_g) {
            return false;
        }
        if (off_u > buf_size || span_bytes > buf_size - off_u) {
            return false;
        }
        coloc_up_delta = (int64_t) off_u - (int64_t) off_g;
    }
    const bool ov_gate_up = paired_src ? htp_tensors_overlap(dst, paired_src)
                                       : (htp_tensors_overlap(dst, gate) || htp_tensors_overlap(dst, up));

    htp_mm_kernel_params kparams = *cur.kparams<htp_mm_kernel_params>();
    if (kparams.n_hmx > 0) {
        // On HMX prefill (large T, e.g. u1024), fusing SWIGLU into scattered HMX activation
        // gather doubles cold scattered DDR reads (gate+up vs swiglu_out), adds HVX transcendental
        // compute on the HMX pipeline critical path, and requires +78 MiB peak compute RAM to keep
        // gate/up alive across down. Unfused sequential DMA SWIGLU + HMX MUL_MAT_ID is ~500 ms
        // faster on SM8850 v81 3.3K prefill. Default to HVX-only (decode/verify); opt-in for A/B
        // via GGML_HEXAGON_FUSE_SWIGLU_MMID_HMX=1.
        if (!ggml_hexagon_cfg_resolve_fuse_swiglu_mmid_hmx()) {
            return false;
        }
        if (kparams.kernel_type != HTP_MM_KERNEL_HMX_2D) {
            return false;
        }
        // Avoid read amplification when a single activation row is broadcast across >1 experts.
        if (act->ne[1] != ids->ne[0]) {
            return false;
        }
        if ((((uintptr_t) gate->data | (uintptr_t) up->data) & 127u) != 0) {
            return false;
        }
        if ((gate->ne[1] > 1 && (gate->nb[1] & 127u) != 0) ||
            (gate->ne[2] > 1 && (gate->nb[2] & 127u) != 0) ||
            (up->ne[1]   > 1 && (up->nb[1]   & 127u) != 0) ||
            (up->ne[2]   > 1 && (up->nb[2]   & 127u) != 0)) {
            return false;
        }
        if (ov_gate_up) {
            HEX_VERBOSE("ggml-hex: %s skip SWIGLU+MUL_MAT_ID HMX fusion: dst overlaps gate/up\n",
                        htp_session_name(sess));
            return false;
        }
    } else {
        if (!ggml_hexagon_tensor_is_tiled(down_exps) ||
            (kparams.kernel_type != HTP_MM_KERNEL_HVX_QUANT_ROW &&
             kparams.kernel_type != HTP_MM_KERNEL_HVX_QUANT_BLOCK)) {
            return false;
        }
        // On single-device HVX, all gate/up rows are staged & quantized into VTCM before any
        // byte of dst is written (including deferred zero_skipped_dst_rows), so dst overlapping
        // gate/up is safe. On multi-device, another device may still be reading gate/up.
        if (ov_gate_up && htp_session_mdev_count(sess) > 1) {
            HEX_VERBOSE("ggml-hex: %s skip SWIGLU+MUL_MAT_ID HVX fusion: mdev dst overlaps gate/up\n",
                        htp_session_name(sess));
            return false;
        }
        const int      wtype     = (down_exps->type == GGML_TYPE_F32 || down_exps->type == GGML_TYPE_BF16)
                                   ? GGML_TYPE_F16 : down_exps->type;
        const uint32_t ne10      = (uint32_t) act->ne[0];
        const uint32_t act_nrows = (uint32_t) (act->ne[1] * act->ne[2] * act->ne[3]);
        const uint32_t n_hvx     = kparams.n_hvx;
        if (n_hvx == 0 || act_nrows == 0) {
            return false;
        }
        struct htp_mm_hvx_vtcm_layout L;
        htp_mm_hvx_vtcm_layout_build(&L, kparams.kernel_type, wtype, ne10, act_nrows, n_hvx,
                                     0, down_exps->nb[1], kparams.act_row_size, 0, kparams.n_prefetch, true, false);
        const size_t stage_bytes = htp_mm_hvx_swiglu_stage_bytes(ne10, act_nrows, n_hvx);
        const size_t fused_vtcm  = L.off_act + L.act_bytes + std::max(L.src0_bytes, stage_bytes);
        if (fused_vtcm > htp_session_vtcm_size(sess)) {
            HEX_VERBOSE("ggml-hex: %s skip SWIGLU+MUL_MAT_ID HVX fusion: VTCM needed (%zu) > budget (%zu)\n",
                        htp_session_name(sess), fused_vtcm, htp_session_vtcm_size(sess));
            return false;
        }
        kparams.vtcm_size = (int32_t) fused_vtcm;
    }

    if (paired_src) {
        gate = prev.add_dummy(gate_dummy);
        if (!use_colocated_up) {
            up = prev.add_dummy(up_dummy);
        }
    }

    prev.opcode  = slab   ? HTP_OP_MUL_MAT_ID_SLAB
                 : slab_n ? HTP_OP_MUL_MAT_ID_SLAB_N
                 : chunks ? HTP_OP_MUL_MAT_ID_CHUNKS
                          : HTP_OP_MUL_MAT_ID;
    if (use_colocated_up) {
        prev.inputs = { down_exps, gate, ids };
        for (size_t i = 3; i < cur.inputs.size(); ++i) {
            prev.inputs.push_back(cur.inputs[i]);
        }
    } else {
        prev.inputs = { down_exps, gate, ids, up };
        if (slab || slab_n || chunks) {
            for (size_t i = 3; i < cur.inputs.size(); ++i) {
                prev.inputs.push_back(cur.inputs[i]);
            }
        }
    }
    prev.outputs = { dst };
    memcpy(prev.params, cur.params, sizeof(prev.params));
    if (use_colocated_up) {
        htp_mm_pack_i64_params(prev.params, 4u, coloc_up_delta);
        prev.params[6]  = 0;
        prev.params[15] = HTP_MM_VARIANT_SWIGLU_MMID_COLOCATED;
    } else {
        prev.params[15] = HTP_MM_VARIANT_SWIGLU_MMID;
    }
    prev.set_kparams(kparams);
    prev.fused.push_back(cur.node);
    return true;
}

// Helper: extract (gate, up, swiglu_out) from an HTP_OP_GLU_SWIGLU opnode.
static bool htp_extract_swiglu_tensors(
        const htp_opnode & sw,
        const ggml_tensor *& gate_out,
        const ggml_tensor *& up_out,
        const ggml_tensor *& dst_out,
        const ggml_tensor *& paired_out,
        ggml_tensor & gate_dummy,
        ggml_tensor & up_dummy) {
    gate_out = up_out = dst_out = paired_out = nullptr;
    if (sw.opcode != HTP_OP_GLU_SWIGLU || sw.params[15] != HTP_GLU_VARIANT_NONE || sw.outputs.size() != 1) {
        return false;
    }
    if (sw.node && sw.node->op == GGML_OP_GLU) {
        dst_out = sw.node;
        if (sw.node->src[1] != nullptr) {
            gate_out = sw.node->src[0];
            up_out   = sw.node->src[1];
            return true;
        }
        if (sw.node->src[0] != nullptr) {
            paired_out = sw.node->src[0];
            if (paired_out->type != GGML_TYPE_F32 ||
                paired_out->ne[0] != 2 * dst_out->ne[0] ||
                paired_out->nb[0] != sizeof(float)) {
                return false;
            }
            const bool swapped = (sw.params[1] != 0);
            const size_t half_bytes = (size_t) dst_out->ne[0] * sizeof(float);
            gate_dummy = *paired_out;
            up_dummy   = *paired_out;
            gate_dummy.ne[0] = dst_out->ne[0];
            up_dummy.ne[0]   = dst_out->ne[0];
            if (swapped) {
                gate_dummy.data = (uint8_t *) paired_out->data + half_bytes;
            } else {
                up_dummy.data   = (uint8_t *) paired_out->data + half_bytes;
            }
            gate_out = &gate_dummy;
            up_out   = &up_dummy;
            return true;
        }
        return false;
    }
    if (sw.node && sw.node->op == GGML_OP_UNARY &&
        sw.fused.size() == 1 && sw.fused[0] && sw.fused[0]->op == GGML_OP_MUL) {
        dst_out  = sw.fused[0];
        gate_out = sw.node->src[0];
        if (dst_out->src[0] == sw.node) {
            up_out = dst_out->src[1];
            return true;
        }
        if (dst_out->src[1] == sw.node) {
            up_out = dst_out->src[0];
            return true;
        }
    }
    return false;
}

// Fuse HTP_OP_MUL_MAT_NX(2 weights) + HTP_OP_GLU_SWIGLU -> HTP_OP_MUL_MAT_NX[HTP_MM_VARIANT_NX_SWIGLU].
// Canonicalizes src[0]=gate_w, src[1]=up_w, src[2]=act, dst[0]=swiglu_out.
bool htp_fusion_try_fuse_nx_swiglu(const struct ggml_hexagon_session * sess, struct htp_opnode & nx_op, const struct htp_opnode & swiglu_op) {
    if (!opt_opfusion || !htp_fusion_enabled(HTP_FUSE_MUL_MAT_NX) || !htp_fusion_enabled(HTP_FUSE_SWIGLU_MUL_MAT_ID)) {
        return false;
    }
    if ((nx_op.node && strstr(nx_op.node->name, "/q4_nf") != nullptr) ||
        (swiglu_op.node && strstr(swiglu_op.node->name, "/q4_nf") != nullptr)) {
        return false;
    }
    if (nx_op.opcode != HTP_OP_MUL_MAT_NX || nx_op.params[15] != HTP_MM_VARIANT_NONE ||
        nx_op.inputs.size() != 3 || nx_op.outputs.size() != 2) {
        return false;
    }

    const auto * kp = nx_op.kparams<htp_mm_kernel_params>();
    if (kp->n_hmx == 0 || kp->pipeline == 0 || kp->n_weights != 2) {
        return false;
    }

    const ggml_tensor * gate = nullptr, * up = nullptr, * sw_dst = nullptr, * paired = nullptr;
    ggml_tensor gd {}, ud {};
    if (!htp_extract_swiglu_tensors(swiglu_op, gate, up, sw_dst, paired, gd, ud) || paired != nullptr) {
        return false;
    }

    const ggml_tensor * w0   = nx_op.inputs[0];
    const ggml_tensor * w1   = nx_op.inputs[1];
    const ggml_tensor * act  = nx_op.inputs[2];
    const ggml_tensor * out0 = nx_op.outputs[0];
    const ggml_tensor * out1 = nx_op.outputs[1];
    if (!w0 || !w1 || !act || !out0 || !out1 || !gate || !up || !sw_dst) {
        return false;
    }
    if (kp->n_chunk <= 0 || kp->m_chunk <= 0) {
        return false;
    }

    if (w0->ne[0] != w1->ne[0] || w0->ne[1] != w1->ne[1] || w0->type != w1->type ||
        (w0->ne[0] & 31) != 0 || (w0->ne[1] & 31) != 0 ||
        w0->ne[2] != 1 || w0->ne[3] != 1 || w1->ne[2] != 1 || w1->ne[3] != 1 ||
        act->ne[2] != 1 || act->ne[3] != 1) {
        return false;
    }

    if (!ggml_hexagon_tensor_is_fuseable(out0) || !ggml_hexagon_tensor_is_fuseable(out1)) {
        return false;
    }
    if (out0->type != GGML_TYPE_F32 || out1->type != GGML_TYPE_F32 || sw_dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_are_same_shape(out0, sw_dst) || !ggml_are_same_shape(out1, sw_dst) ||
        sw_dst->ne[2] != 1 || sw_dst->ne[3] != 1 || sw_dst->nb[0] != sizeof(float)) {
        return false;
    }

    const ggml_tensor * gate_w = nullptr;
    const ggml_tensor * up_w   = nullptr;
    if (htp_same_tensor_data(out0, gate) && htp_same_tensor_data(out1, up)) {
        gate_w = w0;
        up_w   = w1;
    } else if (htp_same_tensor_data(out0, up) && htp_same_tensor_data(out1, gate)) {
        gate_w = w1;
        up_w   = w0;
    } else {
        return false;
    }

    if (htp_tensors_overlap(sw_dst, act) || htp_tensors_overlap(sw_dst, gate_w) || htp_tensors_overlap(sw_dst, up_w)) {
        return false;
    }
    if (htp_session_tensor_is_extended(sess, sw_dst)) {
        return false;
    }

    // For multi-chunk wide dense FFNs (n_ff > n_chunk), prefer reserving 4 HMX output tile
    // buffers (two {gate, up} pairs) in VTCM so hmx_mm_nx_swiglu_2d_f32 runs the 4-slot
    // zero-bubble pipeline (overlapping HVX SwiGLU+store of chunk i-1 with BOTH G_i and U_i
    // HMX computes back-to-back). Preserve m_chunk unchanged and trim n_chunk by at most a few
    // 32-col tiles if needed; fall back to 3-slot pipeline if 4 slots would over-trim n_chunk.
    htp_mm_kernel_params new_kp = *kp;
    if (w0->ne[1] > new_kp.n_chunk) {
        const size_t vtcm_budget = htp_session_vtcm_size(sess);
        const bool is_tiled      = (new_kp.tile_size > 0);
        const uint32_t k_dim     = is_tiled
            ? (uint32_t) hex_round_up((size_t) gate_w->ne[0], HTP_MM_HMX_TILE_N_COLS)
            : (uint32_t) act->ne[0];
        if ((k_dim & 31u) != 0u || htp_tensor_get_row_size((int) gate_w->type, k_dim) == 0u) {
            return false;
        }
        const int32_t orig_nc    = (new_kp.n_chunk & ~31);
        const int32_t min_nc_p4  = std::max<int32_t>((int32_t) HTP_MM_HMX_TILE_N_COLS, (orig_nc / 2) & ~31);
        bool fitted = false;
        for (int32_t nc = orig_nc; nc >= min_nc_p4; nc -= (int32_t) HTP_MM_HMX_TILE_N_COLS) {
            struct htp_mm_hmx_vtcm_layout L;
            htp_mm_hmx_vtcm_layout_build(
                &L, HTP_MM_KERNEL_HMX_2D, (int) gate_w->type, k_dim,
                (size_t) new_kp.m_chunk, (size_t) nc, 1u, true,
                (uint32_t) new_kp.n_act_hvx, (uint32_t) new_kp.aligned_tile_size, 0u);
            const size_t off_dst2   = hex_align_up(L.total_bytes, HTP_MM_HMX_TILE_SIZE);
            const size_t off_dst3   = hex_align_up(off_dst2 + L.output_area_bytes, HTP_MM_HMX_TILE_SIZE);
            const size_t total_need = off_dst3 + L.output_area_bytes;
            if (total_need <= vtcm_budget) {
                new_kp.n_chunk   = nc;
                new_kp.vtcm_size = (int32_t) total_need;
                fitted = true;
                break;
            }
        }
        if (!fitted) {
            for (int32_t nc = orig_nc; nc >= (int32_t) HTP_MM_HMX_TILE_N_COLS; nc -= (int32_t) HTP_MM_HMX_TILE_N_COLS) {
                struct htp_mm_hmx_vtcm_layout L;
                htp_mm_hmx_vtcm_layout_build(
                    &L, HTP_MM_KERNEL_HMX_2D, (int) gate_w->type, k_dim,
                    (size_t) new_kp.m_chunk, (size_t) nc, 1u, true,
                    (uint32_t) new_kp.n_act_hvx, (uint32_t) new_kp.aligned_tile_size, 0u);
                const size_t off_dst2   = hex_align_up(L.total_bytes, HTP_MM_HMX_TILE_SIZE);
                const size_t total_need = off_dst2 + L.output_area_bytes;
                if (total_need <= vtcm_budget) {
                    new_kp.n_chunk   = nc;
                    new_kp.vtcm_size = (int32_t) total_need;
                    fitted = true;
                    break;
                }
            }
        }
        if (!fitted) {
            return false;
        }
    }

    nx_op.inputs  = { gate_w, up_w, act };
    nx_op.outputs = { sw_dst };
    nx_op.params[15] = HTP_MM_VARIANT_NX_SWIGLU;
    nx_op.set_kparams(new_kp);
    if (swiglu_op.node) {
        nx_op.fused.push_back(swiglu_op.node);
    }
    for (const auto * f : swiglu_op.fused) {
        nx_op.fused.push_back(f);
    }
    return true;
}

// Helper: find largest (n_chunk_up, n_chunk_dn) fitting VTCM for HTP_MM_VARIANT_FFN_SWIGLU(_SGATE).
static bool htp_solve_ffn_swiglu_vtcm(
        const ggml_hexagon_session * sess,
        const ggml_tensor * gate_w,
        const ggml_tensor * down_w,
        uint32_t m_rows,
        bool has_sgate,
        htp_mm_kernel_params & kp) {
    const size_t vtcm_budget = htp_session_vtcm_size(sess);
    const int wtype_up = (gate_w->type == GGML_TYPE_F32 || gate_w->type == GGML_TYPE_BF16) ? GGML_TYPE_F16 : gate_w->type;
    const int wtype_dn = (down_w->type == GGML_TYPE_F32 || down_w->type == GGML_TYPE_BF16) ? GGML_TYPE_F16 : down_w->type;

    const uint32_t k_up  = (uint32_t) gate_w->ne[0];
    const uint32_t n_ff  = (uint32_t) gate_w->ne[1];
    const uint32_t d_out = (uint32_t) down_w->ne[1];

    uint32_t nc_up = (uint32_t) std::min<int64_t>(kp.n_chunk > 0 ? kp.n_chunk : n_ff, n_ff);
    uint32_t nc_dn = (uint32_t) std::min<int64_t>(kp.down_n_chunk > 0 ? kp.down_n_chunk : d_out, d_out);
    nc_up = (nc_up & ~31u);
    nc_dn = (nc_dn & ~31u);
    if (nc_up < 32u) nc_up = 32u;
    if (nc_dn < 32u) nc_dn = 32u;

    struct htp_mm_hmx_ffn_vtcm_layout F;
    while (true) {
        htp_mm_hmx_ffn_vtcm_layout_build(
            &F, wtype_up, k_up, n_ff, nc_up, true, (uint32_t) kp.n_act_hvx, (uint32_t) kp.aligned_tile_size,
            wtype_dn, nc_dn, true, (uint32_t) kp.down_aligned_tile_size, m_rows, has_sgate);
        if (F.total_bytes <= vtcm_budget) {
            kp.n_chunk      = (int32_t) nc_up;
            kp.down_n_chunk = (int32_t) nc_dn;
            kp.vtcm_size    = (int32_t) F.total_bytes;
            return true;
        }
        // Shrink whichever phase dominates workspace bytes first.
        if (F.L_up.total_bytes >= F.L_dn.total_bytes && nc_up > 32u) {
            nc_up = std::max<uint32_t>(32u, (nc_up / 2u) & ~31u);
        } else if (nc_dn > 32u) {
            nc_dn = std::max<uint32_t>(32u, (nc_dn / 2u) & ~31u);
        } else if (nc_up > 32u) {
            nc_up = std::max<uint32_t>(32u, (nc_up / 2u) & ~31u);
        } else {
            return false;
        }
    }
}

// Fuse HTP_OP_MUL_MAT_NX[NX_SWIGLU] + HTP_OP_MUL_MAT(down_w) -> HTP_OP_MUL_MAT_NX[FFN_SWIGLU].
static bool fuse_ffn_swiglu_down(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (prev.opcode != HTP_OP_MUL_MAT_NX || prev.params[15] != HTP_MM_VARIANT_NX_SWIGLU ||
        prev.inputs.size() != 3 || prev.outputs.size() != 1) {
        return false;
    }
    if (cur.opcode != HTP_OP_MUL_MAT || cur.params[15] != HTP_MM_VARIANT_NONE ||
        cur.inputs.size() != 2 || cur.outputs.size() != 1) {
        return false;
    }
    if (htp_session_mdev_count(sess) > 1) {
        return false;
    }

    const ggml_tensor * gate_w = prev.inputs[0];
    const ggml_tensor * up_w   = prev.inputs[1];
    const ggml_tensor * act    = prev.inputs[2];
    const ggml_tensor * sw_out = prev.outputs[0];

    const ggml_tensor * down_w = cur.inputs[0];
    const ggml_tensor * sw_in  = cur.inputs[1];
    const ggml_tensor * dst    = cur.outputs[0];
    if (!gate_w || !up_w || !act || !sw_out || !down_w || !sw_in || !dst) {
        return false;
    }
    if (!ggml_hexagon_tensor_is_fuseable(sw_out)) {
        return false;
    }
    if (!htp_same_tensor_data(sw_in, sw_out) ||
        !ggml_are_same_shape(sw_in, sw_out) ||
        !ggml_are_same_stride(sw_in, sw_out)) {
        return false;
    }

    htp_mm_kernel_params prev_kp = *prev.kparams<htp_mm_kernel_params>();
    const htp_mm_kernel_params * cur_kp = cur.kparams<htp_mm_kernel_params>();
    if (prev_kp.n_hmx == 0 || cur_kp->n_hmx == 0 ||
        prev_kp.pipeline == 0 || cur_kp->pipeline == 0 ||
        prev_kp.tile_size <= 0 || cur_kp->tile_size <= 0 ||
        cur_kp->kernel_type != HTP_MM_KERNEL_HMX_2D) {
        return false;
    }

    const int64_t k_up  = gate_w->ne[0];
    const int64_t n_ff  = gate_w->ne[1];
    const int64_t d_out = down_w->ne[1];
    const int64_t m     = act->ne[1] * act->ne[2] * act->ne[3];
    if (m <= 0 || m > HTP_MM_HMX_TILE_N_ROWS) {
        return false;
    }
    if (gate_w->type == GGML_TYPE_F32 || gate_w->type == GGML_TYPE_BF16 ||
        down_w->type == GGML_TYPE_F32 || down_w->type == GGML_TYPE_BF16) {
        return false;
    }
    const int tile_k_up = htp_tensor_get_tile_k(gate_w->type);
    const int tile_k_dn = htp_tensor_get_tile_k(down_w->type);
    if (tile_k_up <= 0 || tile_k_dn <= 0 || (k_up % tile_k_up) != 0 || (n_ff % tile_k_dn) != 0) {
        return false;
    }
    if (down_w->ne[0] != n_ff || down_w->ne[2] != 1 || down_w->ne[3] != 1 ||
        (k_up & 31) != 0 || (n_ff & 31) != 0 || (d_out & 31) != 0 ||
        act->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        dst->ne[0] != d_out || dst->ne[1] != m || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }
    if (htp_session_tensor_is_extended(sess, dst) || htp_session_tensor_is_extended(sess, act)) {
        return false;
    }
    if (htp_tensors_overlap(dst, act) || htp_tensors_overlap(dst, gate_w) ||
        htp_tensors_overlap(dst, up_w) || htp_tensors_overlap(dst, down_w)) {
        return false;
    }

    prev_kp.down_n_chunk           = cur_kp->n_chunk;
    prev_kp.down_tile_size         = cur_kp->tile_size;
    prev_kp.down_aligned_tile_size = cur_kp->aligned_tile_size;
    if (!htp_solve_ffn_swiglu_vtcm(sess, gate_w, down_w, (uint32_t) m, /*has_sgate=*/ false, prev_kp)) {
        return false;
    }
    // Keep FFN_SWIGLU single-chunk on phase-1 (up/gate) so VTCM shrinking cannot re-introduce
    // multi-chunk non-pipelined HMX stalls.
    if (prev_kp.n_chunk < n_ff) {
        return false;
    }

    prev.inputs  = { gate_w, up_w, down_w, act };
    prev.outputs = { dst };
    prev.params[15] = HTP_MM_VARIANT_FFN_SWIGLU;
    prev.set_kparams(prev_kp);
    if (cur.node) {
        prev.fused.push_back(cur.node);
    }
    for (const auto * f : cur.fused) {
        prev.fused.push_back(f);
    }
    return true;
}

// Fuse standalone HTP_OP_GLU_SWIGLU + HTP_OP_MUL_MAT -> HTP_OP_MUL_MAT[HTP_MM_VARIANT_SWIGLU_MM].
// Covers HVX decode (m=1..3), dense FFNs, and any fallback when up/gate were not NX-fused.
static bool fuse_swiglu_mul_mat(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (prev.opcode != HTP_OP_GLU_SWIGLU || prev.params[15] != HTP_GLU_VARIANT_NONE || prev.outputs.size() != 1) {
        return false;
    }
    if (cur.opcode != HTP_OP_MUL_MAT || cur.params[15] != HTP_MM_VARIANT_NONE ||
        cur.inputs.size() != 2 || cur.outputs.size() != 1) {
        return false;
    }

    const ggml_tensor * gate = nullptr, * up = nullptr, * swiglu_out = nullptr, * paired_src = nullptr;
    ggml_tensor gate_dummy {}, up_dummy {};
    if (!htp_extract_swiglu_tensors(prev, gate, up, swiglu_out, paired_src, gate_dummy, up_dummy)) {
        return false;
    }

    const ggml_tensor * down_w = cur.inputs[0];
    const ggml_tensor * act    = cur.inputs[1];
    const ggml_tensor * dst    = cur.outputs[0];
    if (!down_w || !act || !dst || !gate || !up || !swiglu_out) {
        return false;
    }
    if (!ggml_hexagon_tensor_is_fuseable(swiglu_out)) {
        return false;
    }
    if ((cur.node && cur.node->src[1] != swiglu_out) ||
        !htp_same_tensor_data(act, swiglu_out) ||
        !ggml_are_same_shape(act, swiglu_out) ||
        !ggml_are_same_stride(act, swiglu_out)) {
        return false;
    }
    if (gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 ||
        act->type != GGML_TYPE_F32  || dst->type != GGML_TYPE_F32 ||
        gate->nb[0] != sizeof(float) || up->nb[0] != sizeof(float) ||
        gate->ne[2] != 1 || gate->ne[3] != 1 || up->ne[2] != 1 || up->ne[3] != 1 ||
        down_w->ne[2] != 1 || down_w->ne[3] != 1 ||
        !ggml_are_same_shape(gate, act) || !ggml_are_same_shape(up, act)) {
        return false;
    }

    const bool gate_ext = paired_src ? htp_session_tensor_is_extended(sess, paired_src)
                                     : (htp_session_tensor_is_extended(sess, gate) ||
                                        htp_session_tensor_is_extended(sess, up));
    if (gate_ext || htp_tensors_overlap(dst, down_w)) {
        return false;
    }
    const bool ov_gate_up = paired_src ? htp_tensors_overlap(dst, paired_src)
                                       : (htp_tensors_overlap(dst, gate) || htp_tensors_overlap(dst, up));

    htp_mm_kernel_params kparams = *cur.kparams<htp_mm_kernel_params>();
    if (kparams.n_hmx > 0) {
        if (kparams.kernel_type != HTP_MM_KERNEL_HMX_2D || ov_gate_up) {
            return false;
        }
    } else {
        if (!ggml_hexagon_tensor_is_tiled(down_w) ||
            (kparams.kernel_type != HTP_MM_KERNEL_HVX_QUANT_ROW &&
             kparams.kernel_type != HTP_MM_KERNEL_HVX_QUANT_BLOCK)) {
            return false;
        }
        if (ov_gate_up && htp_session_mdev_count(sess) > 1) {
            return false;
        }
        const uint32_t act_nrows = (uint32_t) (act->ne[1] * act->ne[2] * act->ne[3]);
        if (kparams.m_chunk > 0 && (uint32_t) kparams.m_chunk < act_nrows) {
            return false;
        }
        const uint32_t n_hvx = kparams.n_hvx;
        if (n_hvx == 0 || act_nrows == 0) {
            return false;
        }
        const int wtype = (down_w->type == GGML_TYPE_F32 || down_w->type == GGML_TYPE_BF16)
                          ? GGML_TYPE_F16 : down_w->type;
        struct htp_mm_hvx_vtcm_layout L;
        htp_mm_hvx_vtcm_layout_build(&L, kparams.kernel_type, wtype, (uint32_t) act->ne[0], act_nrows, n_hvx,
                                     dst->nb[1], down_w->nb[1], kparams.act_row_size, 0, kparams.n_prefetch, false, false);
        const size_t stage_bytes = htp_mm_hvx_swiglu_stage_bytes((uint32_t) act->ne[0], act_nrows, n_hvx);
        const size_t fused_vtcm  = L.off_act + L.act_bytes + std::max(L.src0_bytes, stage_bytes);
        if (fused_vtcm > htp_session_vtcm_size(sess)) {
            return false;
        }
        kparams.vtcm_size = (int32_t) fused_vtcm;
    }

    if (paired_src) {
        gate = prev.add_dummy(gate_dummy);
        up   = prev.add_dummy(up_dummy);
    }

    prev.opcode  = HTP_OP_MUL_MAT;
    prev.inputs  = { down_w, gate, nullptr, up };
    prev.outputs = { dst };
    memcpy(prev.params, cur.params, sizeof(prev.params));
    prev.params[15] = HTP_MM_VARIANT_SWIGLU_MM;
    prev.set_kparams(kparams);
    if (cur.node) {
        prev.fused.push_back(cur.node);
    }
    return true;
}

// Fuse HTP_OP_MUL_MAT(w, act) + HTP_OP_UNARY_SIGMOID -> HTP_OP_MUL_MAT[HTP_MM_VARIANT_SIGMOID].
// Eliminates 40x tiny [1, m] sigmoid dispatches (shared_expert_gate_sigmoid) across all batch sizes.
static bool fuse_mul_mat_sigmoid(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (prev.opcode != HTP_OP_MUL_MAT || prev.params[15] != HTP_MM_VARIANT_NONE ||
        prev.inputs.size() != 2 || prev.outputs.size() != 1) {
        return false;
    }
    if (cur.opcode != HTP_OP_UNARY_SIGMOID || cur.params[15] != HTP_UNARY_VARIANT_NONE ||
        cur.inputs.size() != 1 || cur.outputs.size() != 1) {
        return false;
    }

    const auto * kp = prev.kparams<htp_mm_kernel_params>();
    if (kp->n_hmx != 0) {
        return false;
    }

    const ggml_tensor * w      = prev.inputs[0];
    const ggml_tensor * act    = prev.inputs[1];
    const ggml_tensor * mm_out = prev.outputs[0];
    const ggml_tensor * sg_in  = cur.inputs[0];
    const ggml_tensor * dst    = cur.outputs[0];
    if (!w || !act || !mm_out || !sg_in || !dst) {
        return false;
    }
    if (!ggml_hexagon_tensor_is_fuseable(mm_out)) {
        return false;
    }
    if (mm_out->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        w->ne[2] != 1 || w->ne[3] != 1 || act->ne[2] != 1 || act->ne[3] != 1 ||
        dst->ne[2] != 1 || dst->ne[3] != 1 || dst->nb[0] != sizeof(float)) {
        return false;
    }
    if (!htp_same_tensor_data(sg_in, mm_out) ||
        !ggml_are_same_shape(sg_in, mm_out) || !ggml_are_same_stride(sg_in, mm_out) ||
        !ggml_are_same_shape(dst, mm_out)   || !ggml_are_same_stride(dst, mm_out)) {
        return false;
    }
    if (htp_session_tensor_is_extended(sess, dst)) {
        return false;
    }
    if (htp_tensors_overlap(dst, w) || htp_tensors_overlap(dst, act)) {
        return false;
    }

    prev.outputs    = { dst };
    prev.params[15] = HTP_MM_VARIANT_SIGMOID;
    if (cur.node) {
        prev.fused.push_back(cur.node);
    }
    return true;
}

// Second-stage pair fusion:
//   HTP_OP_MUL_MAT_NX[FFN_SWIGLU](gate_w, up_w, down_w, cur -> ffn_sh)
// + HTP_OP_MUL_MAT[SIGMOID](gate_inp_w [K,1], cur -> shared_gate [1,M])
// -> HTP_OP_MUL_MAT_NX[FFN_SWIGLU_SGATE](gate_w, up_w, down_w, cur, gate_inp_w -> ffn_sh, shared_gate).
bool htp_fusion_try_fuse_ffn_sgate(const struct ggml_hexagon_session * sess, struct htp_opnode & ffn_op, const struct htp_opnode & sg_op) {
    if (!opt_opfusion || !htp_fusion_enabled(HTP_FUSE_MUL_MAT_NX) || !htp_fusion_enabled(HTP_FUSE_SWIGLU_MUL_MAT_ID)) {
        return false;
    }
    if ((ffn_op.node && strstr(ffn_op.node->name, "/q4_nf") != nullptr) ||
        (sg_op.node && strstr(sg_op.node->name, "/q4_nf") != nullptr)) {
        return false;
    }
    if (ffn_op.opcode != HTP_OP_MUL_MAT_NX || ffn_op.params[15] != HTP_MM_VARIANT_FFN_SWIGLU ||
        ffn_op.inputs.size() != 4 || ffn_op.outputs.size() != 1) {
        return false;
    }
    if (sg_op.opcode != HTP_OP_MUL_MAT || sg_op.params[15] != HTP_MM_VARIANT_SIGMOID ||
        sg_op.inputs.size() != 2 || sg_op.outputs.size() != 1) {
        return false;
    }
    if (htp_session_mdev_count(sess) > 1) {
        return false;
    }

    const ggml_tensor * gate_w  = ffn_op.inputs[0];
    const ggml_tensor * up_w    = ffn_op.inputs[1];
    const ggml_tensor * down_w  = ffn_op.inputs[2];
    const ggml_tensor * act     = ffn_op.inputs[3];
    const ggml_tensor * ffn_dst = ffn_op.outputs[0];

    const ggml_tensor * sgate_w = sg_op.inputs[0];
    const ggml_tensor * sg_act  = sg_op.inputs[1];
    const ggml_tensor * sg_dst  = sg_op.outputs[0];
    if (!gate_w || !up_w || !down_w || !act || !ffn_dst || !sgate_w || !sg_act || !sg_dst) {
        return false;
    }
    if (sgate_w->type != GGML_TYPE_F32 || sgate_w->ne[0] != gate_w->ne[0] ||
        sgate_w->ne[1] != 1 || sgate_w->ne[2] != 1 || sgate_w->ne[3] != 1 ||
        sgate_w->nb[0] != sizeof(float)) {
        return false;
    }
    if (!htp_same_tensor_data(sg_act, act) ||
        !ggml_are_same_shape(sg_act, act) || !ggml_are_same_stride(sg_act, act)) {
        return false;
    }
    const int64_t m = act->ne[1] * act->ne[2] * act->ne[3];
    if (m <= 0 || m > HTP_MM_HMX_TILE_N_ROWS ||
        sg_dst->type != GGML_TYPE_F32 || sg_dst->ne[0] != 1 || sg_dst->ne[1] != m ||
        sg_dst->ne[2] != 1 || sg_dst->ne[3] != 1) {
        return false;
    }
    // sgate_w is loaded solely via 64-bit DMA64 (dma_queue_push in hmx_mm_ffn_swiglu_2d_f32),
    // so DMA64-extended weight buffers are safe. sg_dst is written directly by HVX and must
    // remain within the 32-bit DSP VA window.
    if (htp_session_tensor_is_extended(sess, sg_dst)) {
        return false;
    }
    if (htp_tensors_overlap(sg_dst, ffn_dst) || htp_tensors_overlap(sg_dst, act) ||
        htp_tensors_overlap(sg_dst, sgate_w) || htp_tensors_overlap(ffn_dst, sgate_w)) {
        return false;
    }

    htp_mm_kernel_params kp = *ffn_op.kparams<htp_mm_kernel_params>();
    if (!htp_solve_ffn_swiglu_vtcm(sess, gate_w, down_w, (uint32_t) m, /*has_sgate=*/ true, kp)) {
        return false;
    }
    if (kp.n_chunk < gate_w->ne[1]) {
        return false;
    }

    ffn_op.inputs.push_back(sgate_w);
    ffn_op.outputs.push_back(sg_dst);
    ffn_op.params[15] = HTP_MM_VARIANT_FFN_SWIGLU_SGATE;
    ffn_op.set_kparams(kp);
    if (sg_op.node) {
        ffn_op.fused.push_back(sg_op.node);
    }
    for (const auto * f : sg_op.fused) {
        ffn_op.fused.push_back(f);
    }
    return true;
}

bool htp_fusion_try_fuse_top_k_mask(const struct ggml_hexagon_session * sess, struct htp_opnode * ops, unsigned int & n_ops, const uint32_t * op_flags) {
    if (!opt_opfusion || !htp_fusion_enabled(HTP_FUSE_TOP_K_MASK)) return false;
    if (n_ops < 4) return false;

    const unsigned int base = n_ops - 4;
    for (unsigned int k = base; k < n_ops; ++k) {
        if (op_flags[k] != 0) return false;
        if (ops[k].node && strstr(ops[k].node->name, "/q4_nf") != nullptr) return false;
    }

    const htp_opnode & op_a   = ops[base + 0];
    const htp_opnode & op_b   = ops[base + 1];
    const htp_opnode & op_sr  = ops[base + 2];
    const htp_opnode & op_add = ops[base + 3];

    if (op_add.opcode != HTP_OP_ADD || op_add.params[15] != HTP_BINARY_VARIANT_NONE ||
        op_add.inputs.size() != 2 || op_add.outputs.size() != 1 || !op_add.fused.empty() ||
        !op_add.node || op_add.node->op != GGML_OP_ADD) {
        return false;
    }
    if (op_sr.opcode != HTP_OP_SET_ROWS || op_sr.inputs.size() != 3 || op_sr.outputs.size() != 1 ||
        !op_sr.fused.empty() || !op_sr.node || op_sr.node->op != GGML_OP_SET_ROWS) {
        return false;
    }
    if (op_a.opcode != HTP_OP_FILL || op_a.outputs.size() != 1 || !op_a.fused.empty() ||
        !op_a.node || op_a.node->op != GGML_OP_FILL ||
        op_b.opcode != HTP_OP_FILL || op_b.outputs.size() != 1 || !op_b.fused.empty() ||
        !op_b.node || op_b.node->op != GGML_OP_FILL) {
        return false;
    }

    float val_a = 1.0f;
    float val_b = 1.0f;
    memcpy(&val_a, &op_a.params[0], sizeof(float));
    memcpy(&val_b, &op_b.params[0], sizeof(float));

    const htp_opnode * op_zeros = nullptr;
    const htp_opnode * op_ninf  = nullptr;
    if (val_a == 0.0f && std::isinf(val_b) && val_b < 0.0f) {
        op_zeros = &op_a;
        op_ninf  = &op_b;
    } else if (val_b == 0.0f && std::isinf(val_a) && val_a < 0.0f) {
        op_zeros = &op_b;
        op_ninf  = &op_a;
    } else {
        return false;
    }

    const ggml_tensor * zeros_t = op_zeros->node;
    const ggml_tensor * ninf_t  = op_ninf->node;
    const ggml_tensor * sr_t    = op_sr.node;
    const ggml_tensor * add_t   = op_add.node;

    if (!ggml_hexagon_tensor_is_fuseable(zeros_t) ||
        !ggml_hexagon_tensor_is_fuseable(ninf_t)  ||
        !ggml_hexagon_tensor_is_fuseable(sr_t)) {
        return false;
    }

    // SET_ROWS(src0=zeros, src1=top_k_3d, src2=view1(ninf_t)); ggml collapses view_src to root ninf_t.
    if (sr_t->src[0] != zeros_t || !sr_t->src[1] || !sr_t->src[2] || sr_t->view_src != ninf_t) {
        return false;
    }
    const ggml_tensor * top_k_3d = sr_t->src[1];
    const ggml_tensor * view1    = sr_t->src[2];
    if (view1->op != GGML_OP_VIEW || view1->src[0] != ninf_t || view1->view_src != ninf_t || view1->view_offs != 0) {
        return false;
    }

    // ADD(view3(sr_t), kq_mask) (either operand order)
    const ggml_tensor * view3   = nullptr;
    const ggml_tensor * kq_mask = nullptr;
    if (add_t->src[0] && add_t->src[0]->op == GGML_OP_VIEW && add_t->src[0]->src[0] == sr_t && add_t->src[0]->view_src == ninf_t) {
        view3   = add_t->src[0];
        kq_mask = add_t->src[1];
    } else if (add_t->src[1] && add_t->src[1]->op == GGML_OP_VIEW && add_t->src[1]->src[0] == sr_t && add_t->src[1]->view_src == ninf_t) {
        view3   = add_t->src[1];
        kq_mask = add_t->src[0];
    } else {
        return false;
    }
    if (!view3 || !kq_mask || view3->view_offs != 0) {
        return false;
    }

    if ((kq_mask->type != GGML_TYPE_F16 && kq_mask->type != GGML_TYPE_F32) ||
        add_t->type != kq_mask->type || ninf_t->type != kq_mask->type ||
        view1->type != kq_mask->type || view3->type != kq_mask->type) {
        return false;
    }
    if (zeros_t->type != GGML_TYPE_F32 || !ggml_is_contiguous(zeros_t) || zeros_t->ne[0] != 1) {
        return false;
    }
    if (top_k_3d->type != GGML_TYPE_I32 || top_k_3d->nb[0] != sizeof(int32_t) || top_k_3d->ne[3] != 1) {
        return false;
    }

    const int64_t n_kv     = add_t->ne[0];
    const int64_t n_batch  = add_t->ne[1];
    const int64_t n_stream = add_t->ne[3];
    if (add_t->ne[2] != 1 || !ggml_is_contiguous(add_t)) {
        return false;
    }
    if (!ggml_is_contiguous(ninf_t) || !ggml_are_same_shape(ninf_t, add_t)) {
        return false;
    }
    if (!ggml_is_contiguous(view1) ||
        view1->ne[0] != 1 || view1->ne[1] != n_kv || view1->ne[2] != n_batch || view1->ne[3] != n_stream) {
        return false;
    }
    if (!ggml_is_contiguous(view3) || !ggml_are_same_shape(view3, add_t)) {
        return false;
    }
    if (top_k_3d->ne[1] != n_batch || top_k_3d->ne[2] != n_stream ||
        zeros_t->ne[1] != top_k_3d->ne[0] || zeros_t->ne[2] != n_batch || zeros_t->ne[3] != n_stream) {
        return false;
    }
    if (kq_mask->ne[0] != n_kv || kq_mask->ne[2] != 1 ||
        kq_mask->ne[1] <= 0 || kq_mask->ne[3] <= 0 ||
        (n_batch % kq_mask->ne[1]) != 0 || (n_stream % kq_mask->ne[3]) != 0) {
        return false;
    }
    if (htp_tensors_overlap(add_t, kq_mask) || htp_tensors_overlap(add_t, top_k_3d)) {
        return false;
    }

    // Re-express top_k_3d [n_top, n_batch, n_stream, 1] as 4D [n_top, n_batch, 1, n_stream]
    // matching dst so htp_kparams_solve_top_k_mask verifies row-flat addressing for all n_stream >= 1.
    ggml_tensor top_k_view = *top_k_3d;
    top_k_view.ne[0] = top_k_3d->ne[0];
    top_k_view.ne[1] = n_batch;
    top_k_view.ne[2] = 1;
    top_k_view.ne[3] = n_stream;
    top_k_view.nb[0] = sizeof(int32_t);
    top_k_view.nb[1] = top_k_3d->nb[1];
    top_k_view.nb[2] = top_k_3d->nb[1] * (size_t) n_batch;
    top_k_view.nb[3] = n_stream > 1 ? top_k_3d->nb[2] : top_k_view.nb[2];
    top_k_view.extra = (void *) (uintptr_t) (ggml_hexagon_tensor_get_flags(top_k_3d) & ~HTP_TENSOR_FUSEABLE);

    struct htp_top_k_mask_kernel_params kparams{};
    if (!htp_kparams_solve_top_k_mask(sess, kq_mask, &top_k_view, nullptr, nullptr, nullptr, add_t, &kparams)) {
        return false;
    }

    // Optionally absorb up to 2 immediately preceding single-use dead REPEAT ops that only
    // supply shape/type templates for FILL(-inf) and FILL(0) (e.g. zeros_base and tmpl_s).
    unsigned int absorb_base = base;
    const ggml_tensor * ninf_src  = ninf_t->src[0];
    const ggml_tensor * zeros_src = zeros_t->src[0];
    for (int pass = 0; pass < 2 && absorb_base > 0; ++pass) {
        const unsigned int prev = absorb_base - 1;
        if (op_flags[prev] != 0) {
            break;
        }
        const htp_opnode & op_p = ops[prev];
        if (op_p.opcode != HTP_OP_REPEAT || op_p.outputs.size() != 1 || !op_p.fused.empty() ||
            !op_p.node || op_p.node->op != GGML_OP_REPEAT) {
            break;
        }
        if (strstr(op_p.node->name, "/q4_nf") != nullptr) {
            break;
        }
        const ggml_tensor * r_t = op_p.node;
        if (r_t == kq_mask || r_t == top_k_3d || !ggml_hexagon_tensor_is_fuseable(r_t)) {
            break;
        }
        if (r_t != ninf_src && r_t != zeros_src) {
            break;
        }
        absorb_base = prev;
    }

    // Optionally absorb the 5-op Qwen4 QSA block_topk chain immediately before absorb_base:
    //   [absorb_base-5] GET_ROWS(sc_3d, top_blk_2d)      -> top_scores [1, k_blk, n_batch] F32
    //   [absorb_base-4] ARGSORT(top_scores, DESC)        -> order      [k_blk, n_batch] I32
    //   [absorb_base-3] GET_ROWS(top_blk_3d, order)      -> top_blk_sorted [1, k_blk, n_batch] I32
    //   [absorb_base-2] GET_ROWS(blk_cells_2d, sorted)   -> cand_cells [r, k_blk, n_batch] I32
    //   [absorb_base-1] GET_ROWS(cand_cells, pick_s)     -> tk         [1, width, n_batch] I32
    // Eliminates scalar/HVX ARGSORT(514) and 4 GET_ROWS ops, resolving the <=3 special blocks
    // directly inside HTP_OP_TOP_K_MASK (HTP_TOP_K_MASK_BLOCK_PICK).
    bool fused_block_pick = false;
    bool emit_topk        = false;
    const ggml_tensor * emit_topk_dst = nullptr;
    struct htp_top_k_mask_kernel_params bp_kparams{};
    ggml_tensor top_blk_view{};
    ggml_tensor sc_view{};
    ggml_tensor blk_cells_view{};
    ggml_tensor pick_view{};

    if (absorb_base >= 5 && n_stream == 1 && ggml_hexagon_tensor_is_fuseable(top_k_3d)) {
        const unsigned int bp0 = absorb_base - 5;
        bool flags_ok = true;
        for (unsigned int k = bp0; k < absorb_base; ++k) {
            if (op_flags[k] != 0 || !ops[k].fused.empty() || !ops[k].node || ops[k].outputs.size() != 1 ||
                strstr(ops[k].node->name, "/q4_nf") != nullptr ||
                !ggml_hexagon_tensor_is_fuseable(ops[k].node)) {
                flags_ok = false;
                break;
            }
        }
        if (flags_ok &&
            ops[bp0 + 0].opcode == HTP_OP_GET_ROWS && ops[bp0 + 0].node->op == GGML_OP_GET_ROWS &&
            ops[bp0 + 1].opcode == HTP_OP_ARGSORT  && ops[bp0 + 1].node->op == GGML_OP_ARGSORT  &&
            ops[bp0 + 2].opcode == HTP_OP_GET_ROWS && ops[bp0 + 2].node->op == GGML_OP_GET_ROWS &&
            ops[bp0 + 3].opcode == HTP_OP_GET_ROWS && ops[bp0 + 3].node->op == GGML_OP_GET_ROWS &&
            ops[bp0 + 4].opcode == HTP_OP_GET_ROWS && ops[bp0 + 4].node->op == GGML_OP_GET_ROWS) {
            const ggml_tensor * g0 = ops[bp0 + 0].node; // top_scores_raw
            const ggml_tensor * as = ops[bp0 + 1].node; // order
            const ggml_tensor * g1 = ops[bp0 + 2].node; // top_blk_sorted_raw
            const ggml_tensor * g2 = ops[bp0 + 3].node; // cand_cells_raw
            const ggml_tensor * g3 = ops[bp0 + 4].node; // tk_raw

            auto view_root_zero = [](const ggml_tensor * t) -> const ggml_tensor * {
                if (!t) return nullptr;
                return t->view_offs == 0 ? (t->view_src ? t->view_src : t) : nullptr;
            };

            const ggml_tensor * sc_3d        = g0->src[0];
            const ggml_tensor * top_blk_2d   = g0->src[1];
            const ggml_tensor * top_blk_3d   = g1->src[0];
            const ggml_tensor * blk_cells_2d = g2->src[0];
            const ggml_tensor * pick_s       = g3->src[1];
            const ggml_tensor * pick_root    = (pick_s && pick_s->view_src) ? pick_s->view_src : pick_s;

            const bool wiring_ok =
                sc_3d && top_blk_2d && top_blk_3d && blk_cells_2d && pick_s && pick_root &&
                std::strcmp(pick_root->name, "qsa_block_pick_idx") == 0 &&
                view_root_zero(top_k_3d) == g3 &&
                view_root_zero(g3->src[0]) == g2 &&
                view_root_zero(g2->src[1]) == g1 &&
                g1->src[1] == as &&
                view_root_zero(as->src[0]) == g0 &&
                ((const int32_t *) as->op_params)[0] == GGML_SORT_ORDER_DESC &&
                (top_blk_2d->view_src ? top_blk_2d->view_src : top_blk_2d) ==
                (top_blk_3d->view_src ? top_blk_3d->view_src : top_blk_3d) &&
                top_blk_2d->view_offs == top_blk_3d->view_offs &&
                top_blk_2d->data == top_blk_3d->data;

            if (wiring_ok &&
                sc_3d->type == GGML_TYPE_F32 && sc_3d->ne[0] == 1 && sc_3d->ne[2] == n_batch && sc_3d->ne[3] == 1 &&
                sc_3d->nb[0] == sizeof(float) && sc_3d->nb[1] == sizeof(float) &&
                top_blk_2d->type == GGML_TYPE_I32 && top_blk_2d->ne[1] == n_batch && top_blk_2d->ne[2] == 1 && top_blk_2d->ne[3] == 1 &&
                top_blk_2d->nb[0] == sizeof(int32_t) &&
                top_blk_3d->type == GGML_TYPE_I32 && top_blk_3d->ne[0] == 1 && top_blk_3d->ne[1] == top_blk_2d->ne[0] &&
                top_blk_3d->ne[2] == n_batch && top_blk_3d->ne[3] == 1 &&
                top_blk_3d->nb[0] == sizeof(int32_t) && top_blk_3d->nb[1] == sizeof(int32_t) &&
                top_blk_3d->nb[2] == top_blk_2d->nb[1] &&
                blk_cells_2d->type == GGML_TYPE_I32 && blk_cells_2d->ne[1] == sc_3d->ne[1] &&
                blk_cells_2d->ne[2] == 1 && blk_cells_2d->ne[3] == 1 &&
                blk_cells_2d->nb[0] == sizeof(int32_t) && blk_cells_2d->nb[1] == (size_t) blk_cells_2d->ne[0] * sizeof(int32_t) &&
                pick_s->type == GGML_TYPE_I32 && pick_s->ne[0] == top_k_3d->ne[0] &&
                pick_s->ne[1] == n_batch && pick_s->ne[2] == 1 && pick_s->ne[3] == 1 &&
                pick_s->nb[0] == sizeof(int32_t) &&
                !htp_tensors_overlap(add_t, top_blk_2d) && !htp_tensors_overlap(add_t, sc_3d) &&
                !htp_tensors_overlap(add_t, blk_cells_2d) && !htp_tensors_overlap(add_t, pick_s)) {

                top_blk_view = *top_blk_2d;
                top_blk_view.ne[0] = top_blk_2d->ne[0];
                top_blk_view.ne[1] = n_batch;
                top_blk_view.ne[2] = 1;
                top_blk_view.ne[3] = 1;
                top_blk_view.nb[0] = sizeof(int32_t);
                top_blk_view.nb[1] = top_blk_2d->nb[1];
                top_blk_view.nb[2] = top_blk_2d->nb[1] * (size_t) n_batch;
                top_blk_view.nb[3] = top_blk_view.nb[2];
                top_blk_view.extra = (void *) (uintptr_t) (ggml_hexagon_tensor_get_flags(top_blk_2d) & ~HTP_TENSOR_FUSEABLE);

                sc_view = *sc_3d;
                sc_view.ne[0] = sc_3d->ne[1];
                sc_view.ne[1] = n_batch;
                sc_view.ne[2] = 1;
                sc_view.ne[3] = 1;
                sc_view.nb[0] = sizeof(float);
                sc_view.nb[1] = sc_3d->nb[2];
                sc_view.nb[2] = sc_3d->nb[2] * (size_t) n_batch;
                sc_view.nb[3] = sc_view.nb[2];
                sc_view.extra = (void *) (uintptr_t) (ggml_hexagon_tensor_get_flags(sc_3d) & ~HTP_TENSOR_FUSEABLE);

                blk_cells_view = *blk_cells_2d;
                blk_cells_view.ne[0] = blk_cells_2d->ne[0];
                blk_cells_view.ne[1] = blk_cells_2d->ne[1];
                blk_cells_view.ne[2] = 1;
                blk_cells_view.ne[3] = 1;
                blk_cells_view.nb[0] = sizeof(int32_t);
                blk_cells_view.nb[1] = blk_cells_2d->nb[1];
                blk_cells_view.nb[2] = blk_cells_2d->nb[1] * (size_t) blk_cells_2d->ne[1];
                blk_cells_view.nb[3] = blk_cells_view.nb[2];
                blk_cells_view.extra = (void *) (uintptr_t) (ggml_hexagon_tensor_get_flags(blk_cells_2d) & ~HTP_TENSOR_FUSEABLE);

                pick_view = *pick_s;
                pick_view.ne[0] = pick_s->ne[0];
                pick_view.ne[1] = n_batch;
                pick_view.ne[2] = 1;
                pick_view.ne[3] = 1;
                pick_view.nb[0] = sizeof(int32_t);
                pick_view.nb[1] = pick_s->nb[1];
                pick_view.nb[2] = pick_s->nb[1] * (size_t) n_batch;
                pick_view.nb[3] = pick_view.nb[2];
                pick_view.extra = (void *) (uintptr_t) (ggml_hexagon_tensor_get_flags(pick_s) & ~HTP_TENSOR_FUSEABLE);

                if (htp_kparams_solve_top_k_mask(sess, kq_mask, &top_blk_view, &sc_view, &blk_cells_view, &pick_view, add_t, &bp_kparams, /*block_pick=*/true)) {
                    // Check whether top_k_3d or any intermediate view down to g3 is marked OUTPUT
                    // (e.g. DSpine QSA top-k capture). If so, emit resolved cell IDs to dsts[1] = g3.
                    bool need_emit = ((g3->flags & GGML_TENSOR_FLAG_OUTPUT) != 0);
                    for (const ggml_tensor * tv = top_k_3d; tv != nullptr && tv != g3 && !need_emit; tv = tv->src[0]) {
                        if ((tv->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
                            need_emit = true;
                        }
                    }
                    bool emit_ok = true;
                    if (need_emit) {
                        const int64_t width = top_k_3d->ne[0];
                        const bool shape_ok =
                            g3->type == GGML_TYPE_I32 && ggml_is_contiguous(g3) && g3->ne[3] == 1 &&
                            ((g3->ne[0] == width && g3->ne[1] == n_batch && g3->ne[2] == 1) ||
                             (g3->ne[0] == 1 && g3->ne[1] == width && g3->ne[2] == n_batch));
                        emit_ok = shape_ok &&
                            htp_session_mdev_count(sess) <= 1 &&
                            !htp_session_tensor_is_extended(sess, g3) &&
                            !htp_tensors_overlap(g3, add_t) &&
                            !htp_tensors_overlap(g3, kq_mask) &&
                            !htp_tensors_overlap(g3, top_blk_2d) &&
                            !htp_tensors_overlap(g3, sc_3d) &&
                            !htp_tensors_overlap(g3, blk_cells_2d) &&
                            !htp_tensors_overlap(g3, pick_s);
                        if (emit_ok) {
                            bp_kparams.flags |= HTP_TOP_K_MASK_EMIT_TOPK;
                            emit_topk     = true;
                            emit_topk_dst = g3;
                        }
                    }
                    if (emit_ok) {
                        fused_block_pick = true;
                        absorb_base = bp0;
                    }
                }
            }
        }
    }

    const ggml_tensor * first_node = ops[absorb_base].node;
    const ggml_tensor * fused_nodes[12];
    unsigned int n_fused = 0;
    for (unsigned int k = absorb_base + 1; k < n_ops && n_fused < 12; ++k) {
        fused_nodes[n_fused++] = ops[k].node;
    }

    htp_opnode & out = ops[absorb_base];
    out.dummy.clear();
    out.opcode  = HTP_OP_TOP_K_MASK;
    out.node    = first_node;
    if (fused_block_pick && emit_topk && emit_topk_dst != nullptr) {
        out.outputs = { add_t, emit_topk_dst };
    } else {
        out.outputs = { add_t };
    }
    memset(out.params, 0, sizeof(out.params));
    if (fused_block_pick) {
        const ggml_tensor * top_blk_ptr   = out.add_dummy(top_blk_view);
        const ggml_tensor * sc_ptr        = out.add_dummy(sc_view);
        const ggml_tensor * blk_cells_ptr = out.add_dummy(blk_cells_view);
        const ggml_tensor * pick_ptr      = out.add_dummy(pick_view);
        out.inputs = { kq_mask, top_blk_ptr, sc_ptr, blk_cells_ptr, pick_ptr };
        out.params[0] = 1;
        out.set_kparams(bp_kparams);
    } else {
        const ggml_tensor * top_k_ptr = out.add_dummy(top_k_view);
        out.inputs = { kq_mask, top_k_ptr };
        out.set_kparams(kparams);
    }
    out.fused.clear();
    for (unsigned int k = 0; k < n_fused; ++k) {
        out.fused.push_back(fused_nodes[k]);
    }

    n_ops = absorb_base + 1;
    return true;
}

static inline bool htp_is_permute_1023(const ggml_tensor * perm, const ggml_tensor * src) {
    if (!perm || !src || perm->op != GGML_OP_PERMUTE || perm->src[0] != src) {
        return false;
    }
    return perm->ne[0] == src->ne[1] && perm->ne[1] == src->ne[0] &&
           perm->ne[2] == src->ne[2] && perm->ne[3] == src->ne[3] &&
           perm->nb[0] == src->nb[1] && perm->nb[1] == src->nb[0] &&
           perm->nb[2] == src->nb[2] && perm->nb[3] == src->nb[3];
}

// QSA Part B: Collapse block mean-pooling chain:
//   GET_ROWS(k_all, blk_cells) + r*(CONT(VIEW_i)) + (r-1)*ADD + SCALE(1/r)
//   -> 1 HTP_OP_GET_ROWS (HTP_GET_ROWS_KERNEL_MEAN_POOL), eliminating 2*r ops/chain.
bool htp_fusion_try_fuse_qsa_mean_pool(
        const struct ggml_hexagon_session * sess,
        struct htp_opnode * ops,
        unsigned int & n_ops,
        const uint32_t * op_flags) {
    if (!opt_opfusion || !htp_fusion_enabled(HTP_FUSE_QSA_LONGCTX)) return false;
    if (htp_session_mdev_count(sess) > 1) return false;
    if (n_ops < 5) return false; // minimum r=2: 2*2+1 = 5 ops

    const htp_opnode & scale_op = ops[n_ops - 1];
    if (scale_op.opcode != HTP_OP_SCALE || !scale_op.node || scale_op.node->op != GGML_OP_SCALE ||
        scale_op.inputs.size() != 1 || scale_op.outputs.size() != 1) {
        return false;
    }
    float scale = 0.0f;
    float bias  = 0.0f;
    memcpy(&scale, &scale_op.params[0], sizeof(float));
    memcpy(&bias,  &scale_op.params[1], sizeof(float));
    if (bias != 0.0f || !std::isfinite(scale)) {
        return false;
    }

    const ggml_tensor * pooled = scale_op.node;
    if (!pooled || pooled->type != GGML_TYPE_F32 || !ggml_is_contiguous(pooled)) {
        return false;
    }

    // Walk back from n_ops - 2 through alternating (ADD, CONT) pairs to discover r.
    const htp_opnode & last_add = ops[n_ops - 2];
    if (last_add.opcode != HTP_OP_ADD || last_add.params[15] != HTP_BINARY_VARIANT_NONE ||
        !last_add.node || last_add.node->op != GGML_OP_ADD ||
        last_add.inputs.size() != 2 || last_add.outputs.size() != 1 ||
        last_add.node != scale_op.node->src[0]) {
        return false;
    }

    // Determine r from the first CONT(VIEW)'s view_src -> RESHAPE_4D (members_4d->ne[1]).
    const ggml_tensor * last_slice = nullptr;
    if (n_ops >= 3 && ops[n_ops - 3].opcode == HTP_OP_CPY && ops[n_ops - 3].node &&
        ops[n_ops - 3].node->op == GGML_OP_CONT && ops[n_ops - 3].outputs.size() == 1) {
        last_slice = ops[n_ops - 3].node;
    }
    if (!last_slice) {
        return false;
    }
    const ggml_tensor * last_view = last_slice->src[0];
    if (!last_view || last_view->op != GGML_OP_VIEW || !last_view->src[0]) {
        return false;
    }
    const ggml_tensor * members_4d  = last_view->src[0];
    const ggml_tensor * members_raw = last_view->view_src;
    if (!members_4d || !members_raw || members_4d->op != GGML_OP_RESHAPE ||
        members_4d->src[0] != members_raw || members_4d->view_src != members_raw ||
        members_4d->view_offs != 0) {
        return false;
    }
    const int64_t r = members_4d->ne[1];
    if (r < 2 || r > (int64_t) HTP_QSA_POOL_MAX_R) {
        return false;
    }

    const unsigned int chain_len = (unsigned int) (2 * r + 1);
    if (n_ops < chain_len) {
        return false;
    }
    const unsigned int base = n_ops - chain_len;

    for (unsigned int i = base; i < n_ops; ++i) {
        if (op_flags[i] != 0) return false;
        if (ops[i].node && strstr(ops[i].node->name, "/q4_nf") != nullptr) return false;
    }

    const htp_opnode & gr_op = ops[base];
    if (gr_op.opcode != HTP_OP_GET_ROWS || !gr_op.node || gr_op.node->op != GGML_OP_GET_ROWS ||
        gr_op.inputs.size() != 2 || gr_op.outputs.size() != 1) {
        return false;
    }
    if (gr_op.node != members_raw) return false;
    if (!ggml_hexagon_tensor_is_fuseable(members_raw) || !ggml_hexagon_tensor_is_fuseable(members_4d)) {
        return false;
    }

    const ggml_tensor * k_all     = gr_op.node->src[0];
    const ggml_tensor * blk_cells = gr_op.node->src[1];
    if (!k_all || !blk_cells) return false;

    const int64_t D = members_4d->ne[0];
    if (D <= 0 || k_all->ne[0] != D ||
        members_4d->ne[2] != pooled->ne[1] || members_4d->ne[3] != pooled->ne[2] || pooled->ne[3] != 1) {
        return false;
    }

    auto verify_slice = [&](const htp_opnode & cont_op, int64_t m) -> const ggml_tensor * {
        if (cont_op.opcode != HTP_OP_CPY || !cont_op.node || cont_op.node->op != GGML_OP_CONT ||
            cont_op.inputs.size() != 1 || cont_op.outputs.size() != 1) {
            return nullptr;
        }
        const ggml_tensor * v  = cont_op.node->src[0];
        const ggml_tensor * sl = cont_op.node;
        if (!v || !sl || v->op != GGML_OP_VIEW || v->src[0] != members_4d || v->view_src != members_raw) {
            return nullptr;
        }
        if (v->view_offs != (size_t) m * members_4d->nb[1]) {
            return nullptr;
        }
        if (v->ne[0] != D || v->ne[1] != members_4d->ne[2] || v->ne[2] != members_4d->ne[3] || v->ne[3] != 1 ||
            v->nb[0] != members_4d->nb[0] || v->nb[1] != members_4d->nb[2] || v->nb[2] != members_4d->nb[3]) {
            return nullptr;
        }
        if (!ggml_hexagon_tensor_is_fuseable(v) || !ggml_hexagon_tensor_is_fuseable(sl)) {
            return nullptr;
        }
        if (!ggml_are_same_shape(sl, pooled) || sl->type != GGML_TYPE_F32 || !ggml_is_contiguous(sl)) {
            return nullptr;
        }
        return sl;
    };

    const ggml_tensor * acc = verify_slice(ops[base + 1], 0);
    if (!acc) return false;

    for (int64_t m = 1; m < r; ++m) {
        const ggml_tensor * sl = verify_slice(ops[base + (unsigned int) (2 * m)], m);
        if (!sl) return false;

        const htp_opnode & add_op = ops[base + (unsigned int) (2 * m + 1)];
        if (add_op.opcode != HTP_OP_ADD || add_op.params[15] != HTP_BINARY_VARIANT_NONE ||
            !add_op.node || add_op.node->op != GGML_OP_ADD ||
            add_op.inputs.size() != 2 || add_op.outputs.size() != 1) {
            return false;
        }
        const bool match_fwd = (add_op.node->src[0] == acc && add_op.node->src[1] == sl);
        const bool match_rev = (add_op.node->src[0] == sl  && add_op.node->src[1] == acc);
        if (!match_fwd && !match_rev) return false;

        const ggml_tensor * sum_out = add_op.node;
        if (!ggml_hexagon_tensor_is_fuseable(sum_out) ||
            !ggml_are_same_shape(sum_out, pooled) || sum_out->type != GGML_TYPE_F32) {
            return false;
        }
        acc = sum_out;
    }

    if (scale_op.node->src[0] != acc) return false;
    if (htp_tensors_overlap(pooled, k_all) || htp_tensors_overlap(pooled, blk_cells)) {
        return false;
    }

    struct htp_get_rows_kernel_params kparams;
    if (!htp_kparams_solve_get_rows_mean_pool(sess, k_all, blk_cells, pooled, (uint32_t) r, scale, &kparams)) {
        return false;
    }

    htp_opnode & out = ops[base];
    out.dummy.clear();
    out.opcode  = HTP_OP_GET_ROWS;
    out.node    = scale_op.node;
    out.inputs  = { k_all, blk_cells };
    out.outputs = { pooled };
    memset(out.params, 0, sizeof(out.params));
    out.set_kparams(kparams);
    out.fused.clear();
    for (unsigned int i = base + 1; i < n_ops; ++i) {
        if (ops[i].node && out.fused.size() < HTP_OP_MAX_FUSED) {
            out.fused.push_back(ops[i].node);
        }
    }

    n_ops = base + 1;
    return true;
}

// QSA Part A (stage 1): Collapse Qwen4 QSA block scoring chain:
//   [optional CONT(q)] + MUL_MAT(K, Q) + RELU_INPLACE + CONT(PERMUTE(1,0,2,3)) + SUM_ROWS
//   -> 1 HTP_OP_LIGHTNING_INDEXER (UNIT_WEIGHTS | NO_MASK; HMX or HVX accelerated).
// Trailing ADD(bias) is absorbed in stage 2 by fuse_lightning_indexer_add().
bool htp_fusion_try_fuse_qsa_lightning_indexer(
        const struct ggml_hexagon_session * sess,
        struct htp_opnode * ops,
        unsigned int & n_ops,
        const uint32_t * op_flags) {
    if (!opt_opfusion || !htp_fusion_enabled(HTP_FUSE_QSA_LONGCTX) || opt_li_select < 1) return false;
    if (htp_session_mdev_count(sess) > 1) return false;
    if (n_ops < 4) return false;

    const unsigned int base4 = n_ops - 4u;
    for (unsigned int i = base4; i < n_ops; ++i) {
        if (op_flags[i] != 0) return false;
        if (ops[i].node && strstr(ops[i].node->name, "/q4_nf") != nullptr) return false;
    }

    const htp_opnode & mm_op   = ops[base4 + 0];
    const htp_opnode & relu_op = ops[base4 + 1];
    const htp_opnode & perm_op = ops[base4 + 2];
    const htp_opnode & sum_op  = ops[base4 + 3];

    if (mm_op.opcode != HTP_OP_MUL_MAT || !mm_op.node || mm_op.node->op != GGML_OP_MUL_MAT ||
        mm_op.inputs.size() != 2 || mm_op.outputs.size() != 1) return false;
    if (relu_op.opcode != HTP_OP_UNARY_RELU || !relu_op.node || relu_op.node->op != GGML_OP_UNARY ||
        relu_op.inputs.size() != 1 || relu_op.outputs.size() != 1) return false;
    if (perm_op.opcode != HTP_OP_CPY || !perm_op.node || perm_op.node->op != GGML_OP_CONT ||
        perm_op.inputs.size() != 1 || perm_op.outputs.size() != 1) return false;
    if (sum_op.opcode != HTP_OP_SUM_ROWS || sum_op.params[15] != 0 ||
        !sum_op.node || sum_op.node->op != GGML_OP_SUM_ROWS ||
        sum_op.inputs.size() != 1 || sum_op.outputs.size() != 1) return false;

    // Use uncollapsed graph tensors (htp_opnode_collapse may flatten unary/matmul dims into dummies).
    const ggml_tensor * k_in      = mm_op.node->src[0];
    const ggml_tensor * q_in      = mm_op.node->src[1];
    const ggml_tensor * mm_out    = mm_op.node;
    const ggml_tensor * relu_in   = relu_op.node->src[0];
    const ggml_tensor * relu_out  = relu_op.node;
    const ggml_tensor * perm_view = perm_op.node->src[0];
    const ggml_tensor * perm_cont = perm_op.node;
    const ggml_tensor * sum_out   = sum_op.node;
    if (!k_in || !q_in || !mm_out || !relu_in || !relu_out || !perm_view || !perm_cont || !sum_out) return false;

    if (!ggml_hexagon_tensor_is_fuseable(mm_out) ||
        !ggml_hexagon_tensor_is_fuseable(relu_out) ||
        !ggml_hexagon_tensor_is_fuseable(perm_view) ||
        !ggml_hexagon_tensor_is_fuseable(perm_cont)) {
        return false;
    }

    // Verify exact chain: mm_out -> [optional single-use RESHAPE_4D] -> relu -> permute(1,0,2,3) -> cont -> sum_rows.
    const bool has_mm4d = (relu_in != mm_out);
    if (has_mm4d) {
        if (relu_in->op != GGML_OP_RESHAPE || relu_in->src[0] != mm_out || relu_in->view_src != mm_out ||
            relu_in->view_offs != 0 || !ggml_hexagon_tensor_is_fuseable(relu_in)) {
            return false;
        }
    }
    if (!htp_is_permute_1023(perm_view, relu_out)) return false;
    if (sum_op.node->src[0] != perm_cont) return false;

    if ((k_in->type != GGML_TYPE_F32 && k_in->type != GGML_TYPE_F16) || q_in->type != GGML_TYPE_F32 ||
        mm_out->type != GGML_TYPE_F32 || sum_out->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous_rows(k_in) || !ggml_is_contiguous(q_in) || !ggml_is_contiguous(sum_out)) {
        return false;
    }

    // Determine effective 4D layout for both Case A1 (main QSA) and Case A2 (tree_dirty):
    //   relu_out shape: [n_kv, n_head, d2, d3]
    //   Case A1: K=[D, n_kv, n_stream, 1], Q=[D, n_head*n_tps, n_stream, 1], relu=[n_kv, n_head, n_tps, n_stream]
    //   Case A2: K=[D, n_kv, n_tps, 1],    Q=[D, n_head, n_tps, 1],          relu=[n_kv, n_head, n_tps, 1]
    const int64_t D      = k_in->ne[0];
    const int64_t n_kv   = relu_out->ne[0];
    const int64_t n_head = relu_out->ne[1];
    if (D <= 0 || n_kv <= 0 || n_head <= 0 || q_in->ne[0] != D || k_in->ne[1] != n_kv || k_in->ne[3] != 1) {
        return false;
    }

    int64_t n_tps_eff    = 0;
    int64_t n_stream_eff = 0;
    if (has_mm4d) {
        // Case A1: mm_out = [n_kv, n_head*n_tps, n_stream, 1], relu = [n_kv, n_head, n_tps, n_stream]
        n_tps_eff    = relu_out->ne[2];
        n_stream_eff = relu_out->ne[3];
        if (n_tps_eff <= 0 || n_stream_eff <= 0 ||
            k_in->ne[2] != n_stream_eff ||
            q_in->ne[1] != n_head * n_tps_eff || q_in->ne[2] != n_stream_eff || q_in->ne[3] != 1) {
            return false;
        }
    } else {
        // Case A2 (or Case A1 with n_tps==1, n_stream==1): relu = [n_kv, n_head, n_s, 1]
        if (relu_out->ne[3] != 1 || q_in->ne[3] != 1 ||
            q_in->ne[1] != n_head || k_in->ne[2] != relu_out->ne[2] || q_in->ne[2] != relu_out->ne[2]) {
            return false;
        }
        n_tps_eff    = 1;
        n_stream_eff = relu_out->ne[2];
    }

    // Optional absorption of redundant CONT(q) immediately preceding MUL_MAT:
    //   q_cont = CONT(q_orig) -> q_in = RESHAPE_3D(q_cont) -> MUL_MAT(k_in, q_in).
    unsigned int base = base4;
    const ggml_tensor * q_base = q_in;
    if (base4 >= 1 && op_flags[base4 - 1] == 0) {
        const htp_opnode & qc_op = ops[base4 - 1];
        if (qc_op.opcode == HTP_OP_CPY && qc_op.node && qc_op.node->op == GGML_OP_CONT &&
            strstr(qc_op.node->name, "/q4_nf") == nullptr &&
            qc_op.inputs.size() == 1 && qc_op.outputs.size() == 1) {
            const ggml_tensor * q_orig = qc_op.node->src[0];
            const ggml_tensor * q_cont = qc_op.node;
            if (q_orig && q_cont && q_orig->type == GGML_TYPE_F32 && ggml_is_contiguous(q_orig) &&
                q_in->op == GGML_OP_RESHAPE && q_in->src[0] == q_cont && q_in->view_src == q_cont &&
                q_in->view_offs == 0 && ggml_hexagon_tensor_is_fuseable(q_cont) &&
                ggml_hexagon_tensor_is_fuseable(q_in) &&
                ggml_nelements(q_orig) == D * n_head * n_tps_eff * n_stream_eff) {
                q_base = q_orig;
                base   = base4 - 1u;
            }
        }
    }

    ggml_tensor q_4d = *q_base;
    q_4d.ne[0] = D;
    q_4d.ne[1] = n_head;
    q_4d.ne[2] = n_tps_eff;
    q_4d.ne[3] = n_stream_eff;
    q_4d.nb[0] = sizeof(float);
    q_4d.nb[1] = (size_t) D * sizeof(float);
    q_4d.nb[2] = (size_t) D * (size_t) n_head * sizeof(float);
    q_4d.nb[3] = (size_t) D * (size_t) n_head * (size_t) n_tps_eff * sizeof(float);
    q_4d.extra = (void *) (uintptr_t) (ggml_hexagon_tensor_get_flags(q_base) & ~HTP_TENSOR_FUSEABLE);

    ggml_tensor k_4d = *k_in;
    k_4d.ne[0] = D;
    k_4d.ne[1] = 1;
    k_4d.ne[2] = n_kv;
    k_4d.ne[3] = n_stream_eff;
    k_4d.nb[0] = k_in->nb[0];
    k_4d.nb[1] = k_in->nb[1];
    k_4d.nb[2] = k_in->nb[1];
    k_4d.nb[3] = k_in->nb[2];
    k_4d.extra = (void *) (uintptr_t) (ggml_hexagon_tensor_get_flags(k_in) & ~HTP_TENSOR_FUSEABLE);

    ggml_tensor dst_4d = *sum_out;
    dst_4d.ne[0] = n_kv;
    dst_4d.ne[1] = n_tps_eff;
    dst_4d.ne[2] = 1;
    dst_4d.ne[3] = n_stream_eff;
    dst_4d.nb[0] = sizeof(float);
    dst_4d.nb[1] = (size_t) n_kv * sizeof(float);
    dst_4d.nb[2] = (size_t) n_kv * (size_t) n_tps_eff * sizeof(float);
    dst_4d.nb[3] = dst_4d.nb[2];
    dst_4d.extra = (void *) (uintptr_t) (ggml_hexagon_tensor_get_flags(sum_out) & ~HTP_TENSOR_FUSEABLE);

    if (htp_tensors_overlap(&dst_4d, &q_4d) || htp_tensors_overlap(&dst_4d, &k_4d)) {
        return false;
    }

    const uint8_t flags = HTP_LID_FLAG_UNIT_WEIGHTS | HTP_LID_FLAG_NO_MASK;
    struct htp_lid_kernel_params kparams;
    if (!htp_kparams_solve_lightning_indexer_ex(sess, &q_4d, &k_4d, nullptr, nullptr, &dst_4d, flags, &kparams)) {
        return false;
    }

    const ggml_tensor * sum_node = sum_op.node;
    htp_opnode & out = ops[base];
    out.dummy.clear();
    const ggml_tensor * q_ptr   = out.add_dummy(q_4d);
    const ggml_tensor * k_ptr   = out.add_dummy(k_4d);
    const ggml_tensor * dst_ptr = out.add_dummy(dst_4d);

    out.fused.clear();
    for (unsigned int i = base; i < n_ops - 1u; ++i) {
        if (ops[i].node && out.fused.size() < HTP_OP_MAX_FUSED) {
            out.fused.push_back(ops[i].node);
        }
    }
    out.opcode  = HTP_OP_LIGHTNING_INDEXER;
    out.node    = sum_node; // exact pointer to GGML_OP_SUM_ROWS so stage-2 ADD fusion verifies identity
    out.inputs  = { q_ptr, k_ptr };
    out.outputs = { dst_ptr };
    memset(out.params, 0, sizeof(out.params));
    out.set_kparams(kparams);

    n_ops = base + 1u;
    return true;
}

// QSA Part C: Collapse Qwen4 QSA block-score expand + mask cast + add:
//   CONT(PERMUTE(score, 1,0,2,3)) + GET_ROWS(score_t, cell_blk) + CONT(PERMUTE(gr, 1,0,2,3)) +
//   [optional CAST(kq_mask F16->F32)] + ADD[_INPLACE](exp0, mask_or_bias)
//   -> 1 HTP_OP_GET_ROWS (HTP_GET_ROWS_KERNEL_EXPAND_ADD), eliminating 3-4 ops + 65K-131K 4B DMAs/layer.
bool htp_fusion_try_fuse_qsa_expand_add(
        const struct ggml_hexagon_session * sess,
        struct htp_opnode * ops,
        unsigned int & n_ops,
        const uint32_t * op_flags) {
    if (!opt_opfusion || !opt_fuse_qsa_expand_add || !htp_fusion_enabled(HTP_FUSE_QSA_LONGCTX)) return false;
    if (htp_session_mdev_count(sess) > 1) return false;
    if (n_ops < 4) return false;

    const htp_opnode & add_op = ops[n_ops - 1];
    if (add_op.opcode != HTP_OP_ADD || add_op.params[15] != HTP_BINARY_VARIANT_NONE ||
        add_op.inputs.size() != 2 || add_op.outputs.size() != 1 || !add_op.node) {
        return false;
    }

    // Detect 5-op form (with F16->F32 cast at n_ops - 2) vs 4-op form (direct F32 mask/bias).
    bool has_cast = false;
    if (n_ops >= 5 && ops[n_ops - 2].opcode == HTP_OP_CPY && ops[n_ops - 2].node &&
        ops[n_ops - 2].node->op == GGML_OP_CPY && ops[n_ops - 2].outputs.size() == 1) {
        const ggml_tensor * mcast = ops[n_ops - 2].outputs[0];
        const ggml_tensor * a1    = add_op.inputs[1];
        if (mcast && a1 &&
            (a1 == mcast ||
             (a1->op == GGML_OP_RESHAPE && a1->src[0] == mcast && a1->view_src == mcast && a1->view_offs == 0))) {
            has_cast = true;
        }
    }

    const unsigned int chain_len = has_cast ? 5u : 4u;
    if (n_ops < chain_len) return false;
    const unsigned int base = n_ops - chain_len;

    for (unsigned int i = base; i < n_ops; ++i) {
        if (op_flags[i] != 0) return false;
        if (ops[i].node && strstr(ops[i].node->name, "/q4_nf") != nullptr) return false;
    }

    const htp_opnode & c0_op = ops[base + 0];
    const htp_opnode & gr_op = ops[base + 1];
    const htp_opnode & c1_op = ops[base + 2];

    if (c0_op.opcode != HTP_OP_CPY || !c0_op.node || c0_op.node->op != GGML_OP_CONT ||
        c0_op.inputs.size() != 1 || c0_op.outputs.size() != 1) return false;
    if (gr_op.opcode != HTP_OP_GET_ROWS || !gr_op.node || gr_op.node->op != GGML_OP_GET_ROWS ||
        gr_op.inputs.size() != 2 || gr_op.outputs.size() != 1) return false;
    if (c1_op.opcode != HTP_OP_CPY || !c1_op.node || c1_op.node->op != GGML_OP_CONT ||
        c1_op.inputs.size() != 1 || c1_op.outputs.size() != 1) return false;

    const ggml_tensor * perm0    = c0_op.node->src[0];
    const ggml_tensor * score_t  = c0_op.node;
    const ggml_tensor * cell_blk = gr_op.node->src[1];
    const ggml_tensor * gr_out   = gr_op.node;
    const ggml_tensor * perm1    = c1_op.node->src[0];
    const ggml_tensor * exp0     = c1_op.node;
    const ggml_tensor * add_dst  = add_op.node;

    if (!perm0 || !score_t || !cell_blk || !gr_out || !perm1 || !exp0 || !add_dst) return false;
    const ggml_tensor * score = perm0->src[0];
    if (!score) return false;

    // Exact chain & view safety checks (no unguarded data-pointer aliasing).
    if (!ggml_hexagon_tensor_is_fuseable(perm0)   ||
        !ggml_hexagon_tensor_is_fuseable(score_t) ||
        !ggml_hexagon_tensor_is_fuseable(gr_out)  ||
        !ggml_hexagon_tensor_is_fuseable(perm1)   ||
        !ggml_hexagon_tensor_is_fuseable(exp0)) {
        return false;
    }
    if (!htp_is_permute_1023(perm0, score)) return false;
    if (gr_op.node->src[0] != score_t) return false;
    if (!htp_is_permute_1023(perm1, gr_out)) return false;
    if (add_op.node->src[0] != exp0) return false;
    if (add_dst->view_src != nullptr && add_dst->view_src != exp0) return false;

    // Resolve mask input (raw F16/F32 tensor before optional CAST+RESHAPE).
    const ggml_tensor * mask_raw = nullptr;
    if (has_cast) {
        const htp_opnode & cast_op = ops[base + 3];
        if (!cast_op.node || !cast_op.node->src[0]) return false;
        const ggml_tensor * mcast = cast_op.node;
        const ggml_tensor * m_in  = add_op.node->src[1];
        if (!ggml_hexagon_tensor_is_fuseable(mcast)) return false;
        if (m_in != mcast && !ggml_hexagon_tensor_is_fuseable(m_in)) return false;
        mask_raw = cast_op.node->src[0];
        if (mask_raw->type != GGML_TYPE_F16 && mask_raw->type != GGML_TYPE_F32) return false;
    } else {
        mask_raw = add_op.node->src[1];
        if (!mask_raw || mask_raw->type != GGML_TYPE_F32) return false;
    }

    if (score->type != GGML_TYPE_F32 || cell_blk->type != GGML_TYPE_I32 || add_dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (score->ne[3] != 1 || add_dst->ne[3] != 1 || cell_blk->ne[2] != 1 || cell_blk->ne[3] != 1) {
        return false;
    }

    const int64_t n_blk    = score->ne[0];
    const int64_t n_tps    = score->ne[1];
    const int64_t n_stream = score->ne[2];
    const int64_t n_kv     = add_dst->ne[0];
    if (n_blk <= 0 || n_tps <= 0 || n_stream <= 0 || n_kv <= 0 ||
        cell_blk->ne[0] != n_kv || cell_blk->ne[1] != n_stream ||
        add_dst->ne[1] != n_tps || add_dst->ne[2] != n_stream) {
        return false;
    }
    if (!ggml_is_contiguous_rows(score) || !ggml_is_contiguous_rows(cell_blk) ||
        !ggml_is_contiguous(mask_raw)   || !ggml_is_contiguous_rows(add_dst)) {
        return false;
    }
    if (mask_raw->ne[0] != n_kv ||
        (mask_raw->ne[1] * mask_raw->ne[2] * mask_raw->ne[3]) != (n_tps * n_stream)) {
        return false;
    }

    // Re-view mask_raw as [n_kv, n_tps, n_stream, 1] (handles both [n_kv, n_tps, n_stream, 1] and kq_mask [n_kv, n_tps, 1, n_stream]).
    const size_t mask_es = ggml_type_size(mask_raw->type);
    ggml_tensor mask_3d = *mask_raw;
    mask_3d.ne[0] = n_kv;
    mask_3d.ne[1] = n_tps;
    mask_3d.ne[2] = n_stream;
    mask_3d.ne[3] = 1;
    mask_3d.nb[0] = mask_es;
    mask_3d.nb[1] = (size_t) n_kv * mask_es;
    mask_3d.nb[2] = (size_t) n_kv * (size_t) n_tps * mask_es;
    mask_3d.nb[3] = (size_t) n_kv * (size_t) n_tps * (size_t) n_stream * mask_es;
    mask_3d.extra = (void *) (uintptr_t) (ggml_hexagon_tensor_get_flags(mask_raw) & ~HTP_TENSOR_FUSEABLE);

    if (htp_tensors_overlap(add_dst, score) || htp_tensors_overlap(add_dst, cell_blk) ||
        htp_tensors_overlap(add_dst, &mask_3d)) {
        return false;
    }

    struct htp_get_rows_kernel_params kparams;
    if (!htp_kparams_solve_get_rows_expand_add(sess, score, cell_blk, &mask_3d, add_dst, &kparams)) {
        return false;
    }

    htp_opnode & out = ops[base];
    out.dummy.clear();
    const ggml_tensor * mask_ptr = out.add_dummy(mask_3d);
    out.fused.clear();
    for (unsigned int i = base + 1u; i < n_ops; ++i) {
        if (ops[i].node && out.fused.size() < HTP_OP_MAX_FUSED) {
            out.fused.push_back(ops[i].node);
        }
    }
    out.opcode  = HTP_OP_GET_ROWS;
    out.node    = add_op.node;
    out.inputs  = { score, cell_blk, mask_ptr };
    out.outputs = { add_dst };
    memset(out.params, 0, sizeof(out.params));
    out.set_kparams(kparams);

    n_ops = base + 1u;
    return true;
}

// Fused MoE Router 4->1 (or 3..7->1 with SIGMOID / ADD(exp_probs_b) / ARGSORT / unfused ROWNORM):
//   [SOFT_MAX | SIGMOID](logits [E, M]) -> [ADD(probs, bias [E])] -> (TOP_K | ARGSORT->VIEW)(scores, k)
//     -> GET_ROWS(probs_3d, idx) -> ROWNORM(cmin, cmax)
// Also supports pre-sigmoided probs (e.g., from MUL_MAT[SIGMOID]) starting at ADD or ARGSORT/TOP_K.
// Collapses into 1 HTP_OP_TOP_K (HTP_SORT_VARIANT_MOE_ROUTER) producing BOTH dsts[0]=idx and dsts[1]=weights.
bool htp_fusion_try_fuse_moe_router(
        const struct ggml_hexagon_session * sess,
        struct htp_opnode * ops,
        unsigned int & n_ops,
        const uint32_t * op_flags) {
    if (!opt_opfusion || !opt_fuse_router) return false;
    if (htp_session_mdev_count(sess) > 1) return false;
    if (n_ops < 3) return false;

    const htp_opnode & last_op = ops[n_ops - 1];
    if (last_op.opcode != HTP_OP_DIV || last_op.outputs.size() != 1) {
        return false;
    }

    unsigned int tail_start = 0;
    const ggml_tensor * numer = nullptr;
    const ggml_tensor * dst_w = nullptr;
    float cmin = 0.0f;
    float cmax = INFINITY;

    if (last_op.params[15] == HTP_BINARY_VARIANT_ROWNORM) {
        if (last_op.inputs.size() != 1) return false;
        tail_start = n_ops - 1u;
        numer      = last_op.inputs[0];
        dst_w      = last_op.outputs[0];
        memcpy(&cmin, &last_op.params[0], sizeof(float));
        memcpy(&cmax, &last_op.params[1], sizeof(float));
    } else if (last_op.params[15] == HTP_BINARY_VARIANT_NONE) {
        if (last_op.inputs.size() != 2 || !last_op.node) return false;
        numer = last_op.node->src[0];
        dst_w = last_op.node;
        const ggml_tensor * divisor = last_op.node->src[1];
        if (!divisor || !ggml_hexagon_tensor_is_fuseable(divisor)) return false;

        if (n_ops >= 4 && ops[n_ops - 2].opcode == HTP_OP_SUM_ROWS &&
            ops[n_ops - 2].params[15] == HTP_SUM_ROWS_FLAG_CLAMP &&
            ops[n_ops - 2].outputs.size() == 1 && ops[n_ops - 2].dst() == divisor &&
            ops[n_ops - 2].node && ops[n_ops - 2].node->src[0] == numer) {
            tail_start = n_ops - 2u;
            memcpy(&cmin, &ops[n_ops - 2].params[0], sizeof(float));
            memcpy(&cmax, &ops[n_ops - 2].params[1], sizeof(float));
        } else if (n_ops >= 5 &&
                   ops[n_ops - 3].opcode == HTP_OP_SUM_ROWS &&
                   (ops[n_ops - 3].params[15] & HTP_SUM_ROWS_FLAG_CLAMP) == 0 &&
                   ops[n_ops - 2].opcode == HTP_OP_CLAMP &&
                   ops[n_ops - 3].outputs.size() == 1 && ops[n_ops - 2].outputs.size() == 1 &&
                   ops[n_ops - 2].node == divisor &&
                   ops[n_ops - 2].node && ops[n_ops - 2].node->src[0] == ops[n_ops - 3].dst() &&
                   ggml_hexagon_tensor_is_fuseable(ops[n_ops - 3].dst()) &&
                   ops[n_ops - 3].node && ops[n_ops - 3].node->src[0] == numer) {
            tail_start = n_ops - 3u;
            memcpy(&cmin, &ops[n_ops - 2].params[0], sizeof(float));
            memcpy(&cmax, &ops[n_ops - 2].params[1], sizeof(float));
        } else {
            return false;
        }
    } else {
        return false;
    }

    if (std::isnan(cmin) || std::isnan(cmax) || cmin > cmax) {
        return false;
    }
    if (tail_start < 2u) {
        return false;
    }

    const unsigned int tk_pos = tail_start - 2u;
    const unsigned int gr_pos = tail_start - 1u;

    const htp_opnode & op_tk = ops[tk_pos];
    const htp_opnode & op_gr = ops[gr_pos];

    if (op_gr.opcode != HTP_OP_GET_ROWS || op_gr.inputs.size() != 2 || op_gr.outputs.size() != 1) {
        return false;
    }

    const ggml_tensor * gr_src0 = op_gr.inputs[0];
    const ggml_tensor * gr_idx  = op_gr.inputs[1];
    const ggml_tensor * w_raw   = op_gr.outputs[0];
    if (!gr_src0 || !gr_idx || !w_raw || !numer || !dst_w) {
        return false;
    }
    if (!ggml_hexagon_tensor_is_fuseable(w_raw)) {
        return false;
    }

    const ggml_tensor * sel_scores = nullptr;
    const ggml_tensor * dst_idx    = nullptr;
    bool                idx_strided = false;

    if (op_tk.opcode == HTP_OP_TOP_K && op_tk.params[15] == HTP_SORT_VARIANT_NONE &&
        op_tk.inputs.size() == 1 && op_tk.outputs.size() == 1) {
        sel_scores = op_tk.inputs[0];
        dst_idx    = op_tk.outputs[0];
        if (!sel_scores || !dst_idx) return false;
        if (gr_idx != dst_idx && (!htp_same_tensor_data(gr_idx, dst_idx) || !ggml_are_same_layout(gr_idx, dst_idx))) {
            return false;
        }
        if (!ggml_is_contiguous(dst_idx)) {
            return false;
        }
    } else if (op_tk.opcode == HTP_OP_ARGSORT && op_tk.params[0] == GGML_SORT_ORDER_DESC &&
               op_tk.inputs.size() == 1 && op_tk.outputs.size() == 1) {
        sel_scores = op_tk.inputs[0];
        const ggml_tensor * argsort_out = op_tk.outputs[0];
        if (!sel_scores || !argsort_out || !ggml_hexagon_tensor_is_fuseable(argsort_out) ||
            !ggml_is_contiguous(argsort_out)) {
            return false;
        }
        if (gr_idx->op != GGML_OP_VIEW || gr_idx->view_src != argsort_out || gr_idx->view_offs != 0) {
            return false;
        }
        if (gr_idx->ne[1] != argsort_out->ne[1] || gr_idx->ne[2] != 1 || gr_idx->ne[3] != 1 ||
            (argsort_out->ne[1] > 1 && gr_idx->nb[1] != argsort_out->nb[1])) {
            return false;
        }
        dst_idx     = gr_idx;
        idx_strided = !ggml_is_contiguous(dst_idx);
    } else {
        return false;
    }

    // Match optional prefix before op_tk:
    //   1. SIGMOID -> ADD(probs, bias)
    //   2. SOFT_MAX (unmasked unit-scale)
    //   3. SIGMOID
    //   4. ADD(probs, bias) where probs is pre-sigmoided (MUL_MAT[SIGMOID])
    //   5. pre-sigmoided probs directly (MUL_MAT[SIGMOID] without bias)
    unsigned int        base         = tk_pos;
    const ggml_tensor * src0         = nullptr;
    const ggml_tensor * probs        = nullptr;
    const ggml_tensor * bias         = nullptr;
    uint32_t            router_flags = HTP_ROUTER_FLAG_NORM;
    bool                matched      = false;

    auto match_bias_add = [&](const htp_opnode & op_add, const ggml_tensor * expected_probs,
                              const ggml_tensor * & out_probs, const ggml_tensor * & out_bias) -> bool {
        if (op_add.opcode != HTP_OP_ADD || op_add.params[15] != HTP_BINARY_VARIANT_NONE ||
            op_add.inputs.size() != 2 || op_add.outputs.size() != 1) {
            return false;
        }
        if (op_add.outputs[0] != sel_scores || !ggml_hexagon_tensor_is_fuseable(sel_scores)) {
            return false;
        }
        const ggml_tensor * a = op_add.inputs[0];
        const ggml_tensor * b = op_add.inputs[1];
        if (!a || !b) return false;
        auto is_1d_bias = [](const ggml_tensor * t, const ggml_tensor * p) -> bool {
            return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
                   t->ne[0] == p->ne[0] && t->ne[1] == 1 && t->ne[2] == 1 && t->ne[3] == 1 &&
                   !htp_same_tensor_data(t, p);
        };
        if (expected_probs != nullptr) {
            if (a == expected_probs && is_1d_bias(b, a)) {
                out_probs = a; out_bias = b; return true;
            }
            if (b == expected_probs && is_1d_bias(a, b)) {
                out_probs = b; out_bias = a; return true;
            }
            return false;
        }
        if (gr_src0->view_src == a && gr_src0->view_offs == 0 && is_1d_bias(b, a)) {
            out_probs = a; out_bias = b; return true;
        }
        if (gr_src0->view_src == b && gr_src0->view_offs == 0 && is_1d_bias(a, b)) {
            out_probs = b; out_bias = a; return true;
        }
        return false;
    };

    // 1. SIGMOID + ADD(bias)
    if (!matched && tk_pos >= 2u) {
        const htp_opnode & op_sig = ops[tk_pos - 2u];
        const htp_opnode & op_add = ops[tk_pos - 1u];
        if (op_sig.opcode == HTP_OP_UNARY_SIGMOID && op_sig.params[15] == HTP_UNARY_VARIANT_NONE &&
            op_sig.inputs.size() == 1 && op_sig.outputs.size() == 1 &&
            op_sig.node && op_sig.node->op == GGML_OP_UNARY &&
            ggml_get_unary_op(op_sig.node) == GGML_UNARY_OP_SIGMOID) {
            const ggml_tensor * sig_in  = op_sig.node->src[0];
            const ggml_tensor * sig_out = op_sig.node;
            if (sig_in && sig_out &&
                op_sig.inputs[0]->data == sig_in->data && op_sig.outputs[0]->data == sig_out->data &&
                ggml_hexagon_tensor_is_fuseable(sig_out)) {
                const ggml_tensor * p_cand = nullptr;
                const ggml_tensor * b_cand = nullptr;
                if (match_bias_add(op_add, sig_out, p_cand, b_cand)) {
                    base         = tk_pos - 2u;
                    src0         = sig_in;
                    probs        = p_cand;
                    bias         = b_cand;
                    router_flags = HTP_ROUTER_FLAG_SIGMOID | HTP_ROUTER_FLAG_BIAS | HTP_ROUTER_FLAG_NORM;
                    matched      = true;
                }
            }
        }
    }

    // 2. SOFT_MAX
    if (!matched && tk_pos >= 1u) {
        const htp_opnode & op_sm = ops[tk_pos - 1u];
        if (op_sm.opcode == HTP_OP_SOFTMAX && op_sm.inputs.size() == 1 && op_sm.outputs.size() == 1 &&
            op_sm.outputs[0] == sel_scores && ggml_hexagon_tensor_is_fuseable(sel_scores)) {
            float sm_scale    = 1.0f;
            float sm_max_bias = 0.0f;
            memcpy(&sm_scale,    &op_sm.params[0], sizeof(float));
            memcpy(&sm_max_bias, &op_sm.params[1], sizeof(float));
            if (sm_scale == 1.0f && sm_max_bias == 0.0f) {
                base         = tk_pos - 1u;
                src0         = op_sm.inputs[0];
                probs        = sel_scores;
                bias         = nullptr;
                router_flags = HTP_ROUTER_FLAG_NORM;
                matched      = true;
            }
        }
    }

    // 3. SIGMOID (without bias)
    if (!matched && tk_pos >= 1u) {
        const htp_opnode & op_sig = ops[tk_pos - 1u];
        if (op_sig.opcode == HTP_OP_UNARY_SIGMOID && op_sig.params[15] == HTP_UNARY_VARIANT_NONE &&
            op_sig.inputs.size() == 1 && op_sig.outputs.size() == 1 &&
            op_sig.node && op_sig.node->op == GGML_OP_UNARY &&
            ggml_get_unary_op(op_sig.node) == GGML_UNARY_OP_SIGMOID) {
            const ggml_tensor * sig_in  = op_sig.node->src[0];
            const ggml_tensor * sig_out = op_sig.node;
            if (sig_in && sig_out &&
                op_sig.inputs[0]->data == sig_in->data && op_sig.outputs[0]->data == sig_out->data &&
                sig_out == sel_scores && ggml_hexagon_tensor_is_fuseable(sig_out)) {
                base         = tk_pos - 1u;
                src0         = sig_in;
                probs        = sig_out;
                bias         = nullptr;
                router_flags = HTP_ROUTER_FLAG_SIGMOID | HTP_ROUTER_FLAG_NORM;
                matched      = true;
            }
        }
    }

    // 4. ADD(probs, bias) where probs was pre-sigmoided (e.g. MUL_MAT[SIGMOID])
    if (!matched && tk_pos >= 1u) {
        const htp_opnode & op_add = ops[tk_pos - 1u];
        const ggml_tensor * p_cand = nullptr;
        const ggml_tensor * b_cand = nullptr;
        if (match_bias_add(op_add, nullptr, p_cand, b_cand) &&
            p_cand->op == GGML_OP_UNARY && ggml_get_unary_op(p_cand) == GGML_UNARY_OP_SIGMOID &&
            ggml_hexagon_tensor_is_fuseable(p_cand)) {
            base         = tk_pos - 1u;
            src0         = p_cand;
            probs        = p_cand;
            bias         = b_cand;
            router_flags = HTP_ROUTER_FLAG_NO_SOFTMAX | HTP_ROUTER_FLAG_BIAS | HTP_ROUTER_FLAG_NORM;
            matched      = true;
        }
    }

    // 5. Pre-sigmoided probs directly (e.g. MUL_MAT[SIGMOID] without bias)
    if (!matched) {
        if (sel_scores->op == GGML_OP_UNARY && ggml_get_unary_op(sel_scores) == GGML_UNARY_OP_SIGMOID &&
            ggml_hexagon_tensor_is_fuseable(sel_scores)) {
            base         = tk_pos;
            src0         = sel_scores;
            probs        = sel_scores;
            bias         = nullptr;
            router_flags = HTP_ROUTER_FLAG_NO_SOFTMAX | HTP_ROUTER_FLAG_NORM;
            matched      = true;
        }
    }

    if (!matched || !src0 || !probs || probs->view_src != nullptr) {
        return false;
    }

    for (unsigned int i = base; i < n_ops; ++i) {
        if (op_flags[i] != 0) return false;
        if (ops[i].node && strstr(ops[i].node->name, "/q4_nf") != nullptr) return false;
    }

    if (src0->type != GGML_TYPE_F32 || probs->type != GGML_TYPE_F32 ||
        dst_idx->type != GGML_TYPE_I32 || gr_src0->type != GGML_TYPE_F32 ||
        w_raw->type != GGML_TYPE_F32 || numer->type != GGML_TYPE_F32 || dst_w->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(probs) ||
        !ggml_is_contiguous(gr_src0) || !ggml_is_contiguous(w_raw) ||
        !ggml_is_contiguous(numer) || !ggml_is_contiguous(dst_w)) {
        return false;
    }
    if (!ggml_are_same_shape(src0, probs) || src0->ne[2] != 1 || src0->ne[3] != 1) {
        return false;
    }

    const int64_t E = src0->ne[0];
    const int64_t M = src0->ne[1];
    const int64_t k = dst_idx->ne[0];
    if (E <= 0 || E > (int64_t) HTP_ROUTER_MAX_E || M <= 0 ||
        k <= 0 || k > (int64_t) HTP_ROUTER_MAX_K || k > E) {
        return false;
    }
    if (dst_idx->ne[1] != M || dst_idx->ne[2] != 1 || dst_idx->ne[3] != 1 ||
        dst_idx->nb[0] != (int64_t) sizeof(int32_t)) {
        return false;
    }
    if (op_tk.opcode == HTP_OP_ARGSORT && M > 1 && dst_idx->nb[1] != op_tk.outputs[0]->nb[1]) {
        return false;
    }
    if (idx_strided && M > 1 && dst_idx->nb[1] < (size_t) k * sizeof(int32_t)) {
        return false;
    }
    if (gr_src0->data != probs->data || gr_src0->buffer != probs->buffer ||
        !(gr_src0->view_src == probs && gr_src0->view_offs == 0) ||
        gr_src0->ne[0] != 1 || gr_src0->ne[1] != E || gr_src0->ne[2] != M || gr_src0->ne[3] != 1) {
        return false;
    }
    if (w_raw->ne[0] != 1 || w_raw->ne[1] != k || w_raw->ne[2] != M || w_raw->ne[3] != 1) {
        return false;
    }
    if (numer->data != w_raw->data || numer->buffer != w_raw->buffer ||
        numer->ne[0] != k || numer->ne[1] != M || numer->ne[2] != 1 || numer->ne[3] != 1) {
        return false;
    }
    if (dst_w->ne[0] != k || dst_w->ne[1] != M || dst_w->ne[2] != 1 || dst_w->ne[3] != 1) {
        return false;
    }

    if (htp_tensors_overlap(dst_idx, dst_w)) {
        return false;
    }
    if (bias && (htp_tensors_overlap(dst_idx, bias) || htp_tensors_overlap(dst_w, bias))) {
        return false;
    }
    // Single-chunk execution (M <= HTP_ROUTER_CHUNK_MAX_ROWS) DMA-reads all M rows of src0 into
    // VTCM before writing dst_idx and dst_w, so aliasing dst_idx or dst_w with src0 (as ggml's
    // buffer allocator does for warm-decode router weights on several layers) is safe. Multi-chunk
    // runs (M > HTP_ROUTER_CHUNK_MAX_ROWS) must keep outputs disjoint from src0.
    if (M > (int64_t) HTP_ROUTER_CHUNK_MAX_ROWS &&
        (htp_tensors_overlap(dst_idx, src0) || htp_tensors_overlap(dst_w, src0))) {
        return false;
    }
    if (htp_session_tensor_is_extended(sess, src0) ||
        htp_session_tensor_is_extended(sess, dst_idx) ||
        htp_session_tensor_is_extended(sess, dst_w) ||
        (bias && htp_session_tensor_is_extended(sess, bias))) {
        return false;
    }

    const uint32_t max_hvx = htp_session_n_hvx(sess) > 0 ? htp_session_n_hvx(sess) : 4u;
    // M=1 decode runs single-threaded on the main DSP thread (zero work_queue wakeup overhead);
    // M>=2 (including M=6 verify and M>=64 prefill) fans out across hot HVX workers (matching op_top_k).
    const uint32_t n_hvx = (M <= 1) ? 1u : (uint32_t) std::min<int64_t>(M, (int64_t) max_hvx);

    struct htp_router_vtcm_layout layout;
    htp_router_vtcm_layout_build_ex(&layout, (uint32_t) E, (uint32_t) M, n_hvx, bias != nullptr);
    const size_t vtcm_budget = htp_session_vtcm_size(sess) > 0 ? htp_session_vtcm_size(sess) : (4u * 1024u * 1024u);
    if (layout.total_bytes == 0 || layout.total_bytes > vtcm_budget) {
        return false;
    }

    struct htp_sort_kernel_params kp;
    memset(&kp, 0, sizeof(kp));
    kp.n_hvx       = n_hvx;
    kp.order       = (uint32_t) GGML_SORT_ORDER_DESC;
    kp.is_top_k    = 1u;
    kp.chunk_elems = layout.row_stride_elems;
    kp.n_chunks    = 1u;
    kp.vtcm_size   = (uint32_t) layout.total_bytes;
    kp.n_slots     = layout.chunk_rows;

    htp_opnode & out = ops[base];
    out.opcode  = HTP_OP_TOP_K;
    out.inputs  = { src0 };
    if (bias) {
        out.inputs.push_back(bias);
    }
    out.outputs = { dst_idx, dst_w };
    memset(out.params, 0, sizeof(out.params));
    memcpy(&out.params[0], &cmin, sizeof(float));
    memcpy(&out.params[1], &cmax, sizeof(float));
    const float one = 1.0f;
    memcpy(&out.params[2], &one, sizeof(float));
    out.params[3]  = (int32_t) router_flags;
    out.params[15] = HTP_SORT_VARIANT_MOE_ROUTER;
    out.set_kparams(kp);

    for (unsigned int i = base + 1u; i < n_ops; ++i) {
        if (ops[i].node && out.fused.size() < HTP_OP_MAX_FUSED) {
            out.fused.push_back(ops[i].node);
        }
        for (const auto * f : ops[i].fused) {
            if (out.fused.size() < HTP_OP_MAX_FUSED) {
                out.fused.push_back(f);
            }
        }
    }

    n_ops = base + 1u;
    return true;
}

// Fused Lookahead Prefetch Multi-Source TOP_K + CONCAT(dim=0):
//   TOP_K(logits_0, k) + TOP_K(logits_1, k) + CONCAT(p0, p1, dim=0) -> 1 HTP_OP_TOP_K (MULTI_CONCAT)
// Also inductively extends MULTI_CONCAT(p0..p_{n-1}) + TOP_K(logits_n, k) + CONCAT(..., dim=0).
bool htp_fusion_try_fuse_topk_concat(
        const struct ggml_hexagon_session * sess,
        struct htp_opnode * ops,
        unsigned int & n_ops,
        const uint32_t * op_flags) {
    if (!opt_opfusion || !opt_fuse_router) return false;
    if (htp_session_mdev_count(sess) > 1) return false;
    if (n_ops < 3) return false;

    const unsigned int base = n_ops - 3u;
    for (unsigned int i = base; i < n_ops; ++i) {
        if (op_flags[i] != 0) return false;
        if (ops[i].node && strstr(ops[i].node->name, "/q4_nf") != nullptr) return false;
    }

    const htp_opnode & op_a   = ops[base + 0];
    const htp_opnode & op_b   = ops[base + 1];
    const htp_opnode & op_cat = ops[base + 2];

    if (op_cat.opcode != HTP_OP_CONCAT || op_cat.params[0] != 0 ||
        op_cat.inputs.size() != 2 || op_cat.outputs.size() != 1) {
        return false;
    }
    if (op_a.opcode != HTP_OP_TOP_K || op_a.outputs.size() != 1) {
        return false;
    }
    if (op_b.opcode != HTP_OP_TOP_K || op_b.params[15] != HTP_SORT_VARIANT_NONE ||
        op_b.inputs.size() != 1 || op_b.outputs.size() != 1) {
        return false;
    }

    const bool a_is_multi = (op_a.params[15] == HTP_SORT_VARIANT_MULTI_CONCAT);
    if (!a_is_multi && (op_a.params[15] != HTP_SORT_VARIANT_NONE || op_a.inputs.size() != 1)) {
        return false;
    }

    const uint32_t prev_srcs = a_is_multi ? (uint32_t) op_a.params[0] : 1u;
    const uint32_t new_srcs  = prev_srcs + 1u;
    if (prev_srcs == 0u || op_a.inputs.size() != prev_srcs || new_srcs > HTP_TOP_K_MULTI_MAX_SRCS) {
        return false;
    }

    const ggml_tensor * in0     = op_cat.inputs[0];
    const ggml_tensor * in1     = op_cat.inputs[1];
    const ggml_tensor * cat_dst = op_cat.outputs[0];
    if (!in0 || !in1 || !cat_dst) return false;
    if (in0 != op_a.outputs[0] || in1 != op_b.outputs[0]) return false;
    if (!ggml_hexagon_tensor_is_fuseable(in0) || !ggml_hexagon_tensor_is_fuseable(in1)) return false;

    if (in0->type != GGML_TYPE_I32 || in1->type != GGML_TYPE_I32 || cat_dst->type != GGML_TYPE_I32) {
        return false;
    }
    if (!ggml_is_contiguous(in0) || !ggml_is_contiguous(in1) || !ggml_is_contiguous(cat_dst)) {
        return false;
    }
    if (in0->ne[2] != 1 || in0->ne[3] != 1 || in1->ne[2] != 1 || in1->ne[3] != 1 ||
        cat_dst->ne[2] != 1 || cat_dst->ne[3] != 1) {
        return false;
    }

    const int64_t k = in1->ne[0];
    const int64_t M = in1->ne[1];
    if (k <= 0 || k > (int64_t) HTP_ROUTER_MAX_K || M <= 0) {
        return false;
    }
    if (a_is_multi && (int64_t) op_a.params[1] != k) {
        return false;
    }
    if (in0->ne[0] != (int64_t) prev_srcs * k || in0->ne[1] != M) {
        return false;
    }
    if (cat_dst->ne[0] != (int64_t) new_srcs * k || cat_dst->ne[1] != M) {
        return false;
    }
    if (htp_session_tensor_is_extended(sess, cat_dst)) {
        return false;
    }

    const ggml_tensor * src_ref = op_a.inputs[0];
    if (!src_ref || src_ref->type != GGML_TYPE_F32 || !ggml_is_contiguous(src_ref) ||
        src_ref->ne[2] != 1 || src_ref->ne[3] != 1) {
        return false;
    }
    const int64_t E = src_ref->ne[0];
    if (E <= 0 || E > (int64_t) HTP_ROUTER_MAX_E || k > E || src_ref->ne[1] != M) {
        return false;
    }

    for (uint32_t s = 0; s < prev_srcs; ++s) {
        const ggml_tensor * src = op_a.inputs[s];
        if (!src || src->type != GGML_TYPE_F32 || !ggml_is_contiguous(src) ||
            src->ne[0] != E || src->ne[1] != M || src->ne[2] != 1 || src->ne[3] != 1 ||
            htp_session_tensor_is_extended(sess, src) || htp_tensors_overlap(cat_dst, src)) {
            return false;
        }
    }
    const ggml_tensor * src_b = op_b.inputs[0];
    if (!src_b || src_b->type != GGML_TYPE_F32 || !ggml_is_contiguous(src_b) ||
        src_b->ne[0] != E || src_b->ne[1] != M || src_b->ne[2] != 1 || src_b->ne[3] != 1 ||
        htp_session_tensor_is_extended(sess, src_b) || htp_tensors_overlap(cat_dst, src_b)) {
        return false;
    }

    const uint32_t max_hvx = htp_session_n_hvx(sess) > 0 ? htp_session_n_hvx(sess) : 4u;
    const uint32_t n_hvx   = (M <= 1) ? 1u : (uint32_t) std::min<int64_t>(M, (int64_t) max_hvx);

    struct htp_topk_multi_vtcm_layout layout;
    htp_topk_multi_vtcm_layout_build(&layout, (uint32_t) E, (uint32_t) k, new_srcs, (uint32_t) M, n_hvx);
    const size_t vtcm_budget = htp_session_vtcm_size(sess) > 0 ? htp_session_vtcm_size(sess) : (4u * 1024u * 1024u);
    if (layout.total_bytes == 0 || layout.total_bytes > vtcm_budget) {
        return false;
    }

    struct htp_sort_kernel_params kp;
    memset(&kp, 0, sizeof(kp));
    kp.n_hvx       = n_hvx;
    kp.order       = (uint32_t) GGML_SORT_ORDER_DESC;
    kp.is_top_k    = 1u;
    kp.chunk_elems = layout.row_stride_elems;
    kp.n_chunks    = 1u;
    kp.vtcm_size   = (uint32_t) layout.total_bytes;
    kp.n_slots     = layout.chunk_rows;

    htp_opnode & out = ops[base];
    out.opcode = HTP_OP_TOP_K;
    out.inputs.push_back(src_b);
    out.outputs = { cat_dst };
    memset(out.params, 0, sizeof(out.params));
    out.params[0]  = (int32_t) new_srcs;
    out.params[1]  = (int32_t) k;
    out.params[15] = HTP_SORT_VARIANT_MULTI_CONCAT;
    out.set_kparams(kp);

    for (unsigned int i = base + 1u; i < n_ops; ++i) {
        if (ops[i].node && out.fused.size() < HTP_OP_MAX_FUSED) {
            out.fused.push_back(ops[i].node);
        }
        for (const auto * f : ops[i].fused) {
            if (out.fused.size() < HTP_OP_MAX_FUSED) {
                out.fused.push_back(f);
            }
        }
    }

    n_ops = base + 1u;
    return true;
}

// Fused low-rank residual projection:
//   proj   = MUL_MAT(B, cur)         [r, T]
//   scaled = SCALE(proj, alpha)      [r, T]
//   delta  = MUL_MAT(B_t, scaled)    [D, T]
//   out    = ADD(cur, delta)         [D, T]
// (or 3-op form when T == 1 and fuse_mul_mat_add already fused MUL_MAT(B_t, scaled) + ADD(cur, delta)
// into HTP_OP_MUL_MAT_ADD).
// Collapses into 1 HTP_OP_ADD (HTP_BINARY_VARIANT_RESIDUAL_PROJ) with inputs {cur, B}.
bool htp_fusion_try_fuse_residual_proj(
        const struct ggml_hexagon_session * sess,
        struct htp_opnode *                 ops,
        unsigned int &                      n_ops,
        const uint32_t *                    op_flags) {
    if (!opt_opfusion || !htp_fusion_enabled(HTP_FUSE_RESIDUAL_PROJ)) return false;
    if (!htp_session_has_capability(sess, HTP_CAP_RESIDUAL_PROJ)) return false;
    if (n_ops < 3u) return false;

    const htp_opnode & last = ops[n_ops - 1u];
    bool is_3op = false;
    if (last.opcode == HTP_OP_MUL_MAT_ADD && last.fused.size() == 1u &&
        last.node && last.node->op == GGML_OP_MUL_MAT &&
        last.fused[0] && last.fused[0]->op == GGML_OP_ADD) {
        is_3op = true;
    } else if (last.opcode == HTP_OP_ADD && last.params[15] == HTP_BINARY_VARIANT_NONE &&
               last.fused.empty() && last.node && last.node->op == GGML_OP_ADD) {
        if (n_ops < 4u) return false;
        is_3op = false;
    } else {
        return false;
    }

    const unsigned int chain_len = is_3op ? 3u : 4u;
    const unsigned int base      = n_ops - chain_len;

    for (unsigned int i = base; i < n_ops; ++i) {
        if (op_flags[i] != 0u) return false;
        if (ops[i].node && strstr(ops[i].node->name, "/q4_nf") != nullptr) return false;
    }

    const htp_opnode & op_mm0   = ops[base + 0u];
    const htp_opnode & op_scale = ops[base + 1u];
    if (op_mm0.opcode != HTP_OP_MUL_MAT || !op_mm0.fused.empty() || !op_mm0.node || op_mm0.node->op != GGML_OP_MUL_MAT) {
        return false;
    }
    if (op_scale.opcode != HTP_OP_SCALE || !op_scale.fused.empty() || !op_scale.node || op_scale.node->op != GGML_OP_SCALE) {
        return false;
    }

    const ggml_tensor * mm1_node = nullptr;
    const ggml_tensor * add_node = nullptr;
    if (is_3op) {
        mm1_node = last.node;
        add_node = last.fused[0];
    } else {
        const htp_opnode & op_mm1 = ops[base + 2u];
        if (op_mm1.opcode != HTP_OP_MUL_MAT || !op_mm1.fused.empty() || !op_mm1.node || op_mm1.node->op != GGML_OP_MUL_MAT) {
            return false;
        }
        mm1_node = op_mm1.node;
        add_node = last.node;
    }

    const ggml_tensor * B      = op_mm0.node->src[0];
    const ggml_tensor * cur    = op_mm0.node->src[1];
    const ggml_tensor * proj   = op_mm0.node;
    const ggml_tensor * scaled = op_scale.node;
    const ggml_tensor * B_t    = mm1_node->src[0];
    const ggml_tensor * delta  = mm1_node;
    const ggml_tensor * out    = add_node;

    if (!B || !cur || !proj || !scaled || !B_t || !delta || !out) return false;
    if (op_scale.node->src[0] != proj) return false;
    if (mm1_node->src[1] != scaled) return false;

    const bool add_ok = (add_node->src[0] == cur   && add_node->src[1] == delta) ||
                        (add_node->src[0] == delta && add_node->src[1] == cur);
    if (!add_ok) return false;

    // Single-use intermediates only so eliding proj/scaled/delta is airtight.
    if (!ggml_hexagon_tensor_is_fuseable(proj) ||
        !ggml_hexagon_tensor_is_fuseable(scaled) ||
        !ggml_hexagon_tensor_is_fuseable(delta)) {
        return false;
    }

    // Verify B and B_t are a matched untiled rproj.<layer>.<tag>.{B,B_t} transpose pair.
    if (strncmp(B->name, "rproj.", 6) != 0 || strncmp(B_t->name, "rproj.", 6) != 0) return false;
    const size_t len_B  = strlen(B->name);
    const size_t len_Bt = strlen(B_t->name);
    if (len_B <= 2u || len_Bt <= 4u || len_B - 2u != len_Bt - 4u) return false;
    if (strcmp(B->name + len_B - 2u, ".B") != 0 || strcmp(B_t->name + len_Bt - 4u, ".B_t") != 0) return false;
    if (memcmp(B->name, B_t->name, len_B - 2u) != 0) return false;

    if (B->type != GGML_TYPE_F32 || B_t->type != GGML_TYPE_F32 ||
        cur->type != GGML_TYPE_F32 || out->type != GGML_TYPE_F32) {
        return false;
    }
    if (ggml_hexagon_tensor_will_tile(B) || ggml_hexagon_tensor_will_tile(B_t)) return false;
    if (!ggml_is_contiguous(B) || !ggml_is_contiguous(B_t) ||
        !ggml_is_contiguous(cur) || !ggml_is_contiguous(out)) {
        return false;
    }
    if (B->ne[2] != 1 || B->ne[3] != 1 || B_t->ne[2] != 1 || B_t->ne[3] != 1 ||
        cur->ne[2] != 1 || cur->ne[3] != 1 || out->ne[2] != 1 || out->ne[3] != 1) {
        return false;
    }

    const int64_t D = cur->ne[0];
    const int64_t T = cur->ne[1];
    const int64_t r = B->ne[1];
    if (D <= 0 || D > 16352 || T <= 0 || r <= 0 || r > HTP_RESIDUAL_PROJ_MAX_RANK) return false;
    if (B->ne[0] != D || B_t->ne[0] != r || B_t->ne[1] != D) return false;
    if (out->ne[0] != D || out->ne[1] != T) return false;
    if (htp_tensors_overlap(out, B)) return false;
    if (out->data != cur->data && htp_tensors_overlap(out, cur)) return false;

    float alpha = 0.0f;
    float bias  = 0.0f;
    memcpy(&alpha, (const float *) op_scale.node->op_params + 0, sizeof(float));
    memcpy(&bias,  (const float *) op_scale.node->op_params + 1, sizeof(float));
    if (!std::isfinite(alpha) || bias != 0.0f) return false;

    const size_t   vtcm_budget = htp_session_vtcm_size(sess);
    const uint32_t max_hvx     = htp_session_n_hvx(sess) > 0u ? htp_session_n_hvx(sess) : 1u;
    uint32_t       n_hvx       = ((uint32_t) T < max_hvx) ? (uint32_t) T : max_hvx;
    uint32_t       batch_toks  = 1u;
    if (((uint32_t) D & 31u) == 0u && (uint32_t) T > n_hvx) {
        const uint32_t per_thr = ((uint32_t) T + n_hvx - 1u) / n_hvx;
        const uint32_t want    = per_thr >= 8u ? 4u : (per_thr >= 4u ? 2u : 1u);
        for (uint32_t cand = want; cand >= 1u; cand >>= 1) {
            if (htp_residual_proj_vtcm_bytes((uint32_t) D, (uint32_t) r, n_hvx, cand) <= vtcm_budget) {
                batch_toks = cand;
                break;
            }
        }
    }
    while (n_hvx > 1u && htp_residual_proj_vtcm_bytes((uint32_t) D, (uint32_t) r, n_hvx, batch_toks) > vtcm_budget) {
        n_hvx--;
    }
    const size_t vtcm_needed = htp_residual_proj_vtcm_bytes((uint32_t) D, (uint32_t) r, n_hvx, batch_toks);
    if (vtcm_needed > vtcm_budget) return false;

    struct htp_binary_kernel_params kp;
    memset(&kp, 0, sizeof(kp));
    kp.vtcm_size = (uint32_t) vtcm_needed;

    htp_opnode & dst_op = ops[base];
    dst_op.dummy.clear();
    dst_op.opcode  = HTP_OP_ADD;
    dst_op.inputs  = { cur, B };
    dst_op.outputs = { out };
    dst_op.node    = out;
    memset(dst_op.params, 0, sizeof(dst_op.params));
    memcpy(&dst_op.params[0], &alpha, sizeof(float));
    dst_op.params[15] = HTP_BINARY_VARIANT_RESIDUAL_PROJ;
    dst_op.set_kparams(kp);

    dst_op.fused.clear();
    dst_op.fused.push_back(proj);
    dst_op.fused.push_back(scaled);
    dst_op.fused.push_back(delta);

    n_ops = base + 1u;
    return true;
}

bool htp_fusion_try_fuse_fa_qsa_stats(
        const struct ggml_hexagon_session * sess,
        struct htp_opnode * ops,
        unsigned int & n_ops,
        const uint32_t * op_flags) {
    if (!opt_opfusion || !htp_fusion_enabled(HTP_FUSE_FA_QSA_STATS)) return false;
    if (htp_session_mdev_count(sess) > 1) return false;
    if (n_ops != 18u) return false;

    static constexpr uint32_t k_expected_opcodes[18] = {
        HTP_OP_FLASH_ATTN_EXT, // [0]  O_sk_fa (with sinks)
        HTP_OP_SQR,            // [1]  SQR(O_sk_fa)
        HTP_OP_SUM_ROWS,       // [2]  SUM_ROWS -> sq_sk
        HTP_OP_FLASH_ATTN_EXT, // [3]  O_kv_fa (no sinks)
        HTP_OP_SQR,            // [4]  SQR(O_kv_fa)
        HTP_OP_SUM_ROWS,       // [5]  SUM_ROWS
        HTP_OP_CLAMP,          // [6]  CLAMP -> sq_kv
        HTP_OP_DIV,            // [7]  DIV(sq_sk, sq_kv)
        HTP_OP_SQRT,           // [8]  SQRT
        HTP_OP_CLAMP,          // [9]  CLAMP(1e-6, 1-1e-6) -> w_kv
        HTP_OP_SCALE,          // [10] SCALE(-1, +1) -> p_sink_t
        HTP_OP_UNARY_LOG,      // [11] LOG(w_kv_t)
        HTP_OP_UNARY_LOG,      // [12] LOG(p_sink_t)
        HTP_OP_SUB,            // [13] SUB
        HTP_OP_ADD,            // [14] ADD(sinks)
        HTP_OP_SCALE,          // [15] SCALE(0.1, 0)
        HTP_OP_UNARY_TANH,     // [16] TANH -> tanh_lse_t
        HTP_OP_CONCAT,         // [17] CONCAT(p_sink_t, tanh_lse_t, dim=0) -> qsa_stats
    };

    for (unsigned int i = 0; i < 18u; ++i) {
        if (op_flags[i] != 0 || ops[i].opcode != k_expected_opcodes[i] || !ops[i].fused.empty()) {
            return false;
        }
        if (ops[i].node && strstr(ops[i].node->name, "/q4_nf") != nullptr) {
            return false;
        }
        if (ops[i].outputs.size() != 1 || ops[i].outputs[0] == nullptr) {
            return false;
        }
        if (i >= 1u && i <= 16u && !ggml_hexagon_tensor_is_fuseable(ops[i].outputs[0])) {
            return false;
        }
    }

    htp_opnode & fa_sk = ops[0];
    const htp_opnode & fa_kv = ops[3];
    if (fa_sk.inputs.size() < 5 || fa_sk.inputs[4] == nullptr) return false;
    if (fa_kv.inputs.size() >= 5 && fa_kv.inputs[4] != nullptr) return false;
    if (fa_sk.inputs.size() < 4 || fa_kv.inputs.size() < 4) return false;

    for (int s = 0; s < 4; ++s) {
        const ggml_tensor * a = fa_sk.inputs[s];
        const ggml_tensor * b = fa_kv.inputs[s];
        if ((a == nullptr) != (b == nullptr)) return false;
        if (a != nullptr && (!htp_same_tensor_data(a, b) || !ggml_are_same_shape(a, b) || !ggml_are_same_stride(a, b))) {
            return false;
        }
    }

    const auto * kp_sk = fa_sk.kparams<htp_fa_kernel_params>();
    const auto * kp_kv = fa_kv.kparams<htp_fa_kernel_params>();
    if ((kp_sk->flags & HTP_FA_FLAG_QSA_STATS) != 0) return false;
    if (kp_sk->scale != kp_kv->scale || kp_sk->max_bias != kp_kv->max_bias ||
        kp_sk->logit_softcap != kp_kv->logit_softcap) {
        return false;
    }

    const ggml_tensor * q     = fa_sk.inputs[0];
    const ggml_tensor * sinks = fa_sk.inputs[4];
    const ggml_tensor * o_sk  = fa_sk.outputs[0];
    const ggml_tensor * qsa_stats = ops[17].outputs[0];
    if (!q || !sinks || !o_sk || !qsa_stats) return false;
    if (q->ne[3] != 1) return false;
    if (qsa_stats->type != GGML_TYPE_F32 || !ggml_is_contiguous(qsa_stats) ||
        qsa_stats->ne[0] != 2 * q->ne[2] || qsa_stats->ne[1] != q->ne[1] ||
        qsa_stats->ne[2] != 1 || qsa_stats->ne[3] != 1) {
        return false;
    }

    // Verify exact data-flow wiring across ops[1..17]
    if (!htp_same_tensor_data(ops[1].inputs[0],  o_sk))             return false;
    if (!htp_same_tensor_data(ops[2].inputs[0],  ops[1].outputs[0])) return false;
    if (!htp_same_tensor_data(ops[4].inputs[0],  fa_kv.outputs[0])) return false;
    if (!htp_same_tensor_data(ops[5].inputs[0],  ops[4].outputs[0])) return false;
    if (!htp_same_tensor_data(ops[6].inputs[0],  ops[5].outputs[0])) return false;
    if (ops[7].inputs.size() < 2 ||
        !htp_same_tensor_data(ops[7].inputs[0],  ops[2].outputs[0]) ||
        !htp_same_tensor_data(ops[7].inputs[1],  ops[6].outputs[0])) return false;
    if (!htp_same_tensor_data(ops[8].inputs[0],  ops[7].outputs[0])) return false;
    if (!htp_same_tensor_data(ops[9].inputs[0],  ops[8].outputs[0])) return false;
    if (!htp_same_tensor_data(ops[10].inputs[0], ops[9].outputs[0])) return false;
    if (!htp_same_tensor_data(ops[11].inputs[0], ops[9].outputs[0])) return false;
    if (!htp_same_tensor_data(ops[12].inputs[0], ops[10].outputs[0])) return false;
    if (ops[13].inputs.size() < 2 ||
        !htp_same_tensor_data(ops[13].inputs[0], ops[11].outputs[0]) ||
        !htp_same_tensor_data(ops[13].inputs[1], ops[12].outputs[0])) return false;
    if (ops[14].inputs.size() < 2 ||
        !htp_same_tensor_data(ops[14].inputs[0], ops[13].outputs[0]) ||
        !htp_same_tensor_data(ops[14].inputs[1], sinks)) return false;
    if (!htp_same_tensor_data(ops[15].inputs[0], ops[14].outputs[0])) return false;
    if (!htp_same_tensor_data(ops[16].inputs[0], ops[15].outputs[0])) return false;
    if (ops[17].inputs.size() < 2 ||
        !htp_same_tensor_data(ops[17].inputs[0], ops[10].outputs[0]) ||
        !htp_same_tensor_data(ops[17].inputs[1], ops[16].outputs[0])) return false;

    // Check constants on CLAMP[9], SCALE[10], SCALE[15], CONCAT[17]
    float c9_min = 0.0f, c9_max = 0.0f, s10_sc = 0.0f, s10_bi = 0.0f, s15_sc = 0.0f, s15_bi = 0.0f;
    memcpy(&c9_min, &ops[9].params[0],  sizeof(float));
    memcpy(&c9_max, &ops[9].params[1],  sizeof(float));
    memcpy(&s10_sc, &ops[10].params[0], sizeof(float));
    memcpy(&s10_bi, &ops[10].params[1], sizeof(float));
    memcpy(&s15_sc, &ops[15].params[0], sizeof(float));
    memcpy(&s15_bi, &ops[15].params[1], sizeof(float));
    if (std::fabs(c9_min - 1.0e-6f) > 1.0e-9f || std::fabs(c9_max - (1.0f - 1.0e-6f)) > 1.0e-6f) return false;
    if (std::fabs(s10_sc + 1.0f) > 1.0e-6f || std::fabs(s10_bi - 1.0f) > 1.0e-6f) return false;
    if (std::fabs(s15_sc - 0.1f) > 1.0e-6f || std::fabs(s15_bi) > 1.0e-6f) return false;
    const auto * ck = ops[17].kparams<htp_concat_kernel_params>();
    if (ck->dim != 0) return false;

    // Ensure dsts[1] (qsa_stats) does not alias any input or dsts[0]
    if (htp_tensors_overlap(qsa_stats, o_sk)) return false;
    for (const auto * in : fa_sk.inputs) {
        if (in && htp_tensors_overlap(qsa_stats, in)) return false;
    }

    htp_fa_kernel_params new_kp = *kp_sk;
    new_kp.flags |= HTP_FA_FLAG_QSA_STATS;
    fa_sk.set_kparams(new_kp);
    fa_sk.outputs.push_back(qsa_stats);
    for (unsigned int i = 1u; i < 18u; ++i) {
        if (ops[i].node) fa_sk.fused.push_back(ops[i].node);
        for (const auto * f : ops[i].fused) fa_sk.fused.push_back(f);
    }

    n_ops = 1u;
    return true;
}

// Fused Direct Indirect QSA KV Gather 3->1:
//   ops[0]: HTP_OP_GET_ROWS (HEAD_SPLIT_{Q8_0,F16}[+CONCAT], src0->type == dst->type) -> K_cat
//   ops[1]: HTP_OP_GET_ROWS (HEAD_SPLIT_{Q8_0,F16}[+CONCAT], same cells & tail flag) -> V_cat
//   ops[2]: HTP_OP_FLASH_ATTN_EXT (HMX, optional HTP_FA_FLAG_QSA_STATS) consuming (Q, K_cat, V_cat, mask[, sinks])
// Collapses into 1 HTP_OP_FLASH_ATTN_EXT (flags |= HTP_FA_FLAG_QSA_GATHER) reading
// k_raw/v_raw directly via cells (+ optional k_blk/v_blk tail) with zero K_cat/V_cat DDR round-trip.
bool htp_fusion_try_fuse_fa_qsa_gather(
        const struct ggml_hexagon_session * sess,
        struct htp_opnode * ops,
        unsigned int & n_ops,
        const uint32_t * op_flags,
        bool after_qsa_stats) {
    if (!opt_opfusion || !htp_fusion_enabled(HTP_FUSE_FA_QSA_GATHER)) return false;
    if (htp_session_mdev_count(sess) > 1) return false;
    if (n_ops != 3u) return false;

    for (unsigned int i = 0u; i < 3u; ++i) {
        if (op_flags && (op_flags[i] & HTP_OPFLAGS_Q4_DSP_BOUNDARY) != 0u) return false;
    }

    const htp_opnode & op_k  = ops[0];
    const htp_opnode & op_v  = ops[1];
    htp_opnode &       op_fa = ops[2];

    if (op_k.opcode != HTP_OP_GET_ROWS || op_v.opcode != HTP_OP_GET_ROWS ||
        op_fa.opcode != HTP_OP_FLASH_ATTN_EXT) {
        return false;
    }
    if (op_k.outputs.size() != 1u || op_v.outputs.size() != 1u || op_fa.outputs.empty()) {
        return false;
    }

    const auto * kp_k  = op_k.kparams<htp_get_rows_kernel_params>();
    const auto * kp_v  = op_v.kparams<htp_get_rows_kernel_params>();
    const auto * kp_fa = op_fa.kparams<htp_fa_kernel_params>();

    auto is_raw_head_split = [](const htp_get_rows_kernel_params * kp, const htp_opnode & op) -> bool {
        if (kp->kernel_type != HTP_GET_ROWS_KERNEL_HEAD_SPLIT_Q8_0 &&
            kp->kernel_type != HTP_GET_ROWS_KERNEL_HEAD_SPLIT_F16) {
            return false;
        }
        const bool has_tail = (kp->flags & HTP_GET_ROWS_FLAG_HEAD_SPLIT_CONCAT) != 0u;
        if (op.inputs.size() != (has_tail ? 3u : 2u)) return false;
        const ggml_tensor * s0 = op.inputs[0];
        const ggml_tensor * d0 = op.outputs[0];
        if (!s0 || !d0 || s0->type != d0->type) return false;
        if (s0->type != GGML_TYPE_Q8_0 && s0->type != GGML_TYPE_F16) return false;
        return true;
    };

    if (!is_raw_head_split(kp_k, op_k) || !is_raw_head_split(kp_v, op_v)) {
        return false;
    }

    const bool has_tail_k = (kp_k->flags & HTP_GET_ROWS_FLAG_HEAD_SPLIT_CONCAT) != 0u;
    const bool has_tail_v = (kp_v->flags & HTP_GET_ROWS_FLAG_HEAD_SPLIT_CONCAT) != 0u;
    if (has_tail_k != has_tail_v) return false;

    const ggml_tensor * k_raw = op_k.inputs[0];
    const ggml_tensor * cells = op_k.inputs[1];
    const ggml_tensor * k_blk = has_tail_k ? op_k.inputs[2] : nullptr;
    const ggml_tensor * v_raw = op_v.inputs[0];
    const ggml_tensor * v_blk = has_tail_v ? op_v.inputs[2] : nullptr;
    const ggml_tensor * k_cat = op_k.outputs[0];
    const ggml_tensor * v_cat = op_v.outputs[0];

    if (!k_raw || !v_raw || !cells || op_v.inputs[1] != cells) return false;
    if (has_tail_k && (!k_blk || !v_blk || k_blk->ne[1] != v_blk->ne[1])) return false;

    if (op_fa.inputs.size() < 4u || op_fa.inputs[1] != k_cat || op_fa.inputs[2] != v_cat) {
        return false;
    }

    auto kv_can_elide = [after_qsa_stats](const ggml_tensor * t) -> bool {
        if (!t) return false;
        if (ggml_hexagon_tensor_is_fuseable(t)) return true;
        return after_qsa_stats && ggml_hexagon_tensor_is_dual_fa_only(t);
    };
    if (!kv_can_elide(k_cat) || !kv_can_elide(v_cat)) return false;

    if (kp_fa->kernel_type != HTP_FA_KERNEL_HMX ||
        (kp_fa->flags & HTP_FA_FLAG_QSA_GATHER) != 0u ||
        kp_fa->u.hmx.mask_broadcast == 0 ||
        kp_fa->max_bias != 0.0f || kp_fa->logit_softcap != 0.0f) {
        return false;
    }

    const ggml_tensor * q     = op_fa.inputs[0];
    const ggml_tensor * mask  = op_fa.inputs[3];
    const ggml_tensor * sinks = (op_fa.inputs.size() >= 5u) ? op_fa.inputs[4] : nullptr;
    const ggml_tensor * dst0  = op_fa.outputs[0];
    const ggml_tensor * dst1  = (op_fa.outputs.size() >= 2u) ? op_fa.outputs[1] : nullptr;
    if (!q || !mask || !dst0) return false;
    if (q->ne[3] != 1 || q->ne[1] <= 0 || q->ne[1] > 16) return false;

    const uint32_t DK         = (uint32_t) q->ne[0];
    const uint32_t DV         = (uint32_t) v_cat->ne[0];
    const uint32_t n_kv_heads = (uint32_t) k_cat->ne[2];
    const uint32_t N_pre      = (uint32_t) cells->ne[0];
    const uint32_t B_tail     = has_tail_k ? (uint32_t) k_blk->ne[1] : 0u;
    const uint32_t nek1       = N_pre + B_tail;

    if (DK == 0u || DV == 0u || n_kv_heads == 0u || kp_fa->G == 0u ||
        (uint32_t) q->ne[2] != kp_fa->G * n_kv_heads ||
        (uint32_t) k_cat->ne[0] != DK || (uint32_t) k_cat->ne[1] != nek1 ||
        (uint32_t) v_cat->ne[1] != nek1 || (uint32_t) v_cat->ne[2] != n_kv_heads ||
        N_pre == 0u || N_pre > 4096u || nek1 > 4128u ||
        mask->type != GGML_TYPE_F16 || mask->nb[0] != sizeof(uint16_t) ||
        (uint32_t) mask->ne[0] < nek1 || mask->ne[1] < q->ne[1] ||
        k_raw->ne[0] != (int64_t) DK * n_kv_heads || v_raw->ne[0] != (int64_t) DV * n_kv_heads ||
        k_raw->ne[1] <= 0 || k_raw->ne[1] >= (int64_t) 0x80000000u || k_raw->ne[1] != v_raw->ne[1] ||
        k_raw->ne[2] != 1 || k_raw->ne[3] != 1 || v_raw->ne[2] != 1 || v_raw->ne[3] != 1 ||
        ggml_hexagon_tensor_is_tiled(k_raw) || ggml_hexagon_tensor_is_tiled(v_raw)) {
        return false;
    }

    constexpr size_t k_dma_2d_max = 0xFFFFu; // conservative v73+ 2D DMA stride/row-size ceiling
    auto qsa_kv_row_size = [](ggml_type t, uint32_t dim) -> size_t {
        if (t == GGML_TYPE_F16)  return (size_t) dim * sizeof(uint16_t);
        if (t == GGML_TYPE_Q8_0) return (dim % 32u == 0u) ? ((size_t) (dim / 32u) * 34u) : 0u;
        return 0u;
    };
    const size_t size_k_row        = qsa_kv_row_size(k_raw->type, DK);
    const size_t size_v_row        = qsa_kv_row_size(v_raw->type, DV);
    const uint32_t DK_pad          = hex_round_up(DK, 32u);
    const uint32_t DV_pad          = hex_round_up(DV, 32u);
    const size_t size_k_row_padded = hex_round_up((size_t) DK_pad * sizeof(uint16_t), 128u);
    const size_t size_v_row_padded = hex_round_up((size_t) DV_pad * sizeof(uint16_t), 128u);
    if (size_k_row == 0u || size_v_row == 0u ||
        k_raw->nb[1] < (size_t) n_kv_heads * size_k_row ||
        v_raw->nb[1] < (size_t) n_kv_heads * size_v_row ||
        (size_k_row | k_raw->nb[1] | size_k_row_padded) > k_dma_2d_max ||
        (size_v_row | v_raw->nb[1] | size_v_row_padded) > k_dma_2d_max) {
        return false;
    }
    if (has_tail_k &&
        (k_blk->type != k_raw->type || v_blk->type != v_raw->type ||
         k_blk->ne[0] != DK || k_blk->ne[2] != n_kv_heads || k_blk->ne[3] != 1 ||
         v_blk->ne[0] != DV || v_blk->ne[2] != n_kv_heads || v_blk->ne[3] != 1 ||
         k_blk->nb[1] < size_k_row || v_blk->nb[1] < size_v_row ||
         k_blk->nb[1] > k_dma_2d_max || v_blk->nb[1] > k_dma_2d_max)) {
        return false;
    }

    // Ensure multi-chunk QSA gather has pipeline enabled (single-chunk nek1 <= Bc needs only [0] buffers).
    htp_fa_kernel_params new_kp = *kp_fa;
    const size_t vtcm_budget    = htp_session_vtcm_size(sess);
    if (new_kp.Bc == 0u) {
        return false;
    }
    const uint32_t worst_chunks = (nek1 + new_kp.Bc - 1u) / new_kp.Bc;
    if (worst_chunks == 0u || worst_chunks > 64u) {
        return false;
    }
    if (nek1 > new_kp.Bc && new_kp.u.hmx.pipeline == 0) {
        if (new_kp.n_hvx < 2u) return false;
        const size_t pipe_vtcm = hmx_fa_compute_vtcm_usage(
            new_kp.G, DK_pad, DV_pad, new_kp.Br, new_kp.Bc, new_kp.n_hvx,
            true, q->type == GGML_TYPE_F32, true, sinks != nullptr, (uint32_t) q->ne[2]);
        if (pipe_vtcm > vtcm_budget) return false;
        new_kp.u.hmx.pipeline = 1;
        new_kp.vtcm_size      = (uint32_t) pipe_vtcm;
    }

    // Verify scratch (cells + raw mask + active_cols) fits inside k_tile_bytes * (pipeline ? 2 : 1)
    // and worst-case compacted mask chunks fit inside VTCM mask buffer or conservative DDR spad tail.
    struct hmx_fa_vtcm_layout L;
    hmx_fa_vtcm_layout_build(&L, new_kp.G, DK_pad, DV_pad, new_kp.Br, new_kp.Bc, new_kp.n_hvx,
                             new_kp.u.hmx.pipeline != 0, q->type == GGML_TYPE_F32, true,
                             sinks != nullptr, (uint32_t) q->ne[2]);
    if (L.total_bytes > vtcm_budget) return false;

    const size_t idx_elem_size    = (cells->type == GGML_TYPE_I64) ? sizeof(uint64_t) : sizeof(uint32_t);
    const size_t cells_bytes      = (size_t) N_pre * idx_elem_size;
    const size_t cells_al         = hex_round_up(cells_bytes, 128u);
    const size_t mask_row_bytes   = (size_t) nek1 * sizeof(uint16_t);
    const size_t mask_src_stride  = hex_round_up(mask_row_bytes, 128u);
    const size_t cols_bytes       = hex_round_up((size_t) nek1 * sizeof(uint16_t), 128u);
    const size_t scan_scratch     = L.k_tile_bytes * (new_kp.u.hmx.pipeline ? 2u : 1u);
    const size_t chunk_mask_bytes = (size_t) q->ne[1] * L.mask_buf_row_stride * sizeof(uint16_t);
    const size_t vtcm_mask_total  = L.m_buf_slot_bytes * HMX_FA_DMA_CACHE_SIZE;
    // Conservative DDR spad tail floor (HTP_DDR_SPAD_SIZE=512 KiB minus hmx_fa_ddr_spad ~85 KiB).
    constexpr size_t k_ddr_mask_budget_floor = 256u * 1024u;
    if (chunk_mask_bytes == 0u) return false;
    const uint32_t vtcm_max_chunks = (uint32_t) (vtcm_mask_total / chunk_mask_bytes);
    const uint32_t ddr_max_chunks  = (uint32_t) (k_ddr_mask_budget_floor / chunk_mask_bytes);
    const uint32_t max_chunks      = (std::min)(64u, (std::max)(vtcm_max_chunks, ddr_max_chunks));
    if (cells_bytes > k_dma_2d_max ||
        mask_src_stride > k_dma_2d_max ||
        (q->ne[1] > 1 && (mask->nb[1] < mask_row_bytes || mask->nb[1] > k_dma_2d_max)) ||
        cells_al + (size_t) q->ne[1] * mask_src_stride + cols_bytes > scan_scratch ||
        worst_chunks > max_chunks) {
        return false;
    }

    // Ensure outputs do not overlap newly wired raw/cell/tail inputs.
    const ggml_tensor * new_ins[] = { k_raw, v_raw, cells, k_blk, v_blk };
    for (const ggml_tensor * in : new_ins) {
        if (!in) continue;
        if (htp_tensors_overlap(dst0, in)) return false;
        if (dst1 && htp_tensors_overlap(dst1, in)) return false;
    }

    new_kp.flags |= HTP_FA_FLAG_QSA_GATHER;
    op_fa.set_kparams(new_kp);
    const size_t need_inputs = has_tail_k ? 8u : 6u;
    while (op_fa.inputs.size() < need_inputs) {
        op_fa.inputs.push_back(nullptr);
    }
    op_fa.inputs[1] = k_raw;
    op_fa.inputs[2] = v_raw;
    op_fa.inputs[5] = cells;
    if (has_tail_k) {
        op_fa.inputs[6] = k_blk;
        op_fa.inputs[7] = v_blk;
    }

    if (op_k.node) op_fa.fused.push_back(op_k.node);
    for (const auto * f : op_k.fused) op_fa.fused.push_back(f);
    if (op_v.node) op_fa.fused.push_back(op_v.node);
    for (const auto * f : op_v.fused) op_fa.fused.push_back(f);

    ops[0] = std::move(op_fa);
    n_ops  = 1u;
    return true;
}

// Fused CLSM dynamic gate 5->1:
//   ops[0]: HTP_OP_UNARY_TANH(dyn_g [C, M]) -> t0
//   ops[1]: HTP_OP_SCALE(t0, scale, bias=0) -> t1
//   ops[2]: HTP_OP_ADD(t1, base_scale [C, 1]) -> t2
//   ops[3]: HTP_OP_MUL(go [C, M], t2) -> t3
//   ops[4]: HTP_OP_ADD(ao [C, M], t3) -> dst [C, M]
// Collapses into 1 HTP_OP_UNARY_TANH (HTP_TANH_VARIANT_CLSM_GATE).
bool htp_fusion_try_fuse_clsm_gate(
        const struct ggml_hexagon_session * sess,
        struct htp_opnode * ops,
        unsigned int & n_ops,
        const uint32_t * op_flags) {
    if (!opt_opfusion || !htp_fusion_enabled(HTP_FUSE_CLSM_GATE)) return false;
    if (htp_session_mdev_count(sess) > 1) return false;
    if (n_ops < 5u) return false;

    const htp_opnode & op0 = ops[0]; // TANH
    const htp_opnode & op1 = ops[1]; // SCALE
    const htp_opnode & op2 = ops[2]; // ADD(t1, base_scale)
    const htp_opnode & op3 = ops[3]; // MUL(go, t2)
    const htp_opnode & op4 = ops[4]; // ADD(ao, t3)

    if (op0.opcode != HTP_OP_UNARY_TANH || op0.params[15] != HTP_TANH_VARIANT_NONE ||
        op1.opcode != HTP_OP_SCALE || op2.opcode != HTP_OP_ADD ||
        op3.opcode != HTP_OP_MUL   || op4.opcode != HTP_OP_ADD) {
        return false;
    }
    for (unsigned int i = 0; i < 5u; ++i) {
        if (!ops[i].fused.empty() || ops[i].outputs.size() != 1u || !ops[i].node) return false;
        if (i > 0u && op_flags && op_flags[i] != 0u) return false;
    }
    if (op0.inputs.size() != 1u || op1.inputs.size() != 1u ||
        op2.inputs.size() != 2u || op3.inputs.size() != 2u || op4.inputs.size() != 2u) {
        return false;
    }

    // Use the uncollapsed ggml_tensor nodes to preserve [C, M] shape (htp_opnode_collapse
    // may have reshaped op0/op1 inputs to [512, N]).
    const ggml_tensor * dyn_g = op0.node->src[0];
    const ggml_tensor * t0    = op0.node;
    const ggml_tensor * t1    = op1.node;
    const ggml_tensor * t2    = op2.node;
    const ggml_tensor * t3    = op3.node;
    const ggml_tensor * dst   = op4.outputs[0];

    if (!dyn_g || !dst ||
        !ggml_hexagon_tensor_is_fuseable(t0) || !ggml_hexagon_tensor_is_fuseable(t1) ||
        !ggml_hexagon_tensor_is_fuseable(t2) || !ggml_hexagon_tensor_is_fuseable(t3)) {
        return false;
    }
    if (!htp_same_tensor_data(op1.node->src[0], t0)) return false;

    float scale = 0.0f, bias = 0.0f;
    memcpy(&scale, &op1.params[0], sizeof(float));
    memcpy(&bias,  &op1.params[1], sizeof(float));
    if (bias != 0.0f) return false;

    const ggml_tensor * base_scale = nullptr;
    if (htp_same_tensor_data(op2.inputs[0], t1))      base_scale = op2.inputs[1];
    else if (htp_same_tensor_data(op2.inputs[1], t1)) base_scale = op2.inputs[0];
    else return false;

    const ggml_tensor * go = nullptr;
    if (htp_same_tensor_data(op3.inputs[0], t2))      go = op3.inputs[1];
    else if (htp_same_tensor_data(op3.inputs[1], t2)) go = op3.inputs[0];
    else return false;

    const ggml_tensor * ao = nullptr;
    if (htp_same_tensor_data(op4.inputs[0], t3))      ao = op4.inputs[1];
    else if (htp_same_tensor_data(op4.inputs[1], t3)) ao = op4.inputs[0];
    else return false;

    if (dyn_g->type != GGML_TYPE_F32 || base_scale->type != GGML_TYPE_F32 ||
        go->type != GGML_TYPE_F32 || ao->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(dyn_g) || !ggml_is_contiguous(base_scale) ||
        !ggml_is_contiguous(go) || !ggml_is_contiguous(ao) || !ggml_is_contiguous(dst)) {
        return false;
    }
    const int64_t ne0   = dyn_g->ne[0];
    const int64_t nrows = dyn_g->ne[1] * dyn_g->ne[2] * dyn_g->ne[3];
    if (ne0 <= 0 || (ne0 & 31) != 0 || nrows <= 0) return false;
    if (!ggml_are_same_shape(dyn_g, go) || !ggml_are_same_shape(dyn_g, ao) || !ggml_are_same_shape(dyn_g, dst)) {
        return false;
    }
    if (base_scale->ne[0] != ne0 || base_scale->ne[1] != 1 || base_scale->ne[2] != 1 || base_scale->ne[3] != 1) {
        return false;
    }

    // Disallow cross-row aliasing with dst (same-address in-place on dyn_g/go/ao is safe per row,
    // because each thread reads its full row into VTCM before writing dst, but check non-overlap
    // with base_scale and partial overlap with dyn_g/go/ao).
    if (htp_tensors_overlap(dst, base_scale)) return false;
    if ((dst->data != dyn_g->data && htp_tensors_overlap(dst, dyn_g)) ||
        (dst->data != go->data    && htp_tensors_overlap(dst, go)) ||
        (dst->data != ao->data    && htp_tensors_overlap(dst, ao))) {
        return false;
    }

    const size_t   row_aligned = hex_round_up((size_t) ne0 * sizeof(float), 128);
    const uint32_t max_hvx     = htp_session_n_hvx(sess);
    const uint32_t n_hvx       = (std::min)(max_hvx, (uint32_t) nrows);
    const size_t   total_vtcm  = row_aligned + (size_t) n_hvx * 3u * row_aligned;
    if (total_vtcm > htp_session_vtcm_size(sess)) return false;

    htp_opnode out(HTP_OP_UNARY_TANH);
    out.node    = op4.node;
    out.inputs  = { dyn_g, base_scale, go, ao };
    out.outputs = { dst };
    memset(out.params, 0, sizeof(out.params));
    memcpy(&out.params[1], &scale, sizeof(float));
    out.params[15] = HTP_TANH_VARIANT_CLSM_GATE;

    htp_unary_kernel_params kp{};
    kp.n_hvx     = n_hvx;
    kp.vtcm_size = (uint32_t) total_vtcm;
    out.set_kparams(kp);

    out.fused.push_back(op0.node);
    out.fused.push_back(op1.node);
    out.fused.push_back(op2.node);
    out.fused.push_back(op3.node);

    ops[0] = std::move(out);
    n_ops  = 1u;
    return true;
}

// Fused TOP_K + GET_ROWS(reshape(src0, [1, V, B]), topk_idx) -> HTP_OP_TOP_K (HTP_SORT_VARIANT_TOP_K_VALUES).
// Emits both dsts[0]=topk_idx [k, B] I32 and dsts[1]=topk_vals [1, k, B] F32 directly from VTCM.
static bool fuse_top_k_get_rows(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (prev.opcode != HTP_OP_TOP_K || prev.params[15] != HTP_SORT_VARIANT_NONE) return false;
    if (cur.opcode != HTP_OP_GET_ROWS) return false;
    if (htp_session_mdev_count(sess) > 1) return false;
    if (!cur.fused.empty() || prev.inputs.size() != 1u || prev.outputs.size() != 1u ||
        cur.inputs.size() != 2u || cur.outputs.size() != 1u) {
        return false;
    }

    const ggml_tensor * logits   = prev.inputs[0];
    const ggml_tensor * idx_out  = prev.outputs[0];
    const ggml_tensor * rows_in  = cur.inputs[0];
    const ggml_tensor * idx_in   = cur.inputs[1];
    const ggml_tensor * vals_out = cur.outputs[0];
    if (!logits || !idx_out || !rows_in || !idx_in || !vals_out) return false;

    if (!htp_same_tensor_data(idx_in, idx_out) || !htp_same_tensor_data(rows_in, logits)) return false;
    if (logits->type != GGML_TYPE_F32 || rows_in->type != GGML_TYPE_F32 ||
        idx_out->type != GGML_TYPE_I32 || vals_out->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(logits) || !ggml_is_contiguous(rows_in) ||
        !ggml_is_contiguous(idx_out) || !ggml_is_contiguous(vals_out)) {
        return false;
    }
    if (logits->ne[2] != 1 || logits->ne[3] != 1 || logits->ne[1] <= 1) return false;
    const int64_t V = logits->ne[0];
    const int64_t B = logits->ne[1];
    const int64_t K = idx_out->ne[0];
    if (idx_out->ne[1] != B || idx_out->ne[2] != 1 || idx_out->ne[3] != 1) return false;
    if (rows_in->ne[0] != 1 || rows_in->ne[1] != V || rows_in->ne[2] != B || rows_in->ne[3] != 1) return false;
    if (vals_out->ne[0] != 1 || vals_out->ne[1] != K || vals_out->ne[2] != B || vals_out->ne[3] != 1) return false;

    // Must take the stream_scan path in htp_sort_multi_row_job.
    const auto * sk = prev.kparams<htp_sort_kernel_params>();
    if (!sk || sk->tiled_mode != 0 || sk->is_top_k == 0) return false;
    if (!htp_sort_is_small_top_k_scan(true, (uint32_t) V, (uint32_t) K)) return false;
    if ((uint32_t) V < 16384u || (uint32_t) sk->chunk_elems < 16384u) return false;

    if (htp_tensors_overlap(vals_out, logits) || htp_tensors_overlap(vals_out, idx_out)) return false;

    prev.params[15] = HTP_SORT_VARIANT_TOP_K_VALUES;
    prev.outputs.push_back(vals_out);
    prev.fused.push_back(cur.node);
    return true;
}

bool htp_fusion_try_fuse(const struct ggml_hexagon_session * sess, struct htp_opnode & prev, const struct htp_opnode & cur) {
    if (!opt_opfusion) return false;
    if ((prev.node && strstr(prev.node->name, "/q4_nf") != nullptr) ||
        (cur.node && strstr(cur.node->name, "/q4_nf") != nullptr)) return false;

    switch (cur.opcode) {
        case HTP_OP_ADD:
            return (htp_fusion_enabled(HTP_FUSE_ALLREDUCE_ADD) && fuse_allreduce_add(sess, prev, cur)) ||
                   (htp_fusion_enabled(HTP_FUSE_QSA_LONGCTX)   && fuse_lightning_indexer_add(sess, prev, cur)) ||
                   (htp_fusion_enabled(HTP_FUSE_MUL_MAT_ADD)   && fuse_mul_mat_add(sess, prev, cur))   ||
                   (htp_fusion_enabled(HTP_FUSE_RMS_NORM_MUL_ADD) && fuse_rms_norm_mul_add(sess, prev, cur)) ||
                   (htp_fusion_enabled(HTP_FUSE_RMS_NORM_MUL_ADD) && fuse_norm_mul_add(sess, prev, cur)) ||
                   (htp_fusion_enabled(HTP_FUSE_MUL_SCALAR_ADD) && fuse_mul_scalar_add(sess, prev, cur)) ||
                   (htp_fusion_enabled(HTP_FUSE_WSUM_SHEXP)    && fuse_wsum_shexp_add(sess, prev, cur)) ||
                   (htp_fusion_enabled(HTP_FUSE_DFLASH2_CONV)  && fuse_dflash2_conv_add(sess, prev, cur)) ||
                   (htp_fusion_enabled(HTP_FUSE_BINARY_NX)     && fuse_binary_nx(sess, prev, cur));
        case HTP_OP_RMS_NORM:
            return htp_fusion_enabled(HTP_FUSE_DSV4_HC_POST_RMS) && fuse_dsv4_hc_post_rms_norm(sess, prev, cur);
        case HTP_OP_NORM:
            return htp_fusion_enabled(HTP_FUSE_ADD_NORM) && fuse_add_norm(sess, prev, cur);
        case HTP_OP_MUL:
            return (htp_fusion_enabled(HTP_FUSE_GDN_GATE_PREP)  && fuse_gdn_gate_prep(sess, prev, cur)) ||
                   (htp_fusion_enabled(HTP_FUSE_DSV4_HC_POST_RMS) && fuse_dsv4_hc_post_rms_norm_mul(sess, prev, cur)) ||
                   (htp_fusion_enabled(HTP_FUSE_RMS_NORM_MUL)   && fuse_rms_norm_mul(sess, prev, cur))   ||
                   (htp_fusion_enabled(HTP_FUSE_RMS_NORM_MUL)   && fuse_norm_mul(sess, prev, cur))       ||
                   (htp_fusion_enabled(HTP_FUSE_UNARY_MUL_GLU)  && fuse_unary_mul_glu(sess, prev, cur))  ||
                   (htp_fusion_enabled(HTP_FUSE_MUL_MUL_SCALAR) && fuse_mul_mul_scalar(sess, prev, cur)) ||
                   (htp_fusion_enabled(HTP_FUSE_BINARY_NX)      && fuse_binary_nx(sess, prev, cur))      ||
                   (htp_fuse_attn_rope_enabled() && htp_fusion_enabled(HTP_FUSE_ROPE_HADAMARD) &&
                    fuse_rope_post_scale(sess, prev, cur));
        case HTP_OP_SUB:
            return htp_fusion_enabled(HTP_FUSE_BINARY_NX) && fuse_binary_nx(sess, prev, cur);
        case HTP_OP_DIV:
            return (opt_fuse_wnorm && htp_fusion_enabled(HTP_FUSE_ROWNORM_DIV) && fuse_rows_norm_div(sess, prev, cur)) ||
                   (htp_fusion_enabled(HTP_FUSE_BINARY_NX) && fuse_binary_nx(sess, prev, cur));
        case HTP_OP_SCALE:
            return (htp_fusion_enabled(HTP_FUSE_RMS_NORM_SCALE) && fuse_rms_norm_scale(sess, prev, cur)) ||
                   (htp_fusion_enabled(HTP_FUSE_SCALE_UNARY)    && fuse_sigmoid_scale(sess, prev, cur)) ||
                   (opt_fuse_router                             && fuse_moe_router_scale(sess, prev, cur));
        case HTP_OP_UNARY_SILU:
            return (htp_fusion_enabled(HTP_FUSE_SSM_CONV_SILU)  && fuse_ssm_conv_silu(sess, prev, cur)) ||
                   (htp_fusion_enabled(HTP_FUSE_SCALE_UNARY)    && fuse_scale_unary(sess, prev, cur));
        case HTP_OP_UNARY_GELU:
            return htp_fusion_enabled(HTP_FUSE_MUL_MAT_GELU) && fuse_mul_mat_gelu(sess, prev, cur);
        case HTP_OP_UNARY_SOFTPLUS:
            return htp_fusion_enabled(HTP_FUSE_GDN_GATE_PREP) && fuse_add_softplus(sess, prev, cur);
        case HTP_OP_UNARY_SIGMOID:
            return (htp_fusion_enabled(HTP_FUSE_GDN_GATE_PREP) && fuse_gdn_gate_beta_prep(sess, prev, cur)) ||
                   (htp_fusion_enabled(HTP_FUSE_SCALE_UNARY)   && fuse_scale_unary(sess, prev, cur)) ||
                   (htp_fusion_enabled(HTP_FUSE_SWIGLU_MUL_MAT_ID) && fuse_mul_mat_sigmoid(sess, prev, cur));
        case HTP_OP_GLU_SWIGLU:
            return htp_fusion_try_fuse_nx_swiglu(sess, prev, cur);
        case HTP_OP_ROPE:
            return htp_fuse_attn_rope_enabled() && fuse_rms_norm_mul_rope(sess, prev, cur);
        case HTP_OP_HADAMARD:
            return htp_fuse_attn_rope_enabled() && htp_fusion_enabled(HTP_FUSE_ROPE_HADAMARD) &&
                   fuse_rope_hadamard(sess, prev, cur);
        case HTP_OP_SET_ROWS:
            return htp_fuse_attn_rope_enabled() && fuse_rope_set_rows(sess, prev, cur);
        case HTP_OP_SSM_CONV:
            return htp_fusion_enabled(HTP_FUSE_CONCAT_SSM_CONV) &&
                   (fuse_concat_ssm_conv(sess, prev, cur) || fuse_cont_transpose_ssm_conv(sess, prev, cur));
        case HTP_OP_GET_ROWS:
            return (htp_fusion_enabled(HTP_FUSE_REPEAT_GET_ROWS) && fuse_repeat_get_rows(sess, prev, cur)) ||
                   (htp_fusion_enabled(HTP_FUSE_TOP_K_VALUES)    && fuse_top_k_get_rows(sess, prev, cur));
        case HTP_OP_CLAMP:
            return opt_fuse_wnorm && htp_fusion_enabled(HTP_FUSE_SUM_CLAMP) && fuse_sum_rows_clamp(sess, prev, cur);
        case HTP_OP_CPY:
            return (htp_fuse_attn_rope_enabled() && htp_fusion_enabled(HTP_FUSE_ROPE_PERMUTE_F16) &&
                    fuse_rope_permute_f16(sess, prev, cur)) ||
                   (htp_fuse_attn_rope_enabled() && htp_fusion_enabled(HTP_FUSE_ROPE_HADAMARD) &&
                    fuse_hadamard_cpy_f16(sess, prev, cur)) ||
                   (htp_fusion_enabled(HTP_FUSE_CONCAT_COPY) && fuse_concat_copy(sess, prev, cur)) ||
                   (htp_fusion_enabled(HTP_FUSE_CONCAT_COPY) && fuse_topk_multi_copy(sess, prev, cur)) ||
                   (htp_fusion_enabled(HTP_FUSE_QSA_LONGCTX) && fuse_topk_copy(sess, prev, cur)) ||
                   (htp_fusion_enabled(HTP_FUSE_GET_ROWS_TRANSPOSE) && fuse_get_rows_transpose(sess, prev, cur)) ||
                   (htp_fusion_enabled(HTP_FUSE_GET_ROWS_HEAD_SPLIT) && fuse_get_rows_head_split_f16(sess, prev, cur)) ||
                   (htp_fusion_enabled(HTP_FUSE_GDN_CPY)     && fuse_gdn_cpy(sess, prev, cur));
        case HTP_OP_CONCAT:
            return htp_fusion_enabled(HTP_FUSE_GET_ROWS_HEAD_SPLIT) && fuse_get_rows_head_split_concat(sess, prev, cur);
        case HTP_OP_MUL_MAT:
            return (htp_fusion_enabled(HTP_FUSE_MUL_MAT_NX) && fuse_mul_mat_nx(sess, prev, cur)) ||
                   (htp_fusion_enabled(HTP_FUSE_MUL_MAT_NX) && htp_fusion_enabled(HTP_FUSE_SWIGLU_MUL_MAT_ID) &&
                    fuse_ffn_swiglu_down(sess, prev, cur)) ||
                   (htp_fusion_enabled(HTP_FUSE_SWIGLU_MUL_MAT_ID) && fuse_swiglu_mul_mat(sess, prev, cur));
        case HTP_OP_MUL_MAT_ID:
            return (htp_fusion_enabled(HTP_FUSE_MUL_MAT_ID_NX) && ggml_hexagon_slab_nx_fuse_enabled() &&
                    fuse_mul_mat_id_nx(sess, prev, cur)) ||
                   (htp_fusion_enabled(HTP_FUSE_SWIGLU_MUL_MAT_ID) && fuse_swiglu_mul_mat_id(sess, prev, cur));
        case HTP_OP_MUL_MAT_ID_CHUNKS:
            return (htp_fusion_enabled(HTP_FUSE_MUL_MAT_ID_NX) && ggml_hexagon_slab_nx_fuse_enabled() &&
                    fuse_mul_mat_id_slab_nx(sess, prev, cur)) ||
                   (htp_fusion_enabled(HTP_FUSE_SWIGLU_MUL_MAT_ID) && fuse_swiglu_mul_mat_id(sess, prev, cur));
        case HTP_OP_MUL_MAT_ID_SLAB:
            return (htp_fusion_enabled(HTP_FUSE_MUL_MAT_ID_NX) && ggml_hexagon_slab_nx_fuse_enabled() &&
                    fuse_mul_mat_id_slab_nx(sess, prev, cur)) ||
                   (htp_fusion_enabled(HTP_FUSE_SWIGLU_MUL_MAT_ID) && fuse_swiglu_mul_mat_id(sess, prev, cur));
        case HTP_OP_MUL_MAT_ID_SLAB_N:
            return (htp_fusion_enabled(HTP_FUSE_MUL_MAT_ID_NX) && ggml_hexagon_slab_nx_fuse_enabled() &&
                    fuse_mul_mat_id_slab_nx(sess, prev, cur)) ||
                   (htp_fusion_enabled(HTP_FUSE_SWIGLU_MUL_MAT_ID) && fuse_swiglu_mul_mat_id(sess, prev, cur));
        case HTP_OP_DSV4_HC_PRE:
            return htp_fusion_enabled(HTP_FUSE_MUL_MAT_HC_PRE) && fuse_mul_mat_dsv4_hc_pre(sess, prev, cur);
        case HTP_OP_DSV4_HC_POST:
            return htp_fusion_enabled(HTP_FUSE_SIGMOID_HC_POST) && fuse_sigmoid_dsv4_hc_post(sess, prev, cur);
        default:
            return false;
    }
}
