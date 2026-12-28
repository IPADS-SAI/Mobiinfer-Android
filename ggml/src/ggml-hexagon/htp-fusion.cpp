#include "htp-fusion-internal.h"
#include "ggml-hexagon-config.h"
#include "ggml-hexagon-elastic.h"
#include "htp-caps.h"
#include "htp-kparams.h"
#include "htp/binary-ops.h"
#include "htp/unary-ops.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_set>

int opt_fuse_router = 1;
int opt_fuse_attn_rope = 1;
int opt_fuse_qsa_expand_add = 1;

static bool is_supported_mul_mat_nx_kernel(const ggml_tensor * src0, const struct htp_mm_kernel_params * kparams) {
    if (kparams->n_hmx) {
        return kparams->kernel_type == HTP_MM_KERNEL_HMX_2D;
    }
    return ggml_hexagon_tensor_is_tiled(src0) && (kparams->kernel_type == HTP_MM_KERNEL_HVX_QUANT_ROW);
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

        // The NX solver sees no destination, so retain INT eligibility only
        // when every contributing projection allows reduced precision.
        if (orig_kparams->w8a8_group_tiles && cur_kparams->w8a8_group_tiles) {
            kparams.w8a8_group_tiles = orig_kparams->w8a8_group_tiles;
            kparams.w8a8_fwht = orig_kparams->w8a8_fwht;
        }
        prev.set_kparams(kparams);
        prev.opcode = HTP_OP_MUL_MAT_NX;
    } else {
        orig_kparams->n_weights = curr_n + 1;
        if (!cur_kparams->w8a8_group_tiles) orig_kparams->w8a8_group_tiles = 0;
    }

    prev.inputs.insert(prev.inputs.begin() + curr_n, w_in);
    prev.outputs.push_back(collapse ? prev.add_dummy(htp_tensor_collapse_rows(d_in)) : d_in);
    prev.fused.push_back(cur.node);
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
                                    (c->type == GGML_TYPE_Q8_0  && node->src[0] && node->src[0]->type == GGML_TYPE_Q8_0)  ||
                                    (c->type == GGML_TYPE_Q4_0  && node->src[0] && node->src[0]->type == GGML_TYPE_Q4_0)  ||
                                    (c->type == GGML_TYPE_TQ4_0 && node->src[0] && node->src[0]->type == GGML_TYPE_TQ4_0) ||
                                    (c->type == GGML_TYPE_TQ3_0 && node->src[0] && node->src[0]->type == GGML_TYPE_TQ3_0);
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
                     (next_t->type == GGML_TYPE_F16 ||
                      ((next_t->type == GGML_TYPE_Q8_0 || next_t->type == GGML_TYPE_Q4_0) && (next_t->ne[0] & 31) == 0) ||
                      ((next_t->type == GGML_TYPE_TQ4_0 || next_t->type == GGML_TYPE_TQ3_0) && next_t->ne[0] >= 128 && (next_t->ne[0] & 127) == 0))) ||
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
