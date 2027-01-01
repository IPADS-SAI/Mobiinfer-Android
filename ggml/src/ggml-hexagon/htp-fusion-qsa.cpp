#include "htp-fusion-internal.h"
#include "htp-kparams.h"
#include "htp/argsort-ops.h"
#include "htp/binary-ops.h"
#include "htp/top-k-mask-ops.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

// Fuse GET_ROWS(src0 [D, V], idx [N]) -> [optional RESHAPE([D, N0, B])] -> TRANSPOSE([N0, D, B]) -> CONT([N0, D, B])
// into a single HTP_OP_GET_ROWS (HTP_GET_ROWS_KERNEL_TRANSPOSE), eliminating the intermediate [D, N] F32 DDR round-trip.
bool fuse_get_rows_transpose(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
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
bool fuse_get_rows_head_split_f16(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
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
         (cpy_dst->type == GGML_TYPE_Q8_0  && prev.src0() && prev.src0()->type == GGML_TYPE_Q8_0)  ||
         (cpy_dst->type == GGML_TYPE_Q4_0  && prev.src0() && prev.src0()->type == GGML_TYPE_Q4_0)  ||
         (cpy_dst->type == GGML_TYPE_TQ4_0 && prev.src0() && prev.src0()->type == GGML_TYPE_TQ4_0) ||
         (cpy_dst->type == GGML_TYPE_TQ3_0 && prev.src0() && prev.src0()->type == GGML_TYPE_TQ3_0));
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
bool fuse_get_rows_head_split_concat(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (prev.opcode != HTP_OP_GET_ROWS || prev.params[15] != 0 ||
        prev.inputs.size() != 2 || prev.outputs.size() != 1) {
        return false;
    }
    const auto * prev_kp = prev.kparams<htp_get_rows_kernel_params>();
    if ((prev_kp->kernel_type != HTP_GET_ROWS_KERNEL_HEAD_SPLIT_F16 &&
         prev_kp->kernel_type != HTP_GET_ROWS_KERNEL_HEAD_SPLIT_Q8_0 &&
         prev_kp->kernel_type != HTP_GET_ROWS_KERNEL_HEAD_SPLIT_Q4_0 &&
         prev_kp->kernel_type != HTP_GET_ROWS_KERNEL_HEAD_SPLIT_TQ4_0 &&
         prev_kp->kernel_type != HTP_GET_ROWS_KERNEL_HEAD_SPLIT_TQ3_0) ||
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

// Plain HTP_OP_TOP_K followed by identity CONT/DUP (e.g. Qwen4 QSA ggml_cont(ggml_top_k(...))):
// retarget dst directly when the intermediate TOP_K output is single-use non-output and contiguous.
bool fuse_topk_copy(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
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
bool fuse_lightning_indexer_add(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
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
//   ops[0]: HTP_OP_GET_ROWS (HEAD_SPLIT_{F16,Q8_0,Q4_0,TQ4_0,TQ3_0}[+CONCAT], src0->type == dst->type) -> K_cat
//   ops[1]: HTP_OP_GET_ROWS (HEAD_SPLIT_{F16,Q8_0,Q4_0,TQ4_0,TQ3_0}[+CONCAT], same cells & tail flag) -> V_cat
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
            kp->kernel_type != HTP_GET_ROWS_KERNEL_HEAD_SPLIT_Q4_0 &&
            kp->kernel_type != HTP_GET_ROWS_KERNEL_HEAD_SPLIT_TQ4_0 &&
            kp->kernel_type != HTP_GET_ROWS_KERNEL_HEAD_SPLIT_TQ3_0 &&
            kp->kernel_type != HTP_GET_ROWS_KERNEL_HEAD_SPLIT_F16) {
            return false;
        }
        const bool has_tail = (kp->flags & HTP_GET_ROWS_FLAG_HEAD_SPLIT_CONCAT) != 0u;
        if (op.inputs.size() != (has_tail ? 3u : 2u)) return false;
        const ggml_tensor * s0 = op.inputs[0];
        const ggml_tensor * d0 = op.outputs[0];
        if (!s0 || !d0 || s0->type != d0->type) return false;
        if (s0->type != GGML_TYPE_Q8_0 && s0->type != GGML_TYPE_Q4_0 &&
            s0->type != GGML_TYPE_TQ4_0 && s0->type != GGML_TYPE_TQ3_0 &&
            s0->type != GGML_TYPE_F16) return false;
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
        if (t == GGML_TYPE_F16)   return (size_t) dim * sizeof(uint16_t);
        if (t == GGML_TYPE_Q8_0)  return (dim % 32u == 0u)  ? ((size_t) (dim / 32u)  * 34u) : 0u;
        if (t == GGML_TYPE_Q4_0)  return (dim % 32u == 0u)  ? ((size_t) (dim / 32u)  * 18u) : 0u;
        if (t == GGML_TYPE_TQ4_0) return (dim >= 128u && dim % 128u == 0u) ? ((size_t) (dim / 128u) * 66u) : 0u;
        if (t == GGML_TYPE_TQ3_0) return (dim >= 128u && dim % 128u == 0u) ? ((size_t) (dim / 128u) * 50u) : 0u;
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

// Keep transient inputs of FA_QSA_STATS / FA_QSA_GATHER (notably tail k_blk/v_blk freed after
// CONCAT, cells freed after GET_ROWS, and Dual-FA inputs freed before qsa_stats) alive until the
// fused consumer's final output node so ggml_gallocr does not alias dst0/dst1 over newly wired
// inputs and abort fusion via htp_tensors_overlap().
void htp_fusion_collect_fa_qsa_gather_alloc_deps(
        const struct ggml_cgraph * gf,
        void (*add_alloc_dep)(void * user_data, struct ggml_tensor * tensor, struct ggml_tensor * until),
        void * user_data) {
    if (!gf || !add_alloc_dep || !opt_opfusion) {
        return;
    }
    const bool want_qsa_stats  = htp_fusion_enabled(HTP_FUSE_FA_QSA_STATS);
    const bool want_qsa_gather = htp_fusion_enabled(HTP_FUSE_FA_QSA_GATHER);
    if (!want_qsa_stats && !want_qsa_gather) {
        return;
    }

    auto keep_if_transient = [&](ggml_tensor * t, ggml_tensor * until) {
        if (!t || !until) {
            return;
        }
        const ggml_tensor * base = t->view_src ? t->view_src : t;
        if (base->data != nullptr || base->buffer != nullptr) {
            return;
        }
        if ((base->flags & (GGML_TENSOR_FLAG_OUTPUT | GGML_TENSOR_FLAG_PARAM)) != 0) {
            return;
        }
        add_alloc_dep(user_data, t, until);
    };

    auto is_supported_qsa_kv_type = [](ggml_type t) -> bool {
        return t == GGML_TYPE_F16 || t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q4_0 ||
               t == GGML_TYPE_TQ4_0 || t == GGML_TYPE_TQ3_0;
    };

    auto match_head_split_producer = [&](ggml_tensor * kv_cat,
                                         ggml_tensor *& kv_raw,
                                         ggml_tensor *& cells,
                                         ggml_tensor *& kv_blk) -> bool {
        kv_raw = nullptr;
        cells  = nullptr;
        kv_blk = nullptr;
        if (!kv_cat || kv_cat->view_src != nullptr) {
            return false;
        }
        ggml_tensor * kv_pre = kv_cat;
        if (kv_cat->op == GGML_OP_CONCAT) {
            if (ggml_get_op_params_i32(kv_cat, 0) != 1 || !kv_cat->src[0] || !kv_cat->src[1]) {
                return false;
            }
            kv_pre = kv_cat->src[0];
            kv_blk = kv_cat->src[1];
        }
        if (!kv_pre || kv_pre->op != GGML_OP_CPY || kv_pre->view_src != nullptr || !kv_pre->src[0]) {
            return false;
        }
        ggml_tensor * perm = kv_pre->src[0];
        if (perm->op != GGML_OP_PERMUTE || !perm->src[0]) {
            return false;
        }
        ggml_tensor * resh = perm->src[0];
        if (resh->op != GGML_OP_RESHAPE || !resh->src[0]) {
            return false;
        }
        ggml_tensor * gr = resh->src[0];
        if (gr->op != GGML_OP_GET_ROWS || !gr->src[0] || !gr->src[1]) {
            return false;
        }
        kv_raw = gr->src[0];
        cells  = gr->src[1];
        if (!is_supported_qsa_kv_type(kv_raw->type) || kv_pre->type != kv_raw->type) {
            return false;
        }
        if (kv_blk && (kv_cat->type != kv_raw->type || kv_blk->type != kv_raw->type)) {
            return false;
        }
        return true;
    };

    auto keep_qsa_gather_inputs = [&](ggml_tensor * fa, ggml_tensor * until) {
        if (!fa || fa->op != GGML_OP_FLASH_ATTN_EXT || !fa->src[1] || !fa->src[2]) {
            return;
        }
        ggml_tensor * k_raw = nullptr, * k_cells = nullptr, * k_blk = nullptr;
        ggml_tensor * v_raw = nullptr, * v_cells = nullptr, * v_blk = nullptr;
        if (!match_head_split_producer(fa->src[1], k_raw, k_cells, k_blk) ||
            !match_head_split_producer(fa->src[2], v_raw, v_cells, v_blk)) {
            return;
        }
        if (k_cells != v_cells || (k_blk != nullptr) != (v_blk != nullptr)) {
            return;
        }
        keep_if_transient(k_raw,   until);
        keep_if_transient(v_raw,   until);
        keep_if_transient(k_cells, until);
        keep_if_transient(k_blk,   until);
        keep_if_transient(v_blk,   until);
    };

    std::vector<const ggml_tensor *> dual_fa_nodes;

    // Pass 1: Dual-FA CLSM QSA stats chain -> keep FA_QSA_STATS and FA_QSA_GATHER inputs live
    // through qsa_stats (the final fused output node of the 18->1 + 3->1 chain).
    for (int i = 0; i < gf->n_nodes; ++i) {
        ggml_tensor * qsa_stats = gf->nodes[i];
        if (!qsa_stats || qsa_stats->op != GGML_OP_CONCAT ||
            ggml_get_op_params_i32(qsa_stats, 0) != 0 ||
            qsa_stats->type != GGML_TYPE_F32 ||
            !qsa_stats->src[0] || !qsa_stats->src[1]) {
            continue;
        }
        ggml_tensor * p_sink_t = qsa_stats->src[0];
        ggml_tensor * tanh_t   = qsa_stats->src[1];
        ggml_tensor * sc01_t   = (tanh_t->op == GGML_OP_UNARY && ggml_get_unary_op(tanh_t) == GGML_UNARY_OP_TANH)
                                     ? tanh_t->src[0]
                                     : nullptr;
        ggml_tensor * add_t    = (sc01_t && sc01_t->op == GGML_OP_SCALE) ? sc01_t->src[0] : nullptr;
        ggml_tensor * sub_t    = (add_t && add_t->op == GGML_OP_ADD) ? add_t->src[0] : nullptr;
        ggml_tensor * log_w_t  = (sub_t && sub_t->op == GGML_OP_SUB) ? sub_t->src[0] : nullptr;
        ggml_tensor * log_p_t  = (sub_t && sub_t->op == GGML_OP_SUB) ? sub_t->src[1] : nullptr;
        ggml_tensor * w_kv_t   = (p_sink_t->op == GGML_OP_SCALE) ? p_sink_t->src[0] : nullptr;
        if (!log_w_t || !log_p_t || !w_kv_t ||
            log_w_t->op != GGML_OP_LOG || log_w_t->src[0] != w_kv_t ||
            log_p_t->op != GGML_OP_LOG || log_p_t->src[0] != p_sink_t ||
            w_kv_t->op != GGML_OP_RESHAPE || !w_kv_t->src[0]) {
            continue;
        }
        ggml_tensor * cl_w_t   = w_kv_t->src[0];
        ggml_tensor * sqrt_t   = (cl_w_t->op == GGML_OP_CLAMP) ? cl_w_t->src[0] : nullptr;
        ggml_tensor * div_t    = (sqrt_t && sqrt_t->op == GGML_OP_SQRT) ? sqrt_t->src[0] : nullptr;
        ggml_tensor * sum_sk_t = (div_t && div_t->op == GGML_OP_DIV) ? div_t->src[0] : nullptr;
        ggml_tensor * cl_kv_t  = (div_t && div_t->op == GGML_OP_DIV) ? div_t->src[1] : nullptr;
        ggml_tensor * sqr_sk_t = (sum_sk_t && sum_sk_t->op == GGML_OP_SUM_ROWS) ? sum_sk_t->src[0] : nullptr;
        ggml_tensor * sum_kv_t = (cl_kv_t && cl_kv_t->op == GGML_OP_CLAMP) ? cl_kv_t->src[0] : nullptr;
        ggml_tensor * sqr_kv_t = (sum_kv_t && sum_kv_t->op == GGML_OP_SUM_ROWS) ? sum_kv_t->src[0] : nullptr;
        ggml_tensor * o_kv_fa  = (sqr_kv_t && sqr_kv_t->op == GGML_OP_SQR) ? sqr_kv_t->src[0] : nullptr;
        ggml_tensor * o_sk_fa  = (sqr_sk_t && sqr_sk_t->op == GGML_OP_SQR) ? sqr_sk_t->src[0] : nullptr;
        if (!o_kv_fa || o_kv_fa->op != GGML_OP_FLASH_ATTN_EXT ||
            !o_sk_fa || o_sk_fa->op != GGML_OP_FLASH_ATTN_EXT ||
            o_kv_fa->src[1] != o_sk_fa->src[1] || o_kv_fa->src[2] != o_sk_fa->src[2]) {
            continue;
        }

        dual_fa_nodes.push_back(o_kv_fa);
        dual_fa_nodes.push_back(o_sk_fa);

        if (want_qsa_stats) {
            keep_if_transient(o_sk_fa, qsa_stats);
            for (int s = 0; s < 5; ++s) {
                keep_if_transient(o_sk_fa->src[s], qsa_stats);
            }
        }
        if (want_qsa_gather) {
            keep_qsa_gather_inputs(o_sk_fa, qsa_stats);
        }
    }

    // Pass 2: Single-FA QSA gather -> keep newly wired raw/cell/tail inputs live through FA.
    if (want_qsa_gather) {
        for (int i = 0; i < gf->n_nodes; ++i) {
            ggml_tensor * fa = gf->nodes[i];
            if (!fa || fa->op != GGML_OP_FLASH_ATTN_EXT) {
                continue;
            }
            if (std::find(dual_fa_nodes.begin(), dual_fa_nodes.end(), fa) != dual_fa_nodes.end()) {
                continue;
            }
            keep_qsa_gather_inputs(fa, fa);
        }
    }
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
