#include "htp-fusion-internal.h"
#include "htp-kparams.h"
#include "htp/binary-ops.h"
#include "htp/dsv4-hc-ops.h"
#include "htp/unary-ops.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cmath>
#include <cstring>

bool fuse_rms_norm_mul(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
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
bool fuse_rms_norm_mul_add(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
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

bool fuse_rms_norm_scale(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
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
bool fuse_rms_norm_mul_rope(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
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
bool fuse_rope_set_rows(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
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

    if (sr_dst->type != GGML_TYPE_F32 && sr_dst->type != GGML_TYPE_F16 &&
        sr_dst->type != GGML_TYPE_Q8_0 && sr_dst->type != GGML_TYPE_Q4_0 &&
        sr_dst->type != GGML_TYPE_TQ4_0 && sr_dst->type != GGML_TYPE_TQ3_0) {
        return false;
    }
    if (sr_dst->ne[0] != sr_src0->ne[0] || sr_dst->ne[1] <= 0 || sr_dst->ne[2] != 1 || sr_dst->ne[3] != 1) {
        return false;
    }
    if ((sr_dst->type == GGML_TYPE_Q8_0 || sr_dst->type == GGML_TYPE_Q4_0) &&
        (rope_out->ne[0] < 32 || (rope_out->ne[0] % 32) != 0)) {
        return false;
    }
    if ((sr_dst->type == GGML_TYPE_TQ4_0 || sr_dst->type == GGML_TYPE_TQ3_0) &&
        (rope_out->ne[0] < 128 || (rope_out->ne[0] % 128) != 0)) {
        return false;
    }
    const size_t dst_row_bytes = htp_tensor_get_row_size((int) sr_dst->type, (uint32_t) sr_dst->ne[0]);
    if (dst_row_bytes == 0u || sr_dst->nb[1] < dst_row_bytes) return false;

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
    if (sr_layout.total_bytes == 0u || sr_layout.total_bytes > htp_session_vtcm_size(sess)) {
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
bool fuse_rope_permute_f16(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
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
bool fuse_rope_post_scale(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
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
bool fuse_rope_hadamard(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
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

// Fuse HADAMARD + [RESHAPE/PERMUTE] + CPY(F32->F16|Q8_0|Q4_0|TQ4_0|TQ3_0) into a single HTP_OP_CPY with in-VTCM block FWHT.
bool fuse_hadamard_cpy_f16(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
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
        (cpy_dst->type != GGML_TYPE_F16 && cpy_dst->type != GGML_TYPE_Q8_0 && cpy_dst->type != GGML_TYPE_Q4_0 &&
         cpy_dst->type != GGML_TYPE_TQ4_0 && cpy_dst->type != GGML_TYPE_TQ3_0)) {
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

bool fuse_dsv4_hc_post_rms_norm(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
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

bool fuse_dsv4_hc_post_rms_norm_mul(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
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

bool fuse_mul_mat_dsv4_hc_pre(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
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

bool fuse_sigmoid_dsv4_hc_post(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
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

// Fused dual-output residual ADD + LayerNorm:
//   dst0 = a + b (preserved for residual skip), dst1 = norm(a + b) -> HTP_OP_NORM (HTP_NORM_VARIANT_ADD_NORM)
bool fuse_add_norm(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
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
bool fuse_norm_mul(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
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
bool fuse_norm_mul_add(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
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
