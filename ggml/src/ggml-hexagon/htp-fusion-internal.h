#ifndef HTP_FUSION_INTERNAL_H
#define HTP_FUSION_INTERNAL_H

#include "htp-fusion.h"

// Shared private matcher/overlap helpers used across htp-fusion*.cpp.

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

static inline bool htp_is_1d_f32_row_bcast(const ggml_tensor * t, int64_t H) {
    return t && t->type == GGML_TYPE_F32 &&
           t->ne[0] == H && t->ne[1] == 1 && t->ne[2] == 1 && t->ne[3] == 1 &&
           ggml_is_contiguous(t);
}

// Internal cross-TU fusion rules invoked by htp_fusion_try_fuse / htp_fusion_tag_graph.

// MoE / FFN / Router (htp-fusion-moe.cpp)
bool fuse_mul_mat_id_nx(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur);
bool fuse_mul_mat_id_slab_nx(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur);
bool fuse_topk_multi_copy(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur);
bool fuse_moe_router_scale(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur);
bool fuse_sum_rows_clamp(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur);
bool fuse_rows_norm_div(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur);
bool fuse_wsum_shexp_add(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur);
bool fuse_swiglu_mul_mat_id(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur);
bool fuse_ffn_swiglu_down(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur);
bool fuse_swiglu_mul_mat(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur);
bool fuse_mul_mat_sigmoid(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur);
bool fuse_top_k_get_rows(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur);

// Norm / Attention Gate / RoPE / Hadamard / DSV4 HC (htp-fusion-attn.cpp)
bool fuse_rms_norm_mul(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur);
bool fuse_rms_norm_mul_add(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur);
bool fuse_rms_norm_scale(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur);
bool fuse_add_norm(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur);
bool fuse_norm_mul(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur);
bool fuse_norm_mul_add(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur);
bool fuse_rms_norm_mul_rope(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur);
bool fuse_rope_set_rows(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur);
bool fuse_rope_permute_f16(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur);
bool fuse_rope_post_scale(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur);
bool fuse_rope_hadamard(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur);
bool fuse_hadamard_cpy_f16(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur);
bool fuse_dsv4_hc_post_rms_norm(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur);
bool fuse_dsv4_hc_post_rms_norm_mul(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur);
bool fuse_mul_mat_dsv4_hc_pre(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur);
bool fuse_sigmoid_dsv4_hc_post(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur);

// QSA / FlashAttention / GET_ROWS Head-Split (htp-fusion-qsa.cpp)
bool fuse_get_rows_transpose(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur);
bool fuse_get_rows_head_split_f16(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur);
bool fuse_get_rows_head_split_concat(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur);
bool fuse_topk_copy(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur);
bool fuse_lightning_indexer_add(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur);

// GDN / SSM Conv / DDTree / DFlash2 (htp-fusion-gdn.cpp)
void htp_fusion_elide_gdn_get_rows(struct ggml_cgraph * graph);
bool fuse_gdn_cpy(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur);
bool fuse_ssm_conv_silu(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur);
bool fuse_cont_transpose_ssm_conv(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur);
bool fuse_concat_ssm_conv(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur);
bool fuse_dflash2_conv_add(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur);
bool fuse_add_softplus(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur);
bool fuse_gdn_gate_prep(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur);
bool fuse_gdn_gate_beta_prep(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur);

#endif // HTP_FUSION_INTERNAL_H
