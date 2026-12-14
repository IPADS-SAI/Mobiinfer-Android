#ifndef HTP_FUSION_H
#define HTP_FUSION_H

#include "htp-common.h"

enum htp_fusion_flags {
    HTP_FUSE_ALLREDUCE_ADD   = (1 << 1),  // 2
    HTP_FUSE_RMS_NORM_MUL    = (1 << 2),  // 4
    HTP_FUSE_MUL_MAT_ADD     = (1 << 3),  // 8
    HTP_FUSE_MUL_MAT_NX      = (1 << 4),  // 16
    HTP_FUSE_MUL_MAT_ID_NX   = (1 << 5),  // 32
    HTP_FUSE_GDN_CPY         = (1 << 6),  // 64
    HTP_FUSE_REPEAT_GET_ROWS = (1 << 7),  // 128
    HTP_FUSE_UNARY_MUL_GLU   = (1 << 8),  // 256
    HTP_FUSE_MUL_MUL_SCALAR  = (1 << 9),  // 512
    HTP_FUSE_BINARY_NX       = (1 << 10), // 1024
    HTP_FUSE_RMS_NORM_SCALE  = (1 << 11), // 2048
    HTP_FUSE_SSM_CONV_SILU   = (1 << 12), // 4096
    HTP_FUSE_RMS_NORM_MUL_ADD = (1 << 13), // 8192
    HTP_FUSE_TOP_K_MASK      = (1 << 14), // 16384 - QSA/MLA FILL(-inf)+FILL(0)+SET_ROWS+ADD -> TOP_K_MASK (reuses retired SORT_COPY bit)
    HTP_FUSE_CONCAT_COPY     = (1 << 15), // 32768
    HTP_FUSE_SUM_CLAMP       = (1 << 16), // 65536
    HTP_FUSE_ROWNORM_DIV     = (1 << 17), // 131072
    HTP_FUSE_MOE_WEIGHTED_SUM = (1 << 18), // 262144
    HTP_FUSE_CONCAT_SSM_CONV = (1 << 19), // 524288
    HTP_FUSE_DSV4_HC_POST_RMS    = (1 << 20), // 1048576
    HTP_FUSE_MUL_MAT_HC_PRE      = (1 << 21), // 2097152
    HTP_FUSE_RMS_NORM_MUL_SIGMOID = (1 << 22), // 4194304
    HTP_FUSE_MUL_SCALAR_ADD      = (1 << 23), // 8388608
    HTP_FUSE_L2_NORM_GDN         = (1 << 24), // 16777216
    HTP_FUSE_WSUM_SHEXP          = (1 << 25), // 33554432
    HTP_FUSE_SCALE_UNARY         = (1 << 26), // 67108864
    HTP_FUSE_SIGMOID_HC_POST     = (1 << 27), // 134217728
    HTP_FUSE_GDN_GATE_PREP       = (1 << 28), // 268435456
    HTP_FUSE_SWIGLU_MUL_MAT_ID   = (1 << 29), // 536870912
    HTP_FUSE_DFLASH2_CONV        = (1 << 30), // 1073741824
};

static inline bool htp_fusion_enabled(int flag) {
    if (opt_opfusion <= 0) return false;
    if (opt_opfusion == 1) return true; // 1 enables all
    return (opt_opfusion & flag) != 0;
}

// Opt-in via env, default ON: MoE top-k weight normalisation fusion (SUM_ROWS+CLAMP+DIV -> one op).
// Set GGML_HEXAGON_FUSE_WNORM=0 to disable (kept for bisection).
extern int opt_fuse_wnorm;

// Opt-in via env, default ON: MoE Router 4->1 fusion (SOFT_MAX+TOP_K+GET_ROWS+ROWNORM[+SCALE] -> 1 op)
// and Lookahead Multi-Source TOP_K+CONCAT[+CONT] -> 1 op. Set GGML_HEXAGON_FUSE_ROUTER=0 to bisect.
extern int opt_fuse_router;

bool htp_fusion_can_stack(const struct ggml_tensor * a);
bool htp_fusion_can_stack(const struct ggml_tensor * a, const struct ggml_tensor * b);
int  htp_fusion_max(const struct ggml_cgraph * graph, int idx);
void htp_fusion_tag_graph(struct ggml_cgraph * graph);
bool htp_fusion_try_fuse(const struct ggml_hexagon_session * sess, struct htp_opnode & prev, const struct htp_opnode & cur);
bool htp_fusion_try_fuse_weighted_sum(const struct ggml_hexagon_session * sess, struct htp_opnode & mul_op, const struct htp_opnode & add_op);
bool htp_fusion_try_fuse_rms_norm_sigmoid(const struct ggml_hexagon_session * sess, struct htp_opnode & rms_op, const struct htp_opnode & glu_op);
bool htp_fusion_try_fuse_wsum_shexp(const struct ggml_hexagon_session * sess, struct htp_opnode & wsum_op, const struct htp_opnode & shexp_op);
bool htp_fusion_try_fuse_nx_swiglu(const struct ggml_hexagon_session * sess, struct htp_opnode & nx_op, const struct htp_opnode & swiglu_op);
bool htp_fusion_try_fuse_ffn_sgate(const struct ggml_hexagon_session * sess, struct htp_opnode & ffn_op, const struct htp_opnode & sg_op);
bool htp_fusion_try_fuse_l2_gdn(const struct ggml_hexagon_session * sess, struct htp_opnode * ops, unsigned int n_ops, const uint32_t * op_flags, unsigned int & rm_idx0, unsigned int & rm_idx1);
bool htp_fusion_try_fuse_concat_cpy_ssm_conv(const struct ggml_hexagon_session * sess, struct htp_opnode * ops, unsigned int n_ops, const uint32_t * op_flags, unsigned int & rm_idx0, unsigned int & rm_idx1);
bool htp_fusion_try_fuse_conv_snap(const struct ggml_hexagon_session * sess, struct htp_opnode * ops, unsigned int & n_ops, const uint32_t * op_flags);
bool htp_fusion_try_fuse_dflash2_conv(const struct ggml_hexagon_session * sess, struct htp_opnode * ops, unsigned int & n_ops, const uint32_t * op_flags);
bool htp_fusion_try_fuse_top_k_mask(const struct ggml_hexagon_session * sess, struct htp_opnode * ops, unsigned int & n_ops, const uint32_t * op_flags);
bool htp_fusion_try_fuse_moe_router(const struct ggml_hexagon_session * sess, struct htp_opnode * ops, unsigned int & n_ops, const uint32_t * op_flags);
bool htp_fusion_try_fuse_topk_concat(const struct ggml_hexagon_session * sess, struct htp_opnode * ops, unsigned int & n_ops, const uint32_t * op_flags);

#endif // HTP_FUSION_H
