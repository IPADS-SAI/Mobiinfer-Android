#ifndef HTP_FUSION_H
#define HTP_FUSION_H

#include "htp-common.h"

enum htp_fusion_flags : uint64_t {
    HTP_FUSE_ALLREDUCE_ADD        = (1ULL << 1),  // 2
    HTP_FUSE_RMS_NORM_MUL         = (1ULL << 2),  // 4
    HTP_FUSE_MUL_MAT_ADD          = (1ULL << 3),  // 8
    HTP_FUSE_MUL_MAT_NX           = (1ULL << 4),  // 16
    HTP_FUSE_MUL_MAT_ID_NX        = (1ULL << 5),  // 32
    HTP_FUSE_GDN_CPY              = (1ULL << 6),  // 64
    HTP_FUSE_REPEAT_GET_ROWS      = (1ULL << 7),  // 128
    HTP_FUSE_UNARY_MUL_GLU        = (1ULL << 8),  // 256
    HTP_FUSE_MUL_MUL_SCALAR       = (1ULL << 9),  // 512
    HTP_FUSE_BINARY_NX            = (1ULL << 10), // 1024
    HTP_FUSE_RMS_NORM_SCALE       = (1ULL << 11), // 2048
    HTP_FUSE_SSM_CONV_SILU        = (1ULL << 12), // 4096
    HTP_FUSE_RMS_NORM_MUL_ADD     = (1ULL << 13), // 8192
    HTP_FUSE_TOP_K_MASK           = (1ULL << 14), // 16384 - QSA/MLA FILL(-inf)+FILL(0)+SET_ROWS+ADD -> TOP_K_MASK (reuses retired SORT_COPY bit)
    HTP_FUSE_CONCAT_COPY          = (1ULL << 15), // 32768
    HTP_FUSE_SUM_CLAMP            = (1ULL << 16), // 65536
    HTP_FUSE_ROWNORM_DIV          = (1ULL << 17), // 131072
    HTP_FUSE_MOE_WEIGHTED_SUM     = (1ULL << 18), // 262144
    HTP_FUSE_CONCAT_SSM_CONV      = (1ULL << 19), // 524288
    HTP_FUSE_DSV4_HC_POST_RMS     = (1ULL << 20), // 1048576
    HTP_FUSE_MUL_MAT_HC_PRE       = (1ULL << 21), // 2097152
    HTP_FUSE_RMS_NORM_MUL_SIGMOID = (1ULL << 22), // 4194304
    HTP_FUSE_MUL_SCALAR_ADD       = (1ULL << 23), // 8388608
    HTP_FUSE_L2_NORM_GDN          = (1ULL << 24), // 16777216
    HTP_FUSE_WSUM_SHEXP           = (1ULL << 25), // 33554432
    HTP_FUSE_SCALE_UNARY          = (1ULL << 26), // 67108864
    HTP_FUSE_SIGMOID_HC_POST      = (1ULL << 27), // 134217728
    HTP_FUSE_GDN_GATE_PREP        = (1ULL << 28), // 268435456
    HTP_FUSE_SWIGLU_MUL_MAT_ID    = (1ULL << 29), // 536870912
    HTP_FUSE_DFLASH2_CONV         = (1ULL << 30), // 1073741824
    HTP_FUSE_QSA_LONGCTX          = (1ULL << 31), // 2147483648 - Qwen4 QSA mean-pool, lightning-indexer, expand+add, top_k+cont
    HTP_FUSE_RESIDUAL_PROJ        = (1ULL << 32), // 4294967296 - fused low-rank residual projection (MUL_MAT+SCALE+MUL_MAT+ADD)
    HTP_FUSE_GET_ROWS_TRANSPOSE   = (1ULL << 33), // 8589934592 - fused GET_ROWS + [RESHAPE] + TRANSPOSE + CONT
    HTP_FUSE_GET_ROWS_HEAD_SPLIT  = (1ULL << 34), // 17179869184 - fused GET_ROWS + RESHAPE + PERMUTE(0,2,1,3) + CPY(F16) [+ CONCAT(dim=1)]
    HTP_FUSE_FA_QSA_STATS         = (1ULL << 35), // 34359738368 - fused Dual-FA + CLSM QSA stats (p_sink, tanh(0.1*lse_kv))
    HTP_FUSE_CLSM_GATE            = (1ULL << 36), // 68719476736 - fused CLSM dynamic gate TANH+SCALE+ADD+MUL+ADD
    HTP_FUSE_TOP_K_VALUES         = (1ULL << 37), // 137438953472 - fused TOP_K + GET_ROWS(logits, topk_idx)
    HTP_FUSE_MUL_MAT_GELU         = (1ULL << 38), // 274877906944 - fused HMX MUL_MAT[+ADD] + GELU epilogue
    HTP_FUSE_ADD_NORM             = (1ULL << 39), // 549755813888 - fused dual-output ADD + NORM[+MUL][+ADD]
    HTP_FUSE_ROPE_PERMUTE_F16     = (1ULL << 40), // 1099511627776 - fused ROPE + PERMUTE(0,2,1,3) + CPY(F16)
    HTP_FUSE_ROPE_HADAMARD        = (1ULL << 41), // 2199023255552 - fused ROPE[+POST_SCALE]+HADAMARD, HADAMARD+CPY(F16), HADAMARD+GLU_SIGMOID
    HTP_FUSE_FA_QSA_GATHER        = (1ULL << 42), // 4398046511104 - fused GET_ROWS_HEAD_SPLIT_{F16,Q8_0,Q4_0,TQ4_0,TQ3_0}[+CONCAT](K,V) + HMX FLASH_ATTN_EXT[+QSA_STATS]
    HTP_FUSE_ADD_ARGMAX           = (1ULL << 43), // ADD + ARGMAX + winning-logit GET_ROWS
};

static inline bool htp_fusion_enabled(uint64_t flag) {
    if (opt_opfusion == 0) return false;
    if (opt_opfusion == 1) return true; // 1 enables all
    return (opt_opfusion & flag) != 0;
}

// Opt-in via env, default ON: MoE top-k weight normalisation fusion (SUM_ROWS+CLAMP+DIV -> one op).
// Set GGML_HEXAGON_FUSE_WNORM=0 to disable (kept for bisection).
extern int opt_fuse_wnorm;

// Opt-in via env, default ON: MoE Router 4->1 fusion (SOFT_MAX+TOP_K+GET_ROWS+ROWNORM[+SCALE] -> 1 op)
// and Lookahead Multi-Source TOP_K+CONCAT[+CONT] -> 1 op. Set GGML_HEXAGON_FUSE_ROUTER=0 to bisect.
extern int opt_fuse_router;

// Opt-in via env, default ON: Full-Attention output gate (CONT+SIGMOID+MUL),
// RMS_NORM_MUL+ROPE, and ROPE+SET_ROWS(K) fusions.
// Set GGML_HEXAGON_FUSE_ATTN_ROPE=0 to disable (kept for bisection).
extern int opt_fuse_attn_rope;

// Default ON: QSA Part C vectorized HVX EXPAND_ADD fusion
// (CONT+GET_ROWS+CONT+[CAST]+ADD -> HTP_GET_ROWS_KERNEL_EXPAND_ADD).
// Set GGML_HEXAGON_FUSE_QSA_EXPAND_ADD=0 to disable (kept for bisection).
extern int opt_fuse_qsa_expand_add;

bool htp_fusion_can_stack(const struct ggml_tensor * a);
bool htp_fusion_can_stack(const struct ggml_tensor * a, const struct ggml_tensor * b);
int  htp_fusion_max(const struct ggml_cgraph * graph, int idx);
void htp_fusion_tag_graph(struct ggml_cgraph * graph);
bool htp_fusion_try_fuse(const struct ggml_hexagon_session * sess, struct htp_opnode & prev, const struct htp_opnode & cur);
bool htp_fusion_try_fuse_weighted_sum(const struct ggml_hexagon_session * sess, struct htp_opnode & mul_op, const struct htp_opnode & add_op);
bool htp_fusion_try_fuse_rms_norm_sigmoid(const struct ggml_hexagon_session * sess, struct htp_opnode & rms_op, const struct htp_opnode & glu_op);
bool htp_fusion_try_fuse_cont_glu_sigmoid(const struct ggml_hexagon_session * sess, struct htp_opnode * ops, unsigned int n_ops, const uint32_t * op_flags, unsigned int & rm_idx);
bool htp_fusion_try_fuse_hadamard_glu_sigmoid(const struct ggml_hexagon_session * sess, struct htp_opnode * ops, unsigned int n_ops, const uint32_t * op_flags, unsigned int & rm_idx);
bool htp_fusion_try_fuse_wsum_shexp(const struct ggml_hexagon_session * sess, struct htp_opnode & wsum_op, const struct htp_opnode & shexp_op);
bool htp_fusion_try_fuse_nx_swiglu(const struct ggml_hexagon_session * sess, struct htp_opnode & nx_op, const struct htp_opnode & swiglu_op);
bool htp_fusion_try_fuse_ffn_sgate(const struct ggml_hexagon_session * sess, struct htp_opnode & ffn_op, const struct htp_opnode & sg_op);
bool htp_fusion_try_fuse_l2_gdn(const struct ggml_hexagon_session * sess, struct htp_opnode * ops, unsigned int n_ops, const uint32_t * op_flags, unsigned int & rm_idx0, unsigned int & rm_idx1);
bool htp_fusion_try_fuse_concat_cpy_ssm_conv(const struct ggml_hexagon_session * sess, struct htp_opnode * ops, unsigned int n_ops, const uint32_t * op_flags, unsigned int & rm_idx0, unsigned int & rm_idx1);
bool htp_fusion_try_fuse_conv_snap(const struct ggml_hexagon_session * sess, struct htp_opnode * ops, unsigned int & n_ops, const uint32_t * op_flags);
bool htp_fusion_try_fuse_dflash2_conv(const struct ggml_hexagon_session * sess, struct htp_opnode * ops, unsigned int & n_ops, const uint32_t * op_flags);
bool htp_fusion_try_fuse_top_k_mask(const struct ggml_hexagon_session * sess, struct htp_opnode * ops, unsigned int & n_ops, const uint32_t * op_flags);
bool htp_fusion_try_fuse_qsa_mean_pool(const struct ggml_hexagon_session * sess, struct htp_opnode * ops, unsigned int & n_ops, const uint32_t * op_flags);
bool htp_fusion_try_fuse_qsa_lightning_indexer(const struct ggml_hexagon_session * sess, struct htp_opnode * ops, unsigned int & n_ops, const uint32_t * op_flags);
bool htp_fusion_try_fuse_qsa_expand_add(const struct ggml_hexagon_session * sess, struct htp_opnode * ops, unsigned int & n_ops, const uint32_t * op_flags);
bool htp_fusion_try_fuse_moe_router(const struct ggml_hexagon_session * sess, struct htp_opnode * ops, unsigned int & n_ops, const uint32_t * op_flags);
bool htp_fusion_try_fuse_topk_concat(const struct ggml_hexagon_session * sess, struct htp_opnode * ops, unsigned int & n_ops, const uint32_t * op_flags);
bool htp_fusion_try_fuse_fa_qsa_stats(const struct ggml_hexagon_session * sess, struct htp_opnode * ops, unsigned int & n_ops, const uint32_t * op_flags);
bool htp_fusion_try_fuse_fa_qsa_gather(const struct ggml_hexagon_session * sess, struct htp_opnode * ops, unsigned int & n_ops, const uint32_t * op_flags, bool after_qsa_stats);
void htp_fusion_collect_fa_qsa_gather_alloc_deps(
        const struct ggml_cgraph * gf,
        void (*add_alloc_dep)(void * user_data, struct ggml_tensor * tensor, struct ggml_tensor * until),
        void * user_data);
bool htp_fusion_try_fuse_clsm_gate(const struct ggml_hexagon_session * sess, struct htp_opnode * ops, unsigned int & n_ops, const uint32_t * op_flags);
bool htp_fusion_try_fuse_residual_proj(const struct ggml_hexagon_session * sess, struct htp_opnode * ops, unsigned int & n_ops, const uint32_t * op_flags);

#endif // HTP_FUSION_H
