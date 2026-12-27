#ifndef HTP_KPARAMS_H
#define HTP_KPARAMS_H

#include "htp-common.h"

#include "htp/allreduce-ops.h"
#include "htp/argsort-ops.h"
#include "htp/binary-ops.h"
#include "htp/concat-ops.h"
#include "htp/conv2d-ops.h"
#include "htp/cpy-ops.h"
#include "htp/cumsum-ops.h"
#include "htp/diag-ops.h"
#include "htp/dsv4-hc-ops.h"
#include "htp/fill-ops.h"
#include "htp/flash-attn-ops.h"
#include "htp/gated-delta-net-ops.h"
#include "htp/get-rows-ops.h"
#include "htp/glu-ops.h"
#include "htp/im2col-ops.h"
#include "htp/lightning-indexer-ops.h"
#include "htp/matmul-ops.h"
#include "htp/pad-ops.h"
#include "htp/pool-ops.h"
#include "htp/repeat-ops.h"
#include "htp/roll-ops.h"
#include "htp/rope-ops.h"
#include "htp/set-rows-ops.h"
#include "htp/softmax-ops.h"
#include "htp/solve-tri-ops.h"
#include "htp/ssm-conv.h"
#include "htp/sum-rows-ops.h"
#include "htp/top-k-mask-ops.h"
#include "htp/unary-ops.h"
#include "htp/upscale-ops.h"

#include <type_traits>
#include <utility>

// Init-time kernel solver options populated from ggml_hexagon_config at backend init.
extern uint8_t opt_w8a8_group_tiles;
extern bool opt_w8a8_fwht;
extern bool opt_w8a8_moe;
extern bool opt_hmx_smallm_pipeline;
extern bool opt_disable_vec_dot_32x4;
extern int  opt_q4_fa_numerics;
extern int  opt_q4_fa_fixed_bc;
extern int  opt_q4_indexer_numerics;

bool        htp_rows_stride(const int64_t * ne, const size_t * nb, size_t * stride);
bool        htp_matmul_can_collapse(const struct ggml_tensor * src0, const struct ggml_tensor * src1, const struct ggml_tensor * dst);
bool        htp_matmul_add_can_collapse(const struct ggml_tensor * src0, const struct ggml_tensor * src1, const struct ggml_tensor * src2, const struct ggml_tensor * dst);
ggml_tensor htp_tensor_collapse_rows(const struct ggml_tensor * t);

template <typename... Args>
auto htp_kparams_type(bool (*)(Args...)) -> std::remove_pointer_t<std::remove_reference_t<decltype((std::declval<Args>(), ...))>>;

template <auto SolveFn, typename... Args>
static inline bool htp_kparams_check(Args &&... args) {
    decltype(htp_kparams_type(SolveFn)) kparams;
    return SolveFn(std::forward<Args>(args)..., &kparams);
}

struct htp_opnode;

bool htp_kparams_solve(
    const struct ggml_hexagon_session * sess,
    struct htp_opnode & node
);

void htp_opnode_collapse(
    const struct ggml_hexagon_session * sess,
    struct htp_opnode & node
);

bool htp_kparams_solve(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    void * kparams = nullptr
);

static inline bool htp_kparams_check(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op
) {
    return htp_kparams_solve(sess, op, nullptr);
}

bool htp_kparams_solve_allreduce(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * dst,
    uint32_t rank,
    uint32_t n_ranks,
    bool has_add,
    bool is_row_bcast,
    bool is_shard_ok,
    struct htp_allreduce_kernel_params * kparams
);

bool htp_kparams_solve_rms_norm_mul(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst,
    struct htp_unary_kernel_params * kparams
);

bool htp_kparams_solve_rms_norm_mul_add(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst,
    struct htp_unary_kernel_params * kparams
);

bool htp_kparams_solve_matmul_add(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * src2,
    const struct ggml_tensor * dst,
    struct htp_mm_kernel_params * kparams
);

bool htp_kparams_solve_mmnx(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * act,
    int32_t n_weights,
    struct htp_mm_kernel_params * kparams
);

bool htp_kparams_solve_mmidnx(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * act,
    const struct ggml_tensor * dst,
    int32_t n_weights,
    struct htp_mm_kernel_params * kparams
);

bool htp_kparams_solve_repeat_get_rows(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst,
    struct htp_get_rows_kernel_params * kparams
);

bool htp_kparams_solve_unary_mul_glu(
    const struct ggml_hexagon_session * sess,
    uint32_t op,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst,
    struct htp_glu_kernel_params * kparams
);

bool htp_kparams_solve_upscale(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * dst,
    struct htp_upscale_kernel_params * kparams
);

static inline bool htp_kparams_solve_upscale(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_upscale_kernel_params * kparams
) {
    return htp_kparams_solve_upscale(sess, op->src[0], op, kparams);
}

bool htp_kparams_solve_top_k_mask(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * mask,
    const struct ggml_tensor * top_k,
    const struct ggml_tensor * score,
    const struct ggml_tensor * blocks,
    const struct ggml_tensor * extra,
    const struct ggml_tensor * dst,
    struct htp_top_k_mask_kernel_params * kparams,
    bool block_pick = false
);

bool htp_kparams_solve_lightning_indexer_ex(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * q,
    const struct ggml_tensor * k,
    const struct ggml_tensor * w,
    const struct ggml_tensor * m,
    const struct ggml_tensor * dst,
    uint8_t flags,
    struct htp_lid_kernel_params * kparams
);

bool htp_kparams_solve_get_rows_mean_pool(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst,
    uint32_t pool_ratio,
    float pool_scale,
    struct htp_get_rows_kernel_params * kparams
);

bool htp_kparams_solve_get_rows_expand_add(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * score,
    const struct ggml_tensor * cell_blk,
    const struct ggml_tensor * mask,
    const struct ggml_tensor * dst,
    struct htp_get_rows_kernel_params * kparams
);

bool htp_kparams_solve_get_rows_transpose(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst,
    struct htp_get_rows_kernel_params * kparams
);

bool htp_kparams_solve_get_rows_head_split_f16(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * src_tail,
    const struct ggml_tensor * dst,
    struct htp_get_rows_kernel_params * kparams
);

// Refresh dynamic DDTree tree_parent[] fields inside cached HTP opnodes
// (HTP_OP_GATED_DELTA_NET / HTP_OP_SSM_CONV) from their live ggml_tensor op_params
// on a split graph_cache hit. Returns false if any tree_parent metadata is malformed.
bool htp_kparams_refresh_dynamic_tree(
    struct htp_opnode * nodes,
    size_t n_nodes
);

// Build and solve an HTP_OP_CPY / HTP_OP_CPY_FENCE opnode for async tensor copy.
// Returns false without mutating DSP state when src/dst are tiled or unsupported
// by htp_kparams_solve_cpy so callers can cleanly fall back to host copy.
// When returning true and !sync_tensor && total_elems == 0, sets *out_skip_empty = true.
bool htp_prepare_cpy_opnode(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src,
    struct ggml_tensor * dst,
    const struct ggml_tensor * sync_tensor,
    uint32_t fence_seq,
    struct htp_opnode & out_node,
    bool * out_skip_empty
);

#endif // HTP_KPARAMS_H
