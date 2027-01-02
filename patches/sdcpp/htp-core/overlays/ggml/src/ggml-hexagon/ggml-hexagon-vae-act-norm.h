// Structural matcher for the MiniMax-H3 Video VAE decoder-block RMS_NORM+MUL
// activation prologue fold (norm1 before to_qkv, norm2 before FFN w1).
//
// The decoder block computes norm = RMSNorm(x) followed by an in-place
// broadcast-scale MUL, consumed by one of the fused VAE matmuls. The matcher
// recognizes the exact single-consumer chain
//   x -> RMS_NORM(eps) -> MUL(in-place view, scale) -> MUL_MAT(weight, view)
// and provides the raw x / scale / epsilon to the consuming fusion. It only
// uses ggml tensor metadata and never mutates the graph; any mismatch fails
// closed.

#ifndef GGML_HEXAGON_VAE_ACT_NORM_H
#define GGML_HEXAGON_VAE_ACT_NORM_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "ggml.h"
#include "ggml-impl.h"

struct htp_vae_act_norm_plan {
    bool          present = false;
    ggml_tensor * x       = nullptr;  // raw RMS_NORM input [k, m, 1, 1] F32
    ggml_tensor * scale   = nullptr;  // broadcast RMSNorm weight [k] F32
    ggml_tensor * rms     = nullptr;  // RMS_NORM node
    ggml_tensor * mul     = nullptr;  // in-place MUL view (matmul act operand)
    uint32_t      eps_bits = 0;
    int           i_rms   = -1;
    int           i_mul   = -1;
};

// Default-on; SD_VAE_ACT_NORM_FOLD=0 restores the unfused norm chain.
// Activation-norm fold toggle is resolved once at backend init via
// ggml-hexagon-sd-config.h (SD_HEXAGON_VAE_ACT_NORM_FOLD / SD_VAE_ACT_NORM_FOLD).

static inline int ggml_vae_act_norm_find_producer(const ggml_cgraph * graph, const ggml_tensor * t) {
    if (!graph || !t) return -2;
    int found = -1;
    for (int k = 0; k < graph->n_nodes; ++k) {
        if (graph->nodes[k] == t) {
            if (found >= 0) return -2;
            found = k;
        }
    }
    return found;
}

static inline int ggml_vae_act_norm_next_compute_node(const ggml_cgraph * graph, int idx) {
    for (int j = idx + 1; j < graph->n_nodes; j++) {
        if (!ggml_op_is_empty(graph->nodes[j]->op)) {
            return j;
        }
    }
    return -1;
}

static bool ggml_hexagon_match_vae_act_norm_prologue(const ggml_cgraph * graph, int i_mm,
                                                     const ggml_tensor * act, int k, int m,
                                                     htp_vae_act_norm_plan & out) {
    out = {};
    if (!graph || i_mm < 0 || i_mm >= graph->n_nodes || !act || k <= 0 || m <= 0) return false;
    if (k % 32 != 0) return false;
    if (act->op != GGML_OP_MUL || !act->view_src) return false;
    if ((act->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || (act->flags & GGML_TENSOR_FLAG_OUTPUT)) return false;
    if (act->type != GGML_TYPE_F32 || act->ne[0] != (int64_t) k || act->ne[1] != (int64_t) m ||
        act->ne[2] != 1 || act->ne[3] != 1) {
        return false;
    }
    if (act->nb[0] != sizeof(float) || act->nb[1] != (size_t) k * sizeof(float)) return false;
    if (act->src[2] || act->src[3]) return false;

    const ggml_tensor * rms = act->view_src;
    if (!rms || rms->op != GGML_OP_RMS_NORM || rms->view_src != nullptr) return false;
    if ((rms->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || (rms->flags & GGML_TENSOR_FLAG_OUTPUT)) return false;
    if (rms->type != GGML_TYPE_F32 || rms->ne[0] != (int64_t) k || rms->ne[1] != (int64_t) m ||
        rms->ne[2] != 1 || rms->ne[3] != 1) {
        return false;
    }
    if (rms->nb[0] != sizeof(float) || rms->nb[1] != (size_t) k * sizeof(float) ||
        !ggml_is_contiguous(rms)) {
        return false;
    }
    if (rms->src[1] || rms->src[2] || rms->src[3]) return false;

    const ggml_tensor * x = rms->src[0];
    if (!x || x->type != GGML_TYPE_F32 || x->view_src != nullptr ||
        x->ne[0] != (int64_t) k || x->ne[1] != (int64_t) m || x->ne[2] != 1 || x->ne[3] != 1 ||
        x->nb[0] != sizeof(float) || x->nb[1] != (size_t) k * sizeof(float)) {
        return false;
    }
    if (x->flags & GGML_TENSOR_FLAG_OUTPUT) {
        // A graph-cut input tensor can be flagged output; unlike an interior
        // op output it is read-only for the fused op, so allow it only if it
        // is not also produced later in this graph.
        if (ggml_vae_act_norm_find_producer(graph, x) >= 0) return false;
    }

    const ggml_tensor * scale = nullptr;
    if (act->src[0] == rms && act->src[1] != rms) scale = act->src[1];
    else if (act->src[1] == rms && act->src[0] != rms) scale = act->src[0];
    if (!scale) return false;
    if (scale->type != GGML_TYPE_F32 || scale->view_src != nullptr || scale->op != GGML_OP_NONE) return false;
    if (scale->ne[0] != (int64_t) k || scale->ne[1] != 1 || scale->ne[2] != 1 || scale->ne[3] != 1) return false;
    if (scale->nb[0] != sizeof(float) || !ggml_is_contiguous(scale)) return false;
    if (scale->flags & GGML_TENSOR_FLAG_OUTPUT) return false;
    if (act->view_offs != 0) return false;

    float eps = 0.0f;
    memcpy(&eps, rms->op_params, sizeof(eps));
    if (!(eps > 0.0f) || !(eps < 1.0f)) return false;
    uint32_t eps_bits = 0;
    memcpy(&eps_bits, &eps, sizeof(eps_bits));

    const int i_rms = ggml_vae_act_norm_find_producer(graph, rms);
    const int i_mul = ggml_vae_act_norm_find_producer(graph, act);
    if (i_rms < 0 || i_mul < 0 || i_rms >= i_mul || i_mul >= i_mm) return false;
    if (ggml_vae_act_norm_next_compute_node(graph, i_rms) != i_mul) return false;
    if (ggml_vae_act_norm_next_compute_node(graph, i_mul) != i_mm) return false;
    if (ggml_node_get_use_count(graph, i_rms) != 1) return false;
    if (ggml_node_get_use_count(graph, i_mul) != 1) return false;

    // No other node may reference rms or act (as src or view_src), and the
    // matmul must be the sole consumer of the in-place MUL view.
    for (int j = 0; j < graph->n_nodes; ++j) {
        const ggml_tensor * t = graph->nodes[j];
        if (!t) continue;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (t->src[s] == rms && t != act) return false;
            if (t->src[s] == act && j != i_mm) return false;
        }
        if (t != act && t->view_src == rms) return false;
        if (t != act && t->view_src == act) return false;
    }
    for (int l = 0; l < graph->n_leafs; ++l) {
        const ggml_tensor * lf = graph->leafs[l];
        if (!lf) continue;
        if (lf == rms || lf == act) return false;
        if (lf->view_src == rms || lf->view_src == act) return false;
    }
    // x may be read by other ops (e.g. the block residual); it is only read
    // here. scale is a read-only broadcast parameter row.

    out.present  = true;
    out.x        = const_cast<ggml_tensor *>(x);
    out.scale    = const_cast<ggml_tensor *>(scale);
    out.rms      = const_cast<ggml_tensor *>(rms);
    out.mul      = const_cast<ggml_tensor *>(act);
    out.eps_bits = eps_bits;
    out.i_rms    = i_rms;
    out.i_mul    = i_mul;
    return true;
}

#endif  // GGML_HEXAGON_VAE_ACT_NORM_H
