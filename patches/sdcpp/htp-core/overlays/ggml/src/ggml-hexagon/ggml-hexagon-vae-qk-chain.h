// Structural matcher for the MiniMax-H3 Video VAE decoder attention
// projection fusion (interleaved-QKV epilogue, V2b + direct kv_f16 mode).
// The matcher verifies every tensor shape/stride/use and records the compute
// nodes that a single fused HMX epilogue replaces. It only uses ggml tensor
// metadata and never mutates the graph; any mismatch fails closed.

#ifndef GGML_HEXAGON_VAE_QK_CHAIN_H
#define GGML_HEXAGON_VAE_QK_CHAIN_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <vector>

#include "ggml.h"
#include "ggml-impl.h"

static inline int ggml_vae_qk_find_producer(const ggml_cgraph * graph, const ggml_tensor * t) {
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

static inline int ggml_vae_qk_next_compute_node(const ggml_cgraph * graph, int idx) {
    for (int j = idx + 1; j < graph->n_nodes; j++) {
        if (!ggml_op_is_empty(graph->nodes[j]->op)) {
            return j;
        }
    }
    return -1;
}

// ---------------------------------------------------------------------------
// MiniMax-H3 Video VAE decoder attention projection fusion.
//
// The decoder's fused to_qkv linear stores its weights per head as q|k|v blocks
// of head_dim rows. The graph it builds per block is
//   ADD(MUL_MAT(weight, act) [in-place view], bias)
//   -> reshape [3*hd, n_heads, m] -> per-head q|k|v chunk views (HTP may also
//      have a CONT copy of a chunk view)
//   -> weightless RMS_NORM on q and k
//   -> slice(q/k, 0, 2*half_dim) -> ROPE_APPLY(pe)
//   -> slice(q/k, 2*half_dim, hd) -> permute -> CONT -> reshape
//   -> CONCAT(rotated, tail, dim 0)                  (q output)
//   -> CAST(k concat -> F16)                         (standalone, kept)
//   -> v chunk view (optional CONT/reshape) -> permute -> CAST(F16) (kept)
// The MUL_MAT..CONCAT(k) range is replaced by one HMX matmul whose epilogue
// folds the bias, weightless per-head RMS norm and partial RoPE into dense
// head-major F32 q/k concat outputs. The v section (raw matmul + bias) is
// written back into the interleaved matmul dst buffer, so the standalone
// k F16 cast and the whole v chunk-view/CONT/permute/F16-cast chain keep
// running their original compiled kernels bit-for-bit on every arch.
//
// Direct kv_f16 extension (default on, SD_VAE_QKV_KV_F16=0 disables): when
// the k cast and the complete v chain are the only consumers and occupy the
// contiguous node span after the q/k chain, the epilogue also converts the
// same F32 k/v values to dense head-major F16 outputs with the production
// cast helper and the k cast + v CONT/permute/cast nodes are skipped. Any
// layout/use/contiguity mismatch falls back to the F32 q/k mode above.
// ---------------------------------------------------------------------------
struct htp_vae_qk_chain {
    ggml_tensor * qkv     = nullptr;  // MUL_MAT output (dst scratch + views root)
    ggml_tensor * add_out = nullptr;
    ggml_tensor * weight  = nullptr;
    ggml_tensor * act     = nullptr;
    ggml_tensor * bias    = nullptr;
    ggml_tensor * pe      = nullptr;
    ggml_tensor * q_rms   = nullptr;
    ggml_tensor * k_rms   = nullptr;
    ggml_tensor * q_rope  = nullptr;
    ggml_tensor * k_rope  = nullptr;
    ggml_tensor * q_out   = nullptr;  // fused F32 concat q
    ggml_tensor * k_out   = nullptr;  // fused F32 concat k
    ggml_tensor * k_cast  = nullptr;  // standalone F16 cast (outside range)
    ggml_tensor * v_cast  = nullptr;  // standalone F16 cast (outside range)
    ggml_tensor * k_f16   = nullptr;  // direct kv_f16 mode: fused F16 k output
    ggml_tensor * v_f16   = nullptr;  // direct kv_f16 mode: fused F16 v output
    bool kv_f16 = false;              // direct k/v F16 outputs (k cast + v chain fused)
    int i_qkv   = -1;
    int j_add   = -1;
    int j_q_rope = -1;
    int j_k_rope = -1;
    int j_q_out = -1;
    int j_k_out = -1;
    int j_k_cast = -1;
    int j_v_cast = -1;
    int j_qk_last = -1;               // end of q/k F32 chain range (k concat)
    int j_last  = -1;                 // end of skipped node span (>= j_qk_last)
    int dim     = 0;
    int head_dim = 0;
    int half_dim = 0;
    int m       = 0;
    uint32_t eps_bits = 0;
    bool act_norm_fold = false;
    ggml_tensor * norm_x     = nullptr;
    ggml_tensor * norm_scale = nullptr;
    uint32_t      norm_eps_bits = 0;
    int i_norm_rms = -1;
    int i_norm_mul = -1;
    std::vector<int> nodes;
};


static bool ggml_hexagon_vae_chunk_view_ok(const ggml_tensor * v, const ggml_tensor * qkv,
                                           int dim, int m, int & section, int & head_dim, int & n_heads) {
    if (!v || v->op != GGML_OP_VIEW || v->view_src != qkv || v->type != GGML_TYPE_F32) return false;
    if ((v->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) return false;
    if (v->ne[0] <= 0 || v->ne[0] % 32 != 0 || v->ne[0] > 128) return false;
    if (v->ne[1] <= 0 || v->ne[2] != m || v->ne[3] != 1) return false;
    const int64_t hd = v->ne[0];
    const int64_t nh = v->ne[1];
    if (hd * nh != dim) return false;
    if (v->nb[0] != sizeof(float)) return false;
    if (v->nb[1] != (size_t) (3 * hd) * sizeof(float)) return false;
    if (v->nb[2] != qkv->nb[1]) return false;
    if ((v->view_offs % ((size_t) hd * sizeof(float))) != 0) return false;
    const size_t sec = v->view_offs / ((size_t) hd * sizeof(float));
    if (sec > 2) return false;
    if (v->view_offs != sec * (size_t) hd * sizeof(float)) return false;
    section  = (int) sec;
    head_dim = (int) hd;
    n_heads  = (int) nh;
    return true;
}

static bool ggml_hexagon_match_vae_qk_epi_chain(const ggml_cgraph * graph, int i, htp_vae_qk_chain & out,
                                                bool act_norm_fold_enabled = true,
                                                bool kv_f16_enabled = true) {
    out = {};
    if (!graph || i < 0 || i >= graph->n_nodes) return false;
    const ggml_tensor * qkv = graph->nodes[i];
    if (!qkv || qkv->op != GGML_OP_MUL_MAT) return false;
    if ((qkv->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || (qkv->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) return false;
    if (qkv->view_src != nullptr || qkv->type != GGML_TYPE_F32) return false;
    if (qkv->ne[0] <= 0 || qkv->ne[0] % 3 != 0 || qkv->ne[1] <= 0 || qkv->ne[2] != 1 || qkv->ne[3] != 1) return false;
    if (qkv->nb[0] != sizeof(float) || qkv->nb[1] != (size_t) qkv->ne[0] * sizeof(float)) return false;
    const int64_t dim64 = qkv->ne[0] / 3;
    const int64_t m64   = qkv->ne[1];
    if (dim64 <= 0 || m64 <= 0 || dim64 > 2147483647 / 8 || m64 > 2147483647) return false;
    const int dim = (int) dim64;
    const int m   = (int) m64;

    const ggml_tensor * weight = qkv->src[0];
    const ggml_tensor * act    = qkv->src[1];
    for (int s = 2; s < GGML_MAX_SRC; ++s) {
        if (qkv->src[s]) return false;
    }
    if (!weight || !act) return false;
    if (weight->type != GGML_TYPE_F16 || weight->view_src != nullptr) return false;
    if (weight->ne[0] <= 0 || weight->ne[0] % 32 != 0 || weight->ne[1] != qkv->ne[0] ||
        weight->ne[2] != 1 || weight->ne[3] != 1) {
        return false;
    }
    if (weight->nb[0] != sizeof(ggml_fp16_t) ||
        weight->nb[1] < (size_t) weight->ne[0] * sizeof(ggml_fp16_t)) {
        return false;
    }
    if (act->type != GGML_TYPE_F32 && act->type != GGML_TYPE_F16) return false;
    if (act->ne[0] != weight->ne[0] || act->ne[1] != m || act->ne[2] != 1 || act->ne[3] != 1) return false;
    const size_t act_elem = ggml_type_size(act->type);
    if (act->nb[0] != act_elem || act->nb[1] % act_elem != 0) return false;
    if (act->nb[1] / act_elem < (size_t) act->ne[0]) return false;

    htp_vae_act_norm_plan norm_plan;
    if (act_norm_fold_enabled &&
        ggml_hexagon_match_vae_act_norm_prologue(graph, i, act, (int) weight->ne[0], m, norm_plan)) {
        // Fold RMS_NORM+MUL activation prologue; validated again in precompute.
    }

    // 1. Bias ADD (in-place view of the matmul output).
    const int j_add = ggml_vae_qk_next_compute_node(graph, i);
    if (j_add < 0) return false;
    const ggml_tensor * add = graph->nodes[j_add];
    if (!add || add->op != GGML_OP_ADD) return false;
    if ((add->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || (add->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) return false;
    if (add->type != GGML_TYPE_F32 || add->view_src != qkv || add->view_offs != 0) return false;
    if (!ggml_are_same_shape(add, qkv)) return false;
    if (add->src[0] != qkv || !add->src[1]) return false;
    for (int s = 2; s < GGML_MAX_SRC; ++s) {
        if (add->src[s]) return false;
    }
    const ggml_tensor * bias = add->src[1];
    if (!bias || bias->type != GGML_TYPE_F32 || bias->view_src != nullptr) return false;
    if (bias->ne[0] != qkv->ne[0] || bias->ne[1] != 1 || bias->ne[2] != 1 || bias->ne[3] != 1) return false;
    if (bias->nb[0] != sizeof(float) || !ggml_is_contiguous(bias)) return false;

    auto find_idx = [&](const ggml_tensor * t) { return ggml_vae_qk_find_producer(graph, t); };
    auto node_refs = [](const ggml_tensor * node, const ggml_tensor * t) {
        if (!node || !t) return false;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (node->src[s] == t) return true;
        }
        return node->view_src == t;
    };

    // Resolve a q/k RMS_NORM input back to its per-head chunk view: either the
    // chunk view directly, or a reshape wrapper around a CONT copy of it.
    struct rms_input_resolution {
        const ggml_tensor * chunk = nullptr;
        const ggml_tensor * cont  = nullptr;
        const ggml_tensor * wrap  = nullptr;
        int section = -1;
        int head_dim = 0;
        int n_heads = 0;
    };
    auto resolve_rms_input = [&](const ggml_tensor * t, rms_input_resolution & res) -> bool {
        res = {};
        if (!t) return false;
        if (t->op == GGML_OP_VIEW && t->view_src == qkv) {
            if (!ggml_hexagon_vae_chunk_view_ok(t, qkv, dim, m, res.section, res.head_dim, res.n_heads)) return false;
            res.chunk = t;
            return true;
        }
        if (t->op == GGML_OP_RESHAPE && t->src[0] && t->view_src == t->src[0]) {
            const ggml_tensor * c = t->src[0];
            if (!c->view_src && c->op == GGML_OP_CONT && c->type == GGML_TYPE_F32 &&
                (c->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                ggml_are_same_shape(c, t) && ggml_is_contiguous(c)) {
                int sec = -1, hd = 0, nh = 0;
                if (!ggml_hexagon_vae_chunk_view_ok(c->src[0], qkv, dim, m, sec, hd, nh)) return false;
                if (t->ne[0] != hd || t->ne[1] != nh || t->ne[2] != m || t->ne[3] != 1) return false;
                if (t->view_offs != 0 || t->nb[0] != sizeof(float) || !ggml_is_contiguous(t)) return false;
                res.section = sec;
                res.head_dim = hd;
                res.n_heads = nh;
                res.chunk = c->src[0];
                res.cont = c;
                res.wrap = t;
                return true;
            }
        }
        return false;
    };

    int q_rms_idx = -1, k_rms_idx = -1;
    int head_dim = 0, n_heads = 0;
    uint32_t eps_bits = 0;
    rms_input_resolution q_res, k_res;
    std::vector<const ggml_tensor *> chunk_views;
    for (int j = j_add + 1; j < graph->n_nodes; ++j) {
        const ggml_tensor * n = graph->nodes[j];
        if (!n || n->op != GGML_OP_RMS_NORM) continue;
        if ((n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || (n->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) continue;
        if (n->view_src || n->type != GGML_TYPE_F32) continue;
        bool clean = true;
        for (int s = 1; s < GGML_MAX_SRC; ++s) {
            if (n->src[s]) clean = false;
        }
        if (!clean) continue;
        rms_input_resolution res;
        if (!resolve_rms_input(n->src[0], res)) continue;
        if (n->ne[0] != res.head_dim || n->ne[1] != res.n_heads || n->ne[2] != m || n->ne[3] != 1) continue;
        if (n->nb[0] != sizeof(float) || !ggml_is_contiguous(n)) continue;
        if (head_dim == 0) {
            head_dim = res.head_dim;
            n_heads  = res.n_heads;
        } else if (head_dim != res.head_dim || n_heads != res.n_heads) {
            continue;
        }
        uint32_t eps = 0;
        memcpy(&eps, n->op_params, sizeof(eps));
        if (eps_bits == 0) eps_bits = eps;
        else if (eps != eps_bits) continue;
        if (res.section == 0) {
            if (q_rms_idx >= 0) return false;
            q_rms_idx = j;
            q_res = res;
            chunk_views.push_back(res.chunk);
        } else if (res.section == 1) {
            if (k_rms_idx >= 0) return false;
            k_rms_idx = j;
            k_res = res;
            chunk_views.push_back(res.chunk);
        }
    }
    if (q_rms_idx < 0 || k_rms_idx < 0) return false;
    if (head_dim != 64 || dim % head_dim != 0) return false;

    const ggml_tensor * apply_proj_reshape = nullptr;
    if (chunk_views.size() != 2) return false;
    {
        const ggml_tensor * cv = chunk_views[0];
        const ggml_tensor * holder = cv ? cv->src[0] : nullptr;
        if (!holder || holder->op != GGML_OP_RESHAPE || holder->src[0] != add ||
            holder->view_src != qkv || holder->view_offs != 0 || holder->type != GGML_TYPE_F32 ||
            holder->ne[0] != 3 * head_dim || holder->ne[1] != n_heads ||
            holder->ne[2] != m || holder->ne[3] != 1 ||
            !ggml_is_contiguous(holder)) {
            return false;
        }
        if (chunk_views[1]->src[0] != holder) return false;
        apply_proj_reshape = holder;
    }

    // 2. Partial RoPE + tail concat chain for q and k.
    struct partial_rope_plan {
        const ggml_tensor * rope = nullptr;
        const ggml_tensor * pe   = nullptr;
        const ggml_tensor * concat = nullptr;
        const ggml_tensor * s_rot = nullptr;
        const ggml_tensor * t_slice = nullptr;
        const ggml_tensor * perm = nullptr;
        const ggml_tensor * tail_cont = nullptr;
        const ggml_tensor * tail_reshape = nullptr;
        int idx_rope = -1, idx_concat = -1, idx_s_rot = -1, idx_t_slice = -1;
        int idx_perm = -1, idx_cont = -1, idx_reshape = -1;
        int half_dim = 0;
    };
    auto match_partial_rope = [&](const ggml_tensor * rms, int rms_idx, partial_rope_plan & plan) -> bool {
        plan = {};
        if (!rms) return false;
        int j_rope = -1;
        for (int j = rms_idx + 1; j < graph->n_nodes; ++j) {
            const ggml_tensor * n = graph->nodes[j];
            if (!n || n->op != GGML_OP_ROPE_APPLY) continue;
            if ((n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || (n->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) continue;
            if (n->view_src || n->type != GGML_TYPE_F32) continue;
            const ggml_tensor * s = n->src[0];
            if (!s || s->op != GGML_OP_VIEW || s->view_src != rms || s->src[0] != rms) continue;
            if ((s->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) continue;
            if (s->view_offs != 0 || s->ne[1] != n_heads || s->ne[2] != m || s->ne[3] != 1) continue;
            if (j_rope >= 0) return false;
            j_rope = j;
        }
        if (j_rope < 0) return false;
        const ggml_tensor * rope = graph->nodes[j_rope];
        const ggml_tensor * s_rot = rope->src[0];
        const ggml_tensor * pe = rope->src[1];
        if (rope->src[2] || !pe) return false;
        for (int s = 3; s < GGML_MAX_SRC; ++s) {
            if (rope->src[s]) return false;
        }
        int32_t interleaved = 0;
        memcpy(&interleaved, rope->op_params, sizeof(interleaved));
        if (interleaved != 0) return false;
        const int64_t rot_dim = s_rot->ne[0];
        if (rot_dim <= 0 || rot_dim % 2 != 0 || rot_dim >= head_dim) return false;
        const int64_t half_dim = rot_dim / 2;
        if (half_dim <= 0 || half_dim > 32 || (head_dim - rot_dim) > 32) return false;
        if (s_rot->ne[1] != n_heads || s_rot->ne[2] != m || s_rot->ne[3] != 1) return false;
        if (s_rot->nb[0] != sizeof(float) || s_rot->nb[1] != rms->nb[1]) return false;
        if (rope->ne[0] != rot_dim || rope->ne[1] != m || rope->ne[2] != n_heads || rope->ne[3] != 1) return false;
        if (!ggml_is_contiguous(rope) || rope->nb[0] != sizeof(float)) return false;
        if (pe->type != GGML_TYPE_F32 || pe->view_src != nullptr || pe->op != GGML_OP_NONE) return false;
        if (pe->ne[0] != 2 || pe->ne[1] != 2 || pe->ne[2] != half_dim || pe->ne[3] != m) return false;
        if (pe->nb[0] != sizeof(float) || pe->nb[1] != 2 * sizeof(float) ||
            pe->nb[2] != 4 * sizeof(float) || pe->nb[3] != (size_t) 4 * half_dim * sizeof(float)) {
            return false;
        }

        // Tail slice -> permute(0,2,1,3) -> CONT -> reshape.
        int j_t_slice = -1;
        for (int j = rms_idx + 1; j < graph->n_nodes; ++j) {
            const ggml_tensor * n = graph->nodes[j];
            if (!n || n->op != GGML_OP_VIEW) continue;
            if (n->view_src != rms || n->src[0] != rms || n->view_offs != (size_t) rot_dim * sizeof(float)) continue;
            if (n == s_rot) continue;
            if (n->ne[0] != head_dim - rot_dim || n->ne[1] != n_heads || n->ne[2] != m || n->ne[3] != 1) continue;
            if (n->nb[0] != sizeof(float) || n->nb[1] != rms->nb[1]) continue;
            if (j_t_slice >= 0) return false;
            j_t_slice = j;
        }
        if (j_t_slice < 0) return false;
        const ggml_tensor * t_slice = graph->nodes[j_t_slice];

        int j_perm = -1;
        for (int j = j_t_slice + 1; j < graph->n_nodes; ++j) {
            const ggml_tensor * n = graph->nodes[j];
            if (!n || n->op != GGML_OP_PERMUTE || n->src[0] != t_slice) continue;
            if (n->view_src != rms || n->view_offs != (size_t) rot_dim * sizeof(float)) continue;
            if (n->type != GGML_TYPE_F32 || (n->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) return false;
            if (n->ne[0] != head_dim - rot_dim || n->ne[1] != m || n->ne[2] != n_heads || n->ne[3] != 1) return false;
            if (n->nb[0] != sizeof(float) || n->nb[1] != rms->nb[2] || n->nb[2] != rms->nb[1]) return false;
            int32_t axes[4] = {0, 0, 0, 0};
            memcpy(axes, n->op_params, sizeof(axes));
            if (axes[0] != 0 || axes[1] != 2 || axes[2] != 1 || axes[3] != 3) return false;
            if (j_perm >= 0) return false;
            j_perm = j;
        }
        if (j_perm < 0) return false;
        const ggml_tensor * perm = graph->nodes[j_perm];

        int j_cont = -1;
        for (int j = j_perm + 1; j < graph->n_nodes; ++j) {
            const ggml_tensor * n = graph->nodes[j];
            if (!n || n->op != GGML_OP_CONT || n->src[0] != perm) continue;
            if (n->view_src || n->type != GGML_TYPE_F32 || (n->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) return false;
            if (n->ne[0] != head_dim - rot_dim || n->ne[1] != m || n->ne[2] != n_heads || n->ne[3] != 1) return false;
            if (n->nb[0] != sizeof(float) || !ggml_is_contiguous(n)) return false;
            if (j_cont >= 0) return false;
            j_cont = j;
        }
        if (j_cont < 0) return false;
        const ggml_tensor * tail_cont = graph->nodes[j_cont];

        int j_rshape = -1;
        for (int j = j_cont + 1; j < graph->n_nodes; ++j) {
            const ggml_tensor * n = graph->nodes[j];
            if (!n || n->op != GGML_OP_RESHAPE || n->src[0] != tail_cont) continue;
            if (n->view_src != tail_cont || n->view_offs != 0 || n->type != GGML_TYPE_F32 ||
                (n->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) return false;
            if (n->ne[0] != head_dim - rot_dim || n->ne[1] != m || n->ne[2] != n_heads || n->ne[3] != 1) return false;
            if (n->nb[0] != sizeof(float) || !ggml_is_contiguous(n)) return false;
            if (j_rshape >= 0) return false;
            j_rshape = j;
        }
        if (j_rshape < 0) return false;
        const ggml_tensor * tail_reshape = graph->nodes[j_rshape];

        int j_concat = -1;
        for (int j = j_rshape + 1; j < graph->n_nodes; ++j) {
            const ggml_tensor * n = graph->nodes[j];
            if (!n || n->op != GGML_OP_CONCAT) continue;
            if (n->src[0] != rope || n->src[1] != tail_reshape) continue;
            if ((n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || (n->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) return false;
            if (n->view_src || n->type != GGML_TYPE_F32) return false;
            int32_t cdim = 0;
            memcpy(&cdim, n->op_params, sizeof(cdim));
            if (cdim != 0) return false;
            if (n->ne[0] != head_dim || n->ne[1] != m || n->ne[2] != n_heads || n->ne[3] != 1) return false;
            if (n->nb[0] != sizeof(float) || !ggml_is_contiguous(n)) return false;
            if (j_concat >= 0) return false;
            j_concat = j;
        }
        if (j_concat < 0) return false;

        plan.rope = rope;
        plan.pe = pe;
        plan.concat = graph->nodes[j_concat];
        plan.s_rot = s_rot;
        plan.t_slice = t_slice;
        plan.perm = perm;
        plan.tail_cont = tail_cont;
        plan.tail_reshape = tail_reshape;
        plan.idx_rope = j_rope;
        plan.idx_concat = j_concat;
        plan.idx_s_rot = find_idx(s_rot);
        plan.idx_t_slice = j_t_slice;
        plan.idx_perm = j_perm;
        plan.idx_cont = j_cont;
        plan.idx_reshape = j_rshape;
        plan.half_dim = (int) half_dim;
        if (plan.idx_s_rot <= rms_idx) return false;
        return true;
    };

    partial_rope_plan q_plan, k_plan;
    const ggml_tensor * q_rms = graph->nodes[q_rms_idx];
    const ggml_tensor * k_rms = graph->nodes[k_rms_idx];
    if (!match_partial_rope(q_rms, q_rms_idx, q_plan)) return false;
    if (!match_partial_rope(k_rms, k_rms_idx, k_plan)) return false;
    if (q_plan.pe != k_plan.pe || q_plan.half_dim != k_plan.half_dim) return false;

    // 3. k CAST (concat -> F16): stays a standalone graph op after the fused
    // range so it runs the same compiled copy/cast kernel as the unfused graph.
    int j_k_cast = -1;
    for (int j = k_plan.idx_concat + 1; j < graph->n_nodes; ++j) {
        const ggml_tensor * n = graph->nodes[j];
        if (!n || n->op != GGML_OP_CPY || n->src[0] != k_plan.concat) continue;
        if ((n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || (n->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) return false;
        if (n->type != GGML_TYPE_F16 || n->view_src != nullptr || n->view_offs != 0) return false;
        if (n->src[1] != n) return false;
        for (int s = 2; s < GGML_MAX_SRC; ++s) {
            if (n->src[s]) return false;
        }
        if (n->ne[0] != head_dim || n->ne[1] != m || n->ne[2] != n_heads || n->ne[3] != 1) return false;
        if (n->nb[0] != sizeof(ggml_fp16_t) || !ggml_is_contiguous(n)) return false;
        if (j_k_cast >= 0) return false;
        j_k_cast = j;
    }
    if (j_k_cast < 0) return false;
    const ggml_tensor * k_cast = graph->nodes[j_k_cast];

    // 4. v chain (kept in the graph): chunk view -> [CONT ->] [reshape ->]
    // permute(0,2,1,3) -> CAST(F16).
    int j_v_cast = -1;
    const ggml_tensor * v_cast = nullptr;
    const ggml_tensor * v_perm = nullptr;
    const ggml_tensor * v_cont = nullptr;
    const ggml_tensor * v_wrap = nullptr;
    const ggml_tensor * v_chunk = nullptr;
    for (int j = j_add + 1; j < graph->n_nodes; ++j) {
        const ggml_tensor * n = graph->nodes[j];
        if (!n || n->op != GGML_OP_CPY || n->type != GGML_TYPE_F16 || n == k_cast) continue;
        if (n->src[0] == k_plan.concat) continue;
        if ((n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || (n->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) continue;
        if (n->view_src || n->view_offs != 0 || n->src[1] != n) continue;
        bool clean = true;
        for (int s = 2; s < GGML_MAX_SRC; ++s) {
            if (n->src[s]) clean = false;
        }
        if (!clean) continue;
        if (n->ne[0] != head_dim || n->ne[1] != m || n->ne[2] != n_heads || n->ne[3] != 1) continue;
        if (n->nb[0] != sizeof(ggml_fp16_t) || !ggml_is_contiguous(n)) continue;
        const ggml_tensor * perm = n->src[0];
        if (!perm || perm->op != GGML_OP_PERMUTE || perm->type != GGML_TYPE_F32) continue;
        if ((perm->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) continue;
        int32_t axes[4] = {0, 0, 0, 0};
        memcpy(axes, perm->op_params, sizeof(axes));
        if (axes[0] != 0 || axes[1] != 2 || axes[2] != 1 || axes[3] != 3) continue;
        const ggml_tensor * base = perm->src[0];
        if (!base || base->type != GGML_TYPE_F32 || base->ne[0] != head_dim || base->ne[1] != n_heads ||
            base->ne[2] != m || base->ne[3] != 1) continue;
        if (base->nb[0] != sizeof(float) || base->nb[1] != (size_t) head_dim * sizeof(float) ||
            base->nb[2] != (size_t) dim * sizeof(float)) continue;
        const ggml_tensor * cont = nullptr;
        const ggml_tensor * wrap = nullptr;
        const ggml_tensor * chunk = nullptr;
        if (base->op == GGML_OP_CONT && base->view_src == nullptr && base->src[0]) {
            cont  = base;
            chunk = base->src[0];
        } else if (base->op == GGML_OP_RESHAPE && base->src[0] && base->view_src == base->src[0] &&
                   base->src[0]->op == GGML_OP_CONT && base->src[0]->view_src == nullptr) {
            wrap  = base;
            cont  = base->src[0];
            chunk = cont->src[0];
        } else if (base->op == GGML_OP_VIEW && base->view_src == qkv) {
            chunk = base;
        } else {
            continue;
        }
        if (cont) {
            if (cont->type != GGML_TYPE_F32 || (cont->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
                cont->ne[0] != head_dim || cont->ne[1] != n_heads || cont->ne[2] != m || cont->ne[3] != 1 ||
                !ggml_is_contiguous(cont)) continue;
        }
        if (wrap) {
            if (wrap->type != GGML_TYPE_F32 || (wrap->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
                wrap->view_offs != 0 || wrap->ne[0] != head_dim || wrap->ne[1] != n_heads ||
                wrap->ne[2] != m || wrap->ne[3] != 1 || !ggml_is_contiguous(wrap)) continue;
        }
        int sec = -1, hd = 0, nh = 0;
        if (!ggml_hexagon_vae_chunk_view_ok(chunk, qkv, dim, m, sec, hd, nh)) continue;
        if (sec != 2 || hd != head_dim || nh != n_heads) continue;
        if (j_v_cast >= 0) return false;
        j_v_cast = j;
        v_cast   = n;
        v_perm   = perm;
        v_cont   = cont;
        v_wrap   = wrap;
        v_chunk  = chunk;
    }
    if (j_v_cast < 0 || !v_cast || !v_chunk) return false;

    // Node indices for every fused chain tensor (only the q/k concat outputs).
    std::vector<int> nodes;
    auto add_node = [&](const ggml_tensor * t) -> bool {
        int idx = find_idx(t);
        if (idx < 0) return false;
        nodes.push_back(idx);
        return true;
    };
    nodes.push_back(i);
    if (!add_node(add)) return false;
    if (!add_node(apply_proj_reshape)) return false;
    for (const ggml_tensor * cv : chunk_views) {
        if (!add_node(cv)) return false;
    }
    for (const rms_input_resolution * res : { &q_res, &k_res }) {
        if (res->cont && !add_node(res->cont)) return false;
        if (res->wrap && !add_node(res->wrap)) return false;
    }
    if (!add_node(q_rms) || !add_node(k_rms)) return false;
    const partial_rope_plan * plans[2] = { &q_plan, &k_plan };
    for (int p = 0; p < 2; ++p) {
        const partial_rope_plan & pl = *plans[p];
        if (!add_node(pl.s_rot) || !add_node(pl.rope) || !add_node(pl.t_slice) ||
            !add_node(pl.perm) || !add_node(pl.tail_cont) || !add_node(pl.tail_reshape) ||
            !add_node(pl.concat)) {
            return false;
        }
    }

    int j_qk_last = 0;
    for (int idx : nodes) {
        if (idx < 0 || idx > j_qk_last) j_qk_last = idx;
    }
    if (j_qk_last != k_plan.idx_concat) return false;
    std::sort(nodes.begin(), nodes.end());
    nodes.erase(std::unique(nodes.begin(), nodes.end()), nodes.end());
    if (nodes.front() != i) return false;
    if ((int) nodes.size() != j_qk_last - i + 1) return false;
    for (size_t k = 0; k < nodes.size(); ++k) {
        if (nodes[k] != i + (int) k) return false;
    }

    const int j_v_chunk = find_idx(v_chunk);
    const int j_v_cont  = v_cont ? find_idx(v_cont) : -1;
    const int j_v_wrap  = v_wrap ? find_idx(v_wrap) : -1;
    const int j_v_perm  = find_idx(v_perm);
    if (find_idx(k_cast) != j_k_cast || j_v_chunk < 0 || j_v_perm < 0 ||
        (v_cont && j_v_cont < 0) || (v_wrap && j_v_wrap < 0)) {
        return false;
    }
    // The kept k/v cast chain must sit strictly after the q/k fused range and
    // in dependency order.
    if (j_k_cast <= j_qk_last || j_v_cast <= j_qk_last || j_v_chunk <= j_qk_last ||
        j_v_perm <= j_qk_last) {
        return false;
    }
    if (j_v_perm <= j_v_chunk || j_v_cast <= j_v_perm) return false;
    int prev_v = j_v_chunk;
    if (v_cont) {
        if (j_v_cont <= prev_v) return false;
        prev_v = j_v_cont;
    }
    if (v_wrap) {
        if (j_v_wrap <= prev_v) return false;
        prev_v = j_v_wrap;
    }
    if (j_v_perm <= prev_v) return false;

    // Direct kv_f16 mode: fold the standalone k F16 cast and the whole v
    // chunk-view/CONT/permute/F16-cast chain into the epilogue as dense
    // head-major F16 k/v outputs. Fail closed to the F32 q/k + kept cast chain
    // unless every node, layout and use matches exactly.
    bool kv_f16 = false;
    int j_last = j_qk_last;
    std::vector<int> span_nodes;
    if (kv_f16_enabled) {
        bool ok = true;
        auto collect_refs = [&](const ggml_tensor * t, std::vector<int> & refs, bool & leaf_ref) {
            refs.clear();
            leaf_ref = false;
            for (int j = 0; j < graph->n_nodes; ++j) {
                if (graph->nodes[j] == t) continue;  // skip the producer node (CPY self-src[1])
                if (node_refs(graph->nodes[j], t)) refs.push_back(j);
            }
            for (int l = 0; l < graph->n_leafs; ++l) {
                if (graph->leafs[l] == t) leaf_ref = true;
            }
        };
        auto exact_f16_out = [&](const ggml_tensor * t) {
            if (!t || (t->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) return false;
            if (t->type != GGML_TYPE_F16 || t->view_src != nullptr || t->view_offs != 0) return false;
            if (t->ne[0] != head_dim || t->ne[1] != m || t->ne[2] != n_heads || t->ne[3] != 1) return false;
            if (t->nb[0] != sizeof(ggml_fp16_t)) return false;
            if (t->nb[1] != (size_t) head_dim * sizeof(ggml_fp16_t)) return false;
            if (t->nb[2] != (size_t) head_dim * (size_t) m * sizeof(ggml_fp16_t)) return false;
            if (t->nb[3] != (size_t) head_dim * (size_t) m * (size_t) n_heads * sizeof(ggml_fp16_t)) return false;
            return true;
        };
        ok = exact_f16_out(k_cast) && exact_f16_out(v_cast);
        int span_last = std::max(std::max(j_qk_last, j_k_cast), j_v_cast);
        span_last = std::max(span_last, j_v_chunk);
        span_last = std::max(span_last, j_v_perm);
        if (v_cont) span_last = std::max(span_last, j_v_cont);
        if (v_wrap) span_last = std::max(span_last, j_v_wrap);
        std::vector<int> refs;
        bool leaf_ref = false;
        if (ok) {
            // k_concat is consumed only by k_cast once the cast node is skipped.
            if ((k_plan.concat->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) ok = false;
            collect_refs(k_plan.concat, refs, leaf_ref);
            if (leaf_ref || refs.size() != 1 || refs[0] != j_k_cast) ok = false;
        }
        // Every consumer of the direct k/v outputs and of q must sit strictly
        // after the skipped span.
        for (int pass = 0; pass < 3 && ok; ++pass) {
            const ggml_tensor * t = pass == 0 ? q_plan.concat : (pass == 1 ? k_cast : v_cast);
            collect_refs(t, refs, leaf_ref);
            if (leaf_ref || refs.empty()) {
                ok = false;
                break;
            }
            for (int r : refs) {
                if (r <= span_last) {
                    ok = false;
                    break;
                }
            }
        }
        if (ok) {
            auto refs_one = [&](const ggml_tensor * t, int a) {
                collect_refs(t, refs, leaf_ref);
                return !leaf_ref && refs.size() == 1 && refs[0] == a;
            };
            // v chunk view -> [CONT ->] [reshape ->] permute -> cast
            if (v_cont) {
                if (!refs_one(v_chunk, j_v_cont)) ok = false;
                if (ok) {
                    if (v_wrap) {
                        if (!refs_one(v_cont, j_v_wrap) || !refs_one(v_wrap, j_v_perm)) ok = false;
                    } else if (!refs_one(v_cont, j_v_perm)) {
                        ok = false;
                    }
                }
            } else if (v_wrap) {
                ok = false;  // reshape wrapper is only defined around a CONT
            } else if (!refs_one(v_chunk, j_v_perm)) {
                ok = false;
            }
            if (ok && !refs_one(v_perm, j_v_cast)) ok = false;
        }
        if (ok) {
            // The q/k chain plus the k cast and v chain must occupy the
            // contiguous node range [i, span_last] with no foreign nodes.
            std::vector<int> span = nodes;
            span.push_back(j_k_cast);
            span.push_back(j_v_chunk);
            if (v_cont) span.push_back(j_v_cont);
            if (v_wrap) span.push_back(j_v_wrap);
            span.push_back(j_v_perm);
            span.push_back(j_v_cast);
            std::sort(span.begin(), span.end());
            bool contig = !span.empty() && span.front() == i &&
                          (int) span.size() == span_last - i + 1;
            for (size_t k = 1; k < span.size() && contig; ++k) {
                if (span[k] == span[k - 1]) contig = false;
            }
            for (size_t k = 0; k < span.size() && contig; ++k) {
                if (span[k] != i + (int) k) contig = false;
            }
            if (contig) {
                kv_f16 = true;
                j_last = span_last;
                span_nodes = std::move(span);
            }
        }
    }

    // Every intermediate tensor must be consumed only inside the fused range.
    // The only exception is the reshape view of the raw matmul dst, which the
    // kept v chunk view reads outside the F32 q/k range (and inside the
    // extended kv_f16 span). The raw dst buffer itself may only be referenced
    // by the v chunk view.
    std::vector<const ggml_tensor *> intermediates = {
        add, apply_proj_reshape, q_rms, k_rms,
        q_plan.s_rot, q_plan.rope, q_plan.t_slice, q_plan.perm,
        q_plan.tail_cont, q_plan.tail_reshape, q_plan.concat,
        k_plan.s_rot, k_plan.rope, k_plan.t_slice, k_plan.perm,
        k_plan.tail_cont, k_plan.tail_reshape, k_plan.concat,
    };
    for (const ggml_tensor * cv : chunk_views) intermediates.push_back(cv);
    if (q_res.cont) intermediates.push_back(q_res.cont);
    if (q_res.wrap) intermediates.push_back(q_res.wrap);
    if (k_res.cont) intermediates.push_back(k_res.cont);
    if (k_res.wrap) intermediates.push_back(k_res.wrap);
    if (kv_f16) {
        intermediates.push_back(v_chunk);
        if (v_cont) intermediates.push_back(v_cont);
        if (v_wrap) intermediates.push_back(v_wrap);
        intermediates.push_back(v_perm);
    }

    const ggml_tensor * outputs[3] = {
        q_plan.concat,
        kv_f16 ? k_cast : k_plan.concat,
        kv_f16 ? v_cast : nullptr,
    };
    const int n_outputs = kv_f16 ? 3 : 2;
    auto is_final_output = [&](const ggml_tensor * t) {
        for (int o = 0; o < n_outputs; ++o) {
            if (outputs[o] == t) return true;
        }
        return false;
    };
    for (const ggml_tensor * t : intermediates) {
        if (!t || is_final_output(t)) continue;
        if ((t->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) return false;
        for (int j = 0; j < graph->n_nodes; ++j) {
            if (j >= i && j <= j_last) continue;
            if (node_refs(graph->nodes[j], t)) {
                if (!kv_f16 && t == apply_proj_reshape && j == j_v_chunk) continue;
                return false;
            }
        }
        for (int l = 0; l < graph->n_leafs; ++l) {
            if (graph->leafs[l] == t) return false;
        }
    }
    // The raw matmul output is only referenced outside the range by the kept
    // v chunk view (which reads section 2 of the interleaved dst layout).
    for (int j = 0; j < graph->n_nodes; ++j) {
        if (j >= i && j <= j_last) continue;
        if (node_refs(graph->nodes[j], qkv)) {
            if (!kv_f16 && j == j_v_chunk) continue;
            return false;
        }
    }
    for (int l = 0; l < graph->n_leafs; ++l) {
        if (graph->leafs[l] == qkv) return false;
    }
    // Each fused output must be consumed after the range (q by attention, k/v
    // by the standalone cast or directly by attention in kv_f16 mode).
    for (int o = 0; o < n_outputs; ++o) {
        const ggml_tensor * t = outputs[o];
        if (!t || (t->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) return false;
        bool used_after = false;
        for (int j = j_last + 1; j < graph->n_nodes; ++j) {
            if (node_refs(graph->nodes[j], t)) {
                used_after = true;
                break;
            }
        }
        if (!used_after) return false;
        for (int j = i; j <= j_last; ++j) {
            if (j == find_idx(t)) continue;
            if (graph->nodes[j] == t) continue;
            if (node_refs(graph->nodes[j], t)) return false;
        }
    }
    for (const ggml_tensor * ct : { k_cast, v_cast }) {
        const int cidx = find_idx(ct);
        bool used_after = false;
        for (int j = cidx + 1; j < graph->n_nodes; ++j) {
            if (node_refs(graph->nodes[j], ct)) {
                used_after = true;
                break;
            }
        }
        if (!used_after) return false;
    }
    // q/k chunk views must be sections 0/1; the v chain verified section 2.
    if (q_res.section != 0 || k_res.section != 1 || chunk_views.size() != 2) return false;

    out.qkv     = const_cast<ggml_tensor *>(qkv);
    out.add_out = const_cast<ggml_tensor *>(add);
    out.weight  = const_cast<ggml_tensor *>(weight);
    out.act     = const_cast<ggml_tensor *>(act);
    out.bias    = const_cast<ggml_tensor *>(bias);
    out.pe      = const_cast<ggml_tensor *>(q_plan.pe);
    out.q_rms   = const_cast<ggml_tensor *>(q_rms);
    out.k_rms   = const_cast<ggml_tensor *>(k_rms);
    out.q_rope  = const_cast<ggml_tensor *>(q_plan.rope);
    out.k_rope  = const_cast<ggml_tensor *>(k_plan.rope);
    out.q_out   = const_cast<ggml_tensor *>(q_plan.concat);
    out.k_out   = const_cast<ggml_tensor *>(k_plan.concat);
    out.k_cast  = const_cast<ggml_tensor *>(k_cast);
    out.v_cast  = const_cast<ggml_tensor *>(v_cast);
    out.k_f16   = kv_f16 ? const_cast<ggml_tensor *>(k_cast) : nullptr;
    out.v_f16   = kv_f16 ? const_cast<ggml_tensor *>(v_cast) : nullptr;
    out.kv_f16  = kv_f16;
    out.i_qkv   = i;
    out.j_add   = j_add;
    out.j_q_rope = q_plan.idx_rope;
    out.j_k_rope = k_plan.idx_rope;
    out.j_q_out = q_plan.idx_concat;
    out.j_k_out = k_plan.idx_concat;
    out.j_k_cast = j_k_cast;
    out.j_v_cast = j_v_cast;
    out.j_qk_last = j_qk_last;
    out.j_last  = j_last;
    out.dim     = dim;
    out.head_dim = head_dim;
    out.half_dim = q_plan.half_dim;
    out.m       = m;
    out.eps_bits = eps_bits;
    out.nodes   = kv_f16 ? std::move(span_nodes) : std::move(nodes);
    if (norm_plan.present) {
        out.act_norm_fold = true;
        out.norm_x        = norm_plan.x;
        out.norm_scale    = norm_plan.scale;
        out.norm_eps_bits = norm_plan.eps_bits;
        out.i_norm_rms    = norm_plan.i_rms;
        out.i_norm_mul    = norm_plan.i_mul;
    }
    return true;
}

#endif  // GGML_HEXAGON_VAE_QK_CHAIN_H
