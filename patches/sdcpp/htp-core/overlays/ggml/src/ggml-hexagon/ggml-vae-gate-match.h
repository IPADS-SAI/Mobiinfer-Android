#ifndef GGML_HEXAGON_VAE_GATE_MATCH_H
#define GGML_HEXAGON_VAE_GATE_MATCH_H

// Structural matcher and alias rules for the MiniMax-H3 Video VAE linear
// gate-residual epilogue fusion (shared with the host unit test).
//
// The decoder block residual gate is:
//   ADD(MUL_MAT(weight, act) [in-place view], bias)   (Linear::forward)
//   -> MUL(row-broadcast scale) -> ADD(residual)
// Residual is read-only and may be a graph OUTPUT (block hidden_states cut
// tensor consumed as the next block's input). dst/residual exact aliasing is
// only accepted when the residual is a computed, non-output, non-leaf tensor
// with no views whose only use at or after the chain is the chain's residual
// ADD: the ggml graph allocator reuses the residual's buffer for that ADD
// (last use in topological order), which is the same element-wise read-then-
// write semantics as the fused store. Other consumers earlier in the graph
// (e.g. the block norm that consumed the residual input) are already done.

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "ggml.h"
#include "ggml-impl.h"

struct htp_vae_linear_gate_chain {
    ggml_tensor * mm       = nullptr;
    ggml_tensor * add      = nullptr;
    ggml_tensor * mul      = nullptr;
    ggml_tensor * out      = nullptr;
    ggml_tensor * weight   = nullptr;
    ggml_tensor * act      = nullptr;
    ggml_tensor * bias     = nullptr;
    ggml_tensor * scale    = nullptr;
    ggml_tensor * residual = nullptr;
    const struct ggml_cgraph * graph = nullptr;
    int i_mm   = -1;
    int j_add  = -1;
    int j_mul  = -1;
    int j_last = -1;
    int k      = 0;
    int n      = 0;
    int m      = 0;
};

static inline int ggml_vae_gate_next_compute_node(const ggml_cgraph * graph, int idx) {
    for (int j = idx + 1; j < graph->n_nodes; j++) {
        if (!ggml_op_is_empty(graph->nodes[j]->op)) {
            return j;
        }
    }
    return -1;
}

static inline bool ggml_hexagon_match_vae_linear_gate_chain(const ggml_cgraph * graph, int i,
                                                     htp_vae_linear_gate_chain & out) {
    out = {};
    if (!graph || i < 0 || i >= graph->n_nodes) return false;
    ggml_tensor * mm = graph->nodes[i];
    if (!mm || mm->op != GGML_OP_MUL_MAT) return false;
    if ((mm->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || (mm->flags & GGML_TENSOR_FLAG_OUTPUT)) return false;
    if (mm->view_src != nullptr || mm->type != GGML_TYPE_F32) return false;
    if (mm->ne[0] <= 0 || mm->ne[1] <= 0 || mm->ne[2] != 1 || mm->ne[3] != 1) return false;
    if ((mm->ne[0] % 32) != 0 || mm->ne[0] > 2147483647 || mm->ne[1] > 2147483647) return false;
    if (mm->nb[0] != sizeof(float) || !ggml_is_contiguous(mm)) return false;
    const int n = (int) mm->ne[0];
    const int m = (int) mm->ne[1];

    const ggml_tensor * weight = mm->src[0];
    const ggml_tensor * act    = mm->src[1];
    if (!weight || !act) return false;
    for (int s = 2; s < GGML_MAX_SRC; ++s) {
        if (mm->src[s]) return false;
    }
    if (weight->type != GGML_TYPE_F16 || weight->view_src != nullptr) return false;
    const int k = (int) weight->ne[0];
    if (k <= 0 || (k % 32) != 0 || weight->ne[1] != mm->ne[0] ||
        weight->ne[2] != 1 || weight->ne[3] != 1) {
        return false;
    }
    if (weight->nb[0] != sizeof(ggml_fp16_t) ||
        weight->nb[1] != (size_t) k * sizeof(ggml_fp16_t)) {
        return false;
    }
    if (act->type != GGML_TYPE_F32 || act->ne[0] != weight->ne[0] || act->ne[1] != mm->ne[1] ||
        act->ne[2] != 1 || act->ne[3] != 1) {
        return false;
    }
    if (act->nb[0] != sizeof(float) || (act->nb[1] % sizeof(float)) != 0) return false;
    if (act->nb[1] / sizeof(float) < (size_t) act->ne[0] ||
        act->nb[1] / sizeof(float) > (size_t) 2147483647) {
        return false;
    }

    // 1. Bias ADD (in-place view of the matmul output).
    const int j_add = ggml_vae_gate_next_compute_node(graph, i);
    if (j_add < 0) return false;
    const ggml_tensor * add = graph->nodes[j_add];
    if (!add || add->op != GGML_OP_ADD) return false;
    if ((add->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || (add->flags & GGML_TENSOR_FLAG_OUTPUT)) return false;
    if (add->type != GGML_TYPE_F32 || add->view_src != mm || add->view_offs != 0) return false;
    if (!ggml_are_same_shape(add, mm) || !ggml_is_contiguous(add)) return false;
    if (add->src[0] != mm || !add->src[1]) return false;
    for (int s = 2; s < GGML_MAX_SRC; ++s) {
        if (add->src[s]) return false;
    }
    const ggml_tensor * bias = add->src[1];
    if (!bias || bias->type != GGML_TYPE_F32 || bias->view_src != nullptr) return false;
    if (bias->ne[0] != mm->ne[0] || bias->ne[1] != 1 || bias->ne[2] != 1 || bias->ne[3] != 1) return false;
    if (bias->nb[0] != sizeof(float) || !ggml_is_contiguous(bias)) return false;
    if ((bias->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) return false;

    // 2. Row-broadcast gate MUL.
    const int j_mul = ggml_vae_gate_next_compute_node(graph, j_add);
    if (j_mul < 0) return false;
    const ggml_tensor * mul = graph->nodes[j_mul];
    if (!mul || mul->op != GGML_OP_MUL) return false;
    if ((mul->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || (mul->flags & GGML_TENSOR_FLAG_OUTPUT)) return false;
    if (mul->type != GGML_TYPE_F32 || mul->view_src != nullptr) return false;
    if (mul->ne[0] != mm->ne[0] || mul->ne[1] != mm->ne[1] || mul->ne[2] != 1 || mul->ne[3] != 1) return false;
    if (mul->nb[0] != sizeof(float) || !ggml_is_contiguous(mul)) return false;
    if (mul->src[0] != add || !mul->src[1]) return false;
    for (int s = 2; s < GGML_MAX_SRC; ++s) {
        if (mul->src[s]) return false;
    }
    const ggml_tensor * scale = mul->src[1];
    if (!scale || scale->type != GGML_TYPE_F32 || scale->view_src != nullptr) return false;
    if (scale->ne[0] != mm->ne[0] || scale->ne[1] != 1 || scale->ne[2] != 1 || scale->ne[3] != 1) return false;
    if (scale->nb[0] != sizeof(float) || !ggml_is_contiguous(scale)) return false;
    if ((scale->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) return false;

    // 3. Residual ADD.
    const int j_out = ggml_vae_gate_next_compute_node(graph, j_mul);
    if (j_out < 0) return false;
    const ggml_tensor * resadd = graph->nodes[j_out];
    if (!resadd || resadd->op != GGML_OP_ADD) return false;
    if ((resadd->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) return false;
    if (resadd->type != GGML_TYPE_F32 || resadd->view_src != nullptr) return false;
    if (resadd->ne[0] != mm->ne[0] || resadd->ne[1] != mm->ne[1] ||
        resadd->ne[2] != 1 || resadd->ne[3] != 1) {
        return false;
    }
    if (resadd->nb[0] != sizeof(float) || !ggml_is_contiguous(resadd)) return false;
    if (resadd->src[0] != mul && resadd->src[1] != mul) return false;
    const ggml_tensor * residual = (resadd->src[0] == mul) ? resadd->src[1] : resadd->src[0];
    if (!residual || residual == mul || residual->data == mul->data) return false;
    for (int s = 2; s < GGML_MAX_SRC; ++s) {
        if (resadd->src[s]) return false;
    }
    if (residual->type != GGML_TYPE_F32 || residual->view_src != nullptr) return false;
    if (!ggml_are_same_shape(residual, resadd)) return false;
    if (residual->nb[0] != sizeof(float) || !ggml_is_contiguous(residual)) return false;
    // The residual is read-only, so an OUTPUT flag is allowed: with per-block
    // graph cuts the previous block's surviving output is this block's residual.

    // The chain nodes must be exactly the graph nodes in [i, j_out]. Views
    // inserted by this chain (the in-place bias ADD is itself a view-typed ADD
    // node) are not separate graph nodes; any unrelated node in the range means
    // fall back to the unfused path.
    const ggml_tensor * chain_tensors[4] = { mm, add, mul, resadd };
    if (j_add != i + 1 || j_mul != i + 2 || j_out != i + 3) return false;
    for (int j = i; j <= j_out; ++j) {
        bool in_chain = false;
        for (int c = 0; c < 4; ++c) {
            if (graph->nodes[j] == chain_tensors[c]) { in_chain = true; break; }
        }
        if (!in_chain) return false;
    }
    // Every intermediate must be consumed only by the chain and must not leak
    // through a view or another graph node / leaf.
    auto node_refs = [](const ggml_tensor * node, const ggml_tensor * t) {
        if (!node || !t) return false;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (node->src[s] == t) return true;
        }
        return node->view_src == t;
    };
    const ggml_tensor * intermediates[3] = { mm, add, mul };
    for (const ggml_tensor * t : intermediates) {
        if (!t) return false;
        if ((t->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) return false;
        for (int j = 0; j < graph->n_nodes; ++j) {
            if (j >= i && j <= j_out) continue;
            if (node_refs(graph->nodes[j], t)) return false;
        }
        for (int l = 0; l < graph->n_leafs; ++l) {
            if (graph->leafs[l] == t) return false;
        }
    }
    // The fused dst must be consumed after the chain, or be a graph output
    // (a block hidden_states cut boundary).
    bool used_after = (resadd->flags & GGML_TENSOR_FLAG_OUTPUT) != 0;
    for (int j = j_out + 1; j < graph->n_nodes && !used_after; ++j) {
        if (node_refs(graph->nodes[j], resadd)) used_after = true;
    }
    if (!used_after) return false;

    out.mm       = const_cast<ggml_tensor *>(mm);
    out.add      = const_cast<ggml_tensor *>(add);
    out.mul      = const_cast<ggml_tensor *>(mul);
    out.out      = const_cast<ggml_tensor *>(resadd);
    out.weight   = const_cast<ggml_tensor *>(weight);
    out.act      = const_cast<ggml_tensor *>(act);
    out.bias     = const_cast<ggml_tensor *>(bias);
    out.scale    = const_cast<ggml_tensor *>(scale);
    out.residual = const_cast<ggml_tensor *>(residual);
    out.graph    = graph;
    out.i_mm     = i;
    out.j_add    = j_add;
    out.j_mul    = j_mul;
    out.j_last   = j_out;
    out.k        = k;
    out.n        = n;
    out.m        = m;
    return true;
}

static inline bool ggml_vae_gate_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (!a || !b) return false;
    const uintptr_t a0 = (uintptr_t) a->data;
    const uintptr_t b0 = (uintptr_t) b->data;
    const uintptr_t a1 = a0 + ggml_nbytes(a);
    const uintptr_t b1 = b0 + ggml_nbytes(b);
    return a0 < b1 && b0 < a1;
}

// dst is written while the residual is streamed: a partial overlap is never
// safe; an exact alias is safe (element-wise read-then-write) only when the
// residual is a private single-consumer tensor and not a surviving output or
// leaf.
static inline bool ggml_hexagon_vae_gate_alias_ok(const ggml_cgraph * graph,
                                                  const htp_vae_linear_gate_chain & c) {
    if (!graph || !c.out || !c.residual) return false;
    if (!ggml_vae_gate_overlap(c.out, c.residual)) return true;
    if (c.out->data != c.residual->data) return false;
    if ((c.residual->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) return false;
    if ((c.residual->flags & GGML_TENSOR_FLAG_INPUT) != 0) return false;
    if (c.residual->view_src != nullptr) return false;
    if (c.i_mm < 0 || c.j_last < c.i_mm || c.j_last >= graph->n_nodes) return false;
    const ggml_tensor * resadd = graph->nodes[c.j_last];
    if (resadd != c.out) return false;
    for (int l = 0; l < graph->n_leafs; ++l) {
        if (graph->leafs[l] == c.residual) return false;
    }
    // Mirror the allocator's in-place reuse rule (n_children == 1, n_views == 0
    // when the residual ADD is allocated): the residual ADD is the last use of
    // the residual, no node views it, and any other consumer is strictly
    // earlier in the graph than the chain (already executed).
    bool resadd_uses = false;
    for (int j = 0; j < graph->n_nodes; ++j) {
        const ggml_tensor * node = graph->nodes[j];
        if (!node) continue;
        if (node->view_src == c.residual) return false;
        int refs = 0;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (node->src[s] == c.residual) ++refs;
        }
        if (refs == 0) continue;
        if (node == resadd) {
            resadd_uses = true;
            continue;
        }
        if (j >= c.i_mm) return false;
    }
    if (!resadd_uses) return false;
    return true;
}

#endif // GGML_HEXAGON_VAE_GATE_MATCH_H
