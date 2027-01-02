// Structural matchers that extend the fused depthwise 1D conv
// planner so it can read through the LTXV audio Activation1D down-sample
// graph helpers:
//
//   x (FP32, [T, C]) -> replicate_pad_1d(L, R)
//       = [CONT(slice first) -> REPEAT(L) -> CONCAT] (optional left)
//         [CONT(slice last)  -> REPEAT(R) -> CONCAT] (optional right)
//   pad_final -> reshape [T+L+R, 1, C, 1] -> IM2COL -> MUL_MAT
//
// and the filter tiling
//
//   filter_weight [K,1,1] (F32 leaf)
//     -> reshape [K,1,1,1] -> REPEAT [K,1,C,1] -> (IM2COL, MUL_MAT)
//
// The fused kernel can consume the unpadded activation x (edge-clamped
// replicate padding in-kernel) and the untiled filter row directly; the
// pad-chain nodes (CONT/REPEAT/CONCAT) and the filter REPEAT become dead and
// are skipped at execution.  Every check here is structural / metadata-only,
// fails closed on any shape, layout, flag or consumer mismatch, and never
// mutates the graph.  Values are bit-identical by construction: the pad
// copies are exact F32 copies that the kernel reproduces through the same
// FP16 rounding primitive, and the tiled filter is C identical copies of the
// same F32 row read by the same rounding + reduction tree.
//
// These helpers only depend on ggml tensor metadata and graph use counts so
// they can be unit-tested on the host.

#ifndef GGML_HEXAGON_DWCONV1D_MATCH_H
#define GGML_HEXAGON_DWCONV1D_MATCH_H

#include <stdint.h>
#include <string.h>

#include <vector>

#include "ggml.h"
#include "ggml-impl.h"

struct htp_dwconv1d_pad_match {
    bool                present   = false;
    const ggml_tensor * x_src     = nullptr;  // unpadded FP32 activation [T, C, 1, 1]
    uint32_t            iw        = 0;        // T
    uint32_t            pad_left  = 0;
    uint32_t            pad_right = 0;
    std::vector<int>    skip_idx;             // pad-chain compute nodes to skip
};

struct htp_dwconv1d_filter_match {
    bool                present = false;
    const ggml_tensor * f_src   = nullptr;  // untiled FP32 filter leaf [K, 1, 1, 1]
    int                 rep_idx = -1;       // tiled REPEAT node to skip
};

static inline const ggml_tensor * htp_dwconv1d_view_root(const ggml_tensor * t) {
    while (t && t->view_src) {
        t = t->view_src;
    }
    return t;
}

// Unique node index of `t` in this (split) graph view, or -1.
static inline int htp_dwconv1d_find_node(const ggml_cgraph * graph, const ggml_tensor * t) {
    if (!graph || !t) return -1;
    int found = -1;
    for (int i = 0; i < graph->n_nodes; ++i) {
        if (graph->nodes[i] == t) {
            if (found >= 0) return -1;  // duplicate: fail closed
            found = i;
        }
    }
    return found;
}

// Verify `t` is a compute node positioned before mm_idx, is not a graph
// output, has exactly `expected_refs` source references in this graph and
// every reference comes from one of expected_a / expected_b.  Returns its
// node index when valid.
static inline bool htp_dwconv1d_check_refs(const ggml_cgraph * graph,
                                           const ggml_tensor * t,
                                           const ggml_tensor * expected_a,
                                           const ggml_tensor * expected_b,
                                           int expected_refs,
                                           int mm_idx,
                                           int * idx_out) {
    if (!graph || !t || !expected_a || expected_refs < 1 || expected_refs > 2) return false;
    if (t->flags & GGML_TENSOR_FLAG_OUTPUT) return false;
    const int idx = htp_dwconv1d_find_node(graph, t);
    if (idx < 0 || idx >= mm_idx) return false;
    if (ggml_node_get_use_count(graph, idx) != expected_refs) return false;
    int refs = 0;
    for (int i = 0; i < graph->n_nodes; ++i) {
        const ggml_tensor * nd = graph->nodes[i];
        if (!nd || nd == t) continue;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (nd->src[s] != t) continue;
            if (nd != expected_a && nd != expected_b) return false;
            refs++;
        }
        // A view derived without a src reference would be an unaccounted use.
        if (nd->view_src == t && nd->src[0] != t) return false;
    }
    if (refs != expected_refs) return false;
    if (idx_out) *idx_out = idx;
    return true;
}

static inline bool htp_dwconv1d_check_single_ref(const ggml_cgraph * graph,
                                                 const ggml_tensor * t,
                                                 const ggml_tensor * expected_consumer,
                                                 int mm_idx,
                                                 int * idx_out) {
    return htp_dwconv1d_check_refs(graph, t, expected_consumer, nullptr, 1, mm_idx, idx_out);
}

static inline bool htp_dwconv1d_concat_ok(const ggml_tensor * c, uint32_t channels) {
    if (!c || c->op != GGML_OP_CONCAT || c->type != GGML_TYPE_F32) return false;
    if (((const int32_t *) c->op_params)[0] != 0) return false;  // dim 0 only
    if (c->view_src != nullptr) return false;
    if (c->ne[0] <= 0 || c->ne[0] > 0x3FFFFFFF) return false;
    if (c->ne[1] != (int64_t) channels || c->ne[2] != 1 || c->ne[3] != 1) return false;
    if (c->nb[0] != sizeof(float)) return false;
    if (c->nb[1] != (size_t) c->ne[0] * sizeof(float)) return false;
    return true;
}

struct htp_dwconv1d_edge_match {
    const ggml_tensor * rep  = nullptr;
    const ggml_tensor * cont = nullptr;  // optional: ggml_ext_slice(cont=true) when non-contiguous
    const ggml_tensor * view = nullptr;  // ggml_view_4d slice of one element along dim 0
    uint32_t            count = 0;
};

// Match REPEAT(count, root->ne[1], 1, 1) of a single-element slice of `root`
// (first element when !last, last element when last).
static inline bool htp_dwconv1d_match_edge_repeat(const ggml_tensor * rep,
                                                  const ggml_tensor * root,
                                                  bool last,
                                                  struct htp_dwconv1d_edge_match * out) {
    if (!rep || !root || !out) return false;
    if (rep->op != GGML_OP_REPEAT || rep->view_src != nullptr) return false;
    if (rep->type != GGML_TYPE_F32 || root->type != GGML_TYPE_F32) return false;
    if (rep->ne[0] <= 0 || rep->ne[0] > 0x3FFFFFFF) return false;
    if (root->ne[0] <= 0 || root->ne[0] > 0x3FFFFFFF) return false;
    if (root->ne[1] <= 0 || root->ne[2] != 1 || root->ne[3] != 1) return false;
    if (root->nb[0] != sizeof(float)) return false;
    if (rep->ne[1] != root->ne[1] || rep->ne[2] != 1 || rep->ne[3] != 1) return false;
    if (rep->nb[0] != sizeof(float)) return false;
    // REPEAT output is a fresh contiguous tensor.
    if (rep->nb[1] != rep->nb[0] * rep->ne[0]) return false;

    const ggml_tensor * in = rep->src[0];
    if (!in) return false;
    if (in->type != GGML_TYPE_F32 || in->ne[0] != 1 || in->ne[1] != root->ne[1] ||
        in->ne[2] != 1 || in->ne[3] != 1) return false;

    const ggml_tensor * cont = nullptr;
    const ggml_tensor * view = in;
    if (in->op == GGML_OP_CONT) {
        if (in->view_src != nullptr || in->src[0] == nullptr || in->src[1] != nullptr) return false;
        cont = in;
        view = in->src[0];
    } else if (in->op != GGML_OP_VIEW) {
        return false;
    }
    if (!view) return false;
    if (view->op != GGML_OP_VIEW || view->src[0] != root) return false;
    if (view->view_src != htp_dwconv1d_view_root(root)) return false;
    if (view->type != GGML_TYPE_F32) return false;
    if (view->ne[0] != 1 || view->ne[1] != root->ne[1] || view->ne[2] != 1 || view->ne[3] != 1) return false;
    if (view->nb[0] != sizeof(float)) return false;
    if (view->nb[1] != root->nb[1] || view->nb[2] != root->nb[2] || view->nb[3] != root->nb[3]) return false;
    const size_t expect_off = (last ? (size_t) (root->ne[0] - 1) : 0u) * (size_t) root->nb[0];
    if (view->view_offs != root->view_offs + expect_off) return false;

    if (cont) {
        if (cont->type != GGML_TYPE_F32 || cont->ne[0] != 1 || cont->ne[1] != root->ne[1] ||
            cont->ne[2] != 1 || cont->ne[3] != 1) return false;
    }

    out->rep   = rep;
    out->cont  = cont;
    out->view  = view;
    out->count = (uint32_t) rep->ne[0];
    return true;
}

// Match the replicate_pad_1d chain feeding a batched conv_1d_dw IM2COL node.
// `xv` is im->src[1] (the reshape view [T_pad, 1, C, 1] of pad_final) and
// `pad0` is the baseline im2col pad (must be 0; the chain carries all pad).
static inline bool ggml_hexagon_match_dwconv1d_replicate_pad(const ggml_cgraph * graph,
                                                             int mm_idx,
                                                             const ggml_tensor * im,
                                                             const ggml_tensor * xv,
                                                             uint32_t channels,
                                                             uint32_t kernel,
                                                             uint32_t stride,
                                                             uint32_t ow,
                                                             int32_t pad0,
                                                             struct htp_dwconv1d_pad_match & out) {
    out = htp_dwconv1d_pad_match{};
    if (!graph || !im || !xv) return false;
    if (mm_idx <= 0 || mm_idx >= graph->n_nodes) return false;
    if (pad0 != 0) return false;
    if (stride != 1u && stride != 2u) return false;
    if (channels == 0 || kernel == 0 || kernel > 0x7FFFFFFF || ow == 0) return false;
    if (kernel > 0x7FFFFFFF || channels > 0x7FFFFFFF) return false;
    if (xv->flags & GGML_TENSOR_FLAG_OUTPUT) return false;
    if (xv->op != GGML_OP_RESHAPE || xv->view_src == nullptr || xv->view_offs != 0) return false;
    const ggml_tensor * pad_final = xv->src[0];
    if (!pad_final || xv->view_src != pad_final) return false;
    if (pad_final->op != GGML_OP_CONCAT) return false;
    if (!htp_dwconv1d_concat_ok(pad_final, channels)) return false;
    if (xv->type != GGML_TYPE_F32 || xv->ne[0] != pad_final->ne[0] || xv->ne[1] != 1 ||
        xv->ne[2] != (int64_t) channels || xv->ne[3] != 1) {
        return false;
    }
    if (xv->nb[0] != sizeof(float) || xv->nb[1] != (size_t) xv->ne[0] * sizeof(float)) return false;

    const ggml_tensor * cur = pad_final;
    const ggml_tensor * right_view = nullptr;
    const ggml_tensor * right_cont = nullptr;
    const ggml_tensor * right_rep  = nullptr;
    const ggml_tensor * right_concat = nullptr;
    const ggml_tensor * left_view  = nullptr;
    const ggml_tensor * left_cont  = nullptr;
    const ggml_tensor * left_rep   = nullptr;
    const ggml_tensor * left_concat = nullptr;
    uint32_t left = 0, right = 0;

    // Outer right pad: CONCAT(x_left, REPEAT(last(x_left), R)) (replicate_pad_1d order).
    {
        const ggml_tensor * a = cur->src[0];
        const ggml_tensor * b = cur->src[1];
        struct htp_dwconv1d_edge_match e;
        if (a && b && b->op == GGML_OP_REPEAT && htp_dwconv1d_match_edge_repeat(b, a, true, &e)) {
            if (cur->ne[0] != a->ne[0] + b->ne[0]) return false;
            right        = e.count;
            right_rep    = e.rep;
            right_cont   = e.cont;
            right_view   = e.view;
            right_concat = cur;
            cur          = a;
        }
    }
    // Inner left pad: CONCAT(REPEAT(first(x_orig), L), x_orig).
    if (cur->op == GGML_OP_CONCAT) {
        if (!htp_dwconv1d_concat_ok(cur, channels)) return false;
        const ggml_tensor * a = cur->src[0];
        const ggml_tensor * b = cur->src[1];
        struct htp_dwconv1d_edge_match e;
        if (!a || !b || a->op != GGML_OP_REPEAT || !htp_dwconv1d_match_edge_repeat(a, b, false, &e)) {
            return false;
        }
        if (cur->ne[0] != a->ne[0] + b->ne[0]) return false;
        left        = e.count;
        left_rep    = e.rep;
        left_cont   = e.cont;
        left_view   = e.view;
        left_concat = cur;
        cur         = b;
    }
    if (left_view && (left_view->flags & GGML_TENSOR_FLAG_OUTPUT)) return false;
    if (left == 0 && right == 0) return false;

    const ggml_tensor * x_orig = cur;
    if (!x_orig || x_orig->type != GGML_TYPE_F32) return false;
    if (x_orig->ne[0] <= 0 || x_orig->ne[0] > 0x3FFFFFFF) return false;
    if (x_orig->ne[1] != (int64_t) channels || x_orig->ne[2] != 1 || x_orig->ne[3] != 1) return false;
    if (x_orig->nb[0] != sizeof(float)) return false;
    if (x_orig->nb[1] < (size_t) x_orig->ne[0] * sizeof(float) || x_orig->nb[1] > UINT32_MAX) return false;
    if (x_orig->ne[0] + (int64_t) left + (int64_t) right != pad_final->ne[0]) return false;
    if (pad_final->ne[0] < (int64_t) kernel) return false;
    if ((int64_t) ow != (pad_final->ne[0] - (int64_t) kernel) / (int64_t) stride + 1) return false;

    // Consumer / use-count validation and node index resolution.  Every node
    // that will be skipped must be dead outside this chain.
    std::vector<int> skip;
    auto add_skip = [&](const ggml_tensor * t, const ggml_tensor * expected_consumer) -> bool {
        int idx = -1;
        if (!htp_dwconv1d_check_single_ref(graph, t, expected_consumer, mm_idx, &idx)) return false;
        for (int prev : skip) {
            if (prev == idx) return false;
        }
        skip.push_back(idx);
        return true;
    };

    if (left_cont  && !add_skip(left_cont,  left_rep))    return false;
    if (left_rep   && !add_skip(left_rep,   left_concat)) return false;
    if (right_cont && !add_skip(right_cont, right_rep))   return false;
    if (right_rep  && !add_skip(right_rep,  right_concat)) return false;
    if (left_concat) {
        // With a right pad, the inner concat is consumed both as the right
        // concat input and by the slice view of its last element.
        const int expected_refs = right_concat ? 2 : 1;
        int idx = -1;
        if (!htp_dwconv1d_check_refs(graph, left_concat,
                                     right_concat ? right_concat : xv,
                                     right_concat ? right_view : nullptr,
                                     expected_refs, mm_idx, &idx)) return false;
        for (int prev : skip) {
            if (prev == idx) return false;
        }
        skip.push_back(idx);
    }
    if (right_concat) {
        if (!add_skip(right_concat, xv)) return false;
        // Slice view of the skipped left-pad concatenation: its only use must
        // be the right pad copy (CONT or REPEAT).
        const ggml_tensor * expected = right_cont ? right_cont : right_rep;
        if (!htp_dwconv1d_check_single_ref(graph, right_view, expected, mm_idx, nullptr)) return false;
    }
    // The reshape view [T_pad, 1, C, 1] holds the skipped pad_final storage;
    // its only consumer must be the IM2COL node.
    if (!htp_dwconv1d_check_single_ref(graph, xv, im, mm_idx, nullptr)) return false;

    out.present   = true;
    out.x_src     = x_orig;
    out.iw        = (uint32_t) x_orig->ne[0];
    out.pad_left  = left;
    out.pad_right = right;
    out.skip_idx  = std::move(skip);
    return true;
}

// Match tile_depthwise_filter_1d: REPEAT([K,1,C,1], reshape([K,1,1,1], weight))
// where both MATMUL/IM2COL consumers are the current fused chain and the
// weight is an F32 leaf readable as K contiguous floats.
static inline bool ggml_hexagon_match_dwconv1d_filter_tile(const ggml_cgraph * graph,
                                                           int mm_idx,
                                                           const ggml_tensor * im,
                                                           const ggml_tensor * f,
                                                           uint32_t kernel,
                                                           uint32_t channels,
                                                           struct htp_dwconv1d_filter_match & out) {
    out = htp_dwconv1d_filter_match{};
    if (!graph || !im || !f) return false;
    if (mm_idx <= 0 || mm_idx >= graph->n_nodes) return false;
    if (f->op != GGML_OP_REPEAT || f->view_src != nullptr) return false;
    if (f->type != GGML_TYPE_F32) return false;
    if (f->ne[0] != (int64_t) kernel || f->ne[1] != 1 || f->ne[2] != (int64_t) channels || f->ne[3] != 1) return false;
    if (f->nb[0] != sizeof(float)) return false;
    if (f->flags & GGML_TENSOR_FLAG_OUTPUT) return false;

    const ggml_tensor * base = f->src[0];
    if (!base || base->op != GGML_OP_RESHAPE || base->view_src == nullptr || base->view_offs != 0) return false;
    const ggml_tensor * root = base->src[0];
    if (!root || base->view_src != root) return false;
    if (root->op != GGML_OP_NONE) return false;  // persistent leaf weight only
    if (root->type != GGML_TYPE_F32) return false;
    if (root->ne[0] != (int64_t) kernel || root->ne[1] != 1 || root->ne[2] != 1 || root->ne[3] != 1) return false;
    if (root->nb[0] != sizeof(float) || root->nb[1] != (size_t) kernel * sizeof(float)) return false;
    if (base->type != GGML_TYPE_F32 || base->ne[0] != (int64_t) kernel || base->ne[1] != 1 ||
        base->ne[2] != 1 || base->ne[3] != 1) {
        return false;
    }
    if (base->nb[0] != sizeof(float)) return false;
    if (base->nb[1] != base->nb[0] * base->ne[0]) return false;

    const int rep_idx = htp_dwconv1d_find_node(graph, f);
    if (rep_idx < 0 || rep_idx >= mm_idx) return false;
    if (ggml_node_get_use_count(graph, rep_idx) != 2) return false;

    int refs_im = 0;
    int refs_mm = 0;
    for (int i = 0; i < graph->n_nodes; ++i) {
        const ggml_tensor * nd = graph->nodes[i];
        if (!nd || nd == f) continue;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (nd->src[s] != f) continue;
            if (nd == im && s == 0) {
                refs_im++;
            } else if (i == mm_idx && s == 1 && nd == graph->nodes[mm_idx]) {
                refs_mm++;
            } else {
                return false;
            }
        }
        if (nd->view_src == f && nd->src[0] != f) return false;
    }
    if (refs_im != 1 || refs_mm != 1) return false;

    out.present = true;
    out.f_src   = root;
    out.rep_idx = rep_idx;
    return true;
}

#endif  // GGML_HEXAGON_DWCONV1D_MATCH_H
