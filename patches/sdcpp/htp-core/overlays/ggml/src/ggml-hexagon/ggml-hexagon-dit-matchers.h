#pragma once

// Model-agnostic structural graph matchers for DiT modulation and hoisted
// RMSNorm+Modulate fusion on Hexagon HTP.
//
// Kept header-only with pure ggml dependencies so both ggml-hexagon.cpp and
// host unit tests (tools/imagegen/test_krea2_fusion.cpp) exercise the exact
// same production matching logic.

#include "ggml.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

static inline size_t ggml_hexagon_tensor_byte_span(const ggml_tensor * t) {
    if (!t || ggml_nelements(t) == 0) {
        return 0;
    }
    if (ggml_is_contiguous(t)) {
        return ggml_nbytes(t);
    }
    size_t max_off = 0;
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (t->ne[d] > 1) {
            max_off += static_cast<size_t>(t->ne[d] - 1) * t->nb[d];
        }
    }
    return max_off + ggml_type_size(t->type);
}

static inline bool ggml_hexagon_tensors_overlap_span(const ggml_tensor * a, const ggml_tensor * b) {
    if (!a || !b || !a->data || !b->data) {
        return false;
    }
    const size_t sa = ggml_hexagon_tensor_byte_span(a);
    const size_t sb = ggml_hexagon_tensor_byte_span(b);
    if (sa == 0 || sb == 0) {
        return false;
    }
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a->data);
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b->data);
    return (a0 < b0 + sb) && (b0 < a0 + sa);
}

// Returns true iff `op` is an in-place op directly aliasing `base` with zero
// offset and identical type, shape, stride, and contiguity.
static inline bool ggml_hexagon_is_inplace_on(const ggml_tensor * op,
                                              const ggml_tensor * base) {
    if (!op || !base || op == base) {
        return false;
    }
    return op->view_src == base &&
           op->view_offs == 0 &&
           op->type == base->type &&
           ggml_are_same_shape(op, base) &&
           ggml_are_same_stride(op, base) &&
           ggml_is_contiguous(op) &&
           ggml_is_contiguous(base);
}

// Strict identity-alias predicate: returns true iff `src` is `want` itself or
// a chain of pure non-computing identity views (NONE / VIEW / RESHAPE) of
// `want` with identical offset, type, shape, stride, and contiguity.
// Explicitly rejects compute ops (e.g. mul_inplace/add_inplace), transpose,
// permute, reshape to a different shape, and non-zero-offset slices.
static inline bool ggml_hexagon_is_identity_alias(const ggml_tensor * src,
                                                  const ggml_tensor * want,
                                                  const ggml_cgraph * graph = nullptr,
                                                  int first_uses = 1) {
    if (!src || !want) {
        return false;
    }
    if (src == want) {
        return true;
    }
    const ggml_tensor * cur = src;
    for (int depth = 0; depth < 8 && cur != nullptr; ++depth) {
        if (cur == want) {
            return true;
        }
        const bool is_pure_view = (cur->op == GGML_OP_NONE ||
                                   cur->op == GGML_OP_VIEW ||
                                   cur->op == GGML_OP_RESHAPE);
        if (!is_pure_view ||
            cur->view_src == nullptr ||
            cur->view_offs != want->view_offs ||
            cur->type != want->type ||
            !ggml_are_same_shape(cur, want) ||
            !ggml_are_same_stride(cur, want) ||
            !ggml_is_contiguous(cur) ||
            !ggml_is_contiguous(want)) {
            return false;
        }
        if (graph) {
            // Every skipped view must be private to the fused computation.
            const auto & visited = graph->visited_hash_set;
            const size_t pos = ggml_hash_find(&visited, cur);
            if ((cur->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
                pos == GGML_HASHSET_FULL || !ggml_bitset_get(visited.used, pos) ||
                graph->use_counts[pos] != (cur == src ? first_uses : 1)) {
                return false;
            }
        }
        if (cur->src[0] != nullptr) {
            cur = cur->src[0];
        } else if (cur->op == GGML_OP_NONE && cur->view_src == want) {
            return true;
        } else {
            return false;
        }
    }
    return cur == want;
}

static inline int ggml_hexagon_next_compute_node(const ggml_cgraph * graph, int idx) {
    for (int j = idx + 1; j < graph->n_nodes; j++) {
        if (!ggml_op_is_empty(graph->nodes[j]->op)) {
            return j;
        }
    }
    return -1;
}

// Generic structural matcher for affine row-broadcast modulation:
//   mul = x * scale; sum = x + mul; dst = sum + shift  ==  x * (1 + scale) + shift
// Matches purely on graph structure and operand shapes/aliasing without
// relying on model-specific tensor names.
struct htp_modulate_chain {
    ggml_tensor * mul = nullptr;
    ggml_tensor * sum = nullptr;
    ggml_tensor * dst = nullptr;
    const ggml_tensor * x = nullptr;
    const ggml_tensor * scale = nullptr;
    const ggml_tensor * shift = nullptr;
};

static inline bool ggml_hexagon_match_modulate_chain(const ggml_cgraph * graph, int i,
                                                     htp_modulate_chain & out) {
    out = htp_modulate_chain{};
    if (!graph || i < 0 || i + 2 >= graph->n_nodes) {
        return false;
    }
    const enum ggml_op seq[3] = { GGML_OP_MUL, GGML_OP_ADD, GGML_OP_ADD };
    if (!ggml_can_fuse(graph, i, seq, 3)) {
        return false;
    }

    auto * mul = graph->nodes[i];
    auto * sum = graph->nodes[i + 1];
    auto * dst = graph->nodes[i + 2];
    if (!mul || !sum || !dst || mul->view_src || sum->view_src || dst->view_src) {
        return false;
    }
    if (!mul->src[0] || !mul->src[1] || mul->src[0] == mul->src[1]) {
        return false;
    }
    if (!sum->src[0] || !sum->src[1] || sum->src[0] == sum->src[1]) {
        return false;
    }
    if (sum->src[0] != mul && sum->src[1] != mul) {
        return false;
    }
    const ggml_tensor * x = (sum->src[0] == mul) ? sum->src[1] : sum->src[0];
    if (!x || (mul->src[0] != x && mul->src[1] != x)) {
        return false;
    }
    const ggml_tensor * scale = (mul->src[0] == x) ? mul->src[1] : mul->src[0];
    if (!scale || scale == x) {
        return false;
    }
    if (!dst->src[0] || !dst->src[1] || dst->src[0] == dst->src[1]) {
        return false;
    }
    if (dst->src[0] != sum && dst->src[1] != sum) {
        return false;
    }
    const ggml_tensor * shift = (dst->src[0] == sum) ? dst->src[1] : dst->src[0];
    if (!shift || shift == sum) {
        return false;
    }
    if (ggml_n_dims(scale) != 1 || scale->ne[1] != 1 || scale->ne[2] != 1 || scale->ne[3] != 1 ||
        !ggml_are_same_shape(scale, shift) || scale->ne[0] != x->ne[0] ||
        !ggml_are_same_shape(x, sum) || !ggml_are_same_shape(x, dst)) {
        return false;
    }
    for (const auto * t : { x, scale, shift, static_cast<const ggml_tensor *>(dst) }) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
            return false;
        }
    }
    if (x->data != nullptr && scale->data != nullptr && x->data == scale->data) {
        return false;
    }
    if (dst->data != nullptr) {
        if (ggml_hexagon_tensors_overlap_span(dst, scale) ||
            ggml_hexagon_tensors_overlap_span(dst, shift)) {
            return false;
        }
        if (x->data != nullptr) {
            // Parallel row writes can reuse the exact input range. Partial aliasing can clobber an unread row.
            const auto input = reinterpret_cast<uintptr_t>(x->data);
            const auto output = reinterpret_cast<uintptr_t>(dst->data);
            if (input != output && std::max(input, output) - std::min(input, output) < ggml_nbytes(x)) {
                return false;
            }
        }
    }

    out.mul   = mul;
    out.sum   = sum;
    out.dst   = dst;
    out.x     = x;
    out.scale = scale;
    out.shift = shift;
    return true;
}

// Hoistable 1D side ops (e.g. shifted RMSNorm `scale + 1` via SCALE,
// modulation `vec + lin` via REPEAT/ADD) that DFS post-order emits between
// RMS_NORM, norm_mul, and modulate MUL/ADD. Hoisting them ahead of the fused
// kernel unlocks HTP_OP_RMS_NORM_MUL, HTP_OP_RMS_NORM_MUL_MODULATE, and
// HTP_OP_MOSS_GATE_RMS_MODULATE across DiT architectures without any new DSP
// opcode.
static inline bool ggml_hexagon_is_hoistable_1d_side_op(const ggml_tensor * t) {
    if (!t || (t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) return false;
    if (t->type != GGML_TYPE_F32 || t->view_src != nullptr || !ggml_is_contiguous(t)) return false;
    if (ggml_nelements(t) <= 0 || ggml_nelements(t) > 65536) return false;
    if (t->op == GGML_OP_SCALE || t->op == GGML_OP_REPEAT) {
        return t->src[0] != nullptr && t->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(t->src[0]);
    }
    if (t->op == GGML_OP_ADD) {
        return t->src[0] != nullptr && t->src[1] != nullptr &&
               t->src[0]->type == GGML_TYPE_F32 && t->src[1]->type == GGML_TYPE_F32 &&
               ggml_is_contiguous(t->src[0]) && ggml_is_contiguous(t->src[1]);
    }
    return false;
}

static inline bool ggml_hexagon_tensor_depends_on_any(const ggml_tensor * t,
                                                      const std::vector<const ggml_tensor *> & forbidden) {
    auto matches = [&](const ggml_tensor * x) {
        if (!x) return false;
        for (const ggml_tensor * f : forbidden) {
            if (!f) continue;
            if (x == f || x->view_src == f || (f->view_src && x == f->view_src)) {
                return true;
            }
        }
        return false;
    };
    if (matches(t) || matches(t->view_src)) return true;
    for (int s = 0; s < GGML_MAX_SRC; ++s) {
        if (matches(t->src[s])) return true;
    }
    return false;
}

static inline int ggml_hexagon_collect_side_ops_until(const ggml_cgraph * graph, int after_idx,
                                                      enum ggml_op target_op,
                                                      const std::vector<const ggml_tensor *> & forbidden,
                                                      std::vector<ggml_tensor *> & side_nodes,
                                                      size_t max_side) {
    int j = ggml_hexagon_next_compute_node(graph, after_idx);
    while (j >= 0 && graph->nodes[j]->op != target_op) {
        ggml_tensor * t = graph->nodes[j];
        if (side_nodes.size() >= max_side ||
            !ggml_hexagon_is_hoistable_1d_side_op(t) ||
            ggml_hexagon_tensor_depends_on_any(t, forbidden)) {
            return -1;
        }
        side_nodes.push_back(t);
        j = ggml_hexagon_next_compute_node(graph, j);
    }
    return j;
}

// Shared matcher for  RMSNorm  x0 = rms_norm(x); n = x0 * w (out-of-place or in-place on rms)
// followed by  modulate  m = n*scale; a = n + m; out = a + shift.
struct htp_rms_modulate_chain {
    ggml_tensor * rms      = nullptr;
    ggml_tensor * norm_mul = nullptr;
    ggml_tensor * mul_node = nullptr;
    ggml_tensor * sum_node = nullptr;
    ggml_tensor * dst      = nullptr;
    const ggml_tensor * w     = nullptr;
    const ggml_tensor * scale = nullptr;
    const ggml_tensor * shift = nullptr;
    std::vector<ggml_tensor *> side_nodes;
    int j_last = -1;
};

static inline bool ggml_hexagon_match_rms_norm_mul_modulate(
        const ggml_cgraph * graph, int i,
        htp_rms_modulate_chain & out,
        bool allow_hoist_side_ops = false,
        const std::vector<const ggml_tensor *> * extra_forbidden = nullptr) {
    out = htp_rms_modulate_chain{};
    if (!graph || i < 0 || i >= graph->n_nodes) return false;
    ggml_tensor * rms = graph->nodes[i];
    if (!rms || rms->op != GGML_OP_RMS_NORM || rms->view_src != nullptr) return false;

    std::vector<const ggml_tensor *> forbidden;
    if (extra_forbidden) {
        forbidden.insert(forbidden.end(), extra_forbidden->begin(), extra_forbidden->end());
    }
    forbidden.push_back(rms);

    int j_nw = -1;
    if (allow_hoist_side_ops) {
        j_nw = ggml_hexagon_collect_side_ops_until(graph, i, GGML_OP_MUL, forbidden, out.side_nodes, 2);
    } else {
        j_nw = ggml_hexagon_next_compute_node(graph, i);
    }
    if (j_nw < 0) return false;
    ggml_tensor * norm_mul = graph->nodes[j_nw];
    if (norm_mul->op != GGML_OP_MUL) return false;
    // norm_mul may be out-of-place or in-place strictly on rms (zero-offset, identical shape/stride).
    if (norm_mul->view_src != nullptr && !ggml_hexagon_is_inplace_on(norm_mul, rms)) {
        return false;
    }
    forbidden.push_back(norm_mul);

    int j_mul = -1;
    if (allow_hoist_side_ops) {
        j_mul = ggml_hexagon_collect_side_ops_until(graph, j_nw, GGML_OP_MUL, forbidden, out.side_nodes, 4);
    } else {
        j_mul = ggml_hexagon_next_compute_node(graph, j_nw);
    }
    if (j_mul < 0) return false;
    ggml_tensor * mul_node = graph->nodes[j_mul];
    if (mul_node->op != GGML_OP_MUL || mul_node->view_src != nullptr) return false;

    const int j_sum = ggml_hexagon_next_compute_node(graph, j_mul);
    const int j_dst = j_sum >= 0 ? ggml_hexagon_next_compute_node(graph, j_sum) : -1;
    if (j_dst < 0) return false;

    ggml_tensor * sum_node = graph->nodes[j_sum];
    ggml_tensor * dst_node = graph->nodes[j_dst];
    if (sum_node->op != GGML_OP_ADD || dst_node->op != GGML_OP_ADD ||
        sum_node->view_src != nullptr || dst_node->view_src != nullptr) {
        return false;
    }

    for (const ggml_tensor * t : { rms, norm_mul, mul_node, sum_node, dst_node }) {
        if ((t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) return false;
        // The intermediate norm/mul/add results must not be graph outputs.
        if (t != dst_node && (t->flags & GGML_TENSOR_FLAG_OUTPUT)) return false;
    }

    // These intermediates each feed a single path within the fusion.
    if (ggml_node_get_use_count(graph, i) != 1) return false;
    if (ggml_node_get_use_count(graph, j_mul) != 1) return false;
    if (ggml_node_get_use_count(graph, j_sum) != 1) return false;

    const ggml_tensor * x = rms->src[0];
    if (!x) return false;

    // n = rms_out * w.
    if (!norm_mul->src[0] || !norm_mul->src[1] || norm_mul->src[0] == norm_mul->src[1]) return false;
    const bool nw0_is_rms = ggml_hexagon_is_identity_alias(norm_mul->src[0], rms, graph);
    const bool nw1_is_rms = ggml_hexagon_is_identity_alias(norm_mul->src[1], rms, graph);
    if (nw0_is_rms == nw1_is_rms) return false;
    const ggml_tensor * n = norm_mul;
    const ggml_tensor * w = nw0_is_rms ? norm_mul->src[1] : norm_mul->src[0];
    if (!w) return false;

    // m = n * scale (out-of-place, non-view).
    if (!mul_node->src[0] || !mul_node->src[1] || mul_node->src[0] == mul_node->src[1]) return false;
    const bool m0_is_n = ggml_hexagon_is_identity_alias(mul_node->src[0], n);
    const bool m1_is_n = ggml_hexagon_is_identity_alias(mul_node->src[1], n);
    if (m0_is_n == m1_is_n) return false;
    const ggml_tensor * scale = m0_is_n ? mul_node->src[1] : mul_node->src[0];

    // a = n + m: require strictly distinct, mutually exclusive operand slots.
    if (!sum_node->src[0] || !sum_node->src[1] || sum_node->src[0] == sum_node->src[1]) return false;
    const bool sum_nm = ggml_hexagon_is_identity_alias(sum_node->src[0], n) &&
                        ggml_hexagon_is_identity_alias(sum_node->src[1], mul_node, graph);
    const bool sum_mn = ggml_hexagon_is_identity_alias(sum_node->src[0], mul_node, graph) &&
                        ggml_hexagon_is_identity_alias(sum_node->src[1], n);
    if (sum_nm == sum_mn) return false;

    const ggml_tensor * mul_n = mul_node->src[m0_is_n ? 0 : 1];
    const ggml_tensor * sum_n = sum_node->src[sum_nm ? 0 : 1];
    // A shared operand view accounts for both uses at its head and only
    // one use of n. All deeper views still have exactly one use.
    const bool shared_view = mul_n == sum_n && mul_n != n;
    if (ggml_node_get_use_count(graph, j_nw) != (shared_view ? 1 : 2)) return false;
    const int view_uses = shared_view ? 2 : 1;
    if (!ggml_hexagon_is_identity_alias(mul_n, n, graph, view_uses) ||
        !ggml_hexagon_is_identity_alias(sum_n, n, graph, view_uses)) return false;

    // out = a + shift
    if (!dst_node->src[0] || !dst_node->src[1] || dst_node->src[0] == dst_node->src[1]) return false;
    const bool d0_is_sum = ggml_hexagon_is_identity_alias(dst_node->src[0], sum_node, graph);
    const bool d1_is_sum = ggml_hexagon_is_identity_alias(dst_node->src[1], sum_node, graph);
    if (d0_is_sum == d1_is_sum) return false;
    const ggml_tensor * shift = d0_is_sum ? dst_node->src[1] : dst_node->src[0];

    // The modulate epilogue is a [dim] row broadcast, matched to the norm width.
    if (!scale || !shift || ggml_n_dims(scale) != 1 || !ggml_are_same_shape(scale, shift) || scale->ne[0] != x->ne[0]) {
        return false;
    }
    // The kernel stages scale/shift once per thread (row broadcast). The norm
    // weight is always the broadcast [dim] vector in this graph; reject anything else.
    if (w->ne[0] != x->ne[0] || w->ne[1] * w->ne[2] * w->ne[3] != 1) return false;
    for (const ggml_tensor * t : { x, w, scale, shift, static_cast<const ggml_tensor *>(dst_node) }) {
        if (!t || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) return false;
    }
    if (!ggml_are_same_shape(rms, dst_node) || !ggml_are_same_shape(mul_node, dst_node) ||
        !ggml_are_same_shape(sum_node, dst_node)) {
        return false;
    }

    // The single output write must not clobber a still-unread input row or 1D broadcast operand.
    if (dst_node->data != nullptr) {
        if (ggml_hexagon_tensors_overlap_span(dst_node, w) ||
            ggml_hexagon_tensors_overlap_span(dst_node, scale) ||
            ggml_hexagon_tensors_overlap_span(dst_node, shift)) {
            return false;
        }
        if (x->data != nullptr) {
            const auto input_addr  = reinterpret_cast<uintptr_t>(x->data);
            const auto output_addr = reinterpret_cast<uintptr_t>(dst_node->data);
            if (input_addr != output_addr &&
                std::max(input_addr, output_addr) - std::min(input_addr, output_addr) < ggml_nbytes(x)) {
                return false;
            }
        }
    }

    out.rms      = rms;
    out.norm_mul = norm_mul;
    out.mul_node = mul_node;
    out.sum_node = sum_node;
    out.dst      = dst_node;
    out.w        = w;
    out.scale    = scale;
    out.shift    = shift;
    out.j_last   = j_dst;
    return true;
}

// Standalone hoisted RMS_NORM -> [SCALE] -> MUL (e.g. shifted RMSNorm weight
// scaling in qnorm/knorm/text blocks) reusing HTP_OP_RMS_NORM_MUL.
struct htp_rms_norm_mul_hoisted_chain {
    ggml_tensor * rms      = nullptr;
    ggml_tensor * scale_op = nullptr;
    ggml_tensor * norm_mul = nullptr;
    const ggml_tensor * x  = nullptr;
    const ggml_tensor * w  = nullptr;
    int j_nw = -1;
};

static inline bool ggml_hexagon_match_rms_norm_mul_hoisted(const ggml_cgraph * graph, int i,
                                                           htp_rms_norm_mul_hoisted_chain & out) {
    out = htp_rms_norm_mul_hoisted_chain{};
    if (!graph || i < 0 || i >= graph->n_nodes) return false;
    ggml_tensor * rms = graph->nodes[i];
    if (!rms || rms->op != GGML_OP_RMS_NORM || rms->view_src != nullptr) return false;
    if ((rms->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || (rms->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) return false;
    if (ggml_node_get_use_count(graph, i) != 1) return false;

    const int j_scale = ggml_hexagon_next_compute_node(graph, i);
    const int j_nw    = j_scale >= 0 ? ggml_hexagon_next_compute_node(graph, j_scale) : -1;
    if (j_nw < 0) return false;

    ggml_tensor * scale_op = graph->nodes[j_scale];
    ggml_tensor * norm_mul = graph->nodes[j_nw];
    if (scale_op->op != GGML_OP_SCALE || norm_mul->op != GGML_OP_MUL) return false;
    if (!ggml_hexagon_is_hoistable_1d_side_op(scale_op)) return false;
    if (ggml_hexagon_tensor_depends_on_any(scale_op, { rms })) return false;
    if ((norm_mul->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) return false;
    // norm_mul may be out-of-place or in-place strictly on rms (zero-offset, identical shape/stride).
    if (norm_mul->view_src != nullptr && !ggml_hexagon_is_inplace_on(norm_mul, rms)) {
        return false;
    }

    if (!norm_mul->src[0] || !norm_mul->src[1] || norm_mul->src[0] == norm_mul->src[1]) return false;
    const bool nw0_is_rms = ggml_hexagon_is_identity_alias(norm_mul->src[0], rms, graph);
    const bool nw1_is_rms = ggml_hexagon_is_identity_alias(norm_mul->src[1], rms, graph);
    if (nw0_is_rms == nw1_is_rms) return false;
    const ggml_tensor * x = rms->src[0];
    const ggml_tensor * w = nw0_is_rms ? norm_mul->src[1] : norm_mul->src[0];
    if (!x || !w) return false;
    if (!ggml_hexagon_is_identity_alias(w, scale_op, graph)) return false;
    if (x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || norm_mul->type != GGML_TYPE_F32) return false;
    if (x->nb[0] != sizeof(float) || norm_mul->nb[0] != sizeof(float) || !ggml_is_contiguous(w)) return false;
    if (x->ne[0] != w->ne[0] || !ggml_are_same_shape(x, norm_mul)) return false;
    if (w->ne[1] * w->ne[2] * w->ne[3] != 1) return false;
    if (norm_mul->data != nullptr) {
        if (ggml_hexagon_tensors_overlap_span(norm_mul, w)) {
            return false;
        }
        if (x->data != nullptr) {
            if (x->data == norm_mul->data) {
                if (!ggml_are_same_stride(x, norm_mul)) {
                    return false;
                }
            } else if (ggml_hexagon_tensors_overlap_span(x, norm_mul)) {
                return false;
            }
        }
    }

    out.rms      = rms;
    out.scale_op = scale_op;
    out.norm_mul = norm_mul;
    out.x        = x;
    out.w        = w;
    out.j_nw     = j_nw;
    return true;
}
