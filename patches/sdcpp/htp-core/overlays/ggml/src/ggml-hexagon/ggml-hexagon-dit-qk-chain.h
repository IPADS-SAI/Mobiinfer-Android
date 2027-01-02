// Structural matcher for the MiniMax-H3 DiT attention projection chain.
//
// The DiT attention block builds:
//   MUL_MAT(qkv_proj) -> three CONT chunk copies [q|k|v]
//   -> per-section reshape [head_dim, n_heads, m]
//   -> RMS_NORM + in-place MUL(weight) on q and k
//   -> partial non-interleaved ROPE_APPLY on the first rot_dim dims
//      -> tail slice permute + CONT + reshape -> CONCAT(rotated, tail)
//   -> SCALE(kv_scale) + CPY(F16) on k
//   -> SCALE(kv_scale) + PERMUTE + CPY(F16) on v
// The matcher verifies every tensor shape/stride/use and records the compute
// nodes that a single fused HMX epilogue replaces. It only uses ggml tensor
// metadata and never mutates the graph; any mismatch fails closed.

#ifndef GGML_HEXAGON_DIT_QK_CHAIN_H
#define GGML_HEXAGON_DIT_QK_CHAIN_H

#include <stdint.h>
#include <string.h>

#include <algorithm>
#include <vector>

#include "ggml.h"
#include "ggml-impl.h"

struct htp_dit_qk_chain {
    ggml_tensor * qkv = nullptr;
    ggml_tensor * weight = nullptr;
    ggml_tensor * act = nullptr;
    ggml_tensor * w_q = nullptr;
    ggml_tensor * w_k = nullptr;
    ggml_tensor * pe = nullptr;
    ggml_tensor * pe_root = nullptr;
    ggml_tensor * q_out = nullptr;
    ggml_tensor * k_out = nullptr;
    ggml_tensor * v_out = nullptr;
    std::vector<int> chain_nodes;     // compute nodes replaced by the fused op
    std::vector<const ggml_tensor *> chain_tensors; // every produced/consumed chain tensor
    int i_qkv = -1;
    int j_last = -1;
    int dim = 0;
    int head_dim = 0;
    int n_heads = 0;
    int m = 0;
    int half_dim = 0;
    uint32_t eps_bits = 0;
    uint32_t scale_bits = 0;
    float scale = 1.0f;
};

static inline int htp_dit_find_producer(const ggml_cgraph * graph, const ggml_tensor * t) {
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

static inline bool htp_dit_node_uses(const ggml_tensor * n, const ggml_tensor * t) {
    if (!n || !t) return false;
    if (n->view_src == t) return true;
    for (int s = 0; s < GGML_MAX_SRC; ++s) {
        if (n->src[s] == t) return true;
    }
    return false;
}

static inline std::vector<int> htp_dit_tensor_refs(const ggml_cgraph * graph, const ggml_tensor * t) {
    std::vector<int> out;
    if (!graph || !t) return out;
    for (int j = 0; j < graph->n_nodes; ++j) {
        const ggml_tensor * n = graph->nodes[j];
        if (!n || n == t) continue;
        if (htp_dit_node_uses(n, t)) out.push_back(j);
    }
    return out;
}

static inline bool htp_dit_refs_eq(const ggml_cgraph * graph, const ggml_tensor * t,
                                   std::vector<int> allowed) {
    std::vector<int> refs = htp_dit_tensor_refs(graph, t);
    if (refs.size() != allowed.size()) return false;
    for (int idx : refs) {
        if (std::find(allowed.begin(), allowed.end(), idx) == allowed.end()) return false;
    }
    return true;
}

static inline bool htp_dit_is_compute_node(const ggml_tensor * t) {
    return t != nullptr && !ggml_op_is_empty(t->op) &&
           (t->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
           (t->flags & GGML_TENSOR_FLAG_OUTPUT) == 0;
}

static inline bool htp_dit_shape2(const ggml_tensor * t, int64_t n0, int64_t n1) {
    return t->ne[0] == n0 && t->ne[1] == n1 && t->ne[2] == 1 && t->ne[3] == 1;
}

static inline bool htp_dit_shape3(const ggml_tensor * t, int64_t n0, int64_t n1, int64_t n2) {
    return t->ne[0] == n0 && t->ne[1] == n1 && t->ne[2] == n2 && t->ne[3] == 1;
}

static inline bool htp_dit_f32_contig_nb(const ggml_tensor * t, int64_t n0, int64_t n1, int64_t n2) {
    if (!t || t->type != GGML_TYPE_F32) return false;
    if (!htp_dit_shape3(t, n0, n1, n2)) return false;
    if (t->nb[0] != sizeof(float)) return false;
    if (t->nb[1] != (size_t) n0 * sizeof(float)) return false;
    if (t->nb[2] != (size_t) n0 * (size_t) n1 * sizeof(float)) return false;
    if (t->nb[3] != (size_t) n0 * (size_t) n1 * (size_t) n2 * sizeof(float)) return false;
    return true;
}

static inline bool htp_dit_f16_contig_nb(const ggml_tensor * t, int64_t n0, int64_t n1, int64_t n2) {
    if (!t || t->type != GGML_TYPE_F16) return false;
    if (!htp_dit_shape3(t, n0, n1, n2)) return false;
    if (t->nb[0] != sizeof(ggml_fp16_t)) return false;
    if (t->nb[1] != (size_t) n0 * sizeof(ggml_fp16_t)) return false;
    if (t->nb[2] != (size_t) n0 * (size_t) n1 * sizeof(ggml_fp16_t)) return false;
    if (t->nb[3] != (size_t) n0 * (size_t) n1 * (size_t) n2 * sizeof(ggml_fp16_t)) return false;
    return true;
}

static inline bool htp_dit_match_qk_chain(const ggml_cgraph * graph, int i, htp_dit_qk_chain & out) {
    out = {};
    if (!graph || i < 0 || i >= graph->n_nodes) return false;

    ggml_tensor * qkv = graph->nodes[i];
    if (!qkv || qkv->op != GGML_OP_MUL_MAT) return false;
    if ((qkv->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || (qkv->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) return false;
    if (qkv->view_src != nullptr || qkv->view_offs != 0 || qkv->type != GGML_TYPE_F32) return false;
    if (qkv->ne[0] <= 0 || qkv->ne[0] % 3 != 0 || qkv->ne[1] <= 0 || qkv->ne[2] != 1 || qkv->ne[3] != 1) return false;
    if (qkv->nb[0] != sizeof(float) || qkv->nb[1] != (size_t) qkv->ne[0] * sizeof(float)) return false;
    if (qkv->nb[2] < qkv->nb[1] * (size_t) qkv->ne[1]) return false;
    if (qkv->ne[0] > 2147483647 / 8 || qkv->ne[1] > 2147483647) return false;
    const int dim = (int) (qkv->ne[0] / 3);
    const int m   = (int) qkv->ne[1];
    if (dim <= 0 || m <= 0) return false;

    const ggml_tensor * weight = qkv->src[0];
    const ggml_tensor * act    = qkv->src[1];
    if (!weight || !act) return false;
    for (int s = 2; s < GGML_MAX_SRC; ++s) {
        if (qkv->src[s]) return false;
    }
    if (weight->view_src != nullptr || weight->view_offs != 0) return false;
    if (weight->ne[0] <= 0 || weight->ne[0] % 32 != 0 || weight->ne[1] != qkv->ne[0] ||
        weight->ne[2] != 1 || weight->ne[3] != 1) {
        return false;
    }
    if (weight->nb[1] > (size_t) 2147483647) return false;
    if (act->type != GGML_TYPE_F32 && act->type != GGML_TYPE_F16) return false;
    if (act->ne[0] != weight->ne[0] || act->ne[1] != qkv->ne[1] || act->ne[2] != 1 || act->ne[3] != 1) return false;
    const size_t act_elem = ggml_type_size(act->type);
    if (act->nb[0] != act_elem || act->nb[1] % act_elem != 0) return false;
    if (act->nb[1] / act_elem < (size_t) act->ne[0] || act->nb[1] / act_elem > (size_t) 2147483647) return false;

    // --- three CONT chunk copies of qkv -----------------------------------
    const ggml_tensor * chunk_cont[3] = { nullptr, nullptr, nullptr };
    const ggml_tensor * chunk_view[3] = { nullptr, nullptr, nullptr };
    int chunk_idx[3] = { -1, -1, -1 };
    int qkv_refs = 0;
    for (int j = 0; j < graph->n_nodes; ++j) {
        const ggml_tensor * n = graph->nodes[j];
        if (!n) return false;
        if (htp_dit_node_uses(n, qkv)) qkv_refs++;
        if (n == qkv || n->op != GGML_OP_CONT) continue;
        if (!htp_dit_is_compute_node(n) || n->view_src != nullptr || n->view_offs != 0) continue;
        if (n->type != GGML_TYPE_F32 || !htp_dit_f32_contig_nb(n, dim, m, 1)) continue;
        const ggml_tensor * v = n->src[0];
        if (!v || v->op != GGML_OP_VIEW || v->view_src != qkv || v->src[0] != qkv ||
            v->type != GGML_TYPE_F32 || (v->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            continue;
        }
        if (!htp_dit_shape2(v, dim, m)) continue;
        if (v->nb[0] != sizeof(float) || v->nb[1] != qkv->nb[1] ||
            v->nb[2] != qkv->nb[2] || v->nb[3] != qkv->nb[3]) {
            continue;
        }
        if (v->view_offs % ((size_t) dim * sizeof(float)) != 0) continue;
        const int sec = (int) (v->view_offs / ((size_t) dim * sizeof(float)));
        if (sec < 0 || sec > 2 || v->view_offs != (size_t) sec * (size_t) dim * sizeof(float)) continue;
        if (chunk_idx[sec] >= 0) return false;
        chunk_cont[sec] = n;
        chunk_view[sec] = v;
        chunk_idx[sec]  = j;
    }
    if (chunk_idx[0] < 0 || chunk_idx[1] < 0 || chunk_idx[2] < 0) return false;
    if (qkv_refs != 3) return false;
    int chunk_view_idx[3] = { -1, -1, -1 };
    for (int s = 0; s < 3; ++s) {
        chunk_view_idx[s] = htp_dit_find_producer(graph, chunk_view[s]);
        if (chunk_view_idx[s] < 0) return false;
        if (!htp_dit_refs_eq(graph, chunk_view[s], { chunk_idx[s] })) return false;
    }
    if (!htp_dit_refs_eq(graph, qkv, { chunk_view_idx[0], chunk_view_idx[1], chunk_view_idx[2] })) {
        return false;
    }

    // --- per-section RMS_NORM + in-place MUL(weight) ----------------------
    struct norm_plan {
        ggml_tensor * reshape_in = nullptr;
        ggml_tensor * rms = nullptr;
        ggml_tensor * mul = nullptr;
        ggml_tensor * weight = nullptr;
        int reshape_idx = -1;
        int rms_idx = -1;
        int mul_idx = -1;
        uint32_t eps_bits = 0;
    };
    auto find_norm = [&](const ggml_tensor * cont, int cont_idx, norm_plan & p) -> bool {
        p = {};
        int found_rms = 0;
        for (int j = 0; j < graph->n_nodes; ++j) {
            const ggml_tensor * r = graph->nodes[j];
            if (!r || r->op != GGML_OP_RMS_NORM || !htp_dit_is_compute_node(r)) continue;
            const ggml_tensor * in = r->src[0];
            if (!in || in->op != GGML_OP_RESHAPE || in->view_src != cont || in->src[0] != cont ||
                in->view_offs != 0 || in->type != GGML_TYPE_F32 || (in->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
                continue;
            }
            if (found_rms) return false;
            found_rms = 1;
            p.reshape_in = const_cast<ggml_tensor *>(in);
            p.reshape_idx = htp_dit_find_producer(graph, in);
            p.rms = const_cast<ggml_tensor *>(r);
            p.rms_idx = j;
        }
        if (!p.rms || p.reshape_idx < 0) return false;
        if (p.rms->view_src != nullptr || p.rms->view_offs != 0 || p.rms->type != GGML_TYPE_F32) return false;
        for (int s = 1; s < GGML_MAX_SRC; ++s) {
            if (p.rms->src[s]) return false;
        }
        memcpy(&p.eps_bits, p.rms->op_params, sizeof(p.eps_bits));
        int found_mul = 0;
        for (int j = 0; j < graph->n_nodes; ++j) {
            const ggml_tensor * mn = graph->nodes[j];
            if (!mn || mn->op != GGML_OP_MUL || !htp_dit_is_compute_node(mn)) continue;
            if (mn->view_src != p.rms || mn->view_offs != 0 || mn->src[0] != p.rms) continue;
            if (found_mul) return false;
            found_mul = 1;
            p.mul = const_cast<ggml_tensor *>(mn);
            p.mul_idx = j;
        }
        if (!p.mul) return false;
        if (p.mul->type != GGML_TYPE_F32) return false;
        for (int s = 2; s < GGML_MAX_SRC; ++s) {
            if (p.mul->src[s]) return false;
        }
        const ggml_tensor * w = p.mul->src[1];
        if (!w || w->type != GGML_TYPE_F32 || w->view_src != nullptr || w->view_offs != 0 ||
            w->op != GGML_OP_NONE) {
            return false;
        }
        if (w->ne[1] != 1 || w->ne[2] != 1 || w->ne[3] != 1 || w->nb[0] != sizeof(float) ||
            !ggml_is_contiguous(w)) {
            return false;
        }
        p.weight = const_cast<ggml_tensor *>(w);
        (void) cont_idx;
        return true;
    };

    norm_plan nq, nk;
    if (!find_norm(chunk_cont[0], chunk_idx[0], nq)) return false;
    if (!find_norm(chunk_cont[1], chunk_idx[1], nk)) return false;

    const int64_t hd64 = nq.rms->ne[0];
    // The F16 k/v row store uses aligned HVX stores for even vector counts;
    // head_dim 96 would land odd rows on 64B boundaries, so only the
    // 128B-row-aligned head widths are accepted (fail-closed otherwise).
    if (hd64 != 32 && hd64 != 64 && hd64 != 128) return false;
    const int head_dim = (int) hd64;
    if (dim % head_dim != 0) return false;
    const int n_heads = dim / head_dim;
    if (n_heads <= 0) return false;
    if (!htp_dit_f32_contig_nb(nq.rms, head_dim, n_heads, m)) return false;
    if (!htp_dit_f32_contig_nb(nk.rms, head_dim, n_heads, m)) return false;
    if (!htp_dit_f32_contig_nb(nq.mul, head_dim, n_heads, m)) return false;
    if (!htp_dit_f32_contig_nb(nk.mul, head_dim, n_heads, m)) return false;
    if (!htp_dit_f32_contig_nb(nq.reshape_in, head_dim, n_heads, m)) return false;
    if (!htp_dit_f32_contig_nb(nk.reshape_in, head_dim, n_heads, m)) return false;
    if (nq.weight->ne[0] != head_dim || nk.weight->ne[0] != head_dim) return false;
    if (nq.weight == nk.weight) return false;
    if (nq.eps_bits != nk.eps_bits) return false;
    // The in-place MUL view keeps the RMS output strides; it is a view of the RMS tensor.
    if (nq.mul->view_src != nq.rms || nk.mul->view_src != nk.rms) return false;
    for (int d = 0; d < 4; ++d) {
        if (nq.mul->ne[d] != nq.rms->ne[d] || nq.mul->nb[d] != nq.rms->nb[d]) return false;
        if (nk.mul->ne[d] != nk.rms->ne[d] || nk.mul->nb[d] != nk.rms->nb[d]) return false;
    }
    if (!htp_dit_refs_eq(graph, nq.reshape_in, { nq.rms_idx }) ||
        !htp_dit_refs_eq(graph, nk.reshape_in, { nk.rms_idx })) {
        return false;
    }
    if (!htp_dit_refs_eq(graph, chunk_cont[0], { nq.reshape_idx }) ||
        !htp_dit_refs_eq(graph, chunk_cont[1], { nk.reshape_idx })) {
        return false;
    }

    // --- partial RoPE + tail permute/CONT/reshape + CONCAT ----------------
    struct rope_plan {
        ggml_tensor * slice_rot = nullptr;
        ggml_tensor * cont_rot = nullptr;        // optional CONT(VIEW) when #815 is not applied
        ggml_tensor * rope = nullptr;
        ggml_tensor * pe = nullptr;
        ggml_tensor * slice_tail = nullptr;
        ggml_tensor * cont_slice_tail = nullptr; // optional CONT(VIEW) when #815 is not applied
        ggml_tensor * perm_tail = nullptr;
        ggml_tensor * cont_tail = nullptr;
        ggml_tensor * reshape_tail = nullptr;
        ggml_tensor * concat = nullptr;
        int slice_rot_idx = -1;
        int cont_rot_idx = -1;
        int rope_idx = -1;
        int slice_tail_idx = -1;
        int cont_slice_tail_idx = -1;
        int perm_tail_idx = -1;
        int cont_tail_idx = -1;
        int reshape_tail_idx = -1;
        int concat_idx = -1;
        int half_dim = 0;
    };
    auto match_rope = [&](const ggml_tensor * mul, int mul_idx, const ggml_tensor * rms,
                          rope_plan & p) -> bool {
        p = {};
        int found_rope = 0;
        for (int j = 0; j < graph->n_nodes; ++j) {
            const ggml_tensor * r = graph->nodes[j];
            if (!r || r->op != GGML_OP_ROPE_APPLY || !htp_dit_is_compute_node(r)) continue;
            const ggml_tensor * rin = r->src[0];
            const ggml_tensor * s = nullptr;
            const ggml_tensor * cr = nullptr;
            if (rin && rin->op == GGML_OP_CONT && htp_dit_is_compute_node(rin) &&
                rin->view_src == nullptr && rin->view_offs == 0 && !rin->src[1] && !rin->src[2] && !rin->src[3]) {
                cr = rin;
                s  = rin->src[0];
            } else {
                s = rin;
            }
            if (!s || s->op != GGML_OP_VIEW || s->src[0] != mul || s->view_src != rms ||
                s->view_offs != 0 || s->type != GGML_TYPE_F32 || (s->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
                continue;
            }
            if (found_rope) return false;
            found_rope = 1;
            p.slice_rot = const_cast<ggml_tensor *>(s);
            p.slice_rot_idx = htp_dit_find_producer(graph, s);
            if (cr) {
                p.cont_rot = const_cast<ggml_tensor *>(cr);
                p.cont_rot_idx = htp_dit_find_producer(graph, cr);
            }
            p.rope = const_cast<ggml_tensor *>(r);
            p.rope_idx = j;
        }
        if (!p.rope) return false;
        if (p.slice_rot_idx < 0) return false;
        if (p.cont_rot && p.cont_rot_idx < 0) return false;
        const ggml_tensor * r = p.rope;
        if (r->view_src != nullptr || r->view_offs != 0 || r->type != GGML_TYPE_F32) return false;
        if (r->src[0] != (p.cont_rot ? p.cont_rot : p.slice_rot) || !r->src[1]) return false;
        if (r->src[2] || r->src[3]) return false;
        int32_t interleaved = 0;
        memcpy(&interleaved, r->op_params, sizeof(interleaved));
        if (interleaved != 0) return false;
        const int64_t rot64 = r->ne[0];
        if (rot64 <= 0 || rot64 % 2 != 0 || rot64 >= head_dim) return false;
        if (p.slice_rot->ne[0] != rot64 || p.slice_rot->ne[1] != n_heads || p.slice_rot->ne[2] != m ||
            p.slice_rot->ne[3] != 1) {
            return false;
        }
        if (!htp_dit_shape3(r, rot64, m, n_heads)) return false;
        if (r->nb[0] != sizeof(float) || r->nb[1] != (size_t) rot64 * sizeof(float) ||
            r->nb[2] != (size_t) rot64 * (size_t) m * sizeof(float) ||
            r->nb[3] != (size_t) rot64 * (size_t) m * (size_t) n_heads * sizeof(float)) {
            return false;
        }
        if (p.slice_rot->nb[0] != sizeof(float) || p.slice_rot->nb[1] != mul->nb[1] ||
            p.slice_rot->nb[2] != mul->nb[2] || p.slice_rot->nb[3] != mul->nb[3]) {
            return false;
        }
        const int64_t half64 = rot64 / 2;
        if (half64 <= 0 || half64 > 64 || ((half64 + 31) / 32) > 2) return false;
        const ggml_tensor * pe = r->src[1];
        if (!pe || pe->type != GGML_TYPE_F32) return false;
        if (pe->ne[0] != 2 || pe->ne[1] != 2 || pe->ne[2] != half64 || pe->ne[3] != m) return false;
        if (pe->nb[0] != sizeof(float) || pe->nb[1] != 2 * sizeof(float) ||
            pe->nb[2] != 4 * sizeof(float) ||
            pe->nb[3] != (size_t) 4 * (size_t) half64 * sizeof(float)) {
            return false;
        }
        p.pe = const_cast<ggml_tensor *>(pe);
        p.half_dim = (int) half64;
        // The two graph nodes that use the normalized tensor must be the two slice views,
        // both taking it from the same in-place MUL output.
        if (p.cont_rot) {
            if (!htp_dit_f32_contig_nb(p.cont_rot, rot64, n_heads, m)) return false;
            if (!htp_dit_refs_eq(graph, p.slice_rot, { p.cont_rot_idx })) return false;
            if (!htp_dit_refs_eq(graph, p.cont_rot, { p.rope_idx })) return false;
        } else {
            if (!htp_dit_refs_eq(graph, p.slice_rot, { p.rope_idx })) return false;
        }

        // Unique CONCAT consuming the rotated tensor.
        int found_concat = 0;
        for (int j = 0; j < graph->n_nodes; ++j) {
            const ggml_tensor * c = graph->nodes[j];
            if (!c || c->op != GGML_OP_CONCAT || !htp_dit_is_compute_node(c)) continue;
            if (c->src[0] != p.rope) continue;
            if (found_concat) return false;
            found_concat = 1;
            p.concat = const_cast<ggml_tensor *>(c);
            p.concat_idx = j;
        }
        if (!p.concat) return false;
        const ggml_tensor * c = p.concat;
        int32_t dim_param = -1;
        memcpy(&dim_param, c->op_params, sizeof(dim_param));
        if (dim_param != 0) return false;
        if (c->view_src != nullptr || c->view_offs != 0 || c->src[2] || c->src[3]) return false;
        if (!htp_dit_f32_contig_nb(c, head_dim, m, n_heads)) return false;
        if (!htp_dit_refs_eq(graph, p.rope, { p.concat_idx })) return false;

        // Tail chain: CONCAT src[1] = RESHAPE(CONT(PERMUTE(slice_tail))).
        const ggml_tensor * tr = c->src[1];
        if (!tr || tr->op != GGML_OP_RESHAPE || tr->src[0] == nullptr || tr->view_src != tr->src[0] ||
            tr->view_offs != 0 || tr->type != GGML_TYPE_F32 || (tr->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            return false;
        }
        const int64_t tail64 = head_dim - rot64;
        if (!htp_dit_shape3(tr, tail64, m, n_heads)) return false;
        if (tr->nb[0] != sizeof(float) || tr->nb[1] != (size_t) tail64 * sizeof(float) ||
            tr->nb[2] != (size_t) tail64 * (size_t) m * sizeof(float) ||
            tr->nb[3] != (size_t) tail64 * (size_t) m * (size_t) n_heads * sizeof(float)) {
            return false;
        }
        p.reshape_tail = const_cast<ggml_tensor *>(tr);
        p.reshape_tail_idx = htp_dit_find_producer(graph, tr);
        if (p.reshape_tail_idx < 0) return false;
        const ggml_tensor * tc = tr->src[0];
        if (!tc || tc->op != GGML_OP_CONT || !htp_dit_is_compute_node(tc) ||
            tc->view_src != nullptr || tc->view_offs != 0 || tc->src[1] || tc->src[2] || tc->src[3]) {
            return false;
        }
        if (!htp_dit_f32_contig_nb(tc, tail64, m, n_heads)) return false;
        p.cont_tail = const_cast<ggml_tensor *>(tc);
        p.cont_tail_idx = htp_dit_find_producer(graph, tc);
        if (p.cont_tail_idx < 0) return false;
        const ggml_tensor * tp = tc->src[0];
        if (!tp || tp->op != GGML_OP_PERMUTE || tp->src[0] == nullptr || tp->src[1] ||
            tp->type != GGML_TYPE_F32 || (tp->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            return false;
        }
        if (!htp_dit_shape3(tp, tail64, m, n_heads)) return false;
        int32_t axes[4] = { 0, 0, 0, 0 };
        memcpy(axes, tp->op_params, sizeof(axes));
        if (axes[0] != 0 || axes[1] != 2 || axes[2] != 1 || axes[3] != 3) return false;
        p.perm_tail = const_cast<ggml_tensor *>(tp);
        p.perm_tail_idx = htp_dit_find_producer(graph, tp);
        if (p.perm_tail_idx < 0) return false;
        const ggml_tensor * tpin = tp->src[0];
        const ggml_tensor * ts = nullptr;
        const ggml_tensor * cts = nullptr;
        if (tpin && tpin->op == GGML_OP_CONT && htp_dit_is_compute_node(tpin) &&
            tpin->view_src == nullptr && tpin->view_offs == 0 && !tpin->src[1] && !tpin->src[2] && !tpin->src[3]) {
            cts = tpin;
            ts  = tpin->src[0];
            if (tp->view_src != cts || tp->view_offs != 0) return false;
            if (!htp_dit_f32_contig_nb(cts, tail64, n_heads, m)) return false;
            if (tp->nb[0] != sizeof(float) || tp->nb[1] != cts->nb[2] ||
                tp->nb[2] != cts->nb[1] || tp->nb[3] != cts->nb[3]) {
                return false;
            }
            p.cont_slice_tail = const_cast<ggml_tensor *>(cts);
            p.cont_slice_tail_idx = htp_dit_find_producer(graph, cts);
            if (p.cont_slice_tail_idx < 0) return false;
        } else {
            ts = tpin;
            if (tp->view_src != rms || tp->view_offs != (size_t) rot64 * sizeof(float)) return false;
            if (tp->nb[0] != sizeof(float) || tp->nb[1] != mul->nb[2] ||
                tp->nb[2] != mul->nb[1] || tp->nb[3] != mul->nb[3]) {
                return false;
            }
        }
        if (!ts || ts->op != GGML_OP_VIEW || ts->src[0] != mul || ts->view_src != rms ||
            ts->view_offs != (size_t) rot64 * sizeof(float) || ts->type != GGML_TYPE_F32 ||
            (ts->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            return false;
        }
        if (!htp_dit_shape3(ts, tail64, n_heads, m)) return false;
        if (ts->nb[0] != sizeof(float) || ts->nb[1] != mul->nb[1] ||
            ts->nb[2] != mul->nb[2] || ts->nb[3] != mul->nb[3]) {
            return false;
        }
        p.slice_tail = const_cast<ggml_tensor *>(ts);
        p.slice_tail_idx = htp_dit_find_producer(graph, ts);
        if (p.slice_tail_idx < 0) return false;
        if (!htp_dit_refs_eq(graph, tr, { p.concat_idx })) return false;
        if (!htp_dit_refs_eq(graph, tc, { p.reshape_tail_idx })) return false;
        if (!htp_dit_refs_eq(graph, tp, { p.cont_tail_idx })) return false;
        if (cts) {
            if (!htp_dit_refs_eq(graph, ts, { p.cont_slice_tail_idx })) return false;
            if (!htp_dit_refs_eq(graph, cts, { p.perm_tail_idx })) return false;
        } else {
            if (!htp_dit_refs_eq(graph, ts, { p.perm_tail_idx })) return false;
        }
        // The in-place MUL tensor is consumed only by the two sliced views.
        if (!htp_dit_refs_eq(graph, mul, { p.slice_rot_idx, p.slice_tail_idx })) return false;
        // The RMS output is referenced by the MUL view and the collapsed slice/permute views.
        if (cts) {
            if (!htp_dit_refs_eq(graph, rms, { mul_idx, p.slice_rot_idx, p.slice_tail_idx })) return false;
        } else {
            if (!htp_dit_refs_eq(graph, rms, { mul_idx, p.slice_rot_idx, p.slice_tail_idx, p.perm_tail_idx })) return false;
        }
        return true;
    };

    rope_plan rq, rk;
    if (!match_rope(nq.mul, nq.mul_idx, nq.rms, rq)) return false;
    if (!match_rope(nk.mul, nk.mul_idx, nk.rms, rk)) return false;
    if (rq.half_dim != rk.half_dim) return false;
    if (rq.pe != rk.pe) return false;
    const int half_dim = rq.half_dim;

    // --- SCALE + CPY(F16) on k --------------------------------------------
    struct scale_cast_plan {
        ggml_tensor * scale = nullptr;
        ggml_tensor * cast = nullptr;
        int scale_idx = -1;
        int cast_idx = -1;
        uint32_t scale_bits = 0;
        float scale_val = 1.0f;
    };
    auto match_scale_cast = [&](const ggml_tensor * concat, int concat_idx, scale_cast_plan & p) -> bool {
        p = {};
        int found_scale = 0;
        for (int j = 0; j < graph->n_nodes; ++j) {
            const ggml_tensor * s = graph->nodes[j];
            if (!s || s->op != GGML_OP_SCALE || !htp_dit_is_compute_node(s)) continue;
            if (s->src[0] != concat) continue;
            if (found_scale) return false;
            found_scale = 1;
            p.scale = const_cast<ggml_tensor *>(s);
            p.scale_idx = j;
        }
        if (!p.scale) return false;
        if (p.scale->view_src != nullptr || p.scale->view_offs != 0 || p.scale->type != GGML_TYPE_F32 ||
            p.scale->src[1] || p.scale->src[2] || p.scale->src[3]) {
            return false;
        }
        if (!htp_dit_f32_contig_nb(p.scale, head_dim, m, n_heads)) return false;
        float params[2] = { 0.0f, 0.0f };
        memcpy(params, p.scale->op_params, sizeof(params));
        if (params[1] != 0.0f || !(params[0] == params[0])) return false;
        memcpy(&p.scale_bits, &params[0], sizeof(p.scale_bits));
        p.scale_val = params[0];
        int found_cast = 0;
        for (int j = 0; j < graph->n_nodes; ++j) {
            const ggml_tensor * c = graph->nodes[j];
            if (!c || c->op != GGML_OP_CPY || !htp_dit_is_compute_node(c)) continue;
            if (c->src[0] != p.scale) continue;
            if (found_cast) return false;
            found_cast = 1;
            p.cast = const_cast<ggml_tensor *>(c);
            p.cast_idx = j;
        }
        if (!p.cast) return false;
        if (p.cast->view_src != nullptr || p.cast->view_offs != 0 || p.cast->src[1] != p.cast ||
            p.cast->src[2] || p.cast->src[3]) {
            return false;
        }
        if (!htp_dit_f16_contig_nb(p.cast, head_dim, m, n_heads)) return false;
        if (!htp_dit_refs_eq(graph, concat, { p.scale_idx })) return false;
        if (!htp_dit_refs_eq(graph, p.scale, { p.cast_idx })) return false;
        (void) concat_idx;
        return true;
    };

    scale_cast_plan ksc;
    if (!match_scale_cast(rk.concat, rk.concat_idx, ksc)) return false;

    // --- v: reshape -> SCALE -> PERMUTE -> CPY(F16) ------------------------
    int v_reshape_idx = -1;
    const ggml_tensor * v_reshape = nullptr;
    {
        int found = 0;
        for (int j = 0; j < graph->n_nodes; ++j) {
            const ggml_tensor * r = graph->nodes[j];
            if (!r || r->op != GGML_OP_RESHAPE || r->src[0] != chunk_cont[2]) continue;
            if (r->view_src != chunk_cont[2] || r->view_offs != 0 || r->type != GGML_TYPE_F32 ||
                (r->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
                continue;
            }
            if (found) return false;
            found = 1;
            v_reshape = r;
            v_reshape_idx = j;
        }
        if (!v_reshape) return false;
        if (!htp_dit_f32_contig_nb(v_reshape, head_dim, n_heads, m)) return false;
    }
    // v scale node
    int v_scale_idx = -1;
    const ggml_tensor * v_scale = nullptr;
    {
        int found = 0;
        for (int j = 0; j < graph->n_nodes; ++j) {
            const ggml_tensor * s = graph->nodes[j];
            if (!s || s->op != GGML_OP_SCALE || !htp_dit_is_compute_node(s)) continue;
            if (s->src[0] != v_reshape) continue;
            if (found) return false;
            found = 1;
            v_scale = s;
            v_scale_idx = j;
        }
        if (!v_scale) return false;
        if (v_scale->view_src != nullptr || v_scale->view_offs != 0 || v_scale->type != GGML_TYPE_F32 ||
            v_scale->src[1] || v_scale->src[2] || v_scale->src[3]) {
            return false;
        }
        if (!htp_dit_f32_contig_nb(v_scale, head_dim, n_heads, m)) return false;
        float params[2] = { 0.0f, 0.0f };
        memcpy(params, v_scale->op_params, sizeof(params));
        if (params[1] != 0.0f) return false;
        uint32_t v_scale_bits = 0;
        memcpy(&v_scale_bits, &params[0], sizeof(v_scale_bits));
        if (v_scale_bits != ksc.scale_bits) return false;
    }
    int v_perm_idx = -1;
    const ggml_tensor * v_perm = nullptr;
    {
        int found = 0;
        for (int j = 0; j < graph->n_nodes; ++j) {
            const ggml_tensor * p = graph->nodes[j];
            if (!p || p->op != GGML_OP_PERMUTE || p->src[0] != v_scale) continue;
            if (p->view_src != v_scale || p->view_offs != 0 || p->type != GGML_TYPE_F32 ||
                (p->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
                continue;
            }
            if (found) return false;
            found = 1;
            v_perm = p;
            v_perm_idx = j;
        }
        if (!v_perm) return false;
        if (!htp_dit_shape3(v_perm, head_dim, m, n_heads)) return false;
        if (v_perm->nb[0] != sizeof(float) || v_perm->nb[1] != (size_t) dim * sizeof(float) ||
            v_perm->nb[2] != (size_t) head_dim * sizeof(float) ||
            v_perm->nb[3] != (size_t) dim * (size_t) m * sizeof(float)) {
            return false;
        }
        int32_t axes[4] = { 0, 0, 0, 0 };
        memcpy(axes, v_perm->op_params, sizeof(axes));
        if (axes[0] != 0 || axes[1] != 2 || axes[2] != 1 || axes[3] != 3) return false;
    }
    int v_cast_idx = -1;
    const ggml_tensor * v_cast = nullptr;
    {
        int found = 0;
        for (int j = 0; j < graph->n_nodes; ++j) {
            const ggml_tensor * c = graph->nodes[j];
            if (!c || c->op != GGML_OP_CPY || !htp_dit_is_compute_node(c)) continue;
            if (c->src[0] != v_perm) continue;
            if (found) return false;
            found = 1;
            v_cast = c;
            v_cast_idx = j;
        }
        if (!v_cast) return false;
        if (v_cast->view_src != nullptr || v_cast->view_offs != 0 ||
            v_cast->src[1] != v_cast || v_cast->src[2] || v_cast->src[3]) {
            return false;
        }
        if (!htp_dit_f16_contig_nb(v_cast, head_dim, m, n_heads)) return false;
    }
    if (!htp_dit_refs_eq(graph, chunk_cont[2], { v_reshape_idx })) return false;
    if (!htp_dit_refs_eq(graph, v_reshape, { v_scale_idx })) return false;
    if (!htp_dit_refs_eq(graph, v_scale, { v_perm_idx })) return false;
    if (!htp_dit_refs_eq(graph, v_perm, { v_cast_idx })) return false;

    // --- collect unique compute node indices ------------------------------
    std::vector<int> nodes = {
        chunk_idx[0], chunk_idx[1], chunk_idx[2],
        nq.rms_idx, nq.mul_idx, rq.rope_idx, rq.cont_tail_idx, rq.concat_idx,
        nk.rms_idx, nk.mul_idx, rk.rope_idx, rk.cont_tail_idx, rk.concat_idx,
        ksc.scale_idx, ksc.cast_idx,
        v_scale_idx, v_cast_idx,
    };
    for (const rope_plan * p : { &rq, &rk }) {
        if (p->cont_rot_idx >= 0) nodes.push_back(p->cont_rot_idx);
        if (p->cont_slice_tail_idx >= 0) nodes.push_back(p->cont_slice_tail_idx);
    }
    for (int idx : nodes) {
        if (idx <= i || idx < 0 || idx >= graph->n_nodes) return false;
    }
    {
        std::vector<int> sorted = nodes;
        std::sort(sorted.begin(), sorted.end());
        for (size_t k = 1; k < sorted.size(); ++k) {
            if (sorted[k] == sorted[k - 1]) return false;
        }
    }
    int j_last = nodes[0];
    for (int idx : nodes) {
        if (idx > j_last) j_last = idx;
        const ggml_tensor * n = graph->nodes[idx];
        if (!n || !htp_dit_is_compute_node(n)) return false;
    }
    // The pe tensor must be produced before the fused op position.
    const ggml_tensor * pe = rq.pe;
    const ggml_tensor * pe_root = pe->view_src ? pe->view_src : pe;
    auto producer_before_fused = [&](const ggml_tensor * t) -> bool {
        if (!t) return false;
        // Leaf inputs and graph-cut input tensors rebound to cached buffers
        // carry op NONE (a bound view keeps a non-null view_src) and have no
        // producer node in this segment graph.  Under the backend scheduler the
        // shared rope pe view may also live in another split of the segment;
        // its buffer is already materialized (data set) before this graph runs.
        if (t->op == GGML_OP_NONE) return true;
        const int idx = htp_dit_find_producer(graph, t);
        if (idx >= 0) return idx < j_last;
        // Input materialized by an earlier graph-cut segment or backend split
        // (dependency order guarantees it is computed before this graph runs).
        return true;
    };
    if (!producer_before_fused(pe)) return false;
    if (pe_root != pe && !producer_before_fused(pe_root)) return false;

    // q_out / k_out / v_out: their consumers must all be computed after j_last.
    for (const ggml_tensor * o : { (const ggml_tensor *) rq.concat, (const ggml_tensor *) ksc.cast, v_cast }) {
        if (!o) return false;
        for (int j = 0; j < graph->n_nodes; ++j) {
            const ggml_tensor * n = graph->nodes[j];
            if (!n || n == o) continue;
            if (htp_dit_node_uses(n, o) && j <= j_last) return false;
        }
    }

    out.qkv      = qkv;
    out.weight   = const_cast<ggml_tensor *>(weight);
    out.act      = const_cast<ggml_tensor *>(act);
    out.w_q      = nq.weight;
    out.w_k      = nk.weight;
    out.pe       = const_cast<ggml_tensor *>(pe);
    out.pe_root  = const_cast<ggml_tensor *>(pe_root);
    out.q_out    = rq.concat;
    out.k_out    = ksc.cast;
    out.v_out    = const_cast<ggml_tensor *>(v_cast);
    out.i_qkv    = i;
    out.j_last   = j_last;
    out.dim      = dim;
    out.head_dim = head_dim;
    out.n_heads  = n_heads;
    out.m        = m;
    out.half_dim = half_dim;
    out.eps_bits = nq.eps_bits;
    out.scale_bits = ksc.scale_bits;
    out.scale    = ksc.scale_val;

    out.chain_nodes = nodes;
    std::sort(out.chain_nodes.begin(), out.chain_nodes.end());
    out.chain_tensors.clear();
    for (int idx : out.chain_nodes) {
        out.chain_tensors.push_back(graph->nodes[idx]);
    }
    for (const ggml_tensor * t : { (const ggml_tensor *) qkv, chunk_view[0], chunk_view[1], chunk_view[2],
                                   chunk_cont[0], chunk_cont[1], chunk_cont[2] }) {
        out.chain_tensors.push_back(t);
    }
    for (const rope_plan * p : { &rq, &rk }) {
        out.chain_tensors.push_back(p->slice_rot);
        if (p->cont_rot) out.chain_tensors.push_back(p->cont_rot);
        out.chain_tensors.push_back(p->rope);
        out.chain_tensors.push_back(p->slice_tail);
        if (p->cont_slice_tail) out.chain_tensors.push_back(p->cont_slice_tail);
        out.chain_tensors.push_back(p->perm_tail);
        out.chain_tensors.push_back(p->cont_tail);
        out.chain_tensors.push_back(p->reshape_tail);
        out.chain_tensors.push_back(p->concat);
    }
    out.chain_tensors.push_back(nq.reshape_in);
    out.chain_tensors.push_back(nk.reshape_in);
    out.chain_tensors.push_back(nq.rms);
    out.chain_tensors.push_back(nk.rms);
    out.chain_tensors.push_back(nq.mul);
    out.chain_tensors.push_back(nk.mul);
    out.chain_tensors.push_back(ksc.scale);
    out.chain_tensors.push_back(v_reshape);
    out.chain_tensors.push_back(v_scale);
    out.chain_tensors.push_back(v_perm);
    // no internal consumer of the final outputs may exist before j_last (checked above)
    return true;
}

#endif  // GGML_HEXAGON_DIT_QK_CHAIN_H
