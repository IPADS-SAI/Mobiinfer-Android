// Host-side structural matcher test for the DiT attention projection chain.
// Builds the exact ggml op sequence produced by MiniMaxH3::Attention::forward
// (plus the apply_partial_rope tail chain and attention_ext k/v casts) and
// verifies that htp_dit_match_qk_chain accepts it and rejects broken variants.
// Compiled for the host against the locked ggml sources by the runner script.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-hexagon-dit-qk-chain.h"

#ifndef T_HEAD_DIM
#define T_HEAD_DIM 128
#endif
#ifndef T_N_HEADS
#define T_N_HEADS  2
#endif
#ifndef T_HALF
#define T_HALF     48
#endif
#define T_DIM      (T_HEAD_DIM * T_N_HEADS)
#define T_K        64
#define T_M        37
#define T_ROT      (2 * T_HALF)
#define T_TAIL     (T_HEAD_DIM - T_ROT)

struct built {
    struct ggml_context * ctx;
    struct ggml_cgraph  * gf;
    ggml_tensor * qkv;
    ggml_tensor * q_out;
    ggml_tensor * k_out;
    ggml_tensor * v_out;
    ggml_tensor * pe;
    ggml_tensor * w_q;
    ggml_tensor * w_k;
    int i_qkv;
    int sink_idx;
};

static ggml_tensor * slice0(ggml_context * ctx, ggml_tensor * x, int64_t start, int64_t end) {
    const int64_t ne0 = end - start;
    return ggml_view_4d(ctx, x, ne0, x->ne[1], x->ne[2], x->ne[3],
                        x->nb[1], x->nb[2], x->nb[3], (size_t) start * x->nb[0]);
}

static ggml_tensor * attn_layout(ggml_context * ctx, ggml_tensor * x) {
    x = ggml_cont(ctx, ggml_permute(ctx, x, 0, 2, 1, 3));
    return ggml_reshape_3d(ctx, x, x->ne[0], x->ne[1], x->ne[2] * x->ne[3]);
}

static ggml_tensor * partial_rope(ggml_context * ctx, ggml_tensor * x, ggml_tensor * pe) {
    const int64_t rot = pe->ne[2] * 2;
    ggml_tensor * rotated = ggml_rope_apply_ex(ctx, slice0(ctx, x, 0, rot), pe, false, GGML_TYPE_F32);
    if (rot == x->ne[0]) {
        return rotated;
    }
    ggml_tensor * tail = attn_layout(ctx, slice0(ctx, x, rot, x->ne[0]));
    return ggml_concat(ctx, rotated, tail, 0);
}

struct build_opts {
    bool cont_chunks = true;
    bool same_kv_scale = true;
    bool cut_pe_leaf = false;
    float eps_q = 1e-5f;
    float eps_k = 1e-5f;
};

static bool build_graph(struct built & b, const struct build_opts & opt) {
    memset(&b, 0, sizeof(b));
    struct ggml_init_params params = {
        /*.mem_size   =*/ 256u * 1024u * 1024u,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    b.ctx = ggml_init(params);
    if (!b.ctx) return false;
    ggml_context * ctx = b.ctx;

    ggml_tensor * weight = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, T_K, 3 * T_DIM);
    ggml_tensor * act    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, T_K, T_M);
    b.w_q = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, T_HEAD_DIM);
    b.w_k = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, T_HEAD_DIM);
    ggml_set_name(weight, "qkv_weight");
    ggml_set_name(act, "act");
    ggml_set_name(b.w_q, "q_norm.weight");
    ggml_set_name(b.w_k, "k_norm.weight");

    // pe producer chain: leaf -> SCALE -> reshape [2,2,half,m]. In the
    // graph-cut variant pe arrives as a rebound op-NONE leaf tensor (with the
    // output flag still set from the producer segment), as md uses.
    ggml_tensor * pe_leaf = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 4, T_HALF, T_M, 1);
    ggml_set_name(pe_leaf, "pe_leaf");
    if (opt.cut_pe_leaf) {
        b.pe = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 2, 2, T_HALF, T_M);
        ggml_set_name(b.pe, "ggml_runner_cut:minimax_h3.rope_pe|rope|");
        ggml_set_output(b.pe);
    } else {
        ggml_tensor * pe_flat = ggml_scale(ctx, pe_leaf, 1.0f);
        b.pe = ggml_reshape_4d(ctx, pe_flat, 2, 2, T_HALF, T_M);
    }

    b.qkv = ggml_mul_mat(ctx, weight, act);
    ggml_tensor * chunks[3];
    ggml_tensor * q = nullptr;
    ggml_tensor * k = nullptr;
    ggml_tensor * v = nullptr;
    for (int s = 0; s < 3; ++s) {
        if (opt.cont_chunks) {
            ggml_tensor * cv = ggml_view_4d(ctx, b.qkv, T_DIM, T_M, 1, 1,
                                            b.qkv->nb[1], b.qkv->nb[2], b.qkv->nb[3],
                                            (size_t) s * T_DIM * sizeof(float));
            chunks[s] = ggml_cont(ctx, cv);
        } else {
            // MOSS-style direct per-head view of qkv (no chunk CONT).
            chunks[s] = ggml_view_4d(ctx, b.qkv, T_HEAD_DIM, T_N_HEADS, T_M, 1,
                                     T_HEAD_DIM * sizeof(float), b.qkv->nb[1], b.qkv->nb[2],
                                     (size_t) s * T_DIM * sizeof(float));
        }
    }
    if (opt.cont_chunks) {
        q = ggml_reshape_4d(ctx, chunks[0], T_HEAD_DIM, T_N_HEADS, T_M, 1);
        k = ggml_reshape_4d(ctx, chunks[1], T_HEAD_DIM, T_N_HEADS, T_M, 1);
        v = ggml_reshape_4d(ctx, chunks[2], T_HEAD_DIM, T_N_HEADS, T_M, 1);
    } else {
        q = chunks[0];
        k = chunks[1];
        v = ggml_cont(ctx, chunks[2]);
    }

    q = ggml_mul_inplace(ctx, ggml_rms_norm(ctx, q, opt.eps_q), b.w_q);
    k = ggml_mul_inplace(ctx, ggml_rms_norm(ctx, k, opt.eps_k), b.w_k);

    q = partial_rope(ctx, q, b.pe);
    k = partial_rope(ctx, k, b.pe);
    b.q_out = q;

    const float kv_scale = 1.0f / 128.0f;
    k = ggml_scale(ctx, k, kv_scale);
    k = ggml_cast(ctx, k, GGML_TYPE_F16);
    b.k_out = k;

    v = ggml_scale(ctx, v, opt.same_kv_scale ? kv_scale : (1.0f / 64.0f));
    v = ggml_permute(ctx, v, 0, 2, 1, 3);
    v = ggml_cast(ctx, v, GGML_TYPE_F16);
    v = ggml_reshape_3d(ctx, v, v->ne[0], v->ne[1], v->ne[2]);
    b.v_out = v;

    ggml_tensor * sink = ggml_flash_attn_ext(ctx, q, k, v, nullptr, 1.0f / sqrtf((float) T_HEAD_DIM), 0.0f, 0.0f);
    b.gf = ggml_new_graph_custom(ctx, 4096, false);
    ggml_build_forward_expand(b.gf, sink);
    b.i_qkv = htp_dit_find_producer(b.gf, b.qkv);
    b.sink_idx = htp_dit_find_producer(b.gf, sink);
    return b.i_qkv >= 0 && b.sink_idx > b.i_qkv;
}

static int fail(const char * msg) {
    printf("FAIL: %s\n", msg);
    return 1;
}

int main(void) {
    int failures = 0;

#ifdef T_EXPECT_REJECT
    {
        struct built b;
        struct build_opts opt;
        if (!build_graph(b, opt)) {
            return fail("could not build reject graph");
        }
        htp_dit_qk_chain c;
        if (htp_dit_match_qk_chain(b.gf, b.i_qkv, c)) {
            return fail("head_dim 96 graph unexpectedly matched");
        }
        printf("PASS: rejected head_dim=96 graph (allowed {32,64,128})\n");
        printf("PASS: test_h3_dit_qk_chain_match\n");
        return 0;
    }
#else
    // --- positive case: exact production-shaped graph ---------------------
    struct built b;
    struct build_opts opt;
    if (!build_graph(b, opt)) {
        return fail("could not build positive graph");
    }
    htp_dit_qk_chain c;
    if (!htp_dit_match_qk_chain(b.gf, b.i_qkv, c)) {
        printf("graph nodes: %d qkv_idx=%d sink=%d\n", b.gf->n_nodes, b.i_qkv, b.sink_idx);
        for (int i = 0; i < b.gf->n_nodes; ++i) {
            printf("  %3d %-18s %s\n", i, ggml_op_desc(b.gf->nodes[i]), b.gf->nodes[i]->name);
        }
        return fail("positive graph rejected");
    }
    if (c.dim != T_DIM || c.head_dim != T_HEAD_DIM || c.n_heads != T_N_HEADS ||
        c.m != T_M || c.half_dim != T_HALF) {
        return fail("positive graph dimensions mismatch");
    }
    if (c.q_out != b.q_out || c.k_out != b.k_out) {
        return fail("positive graph output tensor mismatch");
    }
    if (c.chain_nodes.size() != 17) {
        printf("chain_nodes=%zu\n", c.chain_nodes.size());
        return fail("positive graph chain node count mismatch");
    }
    if (c.j_last <= b.i_qkv || c.j_last >= b.sink_idx) {
        return fail("fused position is not between qkv and sink");
    }
    if (c.j_last <= b.i_qkv || c.j_last >= b.sink_idx) {
        return fail("fused position is not between qkv and sink");
    }
    {
        // The fused node is emitted at j_last; all pe producers must precede it
        // (or pe must be an input leaf in the graph-cut variant).
        int non_chain_before = 0;
        for (int i = b.i_qkv + 1; i < c.j_last; ++i) {
            if (!ggml_op_is_empty(b.gf->nodes[i]->op) &&
                std::find(c.chain_nodes.begin(), c.chain_nodes.end(), i) == c.chain_nodes.end()) {
                non_chain_before++;
            }
        }
        if (non_chain_before != 1) {
            printf("non_chain_before=%d\n", non_chain_before);
            return fail("expected exactly the pe producer compute node inside the range");
        }
        const ggml_tensor * pe_root = b.pe->view_src;
        int pe_prod = htp_dit_find_producer(b.gf, pe_root);
        int pe_node = htp_dit_find_producer(b.gf, b.pe);
        if (pe_prod < 0 || pe_node < 0 || pe_prod >= c.j_last || pe_node >= c.j_last) {
            printf("pe_prod=%d pe_node=%d j_last=%d\n", pe_prod, pe_node, c.j_last);
            return fail("pe producer not before fused position");
        }
    }
    printf("PASS: positive graph matched dim=%d hd=%d nh=%d m=%d half=%d chain=%zu j_last=%d\n",
           c.dim, c.head_dim, c.n_heads, c.m, c.half_dim, c.chain_nodes.size(), c.j_last);

    // --- positive: graph-cut pe leaf (rebound op-NONE input with OUTPUT flag) ---
    {
        struct built cb;
        struct build_opts copt;
        copt.cut_pe_leaf = true;
        if (!build_graph(cb, copt)) return fail("could not build cut-pe graph");
        htp_dit_qk_chain cc;
        if (!htp_dit_match_qk_chain(cb.gf, cb.i_qkv, cc)) {
            return fail("cut-pe graph rejected");
        }
        if (cc.chain_nodes.size() != 17 || cc.q_out != cb.q_out || cc.k_out != cb.k_out ||
            cc.j_last <= cb.i_qkv || cc.j_last >= cb.sink_idx) {
            return fail("cut-pe graph mismatch");
        }
        printf("PASS: cut-pe leaf graph matched chain=%zu j_last=%d\n",
               cc.chain_nodes.size(), cc.j_last);
        ggml_free(cb.ctx);
    }

    // --- negative: no CONT chunks (MOSS-style views) ----------------------
    {
        struct built nb;
        struct build_opts nopt;
        nopt.cont_chunks = false;
        if (!build_graph(nb, nopt)) return fail("could not build no-cont graph");
        htp_dit_qk_chain nc;
        if (htp_dit_match_qk_chain(nb.gf, nb.i_qkv, nc)) {
            failures++;
            printf("FAIL: matched graph without CONT chunks\n");
        } else {
            printf("PASS: rejected no-CONT chunk graph\n");
        }
        ggml_free(nb.ctx);
    }
    // --- negative: k and v scales differ -----------------------------------
    {
        struct built sb;
        struct build_opts sopt;
        sopt.same_kv_scale = false;
        if (!build_graph(sb, sopt)) return fail("could not build diff-scale graph");
        htp_dit_qk_chain sc;
        if (htp_dit_match_qk_chain(sb.gf, sb.i_qkv, sc)) {
            failures++;
            printf("FAIL: matched graph with differing k/v scales\n");
        } else {
            printf("PASS: rejected differing k/v scales\n");
        }
        ggml_free(sb.ctx);
    }
    // --- negative: q/k eps differ ------------------------------------------
    {
        struct built eb;
        struct build_opts eopt;
        eopt.eps_k = 1e-6f;
        if (!build_graph(eb, eopt)) return fail("could not build diff-eps graph");
        htp_dit_qk_chain ec;
        if (htp_dit_match_qk_chain(eb.gf, eb.i_qkv, ec)) {
            failures++;
            printf("FAIL: matched graph with differing q/k eps\n");
        } else {
            printf("PASS: rejected differing q/k eps\n");
        }
        ggml_free(eb.ctx);
    }
    // --- negative mutations of the positive graph --------------------------
    {
        // Wrong pe row stride.
        size_t saved = ((ggml_tensor *) b.pe)->nb[3];
        ((ggml_tensor *) b.pe)->nb[3] = 16;
        htp_dit_qk_chain mc;
        if (htp_dit_match_qk_chain(b.gf, b.i_qkv, mc)) {
            failures++;
            printf("FAIL: accepted wrong pe nb3\n");
        } else {
            printf("PASS: rejected wrong pe nb3\n");
        }
        ((ggml_tensor *) b.pe)->nb[3] = saved;
    }
    {
        // Shared q/k norm weight.
        // Find k_norm MUL node and share the q norm weight.
        ggml_free(b.ctx);
        struct built g;
        struct build_opts o;
        if (!build_graph(g, o)) return fail("could not rebuild graph");
        // Locate k RMS MUL via matcher-independent scan: the only MUL with w_k.
        int changed = 0;
        for (int i = 0; i < g.gf->n_nodes; ++i) {
            ggml_tensor * t = g.gf->nodes[i];
            if (t->op == GGML_OP_MUL && t->src[1] == g.w_k) {
                t->src[1] = g.w_q;
                changed++;
            }
        }
        if (changed != 1) return fail("could not mutate shared weight");
        htp_dit_qk_chain wc;
        if (htp_dit_match_qk_chain(g.gf, g.i_qkv, wc)) {
            failures++;
            printf("FAIL: accepted shared q/k norm weight\n");
        } else {
            printf("PASS: rejected shared q/k norm weight\n");
        }
        ggml_free(g.ctx);
    }

    if (failures == 0) {
        printf("PASS: test_h3_dit_qk_chain_match\n");
        return 0;
    }
    printf("FAIL: %d failures\n", failures);
    return 1;
#endif
}
