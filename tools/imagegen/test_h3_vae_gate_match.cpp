// Host-side unit test for the MiniMax-H3 Video VAE linear gate-residual
// structural matcher and dst/residual alias rules
// (ggml/src/ggml-hexagon/ggml-vae-gate-match.h).
//
// Builds synthetic ggml graphs with the exact unfused chain:
//   ADD(MUL_MAT(w, act) [in-place view], bias) -> MUL(scale) -> ADD(residual)
// and checks:
//  - residual flagged OUTPUT (block hidden_states cut tensor, read-only) is
//    accepted;
//  - exact dst/residual alias is accepted for a computed non-output non-leaf
//    residual whose only use at or after the chain is the chain's ADD. The
//    real DecoderBlock residual is also consumed earlier by the block norm
//    (e.g. norm1/norm2), and the allocator reuses its buffer for the ADD
//    (last use), so a pre-chain consumer must NOT reject the exact alias;
//  - partial overlap, output-flagged alias, leaf alias, later-consumer alias
//    and view-of-residual aliases are rejected;
//  - basic structural negative guards (weight type, mul operand order).

#include <cstdint>
#include <cstdio>
#include <cstring>

#include "ggml.h"
#include "ggml-vae-gate-match.h"

static uintptr_t g_next_addr = 0x10000000u;
static void * fake_alloc(size_t bytes) {
    const uintptr_t a = (g_next_addr + 0xFFFFu) & ~(uintptr_t) 0xFFFFu;
    g_next_addr = a + ((bytes + 0xFFFFu) & ~(size_t) 0xFFFFu) + 0x10000u;
    return (void *) a;
}
static void bind_fake(ggml_tensor * t) {
    if (t) t->data = fake_alloc(ggml_nbytes(t));
}

struct test_graph {
    ggml_context * ctx = nullptr;
    ggml_cgraph *  gf  = nullptr;
    ggml_tensor *  weight = nullptr;
    ggml_tensor *  act = nullptr;
    ggml_tensor *  bias = nullptr;
    ggml_tensor *  scale = nullptr;
    ggml_tensor *  residual = nullptr;
    ggml_tensor *  res_node = nullptr;
    ggml_tensor *  mm = nullptr;
    ggml_tensor *  add = nullptr;
    ggml_tensor *  mul = nullptr;
    ggml_tensor *  out = nullptr;
    ggml_tensor *  extra = nullptr;
    ggml_tensor *  view_consumer = nullptr;
    int            i_mm = 0;
};

static const int K = 64;
static const int N = 64;
static const int M = 37;

static bool build_graph(test_graph & g, bool computed_residual, bool add_extra_consumer,
                        bool add_pre_consumer = false, bool add_view_consumer = false) {
    g = {};
    ggml_init_params ip = { 4u * 1024u * 1024u, nullptr, true };
    g.ctx = ggml_init(ip);
    if (!g.ctx) return false;
    ggml_context * ctx = g.ctx;
    g.weight   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, K, N, 1, 1);
    g.act      = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, K, M, 1, 1);
    g.bias     = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N);
    g.scale    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N);
    if (computed_residual) {
        ggml_tensor * r0 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, M);
        ggml_tensor * r1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, M);
        g.residual = ggml_add(ctx, r0, r1);
        g.res_node = g.residual;
    } else {
        g.residual = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, M);
    }
    if (add_pre_consumer) {
        // Real DecoderBlock: norm1/norm2 consumes the block input residual
        // before the linear chain and feeds attention/FFN (here directly act).
        // K == N == 64 keeps the shape identical to the block residual.
        g.act = ggml_rms_norm(ctx, g.residual, 1e-5f);
    }
    if (add_view_consumer) {
        g.view_consumer = ggml_view_2d(ctx, g.residual, N, M, g.residual->nb[1], 0);
    }
    g.mm  = ggml_mul_mat(ctx, g.weight, g.act);
    g.add = ggml_add_inplace(ctx, g.mm, g.bias);
    g.mul = ggml_mul(ctx, g.add, g.scale);
    g.out = ggml_add(ctx, g.residual, g.mul);
    if (add_extra_consumer) {
        g.extra = ggml_dup(ctx, g.residual);
    }
    g.gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(g.gf, g.out);
    if (g.extra) ggml_build_forward_expand(g.gf, g.extra);
    if (g.view_consumer) ggml_build_forward_expand(g.gf, g.view_consumer);
    // Real segment graphs mark the block hidden_states boundary as an output;
    // in a mid-segment block the dst is consumed by later nodes instead.
    ggml_set_output(g.out);

    // Fake distinct non-overlapping data addresses.
    bind_fake(g.weight);
    bind_fake(g.act);
    bind_fake(g.bias);
    bind_fake(g.scale);
    if (g.res_node) {
        bind_fake(g.res_node);
        bind_fake(g.res_node->src[0]);
        bind_fake(g.res_node->src[1]);
    } else {
        bind_fake(g.residual);
    }
    bind_fake(g.mm);
    g.add->data = g.mm->data;  // in-place view of mm
    bind_fake(g.mul);
    bind_fake(g.out);
    if (g.extra) bind_fake(g.extra);
    if (g.view_consumer) g.view_consumer->data = g.residual->data;

    g.i_mm = -1;
    for (int i = 0; i < g.gf->n_nodes; ++i) {
        if (g.gf->nodes[i] == g.mm) { g.i_mm = i; break; }
    }
    return g.i_mm >= 0;
}

static void free_graph(test_graph & g) {
    if (g.ctx) ggml_free(g.ctx);
    g = {};
}

static int failures = 0;
static void check(bool cond, const char * what) {
    if (!cond) {
        printf("FAIL: %s\n", what);
        ++failures;
    }
}

static void dump_graph(const test_graph & g) {
    printf("dump: i_mm=%d n_nodes=%d n_leafs=%d\n", g.i_mm, g.gf->n_nodes, g.gf->n_leafs);
    for (int i = 0; i < g.gf->n_nodes; ++i) {
        const ggml_tensor * t = g.gf->nodes[i];
        printf("  node %d op=%d '%s' flags=0x%x view=%s ne=%lld,%lld,%lld,%lld type=%d nb=%zu,%zu\n",
               i, (int) t->op, ggml_op_name(t->op), (unsigned) t->flags,
               t->view_src ? ggml_op_name(t->view_src->op) : "-",
               (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3],
               (int) t->type, (size_t) t->nb[0], (size_t) t->nb[1]);
        if (t == g.mm) printf("    is mm\n");
    }
    printf("  weight ne=%lld,%lld type=%d nb1=%zu data=%p\n", (long long) g.weight->ne[0], (long long) g.weight->ne[1], (int) g.weight->type, (size_t) g.weight->nb[1], g.weight->data);
    printf("  act    ne=%lld,%lld type=%d nb0=%zu nb1=%zu\n", (long long) g.act->ne[0], (long long) g.act->ne[1], (int) g.act->type, (size_t) g.act->nb[0], (size_t) g.act->nb[1]);
    printf("  bias   ne=%lld,%lld flags=0x%x view=%p\n", (long long) g.bias->ne[0], (long long) g.bias->ne[1], (unsigned) g.bias->flags, (void*) g.bias->view_src);
    printf("  scale  ne=%lld,%lld flags=0x%x view=%p\n", (long long) g.scale->ne[0], (long long) g.scale->ne[1], (unsigned) g.scale->flags, (void*) g.scale->view_src);
    printf("  res    ne=%lld,%lld flags=0x%x view=%p data=%p\n", (long long) g.residual->ne[0], (long long) g.residual->ne[1], (unsigned) g.residual->flags, (void*) g.residual->view_src, g.residual->data);
    printf("  add view=%p offs=%zu src0=%p mm=%p\n", (void*) g.add->view_src, (size_t) g.add->view_offs, (void*) g.add->src[0], (void*) g.mm);
    printf("  mul src0=%p add=%p src1=%p scale=%p\n", (void*) g.mul->src[0], (void*) g.add, (void*) g.mul->src[1], (void*) g.scale);
    printf("  out src0=%p res=%p src1=%p mul=%p\n", (void*) g.out->src[0], (void*) g.residual, (void*) g.out->src[1], (void*) g.mul);
}

static bool match_at(const test_graph & g, htp_vae_linear_gate_chain & c) {
    return ggml_hexagon_match_vae_linear_gate_chain(g.gf, g.i_mm, c);
}

int main(void) {
    // 1. Baseline chain + residual OUTPUT flag acceptance.
    {
        test_graph g;
        check(build_graph(g, false, false), "build baseline graph");
        htp_vae_linear_gate_chain c;
        const bool match0 = match_at(g, c);
        if (!match0) dump_graph(g);
        check(match0, "baseline chain matches");
        check(c.k == K && c.n == N && c.m == M, "baseline chain dims");
        check(c.j_last == g.i_mm + 3, "baseline chain range");
        check(ggml_hexagon_vae_gate_alias_ok(g.gf, c), "baseline alias ok (disjoint)");

        ggml_set_output(g.residual);
        check((g.residual->flags & GGML_TENSOR_FLAG_OUTPUT) != 0, "residual OUTPUT flag set");
        check(match_at(g, c), "OUTPUT-flagged residual is accepted");
        check(ggml_hexagon_vae_gate_alias_ok(g.gf, c), "OUTPUT residual disjoint alias ok");

        // Exact alias onto a leaf residual must be rejected.
        g.out->data = g.residual->data;
        check(!ggml_hexagon_vae_gate_alias_ok(g.gf, c), "leaf residual exact alias rejected");
        g.out->data = (void *) ((uintptr_t) g.residual->data + 16);
        check(!ggml_hexagon_vae_gate_alias_ok(g.gf, c), "partial overlap rejected");

        // Basic matcher negative guards.
        {
            const ggml_type saved = g.weight->type;
            g.weight->type = GGML_TYPE_F32;
            check(!match_at(g, c), "non-F16 weight rejected");
            g.weight->type = saved;
        }
        {
            ggml_tensor * s0 = g.mul->src[0];
            ggml_tensor * s1 = g.mul->src[1];
            g.mul->src[0] = s1;
            g.mul->src[1] = s0;
            check(!match_at(g, c), "swapped mul operands rejected");
            g.mul->src[0] = s0;
            g.mul->src[1] = s1;
        }
        free_graph(g);
    }

    // 2. Computed residual: exact alias rules.
    {
        test_graph g;
        check(build_graph(g, true, false), "build computed-residual graph");
        htp_vae_linear_gate_chain c;
        check(match_at(g, c), "computed residual chain matches");
        check(c.residual == g.res_node && c.out == g.out, "computed residual fields");

        g.out->data = g.res_node->data;
        check(ggml_hexagon_vae_gate_alias_ok(g.gf, c), "private single-use exact alias ok");

        ggml_set_output(g.res_node);
        check(!ggml_hexagon_vae_gate_alias_ok(g.gf, c), "OUTPUT-flagged exact alias rejected");
        g.res_node->flags &= ~GGML_TENSOR_FLAG_OUTPUT;
        check(ggml_hexagon_vae_gate_alias_ok(g.gf, c), "alias ok after unset output");
        free_graph(g);
    }

    // 3. Computed residual with a second consumer after the chain: exact alias
    //    rejected (dst overwrite would destroy a still-needed tensor).
    {
        test_graph g;
        check(build_graph(g, true, true), "build multi-consumer graph");
        htp_vae_linear_gate_chain c;
        check(match_at(g, c), "multi-consumer chain still matches");
        g.out->data = g.res_node->data;
        check(!ggml_hexagon_vae_gate_alias_ok(g.gf, c), "later-consumer exact alias rejected");
        free_graph(g);
    }

    // 4. Real DecoderBlock layout: residual is computed, consumed once before
    //    the chain by the block norm (norm1/norm2 -> attention/FFN), and reused
    //    by the allocator for the residual ADD (exact alias). Must be accepted
    //    (this is the 140/144 gate miss regression: pre-chain consumer).
    {
        test_graph g;
        check(build_graph(g, true, false, true, false), "build pre-consumer graph");
        htp_vae_linear_gate_chain c;
        check(match_at(g, c), "pre-consumer chain matches");
        check(c.residual == g.res_node && c.out == g.out, "pre-consumer chain fields");
        check(c.j_last == g.i_mm + 3, "pre-consumer chain range");
        g.out->data = g.res_node->data;
        check(ggml_hexagon_vae_gate_alias_ok(g.gf, c),
              "pre-chain consumer + exact alias accepted");
        // Negative guards on the same graph: output flag, view of residual.
        ggml_set_output(g.res_node);
        check(!ggml_hexagon_vae_gate_alias_ok(g.gf, c),
              "pre-consumer OUTPUT exact alias rejected");
        g.res_node->flags &= ~GGML_TENSOR_FLAG_OUTPUT;
        g.res_node->flags |= GGML_TENSOR_FLAG_INPUT;
        check(!ggml_hexagon_vae_gate_alias_ok(g.gf, c),
              "pre-consumer INPUT exact alias rejected");
        g.res_node->flags &= ~GGML_TENSOR_FLAG_INPUT;
        free_graph(g);

        check(build_graph(g, true, false, true, true), "build view-consumer graph");
        check(match_at(g, c), "view-consumer chain matches");
        g.out->data = g.res_node->data;
        check(!ggml_hexagon_vae_gate_alias_ok(g.gf, c),
              "view-of-residual exact alias rejected");
        free_graph(g);
    }

    if (failures) {
        printf("FAIL: test_h3_vae_gate_match failures=%d\n", failures);
        return 1;
    }
    printf("PASS: test_h3_vae_gate_match (OUTPUT residual + alias rules + guards)\n");
    return 0;
}
