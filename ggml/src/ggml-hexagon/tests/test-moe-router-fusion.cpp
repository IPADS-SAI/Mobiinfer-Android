// Host C++17 contract & graph-fusion unit test for:
//   Part A: MoE Router 4->1 (+ optional SCALE) -> HTP_OP_TOP_K (HTP_SORT_VARIANT_MOE_ROUTER)
//   Part B: Lookahead Multi-Source TOP_K + CONCAT(dim=0) (+ CONT) -> HTP_OP_TOP_K (HTP_SORT_VARIANT_MULTI_CONCAT)
// Links real htp-fusion.cpp, htp-kparams.cpp, htp-opnode.cpp, ggml.c, ggml-quants.c.

#include "ggml.h"
#include "ggml-impl.h"
#include "htp-common.h"
#include "htp-fusion.h"
#include "htp-kparams.h"
#include "htp/argsort-ops.h"
#include "htp/binary-ops.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// Minimal global options + session stubs required by htp-fusion / htp-kparams
int    opt_arch                       = 81;
size_t opt_ndev                       = 1;
size_t opt_nhvx                       = 8;
int    opt_nhmx                       = 1;
size_t opt_vmem                       = 0;
int    opt_etm                        = 0;
int    opt_verbose                    = 0;
int    opt_profile                    = 0;
bool   opt_hostbuf                    = false;
bool   opt_dma64                      = false;
int    opt_power_mode                 = 0;
size_t opt_mbuf_dyn                   = 0;
size_t opt_mbuf_static                = 0;
size_t opt_mbuf_total                 = 0;
int    opt_mm_select                  = 3;
bool   opt_moe_hmx_pipeline           = false;
bool   opt_moe_hmx_serial             = false;
int    opt_mm_moe_hvx_first_max_nrows = 0;
int    opt_mm_dense_hvx_max_rows      = -1;
int    opt_fa_select                  = 0;
int    opt_fa_split                   = 0;
int    opt_li_select                  = 0;
int    opt_gdn_select                 = 0;
int    opt_ar_select                  = 0;
int    opt_ar_scatter                 = 0;
int    opt_opbatch                    = 1024;
int    opt_opqueue                    = 16;
int    opt_optrace                    = 0;
int    opt_oppoll                     = 0;
uint64_t opt_opfusion                   = 1;
int    opt_vtcm_pin                   = 1;
int    opt_rt_repack                  = 0;
int    opt_fuse_wnorm                 = 1;

struct ggml_hexagon_session {
    const char *        name            = "HTP0-mock";
    size_t              vtcm_size       = 4u * 1024u * 1024u; // 4 MiB conservative v73/v75/v79 floor
    uint32_t            n_hvx           = 8;
    uint32_t            n_hmx           = 1;
    uint32_t            mdev_count      = 0; // real single-HTP device reports 0 (<= 1)
    uint32_t            caps            = 0xffffffffu;
    const ggml_tensor * extended_tensor = nullptr;
};

const char * htp_session_name(const ggml_hexagon_session * s) { return s->name; }
size_t       htp_session_vtcm_size(const ggml_hexagon_session * s) { return s->vtcm_size; }
uint32_t     htp_session_n_hvx(const ggml_hexagon_session * s) { return s->n_hvx; }
uint32_t     htp_session_n_hmx(const ggml_hexagon_session * s) { return s->n_hmx; }
uint32_t     htp_session_mdev_count(const ggml_hexagon_session * s) { return s->mdev_count; }
bool         htp_session_has_capability(const ggml_hexagon_session * s, uint32_t cap) { return (s->caps & cap) != 0; }
bool         htp_session_tensor_is_extended(const ggml_hexagon_session * s, const ggml_tensor * t) {
    return s && s->extended_tensor && t == s->extended_tensor;
}

bool ggml_hexagon_tensor_extra_is_owned(const ggml_tensor *) { return false; }
bool ggml_hexagon_tensor_is_pending_compact(const ggml_tensor *) { return false; }
void ggml_hexagon_tensor_mark_pending_compact(ggml_tensor *) {}
void ggml_hexagon_tensor_forget_pending_compact(ggml_tensor *) {}
bool ggml_hexagon_slab_meta_get(const ggml_tensor *, struct ggml_hexagon_slab_meta *) { return false; }
bool ggml_hexagon_slab_nx_fuse_enabled() { return true; }
void ggml_hexagon_slab_note_nx_fusion(bool) {}

extern "C" {
void ggml_critical_section_start(void) {}
void ggml_critical_section_end(void) {}
bool ggml_backend_buft_is_host(ggml_backend_buffer_type_t) { return false; }
enum ggml_backend_buffer_usage ggml_backend_buffer_get_usage(ggml_backend_buffer_t) { return GGML_BACKEND_BUFFER_USAGE_ANY; }
const char * ggml_backend_buffer_name(ggml_backend_buffer_t) { return "mock"; }
void ggml_backend_tensor_memset(ggml_tensor * t, uint8_t value, size_t offset, size_t size) {
    std::memset((uint8_t *) t->data + offset, value, size);
}
void ggml_backend_tensor_set(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    std::memcpy((uint8_t *) t->data + offset, data, size);
}
}

static int g_failures = 0;
#define CHECK(cond, msg)                                                \
    do {                                                                \
        if (!(cond)) {                                                  \
            std::printf("FAIL: %s (line %d)\n", (msg), __LINE__);       \
            g_failures++;                                               \
        }                                                               \
    } while (0)

struct test_arena {
    std::vector<uint8_t> mem;
    size_t               off = 0;

    explicit test_arena(size_t bytes = 16u * 1024u * 1024u) : mem(bytes, 0) {}

    void alloc(ggml_tensor * t) {
        if (!t) return;
        if (t->view_src != nullptr) {
            if (!t->view_src->data) alloc(t->view_src);
            t->data = (uint8_t *) t->view_src->data + t->view_offs;
            return;
        }
        if (t->data != nullptr) return;
        off = (off + 255u) & ~(size_t) 255u;
        const size_t nb = ggml_nbytes(t);
        if (off + nb > mem.size()) {
            std::fprintf(stderr, "test_arena OOM\n");
            std::abort();
        }
        t->data = mem.data() + off;
        off += nb;
    }

    void alloc_graph(ggml_cgraph * gf) {
        for (int i = 0; i < gf->n_leafs; ++i) alloc(gf->leafs[i]);
        for (int i = 0; i < gf->n_nodes; ++i) alloc(gf->nodes[i]);
    }
};

// Simulates the exact ggml-hexagon.cpp opbatch fusion pipeline over a ggml_cgraph.
static std::vector<htp_opnode> run_fusion_pipeline(
        const ggml_hexagon_session * sess,
        ggml_cgraph * gf,
        const ggml_tensor * flagged_node = nullptr,
        uint32_t flag_val = 0) {
    htp_fusion_tag_graph(gf);

    std::vector<htp_opnode> ops;
    std::vector<uint32_t>   flags;

    for (int i = 0; i < gf->n_nodes; ++i) {
        ggml_tensor * t = gf->nodes[i];
        if (ggml_op_is_empty(t->op) || ggml_is_empty(t)) {
            continue;
        }
        const htp_op_code opcode = htp_op_remap(t);
        if (opcode == HTP_OP_INVALID) {
            continue;
        }
        htp_opnode node(opcode, t);
        if (opcode != HTP_OP_CLAMP && opcode != HTP_OP_DIV) {
            (void) htp_kparams_solve(sess, node);
        }
        const uint32_t f = (flagged_node && t == flagged_node) ? flag_val : 0u;

        bool fused = false;
        if (opt_opfusion && !ops.empty() && f == 0 && flags.back() == 0 &&
            htp_fusion_try_fuse(sess, ops.back(), node)) {
            fused = true;
            if (ops.back().opcode == HTP_OP_DIV && ops.size() >= 4) {
                const unsigned int start = ops.size() > 6u ? (unsigned int) (ops.size() - 6u) : 0u;
                unsigned int sub_n = (unsigned int) ops.size() - start;
                if (htp_fusion_try_fuse_moe_router(sess, &ops[start], sub_n, &flags[start])) {
                    ops.resize(start + sub_n);
                    flags.resize(start + sub_n);
                }
            }
        }
        if (fused) {
            continue;
        }

        ops.push_back(node);
        flags.push_back(f);

        if (opt_opfusion && node.opcode == HTP_OP_DIV && ops.size() >= 4) {
            const unsigned int start = ops.size() > 6u ? (unsigned int) (ops.size() - 6u) : 0u;
            unsigned int sub_n = (unsigned int) ops.size() - start;
            if (htp_fusion_try_fuse_moe_router(sess, &ops[start], sub_n, &flags[start])) {
                ops.resize(start + sub_n);
                flags.resize(start + sub_n);
            }
        } else if (opt_opfusion && node.opcode == HTP_OP_CONCAT && ops.size() >= 3) {
            const unsigned int start = (unsigned int) ops.size() - 3u;
            unsigned int sub_n = 3u;
            if (htp_fusion_try_fuse_topk_concat(sess, &ops[start], sub_n, &flags[start])) {
                ops.resize(start + sub_n);
                flags.resize(start + sub_n);
            }
        }
    }

    return ops;
}

struct router_graph_refs {
    ggml_tensor * logits          = nullptr;
    ggml_tensor * probs           = nullptr;
    ggml_tensor * selected        = nullptr;
    ggml_tensor * weights_raw     = nullptr;
    ggml_tensor * weights_norm    = nullptr;
    ggml_tensor * weights_final   = nullptr;
};

static ggml_cgraph * build_router_graph(
        ggml_context * ctx,
        int64_t E,
        int64_t M,
        int64_t k,
        float cmin,
        float cmax,
        float w_scale,
        float scale_bias,
        bool extra_probs_use,
        bool extra_wraw_use,
        bool probs_output,
        bool masked_softmax,
        bool noncontig_logits,
        router_graph_refs & refs) {
    ggml_cgraph * gf = ggml_new_graph(ctx);

    ggml_tensor * logits = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, noncontig_logits ? (E + 8) : E, M);
    if (noncontig_logits) {
        logits = ggml_view_2d(ctx, logits, E, M, logits->nb[1], 0);
    }
    ggml_tensor * probs = nullptr;
    if (masked_softmax) {
        ggml_tensor * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, M);
        probs = ggml_soft_max_ext(ctx, logits, mask, 1.0f, 0.0f);
    } else {
        probs = ggml_soft_max(ctx, logits);
    }
    if (probs_output) {
        ggml_set_output(probs);
    }

    ggml_tensor * selected = ggml_top_k(ctx, probs, (int) k);
    ggml_set_output(selected); // real MoE models keep selected_experts alive for MUL_MAT_ID / slot-map!

    ggml_tensor * probs_3d    = ggml_reshape_3d(ctx, probs, 1, E, M);
    ggml_tensor * weights_raw = ggml_get_rows(ctx, probs_3d, selected);
    ggml_tensor * weights_2d  = ggml_reshape_2d(ctx, weights_raw, k, M);
    ggml_tensor * w_sum       = ggml_sum_rows(ctx, weights_2d);
    ggml_tensor * w_sum_c     = ggml_clamp(ctx, w_sum, cmin, cmax);
    ggml_tensor * w_norm      = ggml_div(ctx, weights_2d, w_sum_c);

    ggml_tensor * w_final = w_norm;
    if (w_scale != 1.0f || scale_bias != 0.0f) {
        ggml_tensor * w_3d = ggml_reshape_3d(ctx, w_norm, 1, k, M);
        w_final = ggml_scale_bias(ctx, w_3d, w_scale, scale_bias);
    }
    ggml_set_output(w_final);
    ggml_build_forward_expand(gf, w_final);

    if (extra_probs_use) {
        ggml_tensor * extra = ggml_scale(ctx, probs, 2.0f);
        ggml_set_output(extra);
        ggml_build_forward_expand(gf, extra);
    }
    if (extra_wraw_use) {
        ggml_tensor * extra = ggml_scale(ctx, weights_2d, 3.0f);
        ggml_set_output(extra);
        ggml_build_forward_expand(gf, extra);
    }

    refs.logits        = logits;
    refs.probs         = probs;
    refs.selected      = selected;
    refs.weights_raw   = weights_raw;
    refs.weights_norm  = w_norm;
    refs.weights_final = w_final;
    return gf;
}

static void test_router_positive() {
    ggml_hexagon_session sess;

    // 1. Standard 4->1 Qwen4/Qwen3.5-MoE shapes: M=1, M=6, M=64
    const int64_t ms[3] = { 1, 6, 64 };
    for (int64_t M : ms) {
        ggml_init_params p = { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        router_graph_refs refs;
        ggml_cgraph * gf = build_router_graph(ctx, 256, M, 8, 6.103515625e-5f, INFINITY, 1.0f, 0.0f,
                                              false, false, false, false, false, refs);
        test_arena arena;
        arena.alloc_graph(gf);

        opt_opfusion = 1;
        opt_fuse_wnorm = 1;
        opt_fuse_router = 1;
        auto ops = run_fusion_pipeline(&sess, gf);

        CHECK(ops.size() == 1, "router 4->1 collapses to 1 op");
        if (ops.size() == 1) {
            CHECK(ops[0].opcode == HTP_OP_TOP_K, "router opcode is HTP_OP_TOP_K");
            CHECK(ops[0].params[15] == HTP_SORT_VARIANT_MOE_ROUTER, "router variant is MOE_ROUTER");
            CHECK(ops[0].inputs.size() == 1 && ops[0].inputs[0] == refs.logits, "router src0 is logits");
            CHECK(ops[0].outputs.size() == 2 && ops[0].outputs[0] == refs.selected && ops[0].outputs[1] == refs.weights_norm,
                  "router preserves both dsts[0]=topk_idx and dsts[1]=weights_norm");
            CHECK((uint32_t) ops[0].params[3] == HTP_ROUTER_FLAG_NORM, "router flags == NORM");
            float cmin = 0.0f;
            memcpy(&cmin, &ops[0].params[0], sizeof(float));
            CHECK(fabsf(cmin - 6.103515625e-5f) < 1e-10f, "router preserves cmin");
            const auto * kp = ops[0].kparams<htp_sort_kernel_params>();
            const uint32_t expected_hvx = (M <= 1) ? 1u : (uint32_t) std::min<int64_t>(M, 8);
            CHECK(kp->n_hvx == expected_hvx, "router selects 1t for M=1 and min(M, n_hvx) for M>=2");
            CHECK(kp->vtcm_size > 0 && kp->vtcm_size <= sess.vtcm_size, "router vtcm fits 4 MiB");
        }
        ggml_free(ctx);
    }

    // 2. opt_fuse_wnorm=0 (6 raw ops -> 1 op)
    {
        ggml_init_params p = { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        router_graph_refs refs;
        ggml_cgraph * gf = build_router_graph(ctx, 256, 6, 8, 6.103515625e-5f, INFINITY, 1.0f, 0.0f,
                                              false, false, false, false, false, refs);
        test_arena arena;
        arena.alloc_graph(gf);

        opt_fuse_wnorm = 0;
        opt_fuse_router = 1;
        auto ops = run_fusion_pipeline(&sess, gf);
        opt_fuse_wnorm = 1;

        CHECK(ops.size() == 1 && ops[0].params[15] == HTP_SORT_VARIANT_MOE_ROUTER,
              "router 6->1 fuses cleanly even when opt_fuse_wnorm=0");
        ggml_free(ctx);
    }

    // 3. Trailing expert_weights_scale (5->1 with HTP_ROUTER_FLAG_NORM | HTP_ROUTER_FLAG_SCALE)
    {
        ggml_init_params p = { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        router_graph_refs refs;
        ggml_cgraph * gf = build_router_graph(ctx, 256, 6, 8, 6.103515625e-5f, INFINITY, 2.5f, 0.0f,
                                              false, false, false, false, false, refs);
        test_arena arena;
        arena.alloc_graph(gf);

        auto ops = run_fusion_pipeline(&sess, gf);
        CHECK(ops.size() == 1, "router + trailing SCALE collapses to 1 op");
        if (ops.size() == 1) {
            CHECK(ops[0].params[15] == HTP_SORT_VARIANT_MOE_ROUTER, "scaled router variant");
            CHECK((uint32_t) ops[0].params[3] == (HTP_ROUTER_FLAG_NORM | HTP_ROUTER_FLAG_SCALE), "scaled router flags");
            float ws = 0.0f;
            memcpy(&ws, &ops[0].params[2], sizeof(float));
            CHECK(fabsf(ws - 2.5f) < 1e-6f, "scaled router preserves w_scale=2.5");
            CHECK(ops[0].outputs.size() == 2 && ops[0].outputs[1] == refs.weights_final, "scaled router dst1");
        }
        ggml_free(ctx);
    }

    // 4. Alternate E in {64, 128, 512}, k in {2, 4, 16}
    const int64_t shapes[3][2] = { {64, 2}, {128, 4}, {512, 16} };
    for (int s = 0; s < 3; ++s) {
        ggml_init_params p = { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        router_graph_refs refs;
        ggml_cgraph * gf = build_router_graph(ctx, shapes[s][0], 6, shapes[s][1], 1e-4f, INFINITY, 1.0f, 0.0f,
                                              false, false, false, false, false, refs);
        test_arena arena;
        arena.alloc_graph(gf);
        auto ops = run_fusion_pipeline(&sess, gf);
        CHECK(ops.size() == 1 && ops[0].params[15] == HTP_SORT_VARIANT_MOE_ROUTER,
              "router fuses for E in {64, 128, 512}");
        ggml_free(ctx);
    }
}

static void test_router_negative_guards() {
    ggml_hexagon_session sess;

    // 1. opt_fuse_router = 0 disables fusion
    {
        ggml_init_params p = { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        router_graph_refs refs;
        ggml_cgraph * gf = build_router_graph(ctx, 256, 6, 8, 6.103515625e-5f, INFINITY, 1.0f, 0.0f,
                                              false, false, false, false, false, refs);
        test_arena arena;
        arena.alloc_graph(gf);
        opt_fuse_router = 0;
        auto ops = run_fusion_pipeline(&sess, gf);
        opt_fuse_router = 1;
        CHECK(ops.size() == 4, "opt_fuse_router=0 keeps 4 unfused router ops");
        ggml_free(ctx);
    }

    // 2. Multi-consumer on probs
    {
        ggml_init_params p = { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        router_graph_refs refs;
        ggml_cgraph * gf = build_router_graph(ctx, 256, 6, 8, 6.103515625e-5f, INFINITY, 1.0f, 0.0f,
                                              true, false, false, false, false, refs);
        test_arena arena;
        arena.alloc_graph(gf);
        auto ops = run_fusion_pipeline(&sess, gf);
        CHECK(ops.size() >= 5, "multi-consumer probs blocks router fusion");
        ggml_free(ctx);
    }

    // 3. Multi-consumer on weights_2d
    {
        ggml_init_params p = { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        router_graph_refs refs;
        ggml_cgraph * gf = build_router_graph(ctx, 256, 6, 8, 6.103515625e-5f, INFINITY, 1.0f, 0.0f,
                                              false, true, false, false, false, refs);
        test_arena arena;
        arena.alloc_graph(gf);
        auto ops = run_fusion_pipeline(&sess, gf);
        CHECK(ops.size() >= 5, "multi-consumer weights_raw blocks router fusion");
        ggml_free(ctx);
    }

    // 4. probs marked OUTPUT
    {
        ggml_init_params p = { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        router_graph_refs refs;
        ggml_cgraph * gf = build_router_graph(ctx, 256, 6, 8, 6.103515625e-5f, INFINITY, 1.0f, 0.0f,
                                              false, false, true, false, false, refs);
        test_arena arena;
        arena.alloc_graph(gf);
        auto ops = run_fusion_pipeline(&sess, gf);
        CHECK(ops.size() == 4, "OUTPUT probs blocks router fusion");
        ggml_free(ctx);
    }

    // 5. Unsupported E > 512
    {
        ggml_init_params p = { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        router_graph_refs refs;
        ggml_cgraph * gf = build_router_graph(ctx, 1024, 6, 8, 6.103515625e-5f, INFINITY, 1.0f, 0.0f,
                                              false, false, false, false, false, refs);
        test_arena arena;
        arena.alloc_graph(gf);
        auto ops = run_fusion_pipeline(&sess, gf);
        CHECK(ops.size() == 4, "E=1024 (>512) blocks router fusion");
        ggml_free(ctx);
    }

    // 6. Unsupported k > 32
    {
        ggml_init_params p = { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        router_graph_refs refs;
        ggml_cgraph * gf = build_router_graph(ctx, 256, 6, 64, 6.103515625e-5f, INFINITY, 1.0f, 0.0f,
                                              false, false, false, false, false, refs);
        test_arena arena;
        arena.alloc_graph(gf);
        auto ops = run_fusion_pipeline(&sess, gf);
        CHECK(ops.size() == 4, "k=64 (>32) blocks router fusion");
        ggml_free(ctx);
    }

    // 7. Masked softmax
    {
        ggml_init_params p = { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        router_graph_refs refs;
        ggml_cgraph * gf = build_router_graph(ctx, 256, 6, 8, 6.103515625e-5f, INFINITY, 1.0f, 0.0f,
                                              false, false, false, true, false, refs);
        test_arena arena;
        arena.alloc_graph(gf);
        auto ops = run_fusion_pipeline(&sess, gf);
        CHECK(ops.size() == 4, "masked softmax blocks router fusion");
        ggml_free(ctx);
    }

    // 8. Non-contiguous logits (mutated stride after graph construction since ggml_soft_max asserts contiguous)
    {
        ggml_init_params p = { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        router_graph_refs refs;
        ggml_cgraph * gf = build_router_graph(ctx, 256, 6, 8, 6.103515625e-5f, INFINITY, 1.0f, 0.0f,
                                              false, false, false, false, false, refs);
        test_arena arena;
        arena.alloc_graph(gf);
        refs.logits->nb[1] += 32;
        auto ops = run_fusion_pipeline(&sess, gf);
        CHECK(ops.size() == 4, "non-contiguous logits blocks router fusion");
        ggml_free(ctx);
    }

    // 9. Non-zero scale bias does NOT fold SCALE (router 4->1 stays 1 op, SCALE stays separate)
    {
        ggml_init_params p = { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        router_graph_refs refs;
        ggml_cgraph * gf = build_router_graph(ctx, 256, 6, 8, 6.103515625e-5f, INFINITY, 2.5f, 0.1f,
                                              false, false, false, false, false, refs);
        test_arena arena;
        arena.alloc_graph(gf);
        auto ops = run_fusion_pipeline(&sess, gf);
        CHECK(ops.size() == 2 && ops[0].params[15] == HTP_SORT_VARIANT_MOE_ROUTER && ops[1].opcode == HTP_OP_SCALE,
              "non-zero bias blocks SCALE folding into MOE_ROUTER");
        ggml_free(ctx);
    }

    // 10. Multi-HTP (mdev_count == 2)
    {
        ggml_hexagon_session mdev_sess = sess;
        mdev_sess.mdev_count = 2;
        ggml_init_params p = { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        router_graph_refs refs;
        ggml_cgraph * gf = build_router_graph(ctx, 256, 6, 8, 6.103515625e-5f, INFINITY, 1.0f, 0.0f,
                                              false, false, false, false, false, refs);
        test_arena arena;
        arena.alloc_graph(gf);
        auto ops = run_fusion_pipeline(&mdev_sess, gf);
        CHECK(ops.size() == 4, "multi-HTP (mdev=2) blocks router fusion");
        ggml_free(ctx);
    }

    // 11. Extended tensor
    {
        ggml_init_params p = { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        router_graph_refs refs;
        ggml_cgraph * gf = build_router_graph(ctx, 256, 6, 8, 6.103515625e-5f, INFINITY, 1.0f, 0.0f,
                                              false, false, false, false, false, refs);
        test_arena arena;
        arena.alloc_graph(gf);
        ggml_hexagon_session ext_sess = sess;
        ext_sess.extended_tensor = refs.logits;
        auto ops = run_fusion_pipeline(&ext_sess, gf);
        CHECK(ops.size() == 4, "extended logits blocks router fusion");
        ggml_free(ctx);
    }

    // 12. Q4_DSP_BOUNDARY flag on op
    {
        ggml_init_params p = { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        router_graph_refs refs;
        ggml_cgraph * gf = build_router_graph(ctx, 256, 6, 8, 6.103515625e-5f, INFINITY, 1.0f, 0.0f,
                                              false, false, false, false, false, refs);
        test_arena arena;
        arena.alloc_graph(gf);
        auto ops = run_fusion_pipeline(&sess, gf, refs.selected, HTP_OPFLAGS_Q4_DSP_BOUNDARY);
        CHECK(ops.size() == 4, "non-zero op_flags blocks router fusion");
        ggml_free(ctx);
    }

    // 13. NaN clamp bound
    {
        ggml_init_params p = { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        router_graph_refs refs;
        ggml_cgraph * gf = build_router_graph(ctx, 256, 6, 8, NAN, INFINITY, 1.0f, 0.0f,
                                              false, false, false, false, false, refs);
        test_arena arena;
        arena.alloc_graph(gf);
        auto ops = run_fusion_pipeline(&sess, gf);
        CHECK(ops.size() >= 4, "NaN clamp bound blocks router fusion");
        ggml_free(ctx);
    }

    // 14. Inverted clamp bounds (cmin > cmax)
    {
        ggml_init_params p = { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        router_graph_refs refs;
        ggml_cgraph * gf = build_router_graph(ctx, 256, 6, 8, 2.0f, 1.0f, 1.0f, 0.0f,
                                              false, false, false, false, false, refs);
        test_arena arena;
        arena.alloc_graph(gf);
        auto ops = run_fusion_pipeline(&sess, gf);
        CHECK(ops.size() >= 4, "cmin > cmax blocks router fusion");
        ggml_free(ctx);
    }

    // 15. DIV -> multi-use RESHAPE -> SCALE must NOT fold SCALE (prevents eliding shared view)
    {
        ggml_init_params p = { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_tensor * logits = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 6);
        ggml_tensor * probs  = ggml_soft_max(ctx, logits);
        ggml_tensor * sel    = ggml_top_k(ctx, probs, 8);
        ggml_set_output(sel);
        ggml_tensor * w_raw  = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, 256, 6), sel);
        ggml_tensor * w_2d   = ggml_reshape_2d(ctx, w_raw, 8, 6);
        ggml_tensor * w_sum  = ggml_clamp(ctx, ggml_sum_rows(ctx, w_2d), 6.103515625e-5f, INFINITY);
        ggml_tensor * w_norm = ggml_div(ctx, w_2d, w_sum);
        ggml_tensor * w_3d   = ggml_reshape_3d(ctx, w_norm, 1, 8, 6);
        ggml_tensor * w_sc   = ggml_scale(ctx, w_3d, 2.5f);
        ggml_tensor * w_dup  = ggml_scale(ctx, w_3d, 0.5f); // second consumer of w_3d!
        ggml_set_output(w_sc);
        ggml_set_output(w_dup);
        ggml_build_forward_expand(gf, w_sc);
        ggml_build_forward_expand(gf, w_dup);
        test_arena arena;
        arena.alloc_graph(gf);
        auto ops = run_fusion_pipeline(&sess, gf);
        CHECK(ops.size() == 3 && ops[0].params[15] == HTP_SORT_VARIANT_MOE_ROUTER &&
              (ops[0].params[3] & (int32_t) HTP_ROUTER_FLAG_SCALE) == 0 &&
              ops[1].opcode == HTP_OP_SCALE && ops[2].opcode == HTP_OP_SCALE,
              "DIV -> multi-use RESHAPE -> SCALE blocks SCALE folding");
        ggml_free(ctx);
    }

    // 16. DIV -> OUTPUT RESHAPE -> SCALE must NOT fold SCALE (preserves graph OUTPUT view)
    {
        ggml_init_params p = { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_tensor * logits = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 6);
        ggml_tensor * probs  = ggml_soft_max(ctx, logits);
        ggml_tensor * sel    = ggml_top_k(ctx, probs, 8);
        ggml_set_output(sel);
        ggml_tensor * w_raw  = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, 256, 6), sel);
        ggml_tensor * w_2d   = ggml_reshape_2d(ctx, w_raw, 8, 6);
        ggml_tensor * w_sum  = ggml_clamp(ctx, ggml_sum_rows(ctx, w_2d), 6.103515625e-5f, INFINITY);
        ggml_tensor * w_norm = ggml_div(ctx, w_2d, w_sum);
        ggml_tensor * w_3d   = ggml_reshape_3d(ctx, w_norm, 1, 8, 6);
        ggml_set_output(w_3d); // RESHAPE itself is a graph OUTPUT!
        ggml_tensor * w_sc   = ggml_scale(ctx, w_3d, 2.5f);
        ggml_set_output(w_sc);
        ggml_build_forward_expand(gf, w_sc);
        test_arena arena;
        arena.alloc_graph(gf);
        auto ops = run_fusion_pipeline(&sess, gf);
        CHECK(ops.size() == 2 && ops[0].params[15] == HTP_SORT_VARIANT_MOE_ROUTER &&
              (ops[0].params[3] & (int32_t) HTP_ROUTER_FLAG_SCALE) == 0 &&
              ops[1].opcode == HTP_OP_SCALE,
              "DIV -> OUTPUT RESHAPE -> SCALE blocks SCALE folding");
        ggml_free(ctx);
    }
    // 14. Single-chunk (M=6 <= 128) dst_w aliasing logits FUSES (warm-decode allocator layout)
    {
        ggml_init_params p = { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        router_graph_refs refs;
        ggml_cgraph * gf = build_router_graph(ctx, 256, 6, 8, 6.103515625e-5f, INFINITY, 1.0f, 0.0f,
                                              false, false, false, false, false, refs);
        test_arena arena;
        arena.alloc_graph(gf);
        // Simulate ggml buffer reuse: weights_norm aliases logits + 128B (disjoint from selected)
        refs.weights_norm->data = (uint8_t *) refs.logits->data + 128u;
        auto ops = run_fusion_pipeline(&sess, gf);
        CHECK(ops.size() == 1 && ops[0].opcode == HTP_OP_TOP_K &&
              ops[0].params[15] == HTP_SORT_VARIANT_MOE_ROUTER,
              "single-chunk M=6 dst_w aliasing logits fuses into MOE_ROUTER");
        ggml_free(ctx);
    }

    // 15. Multi-chunk (M=160 > 128) dst_w aliasing logits MUST NOT fuse
    {
        ggml_init_params p = { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        router_graph_refs refs;
        ggml_cgraph * gf = build_router_graph(ctx, 256, 160, 8, 6.103515625e-5f, INFINITY, 1.0f, 0.0f,
                                              false, false, false, false, false, refs);
        test_arena arena;
        arena.alloc_graph(gf);
        refs.weights_norm->data = (uint8_t *) refs.logits->data + 128u;
        auto ops = run_fusion_pipeline(&sess, gf);
        CHECK(ops.size() == 4, "multi-chunk M=160 dst_w aliasing logits declines router fusion");
        ggml_free(ctx);
    }

    // 16. dst_idx overlapping dst_w MUST ALWAYS decline (even for M=6)
    {
        ggml_init_params p = { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        router_graph_refs refs;
        ggml_cgraph * gf = build_router_graph(ctx, 256, 6, 8, 6.103515625e-5f, INFINITY, 1.0f, 0.0f,
                                              false, false, false, false, false, refs);
        test_arena arena;
        arena.alloc_graph(gf);
        refs.weights_norm->data = refs.selected->data;
        auto ops = run_fusion_pipeline(&sess, gf);
        CHECK(ops.size() == 4, "dst_idx overlapping dst_w always blocks router fusion");
        ggml_free(ctx);
    }
}

static void test_lookahead_positive_and_negative() {
    ggml_hexagon_session sess;

    // 1. Standard 2x TOP_K(256, 16) + CONCAT(dim=0) + CONT -> 1 op (M=1, M=6, M=64)
    const int64_t ms[3] = { 1, 6, 64 };
    for (int64_t M : ms) {
        ggml_init_params p = { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        ggml_cgraph * gf = ggml_new_graph(ctx);

        ggml_tensor * l0 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, M);
        ggml_tensor * l1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, M);
        ggml_tensor * p0 = ggml_top_k(ctx, l0, 16);
        ggml_tensor * p1 = ggml_top_k(ctx, l1, 16);
        ggml_tensor * cat = ggml_concat(ctx, p0, p1, 0);
        ggml_tensor * out = ggml_cont(ctx, cat);
        ggml_set_output(out);
        ggml_build_forward_expand(gf, out);

        test_arena arena;
        arena.alloc_graph(gf);
        auto ops = run_fusion_pipeline(&sess, gf);

        CHECK(ops.size() == 1, "lookahead 2xTOP_K+CONCAT+CONT collapses to 1 op");
        if (ops.size() == 1) {
            CHECK(ops[0].opcode == HTP_OP_TOP_K, "lookahead opcode is HTP_OP_TOP_K");
            CHECK(ops[0].params[15] == HTP_SORT_VARIANT_MULTI_CONCAT, "lookahead variant is MULTI_CONCAT");
            CHECK(ops[0].params[0] == 2 && ops[0].params[1] == 16, "lookahead n_srcs=2, k=16");
            CHECK(ops[0].inputs.size() == 2 && ops[0].inputs[0] == l0 && ops[0].inputs[1] == l1, "lookahead inputs");
            CHECK(ops[0].outputs.size() == 1 && ops[0].outputs[0] == out, "lookahead retargets CONT dst directly");
            const auto * kp = ops[0].kparams<htp_sort_kernel_params>();
            const uint32_t expected_hvx = (M <= 1) ? 1u : (uint32_t) std::min<int64_t>(M, 8);
            CHECK(kp->n_hvx == expected_hvx, "lookahead selects 1t for M=1 and min(M, n_hvx) for M>=2");
        }
        ggml_free(ctx);
    }

    // 2. Inductive 3-source Lookahead: ((TOP_K0 + TOP_K1 + CONCAT + CONT) + TOP_K2 + CONCAT + CONT) -> 1 op
    {
        ggml_init_params p = { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        ggml_cgraph * gf = ggml_new_graph(ctx);

        ggml_tensor * l0 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 6);
        ggml_tensor * l1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 6);
        ggml_tensor * l2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 6);
        ggml_tensor * p0 = ggml_top_k(ctx, l0, 16);
        ggml_tensor * p1 = ggml_top_k(ctx, l1, 16);
        ggml_tensor * c01 = ggml_cont(ctx, ggml_concat(ctx, p0, p1, 0));
        ggml_tensor * p2 = ggml_top_k(ctx, l2, 16);
        ggml_tensor * out = ggml_cont(ctx, ggml_concat(ctx, c01, p2, 0));
        ggml_set_output(out);
        ggml_build_forward_expand(gf, out);

        test_arena arena;
        arena.alloc_graph(gf);
        auto ops = run_fusion_pipeline(&sess, gf);
        CHECK(ops.size() == 1 && ops[0].params[15] == HTP_SORT_VARIANT_MULTI_CONCAT &&
              ops[0].params[0] == 3 && ops[0].inputs.size() == 3 && ops[0].outputs[0] == out,
              "inductive 3-source lookahead collapses to 1 MULTI_CONCAT op");
        ggml_free(ctx);
    }

    // 3. Negative: opt_fuse_router = 0
    {
        ggml_init_params p = { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_tensor * l0 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 6);
        ggml_tensor * l1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 6);
        ggml_tensor * out = ggml_cont(ctx, ggml_concat(ctx, ggml_top_k(ctx, l0, 16), ggml_top_k(ctx, l1, 16), 0));
        ggml_set_output(out);
        ggml_build_forward_expand(gf, out);
        test_arena arena;
        arena.alloc_graph(gf);
        opt_fuse_router = 0;
        auto ops = run_fusion_pipeline(&sess, gf);
        opt_fuse_router = 1;
        CHECK(ops.size() == 3, "opt_fuse_router=0 keeps 3 unfused lookahead ops");
        ggml_free(ctx);
    }

    // 4. Negative: multi-consumer on preds[0] (marked OUTPUT)
    {
        ggml_init_params p = { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_tensor * l0 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 6);
        ggml_tensor * l1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 6);
        ggml_tensor * p0 = ggml_top_k(ctx, l0, 16);
        ggml_set_output(p0);
        ggml_tensor * p1 = ggml_top_k(ctx, l1, 16);
        ggml_tensor * out = ggml_cont(ctx, ggml_concat(ctx, p0, p1, 0));
        ggml_set_output(out);
        ggml_build_forward_expand(gf, out);
        test_arena arena;
        arena.alloc_graph(gf);
        auto ops = run_fusion_pipeline(&sess, gf);
        CHECK(ops.size() == 3, "OUTPUT preds[0] blocks lookahead fusion");
        ggml_free(ctx);
    }

    // 5. Negative: CONCAT dim != 0 (dim == 1)
    {
        ggml_init_params p = { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_tensor * l0 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 6);
        ggml_tensor * l1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 6);
        ggml_tensor * out = ggml_cont(ctx, ggml_concat(ctx, ggml_top_k(ctx, l0, 16), ggml_top_k(ctx, l1, 16), 1));
        ggml_set_output(out);
        ggml_build_forward_expand(gf, out);
        test_arena arena;
        arena.alloc_graph(gf);
        auto ops = run_fusion_pipeline(&sess, gf);
        CHECK(ops.size() == 3, "CONCAT dim=1 blocks lookahead fusion");
        ggml_free(ctx);
    }

    // 6. Negative: mismatched k (8 vs 16)
    {
        ggml_init_params p = { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_tensor * l0 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 6);
        ggml_tensor * l1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 6);
        ggml_tensor * out = ggml_cont(ctx, ggml_concat(ctx, ggml_top_k(ctx, l0, 8), ggml_top_k(ctx, l1, 16), 0));
        ggml_set_output(out);
        ggml_build_forward_expand(gf, out);
        test_arena arena;
        arena.alloc_graph(gf);
        auto ops = run_fusion_pipeline(&sess, gf);
        CHECK(ops.size() == 3, "mismatched k blocks lookahead fusion");
        ggml_free(ctx);
    }

    // 7. Negative: mismatched E (128 vs 256)
    {
        ggml_init_params p = { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_tensor * l0 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 6);
        ggml_tensor * l1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 6);
        ggml_tensor * out = ggml_cont(ctx, ggml_concat(ctx, ggml_top_k(ctx, l0, 16), ggml_top_k(ctx, l1, 16), 0));
        ggml_set_output(out);
        ggml_build_forward_expand(gf, out);
        test_arena arena;
        arena.alloc_graph(gf);
        auto ops = run_fusion_pipeline(&sess, gf);
        CHECK(ops.size() == 3, "mismatched E blocks lookahead fusion");
        ggml_free(ctx);
    }

    // 8. Negative: E > 512
    {
        ggml_init_params p = { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_tensor * l0 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1024, 6);
        ggml_tensor * l1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1024, 6);
        ggml_tensor * out = ggml_cont(ctx, ggml_concat(ctx, ggml_top_k(ctx, l0, 16), ggml_top_k(ctx, l1, 16), 0));
        ggml_set_output(out);
        ggml_build_forward_expand(gf, out);
        test_arena arena;
        arena.alloc_graph(gf);
        auto ops = run_fusion_pipeline(&sess, gf);
        CHECK(ops.size() == 3, "E=1024 (>512) blocks lookahead fusion");
        ggml_free(ctx);
    }

    // 9. Negative: non-contiguous lookahead input
    {
        ggml_init_params p = { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_tensor * l0 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 6);
        ggml_tensor * l1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 6);
        ggml_tensor * out = ggml_cont(ctx, ggml_concat(ctx, ggml_top_k(ctx, l0, 16), ggml_top_k(ctx, l1, 16), 0));
        ggml_set_output(out);
        ggml_build_forward_expand(gf, out);
        test_arena arena;
        arena.alloc_graph(gf);
        l0->nb[1] += 32;
        auto ops = run_fusion_pipeline(&sess, gf);
        CHECK(ops.size() == 3, "non-contiguous lookahead input blocks fusion");
        ggml_free(ctx);
    }
}

int main() {
    test_router_positive();
    test_router_negative_guards();
    test_lookahead_positive_and_negative();

    if (g_failures == 0) {
        std::printf("PASS: test-moe-router-fusion\n");
        return 0;
    }
    std::printf("FAIL: test-moe-router-fusion (%d failures)\n", g_failures);
    return 1;
}
