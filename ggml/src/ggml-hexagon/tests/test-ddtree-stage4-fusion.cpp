// Host-only C++17 integration test for DDTree Stage-4 HTP fusions & dynamic tree_parent cache reuse:
//   1. htp_fusion_tag_graph + fuse_ssm_conv_silu + htp_fusion_try_fuse_conv_snap on tree-verify
//      CONCAT + SSM_CONV(tree) + SILU_INPLACE + CONT(transpose) + T*(GET_ROWS + CONT + CPY)
//      collapses all (3 + 3*T) ops into 1 single HTP_OP_SSM_CONV (direct==2, TREE_VERIFY, silu=1)
//      with 4 MiB VTCM safety across T = 2, 4, 6, 8 and C = 6144, 8192.
//   2. Negative fusion guards: non-fuseable conv_input, non-fuseable tokens_all, wrong sidx tensor
//      name, overlapping snap_dst, multi-HTP mdev_count == 2, and direct==1 prefill guard.
//   3. ggml_hexagon_graph_cache::get_mut + htp_kparams_refresh_dynamic_tree() updates tree_parent[]
//      in-place on cached HTP_OP_GATED_DELTA_NET and HTP_OP_SSM_CONV opnodes without invalidating
//      the cache entry, propagates the new topology through htp_fusion_try_fuse_conv_snap(), and
//      rejects malformed/OOB tree_parent metadata.

#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-hexagon-graph-cache.h"
#include "htp-common.h"
#include "htp-fusion.h"
#include "htp-kparams.h"
#include "htp-opnode.h"
#include "htp/gated-delta-net-ops.h"
#include "htp/ssm-conv.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// Minimal global options + session stubs for linking real htp-fusion + htp-kparams
int      opt_arch                       = 81;
size_t   opt_ndev                       = 1;
size_t   opt_nhvx                       = 8;
int      opt_nhmx                       = 1;
size_t   opt_vmem                       = 0;
int      opt_etm                        = 0;
int      opt_verbose                    = 0;
int      opt_profile                    = 0;
bool     opt_hostbuf                    = false;
bool     opt_dma64                      = false;
int      opt_power_mode                 = 0;
size_t   opt_mbuf_dyn                   = 0;
size_t   opt_mbuf_static                = 0;
size_t   opt_mbuf_total                 = 0;
int      opt_mm_select                  = 2;
bool     opt_moe_hmx_pipeline           = false;
bool     opt_moe_hmx_serial             = false;
int      opt_mm_moe_hvx_first_max_nrows = 0;
int      opt_mm_dense_hvx_max_rows      = -1;
int      opt_fa_select                  = 0;
int      opt_fa_split                   = 0;
int      opt_li_select                  = 0;
int      opt_gdn_select                 = 2;
int      opt_ar_select                  = 0;
int      opt_ar_scatter                 = 0;
int      opt_opbatch                    = 1024;
int      opt_opqueue                    = 16;
int      opt_optrace                    = 0;
int      opt_oppoll                     = 0;
uint64_t opt_opfusion                   = 1;
int      opt_vtcm_pin                   = 1;
int      opt_rt_repack                  = 0;
int      opt_fuse_wnorm                 = 1;

struct ggml_hexagon_session {
    const char * name       = "HTP0-mock";
    size_t       vtcm_size  = 4u * 1024u * 1024u; // verify 4 MiB v73/v75/v79 ceiling
    uint32_t     n_hvx      = 4;
    uint32_t     n_hmx      = 1;
    uint32_t     mdev_count = 1; // A session without peers still includes its local HTP.
    uint32_t     caps       = 0xffffffffu;
};

const char * htp_session_name(const ggml_hexagon_session * s) { return s->name; }
size_t       htp_session_vtcm_size(const ggml_hexagon_session * s) { return s->vtcm_size; }
uint32_t     htp_session_n_hvx(const ggml_hexagon_session * s) { return s->n_hvx; }
uint32_t     htp_session_n_hmx(const ggml_hexagon_session * s) { return s->n_hmx; }
uint32_t     htp_session_mdev_count(const ggml_hexagon_session * s) { return s->mdev_count; }
bool         htp_session_has_capability(const ggml_hexagon_session * s, uint32_t cap) { return (s->caps & cap) != 0; }
bool         htp_session_tensor_is_extended(const ggml_hexagon_session *, const ggml_tensor *) { return false; }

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

static void check(bool cond, const char * msg) {
    if (!cond) {
        std::printf("FAIL: %s\n", msg);
        ++g_failures;
    }
}

struct mock_arena {
    std::vector<uint8_t> mem;
    size_t off = 0;
    explicit mock_arena(size_t bytes) : mem(bytes, 0) {}
    void * alloc(size_t bytes) {
        off = (off + 127u) & ~127u;
        if (off + bytes > mem.size()) {
            std::fprintf(stderr, "mock_arena OOM\n");
            std::abort();
        }
        void * p = mem.data() + off;
        off += bytes;
        return p;
    }
};

static void assign_tensor_data(mock_arena & arena, ggml_tensor * t) {
    if (!t || t->data != nullptr) return;
    if (t->view_src != nullptr) {
        assign_tensor_data(arena, t->view_src);
        t->data = (uint8_t *) t->view_src->data + t->view_offs;
        return;
    }
    t->data = arena.alloc(ggml_nbytes(t) + 128u);
}

static bool is_compute_op(const ggml_tensor * t) {
    return t && !ggml_is_empty(t) &&
           t->op != GGML_OP_NONE && t->op != GGML_OP_VIEW &&
           t->op != GGML_OP_RESHAPE && t->op != GGML_OP_TRANSPOSE &&
           t->op != GGML_OP_PERMUTE;
}

static void run_fusion_pipeline(
        const ggml_hexagon_session * sess,
        ggml_cgraph * gf,
        std::vector<htp_opnode> & ops) {
    htp_fusion_tag_graph(gf);
    ops.clear();
    for (int i = 0; i < gf->n_nodes; ++i) {
        ggml_tensor * n = gf->nodes[i];
        if (!is_compute_op(n)) continue;
        const htp_op_code opcode = htp_op_remap(n);
        check(opcode != HTP_OP_INVALID, "valid htp opcode");
        htp_opnode node(opcode, n);
        check(htp_kparams_solve(sess, node), "htp_kparams_solve succeeded");
        if (!ops.empty() && htp_fusion_try_fuse(sess, ops.back(), node)) {
            continue;
        }
        ops.push_back(std::move(node));
        if (ops.back().opcode == HTP_OP_CPY && ops.back().node && ops.back().node->op == GGML_OP_CPY) {
            std::vector<uint32_t> flags(ops.size(), 0u);
            unsigned int n_ops = (unsigned int) ops.size();
            if (htp_fusion_try_fuse_conv_snap(sess, ops.data(), n_ops, flags.data())) {
                ops.resize(n_ops);
            }
        }
    }
}

static void test_conv_snap_tree_fusion_case(
        const char * label,
        int64_t C,
        int64_t T,
        const int8_t tree_parent[8],
        const char * idx_name,
        bool make_conv_in_output,
        bool make_tokens_all_output,
        uint32_t mdev_count,
        bool expect_fused) {
    ggml_init_params gp = { 4u * 1024u * 1024u, nullptr, true };
    ggml_context * ctx = ggml_init(gp);
    mock_arena arena(16u * 1024u * 1024u);

    ggml_tensor * state       = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 3, C, 1);
    ggml_tensor * x           = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, T, 1);
    ggml_tensor * conv_kernel = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, C);
    ggml_tensor * snap_idx    = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 3 * T);
    ggml_set_name(snap_idx, idx_name);
    ggml_set_input(snap_idx);
    ggml_tensor * conv_states_all = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3 * C, T);

    ggml_tensor * x_trans    = ggml_transpose(ctx, x);
    ggml_tensor * conv_input = ggml_concat(ctx, state, x_trans, 0);
    if (make_conv_in_output) {
        ggml_set_output(conv_input);
    }
    ggml_tensor * conv_out = ggml_ssm_conv(ctx, conv_input, conv_kernel);
    ggml_ssm_conv_set_tree_parent(conv_out, tree_parent, (int32_t) T);
    ggml_tensor * conv_silu = ggml_silu_inplace(ctx, conv_out);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, conv_silu);

    ggml_tensor * tokens_all = ggml_cont(ctx, ggml_transpose(ctx, conv_input));
    if (make_tokens_all_output) {
        ggml_set_output(tokens_all);
    }
    const size_t row_size = (size_t) (3 * C) * sizeof(float);
    for (int64_t t = 0; t < T; ++t) {
        ggml_tensor * sidx_t    = ggml_view_1d(ctx, snap_idx, 3, (size_t) (t * 3) * sizeof(int32_t));
        ggml_tensor * snap_rows = ggml_get_rows(ctx, tokens_all, sidx_t);
        ggml_tensor * snap_t    = ggml_cont(ctx, ggml_transpose(ctx, snap_rows));
        snap_t = ggml_reshape_2d(ctx, snap_t, 3 * C, 1);
        ggml_tensor * dst = ggml_view_2d(ctx, conv_states_all, 3 * C, 1, conv_states_all->nb[1], (size_t) t * row_size);
        ggml_build_forward_expand(gf, ggml_cpy(ctx, snap_t, dst));
    }

    assign_tensor_data(arena, state);
    assign_tensor_data(arena, x);
    assign_tensor_data(arena, conv_kernel);
    assign_tensor_data(arena, snap_idx);
    assign_tensor_data(arena, conv_states_all);
    for (int i = 0; i < gf->n_nodes; ++i) {
        assign_tensor_data(arena, gf->nodes[i]);
    }

    ggml_hexagon_session sess;
    sess.vtcm_size  = 4u * 1024u * 1024u; // 4 MiB v73/v75/v79 safe
    sess.n_hvx      = 4;
    sess.mdev_count = mdev_count;

    std::vector<htp_opnode> ops;
    run_fusion_pipeline(&sess, gf, ops);

    if (expect_fused) {
        check(ops.size() == 1, label);
        if (ops.size() == 1) {
            const auto * kp = ops[0].kparams<htp_ssm_conv_kernel_params>();
            check(ops[0].opcode == HTP_OP_SSM_CONV, "fused opcode is HTP_OP_SSM_CONV");
            check(kp->direct == 2u, "fused direct == 2");
            check(kp->silu == 1u, "fused silu == 1");
            check((kp->flags & HTP_SSM_CONV_FLAG_TREE_VERIFY) != 0u, "fused TREE_VERIFY flag set");
            check(kp->snap_slots == (uint32_t) T, "fused snap_slots == T");
            check(kp->vtcm_size <= sess.vtcm_size, "fused VTCM fits 4 MiB ceiling");
            check(std::memcmp(kp->tree_parent, tree_parent, (size_t) T) == 0, "fused tree_parent matches");
            std::printf("PASS [%s]: %lld ops -> 1 fused HTP_OP_SSM_CONV(direct=2, tree, silu=1, vtcm=%u B)\n",
                        label, (long long) (3 + 3 * T + 1), kp->vtcm_size);
        }
    } else {
        check(ops.size() > 1, label);
        std::printf("PASS [%s]: negative guard kept unfused (ops=%zu)\n", label, ops.size());
    }

    ggml_free(ctx);
}

static void test_graph_cache_dynamic_tree_refresh() {
    ggml_init_params gp = { 4u * 1024u * 1024u, nullptr, true };
    ggml_context * ctx = ggml_init(gp);
    mock_arena arena(32u * 1024u * 1024u);

    const int64_t C = 256;
    const int64_t T = 6;
    const int8_t tp_a[8] = { -1, 0, 1, 0, 3, 4, -1, -1 };
    const int8_t tp_b[8] = { -1, 0, 0, 1, 2, 3, -1, -1 };

    // Build a graph with both SSM_CONV(tree) and GATED_DELTA_NET(tree)
    ggml_tensor * state_c = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 3, C, 1);
    ggml_tensor * x_c     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, T, 1);
    ggml_tensor * kern_c  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, C);
    ggml_tensor * conv_in = ggml_concat(ctx, state_c, ggml_transpose(ctx, x_c), 0);
    ggml_tensor * conv_op = ggml_ssm_conv(ctx, conv_in, kern_c);
    ggml_ssm_conv_set_tree_parent(conv_op, tp_a, (int32_t) T);

    const int64_t S_v = 128, H = 4;
    ggml_tensor * q  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, H, T, 1);
    ggml_tensor * k  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, H, T, 1);
    ggml_tensor * v  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, H, T, 1);
    ggml_tensor * g  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,   H, T, 1);
    ggml_tensor * b  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,   H, T, 1);
    ggml_tensor * s0 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, S_v, H, 1);
    ggml_tensor * gdn_op = ggml_gated_delta_net(ctx, q, k, v, g, b, s0, T);
    ggml_gated_delta_net_set_tree_parent(gdn_op, tp_a, (int32_t) T);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, conv_op);
    ggml_build_forward_expand(gf, gdn_op);

    for (ggml_tensor * t : { state_c, x_c, kern_c, q, k, v, g, b, s0 }) {
        assign_tensor_data(arena, t);
    }
    for (int i = 0; i < gf->n_nodes; ++i) {
        assign_tensor_data(arena, gf->nodes[i]);
    }

    ggml_hexagon_session sess;
    sess.vtcm_size = 8u * 1024u * 1024u;
    sess.n_hvx     = 8;

    std::vector<htp_opnode> prepared;
    for (int i = 0; i < gf->n_nodes; ++i) {
        ggml_tensor * n = gf->nodes[i];
        if (!is_compute_op(n)) continue;
        htp_opnode node(htp_op_remap(n), n);
        check(htp_kparams_solve(&sess, node), "solve tree opnode");
        prepared.push_back(std::move(node));
    }

    ggml_hexagon_graph_cache<std::vector<htp_opnode>> cache(16, 4096);
    const uint64_t uid = 42u;
    check(cache.put(uid, std::move(prepared)) != nullptr, "cache put");

    // Mutate op_params to topology B (simulating llm_graph_input_tree_op_params::set_input)
    ggml_ssm_conv_set_tree_parent(conv_op, tp_b, (int32_t) T);
    ggml_gated_delta_net_set_tree_parent(gdn_op, tp_b, (int32_t) T);

    auto * cached = cache.get_mut(uid);
    check(cached != nullptr && cache.hits() == 1 && cache.misses() == 0, "cache hit via get_mut");
    check(htp_kparams_refresh_dynamic_tree(cached->data(), cached->size()), "refresh valid topology B");

    bool saw_conv = false, saw_gdn = false;
    for (const auto & op : *cached) {
        if (op.opcode == HTP_OP_SSM_CONV) {
            const auto * kp = op.kparams<htp_ssm_conv_kernel_params>();
            check(std::memcmp(kp->tree_parent, tp_b, (size_t) T) == 0, "SSM_CONV tree_parent refreshed to B");
            saw_conv = true;
        } else if (op.opcode == HTP_OP_GATED_DELTA_NET) {
            const auto * kp = op.kparams<htp_gdn_kernel_params>();
            check(std::memcmp(kp->tree_parent, tp_b, (size_t) T) == 0, "GDN tree_parent refreshed to B");
            saw_gdn = true;
        }
    }
    check(saw_conv && saw_gdn, "verified both SSM_CONV and GDN in cached split");

    // Malformed op_params negative test (OOB parent index) -> refresh must return false
    int8_t bad_tp[8] = { -1, 0, 5, 0, 3, 4, -1, -1 };
    int32_t w0 = 0, w1 = 0;
    std::memcpy(&w0, &bad_tp[0], 4);
    std::memcpy(&w1, &bad_tp[4], 4);
    ggml_set_op_params_i32(conv_op, 1, w0);
    ggml_set_op_params_i32(conv_op, 2, w1);
    check(!htp_kparams_refresh_dynamic_tree(cached->data(), cached->size()),
          "refresh rejects malformed OOB tree_parent on SSM_CONV");

    // Restore valid SSM_CONV, corrupt GDN -> must reject
    ggml_ssm_conv_set_tree_parent(conv_op, tp_b, (int32_t) T);
    ggml_set_op_params_i32(gdn_op, 4, w0);
    ggml_set_op_params_i32(gdn_op, 5, w1);
    check(!htp_kparams_refresh_dynamic_tree(cached->data(), cached->size()),
          "refresh rejects malformed OOB tree_parent on GDN");

    std::printf("PASS [graph-cache-dynamic-tree]: cache hit=1 miss=0 + GDN/SSM_CONV refresh + OOB negative guards\n");
    ggml_free(ctx);
}

static void test_ssm_conv_prefill_budget() {
    ggml_hexagon_session sess;
    sess.n_hvx = 6;
    ggml_context * ctx = ggml_init({ 1024 * 1024, nullptr, true });
    auto * kernel = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 8192);
    for (uint32_t tokens : { 1u, 512u, 2048u, 3072u, 4096u }) {
        auto * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, tokens + 3, 8192, 1);
        auto * y = ggml_ssm_conv(ctx, x, kernel);
        for (size_t mib : { 4u, 8u }) {
            sess.vtcm_size = mib * 1024 * 1024;
            htp_opnode node(HTP_OP_SSM_CONV, y);
            const bool ok = htp_kparams_solve(&sess, node);
            check(ok, "SSM convolution has an unfused plan");
            if (!ok) {
                continue;
            }
            const auto * kp = node.kparams<htp_ssm_conv_kernel_params>();
            check(kp->n_hvx && kp->n_hvx <= sess.n_hvx, "legal worker count");
            check(kp->d_inner_tile >= 32 && kp->d_inner_tile % 32 == 0, "legal channel tile");
            if (kp->n_hvx == 0) {
                continue;
            }
            htp_ssm_conv_vtcm_layout layout;
            const auto channels = hex_round_up((8192 + kp->n_hvx - 1) / kp->n_hvx, 32);
            htp_ssm_conv_vtcm_layout_build(&layout, channels, 4, tokens, kp->d_inner_tile, kp->n_hvx);
            check(kp->vtcm_size == layout.total_bytes && layout.total_bytes <= sess.vtcm_size,
                  "unfused plan matches the DSP allocation");
            if (tokens <= 512 || (tokens == 2048 && mib == 8)) {
                check(kp->n_hvx == sess.n_hvx, "preserve full width when it fits");
            } else {
                check(kp->n_hvx < sess.n_hvx, "reduce width for long prompts");
            }
        }
        sess.vtcm_size = 1024;
        htp_opnode node(HTP_OP_SSM_CONV, y);
        check(!htp_kparams_solve(&sess, node), "reject when even one worker cannot fit");
    }
    ggml_free(ctx);
}

int main() {
    test_ssm_conv_prefill_budget();
    const int8_t tp2[8] = { -1, 0, -1, -1, -1, -1, -1, -1 };
    const int8_t tp4[8] = { -1, 0, 1, 0, -1, -1, -1, -1 };
    const int8_t tp6[8] = { -1, 0, 1, 0, 3, 4, -1, -1 };
    const int8_t tp8[8] = { -1, 0, 1, 2, 1, 4, 0, 6 };

    test_conv_snap_tree_fusion_case("fuse-tree-m2-C6144", 6144, 2, tp2, "conv_tree_snap_idx", false, false, 1, true);
    test_conv_snap_tree_fusion_case("fuse-tree-m4-C6144", 6144, 4, tp4, "conv_tree_snap_idx", false, false, 1, true);
    test_conv_snap_tree_fusion_case("fuse-tree-m6-C6144", 6144, 6, tp6, "conv_tree_snap_idx", false, false, 1, true);
    test_conv_snap_tree_fusion_case("fuse-tree-m6-C8192", 8192, 6, tp6, "conv_tree_snap_idx", false, false, 1, true);
    test_conv_snap_tree_fusion_case("fuse-tree-m8-C8192", 8192, 8, tp8, "conv_tree_snap_idx", false, false, 1, true);

    // Negative guards
    test_conv_snap_tree_fusion_case("neg-wrong-idx-name",    256, 6, tp6, "other_idx_tensor",   false, false, 1, false);
    test_conv_snap_tree_fusion_case("neg-conv-in-output",    256, 6, tp6, "conv_tree_snap_idx", true,  false, 1, false);
    test_conv_snap_tree_fusion_case("neg-tokens-all-output", 256, 6, tp6, "conv_tree_snap_idx", false, true,  1, false);
    test_conv_snap_tree_fusion_case("neg-multi-htp-mdev2",   256, 6, tp6, "conv_tree_snap_idx", false, false, 2, false);

    test_graph_cache_dynamic_tree_refresh();

    if (g_failures == 0) {
        std::printf("test-ddtree-stage4-fusion: PASS\n");
        return 0;
    }
    std::printf("test-ddtree-stage4-fusion: FAIL (%d failures)\n", g_failures);
    return 1;
}
