// Host-only C++17 unit test for Qwen4 long-context QSA fusions:
//   Part A: [CONT(q)] + MUL_MAT + RELU_INPLACE + CONT(PERMUTE) + SUM_ROWS [+ ADD(bias)]
//           -> 1 HTP_OP_LIGHTNING_INDEXER (UNIT_WEIGHTS | MASK_F32 or NO_MASK)
//   Part B: GET_ROWS + r*(CONT(VIEW)) + (r-1)*ADD + SCALE(1/r)
//           -> 1 HTP_OP_GET_ROWS (HTP_GET_ROWS_KERNEL_MEAN_POOL)
//   Part C: CONT(PERMUTE) + GET_ROWS + CONT(PERMUTE) + [CAST(F16->F32)] + ADD_INPLACE
//           -> 1 HTP_OP_GET_ROWS (HTP_GET_ROWS_KERNEL_EXPAND_ADD) + TOP_K + CONT -> 1 TOP_K
//   Also verifies PR #117 RMS_NORM_MUL + ROPE on index_k_norm / index_q_norm,
//   tree_dirty (speculative tree verify), dense_skip untouched, 4 MiB VTCM safety at 8K..128K,
//   and strict multi-use / GGML_TENSOR_FLAG_OUTPUT / view / mdev / opt_li_select negative guards.
//
// Run via: ggml/src/ggml-hexagon/tests/run-qsa-longctx-fusion-test.sh

#include "ggml.h"
#include "ggml-impl.h"
#include "htp-common.h"
#include "htp-fusion.h"
#include "htp-kparams.h"
#include "htp/get-rows-ops.h"
#include "htp/htp-dcache.h"
#include "htp/htp-vtcm-pin.h"
#include "htp/lightning-indexer-ops.h"
#include "htp/rope-ops.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// ---------------------------------------------------------------------------
// Minimal global options + session stubs required by htp-fusion / htp-kparams
// ---------------------------------------------------------------------------
int      opt_arch                       = 79;
size_t   opt_ndev                       = 1;
size_t   opt_nhvx                       = 4;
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
int      opt_mm_select                  = 3;
bool     opt_moe_hmx_pipeline           = false;
bool     opt_moe_hmx_serial             = false;
int      opt_mm_moe_hvx_first_max_nrows = 0;
int      opt_mm_dense_hvx_max_rows      = -1;
int      opt_fa_select                  = 0;
int      opt_fa_split                   = 0;
int      opt_li_select                  = 2;
int      opt_gdn_select                 = 0;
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
    const char *        name            = "HTP0-mock";
    size_t              vtcm_size       = 4u * 1024u * 1024u; // conservative 4 MiB v73/v75/v79 floor
    uint32_t            n_hvx           = 4;
    uint32_t            n_hmx           = 1;
    uint32_t            mdev_count      = 0; // single-HTP reports 0 on real devices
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
#define CHECK(cond, fmt, ...)                                                                    \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__);  \
            g_failures++;                                                                        \
        }                                                                                        \
    } while (0)

struct test_arena {
    std::vector<uint8_t> mem;
    ggml_context *       ctx     = nullptr;
    uintptr_t            next_va = 0x10000000u;

    test_arena() : mem(32u * 1024u * 1024u, 0) {
        ggml_init_params p{};
        p.mem_size   = mem.size();
        p.mem_buffer = mem.data();
        p.no_alloc   = true;
        ctx          = ggml_init(p);
    }
    ~test_arena() {
        if (ctx) ggml_free(ctx);
    }

    void assign_addresses(ggml_cgraph * gf) {
        auto assign_one = [&](ggml_tensor * t) {
            if (!t || t->data != nullptr) return;
            if (t->view_src != nullptr) {
                if (t->view_src->data == nullptr) {
                    const size_t sz = std::max<size_t>(ggml_nbytes(t->view_src), 128u);
                    t->view_src->data = (void *) next_va;
                    next_va += ((sz + 4095u) & ~size_t(4095u));
                }
                t->data = (uint8_t *) t->view_src->data + t->view_offs;
                return;
            }
            const size_t sz = std::max<size_t>(ggml_nbytes(t), 128u);
            t->data = (void *) next_va;
            next_va += ((sz + 4095u) & ~size_t(4095u));
        };
        for (int i = 0; i < gf->n_leafs; ++i) assign_one(gf->leafs[i]);
        for (int i = 0; i < gf->n_nodes; ++i) assign_one(gf->nodes[i]);
    }
};

// Replay ggml-hexagon.cpp opbatch fusion pipeline on a tagged ggml_cgraph.
static std::vector<htp_opnode> run_fusion_pipeline(const ggml_hexagon_session * sess, ggml_cgraph * gf) {
    htp_fusion_tag_graph(gf);

    std::vector<htp_opnode> ops;
    ops.reserve(gf->n_nodes);

    for (int i = 0; i < gf->n_nodes; ++i) {
        ggml_tensor * t = gf->nodes[i];
        if (!t || ggml_op_is_empty(t->op) || t->op == GGML_OP_NONE ||
            t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE ||
            t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE) {
            continue;
        }
        const htp_op_code opcode = htp_op_remap(t);
        if (opcode == HTP_OP_INVALID) continue;

        htp_opnode node(opcode, t);
        if (!htp_kparams_solve(sess, node)) {
            std::fprintf(stderr, "WARN: htp_kparams_solve failed for %s (op=%d)\n", t->name, (int) t->op);
            continue;
        }

        if (opt_opfusion && !ops.empty() && htp_fusion_try_fuse(sess, ops.back(), node)) {
            continue;
        }

        ops.push_back(std::move(node));
        const htp_op_code pushed_op = ops.back().opcode;

        if (opt_opfusion) {
            auto run_window = [&](auto fn, unsigned int win) -> bool {
                const unsigned int n_all = (unsigned int) ops.size();
                if (n_all == 0) return false;
                const unsigned int start = n_all > win ? (n_all - win) : 0u;
                unsigned int sub_n = n_all - start;
                std::vector<uint32_t> flags(sub_n, 0u);
                if (!fn(sess, ops.data() + start, sub_n, flags.data())) {
                    return false;
                }
                ops.resize(start + sub_n);
                return true;
            };

            if (pushed_op == HTP_OP_SCALE) {
                run_window(htp_fusion_try_fuse_qsa_mean_pool, 40u);
            } else if (pushed_op == HTP_OP_SUM_ROWS) {
                run_window(htp_fusion_try_fuse_qsa_lightning_indexer, 5u);
            } else if (pushed_op == HTP_OP_ADD) {
                if (!run_window(htp_fusion_try_fuse_top_k_mask, 4u)) {
                    run_window(htp_fusion_try_fuse_qsa_expand_add, 5u);
                }
            }
        }
    }
    return ops;
}

struct qsa_graph_handles {
    ggml_cgraph * gf        = nullptr;
    ggml_tensor * members   = nullptr;
    ggml_tensor * members4d = nullptr;
    ggml_tensor * view0     = nullptr;
    ggml_tensor * slice0    = nullptr;
    ggml_tensor * pooled    = nullptr;
    ggml_tensor * q_cont    = nullptr;
    ggml_tensor * mm        = nullptr;
    ggml_tensor * mm4d      = nullptr;
    ggml_tensor * relu      = nullptr;
    ggml_tensor * perm      = nullptr;
    ggml_tensor * perm_cont = nullptr;
    ggml_tensor * sum_out   = nullptr;
    ggml_tensor * sum_3d    = nullptr;
    ggml_tensor * k_all     = nullptr;
    ggml_tensor * score_out = nullptr;
    ggml_tensor * score_t   = nullptr;
    ggml_tensor * gr_exp    = nullptr;
    ggml_tensor * exp0      = nullptr;
    ggml_tensor * mcast     = nullptr;
    ggml_tensor * top_k_raw = nullptr;
    ggml_tensor * top_k     = nullptr;
};

// Build exact Qwen4 build_qsa_top_k graph (lines 893-999 of src/models/qwen4exp.cpp).
static qsa_graph_handles build_qsa_graph(
        test_arena & arena,
        int64_t idx_dim,
        int64_t n_idx_h,
        int64_t r,
        int64_t n_kv,
        int64_t n_tps,
        int64_t n_stream,
        ggml_type k_type,
        bool blk_bias,
        bool kq_mask_f16,
        bool tree_dirty,
        int64_t top_k_width) {
    qsa_graph_handles h{};
    ggml_context * ctx = arena.ctx;
    const int64_t n_blocks = (n_kv + r - 1) / r;
    const int64_t n_tokens = n_tps * n_stream;
    const int64_t n_dirty  = tree_dirty ? ((n_tps + r - 2) / r + 1) : 0;

    ggml_tensor * k_cache = ggml_new_tensor_4d(ctx, k_type, idx_dim, 1, n_kv, n_stream);
    ggml_tensor * k_all   = ggml_view_3d(ctx, k_cache, idx_dim, n_kv, n_stream, k_cache->nb[2], k_cache->nb[3], 0);
    h.k_all = k_all;
    ggml_tensor * blk_cells = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, r * n_blocks, n_stream);
    ggml_tensor * blk_pos   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4 * n_blocks * n_stream);
    ggml_tensor * cell_blk  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_kv, n_stream);
    ggml_tensor * bias      = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, blk_bias ? n_blocks : n_kv, n_tps, n_stream);
    ggml_tensor * kq_mask   = ggml_new_tensor_4d(ctx, kq_mask_f16 ? GGML_TYPE_F16 : GGML_TYPE_F32, n_kv, n_tps, 1, n_stream);
    ggml_tensor * q_proj_in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, idx_dim, n_idx_h, n_tokens);
    ggml_tensor * inp_pos   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4 * n_tokens);
    ggml_tensor * k_norm_w  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, idx_dim);
    ggml_tensor * q_norm_w  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, idx_dim);
    int sections[4] = { 16, 16, 16, 16 };

    // Part B: block mean-pooling
    ggml_tensor * members = ggml_get_rows(ctx, k_all, blk_cells);
    h.members = members;
    ggml_tensor * members4d = ggml_reshape_4d(ctx, members, idx_dim, r, n_blocks, n_stream);
    h.members4d = members4d;

    ggml_tensor * pooled = nullptr;
    for (int64_t i = 0; i < r; ++i) {
        ggml_tensor * v = ggml_view_3d(ctx, members4d, idx_dim, n_blocks, n_stream,
                                       members4d->nb[2], members4d->nb[3], (size_t) i * members4d->nb[1]);
        ggml_tensor * sl = ggml_cont(ctx, v);
        if (i == 0) {
            h.view0  = v;
            h.slice0 = sl;
        }
        pooled = pooled ? ggml_add(ctx, pooled, sl) : sl;
    }
    pooled = ggml_scale(ctx, pooled, 1.0f / (float) r);
    h.pooled = pooled;

    // index_k_norm + rope_multi
    pooled = ggml_reshape_3d(ctx, pooled, idx_dim, 1, n_blocks * n_stream);
    pooled = ggml_mul(ctx, ggml_rms_norm(ctx, pooled, 1e-6f), k_norm_w);
    pooled = ggml_rope_multi(ctx, pooled, blk_pos, nullptr,
                             (int) idx_dim, sections, GGML_ROPE_TYPE_MROPE, 4096, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    pooled = ggml_reshape_3d(ctx, pooled, idx_dim, n_blocks, n_stream);

    // index_q_norm + rope_multi
    ggml_tensor * q = ggml_mul(ctx, ggml_rms_norm(ctx, q_proj_in, 1e-6f), q_norm_w);
    q = ggml_rope_multi(ctx, q, inp_pos, nullptr,
                        (int) idx_dim, sections, GGML_ROPE_TYPE_MROPE, 4096, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);

    // Part A: Lightning indexer score
    ggml_tensor * q_cont = ggml_cont(ctx, q);
    h.q_cont = q_cont;
    ggml_tensor * score = ggml_mul_mat(ctx, pooled, ggml_reshape_3d(ctx, q_cont, idx_dim, n_idx_h * n_tps, n_stream));
    h.mm = score;
    score = ggml_reshape_4d(ctx, score, n_blocks, n_idx_h, n_tps, n_stream);
    h.mm4d = score;
    score = ggml_relu_inplace(ctx, score);
    h.relu = score;
    ggml_tensor * perm = ggml_permute(ctx, score, 1, 0, 2, 3);
    h.perm = perm;
    ggml_tensor * perm_cont = ggml_cont(ctx, perm);
    h.perm_cont = perm_cont;
    score = ggml_sum_rows(ctx, perm_cont);
    h.sum_out = score;
    score = ggml_reshape_3d(ctx, score, n_blocks, n_tps, n_stream);
    h.sum_3d = score;
    if (blk_bias) {
        score = ggml_add(ctx, score, bias);
    }
    h.score_out = score;

    if (tree_dirty) {
        ggml_tensor * dirty_blk_cells = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, r * n_dirty * n_tps, 1);
        ggml_tensor * dirty_blk_pos   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4 * n_dirty * n_tps);
        ggml_tensor * dirty_bias      = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_dirty, n_tps, 1);

        ggml_tensor * members_d = ggml_get_rows(ctx, k_all, dirty_blk_cells);
        members_d = ggml_reshape_4d(ctx, members_d, idx_dim, r, n_dirty, n_tps);
        ggml_tensor * pooled_d = nullptr;
        for (int64_t i = 0; i < r; ++i) {
            ggml_tensor * sl = ggml_cont(ctx, ggml_view_3d(ctx, members_d, idx_dim, n_dirty, n_tps,
                                                           members_d->nb[2], members_d->nb[3], (size_t) i * members_d->nb[1]));
            pooled_d = pooled_d ? ggml_add(ctx, pooled_d, sl) : sl;
        }
        pooled_d = ggml_scale(ctx, pooled_d, 1.0f / (float) r);
        pooled_d = ggml_reshape_3d(ctx, pooled_d, idx_dim, 1, n_dirty * n_tps);
        pooled_d = ggml_mul(ctx, ggml_rms_norm(ctx, pooled_d, 1e-6f), k_norm_w);
        pooled_d = ggml_rope_multi(ctx, pooled_d, dirty_blk_pos, nullptr,
                                   (int) idx_dim, sections, GGML_ROPE_TYPE_MROPE, 4096, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        pooled_d = ggml_reshape_3d(ctx, pooled_d, idx_dim, n_dirty, n_tps);

        ggml_tensor * score_d = ggml_mul_mat(ctx, pooled_d, q);
        score_d = ggml_relu_inplace(ctx, score_d);
        score_d = ggml_cont(ctx, ggml_permute(ctx, score_d, 1, 0, 2, 3));
        score_d = ggml_sum_rows(ctx, score_d);
        score_d = ggml_reshape_3d(ctx, score_d, n_dirty, n_tps, 1);
        score_d = ggml_add(ctx, score_d, dirty_bias);

        score = ggml_concat(ctx, score, score_d, 0);
    }

    // Part C: expand + cast/add + top_k + cont
    ggml_tensor * score_t = ggml_cont(ctx, ggml_permute(ctx, score, 1, 0, 2, 3));
    h.score_t = score_t;
    ggml_tensor * gr_exp = ggml_get_rows(ctx, score_t, cell_blk);
    h.gr_exp = gr_exp;
    ggml_tensor * exp0 = ggml_cont(ctx, ggml_permute(ctx, gr_exp, 1, 0, 2, 3));
    h.exp0 = exp0;

    ggml_tensor * expanded = nullptr;
    if (blk_bias) {
        ggml_tensor * mask = kq_mask->type == GGML_TYPE_F32 ? kq_mask : ggml_cast(ctx, kq_mask, GGML_TYPE_F32);
        h.mcast = (kq_mask->type == GGML_TYPE_F32) ? nullptr : mask;
        expanded = ggml_add_inplace(ctx, exp0, ggml_reshape_3d(ctx, mask, n_kv, n_tps, n_stream));
    } else {
        expanded = ggml_add_inplace(ctx, exp0, bias);
    }

    ggml_tensor * top_k_raw = ggml_top_k(ctx, expanded, (int) top_k_width);
    h.top_k_raw = top_k_raw;
    ggml_tensor * top_k = ggml_cont(ctx, top_k_raw);
    h.top_k = top_k;
    ggml_tensor * top_k_4d = ggml_reshape_4d(ctx, top_k, top_k_width, n_tps, 1, n_stream);

    h.gf = ggml_new_graph_custom(ctx, 2048, false);
    ggml_build_forward_expand(h.gf, top_k_4d);
    arena.assign_addresses(h.gf);
    return h;
}

static size_t count_op(const std::vector<htp_opnode> & ops, htp_op_code code) {
    size_t n = 0;
    for (const auto & o : ops) if (o.opcode == code) n++;
    return n;
}

// ---------------------------------------------------------------------------
// T0: Default behavior (opt_fuse_qsa_expand_add == 1) fires Part C EXPAND_ADD
//     cleanly, and explicit opt-out (opt_fuse_qsa_expand_add == 0) keeps Parts
//     A+B+TOP_K active while bypassing Part C without tagging Part C intermediates.
// ---------------------------------------------------------------------------
static void test_t0_default_expand_add_and_opt_out() {
    CHECK(opt_fuse_qsa_expand_add == 1,
          "T0: opt_fuse_qsa_expand_add must default to 1 (got %d)", opt_fuse_qsa_expand_add);

    ggml_hexagon_session sess{};
    sess.vtcm_size = 4u * 1024u * 1024u;
    sess.n_hvx     = 4;
    sess.n_hmx     = 1;
    opt_opfusion   = 1;
    opt_li_select  = 2;

    auto count_get_rows_kind = [](const std::vector<htp_opnode> & ops, uint8_t kind) {
        size_t n = 0;
        for (const auto & o : ops) {
            if (o.opcode == HTP_OP_GET_ROWS &&
                o.kparams<htp_get_rows_kernel_params>()->kernel_type == kind) {
                n++;
            }
        }
        return n;
    };

    // Default ON: Normal 8K (blk_bias=true, kq_mask_f16=true): Parts A+B+C+TOP_K = 6 ops
    {
        test_arena arena;
        auto h = build_qsa_graph(arena, 128, 8, 4, 8192, 1, 1,
                                 GGML_TYPE_F16, /*blk_bias=*/true, /*kq_mask_f16=*/true,
                                 /*tree_dirty=*/false, 2048);
        auto fused = run_fusion_pipeline(&sess, h.gf);
        CHECK(fused.size() == 6u,
              "T0 normal default ON: expected 6 ops (Parts A+B+C+TOP_K fused), got %zu", fused.size());
        CHECK(count_get_rows_kind(fused, HTP_GET_ROWS_KERNEL_MEAN_POOL) == 1u,
              "T0 normal default ON: Part B MEAN_POOL must fire by default");
        CHECK(count_get_rows_kind(fused, HTP_GET_ROWS_KERNEL_EXPAND_ADD) == 1u,
              "T0 normal default ON: Part C EXPAND_ADD must fire by default");
        CHECK(count_op(fused, HTP_OP_LIGHTNING_INDEXER) == 1u,
              "T0 normal default ON: Part A LIGHTNING_INDEXER must fire by default");
    }

    // Explicit opt-out: opt_fuse_qsa_expand_add = 0 bypasses Part C cleanly
    opt_fuse_qsa_expand_add = 0;

    // Normal 8K (blk_bias=true, kq_mask_f16=true): 6 + 4 unfused Part C = 10 ops
    {
        test_arena arena;
        auto h = build_qsa_graph(arena, 128, 8, 4, 8192, 1, 1,
                                 GGML_TYPE_F16, /*blk_bias=*/true, /*kq_mask_f16=*/true,
                                 /*tree_dirty=*/false, 2048);
        auto fused = run_fusion_pipeline(&sess, h.gf);
        CHECK(fused.size() == 10u,
              "T0 normal opt-out: expected 10 ops (Parts A+B+TOP_K fused, Part C bypassed), got %zu", fused.size());
        CHECK(count_get_rows_kind(fused, HTP_GET_ROWS_KERNEL_MEAN_POOL) == 1u,
              "T0 normal opt-out: Part B MEAN_POOL must fire");
        CHECK(count_get_rows_kind(fused, HTP_GET_ROWS_KERNEL_EXPAND_ADD) == 0u,
              "T0 normal opt-out: Part C EXPAND_ADD must be bypassed");
        CHECK(count_op(fused, HTP_OP_LIGHTNING_INDEXER) == 1u,
              "T0 normal opt-out: Part A LIGHTNING_INDEXER must fire");
        CHECK(count_op(fused, HTP_OP_ROPE) == 2u,
              "T0 normal opt-out: RMS_NORM_MUL+ROPE must fire");
        CHECK(!fused.empty() && fused.back().opcode == HTP_OP_TOP_K && fused.back().outputs[0] == h.top_k,
              "T0 normal opt-out: TOP_K+CONT must fire");
        CHECK(!ggml_hexagon_tensor_is_fuseable(h.score_t) &&
              !ggml_hexagon_tensor_is_fuseable(h.gr_exp)  &&
              !ggml_hexagon_tensor_is_fuseable(h.exp0)    &&
              !ggml_hexagon_tensor_is_fuseable(h.mcast),
              "T0 normal opt-out: Part C intermediates must not be tagged HTP_TENSOR_FUSEABLE when gated off");
    }

    // tree_dirty 32K: 10 + 4 unfused Part C = 14 ops
    {
        test_arena arena;
        auto h = build_qsa_graph(arena, 128, 8, 4, 32768, 6, 1,
                                 GGML_TYPE_F16, /*blk_bias=*/true, /*kq_mask_f16=*/true,
                                 /*tree_dirty=*/true, 2048);
        auto fused = run_fusion_pipeline(&sess, h.gf);
        CHECK(fused.size() == 14u,
              "T0 tree_dirty opt-out: expected 14 ops, got %zu", fused.size());
        CHECK(count_get_rows_kind(fused, HTP_GET_ROWS_KERNEL_MEAN_POOL) == 2u,
              "T0 tree_dirty opt-out: both MEAN_POOL ops must fire");
        CHECK(count_get_rows_kind(fused, HTP_GET_ROWS_KERNEL_EXPAND_ADD) == 0u,
              "T0 tree_dirty opt-out: EXPAND_ADD must be bypassed");
        CHECK(count_op(fused, HTP_OP_LIGHTNING_INDEXER) == 2u,
              "T0 tree_dirty opt-out: both LIGHTNING_INDEXER ops must fire");
        CHECK(!fused.empty() && fused.back().opcode == HTP_OP_TOP_K && fused.back().outputs[0] == h.top_k,
              "T0 tree_dirty opt-out: TOP_K+CONT must fire");
    }

    // !blk_bias 8K: 6 + 3 unfused Part C (4-op F32 path) = 9 ops
    {
        test_arena arena;
        auto h = build_qsa_graph(arena, 128, 8, 4, 8192, 1, 1,
                                 GGML_TYPE_F16, /*blk_bias=*/false, /*kq_mask_f16=*/false,
                                 /*tree_dirty=*/false, 2048);
        auto fused = run_fusion_pipeline(&sess, h.gf);
        CHECK(fused.size() == 9u,
              "T0 !blk_bias opt-out: expected 9 ops, got %zu", fused.size());
        CHECK(count_get_rows_kind(fused, HTP_GET_ROWS_KERNEL_MEAN_POOL) == 1u,
              "T0 !blk_bias opt-out: MEAN_POOL must fire");
        CHECK(count_get_rows_kind(fused, HTP_GET_ROWS_KERNEL_EXPAND_ADD) == 0u,
              "T0 !blk_bias opt-out: EXPAND_ADD must be bypassed");
        CHECK(count_op(fused, HTP_OP_LIGHTNING_INDEXER) == 1u,
              "T0 !blk_bias opt-out: LIGHTNING_INDEXER must fire");
    }

    opt_fuse_qsa_expand_add = 1;
    std::printf("PASS: T0 default opt_fuse_qsa_expand_add=1 fires Part C and opt-out=0 bypasses cleanly\n");
}

// ---------------------------------------------------------------------------
// T1: Full QSA long-context fusion across 8K / 32K / 64K / 128K, r=4/8/16, F16/Q8_0/F32 K
// ---------------------------------------------------------------------------
static void test_t1_longctx_positive() {
    opt_fuse_qsa_expand_add = 1;
    ggml_hexagon_session sess{};
    sess.vtcm_size = 4u * 1024u * 1024u; // conservative 4 MiB v73/v75/v79 floor
    sess.n_hvx     = 4;
    sess.n_hmx     = 1;

    struct cfg {
        int64_t   n_kv;
        int64_t   r;
        int64_t   n_tps;
        int64_t   n_stream;
        ggml_type k_type;
        int       li_select;
    };
    const cfg cases[] = {
        {   8192,  4, 1, 1, GGML_TYPE_F16,  2 },
        {  32768,  4, 1, 1, GGML_TYPE_Q8_0, 2 },
        {  65536,  8, 1, 1, GGML_TYPE_F16,  2 },
        { 131072, 16, 1, 1, GGML_TYPE_F32,  2 },
        {   8192,  4, 6, 1, GGML_TYPE_F16,  2 },
        {   8192,  4, 2, 2, GGML_TYPE_F16,  1 }, // HVX fallback + multi-stream
    };

    for (const auto & c : cases) {
        test_arena arena;
        opt_opfusion  = 1;
        opt_li_select = c.li_select;
        auto h = build_qsa_graph(arena, 128, 8, c.r, c.n_kv, c.n_tps, c.n_stream,
                                 c.k_type, /*blk_bias=*/true, /*kq_mask_f16=*/true,
                                 /*tree_dirty=*/false, 2048);

        // Unfused baseline count (with opt_opfusion = 0)
        opt_opfusion = 0;
        auto unfused = run_fusion_pipeline(&sess, h.gf);
        // Fused count
        opt_opfusion = 1;
        auto fused   = run_fusion_pipeline(&sess, h.gf);

        // Expected fused ops (per Full-Attention layer!):
        //   [0] HTP_OP_GET_ROWS (MEAN_POOL)
        //   [1] HTP_OP_ROPE (RMS_NORM_MUL + ROPE on pooled K)
        //   [2] HTP_OP_ROPE (RMS_NORM_MUL + ROPE on Q)
        //   [3] HTP_OP_LIGHTNING_INDEXER (HMX or HVX, UNIT_WEIGHTS | MASK_F32)
        //   [4] HTP_OP_GET_ROWS (EXPAND_ADD)
        //   [5] HTP_OP_TOP_K (with CONT absorbed)
        // Total = 6 ops! (down from 2*r+1 + 3 + 3 + 6 + 5 + 2 = 2*r + 20 ops!)
        const size_t expected_unfused = (size_t) (2 * c.r + 20);
        CHECK(unfused.size() == expected_unfused,
              "n_kv=%lld r=%lld unfused=%zu expected=%zu",
              (long long) c.n_kv, (long long) c.r, unfused.size(), expected_unfused);
        CHECK(fused.size() == 6u,
              "n_kv=%lld r=%lld n_tps=%lld n_stream=%lld li=%d fused=%zu expected=6",
              (long long) c.n_kv, (long long) c.r, (long long) c.n_tps, (long long) c.n_stream, c.li_select, fused.size());

        if (fused.size() == 6u) {
            CHECK(fused[0].opcode == HTP_OP_GET_ROWS &&
                  fused[0].kparams<htp_get_rows_kernel_params>()->kernel_type == HTP_GET_ROWS_KERNEL_MEAN_POOL &&
                  fused[0].kparams<htp_get_rows_kernel_params>()->pool_ratio == (uint32_t) c.r &&
                  fused[0].kparams<htp_get_rows_kernel_params>()->vtcm_size <= sess.vtcm_size,
                  "Part B MEAN_POOL mismatch");

            CHECK(fused[1].opcode == HTP_OP_ROPE &&
                  (fused[1].kparams<htp_rope_kernel_params>()->fuse_flags & HTP_ROPE_FUSE_RMS_NORM_MUL) != 0,
                  "index_k_norm RMS_NORM_MUL+ROPE should fire automatically");
            CHECK(fused[2].opcode == HTP_OP_ROPE &&
                  (fused[2].kparams<htp_rope_kernel_params>()->fuse_flags & HTP_ROPE_FUSE_RMS_NORM_MUL) != 0,
                  "index_q_norm RMS_NORM_MUL+ROPE should fire automatically");

            const auto * lkp = fused[3].kparams<htp_lid_kernel_params>();
            CHECK(fused[3].opcode == HTP_OP_LIGHTNING_INDEXER &&
                  lkp->flags == (HTP_LID_FLAG_UNIT_WEIGHTS | HTP_LID_FLAG_MASK_F32) &&
                  lkp->kernel_type == (c.li_select >= 2 ? HTP_LID_KERNEL_HMX : HTP_LID_KERNEL_HVX) &&
                  lkp->vtcm_size <= sess.vtcm_size,
                  "Part A LIGHTNING_INDEXER mismatch (op=%d flags=0x%x ktype=%u vtcm=%u)",
                  (int) fused[3].opcode, (unsigned) lkp->flags, (unsigned) lkp->kernel_type, (unsigned) lkp->vtcm_size);

            const auto * ekp = fused[4].kparams<htp_get_rows_kernel_params>();
            CHECK(fused[4].opcode == HTP_OP_GET_ROWS &&
                  ekp->kernel_type == HTP_GET_ROWS_KERNEL_EXPAND_ADD &&
                  ekp->vtcm_size <= sess.vtcm_size &&
                  fused[4].inputs.size() == 3 && fused[4].inputs[2]->type == GGML_TYPE_F16,
                  "Part C EXPAND_ADD mismatch");

            CHECK(fused[5].opcode == HTP_OP_TOP_K && fused[5].outputs[0] == h.top_k,
                  "Part C TOP_K+CONT mismatch");
        }
    }
    opt_fuse_qsa_expand_add = 0;
    std::printf("PASS: T1 long-context 8K/32K/64K/128K (r=4/8/16, F16/Q8_0/F32 K, HMX/HVX, 4MiB VTCM): 28..52 -> 6 ops/layer\n");
}

// ---------------------------------------------------------------------------
// T2: Speculative tree_dirty full QSA graph (both main + dirty chains fused!)
// ---------------------------------------------------------------------------
static void test_t2_tree_dirty() {
    opt_fuse_qsa_expand_add = 1;
    ggml_hexagon_session sess{};
    sess.vtcm_size = 4u * 1024u * 1024u;
    sess.n_hvx     = 4;
    sess.n_hmx     = 1;
    opt_li_select  = 2;

    for (int64_t r : { 4, 8, 16 }) {
        test_arena arena;
        auto h = build_qsa_graph(arena, 128, 8, r, 32768, /*n_tps=*/6, /*n_stream=*/1,
                                 GGML_TYPE_F16, /*blk_bias=*/true, /*kq_mask_f16=*/true,
                                 /*tree_dirty=*/true, 2048);

        opt_opfusion = 0;
        auto unfused = run_fusion_pipeline(&sess, h.gf);
        opt_opfusion = 1;
        auto fused   = run_fusion_pipeline(&sess, h.gf);

        // Expected fused ops with tree_dirty:
        //   Main:  MEAN_POOL (1) + ROPE_K (1) + ROPE_Q (1) + LIGHTNING_INDEXER (1)
        //   Dirty: MEAN_POOL (1) + ROPE_KD (1) + LIGHTNING_INDEXER_D (1) + CONCAT (1)
        //   Tail:  EXPAND_ADD (1) + TOP_K (1)
        // Total = 10 ops! (down from 4*r + 30 ops!)
        const size_t expected_unfused = (size_t) (4 * r + 30);
        CHECK(unfused.size() == expected_unfused, "tree_dirty r=%lld unfused=%zu expected=%zu",
              (long long) r, unfused.size(), expected_unfused);
        CHECK(fused.size() == 10u, "tree_dirty r=%lld fused=%zu expected=10",
              (long long) r, fused.size());
        CHECK(count_op(fused, HTP_OP_LIGHTNING_INDEXER) == 2u, "tree_dirty should emit 2 LIGHTNING_INDEXER ops");
        CHECK(count_op(fused, HTP_OP_GET_ROWS) == 3u, "tree_dirty should emit 2 MEAN_POOL + 1 EXPAND_ADD");
        CHECK(count_op(fused, HTP_OP_ROPE) == 3u, "tree_dirty should emit 3 fused RMS_NORM_MUL+ROPE ops");
        CHECK(count_op(fused, HTP_OP_CONCAT) == 1u, "tree_dirty should keep 1 CONCAT op");
        CHECK(count_op(fused, HTP_OP_TOP_K) == 1u, "tree_dirty should emit 1 fused TOP_K op");
    }
    opt_fuse_qsa_expand_add = 0;
    std::printf("PASS: T2 tree_dirty (r=4/8/16): 45..93 -> 10 ops/layer (-35..-83 ops/layer = -350..-830 ops/step!)\n");
}

// ---------------------------------------------------------------------------
// T3: !blk_bias (non-causal / alibi fallback) -> NO_MASK Lightning Indexer + 4-op F32 EXPAND_ADD
// ---------------------------------------------------------------------------
static void test_t3_no_blk_bias() {
    opt_fuse_qsa_expand_add = 1;
    ggml_hexagon_session sess{};
    opt_li_select = 2;
    test_arena arena;
    auto h = build_qsa_graph(arena, 128, 8, 4, 8192, 1, 1,
                             GGML_TYPE_F16, /*blk_bias=*/false, /*kq_mask_f16=*/false,
                             /*tree_dirty=*/false, 2048);

    opt_opfusion = 1;
    auto fused = run_fusion_pipeline(&sess, h.gf);
    CHECK(fused.size() == 6u, "!blk_bias fused=%zu expected=6", fused.size());
    if (fused.size() == 6u) {
        const auto * lkp = fused[3].kparams<htp_lid_kernel_params>();
        CHECK(fused[3].opcode == HTP_OP_LIGHTNING_INDEXER &&
              lkp->flags == (HTP_LID_FLAG_UNIT_WEIGHTS | HTP_LID_FLAG_NO_MASK) &&
              fused[3].inputs.size() == 2,
              "!blk_bias Part A should be UNIT_WEIGHTS | NO_MASK");
        CHECK(fused[4].opcode == HTP_OP_GET_ROWS &&
              fused[4].kparams<htp_get_rows_kernel_params>()->kernel_type == HTP_GET_ROWS_KERNEL_EXPAND_ADD &&
              fused[4].inputs[2]->type == GGML_TYPE_F32,
              "!blk_bias Part C should be 4-op F32 EXPAND_ADD");
    }
    opt_fuse_qsa_expand_add = 0;
    std::printf("PASS: T3 !blk_bias fallback: UNIT_WEIGHTS|NO_MASK + 4-op F32 EXPAND_ADD\n");
}

// ---------------------------------------------------------------------------
// T4: Short-context dense_skip path (only index_k_proj + SET_ROWS) untouched
// ---------------------------------------------------------------------------
static void test_t4_dense_skip_untouched() {
    ggml_hexagon_session sess{};
    opt_opfusion  = 1;
    opt_li_select = 2;
    test_arena arena;
    ggml_context * ctx = arena.ctx;

    ggml_tensor * w_k   = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 256, 128);
    ggml_tensor * x     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 1);
    ggml_tensor * k_raw = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, w_k, x), 128, 1, 1);
    ggml_tensor * k_dst = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 128, 1024);
    ggml_tensor * k_idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 1);
    ggml_tensor * sr    = ggml_set_rows(ctx, k_dst, ggml_reshape_2d(ctx, k_raw, 128, 1), k_idx);

    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(gf, sr);
    arena.assign_addresses(gf);

    auto fused = run_fusion_pipeline(&sess, gf);
    CHECK(fused.size() == 2u && fused[0].opcode == HTP_OP_MUL_MAT && fused[1].opcode == HTP_OP_SET_ROWS,
          "dense_skip must stay untouched (MUL_MAT + SET_ROWS), got %zu ops", fused.size());
    std::printf("PASS: T4 short-context dense_skip completely untouched\n");
}

// ---------------------------------------------------------------------------
// T5: Negative / Safety Guards (OUTPUT flags, multi-use views, opt_li_select=0, flags=0, mdev>1)
// ---------------------------------------------------------------------------
static void test_t5_negative_guards() {
    opt_fuse_qsa_expand_add = 1;
    ggml_hexagon_session sess{};
    opt_opfusion  = 1;
    opt_li_select = 2;

    // 5a. OUTPUT flag on members4d blocks Part B (MEAN_POOL), other parts still work cleanly.
    {
        test_arena arena;
        auto h = build_qsa_graph(arena, 128, 8, 4, 8192, 1, 1, GGML_TYPE_F16, true, true, false, 2048);
        ggml_set_output(h.members4d);
        auto fused = run_fusion_pipeline(&sess, h.gf);
        bool has_mean_pool = false;
        for (const auto & o : fused) {
            if (o.opcode == HTP_OP_GET_ROWS &&
                o.kparams<htp_get_rows_kernel_params>()->kernel_type == HTP_GET_ROWS_KERNEL_MEAN_POOL) {
                has_mean_pool = true;
            }
        }
        CHECK(!has_mean_pool, "5a: OUTPUT on members4d must block MEAN_POOL elision");
    }

    // 5b. OUTPUT flag on view0 or slice0 blocks Part B.
    {
        test_arena arena;
        auto h = build_qsa_graph(arena, 128, 8, 4, 8192, 1, 1, GGML_TYPE_F16, true, true, false, 2048);
        ggml_set_output(h.view0);
        auto fused = run_fusion_pipeline(&sess, h.gf);
        bool has_mean_pool = false;
        for (const auto & o : fused) {
            if (o.opcode == HTP_OP_GET_ROWS &&
                o.kparams<htp_get_rows_kernel_params>()->kernel_type == HTP_GET_ROWS_KERNEL_MEAN_POOL) {
                has_mean_pool = true;
            }
        }
        CHECK(!has_mean_pool, "5b: OUTPUT on view0 must block MEAN_POOL elision");
    }

    // 5c. OUTPUT flag on mm4d / relu / perm blocks Part A.
    {
        test_arena arena;
        auto h = build_qsa_graph(arena, 128, 8, 4, 8192, 1, 1, GGML_TYPE_F16, true, true, false, 2048);
        ggml_set_output(h.mm4d);
        auto fused = run_fusion_pipeline(&sess, h.gf);
        CHECK(count_op(fused, HTP_OP_LIGHTNING_INDEXER) == 0u,
              "5c: OUTPUT on mm4d must block LIGHTNING_INDEXER elision");
    }

    // 5d. OUTPUT flag on sum_out (e.g. cb(score, "indexer_score", il) marked output):
    //     Stage 1 (NO_MASK) still fires, Stage 2 (ADD bias) MUST NOT elide sum_out!
    {
        test_arena arena;
        auto h = build_qsa_graph(arena, 128, 8, 4, 8192, 1, 1, GGML_TYPE_F16, true, true, false, 2048);
        ggml_set_output(h.sum_out);
        auto fused = run_fusion_pipeline(&sess, h.gf);
        CHECK(count_op(fused, HTP_OP_LIGHTNING_INDEXER) == 1u, "5d: stage 1 should still fire");
        CHECK(count_op(fused, HTP_OP_ADD) == 1u, "5d: OUTPUT on sum_out must prevent stage 2 ADD elision");
    }

    // 5e. OUTPUT flag on sum_3d view blocks Stage 2 ADD elision.
    {
        test_arena arena;
        auto h = build_qsa_graph(arena, 128, 8, 4, 8192, 1, 1, GGML_TYPE_F16, true, true, false, 2048);
        ggml_set_output(h.sum_3d);
        auto fused = run_fusion_pipeline(&sess, h.gf);
        CHECK(count_op(fused, HTP_OP_ADD) == 1u, "5e: OUTPUT on sum_3d view must block stage 2 ADD elision");
    }

    // 5f. OUTPUT flag on mcast (F16->F32 mask cast) blocks 5-op EXPAND_ADD elision.
    {
        test_arena arena;
        auto h = build_qsa_graph(arena, 128, 8, 4, 8192, 1, 1, GGML_TYPE_F16, true, true, false, 2048);
        ggml_set_output(h.mcast);
        auto fused = run_fusion_pipeline(&sess, h.gf);
        bool has_expand = false;
        for (const auto & o : fused) {
            if (o.opcode == HTP_OP_GET_ROWS &&
                o.kparams<htp_get_rows_kernel_params>()->kernel_type == HTP_GET_ROWS_KERNEL_EXPAND_ADD) {
                has_expand = true;
            }
        }
        CHECK(!has_expand, "5f: OUTPUT on mcast must block EXPAND_ADD elision");
    }

    // 5g. OUTPUT flag on exp0 / score_t / gr_exp blocks Part C EXPAND_ADD.
    {
        test_arena arena;
        auto h = build_qsa_graph(arena, 128, 8, 4, 8192, 1, 1, GGML_TYPE_F16, true, true, false, 2048);
        ggml_set_output(h.gr_exp);
        auto fused = run_fusion_pipeline(&sess, h.gf);
        bool has_expand = false;
        for (const auto & o : fused) {
            if (o.opcode == HTP_OP_GET_ROWS &&
                o.kparams<htp_get_rows_kernel_params>()->kernel_type == HTP_GET_ROWS_KERNEL_EXPAND_ADD) {
                has_expand = true;
            }
        }
        CHECK(!has_expand, "5g: OUTPUT on gr_exp must block EXPAND_ADD elision");
    }

    // 5h. OUTPUT flag on top_k_raw blocks TOP_K + CONT elision.
    {
        test_arena arena;
        auto h = build_qsa_graph(arena, 128, 8, 4, 8192, 1, 1, GGML_TYPE_F16, true, true, false, 2048);
        ggml_set_output(h.top_k_raw);
        auto fused = run_fusion_pipeline(&sess, h.gf);
        CHECK(fused.back().opcode == HTP_OP_CPY && fused.back().outputs[0] == h.top_k,
              "5h: OUTPUT on top_k_raw must preserve trailing CONT");
    }

    // 5i. opt_li_select == 0 blocks Part A cleanly while Part B & C still fuse.
    {
        test_arena arena;
        opt_li_select = 0;
        auto h = build_qsa_graph(arena, 128, 8, 4, 8192, 1, 1, GGML_TYPE_F16, true, true, false, 2048);
        auto fused = run_fusion_pipeline(&sess, h.gf);
        CHECK(count_op(fused, HTP_OP_LIGHTNING_INDEXER) == 0u, "5i: opt_li_select=0 must disable Part A");
        opt_li_select = 2;
    }

    // 5j. Disabling HTP_FUSE_QSA_LONGCTX bit disables Parts A, B, C cleanly.
    {
        test_arena arena;
        opt_opfusion = ~HTP_FUSE_QSA_LONGCTX;
        auto h = build_qsa_graph(arena, 128, 8, 4, 8192, 1, 1, GGML_TYPE_F16, true, true, false, 2048);
        auto fused = run_fusion_pipeline(&sess, h.gf);
        CHECK(count_op(fused, HTP_OP_LIGHTNING_INDEXER) == 0u, "5j: clearing HTP_FUSE_QSA_LONGCTX disables Part A");
        for (const auto & o : fused) {
            if (o.opcode == HTP_OP_GET_ROWS) {
                const uint8_t kt = o.kparams<htp_get_rows_kernel_params>()->kernel_type;
                CHECK(kt != HTP_GET_ROWS_KERNEL_MEAN_POOL && kt != HTP_GET_ROWS_KERNEL_EXPAND_ADD,
                      "5j: clearing HTP_FUSE_QSA_LONGCTX disables Parts B & C");
            }
        }
        opt_opfusion = 1;
    }

    // 5k. Multi-device (mdev_count > 1) refuses QSA fusions cleanly.
    {
        ggml_hexagon_session mdev_sess = sess;
        mdev_sess.mdev_count = 2;
        test_arena arena;
        auto h = build_qsa_graph(arena, 128, 8, 4, 8192, 1, 1, GGML_TYPE_F16, true, true, false, 2048);
        auto fused = run_fusion_pipeline(&mdev_sess, h.gf);
        CHECK(count_op(fused, HTP_OP_LIGHTNING_INDEXER) == 0u, "5k: mdev>1 must disable Part A");
        for (const auto & o : fused) {
            if (o.opcode == HTP_OP_GET_ROWS) {
                const uint8_t kt = o.kparams<htp_get_rows_kernel_params>()->kernel_type;
                CHECK(kt != HTP_GET_ROWS_KERNEL_MEAN_POOL && kt != HTP_GET_ROWS_KERNEL_EXPAND_ADD,
                      "5k: mdev>1 must disable Parts B & C");
            }
        }
    }

    // 5l. Extended (>4 GiB) copy_dst on TOP_K + CONT blocks fuse_topk_copy cleanly.
    {
        ggml_hexagon_session ext_sess = sess;
        test_arena arena;
        auto h = build_qsa_graph(arena, 128, 8, 4, 8192, 1, 1, GGML_TYPE_F16, true, true, false, 2048);
        ext_sess.extended_tensor = h.top_k;
        auto fused = run_fusion_pipeline(&ext_sess, h.gf);
        CHECK(count_op(fused, HTP_OP_TOP_K) == 1u, "5l: TOP_K must remain present");
        bool saw_topk_copy = false;
        for (const auto & o : fused) {
            if (o.opcode == HTP_OP_CPY && o.dst() == h.top_k) {
                saw_topk_copy = true;
            }
        }
        CHECK(saw_topk_copy, "5l: extended copy_dst must prevent fuse_topk_copy elision");
    }

    // 5m. Tiled src0 on GET_ROWS blocks HTP_GET_ROWS_KERNEL_MEAN_POOL cleanly.
    {
        test_arena arena;
        auto h = build_qsa_graph(arena, 128, 8, 4, 8192, 1, 1, GGML_TYPE_F16, true, true, false, 2048);
        ggml_hexagon_tensor_set_flags(h.k_all, HTP_TENSOR_TILED);
        auto fused = run_fusion_pipeline(&sess, h.gf);
        for (const auto & o : fused) {
            if (o.opcode == HTP_OP_GET_ROWS) {
                CHECK(o.kparams<htp_get_rows_kernel_params>()->kernel_type != HTP_GET_ROWS_KERNEL_MEAN_POOL,
                      "5m: tiled src0 must disable HTP_GET_ROWS_KERNEL_MEAN_POOL");
            }
        }
    }

    opt_fuse_qsa_expand_add = 0;
    std::printf("PASS: T5 all 13 negative & safety guards (OUTPUT/view/multi-use/opt_li_select/flag/mdev/extended/tiled)\n");
}

static void test_t6_cached_f16_blk_k_fusion() {
    ggml_hexagon_session sess{};
    sess.vtcm_size = 4u * 1024u * 1024u;
    sess.n_hvx     = 8;
    sess.n_hmx     = 1;
    opt_opfusion            = 1;
    opt_li_select           = 2;
    opt_fuse_qsa_expand_add = 1;

    for (const int64_t n_blocks : { (int64_t) 1024, (int64_t) 1984, (int64_t) 2048, (int64_t) 4032, (int64_t) 32768, (int64_t) 262144 }) {
        for (const int64_t n_tps : { (int64_t) 1, (int64_t) 6, (int64_t) 7 }) {
            for (const uint32_t n_hmx : { 1u, 0u }) {
                sess.n_hmx = n_hmx;
                test_arena arena;
                ggml_context * ctx = arena.ctx;
                const int64_t idx_dim = 128;
                const int64_t n_idx_h = (n_blocks == 1024 || n_blocks == 1984 || n_blocks == 4032) ? 4 : 8;

                // Persistent 2D F16 cached block-key tensor + 3D slice view (exact qwen4exp cached path)
                ggml_tensor * blk_k_buf = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, idx_dim, n_blocks + 64);
                ggml_tensor * k_blk     = ggml_view_3d(ctx, blk_k_buf, idx_dim, n_blocks, 1,
                        blk_k_buf->nb[1], blk_k_buf->nb[2], 0);
                ggml_tensor * q_in      = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, idx_dim, n_idx_h, n_tps);
                ggml_tensor * bias      = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_blocks, n_tps, 1);

                ggml_tensor * q_cont = ggml_cont(ctx, q_in);
                ggml_tensor * sc     = ggml_mul_mat(ctx, k_blk,
                        ggml_reshape_3d(ctx, q_cont, idx_dim, n_idx_h * n_tps, 1));
                sc = ggml_reshape_4d(ctx, sc, n_blocks, n_idx_h, n_tps, 1);
                sc = ggml_relu_inplace(ctx, sc);
                sc = ggml_cont(ctx, ggml_permute(ctx, sc, 1, 0, 2, 3));
                sc = ggml_sum_rows(ctx, sc);
                sc = ggml_reshape_3d(ctx, sc, n_blocks, n_tps, 1);
                sc = ggml_add(ctx, sc, bias);

                ggml_cgraph * gf = ggml_new_graph_custom(ctx, 256, false);
                ggml_build_forward_expand(gf, sc);
                arena.assign_addresses(gf);

                auto fused = run_fusion_pipeline(&sess, gf);
                CHECK(fused.size() == 1u,
                      "T6 n_blocks=%lld n_tps=%lld hmx=%u: expected 1 fused op, got %zu",
                      (long long) n_blocks, (long long) n_tps, n_hmx, fused.size());
                if (fused.size() == 1u) {
                    CHECK(fused[0].opcode == HTP_OP_LIGHTNING_INDEXER,
                          "T6: expected HTP_OP_LIGHTNING_INDEXER");
                    CHECK(fused[0].inputs.size() == 3u && fused[0].inputs[1]->type == GGML_TYPE_F16,
                          "T6: expected F16 k_4d input + F32 bias input");
                    const auto * kp = fused[0].kparams<htp_lid_kernel_params>();
                    CHECK(kp->flags == (uint8_t) (HTP_LID_FLAG_UNIT_WEIGHTS | HTP_LID_FLAG_MASK_F32),
                          "T6: expected UNIT_WEIGHTS|MASK_F32 flags");
                }
            }
        }
    }

    opt_fuse_qsa_expand_add = 0;
    std::printf("PASS: T6 cached F16 blk_k view fuses into 1 HTP_OP_LIGHTNING_INDEXER (HMX & HVX up to 262K blocks / 1M ctx)\n");
}

static void test_t7_row_size_block_alignment() {
    // Direct htp_tensor_get_row_size block-alignment checks across all block sizes.
    CHECK(htp_tensor_get_row_size(HTP_TYPE_F32, 192) == 768u, "F32 ne00=192");
    CHECK(htp_tensor_get_row_size(HTP_TYPE_F16, 192) == 384u, "F16 ne00=192");
    CHECK(htp_tensor_get_row_size(HTP_TYPE_BF16, 192) == 384u, "BF16 ne00=192");

    CHECK(htp_tensor_get_row_size(HTP_TYPE_IQ2_NL_G16, 8) == 0u, "IQ2_NL_G16 ne00=8 must be 0");
    CHECK(htp_tensor_get_row_size(HTP_TYPE_IQ2_NL_G16, 16) == 5u, "IQ2_NL_G16 ne00=16");
    CHECK(htp_tensor_get_row_size(HTP_TYPE_IQ2_NL_G16, 24) == 0u, "IQ2_NL_G16 ne00=24 must be 0");

    CHECK(htp_tensor_get_row_size(HTP_TYPE_Q8_0, 16) == 0u, "Q8_0 ne00=16 must be 0");
    CHECK(htp_tensor_get_row_size(HTP_TYPE_Q8_0, 32) == 34u, "Q8_0 ne00=32");
    CHECK(htp_tensor_get_row_size(HTP_TYPE_Q8_0, 48) == 0u, "Q8_0 ne00=48 must be 0");
    CHECK(htp_tensor_get_row_size(HTP_TYPE_Q4_0, 16) == 0u, "Q4_0 ne00=16 must be 0");
    CHECK(htp_tensor_get_row_size(HTP_TYPE_Q4_0, 32) == 18u, "Q4_0 ne00=32");
    CHECK(htp_tensor_get_row_size(HTP_TYPE_Q4_0, 48) == 0u, "Q4_0 ne00=48 must be 0");

    CHECK(htp_tensor_get_row_size(HTP_TYPE_Q2_0, 32) == 0u, "Q2_0 ne00=32 must be 0");
    CHECK(htp_tensor_get_row_size(HTP_TYPE_Q2_0, 64) == 18u, "Q2_0 ne00=64");
    CHECK(htp_tensor_get_row_size(HTP_TYPE_Q2_0, 96) == 0u, "Q2_0 ne00=96 must be 0");

    CHECK(htp_tensor_get_row_size(HTP_TYPE_TQ4_0, 0) == 0u, "TQ4_0 ne00=0");
    CHECK(htp_tensor_get_row_size(HTP_TYPE_TQ4_0, 64) == 0u, "TQ4_0 ne00=64 must be 0");
    CHECK(htp_tensor_get_row_size(HTP_TYPE_TQ4_0, 128) == 66u, "TQ4_0 ne00=128");
    CHECK(htp_tensor_get_row_size(HTP_TYPE_TQ4_0, 192) == 0u, "TQ4_0 ne00=192 must be 0");
    CHECK(htp_tensor_get_row_size(HTP_TYPE_TQ4_0, 256) == 132u, "TQ4_0 ne00=256");

    CHECK(htp_tensor_get_row_size(HTP_TYPE_TQ3_0, 64) == 0u, "TQ3_0 ne00=64 must be 0");
    CHECK(htp_tensor_get_row_size(HTP_TYPE_TQ3_0, 128) == 50u, "TQ3_0 ne00=128");
    CHECK(htp_tensor_get_row_size(HTP_TYPE_TQ3_0, 192) == 0u, "TQ3_0 ne00=192 must be 0");
    CHECK(htp_tensor_get_row_size(HTP_TYPE_TQ3_0, 256) == 100u, "TQ3_0 ne00=256");

    CHECK(htp_tensor_get_row_size(HTP_TYPE_Q1_0, 64) == 0u, "Q1_0 ne00=64 must be 0");
    CHECK(htp_tensor_get_row_size(HTP_TYPE_Q1_0, 128) == 18u, "Q1_0 ne00=128");
    CHECK(htp_tensor_get_row_size(HTP_TYPE_Q1_0, 192) == 0u, "Q1_0 ne00=192 must be 0");

    CHECK(htp_tensor_get_row_size(HTP_TYPE_Q4_K, 128) == 0u, "Q4_K ne00=128 must be 0");
    CHECK(htp_tensor_get_row_size(HTP_TYPE_Q4_K, 256) == 144u, "Q4_K ne00=256");
    CHECK(htp_tensor_get_row_size(HTP_TYPE_Q4_K, 384) == 0u, "Q4_K ne00=384 must be 0");
    CHECK(htp_tensor_get_row_size(HTP_TYPE_Q6_K, 128) == 0u, "Q6_K ne00=128 must be 0");
    CHECK(htp_tensor_get_row_size(HTP_TYPE_Q6_K, 256) == 210u, "Q6_K ne00=256");
    CHECK(htp_tensor_get_row_size(HTP_TYPE_Q6_K, 384) == 0u, "Q6_K ne00=384 must be 0");

    // Host kparams solver guards: positive aligned vs negative unaligned.
    ggml_hexagon_session sess{};
    sess.vtcm_size = 4u * 1024u * 1024u;
    sess.n_hvx     = 4;
    sess.n_hmx     = 1;

    auto make_synthetic_src0 = [](ggml_type t, int64_t D, int64_t n_rows, size_t row_nb1) {
        ggml_tensor s{};
        s.type  = t;
        s.ne[0] = D;
        s.ne[1] = n_rows;
        s.ne[2] = 1;
        s.ne[3] = 1;
        s.nb[0] = ggml_type_size(t);
        s.nb[1] = row_nb1;
        s.nb[2] = row_nb1 * (size_t) n_rows;
        s.nb[3] = s.nb[2];
        return s;
    };

    test_arena arena;
    ggml_context * ctx = arena.ctx;
    ggml_tensor * idx_mp = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 16, 1);

    // Positive MEAN_POOL: TQ4_0 D=128, TQ3_0 D=128, Q4_K D=256
    for (const auto & tc : std::vector<std::pair<ggml_type, int64_t>>{
            { GGML_TYPE_TQ4_0, 128 },
            { GGML_TYPE_TQ3_0, 128 },
            { GGML_TYPE_Q4_K,  256 },
        }) {
        ggml_tensor * src0 = ggml_new_tensor_3d(ctx, tc.first, tc.second, 64, 1);
        ggml_tensor * dst  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, tc.second, 4, 1);
        htp_get_rows_kernel_params kp{};
        const bool ok = htp_kparams_solve_get_rows_mean_pool(&sess, src0, idx_mp, dst, 4, 0.25f, &kp);
        CHECK(ok && kp.vtcm_size > 0u,
              "T7 positive mean_pool type=%d D=%lld must succeed", (int) tc.first, (long long) tc.second);
    }

    // Negative MEAN_POOL: unaligned TQ4_0/TQ3_0 D=192, Q4_K D=128, Q2_0 D=96
    for (const auto & tc : std::vector<std::pair<ggml_type, int64_t>>{
            { GGML_TYPE_TQ4_0, 192 },
            { GGML_TYPE_TQ3_0, 192 },
            { GGML_TYPE_Q4_K,  128 },
            { GGML_TYPE_Q2_0,   96 },
        }) {
        ggml_tensor src0 = make_synthetic_src0(tc.first, tc.second, 64, 4096);
        ggml_tensor * dst = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, tc.second, 4, 1);
        htp_get_rows_kernel_params kp{};
        const bool ok = htp_kparams_solve_get_rows_mean_pool(&sess, &src0, idx_mp, dst, 4, 0.25f, &kp);
        CHECK(!ok, "T7 negative mean_pool type=%d D=%lld must be rejected",
              (int) tc.first, (long long) tc.second);
    }

    // Negative & positive flat GET_ROWS / GET_ROWS_TRANSPOSE for Q4_K (D=128 vs D=256)
    {
        ggml_tensor * idx_gr = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 32);
        ggml_tensor src0_bad = make_synthetic_src0(GGML_TYPE_Q4_K, 128, 64, 4096);
        ggml_tensor * dst_bad = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 32);
        htp_get_rows_kernel_params kp{};
        CHECK(!htp_kparams_solve_repeat_get_rows(&sess, &src0_bad, idx_gr, dst_bad, &kp),
              "T7 negative flat GET_ROWS Q4_K D=128 must be rejected");

        ggml_tensor * dst_tr_bad = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 32, 128, 1);
        CHECK(!htp_kparams_solve_get_rows_transpose(&sess, &src0_bad, idx_gr, dst_tr_bad, &kp),
              "T7 negative GET_ROWS_TRANSPOSE Q4_K D=128 must be rejected");

        ggml_tensor * src0_ok = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, 256, 64);
        ggml_tensor * dst_ok  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 32);
        CHECK(htp_kparams_solve_repeat_get_rows(&sess, src0_ok, idx_gr, dst_ok, &kp),
              "T7 positive flat GET_ROWS Q4_K D=256 must succeed");

        ggml_tensor * dst_tr_ok = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 32, 256, 1);
        CHECK(htp_kparams_solve_get_rows_transpose(&sess, src0_ok, idx_gr, dst_tr_ok, &kp),
              "T7 positive GET_ROWS_TRANSPOSE Q4_K D=256 must succeed");
    }

    std::printf("PASS: T7 htp_tensor_get_row_size block-alignment & GET_ROWS kparams guards\n");
}

int main() {
    test_t0_default_expand_add_and_opt_out();
    test_t1_longctx_positive();
    test_t2_tree_dirty();
    test_t3_no_blk_bias();
    test_t4_dense_skip_untouched();
    test_t5_negative_guards();
    test_t6_cached_f16_blk_k_fusion();
    test_t7_row_size_block_alignment();

    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED: %d assertions failed\n", g_failures);
        return 1;
    }
    std::printf("ALL QSA LONG-CONTEXT FUSION HOST TESTS PASSED (0 failures)\n");
    return 0;
}
