// Host-only contract unit test for HTP_FUSE_FA_QSA_GATHER:
//   GET_ROWS_HEAD_SPLIT_{Q8_0,F16}[+CONCAT](K) + GET_ROWS_HEAD_SPLIT_{Q8_0,F16}[+CONCAT](V) +
//   HMX FLASH_ATTN_EXT[+QSA_STATS] -> single HMX FLASH_ATTN_EXT (HTP_FA_FLAG_QSA_GATHER).
// Links directly against production htp-fusion.cpp, htp-kparams.cpp, and htp-opnode.cpp.

#include "ggml.h"
#include "ggml-impl.h"
#include "htp-common.h"
#include "htp-fusion.h"
#include "htp-kparams.h"
#include "htp/flash-attn-ops.h"
#include "htp/get-rows-ops.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// Minimal global options + session stubs required by htp-fusion / htp-kparams
int      opt_arch                       = 85;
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
int      opt_fa_select                  = 2;
int      opt_fa_split                   = 0;
int      opt_li_select                  = 0;
int      opt_gdn_select                 = 0;
int      opt_ar_select                  = 0;
int      opt_ar_scatter                 = 0;
int      opt_opbatch                    = 1024;
int      opt_opqueue                    = 16;
int      opt_optrace                    = 0;
int      opt_oppoll                     = 0;
uint64_t opt_opfusion                   = 1;
int      opt_rt_repack                  = 1;
int      opt_fuse_wnorm                 = 1;

struct ggml_hexagon_session {
    const char * name       = "HTP0-mock";
    size_t       vtcm_size  = 12u * 1024u * 1024u;
    uint32_t     n_hvx      = 8;
    uint32_t     n_hmx      = 1;
    uint32_t     mdev_count = 1;
    uint32_t     caps       = 0xffffffffu;
};

const char * htp_session_name(const ggml_hexagon_session * s) { return s->name; }
size_t       htp_session_vtcm_size(const ggml_hexagon_session * s) { return s->vtcm_size; }
uint32_t     htp_session_n_hvx(const ggml_hexagon_session * s) { return s->n_hvx; }
uint32_t     htp_session_n_hmx(const ggml_hexagon_session * s) { return s->n_hmx; }
uint32_t     htp_session_mdev_count(const ggml_hexagon_session * s) { return s->mdev_count; }
bool         htp_session_has_capability(const ggml_hexagon_session * s, uint32_t cap) { return (s->caps & cap) != 0; }
bool         htp_session_tensor_is_extended(const ggml_hexagon_session *, const ggml_tensor *) { return false; }

bool ggml_hexagon_tensor_extra_is_owned(const ggml_tensor *) { return true; }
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
void ggml_backend_tensor_get(const ggml_tensor * t, void * data, size_t offset, size_t size) {
    std::memcpy(data, (const uint8_t *) t->data + offset, size);
}
}

#define CHECK(cond, fmt, ...)                                                                   \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            return 1;                                                                           \
        }                                                                                       \
    } while (0)

static void assign_mock_addrs(ggml_cgraph * gf) {
    uintptr_t addr = 0x10000000ull;
    auto assign_one = [&](ggml_tensor * t) {
        if (!t || t->data != nullptr) return;
        if (t->view_src) {
            if (!t->view_src->data) {
                t->view_src->data = (void *) addr;
                addr += (ggml_nbytes(t->view_src) + 0x10000ull) & ~0xFFFFull;
            }
            t->data = (uint8_t *) t->view_src->data + t->view_offs;
            return;
        }
        t->data = (void *) addr;
        addr += (ggml_nbytes(t) + 0x10000ull) & ~0xFFFFull;
    };
    for (int i = 0; i < gf->n_leafs; ++i) assign_one(gf->leafs[i]);
    for (int i = 0; i < gf->n_nodes; ++i) {
        ggml_tensor * n = gf->nodes[i];
        for (int s = 0; s < GGML_MAX_SRC; ++s) assign_one(n->src[s]);
        assign_one(n);
    }
}

static htp_opnode make_head_split_op(
        const ggml_hexagon_session * sess,
        ggml_tensor * src_raw,
        ggml_tensor * cells,
        ggml_tensor * src_tail,
        ggml_tensor * dst_cat) {
    htp_opnode op(HTP_OP_GET_ROWS);
    op.node = dst_cat;
    op.inputs.clear();
    op.inputs.push_back(src_raw);
    op.inputs.push_back(cells);
    if (src_tail) {
        op.inputs.push_back(src_tail);
    }
    op.outputs.clear();
    op.outputs.push_back(dst_cat);
    struct htp_get_rows_kernel_params kp;
    const bool ok = htp_kparams_solve_get_rows_head_split_f16(sess, src_raw, cells, src_tail, dst_cat, &kp);
    if (!ok) {
        std::fprintf(stderr, "FATAL: htp_kparams_solve_get_rows_head_split_f16 failed\n");
        std::exit(2);
    }
    op.set_kparams(kp);
    return op;
}

static htp_opnode make_fa_op(const ggml_hexagon_session * sess, ggml_tensor * fa_node) {
    htp_opnode op(HTP_OP_FLASH_ATTN_EXT);
    op.node = fa_node;
    op.inputs.clear();
    for (int i = 0; i < 5; ++i) {
        if (fa_node->src[i] || i < 4) {
            op.inputs.push_back(fa_node->src[i]);
        }
    }
    op.outputs.clear();
    op.outputs.push_back(fa_node);
    const bool ok = htp_kparams_solve(sess, op);
    if (!ok) {
        std::fprintf(stderr, "FATAL: htp_kparams_solve FLASH_ATTN_EXT failed\n");
        std::exit(2);
    }
    return op;
}

static int test_single_fa_q8_and_f16(ggml_type kv_type, int64_t N_pre, int64_t B_tail) {
    std::vector<uint8_t> mem(32 * 1024 * 1024);
    ggml_init_params gp = { mem.size(), mem.data(), true };
    ggml_context * ctx  = ggml_init(gp);
    CHECK(ctx != nullptr, "ggml_init failed");

    const int64_t D = 256, H_kv = 2, G = 8, H_q = H_kv * G, B = 7, kv_alloc = 4096;
    const int64_t N_tot = N_pre + B_tail;

    ggml_tensor * q     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, B, H_q);
    ggml_tensor * k_raw = ggml_new_tensor_2d(ctx, kv_type, D * H_kv, kv_alloc);
    ggml_tensor * v_raw = ggml_new_tensor_2d(ctx, kv_type, D * H_kv, kv_alloc);
    ggml_tensor * cells = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, N_pre);
    ggml_tensor * k_blk = B_tail > 0 ? ggml_new_tensor_3d(ctx, kv_type, D, B_tail, H_kv) : nullptr;
    ggml_tensor * v_blk = B_tail > 0 ? ggml_new_tensor_3d(ctx, kv_type, D, B_tail, H_kv) : nullptr;
    ggml_tensor * mask  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, N_tot, B);
    ggml_tensor * sinks = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H_q);

    ggml_tensor * k_pre = ggml_cast(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, ggml_get_rows(ctx, k_raw, cells), D, H_kv, N_pre), 0, 2, 1, 3), kv_type);
    ggml_tensor * v_pre = ggml_cast(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, ggml_get_rows(ctx, v_raw, cells), D, H_kv, N_pre), 0, 2, 1, 3), kv_type);
    ggml_tensor * k_cat = B_tail > 0 ? ggml_concat(ctx, k_pre, k_blk, 1) : k_pre;
    ggml_tensor * v_cat = B_tail > 0 ? ggml_concat(ctx, v_pre, v_blk, 1) : v_pre;

    ggml_tensor * o_fa = ggml_flash_attn_ext(ctx, q, k_cat, v_cat, mask, 1.0f / std::sqrt((float) D), 0.0f, 0.0f);
    ggml_flash_attn_ext_add_sinks(o_fa, sinks);

    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 256, false);
    ggml_build_forward_expand(gf, o_fa);
    assign_mock_addrs(gf);
    htp_fusion_tag_graph(gf);

    CHECK(ggml_hexagon_tensor_is_fuseable(k_cat), "k_cat should be single-use fuseable");
    CHECK(ggml_hexagon_tensor_is_fuseable(v_cat), "v_cat should be single-use fuseable");

    ggml_hexagon_session sess;
    htp_opnode ops[3] = {
        make_head_split_op(&sess, k_raw, cells, k_blk, k_cat),
        make_head_split_op(&sess, v_raw, cells, v_blk, v_cat),
        make_fa_op(&sess, o_fa),
    };
    uint32_t flags[3] = { 0, 0, 0 };
    unsigned int n_ops = 3;

    CHECK(htp_fusion_try_fuse_fa_qsa_gather(&sess, ops, n_ops, flags, false),
          "expected QSA_GATHER fusion for kv_type=%d N_pre=%lld B_tail=%lld",
          (int) kv_type, (long long) N_pre, (long long) B_tail);
    CHECK(n_ops == 1u, "expected n_ops==1 after fusion, got %u", n_ops);
    CHECK(ops[0].opcode == HTP_OP_FLASH_ATTN_EXT, "expected FLASH_ATTN_EXT");
    const auto * kp = ops[0].kparams<htp_fa_kernel_params>();
    CHECK((kp->flags & HTP_FA_FLAG_QSA_GATHER) != 0u, "HTP_FA_FLAG_QSA_GATHER not set");
    CHECK(ops[0].inputs[0] == q && ops[0].inputs[1] == k_raw && ops[0].inputs[2] == v_raw &&
          ops[0].inputs[3] == mask && ops[0].inputs[4] == sinks && ops[0].inputs[5] == cells,
          "fused inputs[0..5] mismatch");
    if (B_tail > 0) {
        CHECK(ops[0].inputs.size() == 8u && ops[0].inputs[6] == k_blk && ops[0].inputs[7] == v_blk,
              "fused tail inputs[6..7] mismatch");
    } else {
        CHECK(ops[0].inputs.size() == 6u, "expected 6 inputs without tail");
    }
    if (N_tot > kp->Bc) {
        CHECK(kp->u.hmx.pipeline == 1, "multi-chunk QSA_GATHER must have pipeline=1");
    }

    // Negative check: mismatched cells must decline
    {
        ggml_tensor * cells2 = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, N_pre);
        cells2->data = (void *) 0x20000000ull;
        htp_opnode bad[3] = {
            make_head_split_op(&sess, k_raw, cells, k_blk, k_cat),
            make_head_split_op(&sess, v_raw, cells2, v_blk, v_cat),
            make_fa_op(&sess, o_fa),
        };
        unsigned int bn = 3;
        CHECK(!htp_fusion_try_fuse_fa_qsa_gather(&sess, bad, bn, flags, false),
              "mismatched cells must decline fusion");
    }

    // Negative check: mdev > 1 must decline
    {
        ggml_hexagon_session mdev_sess = sess;
        mdev_sess.mdev_count = 2;
        htp_opnode bad[3] = {
            make_head_split_op(&sess, k_raw, cells, k_blk, k_cat),
            make_head_split_op(&sess, v_raw, cells, v_blk, v_cat),
            make_fa_op(&sess, o_fa),
        };
        unsigned int bn = 3;
        CHECK(!htp_fusion_try_fuse_fa_qsa_gather(&mdev_sess, bad, bn, flags, false),
              "mdev>1 must decline fusion");
    }

    // Negative check: HVX FA must decline
    {
        htp_opnode bad[3] = {
            make_head_split_op(&sess, k_raw, cells, k_blk, k_cat),
            make_head_split_op(&sess, v_raw, cells, v_blk, v_cat),
            make_fa_op(&sess, o_fa),
        };
        htp_fa_kernel_params hvx_kp = *bad[2].kparams<htp_fa_kernel_params>();
        hvx_kp.kernel_type = HTP_FA_KERNEL_HVX;
        bad[2].set_kparams(hvx_kp);
        unsigned int bn = 3;
        CHECK(!htp_fusion_try_fuse_fa_qsa_gather(&sess, bad, bn, flags, false),
              "HVX FA must decline QSA_GATHER fusion");
    }

    // Negative check: mask->nb[1] == 0 (broadcasted mask row) with q->ne[1] > 1 must decline (2D-DMA src_stride==0 guard)
    {
        ggml_tensor bad_mask = *mask;
        bad_mask.nb[1] = 0;
        htp_opnode bad[3] = {
            make_head_split_op(&sess, k_raw, cells, k_blk, k_cat),
            make_head_split_op(&sess, v_raw, cells, v_blk, v_cat),
            make_fa_op(&sess, o_fa),
        };
        bad[2].inputs[3] = &bad_mask;
        unsigned int bn = 3;
        CHECK(!htp_fusion_try_fuse_fa_qsa_gather(&sess, bad, bn, flags, false),
              "mask->nb[1]==0 with M>1 must decline QSA_GATHER fusion");
    }

    // Negative check: mask->ne[1] < q->ne[1] must decline (OOB mask guard)
    {
        ggml_tensor bad_mask = *mask;
        bad_mask.ne[1] = B - 1;
        htp_opnode bad[3] = {
            make_head_split_op(&sess, k_raw, cells, k_blk, k_cat),
            make_head_split_op(&sess, v_raw, cells, v_blk, v_cat),
            make_fa_op(&sess, o_fa),
        };
        bad[2].inputs[3] = &bad_mask;
        unsigned int bn = 3;
        CHECK(!htp_fusion_try_fuse_fa_qsa_gather(&sess, bad, bn, flags, false),
              "mask->ne[1] < q->ne[1] must decline QSA_GATHER fusion");
    }

    ggml_free(ctx);
    return 0;
}

static int test_dual_fa_qsa_stats_guard_and_fuse(int64_t B_tail, bool use_external_cpy_view) {
    std::vector<uint8_t> mem(32 * 1024 * 1024);
    ggml_init_params gp = { mem.size(), mem.data(), true };
    ggml_context * ctx  = ggml_init(gp);
    CHECK(ctx != nullptr, "ggml_init failed");

    const int64_t D = 256, H_kv = 2, G = 8, H_q = H_kv * G, B = 7, N_pre = (B_tail > 0 ? 2048 : 256), kv_alloc = 4096;
    const int64_t N_tot = N_pre + B_tail;

    ggml_tensor * q     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, B, H_q);
    ggml_tensor * k_raw = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, D * H_kv, kv_alloc);
    ggml_tensor * v_raw = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, D * H_kv, kv_alloc);
    ggml_tensor * cells = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, N_pre);
    ggml_tensor * k_blk = B_tail > 0 ? ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, D, B_tail, H_kv) : nullptr;
    ggml_tensor * v_blk = B_tail > 0 ? ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, D, B_tail, H_kv) : nullptr;
    ggml_tensor * mask  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, N_tot, B);
    ggml_tensor * sinks = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H_q);

    ggml_tensor * k_perm = ggml_permute(ctx, ggml_reshape_3d(ctx, ggml_get_rows(ctx, k_raw, cells), D, H_kv, N_pre), 0, 2, 1, 3);
    ggml_tensor * v_perm = ggml_permute(ctx, ggml_reshape_3d(ctx, ggml_get_rows(ctx, v_raw, cells), D, H_kv, N_pre), 0, 2, 1, 3);
    ggml_tensor * k_pre  = nullptr;
    ggml_tensor * v_pre  = nullptr;
    if (use_external_cpy_view) {
        ggml_tensor * ext_k = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, D, N_pre, H_kv);
        ggml_tensor * ext_v = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, D, N_pre, H_kv);
        k_pre = ggml_cpy(ctx, k_perm, ext_k); // view_src == ext_k (external destination!)
        v_pre = ggml_cpy(ctx, v_perm, ext_v);
    } else {
        k_pre = ggml_cast(ctx, k_perm, GGML_TYPE_Q8_0); // view_src == nullptr, src[1] == self
        v_pre = ggml_cast(ctx, v_perm, GGML_TYPE_Q8_0);
    }
    ggml_tensor * k_cat = B_tail > 0 ? ggml_concat(ctx, k_pre, k_blk, 1) : k_pre;
    ggml_tensor * v_cat = B_tail > 0 ? ggml_concat(ctx, v_pre, v_blk, 1) : v_pre;

    const float kq_scale = 1.0f / std::sqrt((float) D);
    ggml_tensor * o_kv_fa = ggml_flash_attn_ext(ctx, q, k_cat, v_cat, mask, kq_scale, 0.0f, 0.0f);
    ggml_tensor * o_sk_fa = ggml_flash_attn_ext(ctx, q, k_cat, v_cat, mask, kq_scale, 0.0f, 0.0f);
    ggml_flash_attn_ext_add_sinks(o_sk_fa, sinks);

    ggml_tensor * sq_kv      = ggml_clamp(ctx, ggml_sum_rows(ctx, ggml_sqr(ctx, o_kv_fa)), 1.0e-12f, 1.0e30f);
    ggml_tensor * sq_sk      = ggml_sum_rows(ctx, ggml_sqr(ctx, o_sk_fa));
    ggml_tensor * w_kv_t     = ggml_reshape_2d(ctx, ggml_clamp(ctx, ggml_sqrt(ctx, ggml_div(ctx, sq_sk, sq_kv)), 1.0e-6f, 1.0f - 1.0e-6f), H_q, B);
    ggml_tensor * p_sink_t   = ggml_scale_bias(ctx, w_kv_t, -1.0f, 1.0f);
    ggml_tensor * lse_kv_t   = ggml_add(ctx, ggml_sub(ctx, ggml_log(ctx, w_kv_t), ggml_log(ctx, p_sink_t)), sinks);
    ggml_tensor * tanh_lse_t = ggml_tanh(ctx, ggml_scale(ctx, lse_kv_t, 0.1f));
    ggml_tensor * qsa_stats  = ggml_concat(ctx, p_sink_t, tanh_lse_t, 0);

    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 256, false);
    ggml_build_forward_expand(gf, o_sk_fa);
    ggml_build_forward_expand(gf, qsa_stats);
    assign_mock_addrs(gf);
    htp_fusion_tag_graph(gf);

    // P0 invariant: k_cat/v_cat have use_count>=2 so they MUST NOT have HTP_TENSOR_FUSEABLE.
    CHECK(!ggml_hexagon_tensor_is_fuseable(k_cat), "dual-FA k_cat must NOT have HTP_TENSOR_FUSEABLE");
    CHECK(!ggml_hexagon_tensor_is_fuseable(v_cat), "dual-FA v_cat must NOT have HTP_TENSOR_FUSEABLE");
    if (use_external_cpy_view) {
        // ggml_cpy into external destination (view_src != nullptr) MUST NOT be tagged DUAL_FA_ONLY!
        CHECK(!ggml_hexagon_tensor_is_dual_fa_only(k_cat), "external ggml_cpy view must NOT get HTP_TENSOR_HOST_DUAL_FA_ONLY");
        CHECK(!ggml_hexagon_tensor_is_dual_fa_only(v_cat), "external ggml_cpy view must NOT get HTP_TENSOR_HOST_DUAL_FA_ONLY");
        ggml_hexagon_session sess;
        uint32_t flags[3] = { 0, 0, 0 };
        htp_opnode fa_fused = make_fa_op(&sess, o_sk_fa);
        htp_fa_kernel_params kp = *fa_fused.kparams<htp_fa_kernel_params>();
        kp.flags |= HTP_FA_FLAG_QSA_STATS;
        fa_fused.set_kparams(kp);
        fa_fused.outputs.push_back(qsa_stats);
        htp_opnode ops[3] = {
            make_head_split_op(&sess, k_raw, cells, nullptr, k_cat),
            make_head_split_op(&sess, v_raw, cells, nullptr, v_cat),
            fa_fused,
        };
        unsigned int n_ops = 3;
        CHECK(!htp_fusion_try_fuse_fa_qsa_gather(&sess, ops, n_ops, flags, /*after_qsa_stats=*/true),
              "external ggml_cpy view must decline QSA_GATHER fusion even after FA_QSA_STATS");
        ggml_free(ctx);
        return 0;
    }

    CHECK(ggml_hexagon_tensor_is_dual_fa_only(k_cat), "dual-FA k_cat must have HTP_TENSOR_HOST_DUAL_FA_ONLY");
    CHECK(ggml_hexagon_tensor_is_dual_fa_only(v_cat), "dual-FA v_cat must have HTP_TENSOR_HOST_DUAL_FA_ONLY");

    ggml_hexagon_session sess;
    uint32_t flags[3] = { 0, 0, 0 };

    // Before FA_QSA_STATS collapses o_sk_fa + o_kv_fa, after_qsa_stats=false MUST decline!
    {
        htp_opnode ops[3] = {
            make_head_split_op(&sess, k_raw, cells, k_blk, k_cat),
            make_head_split_op(&sess, v_raw, cells, v_blk, v_cat),
            make_fa_op(&sess, o_sk_fa),
        };
        unsigned int n_ops = 3;
        CHECK(!htp_fusion_try_fuse_fa_qsa_gather(&sess, ops, n_ops, flags, /*after_qsa_stats=*/false),
              "must NOT prematurely fuse dual-FA k_cat/v_cat before FA_QSA_STATS!");
    }

    // After FA_QSA_STATS collapses o_sk_fa + o_kv_fa into 1 op (HTP_FA_FLAG_QSA_STATS), after_qsa_stats=true MUST fuse!
    {
        htp_opnode fa_fused = make_fa_op(&sess, o_sk_fa);
        htp_fa_kernel_params kp = *fa_fused.kparams<htp_fa_kernel_params>();
        kp.flags |= HTP_FA_FLAG_QSA_STATS;
        fa_fused.set_kparams(kp);
        fa_fused.outputs.push_back(qsa_stats);

        htp_opnode ops[3] = {
            make_head_split_op(&sess, k_raw, cells, k_blk, k_cat),
            make_head_split_op(&sess, v_raw, cells, v_blk, v_cat),
            fa_fused,
        };
        unsigned int n_ops = 3;
        CHECK(htp_fusion_try_fuse_fa_qsa_gather(&sess, ops, n_ops, flags, /*after_qsa_stats=*/true),
              "expected QSA_GATHER fusion after FA_QSA_STATS");
        CHECK(n_ops == 1u, "expected n_ops==1");
        const auto * out_kp = ops[0].kparams<htp_fa_kernel_params>();
        CHECK((out_kp->flags & (HTP_FA_FLAG_QSA_STATS | HTP_FA_FLAG_QSA_GATHER)) ==
              (HTP_FA_FLAG_QSA_STATS | HTP_FA_FLAG_QSA_GATHER),
              "both QSA_STATS and QSA_GATHER flags must be set");
        CHECK(ops[0].outputs.size() == 2u && ops[0].outputs[0] == o_sk_fa && ops[0].outputs[1] == qsa_stats,
              "outputs must preserve o_sk_fa and qsa_stats");
        if (B_tail > 0) {
            CHECK(ops[0].inputs.size() == 8u && ops[0].inputs[5] == cells &&
                  ops[0].inputs[6] == k_blk && ops[0].inputs[7] == v_blk,
                  "inputs[5..7] mismatch after QSA_STATS + QSA_GATHER");
        } else {
            CHECK(ops[0].inputs.size() == 6u && ops[0].inputs[5] == cells,
                  "inputs[5] mismatch after B_tail==0 QSA_STATS + QSA_GATHER");
        }
    }

    ggml_free(ctx);
    return 0;
}

int main() {
    if (test_single_fa_q8_and_f16(GGML_TYPE_Q8_0, 2048, 7) != 0) return 1;
    if (test_single_fa_q8_and_f16(GGML_TYPE_Q8_0, 57,   7) != 0) return 1; // single-chunk 4K bucket
    if (test_single_fa_q8_and_f16(GGML_TYPE_Q8_0, 505,  7) != 0) return 1; // 2-chunk pipeline upgrade
    if (test_single_fa_q8_and_f16(GGML_TYPE_Q8_0, 256,  0) != 0) return 1; // no tail
    if (test_single_fa_q8_and_f16(GGML_TYPE_F16,  512,  7) != 0) return 1; // F16 raw head-split
    if (test_dual_fa_qsa_stats_guard_and_fuse(7, false) != 0)    return 1; // Dual-FA with CONCAT tail
    if (test_dual_fa_qsa_stats_guard_and_fuse(0, false) != 0)    return 1; // Dual-FA with B_tail==0 ggml_cast
    if (test_dual_fa_qsa_stats_guard_and_fuse(0, true)  != 0)    return 1; // Dual-FA negative: external ggml_cpy view
    std::printf("PASS: test-fa-qsa-gather-fusion (all positive & negative guards)\n");
    return 0;
}
