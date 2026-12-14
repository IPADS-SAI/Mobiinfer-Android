// Host-only contract unit test for:
//   Part A: Qwen4 MUL_MAT(hc_up) + DSV4_HC_PRE on-chip VTCM streaming (M <= 32 on 4/8/12 MiB)
//           and M=1..4 HVX fusion (HTP_MM_KERNEL_HVX_2D_HC_PRE)
//   Part B: >=10 MiB VTCM (v85) HVX prefetch ring expansion (n_prefetch up to 32 with >=1 MiB
//           headroom) + <=8 MiB strict invariance + SWIGLU+MUL_MAT_ID compatibility
//
// Links directly against real htp-fusion.cpp, htp-kparams.cpp, htp-opnode.cpp, and ggml.c.
// Run via: ggml/src/ggml-hexagon/tests/run-hc-pre-v85-mm-fusion-test.sh

#include "ggml.h"
#include "ggml-impl.h"
#include "htp-common.h"
#include "htp-fusion.h"
#include "htp-kparams.h"
#include "htp/matmul-ops.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Minimal global options + session stubs required by htp-fusion / htp-kparams
// ---------------------------------------------------------------------------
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
    size_t       vtcm_size  = 8u * 1024u * 1024u;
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

bool ggml_hexagon_tensor_extra_is_owned(const ggml_tensor * t) { return t && t->extra != nullptr; }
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

// ---------------------------------------------------------------------------
// Test harness helpers
// ---------------------------------------------------------------------------
static int g_failures = 0;

static void check(bool cond, const char * msg) {
    if (!cond) {
        std::printf("FAIL: %s\n", msg);
        ++g_failures;
    } else {
        std::printf("ok    %s\n", msg);
    }
}

struct mock_arena {
    std::vector<uint8_t> buf;
    size_t off = 0;
    explicit mock_arena(size_t sz) : buf(sz, 0) {}
    void * alloc(size_t n) {
        off = (off + 255u) & ~255u;
        if (off + n > buf.size()) {
            std::fprintf(stderr, "mock_arena OOM (need %zu, have %zu)\n", off + n, buf.size());
            std::abort();
        }
        void * p = buf.data() + off;
        off += n;
        return p;
    }
    void assign(ggml_tensor * t) {
        if (!t->data) {
            if (t->view_src) {
                assign(t->view_src);
                t->data = (uint8_t *) t->view_src->data + t->view_offs;
            } else {
                t->data = alloc(ggml_nbytes(t));
            }
        }
    }
};

static std::vector<htp_opnode> run_fusion_pipeline(
        const ggml_hexagon_session * sess,
        ggml_cgraph * gf,
        mock_arena & arena) {
    for (int i = 0; i < gf->n_leafs; ++i) arena.assign(gf->leafs[i]);
    for (int i = 0; i < gf->n_nodes; ++i) arena.assign(gf->nodes[i]);

    htp_fusion_tag_graph(gf);

    std::vector<htp_opnode> batch;
    for (int i = 0; i < gf->n_nodes; ++i) {
        ggml_tensor * n = gf->nodes[i];
        if (ggml_op_is_empty(n->op)) continue;
        const htp_op_code opcode = htp_op_remap(n);
        if (opcode == HTP_OP_INVALID) {
            std::fprintf(stderr, "unsupported op %s\n", ggml_op_desc(n));
            std::abort();
        }
        htp_opnode op(opcode, n);
        if (!htp_kparams_solve(sess, op)) {
            std::fprintf(stderr, "kparams solve failed for %s\n", ggml_op_desc(n));
            std::abort();
        }
        if (!batch.empty() && htp_fusion_try_fuse(sess, batch.back(), op)) {
            continue;
        }
        batch.push_back(std::move(op));
    }
    return batch;
}

struct hc_pre_result {
    size_t                n_ops = 0;
    htp_mm_kernel_params  kp {};
    std::string           op_name;
};

static hc_pre_result run_hc_pre_case(
        const ggml_hexagon_session & sess,
        ggml_type wtype,
        int64_t nt,
        bool use_reshape_view = true) {
    ggml_init_params ip { 8 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_cgraph * gf   = ggml_new_graph(ctx);
    mock_arena arena(32 * 1024 * 1024);

    ggml_tensor * w    = ggml_new_tensor_2d(ctx, wtype, 256, 8192);
    ggml_tensor * act  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, nt);
    ggml_tensor * hc_x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, 4, nt);
    ggml_tensor * g_mm = ggml_mul_mat(ctx, w, act); // [8192, nt]
    ggml_tensor * g_3d = use_reshape_view ? ggml_reshape_3d(ctx, g_mm, 2048, 4, nt) : g_mm;
    ggml_tensor * out  = ggml_dsv4_hc_pre(ctx, hc_x, g_3d, 0.25f, true);
    ggml_build_forward_expand(gf, out);

    auto ops = run_fusion_pipeline(&sess, gf, arena);
    hc_pre_result res;
    res.n_ops = ops.size();
    if (!ops.empty()) {
        res.kp      = *ops[0].kparams<htp_mm_kernel_params>();
        res.op_name = ops[0].name();
    }
    ggml_free(ctx);
    return res;
}

// ---------------------------------------------------------------------------
// Part A Tests: MUL_MAT(hc_up) + DSV4_HC_PRE streaming (M <= 32) & HVX M=1..4
// ---------------------------------------------------------------------------
static void test_part_a_hc_pre_fusion() {
    std::printf("\n=== [Part A] MUL_MAT + DSV4_HC_PRE Fusion (HVX M=1..4 & HMX M<=32) ===\n");
    opt_opfusion = 1;
    opt_mm_select = 2;
    opt_mm_dense_hvx_max_rows = -1;

    // 1. v81 (8 MiB, 8 HVX, 1 HMX): M=1..3 -> HVX fused; M=4,6,16,32 -> HMX streaming fused (chunk_cols=2048)
    {
        opt_arch = 81;
        ggml_hexagon_session sess;
        sess.vtcm_size = 8u * 1024u * 1024u;
        sess.n_hvx = 8;
        sess.n_hmx = 1;

        for (int64_t m : { 1, 2, 3 }) {
            for (ggml_type wt : { GGML_TYPE_Q4_0, GGML_TYPE_Q2_K, GGML_TYPE_Q4_K }) {
                auto res = run_hc_pre_case(sess, wt, m);
                char label[128];
                std::snprintf(label, sizeof(label), "v81 8MiB %s M=%lld fuses -> HVX_2D_HC_PRE", ggml_type_name(wt), (long long) m);
                bool ok = (res.n_ops == 1 &&
                           res.kp.kernel_type == HTP_MM_KERNEL_HVX_2D_HC_PRE &&
                           res.kp.n_hmx == 0 &&
                           res.kp.n_prefetch == 8 &&
                           (size_t) res.kp.vtcm_size <= sess.vtcm_size &&
                           res.op_name == "MUL_MAT+DSV4_HC_PRE");
                check(ok, label);
            }
        }

        for (int64_t m : { 4, 6, 16, 32 }) {
            auto res = run_hc_pre_case(sess, GGML_TYPE_Q4_0, m);
            char label[128];
            const size_t vtcm_limit = (m <= 16) ? (4u << 20) : (4300u << 10);
            std::snprintf(label, sizeof(label), "v81 8MiB Q4_0 M=%lld fuses -> HMX_2D_HC_PRE (sp, nc=2048, vtcm=%d)",
                          (long long) m, res.kp.vtcm_size);
            bool ok = (res.n_ops == 1 &&
                       res.kp.kernel_type == HTP_MM_KERNEL_HMX_2D_HC_PRE &&
                       res.kp.n_hmx == 1 &&
                       res.kp.m_chunk == 32 &&
                       res.kp.n_chunk == 2048 &&
                       (size_t) res.kp.vtcm_size <= vtcm_limit);
            check(ok, label);
        }
    }

    // 2. v79 (4 MiB, 6 HVX, 1 HMX): M=1..4 -> HVX fused; M=6,16,32 -> HMX streaming fits <= 4 MiB!
    {
        opt_arch = 79;
        ggml_hexagon_session sess;
        sess.vtcm_size = 4u * 1024u * 1024u;
        sess.n_hvx = 6;
        sess.n_hmx = 1;

        for (int64_t m : { 1, 2, 3, 4 }) {
            auto res = run_hc_pre_case(sess, GGML_TYPE_Q4_0, m);
            char label[128];
            std::snprintf(label, sizeof(label), "v79 4MiB Q4_0 M=%lld fuses -> HVX_2D_HC_PRE (vtcm<=4MiB)", (long long) m);
            bool ok = (res.n_ops == 1 &&
                       res.kp.kernel_type == HTP_MM_KERNEL_HVX_2D_HC_PRE &&
                       res.kp.n_hmx == 0 &&
                       res.kp.n_prefetch >= 4 &&
                       (size_t) res.kp.vtcm_size <= sess.vtcm_size);
            check(ok, label);
        }

        for (int64_t m : { 6, 16, 32 }) {
            auto res = run_hc_pre_case(sess, GGML_TYPE_Q4_0, m);
            char label[128];
            std::snprintf(label, sizeof(label), "v79 4MiB Q4_0 M=%lld fits HMX_2D_HC_PRE streaming (<=4MiB)", (long long) m);
            const int32_t expected_nc = (m <= 16) ? 2048 : 1024;
            bool ok = (res.n_ops == 1 &&
                       res.kp.kernel_type == HTP_MM_KERNEL_HMX_2D_HC_PRE &&
                       res.kp.n_hmx == 1 &&
                       res.kp.m_chunk == 32 &&
                       res.kp.n_chunk == expected_nc &&
                       (size_t) res.kp.vtcm_size <= sess.vtcm_size);
            check(ok, label);
        }
    }

    // 3. Negative guards: mdev_count > 1, HTP_FUSE_MUL_MAT_HC_PRE=0, HVX M=5 rejected
    {
        opt_arch = 81;
        ggml_hexagon_session sess;
        sess.vtcm_size = 8u * 1024u * 1024u;
        sess.n_hvx = 8;
        sess.n_hmx = 1;

        sess.mdev_count = 2;
        auto res_mdev = run_hc_pre_case(sess, GGML_TYPE_Q4_0, 1);
        check(res_mdev.n_ops == 2, "Part A guard: rejects mdev_count > 1");
        sess.mdev_count = 1;

        opt_opfusion = 0;
        auto res_off = run_hc_pre_case(sess, GGML_TYPE_Q4_0, 1);
        check(res_off.n_ops == 2, "Part A guard: respects opt_opfusion=0");
        opt_opfusion = 1;

        // HVX-only session (n_hmx=0) must reject M=5 (HVX fused only supports M=1..4)
        sess.n_hmx = 0;
        auto res_hvx5 = run_hc_pre_case(sess, GGML_TYPE_Q4_0, 5);
        check(res_hvx5.n_ops == 2, "Part A guard: HVX-only (n_hmx=0) rejects M=5");
        auto res_hvx4 = run_hc_pre_case(sess, GGML_TYPE_Q4_0, 4);
        check(res_hvx4.n_ops == 1 &&
              res_hvx4.kp.kernel_type == HTP_MM_KERNEL_HVX_2D_HC_PRE,
              "Part A HVX-only (n_hmx=0) accepts M=4");
        sess.n_hmx = 1;

        // Multi-consumer reshape view g_3d must NOT fuse (must preserve g_3d for second consumer)
        {
            ggml_init_params ip { 8 * 1024 * 1024, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_cgraph * gf   = ggml_new_graph(ctx);
            mock_arena arena(32 * 1024 * 1024);

            ggml_tensor * w    = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 256, 8192);
            ggml_tensor * act  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 6);
            ggml_tensor * hc_x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, 4, 6);
            ggml_tensor * g_mm = ggml_mul_mat(ctx, w, act);
            ggml_tensor * g_3d = ggml_reshape_3d(ctx, g_mm, 2048, 4, 6);
            ggml_tensor * out  = ggml_dsv4_hc_pre(ctx, hc_x, g_3d, 0.25f, true);
            ggml_tensor * side = ggml_scale(ctx, g_3d, 1.0f);
            ggml_build_forward_expand(gf, out);
            ggml_build_forward_expand(gf, side);

            auto ops = run_fusion_pipeline(&sess, gf, arena);
            bool has_fused = false;
            for (const auto & op : ops) {
                if (op.name() == "MUL_MAT+DSV4_HC_PRE") has_fused = true;
            }
            check(!has_fused && ops.size() == 3, "Part A guard: rejects multi-consumer reshape g_3d");
            ggml_free(ctx);
        }

        // GGML_TENSOR_FLAG_OUTPUT on reshape view g_3d must NOT fuse
        {
            ggml_init_params ip { 8 * 1024 * 1024, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_cgraph * gf   = ggml_new_graph(ctx);
            mock_arena arena(32 * 1024 * 1024);

            ggml_tensor * w    = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 256, 8192);
            ggml_tensor * act  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 6);
            ggml_tensor * hc_x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, 4, 6);
            ggml_tensor * g_mm = ggml_mul_mat(ctx, w, act);
            ggml_tensor * g_3d = ggml_reshape_3d(ctx, g_mm, 2048, 4, 6);
            ggml_set_output(g_3d);
            ggml_tensor * out  = ggml_dsv4_hc_pre(ctx, hc_x, g_3d, 0.25f, true);
            ggml_build_forward_expand(gf, out);

            auto ops = run_fusion_pipeline(&sess, gf, arena);
            check(ops.size() == 2 && ops[0].name() != "MUL_MAT+DSV4_HC_PRE",
                  "Part A guard: rejects GGML_TENSOR_FLAG_OUTPUT on reshape g_3d");
            ggml_free(ctx);
        }

        // Non-contiguous view hc_g over g_mm must NOT fuse
        {
            ggml_init_params ip { 8 * 1024 * 1024, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_cgraph * gf   = ggml_new_graph(ctx);
            mock_arena arena(32 * 1024 * 1024);

            ggml_tensor * w    = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 256, 8192);
            ggml_tensor * act  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 2);
            ggml_tensor * hc_x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, 4, 2);
            ggml_tensor * g_mm = ggml_mul_mat(ctx, w, act);
            // Stride nb2 = 2 * 2048 * 4 != 4 * 2048 * 4 -> non-contiguous view over g_mm at offset 0
            ggml_tensor * g_nc = ggml_view_3d(ctx, g_mm, 2048, 4, 2,
                                              2048u * sizeof(float),
                                              2u * 2048u * sizeof(float), 0);
            ggml_tensor * out  = ggml_dsv4_hc_pre(ctx, hc_x, g_nc, 0.25f, true);
            ggml_build_forward_expand(gf, out);

            auto ops = run_fusion_pipeline(&sess, gf, arena);
            check(ops.size() == 2 && ops[0].name() != "MUL_MAT+DSV4_HC_PRE",
                  "Part A guard: rejects non-contiguous view hc_g");
            ggml_free(ctx);
        }
    }
}

// ---------------------------------------------------------------------------
// Part B Tests: >=10 MiB VTCM (v85) n_prefetch=32 with >=1 MiB headroom & <=8 MiB invariance
// ---------------------------------------------------------------------------
static void test_part_b_v85_kparams() {
    std::printf("\n=== [Part B] v85 (>=10 MiB VTCM) HVX Prefetch Ring & SWIGLU Compatibility ===\n");
    opt_opfusion = 1;
    opt_mm_select = 2;
    opt_mm_dense_hvx_max_rows = -1;

    // 1. MoE MUL_MAT_ID (Q2_K, K=2048, N=1024, n_exp=16, m=6):
    //    4 MiB & 8 MiB -> n_prefetch <= 16; 12 MiB -> n_prefetch == 32 with >= 1 MiB headroom!
    {
        const size_t vtcms[3] = { 4u << 20, 8u << 20, 12u << 20 };
        const int    archs[3] = { 79, 81, 85 };
        const uint32_t hvxs[3] = { 6, 8, 8 };

        for (int i = 0; i < 3; ++i) {
            opt_arch = archs[i];
            ggml_hexagon_session sess;
            sess.vtcm_size = vtcms[i];
            sess.n_hvx     = hvxs[i];
            sess.n_hmx     = 1;

            ggml_init_params ip { 8 * 1024 * 1024, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_cgraph * gf   = ggml_new_graph(ctx);
            mock_arena arena(64 * 1024 * 1024);

            ggml_tensor * w   = ggml_new_tensor_3d(ctx, GGML_TYPE_Q2_K, 2048, 1024, 16);
            w->extra = (void *) (uintptr_t) HTP_TENSOR_TILED;
            const int64_t nt  = (vtcms[i] < (8u << 20)) ? 2 : 6;
            ggml_tensor * act = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, 8, nt);
            ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 8, nt);
            ggml_tensor * mm  = ggml_mul_mat_id(ctx, w, act, ids);
            ggml_build_forward_expand(gf, mm);

            auto ops = run_fusion_pipeline(&sess, gf, arena);
            const auto * kp = ops[0].kparams<htp_mm_kernel_params>();

            char label[160];
            if (vtcms[i] < (10u << 20)) {
                std::snprintf(label, sizeof(label), "v%d %zuMiB MUL_MAT_ID Q2_K keeps n_prefetch<=16 (got %u, vtcm=%d)",
                              archs[i], vtcms[i] >> 20, (unsigned) kp->n_prefetch, kp->vtcm_size);
                check(ops.size() == 1 && kp->n_hmx == 0 && kp->n_prefetch <= 16 && (size_t) kp->vtcm_size <= vtcms[i], label);
            } else {
                std::snprintf(label, sizeof(label), "v85 12MiB MUL_MAT_ID Q2_K selects n_prefetch=32 with >=1MiB headroom (got %u, vtcm=%d)",
                              (unsigned) kp->n_prefetch, kp->vtcm_size);
                check(ops.size() == 1 && kp->n_hmx == 0 && kp->n_prefetch == 32 &&
                      (size_t) kp->vtcm_size + (1u << 20) <= vtcms[i], label);
            }
            ggml_free(ctx);
        }
    }

    // 2. Dense HVX decode (Q4_0, K=2048, N=2048, M=2): 8 MiB -> pf=16; 12 MiB -> pf=32 with >=1 MiB headroom
    {
        for (int is_12m = 0; is_12m < 2; ++is_12m) {
            opt_arch = is_12m ? 85 : 81;
            ggml_hexagon_session sess;
            sess.vtcm_size = is_12m ? (12u << 20) : (8u << 20);
            sess.n_hvx     = 8;
            sess.n_hmx     = 1;

            ggml_init_params ip { 8 * 1024 * 1024, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_cgraph * gf   = ggml_new_graph(ctx);
            mock_arena arena(32 * 1024 * 1024);

            ggml_tensor * w   = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 2048, 2048);
            ggml_tensor * act = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 2);
            ggml_tensor * mm  = ggml_mul_mat(ctx, w, act);
            ggml_build_forward_expand(gf, mm);

            auto ops = run_fusion_pipeline(&sess, gf, arena);
            const auto * kp = ops[0].kparams<htp_mm_kernel_params>();
            char label[160];
            std::snprintf(label, sizeof(label), "%s Dense Q4_0 M=2 n_prefetch=%u (expect %u), vtcm=%d",
                          is_12m ? "v85 12MiB" : "v81 8MiB", (unsigned) kp->n_prefetch, is_12m ? 32u : 16u, kp->vtcm_size);
            check(ops.size() == 1 && kp->n_hmx == 0 && kp->n_prefetch == (is_12m ? 32u : 16u) &&
                  (!is_12m || (size_t) kp->vtcm_size + (1u << 20) <= sess.vtcm_size), label);
            ggml_free(ctx);
        }
    }

    // 3. SWIGLU + MUL_MAT_ID still fuses cleanly on 12 MiB v85 with n_prefetch=32!
    {
        opt_arch = 85;
        ggml_hexagon_session sess;
        sess.vtcm_size = 12u << 20;
        sess.n_hvx     = 8;
        sess.n_hmx     = 1;

        ggml_init_params ip { 8 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_cgraph * gf   = ggml_new_graph(ctx);
        mock_arena arena(64 * 1024 * 1024);

        ggml_tensor * gate = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1024, 8, 6);
        ggml_tensor * up   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1024, 8, 6);
        ggml_tensor * swg  = ggml_swiglu_split(ctx, gate, up);
        ggml_tensor * wdn  = ggml_new_tensor_3d(ctx, GGML_TYPE_Q2_K, 1024, 2048, 16);
        wdn->extra = (void *) (uintptr_t) HTP_TENSOR_TILED;
        ggml_tensor * ids  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 8, 6);
        ggml_tensor * dn   = ggml_mul_mat_id(ctx, wdn, swg, ids);
        ggml_build_forward_expand(gf, dn);

        auto ops = run_fusion_pipeline(&sess, gf, arena);
        bool ok = (ops.size() == 1);
        uint32_t pf = 0;
        int32_t vtcm = 0;
        if (ok) {
            const auto * kp = ops[0].kparams<htp_mm_kernel_params>();
            pf = kp->n_prefetch;
            vtcm = kp->vtcm_size;
            ok = (kp->n_hmx == 0 && pf == 32u && (size_t) vtcm <= sess.vtcm_size);
        }
        char label[160];
        std::snprintf(label, sizeof(label), "v85 12MiB SWIGLU+MUL_MAT_ID fuses cleanly (ops=%zu pf=%u vtcm=%d)",
                      ops.size(), (unsigned) pf, vtcm);
        check(ok, label);
        ggml_free(ctx);
    }
}

int main() {
    test_part_a_hc_pre_fusion();
    test_part_b_v85_kparams();

    if (g_failures > 0) {
        std::printf("\nFAIL: test-hc-pre-v85-mm-fusion (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("\nPASS: test-hc-pre-v85-mm-fusion (ALL CHECKS PASSED)\n");
    return 0;
}
